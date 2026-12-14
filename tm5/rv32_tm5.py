"""Lower each RV32I operation to supported TM5 integer bundles and retire via Exit.

The standalone host handles traps, checked RAM access, and guest retirement.
There's no call into a proprietary optimizer and no board or hardware I/O.
"""

from __future__ import annotations

import struct
from collections import Counter

from rv32_frontend import BRANCH, MASK, STORE, WIDTH, Reference, State, Trap, complete, step
from tm5 import CODE, RAM, CPU, Memory, NOP


def rr(op, dest, a, b):
    return (op << 20) | (dest << 14) | (a << 8) | (b << 2) | 3


def imm(op, dest, a, n):
    return (op << 20) | (dest << 14) | (a << 8) | (n & 255)


class Program:
    """One integer ALU0 with an ALU1 no-op or literal, committed at each step."""

    def __init__(self):
        self.code = bytearray()

    def alu(self, atom, literal=NOP):
        self.code.extend(struct.pack("<II", literal & MASK, 0xC0000000 | atom))

    def long(self, dest, reg, constant):
        self.alu(imm(0x183, dest, reg, 0), constant)

    def memory(self, atom):
        self.code.extend(struct.pack("<II", NOP, 0xA0000000 | atom))

    def execute(self, registers, histogram, trace, *, data=None):
        mem = Memory()
        mem.map(CODE, 0, self.code)
        if data is not None:
            mem.map(RAM, 0, data)
        cpu = CPU(mem, 0, registers, trace=trace)
        cpu.run((len(self.code),), budget=len(self.code) // 8)
        histogram.update(cpu.counts)
        return cpu


class Native:
    """Explicit guest state in, native register results out, no hidden fallback."""

    def __init__(self, trace=None):
        self.histogram = Counter()
        self.trace = trace

    def evaluate(self, state, op):
        name = op.name
        if name in ("ecall", "ebreak"):
            raise Trap(name)
        if name == "fence":
            return complete(state, op)  # Single hart, no outstanding stores at this boundary.
        regs = {0: state.regs[op.rs1], 1: state.regs[op.rs2], 2: state.pc}
        p = Program()

        def run():
            return p.execute(regs, self.histogram, self.trace)

        if name in ("lui", "auipc"):
            p.long(3, 2 if name == "auipc" else 63, op.imm)
        elif name in ("jal", "jalr"):
            p.long(3, 2 if name == "jal" else 0, op.imm)
            if name == "jalr":
                p.alu(imm(0x123, 3, 3, -2))
            p.alu(imm(0x103, 4, 2, 4))
            cpu = run()
            return complete(state, op, cpu.read_reg(4), target=cpu.read_reg(3))
        elif name in BRANCH.values():
            p.long(3, 2, op.imm)
            p.alu(rr(0x170, 62, 0, 1))
            cpu = run()
            cc = {"beq": 4, "bne": 5, "blt": 12, "bge": 13, "bltu": 2, "bgeu": 3}[name]
            return complete(state, op, target=cpu.read_reg(3) if cpu.flags.condition(cc) else None)
        elif name in WIDTH:
            p.long(3, 0, op.imm)
            addr = run().read_reg(3)
            width, store = WIDTH[name], name in STORE.values()
            state.check(addr, width, "store" if store else "load")
            # Isolate one guest word in native temporary RAM. No reads from
            # adjacent guest addresses, even for subword operations.
            q = Program()
            if store:
                q.memory(rr(0x44, 28, 1, 63))
                cpu = q.execute(regs, self.histogram, self.trace, data=bytes(4))
                return complete(state, op, store=(addr, cpu.mem.read(RAM, 0, width)))
            data = state.ram[addr:addr + width].ljust(4, b"\0")
            q.memory(rr(0x50, 3, 20, 63))
            if name in ("lb", "lh"):
                q.alu(imm(0x09B, 4, 3, width * 8 - 1))
                q.alu(imm(0x093, 4, 4, width * 8))
                q.alu(rr(0x130, 3, 3, 4))
            return complete(state, op, q.execute(regs, self.histogram, self.trace,
                                                  data=data).read_reg(3))
        else:
            if name.endswith("i") or name == "sltiu":
                name = "sltu" if name == "sltiu" else name[:-1]
                p.long(1, 63, op.imm)
                shift = op.imm & 31
            else:
                # Specialize a block to the current register shift count.
                shift = regs[1] & 31
            if name in ("add", "sub", "and", "or"):
                p.alu(rr({"add": 0x100, "sub": 0x130, "and": 0x120, "or": 0x138}[name],
                         3, 0, 1))
            elif name == "xor":
                p.alu(rr(0x138, 3, 0, 1))
                p.alu(rr(0x120, 4, 0, 1))
                p.alu(rr(0x130, 3, 3, 4))
            elif name in ("sll", "srl", "sra"):
                p.alu(imm(0x093 if name == "sll" else 0x09B, 3, 0, shift))
                if name == "sra" and shift:
                    p.alu(imm(0x09B, 4, 0, 31))
                    p.alu(rr(0x130, 4, 63, 4))
                    p.alu(imm(0x093, 4, 4, 32 - shift))
                    p.alu(rr(0x138, 3, 3, 4))
            elif name in ("slt", "sltu"):
                p.alu(rr(0x170, 62, 0, 1))
                return complete(state, op, int(run().flags.condition(12 if name == "slt" else 2)))
            else:
                raise ValueError("missing native lowering for " + name)
        return complete(state, op, run().read_reg(3))


def main():
    """Compare a bounded little-endian instruction stream from local memory."""
    import argparse
    import json
    from dataclasses import asdict
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", type=Path,
                        help="flat RV32I image, or use the built-in sum and trap demo")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--native-trace", action="store_true", help="send bundles to stderr")
    args = parser.parse_args()
    if not 1 <= args.budget <= 1000000:
        parser.error("budget must be between 1 and 1000000")
    if args.binary:
        with args.binary.open("rb") as image:
            code = image.read(65537)
        if not code or len(code) > 65536:
            parser.error("expected 1 to 65536 bytes of guest code")
    else:
        code = struct.pack("<7I", 0x00300093, 0x00110133, 0xFFF08093, 0xFE009CE3,
                           0x04000093, 0x0020A023, 0x0010A183)
    ref, actual = [State(bytearray(code.ljust(65536, b"\0"))) for _ in range(2)]
    interpreter = Reference()
    native = Native((lambda line: print(line, file=sys.stderr)) if args.native_trace else None)
    for _ in range(args.budget):
        expected = step(ref, interpreter)
        result = step(actual, native)
        if result != expected or actual != ref:
            raise RuntimeError(f"backend disagreement at {expected.pc:#x}")
        print(json.dumps(asdict(result), default=bytes.hex, sort_keys=True))
        if result.trap:
            print(json.dumps({"retired": actual.retired, "native": native.histogram},
                             sort_keys=True))
            return 0
    print("guest budget exhausted", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
