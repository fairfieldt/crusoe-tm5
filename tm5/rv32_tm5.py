"""Lower RV32I / RV32GC operations and basic blocks to native TM5 VLIW bundles.

Preserves the Gate 2 single-instruction `Native` emitter (used by `tm5-qemu/compare.py`)
while adding:
- Native TM5 `xor` (0x118), RV32C compressed ops, RV32M native TM5 multiply/divide loops,
  RV32A native load-modify-store ops, and RV32F/D memory/move/sign-injection lowering.
- `BlockTranslator` + `Tcache`: compiles straight-line RV32GC basic blocks into speculative
  multi-bundle TM5 native code keeping x1..x31 live in native TM5 r1..r31, with hardware
  rollback + single-step replay on faults, `FENCE.I`/`SFENCE.VMA` invalidation, and
  `TM5T` fixture export for `qemu-system-tm5 -M tm5-test`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess

from rv32_frontend import (
    BRANCH, CSR_OPS, MASK, MASK64, MULDIV, NAN_BOX, PRIV_S, STORE, WIDTH,
    Exit, Op, Reference, State, Trap, complete, fetch_decode, decode, step, _ext_set,
)
from tm5 import CODE, RAM, ROM, CPU, Memory, NOP, Stop


def rr(op: int, dest: int, a: int, b: int) -> int:
    return (op << 20) | (dest << 14) | (a << 8) | (b << 2) | 3


def imm(op: int, dest: int, a: int, n: int) -> int:
    return (op << 20) | (dest << 14) | (a << 8) | (n & 255)


BRANCH_CC = {"beq": 4, "bne": 5, "blt": 12, "bge": 13, "bltu": 2, "bgeu": 3}


class Program:
    """Emit real 8-byte native TM5 bundles (ALU0/ALU1/LSU/BRU) with optional commit & labels."""

    def __init__(self, *, commit_default: bool = True):
        self.code = bytearray()
        self.commit_default = commit_default
        self._patches: list[tuple[int, int, str]] = []
        self._labels: dict[str, int] = {}

    def _cbit(self, commit: bool | None) -> int:
        c = self.commit_default if commit is None else commit
        return 0x80000000 if c else 0

    def here(self) -> int:
        return len(self.code)

    def label(self, name: str) -> None:
        self._labels[name] = len(self.code)

    def alu(self, atom: int, literal: int = NOP, *, commit: bool | None = None) -> None:
        self.code.extend(struct.pack("<II", literal & MASK, self._cbit(commit) | 0x40000000 | atom))

    def long(self, dest: int, reg: int, constant: int, *, commit: bool | None = None) -> None:
        self.alu(imm(0x183, dest, reg, 0), constant, commit=commit)

    def memory(self, atom: int, *, commit: bool | None = None) -> None:
        self.code.extend(struct.pack("<II", NOP, self._cbit(commit) | 0x20000000 | atom))

    def br(self, target_label: str, alu0: int = NOP, *, commit: bool | None = None) -> None:
        off = len(self.code)
        self.code.extend(struct.pack("<II", 0x80000000, self._cbit(commit) | 0x60000000 | alu0))
        self._patches.append((off, 0x80000000, target_label))

    def br_cc(self, cc: int, target_label: str, alu0: int = NOP, *, commit: bool | None = None) -> None:
        off = len(self.code)
        prefix = (5 << 29) | ((cc & 15) << 25)
        self.code.extend(struct.pack("<II", prefix, self._cbit(commit) | 0x60000000 | alu0))
        self._patches.append((off, prefix, target_label))

    def finalize(self, base: int = 0) -> bytes:
        buf = bytearray(self.code)
        for off, prefix, name in self._patches:
            target = base + self._labels[name]
            assert (target & 7) == 0, f"unaligned TM5 branch target {target:#x}"
            word = prefix | ((target >> 3) & 0x7FFFFF)
            struct.pack_into("<I", buf, off, word)
        return bytes(buf)

    def to_tm5t_fixture(
        self,
        *,
        start: int = 0,
        entry: int | None = None,
        stop: int | None = None,
        regs: dict[int, int] | None = None,
        rom: tuple[int, bytes] = (0, b""),
        ram: tuple[int, bytes] = (0, b""),
        budget: int = 20000,
    ) -> bytes:
        """Export this native TM5 program in the 296-byte `TM5T` fixture format for qemu-system-tm5."""
        code = self.finalize(start)
        regs = regs or {}
        bitmap = sum(1 << r for r in regs)
        entry_pc = start if entry is None else entry
        stop_pc = start + len(code) if stop is None else stop
        header = struct.pack(
            "<4s9IQ62I",
            b"TM5T", start, len(code), entry_pc, stop_pc, budget,
            rom[0], len(rom[1]), ram[0], len(ram[1]), bitmap,
            *(regs.get(i, 0) & MASK for i in range(62)),
        )
        return header + code + rom[1] + ram[1]

    def execute(self, registers, histogram, trace, *, data=None, budget: int | None = None):
        code = self.finalize(0)
        mem = Memory()
        mem.map(CODE, 0, code)
        if data is not None:
            mem.map(RAM, 0, data)
        cpu = CPU(mem, 0, registers, trace=trace)
        limit = (len(code) // 8) if budget is None else budget
        cpu.run((len(code),), budget=limit)
        histogram.update(cpu.counts)
        return cpu


# --- Native TM5 lowering helpers for RV32M (100% native TM5 VLIW bundles!) ---

def _emit_mul64_native(p: Program, r_a: int, r_b: int, r_lo: int, r_hi: int,
                       s0: int, s1: int, s2: int, s3: int, s4: int, pfx: str) -> None:
    """Emit a native TM5 unsigned 32x32->64 shift-and-add multiplier: (r_hi:r_lo) = r_a * r_b.
    Preserves r_a and r_b; clobbers r_lo, r_hi, s0..s4."""
    # s0 = a_lo, s1 = a_hi, s2 = b_cur, s3 = cnt (32), s4 = tmp
    p.alu(imm(0x103, r_lo, 63, 0))
    p.alu(imm(0x103, r_hi, 63, 0))
    p.alu(rr(0x100, s0, r_a, 63))
    p.alu(imm(0x103, s1, 63, 0))
    p.alu(rr(0x100, s2, r_b, 63))
    p.alu(imm(0x103, s3, 63, 32))
    p.label(f"{pfx}_loop")
    p.alu(imm(0x163, 62, s2, 1))             # test bit 0 of b_cur
    p.br_cc(4, f"{pfx}_skip")                # EQ (zero) -> skip add
    p.alu(rr(0x100, s4, r_lo, s0))           # tmp = lo + a_lo
    p.alu(rr(0x170, 62, s4, r_lo))           # compare tmp <u lo (carry)
    p.alu(rr(0x100, r_lo, s4, 63))           # lo = tmp
    p.alu(rr(0x100, r_hi, r_hi, s1))         # hi += a_hi
    p.br_cc(3, f"{pfx}_skip")                # AE (!carry) -> no carry-in
    p.alu(imm(0x103, r_hi, r_hi, 1))         # hi += 1
    p.label(f"{pfx}_skip")
    p.alu(imm(0x09B, s4, s0, 31))            # msb = a_lo >> 31
    p.alu(imm(0x093, s1, s1, 1))             # a_hi <<= 1
    p.alu(rr(0x138, s1, s1, s4))             # a_hi |= msb
    p.alu(imm(0x093, s0, s0, 1))             # a_lo <<= 1
    p.alu(imm(0x09B, s2, s2, 1))             # b_cur >>= 1
    p.alu(imm(0x103, s3, s3, -1))            # cnt -= 1
    p.alu(imm(0x173, 62, s3, 0))             # cnt == 0?
    p.br_cc(5, f"{pfx}_loop")                # NE -> loop


def _emit_mul_op(p: Program, name: str, r_a: int, r_b: int, r_dst: int,
                 t: tuple[int, int, int, int, int, int, int], pfx: str) -> None:
    """Emit RV32M mul / mulh / mulhsu / mulhu natively on TM5."""
    r_lo, r_hi, s0, s1, s2, s3, s4 = t
    _emit_mul64_native(p, r_a, r_b, r_lo, r_hi, s0, s1, s2, s3, s4, pfx)
    if name == "mul":
        p.alu(rr(0x100, r_dst, r_lo, 63))
        return
    if name in ("mulh", "mulhsu"):
        p.alu(imm(0x173, 62, r_a, 0))        # signed a < 0?
        p.br_cc(13, f"{pfx}_a_pos")          # GE (signed >= 0)
        p.alu(rr(0x130, r_hi, r_hi, r_b))    # hi -= b
        p.label(f"{pfx}_a_pos")
    if name == "mulh":
        p.alu(imm(0x173, 62, r_b, 0))        # signed b < 0?
        p.br_cc(13, f"{pfx}_b_pos")          # GE (signed >= 0)
        p.alu(rr(0x130, r_hi, r_hi, r_a))    # hi -= a
        p.label(f"{pfx}_b_pos")
    p.alu(rr(0x100, r_dst, r_hi, 63))


def _emit_div_op(p: Program, name: str, r_a: int, r_b: int, r_dst: int,
                 t: tuple[int, int, int, int, int, int, int, int], pfx: str) -> None:
    """Emit RV32M div / divu / rem / remu natively on TM5 using restoring division."""
    r_q, r_r, r_n, r_d, r_cnt, r_bit, r_sn, r_sd = t
    signed_op = name in ("div", "rem")
    # Check divisor == 0
    p.alu(imm(0x173, 62, r_b, 0))
    p.br_cc(5, f"{pfx}_nonzero")
    if name in ("div", "divu"):
        p.long(r_dst, 63, MASK)
    else:
        p.alu(rr(0x100, r_dst, r_a, 63))
    p.br(f"{pfx}_done")

    p.label(f"{pfx}_nonzero")
    p.alu(rr(0x100, r_n, r_a, 63))
    p.alu(rr(0x100, r_d, r_b, 63))
    if signed_op:
        p.alu(imm(0x09B, r_sn, r_a, 31))
        p.alu(imm(0x09B, r_sd, r_b, 31))
        p.alu(imm(0x173, 62, r_n, 0))
        p.br_cc(13, f"{pfx}_n_pos")
        p.alu(rr(0x130, r_n, 63, r_n))       # n = -n
        p.label(f"{pfx}_n_pos")
        p.alu(imm(0x173, 62, r_d, 0))
        p.br_cc(13, f"{pfx}_d_pos")
        p.alu(rr(0x130, r_d, 63, r_d))       # d = -d
        p.label(f"{pfx}_d_pos")

    p.alu(imm(0x103, r_q, 63, 0))
    p.alu(imm(0x103, r_r, 63, 0))
    p.alu(imm(0x103, r_cnt, 63, 32))
    p.label(f"{pfx}_loop")
    p.alu(imm(0x09B, r_bit, r_n, 31))        # bit = n >> 31
    p.alu(imm(0x093, r_n, r_n, 1))           # n <<= 1
    p.alu(imm(0x093, r_r, r_r, 1))           # r <<= 1
    p.alu(rr(0x138, r_r, r_r, r_bit))        # r |= bit
    p.alu(imm(0x093, r_q, r_q, 1))           # q <<= 1
    p.alu(rr(0x170, 62, r_r, r_d))           # compare r <u d
    p.br_cc(2, f"{pfx}_lt")                  # ULT -> skip subtract
    p.alu(rr(0x130, r_r, r_r, r_d))          # r -= d
    p.alu(imm(0x13B, r_q, r_q, 1))           # q |= 1
    p.label(f"{pfx}_lt")
    p.alu(imm(0x103, r_cnt, r_cnt, -1))
    p.alu(imm(0x173, 62, r_cnt, 0))
    p.br_cc(5, f"{pfx}_loop")

    if signed_op:
        if name == "div":
            p.alu(rr(0x118, r_bit, r_sn, r_sd))
            p.alu(imm(0x173, 62, r_bit, 0))
            p.br_cc(4, f"{pfx}_q_done")
            p.alu(rr(0x130, r_q, 63, r_q))
            p.label(f"{pfx}_q_done")
            p.alu(rr(0x100, r_dst, r_q, 63))
        else:
            p.alu(imm(0x173, 62, r_sn, 0))
            p.br_cc(4, f"{pfx}_r_done")
            p.alu(rr(0x130, r_r, 63, r_r))
            p.label(f"{pfx}_r_done")
            p.alu(rr(0x100, r_dst, r_r, 63))
    else:
        p.alu(rr(0x100, r_dst, r_q if name == "divu" else r_r, 63))
    p.label(f"{pfx}_done")


class Native:
    """Explicit guest state in, native TM5 register results out, no hidden integer fallback."""

    def __init__(self, trace=None):
        self.histogram = Counter()
        self.trace = trace
        self._fp_ref = Reference()

    def evaluate(self, state: State, op: Op):
        name = op.name
        if name in ("ecall", "ebreak"):
            raise Trap(name)
        if name in ("fence", "fence.i", "sfence.vma", "wfi"):
            return complete(state, op)
        if name == "sret":
            return self._fp_ref.evaluate(state, op)
        if name in CSR_OPS.values():
            return self._fp_ref.evaluate(state, op)

        regs = {0: state.regs[op.rs1], 1: state.regs[op.rs2], 2: state.pc}
        p = Program()

        def run(budget=None):
            return p.execute(regs, self.histogram, self.trace, budget=budget)

        if name in ("lui", "auipc"):
            p.long(3, 2 if name == "auipc" else 63, op.imm)
        elif name in ("jal", "jalr"):
            p.long(3, 2 if name == "jal" else 0, op.imm)
            if name == "jalr":
                p.alu(imm(0x123, 3, 3, -2))
            p.alu(imm(0x103, 4, 2, op.size))
            cpu = run()
            return complete(state, op, cpu.read_reg(4), target=cpu.read_reg(3))
        elif name in BRANCH.values():
            p.long(3, 2, op.imm)
            p.alu(rr(0x170, 62, 0, 1))
            cpu = run()
            return complete(state, op, target=cpu.read_reg(3) if cpu.flags.condition(BRANCH_CC[name]) else None)
        elif name in WIDTH:
            p.long(3, 0, op.imm)
            addr = run().read_reg(3)
            width = WIDTH[name]
            is_store = name in STORE.values() or name in ("fsw", "fsd")
            state.check(addr, width, "store" if is_store else "load")
            q = Program()
            if name in STORE.values():
                q.memory(rr(0x44, 28, 1, 63))
                cpu = q.execute(regs, self.histogram, self.trace, data=bytes(4))
                return complete(state, op, store=(addr, cpu.mem.read(RAM, 0, width)))
            if name == "fsw":
                fregs = {1: state.fregs[op.rs2] & MASK}
                q.memory(rr(0x44, 28, 1, 63))
                cpu = q.execute(fregs, self.histogram, self.trace, data=bytes(4))
                return complete(state, op, store=(addr, cpu.mem.read(RAM, 0, 4)))
            if name == "fsd":
                fv = state.fregs[op.rs2] & MASK64
                fregs = {1: fv & MASK, 2: (fv >> 32) & MASK, 5: 4}
                q.memory(rr(0x44, 28, 1, 63))
                q.memory(rr(0x44, 28, 2, 5))
                cpu = q.execute(fregs, self.histogram, self.trace, data=bytes(8))
                return complete(state, op, store=(addr, cpu.mem.read(RAM, 0, 8)))
            raw_val = state.read(addr, width, "load")
            if name == "fld":
                data = raw_val.to_bytes(8, "little")
                q.alu(imm(0x103, 5, 63, 4))
                q.memory(rr(0x50, 3, 20, 63))
                q.memory(rr(0x50, 4, 20, 5))
                cpu = q.execute({}, self.histogram, self.trace, data=data)
                val64 = cpu.read_reg(3) | (cpu.read_reg(4) << 32)
                return complete(state, op, fresult=(op.rd, val64))
            data = raw_val.to_bytes(width, "little").ljust(4, b"\0")
            q.memory(rr(0x50, 3, 20, 63))
            if name == "flw":
                cpu = q.execute({}, self.histogram, self.trace, data=data)
                return complete(state, op, fresult=(op.rd, NAN_BOX | cpu.read_reg(3)))
            if name in ("lb", "lh"):
                q.alu(imm(0x09B, 4, 3, width * 8 - 1))
                q.alu(imm(0x093, 4, 4, width * 8))
                q.alu(rr(0x130, 3, 3, 4))
            return complete(state, op, q.execute(regs, self.histogram, self.trace, data=data).read_reg(3))
        elif name in MULDIV:
            if name.startswith("mul"):
                _emit_mul_op(p, name, 0, 1, 3, (4, 5, 6, 7, 8, 9, 10), "m")
            else:
                _emit_div_op(p, name, 0, 1, 3, (4, 5, 6, 7, 8, 9, 10, 11), "d")
            return complete(state, op, run(budget=4096).read_reg(3))
        elif name == "lr.w":
            raw_val = state.read(regs[0], 4, "load")
            q = Program()
            q.memory(rr(0x50, 3, 20, 63))
            cpu = q.execute({}, self.histogram, self.trace, data=raw_val.to_bytes(4, "little"))
            return complete(state, op, cpu.read_reg(3))
        elif name == "sc.w":
            state.check(regs[0], 4, "store")
            if state.reservation == regs[0]:
                q = Program()
                q.memory(rr(0x44, 28, 1, 63))
                cpu = q.execute(regs, self.histogram, self.trace, data=bytes(4))
                return complete(state, op, 0, store=(regs[0], cpu.mem.read(RAM, 0, 4)))
            return complete(state, op, 1)
        elif name.startswith("amo"):
            addr = regs[0]
            state.check(addr, 4, "store")
            old_val = state.read(addr, 4, "load")
            q = Program()
            q.memory(rr(0x50, 3, 20, 63))     # r3 = old
            if name == "amoswap.w":
                q.alu(rr(0x100, 4, 1, 63))
            elif name == "amoadd.w":
                q.alu(rr(0x100, 4, 3, 1))
            elif name == "amoxor.w":
                q.alu(rr(0x118, 4, 3, 1))
            elif name == "amoand.w":
                q.alu(rr(0x120, 4, 3, 1))
            elif name == "amoor.w":
                q.alu(rr(0x138, 4, 3, 1))
            elif name in ("amomin.w", "amomax.w", "amominu.w", "amomaxu.w"):
                cc = {"amomin.w": 12, "amomax.w": 13, "amominu.w": 2, "amomaxu.w": 3}[name]
                q.alu(rr(0x100, 4, 1, 63))    # default new = src
                q.alu(rr(0x170, 62, 3, 1))    # compare old vs src
                q.br_cc(cc ^ 1, "amo_done")
                q.alu(rr(0x100, 4, 3, 63))    # keep old
                q.label("amo_done")
            else:
                raise ValueError("missing native AMO lowering for " + name)
            q.memory(rr(0x44, 28, 4, 63))
            cpu = q.execute(regs, self.histogram, self.trace, data=old_val.to_bytes(4, "little"), budget=64)
            return complete(state, op, cpu.read_reg(3), store=(addr, cpu.mem.read(RAM, 0, 4)))
        elif name == "fmv.x.w":
            p.alu(rr(0x100, 3, 0, 63))
            cpu = p.execute({0: state.fregs[op.rs1] & MASK}, self.histogram, self.trace)
            return complete(state, op, cpu.read_reg(3))
        elif name == "fmv.w.x":
            p.alu(rr(0x100, 3, 0, 63))
            cpu = p.execute({0: state.regs[op.rs1] & MASK}, self.histogram, self.trace)
            return complete(state, op, fresult=(op.rd, NAN_BOX | cpu.read_reg(3)))
        elif name.startswith("fsgnj"):
            is_d = name.endswith(".d")
            base = name[:-2]
            if is_d:
                fa = state.fregs[op.rs1] & MASK64
                fb = state.fregs[op.rs2] & MASK64
                hi_a, hi_b = (fa >> 32) & MASK, (fb >> 32) & MASK
            else:
                fa = state.fregs[op.rs1]
                fb = state.fregs[op.rs2]
                hi_a = (fa & MASK) if (fa >> 32) == 0xFFFFFFFF else 0x7FC00000
                hi_b = (fb & MASK) if (fb >> 32) == 0xFFFFFFFF else 0x7FC00000
            p.long(4, 63, 0x80000000)
            p.long(5, 63, 0x7FFFFFFF)
            p.alu(rr(0x120, 6, 0, 5))         # mag = hi_a & 0x7fffffff
            if base == "fsgnj":
                p.alu(rr(0x120, 7, 1, 4))
            elif base == "fsgnjn":
                p.alu(rr(0x118, 7, 1, 4))
                p.alu(rr(0x120, 7, 7, 4))
            else:
                p.alu(rr(0x118, 7, 0, 1))
                p.alu(rr(0x120, 7, 7, 4))
            p.alu(rr(0x138, 3, 6, 7))
            cpu = p.execute({0: hi_a, 1: hi_b}, self.histogram, self.trace)
            hi_res = cpu.read_reg(3)
            if is_d:
                return complete(state, op, fresult=(op.rd, (hi_res << 32) | (fa & MASK)))
            return complete(state, op, fresult=(op.rd, NAN_BOX | hi_res))
        elif name.startswith("f"):
            # IEEE-754 arithmetic/conversions: TM5-test does not expose native FPU bundles.
            return self._fp_ref.evaluate(state, op)
        else:
            if name.endswith("i") or name == "sltiu":
                name = "sltu" if name == "sltiu" else name[:-1]
                p.long(1, 63, op.imm)
                shift = op.imm & 31
            else:
                shift = regs[1] & 31
            if name in ("add", "sub", "and", "or", "xor"):
                p.alu(rr({"add": 0x100, "sub": 0x130, "and": 0x120, "or": 0x138, "xor": 0x118}[name],
                         3, 0, 1))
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


# --- Speculative Basic-Block Translator & Tcache for RV32GC on TM5 ---

# Block register convention on TM5 (62 general registers r0..r61, r62=discard, r63=zero):
#   r1..r31 : live guest registers x1..x31 (x0 maps to r63)
#   r32..r47: scratch temporaries inside a compiled basic block
#   r48     : next guest PC at block exit
#   r49     : count of guest instructions retired in the block
#   r50     : guest linear memory window base VA (ram_base in bare mode, or Sv32 kernel VA base)
#   r51     : guest linear memory window size in bytes
#   r52     : RAM file offset corresponding to window base VA
BLK_TMP = (32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47)
BLK_NEXT_PC = 48
BLK_RETIRED = 49
BLK_WIN_VA = 50
BLK_WIN_SIZE = 51
BLK_WIN_RAM_OFF = 52
BLK_RAM_BASE = BLK_WIN_VA  # backwards-compatible alias
_BLK_INIT_MASK = ((1 << 32) - 2) | (1 << BLK_WIN_VA) | (1 << BLK_WIN_SIZE) | (1 << BLK_WIN_RAM_OFF)


def _greg(r: int) -> int:
    return 63 if r == 0 else r


def _gdst(r: int) -> int:
    return 62 if r == 0 else r


@dataclass
class CompiledBlock:
    guest_pc: int
    ops: list[tuple[int, Op]]
    code: bytes
    program: Program
    has_memory: bool
    win_va: int = 0
    win_size: int = 0
    win_ram_off: int = 0
    qemu_id: int = 0
    qemu_epoch: int = -1


# Operations supported inside a speculative multi-instruction native TM5 basic block.
_BLOCK_ALU_IMM = {"addi", "andi", "ori", "xori", "slti", "sltiu", "slli", "srli", "srai"}
_BLOCK_ALU_RR = {"add", "sub", "and", "or", "xor", "slt", "sltu", "sll", "srl", "sra"}
_BLOCK_TERM = set(BRANCH.values()) | {"jal", "jalr"}
_BLOCK_INT_MEM = {"lw", "sw", "lbu", "lb", "lhu", "lh", "sb", "sh"}


def _sv32_linear_window(state: State) -> tuple[int, int, int] | None:
    """Return `(va_base, size, ram_off)` for a verified contiguous linear RAM window, or None."""
    satp = state.satp()
    ram_len = len(state.ram)
    if (satp >> 31) == 0:
        return (state.ram_base & MASK, ram_len, 0)
    if state.priv != PRIV_S:
        return None
    root_pa = (satp & 0x3FFFFF) << 12
    root_off = root_pa - state.ram_base
    if root_off < 0 or root_off + 4096 > ram_len:
        return None
    # Scan Sv32 4 MiB kernel linear superpages starting at 0xC000_0000 (VPN1 = 768).
    va_base = 0xC0000000
    first_ram_off: int | None = None
    count = 0
    for vpn1 in range(768, 1024):
        pte = struct.unpack_from("<I", state.ram, root_off + vpn1 * 4)[0]
        # Must be valid RW 4 MiB superpage with A+D set, U=0, PPN[0]=0.
        if (pte & 0xD7) != 0xC7 or ((pte >> 10) & 0x3FF) != 0:
            break
        pa = ((pte >> 20) & 0xFFF) << 22
        r_off = pa - state.ram_base
        if r_off < 0 or r_off + (4 << 20) > ram_len:
            break
        if first_ram_off is None:
            first_ram_off = r_off
        elif r_off != first_ram_off + (count << 22):
            break
        count += 1
    if first_ram_off is None or count == 0:
        return None
    return (va_base, count << 22, first_ram_off)


def _emit_var_shift(p: Program, name: str, dst: int, src: int, shreg: int,
                    t_cnt: int, t_val: int, t_sign: int, pfx: str) -> None:
    """Emit dynamic register-count shift (sll/srl/sra) natively in TM5 using a 5-bit mux."""
    # Mask shift count to 5 bits: t_cnt = shreg & 31, t_val = src
    p.alu(imm(0x123, t_cnt, shreg, 31))
    p.alu(rr(0x100, t_val, src, 63))
    if name == "sra":
        p.alu(imm(0x09B, t_sign, src, 31))
        p.alu(rr(0x130, t_sign, 63, t_sign))  # 0 or 0xFFFFFFFF
    for bit, amt in ((16, 16), (8, 8), (4, 4), (2, 2), (1, 1)):
        p.alu(imm(0x163, 62, t_cnt, bit))
        p.br_cc(4, f"{pfx}_s{amt}")
        if name == "sll":
            p.alu(imm(0x093, t_val, t_val, amt))
        elif name == "srl":
            p.alu(imm(0x09B, t_val, t_val, amt))
        else:
            p.alu(imm(0x09B, t_val, t_val, amt))
            p.alu(imm(0x093, BLK_TMP[4], t_sign, 32 - amt))
            p.alu(rr(0x138, t_val, t_val, BLK_TMP[4]))
        p.label(f"{pfx}_s{amt}")
    p.alu(rr(0x100, dst, t_val, 63))


def _emit_block_op(p: Program, pc: int, op: Op, idx: int, *, allow_mem: bool, align_mask: int) -> bool:
    """Emit one RV32 instruction into a speculative TM5 basic block. Returns True if block ends."""
    name = op.name
    rs1, rs2, rd = _greg(op.rs1), _greg(op.rs2), _gdst(op.rd)
    t0, t1, t2, t3 = BLK_TMP[0], BLK_TMP[1], BLK_TMP[2], BLK_TMP[3]
    pfx = f"i{idx}"

    if name == "lui":
        p.long(rd, 63, op.imm)
        return False
    if name == "auipc":
        p.long(rd, 63, (pc + op.imm) & MASK)
        return False
    if name in _BLOCK_ALU_IMM:
        if name == "addi":
            if -128 <= op.imm <= 127:
                p.alu(imm(0x103, rd, rs1, op.imm))
            else:
                p.long(rd, rs1, op.imm)
        elif name == "andi":
            p.long(t0, 63, op.imm & MASK)
            p.alu(rr(0x120, rd, rs1, t0))
        elif name == "ori":
            p.long(t0, 63, op.imm & MASK)
            p.alu(rr(0x138, rd, rs1, t0))
        elif name == "xori":
            p.long(t0, 63, op.imm & MASK)
            p.alu(rr(0x118, rd, rs1, t0))
        elif name in ("slti", "sltiu"):
            p.long(t0, 63, op.imm & MASK)
            p.alu(rr(0x170, 62, rs1, t0))
            p.alu(imm(0x103, rd, 63, 0))
            p.br_cc(13 if name == "slti" else 3, f"{pfx}_f")
            p.alu(imm(0x103, rd, 63, 1))
            p.label(f"{pfx}_f")
        elif name in ("slli", "srli", "srai"):
            sh = op.imm & 31
            p.alu(imm(0x093 if name == "slli" else 0x09B, t0, rs1, sh))
            if name == "srai" and sh:
                p.alu(imm(0x09B, t1, rs1, 31))
                p.alu(rr(0x130, t1, 63, t1))
                p.alu(imm(0x093, t1, t1, 32 - sh))
                p.alu(rr(0x138, t0, t0, t1))
            p.alu(rr(0x100, rd, t0, 63))
        return False
    if name in _BLOCK_ALU_RR:
        if name in ("add", "sub", "and", "or", "xor"):
            p.alu(rr({"add": 0x100, "sub": 0x130, "and": 0x120, "or": 0x138, "xor": 0x118}[name], rd, rs1, rs2))
        elif name in ("slt", "sltu"):
            p.alu(rr(0x170, 62, rs1, rs2))
            p.alu(imm(0x103, rd, 63, 0))
            p.br_cc(13 if name == "slt" else 3, f"{pfx}_f")
            p.alu(imm(0x103, rd, 63, 1))
            p.label(f"{pfx}_f")
        else:
            _emit_var_shift(p, name, rd, rs1, rs2, t0, t1, t2, pfx)
        return False
    if name in MULDIV:
        if name.startswith("mul"):
            _emit_mul_op(p, name, rs1, rs2, rd, BLK_TMP[:7], pfx)
        else:
            _emit_div_op(p, name, rs1, rs2, rd, BLK_TMP[:8], pfx)
        return False
    if name == "fence":
        return False
    if name in _BLOCK_INT_MEM and allow_mem:
        # Compute guest effective address in t0, check [BLK_WIN_VA, BLK_WIN_VA + BLK_WIN_SIZE),
        # and lower word/half/byte load/store natively to TM5 aligned RAM access.
        # Any out-of-window (MMIO/vmalloc/user/unmapped) or misaligned access triggers TM5 Stop ->
        # hardware rollback -> precise single-step Sv32/MMIO/trap replay!
        t4, t5, t6, t7 = BLK_TMP[4], BLK_TMP[5], BLK_TMP[6], BLK_TMP[7]
        if op.imm:
            if -128 <= op.imm <= 127:
                p.alu(imm(0x103, t0, rs1, op.imm))
            else:
                p.long(t0, rs1, op.imm)
        else:
            p.alu(rr(0x100, t0, rs1, 63))
        p.alu(rr(0x130, t1, t0, BLK_WIN_VA))
        p.alu(rr(0x170, 62, t1, BLK_WIN_SIZE))
        p.br_cc(2, f"{pfx}_mok")             # ULT -> inside linear RAM window
        p.alu(0x1FF00000)                    # Stop -> rollback -> precise single-step
        p.label(f"{pfx}_mok")
        p.alu(rr(0x100, t1, t1, BLK_WIN_RAM_OFF))
        if name == "lw":
            p.memory(rr(0x50, rd, 20, t1))
        elif name == "sw":
            p.memory(rr(0x44, 28, rs2, t1))
        elif name in ("lbu", "lb"):
            p.alu(imm(0x123, t2, t1, -4))
            p.alu(imm(0x123, t3, t1, 3))
            p.memory(rr(0x50, t2, 20, t2))
            p.alu(imm(0x163, 62, t3, 2))
            p.br_cc(4, f"{pfx}_b16")
            p.alu(imm(0x09B, t2, t2, 16))
            p.label(f"{pfx}_b16")
            p.alu(imm(0x163, 62, t3, 1))
            p.br_cc(4, f"{pfx}_b8")
            p.alu(imm(0x09B, t2, t2, 8))
            p.label(f"{pfx}_b8")
            p.alu(imm(0x093, t2, t2, 24))
            p.alu(imm(0x09B, t2, t2, 24))
            if name == "lb":
                p.alu(imm(0x09B, t3, t2, 7))
                p.alu(imm(0x093, t3, t3, 8))
                p.alu(rr(0x130, t2, t2, t3))
            p.alu(rr(0x100, rd, t2, 63))
        elif name in ("lhu", "lh"):
            p.alu(imm(0x163, 62, t1, 1))
            p.br_cc(4, f"{pfx}_ha")
            p.alu(0x1FF00000)                # misaligned halfword -> rollback!
            p.label(f"{pfx}_ha")
            p.alu(imm(0x123, t2, t1, -4))
            p.memory(rr(0x50, t2, 20, t2))
            p.alu(imm(0x163, 62, t1, 2))
            p.br_cc(4, f"{pfx}_h16")
            p.alu(imm(0x09B, t2, t2, 16))
            p.label(f"{pfx}_h16")
            p.alu(imm(0x093, t2, t2, 16))
            p.alu(imm(0x09B, t2, t2, 16))
            if name == "lh":
                p.alu(imm(0x09B, t3, t2, 15))
                p.alu(imm(0x093, t3, t3, 16))
                p.alu(rr(0x130, t2, t2, t3))
            p.alu(rr(0x100, rd, t2, 63))
        elif name == "sb":
            p.alu(imm(0x123, t2, t1, -4))
            p.alu(imm(0x123, t3, t1, 3))
            p.memory(rr(0x50, t4, 20, t2))
            p.alu(imm(0x093, t5, rs2, 24))
            p.alu(imm(0x09B, t5, t5, 24))
            p.long(t6, 63, 0xFF)
            p.alu(imm(0x163, 62, t3, 2))
            p.br_cc(4, f"{pfx}_sb16")
            p.alu(imm(0x093, t5, t5, 16))
            p.alu(imm(0x093, t6, t6, 16))
            p.label(f"{pfx}_sb16")
            p.alu(imm(0x163, 62, t3, 1))
            p.br_cc(4, f"{pfx}_sb8")
            p.alu(imm(0x093, t5, t5, 8))
            p.alu(imm(0x093, t6, t6, 8))
            p.label(f"{pfx}_sb8")
            p.long(t7, 63, MASK)
            p.alu(rr(0x118, t6, t6, t7))
            p.alu(rr(0x120, t4, t4, t6))
            p.alu(rr(0x138, t4, t4, t5))
            p.memory(rr(0x44, 28, t4, t2))
        elif name == "sh":
            p.alu(imm(0x163, 62, t1, 1))
            p.br_cc(4, f"{pfx}_sha")
            p.alu(0x1FF00000)                # misaligned halfword -> rollback!
            p.label(f"{pfx}_sha")
            p.alu(imm(0x123, t2, t1, -4))
            p.memory(rr(0x50, t4, 20, t2))
            p.alu(imm(0x093, t5, rs2, 16))
            p.alu(imm(0x09B, t5, t5, 16))
            p.long(t6, 63, 0xFFFF)
            p.alu(imm(0x163, 62, t1, 2))
            p.br_cc(4, f"{pfx}_sh16")
            p.alu(imm(0x093, t5, t5, 16))
            p.alu(imm(0x093, t6, t6, 16))
            p.label(f"{pfx}_sh16")
            p.long(t7, 63, MASK)
            p.alu(rr(0x118, t6, t6, t7))
            p.alu(rr(0x120, t4, t4, t6))
            p.alu(rr(0x138, t4, t4, t5))
            p.memory(rr(0x44, 28, t4, t2))
        return False
    if name in BRANCH.values():
        taken_pc = (pc + op.imm) & MASK
        fall_pc = (pc + op.size) & MASK
        p.alu(rr(0x170, 62, rs1, rs2))
        p.long(BLK_NEXT_PC, 63, fall_pc)
        p.br_cc(BRANCH_CC[name] ^ 1, f"{pfx}_nt")
        if taken_pc & align_mask:
            # Force TM5 stop so rollback + precise misaligned trap fires!
            p.alu(0x1FF00000)
        else:
            p.long(BLK_NEXT_PC, 63, taken_pc)
        p.label(f"{pfx}_nt")
        return True
    if name == "jal":
        target = (pc + op.imm) & MASK
        if target & align_mask:
            p.alu(0x1FF00000)
            return True
        p.long(rd, 63, (pc + op.size) & MASK)
        p.long(BLK_NEXT_PC, 63, target)
        return True
    if name == "jalr":
        # Compute target from old rs1 BEFORE writing rd (handles jalr x1, 0(x1))!
        p.long(t0, rs1, op.imm)
        p.alu(imm(0x123, t0, t0, -2))
        if align_mask == 3:
            p.alu(imm(0x163, 62, t0, 3))
            p.br_cc(4, f"{pfx}_ok")
            p.alu(0x1FF00000)
            p.label(f"{pfx}_ok")
        p.long(rd, 63, (pc + op.size) & MASK)
        p.alu(rr(0x100, BLK_NEXT_PC, t0, 63))
        return True
    raise ValueError("unsupported block op: " + name)


class QemuTM5Daemon:
    """Persistent binary-framed client to `qemu-system-tm5 -M tm5-test,daemon=on`.

    Caches each compiled TM5 block's bytes once in QEMU's daemon table (`op=1`) and
    executes cached blocks via a 272-byte request / 280-byte response (`op=2`).
    """

    _INSTALL_HDR = struct.Struct("<III")
    _INSTALL_RSP = struct.Struct("<I")
    _EXEC_REQ = struct.Struct("<IIIIIQ62I")
    _EXEC_RSP = struct.Struct("<IIQQQ62I")
    MAX_BLOCKS = 16384

    def __init__(self, qemu_path: str | Path, *, ram_file: Path | None = None):
        self.qemu_path = Path(qemu_path)
        self.ram_file = Path(ram_file) if ram_file is not None else None
        mopt = "tm5-test,daemon=on"
        if self.ram_file is not None:
            mopt += f",ram-file={self.ram_file}"
        cmd = [
            str(self.qemu_path), "-M", mopt,
            "-accel", "tcg", "-nodefaults", "-display", "none",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._in = self.proc.stdin
        self._out = self.proc.stdout
        self._installed: dict[bytes, int] = {}
        self._next_id = 1
        self._epoch = 0

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            chunk = self._out.read(n - got)
            if not chunk:
                err = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
                raise RuntimeError(f"qemu-system-tm5 daemon EOF (rc={self.proc.poll()}): {err[-400:]}")
            view[got:got + len(chunk)] = chunk
            got += len(chunk)
        return bytes(buf)

    def _install(self, code: bytes) -> int:
        bid = self._installed.get(code)
        if bid is not None:
            return bid
        if self._next_id >= self.MAX_BLOCKS:
            self._installed.clear()
            self._next_id = 1
            self._epoch += 1
        bid = self._next_id
        self._next_id += 1
        self._in.write(self._INSTALL_HDR.pack(1, bid, len(code)) + code)
        (rc,) = self._INSTALL_RSP.unpack(self._read_exact(self._INSTALL_RSP.size))
        if rc != 0:
            raise RuntimeError(f"qemu-system-tm5 daemon install failed rc={rc}")
        self._installed[code] = bid
        return bid

    def exec_block(
        self,
        code: bytes,
        regs: dict[int, int],
        *,
        data_base: int = 0,
        budget: int = 4096,
    ) -> tuple[int, int, int, int, tuple[int, ...]]:
        """Execute native TM5 `code` in real `qemu-system-tm5`; return (status, pc, bundles, commits, regs62)."""
        bid = self._install(code)
        init_mask = 0
        reg_vals = [0] * 62
        for idx, val in regs.items():
            if 0 <= idx < 62:
                init_mask |= 1 << idx
                reg_vals[idx] = val & MASK
        req = self._EXEC_REQ.pack(2, bid, len(code), budget, data_base & MASK, init_mask, *reg_vals)
        self._in.write(req)
        unpacked = self._EXEC_RSP.unpack(self._read_exact(self._EXEC_RSP.size))
        status, pc, bundles, commits, _out_mask = unpacked[:5]
        return status, pc, bundles, commits, unpacked[5:]

    def exec_compiled(
        self,
        block: CompiledBlock,
        guest_regs: list[int],
        *,
        budget: int = 4096,
    ) -> tuple[int, int, int, int, tuple[int, ...]]:
        """Fast-path execution of a `CompiledBlock` with cached daemon ID & flat register pack."""
        if block.qemu_epoch != self._epoch:
            block.qemu_id = self._install(block.code)
            block.qemu_epoch = self._epoch
        req = self._EXEC_REQ.pack(
            2, block.qemu_id, len(block.code), budget, 0, _BLK_INIT_MASK,
            0, *guest_regs[1:32],
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            block.win_va, block.win_size, block.win_ram_off,
            0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
        self._in.write(req)
        unpacked = self._EXEC_RSP.unpack(self._read_exact(self._EXEC_RSP.size))
        status, pc, bundles, commits, _out_mask = unpacked[:5]
        return status, pc, bundles, commits, unpacked[5:]

    def close(self) -> None:
        for stream in (self._in, self._out, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self) -> QemuTM5Daemon:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class BlockTranslator:
    """Speculative basic-block RV32GC -> TM5 native compiler with Tcache & rollback replay."""

    def __init__(self, *, max_insns: int = 32, trace=None, qemu: QemuTM5Daemon | None = None):
        self.max_insns = max_insns
        self.trace = trace
        self.qemu = qemu
        self.tcache: dict[tuple[int, int, int, int], CompiledBlock | None] = {}
        self._rollback_counts: dict[tuple[int, int], int] = {}
        self._nomem_pcs: set[tuple[int, int]] = set()
        self.single = Native(trace=trace)
        self.hits = 0
        self.misses = 0
        self.rollbacks = 0
        self.single_steps = 0
        self.blocks_executed = 0
        self.native_bundles = 0
        self.histogram = Counter()

    def invalidate(self) -> None:
        self.tcache.clear()
        self._rollback_counts.clear()
        self._nomem_pcs.clear()

    def _can_compile_op(self, op: Op, *, allow_mem: bool) -> bool:
        n = op.name
        if n in ("lui", "auipc", "fence") or n in _BLOCK_ALU_IMM or n in _BLOCK_ALU_RR or n in MULDIV or n in _BLOCK_TERM:
            return True
        if allow_mem and n in _BLOCK_INT_MEM:
            return True
        return False

    def compile_block(self, state: State, start_pc: int, *, force_no_mem: bool = False) -> CompiledBlock | None:
        """Decode up to `max_insns` straight-line guest ops and compile into one speculative TM5 block."""
        exts = state.extensions
        ext_set = _ext_set(exts)
        align_mask = 1 if "C" in ext_set else 3
        win = None if (force_no_mem or (start_pc, state.priv) in self._nomem_pcs) else _sv32_linear_window(state)
        # Direct native RAM access inside a block is safe when we have a verified linear window
        # backed by qemu's mmap ram-file (or small flat RAM in unit tests).
        allow_mem = win is not None and (
            (self.qemu is not None and self.qemu.ram_file is not None)
            or (self.qemu is None and (state.mmio is None or len(state.ram) <= (8 << 20)))
        )
        ops: list[tuple[int, Op]] = []
        pc = start_pc
        start_page = start_pc >> 12

        for _ in range(self.max_insns):
            if (pc >> 12) != start_page and ops:
                break
            try:
                if "C" in ext_set:
                    op = fetch_decode(lambda a: state.read(a, 2, "instruction"), pc, extensions=exts)
                else:
                    op = decode(state.read(pc, 4, "instruction"), extensions=exts)
            except Trap:
                break
            if not self._can_compile_op(op, allow_mem=allow_mem):
                break
            ops.append((pc, op))
            pc = (pc + op.size) & MASK
            if op.name in _BLOCK_TERM:
                break

        if not ops:
            return None

        # Emit speculative bundles (commit_default=False); only the final commit bundle publishes state!
        p = Program(commit_default=False)
        has_mem = False
        ended_with_term = False
        for idx, (op_pc, op) in enumerate(ops):
            if op.name in _BLOCK_INT_MEM:
                has_mem = True
            ended_with_term = _emit_block_op(p, op_pc, op, idx, allow_mem=allow_mem, align_mask=align_mask)
        if not ended_with_term:
            p.long(BLK_NEXT_PC, 63, pc)
        # Final committing bundle: atomically commits all register updates & pending RAM stores!
        p.long(BLK_RETIRED, 63, len(ops), commit=True)
        code = p.finalize(0)
        win_va, win_size, win_ram_off = win if win is not None else (0, 0, 0)
        return CompiledBlock(start_pc, ops, code, p, has_mem, win_va, win_size, win_ram_off)

    def step_block(self, state: State) -> Exit:
        """Execute one compiled TM5 basic block (or single-step fallback / precise rollback replay)."""
        key = (state.pc, state.priv, state.satp(), state.code_epoch)
        block = self.tcache.get(key)
        if block is not None:
            self.hits += 1
        else:
            block = self.compile_block(state, state.pc)
            if block is None:
                self.single_steps += 1
                return step(state, self.single)
            self.misses += 1
            self.tcache[key] = block

        if self.qemu is not None and (not block.has_memory or self.qemu.ram_file is not None):
            status, _pc, bundles, _commits, out_regs = self.qemu.exec_compiled(
                block,
                state.regs,
                budget=max(4096, len(block.code)),
            )
            if status != 0:
                self.rollbacks += 1
                if block.has_memory:
                    pc_key = (state.pc, state.priv)
                    cnt = self._rollback_counts.get(pc_key, 0) + 1
                    self._rollback_counts[pc_key] = cnt
                    if cnt >= 2:
                        self._nomem_pcs.add(pc_key)
                        nomem = self.compile_block(state, state.pc, force_no_mem=True)
                        if nomem is not None:
                            self.tcache[key] = nomem
                        else:
                            self.tcache.pop(key, None)
                last_exit = None
                for _ in range(len(block.ops)):
                    self.single_steps += 1
                    last_exit = step(state, self.single)
                    if last_exit.trap:
                        return last_exit
                assert last_exit is not None
                return last_exit
            self.blocks_executed += 1
            self.native_bundles += bundles
            state.regs[1:32] = out_regs[1:32]
            prev_pc = state.pc
            state.pc = out_regs[BLK_NEXT_PC]
            count = out_regs[BLK_RETIRED]
            state.retired += count
            state.time_ticks += count
            return Exit(prev_pc, state.pc, block.ops[-1][1].name)

        # Populate TM5 registers r1..r31 directly from guest x1..x31.
        regs = {i: state.regs[i] for i in range(1, 32)}
        regs[BLK_WIN_VA] = block.win_va
        regs[BLK_WIN_SIZE] = block.win_size
        regs[BLK_WIN_RAM_OFF] = block.win_ram_off

        mem = Memory()
        mem.map(CODE, 0, block.code)
        if block.has_memory:
            mem.map(RAM, 0, state.ram)
        cpu = CPU(mem, 0, regs, trace=self.trace)
        try:
            cpu.run((len(block.code),), budget=max(4096, len(block.code)))
        except Stop:
            # Speculative trap inside block: roll back TM5 shadow state & pending store buffer,
            # then replay single-step so every preceding instruction commits and the trap is precise!
            cpu.rollback()
            self.rollbacks += 1
            last_exit = None
            for _ in range(len(block.ops)):
                self.single_steps += 1
                last_exit = step(state, self.single)
                if last_exit.trap:
                    return last_exit
            assert last_exit is not None
            return last_exit

        # Block committed cleanly! Publish native TM5 registers & committed RAM back to guest state.
        self.blocks_executed += 1
        self.native_bundles += cpu.steps
        self.histogram.update(cpu.counts)
        for i in range(1, 32):
            state.regs[i] = cpu.read_reg(i)
        if block.has_memory:
            state.ram[:] = mem.read(RAM, 0, len(state.ram))
        prev_pc = state.pc
        state.pc = cpu.read_reg(BLK_NEXT_PC)
        count = cpu.read_reg(BLK_RETIRED)
        state.retired += count
        state.time_ticks += count
        return Exit(prev_pc, state.pc, block.ops[-1][1].name)

    def run_blocks(self, state: State, *, budget: int) -> Exit:
        """Run compiled TM5 blocks until a guest trap or `budget` retired guest instructions."""
        start_retired = state.retired
        while state.retired - start_retired < budget:
            ex = self.step_block(state)
            if ex.trap:
                return ex
        raise RuntimeError("guest instruction budget exhausted")


def main():
    """Compare a bounded little-endian instruction stream from local memory."""
    import argparse
    import json
    from dataclasses import asdict
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", type=Path,
                        help="flat RV32I/GC image, or use the built-in sum and trap demo")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--extensions", default="I", help="ISA extensions: I (default) or GC")
    parser.add_argument("--blocks", action="store_true", help="use speculative BlockTranslator + Tcache")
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
    ref, actual = [State(bytearray(code.ljust(65536, b"\0")), extensions=args.extensions) for _ in range(2)]
    interpreter = Reference()
    trace_fn = (lambda line: print(line, file=sys.stderr)) if args.native_trace else None
    if args.blocks:
        bt = BlockTranslator(trace=trace_fn)
        res_blk = bt.run_blocks(actual, budget=args.budget)
        from rv32_frontend import run as run_ref
        res_ref = run_ref(ref, interpreter, budget=args.budget)
        if res_blk.trap != res_ref.trap or actual != ref:
            raise RuntimeError(f"block translator disagreement at {ref.pc:#x}")
        print(json.dumps({
            "trap": res_blk.trap, "retired": actual.retired,
            "tcache_hits": bt.hits, "tcache_misses": bt.misses,
            "rollbacks": bt.rollbacks, "native_bundles": bt.native_bundles,
        }, sort_keys=True))
        return 0
    native = Native(trace_fn)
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
