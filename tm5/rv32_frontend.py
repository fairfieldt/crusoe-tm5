"""Single-hart RV32I frontend contract for offline TM5 execution.

The result is published only at retirement. All PCs and addresses here are
guest values. No privileged operations, CMS-private ABI or device access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

MASK = 0xFFFFFFFF


def sext(value, bits):
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


class Trap(Exception):
    def __init__(self, reason, value=0):
        self.reason, self.value = reason, value
        super().__init__(reason, value)


@dataclass(frozen=True)
class Op:
    name: str
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    imm: int = 0


@dataclass(frozen=True)
class Exit:
    pc: int
    next_pc: int
    op: str
    result: tuple[int, int] | None = None
    store: tuple[int, bytes] | None = None
    trap: tuple[str, int] | None = None


RR = ("add", "sll", "slt", "sltu", "xor", "srl", "or", "and")
BRANCH = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
LOAD = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}
STORE = {0: "sb", 1: "sh", 2: "sw"}
WIDTH = {"lb": 1, "lbu": 1, "lh": 2, "lhu": 2, "lw": 4, "sb": 1, "sh": 2, "sw": 4}


def decode(w):
    opcode = w & 127
    rd, f, a, b = w >> 7 & 31, w >> 12 & 7, w >> 15 & 31, w >> 20 & 31
    high = w >> 25
    imm = sext(w >> 20, 12)
    if opcode in (0x37, 0x17):
        return Op("lui" if opcode == 0x37 else "auipc", rd, imm=w & 0xFFFFF000)
    if opcode == 0x6F:
        offset = ((w >> 31) << 20 | (w & 0xFF000) | ((w >> 20) & 1) << 11
                  | ((w >> 21) & 0x3FF) << 1)
        return Op("jal", rd, imm=sext(offset, 21))
    if opcode == 0x67 and not f:
        return Op("jalr", rd, a, imm=imm)
    if opcode == 0x63 and f in BRANCH:
        offset = (w >> 31) << 12 | (rd & 1) << 11 | (high & 63) << 5 | (rd & 30)
        return Op(BRANCH[f], 0, a, b, sext(offset, 13))
    if opcode == 3 and f in LOAD:
        return Op(LOAD[f], rd, a, imm=imm)
    if opcode == 0x23 and f in STORE:
        return Op(STORE[f], 0, a, b, sext(high << 5 | rd, 12))
    if opcode == 0x13:
        if f not in (1, 5):
            return Op("sltiu" if f == 3 else RR[f] + "i", rd, a, imm=imm)
        if not high or (f == 5 and high == 32):
            return Op("srai" if high else RR[f] + "i", rd, a, imm=b)
    if opcode == 0x33:
        if not high:
            return Op(RR[f], rd, a, b)
        if high == 32 and f in (0, 5):
            return Op("sub" if f == 0 else "sra", rd, a, b)
    if opcode == 0x0F and f == 0:
        return Op("fence")
    if w in (0x73, 0x100073):
        return Op("ecall" if w == 0x73 else "ebreak")
    raise Trap("illegal-instruction", w)


@dataclass
class State:
    ram: bytearray
    pc: int = 0
    regs: list[int] = field(default_factory=lambda: [0] * 32)
    retired: int = 0

    def __post_init__(self):
        if (len(self.regs) != 32 or self.regs[0] != 0
                or any(not 0 <= v <= MASK for v in [*self.regs, self.pc])):
            raise ValueError("invalid RV32I state")

    def check(self, addr, width, access):
        if addr % width:
            raise Trap(access + "-misaligned", addr)
        if addr < 0 or addr + width > len(self.ram):
            raise Trap(access + "-access", addr)

    def read(self, addr, width, access):
        self.check(addr, width, access)
        return int.from_bytes(self.ram[addr:addr + width], "little")


class Backend(Protocol):
    def evaluate(self, state: State, op: Op) -> Exit:
        """Read state without side effects. Raise Trap for guest exceptions."""
        ...


def complete(state, op, value=0, *, target=None, store=None):
    fallthrough = (state.pc + 4) & MASK
    dest = fallthrough if target is None else target & MASK
    if dest & 3:
        raise Trap("instruction-misaligned", dest)
    result = (op.rd, value & MASK) if op.rd else None
    return Exit(state.pc, dest, op.name, result, store)


class Reference:
    """Straight-line integer semantics, independent of the native emitter."""

    def evaluate(self, state, op):
        a, b, pc, name = state.regs[op.rs1], state.regs[op.rs2], state.pc, op.name
        if name in ("ecall", "ebreak"):
            raise Trap(name)
        if name == "fence":
            return complete(state, op)
        if name in ("lui", "auipc"):
            return complete(state, op, op.imm + (pc if name == "auipc" else 0))
        if name in ("jal", "jalr"):
            target = pc + op.imm if name == "jal" else (a + op.imm) & ~1
            return complete(state, op, pc + 4, target=target)
        if name in BRANCH.values():
            take = {"beq": a == b, "bne": a != b, "blt": sext(a, 32) < sext(b, 32),
                    "bge": sext(a, 32) >= sext(b, 32), "bltu": a < b, "bgeu": a >= b}
            return complete(state, op, target=pc + op.imm if take[name] else None)
        if name in WIDTH:
            addr, width = (a + op.imm) & MASK, WIDTH[name]
            if name in STORE.values():
                state.check(addr, width, "store")
                return complete(state, op, store=(addr, b.to_bytes(4, "little")[:width]))
            v = state.read(addr, width, "load")
            return complete(state, op, sext(v, width * 8) if name in ("lb", "lh") else v)
        if name.endswith("i") or name == "sltiu":
            name, b = ("sltu" if name == "sltiu" else name[:-1]), op.imm & MASK
        shift = b & 31
        values = {"add": a + b, "sub": a - b, "sll": a << shift,
                  "slt": int(sext(a, 32) < sext(b, 32)), "sltu": int(a < b),
                  "xor": a ^ b, "srl": a >> shift, "sra": sext(a, 32) >> shift,
                  "or": a | b, "and": a & b}
        return complete(state, op, values[name])


def step(state: State, backend: Backend) -> Exit:
    """Fetch, decode, evaluate and retire exactly one operation or precise trap."""
    name = "fetch"
    try:
        word = state.read(state.pc, 4, "instruction")
        name = "decode"
        op = decode(word)
        name = op.name
        result = backend.evaluate(state, op)
    except Trap as exc:
        return Exit(state.pc, state.pc, name, trap=(exc.reason, exc.value))
    if result.store is not None:
        addr, data = result.store
        state.ram[addr:addr + len(data)] = data
    if result.result is not None:
        reg, value = result.result
        state.regs[reg] = value
    state.pc = result.next_pc
    state.retired += 1
    return result


def run(state, backend, *, budget):
    for _ in range(budget):
        result = step(state, backend)
        if result.trap:
            return result
    raise RuntimeError("guest instruction budget exhausted")
