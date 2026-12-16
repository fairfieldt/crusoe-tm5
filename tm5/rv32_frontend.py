"""Single-hart RV32I / RV32GC + Sv32 frontend contract for offline TM5 execution.

Preserves the Gate 2 flat-RAM RV32I contract (`State`, `decode`, `Reference`, `step`,
`run`) by default while extending decoding, architectural state, Sv32 paging, CSRs,
and privileged trap semantics to full RV32GC (IMAFDC + Zicsr + Zifencei + S-mode).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import struct
from typing import Protocol

MASK = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
NAN_BOX = 0xFFFFFFFF00000000
CANON_NAN_S = 0x7FC00000
CANON_NAN_D = 0x7FF8000000000000

PRIV_U = 0
PRIV_S = 1
PRIV_M = 3

# Supervisor CSR addresses used by RV32GC / Dross.
CSR_FFLAGS = 0x001
CSR_FRM = 0x002
CSR_FCSR = 0x003
CSR_SEED = 0x015
CSR_SSTATUS = 0x100
CSR_SIE = 0x104
CSR_STVEC = 0x105
CSR_SCOUNTEREN = 0x106
CSR_SENVCFG = 0x10A
CSR_SSCRATCH = 0x140
CSR_SEPC = 0x141
CSR_SCAUSE = 0x142
CSR_STVAL = 0x143
CSR_SIP = 0x144
CSR_SATP = 0x180
CSR_CYCLE = 0xC00
CSR_TIME = 0xC01
CSR_INSTRET = 0xC02
CSR_CYCLEH = 0xC80
CSR_TIMEH = 0xC81
CSR_INSTRETH = 0xC82

# sstatus bits
SSTATUS_SIE = 1 << 1
SSTATUS_SPIE = 1 << 5
SSTATUS_SPP = 1 << 8
SSTATUS_FS = 3 << 13
SSTATUS_SUM = 1 << 18
SSTATUS_MXR = 1 << 19
SSTATUS_SD = 1 << 31
SSTATUS_MASK = SSTATUS_SIE | SSTATUS_SPIE | SSTATUS_SPP | SSTATUS_FS | SSTATUS_SUM | SSTATUS_MXR

# sie / sip bits
IRQ_SSIP = 1 << 1
IRQ_STIP = 1 << 5
IRQ_SEIP = 1 << 9

# Cause numbers (XLEN = 32)
CAUSE_INSN_MISALIGNED = 0
CAUSE_INSN_ACCESS = 1
CAUSE_ILLEGAL_INSN = 2
CAUSE_BREAKPOINT = 3
CAUSE_LOAD_MISALIGNED = 4
CAUSE_LOAD_ACCESS = 5
CAUSE_STORE_MISALIGNED = 6
CAUSE_STORE_ACCESS = 7
CAUSE_ECALL_U = 8
CAUSE_ECALL_S = 9
CAUSE_INSN_PAGE_FAULT = 12
CAUSE_LOAD_PAGE_FAULT = 13
CAUSE_STORE_PAGE_FAULT = 15
CAUSE_IRQ_BIT = 0x80000000

TRAP_CAUSE = {
    "instruction-misaligned": CAUSE_INSN_MISALIGNED,
    "instruction-access": CAUSE_INSN_ACCESS,
    "illegal-instruction": CAUSE_ILLEGAL_INSN,
    "ebreak": CAUSE_BREAKPOINT,
    "load-misaligned": CAUSE_LOAD_MISALIGNED,
    "load-access": CAUSE_LOAD_ACCESS,
    "store-misaligned": CAUSE_STORE_MISALIGNED,
    "store-access": CAUSE_STORE_ACCESS,
    "ecall": CAUSE_ECALL_U,
    "instruction-page-fault": CAUSE_INSN_PAGE_FAULT,
    "load-page-fault": CAUSE_LOAD_PAGE_FAULT,
    "store-page-fault": CAUSE_STORE_PAGE_FAULT,
}


def sext(value: int, bits: int) -> int:
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


class Trap(Exception):
    def __init__(self, reason: str, value: int = 0):
        self.reason, self.value = reason, value
        super().__init__(reason, value)


@dataclass(frozen=True)
class Op:
    name: str
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    imm: int = 0
    size: int = 4
    csr: int = 0
    rm: int = 0
    rs3: int = 0
    aq: bool = False
    rl: bool = False


@dataclass(frozen=True)
class Exit:
    pc: int
    next_pc: int
    op: str
    result: tuple[int, int] | None = None
    store: tuple[int, bytes] | None = None
    trap: tuple[str, int] | None = None
    fresult: tuple[int, int] | None = None


RR = ("add", "sll", "slt", "sltu", "xor", "srl", "or", "and")
MULDIV = ("mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu")
BRANCH = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
LOAD = {0: "lb", 1: "lh", 2: "lw", 4: "lbu", 5: "lhu"}
STORE = {0: "sb", 1: "sh", 2: "sw"}
WIDTH = {"lb": 1, "lbu": 1, "lh": 2, "lhu": 2, "lw": 4, "sb": 1, "sh": 2, "sw": 4,
         "flw": 4, "fld": 8, "fsw": 4, "fsd": 8}
AMO_OPS = {
    0x00: "amoadd.w", 0x01: "amoswap.w", 0x02: "lr.w", 0x03: "sc.w",
    0x04: "amoxor.w", 0x08: "amoor.w", 0x0C: "amoand.w",
    0x10: "amomin.w", 0x14: "amomax.w", 0x18: "amominu.w", 0x1C: "amomaxu.w",
}
CSR_OPS = {1: "csrrw", 2: "csrrs", 3: "csrrc", 5: "csrrwi", 6: "csrrsi", 7: "csrrci"}


@lru_cache(maxsize=32)
def _ext_set(extensions: str) -> frozenset[str]:
    if extensions == "GC":
        return frozenset({"I", "M", "A", "F", "D", "C", "Zicsr", "Zifencei", "S"})
    if extensions == "I":
        return frozenset({"I"})
    out = set()
    for part in extensions.split("_"):
        if part in ("Zicsr", "Zifencei"):
            out.add(part)
        else:
            for ch in part:
                if ch == "G":
                    out.update({"I", "M", "A", "F", "D", "Zicsr", "Zifencei"})
                else:
                    out.add(ch)
    return frozenset(out)


def decode_compressed(hw: int, *, extensions: str = "GC") -> Op:
    """Decode a 16-bit RV32C instruction into its canonical expanded `Op(size=2)`."""
    exts = _ext_set(extensions)
    if "C" not in exts:
        raise Trap("illegal-instruction", hw)
    quad = hw & 3
    f3 = (hw >> 13) & 7
    if quad == 0:
        rd_p = 8 + ((hw >> 2) & 7)
        rs1_p = 8 + ((hw >> 7) & 7)
        if f3 == 0:
            nzuimm = (((hw >> 11) & 3) << 4 | ((hw >> 7) & 0xF) << 6
                      | ((hw >> 6) & 1) << 2 | ((hw >> 5) & 1) << 3)
            if nzuimm == 0:
                raise Trap("illegal-instruction", hw)
            return Op("addi", rd_p, 2, 0, nzuimm, size=2)
        if f3 == 1 and "D" in exts:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 5) & 3) << 6)
            return Op("fld", rd_p, rs1_p, 0, uimm, size=2)
        if f3 == 2:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2) | (((hw >> 5) & 1) << 6)
            return Op("lw", rd_p, rs1_p, 0, uimm, size=2)
        if f3 == 3 and "F" in exts:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2) | (((hw >> 5) & 1) << 6)
            return Op("flw", rd_p, rs1_p, 0, uimm, size=2)
        if f3 == 5 and "D" in exts:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 5) & 3) << 6)
            return Op("fsd", 0, rs1_p, rd_p, uimm, size=2)
        if f3 == 6:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2) | (((hw >> 5) & 1) << 6)
            return Op("sw", 0, rs1_p, rd_p, uimm, size=2)
        if f3 == 7 and "F" in exts:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2) | (((hw >> 5) & 1) << 6)
            return Op("fsw", 0, rs1_p, rd_p, uimm, size=2)
        raise Trap("illegal-instruction", hw)
    if quad == 1:
        rd = (hw >> 7) & 31
        rd_p = 8 + ((hw >> 7) & 7)
        rs2_p = 8 + ((hw >> 2) & 7)
        ci_imm = sext((((hw >> 12) & 1) << 5) | ((hw >> 2) & 31), 6)
        if f3 == 0:
            return Op("addi", rd, rd, 0, ci_imm, size=2)
        if f3 in (1, 5):
            cj = (((hw >> 12) & 1) << 11 | ((hw >> 11) & 1) << 4
                  | ((hw >> 9) & 3) << 8 | ((hw >> 8) & 1) << 10
                  | ((hw >> 7) & 1) << 6 | ((hw >> 6) & 1) << 7
                  | ((hw >> 3) & 7) << 1 | ((hw >> 2) & 1) << 5)
            return Op("jal", 1 if f3 == 1 else 0, 0, 0, sext(cj, 12), size=2)
        if f3 == 2:
            return Op("addi", rd, 0, 0, ci_imm, size=2)
        if f3 == 3:
            if rd == 2:
                nzimm = sext((((hw >> 12) & 1) << 9 | ((hw >> 6) & 1) << 4
                              | ((hw >> 5) & 1) << 6 | ((hw >> 3) & 3) << 7
                              | ((hw >> 2) & 1) << 5), 10)
                if nzimm == 0:
                    raise Trap("illegal-instruction", hw)
                return Op("addi", 2, 2, 0, nzimm, size=2)
            if ci_imm == 0:
                raise Trap("illegal-instruction", hw)
            return Op("lui", rd, 0, 0, (ci_imm << 12) & MASK, size=2)
        if f3 == 4:
            sub = (hw >> 10) & 3
            if sub in (0, 1):
                if (hw >> 12) & 1:
                    raise Trap("illegal-instruction", hw)
                return Op("srli" if sub == 0 else "srai", rd_p, rd_p, 0, (hw >> 2) & 31, size=2)
            if sub == 2:
                return Op("andi", rd_p, rd_p, 0, ci_imm, size=2)
            if (hw >> 12) & 1:
                raise Trap("illegal-instruction", hw)
            op2 = ("sub", "xor", "or", "and")[(hw >> 5) & 3]
            return Op(op2, rd_p, rd_p, rs2_p, 0, size=2)
        if f3 in (6, 7):
            cb = (((hw >> 12) & 1) << 8 | ((hw >> 10) & 3) << 3
                  | ((hw >> 5) & 3) << 6 | ((hw >> 3) & 3) << 1
                  | ((hw >> 2) & 1) << 5)
            return Op("beq" if f3 == 6 else "bne", 0, rd_p, 0, sext(cb, 9), size=2)
        raise Trap("illegal-instruction", hw)
    if quad == 2:
        rd = (hw >> 7) & 31
        rs2 = (hw >> 2) & 31
        if f3 == 0:
            if (hw >> 12) & 1:
                raise Trap("illegal-instruction", hw)
            return Op("slli", rd, rd, 0, rs2, size=2)
        if f3 == 1 and "D" in exts:
            uimm = (((hw >> 12) & 1) << 5) | (((hw >> 5) & 3) << 3) | (((hw >> 2) & 7) << 6)
            return Op("fld", rd, 2, 0, uimm, size=2)
        if f3 == 2:
            if rd == 0:
                raise Trap("illegal-instruction", hw)
            uimm = (((hw >> 12) & 1) << 5) | (((hw >> 4) & 7) << 2) | (((hw >> 2) & 3) << 6)
            return Op("lw", rd, 2, 0, uimm, size=2)
        if f3 == 3 and "F" in exts:
            uimm = (((hw >> 12) & 1) << 5) | (((hw >> 4) & 7) << 2) | (((hw >> 2) & 3) << 6)
            return Op("flw", rd, 2, 0, uimm, size=2)
        if f3 == 4:
            bit12 = (hw >> 12) & 1
            if not bit12:
                if rs2 == 0:
                    if rd == 0:
                        raise Trap("illegal-instruction", hw)
                    return Op("jalr", 0, rd, 0, 0, size=2)
                return Op("add", rd, 0, rs2, 0, size=2)
            if rs2 == 0 and rd == 0:
                return Op("ebreak", size=2)
            if rs2 == 0:
                return Op("jalr", 1, rd, 0, 0, size=2)
            return Op("add", rd, rd, rs2, 0, size=2)
        if f3 == 5 and "D" in exts:
            uimm = (((hw >> 10) & 7) << 3) | (((hw >> 7) & 7) << 6)
            return Op("fsd", 0, 2, rs2, uimm, size=2)
        if f3 == 6:
            uimm = (((hw >> 9) & 15) << 2) | (((hw >> 7) & 3) << 6)
            return Op("sw", 0, 2, rs2, uimm, size=2)
        if f3 == 7 and "F" in exts:
            uimm = (((hw >> 9) & 15) << 2) | (((hw >> 7) & 3) << 6)
            return Op("fsw", 0, 2, rs2, uimm, size=2)
        raise Trap("illegal-instruction", hw)
    raise Trap("illegal-instruction", hw)


def decode(w: int, *, extensions: str = "I") -> Op:
    """Decode a 32-bit RISC-V instruction word under the selected extension set."""
    exts = _ext_set(extensions)
    opcode = w & 127
    rd, f, a, b = (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31, (w >> 20) & 31
    high = w >> 25
    imm = sext(w >> 20, 12)
    if opcode in (0x37, 0x17):
        return Op("lui" if opcode == 0x37 else "auipc", rd, imm=w & 0xFFFFF000)
    if opcode == 0x6F:
        offset = (((w >> 31) << 20) | (w & 0xFF000) | (((w >> 20) & 1) << 11)
                  | (((w >> 21) & 0x3FF) << 1))
        return Op("jal", rd, imm=sext(offset, 21))
    if opcode == 0x67 and not f:
        return Op("jalr", rd, a, imm=imm)
    if opcode == 0x63 and f in BRANCH:
        offset = ((w >> 31) << 12) | ((rd & 1) << 11) | ((high & 63) << 5) | (rd & 30)
        return Op(BRANCH[f], 0, a, b, sext(offset, 13))
    if opcode == 3 and f in LOAD:
        return Op(LOAD[f], rd, a, imm=imm)
    if opcode == 0x23 and f in STORE:
        return Op(STORE[f], 0, a, b, sext((high << 5) | rd, 12))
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
        if high == 1 and "M" in exts:
            return Op(MULDIV[f], rd, a, b)
    if opcode == 0x0F:
        if f == 0:
            return Op("fence")
        if f == 1 and "Zifencei" in exts:
            return Op("fence.i")
    if opcode == 0x2F and "A" in exts and f == 2:
        funct5 = (w >> 27) & 31
        aq, rl = bool((w >> 26) & 1), bool((w >> 25) & 1)
        if funct5 in AMO_OPS:
            if funct5 == 0x02 and b != 0:
                raise Trap("illegal-instruction", w)
            return Op(AMO_OPS[funct5], rd, a, b, aq=aq, rl=rl)
    if opcode == 0x07:
        if f == 2 and "F" in exts:
            return Op("flw", rd, a, imm=imm)
        if f == 3 and "D" in exts:
            return Op("fld", rd, a, imm=imm)
    if opcode == 0x27:
        simm = sext((high << 5) | rd, 12)
        if f == 2 and "F" in exts:
            return Op("fsw", 0, a, b, simm)
        if f == 3 and "D" in exts:
            return Op("fsd", 0, a, b, simm)
    if opcode in (0x43, 0x47, 0x4B, 0x4F):
        fmt = (w >> 25) & 3
        rs3 = (w >> 27) & 31
        if (fmt == 0 and "F" in exts) or (fmt == 1 and "D" in exts):
            sfx = ".s" if fmt == 0 else ".d"
            base = {0x43: "fmadd", 0x47: "fmsub", 0x4B: "fnmsub", 0x4F: "fnmadd"}[opcode]
            return Op(base + sfx, rd, a, b, rm=f, rs3=rs3)
    if opcode == 0x53:
        fmt = high & 3
        f5 = high >> 2
        if (fmt == 0 and "F" in exts) or (fmt == 1 and "D" in exts):
            sfx = ".s" if fmt == 0 else ".d"
            if f5 in (0x00, 0x01, 0x02, 0x03):
                name = ("fadd", "fsub", "fmul", "fdiv")[f5] + sfx
                return Op(name, rd, a, b, rm=f)
            if f5 == 0x0B and b == 0:
                return Op("fsqrt" + sfx, rd, a, 0, rm=f)
            if f5 == 0x04 and f in (0, 1, 2):
                return Op(("fsgnj", "fsgnjn", "fsgnjx")[f] + sfx, rd, a, b)
            if f5 == 0x05 and f in (0, 1):
                return Op(("fmin", "fmax")[f] + sfx, rd, a, b)
            if f5 == 0x08:
                if fmt == 0 and b == 1 and "D" in exts:
                    return Op("fcvt.s.d", rd, a, 0, rm=f)
                if fmt == 1 and b == 0 and "F" in exts:
                    return Op("fcvt.d.s", rd, a, 0, rm=f)
            if f5 == 0x14 and f in (0, 1, 2):
                return Op(("fle", "flt", "feq")[f] + sfx, rd, a, b)
            if f5 == 0x18 and b in (0, 1):
                return Op(("fcvt.w" if b == 0 else "fcvt.wu") + sfx, rd, a, 0, rm=f)
            if f5 == 0x1A and b in (0, 1):
                return Op("fcvt" + sfx + (".w" if b == 0 else ".wu"), rd, a, 0, rm=f)
            if f5 == 0x1C and b == 0:
                if f == 0 and fmt == 0:
                    return Op("fmv.x.w", rd, a, 0)
                if f == 1:
                    return Op("fclass" + sfx, rd, a, 0)
            if f5 == 0x1E and b == 0 and f == 0 and fmt == 0:
                return Op("fmv.w.x", rd, a, 0)
    if opcode == 0x73:
        if w == 0x00000073:
            return Op("ecall")
        if w == 0x00100073:
            return Op("ebreak")
        if "S" in exts:
            if w == 0x10200073:
                return Op("sret")
            if w == 0x10500073:
                return Op("wfi")
            if f == 0 and high == 0x09 and rd == 0:
                return Op("sfence.vma", 0, a, b)
        if "Zicsr" in exts and f in CSR_OPS:
            csr = (w >> 20) & 0xFFF
            if f >= 5:
                return Op(CSR_OPS[f], rd, 0, 0, a, csr=csr)
            return Op(CSR_OPS[f], rd, a, 0, 0, csr=csr)
    raise Trap("illegal-instruction", w)


def fetch_decode(read_half, pc: int, *, extensions: str = "I") -> Op:
    """Fetch a 16-bit (if C enabled) or 32-bit instruction at `pc` and decode it."""
    exts = _ext_set(extensions)
    if "C" in exts:
        if pc & 1:
            raise Trap("instruction-misaligned", pc)
        lo = read_half(pc)
        if (lo & 3) != 3:
            return decode_compressed(lo, extensions=extensions)
        hi = read_half((pc + 2) & MASK)
        return decode(lo | (hi << 16), extensions=extensions)
    if pc & 3:
        raise Trap("instruction-misaligned", pc)
    lo = read_half(pc)
    hi = read_half((pc + 2) & MASK)
    return decode(lo | (hi << 16), extensions=extensions)


# --- IEEE-754 F/D helpers ---

def _f32_unpack(val: int) -> float:
    bits = (val & MASK) if (val >> 32) == 0xFFFFFFFF else CANON_NAN_S
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32_bits(val: int) -> int:
    return (val & MASK) if (val >> 32) == 0xFFFFFFFF else CANON_NAN_S


def _f32_pack(x: float) -> int:
    if math.isnan(x):
        return NAN_BOX | CANON_NAN_S
    try:
        raw = struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        raw = 0xFF800000 if math.copysign(1.0, x) < 0 else 0x7F800000
    return NAN_BOX | raw


def _f64_unpack(val: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", val & MASK64))[0]


def _f64_pack(x: float) -> int:
    if math.isnan(x):
        return CANON_NAN_D
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _fclass(x: float, bits: int, is_double: bool) -> int:
    sign = (bits >> (63 if is_double else 31)) & 1
    exp_bits = 11 if is_double else 8
    frac_bits = 52 if is_double else 23
    exp = (bits >> frac_bits) & ((1 << exp_bits) - 1)
    frac = bits & ((1 << frac_bits) - 1)
    if exp == (1 << exp_bits) - 1:
        if frac == 0:
            return 1 << (0 if sign else 7)
        qbit = 1 << (frac_bits - 1)
        return 1 << (9 if (frac & qbit) else 8)
    if exp == 0:
        if frac == 0:
            return 1 << (3 if sign else 4)
        return 1 << (2 if sign else 5)
    return 1 << (1 if sign else 6)


def _round_to_int(x: float, rm: int) -> int:
    if rm == 1:  # RTZ
        return math.trunc(x)
    if rm == 2:  # RDN
        return math.floor(x)
    if rm == 3:  # RUP
        return math.ceil(x)
    if rm == 4:  # RMM (ties away from zero)
        return int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5))
    # Default RNE (ties to even)
    return round(x)


def _fcvt_to_i32(x: float, signed: bool, rm: int) -> int:
    if math.isnan(x):
        return 0x7FFFFFFF if signed else MASK
    if signed:
        if x >= 2147483648.0:
            return 0x7FFFFFFF
        if x < -2147483648.0:
            return 0x80000000
        v = _round_to_int(x, rm)
        v = max(-2147483648, min(2147483647, v))
        return v & MASK
    if x >= 4294967296.0:
        return MASK
    if x < 0.0:
        v = _round_to_int(x, rm)
        return 0 if v < 0 else (v & MASK)
    v = _round_to_int(x, rm)
    return min(MASK, max(0, v))


def _fminmax(a: float, b: float, ab: int, bb: int, is_min: bool, is_double: bool) -> int:
    an, bn = math.isnan(a), math.isnan(b)
    if an and bn:
        return CANON_NAN_D if is_double else (NAN_BOX | CANON_NAN_S)
    if an:
        return bb if is_double else (NAN_BOX | bb)
    if bn:
        return ab if is_double else (NAN_BOX | ab)
    if a == 0.0 and b == 0.0:
        sign_bit = 63 if is_double else 31
        asig, bsig = (ab >> sign_bit) & 1, (bb >> sign_bit) & 1
        pick_a = (asig > bsig) if is_min else (asig < bsig)
        res = ab if pick_a else bb
        return res if is_double else (NAN_BOX | res)
    pick_a = (a < b) if is_min else (a > b)
    res = ab if pick_a else bb
    return res if is_double else (NAN_BOX | res)


@dataclass
class State:
    ram: bytearray
    pc: int = 0
    regs: list[int] = field(default_factory=lambda: [0] * 32)
    retired: int = 0
    extensions: str = "I"
    fregs: list[int] = field(default_factory=lambda: [0] * 32)
    fcsr: int = 0
    csrs: dict[int, int] = field(default_factory=dict)
    priv: int = PRIV_S
    reservation: int | None = None
    code_epoch: int = 0
    ram_base: int = 0
    time_ticks: int = 0
    tlb: dict[tuple[int, int, int], int] = field(default_factory=dict, repr=False, compare=False)
    mmio: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if (len(self.regs) != 32 or self.regs[0] != 0
                or any(not 0 <= v <= MASK for v in [*self.regs, self.pc])):
            raise ValueError("invalid RV32 state")

    def satp(self) -> int:
        return self.csrs.get(CSR_SATP, 0)

    def sstatus(self) -> int:
        return self.csrs.get(CSR_SSTATUS, 0)

    def flush_tlb(self) -> None:
        self.tlb.clear()

    def _phys_read(self, pa: int, width: int, access: str) -> int:
        if self.mmio is not None and self.mmio.contains(pa, width):
            return self.mmio.read(pa, width)
        off = pa - self.ram_base
        if off < 0 or off + width > len(self.ram):
            raise Trap(access + "-access", pa & MASK)
        return int.from_bytes(self.ram[off:off + width], "little")

    def _phys_write(self, pa: int, data: bytes) -> None:
        if self.mmio is not None and self.mmio.contains(pa, len(data)):
            self.mmio.write(pa, data)
            return
        off = pa - self.ram_base
        if off < 0 or off + len(data) > len(self.ram):
            raise Trap("store-access", pa & MASK)
        self.ram[off:off + len(data)] = data

    def translate(self, va: int, access: str) -> int:
        """Translate a 32-bit virtual address through Sv32 (or identity when bare)."""
        satp = self.satp()
        if (satp >> 31) == 0 or self.priv == PRIV_M:
            return va
        sstatus = self.sstatus()
        eff_priv = self.priv
        key = (va >> 12, access, (eff_priv << 2) | (int(bool(sstatus & SSTATUS_SUM)) << 1) | int(bool(sstatus & SSTATUS_MXR)))
        cached = self.tlb.get(key)
        if cached is not None:
            return cached | (va & 0xFFF)

        fault = {
            "instruction": "instruction-page-fault",
            "load": "load-page-fault",
            "store": "store-page-fault",
        }[access]

        root_pa = (satp & 0x3FFFFF) << 12
        vpn1 = (va >> 22) & 0x3FF
        vpn0 = (va >> 12) & 0x3FF

        pte1_pa = root_pa + vpn1 * 4
        try:
            pte1 = self._phys_read(pte1_pa, 4, access)
        except Trap:
            raise Trap(fault, va)
        if (pte1 & 1) == 0 or ((pte1 & 2) == 0 and (pte1 & 4) != 0):
            raise Trap(fault, va)

        if pte1 & (2 | 8):
            # 4 MiB superpage: PPN[0] must be zero.
            if (pte1 >> 10) & 0x3FF:
                raise Trap(fault, va)
            pte = pte1
            pa_page = (((pte1 >> 20) & 0xFFF) << 22) | (vpn0 << 12)
        else:
            pte0_pa = ((pte1 >> 10) << 12) + vpn0 * 4
            try:
                pte0 = self._phys_read(pte0_pa, 4, access)
            except Trap:
                raise Trap(fault, va)
            if (pte0 & 1) == 0 or ((pte0 & 2) == 0 and (pte0 & 4) != 0) or (pte0 & (2 | 8)) == 0:
                raise Trap(fault, va)
            pte = pte0
            pa_page = (pte0 >> 10) << 12

        # Privilege and R/W/X checks.
        u = bool(pte & 16)
        r = bool(pte & 2)
        w = bool(pte & 4)
        x = bool(pte & 8)
        a = bool(pte & 64)
        d = bool(pte & 128)
        if eff_priv == PRIV_U and not u:
            raise Trap(fault, va)
        if eff_priv == PRIV_S and u:
            if access == "instruction" or not (sstatus & SSTATUS_SUM):
                raise Trap(fault, va)
        if access == "instruction" and not x:
            raise Trap(fault, va)
        if access == "load" and not (r or (x and bool(sstatus & SSTATUS_MXR))):
            raise Trap(fault, va)
        if access == "store" and not w:
            raise Trap(fault, va)
        if not a or (access == "store" and not d):
            raise Trap(fault, va)

        self.tlb[key] = pa_page
        return pa_page | (va & 0xFFF)

    def check(self, addr: int, width: int, access: str) -> int:
        """Check alignment and translation/bounds; returns physical address."""
        if addr % width:
            raise Trap(access + "-misaligned", addr)
        pa = self.translate(addr, access)
        if self.mmio is not None and self.mmio.contains(pa, width):
            return pa
        off = pa - self.ram_base
        if off < 0 or off + width > len(self.ram):
            raise Trap(access + "-access", addr)
        return pa

    def read(self, addr: int, width: int, access: str) -> int:
        pa = self.check(addr, width, access)
        return self._phys_read(pa, width, access)

    def write(self, addr: int, data: bytes) -> None:
        pa = self.check(addr, len(data), "store")
        self._phys_write(pa, data)

    def read_csr(self, csr: int) -> int:
        if csr == CSR_FFLAGS:
            return self.fcsr & 0x1F
        if csr == CSR_FRM:
            return (self.fcsr >> 5) & 0x7
        if csr == CSR_FCSR:
            return self.fcsr & 0xFF
        if csr == CSR_TIME:
            return self.time_ticks & MASK
        if csr == CSR_TIMEH:
            return (self.time_ticks >> 32) & MASK
        if csr == CSR_CYCLE or csr == CSR_INSTRET:
            return self.retired & MASK
        if csr == CSR_CYCLEH or csr == CSR_INSTRETH:
            return (self.retired >> 32) & MASK
        if csr == CSR_SSTATUS:
            v = self.csrs.get(CSR_SSTATUS, 0) & SSTATUS_MASK
            if (v & SSTATUS_FS) == SSTATUS_FS:
                v |= SSTATUS_SD
            return v
        if csr in (CSR_SIE, CSR_STVEC, CSR_SCOUNTEREN, CSR_SENVCFG, CSR_SSCRATCH,
                   CSR_SEPC, CSR_SCAUSE, CSR_STVAL, CSR_SIP, CSR_SATP):
            return self.csrs.get(csr, 0) & MASK
        raise Trap("illegal-instruction", csr)

    def write_csr(self, csr: int, val: int) -> None:
        val &= MASK
        if csr == CSR_FFLAGS:
            self.fcsr = (self.fcsr & ~0x1F) | (val & 0x1F)
            return
        if csr == CSR_FRM:
            self.fcsr = (self.fcsr & ~0xE0) | ((val & 7) << 5)
            return
        if csr == CSR_FCSR:
            self.fcsr = val & 0xFF
            return
        if csr == CSR_SSTATUS:
            self.csrs[CSR_SSTATUS] = val & SSTATUS_MASK
            return
        if csr == CSR_SATP:
            old = self.csrs.get(CSR_SATP, 0)
            self.csrs[CSR_SATP] = val
            if val != old:
                self.flush_tlb()
            return
        if csr == CSR_SIP:
            # S-mode may clear/set only SSIP.
            cur = self.csrs.get(CSR_SIP, 0)
            self.csrs[CSR_SIP] = (cur & ~IRQ_SSIP) | (val & IRQ_SSIP)
            return
        if csr in (CSR_SIE, CSR_STVEC, CSR_SCOUNTEREN, CSR_SENVCFG, CSR_SSCRATCH,
                   CSR_SEPC, CSR_SCAUSE, CSR_STVAL):
            self.csrs[csr] = val
            return
        raise Trap("illegal-instruction", csr)

    def take_trap(self, cause: int, tval: int = 0) -> None:
        """Architecturally enter S-mode trap handler via stvec."""
        sstatus = self.csrs.get(CSR_SSTATUS, 0)
        sie = bool(sstatus & SSTATUS_SIE)
        sstatus &= ~(SSTATUS_SIE | SSTATUS_SPIE | SSTATUS_SPP)
        if sie:
            sstatus |= SSTATUS_SPIE
        if self.priv == PRIV_S:
            sstatus |= SSTATUS_SPP
        self.csrs[CSR_SSTATUS] = sstatus
        self.csrs[CSR_SEPC] = self.pc & MASK
        self.csrs[CSR_SCAUSE] = cause & MASK
        self.csrs[CSR_STVAL] = tval & MASK
        self.priv = PRIV_S
        self.reservation = None
        stvec = self.csrs.get(CSR_STVEC, 0)
        base = stvec & ~3
        if (stvec & 3) == 1 and (cause & CAUSE_IRQ_BIT):
            self.pc = (base + 4 * (cause & 0x7FFFFFFF)) & MASK
        else:
            self.pc = base


class Backend(Protocol):
    def evaluate(self, state: State, op: Op) -> Exit:
        """Read state without side effects. Raise Trap for guest exceptions."""
        ...


def complete(state: State, op: Op, value: int = 0, *, target: int | None = None,
             store: tuple[int, bytes] | None = None,
             fresult: tuple[int, int] | None = None) -> Exit:
    fallthrough = (state.pc + op.size) & MASK
    dest = fallthrough if target is None else target & MASK
    align_mask = 1 if "C" in _ext_set(state.extensions) else 3
    if dest & align_mask:
        raise Trap("instruction-misaligned", dest)
    result = (op.rd, value & MASK) if (op.rd and fresult is None) else None
    return Exit(state.pc, dest, op.name, result, store, fresult=fresult)


def muldiv_eval(name: str, a: int, b: int) -> int:
    sa, sb = sext(a, 32), sext(b, 32)
    if name == "mul":
        return (a * b) & MASK
    if name == "mulh":
        return ((sa * sb) >> 32) & MASK
    if name == "mulhsu":
        return ((sa * b) >> 32) & MASK
    if name == "mulhu":
        return ((a * b) >> 32) & MASK
    if name == "div":
        if b == 0:
            return MASK
        if sa == -0x80000000 and sb == -1:
            return 0x80000000
        q = abs(sa) // abs(sb)
        return (-q if (sa < 0) ^ (sb < 0) else q) & MASK
    if name == "divu":
        return MASK if b == 0 else (a // b) & MASK
    if name == "rem":
        if b == 0:
            return a & MASK
        if sa == -0x80000000 and sb == -1:
            return 0
        r = abs(sa) % abs(sb)
        return (-r if sa < 0 else r) & MASK
    if name == "remu":
        return a & MASK if b == 0 else (a % b) & MASK
    raise ValueError(name)


def amo_eval(name: str, old: int, src: int) -> int:
    if name == "amoswap.w":
        return src & MASK
    if name == "amoadd.w":
        return (old + src) & MASK
    if name == "amoxor.w":
        return (old ^ src) & MASK
    if name == "amoand.w":
        return (old & src) & MASK
    if name == "amoor.w":
        return (old | src) & MASK
    if name == "amomin.w":
        return (old if sext(old, 32) < sext(src, 32) else src) & MASK
    if name == "amomax.w":
        return (old if sext(old, 32) > sext(src, 32) else src) & MASK
    if name == "amominu.w":
        return (old if old < src else src) & MASK
    if name == "amomaxu.w":
        return (old if old > src else src) & MASK
    raise ValueError(name)


class Reference:
    """Straight-line RV32GC + Zicsr + Zifencei + S-mode semantics."""

    def evaluate(self, state: State, op: Op) -> Exit:
        a, b, pc, name = state.regs[op.rs1], state.regs[op.rs2], state.pc, op.name
        if name in ("ecall", "ebreak"):
            raise Trap(name)
        if name in ("fence", "fence.i", "sfence.vma", "wfi"):
            return complete(state, op)
        if name == "sret":
            if state.priv < PRIV_S:
                raise Trap("illegal-instruction", 0x10200073)
            sepc = state.csrs.get(CSR_SEPC, 0) & MASK
            return complete(state, op, target=sepc)
        if name in ("lui", "auipc"):
            return complete(state, op, op.imm + (pc if name == "auipc" else 0))
        if name in ("jal", "jalr"):
            target = pc + op.imm if name == "jal" else (a + op.imm) & ~1
            return complete(state, op, pc + op.size, target=target)
        if name in BRANCH.values():
            take = {"beq": a == b, "bne": a != b, "blt": sext(a, 32) < sext(b, 32),
                    "bge": sext(a, 32) >= sext(b, 32), "bltu": a < b, "bgeu": a >= b}
            return complete(state, op, target=pc + op.imm if take[name] else None)
        if name in WIDTH:
            addr, width = (a + op.imm) & MASK, WIDTH[name]
            if name in STORE.values():
                state.check(addr, width, "store")
                return complete(state, op, store=(addr, b.to_bytes(4, "little")[:width]))
            if name == "fsw":
                state.check(addr, 4, "store")
                return complete(state, op, store=(addr, (state.fregs[op.rs2] & MASK).to_bytes(4, "little")))
            if name == "fsd":
                state.check(addr, 8, "store")
                return complete(state, op, store=(addr, (state.fregs[op.rs2] & MASK64).to_bytes(8, "little")))
            v = state.read(addr, width, "load")
            if name == "flw":
                return complete(state, op, fresult=(op.rd, NAN_BOX | v))
            if name == "fld":
                return complete(state, op, fresult=(op.rd, v))
            return complete(state, op, sext(v, width * 8) if name in ("lb", "lh") else v)
        if name in MULDIV:
            return complete(state, op, muldiv_eval(name, a, b))
        if name == "lr.w":
            val = state.read(a, 4, "load")
            return complete(state, op, val)
        if name == "sc.w":
            state.check(a, 4, "store")
            if state.reservation == a:
                return complete(state, op, 0, store=(a, b.to_bytes(4, "little")))
            return complete(state, op, 1)
        if name.startswith("amo"):
            state.check(a, 4, "store")
            old = state.read(a, 4, "load")
            new = amo_eval(name, old, b)
            return complete(state, op, old, store=(a, new.to_bytes(4, "little")))
        if name in CSR_OPS.values():
            if state.priv < ((op.csr >> 8) & 3):
                raise Trap("illegal-instruction", op.csr)
            is_write = (
                name in ("csrrw", "csrrwi")
                or (op.rs1 != 0 if name in ("csrrs", "csrrc") else op.imm != 0)
            )
            if is_write and ((op.csr >> 10) & 3) == 3:
                raise Trap("illegal-instruction", op.csr)
            old = state.read_csr(op.csr)
            return complete(state, op, old)
        if name.startswith("f"):
            return self._eval_fp(state, op)
        if name.endswith("i") or name == "sltiu":
            name, b = ("sltu" if name == "sltiu" else name[:-1]), op.imm & MASK
        shift = b & 31
        values = {"add": a + b, "sub": a - b, "sll": a << shift,
                  "slt": int(sext(a, 32) < sext(b, 32)), "sltu": int(a < b),
                  "xor": a ^ b, "srl": a >> shift, "sra": sext(a, 32) >> shift,
                  "or": a | b, "and": a & b}
        return complete(state, op, values[name])

    def _eval_fp(self, state: State, op: Op) -> Exit:
        name = op.name
        rm = (state.fcsr >> 5) & 7 if op.rm == 7 else op.rm
        if name == "fmv.x.w":
            return complete(state, op, state.fregs[op.rs1] & MASK)
        if name == "fmv.w.x":
            return complete(state, op, fresult=(op.rd, NAN_BOX | (state.regs[op.rs1] & MASK)))
        if name == "fcvt.s.w":
            return complete(state, op, fresult=(op.rd, _f32_pack(float(sext(state.regs[op.rs1], 32)))))
        if name == "fcvt.s.wu":
            return complete(state, op, fresult=(op.rd, _f32_pack(float(state.regs[op.rs1] & MASK))))
        if name == "fcvt.d.w":
            return complete(state, op, fresult=(op.rd, _f64_pack(float(sext(state.regs[op.rs1], 32)))))
        if name == "fcvt.d.wu":
            return complete(state, op, fresult=(op.rd, _f64_pack(float(state.regs[op.rs1] & MASK))))
        if name == "fcvt.s.d":
            return complete(state, op, fresult=(op.rd, _f32_pack(_f64_unpack(state.fregs[op.rs1]))))
        if name == "fcvt.d.s":
            return complete(state, op, fresult=(op.rd, _f64_pack(_f32_unpack(state.fregs[op.rs1]))))
        is_d = name.endswith(".d")
        fa = _f64_unpack(state.fregs[op.rs1]) if is_d else _f32_unpack(state.fregs[op.rs1])
        fb = _f64_unpack(state.fregs[op.rs2]) if is_d else _f32_unpack(state.fregs[op.rs2])
        ab = (state.fregs[op.rs1] & MASK64) if is_d else _f32_bits(state.fregs[op.rs1])
        bb = (state.fregs[op.rs2] & MASK64) if is_d else _f32_bits(state.fregs[op.rs2])
        pack = _f64_pack if is_d else _f32_pack
        base = name[:-2]
        if base in ("fcvt.w", "fcvt.wu"):
            return complete(state, op, _fcvt_to_i32(fa, base == "fcvt.w", rm))
        if base == "fclass":
            return complete(state, op, _fclass(fa, ab, is_d))
        if base == "feq":
            return complete(state, op, int(fa == fb))
        if base == "flt":
            return complete(state, op, int(fa < fb))
        if base == "fle":
            return complete(state, op, int(fa <= fb))
        if base in ("fsgnj", "fsgnjn", "fsgnjx"):
            sbit = 1 << (63 if is_d else 31)
            if base == "fsgnj":
                sign = bb & sbit
            elif base == "fsgnjn":
                sign = (bb ^ sbit) & sbit
            else:
                sign = (ab ^ bb) & sbit
            res = (ab & ~sbit) | sign
            return complete(state, op, fresult=(op.rd, res if is_d else (NAN_BOX | res)))
        if base in ("fmin", "fmax"):
            return complete(state, op, fresult=(op.rd, _fminmax(fa, fb, ab, bb, base == "fmin", is_d)))
        if base == "fadd":
            return complete(state, op, fresult=(op.rd, pack(fa + fb)))
        if base == "fsub":
            return complete(state, op, fresult=(op.rd, pack(fa - fb)))
        if base == "fmul":
            return complete(state, op, fresult=(op.rd, pack(fa * fb)))
        if base == "fdiv":
            if fb == 0.0:
                if fa == 0.0 or math.isnan(fa):
                    res = CANON_NAN_D if is_d else (NAN_BOX | CANON_NAN_S)
                else:
                    neg = math.copysign(1.0, fa) * math.copysign(1.0, fb) < 0
                    res = pack(-math.inf if neg else math.inf)
                return complete(state, op, fresult=(op.rd, res))
            return complete(state, op, fresult=(op.rd, pack(fa / fb)))
        if base == "fsqrt":
            if fa < 0.0 or math.isnan(fa):
                return complete(state, op, fresult=(op.rd, CANON_NAN_D if is_d else (NAN_BOX | CANON_NAN_S)))
            return complete(state, op, fresult=(op.rd, pack(math.sqrt(fa))))
        if base in ("fmadd", "fmsub", "fnmsub", "fnmadd"):
            fc = _f64_unpack(state.fregs[op.rs3]) if is_d else _f32_unpack(state.fregs[op.rs3])
            prod = fa * fb
            if base == "fmadd":
                val = prod + fc
            elif base == "fmsub":
                val = prod - fc
            elif base == "fnmsub":
                val = -prod + fc
            else:
                val = -prod - fc
            return complete(state, op, fresult=(op.rd, pack(val)))
        raise ValueError("unhandled FP op: " + name)


def _apply_csr_and_side_effects(state: State, op: Op) -> None:
    """Commit privileged/CSR/reservation/fence state transitions at retirement."""
    name = op.name
    if name == "lr.w":
        state.reservation = state.regs[op.rs1]
    elif name == "sc.w":
        state.reservation = None
    elif name == "fence.i":
        state.code_epoch += 1
    elif name == "sfence.vma":
        state.flush_tlb()
        state.code_epoch += 1
    elif name == "sret":
        sstatus = state.csrs.get(CSR_SSTATUS, 0)
        spp = PRIV_S if (sstatus & SSTATUS_SPP) else PRIV_U
        spie = bool(sstatus & SSTATUS_SPIE)
        sstatus &= ~(SSTATUS_SIE | SSTATUS_SPIE | SSTATUS_SPP)
        if spie:
            sstatus |= SSTATUS_SIE
        sstatus |= SSTATUS_SPIE
        state.csrs[CSR_SSTATUS] = sstatus
        state.priv = spp
        state.reservation = None
    elif name in CSR_OPS.values():
        old = state.read_csr(op.csr)
        if name == "csrrw":
            state.write_csr(op.csr, state.regs[op.rs1])
        elif name == "csrrwi":
            state.write_csr(op.csr, op.imm)
        elif name == "csrrs":
            if op.rs1 != 0:
                state.write_csr(op.csr, old | state.regs[op.rs1])
        elif name == "csrrsi":
            if op.imm != 0:
                state.write_csr(op.csr, old | op.imm)
        elif name == "csrrc":
            if op.rs1 != 0:
                state.write_csr(op.csr, old & ~state.regs[op.rs1])
        elif name == "csrrci":
            if op.imm != 0:
                state.write_csr(op.csr, old & ~op.imm)


def step(state: State, backend: Backend) -> Exit:
    """Fetch, decode, evaluate and retire exactly one operation or precise trap."""
    name = "fetch"
    try:
        exts = state.extensions
        if "C" in _ext_set(exts):
            op = fetch_decode(lambda a: state.read(a, 2, "instruction"), state.pc, extensions=exts)
        else:
            word = state.read(state.pc, 4, "instruction")
            name = "decode"
            op = decode(word, extensions=exts)
        name = op.name
        result = backend.evaluate(state, op)
    except Trap as exc:
        return Exit(state.pc, state.pc, name, trap=(exc.reason, exc.value))
    if result.store is not None:
        addr, data = result.store
        state.write(addr, data)
    _apply_csr_and_side_effects(state, op)
    if result.fresult is not None:
        freg, fval = result.fresult
        state.fregs[freg] = fval & MASK64
    if result.result is not None:
        reg, value = result.result
        state.regs[reg] = value
    state.pc = result.next_pc
    state.retired += 1
    state.time_ticks += 1
    return result


def run(state: State, backend: Backend, *, budget: int) -> Exit:
    for _ in range(budget):
        result = step(state, backend)
        if result.trap:
            return result
    raise RuntimeError("guest instruction budget exhausted")
