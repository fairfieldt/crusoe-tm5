"""Complete TM5800 (P95 VLIW) bundle & atom decoder using official Transmeta mnemonics.

Wraps tm5/tm5.py's structural bundle decoder (tm5.decode) and classifies every
ALU0, ALU1, FPU, SYS, MMX, LSU, and BRU atom into a typed DecodedAtom with
official Transmeta mnemonics from docs/TM5-cms-embedded-isa.csv, exact operand
fields, width, flag semantics, memory space, and read/write register sets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct
import sys
from typing import Iterable

from .loader import (
    IRAM_TRAMPOLINE_CMIT,
    IRAM_TRAMPOLINE_NOCMIT,
    TM5_DIR,
    BinaryImage,
    IsaTable,
    load_isa_table,
)

if str(TM5_DIR) not in sys.path:
    sys.path.insert(0, str(TM5_DIR))
import tm5  # noqa: E402


# Standard P95 ABI register names
REG_SP = 47
REG_SINK = 62
REG_ZERO = 63
ARG_REGS = (40, 41, 42, 43, 44, 45)
RET_REG = 40
CSR_LINK = (0x460, 58)
CSR_X86_EFLAGS = (0x460, 0)

# Condition code names (matches tm5.Flags.condition & x86 cc)
CC_NAMES: dict[int, str] = {
    0: "o",
    1: "no",
    2: "b",    # unsigned <  (CF=1)
    3: "ae",   # unsigned >= (CF=0)
    4: "e",    # ==          (ZF=1)
    5: "ne",   # !=          (ZF=0)
    6: "be",   # unsigned <= (CF=1 || ZF=1)
    7: "a",    # unsigned >  (CF=0 && ZF=0)
    8: "s",    # < 0         (SF=1)
    9: "ns",   # >= 0        (SF=0)
    10: "p",
    11: "np",
    12: "l",   # signed <    (SF != OF)
    13: "ge",  # signed >=   (SF == OF)
    14: "le",  # signed <=   (ZF=1 || SF != OF)
    15: "g",   # signed >    (ZF=0 && SF == OF)
}

# Native condition-flag ALU opcodes (base op & ~7)
NATIVE_FLAG_OPS = frozenset({
    0x150,  # AANDN
    0x158,  # AXOR
    0x160,  # AAND
    0x170,  # ASUB
    0x178,  # AOR
    0x1D8,  # AXORI
    0x1E0,  # AANDI
    0x1F0,  # ASUBI
})

# Select opcodes on ALU1 (native flags vs x86 flags)
NATIVE_SEL_BASES = {
    0x188: 0,   # ASELO
    0x198: 2,   # ASELB
    0x1A8: 4,   # ASELE
    0x1B8: 6,   # ASELBE
    0x1C8: 8,   # ASELS
    0x1D8: 10,  # ASELP
    0x1E8: 12,  # ASELL
    0x1F8: 14,  # ASELLE
}
X86_SEL_BASES = {
    0x180: 0,   # SELO
    0x190: 2,   # SELB
    0x1A0: 4,   # SELE
    0x1B0: 6,   # SELBE
    0x1C0: 8,   # SELS
    0x1D0: 10,  # SELP
    0x1E0: 12,  # SELL
    0x1F0: 14,  # SELLE
}


def signed(val: int, bits: int = 32) -> int:
    bit = 1 << (bits - 1)
    return (val ^ bit) - bit


@dataclass(frozen=True)
class DecodedAtom:
    """Structured representation of a single TM5800 VLIW slot atom."""

    slot: str  # "alu0", "alu1", "lsu", "bru"
    raw: int
    mnemonic: str
    unit: str  # "ALU", "FPU", "SYS", "MMX", "LSU", "BR", "PSEUDO"
    op: int
    d: int | None = None
    x: int | None = None
    y: int | None = None
    imm: int | None = None
    use_imm: bool = False
    use_lit: bool = False
    width: int = 32  # 8, 16, 32, 64, 80
    sets_flags: str | None = None  # "native", "x86", None
    cc: int | None = None
    cc_domain: str | None = None  # "native", "x86", "fp", None
    mem_space: str | None = None  # "ram", "rom", "guest", "local", "io", "config", "dram", "fp", None
    csr_bank: int | None = None
    csr_index: int | None = None
    branch_kind: str | None = None  # "br", "brcc", "call", "ret", "retcc", "jmp_link", "call_link", "jmp_disp", "iram_trampoline"
    branch_target: int | None = None
    is_iram: bool = False
    is_nop: bool = False
    reads: frozenset[str] = field(default_factory=frozenset)
    writes: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class DecodedBundle:
    """Decoded 64-bit or 128-bit TM5800 VLIW bundle."""

    pc: int
    size: int  # 8 or 16 bytes
    words: tuple[int, ...]
    form: int
    commit: bool
    literal: int | None
    atoms: tuple[DecodedAtom, ...]

    @property
    def is_nop_only(self) -> bool:
        return all(a.is_nop for a in self.atoms)

    @property
    def branch(self) -> DecodedAtom | None:
        for a in self.atoms:
            if a.slot == "bru":
                return a
        return None

    @property
    def lsu(self) -> DecodedAtom | None:
        for a in self.atoms:
            if a.slot == "lsu":
                return a
        return None

    @property
    def alu_atoms(self) -> tuple[DecodedAtom, ...]:
        return tuple(a for a in self.atoms if a.slot in ("alu0", "alu1"))


def _reg_r(idx: int) -> frozenset[str]:
    if idx == REG_ZERO:
        return frozenset()
    return frozenset({f"r{idx}"})


def _reg_w(idx: int) -> frozenset[str]:
    if idx in (REG_SINK, REG_ZERO):
        return frozenset()
    return frozenset({f"r{idx}"})


def _decode_alu_atom(
    slot: str,
    raw: int,
    literal: int | None,
    isa: IsaTable,
) -> DecodedAtom:
    atom = raw if slot == "alu1" else (raw & 0x1FFFFFFF)
    op = atom >> 20
    d = (atom >> 14) & 63
    x = (atom >> 8) & 63
    y = (atom >> 2) & 63
    imm8 = signed(atom & 0xFF, 8)
    uimm8 = atom & 0xFF

    # Pure NOPs & zero padding
    if atom in (tm5.NOP, 0x14800003, 0x118FFFFF) or atom == 0:
        mnem = "NOP" if atom != 0 else "ZERO_PAD"
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic=mnem, unit="ALU", op=op, is_nop=True
        )

    # ALU1 extended domains: FPU (0x200..0x3FF), SYS (0x400..0x5FF),
    # PSEUDO/SPEC (0x600..0x7FF), MMX (0x800..0xBFF)
    if slot == "alu1" and op >= 0x200:
        return _decode_alu1_extended(raw, atom, op, d, x, y, imm8, uimm8, isa)

    # Special ALU0/ALU1 coupled divide-step opcodes:
    #   ALU0 op 0x0D0..0x0D7 (SHLD) paired with ALU1 op 0x068 (CATNE20)
    if slot == "alu0" and (op & ~7) == 0x0D0:
        width = 8 << ((op & 3) - 1) if (op & 3) else 32
        sets = "x86" if (op & 4) else None
        r = _reg_r(x) | frozenset({"eflags"})
        w = _reg_w(d) | (frozenset({"eflags"}) if sets else frozenset())
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic="SHLD", unit="ALU", op=op,
            d=d, x=x, imm=imm8, use_imm=bool(op & 3), width=width,
            sets_flags=sets, reads=r, writes=w,
        )
    if slot == "alu1" and (op & ~7) == 0x068:
        width = 8 << ((atom & 3) - 1) if (atom & 3) else 32
        r = _reg_r(x) | _reg_r(y) | frozenset({"eflags"})
        w = _reg_w(d)
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic="CATNE20", unit="ALU", op=op,
            d=d, x=x, y=y, width=width, reads=r, writes=w,
        )

    entry = isa.lookup_alu0(op) if slot == "alu0" else isa.lookup_alu1(op)
    base_op = op & ~7
    mnem = entry.mnemonic if entry else f"ALU_{op:03X}"
    unit = entry.unit if entry else "ALU"

    # TRIADD1 / TRIADD2 / TRIADD4 (0x008..0x01F): d = x + y + scale * signed5
    if 0x008 <= op <= 0x01F:
        disp = signed(((op & 7) << 2) | (atom & 3), 5)
        scale = 1 if op < 0x010 else (2 if op < 0x018 else 4)
        mnem = {1: "TRIADD1", 2: "TRIADD2", 4: "TRIADD4"}[scale]
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic=mnem, unit="ALU", op=op,
            d=d, x=x, y=y, imm=disp * scale, use_imm=True, width=32,
            reads=_reg_r(x) | _reg_r(y), writes=_reg_w(d),
        )

    # Check-and-trap ops: CATNE/CATE/CATB/CATBE/CATL/CATLE/CATNE20/SEGCKR/SEGCKW
    if base_op in (0x020, 0x028, 0x030, 0x038, 0x040, 0x060, 0x068, 0x070, 0x080):
        is_imm = (op & 3) != 0
        width = (0, 8, 16, 32)[(op if is_imm else atom) & 3] or 32
        reads = _reg_r(x) if is_imm else (_reg_r(x) | _reg_r(y))
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic=mnem, unit="ALU", op=op,
            d=d, x=x, y=None if is_imm else y,
            imm=uimm8 if (width == 8 and is_imm) else (imm8 if is_imm else None),
            use_imm=is_imm, width=width, reads=reads, writes=frozenset(),
        )

    # Dynamic atom execution (EXECA / EXECB on ALU0)
    if slot == "alu0" and base_op in (0x1C0, 0x1C8):
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic=mnem, unit="ALU", op=op,
            d=d, x=x, y=y, imm=uimm8, reads=_reg_r(x) | frozenset({"csr_5e0_0"}),
            writes=frozenset(),
        )

    # ALU1 conditional selects (SEL* on x86 flags, ASEL* on native flags)
    if slot == "alu1" and (base_op in NATIVE_SEL_BASES or base_op in X86_SEL_BASES):
        is_native = base_op in NATIVE_SEL_BASES
        cc = NATIVE_SEL_BASES[base_op] if is_native else X86_SEL_BASES[base_op]
        is_imm = (op & 3) != 0
        width = (0, 8, 16, 32)[(op if is_imm else atom) & 3] or 32
        flag_sym = "flags" if is_native else "eflags"
        reads = _reg_r(x) | frozenset({flag_sym})
        if not is_imm:
            reads = reads | _reg_r(y)
        if width < 32 and d < 8:
            reads = reads | _reg_r(d)
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic=mnem, unit="ALU", op=op,
            d=d, x=x, y=None if is_imm else y,
            imm=imm8 if is_imm else None, use_imm=is_imm, width=width,
            cc=cc, cc_domain="native" if is_native else "x86",
            reads=reads, writes=_reg_w(d),
        )

    # ALU0 32-bit literal ops (0x180..0x1FF): ADDI, ADCI, XORI, ANDI, SBBI, SUBI, ORI, AXORI, AANDI, ASUBI
    if slot == "alu0" and op >= 0x180 and literal is not None:
        is_native_flags = base_op in NATIVE_FLAG_OPS
        is_x86_flags = (not is_native_flags) and bool(op & 4)
        sets = "native" if is_native_flags else ("x86" if is_x86_flags else None)
        width = (0, 8, 16, 32)[op & 3] or 32
        reads = _reg_r(x)
        if base_op in (0x188, 0x1A8):  # ADCI, SBBI
            reads = reads | frozenset({"eflags"})
        if width < 32 and d < 8:
            reads = reads | _reg_r(d)
        writes = _reg_w(d)
        if sets == "native":
            writes = writes | frozenset({"flags"})
        elif sets == "x86":
            writes = writes | frozenset({"eflags"})
        return DecodedAtom(
            slot=slot, raw=raw, mnemonic=mnem, unit="ALU", op=op,
            d=d, x=x, imm=literal, use_imm=True, use_lit=True, width=width,
            sets_flags=sets, reads=reads, writes=writes,
        )

    # Standard ALU0/ALU1 integer, shift, rotate, extend, shNadd, inc/dec, xnor ops
    is_imm = (op & 3) != 0
    is_native_flags = base_op in NATIVE_FLAG_OPS
    is_x86_flags = (not is_native_flags) and bool(op & 4)
    # Note: in tm5.py, 0x137 with d==62 is cmpu.c (or cmpi.x86 when sony); we mark x86 flag bit
    sets = "native" if is_native_flags else ("x86" if is_x86_flags else None)
    width_code = (op if is_imm else atom) & 3
    width = (32, 8, 16, 32)[width_code]

    # Unsigned vs signed immediate for 8-bit ops & shifts & masks
    if base_op in (0x088, 0x090, 0x098, 0x0A0, 0x0A8, 0x0B0, 0x0B8):
        imm_val = uimm8 & 31 if is_imm else None
    elif base_op == 0x0C8 and is_imm:  # EXT8 / imm8
        imm_val = uimm8
    elif width == 8 and is_imm and base_op in (0x120, 0x160, 0x170, 0x130, 0x100, 0x138):
        imm_val = uimm8
    elif is_imm:
        imm_val = imm8
    else:
        imm_val = None

    # Special case: XOR rD, rX, rX (self-xor = zero) does not require rX initialized
    if base_op == 0x118 and not is_imm and x == y and width == 32:
        reads: frozenset[str] = frozenset()
    elif base_op == 0x0E0 and not is_imm and y == REG_ZERO:  # NOT (XNOR with r63)
        reads = _reg_r(x)
    elif base_op == 0x0C8 and not is_imm and x == REG_ZERO:  # ZEXT8 rD, rY
        reads = _reg_r(y)
    elif base_op == 0x0C8 and not is_imm and y == 0:  # SEXT8/SEXT16 rD, rX
        reads = _reg_r(x)
    else:
        reads = _reg_r(x) if is_imm else (_reg_r(x) | _reg_r(y))

    if base_op in (0x108, 0x128, 0x0B0, 0x0B8):  # ADC, SBB, RCL, RCR
        reads = reads | frozenset({"eflags"})
    if width < 32 and d < 8:
        reads = reads | _reg_r(d)

    writes = _reg_w(d)
    if sets == "native":
        writes = writes | frozenset({"flags"})
    elif sets == "x86":
        writes = writes | frozenset({"eflags"})

    return DecodedAtom(
        slot=slot, raw=raw, mnemonic=mnem, unit=unit, op=op,
        d=d, x=x, y=None if is_imm else y, imm=imm_val,
        use_imm=is_imm, width=width, sets_flags=sets,
        reads=reads, writes=writes,
    )


def _decode_alu1_extended(
    raw: int,
    atom: int,
    op: int,
    d: int,
    x: int,
    y: int,
    imm8: int,
    uimm8: int,
    isa: IsaTable,
) -> DecodedAtom:
    # 1. FPU (0x200..0x3FF)
    if 0x200 <= op < 0x400:
        entry = isa.lookup_alu1(op)
        mnem = entry.mnemonic if entry else f"FPU_{op:03X}"
        if mnem == "FBARR":
            return DecodedAtom(slot="alu1", raw=raw, mnemonic="FBARR", unit="FPU", op=op, is_nop=False)
        reads: set[str] = set()
        writes: set[str] = set()
        if mnem in ("FADD", "FSUB", "FMUL", "FDIV", "FCOM", "FUCOM"):
            reads.add(f"w{x}")
            reads.add(f"w{y}")
            if mnem not in ("FCOM", "FUCOM"):
                writes.add(f"w{d}")
            else:
                writes.add("fp_flags")
        elif mnem in ("FMOVF", "FCHS", "FSQRT", "FXAM", "FE2D", "FE2I", "FE2L", "FE2S", "FE2X", "FI2E", "FL2E", "FX2E", "FTNC16", "FTNC32", "FTNC64"):
            reads.add(f"w{y}")
            if mnem != "FXAM":
                writes.add(f"w{d}")
            else:
                writes.add("fp_flags")
        return DecodedAtom(
            slot="alu1", raw=raw, mnemonic=mnem, unit="FPU", op=op,
            d=d, x=x, y=y, width=80,
            reads=frozenset(reads), writes=frozenset(writes),
        )

    # 2. SYS / CSR (0x400..0x5FF)
    if 0x400 <= op < 0x600:
        # RDCSR across all 4 CSR banks: 0x460, 0x4E0, 0x560, 0x5E0 (and 0x5F0 special)
        if op in (0x460, 0x4E0, 0x560, 0x5E0, 0x5F0) and uimm8 == 3:
            mnem = "RDCSR" if op == 0x460 else f"RDCSR{(op - 0x460) >> 7}"
            csr_sym = "link" if (op == 0x460 and x == 58) else f"csr_{op:03x}_{x}"
            return DecodedAtom(
                slot="alu1", raw=raw, mnemonic=mnem, unit="SYS", op=op,
                d=d, x=x, csr_bank=op, csr_index=x,
                reads=frozenset({csr_sym}), writes=_reg_w(d),
            )
        # WRCSR register form across all 4 CSR banks: 0x468, 0x4E8, 0x568, 0x5E8
        if op in (0x468, 0x4E8, 0x568, 0x5E8) and d == 0 and (atom & 3) == 3:
            bank = op - 8
            mnem = "WRCSR" if op == 0x468 else f"WRCSR{(op - 0x468) >> 7}"
            csr_sym = "link" if (bank == 0x460 and x == 58) else f"csr_{bank:03x}_{x}"
            return DecodedAtom(
                slot="alu1", raw=raw, mnemonic=mnem, unit="SYS", op=op,
                d=0, x=x, y=y, csr_bank=bank, csr_index=x,
                reads=_reg_r(y), writes=frozenset({csr_sym}),
            )
        # WRCSR immediate form: 0x46B, 0x4EB, 0x56B, 0x5EB (and 0x478 clear, 0x57B mode-write)
        if op in (0x46B, 0x4EB, 0x56B, 0x5EB, 0x57B) and d == 0:
            bank = (op & ~0xB)
            mnem = "WRCSRI" if op == 0x46B else f"WRCSRI_{(op >> 7) & 3}"
            return DecodedAtom(
                slot="alu1", raw=raw, mnemonic=mnem, unit="SYS", op=op,
                d=0, x=x, imm=uimm8, use_imm=True, csr_bank=bank, csr_index=x,
                reads=frozenset(), writes=frozenset({f"csr_{bank:03x}_{x}"}),
            )
        # Write dispatch register (0x5F8)
        if op == 0x5F8 and d == 0 and x == 58 and (atom & 3) == 3:
            return DecodedAtom(
                slot="alu1", raw=raw, mnemonic="WRDISP", unit="SYS", op=op,
                d=0, x=x, y=y, csr_bank=0x5F0, csr_index=58,
                reads=_reg_r(y), writes=frozenset({"csr_5f0_58"}),
            )
        entry = isa.lookup_alu1(op)
        mnem = entry.mnemonic if entry else f"SYS_{op:03X}"
        reads_s: set[str] = set()
        writes_s: set[str] = set()
        if mnem in ("RDFLCH", "AGENSG", "AGENSL", "RDFPSEL"):
            reads_s |= set(_reg_r(x)) | set(_reg_r(y))
            writes_s |= set(_reg_w(d))
        elif mnem in ("WRFLCH", "WRDS", "WRCS", "WRCSG", "WRSS"):
            reads_s |= set(_reg_r(y))
            if mnem == "WRDS":
                writes_s |= set(_reg_w(d))
        elif mnem == "WEFUM":
            reads_s |= set(_reg_r(x))
            writes_s.add("eflags")
        return DecodedAtom(
            slot="alu1", raw=raw, mnemonic=mnem, unit="SYS", op=op,
            d=d, x=x, y=y, imm=uimm8,
            reads=frozenset(reads_s), writes=frozenset(writes_s),
        )

    # 3. PSEUDO / Special SYS (0x600..0x7FF)
    if 0x600 <= op < 0x800:
        entry = isa.lookup_alu1(op)
        if entry:
            mnem = entry.mnemonic
            unit = entry.unit
        elif op == 0x728:
            mnem, unit = "BARR", "SYS"
        elif op == 0x743:
            mnem, unit = "RDTIMER", "SYS"
        elif op == 0x74B:
            mnem, unit = "WRCTL", "SYS"
        elif op == 0x740:
            mnem, unit = "RDSEL", "SYS"
        elif op == 0x7C0:
            mnem, unit = "CODEPATCH", "SYS"
        else:
            mnem, unit = f"SYS_{op:03X}", "SYS"
        reads_s = set(_reg_r(x)) if op == 0x74B else set()
        writes_s = set(_reg_w(d)) if op in (0x743, 0x740) else set()
        return DecodedAtom(
            slot="alu1", raw=raw, mnemonic=mnem, unit=unit, op=op,
            d=d, x=x, y=y, imm=uimm8,
            reads=frozenset(reads_s), writes=frozenset(writes_s),
        )

    # 4. MMX (0x800..0xBFF): Block 4 (0x800..0x9FF) and Block 5 (0xA00..0xBFF)
    if 0x800 <= op < 0xC00:
        entry = isa.lookup_alu1(op)
        mnem = entry.mnemonic if entry else f"MMX_{op:03X}"
        width = (64, 8, 16, 32)[atom & 3]
        if mnem in ("PZERO", "PONE"):
            reads_f: frozenset[str] = frozenset()
            writes_f = frozenset({f"w{d}"})
        elif mnem in ("PMOV", "PNOT"):
            reads_f = frozenset({f"w{y}"})
            writes_f = frozenset({f"w{d}"})
        elif mnem == "PXOR" and x == y:
            reads_f = frozenset()
            writes_f = frozenset({f"w{d}"})
        else:
            reads_f = frozenset({f"w{x}", f"w{y}"})
            writes_f = frozenset({f"w{d}"})
        return DecodedAtom(
            slot="alu1", raw=raw, mnemonic=mnem, unit="MMX", op=op,
            d=d, x=x, y=y, width=width,
            reads=reads_f, writes=writes_f,
        )

    return DecodedAtom(
        slot="alu1", raw=raw, mnemonic=f"UNK_{op:03X}", unit="ALU", op=op,
        d=d, x=x, y=y, imm=uimm8,
    )


def _decode_lsu_atom(raw: int, isa: IsaTable) -> DecodedAtom:
    atom = raw & 0x1FFFFFFF
    op = atom >> 20
    d = (atom >> 14) & 63
    x = (atom >> 8) & 63
    y = (atom >> 2) & 63
    uimm8 = atom & 0xFF

    if atom == tm5.LSU_NOP:
        return DecodedAtom(
            slot="lsu", raw=raw, mnemonic="NOPM", unit="LSU", op=op, is_nop=True
        )

    entry = isa.lookup_lsu(op)
    mnem = entry.mnemonic if entry else f"LSU_{op:03X}"
    is_store = bool(op & 4)
    is_imm = (op & 3) != 0
    width_code = (op if is_imm else atom) & 3
    width = (32, 8, 16, 32)[width_code]

    # Classify memory space using TM5800 LSU x (for loads) / d (for stores) tag bits
    base_op = op & ~3
    is_wide = base_op in (0x080, 0x084, 0x088, 0x08C, 0x090, 0x094, 0x098, 0x09C, 0x0B0, 0x0B4, 0x0B8, 0x0BC)

    mem_space: str | None = None
    reads: set[str] = set()
    writes: set[str] = set()

    if base_op in (0x024, 0x02C):  # FLUSHC, FLUSHB
        mem_space = "cache"
        if not is_imm:
            reads |= set(_reg_r(y))
    elif is_wide:
        width = 64 if base_op in (0x098, 0x09C, 0x088, 0x08C) else 80
        if not is_store:
            if is_imm:
                mem_space = "local"
                writes.add(f"w{d}")
            else:
                if x in (4, 20):
                    mem_space = "ram"
                elif x == 16:
                    mem_space = "dram"
                elif x in (32, 48):
                    mem_space = "guest"
                else:
                    mem_space = "ram"
                reads |= set(_reg_r(y))
                writes.add(f"w{d}")
        else:
            if is_imm:
                mem_space = "local"
                reads.add(f"w{x}")
            else:
                if d in (12, 28):
                    mem_space = "ram"
                elif d == 24:
                    mem_space = "dram"
                elif d in (40, 56):
                    mem_space = "guest"
                elif d in (13, 29):
                    mem_space = "local"
                else:
                    mem_space = "ram"
                reads |= set(_reg_r(y)) | {f"w{x}"}
    elif not is_store:
        # Load / Probe / Xlate / Check
        if is_imm and x in (4, 5, 6, 20, 21):
            mem_space = "local"
            reads.add(f"local{x & 7}_{uimm8}")
            if width < 32 and d < 8:
                reads |= set(_reg_r(d))
            writes |= set(_reg_w(d))
        else:
            if x in (1, 17):
                mem_space = "rom"
            elif x in (4, 20):
                mem_space = "ram"
            elif x == 6:
                mem_space = "config"
            elif x in (5, 21):
                mem_space = "local"
            elif x == 18 or (atom == 0x040012A1):
                mem_space = "io"
            elif x in (32, 48, 49, 56):
                mem_space = "guest"
            else:
                mem_space = "ram"
            reads |= set(_reg_r(y))
            if base_op in (0x058,):  # LDL reads old d for tail merge
                reads |= set(_reg_r(d))
            if width < 32 and d < 8:
                reads |= set(_reg_r(d))
            if base_op not in (0x0C0, 0x0D0, 0x0D8):  # checks don't write d
                writes |= set(_reg_w(d))
    else:
        # Store / Store-check
        if is_imm and d in (12, 13, 14, 21, 28, 29):
            mem_space = "local"
            reads |= set(_reg_r(x))
            writes.add(f"local{d & 7}_{uimm8}")
        else:
            if d in (12, 28):
                mem_space = "ram"
            elif d in (13, 29):
                mem_space = "local"
            elif d == 14:
                mem_space = "config"
            elif d == 10 or d == 26:
                mem_space = "io"
            elif d in (40, 56):
                mem_space = "guest"
            else:
                mem_space = "ram"
            reads |= set(_reg_r(y))
            if base_op not in (0x0C4, 0x0D4, 0x0DC):  # checks don't read value x
                reads |= set(_reg_r(x))

    return DecodedAtom(
        slot="lsu", raw=raw, mnemonic=mnem, unit="LSU", op=op,
        d=d, x=x, y=None if is_imm else y,
        imm=uimm8 if is_imm else None, use_imm=is_imm,
        width=width, mem_space=mem_space,
        reads=frozenset(reads), writes=frozenset(writes),
    )


def _decode_bru_atom(raw: int, pc: int, size: int) -> DecodedAtom:
    w = raw
    target = (w & 0x7FFFFF) << 3
    is_iram = bool(w & 0x800000)
    top3 = w >> 29
    cc = (w >> 25) & 15
    next_pc = pc + size

    # Indirect jump / call / return via %link or %dispatch
    if (w & 0x80000000) == 0:
        if w == 0x00400000:
            return DecodedAtom(
                slot="bru", raw=w, mnemonic="JMP_DISP", unit="BR", op=w >> 24,
                branch_kind="jmp_disp", reads=frozenset({"csr_5f0_58"}),
            )
        if w == 0x02000000:
            return DecodedAtom(
                slot="bru", raw=w, mnemonic="CALLL", unit="BR", op=0x82,
                branch_kind="call_link", reads=frozenset({"link"}),
                writes=frozenset({"link"}),
            )
        if w in (0x00000000, 0x01000000):
            return DecodedAtom(
                slot="bru", raw=w, mnemonic="RET", unit="BR", op=0xC2,
                branch_kind="jmp_link", reads=frozenset({"link"}),
            )
        if top3 == 1:  # Native conditional return via %link
            return DecodedAtom(
                slot="bru", raw=w, mnemonic=f"RET_{CC_NAMES[cc].upper()}", unit="BR", op=w >> 24,
                cc=cc, cc_domain="native", branch_kind="retcc",
                reads=frozenset({"link", "flags"}),
            )
        if top3 == 3:  # x86 conditional return via %link
            return DecodedAtom(
                slot="bru", raw=w, mnemonic=f"RET_X86_{CC_NAMES[cc].upper()}", unit="BR", op=w >> 24,
                cc=cc, cc_domain="x86", branch_kind="retcc",
                reads=frozenset({"link", "eflags"}),
            )
        if top3 == 2:  # FP conditional return via %link
            return DecodedAtom(
                slot="bru", raw=w, mnemonic=f"FRET_{cc}", unit="BR", op=w >> 24,
                cc=cc, cc_domain="fp", branch_kind="retcc",
                reads=frozenset({"link", "fp_flags"}),
            )
        return DecodedAtom(
            slot="bru", raw=w, mnemonic=f"BRU_IND_{w >> 24:02X}", unit="BR", op=w >> 24,
            branch_kind="jmp_link", reads=frozenset({"link"}),
        )

    # Direct branches / calls (bit 31 set)
    if top3 == 4:
        # Unconditional BR or CALL (bit 25 = link)
        is_call = bool(w & (1 << 25))
        if is_iram and not is_call:
            # Check for shared IRAM %link delay trampoline!
            if (IRAM_TRAMPOLINE_NOCMIT[0] <= target <= IRAM_TRAMPOLINE_NOCMIT[1]
                    or IRAM_TRAMPOLINE_CMIT[0] <= target <= IRAM_TRAMPOLINE_CMIT[1]):
                return DecodedAtom(
                    slot="bru", raw=w, mnemonic="BR_IRAM_LINK", unit="BR", op=w >> 24,
                    branch_kind="iram_trampoline", branch_target=target, is_iram=True,
                    reads=frozenset({"link"}),
                )
        if is_call:
            return DecodedAtom(
                slot="bru", raw=w, mnemonic="CALL", unit="BR", op=0xA2,
                branch_kind="call", branch_target=target, is_iram=is_iram,
                imm=next_pc, writes=frozenset({"link"}),
            )
        return DecodedAtom(
            slot="bru", raw=w, mnemonic="BR", unit="BR", op=0xA0,
            branch_kind="br", branch_target=target, is_iram=is_iram,
        )

    if top3 == 5:  # Native-flags conditional branch (ABRCC)
        return DecodedAtom(
            slot="bru", raw=w, mnemonic=f"ABRCC_{CC_NAMES[cc].upper()}", unit="BR", op=0xA8,
            cc=cc, cc_domain="native", branch_kind="brcc",
            branch_target=target, is_iram=is_iram, reads=frozenset({"flags"}),
        )

    if top3 == 6:  # FP-flags conditional branch (FBRCC)
        return DecodedAtom(
            slot="bru", raw=w, mnemonic=f"FBRCC_{cc}", unit="BR", op=0xB0,
            cc=cc, cc_domain="fp", branch_kind="brcc",
            branch_target=target, is_iram=is_iram, reads=frozenset({"fp_flags"}),
        )

    if top3 == 7:  # x86-flags conditional branch (BRCC)
        # Note: in tm5.py, w >> 23 == 0x1D8 (0xECxxxxxx) is also native br.cc in some contexts,
        # while 0xE4..0xFE without bit 23 are x86 flags. Check exact top3==7:
        return DecodedAtom(
            slot="bru", raw=w, mnemonic=f"BRCC_{CC_NAMES[cc].upper()}", unit="BR", op=0xB8,
            cc=cc, cc_domain="x86", branch_kind="brcc",
            branch_target=target, is_iram=is_iram, reads=frozenset({"eflags"}),
        )

    return DecodedAtom(
        slot="bru", raw=w, mnemonic=f"BRU_{w >> 24:02X}", unit="BR", op=w >> 24,
        branch_kind="br", branch_target=target, is_iram=is_iram,
    )


def decode_bundle(
    words: tuple[int, ...],
    pc: int = 0,
    isa: IsaTable | None = None,
) -> DecodedBundle:
    """Decode a 2-word (64-bit) or 4-word (128-bit) TM5800 bundle at pc."""
    table = isa or load_isa_table()
    b = tm5.decode(words)
    size = len(words) * 4
    form = (words[1] >> 29) & 3
    atoms: list[DecodedAtom] = []
    for slot, raw in b.alu:
        atoms.append(_decode_alu_atom(slot, raw, b.literal, table))
    if b.memory is not None:
        atoms.append(_decode_lsu_atom(b.memory, table))
    if b.branch is not None:
        atoms.append(_decode_bru_atom(b.branch, pc, size))
    return DecodedBundle(
        pc=pc,
        size=size,
        words=b.words,
        form=form,
        commit=b.commit,
        literal=b.literal,
        atoms=tuple(atoms),
    )


def decode_at(image: BinaryImage, pc: int, isa: IsaTable | None = None) -> DecodedBundle:
    """Fetch and decode one TM5800 bundle from image at virtual address pc."""
    if pc & 7:
        raise ValueError(f"Unaligned bundle PC 0x{pc:08x}")
    a, b = struct.unpack_from("<2I", image.data, pc - image.base)
    if a == 0 and b == 0:
        return DecodedBundle(
            pc=pc,
            size=8,
            words=(0, 0),
            form=0,
            commit=False,
            literal=None,
            atoms=(
                DecodedAtom(slot="alu0", raw=0, mnemonic="ZERO_PAD", unit="ALU", op=0, is_nop=True),
                DecodedAtom(slot="alu1", raw=0, mnemonic="ZERO_PAD", unit="ALU", op=0, is_nop=True),
            ),
        )
    form = (b >> 29) & 3
    if form == 0:
        if image.contains(pc, 16):
            c, d = struct.unpack_from("<2I", image.data, pc - image.base + 8)
            return decode_bundle((a, b, c, d), pc=pc, isa=isa)
        return DecodedBundle(
            pc=pc,
            size=8,
            words=(a, b),
            form=0,
            commit=False,
            literal=None,
            atoms=(
                DecodedAtom(slot="alu0", raw=b, mnemonic="DATA_WORD", unit="PSEUDO", op=0, is_nop=True),
            ),
        )
    return decode_bundle((a, b), pc=pc, isa=isa)


def decode_stream(
    image: BinaryImage,
    start: int,
    end: int,
    isa: IsaTable | None = None,
) -> list[DecodedBundle]:
    """Linearly decode bundles across [start, end) in image."""
    table = isa or load_isa_table()
    out: list[DecodedBundle] = []
    pc = start
    while pc + 8 <= end:
        bnd = decode_at(image, pc, isa=table)
        out.append(bnd)
        pc += bnd.size
    return out


def format_atom(atom: DecodedAtom) -> str:
    """Format a DecodedAtom into readable P95 VLIW assembly text."""
    if atom.is_nop:
        return atom.mnemonic
    if atom.slot == "bru":
        if atom.branch_kind == "iram_trampoline":
            return f"{atom.mnemonic} IRAM+0x{atom.branch_target:x}"
        if atom.branch_target is not None:
            pfx = "IRAM+" if atom.is_iram else "0x"
            return f"{atom.mnemonic} {pfx}{atom.branch_target:x}"
        return atom.mnemonic
    if atom.slot == "lsu":
        sp = f".{atom.mem_space}" if atom.mem_space else ""
        w = f".{atom.width}" if atom.width != 32 else ""
        if atom.op & 4:  # store
            if atom.use_imm:
                return f"{atom.mnemonic}{sp}{w} [local{atom.d & 7}+{atom.imm:#x}], r{atom.x}"
            return f"{atom.mnemonic}{sp}{w} [r{atom.y}], r{atom.x}"
        else:
            if atom.use_imm:
                return f"{atom.mnemonic}{sp}{w} r{atom.d}, [local{atom.x & 7}+{atom.imm:#x}]"
            return f"{atom.mnemonic}{sp}{w} r{atom.d}, [r{atom.y}]"
    if atom.unit == "SYS":
        if atom.mnemonic.startswith("RDCSR"):
            return f"{atom.mnemonic} r{atom.d}, csr({atom.csr_bank:#x},{atom.csr_index})"
        if atom.mnemonic.startswith("WRCSR"):
            rhs = f"{atom.imm:#x}" if atom.use_imm else f"r{atom.y}"
            return f"{atom.mnemonic} csr({atom.csr_bank:#x},{atom.csr_index}), {rhs}"
        return f"{atom.mnemonic} d={atom.d} x={atom.x} y={atom.y}"
    if atom.unit in ("FPU", "MMX"):
        return f"{atom.mnemonic} w{atom.d}, w{atom.x}, w{atom.y}"
    # ALU
    parts = [atom.mnemonic]
    if atom.d is not None:
        parts.append(f"r{atom.d},")
    if atom.x is not None:
        parts.append(f"r{atom.x},")
    if atom.use_imm and atom.imm is not None:
        parts.append(f"0x{atom.imm & 0xFFFFFFFF:x}" if atom.use_lit else str(atom.imm))
    elif atom.y is not None:
        parts.append(f"r{atom.y}")
    return " ".join(parts).rstrip(",")


def format_bundle(bnd: DecodedBundle) -> str:
    """Format a DecodedBundle as a single human-readable VLIW line."""
    slots = " | ".join(format_atom(a) for a in bnd.atoms)
    cmit = " | CMIT" if bnd.commit else ""
    return f"0x{bnd.pc:06x}: {slots}{cmit}"
