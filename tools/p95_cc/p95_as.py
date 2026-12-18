#!/usr/bin/env python3
"""Transmeta Crusoe P95 (TM5800) VLIW Scheduler, Bundler & Assembler (`p95_as`).

Assembles sequential or explicitly-bundled P95 VLIW assembly into bit-exact
TM5800 64-bit (forms 1/2/3) and 128-bit (form 0) molecules, verified against
`tm5/tm5.py` and `tm5/test_vaio_real_silicon_audit.py::audit_tm5_blob`.

Hardware & CMS 4.3.0#7 invariants enforced:
  - Strict ALU1-only placement for shifts, rotates, PVS (0x07B), SH1/2/3ADD,
    conditional selects (SEL*/ASEL*), CSR/SYS (RDCSR/WRCSR), and MMX IMULS.
  - Strict ALU0-only placement for 32-bit literal ops (ADDI/ORI/ANDI/SUBI/XORI/ASUBI/AANDI).
  - Real-silicon RAM selectors: LDR.ram (op=0x050, x=20), ST.ram (op=0x044, d=28).
  - Exact TM5800 latencies: ALU->ALU=1, ALU->LSU=2 (lsu_delay=2), IMULS->FIST=5,
    CALL->MFLR>=1, MTLR->RET=5 (via IRAM+0x410..0x430/0x3e0..0x400 slide or
    3+ NOPs + FENCE in standalone mode), non-CMIT ST->RET=2.
  - 100% 16-byte alignment of 128-bit (form 0) molecules via zero-cycle expansion
    of preceding 8-byte bundles and `14b00000 20000000` inter-function padding.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import struct
import sys
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
TM5_DIR = REPO_ROOT / "tm5"
if str(TM5_DIR) not in sys.path:
    sys.path.insert(0, str(TM5_DIR))

NOP_ATOM = 0x14B00000
LSU_NOP_ATOM = 0x03B00600
FENCE_ATOM = 0x02C00003
ILLEGAL_PAD_WORDS = (0x14B00000, 0x20000000)

REG_SP = 47
REG_SINK = 62
REG_ZERO = 63

# Condition codes matching tm5.Flags.condition & x86 cc
CC_MAP: dict[str, int] = {
    "o": 0, "no": 1,
    "b": 2, "c": 2, "ltu": 2, "nae": 2,
    "ae": 3, "nc": 3, "geu": 3, "nb": 3,
    "e": 4, "eq": 4, "z": 4,
    "ne": 5, "nz": 5,
    "be": 6, "leu": 6, "na": 6,
    "a": 7, "gtu": 7, "nbe": 7,
    "s": 8, "ns": 9,
    "p": 10, "np": 11,
    "l": 12, "lt": 12, "nge": 12,
    "ge": 13, "nl": 13,
    "le": 14, "ng": 14,
    "g": 15, "gt": 15, "nle": 15,
}

# Dual-slot ALU register-register opcodes (base op, width bits in atom[1:0])
ALU_RR_OPS: dict[str, tuple[int, str | None]] = {
    "add": (0x100, None),
    "add.g": (0x104, "x86"),
    "sub": (0x130, None),
    "sub.g": (0x134, "x86"),
    "and": (0x120, None),
    "and.g": (0x124, "x86"),
    "andn": (0x110, None),
    "or": (0x138, None),
    "or.g": (0x13C, "x86"),
    "xor": (0x118, None),
    "xor.g": (0x11C, "x86"),
    "asub": (0x170, "native"),
    "aand": (0x160, "native"),
    "aor": (0x178, "native"),
    "aandn": (0x150, "native"),
    "not": (0x0E0, None),
}

# Dual-slot ALU 8-bit immediate opcodes (32-bit width: base | 3)
ALU_IMM8_OPS: dict[str, tuple[int, str | None]] = {
    "add": (0x103, None),
    "add.g": (0x107, "x86"),
    "sub": (0x133, None),
    "sub.g": (0x137, "x86"),
    "and": (0x123, None),
    "and.g": (0x127, "x86"),
    "andn": (0x113, None),
    "or": (0x13B, None),
    "or.8": (0x139, None),
    "or.16": (0x13A, None),
    "or.g": (0x13F, "x86"),
    "xor": (0x11B, None),
    "asub": (0x173, "native"),
    "aand": (0x163, "native"),
    "aor": (0x17B, "native"),
    "aandn": (0x153, "native"),
}

# ALU0-only 32-bit literal opcodes
ALU_LIT32_OPS: dict[str, tuple[int, str | None]] = {
    "addi": (0x183, None),
    "subi": (0x1B3, None),
    "subi.g": (0x1B7, "x86"),
    "andi": (0x1A3, None),
    "andi.g": (0x1A7, "x86"),
    "ori": (0x1BB, None),
    "ori.g": (0x1BF, "x86"),
    "xori": (0x19B, None),
    "asubi": (0x1F3, "native"),
    "aandi": (0x1E3, "native"),
}

# ALU1-only register-register ops
ALU1_RR_OPS: dict[str, int] = {
    "sh1add": 0x048,
    "sh2add": 0x050,
    "sh3add": 0x058,
    "sar": 0x088,
    "shl": 0x090,
    "shr": 0x098,
    "rol": 0x0A0,
}

# ALU1-only immediate ops
ALU1_IMM_OPS: dict[str, int] = {
    "sh1add": 0x04B,
    "sh2add": 0x053,
    "sh3add": 0x05B,
    "pvs": 0x07B,
    "sar": 0x08B,
    "shl": 0x093,
    "shr": 0x09B,
    "rol": 0x0A3,
    "ror": 0x0AB,
}

# ALU1-only conditional select ops (native flags & x86 flags)
SEL_NATIVE_RR: dict[str, int] = {
    "aselb": 0x198, "asele": 0x1A8, "aselbe": 0x1B8,
    "asels": 0x1C8, "asell": 0x1E8, "aselle": 0x1F8,
}
SEL_NATIVE_IMM: dict[str, int] = {
    "aselb": 0x19B, "asele": 0x1AB, "aselbe": 0x1BB,
    "asels": 0x1CB, "asell": 0x1EB, "aselle": 0x1FB,
}
SEL_X86_RR: dict[str, int] = {
    "selb": 0x190, "sele": 0x1A0, "selbe": 0x1B0,
    "sell": 0x1E0, "selle": 0x1F0,
}
SEL_X86_IMM: dict[str, int] = {
    "selb": 0x193, "sele": 0x1A3, "selbe": 0x1B3,
    "sell": 0x1E3, "selle": 0x1F3,
}


def _enc_rr(op: int, d: int, x: int, y: int, width_code: int = 3) -> int:
    return (op << 20) | ((d & 63) << 14) | ((x & 63) << 8) | ((y & 63) << 2) | (width_code & 3)


def _enc_imm8(op: int, d: int, x: int, imm: int) -> int:
    return (op << 20) | ((d & 63) << 14) | ((x & 63) << 8) | (imm & 0xFF)


def _enc_lit_op(op: int, d: int, x: int) -> int:
    return (op << 20) | ((d & 63) << 14) | ((x & 63) << 8)


def _parse_reg(tok: str) -> int | None:
    t = tok.strip().lower()
    if t in ("%sp", "sp"):
        return REG_SP
    if t in ("%zero", "zero", "$zero"):
        return REG_ZERO
    if t in ("%sink", "sink"):
        return REG_SINK
    m = re.fullmatch(r"%?[rw](\d+)", t)
    if m:
        r = int(m.group(1))
        if 0 <= r <= 63:
            return r
    return None


def _parse_int(tok: str) -> int | None:
    t = tok.strip()
    try:
        return int(t, 0)
    except ValueError:
        return None


def _fits_s8(val: int) -> bool:
    return -128 <= val <= 127


def _fits_u8(val: int) -> bool:
    return 0 <= val <= 255


@dataclass
class Atom:
    """Single parsed P95 operation ready for scheduling and TM5800 encoding."""

    kind: str  # "alu_any", "alu0_lit", "alu1", "lsu", "bru", "nop"
    mnemonic: str
    word: int = NOP_ATOM
    literal: int | None = None
    literal_sym: str | None = None
    literal_addend: int = 0
    branch_sym: str | None = None
    branch_prefix: int = 0
    is_iram_branch: bool = False
    reads: frozenset[str] = field(default_factory=frozenset)
    writes: frozenset[str] = field(default_factory=frozenset)
    is_load: bool = False
    is_store: bool = False
    is_ram_load: bool = False
    is_ram_store: bool = False
    is_local_mem: bool = False
    is_mflr: bool = False
    is_mtlr: bool = False
    is_ret: bool = False
    is_cond_ret: bool = False
    is_call: bool = False
    is_branch: bool = False
    is_imuls: bool = False
    is_fence: bool = False
    is_barrier: bool = False
    is_ext_width_merge: bool = False
    alu_only_nop: bool = False
    # Optional exact GPR bitfield tags for safe post-pass local temp renaming
    gpr_dst: str | None = None  # "d" or None
    gpr_srcs: tuple[str, ...] = ()  # subset of ("x", "y")
    is_raw_escape: bool = False
    src_line: str = ""


@dataclass
class BundleIR:
    """One scheduled 1-cycle TM5800 VLIW bundle (64-bit or 128-bit)."""

    alu0: Atom | None = None
    alu1: Atom | None = None
    lsu: Atom | None = None
    bru: Atom | None = None
    commit: bool = True
    force_128: bool = False
    pc: int = 0
    is_pad_illegal: bool = False
    raw_words: tuple[int, ...] | None = None
    # List of (word_index, reloc_kind, sym_name, addend) where reloc_kind in ("BR23", "ABS32")
    raw_relocs: list[tuple[int, str, str, int]] = field(default_factory=list)

    def needs_128(self) -> bool:
        if self.raw_words is not None:
            return len(self.raw_words) == 4
        if self.is_pad_illegal:
            return False
        if self.force_128:
            return True
        has_a0 = self.alu0 is not None
        has_a1 = self.alu1 is not None
        has_lsu = self.lsu is not None
        has_bru = self.bru is not None
        has_lit = self.alu0 is not None and self.alu0.kind == "alu0_lit"
        # Form 2 (8B): alu0 + (alu1 OR lit), no lsu, no bru
        if not has_lsu and not has_bru:
            if has_lit and has_a1:
                return True
            return False
        # Form 1 (8B): alu1 + lsu (no alu0, no lit, no bru)
        if has_lsu and not has_a0 and not has_lit and not has_bru:
            return False
        # Form 3 (8B): bru + alu0 (no alu1, no lit, no lsu)
        if has_bru and not has_a1 and not has_lit and not has_lsu:
            return False
        return True

    @property
    def size(self) -> int:
        if self.raw_words is not None:
            return len(self.raw_words) * 4
        return 16 if self.needs_128() else 8

    def encode(
        self,
        sym_addrs: dict[str, int],
        *,
        allow_unresolved: bool = False,
        reloc_out: list[tuple[int, str, str, int]] | None = None,
        base_off: int = 0,
    ) -> bytes:
        if self.raw_words is not None:
            ws = list(self.raw_words)
            for widx, rkind, sym, addend in self.raw_relocs:
                if reloc_out is not None:
                    reloc_out.append((base_off + widx * 4, rkind, sym, addend))
                if sym in sym_addrs:
                    tgt = (sym_addrs[sym] + addend) & 0xFFFFFFFF
                    if rkind == "BR23":
                        if tgt & 7:
                            raise ValueError(f"Unaligned branch target {sym}=0x{tgt:x}")
                        ws[widx] = (ws[widx] & 0xFF800000) | ((tgt >> 3) & 0x7FFFFF)
                    elif rkind == "ABS32":
                        ws[widx] = tgt
                    else:
                        raise ValueError(f"Unknown raw reloc kind: {rkind}")
                elif not allow_unresolved:
                    raise ValueError(f"Unresolved symbol in .bundle: {sym}")
            return struct.pack(f"<{len(ws)}I", *ws)

        if self.is_pad_illegal:
            return struct.pack("<2I", *ILLEGAL_PAD_WORDS)

        def resolve_lit(a: Atom, widx: int) -> int:
            if a.literal_sym is not None:
                if reloc_out is not None:
                    reloc_out.append((base_off + widx * 4, "ABS32", a.literal_sym, a.literal_addend))
                if a.literal_sym not in sym_addrs:
                    if allow_unresolved:
                        return a.literal_addend & 0xFFFFFFFF
                    raise ValueError(f"Unresolved symbol in literal: {a.literal_sym}")
                return (sym_addrs[a.literal_sym] + a.literal_addend) & 0xFFFFFFFF
            assert a.literal is not None
            return a.literal & 0xFFFFFFFF

        def resolve_br(a: Atom, widx: int) -> int:
            if a.branch_sym is not None:
                if reloc_out is not None:
                    reloc_out.append((base_off + widx * 4, "BR23", a.branch_sym, 0))
                iram_bit = 0x800000 if a.is_iram_branch else 0
                if a.branch_sym not in sym_addrs:
                    if allow_unresolved:
                        return a.branch_prefix | iram_bit
                    raise ValueError(f"Unresolved branch target: {a.branch_sym}")
                tgt = sym_addrs[a.branch_sym]
                if tgt & 7:
                    raise ValueError(f"Unaligned branch target {a.branch_sym}=0x{tgt:x}")
                return a.branch_prefix | iram_bit | ((tgt >> 3) & 0x7FFFFF)
            return a.word & 0xFFFFFFFF

        cbit = 0x80000000 if self.commit else 0
        has_a0 = self.alu0 is not None
        has_a1 = self.alu1 is not None
        has_lsu = self.lsu is not None
        has_bru = self.bru is not None
        has_lit = self.alu0 is not None and self.alu0.kind == "alu0_lit"

        if self.needs_128():
            if has_bru and has_lit:
                raise ValueError(f"Bundle at 0x{self.pc:x} cannot combine literal and branch")
            a0_w = self.alu0.word if has_a0 else NOP_ATOM
            a1_w = self.alu1.word if has_a1 else NOP_ATOM
            lsu_w = self.lsu.word if has_lsu else LSU_NOP_ATOM
            if has_bru:
                w0 = resolve_br(self.bru, 0)
                w1 = 0x80000000 | (a0_w & 0x1FFFFFFF)
            elif has_lit:
                w0 = resolve_lit(self.alu0, 0)
                w1 = a0_w & 0x1FFFFFFF
            else:
                w0 = NOP_ATOM
                w1 = a0_w & 0x1FFFFFFF
            w2 = a1_w & 0xFFFFFFFF
            w3 = cbit | (lsu_w & 0x1FFFFFFF)
            return struct.pack("<4I", w0, w1, w2, w3)

        # 64-bit forms
        if has_lsu:
            # Form 1: {alu1, lsu}
            w0 = self.alu1.word if has_a1 else NOP_ATOM
            w1 = cbit | 0x20000000 | (self.lsu.word & 0x1FFFFFFF)
            return struct.pack("<2I", w0, w1)
        if has_bru:
            # Form 3: {br, alu0}
            w0 = resolve_br(self.bru, 0)
            w1 = cbit | 0x60000000 | ((self.alu0.word if has_a0 else NOP_ATOM) & 0x1FFFFFFF)
            return struct.pack("<2I", w0, w1)
        # Form 2: {alu1 or lit, alu0}
        if has_lit:
            w0 = resolve_lit(self.alu0, 0)
            w1 = cbit | 0x40000000 | (self.alu0.word & 0x1FFFFFFF)
        else:
            w0 = self.alu1.word if has_a1 else NOP_ATOM
            w1 = cbit | 0x40000000 | ((self.alu0.word if has_a0 else NOP_ATOM) & 0x1FFFFFFF)
        return struct.pack("<2I", w0, w1)


def _rset(r: int | None) -> frozenset[str]:
    if r is None or r == REG_ZERO:
        return frozenset()
    return frozenset({f"r{r}"})


def _wset(r: int | None) -> frozenset[str]:
    if r is None or r in (REG_SINK, REG_ZERO):
        return frozenset()
    return frozenset({f"r{r}"})


def _split_operands(rest: str) -> list[str]:
    # Split by commas outside brackets/parens
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in rest:
        if ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_sym_expr(tok: str) -> tuple[str | None, int]:
    """Parse `sym`, `sym+4`, `sym-8`, or pure integer."""
    t = tok.strip()
    iv = _parse_int(t)
    if iv is not None:
        return None, iv
    m = re.fullmatch(r"([A-Za-z_.$][A-Za-z0-9_.$]*)\s*([+-]\s*(?:0x[0-9a-fA-F]+|\d+))?", t)
    if not m:
        raise ValueError(f"Invalid symbol/immediate expression: {tok!r}")
    sym = m.group(1)
    addend = int(m.group(2).replace(" ", ""), 0) if m.group(2) else 0
    return sym, addend


def _parse_mem_bracket(tok: str) -> tuple[str, int | None, int]:
    """Parse `[r40]`, `[local5+0x8]`, `[local4+8]` -> (space, reg_or_none, imm_or_bank)."""
    t = tok.strip()
    if not (t.startswith("[") and t.endswith("]")):
        raise ValueError(f"Expected memory operand [..], got {tok!r}")
    inner = t[1:-1].strip()
    m = re.fullmatch(r"local(\d+)\s*\+\s*(0x[0-9a-fA-F]+|\d+)", inner, re.IGNORECASE)
    if m:
        return ("local", int(m.group(1)), int(m.group(2), 0))
    r = _parse_reg(inner)
    if r is not None:
        return ("ram", r, 0)
    raise ValueError(f"Unsupported memory addressing form: {tok!r} (TM5800 LSU is [rY] only)")


def parse_atom(text: str, *, commit: bool = True) -> Atom:
    """Parse one P95 instruction atom into an Atom IR object."""
    raw_line = text.strip()
    if not raw_line:
        raise ValueError("Empty atom")
    parts = raw_line.split(None, 1)
    mnem = parts[0].lower()
    ops = _split_operands(parts[1]) if len(parts) > 1 else []

    # NOP / NOPM / FENCE / FLUSHC
    if mnem == "nop":
        return Atom(kind="nop", mnemonic="nop", word=NOP_ATOM, alu_only_nop=True, src_line=raw_line)
    if mnem == "nopm":
        return Atom(kind="lsu", mnemonic="nopm", word=LSU_NOP_ATOM, src_line=raw_line)
    if mnem in ("fence", "flushb"):
        return Atom(kind="lsu", mnemonic="fence", word=FENCE_ATOM, is_fence=True, is_barrier=True, src_line=raw_line)
    if mnem == "flushc":
        if len(ops) != 1:
            raise ValueError(f"flushc expects [rY]: {raw_line}")
        _, ry, _ = _parse_mem_bracket(ops[0])
        assert ry is not None
        w = (0x024 << 20) | (12 << 14) | ((ry & 63) << 2) | 3
        return Atom(kind="lsu", mnemonic="flushc", word=w, reads=_rset(ry), is_barrier=True, src_line=raw_line)

    # Pseudo-moves & canonical idioms
    if mnem == "mov":
        if len(ops) != 2:
            raise ValueError(f"mov expects 2 ops: {raw_line}")
        rd = _parse_reg(ops[0])
        assert rd is not None
        rs = _parse_reg(ops[1])
        if rs is not None:
            # Canonical CMS 4.3.0#7 register move: OR rD, rX, r63 (or OR rD, r63, r63 for zero)
            return Atom(
                kind="alu_any", mnemonic="or", word=_enc_rr(0x138, rd, rs, REG_ZERO),
                reads=_rset(rs), writes=_wset(rd), src_line=raw_line,
            )
        sym, val = _parse_sym_expr(ops[1])
        if sym is None and val == 0:
            return Atom(
                kind="alu_any", mnemonic="or", word=_enc_rr(0x138, rd, REG_ZERO, REG_ZERO),
                reads=frozenset(), writes=_wset(rd), src_line=raw_line,
            )
        if sym is None and _fits_s8(val):
            return Atom(
                kind="alu_any", mnemonic="or", word=_enc_imm8(0x13B, rd, REG_ZERO, val),
                reads=frozenset(), writes=_wset(rd), src_line=raw_line,
            )
        # 32-bit literal: ADDI for symbol addresses, ORI for numeric constants
        op = 0x183 if sym is not None else 0x1BB
        m_name = "addi" if sym is not None else "ori"
        return Atom(
            kind="alu0_lit", mnemonic=m_name, word=_enc_lit_op(op, rd, REG_ZERO),
            literal=None if sym is not None else val, literal_sym=sym, literal_addend=val if sym is not None else 0,
            reads=frozenset(), writes=_wset(rd), src_line=raw_line,
        )

    if mnem in ("li", "movi"):
        if len(ops) != 2:
            raise ValueError(f"{mnem} expects 2 ops: {raw_line}")
        rd = _parse_reg(ops[0])
        assert rd is not None
        sym, val = _parse_sym_expr(ops[1])
        op = 0x183 if sym is not None else 0x1BB
        return Atom(
            kind="alu0_lit", mnemonic="addi" if sym is not None else "ori",
            word=_enc_lit_op(op, rd, REG_ZERO),
            literal=None if sym is not None else val, literal_sym=sym, literal_addend=val if sym is not None else 0,
            reads=frozenset(), writes=_wset(rd), src_line=raw_line,
        )

    if mnem == "la":
        if len(ops) != 2:
            raise ValueError(f"la expects 2 ops: {raw_line}")
        rd = _parse_reg(ops[0])
        assert rd is not None
        sym, val = _parse_sym_expr(ops[1])
        return Atom(
            kind="alu0_lit", mnemonic="addi", word=_enc_lit_op(0x183, rd, REG_ZERO),
            literal=None if sym is not None else val, literal_sym=sym, literal_addend=val if sym is not None else 0,
            reads=frozenset(), writes=_wset(rd), src_line=raw_line,
        )

    # MFLR / MTLR / RDCSR / WRCSR
    if mnem == "mflr":
        if len(ops) != 1:
            raise ValueError(f"mflr expects rD: {raw_line}")
        rd = _parse_reg(ops[0])
        assert rd is not None
        w = (0x460 << 20) | ((rd & 63) << 14) | (58 << 8) | 3
        return Atom(
            kind="alu1", mnemonic="rdcsr", word=w,
            reads=frozenset({"link"}), writes=_wset(rd), is_mflr=True, src_line=raw_line,
        )
    if mnem == "mtlr":
        if len(ops) != 1:
            raise ValueError(f"mtlr expects rY: {raw_line}")
        ry = _parse_reg(ops[0])
        assert ry is not None
        w = (0x468 << 20) | (58 << 8) | ((ry & 63) << 2) | 3
        return Atom(
            kind="alu1", mnemonic="wrcsr", word=w,
            reads=_rset(ry), writes=frozenset({"link"}), is_mtlr=True, src_line=raw_line,
        )
    if mnem == "rdcsr":
        # rdcsr rD, bank, idx
        if len(ops) != 3:
            raise ValueError(f"rdcsr expects rD, bank, idx: {raw_line}")
        rd = _parse_reg(ops[0])
        bank = int(ops[1], 0)
        idx = int(ops[2], 0)
        assert rd is not None
        is_lk = bank == 0x460 and idx == 58
        sym = "link" if is_lk else f"csr_{bank:x}_{idx}"
        w = (bank << 20) | ((rd & 63) << 14) | ((idx & 63) << 8) | 3
        return Atom(
            kind="alu1", mnemonic="rdcsr", word=w,
            reads=frozenset({sym}), writes=_wset(rd), is_mflr=is_lk, src_line=raw_line,
        )
    if mnem == "wrcsr":
        # wrcsr bank, idx, rY
        if len(ops) != 3:
            raise ValueError(f"wrcsr expects bank, idx, rY: {raw_line}")
        bank = int(ops[0], 0)
        idx = int(ops[1], 0)
        ry = _parse_reg(ops[2])
        assert ry is not None
        is_lk = bank == 0x460 and idx == 58
        sym = "link" if is_lk else f"csr_{bank:x}_{idx}"
        w = ((bank + 8) << 20) | ((idx & 63) << 8) | ((ry & 63) << 2) | 3
        return Atom(
            kind="alu1", mnemonic="wrcsr", word=w,
            reads=_rset(ry), writes=frozenset({sym}), is_mtlr=is_lk, src_line=raw_line,
        )

    # Sign/zero extensions: zext8, sext8, sext16, ext8
    if mnem == "zext8":
        rd, rs = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rs is not None
        return Atom(
            kind="alu_any", mnemonic="ext8", word=_enc_rr(0x0C8, rd, REG_ZERO, rs),
            reads=_rset(rs), writes=_wset(rd), src_line=raw_line,
        )
    if mnem == "sext8":
        rd, rs = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rs is not None
        return Atom(
            kind="alu1", mnemonic="sext", word=_enc_rr(0x0C8, rd, rs, rs),
            reads=_rset(rs), writes=_wset(rd), src_line=raw_line,
        )
    if mnem == "sext16":
        rd, rs = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rs is not None
        return Atom(
            kind="alu1", mnemonic="sext", word=_enc_rr(0x0C8, rd, rs, 0),
            reads=_rset(rs), writes=_wset(rd), src_line=raw_line,
        )
    if mnem == "ext8":
        rd, rx, ry = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        assert rd is not None and rx is not None and ry is not None
        return Atom(
            kind="alu_any", mnemonic="ext8", word=_enc_rr(0x0C8, rd, rx, ry),
            reads=_rset(rx) | _rset(ry), writes=_wset(rd), src_line=raw_line,
        )

    # Unary NOT / NEG
    if mnem == "not":
        rd, rs = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rs is not None
        return Atom(
            kind="alu_any", mnemonic="not", word=_enc_rr(0x0E0, rd, rs, REG_ZERO),
            reads=_rset(rs), writes=_wset(rd), src_line=raw_line,
        )
    if mnem == "neg":
        rd, rs = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rs is not None
        return Atom(
            kind="alu_any", mnemonic="sub", word=_enc_rr(0x130, rd, REG_ZERO, rs),
            reads=_rset(rs), writes=_wset(rd), src_line=raw_line,
        )

    # MMX 32x32->64 multiply: imuls / imulus wD, wX, wY
    if mnem in ("imuls", "imulus"):
        wd, wx, wy = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        assert wd is not None and wx is not None and wy is not None
        op = 0x860 if mnem == "imuls" else 0x868
        return Atom(
            kind="alu1", mnemonic=mnem, word=_enc_rr(op, wd, wx, wy),
            reads=frozenset({f"w{wx}", f"w{wy}"}), writes=frozenset({f"w{wd}"}),
            is_imuls=True, src_line=raw_line,
        )

    # TRIADD1 d, x, y, disp5
    if mnem == "triadd1":
        rd, rx, ry = _parse_reg(ops[0]), _parse_reg(ops[1]), _parse_reg(ops[2])
        disp = int(ops[3], 0)
        assert rd is not None and rx is not None and ry is not None
        if not -16 <= disp <= 15:
            raise ValueError(f"triadd1 disp5 out of range: {disp}")
        d5 = disp & 0x1F
        op = 0x008 | (d5 >> 2)
        w = (op << 20) | ((rd & 63) << 14) | ((rx & 63) << 8) | ((ry & 63) << 2) | (d5 & 3)
        return Atom(
            kind="alu_any", mnemonic="triadd1", word=w,
            reads=_rset(rx) | _rset(ry), writes=_wset(rd), src_line=raw_line,
        )

    # Conditional selects (ALU1 only): asel* / sel*
    if mnem in SEL_NATIVE_RR or mnem in SEL_X86_RR:
        if len(ops) != 3:
            raise ValueError(f"{mnem} expects 3 ops: {raw_line}")
        rd, rx = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rx is not None
        is_native = mnem in SEL_NATIVE_RR
        flag_sym = "flags" if is_native else "eflags"
        ry = _parse_reg(ops[2])
        if ry is not None:
            op = SEL_NATIVE_RR[mnem] if is_native else SEL_X86_RR[mnem]
            return Atom(
                kind="alu1", mnemonic=mnem, word=_enc_rr(op, rd, rx, ry),
                reads=_rset(rx) | _rset(ry) | frozenset({flag_sym}),
                writes=_wset(rd), src_line=raw_line,
            )
        imm = int(ops[2], 0)
        if not _fits_s8(imm):
            raise ValueError(f"{mnem} imm8 out of range: {imm}")
        op = SEL_NATIVE_IMM[mnem] if is_native else SEL_X86_IMM[mnem]
        return Atom(
            kind="alu1", mnemonic=mnem, word=_enc_imm8(op, rd, rx, imm),
            reads=_rset(rx) | frozenset({flag_sym}),
            writes=_wset(rd), src_line=raw_line,
        )

    # 32-bit literal ALU0-only ops (addi, ori, andi, subi, xori, asubi, aandi, subi.g, andi.g, ori.g)
    if mnem in ALU_LIT32_OPS:
        if len(ops) != 3:
            raise ValueError(f"{mnem} expects 3 ops: {raw_line}")
        rd, rx = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rx is not None
        sym, val = _parse_sym_expr(ops[2])
        op, flags = ALU_LIT32_OPS[mnem]
        w_regs = _wset(rd) | (frozenset({"flags" if flags == "native" else "eflags"}) if flags else frozenset())
        return Atom(
            kind="alu0_lit", mnemonic=mnem, word=_enc_lit_op(op, rd, rx),
            literal=None if sym is not None else val,
            literal_sym=sym, literal_addend=val if sym is not None else 0,
            reads=_rset(rx), writes=w_regs, src_line=raw_line,
        )

    # ALU1-only ops (sh1add/sh2add/sh3add/shl/shr/sar/rol/ror/pvs)
    if mnem in ALU1_RR_OPS or mnem in ALU1_IMM_OPS:
        if len(ops) != 3:
            raise ValueError(f"{mnem} expects 3 ops: {raw_line}")
        rd, rx = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rx is not None
        ry = _parse_reg(ops[2])
        if ry is not None:
            if mnem not in ALU1_RR_OPS:
                raise ValueError(f"{mnem} does not support register 3rd operand: {raw_line}")
            return Atom(
                kind="alu1", mnemonic=mnem, word=_enc_rr(ALU1_RR_OPS[mnem], rd, rx, ry),
                reads=_rset(rx) | _rset(ry), writes=_wset(rd), src_line=raw_line,
            )
        imm = int(ops[2], 0)
        if mnem not in ALU1_IMM_OPS:
            raise ValueError(f"{mnem} does not support immediate 3rd operand: {raw_line}")
        return Atom(
            kind="alu1", mnemonic=mnem, word=_enc_imm8(ALU1_IMM_OPS[mnem], rd, rx, imm),
            reads=_rset(rx), writes=_wset(rd), src_line=raw_line,
        )

    # Dual-slot ALU ops (register or imm8, auto-promotes to lit32 if imm doesn't fit s8!)
    if mnem in ALU_RR_OPS:
        if len(ops) != 3:
            raise ValueError(f"{mnem} expects 3 ops: {raw_line}")
        rd, rx = _parse_reg(ops[0]), _parse_reg(ops[1])
        assert rd is not None and rx is not None
        ry = _parse_reg(ops[2])
        if ry is not None:
            op, flags = ALU_RR_OPS[mnem]
            reads = frozenset() if (mnem == "xor" and rx == ry) else (_rset(rx) | _rset(ry))
            w_regs = _wset(rd) | (frozenset({"flags" if flags == "native" else "eflags"}) if flags else frozenset())
            return Atom(
                kind="alu_any", mnemonic=mnem, word=_enc_rr(op, rd, rx, ry),
                reads=reads, writes=w_regs, src_line=raw_line,
            )
        sym, val = _parse_sym_expr(ops[2])
        if sym is None and mnem in ALU_IMM8_OPS and _fits_s8(val):
            op, flags = ALU_IMM8_OPS[mnem]
            w_regs = _wset(rd) | (frozenset({"flags" if flags == "native" else "eflags"}) if flags else frozenset())
            return Atom(
                kind="alu_any", mnemonic=mnem, word=_enc_imm8(op, rd, rx, val),
                reads=_rset(rx), writes=w_regs, src_line=raw_line,
            )
        # Promote to 32-bit literal on ALU0!
        lit_name = mnem[:-2] + "i.g" if mnem.endswith(".g") else mnem + "i"
        if lit_name not in ALU_LIT32_OPS:
            raise ValueError(f"Immediate {ops[2]} out of imm8 range and no lit32 form for {mnem}: {raw_line}")
        op, flags = ALU_LIT32_OPS[lit_name]
        w_regs = _wset(rd) | (frozenset({"flags" if flags == "native" else "eflags"}) if flags else frozenset())
        return Atom(
            kind="alu0_lit", mnemonic=lit_name, word=_enc_lit_op(op, rd, rx),
            literal=None if sym is not None else val,
            literal_sym=sym, literal_addend=val if sym is not None else 0,
            reads=_rset(rx), writes=w_regs, src_line=raw_line,
        )

    # LSU Loads: ldr / ld / ldr.8 / ldr.16 / ldr.32 / ldr.local / fild.local.64
    if mnem in ("ldr", "ld", "ldr.ram", "ldr.32", "ldr.ram.32",
                "ldr.16", "ldr.ram.16", "ld.16", "ldr.8", "ldr.ram.8", "ld.8",
                "ldr.local", "fild.local.64"):
        if len(ops) != 2:
            raise ValueError(f"{mnem} expects rD, [addr]: {raw_line}")
        rd = _parse_reg(ops[0])
        assert rd is not None
        space, r_or_bank, off = _parse_mem_bracket(ops[1])
        if mnem == "fild.local.64":
            if space != "local" or r_or_bank != 5:
                raise ValueError(f"fild.local.64 expects [local5+imm8]: {raw_line}")
            w = (0x08A << 20) | ((rd & 63) << 14) | (21 << 8) | (off & 0xFF)
            return Atom(
                kind="lsu", mnemonic=mnem, word=w,
                reads=frozenset({f"local5_{off}", f"local5_{off+1}"}),
                writes=frozenset({f"w{rd}"}),
                is_load=True, is_local_mem=True, src_line=raw_line,
            )
        if space == "local":
            bank_tag = 16 + (r_or_bank & 7)  # local5 -> 21
            w = (0x053 << 20) | ((rd & 63) << 14) | (bank_tag << 8) | (off & 0xFF)
            return Atom(
                kind="lsu", mnemonic="ldr.local", word=w,
                reads=frozenset({f"local{r_or_bank}_{off}"}), writes=_wset(rd),
                is_load=True, is_local_mem=True, src_line=raw_line,
            )
        # RAM load: real-silicon op=0x050, x=20 (CMIT=1) or x=4 (CMIT=0 / Boot ROM)
        width_code = 1 if ".8" in mnem else (2 if ".16" in mnem else 3)
        ry = r_or_bank
        assert ry is not None
        ram_x = 20 if commit else 4
        w = (0x050 << 20) | ((rd & 63) << 14) | (ram_x << 8) | ((ry & 63) << 2) | width_code
        reads = _rset(ry) | frozenset({"mem_ram"})
        if width_code < 3 and rd < 8:
            reads = reads | _rset(rd)
        return Atom(
            kind="lsu", mnemonic=mnem, word=w,
            reads=reads, writes=_wset(rd),
            is_load=True, is_ram_load=True,
            gpr_dst="d" if not (width_code < 3 and rd < 8) else None,
            gpr_srcs=("y",),
            src_line=raw_line,
        )

    # LSU Stores: st / st.ram / st.8 / st.16 / st.local / fist.local.64
    if mnem in ("st", "st.ram", "st.32", "st.ram.32",
                "st.16", "st.ram.16", "st.8", "st.ram.8",
                "st.local", "fist.local.64"):
        if len(ops) != 2:
            raise ValueError(f"{mnem} expects [addr], rX: {raw_line}")
        space, r_or_bank, off = _parse_mem_bracket(ops[0])
        rx = _parse_reg(ops[1])
        assert rx is not None
        if mnem == "fist.local.64":
            if space != "local" or r_or_bank != 5:
                raise ValueError(f"fist.local.64 expects [local5+imm8], wX: {raw_line}")
            w = (0x08F << 20) | (29 << 14) | ((rx & 63) << 8) | (off & 0xFF)
            return Atom(
                kind="lsu", mnemonic=mnem, word=w,
                reads=frozenset({f"w{rx}"}),
                writes=frozenset({f"local5_{off}", f"local5_{off+1}"}),
                is_store=True, is_local_mem=True, src_line=raw_line,
            )
        if space == "local":
            bank_tag = 24 + (r_or_bank & 7)  # local5 -> 29
            w = (0x047 << 20) | (bank_tag << 14) | ((rx & 63) << 8) | (off & 0xFF)
            return Atom(
                kind="lsu", mnemonic="st.local", word=w,
                reads=_rset(rx), writes=frozenset({f"local{r_or_bank}_{off}"}),
                is_store=True, is_local_mem=True, src_line=raw_line,
            )
        # RAM store: CMS 4.3.0#7 op=0x044, d=28 (CMIT=1) or d=12 (CMIT=0 / Boot ROM)
        width_code = 1 if ".8" in mnem else (2 if ".16" in mnem else 3)
        ry = r_or_bank
        assert ry is not None
        ram_d = 28 if commit else 12
        w = (0x044 << 20) | (ram_d << 14) | ((rx & 63) << 8) | ((ry & 63) << 2) | width_code
        return Atom(
            kind="lsu", mnemonic=mnem, word=w,
            reads=_rset(ry) | _rset(rx), writes=frozenset({"mem_ram"}),
            is_store=True, is_ram_store=True,
            gpr_srcs=("x", "y"),
            src_line=raw_line,
        )

    # BRU: br, call, calll, ret, ret_<cc>, ret_x86_<cc>, abrcc_<cc>, brcc_<cc>, br_iram
    if mnem in ("br", "jmp", "b"):
        if len(ops) != 1:
            raise ValueError(f"{mnem} expects target: {raw_line}")
        t = ops[0].strip()
        if t.lower().startswith("iram+"):
            off = int(t[5:], 0)
            w = 0x80800000 | ((off >> 3) & 0x7FFFFF)
            return Atom(
                kind="bru", mnemonic="br_iram", word=w, is_iram_branch=True,
                reads=frozenset({"link"}), is_branch=True, is_ret=True, src_line=raw_line,
            )
        iv = _parse_int(t)
        if iv is not None:
            w = 0x80000000 | ((iv >> 3) & 0x7FFFFF)
            return Atom(kind="bru", mnemonic="br", word=w, is_branch=True, src_line=raw_line)
        return Atom(
            kind="bru", mnemonic="br", branch_sym=t, branch_prefix=0x80000000,
            is_branch=True, src_line=raw_line,
        )

    if mnem == "call":
        if len(ops) != 1:
            raise ValueError(f"call expects target: {raw_line}")
        t = ops[0].strip()
        iv = _parse_int(t)
        if iv is not None:
            w = 0x82000000 | ((iv >> 3) & 0x7FFFFF)
            return Atom(
                kind="bru", mnemonic="call", word=w,
                writes=frozenset({"link"}), is_call=True, is_branch=True, src_line=raw_line,
            )
        return Atom(
            kind="bru", mnemonic="call", branch_sym=t, branch_prefix=0x82000000,
            writes=frozenset({"link"}), is_call=True, is_branch=True, src_line=raw_line,
        )

    if mnem == "calll":
        return Atom(
            kind="bru", mnemonic="calll", word=0x02000000,
            reads=frozenset({"link"}), writes=frozenset({"link"}),
            is_call=True, is_branch=True, src_line=raw_line,
        )

    if mnem == "ret":
        return Atom(
            kind="bru", mnemonic="ret", word=0x00000000,
            reads=frozenset({"link"}), is_ret=True, is_branch=True, src_line=raw_line,
        )

    if mnem.startswith("ret_x86_"):
        cc_name = mnem[8:]
        cc = CC_MAP[cc_name]
        w = (3 << 29) | (cc << 25)
        return Atom(
            kind="bru", mnemonic=mnem, word=w,
            reads=frozenset({"link", "eflags"}), is_ret=True, is_cond_ret=True,
            is_branch=True, src_line=raw_line,
        )

    if mnem.startswith("ret_"):
        cc_name = mnem[4:]
        cc = CC_MAP[cc_name]
        w = (1 << 29) | (cc << 25)
        return Atom(
            kind="bru", mnemonic=mnem, word=w,
            reads=frozenset({"link", "flags"}), is_ret=True, is_cond_ret=True,
            is_branch=True, src_line=raw_line,
        )

    if mnem.startswith("abrcc_") or mnem.startswith("b_"):
        cc_name = mnem.split("_", 1)[1]
        cc = CC_MAP[cc_name]
        t = ops[0].strip()
        pfx = (5 << 29) | (cc << 25)
        if t.lower().startswith("iram+"):
            off = int(t[5:], 0)
            w = pfx | 0x800000 | ((off >> 3) & 0x7FFFFF)
            return Atom(
                kind="bru", mnemonic=mnem, word=w, is_iram_branch=True,
                reads=frozenset({"flags", "link"}), is_branch=True, src_line=raw_line,
            )
        iv = _parse_int(t)
        if iv is not None:
            return Atom(
                kind="bru", mnemonic=mnem, word=pfx | ((iv >> 3) & 0x7FFFFF),
                reads=frozenset({"flags"}), is_branch=True, src_line=raw_line,
            )
        return Atom(
            kind="bru", mnemonic=mnem, branch_sym=t, branch_prefix=pfx,
            reads=frozenset({"flags"}), is_branch=True, src_line=raw_line,
        )

    if mnem.startswith("brcc_"):
        cc_name = mnem[5:]
        cc = CC_MAP[cc_name]
        t = ops[0].strip()
        pfx = (7 << 29) | (cc << 25)
        iv = _parse_int(t)
        if iv is not None:
            return Atom(
                kind="bru", mnemonic=mnem, word=pfx | ((iv >> 3) & 0x7FFFFF),
                reads=frozenset({"eflags"}), is_branch=True, src_line=raw_line,
            )
        return Atom(
            kind="bru", mnemonic=mnem, branch_sym=t, branch_prefix=pfx,
            reads=frozenset({"eflags"}), is_branch=True, src_line=raw_line,
        )

    # Raw exact-word atom escapes (supports all 249 official TM5800 mnemonics: FPU/MMX/SYS/CAT*/SHLD/etc.)
    if mnem in ("raw_alu0", "raw_alu1", "raw_lsu", "raw_bru"):
        if len(ops) != 1:
            raise ValueError(f"{mnem} expects 1 word operand: {raw_line}")
        w = int(ops[0], 0) & 0xFFFFFFFF
        if mnem == "raw_alu0":
            return Atom(kind="alu_any", mnemonic=mnem, word=w, src_line=raw_line)
        if mnem == "raw_alu1":
            return Atom(kind="alu1", mnemonic=mnem, word=w, src_line=raw_line)
        if mnem == "raw_lsu":
            return Atom(kind="lsu", mnemonic=mnem, word=w, src_line=raw_line)
        return Atom(kind="bru", mnemonic=mnem, word=w, is_branch=True, src_line=raw_line)

    if mnem == "raw_atom":
        if len(ops) != 2:
            raise ValueError(f"raw_atom expects <slot>, <word>: {raw_line}")
        slot_s = ops[0].strip().lower()
        w = int(ops[1], 0) & 0xFFFFFFFF
        if slot_s == "alu0":
            return Atom(kind="alu_any", mnemonic="raw_alu0", word=w, src_line=raw_line)
        if slot_s == "alu1":
            return Atom(kind="alu1", mnemonic="raw_alu1", word=w, src_line=raw_line)
        if slot_s == "lsu":
            return Atom(kind="lsu", mnemonic="raw_lsu", word=w, src_line=raw_line)
        if slot_s == "bru":
            return Atom(kind="bru", mnemonic="raw_bru", word=w, is_branch=True, src_line=raw_line)
        raise ValueError(f"Unknown raw_atom slot {slot_s!r}: {raw_line}")

    raise ValueError(f"Unknown P95 mnemonic {mnem!r} in line: {raw_line}")


def _can_pack_into_bundle(bnd: BundleIR, atom: Atom) -> str | None:
    """Return slot ('alu0', 'alu1', 'lsu', 'bru') if atom fits in bnd, else None."""
    if atom.kind == "nop":
        return None
    if atom.kind == "lsu":
        return "lsu" if bnd.lsu is None else None
    if atom.kind == "bru":
        if bnd.bru is not None:
            return None
        # Branch and 32-bit literal share word 0 in form 0
        if bnd.alu0 is not None and bnd.alu0.kind == "alu0_lit":
            return None
        return "bru"
    if atom.kind == "alu0_lit":
        if bnd.alu0 is not None or bnd.bru is not None:
            return None
        return "alu0"
    if atom.kind == "alu1":
        return "alu1" if bnd.alu1 is None else None
    if atom.kind == "alu_any":
        # Match CMS 4.3.0#7: prefer alu1 when empty (packs with lsu in form 1 & with alu0 in form 2),
        # unless bru is present and lsu is absent (form 3 prefers alu0).
        if bnd.bru is not None and bnd.lsu is None:
            if bnd.alu0 is None:
                return "alu0"
            if bnd.alu1 is None:
                return "alu1"
            return None
        if bnd.alu1 is None:
            return "alu1"
        if bnd.alu0 is None:
            return "alu0"
        return None
    return None


def _place_atom(bnd: BundleIR, slot: str, atom: Atom) -> None:
    if slot == "alu0":
        bnd.alu0 = atom
    elif slot == "alu1":
        bnd.alu1 = atom
    elif slot == "lsu":
        bnd.lsu = atom
    elif slot == "bru":
        bnd.bru = atom
    else:
        raise ValueError(f"Invalid slot {slot}")


def _raw_latency(prod: Atom, cons: Atom, *, load_delay: int, st_cms_delay: int, commit: bool) -> int:
    """Exact TM5800 hardware latency (in cycles) from producer atom to dependent consumer atom."""
    # ALU -> LSU (address or store data): lsu_delay = 2
    if prod.kind in ("alu_any", "alu0_lit", "alu1") and cons.kind == "lsu":
        if prod.is_imuls:
            return 5  # IMULS -> FIST = 5 cycles (77/77 in CMS 4.3.0#7)
        return 2
    # IMULS -> any wide consumer = 5 cycles
    if prod.is_imuls:
        return 5
    # LDR -> use
    if prod.is_load:
        if prod.is_local_mem:
            return 1  # FILD.local -> IMULS or LDR.local -> ALU
        return load_delay
    # ST.ram -> LDR.ram
    if prod.is_ram_store and cons.is_ram_load:
        return st_cms_delay
    # ST.local -> FILD.local / FIST.local -> LDR.local: 1 cycle (proven by 0x0e7bf8..0x0e7c50!)
    if prod.is_local_mem and cons.is_local_mem:
        return 1
    # WRCSR %link -> RET / BR_IRAM
    if prod.is_mtlr and cons.is_ret:
        return 5
    # CALL -> MFLR
    if prod.is_call and cons.is_mflr:
        return 1
    return 1


_CMS_TEMP_POOL_FULL: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 24, 34, 35, 36, 37, 38, 39, 60, 59, 58,
)
_CMS_TEMP_POOL_GUEST: tuple[int, ...] = (34, 35, 36, 37, 38, 39, 60, 59, 58)
_FIELD_SHIFT: dict[str, int] = {"d": 14, "x": 8, "y": 2}


def _infer_atom_gpr_fields(a: Atom) -> tuple[str | None, tuple[str, ...]] | None:
    """Return (dst_field, src_fields) for a renameable GPR atom, or None if unsafe."""
    if (
        a.kind in ("bru", "nop")
        or a.is_imuls
        or a.is_fence
        or a.is_barrier
        or a.is_raw_escape
        or a.mnemonic.startswith("raw_")
        or a.mnemonic in ("fild.local.64", "fist.local.64", "nopm", "flushc")
    ):
        return None
    w = a.word
    d_reg = (w >> 14) & 63
    x_reg = (w >> 8) & 63
    y_reg = (w >> 2) & 63

    if a.is_ram_load:
        if (w & 3) != 3:
            # Partial-width load (ldr.8/ldr.16) read-modifies d; keep pinned
            return None
        dst = "d"
        srcs: tuple[str, ...] = ("y",)
    elif a.is_ram_store:
        dst = None
        srcs = ("x", "y")
    elif a.mnemonic == "ldr.local" or a.is_mflr or a.mnemonic == "rdcsr":
        dst = "d"
        srcs = ()
    elif a.mnemonic == "st.local" or a.is_mtlr or a.mnemonic == "wrcsr":
        dst = None
        srcs = ("x",)
    elif a.kind == "alu0_lit":
        dst = "d"
        srcs = ("x",)
    elif a.kind in ("alu_any", "alu1"):
        op = (w >> 20) & 0xFFF
        dst = "d"
        if a.mnemonic in ("not", "zext8", "sext8", "sext16") or (op & 3) == 3:
            srcs = ("x",)
        elif a.mnemonic == "triadd1" or a.mnemonic == "ext8" or (op & 3) == 0:
            srcs = ("x", "y")
        else:
            return None
    else:
        return None

    # Strict cross-check against Atom.reads / Atom.writes so no GPR can ever be dropped
    # and no non-GPR selector can ever be touched by _rebuild_atom_rw.
    expected_w: set[str] = set()
    if dst is not None:
        r_dst = (w >> _FIELD_SHIFT[dst]) & 63
        if r_dst not in (REG_SINK, REG_ZERO):
            expected_w.add(f"r{r_dst}")
    actual_w = {x for x in a.writes if x.startswith("r") and x[1:].isdigit()}
    if expected_w != actual_w:
        return None

    expected_r: set[str] = set()
    for sf in srcs:
        r = (w >> _FIELD_SHIFT[sf]) & 63
        if r != REG_ZERO:
            expected_r.add(f"r{r}")
    actual_r = {x for x in a.reads if x.startswith("r") and x[1:].isdigit()}
    if expected_r != actual_r:
        # Special case: xor rD, rX, rX has empty reads
        if not (a.mnemonic == "xor" and x_reg == y_reg and not actual_r):
            return None
    return (dst, srcs)


def _patch_atom_field(a: Atom, field_name: str, old_reg: int, new_reg: int) -> None:
    sh = _FIELD_SHIFT[field_name]
    a.word = (a.word & ~(63 << sh)) | ((new_reg & 63) << sh)


def _rebuild_atom_rw(a: Atom, dst: str | None, srcs: tuple[str, ...]) -> None:
    non_gpr_r = frozenset(x for x in a.reads if not (x.startswith("r") and x[1:].isdigit()))
    non_gpr_w = frozenset(x for x in a.writes if not (x.startswith("r") and x[1:].isdigit()))
    rset = set(non_gpr_r)
    for sf in srcs:
        r = (a.word >> _FIELD_SHIFT[sf]) & 63
        if r != REG_ZERO:
            rset.add(f"r{r}")
    wset = set(non_gpr_w)
    if dst is not None:
        r = (a.word >> _FIELD_SHIFT[dst]) & 63
        if r not in (REG_SINK, REG_ZERO):
            wset.add(f"r{r}")
    a.reads = frozenset(rset)
    a.writes = frozenset(wset)


def _is_reg_move(a: Atom) -> tuple[int, int] | None:
    """If atom `a` is a pure GPR copy `or rD, rS, r63` (no flags), return (rD, rS)."""
    if a.kind != "alu_any" or a.mnemonic != "or":
        return None
    op = (a.word >> 20) & 0x1FF
    if op != 0x138:
        return None
    d = (a.word >> 14) & 63
    x = (a.word >> 8) & 63
    y = (a.word >> 2) & 63
    if y == REG_ZERO and x != REG_ZERO and d not in (REG_SINK, REG_ZERO):
        return (d, x)
    if x == REG_ZERO and y != REG_ZERO and d not in (REG_SINK, REG_ZERO):
        return (d, y)
    return None


def _cms_copy_prop_block(atoms: list[Atom], live_out: set[int]) -> list[Atom]:
    """Sound intra-block copy propagation, backward copy coalescing, and dead-copy removal.

    Strictly respects whole-function `live_out` so no register live across block boundaries
    is ever lost or clobbered.
    """
    if len(atoms) < 2:
        return atoms
    out = list(atoms)
    for _it in range(4):
        changed = False
        n = len(out)
        fields = [_infer_atom_gpr_fields(a) for a in out]

        # Pass A: Remove self-copies `or rX, rX, r63`
        keep: list[Atom] = []
        for a in out:
            mv = _is_reg_move(a)
            if mv is not None and mv[0] == mv[1]:
                changed = True
                continue
            keep.append(a)
        if changed:
            out = keep
            continue

        # Pass B: Forward copy propagation from `or rD, rS, r63` (including `rS = r63` zero-prop!)
        for i in range(n):
            mv = _is_reg_move(out[i])
            if mv is None:
                a0 = out[i]
                if (
                    a0.kind == "alu_any"
                    and a0.mnemonic == "or"
                    and ((a0.word >> 20) & 0x1FF) == 0x138
                    and ((a0.word >> 8) & 63) == REG_ZERO
                    and ((a0.word >> 2) & 63) == REG_ZERO
                ):
                    d0 = (a0.word >> 14) & 63
                    if d0 not in (REG_SINK, REG_ZERO):
                        mv = (d0, REG_ZERO)
            if mv is None:
                continue
            rd, rs = mv
            # Track uses of `rd` from i+1 until either `rd` or `rs` is overwritten
            rs_killed = False
            rd_killed = False
            all_uses_safe = True
            use_sites: list[tuple[int, str]] = []
            for j in range(i + 1, n):
                aj = out[j]
                fj = fields[j]
                if aj.is_call or aj.is_barrier:
                    all_uses_safe = False
                    break
                # Check reads of rd
                if f"r{rd}" in aj.reads:
                    if rs_killed or fj is None:
                        all_uses_safe = False
                        break
                    for sf in fj[1]:
                        if ((aj.word >> _FIELD_SHIFT[sf]) & 63) == rd:
                            # Never propagate r63 into a memory address operand (`y` of LDR/ST)
                            if rs == REG_ZERO and (aj.is_ram_load or aj.is_ram_store) and sf == "y":
                                all_uses_safe = False
                                break
                            use_sites.append((j, sf))
                    if not all_uses_safe:
                        break
                # Check writes to rd or rs
                if f"r{rd}" in aj.writes:
                    rd_killed = True
                    break
                if rs != REG_ZERO and f"r{rs}" in aj.writes:
                    rs_killed = True
            # We can substitute every safe use of rd -> rs even if rd stays live,
            # and we can delete the copy `out[i]` iff rd is dead on exit (rd_killed or rd not in live_out)!
            if all_uses_safe and use_sites:
                for u_idx, sf in use_sites:
                    _patch_atom_field(out[u_idx], sf, rd, rs)
                    fu = fields[u_idx]
                    assert fu is not None
                    _rebuild_atom_rw(out[u_idx], fu[0], fu[1])
                if rd_killed or (rd not in live_out):
                    del out[i]
                changed = True
                break
            if all_uses_safe and not use_sites and (rd_killed or (rd not in live_out)):
                del out[i]
                changed = True
                break
        if changed:
            continue

        # Pass C: Backward copy coalescing: `op rT, ...; ...; or rDest, rT, r63`
        # If `rT` is written at `i`, only read by `out[j]` (`or rDest, rT, r63`), dead after `j`,
        # and `rDest` is neither read nor written in `i+1..j-1` (and safe for `out[i]` to write `rDest`):
        for j in range(1, n):
            mv = _is_reg_move(out[j])
            if mv is None:
                continue
            rdest, rt = mv
            if rdest == rt:
                continue
            # Find the defining atom `i` of `rt` before `j`
            def_i = -1
            for k in range(j - 1, -1, -1):
                if f"r{rt}" in out[k].writes:
                    def_i = k
                    break
                if f"r{rt}" in out[k].reads or out[k].is_call or out[k].is_barrier:
                    break
            if def_i < 0:
                continue
            fi = fields[def_i]
            if fi is None or fi[0] != "d":
                continue
            # Ensure subword load doesn't coalesce onto r0..r7 (which merges low bits!)
            if out[def_i].is_ram_load and (out[def_i].word & 3) < 3 and rdest < 8:
                continue
            # Check `rdest` is not read or written in (def_i+1 .. j-1), and `rt` is not read after `j`
            ok = True
            for k in range(def_i + 1, j):
                if (
                    f"r{rdest}" in out[k].reads
                    or f"r{rdest}" in out[k].writes
                    or f"r{rt}" in out[k].reads
                    or out[k].is_call
                    or out[k].is_barrier
                ):
                    ok = False
                    break
            if not ok:
                continue
            # Ensure `rt` is dead after `j`
            rt_dead_after = rt not in live_out
            for k in range(j + 1, n):
                if f"r{rt}" in out[k].reads or out[k].is_call or out[k].is_barrier:
                    rt_dead_after = False
                    break
                if f"r{rt}" in out[k].writes:
                    rt_dead_after = True
                    break
            if not rt_dead_after:
                continue
            # Coalesce!
            _patch_atom_field(out[def_i], "d", rt, rdest)
            _rebuild_atom_rw(out[def_i], fi[0], fi[1])
            del out[j]
            changed = True
            break
        if not changed:
            break
    return out


def _cms_fold_bit_test_asele(atoms: list[Atom], live_out: set[int]) -> list[Atom]:
    """Fold `and/andi rT, rX, mask; asub r62, rT, r63; asele rD, rT, y` -> `aand/aandi r62, rX, mask; asele rD, r63, y`.

    Soundness: `asele` selects its `x` operand ONLY when `ZF == 1`, which guarantees `rT == 0 == r63`!
    Eliminates 1 instruction and 1 cycle whenever `rT` is dead after `asele`.
    """
    n = len(atoms)
    if n < 3:
        return atoms
    out = list(atoms)
    for i in range(n - 2):
        a0, a1, a2 = out[i], out[i + 1], out[i + 2]
        op0 = (a0.word >> 20) & 0x1FF
        if op0 not in (0x120, 0x123, 0x1A3):
            continue
        op1 = (a1.word >> 20) & 0x1FF
        if op1 != 0x170 or ((a1.word >> 14) & 63) != REG_SINK or ((a1.word >> 2) & 63) != REG_ZERO:
            continue
        rt = (a0.word >> 14) & 63
        if rt in (REG_SINK, REG_ZERO) or ((a1.word >> 8) & 63) != rt:
            continue
        op2 = (a2.word >> 20) & 0x1FF
        if op2 not in (0x1A8, 0x1AB) or ((a2.word >> 8) & 63) != rt:
            continue
        # Ensure `rt` is not also used as `y` of asele (if RR) and is dead after a2
        if op2 == 0x1A8 and ((a2.word >> 2) & 63) == rt:
            continue
        rd2 = (a2.word >> 14) & 63
        dead = (rd2 == rt) or (rt not in live_out)
        for k in range(i + 3, n):
            if f"r{rt}" in out[k].reads or out[k].is_call or out[k].is_barrier:
                dead = False
                break
            if f"r{rt}" in out[k].writes:
                dead = True
                break
        if not dead:
            continue
        # Transform a0 into aand/aandi r62, rX, mask, patch a2 x->r63, delete a1!
        new_op = {0x120: 0x160, 0x123: 0x163, 0x1A3: 0x1E3}[op0]
        a0.word = (a0.word & ~((0x1FF << 20) | (63 << 14))) | (new_op << 20) | (REG_SINK << 14)
        a0.mnemonic = "aandi" if op0 == 0x1A3 else "aand"
        a0.writes = frozenset({"flags"})
        _patch_atom_field(a2, "x", rt, REG_ZERO)
        f2 = _infer_atom_gpr_fields(a2)
        if f2 is not None:
            _rebuild_atom_rw(a2, f2[0], f2[1])
        del out[i + 1]
        break
    return out


def _cms_narrow_byte_stores(atoms: list[Atom], live_out: set[int]) -> None:
    """Narrow `or rT, r63, imm8` (0x13B) to `or.8` (0x139) when `rT` ONLY feeds `st.8` and dies."""
    n = len(atoms)
    for i, a in enumerate(atoms):
        if a.kind != "alu_any" or a.mnemonic != "or":
            continue
        if ((a.word >> 20) & 0x1FF) != 0x13B:
            continue
        x = (a.word >> 8) & 63
        if x != REG_ZERO:
            continue
        rd = (a.word >> 14) & 63
        if rd in (REG_SINK, REG_ZERO):
            continue
        uses: list[int] = []
        dead = rd not in live_out
        for j in range(i + 1, n):
            aj = atoms[j]
            if f"r{rd}" in aj.reads:
                uses.append(j)
            if f"r{rd}" in aj.writes:
                dead = True
                break
            if aj.is_call or aj.is_barrier:
                dead = False
                break
        if not dead or not uses:
            continue
        # Only narrow if EVERY use is `st.8` reading `rd` as data (`x`), NOT address (`y`)!
        if all(
            atoms[u].is_ram_store
            and (atoms[u].word & 3) == 1
            and ((atoms[u].word >> 8) & 63) == rd
            and ((atoms[u].word >> 2) & 63) != rd
            for u in uses
        ):
            a.word = (a.word & ~(0x1FF << 20)) | (0x139 << 20)
            a.mnemonic = "or.8"


def _cms_analyze_block_temps(
    atoms: list[Atom],
    *,
    is_func_entry: bool = False,
    preserve_guest: bool = False,
    live_in: set[int] | None = None,
    live_out: set[int] | None = None,
) -> tuple[list[list], list[int], list[tuple[str | None, tuple[str, ...]] | None]] | None:
    """Identify safe, dead-at-exit intra-block live ranges using exact whole-function liveness.

    When `live_in`/`live_out` are provided (computed by whole-function CFG dataflow analysis),
    safely renames intra-block local temps in ANY basic block without touching live-in,
    live-out, or live-through registers. Falls back to single-block leaf functions when
    called standalone without whole-function liveness.
    """
    n = len(atoms)
    if n < 2:
        return None
    pool = _CMS_TEMP_POOL_GUEST if preserve_guest else _CMS_TEMP_POOL_FULL
    pool_set = set(pool)

    ends_in_uncond_ret = bool(atoms[-1].is_ret and not atoms[-1].is_cond_ret)
    has_cfg_liveness = (live_in is not None) and (live_out is not None)
    if not has_cfg_liveness:
        if not (is_func_entry and ends_in_uncond_ret):
            return None

    fields: list[tuple[str | None, tuple[str, ...]] | None] = []
    for a in atoms:
        if a.is_call or a.is_barrier:
            return None
        fields.append(_infer_atom_gpr_fields(a))

    active_def: dict[int, int] = {}
    ranges: list[list] = []  # [def_idx, orig_reg, [(idx, field), ...], dead_before_exit, safe]
    pinned_regs: set[int] = set()
    if has_cfg_liveness:
        assert live_in is not None and live_out is not None
        pinned_regs.update(live_in)
        pinned_regs.update(live_out)

    for i, a in enumerate(atoms):
        fi = fields[i]
        if fi is None:
            for r_s in a.reads:
                if r_s.startswith("r") and r_s[1:].isdigit():
                    r = int(r_s[1:])
                    if r in active_def:
                        ranges[active_def[r]][4] = False
                    pinned_regs.add(r)
        else:
            _, srcs = fi
            for sf in srcs:
                r = (a.word >> _FIELD_SHIFT[sf]) & 63
                if r == REG_ZERO:
                    continue
                if r in active_def:
                    ranges[active_def[r]][2].append((i, sf))
                else:
                    pinned_regs.add(r)

        if fi is None:
            for w_s in a.writes:
                if w_s.startswith("r") and w_s[1:].isdigit():
                    r = int(w_s[1:])
                    if r in active_def:
                        ranges[active_def[r]][3] = True
                        del active_def[r]
                    pinned_regs.add(r)
        else:
            dst, _ = fi
            if dst is not None:
                r = (a.word >> _FIELD_SHIFT[dst]) & 63
                if r not in (REG_SINK, REG_ZERO):
                    if r in active_def:
                        ranges[active_def[r]][3] = True
                        del active_def[r]
                    if r in pool_set or r in _CALL_ARG_GPRS:
                        ridx = len(ranges)
                        ranges.append([i, r, [], False, True])
                        active_def[r] = ridx
                    else:
                        pinned_regs.add(r)

    for r, ridx in active_def.items():
        if has_cfg_liveness:
            assert live_out is not None
            if r not in live_out and r in pool_set:
                ranges[ridx][3] = True
            else:
                ranges[ridx][3] = False
                pinned_regs.add(r)
        else:
            if ends_in_uncond_ret and r in pool_set:
                ranges[ridx][3] = True
            else:
                ranges[ridx][3] = False
                pinned_regs.add(r)

    renameable = [rg for rg in ranges if rg[3] and rg[4] and rg[2]]
    if len(renameable) < 2 and not (len(renameable) == 1 and renameable[0][1] not in pool_set):
        return None
    free_regs = [r for r in pool if r not in pinned_regs]
    if len(renameable) > len(free_regs):
        return None
    return renameable, free_regs, fields


def _cms_apply_temp_assignment(
    atoms: list[Atom],
    ranges: list[list],
    new_regs: list[int],
    fields: list[tuple[str | None, tuple[str, ...]] | None],
) -> None:
    touched: set[int] = set()
    for rg, new_reg in zip(ranges, new_regs):
        def_idx, orig_reg, uses, _, _ = rg
        _patch_atom_field(atoms[def_idx], "d", orig_reg, new_reg)
        rg[1] = new_reg
        touched.add(def_idx)
        for u_idx, sf in uses:
            _patch_atom_field(atoms[u_idx], sf, orig_reg, new_reg)
            touched.add(u_idx)
    for idx in touched:
        fi = fields[idx]
        assert fi is not None
        _rebuild_atom_rw(atoms[idx], fi[0], fi[1])


def _cms_assign_temps_post_schedule(
    atoms: list[Atom],
    scheduled_cycle: list[int],
    renameable: list[list],
    free_regs: list[int],
    fields: list[tuple[str | None, tuple[str, ...]] | None],
) -> None:
    """Bottom-up (last-use first) local temp assignment matching Transmeta P95 `sch_*`.

    Walks scheduled cycles in reverse (last cycle -> cycle 0) and operand order
    `(x, y)` on LSU/ALU consumers so the last-used value gets `r0`, next `r1`, etc.
    """
    # Compute last-use sort key for each live range: (last_use_cycle, atom_slot_prio, operand_order)
    # Higher key = visited EARLIER in bottom-up walk -> gets lower register number (r0, r1, ...)
    slot_prio = {"lsu": 2, "alu1": 1, "alu_any": 1, "alu0_lit": 0}
    field_prio = {"x": 1, "y": 0}  # x (store value / lhs) visited before y (store addr / rhs)

    def last_use_key(rg: list) -> tuple[int, int, int, int]:
        best = (-1, -1, -1, -1)
        for u_idx, sf in rg[2]:
            k = (
                scheduled_cycle[u_idx],
                slot_prio.get(atoms[u_idx].kind, 0),
                field_prio.get(sf, 0),
                u_idx,
            )
            if k > best:
                best = k
        return best

    ordered = sorted(renameable, key=last_use_key, reverse=True)
    _cms_apply_temp_assignment(atoms, ordered, free_regs[: len(ordered)], fields)


def schedule_basic_block(
    atoms: list[Atom],
    *,
    commit: bool = True,
    is_func_entry: bool = False,
    load_delay: int = 1,
    st_cms_delay: int = 1,
    use_iram_trampoline: bool = True,
    schedule_reorder: bool = True,
    alap_lsu: bool = True,
    cms_regalloc: bool = True,
    preserve_guest: bool = False,
    live_in: set[int] | None = None,
    live_out: set[int] | None = None,
) -> list[BundleIR]:
    """List-schedule and bundle a single basic block of sequential P95 atoms.

    Enforces ALL TM5800 hardware constraints:
      - ALU->LSU = 2 cycles
      - IMULS->FIST = 5 cycles
      - MTLR->RET = 5 cycles (relaxes to IRAM+0x410..0x430 / 0x3e0..0x400 or 3 NOPs + FENCE)
      - CALL->MFLR >= 1 (if is_func_entry, MFLR cannot be at cycle 0)
      - Non-CMIT ST.ram->RET = 2 cycles
      - Respects RAW, WAW, WAR, and memory/flag/control dependencies.
    """
    n = len(atoms)
    if n == 0:
        return []

    # Phase 1: Split intra-block dead-temp redefinitions before scheduling to break false WAR/WAW deps
    temp_info = None
    if cms_regalloc and schedule_reorder:
        temp_info = _cms_analyze_block_temps(
            atoms,
            is_func_entry=is_func_entry,
            preserve_guest=preserve_guest,
            live_in=live_in,
            live_out=live_out,
        )
        if temp_info is not None:
            renameable, free_regs, fields = temp_info
            _cms_apply_temp_assignment(atoms, renameable, free_regs[: len(renameable)], fields)

    # Build DAG of (u -> v, latency) dependencies
    # Note: within the same bundle (cycle t), TM5800 samples ALL inputs before ANY writes take effect!
    # Therefore:
    #   - WAR (u reads r, v writes r) can execute in the SAME cycle (latency = 0)!
    #   - RAW (u writes r, v reads r) requires latency >= _raw_latency(u, v) (>= 1)!
    #   - WAW (u writes r, v writes r) requires latency >= 1 (no dual writes to same reg in one bundle)!
    #   - Same-cycle branch + ALU/LSU: a branch does NOT suppress same-bundle ALU/LSU;
    #     so preceding non-branch ops that feed nothing after the branch can pack INTO the branch bundle!
    #   - A conditional branch/ret must NOT reorder past another branch or a flag writer.
    edges: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    preds: list[list[tuple[int, int]]] = [[] for _ in range(n)]

    def add_edge(u: int, v: int, lat: int) -> None:
        edges[u].append((v, lat))
        preds[v].append((u, lat))

    # Lightweight sound constant-offset memory disambiguator for same-base RAM ops:
    # maps each atom index -> (base_id, byte_offset) if it is a RAM load/store whose
    # address is provably `base_id + const_offset` within this basic block.
    mem_loc: list[tuple[str, int] | None] = [None] * n
    reg_sym: dict[str, tuple[str, int]] = {f"r{r}": (f"in_r{r}", 0) for r in range(62)}
    reg_sym["r63"] = ("zero", 0)
    for idx, a in enumerate(atoms):
        if a.is_ram_load or a.is_ram_store:
            addr_r = f"r{(a.word >> 2) & 0x3F}"
            if addr_r in reg_sym:
                mem_loc[idx] = reg_sym[addr_r]
        # Update symbolic base+offset for GPR defs (TM5800 atom layout: op[28:20] d[19:14] x[13:8] y[7:2] sz[1:0])
        if a.kind in ("alu_any", "alu0_only", "alu1_only", "alu0_lit") and a.mnemonic in ("addi", "add", "or"):
            op_code = (a.word >> 20) & 0x1FF
            rd = (a.word >> 14) & 0x3F
            rs1 = (a.word >> 8) & 0x3F
            if rd < 62:
                rd_name = f"r{rd}"
                if a.kind == "alu0_lit" and op_code == 0x183 and rs1 == 63 and a.literal_sym:
                    reg_sym[rd_name] = (f"sym:{a.literal_sym}", a.literal_addend)
                elif a.kind != "alu0_lit" and op_code == 0x103:
                    imm8 = a.word & 0xFF
                    simm = imm8 - 256 if imm8 >= 128 else imm8
                    base_info = reg_sym.get(f"r{rs1}")
                    if base_info is not None:
                        reg_sym[rd_name] = (base_info[0], base_info[1] + simm)
                    else:
                        reg_sym[rd_name] = (f"def_{idx}_{rd}", 0)
                elif a.kind != "alu0_lit" and op_code == 0x138 and ((a.word >> 2) & 0x3F) == 63:
                    base_info = reg_sym.get(f"r{rs1}")
                    if base_info is not None:
                        reg_sym[rd_name] = base_info
                    else:
                        reg_sym[rd_name] = (f"def_{idx}_{rd}", 0)
                else:
                    reg_sym[rd_name] = (f"def_{idx}_{rd}", 0)
        else:
            for w in a.writes:
                if w.startswith("r") and w[1:].isdigit():
                    reg_sym[w] = (f"def_{idx}_{w}", 0)

    def _mem_disjoint(i: int, j: int) -> bool:
        li, lj = mem_loc[i], mem_loc[j]
        return li is not None and lj is not None and li[0] == lj[0] and abs(li[1] - lj[1]) >= 4

    # Precompute pure register/barrier ASAP lower bounds (ignoring store-store order)
    # so disjoint stores only overtake an earlier store when strictly ready earlier
    # (filling an idle LSU slot without perturbing already-ordered store chains).
    reg_asap = [0] * n
    for i in range(n):
        ai = atoms[i]
        for j in range(i + 1, n):
            aj = atoms[j]
            rlat = -1
            if ai.is_barrier or aj.is_barrier or ai.is_call or ai.is_branch:
                rlat = max(rlat, 1)
            rraw = (ai.writes & aj.reads) - {"mem_ram"}
            if rraw:
                rlat = max(rlat, _raw_latency(ai, aj, load_delay=load_delay, st_cms_delay=st_cms_delay, commit=commit))
            if rlat >= 0 and reg_asap[i] + rlat > reg_asap[j]:
                reg_asap[j] = reg_asap[i] + rlat

    for i in range(n):
        ai = atoms[i]
        for j in range(i + 1, n):
            aj = atoms[j]
            lat = -1

            # Explicit nop acts as a 1-cycle spacer in-order
            if ai.kind == "nop" or aj.kind == "nop":
                if not schedule_reorder:
                    lat = max(lat, 1)
                else:
                    # Keep explicit nop ordering relative to neighbors
                    if j == i + 1:
                        lat = max(lat, 1)

            # Barrier / fence / call: serialize across it
            if ai.is_barrier or aj.is_barrier or ai.is_call:
                lat = max(lat, 1)

            # Branch / ret ordering:
            if ai.is_branch:
                # Nothing after a branch can move above it
                lat = max(lat, 1)
            if aj.is_branch:
                # Every op before a branch MUST schedule no later than the branch cycle!
                if not commit and ai.is_ram_store and aj.is_ret:
                    lat = max(lat, 2)  # Boot ROM non-CMIT ST -> RET = 2
                elif ai.is_mtlr and aj.is_ret:
                    lat = max(lat, 5)  # Handled with IRAM relaxation below too!
                elif (ai.writes & aj.reads):
                    lat = max(lat, _raw_latency(ai, aj, load_delay=load_delay, st_cms_delay=st_cms_delay, commit=commit))
                else:
                    lat = max(lat, 0)  # Can pack into the branch bundle (cycle <= branch), NEVER after!

            # Register / flag / memory dependencies
            disjoint = _mem_disjoint(i, j)
            allow_store_overtake = disjoint and (reg_asap[j] < reg_asap[i])
            raw_regs = ai.writes & aj.reads
            waw_regs = ai.writes & aj.writes
            war_regs = ai.reads & aj.writes
            if disjoint:
                raw_regs = raw_regs - {"mem_ram"}
                war_regs = war_regs - {"mem_ram"}
                if allow_store_overtake:
                    waw_regs = waw_regs - {"mem_ram"}

            if raw_regs:
                # Distinguish pure mem_ram RAW vs GPR RAW
                non_mem_raw = raw_regs - {"mem_ram"}
                if non_mem_raw:
                    lat = max(lat, _raw_latency(ai, aj, load_delay=load_delay, st_cms_delay=st_cms_delay, commit=commit))
                elif "mem_ram" in raw_regs:
                    lat = max(lat, st_cms_delay)
            if waw_regs:
                lat = max(lat, 1)
            if war_regs:
                # TM5800 reads before writes in same cycle -> WAR latency is 0 (except mem/link/flags)!
                if (war_regs & {"mem_ram", "link", "flags", "eflags"}) or (ai.is_local_mem and aj.is_local_mem):
                    lat = max(lat, 1)
                else:
                    lat = max(lat, 0)

            # Preserve relative store order unless a provably disjoint store is ready strictly earlier
            if ai.is_store and aj.is_store and not allow_store_overtake:
                lat = max(lat, 1)
            # In-order mode: preserve program order (still allows 0-cycle VLIW bundling!)
            if not schedule_reorder and j == i + 1:
                lat = max(lat, 0)

            if lat >= 0:
                add_edge(i, j, lat)

    # Check if we have an MTLR -> RET pair that can be relaxed via IRAM trampoline
    # In IRAM mode, MTLR -> RET can issue at dist 0..4 by replacing RET with BR IRAM+(0x410 + 8*dist)!
    mtlr_idx = None
    ret_idx = None
    for idx, a in enumerate(atoms):
        if a.is_mtlr:
            mtlr_idx = idx
        if a.is_ret and not a.is_cond_ret and a.mnemonic == "ret":
            ret_idx = idx

    # If IRAM trampoline is enabled and we have MTLR -> unconditional RET in the same block,
    # relax the DAG edge MTLR -> RET from 5 to 0 so RET schedules as early as all other deps allow,
    # and then rewrite RET to BR IRAM+0x410..0x430 if actual distance < 5!
    relaxed_mtlr_ret = False
    if use_iram_trampoline and mtlr_idx is not None and ret_idx is not None and mtlr_idx < ret_idx:
        relaxed_mtlr_ret = True
        edges[mtlr_idx] = [(v, 0 if v == ret_idx else l) for v, l in edges[mtlr_idx]]
        preds[ret_idx] = [(u, 0 if u == mtlr_idx else l) for u, l in preds[ret_idx]]

    # Compute critical-path height (for list-scheduling priority) and ASAP lower bounds
    height = [0] * n
    for i in range(n - 1, -1, -1):
        h = 1
        for v, lat in edges[i]:
            h = max(h, height[v] + max(lat, 1))
        height[i] = h

    # Compute ALAP-balanced release cycles for ALU producers that feed ONLY LSU consumers:
    # issuing them at `earliest_lsu_cycle - 2` instead of cycle 0 minimizes register pressure
    # and matches Transmeta P95's pipelined store-chain schedule (`sha1_init`, `boot_zero_state`).
    release_cycle = [0] * n
    if alap_lsu and schedule_reorder:
        asap = [0] * n
        for i in range(n):
            c_min = 1 if (is_func_entry and atoms[i].is_mflr) else 0
            for u, lat in preds[i]:
                c_min = max(c_min, asap[u] + lat)
            asap[i] = c_min
        # Reserve one alu0_lit slot per cycle to avoid creating ALU0 contention
        lit_reserved: dict[int, int] = {}
        alu_reserved: dict[int, int] = {}
        for i in range(n - 1, -1, -1):
            ai = atoms[i]
            if ai.kind not in ("alu_any", "alu0_lit", "alu1") or ai.is_branch or ai.is_imuls:
                continue
            if ai.writes & {"flags", "eflags", "link"}:
                continue
            non_br_succs = [(v, lat) for v, lat in edges[i] if not atoms[v].is_branch]
            if not non_br_succs:
                # ALU op feeding ONLY a terminating branch/ret (e.g. tail-call arg setup `or r41, r63, r63`):
                # note BR shares word 0 with alu0_lit, so BR cannot issue before `lit_count` cycles!
                br_succs = [(v, lat) for v, lat in edges[i] if atoms[v].is_branch and lat == 0]
                if br_succs and ai.kind == "alu_any":
                    lit_floor = sum(1 for a in atoms if a.kind == "alu0_lit")
                    target = max(min(asap[v] for v, _ in br_succs), lit_floor)
                    if target > asap[i] and alu_reserved.get(target, 0) < 1:
                        release_cycle[i] = target
                        alu_reserved[target] = alu_reserved.get(target, 0) + 1
                continue
            if not all(atoms[v].kind == "lsu" for v, _ in non_br_succs):
                continue
            target = min(asap[v] - lat for v, lat in non_br_succs)
            if target <= asap[i]:
                continue
            # Pull back if slot capacity at `target` is already taken
            while target > asap[i]:
                if ai.kind == "alu0_lit" and lit_reserved.get(target, 0) >= 1:
                    target -= 1
                elif alu_reserved.get(target, 0) >= 2:
                    target -= 1
                else:
                    break
            release_cycle[i] = target
            if ai.kind == "alu0_lit":
                lit_reserved[target] = lit_reserved.get(target, 0) + 1
            alu_reserved[target] = alu_reserved.get(target, 0) + 1

    # List scheduling cycle-by-cycle
    scheduled_cycle = [-1] * n
    rem_preds = [len(preds[i]) for i in range(n)]
    bundles: list[BundleIR] = []
    scheduled_count = 0
    cycle = 0

    while scheduled_count < n:
        bnd = BundleIR(commit=commit)
        # Keep picking ready instructions that fit into `bnd` at `cycle`
        while True:
            best_i = -1
            best_key = None
            best_slot = None
            for i in range(n):
                if scheduled_cycle[i] != -1:
                    continue
                if cycle < release_cycle[i]:
                    continue
                # Check all predecessors scheduled and latencies satisfied
                ready = True
                for u, lat in preds[i]:
                    if scheduled_cycle[u] == -1 or scheduled_cycle[u] + lat > cycle:
                        ready = False
                        break
                if not ready:
                    continue
                ai = atoms[i]
                # Real-silicon Rule 8: CALL -> MFLR >= 1 (never MFLR at cycle 0 of function entry)
                if is_func_entry and cycle == 0 and ai.is_mflr:
                    continue
                if ai.kind == "nop":
                    # Explicit nop consumes empty cycle if nothing else is in this bundle
                    if bnd.alu0 is None and bnd.alu1 is None and bnd.lsu is None and bnd.bru is None:
                        best_i = i
                        best_slot = "nop"
                        break
                    continue
                # Never schedule a branch into a bundle if any unscheduled op must run before/same cycle
                # (already guaranteed by preds[i], since all earlier side-effects have pred edge to branch!)
                slot = _can_pack_into_bundle(bnd, ai)
                if slot is None:
                    continue
                # Priority: critical-path height desc, non-branch before branch (so branch packs last), original order
                key = (
                    1 if ai.is_branch else 0,
                    -height[i],
                    i,
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_i = i
                    best_slot = slot
            if best_i == -1:
                break
            scheduled_cycle[best_i] = cycle
            scheduled_count += 1
            if best_slot != "nop":
                assert best_slot is not None
                _place_atom(bnd, best_slot, atoms[best_i])
                # If we scheduled a branch, don't schedule anything AFTER it in program order into this bundle
                if atoms[best_i].is_branch:
                    break
            else:
                break
        # Rebalance dual-slot alu_any from alu1 -> alu0 when paired with bru (no lsu)
        # so the bundle packs into an 8B form=3 {br, alu0} instead of a 16B form=0!
        if (
            bnd.bru is not None
            and bnd.lsu is None
            and bnd.alu0 is None
            and bnd.alu1 is not None
            and bnd.alu1.kind == "alu_any"
        ):
            bnd.alu0 = bnd.alu1
            bnd.alu1 = None
        bundles.append(bnd)
        cycle += 1
        if cycle > n * 12 + 32:
            raise RuntimeError("P95 scheduler deadlock — cycle limit exceeded")

    # Post-pass 0: Bottom-up last-use local temp register assignment on the final schedule
    if temp_info is not None:
        renameable, free_regs, fields = temp_info
        _cms_assign_temps_post_schedule(atoms, scheduled_cycle, renameable, free_regs, fields)

    # Post-pass 1: IRAM %link delay-slide relaxation (when relaxed_mtlr_ret)
    if relaxed_mtlr_ret and mtlr_idx is not None and ret_idx is not None:
        dist = scheduled_cycle[ret_idx] - scheduled_cycle[mtlr_idx]
        if 0 <= dist <= 4:
            base_slide = 0x410 if commit else 0x3E0
            iram_off = base_slide + dist * 8
            ret_bnd = bundles[scheduled_cycle[ret_idx]]
            assert ret_bnd.bru is not None
            ret_bnd.bru = Atom(
                kind="bru", mnemonic="br_iram",
                word=0x80800000 | ((iram_off >> 3) & 0x7FFFFF),
                is_iram_branch=True, reads=frozenset({"link"}),
                is_branch=True, is_ret=True, src_line=f"br IRAM+0x{iram_off:x}",
            )

    # Post-pass 2: Standalone (no IRAM) MTLR + 3 NOPs + FENCE compliance!
    # If not use_iram_trampoline and MTLR -> RET exists, replace the bundle immediately
    # before RET (if it's a pure NOP|NOP) with FENCE (0x02C00003) so hardware silicon rule
    # `MTLR + 3 NOPs + FENCE` is satisfied!
    if not use_iram_trampoline and mtlr_idx is not None and ret_idx is not None and mtlr_idx < ret_idx:
        c_mtlr = scheduled_cycle[mtlr_idx]
        c_ret = scheduled_cycle[ret_idx]
        if c_ret - c_mtlr >= 4:
            pre = bundles[c_ret - 1]
            if pre.lsu is None and pre.bru is None and pre.alu0 is None and pre.alu1 is None:
                pre.lsu = Atom(kind="lsu", mnemonic="fence", word=FENCE_ATOM, is_fence=True)

    return bundles


@dataclass
class SectionItem:
    kind: str  # "label", "bundle", "align", "data", "block"
    label: str = ""
    bundle: BundleIR | None = None
    align: int = 8
    data: bytes = b""
    word_sym: str | None = None
    word_addend: int = 0
    is_func_start: bool = False
    atoms: list[Atom] | None = None
    blk_commit: bool = True
    blk_iram: bool = True
    blk_preserve_guest: bool = False
    blk_is_entry: bool = False


_ALL_GPRS: frozenset[int] = frozenset(range(62))
_CALL_ARG_GPRS: frozenset[int] = frozenset({40, 41, 42, 43, 44, 45})
_RET_LIVE_GPRS: frozenset[int] = frozenset({40, 41, 47, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 31, 32, 33})
_CALLER_SAVED_GPRS: frozenset[int] = frozenset(
    list(range(0, 11)) + [24] + list(range(34, 46)) + list(range(48, 61))
)


def _gpr_set(names: frozenset[str]) -> set[int]:
    out: set[int] = set()
    for s in names:
        if s.startswith("r") and s[1:].isdigit():
            r = int(s[1:])
            if 0 <= r < 62:
                out.add(r)
    return out


def _schedule_all_text_blocks(
    items: list[SectionItem],
    rodata_items: list[SectionItem],
    *,
    load_delay: int,
    st_cms_delay: int,
    schedule_reorder: bool,
    alap_lsu: bool,
    cms_regalloc: bool,
) -> list[SectionItem]:
    """Perform whole-function CFG liveness analysis, copy propagation, and VLIW scheduling."""
    if not any(it.kind == "block" for it in items):
        return items

    # Collect any labels referenced by rodata jump tables (indirect jump targets!)
    rodata_label_refs = {it.word_sym for it in rodata_items if it.kind == "data" and it.word_sym}

    # Partition `items` into per-function slices (starting at each `is_func_start` label)
    fn_starts: list[int] = []
    for idx, it in enumerate(items):
        if it.kind == "label" and it.is_func_start:
            fn_starts.append(idx)
    if not fn_starts:
        slices = [(0, len(items))]
    else:
        slices = []
        if fn_starts[0] > 0:
            slices.append((0, fn_starts[0]))
        for k, s in enumerate(fn_starts):
            e = fn_starts[k + 1] if k + 1 < len(fn_starts) else len(items)
            slices.append((s, e))

    out_items: list[SectionItem] = []

    for s_idx, e_idx in slices:
        fn_slice = items[s_idx:e_idx]
        block_positions = [idx for idx, it in enumerate(fn_slice) if it.kind == "block"]
        if not block_positions:
            out_items.extend(fn_slice)
            continue

        # Map local labels in this function -> block index
        num_b = len(block_positions)
        label_to_blk: dict[str, int] = {}
        next_blk_idx = 0
        has_explicit_bundle = False
        has_jump_table = False
        for idx, it in enumerate(fn_slice):
            if it.kind == "bundle":
                has_explicit_bundle = True
            elif it.kind == "label":
                if it.label in rodata_label_refs:
                    has_jump_table = True
                if next_blk_idx < num_b:
                    label_to_blk[it.label] = next_blk_idx
            elif it.kind == "block":
                next_blk_idx += 1

        # Build CFG successors & local use/def sets for every block
        use_sets: list[set[int]] = [set() for _ in range(num_b)]
        def_sets: list[set[int]] = [set() for _ in range(num_b)]
        succs: list[list[int]] = [[] for _ in range(num_b)]
        extra_out: list[set[int]] = [set() for _ in range(num_b)]

        for bi, pos in enumerate(block_positions):
            blk_item = fn_slice[pos]
            atoms = blk_item.atoms or []
            guest_fixed = frozenset(range(0, 25)) if blk_item.blk_preserve_guest else frozenset()
            ret_live = _RET_LIVE_GPRS | guest_fixed
            call_reads = _CALL_ARG_GPRS | guest_fixed
            call_clobbers = _CALLER_SAVED_GPRS - guest_fixed
            u_set: set[int] = set()
            d_set: set[int] = set()
            for a in atoms:
                r_g = _gpr_set(a.reads)
                if a.is_call:
                    r_g |= call_reads
                elif a.is_ret:
                    r_g |= ret_live
                u_set |= (r_g - d_set)
                w_g = _gpr_set(a.writes)
                if a.is_call:
                    w_g |= call_clobbers
                d_set |= w_g
            use_sets[bi] = u_set
            def_sets[bi] = d_set

            last = atoms[-1] if atoms else None
            if has_explicit_bundle or has_jump_table:
                extra_out[bi] |= _ALL_GPRS
            if last is None or not last.is_branch:
                if bi + 1 < num_b:
                    succs[bi].append(bi + 1)
                else:
                    extra_out[bi] |= _ALL_GPRS
            elif last.is_call:
                if bi + 1 < num_b:
                    succs[bi].append(bi + 1)
                else:
                    extra_out[bi] |= ret_live
            elif last.is_ret:
                extra_out[bi] |= ret_live
                if last.is_cond_ret and bi + 1 < num_b:
                    succs[bi].append(bi + 1)
            elif last.mnemonic in ("br", "jmp", "b"):
                if last.branch_sym in label_to_blk:
                    succs[bi].append(label_to_blk[last.branch_sym])
                else:
                    # External tail call (sibcall): all arg regs + callee-saved live!
                    extra_out[bi] |= call_reads | ret_live
            else:
                # Conditional branch (abrcc_*, brcc_*)
                if last.branch_sym in label_to_blk:
                    succs[bi].append(label_to_blk[last.branch_sym])
                else:
                    extra_out[bi] |= _ALL_GPRS
                if bi + 1 < num_b:
                    succs[bi].append(bi + 1)

        # Iterative backward dataflow fixed point
        live_in: list[set[int]] = [set(use_sets[b]) for b in range(num_b)]
        live_out: list[set[int]] = [set(extra_out[b]) for b in range(num_b)]
        for _ in range(num_b * 4 + 8):
            changed = False
            for bi in range(num_b - 1, -1, -1):
                new_out = set(extra_out[bi])
                for s in succs[bi]:
                    new_out |= live_in[s]
                new_in = use_sets[bi] | (new_out - def_sets[bi])
                if new_out != live_out[bi] or new_in != live_in[bi]:
                    live_out[bi] = new_out
                    live_in[bi] = new_in
                    changed = True
            if not changed:
                break

        # Schedule each block using exact whole-function live_in / live_out
        blk_cursor = 0
        for it in fn_slice:
            if it.kind != "block":
                out_items.append(it)
                continue
            atoms = list(it.atoms or [])
            li = live_in[blk_cursor]
            lo = live_out[blk_cursor]
            if schedule_reorder and cms_regalloc:
                atoms = _cms_copy_prop_block(atoms, lo)
                atoms = _cms_fold_bit_test_asele(atoms, lo)
                _cms_narrow_byte_stores(atoms, lo)
            bnds = schedule_basic_block(
                atoms,
                commit=it.blk_commit,
                is_func_entry=it.blk_is_entry,
                load_delay=load_delay,
                st_cms_delay=st_cms_delay,
                use_iram_trampoline=it.blk_iram,
                schedule_reorder=schedule_reorder,
                alap_lsu=alap_lsu,
                cms_regalloc=cms_regalloc,
                preserve_guest=it.blk_preserve_guest,
                live_in=li,
                live_out=lo,
            )
            for b in bnds:
                out_items.append(SectionItem(kind="bundle", bundle=b))
            blk_cursor += 1

    return out_items


@dataclass
class P95Reloc:
    """Relocation entry in a relocatable .p95o object."""

    section: str  # "text", "rodata", "data"
    offset: int
    kind: str  # "BR23", "ABS32"
    symbol: str
    addend: int = 0

    def to_dict(self) -> dict:
        return {
            "section": self.section,
            "offset": self.offset,
            "kind": self.kind,
            "symbol": self.symbol,
            "addend": self.addend,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "P95Reloc":
        return cls(
            section=d["section"],
            offset=int(d["offset"]),
            kind=d["kind"],
            symbol=d["symbol"],
            addend=int(d.get("addend", 0)),
        )


@dataclass
class P95Object:
    """Relocatable P95 object unit (.p95o) ready for linking by p95_ld."""

    name: str
    code: bytes
    rodata: bytes
    data: bytes
    bss_size: int
    symbols: dict[str, tuple[str, int]]  # exported / non-local symbols -> (section, offset)
    local_symbols: dict[str, tuple[str, int]]  # TU-local symbols (starting with '.')
    global_symbols: set[str]
    func_bounds: dict[str, tuple[int, int]]  # func_name -> (start_off, end_off) in code
    relocs: list[P95Reloc]
    pinned_base: int | None = None

    def to_dict(self) -> dict:
        return {
            "format": "p95o-v1",
            "name": self.name,
            "pinned_base": self.pinned_base,
            "code_b64": base64.b64encode(self.code).decode("ascii"),
            "rodata_b64": base64.b64encode(self.rodata).decode("ascii"),
            "data_b64": base64.b64encode(self.data).decode("ascii"),
            "bss_size": self.bss_size,
            "symbols": {k: [sec, off] for k, (sec, off) in self.symbols.items()},
            "local_symbols": {k: [sec, off] for k, (sec, off) in self.local_symbols.items()},
            "global_symbols": sorted(self.global_symbols),
            "func_bounds": {k: [s, e] for k, (s, e) in self.func_bounds.items()},
            "relocs": [r.to_dict() for r in self.relocs],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "P95Object":
        return cls(
            name=d["name"],
            code=base64.b64decode(d["code_b64"]),
            rodata=base64.b64decode(d["rodata_b64"]),
            data=base64.b64decode(d["data_b64"]),
            bss_size=int(d["bss_size"]),
            symbols={k: (v[0], int(v[1])) for k, v in d["symbols"].items()},
            local_symbols={k: (v[0], int(v[1])) for k, v in d["local_symbols"].items()},
            global_symbols=set(d["global_symbols"]),
            func_bounds={k: (int(v[0]), int(v[1])) for k, v in d["func_bounds"].items()},
            relocs=[P95Reloc.from_dict(r) for r in d["relocs"]],
            pinned_base=d.get("pinned_base"),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "P95Object":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class AssembleResult:
    code: bytes
    rodata: bytes
    base: int
    rodata_base: int
    symbols: dict[str, int]
    bundles: list[BundleIR]
    data: bytes = b""
    data_base: int = 0
    bss_base: int = 0
    bss_size: int = 0

    @property
    def image(self) -> bytes:
        return self.code + self.rodata + self.data


def _parse_raw_bundle_directive(arg: str) -> BundleIR:
    """Fast parser for `.bundle w0, w1[, w2, w3]` with optional br(pfx, sym) / lit(sym[+off])."""
    parts = _split_operands(arg)
    if len(parts) not in (2, 4):
        raise ValueError(f".bundle expects 2 or 4 words, got {len(parts)}: {arg!r}")
    words: list[int] = []
    relocs: list[tuple[int, str, str, int]] = []
    for idx, tok in enumerate(parts):
        t = tok.strip()
        if t.startswith("br(") and t.endswith(")"):
            inner = [x.strip() for x in t[3:-1].split(",", 1)]
            if len(inner) != 2:
                raise ValueError(f"Invalid br(prefix, sym) in .bundle: {t!r}")
            pfx = int(inner[0], 0) & 0xFF800000
            sym = inner[1]
            words.append(pfx)
            relocs.append((idx, "BR23", sym, 0))
        elif t.startswith("lit(") and t.endswith(")"):
            sym, addend = _parse_sym_expr(t[4:-1])
            if sym is None:
                words.append(addend & 0xFFFFFFFF)
            else:
                words.append(0)
                relocs.append((idx, "ABS32", sym, addend))
        else:
            words.append(int(t, 0) & 0xFFFFFFFF)
    return BundleIR(raw_words=tuple(words), raw_relocs=relocs)


def _parse_and_layout(
    asm_text: str,
    *,
    base: int = 0x08E000,
    commit: bool = True,
    load_delay: int = 1,
    st_cms_delay: int = 1,
    use_iram_trampoline: bool = True,
    schedule_reorder: bool = True,
    expand_16b_align: bool = True,
    alap_lsu: bool = True,
    cms_regalloc: bool = True,
    func_mod16: dict[str, int] | None = None,
) -> tuple[
    list[SectionItem],
    list[SectionItem],
    list[SectionItem],
    list[SectionItem],
    set[str],
    set[str],
    int | None,
]:
    """Parse P95 assembly into section item lists and run scheduling + 16B alignment."""
    text_items: list[SectionItem] = []
    rodata_items: list[SectionItem] = []
    data_items: list[SectionItem] = []
    bss_items: list[SectionItem] = []
    cur_section = "text"
    cur_commit = commit
    cur_iram = use_iram_trampoline
    cur_preserve_guest = False
    global_syms: set[str] = set()
    func_syms: set[str] = set()
    pinned_base: int | None = None

    pending_atoms: list[Atom] = []
    pending_is_entry = False

    def cur_data_list() -> list[SectionItem]:
        if cur_section == "data":
            return data_items
        if cur_section == "bss":
            return bss_items
        return rodata_items

    def flush_block() -> None:
        nonlocal pending_atoms, pending_is_entry
        if not pending_atoms:
            return
        text_items.append(
            SectionItem(
                kind="block",
                atoms=pending_atoms,
                blk_commit=cur_commit,
                blk_iram=cur_iram,
                blk_preserve_guest=cur_preserve_guest,
                blk_is_entry=pending_is_entry,
            )
        )
        pending_atoms = []
        pending_is_entry = False

    for raw in asm_text.splitlines():
        # Fast path for comment stripping
        line = raw
        p1 = line.find(";")
        if p1 >= 0:
            line = line[:p1]
        p2 = line.find("//")
        if p2 >= 0:
            line = line[:p2]
        if "#" in line and '"' not in line:
            line = line[: line.index("#")]
        line = line.strip()
        if not line:
            continue

        # Fast path for exact `.bundle` and `.hex` (avoid regex overhead on 100k-line files)
        if line.startswith(".bundle "):
            flush_block()
            text_items.append(SectionItem(kind="bundle", bundle=_parse_raw_bundle_directive(line[8:])))
            continue
        if line.startswith(".hex "):
            cur_data_list().append(SectionItem(kind="data", data=bytes.fromhex(line[5:].strip())))
            continue

        # Handle label prefix (possibly multiple labels or label: insn)
        while ":" in line and not line.startswith("{"):
            m = re.match(r'^([A-Za-z_.$][A-Za-z0-9_.$]*):(.*)$', line)
            if not m:
                break
            lbl = m.group(1)
            rest = m.group(2).strip()
            if cur_section == "text":
                flush_block()
                is_fn = (lbl in func_syms) or (lbl in global_syms) or (not lbl.startswith("."))
                text_items.append(SectionItem(kind="label", label=lbl, is_func_start=is_fn))
                if is_fn:
                    pending_is_entry = True
            else:
                cur_data_list().append(SectionItem(kind="label", label=lbl))
            line = rest
            if not line:
                break
        if not line:
            continue

        # Directives
        if line.startswith("."):
            toks = line.split(None, 1)
            d = toks[0].lower()
            arg = toks[1].strip() if len(toks) > 1 else ""
            if d in (".text",):
                flush_block()
                cur_section = "text"
            elif d in (".rodata",):
                flush_block()
                cur_section = "rodata"
            elif d in (".data",):
                flush_block()
                cur_section = "data"
            elif d in (".bss",):
                flush_block()
                cur_section = "bss"
            elif d == ".section":
                flush_block()
                if ".text" in arg:
                    cur_section = "text"
                elif ".bss" in arg:
                    cur_section = "bss"
                elif ".rodata" in arg:
                    cur_section = "rodata"
                elif ".data" in arg:
                    cur_section = "data"
                else:
                    cur_section = "rodata"
            elif d == ".p95_base":
                pinned_base = int(arg, 0)
            elif d in (".globl", ".global"):
                global_syms.add(arg.strip())
            elif d == ".type":
                if "@function" in arg or "function" in arg:
                    func_syms.add(arg.split(",")[0].strip())
            elif d in (".size", ".ident", ".file", ".loc", ".cfi_startproc", ".cfi_endproc", ".extern"):
                pass
            elif d in (".comm", ".lcomm"):
                parts = _split_operands(arg)
                sym_name = parts[0].strip()
                sz = int(parts[1].strip(), 0)
                al = int(parts[2].strip(), 0) if len(parts) > 2 else 4
                if d == ".comm":
                    global_syms.add(sym_name)
                bss_items.append(SectionItem(kind="align", align=max(1, al)))
                bss_items.append(SectionItem(kind="label", label=sym_name))
                bss_items.append(SectionItem(kind="data", data=bytes(sz)))
            elif d in (".align", ".p2align", ".balign"):
                val = int(arg.split(",")[0].strip(), 0)
                align = (1 << val) if d == ".p2align" else (val if d == ".balign" else (1 << val if val <= 6 else val))
                if cur_section == "text":
                    flush_block()
                    text_items.append(SectionItem(kind="align", align=max(8, align)))
                else:
                    cur_data_list().append(SectionItem(kind="align", align=max(1, align)))
            elif d == ".p95_commit":
                flush_block()
                cur_commit = arg.lower() in ("1", "on", "true", "yes")
            elif d == ".p95_iram":
                flush_block()
                cur_iram = arg.lower() in ("1", "on", "true", "yes")
            elif d == ".p95_preserve_guest":
                flush_block()
                cur_preserve_guest = arg.lower() in ("1", "on", "true", "yes")
            elif d == ".bundle":
                flush_block()
                text_items.append(SectionItem(kind="bundle", bundle=_parse_raw_bundle_directive(arg)))
            elif d == ".raw32":
                vals = [int(x.strip(), 0) & 0xFFFFFFFF for x in arg.split(",") if x.strip()]
                cur_data_list().append(SectionItem(kind="data", data=struct.pack(f"<{len(vals)}I", *vals)))
            elif d == ".hex":
                cur_data_list().append(SectionItem(kind="data", data=bytes.fromhex(arg.strip())))
            elif d in (".word", ".long"):
                for item in _split_operands(arg):
                    sym, iv = _parse_sym_expr(item)
                    if sym is not None:
                        cur_data_list().append(SectionItem(kind="data", word_sym=sym, word_addend=iv))
                    else:
                        cur_data_list().append(SectionItem(kind="data", data=struct.pack("<I", iv & 0xFFFFFFFF)))
            elif d in (".short", ".half", ".hword"):
                for item in _split_operands(arg):
                    cur_data_list().append(SectionItem(kind="data", data=struct.pack("<H", int(item, 0) & 0xFFFF)))
            elif d == ".byte":
                for item in _split_operands(arg):
                    cur_data_list().append(SectionItem(kind="data", data=bytes([int(item, 0) & 0xFF])))
            elif d in (".asciz", ".string", ".ascii"):
                s = bytes(arg.strip().strip('"'), "utf-8").decode("unicode_escape").encode("latin1")
                if d != ".ascii":
                    s += b"\x00"
                cur_data_list().append(SectionItem(kind="data", data=s))
            elif d in (".zero", ".space", ".skip"):
                cnt = int(arg.split(",")[0].strip(), 0)
                cur_data_list().append(SectionItem(kind="data", data=bytes(cnt)))
            continue

        # Explicit bundle syntax: `{ ... }` (supports both lossless symbolic 249-mnemonic VLIW and concise hand-written syntax)
        if line.startswith("{") and line.endswith("}"):
            flush_block()
            inner = line[1:-1].strip()
            from .p95_symbolic import is_symbolic_vliw_line, parse_symbolic_vliw_line

            if is_symbolic_vliw_line(inner):
                raw_ws, raw_rels = parse_symbolic_vliw_line(inner)
                text_items.append(
                    SectionItem(kind="bundle", bundle=BundleIR(raw_words=raw_ws, raw_relocs=raw_rels))
                )
                continue
            slot_strs = [s.strip() for s in inner.split("|") if s.strip()]
            b_commit = cur_commit
            force_128 = False
            parsed: list[Atom] = []
            for ss in slot_strs:
                if ss.upper() == "CMIT":
                    b_commit = True
                    continue
                if ss.upper() == "NOCMIT":
                    b_commit = False
                    continue
                if ss.upper() == "128B":
                    force_128 = True
                    continue
                parsed.append(parse_atom(ss, commit=b_commit))
            bnd = BundleIR(commit=b_commit, force_128=force_128)
            for a in parsed:
                if a.mnemonic == "nopm":
                    force_128 = True
                    bnd.force_128 = True
                    continue
                if a.kind == "nop":
                    continue
                slot = _can_pack_into_bundle(bnd, a)
                if slot is None:
                    raise ValueError(f"Explicit bundle slot conflict for {a.src_line!r} in {line!r}")
                _place_atom(bnd, slot, a)
            text_items.append(SectionItem(kind="bundle", bundle=bnd))
            continue

        # Sequential instruction in text section
        if cur_section != "text":
            raise ValueError(f"Instruction outside .text section: {line}")
        atom = parse_atom(line, commit=cur_commit)
        pending_atoms.append(atom)
        if atom.is_branch:
            flush_block()

    flush_block()

    # Pass 1.5: Whole-function CFG liveness + copy-prop + VLIW scheduling
    text_items = _schedule_all_text_blocks(
        text_items,
        rodata_items,
        load_delay=load_delay,
        st_cms_delay=st_cms_delay,
        schedule_reorder=schedule_reorder,
        alap_lsu=alap_lsu,
        cms_regalloc=cms_regalloc,
    )

    # Pass 2: Iterative layout + 16-byte alignment enforcement for 128-bit (form 0) molecules
    eff_base = pinned_base if pinned_base is not None else base
    max_align_passes = max(256, len(text_items) * 2)
    for _pass in range(max_align_passes):
        pc = eff_base
        changed = False
        i = 0
        while i < len(text_items):
            it = text_items[i]
            if it.kind == "align":
                if pc % it.align != 0:
                    pad_b = BundleIR(is_pad_illegal=True)
                    text_items.insert(i, SectionItem(kind="bundle", bundle=pad_b))
                    changed = True
                    break
                i += 1
                continue
            if it.kind == "label":
                if it.is_func_start and func_mod16 is not None and it.label in func_mod16:
                    want = func_mod16[it.label] & 15
                    if (pc & 15) != want:
                        pad = BundleIR(is_pad_illegal=True)
                        text_items.insert(i, SectionItem(kind="bundle", bundle=pad))
                        changed = True
                        break
                i += 1
                continue
            if it.kind == "bundle":
                assert it.bundle is not None
                if it.bundle.size == 16 and (pc & 15) != 0:
                    # Try zero-cycle expansion of immediately preceding non-raw 8B bundle
                    if (
                        expand_16b_align
                        and i > 0
                        and text_items[i - 1].kind == "bundle"
                        and text_items[i - 1].bundle is not None
                        and text_items[i - 1].bundle.raw_words is None
                        and not text_items[i - 1].bundle.is_pad_illegal
                        and text_items[i - 1].bundle.size == 8
                    ):
                        text_items[i - 1].bundle.force_128 = True
                        changed = True
                        break
                    lbl_idx = i - 1
                    while lbl_idx >= 0 and text_items[lbl_idx].kind in ("label", "align"):
                        lbl_idx -= 1
                    is_fn_entry = any(
                        text_items[k].kind == "label" and text_items[k].is_func_start
                        for k in range(lbl_idx + 1, i)
                    )
                    fn_pinned_odd = any(
                        text_items[k].kind == "label"
                        and text_items[k].is_func_start
                        and func_mod16 is not None
                        and (func_mod16.get(text_items[k].label, 0) & 15) == 8
                        for k in range(lbl_idx + 1, i)
                    )
                    if is_fn_entry and not fn_pinned_odd:
                        # Exact Boot ROM / CMS zero-cycle rule: if immediately preceded by an
                        # expandable 8B RET/BR bundle from the previous function, expand it to 16B!
                        if (
                            expand_16b_align
                            and lbl_idx >= 0
                            and text_items[lbl_idx].kind == "bundle"
                            and text_items[lbl_idx].bundle is not None
                            and text_items[lbl_idx].bundle.raw_words is None
                            and not text_items[lbl_idx].bundle.is_pad_illegal
                            and text_items[lbl_idx].bundle.size == 8
                            and text_items[lbl_idx].bundle.bru is not None
                            and text_items[lbl_idx].bundle.bru.is_ret
                        ):
                            text_items[lbl_idx].bundle.force_128 = True
                            changed = True
                            break
                        pad = BundleIR(is_pad_illegal=True)
                        text_items.insert(lbl_idx + 1, SectionItem(kind="bundle", bundle=pad))
                        changed = True
                        break
                    pad = BundleIR(commit=it.bundle.commit)
                    text_items.insert(i, SectionItem(kind="bundle", bundle=pad))
                    changed = True
                    break
                it.bundle.pc = pc
                pc += it.bundle.size
            i += 1
        if not changed:
            break

    return text_items, rodata_items, data_items, bss_items, global_syms, func_syms, pinned_base


def assemble_object(
    asm_text: str,
    *,
    name: str = "unit",
    base: int = 0x000000,
    commit: bool = True,
    load_delay: int = 1,
    st_cms_delay: int = 1,
    use_iram_trampoline: bool = True,
    schedule_reorder: bool = True,
    expand_16b_align: bool = True,
    alap_lsu: bool = True,
    cms_regalloc: bool = True,
    func_mod16: dict[str, int] | None = None,
) -> P95Object:
    """Assemble P95 assembly into a relocatable .p95o object for multi-TU linking."""
    text_items, rodata_items, data_items, bss_items, global_syms, _func_syms, pinned_base = _parse_and_layout(
        asm_text,
        base=base,
        commit=commit,
        load_delay=load_delay,
        st_cms_delay=st_cms_delay,
        use_iram_trampoline=use_iram_trampoline,
        schedule_reorder=schedule_reorder,
        expand_16b_align=expand_16b_align,
        alap_lsu=alap_lsu,
        cms_regalloc=cms_regalloc,
        func_mod16=func_mod16,
    )

    symbols: dict[str, tuple[str, int]] = {}
    local_symbols: dict[str, tuple[str, int]] = {}
    func_starts: list[tuple[str, int]] = []
    relocs: list[P95Reloc] = []

    # Encode .text
    code_buf = bytearray()
    for it in text_items:
        if it.kind == "label":
            off = len(code_buf)
            if it.label.startswith("."):
                local_symbols[it.label] = ("text", off)
            else:
                symbols[it.label] = ("text", off)
            if it.is_func_start:
                func_starts.append((it.label, off))
        elif it.kind == "bundle":
            assert it.bundle is not None
            b_off = len(code_buf)
            b_relocs: list[tuple[int, str, str, int]] = []
            code_buf.extend(
                it.bundle.encode({}, allow_unresolved=True, reloc_out=b_relocs, base_off=b_off)
            )
            for r_off, r_kind, r_sym, r_add in b_relocs:
                relocs.append(P95Reloc("text", r_off, r_kind, r_sym, r_add))

    # Compute function bounds in .text (for non-pinned compiled units, trim
    # inter-function ILLEGAL_PAD_WORDS alignment padding before the next function)
    pad_bytes = struct.pack("<2I", *ILLEGAL_PAD_WORDS)
    func_bounds: dict[str, tuple[int, int]] = {}
    for idx, (fname, start_off) in enumerate(func_starts):
        end_off = func_starts[idx + 1][1] if idx + 1 < len(func_starts) else len(code_buf)
        if pinned_base is None:
            while end_off - start_off > 8 and code_buf[end_off - 8 : end_off] == pad_bytes:
                end_off -= 8
        func_bounds[fname] = (start_off, end_off)

    def _encode_data_section(sec_name: str, items: list[SectionItem]) -> bytes:
        buf = bytearray()
        for it in items:
            if it.kind == "align":
                rem = len(buf) % it.align
                if rem:
                    buf.extend(bytes(it.align - rem))
            elif it.kind == "label":
                off = len(buf)
                if it.label.startswith("."):
                    local_symbols[it.label] = (sec_name, off)
                else:
                    symbols[it.label] = (sec_name, off)
            elif it.kind == "data":
                if it.word_sym is not None:
                    relocs.append(P95Reloc(sec_name, len(buf), "ABS32", it.word_sym, it.word_addend))
                    buf.extend(struct.pack("<I", it.word_addend & 0xFFFFFFFF))
                else:
                    buf.extend(it.data)
        return bytes(buf)

    rodata_bytes = _encode_data_section("rodata", rodata_items)
    data_bytes = _encode_data_section("data", data_items)

    # Compute .bss layout
    bss_off = 0
    for it in bss_items:
        if it.kind == "align":
            rem = bss_off % it.align
            if rem:
                bss_off += it.align - rem
        elif it.kind == "label":
            if it.label.startswith("."):
                local_symbols[it.label] = ("bss", bss_off)
            else:
                symbols[it.label] = ("bss", bss_off)
        elif it.kind == "data":
            bss_off += len(it.data)

    return P95Object(
        name=name,
        code=bytes(code_buf),
        rodata=rodata_bytes,
        data=data_bytes,
        bss_size=bss_off,
        symbols=symbols,
        local_symbols=local_symbols,
        global_symbols=global_syms,
        func_bounds=func_bounds,
        relocs=relocs,
        pinned_base=pinned_base,
    )


def assemble(
    asm_text: str,
    *,
    base: int = 0x08E000,
    commit: bool = True,
    load_delay: int = 1,
    st_cms_delay: int = 1,
    use_iram_trampoline: bool = True,
    schedule_reorder: bool = True,
    expand_16b_align: bool = True,
    alap_lsu: bool = True,
    cms_regalloc: bool = True,
    external_symbols: dict[str, int] | None = None,
) -> AssembleResult:
    """Assemble P95 VLIW assembly text into TM5800 machine code + .rodata + .data."""
    text_items, rodata_items, data_items, bss_items, _global_syms, _func_syms, pinned_base = _parse_and_layout(
        asm_text,
        base=base,
        commit=commit,
        load_delay=load_delay,
        st_cms_delay=st_cms_delay,
        use_iram_trampoline=use_iram_trampoline,
        schedule_reorder=schedule_reorder,
        expand_16b_align=expand_16b_align,
        alap_lsu=alap_lsu,
        cms_regalloc=cms_regalloc,
    )
    eff_base = pinned_base if pinned_base is not None else base

    # Final symbol address computation
    sym_addrs: dict[str, int] = dict(external_symbols or {})
    pc = eff_base
    final_bundles: list[BundleIR] = []
    for it in text_items:
        if it.kind == "label":
            sym_addrs[it.label] = pc
        elif it.kind == "bundle":
            assert it.bundle is not None
            it.bundle.pc = pc
            final_bundles.append(it.bundle)
            pc += it.bundle.size

    # Align rodata to 16 bytes after code (only pad if rodata/data exists, using ILLEGAL_PAD_WORDS)
    has_tail = bool(rodata_items or data_items)
    rodata_base = (pc + 15) & ~15
    code_pad = struct.pack("<2I", *ILLEGAL_PAD_WORDS) if (has_tail and (pc & 15) != 0) else b""

    def _measure_sec(items: list[SectionItem], start_va: int) -> int:
        cur = start_va
        for it in items:
            if it.kind == "align":
                rem = cur % it.align
                if rem:
                    cur += it.align - rem
            elif it.kind == "label":
                sym_addrs[it.label] = cur
            elif it.kind == "data":
                cur += 4 if it.word_sym is not None else len(it.data)
        return cur

    rpc_end = _measure_sec(rodata_items, rodata_base)
    data_base = rpc_end
    dpc_end = _measure_sec(data_items, data_base)
    bss_base = (dpc_end + 15) & ~15
    bpc_end = _measure_sec(bss_items, bss_base)

    # Encode code bytes
    code_buf = bytearray()
    for b in final_bundles:
        code_buf.extend(b.encode(sym_addrs))
    code_buf.extend(code_pad)

    def _encode_sec(items: list[SectionItem], start_va: int) -> bytes:
        buf = bytearray()
        cur = start_va
        for it in items:
            if it.kind == "align":
                rem = cur % it.align
                if rem:
                    pad_n = it.align - rem
                    buf.extend(bytes(pad_n))
                    cur += pad_n
            elif it.kind == "data":
                if it.word_sym is not None:
                    if it.word_sym not in sym_addrs:
                        raise ValueError(f"Unresolved symbol in data section: {it.word_sym}")
                    val = (sym_addrs[it.word_sym] + it.word_addend) & 0xFFFFFFFF
                    buf.extend(struct.pack("<I", val))
                    cur += 4
                else:
                    buf.extend(it.data)
                    cur += len(it.data)
        return bytes(buf)

    rodata_bytes = _encode_sec(rodata_items, rodata_base)
    data_bytes = _encode_sec(data_items, data_base)

    return AssembleResult(
        code=bytes(code_buf),
        rodata=rodata_bytes,
        data=data_bytes,
        base=eff_base,
        rodata_base=rodata_base,
        data_base=data_base,
        bss_base=bss_base,
        bss_size=bpc_end - bss_base,
        symbols=sym_addrs,
        bundles=final_bundles,
    )


ALU1_ONLY_OPS = frozenset((
    0x048, 0x04B, 0x050, 0x053, 0x058, 0x05B,
    0x07B, 0x088, 0x08B, 0x090, 0x093, 0x098, 0x09B, 0x0A0, 0x0A3, 0x0AB,
    0x190, 0x193, 0x198, 0x19B, 0x1A0, 0x1A3, 0x1A8, 0x1AB,
    0x1B0, 0x1B3, 0x1B8, 0x1BB, 0x1C8, 0x1CB,
    0x1E0, 0x1E3, 0x1E8, 0x1EB, 0x1F0, 0x1F3, 0x1F8, 0x1FB,
))


def audit_p95_blob(
    name: str,
    blob: bytes,
    *,
    base: int = 0x08E000,
    strict_st_ld: bool = False,
) -> dict[str, int]:
    """Audit a TM5800 64-bit/128-bit VLIW code blob against real-silicon invariants & tm5.decode()."""
    import tm5

    assert len(blob) % 8 == 0, f"{name}: length {len(blob)} not 8-byte aligned"
    stats = {
        "bundles": 0, "bundles_64": 0, "bundles_128": 0, "calls": 0,
        "ld_cms": 0, "st_cms": 0, "flushc": 0, "fence": 0, "pad_illegal": 0,
    }
    off = 0
    call_targets: set[int] = set()
    st_cms_dist = 999
    flush_pending = False

    while off < len(blob):
        w0, w1 = struct.unpack_from("<2I", blob, off)
        pc = base + off
        if (w0, w1) == ILLEGAL_PAD_WORDS:
            stats["pad_illegal"] += 1
            off += 8
            continue
        form = (w1 >> 29) & 3
        if form == 0:
            assert (pc & 15) == 0, f"{name}+0x{off:x} (0x{pc:x}): 128-bit form=0 bundle not 16-byte aligned"
            assert off + 16 <= len(blob), f"{name}+0x{off:x}: truncated 128-bit bundle"
            w2, w3 = struct.unpack_from("<2I", blob, off + 8)
            words = (w0, w1, w2, w3)
            stats["bundles_128"] += 1
            off += 16
        else:
            words = (w0, w1)
            stats["bundles_64"] += 1
            off += 8

        bnd = tm5.decode(words)
        stats["bundles"] += 1
        st_cms_dist += 1

        # Verify ALU0 never contains ALU1-only opcodes (barrel shifter, shladd, pvs, sel)
        for slot, raw in bnd.alu:
            if slot == "alu0":
                op0 = (raw >> 20) & 0x1FF
                # Note: 0x19B..0x1FB in ALU0 are 32-bit literal ops (XORI/ANDI/SUBI/ORI/AANDI/ASUBI),
                # which are legal in ALU0! Only shifts, PVS, and SHnADD are strictly ALU1-only!
                if op0 in (0x048, 0x04B, 0x050, 0x053, 0x058, 0x05B, 0x07B,
                           0x088, 0x08B, 0x090, 0x093, 0x098, 0x09B, 0x0A0, 0x0A3, 0x0AB):
                    raise AssertionError(f"{name} @ 0x{pc:x}: ALU1-only op 0x{op0:03x} in ALU0 slot")

        # Verify BRU CALL targets
        if bnd.branch is not None and (bnd.branch & 0xFE000000) == 0x82000000:
            stats["calls"] += 1
            tgt = (bnd.branch & 0x7FFFFF) << 3
            if base <= tgt < base + len(blob):
                call_targets.add(tgt)

        # Verify LSU real-silicon selectors
        if bnd.memory is not None:
            atom = bnd.memory & 0x1FFFFFFF
            op = (atom >> 20) & 0x1FF
            d = (atom >> 14) & 63
            x = (atom >> 8) & 63
            k = atom & 3
            if atom == LSU_NOP_ATOM:
                pass
            elif op == 0x024:
                assert (d, x, k) == (12, 0, 3), f"{name} @ 0x{pc:x}: invalid FLUSHC"
                stats["flushc"] += 1
                flush_pending = True
            elif atom == FENCE_ATOM:
                stats["fence"] += 1
                flush_pending = False
                st_cms_dist = 999
            elif op in (0x050, 0x040, 0x058):
                assert op == 0x050 and x in (4, 20), f"{name} @ 0x{pc:x}: non-silicon RAM load op=0x{op:x} x={x}"
                if strict_st_ld:
                    assert st_cms_dist >= 3, f"{name} @ 0x{pc:x}: ld_cms {st_cms_dist} cycles after st_cms"
                stats["ld_cms"] += 1
            elif op in (0x044, 0x054, 0x05C):
                assert d in (12, 28), f"{name} @ 0x{pc:x}: non-silicon RAM store op=0x{op:x} d={d}"
                stats["st_cms"] += 1
                st_cms_dist = 0

    assert not flush_pending, f"{name}: FLUSHC without following FENCE"
    # Real-silicon Rule 8: CALL -> MFLR >= 1 (never MFLR at bundle 0 of call target)
    for tgt in sorted(call_targets):
        toff = tgt - base
        tw0, tw1 = struct.unpack_from("<2I", blob, toff)
        tform = (tw1 >> 29) & 3
        if tform == 0:
            tw2, _ = struct.unpack_from("<2I", blob, toff + 8)
            alu1_w = tw2
        elif tform in (1, 2):
            alu1_w = tw0
        else:
            alu1_w = NOP_ATOM
        assert (alu1_w & 0xFFC0FFFF) != 0x46003A03, (
            f"{name} @ 0x{tgt:x}: CALL target begins immediately with MFLR (violates CALL->MFLR>=1)"
        )
    return stats


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Transmeta P95 (TM5800) VLIW Bundler & Assembler")
    ap.add_argument("input", type=Path, help="Input P95 assembly (.s)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output raw TM5800 binary")
    ap.add_argument("--base", type=lambda s: int(s, 0), default=0x08E000, help="Load base VA")
    ap.add_argument("--no-commit", action="store_true", help="Disable CMIT bit on bundles")
    ap.add_argument("--no-iram", action="store_true", help="Disable IRAM %link delay slide relaxation")
    ap.add_argument("--no-reorder", action="store_true", help="Disable list-scheduler reordering")
    ap.add_argument("--load-delay", type=int, default=1, help="LDR->use latency (1 or 2)")
    ap.add_argument("--st-cms-delay", type=int, default=1, help="ST.ram->LDR.ram latency (1..3)")
    args = ap.parse_args(argv)

    res = assemble(
        args.input.read_text(encoding="utf-8"),
        base=args.base,
        commit=not args.no_commit,
        load_delay=args.load_delay,
        st_cms_delay=args.st_cms_delay,
        use_iram_trampoline=not args.no_iram,
        schedule_reorder=not args.no_reorder,
    )
    args.output.write_bytes(res.image)
    print(f"Assembled {len(res.bundles)} bundles ({len(res.code)} B code, {len(res.rodata)} B rodata) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
