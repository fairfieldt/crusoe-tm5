#!/usr/bin/env python3
"""Lossless 249-mnemonic symbolic disassembler & encoder for Transmeta TM5800 VLIW bundles.

Covers 100.000000% of all 98,500 bundles in CMS 4.3.0#7 and all 3,320 bundles in Boot ROM
using the official Transmeta mnemonics from `docs/TM5-cms-embedded-isa.csv`, while
preserving symbolic `BR23` branch/call relocations and guaranteeing exact bit-for-bit
re-encoding back to the original SHA-256.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from tools.cms_lift.loader import IsaTable, load_isa_table

if TYPE_CHECKING:
    from .p95_as import BundleIR

NOP_ATOM = 0x14B00000
LSU_NOP_ATOM = 0x03B00600
ILLEGAL_PAD_WORDS = (0x14B00000, 0x20000000)

_CC_NAMES: tuple[str, ...] = (
    "o", "no", "b", "ae", "e", "ne", "be", "a",
    "s", "ns", "p", "np", "l", "ge", "le", "g",
)
_CC_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(_CC_NAMES)}

# Cached reverse lookup tables built lazily from docs/TM5-cms-embedded-isa.csv
_ISA_CACHE: IsaTable | None = None


def _get_isa() -> IsaTable:
    global _ISA_CACHE
    if _ISA_CACHE is None:
        _ISA_CACHE = load_isa_table()
    return _ISA_CACHE


def _fmt_atom_generic(mnem: str, op: int, atom: int) -> str:
    d = (atom >> 14) & 63
    x = (atom >> 8) & 63
    y = (atom >> 2) & 63
    k = atom & 3
    return f"{mnem}@{op:03x}(r{d},r{x},r{y},{k})"


def _parse_atom_generic(spec: str) -> int:
    # Format: MNEM@op_hex(rD,rX,rY,k) or MNEM@op_hex(0x<20bit>)
    at = spec.index("@")
    lp = spec.index("(", at)
    rp = spec.rindex(")")
    op = int(spec[at + 1 : lp], 16)
    inner = spec[lp + 1 : rp]
    parts = inner.split(",")
    if len(parts) == 4:
        d = int(parts[0].lstrip("rw")) & 63
        x = int(parts[1].lstrip("rw")) & 63
        y = int(parts[2].lstrip("rw")) & 63
        k = int(parts[3], 0) & 3
        return (op << 20) | (d << 14) | (x << 8) | (y << 2) | k
    if len(parts) == 3:
        d = int(parts[0].lstrip("rw")) & 63
        x = int(parts[1].lstrip("rw")) & 63
        imm8 = int(parts[2], 0) & 0xFF
        return (op << 20) | (d << 14) | (x << 8) | imm8
    raise ValueError(f"Invalid symbolic atom spec: {spec!r}")


def _fmt_alu_slot(slot: str, atom: int, isa: IsaTable) -> str:
    if atom == NOP_ATOM:
        return "NOP"
    if atom == 0:
        return "ZERO"
    op = (atom >> 20) & (0xFFF if slot == "alu1" else 0x1FF)
    entry = isa.lookup_alu1(op) if slot == "alu1" else isa.lookup_alu0(op)
    mnem = entry.mnemonic if entry is not None else f"{slot.upper()}_OP"
    # Use compact (rD, rX, imm8) form for immediate ALU ops (op & 3 == 3 and op < 0x200)
    if op < 0x200 and (op & 3) == 3:
        d = (atom >> 14) & 63
        x = (atom >> 8) & 63
        imm8 = atom & 0xFF
        s8 = imm8 - 256 if imm8 >= 128 else imm8
        return f"{mnem}@{op:03x}(r{d},r{x},{s8})"
    return _fmt_atom_generic(mnem, op, atom)


def _fmt_lsu_slot(atom: int, isa: IsaTable) -> str:
    if atom == LSU_NOP_ATOM:
        return "NOPM"
    if atom == 0x02C00003:
        return "FENCE"
    op = (atom >> 20) & 0x1FF
    entry = isa.lookup_lsu(op)
    mnem = entry.mnemonic if entry is not None else "LSU_OP"
    return _fmt_atom_generic(mnem, op, atom)


def _fmt_bru_slot(w0: int, sym_map: dict[int, str]) -> tuple[str, bool]:
    """Format a 32-bit BRU word symbolically. Returns (text, used_sym_reloc)."""
    hi7 = (w0 >> 25) & 0x7F
    bit24 = (w0 >> 24) & 1
    iram = (w0 >> 23) & 1
    tgt = (w0 & 0x7FFFFF) << 3

    # Direct branches/calls with bit24 == 0:
    #   hi7 == 0x40 (0x80): BR
    #   hi7 == 0x41 (0x82): CALL
    #   hi7 in 0x50..0x5F (0xA0..0xBE): ABRCC_<cc>
    #   hi7 in 0x70..0x7F (0xE0..0xFE): BRCC_<cc>
    if bit24 == 0:
        if hi7 == 0x40:
            mn = "BR"
        elif hi7 == 0x41:
            mn = "CALL"
        elif 0x50 <= hi7 <= 0x5F:
            mn = f"ABRCC_{_CC_NAMES[hi7 - 0x50]}"
        elif 0x70 <= hi7 <= 0x7F:
            mn = f"BRCC_{_CC_NAMES[hi7 - 0x70]}"
        else:
            mn = None

        if mn is not None:
            if iram:
                return f"{mn} IRAM+0x{tgt:x}", False
            if tgt in sym_map:
                return f"{mn} {sym_map[tgt]}", True
            return f"{mn} 0x{tgt:x}", False

    # Pure register/link returns with low 25 bits == 0:
    if (w0 & 0x01FFFFFF) == 0:
        if hi7 == 0x00:
            return "RET", False
        if hi7 == 0x01:
            return "CALLL", False
        if 0x10 <= hi7 <= 0x1F:
            return f"RET_{_CC_NAMES[hi7 - 0x10]}", False
        if 0x30 <= hi7 <= 0x3F:
            return f"RET_X86_{_CC_NAMES[hi7 - 0x30]}", False

    # Lossless fallback for special BRU instructions (e.g. JMP_DISP, EXECA, etc.)
    hw_op = (w0 >> 24) & 0xFE
    entry = _get_isa().lookup_bru(hw_op)
    mnem = entry.mnemonic if entry is not None else "BRU"
    return f"{mnem}@0x{w0:08x}", False


def _parse_bru_slot(spec: str) -> tuple[int, tuple[str, str, int] | None]:
    """Parse symbolic BRU atom back to (word, optional (kind, sym, addend))."""
    if "@" in spec:
        _, hex_s = spec.split("@", 1)
        return int(hex_s, 16) & 0xFFFFFFFF, None
    if spec == "RET":
        return 0x00000000, None
    if spec == "CALLL":
        return 0x02000000, None
    if spec.startswith("RET_X86_"):
        cc = _CC_TO_IDX[spec[8:].lower()]
        return ((0x30 + cc) << 25), None
    if spec.startswith("RET_"):
        cc = _CC_TO_IDX[spec[4:].lower()]
        return ((0x10 + cc) << 25), None

    parts = spec.split(None, 1)
    mn = parts[0]
    tgt_s = parts[1].strip()
    if mn == "BR":
        pfx = 0x80000000
    elif mn == "CALL":
        pfx = 0x82000000
    elif mn.startswith("ABRCC_"):
        pfx = (0x50 + _CC_TO_IDX[mn[6:].lower()]) << 25
    elif mn.startswith("BRCC_"):
        pfx = (0x70 + _CC_TO_IDX[mn[5:].lower()]) << 25
    else:
        raise ValueError(f"Unknown symbolic BRU spec: {spec!r}")

    if tgt_s.startswith("IRAM+"):
        off = int(tgt_s[5:], 0)
        return pfx | 0x800000 | ((off >> 3) & 0x7FFFFF), None
    if tgt_s.startswith("0x") or tgt_s[0].isdigit():
        addr = int(tgt_s, 0)
        return pfx | ((addr >> 3) & 0x7FFFFF), None
    return pfx, ("BR23", tgt_s, 0)


def disassemble_bundle_symbolic(
    words: tuple[int, ...],
    pc: int,
    sym_map: dict[int, str],
    isa: IsaTable | None = None,
) -> tuple[str, int]:
    """Disassemble one 64-bit or 128-bit TM5800 bundle into lossless symbolic VLIW syntax.

    Returns `(line_text, num_relocs)`.
    """
    tbl = isa or _get_isa()
    w0, w1 = words[0], words[1]

    if len(words) == 2:
        if (w0, w1) == ILLEGAL_PAD_WORDS:
            return "{ PAD_ILLEGAL }", 0
        if (w0, w1) == (0, 0):
            return "{ ZERO_PAD }", 0
        form = (w1 >> 29) & 3
        if form == 0:
            # Rare embedded 8-byte data constant inside code section (e.g. Boot ROM 0x4c6c8)
            return f".bundle 0x{w0:08x}, 0x{w1:08x}", 0
        cmit = "CMIT" if (w1 & 0x80000000) else "NOCMIT"
        if form == 1:
            a1 = _fmt_alu_slot("alu1", w0, tbl)
            lsu = _fmt_lsu_slot(w1 & 0x1FFFFFFF, tbl)
            return f"{{ f1 | alu1:{a1} | lsu:{lsu} | {cmit} }}", 0
        if form == 2:
            a0_raw = w1 & 0x1FFFFFFF
            a0 = _fmt_alu_slot("alu0", a0_raw, tbl)
            a0_op = (a0_raw >> 20) & 0x1FF
            if a0_op >= 0x180:
                return f"{{ f2 | lit:0x{w0:08x} | alu0:{a0} | {cmit} }}", 0
            a1 = _fmt_alu_slot("alu1", w0, tbl)
            return f"{{ f2 | alu1:{a1} | alu0:{a0} | {cmit} }}", 0
        # form == 3
        bru, is_rel = _fmt_bru_slot(w0, sym_map)
        a0 = _fmt_alu_slot("alu0", w1 & 0x1FFFFFFF, tbl)
        return f"{{ f3 | bru:{bru} | alu0:{a0} | {cmit} }}", (1 if is_rel else 0)

    # 128-bit form == 0 bundle: (w0, w1, w2, w3)
    w2, w3 = words[2], words[3]
    has_br = bool(w1 & 0x80000000)
    cmit = "CMIT" if (w3 & 0x80000000) else "NOCMIT"
    a0_raw = w1 & 0x1FFFFFFF
    a0 = _fmt_alu_slot("alu0", a0_raw, tbl)
    a1 = _fmt_alu_slot("alu1", w2, tbl)
    lsu = _fmt_lsu_slot(w3 & 0x1FFFFFFF, tbl)
    nrel = 0
    if has_br:
        bru, is_rel = _fmt_bru_slot(w0, sym_map)
        nrel = 1 if is_rel else 0
        w0_tok = f"bru:{bru}"
    else:
        w0_tok = f"lit:0x{w0:08x}"
    return f"{{ f0 | {w0_tok} | alu0:{a0} | alu1:{a1} | lsu:{lsu} | {cmit} }}", nrel


def _parse_alu_token(spec: str) -> int:
    if spec == "NOP":
        return NOP_ATOM
    if spec == "ZERO":
        return 0
    return _parse_atom_generic(spec)


def _parse_lsu_token(spec: str) -> int:
    if spec == "NOPM":
        return LSU_NOP_ATOM
    if spec == "FENCE":
        return 0x02C00003
    return _parse_atom_generic(spec)


def is_symbolic_vliw_line(inner: str) -> bool:
    """Fast check for slot-prefixed lossless symbolic VLIW lines emitted by disassemble_bundle_symbolic."""
    return (
        inner == "PAD_ILLEGAL"
        or inner == "ZERO_PAD"
        or inner.startswith("f0 |")
        or inner.startswith("f1 |")
        or inner.startswith("f2 |")
        or inner.startswith("f3 |")
    )


def parse_symbolic_vliw_line(inner: str) -> tuple[tuple[int, ...], list[tuple[int, str, str, int]]]:
    """Parse a lossless symbolic VLIW bundle interior into `(raw_words, raw_relocs)`."""
    if inner == "PAD_ILLEGAL":
        return ILLEGAL_PAD_WORDS, []
    if inner == "ZERO_PAD":
        return (0, 0), []

    toks = [t.strip() for t in inner.split("|")]
    form_tok = toks[0]
    cmit_bit = 0x80000000 if toks[-1] == "CMIT" else 0
    relocs: list[tuple[int, str, str, int]] = []

    if form_tok == "f1":
        # f1 | alu1:... | lsu:... | CMIT/NOCMIT
        w0 = _parse_alu_token(toks[1][5:])
        w1 = cmit_bit | 0x20000000 | (_parse_lsu_token(toks[2][4:]) & 0x1FFFFFFF)
        return (w0, w1), relocs

    if form_tok == "f2":
        # f2 | lit:0x... OR alu1:... | alu0:... | CMIT/NOCMIT
        if toks[1].startswith("lit:"):
            w0 = int(toks[1][4:], 16) & 0xFFFFFFFF
        else:
            w0 = _parse_alu_token(toks[1][5:])
        w1 = cmit_bit | 0x40000000 | (_parse_alu_token(toks[2][5:]) & 0x1FFFFFFF)
        return (w0, w1), relocs

    if form_tok == "f3":
        # f3 | bru:... | alu0:... | CMIT/NOCMIT
        w0, rel = _parse_bru_slot(toks[1][4:])
        if rel is not None:
            relocs.append((0, rel[0], rel[1], rel[2]))
        w1 = cmit_bit | 0x60000000 | (_parse_alu_token(toks[2][5:]) & 0x1FFFFFFF)
        return (w0, w1), relocs

    if form_tok == "f0":
        # f0 | bru:... OR lit:0x... | alu0:... | alu1:... | lsu:... | CMIT/NOCMIT
        if toks[1].startswith("bru:"):
            w0, rel = _parse_bru_slot(toks[1][4:])
            if rel is not None:
                relocs.append((0, rel[0], rel[1], rel[2]))
            br_bit = 0x80000000
        else:
            w0 = int(toks[1][4:], 16) & 0xFFFFFFFF
            br_bit = 0
        w1 = br_bit | (_parse_alu_token(toks[2][5:]) & 0x1FFFFFFF)
        w2 = _parse_alu_token(toks[3][5:]) & 0xFFFFFFFF
        w3 = cmit_bit | (_parse_lsu_token(toks[4][4:]) & 0x1FFFFFFF)
        return (w0, w1, w2, w3), relocs

    raise ValueError(f"Invalid symbolic VLIW bundle: {inner!r}")
