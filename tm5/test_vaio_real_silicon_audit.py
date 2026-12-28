#!/usr/bin/env python3
"""Offline real-silicon audit tests for VAIO TM5800 warm-reset ladder, Stage-1, and Stage-2 RV32 CMS.

Implements the strict emitted-atom and Bank-0 invariant checks identified during the
real-silicon audit so QEMU-only selector aliases (x=0, d=8), malformed FLUSHC atoms,
missing FENCE barriers, and Pass-2 / hook-placement regressions are caught locally
before touching physical hardware.
"""

from __future__ import annotations

import hashlib
import os
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cms_mod_loader  # noqa: E402
import rv32_stage2_cms  # noqa: E402
import tm5  # noqa: E402
import tm5_boot  # noqa: E402
import vaio_warm_boot  # noqa: E402

EVIDENCE_DIR = Path(
    os.environ.get(
        "VAIO_EVIDENCE_DIR",
        "/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213",
    )
)
EXPECTED_BANK0_SHA256 = "e4c31dba69a994446e15495e503b8632f9101c77fa0d4fd23aed2adb317db74a"


ALU1_ONLY_OPS = frozenset((0x048, 0x050, 0x058, 0x088, 0x08B, 0x090, 0x093, 0x098, 0x09B, 0x0AB))
NATIVE_FLAG_OPS = frozenset((0x150, 0x153, 0x160, 0x163, 0x170, 0x173, 0x178, 0x17B, 0x1E3, 0x1F3))
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tools.cms_lift import isa as cms_isa  # noqa: E402
_CACHED_ISA_TABLE = None


def _get_isa_table():
    global _CACHED_ISA_TABLE
    if _CACHED_ISA_TABLE is None:
        _CACHED_ISA_TABLE = cms_isa.load_isa_table()
    return _CACHED_ISA_TABLE


# What an FPU/MMX register holds after each ALU1 operation (without the |4 update-FPSR bit).  FE2S/FE2D
# results stay in extended form on silicon: only FST (0x084) packs them, FIST (0x08C) and FIST.local
# (0x08F) store the raw mantissa (quirks doc 2.6; FMOVE.S/.D wrote 1.0 as 8000000000000000 on the VAIO).
_FP_RESULT = {
    **dict.fromkeys((0x320, 0x328, 0x340, 0x348, 0x350, 0x360, 0x3E8, 0x3A0, 0x3A8, 0x3B0), "extended"),
    0x398: "single",
    0x3B8: "double",
    **dict.fromkeys((0x380, 0x388, 0x390, 0x3C0, 0x3C8, 0x3D0), "integer"),
}


class FpFormatAudit:
    """Follows the register formats along fall-through code; forgets them at calls and behind branches."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.fmt: dict[int, str] = {}
        self.checked = 0

    def step(self, off: int, alu1: int | None, lsu: int | None, bru: int | None) -> None:
        loaded: tuple[int, str] | None = None
        if lsu is not None:                     # (the store reads the register before this molecule's ALU1)
            atom = lsu & 0x1FFFFFFF
            op, d, x, k = atom >> 20, (atom >> 14) & 63, (atom >> 8) & 63, atom & 3
            have = self.fmt.get(x)
            if op in (0x084, 0x08C, 0x08F) and have is not None:
                if op == 0x08F and have == "extended":
                    # Intentional raw 64-bit mantissa extraction from ext80 into on-chip local5[8..9] (Quirk 2.6)
                    self.checked += 1
                else:
                    want = {2: "single", 3: "double"}.get(k) if op == 0x084 else "integer"
                    assert have == want, (
                        f"{self.name}+0x{off:x}: op=0x{op:03x} k={k} stores w{x}, which holds {have} format "
                        f"(lsu=0x{lsu:08x}); FE2S needs FST k=2 and FE2D FST k=3, FIST stores the raw mantissa"
                    )
                    self.checked += 1
            elif op == 0x080:
                loaded = d, "extended"
            elif op in (0x088, 0x08A):
                loaded = d, "integer"
            elif op == 0x090:
                loaded = d, "extended"
        if loaded:
            self.fmt[loaded[0]] = loaded[1]
        if alu1 is not None:
            op1, d1 = alu1 >> 20, (alu1 >> 14) & 63
            if op1 & ~4 in _FP_RESULT:
                self.fmt[d1] = _FP_RESULT[op1 & ~4]
            elif op1 in (0x860, 0x868):
                self.fmt[d1] = "integer"
            elif op1 >= 0x800:                  # (other MMX operations)
                self.fmt.pop(d1, None)
        # RET/CALL_LINK (form 0/1), BR/CALL (form 4): what follows is another path, or runs after a callee
        if bru is not None and (bru >> 29) & 7 not in (5, 6):
            self.fmt.clear()


def audit_tm5_blob(
    name: str,
    blob: bytes,
    *,
    allow_vga_sel: tuple[int, ...] = (25,),
    base: int | None = None,
    verify_isa_128: bool = True,
) -> dict[str, int]:
    """Audit every 64-bit and 128-bit TM5800 molecule against real CMS 4.3.0#7 encodings."""
    assert len(blob) % 8 == 0, f"{name}: length {len(blob)} not 8-byte aligned"
    stats = {
        "molecules": 0,
        "molecules_64": 0,
        "molecules_128": 0,
        "atoms": 0,
        "flushc": 0,
        "fence": 0,
        "ld_cms": 0,
        "ld_phys": 0,
        "ld_guest_va": 0,
        "ld_mmio": 0,
        "ld_local6": 0,
        "in8": 0,
        "st_cms": 0,
        "st_phys": 0,
        "st_guest_va": 0,
        "st_vga": 0,
        "st_local6": 0,
        "out8": 0,
        "calls": 0,
        "imuls": 0,
        "imulus": 0,
        "fild": 0,
        "fist": 0,
        "local_st": 0,
        "local_ld": 0,
        "div_step": 0,
        "fbarr": 0,
    }
    flush_pending = False
    call_targets: set[int] = set()
    st_cms_dist = 999
    isa_table = _get_isa_table() if verify_isa_128 else None
    fp = FpFormatAudit(name)

    def _audit_lsu(off: int, lsu_word: int) -> None:
        nonlocal flush_pending, st_cms_dist
        atom = lsu_word & 0x1FFFFFFF
        if atom == tm5.LSU_NOP:
            return
        stats["atoms"] += 1
        op = (atom >> 20) & 0x1FF
        d = (atom >> 14) & 63
        x = (atom >> 8) & 63
        k = atom & 3
        if op == 0x024:
            assert (d, x, k) == (12, 0, 3), (
                f"{name}+0x{off:x}: invalid FLUSHC (d={d}, x={x}, k={k}, lsu=0x{lsu_word:08x}); "
                "real TM5800 requires d=12, x=0, k=3"
            )
            stats["flushc"] += 1
            flush_pending = True
        elif atom == 0x02C00003:
            stats["fence"] += 1
            flush_pending = False
            st_cms_dist = 999
        elif op in (0x040, 0x050, 0x058):
            if op == 0x050 and x == 20:
                if base is not None and name.startswith("STAGE2"):
                    assert st_cms_dist >= 3, (
                        f"{name}+0x{off:x}: native #p95 ld32_cms only {st_cms_dist} molecule(s) "
                        "after st32_cms (Rule 9: real TM5800 requires >=2 intervening molecules)"
                    )
                stats["ld_cms"] += 1
            elif op in (0x040, 0x050) and x == 16 and k in (1, 2, 3):
                stats["ld_phys"] += 1  # (0x40, x=16) or CMIT=0 LDR (0x50, x=16, k=3; stock 0x117218/0x117598)
            elif op == 0x040 and x in (32, 48) and k in (1, 2, 3):
                assert x == 48 or (lsu_word & 0x80000000) == 0, (
                    f"{name}+0x{off:x}: speculative ld_guest_va (x=32) with CMIT=1 (0/37 in stock CMS 4.3.0#7; use x=48!)"
                )
                stats["ld_guest_va"] += 1  # TM5800 HW-TLB guest VA load (CMS 4.3.0#7: x=48 for CMIT=1)
            elif op == 0x040 and x == 17 and k in (1, 2, 3):
                stats["ld_mmio"] += 1
            elif op == 0x040 and x == 18 and k == 1:
                stats["in8"] += 1
            elif op in (0x050, 0x058) and x == 18 and k in (2, 3):
                stats["in8"] += 1  # stock CMS 4.3.0#7 paired 16/32-bit #io IN (0x097960/68, 0x15db08/10)
            else:
                raise AssertionError(
                    f"{name}+0x{off:x}: non-silicon load op=0x{op:03x} x={x} k={k} (lsu=0x{lsu_word:08x}); "
                    "real CMS 4.3.0#7 uses (0x50, x=20) for #p95, (0x40, x=16) for #x86 phys, (0x40, x=32) for HW-TLB VA, and (0x40, x=17) for #86a MMIO"
                )
        elif op == 0x008:
            assert x == 48 and k == 1, (
                f"{name}+0x{off:x}: unexpected PROBE op=0x008 x={x} k={k} (lsu=0x{lsu_word:08x})"
            )
            stats["ld_local6"] += 1
        elif op == 0x043:
            imm8 = atom & 0xFF
            if x == 5 and imm8 in (0xC1, 0xC2):
                stats["local_ld"] += 1  # stock CMS 4.3.0#7 vec1 scratchpad (0x11b0c8..0x11b0d0)
            else:
                assert x == 6 and imm8 in (0x02, 0x08, 0x1B, 0x22, 0x59), (
                    f"{name}+0x{off:x}: unexpected local load op=0x043 x={x} imm=0x{imm8:02x} (lsu=0x{lsu_word:08x})"
                )
                stats["ld_local6"] += 1
        elif op == 0x047:
            imm8 = atom & 0xFF
            if (d == 29 and imm8 in (8, 9)) or (d == 13 and imm8 in (0xC1, 0xC2)):
                stats["local_st"] += 1
            elif d == 14 and imm8 in (0x02, 0x0B, 0x10, 0x13, 0x18, 0x1B, 0x20, 0x40, 0x48, 0x50, 0x59):
                stats["st_local6"] += 1
            else:
                raise AssertionError(
                    f"{name}+0x{off:x}: unexpected local store op=0x047 d={d} imm=0x{imm8:02x} (lsu=0x{lsu_word:08x})"
                )
        elif op == 0x053:
            assert x == 21 and (atom & 0xFF) in (8, 9), (
                f"{name}+0x{off:x}: invalid LDR.local (x={x}, slot={atom & 0xFF}, lsu=0x{lsu_word:08x}); "
                "stock CMS 4.3.0#7 uses x=21, local5[8..9]"
            )
            stats["local_ld"] += 1
        elif op == 0x08A:
            assert x == 21 and d < 32 and (atom & 0xFF) in (8, 9), (
                f"{name}+0x{off:x}: invalid FILD.local.64 (d={d}, x={x}, slot={atom & 0xFF}, lsu=0x{lsu_word:08x})"
            )
            stats["fild"] += 1
        elif op == 0x08F:
            assert d == 29 and x < 32 and (atom & 0xFF) == 8, (
                f"{name}+0x{off:x}: invalid FIST.local.64 (d={d}, x={x}, slot={atom & 0xFF}, lsu=0x{lsu_word:08x})"
            )
            stats["fist"] += 1
        elif op in (0x080, 0x088, 0x0B0, 0x0B8):  # FP LSU loads: FLD, FILD, FLDSR, FLDCR
            assert x in (4, 20), (
                f"{name}+0x{off:x}: non-silicon FP load op=0x{op:03x} x={x} k={k} (lsu=0x{lsu_word:08x}); "
                "real CMS 4.3.0#7 uses x=4/20 for #p95 CMS RAM FP loads"
            )
            if base is not None and name.startswith("STAGE2"):
                assert st_cms_dist >= 3, (
                    f"{name}+0x{off:x}: native #p95 FP load op=0x{op:03x} only {st_cms_dist} molecule(s) "
                    "after CMS store (Rule 9: real TM5800 requires >=2 intervening molecules)"
                )
            stats["ld_cms"] += 1
        elif op in (0x084, 0x08C, 0x0B4, 0x0BC):  # FP LSU stores: FST, FIST, FSTSR, FSTCR
            assert d in (12, 28), (
                f"{name}+0x{off:x}: non-silicon FP store op=0x{op:03x} d={d} k={k} (lsu=0x{lsu_word:08x}); "
                "real CMS 4.3.0#7 uses d=12/28 for #p95 CMS RAM FP stores"
            )
            stats["st_cms"] += 1
            st_cms_dist = 0
        elif op in (0x044, 0x054, 0x05C):
            if d in (12, 28):
                stats["st_cms"] += 1
                st_cms_dist = 0
            elif d == 24:
                stats["st_phys"] += 1
            elif d in allow_vga_sel:
                stats["st_vga"] += 1
            elif d == 10 and k in (1, 2, 3):
                stats["out8"] += 1
            elif d in (40, 56):
                if name.startswith("STAGE2") or name.startswith("JIT"):
                    assert d == 56 or (lsu_word & 0x80000000) == 0, (
                        f"{name}+0x{off:x}: speculative st_guest_va (d=40) with CMIT=1 (0/73 in stock CMS 4.3.0#7; use d=56!)"
                    )
                stats["st_guest_va"] += 1  # guest linear store (Stage-1 mailbox / HW-TLB VA d=56 for CMIT=1)
            else:
                raise AssertionError(
                    f"{name}+0x{off:x}: non-silicon store op=0x{op:03x} d={d} k={k} (lsu=0x{lsu_word:08x}); "
                    "real CMS 4.3.0#7 forbids d=8 alias and uses d=12 (#p95), d=24 (#x86), d=25 (#86a VGA)"
                )

    def _audit_alu0(off: int, w1: int) -> None:
        atom0 = w1 & 0x1FFFFFFF
        if atom0 == tm5.NOP:
            return
        stats["atoms"] += 1
        op0 = (atom0 >> 20) & 0x1FF
        assert op0 not in ALU1_ONLY_OPS and op0 != 0x097, (
            f"{name}+0x{off:x}: ALU1-only op 0x{op0:03x} emitted in ALU0 slot (w1=0x{w1:08x}); "
            "real TM5800 barrel shifter and shladd exist strictly in ALU1 (w0/w2)"
        )
        assert not (0x200 <= op0 < 0x400), (
            f"{name}+0x{off:x}: FPU op 0x{op0:03x} emitted in ALU0 slot (w1=0x{w1:08x}); "
            "real TM5800 FPU exists strictly in ALU1 (w0/w2)"
        )
        if op0 == 0x0C8:
            # Real TM5800 silicon: ALU0 EXT8 (0x0C8) supports zext8 (x=63) and sext8 (x==y), NEVER sext16 (y==0)!
            x0, y0 = (atom0 >> 8) & 63, (atom0 >> 2) & 63
            assert x0 == 63 or x0 == y0, (
                f"{name}+0x{off:x}: ALU0 EXT8 0x0C8 with x={x0} y={y0} (0 sites in stock CMS 4.3.0#7; "
                "use ALU0 for zext8 x=63 / sext8 x==y, and ALU1 SEXT for sext16 y=0)"
            )

    def _audit_alu1(off: int, alu1_word: int, alu0_word: int | None = None, *, is_form0: bool = False) -> None:
        if alu1_word != tm5.NOP:
            stats["atoms"] += 1
            op1 = (alu1_word >> 20) & 0xFFF
            if op1 in (0x860, 0x868):
                assert not is_form0, (
                    f"{name}+0x{off:x}: IMULS/IMULUS (0x{op1:03x}) forbidden in 128-bit form=0 "
                    "(0/130 in stock CMS 4.3.0#7; must use 64-bit)"
                )
                wd, wx, wy, wk = (alu1_word >> 14) & 63, (alu1_word >> 8) & 63, (alu1_word >> 2) & 63, alu1_word & 3
                assert wk == 3 and wd < 32 and wx < 32 and wy < 32, (
                    f"{name}+0x{off:x}: invalid MMX IMUL (op=0x{op1:03x} d={wd} x={wx} y={wy} k={wk})"
                )
                stats["imuls" if op1 == 0x860 else "imulus"] += 1
            elif alu1_word == 0x30B0000E:
                assert not is_form0, (
                    f"{name}+0x{off:x}: FBARR forbidden in 128-bit form=0 (0/25 in stock CMS 4.3.0#7)"
                )
                stats["fbarr"] += 1
            elif (alu1_word >> 20) == 0x068:
                assert not is_form0, (
                    f"{name}+0x{off:x}: SHLD divide-step forbidden in 128-bit form=0 (0/552 in stock CMS 4.3.0#7)"
                )
            elif op1 == 0x0C8:
                # Real TM5800 silicon: ALU1 SEXT (0x0C8) does NOT support zext8 (x=63)!
                # 0/130 sites in stock CMS 4.3.0#7; zext8 MUST use ALU0 EXT8 (413 sites)!
                x1, y1 = (alu1_word >> 8) & 63, (alu1_word >> 2) & 63
                assert x1 != 63, (
                    f"{name}+0x{off:x}: ALU1 SEXT 0x0C8 with x=63 (zext8) forbidden on real TM5800 silicon "
                    "(0/130 in stock CMS 4.3.0#7; emit EXT8 in ALU0 instead!)"
                )
        if alu0_word is not None:
            op0 = (alu0_word >> 20) & 0x1FF
            if op0 == 0x0D7:
                assert not is_form0, (
                    f"{name}+0x{off:x}: CATNE20 divide-step forbidden in 128-bit form=0 (0/552 in stock CMS 4.3.0#7)"
                )
                assert (alu1_word >> 20) == 0x068 and (alu1_word & 3) == 3 and (alu0_word & 0xFF) == 1, (
                    f"{name}+0x{off:x}: malformed SHLD|CATNE20 divide-step pair (alu1=0x{alu1_word:08x}, alu0=0x{alu0_word:08x})"
                )
                stats["div_step"] += 1
            # Stock CMS 4.3.0#7 audit: NEVER pack two same-domain integer flag writers in one molecule (0 vs E=166.2)
            if (
                alu1_word != tm5.NOP
                and ((alu1_word >> 29) & 7) == 0
                and ((alu1_word >> 20) & 0x1FF) in NATIVE_FLAG_OPS
                and (alu0_word & 0x1FFFFFFF) != tm5.NOP
                and op0 in NATIVE_FLAG_OPS
            ):
                raise AssertionError(
                    f"{name}+0x{off:x}: two integer flag writers in one molecule "
                    f"(alu0=0x{alu0_word:08x}, alu1=0x{alu1_word:08x})"
                )

    def _audit_bru(off: int, bru_word: int, *, is_form0: bool = False) -> None:
        stats["atoms"] += 1
        if is_form0 and ((bru_word >> 29) & 7) == 6:
            raise AssertionError(
                f"{name}+0x{off:x}: FBRCC forbidden in 128-bit form=0 (0/85 in stock CMS 4.3.0#7; bru=0x{bru_word:08x})"
            )
        if (bru_word & 0xFE000000) == 0x82000000:
            stats["calls"] += 1
            if base is not None:
                tgt = (bru_word & 0x7FFFFF) << 3
                if base <= tgt < base + len(blob):
                    call_targets.add(tgt)
    off = 0
    while off < len(blob):
        w0, w1 = struct.unpack_from("<II", blob, off)
        form = (w1 >> 29) & 3
        stats["molecules"] += 1
        st_cms_dist += 1
        if form == 0:
            # 128-bit 4-wide molecule (stock CMS 4.3.0#7: 100% 16-byte aligned, w3[30:29]==00)
            addr = (base + off) if base is not None else off
            assert (addr & 15) == 0, (
                f"{name}+0x{off:x} (0x{addr:08x}): 128-bit form=0 molecule must be 16-byte aligned "
                f"(w0=0x{w0:08x}, w1=0x{w1:08x})"
            )
            assert off + 16 <= len(blob), f"{name}+0x{off:x}: truncated 128-bit molecule"
            w2, w3 = struct.unpack_from("<II", blob, off + 8)
            assert (w3 & 0x60000000) == 0, (
                f"{name}+0x{off:x}: 128-bit form=0 molecule has non-zero w3[30:29] (w3=0x{w3:08x})"
            )
            stats["molecules_128"] += 1
            if w1 & 0x80000000:
                _audit_bru(off, w0, is_form0=True)
            _audit_alu0(off, w1)
            _audit_alu1(off, w2, alu0_word=w1, is_form0=True)
            _audit_lsu(off, w3)
            fp.step(off, w2, w3, w0 if w1 & 0x80000000 else None)
            # Cross-verify clean decode in BOTH tm5.py and tools/cms_lift/isa.py!
            words4 = (w0, w1, w2, w3)
            dec_tm5 = tm5.decode(words4)
            assert len(dec_tm5.words) == 4
            if isa_table is not None:
                dec_isa = cms_isa.decode_bundle(words4, pc=addr, isa=isa_table)
                assert dec_isa.size == 16 and dec_isa.form == 0
            off += 16
        else:
            stats["molecules_64"] += 1
            if form == 1:  # ALU1 + LSU
                _audit_alu1(off, w0)
                _audit_lsu(off, w1)
                fp.step(off, w0, w1, None)
            elif form == 2:  # ALU1/LIT + ALU0
                _audit_alu0(off, w1)
                b2 = tm5.decode((w0, w1))
                if b2.literal is None:
                    _audit_alu1(off, w0, alu0_word=w1)
                    fp.step(off, w0, None, None)
            else:  # form == 3: BRU + ALU0
                _audit_bru(off, w0)
                _audit_alu0(off, w1)
                fp.step(off, None, None, w0)
            off += 8
    stats["fp_stores"] = fp.checked
    assert not flush_pending, f"{name}: emitted FLUSHC without a following FENCE (0x02C00003)"
    if base is not None:
        # Real-silicon Rule 8: never execute MFLR at molecule 0 of a direct CALL target
        # (0/779 call targets in stock CMS 4.3.0#7 place MFLR at molecule 0; min distance is 1).
        for tgt in sorted(call_targets):
            toff = tgt - base
            tw0, tw1 = struct.unpack_from("<II", blob, toff)
            tform = (tw1 >> 29) & 3
            if tform == 0:
                tw2, _ = struct.unpack_from("<II", blob, toff + 8)
                alu1_w = tw2
            elif tform in (1, 2):
                alu1_w = tw0
            else:
                alu1_w = tm5.NOP
            assert (alu1_w & 0xFFC0FFFF) != 0x46003A03, (
                f"{name}+0x{toff:x} (0x{tgt:08x}): CALL target begins immediately with MFLR "
                f"(alu1=0x{alu1_w:08x}); TM5800 requires >=1 molecule after CALL before MFLR"
            )
    return stats


class VaioRealSiliconAuditTests(unittest.TestCase):
    def test_fp_store_formats(self) -> None:
        """An FE2S/FE2D result may only be stored by FST of the same size, an integer result only by FIST."""
        from cms_mod_loader import TM5Asm

        def code(conv: str, store: str, between: str = "") -> bytes:
            a = TM5Asm()
            getattr(a, conv)(1, 0)
            if between:
                a.br(between)
                a.label(between)
            getattr(a, store)(40, 1)
            return a.finalize(0x400000)[0]

        good = (("fe2s", "fst32_cms"), ("fe2d", "fst64_cms"), ("fe2x", "fist64_cms"), ("fe2l", "fist32_cms"))
        for conv, _ in good + (("fsqrt", ""),):
            for store in ("fst32_cms", "fst64_cms", "fist32_cms", "fist64_cms"):
                with self.subTest(conv=conv, store=store):
                    blob = code(conv, store)
                    if (conv, store) in good or conv in ("fe2x", "fe2l") and store.startswith("fist"):
                        self.assertEqual(audit_tm5_blob("FP", blob)["fp_stores"], 1)
                    else:
                        with self.assertRaisesRegex(AssertionError, "stores w1, which holds"):
                            audit_tm5_blob("FP", blob)
                        self.assertEqual(audit_tm5_blob("FP", code(conv, store, "l"))["fp_stores"], 0)

    def test_v24_stage1_bypass_and_rv32_shim_atom_audit(self) -> None:
        p1, hi, s4 = vaio_warm_boot.build_vliw_hello_payload()
        self.assertEqual(len(p1), 8, "P1 stub @ 0x057070 must be 8 bytes (BR P1_body)")
        self.assertLessEqual(len(hi), 0x1000)
        self.assertEqual(len(s4), 64)

        for name, blob in (
            ("P1_STUB", p1),
            ("P1_BODY", hi[0x000:0x200]),
            ("P2", hi[0x200:0x400]),
            ("S1_HOOK", hi[0x400:0x4C8]),
        ):
            st = audit_tm5_blob(name, blob)
            self.assertEqual(st["out8"], 0, f"{name} must not emit speculative Bank-0 I/O")
            if name != "P1_STUB":
                self.assertGreaterEqual(st["fence"], 1, f"{name} must fence")
            if name == "P1_BODY":
                self.assertEqual(st["flushc"], 2, "P1_body must FLUSHC both 32B halves of 0x050080")
            if name == "P2":
                self.assertEqual(st["flushc"], 8, "P2 must flush all 4 64B lines (0x50080/0x500c0/0x50100/0x50140)")
            if name == "S1_HOOK":
                self.assertEqual(st["flushc"], 3, "S1_HOOK must FLUSHC all 3 modified 32B CMS data lines")

        shim = vaio_warm_boot.build_rv32_entry_shim(entry_pc=0x80200000, fdt_pa=0x80300000)
        st_shim = audit_tm5_blob("RV32_SHIM", shim)
        self.assertGreaterEqual(st_shim["flushc"], 1)
        self.assertGreaterEqual(st_shim["fence"], 1)

    def test_stage1_and_stage2_real_silicon_selector_audit(self) -> None:
        stage1_code, _ = cms_mod_loader.build_stage1_code()
        st1 = audit_tm5_blob("STAGE1", stage1_code, base=cms_mod_loader.STAGE1_CODE_BASE)
        self.assertGreater(st1["ld_phys"], 0)
        self.assertGreater(st1["flushc"], 0)
        self.assertGreater(st1["fence"], 0)

        stage2_code, _ = rv32_stage2_cms.build_rv32_stage2(rv32_stage2_cms.STAGE2_CODE_BASE)
        st2 = audit_tm5_blob("STAGE2", stage2_code, allow_vga_sel=(25,), base=rv32_stage2_cms.STAGE2_CODE_BASE)
        self.assertGreater(st2["ld_phys"], 0)
        self.assertGreater(st2["st_phys"], 0)
        self.assertGreaterEqual(st2["imuls"], 1)
        self.assertGreaterEqual(st2["imulus"], 1)
        self.assertEqual(st2["div_step"], 40, "Stage-2 hw_div must emit 32-step + 8-step SHLD|CATNE20 chains")
        self.assertEqual(st2["fbarr"], 2)
        self.assertEqual(
            st2["st_vga"],
            5,
            "Stage-2 must use d=25 (#86a) at both VGA text sites and all three FB VRAM (8/16/32-bit) write sites",
        )

        stage2_jit_code, _ = rv32_stage2_cms.build_rv32_stage2(
            rv32_stage2_cms.STAGE2_CODE_BASE,
            i8042_fifo=True,
            hw_reboot=True,
            enable_jit=True,
        )
        st2j = audit_tm5_blob("STAGE2_JIT", stage2_jit_code, allow_vga_sel=(25,), base=rv32_stage2_cms.STAGE2_CODE_BASE)
        self.assertGreater(st2j["ld_phys"], 0)
        self.assertGreater(st2j["st_phys"], 0)
        self.assertGreater(st2j["flushc"], 0)
        self.assertGreater(st2j["fence"], 0)
        self.assertEqual(st2j["st_vga"], 5)

        stage2_jit_hwtlb_code, _ = rv32_stage2_cms.build_rv32_stage2(
            rv32_stage2_cms.STAGE2_CODE_BASE,
            i8042_fifo=True,
            hw_reboot=True,
            enable_jit=True,
            enable_hw_tlb=True,
        )
        st2h = audit_tm5_blob(
            "STAGE2_JIT_HWTLB",
            stage2_jit_hwtlb_code,
            allow_vga_sel=(25,),
            base=rv32_stage2_cms.STAGE2_CODE_BASE,
        )
        self.assertGreater(st2h["ld_phys"], 0)
        self.assertGreater(st2h["st_phys"], 0)
        self.assertGreater(st2h["st_local6"], 0, "HW-TLB Stage-2 must emit local6 TLB/IRAM control writes")
        self.assertGreater(st2h["flushc"], 0)
        self.assertGreater(st2h["fence"], 0)
        self.assertEqual(st2h["st_vga"], 5)

        stage2_pci_code, _ = rv32_stage2_cms.build_rv32_stage2(
            rv32_stage2_cms.STAGE2_CODE_BASE,
            i8042_fifo=True,
            hw_reboot=True,
            enable_jit=True,
            ram_guest_base=0x00100000,
            ram_size=106 << 20,
            fb_shadow=True,
            fb_shadow_base=0x06B00000,
            fb_shadow_size=0x00300000,
            pci_passthru=True,
        )
        st2p = audit_tm5_blob("STAGE2_JIT_PCI", stage2_pci_code, allow_vga_sel=(25,), base=rv32_stage2_cms.STAGE2_CODE_BASE)
        self.assertEqual(st2p["ld_mmio"], 3, "Stage-2 PCI passthru must emit 8/16/32-bit #86a MMIO loads (x=17)")
        self.assertEqual(st2p["st_vga"], 8, "Stage-2 PCI passthru must emit d=25 (#86a) stores for VGA + FB + direct PCI MMIO")
        # Real ALi M7101 PM1_CNT (0x8004, PM_BASE+4) must appear in both MMIO read & write paths
        # (Sony FADT 0x8086 is an SMM trap via 00:11.0:0xA8=0x8085 that floats 0xFFFF under s49=0).
        self.assertGreaterEqual(
            stage2_pci_code.count(struct.pack("<I", 0x8004)),
            2,
            "Stage-2 PCI ACPI bridge must map real ALi M7101 PM1_CNT port 0x8004 for read & write",
        )
        self.assertIn(
            struct.pack("<I", 0x0001FF10),
            stage2_pci_code,
            "Stage-2 PCI ACPI bridge must expose x86 acpi_diag[1] (0x0001FF10) at +0x20",
        )

        stage2_pci_hw_code, _ = rv32_stage2_cms.build_rv32_stage2(
            rv32_stage2_cms.STAGE2_CODE_BASE,
            i8042_fifo=True,
            hw_reboot=True,
            enable_jit=True,
            enable_hw_tlb=True,
            ram_guest_base=0x00100000,
            ram_size=109 << 20,
            fb_shadow=False,
            pci_passthru=True,
            hw_tsc_time=True,
        )
        st2ph = audit_tm5_blob(
            "STAGE2_JIT_PCI_HWTLB_HWTSC",
            stage2_pci_hw_code,
            allow_vga_sel=(25,),
            base=rv32_stage2_cms.STAGE2_CODE_BASE,
        )
        self.assertEqual(st2ph["ld_mmio"], 3)
        self.assertEqual(st2ph["st_vga"], 5, "fb_shadow=False omits 3 shadow-mirror sites, leaving 2 VGA + 3 direct PCI MMIO")
        self.assertGreater(st2ph["st_local6"], 0)
        self.assertGreaterEqual(st2p["in8"], 6, "Stage-2 PCI passthru must include Slave 8259A IRR in8 polls")

    def test_loader_c_pass2_and_reset_invariants(self) -> None:
        src = (Path(__file__).resolve().parent / "vaio_warm_loader.c").read_text(encoding="utf-8")
        pos_readback = src.index("if (mode == 4 || mode == 6)")
        pos_shrink = src.index("pci_write16(0, 0, 0, 0x4C, 0x0080)")
        self.assertLess(pos_readback, pos_shrink, "Pass 2 mode=readback MUST dispatch before 0x4C shrink!")
        self.assertIn("20020207 23:55 ZERO-FLASH fib(20) = 6765!", src)
        self.assertIn("arm_ali_m7101_watchdog(0x5EU)", src)
        self.assertIn("arm_ali_m7101_watchdog(0x42U)", src)
        # The configured Stage-2 watchdog is first armed to catch loader hangs, then reloaded
        # after wbinvd immediately before WRMSR so slow framebuffer/audio/NTFS work cannot eat
        # the Stage-2 deadline window.
        runtime_arm = "arm_ali_m7101_watchdog((uint8_t)RV32_WDT_REGCC);"
        first = src.index(runtime_arm)
        radeon = src.index("radeon_m6_set_1280x600_xrgb8888();", first)
        reload_arm = src.index(runtime_arm, radeon)
        wbinvd = src.rindex("wbinvd();", 0, reload_arm)
        wrmsr = src.index("wrmsr_ret(0x8086C0DFU", reload_arm)
        self.assertLess(first, radeon)
        self.assertLess(radeon, wbinvd)
        self.assertLess(wbinvd, reload_arm)
        self.assertLess(reload_arm, wrmsr)

    def test_bank0_stock_bundles_and_stage1_to_stage4_and_p5_in_tm5(self) -> None:
        bank0_path = EVIDENCE_DIR / "transmeta-flash-bank0-run1-20261213.bin"
        if not bank0_path.exists():
            self.skipTest(f"VAIO flash dump not present at {bank0_path}")

        bank0 = bank0_path.read_bytes()
        self.assertEqual(hashlib.sha256(bank0).hexdigest(), EXPECTED_BANK0_SHA256)

        expected_stock = {
            0x071BF4: (0x8000A0DE, 0x94B00000, 0x70000003, 0x83B00600),
            0x07285C: (0x8000A340, 0xF4B00000),
            0x074248: (0x8000A448, 0x94B00000, 0x138A41FF, 0x843A0601),
            0x0747D8: (0x00000000, 0x938A5DFF, 0x138A9AFF, 0x82C00003),
        }
        for off, words in expected_stock.items():
            self.assertEqual(struct.unpack_from(f"<{len(words)}I", bank0, off), words)

        flash = b"".join((EVIDENCE_DIR / f"transmeta-flash-bank{i}-run1-20261213.bin").read_bytes() for i in range(3))
        p1, hi, s4 = vaio_warm_boot.build_vliw_hello_payload()
        p2_va = vaio_warm_boot.WARM_HI_LADDER_VA + 0x200
        exp_hook = hi[0x400:0x4C8]

        # TRUE end-to-end Bank-0 reset -> P1 (0x057070/0x030200) -> P2 (0x030400) -> 0x0500B0 -> Stage 4 (0x052240)
        # for BOTH selector=0 and selector=1! Verifies ZERO premature triggers and ZERO code fetch from 0x00500000!
        for sel in (0, 1):
            ram = bytearray(0xF00000)
            struct.pack_into("<6I", ram, 0x400, 0xCE4907ED, 0x4F3ECA44, 0x6D446F31, 0x12EB5B6D, 1, 0x057070)
            ram[0x057070 : 0x057070 + len(p1)] = p1
            ram[vaio_warm_boot.WARM_HI_LADDER_VA : vaio_warm_boot.WARM_HI_LADDER_VA + len(hi)] = hi
            ram[vaio_warm_boot.WARM_STAGE4_DATA_VA : vaio_warm_boot.WARM_STAGE4_DATA_VA + len(s4)] = s4

            c = tm5_boot.loader_cpu(flash, (0x40190188, 0x000E0000, 0x04381AD6), selector=sel)
            c.mem.banks[tm5.RAM] = []
            c.mem.map(tm5.RAM, 0, bytes(ram))
            c.mem.map(tm5.CODE, 0x057070, p1)
            c.mem.map(tm5.CODE, vaio_warm_boot.WARM_HI_LADDER_VA, hi[0x000:0x400])
            orig_pool = c.pool_base

            p1_seen = p2_seen = False
            hook_post_codes: list[int] = []
            for _ in range(700000):
                pc = c.pc
                if pc == 0x057070:
                    p1_seen = True
                if pc == vaio_warm_boot.WARM_HI_LADDER_VA:
                    c.pool_base = 0x050000
                if pc == 0x050040:
                    c.pool_base = orig_pool
                if pc == p2_va:
                    p2_seen = True
                    c.pool_base = 0x050000
                if pc == 0x0506F0:
                    c.pool_base = orig_pool
                if pc == 0x0500B0:
                    hook_post_codes.append(c.regs.get(40, -1))
                if pc == 0x052240:
                    break
                c.step()

            self.assertEqual(c.pc, 0x052240, f"sel={sel} failed to reach Stage 4")
            self.assertTrue(p1_seen and p2_seen, f"sel={sel} missed P1/P2")
            self.assertGreaterEqual(len(hook_post_codes), 8, f"sel={sel} hook @ 0x0500B0 not invoked")
            self.assertEqual(c.mem.read(tm5.RAM, 0x0500B0, len(exp_hook)), exp_hook)

        # Execute the real Stage-4 0x0526E0 CALL 0x0500B0 (POST 0x17) -> self-contained 0x0500B0..0x050167 -> RET 0x0526F0!
        # Critically: 0x00500000 is NOT mapped as CODE — proves it is read strictly as DATA!
        ram = bytearray(0xF00000)
        ram[0x0500B0 : 0x0500B0 + len(exp_hook)] = exp_hook
        ram[0x001A8674 : 0x001A8674 + 64] = b"\xAA" * 64
        ram[0x0008E030 : 0x0008E050] = b"\x55" * 32
        ram[vaio_warm_boot.WARM_STAGE4_DATA_VA : vaio_warm_boot.WARM_STAGE4_DATA_VA + len(s4)] = s4

        c = tm5_boot.loader_cpu(flash, (0x40190188, 0x000E0000, 0x04381AD6), selector=1)
        c.mem.banks[tm5.RAM] = []
        c.mem.map(tm5.RAM, 0, bytes(ram))
        c.mem.map(tm5.CODE, 0x0500B0, exp_hook)
        c.pool_base = 0x080000
        c.pool_end = 0x200000
        c.pc = 0x0500B0
        c.regs[25], c.regs[40] = 0x11ADD0, 0x17
        c.csrs[tm5.LINK] = 0x0526F0
        c.run((0x0526F0,), budget=5000)
        self.assertEqual(c.pc, 0x0526F0)
        self.assertEqual([c.regs[n] for n in (25, 40)], [0x11ADD0, 0x17])
        self.assertEqual(
            c.mem.read(tm5.RAM, 0x001A8674, 64),
            b"20020207 23:55 ZERO-FLASH fib(20) = 6765!" + bytes(23),
        )
        self.assertEqual(c.mem.read(tm5.RAM, 0x0008E030, 32), b"\x55" * 32)

    def test_stage1_install_ladder_atom_audit_and_exact_ram_patch(self) -> None:
        p1, hi, s4 = vaio_warm_boot.build_stage1_install_payload()
        self.assertLessEqual(len(p1), 0x0570C0 - 0x057070)
        for name, blob in (
            ("S1_P1_STUB", p1),
            ("S1_P1_BODY", hi[0x000:0x200]),
            ("S1_P2", hi[0x200:0x400]),
            ("S1_HOOK", hi[0x400:0x4C8]),
            ("S1_P5", s4[0x000:0x600]),
            ("S1_BLOB", s4[0x600:]),
        ):
            st = audit_tm5_blob(name, blob)
            if name != "S1_P1_STUB":
                self.assertGreaterEqual(st["fence"], 1)
            if name in ("S1_P1_BODY", "S1_P2", "S1_HOOK", "S1_P5", "S1_BLOB"):
                self.assertGreaterEqual(st["flushc"], 1)

        bank0_path = EVIDENCE_DIR / "transmeta-flash-bank0-run1-20261213.bin"
        if not bank0_path.exists():
            self.skipTest(f"VAIO flash dump not present at {bank0_path}")

        flash = b"".join((EVIDENCE_DIR / f"transmeta-flash-bank{i}-run1-20261213.bin").read_bytes() for i in range(3))
        stock_normal_len = cms_mod_loader.u32(flash, cms_mod_loader.NORMAL_START + 0x0C)
        stock_payload, _ = cms_mod_loader.decompress_envelope(
            flash[cms_mod_loader.NORMAL_START : cms_mod_loader.NORMAL_START + stock_normal_len], 0
        )
        ref_patched, _ = cms_mod_loader.patch_cms_payload(stock_payload)

        # Verify 0x001A9000..0x001AA000 in stock CMS is pure-zero cave
        pad_off = 0x001A9000 - 0x08E000
        self.assertEqual(stock_payload[pad_off : pad_off + 0x1000], bytes(0x1000))

        # Run Stage-1 in-place hook (0x0500B0) -> copies & publishes P5 from 0x00500000 to 0x001A9000 -> patches CMS!
        # Critically: 0x00500000 is NOT mapped as CODE — proves ZERO code fetch from 0x00500000!
        ram = bytearray(0xF00000)
        ram[0x08E000 : 0x08E000 + len(stock_payload)] = stock_payload
        ram[0x0500B0 : 0x0500B0 + 0xC8] = hi[0x400:0x4C8]
        ram[vaio_warm_boot.WARM_STAGE4_DATA_VA : vaio_warm_boot.WARM_STAGE4_DATA_VA + len(s4)] = s4

        c = tm5_boot.loader_cpu(flash, (0x40190188, 0x000E0000, 0x04381AD6), selector=1)
        c.mem.banks[tm5.RAM] = []
        c.mem.map(tm5.RAM, 0, bytes(ram))
        c.mem.map(tm5.CODE, 0x0500B0, hi[0x400:0x4C8])
        c.pool_base = 0x080000
        c.pool_end = 0x200000
        c.pc = 0x0500B0
        c.regs[25], c.regs[40] = 0x11ADD0, 0x17
        c.csrs[tm5.LINK] = 0x0526F0
        c.run((0x0526F0,), budget=50000)

        self.assertEqual(c.pc, 0x0526F0)
        self.assertEqual([c.regs[n] for n in (25, 40)], [0x11ADD0, 0x17])
        got_cms = bytearray(c.mem.read(tm5.RAM, 0x08E000, len(stock_payload)))
        exp_ver = b"20020207 23:55 ZERO-FLASH STAGE1 RV32!" + bytes(26)
        ver_off = 0x001A8674 - 0x08E000
        self.assertEqual(bytes(got_cms[ver_off : ver_off + 64]), exp_ver)
        # Restore version string + transient 0x001A9000 installer scratch and verify exact match!
        got_cms[ver_off : ver_off + 64] = ref_patched[ver_off : ver_off + 64]
        got_cms[pad_off : pad_off + 0x1000] = ref_patched[pad_off : pad_off + 0x1000]
        self.assertEqual(bytes(got_cms), ref_patched)


if __name__ == "__main__":
    unittest.main()
