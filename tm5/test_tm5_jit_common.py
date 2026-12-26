#!/usr/bin/env python3
"""Cross-frontend verification of shared TM5800 JIT primitives and silicon audits."""

from __future__ import annotations

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

from m68k040_stage2 import M040_CODE_BASE, build_m68k040_binary
from m68k_jit_vliw import emit_m68k_jit
from m68k_stage2_bus import STAGE2_CODE_BASE as M68K_CODE_BASE
from m68k_stage2_cms import build_m68k_stage2_binary
from rv32_stage2_cms import STAGE2_CODE_BASE as RV32_CODE_BASE, build_rv32_stage2
from tm5_jit_common import (
    IRAM_SLOT_VEC1,
    PTE_RO,
    PTE_RW,
    STOCK_BR_11B0A0,
    IRAM_DUMMY_W1,
    audit_link_gap,
    audit_stage2_blob,
    emit_hwtlb_flush,
    emit_mmx_mul32,
    sext8_alu0,
    sext16_alu1,
    zext8_alu0,
)
from tm5_subword_audit import audit_code, audit_widths, decode, words

NOP = 0x14B00000


def alu0(w: int) -> bytes:
    return struct.pack("<II", NOP, 0xC0000000 | w)


def alu1(w: int) -> bytes:
    return struct.pack("<II", w, 0xC0000000 | NOP)


class TestTm5JitCommon(unittest.TestCase):
    def test_shared_constants(self) -> None:
        self.assertEqual((PTE_RW, PTE_RO), (0x5F, 0x1D))
        self.assertEqual(IRAM_SLOT_VEC1, 0x11002)
        self.assertEqual(STOCK_BR_11B0A0, (0x80023614, 0x74800003))
        self.assertEqual(IRAM_DUMMY_W1, 0x243F85A5)

    def test_link_gap_on_every_path(self) -> None:
        """MTLR -> RET / CALL_LINK / CALL, every frontend and every path (quirk 1.4)."""
        from m68k040_jit import TEMPLATES

        builds = [("68000", build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)[0], M68K_CODE_BASE, []),
                  ("rv32", build_rv32_stage2(enable_jit=True, enable_hw_tlb=True)[0], RV32_CODE_BASE, [])]
        m040 = build_m68k040_binary(jit=True)[0]
        builds.append(("68040", m040, M040_CODE_BASE, [(t.addr, t.addr + len(t.code)) for t in TEMPLATES.values()]))
        for name, blob, base, skip in builds:
            with self.subTest(name):
                n, bad = audit_link_gap(blob, base, skip=skip)
                self.assertGreater(n, 5)
                self.assertEqual(bad, [])
        mtlr, ret, nop = alu1(0x46803A03 | 41 << 2), struct.pack("<II", 0, 0xE0000000 | NOP), alu0(NOP)
        fence = struct.pack("<II", NOP, 0xA2C00003)
        call = struct.pack("<II", 0x82000000, 0xE0000000 | NOP)
        skip4 = struct.pack("<II", 5 << 29 | 7, 0xE0000000 | NOP)         # br.cc to molecule 7
        for code, ok in ((mtlr + 5 * nop + ret, True), (mtlr + 4 * nop + ret, False), (mtlr + 3 * nop + fence + ret, True),
                         (mtlr + 4 * nop + call, False), (mtlr + skip4 + 5 * nop + ret, False)):
            self.assertEqual(audit_link_gap(code + 2 * nop, 0)[1] == [], ok, code.hex())

    def test_extension_forms(self) -> None:
        """op 0x0C8: ALU0 has zext8 and sext8, ALU1 has sext16 (quirk 5.1); the audits accept exactly those, and follow
        a sub-word load through them."""
        for code, ok in ((alu0(zext8_alu0(40, 44)), True), (alu0(sext8_alu0(40, 44)), True), (alu1(sext16_alu1(40, 44)), True),
                         (alu1(zext8_alu0(40, 44)), False), (alu1(sext8_alu0(40, 44)), False),
                         (alu0(sext16_alu1(40, 44)), False)):
            self.assertEqual(audit_widths(code, 0) == [], ok, code.hex())
        store = struct.pack("<II", NOP, 0xA0000000 | 0x44 << 20 | 24 << 14 | 40 << 8 | 42 << 2 | 3)     # st32 [r42], r40
        for k, ext, ok in ((1, alu0(sext8_alu0(40, 44)), True), (1, alu0(zext8_alu0(40, 44)), True),
                           (2, alu1(sext16_alu1(40, 44)), True), (1, alu1(sext16_alu1(40, 44)), False)):
            load = struct.pack("<II", NOP, 0xA0000000 | 0x40 << 20 | 44 << 14 | 48 << 8 | 43 << 2 | k)
            n, bad = audit_code(load + 2 * alu0(NOP) + ext + 2 * alu0(NOP) + store + struct.pack("<II", 0, 0xE0000000 | NOP), 0)
            self.assertEqual((n, bad == []), (1, ok), f"ld{8 * k} {ext.hex()}: {bad}")

    def test_cross_frontend_subword_audit(self) -> None:
        from m68k040_jit import TEMPLATES

        # 68000 Stage-2 + JIT: 0 width violations, 0 subword violations
        m68k_blob, _ = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        w_bad, s_bad = audit_stage2_blob(m68k_blob, M68K_CODE_BASE)
        self.assertEqual(w_bad, [])
        self.assertEqual(s_bad, [])

        # RV32 Stage-2 + JIT + HW-TLB: 0 quirk-2.1 subword violations
        rv32_blob, _ = build_rv32_stage2(enable_jit=True, enable_hw_tlb=True)
        _, rv_s_bad = audit_stage2_blob(rv32_blob, RV32_CODE_BASE, check_widths=False)
        self.assertEqual(rv_s_bad, [])

        # 68040 Stage-2 + JIT: 0 width violations across whole core
        m040_blob, _ = build_m68k040_binary(jit=True)
        stored = [(t.addr, t.addr + len(t.code)) for t in TEMPLATES.values()]  # audited in test_m68k040_jit
        m040_w_bad, _ = audit_stage2_blob(m040_blob, M040_CODE_BASE, skip=stored, check_subword=False)
        self.assertEqual(m040_w_bad, [])

    def test_shared_hwtlb_flush_is_cmit0(self) -> None:
        from m68k040_stage2 import M68k040Asm

        a = M68k040Asm()
        a.commit_default = False
        emit_hwtlb_flush(a, 41, 42, 43, r_idx1=59, label_prefix="t_hwtf", utlb=True)
        code, _ = a.finalize(0)
        self.assertGreater(len(code), 0)
        for off in range(0, len(code), 8):
            w0, w1 = words(code, off)
            self.assertEqual(w1 >> 31, 0, f"flush molecule at {off:#x} has CMIT=1")

    def test_shared_mmx_mul32_spacing_and_form2(self) -> None:
        from m68k040_stage2 import M68k040Asm

        for signed in (False, True):
            a = M68k040Asm()
            emit_mmx_mul32(a, dst=41, src_a=42, src_b=43, signed=signed)
            code, _ = a.finalize(0)
            ops = []
            for off in range(0, len(code), 8):
                w = words(code, off)
                self.assertEqual(len(w), 2, "IMULS/IMULUS must stay 64-bit Form 2")
                atoms, _ = decode(*w)
                ops.append([(at.unit, at.op) for at in atoms])
            st_idx = [i for i, o in enumerate(ops) if ("lsu", 0x47) in o]
            fild_idx = [i for i, o in enumerate(ops) if ("lsu", 0x8A) in o]
            imul_idx = [i for i, o in enumerate(ops) if any(u == "sys" and op in (0x860, 0x868) for u, op in o)]
            fist_idx = [i for i, o in enumerate(ops) if ("lsu", 0x8F) in o]
            ld_idx = [i for i, o in enumerate(ops) if ("lsu", 0x53) in o]
            self.assertEqual(len(imul_idx), 1)
            self.assertGreaterEqual(fild_idx[0] - st_idx[-1], 3)
            self.assertGreaterEqual(fist_idx[0] - imul_idx[0], 5)
            self.assertGreaterEqual(ld_idx[0] - fist_idx[0], 3)


if __name__ == "__main__":
    unittest.main()
