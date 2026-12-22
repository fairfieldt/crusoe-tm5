#!/usr/bin/env python3
"""Cross-frontend verification of shared TM5800 JIT primitives and silicon audits."""

from __future__ import annotations

import os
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
    audit_stage2_blob,
    emit_hwtlb_flush,
    emit_mmx_mul32,
)
from tm5_subword_audit import decode, words


class TestTm5JitCommon(unittest.TestCase):
    def test_shared_constants(self) -> None:
        self.assertEqual((PTE_RW, PTE_RO), (0x5F, 0x1D))
        self.assertEqual(IRAM_SLOT_VEC1, 0x11002)
        self.assertEqual(STOCK_BR_11B0A0, (0x80023614, 0x74800003))

    def test_cross_frontend_subword_audit(self) -> None:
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
        m040_w_bad, _ = audit_stage2_blob(m040_blob, M040_CODE_BASE, check_subword=False)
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
