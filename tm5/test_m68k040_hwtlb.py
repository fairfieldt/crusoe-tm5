#!/usr/bin/env python3
"""Hardware TLB for the 68040 JIT (m68k040_hwtlb.py): in every JIT build and in no other; the silicon audit; the
emulator the tests run on has the HW TLB model (an error, not a skip, if it does not).

The handlers themselves run in the JIT tests (test_m68k040_jit), whose memory routines go through the TLB."""

import os
import unittest
from unittest import mock

from m68k040_stage2 import build_m68k040_binary
from test_m68k_stage2_cms import DEFAULT_QEMU, HWTLB_IMAGE_MARK, qemu_has_hwtlb_model


class HwTlbBuild(unittest.TestCase):
    def test_jit_builds_only(self) -> None:
        raw, syms = build_m68k040_binary(jit=True)
        self.assertIn("hwt_init", syms)
        self.assertIn("hwt_vec1", syms)
        self.assertIn(HWTLB_IMAGE_MARK, raw)
        raw, syms = build_m68k040_binary(jit=False)
        self.assertNotIn("hwt_init", syms)
        self.assertNotIn(HWTLB_IMAGE_MARK, raw)

    def test_quadra_jit_build_passes_silicon_audit(self) -> None:
        from quadra_stage2_platform import build_quadra_stage2_binary
        from test_vaio_real_silicon_audit import audit_tm5_blob

        with mock.patch.dict(os.environ, M68K040_JIT="1"):
            raw, syms = build_quadra_stage2_binary()
        self.assertIn("hwt_vec1", syms)
        audit_tm5_blob("quadra-jit-hwtlb", bytes(raw) + bytes(-len(raw) & 7))

    def test_emulator_has_model(self) -> None:
        self.assertTrue(qemu_has_hwtlb_model(DEFAULT_QEMU),
                        f"{DEFAULT_QEMU}: no TM5800 HW TLB model; set $QEMU_TM5 (qemu branch tm5-hwtlb-model)")


if __name__ == "__main__":
    unittest.main()
