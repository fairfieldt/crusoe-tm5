#!/usr/bin/env python3
"""Where the x86 loader (vaio_warm_loader.c) leaves the Stage-2 package for Stage-1.

It used to be 0x20000 always: a package over 0x7FFC0 bytes ran into the VGA hole at 0xA0000, its tail
never reached RAM, Stage-1 refused the descriptor and the VAIO reset 25 s later (step 3a, 524 KiB).
The builders and the emulator harness now share cms_mod_loader.stage2_pkg_guest_pa /
check_stage2_pkg_placement."""

import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cms_mod_loader import (
    LEGACY_HOLE,
    STAGE2_PKG_LOW_PA,
    TM5_NOP,
    check_stage2_pkg_placement,
    stage2_pkg_guest_pa,
)
import quadra_stage2_common as qc

HERE = Path(__file__).resolve().parent
BIG = 600 * 1024


class Placement(unittest.TestCase):
    def test_old_address_fails_for_600_kib(self) -> None:
        with self.assertRaisesRegex(ValueError, "VGA"):
            check_stage2_pkg_placement(STAGE2_PKG_LOW_PA, BIG, {})

    def test_low_address_kept_while_it_fits(self) -> None:
        fit = LEGACY_HOLE[0] - STAGE2_PKG_LOW_PA
        self.assertEqual(stage2_pkg_guest_pa(fit, 0x00E00000), STAGE2_PKG_LOW_PA)
        self.assertEqual(stage2_pkg_guest_pa(fit + 8, 0x00E00000), 0x00E00000)
        with self.assertRaises(ValueError):
            stage2_pkg_guest_pa(fit + 8, None)

    def test_quadra(self) -> None:
        self.assertEqual(qc.quadra_stage2_pkg_pa(490_400 + 0x40, 0x100), STAGE2_PKG_LOW_PA)
        self.assertEqual(qc.quadra_stage2_pkg_pa(BIG, 0x100), qc.Q_STAGE2_PKG_HIGH_PA)
        # the largest image Stage-1 takes still fits below guest RAM
        qc.quadra_stage2_pkg_pa((1 << 20) + 0x40, 0x100)

    def test_overlaps_and_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "guest RAM"):
            check_stage2_pkg_placement(qc.Q_GUEST_RAM_PA - 0x1000, BIG, qc.quadra_payload_regions(0x100))
        with self.assertRaisesRegex(ValueError, "telemetry"):
            check_stage2_pkg_placement(0x0001F800, 0x100, {})
        with self.assertRaisesRegex(ValueError, "Stage-1"):
            check_stage2_pkg_placement(0x06FF0000, BIG, {})

    def test_loader_uses_the_macro(self) -> None:
        src = (HERE / "vaio_warm_loader.c").read_text(encoding="utf-8")
        body = src[src.index("Copy checksummed Stage-2 descriptor"):src.index("wrmsr_ret(0x8086C0DFU")]
        self.assertNotIn("0x00020000U", body)
        self.assertEqual(body.count("STAGE2_PKG_GUEST_PA"), 3)    # comment, copy, EAX

    def test_harness_matches(self) -> None:
        from quadra_stage2_harness import STAGE2_DESC_GUEST_ADDR, build_quadra_disk

        for size, want in ((64 << 10, STAGE2_PKG_LOW_PA), (BIG, qc.Q_STAGE2_PKG_HIGH_PA)):
            disk = build_quadra_disk(stage2_code=bytes(size), config_bytes=bytes(0x100), zero_fill=False)
            self.assertIn(b"\xB8" + struct.pack("<I", want), disk[:512])
            if want != STAGE2_DESC_GUEST_ADDR:
                self.assertNotIn(b"\xB8" + struct.pack("<I", STAGE2_DESC_GUEST_ADDR), disk[:512])
            first = struct.unpack_from("<4I", disk, 512)
            self.assertEqual(first[2], want)


@unittest.skipUnless(shutil.which("zig"), "zig missing")
class QuadraElf(unittest.TestCase):
    def _build(self, size: int) -> dict:
        import quadra_stage2_platform as qp
        from vaio_quadra_boot import build_vaio_quadra_elf
        from vaio_quadra_bench import build_bench

        real = qp.build_quadra_stage2_binary

        def padded(**kw):
            raw, syms = real(**kw)
            raw += bytes(-len(raw) & 7)
            nop = struct.pack("<II", TM5_NOP, 0xC0000000 | TM5_NOP)          # (a 64-bit molecule at any 8 bytes)
            return raw + nop * ((size - len(raw)) // 8), syms

        with tempfile.TemporaryDirectory() as td, mock.patch.object(qp, "build_quadra_stage2_binary", padded):
            return build_vaio_quadra_elf(out_path=Path(td) / "q.elf", hda_path=None, wdt_sec=60, mac_width=640,
                                         mac_height=480, hud=False, bare_metal=build_bench(quick=True))

    def test_large_image_goes_high(self) -> None:
        info = self._build(BIG)
        self.assertEqual(info["stage2_pkg_pa"], hex(qc.Q_STAGE2_PKG_HIGH_PA))

    def test_high_place_checked_against_the_loader(self) -> None:
        from vaio_quadra_boot import ELF_LINK_ADDR

        with mock.patch.object(qc, "Q_STAGE2_PKG_HIGH_PA", ELF_LINK_ADDR):  # where the loader's ELF is
            with self.assertRaisesRegex(ValueError, "loader ELF"):
                self._build(BIG)


if __name__ == "__main__":
    unittest.main()
