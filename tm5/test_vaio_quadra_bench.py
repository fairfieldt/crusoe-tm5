#!/usr/bin/env python3
"""tools/vaio_bench_m68k040.c on the native Quadra platform (emulator, quick sizes, instruction clock)."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import vaio_fpu_cases
import vaio_quadra_bench as vb

try:
    from test_m68k_stage2_cms import DEFAULT_QEMU as QEMU_TM5
except Exception:  # pragma: no cover
    QEMU_TM5 = Path("/nonexistent")


@unittest.skipUnless(shutil.which("m68k-elf-gcc"), "m68k-elf-gcc missing")
class QuadraBench(unittest.TestCase):
    @unittest.skipUnless(Path(QEMU_TM5).exists(), "qemu-system-tm5 missing")
    def test_quick_run(self) -> None:
        from quadra_stage2_harness import NS_PER_INSN

        res = vb.run_emulator(quick=True, realtime=False, timeout_s=900)
        bench = res["bench"]
        self.assertIsNotNone(bench, str(res["serial"])[-2000:])
        for rows in bench["rows"]:
            self.assertEqual(tuple(r[2] for r in rows), vb.QUICK_CHECKSUMS)
        self.assertEqual(bench["pages"], (32 << 20 >> 13) + (1 << 20 >> 13) + (512 << 10 >> 13))
        ok, n, traps = bench["fpu"]
        self.assertEqual((ok, n), (len(vaio_fpu_cases.cases()),) * 2, "FPU page")
        self.assertGreater(traps, 10)          # (the denormal operands)
        # the benchmark's clock (VIA1 timer 2) against the platform clock, which counts instructions here
        ms = res["report"]["ret"] * NS_PER_INSN / 1e6
        self.assertAlmostEqual(bench["ms"], ms, delta=0.002 * ms)
        # (and what it measured fits in the time it took)
        self.assertLess(sum(r[1] for rows in bench["rows"] for r in rows), bench["ms"])

    @unittest.skipUnless(shutil.which("zig"), "zig missing")
    def test_vaio_image_builds(self) -> None:
        from vaio_quadra_boot import build_vaio_quadra_elf

        with tempfile.TemporaryDirectory() as td:
            info = build_vaio_quadra_elf(out_path=Path(td) / "b.elf", hda_path=None, wdt_sec=60, mac_width=640,
                                         mac_height=480, hud=False, bare_metal=vb.build_bench())
        self.assertEqual(info["disk_blocks"], 0)


if __name__ == "__main__":
    os.environ.setdefault("M68K040_JIT", "1")
    unittest.main()
