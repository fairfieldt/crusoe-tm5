#!/usr/bin/env python3
"""Hardware TLB for the 68040 JIT ($M68K040_HWTLB=1, m68k040_hwtlb.py): the build and the self-test.

The self-test runs in the benchmark (tools/vaio_bench_m68k040.c, -DHWTLB) and needs an emulator with the
HW TLB model ($QHWTLB=1); without one it is skipped.  The flag is read when the modules are imported, so
the flagged builds run in subprocesses."""

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

try:
    from test_m68k_stage2_cms import DEFAULT_QEMU as QEMU_TM5
except Exception:  # pragma: no cover
    QEMU_TM5 = Path("/nonexistent")


def _env(**more: str) -> dict[str, str]:
    env = dict(os.environ, M68K040_HWTLB="1", M68K040_JIT="1", PYTHONPATH=str(HERE), **more)
    return env


def _qemu_has_model() -> bool:
    q = Path(os.environ.get("QEMU_TM5", str(QEMU_TM5)))
    try:
        data = q.read_bytes()
    except OSError:
        return False
    return b"QHWTLB" in data and b"hwt-fast-bru00" in data     # (the model with both delivery modes)


class HwTlbBuild(unittest.TestCase):
    def test_off_by_default(self) -> None:
        if os.environ.get("M68K040_HWTLB", "0") not in ("", "0"):
            self.skipTest("$M68K040_HWTLB set")
        from quadra_stage2_platform import build_quadra_stage2_binary

        _, syms = build_quadra_stage2_binary()
        self.assertNotIn("hwt_init", syms)

    def test_flagged_build_passes_silicon_audit(self) -> None:
        code = (
            "from quadra_stage2_platform import build_quadra_stage2_binary\n"
            "from test_vaio_real_silicon_audit import audit_tm5_blob\n"
            "raw, syms = build_quadra_stage2_binary()\n"
            "assert 'hwt_init' in syms and 'hwt_vec1' in syms\n"
            "raw += bytes(-len(raw) & 7)\n"
            "audit_tm5_blob('quadra-hwtlb', raw)\n"
            "print('AUDIT OK')\n"
        )
        out = subprocess.run([sys.executable, "-c", code], env=_env(), cwd=HERE, capture_output=True, text=True,
                             timeout=900)
        self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-3000:])
        self.assertIn("AUDIT OK", out.stdout)


@unittest.skipUnless(shutil.which("m68k-elf-gcc"), "m68k-elf-gcc missing")
@unittest.skipUnless(_qemu_has_model(), "qemu-system-tm5 without the HW TLB model ($QHWTLB, both delivery modes)")
class HwTlbSelfTest(unittest.TestCase):
    def test_selftest_page(self) -> None:
        code = (
            "import json, vaio_quadra_bench as vb\n"
            "assert vb.HWTLB\n"
            "res = vb.run_emulator(quick=True, realtime=False, timeout_s=900)\n"
            "b = res['bench']\n"
            "print('RESULT ' + json.dumps(None if b is None else {'hwt': b['hwt'], 'judge': b['hwt_judge'],\n"
            "      'rows': b['rows'], 'fpu': b['fpu']}))\n"
            "print(str(res['serial'])[-1500:])\n"
            "print(str(res['stderr'])[-1500:])\n"
        )
        out = subprocess.run([sys.executable, "-c", code], env=_env(QHWTLB="1"), cwd=HERE, capture_output=True,
                             text=True, timeout=1200)
        self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-3000:])
        line = next(ln for ln in out.stdout.splitlines() if ln.startswith("RESULT "))
        res = json.loads(line[7:])
        self.assertIsNotNone(res, out.stdout[-3000:])
        import vaio_quadra_bench as vb
        from m68k040_hwtlb import TESTS

        for rows in res["rows"]:
            self.assertEqual(tuple(r[2] for r in rows), vb.QUICK_CHECKSUMS)
        self.assertEqual(res["fpu"][0], res["fpu"][1])
        for m, mode in enumerate(("native", "translated")):
            hwt = dict(zip(TESTS, res["hwt"][m]))
            dump = "\n".join(f"{mode} {t:12}" + " ".join(f"{w:08x}" for w in r) for t, r in hwt.items())
            verdicts = dict(zip(TESTS, res["judge"][m]))
            # everything has a fixed answer on the model but the timing and the replacement
            self.assertEqual(verdicts, {t: 2 if t in ("CAPACITY", "MISS COST") else 0 for t in TESTS}, dump)
            # the divert of a load without a soft-TLB entry keeps every register (word 2: differences)
            self.assertEqual(hwt["NO ENTRY"][1:4], [0x5555AAAA, 0, 0], dump)
            # every crossing access diverted and the store left memory as it was
            self.assertEqual(hwt["PAGE CROSS"][3], 0x87, dump)
            for i, (t, r) in enumerate(hwt.items()):
                self.assertEqual(r[29], m + 1, t)
                self.assertEqual(r[26:28], [0, 0], f"{mode} {t}: forwarded to stock CMS / without a stub")
                # the trap that set the mode came in the previous test's mode (Stage-2 starts translated)
                self.assertEqual(r[30] >> 24, 0x7F if (m, i) == (0, 0) else (0xFF, 0x7F)[m if i else 1 - m], t)
                if m == 0:      # native: the fast vectors only, exception PCs 0xFF......
                    self.assertEqual(r[16], 0, t)
                    self.assertIn(r[22] >> 24, (0, 0xFF), t)
                else:           # translated: vec1 only, 0x7F......
                    self.assertEqual(r[17:21] + [r[11]], [0] * 5, t)
                    self.assertIn(r[22] >> 24, (0, 0x7F), t)
            # a store miss: native mode has no micro-TLB trap; translated mode loses the first handler's counts
            # when the retried store traps again (quirks 3.2)
            self.assertEqual(hwt["STORE MISS"][4:8], [1, 1, 0, 0] if m == 0 else [0, 0, 0, 1], dump)


if __name__ == "__main__":
    unittest.main()
