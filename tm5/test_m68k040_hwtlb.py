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
        return b"QHWTLB" in q.read_bytes()
    except OSError:
        return False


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
@unittest.skipUnless(_qemu_has_model(), "qemu-system-tm5 without the HW TLB model ($QHWTLB)")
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
        verdicts = dict(zip(TESTS, res["judge"]))
        # everything has a fixed answer on the model but the timing
        self.assertEqual(verdicts, {t: 2 if t == "MISS COST" else 0 for t in TESTS},
                         "\n".join(f"{t:12}" + " ".join(f"{w:08x}" for w in r) for t, r in zip(TESTS, res["hwt"])))
        hwt = dict(zip(TESTS, res["hwt"]))
        # the divert of a load without a soft-TLB entry keeps every register (word 2: differences)
        self.assertEqual(hwt["NO ENTRY"][1:4], [0x5555AAAA, 0, 0])
        # nothing reached a fast vector or stock CMS
        for t, r in hwt.items():
            self.assertEqual(r[11], 0, t)


if __name__ == "__main__":
    unittest.main()
