#!/usr/bin/env python3
"""unittest wrapper for the RV32GC+Sv32 Architectural Compliance & Stress Acceptance Gate.

Runs `--fast` by default (suitable for PR / branch merge checks, ~25-45s), or `--full`
when `RV32_ACCEPTANCE_FULL=1` is set in the environment.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_rv32_acceptance as acc  # noqa: E402


class TestRv32AcceptanceGate(unittest.TestCase):
    def test_static_real_silicon_audits(self) -> None:
        ok, msg = acc.run_static_audits()
        self.assertTrue(ok, msg)

    def test_linux_stress_cross_compile(self) -> None:
        full = os.environ.get("RV32_ACCEPTANCE_FULL") == "1"
        ok, msg = acc.verify_linux_stress_binary(run_host=full)
        self.assertTrue(ok, msg)

    def test_rv32gc_sv32_acceptance_suite(self) -> None:
        full = os.environ.get("RV32_ACCEPTANCE_FULL") == "1"
        argv = ["--full", "--skip-stress", "--skip-companion"] if full else ["--fast", "--skip-stress"]
        rc = acc.main(argv)
        self.assertEqual(rc, 0, "RV32GC+Sv32 acceptance gate failed (see stdout for failing tests)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
