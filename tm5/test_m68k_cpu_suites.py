#!/usr/bin/env python3
"""Public CPU test suites vs the Python m68k reference (68000 and 68040 models).

Always-on regression tests pin the 68000 behaviours fixed while running SingleStepTests/m68000
(MAME-microcode-generated): BCD with non-BCD digits and the undefined N/V flags, CHK flags,
the 7-word group-0 (address error) frame, and double faults while stacking an exception.

Suite-driven tests run only when the suites are present (they are not vendored):
  M68K_SST_DIR=<SingleStepTests/m68000 checkout>  M68K_MUSASHI_DIR=<Musashi checkout>
  PYTHONPATH=tm5 python3 -m unittest -v test_m68k_cpu_suites
Optional: M68K_SST_LIMIT (cases per opcode file, default 150; 0 = all 2500).
"""

from __future__ import annotations

import os
import unittest

import m68k_musashi
import m68k_singlestep as sst
from m68k_frontend import Reference, State, run, step

M68K_SST_LIMIT = int(os.environ.get("M68K_SST_LIMIT", "150"))


def _exec(code: list[int], *, d: dict[int, int] | None = None, sr: int = 0x2700, ram=None,
          steps: int = 1, **kw) -> State:
    st = State(ram=bytearray(0x10000) if ram is None else ram, pc=0x1000, sr=sr, **kw)
    st.a[7] = 0x8000
    for i, w in enumerate(code):
        st.ram[0x1000 + 2 * i:0x1002 + 2 * i] = w.to_bytes(2, "big")
    for r, v in (d or {}).items():
        st.d[r] = v
    for _ in range(steps):
        step(st, Reference())
    return st


class TestM68000SiliconFlags(unittest.TestCase):
    """Bit-exact against MAME's microcoded 68000 (SingleStepTests/m68000)."""

    def test_abcd_non_bcd_digits_and_nv(self) -> None:
        st = _exec([0xC300], d={0: 0x0A, 1: 0x00})            # ABCD D0,D1: 0x00 + 0x0A
        self.assertEqual(st.d[1] & 0xFF, 0x10)                 # hardware adjusts the low digit
        self.assertEqual(st.sr & 0x1F, 0x00)
        st = _exec([0xC300], d={0: 0x01, 1: 0x79}, sr=0x2704)  # 0x79 + 0x01 = 0x80
        self.assertEqual(st.d[1] & 0xFF, 0x80)
        self.assertEqual(st.sr & 0x1F, 0x0A)                   # N=1 V=1, Z cleared (non-zero)
        st = _exec([0xC300], d={0: 0x99, 1: 0x01}, sr=0x2704)  # 0x01 + 0x99 = 0x00 carry, Z sticky
        self.assertEqual((st.d[1] & 0xFF, st.sr & 0x1F), (0x00, 0x15))

    def test_sbcd_nbcd(self) -> None:
        st = _exec([0x8300], d={0: 0x01, 1: 0x00})            # SBCD D0,D1: 0x00 - 0x01
        self.assertEqual((st.d[1] & 0xFF, st.sr & 0x1F), (0x99, 0x19))
        st = _exec([0x4801], d={1: 0x0A})                      # NBCD D1 with a non-BCD digit
        self.assertEqual((st.d[1] & 0xFF, st.sr & 0x1F), (0x90, 0x19))
        st = _exec([0x4801], d={1: 0x00}, sr=0x2704)           # 0 - 0: no borrow, Z kept
        self.assertEqual((st.d[1] & 0xFF, st.sr & 0x1F), (0x00, 0x04))

    def test_chk_flags(self) -> None:
        st = _exec([0x4F81], d={7: 5, 1: 10}, sr=0x271F)       # CHK D1,D7 in bounds
        self.assertEqual(st.sr & 0x1F, 0x10)                   # X kept, N=Z=V=C=0
        self.assertEqual(st.pc, 0x1002)
        st = _exec([0x4F81], d={7: 0, 1: 10}, sr=0x2700)       # Dn == 0 -> Z
        self.assertEqual(st.sr & 0x1F, 0x04)
        ram = bytearray(0x10000)
        ram[6 * 4:6 * 4 + 4] = (0x2000).to_bytes(4, "big")
        st = _exec([0x4F81], d={7: 0xFFFF, 1: 10}, sr=0x2703, ram=ram, dispatch_exceptions=True)
        self.assertEqual(st.pc, 0x2000)                        # trapped (Dn < 0): N=1, Z/V/C=0
        self.assertEqual(st.sr & 0x1F, 0x08)

    def test_double_fault_on_odd_ssp_halts(self) -> None:
        ram = bytearray(0x10000)
        ram[4 * 4:4 * 4 + 4] = (0x2000).to_bytes(4, "big")
        st = State(ram=ram, pc=0x1000, sr=0x2700, dispatch_exceptions=True)
        st.a[7] = 0x8001                                       # odd SSP
        ram[0x1000:0x1002] = b"\x4a\xfc"                       # ILLEGAL
        ex = step(st, Reference())                             # must not raise
        self.assertTrue(ex.trap)
        self.assertTrue(st.halted)

    def test_address_error_group0_frame(self) -> None:
        """SingleStepTests ADD.w case 001: ADDQ.W #3,(A0) with A0 odd -> 7-word frame."""
        regs = dict(d0=0x4CB1AAD5, d1=0xF8B20360, d2=0x4C4DAE0B, d3=0x6B392154, d4=0xD1C3A4E9,
                    d5=0x270532C7, d6=0xBC7463F0, d7=0xF34AB449, a0=0x83E3B751, a1=0xBD64829E,
                    a2=0x0A682AF4, a3=0x1E78C097, a4=0x5948B47F, a5=0x1BCB926D, a6=0x14A5B4E0,
                    usp=0xD7D412)
        ram = [(0xFD108E, 0x5650), (0xFD1090, 0x912B), (0xC, 0x228E), (0xE, 0x2F5C),
               (0x8E2F5C, 0xCABB), (0x8E2F5E, 0x8AB8)]
        init = dict(regs, ssp=0xACB06E, sr=0x2013, pc=0xFD1092, prefetch=[0x5650, 0x912B], ram=ram)
        frame = [(0xACB060, 0x5655), (0xACB062, 0x83E3), (0xACB064, 0xB751), (0xACB066, 0x5650),
                 (0xACB068, 0x2013), (0xACB06A, 0x00FD), (0xACB06C, 0x1090)]
        final = dict(regs, ssp=0xACB060, sr=0x2013, pc=0x228E2F60, prefetch=[0xCABB, 0x8AB8],
                     ram=ram + frame)
        case = sst.Case("001 ADD.w 3, (A0) 5650", init, final)
        out, bus, _ = sst.run_case(case, "68000")
        self.assertEqual(sst.compare(case, out, bus), [])


class TestM68040PostInstructionTraps(unittest.TestCase):
    """CHK and divide-by-zero are post-instruction traps: (An)+ / -(An) updates stand
    (silicon, MAME and the native 68040 core; QEMU rolls them back)."""

    def _trap(self, code: list[int], d: dict[int, int], word: int, vec: int) -> State:
        ram = bytearray(0x10000)
        ram[vec * 4:vec * 4 + 4] = (0x2000).to_bytes(4, "big")
        ram[0x3000:0x3002] = word.to_bytes(2, "big")
        st = State(ram=ram, pc=0x1000, sr=0x2700, cpu_model="68040", dispatch_exceptions=True)
        st.a[7] = 0x8000
        st.a[0] = 0x3000
        for i, w in enumerate(code):
            ram[0x1000 + 2 * i:0x1002 + 2 * i] = w.to_bytes(2, "big")
        for r, v in d.items():
            st.d[r] = v
        step(st, Reference())
        return st

    def test_chk_postincrement_kept(self) -> None:
        st = self._trap([0x4F98], {7: 0xFFFF}, 10, 6)          # CHK.W (A0)+,D7 with D7 < 0
        self.assertEqual((st.pc, st.a[0], st.sr & 0x08), (0x2000, 0x3002, 0x08))

    def test_div_zero_postincrement_kept(self) -> None:
        st = self._trap([0x82D8], {1: 1234}, 0, 5)              # DIVU.W (A0)+,D1 by zero
        self.assertEqual((st.pc, st.a[0], st.d[1]), (0x2000, 0x3002, 1234))


@unittest.skipIf(sst.suite_dir() is None, "set M68K_SST_DIR to a SingleStepTests/m68000 checkout")
class TestSingleStepTests(unittest.TestCase):
    def _run(self, cpu: str) -> None:
        bad = []
        for f in sorted(sst.suite_dir().glob("*.json.bin")):  # type: ignore[union-attr]
            r = sst.run_file((str(f), cpu, M68K_SST_LIMIT, 1))
            if r["fail"]:
                bad.append(f"{r['file']}: {r['fail']} fail {dict(r['fail_keys'])} {r['examples']}")
        self.assertEqual(bad, [])

    def test_68000_reference(self) -> None:
        self._run("68000")

    def test_68040_model_agrees_where_architecturally_equal(self) -> None:
        self._run("68040")


@unittest.skipIf(m68k_musashi.test_dir() is None or m68k_musashi.AS is None,
                 "set M68K_MUSASHI_DIR to a Musashi checkout (needs m68k-elf-as/ld)")
class TestMusashi(unittest.TestCase):
    # Tests whose expectations encode Musashi's own choices for undefined/ambiguous behaviour
    # (see docs/M68K-FRONTEND.md section 8), plus move.s which uses a 68020+ encoding.
    EXPECTED_FAIL = {
        "68000": {"mc68000/abcd", "mc68000/sbcd", "mc68000/move"},
        "68040": {"mc68000/abcd", "mc68000/sbcd", "mc68000/nbcd", "mc68040/chk2", "mc68040/cmp2",
                  "mc68040/interrupt"},
    }

    def _run(self, cpu: str) -> None:
        res = m68k_musashi.run_all(cpu)
        failed = {name for name, ok, _ in res if not ok}
        self.assertEqual(failed, self.EXPECTED_FAIL[cpu], [r for r in res if not r[1]])

    def test_68000(self) -> None:
        self._run("68000")

    def test_68040(self) -> None:
        self._run("68040")


if __name__ == "__main__":
    unittest.main()
