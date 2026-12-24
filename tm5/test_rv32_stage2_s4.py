#!/usr/bin/env python3
"""The S4 power cycle in Stage-2 (rv32_stage2_s4.py) against models of the RTC, the ALi M7101 and the keyboard controller."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv32_stage2_cms as s2  # noqa: E402
import rv32_stage2_s4 as s4  # noqa: E402
import rv32_stage2_trap as trap  # noqa: E402
import tm5  # noqa: E402
from test_rv32_jit_vliw import A2, RV32Prog, Stage2TestCPU, ZERO  # noqa: E402
from vaio_warm_boot import WDT_MARGIN_S  # noqa: E402

TSC_HZ = 860_050_000
_CODE: dict[int, tuple[bytes, dict[str, int]]] = {}


def stage2(deadline_s: int) -> tuple[bytes, dict[str, int]]:
    if deadline_s not in _CODE:
        _CODE[deadline_s] = s2.build_rv32_stage2(
            emit_com1=False, vga_text_mirror=False, i8042_fifo=True, wfi_fast_forward=False, hw_reboot=True,
            enable_jit=True, enable_hw_tlb=True, pci_passthru=True, hw_tsc_time=True, s4_deadline_s=deadline_s,
        )
    return _CODE[deadline_s]


class Vaio:
    """The devices the sequence uses, and a log of the writes to them."""

    def __init__(self, time: tuple[int, int, int] = (0x12, 0x34, 0x40), day: int = 0x23) -> None:
        self.cmos = {0x00: time[2], 0x02: time[1], 0x04: time[0], 0x07: day, 0x0A: 0x26, 0x0B: 0x02, 0x0C: 0, 0x0D: 0x8D}
        self.stuck: dict[int, int] = {}  # CMOS registers that do not take writes
        self.idx = 0
        self.pm = {s4.PM1_STS: 0, s4.PM1_EN: 0x0020, s4.PM1_CNT: 0x0001}
        self.cfg = {0x00: s4.PMU_ID, 0x80: 0x11000000, 0x88: 0x00FF1234, 0xBC: 0, 0xCC: 0x82000086}
        self.sel = 0
        self.kbc = [0xAA, 0x55]  # bytes waiting
        self.kbc_busy = 3  # status reads with "input buffer full" left
        self.log: list[tuple[int, int]] = []

    def read(self, pa: int) -> int:
        if pa == s4.CMOS_DAT:
            return self.cmos.get(self.idx, 0)
        if pa in self.pm:
            return self.pm[pa]
        if pa == s4.PCI_DATA:
            return self.cfg[self.sel & 0xFF] if (self.sel & ~0xFF) == s4.PMU_BDF else 0xFFFFFFFF
        if pa == s4.KBC_CMD:
            if self.kbc_busy:
                self.kbc_busy -= 1
                return 2
            return 1 if self.kbc else 0
        if pa == s4.KBC_DATA:
            return self.kbc.pop(0) if self.kbc else 0
        raise AssertionError(f"read of 0x{pa:x}")

    def write(self, pa: int, val: int) -> None:
        if pa == s4.PCI_ADDR:
            self.sel = val
            return
        if pa == s4.CMOS_IDX:
            self.idx = val
            return
        if pa == s4.CMOS_DAT:
            if self.idx not in self.stuck:
                self.cmos[self.idx] = val
            pa = self.idx
        elif pa == s4.PCI_DATA:
            assert (self.sel & ~0xFF) == s4.PMU_BDF
            pa = self.sel
            self.cfg[self.sel & 0xFF] = val
        elif pa in (s4.KBC_CMD, s4.KBC_DATA):
            assert not self.kbc_busy
            if (pa, val) in ((s4.KBC_DATA, 0xF5), (s4.KBC_DATA, 0x04)):
                self.kbc.append(0xFA)
        elif pa in self.pm:
            if pa != s4.PM1_STS:
                self.pm[pa] = val
        else:
            assert any(0 <= pa - bar < 0x60 for bar in s4.OHCI_BARS), hex(pa)
        self.log.append((pa, val))


def run(body, dev: Vaio, deadline_s: int = 0, max_steps: int = 1_500_000) -> tuple[str, float]:
    """Run a guest; returns how it ended (`off`, `fallback` or `steps`) and the TSC time in seconds."""
    code, labels = stage2(deadline_s)
    p = RV32Prog()
    body(p)
    blob = p.finalize()
    ram = bytearray(s2.RV_GUEST_BASE + 0x30000)
    ram[s2.RV_GUEST_BASE : s2.RV_GUEST_BASE + len(blob)] = blob
    c = Stage2TestCPU(code, ram, s2.RV_RAM_BASE)
    tsc = 5 << 30
    special = c._exec_stage2_special

    def ports(b: tm5.Bundle) -> bool:
        if (b.memory or 0) & 0x1FFFFFFF == 0x040012A1:  # IN AL, DX in the periodic polls: nothing there
            c.regs[0] = 0
            c.pc += 8
            c.steps += 1
            return True
        return special(b)

    c._exec_stage2_special = ports
    rd, wr, off, fallback = (labels[k] for k in ("mmio_read", "mmio_write", "s4_off", "sbi_hw_rst_sr8_1"))
    rate = 4_000  # TSC cycles per simulated molecule; more in the delays of the sequence
    while c.steps < max_steps:
        if c.pc == off:
            return "off", (tsc - (5 << 30)) / TSC_HZ
        if c.pc == fallback:
            return "fallback", (tsc - (5 << 30)) / TSC_HZ
        if c.pc == labels["vaio_s4_cycle"]:
            rate = 40_000
        if c.pc in (rd, wr):
            pa, width, val = (c.read_reg(r) for r in (s2.R_A0, s2.R_A1, s2.R_A2))
            assert width == 4
            for r in (s2.R_M0, s2.R_M1, s2.R_M2, s2.R_M3, s2.R_M4, s2.R_M5, s2.R_TMP, s2.R_TMP2):
                c.regs[r] = 0xDEADBEEF
            if c.pc == rd:
                c.regs[s2.R_M1] = dev.read(pa)
            else:
                dev.write(pa, val)
            c.pc = c.read_link()
            c.steps += 1
            continue
        c.csrs[(0x4E0, 62)], c.csrs[(0x4E0, 63)] = tsc & 0xFFFFFFFF, tsc >> 32
        tsc += rate
        try:
            c.step()
        except tm5.Stop as e:
            if e.args[0] != "unmodeled-port":  # OUT to the 8259A: accepted
                raise
            c.pc += 8
            c.steps += 1
    return "steps", (tsc - (5 << 30)) / TSC_HZ


def reboot(p: RV32Prog) -> None:
    p.li(17, 0x53525354)
    p.li(16, 0)
    p.li(10, 1)
    p.li(11, 0)
    p.ecall()


def spin(p: RV32Prog) -> None:
    p.li(A2, 1)
    p.label("hang")
    p.bne(A2, ZERO, "hang")


class Stage2S4Tests(unittest.TestCase):
    def check_sequence(self, dev: Vaio) -> None:
        log = dev.log
        order = [
            (s4.OHCI_BARS[0] + 0x50, 1), (s4.OHCI_BARS[0] + 0x54, 0x200), (s4.OHCI_BARS[0] + 4, 0), (s4.OHCI_BARS[0] + 8, 1),
            (s4.OHCI_BARS[1] + 0x50, 1), (s4.OHCI_BARS[1] + 0x5C, 0x200), (s4.OHCI_BARS[1] + 8, 1),
            (s4.KBC_CMD, 0xD4), (s4.KBC_DATA, 0xF5), (0x0B, 0x22), (s4.PM1_STS, 0x8400), (s4.PM1_EN, 0x0420),
            (s4.PMU_BDF | 0x88, 0x00FC1234), (s4.PMU_BDF | 0xBC, 0x80000000), (s4.PMU_BDF | 0x80, 0x1B000000),
            (s4.KBC_CMD, 0xB1), (s4.KBC_CMD, 0xBE), (s4.KBC_DATA, 0x90), (s4.KBC_DATA, 0x04),
            (s4.PM1_CNT, 0x1001), (s4.PM1_CNT, 0x3001),
        ]
        at = [log.index(e) for e in order]
        self.assertEqual(at, sorted(at))
        self.assertEqual(log[-1], (s4.PM1_CNT, 0x3001))

    def test_guest_reboot_is_an_s4_cycle(self) -> None:
        dev = Vaio()
        self.assertEqual(run(reboot, dev)[0], "off")
        self.check_sequence(dev)
        self.assertEqual([dev.cmos[r] for r in (5, 3, 1, 0x0D)], [0x12, 0x34, 0x48, 0x80 | 0x23])

    def test_alarm_carries(self) -> None:
        for now, want in (
            ((0x09, 0x59, 0x55), [0x10, 0x00, 0x03, 0x80 | 0x31]),
            ((0x19, 0x09, 0x52), [0x19, 0x10, 0x00, 0x80 | 0x31]),
            ((0x23, 0x59, 0x59), [0x00, 0x00, 0x07, 0x80]),  # past midnight: any day
        ):
            with self.subTest(now=now):
                dev = Vaio(now, 0x31)
                self.assertEqual(run(reboot, dev)[0], "off")
                self.assertEqual([dev.cmos[r] for r in (5, 3, 1, 0x0D)], want)

    def check_fallback(self, dev: Vaio) -> None:
        self.assertEqual(run(reboot, dev)[0], "fallback")
        self.assertFalse([e for e in dev.log if e[0] == s4.PM1_CNT])

    def test_stays_on_if_the_alarm_does_not_stick(self) -> None:
        dev = Vaio()
        dev.stuck[0x01] = 0
        self.check_fallback(dev)

    def test_stays_on_with_a_binary_clock(self) -> None:
        dev = Vaio()
        dev.cmos[0x0B] = 0x06
        self.check_fallback(dev)

    def test_stays_on_without_sci_en(self) -> None:
        dev = Vaio()
        dev.pm[s4.PM1_CNT] = 0
        self.check_fallback(dev)

    def test_stays_on_with_floating_pm1(self) -> None:
        dev = Vaio()
        dev.pm[s4.PM1_CNT] = 0xFFFF
        self.check_fallback(dev)

    def test_stays_on_with_another_chip(self) -> None:
        dev = Vaio()
        dev.cfg[0] = 0x12345678
        self.check_fallback(dev)

    def test_deadline_catches_a_hung_guest(self) -> None:
        dev = Vaio()
        how, t = run(spin, dev, deadline_s=2)
        self.assertEqual(how, "off")
        self.check_sequence(dev)
        self.assertGreater(t, 2)
        self.assertLess(t, 2 + WDT_MARGIN_S / 2)

    def test_disarmed_watchdog_cancels_the_deadline(self) -> None:
        dev = Vaio()
        dev.cfg[0xCC] = 0
        how, t = run(spin, dev, deadline_s=1, max_steps=600_000)
        self.assertEqual(how, "steps")
        self.assertGreater(t, 2)
        self.assertEqual(dev.log, [])

    def test_unexpected_trap_is_reported(self) -> None:
        """A trap that has no handler: the record is drawn on the panel, then the S4 power cycle starts."""
        code, labels = stage2(0)
        c = Stage2TestCPU(code, bytearray(s2.RV_GUEST_BASE + 0x30000), s2.RV_RAM_BASE)
        for r in range(63):
            c.regs[r] = 0
        pc = 0x00480100
        c.regs[s2.R_STATE], c.regs[s2.R_PC], c.regs[s2.R_M3] = s2.STAGE2_STATE_BASE, 0xC0123456, pc
        c.csrs.update({(0x4E0, 56): 0x7F000000 | pc >> 3, (0x4E0, 57): 0x57, (0x460, 58): 0x58, (0x4E0, 48): 0x48,
                       (0x4E0, 49): 0x49, (0x460, 8): 8})
        c.pc = labels["hw_trap_fatal"]
        lit: set[int] = set()
        while c.pc != labels["vaio_s4_cycle"]:
            self.assertLess(c.steps, 2_000_000)
            if c.pc == labels["htr_wait"] and c.regs[10] == 0xFFFFFF:
                lit.add((c.regs[4] - trap.FB) // 4)
            if c.pc in (labels["mmio_write"], labels["s4_delay"]):
                c.pc = c.read_link()
            c.step()
        words = struct.unpack("<20I", c.mem.read("ram", s2.STAGE2_STATE_BASE + trap.REC, 80))
        self.assertEqual((words[4], words[8], words[9]), (0x7F000000 | pc >> 3, 0xC0123456, pc))
        shown = []  # read the panel back
        for w in range(trap.WORDS):
            x0, y0, text = 60 + w % 4 * 288, 60 + w // 4 * 70, ""
            for d in range(8):
                rows = tuple(sum(((y0 + 5 * r) * 1280 + x0 + 28 * d + 5 * b in lit) << 3 - b for b in range(4)) for r in range(7))
                text += next(k for k, v in trap.FONT_4X7.items() if v == rows)
            shown.append(int(text, 16))
        self.assertEqual(tuple(shown), words)


if __name__ == "__main__":
    unittest.main()
