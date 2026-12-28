#!/usr/bin/env python3
"""Stage-2 VAIO shutdown/restart plumbing tests (quadra_stage2_s4 + IO quiesce).

The generated native Stage-2 binary is executed on the TM5800 interpreter with the low-level
device access labels intercepted by Python models that log every register access.  This checks
the exact order and values of the quiesce, RTC alarm (including day CMOS 0x0D), PM1 wake/SCI
selection, PMU/EC S4 prep and SLP_TYP/SLP_EN writes, plus the bounded deadline serial-A
shutdown request and all abort/failure paths.  The s4_mmio_* hooks model register semantics,
not the physical PCI routing of #86a; the one unhooked wrapper test runs on the interpreter's
ROM-space x=17 model and only checks argument/result plumbing, not PCI reachability.
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import quadra_stage2_io as qio  # noqa: E402
import quadra_stage2_s4 as s4  # noqa: E402
import tm5  # noqa: E402
from m68k_stage2_bus import (  # noqa: E402
    CFG_FLAG_QUIET_COM1, OFF_CFG_FLAGS, R_A0, R_A1, R_A2, R_LR, R_M0, R_M1, R_M2,
    R_M3, R_M4, R_M5, R_SP, R_STATE, R_TMP, R_TMP2, R_V0, R_V1, R_V2, R_V3, R_V4,
    R_V5, STAGE2_STACK_TOP, STAGE2_STATE_BASE,
)
from quadra_stage2_common import (  # noqa: E402
    QCFG_ADDR, QCFG_F_FB, QCFG_F_HUD, QCFG_F_TSC_CLOCK, QCFG_OFF,
)
from quadra_stage2_platform import build_quadra_stage2_binary  # noqa: E402
from quadra_stage2_sys import A  # noqa: E402
from test_rv32_jit_vliw import Stage2TestCPU  # noqa: E402

SENT = 0x00999000
TSC_HZ = 860_050_000

_CODE: dict[int, tuple[bytes, dict[str, int]]] = {}


def stage2(deadline_s: int = 0) -> tuple[bytes, dict[str, int]]:
    if deadline_s not in _CODE:
        _CODE[deadline_s] = build_quadra_stage2_binary(addr32=False, panel8=False,
                                                       s4_deadline_s=deadline_s)
    return _CODE[deadline_s]


class Vaio:
    """Models of the CMOS RTC, ALi M7101 PM1/PMU, i8042 KBC, OHCI MMIO, M5451 audio and
    SCC-A injection, with every write logged in execution order."""

    def __init__(self, time=(0x12, 0x34, 0x40), day=0x23, fmt=0x02):
        self.cmos = {
            0x00: time[2], 0x02: time[1], 0x04: time[0], 0x07: day,
            0x0A: 0x26, 0x0B: fmt, 0x0C: 0, 0x0D: 0x8D,
        }
        self.cmos_idx = 0
        self.cmos_stuck: set[int] = set()
        self.pm = {s4.PM1_STS: 0, s4.PM1_EN: 0x0020, s4.PM1_CNT_REAL: 0x0001,
                   s4.PM1_CNT_FADT: 0xFFFF}
        self.pci = {
            s4.PMU_BDF | 0x00: s4.PMU_ID,
            s4.PMU_BDF | 0x80: 0x11000000,
            s4.PMU_BDF | 0x88: 0x00FF1234,
            s4.PMU_BDF | 0xBC: 0,
            s4.PMU_BDF | 0xCC: 0x82000086,
            s4.AUDIO_BDF | 0x00: s4.AUDIO_ID,
            s4.AUDIO_BDF | 0x04: 0x00000005,  # IO_DECODE | BUS_MASTER (status high16 0)
            s4.AUDIO_BDF | 0x10: 0x00001801,  # I/O BAR0 -> 0x1800
            s4.OHCI_BDFS[0] | 0x00: s4.OHCI_ID,
            s4.OHCI_BDFS[0] | 0x04: 0x02100017,  # status 0x0210 | IO|MEM|BM
            s4.OHCI_BDFS[0] | 0x10: 0xE8103000,  # physical Linux-boot BAR (bus address)
            s4.OHCI_BDFS[1] | 0x00: s4.OHCI_ID,
            s4.OHCI_BDFS[1] | 0x04: 0x02100017,
            s4.OHCI_BDFS[1] | 0x10: 0x000E0000,  # legacy window 00:14.0
        }
        self.mmio: dict[int, int] = {}
        self.kbc_data_q: list[int] = []
        self.kbc_last_cmd: int | None = None
        self.kbc_aux_next = False
        self.writes: list[tuple] = []
        self.status_text = ""
        self.injected: list[int] = []
        self.accept_inject = True
        self.quiesce_rc = 1
        self.powered_off = False
        self.off_writes: list[tuple[int, int]] = []
        self.saw_inject = False
        self.redraws = 0
        self.redraw_text: list[str] = []
        self.mmio_reads: list[tuple[int, int]] = []
        self.ohci_stuck_hcr = False     # HcCommandStatus.HCR never self-clears
        self.ohci_stuck_hcs = False     # HcControl.HCFS stays non-reset
        self.ohci_stuck_bm = False      # PCI BUS_MASTER bit does not clear
        self.stuck_decode = False       # PCI I/O/MEM decode bits do not clear
        self.pic_imr = {0x21: 0x00, 0xA1: 0x00}   # start unmasked to prove the mask write
        self.pic_stuck = False           # master IMR bit0 cannot be set
        self.pic_reads: list[tuple[int, int]] = []
        self.stuck_devices: set[int] | None = None  # limit stuck flags to these cfg addrs
        self.status_w1c_writes = []     # full-dword config writes touching status

    # ---- I/O port hooks ----
    def out8(self, port: int, val: int) -> None:
        val &= 0xFF
        if port == s4.CMOS_IDX:
            self.cmos_idx = val
            return
        if port == s4.CMOS_DAT:
            if self.cmos_idx not in self.cmos_stuck:
                self.cmos[self.cmos_idx] = val
            self.writes.append(("cmos", self.cmos_idx, val))
            return
        if port == s4.KBC_CMD:
            self.kbc_last_cmd = val
            self.kbc_aux_next = val == 0xD4
            self.writes.append(("kbc_cmd", val))
            return
        if port in (0x21, 0xA1):
            stored = val
            if self.pic_stuck and port == 0x21:
                stored &= ~0x01
            self.pic_imr[port] = stored
            self.writes.append(("out8", port, val))
            return
        if port == s4.KBC_DATA:
            self.writes.append(("kbc_data", val))
            if self.kbc_aux_next:
                self.kbc_aux_next = False
                if val == 0xF5:
                    self.kbc_data_q.append(0xFA)
            elif val == 0xFF:
                self.kbc_data_q.extend((0xFA, 0xAA))
            elif self.kbc_last_cmd == 0xBE and val == 0x04:
                self.kbc_data_q.append(0x55)
            return
        self.writes.append(("out8", port, val))

    def in8(self, port: int) -> int:
        if port in (0x21, 0xA1):
            val = self.pic_imr.get(port, 0)
            self.pic_reads.append((port, val))
            return val
        if port == s4.CMOS_DAT:
            return self.cmos.get(self.cmos_idx, 0)
        if port == s4.KBC_CMD:
            return 0x01 if self.kbc_data_q else 0x00
        if port == s4.KBC_DATA:
            return self.kbc_data_q.pop(0) if self.kbc_data_q else 0
        return 0xFF

    def out16(self, port: int, val: int) -> None:
        val &= 0xFFFF
        self.writes.append(("out16", port, val))
        if port in self.pm:
            if port == s4.PM1_STS:
                self.pm[port] &= ~val & 0xFFFF
            else:
                self.pm[port] = val
            if port in (s4.PM1_CNT_REAL, s4.PM1_CNT_FADT) and val & s4.PM1_SLEEP_ENABLE:
                self.powered_off = True
                self.off_writes.append((port, val))
        else:
            self.writes.append(("out16_unknown", port, val))

    def in16(self, port: int) -> int:
        if port in self.pm:
            return self.pm[port] & 0xFFFF
        return 0xFFFF

    def out32(self, port: int, val: int) -> None:
        self.writes.append(("out32", port, val & 0xFFFFFFFF))

    @staticmethod
    def _xlate_store(bar: int) -> int | None:
        """Documented PCI store address window for a config BAR (identity or CPU window).

        Matches the historical Stage-2 mmio_write translation in rv32_stage2_cms.py:
          CPU [0x40000000,0x40300000) -> PCI [0xE8000000,0xE8300000) (+0xA8000000)
          CPU [0x000C0000,0x000E1000) -> identity (VBIOS, 00:14.0 legacy window)
          PCI [0xE8000000,0xE8300000) -> identity
        Returns the PCI bus address at which the device decodes stores, or None.
        """
        if 0x40000000 <= bar < 0x40300000:
            return bar + 0xA8000000
        if 0x000C0000 <= bar < 0x000E1000:
            return bar
        if 0xE8000000 <= bar < 0x8300000 + 0xE8000000:
            return bar
        return None

    def _ohci_bus_bases(self) -> set[int]:
        out = set()
        for bdf in s4.OHCI_BDFS:
            cmd = self.pci.get(bdf | 4, 0)
            if not (cmd & 0x2):          # memory decode off: device ignores MMIO stores
                continue
            bus = self._xlate_store(self.pci.get(bdf | 0x10, 0) & 0xFFFFFFF0)
            if bus is not None:
                out.add(bus)
        return out

    def mmio_write(self, addr: int, val: int) -> None:
        val &= 0xFFFFFFFF
        self.writes.append(("mmio", addr, val))
        base = addr & ~0xFFF
        off = addr & 0xFFF
        if base not in self._ohci_bus_bases():
            return                       # decode disabled / not an OHCI address: no effect
        if off == 0x04:                  # HcControl
            self.mmio[base + 0x04] = val | (0x80 if self.ohci_stuck_hcs else 0)
        elif off == 0x08:                # HcCommandStatus
            if (val & 1) and not self.ohci_stuck_hcr:
                self.mmio[base + 0x08] = 0
                self.mmio[base + 0x04] = (self.mmio.get(base + 0x04, 0) & 0x100) | 0xC0
                self.mmio[base + 0x0C] = 0
                self.mmio[base + 0x10] = 0x80000000
            else:
                self.mmio[base + 0x08] = self.mmio.get(base + 0x08, 0) | val
        elif off == 0x0C:                # HcInterruptStatus (W1C)
            self.mmio[base + 0x0C] = self.mmio.get(base + 0x0C, 0) & ~val
        elif off == 0x10:                # HcInterruptEnable (write-1-to-set)
            self.mmio[base + 0x10] = self.mmio.get(base + 0x10, 0) | val
        elif off == 0x14:                # HcInterruptDisable (write-1-to-clear)
            self.mmio[base + 0x10] = self.mmio.get(base + 0x10, 0) & ~val
        else:
            self.mmio[base + off] = val

    def pci_write(self, cfg: int, val: int) -> None:
        val &= 0xFFFFFFFF
        self.writes.append(("pci", cfg, val))
        reg = cfg & 0xFF
        if reg == 0x04 and cfg in (s4.OHCI_BDFS[0] | 4, s4.OHCI_BDFS[1] | 4):
            self.status_w1c_writes.append(cfg)
        if cfg in (s4.OHCI_BDFS[0] | 4, s4.OHCI_BDFS[1] | 4):
            cmd = val & 0xFFFF
            if self.stuck_decode:
                cmd |= 0x3
            if self.ohci_stuck_bm:
                cmd |= 0x4
            if self.stuck_intx:
                cmd &= ~0x400
            val = (val & 0xFFFF0000) | cmd
        self.pci[cfg] = val

    def pci_write16lo(self, cfg: int, val: int) -> None:
        """Byte-enable 0x3 style low-16 write: high 16 status bits are never written."""
        val &= 0xFFFF
        self.writes.append(("pci16", cfg, val))
        cur = self.pci.get(cfg, 0)
        cmd = val
        if cfg in (s4.OHCI_BDFS[0] | 4, s4.OHCI_BDFS[1] | 4, s4.AUDIO_BDF | 4):
            active = self.stuck_devices is None or cfg in self.stuck_devices
            if active and self.stuck_decode:
                cmd |= cur & 0x3
            if active and self.ohci_stuck_bm:
                cmd |= 0x4
        self.pci[cfg] = (cur & 0xFFFF0000) | cmd

    def pci_read(self, cfg: int) -> int:
        return self.pci.get(cfg, 0xFFFFFFFF)

    # ---- semantic helpers ----
    def log_index(self, event) -> int:
        return self.writes.index(event)

    def cmos_values(self):
        return [self.cmos[r] for r in (s4.CMOS_REG_SEC_ALARM, s4.CMOS_REG_MIN_ALARM,
                                       s4.CMOS_REG_HOUR_ALARM, s4.CMOS_REG_DAY_ALARM)]


def run(c, dev: Vaio, syms: dict[str, int], entry: str, *, tsc: int | None = None,
        max_steps: int = 500_000, stop_on_off: bool = True, stop_at: set[int] | None = None,
        injected_by_step=None, real_status: bool = False) -> str:
    """Execute from `entry` until return/off/spin or budget; intercept hardware labels.
    With `real_status=True` the real `scc_status_byte` runs instead of the test text hook."""
    if tsc is not None:
        c.csrs[(0x4E0, 62)] = tsc & 0xFFFFFFFF
        c.csrs[(0x4E0, 63)] = tsc >> 32
    c.csrs[tm5.LINK] = SENT
    c.pc = syms[entry]
    hook_names = [
        "s4_out8", "s4_in8", "s4_out16", "s4_in16", "s4_out32",
        "s4_mmio_write32", "s4_pci_read32", "s4_pci_write32", "s4_pci_write16lo",
        "s4_delay_us", "scc_status_byte", "scc_a_inject", "io_quiesce",
        "hud_force_draw", "s4_screen_draw"]
    if real_status:
        hook_names.remove("scc_status_byte")
    hooks = {syms[k]: k for k in hook_names}
    if stop_at:
        for n in stop_at:
            hooks[syms[n]] = n
    hooks.setdefault(syms["s4_spin"], "s4_spin")
    start = c.steps
    inject_cb = None
    while c.steps - start < max_steps:
        pc = c.pc
        if pc == SENT:
            return "ret"
        if stop_on_off and dev.powered_off:
            return "off"
        name = hooks.get(pc)
        if name is not None:
            ret = c.read_link()
            if name == "s4_out8":
                dev.out8(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_in8":
                c.regs[R_V0] = dev.in8(c.read_reg(R_A0))
            elif name == "s4_out16":
                dev.out16(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_in16":
                c.regs[R_V0] = dev.in16(c.read_reg(R_A0))
            elif name == "s4_out32":
                dev.out32(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_mmio_write32":
                dev.mmio_write(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_pci_write32":
                dev.pci_write(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_pci_write16lo":
                dev.pci_write16lo(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_pci_read32":
                c.regs[R_V0] = dev.pci_read(c.read_reg(R_A0))
            elif name == "s4_delay_us":
                dev.writes.append(("delay_us", c.read_reg(R_A0)))
            elif name == "scc_status_byte":
                dev.status_text += chr(c.read_reg(R_A0) & 0xFF)
            elif name == "scc_a_inject":
                byte = c.read_reg(R_A0) & 0xFF
                dev.saw_inject = True
                if dev.accept_inject:
                    dev.injected.append(byte)
                    c.regs[R_V0] = 1
                else:
                    c.regs[R_V0] = 0
            elif name == "io_quiesce":
                dev.writes.append(("io_quiesce", dev.quiesce_rc))
                c.regs[R_V0] = dev.quiesce_rc
            elif name in ("hud_force_draw", "s4_screen_draw"):
                dev.redraws += 1
                dev.redraw_text.append(dev.status_text)
            elif name == "s4_spin":
                return "spin"
            elif name == "s4_failed_halt":
                return "failed_halt"
            c.pc = ret
            c.steps += 1
            continue
        try:
            c.step()
        except tm5.Stop as exc:
            if exc.args and exc.args[0] == "unmodeled-port":
                c.steps += 1
                continue
            raise
    return "steps"


def make_cpu(deadline_s: int = 0):
    code, syms = stage2(deadline_s)
    c = Stage2TestCPU(code, bytearray(0x200000), 0, enforce_silicon=True)
    for r in range(62):
        c.regs[r] = 0
    c.regs[R_SP] = STAGE2_STACK_TOP
    return c, syms


def init_cpu(c, syms, *, tsc=5 << 30):
    c.csrs[(0x4E0, 62)] = tsc & 0xFFFFFFFF
    c.csrs[(0x4E0, 63)] = tsc >> 32
    c.csrs[tm5.LINK] = SENT
    c.pc = syms["s4_init"]
    c.steps = 0
    dev = Vaio()
    # s4_init only writes CMS state; run with no interception other than return sentinel.
    while c.pc != SENT and c.steps < 10_000:
        c.step()
    return dev


def status(c) -> int:
    return struct.unpack("<I", c.mem.read(tm5.RAM, A("S4_STATUS"), 4))[0]


def state(c) -> int:
    return struct.unpack("<I", c.mem.read(tm5.RAM, A("S4_STATE"), 4))[0]


def rtc_value(c) -> int:
    return struct.unpack("<I", c.mem.read(tm5.RAM, A("S4_SER_IDX"), 4))[0]


class S4SequenceTests(unittest.TestCase):
    maxDiff = None

    def run_clean(self, dev: Vaio | None = None, *, deadline_s=0, tsc=5 << 30):
        c, syms = make_cpu(deadline_s)
        if dev is None:
            dev = Vaio()
        init_cpu(c, syms, tsc=tsc)
        how = run(c, dev, syms, "s4_guest_shutdown", tsc=tsc)
        return how, dev, c

    def test_clean_shutdown_sequence_and_order(self):
        how, dev, c = self.run_clean()
        self.assertEqual(how, "off")
        self.assertEqual(status(c), s4.S4_ST_CLEAN)
        # Full-screen status redrawn at S4 start and after io_quiesce/OHCI+audio/RTC/PM1;
        # no rendering after final PMU/EC prep before SLP.
        self.assertEqual(dev.redraws, 5)
        self.assertIn("S4:pmu", dev.status_text)
        self.assertIn("S4:ec", dev.status_text)
        log = dev.writes
        self.assertEqual(log[0], ("io_quiesce", 1))
        self.assertIn("S4:cfg-quiesced", dev.status_text)
        # 1b. Chipset interrupt guarantee: both 8259 IMRs written 0xFF and read back 0xFF.
        self.assertEqual(log[1:3], [("out8", 0x21, 0xFF), ("out8", 0xA1, 0xFF)])
        self.assertEqual(dev.pic_imr, {0x21: 0xFF, 0xA1: 0xFF})
        self.assertEqual(dev.pic_reads, [(0x21, 0xFF), (0xA1, 0xFF)])
        # 2. Historical open-loop OHCI stop stores at the documented store addresses,
        #    HcInterruptDisable + RootHub power-off + HcControl=USBRESET + HcCommandStatus=HCR.
        self.assertIn(("mmio", 0xE8103014, 0xFFFFFFFF), log)
        self.assertIn(("mmio", 0xE8103050, 1), log)
        self.assertIn(("mmio", 0xE8103054, 0x200), log)
        self.assertIn(("mmio", 0xE8103058, 0x200), log)
        self.assertIn(("mmio", 0xE810305C, 0x200), log)
        self.assertIn(("mmio", 0xE8103004, 0), log)
        self.assertIn(("mmio", 0xE8103008, 1), log)
        self.assertIn(("mmio", 0x000E0050, 1), log)
        self.assertIn(("mmio", 0x000E0004, 0), log)
        self.assertIn(("mmio", 0x000E0008, 1), log)
        self.assertFalse(any(e[0] == "mmio" for e in log if e[1] not in
                             (0xE8103014, 0xE8103050, 0xE8103054, 0xE8103058, 0xE810305C,
                              0xE8103004, 0xE8103008, 0x000E0014, 0x000E0050, 0x000E0054,
                              0x000E0058, 0x000E005C, 0x000E0004, 0x000E0008)))
        # Stop stores happen while memory decode is still enabled (model ignores stores
        # once MEM decode is off): all listed stores above were effective.
        self.assertEqual(dev.mmio[0xE8103008] & 0, 0)  # HCR self-cleared in model
        self.assertEqual(dev.mmio[0xE8103004] & 0x5FF, 0xC0)  # model HCR leaves SUSPEND
        # 3. Config-space quiesce gate for both OHCI: low16 write only, decode/BM clear,
        #    other command bits preserved, verified by readback, high16 status never written.
        for bdf in s4.OHCI_BDFS:
            self.assertIn(("pci16", bdf | 4, 0x0010), log)   # 0x0017 & ~7
            self.assertEqual(dev.pci[bdf | 4] & 0xFFFF, 0x0010)
            self.assertEqual(dev.pci[bdf | 4] >> 16, 0x0210)  # status unchanged
        self.assertEqual(dev.status_w1c_writes, [])
        # 4. ALi M5451 audio: stop channels while I/O decode enabled, then same config gate.
        for port, val in ((0x1884, 0xFFFFFFFF), (0x18A4, 0), (0x1898, 0xFFFFFFFF),
                          (0x18B0, 0x00008C00)):
            self.assertIn(("out32", port, val), log)
        self.assertIn(("pci16", s4.AUDIO_BDF | 4, 0x0000), log)   # 0x0005 & ~7
        self.assertEqual(dev.pci[s4.AUDIO_BDF | 4] & 0xFFFF, 0x0000)
        # Bounded drain (delay_us >= 5000) sits between last audio store and its cmd gate.
        last_out32 = max(i for i, e in enumerate(log) if e[0] == "out32")
        aud_cmd = log.index(("pci16", s4.AUDIO_BDF | 4, 0x0000))
        self.assertTrue(any(e[0] == "delay_us" and e[1] >= 5000
                            for e in log[last_out32 + 1:aud_cmd]))
        # OHCI stores were each followed by a bounded drain via s4_mmio_write32 itself
        # (sr8 poll + FLUSHB + FENCE inside the wrapper), then explicit settle delays.
        self.assertIn(("delay_us", 200000), log)
        # 5. RTC alarm: seconds/minutes/hours/day + alarm-on, verified
        cmos = [e for e in log if e[0] == "cmos"]
        self.assertEqual(cmos, [
            ("cmos", 0x01, 0x48), ("cmos", 0x03, 0x34), ("cmos", 0x05, 0x12),
            ("cmos", 0x0D, 0x80 | 0x23), ("cmos", 0x0B, 0x22),
        ])
        self.assertIn(("out16", 0x8000, 0x8400), log)
        self.assertIn(("out16", 0x8002, 0x0420), log)
        for event in (("pci", s4.PMU_GP14_REG, 0x00FC1234),
                      ("pci", s4.PMU_S4_BC_REG, 0x80000000),
                      ("pci", s4.PMU_S4_80_REG, 0x1B000000),
                      ("kbc_cmd", 0xB1), ("kbc_cmd", 0xBE), ("kbc_data", 0x90),
                      ("kbc_data", 0x04)):
            self.assertIn(event, log)
        self.assertEqual(dev.off_writes, [(0x8004, 0x3001)])
        self.assertEqual(log[-2:], [("out16", 0x8004, 0x1001), ("out16", 0x8004, 0x3001)])
        # Ordering: io quiesce < OHCI stop stores < OHCI cmd gate < audio stop < audio
        # cmd gate < RTC alarm < PM1 wake < PMU < EC < S4 entry.
        order = [
            log.index(("io_quiesce", 1)),
            log.index(("out8", 0x21, 0xFF)),
            log.index(("mmio", 0xE8103050, 1)),
            min(i for i, e in enumerate(log) if e[0] == "pci16" and
                e[1] == (s4.OHCI_BDFS[0] | 4)),
            log.index(("out32", 0x1884, 0xFFFFFFFF)),
            min(i for i, e in enumerate(log) if e[0] == "pci16" and
                e[1] == (s4.AUDIO_BDF | 4)),
            log.index(("cmos", 0x01, 0x48)),
            log.index(("out16", 0x8002, 0x0420)),
            log.index(("pci", s4.PMU_GP14_REG, 0x00FC1234)),
            log.index(("kbc_cmd", 0xBE)),
            log.index(("out16", 0x8004, 0x3001)),
        ]
        self.assertEqual(order, sorted(order))

    def test_pci_config_engine_control_bytes(self):
        # local6[0x13] command byte: 0xA0|be for reads, 0xB0|be for writes (docs
        # TM5800-REAL-SILICON-QUIRKS 4.1).  The command register write uses byte enables
        # 0x3 (low 16 only) so the upper 16-bit status/W1C half is never written.
        self.assertEqual(s4.PCI_CFG_READ_CTRL, 0xAF)
        self.assertEqual(s4.PCI_CFG_WRITE_CTRL, 0xBF)
        self.assertEqual(s4.PCI_CFG_WRITE16_CTRL, 0xB3)
        self.assertEqual(s4.PCI_CFG_WRITE16_CTRL & 0x0F, 0x3)
        self.assertEqual((s4.PCI_CFG_WRITE16_CTRL >> 4) & 0x0F, 0xB)

    def test_ohci_bar_forms_and_documented_store_windows(self):
        cases = [
            (0xE8103000, 0xE8103050),   # bus address: identity store window
            (0x40103000, 0xE8103050),   # CPU window: +0xA8000000 translation
            (0x000E0000, 0x000E0050),   # legacy 00:14.0 window: identity
        ]
        for bar, store in cases:
            with self.subTest(bar=hex(bar)):
                dev = Vaio()
                dev.pci[s4.OHCI_BDFS[0] | 0x10] = bar
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "off")
                self.assertIn(("mmio", store, 1), dev.writes)
        # Outside every documented window: abort before any stores.
        for bar in (0x12345000, 0xD0000000, 0x40300000, 0xE8300000, 0x000B0000, 0x00100000):
            with self.subTest(out_of_window=hex(bar)):
                dev = Vaio()
                dev.pci[s4.OHCI_BDFS[0] | 0x10] = bar
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertFalse(any(e[0] == "mmio" for e in dev.writes))
                self.assertEqual(dev.off_writes, [])

    def test_ohci_cmd_gate_preserves_other_bits_and_status_high16(self):
        dev = Vaio()
        # Preexisting command bits: IO(0), MEM(1), BM(2), SERR(8), PARITY(6), INTx(10)=0.
        dev.pci[s4.OHCI_BDFS[0] | 4] = 0x02910157
        dev.pci[s4.OHCI_BDFS[1] | 4] = 0x00000017
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        # 0x0157 & ~7 = 0x0150 (IO/MEM/BM cleared, SERR/parity etc kept, no bit10 demand)
        self.assertEqual(dev.pci[s4.OHCI_BDFS[0] | 4] & 0xFFFF, 0x0150)
        self.assertEqual(dev.pci[s4.OHCI_BDFS[0] | 4] >> 16, 0x0291)
        self.assertEqual(dev.pci[s4.OHCI_BDFS[1] | 4] & 0xFFFF, 0x0010)
        self.assertFalse(any(e[2] & 0x400 for e in dev.writes if e[0] == "pci16"))
        self.assertEqual(dev.status_w1c_writes, [])
        self.assertTrue(all(e[0] != "pci" for e in dev.writes if e[1] in
                            (s4.OHCI_BDFS[0] | 4, s4.OHCI_BDFS[1] | 4)))

    def test_ohci_stuck_decode_or_busmaster_aborts_without_poweroff(self):
        for attr in ("stuck_decode", "ohci_stuck_bm"):
            with self.subTest(attr=attr):
                dev = Vaio()
                setattr(dev, attr, True)
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertFalse(dev.powered_off)
                self.assertEqual(dev.off_writes, [])
                self.assertIn("O" + "HCI BDF=80007800 BAR=E8103000", dev.status_text)
                self.assertIn("CHK=00000005", dev.status_text)
                self.assertIn("S4:abort-ohci", dev.redraw_text[-1])
                self.assertFalse(any(e[0] == "pci" and e[1] == s4.PMU_GP14_REG
                                     for e in dev.writes))
                # No RTC alarm/PM1/PMU/EC/S4 writes happened.
                self.assertFalse(any(e[0] == "cmos" for e in dev.writes))
                self.assertFalse(any(e[0] == "out16" and e[1] in
                                     (s4.PM1_STS, s4.PM1_EN, s4.PM1_CNT_REAL,
                                      s4.PM1_CNT_FADT) for e in dev.writes))

    def test_ohci_missing_or_invalid_config_aborts_before_any_store(self):
        for label, key, value in (
            ("id0", s4.OHCI_BDFS[0] | 0x00, 0xFFFFFFFF),
            ("id1", s4.OHCI_BDFS[1] | 0x00, 0xFFFFFFFF),
            ("bar0 zero", s4.OHCI_BDFS[0] | 0x10, 0x00000000),
            ("bar0 io", s4.OHCI_BDFS[0] | 0x10, 0x00000001),
            ("bar1 all-f", s4.OHCI_BDFS[1] | 0x10, 0xFFFFFFF0),
            ("bar1 window", s4.OHCI_BDFS[1] | 0x10, 0x12345000),
            ("decode off", s4.OHCI_BDFS[0] | 4, 0x02100015),
        ):
            with self.subTest(label=label):
                dev = Vaio()
                dev.pci[key] = value
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertFalse(dev.powered_off)
                self.assertEqual(dev.off_writes, [])
                self.assertFalse(any(e[0] == "mmio" for e in dev.writes))
                self.assertFalse(any(e[0] == "pci16" for e in dev.writes))
                self.assertIn("S4:abort-ohci", dev.redraw_text[-1])

    def test_ohci_diagnostics_report_bdf_bar_check_and_values(self):
        cases = [
            ("id", {s4.OHCI_BDFS[0] | 0x00: 0xFFFFFFFF}, (), "abort",
             "OHCI BDF=80007800 BAR=00000000\nCHK=00000001 V1=FFFFFFFF V2=523710B9\n"),
            ("bar zero", {s4.OHCI_BDFS[0] | 0x10: 0,}, (), "abort",
             "OHCI BDF=80007800 BAR=00000000\nCHK=00000002 V1=00000000 V2=00000000\n"),
            ("bar io", {s4.OHCI_BDFS[0] | 0x10: 0x00000001}, (), "abort",
             "OHCI BDF=80007800 BAR=00000000\nCHK=00000002 V1=00000000 V2=00000000\n"),
            ("bar window", {s4.OHCI_BDFS[0] | 0x10: 0x12345000}, (), "abort",
             "OHCI BDF=80007800 BAR=12345000\nCHK=00000003 V1=12345000 V2=00000000\n"),
            ("decode off", {s4.OHCI_BDFS[0] | 4: 0x02100015}, (), "abort",
             "OHCI BDF=80007800 BAR=E8103000\nCHK=00000004 V1=00000015 V2=00000002\n"),
            ("stuck decode", {}, ("stuck_decode",), "abort",
             "OHCI BDF=80007800 BAR=E8103000\nCHK=00000005 V1=00000013 V2=00000010\n"),
            ("stuck bm", {}, ("ohci_stuck_bm",), "abort",
             "OHCI BDF=80007800 BAR=E8103000\nCHK=00000005 V1=00000014 V2=00000010\n"),
        ]
        for label, overrides, flags, outcome, expected in cases:
            with self.subTest(label=label):
                dev = Vaio()
                dev.pci.update(overrides)
                for flag in flags:
                    setattr(dev, flag, True)
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "off" if outcome == "degraded" else "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertIn(expected, dev.status_text)
                self.assertIn("S4:abort-ohci", dev.redraw_text[-1])

    def test_ohci_diag_real_status_text_preserves_values(self):
        # Execute the real scc_status_byte / s4_status_hex32 path (no test hook) and decode
        # the SCC text ring: BDF/BAR/CHK/V1/V2 must print exactly as stored even though
        # scc_status_byte clobbers V3/TMP/TMP2/scratch.
        c, syms = make_cpu(0)
        dev = Vaio()
        dev.pci[s4.OHCI_BDFS[0] | 0x10] = 0x12345000   # out-of-window BAR -> CHK3
        init_cpu(c, syms, tsc=5 << 30)
        off = QCFG_ADDR + QCFG_OFF["flags"]
        c.guest_ram[off:off + 4] = struct.pack("<I", QCFG_F_HUD)
        how = run(c, dev, syms, "s4_guest_shutdown", tsc=5 << 30, real_status=True)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
        rows = []
        for line in range(qio.SCC_TXT_LINES):
            n = struct.unpack("<I", c.mem.read(tm5.RAM, qio.SCC_TXT_LEN + 4 * line, 4))[0]
            n = min(n, qio.SCC_TXT_COLS)
            raw = c.mem.read(tm5.RAM, qio.SCC_TXT_GRID + 4 * qio.SCC_TXT_COLS * line, 4 * n)
            cells = struct.unpack(f"<{n}I", raw) if n else ()
            rows.append("".join(chr(x & 0xFF) for x in cells))
        text = "\n".join(rows)
        self.assertIn("OHCI BDF=80007800 BAR=12345000", text)
        self.assertIn("CHK=00000003 V1=12345000 V2=00000000", text)
        self.assertIn("S4:abort-ohci", text)

    def test_present_audio_invalid_bar_or_id_aborts_before_io(self):
        for label, key, value in (
            ("zero bar", s4.AUDIO_BDF | 0x10, 0x00000000),
            ("not io bar", s4.AUDIO_BDF | 0x10, 0x00001800),
            ("out of range", s4.AUDIO_BDF | 0x10, 0x0001FF01),
            ("unexpected id", s4.AUDIO_BDF | 0x00, 0x12345678),
        ):
            with self.subTest(label=label):
                dev = Vaio()
                dev.pci[key] = value
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_AUDIO)
                self.assertFalse(dev.powered_off)
                self.assertEqual(dev.off_writes, [])
                self.assertFalse(any(e[0] == "out32" for e in dev.writes))
                self.assertIn("S4:abort-audio", dev.redraw_text[-1])
                self.assertFalse(any(e[0] == "pci" and e[1] == s4.PMU_GP14_REG
                                     for e in dev.writes))

    def test_audio_stuck_decode_busmaster_or_intx_aborts(self):
        for attr in ("stuck_decode", "ohci_stuck_bm"):
            with self.subTest(attr=attr):
                dev = Vaio()
                dev.stuck_devices = {s4.AUDIO_BDF | 4}   # OHCI gate passes; audio gate fails
                setattr(dev, attr, True)
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_AUDIO)
                self.assertFalse(dev.powered_off)
                self.assertEqual(dev.off_writes, [])
                self.assertIn("AUDIO BDF=80003000 BAR=00001800", dev.status_text)
                self.assertIn("CHK=00000005", dev.status_text)
                self.assertIn("S4:abort-audio", dev.redraw_text[-1])
                self.assertFalse(any(e[0] == "cmos" for e in dev.writes))
                self.assertFalse(any(e[0] == "out16" and e[1] in
                                     (s4.PM1_STS, s4.PM1_EN, s4.PM1_CNT_REAL,
                                      s4.PM1_CNT_FADT) for e in dev.writes))

    def test_audio_bar_comes_from_pci_config(self):
        dev = Vaio()
        dev.pci[s4.AUDIO_BDF | 0x10] = 0x00001A01
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        for port, val in ((0x1A84, 0xFFFFFFFF), (0x1AA4, 0), (0x1A98, 0xFFFFFFFF),
                          (0x1AB0, 0x00008C00)):
            self.assertIn(("out32", port, val), dev.writes)
        self.assertNotIn(("out32", 0x1884, 0xFFFFFFFF), dev.writes)
        self.assertEqual(dev.pci[s4.AUDIO_BDF | 4] & 0xFFFF, 0)  # decode+BM cleared

    def test_audio_absent_is_not_fatal(self):
        class NoAudio(Vaio):
            def __init__(self):
                super().__init__()
                self.pci[s4.AUDIO_BDF | 0x00] = 0xFFFFFFFF
        dev = NoAudio()
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertFalse(any(e[0] == "out32" for e in dev.writes))
        self.assertFalse(any(e[0] == "pci16" and e[1] == (s4.AUDIO_BDF | 4)
                             for e in dev.writes))

    def test_pic_mask_stuck_or_unreadable_aborts_without_poweroff(self):
        dev = Vaio()
        dev.pic_stuck = True
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_IRQ)
        self.assertFalse(dev.powered_off)
        self.assertEqual(dev.off_writes, [])
        self.assertIn("PIC M=000000FE S=000000FF", dev.status_text)
        self.assertIn("S4:abort-irq", dev.redraw_text[-1])
        # PIC gate precedes any OHCI/audio/MMIO/RTC work.
        self.assertFalse(any(e[0] in ("mmio", "pci16", "cmos", "out32") for e in dev.writes))
        self.assertFalse(any(e[0] == "out16" and e[1] in
                             (s4.PM1_STS, s4.PM1_EN, s4.PM1_CNT_REAL,
                              s4.PM1_CNT_FADT) for e in dev.writes))

    def test_alarm_carries_and_midnight_zeroes_day(self):
        # cmos_values() is (seconds, minutes, hours, day-alarm) alarm bytes.
        cases = [
            ((0x09, 0x59, 0x55), 0x31, [0x03, 0x00, 0x10, 0x80 | 0x31]),
            ((0x19, 0x09, 0x52), 0x31, [0x00, 0x10, 0x19, 0x80 | 0x31]),
            ((0x23, 0x59, 0x59), 0x31, [0x07, 0x00, 0x00, 0x80]),
        ]
        for now, day, want in cases:
            with self.subTest(now=now):
                how, dev, c = self.run_clean(Vaio(time=now, day=day))
                self.assertEqual(how, "off")
                self.assertEqual(dev.cmos_values(), want)

    def test_alarm_binary_and_12hour_formats(self):
        # binary 24-hour: 10:20:05 +8 = 10:20:13 (no BCD conversion)
        dev = Vaio(time=(0x0A, 0x14, 0x05), day=0x15, fmt=0x06)
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(dev.cmos_values(), [13, 20, 10, 0x80 | 0x15])
        self.assertEqual(dev.cmos[0x0B], 0x26)
        # 12-hour BCD: 09:59:55 PM = 21:59:55 -> +8 = 22:00:03 = 10:00:03 PM
        dev = Vaio(time=(0x89, 0x59, 0x55), day=0x23, fmt=0x00)
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(dev.cmos_values(), [0x03, 0x00, 0x90, 0x80 | 0x23])
        self.assertEqual(dev.cmos[0x0B], 0x20)
        # 12-hour BCD noon 12:00:00 PM -> +8 = 12:00:08 PM
        dev = Vaio(time=(0x92, 0x00, 0x00), day=0x05, fmt=0x00)
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(dev.cmos_values(), [0x08, 0x00, 0x92, 0x80 | 0x05])

    def test_rtc_readback_failure_aborts_without_poweroff(self):
        dev = Vaio()
        dev.cmos_stuck.add(0x01)
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_RTC)
        self.assertFalse(dev.powered_off)
        self.assertEqual(dev.off_writes, [])
        self.assertIn("S4:abort-rtc", dev.status_text)
        self.assertIn("S4:cfg-quiesced", dev.status_text)
        self.assertGreaterEqual(dev.redraws, 4)   # start, q, cfg-quiesced, abort-rtc
        self.assertIn("S4:abort-rtc", dev.redraw_text[-1])
        # Must not even have enabled PM1 wake or touched PMU/S4 after RTC failure
        self.assertNotIn(("out16", 0x8002, 0x0420), dev.writes)
        self.assertFalse(any(e[0] == "pci" and e[1] == s4.PMU_GP14_REG for e in dev.writes))

    def test_flush_failure_aborts_before_any_poweroff_proof(self):
        dev = Vaio()
        dev.quiesce_rc = 0
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_FLUSH)
        self.assertFalse(dev.powered_off)
        # No OHCI/audio/RTC/PM1/PMU/S4 writes after failed flush proof
        self.assertEqual(dev.writes[0], ("io_quiesce", 0))
        self.assertFalse(any(e[0] == "mmio" for e in dev.writes))
        self.assertFalse(any(e[0] == "cmos" for e in dev.writes))
        self.assertEqual(dev.off_writes, [])
        self.assertIn("S4:abort-flush", dev.status_text)
        self.assertEqual(dev.redraws, 2)          # S4 start + abort-flush
        self.assertIn("S4:abort-flush", dev.redraw_text[-1])

    def test_pm1_port_selection_prefers_real_8004_and_falls_back_8086(self):
        how, dev, c = self.run_clean()
        self.assertEqual(how, "off")
        self.assertEqual(dev.off_writes[0][0], 0x8004)
        # 0x8004 floating (SMM off) -> use FADT 0x8086 when it has SCI_EN
        dev = Vaio()
        dev.pm[s4.PM1_CNT_REAL] = 0xFFFF
        dev.pm[s4.PM1_CNT_FADT] = 0x0001
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(dev.off_writes, [(0x8086, 0x3001)])
        self.assertIn(("out16", 0x8086, 0x1001), dev.writes)

    def test_pm1_invalid_aborts_without_poweroff(self):
        for real, fadt in ((0xFFFF, 0xFFFF), (0x0000, 0xFFFE), (0x0000, 0x0000)):
            with self.subTest(real=real, fadt=fadt):
                dev = Vaio()
                dev.pm[s4.PM1_CNT_REAL] = real
                dev.pm[s4.PM1_CNT_FADT] = fadt
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_PM1)
                self.assertEqual(dev.off_writes, [])
                self.assertIn("S4:abort-pm1", dev.status_text)
                # Exact diagnostic: both CNT candidates and STS are printed; EN fields are
                # EEEE (not reached) because the CNT/SCI_EN gate failed first.
                c4 = f"{real:04X}"
                c6 = f"{fadt:04X}"
                self.assertIn(f"P CNT 8004={c4} 8086={c6} STS=EEEE", dev.status_text)
                self.assertIn("P EN b=EEEE w=EEEE a=EEEE a2=EEEE P=EEEE", dev.status_text)

    def test_pm1_wake_enable_readback_failure_aborts(self):
        # Model that ignores PM1_EN RTC_EN write
        class NoWake(Vaio):
            def out16(self, port, val):
                if port == s4.PM1_EN:
                    self.writes.append(("out16", port, val & 0xFFFF))
                    return
                super().out16(port, val)
        dev = NoWake()
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_PM1)
        self.assertEqual(dev.off_writes, [])
        # Diagnostic shows both CNT candidates, STS readback after clear, and EN before/
        # written/immediate-after/delayed-after plus the selected port.
        self.assertIn("P CNT 8004=0001 8086=FFFF STS=0000", dev.status_text)
        self.assertIn("P EN b=0020 w=0420 a=0020 a2=0020 P=8004", dev.status_text)
        self.assertIn("S4:abort-pm1", dev.redraw_text[-1])

    def test_pm1_delayed_enable_readback_accepted(self):
        # Model where PM1_EN only reflects RTC_EN on the second (1 ms delayed) read.
        class SlowWake(Vaio):
            def __init__(self):
                super().__init__()
                self.pending = None
                self.reads = 0
            def out16(self, port, val):
                if port == s4.PM1_EN:
                    self.writes.append(("out16", port, val & 0xFFFF))
                    self.pending = val & 0xFFFF
                    return
                super().out16(port, val)
            def in16(self, port):
                if port == s4.PM1_EN:
                    self.reads += 1
                    if self.reads == 3 and self.pending is not None:
                        self.pm[port] = self.pending
                    return self.pm[port] & 0xFFFF
                return super().in16(port)
        dev = SlowWake()
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(dev.off_writes, [(0x8004, 0x3001)])
        self.assertEqual(dev.reads, 3)

    def test_pmu_prep_failure_aborts(self):
        class BadPmu(Vaio):
            def pci_write(self, cfg, val):
                if cfg == s4.PMU_GP14_REG:
                    super().pci_write(cfg, val | 0x00030000)
                else:
                    super().pci_write(cfg, val)
        dev = BadPmu()
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_PMU)
        self.assertEqual(dev.off_writes, [])
        self.assertIn("S4:abort-pmu", dev.status_text)

    def test_s4_not_powering_off_arms_3s_watchdog_as_emergency(self):
        c, syms = make_cpu(0)
        dev = Vaio()
        init_cpu(c, syms)
        how = run(c, dev, syms, "s4_guest_shutdown", stop_on_off=False,
                  stop_at={"s4_spin"})
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_EMERGENCY)
        wdt = [e for e in dev.writes if e[0] == "pci" and e[1] == s4.PMU_WDT_REG]
        self.assertTrue(wdt, "emergency watchdog was not armed")
        self.assertEqual(wdt[-1][2], 0x82000043)  # preserves bit31, reset enable + seconds + 3 s
        self.assertIn("S4:emergency", dev.status_text)
        self.assertIn("S4:emergency", dev.redraw_text[-1])

    def test_rtc_uip_timeout_aborts_without_poweroff(self):
        dev = Vaio()
        dev.cmos[s4.CMOS_REG_A] = 0xA6   # UIP stuck set
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_RTC)
        self.assertEqual(dev.off_writes, [])
        self.assertIn("S4:abort-rtc", dev.status_text)

    def test_pmu_id_mismatch_aborts_without_poweroff(self):
        class BadId(Vaio):
            def __init__(self):
                super().__init__()
                self.pci[s4.PMU_BDF] = 0x12345678
        dev = BadId()
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_PMU)
        self.assertEqual(dev.off_writes, [])
        self.assertIn("S4:abort-pmu", dev.status_text)
        self.assertGreaterEqual(dev.redraws, 3)


class DeadlineTests(unittest.TestCase):
    def _cpu(self, deadline_s=5):
        c, syms = make_cpu(deadline_s)
        dev = Vaio()
        init_cpu(c, syms, tsc=5 << 30)
        return c, syms, dev

    def poll(self, c, syms, dev, tsc):
        how = run(c, dev, syms, "s4_poll", tsc=tsc, max_steps=50_000)
        self.assertEqual(how, "ret")

    @staticmethod
    def at(start_ticks: int, delta_ticks: int) -> int:
        """Raw 64-bit TSC whose >>20 low word is start_ticks+delta (mod 2^32)."""
        return ((start_ticks + delta_ticks) & 0xFFFFFFFF) << 20

    START_TICKS = (5 << 30) >> 20

    def test_before_deadline_is_silent(self):
        c, syms, dev = self._cpu(5)
        start = self.START_TICKS
        self.poll(c, syms, dev, self.at(start, s4.deadline_ticks(5) - 10))
        self.assertEqual(state(c), s4.S4_S_IDLE)
        self.assertEqual(dev.injected, [])
        self.assertEqual(dev.writes, [])

    def test_deadline_injects_serial_shutdown_then_waits_for_via2(self):
        c, syms, dev = self._cpu(5)
        start = self.START_TICKS
        t = self.at(start, s4.deadline_ticks(5) + 1)
        self.poll(c, syms, dev, t)
        self.assertEqual(state(c), s4.S4_S_REQ)
        self.assertEqual(status(c), s4.S4_ST_DEADLINE_REQ)
        self.assertEqual(dev.injected, [ord("s")])  # first byte accepted on the trigger poll
        # Each later poll injects the next byte once the ESCC RX register is free.
        for _ in range(20):
            self.poll(c, syms, dev, t)
            if len(dev.injected) == len(s4.SERIAL_SHUTDOWN_CMD):
                break
        self.assertEqual(bytes(dev.injected), s4.SERIAL_SHUTDOWN_CMD)
        self.assertIn("S4:deadline", dev.status_text)
        # Still waiting inside grace: no poweroff/PM1 writes
        self.assertFalse(dev.powered_off)
        # Guest init finishes its drain and writes VIA2 poweroff -> clean-deadline S4
        how = run(c, dev, syms, "s4_guest_shutdown", tsc=t)
        self.assertEqual(how, "off")
        self.assertEqual(status(c), s4.S4_ST_CLEAN_DEADLINE)
        self.assertIn("S4:clean-deadline", dev.status_text)

    def test_busy_receiver_does_not_advance_command_index(self):
        c, syms, dev = self._cpu(5)
        start = self.START_TICKS
        t = self.at(start, s4.deadline_ticks(5) + 1)
        dev.accept_inject = False
        self.poll(c, syms, dev, t)
        for _ in range(5):
            self.poll(c, syms, dev, t)
        self.assertEqual(dev.injected, [])
        self.assertEqual(rtc_value(c), 0)
        self.assertEqual(status(c), s4.S4_ST_DEADLINE_REQ)

    def test_grace_timeout_marks_failure_and_late_clean_is_accepted(self):
        c, syms, dev = self._cpu(5)
        start = self.START_TICKS
        t = self.at(start, s4.deadline_ticks(5) + 1)
        self.poll(c, syms, dev, t)
        for _ in range(10):
            self.poll(c, syms, dev, t)
        self.assertEqual(bytes(dev.injected), s4.SERIAL_SHUTDOWN_CMD)
        after_grace = self.at(start, s4.deadline_ticks(5) + s4.deadline_ticks(s4.S4_GRACE_SECONDS) + 2)
        self.poll(c, syms, dev, after_grace)
        self.assertEqual(state(c), s4.S4_S_FAILED)
        self.assertEqual(status(c), s4.S4_ST_TIMEOUT)
        self.assertFalse(dev.powered_off)
        self.assertNotIn(("io_quiesce", 1), dev.writes)
        self.assertIn("S4:timeout", dev.status_text)
        self.assertIn("S4:timeout", dev.redraw_text[-1])
        # No forced/unclean S4 on timeout, but a later clean VIA2 is accepted as late clean
        # and still has to pass the flush proof before any S4 entry.
        how = run(c, dev, syms, "s4_guest_shutdown", tsc=after_grace)
        self.assertEqual(how, "off")
        self.assertTrue(dev.powered_off)
        self.assertEqual(status(c), s4.S4_ST_CLEAN_LATE)
        self.assertIn(("io_quiesce", 1), dev.writes)
        self.assertIn("S4:clean-late", dev.status_text)
        self.assertEqual(dev.off_writes, [(s4.PM1_CNT_REAL, 0x3001)])

    def test_late_clean_flush_failure_aborts_without_poweroff(self):
        c, syms, dev = self._cpu(5)
        start = self.START_TICKS
        self.poll(c, syms, dev, self.at(start, s4.deadline_ticks(5) + 1))
        t = self.at(start, s4.deadline_ticks(5) + s4.deadline_ticks(s4.S4_GRACE_SECONDS) + 2)
        self.poll(c, syms, dev, t)
        self.assertEqual(status(c), s4.S4_ST_TIMEOUT)
        dev.quiesce_rc = 0
        how = run(c, dev, syms, "s4_guest_shutdown", tsc=t)
        self.assertEqual(how, "spin")
        self.assertFalse(dev.powered_off)
        self.assertEqual(dev.off_writes, [])
        self.assertEqual(status(c), s4.S4_ST_ABORT_FLUSH)
        self.assertIn("S4:clean-late", dev.status_text)
        self.assertIn("S4:abort-flush", dev.status_text)

    def test_deadline_and_grace_survive_tsc20_32bit_wrap(self):
        start_ticks = 0xFFFFFFE0
        self.assertGreater(start_ticks + s4.deadline_ticks(5) + s4.deadline_ticks(30), 0xFFFFFFFF)
        c, syms = make_cpu(5)
        dev = Vaio()
        init_cpu(c, syms, tsc=start_ticks << 20)
        # 10 ticks before the deadline, after the low-32 wrap has occurred.
        self.poll(c, syms, dev, self.at(start_ticks, s4.deadline_ticks(5) - 10))
        self.assertEqual(state(c), s4.S4_S_IDLE)
        self.assertEqual(dev.injected, [])
        # Crossing the deadline succeeds modulo 2^32.
        t = self.at(start_ticks, s4.deadline_ticks(5) + 1)
        self.poll(c, syms, dev, t)
        self.assertEqual(state(c), s4.S4_S_REQ)
        self.assertEqual(status(c), s4.S4_ST_DEADLINE_REQ)
        self.assertEqual(dev.injected, [ord("s")])
        # Grace still counts elapsed, not absolute wrapped "now < grace".
        self.poll(c, syms, dev, self.at(start_ticks, s4.deadline_ticks(5) + 100))
        self.assertEqual(state(c), s4.S4_S_REQ)
        self.poll(c, syms, dev, self.at(
            start_ticks, s4.deadline_ticks(5) + s4.deadline_ticks(30) + 2))
        self.assertEqual(state(c), s4.S4_S_FAILED)
        self.assertEqual(status(c), s4.S4_ST_TIMEOUT)
        self.assertFalse(dev.powered_off)

    def test_no_deadline_build_is_disabled(self):
        c, syms, dev = self._cpu(0)
        t = 999 << 30
        self.poll(c, syms, dev, t)
        self.assertEqual(state(c), s4.S4_S_IDLE)
        self.assertEqual(dev.writes, [])


class QuiesceTests(unittest.TestCase):
    def _cpu(self):
        code, syms = stage2(0)
        c = Stage2TestCPU(code, bytearray(0x200000), 0)
        for r in range(62):
            c.regs[r] = 0
        c.regs[R_SP] = STAGE2_STACK_TOP
        c.csrs[tm5.LINK] = SENT
        return c, syms

    @staticmethod
    def _write(c, addr: int, data: bytes) -> None:
        region, off = c.mem.locate(tm5.RAM, addr, len(data))
        region[off:off + len(data)] = data

    @staticmethod
    def _read(c, addr: int, n: int) -> bytes:
        return c.mem.read(tm5.RAM, addr, n)

    def _run_leaf(self, label: str, regs: dict[int, int]) -> Stage2TestCPU:
        c, syms = self._cpu()
        c.csrs[(0x460, 8)] = 8          # sr8: PCI posted-write FIFO ready
        c.csrs[tm5.LINK] = SENT
        for r, v in regs.items():
            c.regs[r] = v
        c.pc = syms[label]
        c.steps = 0
        while c.pc != SENT and c.steps < 2000:
            c.step()
        self.assertEqual(c.pc, SENT, f"{label} did not return (pc={c.pc:#x})")
        return c

    def test_native_mmio_write_wrapper_instruction_plumbing(self):
        # Executes the real generated VLIW instructions for s4_mmio_write32
        # (sr8 poll + ST d=25 #86a store + FLUSHB + FENCE + ret) with no label
        # interception to verify argument/result plumbing and register preservation.
        # LIMITATION: the store is recorded by the interpreter's vram_writes list; this checks
        # instruction plumbing, not physical PCI routing.  There is deliberately no x=17 PCI
        # read wrapper test: op=0x40 x=17 is a ROM/flash-context load (ld.rom), not a verified
        # native PCI MMIO read.
        mmio = 0xE8103050
        markers = {R_M0: 0x11110000, R_M1: 0x22220000, R_M2: 0x33330000,
                   R_M3: 0x44440000, R_M4: 0x55550000, R_M5: 0x66660000,
                   R_A2: 0xA2A2A2A2, R_V1: 0x0BADF00D, R_V2: 0x13572468,
                   R_TMP2: 0x77770000}
        c, syms = self._cpu()
        c.csrs[(0x460, 8)] = 8
        c.csrs[tm5.LINK] = SENT
        c.vram_writes.clear()
        for r, v in markers.items():
            c.regs[r] = v
        c.regs[R_A0] = mmio
        c.regs[R_A1] = 0xA5A5A5A5
        c.pc = syms["s4_mmio_write32"]
        c.steps = 0
        while c.pc != SENT and c.steps < 2000:
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(c.vram_writes, [(mmio, 4, 0xA5A5A5A5)])
        for r in (R_M0, R_M1, R_M2, R_M3, R_M4, R_M5, R_A2, R_V1, R_V2):
            self.assertEqual(c.regs[r], markers[r], f"reg {r} clobbered by write32")
        self.assertEqual(c.regs[R_A0], mmio)
        self.assertEqual(c.regs[R_A1], 0xA5A5A5A5)

    def test_s4_redraw_preserves_s4_state_and_work_scratch(self):
        c, syms = make_cpu(0)
        dev = Vaio()
        init_cpu(c, syms)
        fields = {"S4_STATE": 2, "S4_STATUS": 0x12345678, "S4_DEADLINE": 0x0BADF00D,
                  "S4_GRACE": 0x55AA55AA}
        for name, val in fields.items():
            self._write(c, A(name), struct.pack("<I", val))
        work = [0x11110000 + i for i in range(s4.S4_WORK_WORDS)]
        self._write(c, A("S4_WORK"), struct.pack(f"<{s4.S4_WORK_WORDS}I", *work))
        before = {name: self._read(c, A(name), 4) for name in fields}
        before_work = self._read(c, A("S4_WORK"), 4 * s4.S4_WORK_WORDS)
        how = run(c, dev, syms, "s4_redraw", tsc=5 << 30)
        self.assertEqual(how, "ret")
        self.assertEqual(dev.redraws, 1)
        for name in fields:
            self.assertEqual(self._read(c, A(name), 4), before[name], name)
        self.assertEqual(self._read(c, A("S4_WORK"), 4 * s4.S4_WORK_WORDS), before_work)

    def test_s4_screen_glyph_scaled_blocks(self):
        from quadra_stage2_hud import (  # noqa: E402
            SCC_TXT_FONT, ascii_font_words, ascii_glyph_rows,
        )
        c, syms = self._cpu()
        for i, w in enumerate(ascii_font_words()):
            self._write(c, SCC_TXT_FONT + 4 * i, struct.pack("<I", w))
        sc = 3
        c.regs[R_M2] = sc
        c.regs[R_M3] = 640
        c.regs[R_A0] = 7      # x
        c.regs[R_A1] = 5      # y
        c.regs[R_A2] = ord("A") - 32
        fb = {}
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["s4_screen_glyph"]
        c.steps = 0
        while c.pc != SENT and c.steps < 100_000:
            pc = c.pc
            if pc == syms["fb_store"]:
                fb[c.read_reg(R_A0)] = c.read_reg(R_A1) & 0xFFFFFFFF
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["hw_mul64"]:
                prod = (c.read_reg(R_A0) & 0xFFFFFFFF) * (c.read_reg(R_A1) & 0xFFFFFFFF)
                c.regs[R_V0] = prod & 0xFFFFFFFF
                c.regs[R_V1] = (prod >> 32) & 0xFFFFFFFF
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        exp = {}
        rows = ascii_glyph_rows("A")
        for ry in range(7):
            bits = rows[ry]
            for rx in range(5):
                if bits & (1 << (4 - rx)):
                    for sy in range(sc):
                        for sx in range(sc):
                            xx = 7 + rx * sc + sx
                            yy = 5 + ry * sc + sy
                            exp[yy * 640 + xx * 4] = 0x00FFFFFF
        self.assertEqual(len(fb), 7 * 5 * sc * sc)
        self.assertEqual({k: v for k, v in fb.items() if v == 0x00FFFFFF}, exp)

    def test_s4_screen_draw_full_screen_scaled_text(self):
        from quadra_stage2_hud import (  # noqa: E402
            SCC_TXT_FONT, ascii_font_words, ascii_glyph_rows,
        )
        c, syms = self._cpu()
        self._write(c, A("FLAGS"), struct.pack("<I", QCFG_F_HUD))
        W, H, stride = 320, 200, 320 * 4
        self._write(c, qio.LAYOUT["dafb_fb_phys"], struct.pack("<I", 0x100000))
        self._write(c, qio.LAYOUT["dafb_fb_kind"], struct.pack("<I", 0))
        self._write(c, qio.LAYOUT["dafb_drawn_mode"], struct.pack("<I", 0))
        self._write(c, qio.LAYOUT["dafb_fb_w"], struct.pack("<I", W))
        self._write(c, qio.LAYOUT["dafb_fb_h"], struct.pack("<I", H))
        self._write(c, qio.LAYOUT["dafb_fb_stride"], struct.pack("<I", stride))
        for i, w in enumerate(ascii_font_words()):
            self._write(c, SCC_TXT_FONT + 4 * i, struct.pack("<I", w))
        lines = ["S4:Q", "S4:ABORT-RTC"]
        self._write(c, qio.SCC_TXT_CL, struct.pack("<I", len(lines)))
        for li, text in enumerate(lines):
            self._write(c, qio.SCC_TXT_LEN + 4 * li, struct.pack("<I", len(text)))
            for ci, ch in enumerate(text):
                addr = qio.SCC_TXT_GRID + 4 * (li * qio.SCC_TXT_COLS + ci)
                self._write(c, addr, struct.pack("<I", ord(ch)))
        for li in range(len(lines), qio.SCC_TXT_LINES):
            self._write(c, qio.SCC_TXT_LEN + 4 * li, struct.pack("<I", 0))
        BG, FG = 0x00101820, 0x00FFFFFF
        fb = {}
        calls = [0]
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["s4_screen_draw"]
        c.steps = 0
        while c.pc != SENT and c.steps < 2_000_000:
            pc = c.pc
            if pc == syms["fb_store"]:
                off = c.read_reg(R_A0)
                fb[off] = c.read_reg(R_A1) & 0xFFFFFFFF
                calls[0] += 1
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["hw_mul64"]:
                prod = (c.read_reg(R_A0) & 0xFFFFFFFF) * (c.read_reg(R_A1) & 0xFFFFFFFF)
                c.regs[R_V0] = prod & 0xFFFFFFFF
                c.regs[R_V1] = (prod >> 32) & 0xFFFFFFFF
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        # Fixed layout for 40 cols x 6 lines: s=min((W-16)//240,(H-16)//48,5)=1,
        # x0=(W-40*6*s)//2, y0=(H-6*8*s)//2.
        sc = max(1, min((W - 16) // (6 * 40), (H - 16) // 48, 5))
        x0 = (W - 40 * 6 * sc) // 2
        y0 = (H - 6 * 8 * sc) // 2
        expected = {}
        for li, text in enumerate(lines):
            for ci, ch in enumerate(text):
                rows = ascii_glyph_rows(ch.upper())
                for ry in range(7):
                    bits = rows[ry]
                    for rx in range(5):
                        if bits & (1 << (4 - rx)):
                            gx = x0 + ci * 6 * sc + rx * sc
                            gy = y0 + li * 8 * sc + ry * sc
                            for yy in range(gy, gy + sc):
                                for xx in range(gx, gx + sc):
                                    expected[yy * stride + xx * 4] = FG
        self.assertEqual(len(fb), W * H)
        self.assertEqual(sum(1 for v in fb.values() if v == FG), len(expected))
        for off, val in expected.items():
            self.assertEqual(fb.get(off), val)
        # background everywhere else
        outside = [off for off, v in fb.items() if v == FG]
        self.assertEqual(set(outside), set(expected))
        # Second call with one more ring line: must NOT clear the full framebuffer again;
        # only the old text rectangle + newly drawn glyph pixels.  Final image must match a
        # fresh render of all three lines at the same fixed scale/layout.
        first_stores = calls[0]
        glyph_pixels = sum(len(t) for t in lines) * 5 * 7 * sc * sc
        self.assertEqual(first_stores, W * H + glyph_pixels)
        lines.append("S4:PM1")
        self._write(c, qio.SCC_TXT_LEN + 4 * 2, struct.pack("<I", len(lines[2])))
        for ci, ch in enumerate(lines[2]):
            addr = qio.SCC_TXT_GRID + 4 * (2 * qio.SCC_TXT_COLS + ci)
            self._write(c, addr, struct.pack("<I", ord(ch)))
        self._write(c, qio.SCC_TXT_CL, struct.pack("<I", len(lines)))
        calls[0] = 0
        fb.clear()
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["s4_screen_draw"]
        c.steps = 0
        while c.pc != SENT and c.steps < 2_000_000:
            pc = c.pc
            if pc == syms["fb_store"]:
                off = c.read_reg(R_A0)
                fb[off] = c.read_reg(R_A1) & 0xFFFFFFFF
                calls[0] += 1
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["hw_mul64"]:
                prod = (c.read_reg(R_A0) & 0xFFFFFFFF) * (c.read_reg(R_A1) & 0xFFFFFFFF)
                c.regs[R_V0] = prod & 0xFFFFFFFF
                c.regs[R_V1] = (prod >> 32) & 0xFFFFFFFF
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        # Exact bounded work: old text rect = (prev_n * 8 * s) rows x (prev_maxlen * 6 * s) cols,
        # plus 35*s*s stores per glyph cell of all current lines; never W*H.
        second_stores = calls[0]
        rect = (2 * 8 * sc) * (12 * 6 * sc)
        glyphs = sum(len(t) for t in lines) * 35 * sc * sc
        self.assertEqual(second_stores, rect + glyphs)
        self.assertLess(second_stores, W * H, "second update must clear only the text rect")
        # The writes we see on the second call should not cover the whole screen.
        covered = len(fb)
        self.assertLess(covered, W * H)
        # Compare against an independently computed frame: previous cleared rect is BG, new
        # text drawn on top.  Any pixel outside old rect and new glyphs is unchanged black.
        exp2 = {}
        rect_w = 12 * 6 * sc
        rect_h = 2 * 8 * sc
        for yy in range(y0, y0 + rect_h):
            for xx in range(x0, x0 + rect_w):
                exp2[yy * stride + xx * 4] = BG
        for li, text in enumerate(lines):
            for ci, ch in enumerate(text):
                rows = ascii_glyph_rows(ch.upper())
                for ry in range(7):
                    bits = rows[ry]
                    for rx in range(5):
                        gx = x0 + ci * 6 * sc + rx * sc
                        gy = y0 + li * 8 * sc + ry * sc
                        on = bool(bits & (1 << (4 - rx)))
                        for yy in range(gy, gy + sc):
                            for xx in range(gx, gx + sc):
                                exp2[yy * stride + xx * 4] = FG if on else BG
        self.assertEqual(fb, exp2)
        # Guard/fallback matrix: no fb_phys, banked kind, undrawn mode, no HUD flag.
        self._write(c, A("FLAGS"), struct.pack("<I", QCFG_F_FB))
        self._write(c, qio.LAYOUT["dafb_fb_phys"], struct.pack("<I", 0x100000))
        self._write(c, qio.LAYOUT["dafb_fb_kind"], struct.pack("<I", 0))
        self._write(c, qio.LAYOUT["dafb_drawn_mode"], struct.pack("<I", 0))
        fallback_cases = [
            ("no flag", lambda: None),
            ("no phys", lambda: self._write(c, qio.LAYOUT["dafb_fb_phys"], struct.pack("<I", 0))),
            ("banked", lambda: self._write(c, qio.LAYOUT["dafb_fb_kind"], struct.pack("<I", 1))),
            ("undrawn", lambda: self._write(c, qio.LAYOUT["dafb_drawn_mode"], struct.pack("<I", 0xFFFFFFFF))),
        ]
        for label, mutate in fallback_cases:
            with self.subTest(fallback=label):
                if label == "no flag":
                    self._write(c, A("FLAGS"), struct.pack("<I", QCFG_F_FB))
                elif label == "no phys":
                    self._write(c, A("FLAGS"), struct.pack("<I", QCFG_F_HUD))
                    self._write(c, qio.LAYOUT["dafb_fb_kind"], struct.pack("<I", 0))
                    self._write(c, qio.LAYOUT["dafb_drawn_mode"], struct.pack("<I", 0))
                    mutate()
                elif label == "banked":
                    self._write(c, qio.LAYOUT["dafb_fb_phys"], struct.pack("<I", 0x100000))
                    mutate()
                elif label == "undrawn":
                    self._write(c, qio.LAYOUT["dafb_fb_kind"], struct.pack("<I", 0))
                    mutate()
                if label != "no flag":
                    self._write(c, qio.LAYOUT["dafb_fb_phys"], struct.pack("<I", 0x100000)) if False else None
                fb2 = []
                c.csrs[tm5.LINK] = SENT
                c.pc = syms["s4_screen_draw"]
                c.steps = 0
                while c.pc != SENT and c.steps < 4000:
                    if c.pc == syms["hud_force_draw"]:
                        fb2.append("hud")
                        c.pc = c.read_link(); c.steps += 1; continue
                    if c.pc == syms["fb_store"]:
                        fb2.append("fb")
                        c.pc = c.read_link(); c.steps += 1; continue
                    c.step()
                self.assertEqual(fb2, ["hud"], label)

    def test_hud_force_draw_dispatches_hud_and_scc(self):
        c, syms = self._cpu()
        addr = A("FLAGS")
        self._write(c, addr, struct.pack("<I", QCFG_F_HUD | QCFG_F_FB | QCFG_F_TSC_CLOCK))
        calls = []
        hooks = {syms["hud_draw"]: "hud_draw", syms["scc_draw"]: "scc_draw"}
        c.pc = syms["hud_force_draw"]
        c.steps = 0
        while c.pc != SENT and c.steps < 20_000:
            name = hooks.get(c.pc)
            if name:
                calls.append(name)
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(calls, ["hud_draw", "scc_draw"])
        # Without the HUD/recorder flag it must not draw.
        self._write(c, addr, struct.pack("<I", QCFG_F_FB | QCFG_F_TSC_CLOCK))
        calls.clear()
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["hud_force_draw"]
        c.steps = 0
        while c.pc != SENT and c.steps < 20_000:
            name = hooks.get(c.pc)
            if name:
                calls.append(name)
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(calls, [])

    def test_scc_status_byte_records_hud_text_ring(self):
        c, syms = self._cpu()
        c.guest_ram[QCFG_ADDR + QCFG_OFF["flags"]:QCFG_ADDR + QCFG_OFF["flags"] + 4] = \
            struct.pack("<I", QCFG_F_HUD)
        c.regs[R_A0] = ord("A")
        c.pc = syms["scc_status_byte"]
        c.steps = 0
        while c.pc != SENT and c.steps < 20_000:
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(struct.unpack("<I", self._read(c, qio.SCC_TXT_BYTES, 4))[0], 1)
        self.assertEqual(struct.unpack("<I", self._read(c, qio.SCC_TXT_CC, 4))[0], 1)
        cell = struct.unpack("<I", self._read(c, qio.SCC_TXT_GRID, 4))[0]
        self.assertEqual(cell, ord("A"))

    def test_pp_shutdown_viaio_build_takes_s4_path(self):
        c, syms = self._cpu()
        c.regs[R_STATE] = STAGE2_STATE_BASE
        self._write(c, STAGE2_STATE_BASE + OFF_CFG_FLAGS,
                    struct.pack("<I", CFG_FLAG_QUIET_COM1))
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["pp_shutdown"]
        c.steps = 0
        reached = None
        while c.pc not in (SENT, syms["s4_guest_shutdown"]) and c.steps < 20_000:
            if c.pc == syms["com1_putc"]:
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
            if c.pc == syms["s4_guest_shutdown"]:
                reached = "s4"
                break
        self.assertEqual(reached, "s4")
        # Emulator builds (quiet flag clear) keep the old Q:SHUTDOWN/done_report path.
        self._write(c, STAGE2_STATE_BASE + OFF_CFG_FLAGS, struct.pack("<I", 0))
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["pp_shutdown"]
        c.steps = 0
        reached = None
        while c.pc != SENT and c.steps < 20_000:
            if c.pc == syms["com1_putc"]:
                c.pc = c.read_link(); c.steps += 1; continue
            if c.pc == syms["done_report"]:
                reached = "emulator"
                break
            if c.pc == syms["s4_guest_shutdown"]:
                reached = "s4"
                break
            c.step()
        self.assertEqual(reached, "emulator")

    def test_scc_a_inject_sets_rx_status_and_reports_business(self):
        c, syms = self._cpu()
        hooks = {syms["glue_set_irq"]: "glue_set_irq"}
        self._write(c, qio.LAYOUT["scc1_rxint"], struct.pack("<I", 0))
        self._write(c, qio.LAYOUT["scc1_rx"], struct.pack("<I", 0))
        for i in range(16):
            self._write(c, qio.LAYOUT["scc1_r"] + 4 * i, struct.pack("<I", 0))
        c.regs[R_A0] = 0x41
        c.pc = syms["scc_a_inject"]
        c.steps = 0
        while c.pc != SENT and c.steps < 20_000:
            if hooks.get(c.pc) == "glue_set_irq":
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(c.regs[R_V0], 1)
        self.assertEqual(struct.unpack("<I", self._read(c, qio.LAYOUT["scc1_rx"], 4))[0], 0x41)
        self.assertEqual(struct.unpack("<I", self._read(c, qio.LAYOUT["scc1_rxint"], 4))[0], 1)
        r0 = struct.unpack("<I", self._read(c, qio.LAYOUT["scc1_r"], 4))[0]
        r3 = struct.unpack("<I", self._read(c, qio.LAYOUT["scc1_r"] + 12, 4))[0]
        self.assertTrue(r0 & 0x01)   # RXAVAIL
        self.assertTrue(r3 & 0x20)   # RX char available
        # Receiver busy while the guest has not read the byte
        c.regs[R_A0] = 0x42
        c.pc = syms["scc_a_inject"]
        c.steps = 0
        while c.pc != SENT and c.steps < 20_000:
            if hooks.get(c.pc) == "glue_set_irq":
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.regs[R_V0], 0)

    def test_disk_flush_timeout_is_bounded(self):
        code, syms = stage2(0)
        c = Stage2TestCPU(code, bytearray(0x200000), 0)
        for r in range(62):
            c.regs[r] = 0
        c.regs[R_SP] = STAGE2_STACK_TOP
        region, off = c.mem.locate(tm5.RAM, qio.LAYOUT["dev_mode"], 4)
        region[off:off + 4] = struct.pack("<I", qio.QDISK_IDE_SLAVE)
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["disk_flush_checked"]
        c.steps = 0
        calls = [0]
        plat_calls = [0]
        while c.pc != SENT and c.steps < 200_000:
            pc = c.pc
            if pc == syms["port_out8_sync"]:
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["io_in8"]:
                port = c.read_reg(R_A0)
                c.regs[R_V0] = 0x80 if port == 0x3F6 else 0x00  # BSY stuck
                calls[0] += 1
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["plat_now"]:
                plat_calls[0] += 1
                ns = plat_calls[0] * 1_000_000_000
                c.regs[R_V0] = ns & 0xFFFFFFFF
                c.regs[R_V1] = ns >> 32
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(c.regs[R_V0], 0)
        self.assertLess(plat_calls[0], 100)
        self.assertGreater(calls[0], 0)

    def test_io_quiesce_order(self):
        c, syms = self._cpu()
        calls = []
        hooks = {syms[k]: k for k in ("scsi_req_cancel", "esp_soft_reset",
                                      "glue_set_irq", "disk_flush_checked")}
        c.pc = syms["io_quiesce"]
        c.steps = 0
        while c.pc != SENT and c.steps < 100_000:
            name = hooks.get(c.pc)
            if name:
                if name == "glue_set_irq":
                    calls.append((name, c.read_reg(R_A0), c.read_reg(R_A1)))
                else:
                    calls.append((name,))
                if name == "disk_flush_checked":
                    c.regs[R_V0] = 1
                c.pc = c.read_link()
                c.steps += 1
                continue
            c.step()
        self.assertEqual(calls, [
            ("scsi_req_cancel",),
            ("esp_soft_reset",),
            ("glue_set_irq", 5, 0),      # GLUE_IN_ASC
            ("glue_set_irq", 2, 0),      # GLUE_IN_SONIC
            ("disk_flush_checked",),
        ])
        self.assertEqual(c.regs[R_V0], 1)

    def test_disk_flush_issues_ata_flush_cache_and_checks_status(self):
        code, syms = stage2(0)
        c = Stage2TestCPU(code, bytearray(0x200000), 0)
        for r in range(62):
            c.regs[r] = 0
        c.regs[R_SP] = STAGE2_STACK_TOP
        # dev_mode = QDISK_IDE_SLAVE; dev_blocks etc not needed for IDE mode.
        dev_mode_addr = qio.LAYOUT["dev_mode"]
        region, off = c.mem.locate(tm5.RAM, dev_mode_addr, 4)
        region[off:off + 4] = struct.pack("<I", qio.QDISK_IDE_SLAVE)
        status_val = [0x40]  # DRDY
        writes = []
        time_val = [0]

        c.csrs[tm5.LINK] = SENT
        c.pc = syms["disk_flush_checked"]
        c.steps = 0
        while c.pc != SENT and c.steps < 200_000:
            pc = c.pc
            if pc == syms["port_out8_sync"]:
                writes.append((c.read_reg(R_A0), c.read_reg(R_A1)))
                c.pc = c.read_link()
                c.steps += 1
                continue
            if pc == syms["io_in8"]:
                port = c.read_reg(R_A0)
                val = status_val[0] if port == 0x3F6 else (0x00 if port == 0x1F7 else 0)
                c.regs[R_V0] = val
                c.pc = c.read_link()
                c.steps += 1
                continue
            if pc == syms["plat_now"]:
                time_val[0] += 1_000_000
                c.regs[R_V0] = time_val[0] & 0xFFFFFFFF
                c.regs[R_V1] = time_val[0] >> 32
                c.pc = c.read_link()
                c.steps += 1
                continue
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(c.regs[R_V0], 1)
        self.assertIn((0x1F6, 0xF0), writes)       # slave drive select
        self.assertIn((0x1F7, 0xE7), writes)       # ATA FLUSH CACHE
        self.assertLess(writes.index((0x1F6, 0xF0)), writes.index((0x1F7, 0xE7)))

    def test_disk_flush_reports_error_status(self):
        code, syms = stage2(0)
        c = Stage2TestCPU(code, bytearray(0x200000), 0)
        for r in range(62):
            c.regs[r] = 0
        c.regs[R_SP] = STAGE2_STACK_TOP
        region, off = c.mem.locate(tm5.RAM, qio.LAYOUT["dev_mode"], 4)
        region[off:off + 4] = struct.pack("<I", qio.QDISK_IDE_SLAVE)
        c.csrs[tm5.LINK] = SENT
        c.pc = syms["disk_flush_checked"]
        c.steps = 0
        while c.pc != SENT and c.steps < 200_000:
            pc = c.pc
            if pc == syms["port_out8_sync"]:
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["io_in8"]:
                port = c.read_reg(R_A0)
                val = 0x40
                if port == 0x3F6:
                    val = 0x40          # BSY clear
                elif port == 0x1F7:
                    val = 0x41          # RDY | ERR after FLUSH CACHE
                c.regs[R_V0] = val
                c.pc = c.read_link(); c.steps += 1; continue
            if pc == syms["plat_now"]:
                c.regs[R_V0] = 0; c.regs[R_V1] = 0
                c.pc = c.read_link(); c.steps += 1; continue
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(c.regs[R_V0], 0)


if __name__ == "__main__":
    unittest.main()
