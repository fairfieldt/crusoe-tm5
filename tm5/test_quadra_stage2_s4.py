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
            s4.AUDIO_BDF | 0x04: 0x00000005,  # IO_DECODE | BUS_MASTER
            s4.AUDIO_BDF | 0x10: 0x00001801,  # I/O BAR0 -> 0x1800
            s4.OHCI_BDFS[0] | 0x00: s4.OHCI_ID,
            s4.OHCI_BDFS[0] | 0x04: 0x00000017,  # IO | MEM | BUS_MASTER
            s4.OHCI_BDFS[0] | 0x10: 0x40103000,  # Linux-assigned BAR (not E8103000)
            s4.OHCI_BDFS[1] | 0x00: s4.OHCI_ID,
            s4.OHCI_BDFS[1] | 0x04: 0x00000017,
            s4.OHCI_BDFS[1] | 0x10: 0x000E0000,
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
        self.ohci_stuck_dma = False     # DMA pointer writes do not stick zero
        self.ohci_stuck_bm = False      # PCI BUS_MASTER bit does not clear
        self.ohci_alt_only = False      # config BAR needs CPU window -0xA8000000
        self.ohci_rev_junk = False      # HcRevision reads junk at every address
        self.ohci_rev = 0x10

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

    def _ohci_buses(self) -> set[int]:
        return {self.pci.get(s4.OHCI_BDFS[i] | 0x10, 0) & ~0xF for i in range(2)}

    def _ohci_active(self) -> dict[int, int]:
        """active decode base -> raw config BAR (models CPU window translation)."""
        out = {}
        for bus in self._ohci_buses():
            if bus == 0:
                continue
            if self.ohci_alt_only and 0xA8000000 < bus < 0xF0000000:
                out[bus - 0xA8000000] = bus
            else:
                out[bus] = bus
        return out

    def mmio_write(self, addr: int, val: int) -> None:
        val &= 0xFFFFFFFF
        self.writes.append(("mmio", addr, val))
        base = addr & ~0xFFF
        off = addr & 0xFFF
        active = self._ohci_active()
        if base not in active:
            # Reading/writing raw config BARs while alt_only is set models a CPU window
            # that does not decode those addresses: writes are ignored.
            if not (self.ohci_alt_only and base in self._ohci_buses()):
                self.mmio[addr] = val
            return
        if off == 0x04:                  # HcControl
            self.mmio[base + 0x04] = val | (0x80 if self.ohci_stuck_hcs else 0)
        elif off == 0x08:                # HcCommandStatus
            if (val & 1) and not self.ohci_stuck_hcr:
                # HCR completes: status clears, controller enters SUSPEND and MIE becomes set.
                self.mmio[base + 0x08] = 0
                self.mmio[base + 0x04] = (self.mmio.get(base + 0x04, 0) & 0x100) | 0xC0
                self.mmio[base + 0x0C] = 0
                self.mmio[base + 0x10] = 0x80000000
                for o in (0x18, 0x20, 0x24, 0x28, 0x2C, 0x40):
                    self.mmio[base + o] = 0
            else:
                self.mmio[base + 0x08] = self.mmio.get(base + 0x08, 0) | val
        elif off == 0x0C:                # HcInterruptStatus (W1C)
            self.mmio[base + 0x0C] = self.mmio.get(base + 0x0C, 0) & ~val
        elif off == 0x10:                # HcInterruptEnable (write-1-to-set)
            self.mmio[base + 0x10] = self.mmio.get(base + 0x10, 0) | val
        elif off == 0x14:                # HcInterruptDisable (write-1-to-clear)
            self.mmio[base + 0x10] = self.mmio.get(base + 0x10, 0) & ~val
        elif off in (0x18, 0x20, 0x28, 0x40):
            self.mmio[base + off] = (0x12345000 if self.ohci_stuck_dma and val == 0 else val)
        else:
            self.mmio[addr] = val

    def mmio_read(self, addr: int) -> int:
        base = addr & ~0xFFF
        off = addr & 0xFFF
        active = self._ohci_active()
        if base not in active:
            if self.ohci_alt_only and base in self._ohci_buses():
                val = 0xF0002D5C      # junk at the wrong (undecoded) CPU window
            else:
                val = self.mmio.get(addr, 0)
        elif off == 0x00:
            val = 0xF0002D5C if self.ohci_rev_junk else self.ohci_rev
        elif off in (0x10, 0x14):
            val = self.mmio.get(base + 0x10, 0)
        else:
            val = self.mmio.get(addr, 0)
        self.mmio_reads.append((addr, val))
        return val

    def pci_write(self, cfg: int, val: int) -> None:
        val &= 0xFFFFFFFF
        self.writes.append(("pci", cfg, val))
        if self.ohci_stuck_bm and cfg in (s4.OHCI_BDFS[0] | 4, s4.OHCI_BDFS[1] | 4):
            val |= 4
        self.pci[cfg] = val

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
        "s4_mmio_read32", "s4_mmio_write32", "s4_pci_read32", "s4_pci_write32",
        "s4_delay_us", "scc_status_byte", "scc_a_inject", "io_quiesce",
        "hud_force_draw"]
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
            elif name == "s4_mmio_read32":
                c.regs[R_V0] = dev.mmio_read(c.read_reg(R_A0))
            elif name == "s4_pci_write32":
                dev.pci_write(c.read_reg(R_A0), c.read_reg(R_A1))
            elif name == "s4_pci_read32":
                c.regs[R_V0] = dev.pci_read(c.read_reg(R_A0))
            elif name == "s4_delay_us":
                pass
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
            elif name == "hud_force_draw":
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
        # HUD/SCC-A status was force-redrawn at S4 start and after each completed phase.
        self.assertEqual(dev.redraws, 7)
        log = dev.writes
        # 1. IO quiesce (ESP/ATA flush) happens first
        self.assertEqual(log[0], ("io_quiesce", 1))
        # 2. OHCI controllers fully stopped (interrupts, power, reset, list DMA), using the
        # BAR0 values read from each controller's PCI config (not a hardcoded address).
        for bar in (0x40103000, 0x000E0000):
            for off, val in ((0x14, 0xFFFFFFFF), (0x10, 0), (0x0C, 0xFFFFFFFF),
                             (0x50, 1), (0x54, 0x200), (0x58, 0x200), (0x5C, 0x200),
                             (0x04, 0), (0x08, 1), (0x18, 0), (0x20, 0), (0x28, 0),
                             (0x40, 0), (0x0C, 0xFFFFFFFF)):
                self.assertIn(("mmio", bar + off, val), log)
        # 3. ALi M5451 audio stopped + PCI bus master cleared
        for port, val in ((0x1884, 0xFFFFFFFF), (0x18A4, 0), (0x1898, 0xFFFFFFFF),
                          (0x18B0, 0x00008C00)):
            self.assertIn(("out32", port, val), log)
        self.assertIn(("pci", s4.AUDIO_BDF | 4, 0x00000001), log)
        # Both OHCI controllers had BUS_MASTER cleared and verified, and final HCR/HCFS/MIE
        # state is reset (model implements HCR -> SUSPEND + MIE set, as OHCI does).
        for bdf, bar in zip(s4.OHCI_BDFS, (0x40103000, 0x000E0000)):
            self.assertIn(("pci", bdf | 4, 0x00000013), log)
            self.assertFalse(any(e[0] == "pci" and e[1] == (bdf | 4) and (e[2] & 4) for e in log))
            self.assertEqual(dev.mmio[bar + 0x04] & 0x5FF, 0)
            self.assertEqual(dev.mmio[bar + 0x10] & 0x80000000, 0)
        # 4. RTC alarm: seconds/minutes/hours/day + alarm-on, verified
        cmos = [e for e in log if e[0] == "cmos"]
        self.assertEqual(cmos, [
            ("cmos", 0x01, 0x48), ("cmos", 0x03, 0x34), ("cmos", 0x05, 0x12),
            ("cmos", 0x0D, 0x80 | 0x23), ("cmos", 0x0B, 0x22),
        ])
        # 5. PM1 RTC wake enabled after alarm and before S4
        self.assertEqual(log[log.index(("out16", 0x8000, 0x8400))], ("out16", 0x8000, 0x8400))
        self.assertEqual(log[log.index(("out16", 0x8002, 0x0420))], ("out16", 0x8002, 0x0420))
        # 6. PMU GP14/S4 prep and H8S EC handshake
        for event in (("pci", s4.PMU_GP14_REG, 0x00FC1234),
                      ("pci", s4.PMU_S4_BC_REG, 0x80000000),
                      ("pci", s4.PMU_S4_80_REG, 0x1B000000),
                      ("kbc_cmd", 0xB1), ("kbc_cmd", 0xBE), ("kbc_data", 0x90),
                      ("kbc_data", 0x04)):
            self.assertIn(event, log)
        # 7. PM1 SLP_TYP=4 then SLP_EN on the real ALi port 0x8004
        self.assertEqual(dev.off_writes, [(0x8004, 0x3001)])
        self.assertEqual(log[-2:], [("out16", 0x8004, 0x1001), ("out16", 0x8004, 0x3001)])
        # order: io quiesce < OHCI/audio < RTC alarm < PM1 wake < PMU/EC < S4 entry
        idx = {name: None for name in ("io", "ohci", "audio", "rtc", "wake", "pmu", "ec", "s4")}
        idx["io"] = log.index(("io_quiesce", 1))
        idx["ohci"] = log.index(("mmio", 0x40103000 + 0x14, 0xFFFFFFFF))
        idx["audio"] = log.index(("out32", 0x1884, 0xFFFFFFFF))
        idx["rtc"] = log.index(("cmos", 0x01, 0x48))
        idx["wake"] = log.index(("out16", 0x8002, 0x0420))
        idx["pmu"] = log.index(("pci", s4.PMU_GP14_REG, 0x00FC1234))
        idx["ec"] = log.index(("kbc_cmd", 0xBE))
        idx["s4"] = log.index(("out16", 0x8004, 0x3001))
        self.assertEqual([idx[k] for k in ("io", "ohci", "audio", "rtc", "wake", "pmu", "ec", "s4")],
                         sorted(idx.values()))

    def test_ohci_revision_probe_uses_config_bar_when_decoded(self):
        dev = Vaio()
        dev.pci[s4.OHCI_BDFS[0] | 0x10] = 0xE8103000
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(status(c), s4.S4_ST_CLEAN)
        self.assertIn((0xE8103000, 0x10), dev.mmio_reads)
        self.assertIn(("mmio", 0xE8103000 + 0x14, 0xFFFFFFFF), dev.writes)
        self.assertIn(("mmio", 0xE8103000 + 0x50, 1), dev.writes)
        self.assertNotIn("S4:abort-ohci", dev.status_text)

    def test_ohci_revision_probe_falls_back_to_cpu_window_translation(self):
        dev = Vaio()
        dev.pci[s4.OHCI_BDFS[0] | 0x10] = 0xE8103000
        dev.ohci_alt_only = True
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertEqual(status(c), s4.S4_ST_CLEAN)
        self.assertIn((0xE8103000, 0xF0002D5C), dev.mmio_reads)
        self.assertIn((0x40103000, 0x10), dev.mmio_reads)
        self.assertIn(("mmio", 0x40103000 + 0x14, 0xFFFFFFFF), dev.writes)
        self.assertIn(("mmio", 0x40103000 + 0x50, 1), dev.writes)
        self.assertFalse(any(e[0] == "mmio" and (e[1] & 0xFFFFF000) == 0xE8103000
                             for e in dev.writes))
        self.assertEqual(dev.off_writes, [(0x8004, 0x3001)])

    def test_ohci_revision_probe_failure_aborts_with_both_values(self):
        dev = Vaio()
        dev.pci[s4.OHCI_BDFS[0] | 0x10] = 0xE8103000
        dev.ohci_alt_only = True
        dev.ohci_rev_junk = True
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "spin")
        self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
        self.assertFalse(dev.powered_off)
        self.assertEqual(dev.off_writes, [])
        self.assertFalse(any(e[0] == "mmio" for e in dev.writes))
        self.assertFalse(any(e[0] == "pci" and (e[1] & 0xF0) == 4 for e in dev.writes))
        self.assertIn("CHK=00000004 V1=F0002D5C V2=F0002D5C", dev.status_text)
        self.assertIn("OHCI R1=F0002D5C R2=F0002D5C A=00000000", dev.status_text)
        self.assertIn("S4:abort-ohci", dev.redraw_text[-1])

    def test_ohci_revision_probe_translation_only_in_documented_window(self):
        for bar, alt in ((0xD0000000, 0x28000000), (0xE8300000, 0x40300000)):
            with self.subTest(bar=hex(bar)):
                dev = Vaio()
                dev.pci[s4.OHCI_BDFS[0] | 0x10] = bar
                dev.ohci_alt_only = True
                dev.ohci_rev_junk = True
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertFalse(dev.powered_off)
                self.assertFalse(any(a == alt for a, _ in dev.mmio_reads),
                                 "translated window must not be probed outside E8000000..E82FFFFF")
                self.assertIn("CHK=00000004 V1=F0002D5C V2=00000000", dev.status_text)

    def test_ohci_diag_real_status_text_preserves_values(self):
        # Execute the real scc_status_byte / s4_status_hex32 path (no test hook) and decode
        # the SCC text ring: BDF/BAR/CHK/V1/V2/R1/R2/A must print exactly as stored even
        # though scc_status_byte clobbers V3/TMP/TMP2/scratch.
        c, syms = make_cpu(0)
        dev = Vaio()
        dev.pci[s4.OHCI_BDFS[0] | 0x10] = 0xE8103000
        dev.ohci_alt_only = True
        dev.ohci_rev_junk = True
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
        text = "\\n".join(rows)
        self.assertIn("OHCI R1=F0002D5C R2=F0002D5C A=00000000", text)
        self.assertIn("OHCI BDF=80007800 BAR=E8103000", text)
        self.assertIn("CHK=00000004 V1=F0002D5C V2=F0002D5C", text)
        self.assertIn("S4:abort-ohci", text)

    def test_ohci_bars_come_from_pci_config(self):
        dev = Vaio()
        dev.pci[s4.OHCI_BDFS[0] | 0x10] = 0x12345000
        dev.pci[s4.OHCI_BDFS[1] | 0x10] = 0x000D0000
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        for bar in (0x12345000, 0x000D0000):
            self.assertIn(("mmio", bar + 0x14, 0xFFFFFFFF), dev.writes)
            self.assertIn(("mmio", bar + 0x50, 1), dev.writes)
        for old_base in (0xE8103000, 0x40103000):
            self.assertFalse(any(e[0] == "mmio" and (e[1] & 0xFFFFF000) == old_base
                                 for e in dev.writes))

    def test_missing_or_invalid_ohci_config_aborts_without_poweroff(self):
        for key, value in ((s4.OHCI_BDFS[0] | 0x00, 0xFFFFFFFF),
                           (s4.OHCI_BDFS[1] | 0x00, 0xFFFFFFFF),
                           (s4.OHCI_BDFS[0] | 0x10, 0x00000001),   # I/O BAR, not memory
                           (s4.OHCI_BDFS[1] | 0x10, 0x00000000)):
            with self.subTest(key=hex(key)):
                dev = Vaio()
                dev.pci[key] = value
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertFalse(dev.powered_off)
                self.assertEqual(dev.off_writes, [])
                self.assertGreaterEqual(dev.redraws, 3)
                self.assertIn("S4:abort-ohci", dev.status_text)
                self.assertFalse(any(e[0] == "pci" and e[1] == s4.PMU_GP14_REG
                                     for e in dev.writes))

    def test_ohci_stuck_hcr_dma_hcfs_or_busmaster_aborts(self):
        for attr in ("ohci_stuck_hcr", "ohci_stuck_hcs", "ohci_stuck_dma", "ohci_stuck_bm"):
            with self.subTest(attr=attr):
                dev = Vaio()
                setattr(dev, attr, True)
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertFalse(dev.powered_off)
                self.assertEqual(dev.off_writes, [])
                self.assertIn("S4:abort-ohci", dev.redraw_text[-1])
                self.assertFalse(any(e[0] == "pci" and e[1] == s4.PMU_GP14_REG
                                     for e in dev.writes))

    def test_ohci_diagnostics_report_bdf_bar_check_and_values(self):
        cases = [
            ("id", {s4.OHCI_BDFS[0] | 0x00: 0xFFFFFFFF}, None,
             "OHCI BDF=80007800 BAR=00000000\nCHK=00000001 V1=FFFFFFFF V2=523710B9\n"),
            ("bar io", {s4.OHCI_BDFS[0] | 0x10: 0x00000001}, None,
             "OHCI BDF=80007800 BAR=00000001\nCHK=00000002 V1=00000001 V2=00000000\n"),
            ("bar zero", {s4.OHCI_BDFS[0] | 0x10: 0x00000000}, None,
             "OHCI BDF=80007800 BAR=00000000\nCHK=00000003 V1=00000000 V2=00000000\n"),
            ("hcr", {}, "ohci_stuck_hcr",
             "OHCI BDF=80007800 BAR=40103000\nCHK=00000005 V1=00000001 V2=00000000\n"),
            ("dma", {}, "ohci_stuck_dma",
             "OHCI BDF=80007800 BAR=40103000\nCHK=00000006 V1=12345000 V2=00000018\n"),
            ("hcs", {}, "ohci_stuck_hcs",
             "OHCI BDF=80007800 BAR=40103000\nCHK=00000009 V1=00000080 V2=00000000\n"),
            ("busmaster", {}, "ohci_stuck_bm",
             "OHCI BDF=80007800 BAR=40103000\nCHK=00000008 V1=00000017 V2=00000000\n"),
        ]
        for label, overrides, flag, expected in cases:
            with self.subTest(label=label):
                dev = Vaio()
                dev.pci.update(overrides)
                if flag:
                    setattr(dev, flag, True)
                how, dev, c = self.run_clean(dev)
                self.assertEqual(how, "spin")
                self.assertEqual(status(c), s4.S4_ST_ABORT_OHCI)
                self.assertIn(expected, dev.status_text)
                self.assertIn("S4:abort-ohci", dev.redraw_text[-1])

    def test_present_audio_invalid_bar_or_id_aborts(self):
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

    def test_audio_bar_comes_from_pci_config(self):
        dev = Vaio()
        dev.pci[s4.AUDIO_BDF | 0x10] = 0x00001A01
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        for port, val in ((0x1A84, 0xFFFFFFFF), (0x1AA4, 0), (0x1A98, 0xFFFFFFFF),
                          (0x1AB0, 0x00008C00)):
            self.assertIn(("out32", port, val), dev.writes)
        self.assertNotIn(("out32", 0x1884, 0xFFFFFFFF), dev.writes)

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
        self.assertIn("S4:usb", dev.status_text)
        self.assertGreaterEqual(dev.redraws, 4)   # start, q, usb, abort-rtc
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

    def test_audio_absent_is_not_fatal(self):
        class NoAudio(Vaio):
            def __init__(self):
                super().__init__()
                self.pci[s4.AUDIO_BDF | 0x00] = 0xFFFFFFFF
        dev = NoAudio()
        how, dev, c = self.run_clean(dev)
        self.assertEqual(how, "off")
        self.assertFalse(any(e[0] == "out32" for e in dev.writes))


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

    def test_native_wrapper_instruction_plumbing_on_rom_model(self):
        # Executes the real generated VLIW instructions (mov/fence/nop/LD x=17,
        # sr8/ST d=25/FLUSHB/fence/ret) with no label interception to verify only
        # argument/result plumbing and register preservation.
        # LIMITATION: the Python/QEMU x=17 load path models a ROM-space read (tm5.ROM), not
        # PCI MMIO. This test therefore does NOT prove that ld32_mmio reaches PCI; the device
        # model tests above intercept s4_mmio_* labels and likewise do not test bus routing.
        mmio = 0xE8103000
        vals = {0x10: 0x11223344, 0x14: 0xDEADBEEF, 0x20: 0xCAFEBABE}
        markers = {R_M0: 0x11110000, R_M1: 0x22220000, R_M2: 0x33330000,
                   R_M3: 0x44440000, R_M4: 0x55550000, R_M5: 0x66660000,
                   R_A1: 0xA71A71A7, R_A2: 0xA2A2A2A2, R_V1: 0x0BADF00D,
                   R_V2: 0x13572468, R_TMP2: 0x77770000}
        for off, want in vals.items():
            c, syms = self._cpu()
            rom = [0] * 16
            for o, v in vals.items():
                rom[o // 4] = v
            c.mem.map(tm5.ROM, mmio, struct.pack("<16I", *rom))
            c.csrs[(0x460, 8)] = 8
            c.csrs[tm5.LINK] = SENT
            for r, v in markers.items():
                c.regs[r] = v
            c.regs[R_A0] = mmio + off
            c.pc = syms["s4_mmio_read32"]
            c.steps = 0
            while c.pc != SENT and c.steps < 2000:
                c.step()
            self.assertEqual(c.pc, SENT)
            self.assertEqual(c.regs[R_V0], want, f"read32 at +{off:#x}")
            # A0/A1/A2, M0..M5 and V1..V5 are preserved; only V0 result and TMP scratch change.
            self.assertEqual(c.regs[R_A0], mmio + off)
            for r in (R_A1, R_A2, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5,
                      R_V1, R_V2, R_TMP2):
                self.assertEqual(c.regs[r], markers.get(r, 0), f"reg {r} clobbered by read32")
            self.assertEqual(c.regs[R_TMP], mmio + off)
        # write32: leaves A0/A1/A2/M*/V* unchanged and records one #86a 32-bit store of A1
        c, syms = self._cpu()
        c.csrs[(0x460, 8)] = 8
        c.csrs[tm5.LINK] = SENT
        c.vram_writes.clear()
        for r, v in markers.items():
            c.regs[r] = v
        c.regs[R_A0] = mmio + 0x28
        c.regs[R_A1] = 0xA5A5A5A5
        c.pc = syms["s4_mmio_write32"]
        c.steps = 0
        while c.pc != SENT and c.steps < 2000:
            c.step()
        self.assertEqual(c.pc, SENT)
        self.assertEqual(c.vram_writes, [(mmio + 0x28, 4, 0xA5A5A5A5)])
        for r in (R_M0, R_M1, R_M2, R_M3, R_M4, R_M5, R_A2, R_V1, R_V2):
            self.assertEqual(c.regs[r], markers[r], f"reg {r} clobbered by write32")
        self.assertEqual(c.regs[R_A0], mmio + 0x28)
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
