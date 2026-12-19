"""Unit tests for the Quadra 800 model (tm5/quadra.py).

Fast device tests run by default; the ROM boot tests need the Quadra 800 ROM
(and disk image) and are skipped unless QUADRA_SLOW=1.

    PYTHONPATH=tm5 python3 -m pytest tm5/test_quadra.py -q
    QUADRA_SLOW=1 PYTHONPATH=tm5 python3 -m pytest tm5/test_quadra.py -q -k boot
"""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path

import quadra as q
import quadra_panel as qp
from quadra_core import IRQ, BusError, Clock, mmio_read, mmio_write

ROM_PATH = Path("~/.local/state/crusoe-tm5/roms/Quadra800-F1ACAD13.ROM").expanduser()
DISK_PATH = Path("~/.local/state/crusoe-tm5/m68k040-disks/sys753-retail.hda").expanduser()
SLOW = os.environ.get("QUADRA_SLOW") == "1"


class Recorder:
    def __init__(self):
        self.levels = []

    def __call__(self, n, level):
        self.levels.append(level)

    @property
    def level(self):
        return self.levels[-1] if self.levels else None


def via_reg(r: int) -> int:
    return r << 9


class TestClock(unittest.TestCase):
    def test_timer_order_and_delete(self):
        c = Clock(32)
        fired = []
        t1 = c.new_timer(lambda o: fired.append("a"))
        t2 = c.new_timer(lambda o: fired.append("b"))
        t3 = c.new_timer(lambda o: fired.append("c"))
        t1.mod_ns(100)
        t2.mod_ns(50)
        t3.mod_ns(60)
        t3.delete()
        c.icount = 2  # 64 ns
        c.run_timers()
        self.assertEqual(fired, ["b"])
        c.icount = 4
        c.run_timers()
        self.assertEqual(fired, ["b", "a"])
        self.assertFalse(t1.pending())

    def test_warp(self):
        c = Clock(32)
        t = c.new_timer(lambda o: None)
        t.mod_ns(1_000_000)
        self.assertTrue(c.warp_to_next_deadline())
        self.assertEqual(c.now_ns(), 1_000_000)


class TestVIA(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(32)
        self.irq = Recorder()
        self.aux = Recorder()
        self.ram = bytearray(0x10000)
        self.via1 = q.Q800VIA1(self.clock, IRQ(self.irq), IRQ(self.aux), self.ram, rtc_time=1_000_000)
        self.via1.reset()

    def rd(self, r):
        return mmio_read(self.via1, via_reg(r), 1, 0)

    def wr(self, r, v):
        mmio_write(self.via1, via_reg(r), v, 1, 0)

    def test_reset_and_cpuid(self):
        self.assertEqual(self.via1.b, 0x3C)
        self.assertEqual(self.rd(q.VIA_REG_ANH) & q.VIA1A_CPUID_MASK, q.VIA1A_CPUID_Q800)
        self.assertEqual(self.rd(q.VIA_REG_IER), 0x80)
        # 32-bit access is a single byte-register access zero-extended (QEMU impl 1..4)
        self.assertEqual(mmio_read(self.via1, via_reg(q.VIA_REG_DIRB), 4, 0), 0xFF)

    def test_t1_oneshot_irq(self):
        self.wr(q.VIA_REG_IER, 0x80 | q.T1_INT)
        self.wr(q.VIA_REG_T1CL, 100)
        self.wr(q.VIA_REG_T1CH, 0)
        self.assertFalse(self.rd(q.VIA_REG_IFR) & q.T1_INT)
        # one-shot mode: no QEMU timer armed, but the IFR bit appears on read once due
        self.clock.icount = (200 * 1_000_000_000 // q.VIA_TIMER_FREQ) // 32
        self.assertTrue(self.rd(q.VIA_REG_IFR) & q.T1_INT)
        self.rd(q.VIA_REG_T1CL)  # clears T1 flag
        self.assertFalse(self.via1.ifr & q.T1_INT)

    def test_t1_continuous_timer_raises_irq(self):
        self.wr(q.VIA_REG_ACR, 0x40)
        self.wr(q.VIA_REG_IER, 0x80 | q.T1_INT)
        self.wr(q.VIA_REG_T1CL, 0x10)
        self.wr(q.VIA_REG_T1CH, 0x00)
        self.assertTrue(self.via1.timers[0].timer.pending())
        self.clock.warp_to_next_deadline()
        self.clock.run_timers()
        self.assertEqual(self.irq.level, 1)
        self.assertEqual(self.rd(q.VIA_REG_IFR) & 0xC0, 0xC0)

    def test_sixty_hz_ca1(self):
        self.wr(q.VIA_REG_PCR, 0x22)  # CA1 negative edge... MacOS value; QEMU lower->raise pulse
        self.wr(q.VIA_REG_IER, 0x80 | q.CA1_INT)
        # QEMU pulses lower->raise; CA1 last level starts at 0, so the first tick
        # is only a rising edge and the second tick's falling edge latches IFR.
        self.clock.icount = q.VIA_60HZ_TIMER_PERIOD_NS // 32 + 1
        self.clock.run_timers()
        self.assertFalse(self.via1.ifr & q.CA1_INT)
        self.clock.icount = 2 * q.VIA_60HZ_TIMER_PERIOD_NS // 32 + 1
        self.clock.run_timers()
        self.assertTrue(self.via1.ifr & q.CA1_INT)

    def _rtc_send_byte(self, v):
        for bit in range(7, -1, -1):
            d = (v >> bit) & 1
            self.wr(q.VIA_REG_B, 0x30 | 0x08 | d)          # enb=0, clk=0
            self.wr(q.VIA_REG_B, 0x30 | 0x08 | 0x02 | d)   # rising edge latches
        self.wr(q.VIA_REG_B, 0x30 | 0x08)

    def _rtc_recv_byte(self):
        self.wr(q.VIA_REG_DIRB, 0x36)  # data line input
        v = 0
        for _ in range(8):
            self.wr(q.VIA_REG_B, 0x30 | 0x08 | 0x02)
            self.wr(q.VIA_REG_B, 0x30 | 0x08)               # falling edge shifts a bit out
            v = (v << 1) | (self.rd(q.VIA_REG_B) & 1)
        self.wr(q.VIA_REG_DIRB, 0x37)
        return v

    def _rtc_end(self):
        self.wr(q.VIA_REG_B, 0x30 | 0x08 | 0x04)

    def test_rtc_seconds_and_pram(self):
        self.wr(q.VIA_REG_DIRB, 0x37)
        self.wr(q.VIA_REG_B, 0x3C)
        expect = 1_000_000 + q.RTC_OFFSET
        got = 0
        for i in range(4):
            self._rtc_send_byte(0x80 | (i << 2) | 0x01)   # read seconds byte i
            got |= self._rtc_recv_byte() << (8 * i)
            self._rtc_end()
        self.assertEqual(got, expect)
        # clear write-protect, write PRAM 0x10 via short command, read it back
        self._rtc_send_byte(0x35)
        self._rtc_send_byte(0x00)
        self._rtc_end()
        self._rtc_send_byte(0x21)  # write PRAM addr 0x10 (z01000a1 -> 0x10..0x13)
        self._rtc_send_byte(0xA5)
        self._rtc_end()
        self.assertEqual(self.via1.PRAM[0x10], 0xA5)
        # extended (sector) read of byte 0x10: cmd 0x38|sector(0), addr<<2
        self._rtc_send_byte(0x80 | 0x38)
        self._rtc_send_byte(0x10 << 2)
        self.assertEqual(self._rtc_recv_byte(), 0xA5)
        self._rtc_end()

    def test_adb_talk_r3_keyboard(self):
        self.wr(q.VIA_REG_DIRB, 0x37)
        self.wr(q.VIA_REG_B, 0x3C)         # IDLE (last_b starts at 0 in QEMU -> real transition)
        self.wr(q.VIA_REG_ACR, 0x1C)       # shift out
        self.wr(q.VIA_REG_SR, 0x2F)        # Talk R3, address 2
        self.wr(q.VIA_REG_B, 0x0C)         # state NEW (bits 5:4 = 00)
        self.assertTrue(self.via1.ifr & q.SR_INT)
        self.wr(q.VIA_REG_ACR, 0x0C)       # shift in
        self.wr(q.VIA_REG_B, 0x1C)         # EVEN
        self.assertEqual(self.rd(q.VIA_REG_SR), 0x02)   # devaddr
        self.wr(q.VIA_REG_B, 0x2C)         # ODD
        self.assertEqual(self.rd(q.VIA_REG_SR), 0x01)   # handler 1
        self.wr(q.VIA_REG_B, 0x1C)         # EVEN: end of data
        self.assertEqual(self.rd(q.VIA_REG_SR), 0x00)
        self.assertFalse(self.via1.b & q.VIA1B_vADBInt)
        self.wr(q.VIA_REG_B, 0x3C)         # IDLE

    def test_auxmode_output(self):
        self.wr(q.VIA_REG_DIRB, 0x47)
        self.wr(q.VIA_REG_B, 0x40 | 0x3C)
        self.assertEqual(self.aux.level, 1)

    def test_timer_calibration_hack(self):
        for r, v in ((q.VIA_REG_PCR, 0x22), (q.VIA_REG_T2CL, 0x0C), (q.VIA_REG_T2CH, 0x03),
                     (q.VIA_REG_IER, 0x20)):
            self.wr(r, v)
        self.assertEqual(struct.unpack_from(">HH", self.ram, 0xD00), (0x2A00 * 3, 0x079D * 3))


class TestVIA2AndGlue(unittest.TestCase):
    def test_glue_routing(self):
        glue = q.Glue()
        glue.irqs = [IRQ(Recorder()), IRQ(Recorder())]
        glue.reset()
        glue.set_irq(q.GLUE_IRQ_IN_VIA1, 1)        # A/UX mode after reset: VIA1 -> level 6
        self.assertEqual(glue.pending_level, 6)
        glue.set_irq(q.GLUE_IRQ_IN_VIA1, 0)
        glue.auxmode = 1                            # classic: VIA1 -> 1, VIA2 -> 2, SCC -> 4
        glue.set_irq(q.GLUE_IRQ_IN_VIA1, 1)
        self.assertEqual(glue.pending_level, 1)
        glue.set_irq(q.GLUE_IRQ_IN_VIA2, 1)
        self.assertEqual(glue.pending_level, 2)
        glue.set_irq(q.GLUE_IRQ_IN_ESCC, 1)
        self.assertEqual(glue.pending_level, 4)
        glue.set_irq(q.GLUE_IRQ_IN_ASC, 1)           # rerouted to VIA2 CB1 (inverted)
        self.assertEqual(glue.irqs[q.GLUE_IRQ_ASC].handler.level, 0)

    def test_via2_nubus_and_drq(self):
        clock = Clock(32)
        rec = Recorder()
        via2 = q.Q800VIA2(clock, IRQ(rec))
        via2.reset()
        self.assertEqual(via2.a, 0x7F)
        mmio_write(via2, via_reg(q.VIA_REG_IER), 0x80 | q.CA1_INT, 1, 0)
        via2.nubus_irq[q.VIA2_NUBUS_IRQ_INTVIDEO].lower()    # CA1 input high (no edge latched)
        self.assertFalse(via2.ifr & q.CA1_INT)
        via2.nubus_irq[q.VIA2_NUBUS_IRQ_INTVIDEO].raise_()   # active low on port A
        self.assertEqual(via2.a & 0x40, 0)
        self.assertTrue(via2.ifr & q.CA1_INT)                # PCR=0: negative edge
        # DRQ (CA2) is live: inverted ESP drq line low -> reads as asserted
        drq = q.irq_invert(via2.gpio_in[q.VIA2_IRQ_SCSI_DATA_BIT])
        drq.raise_()
        self.assertEqual(mmio_read(via2, via_reg(q.VIA_REG_IFR), 1, 0) & 1, 1)
        drq.lower()
        self.assertEqual(mmio_read(via2, via_reg(q.VIA_REG_IFR), 1, 0) & 1, 0)


class TestMacFB(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(32)
        self.irq = Recorder()
        self.fb = q.MacFB(self.clock, IRQ(self.irq), 640, 480, 8)
        self.fb.reset()

    def test_vga_sense(self):
        fb = self.fb
        # no pull-downs: VGA (ext sense 0x5) pins 4-10 tied -> 0b101 pattern on probe
        mmio_write(fb, q.DAFB_MODE_SENSE, 0, 4, 0)
        self.assertEqual(mmio_read(fb, q.DAFB_MODE_SENSE, 4, 0), 0x7)
        mmio_write(fb, q.DAFB_MODE_SENSE, 4, 4, 0)   # pull down pin 10 -> pin 4 follows
        self.assertEqual(mmio_read(fb, q.DAFB_MODE_SENSE, 4, 0), 0x7 & ((~4 & 7) | 5))

    def test_clut_and_mode_switch(self):
        fb = self.fb
        mmio_write(fb, q.DAFB_LUT_INDEX, 5, 4, 0)
        for v in (1, 2, 3):
            mmio_write(fb, q.DAFB_LUT, v, 4, 0)
        self.assertEqual(bytes(fb.color_palette[15:18]), b"\x01\x02\x03")
        mmio_write(fb, q.DAFB_MODE_CTRL2, 0x71E, 4, 0)
        self.assertEqual(fb.depth, 1)

    def test_vbl_irq(self):
        fb = self.fb
        mmio_write(fb, q.DAFB_INTR_MASK, q.DAFB_INTR_VBL, 4, 0)
        self.clock.warp_to_next_deadline()
        self.clock.run_timers()
        self.assertEqual(self.irq.level, 1)
        mmio_write(fb, q.DAFB_INTR_CLEAR, 0, 4, 0)
        self.assertEqual(self.irq.level, 0)

    def test_png(self):
        self.fb.vram[0x1000:0x1000 + 640] = bytes(range(256)) * 2 + bytes(128)
        w, h, rgb = self.fb.render_rgb()
        self.assertEqual((w, h, len(rgb)), (640, 480, 640 * 480 * 3))
        self.assertEqual(rgb[3:6], b"\xfe\xfe\xfe")   # reset CLUT is inverted gray
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            q.write_png(p, w, h, rgb)
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


class TestPanelFB(unittest.TestCase):
    """DAFB model for the native-panel display type (quadra_panel.py)."""

    def setUp(self):
        self.clock = Clock(32)
        self.fb = q.MacFB(self.clock, IRQ(Recorder()), 1280, 600, 8)
        self.fb.reset()

    def test_qemu_modes_unchanged(self):
        # QEMU's entries keep their indices; panel entries are appended with their own type
        self.assertEqual(q.MACFB_MODE_TABLE[3], (q.MACFB_DISPLAY_VGA, 8, 0x100, 0x702, 640, 480, 0x400, 0x1000))
        self.assertEqual(len([m for m in q.MACFB_MODE_TABLE if m[0] != q.MACFB_DISPLAY_PANEL]), 14)
        self.assertEqual(q.MacFB(self.clock, IRQ(Recorder()), 640, 480, 8).type, q.MACFB_DISPLAY_VGA)
        self.assertEqual(q.MACFB_SENSE_TABLE[q.MACFB_DISPLAY_PANEL][1:], q.MACFB_SENSE_TABLE[q.MACFB_DISPLAY_VGA][1:])

    def test_panel_type_and_sense(self):
        fb, vga = self.fb, q.MacFB(self.clock, IRQ(Recorder()), 640, 480, 8)
        self.assertEqual(fb.type, q.MACFB_DISPLAY_PANEL)
        self.assertEqual((fb.width, fb.height, fb.depth), (1280, 600, 8))
        for pulls in range(8):
            mmio_write(fb, q.DAFB_MODE_SENSE, pulls, 4, 0)
            mmio_write(vga, q.DAFB_MODE_SENSE, pulls, 4, 0)
            self.assertEqual(mmio_read(fb, q.DAFB_MODE_SENSE, 4, 0), mmio_read(vga, q.DAFB_MODE_SENSE, 4, 0))

    def test_mode_switch(self):
        fb = self.fb
        for ctrl1, ctrl2, want in ((0x140, 0x71E, (1280, 600, 1, 1280)), (0x140, 0x702, (1280, 600, 8, 1280)),
                                   (0x500, 0x7FF, (1280, 600, 24, 5120)), (0xD0, 0x700, (800, 600, 8, 832)),
                                   (0x140, 0x502, (1280, 600, 8, 1280))):   # System 7.5.3 clears 0x200
            mmio_write(fb, q.DAFB_MODE_CTRL1 + 2, ctrl1, 2, 0)
            mmio_write(fb, q.DAFB_MODE_CTRL2 + 2, ctrl2, 2, 0)
            self.assertEqual((fb.width, fb.height, fb.depth, fb.mode[6]), want)
            self.assertEqual(fb.mode[7] + fb.mode[6] * fb.height <= q.MACFB_VRAM_SIZE, True)

    def test_render_full_panel(self):
        fb = self.fb
        mmio_write(fb, q.DAFB_MODE_CTRL1 + 2, 0x500, 2, 0)
        mmio_write(fb, q.DAFB_MODE_CTRL2 + 2, 0x7FF, 2, 0)
        last = 0x1000 + 599 * 5120 + 1279 * 4
        fb.vram[last:last + 4] = b"\x00\x12\x34\x56"
        w, h, rgb = fb.render_rgb()
        self.assertEqual((w, h, len(rgb)), (1280, 600, 1280 * 600 * 3))
        self.assertEqual(rgb[-3:], b"\x12\x34\x56")

    def test_unsupported_size(self):
        with self.assertRaises(ValueError):
            qp.check_panel_size(1024, 600)


@unittest.skipUnless(ROM_PATH.exists(), "Quadra 800 ROM not available")
class TestPanelROMPatch(unittest.TestCase):
    """patch_rom_dafb_panel: walk the patched declaration ROM like the Slot Manager would."""

    @classmethod
    def setUpClass(cls):
        cls.rom = ROM_PATH.read_bytes()
        cls.patched = qp.patch_rom_dafb_panel(cls.rom, 1280, 600)

    def test_checksum_and_extent(self):
        p, rom = self.patched, self.rom
        self.assertEqual(int.from_bytes(p[:4], "big"), qp.rom_checksum(p))
        self.assertNotEqual(p[:4], rom[:4])
        changed = [i for i in range(4, len(rom)) if p[i] != rom[i]]
        # only the free area and the three repointed directory entries change
        outside = [i for i in changed if not qp.FREE_START <= i < qp.FREE_END]
        dirs = [qp._find(rom, d, qp.SRSRC_VGA_2MB)[1] for d in (qp.DIR_UNIVERSAL, qp.DIR_VIDPARM, qp.DIR_VIDNAMES)]
        self.assertTrue(outside)
        self.assertTrue(all(any(ea + 1 <= i < ea + 4 for ea in dirs) for i in outside), outside)
        self.assertEqual(q.patch_quadra_rom(rom, width=640, height=480), rom)

    def test_vpblocks(self):
        p = self.patched
        srsrc, _ = qp._find(p, qp.DIR_UNIVERSAL, qp.SRSRC_VGA_2MB)
        got = {}
        for ident, target, _ in qp._entries(p, srsrc):
            if 0x80 <= ident <= 0x87:
                vp, _ = qp._find(p, target, 1)
                base, rb, t, l, b, r = struct.unpack_from(">IH4h", p, vp + 4)
                bpp = struct.unpack_from(">H", p, vp + 4 + 0x20)[0]
                self.assertEqual((base, t, l, b, r), (0, 0, 0, 600, 1280))
                got[bpp] = rb
            if ident == 0x0B:
                self.assertGreaterEqual(struct.unpack_from(">I", p, target)[0], 5120 * 600)
        self.assertEqual(got, {1: 1280, 2: 1280, 4: 1280, 8: 1280, 32: 5120})

    def test_vidparams_match_mode_table(self):
        p = self.patched
        blk, _ = qp._find(p, qp.DIR_VIDPARM, qp.SRSRC_VGA_2MB)
        data = blk + 4
        self.assertEqual(struct.unpack_from(">H", p, data + 0x14)[0], 599)
        table = {m[1]: m for m in q.MACFB_MODE_TABLE if m[0] == q.MACFB_DISPLAY_PANEL and m[4] == 1280}
        for n, bpp in enumerate(qp.DEPTHS):
            rec = data + qp.VIDPARM_REC0 + qp.VIDPARM_REC_SIZE * n
            row_words, ctrl2 = struct.unpack_from(">HH", p, rec)
            words64, skip = struct.unpack_from(">H", p, rec + 0x24)[0], struct.unpack_from(">H", p, rec + 0x2C)[0]
            self.assertEqual((words64 + 1) * 8 + skip, row_words * 4)    # gray fill covers one row
            self.assertEqual((words64 + 1) * 8, 1280 * bpp // 8)
            m = table.get(24 if bpp == 32 else bpp)
            if m is not None:   # what the stock driver will write -> what the DAFB model scans
                self.assertEqual((m[2], m[3]), (row_words, ctrl2 | 0x100))
                self.assertEqual(m[6], row_words * 4)

    def test_family_name(self):
        nm, _ = qp._find(self.patched, qp.DIR_VIDNAMES, qp.SRSRC_VGA_2MB)
        self.assertIn(b"1280x600", self.patched[nm:nm + 32])

    def test_rejects_modified_rom(self):
        with self.assertRaises(ValueError):
            qp.patch_rom_dafb_panel(self.patched, 1280, 600)


class TestSmallChips(unittest.TestCase):
    def test_djmemc_adjusted_size(self):
        m = q.DJMEMC()
        m.reset()
        mmio_write(m, 0x2C, 0x11223344, 4, 0)
        self.assertEqual(mmio_read(m, 0x2C, 1, 0), 0x11)     # impl 4: byte = top byte of reg
        self.assertEqual(mmio_read(m, 0x2C, 2, 0), 0x1122)

    def test_esp_access_rules(self):
        esp = q.ESP(IRQ(Recorder()), IRQ(Recorder()))
        esp.hard_reset()
        regs = q.ESPRegs(esp)
        self.assertEqual(mmio_read(regs, q.ESP_TCHI << 4, 1, 0), q.TCHI_FAS100A)
        self.assertEqual(mmio_read(regs, q.ESP_CFG1 << 4, 1, 0), 7)
        with self.assertRaises(BusError):
            mmio_read(regs, 0, 2, 0x50010000)
        mmio_write(regs, q.ESP_CFG1 << 4, 0x47, 4, 0)       # 32-bit writes are accepted
        self.assertEqual(esp.rregs[q.ESP_CFG1], 0x47)


@unittest.skipUnless(ROM_PATH.exists(), "Quadra 800 ROM not available")
class TestBusMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state, cls.bus = q.create_quadra(ROM_PATH, rtc_time=0)

    def test_reset_vector(self):
        rom = ROM_PATH.read_bytes()
        self.assertEqual(self.bus.read_u32(0), struct.unpack(">I", rom[:4])[0])
        self.assertEqual(self.bus.read_u32(4), 0x40800000 + struct.unpack(">I", rom[4:8])[0])
        self.assertEqual(self.state.pc, self.bus.read_u32(4))

    def test_rom_alias_and_ramio(self):
        b = self.bus
        self.assertEqual(b.read_u32(0x40000010), b.read_u32(0x40800010))
        b.write_u32(0x40800010, 0)  # ROM writes ignored
        self.assertEqual(b.read_u32(0x40000010), b.read_u32(0x40800010))
        self.assertEqual(b.read_u32(0x3F000000), 0)  # ramio above installed RAM
        b.write_u32(0x3F000000, 0x12345678)
        self.assertEqual(b.read_u32(0x3F000000), 0)
        with self.assertRaises(BusError):
            b.read_u8(0x40200000)

    def test_machine_id(self):
        self.assertEqual(self.bus.read_u32(0x5FFFFFFC), 0xA55A2BAD)
        with self.assertRaises(BusError):
            self.bus.read_u8(0x5FFFFFFC)

    def test_nubus_and_holes(self):
        b = self.bus
        for a in (0xFA000000, 0xFE000000, 0x90000000, 0xE0000000, 0xF9400000, 0xF9801000, 0x60000000,
                  0x50004000, 0x50020000):
            with self.assertRaises(BusError, msg=hex(a)):
                b.read_u8(a)
        b.write_u32(0xF9001000, 0xDEADBEEF)
        self.assertEqual(b.read_u32(0xF9001000), 0xDEADBEEF)

    def test_sonic_prom_and_macio_alias(self):
        b = self.bus
        prom = bytes(b.read_u8(0x50008000 + i) for i in range(8))
        self.assertEqual(prom[0], q.revbit8(0x08))
        x = 0
        for i in range(6):
            x ^= prom[i]
        self.assertEqual(prom[7], 0xFF - x)
        self.assertEqual(bytes(b.read_u8(0x50F08000 + i) for i in range(8)), prom)   # alias
        self.assertEqual(b.read_u8(0x50F00000 + (q.VIA_REG_IER << 9)), b.read_u8(0x50000000 + (q.VIA_REG_IER << 9)))


@unittest.skipUnless(SLOW and ROM_PATH.exists(), "slow boot test (set QUADRA_SLOW=1)")
class TestBoot(unittest.TestCase):
    """Milestones measured on QEMU (-icount shift=5): gray desktop by ~138M insns,
    Mac OS splash from sys753-retail.hda by ~185M insns (model: ~150M)."""

    def test_boot_no_disk_gray_desktop(self):
        state, bus = q.create_quadra(ROM_PATH, rtc_time=1704067200)
        res = q.run(state, bus, 160_000_000)
        self.assertEqual(res.reason, "max_insns")
        w, h, rgb = bus.macfb.render_rgb()
        # 50% gray dither: horizontally adjacent pixels alternate black/white mid-screen
        y = 300
        row = [rgb[(y * w + x) * 3] for x in range(200, 216)]
        self.assertTrue(all(row[k] != row[k + 1] for k in range(15)), row)
        self.assertEqual(set(row), {0, 255})

    def test_boot_no_disk_panel_gray_desktop(self):
        state, bus = q.create_quadra(ROM_PATH, rtc_time=1704067200, width=1280, height=600)
        res = q.run(state, bus, 160_000_000)
        self.assertEqual(res.reason, "max_insns")
        w, h, rgb = bus.macfb.render_rgb()
        self.assertEqual((w, h, bus.macfb.depth), (1280, 600, 8))
        for x0, y in ((200, 300), (1240, 590)):      # gray dither reaches the far corner
            row = [rgb[(y * w + x) * 3] for x in range(x0, x0 + 16)]
            self.assertTrue(all(row[k] != row[k + 1] for k in range(15)), row)
            self.assertEqual(set(row), {0, 255})

    @unittest.skipUnless(DISK_PATH.exists(), "disk image missing")
    def test_boot_disk_macos_splash(self):
        state, bus = q.create_quadra(ROM_PATH, disk_path=DISK_PATH, rtc_time=1704067200)
        q.run(state, bus, 150_000_000)
        self.assertGreater(bus.esp.stats["bytes_in"], 1 << 20)
        w, h, rgb = bus.macfb.render_rgb()
        # the "happy Mac" face in the splash is light blue (R < B)
        x, y = 280, 120
        r, g, b = rgb[(y * w + x) * 3:(y * w + x) * 3 + 3]
        self.assertLess(r, b)


if __name__ == "__main__":
    unittest.main()
