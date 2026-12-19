#!/usr/bin/env python3
"""Macintosh Quadra 800 machine model (port of QEMU 11.1 `-M q800`).

Boots a real Quadra 800 ROM (F1ACAD13) + System 7.5.3 on the Python Motorola
68040 reference CPU in `m68k_frontend.py`.  Every device is a faithful port of
the QEMU device the q800 machine instantiates (file references in each class
docstring), so this file doubles as the device-level specification for a later
native Transmeta TM5800 implementation.

Memory map (physical, see hw/m68k/q800.c):
  0x00000000-0x3FFFFFFF  "ramio": RAM (ram_mb) then reads-as-zero/writes-ignored
  0x40000000-0x400FFFFF  ROM alias            0x40800000-0x408FFFFF  ROM
  0x50000000-0x5003FFFF  mac-io container (VIA1/VIA2/SONIC/SCC/djMEMC/ESP/PDMA/
                         ASC/IOSB/SWIM), holes -> bus error
  0x50008000-0x50008FFF  SONIC MAC-address PROM (system-level, overrides mac-io)
  0x50040000-0x53FFFFFF  mac-io alias (address & 0x3FFFF re-dispatched at IO_BASE)
  0x5FFFFFFC             machine ID 0xA55A2BAD (32-bit accesses only)
  0x90000000-0xEFFFFFFF  NuBus super slots 9..E (empty -> bus error)
  0xF9000000-0xFEFFFFFF  NuBus slots 9..E; slot 9 = DAFB framebuffer:
                         VRAM @ +0 (4 MiB), DAFB regs @ +0x800000 (4 KiB)
  everything else        unassigned -> bus error

Time: QEMU_CLOCK_VIRTUAL = retired instructions * ns_per_insn (+ idle warps),
i.e. QEMU `-icount shift=5,sleep=off` with the default 32 ns/insn.
"""

from __future__ import annotations

import argparse
import calendar
import struct
import sys
import time as _time
import zlib
from pathlib import Path

from quadra_core import (
    INT64_MAX,
    NANOSECONDS_PER_SECOND,
    SCALE_MS,
    BusError,
    Clock,
    Container,
    IRQ,
    MMIORegion,
    irq_invert,
    mmio_read,
    mmio_write,
    muldiv64,
    or_irq,
)

import m68k_frontend as _cpu
import quadra_panel as _panel

# ---------------------------------------------------------------------------
# Machine constants (hw/m68k/q800.c)
# ---------------------------------------------------------------------------

MACROM_ADDR = 0x40800000
MACROM_SIZE = 0x00100000
IO_BASE = 0x50000000
IO_SLICE = 0x00040000
IO_SLICE_MASK = IO_SLICE - 1
IO_SIZE = 0x04000000

VIA_BASE = IO_BASE + 0x00000
SONIC_PROM_BASE = IO_BASE + 0x08000
SONIC_BASE = IO_BASE + 0x0A000
SCC_BASE = IO_BASE + 0x0C020
DJMEMC_BASE = IO_BASE + 0x0E000
ESP_BASE = IO_BASE + 0x10000
ESP_PDMA = IO_BASE + 0x10100
ASC_BASE = IO_BASE + 0x14000
IOSB_BASE = IO_BASE + 0x18000
SWIM_BASE = IO_BASE + 0x1E000
SONIC_PROM_SIZE = 0x1000
VIA_SIZE = 0x2000

VIDEO_BASE = 0xF9000000
MAC_CLOCK = 3686418
RAM_SIZE = 0x40000000
Q800_MACHINE_ID = 0xA55A2BAD
MACHINE_ID_ADDR = 0x5FFFFFFC

NUBUS_SUPER_SLOT_SIZE = 0x10000000
NUBUS_SLOT_SIZE = 0x01000000
NUBUS_SLOT_BASE = NUBUS_SUPER_SLOT_SIZE * (0xE + 1)  # 0xF0000000
MAC_NUBUS_FIRST_SLOT = 0x9
MAC_NUBUS_LAST_SLOT = 0xE

DEFAULT_NS_PER_INSN = 32  # -icount shift=5

# ---------------------------------------------------------------------------
# MOS 6522 VIA (hw/misc/mos6522.c)
# ---------------------------------------------------------------------------

CA2_INT_BIT, CA1_INT_BIT, SR_INT_BIT, CB2_INT_BIT, CB1_INT_BIT, T2_INT_BIT, T1_INT_BIT = range(7)
CA2_INT = 1 << CA2_INT_BIT
CA1_INT = 1 << CA1_INT_BIT
SR_INT = 1 << SR_INT_BIT
CB2_INT = 1 << CB2_INT_BIT
CB1_INT = 1 << CB1_INT_BIT
T2_INT = 1 << T2_INT_BIT
T1_INT = 1 << T1_INT_BIT
IER_SET = 0x80
T1MODE = 0xC0
T1MODE_CONT = 0x40
CB2_CTRL_MASK, CB2_CTRL_SHIFT = 0xE0, 5
CB1_CTRL_MASK, CB1_CTRL_SHIFT = 0x10, 4
CA2_CTRL_MASK, CA2_CTRL_SHIFT = 0x0E, 1
CA1_CTRL_MASK, CA1_CTRL_SHIFT = 0x01, 0
C2_POS = 0x2
C2_IND = 0x1
C1_POS = 0x1

(VIA_REG_B, VIA_REG_A, VIA_REG_DIRB, VIA_REG_DIRA, VIA_REG_T1CL, VIA_REG_T1CH, VIA_REG_T1LL,
 VIA_REG_T1LH, VIA_REG_T2CL, VIA_REG_T2CH, VIA_REG_SR, VIA_REG_ACR, VIA_REG_PCR, VIA_REG_IFR,
 VIA_REG_IER, VIA_REG_ANH) = range(16)

VIA_TIMER_FREQ = 783360


class MOS6522Timer:
    __slots__ = ("index", "latch", "counter_value", "load_time", "next_irq_time", "frequency", "timer")

    def __init__(self, index: int):
        self.index = index
        self.latch = 0
        self.counter_value = 0
        self.load_time = 0
        self.next_irq_time = 0   # QEMU objects are zero-initialised
        self.frequency = 0
        self.timer = None


class MOS6522(MMIORegion):
    """hw/misc/mos6522.c core.  Subclasses (Q800 VIA1/VIA2) wrap read/write.

    Register offsets on the Quadra are (addr >> 9) & 0xF (mac_via.c).
    The 5 gpio inputs (CA2, CA1, SR, CB2, CB1) are `self.gpio_in[n]`.
    """

    size = VIA_SIZE
    valid_min, valid_max = 1, 4

    def __init__(self, clock: Clock, irq: IRQ, name: str):
        self.clock = clock
        self.irq = irq
        self.name = name
        self.a = self.b = self.dira = self.dirb = 0
        self.sr = self.acr = self.pcr = self.ifr = self.ier = 0
        self.last_irq_levels = 0
        self.frequency = 0  # qdev property default
        self.timers = [MOS6522Timer(0), MOS6522Timer(1)]
        self.timers[0].timer = clock.new_timer(self._timer1_cb, name=f"{name}.t1")
        self.timers[1].timer = clock.new_timer(self._timer2_cb, name=f"{name}.t2")
        self.gpio_in = [IRQ(self.set_irq, n, f"{name}.in{n}") for n in range(5)]

    # -- hooks (MOS6522DeviceClass) --
    def portA_write(self) -> None:
        pass

    def portB_write(self) -> None:
        pass

    # -- mos6522_update_irq / mos6522_set_irq --
    def update_irq(self) -> None:
        self.irq.set(1 if (self.ifr & self.ier) else 0)

    def set_irq(self, n: int, level: int) -> None:
        last_level = 1 if (self.last_irq_levels & (1 << n)) else 0
        last_ifr = self.ifr
        positive_edge = True
        if n != SR_INT_BIT and level == last_level:
            return
        if last_level == 1 and level == 0:
            positive_edge = False
        if n == CA2_INT_BIT:
            ctrl = (self.pcr & CA2_CTRL_MASK) >> CA2_CTRL_SHIFT
            if (positive_edge and (ctrl & C2_POS)) or (not positive_edge and not (ctrl & C2_POS)):
                self.ifr |= 1 << n
        elif n == CA1_INT_BIT:
            ctrl = (self.pcr & CA1_CTRL_MASK) >> CA1_CTRL_SHIFT
            if (positive_edge and (ctrl & C1_POS)) or (not positive_edge and not (ctrl & C1_POS)):
                self.ifr |= 1 << n
        elif n == SR_INT_BIT:
            self.ifr |= 1 << n
        elif n == CB2_INT_BIT:
            ctrl = (self.pcr & CB2_CTRL_MASK) >> CB2_CTRL_SHIFT
            if (positive_edge and (ctrl & C2_POS)) or (not positive_edge and not (ctrl & C2_POS)):
                self.ifr |= 1 << n
        elif n == CB1_INT_BIT:
            ctrl = (self.pcr & CB1_CTRL_MASK) >> CB1_CTRL_SHIFT
            if (positive_edge and (ctrl & C1_POS)) or (not positive_edge and not (ctrl & C1_POS)):
                self.ifr |= 1 << n
        if self.ifr != last_ifr:
            self.update_irq()
        if level:
            self.last_irq_levels |= 1 << n
        else:
            self.last_irq_levels &= ~(1 << n)

    # -- counters --
    def _get_counter_value(self, ti: MOS6522Timer) -> int:
        return muldiv64(self.clock.now_ns() - ti.load_time, ti.frequency, NANOSECONDS_PER_SECOND)

    def _get_load_time(self, ti: MOS6522Timer) -> int:
        return self.clock.now_ns()

    def _get_counter(self, ti: MOS6522Timer) -> int:
        d = self._get_counter_value(ti)
        if ti.index == 0:
            # the timer goes down from latch to -1 (period of latch + 2)
            if d <= ti.counter_value + 1:
                counter = (ti.counter_value - d) & 0xFFFF
            else:
                counter = (d - (ti.counter_value + 1)) % (ti.latch + 2)
                counter = (ti.latch - counter) & 0xFFFF
        else:
            counter = (ti.counter_value - d) & 0xFFFF
        return counter

    def _set_counter(self, ti: MOS6522Timer, val: int) -> None:
        ti.load_time = self._get_load_time(ti)
        ti.counter_value = val
        if ti.index == 0:
            self._timer1_update(ti, ti.load_time)
        else:
            self._timer2_update(ti, ti.load_time)

    def _get_next_irq_time(self, ti: MOS6522Timer, current_time: int) -> int:
        if ti.frequency == 0:
            return INT64_MAX
        d = muldiv64(self.clock.now_ns() - ti.load_time, ti.frequency, NANOSECONDS_PER_SECOND)
        if d <= ti.counter_value + 1:
            counter = (ti.counter_value - d) & 0xFFFF
        else:
            counter = (d - (ti.counter_value + 1)) % (ti.latch + 2)
            counter = (ti.latch - counter) & 0xFFFF
        if counter == 0xFFFF:
            next_time = d + ti.latch + 1
        elif counter == 0:
            next_time = d + ti.latch + 2
        else:
            next_time = d + counter
        next_time = muldiv64(next_time, NANOSECONDS_PER_SECOND, ti.frequency) + ti.load_time
        if next_time <= current_time:
            next_time = current_time + 1
        return next_time

    def _timer1_update(self, ti: MOS6522Timer, current_time: int) -> None:
        ti.next_irq_time = self._get_next_irq_time(ti, current_time)
        if (self.ier & T1_INT) == 0 or (self.acr & T1MODE) != T1MODE_CONT:
            ti.timer.delete()
        else:
            ti.timer.mod_ns(ti.next_irq_time)

    def _timer2_update(self, ti: MOS6522Timer, current_time: int) -> None:
        ti.next_irq_time = self._get_next_irq_time(ti, current_time)
        if (self.ier & T2_INT) == 0:
            ti.timer.delete()
        else:
            ti.timer.mod_ns(ti.next_irq_time)

    def _timer1_cb(self, _opaque) -> None:
        ti = self.timers[0]
        self._timer1_update(ti, ti.next_irq_time)
        self.ifr |= T1_INT
        self.update_irq()

    def _timer2_cb(self, _opaque) -> None:
        ti = self.timers[1]
        self._timer2_update(ti, ti.next_irq_time)
        self.ifr |= T2_INT
        self.update_irq()

    # -- mos6522_read / mos6522_write --
    def via_read(self, addr: int) -> int:
        now = self.clock.now_ns()
        t0, t1 = self.timers
        if now >= t0.next_irq_time:
            self._timer1_update(t0, now)
            self.ifr |= T1_INT
        if now >= t1.next_irq_time:
            self._timer2_update(t1, now)
            self.ifr |= T2_INT
        if addr == VIA_REG_B:
            val = self.b
            ctrl = (self.pcr & CB2_CTRL_MASK) >> CB2_CTRL_SHIFT
            if not (ctrl & C2_IND):
                self.ifr &= ~CB2_INT
            self.ifr &= ~CB1_INT
            self.update_irq()
        elif addr in (VIA_REG_A, VIA_REG_ANH):
            val = self.a
            ctrl = (self.pcr & CA2_CTRL_MASK) >> CA2_CTRL_SHIFT
            if not (ctrl & C2_IND):
                self.ifr &= ~CA2_INT
            self.ifr &= ~CA1_INT
            self.update_irq()
        elif addr == VIA_REG_DIRB:
            val = self.dirb
        elif addr == VIA_REG_DIRA:
            val = self.dira
        elif addr == VIA_REG_T1CL:
            val = self._get_counter(t0) & 0xFF
            self.ifr &= ~T1_INT
            self.update_irq()
        elif addr == VIA_REG_T1CH:
            val = self._get_counter(t0) >> 8
            self.update_irq()
        elif addr == VIA_REG_T1LL:
            val = t0.latch & 0xFF
        elif addr == VIA_REG_T1LH:
            val = (t0.latch >> 8) & 0xFF
        elif addr == VIA_REG_T2CL:
            val = self._get_counter(t1) & 0xFF
            self.ifr &= ~T2_INT
            self.update_irq()
        elif addr == VIA_REG_T2CH:
            val = self._get_counter(t1) >> 8
        elif addr == VIA_REG_SR:
            val = self.sr
            self.ifr &= ~SR_INT
            self.update_irq()
        elif addr == VIA_REG_ACR:
            val = self.acr
        elif addr == VIA_REG_PCR:
            val = self.pcr
        elif addr == VIA_REG_IFR:
            val = self.ifr
            if self.ifr & self.ier:
                val |= 0x80
        else:  # VIA_REG_IER
            val = self.ier | 0x80
        return val

    def via_write(self, addr: int, val: int) -> None:
        now = self.clock.now_ns
        t0, t1 = self.timers
        if addr == VIA_REG_B:
            self.b = ((self.b & ~self.dirb) | (val & self.dirb)) & 0xFF
            self.portB_write()
            ctrl = (self.pcr & CB2_CTRL_MASK) >> CB2_CTRL_SHIFT
            if not (ctrl & C2_IND):
                self.ifr &= ~CB2_INT
            self.ifr &= ~CB1_INT
            self.update_irq()
        elif addr in (VIA_REG_A, VIA_REG_ANH):
            self.a = ((self.a & ~self.dira) | (val & self.dira)) & 0xFF
            self.portA_write()
            ctrl = (self.pcr & CA2_CTRL_MASK) >> CA2_CTRL_SHIFT
            if not (ctrl & C2_IND):
                self.ifr &= ~CA2_INT
            self.ifr &= ~CA1_INT
            self.update_irq()
        elif addr == VIA_REG_DIRB:
            self.dirb = val & 0xFF
        elif addr == VIA_REG_DIRA:
            self.dira = val & 0xFF
        elif addr in (VIA_REG_T1CL, VIA_REG_T1LL):
            t0.latch = ((t0.latch & 0xFF00) | val) & 0xFFFF
            self._timer1_update(t0, now())
        elif addr == VIA_REG_T1CH:
            t0.latch = ((t0.latch & 0xFF) | (val << 8)) & 0xFFFF
            self.ifr &= ~T1_INT
            self._set_counter(t0, t0.latch)
        elif addr == VIA_REG_T1LH:
            t0.latch = ((t0.latch & 0xFF) | (val << 8)) & 0xFFFF
            self.ifr &= ~T1_INT
            self._timer1_update(t0, now())
        elif addr == VIA_REG_T2CL:
            t1.latch = ((t1.latch & 0xFF00) | val) & 0xFFFF
        elif addr == VIA_REG_T2CH:
            t1.latch = ((t1.latch & 0xFF) | (val << 8)) & 0xFFFF
            self.ifr &= ~T2_INT
            self._set_counter(t1, t1.latch)
        elif addr == VIA_REG_SR:
            self.sr = val & 0xFF
        elif addr == VIA_REG_ACR:
            self.acr = val & 0xFF
            self._timer1_update(t0, now())
        elif addr == VIA_REG_PCR:
            self.pcr = val & 0xFF
        elif addr == VIA_REG_IFR:
            self.ifr &= ~val & 0xFF
            self.update_irq()
        else:  # VIA_REG_IER
            if val & IER_SET:
                self.ier |= val & 0x7F
            else:
                self.ier &= ~val & 0xFF
            self.update_irq()
            self._timer1_update(t0, now())
            self._timer2_update(t1, now())

    def reset_6522(self) -> None:
        """mos6522_reset_hold."""
        self.b = 0
        self.a = 0
        self.dirb = 0xFF
        self.dira = 0
        self.sr = self.acr = self.pcr = self.ifr = self.ier = 0
        t0, t1 = self.timers
        t0.frequency = self.frequency
        t0.latch = 0xFFFF
        self._set_counter(t0, 0xFFFF)
        t0.timer.delete()
        t1.frequency = self.frequency
        t1.latch = 0xFFFF
        t1.timer.delete()


# ---------------------------------------------------------------------------
# ADB bus + keyboard + mouse (hw/input/adb.c, adb-kbd.c, adb-mouse.c)
# ---------------------------------------------------------------------------

ADB_BUSRESET = 0x00
ADB_FLUSH = 0x01
ADB_WRITEREG = 0x08
ADB_READREG = 0x0C
ADB_CMD_SELF_TEST = 0xFF
ADB_CMD_CHANGE_ID = 0xFE
ADB_CMD_CHANGE_ID_AND_ACT = 0xFD
ADB_CMD_CHANGE_ID_AND_ENABLE = 0x00
ADB_DEVID_KEYBOARD = 2
ADB_DEVID_MOUSE = 3
ADB_STATUS_BUSTIMEOUT = 0x1
ADB_STATUS_POLLREPLY = 0x2
ADB_RET_NOTPRESENT = -2
ADB_MOUSE_BUTTON_LEFT = 0x01
ADB_MOUSE_BUTTON_RIGHT = 0x02


class ADBKeyboard:
    """hw/input/adb-kbd.c (Apple Standard Keyboard, handler 1)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.handler = 1
        self.devaddr = ADB_DEVID_KEYBOARD
        self.data = bytearray(128)
        self.rptr = self.wptr = self.count = 0

    def put_keycode(self, keycode: int) -> None:
        if self.count < len(self.data):
            self.data[self.wptr] = keycode & 0xFF
            self.wptr += 1
            if self.wptr == len(self.data):
                self.wptr = 0
            self.count += 1

    def _poll(self, obuf: bytearray) -> int:
        if self.count == 0:
            return 0
        keycode = self.data[self.rptr]
        self.rptr += 1
        if self.rptr == len(self.data):
            self.rptr = 0
        self.count -= 1
        if keycode == 0x7F:
            obuf[0] = 0x7F
            obuf[1] = 0x7F
        else:
            obuf[0] = keycode
            obuf[1] = 0xFF
        return 2

    def request(self, obuf: bytearray, buf: bytes, length: int) -> int:
        if (buf[0] & 0x0F) == ADB_FLUSH:
            self.wptr = self.rptr = self.count = 0
            return 0
        cmd = buf[0] & 0xC
        reg = buf[0] & 0x3
        olen = 0
        if cmd == ADB_WRITEREG:
            if reg == 3:
                b2 = buf[2]
                if b2 == ADB_CMD_SELF_TEST:
                    pass
                elif b2 in (ADB_CMD_CHANGE_ID, ADB_CMD_CHANGE_ID_AND_ACT, ADB_CMD_CHANGE_ID_AND_ENABLE):
                    self.devaddr = buf[1] & 0xF
                else:
                    self.devaddr = buf[1] & 0xF
                    if b2 in (1, 2, 3):
                        self.handler = b2
        elif cmd == ADB_READREG:
            if reg == 0:
                olen = self._poll(obuf)
            elif reg == 2:
                obuf[0] = 0x00
                obuf[1] = 0x07
                olen = 2
            elif reg == 3:
                obuf[0] = self.devaddr
                obuf[1] = self.handler
                olen = 2
        return olen

    def has_data(self) -> bool:
        return self.count > 0


class ADBMouse:
    """hw/input/adb-mouse.c (classic Apple mouse, handler 2)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.handler = 2
        self.devaddr = ADB_DEVID_MOUSE
        self.buttons_state = self.last_buttons_state = 0
        self.dx = self.dy = self.dz = 0

    def _poll(self, obuf: bytearray) -> int:
        if self.last_buttons_state == self.buttons_state and self.dx == 0 and self.dy == 0:
            return 0
        dx = max(-63, min(63, self.dx))
        dy = max(-63, min(63, self.dy))
        self.dx -= dx
        self.dy -= dy
        self.last_buttons_state = self.buttons_state
        dx &= 0x7F
        dy &= 0x7F
        if not (self.buttons_state & ADB_MOUSE_BUTTON_LEFT):
            dy |= 0x80
        if not (self.buttons_state & ADB_MOUSE_BUTTON_RIGHT):
            dx |= 0x80
        obuf[0] = dy
        obuf[1] = dx
        return 2

    def request(self, obuf: bytearray, buf: bytes, length: int) -> int:
        if (buf[0] & 0x0F) == ADB_FLUSH:
            self.buttons_state = self.last_buttons_state
            self.dx = self.dy = self.dz = 0
            return 0
        cmd = buf[0] & 0xC
        reg = buf[0] & 0x3
        olen = 0
        if cmd == ADB_WRITEREG:
            if reg == 3:
                if length != 3:
                    return 0
                b2 = buf[2]
                if b2 == ADB_CMD_SELF_TEST:
                    pass
                elif b2 in (ADB_CMD_CHANGE_ID, ADB_CMD_CHANGE_ID_AND_ACT, ADB_CMD_CHANGE_ID_AND_ENABLE):
                    self.devaddr = buf[1] & 0xF
                else:
                    self.devaddr = buf[1] & 0xF
                    if b2 in (1, 2):
                        self.handler = b2
        elif cmd == ADB_READREG:
            if reg == 0:
                olen = self._poll(obuf)
            elif reg == 3:
                obuf[0] = self.devaddr
                obuf[1] = self.handler
                olen = 2
        return olen

    def has_data(self) -> bool:
        return not (self.last_buttons_state == self.buttons_state and self.dx == 0 and self.dy == 0)


class ADBBus:
    """hw/input/adb.c ADBBusState incl. the autopoll timer."""

    def __init__(self, clock: Clock):
        self.clock = clock
        self.devices: list = []
        self.status = 0
        self.pending = 0
        self.poll_index = 0
        self.autopoll_enabled = False
        self.autopoll_blocked = False
        self.autopoll_mask = 0
        self.autopoll_rate_ms = 0
        self.autopoll_cb = None
        self.autopoll_timer = clock.new_timer(self._autopoll, scale=SCALE_MS, name="adb.autopoll")

    def reset(self) -> None:  # adb_bus_reset_hold
        self.autopoll_enabled = False
        self.autopoll_mask = 0xFFFF
        self.autopoll_rate_ms = 20

    def _do_request(self, obuf: bytearray, buf: bytes, length: int) -> int:
        cmd = buf[0] & 0xF
        if cmd == ADB_BUSRESET:
            for d in self.devices:
                d.reset()
            self.status = 0
            return 0
        self.pending = 0
        for d in self.devices:
            if d.has_data():
                self.pending |= 1 << d.devaddr
        self.status = 0
        devaddr = buf[0] >> 4
        for d in self.devices:
            if d.devaddr == devaddr:
                olen = d.request(obuf, buf, length)
                if not olen:
                    self.status |= ADB_STATUS_BUSTIMEOUT
                return olen
        self.status |= ADB_STATUS_BUSTIMEOUT
        return ADB_RET_NOTPRESENT

    def request(self, obuf: bytearray, buf: bytes, length: int) -> int:
        assert self.autopoll_blocked
        return self._do_request(obuf, buf, length)

    def poll(self, obuf: bytearray, poll_mask: int) -> int:
        olen = 0
        n = len(self.devices)
        for _ in range(n):
            if self.poll_index >= n:
                self.poll_index = 0
            d = self.devices[self.poll_index]
            if (1 << d.devaddr) & poll_mask:
                b0 = ADB_READREG | (d.devaddr << 4)
                sub = bytearray(16)
                olen = self._do_request(sub, bytes([b0]), 1)
                if olen > 0:
                    self.status |= ADB_STATUS_POLLREPLY
                    obuf[0] = b0
                    obuf[1:1 + olen] = sub[:olen]
                    return olen + 1
            self.poll_index += 1
        return olen

    def _arm(self) -> None:
        self.autopoll_timer.mod(self.clock.now_ms() + self.autopoll_rate_ms)

    def set_autopoll_enabled(self, enabled: bool) -> None:
        if self.autopoll_enabled != enabled:
            self.autopoll_enabled = enabled
            if enabled:
                self._arm()
            else:
                self.autopoll_timer.delete()

    def set_autopoll_mask(self, mask: int) -> None:
        if self.autopoll_mask != mask:
            self.autopoll_mask = mask
            if self.autopoll_enabled and self.autopoll_mask:
                self._arm()
            else:
                self.autopoll_timer.delete()

    def autopoll_block(self) -> None:
        self.autopoll_blocked = True
        if self.autopoll_enabled:
            self.autopoll_timer.delete()

    def autopoll_unblock(self) -> None:
        self.autopoll_blocked = False
        if self.autopoll_enabled:
            self._arm()

    def _autopoll(self, _opaque) -> None:
        if not self.autopoll_blocked:
            self.autopoll_cb()
        self._arm()


# ---------------------------------------------------------------------------
# Q800 VIA1 (hw/misc/mac_via.c): ADB transceiver, RTC/PRAM, 60 Hz / 1 Hz
# ---------------------------------------------------------------------------

VIA1A_CPUID_MASK = 0x02 | 0x04 | 0x10 | 0x40
VIA1A_CPUID_Q800 = 0x02 | 0x10
VIA1B_vMystery = 0x40
VIA1B_vADBS2 = 0x20
VIA1B_vADBS1 = 0x10
VIA1B_vADBInt = 0x08
VIA1B_vRTCEnb = 0x04
VIA1B_vRTCClk = 0x02
VIA1B_vRTCData = 0x01
VIA1B_vADB_StateMask = VIA1B_vADBS1 | VIA1B_vADBS2
VIA1B_vADB_StateShift = 4
VIA1ACR_vShiftOut = 0x10
ADB_STATE_NEW, ADB_STATE_EVEN, ADB_STATE_ODD, ADB_STATE_IDLE = 0, 1, 2, 3
VIA_60HZ_TIMER_PERIOD_NS = 16625800
RTC_OFFSET = 2082844800
VIA1_IRQ_ONE_SECOND_BIT = CA2_INT_BIT
VIA1_IRQ_60HZ_BIT = CA1_INT_BIT
VIA1_IRQ_ADB_READY_BIT = SR_INT_BIT

REG_0, REG_1, REG_2, REG_3, REG_TEST, REG_WPROTECT, REG_PRAM_ADDR = 0, 1, 2, 3, 4, 5, 6
REG_PRAM_ADDR_LAST = REG_PRAM_ADDR + 19
REG_PRAM_SECT = REG_PRAM_ADDR_LAST + 1
REG_PRAM_SECT_LAST = REG_PRAM_SECT + 7
REG_INVALID = REG_PRAM_SECT_LAST + 1
REG_EMPTY = 0xFF

MACOS_TIMEDBRA = 0xD00
MACOS_TIMESCCB = 0xD02
MACOS_TIMEDBRA_VALUE = 0x2A00 * 3
MACOS_TIMESCCB_VALUE = 0x079D * 3


def via1_rtc_compact_cmd(value: int) -> int:
    read = value & 0x80
    value &= 0x7F
    if (value & 0x78) == 0x38:
        return read | (REG_PRAM_SECT + (value & 0x07))
    if (value & 0x03) == 0x01:
        value >>= 2
        if (value & 0x18) == 0:
            return read | (REG_0 + (value & 0x03))
        if value == 0x0C and not read:
            return REG_TEST
        if value == 0x0D and not read:
            return REG_WPROTECT
        if (value & 0x1C) == 0x08:
            return read | (REG_PRAM_ADDR + 0x10 + (value & 0x03))
        if (value & 0x10) == 0x10:
            return read | (REG_PRAM_ADDR + (value & 0x0F))
    return REG_INVALID


class Q800VIA1(MOS6522):
    def __init__(self, clock: Clock, irq: IRQ, auxmode_irq: IRQ, phys_ram: bytearray,
                 *, rtc_time: int | None = None, pram: bytes | None = None):
        super().__init__(clock, irq, "via1")
        self.auxmode_irq = auxmode_irq
        self.ram = phys_ram  # for the timer-calibration hack (address_space_memory 0xD00)
        self.adb = ADBBus(clock)
        self.adb.autopoll_cb = self._adb_via_poll
        self.kbd = ADBKeyboard()
        self.mouse = ADBMouse()
        self.adb.devices = [self.kbd, self.mouse]
        self.PRAM = bytearray(256)
        if pram:
            self.PRAM[:len(pram)] = pram[:256]
        self.pram_writes = 0
        self.last_b = 0
        self.data_out = self.data_out_cnt = 0
        self.data_in = self.data_in_cnt = 0
        self.cmd = self.alt = 0
        self.wprotect = False
        self.adb_data_in = bytearray(128)
        self.adb_data_out = bytearray(16)
        self.adb_data_in_size = self.adb_data_in_index = self.adb_data_out_index = 0
        self.adb_autopoll_cmd = 0
        self.timer_hack_state = 0
        self.code_invalidate = None  # set by QuadraBus: RAM written behind the CPU's back
        self.adb_data_ready = self.gpio_in[VIA1_IRQ_ADB_READY_BIT]
        # realize: 1 Hz + 60 Hz timers armed at realize time, RTC base from host clock
        self.one_second_timer = clock.new_timer(self._one_second, scale=SCALE_MS, name="via1.1hz")
        self._one_second_update()
        self.sixty_hz_timer = clock.new_timer(self._sixty_hz, name="via1.60hz")
        self._sixty_hz_update()
        if rtc_time is None:
            rtc_time = calendar.timegm(_time.gmtime())
        self.tick_offset = (int(rtc_time) + RTC_OFFSET) & 0xFFFFFFFF

    def reset(self) -> None:
        """mos6522_q800_via1_reset_hold (ADB bus child resets first)."""
        self.adb.reset()
        self.kbd.reset()
        self.mouse.reset()
        self.reset_6522()
        self.timers[0].frequency = VIA_TIMER_FREQ
        self.timers[1].frequency = VIA_TIMER_FREQ
        self.b = VIA1B_vADB_StateMask | VIA1B_vADBInt | VIA1B_vRTCEnb
        self.adb.set_autopoll_enabled(True)
        self.cmd = REG_EMPTY
        self.alt = REG_EMPTY
        self.timer_hack_state = 0

    # -- 60 Hz / 1 Hz --
    def _sixty_hz_update(self) -> None:
        nxt = (self.clock.now_ns() + VIA_60HZ_TIMER_PERIOD_NS) // VIA_60HZ_TIMER_PERIOD_NS * VIA_60HZ_TIMER_PERIOD_NS
        self.sixty_hz_timer.mod_ns(nxt)

    def _one_second_update(self) -> None:
        nxt = (self.clock.now_ms() + 1000) // 1000 * 1000
        self.one_second_timer.mod(nxt)

    def _sixty_hz(self, _opaque) -> None:
        irq = self.gpio_in[VIA1_IRQ_60HZ_BIT]
        irq.lower()
        irq.raise_()
        self._sixty_hz_update()

    def _one_second(self, _opaque) -> None:
        irq = self.gpio_in[VIA1_IRQ_ONE_SECOND_BIT]
        irq.lower()
        irq.raise_()
        self._one_second_update()

    # -- RTC / PRAM --
    def _rtc_update(self) -> None:
        if self.b & VIA1B_vRTCEnb:
            return
        if self.dirb & VIA1B_vRTCData:
            if not (self.last_b & VIA1B_vRTCClk) and (self.b & VIA1B_vRTCClk):
                self.data_out = ((self.data_out << 1) | (self.b & VIA1B_vRTCData)) & 0xFF
                self.data_out_cnt += 1
        else:
            if (self.last_b & VIA1B_vRTCClk) and not (self.b & VIA1B_vRTCClk) and self.data_in_cnt:
                self.b = (self.b & ~VIA1B_vRTCData) | ((self.data_in >> 7) & VIA1B_vRTCData)
                self.data_in = (self.data_in << 1) & 0xFF
                self.data_in_cnt -= 1
            return
        if self.data_out_cnt != 8:
            return
        self.data_out_cnt = 0
        if self.cmd == REG_EMPTY:
            cmd = via1_rtc_compact_cmd(self.data_out)
            if cmd == REG_INVALID:
                return
            if cmd & 0x80:
                r = cmd & 0x7F
                if REG_0 <= r <= REG_3:
                    t = (self.tick_offset + self.clock.now_ns() // NANOSECONDS_PER_SECOND) & 0xFFFFFFFF
                    self.data_in = (t >> ((cmd & 0x03) << 3)) & 0xFF
                    self.data_in_cnt = 8
                elif REG_PRAM_ADDR <= r <= REG_PRAM_ADDR_LAST:
                    self.data_in = self.PRAM[r - REG_PRAM_ADDR]
                    self.data_in_cnt = 8
                elif REG_PRAM_SECT <= r <= REG_PRAM_SECT_LAST:
                    self.cmd = cmd
                else:  # pragma: no cover
                    raise AssertionError("bad rtc cmd")
                return
            if cmd == REG_WPROTECT or not self.wprotect:
                self.cmd = cmd
            return
        if self.alt == REG_EMPTY:
            c = self.cmd & 0x7F
            if REG_0 <= c <= REG_3:
                self.cmd = REG_EMPTY  # FIXME in QEMU: seconds writes ignored
            elif c == REG_TEST:
                self.cmd = REG_EMPTY
            elif c == REG_WPROTECT:
                self.wprotect = bool(self.data_out & 0x80)
                self.cmd = REG_EMPTY
            elif REG_PRAM_ADDR <= c <= REG_PRAM_ADDR_LAST:
                self.PRAM[self.cmd - REG_PRAM_ADDR] = self.data_out
                self.pram_writes += 1
                self.cmd = REG_EMPTY
            elif REG_PRAM_SECT <= c <= REG_PRAM_SECT_LAST:
                addr = (self.data_out >> 2) & 0x1F
                sector = c - REG_PRAM_SECT
                if self.cmd & 0x80:
                    self.data_in = self.PRAM[sector * 32 + addr]
                    self.data_in_cnt = 8
                    self.cmd = REG_EMPTY
                else:
                    self.alt = addr
            return
        assert REG_PRAM_SECT <= self.cmd <= REG_PRAM_SECT_LAST
        sector = self.cmd - REG_PRAM_SECT
        self.PRAM[sector * 32 + self.alt] = self.data_out
        self.pram_writes += 1
        self.alt = REG_EMPTY
        self.cmd = REG_EMPTY

    # -- ADB transceiver --
    def _adb_via_poll(self) -> None:
        adb = self.adb
        adb.autopoll_block()
        if self.adb_data_in_size > 0 and self.adb_data_in_index == 0:
            self.sr = self.adb_data_out[0]
            self.b &= ~VIA1B_vADBInt
            self.adb_data_ready.raise_()
        else:
            self.adb_data_in_index = 0
            self.adb_data_out_index = 0
            obuf = bytearray(9)
            olen = adb.poll(obuf, adb.autopoll_mask)
            if olen > 0:
                self.sr = obuf[0]
                olen -= 1
                self.adb_data_in[0:olen] = obuf[1:1 + olen]
                self.adb_data_in_size = olen
                self.b &= ~VIA1B_vADBInt
                self.adb_data_ready.raise_()
            else:
                self.sr = self.adb_autopoll_cmd
                self.adb_data_in[0] = 0xFF
                self.adb_data_in[1] = 0xFF
                self.adb_data_in_size = 2
                self.b &= ~VIA1B_vADBInt
                self.adb_data_ready.raise_()

    @staticmethod
    def _adb_send_len(data: int) -> int:
        cmd = data & 0xC
        reg = data & 0x3
        if cmd == 0x8:
            if reg in (2, 3):
                return 3
            return 1
        return 1

    def _adb_via_send(self, state: int, data: int) -> None:
        adb = self.adb
        if state == ADB_STATE_NEW:
            adb.autopoll_block()
            if adb.status & ADB_STATUS_POLLREPLY:
                self.b &= ~VIA1B_vADBInt
            else:
                self.b |= VIA1B_vADBInt
                self.adb_data_out_index = 0
                self.adb_data_out[self.adb_data_out_index] = data
                self.adb_data_out_index += 1
            self.adb_data_ready.raise_()
        elif state in (ADB_STATE_EVEN, ADB_STATE_ODD):
            self.b |= VIA1B_vADBInt
            self.adb_data_out[self.adb_data_out_index] = data
            self.adb_data_out_index += 1
            self.adb_data_ready.raise_()
        else:  # IDLE
            self.b |= VIA1B_vADBInt
            adb.autopoll_unblock()
            return
        if self.adb_data_out_index == self._adb_send_len(self.adb_data_out[0]):
            n = adb.request(self.adb_data_in, bytes(self.adb_data_out[:self.adb_data_out_index]),
                            self.adb_data_out_index)
            self.adb_data_in_size = n
            self.adb_data_in_index = 0
            if adb.status & ADB_STATUS_BUSTIMEOUT:
                self.adb_data_in[0] = 0xFF
                self.adb_data_in[1] = 0xFF
                self.adb_data_in_size = 2
            if (self.adb_data_out[0] & 0xC) == 0xC:
                self.adb_autopoll_cmd = self.adb_data_out[0]
                adb.set_autopoll_mask(1 << (self.adb_autopoll_cmd >> 4))

    def _adb_via_receive(self, state: int) -> None:
        adb = self.adb
        if state == ADB_STATE_NEW:
            self.b |= VIA1B_vADBInt
            return
        if state == ADB_STATE_IDLE:
            self.b |= VIA1B_vADBInt
            adb.autopoll_unblock()
            return  # QEMU: break (no data_ready raise)
        idx = self.adb_data_in_index
        if idx == 0:
            self.sr = self.adb_data_in[idx]
            if adb.status & ADB_STATUS_BUSTIMEOUT:
                self.b &= ~VIA1B_vADBInt
            else:
                self.b |= VIA1B_vADBInt
            self.adb_data_in_index += 1
        elif idx == 1:
            self.sr = self.adb_data_in[idx]
            pending = adb.pending & ~(1 << (self.adb_autopoll_cmd >> 4))
            if pending:
                self.b &= ~VIA1B_vADBInt
            else:
                self.b |= VIA1B_vADBInt
            self.adb_data_in_index += 1
        else:
            size = self.adb_data_in_size
            if idx < size:
                self.sr = self.adb_data_in[idx]
                self.b |= VIA1B_vADBInt
            elif idx == size:
                self.sr = 0xFF if (adb.status & ADB_STATUS_BUSTIMEOUT) else 0
                self.b &= ~VIA1B_vADBInt
            else:
                self.sr = 0xFF
                self.b &= ~VIA1B_vADBInt
                adb.status = 0
                adb.autopoll_unblock()
            if self.adb_data_in_index <= self.adb_data_in_size:
                self.adb_data_in_index += 1
        self.adb_data_ready.raise_()

    def _adb_update(self) -> None:
        oldstate = (self.last_b & VIA1B_vADB_StateMask) >> VIA1B_vADB_StateShift
        state = (self.b & VIA1B_vADB_StateMask) >> VIA1B_vADB_StateShift
        if state != oldstate:
            if self.acr & VIA1ACR_vShiftOut:
                self._adb_via_send(state, self.sr)
            else:
                self._adb_via_receive(state)

    def _auxmode_update(self) -> None:
        oldirq = 1 if (self.last_b & VIA1B_vMystery) else 0
        irq = 1 if (self.b & VIA1B_vMystery) else 0
        if irq != oldirq:
            self.auxmode_irq.set(irq)
            self.b |= VIA1B_vADBInt

    # -- timer calibration hack --
    def _toolbox_timer_calibrated(self) -> bool:
        r = self.ram
        return ((r[MACOS_TIMEDBRA] << 8 | r[MACOS_TIMEDBRA + 1]) == MACOS_TIMEDBRA_VALUE
                and (r[MACOS_TIMESCCB] << 8 | r[MACOS_TIMESCCB + 1]) == MACOS_TIMESCCB_VALUE)

    def _timer_calibration_hack(self, addr: int, val: int) -> None:
        st = self.timer_hack_state
        if st == 0:
            if addr == VIA_REG_PCR and val == 0x22:
                self.timer_hack_state = 1
        elif st == 1:
            if addr == VIA_REG_T2CL and val == 0xC:
                self.timer_hack_state = 0 if self._toolbox_timer_calibrated() else 2
        elif st == 2:
            if addr == VIA_REG_T2CH and val == 0x3:
                self.timer_hack_state = 0 if self._toolbox_timer_calibrated() else 3
        elif st == 3:
            if addr == VIA_REG_IER and val == 0x20:
                struct.pack_into(">H", self.ram, MACOS_TIMEDBRA, MACOS_TIMEDBRA_VALUE)
                struct.pack_into(">H", self.ram, MACOS_TIMESCCB, MACOS_TIMESCCB_VALUE)
                if self.code_invalidate is not None:
                    self.code_invalidate(MACOS_TIMEDBRA, 4)
                self.timer_hack_state = 4
        elif st == 4:
            if addr == VIA_REG_PCR and val == 0x22:
                self.timer_hack_state = 1
            if addr == VIA_REG_T2CL and val == 0xF0:
                self.timer_hack_state = 5
        elif st == 5:
            if addr == VIA_REG_T2CH and val == 0x3C:
                self.timer_hack_state = 6
            elif (addr == VIA_REG_IER and val == 0x20) or addr == VIA_REG_T2CH:
                self.timer_hack_state = 0
        elif st == 6:
            if (addr == VIA_REG_IER and val == 0x20) or addr == VIA_REG_T2CH:
                self.timer_hack_state = 7
            else:
                self.timer_hack_state = 0
        elif st == 7:
            if addr == VIA_REG_PCR and val == 0x22:
                self.timer_hack_state = 1

    # -- MemoryRegionOps --
    def read(self, offset: int, size: int) -> int:
        addr = (offset >> 9) & 0xF
        ret = self.via_read(addr)
        if addr in (VIA_REG_A, VIA_REG_ANH):
            ret = (ret & ~VIA1A_CPUID_MASK) | VIA1A_CPUID_Q800
        elif addr == VIA_REG_T2CH and self.timer_hack_state == 6:
            if self.clock.now_ns() & 1:
                ret += 0x5
        return ret

    def write(self, offset: int, val: int, size: int) -> None:
        addr = (offset >> 9) & 0xF
        oldsr = self.sr
        self._timer_calibration_hack(addr, val)
        self.via_write(addr, val)
        if addr == VIA_REG_B:
            self._rtc_update()
            self._adb_update()
            self._auxmode_update()
            self.last_b = self.b
        elif addr == VIA_REG_SR:
            oldstate = (self.last_b & VIA1B_vADB_StateMask) >> VIA1B_vADB_StateShift
            state = (self.b & VIA1B_vADB_StateMask) >> VIA1B_vADB_StateShift
            if (oldstate == ADB_STATE_NEW and state == ADB_STATE_NEW
                    and (self.acr & VIA1ACR_vShiftOut) and oldsr == 0):
                self._adb_via_send(state, self.sr)


# ---------------------------------------------------------------------------
# Q800 VIA2 (hw/misc/mac_via.c): NuBus slot IRQs, SCSI IRQ/DRQ, ASC IRQ, power
# ---------------------------------------------------------------------------

VIA2_IRQ_SCSI_DATA_BIT = CA2_INT_BIT
VIA2_IRQ_NUBUS_BIT = CA1_INT_BIT
VIA2_IRQ_SCSI_BIT = CB2_INT_BIT
VIA2_IRQ_ASC_BIT = CB1_INT_BIT
VIA2_IRQ_SCSI_DATA = 1 << VIA2_IRQ_SCSI_DATA_BIT
VIA2B_vPower = 0x04
VIA2_NUBUS_IRQ_NB = 7
VIA2_NUBUS_IRQ_9 = 0
VIA2_NUBUS_IRQ_INTVIDEO = 6


class Q800VIA2(MOS6522):
    def __init__(self, clock: Clock, irq: IRQ):
        super().__init__(clock, irq, "via2")
        self.nubus_irq = [IRQ(self._nubus_irq_request, n, f"via2.nubus{n}") for n in range(VIA2_NUBUS_IRQ_NB)]
        self.shutdown_requested = False

    def reset(self) -> None:
        self.reset_6522()
        self.timers[0].frequency = VIA_TIMER_FREQ
        self.timers[1].frequency = VIA_TIMER_FREQ
        self.dirb = 0
        self.b = 0
        self.dira = 0
        self.a = 0x7F

    def portB_write(self) -> None:
        if (self.dirb & VIA2B_vPower) and (self.b & VIA2B_vPower) == 0:
            self.shutdown_requested = True  # qemu_system_shutdown_request

    def _nubus_irq_request(self, n: int, level: int) -> None:
        if level:
            self.a &= ~(1 << n)  # Port A nubus IRQ inputs are active LOW
        else:
            self.a |= 1 << n
        self.gpio_in[VIA2_IRQ_NUBUS_BIT].set(0 if level else 1)  # negative edge

    def read(self, offset: int, size: int) -> int:
        addr = (offset >> 9) & 0xF
        val = self.via_read(addr)
        if addr == VIA_REG_IFR:
            # DRQ bit is live (negative edge triggered input)
            val &= ~VIA2_IRQ_SCSI_DATA
            val |= ~self.last_irq_levels & VIA2_IRQ_SCSI_DATA
        return val

    def write(self, offset: int, val: int, size: int) -> None:
        self.via_write((offset >> 9) & 0xF, val)


# ---------------------------------------------------------------------------
# GLUE interrupt controller (hw/m68k/q800-glue.c)
# ---------------------------------------------------------------------------

GLUE_IRQ_IN_VIA1, GLUE_IRQ_IN_VIA2, GLUE_IRQ_IN_SONIC, GLUE_IRQ_IN_ESCC, GLUE_IRQ_IN_NMI, GLUE_IRQ_IN_ASC = range(6)
GLUE_IRQ_NUBUS_9, GLUE_IRQ_ASC = 0, 1

# (input) -> CPU IPR bit index (level = bit + 1), or None if rerouted to VIA2
GLUE_CLASSIC_ROUTE = {GLUE_IRQ_IN_VIA1: 0, GLUE_IRQ_IN_VIA2: 1, GLUE_IRQ_IN_SONIC: None,
                      GLUE_IRQ_IN_ESCC: 3, GLUE_IRQ_IN_NMI: 6, GLUE_IRQ_IN_ASC: None}
GLUE_AUX_ROUTE = {GLUE_IRQ_IN_VIA1: 5, GLUE_IRQ_IN_VIA2: 1, GLUE_IRQ_IN_SONIC: 2,
                  GLUE_IRQ_IN_ESCC: 3, GLUE_IRQ_IN_NMI: 6, GLUE_IRQ_IN_ASC: 4}


class Glue:
    """GLUE: classic mode (auxmode=1, MacOS) vs A/UX mode (auxmode=0)."""

    def __init__(self):
        self.ipr = 0
        self.auxmode = 0
        self.pending_level = 0      # m68k_set_irq_level(cpu, level, vector)
        self.pending_vector = 0
        self.cpu = None             # State; gets .pending_ipl mirrored (QEMU "cpu" link)
        self.irqs = [None, None]    # outputs: [GLUE_IRQ_NUBUS_9, GLUE_IRQ_ASC]
        self.gpio_in = [IRQ(self.set_irq, n, f"glue.in{n}") for n in range(8)]
        self.auxmode_in = IRQ(self._auxmode_set, 0, "glue.auxmode")

    def reset(self) -> None:
        self.ipr = 0
        self.auxmode = 0

    def _auxmode_set(self, _n: int, level: int) -> None:
        self.auxmode = level

    def set_irq(self, irq: int, level: int) -> None:
        if self.auxmode:
            if irq == GLUE_IRQ_IN_SONIC:
                self.irqs[GLUE_IRQ_NUBUS_9].set(level)
                return
            if irq == GLUE_IRQ_IN_ASC:
                self.irqs[GLUE_IRQ_ASC].set(0 if level else 1)  # negative edge
                return
            bit = GLUE_CLASSIC_ROUTE[irq]
        else:
            bit = GLUE_AUX_ROUTE[irq]
        if level:
            self.ipr |= 1 << bit
        else:
            self.ipr &= ~(1 << bit)
        for i in range(7, -1, -1):
            if (self.ipr >> i) & 1:
                self._set_cpu_level(i + 1, i + 25)
                return
        self._set_cpu_level(0, 0)

    def _set_cpu_level(self, level: int, vector: int) -> None:
        self.pending_level = level
        self.pending_vector = vector
        if self.cpu is not None:
            self.cpu.pending_ipl = level


# ---------------------------------------------------------------------------
# NCR 53C96 ESP SCSI controller (hw/scsi/esp.c, sysbus variant, PDMA)
# ---------------------------------------------------------------------------

ESP_REGS = 16
ESP_FIFO_SZ = 16
ESP_CMDFIFO_SZ = 32
(ESP_TCLO, ESP_TCMID, ESP_FIFO, ESP_CMD, ESP_RSTAT, ESP_RINTR, ESP_RSEQ, ESP_RFLAGS, ESP_CFG1,
 ESP_RRES1, ESP_RRES2, ESP_CFG2, ESP_CFG3, ESP_RES3, ESP_TCHI, ESP_RES4) = range(16)
ESP_WBUSID, ESP_WSEL, ESP_WSYNTP, ESP_WSYNO, ESP_WCCF, ESP_WTEST = 4, 5, 6, 7, 9, 10
CMD_DMA = 0x80
CMD_CMD = 0x7F
CMD_GRP_MASK = 0x70
CMD_GRP_MISC, CMD_GRP_INIT, CMD_GRP_TRGT, CMD_GRP_DISC = 0x00, 0x01, 0x02, 0x04
CMD_NOP, CMD_FLUSH, CMD_RESET, CMD_BUSRESET = 0x00, 0x01, 0x02, 0x03
CMD_TI, CMD_ICCS, CMD_MSGACC, CMD_PAD, CMD_SATN, CMD_RSTATN = 0x10, 0x11, 0x12, 0x18, 0x1A, 0x1B
CMD_SEL, CMD_SELATN, CMD_SELATNS, CMD_ENSEL, CMD_DISSEL = 0x41, 0x42, 0x43, 0x44, 0x45
STAT_DO, STAT_DI, STAT_CD, STAT_ST, STAT_MO, STAT_MI = 0x00, 0x01, 0x02, 0x03, 0x06, 0x07
STAT_TC = 0x10
STAT_INT = 0x80
BUSID_DID = 0x07
INTR_FC, INTR_BS, INTR_DC, INTR_IL, INTR_RST = 0x08, 0x10, 0x20, 0x40, 0x80
SEQ_0, SEQ_MO, SEQ_CD = 0x0, 0x1, 0x4
CFG1_RESREPT = 0x40
TCHI_FAS100A = 0x4
ESP_ASC_MODE_DIS, ESP_ASC_MODE_INI = 0, 1


class ESP:
    """ESPState + esp.c logic.  q800: dma_memory_read/write = NULL (PDMA only),
    dma_enabled = 1, it_shift = 4, chip_id = TCHI_FAS100A."""

    def __init__(self, irq: IRQ, drq_irq: IRQ):
        from quadra_core import Fifo8
        self.irq = irq
        self.drq_irq = drq_irq
        self.rregs = bytearray(ESP_REGS)
        self.wregs = bytearray(ESP_REGS)
        self.fifo = Fifo8(ESP_FIFO_SZ)
        self.cmdfifo = Fifo8(ESP_CMDFIFO_SZ)
        self.chip_id = TCHI_FAS100A
        self.tchi_written = False
        self.ti_size = 0
        self.status = 0
        self.dma = 0
        self.dma_enabled = 1
        self.dma_cb = None
        self.async_len = 0
        self.async_buf = None
        self.async_off = 0
        self.data_ready = False
        self.cmdfifo_cdb_offset = 0
        self.lun = 0
        self.drq_state = False
        self.asc_mode = ESP_ASC_MODE_DIS
        self.current_req = None
        self.current_dev = None
        self.bus = None  # SCSIBus, attached by the machine
        self.stats = {"cmds": 0, "bytes_in": 0, "bytes_out": 0}

    # -- irq/drq --
    def raise_irq(self) -> None:
        if not (self.rregs[ESP_RSTAT] & STAT_INT):
            self.rregs[ESP_RSTAT] |= STAT_INT
            self.irq.raise_()

    def lower_irq(self) -> None:
        if self.rregs[ESP_RSTAT] & STAT_INT:
            self.rregs[ESP_RSTAT] &= ~STAT_INT & 0xFF
            self.irq.lower()

    def raise_drq(self) -> None:
        if not self.drq_state:
            self.drq_irq.raise_()
            self.drq_state = True

    def lower_drq(self) -> None:
        if self.drq_state:
            self.drq_irq.lower()
            self.drq_state = False

    def set_phase(self, phase: int) -> None:
        self.rregs[ESP_RSTAT] = (self.rregs[ESP_RSTAT] & ~7 & 0xFF) | phase

    def get_phase(self) -> int:
        return self.rregs[ESP_RSTAT] & 7

    def request_cancelled(self, req) -> None:
        if req is self.current_req:
            self.current_req = None
            self.current_dev = None
            self.async_len = 0

    def update_drq(self) -> None:
        phase = self.get_phase()
        if phase in (STAT_MO, STAT_CD, STAT_DO):
            to_device = True
        elif phase in (STAT_DI, STAT_ST, STAT_MI):
            to_device = False
        else:
            return
        if self.dma:
            if to_device:
                if self.fifo.num_free() < 2:
                    self.lower_drq()
                else:
                    self.raise_drq()
            else:
                if self.fifo.num_used() < 2:
                    self.lower_drq()
                else:
                    self.raise_drq()
        else:
            self.lower_drq()

    def fifo_push(self, val: int) -> None:
        if self.fifo.num_used() != self.fifo.capacity:
            self.fifo.push(val)
        self.update_drq()

    def fifo_push_buf(self, buf, n: int) -> None:
        self.fifo.push_all(buf, n)
        self.update_drq()

    def fifo_pop(self) -> int:
        val = 0 if self.fifo.is_empty() else self.fifo.pop()
        self.update_drq()
        return val

    def fifo_pop_buf(self, maxlen: int) -> bytes:
        out = self.fifo.pop_buf(maxlen)
        self.update_drq()
        return out

    def get_tc(self) -> int:
        r = self.rregs
        return r[ESP_TCLO] | (r[ESP_TCMID] << 8) | (r[ESP_TCHI] << 16)

    def set_tc(self, dmalen: int) -> None:
        old_tc = self.get_tc()
        self.rregs[ESP_TCLO] = dmalen & 0xFF
        self.rregs[ESP_TCMID] = (dmalen >> 8) & 0xFF
        self.rregs[ESP_TCHI] = (dmalen >> 16) & 0xFF
        if old_tc and dmalen == 0:
            self.rregs[ESP_RSTAT] |= STAT_TC

    def get_stc(self) -> int:
        w = self.wregs
        return w[ESP_TCLO] | (w[ESP_TCMID] << 8) | (w[ESP_TCHI] << 16)

    def pdma_read(self) -> int:
        return self.fifo_pop()

    def pdma_write(self, val: int) -> None:
        dmalen = self.get_tc()
        self.fifo_push(val & 0xFF)
        if dmalen and self.drq_state:
            dmalen -= 1
            self.set_tc(dmalen)

    # -- selection / command phases --
    def select(self) -> int:
        target = self.wregs[ESP_WBUSID] & BUSID_DID
        self.ti_size = 0
        self.rregs[ESP_RSEQ] = SEQ_0
        if self.current_req is not None:
            self.current_req.cancel()
        self.current_dev = self.bus.device_find(0, target, 0) if self.bus else None
        if self.current_dev is None:
            self.rregs[ESP_RSTAT] = 0
            self.asc_mode = ESP_ASC_MODE_DIS
            self.rregs[ESP_RINTR] = INTR_DC
            self.raise_irq()
            return -1
        self.asc_mode = ESP_ASC_MODE_INI
        return 0

    def do_command_phase(self) -> None:
        cmdlen = self.cmdfifo.num_used()
        if not cmdlen or self.current_dev is None:
            return
        buf = self.cmdfifo.pop_buf(cmdlen)
        current_lun = self.bus.device_find(0, self.current_dev.id, self.lun)
        if current_lun is None:
            self.rregs[ESP_RSTAT] = 0
            self.asc_mode = ESP_ASC_MODE_DIS
            self.rregs[ESP_RINTR] = INTR_DC
            self.rregs[ESP_RSEQ] = SEQ_0
            self.raise_irq()
            return
        self.stats["cmds"] += 1
        self.current_req = self.bus.req_new(current_lun, 0, self.lun, buf, self)
        datalen = self.current_req.enqueue()
        self.ti_size = datalen
        self.cmdfifo.reset()
        self.data_ready = False
        if datalen != 0:
            self.set_phase(STAT_DI if datalen > 0 else STAT_DO)
            self.current_req.continue_()
            return

    def do_message_phase(self) -> None:
        if self.cmdfifo_cdb_offset:
            message = 0 if self.cmdfifo.is_empty() else self.cmdfifo.pop()
            self.lun = message & 7
            self.cmdfifo_cdb_offset -= 1
        if self.cmdfifo_cdb_offset:
            n = min(self.cmdfifo_cdb_offset, self.cmdfifo.num_used())
            self.cmdfifo.drop(n)
            self.cmdfifo_cdb_offset = 0

    def do_cmd(self) -> None:
        self.do_message_phase()
        assert self.cmdfifo_cdb_offset == 0
        self.do_command_phase()

    def _run_xfer(self) -> None:
        if self.dma:
            self.do_dma()
        else:
            self.do_nodma()

    def handle_satn(self) -> None:
        if self.dma and not self.dma_enabled:
            self.dma_cb = self.handle_satn
            return
        if self.select() < 0:
            return
        self.set_phase(STAT_MO)
        self._run_xfer()

    def handle_s_without_atn(self) -> None:
        if self.dma and not self.dma_enabled:
            self.dma_cb = self.handle_s_without_atn
            return
        if self.select() < 0:
            return
        self.set_phase(STAT_CD)
        self.cmdfifo_cdb_offset = 0
        self._run_xfer()

    def handle_satn_stop(self) -> None:
        if self.dma and not self.dma_enabled:
            self.dma_cb = self.handle_satn_stop
            return
        if self.select() < 0:
            return
        self.set_phase(STAT_MO)
        self.cmdfifo_cdb_offset = 0
        self._run_xfer()

    def cdb_ready(self) -> bool:
        from quadra_scsi import scsi_cdb_length
        limit = self.cmdfifo_cdb_offset + 1
        n = self.cmdfifo.num_used()
        if n <= 0:
            return False
        pbuf = self.cmdfifo.peek_contiguous(n)
        if len(pbuf) < limit:
            return False
        cdblen = scsi_cdb_length(pbuf[self.cmdfifo_cdb_offset:])
        return False if cdblen < 0 else (n >= cdblen)

    def dma_ti_check(self) -> None:
        if self.get_tc() == 0 and self.fifo.num_used() < 2:
            self.rregs[ESP_RINTR] |= INTR_BS
            self.raise_irq()

    def do_dma(self) -> None:
        """esp_do_dma with dma_memory_read/write == NULL (q800 PDMA)."""
        length = self.get_tc()
        phase = self.get_phase()
        cmd = self.rregs[ESP_CMD]
        if phase == STAT_MO:
            buf = self.fifo_pop_buf(self.fifo.num_used())
            n = min(self.cmdfifo.num_free(), len(buf))
            self.cmdfifo.push_all(buf, n)
            self.cmdfifo_cdb_offset += n
            if cmd == (CMD_SELATN | CMD_DMA):
                if self.cmdfifo.num_used() >= 1:
                    self.set_phase(STAT_CD)
                    self.rregs[ESP_RSEQ] = SEQ_CD
                    self.cmdfifo_cdb_offset = 1
                    if self.cmdfifo.num_used() > 1:
                        self.do_dma()
            elif cmd == (CMD_SELATNS | CMD_DMA):
                if self.cmdfifo.num_used() == 1:
                    self.rregs[ESP_RSEQ] = SEQ_MO
                    self.cmdfifo_cdb_offset = 1
                    self.rregs[ESP_RINTR] |= INTR_BS | INTR_FC
                    self.raise_irq()
            elif cmd == (CMD_TI | CMD_DMA):
                if self.get_tc() == 0:
                    self.set_phase(STAT_CD)
                    self.rregs[ESP_CMD] = 0
                    self.rregs[ESP_RINTR] |= INTR_BS
                    self.raise_irq()
        elif phase == STAT_CD:
            buf = self.fifo_pop_buf(self.fifo.num_used())
            n = min(self.cmdfifo.num_free(), len(buf))
            self.cmdfifo.push_all(buf, n)
            self.ti_size = 0
            if self.get_tc() == 0:
                self.do_cmd()
        elif phase == STAT_DO:
            if self.current_req is None:
                return
            if self.async_len == 0 and self.get_tc():
                return
            if length > self.async_len:
                length = self.async_len
            if cmd == (CMD_TI | CMD_DMA):
                n = min(self.async_len, ESP_FIFO_SZ, self.fifo.num_used())
                data = self.fifo_pop_buf(n)
                n = len(data)
                self.async_buf[self.async_off:self.async_off + n] = data
                self.async_off += n
                self.async_len -= n
                self.ti_size += n
                self.stats["bytes_out"] += n
            elif cmd == (CMD_PAD | CMD_DMA):
                n = min(self.async_len, ESP_FIFO_SZ, self.fifo.num_free())
                self.async_buf[self.async_off:self.async_off + n] = bytes(n)
                self.async_off += n
                self.async_len -= n
                self.ti_size += n
            if self.async_len == 0 and self.fifo.num_used() < 2:
                self.current_req.continue_()
                return
            self.dma_ti_check()
        elif phase == STAT_DI:
            if self.current_req is None:
                return
            if self.async_len == 0 and self.get_tc():
                return
            if length > self.async_len:
                length = self.async_len
            if cmd == (CMD_TI | CMD_DMA):
                n = min(length, self.fifo.num_free())
                self.fifo_push_buf(self.async_buf[self.async_off:self.async_off + n], n)
                self.async_off += n
                self.async_len -= n
                self.ti_size -= n
                self.set_tc(self.get_tc() - n)
                self.stats["bytes_in"] += n
            elif cmd == (CMD_PAD | CMD_DMA):
                n = min(length, self.fifo.num_free())
                self.async_off += n
                self.async_len -= n
                self.ti_size -= n
                self.set_tc(self.get_tc() - n)
            if self.async_len == 0 and self.ti_size == 0 and self.get_tc():
                self.current_req.continue_()
                return
            if self.async_len == 0 and self.fifo.num_used() < 2:
                self.current_req.continue_()
                return
            self.dma_ti_check()
        elif phase == STAT_ST:
            if cmd == (CMD_ICCS | CMD_DMA):
                n = min(length, 1)
                if n:
                    self.fifo_push_buf(bytes([self.status & 0xFF]), n)
                    self.set_tc(self.get_tc() - n)
                    self.set_phase(STAT_MI)
                    if self.get_tc() > 0:
                        self.do_dma()
            else:
                if self.fifo.num_used() < 2:
                    self.rregs[ESP_RINTR] |= INTR_BS
                    self.raise_irq()
        elif phase == STAT_MI:
            if cmd == (CMD_ICCS | CMD_DMA):
                n = min(length, 1)
                if n:
                    self.fifo_push_buf(b"\x00", n)
                    self.set_tc(self.get_tc() - n)
                    self.rregs[ESP_RINTR] |= INTR_FC
                    self.raise_irq()

    def nodma_ti_dataout(self) -> None:
        if self.current_req is None:
            return
        if self.async_len == 0:
            return
        n = min(self.async_len, ESP_FIFO_SZ, self.fifo.num_used())
        data = self.fifo_pop_buf(n)
        n = len(data)
        self.async_buf[self.async_off:self.async_off + n] = data
        self.async_off += n
        self.async_len -= n
        self.ti_size += n
        self.stats["bytes_out"] += n
        if self.async_len == 0:
            self.current_req.continue_()
            return
        self.rregs[ESP_RINTR] |= INTR_BS
        self.raise_irq()

    def do_nodma(self) -> None:
        phase = self.get_phase()
        cmd = self.rregs[ESP_CMD]
        if phase == STAT_MO:
            if cmd == CMD_SELATN:
                buf = self.fifo_pop_buf(self.fifo.num_used())
                n = min(self.cmdfifo.num_free(), len(buf))
                self.cmdfifo.push_all(buf, n)
                if self.cmdfifo.num_used() >= 1:
                    self.set_phase(STAT_CD)
                    self.rregs[ESP_RSEQ] = SEQ_CD
                    self.cmdfifo_cdb_offset = 1
                    if self.cmdfifo.num_used() > 1:
                        self.do_nodma()
            elif cmd == CMD_SELATNS:
                buf = self.fifo_pop_buf(min(self.fifo.num_used(), 1))
                n = min(self.cmdfifo.num_free(), len(buf))
                self.cmdfifo.push_all(buf, n)
                if self.cmdfifo.num_used() >= 1:
                    self.rregs[ESP_RSEQ] = SEQ_MO
                    self.cmdfifo_cdb_offset = 1
                    self.rregs[ESP_RINTR] |= INTR_BS | INTR_FC
                    self.raise_irq()
            elif cmd == CMD_TI:
                buf = self.fifo_pop_buf(self.fifo.num_used())
                n = min(self.cmdfifo.num_free(), len(buf))
                self.cmdfifo.push_all(buf, n)
                self.cmdfifo_cdb_offset = self.cmdfifo.num_used()
                self.set_phase(STAT_CD)
                self.rregs[ESP_CMD] = 0
                self.rregs[ESP_RINTR] |= INTR_BS
                self.raise_irq()
        elif phase == STAT_CD:
            if cmd == CMD_TI:
                buf = self.fifo_pop_buf(self.fifo.num_used())
                n = min(self.cmdfifo.num_free(), len(buf))
                self.cmdfifo.push_all(buf, n)
                if self.cdb_ready():
                    self.do_cmd()
                elif n:
                    self.rregs[ESP_RINTR] |= INTR_BS
                    self.raise_irq()
            elif cmd in (CMD_SEL | CMD_DMA, CMD_SELATN | CMD_DMA):
                buf = self.fifo_pop_buf(self.fifo.num_used())
                n = min(self.cmdfifo.num_free(), len(buf))
                self.cmdfifo.push_all(buf, n)
                if self.cdb_ready():
                    self.do_cmd()
            elif cmd in (CMD_SEL, CMD_SELATN):
                buf = self.fifo_pop_buf(self.fifo.num_used())
                n = min(self.cmdfifo.num_free(), len(buf))
                self.cmdfifo.push_all(buf, n)
                self.do_cmd()
        elif phase == STAT_DO:
            pass
        elif phase == STAT_DI:
            if self.current_req is None:
                return
            if self.async_len == 0:
                return
            if self.fifo.is_empty():
                self.fifo_push(self.async_buf[self.async_off])
                self.async_off += 1
                self.async_len -= 1
                self.ti_size -= 1
                self.stats["bytes_in"] += 1
            if self.async_len == 0:
                self.current_req.continue_()
                return
            if self.rregs[ESP_CMD] != CMD_TI:
                return
            self.rregs[ESP_RINTR] |= INTR_BS
            self.raise_irq()
        elif phase == STAT_ST:
            if cmd == CMD_ICCS:
                self.fifo_push(self.status & 0xFF)
                self.set_phase(STAT_MI)
                self.do_nodma()
        elif phase == STAT_MI:
            if cmd == CMD_ICCS:
                self.fifo_push(0)
                self.rregs[ESP_RINTR] |= INTR_FC
                self.raise_irq()

    # -- SCSIBusInfo callbacks --
    def complete(self, req, resid: int) -> None:
        """esp_command_complete."""
        self.async_len = 0
        self.status = req.status
        self.ti_size = 0
        cmd = self.rregs[ESP_CMD]
        if cmd in (CMD_SEL | CMD_DMA, CMD_SEL, CMD_SELATN | CMD_DMA, CMD_SELATN):
            self.rregs[ESP_RINTR] |= INTR_BS | INTR_FC
            self.rregs[ESP_RSEQ] = SEQ_CD
        elif cmd in (CMD_TI | CMD_DMA, CMD_TI):
            self.rregs[ESP_CMD] = 0
        self.set_phase(STAT_ST)
        self.rregs[ESP_RINTR] |= INTR_BS
        self.raise_irq()
        if self.current_req is not None:
            self.current_req = None
            self.current_dev = None

    def transfer_data(self, req, length: int) -> None:
        """esp_transfer_data."""
        self.async_len = length
        self.async_buf = req.get_buf()
        self.async_off = 0
        if not self.data_ready:
            self.data_ready = True
            cmd = self.rregs[ESP_CMD]
            if cmd in (CMD_SEL | CMD_DMA, CMD_SEL, CMD_SELATN | CMD_DMA, CMD_SELATN):
                self.rregs[ESP_RINTR] |= INTR_BS | INTR_FC
                self.rregs[ESP_RSEQ] = SEQ_CD
                self.raise_irq()
            elif cmd in (CMD_SELATNS | CMD_DMA, CMD_SELATNS):
                self.rregs[ESP_RINTR] |= INTR_BS
                self.rregs[ESP_RSEQ] = SEQ_MO
                self.raise_irq()
            elif cmd in (CMD_TI | CMD_DMA, CMD_TI):
                self.rregs[ESP_CMD] = 0
                self.rregs[ESP_RINTR] |= INTR_BS
                self.raise_irq()
        if self.rregs[ESP_CMD] == (CMD_TI | CMD_DMA):
            self.dma_ti_check()
            self.do_dma()
        elif self.rregs[ESP_CMD] == CMD_TI:
            self.do_nodma()

    def handle_ti(self) -> None:
        if self.dma and not self.dma_enabled:
            self.dma_cb = self.handle_ti
            return
        if self.dma:
            self.do_dma()
        else:
            self.do_nodma()
            if self.get_phase() == STAT_DO:
                self.nodma_ti_dataout()

    def hard_reset(self) -> None:
        self.rregs[:] = bytes(ESP_REGS)
        self.wregs[:] = bytes(ESP_REGS)
        self.tchi_written = False
        self.ti_size = 0
        self.async_len = 0
        self.fifo.reset()
        self.cmdfifo.reset()
        self.dma = 0
        self.dma_cb = None
        self.asc_mode = ESP_ASC_MODE_DIS
        self.rregs[ESP_CFG1] = 7

    def soft_reset(self) -> None:
        self.irq.lower()
        self.drq_irq.lower()
        self.hard_reset()

    def cmd_is_valid(self, cmd: int) -> bool:
        grp = (cmd & CMD_GRP_MASK) >> 4
        if grp == CMD_GRP_MISC:
            return True
        if self.asc_mode == ESP_ASC_MODE_DIS:
            return grp == CMD_GRP_DISC
        if self.asc_mode == ESP_ASC_MODE_INI:
            return grp == CMD_GRP_INIT
        raise AssertionError("bad asc_mode")

    def run_cmd(self) -> None:
        cmd = self.rregs[ESP_CMD]
        if cmd & CMD_DMA:
            self.dma = 1
            stc = self.get_stc()
            self.set_tc(0x10000 if stc == 0 else stc)
        else:
            self.dma = 0
        c = cmd & CMD_CMD
        if c == CMD_NOP:
            pass
        elif c == CMD_FLUSH:
            self.fifo.reset()
        elif c == CMD_RESET:
            self.soft_reset()
        elif c == CMD_BUSRESET:
            if self.bus:
                self.bus.reset()
            if not (self.wregs[ESP_CFG1] & CFG1_RESREPT):
                self.rregs[ESP_RINTR] |= INTR_RST
                self.raise_irq()
        elif c == CMD_TI:
            self.handle_ti()
        elif c == CMD_ICCS:
            self._run_xfer()  # write_response
        elif c == CMD_MSGACC:
            self.asc_mode = ESP_ASC_MODE_DIS
            self.rregs[ESP_RINTR] |= INTR_DC
            self.rregs[ESP_RSEQ] = 0
            self.rregs[ESP_RFLAGS] = 0
            self.raise_irq()
        elif c == CMD_PAD:
            self._run_xfer()  # handle_pad
        elif c in (CMD_SATN, CMD_RSTATN):
            pass
        elif c == CMD_SEL:
            self.handle_s_without_atn()
        elif c == CMD_SELATN:
            self.handle_satn()
        elif c == CMD_SELATNS:
            self.handle_satn_stop()
        elif c == CMD_ENSEL:
            self.rregs[ESP_RINTR] = 0
        elif c == CMD_DISSEL:
            self.rregs[ESP_RINTR] = 0
            self.raise_irq()

    def reg_read(self, saddr: int) -> int:
        if saddr == ESP_FIFO:
            self.rregs[ESP_FIFO] = self.fifo_pop()
            return self.rregs[ESP_FIFO]
        if saddr == ESP_RINTR:
            val = self.rregs[ESP_RINTR]
            self.rregs[ESP_RINTR] = 0
            self.lower_irq()
            self.rregs[ESP_RSTAT] &= STAT_TC | 7
            return val
        if saddr == ESP_TCHI:
            return self.chip_id if not self.tchi_written else self.rregs[saddr]
        if saddr == ESP_RFLAGS:
            return self.fifo.num_used()
        return self.rregs[saddr]

    def reg_write(self, saddr: int, val: int) -> None:
        if saddr in (ESP_TCHI, ESP_TCLO, ESP_TCMID):
            if saddr == ESP_TCHI:
                self.tchi_written = True
            self.rregs[ESP_RSTAT] &= ~STAT_TC & 0xFF
        elif saddr == ESP_FIFO:
            if not self.fifo.is_full():
                self.fifo_push(val & 0xFF)
            self.do_nodma()
        elif saddr == ESP_CMD:
            self.rregs[saddr] = val & 0xFF
            if not self.cmd_is_valid(self.rregs[saddr]):
                self.rregs[ESP_RSTAT] |= INTR_IL
                self.raise_irq()
            else:
                self.run_cmd()
        elif ESP_WBUSID <= saddr <= ESP_WSYNO:
            pass
        elif saddr in (ESP_CFG1, ESP_CFG2, ESP_CFG3, ESP_RES3, ESP_RES4):
            self.rregs[saddr] = val & 0xFF
        elif ESP_WCCF <= saddr <= ESP_WTEST:
            pass
        else:
            return
        self.wregs[saddr] = val & 0xFF


class ESPRegs(MMIORegion):
    """sysbus_esp_mem_ops: it_shift=4, valid.accepts = size 1 or 4-byte write."""

    name = "esp-regs"
    size = ESP_REGS << 4
    valid_min = valid_max = 0  # QEMU: no size limits besides accepts()
    has_accepts = True

    def __init__(self, esp: ESP):
        self.esp = esp

    def accepts(self, offset: int, size: int, is_write: bool) -> bool:
        return size == 1 or (is_write and size == 4)

    def read(self, offset: int, size: int) -> int:
        return self.esp.reg_read(offset >> 4)

    def write(self, offset: int, value: int, size: int) -> None:
        self.esp.reg_write(offset >> 4, value)


class ESPPDMA(MMIORegion):
    """sysbus_esp_pdma_ops: valid 1..4, impl 1..2 (32-bit -> two 16-bit)."""

    name = "esp-pdma"
    size = 4
    valid_min, valid_max = 1, 4
    impl_min, impl_max = 1, 2

    def __init__(self, esp: ESP):
        self.esp = esp

    def read(self, offset: int, size: int) -> int:
        esp = self.esp
        if size == 1:
            val = esp.pdma_read()
        else:
            val = esp.pdma_read()
            val = (val << 8) | esp.pdma_read()
        esp.do_dma()
        return val

    def write(self, offset: int, value: int, size: int) -> None:
        esp = self.esp
        if size == 1:
            esp.pdma_write(value)
        else:
            esp.pdma_write(value >> 8)
            esp.pdma_write(value)
        esp.do_dma()


# ---------------------------------------------------------------------------
# DAFB framebuffer in NuBus slot 9 (hw/display/macfb.c)
# ---------------------------------------------------------------------------

MACFB_DISPLAY_APPLE_21_COLOR = 0
MACFB_DISPLAY_VGA = 13
MACFB_VRAM_SIZE = 4 << 20
DAFB_MODE_VADDR1, DAFB_MODE_VADDR2, DAFB_MODE_CTRL1, DAFB_MODE_CTRL2 = 0x0, 0x4, 0x8, 0xC
DAFB_MODE_SENSE = 0x1C
DAFB_INTR_MASK, DAFB_INTR_STAT, DAFB_INTR_CLEAR = 0x104, 0x108, 0x10C
DAFB_LUT_INDEX, DAFB_LUT = 0x200, 0x210
DAFB_INTR_VBL = 0x4
DAFB_INTR_VBL_PERIOD_NS = 16625800
MACFB_CTRL_TOPADDR = 0x200

# (type, sense, ext_sense) indexed by display type (macfb_sense_table)
MACFB_SENSE_TABLE = [
    (0, 0x0, 0), (1, 0x1, 0), (2, 0x2, 0), (3, 0x3, 0), (4, 0x4, 0), (5, 0x4, 0),
    (6, 0x6, 0), (7, 0x6, 0), (8, 0x7, 0x3), (9, 0x7, 0x0), (10, 0x7, 0x0),
    (11, 0x7, 0x6), (12, 0x7, 0x6), (13, 0x7, 0x5), (14, 0x7, 0x5),
    _panel.PANEL_SENSE,  # tm5: VGA sense + load-time ROM patch -> native panel size (quadra_panel.py)
]
MACFB_DISPLAY_PANEL = _panel.MACFB_DISPLAY_PANEL

# MacFbMode: (type, depth, mode_ctrl1, mode_ctrl2, width, height, stride, offset)
MACFB_MODE_TABLE = [
    (MACFB_DISPLAY_VGA, 1, 0x100, 0x71E, 640, 480, 0x400, 0x1000),
    (MACFB_DISPLAY_VGA, 2, 0x100, 0x70E, 640, 480, 0x400, 0x1000),
    (MACFB_DISPLAY_VGA, 4, 0x100, 0x706, 640, 480, 0x400, 0x1000),
    (MACFB_DISPLAY_VGA, 8, 0x100, 0x702, 640, 480, 0x400, 0x1000),
    (MACFB_DISPLAY_VGA, 24, 0x100, 0x7FF, 640, 480, 0x1000, 0x1000),
    (MACFB_DISPLAY_VGA, 1, 0xD0, 0x70E, 800, 600, 0x340, 0xE00),
    (MACFB_DISPLAY_VGA, 2, 0xD0, 0x706, 800, 600, 0x340, 0xE00),
    (MACFB_DISPLAY_VGA, 4, 0xD0, 0x702, 800, 600, 0x340, 0xE00),
    (MACFB_DISPLAY_VGA, 8, 0xD0, 0x700, 800, 600, 0x340, 0xE00),
    (MACFB_DISPLAY_VGA, 24, 0x340, 0x100, 800, 600, 0xD00, 0xE00),
    (MACFB_DISPLAY_APPLE_21_COLOR, 1, 0x90, 0x506, 1152, 870, 0x240, 0x80),
    (MACFB_DISPLAY_APPLE_21_COLOR, 2, 0x90, 0x502, 1152, 870, 0x240, 0x80),
    (MACFB_DISPLAY_APPLE_21_COLOR, 4, 0x90, 0x500, 1152, 870, 0x240, 0x80),
    (MACFB_DISPLAY_APPLE_21_COLOR, 8, 0x120, 0x5FF, 1152, 870, 0x480, 0x80),
]
# tm5 extension (appended so QEMU's entries keep their indices): native panel sizes
for _w, _h in _panel.PANEL_SIZES:
    MACFB_MODE_TABLE += _panel.panel_mode_table(_w, _h)


class MacFB(MMIORegion):
    """DAFB control registers (macfb-ctrl, 0x1000 bytes, impl 1..4) + VRAM + VBL."""

    name = "macfb-ctrl"
    size = 0x1000
    valid_min = valid_max = 0
    impl_min, impl_max = 1, 4

    def __init__(self, clock: Clock, irq: IRQ, width: int, height: int, depth: int):
        self.clock = clock
        self.irq = irq
        self.vram = bytearray(MACFB_VRAM_SIZE)
        self.color_palette = bytearray(256 * 3)
        self.palette_current = 0
        self.regs = [0] * (MACFB_CTRL_TOPADDR // 4)
        self.type = MACFB_DISPLAY_VGA
        if width == 1152 and height == 870:
            self.type = MACFB_DISPLAY_APPLE_21_COLOR
        elif _panel.is_panel_size(width, height):
            self.type = MACFB_DISPLAY_PANEL     # needs the ROM from patch_quadra_rom()
        mode = None
        for m in MACFB_MODE_TABLE:
            if m[0] == self.type and m[4] == width and m[5] == height and m[1] == depth:
                mode = m
                break
        if mode is None:
            modes = ", ".join(f"{m[4]}x{m[5]}x{m[1]}" for m in MACFB_MODE_TABLE)
            raise ValueError(f"unknown display mode {width}x{height}x{depth}; available: {modes}")
        self.mode = mode
        self.regs[DAFB_MODE_CTRL1 >> 2] = mode[2]
        self.regs[DAFB_MODE_CTRL2 >> 2] = mode[3]
        self.vbl_timer = clock.new_timer(self._vbl_timer, name="macfb.vbl")
        self.width = self.height = self.depth = 0
        self.mode_changes = 0
        self._update_mode()

    def reset(self) -> None:
        self.palette_current = 0
        for i in range(256):
            self.color_palette[i * 3:i * 3 + 3] = bytes((255 - i,) * 3)
        self.vram[:] = bytes(MACFB_VRAM_SIZE)

    def _update_mode(self) -> None:
        self.width, self.height, self.depth = self.mode[4], self.mode[5], self.mode[1]
        self.mode_changes += 1

    def _sense_read(self) -> int:
        _, sense_bits, ext = MACFB_SENSE_TABLE[self.type]
        reg = self.regs[DAFB_MODE_SENSE >> 2]
        if sense_bits == 0x7:
            sense = 0
            if not (ext & 1) and (~reg & 3):
                sense = (~reg & 7) | 3
            if not (ext & 2) and (~reg & 6):
                sense = (~reg & 7) | 6
            if not (ext & 4) and (~reg & 5):
                sense = (~reg & 7) | 5
        else:
            sense = (~sense_bits & 7) | (~reg & 7)
        return sense & 0xFF

    def _mode_write(self) -> None:
        c1 = self.regs[DAFB_MODE_CTRL1 >> 2] & 0xFF
        c2 = self.regs[DAFB_MODE_CTRL2 >> 2] & 0xFF
        for m in MACFB_MODE_TABLE:
            if self.type != m[0]:
                continue
            if c1 == (m[2] & 0xFF) and c2 == (m[3] & 0xFF):
                self.mode = m
                self._update_mode()
                break

    def _update_irq(self) -> None:
        self.irq.set(1 if (self.regs[DAFB_INTR_STAT >> 2] & self.regs[DAFB_INTR_MASK >> 2]) else 0)

    def _next_vbl(self) -> int:
        return (self.clock.now_ns() + DAFB_INTR_VBL_PERIOD_NS) // DAFB_INTR_VBL_PERIOD_NS * DAFB_INTR_VBL_PERIOD_NS

    def _vbl_timer(self, _opaque) -> None:
        self.regs[DAFB_INTR_STAT >> 2] |= DAFB_INTR_VBL
        self._update_irq()
        self.vbl_timer.mod_ns(self._next_vbl())

    def read(self, addr: int, size: int) -> int:
        if addr in (DAFB_MODE_VADDR1, DAFB_MODE_VADDR2, DAFB_MODE_CTRL1, DAFB_MODE_CTRL2, DAFB_INTR_STAT):
            return self.regs[addr >> 2]
        if addr == DAFB_MODE_SENSE:
            return self._sense_read()
        if DAFB_LUT <= addr <= DAFB_LUT + 3:
            val = self.color_palette[self.palette_current]
            self.palette_current = (self.palette_current + 1) % len(self.color_palette)
            return val
        if addr < MACFB_CTRL_TOPADDR:
            return self.regs[addr >> 2]
        return 0

    def write(self, addr: int, val: int, size: int) -> None:
        val &= 0xFFFFFFFF
        if addr in (DAFB_MODE_VADDR1, DAFB_MODE_VADDR2):
            self.regs[addr >> 2] = val
        elif DAFB_MODE_CTRL1 <= addr <= DAFB_MODE_CTRL1 + 3 or DAFB_MODE_CTRL2 <= addr <= DAFB_MODE_CTRL2 + 3:
            self.regs[addr >> 2] = val
            if val:
                self._mode_write()
        elif addr == DAFB_MODE_SENSE:
            self.regs[DAFB_MODE_SENSE >> 2] = val
        elif addr == DAFB_INTR_MASK:
            self.regs[addr >> 2] = val
            if val & DAFB_INTR_VBL:
                self.vbl_timer.mod_ns(self._next_vbl())
            else:
                self.vbl_timer.delete()
        elif addr == DAFB_INTR_CLEAR:
            self.regs[DAFB_INTR_STAT >> 2] &= ~DAFB_INTR_VBL
            self._update_irq()
        elif addr == DAFB_LUT_INDEX:
            self.palette_current = (val & 0xFF) * 3
        elif DAFB_LUT <= addr <= DAFB_LUT + 3:
            self.color_palette[self.palette_current] = val & 0xFF
            self.palette_current = (self.palette_current + 1) % len(self.color_palette)
        elif addr < MACFB_CTRL_TOPADDR:
            self.regs[addr >> 2] = val

    # -- display --
    def render_rgb(self) -> tuple[int, int, bytes]:
        """macfb_draw_graphic for the whole screen -> (w, h, RGB888 rows)."""
        w, h, depth = self.width, self.height, self.depth
        stride, offset = self.mode[6], self.mode[7]
        pal = self.color_palette
        vram = self.vram
        mask = MACFB_VRAM_SIZE - 1
        out = bytearray()
        if depth == 8:
            lut = [bytes(pal[i * 3:i * 3 + 3]) for i in range(256)]
            for y in range(h):
                base = (offset + y * stride) & mask
                row = vram[base:base + w]
                out += b"".join(lut[p] for p in row)
        elif depth in (1, 2, 4):
            ppb = 8 // depth
            pmask = (1 << depth) - 1
            for y in range(h):
                base = offset + y * stride
                for x in range(w):
                    byte = vram[(base + x // ppb) & mask]
                    idx = (byte >> ((ppb - 1 - (x % ppb)) * depth)) & pmask
                    out += pal[idx * 3:idx * 3 + 3]
        elif depth == 16:
            for y in range(h):
                a = offset + y * stride
                for x in range(w):
                    px = (vram[(a + 2 * x) & mask] << 8) | vram[(a + 2 * x + 1) & mask]
                    out += bytes((((px >> 10) & 0x1F) << 3, ((px >> 5) & 0x1F) << 3, (px & 0x1F) << 3))
        else:  # 24
            for y in range(h):
                a = offset + y * stride
                for x in range(w):
                    p = (a + 4 * x) & mask
                    out += vram[p + 1:p + 4]
        return w, h, bytes(out)


def write_png(path, width: int, height: int, rgb: bytes) -> None:
    """Minimal pure-Python PNG (8-bit RGB, no filtering)."""
    row = width * 3
    raw = b"".join(b"\x00" + rgb[y * row:(y + 1) * row] for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


# ---------------------------------------------------------------------------
# Small chips: djMEMC, IOSB, machine ID, SONIC PROM, NuBus empty slots
# ---------------------------------------------------------------------------

DJMEMC_VALID_REGS = set(range(0, 0x38, 4))


class DJMEMC(MMIORegion):
    """hw/misc/djmemc.c (impl 4..4: byte/word accesses read/write the whole reg)."""

    name = "djMEMC"
    size = 0x2000
    valid_min = valid_max = 0
    impl_min = impl_max = 4

    def __init__(self):
        self.regs = [0] * (0x38 // 4)

    def reset(self) -> None:
        self.regs = [0] * (0x38 // 4)

    def read(self, addr: int, size: int) -> int:
        return self.regs[addr >> 2] if addr in DJMEMC_VALID_REGS else 0

    def write(self, addr: int, val: int, size: int) -> None:
        if addr in DJMEMC_VALID_REGS:
            self.regs[addr >> 2] = val & 0xFFFFFFFF


IOSB_VALID_REGS = (0x0, 0x100, 0x200, 0x300, 0x400, 0x500, 0x600)


class IOSB(MMIORegion):
    """hw/misc/iosb.c."""

    name = "IOSB"
    size = 0x2000
    valid_min = valid_max = 0

    def __init__(self):
        self.regs = [0] * 7

    def reset(self) -> None:
        self.regs = [0] * 7
        self.regs[0] = 1  # BCLK 33 MHz

    def read(self, addr: int, size: int) -> int:
        return self.regs[addr >> 8] if addr in IOSB_VALID_REGS else 0

    def write(self, addr: int, val: int, size: int) -> None:
        if addr in IOSB_VALID_REGS:
            self.regs[addr >> 8] = val & 0xFFFFFFFF


class MachineID(MMIORegion):
    name = "Machine ID"
    size = 4
    valid_min = valid_max = 4

    def read(self, addr: int, size: int) -> int:
        return Q800_MACHINE_ID


class ROMRegion(MMIORegion):
    """memory_region_init_rom: readable bytes, CPU writes are discarded."""

    valid_min = valid_max = 0
    valid_unaligned = True
    impl_min, impl_max = 1, 4

    def __init__(self, name: str, data: bytearray):
        self.name = name
        self.data = data
        self.size = len(data)

    def read(self, addr: int, size: int) -> int:
        return int.from_bytes(self.data[addr:addr + size], "big")

    def write(self, addr: int, val: int, size: int) -> None:
        pass


class RAMRegion(ROMRegion):
    def write(self, addr: int, val: int, size: int) -> None:
        self.data[addr:addr + size] = (val & ((1 << (8 * size)) - 1)).to_bytes(size, "big")


def revbit8(x: int) -> int:
    return int(f"{x & 0xFF:08b}"[::-1], 2)


# ---------------------------------------------------------------------------
# ADB host-side keyboard map (ASCII / names -> ADB raw keycodes)
# ---------------------------------------------------------------------------

ADB_KEYCODES = {
    "a": 0x00, "s": 0x01, "d": 0x02, "f": 0x03, "h": 0x04, "g": 0x05, "z": 0x06, "x": 0x07,
    "c": 0x08, "v": 0x09, "b": 0x0B, "q": 0x0C, "w": 0x0D, "e": 0x0E, "r": 0x0F, "y": 0x10,
    "t": 0x11, "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15, "6": 0x16, "5": 0x17, "=": 0x18,
    "9": 0x19, "7": 0x1A, "-": 0x1B, "8": 0x1C, "0": 0x1D, "]": 0x1E, "o": 0x1F, "u": 0x20,
    "[": 0x21, "i": 0x22, "p": 0x23, "return": 0x24, "l": 0x25, "j": 0x26, "'": 0x27,
    "k": 0x28, ";": 0x29, "\\": 0x2A, ",": 0x2B, "/": 0x2C, "n": 0x2D, "m": 0x2E, ".": 0x2F,
    "tab": 0x30, "space": 0x31, "`": 0x32, "delete": 0x33, "escape": 0x35, "command": 0x37,
    "shift": 0x38, "capslock": 0x39, "option": 0x3A, "control": 0x36, "left": 0x3B,
    "right": 0x3C, "down": 0x3D, "up": 0x3E, "power": 0x7F,
}
_SHIFTED = {"!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8",
            "(": "9", ")": "0", "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\", ":": ";",
            '"': "'", "<": ",", ">": ".", "?": "/", "~": "`"}


# ---------------------------------------------------------------------------
# The machine bus
# ---------------------------------------------------------------------------

_U16 = struct.Struct(">H")
_U32 = struct.Struct(">I")


class QuadraBus:
    """Physical address bus of the Quadra 800 + all devices + virtual clock."""

    def __init__(self, rom: bytes, *, ram_mb: int = 32, disk: bytearray | None = None,
                 cdrom: bytes | None = None,
                 width: int = 640, height: int = 480, depth: int = 8,
                 ns_per_insn: int = DEFAULT_NS_PER_INSN, rtc_time: int | None = None,
                 pram: bytes | None = None, mac: bytes = b"\x08\x00\x07\x12\x34\x56",
                 easc: bool = True):
        if len(rom) > MACROM_SIZE or len(rom) == 0:
            raise ValueError(f"could not load MacROM: size {len(rom)}")
        if ram_mb * (1 << 20) > (1 << 30):
            raise ValueError("Too much memory for this machine (max 1024 MiB)")
        self.clock = Clock(ns_per_insn)
        self.ram_size = ram_mb << 20
        self.ram = bytearray(self.ram_size)
        self.rom = bytearray(MACROM_SIZE)
        self.rom[:len(rom)] = rom
        self.mmio_counts: dict[str, int] = {}

        # IRQ fabric ------------------------------------------------------
        self.glue = Glue()
        self.via1 = Q800VIA1(self.clock, self.glue.gpio_in[GLUE_IRQ_IN_VIA1], self.glue.auxmode_in,
                             self.ram, rtc_time=rtc_time, pram=pram)
        self.via2 = Q800VIA2(self.clock, self.glue.gpio_in[GLUE_IRQ_IN_VIA2])
        self.via1.code_invalidate = self.invalidate_code
        self.glue.irqs[GLUE_IRQ_NUBUS_9] = self.via2.nubus_irq[VIA2_NUBUS_IRQ_9]
        self.glue.irqs[GLUE_IRQ_ASC] = self.via2.gpio_in[VIA2_IRQ_ASC_BIT]

        # mac-io container ---------------------------------------------------
        self.macio = Container("mac-io", IO_SLICE)
        self.djmemc = DJMEMC()
        self.iosb = IOSB()
        self.macio.add(DJMEMC_BASE - IO_BASE, self.djmemc)
        self.macio.add(IOSB_BASE - IO_BASE, self.iosb)
        self.macio.add(VIA_BASE - IO_BASE, self.via1)
        self.macio.add(VIA_BASE - IO_BASE + VIA_SIZE, self.via2)

        import quadra_periph as periph
        self.sonic = periph.DP8393X(self.clock, self.glue.gpio_in[GLUE_IRQ_IN_SONIC], mac,
                                    self.dma_read, self.dma_write)
        self.macio.add(SONIC_BASE - IO_BASE, self.sonic.mmio)
        prom = bytearray(SONIC_PROM_SIZE)
        checksum = 0
        for i in range(6):
            prom[i] = revbit8(mac[i])
            checksum ^= prom[i]
        prom[7] = (0xFF - checksum) & 0xFF
        self.sonic_prom = ROMRegion("dp8393x-q800.prom", prom)

        escc_or = or_irq(self.glue.gpio_in[GLUE_IRQ_IN_ESCC], 2)
        self.escc = periph.ESCC(self.clock, escc_or[0], escc_or[1])
        self.macio.add(SCC_BASE - IO_BASE, self.escc.mmio)
        # "escc-alias" for NetBSD: first 8 bytes of the SCC region at SCC_BASE - 0x20
        self.macio.add(SCC_BASE - IO_BASE - 0x20, self.escc.alias, self.escc.alias_size)

        self.esp = ESP(irq_invert(self.via2.gpio_in[VIA2_IRQ_SCSI_BIT]),
                       irq_invert(self.via2.gpio_in[VIA2_IRQ_SCSI_DATA_BIT]))
        self.macio.add(ESP_BASE - IO_BASE, ESPRegs(self.esp))
        self.macio.add(ESP_PDMA - IO_BASE, ESPPDMA(self.esp))
        import quadra_scsi as scsi
        self.scsi_bus = scsi.SCSIBus(self.esp)
        self.esp.bus = self.scsi_bus
        self.disk = None
        if disk is not None:
            self.disk = scsi.SCSIHardDisk(disk)
            self.scsi_bus.attach(self.disk, 0)
        # vl.c default_cdrom: with no -device scsi-hd/scsi-cd, QEMU adds an empty
        # drive at index 2 (block_default_type IF_SCSI) -> "scsi0-cd2", an empty
        # scsi-cd at ID 2, which the ROM probes.  -cdrom FILE uses the same slot.
        self.cdrom = None
        if cdrom is not None or disk is None:
            self.cdrom = scsi.SCSICDROM(cdrom)
            self.scsi_bus.attach(self.cdrom, 2)

        self.asc = periph.ASC(self.clock, self.glue.gpio_in[GLUE_IRQ_IN_ASC], easc=easc)
        self.macio.add(ASC_BASE - IO_BASE, self.asc.mmio)
        self.swim = periph.SWIM(self.clock)
        self.macio.add(SWIM_BASE - IO_BASE, self.swim.mmio)

        # NuBus slot 9 framebuffer -> nubus-irq INTVIDEO
        self.macfb = MacFB(self.clock, self.via2.nubus_irq[VIA2_NUBUS_IRQ_INTVIDEO], width, height, depth)
        self.vram = self.macfb.vram
        self.machine_id = MachineID()

        self.reset()

    # -- reset (qemu_system_reset: devices, then main_cpu_reset) --
    def reset(self) -> None:
        self.glue.reset()
        self.djmemc.reset()
        self.iosb.reset()
        self.via1.reset()
        self.via2.reset()
        self.sonic.reset()
        self.escc.reset()
        self.esp.hard_reset()
        for dev in (self.disk, self.cdrom):
            if dev is not None:
                dev.reset()
        self.asc.reset()
        self.swim.reset()
        self.macfb.reset()
        # ROM reset-vector trick: stl_phys(0, SP); stl_phys(4, MACROM_ADDR + PC)
        _U32.pack_into(self.ram, 0, _U32.unpack_from(self.rom, 0)[0])
        _U32.pack_into(self.ram, 4, (MACROM_ADDR + _U32.unpack_from(self.rom, 4)[0]) & 0xFFFFFFFF)

    def pending_ipl(self) -> int:
        return self.glue.pending_level

    # -- DMA (SONIC) into the system address space --
    def dma_read(self, addr: int, n: int) -> bytes:
        return bytes(self.read_u8(addr + i, "dma") for i in range(n))

    def dma_write(self, addr: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self.write_u8(addr + i, b, "dma")
        self.invalidate_code(addr, len(data))

    def invalidate_code(self, paddr: int, length: int) -> None:
        """RAM written by a device (not the CPU): drop stale 68040 decodes."""
        cpu = getattr(self, "cpu", None)
        if cpu is not None and hasattr(cpu, "invalidate_code"):
            cpu.invalidate_code(paddr, length)

    # -- slow-path dispatch ------------------------------------------------
    def _region(self, a: int):
        """Resolve a non-RAM physical address to (region, offset) or (None, 0)."""
        if a < RAM_SIZE:
            return None, 0  # handled by callers (ramio)
        if 0x40000000 <= a < 0x40000000 + MACROM_SIZE:
            return "rom", a - 0x40000000
        if MACROM_ADDR <= a < MACROM_ADDR + MACROM_SIZE:
            return "rom", a - MACROM_ADDR
        if IO_BASE <= a < IO_BASE + IO_SIZE:
            off = a & IO_SLICE_MASK
            if SONIC_PROM_BASE - IO_BASE <= off < SONIC_PROM_BASE - IO_BASE + SONIC_PROM_SIZE:
                return self.sonic_prom, off - (SONIC_PROM_BASE - IO_BASE)
            r, roff = self.macio.lookup(off)
            return r, roff
        if MACHINE_ID_ADDR <= a < MACHINE_ID_ADDR + 4:
            return self.machine_id, a - MACHINE_ID_ADDR
        if VIDEO_BASE <= a < VIDEO_BASE + NUBUS_SLOT_SIZE:
            off = a - VIDEO_BASE
            if off < MACFB_VRAM_SIZE:
                return "vram", off
            if 0x800000 <= off < 0x801000:
                return self.macfb, off - 0x800000
        return None, 0

    def _slow_read(self, a: int, size: int) -> int:
        if a < RAM_SIZE:
            return 0  # ramio beyond installed RAM
        r, off = self._region(a)
        if r == "rom":
            return int.from_bytes(self.rom[off:off + size], "big")
        if r == "vram":
            return int.from_bytes(self.vram[off:off + size], "big")
        if r is None:
            raise BusError(a, False, size)
        if a & (size - 1):  # split misaligned device accesses into bytes
            v = 0
            for i in range(size):
                v = (v << 8) | self._slow_read(a + i, 1)
            return v
        self.mmio_counts[r.name] = self.mmio_counts.get(r.name, 0) + 1
        return mmio_read(r, off, size, a)

    def _slow_write(self, a: int, val: int, size: int) -> None:
        if a < RAM_SIZE:
            return
        r, off = self._region(a)
        if r == "rom":
            return
        if r == "vram":
            self.vram[off:off + size] = val.to_bytes(size, "big")
            return
        if r is None:
            raise BusError(a, True, size)
        if a & (size - 1):
            for i in range(size):
                self._slow_write(a + i, (val >> (8 * (size - 1 - i))) & 0xFF, 1)
            return
        self.mmio_counts[r.name] = self.mmio_counts.get(r.name, 0) + 1
        mmio_write(r, off, val, size, a)

    # -- CPU bus contract (fast paths for RAM, ROM, VRAM) -------------------
    def read_u8(self, a: int, kind: str = "load") -> int:
        if a < self.ram_size:
            return self.ram[a]
        if MACROM_ADDR <= a < MACROM_ADDR + MACROM_SIZE:
            return self.rom[a - MACROM_ADDR]
        return self._slow_read(a, 1)

    def read_u16(self, a: int, kind: str = "load") -> int:
        if a < self.ram_size - 1:
            r = self.ram
            return (r[a] << 8) | r[a + 1]
        if MACROM_ADDR <= a < MACROM_ADDR + MACROM_SIZE - 1:
            r = self.rom
            a -= MACROM_ADDR
            return (r[a] << 8) | r[a + 1]
        return self._slow_read(a, 2)

    def read_u32(self, a: int, kind: str = "load") -> int:
        if a < self.ram_size - 3:
            return _U32.unpack_from(self.ram, a)[0]
        if MACROM_ADDR <= a < MACROM_ADDR + MACROM_SIZE - 3:
            return _U32.unpack_from(self.rom, a - MACROM_ADDR)[0]
        return self._slow_read(a, 4)

    def write_u8(self, a: int, val: int, kind: str = "store") -> None:
        if a < self.ram_size:
            self.ram[a] = val & 0xFF
            return
        if VIDEO_BASE <= a < VIDEO_BASE + MACFB_VRAM_SIZE:
            self.vram[a - VIDEO_BASE] = val & 0xFF
            return
        self._slow_write(a, val & 0xFF, 1)

    def write_u16(self, a: int, val: int, kind: str = "store") -> None:
        if a < self.ram_size - 1:
            r = self.ram
            r[a] = (val >> 8) & 0xFF
            r[a + 1] = val & 0xFF
            return
        if VIDEO_BASE <= a < VIDEO_BASE + MACFB_VRAM_SIZE - 1:
            o = a - VIDEO_BASE
            self.vram[o] = (val >> 8) & 0xFF
            self.vram[o + 1] = val & 0xFF
            return
        self._slow_write(a, val & 0xFFFF, 2)

    def write_u32(self, a: int, val: int, kind: str = "store") -> None:
        if a < self.ram_size - 3:
            _U32.pack_into(self.ram, a, val & 0xFFFFFFFF)
            return
        if VIDEO_BASE <= a < VIDEO_BASE + MACFB_VRAM_SIZE - 3:
            _U32.pack_into(self.vram, a - VIDEO_BASE, val & 0xFFFFFFFF)
            return
        self._slow_write(a, val & 0xFFFFFFFF, 4)

    # -- host APIs ---------------------------------------------------------
    def screenshot(self, path) -> tuple[int, int]:
        w, h, rgb = self.macfb.render_rgb()
        write_png(path, w, h, rgb)
        return w, h

    def key(self, name: str, down: bool = True) -> None:
        """Queue one ADB key transition (name from ADB_KEYCODES or a raw int)."""
        code = name if isinstance(name, int) else ADB_KEYCODES[name.lower() if len(name) > 1 else name]
        self.via1.kbd.put_keycode(code | (0 if down else 0x80))

    def type_text(self, text: str) -> None:
        """Queue press/release pairs for printable ASCII text."""
        for ch in text:
            shift = ch.isupper() or ch in _SHIFTED
            base = _SHIFTED.get(ch, ch.lower())
            name = {" ": "space", "\n": "return", "\t": "tab"}.get(base, base)
            if shift:
                self.key("shift", True)
            self.key(name, True)
            self.key(name, False)
            if shift:
                self.key("shift", False)

    def mouse_move(self, dx: int, dy: int) -> None:
        self.via1.mouse.dx += dx
        self.via1.mouse.dy += dy

    def mouse_button(self, down: bool, button: int = ADB_MOUSE_BUTTON_LEFT) -> None:
        m = self.via1.mouse
        if down:
            m.buttons_state |= button
        else:
            m.buttons_state &= ~button

    def set_rtc(self, unix_time: int) -> None:
        """Set the RTC so it reads `unix_time` now."""
        self.via1.tick_offset = (int(unix_time) + RTC_OFFSET - self.clock.now_ns() // NANOSECONDS_PER_SECOND) & 0xFFFFFFFF

    @property
    def pram(self) -> bytearray:
        return self.via1.PRAM


# ---------------------------------------------------------------------------
# CPU creation + run loop
# ---------------------------------------------------------------------------


# Exceptions QEMU raises with cpu_restore_state()/cpu_loop_exit_restore(), which
# give back the faulting instruction's icount: access faults and bus errors
# (vector 2), DIVx by zero (5) and CHK/CHK2 (6).  The 040 core counts those
# instructions as retired; trace (9) is counted twice by the core (once for the
# instruction, once for the exception) but once by QEMU.  Uncount them so the
# virtual clock -- and therefore every timer and IRQ -- matches -icount.
_UNCOUNTED_VECTORS = frozenset((2, 5, 6, 9))


def _hook_uncounted_exceptions(engine, clock) -> None:
    if getattr(engine, "_quadra_hooked", False):
        return
    orig = engine.exception

    def exception(vec, fmt, spc, addr=0, *, ipl=None, **kw):
        ok = orig(vec, fmt, spc, addr, ipl=ipl, **kw)
        if ok and ipl is None and vec in _UNCOUNTED_VECTORS:
            clock.cpu_base += 1
        return ok

    engine.exception = exception
    engine._quadra_hooked = True


def _make_state(bus: QuadraBus):
    kwargs = dict(ram=bus.ram, addr_mask=0xFFFFFFFF, dispatch_exceptions=True, bus=bus)
    try:
        state = _cpu.State(cpu_model="68040", **kwargs)  # type: ignore[call-arg]
    except TypeError:  # pre-68040 frontend: 68000 core (bring-up fallback only)
        state = _cpu.State(**kwargs)
    # main_cpu_reset: cpu_reset, A7 = ldl_phys(0), PC = ldl_phys(4)
    if getattr(state, "cpu_model", "") == "68040":
        import m68k_040
        m68k_040.reset(state)
        _hook_uncounted_exceptions(m68k_040.engine(state), bus.clock)
    else:
        state.sr = 0x2700
        state.a[7] = bus.read_u32(0)
        state.pc = bus.read_u32(4)
    state.pending_ipl = bus.glue.pending_level
    bus.glue.cpu = state
    bus.cpu = state
    bus.clock.attach_cpu(state)
    return state


def patch_quadra_rom(rom: bytes, *, width: int, height: int) -> bytes:
    """Load-time ROM patches for the requested screen: a native panel size (e.g. 1280x600)
    rewrites the DAFB VGA video sResource (quadra_panel.patch_rom_dafb_panel); QEMU's own
    modes need none."""
    if _panel.is_panel_size(width, height):
        return _panel.patch_rom_dafb_panel(rom, width, height)
    return rom


def create_quadra(rom_path, *, disk_path=None, ram_mb: int = 32, width: int = 640, height: int = 480,
                  depth: int = 8, ns_per_insn: int = DEFAULT_NS_PER_INSN, rtc_time: int | None = None,
                  pram_path=None, cdrom_path=None):
    """Build a Quadra 800 at QEMU reset state -> (State, QuadraBus).

    Like `qemu-system-m68k -M q800 [-device scsi-hd,scsi-id=0 ...] [-cdrom ...]`:
    the disk is SCSI ID 0; ID 2 holds a CD-ROM (empty unless `cdrom_path`) when
    no disk is given -- QEMU's default drive -- or when `cdrom_path` is given.
    Images are copied into memory (never written back)."""
    rom = patch_quadra_rom(Path(rom_path).expanduser().read_bytes(), width=width, height=height)
    disk = bytearray(Path(disk_path).expanduser().read_bytes()) if disk_path else None
    pram = Path(pram_path).expanduser().read_bytes() if pram_path else None
    cdrom = Path(cdrom_path).expanduser().read_bytes() if cdrom_path else None
    bus = QuadraBus(rom, ram_mb=ram_mb, disk=disk, cdrom=cdrom, width=width, height=height, depth=depth,
                    ns_per_insn=ns_per_insn, rtc_time=rtc_time, pram=pram)
    state = _make_state(bus)
    return state, bus


class RunResult:
    __slots__ = ("insns", "reason", "seconds")

    def __init__(self, insns: int, reason: str, seconds: float):
        self.insns = insns
        self.reason = reason
        self.seconds = seconds

    def __repr__(self) -> str:
        ips = self.insns / self.seconds if self.seconds else 0
        return f"RunResult(insns={self.insns}, reason={self.reason!r}, {ips:,.0f} insn/s)"


def run(state, bus: QuadraBus, max_insns: int, *, trace=None, batch: int = 256,
        stop_at_pc: int | None = None, on_trap=None) -> RunResult:
    """Drive the CPU for up to `max_insns` instructions with QEMU icount timing.

    Semantics per QEMU TB boundary (one-insn-per-tb):
      1. a pending GLUE level > SR.IPL is taken (m68k_cpu_exec_interrupt);
      2. a STOPped CPU wakes on *any* pending level (m68k_cpu_has_work), else the
         virtual clock warps to the next timer deadline (icount sleep=off);
      3. the instruction is charged to the clock *before* it executes, so device
         accesses see now = (retired + 1) * ns_per_insn;
      4. expired timers run after the instruction.
    With the 68040 engine, instructions run in batches that never cross the next
    timer deadline (`batch` caps a batch; a timer armed mid-batch with an earlier
    deadline is noticed at the batch end -- use batch=1 for exact QEMU lockstep).
    `trace(state)` (forces batch=1) is called before each instruction.
    """
    clock = bus.clock
    glue = bus.glue
    ns = clock.ns_per_insn
    t0 = _time.perf_counter()
    start = state.retired
    reason = "max_insns"
    use040 = getattr(state, "cpu_model", "") == "68040"
    if use040:
        import m68k_040
        run_for = m68k_040.run_for
    else:
        backend = _cpu.Reference()
        step = _cpu.step
    if trace is not None:
        batch = 1
    while True:
        done = state.retired - start
        if done >= max_insns:
            break
        if bus.via2.shutdown_requested:
            reason = "shutdown"
            break
        lvl = glue.pending_level
        if state.halted:
            if lvl:  # m68k_cpu_has_work: any pending hard IRQ wakes a STOPped CPU
                state.halted = False
            elif not clock.warp_to_next_deadline():
                reason = "halted-forever"
                break
            else:
                clock.run_timers()
                continue
        if stop_at_pc is not None and state.pc == stop_at_pc:
            reason = "stop_at_pc"
            break
        now = clock.now_ns()
        deadline = clock.next_deadline
        if deadline <= now:
            clock.run_timers()
            continue
        budget = min(max_insns - done, batch, (deadline - now + ns - 1) // ns)
        if use040:
            if trace is not None:
                if lvl and lvl > ((state.sr >> 8) & 7):
                    # deliver first so the trace shows the handler PC, like QEMU's exec log
                    m68k_040.engine(state).check_irq()
                trace(state)
            r_before = state.retired
            clock.inflight = 1
            try:
                run_for(state, budget)
            finally:
                clock.inflight = 0
            if state.retired == r_before and not state.halted:
                reason = f"cpu-stuck@{state.pc:08x}"  # undispatched exception
                break
        else:
            if lvl and lvl > ((state.sr >> 8) & 7):
                state.halted = False
                state.deliver_irq(lvl)
            if trace is not None:
                trace(state)
            clock.inflight = 1
            try:
                ex = step(state, backend)
            finally:
                clock.inflight = 0
            if ex.trap is not None and ex.trap[0] != "stop":
                if on_trap is None or not on_trap(state, ex):
                    reason = f"trap:{ex.trap[0]}@{ex.pc:08x}"
                    break
        if clock.next_deadline <= clock.now_ns():
            clock.run_timers()
    return RunResult(state.retired - start, reason, _time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Macintosh Quadra 800 (QEMU q800 port) on the Python 68040 model")
    ap.add_argument("--rom", default="~/.local/state/crusoe-tm5/roms/Quadra800-F1ACAD13.ROM")
    ap.add_argument("--disk", default=None)
    ap.add_argument("--cdrom", default=None, help="ISO image for the SCSI ID 2 CD-ROM (like -cdrom)")
    ap.add_argument("--ram-mb", type=int, default=32)
    ap.add_argument("--mode", default="640x480x8", help="WxHxD (640x480x8, 800x600x8, ...)")
    ap.add_argument("--screen", default=None,
                    help="WxH native panel size, e.g. 1280x600 (patches the ROM's DAFB VGA modes; "
                         "overrides --mode)")
    ap.add_argument("--insns", type=int, default=1_000_000)
    ap.add_argument("--ns-per-insn", type=int, default=DEFAULT_NS_PER_INSN)
    ap.add_argument("--rtc", type=int, default=None, help="RTC base as unix time (default: host now)")
    ap.add_argument("--shot", default=None, help="write a PNG screenshot at the end")
    ap.add_argument("--shot-every", type=int, default=0, help="also write <shot>.<n>.png every N insns")
    ap.add_argument("--trace", action="store_true", help="print PC of every instruction")
    args = ap.parse_args(argv)
    w, h, d = (int(x) for x in args.mode.lower().split("x"))
    if args.screen:
        w, h = (int(x) for x in args.screen.lower().split("x"))
        _panel.check_panel_size(w, h)
        d = 8
    state, bus = create_quadra(args.rom, disk_path=args.disk, cdrom_path=args.cdrom, ram_mb=args.ram_mb, width=w, height=h,
                               depth=d, ns_per_insn=args.ns_per_insn, rtc_time=args.rtc)
    trace = (lambda s: print(f"{s.pc:08x}")) if args.trace else None
    total = 0
    chunk = args.shot_every or args.insns
    res = None
    while total < args.insns:
        res = run(state, bus, min(chunk, args.insns - total), trace=trace)
        total += res.insns
        print(f"[{total:>12,} insns  t={bus.clock.now_ns() / 1e9:8.3f}s  pc={state.pc:08x}] {res}",
              file=sys.stderr)
        if args.shot and args.shot_every:
            bus.screenshot(f"{args.shot}.{total // args.shot_every:04d}.png")
        if res.reason != "max_insns":
            break
    if args.shot:
        bus.screenshot(args.shot)
        print(f"screenshot -> {args.shot} ({bus.macfb.width}x{bus.macfb.height}x{bus.macfb.depth})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
