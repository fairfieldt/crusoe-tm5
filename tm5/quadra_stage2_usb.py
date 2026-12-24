"""USB keyboard and mouse, and the VAIO's camera capture button, for the native 68040 Quadra.

The x86 loader (vaio_usb_hid.h) finds the devices and starts their transfers; the OHCI controllers then write reports
into DRAM on their own (the processor's caches follow PCI writes, as RV32 Linux's USB driver relies on).  `usb_poll`, called when the i8042
has nothing, compares each endpoint's queue head with the transfer it waits for, turns one finished report into the
bytes a PS/2 keyboard or mouse would send (`USB_Q`), and queues the transfer again.  The PS/2 decoder of quadra_stage2_sys.py does the rest, programmer's switch included.

The capture button is on Sony's programmable I/O controller (SPIC, `sonypi` type 2), which the loader switches on.  Its
event registers keep the last event, so polling loses nothing (measured on the PCG-C1MSX, 2026-12-24): type 6x is the
button, with data 05 half pressed, 07 pressed, 01 half released, 00 released; type 1x the jog dial.  Pressed and
released: the interrupt switch (as Ctrl+Alt+F11).  Held for 3 seconds: report and power cycle (as Ctrl+Alt+F12).
"""

from __future__ import annotations

from cms_mod_loader import CC_AE, CC_B, CC_E, CC_NE
from m68k_stage2_bus import (
    R_A0,
    R_A1,
    R_A2,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_LR,
    R_M0,
    R_M1,
    R_M3,
    R_M4,
    R_M5,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TMP,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
)

USB_HID_PA = 0x03900000          # 0x2000 bytes, layout in vaio_usb_hid.h; free in quadra_stage2_common's memory map
USB_HID_SIZE = 0x2000
USB_HID_HEADER = 0x200
USB_HID_MAGIC = 0x44494855       # "UHID"
USB_HID_EPS, USB_HID_TDS, USB_HID_BUF = 4, 8, 64
USB_HID_KBD, USB_HID_MOUSE = 1, 2
TD_IN = 0xF0F40000
HOLD_TICKS = 3 * 13_438_281      # emit_rd_hw_time units (TSC / 64)

# SYS state (quadra_stage2_sys._build_layout)
USB_FIELDS = [("USB_N", 1), ("USB_SPIC", 1), ("USB_EP", 4 * USB_HID_EPS), ("USB_I", USB_HID_EPS),
              ("USB_LAST", 2 * USB_HID_EPS), ("USB_QR", 1), ("USB_QW", 1), ("USB_Q", 48), ("USB_KMAP", 32),
              ("CAP_DOWN", 1), ("CAP_T", 1)]

E0 = 0x80                        # in the table: an E0 prefix goes first
_LETTERS = (0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32,
            0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C)
HID_TO_SET1: dict[int, int] = {
    **{0x04 + i: sc for i, sc in enumerate(_LETTERS)},
    **{0x1E + i: 0x02 + i for i in range(10)},                                    # 1..9, 0
    0x28: 0x1C, 0x29: 0x01, 0x2A: 0x0E, 0x2B: 0x0F, 0x2C: 0x39,                   # Enter Esc Backspace Tab Space
    0x2D: 0x0C, 0x2E: 0x0D, 0x2F: 0x1A, 0x30: 0x1B, 0x31: 0x2B, 0x32: 0x2B,       # - = [ ] \\ (ISO #)
    0x33: 0x27, 0x34: 0x28, 0x35: 0x29, 0x36: 0x33, 0x37: 0x34, 0x38: 0x35,       # ; ' ` , . /
    0x39: 0x3A, **{0x3A + i: 0x3B + i for i in range(10)}, 0x44: 0x57, 0x45: 0x58,  # CapsLock, F1..F12
    0x47: 0x46, 0x49: E0 | 0x52, 0x4A: E0 | 0x47, 0x4B: E0 | 0x49, 0x4C: E0 | 0x53, 0x4D: E0 | 0x4F,
    0x4E: E0 | 0x51, 0x4F: E0 | 0x4D, 0x50: E0 | 0x4B, 0x51: E0 | 0x50, 0x52: E0 | 0x48,
    0x53: 0x45, 0x54: E0 | 0x35, 0x55: 0x37, 0x56: 0x4A, 0x57: 0x4E, 0x58: E0 | 0x1C,             # keypad
    0x59: 0x4F, 0x5A: 0x50, 0x5B: 0x51, 0x5C: 0x4B, 0x5D: 0x4C, 0x5E: 0x4D, 0x5F: 0x47, 0x60: 0x48, 0x61: 0x49,
    0x62: 0x52, 0x63: 0x53, 0x64: 0x56, 0x65: E0 | 0x5D,
}
HID_MODIFIERS = (0x1D, 0x2A, 0x38, E0 | 0x5B, E0 | 0x1D, 0x36, E0 | 0x38, E0 | 0x5C)  # Ctrl Shift Alt GUI, left then right


def kmap_words() -> list[int]:
    tbl = bytearray(128)
    for usage, sc in HID_TO_SET1.items():
        tbl[usage] = sc
    return [int.from_bytes(tbl[i:i + 4], "little") for i in range(0, 128, 4)]


def emit_usb_init(a, S) -> None:
    """In platform_init, after the SYS state was zeroed.  `S`: quadra_stage2_sys (its state helpers)."""
    done = a.uid("ui_done")
    a.movl(R_M0, USB_HID_PA + USB_HID_HEADER)
    a.ld32_phys(R_V0, R_M0)
    a.cmpl(R_V0, USB_HID_MAGIC)
    a.br_cc(CC_NE, done)
    a.addi(R_M1, R_M0, 8)
    a.ld32_phys(R_V0, R_M1)
    S.stv(a, "USB_SPIC", R_V0)
    a.addi(R_M1, R_M0, 4)
    a.ld32_phys(R_V0, R_M1)
    a.cmpi(R_V0, USB_HID_EPS + 1)
    a.br_cc(CC_AE, done)
    S.stv(a, "USB_N", R_V0)
    for i in range(4 * USB_HID_EPS):
        a.addi(R_M1, R_M0, 0x10 + 4 * i)
        a.ld32_phys(R_V0, R_M1)
        S.stv(a, "USB_EP", R_V0, i)
    for i, w in enumerate(kmap_words()):
        if w:
            a.movl(R_V0, w)
            S.stv(a, "USB_KMAP", R_V0, i)
    a.label(done)


def _emit_capture_button(a, S) -> None:
    done, up, off = a.uid("cb_done"), a.uid("cb_up"), a.uid("cb_off")
    S.ldv(a, R_A2, "USB_SPIC")
    a.cmpi(R_A2, 0)
    a.br_cc(CC_E, done)
    a.addi(R_A2, R_A2, 0x12)
    a.mov(0, 63)
    a.in8_r0_r40()                 # event type (bit 0: not read yet)
    a.nop()
    a.nop()
    a.andl(R_V3, 0, 0xF0)
    a.addi(R_A2, R_A2, -0x12)
    a.mov(0, 63)
    a.in8_r0_r40()                 # event data
    a.nop()
    a.nop()
    a.andl(R_V4, 0, 0xFF)
    a.cmpi(R_V3, 0x60)
    a.br_cc(CC_NE, off)
    a.cmpi(R_V4, 7)
    a.br_cc(CC_NE, up)
    a.emit_rd_hw_time(R_V0, R_V1, R_V2)
    S.ldv(a, R_V3, "CAP_DOWN")
    a.cmpi(R_V3, 0)
    held = a.uid("cb_held")
    a.br_cc(CC_NE, held)
    S.stv(a, "CAP_T", R_V0)
    S.stvi(a, "CAP_DOWN", 1)
    a.br(done)
    a.label(held)
    S.ldv(a, R_V1, "CAP_T")
    a.sub(R_V2, R_V0, R_V1)
    a.cmpl(R_V2, HOLD_TICKS)
    a.br_cc(CC_B, done)
    S.stvi(a, "CAP_DOWN", 0)
    S.emit_switch_reset(a)         # does not return on the VAIO
    a.br(done)
    a.label(up)
    S.ldv(a, R_V3, "CAP_DOWN")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, done)
    S.stvi(a, "NMI_REQ", 1)
    a.label(off)                   # another event took the register's place: whether it is still held is unknown
    S.stvi(a, "CAP_DOWN", 0)
    a.label(done)


def emit_usb(a, S) -> None:
    """`usb_poll`: may fill USB_Q (only called when it is empty).  Clobbers everything but R_M2."""
    put = "usb_put"

    # usb_put(R_A0 = byte, bit 8: from the mouse); clobbers V0
    a.label(put)
    S.ldv(a, R_V0, "USB_QW")
    S.stx(a, "USB_Q", R_V0, R_A0)
    a.addi(R_V0, R_V0, 1)
    S.stv(a, "USB_QW", R_V0)
    a.ret()

    # usb_key(R_M5 = set-1 code | E0, R_A1 = 0x80 for a release)
    a.label("usb_key")
    a.push_lr(R_LR)
    nx = a.uid("uk")
    a.testl(R_M5, E0)
    a.br_cc(CC_E, nx)
    a.movl(R_A0, 0xE0)
    a.call(put)
    a.label(nx)
    a.andi(R_A0, R_M5, 0x7F)
    a.or_(R_A0, R_A0, R_A1)
    a.call(put)
    a.pop_lr_ret()

    # usb_diff: a key event (R_A1) for each of the 6 keys F0/F1 that is not among the 6 keys F2/F3
    a.label("usb_diff")
    a.push_lr(R_LR)
    a.addi(R_T5, 63, 6)
    lp, inner, next_key, new = (a.uid(x) for x in ("ud_lp", "ud_in", "ud_nx", "ud_new"))
    a.label(lp)
    a.andl(R_V1, R_F0, 0xFF)
    a.cmpi(R_V1, 4)                # 0 none, 1..3 errors
    a.br_cc(CC_B, next_key)
    a.testl(R_V1, 0x80)
    a.br_cc(CC_NE, next_key)
    a.mov(R_V2, R_F2)
    a.mov(R_V3, R_F3)
    a.addi(R_V4, 63, 6)
    a.label(inner)
    a.andl(R_V5, R_V2, 0xFF)
    a.cmp(R_V5, R_V1)
    a.br_cc(CC_E, next_key)
    a.shri(R_V2, R_V2, 8)
    a.shli(R_V5, R_V3, 24)
    a.or_(R_V2, R_V2, R_V5)
    a.shri(R_V3, R_V3, 8)
    a.addi(R_V4, R_V4, -1)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, inner)
    a.label(new)
    a.shri(R_V0, R_V1, 2)
    S.ldx(a, R_V2, "USB_KMAP", R_V0)
    a.andi(R_V3, R_V1, 3)
    a.shli(R_V3, R_V3, 3)
    a.srl(R_V2, R_V2, R_V3)
    a.andl(R_M5, R_V2, 0xFF)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, next_key)
    a.call("usb_key")
    a.label(next_key)
    a.shri(R_F0, R_F0, 8)
    a.shli(R_V5, R_F1, 24)
    a.or_(R_F0, R_F0, R_V5)
    a.shri(R_F1, R_F1, 8)
    a.addi(R_T5, R_T5, -1)
    a.cmpi(R_T5, 0)
    a.br_cc(CC_NE, lp)
    a.pop_lr_ret()

    a.label("usb_poll")
    a.push_lr(R_LR)
    a.addi(R_V0, 63, 0)
    S.stv(a, "USB_QR", R_V0)
    S.stv(a, "USB_QW", R_V0)
    _emit_capture_button(a, S)
    a.addi(R_T0, 63, 0)
    a.label("up_lp")
    S.ldv(a, R_V0, "USB_N")
    a.cmp(R_T0, R_V0)
    a.br_cc(CC_AE, "up_done")
    # T1 type, T2 ED, T3 first TD, M3 first buffer, T4 the TD waited for
    a.shli(R_V1, R_T0, 2)
    for i, r in enumerate((R_T1, R_T2, R_T3, R_M3)):
        S.ldx(a, r, "USB_EP", R_V1)
        a.addi(R_V1, R_V1, 1)
    S.ldx(a, R_T4, "USB_I", R_T0)
    a.addi(R_V1, R_T2, 8)
    a.ld32_phys(R_V0, R_V1)        # HeadP moves on after report and TD are written
    a.testi(R_V0, 1)
    a.br_cc(CC_NE, "up_next")      # halted: the device is gone
    a.andl(R_V0, R_V0, 0xFFFFFFF0)
    a.shli(R_V1, R_T4, 4)
    a.add(R_V1, R_V1, R_T3)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "up_next")
    a.mov(R_M4, R_V1)              # this TD: the new tail
    a.shli(R_V1, R_T4, 6)
    a.add(R_V1, R_V1, R_M3)
    a.ld32_phys(R_M0, R_V1)
    a.addi(R_V1, R_V1, 4)
    a.ld32_phys(R_M1, R_V1)
    a.addi(R_V1, R_V1, -4)
    a.addi(R_V2, R_M4, 4)
    a.ld32_phys(R_M5, R_V2)
    a.sub(R_M5, R_M5, R_V1)        # 0: still at its start, an empty packet (Linux gadgets end full-size reports so)
    # the old tail becomes a transfer
    a.ld32_phys(R_V5, R_T2)
    a.shri(R_V5, R_V5, 16)         # packet size
    a.addi(R_V2, R_T4, USB_HID_TDS - 1)
    a.andi(R_V2, R_V2, USB_HID_TDS - 1)
    a.shli(R_V3, R_V2, 6)
    a.add(R_V3, R_V3, R_M3)        # its buffer
    a.shli(R_V4, R_V2, 4)
    a.add(R_V4, R_V4, R_T3)        # the TD
    a.addi(R_V1, 63, 0)
    a.mov(R_TMP, R_V3)
    a.st32_guest(R_TMP, R_V1)                   # a short report must not leave old bytes behind
    a.addi(R_TMP, R_V3, 4)
    a.st32_guest(R_TMP, R_V1)
    a.movl(R_V1, TD_IN)
    a.mov(R_TMP, R_V4)
    a.st32_guest(R_TMP, R_V1)
    a.addi(R_TMP, R_V4, 4)
    a.st32_guest(R_TMP, R_V3)
    a.addi(R_TMP, R_V4, 8)
    a.st32_guest(R_TMP, R_M4)
    a.add(R_V3, R_V3, R_V5)
    a.addi(R_V3, R_V3, -1)
    a.addi(R_TMP, R_V4, 12)
    a.st32_guest(R_TMP, R_V3)
    a.addi(R_TMP, R_T2, 4)
    a.fence()
    a.st32_guest(R_TMP, R_M4)      # TailP: the controller may take it now
    a.fence()
    a.addi(R_T4, R_T4, 1)
    a.andi(R_T4, R_T4, USB_HID_TDS - 1)
    S.stx(a, "USB_I", R_T0, R_T4)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, "up_next")
    a.cmpi(R_T1, USB_HID_MOUSE)
    a.br_cc(CC_E, "up_mouse")

    # keyboard: modifiers M0[7:0], keys M0[31:16] M1[31:0]
    a.shri(R_V0, R_M0, 16)
    a.andl(R_V0, R_V0, 0xFF)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "up_next")       # too many keys at once: the report says nothing
    a.shli(R_V1, R_T0, 1)
    S.ldx(a, R_T1, "USB_LAST", R_V1)
    S.stx(a, "USB_LAST", R_V1, R_M0)
    a.addi(R_V1, R_V1, 1)
    S.ldx(a, R_T2, "USB_LAST", R_V1)
    S.stx(a, "USB_LAST", R_V1, R_M1)
    a.xor(R_T3, R_M0, R_T1)
    for b, sc in enumerate(HID_MODIFIERS):
        nx, dn = a.uid("um_nx"), a.uid("um_dn")
        a.testl(R_T3, 1 << b)
        a.br_cc(CC_E, nx)
        a.addi(R_A1, 63, 0)
        a.testl(R_M0, 1 << b)
        a.br_cc(CC_NE, dn)
        a.movl(R_A1, 0x80)
        a.label(dn)
        a.movl(R_M5, sc)
        a.call("usb_key")
        a.label(nx)

    def keys(lo: int, hi: int, w0: int, w1: int) -> None:
        a.shri(lo, w0, 16)
        a.shli(hi, w1, 16)
        a.or_(lo, lo, hi)
        a.shri(hi, w1, 16)

    keys(R_F0, R_F1, R_T1, R_T2)
    keys(R_F2, R_F3, R_M0, R_M1)
    a.movl(R_A1, 0x80)
    a.call("usb_diff")             # released: in the last report only
    keys(R_F0, R_F1, R_M0, R_M1)
    keys(R_F2, R_F3, R_T1, R_T2)
    a.addi(R_A1, 63, 0)
    a.call("usb_diff")             # pressed: in this one only
    a.br("up_done")                # one report per call keeps USB_Q small

    # mouse: buttons, dx, dy (down positive) -> the PS/2 packet (up positive)
    a.label("up_mouse")
    a.andi(R_M5, R_M0, 7)
    a.ori(R_M5, R_M5, 8)
    a.shri(R_T1, R_M0, 8)
    a.andl(R_T1, R_T1, 0xFF)       # dx: a PS/2 packet has its sign in the first byte
    nx = a.uid("mx")
    a.testl(R_T1, 0x80)
    a.br_cc(CC_E, nx)
    a.ori(R_M5, R_M5, 0x10)
    a.label(nx)
    a.shri(R_T2, R_M0, 16)
    a.andl(R_T2, R_T2, 0xFF)
    a.addi(R_V1, 63, 0)
    a.sub(R_T2, R_V1, R_T2)
    a.andl(R_T2, R_T2, 0xFF)       # -dy; -(-128) stays 0x80 with a positive sign: 128
    pos = a.uid("my")
    a.shri(R_V1, R_M0, 16)
    a.andl(R_V1, R_V1, 0xFF)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, pos)
    a.testl(R_V1, 0x80)
    a.br_cc(CC_NE, pos)
    a.ori(R_M5, R_M5, 0x20)
    a.label(pos)
    for r in (R_M5, R_T1, R_T2):
        a.orl(R_A0, r, 0x100)
        a.call(put)
    a.br("up_done")

    a.label("up_next")
    a.addi(R_T0, R_T0, 1)
    a.br("up_lp")
    a.label("up_done")
    a.pop_lr_ret()
