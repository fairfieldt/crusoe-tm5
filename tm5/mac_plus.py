#!/usr/bin/env python3
"""Macintosh Plus (128K ROM, pure Motorola 68000) emulator prototype.

Milestone 1 harness wrapping `m68k_frontend.py` with the real Macintosh Plus
24-bit memory map, 6522 VIA + RTC/PRAM + 60 Hz VBL/1 Hz IRQ, minimal SCC 8530 /
IWM / NCR 5380 stubs, and a Mini vMac-style `.Sony` replacement disk driver hook
for booting raw HFS System 6 `.dsk` images (e.g. `disk1.dsk`).

Used to:
  1. Validate the exact minimal hardware & 68000 ISA semantics required by the
     real 1986 Macintosh Plus 128K ROM (`vMac.ROM`, checksum `0x4D1F8172`) and
     System 6 before porting them to Stage-2 native TM5800 VLIW (`m68k_stage2_cms.py`).
  2. Capture 512x342 1-bit framebuffer screenshots (`?` disk, Happy Mac, Finder).
"""

from __future__ import annotations

from pathlib import Path
import struct
import time

from m68k_frontend import (
    MASK8,
    MASK16,
    MASK32,
    Reference,
    State,
    Trap,
    decode,
    step,
)

MAC_RAM_SIZE = 4 << 20          # 4 MiB Macintosh Plus
MAC_ROM_SIZE = 128 << 10        # 128 KiB Macintosh Plus ROM
MAC_FB_WIDTH = 512
MAC_FB_HEIGHT = 342
MAC_FB_ROWBYTES = 64
MAC_MAIN_FB_ADDR = MAC_RAM_SIZE - 0x5900  # 0x3FA700
MAC_ALT_FB_ADDR = MAC_RAM_SIZE - 0xD900   # 0x3F2700

# Virtual paravirt MMIO block in unused Mac Plus 24-bit space for Replacement .Sony Driver
# Layout (big-endian):
#   +0x00 (W32): ParamBlockPtr (A0)
#   +0x04 (W32): DCEPtr (A1)
#   +0x08 (W16): Command trigger (1=Open, 2=Prime, 3=Control, 4=Status)
#   +0x0C (R16): Return OSErr (signed 16-bit in D0)
#   +0x10 (R32): Disk size in 512-byte blocks
PV_SONY_BASE = 0xF40000
PV_SONY_PB = PV_SONY_BASE + 0x00
PV_SONY_DCE = PV_SONY_BASE + 0x04
PV_SONY_CMD = PV_SONY_BASE + 0x08
PV_SONY_ERR = PV_SONY_BASE + 0x0C
PV_SONY_BLKS = PV_SONY_BASE + 0x10

SONY_DRVR_ROM_OFF = 0x17D30  # Exact .Sony DRVR header offset in Mac Plus 128K ROM (0x417D30)


def patch_rom_sony_driver(rom_bytes: bytes) -> bytes:
    """Install a tiny (~120 B) replacement .Sony driver into Mac Plus 128K ROM & fix ROM checksum."""
    from m68k_asm import A, D, M68kAsm, abs_l, abs_w, disp, imm, ind, post, pre

    rom = bytearray(rom_bytes)
    assert rom[SONY_DRVR_ROM_OFF + 0x12 : SONY_DRVR_ROM_OFF + 0x18] == b"\x05.Sony", (
        "unexpected .Sony DRVR offset in ROM"
    )
    # Build replacement 68000 .Sony code placed right after the 24-byte DRVR header (+0x18 = 0x417D48)
    code_org = 0x400000 + SONY_DRVR_ROM_OFF + 0x18
    a = M68kAsm(code_org)

    # --- Close: return closErr (-24) ---
    a.label("close")
    a.moveq(-24, D(0))
    a.rts()

    # --- Open: allocate SonyVars (784B @ 0x0134) + DrvQEl (32B), call _AddDrive, return 0 ---
    a.label("open")
    a.move("L", A(0), abs_l(PV_SONY_PB))
    a.move("L", A(1), abs_l(PV_SONY_DCE))
    # Allocate 784-byte zeroed SonyVars and save pointer in low-mem global SonyVars (0x0134)
    a.move("L", imm(784), D(0))
    a.line_a(0xA71E)                           # _NewPtrSysClear -> A0
    a.move("L", A(0), abs_w(0x0134))           # SonyVars = A0 (System 6 patches dereference this!)
    a.move("L", A(1), ind(0))                  # SonyVars->dcePtr = A1
    # Register a dormant TMTask at SonyVars+280 so TimeVars (0x0B30) is initialized (matches ROM 0x417e02)
    a.lea(disp(280, 0), A(0))
    a.line_a(0xA058)                           # _InsTime
    # Allocate 32 bytes in system heap for DrvQEl (-4 flags + 28 bytes struct)
    a.moveq(32, D(0))
    a.line_a(0xA71E)                           # _NewPtrSysClear -> A0
    a.addq("L", 4, A(0))                       # A0 = &DrvQEl (4 bytes flags sit at -4(A0))
    # flags at -4(A0): byte0=0 (unlocked), byte1=8 (non-ejectable/fixed), byte2=0, byte3=0
    a.move("L", imm(0x00080000), disp(-4, 0))
    a.move("W", imm(1), disp(4, 0))            # qType = 1 (32-bit block count: dQDrvSz + dQDrvSz2)
    a.move("L", abs_l(PV_SONY_BLKS), D(1))
    a.move("W", D(1), disp(12, 0))             # dQDrvSz (low 16 bits of blocks)
    a.swap(D(1))
    a.move("W", D(1), disp(14, 0))             # dQDrvSz2 (high 16 bits of blocks)
    a.move("L", imm(0x0001FFFB), D(0))         # high word = drive 1, low word = refNum -5 (.Sony)
    a.line_a(0xA04E)                           # _AddDrive (A0 = &DrvQEl, D0 = drvNum|refNum)
    a.move("W", imm(1), abs_l(PV_SONY_CMD))    # notify emulator Open completed
    a.moveq(0, D(0))
    a.rts()

    # --- Prime / Control / Status: forward (A0, A1, cmd) to PV_SONY_BASE, then JIODone ---
    a.label("prime")
    a.move("L", A(0), abs_l(PV_SONY_PB))
    a.move("L", A(1), abs_l(PV_SONY_DCE))
    a.move("W", imm(2), abs_l(PV_SONY_CMD))
    a.bra("finish_io")

    a.label("control")
    a.move("L", A(0), abs_l(PV_SONY_PB))
    a.move("L", A(1), abs_l(PV_SONY_DCE))
    a.move("W", imm(3), abs_l(PV_SONY_CMD))
    a.bra("finish_io")

    a.label("status")
    a.move("L", A(0), abs_l(PV_SONY_PB))
    a.move("L", A(1), abs_l(PV_SONY_DCE))
    a.move("W", imm(4), abs_l(PV_SONY_CMD))

    a.label("finish_io")
    a.move("W", abs_l(PV_SONY_ERR), D(0))
    a.ext("L", D(0))
    # Check ioTrap bit 9 (noQueueBit = immediate call): if set, RTS; else JMP ([JIODone = 0x08FC])
    a.btst(1, disp(6, 0))                      # byte 6 bit 1 == word bit 9!
    a.bcc("EQ", "do_iodone")
    a.rts()
    a.label("do_iodone")
    a.movea("L", abs_w(0x08FC), A(0))
    a.jmp(ind(0))

    blob = a.assemble()
    # Patch DRVR header flags & entry offsets at SONY_DRVR_ROM_OFF
    hdr_pc = 0x400000 + SONY_DRVR_ROM_OFF
    struct.pack_into(
        ">9H",
        rom,
        SONY_DRVR_ROM_OFF,
        0x4F00,                                # dRead|dWrit|dCtl|dStat|dNeedLock
        0x0000,                                # drvrDelay
        0x0000,                                # drvrEMask
        0x0000,                                # drvrMenu
        a.labels["open"] - hdr_pc,
        a.labels["prime"] - hdr_pc,
        a.labels["control"] - hdr_pc,
        a.labels["status"] - hdr_pc,
        a.labels["close"] - hdr_pc,
    )
    rom[SONY_DRVR_ROM_OFF + 0x18 : SONY_DRVR_ROM_OFF + 0x18 + len(blob)] = blob

    # Recompute exact 32-bit Mac Plus ROM checksum (sum of big-endian u16 words from offset 4..end)
    cksum = sum(struct.unpack_from(f">{(len(rom) - 4) // 2}H", rom, 4)) & 0xFFFFFFFF
    struct.pack_into(">I", rom, 0, cksum)
    return bytes(rom)


def patch_rom_screen_size(
    rom_bytes: bytes,
    *,
    width: int = 1280,
    height: int = 600,
    ram_size: int = MAC_RAM_SIZE,
) -> tuple[bytes, int]:
    """Patch Macintosh Plus rev 3 ROM (`vMac.ROM`) completely in-place for a custom 1-bit
    screen resolution (e.g. Sony VAIO PCG-C1MSX native `1280x600`).

    All 32 sites are exact same byte length in-place (zero external trampolines; works on
    both stock and `.Sony`-patched ROMs). Keeps the ROM debugger save area (`0x3FFC80..0x3FFCFF`)
    and Sound/Disk Buffer (`0x3FFD00..0x3FFFFF`) untouched by placing `ScrnBase` at
    `MemTop - fb_alloc` (e.g. `0x003E8000` for `1280x600`).

    Returns `(patched_rom_bytes, fb_mac_addr)`.
    """
    assert width % 32 == 0 and 512 <= width <= 2048, "width must be a multiple of 32 in [512, 2048]"
    assert 342 <= height <= 1536, "height must be in [342, 1536]"
    rom = bytearray(rom_bytes)
    assert len(rom) == MAC_ROM_SIZE

    row_bytes = width // 8
    fb_bytes = row_bytes * height
    # Reserve space below ROM debugger save area (MemTop - 0x0380) & Sound Buffer (MemTop - 0x0300)
    fb_alloc = (fb_bytes + 0x0400 + 0x0FFF) & ~0x0FFF
    fb_mac_addr = ram_size - fb_alloc
    fb_longs_m1 = (fb_bytes // 4) - 1

    # Centered boot icon coordinates (x0_byte must be even for MOVE.L / EOR.L at 0x00EF4!)
    y0 = (height - 50) // 2
    x0_byte = ((row_bytes - 4) // 2) & ~1
    addr_icon_outer = fb_mac_addr + y0 * row_bytes + x0_byte
    addr_mac_face = addr_icon_outer + 6 * row_bytes + 1
    addr_disk_glyph = addr_icon_outer + 15 * row_bytes + 1
    addr_sad_hex = addr_icon_outer + 34 * row_bytes - 1
    addr_sad_blink = addr_icon_outer + 42 * row_bytes + 1

    # 1. Boot SoundBase ($0266) + BufPtr ($010C -> ScrnBase) in-place at 0x00396 (18 bytes)
    orig_396 = bytes.fromhex("224d92fc030021c902669afc590021cd010c")
    assert rom[0x00396:0x003A8] == orig_396, "Unexpected bytes at ROM 0x00396"
    rom[0x00396:0x003A8] = struct.pack(
        ">HHHHIHHH",
        0x5389,         # SUBQ.L #1, A1 (A1 was already MemTop - 0x2FF -> MemTop - 0x300!)
        0x21C9, 0x0266, # MOVE.L A1, ($0266).W (SoundBase)
        0x9BFC,         # SUBA.L #fb_alloc, A5 (32-bit! avoids 16-bit signed SUBA.W limit!)
        fb_alloc,
        0x21CD, 0x010C, # MOVE.L A5, ($010C).W (BufPtr -> ScrnBase)
        0x4E71,         # NOP (exact 18 bytes)
    )

    # 2. HideCursor ($0800) scanline stride in-place at 0x01CD0 (10 bytes, avoids signed MOVEQ!)
    orig_cd0 = bytes.fromhex("70402298d2c053416ef8")
    assert rom[0x01CD0:0x01CDA] == orig_cd0, "Unexpected bytes at ROM 0x01CD0"
    rom[0x01CD0:0x01CDA] = struct.pack(">HHHHH", 0x2298, 0xD2FC, row_bytes, 0x5341, 0x6EF6)

    # 3. ShowCursor ($0804) scanline stride in-place at 0x01D92 (44 bytes: MOVE.W ($0106).W, D5 + ADDQ.B #1, ($08CC).W)
    assert rom[0x01D92:0x01D94] == bytes.fromhex("7a40"), "Unexpected bytes at ROM 0x01D92"
    assert rom[0x01DB8:0x01DBE] == bytes.fromhex("11fc000108cc"), "Unexpected bytes at ROM 0x01DB8"
    mid_cursor = bytes(rom[0x01D94:0x01DB8])
    rom[0x01D92:0x01DBE] = struct.pack(">HH", 0x3A38, 0x0106) + mid_cursor + struct.pack(">HH", 0x5238, 0x08CC)

    # 4. Direct 16-bit immediate geometry constants
    patches_u16 = [
        (0x001EE, 0x155F, fb_longs_m1),        # Boot screen-clear DBRA count (fb_bytes/4 - 1)
        (0x00188, 0x0040, row_bytes),          # SadMac hex stride
        (0x00194, 0x0040, row_bytes),          # SadMac hex stride
        (0x0019C, 0x017F, 6 * row_bytes - 1),  # SadMac hex next-digit rewind
        (0x00474, 0x0040, row_bytes),          # Boot ScreenRow ($0106)
        (0x00494, 0x0156, height),             # Boot CrsrPin.bottom ($0838)
        (0x00498, 0x0200, width),              # Boot CrsrPin.right  ($083A)
        (0x00A0E, 0x0156, height),             # StartUpScreen bounds.bottom
        (0x00A10, 0x0200, width),              # StartUpScreen bounds.right
        (0x00EE2, 0x003C, row_bytes - 4),      # RLE 32x32 icon drawer stride
        (0x00EF2, 0x0040, row_bytes),          # RLE icon vertical-XOR stride
        (0x00F36, 0x003E, row_bytes - 2),      # 16px face/glyph drawer stride
        (0x01D48, 0x01E0, width - 32),         # ShowCursor right-edge compare
        (0x01D4E, 0x01E0, width - 32),         # ShowCursor right-edge clamp
        (0x01D6E, 0x0146, height - 16),        # ShowCursor bottom-edge compare
        (0x01D74, 0x0156, height),             # ShowCursor bottom-edge clip
        (0x01DDA, 0x01F0, width - 16),         # ShieldCursor right-edge guard
        (0x01E68, 0x0156, height),             # JScrnSize ($0810) height
        (0x01E6E, 0x0200, width),              # JScrnSize & _ScrnBitMap width
        (0x01E82, 0x0156, height),             # _ScrnBitMap / InitGraf height
    ]
    for off, expected, new_val in patches_u16:
        actual = struct.unpack_from(">H", rom, off)[0]
        assert actual == expected, f"ROM mismatch at 0x{off:05x}: got 0x{actual:04x}, expected 0x{expected:04x}"
        struct.pack_into(">H", rom, off, new_val)

    # 5. Direct 32-bit addresses & _Launch stack bounds
    patches_u32 = [
        (0x0008A, 0x003FA700, fb_mac_addr),       # Early boot screen-clear base
        (0x00146, 0x003FA700, fb_mac_addr),       # SadMac screen-clear base
        (0x00164, 0x003FD3DD, addr_sad_hex),      # SadMac hex code top-left
        (0x001A4, 0x003FD5DF, addr_sad_blink),    # SadMac blink pixel
        (0x007E0, 0x003FCB5E, addr_icon_outer),   # ?/X disk outer icon
        (0x007F2, 0x003FCF1F, addr_disk_glyph),   # ?/X disk inner glyph
        (0x00F0C, 0x003FCB5E, addr_icon_outer),   # HappyMac/SadMac outer icon
        (0x00F18, 0x003FCCDF, addr_mac_face),     # HappyMac/SadMac face
        (0x0F54E, 0x00005F00, fb_alloc + 0x0600), # _Launch alt-sound stack bound
        (0x0F66A, 0x0000D900, 2 * fb_alloc),      # _Launch alt-screen stack bound
    ]
    for off, expected, new_val in patches_u32:
        actual = struct.unpack_from(">I", rom, off)[0]
        assert actual == expected, f"ROM mismatch at 0x{off:05x}: got 0x{actual:08x}, expected 0x{expected:08x}"
        struct.pack_into(">I", rom, off, new_val)

    # Recompute exact 32-bit Mac Plus ROM checksum
    cksum = sum(struct.unpack_from(f">{(len(rom) - 4) // 2}H", rom, 4)) & 0xFFFFFFFF
    struct.pack_into(">I", rom, 0, cksum)
    return bytes(rom), fb_mac_addr


class MacPlusVIA:
    """Minimal-but-accurate 6522 VIA + Mac Plus RTC/PRAM + Keyboard Shift Register."""

    def __init__(self):
        self.ora = 0x10 | 0x40  # vOverlay=1 (ROM @ 0), vPage2=1 (main FB)
        self.orb = 0x07 | 0x08  # RTCEnb=1, RTCClk=1, RTCData=1
        self.in_b = 0x08        # External Port B input pins: bit 3 = 1 (mouse button UP!)
        self.ddra = 0x00
        self.ddrb = 0x00
        self.t1c = 0xFFFF
        self.t1l = 0xFFFF
        self.t1_running = False
        self.t2c = 0xFFFF
        self.t2l_lo = 0xFF
        self.t2_running = False
        self.sr = 0x7B          # Keyboard Null response
        self.acr = 0x00
        self.pcr = 0x00
        self.ifr = 0x00
        self.ier = 0x00

        # Keyboard state
        self.kbd_cmd_pending = False
        self.kbd_reply = 0x7B
        self.kbd_queue: list[int] = []
        self.kbd_countdown = 0

        # RTC & 20-byte PRAM
        self.rtc_seconds = int(time.time()) + 2082844800  # Unix epoch -> Mac 1904 epoch
        self.rtc_wp = 0x00
        self.pram = bytearray(20)
        # Sensible default Mac Plus PRAM (0xA8 validity byte at pram[0], click/blink defaults)
        self.pram[0] = 0xA8
        self.pram[1] = 0x00
        self.pram[2] = 0x00
        self.pram[3] = 0x22
        self.pram[4] = 0xCC
        self.pram[5] = 0x0A
        self.pram[6] = 0xCC
        self.pram[7] = 0x0A
        self.pram[8] = 0x00
        self.pram[9] = 0x00
        self.pram[10] = 0x00
        self.pram[11] = 0x00
        self.pram[12] = 0x00
        self.pram[13] = 0x02
        self.pram[14] = 0x63
        self.pram[15] = 0x00
        self.pram[16] = 0x03
        self.pram[17] = 0x88
        self.pram[18] = 0x00
        self.pram[19] = 0x4C

        # RTC bit-bang state machine
        self._rtc_bit = 0
        self._rtc_cmd = 0
        self._rtc_val = 0
        self._rtc_out_bit = 1
        self._prev_clk = 1

    @property
    def overlay(self) -> bool:
        # External pull-up holds OVERLAY=1 until DDRA bit 4 is output and ORA bit 4 is 0
        return bool(self.ora & 0x10) if (self.ddra & 0x10) else True

    @property
    def page2(self) -> bool:
        return bool(self.ora & 0x40) if (self.ddra & 0x40) else True

    def irq_active(self) -> bool:
        return bool(self.ifr & self.ier & 0x7F)

    def set_irq(self, bit_mask: int) -> None:
        self.ifr |= bit_mask & 0x7F

    def _rtc_read_reg(self, cmd: int) -> int:
        reg = cmd & 0x7F
        if reg in (0x01, 0x05, 0x09, 0x0D):
            shift = ((reg >> 2) & 3) * 8
            return (self.rtc_seconds >> shift) & 0xFF
        if reg in (0x21, 0x25, 0x29, 0x2D):
            return self.pram[16 + ((reg >> 2) & 3)]
        if 0x41 <= reg <= 0x7D and (reg & 3) == 1:
            return self.pram[(reg - 0x41) >> 2]
        if reg == 0x35:
            return self.rtc_wp
        return 0x00

    def _rtc_write_reg(self, cmd: int, val: int) -> None:
        reg = cmd & 0x7F
        if reg == 0x35:
            self.rtc_wp = val & 0x80
            return
        if self.rtc_wp & 0x80:
            return
        if reg in (0x01, 0x05, 0x09, 0x0D):
            shift = ((reg >> 2) & 3) * 8
            self.rtc_seconds = (self.rtc_seconds & ~(0xFF << shift)) | ((val & 0xFF) << shift)
        elif reg in (0x21, 0x25, 0x29, 0x2D):
            self.pram[16 + ((reg >> 2) & 3)] = val & 0xFF
        elif 0x41 <= reg <= 0x7D and (reg & 3) == 1:
            self.pram[(reg - 0x41) >> 2] = val & 0xFF

    def _rtc_step(self, new_orb: int) -> None:
        enb = bool(new_orb & 0x04)
        clk = 1 if (new_orb & 0x02) else 0
        data_in = 1 if (new_orb & 0x01) else 0
        if enb:
            self._rtc_bit = 0
            self._rtc_cmd = 0
            self._rtc_val = 0
            self._prev_clk = clk
            return
        # Rising edge of clock (0 -> 1) shifts 1 bit
        if self._prev_clk == 0 and clk == 1:
            if self._rtc_bit < 8:
                self._rtc_cmd = ((self._rtc_cmd << 1) | data_in) & 0xFF
                self._rtc_bit += 1
                if self._rtc_bit == 8 and (self._rtc_cmd & 0x80):
                    self._rtc_val = self._rtc_read_reg(self._rtc_cmd)
                    self._rtc_out_bit = (self._rtc_val >> 7) & 1
            else:
                if self._rtc_cmd & 0x80:
                    # Read phase: shift out next bit
                    self._rtc_bit += 1
                    idx = self._rtc_bit - 8
                    if idx < 8:
                        self._rtc_out_bit = (self._rtc_val >> (7 - idx)) & 1
                else:
                    # Write phase: shift in data bit
                    self._rtc_val = ((self._rtc_val << 1) | data_in) & 0xFF
                    self._rtc_bit += 1
                    if self._rtc_bit == 16:
                        self._rtc_write_reg(self._rtc_cmd, self._rtc_val)
                        self._rtc_bit = 0
        elif self._prev_clk == 1 and clk == 0:
            # Falling edge during read prepares current bit on data line
            if self._rtc_bit >= 8 and (self._rtc_cmd & 0x80):
                idx = self._rtc_bit - 8
                if idx < 8:
                    self._rtc_out_bit = (self._rtc_val >> (7 - idx)) & 1
        self._prev_clk = clk

    def _handle_kbd_cmd(self, cmd: int) -> int:
        if cmd == 0x10:  # Inquiry
            return self.kbd_queue.pop(0) if self.kbd_queue else 0x7B
        if cmd == 0x14:  # Instant
            return self.kbd_queue.pop(0) if self.kbd_queue else 0x7B
        if cmd == 0x16:  # Model Number
            return 0x0B  # Standard Mac Plus keyboard (model 5, bit0=1)
        if cmd == 0x36:  # Test
            return 0x7D  # Test ACK
        return 0x7B

    def tick_timers(self, cycles: int) -> None:
        if self.t1_running:
            self.t1c -= cycles
            if self.t1c < 0:
                self.set_irq(0x40)  # T1 IRQ
                if self.acr & 0x40:
                    self.t1c = self.t1l
                else:
                    self.t1c &= 0xFFFF
                    self.t1_running = False
        if self.t2_running:
            self.t2c -= cycles
            if self.t2c < 0:
                self.set_irq(0x20)  # T2 IRQ
                self.t2c &= 0xFFFF
                self.t2_running = False
        if self.kbd_countdown > 0:
            self.kbd_countdown -= cycles
            if self.kbd_countdown <= 0:
                self.kbd_countdown = 0
                self.set_irq(0x04)  # SR complete IRQ

    def read(self, reg: int) -> int:
        if reg == 0:  # vBufB
            val = self.orb & self.ddrb
            inp = self.in_b & ~self.ddrb
            # Bit 0 driven by RTC when DDRB bit 0 is input (0)
            if not (self.ddrb & 0x01):
                inp = (inp & ~0x01) | (self._rtc_out_bit & 1)
            return (val | inp) & 0xFF
        if reg in (1, 15):  # vBufAH / vBufA
            if reg == 1:
                self.ifr &= ~0x03
            return self.ora & 0xFF
        if reg == 2:
            return self.ddrb & 0xFF
        if reg == 3:
            return self.ddra & 0xFF
        if reg == 4:
            self.ifr &= ~0x40
            return self.t1c & 0xFF
        if reg == 5:
            return (self.t1c >> 8) & 0xFF
        if reg == 6:
            return self.t1l & 0xFF
        if reg == 7:
            return (self.t1l >> 8) & 0xFF
        if reg == 8:
            self.ifr &= ~0x20
            return self.t2c & 0xFF
        if reg == 9:
            return (self.t2c >> 8) & 0xFF
        if reg == 10:  # vSR
            self.ifr &= ~0x04
            return self.sr & 0xFF
        if reg == 11:
            return self.acr & 0xFF
        if reg == 12:
            return self.pcr & 0xFF
        if reg == 13:
            top = 0x80 if self.irq_active() else 0x00
            return top | (self.ifr & 0x7F)
        if reg == 14:
            return 0x80 | (self.ier & 0x7F)
        return 0xFF

    def write(self, reg: int, val: int) -> None:
        v = val & 0xFF
        if reg == 0:  # vBufB
            # Real 6522 VIA always latches ORB writes regardless of DDRB!
            self.orb = v
            pins = (self.orb & self.ddrb) | (0x08 & ~self.ddrb)
            self._rtc_step(pins)
        elif reg in (1, 15):  # vBufAH / vBufA
            if reg == 1:
                self.ifr &= ~0x03
            # Real 6522 VIA always latches ORA writes regardless of DDRA!
            self.ora = v
        elif reg == 2:
            self.ddrb = v
            pins = (self.orb & self.ddrb) | (0x08 & ~self.ddrb)
            self._rtc_step(pins)
        elif reg == 3:
            self.ddra = v
        elif reg == 4 or reg == 6:
            self.t1l = (self.t1l & 0xFF00) | v
        elif reg == 5:
            self.t1l = (self.t1l & 0x00FF) | (v << 8)
            self.t1c = self.t1l
            self.t1_running = True
            self.ifr &= ~0x40
        elif reg == 7:
            self.t1l = (self.t1l & 0x00FF) | (v << 8)
            self.ifr &= ~0x40
        elif reg == 8:
            self.t2l_lo = v
        elif reg == 9:
            self.t2c = (v << 8) | self.t2l_lo
            self.t2_running = True
            self.ifr &= ~0x20
        elif reg == 10:  # vSR
            self.ifr &= ~0x04
            self.sr = v
            mode = (self.acr >> 2) & 7
            if mode >= 4:  # Shift out (Mac -> Keyboard)
                self.kbd_reply = self._handle_kbd_cmd(v)
                self.kbd_countdown = 2500
        elif reg == 11:
            old_mode = (self.acr >> 2) & 7
            self.acr = v
            new_mode = (self.acr >> 2) & 7
            if new_mode in (1, 2, 3) and old_mode != new_mode:
                # Shift in (Keyboard -> Mac): deliver pending reply on keyboard clock (~1/4 VBL)
                self.sr = self.kbd_reply
                self.kbd_countdown = 12000
        elif reg == 12:
            self.pcr = v
        elif reg == 13:
            self.ifr &= ~(v & 0x7F)
        elif reg == 14:
            if v & 0x80:
                self.ier |= (v & 0x7F)
            else:
                self.ier &= ~(v & 0x7F)


class MacPlusBus:
    """Macintosh Plus 24-bit physical address bus (4 MiB RAM + 128 KiB ROM + VIA/SCC/IWM/SCSI/.Sony)."""

    def __init__(self, rom_bytes: bytes, *, disk_bytes: bytearray | None = None):
        assert len(rom_bytes) == MAC_ROM_SIZE, f"expected 128 KiB Mac Plus ROM, got {len(rom_bytes)}"
        self.ram = bytearray(MAC_RAM_SIZE)
        self.rom = bytearray(rom_bytes)
        self.via = MacPlusVIA()
        self.disk = disk_bytes
        self.scc_ptr = [0, 0]   # [channel B, channel A]
        self.iwm_regs = bytearray(16)
        self.scsi_regs = bytearray(8)
        self.pv_pb = 0
        self.pv_dce = 0
        self.pv_err = 0
        self.sony_ops = 0
        self.sony_bytes_read = 0
        self.sony_bytes_written = 0
        self.mmio_log: dict[str, int] = {}

    def _disk_blocks(self) -> int:
        return (len(self.disk) // 512) if self.disk is not None else 0

    def _handle_sony_cmd(self, cmd: int) -> None:
        self.sony_ops += 1
        pb = self.pv_pb & 0x00FFFFFF
        dce = self.pv_dce & 0x00FFFFFF
        if cmd == 1:  # Open
            self.pv_err = 0
            return
        if cmd == 2:  # Prime (_Read / _Write)
            if self.disk is None:
                self.pv_err = -65 & 0xFFFF  # offLinErr
                return
            io_trap = self.read_u16(pb + 6)
            buf_ptr = self.read_u32(pb + 32) & 0x00FFFFFF
            req_cnt = self.read_u32(pb + 36)
            pos_mode = self.read_u16(pb + 44) & 3
            pos_off = self.read_u32(pb + 46)
            dce_pos = self.read_u32(dce + 28)
            if pos_mode == 1:       # fsFromStart
                pos = pos_off
            elif pos_mode == 3:     # fsFromMark (signed offset)
                off_s = pos_off - 0x100000000 if (pos_off & 0x80000000) else pos_off
                pos = max(0, dce_pos + off_s)
            else:                   # fsAtMark (0)
                pos = dce_pos
            if pos + req_cnt > len(self.disk):
                req_cnt = max(0, len(self.disk) - pos)
            is_write = (io_trap & 0x00FF) == 0x03
            if is_write:
                self.disk[pos:pos + req_cnt] = self.ram[buf_ptr:buf_ptr + req_cnt]
                self.sony_bytes_written += req_cnt
            else:
                self.ram[buf_ptr:buf_ptr + req_cnt] = self.disk[pos:pos + req_cnt]
                self.sony_bytes_read += req_cnt
            new_pos = (pos + req_cnt) & MASK32
            self.write_u32(pb + 40, req_cnt)            # ioActCount
            self.write_u32(pb + 46, new_pos)            # ioPosOffset
            self.write_u32(dce + 28, new_pos)           # dCtlPosition
            self.pv_err = 0
            return
        if cmd == 3:  # Control
            cs_code = self.read_u16(pb + 26)
            if cs_code in (1, 5, 6, 7, 8, 65):  # killIO, verify, format, eject, tagBuf, accRun
                self.pv_err = 0
            elif cs_code == 23:  # driveInfo
                self.write_u32(pb + 28, 0x00000101)
                self.pv_err = 0
            else:
                self.pv_err = -17 & 0xFFFF  # controlErr
            return
        if cmd == 4:  # Status
            cs_code = self.read_u16(pb + 26)
            if cs_code == 8:  # DriveStatus (22-byte DrvSts at pb + 28)
                for off in range(22):
                    self.write_u8(pb + 28 + off, 0)
                self.write_u8(pb + 28 + 3, 8 if self.disk is not None else 0)  # diskInPlace=8 (fixed)
                self.write_u8(pb + 28 + 4, 1)      # installed=1
                self.write_u8(pb + 28 + 5, 0x80)   # sides (double-sided)
                self.write_u16(pb + 28 + 10, 1)    # qType=1
                self.write_u16(pb + 28 + 12, 1)    # dQDrive=1
                self.write_u16(pb + 28 + 14, 0xFFFB)  # dQRefNum=-5
                blks = self._disk_blocks()
                self.write_u16(pb + 28 + 18, blks & 0xFFFF)
                self.write_u16(pb + 28 + 20, (blks >> 16) & 0xFFFF)
                self.pv_err = 0
            else:
                self.pv_err = -18 & 0xFFFF  # statusErr
            return
        self.pv_err = -17 & 0xFFFF

    def _log(self, tag: str) -> None:
        self.mmio_log[tag] = self.mmio_log.get(tag, 0) + 1

    def read_u8(self, addr: int, kind: str = "load") -> int:
        a = addr & 0x00FFFFFF
        # 0x000000..0x3FFFFF: RAM (or ROM mirror when VIA OVERLAY=1)
        if a < 0x400000:
            if self.via.overlay:
                if a < 0x200000:
                    return self.rom[a & (MAC_ROM_SIZE - 1)]
                return 0xFF
            return self.ram[a]
        # 0x400000..0x57FFFF: ROM (mirrored every 128 KiB)
        if a < 0x580000:
            return self.rom[a & (MAC_ROM_SIZE - 1)]
        # 0x580000..0x5FFFFF: NCR 5380 SCSI (return 0 -> no SCSI devices present)
        if a < 0x600000:
            self._log("scsi_r")
            return 0x00
        # 0x600000..0x7FFFFF: RAM mirror when OVERLAY=1 (Mac Plus places RAM at 0x600000 during overlay!)
        if a < 0x800000:
            if self.via.overlay:
                return self.ram[a - 0x600000] if (a - 0x600000) < MAC_RAM_SIZE else 0xFF
            return self.ram[a & (MAC_RAM_SIZE - 1)]
        # 0x900000..0x9FFFFF: SCC read (even addresses)
        if 0x900000 <= a < 0xA00000:
            self._log("scc_r")
            ch = 1 if (a & 2) else 0
            if a & 4:  # data
                return 0x00
            reg = self.scc_ptr[ch]
            self.scc_ptr[ch] = 0
            if reg == 0:
                return 0x2C  # TX empty | DCD | CTS
            if reg == 1:
                return 0x01  # All sent
            return 0x00
        # 0xD00000..0xDFFFFF: IWM floppy controller
        if 0xD00000 <= a < 0xE00000:
            self._log("iwm_r")
            # Status/handshake: return 0x1F (idle, ready)
            return 0x1F
        # 0xE80000..0xEFFFFF: 6522 VIA
        if 0xE80000 <= a < 0xF00000:
            self._log("via_r")
            return self.via.read((a >> 9) & 0xF)
        # 0xF00000..0xF7FFFF: Phase read / paravirt .Sony
        if PV_SONY_BASE <= a < PV_SONY_BASE + 0x20:
            off = a - PV_SONY_BASE
            if off == 0x0C:
                return (self.pv_err >> 8) & 0xFF
            if off == 0x0D:
                return self.pv_err & 0xFF
            if 0x10 <= off < 0x14:
                shift = (3 - (off - 0x10)) * 8
                return (self._disk_blocks() >> shift) & 0xFF
            return 0x00
        if a >= 0xF00000:
            self._log("hi_r")
            return 0x00
        return 0x00

    def write_u8(self, addr: int, val: int, kind: str = "store") -> None:
        a = addr & 0x00FFFFFF
        v = val & 0xFF
        if a < 0x400000:
            if not self.via.overlay:
                self.ram[a] = v
            return
        if 0x580000 <= a < 0x600000:
            self._log("scsi_w")
            self.scsi_regs[(a >> 4) & 7] = v
            return
        if 0x600000 <= a < 0x800000:
            if self.via.overlay and (a - 0x600000) < MAC_RAM_SIZE:
                self.ram[a - 0x600000] = v
            return
        if 0xA00000 <= a < 0xC00000:
            self._log("scc_w")
            ch = 1 if (a & 2) else 0
            if not (a & 4):  # control
                if self.scc_ptr[ch] == 0:
                    self.scc_ptr[ch] = v & 0x0F
                else:
                    self.scc_ptr[ch] = 0
            return
        if 0xD00000 <= a < 0xE00000:
            self._log("iwm_w")
            self.iwm_regs[(a >> 9) & 0xF] = v
            return
        if 0xE80000 <= a < 0xF00000:
            self._log("via_w")
            self.via.write((a >> 9) & 0xF, v)
            return
        if PV_SONY_BASE <= a < PV_SONY_BASE + 0x20:
            off = a - PV_SONY_BASE
            if 0x00 <= off < 0x04:
                shift = (3 - off) * 8
                self.pv_pb = (self.pv_pb & ~(0xFF << shift)) | (v << shift)
            elif 0x04 <= off < 0x08:
                shift = (3 - (off - 0x04)) * 8
                self.pv_dce = (self.pv_dce & ~(0xFF << shift)) | (v << shift)
            elif off == 0x09:
                self._handle_sony_cmd(v)
            return

    def read_u16(self, addr: int, kind: str = "load") -> int:
        a = addr & 0x00FFFFFF
        if a < 0x400000:
            if not self.via.overlay:
                return (self.ram[a] << 8) | self.ram[a + 1]
            if a < 0x200000:
                off = a & (MAC_ROM_SIZE - 1)
                return (self.rom[off] << 8) | self.rom[off + 1]
            return 0xFFFF
        if a < 0x580000:
            off = a & (MAC_ROM_SIZE - 1)
            return (self.rom[off] << 8) | self.rom[off + 1]
        if 0x600000 <= a < 0x800000 and self.via.overlay:
            off = a - 0x600000
            if off + 1 < MAC_RAM_SIZE:
                return (self.ram[off] << 8) | self.ram[off + 1]
        return (self.read_u8(a, kind) << 8) | self.read_u8(a + 1, kind)

    def read_u32(self, addr: int, kind: str = "load") -> int:
        a = addr & 0x00FFFFFF
        if a < 0x400000 and not self.via.overlay:
            return (
                (self.ram[a] << 24)
                | (self.ram[a + 1] << 16)
                | (self.ram[a + 2] << 8)
                | self.ram[a + 3]
            )
        if 0x400000 <= a < 0x580000:
            off = a & (MAC_ROM_SIZE - 1)
            return (
                (self.rom[off] << 24)
                | (self.rom[off + 1] << 16)
                | (self.rom[off + 2] << 8)
                | self.rom[off + 3]
            )
        return (self.read_u16(a, kind) << 16) | self.read_u16(a + 2, kind)

    def write_u16(self, addr: int, val: int, kind: str = "store") -> None:
        a = addr & 0x00FFFFFF
        if a < 0x400000 and not self.via.overlay:
            self.ram[a] = (val >> 8) & 0xFF
            self.ram[a + 1] = val & 0xFF
            return
        self.write_u8(a, (val >> 8) & 0xFF, kind)
        self.write_u8(a + 1, val & 0xFF, kind)

    def write_u32(self, addr: int, val: int, kind: str = "store") -> None:
        a = addr & 0x00FFFFFF
        if a < 0x400000 and not self.via.overlay:
            self.ram[a] = (val >> 24) & 0xFF
            self.ram[a + 1] = (val >> 16) & 0xFF
            self.ram[a + 2] = (val >> 8) & 0xFF
            self.ram[a + 3] = val & 0xFF
            return
        self.write_u16(a, (val >> 16) & 0xFFFF, kind)
        self.write_u16(a + 2, val & 0xFFFF, kind)

    def framebuffer_bytes(self) -> bytes:
        base = MAC_MAIN_FB_ADDR if self.via.page2 else MAC_ALT_FB_ADDR
        return bytes(self.ram[base:base + MAC_FB_ROWBYTES * MAC_FB_HEIGHT])

    def save_pbm(self, path: str | Path) -> None:
        """Save the 512x342 1-bit Macintosh framebuffer as a standard binary PBM (P4) image."""
        fb = self.framebuffer_bytes()
        Path(path).write_bytes(f"P4\n{MAC_FB_WIDTH} {MAC_FB_HEIGHT}\n".encode() + fb)


def create_mac_plus(rom_path: str | Path, *, disk_path: str | Path | None = None) -> tuple[State, MacPlusBus]:
    rom = Path(rom_path).read_bytes()
    disk = None
    if disk_path is not None:
        disk = bytearray(Path(disk_path).read_bytes())
        rom = patch_rom_sony_driver(rom)
    bus = MacPlusBus(rom, disk_bytes=disk)
    # 68000 reset fetches SSP from 0x000000 and PC from 0x000004 (with OVERLAY=1 -> ROM!)
    ssp = bus.read_u32(0)
    pc = bus.read_u32(4)
    state = State(
        ram=bus.ram,
        pc=pc,
        sr=0x2700,
        addr_mask=0x00FFFFFF,
        dispatch_exceptions=True,
        bus=bus,
    )
    state.a[7] = ssp
    return state, bus


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", default="/Users/fairfieldt/dev/pack9-code-tools/emulator-envs/system6-lsc/mvm/vMac.ROM")
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--vbl-every", type=int, default=20000, help="guest instructions per 60 Hz VBL tick")
    parser.add_argument("--pbm", type=Path, help="save 512x342 1-bit PBM screenshot")
    args = parser.parse_args()

    state, bus = create_mac_plus(args.rom)
    ref = Reference()
    vbl_count = 0
    for i in range(1, args.steps + 1):
        if i % 64 == 0:
            bus.via.tick_timers(64)
        if i % args.vbl_every == 0:
            vbl_count += 1
            bus.via.set_irq(0x02)  # 60 Hz VBL
            if vbl_count % 60 == 0:
                bus.via.rtc_seconds += 1
                bus.via.set_irq(0x01)  # 1 Hz RTC
        if bus.via.irq_active():
            state.deliver_irq(1)
        if state.halted:
            continue
        ex = step(state, ref)
        if ex.trap:
            print(f"TRAP at step {i} pc={state.pc:#08x} sr={state.sr:#06x} trap={ex.trap}")
            break
    fb = bus.framebuffer_bytes()
    nonzero = sum(1 for b in fb if b)
    print(f"Done: retired={state.retired} pc={state.pc:#08x} sr={state.sr:#06x} overlay={bus.via.overlay} vbl={vbl_count} fb_nonzero={nonzero}/{len(fb)}")
    print("MMIO counts:", bus.mmio_log)
    if args.pbm:
        bus.save_pbm(args.pbm)
        print(f"Saved PBM to {args.pbm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
