#!/usr/bin/env python3
"""Stage-2 Native TM5800 VLIW Hardware Bus & Peripherals for Motorola 68000 / Macintosh Plus.

Provides:
  - `M68kStage2Asm(RV32Asm)`: inherits all 9 real-silicon Sony VAIO PCG-C1MSX
    TM5800 microarchitecture hazard rules (`lsu_delay=2`, `load_delay=2`,
    `st_cms_delay=2`, `mtlr` with its gap before a return, `push_lr`, ALU1-only shifters)
    and adds 68000-specific big-endian byte-swap, sign-extension, and CMS state helpers.
  - Shared CMS RAM state layout (`STAGE2_STATE_BASE = 0x00440000`) and permanent
    register map (keeping `r1..r16` contiguous for Milestone 5 JIT-pinned D0..D7/A0..A7).
  - COM1 serial logger (`com1_putc`, `com1_hex32`, `com1_puts`), `qemu_exit`.
  - Native TM5800 IDE PIO LBA28 sector read/write (`ide_read_sector`, `ide_write_sector`).
  - Macintosh Plus 24-bit big-endian memory bus (`mem_r8/r16/r32`, `mem_w8/w16/w32`, `fetch16`)
    with VIA 6522 + RTC/PRAM + Keyboard SR, SCC 8530, IWM, SCSI, and Replacement `.Sony`
    paravirt MMIO (`0xF40000`, supporting both in-DRAM disk and IDE PIO disk!).
  - 60 Hz VBL tick + VAIO `i8042` PS/2 keyboard/mouse bridge + 1-bit Macintosh framebuffer
    blitter (supports 512x342 and custom VAIO resolutions up to 1280x600!).
"""

from __future__ import annotations

from cms_mod_loader import (
    CC_A,
    CC_AE,
    CC_B,
    CC_BE,
    CC_E,
    CC_NE,
    MASK32,
    TM5_NOP,
    TM5Asm,
    _imm,
    _rr,
)
from rv32_stage2_cms import (
    CC_G,
    CC_GE,
    CC_L,
    CC_LE,
    CC_NS,
    CC_S,
    MTLR_RET_GAP,
    RV32Asm,
)
from tm5_jit_common import sext8_alu0, sext16_alu1

# --- Stage-2 CMS RAM Layout (inside lower 8 MiB exposed TM5800 CMS window) ---
STAGE2_CODE_BASE = 0x00400000
STAGE2_STACK_TOP = 0x0043FFF0
STAGE2_STATE_BASE = 0x00440000
JIT_TB_BASE = 0x00450000       # 32768 x 8B = 256 KiB direct-mapped TB table (zero ROM collisions!)
JIT_CODE_BASE = 0x00490000     # 7.44 MiB bump-allocated VLIW JIT code cache (safe < 0xEFF000 OEM)
JIT_CODE_END = 0x00C00000
JIT_CODE_WATERMARK = 0x00BF0000
JIT_DIRTY_BITMAP = 0x00448000  # 1024-byte dirty-page bitmap

# --- x86 Guest Physical DRAM Map (VAIO TOM = 112 MiB) ---
MAC_CONFIG_GUEST_ADDR = 0x00010000  # 64-byte boot config struct from MBR load table (below STAGE2_DESC @ 0x20000)
MAC_GUEST_RAM_BASE = 0x01000000     # 4 MiB Mac Plus RAM (0x01000000..0x013FFFFF)
MAC_GUEST_ROM_BASE = 0x01400000     # 128 KiB Mac Plus ROM (0x01400000..0x0141FFFF)
MAC_GUEST_DISK_BASE = 0x02000000    # Optional in-DRAM disk image (up to 48 MiB)
FB_SHADOW_BASE = 0x05000000         # 4 MiB DRAM framebuffer mirror (raw 1-bit + 32bpp)
VGA_MODE11_BASE = 0x000A0000        # Standard VGA Mode 11h 640x480x1bpp framebuffer

MAC_CONFIG_MAGIC = 0x4D36384B       # "M68K"

# --- Permanent Pinned TM5800 Register Map ---
# r1..r8  = JIT D0..D7, r9..r16 = JIT A0..A7 (contiguous for Milestone 5 JIT!)
R_PC = 17           # Guest 68000 PC
R_SR = 18           # Guest 16-bit Status Register (T/S/IPL/X/N/Z/V/C)
R_STATE = 19        # STAGE2_STATE_BASE (0x00440000)
R_RAM = 20          # MAC_GUEST_RAM_BASE (0x01000000)
R_ROM = 21          # MAC_GUEST_ROM_BASE (0x01400000)
R_OVL = 22          # Cached VIA OVERLAY bit (1=ROM at 0, 0=RAM at 0)
R_MODE = 23         # 0 = flat 68k test mode, 1 = Mac Plus hardware mode
R_TICK = 24         # Countdown to next VBL tick (or retired chunk)
R_IRQ = 25          # 1 if VIA IRQ pending, 0 otherwise
R_INSN = 26         # Current 16-bit opcode word
R_OP_SZ = 27        # Current operand size (1, 2, 4)
R_EA_ADDR = 28      # Resolved memory address or register index
R_EA_KIND = 29      # 0=Dn, 1=An, 2=mem, 3=imm
R_EA_VAL = 30       # Immediate value when R_EA_KIND == 3
R_RET_LO = 31       # Retired guest instruction counter (low 32 bits)

# Scratch / argument / helper registers (r32..r46, r48..r60; r47 = R_SP; r0 = in8/in16 result!)
R_T0 = 32
R_T1 = 33
R_T2 = 34
R_T3 = 35
R_T4 = 36
R_T5 = 37
R_A0 = 38           # Subroutine arg 0
R_A1 = 39           # Subroutine arg 1
R_A2 = 40           # Subroutine arg 2 (also hardcoded port reg for in8_r0_r40()!)
R_V0 = 41           # Subroutine return value 0
R_V1 = 42           # Extra arg / scratch
R_V2 = 43
R_V3 = 44
R_V4 = 45
R_V5 = 46
R_SP = 47           # Native CMS stack pointer (MUST be 47 for RV32Asm.push/pop/push_lr!)
R_M0 = 48
R_M1 = 49
R_M2 = 50
R_M3 = 51
R_M4 = 52
R_M5 = 53
R_F0 = 54
R_F1 = 55
R_F2 = 56
R_F3 = 57
R_LR = 58           # Link register save
R_TMP = 59          # MUST be 59 (RV32Asm.R_TMP)
R_TMP2 = 60         # MUST be 60 (RV32Asm.R_TMP2)
R_JIT_EN = 61       # 1 if VLIW JIT enabled

# --- Offsets inside STAGE2_STATE_BASE (0x00440000) ---
OFF_D0 = 0x000      # D0..D7 (32 bytes: +0x000..+0x01C)
OFF_A0 = 0x020      # A0..A7 (32 bytes: +0x020..+0x03C)
OFF_ALT_SP = 0x040  # Shadow USP / SSP
OFF_HALTED = 0x044
OFF_RET_HI = 0x048
OFF_MAX_INSNS = 0x04C
OFF_VBL_EVERY = 0x050
OFF_VBL_COUNT = 0x054
OFF_DISK_MODE = 0x058  # 0=none, 1=DRAM @ OFF_DISK_BASE, 2=IDE slave (0xF0), 3=IDE master (0xE0)
OFF_DISK_BASE = 0x05C  # Guest DRAM PA or starting LBA
OFF_DISK_BLOCKS = 0x060
OFF_FB_WIDTH = 0x064
OFF_FB_HEIGHT = 0x068
OFF_FB_ROWBYTES = 0x06C
OFF_FB_MAC_ADDR = 0x070
OFF_VGA_MODE = 0x074   # 0=shadow only, 1=VGA Mode 11h @ 0xA0000, 2=VBE 32bpp @ OFF_FB_PHYS
OFF_FB_PHYS = 0x078
OFF_FB_STRIDE = 0x07C

# Mac Plus VIA 6522 + RTC/PRAM + SCC + .Sony state (+0x080..+0x15F)
OFF_VIA_ORA = 0x080
OFF_VIA_ORB = 0x084
OFF_VIA_IN_B = 0x088
OFF_VIA_DDRA = 0x08C
OFF_VIA_DDRB = 0x090
OFF_VIA_T1C = 0x094
OFF_VIA_T1L = 0x098
OFF_VIA_T1_RUN = 0x09C
OFF_VIA_T2C = 0x0A0
OFF_VIA_T2L_LO = 0x0A4
OFF_VIA_T2_RUN = 0x0A8
OFF_VIA_SR = 0x0AC
OFF_VIA_ACR = 0x0B0
OFF_VIA_PCR = 0x0B4
OFF_VIA_IFR = 0x0B8
OFF_VIA_IER = 0x0BC
OFF_KBD_REPLY = 0x0C0
OFF_KBD_CNT = 0x0C4
OFF_RTC_SECS = 0x0C8
OFF_RTC_WP = 0x0CC
OFF_RTC_BIT = 0x0D0
OFF_RTC_CMD = 0x0D4
OFF_RTC_VAL = 0x0D8
OFF_RTC_OUT = 0x0DC
OFF_RTC_PCLK = 0x0E0
OFF_SCC_PTR_B = 0x0E4
OFF_SCC_PTR_A = 0x0E8
OFF_PV_PB = 0x0EC
OFF_PV_DCE = 0x0F0
OFF_PV_ERR = 0x0F4
OFF_SONY_OPS = 0x0F8
OFF_SONY_RD = 0x0FC
OFF_SONY_WR = 0x100
OFF_PRAM = 0x110          # 20 bytes stored as 20 x u32 (+0x110..+0x15C) for clean ld32_cms!
OFF_VBL_SUB = 0x160       # 0..59 counter for 1 Hz RTC tick
OFF_LOG_NEXT = 0x164      # next VBL count for periodic COM1 heartbeat
OFF_FAULT_PC = 0x168      # start PC of current instruction (for precise exceptions)
OFF_EXC_COUNT = 0x16C
OFF_VGA_POS = 0x170       # 80x25 VGA text cursor index (0..1999) when CFG_FLAG_VGA_TEXT_LOG set
OFF_CFG_FLAGS = 0x174     # Copy of boot config flags (MAC_CONFIG_GUEST_ADDR + 0x08)
OFF_FB_INIT = 0x178       # 0 until first Radeon M6 linear FB frame has been blitted
OFF_PIT_LAST = 0x17C      # Last 16-bit 8254 PIT ch0 count (counts down @ 1,193,182 Hz)
OFF_PIT_ACCUM = 0x180     # Accumulated PIT ticks toward next 60 Hz VBL (19,886 ticks/VBL)
OFF_PIT_INIT = 0x184      # 1 once PIT ch0 has been initialized
OFF_TSC_LAST = 0x188      # Last 32-bit TM5800 HW TSC >> 6 count (13,438,281 Hz; 223,971 ticks/VBL)
OFF_AUDIO_WPOS = 0x18C    # Write index (0..4095) into ALi M5451 4 KiB 8-bit unsigned mono DMA ring
OFF_PS2_TSC_LAST = 0x190  # Last HW TSC >> 6 count when PS/2 i8042 was polled (~480 Hz)
OFF_FB_XMIN = 0x194       # Dirty-rect min 32-pixel dword column (0..39) for Radeon 2D
OFF_FB_XMAX = 0x198       # Dirty-rect max 32-pixel dword column (0..39) / dirty_dw for Radeon 2D

# Boot config flags (MAC_CONFIG_GUEST_ADDR + 0x08)
CFG_FLAG_WARMSTART = 1 << 0     # Pre-set Mac RAM 0x02AE = 0x00400000 to skip 13M-insn mod-3 RAM test
CFG_FLAG_ENABLE_JIT = 1 << 1    # Enable Milestone 5 Stage-2 VLIW JIT
CFG_FLAG_QUIET_COM1 = 1 << 2    # Skip out8(0x3F8) (real VAIO has no COM1 UART)
CFG_FLAG_VGA_TEXT_LOG = 1 << 3  # Mirror ASCII log to 80x25 VGA text @ 0x000B8000
CFG_FLAG_NO_QEMU_EXIT = 1 << 4  # Skip out8(0x00F4) on halt (real VAIO spins cleanly for WDT reset)
CFG_FLAG_REALTIME_VBL = 1 << 5  # Pace VBLs to real 60 Hz via 8254 PIT ch0 (0x40/0x43) + 30 Hz diff-blit
CFG_FLAG_HW_TSC = 1 << 6        # Pace VBLs to real 60 Hz via TM5800 HW TSC (RDCSR1 4e0:62/63 >> 6, 0 ISA I/O!)

PIT_HZ = 1_193_182              # Standard PC 8254 PIT ch0 oscillator frequency
HW_TSC_SHIFTED_HZ = 13_438_281  # TM5800 860.05 MHz HW TSC >> 6 (matches RV32 benchmark baseline)
PIT_TICKS_PER_VBL = 19_886      # 1,193,182 Hz / 60 Hz = 19,886.37 ticks per Mac VBL (16.667 ms)
HW_TSC_TICKS_PER_VBL = 223_971  # 860.05 MHz / 64 / 60 Hz = 223,971.35 ticks per Mac VBL (16.667 ms)
HW_TSC_TICKS_PER_PS2 = 27_996   # ~480 Hz (2.08 ms) PS/2 i8042 polling pace (zero dropped bytes, low ISA overhead)

# Radeon M6 2D engine & ALi M5451 audio handoff telemetry placed by vaio_warm_loader.c
VAIO_RADEON_MMIO_PA_ADDR = 0x0001FF20
VAIO_RADEON_MC_FB_ADDR = 0x0001FF24
VAIO_AUDIO_BAR0_ADDR = 0x0001FF28      # ALi M5451 BAR0 I/O port (e.g. 0x1800; 0xFFFF=SW ring test; 0=off)
VAIO_AUDIO_RING_ADDR = 0x0001FF2C      # 4 KiB 8-bit unsigned mono DMA ring PA (0x00060000)
VAIO_EXTENT_TABLE_PA = 0x0001F000      # Validated D: drive NTFS extent table (magic 0x4D414345)

# JIT runtime state (+0x200..+0x23F)
OFF_JIT_CURSOR = 0x200
OFF_JIT_GEN = 0x204
OFF_JIT_BLOCKS = 0x208
OFF_JIT_HITS = 0x20C
OFF_JIT_MISSES = 0x210
OFF_JIT_FLUSHES = 0x214
OFF_JIT_IN_SYNC = 0x218

# PS/2 keyboard & mouse state (+0x300..+0x4BF)
OFF_MOUSE_X = 0x300
OFF_MOUSE_Y = 0x304
OFF_MOUSE_BTN = 0x308
OFF_MOUSE_PKT_IDX = 0x30C # 0..2 byte index in 3-byte PS/2 AUX pointing-stick packet
OFF_KBD_Q_HEAD = 0x310
OFF_KBD_Q_TAIL = 0x314
OFF_MOUSE_B0 = 0x318      # Saved PS/2 AUX packet byte 0 (buttons + sign bits)
OFF_MOUSE_B1 = 0x31C      # Saved PS/2 AUX packet byte 1 (dx)
OFF_KBD_Q_BUF = 0x320     # 64 x u32 Mac raw keycode ring buffer (+0x320..+0x41C)
OFF_PS2_E0 = 0x420        # 1 if previous PS/2 keyboard byte was 0xE0 extended prefix
OFF_KBD_MAP = 0x440       # 32 x u32 packed 128-byte PS/2 Set-1 -> Mac Plus raw keycode table

# PC PS/2 Set-1 scancode (0x00..0x7F) -> Macintosh Plus M0110A raw key-down byte `(vk << 1) | 1`.
# 0x00 = unmapped. Left Alt (0x38) -> Command (0x37 -> 0x6F), Left Ctrl (0x1D) -> Option (0x3A -> 0x75).
PS2_SET1_TO_MAC_RAW: dict[int, int] = {
    0x01: (0x35 << 1) | 1,  # Esc -> Escape (0x6B)
    0x02: (0x12 << 1) | 1,  # 1
    0x03: (0x13 << 1) | 1,  # 2
    0x04: (0x14 << 1) | 1,  # 3
    0x05: (0x15 << 1) | 1,  # 4
    0x06: (0x17 << 1) | 1,  # 5
    0x07: (0x16 << 1) | 1,  # 6
    0x08: (0x1A << 1) | 1,  # 7
    0x09: (0x1C << 1) | 1,  # 8
    0x0A: (0x19 << 1) | 1,  # 9
    0x0B: (0x1D << 1) | 1,  # 0
    0x0C: (0x1B << 1) | 1,  # -
    0x0D: (0x18 << 1) | 1,  # =
    0x0E: (0x33 << 1) | 1,  # Backspace
    0x0F: (0x30 << 1) | 1,  # Tab
    0x10: (0x0C << 1) | 1,  # Q
    0x11: (0x0D << 1) | 1,  # W
    0x12: (0x0E << 1) | 1,  # E
    0x13: (0x0F << 1) | 1,  # R
    0x14: (0x11 << 1) | 1,  # T
    0x15: (0x10 << 1) | 1,  # Y
    0x16: (0x20 << 1) | 1,  # U
    0x17: (0x22 << 1) | 1,  # I
    0x18: (0x1F << 1) | 1,  # O
    0x19: (0x23 << 1) | 1,  # P
    0x1A: (0x21 << 1) | 1,  # [
    0x1B: (0x1E << 1) | 1,  # ]
    0x1C: (0x24 << 1) | 1,  # Return (0x49)
    0x1D: (0x3A << 1) | 1,  # Left Ctrl -> Mac Option (0x75)
    0x1E: (0x00 << 1) | 1,  # A
    0x1F: (0x01 << 1) | 1,  # S
    0x20: (0x02 << 1) | 1,  # D
    0x21: (0x03 << 1) | 1,  # F
    0x22: (0x05 << 1) | 1,  # G
    0x23: (0x04 << 1) | 1,  # H
    0x24: (0x26 << 1) | 1,  # J
    0x25: (0x28 << 1) | 1,  # K
    0x26: (0x25 << 1) | 1,  # L
    0x27: (0x29 << 1) | 1,  # ;
    0x28: (0x27 << 1) | 1,  # '
    0x29: (0x32 << 1) | 1,  # `
    0x2A: (0x38 << 1) | 1,  # Left Shift (0x71)
    0x2B: (0x2A << 1) | 1,  # \
    0x2C: (0x06 << 1) | 1,  # Z
    0x2D: (0x07 << 1) | 1,  # X
    0x2E: (0x08 << 1) | 1,  # C
    0x2F: (0x09 << 1) | 1,  # V
    0x30: (0x0B << 1) | 1,  # B
    0x31: (0x2D << 1) | 1,  # N
    0x32: (0x2E << 1) | 1,  # M
    0x33: (0x2B << 1) | 1,  # ,
    0x34: (0x2F << 1) | 1,  # .
    0x35: (0x2C << 1) | 1,  # /
    0x36: (0x38 << 1) | 1,  # Right Shift (0x71)
    0x38: (0x37 << 1) | 1,  # Left Alt -> Mac Command (0x6F)
    0x39: (0x31 << 1) | 1,  # Space (0x63)
    0x3A: (0x39 << 1) | 1,  # Caps Lock (0x73)
}


def build_ps2_kbd_map_words() -> list[int]:
    """Pack the 128-byte PS/2 Set-1 -> Mac Plus raw keycode table into 32 u32 words."""
    tbl = bytearray(128)
    for sc, raw in PS2_SET1_TO_MAC_RAW.items():
        tbl[sc & 0x7F] = raw & 0x7F
    return [int.from_bytes(tbl[i : i + 4], "little") for i in range(0, 128, 4)]

# IDE 512-byte sector bounce buffer in CMS RAM (+0x1000..+0x11FF)
OFF_IDE_BUF = 0x1000


class M68kStage2Asm(RV32Asm):
    """TM5800 native assembler extending `RV32Asm` with 68000 / Mac Plus helpers."""

    def roli(self, d: int, x: int, sh: int, *, commit: bool | None = None) -> None:
        assert 0 <= sh <= 31
        self.alu1(_imm(0x0A3, d, x, sh), commit=commit)

    def st8_vga(self, addr_reg: int, val_reg: int, *, vga_sel: int = 25, commit: bool | None = None) -> None:
        # Uncached 8-bit physical store (#86a, d=25, k=1) — bypasses L1/L2 cache directly to SDRAM for PCI DMA!
        self.lsu((0x44 << 20) | ((vga_sel & 63) << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def in32_r0(self, port_reg: int, port4_reg: int, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 IN EAX, DX pair (0x0990c0..0x0990c8):
        # FENCE; op=0x50 d=r0 x=18 y=port k=3; op=0x58 d=r0 x=18 y=port+4 k=3
        self.mov(0, 63, commit=commit)
        self.fence(commit=commit)
        self.lsu((0x50 << 20) | (0 << 14) | (18 << 8) | ((port_reg & 63) << 2) | 3, commit=commit)
        self.lsu((0x58 << 20) | (0 << 14) | (18 << 8) | ((port4_reg & 63) << 2) | 3, commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)

    def ld8_phys(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Real TM5800 silicon LD.B (op=0x40, k=1) leaves upper 24 bits unzeroed!
        super().ld8_phys(d, addr_reg, commit=commit)
        self.andl(d, d, 0xFF, commit=commit)

    def ld16_phys(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Real TM5800 silicon LD.H (op=0x40, k=2) leaves upper 16 bits unzeroed!
        super().ld16_phys(d, addr_reg, commit=commit)
        self.andl(d, d, 0xFFFF, commit=commit)

    def rdcsr1_tsc_lo(self, d: int, *, commit: bool | None = None) -> None:
        # RDCSR1 d, 4e0:62 (exact CMS 4.3.0#7 0x0a5d10 TM5800 64-bit hardware TSC low 32 bits)
        self.alu1(0x4E003E03 | ((d & 63) << 14), commit=commit)

    def rdcsr1_tsc_hi(self, d: int, *, commit: bool | None = None) -> None:
        # RDCSR1 d, 4e0:63 (exact CMS 4.3.0#7 0x0a5d08/0x0a5d18 TM5800 64-bit hardware TSC high 32 bits)
        self.alu1(0x4E003F03 | ((d & 63) << 14), commit=commit)

    def emit_rd_hw_time(self, lo_reg: int, hi_reg: int, tmp_reg: int) -> None:
        """Tear-free TM5800 64-bit hardware TSC (860.05 MHz) >> 6 = 13,438,281 Hz (0 ISA I/O!)."""
        self.rdcsr1_tsc_hi(hi_reg)
        self.rdcsr1_tsc_lo(lo_reg)
        self.rdcsr1_tsc_hi(tmp_reg)
        self.cmpi(lo_reg, 0)
        lbl_neg = self.uid("hwtsc_neg")
        self.br_cc(CC_S, lbl_neg)
        self.mov(hi_reg, tmp_reg)
        self.label(lbl_neg)
        self.shri(lo_reg, lo_reg, 6)
        self.shli(tmp_reg, hi_reg, 26)
        self.or_(lo_reg, lo_reg, tmp_reg)
        self.shri(hi_reg, hi_reg, 6)

    def xori(self, d: int, x: int, imm8: int, *, commit: bool | None = None) -> None:
        assert x != R_TMP and -128 <= imm8 <= 127
        self.addi(R_TMP, 63, imm8, commit=commit)
        self.xor(d, x, R_TMP, commit=commit)

    def ld_st(self, dst: int, off: int) -> None:
        """Load 32-bit word from `STAGE2_STATE_BASE + off` (clobbers R_TMP)."""
        if -128 <= off <= 127:
            self.addi(R_TMP, R_STATE, off)
        else:
            self.addl(R_TMP, R_STATE, off)
        self.ld32_cms(dst, R_TMP)

    def st_st(self, off: int, val_reg: int) -> None:
        """Store 32-bit word to `STAGE2_STATE_BASE + off` (clobbers R_TMP)."""
        if -128 <= off <= 127:
            self.addi(R_TMP, R_STATE, off)
        else:
            self.addl(R_TMP, R_STATE, off)
        self.st32_cms(R_TMP, val_reg)

    def read_d(self, dst: int, idx_reg: int) -> None:
        """Load 68000 `D[idx_reg]` (0..7) into `dst` (clobbers R_TMP)."""
        self.shladd(R_TMP, idx_reg, R_STATE, 2)
        self.ld32_cms(dst, R_TMP)

    def write_d_full(self, idx_reg: int, val_reg: int) -> None:
        """Store full 32-bit `val_reg` into `D[idx_reg]` (clobbers R_TMP)."""
        self.shladd(R_TMP, idx_reg, R_STATE, 2)
        self.st32_cms(R_TMP, val_reg)

    def read_a(self, dst: int, idx_reg: int) -> None:
        """Load 68000 `A[idx_reg]` (0..7) into `dst` (clobbers R_TMP, R_TMP2)."""
        self.addi(R_TMP2, idx_reg, 8)
        self.shladd(R_TMP, R_TMP2, R_STATE, 2)
        self.ld32_cms(dst, R_TMP)

    def write_a(self, idx_reg: int, val_reg: int) -> None:
        """Store full 32-bit `val_reg` into `A[idx_reg]` (clobbers R_TMP, R_TMP2)."""
        self.addi(R_TMP2, idx_reg, 8)
        self.shladd(R_TMP, R_TMP2, R_STATE, 2)
        self.st32_cms(R_TMP, val_reg)

    def read_reg16(self, dst: int, idx0_15: int) -> None:
        """Load D0..D7 (0..7) or A0..A7 (8..15) into `dst` (clobbers R_TMP)."""
        self.shladd(R_TMP, idx0_15, R_STATE, 2)
        self.ld32_cms(dst, R_TMP)

    def write_reg16(self, idx0_15: int, val_reg: int) -> None:
        """Store D0..D7 (0..7) or A0..A7 (8..15) (clobbers R_TMP)."""
        self.shladd(R_TMP, idx0_15, R_STATE, 2)
        self.st32_cms(R_TMP, val_reg)

    def bswap16(self, dst: int, src: int) -> None:
        """Byte-swap low 16 bits of `src` -> zero-extended 16-bit `dst` (clobbers R_TMP, R_TMP2)."""
        self.andl(R_TMP, src, 0xFF)
        self.shli(R_TMP, R_TMP, 8)
        self.shri(R_TMP2, src, 8)
        self.andl(R_TMP2, R_TMP2, 0xFF)
        self.or_(dst, R_TMP, R_TMP2)

    def bswap32(self, dst: int, src: int) -> None:
        """Byte-swap 32-bit `src` -> `dst` using native `roli 16` (clobbers R_TMP, R_TMP2)."""
        self.andl(R_TMP, src, 0x00FF00FF)
        self.shli(R_TMP, R_TMP, 8)
        self.shri(R_TMP2, src, 8)
        self.andl(R_TMP2, R_TMP2, 0x00FF00FF)
        self.or_(dst, R_TMP, R_TMP2)
        self.roli(dst, dst, 16)

    def sext8(self, dst: int, src: int) -> None:
        self.alu0(sext8_alu0(dst, src))

    def sext16(self, dst: int, src: int) -> None:
        self.alu1(sext16_alu1(dst, src))

    def emit_com1_lit_str(self, text: str) -> None:
        """Emit inline calls to `com1_putc` for a short ASCII status string."""
        for ch in text:
            self.addi(R_A0, 63, ord(ch))
            self.call("com1_putc")

    def mtlr_early(self, y: int) -> None:
        """MTLR without the gap: `ret_after_mtlr` pads what the operations in between do not fill.  A branch out of
        the gap must not lead to a call or return in the next 5 molecules (else `mtlr_settle` first)."""
        TM5Asm.mtlr(self, y)
        self._mtlr_end = len(self.code)

    def ret_after_mtlr(self) -> None:
        """Return through the last `mtlr_early` (straight-line code; every molecule of this assembler has 8 bytes)."""
        while len(self.code) < self._mtlr_end + 8 * MTLR_RET_GAP:
            self.nop()
        self.ret()

    def mtlr_settle(self) -> None:
        """Before a call shortly after `mtlr_early`: which of the two writes of %link wins is not known (quirk 1.4)."""
        for _ in range(MTLR_RET_GAP):
            self.nop()

    def pop_lr_ret(self) -> None:
        self.pop(R_LR)
        self.mtlr(R_LR)
        self.ret()


def emit_io_helpers(a: M68kStage2Asm) -> None:
    """Emit COM1 serial, QEMU exit, IDE PIO LBA28, PS/2 i8042, and Mac FB blitter routines."""

    # --- com1_putc(R_A0 = byte) — leaf, preserves R_M0..R_M5 & R_T0..R_T5 ---
    # Clobbers R_V0..R_V3, R_TMP, R_TMP2. Honors CFG_FLAG_QUIET_COM1 and CFG_FLAG_VGA_TEXT_LOG.
    a.label("com1_putc")
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.testi(R_V0, CFG_FLAG_QUIET_COM1)
    a.br_cc(CC_NE, "com1_chk_vga")
    a.label("com1_wait")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "com1_wait")
    a.movl(R_TMP, 0x03F8)
    a.out8(R_TMP, R_A0)
    a.label("com1_chk_vga")
    a.testi(R_V0, CFG_FLAG_VGA_TEXT_LOG)
    a.br_cc(CC_E, "com1_ret")
    # Real-silicon 80x25 VGA text console @ 0x000B8000 (yellow-on-blue 0x1E00 | ch)
    a.andl(R_V1, R_A0, 0xFF)
    a.cmpi(R_V1, 0x0D)
    a.br_cc(CC_E, "com1_ret")
    a.ld_st(R_V2, OFF_VGA_POS)
    a.cmpi(R_V1, 0x0A)
    a.br_cc(CC_E, "com1_vga_nl")
    a.movl(R_TMP2, 0x000B8000)
    a.shladd(R_TMP, R_V2, R_TMP2, 1)
    a.orl(R_V1, R_V1, 0x1E00)
    a.label("com1_vga_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "com1_vga_sr8")
    a.st16_vga(R_TMP, R_V1, vga_sel=25)
    a.fence()
    a.addi(R_V2, R_V2, 1)
    a.cmpl(R_V2, 2000)
    a.br_cc(CC_B, "com1_vga_save")
    a.addi(R_V2, 63, 0)
    a.label("com1_vga_save")
    a.st_st(OFF_VGA_POS, R_V2)
    a.label("com1_ret")
    a.ret()

    a.label("com1_vga_nl")
    a.addi(R_V3, 63, 0)
    a.label("com1_vga_nl_row")
    a.addi(R_V3, R_V3, 80)
    a.cmp(R_V3, R_V2)
    a.br_cc(CC_BE, "com1_vga_nl_row")
    a.cmpl(R_V3, 2000)
    a.br_cc(CC_B, "com1_vga_nl_clr")
    a.addi(R_V3, 63, 0)
    a.label("com1_vga_nl_clr")
    a.st_st(OFF_VGA_POS, R_V3)
    a.movl(R_TMP2, 0x000B8000)
    a.shladd(R_TMP, R_V3, R_TMP2, 1)
    a.movl(R_V2, 0x1720)
    a.addi(R_V1, 63, 80)
    a.label("com1_vga_clr_loop")
    a.label("com1_vga_clr_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "com1_vga_clr_sr8")
    a.st16_vga(R_TMP, R_V2, vga_sel=25)
    a.fence()
    a.addi(R_TMP, R_TMP, 2)
    a.addi(R_V1, R_V1, -1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "com1_vga_clr_loop")
    a.ret()

    # --- com1_hex32(R_A0 = u32) — prints 8 hex chars to COM1 ---
    a.label("com1_hex32")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_A0)
    a.addi(R_M1, 63, 8)
    a.label("chx_loop")
    a.shri(R_A0, R_M0, 28)
    a.shli(R_M0, R_M0, 4)
    a.cmpi(R_A0, 10)
    a.br_cc(CC_B, "chx_dig")
    a.addi(R_A0, R_A0, 7)
    a.label("chx_dig")
    a.addi(R_A0, R_A0, ord("0"))
    a.call("com1_putc")
    a.addi(R_M1, R_M1, -1)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "chx_loop")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- qemu_exit(R_A0 = exit code) ---
    a.label("qemu_exit")
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.testi(R_V0, CFG_FLAG_NO_QEMU_EXIT)
    a.br_cc(CC_NE, "qemu_halt_spin")
    a.movl(R_TMP, 0x00F4)
    a.out8(R_TMP, R_A0)
    a.fence()
    a.label("qemu_halt_spin")
    a.br("qemu_halt_spin")

    # --- port_out8_sync(R_A0 = port, R_A1 = val) — real-silicon paced ISA out8 ---
    a.label("port_out8_sync")
    a.label("po8_wait")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "po8_wait")
    a.out8(R_A0, R_A1)
    a.nop()
    a.nop()
    a.alu1(0x72800003)                 # FLUSHB (real-silicon TM5800 I/O write ordering)
    a.fence()
    a.ret()

    # --- port_out16_sync(R_A0 = port, R_A2 = port+4, R_A1 = val) — real-silicon paced ISA out16 ---
    a.label("port_out16_sync")
    a.label("po16_wait")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "po16_wait")
    a.out16(R_A0, R_A2, R_A1)
    a.nop()
    a.nop()
    a.alu1(0x72800003)                 # FLUSHB
    a.fence()
    a.ret()

    # --- ide_wait_not_bsy() — waits for IDE 0x3F6 alt-status BSY (bit 7) == 0; clobbers r0, R_A2 ---
    # Builds with `a.IDE_HUNG` (a label) go there with the status in r0 after 2^24 reads (more than 16 s on the ISA
    # bus, a disk that spins up needs less); both then clobber R_TMP2 too.
    hung = getattr(a, "IDE_HUNG", None)

    def count_down() -> None:
        if hung:
            a.addi(R_TMP2, R_TMP2, -1)
            a.cmpi(R_TMP2, 0)
            a.br_cc(CC_E, hung)

    a.label("ide_wait_not_bsy")
    a.movl(R_A2, 0x03F6)
    if hung:
        a.movl(R_TMP2, 1 << 24)
    a.label("iwnb_loop")
    a.mov(0, 63)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(0, 0, 0xFF)
    count_down()
    a.testl(0, 0x80)
    a.br_cc(CC_NE, "iwnb_loop")
    a.ret()

    # --- ide_wait_drq() — waits for BSY==0 and DRQ (bit 3)==1 via 0x3F6; clobbers r0, R_A2 ---
    a.label("ide_wait_drq")
    a.movl(R_A2, 0x03F6)
    if hung:
        a.movl(R_TMP2, 1 << 24)
    a.label("iwd_loop")
    a.mov(0, 63)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(0, 0, 0xFF)
    count_down()
    a.testl(0, 0x80)
    a.br_cc(CC_NE, "iwd_loop")
    a.testi(0, 0x21)                   # ERR (0x01) or DF (0x20): stop spinning on drive error
    a.br_cc(CC_NE, "iwd_done")
    a.testi(0, 0x08)
    a.br_cc(CC_E, "iwd_loop")
    a.label("iwd_done")
    a.ret()

    # --- ide_flush_cache(R_M4 = drive_sel 0xE0/0xF0) — ATA FLUSH CACHE (0xE7) for Toshiba MK8026GAX ---
    a.label("ide_flush_cache")
    a.push_lr(R_LR)
    a.call("ide_wait_not_bsy")
    a.movl(R_A0, 0x01F6)
    a.mov(R_A1, R_M4)
    a.call("port_out8_sync")
    a.movl(R_A2, 0x03F6)
    for _ in range(4):
        a.in8_r0_r40()
    a.movl(R_A0, 0x01F7)
    a.movl(R_A1, 0xE7)
    a.call("port_out8_sync")
    a.call("ide_wait_not_bsy")
    a.pop_lr_ret()

    # --- extent_verify_table() -> R_V0 = total_sectors (0 if invalid/missing) ---
    # Verifies checksummed VaioExtentTable @ VAIO_EXTENT_TABLE_PA (0x0001F000).
    a.label("extent_verify_table")
    a.movl(R_V1, VAIO_EXTENT_TABLE_PA)
    a.ld32_phys(R_V2, R_V1)            # magic
    a.cmpl(R_V2, 0x4D414345)           # "MACE"
    a.br_cc(CC_NE, "evt_bad")
    a.addi(R_TMP, R_V1, 4)
    a.ld32_phys(R_V0, R_TMP)           # total_sectors
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "evt_bad")
    a.addi(R_TMP, R_V1, 8)
    a.ld32_phys(R_V3, R_TMP)           # num_extents
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "evt_bad")
    a.cmpl(R_V3, 256)
    a.br_cc(CC_A, "evt_bad")
    a.addi(R_TMP, R_V1, 12)
    a.ld32_phys(R_V4, R_TMP)           # expected xor_checksum
    a.xor(R_V5, R_V2, R_V0)
    a.xor(R_V5, R_V5, R_V3)
    a.addi(R_V1, R_V1, 16)             # extents[0]
    a.label("evt_lp")
    a.ld32_phys(R_V2, R_V1)            # start_lba
    a.xor(R_V5, R_V5, R_V2)
    a.addi(R_V1, R_V1, 4)
    a.ld32_phys(R_V2, R_V1)            # count
    a.xor(R_V5, R_V5, R_V2)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "evt_lp")
    a.cmp(R_V5, R_V4)
    a.br_cc(CC_E, "evt_ok")
    a.label("evt_bad")
    a.addi(R_V0, 63, 0)
    a.label("evt_ok")
    a.ret()

    # --- extent_translate_lba(R_A0 = file_lba) -> R_V0 = phys_lba (0xFFFFFFFF if out-of-bounds!) ---
    # Strictly confines ALL disk reads & writes to validated D:\dross\mac.dsk clusters!
    a.label("extent_translate_lba")
    a.movl(R_V1, VAIO_EXTENT_TABLE_PA)
    a.ld32_phys(R_V2, R_V1)
    a.cmpl(R_V2, 0x4D414345)
    a.br_cc(CC_NE, "etl_oob")
    a.addi(R_TMP, R_V1, 4)
    a.ld32_phys(R_V2, R_TMP)           # total_sectors
    a.cmp(R_A0, R_V2)
    a.br_cc(CC_AE, "etl_oob")
    a.addi(R_TMP, R_V1, 8)
    a.ld32_phys(R_V3, R_TMP)           # num_extents
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "etl_oob")
    a.cmpl(R_V3, 256)
    a.br_cc(CC_A, "etl_oob")
    a.mov(R_V4, R_A0)                  # remaining file_lba
    a.addi(R_V1, R_V1, 16)
    a.label("etl_lp")
    a.ld32_phys(R_V2, R_V1)            # ext.start_lba
    a.addi(R_TMP, R_V1, 4)
    a.ld32_phys(R_V5, R_TMP)           # ext.count
    a.cmp(R_V4, R_V5)
    a.br_cc(CC_B, "etl_hit")
    a.sub(R_V4, R_V4, R_V5)
    a.addi(R_V1, R_V1, 8)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "etl_lp")
    a.label("etl_oob")
    a.movl(R_V0, 0xFFFFFFFF)
    a.ret()
    a.label("etl_hit")
    a.add(R_V0, R_V2, R_V4)
    a.ret()

    # --- ide_rw_sector(R_A0 = lba, R_A1 = is_write (0=rd, 1=wr), R_M4 = drive_sel (0xE0/0xF0)) ---
    # Transfers 512 bytes between IDE and CMS RAM `R_STATE + OFF_IDE_BUF`.
    a.label("ide_rw_sector")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.mov(R_M0, R_A0)   # lba
    a.mov(R_M1, R_A1)   # is_write
    a.call("ide_wait_not_bsy")
    # Disable IDE IRQ (nIEN = 0x02 @ 0x3F6) & select Drive/Head 0x1F6
    a.movl(R_A0, 0x03F6)
    a.addi(R_A1, 63, 0x02)
    a.call("port_out8_sync")
    a.shri(R_A1, R_M0, 24)
    a.andi(R_A1, R_A1, 0x0F)
    a.or_(R_A1, R_A1, R_M4)
    a.movl(R_A0, 0x01F6)
    a.call("port_out8_sync")
    # 400 ns alt-status settle (4 x in8 0x3F6)
    a.movl(R_A2, 0x03F6)
    for _ in range(4):
        a.in8_r0_r40()
    # Sector count 0x1F2 = 1
    a.movl(R_A0, 0x01F2)
    a.addi(R_A1, 63, 1)
    a.call("port_out8_sync")
    # LBA low 0x1F3, mid 0x1F4, high 0x1F5
    a.movl(R_A0, 0x01F3)
    a.andl(R_A1, R_M0, 0xFF)
    a.call("port_out8_sync")
    a.movl(R_A0, 0x01F4)
    a.shri(R_A1, R_M0, 8)
    a.andl(R_A1, R_A1, 0xFF)
    a.call("port_out8_sync")
    a.movl(R_A0, 0x01F5)
    a.shri(R_A1, R_M0, 16)
    a.andl(R_A1, R_A1, 0xFF)
    a.call("port_out8_sync")
    # Command 0x1F7: 0x20 READ SECTORS or 0x30 WRITE SECTORS
    a.movl(R_A0, 0x01F7)
    a.addi(R_A1, 63, 0x20)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_E, "ide_send_cmd")
    a.addi(R_A1, 63, 0x30)
    a.label("ide_send_cmd")
    a.call("port_out8_sync")
    # ATA-6 mandatory 400 ns settle after command write so real HDD asserts BSY before polling!
    a.movl(R_A2, 0x03F6)
    for _ in range(4):
        a.in8_r0_r40()
        a.nop()
        a.nop()
    a.call("ide_wait_drq")

    # Transfer 128 x 32-bit words (256 x 16-bit PIO) between 0x1F0 and R_STATE + OFF_IDE_BUF
    a.addl(R_M2, R_STATE, OFF_IDE_BUF)
    a.movl(R_M3, 128)
    a.movl(R_A0, 0x01F0)
    a.movl(R_A2, 0x01F4)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "ide_wr_loop")

    a.label("ide_rd_loop")
    a.in16_r0(R_A0, R_A2)
    a.andl(R_V0, 0, 0xFFFF)
    a.in16_r0(R_A0, R_A2)
    a.shli(R_V1, 0, 16)
    a.or_(R_V0, R_V0, R_V1)
    a.st32_cms(R_M2, R_V0)
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M3, R_M3, -1)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_NE, "ide_rd_loop")
    a.movl(R_A2, 0x01F7)               # Clear drive status latch after PIO read
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.call("ide_wait_not_bsy")
    a.br("ide_done")

    a.label("ide_wr_loop")
    a.ld32_cms(R_V0, R_M2)
    a.andl(R_A1, R_V0, 0xFFFF)
    a.call("port_out16_sync")
    a.shri(R_A1, R_V0, 16)
    a.call("port_out16_sync")
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M3, R_M3, -1)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_NE, "ide_wr_loop")
    a.movl(R_A2, 0x01F7)               # Clear drive status latch after PIO write
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.call("ide_wait_not_bsy")

    a.label("ide_done")
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- mac_fb_blit() — copy 1-bit Mac FB to FB_SHADOW_BASE and optional VGA/VBE ---
    a.label("mac_fb_blit")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    # Determine source Mac FB address (use OFF_FB_MAC_ADDR; alt if page2==0 and default 512x342)
    a.ld_st(R_M0, OFF_FB_MAC_ADDR)
    a.add(R_M0, R_RAM, R_M0)           # src_pa in guest DRAM
    a.ld_st(R_M2, OFF_FB_ROWBYTES)
    a.ld_st(R_M3, OFF_FB_HEIGHT)

    # Mode 3 (VAIO Radeon M6 linear 32bpp diff-blit) & Mode 4 (Radeon M6 2D HOST_DATA mono expand):
    # both maintain FB_SHADOW_BASE directly!
    a.ld_st(R_V1, OFF_VGA_MODE)
    a.cmpi(R_V1, 3)
    a.br_cc(CC_E, "fb_vaio_radeon_32bpp")
    a.cmpi(R_V1, 4)
    a.br_cc(CC_E, "fb_vaio_radeon_2d")

    # Always copy raw 1-bit Mac framebuffer to FB_SHADOW_BASE (fast 32-bit word copy!)
    a.movl(R_M1, FB_SHADOW_BASE)
    a.mov(R_M4, R_M3)                  # rows
    a.mov(R_V4, R_M0)
    a.label("fb_sh_row")
    a.shri(R_M5, R_M2, 2)              # words per row
    a.label("fb_sh_w")
    a.ld32_phys(R_V0, R_V4)
    a.st32_guest(R_M1, R_V0)
    a.addi(R_V4, R_V4, 4)
    a.addi(R_M1, R_M1, 4)
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fb_sh_w")
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "fb_sh_row")

    # Check OFF_VGA_MODE: 0=shadow only, 1=VGA Mode 11h, 2=QEMU VBE 32bpp banked
    a.ld_st(R_V1, OFF_VGA_MODE)
    a.cmpi(R_V1, 1)
    a.br_cc(CC_E, "fb_vga_mode11")
    a.cmpi(R_V1, 2)
    a.br_cc(CC_E, "fb_vbe_32bpp")
    a.br("fb_blit_done")

    # Mode 1: VGA Mode 11h (640x480x1bpp @ 0xA0000, stride 80B, centered at x=64, y=69; invert 0=white->1)
    a.label("fb_vga_mode11")
    a.movl(R_M1, VGA_MODE11_BASE + 69 * 80 + 8)
    a.mov(R_V4, R_M0)
    a.mov(R_M4, R_M3)
    a.label("fb11_row")
    a.shri(R_M5, R_M2, 2)              # 16 dwords per 512px row
    a.label("fb11_w")
    a.ld32_phys(R_V0, R_V4)
    a.movl(R_V2, 0xFFFFFFFF)
    a.xor(R_V0, R_V0, R_V2)            # Mac 0=white -> VGA 1=white!
    a.st32_vga(R_M1, R_V0, vga_sel=25)
    a.addi(R_V4, R_V4, 4)
    a.addi(R_M1, R_M1, 4)
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fb11_w")
    a.sub(R_V2, R_M2, R_M2)
    a.movl(R_V2, 80)
    a.sub(R_V2, R_V2, R_M2)
    a.add(R_M1, R_M1, R_V2)            # advance to next 80B VGA row
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "fb11_row")
    a.fence()
    a.br("fb_blit_done")

    # Mode 2: Bochs VBE 32bpp Banked Framebuffer @ 0xA0000..0xAFFFF (works for 512x342 AND 1280x600!)
    # Optimized: 1 byte = 8 pixels = 32 bytes (never crosses a 64 KiB bank boundary mid-byte!),
    # so bank check + white constant 0x00FFFFFF are hoisted out of the inner pixel loop!
    a.label("fb_vbe_32bpp")
    a.movl(R_M1, 0)                    # R_M1 = linear byte offset in VBE VRAM (0 .. W*H*4-4)
    a.movl(R_F0, 0xFFFFFFFF)           # R_F0 = current active 64 KiB bank (-1 = unset)
    a.movl(R_V5, 0x00FFFFFF)           # hoisted white RGB constant
    a.mov(R_V4, R_M0)                  # src 1-bit Mac FB byte ptr
    a.mov(R_M4, R_M3)                  # row counter
    a.label("fb32_row")
    a.mov(R_M5, R_M2)                  # bytes per row (64 for 512px, 160 for 1280px)
    a.label("fb32_byte")
    # Bank check ONCE per 8 pixels (32 bytes)!
    a.shri(R_F1, R_M1, 16)
    a.cmp(R_F1, R_F0)
    a.br_cc(CC_E, "fb32_bank_ok")
    a.mov(R_F0, R_F1)
    a.movl(R_A0, 0x01CE)
    a.movl(R_A2, 0x01D2)
    a.addi(R_V1, 63, 5)                # VBE_DISPI_INDEX_BANK = 5
    a.out16(R_A0, R_A2, R_V1)
    a.movl(R_A0, 0x01CF)
    a.movl(R_A2, 0x01D3)
    a.out16(R_A0, R_A2, R_F0)
    a.fence()
    a.label("fb32_bank_ok")
    a.ld8_phys(R_V0, R_V4)
    a.andl(R_V3, R_M1, 0xFFFF)
    a.addl(R_V3, R_V3, VGA_MODE11_BASE)
    a.addi(R_V2, 63, 8)                # 8 pixels per byte, MSB first
    a.label("fb32_bit")
    a.mov(R_V1, R_V5)                  # white (0x00FFFFFF)
    a.testl(R_V0, 0x80)
    a.br_cc(CC_E, "fb32_white")
    a.addi(R_V1, 63, 0)                # black (0x00000000)
    a.label("fb32_white")
    a.st32_vga(R_V3, R_V1, vga_sel=25)
    a.shli(R_V0, R_V0, 1)
    a.addi(R_V3, R_V3, 4)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "fb32_bit")
    a.addi(R_M1, R_M1, 32)
    a.addi(R_V4, R_V4, 1)
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fb32_byte")
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "fb32_row")
    a.fence()
    a.br("fb_blit_done")

    # Mode 3: Real Sony VAIO ATI Mobility Radeon M6 32bpp Linear Framebuffer @ OFF_FB_PHYS (0xF0000000)
    # 32-pixel word-level dirty diff-blit against FB_SHADOW_BASE: static regions emit ZERO PCI writes!
    a.label("fb_vaio_radeon_32bpp")
    a.ld_st(R_M1, OFF_FB_PHYS)         # dst PCI VRAM linear ptr (e.g. 0xF0000000)
    a.ld_st(R_F0, OFF_FB_STRIDE)
    a.shli(R_V0, R_M2, 5)              # active row bytes in 32bpp = rowBytes * 32
    a.sub(R_F0, R_F0, R_V0)            # R_F0 = per-row stride pad
    a.movl(R_F1, FB_SHADOW_BASE)       # R_F1 = 1-bit shadow ptr
    a.ld_st(R_F2, OFF_FB_INIT)         # R_F2 = 0 on first frame (force full blit), 1 thereafter (diff-blit)
    a.movl(R_V5, 0x00FFFFFF)           # white pixel XRGB8888 (Mac 0=white, 1=black)
    a.mov(R_V4, R_M0)                  # src 1-bit Mac FB ptr (4-byte aligned)
    a.mov(R_M4, R_M3)                  # row counter
    a.label("fbr_row")
    a.shri(R_M5, R_M2, 2)              # 32-bit words per row (16 for 512px, 40 for 1280px)
    a.label("fbr_word")
    a.ld32_phys(R_V0, R_V4)            # new 32 pixels (4 Mac FB bytes)
    a.cmpi(R_F2, 0)
    a.br_cc(CC_E, "fbr_dirty")         # first frame -> always blit
    a.ld32_phys(R_V3, R_F1)            # previous 32 pixels from shadow
    a.cmp(R_V0, R_V3)
    a.br_cc(CC_NE, "fbr_dirty")
    # Clean 32-pixel word: advance pointers without a single PCI write!
    a.addl(R_M1, R_M1, 128)
    a.br("fbr_next_word")
    a.label("fbr_dirty")
    a.st32_guest(R_F1, R_V0)           # update 1-bit shadow
    a.bswap32(R_V0, R_V0)              # MSB (bit 31) = leftmost Mac pixel!
    a.addi(R_V2, 63, 32)               # 32 pixels per word
    a.label("fbr_bit")
    a.mov(R_V1, R_V5)                  # white (0x00FFFFFF)
    a.cmpi(R_V0, 0)                    # bit 31 set => signed < 0 => black pixel!
    a.br_cc(CC_GE, "fbr_white")
    a.addi(R_V1, 63, 0)                # black (0x00000000)
    a.label("fbr_white")
    a.label("fbr_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "fbr_sr8")
    a.st32_vga(R_M1, R_V1, vga_sel=25)
    a.shli(R_V0, R_V0, 1)
    a.addi(R_M1, R_M1, 4)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "fbr_bit")
    a.label("fbr_next_word")
    a.addi(R_V4, R_V4, 4)
    a.addi(R_F1, R_F1, 4)
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fbr_word")
    a.add(R_M1, R_M1, R_F0)
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "fbr_row")
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_FB_INIT, R_V0)
    a.fence()
    a.br("fb_blit_done")

    # Mode 4: Real Sony VAIO ATI Mobility Radeon M6 2D Engine HOST_DATA Mono->32bpp Color Expansion!
    # 32x less PCI bandwidth than CPU pixel expansion: writes 1 raw 32-pixel Mac FB dword per 32 pixels
    # into HOST_DATA0 (0x17C0) / HOST_DATA_LAST (0x17E0) over only the dirty scanline band [y_min..y_max]!
    # Falls back transparently to fb_vaio_radeon_32bpp if Radeon MMIO PA (0x0001FF20) is 0.
    a.label("fb_vaio_radeon_2d")
    a.movl(R_TMP, VAIO_RADEON_MMIO_PA_ADDR)
    a.ld32_phys(R_F0, R_TMP)           # R_F0 = Radeon M6 MMIO BAR2 PA (e.g. 0xE8000000)
    a.cmpi(R_F0, 0)
    a.br_cc(CC_E, "fb_vaio_radeon_32bpp")
    a.movl(R_TMP, VAIO_RADEON_MC_FB_ADDR)
    a.ld32_phys(R_F1, R_TMP)           # R_F1 = MC_FB_LOCATION base (e.g. 0xF0000000)
    a.cmpi(R_F1, 0)
    a.br_cc(CC_E, "fb_vaio_radeon_32bpp")
    a.ld_st(R_V0, OFF_FB_WIDTH)
    a.movl(R_V1, 1280)                 # 2D engine path targets fullscreen 1280x600; centered 512x342 uses 32bpp diff-blit
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "fb_vaio_radeon_32bpp")

    # Pass 1: Scan all rows against FB_SHADOW_BASE -> update shadow & find tight dirty rect [x_min..x_max] x [y_min..y_max]
    a.movl(R_V0, 0xFFFF)
    a.st_st(OFF_FB_XMIN, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_FB_XMAX, R_V0)
    a.ld_st(R_F2, OFF_FB_INIT)         # 0 on first frame (force full [0..w-1] x [0..h-1])
    a.movl(R_F3, 0xFFFFFFFF)           # R_F3 = y_min (-1 = none)
    a.movl(R_V5, 0)                    # R_V5 = y_max
    a.mov(R_V4, R_M0)                  # src ptr
    a.movl(R_M1, FB_SHADOW_BASE)       # shadow ptr
    a.addi(R_M4, 63, 0)                # y = 0 .. height-1
    a.shri(R_V1, R_M2, 2)              # R_V1 = words per row (40 for 1280px)
    a.label("r2d_scan_row")
    a.cmp(R_M4, R_M3)
    a.br_cc(CC_AE, "r2d_scan_done")
    a.addi(R_M5, 63, 0)                # dw_idx = 0 .. R_V1 - 1
    a.addi(R_V2, 63, 0)                # row_dirty = 0
    a.label("r2d_scan_w")
    a.ld32_phys(R_V0, R_V4)
    a.ld32_phys(R_V3, R_M1)
    a.cmpi(R_F2, 0)
    a.br_cc(CC_E, "r2d_scan_dirty")    # first frame forces every dword dirty
    a.cmp(R_V0, R_V3)
    a.br_cc(CC_E, "r2d_scan_wnxt")
    a.label("r2d_scan_dirty")
    a.st32_guest(R_M1, R_V0)
    a.addi(R_V2, 63, 1)
    a.ld_st(R_TMP, OFF_FB_XMIN)
    a.cmp(R_M5, R_TMP)
    a.br_cc(CC_AE, "r2d_scan_xmax")
    a.st_st(OFF_FB_XMIN, R_M5)
    a.label("r2d_scan_xmax")
    a.ld_st(R_TMP, OFF_FB_XMAX)
    a.cmp(R_M5, R_TMP)
    a.br_cc(CC_BE, "r2d_scan_wnxt")
    a.st_st(OFF_FB_XMAX, R_M5)
    a.label("r2d_scan_wnxt")
    a.addi(R_V4, R_V4, 4)
    a.addi(R_M1, R_M1, 4)
    a.addi(R_M5, R_M5, 1)
    a.cmp(R_M5, R_V1)
    a.br_cc(CC_B, "r2d_scan_w")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "r2d_scan_rnxt")
    a.cmpi(R_F3, 0)
    a.br_cc(CC_GE, "r2d_scan_ymax")
    a.mov(R_F3, R_M4)                  # y_min = y
    a.label("r2d_scan_ymax")
    a.mov(R_V5, R_M4)                  # y_max = y
    a.label("r2d_scan_rnxt")
    a.addi(R_M4, R_M4, 1)
    a.br("r2d_scan_row")

    a.label("r2d_scan_done")
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_FB_INIT, R_V0)
    a.cmpi(R_F3, 0)
    a.br_cc(CC_L, "fb_blit_done")      # zero dirty rows -> 0 MMIO writes!

    # Wait for RBBM_STATUS (mmio + 0x0E40) FIFO >= 10 entries before programming 2D blit
    a.addl(R_M1, R_F0, 0x0E40)
    a.label("r2d_fifo_hdr")
    a.ld32_mmio(R_V0, R_M1)
    a.andi(R_V0, R_V0, 0x7F)
    a.cmpi(R_V0, 10)
    a.br_cc(CC_B, "r2d_fifo_hdr")

    # Compute DST_PITCH_OFFSET = ((stride >> 6) << 22) | (mc_fb_base >> 10)
    a.ld_st(R_V0, OFF_FB_STRIDE)
    a.shri(R_V0, R_V0, 6)              # pitch / 64
    a.shli(R_V0, R_V0, 22)
    a.shri(R_V1, R_F1, 10)             # mc_fb_base >> 10
    a.or_(R_V2, R_V0, R_V1)            # R_V2 = DST_PITCH_OFFSET

    # Helper macro inline: real-silicon sr8 + st32_vga + nop;nop + FLUSHB + FENCE MMIO write
    def _r2d_w(off: int, val_reg: int) -> None:
        lbl = a.uid("r2dw")
        a.addl(R_TMP, R_F0, off)
        a.label(lbl)
        a.rdcsr_sr8(R_TMP2)
        a.testi(R_TMP2, 8)
        a.br_cc(CC_E, lbl)
        a.st32_vga(R_TMP, val_reg, vga_sel=25)
        a.nop()
        a.nop()
        a.alu1(0x72800003)             # FLUSHB (prevents TM5800 uncached MMIO write drops/reordering)
        a.fence()

    # Program R100 2D engine HOST_DATA 1-bit mono -> 32bpp XRGB8888 expansion over tight dirty rect!
    a.movl(R_V0, 0x33CC06F2)           # GMC_DST_PITCH_OFFSET_CNTL|BRUSH_NONE|32BPP|MONO_FG_BG|SRCCOPY|HOST_DATA|CLR_CMP_DIS|AUX_CLIP_CLR
    _r2d_w(0x146C, R_V0)               # DP_GUI_MASTER_CNTL
    a.addi(R_V0, 63, 0)                # Mac bit 1 = BLACK (0x00000000)
    _r2d_w(0x15D8, R_V0)               # DP_SRC_FRGD_CLR
    a.movl(R_V0, 0x00FFFFFF)           # Mac bit 0 = WHITE (0x00FFFFFF)
    _r2d_w(0x15DC, R_V0)               # DP_SRC_BKGD_CLR
    a.addi(R_V0, 63, 3)                # DST_X_LEFT_TO_RIGHT | DST_Y_TOP_TO_BOTTOM
    _r2d_w(0x16C0, R_V0)               # DP_CNTL
    _r2d_w(0x142C, R_V2)               # DST_PITCH_OFFSET

    # Tight 32-pixel-aligned dirty rect:
    #   DST_Y_X = (y_min << 16) | (x_min_dw << 5)
    #   DST_HEIGHT_WIDTH = (dirty_h << 16) | (dirty_dw << 5)
    a.ld_st(R_V3, OFF_FB_XMIN)         # R_V3 = x_min_dw
    a.ld_st(R_V4, OFF_FB_XMAX)         # R_V4 = x_max_dw
    a.sub(R_V4, R_V4, R_V3)
    a.addi(R_V4, R_V4, 1)              # R_V4 = dirty_dw (1..40)
    a.st_st(OFF_FB_XMAX, R_V4)         # save dirty_dw for inner row loop
    a.shli(R_V0, R_F3, 16)
    a.shli(R_V1, R_V3, 5)              # x_min_px = x_min_dw * 32
    a.or_(R_V0, R_V0, R_V1)
    _r2d_w(0x1438, R_V0)               # DST_Y_X
    a.sub(R_V5, R_V5, R_F3)
    a.addi(R_V5, R_V5, 1)              # R_V5 = dirty_h (rows remaining)
    a.shli(R_V2, R_V5, 16)
    a.shli(R_V0, R_V4, 5)              # dirty_w_px = dirty_dw * 32
    a.or_(R_V2, R_V2, R_V0)
    _r2d_w(0x143C, R_V2)               # DST_HEIGHT_WIDTH (starts HOST_DATA blit!)

    # Compute first row start = R_M0 + y_min * R_M2 + (x_min_dw << 2)
    a.mov(R_V4, R_M0)
    a.shladd(R_V4, R_V3, R_V4, 2)      # + x_min_dw * 4
    a.mov(R_V0, R_F3)
    a.label("r2d_ymul")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "r2d_ymul_done")
    a.add(R_V4, R_V4, R_M2)
    a.addi(R_V0, R_V0, -1)
    a.br("r2d_ymul")
    a.label("r2d_ymul_done")

    # Stream dirty_h rows x dirty_dw dwords across HOST_DATA0..HOST_DATA7 (0x17C0..0x17DC),
    # with final dword -> HOST_DATA_LAST (0x17E0) and real-silicon sr8 + FLUSHB + FENCE per dword!
    a.addl(R_F2, R_F0, 0x17C0)         # R_F2 = HOST_DATA0
    a.addi(R_M5, 63, 0)                # FIFO credits remaining
    a.addi(R_V3, 63, 0)                # alias offset 0,4,8,12,16,20,24,28
    a.label("r2d_row_lp")
    a.cmpi(R_V5, 0)
    a.br_cc(CC_E, "r2d_flush")
    a.ld_st(R_M4, OFF_FB_XMAX)         # R_M4 = dirty_dw for this row
    a.mov(R_V2, R_V4)                  # R_V2 = dword ptr inside this row
    a.add(R_V4, R_V4, R_M2)            # advance R_V4 to next row
    a.label("r2d_stream")
    a.cmpi(R_M5, 0)
    a.br_cc(CC_G, "r2d_fifo_ok")
    a.label("r2d_fifo_wait")
    a.ld32_mmio(R_M5, R_M1)            # RBBM_STATUS
    a.andi(R_M5, R_M5, 0x7F)
    a.cmpi(R_M5, 18)
    a.br_cc(CC_B, "r2d_fifo_wait")
    a.addi(R_M5, R_M5, -2)             # keep 2-slot safety margin
    a.label("r2d_fifo_ok")
    a.ld32_phys(R_V0, R_V2)
    a.addi(R_V2, R_V2, 4)
    a.addi(R_M4, R_M4, -1)
    a.addi(R_M5, R_M5, -1)
    a.add(R_TMP, R_F2, R_V3)           # HOST_DATA0..HOST_DATA7
    a.addi(R_V3, R_V3, 4)
    a.andi(R_V3, R_V3, 0x1C)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "r2d_sr8")
    a.cmpi(R_V5, 1)
    a.br_cc(CC_NE, "r2d_sr8")
    a.addl(R_TMP, R_F0, 0x17E0)        # final dword of rect -> HOST_DATA_LAST!
    a.label("r2d_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "r2d_sr8")
    a.st32_vga(R_TMP, R_V0, vga_sel=25)
    a.nop()
    a.nop()
    a.alu1(0x72800003)                 # FLUSHB (guarantees 0 dropped/merged dwords on real TM5800!)
    a.fence()
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "r2d_stream")
    a.addi(R_V5, R_V5, -1)
    a.br("r2d_row_lp")

    a.label("r2d_flush")
    # Ensure FIFO has room before flushing 2D destination cache (DSTCACHE_CTLSTAT 0x1714 = RB2D_DC_FLUSH_ALL 0xF)
    a.label("r2d_fifo_end")
    a.ld32_mmio(R_V0, R_M1)
    a.andi(R_V0, R_V0, 0x7F)
    a.cmpi(R_V0, 2)
    a.br_cc(CC_B, "r2d_fifo_end")
    a.addi(R_V0, 63, 0x0F)
    _r2d_w(0x1714, R_V0)
    a.fence()

    a.label("fb_blit_done")
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- mac_audio_vbl() — stream 370 Mac Plus 22.25 kHz 8-bit unsigned PCM samples into ALi M5451 DMA ring ---
    # Reads active SoundBase ($0266), applies VIA_ORB bit 7 mute + VIA_ORA[2:0] 3-bit volume,
    # syncs write cursor ahead of live M5451 Ch 0 CSO (BAR0+0xE2), and writes 370 samples + FENCE.
    a.label("mac_audio_vbl")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "maud_quick_ret")
    a.movl(R_TMP, VAIO_AUDIO_BAR0_ADDR)
    a.ld32_phys(R_V0, R_TMP)           # R_V0 = BAR0 (0 = disabled, 0xFFFF = QEMU SW ring test)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "maud_quick_ret")
    a.movl(R_TMP, VAIO_AUDIO_RING_ADDR)
    a.ld32_phys(R_V1, R_TMP)           # R_V1 = ring PA (0x00060000)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "maud_quick_ret")

    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    a.mov(R_M0, R_V0)                  # R_M0 = BAR0
    a.mov(R_M1, R_V1)                  # R_M1 = ring PA

    # Read Mac Plus SoundBase ($0266, 32-bit big-endian pointer in Mac RAM)
    a.movl(R_A0, 0x0266)
    a.call("mem_r32")
    a.andl(R_M2, R_V0, 0x00FFFFFF)     # R_M2 = SoundBase (expect 0x003FFD00)
    a.addi(R_M3, 63, 0)                # R_M3 = effective volume (0 = mute, 1..8 = scale)
    a.cmpl(R_M2, 0x00010000)
    a.br_cc(CC_B, "maud_vol_done")
    a.cmpl(R_M2, 0x003FFD02)
    a.br_cc(CC_A, "maud_vol_done")
    a.ld_st(R_V0, OFF_VIA_ORB)
    a.testl(R_V0, 0x80)                # VIA_ORB bit 7 == 1 -> Sound Disabled!
    a.br_cc(CC_NE, "maud_vol_done")
    a.ld_st(R_V0, OFF_VIA_ORA)
    a.andi(R_V0, R_V0, 7)              # VIA_ORA[2:0] = 0..7 volume
    a.addi(R_M3, R_V0, 1)              # R_M3 = 1..8 (8 = full scale)
    a.label("maud_vol_done")

    # Sync OFF_AUDIO_WPOS (0..4095) ahead of ALi M5451 Ch 0 CSO playhead
    a.ld_st(R_M4, OFF_AUDIO_WPOS)
    a.andl(R_M4, R_M4, 0x0FFF)
    a.cmpl(R_M0, 0xFFFF)               # QEMU SW ring test skips hardware BAR0 I/O
    a.br_cc(CC_E, "maud_copy_init")
    # Select Ch 0 (BAR0+0xA0 = 0), read dword-aligned CSO_ALPHA_FMS (BAR0+0xE0) -> CSO = (r0 >> 16) & 0x0FFF
    a.addl(R_A0, R_M0, 0xA0)
    a.addi(R_A1, 63, 0)
    a.call("port_out8_sync")
    a.addl(R_A0, R_M0, 0xE0)
    a.addl(R_A2, R_M0, 0xE4)
    a.in32_r0(R_A0, R_A2)
    a.shri(R_V0, 0, 16)
    a.andl(R_V0, R_V0, 0x0FFF)         # R_V0 = live CSO (0..4095)
    a.sub(R_V1, R_M4, R_V0)
    a.andl(R_V1, R_V1, 0x0FFF)         # R_V1 = current lead in frames
    a.cmpl(R_V1, 185)                  # < 8.3 ms lead -> underrun/startup, resync!
    a.br_cc(CC_B, "maud_resync")
    a.cmpl(R_V1, 2048)                 # > 92 ms lead -> overrun/wrap, resync!
    a.br_cc(CC_BE, "maud_copy_init")
    a.label("maud_resync")
    # Clear the 740-sample (~33 ms) gap [CSO .. CSO+740) with clean 0x80 silence (uncached #86a -> SDRAM!)
    a.mov(R_V2, R_V0)
    a.movl(R_V3, 740)
    a.movl(R_V4, 0x80)
    a.label("maud_clr_gap")
    a.add(R_TMP, R_M1, R_V2)
    a.label("maud_cg_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "maud_cg_sr8")
    a.st8_vga(R_TMP, R_V4, vga_sel=25)
    a.addi(R_V2, R_V2, 1)
    a.andl(R_V2, R_V2, 0x0FFF)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "maud_clr_gap")
    a.alu1(0x72800003)                 # FLUSHB
    a.fence()
    a.addl(R_M4, R_V0, 740)            # 2-VBL (~33 ms) smooth jitter lead ahead of CSO
    a.andl(R_M4, R_M4, 0x0FFF)

    a.label("maud_copy_init")
    # Flat-DC silence gate: if VIA sound is enabled (R_M3 != 0), scan the 370 even bytes at SoundBase;
    # if (max - min) <= 1 (flat DC / idle buffer), output pure 0x80 silence (zero hum/pops!).
    a.add(R_M2, R_RAM, R_M2)           # physical pointer to Mac SoundBase
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "maud_copy_go")
    a.mov(R_V3, R_M2)
    a.movl(R_V1, 255)                  # min
    a.addi(R_V2, 63, 0)                # max
    a.movl(R_M5, 370)
    a.label("maud_dc_scan")
    a.ld8_phys(R_V0, R_V3)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_AE, "maud_dc_max")
    a.mov(R_V1, R_V0)
    a.label("maud_dc_max")
    a.cmp(R_V0, R_V2)
    a.br_cc(CC_BE, "maud_dc_nxt")
    a.mov(R_V2, R_V0)
    a.label("maud_dc_nxt")
    a.addi(R_V3, R_V3, 2)
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "maud_dc_scan")
    a.sub(R_V2, R_V2, R_V1)
    a.cmpi(R_V2, 1)
    a.br_cc(CC_A, "maud_copy_go")
    a.addi(R_M3, 63, 0)                # flat DC -> treat as muted silence (0x80)!

    a.label("maud_copy_go")
    # Copy 370 even bytes from R_M2 (stride +2) into ring R_M1 + R_M4 (mod 4096)
    a.movl(R_M5, 370)
    a.label("maud_loop")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_NE, "maud_sample")
    a.movl(R_V0, 0x80)                 # muted -> unsigned silence 0x80
    a.br("maud_store")
    a.label("maud_sample")
    a.ld8_phys(R_V0, R_M2)             # unsigned 8-bit Mac PCM sample (0..255)
    a.cmpi(R_M3, 8)                    # max volume (7+1=8) -> pass through untouched!
    a.br_cc(CC_E, "maud_store")
    # Scale centered sample: ((sample - 128) * vol_1_to_7) >> 3 + 128
    a.addl(R_V1, R_V0, (-128) & MASK32)
    a.addi(R_V2, 63, 0)                # accumulator
    a.testi(R_M3, 1)
    a.br_cc(CC_E, "maud_v2")
    a.add(R_V2, R_V2, R_V1)
    a.label("maud_v2")
    a.shli(R_V1, R_V1, 1)
    a.testi(R_M3, 2)
    a.br_cc(CC_E, "maud_v4")
    a.add(R_V2, R_V2, R_V1)
    a.label("maud_v4")
    a.shli(R_V1, R_V1, 1)
    a.testi(R_M3, 4)
    a.br_cc(CC_E, "maud_vfin")
    a.add(R_V2, R_V2, R_V1)
    a.label("maud_vfin")
    a.srai(R_V2, R_V2, 3)
    a.addl(R_V0, R_V2, 128)
    a.andl(R_V0, R_V0, 0xFF)
    a.label("maud_store")
    a.add(R_TMP, R_M1, R_M4)
    a.label("maud_st_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "maud_st_sr8")
    a.st8_vga(R_TMP, R_V0, vga_sel=25) # uncached #86a write -> immediately visible to M5451 PCI DMA!
    a.addi(R_M2, R_M2, 2)              # Mac Plus sound buffer uses even bytes!
    a.addi(R_M4, R_M4, 1)
    a.andl(R_M4, R_M4, 0x0FFF)
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "maud_loop")

    a.st_st(OFF_AUDIO_WPOS, R_M4)
    # Pad 740 bytes (~33 ms) of trailing 0x80 silence right after WPOS (without advancing WPOS!)
    # so any HDD/blit stall plays clean silence instead of looping stale audio from 184 ms ago!
    a.mov(R_V2, R_M4)
    a.movl(R_V3, 740)
    a.movl(R_V4, 0x80)
    a.label("maud_pad_sil")
    a.add(R_TMP, R_M1, R_V2)
    a.label("maud_ps_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "maud_ps_sr8")
    a.st8_vga(R_TMP, R_V4, vga_sel=25)
    a.addi(R_V2, R_V2, 1)
    a.andl(R_V2, R_V2, 0x0FFF)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "maud_pad_sil")
    a.alu1(0x72800003)                 # FLUSHB
    a.fence()
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()
    a.label("maud_quick_ret")
    a.ret()

    # --- pit_init() — program 8254 PIT ch0 (0x43/0x40) to Mode 2 free-running 16-bit down-counter ---
    # Runs at exact 1,193,182 Hz on both real Sony VAIO PCG-C1MSX and qemu-system-tm5.
    a.label("pit_init")
    a.push_lr(R_LR)
    a.movl(R_A0, 0x0043)
    a.addi(R_A1, 63, 0x34)             # ch0, lobyte/hibyte, Mode 2 rate generator, binary
    a.call("port_out8_sync")
    a.movl(R_A0, 0x0040)
    a.addi(R_A1, 63, 0)                # reload low = 0
    a.call("port_out8_sync")
    a.movl(R_A0, 0x0040)
    a.addi(R_A1, 63, 0)                # reload high = 0 (count = 65536)
    a.call("port_out8_sync")
    a.call("pit_read16")
    a.st_st(OFF_PIT_LAST, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PIT_ACCUM, R_V0)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_PIT_INIT, R_V0)
    a.pop_lr_ret()

    # --- pit_read16() -> R_V0 (0..65535 current 8254 PIT ch0 count; preserves R_M0..R_M5) ---
    a.label("pit_read16")
    a.push_lr(R_LR)
    a.movl(R_A0, 0x0043)
    a.addi(R_A1, 63, 0x00)             # latch ch0 count
    a.call("port_out8_sync")
    a.movl(R_A2, 0x0040)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_V1, 0, 0xFF)              # low byte
    a.movl(R_A2, 0x0040)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_V0, 0, 0xFF)              # high byte
    a.shli(R_V0, R_V0, 8)
    a.or_(R_V0, R_V0, R_V1)
    a.pop_lr_ret()

    # --- kbd_enqueue(R_A0 = raw Mac M0110A byte) — leaf, clobbers R_V2..R_V4, R_TMP ---
    a.label("kbd_enqueue")
    a.ld_st(R_V2, OFF_KBD_Q_TAIL)
    a.addi(R_V3, R_V2, 1)
    a.andi(R_V3, R_V3, 63)
    a.ld_st(R_V4, OFF_KBD_Q_HEAD)
    a.cmp(R_V3, R_V4)
    a.br_cc(CC_E, "kq_full")
    a.addl(R_TMP, R_STATE, OFF_KBD_Q_BUF)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.andl(R_V4, R_A0, 0xFF)
    a.st32_cms(R_TMP, R_V4)
    a.st_st(OFF_KBD_Q_TAIL, R_V3)
    a.label("kq_full")
    a.ret()

    # --- ps2_poll_mac() — drain up to 16 bytes from VAIO i8042 (0x64/0x60) ---
    # Translates full PC Set-1 keyboard (incl. 0xE0 arrows/Cmd/Opt) -> Mac M0110A VIA queue
    # AND 3-byte PS/2 AUX pointing-stick packets -> Mac MTemp/RawMouse/CrsrNew + VIA button!
    a.label("ps2_poll_mac")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.addi(R_M0, 63, 16)               # drain up to 16 bytes per poll
    a.label("ps2_loop")
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "ps2_done")
    a.addi(R_M0, R_M0, -1)
    a.movl(R_A2, 0x0064)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_M1, 0, 0xFF)              # R_M1 = i8042 status
    a.testi(R_M1, 1)                   # OBF (bit 0) set?
    a.br_cc(CC_E, "ps2_done")
    a.movl(R_A2, 0x0060)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_M2, 0, 0xFF)              # R_M2 = data byte (0..255)
    a.testi(R_M1, 0x20)                # AUXB (bit 5) set => PS/2 pointing stick mouse!
    a.br_cc(CC_NE, "ps2_mouse")

    # ---- PS/2 Keyboard Byte (R_M2) ----
    a.cmpl(R_M2, 0xE0)
    a.br_cc(CC_NE, "ps2_k_not_e0")
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_PS2_E0, R_V0)
    a.br("ps2_loop")

    a.label("ps2_k_not_e0")
    # Ignore protocol bytes >= 0xE1 (0xE1 Pause, 0xFA ACK, 0xFE Resend, 0xFF Error)
    a.cmpl(R_M2, 0xE1)
    a.br_cc(CC_AE, "ps2_loop")

    a.andl(R_V5, R_M2, 0x80)           # R_V5 = 0x80 if break (key-up), 0x00 if make (key-down)
    a.andl(R_V1, R_M2, 0x7F)           # R_V1 = 7-bit Set-1 scancode
    a.ld_st(R_V0, OFF_PS2_E0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ps2_k_normal")
    # Clear 0xE0 prefix flag and dispatch extended keys (arrows, KP Enter, Cmd/Opt, Del)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PS2_E0, R_V0)
    # 2-byte M0110A 0x79 arrow/keypad keys
    a.addi(R_M3, 63, 0)                # R_M3 = second byte if 0x79-prefixed
    a.cmpi(R_V1, 0x48)                 # Up Arrow -> 0x79, 0x1B
    a.br_cc(CC_NE, "ps2_e0_dn")
    a.addi(R_M3, 63, 0x1B)
    a.br("ps2_e0_79")
    a.label("ps2_e0_dn")
    a.cmpi(R_V1, 0x50)                 # Down Arrow -> 0x79, 0x11
    a.br_cc(CC_NE, "ps2_e0_lt")
    a.addi(R_M3, 63, 0x11)
    a.br("ps2_e0_79")
    a.label("ps2_e0_lt")
    a.cmpi(R_V1, 0x4B)                 # Left Arrow -> 0x79, 0x0D
    a.br_cc(CC_NE, "ps2_e0_rt")
    a.addi(R_M3, 63, 0x0D)
    a.br("ps2_e0_79")
    a.label("ps2_e0_rt")
    a.cmpi(R_V1, 0x4D)                 # Right Arrow -> 0x79, 0x05
    a.br_cc(CC_NE, "ps2_e0_kpe")
    a.addi(R_M3, 63, 0x05)
    a.br("ps2_e0_79")
    a.label("ps2_e0_kpe")
    a.cmpi(R_V1, 0x1C)                 # KP Enter -> 0x79, 0x19
    a.br_cc(CC_NE, "ps2_e0_1b")
    a.addi(R_M3, 63, 0x19)
    a.label("ps2_e0_79")
    a.or_(R_M3, R_M3, R_V5)            # attach key-up bit 7
    a.addi(R_A0, 63, 0x79)
    a.call("kbd_enqueue")
    a.mov(R_A0, R_M3)
    a.call("kbd_enqueue")
    a.br("ps2_loop")

    # Single-byte extended keys (Right Alt / Win -> Command 0x6F, Right Ctrl -> Option 0x75, Del -> BS 0x67)
    a.label("ps2_e0_1b")
    a.cmpi(R_V1, 0x38)                 # Right Alt -> Command
    a.br_cc(CC_E, "ps2_e0_cmd")
    a.cmpi(R_V1, 0x5B)                 # Left Win -> Command
    a.br_cc(CC_E, "ps2_e0_cmd")
    a.cmpi(R_V1, 0x5C)                 # Right Win -> Command
    a.br_cc(CC_NE, "ps2_e0_opt")
    a.label("ps2_e0_cmd")
    a.addi(R_A0, 63, 0x6F)
    a.or_(R_A0, R_A0, R_V5)
    a.call("kbd_enqueue")
    a.br("ps2_loop")
    a.label("ps2_e0_opt")
    a.cmpi(R_V1, 0x1D)                 # Right Ctrl -> Option
    a.br_cc(CC_NE, "ps2_e0_del")
    a.addi(R_A0, 63, 0x75)
    a.or_(R_A0, R_A0, R_V5)
    a.call("kbd_enqueue")
    a.br("ps2_loop")
    a.label("ps2_e0_del")
    a.cmpi(R_V1, 0x53)                 # Delete -> Backspace (0x67)
    a.br_cc(CC_NE, "ps2_loop")
    a.addi(R_A0, 63, 0x67)
    a.or_(R_A0, R_A0, R_V5)
    a.call("kbd_enqueue")
    a.br("ps2_loop")

    # Standard 1-byte Set-1 table lookup in OFF_KBD_MAP (32 packed u32 words)
    a.label("ps2_k_normal")
    a.shri(R_V0, R_V1, 2)              # word index 0..31
    a.addl(R_TMP, R_STATE, OFF_KBD_MAP)
    a.shladd(R_TMP, R_V0, R_TMP, 2)
    a.ld32_cms(R_V0, R_TMP)
    a.andi(R_V2, R_V1, 3)
    a.shli(R_V2, R_V2, 3)              # bit shift 0, 8, 16, 24
    a.srl(R_V0, R_V0, R_V2)
    a.andl(R_A0, R_V0, 0xFF)
    a.cmpi(R_A0, 0)
    a.br_cc(CC_E, "ps2_loop")
    a.or_(R_A0, R_A0, R_V5)            # attach Mac key-up bit 7
    a.call("kbd_enqueue")
    a.br("ps2_loop")

    # ---- PS/2 AUX Pointing Stick / Mouse 3-Byte Packet (R_M2) ----
    a.label("ps2_mouse")
    a.ld_st(R_V0, OFF_MOUSE_PKT_IDX)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ps2_m_b12")
    # Byte 0: MUST have bit 3 (0x08) sync bit set!
    a.testi(R_M2, 0x08)
    a.br_cc(CC_E, "ps2_loop")          # out-of-sync byte (e.g. 0xFA ACK) -> drop!
    a.st_st(OFF_MOUSE_B0, R_M2)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_MOUSE_PKT_IDX, R_V0)
    a.br("ps2_loop")

    a.label("ps2_m_b12")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ps2_m_b2")
    a.st_st(OFF_MOUSE_B1, R_M2)
    a.addi(R_V0, 63, 2)
    a.st_st(OFF_MOUSE_PKT_IDX, R_V0)
    a.br("ps2_loop")

    # Byte 2 completes 3-byte PS/2 mouse packet: b0=OFF_MOUSE_B0, b1=OFF_MOUSE_B1, b2=R_M2
    a.label("ps2_m_b2")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_MOUSE_PKT_IDX, R_V0)
    a.ld_st(R_V1, OFF_MOUSE_B0)        # R_V1 = flags (bit0=LBtn, bit4=Xsign, bit5=Ysign, bit6/7=ovf)
    a.ld_st(R_V2, OFF_MOUSE_B1)        # R_V2 = dx_raw
    # Update Mac Plus VIA_IN_B bit 3 (active-low: 0=down, 1=up) from left button (bit 0)
    a.ld_st(R_V3, OFF_VIA_IN_B)
    a.testi(R_V1, 1)
    a.br_cc(CC_E, "ps2_m_btn_up")
    a.andl(R_V3, R_V3, 0xF7)           # bit 3 = 0 (button DOWN)
    a.br("ps2_m_btn_st")
    a.label("ps2_m_btn_up")
    a.ori(R_V3, R_V3, 0x08)            # bit 3 = 1 (button UP)
    a.label("ps2_m_btn_st")
    a.st_st(OFF_VIA_IN_B, R_V3)
    # Ignore motion if X/Y overflow bits (0xC0) set
    a.testl(R_V1, 0xC0)
    a.br_cc(CC_NE, "ps2_loop")
    # Sign-extend dx (using bit 4 of flags) and dy (using bit 5 of flags)
    a.testi(R_V1, 0x10)
    a.br_cc(CC_E, "ps2_m_dx_pos")
    a.orl(R_V2, R_V2, 0xFFFFFF00)
    a.label("ps2_m_dx_pos")
    a.mov(R_V3, R_M2)                  # dy_raw
    a.testi(R_V1, 0x20)
    a.br_cc(CC_E, "ps2_m_dy_pos")
    a.orl(R_V3, R_V3, 0xFFFFFF00)
    a.label("ps2_m_dy_pos")
    # X = clamp(OFF_MOUSE_X + dx, 0, OFF_FB_WIDTH - 1)
    a.ld_st(R_V4, OFF_MOUSE_X)
    a.add(R_V4, R_V4, R_V2)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_GE, "ps2_m_x_hi")
    a.addi(R_V4, 63, 0)
    a.label("ps2_m_x_hi")
    a.ld_st(R_V0, OFF_FB_WIDTH)
    a.addi(R_V0, R_V0, -1)
    a.cmp(R_V4, R_V0)
    a.br_cc(CC_LE, "ps2_m_x_ok")
    a.mov(R_V4, R_V0)
    a.label("ps2_m_x_ok")
    a.st_st(OFF_MOUSE_X, R_V4)
    # Y = clamp(OFF_MOUSE_Y - dy, 0, OFF_FB_HEIGHT - 1)  (PS/2 +Y is UP, Mac +Y is DOWN!)
    a.ld_st(R_V5, OFF_MOUSE_Y)
    a.sub(R_V5, R_V5, R_V3)
    a.cmpi(R_V5, 0)
    a.br_cc(CC_GE, "ps2_m_y_hi")
    a.addi(R_V5, 63, 0)
    a.label("ps2_m_y_hi")
    a.ld_st(R_V0, OFF_FB_HEIGHT)
    a.addi(R_V0, R_V0, -1)
    a.cmp(R_V5, R_V0)
    a.br_cc(CC_LE, "ps2_m_y_ok")
    a.mov(R_V5, R_V0)
    a.label("ps2_m_y_ok")
    a.st_st(OFF_MOUSE_Y, R_V5)
    # Inject into Mac Plus low-memory globals (MTemp $0828, RawMouse $082C, CrsrNew $08CE)
    # ONLY once Mac RAM is mapped (R_OVL == 0) and QuickDraw cursor is coupled (CrsrCouple $08CF != 0)!
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "ps2_loop")
    a.shli(R_M3, R_V5, 16)
    a.andl(R_V4, R_V4, 0xFFFF)
    a.or_(R_M3, R_M3, R_V4)            # R_M3 = (Y << 16) | X (Mac Point: v, h)
    a.movl(R_A0, 0x08CF)               # CrsrCouple
    a.call("mem_r8")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ps2_loop")
    a.movl(R_A0, 0x0828)               # MTemp
    a.mov(R_A1, R_M3)
    a.call("mem_w32")
    a.movl(R_A0, 0x082C)               # RawMouse
    a.mov(R_A1, R_M3)
    a.call("mem_w32")
    a.movl(R_A0, 0x08CE)               # CrsrNew = 0xFF (triggers jCrsrTask redraw on VBL!)
    a.movl(R_A1, 0xFF)
    a.call("mem_w8")
    a.br("ps2_loop")

    a.label("ps2_done")
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()


def emit_mac_bus_and_via(a: M68kStage2Asm) -> None:
    """Emit Mac Plus 24-bit big-endian memory bus, 6522 VIA + RTC/PRAM, SCC/IWM/SCSI, and .Sony paravirt."""

    # --- via_update_irq() — recomputes R_IRQ = ((IFR & IER & 0x7F) != 0) ---
    a.label("via_update_irq")
    a.ld_st(R_V0, OFF_VIA_IFR)
    a.ld_st(R_V1, OFF_VIA_IER)
    a.and_(R_V0, R_V0, R_V1)
    a.andi(R_V0, R_V0, 0x7F)
    a.addi(R_IRQ, 63, 0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "vui_done")
    a.addi(R_IRQ, 63, 1)
    a.label("vui_done")
    a.ret()

    # --- via_update_overlay() — updates R_OVL = (ORA & 0x10) if (DDRA & 0x10) else 1 ---
    a.label("via_update_overlay")
    a.ld_st(R_V0, OFF_VIA_DDRA)
    a.testi(R_V0, 0x10)
    a.br_cc(CC_E, "vuo_one")
    a.ld_st(R_V0, OFF_VIA_ORA)
    a.shri(R_OVL, R_V0, 4)
    a.andi(R_OVL, R_OVL, 1)
    a.ret()
    a.label("vuo_one")
    a.addi(R_OVL, 63, 1)
    a.ret()

    # --- rtc_read_reg(R_A0 = cmd) -> R_V0 ---
    a.label("rtc_read_reg")
    a.andi(R_V1, R_A0, 0x7F)
    a.cmpi(R_V1, 0x35)
    a.br_cc(CC_NE, "rtc_r_chk_sec")
    a.ld_st(R_V0, OFF_RTC_WP)
    a.ret()
    a.label("rtc_r_chk_sec")
    a.cmpi(R_V1, 0x10)
    a.br_cc(CC_AE, "rtc_r_chk_p2")
    # Seconds bytes 0x01, 0x05, 0x09, 0x0D
    a.shri(R_V2, R_V1, 2)
    a.andi(R_V2, R_V2, 3)
    a.shli(R_V2, R_V2, 3)
    a.ld_st(R_V0, OFF_RTC_SECS)
    a.srl(R_V0, R_V0, R_V2)
    a.andl(R_V0, R_V0, 0xFF)
    a.ret()
    a.label("rtc_r_chk_p2")
    a.cmpi(R_V1, 0x21)
    a.br_cc(CC_B, "rtc_r_zero")
    a.cmpi(R_V1, 0x2E)
    a.br_cc(CC_AE, "rtc_r_chk_p1")
    # PRAM 16..19
    a.shri(R_V2, R_V1, 2)
    a.andi(R_V2, R_V2, 3)
    a.addi(R_V2, R_V2, 16)
    a.addl(R_TMP, R_STATE, OFF_PRAM)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.ld32_cms(R_V0, R_TMP)
    a.ret()
    a.label("rtc_r_chk_p1")
    a.cmpi(R_V1, 0x41)
    a.br_cc(CC_B, "rtc_r_zero")
    a.addi(R_V2, R_V1, -0x41)
    a.shri(R_V2, R_V2, 2)
    a.cmpi(R_V2, 16)
    a.br_cc(CC_AE, "rtc_r_zero")
    a.addl(R_TMP, R_STATE, OFF_PRAM)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.ld32_cms(R_V0, R_TMP)
    a.ret()
    a.label("rtc_r_zero")
    a.addi(R_V0, 63, 0)
    a.ret()

    # --- rtc_write_reg(R_A0 = cmd, R_A1 = val) ---
    a.label("rtc_write_reg")
    a.andi(R_V1, R_A0, 0x7F)
    a.cmpi(R_V1, 0x35)
    a.br_cc(CC_NE, "rtc_w_wpchk")
    a.andl(R_V0, R_A1, 0x80)
    a.st_st(OFF_RTC_WP, R_V0)
    a.ret()
    a.label("rtc_w_wpchk")
    a.ld_st(R_V0, OFF_RTC_WP)
    a.testl(R_V0, 0x80)
    a.br_cc(CC_NE, "rtc_w_done")
    a.cmpi(R_V1, 0x10)
    a.br_cc(CC_AE, "rtc_w_p2")
    a.shri(R_V2, R_V1, 2)
    a.andi(R_V2, R_V2, 3)
    a.shli(R_V2, R_V2, 3)
    a.movl(R_V3, 0xFF)
    a.sll(R_V3, R_V3, R_V2)
    a.ld_st(R_V0, OFF_RTC_SECS)
    a.andn(R_V0, R_V0, R_V3)
    a.andl(R_V4, R_A1, 0xFF)
    a.sll(R_V4, R_V4, R_V2)
    a.or_(R_V0, R_V0, R_V4)
    a.st_st(OFF_RTC_SECS, R_V0)
    a.ret()
    a.label("rtc_w_p2")
    a.cmpi(R_V1, 0x21)
    a.br_cc(CC_B, "rtc_w_done")
    a.cmpi(R_V1, 0x2E)
    a.br_cc(CC_AE, "rtc_w_p1")
    a.shri(R_V2, R_V1, 2)
    a.andi(R_V2, R_V2, 3)
    a.addi(R_V2, R_V2, 16)
    a.addl(R_TMP, R_STATE, OFF_PRAM)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.andl(R_V4, R_A1, 0xFF)
    a.st32_cms(R_TMP, R_V4)
    a.ret()
    a.label("rtc_w_p1")
    a.cmpi(R_V1, 0x41)
    a.br_cc(CC_B, "rtc_w_done")
    a.addi(R_V2, R_V1, -0x41)
    a.shri(R_V2, R_V2, 2)
    a.cmpi(R_V2, 16)
    a.br_cc(CC_AE, "rtc_w_done")
    a.addl(R_TMP, R_STATE, OFF_PRAM)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.andl(R_V4, R_A1, 0xFF)
    a.st32_cms(R_TMP, R_V4)
    a.label("rtc_w_done")
    a.ret()

    # --- rtc_step(R_A0 = pins) ---
    a.label("rtc_step")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_A0)                  # pins
    a.shri(R_M1, R_M0, 1)
    a.andi(R_M1, R_M1, 1)              # clk
    a.testi(R_M0, 4)                   # enb == 1 -> reset RTC state machine
    a.br_cc(CC_E, "rtcs_active")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_RTC_BIT, R_V0)
    a.st_st(OFF_RTC_CMD, R_V0)
    a.st_st(OFF_RTC_VAL, R_V0)
    a.st_st(OFF_RTC_PCLK, R_M1)
    a.br("rtcs_done")

    a.label("rtcs_active")
    a.ld_st(R_V0, OFF_RTC_PCLK)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "rtcs_chk_fall")
    a.cmpi(R_M1, 1)
    a.br_cc(CC_NE, "rtcs_save_clk")
    # Rising edge (0 -> 1)
    a.ld_st(R_V1, OFF_RTC_BIT)
    a.cmpi(R_V1, 8)
    a.br_cc(CC_AE, "rtcs_rise_hi")
    # Shift in cmd bit
    a.ld_st(R_V2, OFF_RTC_CMD)
    a.shli(R_V2, R_V2, 1)
    a.andi(R_V3, R_M0, 1)
    a.or_(R_V2, R_V2, R_V3)
    a.andl(R_V2, R_V2, 0xFF)
    a.st_st(OFF_RTC_CMD, R_V2)
    a.addi(R_V1, R_V1, 1)
    a.st_st(OFF_RTC_BIT, R_V1)
    a.cmpi(R_V1, 8)
    a.br_cc(CC_NE, "rtcs_save_clk")
    a.testl(R_V2, 0x80)
    a.br_cc(CC_E, "rtcs_save_clk")
    a.mov(R_A0, R_V2)
    a.call("rtc_read_reg")
    a.st_st(OFF_RTC_VAL, R_V0)
    a.shri(R_V0, R_V0, 7)
    a.andi(R_V0, R_V0, 1)
    a.st_st(OFF_RTC_OUT, R_V0)
    a.br("rtcs_save_clk")

    a.label("rtcs_rise_hi")
    a.ld_st(R_V2, OFF_RTC_CMD)
    a.testl(R_V2, 0x80)
    a.br_cc(CC_E, "rtcs_rise_wr")
    # Read phase
    a.addi(R_V1, R_V1, 1)
    a.st_st(OFF_RTC_BIT, R_V1)
    a.addi(R_V3, R_V1, -8)
    a.cmpi(R_V3, 8)
    a.br_cc(CC_AE, "rtcs_save_clk")
    a.addi(R_V4, 63, 7)
    a.sub(R_V4, R_V4, R_V3)
    a.ld_st(R_V5, OFF_RTC_VAL)
    a.srl(R_V5, R_V5, R_V4)
    a.andi(R_V5, R_V5, 1)
    a.st_st(OFF_RTC_OUT, R_V5)
    a.br("rtcs_save_clk")

    a.label("rtcs_rise_wr")
    a.ld_st(R_V5, OFF_RTC_VAL)
    a.shli(R_V5, R_V5, 1)
    a.andi(R_V3, R_M0, 1)
    a.or_(R_V5, R_V5, R_V3)
    a.andl(R_V5, R_V5, 0xFF)
    a.st_st(OFF_RTC_VAL, R_V5)
    a.addi(R_V1, R_V1, 1)
    a.st_st(OFF_RTC_BIT, R_V1)
    a.cmpi(R_V1, 16)
    a.br_cc(CC_NE, "rtcs_save_clk")
    a.mov(R_A0, R_V2)
    a.mov(R_A1, R_V5)
    a.call("rtc_write_reg")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_RTC_BIT, R_V0)
    a.br("rtcs_save_clk")

    a.label("rtcs_chk_fall")
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "rtcs_save_clk")
    a.ld_st(R_V1, OFF_RTC_BIT)
    a.cmpi(R_V1, 8)
    a.br_cc(CC_B, "rtcs_save_clk")
    a.ld_st(R_V2, OFF_RTC_CMD)
    a.testl(R_V2, 0x80)
    a.br_cc(CC_E, "rtcs_save_clk")
    a.addi(R_V3, R_V1, -8)
    a.cmpi(R_V3, 8)
    a.br_cc(CC_AE, "rtcs_save_clk")
    a.addi(R_V4, 63, 7)
    a.sub(R_V4, R_V4, R_V3)
    a.ld_st(R_V5, OFF_RTC_VAL)
    a.srl(R_V5, R_V5, R_V4)
    a.andi(R_V5, R_V5, 1)
    a.st_st(OFF_RTC_OUT, R_V5)

    a.label("rtcs_save_clk")
    a.st_st(OFF_RTC_PCLK, R_M1)
    a.label("rtcs_done")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- via_read(R_A0 = reg 0..15) -> R_V0 ---
    a.label("via_read")
    a.push_lr(R_LR)
    a.cmpi(R_A0, 0)
    a.br_cc(CC_NE, "vr_1")
    # reg 0: vBufB
    a.ld_st(R_V0, OFF_VIA_ORB)
    a.ld_st(R_V1, OFF_VIA_DDRB)
    a.and_(R_V0, R_V0, R_V1)
    a.ld_st(R_V2, OFF_VIA_IN_B)
    a.andn(R_V2, R_V2, R_V1)
    a.testi(R_V1, 1)
    a.br_cc(CC_NE, "vr_0_end")
    a.andl(R_V2, R_V2, 0xFE)
    a.ld_st(R_V3, OFF_RTC_OUT)
    a.andi(R_V3, R_V3, 1)
    a.or_(R_V2, R_V2, R_V3)
    a.label("vr_0_end")
    a.or_(R_V0, R_V0, R_V2)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_1")
    a.cmpi(R_A0, 1)
    a.br_cc(CC_NE, "vr_2")
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x7C)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.ld_st(R_V0, OFF_VIA_ORA)
    a.pop_lr_ret()

    a.label("vr_2")
    a.cmpi(R_A0, 2)
    a.br_cc(CC_NE, "vr_3")
    a.ld_st(R_V0, OFF_VIA_DDRB)
    a.pop_lr_ret()

    a.label("vr_3")
    a.cmpi(R_A0, 3)
    a.br_cc(CC_NE, "vr_4")
    a.ld_st(R_V0, OFF_VIA_DDRA)
    a.pop_lr_ret()

    a.label("vr_4")
    a.cmpi(R_A0, 4)
    a.br_cc(CC_NE, "vr_5")
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x3F)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.ld_st(R_V0, OFF_VIA_T1C)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_5")
    a.cmpi(R_A0, 5)
    a.br_cc(CC_NE, "vr_6")
    a.ld_st(R_V0, OFF_VIA_T1C)
    a.shri(R_V0, R_V0, 8)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_6")
    a.cmpi(R_A0, 6)
    a.br_cc(CC_NE, "vr_7")
    a.ld_st(R_V0, OFF_VIA_T1L)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_7")
    a.cmpi(R_A0, 7)
    a.br_cc(CC_NE, "vr_8")
    a.ld_st(R_V0, OFF_VIA_T1L)
    a.shri(R_V0, R_V0, 8)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_8")
    a.cmpi(R_A0, 8)
    a.br_cc(CC_NE, "vr_9")
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x5F)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.ld_st(R_V0, OFF_VIA_T2C)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_9")
    a.cmpi(R_A0, 9)
    a.br_cc(CC_NE, "vr_10")
    a.ld_st(R_V0, OFF_VIA_T2C)
    a.shri(R_V0, R_V0, 8)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_10")
    a.cmpi(R_A0, 10)
    a.br_cc(CC_NE, "vr_11")
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x7B)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.ld_st(R_V0, OFF_VIA_SR)
    a.pop_lr_ret()

    a.label("vr_11")
    a.cmpi(R_A0, 11)
    a.br_cc(CC_NE, "vr_12")
    a.ld_st(R_V0, OFF_VIA_ACR)
    a.pop_lr_ret()

    a.label("vr_12")
    a.cmpi(R_A0, 12)
    a.br_cc(CC_NE, "vr_13")
    a.ld_st(R_V0, OFF_VIA_PCR)
    a.pop_lr_ret()

    a.label("vr_13")
    a.cmpi(R_A0, 13)
    a.br_cc(CC_NE, "vr_14")
    a.ld_st(R_V0, OFF_VIA_IFR)
    a.andi(R_V0, R_V0, 0x7F)
    a.cmpi(R_IRQ, 0)
    a.br_cc(CC_E, "vr_13_done")
    a.orl(R_V0, R_V0, 0x80)
    a.label("vr_13_done")
    a.pop_lr_ret()

    a.label("vr_14")
    a.cmpi(R_A0, 14)
    a.br_cc(CC_NE, "vr_15")
    a.ld_st(R_V0, OFF_VIA_IER)
    a.orl(R_V0, R_V0, 0x80)
    a.pop_lr_ret()

    a.label("vr_15")
    a.ld_st(R_V0, OFF_VIA_ORA)
    a.pop_lr_ret()

    # --- via_write(R_A0 = reg 0..15, R_A1 = byte) ---
    a.label("via_write")
    a.push_lr(R_LR)
    a.andl(R_A1, R_A1, 0xFF)
    a.cmpi(R_A0, 0)
    a.br_cc(CC_NE, "vw_1")
    a.st_st(OFF_VIA_ORB, R_A1)
    a.ld_st(R_V1, OFF_VIA_DDRB)
    a.and_(R_A0, R_A1, R_V1)
    a.ld_st(R_V2, OFF_VIA_IN_B)
    a.andn(R_V2, R_V2, R_V1)
    a.or_(R_A0, R_A0, R_V2)
    a.call("rtc_step")
    a.pop_lr_ret()

    a.label("vw_1")
    a.cmpi(R_A0, 1)
    a.br_cc(CC_NE, "vw_2")
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x7C)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.st_st(OFF_VIA_ORA, R_A1)
    a.call("via_update_overlay")
    a.pop_lr_ret()

    a.label("vw_2")
    a.cmpi(R_A0, 2)
    a.br_cc(CC_NE, "vw_3")
    a.st_st(OFF_VIA_DDRB, R_A1)
    a.ld_st(R_V0, OFF_VIA_ORB)
    a.and_(R_A0, R_V0, R_A1)
    a.ld_st(R_V2, OFF_VIA_IN_B)
    a.andn(R_V2, R_V2, R_A1)
    a.or_(R_A0, R_A0, R_V2)
    a.call("rtc_step")
    a.pop_lr_ret()

    a.label("vw_3")
    a.cmpi(R_A0, 3)
    a.br_cc(CC_NE, "vw_4")
    a.st_st(OFF_VIA_DDRA, R_A1)
    a.call("via_update_overlay")
    a.pop_lr_ret()

    a.label("vw_4")
    a.cmpi(R_A0, 4)
    a.br_cc(CC_E, "vw_t1l_lo")
    a.cmpi(R_A0, 6)
    a.br_cc(CC_NE, "vw_5")
    a.label("vw_t1l_lo")
    a.ld_st(R_V0, OFF_VIA_T1L)
    a.andl(R_V0, R_V0, 0xFF00)
    a.or_(R_V0, R_V0, R_A1)
    a.st_st(OFF_VIA_T1L, R_V0)
    a.pop_lr_ret()

    a.label("vw_5")
    a.cmpi(R_A0, 5)
    a.br_cc(CC_NE, "vw_7")
    a.ld_st(R_V0, OFF_VIA_T1L)
    a.andl(R_V0, R_V0, 0xFF)
    a.shli(R_V1, R_A1, 8)
    a.or_(R_V0, R_V0, R_V1)
    a.st_st(OFF_VIA_T1L, R_V0)
    a.st_st(OFF_VIA_T1C, R_V0)
    a.addi(R_V1, 63, 1)
    a.st_st(OFF_VIA_T1_RUN, R_V1)
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x3F)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.pop_lr_ret()

    a.label("vw_7")
    a.cmpi(R_A0, 7)
    a.br_cc(CC_NE, "vw_8")
    a.ld_st(R_V0, OFF_VIA_T1L)
    a.andl(R_V0, R_V0, 0xFF)
    a.shli(R_V1, R_A1, 8)
    a.or_(R_V0, R_V0, R_V1)
    a.st_st(OFF_VIA_T1L, R_V0)
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x3F)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.pop_lr_ret()

    a.label("vw_8")
    a.cmpi(R_A0, 8)
    a.br_cc(CC_NE, "vw_9")
    a.st_st(OFF_VIA_T2L_LO, R_A1)
    a.pop_lr_ret()

    a.label("vw_9")
    a.cmpi(R_A0, 9)
    a.br_cc(CC_NE, "vw_10")
    a.ld_st(R_V0, OFF_VIA_T2L_LO)
    a.shli(R_V1, R_A1, 8)
    a.or_(R_V0, R_V0, R_V1)
    a.st_st(OFF_VIA_T2C, R_V0)
    a.addi(R_V1, 63, 1)
    a.st_st(OFF_VIA_T2_RUN, R_V1)
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x5F)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.pop_lr_ret()

    a.label("vw_10")
    a.cmpi(R_A0, 10)
    a.br_cc(CC_NE, "vw_11")
    a.ld_st(R_V1, OFF_VIA_IFR)
    a.andl(R_V1, R_V1, 0x7B)
    a.st_st(OFF_VIA_IFR, R_V1)
    a.call("via_update_irq")
    a.st_st(OFF_VIA_SR, R_A1)
    a.ld_st(R_V0, OFF_VIA_ACR)
    a.shri(R_V0, R_V0, 2)
    a.andi(R_V0, R_V0, 7)
    a.cmpi(R_V0, 4)
    a.br_cc(CC_B, "vw_10_done")
    # Keyboard command reply
    a.addi(R_V2, 63, 0x7B)             # default Null
    a.cmpi(R_A1, 0x16)
    a.br_cc(CC_NE, "vw_10_t")
    a.addi(R_V2, 63, 0x0B)             # Model Number
    a.br("vw_10_set")
    a.label("vw_10_t")
    a.cmpi(R_A1, 0x36)
    a.br_cc(CC_NE, "vw_10_inq")
    a.addi(R_V2, 63, 0x7D)             # Test ACK
    a.br("vw_10_set")
    a.label("vw_10_inq")
    a.cmpi(R_A1, 0x10)
    a.br_cc(CC_E, "vw_10_popq")
    a.cmpi(R_A1, 0x14)
    a.br_cc(CC_NE, "vw_10_set")
    a.label("vw_10_popq")
    a.ld_st(R_V3, OFF_KBD_Q_HEAD)
    a.ld_st(R_V4, OFF_KBD_Q_TAIL)
    a.cmp(R_V3, R_V4)
    a.br_cc(CC_E, "vw_10_set")
    a.addl(R_TMP, R_STATE, OFF_KBD_Q_BUF)
    a.shladd(R_TMP, R_V3, R_TMP, 2)
    a.ld32_cms(R_V2, R_TMP)
    a.addi(R_V3, R_V3, 1)
    a.andi(R_V3, R_V3, 63)
    a.st_st(OFF_KBD_Q_HEAD, R_V3)
    a.label("vw_10_set")
    a.st_st(OFF_KBD_REPLY, R_V2)
    a.movl(R_V3, 2500)
    a.st_st(OFF_KBD_CNT, R_V3)
    a.label("vw_10_done")
    a.pop_lr_ret()

    a.label("vw_11")
    a.cmpi(R_A0, 11)
    a.br_cc(CC_NE, "vw_12")
    a.ld_st(R_V0, OFF_VIA_ACR)
    a.shri(R_V0, R_V0, 2)
    a.andi(R_V0, R_V0, 7)
    a.st_st(OFF_VIA_ACR, R_A1)
    a.shri(R_V1, R_A1, 2)
    a.andi(R_V1, R_V1, 7)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "vw_11_done")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_B, "vw_11_done")
    a.cmpi(R_V1, 4)
    a.br_cc(CC_AE, "vw_11_done")
    a.ld_st(R_V2, OFF_KBD_REPLY)
    a.st_st(OFF_VIA_SR, R_V2)
    a.movl(R_V3, 12000)
    a.st_st(OFF_KBD_CNT, R_V3)
    a.label("vw_11_done")
    a.pop_lr_ret()

    a.label("vw_12")
    a.cmpi(R_A0, 12)
    a.br_cc(CC_NE, "vw_13")
    a.st_st(OFF_VIA_PCR, R_A1)
    a.pop_lr_ret()

    a.label("vw_13")
    a.cmpi(R_A0, 13)
    a.br_cc(CC_NE, "vw_14")
    a.ld_st(R_V0, OFF_VIA_IFR)
    a.andi(R_V1, R_A1, 0x7F)
    a.andn(R_V0, R_V0, R_V1)
    a.st_st(OFF_VIA_IFR, R_V0)
    a.call("via_update_irq")
    a.pop_lr_ret()

    a.label("vw_14")
    a.cmpi(R_A0, 14)
    a.br_cc(CC_NE, "vw_15")
    a.ld_st(R_V0, OFF_VIA_IER)
    a.andi(R_V1, R_A1, 0x7F)
    a.testl(R_A1, 0x80)
    a.br_cc(CC_E, "vw_14_clr")
    a.or_(R_V0, R_V0, R_V1)
    a.br("vw_14_st")
    a.label("vw_14_clr")
    a.andn(R_V0, R_V0, R_V1)
    a.label("vw_14_st")
    a.st_st(OFF_VIA_IER, R_V0)
    a.call("via_update_irq")
    a.pop_lr_ret()

    a.label("vw_15")
    a.st_st(OFF_VIA_ORA, R_A1)
    a.call("via_update_overlay")
    a.pop_lr_ret()

    # --- sony_handle_cmd(R_A0 = cmd 1..4) — Replacement .Sony Disk Driver Backend! ---
    a.label("sony_handle_cmd")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    a.ld_st(R_V0, OFF_SONY_OPS)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_SONY_OPS, R_V0)

    a.ld_st(R_M0, OFF_PV_PB)
    a.andl(R_M0, R_M0, 0x00FFFFFF)     # pb
    a.ld_st(R_M1, OFF_PV_DCE)
    a.andl(R_M1, R_M1, 0x00FFFFFF)     # dce

    a.cmpi(R_A0, 1)
    a.br_cc(CC_NE, "sony_chk_prime")
    # Open -> 0
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")

    a.label("sony_chk_prime")
    a.cmpi(R_A0, 2)
    a.br_cc(CC_NE, "sony_chk_ctl")
    # Prime (_Read / _Write)
    a.ld_st(R_V0, OFF_DISK_MODE)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "sony_has_disk")
    a.movl(R_V0, (-65) & 0xFFFF)       # offLinErr
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")

    a.label("sony_has_disk")
    # Read ioTrap (pb+6), buf (pb+32), req_cnt (pb+36), posMode (pb+44), posOff (pb+46), dcePos (dce+28)
    a.addi(R_A0, R_M0, 6)
    a.call("mem_r16")
    a.push(R_V0)                       # [sp+8] = ioTrap
    a.addi(R_A0, R_M0, 32)
    a.call("mem_r32")
    a.andl(R_M2, R_V0, 0x00FFFFFF)     # R_M2 = buf_ptr (Mac RAM)
    a.addi(R_A0, R_M0, 36)
    a.call("mem_r32")
    a.mov(R_M3, R_V0)                  # R_M3 = req_cnt
    a.addi(R_A0, R_M0, 44)
    a.call("mem_r16")
    a.andi(R_V4, R_V0, 3)              # posMode & 3
    a.addi(R_A0, R_M0, 46)
    a.call("mem_r32")
    a.mov(R_V5, R_V0)                  # posOff
    a.addi(R_A0, R_M1, 28)
    a.call("mem_r32")                  # R_V0 = dcePos
    a.cmpi(R_V4, 1)
    a.br_cc(CC_NE, "sony_pm_chk3")
    a.mov(R_M4, R_V5)                  # fsFromStart -> pos = posOff
    a.br("sony_pm_ok")
    a.label("sony_pm_chk3")
    a.cmpi(R_V4, 3)
    a.br_cc(CC_NE, "sony_pm_mark")
    a.add(R_M4, R_V0, R_V5)            # fsFromMark
    a.br("sony_pm_ok")
    a.label("sony_pm_mark")
    a.mov(R_M4, R_V0)                  # fsAtMark
    a.label("sony_pm_ok")
    # Clamp req_cnt against disk_blocks * 512
    a.ld_st(R_V0, OFF_DISK_BLOCKS)
    a.shli(R_V0, R_V0, 9)              # disk_bytes
    a.add(R_V1, R_M4, R_M3)
    a.cmp(R_V1, R_V0)
    a.br_cc(CC_BE, "sony_cnt_ok")
    a.sub(R_M3, R_V0, R_M4)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_GE, "sony_cnt_ok")
    a.addi(R_M3, 63, 0)
    a.label("sony_cnt_ok")
    a.pop(R_V5)                        # R_V5 = ioTrap
    a.andl(R_V5, R_V5, 0xFF)
    a.cmpi(R_V5, 0x03)
    a.addi(R_V4, 63, 0)
    a.br_cc(CC_NE, "sony_rd_flag")
    a.addi(R_V4, 63, 1)                # R_V4 = is_write
    a.label("sony_rd_flag")

    # Save (req_cnt, end_pos) before transfer loop
    a.push(R_M3)                       # saved req_cnt
    a.add(R_V0, R_M4, R_M3)
    a.push(R_V0)                       # saved new_pos
    a.push(R_V4)                       # saved is_write

    a.ld_st(R_V0, OFF_DISK_MODE)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "sony_ide_xfer")

    # --- Disk Mode 1: Direct in-DRAM disk @ OFF_DISK_BASE ---
    a.ld_st(R_V1, OFF_DISK_BASE)
    a.add(R_V1, R_V1, R_M4)            # disk_pa
    a.add(R_V2, R_RAM, R_M2)           # mac_buf_pa
    a.mov(R_M5, R_M3)                  # remaining bytes
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "sony_dram_wr")
    a.label("sony_dram_rd")
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, "sony_rd_dirty")
    a.ld8_phys(R_V0, R_V1)
    a.st8_guest(R_V2, R_V0)
    a.addi(R_V1, R_V1, 1)
    a.addi(R_V2, R_V2, 1)
    a.addi(R_M5, R_M5, -1)
    a.br("sony_dram_rd")
    a.label("sony_dram_wr")
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, "sony_xfer_done")
    a.ld8_phys(R_V0, R_V2)
    a.st8_guest(R_V1, R_V0)
    a.addi(R_V1, R_V1, 1)
    a.addi(R_V2, R_V2, 1)
    a.addi(R_M5, R_M5, -1)
    a.br("sony_dram_wr")

    # --- Disk Mode 2/3: Native TM5800 IDE PIO LBA28 (handles arbitrary offsets & sizes!) ---
    # Register allocation inside sony_ide_loop:
    #   stack top: [is_write, orig_dce (R_M1), orig_pb (R_M0)]
    #   R_M2 = current mac_buf (24-bit Mac RAM addr), R_M3 = remaining bytes, R_M5 = byte pos on disk
    #   R_M0 = lba, R_M1 = sec_off (0..511), R_M4 = drive_sel (0xF0 slave / 0xE0 master)
    a.label("sony_ide_xfer")
    a.push(R_M0)                       # save pb
    a.push(R_M1)                       # save dce
    a.push(R_M2)                       # save orig mac_buf (for dirty marking!)
    a.push(R_M3)                       # save orig req_cnt
    a.push(R_V4)                       # save is_write
    a.mov(R_M5, R_M4)                  # R_M5 = byte pos on disk
    a.ld_st(R_V3, OFF_DISK_MODE)
    a.movl(R_M4, 0xF0)                 # Primary Slave
    a.cmpi(R_V3, 2)
    a.br_cc(CC_E, "sony_ide_loop")
    a.movl(R_M4, 0xE0)                 # Primary Master

    a.label("sony_ide_loop")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "sony_ide_end")
    # Compute target LBA: mode 4 translates strictly through validated D: drive extent table!
    a.shri(R_A0, R_M5, 9)
    a.ld_st(R_V3, OFF_DISK_MODE)
    a.cmpi(R_V3, 4)
    a.br_cc(CC_NE, "sony_ide_raw_lba")
    a.call("extent_translate_lba")
    a.cmpl(R_V0, 0xFFFFFFFF)
    a.br_cc(CC_E, "sony_ide_end")      # Out-of-bounds -> refuse cleanly, ZERO IDE access!
    a.mov(R_M0, R_V0)
    a.br("sony_ide_lba_ok")
    a.label("sony_ide_raw_lba")
    a.ld_st(R_V1, OFF_DISK_BASE)
    a.add(R_M0, R_A0, R_V1)            # R_M0 = target LBA
    a.label("sony_ide_lba_ok")
    a.andl(R_M1, R_M5, 511)            # R_M1 = sec_off
    a.movl(R_V2, 512)
    a.sub(R_V2, R_V2, R_M1)            # chunk = min(512 - sec_off, remaining)
    a.cmp(R_V2, R_M3)
    a.br_cc(CC_BE, "sony_ide_chk")
    a.mov(R_V2, R_M3)
    a.label("sony_ide_chk")
    # Peek is_write from top of stack ([R_SP])
    a.ld32_cms(R_V4, R_SP)
    a.push(R_V2)                       # [R_SP] = chunk_len, [R_SP+4] = is_write

    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "sony_ide_do_wr")

    # IDE READ: read sector into OFF_IDE_BUF, copy chunk bytes -> R_RAM + R_M2
    a.mov(R_A0, R_M0)
    a.addi(R_A1, 63, 0)                # is_write = 0
    a.call("ide_rw_sector")
    a.ld32_cms(R_V2, R_SP)             # reload chunk_len
    a.addl(R_V0, R_STATE, OFF_IDE_BUF)
    a.add(R_V0, R_V0, R_M1)            # src CMS byte addr
    a.add(R_V1, R_RAM, R_M2)           # dst Guest DRAM PA
    a.mov(R_V3, R_V2)                  # byte count
    a.label("sony_ide_rcopy")
    a.andl(R_TMP, R_V0, 0xFFFFFFFC)
    a.ld32_cms(R_V5, R_TMP)
    a.andi(R_TMP2, R_V0, 3)
    a.shli(R_TMP2, R_TMP2, 3)
    a.srl(R_V5, R_V5, R_TMP2)
    a.st8_guest(R_V1, R_V5)
    a.addi(R_V0, R_V0, 1)
    a.addi(R_V1, R_V1, 1)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "sony_ide_rcopy")
    a.br("sony_ide_next")

    # IDE WRITE: if partial sector (sec_off != 0 or chunk < 512), read-modify-write!
    a.label("sony_ide_do_wr")
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "sony_ide_rmw")
    a.cmpl(R_V2, 512)
    a.br_cc(CC_E, "sony_ide_wfill")
    a.label("sony_ide_rmw")
    a.mov(R_A0, R_M0)
    a.addi(R_A1, 63, 0)
    a.call("ide_rw_sector")
    a.label("sony_ide_wfill")
    a.ld32_cms(R_V2, R_SP)             # reload chunk_len
    a.addl(R_V0, R_STATE, OFF_IDE_BUF)
    a.add(R_V0, R_V0, R_M1)            # dst CMS byte addr
    a.add(R_V1, R_RAM, R_M2)           # src Guest DRAM PA
    a.mov(R_V3, R_V2)                  # byte count
    a.label("sony_ide_wcopy")
    a.ld8_phys(R_V5, R_V1)
    a.andl(R_F2, R_V0, 0xFFFFFFFC)     # R_F2 = aligned CMS addr (sll clobbers R_TMP!)
    a.ld32_cms(R_F0, R_F2)
    a.andi(R_F3, R_V0, 3)
    a.shli(R_F3, R_F3, 3)
    a.movl(R_F1, 0xFF)
    a.sll(R_F1, R_F1, R_F3)
    a.andn(R_F0, R_F0, R_F1)
    a.andl(R_V5, R_V5, 0xFF)
    a.sll(R_V5, R_V5, R_F3)
    a.or_(R_F0, R_F0, R_V5)
    a.st32_cms(R_F2, R_F0)
    a.addi(R_V0, R_V0, 1)
    a.addi(R_V1, R_V1, 1)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "sony_ide_wcopy")
    a.mov(R_A0, R_M0)
    a.addi(R_A1, 63, 1)                # is_write = 1
    a.call("ide_rw_sector")

    a.label("sony_ide_next")
    a.pop(R_V2)                        # chunk_len
    a.add(R_M2, R_M2, R_V2)
    a.add(R_M5, R_M5, R_V2)
    a.sub(R_M3, R_M3, R_V2)
    a.br("sony_ide_loop")

    a.label("sony_ide_end")
    a.pop(R_V4)                        # is_write
    a.cmpi(R_V4, 0)
    a.br_cc(CC_E, "sony_ide_noflush")
    a.call("ide_flush_cache")          # Flush Toshiba MK8026GAX write cache to platter!
    a.label("sony_ide_noflush")
    a.pop(R_M3)                        # orig req_cnt
    a.pop(R_M2)                        # orig mac_buf
    a.pop(R_M1)                        # orig dce
    a.pop(R_M0)                        # orig pb
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "sony_xfer_done")

    # Mark all 4 KiB pages touched by a disk read dirty in JIT_DIRTY_BITMAP (handles _LoadSeg!)
    a.label("sony_rd_dirty")
    a.cmpi(R_JIT_EN, 0)
    a.br_cc(CC_E, "sony_xfer_done")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "sony_xfer_done")
    a.shri(R_V0, R_M2, 12)             # start_page
    a.add(R_V1, R_M2, R_M3)
    a.addi(R_V1, R_V1, -1)
    a.shri(R_V1, R_V1, 12)             # end_page
    a.label("sony_dirty_lp")
    a.andl(R_V2, R_V0, 0x3FF)          # clamp to 0..1023 (4 MiB)
    a.addl(R_TMP, R_V2, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_AE, "sony_xfer_done")
    a.addi(R_V0, R_V0, 1)
    a.br("sony_dirty_lp")

    a.label("sony_xfer_done")
    a.pop(R_V4)                        # is_write
    a.pop(R_V5)                        # new_pos
    a.pop(R_M3)                        # req_cnt
    # Update stats
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "sony_stat_wr")
    a.ld_st(R_V0, OFF_SONY_RD)
    a.add(R_V0, R_V0, R_M3)
    a.st_st(OFF_SONY_RD, R_V0)
    a.br("sony_stat_ok")
    a.label("sony_stat_wr")
    a.ld_st(R_V0, OFF_SONY_WR)
    a.add(R_V0, R_V0, R_M3)
    a.st_st(OFF_SONY_WR, R_V0)
    a.label("sony_stat_ok")
    # Write ioActCount (pb+40), ioPosOffset (pb+46), dCtlPosition (dce+28)
    a.addi(R_A0, R_M0, 40)
    a.mov(R_A1, R_M3)
    a.call("mem_w32")
    a.addi(R_A0, R_M0, 46)
    a.mov(R_A1, R_V5)
    a.call("mem_w32")
    a.addi(R_A0, R_M1, 28)
    a.mov(R_A1, R_V5)
    a.call("mem_w32")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")

    # Control
    a.label("sony_chk_ctl")
    a.cmpi(R_A0, 3)
    a.br_cc(CC_NE, "sony_chk_stat")
    a.addi(R_A0, R_M0, 26)
    a.call("mem_r16")                  # csCode
    a.cmpi(R_V0, 23)
    a.br_cc(CC_NE, "sony_ctl_okchk")
    a.addi(R_A0, R_M0, 28)
    a.movl(R_A1, 0x00000101)
    a.call("mem_w32")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")
    a.label("sony_ctl_okchk")
    for ok_cs in (1, 5, 6, 7, 8, 65):
        a.cmpi(R_V0, ok_cs)
        a.br_cc(CC_E, "sony_ctl_zero")
    a.movl(R_V0, (-17) & 0xFFFF)
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")
    a.label("sony_ctl_zero")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")

    # Status
    a.label("sony_chk_stat")
    a.addi(R_A0, R_M0, 26)
    a.call("mem_r16")                  # csCode
    a.cmpi(R_V0, 8)
    a.br_cc(CC_NE, "sony_stat_err")
    # Zero 22 bytes at pb+28..pb+49
    a.addi(R_M2, R_M0, 28)
    a.addi(R_M3, 63, 22)
    a.label("sony_z_loop")
    a.mov(R_A0, R_M2)
    a.addi(R_A1, 63, 0)
    a.call("mem_w8")
    a.addi(R_M2, R_M2, 1)
    a.addi(R_M3, R_M3, -1)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_NE, "sony_z_loop")
    # diskInPlace=8 (+3), installed=1 (+4), sides=0x80 (+5), qType=1 (+10), dQDrive=1 (+12), dQRefNum=-5 (+14), blks (+18,+20)
    a.addi(R_A0, R_M0, 31)
    a.addi(R_A1, 63, 8)
    a.call("mem_w8")
    a.addi(R_A0, R_M0, 32)
    a.addi(R_A1, 63, 1)
    a.call("mem_w8")
    a.addi(R_A0, R_M0, 33)
    a.movl(R_A1, 0x80)
    a.call("mem_w8")
    a.addi(R_A0, R_M0, 38)
    a.addi(R_A1, 63, 1)
    a.call("mem_w16")
    a.addi(R_A0, R_M0, 40)
    a.addi(R_A1, 63, 1)
    a.call("mem_w16")
    a.addi(R_A0, R_M0, 42)
    a.movl(R_A1, 0xFFFB)
    a.call("mem_w16")
    a.ld_st(R_M4, OFF_DISK_BLOCKS)
    a.addi(R_A0, R_M0, 46)
    a.andl(R_A1, R_M4, 0xFFFF)
    a.call("mem_w16")
    a.addi(R_A0, R_M0, 48)
    a.shri(R_A1, R_M4, 16)
    a.call("mem_w16")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_PV_ERR, R_V0)
    a.br("sony_done")

    a.label("sony_stat_err")
    a.movl(R_V0, (-18) & 0xFFFF)
    a.st_st(OFF_PV_ERR, R_V0)

    a.label("sony_done")
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # =========================================================================
    # Mac Plus 24-bit Big-Endian Memory Bus: mem_r8, mem_r16, mem_r32, mem_w8, mem_w16, mem_w32, fetch16
    # =========================================================================

    # --- mem_r8(R_A0 = addr) -> R_V0 ---
    a.label("mem_r8")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_NE, "mr8_mac")
    # Flat test mode
    a.andl(R_TMP, R_A0, 0x003FFFFF)
    a.add(R_TMP, R_RAM, R_TMP)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()

    a.label("mr8_mac")
    a.andl(R_V1, R_A0, 0x00FFFFFF)
    # Fast path: RAM < 0x400000 and R_OVL == 0
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mr8_hi")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mr8_ovl")
    a.add(R_TMP, R_RAM, R_V1)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()

    a.label("mr8_ovl")
    a.cmpl(R_V1, 0x00200000)
    a.br_cc(CC_AE, "mr8_ff")
    a.andl(R_TMP, R_V1, 0x0001FFFF)
    a.add(R_TMP, R_ROM, R_TMP)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()

    a.label("mr8_hi")
    # 0x400000..0x57FFFF: ROM
    a.cmpl(R_V1, 0x00580000)
    a.br_cc(CC_AE, "mr8_scsi")
    a.andl(R_TMP, R_V1, 0x0001FFFF)
    a.add(R_TMP, R_ROM, R_TMP)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()

    a.label("mr8_scsi")
    a.cmpl(R_V1, 0x00600000)
    a.br_cc(CC_AE, "mr8_ovlram")
    a.addi(R_V0, 63, 0)                # SCSI idle -> 0
    a.ret()

    a.label("mr8_ovlram")
    a.cmpl(R_V1, 0x00800000)
    a.br_cc(CC_AE, "mr8_scc")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_E, "mr8_ramwrap")
    a.addl(R_TMP, R_V1, (-0x00600000) & MASK32)
    a.add(R_TMP, R_RAM, R_TMP)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()
    a.label("mr8_ramwrap")
    a.andl(R_TMP, R_V1, 0x003FFFFF)
    a.add(R_TMP, R_RAM, R_TMP)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()

    a.label("mr8_scc")
    a.cmpl(R_V1, 0x00900000)
    a.br_cc(CC_B, "mr8_zero")
    a.cmpl(R_V1, 0x00A00000)
    a.br_cc(CC_AE, "mr8_iwm")
    # SCC read: data if bit 2 set -> 0; else RR0=0x2C, RR1=0x01
    a.testi(R_V1, 4)
    a.br_cc(CC_NE, "mr8_zero")
    a.testi(R_V1, 2)
    a.br_cc(CC_NE, "mr8_scc_a")
    a.ld_st(R_V2, OFF_SCC_PTR_B)
    a.addi(R_V3, 63, 0)
    a.st_st(OFF_SCC_PTR_B, R_V3)
    a.br("mr8_scc_val")
    a.label("mr8_scc_a")
    a.ld_st(R_V2, OFF_SCC_PTR_A)
    a.addi(R_V3, 63, 0)
    a.st_st(OFF_SCC_PTR_A, R_V3)
    a.label("mr8_scc_val")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "mr8_scc_r1")
    a.addi(R_V0, 63, 0x2C)
    a.ret()
    a.label("mr8_scc_r1")
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "mr8_zero")
    a.addi(R_V0, 63, 1)
    a.ret()

    a.label("mr8_iwm")
    a.cmpl(R_V1, 0x00D00000)
    a.br_cc(CC_B, "mr8_zero")
    a.cmpl(R_V1, 0x00E00000)
    a.br_cc(CC_AE, "mr8_via")
    a.addi(R_V0, 63, 0x1F)
    a.ret()

    a.label("mr8_via")
    a.cmpl(R_V1, 0x00E80000)
    a.br_cc(CC_B, "mr8_zero")
    a.cmpl(R_V1, 0x00F00000)
    a.br_cc(CC_AE, "mr8_pv")
    a.shri(R_A0, R_V1, 9)
    a.andi(R_A0, R_A0, 15)
    a.br("via_read")                   # tail-call via_read!

    a.label("mr8_pv")
    a.cmpl(R_V1, 0x00F40000)
    a.br_cc(CC_B, "mr8_zero")
    a.cmpl(R_V1, 0x00F40020)
    a.br_cc(CC_AE, "mr8_zero")         # >= 0xF00000 unmapped -> 0x00 (needed for _DisposPtr(NIL)!)
    a.addl(R_V2, R_V1, (-0x00F40000) & MASK32)
    a.cmpi(R_V2, 0x0C)
    a.br_cc(CC_NE, "mr8_pv_d")
    a.ld_st(R_V0, OFF_PV_ERR)
    a.shri(R_V0, R_V0, 8)
    a.andl(R_V0, R_V0, 0xFF)
    a.ret()
    a.label("mr8_pv_d")
    a.cmpi(R_V2, 0x0D)
    a.br_cc(CC_NE, "mr8_pv_blks")
    a.ld_st(R_V0, OFF_PV_ERR)
    a.andl(R_V0, R_V0, 0xFF)
    a.ret()
    a.label("mr8_pv_blks")
    a.cmpi(R_V2, 0x10)
    a.br_cc(CC_B, "mr8_zero")
    a.cmpi(R_V2, 0x14)
    a.br_cc(CC_AE, "mr8_zero")
    a.addi(R_V3, 63, 0x13)
    a.sub(R_V3, R_V3, R_V2)
    a.shli(R_V3, R_V3, 3)
    a.ld_st(R_V0, OFF_DISK_BLOCKS)
    a.srl(R_V0, R_V0, R_V3)
    a.andl(R_V0, R_V0, 0xFF)
    a.ret()

    a.label("mr8_ff")
    a.movl(R_V0, 0xFF)
    a.ret()
    a.label("mr8_zero")
    a.addi(R_V0, 63, 0)
    a.ret()

    # --- mem_w8(R_A0 = addr, R_A1 = val) ---
    a.label("mem_w8")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_NE, "mw8_mac")
    a.cmpl(R_A0, 0x00F80000)
    a.br_cc(CC_NE, "mw8_flat_ram")
    a.mov(R_A0, R_A1)
    a.br("com1_putc")                  # bare-metal console putc -> COM1 + 80x25 VGA text
    a.label("mw8_flat_ram")
    a.andl(R_TMP, R_A0, 0x003FFFFF)
    a.add(R_TMP, R_RAM, R_TMP)
    a.st8_guest(R_TMP, R_A1)
    a.ret()

    a.label("mw8_mac")
    a.andl(R_V1, R_A0, 0x00FFFFFF)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mw8_hi")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mw8_ret")          # writes to ROM overlay ignored
    a.add(R_TMP, R_RAM, R_V1)
    a.st8_guest(R_TMP, R_A1)
    # Mark dirty page in JIT bitmap if JIT active (1 byte per 4 KiB page)
    a.cmpi(R_JIT_EN, 0)
    a.br_cc(CC_E, "mw8_ret")
    a.shri(R_TMP, R_V1, 12)
    a.addl(R_TMP, R_TMP, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.ret()

    a.label("mw8_hi")
    # 0x600000..0x7FFFFF RAM mirror during OVERLAY=1
    a.cmpl(R_V1, 0x00600000)
    a.br_cc(CC_B, "mw8_ret")
    a.cmpl(R_V1, 0x00800000)
    a.br_cc(CC_AE, "mw8_scc")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_E, "mw8_ret")
    a.addl(R_TMP, R_V1, (-0x00600000) & MASK32)
    a.add(R_TMP, R_RAM, R_TMP)
    a.st8_guest(R_TMP, R_A1)
    a.ret()

    a.label("mw8_scc")
    a.cmpl(R_V1, 0x00A00000)
    a.br_cc(CC_B, "mw8_ret")
    a.cmpl(R_V1, 0x00C00000)
    a.br_cc(CC_AE, "mw8_via")
    a.testi(R_V1, 4)
    a.br_cc(CC_NE, "mw8_ret")
    a.testi(R_V1, 2)
    a.br_cc(CC_NE, "mw8_scc_a")
    a.ld_st(R_V2, OFF_SCC_PTR_B)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "mw8_sccb_z")
    a.andi(R_V3, R_A1, 15)
    a.st_st(OFF_SCC_PTR_B, R_V3)
    a.ret()
    a.label("mw8_sccb_z")
    a.addi(R_V3, 63, 0)
    a.st_st(OFF_SCC_PTR_B, R_V3)
    a.ret()
    a.label("mw8_scc_a")
    a.ld_st(R_V2, OFF_SCC_PTR_A)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "mw8_scca_z")
    a.andi(R_V3, R_A1, 15)
    a.st_st(OFF_SCC_PTR_A, R_V3)
    a.ret()
    a.label("mw8_scca_z")
    a.addi(R_V3, 63, 0)
    a.st_st(OFF_SCC_PTR_A, R_V3)
    a.ret()

    a.label("mw8_via")
    a.cmpl(R_V1, 0x00E80000)
    a.br_cc(CC_B, "mw8_ret")
    a.cmpl(R_V1, 0x00F00000)
    a.br_cc(CC_AE, "mw8_pv")
    a.shri(R_A0, R_V1, 9)
    a.andi(R_A0, R_A0, 15)
    a.br("via_write")                  # tail-call via_write!

    a.label("mw8_pv")
    a.cmpl(R_V1, 0x00F40000)
    a.br_cc(CC_B, "mw8_ret")
    a.cmpl(R_V1, 0x00F40020)
    a.br_cc(CC_AE, "mw8_ret")
    a.addl(R_V2, R_V1, (-0x00F40000) & MASK32)
    a.cmpi(R_V2, 4)
    a.br_cc(CC_AE, "mw8_pv_dce")
    # Update byte in OFF_PV_PB
    a.addi(R_V3, 63, 3)
    a.sub(R_V3, R_V3, R_V2)
    a.shli(R_V3, R_V3, 3)
    a.movl(R_V4, 0xFF)
    a.sll(R_V4, R_V4, R_V3)
    a.ld_st(R_V0, OFF_PV_PB)
    a.andn(R_V0, R_V0, R_V4)
    a.andl(R_V5, R_A1, 0xFF)
    a.sll(R_V5, R_V5, R_V3)
    a.or_(R_V0, R_V0, R_V5)
    a.st_st(OFF_PV_PB, R_V0)
    a.ret()
    a.label("mw8_pv_dce")
    a.cmpi(R_V2, 8)
    a.br_cc(CC_AE, "mw8_pv_cmd")
    a.addi(R_V3, 63, 7)
    a.sub(R_V3, R_V3, R_V2)
    a.shli(R_V3, R_V3, 3)
    a.movl(R_V4, 0xFF)
    a.sll(R_V4, R_V4, R_V3)
    a.ld_st(R_V0, OFF_PV_DCE)
    a.andn(R_V0, R_V0, R_V4)
    a.andl(R_V5, R_A1, 0xFF)
    a.sll(R_V5, R_V5, R_V3)
    a.or_(R_V0, R_V0, R_V5)
    a.st_st(OFF_PV_DCE, R_V0)
    a.ret()
    a.label("mw8_pv_cmd")
    a.cmpi(R_V2, 9)
    a.br_cc(CC_NE, "mw8_ret")
    a.andl(R_A0, R_A1, 0xFF)
    a.br("sony_handle_cmd")            # tail-call!
    a.label("mw8_ret")
    a.ret()

    # --- mem_r16(R_A0 = addr) -> R_V0 (big-endian u16) ---
    a.label("mem_r16")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_NE, "mr16_mac")
    a.andl(R_TMP, R_A0, 0x003FFFFE)
    a.add(R_TMP, R_RAM, R_TMP)
    a.ld16_phys(R_V0, R_TMP)
    a.bswap16(R_V0, R_V0)
    a.ret()

    a.label("mr16_mac")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mr16_rom")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mr16_slow")
    a.add(R_TMP, R_RAM, R_V1)
    a.ld16_phys(R_V0, R_TMP)
    a.bswap16(R_V0, R_V0)
    a.ret()
    a.label("mr16_rom")
    a.cmpl(R_V1, 0x00580000)
    a.br_cc(CC_AE, "mr16_slow")
    a.andl(R_TMP, R_V1, 0x0001FFFE)
    a.add(R_TMP, R_ROM, R_TMP)
    a.ld16_phys(R_V0, R_TMP)
    a.bswap16(R_V0, R_V0)
    a.ret()
    a.label("mr16_slow")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_V1)
    a.mov(R_A0, R_M0)
    a.call("mem_r8")
    a.shli(R_M1, R_V0, 8)
    a.addi(R_A0, R_M0, 1)
    a.call("mem_r8")
    a.or_(R_V0, R_M1, R_V0)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- mem_r32(R_A0 = addr) -> R_V0 (big-endian u32; handles addr&3==2!) ---
    a.label("mem_r32")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_NE, "mr32_mac")
    a.cmpl(R_A0, 0x00F80000)
    a.br_cc(CC_AE, "mr32_flat_mmio")
    a.andl(R_V1, R_A0, 0x003FFFFE)
    a.br("mr32_ram_do")
    a.label("mr32_flat_mmio")
    a.cmpl(R_A0, 0x00F8000C)
    a.br_cc(CC_NE, "mr32_fm_hz")
    # 0x00F8000C: monotonic 32-bit timer tick (HW TSC >> 6 @ 13.438 MHz or PIT @ 1.193 MHz)
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.testi(R_V0, CFG_FLAG_HW_TSC)
    a.br_cc(CC_E, "mr32_fm_pit")
    a.emit_rd_hw_time(R_V0, R_V1, R_V2)
    a.ret()
    a.label("mr32_fm_pit")
    a.push_lr(R_LR)
    a.call("pit_read16")
    a.ld_st(R_V1, OFF_PIT_LAST)
    a.st_st(OFF_PIT_LAST, R_V0)
    a.sub(R_V1, R_V1, R_V0)
    a.andl(R_V1, R_V1, 0xFFFF)
    a.ld_st(R_V0, OFF_PIT_ACCUM)
    a.add(R_V0, R_V0, R_V1)
    a.st_st(OFF_PIT_ACCUM, R_V0)
    a.pop_lr_ret()
    a.label("mr32_fm_hz")
    a.cmpl(R_A0, 0x00F80010)
    a.br_cc(CC_NE, "mr32_fm_jb")
    a.ld_st(R_V1, OFF_CFG_FLAGS)
    a.testi(R_V1, CFG_FLAG_HW_TSC)
    a.br_cc(CC_E, "mr32_fm_pithz")
    a.movl(R_V0, HW_TSC_SHIFTED_HZ)
    a.ret()
    a.label("mr32_fm_pithz")
    a.movl(R_V0, PIT_HZ)
    a.ret()
    a.label("mr32_fm_jb")
    a.cmpl(R_A0, 0x00F80014)
    a.br_cc(CC_NE, "mr32_fm_zero")
    a.ld_st(R_V0, OFF_JIT_BLOCKS)
    a.ret()
    a.label("mr32_fm_zero")
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("mr32_mac")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mr32_rom")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mr32_slow")
    a.label("mr32_ram_do")
    a.add(R_V2, R_RAM, R_V1)
    a.testi(R_V2, 2)
    a.br_cc(CC_NE, "mr32_split")
    a.ld32_phys(R_V0, R_V2)
    a.bswap32(R_V0, R_V0)
    a.ret()
    a.label("mr32_rom")
    a.cmpl(R_V1, 0x00580000)
    a.br_cc(CC_AE, "mr32_slow")
    a.andl(R_V2, R_V1, 0x0001FFFE)
    a.add(R_V2, R_ROM, R_V2)
    a.testi(R_V2, 2)
    a.br_cc(CC_NE, "mr32_split")
    a.ld32_phys(R_V0, R_V2)
    a.bswap32(R_V0, R_V0)
    a.ret()
    a.label("mr32_split")
    a.ld16_phys(R_V0, R_V2)
    a.bswap16(R_V0, R_V0)
    a.shli(R_V0, R_V0, 16)
    a.addi(R_V2, R_V2, 2)
    a.ld16_phys(R_V3, R_V2)
    a.bswap16(R_V3, R_V3)
    a.or_(R_V0, R_V0, R_V3)
    a.ret()
    a.label("mr32_slow")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_V1)
    a.mov(R_A0, R_M0)
    a.call("mem_r16")
    a.shli(R_M1, R_V0, 16)
    a.addi(R_A0, R_M0, 2)
    a.call("mem_r16")
    a.or_(R_V0, R_M1, R_V0)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- mem_w16(R_A0 = addr, R_A1 = val) ---
    a.label("mem_w16")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_NE, "mw16_mac")
    a.andl(R_V1, R_A0, 0x003FFFFE)
    a.br("mw16_ram")
    a.label("mw16_mac")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mw16_slow")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mw16_ret")
    a.label("mw16_ram")
    a.bswap16(R_V0, R_A1)
    a.add(R_TMP, R_RAM, R_V1)
    a.st16_guest(R_TMP, R_V0)
    a.cmpi(R_JIT_EN, 0)
    a.br_cc(CC_E, "mw16_ret")
    a.shri(R_TMP, R_V1, 12)
    a.addl(R_TMP, R_TMP, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("mw16_ret")
    a.ret()
    a.label("mw16_slow")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_V1)
    a.mov(R_M1, R_A1)
    a.mov(R_A0, R_M0)
    a.shri(R_A1, R_M1, 8)
    a.call("mem_w8")
    a.addi(R_A0, R_M0, 1)
    a.mov(R_A1, R_M1)
    a.call("mem_w8")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- mem_w32(R_A0 = addr, R_A1 = val) ---
    a.label("mem_w32")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_NE, "mw32_mac")
    a.andl(R_V1, R_A0, 0x003FFFFE)
    a.br("mw32_ram")
    a.label("mw32_mac")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mw32_slow")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mw32_ret")
    a.label("mw32_ram")
    a.add(R_V2, R_RAM, R_V1)
    a.testi(R_V2, 2)
    a.br_cc(CC_NE, "mw32_split")
    a.bswap32(R_V0, R_A1)
    a.st32_guest(R_V2, R_V0)
    a.br("mw32_dirty")
    a.label("mw32_split")
    a.shri(R_V0, R_A1, 16)
    a.bswap16(R_V0, R_V0)
    a.st16_guest(R_V2, R_V0)
    a.addi(R_V2, R_V2, 2)
    a.bswap16(R_V0, R_A1)
    a.st16_guest(R_V2, R_V0)
    a.label("mw32_dirty")
    a.cmpi(R_JIT_EN, 0)
    a.br_cc(CC_E, "mw32_ret")
    a.shri(R_TMP, R_V1, 12)
    a.addl(R_TMP, R_TMP, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("mw32_ret")
    a.ret()
    a.label("mw32_slow")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_V1)
    a.mov(R_M1, R_A1)
    a.mov(R_A0, R_M0)
    a.shri(R_A1, R_M1, 16)
    a.call("mem_w16")
    a.addi(R_A0, R_M0, 2)
    a.mov(R_A1, R_M1)
    a.call("mem_w16")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- fetch16() -> R_V0 (fetches big-endian u16 at R_PC, advances R_PC += 2) ---
    a.label("fetch16")
    a.mov(R_A0, R_PC)
    a.addi(R_PC, R_PC, 2)
    a.br("mem_r16")                    # tail-call!

    # --- mem_read_sz(R_A0 = addr, R_A1 = size 1/2/4) -> R_V0 ---
    a.label("mem_read_sz")
    a.cmpi(R_A1, 1)
    a.br_cc(CC_E, "mem_r8")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_E, "mem_r16")
    a.br("mem_r32")

    # --- mem_write_sz(R_A0 = addr, R_A1 = val, R_A2 = size 1/2/4) ---
    a.label("mem_write_sz")
    a.cmpi(R_A2, 1)
    a.br_cc(CC_E, "mem_w8")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_E, "mem_w16")
    a.br("mem_w32")

    # --- vbl_tick() — called every OFF_VBL_EVERY guest instructions in Mac Plus mode ---
    a.label("vbl_tick")
    a.push_lr(R_LR)
    # Reload R_TICK
    a.ld_st(R_TICK, OFF_VBL_EVERY)
    # Tick VIA T1/T2 & keyboard countdown by VBL_EVERY
    a.ld_st(R_V0, OFF_VIA_T1_RUN)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "vt_t2")
    a.ld_st(R_V1, OFF_VIA_T1C)
    a.sub(R_V1, R_V1, R_TICK)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_GE, "vt_t1_st")
    a.ld_st(R_V2, OFF_VIA_IFR)
    a.ori(R_V2, R_V2, 0x40)
    a.st_st(OFF_VIA_IFR, R_V2)
    a.ld_st(R_V1, OFF_VIA_T1L)
    a.ld_st(R_V2, OFF_VIA_ACR)
    a.testi(R_V2, 0x40)
    a.br_cc(CC_NE, "vt_t1_st")
    a.addi(R_V3, 63, 0)
    a.st_st(OFF_VIA_T1_RUN, R_V3)
    a.label("vt_t1_st")
    a.st_st(OFF_VIA_T1C, R_V1)

    a.label("vt_t2")
    a.ld_st(R_V0, OFF_VIA_T2_RUN)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "vt_kbd")
    a.ld_st(R_V1, OFF_VIA_T2C)
    a.sub(R_V1, R_V1, R_TICK)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_GE, "vt_t2_st")
    a.ld_st(R_V2, OFF_VIA_IFR)
    a.ori(R_V2, R_V2, 0x20)
    a.st_st(OFF_VIA_IFR, R_V2)
    a.addi(R_V3, 63, 0)
    a.st_st(OFF_VIA_T2_RUN, R_V3)
    a.andl(R_V1, R_V1, 0xFFFF)
    a.label("vt_t2_st")
    a.st_st(OFF_VIA_T2C, R_V1)

    a.label("vt_kbd")
    a.ld_st(R_V0, OFF_KBD_CNT)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "vt_vbl_irq")
    a.sub(R_V0, R_V0, R_TICK)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_G, "vt_kbd_st")
    a.addi(R_V0, 63, 0)
    a.ld_st(R_V2, OFF_VIA_IFR)
    a.ori(R_V2, R_V2, 0x04)
    a.st_st(OFF_VIA_IFR, R_V2)
    a.label("vt_kbd_st")
    a.st_st(OFF_KBD_CNT, R_V0)

    a.label("vt_vbl_irq")
    # Optional real-time 60 Hz wall-clock VBL pacing:
    #   1) CFG_FLAG_HW_TSC: TM5800 64-bit HW TSC (RDCSR1 4e0:62/63 >> 6 = 13,438,281 Hz; 0 ISA I/O!)
    #      Also paces PS/2 i8042 polling at ~480 Hz (2.08 ms) so JIT doesn't hammer ISA 0x64 at 5-10 kHz!
    #   2) CFG_FLAG_REALTIME_VBL: 8254 PIT ch0 (1,193,182 Hz / 60 = 19,886 ticks/VBL)
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.testi(R_V0, CFG_FLAG_HW_TSC)
    a.br_cc(CC_E, "vt_poll_ps2_direct")
    a.emit_rd_hw_time(R_V0, R_V1, R_V2)  # R_V0 = HW TSC >> 6 (13,438,281 Hz)
    a.ld_st(R_V1, OFF_PS2_TSC_LAST)
    a.sub(R_V2, R_V0, R_V1)
    a.cmpl(R_V2, HW_TSC_TICKS_PER_PS2)
    a.br_cc(CC_B, "vt_tsc_vbl_chk")
    a.st_st(OFF_PS2_TSC_LAST, R_V0)
    a.push(R_V0)
    a.call("ps2_poll_mac")
    a.pop(R_V0)
    a.label("vt_tsc_vbl_chk")
    a.ld_st(R_V1, OFF_TSC_LAST)
    a.sub(R_V2, R_V0, R_V1)              # unsigned 32-bit elapsed ticks
    a.cmpl(R_V2, HW_TSC_TICKS_PER_VBL)
    a.br_cc(CC_AE, "vt_tsc_due")
    a.call("via_update_irq")             # still deliver pending keyboard/T1/T2 IRQs immediately!
    a.br("vt_done")
    a.label("vt_tsc_due")
    a.addl(R_V1, R_V1, HW_TSC_TICKS_PER_VBL)
    a.cmpl(R_V2, HW_TSC_TICKS_PER_VBL * 2)
    a.br_cc(CC_B, "vt_tsc_st")
    a.mov(R_V1, R_V0)                    # clamp after long blit so VBLs don't burst!
    a.label("vt_tsc_st")
    a.st_st(OFF_TSC_LAST, R_V1)
    a.br("vt_fire_vbl")

    a.label("vt_poll_ps2_direct")
    a.call("ps2_poll_mac")
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.label("vt_chk_pit")
    a.testi(R_V0, CFG_FLAG_REALTIME_VBL)
    a.br_cc(CC_E, "vt_fire_vbl")
    a.call("pit_read16")               # R_V0 = current 16-bit down-counter (0..65535)
    a.ld_st(R_V1, OFF_PIT_LAST)
    a.st_st(OFF_PIT_LAST, R_V0)
    a.sub(R_V1, R_V1, R_V0)
    a.andl(R_V1, R_V1, 0xFFFF)         # elapsed PIT ticks since last poll
    a.ld_st(R_V2, OFF_PIT_ACCUM)
    a.add(R_V2, R_V2, R_V1)
    a.cmpl(R_V2, PIT_TICKS_PER_VBL)
    a.br_cc(CC_AE, "vt_pit_due")
    a.st_st(OFF_PIT_ACCUM, R_V2)
    a.call("via_update_irq")           # still deliver any pending T1/T2/keyboard IRQ immediately!
    a.br("vt_done")
    a.label("vt_pit_due")
    a.addl(R_V2, R_V2, (-PIT_TICKS_PER_VBL) & MASK32)
    a.cmpl(R_V2, PIT_TICKS_PER_VBL * 2)
    a.br_cc(CC_B, "vt_pit_st")
    a.addi(R_V2, 63, 0)                # clamp after long blit/load so VBLs don't burst!
    a.label("vt_pit_st")
    a.st_st(OFF_PIT_ACCUM, R_V2)

    a.label("vt_fire_vbl")
    # Fire 60 Hz VBL IRQ (bit 1 = 0x02)
    a.ld_st(R_V2, OFF_VIA_IFR)
    a.ori(R_V2, R_V2, 0x02)
    a.st_st(OFF_VIA_IFR, R_V2)
    # Increment VBL count & 1 Hz RTC every 60 VBLs
    a.ld_st(R_V0, OFF_VBL_COUNT)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_VBL_COUNT, R_V0)
    a.ld_st(R_V1, OFF_VBL_SUB)
    a.addi(R_V1, R_V1, 1)
    a.cmpi(R_V1, 60)
    a.br_cc(CC_B, "vt_sub_st")
    a.addi(R_V1, 63, 0)
    a.ld_st(R_V2, OFF_RTC_SECS)
    a.addi(R_V2, R_V2, 1)
    a.st_st(OFF_RTC_SECS, R_V2)
    a.ld_st(R_V2, OFF_VIA_IFR)
    a.ori(R_V2, R_V2, 0x01)
    a.st_st(OFF_VIA_IFR, R_V2)
    a.label("vt_sub_st")
    a.st_st(OFF_VBL_SUB, R_V1)
    a.call("via_update_irq")
    a.call("mac_audio_vbl")

    # Blit Mac framebuffer: every 1 VBL (60 Hz!) in realtime/HW-TSC mode (tight dirty-rect -> silky 60 FPS cursor!), else every 15 VBLs
    a.ld_st(R_V0, OFF_VBL_COUNT)
    a.ld_st(R_V1, OFF_LOG_NEXT)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "vt_done")
    a.ld_st(R_V2, OFF_CFG_FLAGS)
    a.testi(R_V2, CFG_FLAG_REALTIME_VBL | CFG_FLAG_HW_TSC)
    a.br_cc(CC_E, "vt_step_15")
    a.addi(R_V1, R_V0, 1)
    a.br("vt_step_st")
    a.label("vt_step_15")
    a.addi(R_V1, R_V0, 15)
    a.label("vt_step_st")
    a.st_st(OFF_LOG_NEXT, R_V1)
    a.call("mac_fb_blit")
    # Emit compact COM1 heartbeat: "MAC:V=<vbl> PC=<pc> S=<sony> R=<rd>\r\n"
    a.emit_com1_lit_str("MAC:V=")
    a.ld_st(R_A0, OFF_VBL_COUNT)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" PC=")
    a.mov(R_A0, R_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" S=")
    a.ld_st(R_A0, OFF_SONY_OPS)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" R=")
    a.ld_st(R_A0, OFF_SONY_RD)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" AP=")
    a.movl(R_A0, 0x0910)
    a.call("mem_r32")
    a.mov(R_A0, R_V0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" SB=")
    a.movl(R_A0, 0x0824)
    a.call("mem_r32")
    a.mov(R_A0, R_V0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" FB0=")
    a.ld_st(R_A0, OFF_FB_MAC_ADDR)
    a.call("mem_r32")
    a.mov(R_A0, R_V0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" D7=")
    a.ld_st(R_A0, OFF_D0 + 28)
    a.call("com1_hex32")
    a.cmpi(R_JIT_EN, 0)
    a.br_cc(CC_E, "vt_nl")
    a.emit_com1_lit_str(" JB=")
    a.ld_st(R_A0, OFF_JIT_BLOCKS)
    a.call("com1_hex32")
    a.label("vt_nl")
    a.emit_com1_lit_str("\r\n")

    a.label("vt_done")
    a.pop_lr_ret()
