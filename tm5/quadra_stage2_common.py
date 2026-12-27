#!/usr/bin/env python3
"""Shared contract for the native (Stage-2, TM5800) Macintosh Quadra 800 platform.

The native platform is split across two emitter modules that plug into the 68040 core
(`m68k040_stage2.py`, `build_m68k040_binary(..., platform_emit=...)`):

  quadra_stage2_sys.py  ("SYS")  memory map / phys_* dispatch / phys_map_page, GLUE IRQ,
                                 djMEMC, IOSB, machine ID, SONIC PROM, NuBus + unassigned
                                 bus errors, VIA1 (6522 timers, RTC/PRAM, ADB keyboard+mouse
                                 fed from the VAIO i8042 PS/2 ports, 60 Hz / 1 Hz), VIA2,
                                 platform_init / platform_poll, the platform clock.
  quadra_stage2_io.py   ("IO")   ESP 53C96 + pseudo-DMA + SCSI hard disk (IDE backend),
                                 DAFB video regs + CLUT + VBL + framebuffer blit to the host
                                 linear framebuffer, EASC/ASC (register/FIFO/timing model),
                                 SONIC (registers, no network), SCC, SWIM stubs.

Behavioral spec = the Python model (`quadra.py`, `quadra_periph.py`, `quadra_scsi.py`,
`quadra_core.py`), itself a port of QEMU's q800. Implement what Mac OS (ROM F1ACAD13 +
System 7.5.3) actually exercises; keep the same register-level behavior as the Python model
for everything you implement.

Everything below is the contract between SYS, IO and the integrator. Change it only by
editing this file (and say so in your report).
"""

from __future__ import annotations

import struct

# ---------------------------------------------------------------------------
# Host (x86-physical) memory layout — guest-visible memory lives in VAIO DRAM.
#
# VAIO usable DRAM below the ACPI tables (0x06EF0000; builders keep a safe margin at
# 0x06E00000) is 0x00100000..0x06E00000 (109 MiB).  64 MiB of guest RAM at 0x01000000
# leaves room for all host-side Quadra blobs with no overlap:
#
#   0x00010000..0x00010080  boot config (64 B Mac block + 64 B QCFG + QSYS)
#   0x00100000..0x00200000  1 MiB Quadra ROM (Mac boot) / unused (ROM-free q800 boot)
#   0x00200000..0x00600000  4 MiB DAFB VRAM (guest PA 0xF9000000..0xF93FFFFF)
#   0x00600000..0x00A00000  4 MiB IO-owned FB shadow (blit diffing)
#   0x00A00000..0x00A02000  USB HID OHCI queues (bounded 8 KiB DMA region owned by the loader; quadra_stage2_usb)
#   0x01000000..0x05000000  64 MiB guest RAM (guest PA 0x00000000..0x03FFFFFF)
#   0x05000000..0x06800000  relocated x86 loader ELF (agent upload limit 24 MiB)
#   0x06900000..0x06A00000  Stage-2 package high slot (max 1 MiB; low slot 0x20000 when it fits)
#
# All of it is below 0x06E00000 (< VAIO ACPI tables at 0x06EF0000, TOM 0x07000000).
# ---------------------------------------------------------------------------
Q_GUEST_RAM_PA = 0x01000000      # guest RAM (big-endian byte order), up to Q_GUEST_RAM_MAX
Q_GUEST_RAM_MAX = 64 << 20       # 64 MiB (guest PA 0x00000000..0x03FFFFFF)
Q_GUEST_ROM_PA = 0x00100000      # 1 MiB Quadra ROM image (F1ACAD13), loaded by the loader
Q_GUEST_ROM_SIZE = 1 << 20
Q_GUEST_VRAM_PA = 0x00200000     # 4 MiB DAFB VRAM (guest PA 0xF9000000..0xF93FFFFF)
Q_GUEST_VRAM_SIZE = 4 << 20
Q_IO_FB_SHADOW_PA = 0x00600000   # 4 MiB IO-owned host DRAM: shadow of the displayed VRAM (blit diffing)
Q_USB_HID_PA = 0x00A00000        # 0x2000-byte OHCI/USB HID queue region left by the loader (quadra_stage2_usb)
Q_USB_HID_SIZE = 0x2000
# Stage-2 package (descriptor + code) as the loader leaves it for Stage-1: 0x00020000 while it fits below the
# VGA hole at 0xA0000, else here (above the relocated x86 loader ELF at 0x05000000..0x06800000, below ACPI).
# Used by the VAIO builders and the emulator harness alike (cms_mod_loader.stage2_pkg_guest_pa).
Q_STAGE2_PKG_HIGH_PA = 0x06900000


def quadra_stage2_pkg_pa(pkg_len: int, cfg_len: int, rom_len: int = Q_GUEST_ROM_SIZE,
                         *, ram_size: int | None = None) -> int:
    """Guest PA for a Stage-2 package of `pkg_len` bytes, checked against the Quadra payload slots."""
    from cms_mod_loader import check_stage2_pkg_placement, stage2_pkg_guest_pa

    pa = stage2_pkg_guest_pa(pkg_len, Q_STAGE2_PKG_HIGH_PA)
    check_stage2_pkg_placement(pa, pkg_len, quadra_payload_regions(cfg_len, rom_len, ram_size=ram_size))
    return pa


def quadra_payload_regions(cfg_len: int, rom_len: int = Q_GUEST_ROM_SIZE,
                           *, ram_size: int | None = None) -> dict[str, tuple[int, int]]:
    size = Q_GUEST_RAM_MAX if ram_size is None else ram_size
    return {
        "boot config": (0x00010000, 0x00010000 + cfg_len),
        "Quadra ROM": (Q_GUEST_ROM_PA, Q_GUEST_ROM_PA + rom_len),
        "VRAM": (Q_GUEST_VRAM_PA, Q_GUEST_VRAM_PA + Q_GUEST_VRAM_SIZE),
        "FB shadow": (Q_IO_FB_SHADOW_PA, Q_IO_FB_SHADOW_PA + Q_GUEST_VRAM_SIZE),
        "USB HID transfers": (Q_USB_HID_PA, Q_USB_HID_PA + Q_USB_HID_SIZE),
        "guest RAM": (Q_GUEST_RAM_PA, Q_GUEST_RAM_PA + size),
    }

# ---------------------------------------------------------------------------
# Guest (68040 physical) memory map — must match quadra.py / QEMU q800.
# ---------------------------------------------------------------------------
GPA_ROM = 0x40800000             # ROM, alias at 0x40000000
GPA_ROM_ALIAS = 0x40000000
GPA_IO = 0x50000000              # 0x40000-byte I/O slice, repeated up to 0x54000000
GPA_IO_SLICE = 0x00040000
GPA_IO_END = 0x54000000
GPA_MACHINE_ID = 0x5FFFFFFC      # reads 0xA55A2BAD
GPA_VIDEO = 0xF9000000           # slot 9 standard space: VRAM at +0, DAFB regs at +0x800000

# Offsets inside the I/O slice (owner in brackets)
IO_VIA1 = 0x00000                # [SYS] 0x2000
IO_VIA2 = 0x02000                # [SYS] 0x2000
IO_SONIC_PROM = 0x08000          # [SYS] (system-level ROM region at 0x50008000)
IO_SONIC = 0x0A000               # [IO]
IO_SCC = 0x0C020                 # [IO]  (+ alias at 0x0C000)
IO_DJMEMC = 0x0E000              # [SYS]
IO_ESP = 0x10000                 # [IO]  it_shift 4
IO_ESP_PDMA = 0x10100            # [IO]
IO_ASC = 0x14000                 # [IO]
IO_IOSB = 0x18000                # [SYS]
IO_SWIM = 0x1E000                # [IO]

# ---------------------------------------------------------------------------
# CMS RAM: platform-owned 0x00B00000..0x00BFFFFF (the core owns everything else).
# ---------------------------------------------------------------------------
Q_PLAT_BASE = 0x00B00000
Q_SYS_STATE = 0x00B00000         # SYS state, 0x00B00000..0x00B1FFFF (128 KiB, incl. PRAM, ADB queues)
Q_IO_STATE = 0x00B20000          # IO state,  0x00B20000..0x00B7FFFF (384 KiB, incl. SCSI sector buffers)
Q_SHARED = 0x00B80000            # shared block (below), 0x00B80000..0x00B80FFF
Q_RESERVED = 0x00B81000          # 0x00B81000..0x00BFFFFF integrator-reserved
Q_HUD_STATE = 0x00B81000         # diagnostic HUD state (quadra_stage2_hud.py), 0x00B81000..0x00B81FFF

# Shared block offsets (u32 each, relative to Q_SHARED)
SH_CFG_FLAGS = 0x00              # copy of QCFG flags
SH_NOW_LO = 0x04                 # platform clock (ns), refreshed by SYS at every platform_poll
SH_NOW_HI = 0x08
SH_GLUE_IPR = 0x0C               # GLUE pending-input bitmap (SYS)
SH_VIA2_IN = 0x10                # VIA2 input-line levels owned by IO devices (see VIA2_IN_*)
SH_POLLS = 0x14                  # number of platform_poll calls (debug)
SH_DIRTY_VRAM = 0x18             # nonzero if VRAM was written since last blit (IO sets; SYS may set)

# ---------------------------------------------------------------------------
# Platform registers: r20..r23, r25 are platform-owned (the core never touches them).
# ---------------------------------------------------------------------------
QR_RAM = 20                      # = Q_GUEST_RAM_PA (set in platform_init, never changed)
QR_ROM = 21                      # = Q_GUEST_ROM_PA
QR_SHARED = 22                   # = Q_SHARED
QR_SPARE0 = 23                   # SYS-owned scratch that survives across calls (document use)
QR_SPARE1 = 25                   # IO-owned  scratch that survives across calls (document use)

# ---------------------------------------------------------------------------
# Cross-module labels (all follow the core's platform register contract: may clobber r0,
# R_V0..R_V5, R_TMP, R_TMP2, R_A0..R_A2, R_LR if they call; preserve everything else).
# ---------------------------------------------------------------------------
# Provided by SYS, used by IO:
#   plat_now            -> R_V0 = ns lo, R_V1 = ns hi (64-bit platform clock; see QCFG_F_TSC_CLOCK)
#   glue_set_irq        R_A0 = GLUE input (GLUE_IN_*), R_A1 = level 0/1
#   via2_set_in         R_A0 = VIA2 input (VIA2_IN_*), R_A1 = level 0/1 (edge semantics per quadra.py)
#                       IO always passes the *device output* level (1 = asserted, exactly the value
#                       the Python device passes to its IRQ.set()); SYS applies the q800 wiring:
#                       ESP IRQ/DRQ are irq_invert()ed into VIA2 CB2/CA2, NUBUS_VIDEO goes through
#                       Q800VIA2._nubus_irq_request(6, level). IO may repeat a level (idempotent).
#   glue_set_irq        likewise: R_A1 = the device's IRQ.set() level (GLUE does the routing).
# Provided by IO, used by SYS (called from SYS's phys_* decode with offset inside the device):
#   io_init                                  (from platform_init, after SYS init)
#   io_poll                                  (from platform_poll; run timers/FIFOs/VBL/blit pacing)
#   esp_rd  / esp_wr     R_A0 = byte offset in ESP region (0..0xFF), R_A1 = value (wr), R_A2 = size
#   pdma_rd / pdma_wr    R_A0 = offset, R_A1 = value, R_A2 = size (1/2/4)   -> R_V0 for reads
#   asc_rd  / asc_wr     (0x14000 region, size 0x1000 like QEMU)
#   sonic_rd/ sonic_wr   (0x0A000 region)
#   scc_rd  / scc_wr     (0x0C000..0x0C03F incl. alias)
#   swim_rd / swim_wr    (0x1E000 region)
#   dafb_rd / dafb_wr    R_A0 = offset in DAFB register space (GPA_VIDEO + 0x800000 + off)
#   vram_written         optional: SYS calls it on slow-path VRAM writes (IO may use direct-map
#                        + periodic full/dirty scan instead; then make this a no-op)
#   io_next_deadline     optional (IO provides it): -> R_V0 = lo, R_V1 = hi of the earliest pending
#                        IO timer deadline in platform-clock ns (0xFFFFFFFF/0xFFFFFFFF = none), so
#                        SYS can poll exactly at device deadlines for -icount lockstep.
# Provided by the HUD module (quadra_stage2_hud.py, emitted with IO; stubbed otherwise):
#   hud_init                                 (from platform_init, after io_init)
#   hud_poll                                 (from platform_poll after io_poll; preserves R_F*/R_M*/R_T*)
# IO handlers never raise bus errors; SYS does all decode-level bus errors.
# Reads return the value zero-extended in R_V0; multi-byte register values are big-endian as
# seen by the guest (i.e. R_V0 holds the numeric value).

# GLUE inputs (q800-glue.c GLUE_IRQ_IN_*)
GLUE_IN_VIA1 = 0
GLUE_IN_VIA2 = 1
GLUE_IN_SONIC = 2
GLUE_IN_ESCC = 3
GLUE_IN_NMI = 4
GLUE_IN_ASC = 5

# VIA2 inputs driven by IO (mac_via.c q800 VIA2 wiring)
VIA2_IN_SCSI_DATA = 0            # ESP DRQ  (inverted/negative-edge per q800.c)
VIA2_IN_SCSI = 1                 # ESP IRQ  (inverted/negative-edge per q800.c)
VIA2_IN_ASC = 2                  # from GLUE classic-mode ASC routing
VIA2_IN_NUBUS_VIDEO = 3          # DAFB VBL (slot 9 "INTVIDEO" nubus irq)
VIA2_IN_NUBUS_9 = 4              # SONIC in classic mode (GLUE_IRQ_NUBUS_9)

# ---------------------------------------------------------------------------
# Boot config: the 68000-era 64-byte block at MAC_CONFIG_GUEST_ADDR (0x00010000) is kept
# (mode, flags, fb_phys, fb_stride, ...); the Quadra extension block follows at +0x40.
# ---------------------------------------------------------------------------
QCFG_ADDR = 0x00010040
QCFG_MAGIC = 0x51445241          # "QDRA"
QCFG_F_TSC_CLOCK = 1 << 0        # platform clock from the TM5800 TSC (real time); else from the
                                 # retired-instruction count * ns_per_insn (deterministic,
                                 # comparable with quadra.py / QEMU -icount)
QCFG_F_QEMU_EXIT = 1 << 1        # allow isa-debug-exit on fatal errors (emulator runs)
QCFG_F_COM1_TRACE = 1 << 2       # verbose device trace on COM1
QCFG_F_FB = 1 << 3               # blit the Mac framebuffer to the host linear framebuffer
QCFG_F_PS2 = 1 << 4              # poll the i8042 for keyboard/mouse
QCFG_F_AUDIO = 1 << 5            # play EASC output through the ALi M5451 (VAIO only, optional)
QCFG_F_HUD = 1 << 6              # on-screen diagnostic HUD in the host framebuffer's left border
                                 # (quadra_stage2_hud.py; needs QCFG_F_FB)
QCFG_F_BOOTREC = 1 << 7          # show the boot recorder (quadra_stage2_bootrec.py, JIT builds; needs QCFG_F_FB)
QCFG_F_NO_ROM = 1 << 8           # ROM-free direct boot (q800 Dross): keep reset vectors from guest RAM;
                                 # platform_init must not copy the (absent) ROM's vectors over RAM[0..7]

# Parameter RAM preset for `build_quadra_stage2_binary(addr32=True)` (vaio_quadra_boot's default):
# valid, with the settings the ROM writes when it finds PRAM empty, plus 32-bit addressing (byte
# 0x8A, the Memory control panel's choice).  The ROM default is 24-bit addressing: the Mac then uses
# 8 MiB of its RAM however much is fitted, which leaves the Finder about 180 KiB on a full system;
# an extension on sys753-working.hda ignores the resulting memFullErr and copies through a NULL
# handle over low memory (same crash in qemu-system-m68k -M q800).
PRAM_32BIT_ADDR = 0x8A
PRAM_32BIT = 0x05
PRAM_ADDR32 = {
    0x08: bytes.fromhex("138800CC") + b"NuMc",                   # "NuMc": extended PRAM is valid
    0x10: bytes.fromhex("A8000000CC0ACC0A0000000000026300"),     # 0xA8: the classic 20 bytes are valid
    0x76: bytes.fromhex("0001FFFFFFDF"),                         # default OS, startup device (SCSI ID 0)
    PRAM_32BIT_ADDR: bytes([PRAM_32BIT]),
}


def pram_addr32() -> bytes:
    """The 256-byte image of `PRAM_ADDR32`."""
    pram = bytearray(256)
    for off, data in PRAM_ADDR32.items():
        pram[off:off + len(data)] = data
    return bytes(pram)


# disk_mode values
QDISK_NONE = 0
QDISK_IDE_SLAVE = 2              # emulator: whole raw .hda on IDE primary slave (drive 0xF0)
QDISK_IDE_MASTER = 3             # emulator: whole raw .hda on IDE primary master (drive 0xE0)
QDISK_EXTENTS = 4                # VAIO: D:\\dross\\quadra.hda via VaioExtentTable @ 0x0001F000


def build_quadra_config(
    *,
    flags: int,
    ram_size: int = Q_GUEST_RAM_MAX,
    ns_per_insn: int = 32,
    disk_mode: int = QDISK_NONE,
    disk_blocks: int = 0,
    fb_phys: int = 0,
    fb_stride: int = 0,
    fb_width: int = 0,
    fb_height: int = 0,
    mac_width: int = 640,
    mac_height: int = 480,
    mac_depth: int = 8,
    tsc_hz: int = 860_050_000,
    max_insns: int = 0,
) -> bytes:
    """Pack the 64-byte Quadra extension config block placed at QCFG_ADDR."""
    return struct.pack(
        "<16I",
        QCFG_MAGIC,
        flags,
        ram_size,
        ns_per_insn,
        disk_mode,
        disk_blocks,
        fb_phys,
        fb_stride,
        fb_width,
        fb_height,
        mac_width,
        mac_height,
        mac_depth,
        tsc_hz,
        max_insns,
        0,
    )


# Offsets of the fields above inside QCFG (u32 each)
QCFG_OFF = {
    "magic": 0x00, "flags": 0x04, "ram_size": 0x08, "ns_per_insn": 0x0C, "disk_mode": 0x10,
    "disk_blocks": 0x14, "fb_phys": 0x18, "fb_stride": 0x1C, "fb_width": 0x20,
    "fb_height": 0x24, "mac_width": 0x28, "mac_height": 0x2C, "mac_depth": 0x30,
    "tsc_hz": 0x34, "max_insns": 0x38,
}
