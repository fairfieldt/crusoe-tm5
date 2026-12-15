#!/usr/bin/env python3
"""Run the recovered TM5800 instruction-store install and x86 reset interpreter.

Explicit entry points with discontinuous register seeds between startup routines.
The emulators execute captured native words for every guest instruction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from cms_frontend import baseline, check
from tm5 import (CMOS, CODE, CPU, DRAM, FP, GUEST, IO, IRAM, IRAM_BASE, IRAM_IMAGE, ISA, LINK,
                 LOCAL, PCI, POOL_BASE, POOL_END,
                 POOL_PAGES, PUBLISHED, RAM, EventSink, Stop, trace_line)
from tm5_boot import Board

# Stable configuration window only. The RTC time differs between the captures.
CONFIG = bytes.fromhex(
    "00edf00503800200fc0100004634d647"
    "34d68798c0c0ff9fff01000000a40be6"
    "00fc20c49713ff07780b60e00ae40700"
    "00180c00000000002163fd0bf80b0044"
    "000000000000000000000040180c0000"
    "00c0c300462780140000000000000000"
    "000000000000000000000000c53a118e"
)


def image(directory):
    return baseline(directory) + (directory / "transmeta-system-rom-20261213.bin").read_bytes()


def install(board, trace=None):
    c = board.cpu(0x11ADD0, {}, trace=trace, sony=True)
    c.run((0x11AE10,))
    pairs = sorted((i, v) for (k, i), v in c.csrs.items() if k == IRAM)
    check([i for i, _ in pairs] == list(range(1002)), "IRAM ranges")
    data = b"".join(struct.pack("<Q", v) for _, v in pairs)
    check(data == c.mem.read(RAM, 0x1757E0, 0x1F50), "IRAM contents")
    check(not c.pending, "IRAM pending stores")
    return c


def pci_reset(bios):
    """Only the observed selectors. Table values are applied by the guest."""
    pmu, isa = 0x80008800, 0x80003800
    # M7101 register set accessed through Phoenix's POST 0F table.
    initial = {pmu + i: 0 for i in (
        *range(0x40, 0x55), 0x63, 0x66, 0x67,
        *range(0x6B, 0x74), *range(0x75, 0x7A), 0x7B, 0x7F, 0x80, 0x81,
        0x84, *range(0x98, 0x9C), 0xB1, 0xB3, 0xB4, 0xB7, 0xB8, 0xBB, 0xBF, 0xC0, 0xD1,
        0xC2, 0xC4, 0xE0, 0xE1, 0xE2, 0xE3, 0xF0)}
    # Configuration headers matching the i386 fixture. CMS supplies host
    # bridge functions 0..2 itself. External IDSELs without a responder
    # return all ones during enumeration.
    ide, vga = 0x80008000, 0x80006000
    devices = {isa: (0x153310B9, 0x02000000, 0x06010000, 0x00800000),
               vga: (0x11111234, 0, 0x03000002, 0),
               ide: (0x522910B9, 0x02800000, 0x0101A0C4, 0),
               pmu: (0x710110B9, 0, 0, 0)}
    for base, values in devices.items():
        initial.update((base + i, byte) for i, byte in enumerate(struct.pack("<4I", *values)))
    for base in (vga, ide):
        initial.update((base + i, 0) for i in range(0x10, 0x40))
    initial.update({vga + 0x10: 8, ide + 0x20: 1, ide + 0x21: 0x14, ide + 0x3D: 1,
                    ide + 0x50: 3, ide + 0x53: 0x8B})
    for fn in range(256):
        base = 0x80000000 | fn << 8
        if base not in devices:
            initial.update((base + i, 255) for i in range(4))
    handlers = {(0x6E66, 0x6E69): pmu, (0x606D, 0x6073): isa}
    for read, write, index, _, _ in struct.iter_unpack("<HHBBB", bios[0x7500F:0x75119]):
        check((read, write) in handlers, "unknown Phoenix PCI handler")
        initial[handlers[read, write] + index] = 0
    # Match the QEMU bridge backing the i386 machine, not a silicon reset dump.
    initial.update({isa + 0x60: 0x80, isa + 0x61: 0x80, isa + 0x77: 12, isa + 0x78: 2})
    # G f359e accesses 6d. G f370f holds another table with 4- and
    # 9-byte records. The two-byte handler pointers are at +8 and +10.
    check(bios[0x73717:0x7371B] == bytes.fromhex("6d607360"), "ISA handlers")
    pos = 0x73721
    while pos < 0x7378C:
        kind, index = bios[pos:pos+2]
        check(kind in (1, 2), "ISA record")
        initial[isa + index] = 0x80 if index == 0x70 else initial.get(isa + index, 0)
        pos += 4 if kind == 1 else 9
    check(pos == 0x7378C, "ISA table end")
    initial[pmu + 0xB5] = 0x0E  # Same as vaio_pmu_reset in the shared QEMU header.
    initial[pmu + 0x41] = 0x40
    initial.update({isa + 0x74: 0, pmu + 0xDC: 0, pmu + 0xDD: 0})
    for addr in (isa + 0x6E, isa + 0x6F, pmu + 0x5A, *(pmu + i for i in range(0xA8, 0xAC))):
        initial.setdefault(addr, 0)
    for base in (isa, ide):
        initial.update((base + 0x2C + i, byte) for i, byte in enumerate(bytes.fromhex("4d10ec80")))
    for base in (pmu + 0x2C, vga + 0x4C):
        initial.update((base + i, 0) for i in range(4))
    return {(PCI, key): value for key, value in initial.items()}


def host_reset():
    """TM5800 profile in A1E28..A1EF0. See the three XP PCI functions."""
    data = bytearray(0x300)
    for i in range(3):
        base = i << 8
        struct.pack_into("<I", data, base, 0x03951279 + (i << 16))
        struct.pack_into("<I", data, base + 8, 0x05000000 if i else 0x06000002)
        data[base + 14] = 0x80
    data[4] = 6
    data[0x59] = 0x0F
    for offset in (0x1A0, 0x1F0):
        struct.pack_into("<II", data, offset, 0x80805046, 0x46)
    return data


# Post-setup fixtures, not silicon reset defaults. See CMS-FRONTEND.md.
NATIVE_CONFIG = (0x40190188, 0x000E0000, 0x04381AD6)
# N51F60..51F70. The ROM bootstrap probes keep their original scratch
# address. The interpreter needs the relocated copy for the DRAM remap.
OEM = 0xEFF000


def native_config(text):
    if len(text) not in (26, 35, 53) or not re.fullmatch(r"[0-9A-Fa-f]{8}(:[0-9A-Fa-f]{8}){2,5}", text):
        raise argparse.ArgumentTypeError("expected 8 hex digits each for 045c:047c:049c[:04bc[:043c:041c]]")
    return tuple(int(word, 16) for word in text.split(":"))


def reset_interpreter(board, bios, installer, trace=None, *, selector=0, config=NATIVE_CONFIG):
    """Inputs from b36f8, b3d68..b3f78, plus reset and empty-cache assumptions."""
    csrs = {(0x740, 0x7F8): selector, (0x460, 0): 2, (0x460, 17): 0xF000, (0x460, 25): 0xFFFF,
            (0x460, 33): 1, (0x460, 59): 0,
            (LOCAL + 4, 0x49): 0, (LOCAL + 5, 0xE4): 0, (LOCAL + 4, 0x39): 0,
            (LOCAL + 5, 0x5F): 0x27C000,
            (LOCAL + 5, 0x60): 112 << 20,
            (LOCAL + 5, 0x62): 0x284000,
            (0x4E0, 62): 0,  # One tick per interpreter bundle from seeded reset.
            (LOCAL + 4, 0x6F): 0,
            (LOCAL + 4, 0x70): 0,
            (LOCAL + 4, 0x4C): 0,
            (LOCAL + 4, 0x0): 0,
            (LOCAL + 5, 0x30): 0x400,
            (LOCAL + 5, 0x31): 0x0,
            (LOCAL + 4, 0x24): 0,  # B49E0 clears the translation-list anchor.
            (LOCAL + 4, 0x31): 0xB52B0 >> 3,  # B8F50, B8F90, B8FB0.
            (LOCAL + 5, 0x80): 0x17F6C4, (LOCAL + 5, 0x81): 13,
            (LOCAL + 5, 0xAE): 0, (LOCAL + 5, 0x23): 0x60000010,
            (LOCAL + 5, 0x24): 0, (LOCAL + 6, 2): 0, (0x5E0, 0): 0,
            (0x460, 35): 0, (0x4B0, 0): 0, (LOCAL + 5, 0xAD): 0,
            (LOCAL + 5, 0x1D): 0x1CC360, (LOCAL + 5, 0x63): 0x10000,
            (0x5E0, 55): 0x1078, (0x460, 36): 0, (LOCAL + 5, 0x64): 0,
            (LOCAL + 5, 0x65): 0, (LOCAL + 5, 0x1E): 0x1078, (LOCAL + 5, 0x26): 0,
            (LOCAL + 5, 0x28): 0, (LOCAL + 5, 0x3A): 0, (LOCAL + 5, 0x99): 0,
            (LOCAL + 5, 0xDE): 1, (LOCAL + 5, 0xDF): 1,
            (LOCAL + 5, 0xE0): 1, (LOCAL + 5, 0xE1): 1, (0x460, 8): 0x400A}
    csrs.update((key, v) for key, v in installer.csrs.items() if key[0] == IRAM)
    csrs.update({(CMOS, i): v for i, v in enumerate(CONFIG, 0x10)})
    # Static 2026-12-15 01:15:48 BCD fixture from the i386 comparison trace.
    csrs.update({(CMOS, i): v for i, v in enumerate(bytes.fromhex("4800150001000315122626"))})
    csrs[CMOS, 0x0B] = 2  # MC146818 24-hour format, no enabled interrupts.
    csrs[CMOS, 0x0C] = 0
    csrs[CMOS, 0x0D] = 0x80  # MC146818 valid RAM and time bit.
    csrs[CMOS, 0x0E] = csrs[CMOS, 0x0F] = 0
    csrs[FP, 1], csrs[FP, 2] = 0x37F, 0
    # B3ED0..B40B0 initialize ES, CS, SS, DS, FS, GS, GDTR and IDTR.
    for i in range(16, 22):
        csrs[0x460, i] = 0xF000 if i == 17 else 0
        csrs[0x460, i + 8] = 0xFFFF
        csrs[0x4E0, i] = 0x93
    csrs[0x460, 30] = csrs[0x460, 31] = csrs[0x460, 34] = 0xFFFF
    csrs[0x4E0, 30] = csrs[0x4E0, 31] = 0
    # N 99450..99480 LIDT writes the real-mode interrupt table pair.
    csrs[LOCAL + 5, 0x44] = 0
    csrs[LOCAL + 5, 0xE2] = 0  # Cleared by N A22F0 and B44F8.
    csrs[LOCAL + 5, 0x45] = 0xFFFF
    csrs[LOCAL + 5, 0x53] = 0x9B
    # N B3ED0..B4010. r7 = 0x93 - 17.
    csrs[0x4E0, 22] = csrs[0x4E0, 23] = 0x82
    csrs[LOCAL + 5, 0x3E] = 0xFFFF
    csrs[0x460, 23] = csrs[LOCAL + 5, 0x9E] = 0
    csrs[LOCAL + 5, 0x3F] = csrs[LOCAL + 5, 0x40] = 0
    csrs[LOCAL + 5, 0x41] = 0xFFFF
    csrs[LOCAL + 5, 0x42] = 0x8B
    csrs.update(((LOCAL + 4, i), 0) for i in range(0x4D, 0x51))
    csrs.update(pci_reset(bios))
    # B3B38, B3BA0 and ED640..ED698 use this allocator upper bound.
    csrs[LOCAL + 4, 0x22] = OEM
    csrs[LOCAL + 4, 0x23] = 112 << 20
    csrs[LOCAL + 5, 0xAB] = 0x219BD0
    csrs[LOCAL + 5, 0xAC] = 0x221BC8
    csrs[LOCAL + 6, 0x31] = csrs[LOCAL + 6, 0x39] = 0
    csrs[LOCAL + 5, 0x7E] = csrs[LOCAL + 5, 0x82] = 0
    csrs[LOCAL + 5, 0xA4] = csrs[0x4E0, 48] = 0x04000000 >> 2
    csrs[LOCAL + 6, 8] = 0  # Unobserved fault information on this software trap.
    csrs[LOCAL + 6, 0x59] = installer.csrs[LOCAL + 6, 0x59]
    # N 112F18..113180, N 116A38. Only observed fields. Command bit
    # 1 set matches the bridge profile initialized by CMS.
    latency = board.flash[0x7BE00 + 0x20A]
    csrs[LOCAL + 6, 3] = latency << 24 | 0x880000
    csrs[LOCAL + 6, 0x2B] = 0x200
    csrs[LOCAL + 6, 0x3B] = 0x092266A6
    csrs[LOCAL + 6, 0x67] = 0x400  # PCI idle at 122DB0.
    csrs[LOCAL + 6, 0x76] = 0  # Empty state from N116C38, before any writes via N A0330.
    csrs[LOCAL + 6, 0x63] = 0x01060003 | (board.flash[0x7E409] << 8)  # N112F60..113278.
    csrs[LOCAL + 6, 0x45C], csrs[LOCAL + 6, 0x47C], csrs[LOCAL + 6, 0x49C] = config[:3]
    if len(config) >= 4:
        csrs[LOCAL + 6, 0x4BC] = config[3]
    # The machine-specific ID is deliberately synthetic unless supplied.
    csrs[LOCAL + 6, 0x43C], csrs[LOCAL + 6, 0x41C] = config[4:] or (0, 0)
    # Timebase high half and scratch words saved/restored by N1271F0.
    csrs[0x4E0, 63] = 0
    for i in range(10, 29):
        csrs[LOCAL + 5, i] = 0
    # B40D8..B4110 initializes x86 DR0..3, DR6 and DR7.
    for i in range(0x29, 0x2E):
        csrs[LOCAL + 5, i] = 0
    csrs[LOCAL + 5, 0x2F] = 0xFFFF0FF0
    # Two provisional empty DRAM limits. N A3D18..20 programs them.
    csrs[LOCAL + 6, 7] = csrs[LOCAL + 6, 15] = 0
    csrs[LOCAL + 6, 0x15] = 0x480  # Second idle DRAM channel.
    csrs[LOCAL + 5, 0xA2] = csrs[LOCAL + 4, 0x57] = 0
    csrs[LOCAL + 5, 0xDD] = 0
    csrs[0x560, 12] = 0x2A00 & 0xFFFFF5FF
    csrs[0x560, 54] = 6  # Same fixture as the reset probe.
    c = board.cpu(0x109B20, {1: 0, 2: 0x543, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0,
                             8: 0xFFF0, 9: 0, 10: 0, 11: 0xFFFF0000, 12: 0,
                             13: 0, 14: 0, 15: 0, 17: 0, 22: 1, 23: 0},
                  csrs=csrs, trace=trace, sony=True, oem=OEM)
    c.mem.map(GUEST, 0xFFF80000, bios)
    c.mem.map(GUEST, 0xE0000, bios[-0x20000:])
    c.mem.map(RAM, 0, bytes(0x80))
    c.mem.map(RAM, 0xFFC, bytes(4))  # F13E0 when the list at 256418 is empty.
    c.mem.map(RAM, 0x1CA360, bytes(0x2000))
    c.mem.map(RAM, 0x1C9504, bytes(20))
    c.mem.map(RAM, 0x1AA830, bytes(0x1B0D70 - 0x1AA830))
    c.mem.map(RAM, 0x1CC360, bytes(0x20A614 - 0x1CC360))
    c.mem.map(RAM, 0x222104, bytes(0x40))
    c.mem.map(RAM, 0x222208, bytes(4))
    c.mem.map(RAM, 0x222200, bytes(4))
    c.mem.map(RAM, 0x222910, bytes(4))
    c.mem.map(RAM, 0x221DA0 + 0x328, bytes.fromhex("ffffffff00"))
    c.mem.map(RAM, 0x221DA0, host_reset())
    c.mem.map(RAM, 0x219BD0, bytes(0x8000))
    # A1A80..A1B10. OEM+D4 supplies installed memory. Assume 16 MiB reserved.
    oem = board.flash[0x7E200:0x7EA00]
    check(struct.unpack_from("<I", oem, 0x1C)[0] - 0x101000 == OEM, "OEM placement")
    # N51FB0 and N522D0..52320. Both ROM copies contain the same
    # table. Seed the normal path with its pre-bank-switch value of s54.
    page, off = c.mem.locate(RAM, OEM, 0x800)
    page[off + 0x7F0:off + 0x800] = bytes(16)
    page[off + 0x430:off + 0x434] = struct.pack("<I", csrs[0x560, 54])
    page[off + 0x434:off + 0x438] = board.flash[0x7FFE0:0x7FFE4]
    c.mem.map(RAM, OEM + 0x800, bytes(0x800))
    dram, = struct.unpack_from("<I", oem, 0xD4)
    check(dram == 128 << 20, "unexpected OEM memory")
    c.csrs[LOCAL + 6, 1], c.csrs[LOCAL + 6, 0x29] = dram, dram - (16 << 20)
    c.mem.map(RAM, 0x2220B8, struct.pack("<III", dram, dram - (15 << 20), dram))
    c.mem.map(RAM, 0x24BE24, struct.pack("<I", OEM))
    c.mem.map(RAM, 0x24BE28, bytes(0x24BEBC - 0x24BE28))
    c.mem.map(RAM, 0x4000, bytes(0x4000))
    c.mem.map(RAM, 0x8000, bytes(0x8000))
    c.mem.map(RAM, 0x10000, bytes(0x10000))
    # N116260 caches the clock word. The separate LongRun entry
    # derives the voltage selector and state tables from the OEM bytes.
    c.mem.map(RAM, 0x242A98, struct.pack("<I", config[2]) + bytes(16))
    c.mem.map(RAM, 0x221D3C, bytes(4))
    c.mem.map(RAM, 0x221D80, bytes(28))
    c.mem.map(RAM, 0x1BD074, bytes(0x1C81FC - 0x1BD074))
    c.mem.map(RAM, 0x2100F0, bytes(8 * 4))
    c.mem.map(RAM, 0x2101C0, bytes(512 * 76))
    c.mem.map(RAM, 0x243DB0, bytes(7 * 4))
    c.mem.map(RAM, 0x222234, bytes(7 * 4))
    c.mem.map(RAM, 0x20A618, bytes(0x4C))
    c.mem.map(RAM, 0x221C2C, bytes(4))
    c.mem.map(RAM, 0x221C78, bytes(4))
    c.mem.map(RAM, 0x222250, bytes(4))
    c.mem.map(RAM, 0x2199C0, bytes(0x208))
    c.mem.map(RAM, 0x24BDE4, bytes(8 * 8))
    c.mem.map(RAM, 0x222918, bytes(24 * 16))  # N E41F0 clears the descriptor table.
    c.mem.map(RAM, 0x222A98, bytes(0x20000))
    c.mem.map(RAM, 0x243DE0, bytes(0x24BDE4 - 0x243DE0))
    c.mem.map(RAM, 0x24E240, bytes(0x8000))
    c.mem.map(RAM, 0x25630C, bytes(0x257224 - 0x25630C))
    c.mem.map(RAM, 0x257BA8, bytes(4))
    c.mem.map(RAM, 0x1bd070, bytes(0x4))
    c.mem.map(RAM, 0x24bee8, bytes(0x94))
    c.mem.map(RAM, 0x24bf80, bytes(0x290))
    c.mem.map(RAM, 0x257bac, bytes(0x8))
    c.mem.map(RAM, 0x257bbc, bytes(0xfa4))
    c.mem.map(RAM, 0x20a664, bytes(0x3e80))
    c.mem.map(RAM, 0x20E4E4, bytes(0x404))
    c.mem.map(RAM, 0x219bc8, bytes(0x4))
    c.mem.map(RAM, 0x24bf7c, bytes(0x4))
    c.mem.map(RAM, 0x258b80, bytes(0x1000))
    # Include the reset LongRun table selector for RDMSR 80868018.
    c.mem.map(RAM, 0x221c8c, bytes(0x1C))
    c.mem.map(RAM, 0x210110, bytes(0xb0))
    c.mem.map(RAM, 0x256270, bytes(0x98))
    c.mem.map(RAM, 0x256240, bytes(0x2c))
    c.mem.map(RAM, 0x242aac, bytes(0x12f8))
    c.mem.map(RAM, 0x256308, bytes(0x4))
    c.mem.map(RAM, 0x1b1140, bytes(0x4))
    c.mem.map(RAM, 0x1b0e18, bytes(0xc))
    c.mem.map(RAM, 0x221d40, bytes(0x4))
    c.mem.map(RAM, 0x257bb4, bytes(0x8))
    c.mem.map(RAM, 0x2220a8, bytes(0x10))
    c.mem.map(RAM, 0x1bc684, bytes(0x24))
    c.mem.map(RAM, 0x1BC710, bytes(0x264))
    c.mem.map(RAM, 0x221c74, bytes(0x4))
    c.mem.map(RAM, 0x222230, bytes(0x4))
    c.mem.map(RAM, 0x22220c, bytes(0x4))
    c.mem.map(RAM, 0x258b60, bytes(0x14))
    c.mem.map(RAM, 0x221c30, bytes(0x44))
    c.mem.map(RAM, 0x243dac, bytes(0x4))
    c.mem.map(RAM, 0x221ca8, bytes(0x20))
    c.mem.map(RAM, 0x222260, bytes(0x680))
    c.mem.map(RAM, 0x221c28, bytes(0x4))
    c.mem.map(RAM, 0x24e210, bytes(0x30))
    c.mem.map(RAM, 0x243dcc, bytes(0x4))
    c.mem.map(RAM, 0x20000, bytes(0x4))
    c.mem.map(RAM, 0x219bcc, bytes(0x4))
    c.mem.map(RAM, 0x222148, bytes(0xB4))
    c.mem.map(RAM, 0x222144, struct.pack("<I", 4))
    c.mem.map(RAM, 0x2220a0, bytes(0x4))
    c.mem.map(RAM, 0x24bebc, bytes(0x2c))
    c.mem.map(RAM, 0x24C210, bytes(0x2000))
    # B3C10..B3C30 installs this 32 KiB page lookup table before ED300.
    data, off = c.mem.locate(RAM, 0x25633C, 4)
    struct.pack_into("<I", data, off, 0x8000)
    # Page pointer and flag tables. B3BD0/B3BF8 use four bytes per 4 KiB.
    # 112 MiB visible on the VAIO, with fixture addresses for the two arrays.
    c.mem.map(RAM, 0x25626C, struct.pack("<I", 0x260000))
    c.mem.map(RAM, 0x260000, bytes(0x1C000))
    page_flags = bytearray(0x7000)
    page_flags[0xE0:0x100] = bytes([8]) * 32  # All 32 ROM pages in the low alias.
    c.mem.map(RAM, 0x27C000, page_flags)
    c.mem.map(RAM, 0x284000, bytes(0x1C000))
    # Speculative fetch at N 140630 for a 0xffff index in the optimizer.
    c.mem.map(RAM, 0x34C204, bytes(4))
    return c


def setup_allocator(c, trace=None, *, page_count=POOL_PAGES):
    """Execute the size-class constructor and page loader."""
    classes = CPU(c.mem, 0xED300, {47: 0x1CC360, **dict.fromkeys(range(25, 32), 0)},
                  {LINK: 0xB3C48, (0x460, 0): 2}, trace, sony=True)
    classes.csrs.update((k, v) for k, v in c.csrs.items() if k[0] == IRAM)
    classes.run((0xB3C48,), budget=100000)
    check(not classes.pending, "allocator pending stores")

    # Explicit model input. Actual pool placement depends on the early RAM layout.
    check(page_count in (4, POOL_PAGES), "pool page count")
    base = POOL_END - 4096 * page_count
    c.mem.map(RAM, base, bytes(4096 * page_count))
    data, off = c.mem.locate(RAM, 0x256320, 8)
    struct.pack_into("<2I", data, off, base, POOL_END)
    pages = CPU(c.mem, 0xED900, {25: 0x256318, 26: base, 27: 0x256324, 29: page_count},
                {(0x460, 0): 2}, trace, sony=True)
    pages.run((0xED940,))
    check(not pages.pending, "free page pending stores")
    return classes, pages


def fill_return_stubs(c, trace=None):
    """Create the native return stubs from the template at N11AE30."""
    stub = CPU(c.mem, 0x1164E0, {}, {}, trace, sony=True)
    stub.run((0x1167E0,))
    data = c.mem.read(RAM, 0x1AA830, 0x1B0D70 - 0x1AA830)
    check(not stub.pending and data == c.mem.read(RAM, 0x11AE30, 8) * (len(data) // 8),
          "invalid return stub array")
    c.mem.map(CODE, 0x1AA830, data)
    return stub


def setup_optimizer(c, trace=None, *, copy_policy=0):
    """Execute the B3D20 call and preserve its scratch-register outputs."""
    opt = CPU(c.mem, 0x129E28, {**dict.fromkeys(range(11, 19), 0), 47: 0x1CC360, 40: 1},
              {LINK: 0xB3D30, (0x460, 0): 2, (LOCAL + 6, 0x814): copy_policy},
              trace, sony=True)
    opt.csrs.update((k, v) for k, v in c.csrs.items() if k[0] == IRAM)
    opt.run((0xB3D30,), budget=100000)
    check(not opt.pending, "optimizer pending stores")
    for src, dst, length in ((0x1A89E0, 0x1A9900, 0x7C0), (0x1A91A0, 0x1AA0C0, 0x760)):
        check(c.mem.read(RAM, src, length) == c.mem.read(RAM, dst, length), "optimizer copy")
    c.csrs.update((k, v) for k, v in opt.csrs.items() if k[0] == LOCAL + 4)
    c.csrs[LOCAL + 6, 0x814] = copy_policy
    return opt


def setup_longrun(c, trace=None):
    """Run N116B58's callee through table generation, before the clock transition."""
    cfg = {(LOCAL + 6, a): c.csrs[LOCAL + 6, a] for a in (0x45C, 0x47C, 0x49C)}
    clock = CPU(c.mem, 0x125560, {**dict.fromkeys(range(25, 31), 0), 47: 0x1CC360},
                {LINK: 0x116B60, (0x460, 0): 2, (LOCAL + 5, 0xB4): 0, **cfg},
                trace, sony=True)
    clock.csrs.update((k, v) for k, v in c.csrs.items() if k[0] == IRAM)
    clock.run((0x1258C0,))
    check(not clock.pending, "LongRun pending stores")
    # Post-calibration fixture from N 125350, N 1253C0. Count 45 is
    # inferred from CPUID(80860007).EDX. All other rows remain empty.
    data, off = c.mem.locate(RAM, 0x210110, 4)
    struct.pack_into("<I", data, off, c.mem.read(RAM, 0x2225EC, 1)[0] & 31)
    data, off = c.mem.locate(RAM, 0x219B54 + 2 * 16, 2)
    struct.pack_into("<H", data, off, 45)
    # N1257D8 builds a pending clock word on its stack. The unexecuted
    # transition may change this value. A captured 04bc takes precedence.
    c.csrs.setdefault((LOCAL + 6, 0x4BC), int.from_bytes(c.mem.read(RAM, 0x1CC320, 4), "little"))
    for key in ((LOCAL + 5, 0xB4), (LOCAL + 6, 0x47C), (0x560, 53)):
        c.csrs[key] = clock.csrs[key]
    return clock


def dram_window(c, events):
    """Expose the fixture's reserved CMS region in the temporary flat aperture."""
    if (c.csrs.get(IRAM_IMAGE) != 1 or c.mem.banks[DRAM] or c.pending
            or [c.read_reg(i) for i in (25, 26, 31, 32, 33, 34, 49)] != [
                0x8000000, 0x1000000, 0x1100000, 0x100008, 0x8100000, 0x100000, 0x100010]):
        raise Stop("dram-profile")
    data = bytearray(128 << 20)
    for addr, region in c.mem.banks[RAM]:
        if addr + len(region) > 16 << 20:
            raise Stop("dram-range", addr)
        start = (112 << 20) + addr
        data[start:start + len(region)] = region
    c.mem.banks[DRAM].append((0x100000, data))
    events.append("dram-in " + hashlib.sha256(data).hexdigest())
    return data


def rotate_middle(c, data, path):
    """Compress identical intervening traces. QEMU runs each individual bundle."""
    code = b"".join(struct.pack("<Q", c.csrs[IRAM, i]) for i in range(0x70 // 8, 0x130 // 8))
    if hashlib.sha256(code).hexdigest() != (
            "973cebbf2a8721a3a3b2cfaf75d7e1f7b64db1295ae2f5efce49ca1759ede599"):
        raise Stop("dram-loop-image")
    steps, commits = c.steps, c.commits
    counts, pcs = c.counts.copy(), c.pcs.copy()
    sink = c.trace
    pattern = bytearray()

    def sample(e):
        sink.record(e)
        if "stop" not in e:
            pattern.extend(struct.pack("<2I", e["pc"], e["next"]))
            pattern.extend(struct.pack(f"<{len(e['raw'])}I", *e["raw"]))

    c.trace = EventSink(sample)
    try:
        for _ in range(64):
            c.step()
    finally:
        c.trace = sink
    if (c.pc != IRAM_BASE + 0x70 or c.steps - steps != 64 or c.commits - commits != 64
            or c.pending or c.read_reg(34) != 0x100020):
        raise Stop("dram-loop-shape")
    span = 16 << 20
    repeat = span // 32 - 2
    # In-place cyclic rotation, excluding the first and final scalar lines.
    tail = data[7 * span + 32:8 * span - 32]
    for i in range(7, 0, -1):
        data[i * span + 32:(i + 1) * span - 32] = data[(i - 1) * span + 32:i * span - 32]
    data[32:span - 32] = tail
    block = pattern * 1024
    for _ in range(repeat // 1024):
        path.update(block)
    path.update(pattern * (repeat % 1024))
    for before, current in ((counts, c.counts), (pcs, c.pcs)):
        for k, value in (current - before).items():
            current[k] += value * repeat
    c.steps += repeat * 64
    c.commits += repeat * 64
    for i in (32, 34, 49):
        c.regs[i] += repeat * 32
    # The final iteration executes via the same scalar engine as the first.
    c.run((IRAM_BASE + 0x130,), budget=64)


def restart_arena(c):
    """Activate only the extent selected by ED640 from startup bounds."""
    first = c.pool_end == POOL_END
    low, end = (c.csrs.get((0x74B, 15), 0) + 0xFFF) & ~0xFFF, OEM
    span = c.csrs.get((LOCAL + 6, 1), 0)
    if (span not in (16 << 20, 1040 << 20, 144 << 20) or first and low != 0x25A000
            or c.pc != 0xB4F30 or c.pending or c.read_reg(40) != low or c.read_reg(41) != end - low
            or c.csrs.get((0x74B, 14)) != end or c.csrs.get((0x74B, 15)) != 0x258B80 + (span >> 12)
            or c.mem.read(RAM, 0x256318, 16) != struct.pack("<4I", low, end, low, end)):
        raise Stop("restart-bounds")
    if first:
        old, keep = bytearray(end - low), []
        for a, region in c.mem.banks[RAM]:
            if a >= end or a + len(region) <= low:
                keep.append((a, region))
            elif low <= a and a + len(region) <= end:
                old[a-low:a-low+len(region)] = region
            else:
                raise Stop("restart-overlap", a)
        c.mem.banks[RAM] = keep + [(low, old)]
        c.mem.map(RAM, 0x259B80, bytes(0x480))
    else:
        c.mem.locate(RAM, low, end - low)
    # Old lines cease to be executable when the underlying arena is cleared.
    for key in [k for k in c.csrs if k[0] == PUBLISHED]:
        del c.csrs[key]
        c.dirty_csrs.pop(key, None)
        c.saved[3].pop(key, None)
    c.pool_base, c.pool_end = low + (span >> 9) + 0x42000, end
    return low


def seed_rom_permissions(c, events):
    """Same explicit ROM-page fixture as at interpreter reset, on the new table."""
    flags = c.csrs.get((LOCAL + 5, 0x5F))
    if (flags != 0x258B80 or c.pending or c.csrs.get((LOCAL + 6, 0x39)) != 0x70000000
            or c.mem.read(RAM, flags + 0xE0, 32) != b"\x20" * 32
            or c.mem.read(GUEST, 0xE0000, 0x20000) != c.mem.read(GUEST, 0xFFFE0000, 0x20000)):
        raise Stop("rom-profile")
    data, idx = c.mem.locate(RAM, flags + 0xE0, 32)
    data[idx:idx+32] = b"\x28" * 32
    events.append("fixture rom-flags 00258c60 32 20 28")


def clear_arena(c, path):
    """Fold the middle of the fixed four-store zero loop, as for rotate_middle."""
    from tm5 import WIDE
    low, end = c.read_reg(40), OEM
    if low not in (0x25A000, 0x29A000, 0x262000):
        raise Stop("arena-loop-bounds")
    code = c.mem.read(CODE, 0xB4F60, 48)
    if (hashlib.sha256(code).hexdigest() !=
            "86c2d6204c8a183354e7339ee3d20095718e1ef4b831fa984204a92a2b734850"
            or c.pc != 0xB4F60 or c.pending or c.csrs.get((WIDE, 16)) != 0
            or [c.read_reg(i) for i in (40, 34, 41)] != [low, low + 8, end-low]):
        raise Stop("arena-loop-profile")
    data, base = c.mem.locate(RAM, low, end - low)
    counts, pcs = c.counts.copy(), c.pcs.copy()
    commits = c.commits
    pattern = bytearray()
    for _ in range(4):
        c.step()
        e = c.last
        pattern.extend(struct.pack("<2I", e["pc"], e["next"]))
        pattern.extend(struct.pack(f"<{len(e['raw'])}I", *e["raw"]))
    if (c.pc != 0xB4F60 or c.pending or c.commits - commits != 4
            or [c.read_reg(i) for i in (40, 34, 41)] != [low+32, low+40, end-low-32]):
        raise Stop("arena-loop-shape")
    repeat = (end - low) // 32 - 2
    data[base+32:base+end-low-32] = bytes(repeat * 32)
    block = pattern * 1024
    for _ in range(repeat // 1024):
        path.update(block)
    path.update(pattern * (repeat % 1024))
    for before, current in ((counts, c.counts), (pcs, c.pcs)):
        for k, value in (current - before).items():
            current[k] += value * repeat
    c.steps += repeat * 4
    c.commits += repeat * 4
    c.regs[40], c.regs[34], c.regs[41] = end - 32, end - 24, 32
    c.run((0xB4F90,), budget=4)


def clear_guest(c, path, events):
    """Fold only validated interrupt-free Phoenix REP STOSD profiles."""
    start, count, value = c.read_reg(7), c.read_reg(1), c.read_reg(0)
    if (c.pc != 0x105D08 or c.pending or
            (start, count, value) not in ((0, 0x28000, 0), (0x100000, 0xC0000, 0),
                                           (0x6E00000, 0x40000, 0),
                                           (0xC0000, 0xC000, 0xFFFFFFFF)) or
            (start == 0xC0000 and any(c.shadow(a) != 3 for a in range(start, 0xF0000, 16384))) or
            c.read_reg(10) or c.read_reg(22) != 1 or
            c.csrs.get((LOCAL + 5, 0xAE)) != 0 or c.csrs.get((LOCAL + 5, 0x54)) != 0 or
            c.csrs.get((0x460, 24)) != 0xFFFFFFFF or c.csrs.get((0x460, 0), 0) & 0x400 or
            c.csrs.get((LOCAL + 6, 0x29)) != 0x08000000 or
            hashlib.sha256(c.mem.read(CODE, 0x105D08, 0xE8)).hexdigest() !=
            "9964fdd4e34f19d097e2604fffd4f2781376782cb68b163a53c65bf5629abe7d"):
        c.step()
        return
    counts, pcs = c.counts.copy(), c.pcs.copy()
    commits = c.commits
    pattern = bytearray()
    for _ in range(18):
        c.step()
        e = c.last
        pattern.extend(struct.pack("<2I", e["pc"], e["next"]))
        pattern.extend(struct.pack(f"<{len(e['raw'])}I", *e["raw"]))
    if (c.pc != 0x105D08 or c.pending or c.commits - commits != 2
            or c.guest_words.get(start) != value or c.read_reg(7) != start + 4
            or c.read_reg(1) != count - 1 or c.read_reg(33) != start):
        raise Stop("stos-loop-shape")
    # Keep the final iteration scalar. Its conditional branch differs and
    # the last store stays speculative until the ordinary CMS exit.
    repeat = count - 2
    end = start + 4 * count
    c.guest_words.update(dict.fromkeys(range(start + 4, end - 4, 4), value))
    for addr in range(start+4096, end, 4096):
        events.append(f"guest-store 00105d30 {addr-4:08x} 4 {value:08x}")
        events.append(f"guest-store 00105d30 {addr:08x} 4 {value:08x}")
    block = pattern * 1024
    for _ in range(repeat // 1024):
        path.update(block)
    path.update(pattern * (repeat % 1024))
    for before, current in ((counts, c.counts), (pcs, c.pcs)):
        for k, value in (current - before).items():
            current[k] += value * repeat
    c.steps += repeat * 18
    c.commits += repeat * 2
    for regs in (c.regs, c.saved[1]):
        regs.update({1: 1, 7: end - 4, 33: end - 8})
    c.run((0x105D40,), budget=6)


def run(flash, trace=None, *, until=(), selector=0, page_count=POOL_PAGES, config=NATIVE_CONFIG,
        vga_rom=None, budget=800000000):
    board = Board(flash[:0x180000])
    path = hashlib.sha256()
    events = []

    def observe(e):
        if trace:
            trace(trace_line(e))
        if "stop" in e:
            return
        path.update(struct.pack("<2I", e["pc"], e["next"]))
        path.update(struct.pack(f"<{len(e['raw'])}I", *e["raw"]))
        if "rollback" in e:
            events.append(f'trap {e["pc"]:08x} {e["rollback"]:08x} {e["next"]:08x} {e["writes"][48]}')
        if 0x2A4000 <= e["pc"] < OEM:
            events.append(f'native {e["pc"]:08x} {e["next"]:08x}')
        for (key, index), value in e["csr"]:
            if key == LOCAL + 6 and index in (0x47C, 0x4BC):
                events.append(f'config-write {e["pc"]:08x} {index:04x} {value:08x}')
            if (key, index) == (IRAM, 0) and steps:
                events.append(f'iram {e["pc"]:08x} {value:016x}')
            if (key, index) == (LOCAL + 5, 0x23):
                events.append(f'cr0 {e["pc"]:08x} {value:08x}')
            if (key, index) in ((0x4E0, 30), (0x460, 30)):
                field = "base" if key == 0x4E0 else "limit"
                events.append(f'gdtr {e["pc"]:08x} {field} {value:08x}')
            if key == PUBLISHED and index & 31 == 0:
                events.append(f'publish {e["pc"]:08x} {index:08x}')
            if key == IO:
                events.append(f'out {e["pc"]:08x} {index:04x} {value:02x}')
            if key == PCI and not (index == 0x80008843 and any(k == (IO, 0xB1) for k, _ in e["csr"])):
                events.append(f'pci-write {e["pc"]:08x} {index:08x} {value:02x}')
        for space, address, value in e["reads"]:
            if space in ("intr", "smi"):
                events.append(f'{space} {e["pc"]:08x} {address:08x} {value:08x}')
            if space == "inta":
                events.append(f'inta {e["pc"]:08x} {value:02x}')
            if space == "tom":
                events.append(f'fixture tom {address:08x} 08f0 {value:04x}')
            if space == "idle":
                events.append(f'idle {address:08x} {value}')
            if space == "native-config":
                events.append(f'config-read {e["pc"]:08x} {address:04x} {value:08x}')
            if space == "pci":
                events.append(f'pci-read {e["pc"]:08x} {address:08x} {value:08x}')
            if space == "cmos":
                events.append(f'in {e["pc"]:08x} 0071 {address:02x} {value:02x}')
            if space == "port":
                events.append(f'in {e["pc"]:08x} {address:04x} {value:02x}')
            if space == "guest-store" and (e["pc"] != 0x105D30 or address & 4095 in (0, 4092)):
                # A guest write from the wide register file emits two words.
                width = 2 if e["pc"] == 0x10F0B0 else 1 << ((e["raw"][-1] & 3) - 1)
                events.append(f'guest-store {e["pc"]:08x} {address:08x} {width} {value:08x}')
            if space == GUEST:
                atom = e["raw"][-1]
                width = 1 << ((atom & 3) - 1)
                if atom >> 20 & 0x1FF == 0x58:
                    width = e["tail_width"]
                elif atom >> 20 & 0x1FF == 0x50:
                    width = min(width, 4 - (address & 3))
                events.append(f'fetch {e["pc"]:08x} {address:08x} {width} {value:08x}')
                if e["pc"] == 0x10B5B0 and address == 0x17E4F:
                    # Phoenix has returned from all four decompressor calls.
                    for base, size in ((0xF87BE, 0x7842), (0x70D90, 0xB270),
                                       (0xE54B0, 0xD780), (0x4F350, 0x7CB0)):
                        data = bytes(c.guest_data(i, 1) for i in range(base, base + size))
                        events.append(f'module {base:08x} {size:08x} {hashlib.sha256(data).hexdigest()}')
        # Within a bundle the load observes the previous segment.
        for (key, index), value in e["csr"]:
            if key == 0x460 and 16 <= index <= 21:
                events.append(f'segment {e["pc"]:08x} {index-16} {value:04x}')

    record = EventSink(observe)
    steps = commits = 0
    installed = install(board, record)
    c = reset_interpreter(board, flash[0x180000:], installed, record,
                          selector=selector, config=config)
    if vga_rom is not None:
        check(len(vga_rom) <= 65536 and vga_rom[:2] == b"\x55\xaa", "invalid VGA ROM")
        c.mem.map(GUEST, 0xFEA00000, vga_rom.ljust(65536, b"\0"))
    stubs = fill_return_stubs(c, record)
    classes, pages = setup_allocator(c, record, page_count=page_count)
    opt = setup_optimizer(c, record)
    for phase, target in ((installed, 0x1164E0), (stubs, 0xED300), (classes, 0xED900),
                          (pages, 0x129E28), (opt, 0x125560)):
        steps += phase.steps
        commits += phase.commits
        events.append(f"seed {phase.pc:08x} {target:08x} {steps} {commits}")
    clock = setup_longrun(c, record)
    steps += clock.steps
    commits += clock.commits
    events.append(f"seed {clock.pc:08x} {c.pc:08x} {steps} {commits}")
    try:
        limit = budget - steps
        # 1c0070 is also an address in other overlays. Enter via the
        # specific call site, after the BIOS asks to empty both banks.
        c.run(end=(*until, 0xA57A8), budget=limit)
        if c.pc not in until:
            c.run(end=(*until, IRAM_BASE + 0x70), budget=limit - c.steps)
        if c.pc == IRAM_BASE + 0x70 and c.csrs.get(IRAM_IMAGE) == 1:
            data = dram_window(c, events)
            if c.pc not in until:
                if trace or any(IRAM_BASE + 0x70 <= pc < IRAM_BASE + 0x130 for pc in until):
                    c.run(end=(*until, IRAM_BASE + 0x130), budget=limit - c.steps)
                else:
                    rotate_middle(c, data, path)
                if c.pc == IRAM_BASE + 0x130:
                    events.append(f'dram-out {c.counts["ld64.dram"]} {c.counts["st64.dram"]} '
                                  + hashlib.sha256(data).hexdigest())
                    for addr, region in c.mem.banks[RAM]:
                        if data[addr:addr + len(region)] != region:
                            raise Stop("dram-mismatch", addr)
                    c.mem.banks[DRAM].clear()
                    del data
                    c.run(end=(*until, 0xED6A0), budget=limit - c.steps)
                    while c.pc == 0xED6A0 and c.pc not in until:
                        c.run(end=(*until, 0xB4F30), budget=limit - c.steps)
                        if c.pc in until:
                            break
                        low = restart_arena(c)
                        events.append(f"arena {low:08x} {c.pool_base:08x} {c.pool_end:08x}")
                        c.run(end=(*until, 0xB4F60), budget=limit - c.steps)
                        if c.pc in until:
                            break
                        if not trace and not any(0xB4F60 <= pc < 0xB4F90 for pc in until):
                            clear_arena(c, path)
                        c.run(end=(*until, 0xB38C8), budget=limit - c.steps)
                        if c.pc in until:
                            break
                        seed_rom_permissions(c, events)
                        fold = not trace and not any(0x105D08 <= pc < 0x105DF0 for pc in until)
                        boundaries = (*until, 0xED6A0, *((0x105D08,) if fold else ()))
                        c.run(end=boundaries, budget=limit - c.steps)
                        while c.pc == 0x105D08 and fold:
                            if limit - c.steps < 18 * (c.read_reg(1) - 1) + 6:
                                c.run(end=(*until, 0xED6A0), budget=limit - c.steps)
                                break
                            clear_guest(c, path, events)
                            c.run(end=boundaries, budget=limit - c.steps)
    except Stop as exc:
        reason = exc.reason
    else:
        reason = "boundary"
    flags = c.flags
    bits = 0 if flags is None else (16 | int(flags.z) | (int(flags.s) << 1)
                                    | (int(flags.c) << 2) | (int(flags.o) << 3))
    result = dict(stop=reason, pc=c.pc, bundles=steps + c.steps,
                  commits=commits + c.commits, pending=len(c.pending),
                  flags=bits, link=c.csrs.get(LINK), regs={str(r): v for r, v in c.regs.items()},
                  cpuid_tm=c.mem.read(RAM, 0x183A40, 32).hex(),
                  arena=c.mem.read(RAM, 0x256318, 16).hex(),
                  segment_limits=[c.csrs[0x460, i] for i in range(24, 30)],
                  path=path.hexdigest(), pairs=1002, seeded=True, cs=c.csrs[0x460, 17],
                  longrun=c.mem.read(RAM, 0x222260, 5 * 0xD0).hex(),
                  eflags=c.csrs[0x460, 0], cr0=c.csrs[LOCAL + 5, 0x23],
                  pit=[c.csrs.get((ISA, 4 + i), 0) for i in range(3)],
                  profile_remaining=c.csrs[LOCAL + 5, 0x65],
                  cache_state=[c.csrs.get((0x4E0, 49), 0), c.csrs[LOCAL + 6, 0x59],
                               c.csrs.get((LOCAL + 6, 0x92), 0), c.pcs[0x127FF8]],
                  host=c.mem.read(RAM, 0x221DF8, 8).hex(),
                  attributes=[c.csrs[LOCAL + 6, i] for i in (0x31, 0x39)],
                  page_flags=c.mem.read(RAM, c.csrs[LOCAL + 5, 0x5F] + 0x80, 128).hex(),
                  ram=c.mem.read(RAM, 0x2537B1, 1).hex(),
                  pool=(c.mem.read(RAM, 0x25641C, 80) + c.mem.read(RAM, 0x303000, 52)
                        + c.mem.read(RAM, 0x303FF0, 16)).hex(),
                  ir=c.mem.read(RAM, 0x2101C0, 6 * 76).hex(),
                  compiled=b"".join(struct.pack("<Q", c.csrs.get((PUBLISHED, i), 0))
                                    for i in range(0x302000, 0x302020, 8)).hex(),
                  compiled2=b"".join(struct.pack("<Q", c.csrs.get((PUBLISHED, i), 0))
                                     for i in range(0x302020, 0x302048, 8)).hex(),
                  compiled3=b"".join(struct.pack("<Q", c.csrs.get((PUBLISHED, i), 0))
                                     for i in range(0x302048, 0x302118, 8)).hex(),
                  page=c.mem.read(RAM, 0x2603CC, 4).hex(),
                  cache=c.mem.read(RAM, 0x161A0, 32).hex(),
                  saved_flags=c.csrs.get((LOCAL + 5, 0x21)),
                  records=(c.mem.read(RAM, 0x1BD078, 36) + c.mem.read(RAM, 0x1BD348, 296)).hex(),
                  saved=[c.csrs[LOCAL + 5, i] for i in range(8)])
    return events, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--native-config", type=native_config, default=NATIVE_CONFIG,
                        help="native 045c:047c:049c[:04bc[:043c:041c]] dwords, eight hex digits per word")
    parser.add_argument("--vga-rom", type=Path, help="QEMU vgabios-stdvga.bin")
    args = parser.parse_args()
    lines, result = run(image(args.directory), print if args.trace else None, config=args.native_config,
                        vga_rom=args.vga_rom.read_bytes() if args.vga_rom else None)
    print(*lines, sep="\n")
    print(json.dumps(result, sort_keys=True))
