"""A bounded functional model for the recovered TM5xxx integer/ROM subset.

Each step samples operands once. A bundle publishes no effects until every slot
has been checked. Unknown encodings, addresses and registers are explicit stops.
No mapping, input or callback connects to a physical machine.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import struct

import tm5_fpu

MASK = 0xFFFFFFFF
SIGN = 1 << 31
LINK = (0x460, 58)  # Separate special-register file, distinct from integer r58.
NOP = 0x14B00000
LSU_NOP = 0x03B00600
ROM = "rom"
RAM = "ram"
DRAM = "dram"
CODE = "code"
GUEST = "guest"
LOCAL = 0x1000
IRAM = 0x1001
IO = 0x1002
CMOS = 0x1003
WIDE = 0x1007
PUBLISHED = 0x1008
PCI = 0x1009
ISA = 0x100A
PM = 0x100C
EEPROM = 0x100D
DESCRIPTOR = 0x100E
TAG_PC = 0x100F
KBD = 0x1010
FP = 0x1011
VBE = 0x1012
VGA = 0x1013
SMI = (0x1014, 0)
VGA_INDEXED = (0x3C4, 0x3CE, 0x3B4, 0x3D4)
VGA16 = (0x1CE, 0x1CF, 0x3C4, 0x3CE, 0x3D4)
VAIO_TOM = 0x0700
# QEMU 11.1.0 hw/display/edid-generate.c, default 1280x800 display.
VAIO_EDID = bytes.fromhex(
    "00ffffffffffff0049143412000000002a180104a520147806ee91a3544c9926"
    "0f5054210800e1c0d1c0d100a940b300950081808140ea2900c051201c304026"
    "444045cb10000018000000f7000a004082002820000000000000000000fd0032"
    "7d1ea0ff010a202020202020000000fc0051454d55204d6f6e69746f720a013a"
    "02030b00467d6560591f61000000100000000000000000000000000000000000"
    "1000000000000000000000000000000000001000000000000000000000000000"
    "0000000010000000000000000000000000000000000010000000000000000000"
    "000000000000000010000000000000000000000000000000000000000000002f")
LEGACY_PROBES = (0x3E0, 0x3E1, 0x3F2, 0x3F4, 0x67A, 0x77A, 0x7BE,
                 *(p + i for p in (0x278, 0x378, 0x3BC) for i in range(3)),
                 *(p + i for p in (0x2E8, 0x2F8, 0x3E8, 0x3F8) for i in range(8)))
OUT8 = (0x08, 0x0B, 0x0D, 0x20, 0x21, 0x40, 0x41, 0x42, 0x43, 0x60, 0x61, 0x64, 0x70, 0x71,
        0x72, 0x73, 0x80, 0xA0, 0xA1, 0xD0, 0xD2, 0xD4, 0xD6, 0xDA, 0xED, 0xF0, 0xF1, 0x370, 0x371,
        0xB1, 0x279, 0xA79, 0x3B4, 0x3B5, 0x3B8, 0x3D4, 0x3D5, 0x3D8, 0x4D0, 0x4D1,
        0x3C0, 0x3C1, 0x3C2, 0x3C4, 0x3C5, 0x3C6, 0x3C8, 0x3C9, 0x3CC,
        0x3CE, 0x3CF, 0x3DA, 0x402, 0xFF22, *LEGACY_PROBES, *range(0x8000, 0x8008),
        *range(0x8020, 0x8028), *range(0x8040, 0x8048))
POOL_PAGES = 64
POOL_END = 0x304000
POOL_BASE = POOL_END - 4096 * POOL_PAGES
IRAM_BASE = 0x1C0000  # Model-only address, distinct from CMS data.
IRAM_IMAGE = (0x100B, 0)  # Index of the last complete N11B700 load.
IRAM_CURSOR = (0x100B, 1)
RESET_TAG = 0x1015  # Explicit cold-start readback profile for N 03ff12a0.
RESET_MODE = (0x1016, 0)
RESET_CONFIG = 0x1017  # Native byte addresses distinct from indexed local words.
RESET_TICKS = (0x1018, 0)
RESET_SNAPSHOT = (
    0x20, 0x40, 0x60, 0x80, 0xA0, 0xC0, 0x200, 0x280, 0x2A0, 0x100, 0x120, 0x140, 0x160,
    0x180, 0x104, 0x124, 0x814, 0x834, 0x854, 0x874, 0x894, 0x8B4, 0x88, 0xA8, 0xC8, 0xE8,
    0x208, 0x228, 0x248, 0x268, 0x2A8, 0x2C8, 0x328, 0x16C, 0x10, 0x30, 0x50, 0x70, 0x90,
    0xB0, 0xD0, 0xF0, 0x110, 0x130, 0x150, 0x170, 0x190, 0x1B0, 0x1D0, 0x1F0, 0x310, 0x330,
    0x350, 0x370, 0x390, 0x3B0, 0x3D0, 0x3F0, 0x18, 0x38, 0x58, 0x78, 0x98, 0xB8, 0xF8,
    0x118, 0x138, 0x158, 0x178, 0x198, 0x1B8, 0x1F8, 0x2D8, 0x2F8, 0x318, 0x358,
    0x41C, 0x43C, 0x45C, 0x49C, 0x4BC, 0x4FC, 0x4DC)
IDLE_TICKS = (0x100B, 2)
# (source, end) in the captured CMS. Local branch addresses use a
# different 8 KiB slot for each image even though the loader reuses RAM.
IRAM_IMAGES = ((0x1757E0, 0x177730), (0x177730, 0x177A10), (0x177A10, 0x177D10),
               (0x177D10, 0x178040), (0x178040, 0x178850),
               (0xFFFF1B30, 0xFFFF1B50), (0xFFFF3618, 0xFFFF3A68))


class Stop(Exception):
    def __init__(self, reason, *fields):
        super().__init__(reason, *fields)
        self.reason, self.fields = reason, fields


def signed(value, bits=32):
    bit = 1 << (bits - 1)
    return (value ^ bit) - bit


@dataclass(frozen=True)
class Bundle:
    words: tuple[int, ...]
    alu: tuple[tuple[str, int], ...]
    memory: int | None
    branch: int | None
    literal: int | None

    @property
    def commit(self):
        return bool(self.words[-1] & SIGN)


def extended_ratio(numerator, denominator):
    """Positive 32-bit inputs only, rounded to nearest/even extended precision."""
    if not 0 < numerator < 1 << 31 or not 0 < denominator < 1 << 31:
        raise Stop("extended-input", numerator, denominator)
    return _extended_ratio(numerator, denominator)


def _extended_ratio(numerator, denominator):
    """Nonnegative calibration operands with a normalized finite result."""
    if denominator <= 0 or numerator < 0:
        raise Stop("extended-input")
    if numerator == 0:
        return 0
    exponent = numerator.bit_length() - denominator.bit_length()
    if numerator << max(0, -exponent) < denominator << max(0, exponent):
        exponent -= 1
    if not -16382 <= exponent <= 16383:
        raise Stop("extended-input")
    denominator <<= max(0, exponent - 63)
    fraction, remainder = divmod(numerator << max(0, 63 - exponent), denominator)
    if 2 * remainder > denominator or (2 * remainder == denominator and fraction & 1):
        fraction += 1
    if fraction == 1 << 64:
        fraction >>= 1
        exponent += 1
    if exponent > 16383:
        raise Stop("extended-input")
    return fraction | (exponent + 16383) << 64


def extended_parts(value):
    if value == 0:
        return 0, 1
    exponent = value >> 64
    significand = value & ((1 << 64) - 1)
    if not 0 < exponent < 0x7FFF or significand < 1 << 63:
        raise Stop("extended-input")
    shift = exponent - 16383 - 63
    return significand << max(0, shift), 1 << max(0, -shift)


def decode(words):
    """Structural decoding does not imply the individual atoms are known."""
    if len(words) not in (2, 4):
        raise Stop("truncated")
    a, b = words[:2]
    form = (b >> 29) & 3
    if len(words) != (4 if form == 0 else 2):
        raise Stop("truncated")
    literal = branch = memory = None
    alu = []
    if form == 0:
        if b & SIGN:
            branch = a
        else:
            literal = a
        alu = [("alu0", b), ("alu1", words[2])]
        memory = words[3]
    elif form == 1:
        alu = [("alu1", a)]
        memory = b
    elif form == 2:
        alu = [("alu0", b)]
        if ((b >> 20) & 0x183) == 0x183 or ((b >> 20) & 0x1FF) in (
                0x182, 0x186, 0x19E, 0x1A2, 0x1A6, 0x1B2, 0x1B6, 0x1BA, 0x1BE, 0x1E2, 0x1F2):
            literal = a
        else:
            alu.append(("alu1", a))
    else:
        branch = a
        alu = [("alu0", b)]
    return Bundle(tuple(words), tuple(alu), memory, branch, literal)


class Memory:
    """Disjoint spaces. No implicit RAM, device defaults or wrap-around."""

    def __init__(self):
        self.banks = {CODE: [], ROM: [], RAM: [], GUEST: [], DRAM: []}
        self.flash = None

    def map(self, space, base, data):
        if not data or base < 0 or base + len(data) > 1 << 32:
            raise ValueError("bad region")
        for lo, region in self.banks[space]:
            if base < lo + len(region) and lo < base + len(data):
                raise ValueError("overlapping regions")
        self.banks[space].append((base, bytearray(data) if space in (RAM, DRAM) else bytes(data)))

    def locate(self, space, addr, length):
        for lo, region in self.banks[space]:
            if lo <= addr and addr + length <= lo + len(region):
                return region, addr - lo
        raise Stop("unmapped", space, addr, length)

    def read(self, space, addr, length):
        data, i = self.locate(space, addr, length)
        return bytes(data[i:i + length])

    def fetch(self, pc):
        if pc & 7:
            raise Stop("pc-alignment", pc)
        raw = self.read(CODE, pc, 8)
        a, b = struct.unpack("<2I", raw)
        if (b >> 29) & 3 == 0:
            return decode((a, b, *struct.unpack("<2I", self.read(CODE, pc + 8, 8))))
        return decode((a, b))


@dataclass(frozen=True)
class Flags:
    z: bool
    s: bool
    c: bool
    o: bool

    @staticmethod
    def sub(a, b):
        diff = (a - b) & MASK
        return Flags(diff == 0, bool(diff & SIGN), a < b, bool((a ^ b) & (a ^ diff) & SIGN))

    def condition(self, cc):
        # Unsigned <, ==, !sign and complements have recovered examples.
        # Signed comparisons use the same subtract flags as the guest.
        tests = {2: self.c, 4: self.z, 6: self.c or self.z, 8: self.s,
                 12: self.s != self.o, 14: self.z or self.s != self.o}
        if cc & ~1 not in tests:
            raise Stop("condition", cc)
        return tests[cc & ~1] != bool(cc & 1)


def trace_line(event):
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class EventSink:
    """Streaming profile. The receiver computes its own digest of native events."""

    record: object


class CPU:
    """All state, trace and coverage counters are per instance."""

    def __init__(self, memory, pc, regs=None, csrs=None, trace=None, *, sony=False):
        self.mem, self.pc = memory, pc
        self.sony = sony
        self.pool_base, self.pool_end = POOL_BASE, POOL_END
        self.regs = dict(regs or {})
        self.csrs = dict(csrs or {})
        if any(not 0 <= r < (63 if sony and pc == 0x03FF0000 else 62)
               or not 0 <= v <= MASK for r, v in self.regs.items()):
            raise ValueError("invalid register seed")
        self.flags = None
        self.pending = {}
        self.guest_words = {}
        self.saved = (pc, self.regs.copy(), self.flags, self.csrs.copy())
        self.dirty_csrs = {}
        self.steps = self.commits = 0
        self.counts = Counter()
        self.pcs = Counter()
        self.stops = Counter()
        self.trace = trace
        self.digest = None if isinstance(trace, EventSink) else hashlib.sha256()
        self.last = None

    def event(self, item):
        self.last = item
        if self.digest is None:
            self.trace.record(item)
            return
        line = trace_line(item)
        self.digest.update((line + "\n").encode())
        if self.trace is not None:
            self.trace(line)

    def read_reg(self, index):
        if index == 63:
            return 0
        if index not in self.regs:
            raise Stop("uninitialized-register", index)
        return self.regs[index]

    def shadow(self, addr):
        """PAB0:59h..5Fh route guest reads (bit 0) and writes (bit 1)."""
        if not 0xC0000 <= addr < 0x100000:
            return 0
        slot = (addr - 0xC0000) >> 14
        index = 0x59 if slot >= 12 else 0x5A + slot // 2
        value = self.mem.read(RAM, 0x221DA0 + index, 1)[0]
        return value >> (4 if slot >= 12 or slot & 1 else 0) & 3

    def unassigned_probe(self, addr, width):
        """First two dwords above RAM on the modeled i386 board."""
        return (addr in (VAIO_TOM << 16, (VAIO_TOM << 16) + 4) and width == 4
                and self.csrs.get((LOCAL + 6, 0x29)) == 0x08000000
                and not self.csrs.get((LOCAL + 5, 0x23), MASK) & SIGN)

    def readonly_shadow(self, addr, width):
        if self.unassigned_probe(addr, width):
            return True
        # Same immutable ROM alias as the i386 board, including G FD58A.
        if addr >= 0xFFF80000 and width == 1 and not self.csrs.get((LOCAL + 5, 0x23), MASK) & SIGN:
            return True
        return (0xC0000 <= addr <= 0x100000 - width
                and self.csrs.get((LOCAL + 6, 0x29)) == 0x08000000
                and not self.csrs.get((LOCAL + 5, 0x23), MASK) & SIGN
                and (self.shadow(addr) == self.shadow(addr + width - 1) == 1
                     or 0xD0000 <= addr <= 0xD8000 - width and not self.shadow(addr)))

    def smram(self, addr):
        if not 0xA0000 <= addr < 0xC0000 or self.csrs.get((LOCAL + 6, 0x29)) != 0x08000000:
            return False
        control = self.mem.read(RAM, 0x221E12, 1)[0]
        return bool(control & 8 and (control & 0x40 or self.csrs.get((LOCAL + 5, 0x28), 0) & 1))

    def page_address(self, addr):
        """N 116fa0..116fc8 remaps a 16 KiB slot before translation lookup."""
        if not self.smram(addr):
            return addr
        window = tuple(self.csrs.get((LOCAL + 4, i)) for i in range(0x4D, 0x51))
        if (window[:2] != (0xFF00, 0x8F40000) or window[2:] not in ((0, 0), (0xFF00, 0xFC000000))
                or not (window[0] >> (addr >> 14 & 15)) & 1):
            raise Stop("smram-window", addr)
        return addr + window[1]

    def guest_word(self, addr, access=2):
        """Canonical byte address for Phoenix geometry probes, before paging."""
        if addr & 3:
            raise Stop("alignment", addr)
        if self.csrs.get((LOCAL + 5, 0x23), MASK) & SIGN:
            raise Stop("guest-paging")
        limit = self.csrs.get((LOCAL + 6, 0x29))
        if limit == 0x08000000 and (addr < 0xA0000 or 0x100000 <= addr < VAIO_TOM << 16):
            return addr
        if limit == 0x08000000 and (self.shadow(addr) & access or self.smram(addr)):
            return addr
        probe = limit == 0x40000000
        if probe and (addr & ~4095) in (32 << 20, 128 << 20):
            return addr & 4095
        if (probe and (addr & ~4095) in (0, 4 << 20, 8 << 20, 16 << 20,
                                          64 << 20, 256 << 20, 512 << 20)):
            return addr
        raise Stop("guest-ram", addr)

    def guest_lanes(self, physical):
        # Bits 32..35 track missing bytes. Zero denotes a fully written word.
        missing = 0 if 0xA8000 <= physical < 0xA8010 else 15
        return self.pending.get((1 << 32) | physical,
                                self.guest_words.get(physical, missing << 32))

    def vga_write(self, addr, size, value, stores):
        """Mode 12 planes or mode 111h's banked, packed-pixel window."""
        def indexed(port, index):
            return self.csrs.get((VGA, port << 8 | index))
        planes = indexed(0x3C4, 2)
        if (self.csrs.get((LOCAL + 5, 0x23), MASK) & SIGN
                or self.csrs.get((LOCAL + 6, 0x29)) != 0x08000000
                or not self.csrs.get((PCI, 0x80006004), 0) & 2
                or not 0xA0000 <= addr <= 0xB0000 - size):
            raise Stop("vga-mode", addr)
        if self.csrs.get((VBE, 4)) == 1:
            bank = self.csrs.get((VBE, 5))
            if (bank not in range(10) or indexed(0x3C4, 4) != 14
                    or indexed(0x3CE, 5) != 0x40 or indexed(0x3D4, 0x14) != 0x40):
                raise Stop("vga-mode", addr)
            for i in range(size):
                off = bank << 16 | (addr - 0xA0000 + i)
                base, lane = 0x40000000 | (off & ~3), off & 3
                tag = (1 << 32) | base
                word = stores.get(tag, self.guest_lanes(base))
                mask = 255 << (8 * lane) | 1 << (32 + lane)
                stores[tag] = word & ~mask | (value >> (i * 8) & 255) << (8 * lane)
            return
        if (indexed(0x3C4, 4) != 6 or planes not in (1, 2, 4, 8, 15)
                or any(indexed(0x3CE, i) != v for i, v in ((1, 0), (3, 0), (5, 0), (6, 5), (8, 255)))
                or indexed(0x3D4, 0x14) != 0):
            raise Stop("vga-mode", addr)
        for i in range(size):
            base = 0x40000000 | (addr + i - 0xA0000) << 2
            tag = (1 << 32) | base
            word = stores.get(tag, self.guest_lanes(base))
            for plane in range(4):
                if planes >> plane & 1:
                    mask = 255 << (8 * plane) | 1 << (32 + plane)
                    word = word & ~mask | (value >> (i * 8) & 255) << (8 * plane)
            stores[tag] = word

    def guest_data(self, addr, size):
        if self.unassigned_probe(addr, size):
            return 0
        if 0xFC100000 <= addr < 0xFC100100 and size == 1:
            base = sum(self.csrs.get((PCI, 0x80006018 + i), 0) << (8 * i) for i in range(4))
            if base == 0xFC100000 and self.csrs.get((PCI, 0x80006004), 0) & 2:
                return VAIO_EDID[addr - base]
            raise Stop("pci-edid", addr)
        if 0xFEA00000 <= addr < 0xFEA10000 and 1 <= size <= 4:
            base = sum(self.csrs.get((PCI, 0x80006030 + i), 0) << (8 * i) for i in range(4))
            if base == 0xFEA00001 and self.csrs.get((PCI, 0x80006004), 0) & 2:
                return int.from_bytes(self.mem.read(GUEST, addr, size), "little")
            if addr == 0xFEA00000 and size == 2:
                return 0
            raise Stop("pci-rom", addr)
        if (0xE0000 <= addr < 0x100000 and not self.shadow(addr) & 1) or addr >= 0xFFF80000:
            return int.from_bytes(self.mem.read(GUEST, addr, size), "little")
        if 1 <= size <= 4 and 0xD0000 <= addr <= 0xD8000 - size and not self.shadow(addr):
            return 0  # No PCI device in this aperture on the modeled board.
        if ((addr == 0xC0000 or 0xC8000 <= addr < 0xE0000)
                and (addr % 2048 == 0 or addr >= 0xCC000 and addr % 512 == 0)
                and size == 2 and not self.shadow(addr) & 1):
            return 0  # G 55044, 5206a and the later 512-byte scan at G 7be55.
        if not 1 <= size <= 4:
            raise Stop("alignment", addr)
        first = 4 - (addr & 3)
        if size > first:
            lo = self.guest_data(addr, first)
            return lo | self.guest_data(addr + first, size - first) << (first * 8)
        physical = self.guest_word(addr & ~3, 1)
        value = self.guest_lanes(physical)
        if (value >> 32) & (((1 << size) - 1) << (addr & 3)):
            raise Stop("guest-uninitialized", addr)
        return value >> ((addr & 3) * 8) & ((1 << (size * 8)) - 1)

    def read_link(self):
        if LINK not in self.csrs:
            raise Stop("uninitialized-link")
        return self.csrs[LINK]

    def x86cc(self, cc):
        if (0x460, 0) not in self.csrs:
            raise Stop("unmodeled-csr", 0x460, 0)
        f = self.csrs[0x460, 0]
        if cc in (10, 11):
            return bool(f & 4) != bool(cc & 1)
        return Flags(bool(f & 64), bool(f & 128), bool(f & 1), bool(f & 2048)).condition(cc)

    def rollback(self):
        """Harness-level restart at the last commit, never an implicit fault handler."""
        self.pc, regs, self.flags, csrs = self.saved
        self.regs, self.csrs = regs.copy(), csrs.copy()
        self.dirty_csrs.clear()
        self.pending.clear()
        self.event({"rollback": self.pc})

    def run(self, end=(), budget=20000):
        """An address in end is an explicit boundary. Nothing else implies success."""
        for _ in range(budget):
            if self.pc in end:
                return self.pc
            self.step()
        if self.pc not in end:
            self.stop(Stop("budget", budget), ())
        return self.pc

    def stop(self, err, raw):
        self.stops[err.reason] += 1
        self.event({"pc": self.pc, "raw": raw, "stop": err.reason, "fields": err.fields})
        raise err

    def step(self):
        raw = ()
        try:
            if self.sony and (IRAM_BASE <= self.pc < IRAM_BASE + 0x2000
                              or self.pool_base <= self.pc < self.pool_end):
                if self.pc & 7:
                    raise Stop("pc-alignment", self.pc)
                if self.pc < self.pool_base:
                    image = self.csrs.get(IRAM_IMAGE, 0)
                    if not 0 <= image < len(IRAM_IMAGES):
                        raise Stop("missing-overlay", image)
                    base, end = IRAM_IMAGES[image]
                bank, i = ((PUBLISHED, self.pc) if self.pc >= self.pool_base
                           else (IRAM, (self.pc - IRAM_BASE) >> 3))
                words = []
                for k in (i, i + (8 if bank == PUBLISHED else 1)):
                    if bank == IRAM and k * 8 >= end - base:
                        raise Stop("missing-overlay", image, k)
                    if (bank, k) not in self.csrs:
                        raise Stop("uninstalled-code", k)
                    v = self.csrs[bank, k]
                    words.extend((v & MASK, v >> 32))
                    if len(words) == 2 and words[1] & 0x60000000:
                        break
                b = decode(words)
            elif (self.sony and self.csrs.get(RESET_MODE)
                  and (0x50000 <= self.pc < 0x57400 or 0x46000 <= self.pc < 0x4D320
                       or 0x8E000 <= self.pc < 0x1AA821 and self.pcs[0x52728]
                       or 0x1AA830 <= self.pc < 0x1B0D70 and self.counts["publish-stub"] == 812)):
                # The first branch occurs before any bundle has bit 31
                # set in its last atom. Fetch the copied bytes, including
                # the model's pending stores, never the static CODE mapping.
                if self.pc & 7:
                    raise Stop("pc-alignment", self.pc)
                words = []
                for addr in range(self.pc, self.pc + 16, 4):
                    value = self.pending.get(addr)
                    if value is None:
                        value = int.from_bytes(self.mem.read(RAM, addr, 4), "little")
                    words.append(value)
                    if len(words) == 2 and value & 0x60000000:
                        break
                b = decode(words)
            else:
                b = self.mem.fetch(self.pc)
            raw = b.words
            self.execute(b)
        except Stop as err:
            self.stop(err, raw)

    def checked_trap(self, b, reason, *, probe=False):
        """Enter the recovered dispatcher from a validated checkpoint."""
        pc = self.pc
        resume, regs, flags, csrs = self.saved
        origin = self.csrs.get((0x460, 59), 0)
        mode = csrs.get((0x5E0, 55))
        if self.pending or csrs.get((LOCAL + 5, 0xA4)) != csrs.get((0x4E0, 48)):
            raise Stop("profile-context" if reason == 23 else "output-context")
        if reason == 23:
            if resume != IRAM_BASE + 0x8B8 or mode not in (0x1078, 0x1FFD) or not origin:
                raise Stop("profile-context")
        elif reason == 15:
            if mode != 0x1FFD or not self.pool_base <= resume <= pc < self.pool_end or pc - resume > 256:
                raise Stop("output-context")
        elif probe:
            if (mode != 0x1FFD or not self.pool_base <= resume < pc < self.pool_end
                    or resume + 8 != pc or self.read_reg(7) != self.read_reg(28)
                    or self.read_reg(10) or self.read_reg(26) != self.read_reg(28) + 4
                    or self.read_reg(11) != 0x70D90 or self.read_reg(8) != 0x566A
                    or csrs.get((0x460, 59)) != origin):
                raise Stop("memory-probe-context")
        elif (mode != 0x1FFD or origin != self.read_reg(36) or
              not self.pool_base <= resume <= origin < self.pool_end or origin - resume > 256):
            raise Stop("output-context")
        # The pre-vector CPU entry protocol is inferred. Execute the actual
        # table lookup and handlers. The firmware sees IRAM at 04000000.
        bias = 0x04000000 - IRAM_BASE if reason == 23 else 0
        writes = {48: reason}
        special = {(0x4E0, 59): bias + resume, (0x4E0, 56): bias + pc}
        self.pc, self.regs, self.flags, self.csrs = 0x11A8A0, regs.copy(), flags, csrs.copy()
        self.regs.update(writes)
        self.csrs.update(special)
        self.dirty_csrs = special
        self.steps += 1
        opname = {15: "constraint-trap", 23: "profile-trap", 30: "output-trap"}[reason]
        if probe:
            opname = "memory-probe-trap"
        self.counts[opname] += 1
        self.pcs[pc] += 1
        self.event({"pc": pc, "raw": b.words, "ops": [opname],
                    "reads": [], "writes": writes, "stores": {}, "csr": list(special.items()),
                    "commit": False, "next": self.pc, "flags": None, "rollback": resume})

    def execute(self, b):
        if (self.sony and b.words == (0x0233D400, 0x4233D601)
                and self.pool_base <= self.pc < self.pool_end
                and (self.read_reg(20) != 0 or self.read_reg(22) != 1)):
            return self.checked_trap(b, 15)
        if (self.sony and self.pc == IRAM_BASE + 0x940
                and b.words == (0xAA80012E, 0x8235DD00, 0x4680248B, 0x03B00600)
                and self.read_reg(29) == 1):
            return self.checked_trap(b, 23)
        if (self.sony and self.pc == 0xA2760 and b.words == (0x45000000, 0x4207A4FF)
                and self.read_reg(36)):
            return self.checked_trap(b, 30)
        # Forwarded RAM loads cannot stand in for reads of the PCI aperture.
        # Retry through the same CMS path as translated output (inferred).
        if (self.sony and b.words == (0x134F8003, 0x34400073)
                and self.read_reg(28) == VAIO_TOM << 16 and self.unassigned_probe(self.read_reg(28), 4)):
            return self.checked_trap(b, 30, probe=True)
        next_pc = self.pc + len(b.words) * 4
        writes, stores, csr_writes = {}, {}, {}
        ops, reads = [], []
        new_flags = None
        dram_store = None
        tail_width = 0
        generated = self.sony and self.pool_base <= self.pc < self.pool_end

        def put(reg, value):
            if reg == 62:
                # The early ROM transfers the link via r62 at N 03ff00a8.
                # Its old operand was spilled earlier, at N 03ff0090.
                if self.sony and self.pc == 0x03FF00A8 and b.words[0] == 0x460FBA03:
                    writes[reg] = value & MASK
                return
            if reg == 63 or reg in writes:
                raise Stop("destination", reg)
            writes[reg] = value & MASK

        def set_link(value):
            if LINK in csr_writes:
                raise Stop("link-collision")
            csr_writes[LINK] = value

        for slot, raw in b.alu:
            # ALU1 uses upper bits as opcode extensions, unlike ALU0.
            atom = raw if slot == "alu1" else raw & 0x1FFFFFFF
            op = atom >> 20
            d, x, y = (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63
            imm = signed(atom & 255, 8)
            if generated and op == 0x06B:
                # Paired with the translated-code page check in the previous bundle.
                if self.read_reg(32) >> 12 != atom & 0xFFFFF:
                    raise Stop("page-check", self.read_reg(32))
                ops.append("check-rom-page")
                continue
            if self.sony and op in (0x043, 0x083) and d < 6 and (
                    (atom & 255) < (64 if generated else 32)):
                if ((0x460, 24 + d) not in self.csrs
                        or self.read_reg(x) + (atom & 255) > self.csrs[0x460, 24 + d]):
                    raise Stop("guest-limit", d)
                ops.append("check-segment")
                continue
            if self.sony and slot == "alu1" and (self.pc, atom) in (
                    (0xB3B10, 0x743B4002), (0xB4E30, 0x7439C002), (0xB3B40, 0x74300003)):
                # N B4E30 subtracts the saved low word modulo 1,000,000,000.
                # The model clock uses one tick per native bundle.
                if (0x4E0, 62) not in self.csrs:
                    raise Stop("timer-input")
                ticks = self.steps + self.csrs[0x4E0, 62]
                put(d, ticks % 1000000000 if atom & 255 == 2 else ticks // 1000000000)
                ops.append("read-timer-pair")
                continue
            if self.sony and slot == "alu1" and (self.pc, atom) in (
                    (0x03FFE000, 0x74B02910), (IRAM_BASE + 16, 0x74B02A10)):
                if self.csrs.get(IRAM_IMAGE) != 5:
                    raise Stop("reset-control")
                csr_writes[0x74B, 16] = self.read_reg(x)
                ops.append("reset-control")
                continue
            if self.sony and slot == "alu1" and (self.pc, atom) in (
                    (0xB3B58, 0x74B0010F), (0xB3B60, 0x74B0290E)):
                csr_writes[0x74B, atom & 255] = self.read_reg(x)
                ops.append("write-allocator-bound")
                continue
            if (self.sony and slot == "alu1" and op == 0x740 and not x and atom & 3 == 3
                    and self.read_reg(y) == 0x7F8 and self.read_reg(d) == 0):
                # Explicit fixture for the zero/nonzero selector. Its backing
                # hardware and the meaning of 7F8 are still unknown.
                if (op, 0x7F8) not in self.csrs:
                    raise Stop("selector", op, 0x7F8)
                put(d, self.csrs[op, 0x7F8])
                ops.append("read-selector")
                continue
            if self.sony and slot == "alu1" and atom == 0x30B0000E:
                ops.append("fp-sync" if self.pc == 0x9A930 else "divide-end")
                continue
            if self.sony and slot == "alu1" and (self.pc, atom) in (
                    (0x11BA30, 0x3B000000), (0x11BA50, 0x32000004), (0x11BA70, 0x3D000000)):
                if (self.csrs.get((FP, 1), 0) & 0xF00 != 0x300 or (WIDE, 0) not in self.csrs
                        or op == 0x320 and (WIDE, 1) not in self.csrs):
                    raise Stop("timestamp-input")
                value = self.csrs[WIDE, 0]
                if op == 0x3B0:
                    amount = signed(value, 64)
                    result = _extended_ratio(abs(amount), 1) | (amount < 0) << 79
                    ops.append("int64-to-ext")
                else:
                    negative = value >> 79
                    num, den = extended_parts(value & ((1 << 79) - 1))
                    if op == 0x320:
                        # The ratio table is positive and normalized.
                        p, q = extended_parts(self.csrs[WIDE, 1])
                        if not p:
                            raise Stop("timestamp-input")
                        result = _extended_ratio(num * p, den * q) | negative << 79
                        ops.append("mul.extended")
                    else:
                        result, rem = divmod(num, den)
                        result += (2 * rem > den or 2 * rem == den and result & 1)
                        if negative:
                            result = -result
                        if not -(1 << 63) <= result < 1 << 63:
                            raise Stop("timestamp-conversion")
                        result &= (1 << 64) - 1
                        ops.append("ext-to-int64")
                csr_writes[WIDE, 0] = result
                continue
            if self.sony and slot == "alu1" and (self.pc, atom) in (
                    (0x122C48, 0x3A86806C), (0x122C50, 0x3B050054), (0x122C68, 0x32049F68),
                    (0x122C70, 0x3204D45C), (0x122C90, 0x3284524C), (0x122CB0, 0x38840044)):
                if (self.csrs.get((FP, 1)) != 0x340 or (WIDE, y) not in self.csrs
                        or x and (WIDE, x) not in self.csrs):
                    raise Stop("calibration-input")
                bval = self.csrs[WIDE, y]
                if op in (0x3A8, 0x3B0):
                    if bval >= 1 << 31:
                        raise Stop("calibration-integer")
                    result = _extended_ratio(bval, 1)
                    ops.append("int-to-ext")
                elif op == 0x388:
                    num, den = extended_parts(bval)
                    result, rem = divmod(num, den)
                    result += (2 * rem > den or 2 * rem == den and result & 1)
                    if result >= 1 << 31:
                        raise Stop("calibration-result")
                    ops.append("ext-to-int")
                else:
                    num, den = extended_parts(self.csrs[WIDE, x])
                    p, q = extended_parts(bval)
                    if op == 0x328 and not p:
                        raise Stop("calibration-divisor")
                    result = _extended_ratio(num * p, den * q) if op == 0x320 else _extended_ratio(num * q, den * p)
                    ops.append("mul.extended" if op == 0x320 else "div.extended")
                csr_writes[WIDE, d] = result
                continue
            if self.sony and slot == "alu1" and op == 0x3A8 and atom in (0x3A824030, 0x3A82802C):
                if (WIDE, y) not in self.csrs:
                    raise Stop("wide-input")
                csr_writes[WIDE, d] = extended_ratio(self.csrs[WIDE, y], 1)
                ops.append("int-to-ext")
                continue
            if self.sony and slot == "alu1" and atom == 0x32820928 and self.pc == 0x126600:
                # Only the two exact positive integer operands at 1265D8/E0.
                if any((WIDE, i) not in self.csrs for i in (9, 10, 11, 12)):
                    raise Stop("wide-input")
                a, bdiv = self.csrs[WIDE, 12], self.csrs[WIDE, 11]
                if (self.csrs[WIDE, x], self.csrs[WIDE, y]) != (
                        extended_ratio(a, 1), extended_ratio(bdiv, 1)):
                    raise Stop("extended-input")
                csr_writes[WIDE, d] = extended_ratio(a, bdiv)
                ops.append("div.extended")
                continue
            if (self.sony and slot == "alu1" and op == 0xAD0 and x == 0 and not atom & 3
                    and self.csrs.get(IRAM_IMAGE) in (1, 2) and 8 <= d < 16 and 8 <= y < 16):
                if (WIDE, y) not in self.csrs:
                    raise Stop("wide-input", y)
                csr_writes[WIDE, d] = self.csrs[WIDE, y]
                ops.append("mov.wide")
                continue
            if self.sony and slot == "alu1" and op == 0x350 and not atom & 3 and (
                    d < 32 and x == y and x < 32):
                if (WIDE, x) not in self.csrs:
                    raise Stop("wide-input")
                csr_writes[WIDE, d] = self.csrs[WIDE, x]
                ops.append("mov.wide")
                continue
            if self.sony and slot == "alu1" and 0x308 <= op <= 0x3EF:
                if op == 0x30B:
                    ops.append("fp-sync")
                    continue
                if atom & 3 == 0 and d < 32 and x < 32 and y < 32:
                    fpcr = self.csrs.get((FP, 1), tm5_fpu.DEFAULT_FPCR)
                    base_fp = op & ~4
                    upd_sr = bool(op & 4)
                    if base_fp in (0x340, 0x348, 0x320, 0x328):  # FADD, FSUB, FMUL, FDIV
                        if (WIDE, x) not in self.csrs or (WIDE, y) not in self.csrs:
                            raise Stop("wide-input", x, y)
                        va, vb = self.csrs[WIDE, x], self.csrs[WIDE, y]
                        if base_fp == 0x340:
                            res, exc = tm5_fpu.fadd_ext80_ex(va, vb, fpcr)
                            ops.append("fadd")
                        elif base_fp == 0x348:
                            res, exc = tm5_fpu.fsub_ext80_ex(va, vb, fpcr)
                            ops.append("fsub")
                        elif base_fp == 0x320:
                            res, exc = tm5_fpu.fmul_ext80_ex(va, vb, fpcr)
                            ops.append("fmul")
                        else:
                            res, exc = tm5_fpu.fdiv_ext80_ex(va, vb, fpcr)
                            ops.append("fdiv")
                        csr_writes[WIDE, d] = res
                        if upd_sr and exc:
                            csr_writes[FP, 2] = self.csrs.get((FP, 2), 0) | exc
                        continue
                    if base_fp in (0x358, 0x368):  # FCOM, FUCOM
                        if (WIDE, x) not in self.csrs or (WIDE, y) not in self.csrs:
                            raise Stop("wide-input", x, y)
                        cc_bits, exc = tm5_fpu.fcom_ext80_ex(
                            self.csrs[WIDE, x], self.csrs[WIDE, y], unordered=(base_fp == 0x368)
                        )
                        old_sr = self.csrs.get((FP, 2), 0)
                        csr_writes[FP, 2] = (old_sr & ~tm5_fpu.FPSR_CC_MASK) | cc_bits | (exc if upd_sr else 0)
                        ops.append("fcom" if base_fp == 0x358 else "fucom")
                        continue
                    if base_fp in (0x360, 0x350, 0x3E8, 0x398, 0x3B8,
                                   0x3A0, 0x3A8, 0x3B0, 0x3C0, 0x3C8, 0x3D0,
                                   0x380, 0x388, 0x390):
                        if (WIDE, y) not in self.csrs:
                            raise Stop("wide-input", y)
                        vy = self.csrs[WIDE, y]
                        exc = 0
                        if base_fp in (0x360, 0x350):  # the magnitude comes from x, only the sign from y
                            if (WIDE, x) not in self.csrs:
                                raise Stop("wide-input", x)
                            vx = self.csrs[WIDE, x]
                        if base_fp == 0x360:  # FCHS
                            csr_writes[WIDE, d] = (vx & ~tm5_fpu.EXT_SIGN_BIT) | (~vy & tm5_fpu.EXT_SIGN_BIT)
                            ops.append("fchs")
                        elif base_fp == 0x350:  # FMOVF
                            csr_writes[WIDE, d] = (vx & ~tm5_fpu.EXT_SIGN_BIT) | (vy & tm5_fpu.EXT_SIGN_BIT)
                            ops.append("fmovf")
                        elif base_fp == 0x3E8:  # FSQRT
                            csr_writes[WIDE, d], exc = tm5_fpu.fsqrt_ext80_ex(vy, fpcr)
                            ops.append("fsqrt")
                        elif base_fp == 0x398:  # FE2S
                            packed, exc = tm5_fpu.ext80_to_f32_ex(vy, fpcr)
                            csr_writes[WIDE, d] = tm5_fpu.f32_to_ext80(packed)  # (silicon: FST packs)
                            ops.append("fe2s")
                        elif base_fp == 0x3B8:  # FE2D
                            packed, exc = tm5_fpu.ext80_to_f64_ex(vy, fpcr)
                            csr_writes[WIDE, d] = tm5_fpu.f64_to_ext80(packed)  # (silicon: FST packs)
                            ops.append("fe2d")
                        elif base_fp == 0x3A0:  # FI2E (int16 -> ext80)
                            csr_writes[WIDE, d] = tm5_fpu.int_to_ext80(vy, 16)
                            ops.append("fi2e")
                        elif base_fp == 0x3A8:  # FL2E (int32 -> ext80)
                            csr_writes[WIDE, d] = tm5_fpu.int_to_ext80(vy, 32)
                            ops.append("fl2e")
                        elif base_fp == 0x3B0:  # FX2E (int64 -> ext80)
                            csr_writes[WIDE, d] = tm5_fpu.int_to_ext80(vy, 64)
                            ops.append("fx2e")
                        elif base_fp in (0x3C0, 0x3C8, 0x3D0):  # FE2I / FE2L / FE2X
                            _, rc = tm5_fpu.fpcr_prec_rc(fpcr)
                            bits = 16 if base_fp == 0x3C0 else (32 if base_fp == 0x3C8 else 64)
                            csr_writes[WIDE, d], exc = tm5_fpu.ext80_to_int_ex(vy, bits, rc)
                            ops.append(f"fe2i{bits}")
                        else:  # FTNC16 / FTNC32 / FTNC64
                            bits = 16 if base_fp == 0x380 else (32 if base_fp == 0x388 else 64)
                            csr_writes[WIDE, d], exc = tm5_fpu.ext80_to_int_ex(vy, bits, tm5_fpu.RC_RTZ)
                            ops.append(f"ftnc{bits}")
                        if upd_sr and exc:
                            csr_writes[FP, 2] = self.csrs.get((FP, 2), 0) | exc
                        continue
            if self.sony and slot == "alu1" and (self.pc, atom) == (0x96DF8, 0xAB041248):
                csr_writes[WIDE, d] = 0
                ops.append("wide-clear")
                continue
            if self.sony and slot == "alu1" and op in (0x860, 0x868) and atom & 3 in (2, 3) and (
                    d < 32 and x < 32 and y < 32):
                if (WIDE, x) not in self.csrs or (WIDE, y) not in self.csrs:
                    raise Stop("wide-input")
                # N A6468..A6548 corrects the high half of * -1431655765
                # for signed /3. Unsigned multiplication gives 2167 MHz.
                bits = 16 if atom & 3 == 2 else 32
                mask = (1 << bits) - 1
                product = signed(self.csrs[WIDE, x] & mask, bits) * signed(self.csrs[WIDE, y] & mask, bits)
                if op == 0x868:
                    product = (self.csrs[WIDE, x] & mask) * (self.csrs[WIDE, y] & mask)
                csr_writes[WIDE, d] = product & ((1 << (2 * bits)) - 1)
                ops.append("mul.wide")
                continue
            if self.sony and slot == "alu1" and op == 0x068 and "div.quotient" in ops:
                # This pair is coupled. The quotient and remainder are outputs of one step.
                continue
            if self.sony and atom == 0x578025FF and slot == "alu1":
                # Fence after removal of a published translation. The
                # functional model has no pending host instruction fetch.
                ops.append("tag-sync")
                continue
            if self.sony and self.pc == 0xB5078 and atom == 0x578026A3 and slot == "alu1":
                index = self.read_reg(40)
                if index > 127 or self.csrs.get((0x460, 37)) != 0x040008B0:
                    raise Stop("translation-tag")
                # Consecutive indices 127..0 cover the complete table.
                # No lookup occurs between clears. Flush on the last one.
                if index == 0:
                    csr_writes.update((key, 0) for key in self.csrs if key[0] in (0x4B8, TAG_PC))
                ops.append("tag-clear-index")
                continue
            if self.sony and atom == 0x578026A3 and self.pc == IRAM_BASE + 0xAB0:
                if self.read_reg(y) != self.csrs.get((0x460, 35)):
                    raise Stop("translation-tag")
                csr_writes[0x4B8, self.read_reg(y)] = 0
                csr_writes[TAG_PC, self.read_reg(y)] = 0
                ops.append("tag-invalidate")
                continue
            if self.sony and atom == 0x7C000003:
                if b.memory is None or b.memory & 0x1FFFC003 != 0x04430003 or not b.commit:
                    raise Stop("patch-pair")
                addr = self.read_reg(b.memory >> 2 & 63)
                if (PUBLISHED, addr & ~7) not in self.csrs:
                    raise Stop("patch-pair")
                ops.append("code-patch")
                continue
            if self.sony and atom in (0xA8020000, 0xA8040000):
                csr_writes[WIDE, d] = 0
                ops.append("zero.wide")
                continue
            if atom in (NOP, 0x14800003) or atom == 0x118FFFFF:
                ops.append("nop")
                continue
            if self.sony and slot == "alu1" and op == 0x5F8 and not d and x == 58 and atom & 3 == 3:
                csr_writes[0x5F0, 58] = self.read_reg(y) & ~7
                ops.append("write-dispatch")
                continue
            if slot == "alu1" and atom & 0xFFF03FFF == 0x46003A03:
                put(d, self.read_link())
                ops.append("read-link")
                continue
            if slot == "alu1" and atom & ~0xFC == 0x46803A03:
                set_link(self.read_reg(y) & (~7 if self.sony else MASK))
                ops.append("write-link")
                continue
            if self.sony and slot == "alu1" and (
                    atom == 0x4EB03E0F or (op == 0x4E8 and x == 62 and atom & 3 == 3 and not d)):
                value = atom & 255 if op == 0x4EB else self.read_reg(y)
                csr_writes[0x4E0, 62] = (value - self.steps - 1) & MASK
                ops.append("write-clock-low")
                continue
            if self.sony and slot == "alu1" and op == 0x4E0 and x == 62 and atom & 255 == 3:
                key = (op, x)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                clock = self.csrs[key] + self.steps
                reset_wait = self.pc == 0x03FF0568 and atom == 0x4E0A3E03
                if reset_wait or (self.pc in (IRAM_BASE + 0x520, IRAM_BASE + 0x660)
                                  and atom == 0x4E0DBE03 and self.csrs.get(IRAM_IMAGE) == 4):
                    # With no asynchronous master, advance the idle clock
                    # in units of this four-bundle loop to its last poll.
                    delay = self.read_reg(52)
                    elapsed = (clock - self.read_reg(53 if reset_wait else 56)) & MASK
                    if elapsed < delay:
                        skip = ((delay - elapsed + 3) // 4) * 4
                        clock += skip
                        csr_writes[key] = (self.csrs[key] + skip) & MASK
                        csr_writes[IDLE_TICKS] = self.csrs.get(IDLE_TICKS, 0) + skip
                        reads.append(("idle", self.pc, skip))
                put(d, clock)
                ops.append("read-model-clock")
                continue
            if (slot == "alu1" and (op in (0x4E0, 0x560, 0x5E0)
                                    or self.sony and (op == 0x460 or
                                        self.pc == 0x514D0 and atom == 0x5F063B03)) and atom & 255 == 3):
                key = (op, x)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                value = self.csrs[key]
                if self.sony and key == (0x460, 33) and (LOCAL + 5, 0x23) in self.csrs:
                    # N F8D10 tests bit 1 to select the protected DS load.
                    value = (value & ~2) | ((self.csrs[LOCAL + 5, 0x23] & 1) << 1)
                if self.sony and key == (0x460, 8) and (LOCAL + 6, 0x3B) in self.csrs:
                    # AA258..AA348 waits for PCI quiescence. Acknowledge the
                    # request synchronously in the absence of a bus master.
                    value |= (self.csrs[LOCAL + 6, 0x3B] & 0x02000000) << 2
                put(d, value)
                ops.append("read-csr")
                continue
            if self.sony and atom == 0x4EB03C00 and self.pc in (0x11B7A0, 0x56FF0):
                csr_writes[0x4E0, 60] = 0
                ops.append("zero-tag-data")
                continue
            if (self.sony and slot == "alu1" and atom == 0x4E8033C7
                    and self.pc in (0x11B7B0, 0x11B7D0)):
                slot_base = 0x16000 if self.pc == 0x11B7B0 else 0x1E000
                addr = self.read_reg(49)
                if (addr & ~0x1F8 != slot_base or self.csrs.get((0x4E0, 60)) != 0
                        or self.csrs.get((LOCAL + 6, 0x59)) != 0xBC):
                    raise Stop("tag-address", addr)
                csr_writes[0x4E0, 51] = addr
                ops.append("clear-cache-tag")
                continue
            if (slot == "alu1" and (op in (0x4E8, 0x568, 0x5E8)
                                    or self.sony and op == 0x468) and not d and atom & 3 == 3):
                key = (op - 8, x)
                if key not in self.csrs and not (self.sony and (
                        op == 0x4E8 and x in (51, 60, 61) or op == 0x568 and x == 56
                        or self.pc == 0x116620 and atom == 0x4E803FFF
                        or 0xB3EE0 <= self.pc <= 0xB40B0 and (
                            op == 0x4E8 and x in (*range(16, 24), 30, 31)
                            or op == 0x468 and 16 <= x <= 34)
                        or generated and op == 0x468 and x == 32
                        or 0x116880 <= self.pc <= 0x116A90 and y == 63
                        or op == 0x5E8 and 49 <= x <= 53 or op == 0x568 and 57 <= x <= 61
                        or self.pc == 0xB5060 and atom == 0x468025A3)):
                    raise Stop("unmodeled-csr", *key)
                csr_writes[key] = self.read_reg(y)
                if self.sony and key == (0x4E0, 51) and self.pc in (0x50810, 0x509A8, 0x50AE0):
                    index = csr_writes[key]
                    if (RESET_TAG, index) not in self.csrs:
                        raise Stop("reset-tag", index)
                    pair = self.csrs[RESET_TAG, index]
                    csr_writes[0x4E0, 60] = pair & MASK
                    csr_writes[0x4E0, 61] = pair >> 32
                    ops.append("read-reset-tag")
                    continue
                if self.sony and key == (0x4E0, 51) and self.pc == 0x03FF12A0:
                    index = csr_writes[key]
                    if index != 0x2000 + self.read_reg(49) * 0x200 or (RESET_TAG, index) not in self.csrs:
                        raise Stop("reset-tag", index)
                    csr_writes[0x4E0, 60] = self.csrs[RESET_TAG, index]
                    ops.append("read-reset-tag")
                    continue
                if self.sony and key == (0x4E0, 51) and self.pc in (0x03FF1378, 0x50920, 0x57000, 0x57020):
                    if self.pc in (0x57000, 0x57020):
                        line = self.pcs[self.pc] % 64 + 64 * (self.pc == 0x57020)
                    else:
                        line = 0 if self.pc == 0x03FF1378 else self.read_reg(42) - 1
                    expected = 0x16000 | (line >> 6) << 15 | (line & 63) << 3
                    if (not 0 <= line < 128 or csr_writes[key] != expected
                            or self.csrs.get((0x4E0, 60)) != 0):
                        raise Stop("reset-tag", csr_writes[key])
                    ops.append("clear-cache-tag")
                    continue
                if self.sony and key == (0x4E0, 51) and self.pc == 0x50630:
                    index = self.read_reg(43)
                    start, end = IRAM_IMAGES[6]
                    addr = start + 8 * index
                    if (not self.csrs.get(RESET_MODE) or addr >= end or self.read_reg(40) != addr + 8
                            or self.read_reg(41) != end or self.read_reg(45) != 0x11000 + index
                            or (0x4E0, 60) not in self.csrs or (0x4E0, 61) not in self.csrs):
                        raise Stop("reset-iram", index)
                    pair = self.csrs[0x4E0, 60] | self.csrs[0x4E0, 61] << 32
                    if self.mem.read(ROM, addr, 8) != struct.pack("<Q", pair):
                        raise Stop("reset-iram", index)
                    csr_writes[IRAM, index] = pair
                    csr_writes[IRAM_IMAGE] = 6 if addr + 8 == end else -1
                    ops.append("install-reset-iram")
                    continue
                if self.sony and key == (0x4E0, 51) and self.pc == 0x03FF13F0:
                    index = csr_writes[key] - 0x11000
                    if (not 0 <= index < 4 or self.read_reg(44) != 0xFFFF1B38 + index * 8
                            or (0x4E0, 60) not in self.csrs or (0x4E0, 61) not in self.csrs):
                        raise Stop("reset-iram", index)
                    pair = self.csrs[0x4E0, 60] | self.csrs[0x4E0, 61] << 32
                    if self.mem.read(ROM, 0xFFFF1B30 + index * 8, 8) != struct.pack("<Q", pair):
                        raise Stop("reset-iram", index)
                    csr_writes[IRAM, index] = pair
                    csr_writes[IRAM_IMAGE] = 5 if index == 3 else -1
                    ops.append("install-reset-iram")
                    continue
                if self.sony and key == (0x4E0, 51):
                    index = csr_writes[key]
                    bank, i = divmod(index - 0x11000, 0x8000)
                    if bank not in (0, 1) or i >= 512 or self.csrs.get((LOCAL + 6, 0x59)) != 0xBC:
                        raise Stop("iram-address", index)
                    if (0x4E0, 61) not in self.csrs or (0x4E0, 60) not in self.csrs:
                        raise Stop("iram-data")
                    pair = (self.csrs[0x4E0, 61] << 32) | self.csrs[0x4E0, 60]
                    pos = bank * 512 + i
                    if (self.pc == 0x127CF0 and index == 0x11013 and self.csrs.get(IRAM_IMAGE) == 0
                            and not self.csrs.get(IRAM_CURSOR)
                            and tuple(self.pending) == (0x20A65C, 0x175878, 0x179AA8)
                            and pair >> 32 == int.from_bytes(self.mem.read(RAM, 0x17587C, 4), "little")
                            == 0x73BC7F21 and pair & MASK == self.pending[0x175878]
                            == self.pending[0x179AA8] and pair & MASK in (0x80022DC4, 0x80022DEC)):
                        csr_writes[IRAM, pos] = pair
                        ops.append("update-iram-vector")
                        continue
                    if self.pc != 0x11B748:
                        raise Stop("iram-image", pos)
                    end = self.read_reg(49)
                    addr = self.read_reg(48) - 8
                    image = (addr - pos * 8, end)
                    if (image not in IRAM_IMAGES[:5] or addr >= end
                            or self.csrs.get(IRAM_CURSOR, 0) != (addr if pos else 0)
                            or self.mem.read(RAM, addr, 8) != struct.pack("<Q", pair)):
                        raise Stop("iram-image", pos, addr, end)
                    csr_writes[IRAM_CURSOR] = addr + 8 if addr + 8 < end else 0
                    csr_writes[IRAM_IMAGE] = -1 if csr_writes[IRAM_CURSOR] else IRAM_IMAGES.index(image)
                    csr_writes[IRAM, pos] = pair
                ops.append("write-csr")
                continue
            if self.sony and slot == "alu1" and atom == 0x5EB03503:
                csr_writes[0x5E0, 53] = 3
                ops.append("write-extra")
                continue
            if self.sony and slot == "alu1" and atom == 0x5EB0306F:
                csr_writes[0x5E0, 48] = 0x6F
                ops.append("write-s48")
                continue
            if self.sony and slot == "alu1" and atom == 0x56B0350E:
                csr_writes[0x560, 53] = 14
                ops.append("write-s53")
                continue
            if self.sony and slot == "alu1" and (atom in (0x4EB03100, 0x4EB03102, 0x4EB03103)
                                               or self.pc == 0x558B0 and atom == 0x4EB03101):
                csr_writes[0x4E0, 49] = atom & 255
                ops.append("write-s49")
                continue
            if self.sony and slot == "alu1" and atom == 0x478034FF and self.pc == 0x1169D0:
                # Clear form followed by 460/52 readback and zero check.
                csr_writes[0x460, 52] = 0
                ops.append("clear-special")
                continue
            if self.sony and slot == "alu1" and self.pc == 0xB6068 and atom == 0x73300001:
                if not self.csrs.get((PCI, 0x80008843), 0) & 0x40:
                    raise Stop("smi-status")
                ops.append("smi-status")
                continue
            if (self.sony and slot == "alu1" and 0xA8CB0 <= self.pc <= 0xA8D00
                    and op == 0x46B and not d and 24 <= x <= 29 and atom & 255 == 255):
                csr_writes[0x460, x] = MASK
                ops.append("smm-limit")
                continue
            if self.sony and (atom in (0x46B03400, 0x46B03B00, 0x46B03B08, 0x46B03B10)
                              or self.pc == 0xB3D68 and atom == 0x46B02101):
                csr_writes[0x460, x] = atom & 255
                ops.append("reset-mode" if x == 33 else "clear-special")
                continue
            if (self.sony and slot == "alu1" and (self.pc, atom) in
                    ((0x11AE10, 0x79800003), (0x11AE20, 0x31300000))):
                # Startup controls only seen after reinstalling the main
                # I-store. Their non-architectural effects are unresolved.
                if (self.pending or self.csrs.get(IRAM_IMAGE) != 0
                        or self.csrs.get((0x4E0, 49)) != 0 or (IRAM, 1001) not in self.csrs):
                    raise Stop("restart-control")
                ops.append("restart-control")
                continue
            if self.sony and slot == "alu1" and self.pc == 0x50A28 and atom == 0x78800003:
                # Isolated by two 728 barriers, after a complete diagnostic
                # array readout. No effect assumed only for the empty fixture.
                if (not self.csrs.get(RESET_MODE) or self.pending or self.read_reg(2) != 0x783C0
                        or self.read_reg(3) != 128 or self.pcs[0x509D8] != 8192
                        or self.pcs[0x50920] != 127 or any(self.mem.read(RAM, 0x683C0, 0x10000))):
                    raise Stop("reset-array")
                ops.append("empty-array-sync")
                continue
            if self.sony and slot == "alu1" and atom in (0x72800003, 0x45800000, 0x70B00001,
                                                          0x44000000, 0x44800000, 0x70000003,
                                                          0x57B0220C, 0x45000000, 0x70B00000):
                if atom == 0x57B0220C and self.csrs.get((0x460, 33), 0) & 12:
                    # Paired with the 0x0c mask set by MOV SS at N f8b98.
                    csr_writes[0x460, 33] = self.csrs[0x460, 33] & ~12
                elif atom in (0x45000000, 0x45800000):
                    mode = self.csrs.get((0x5E0, 55))
                    if mode is None:
                        raise Stop("unmodeled-csr", 0x5E0, 55)
                    csr_writes[0x5E0, 55] = mode & ~0x1000 | ((atom >> 11) & 0x1000)
                ops.append("sync-profile")
                continue
            if self.sony and slot == "alu1" and op in (0x4B0, 0x4B8) and x == 0 and (
                    op == 0x4B0 and atom & 255 == 3 or op == 0x4B8 and not d and atom & 3 == 3):
                if (0x4B0, 0) not in self.csrs or (0x460, 35) not in self.csrs:
                    raise Stop("translation-tag")
                key = (0x4B8, self.csrs[0x460, 35])
                if op == 0x4B0:
                    address = self.csrs.get(key, self.csrs[0x4B0, 0])
                    put(d, address)
                    if ((self.pc in (IRAM_BASE + 0x780, IRAM_BASE + 0x860) or generated and d == 40)
                            and address == self.page_address(self.read_reg(8) + self.read_reg(11))):
                        pc = self.csrs.get((TAG_PC, key[1]))
                        if not pc or (PUBLISHED, pc) not in self.csrs:
                            raise Stop("return-tag")
                        set_link(pc)
                    ops.append("tag-read")
                else:
                    csr_writes[key] = self.read_reg(y)
                    csr_writes[TAG_PC, key[1]] = self.csrs[0x460, 36]
                    ops.append("tag-write")
                continue
            if self.sony and slot == "alu1" and atom == 0x4AC03AF3 and self.pc in (
                    0x972F0, 0x97348, 0x984E0, 0x98530):
                key = 0x460, 0
                if key not in self.csrs or key in csr_writes or self.read_reg(y) != 8:
                    raise Stop("scan-flags")
                csr_writes[key] = self.csrs[key] & ~64 | self.read_reg(x) & 64
                ops.append("scan-flags")
                continue
            if self.sony and slot == "alu1" and op == 0x4AF and d == 0 and atom & 255 in (1, 0x21):
                key = 0x460, 0
                if key not in self.csrs or key in csr_writes:
                    raise Stop("unmodeled-csr", *key)
                mask = 0x801 if atom & 32 else 1
                csr_writes[key] = (self.csrs[key] & ~mask) | (self.read_reg(x) & mask)
                ops.append("write-cf-of" if atom & 32 else "write-cf")
                continue
            if self.sony and slot == "alu1" and atom in (0x5109BFA3, 0x5009A6A3):
                selector = self.read_reg(y)
                if (selector not in (8, 16) or not self.csrs.get((LOCAL + 5, 0x23), 0) & 1
                        or self.csrs.get((0x460, 30), 0) < selector + 7
                        or (0x4E0, 30) not in self.csrs):
                    raise Stop("descriptor-selector", selector)
                if op == 0x510:
                    put(d, selector)
                else:
                    if self.read_reg(x) != selector:
                        raise Stop("descriptor-index")
                    put(d, self.csrs[0x4E0, 30] + selector)
                ops.append("descriptor-index" if op == 0x510 else "descriptor-address")
                continue
            if (self.sony and slot == "alu1" and op == 0x538 and x in (0, 3, 4, 5)
                    and d == x + 10 and atom & 255 == 0xA3):
                selector = self.read_reg(y)
                descriptor = self.csrs.get((DESCRIPTOR, 0))
                if ((selector, descriptor) not in ((8, 0x008F93000000FFFF), (16, 0x000093000000FFFF))
                        or self.csrs.get((DESCRIPTOR, 1)) != self.csrs.get((0x4E0, 30), -8) + selector
                        or not self.csrs.get((LOCAL + 5, 0x23), 0) & 1):
                    raise Stop("descriptor-type", selector, descriptor)
                csr_writes[0x460, 16+x] = selector
                csr_writes[0x460, 24+x] = MASK if selector == 8 else 0xFFFF
                csr_writes[0x4E0, 16+x] = 0x8093 if selector == 8 else 0x93
                put(d, 0)
                ops.append("load-flat-data")
                continue
            if self.sony and slot == "alu1" and (atom == 0x4AF02E1F and self.pc == 0xF7D30
                                                 or generated and atom & ~0x3F00 == 0x4AF0001F):
                key = 0x460, 0
                if key not in self.csrs or key in csr_writes:
                    raise Stop("unmodeled-csr", *key)
                csr_writes[key] = self.csrs[key] & ~0xD5 | self.read_reg(x) & 0xD5
                ops.append("sahf")
                continue
            fnstcw = self.pc == 0x10F0B0 and atom == 0x1C003A00 and b.memory == 0x0BCE0089
            if self.sony and (fnstcw or atom in (0x1C002100, 0x1C002600, 0x1C000600,
                                                 0x1C000700, 0x1C002700, 0x1C002E00)):
                spec = self.csrs.get((0x5E0, 0))
                if (spec is None or spec & ~0x1C003 not in (0x04300000, 0x08300000)
                        or (spec & 3) == 2):
                    raise Stop("dynamic-atom", spec)
                width = (spec & 3) + 1
                segment = spec >> 14 & 7
                key = (0x460, 24 + segment)
                if segment > 5 or key not in self.csrs or (
                        b.memory is not None and (2 if fnstcw else (0, 1, 2, 4)[b.memory & 3]) != width):
                    raise Stop("segment-limit", spec)
                if self.read_reg(x) + width - 1 > self.csrs[key]:
                    raise Stop("guest-limit", segment)
                store = spec >> 20 == 0x083
                if b.memory is not None and store != (fnstcw or b.memory >> 20 & 0x1FF in (0x044, 0x0C4)):
                    raise Stop("dynamic-access", spec)
                ops.append("dynamic-limit-store" if store else "dynamic-limit")
                continue
            if self.sony and atom == 0x1C000000:
                spec = self.csrs.get((0x5E0, 0))
                if spec is not None and spec & ~0xFC700 == 0x13B00000:
                    put(spec >> 14 & 63, self.read_reg(spec >> 8 & 7))
                    ops.append("dynamic-ori")
                    continue
                if spec is not None and spec & ~0x1C000 in (0x13B02700, 0x13B02E00):
                    put(spec >> 14 & 7, self.read_reg(spec >> 8 & 63))
                    ops.append("dynamic-ori")
                    continue
                if spec is not None and spec & ~0x1C100 == 0x13902600:
                    dest = spec >> 14 & 7
                    put(dest, (self.read_reg(dest) & ~255) | (self.read_reg(spec >> 8 & 63) & 255))
                    ops.append("dynamic-ori8")
                    continue
                if spec is not None and spec & ~0x1C000 in (0x13A02700, 0x13A02E00):
                    dest = spec >> 14 & 7
                    put(dest, (self.read_reg(dest) & ~65535) | (self.read_reg(spec >> 8 & 63) & 65535))
                    ops.append("dynamic-ori16")
                    continue
                if (spec is not None and spec & ~0x1C0FD == 0x13803F02
                        and (spec >> 2 & 63 in range(8) or spec >> 2 & 63 == 28)):
                    dest, source = spec >> 14 & 7, spec >> 2 & 63
                    mask = 65535 if spec & 3 == 2 else MASK
                    put(dest, self.read_reg(dest) & ~mask | self.read_reg(source) & mask)
                    ops.append("dynamic-mov")
                    continue
                if (spec is None or spec & ~0x1C7FD not in (0x10400002, 0x11C00002, 0x12400002,
                                                            0x13400002, 0x13C00002, 0x10C00002, 0x12C00002)
                        or 8 <= (spec >> 2 & 63) != 28):
                    raise Stop("dynamic-atom", spec)
                op, d, x, y = spec >> 20, spec >> 14 & 7, spec >> 8 & 7, spec >> 2 & 63
                atom = spec
                ops.append({0x104: "dynamic-add", 0x11C: "dynamic-xor", 0x124: "dynamic-and",
                            0x134: "dynamic-sub", 0x13C: "dynamic-or",
                            0x10C: "dynamic-adc", 0x12C: "dynamic-sbb"}[op])
            if self.sony and op in (0x030, 0x031) and d == 31 and (op == 0x031 or atom & 3 == 1):
                rhs = atom & 255 if op == 0x031 else self.read_reg(y) & 255
                if self.read_reg(x) & 255 < rhs:
                    raise Stop("limit8", d)
                ops.append("check-limit8")
                continue
            if self.sony and op in (0x033, 0x03B) and d == 31 and imm >= 0:
                if self.read_reg(x) < imm + (op == 0x03B):
                    raise Stop("guest-limit", d)
                ops.append("guest-limit-i")
                continue
            if self.sony and op in (0x030, 0x038) and atom & 3 == 3 and (
                    d in (13, 6, 29, 31) or d == 45 and self.pc in (0x8EDA8, 0x8F1C8)):
                if self.read_reg(y) + int(op == 0x038) > self.read_reg(x):
                    raise Stop("guest-limit", d)
                ops.append("check-limit")
                continue
            if self.sony and op in (0x063, 0x073) and d == 31:
                if signed(self.read_reg(x), 32) < imm + int(op == 0x073):
                    raise Stop("signed-limit", d)
                ops.append("check-signed-i")
                continue
            if self.sony and op in (0x060, 0x070) and d == 31 and atom & 3 == 3:
                if signed(self.read_reg(x), 32) < signed(self.read_reg(y), 32) + int(op == 0x070):
                    raise Stop("signed-limit", d)
                ops.append("check-signed")
                continue
            if self.sony and op == 0x020 and atom & 255 == 255:
                if self.read_reg(x):
                    raise Stop("guest-event")
                ops.append("event-check")
                continue
            if generated and atom & 3 == 2 and (
                    op == 0x030 and d in (13, 25) or op == 0x038 and d == 13):
                if (self.read_reg(y) & 65535) + (op == 0x038) > (self.read_reg(x) & 65535):
                    raise Stop("guest-limit", d)
                ops.append("check-limit16")
                continue
            if self.sony and op in (0x020, 0x028) and (
                    d == 31 and atom & 3 in (1, 3) or d == 13 and atom & 3 == 1
                    or (self.pc == 0xA7320 and atom == 0x02834093)
                    or (self.pc == 0x10B810 and atom == 0x0201FF97)
                    or (self.pc == 0x98B30 and atom == 0x028028FF)
                    or (self.pc in (0x8E4B8, 0x96BC0) and atom == 0x028028FD)
                    or (self.pc == 0x98E60 and atom == 0x020022FF)
                    or (self.pc in (0xF7AA8, 0xF7B88) and atom == 0x0201AEFD)):
                mask = 255 if atom & 3 == 1 else MASK
                if ((self.read_reg(x) ^ self.read_reg(y)) & mask == 0) == (op == 0x028):
                    raise Stop("guest-check", d)
                ops.append("guest-check")
                continue
            if self.sony and op in (0x020, 0x028) and atom & 3 == 2 and (
                    d == 31 or (self.pc, atom) == (0x974F8, 0x028028FE)):
                if ((self.read_reg(x) ^ self.read_reg(y)) & 65535 == 0) == (op == 0x028):
                    raise Stop("guest-check", d)
                ops.append("guest-check16")
                continue
            if self.sony and op == 0x021 and d == 31:
                if self.read_reg(x) & 255 != atom & 255:
                    raise Stop("guest-check", d)
                ops.append("guest-check")
                continue
            if self.sony and (op in (0x023, 0x02B) or op == 0x028 and atom & 255 == 255):
                if (self.read_reg(x) == (0 if op == 0x028 else imm & MASK)) == (op != 0x023):
                    raise Stop("guest-check", d)
                ops.append("guest-check")
                continue
            if op in (0x100, 0x110, 0x118, 0x120, 0x130, 0x138, 0x170) and atom & 3 == 3:
                a, rhs = ((0, 0) if op == 0x118 and x == y
                          else (self.read_reg(x), self.read_reg(y)))
                name, value = {0x100: ("add", a + rhs), 0x120: ("and", a & rhs),
                               0x110: ("andn", a & ~rhs), 0x118: ("xor", a ^ rhs),
                               0x130: ("sub", a - rhs),
                               0x138: ("or", a | rhs), 0x170: ("sub.c", a - rhs)}[op]
            elif self.sony and op == 0x097 and x == d and imm in (1, 25) and (
                    0x174928 <= self.pc < 0x174E80 or 0x4CD88 <= self.pc < 0x4D2A8):
                a = self.read_reg(x)
                value = (a << imm) & MASK
                if (0x460, 0) not in self.csrs or a >> (33 - imm):
                    raise Stop("divide-input", a, imm)
                csr_writes[0x460, 0] = (self.csrs[0x460, 0] & ~1) | (a >> (32 - imm))
                name = "div.start"
            elif self.sony and (self.pc, atom) in ((0x98728, 0x0380280B), (0x97500, 0x0380280A),
                                                    (0x98B30, 0x0380280B), (0x96BD0, 0x03802895)):
                mask = (0, 255, 65535, MASK)[atom & 3]
                if self.read_reg(y) & mask >= self.read_reg(x) & mask:
                    raise Stop("divide-range")
                ops.append("div.check")
                continue
            elif self.sony and (self.pc in (0x98740, 0x98B50) and atom == 0x09590001
                                or self.pc == 0x8E468 and atom == 0x09594001
                                or self.pc == 0x96BD0 and atom == 0x095A8001):
                if (0x460, 0) not in self.csrs:
                    raise Stop("divide-input")
                a = self.read_reg(x) & 255
                csr_writes[0x460, 0] = (self.csrs[0x460, 0] & ~1) | (a >> 7)
                name, value = "div.start", a << 1 & 255
            elif self.sony and op & ~7 == 0x0D0 and op & 3 and imm == 1 and slot == "alu0" and (
                    0x8E470 <= self.pc <= 0x8E4A8 or
                    0x96BD8 <= self.pc <= 0x96C10 or
                    0xEE570 <= self.pc <= 0xEE5E8 or 0xEE6D0 <= self.pc <= 0xEE748 or
                    0x98B58 <= self.pc <= 0x98B90 or 0x98D50 <= self.pc <= 0x98E48 or
                    0x98E88 <= self.pc <= 0x98F00 or
                    0x98748 <= self.pc <= 0x98950 or 0x97508 <= self.pc <= 0x97580):
                step = b.words[0]
                width = 8 << ((op & 3) - 1)
                mask = (1 << width) - 1
                if step >> 20 != 0x068 or step & 3 != op & 3 or (0x460, 0) not in self.csrs:
                    raise Stop("divide-pair")
                divisor = self.read_reg((step >> 2) & 63) & mask
                rem = self.read_reg((step >> 8) & 63) & mask
                if not rem < divisor:
                    raise Stop("divide-range", rem, divisor)
                rem = 2 * rem + (self.csrs[0x460, 0] & 1)
                top = 0xFFFF0000 if self.pc == 0x97580 else 0
                put(step >> 14 & 63, (self.read_reg(2) & top if top else 0)
                    | (rem - divisor if rem >= divisor else rem))
                a = self.read_reg(x) & mask
                if op & 4:
                    csr_writes[0x460, 0] = (self.csrs[0x460, 0] & ~1) | (a >> (width - 1))
                name, value = "div.quotient", (a << 1 & mask) | int(rem >= divisor)
                value |= self.read_reg(0) & (0xFFFFFF00 if self.pc in (0x8E4A8, 0x96C10) else top)
            elif self.sony and op == 0x0D7 and x == d and imm == 1 and slot == "alu0" and (
                    (b.words[0] >> 20 == 0x068 and b.words[0] & 3 == 3)
                    or 0x174928 <= self.pc < 0x174E80 or 0x4CD88 <= self.pc < 0x4D2A8):
                step = b.words[0]
                if step >> 20 != 0x068 or step & 3 != 3 or (0x460, 0) not in self.csrs:
                    raise Stop("divide-pair")
                divisor = self.read_reg((step >> 2) & 63)
                rem = self.read_reg((step >> 8) & 63)
                if not 0 <= rem < divisor <= 0x7FFFFFFF:
                    raise Stop("divide-range", rem, divisor)
                rem = rem * 2 + (self.csrs[0x460, 0] & 1)
                put(step >> 14 & 63, rem - divisor if rem >= divisor else rem)
                a = self.read_reg(x)
                csr_writes[0x460, 0] = (self.csrs[0x460, 0] & ~1) | (a >> 31)
                name, value = "div.quotient", (a << 1) | int(rem >= divisor)
            elif self.sony and op == 0x13A and x == 63:
                name, value = "imm16", imm & 65535
                if generated and d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op == 0x182 and b.literal is not None and slot == "alu0":
                name, value = "addil", (self.read_reg(x) + b.literal) & 65535
                if generated and d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op == 0x1BA and b.literal is not None and slot == "alu0":
                name, value = "oril", (self.read_reg(x) | b.literal) & 65535
            elif self.sony and op == 0x1A2 and b.literal is not None and slot == "alu0":
                name, value = "andil", self.read_reg(x) & b.literal & 65535
            elif self.sony and op == 0x1E2 and b.literal is not None and slot == "alu0":
                name, value = "andil.c", self.read_reg(x) & b.literal & 65535
            elif self.sony and 0x008 <= op <= 0x00F:
                offset = signed(((op & 7) << 2) | (atom & 3), 5)
                name, value = "add-offset", self.read_reg(x) + self.read_reg(y) + offset
            elif self.sony and op in (0x1A9, 0x1AA, 0x1B9):
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                width = 16 if op == 0x1AA else 8
                name = f"select{width}"
                value = (self.read_reg(x) if self.flags.condition((op >> 3) & 6) else imm) & ((1 << width) - 1)
            elif self.sony and op in (0x198, 0x1A8, 0x1B8, 0x19B, 0x1AB, 0x1BB) and (
                    op in (0x198, 0x1A8, 0x1B8) and atom & 3
                    or op == 0x1AB or op in (0x19B, 0x1BB) and slot == "alu1"):
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                test = self.flags.condition((op >> 3) & 6)
                other = imm if op & 3 == 3 else self.read_reg(y)
                name, value = "select", self.read_reg(x) if test else other
                if not (op & 3):
                    mask = (0, 255, 65535, MASK)[atom & 3]
                    value &= mask
                    if (d < 8 and d == y or self.csrs.get(RESET_MODE)) and mask != MASK:
                        value |= self.read_reg(d) & ~mask
            elif self.sony and atom in (0x57B02203, 0x57B02101, 0x57B02103, 0x57B02201):
                csr_writes[0x570, x] = atom & 255
                ops.append("mode-write")
                continue
            elif self.sony and op == 0x113:
                name, value = "andni", self.read_reg(x) & ~imm
            elif self.sony and op == 0x133:
                name, value = "subi", self.read_reg(x) - imm
            elif self.sony and op in (0x1EB, 0x1FB) and slot == "alu1":
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                test = self.flags.condition((op >> 3) & 14)
                name, value = "select-signed-i", self.read_reg(x) if test else imm
            elif self.sony and op == 0x092 and (imm == 4 or generated and d < 8 and 0 <= imm < 16
                                                or self.pc == 0x8E4B8 and atom == 0x09200008):
                name = "sll16"
                value = (self.read_reg(d) & 0xFFFF0000) | (self.read_reg(x) << imm & 65535)
            elif self.sony and op in (0x160, 0x178) and atom & 3 == 3:
                a, rhs = self.read_reg(x), self.read_reg(y)
                name, value = ("or.c", a | rhs) if op == 0x178 else ("and.c", a & rhs)
                a, rhs = value, 0
            elif generated and op == 0x0A9 and imm == 1:
                a = self.read_reg(x) & 255
                name, value = "ror8", self.read_reg(d) & ~255 | (a >> 1) | (a & 1) << 7
            elif self.sony and op == 0x0AB and 0 < imm < 32:
                a = self.read_reg(x)
                name, value = "ror", (a >> imm) | (a << (32 - imm))
            elif self.sony and op == 0x0AA and 0 < imm < 16:
                a = self.read_reg(x)
                mask = 0xFFFF
                name, value = "ror", ((a & mask) >> imm) | (a << (16 - imm) & mask)
                if d < 8 or not generated:
                    value |= a & ~mask
            elif generated and d < 8 and atom & ~0x1C000 == 0x0DA03F01:
                # G 56c55 and ECC3C load DI/BX with 8000h from r63.
                name, value = "imm16", self.read_reg(d) & 0xFFFF0000 | 0x8000
            elif generated and op in (0x0E1, 0x0E2, 0x0E3) and imm == 0:
                bits = 8 << ((op & 3) - 1)
                mask = (1 << bits) - 1
                name, value = f"not{bits}", ~self.read_reg(x) & mask
                if d < 8:
                    value |= self.read_reg(d) & ~mask
            elif self.sony and op == 0x125 and (d == 62 or generated):
                key = (0x460, 0)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                value = self.read_reg(x) & atom & 255
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | (int(not value) << 6)
                                   | (value & 128) | ((1 - (value.bit_count() % 2)) << 2))
                name = "test8.x86" if d == 62 else "andi8.x86"
                if d != 62:
                    value |= self.read_reg(d) & ~255
            elif generated and op == 0x109 and imm == 0:
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                name = "adc8"
                value = self.read_reg(d) & ~255 | (self.read_reg(x) + (self.csrs[0x460, 0] & 1)) & 255
            elif self.sony and op == 0x10B and (imm == 0 or generated and imm == 1):
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                name, value = "adc", self.read_reg(x) + (self.csrs[0x460, 0] & 1) + imm
            elif self.sony and (op in (0x106, 0x107)
                                or generated and op in (0x186, 0x187) and b.literal is not None and slot == "alu0"
                                or op == 0x104 and atom & 3 in (2, 3)):
                k = atom & 3 if op == 0x104 else op & 3
                sign = (0, 128, 0x8000, SIGN)[k]
                mask = sign * 2 - 1
                a = self.read_reg(x) & mask
                rhs = (self.read_reg(y) if op == 0x104 else b.literal if op >= 0x186 else imm) & mask
                value = (a + rhs) & mask
                key = (0x460, 0)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                overflow = bool(~(a ^ rhs) & (a ^ value) & sign)
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | int(a + rhs > mask) | (int(not value) << 6)
                                   | (int(bool(value & sign)) << 7) | (int(overflow) << 11)
                                   | ((a ^ rhs ^ value) & 16) | ((1 - ((value & 255).bit_count() % 2)) << 2))
                name = "addil.x86" if op >= 0x186 else "add.x86"
                if k == 2 and d < 8:
                    value |= self.read_reg(d) & ~mask
            elif self.sony and (op in (0x127, 0x137)
                    or op in (0x1A7, 0x1B7) and b.literal is not None
                    or op in (0x114, 0x134, 0x124) and atom & 3 == 3):
                a = self.read_reg(x)
                rhs = (b.literal if op in (0x1A7, 0x1B7) else imm & MASK if op in (0x127, 0x137)
                       else self.read_reg(y))
                sub = op in (0x134, 0x137, 0x1B7)
                if op == 0x114:
                    rhs = ~rhs
                value = (a - rhs if sub else a & rhs) & MASK
                name = {0x114: "testn.x86", 0x134: "cmp.x86", 0x137: "cmpi.x86", 0x1B7: "cmpil.x86",
                        0x1A7: "andil.x86", 0x127: "testi.x86", 0x124: "test.x86"}[op]
                key = 0x460, 0
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                parity = int(bin(value & 255).count("1") % 2 == 0)
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | (int(value == 0) << 6)
                                   | ((value >> 31) << 7) | (parity << 2))
                if sub:
                    csr_writes[key] |= (int(a < rhs) | ((value ^ a ^ rhs) & 16)
                                        | (int(Flags.sub(a, rhs).o) << 11))
            elif self.sony and op == 0x08B and 0 <= imm < 32:
                name, value = "srai", signed(self.read_reg(x), 32) >> imm
            elif self.sony and op == 0x0CB and x == 63:
                name, value = "imm8", atom & 255
            elif self.sony and op in (0x1E8, 0x1F8) and atom & 3 == 3:
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                name = "select-signed"
                value = self.read_reg(x if self.flags.condition((op >> 3) & 14) else y)
            elif self.sony and op in (0x1A0, 0x1B0, 0x190, 0x1E0, 0x1F0) and atom & 3:
                test = self.x86cc((op >> 3) & 14)
                name, value = "select.x86", self.read_reg(x if test else y)
                value &= (0, 255, 65535, MASK)[atom & 3]
                if d == y and atom & 3 == 1:
                    value |= self.read_reg(d) & ~255
            elif self.sony and op == 0x09F and 0 < imm < 32:
                value = self.read_reg(x) >> imm
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                carry = self.read_reg(x) >> (imm - 1) & 1
                parity = int(bin(value & 255).count("1") % 2 == 0)
                name = "srli.x86"
                csr_writes[0x460, 0] = ((self.csrs[0x460, 0] & ~0x8D5) | (int(value == 0) << 6)
                                         | (parity << 2) | carry)
            elif self.sony and op in (0x101, 0x139):
                a = self.read_reg(x)
                name = "add8" if op == 0x101 else "or8"
                value = (a + imm if op == 0x101 else a | imm) & 255
                if generated and d != 62:
                    value |= self.read_reg(d) & ~255
            elif self.sony and op == 0x120 and atom & 3 in (1, 2):
                mask = 255 if atom & 3 == 1 else 65535
                name, value = "and-part", self.read_reg(x) & self.read_reg(y) & mask
                if generated:
                    value |= self.read_reg(d) & ~mask
            elif self.sony and op == 0x13A:
                name, value = "ori16", (self.read_reg(x) | imm) & 65535
                if generated:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op == 0x11A:
                name, value = "xori16", (self.read_reg(x) ^ imm) & 65535
            elif self.sony and op in (0x100, 0x130) and atom & 3 == 1:
                a, rhs = self.read_reg(x), self.read_reg(y)
                name = "sub8" if op == 0x130 else "add8"
                value = (a - rhs if op == 0x130 else a + rhs) & 255
                if generated and d != 62:
                    value |= self.read_reg(d) & ~255
            elif self.sony and op in (0x193, 0x1A3, 0x1B3, 0x1E3, 0x1F3) and slot == "alu1":
                test = self.x86cc((op >> 3) & 14)
                name, value = "select.x86", self.read_reg(x) if test else imm
            elif self.sony and op == 0x012 and atom & 3 == 3 and not generated:
                name, value = "add-offset", self.read_reg(x) + self.read_reg(y) + 11
            elif self.sony and (op == 0x01A or generated and (
                    op == 0x01D and atom & 3 in (0, 2) or op == 0x01B and atom & 3 == 1)):
                displacement = ((op & 7) * 4 + (atom & 3) + 16) % 32 - 16
                name, value = "add-offset", self.read_reg(x) + self.read_reg(y) + 4 * displacement
            elif self.sony and op == 0x090 and atom & 3 == 3:
                name, value = "sll", self.read_reg(x) << (self.read_reg(y) & 31)
            elif self.sony and op == 0x088 and atom & 3 == 3:
                name, value = "sra", signed(self.read_reg(x), 32) >> (self.read_reg(y) & 31)
            elif self.sony and op == 0x098 and atom & 3 == 3:
                name, value = "srl", self.read_reg(x) >> (self.read_reg(y) & 31)
            elif self.sony and op == 0x07B and imm in (7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26, 27, 29, 30, 31):
                name, value = "shift-count", self.read_reg(x) & 31
            elif generated and op == 0x0B1 and imm == 1:
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                value = self.read_reg(d) & ~255 | self.read_reg(x) << 1 & 255
                name, value = "rcl8", value | self.csrs[0x460, 0] & 1
            elif generated and op == 0x0BB and 0 < imm < 32:
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                pair = self.read_reg(x) | (self.csrs[0x460, 0] & 1) << 32
                name, value = "rcr32", pair >> imm | pair << (33 - imm)
            elif self.sony and (op in (0x0B4, 0x0BC) and atom & 3
                                or generated and op in (0x0B5, 0x0B6, 0x0B7, 0x0BF) and imm == 1):
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                flags = self.csrs[0x460, 0]
                count = imm if op & 3 else self.read_reg(y) & 31
                bits = 4 << ((op if op & 3 else atom) & 3)
                count %= bits + 1
                mask = (1 << bits) - 1
                pair = (self.read_reg(x) & mask) | (flags & 1) << bits
                left = not op & 8
                n = bits + 1 - count if left else count
                pair = (pair >> n | pair << (bits + 1 - n)) & ((1 << (bits + 1)) - 1)
                name, value = f"rcl{bits}.x86" if left else f"rcr{bits}.x86", pair & mask
                if count:
                    flags = flags & ~1 | pair >> bits
                    if count == 1:
                        other = flags if left else value >> (bits - 2)
                        flags = flags & ~0x800 | (((value >> (bits - 1)) ^ other) & 1) << 11
                    csr_writes[0x460, 0] = flags
                if (d < 8 or generated and bits == 8) and bits < 32:
                    value |= self.read_reg(d) & ~mask
            elif self.sony and (op in (0x0A4, 0x0AC) and atom & 3
                                or generated and (op, imm) in (
                                    (0x0A6, 1), (0x0A7, 8), (0x0A7, 16), (0x0AE, 1), (0x0AF, 16))):
                a, count = self.read_reg(x), imm if op & 3 else self.read_reg(y) & 31
                left = op in (0x0A4, 0x0A6, 0x0A7)
                bits = 8 << (((op if op & 3 else atom) & 3) - 1)
                a &= (1 << bits) - 1
                n = (count if left else -count) % bits
                name = "rol.x86" if left else "ror.x86"
                value = ((a << n) | (a >> (bits - n))) & ((1 << bits) - 1)
                key = 0x460, 0
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                if count:
                    carry = value & 1 if left else value >> (bits - 1)
                    flags = self.csrs[key] & ~1 | carry
                    if count == 1:
                        overflow = value >> (bits - 1) ^ (carry if left else (value >> (bits - 2)) & 1)
                        flags = flags & ~0x800 | overflow << 11
                    csr_writes[key] = flags
                if (op == 0x0AE or generated) and d < 8:
                    value |= self.read_reg(d) & ~((1 << bits) - 1)
            elif self.sony and atom & 3 == 3 and (op, self.pc) in ((0x0D4, 0xFADF0), (0x0DC, 0xFAF50)):
                key = 0x460, 0
                if key not in self.csrs or key in csr_writes:
                    raise Stop("unmodeled-csr", *key)
                a = self.read_reg(x)
                if op == 0x0D4:
                    name, value, carry = "shld1", (a << 1 & MASK) | self.read_reg(y) >> 31, a >> 31
                else:
                    name, value, carry = "shrd1", (a >> 1) | (self.read_reg(y) & 1) << 31, a & 1
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | int(not value) << 6 | carry
                                   | ((value >> 31) << 7) | ((1 - ((value & 255).bit_count() & 1)) << 2)
                                   | (((a ^ value) >> 31) << 11))
            elif self.sony and op == 0x0A0 and atom & 3 == 3:
                a, count = self.read_reg(x), self.read_reg(y) & 31
                name, value = "rol", (a << count) | (a >> (32 - count))
            elif self.sony and op == 0x0E0 and y == 63 and atom & 3 in (1, 2):
                bits = 8 if atom & 3 == 1 else 16
                name, value = f"not{bits}", ~self.read_reg(x) & ((1 << bits) - 1)
            elif self.sony and op == 0x099 and 0 <= imm < 8:
                name, value = "srli8", (self.read_reg(x) & 255) >> imm
                if generated and d < 8:
                    value |= self.read_reg(d) & ~255
            elif self.sony and op == 0x09A and 0 <= imm < 16:
                name, value = "srli16", (self.read_reg(x) & 65535) >> imm
            elif self.sony and (op == 0x134 and atom & 3 == 2 or op == 0x136
                                or op == 0x1B6 and b.literal is not None and slot == "alu0"):
                a = self.read_reg(x) & 65535
                rhs = (b.literal if op == 0x1B6 else imm if op == 0x136 else self.read_reg(y)) & 65535
                value = (a - rhs) & 65535
                if (0x460, 0) not in self.csrs:
                    raise Stop("unmodeled-csr", 0x460, 0)
                parity = int(bin(value & 255).count("1") % 2 == 0)
                csr_writes[0x460, 0] = ((self.csrs[0x460, 0] & ~0x8D5) | (int(value == 0) << 6)
                                         | ((value >> 15) << 7) | (parity << 2)
                                         | int(a < rhs) | ((a ^ rhs ^ value) & 16)
                                         | ((((a ^ rhs) & (a ^ value)) >> 15) << 11))
                name = "cmpil.x86" if op == 0x1B6 else "cmp16.x86" if d == 62 else "sub16.x86"
                if d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op == 0x102:
                name, value = "addi16", (self.read_reg(x) + imm) & 65535
                if generated and d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op in (0x100, 0x130) and atom & 3 == 2:
                a, rhs = self.read_reg(x), self.read_reg(y)
                name, value = "arith16", (a + rhs if op == 0x100 else a - rhs) & 65535
                if d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op in (0x10C, 0x12C) and atom & 3 >= 2:
                key = 0x460, 0
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                bits = 4 << (atom & 3)
                sign = 1 << (bits - 1)
                mask = 2 * sign - 1
                a, rhs = self.read_reg(x) & mask, self.read_reg(y) & mask
                sub = op == 0x12C
                name = f"{'sbb' if sub else 'adc'}{bits}.x86"
                carry = self.csrs[key] & 1
                total = a - rhs - carry if sub else a + rhs + carry
                value = total & mask
                overflow = (a ^ rhs if sub else ~(a ^ rhs)) & (a ^ value) & sign
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | int(not 0 <= total <= mask)
                                   | ((1 - (value & 255).bit_count() % 2) << 2)
                                   | ((value ^ a ^ rhs) & 16) | (int(value == 0) << 6)
                                   | (int(bool(value & sign)) << 7) | (int(bool(overflow)) << 11))
                if d < 8:
                    value |= self.read_reg(d) & ~mask
            elif self.sony and (op in (0x104, 0x10C, 0x12C, 0x134) and atom & 3 == 1
                                or generated and (op == 0x105 or op == 0x10D and imm == 0)
                                or self.pc == 0x8E4C0 and atom == 0x10502200
                                or op in (0x0C5, 0x0F5) and imm == 1 and (generated or d == 36 and x == 28)
                                or op == 0x135 and (d == 62 or generated)):
                key = 0x460, 0
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                a = self.read_reg(x) & 255
                unary = op in (0x0C5, 0x0F5)
                rhs = 1 if unary else atom & 255 if op in (0x105, 0x10D, 0x135) else self.read_reg(y) & 255
                sub = op in (0x134, 0x135, 0x0F5, 0x12C)
                name = {0x0C5: "inc8.x86", 0x0F5: "dec8.x86"}.get(op, "sub8.x86" if sub else "add8.x86")
                value = a - rhs if sub else a + rhs
                if op in (0x10C, 0x10D):
                    name = "adc8.x86"
                    value += self.csrs[key] & 1
                elif op == 0x12C:
                    name = "sbb8.x86"
                    value -= self.csrs[key] & 1
                carry = self.csrs[key] & 1 if unary else int(value < 0 or value > 255)
                value &= 255
                overflow = ((a ^ rhs if sub else ~(a ^ rhs)) & (value ^ a)) >> 7 & 1
                parity = int(bin(value).count("1") % 2 == 0)
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | carry | (parity << 2)
                                   | ((value ^ a ^ rhs) & 16) | (int(value == 0) << 6)
                                   | (value & 128) | (overflow << 11))
                if generated and d != 62 or self.pc in (0x8E460, 0x8E4C0):
                    value |= self.read_reg(d) & ~255
            elif self.sony and (op in (0x124, 0x11C, 0x094, 0x13C) and atom & 3
                                or op == 0x09C and atom & 3 or op == 0x08C and atom & 3 == 3
                                or generated and op == 0x08F and atom & 255 == 3
                                or generated and op == 0x11D
                                or generated and op in (0x095, 0x09D)
                                or op in (0x096, 0x097, 0x09E, 0x126, 0x13D, 0x13E, 0x13F)
                                or op in (0x19E, 0x1A6, 0x1BE, 0x1BF) and slot == "alu0" and b.literal is not None):
                key = 0x460, 0
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                a = self.read_reg(x)
                immediate = op in (0x08F, 0x095, 0x096, 0x097, 0x09D, 0x09E, 0x11D, 0x126, 0x13D, 0x13E, 0x13F,
                                   0x19E, 0x1A6, 0x1BE, 0x1BF)
                rhs = b.literal if op in (0x19E, 0x1A6, 0x1BE, 0x1BF) else imm if immediate else self.read_reg(y)
                bits = 8 << (((op if immediate else atom) & 3) - 1)
                mask = (1 << bits) - 1
                a, rhs = a & mask, rhs & mask
                carry = overflow = 0
                if op in (0x08C, 0x08F, 0x094, 0x095, 0x096, 0x097, 0x09C, 0x09D, 0x09E):
                    if rhs == 0:
                        if bits < 32 and (d < 8 or generated and d != 62):
                            a |= self.read_reg(d) & ~mask
                        put(d, a)
                        ops.append("shift-zero")
                        continue
                    if rhs > 31:
                        raise Stop("shift-count", rhs)
                    if op in (0x08C, 0x08F):
                        name, value = "sar.x86", signed(a, 32) >> rhs & mask
                        carry = a >> (rhs - 1) & 1
                    elif op in (0x09C, 0x09D, 0x09E):
                        name, value = "shr.x86", a >> rhs
                        carry = a >> (rhs - 1) & 1
                    else:
                        name, value = "shl.x86", a << rhs & mask
                        carry = a >> (bits - rhs) & 1 if rhs <= bits else 0
                    if rhs == 1:
                        overflow = (a ^ value) >> (bits - 1)
                elif op in (0x13C, 0x13D, 0x13E, 0x13F, 0x1BE, 0x1BF):
                    name, value = "oril.x86" if op in (0x1BE, 0x1BF) else "or.x86", a | rhs
                elif op == 0x1A6:
                    name, value = "andil.x86", a & rhs
                elif op == 0x19E:
                    name, value = "xoril.x86", a ^ rhs
                else:
                    name, value = ("and.x86", a & rhs) if op in (0x124, 0x126) else ("xor.x86", a ^ rhs)
                parity = int(bin(value & 255).count("1") % 2 == 0)
                csr_writes[key] = ((self.csrs[key] & ~0x8D5) | carry | (int(value == 0) << 6)
                                   | ((value >> (bits - 1)) << 7) | (parity << 2) | (overflow << 11))
                if bits < 32 and (d < 8 or generated and d != 62):
                    value |= self.read_reg(d) & ~mask
            elif self.sony and op == 0x161:
                name, value = "andi8.c", self.read_reg(x) & atom & 255
            elif self.sony and op == 0x162 and d == 62:
                name, value = "andi16.c", (self.read_reg(x) & imm) & 65535
            elif self.sony and op == 0x171 and d == 62:
                a, rhs = self.read_reg(x) & 255, atom & 255
                name, value = "subi8.c", a - rhs
            elif self.sony and op in (0x122, 0x143):
                a = self.read_reg(x)
                name, value = ("andi16", a & imm & 65535) if op == 0x122 else ("add16", (a + imm) & 65535)
            elif self.sony and op == 0x092 and d >= 8 and 0 <= imm < 16:
                name, value = "slli16", (self.read_reg(x) << imm) & 65535
            elif self.sony and op in (0x121, 0x11B):
                name = "mask8" if op == 0x121 else "xori"
                value = self.read_reg(x) & (atom & 255) if op == 0x121 else self.read_reg(x) ^ imm
                if op == 0x121 and generated and d != 62:
                    value |= self.read_reg(d) & ~255
            elif self.sony and op in (0x04B, 0x053, 0x05B):
                shift = (op - 0x40) >> 3
                name, value = f"sh{shift}addi", (self.read_reg(x) << shift) + imm
            elif self.sony and (op == 0x014 and atom & 3 == 0 or generated and op in (0x014, 0x015)):
                displacement = signed(((op & 7) << 2) | (atom & 3), 5)
                name, value = "add-offset", self.read_reg(x) + self.read_reg(y) + 2 * displacement
            elif self.sony and (op == 0x1CB or op == 0x1C8 and atom & 3 == 3):
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                name = "select-sign"
                value = self.read_reg(x) if self.flags.s else imm if op == 0x1CB else self.read_reg(y)
            elif self.sony and op == 0x1A1 and slot == "alu1":
                name, value = "select8.x86", (self.read_reg(x) if self.x86cc(4) else imm) & 255
            elif generated and op == 0x191 and slot == "alu1" and not imm:
                name, value = "select8.x86", self.read_reg(x) & 255 if self.x86cc(2) else 0
                if d < 8:
                    value |= self.read_reg(d) & ~255
            elif self.sony and op == 0x119:
                name, value = "xori8", (self.read_reg(x) ^ imm) & 255
            elif self.sony and op in (0x0C6, 0x0C7, 0x0F6, 0x0F7) and (
                    d == x < 8 or d == 36 and x == 28 or generated) and imm == 1:
                key = (0x460, 0)
                if key not in self.csrs:
                    raise Stop("unmodeled-csr", *key)
                sign = SIGN if op & 1 else 0x8000
                mask = sign * 2 - 1
                a = self.read_reg(x) & mask
                dec = op >= 0x0F6
                r = (a + (-1 if dec else 1)) & mask
                of = a == (sign if dec else sign - 1)
                csr_writes[key] = ((self.csrs[key] & ~0x8D4) | (int(not r) << 6)
                                   | (int(bool(r & sign)) << 7) | (int(of) << 11)
                                   | ((a ^ r) & 16) | ((1 - ((r & 255).bit_count() % 2)) << 2))
                name = "dec.x86" if dec else "inc.x86"
                value = (self.read_reg(d) & ~mask if d < 8 else 0) | r
            elif self.sony and op in (0x048, 0x050, 0x058) and atom & 3 == 2 and (d == y or generated):
                shift = (op - 0x40) >> 3
                upper = self.read_reg(d) & ~65535 if d == y or d < 8 else 0
                name = f"sh{shift}add16"
                value = upper | ((self.read_reg(x) << shift) + self.read_reg(y)) & 65535
            elif self.sony and op == 0x0E0 and y == 63 and atom & 3 == 3:
                name, value = "not32", ~self.read_reg(x)
            elif generated and op in (0x012, 0x013):
                offset = ((op & 7) * 4 + (atom & 3)) * 2
                name, value = "add-offset", self.read_reg(x) + self.read_reg(y) + offset
            elif self.sony and op == 0x091 and (imm == 4 or generated and imm in (1, 7)):
                value = self.read_reg(x) << imm & 255
                if d < 8 or generated and d != 62:
                    value |= self.read_reg(d) & ~255
                name = "slli8"
            elif self.sony and op == 0x110 and atom & 3 == 1:
                name, value = "andn8", (self.read_reg(x) & ~self.read_reg(y)) & 255
                if d < 8:
                    value |= self.read_reg(d) & ~255
            elif generated and op == 0x0C3 and imm == 1:
                name, value = "inc32", self.read_reg(x) + 1
            elif generated and op in (0x0C2, 0x0F2) and imm == 1:
                name = "inc16" if op == 0x0C2 else "dec16"
                value = (self.read_reg(x) + (1 if op == 0x0C2 else -1)) & 65535
                if d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op in (0x048, 0x050, 0x058) and atom & 3 == 3:
                shift = (op - 0x40) >> 3
                name, value = f"sh{shift}add", (self.read_reg(x) << shift) + self.read_reg(y)
            elif self.sony and op == 0x0C8 and x == 63 and atom & 3 == 3:
                name, value = "zext8", self.read_reg(y) & 255
            elif self.sony and op == 0x0C8 and (x == y and atom & 3 == 3
                                                  or y == 0 and atom & 3 == 2):
                name, value = "sext8", signed(self.read_reg(x) & 255, 8)
            elif self.sony and atom in (0x119AECFF, 0x091AAB01, 0x1399EA01):
                a = self.read_reg(x)
                name, value = "history", (a ^ 255 if op == 0x119 else
                                          a << 1 if op == 0x091 else a | 1) & 255
            elif self.sony and op == 0x0C8 and y == 0 and atom & 3 == 3:
                name, value = "sext16", signed(self.read_reg(x) & 65535, 16)
            elif self.sony and op == 0x140 and atom & 3 == 3:
                name, value = "add16", (self.read_reg(x) + self.read_reg(y)) & 65535
            elif self.sony and op == 0x118 and atom & 3 == 1 and self.csrs.get(RESET_MODE):
                name = "xor8"
                value = self.read_reg(d) & ~255 | (self.read_reg(x) ^ self.read_reg(y)) & 255
            elif generated and op == 0x118 and atom & 3 == 2:
                name, value = "xor16", (self.read_reg(x) ^ self.read_reg(y)) & 65535
                if d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op == 0x138 and atom & 3 in (1, 2):
                width = 0xFF if atom & 3 == 1 else 0xFFFF
                name, value = "or-part", (self.read_reg(x) | self.read_reg(y)) & width
                if (d < 8 or x == d or self.csrs.get(RESET_MODE)
                        or 0x1789D8 <= self.pc < 0x178AB0
                        or d == 46 and x < 4 and width == 255 and 0xF5BB0 <= self.pc <= 0xF5E00):
                    value |= self.read_reg(d) & ~width
            elif self.sony and (op == 0x170 and d == 62 and atom & 3 in (1, 2) or op == 0x172):
                width = 8 if op == 0x170 and atom & 3 == 1 else 16
                a = self.read_reg(x) << (32 - width) & MASK
                rhs = (imm if op == 0x172 else self.read_reg(y)) << (32 - width) & MASK
                name, value = f"sub{width}.c", a - rhs
                if d != 62:
                    value = self.read_reg(d) & ~65535 | (value & MASK) >> 16
            elif op == 0x137 and d == 62:
                a, rhs = self.read_reg(x), atom & 255
                name, value = "cmpu.c", a - rhs
            elif op == 0x0A3 and 0 <= imm < 32:
                a = self.read_reg(x)
                name, value = "roli", (a << imm) | (a >> (32 - imm))
            elif self.sony and (op == 0x150 and atom & 3 == 3 or op == 0x153):
                mask = self.read_reg(y) if op == 0x150 else imm
                a, rhs = self.read_reg(x) & ~mask, 0
                name, value = "andn.c" if op == 0x150 else "andni.c", a
            elif self.sony and op == 0x17B:
                a, rhs = self.read_reg(x) | (imm & MASK), 0
                name, value = "ori.c", a
            elif op in (0x103, 0x123, 0x13B, 0x163, 0x173):
                a, rhs = self.read_reg(x), imm & MASK
                name, value = {0x103: ("addi", a + rhs), 0x123: ("andi", a & rhs),
                               0x13B: ("ori", a | rhs), 0x163: ("andi.c", a & rhs),
                               0x173: ("subi.c", a - rhs)}[op]
            elif op in (0x093, 0x09B) and 0 <= imm < 32:
                a = self.read_reg(x)
                name, value = ("slli", a << imm) if op == 0x093 else ("srli", a >> imm)
            elif self.sony and op == 0x1B2 and slot == "alu0" and b.literal is not None:
                name, value = "subl16", (self.read_reg(x) - b.literal) & 0xFFFF
                if generated and d < 8:
                    value |= self.read_reg(d) & ~65535
            elif self.sony and op in (0x19B, 0x1B3) and slot == "alu0" and b.literal is not None:
                a = self.read_reg(x)
                name, value = ("xorl", a ^ b.literal) if op == 0x19B else ("subl", a - b.literal)
            elif self.sony and op == 0x1F2 and d == 62 and slot == "alu0" and b.literal is not None:
                name, a, rhs = "subil.c", self.read_reg(x) & 65535, b.literal & 65535
                value = a - rhs
            elif (generated and op == 0x1F3 and d == 62 and slot == "alu0"
                  and b.literal is not None and atom & 1 and atom & 255 <= 31):
                name, a, rhs = "subil.c", self.read_reg(x), b.literal
                value = a - rhs
            elif (op in (0x183, 0x1A3, 0x1BB, 0x1F3, 0x1E3) and slot == "alu0"
                  and b.literal is not None and atom & 255 == 0):
                a, rhs = self.read_reg(x), b.literal
                name, value = {0x183: ("addil", a + rhs), 0x1A3: ("andil", a & rhs),
                               0x1BB: ("oril", a | rhs), 0x1F3: ("subil.c", a - rhs),
                               0x1E3: ("andil.c", a & rhs)}[op]
            elif op == 0x139 and x == y == 63 and atom & 3 == 3:
                name, value = "ones", MASK
            else:
                raise Stop("unknown-alu", slot, hex(op), hex(atom))
            if name.endswith(".c"):
                if new_flags is not None:
                    raise Stop("flags-collision")
                new_flags = (Flags.sub(value & MASK, 0) if op in (0x161, 0x162, 0x163, 0x1E2, 0x1E3)
                             else Flags.sub(a, rhs))
            put(d, value)
            ops.append(name)

        if (b.literal is not None and b.literal != NOP and not (self.sony and b.literal == 0)
                and not (generated and b.literal == 0xDEADBABE)
                and not any(name in ops for name in ("addil", "andil", "oril", "subil.c",
                                                      "andil.c", "andil.x86", "oril.x86", "cmpil.x86",
                                                      "subl", "xorl", "subl16", "xoril.x86", "addil.x86"))):
            raise Stop("unconsumed-literal", hex(b.literal))
        if b.memory is not None:
            if len(b.words) == 4 and b.memory & 0x60000000:
                raise Stop("unknown-lsu", "extension", hex(b.memory))
            atom = b.memory & 0x1FFFFFFF
            op, d, x, y = atom >> 20, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63
            if atom == LSU_NOP:
                ops.append("nop.lsu")
            elif (self.sony and op == 0x024 and d == 8 and x == 0 and atom & 3 == 3
                  and 0xA7D48 <= self.pc <= 0xA7D70):
                addr = self.read_reg(y)
                if (addr & 31 or not self.read_reg(40) <= addr < self.read_reg(38)
                        or not 0xC0000 <= addr < 0x100000 or self.pending):
                    raise Stop("shadow-sync", addr)
                ops.append("shadow-sync")
            elif (self.sony and op == 0x024 and d == 12 and x == 0 and atom & 3 == 3
                  and (self.pc, self.read_reg(y)) in ((0x11C8E0, 0x179AA8), (0x11C8F0, 0x179AC8))):
                if (tuple(self.pending) != (0x20A65C, 0x175878, 0x179AA8)
                        or self.pending[0x175878] != self.pending[0x179AA8]):
                    raise Stop("vector-sync")
                ops.append("vector-sync")
            elif (self.sony and op == 0x024 and d == 12 and x == 0 and atom & 3 == 3
                  and self.pc in (0x116810, 0x116820) and self.csrs.get(RESET_MODE)):
                addr = self.read_reg(y)
                if self.pending or not b.commit or addr & 31 or not 0x1AA800 <= addr < 0x1B0D80:
                    raise Stop("stub-code", addr)
                lo, hi = max(0x1AA830, addr), min(0x1B0D70, addr + 32)
                if lo < hi and self.mem.read(RAM, lo, hi - lo) != self.mem.read(RAM, 0x11AE30, 8) * ((hi - lo) // 8):
                    raise Stop("stub-code", addr)
                ops.append("publish-stub")
            elif (self.sony and op == 0x024 and d == 12 and x == 0 and atom & 3 == 3
                  and self.pc in (0x52040, 0x52050, 0x55BB8, 0x55BC0) and self.csrs.get(RESET_MODE)):
                addr = self.read_reg(y)
                start, end = (0x521C0, 0x570C0) if self.pc < 0x55000 else (0x46000, 0x4D340)
                if self.pc >= 0x55000 and self.pcs[0x52550]:
                    start, end = 0x8E000, 0x1AA840
                if addr & 31 or not start <= addr < end or self.pending or not b.commit:
                    raise Stop("reset-code", addr)
                self.mem.locate(RAM, addr, 32)
                ops.append("publish-reset-code")
            elif (self.sony and self.csrs.get(RESET_MODE) and self.pc in (0x8E298, 0x8E2A0)
                  and op == 0x024 and d == 12 and x == 0 and atom & 3 == 3):
                addr, dest = self.read_reg(y), self.read_reg(58)
                if (self.pending or not b.commit or addr != (dest & ~63) + 32 * (self.pc == 0x8E2A0)
                        or dest & 3 or not 0x1757E0 <= dest < 0x179A48):
                    raise Stop("sync-template", addr, dest)
                self.mem.locate(RAM, addr, 32)
                ops.append("sync-template")
            elif self.sony and op == 0x024 and d == 12 and x == 0 and atom & 3 == 3:
                # E8410/E8420 touch both halves of each 64-byte code line.
                addr = self.read_reg(y)
                if self.pending or not b.commit:
                    raise Stop("sync-pending")
                if not self.pool_base <= addr < self.pool_end or addr & 31:
                    raise Stop("code-line", addr)
                for offset, pair in enumerate(struct.iter_unpack("<Q", self.mem.read(RAM, addr, 32))):
                    key = PUBLISHED, addr + offset * 8
                    csr_writes[key] = pair[0]
                ops.append("publish-code")
            elif self.sony and atom == 0x01700000 and self.pc == 0x116A78:
                if self.pending or b.words[0] != 0x4E8038FF:
                    raise Stop("restart-control")
                ops.append("restart-control")
            elif self.sony and 0x50DC0 <= self.pc < 0x50FC0 and op == 0x094 and d == 12:
                addr, high = self.read_reg(y), atom & 3 == 1
                if (x >= 32 or self.pc != 0x50DC0 + x * 16 + high * 8
                        or addr != 0x8C3C0 + x * 16 + high * 8 or atom & 3 not in (1, 3)
                        or (WIDE, x) not in self.csrs):
                    raise Stop("reset-wide", x, addr)
                value = self.csrs[WIDE, x]
                if high:
                    old = int.from_bytes(self.mem.read(RAM, addr, 4), "little")
                    stores[addr] = (old & ~65535) | value >> 64
                else:
                    self.mem.locate(RAM, addr, 8)
                    stores[addr], stores[addr + 4] = value & MASK, value >> 32 & MASK
                ops.append("st.extended")
            elif self.sony and atom == 0x02C00003:
                # At A4840 this orders the PCI access while stack stores
                # remain speculative. The bundle commit flag controls them.
                ops.append("fence-profile")
            elif self.sony and (atom == 0x0C4700A1 or
                                atom == 0x060004A3 and self.pc == 0x129BC0):
                self.mem.locate(RAM, self.read_reg(y), 32)
                ops.append("ram-check")
            elif self.sony and self.pc == 0xD3C08 and atom == 0x008070A1:
                addr = self.read_reg(y)
                self.guest_word(addr & ~3, 1)
                addr = self.page_address(addr)
                flags = self.mem.read(RAM, self.csrs[LOCAL + 5, 0x5F] + (addr >> 12), 1)[0]
                if flags & ~0x20 != 0x18 or self.read_reg(41) not in (0x08, 0x18):
                    raise Stop("guest-page-tag", addr, flags, self.read_reg(41))
                put(d, (addr & ~4095) | 0x19)
                ops.append("guest-tag-data")
            elif self.sony and (atom in (0x0089F0B9, 0x008BB0B9) and 0xFF000 <= self.pc <= 0x106000
                                or atom == 0x0089F089 and self.pc == 0xBBF18):
                addr = self.read_reg(y)
                self.guest_data(addr, 1)
                if self.csrs.get((LOCAL + 5, 0x23), MASK) & SIGN:
                    raise Stop("guest-page", addr)
                put(d, (self.page_address(addr) & ~4095) | 1)
                ops.append("guest-tag-valid")
            elif self.sony and atom == 0x00827029 and self.pc == 0xCE5C0:
                addr = self.read_reg(y)
                self.guest_data(addr, 1)
                if self.csrs.get((0x4B0, 0)) != 0:
                    raise Stop("translation-tag")
                put(d, 0)
                ops.append("guest-tag-miss")
            elif self.sony and atom == 0x0C0030E9:
                addr = self.read_reg(y)
                self.guest_data(addr, 1)
                ops.append("guest-check-fetch")
            elif self.sony and op in (0x0D0, 0x0D8) and x == 18 and d == 0 and atom & 3 in (2, 3):
                addr = self.read_reg(y) - (4 if op & 8 else 0)
                if not (addr in (0x1CF, 0xFF40) and atom & 3 == 2 or
                        addr in (0xCF8, 0xFFA0) and atom & 3 == 3 or
                        0xCFC <= addr <= 0xD00 - (1 << ((atom & 3) - 1))):
                    raise Stop("unmodeled-port", addr)
                ops.append("port-check-in")
            elif self.sony and op in (0x0D4, 0x0DC) and x == 0 and d == 26 and atom & 3 in (2, 3):
                addr = self.read_reg(y) - (4 if op & 8 else 0)
                width = 1 << ((atom & 3) - 1)
                if not (width == 2 and addr in VGA16
                        or addr in (0xCF8, 0xFFA0, 0xFFA4, 0xFF98) and width == 4
                        or 0xCFC <= addr <= 0xD00 - width):
                    raise Stop("unmodeled-port", addr)
                ops.append("port-check")
            elif self.sony and (self.pc, atom) in (
                    (0x990C0, 0x05001267), (0x990C8, 0x0580128B),
                    (0x99540, 0x05428067), (0x99548, 0x05C280A3)):
                addr = self.read_reg(y) - (4 if op & 8 else 0)
                if addr != 0xFFA0 and (not op & 4 or addr not in (0xFFA4, 0xFF98)):
                    raise Stop("unmodeled-port", addr)
                if op == 0x50:
                    put(0, MASK)
                    reads.append(("port", addr, MASK))
                elif op == 0x54:
                    csr_writes[IO, addr] = self.read_reg(0)
                ops.append({0x50: "in32", 0x54: "out32", 0x58: "in32-tail", 0x5C: "out32-tail"}[op])
            elif self.sony and (self.pc, atom) in ((0x97EF0, 0x05428066), (0x97EF8, 0x05C280A2)):
                addr = self.read_reg(y) - (4 if op == 0x5C else 0)
                if addr not in VGA16:
                    raise Stop("unmodeled-port", addr)
                if op == 0x54:
                    value = self.read_reg(0) & 65535
                    csr_writes[IO, addr] = value
                    if addr in VGA_INDEXED:
                        csr_writes[VGA, addr] = value & 255
                        csr_writes[VGA, addr << 8 | (value & 255)] = value >> 8
                    if addr == 0x1CF:
                        index = self.csrs.get((IO, 0x1CE))
                        if not (index == 0 and value in (0xB0C0, 0xB0C5)
                                or index == 4 and value in (0, 2)
                                or index == 5 and 0 <= value <= 9
                                or (index, value) in ((1, 640), (2, 480), (3, 16), (4, 1))):
                            raise Stop("vbe-write", index, value)
                        if index == 4 and value == 1:
                            if [self.csrs.get((VBE, i)) for i in (1, 2, 3)] != [640, 480, 16]:
                                raise Stop("vbe-mode")
                            csr_writes[VGA, 0x3CE05] = 0x40
                        csr_writes[VBE, index] = value
                ops.append("out16" if op == 0x54 else "out16-tail")
            elif self.sony and (self.pc, atom) in ((0x97960, 0x05001266), (0x97968, 0x0580128A)):
                addr = self.read_reg(y) - (4 if op == 0x58 else 0)
                if addr not in (0x1CF, 0xFF40):
                    raise Stop("unmodeled-port", addr)
                if op == 0x50 and addr == 0xFF40:
                    put(0, self.read_reg(0) | 65535)
                    reads.append(("port", addr, 65535))
                elif op == 0x50:
                    index = self.csrs.get((IO, 0x1CE))
                    caps = {1: 16000, 3: 32} if self.csrs.get((VBE, 4), 0) & 2 else {}
                    value = {0: self.csrs.get((VBE, 0), 0xB0C5), 4: self.csrs.get((VBE, 4), 0),
                             5: self.csrs.get((VBE, 5), 0), 10: 256, **caps}.get(index)
                    if value is None:
                        raise Stop("vbe-read", index)
                    put(0, self.read_reg(0) & 0xFFFF0000 | value)
                    reads.append(("port", addr, value))
                ops.append("in16" if op == 0x50 else "in16-tail")
            elif self.sony and atom in (0x0C4680A1, 0x0C0F92A1, 0x0C0012A1):
                # Access checks. The actual transfer is separate.
                addr = self.read_reg(y)
                if (addr not in OUT8 and not 0xCFC <= addr <= 0xCFF
                        and not (atom == 0x0C0012A1 and (self.isapnp(addr) or addr in (0x1F7, 0x177)))):
                    raise Stop("unmodeled-port", addr)
                ops.append("port-check")
            elif self.sony and op == 0x44 and d == 10 and atom & 3 == 1:
                addr, value = self.read_reg(y), self.read_reg(x) & 255
                if addr == 0xB1:
                    csr_writes[PCI, 0x80008843] = self.csrs[PCI, 0x80008843] | 0x40
                    csr_writes[SMI] = 1
                elif addr == 0x20 and value == 0x20 and self.csrs.get((KBD, 8)):
                    csr_writes[KBD, 8] = 0
                elif addr == 0x71:
                    index = self.csrs.get((IO, 0x70), 0) & 127
                    if ((CMOS, index) not in self.csrs or index < 10 and value != self.csrs[CMOS, index]
                            or index == 10 and value != 0x26):
                        raise Stop("cmos-write", index)
                    if index not in (12, 13):
                        csr_writes[CMOS, index] = value
                elif addr == 0x64:
                    if value not in (0x20, 0x60, 0xA7, 0xA8, 0xAA, 0xAD, 0xAE, 0xB1, 0xB2, 0xBE, 0xD1,
                                     0xD4, 0xFF):
                        raise Stop("kbd-command", value)
                    csr_writes[KBD, 0] = value
                    if value == 0xAA:
                        csr_writes[KBD, 2] = 4
                        csr_writes[KBD, 3] = 0x55
                    elif value == 0x20 and (KBD, 5) in self.csrs:
                        csr_writes[KBD, 3] = self.csrs[KBD, 5]
                    elif value in (0xA7, 0xA8, 0xAD, 0xAE) and (KBD, 5) in self.csrs:
                        mode = self.csrs[KBD, 5]
                        mask = 32 if value in (0xA7, 0xA8) else 16
                        csr_writes[KBD, 5] = mode | mask if value & 1 else mode & ~mask
                        if value == 0xAE and mode & 1 and self.csrs.get((KBD, 3)):
                            csr_writes[KBD, 7] = 2
                elif addr == 0x60:
                    command = self.csrs.get((KBD, 0))
                    if command == 0xBE and value in (0x88, 0x8C, 0x8E):
                        csr_writes[KBD, 1] = 8 if value == 0x88 else 0
                    elif command == 0x60:
                        csr_writes[KBD, 5] = value
                    elif command == 0xD1 and value == 0xDF:
                        csr_writes[KBD, 6] = value
                    elif command == 0xD4 and value == 0xFF:
                        # AUX BAT returns three bytes including a zero ID.
                        csr_writes[KBD, 3] = 0xAAFA
                        csr_writes[KBD, 9] = 3
                    elif value in (0xF2, 0xED) or (self.csrs.get((KBD, 10)) and value < 8):
                        if not self.csrs.get((KBD, 5), 0) & 1 or self.csrs.get((KBD, 3)):
                            raise Stop("kbd-context", value)
                        # Translated MF2 keyboard ID and LED acknowledgements.
                        csr_writes[KBD, 3] = 0x41ABFA if value == 0xF2 else 0xFA
                        csr_writes[KBD, 7] = 2
                        csr_writes[KBD, 10] = int(value == 0xED)
                    elif value in (0xEC, 0x96, 0x80) and self.csrs.get((KBD, 2)):
                        csr_writes[KBD, 3] = 0xFE
                    elif value == 0xFF and self.csrs.get((KBD, 2)):
                        csr_writes[KBD, 3] = 0xAAFA
                    else:
                        raise Stop("kbd-data", value)
                    # QEMU pckbd.c kbd_write_data clears DISABLE_KBD
                    # when it passes a byte through to the keyboard.
                    if command not in (0xBE, 0x60, 0xD1, 0xD4) and (KBD, 5) in self.csrs:
                        csr_writes[KBD, 5] = self.csrs[KBD, 5] & ~16
                    csr_writes[KBD, 0] = 0
                elif addr in VGA_INDEXED:
                    csr_writes[VGA, addr] = value
                elif addr - 1 in VGA_INDEXED:
                    index = self.csrs.get((VGA, addr - 1), 0)
                    csr_writes[VGA, (addr - 1) << 8 | index] = value
                elif addr == 0x3C0:
                    phase = self.csrs.get((VGA, 0x3C1), 0)
                    if phase:
                        index = self.csrs.get((VGA, 0x3C0), 0) & 31
                        csr_writes[VGA, 0x3C000 | index] = value
                    else:
                        csr_writes[VGA, 0x3C0] = value & 63
                    csr_writes[VGA, 0x3C1] = phase ^ 1
                elif addr == 0x43:
                    if value not in (0x34, 0x36, 0x54, 0xB6):
                        raise Stop("pit-control", value)
                    csr_writes[ISA, value >> 6] = value >> 4 & 3
                elif 0x40 <= addr <= 0x42:
                    channel = addr - 0x40
                    mode = self.csrs.get((ISA, channel), 0)
                    if not mode:
                        raise Stop("pit-mode", channel)
                    if mode == 2:
                        value16 = self.csrs[IO, addr] | value << 8
                    if mode != 3:
                        csr_writes[ISA, 4 + channel] = (value16 if mode == 2 else value) or 65536
                    csr_writes[ISA, channel] = 2 if mode == 3 else 0
                elif 0x8000 <= addr < 0x8008 or 0x8020 <= addr < 0x8028 or 0x8040 <= addr < 0x8048:
                    # Match vaio_pm_store in the common QEMU VAIO machine.
                    if addr == 0x8040:
                        csr_writes[PM, 0x40] = 4
                    elif addr == 0x8041 and value == 4:
                        csr_writes[PM, 0x40] = 0x80
                    elif addr == 0x8042:
                        wire = self.csrs.get((PM, 0x43), 0)
                        if wire & 0xFE == 0xAE and self.csrs.get((PM, 0x41)) == 0x20:
                            index = self.csrs.get((PM, 0x47), 0)
                            if wire & 1:
                                csr_writes[PM, 0x44] = self.csrs.get((EEPROM, index), 0xFF)
                            else:
                                csr_writes[EEPROM, index] = self.csrs.get((PM, 0x44), 0)
                            csr_writes[PM, 0x40] = 0x14
                        else:
                            csr_writes[PM, 0x40] = 0x10
                    else:
                        csr_writes[PM, addr & 255] = value
                elif addr not in OUT8 and not (self.pc in (0x1162D0, 0xB38C8, 0x03FF0670, 0x50150)
                                                and addr == 0x90):
                    raise Stop("unmodeled-port", addr)
                csr_writes[IO, addr] = value
                ops.append("out8")
            elif self.sony and atom == 0x040012A1:
                addr = self.read_reg(y)
                if addr == 0xB1:
                    value = self.csrs.get((IO, addr), 0)
                    reads.append(("port", addr, value))
                elif addr in (0x371, 0x73, 0x80) or addr in LEGACY_PROBES or self.isapnp(addr):
                    value = 0xFF  # Super I/O, extended CMOS, POST and an empty ISA PnP bus.
                    reads.append(("port", addr, value))
                elif addr in (0x21, 0xA1) and (IO, addr) in self.csrs:
                    value = self.csrs[IO, addr]
                    reads.append(("port", addr, value))
                elif addr in (0x20, 0xA0) and self.csrs.get((IO, addr)) == 0x0B:
                    value = self.csrs.get((KBD, 8), 0) if addr == 0x20 else 0
                    reads.append(("port", addr, value))
                elif addr in (0x1F7, 0x177):
                    value = 0x50 if addr == 0x1F7 else 0  # Test disk on primary master.
                    reads.append(("port", addr, value))
                elif addr - 1 in VGA_INDEXED:
                    color = self.csrs.get((IO, 0x3C2), 0) & 1
                    if addr == (0x3B5 if color else 0x3D5):
                        value = 0xFF
                    else:
                        index = self.csrs.get((VGA, addr - 1), 0)
                        value = self.csrs.get((VGA, (addr - 1) << 8 | index))
                        if value is None:
                            raise Stop("vga-index", addr, index)
                    reads.append(("port", addr, value))
                elif addr in (0x3C0, 0x3C1):
                    index = self.csrs.get((VGA, 0x3C0), 0)
                    if addr == 0x3C0:
                        value = 0 if self.csrs.get((VGA, 0x3C1)) else index
                    else:
                        value = self.csrs.get((VGA, 0x3C000 | (index & 31)), 0)
                    reads.append(("port", addr, value))
                elif addr == 0x3DA:
                    value = self.csrs.get((VGA, 0x3DA), 0) ^ 9
                    csr_writes[VGA, 0x3DA] = value
                    csr_writes[VGA, 0x3C1] = 0
                    reads.append(("port", addr, value))
                elif addr == 0x3CC and (IO, 0x3C2) in self.csrs:
                    value = self.csrs[IO, 0x3C2]
                    reads.append(("port", addr, value))
                elif addr == 0x61:
                    # Mode 3 drives OUT high while the gate is low.
                    if (ISA, 6) in self.csrs and self.csrs.get((IO, addr), 0) & 1:
                        raise Stop("pit-phase", addr)
                    refresh = self.csrs.get((ISA, 3), 0) ^ 16
                    csr_writes[ISA, 3] = refresh
                    value = self.csrs.get((IO, addr), 0) & 3 | refresh | 32
                    reads.append(("port", addr, value))
                elif 0x8000 <= addr < 0x8008 or 0x8020 <= addr < 0x8028 or 0x8040 <= addr < 0x8048:
                    value = self.csrs.get((PM, addr & 255), 0)
                    reads.append(("port", addr, value))
                elif addr in (0x60, 0x64):
                    left = self.csrs.get((KBD, 1), 0)
                    fifo = self.csrs.get((KBD, 3), 0)
                    aux = self.csrs.get((KBD, 9), 0)
                    if addr == 0x64:
                        ready = bool(left or fifo and not self.csrs.get((KBD, 5), 0) & 16)
                        value = 0x18 | self.csrs.get((KBD, 2), 0) | (0x21 if aux else int(ready))
                        if self.csrs.get((KBD, 0)) == 0x20 and fifo:
                            value |= 1
                    elif left:
                        # VAIO version field fixture. Keep reads side-effect free
                        # until the entire native bundle can retire.
                        value = 0x20 if left > 1 else 0
                        csr_writes[KBD, 1] = left - 1
                    elif aux:
                        value = fifo & 255
                        csr_writes[KBD, 3] = fifo >> 8
                        csr_writes[KBD, 9] = aux - 1
                    elif fifo:
                        value = fifo & 255
                        csr_writes[KBD, 3] = fifo >> 8
                        csr_writes[KBD, 4] = value
                        # The i8042 makes BAT available after the reset ACK.
                        if fifo == 0xAAFA and self.csrs.get((KBD, 5), 0) & 1:
                            csr_writes[KBD, 7] = 2
                    else:
                        value = self.csrs.get((KBD, 4), 0)
                    reads.append(("port", addr, value))
                elif addr == 0x71 and (IO, 0x70) in self.csrs:
                    index = self.csrs[IO, 0x70] & 127
                    if (CMOS, index) not in self.csrs:
                        raise Stop("cmos", index)
                    value = self.csrs[CMOS, index]
                    reads.append(("cmos", index, value))
                else:
                    raise Stop("unmodeled-port", addr)
                put(d, self.read_reg(d) & ~255 | value)
                ops.append("in8")
            elif (self.sony and self.csrs.get(RESET_MODE) and op == 0x44 and d == 14 and atom & 3 == 3
                  and self.pc in (0x51E78, 0x51F30, 0x520C0, 0x520C8, 0x52120, 0x52150, 0x521C8,
                                  0x55C58, 0x55C60)):
                addr, value = self.read_reg(y), self.read_reg(x)
                if self.pc in (0x520C0, 0x520C8, 0x55C58, 0x55C60):
                    start, end = (0xA43, 0xAE2) if self.pc < 0x55000 else (0x8C0, 0x9A7)
                    count = self.pcs[self.pc]
                    if self.pc >= 0x55000 and self.pcs[0x52550]:
                        start, end = 0x11C0, 0x3551
                        count -= 231
                    index = 0x02000000 + start + count
                    if (count < 0 or index >= 0x02000000 + end
                            or (self.pc in (0x520C0, 0x55C58) and (addr, value) != (0x834, index))
                            or (self.pc in (0x520C8, 0x55C60) and ((addr, value) != (0x894, 0x25)
                                or self.csrs.get((LOCAL + 6, 0x834)) != index))):
                        raise Stop("reset-code-entry", addr, value)
                elif self.pc in (0x52120, 0x52150):
                    index = self.pcs[self.pc]
                    if self.read_reg(43) not in (512, 1024, 2048) or index >= self.read_reg(43):
                        raise Stop("reset-entry-count")
                    if self.pc == 0x52120:
                        if addr != 0x834 or value != 0xF0000000 | index:
                            raise Stop("reset-entry-index")
                    elif (addr != 0x894 or value != 0x23
                          or self.csrs.get((LOCAL + 6, 0x834)) != 0xF0000000 | index):
                        raise Stop("reset-entry-data")
                elif (addr != 0x814 or (LOCAL + 6, addr) not in self.csrs
                      or self.csrs[LOCAL + 6, addr] ^ value > 1):
                    raise Stop("reset-config", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("reset-config")
            elif (self.sony and self.csrs.get(RESET_MODE) and self.pc == 0x116608
                  and atom == 0x0443BF67 and self.read_reg(y) == 0x4DC):
                csr_writes[RESET_TICKS] = self.steps + self.csrs.get(IDLE_TICKS, 0) + 1
                ops.append("reset-timestamp")
            elif (self.sony and op == 0x040 and x == 6 and atom & 3 == 3
                  and self.read_reg(y) in (0x4DC, 0x4FC)):
                addr = self.read_reg(y)
                value = self.steps + self.csrs.get(IDLE_TICKS, 0) - self.csrs.get(RESET_TICKS, 0)
                value = (value >> (32 if addr == 0x4FC else 0)) & MASK
                reads.append(("native-config", addr, value))
                put(d, value)
                ops.append("timestamp")
            elif (self.sony and op == 0x040 and x == 6 and atom & 3 == 3
                  and self.read_reg(y) in (0x41C, 0x43C, 0x45C, 0x47C, 0x49C, 0x4BC)):
                addr = self.read_reg(y)
                if (LOCAL + 6, addr) not in self.csrs:
                    raise Stop("config-read", addr)
                value = self.csrs[LOCAL + 6, addr]
                reads.append(("native-config", addr, value))
                put(d, value)
                ops.append("read-native-config")
            elif (self.sony and self.csrs.get(RESET_MODE) and self.pc == 0x51840
                  and atom == 0x04000607 and self.read_reg(y) != 0x814):
                addr = self.read_reg(y)
                index = self.pcs[self.pc]
                if (index >= len(RESET_SNAPSHOT) or addr != RESET_SNAPSHOT[index]
                        or self.read_reg(61) != 0x66270 + 4 * index or (RESET_CONFIG, addr) not in self.csrs):
                    raise Stop("reset-snapshot", index, addr)
                value = self.csrs[RESET_CONFIG, addr]
                reads.append(("native-config", addr, value))
                put(d, value)
                ops.append("read-reset-config")
            elif self.sony and (self.pc in (0x51840, 0x51E60, 0x51E90, 0x51F18, 0x52070, 0x521D8, 0x55C10)
                                and op == 0x40 and x == 6 and atom & 3 == 3 and self.csrs.get(RESET_MODE)
                                or (atom, self.pc) in ((0x04000607, 0x129B60), (0x040EC6EF, 0x128068),
                                                  (0x040A06A7, 0xA17A0),
                                                     (0x04088693, 0x8E038), (0x04094693, 0xA7E70))
                               or op == 0x040 and x == 6 and atom & 3 == 3
                               and self.csrs.get(IRAM_IMAGE) == 1):
                addr = self.read_reg(y)
                if addr != 0x814 or (LOCAL + 6, addr) not in self.csrs:
                    raise Stop("config-read", addr)
                put(d, self.csrs[LOCAL + 6, addr])
                ops.append("read-copy-policy")
            elif (self.sony and self.csrs.get(RESET_MODE) and op == 0x43 and x == 6
                  and (self.pc, atom & 255) in ((0x51AC0, 0xB2), (0x51B70, 0x9A),
                                                (0x51C50, 0x8A), (0x51C58, 0x82))):
                index = self.csrs.get((LOCAL + 6, 0x92), -1)
                expected = self.read_reg(41) | (0x4000 if self.pc == 0x51AC0 else 0)
                if (index != expected or index & ~0x5FFF or self.csrs.get((LOCAL + 6, 0x59)) != 0xCC
                        or self.csrs.get(RESET_MODE) != 1):
                    raise Stop("cache-query", index)
                put(d, 0)
                reads.append(("clean-tag", index, 0))
                ops.append("cache-query")
            elif self.sony and (atom & 0xFFF03FFF) == 0x043006B2:
                # Functional, write-through memory. There are no dirty lines.
                index = self.csrs.get((LOCAL + 6, 0x92), 0)
                if (index & ~0x1FFE != 0x4000 or self.csrs.get((LOCAL + 6, 0x59)) != 0xDC
                        or self.csrs.get((0x4E0, 49)) != 0):
                    raise Stop("cache-query", index)
                put(d, 0)
                reads.append(("clean-tag", index, 0))
                ops.append("cache-query")
            elif self.sony and self.pc == 0x03FF0550 and atom == 0x0443B3B7:
                addr, value = self.read_reg(y), self.read_reg(x)
                if (addr != 0x47C or (LOCAL + 6, addr) not in self.csrs
                        or (self.csrs[LOCAL + 6, addr] ^ value) & ~0x1F0000):
                    raise Stop("config-change", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("mode-program")
            elif (self.sony and op == 0x44 and d == 14 and atom & 3 == 3
                  and IRAM_BASE <= self.pc < IRAM_BASE + 0x810
                  and self.csrs.get(IRAM_IMAGE) == 4):
                addr, value = self.read_reg(y), self.read_reg(x)
                if addr not in (0x47C, 0x4BC) or (LOCAL + 6, addr) not in self.csrs:
                    raise Stop("config-change", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("mode-program")
            elif self.sony and (self.pc, atom) in ((0xB6018, 0x0443A067), (0xB6048, 0x04439D67)):
                addr, value = self.read_reg(y), self.read_reg(x)
                if addr != 0x47C or value ^ self.csrs.get((LOCAL + 6, addr), -1) != 0x100:
                    raise Stop("config-change", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("smi-mode")
            elif self.sony and (self.pc, atom) in ((0xB3838, 0x04439B67), (0xB45B8, 0x0443A28F)):
                addr, value = self.read_reg(y), self.read_reg(x)
                if (addr != 0x47C or (LOCAL + 6, addr) not in self.csrs or
                        value != (self.csrs[LOCAL + 6, addr] & ~0x4000 | 0x8000)):
                    raise Stop("config-change", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("mode-resume")
            elif self.sony and self.pc == 0x125FE0 and atom == 0x0443A393:
                addr, value = self.read_reg(y), self.read_reg(x)
                if addr != 0x47C or ((value ^ self.csrs[LOCAL + 6, addr]) & ~0x3E02000):
                    raise Stop("config-change", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("mode-init")
            elif self.sony and (self.pc, atom) in ((0x10B9E8, 0x0443A68F), (0x10F038, 0x0443A28F),
                                                    (0x9EA00, 0x0443A393)):
                addr, value = self.read_reg(y), self.read_reg(x)
                if (addr != 0x47C or (LOCAL + 6, addr) not in self.csrs
                        or value != (self.csrs[LOCAL + 6, addr] & ~1 | (self.pc == 0x10B9E8))):
                    raise Stop("config-change", addr)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("fp-config")
            elif self.sony and atom == 0x0443AAA7 and self.pc in (0x122DD0, 0x122E48):
                addr, value = self.read_reg(y), self.read_reg(x)
                if addr != 0x47C or value ^ self.csrs.get((LOCAL + 6, addr), 0) != 8:
                    raise Stop("config-change", addr, value)
                csr_writes[LOCAL + 6, addr] = value
                ops.append("mode-switch")
            elif self.sony and (self.pc, atom) == (0x10B798, 0x0B430092):
                addr = self.read_reg(y)
                if (FP, 2) not in self.csrs or addr != 0x1C950C:
                    raise Stop("fp-state")
                self.mem.locate(RAM, addr, 4)
                stores[addr] = self.csrs[FP, 2]
                ops.append("st.fp-state")
            elif self.sony and (self.pc, atom) in ((0x10B948, 0x0B63400E), (0x9E300, 0x0B53400E)):
                if (FP, 2) not in self.csrs:
                    raise Stop("fp-state")
                csr_writes[LOCAL + 5, 14] = self.csrs[FP, 2]
                ops.append("st.fp-local")
            elif self.sony and (self.pc, atom) in ((0x9EA40, 0x0B90050E), (0x10B990, 0x0B20050E)):
                if (LOCAL + 5, 14) not in self.csrs:
                    raise Stop("fp-state")
                csr_writes[FP, 1 if self.pc == 0x9EA40 else 2] = self.csrs[LOCAL + 5, 14]
                ops.append("ld.fp-local")
            elif self.sony and (self.pc, atom) == (0xA0998, 0x0B0014A2):
                offset = 20 if self.csrs.get(RESET_MODE) and self.csrs.get(LINK) == 0x9E838 else 0
                if self.read_reg(y) != self.read_reg(47) + offset or self.pending.get(self.read_reg(y)) != 0:
                    raise Stop("fp-state")
                csr_writes[FP, 2] = 0
                ops.append("ld.fp-state")
            elif self.sony and (self.pc, atom) in (
                    (0x122B58, 0x0BC300A9), (0x122BA0, 0x0B4700B2)):
                addr = self.read_reg(y)
                k = atom & 3
                if addr != (0x1CC5A0 if k == 1 else 0x1CC5A4) or (FP, k) not in self.csrs:
                    raise Stop("calibration-save")
                old = int.from_bytes(self.mem.read(RAM, addr, 4), "little")
                stores[addr] = ((old & ~65535) if k == 1 else 0) | self.csrs[FP, k]
                ops.append("st.fp-state")
            elif self.sony and (self.pc, atom) in (
                    (0x122B78, 0x0B8004B5), (0x122CC8, 0x0B0014AA), (0x122CD0, 0x0B8004A5)):
                addr = self.read_reg(y)
                k = atom & 3
                if addr != (0x1A0C9C if self.pc == 0x122B78 else 0x1CC5A0 if k == 1 else 0x1CC5A4):
                    raise Stop("calibration-restore")
                value = self.pending.get(addr, int.from_bytes(self.mem.read(RAM, addr, 4), "little"))
                csr_writes[FP, k] = value & (65535 if k == 1 else MASK)
                ops.append("ld.fp-state")
            elif (self.sony and 0x11BA10 <= self.pc <= 0x11BAA8 and atom & 3 in (1, 3)
                  and (op in (0x088, 0x090) and d <= 1 and x == 20
                       or op in (0x08C, 0x094) and d == 28 and x <= 1)):
                load, high = op in (0x088, 0x090), atom & 3 == 1
                addr = self.read_reg(y)
                if addr & 3 or not (0x20E4E4 <= addr <= 0x20E8E0 or load and 0x222260 <= addr <= 0x2228D8):
                    raise Stop("timestamp-range")
                key = WIDE, d if load else x
                if key not in self.csrs or not b.commit or self.pending:
                    raise Stop("timestamp-save")
                prev = self.csrs[key]
                if load:
                    val = int.from_bytes(self.mem.read(RAM, addr, 2 if high else 8), "little")
                    reads.append((RAM, addr, val))
                    if high:
                        val = (prev & ((1 << 64) - 1)) | (val << 64)
                    elif op == 0x090:
                        val |= (prev >> 64) << 64
                    csr_writes[key] = val
                    ops.append("ld.extended")
                else:
                    if high:
                        old = int.from_bytes(self.mem.read(RAM, addr, 4), "little")
                        stores[addr] = old & 0xFFFF0000 | prev >> 64
                    else:
                        self.mem.locate(RAM, addr, 8)
                        stores[addr], stores[addr + 4] = prev & MASK, prev >> 32 & MASK
                    ops.append("st.extended")
            elif (self.sony and op == 0x090 and x == 4 and d in (23, 31)
                  and 0x122BA8 <= self.pc <= 0x122BF0 and atom & 3 in (1, 3)):
                addr = self.read_reg(y)
                if ((addr & ~8) not in ((0x17FB10,) if d == 23 else (0x17FAF0, 0x17FB00))
                        or bool(addr & 8) != (atom & 3 == 1) or addr & 8 and (WIDE, d) not in self.csrs):
                    raise Stop("calibration-constant")
                value = int.from_bytes(self.mem.read(RAM, addr, 2 if addr & 8 else 8), "little")
                csr_writes[WIDE, d] = (self.csrs[WIDE, d] | value << 64) if addr & 8 else value
                reads.append((RAM, addr, value))
                ops.append("ld.extended")
            elif self.sony and self.pc == 0x122C40 and atom == 0x08B54510:
                if (LOCAL + 5, 16) not in self.csrs or (LOCAL + 5, 17) not in self.csrs:
                    raise Stop("wide-input")
                csr_writes[WIDE, d] = self.csrs[LOCAL + 5, 16] | self.csrs[LOCAL + 5, 17] << 32
                ops.append("ld64.local")
            elif (self.sony and op == 0x090 and x == 20 and d == 27 and
                  (self.pc, atom & 3) in ((0x125850, 3), (0x125860, 1))):
                addr = self.read_reg(y)
                low = atom & 3 == 3
                if addr != (0x17FC10 if low else 0x17FC18):
                    raise Stop("wide-table", addr)
                value = int.from_bytes(self.mem.read(RAM, addr, 8 if low else 2), "little")
                reads.append((RAM, addr, value))
                csr_writes[WIDE, d] = value if low else self.csrs[WIDE, d] | (value << 64)
                ops.append("ld.extended")
            elif self.sony and op == 0x094 and d == 28 and x == 8 and atom & 3 in (1, 3):
                addr = self.read_reg(y)
                if (WIDE, x) not in self.csrs or not 0x222260 <= addr < 0x2228E0 or addr & 3:
                    raise Stop("extended-output", addr)
                value = self.csrs[WIDE, x]
                if atom & 3 == 3:
                    self.mem.locate(RAM, addr, 8)
                    stores[addr], stores[addr + 4] = value & MASK, (value >> 32) & MASK
                else:
                    old = self.pending.get(addr, int.from_bytes(self.mem.read(RAM, addr, 4), "little"))
                    stores[addr] = old & 0xFFFF0000 | value >> 64
                ops.append("st.extended")
            elif (self.sony and self.csrs.get(IRAM_IMAGE) in (1, 2)
                  and atom & 3 == 3 and (op == 0x098 and x == 16 or op == 0x09C and d == 24)):
                addr = self.read_reg(y)
                if not b.commit or self.pending or addr & 7:
                    raise Stop("dram-access", addr)
                data, off = self.mem.locate(DRAM, addr, 8)
                if op == 0x098:
                    value = struct.unpack_from("<Q", data, off)[0]
                    reads.append((DRAM, addr, value))
                    csr_writes[WIDE, d] = value
                    ops.append("ld64.dram")
                else:
                    if (WIDE, x) not in self.csrs or self.csrs[WIDE, x] >> 64:
                        raise Stop("wide-input", x)
                    dram_store = (data, off, self.csrs[WIDE, x])
                    ops.append("st64.dram")
            elif self.sony and op == 0x098 and x in (4, 20) and atom & 3 == 3:
                addr = self.read_reg(y)
                if addr & 7:
                    raise Stop("alignment", addr)
                lo, hi = struct.unpack("<2I", self.mem.read(RAM, addr, 8))
                pair = self.pending.get(addr, lo) | self.pending.get(addr + 4, hi) << 32
                csr_writes[WIDE, d] = pair
                reads.append((RAM, addr, pair))
                ops.append("ld64")
            elif (self.sony and x == 20 and d < 8 and not atom & 255 and op in (0x091, 0x093)
                  and self.pc == 0x9E788 + d * 8 + 64 * (op == 0x091)):
                if (self.csrs.get((LOCAL + 4, 0)) != 0 or self.csrs.get((LOCAL + 4, 1)) != 0
                        or (WIDE, d) not in self.csrs):
                    raise Stop("x87-reset", d)
                mask = (1 << 64) - 1
                csr_writes[WIDE, d] = self.csrs[WIDE, d] & (mask if op == 0x091 else ~mask)
                ops.append("zero.extended")
            elif self.sony and atom == 0x09341508 and 0x1789B0 <= self.pc < 0x178AB0:
                if (LOCAL + 5, 8) not in self.csrs or (LOCAL + 5, 9) not in self.csrs:
                    raise Stop("wide-input", d)
                csr_writes[WIDE, d] = self.csrs[LOCAL + 5, 8] | self.csrs[LOCAL + 5, 9] << 32
                ops.append("ld64.local")
            elif (self.sony and op == 0x090 and x == 48 and atom & 3 == 3 and 16 <= d <= 19
                  and 0x1791D0 <= self.pc <= 0x179200):
                addr = self.read_reg(y)
                if addr & 7:
                    raise Stop("wide-guest-load", addr)
                lo, hi = self.guest_data(addr, 4), self.guest_data(addr + 4, 4)
                reads.extend(((GUEST, addr, lo), (GUEST, addr + 4, hi)))
                csr_writes[WIDE, d] = lo | hi << 32
                ops.append("ld64.guest")
            elif (self.sony and op == 0x094 and d == 56 and atom & 3 == 3
                  and (0x178B20 <= self.pc <= 0x178BE0 and x == 16 or
                       0x179220 <= self.pc <= 0x179240 and 16 <= x <= 19)):
                addr = self.read_reg(y)
                if addr & 7 or (WIDE, x) not in self.csrs:
                    raise Stop("wide-guest-store", addr)
                pair = self.csrs[WIDE, x]
                for p, v in ((addr, pair & MASK), (addr + 4, pair >> 32)):
                    if 0xA0000 <= p < 0xC0000 and not self.smram(p):
                        self.vga_write(p, 4, v, stores)
                    else:
                        stores[(1 << 32) | self.guest_word(p)] = v
                    reads.append(("guest-store", p, v))
                ops.append("st64.guest")
            elif self.sony and op == 0x09C and d == 28 and atom & 3 == 3:
                addr = self.read_reg(y)
                if addr & 7:
                    raise Stop("alignment", addr)
                self.mem.locate(RAM, addr, 8)
                if (WIDE, x) not in self.csrs:
                    raise Stop("wide-input", x)
                pair = self.csrs[WIDE, x]
                ops.append("clear64" if not pair else "st64")
                stores[addr], stores[addr + 4] = pair & MASK, pair >> 32
            elif (self.sony and op == 0x040 and x == 21 and atom & 3 == 3
                  and self.pc in (0x127E20, 0x127E30, 0x127E40, 0x127E50)):
                addr = self.read_reg(y)
                if (not 0xC00 <= addr < 0x1000 or addr & 3
                        or self.csrs.get((LOCAL + 5, addr & ~7)) != 0):
                    raise Stop("translation-invalidate", addr)
                put(d, 0)
                ops.append("read-empty-translation")
            elif (self.sony and self.csrs.get(RESET_MODE) and op == 0x09C and d == 29 and x == 8
                  and atom & 3 == 3 and self.pc in (0x116788, 0x116790, 0x1167A0, 0x1167B0)):
                addr = self.read_reg(y)
                if (addr >= 0x2000 or addr & 7 or self.csrs.get((WIDE, 8)) != 0
                        or addr != self.pcs[self.pc] * 32 + (0x116788, 0x116790, 0x1167A0, 0x1167B0).index(self.pc) * 8):
                    raise Stop("local-clear", addr)
                csr_writes[LOCAL + 5, addr >> 2] = 0
                csr_writes[LOCAL + 5, (addr >> 2) + 1] = 0
                ops.append("clear64.local")
            elif self.sony and op == 0x09C and d == 13 and x == 16 and atom & 3 == 3:
                addr = self.read_reg(y)
                if not 0xC00 <= addr < 0x1000 or addr & 7:
                    raise Stop("translation-invalidate", addr)
                csr_writes[LOCAL + 5, addr] = 0
                ops.append("translation-invalidate")
            elif (self.sony and self.csrs.get(IRAM_IMAGE) == 6 and y == 55 and atom & 3 == 3
                  and self.pc - IRAM_BASE in (0x98, 0xC0, 0xD8, 0x100, 0x180, 0x1A8, 0x1C0, 0x1E8)):
                addr = self.read_reg(y)
                if (addr or self.pending or not b.commit or (WIDE, 0) not in self.csrs
                        or (WIDE, 1) not in self.csrs or (LOCAL + 5, 0) not in self.csrs
                        or (LOCAL + 5, 1) not in self.csrs):
                    raise Stop("reset-pattern", addr)
                self.mem.locate(RAM, addr, 8)
                if op == 0x088 and d == 1 and x == 5:
                    csr_writes[WIDE, 1] = self.csrs[LOCAL + 5, 0] | self.csrs[LOCAL + 5, 1] << 32
                elif op == 0x08C and d == 12 and x == 1:
                    value = self.csrs[WIDE, 1]
                    stores[0], stores[4] = value & MASK, value >> 32 & MASK
                elif op == 0x088 and d == 0 and x == 4:
                    value = int.from_bytes(self.mem.read(RAM, addr, 8), "little")
                    reads.append((RAM, addr, value))
                    csr_writes[WIDE, 0] = value
                elif op == 0x08C and d == 13 and x == 0:
                    value = self.csrs[WIDE, 0]
                    csr_writes[LOCAL + 5, 0], csr_writes[LOCAL + 5, 1] = value & MASK, value >> 32 & MASK
                else:
                    raise Stop("reset-pattern", atom)
                ops.append("reset-pattern")
            elif self.sony and op == 0x45 and (d in (13, 29) or d == 28 and self.csrs.get(IRAM_IMAGE) == 6):
                key = (LOCAL + (d & 7), atom & 255)
                if key not in self.csrs and key[1] not in (0xE3, 0x68, 0x69):
                    raise Stop("local-read", *key)
                # Byte scratch for MUL at 68/69, plus the progress byte at e3.
                csr_writes[key] = (self.csrs.get(key, 0) & ~255) | (self.read_reg(x) & 255)
                ops.append("st.local8")
            elif self.sony and op == 0x46 and d in (13, 28, 29):
                key = (LOCAL + (d & 7), atom & 255)
                if key not in self.csrs:
                    raise Stop("local-read", *key)
                csr_writes[key] = (self.csrs[key] & ~65535) | (self.read_reg(x) & 65535)
                ops.append("st.local16")
            elif self.sony and atom & 3 and ((op == 0x44 and d in (13, 29))
                                             or (op == 0x50 and (x == 21 or
                                                 x == 5 and (0x51010 <= self.pc < 0x519C0
                                                             or self.csrs.get(IRAM_IMAGE) == 6)))):
                addr, width = self.read_reg(y), 1 << ((atom & 3) - 1)
                spill = (width == 4 and 0x400 <= addr <= 0x444 and
                         (0x03FF0018 <= self.pc <= 0x03FF00B8 and d == 13
                          or 0x51010 <= self.pc < 0x519C0 and op == 0x50 and x == 5))
                if (addr >= 1024 and not spill) or addr & (width - 1):
                    raise Stop("local-address", addr)
                key, shift = (LOCAL + 5, addr >> 2), (addr & 3) * 8
                mask = (1 << (width * 8)) - 1
                if key not in self.csrs and (width != 4 or op == 0x50):
                    raise Stop("local-read", *key)
                if op == 0x50:
                    put(d, self.csrs[key] >> shift & mask)
                    ops.append("ld.local-indirect")
                else:
                    csr_writes[key] = ((self.csrs.get(key, 0) & ~(mask << shift))
                                       | (self.read_reg(x) & mask) << shift)
                    ops.append("st.local-indirect")
            elif self.sony and op == 0x47 and (d in (12, 13, 14, 28, 29)
                                               or d == 21 and atom & 255 in (8, 9)):
                csr_writes[LOCAL + (d & 7), atom & 255] = self.read_reg(x)
                if d == 14 and atom & 255 == 27 and self.pc == 0xA4AD0:
                    cfg = self.pci_transaction(True)
                    value = self.read_reg(x)
                    for i in range(4):
                        if cfg[1] & 1 << i:
                            address = cfg[0] + i
                            byte = value >> (8 * i) & 255
                            if address in (0x80006004, 0x80008004):
                                byte &= 7
                            elif 0x80008020 <= address <= 0x80008023:
                                bar = (value & ~15 | 1) if value & ~15 else 0x1401
                                byte = bar >> (8 * i) & 255
                            elif 0x80006030 <= address <= 0x80006033:
                                byte &= (1, 0, 255, 255)[i]
                            elif self.csrs.get((PCI, address & ~255)) == 255:
                                byte = 255  # Unpopulated external function reads back all ones.
                            elif ((address & 255) < 16 and (address & 255) not in (4, 12)
                                  or 0x80008010 <= address < 0x80008028 or 0x80008030 <= address < 0x80008034):
                                byte = self.csrs[PCI, address]
                            elif 0x80006010 <= address < 0x80006028:
                                # QEMU VGA has a 16 MiB framebuffer, a 4 KiB register
                                # aperture and no BARs at 14 or 1c..27.
                                writable = {0x13: 255, 0x19: 0xF0, 0x1A: 255, 0x1B: 255}
                                mask = writable.get(address & 255, 0)
                                byte = self.csrs[PCI, address] & ~mask | byte & mask
                            elif address & ~255 == 0x80008800 and address & 255 in (
                                    0x42, 0x43, 0x48, 0x49, 0x4A, 0x4B, 0x4D, 0x51, 0x52, 0x53):
                                byte = self.csrs[PCI, address] & ~byte
                            csr_writes[PCI, address] = byte
                ops.append("st.local")
            elif self.sony and (self.pc, atom) == (0xB6370, 0x0436861B):
                if (self.csrs.get((LOCAL + 6, 19)) != 1 or self.csrs.get((LOCAL + 6, 11)) != 0
                        or self.csrs.get((KBD, 7)) != 2 or self.csrs.get((IO, 0x21), 255) & 2):
                    raise Stop("inta-context")
                csr_writes[KBD, 7] = 0
                csr_writes[KBD, 8] = 2
                reads.append(("inta", 1, 9))
                put(d, 9)
                ops.append("inta")
            elif self.sony and op == 0x43 and x == 6 and atom & 255 == 27 and self.pc == 0xA48E8:
                address, enable = self.pci_transaction(False)
                value = sum(self.csrs.get((PCI, address + i), 255) << (8 * i)
                            for i in range(4) if enable & 1 << i)
                reads.append(("pci", address, value))
                put(d, value)
                ops.append("pci-data")
            elif self.sony and self.pc == 0x127EC0 and atom == 0x0439C660:
                # Miss in the fixture's empty translation structure.
                if self.csrs.get((LOCAL + 6, 0x40)) != 2 or self.csrs.get((LOCAL + 6, 0x50)) != 0:
                    raise Stop("translation-invalidate")
                put(d, 0)
                ops.append("read-empty-tag")
            elif self.sony and self.pc == 0xA2920 and atom == 0x043F8601:
                # Local read with discarded result before host bridge dispatch.
                ops.append("host-sync")
            elif self.sony and op in (0x43, 0x53, 0x51, 0x52) and x in (4, 5, 6, 20, 21):
                key = LOCAL + (x & 7), atom & 255
                if key not in self.csrs:
                    raise Stop("local-read", *key)
                value = self.csrs[key]
                # Quiescent channels report completion only on request.
                # Keep the visible bit out of the stored control word.
                if key in ((LOCAL + 6, 0x15), (LOCAL + 6, 0x67)):
                    if self.csrs.get((LOCAL + 6, 0x35 if key[1] == 0x15 else 0x77)) == 1:
                        value |= 0x400
                mask = 255 if op == 0x51 else 65535 if op == 0x52 else MASK
                put(d, value & mask | (self.read_reg(d) & ~mask if d < 8 and x in (5, 21) else 0))
                ops.append("ld.local")
            elif self.sony and atom == 0x0780309B:
                addr = self.read_reg(y)
                if (0x4E0, 30) not in self.csrs or addr - self.csrs[0x4E0, 30] not in (8, 16):
                    raise Stop("descriptor-load", addr)
                value = int.from_bytes(self.mem.read(GUEST, addr, 8), "little")
                csr_writes[DESCRIPTOR, 0] = value
                csr_writes[DESCRIPTOR, 1] = addr
                reads.append((GUEST, addr, value & MASK))
                reads.append((GUEST, addr + 4, value >> 32))
                ops.append("read-descriptor")
            elif generated and op == 0x018 and x in (32, 48) and d == 32 and atom & 3 == 3:
                addr = self.read_reg(y)
                self.guest_data(addr, 4)
                put(d, self.page_address(addr))
                ops.append("guest-code-page")
            elif (generated and (op in (0x100, 0x108, 0x140)
                                 or op == 0x110 and atom & 3 in (1, 2)
                                 or op == 0x118 and atom & 3 == 1
                                 or op == 0x120 and atom & 3 == 2) and atom & 3
                  and (not x or op == 0x140 and x == 1 or atom == 0x14008355
                       or op == 0x140 and atom & 3 == 3 and x in (4, 12))):
                addr, width = self.read_reg(y), 1 << ((atom & 3) - 1)
                value = self.guest_data(addr, width)
                reads.append((GUEST, addr, value))
                put(d, value if width == 4 or d == 62 else
                    self.read_reg(d) & ~((1 << (8 * width)) - 1) | value)
                ops.append("translated-read")
            elif self.sony and op == 0x0C0 and d == 0 and x == 48 and atom & 3:
                self.guest_data(self.read_reg(y), 1 << ((atom & 3) - 1))
                ops.append("check-guest-load")
            elif self.sony and self.pc == 0x1797D0 and atom == 0x05CE2593:
                if self.read_reg(y) != self.read_reg(42) or self.read_reg(22) != 1 or not self.read_reg(y) & 3:
                    raise Stop("guest-split", self.read_reg(y))
                ops.append("guest-split-tail")
            elif self.sony and self.pc == 0x179870 and atom == 0x05CE2592:
                if self.read_reg(y) != self.read_reg(42) + 2 or self.read_reg(22) != 1 or not self.read_reg(y) & 1:
                    raise Stop("guest-split", self.read_reg(y))
                ops.append("guest-split-tail")
            elif self.sony and self.pc == 0x178CA0 and atom == 0x05CE0097:
                if self.read_reg(y) != self.read_reg(41) + 4 or not self.read_reg(y) & 3:
                    raise Stop("guest-split", self.read_reg(y))
                ops.append("guest-split-tail")
            elif self.sony and self.pc == 0x178D20 and op == 0x05C and d == 56:
                if self.read_reg(y) & 1:
                    raise Stop("guest-split", self.read_reg(y))
                ops.append("guest-aligned-tail")
            elif self.sony and op == 0x0C4 and d == 56 and x in (0, 62) and atom & 3:
                addr = self.read_reg(y)
                width = 1 << ((atom & 3) - 1)
                if 0xA0000 <= addr < 0xC0000 and not self.smram(addr):
                    self.vga_write(addr, width, 0, {})
                elif not self.readonly_shadow(addr, width):
                    self.guest_word(addr & ~3)
                    self.guest_word((addr + width - 1) & ~3)
                ops.append("check-guest-store")
            elif (self.sony and atom & 3 and
                  (op == 0x044 and d in (40, 56) or generated and op in (0x104, 0x144) and d < 4
                   or self.pc == 0x10F0B0 and atom == 0x0BCE0089
                   or generated and op == 0x144 and d in (7, 11, 13, 15) and atom & 3 == 3
                   or generated and op == 0x144 and d in (5, 12) and atom & 3 == 2
                   or generated and op == 0x144 and d in (20, 31) and atom & 3 == 1
                   or generated and op == 0x10C and not d and atom & 3 == 2
                   or generated and op in (0x114, 0x11C) and d <= 3 and atom & 3 == 2
                   or self.pc == 0x178C90 and atom == 0x054E00A7 and self.read_reg(y) & 3
                   or self.pc == 0x1797C8 and atom == 0x054E25AB and self.read_reg(y) & 3 and self.read_reg(22) == 1
                   or self.pc == 0x179868 and atom == 0x054E25AA and self.read_reg(y) & 1 and self.read_reg(22) == 1
                   or self.pc == 0x178D10 and op == 0x054 and d == 56 and not self.read_reg(y) & 1)):
                addr = self.read_reg(y)
                if atom == 0x0BCE0089:
                    if (FP, 1) not in self.csrs:
                        raise Stop("fp-state")
                    width, value = 2, self.csrs[FP, 1] & 65535
                else:
                    width = 1 << ((atom & 3) - 1)
                    value = self.read_reg(x) & ((1 << (width * 8)) - 1)
                if 0xA0000 <= addr < 0xC0000 and not self.smram(addr):
                    self.vga_write(addr, width, value, stores)
                elif self.readonly_shadow(addr, width):
                    ops.append("ignore-readonly-shadow-store")
                elif width == 4 and addr % 4 == 0:
                    stores[(1 << 32) | self.guest_word(addr)] = value
                else:
                    for i in range(width):
                        a = addr + i
                        base, lane = self.guest_word(a & ~3), a & 3
                        tag = (1 << 32) | base
                        old = stores.get(tag, self.guest_lanes(base))
                        mask = (255 << (lane * 8)) | (1 << (32 + lane))
                        stores[tag] = old & ~mask | ((value >> (i * 8)) & 255) << (lane * 8)
                reads.append(("guest-store", addr, value))
                ops.append("guest-store")
            elif self.sony and op in (0x40, 0x50, 0x58) and atom & 3 and (
                    x in (32, 48, 49) or x == 56 and op == 0x40 and (
                        self.pc == 0x104EC0 and atom == 0x040BB887
                        or atom & 3 == 2 and self.pc in (0x103B70, 0x103C90)
                        or atom & 3 == 1 and self.pc in (0xFE888, 0xFEA08, 0x102770, 0x102890)
                        or self.pc == 0x102220 and atom == 0x0409F885)):
                addr, width = self.read_reg(y), 1 << ((atom & 3) - 1)
                if op == 0x58:
                    taken = min(width, 4 - (addr & 3))
                    length = width - taken
                    value = self.read_reg(d) & ((1 << (8 * taken)) - 1)
                    if length:
                        p = addr & ~3
                        tail = self.guest_data(p, length)
                        tail_width = length
                        reads.append((GUEST, p, tail))
                        value |= tail << (8 * taken)
                else:
                    length = min(width, 4 - (addr & 3)) if op == 0x50 else width
                    value = self.guest_data(addr, length)
                    reads.append((GUEST, addr, value))
                    # REP MOVS loads the high fragment first in this path.
                    if length < width and (0x179360 <= self.pc <= 0x179408 or self.pc == 0x1795D0):
                        value |= self.read_reg(d) & ((1 << (8 * width)) - (1 << (8 * length)))
                if d < 8 and width < 4:
                    value |= self.read_reg(d) & ~((1 << (8 * width)) - 1)
                put(d, value)
                ops.append("guest-tail" if op == 0x58 else "guest-read")
            elif self.sony and (atom in (0x018A30A1, 0x018FB099, 0x018670A5)
                                or op == 0x010 and x == 48 and atom & 3 == 3):
                addr = self.read_reg(y)
                self.guest_data(addr, 1)
                put(d, self.page_address(addr))
                ops.append("guest-linear")
            elif self.sony and op == 0x58 and x in (4, 20) and atom & 3 == 3:
                addr = self.read_reg(y)
                base, length = addr & ~3, addr & 3
                value = self.read_reg(d)
                if length:
                    tail = self.pending.get(base, int.from_bytes(self.mem.read(RAM, base, 4), "little"))
                    tail &= (1 << (length * 8)) - 1
                    reads.append((RAM, base, tail))
                    value = (value & (MASK >> (length * 8))) | (tail << (32 - length * 8))
                put(d, value)
                ops.append("ld.tail")
            elif self.sony and op in (0x40, 0x50) and x in (4, 20) and atom & 3:
                addr, width = self.read_reg(y), 1 << ((atom & 3) - 1)
                if op == 0x40 and addr & (width - 1):
                    raise Stop("alignment", addr)
                width = min(width, 4 - (addr & 3))
                if addr & ~3 in self.pending:
                    value = self.pending[addr & ~3] >> ((addr & 3) * 8) & ((1 << (width * 8)) - 1)
                else:
                    value = int.from_bytes(self.mem.read(RAM, addr, width), "little")
                reads.append((RAM, addr, value))
                if self.pc == 0xA4730 and addr in (0x221DEA, 0x221DEB):
                    expected = self.pending.get(0x221DE8, int.from_bytes(self.mem.read(RAM, 0x221DE8, 4), "little"))
                    if self.csrs.get((LOCAL + 6, 0x29)) != 0x08000000 or expected != 0x08F008F0:
                        raise Stop("tom-profile")
                    value = (VAIO_TOM >> ((addr - 0x221DEA) * 8)) & ((1 << (width * 8)) - 1)
                    reads.append(("tom", addr, VAIO_TOM))
                if (d < 8 or self.csrs.get(RESET_MODE)) and op == 0x50 and width < 4:
                    value |= self.read_reg(d) & ~((1 << (width * 8)) - 1)
                put(d, value)
                ops.append("ld.ram")
            elif self.sony and op == 0x088 and atom & 3 == 2 and (
                    x == 20 or x == 4 and self.pc in (0x122BC0, 0x122BC8, 0x4C0C0, 0x1632D0)):
                addr = self.read_reg(y)
                if addr & 3 or not (0x183AB0 <= addr < 0x183AC0 or addr in (0x183BEC, 0x222308, 0x2563D0)
                                    or self.pc == 0x122BC0 and addr == 0x210110
                                    or self.pc == 0x4C0C0 and 0x4C6F4 <= addr < 0x4C704
                                    or self.pc == 0x1632D0 and 0x1A68E4 <= addr < 0x1A68F4):
                    raise Stop("wide-table", addr)
                value = int.from_bytes(self.mem.read(RAM, addr, 4), "little")
                reads.append((RAM, addr, value))
                csr_writes[WIDE, d] = value
                ops.append("ld.wide-table")
            elif self.sony and (op in (0x089, 0x08A) and (x, atom & 255) in (
                    (21, 8), (21, 9), (21, 0x68), (21, 0x69), (5, 16))
                    or op == 0x08A and x == 5 and atom & 255 in (8, 9)):
                index = atom & 255
                if (LOCAL + 5, index) not in self.csrs:
                    raise Stop("wide-input")
                csr_writes[WIDE, d] = self.csrs[LOCAL + 5, index] & (65535 if op == 0x089 else MASK)
                ops.append("ld.wide")
            elif self.sony and (op in (0x08E, 0x08F) and (d, atom & 255) in ((29, 8), (29, 0x68), (13, 16))
                                or op == 0x08F and (d, atom & 255) == (21, 10)
                                or (self.pc, atom) == (0x96E20, 0x09F75068)):
                index = atom & 255
                if (WIDE, x) not in self.csrs:
                    raise Stop("wide-input")
                csr_writes[LOCAL + 5, index] = self.csrs[WIDE, x] & MASK
                if op != 0x08E:
                    csr_writes[LOCAL + 5, index + 1] = (self.csrs[WIDE, x] >> 32) & MASK
                ops.append("st.wide")
            elif self.sony and op == 0x5C and d in (12, 28) and atom & 3 == 3:
                # Partner to 054. The last byte of the unaligned 32-bit
                # field selects the low lanes of the containing word.
                addr = self.read_reg(y)
                base, shift = addr & ~3, (addr & 3) * 8
                old = self.pending.get(base, int.from_bytes(self.mem.read(RAM, base, 4), "little"))
                stores[base] = old & (MASK << shift) | self.read_reg(x) >> (32 - shift)
                ops.append("st.tail")
            elif self.sony and op == 0x54 and d in (12, 28) and atom & 3 == 3:
                # E8100 and E8120 store a 24-bit link in the high three bytes.
                addr = self.read_reg(y)
                base, shift = addr & ~3, (addr & 3) * 8
                old = self.pending.get(base, int.from_bytes(self.mem.read(RAM, base, 4), "little"))
                stores[base] = (old & ((1 << shift) - 1)) | (self.read_reg(x) << shift & MASK)
                ops.append("st.partial")
            elif self.sony and op == 0x44 and d in (12, 28) and atom & 3 in (1, 2):
                addr = self.read_reg(y)
                base, shift = addr & ~3, (addr & 3) * 8
                mask = 255 if atom & 3 == 1 else 65535
                if mask == 65535 and addr & 1:
                    raise Stop("alignment", addr)
                old = self.pending.get(base, int.from_bytes(self.mem.read(RAM, base, 4), "little"))
                stores[base] = (old & ~(mask << shift)) | (self.read_reg(x) & mask) << shift
                ops.append("st.byte" if mask == 255 else "st.half")
            elif (self.sony and (0x03FF0000 <= self.pc < 0x03FF1B2C
                                 or 0x50000 <= self.pc < 0x57400 and self.csrs.get(RESET_MODE))
                  and op == 0x40 and x == 1 and atom & 3 in (1, 2)):
                addr, width = self.read_reg(y), atom & 3
                if addr & (width - 1):
                    raise Stop("alignment", addr)
                value = int.from_bytes(self.mem.read(ROM, addr, width), "little")
                reads.append((ROM, addr, value))
                put(d, value)
                ops.append("ld.rom8" if width == 1 else "ld.rom16")
            elif op in (0x40, 0x50, 0x44) and atom & 3 == 3:
                addr = self.read_reg(y)
                if addr & 3:
                    raise Stop("alignment", addr)
                if op == 0x44 and d in (12, 28):
                    self.mem.locate(RAM, addr, 4)
                    stores[addr] = self.read_reg(x)
                    ops.append("st.ram")
                elif (op == 0x40 and x in (1, 17)) or (op == 0x50 and x in (4, 20)):
                    space = ROM if op == 0x40 else RAM
                    if (space == ROM and self.csrs.get(RESET_MODE) and self.mem.flash is not None
                            and self.pcs[0x52550]):
                        selector = self.csrs.get((0x560, 54), -1)
                        bank = selector >> 1 & 3
                        pos = addr - 0xFFF80000 + (bank << 19)
                        if bank == 3 or addr < 0xFFF80000 or pos + 4 > len(self.mem.flash):
                            raise Stop("flash-window", selector, addr)
                        value = struct.unpack_from("<I", self.mem.flash, pos)[0]
                        reads.append(("flash", pos, value))
                    else:
                        value = (self.pending[addr] if space == RAM and addr in self.pending
                                 else int.from_bytes(self.mem.read(space, addr, 4), "little"))
                    reads.append((space, addr, value))
                    put(d, value)
                    ops.append("ld." + space)
                else:
                    raise Stop("memory-space", op, d, x)
            elif self.sony and op in (0x080, 0x088) and x in (4, 20) and d < 32 and atom & 3 in (2, 3):
                # General TM5800 #p95 CMS RAM FLD.32/64 (0x080) and FILD.32/64 (0x088)
                addr = self.read_reg(y)
                is64 = (atom & 3) == 3
                if addr & (7 if is64 else 3):
                    raise Stop("alignment", addr)
                lo = self.pending.get(addr, int.from_bytes(self.mem.read(RAM, addr, 4), "little"))
                if is64:
                    hi = self.pending.get(addr + 4, int.from_bytes(self.mem.read(RAM, addr + 4, 4), "little"))
                    raw_val = lo | (hi << 32)
                    csr_writes[WIDE, d] = tm5_fpu.f64_to_ext80(raw_val) if op == 0x080 else raw_val
                    reads.append((RAM, addr, raw_val))
                    ops.append("fld.64" if op == 0x080 else "fild.64")
                else:
                    csr_writes[WIDE, d] = tm5_fpu.f32_to_ext80(lo) if op == 0x080 else lo
                    reads.append((RAM, addr, lo))
                    ops.append("fld.32" if op == 0x080 else "fild.32")
            elif self.sony and op in (0x084, 0x08C) and d in (12, 28) and x < 32 and atom & 3 in (2, 3):
                # General TM5800 #p95 CMS RAM FST.32/64 (0x084) and FIST.32/64 (0x08C)
                addr = self.read_reg(y)
                is64 = (atom & 3) == 3
                if addr & (7 if is64 else 3):
                    raise Stop("alignment", addr)
                if (WIDE, x) not in self.csrs:
                    raise Stop("wide-input", x)
                val = self.csrs[WIDE, x]
                if op == 0x084:
                    # FST packs the extended value (rounded by FE2S/FE2D); FIST stores the raw mantissa
                    pack = tm5_fpu.ext80_to_f64_ex if is64 else tm5_fpu.ext80_to_f32_ex
                    val = pack(val, tm5_fpu.RC_RTZ << 10)[0]
                if is64:
                    self.mem.locate(RAM, addr, 8)
                    stores[addr] = val & MASK
                    stores[addr + 4] = (val >> 32) & MASK
                    ops.append("fst.64" if op == 0x084 else "fist.64")
                else:
                    self.mem.locate(RAM, addr, 4)
                    stores[addr] = val & MASK
                    ops.append("fst.32" if op == 0x084 else "fist.32")
            elif self.sony and op == 0x090 and x in (4, 20) and d < 32 and atom & 3 in (1, 3):
                # General TM5800 #p95 CMS RAM FLD80 raw 80-bit (k=3: u64 sig, k=1: u16 sign|exp)
                addr = self.read_reg(y)
                is64 = (atom & 3) == 3
                if addr & (7 if is64 else 1):
                    raise Stop("alignment", addr)
                old = self.csrs.get((WIDE, d), 0)
                if is64:
                    lo = self.pending.get(addr, int.from_bytes(self.mem.read(RAM, addr, 4), "little"))
                    hi = self.pending.get(addr + 4, int.from_bytes(self.mem.read(RAM, addr + 4, 4), "little"))
                    raw = lo | (hi << 32)
                    csr_writes[WIDE, d] = (old & (0xFFFF << 64)) | raw
                    reads.append((RAM, addr, raw))
                    ops.append("fld80.lo")
                else:
                    base_w, shift = addr & ~3, (addr & 3) * 8
                    word = self.pending.get(base_w, int.from_bytes(self.mem.read(RAM, base_w, 4), "little"))
                    se = (word >> shift) & 0xFFFF
                    csr_writes[WIDE, d] = (se << 64) | (old & 0xFFFFFFFFFFFFFFFF)
                    reads.append((RAM, addr, se))
                    ops.append("fld80.hi")
            elif self.sony and op == 0x094 and d in (12, 28) and x < 32 and atom & 3 in (1, 3):
                # General TM5800 #p95 CMS RAM FST80 raw 80-bit (k=3: u64 sig, k=1: u16 sign|exp)
                addr = self.read_reg(y)
                is64 = (atom & 3) == 3
                if addr & (7 if is64 else 1):
                    raise Stop("alignment", addr)
                if (WIDE, x) not in self.csrs:
                    raise Stop("wide-input", x)
                val = self.csrs[WIDE, x]
                if is64:
                    self.mem.locate(RAM, addr, 8)
                    stores[addr] = val & MASK
                    stores[addr + 4] = (val >> 32) & MASK
                    ops.append("fst80.lo")
                else:
                    base_w, shift = addr & ~3, (addr & 3) * 8
                    self.mem.locate(RAM, base_w, 4)
                    old = self.pending.get(base_w, int.from_bytes(self.mem.read(RAM, base_w, 4), "little"))
                    se = (val >> 64) & 0xFFFF
                    stores[base_w] = (old & ~(0xFFFF << shift)) | (se << shift)
                    ops.append("fst80.hi")
            elif self.sony and op in (0x0B8, 0x0B0) and x in (4, 20) and atom & 3 in (1, 2):
                # General TM5800 #p95 CMS RAM FLDCR (0x0B8, k=1) / FLDSR (0x0B0, k=1,2)
                addr = self.read_reg(y)
                if addr & (3 if (atom & 3) == 2 else 1):
                    raise Stop("alignment", addr)
                base_w, shift = addr & ~3, (addr & 3) * 8
                word = self.pending.get(base_w, int.from_bytes(self.mem.read(RAM, base_w, 4), "little"))
                val = (word >> shift) & (MASK if (atom & 3) == 2 else 0xFFFF)
                csr_writes[FP, 1 if op == 0x0B8 else 2] = val
                reads.append((RAM, addr, val))
                ops.append("fldcr" if op == 0x0B8 else "fldsr")
            elif self.sony and op in (0x0BC, 0x0B4) and d in (12, 28) and atom & 3 in (1, 2):
                # General TM5800 #p95 CMS RAM FSTCR (0x0BC, k=1) / FSTSR (0x0B4, k=1,2)
                addr = self.read_reg(y)
                if addr & (3 if (atom & 3) == 2 else 1):
                    raise Stop("alignment", addr)
                k_fp = 1 if op == 0x0BC else 2
                val = self.csrs.get((FP, k_fp), tm5_fpu.DEFAULT_FPCR if k_fp == 1 else 0)
                base_w, shift = addr & ~3, (addr & 3) * 8
                self.mem.locate(RAM, base_w, 4)
                if (atom & 3) == 2:
                    stores[base_w] = val & MASK
                else:
                    old = self.pending.get(base_w, int.from_bytes(self.mem.read(RAM, base_w, 4), "little"))
                    stores[base_w] = (old & ~(0xFFFF << shift)) | ((val & 0xFFFF) << shift)
                ops.append("fstcr" if op == 0x0BC else "fstsr")
            else:
                raise Stop("unknown-lsu", hex(op), hex(atom))

        if b.branch is not None:
            w = b.branch
            target = (w & 0x7FFFFF) << 3
            if self.sony and (w >> 23 in (0x102, 0x106) or w in (0x01000000, 0x81800104)):
                # The generated exit uses %from to look up the owning block.
                if (0x460, 59) in csr_writes:
                    raise Stop("from-collision")
                csr_writes[0x460, 59] = self.pc
            if self.sony and self.csrs.get(IRAM_IMAGE) == 5 and w in (0x80FFFC00, 0x8080A002):
                # In this overlay the branch tag supplies high PC bits.
                # Its final bundle updates local 6[59] alongside the jump.
                if self.pc == 0x03FF1850 and target == 0x3FFE000:
                    next_pc = target
                elif self.pc == 0x03FFE000 and target == 0x03FFE000 and (
                        csr_writes.get((LOCAL + 6, 0x59)) == csr_writes.get((0x74B, 16)) == 0xCC):
                    next_pc = IRAM_BASE
                elif self.pc == IRAM_BASE and target == 0x50010:
                    next_pc = IRAM_BASE + 16
                elif self.pc == IRAM_BASE + 16 and target == 0x50010 and (
                        csr_writes.get((LOCAL + 6, 0x59)) == csr_writes.get((0x74B, 16)) == 0x8C):
                    image = self.mem.read(ROM, 0xFFFF1B64, 0xA0)
                    if any(self.pending.get(0x50000 + 4*i) != value
                           for i, (value,) in enumerate(struct.iter_unpack("<I", image))):
                        raise Stop("reset-copy")
                    next_pc = target
                else:
                    raise Stop("reset-overlay", self.pc, target)
                ops.append("reset-overlay")
            elif self.sony and (w == 0x81800104 or w & 0x800000 and w >> 24 in (
                    0x80, 0x82, 0xA4, 0xA8, 0xAA, 0xAE, 0xB2, 0xB8, 0xBA, 0xBC, 0xBE,
                    0xE6, 0xE8, 0xEA, 0xEC, 0xEE, 0xF8, 0xFC, 0xFE)):
                image, target = divmod(target, 0x2000)
                if self.csrs.get(RESET_MODE) and image == 0 and self.csrs.get(IRAM_IMAGE) == 6:
                    image = 6
                if image >= len(IRAM_IMAGES) or image != self.csrs.get(IRAM_IMAGE, 0):
                    raise Stop("missing-overlay", image, target)
                start, end = IRAM_IMAGES[image]
                if target >= end - start or (IRAM, target >> 3) not in self.csrs:
                    raise Stop("uninstalled-code", target >> 3)
                if w >> 24 == 0x82:
                    set_link(next_pc)
                if w >> 29 == 5 and self.flags is None:
                    raise Stop("uninitialized-flags")
                if w >> 29 == 7:
                    taken = self.x86cc((w >> 25) & 15)
                else:
                    taken = w >> 29 != 5 or self.flags.condition((w >> 25) & 15)
                if taken:
                    next_pc = IRAM_BASE + target
                ops.append("call-local" if w >> 24 == 0x82 else "branch-local")
            elif self.sony and w >> 24 in (0xE4, 0xE6, 0xE8, 0xEA, 0xEC, 0xEE, 0xF0,
                                           0xF2, 0xF4, 0xF6, 0xF8, 0xFA, 0xFC, 0xFE) and not w & 0x800000:
                if self.x86cc((w >> 25) & 15):
                    next_pc = target
                ops.append("branch.x86")
            elif self.sony and w in (0x64000000, 0x66000000, 0x68000000, 0x6A000000, 0x6C000000,
                                     0x6E000000, 0x78000000, 0x7A000000, 0x7C000000, 0x7E000000):
                if self.x86cc((w >> 25) & 15):
                    next_pc = self.read_link()
                ops.append("return.x86")
            elif self.sony and w in (0x24000000, 0x26000000, 0x28000000, 0x29000000, 0x2A000000, 0x2C000000,
                                     0x2E000000, 0x38000000, 0x3A000000, 0x3C000000, 0x3E000000):
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                if self.flags.condition((w >> 25) & 15):
                    next_pc = self.read_link()
                    if next_pc & 7:
                        raise Stop("pc-alignment", next_pc)
                ops.append("return-cc")
            elif self.sony and self.pc == 0xB5148 and w == 0x88016A2B:
                # B5140 initializes a 16-entry call/return loop. The
                # fallthrough is an unconditional failing check.
                if not 0 < self.read_reg(40) <= 16 or self.pending:
                    raise Stop("call-stack-reset")
                next_pc = target
                ops.append("call-stack-reset")
            elif generated and w >> 23 in (0x110, 0x112):
                if not self.csrs.get((0x460, 32)):
                    raise Stop("call-return")
                if w >> 23 == 0x112:
                    csr_writes[0x460, 59] = self.pc
                next_pc = target
                ops.append("call-exit")
            elif generated and w == 0x08C00000:
                if (self.csrs.get((0x460, 35)) != self.read_reg(8) or
                        self.csrs.get((0x460, 37)) != 0x040008B0 or
                        self.csrs.get(IRAM_IMAGE) != 0):
                    raise Stop("return-tag")
                csr_writes[0x460, 59] = self.pc
                next_pc = IRAM_BASE + 0x850
                ops.append("return-lookup")
            elif self.sony and w == 0x00400000:
                if (0x5F0, 58) not in self.csrs:
                    raise Stop("uninitialized-dispatch")
                next_pc = self.csrs[0x5F0, 58]
                ops.append("jump-dispatch")
            elif w in (0, 0x02000000) or self.sony and w == 0x01000000:
                target = self.read_link()
                if target & 7:
                    raise Stop("pc-alignment", target)
                if w == 0x02000000:
                    set_link(next_pc)
                ops.append("call-link" if w == 0x02000000 else "jump-link")
                next_pc = target
            elif w >> 23 in (0x100, 0x104) or self.sony and w >> 23 in (0x102, 0x106):
                if w & (1 << 25):
                    set_link(next_pc)
                    ops.append("bl")
                else:
                    ops.append("br")
                next_pc = target
            elif generated and w >> 24 in (0xA9, 0xAB, 0xE5, 0xE7, 0xE9, 0xEB, 0xED,
                                            0xEF, 0xF1, 0xF3, 0xF9, 0xFB, 0xFD, 0xFF) and not w & 0x800000:
                native = w >> 29 == 5
                if native and self.flags is None:
                    raise Stop("uninitialized-flags")
                cc = (w >> 25) & 15
                taken = self.flags.condition(cc) if native else self.x86cc(cc)
                if taken or native:
                    csr_writes[0x460, 59] = self.pc
                if taken:
                    next_pc = target
                ops.append("branch-from")
            elif (w >> 29 == 5 or w >> 23 == 0x1D8) and not w & 0x01800000:
                if self.flags is None:
                    raise Stop("uninitialized-flags")
                cc = (w >> 25) & 15
                if self.flags.condition(cc):
                    next_pc = target
                ops.append("br.cc")
            elif self.sony and (w >> 29) == 6 and not (w & 0x01800000):
                # TM5800 FBRCC: FP-flags conditional branch (CMS 4.3.0#7: cc in 2..7)
                fpsr = self.csrs.get((FP, 2), 0)
                cc = (w >> 25) & 15
                if tm5_fpu.fbrcc_taken(fpsr, cc):
                    next_pc = target
                ops.append("fbr.cc")
            else:
                raise Stop("unknown-branch", hex(w))

        if not 0 <= next_pc <= MASK:
            raise Stop("pc-overflow")
        if (self.sony and next_pc == 0x10B590 and (self.csrs.get(SMI) or self.csrs.get((KBD, 7)) == 2
                and not self.csrs.get((IO, 0x21), 255) & 2 and self.csrs.get((0x460, 0), 0) & 0x200
                and not self.csrs.get((0x460, 33), 0) & 12)):
            if (self.pc not in (0x10B560, 0x10B580, 0x109B50, 0x109B10) or stores
                    or self.csrs.get((0x460, 59)) != 0 or self.csrs.get(IRAM_IMAGE) != 0
                    or self.csrs.get((0x4E0, 49)) != 3 or self.csrs.get((LOCAL + 5, 0x23), 1) & 1):
                raise Stop("interrupt-context")
            # INTR at the interpreter retirement boundary. Let the installed
            # handler perform the interrupt acknowledge and IVT lookup.
            event = "smi" if self.csrs.get(SMI) else "intr"
            if event == "smi":
                csr_writes[SMI] = 0
            csr_writes[0x4E0, 49] = 0x43 if event == "smi" else 0x0B
            csr_writes[0x4E0, 59] = next_pc
            csr_writes[0x4E0, 56] = self.pc
            f = self.flags
            csr_writes[0x460, 1] = 0 if f is None else 16 | f.z | f.s << 1 | f.c << 2 | f.o << 3
            next_pc = IRAM_BASE + 0x38
            reads.append((event, self.read_reg(11) + self.read_reg(8), next_pc))
            ops.append(event)
        # All faulting operations above are complete. Publish the local transaction.
        pc = self.pc
        self.pc = next_pc
        self.regs.update(writes)
        self.csrs.update(csr_writes)
        self.dirty_csrs.update(csr_writes)
        if new_flags is not None:
            self.flags = new_flags
        self.pending.update(stores)
        if dram_store:
            data, off, value = dram_store
            struct.pack_into("<Q", data, off, value)
        if b.commit:
            for addr, value in self.pending.items():
                if addr > MASK:
                    self.guest_words[addr & MASK] = value
                    continue
                data, i = self.mem.locate(RAM, addr, 4)
                struct.pack_into("<I", data, i, value)
            self.pending.clear()
            # The installed IRAM and published pages can dwarf the set of
            # special registers touched between commits. Reuse the checkpoint
            # after the first commit, which also records harness initialization.
            previous = self.saved[3] if self.commits else self.csrs.copy()
            previous.update(self.dirty_csrs)
            self.dirty_csrs.clear()
            self.saved = (self.pc, self.regs.copy(), self.flags, previous)
            self.commits += 1
        self.steps += 1
        self.counts.update(ops)
        self.pcs[pc] += 1
        self.event({"pc": pc, "raw": b.words, "ops": ops, "reads": reads, "writes": writes,
                    "stores": stores, "csr": list(csr_writes.items()),
                    **({"dram": (addr, value)} if dram_store else {}),
                    **({"tail_width": tail_width} if tail_width else {}),
                    "commit": b.commit, "next": self.pc,
                    "flags": list(vars(new_flags).values()) if new_flags else None})

    def isapnp(self, port):
        return port in (0x20B, 0x20F) and self.csrs.get((0x460, 17)) == 0x4F35

    def pci_transaction(self, write):
        control = self.csrs.get((LOCAL + 6, 19), 0)
        selector = self.csrs.get((LOCAL + 6, 11), 0)
        if control & ~15 != (0xB0 if write else 0xA0) or not control & 15:
            raise Stop("pci-command", hex(control))
        base = int.from_bytes(self.mem.read(RAM, 0x2220A0, 4), "little")
        slot = base >> 11 & 31
        idsel = 11 if slot == 21 else 11 + slot
        expected = (1 << idsel & MASK) | (base & 0x7FC)
        if base & 0xFFFF0003 != 0x80000000 or selector != expected:
            raise Stop("pci-select", hex(selector))
        if control & 15 not in (1, 2, 4, 8, 3, 12, 15):
            raise Stop("pci-lanes", hex(control))
        for lane in range(4):
            if (control & 1 << lane and (PCI, base + lane) not in self.csrs
                    and self.csrs.get((PCI, base & ~255)) != 255):
                raise Stop("pci-config", hex(base + lane))
        return base, control & 15

    def report(self):
        return {"pc": hex(self.pc), "bundles": self.steps, "commits": self.commits,
                "unique_pcs": len(self.pcs), "operations": dict(sorted(self.counts.items())),
                "stops": dict(self.stops), "sha256": self.digest.hexdigest() if self.digest else None,
                "last": self.last}
