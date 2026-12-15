#!/usr/bin/env python3
"""Deterministic offline probes of the Sony TM5800 ROM and decoded CMS entries."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import struct
from pathlib import Path
import sys

from cms_flash_inspect import BOOT_START, NORMAL_START, envelope_at, reconstruct_recovery
from cms_frontend import baseline, check, reset_checks
from tm5 import (CODE, IRAM, LINK, LOCAL, RAM, RESET_CONFIG, RESET_MODE, RESET_SNAPSHOT, RESET_TAG, ROM, WIDE,
                 CPU, Memory, Stop, trace_line)


class Board:
    """Read-only image inputs. Each probe gets a fresh private RAM view."""

    def __init__(self, flash):
        reset_checks(flash)
        self.flash = flash
        self.boot = envelope_at(flash, BOOT_START, "boot")[1]
        self.normal, self.cms, _ = envelope_at(flash, NORMAL_START, "normal")
        self.recovery = reconstruct_recovery(flash)
        check(self.recovery == self.normal, "different ROM builds")
        self.code = {
            0x03FF0000: flash[0x70000:0x71B2C],
            0x50000: flash[0x71B64:0x71C04],
            0x500A4: flash[0x71CF8:0x73614],
            0x519C4: flash[0x73A6C:0x74298],
            0x521F4: flash[0x7429C:0x79168],
            0x46000: self.boot, 0x8E000: self.cms,
        }

    def cpu(self, pc, regs, *, bank=0, trace=None, csrs=None, corrupt=False, sony=False, oem=0x80000):
        mem = Memory()
        for base, data in self.code.items():
            mem.map(CODE, base, data)
        flash = self.flash[bank * 0x80000:(bank + 1) * 0x80000]
        if corrupt:
            raw = bytearray(flash)
            raw[0x73A6C] ^= 1
            raw[0x7429C] ^= 1
            flash = raw
        mem.map(ROM, 0xFFF80000, flash)
        mem.map(RAM, 0x45000, bytes(0x1000))
        mem.map(RAM, 0x46000, self.boot)
        mem.map(RAM, 0x50000, bytes(0x7400))
        mem.map(RAM, oem, self.flash[0x7BE00:0x7C600])
        mem.map(RAM, 0x8E000, self.cms)
        return CPU(mem, pc, regs, csrs, trace, sony=sony)


def reset_cpu(flash, config, *, selector=0, trace=None):
    """Early power-on hypothesis. No decoded code or preloaded RAM fragments."""
    if len(config) != 3 or any(not 0 <= word <= 0xFFFFFFFF for word in config) or selector not in (0, 1):
        raise ValueError("expected three 32-bit mode words and a one-bit selector")
    bank = flash[:0x80000]
    mem = Memory()
    mem.map(ROM, 0xFFF80000, bank)
    mem.map(CODE, 0x03FF0000, bank[0x70000:0x71B2C])
    mem.map(CODE, 0x03FFE000, bank[0x7E000:0x7E010])
    mem.map(RAM, 0x400, bytes(0x20))  # Cold resume record absent.
    mem.map(RAM, 0x50000, bytes(0x7400))
    mem.map(RAM, 0x66000, bytes(0x27000))
    # Explicit empty tags, zero working registers, no pending transactions,
    # and the same bridge/idle assumptions used by tm5_sony.reset_interpreter.
    csrs = {RESET_MODE: 1, LINK: 0, (0x460, 1): 0, (0x460, 8): 0x400A,
            (0x4E0, 59): 0, (0x4E0, 62): 0, (0x560, 54): 6,
            (0x740, 0x7F8): selector, (LOCAL + 6, 0x3B): 0x092266A6,
            (LOCAL + 6, 0x53): 0, (LOCAL + 6, 0x59): 0xBC}
    csrs.update(((RESET_TAG, i), 0) for i in range(0x2000, 0x3000, 0x200))
    csrs.update(((LOCAL + 6, a), v) for a, v in zip((0x45C, 0x47C, 0x49C), config))
    return CPU(mem, 0x03FF0000, dict.fromkeys(range(63), 0), csrs, trace, sony=True)


def reset_path(flash, config, *, selector=0, trace=None):
    c = reset_cpu(flash, config, selector=selector, trace=trace)
    c.run((0x506F0,), budget=20000)
    check(not c.pending, "uncommitted reset fragment")
    code = b"".join(struct.pack("<Q", c.csrs[IRAM, i]) for i in range(4))
    check(code == flash[0x71B30:0x71B50], "reset overlay")
    for src, end, dst in ((0x71B64, 0x71C04, 0x50000), (0x71CF8, 0x73614, 0x500A4)):
        check(c.mem.read(RAM, dst, end - src) == flash[src:end], "reset relocation")
    return c


def loader_cpu(flash, config, *, selector=0, trace=None, policy=0):
    """Power-on model with empty diagnostic arrays and zeroed private scratch."""
    c = reset_cpu(flash, config, selector=selector, trace=trace)
    c.mem.flash = bytes(flash[:0x180000])
    for start, end in ((0x78, 0x7C), (0x20000, 0x20004), (0x45000, 0x50000),
                       (0x57400, 0x66000), (0x8E000, 0x1AA840), (0xEFF000, 0xF00000)):
        c.mem.map(RAM, start, bytes(end - start))
    c.csrs.update(((WIDE, i), 0) for i in range(32))
    for base in (0, 0x8000):
        for offset, stride in ((0, 1), (0x2000, 8)):
            start = base + offset
            c.csrs.update(((RESET_TAG, i), 0) for i in range(start, start + 0x1000, stride))
    c.csrs.update({(0x460, 0): 0, (0x4E0, 48): 0, (0x5E0, 48): 0, (0x5E0, 55): 0,
                   (LOCAL + 6, 0x814): policy})
    if not selector:
        # N 51010..517e0 snapshots architected and diagnostic registers.
        # The RAM test walks a bit from byte address 1 through 0x800000.
        # Addresses 0x400, 0x20000, 0x80000 and 0x100000 already have backing.
        c.mem.map(RAM, 0, bytes(8))
        for addr in (1 << i for i in range(3, 24) if i not in (10, 17, 19, 20)):
            c.mem.map(RAM, addr, bytes(4))
        c.csrs.update(((LOCAL + 4, i), 0) for i in range(2))
        c.csrs.update(((LOCAL + 5, i), 0) for i in range(8))
        c.csrs.update(((LOCAL + 6, i), 0) for i in (0x41C, 0x43C, 0x4BC))
        c.csrs.update(((RESET_CONFIG, i), 0) for i in RESET_SNAPSHOT if i < 0x400 or i > 0x814)
        for space, indices in (
                (0x460, (0, *range(16, 39), 40, 52, 59)),
                (0x4E0, (3, 4, 7, 12, 14, *range(16, 27), *range(30, 36),
                         40, 41, 42, 43, 49, 50, 56, 57, 58, 63)),
                (0x560, (*range(8), 11, 40, 48, 49, 50, *range(56, 62))),
                (0x5E0, (0, 1, *range(49, 54))), (0x5F0, (59,))):
            for i in indices:
                c.csrs.setdefault((space, i), 0)
    return c


def loader_path(flash, config, *, selector=0, trace=None):
    c = loader_cpu(flash, config, selector=selector, trace=trace)
    c.run((0x463A8, 0x52370), budget=1300000)
    check(c.pc == 0x463A8 and not c.pending, "boot loader failure")
    # Compare *after* native inflate, CRC, cache synchronization and indirect call.
    expected = envelope_at(flash, BOOT_START, "boot")[1]
    check(c.mem.read(RAM, 0x46000, len(expected)) == expected, "native boot image")
    return c


def compressor_case(message):
    """One SHA-1 block in the Sony routine's numeric word order."""
    check(len(message) <= 55, "one-block SHA-1 test only")
    padded = (message + b"\x80").ljust(56, b"\0") + struct.pack(">Q", len(message) * 8)
    state = struct.pack("<5I", 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0)
    block = struct.pack("<16I", *struct.unpack(">16I", padded))
    return state.ljust(32, b"\0") + block.ljust(320, b"\0")


def probes(board, trace=None):
    cases = {}
    coverage, stops = Counter(), Counter()

    def run(name, pc, regs, *, until=(), bank=0, corrupt=False, csrs=None,
            footer=False, bad_magic=False):
        emit = None if trace is None else lambda line: trace(name, line)
        c = board.cpu(pc, regs, bank=bank, corrupt=corrupt, csrs=csrs, trace=emit)
        if footer:
            backing, offset = c.mem.locate(RAM, 0x52740, 32)
            backing[offset:offset + 32] = board.flash[0x7FFD0:0x7FFF0]
        if bad_magic:
            rom = bytearray(c.mem.banks[ROM][0][1])
            rom[regs[25] - 0xFFF80000] ^= 1
            c.mem.banks[ROM] = [(0xFFF80000, bytes(rom))]
        try:
            c.run(end=until)
        except Stop as exc:
            key = exc.reason
            if key.startswith("unknown-") or key == "unmodeled-csr":
                key += "/" + "/".join(map(str, exc.fields[:2]))
            stops[key] += 1
        coverage.update(c.counts)
        cases[name] = c.report()
        return c

    run("reset-start", 0x03FF0000, {})
    for i, (start, end, dst) in enumerate(((0x73A6C, 0x74298, 0x519C4),
                                           (0x7429C, 0x79168, 0x521F4))):
        for corrupt in (False, True):
            label = f"relocate-{i}" + ("-bad" if corrupt else "")
            cpu = run(label, [0x50BA8, 0x51FD8][i], {}, corrupt=corrupt)
            cases[label]["copy_equal"] = (cpu.mem.read(RAM, dst, end - start)
                                           == board.flash[start:end])
    regs = {40: 1, 41: 0x80000}
    csr = {(0x560, 54): 6, (0x5E0, 55): 0}
    f = run("footer", 0x52240, regs, csrs=csr)
    cases["footer"]["footer_equal"] = (f.mem.read(RAM, 0x52740, 32)
                                       == board.flash[0x7FFD0:0x7FFF0])
    common = {**dict.fromkeys(range(25, 34), 0), 26: 0x80000, 47: 0x45FD0}
    loader_csrs = {**csr, (0x4E0, 48): 0}
    for key, pc, bank in (("boot", 0x52348, 0), ("normal", 0x52520, 1),
                          ("recovery", 0x525E0, 0)):
        loader = run("loader-" + key, pc, {**common, 0: 0x52740, 27: 0x52740},
                     csrs=loader_csrs, footer=True, bank=bank)
        cases["loader-" + key]["header"] = [
            hex(loader.regs[r]) for r in (25, 26, 27, 28, 32)]
    run("boot-vector", 0x523C0, common)
    run("boot-vector-cell", 0x524B8, common)
    run("boot-third", 0x52640, common)
    callbacks = {**common, 40: 0, 41: 0x80000}
    for slot, pc in [("first", 0x463A8), ("third", 0x46A08),
                     ("fourth", 0x47158), ("fifth", 0x49F20)]:
        run("boot-table-" + slot, pc, callbacks, csrs={LINK: 0x52410})
    run("selector-unseeded", 0x52520, common, footer=True, bank=1)
    for fallback in (False, True):
        mode = "recovery" if fallback else "normal"
        entry = 0 if fallback else 0x11ADD0
        run("selector-after-" + mode, 0x525A0,
            {**common, 25: entry, 27: 0x52740}, footer=True, csrs=csr)
        end = run("handoff-" + mode, 0x526F0,
                  {25: 0x11ADD0, 26: 0x80000, 28: 0x80000, 29: 1, 30: int(fallback)})
        cases["handoff-" + mode]["working_flags"] = int.from_bytes(
            end.mem.read(RAM, 0x80438, 4), "little")
    for name, source, bank in (("boot", 0xFFFF916C, 0), ("normal", 0xFFFC0000, 1),
                               ("recovery", 0xFFF90000, 0)):
        for invalid in (False, True):
            run("magic-" + name + ("-bad" if invalid else ""), 0x55A28,
                {25: source, 26: source + (0x30 if name == "boot" else 0x70)},
                bank=bank, bad_magic=invalid, until=(0x55A80, 0x55A98))
    run("cms-entry", 0x11ADD0, {})
    run("cms-setup", 0x11ADD8, {})
    run("cms-init", 0x116220, {40: 1, 41: 1, 42: 0x80000, 43: 0x258B74})
    cpuid = run("cms-cpuid", 0xA6920, {37: 0x183A50, 35: 0x183A50, 47: 0x45FD0},
                until=(0xA68A8,))
    cases["cms-cpuid"]["leaf2"] = [hex(cpuid.regs[r]) for r in (0, 3, 1, 2)]
    return {"cases": cases, "executed_operations": dict(sorted(coverage.items())),
            "unsupported": dict(sorted(stops.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--trace", action="store_true", help="print each bundle to stderr")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reset", action="store_true", help="run the early ROM path to N 506f0")
    modes.add_argument("--loader", action="store_true", help="run ROM through boot image call at N 463a8")
    args = parser.parse_args()

    def emit(name, line):
        print(trace_line({"probe": name, "event": json.loads(line)}), file=sys.stderr)

    if args.reset or args.loader:
        flash = baseline(args.evidence)
        result = {}
        for name, config in (("high", (0x40190188, 0x000E0000, 0x04381AD6)),
                             ("low", (0x40190188, 0x001D0000, 0x02180B5E))):
            for selector in (0, 1):
                label = f"{name}-{selector}"
                run = loader_path if args.loader else reset_path
                c = run(flash, config, selector=selector,
                        trace=(lambda line: emit(label, line)) if args.trace else None)
                result[label] = dict(c.report(), mode_words=[hex(v) for v in config],
                                     final_mode=hex(c.csrs[LOCAL + 6, 0x47C]))
                if args.loader:
                    result[label]["boot_sha256"] = hashlib.sha256(c.mem.read(RAM, 0x46000, 0x7320)).hexdigest()
    else:
        result = probes(Board(baseline(args.evidence)), emit if args.trace else None)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
