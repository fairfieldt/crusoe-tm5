#!/usr/bin/env python3
"""Exercise one TM5800 copy/checksum leaf in memory. No hardware or image output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

from cms_frontend import baseline, check
from cms_flash_inspect import sha256, u32


ENTRY = 0x50678
MATCH = 0x506D8
MISMATCH = 0x506C0
CASES = ((0x73A6C, 0x74298, 0x519C4), (0x7429C, 0x79168, 0x521F4))
MASK = 0xFFFFFFFF


def execute(code: bytes, source: bytes, src: int, dst: int) -> tuple[int, int, bytes, int]:
    """Model the observed leaf only. Stop before either exit has side effects."""
    check(len(source) >= 8 and len(source) % 4 == src % 4 == dst % 4 == 0, "alignment")
    output = bytearray(len(source) - 4)
    end = src + len(output)
    check(end <= MASK and dst + len(output) <= MASK, "address overflow")
    registers = {40: src, 41: end, 42: dst, 63: 0}
    pc, count, comparison = ENTRY, 0, None
    while pc not in (MATCH, MISMATCH):
        check(ENTRY <= pc < MISMATCH and pc % 8 == 0, "out of code range")
        count += 1
        check(count <= 8 + len(output), "instruction budget exhausted")
        offset = pc - ENTRY
        a, b = struct.unpack_from("<2I", code, offset)
        form = b >> 29
        size = 16 if form in (0, 4) else 8
        check(offset + size <= len(code), "truncated bundle")
        next_pc = pc + size
        alu, lsu, branch = [], None, None
        if form in (0, 4):
            c, lsu = struct.unpack_from("<2I", code, offset + 8)
            alu = [b, c]
            if form == 4:
                branch = a
            else:
                check(a == 0x14B00000, "unexpected long literal")
        elif form == 5:
            alu, lsu = [a], b
        elif form == 6:
            alu = [a, b]
        elif form == 7:
            branch, alu = a, [b]
        else:
            raise ValueError(f"unsupported bundle at {pc:#x}")
        check(u32(code, offset + size - 4) >> 31 == 1, "unmodeled commit boundary")

        # Read every operand from the old state, including both LSU addresses.
        writes = {}
        new_comparison = comparison
        store = None
        for atom in alu:
            op, d, x, y = (atom >> 20) & 511, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63
            if atom & 0x1FFFFFFF == 0x14B00000:
                continue
            if op == 0x170 and d == 62 and atom & 3 == 3:
                left, right = registers[x], registers[y]
                check((left ^ right) < 0x80000000 or pc == 0x506B0,
                      "signed and unsigned ordering differ")
                new_comparison = (left > right) - (left < right)
                continue
            if op == 0x138 and x == y == 63 and atom & 3 == 3:
                value = 0
            elif op == 0x139 and x == y == 63 and atom & 3 == 3:
                value = MASK
            elif op == 0x103 and atom & 255 == 4:
                value = registers[x] + 4
            elif op == 0x100 and atom & 3 == 3:
                value = registers[x] + registers[y]
            else:
                raise ValueError(f"unsupported ALU {atom:#x} at {pc:#x}")
            check(d < 62 and d not in writes, "ambiguous register destination")
            writes[d] = value & MASK
        if lsu is not None:
            op, d, x, y = (lsu >> 20) & 511, (lsu >> 14) & 63, (lsu >> 8) & 63, (lsu >> 2) & 63
            check(lsu & 3 == 3, "unsupported memory addressing")
            if op == 0x40 and x == 1:
                addr = registers[y] - src
                check(0 <= addr <= len(source) - 4 and addr % 4 == 0, "bad source read")
                check(d < 62 and d not in writes, "ambiguous load")
                writes[d] = u32(source, addr)
            elif op == 0x44 and d == 28:
                addr = registers[y] - dst
                check(0 <= addr <= len(output) - 4 and addr % 4 == 0, "bad destination")
                store = addr, registers[x]
            else:
                raise ValueError(f"unsupported LSU {lsu:#x} at {pc:#x}")
        if branch is not None:
            cond = branch >> 23
            check(cond in (0x148, 0x150) and comparison is not None, "unsupported branch")
            if comparison == (-1 if cond == 0x148 else 0):
                next_pc = (branch & 0x7FFFFF) << 3
        if store is not None:
            struct.pack_into("<I", output, *store)
        registers.update(writes)
        comparison, pc = new_comparison, next_pc
    return pc, registers[46], bytes(output), count


def verify(flash: bytes) -> list[dict]:
    off = 0x71CF8 + ENTRY - 0x500A4
    code = flash[off:off + MISMATCH - ENTRY]
    results = []
    for start, end, dst in CASES:
        src = 0xFFF80000 + start
        source = flash[start:end + 4]
        pc, checksum, copied, count = execute(code, source, src, dst)
        check(pc == MATCH and checksum == u32(flash, end) and copied == source[:-4],
              "copy or checksum mismatch")
        changed = bytes([source[0] ^ 1]) + source[1:]
        check(execute(code, changed, src, dst)[0] == MISMATCH, "negative control")
        results.append(dict(source=hex(start), destination=hex(dst), bundles=count,
                            exit=hex(pc), sum32=hex(checksum), copied_sha256=sha256(copied),
                            changed_input_exit=hex(MISMATCH)))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        print(json.dumps(verify(baseline(parser.parse_args().directory)), indent=2))
    except (KeyError, OSError, ValueError, struct.error) as exc:
        print(f"cms_native_trace: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
