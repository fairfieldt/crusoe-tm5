#!/usr/bin/env python3
"""Read only. Decode the Sony 4.3.0-9-197 flash directory and both x86 maps."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import sys

from cms_flash_inspect import (
    BANK_BYTES, BOOT_START, NORMAL_START, decompress_envelope, envelope_at,
    read_bank, reconstruct_recovery, sha256, u32,
)
from cms_flash_plan import (
    EXPECTED_BANK_SHA256, EXPECTED_BIOS_SHA256, EXPECTED_NORMAL_PAYLOAD_SHA256,
)

BASE = 0x8E000
SONY = (0x17D6C4, 0x18415C, 0x17B8C4)  # dispatch, descriptors, auxiliary data
PUBLIC = (0x185174, 0x18B288, 0x183334)
PUBLIC_SHA = "02252dc83335563c593ff97b9acac0152f0185210804f604defad71cbb44fdf7"


def check(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(label)


def baseline(directory: Path) -> bytes:
    banks = []
    for i, digest in enumerate(EXPECTED_BANK_SHA256):
        a, b = [read_bank(directory / f"transmeta-flash-bank{i}-run{r}-20261213.bin")
                for r in (1, 2)]
        check(a == b and sha256(a) == digest, f"bank {i} repeat or hash mismatch")
        banks.append(a)
    bios = (directory / "transmeta-system-rom-20261213.bin").read_bytes()
    check(sha256(bios) == EXPECTED_BIOS_SHA256, "BIOS hash mismatch")
    return b"".join(banks)


def regions(flash: bytes) -> list[dict]:
    """Follow the footer, then decode variable-length records up to the sentinel."""
    start = u32(flash, BANK_BYTES - 12)
    magic, version, length = struct.unpack_from("<3I", flash, start)
    check((start, magic, version, length) == (0x7FE00, 0xA9876543, 12, 0xB4),
          "unexpected flash directory")
    p = start + 12
    end = start + length - 4
    result = []
    while p < end:
        kind, a, b, count = struct.unpack_from("<4I", flash, p)
        entry = dict(offset=hex(p), kind=hex(kind), extra=[hex(a), hex(b)], spans=[])
        p += 16
        check(p + count * 12 <= end, "truncated extent array")
        for _ in range(count):
            size, rel, bank = struct.unpack_from("<IiI", flash, p)
            addr = (bank + 1) * BANK_BYTES + rel
            check(0 <= bank < 3 and -BANK_BYTES <= rel <= -size, "bad extent")
            entry["spans"].append([hex(addr), hex(addr + size)])
            p += 12
        result.append(entry)
    check(p == end and u32(flash, end) == 0xFFFFFFFF, "bad directory end")
    return result


def reset_checks(flash: bytes) -> list[dict]:
    """Test candidate LE32 sum boundaries anchored by code/data references."""
    result = []
    for start, end in ((0x70000, 0x71B2C), (0x71B30, 0x71B50),
                       (0x71B64, 0x71C04), (0x71CF8, 0x73614),
                       (0x73618, 0x73A68), (0x73A6C, 0x74298),
                       (0x7429C, 0x79168)):
        total = sum(v for v, in struct.iter_unpack("<I", flash[start:end])) & 0xFFFFFFFF
        check(total == u32(flash, end), f"reset checksum at {end:#x}")
        result.append(dict(start=hex(start), end=hex(end), sum32=hex(total)))
    return result


def name_table(data: bytes, addr: int, count: int) -> list[str]:
    pointers = struct.unpack_from(f"<{count}I", data, addr - BASE)
    return [data[p - BASE:data.index(b"\0", p - BASE)].decode("ascii").strip()
            for p in pointers]


def normalized(data: bytes, layout: tuple[int, int, int]) -> tuple[bytes, bytes]:
    """Remove address differences only. Preserve nulls and segment selectors."""
    dispatch, desc, aux = layout
    tags = bytes(v & 7 for v in struct.unpack_from("<2048I", data, dispatch - BASE))
    rows = bytearray()
    for i in range(2816):
        row = list(struct.unpack_from("<10I", data, desc - BASE + 40 * i))
        if row[0] in (1, 2, 3, 5):
            row[1] -= desc
        elif row[0] == 0 and row[1]:
            row[1] = row[1] - aux + 1  # Keep the first record distinct from null.
        rows.extend(struct.pack("<10I", *row))
    return tags, bytes(rows)


def direct_target(data: bytes, addr: int) -> int | None:
    # Only the unconditional direct BRU pattern in the first atom.
    v = u32(data, addr - BASE)
    fmt = u32(data, addr + 4 - BASE) >> 29
    if v & 0xFC800000 == 0x80000000 and fmt in (3, 4, 7):
        return (v & 0x7FFFFF) << 3
    return None


def maps(data: bytes, details: bool) -> list[dict]:
    dispatch, desc, aux = SONY
    modes = []
    for m in range(4):
        primary = desc + m * 0x2800
        extended = desc + 0xA000 + m * 0x4600
        table = dispatch + ((m % 2) * 2 + (m >> 1)) * 0x400
        rows, groups, refs, matches = {}, [], set(), {}
        for op, target, kind in ((0x66, desc + (m ^ 1) * 0x2800, 5),
                                 (0x67, desc + (m ^ 2) * 0x2800, 2),
                                 (0x0F, extended, 1)):
            check(struct.unpack_from("<2I", data, primary - BASE + op * 40)
                  == (kind, target), f"prefix {op:02x} in mode {m}")
        for ext, page in enumerate((primary, extended)):
            for op in range(256):
                key = ("0f " if ext else "") + f"{op:02x}"
                cell = table + ext * 0x1000 + op * 4
                handler = u32(data, cell - BASE)
                addr = page + op * 40
                row = struct.unpack_from("<10I", data, addr - BASE)
                kind, ref = row[:2]
                item = dict(cell=hex(cell), target=hex(handler & ~7), tag=handler & 7,
                            descriptor=hex(addr), words=[hex(w) for w in row])
                if kind == 3:
                    groups.append(ref)
                    item["group"] = [[hex(w) for w in struct.unpack_from(
                        "<10I", data, ref - BASE + n * 40)] for n in range(8)]
                if kind == 0 and ref:
                    dest = direct_target(data, ref)
                    if dest and dest == direct_target(data, handler & ~7):
                        matches[key] = hex(dest)
                rows[key] = item
        check(sorted(groups) == [extended + 0x2800 + i * 0x140 for i in range(24)],
              "unexpected ModR/M groups")
        for page, count in ((primary, 256), (extended, 448)):
            for i in range(count):
                kind, ref = struct.unpack_from("<2I", data, page - BASE + i * 40)
                if not kind and ref:
                    refs.add(ref)
        low = aux + m * 0x77C
        check(len(refs) == 397 and min(refs) == low and max(refs) == low + 0x774,
              "unexpected auxiliary references")
        check(matches.get("0f a2") == "0xa6820", "CPUID targets disagree")
        mode = dict(operand_bits=16 << (m & 1), address_bits=16 << (m >> 1),
                    dispatch=hex(table), primary=hex(primary), extended=hex(extended),
                    tags=dict(Counter(item["tag"] for item in rows.values())),
                    auxiliary_refs=len(refs), shared_branches=matches)
        if details:
            mode["opcodes"] = rows
        modes.append(mode)
    return modes


def analyze(directory: Path, public: Path | None, details: bool) -> dict:
    flash = baseline(directory)
    normal, cms, meta = envelope_at(flash, NORMAL_START, "normal")
    recovery = reconstruct_recovery(flash)
    recovered, _ = decompress_envelope(recovery, "recovery")
    check(recovery == normal and recovered == cms, "recovery mismatch")
    check(sha256(cms) == EXPECTED_NORMAL_PAYLOAD_SHA256, "unexpected CMS")
    _, _, boot = envelope_at(flash, BOOT_START, "boot")
    tags, rows = normalized(cms, SONY)
    check(cms[0x1A8674-BASE:0x1A86B4-BASE] == normal[0x30:0x70], "banner mismatch")
    check(cms[0x183A54-BASE:0x183A5C-BASE] == normal[0x18:0x20], "CPUID mismatch")
    result = dict(directory=regions(flash), reset=reset_checks(flash),
                  normal_and_recovery=meta, boot=boot,
                  tags_sha256=sha256(tags), normalized_descriptors_sha256=sha256(rows),
                  modes=maps(cms, details), operation_names=name_table(cms, 0x182250, 249),
                  reason_names=name_table(cms, 0x183C84, 36))
    if public:
        data = public.read_bytes()
        check(sha256(data) == PUBLIC_SHA, "expected decompressed 4.4.0-3 payload")
        check(normalized(data, PUBLIC) == (tags, rows), "different frontends")
        result["public_4_4_comparison"] = "2048 tags and 2816 normalized descriptors match"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="retained two-pass evidence directory")
    parser.add_argument("--public", type=Path, help="compare decompressed 4.4.0-3 payload")
    parser.add_argument("--details", action="store_true", help="include all opcode and group rows")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.directory, args.public, args.details), indent=2))
    except (OSError, ValueError, struct.error) as exc:
        print(f"cms_frontend: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
