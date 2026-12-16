#!/usr/bin/env python3
"""Extract the embedded Transmeta TM5800 VLIW disassembler tables from CMS 4.3.0#7 to CSV.

Sony VAIO PCG-C1MSX CMS 4.3.0#7 (decompressed base 0x0008e000, 1,165,345 bytes)
retains Transmeta's own internal VLIW disassembler/scheduler tables in retail flash:

  - 0x182250..0x182634 : char *opcode_name[249]     (official Transmeta mnemonics, AAND..ZZFB)
  - 0x181f94..0x182186 : uint16_t encode_word[249]  (internal encoder index per opcode enum)
  - 0x1819f4..0x181f74 : uint16_t decode_tbl[11*64] (11 x 64 slot/unit -> opcode enum, 0xffff=unused)
  - 0x1812b0..0x181780 : special register & FP condition-code string pool

The 11 blocks of 64 entries in decode_tbl (0x1819f4) map directly to TM5800 hardware slots:
  Block  0 (  0.. 63): ALU1 integer / shift / check / select   hw_opcode = rel * 8           (0x000..0x1f8)
  Block  1 ( 64..127): FPU (x87 80-bit)                        hw_opcode = 0x200 + rel * 8   (0x200..0x3f8)
  Block  2 (128..191): SYS / CSR / segment / rollback          hw_opcode = 0x400 + rel * 8   (0x400..0x5f8)
  Block  3 (192..255): PSEUDO (ALU1 scheduler pseudo-ops)      hw_opcode = 0x600 + rel * 8   (0x600..0x7f8)
  Block  4 (256..319): MMX arithmetic / multiply / pack / shf  hw_opcode = rel * 8           (0x000..0x1f8)
  Block  5 (320..383): MMX logic / Q-shifts                    hw_opcode = 0x200 + rel * 8   (0x200..0x3f8)
  Block  6 (384..447): LSU loads / probes / xlate              hw_opcode = rel * 8           (0x000..0x1f8)
  Block  7 (448..511): LSU stores / flushes                    hw_opcode = rel * 8 + 4       (0x004..0x1fc)
  Block  8 (512..575): ALU0 integer & 32-bit immediate ops     hw_opcode = rel * 8           (0x000..0x1f8)
  Block  9 (576..639): BRU branch / call / return              hw_opcode = 0x80 + rel * 2    (0x80..0xfe)
  Block 10 (640..703): PSEUDO (ALU0 scheduler pseudo-ops)      hw_opcode = 0x600 + rel * 8   (0x600..0x7f8)

Usage:
  python3 -B tm5/cms_extract_isa.py --evidence-dir /path/to/evidence \\
      --crossref docs/TM5-opcodes.csv --out docs/TM5-cms-embedded-isa.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cms_mod_loader as cml  # noqa: E402

CMS_LOAD_BASE = cml.CMS_LOAD_BASE  # 0x0008e000
DECODE_TBL_VA = 0x001819F4
DECODE_TBL_ENTRIES = 11 * 64  # 704
ENCODE_TBL_VA = 0x00181F94
NAME_PTR_TBL_VA = 0x00182250
OPCODE_COUNT = 249
NAME_POOL_LO = 0x001825F0
NAME_POOL_HI = 0x00182C20
REG_POOL_LO = 0x001812B0
REG_POOL_HI = 0x00181780

CSV_COLUMNS = [
    "enum_id",
    "mnemonic",
    "unit",
    "slots",
    "hw_opcode",
    "encode_word",
    "decode_indices",
    "name_va",
    "tm5_opcodes_csv_match",
]


@dataclass(frozen=True)
class OpcodeEntry:
    enum_id: int
    mnemonic: str
    unit: str
    slots: str
    hw_opcode: str
    encode_word: str
    decode_indices: str
    name_va: str
    tm5_opcodes_csv_match: str = ""

    def to_row(self) -> dict[str, str]:
        return {
            "enum_id": str(self.enum_id),
            "mnemonic": self.mnemonic,
            "unit": self.unit,
            "slots": self.slots,
            "hw_opcode": self.hw_opcode,
            "encode_word": self.encode_word,
            "decode_indices": self.decode_indices,
            "name_va": self.name_va,
            "tm5_opcodes_csv_match": self.tm5_opcodes_csv_match,
        }


def decode_index_info(idx: int) -> tuple[str, str, int]:
    """Map a 0..703 decode_tbl index to (unit, slot_name, hw_opcode)."""
    block = idx // 64
    rel = idx % 64
    if block == 0:
        return ("ALU", "ALU1", rel * 8)
    if block == 1:
        return ("FPU", "ALU1/FPU", 0x200 + rel * 8)
    if block == 2:
        return ("SYS", "ALU1/SYS", 0x400 + rel * 8)
    if block == 3:
        return ("PSEUDO", "PSEUDO_A1", 0x600 + rel * 8)
    if block == 4:
        return ("MMX", "MMX", rel * 8)
    if block == 5:
        return ("MMX", "MMX", 0x200 + rel * 8)
    if block == 6:
        return ("LSU", "LSU_LD", rel * 8)
    if block == 7:
        return ("LSU", "LSU_ST", rel * 8 + 4)
    if block == 8:
        return ("ALU", "ALU0", rel * 8)
    if block == 9:
        return ("BR", "BRU", 0x80 + rel * 2)
    if block == 10:
        return ("PSEUDO", "PSEUDO_A0", 0x600 + rel * 8)
    raise ValueError(f"decode index out of range: {idx}")


def load_cms_payload(
    *, payload_path: Path | None = None, evidence_dir: Path | None = None
) -> bytes:
    """Load decompressed CMS 4.3.0#7 payload from a raw file or VAIO evidence dir."""
    if payload_path is not None:
        return payload_path.read_bytes()
    ev = evidence_dir or cml.DEFAULT_EVIDENCE_DIR
    bank_paths, _, _, _ = cml.evidence_paths(ev)
    flash_lower = b"".join(p.read_bytes() for p in bank_paths)
    env = flash_lower[cml.NORMAL_START : cml.NORMAL_SLOT_END]
    payload, _ = cml.decompress_envelope(env, "normal")
    return payload


def _read_cstr(payload: bytes, va: int, base: int = CMS_LOAD_BASE) -> str:
    off = va - base
    end = payload.find(b"\x00", off)
    if end < 0:
        raise ValueError(f"unterminated string at 0x{va:06x}")
    return payload[off:end].decode("ascii")


def load_crossref_csv(path: Path) -> dict[tuple[str, int], list[str]]:
    """Index docs/TM5-opcodes.csv by (unit_slot_bucket, opcode_aligned) -> unique mnemonics."""
    index: dict[tuple[str, int], list[str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_unit = row["unit"].strip().upper()
            raw_op = row["opcode"].strip()
            mnem = row["mnemonic"].strip()
            if not raw_op.startswith("0x") or not mnem:
                continue
            op_val = int(raw_op, 16)
            a0 = int(row.get("opcode_sites_A0") or 0)
            a1 = int(row.get("opcode_sites_A1") or 0)
            keys: list[tuple[str, int]] = []
            if raw_unit in ("ALU", "FPU", "SYS", "MMX"):
                op_key = op_val & ~7
                if 0x180 <= op_key <= 0x1F8:
                    # 0x180..0x1f8 is split: ALU0 = 32-bit immediate ops, ALU1 = SEL*
                    if mnem.startswith("sel.") or (a1 > 0 and a0 == 0):
                        keys.append(("ALU1", op_key))
                    else:
                        keys.append(("ALU0", op_key))
                else:
                    keys.append(("ALU_FAMILY", op_key))
            elif raw_unit == "LSU":
                keys.append(("LSU", op_val & ~3))
            elif raw_unit in ("BR", "BRU"):
                keys.append(("BR", op_val & ~1))
            else:
                keys.append((raw_unit, op_val))
            for k in keys:
                bucket = index.setdefault(k, [])
                if mnem not in bucket:
                    bucket.append(mnem)
    return index


def extract_opcodes(
    payload: bytes,
    *,
    base: int = CMS_LOAD_BASE,
    crossref: dict[tuple[str, int], list[str]] | None = None,
) -> list[OpcodeEntry]:
    """Extract all 249 official Transmeta opcodes from CMS 4.3.0#7."""
    if len(payload) < (NAME_POOL_HI - base):
        raise ValueError(f"CMS payload too small ({len(payload)} bytes)")

    name_ptrs = struct.unpack_from(f"<{OPCODE_COUNT}I", payload, NAME_PTR_TBL_VA - base)
    enc_words = struct.unpack_from(f"<{OPCODE_COUNT}H", payload, ENCODE_TBL_VA - base)
    dec_words = struct.unpack_from(f"<{DECODE_TBL_ENTRIES}H", payload, DECODE_TBL_VA - base)

    dec_by_enum: dict[int, list[int]] = {i: [] for i in range(OPCODE_COUNT)}
    for idx, enum_id in enumerate(dec_words):
        if enum_id == 0xFFFF:
            continue
        if enum_id >= OPCODE_COUNT:
            raise ValueError(f"invalid enum {enum_id} at decode_tbl[{idx}]")
        dec_by_enum[enum_id].append(idx)

    entries: list[OpcodeEntry] = []
    for enum_id in range(OPCODE_COUNT):
        ptr = name_ptrs[enum_id]
        if not (NAME_POOL_LO <= ptr < NAME_POOL_HI):
            raise ValueError(f"opcode[{enum_id}] name ptr 0x{ptr:08x} outside mnemonic pool")
        mnem = _read_cstr(payload, ptr, base)
        enc = enc_words[enum_id]
        d_idxs = dec_by_enum[enum_id]

        if d_idxs:
            infos = [decode_index_info(i) for i in d_idxs]
            units = list(dict.fromkeys(u for u, _, _ in infos))
            slots = list(dict.fromkeys(s for _, s, _ in infos))
            ops = list(dict.fromkeys(o for _, _, o in infos))
            unit_str = "+".join(units)
            slot_str = "+".join(slots)
            hw_op = ops[0]
            hw_op_str = f"0x{hw_op:02X}" if units[0] == "BR" else f"0x{hw_op:03X}"
            dec_str = "|".join(str(i) for i in d_idxs)
        else:
            # Encode-only alias/variant (e.g., MOV, STNC, BR_UNLK, WRCSR_*, pseudo-ops)
            if enc < DECODE_TBL_ENTRIES and mnem not in ("LABEL", "SETUP", "CMIT", "BAD", "ZZFB"):
                unit_str, base_slot, hw_op = decode_index_info(enc)
                slot_str = f"ENCODE_ONLY({base_slot})"
                hw_op_str = f"0x{hw_op:02X}" if unit_str == "BR" else f"0x{hw_op:03X}"
            else:
                unit_str = "PSEUDO"
                slot_str = "PSEUDO"
                hw_op = -1
                hw_op_str = ""
            dec_str = ""

        match_str = ""
        if crossref is not None and hw_op >= 0:
            if unit_str in ("ALU", "FPU", "SYS", "MMX"):
                op_key = hw_op & ~7
                if 0x180 <= op_key <= 0x1F8 and slot_str in ("ALU0", "ENCODE_ONLY(ALU0)"):
                    ckey = ("ALU0", op_key)
                elif 0x180 <= op_key <= 0x1F8 and slot_str in ("ALU1", "ENCODE_ONLY(ALU1)"):
                    ckey = ("ALU1", op_key)
                else:
                    ckey = ("ALU_FAMILY", op_key)
            elif unit_str == "LSU":
                ckey = ("LSU", hw_op & ~3)
            elif unit_str == "BR":
                ckey = ("BR", hw_op & ~1)
            else:
                ckey = (unit_str, hw_op)
            matched = crossref.get(ckey, [])
            match_str = "|".join(matched)

        entries.append(
            OpcodeEntry(
                enum_id=enum_id,
                mnemonic=mnem,
                unit=unit_str,
                slots=slot_str,
                hw_opcode=hw_op_str,
                encode_word=f"0x{enc:04X}",
                decode_indices=dec_str,
                name_va=f"0x{ptr:06X}",
                tm5_opcodes_csv_match=match_str,
            )
        )
    return entries


def extract_registers_and_conds(
    payload: bytes, *, base: int = CMS_LOAD_BASE
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Extract special register (%...) and FP condition (#...) strings from 0x1812b0..0x181780."""
    blob = payload[REG_POOL_LO - base : REG_POOL_HI - base]
    regs: list[tuple[str, str]] = []
    conds: list[tuple[str, str]] = []
    for m in re.finditer(rb"[\x20-\x7e]{2,}", blob):
        s = m.group().decode("ascii")
        va = f"0x{REG_POOL_LO + m.start():06X}"
        if s.startswith("%"):
            regs.append((va, s))
        elif s.startswith("#"):
            conds.append((va, s.rstrip(",")))
    return regs, conds


def write_csv(entries: list[OpcodeEntry], out_path: Path | None) -> None:
    if out_path is None:
        w = csv.DictWriter(sys.stdout, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for e in entries:
            w.writerow(e.to_row())
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for e in entries:
            w.writerow(e.to_row())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=cml.DEFAULT_EVIDENCE_DIR,
        help="Path to VAIO flash evidence directory (default: $VAIO_CMS_EVIDENCE or ./evidence)",
    )
    parser.add_argument(
        "--cms-payload",
        type=Path,
        default=None,
        help="Optional path to an already-decompressed CMS 4.3.0#7 binary",
    )
    parser.add_argument(
        "--crossref",
        type=Path,
        default=None,
        help="Optional docs/TM5-opcodes.csv to cross-reference empirical mnemonics",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: stdout)",
    )
    parser.add_argument(
        "--dump-registers",
        action="store_true",
        help="Print extracted special register and FP condition strings to stderr",
    )
    args = parser.parse_args()

    payload = load_cms_payload(payload_path=args.cms_payload, evidence_dir=args.evidence_dir)
    xref = load_crossref_csv(args.crossref) if args.crossref else None
    entries = extract_opcodes(payload, crossref=xref)
    write_csv(entries, args.out)

    if args.dump_registers:
        regs, conds = extract_registers_and_conds(payload)
        print(f"# Special registers ({len(regs)}):", file=sys.stderr)
        for va, name in regs:
            print(f"  {va}  {name}", file=sys.stderr)
        print(f"# Condition codes ({len(conds)}):", file=sys.stderr)
        for va, name in conds:
            print(f"  {va}  {name}", file=sys.stderr)

    if args.out is not None:
        matched = sum(1 for e in entries if e.tm5_opcodes_csv_match)
        print(
            f"Wrote {len(entries)} official Transmeta TM5800 opcodes to {args.out}"
            + (f" ({matched} cross-referenced against {args.crossref})" if xref else ""),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
