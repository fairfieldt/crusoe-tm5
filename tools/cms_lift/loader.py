"""Evidence loader and official Transmeta TM5800 embedded ISA CSV loader.

Never writes or commits proprietary ROM/CMS binaries; reads them read-only from
an explicit evidence directory (or $VAIO_CMS_EVIDENCE) via tm5/cms_flash_inspect.py.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
TM5_DIR = REPO_ROOT / "tm5"
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_ISA_CSV = DOCS_DIR / "TM5-cms-embedded-isa.csv"
DEFAULT_EVIDENCE_DIR = Path(
    os.environ.get(
        "VAIO_CMS_EVIDENCE",
        "/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213",
    )
)

CMS_LOAD_BASE = 0x0008E000
CMS_CODE_END = 0x00179AB0
CMS_RODATA_START = 0x00179AB0
CMS_BSS_START = 0x001AA830
CMS_BSS_END = 0x002DC6C0
CMS_EXPECTED_SHA256 = (
    "411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f"
)

BOOT_LOAD_BASE = 0x00046000
BOOT_EXPECTED_SHA256 = (
    "b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d"
)

# 5 resident/swap IRAM overlays embedded at the end of CMS text (0x1757e0..0x178850)
IRAM_OVERLAYS: tuple[tuple[int, int, str], ...] = (
    (0x1757E0, 0x177730, "iram0_resident_vectors"),
    (0x177730, 0x177A10, "iram1_dram_copy_a"),
    (0x177A10, 0x177D10, "iram2_dram_copy_b"),
    (0x177D10, 0x178040, "iram3_overlay"),
    (0x178040, 0x178850, "iram4_longrun_power"),
)

# Shared %link delay trampolines in IRAM overlay 0:
#   IRAM+0x3e0..0x400 (VA 0x175bc0..0x175be0): 0..4 NOPs + JMP %link (no CMIT)
#   IRAM+0x410..0x430 (VA 0x175bf0..0x175c10): 0..4 NOP|CMIT + JMP %link|CMIT
IRAM_TRAMPOLINE_NOCMIT = (0x3E0, 0x400)
IRAM_TRAMPOLINE_CMIT = (0x408, 0x430)

# Interpreter dispatch table & x86 descriptor table in CMS 4.3.0#7 .rodata
CMS_INTERP_DISPATCH_VA = 0x17D6C4
CMS_INTERP_DISPATCH_COUNT = 2048
CMS_X86_DESC_VA = 0x18415C
CMS_X86_DESC_COUNT = 2816


def _ensure_tm5_importable() -> None:
    s = str(TM5_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)


@dataclass(frozen=True)
class BinaryImage:
    """Read-only view of a decompressed TM5800 binary image."""

    name: str
    base: int
    data: bytes
    code_start: int
    code_end: int
    sha256: str
    version: str = ""

    @property
    def end(self) -> int:
        return self.base + len(self.data)

    def contains(self, va: int, size: int = 1) -> bool:
        return self.base <= va and va + size <= self.end

    def contains_code(self, va: int) -> bool:
        return self.code_start <= va < self.code_end and (va & 7) == 0

    def read_bytes(self, va: int, size: int) -> bytes:
        if not self.contains(va, size):
            raise ValueError(f"Address 0x{va:08x}+{size} out of bounds for {self.name}")
        off = va - self.base
        return self.data[off : off + size]

    def u32(self, va: int) -> int:
        return struct.unpack_from("<I", self.data, va - self.base)[0]

    def u16(self, va: int) -> int:
        return struct.unpack_from("<H", self.data, va - self.base)[0]

    def u8(self, va: int) -> int:
        return self.data[va - self.base]

    def read_cstr(self, va: int, max_len: int = 256) -> str | None:
        if not self.contains(va, 1):
            return None
        off = va - self.base
        end = self.data.find(b"\x00", off, min(len(self.data), off + max_len))
        if end < 0 or end == off:
            return None
        raw = self.data[off:end]
        if all(b in (9, 10, 13) or 32 <= b <= 126 for b in raw):
            return raw.decode("ascii")
        return None


@dataclass(frozen=True)
class IsaEntry:
    enum_id: int
    mnemonic: str
    unit: str
    slots: str
    hw_opcode: int | None
    encode_word: int
    decode_indices: tuple[int, ...]
    tm5_opcodes_match: str


class IsaTable:
    """Indexed lookup over the 249 official Transmeta mnemonics from TM5-cms-embedded-isa.csv."""

    def __init__(self, entries: list[IsaEntry]) -> None:
        self.entries = entries
        self.by_enum: dict[int, IsaEntry] = {e.enum_id: e for e in entries}
        self.by_mnemonic: dict[str, IsaEntry] = {e.mnemonic: e for e in entries}
        self.by_decode_index: dict[int, IsaEntry] = {}
        for e in entries:
            for idx in e.decode_indices:
                self.by_decode_index[idx] = e

    def lookup_alu0(self, op: int) -> IsaEntry | None:
        return self.by_decode_index.get(512 + ((op >> 3) & 63))

    def lookup_alu1(self, op: int) -> IsaEntry | None:
        hi = op >> 9
        rel = (op >> 3) & 63
        if 0 <= hi <= 5:
            return self.by_decode_index.get(hi * 64 + rel)
        return None

    def lookup_lsu(self, op: int) -> IsaEntry | None:
        is_store = bool(op & 4)
        rel = (op >> 3) & 63
        return self.by_decode_index.get((448 if is_store else 384) + rel)

    def lookup_bru(self, hw_op: int) -> IsaEntry | None:
        if 0x80 <= hw_op <= 0xFE and (hw_op & 1) == 0:
            return self.by_decode_index.get(576 + ((hw_op - 0x80) >> 1))
        return None


_CACHED_ISA: IsaTable | None = None


def load_isa_table(csv_path: Path | None = None) -> IsaTable:
    """Load and cache the 249-mnemonic official Transmeta TM5800 ISA table."""
    global _CACHED_ISA
    if csv_path is None and _CACHED_ISA is not None:
        return _CACHED_ISA
    path = csv_path or DEFAULT_ISA_CSV
    entries: list[IsaEntry] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            hw_str = row["hw_opcode"].strip()
            hw_op = int(hw_str, 16) if hw_str else None
            dec_str = row["decode_indices"].strip()
            dec_idxs = tuple(int(x) for x in dec_str.split("|")) if dec_str else ()
            entries.append(
                IsaEntry(
                    enum_id=int(row["enum_id"]),
                    mnemonic=row["mnemonic"].strip(),
                    unit=row["unit"].strip(),
                    slots=row["slots"].strip(),
                    hw_opcode=hw_op,
                    encode_word=int(row["encode_word"].strip(), 16),
                    decode_indices=dec_idxs,
                    tm5_opcodes_match=row.get("tm5_opcodes_csv_match", "").strip(),
                )
            )
    tbl = IsaTable(entries)
    if csv_path is None:
        _CACHED_ISA = tbl
    return tbl


def _load_flash_banks(evidence_dir: Path) -> bytes:
    _ensure_tm5_importable()
    import cms_flash_inspect as cfi

    banks = [
        cfi.read_bank(evidence_dir / f"transmeta-flash-bank{i}-run1-20261213.bin")
        for i in range(3)
    ]
    return b"".join(banks)


def load_cms_image(
    evidence_dir: Path | None = None,
    *,
    payload_path: Path | None = None,
    verify_hash: bool = True,
) -> BinaryImage:
    """Load decompressed Sony VAIO CMS 4.3.0#7 payload (base 0x08e000, 1,165,345 B)."""
    if payload_path is not None:
        data = payload_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        version = ""
    else:
        ev = evidence_dir or DEFAULT_EVIDENCE_DIR
        _ensure_tm5_importable()
        import cms_flash_inspect as cfi

        flash = _load_flash_banks(ev)
        _, data, meta = cfi.envelope_at(flash, cfi.NORMAL_START, "normal CMS")
        digest = meta["payload_sha256"]
        version = meta["version"]
    if verify_hash and digest != CMS_EXPECTED_SHA256:
        raise ValueError(
            f"CMS 4.3.0#7 SHA-256 mismatch: got {digest}, expected {CMS_EXPECTED_SHA256}"
        )
    return BinaryImage(
        name="cms-4.3.0#7",
        base=CMS_LOAD_BASE,
        data=data,
        code_start=CMS_LOAD_BASE,
        code_end=CMS_CODE_END,
        sha256=digest,
        version=version,
    )


def load_boot_image(
    evidence_dir: Path | None = None,
    *,
    payload_path: Path | None = None,
    verify_hash: bool = True,
) -> BinaryImage:
    """Load decompressed Boot ROM payload (base 0x046000, 29,472 B)."""
    if payload_path is not None:
        data = payload_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        version = ""
    else:
        ev = evidence_dir or DEFAULT_EVIDENCE_DIR
        _ensure_tm5_importable()
        import cms_flash_inspect as cfi

        flash = _load_flash_banks(ev)
        _, data, meta = cfi.envelope_at(flash, cfi.BOOT_START, "boot ROM")
        digest = meta["payload_sha256"]
        version = meta["version"]
    if verify_hash and digest != BOOT_EXPECTED_SHA256:
        raise ValueError(
            f"Boot ROM SHA-256 mismatch: got {digest}, expected {BOOT_EXPECTED_SHA256}"
        )
    return BinaryImage(
        name="boot-rom",
        base=BOOT_LOAD_BASE,
        data=data,
        code_start=BOOT_LOAD_BASE,
        code_end=BOOT_LOAD_BASE + len(data),
        sha256=digest,
        version=version,
    )
