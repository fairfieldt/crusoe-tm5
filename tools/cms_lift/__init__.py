"""Clean-room TM5800 (P95 VLIW) -> C lifting and source-reconstruction toolchain.

Built on top of tm5/tm5.py and docs/TM5-cms-embedded-isa.csv (249 official
Transmeta mnemonics). Reads proprietary CMS/Boot ROM images strictly from
local evidence paths and writes lifted C outputs to gitignored build/ directories.
"""

from __future__ import annotations

from .loader import (
    BOOT_LOAD_BASE,
    CMS_BSS_END,
    CMS_BSS_START,
    CMS_CODE_END,
    CMS_LOAD_BASE,
    CMS_RODATA_START,
    DEFAULT_EVIDENCE_DIR,
    IRAM_OVERLAYS,
    BinaryImage,
    IsaTable,
    load_boot_image,
    load_cms_image,
    load_isa_table,
)
from .isa import DecodedAtom, DecodedBundle, decode_bundle, decode_stream, format_bundle

__all__ = [
    "BOOT_LOAD_BASE",
    "CMS_BSS_END",
    "CMS_BSS_START",
    "CMS_CODE_END",
    "CMS_LOAD_BASE",
    "CMS_RODATA_START",
    "DEFAULT_EVIDENCE_DIR",
    "IRAM_OVERLAYS",
    "BinaryImage",
    "IsaTable",
    "load_boot_image",
    "load_cms_image",
    "load_isa_table",
    "DecodedAtom",
    "DecodedBundle",
    "decode_bundle",
    "decode_stream",
    "format_bundle",
]
