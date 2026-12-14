#!/usr/bin/env python3
"""Build a read-only, fail-closed plan for changing only the normal VAIO CMS."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

from cms_flash_inspect import (
    BANK_BYTES,
    BOOT_START,
    FLASH_BYTES,
    NORMAL_START,
    OEM_BYTES,
    OEM_OFFSETS,
    RECOVERY_CONTINUATION,
    RECOVERY_PREFIX_BYTES,
    RECOVERY_START,
    FlashError,
    decompress_envelope,
    inspect_flash,
    reconstruct_recovery,
    sha256,
    u32,
)


FULL_FLASH_BYTES = 0x200000
SECTOR_BYTES = 0x10000
NORMAL_SLOT_END = 0x140000
NORMAL_SLOT_BYTES = NORMAL_SLOT_END - NORMAL_START
NORMAL_SECTORS = tuple(range(NORMAL_START // SECTOR_BYTES, NORMAL_SLOT_END // SECTOR_BYTES))

EXPECTED_BANK_SHA256 = (
    "e4c31dba69a994446e15495e503b8632f9101c77fa0d4fd23aed2adb317db74a",
    "a1e1dffe3c63f2a83584c9def1a2b246e98e419540378de2007724844135b276",
    "d5ec9268677132dc677f9fa77d9123adb0becb6b2bb5d150e2278b3acbfb239d",
)
EXPECTED_LOWER_FLASH_SHA256 = (
    "33b292994434b9b091e60af653a19723bb40b5fa4fcb2fc888c33163577eebb3"
)
EXPECTED_BIOS_SHA256 = (
    "c41bece0836ac298156e0a4451c681d8715af49c8ea1b2df027e83127c5078ce"
)
EXPECTED_NORMAL_SHA256 = (
    "fdc5fb2b1a8dc5de42c85b85b09df8b59558b883e40fb87e1a758ed4ebac489e"
)
EXPECTED_NORMAL_PAYLOAD_SHA256 = (
    "411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f"
)
EXPECTED_BOOT_SHA256 = (
    "5c8b9ea66e20b543d0660e4a8ec3c781b6096d7cde2d43b60f59652adaff502b"
)
EXPECTED_OEM_SHA256 = (
    "fe2910f1812b3f980d3f25826e9d15cf4262ddc630e6b38d8c73f15130c8c695"
)
EXPECTED_WRITE_CYCLE_SHA256 = (
    "a4705f7f8e0308a3868c995631475ec7eb780a155f8c83f2780a968976082584"
)


class PlanError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PlanError(message)


def read_exact(path: Path, expected_bytes: int, label: str) -> bytes:
    data = path.read_bytes()
    require(
        len(data) == expected_bytes,
        f"{label}: expected {expected_bytes} bytes, found {len(data)}",
    )
    return data


def candidate_slot(baseline_normal: bytes, candidate: bytes) -> tuple[bytes, dict[str, Any]]:
    require(len(candidate) >= 0x30, "candidate: envelope is too short")
    declared = u32(candidate, 0x0C)
    require(declared == len(candidate), "candidate: file must end at its declared size")
    candidate_payload, details = decompress_envelope(candidate, "candidate normal CMS")
    baseline_payload, baseline_details = decompress_envelope(
        baseline_normal, "baseline normal CMS"
    )

    require(details["header_bytes"] == 0x70, "candidate: header size changed")
    require(details["trailing_bytes"] == 0, "candidate: data follows its gzip member")
    require(candidate[:0x0C] == baseline_normal[:0x0C], "candidate: fixed prefix changed")
    require(
        candidate[0x10:0x28] == baseline_normal[0x10:0x28]
        and candidate[0x2C:0x30] == baseline_normal[0x2C:0x30],
        "candidate: fixed load, entry, or compatibility fields changed",
    )
    require(
        details["payload_bytes"] == baseline_details["payload_bytes"],
        "candidate: decompressed payload size changed",
    )
    require(
        len(candidate) <= NORMAL_SLOT_BYTES,
        f"candidate: exceeds the {NORMAL_SLOT_BYTES:#x}-byte initial normal-CMS slot",
    )

    aligned = (len(candidate) + 3) & ~3
    require(aligned <= NORMAL_SLOT_BYTES, "candidate: alignment exceeds the normal slot")
    slot = candidate + bytes(aligned - len(candidate))
    slot += b"\xff" * (NORMAL_SLOT_BYTES - len(slot))
    return slot, {
        **details,
        "payload_changed": candidate_payload != baseline_payload,
        "baseline_sha256": sha256(baseline_normal),
        "candidate_sha256": sha256(candidate),
        "slot_start": f"0x{NORMAL_START:x}",
        "slot_end": f"0x{NORMAL_SLOT_END:x}",
        "slot_bytes": NORMAL_SLOT_BYTES,
        "aligned_container_bytes": aligned,
    }


def sector_manifest(before: bytes, after: bytes) -> list[dict[str, Any]]:
    require(len(before) == len(after), "flash images have different sizes")
    require(len(before) % SECTOR_BYTES == 0, "flash image is not sector aligned")
    manifest = []
    for sector in range(len(before) // SECTOR_BYTES):
        start = sector * SECTOR_BYTES
        end = start + SECTOR_BYTES
        old = before[start:end]
        new = after[start:end]
        manifest.append(
            {
                "sector": sector,
                "range": f"0x{start:06x}..0x{end:06x}",
                "bank": sector // (BANK_BYTES // SECTOR_BYTES),
                "changed": old != new,
                "before_sha256": sha256(old),
                "after_sha256": sha256(new),
            }
        )
    return manifest


def protected_ranges(flash: bytes, normal_bytes: int, boot_bytes: int) -> dict[str, bytes]:
    recovery = reconstruct_recovery(flash[:FLASH_BYTES])
    return {
        "recovery_logical_container": recovery,
        "recovery_prefix": flash[
            RECOVERY_START : RECOVERY_START + RECOVERY_PREFIX_BYTES
        ],
        "recovery_continuation": flash[
            RECOVERY_CONTINUATION : RECOVERY_CONTINUATION
            + normal_bytes
            - RECOVERY_PREFIX_BYTES
        ],
        "boot": flash[BOOT_START : BOOT_START + boot_bytes],
        "oem0": flash[OEM_OFFSETS[0] : OEM_OFFSETS[0] + OEM_BYTES],
        "oem1": flash[OEM_OFFSETS[1] : OEM_OFFSETS[1] + OEM_BYTES],
        "bios": flash[FLASH_BYTES:FULL_FLASH_BYTES],
    }


def summarize_protected(before: bytes, after: bytes, normal_bytes: int, boot_bytes: int) -> dict[str, Any]:
    old = protected_ranges(before, normal_bytes, boot_bytes)
    new = protected_ranges(after, normal_bytes, boot_bytes)
    return {
        name: {
            "equal": old[name] == new[name],
            "bytes": len(old[name]),
            "before_sha256": sha256(old[name]),
            "after_sha256": sha256(new[name]),
        }
        for name in old
    }


def build_plan(
    bank_paths: list[Path],
    repeat_paths: list[Path],
    bios_path: Path,
    candidate_path: Path,
) -> dict[str, Any]:
    inspection = inspect_flash(bank_paths, repeat_paths)
    require(inspection["all_repeats_equal"] is True, "lower-bank repeat mismatch")
    require(
        tuple(bank["sha256"] for bank in inspection["banks"])
        == EXPECTED_BANK_SHA256,
        "lower-bank hashes do not match the two-pass Sony baseline",
    )
    require(
        inspection["lower_flash_sha256"] == EXPECTED_LOWER_FLASH_SHA256,
        "combined lower-flash hash does not match the Sony baseline",
    )
    require(
        inspection["normal_cms"]["sha256"] == EXPECTED_NORMAL_SHA256,
        "baseline normal CMS hash changed",
    )
    require(
        inspection["normal_cms"]["payload_sha256"]
        == EXPECTED_NORMAL_PAYLOAD_SHA256,
        "baseline normal CMS payload hash changed",
    )
    require(inspection["normal_recovery_equal"] is True, "recovery is not stock normal")
    require(
        inspection["normal_recovery_payload_equal"] is True,
        "recovery payload is not stock normal",
    )
    require(
        inspection["boot"]["sha256"] == EXPECTED_BOOT_SHA256,
        "boot envelope hash changed",
    )
    require(inspection["oem_copies_equal"] is True, "OEM copies differ")
    for oem in inspection["oem"]:
        require(oem["sha256"] == EXPECTED_OEM_SHA256, "OEM hash changed")
        require(
            oem["native_control_options_raw"] == "0x00000206",
            "OEM native-control options at 0x424 changed",
        )
        require(
            oem["native_47c_bit14_path_enabled_inferred"] is True,
            "OEM native 0x47c control path is no longer enabled",
        )
        require(oem["upgrade_policy_raw"] == "0x00000000", "OEM policy changed")
        require(
            oem["write_cycle_sha256"] == EXPECTED_WRITE_CYCLE_SHA256,
            "write-cycle recipe changed",
        )

    banks = [read_exact(path, BANK_BYTES, f"bank {index}") for index, path in enumerate(bank_paths)]
    lower = b"".join(banks)
    bios = read_exact(bios_path, BANK_BYTES, "BIOS bank")
    require(sha256(bios) == EXPECTED_BIOS_SHA256, "BIOS bank hash changed")
    before = lower + bios
    require(len(before) == FULL_FLASH_BYTES, "full baseline flash has the wrong size")

    normal_bytes = inspection["normal_cms"]["bytes"]
    baseline_normal = lower[NORMAL_START : NORMAL_START + normal_bytes]
    baseline_aligned = (normal_bytes + 3) & ~3
    baseline_padding = lower[
        NORMAL_START + normal_bytes : NORMAL_START + baseline_aligned
    ]
    baseline_tail = lower[NORMAL_START + baseline_aligned : NORMAL_SLOT_END]
    require(
        baseline_padding == bytes(len(baseline_padding)),
        "baseline normal CMS does not have the expected zero alignment padding",
    )
    require(
        baseline_tail == b"\xff" * len(baseline_tail),
        "baseline normal-CMS slot contains non-erased data after the container",
    )
    candidate = candidate_path.read_bytes()
    slot, candidate_details = candidate_slot(baseline_normal, candidate)
    after = before[:NORMAL_START] + slot + before[NORMAL_SLOT_END:]
    require(len(after) == FULL_FLASH_BYTES, "planned flash has the wrong size")

    manifest = sector_manifest(before, after)
    changed = [entry["sector"] for entry in manifest if entry["changed"]]
    disallowed = sorted(set(changed) - set(NORMAL_SECTORS))
    require(not disallowed, f"planned changes escape the normal-CMS sectors: {disallowed}")
    require(
        before[:NORMAL_START] == after[:NORMAL_START]
        and before[NORMAL_SLOT_END:] == after[NORMAL_SLOT_END:],
        "planned bytes escape the normal-CMS slot",
    )

    protected = summarize_protected(
        before, after, normal_bytes, inspection["boot"]["bytes"]
    )
    require(
        all(item["equal"] for item in protected.values()),
        "a protected range changed",
    )

    bank_manifest = []
    for bank in range(4):
        start = bank * BANK_BYTES
        end = start + BANK_BYTES
        bank_manifest.append(
            {
                "bank": bank,
                "before_sha256": sha256(before[start:end]),
                "after_sha256": sha256(after[start:end]),
                "changed": before[start:end] != after[start:end],
            }
        )

    return {
        "mode": "offline-plan-only",
        "hardware_writes_performed": 0,
        "hardware_write_authorized": False,
        "hardware_write_blockers": [
            "normal-to-recovery boot selection has not been demonstrated on this Sony",
            "native 0x47c bit 14 is statically identified, but live assertion/readback and fail-safe deassertion are not yet proved",
            "the live writer and post-program readback path do not exist yet",
        ],
        "baseline": {
            "lower_flash_sha256": sha256(lower),
            "bios_sha256": sha256(bios),
            "full_flash_sha256": sha256(before),
            "repeat_verified": True,
            "normal_recovery_equal": True,
            "oem_copies_equal": True,
        },
        "geometry": {
            "part": "Fujitsu MBM29F016A",
            "flash_bytes": FULL_FLASH_BYTES,
            "sector_bytes": SECTOR_BYTES,
            "sector_count": FULL_FLASH_BYTES // SECTOR_BYTES,
            "erase_program_allowlist": list(NORMAL_SECTORS),
            "normal_slot": f"0x{NORMAL_START:06x}..0x{NORMAL_SLOT_END:06x}",
        },
        "candidate": candidate_details,
        "changed_sectors": changed,
        "sectors": manifest,
        "banks": bank_manifest,
        "protected": protected,
        "rollback": {
            "source": "the retained two-pass stock captures",
            "allowed_sector_before_sha256": {
                str(entry["sector"]): entry["before_sha256"]
                for entry in manifest
                if entry["sector"] in NORMAL_SECTORS
            },
            "recovery_copy_remains_pristine": protected[
                "recovery_logical_container"
            ]["equal"],
        },
    }


def print_human(plan: dict[str, Any]) -> None:
    candidate = plan["candidate"]
    print(
        f"candidate: {candidate['candidate_sha256']} "
        f"container={candidate['bytes']} payload={candidate['payload_bytes']}"
    )
    print(
        "allow-list: "
        + ",".join(f"0x{sector:02x}" for sector in plan["geometry"]["erase_program_allowlist"])
    )
    changed = plan["changed_sectors"]
    print(
        "changed sectors: "
        + (", ".join(f"0x{sector:02x}" for sector in changed) if changed else "none")
    )
    print("protected ranges: exact")
    print("hardware write authorized: false")
    for blocker in plan["hardware_write_blockers"]:
        print(f"blocker: {blocker}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", nargs=3, type=Path, metavar="BANK")
    parser.add_argument(
        "--repeat",
        nargs=3,
        required=True,
        type=Path,
        metavar=("BANK0", "BANK1", "BANK2"),
    )
    parser.add_argument("--bios", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        plan = build_plan(args.bank, args.repeat, args.bios, args.candidate)
    except (FlashError, PlanError, OSError, struct.error, zlib.error) as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        print_human(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
