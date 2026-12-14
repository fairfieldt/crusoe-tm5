#!/usr/bin/env python3
"""Inspect the three recovered TM5800 CMS flash banks without executing them."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

from cru_inspect import find_embedded_dsa


BANK_BYTES = 0x80000
FLASH_BYTES = 3 * BANK_BYTES
MAGIC = 0x795B6151

RECOVERY_START = 0x10000
RECOVERY_PREFIX_BYTES = 0x60000
RECOVERY_CONTINUATION = 0x80000
NORMAL_START = 0xC0000
BOOT_START = 0x7916C
OEM_OFFSETS = (0x7BE00, 0x7E200)
OEM_BYTES = 0x800
INIT_CYCLE_OFFSET = 0x220
INIT_CYCLE_RECORD_BYTES = 16
INIT_CYCLE_RECORDS = 32
WRITE_CYCLE_OFFSET = 0x43C
WRITE_CYCLE_BYTES = 296
WRITE_CYCLE_RECORD_BYTES = 12
WRITE_CYCLE_RECORDS = 24


class FlashError(ValueError):
    pass


def u16(data: bytes, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def c_string(data: bytes, offset: int, limit: int) -> str:
    end = data.find(b"\0", offset, offset + limit)
    if end < 0:
        end = offset + limit
    return data[offset:end].decode("ascii", "replace")


def decompress_envelope(envelope: bytes, label: str) -> tuple[bytes, dict[str, Any]]:
    if len(envelope) < 0x30 or u32(envelope, 0) != MAGIC:
        raise FlashError(f"{label}: missing Qa[y envelope magic")
    header_bytes = u32(envelope, 0x08)
    declared_total = u32(envelope, 0x0C)
    load_base = u32(envelope, 0x24)
    declared_payload = u32(envelope, 0x28)
    if declared_total > len(envelope):
        raise FlashError(f"{label}: declared envelope is truncated")
    if header_bytes >= declared_total:
        raise FlashError(f"{label}: invalid gzip offset")
    compressed_and_tail = envelope[header_bytes:declared_total]
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    payload = stream.decompress(compressed_and_tail) + stream.flush()
    if not stream.eof:
        raise FlashError(f"{label}: gzip member is truncated")
    consumed = len(compressed_and_tail) - len(stream.unused_data)
    if len(payload) != declared_payload:
        raise FlashError(
            f"{label}: decompressed {len(payload)} bytes, expected {declared_payload}"
        )
    version = c_string(envelope, 0x30, max(0, header_bytes - 0x30))
    return payload, {
        "bytes": declared_total,
        "sha256": sha256(envelope[:declared_total]),
        "header_bytes": header_bytes,
        "gzip_bytes": consumed,
        "trailing_bytes": declared_total - header_bytes - consumed,
        "load_base": f"0x{load_base:x}",
        "payload_bytes": len(payload),
        "payload_sha256": sha256(payload),
        "version": version,
    }


def envelope_at(flash: bytes, offset: int, label: str) -> tuple[bytes, bytes, dict[str, Any]]:
    if offset + 0x10 > len(flash):
        raise FlashError(f"{label}: envelope header is outside the captured flash")
    total = u32(flash, offset + 0x0C)
    envelope = flash[offset : offset + total]
    payload, details = decompress_envelope(envelope, label)
    details["flash_offset"] = f"0x{offset:x}"
    return envelope, payload, details


def reconstruct_recovery(flash: bytes) -> bytes:
    total = u32(flash, RECOVERY_START + 0x0C)
    if total <= RECOVERY_PREFIX_BYTES:
        raise FlashError("recovery: declared envelope does not cross the split")
    suffix_bytes = total - RECOVERY_PREFIX_BYTES
    suffix_end = RECOVERY_CONTINUATION + suffix_bytes
    if suffix_end > len(flash):
        raise FlashError("recovery: continuation is outside the captured flash")
    return (
        flash[RECOVERY_START : RECOVERY_START + RECOVERY_PREFIX_BYTES]
        + flash[RECOVERY_CONTINUATION:suffix_end]
    )


def summarize_key(payload: bytes, load_base: int) -> list[dict[str, Any]]:
    summaries = []
    for key in find_embedded_dsa(payload, load_base):
        summaries.append(
            {
                "key_sha256": key["key_sha256"],
                "name_offset": key["name_offset"],
                "descriptor_offset": key["descriptor_offset"],
                "p_bits": key["invariants"]["p_bits"],
                "q_bits": key["invariants"]["q_bits"],
                "invariants": {
                    name: value
                    for name, value in key["invariants"].items()
                    if not name.endswith("_bits")
                },
            }
        )
    return summaries


def selected_lanes(byte_enable: int) -> list[int]:
    return [lane for lane in range(4) if byte_enable & (1 << lane)]


def decode_init_cycles(data: bytes) -> dict[str, Any]:
    table_bytes = INIT_CYCLE_RECORD_BYTES * INIT_CYCLE_RECORDS
    table = data[INIT_CYCLE_OFFSET : INIT_CYCLE_OFFSET + table_bytes]
    if len(table) != table_bytes:
        raise FlashError("OEM init-cycle table is truncated")

    command_names = {
        0x03: "I/O write",
        0x0B: "PCI configuration write",
    }
    records = []
    for index in range(INIT_CYCLE_RECORDS):
        offset = index * INIT_CYCLE_RECORD_BYTES
        raw = table[offset : offset + INIT_CYCLE_RECORD_BYTES]
        if raw == bytes(INIT_CYCLE_RECORD_BYTES):
            continue
        reserved, address = struct.unpack_from("<II", raw)
        command, byte_enable, action, padding = struct.unpack_from("<BBBB", raw, 8)
        value = u32(raw, 12)
        lanes = selected_lanes(byte_enable)
        actions = []
        if action & 0x01:
            actions.append("initialization")
        if action & 0x02:
            actions.append("before-upgrade")
        if action & 0x04:
            actions.append("after-upgrade")
        record: dict[str, Any] = {
            "index": index,
            "table_offset": f"0x{offset:x}",
            "reserved": f"0x{reserved:08x}",
            "address": f"0x{address:08x}",
            "command": f"0x{command:02x}",
            "command_name": command_names.get(command, "unknown"),
            "byte_enable": f"0x{byte_enable:x}",
            "action_raw": f"0x{action:02x}",
            "actions": actions,
            "unknown_action_bits": f"0x{action & ~0x07:02x}",
            "padding": f"0x{padding:02x}",
            "data": f"0x{value:08x}",
            "selected_lanes": lanes,
            "selected_values": [
                f"0x{(value >> (8 * lane)) & 0xff:02x}" for lane in lanes
            ],
        }
        if command == 0x03:
            record["io_ports"] = [f"0x{address + lane:x}" for lane in lanes]
        elif command == 0x0B:
            idsel = address & ~0x7FF
            if idsel and idsel & (idsel - 1) == 0:
                record["pci_device"] = idsel.bit_length() - 1 - 11
            record["pci_function"] = (address >> 8) & 7
            register = address & 0xFC
            record["pci_registers"] = [
                f"0x{register + lane:02x}" for lane in lanes
            ]
        records.append(record)

    return {
        "offset": f"0x{INIT_CYCLE_OFFSET:x}",
        "record_bytes": INIT_CYCLE_RECORD_BYTES,
        "record_slots": INIT_CYCLE_RECORDS,
        "populated_records": len(records),
        "records": records,
    }


def decode_write_cycle(write_cycle: bytes) -> dict[str, Any]:
    if len(write_cycle) != WRITE_CYCLE_BYTES:
        raise FlashError("OEM write-cycle table has the wrong size")
    header, cycle_bitmap = struct.unpack_from("<II", write_cycle)
    counts = {
        "reset": header & 0xF,
        "erase": (header >> 4) & 0xF,
        "program": (header >> 8) & 0xF,
        "poll": (header >> 12) & 0xF,
    }
    executable = counts["reset"] + counts["erase"] + counts["program"]
    described = executable + counts["poll"]
    if described > WRITE_CYCLE_RECORDS:
        raise FlashError("OEM write-cycle header describes too many records")

    roles = (
        ["reset"] * counts["reset"]
        + ["erase"] * counts["erase"]
        + ["program"] * counts["program"]
        + ["poll"] * counts["poll"]
    )
    records = []
    for index in range(described):
        offset = 8 + index * WRITE_CYCLE_RECORD_BYTES
        word0, word1, word2 = struct.unpack_from("<III", write_cycle, offset)
        records.append(
            {
                "index": index,
                "role_inferred": roles[index],
                "table_offset": f"0x{offset:x}",
                "word0": f"0x{word0:08x}",
                "word1": f"0x{word1:08x}",
                "word2": f"0x{word2:08x}",
                "command_byte": f"0x{(word2 >> 16) & 0xff:02x}",
                "executable_bitmap_bit": bool(cycle_bitmap & (1 << index)),
            }
        )

    return {
        "header_raw": f"0x{header:08x}",
        "cycle_bitmap_raw": f"0x{cycle_bitmap:08x}",
        "counts_inferred": counts,
        "poll_algorithm_inferred": (header >> 20) & 0xF,
        "unclassified_header_bits": f"0x{header & 0xFF0F0000:08x}",
        "records": records,
    }


def inspect_oem(data: bytes, offset: int) -> dict[str, Any]:
    if len(data) != OEM_BYTES:
        raise FlashError("OEM table has the wrong size")
    if not data.startswith(b"OEM Conf Header\0"):
        raise FlashError(f"OEM table at {offset:#x} has no header")
    if data[0x7F0:] != b"OEM Conf Footer\0":
        raise FlashError(f"OEM table at {offset:#x} has no footer")
    policy = u32(data, 0x438)
    security = policy & 3
    security_names = {
        0: "secure",
        1: "hardware-dongle",
        2: "insecure",
        3: "invalid",
    }
    write_cycle = data[
        WRITE_CYCLE_OFFSET : WRITE_CYCLE_OFFSET + WRITE_CYCLE_BYTES
    ]
    native_control_options = u32(data, 0x424)
    return {
        "flash_offset": f"0x{offset:x}",
        "bytes": len(data),
        "sha256": sha256(data),
        "configured_bytes": u16(data, 0x10),
        "config_version": data[0x12],
        "processor": c_string(data, 0x1BE, 0x30),
        "name": c_string(data, 0x1EE, 0x20),
        "native_control_options_offset": "0x424",
        "native_control_options_raw": f"0x{native_control_options:08x}",
        "native_control_options_set_bits": [
            bit for bit in range(32) if native_control_options & (1 << bit)
        ],
        # Three independent native routines test mask 0x4 before accessing
        # location 0x47c and changing bit 0x4000.  Keep this explicitly
        # labelled as an inference until a live readback proves the signal.
        "native_47c_bit14_path_enabled_inferred": bool(
            native_control_options & 0x04
        ),
        "upgrade_oem_id0": f"0x{u32(data, 0x428):08x}",
        "upgrade_oem_id1": f"0x{u32(data, 0x42C):08x}",
        "upgrade_policy_raw": f"0x{policy:08x}",
        "global_write_security": security,
        "global_write_security_name": security_names[security],
        "policy_bit2": (policy >> 2) & 1,
        "compatibility_version": f"0x{u32(data, 0x614):x}",
        "write_cycle_offset": f"0x{WRITE_CYCLE_OFFSET:x}",
        "write_cycle_bytes": len(write_cycle),
        "write_cycle_sha256": sha256(write_cycle),
        "init_cycles": decode_init_cycles(data),
        "write_cycle": decode_write_cycle(write_cycle),
    }


def read_bank(path: Path) -> bytes:
    data = path.read_bytes()
    if len(data) != BANK_BYTES:
        raise FlashError(f"{path}: expected {BANK_BYTES} bytes, found {len(data)}")
    return data


def inspect_flash(
    paths: list[Path], repeat_paths: list[Path] | None
) -> dict[str, Any]:
    banks = [read_bank(path) for path in paths]
    repeats = [read_bank(path) for path in repeat_paths] if repeat_paths else None
    bank_results = []
    for index, (path, data) in enumerate(zip(paths, banks, strict=True)):
        result = {
            "bank": index,
            "path": str(path),
            "bytes": len(data),
            "sha256": sha256(data),
        }
        if repeats is not None and repeat_paths is not None:
            result["repeat_path"] = str(repeat_paths[index])
            result["repeat_sha256"] = sha256(repeats[index])
            result["repeats_equal"] = data == repeats[index]
        bank_results.append(result)
    flash = b"".join(banks)
    if len(flash) != FLASH_BYTES:
        raise FlashError("combined lower flash has the wrong size")

    normal, normal_payload, normal_details = envelope_at(
        flash, NORMAL_START, "normal CMS"
    )
    recovery = reconstruct_recovery(flash)
    recovery_payload, recovery_details = decompress_envelope(recovery, "recovery CMS")
    recovery_details.update(
        {
            "flash_prefix": "0x10000..0x70000",
            "flash_continuation": (
                f"0x80000..0x{RECOVERY_CONTINUATION + len(recovery) - RECOVERY_PREFIX_BYTES:x}"
            ),
        }
    )
    boot, boot_payload, boot_details = envelope_at(flash, BOOT_START, "boot")

    oem_data = [flash[offset : offset + OEM_BYTES] for offset in OEM_OFFSETS]
    oem = [inspect_oem(data, offset) for data, offset in zip(oem_data, OEM_OFFSETS)]
    load_base = u32(normal, 0x24)
    return {
        "banks": bank_results,
        "all_repeats_equal": (
            all(result.get("repeats_equal", False) for result in bank_results)
            if repeats is not None
            else None
        ),
        "lower_flash_bytes": len(flash),
        "lower_flash_sha256": sha256(flash),
        "normal_cms": normal_details,
        "recovery_cms": recovery_details,
        "normal_recovery_equal": normal == recovery,
        "normal_recovery_payload_equal": normal_payload == recovery_payload,
        "boot": boot_details,
        "boot_payload_sha256": sha256(boot_payload),
        "oem": oem,
        "oem_copies_equal": oem_data[0] == oem_data[1],
        "write_cycle_matches_mailbox_sha256": (
            oem[0]["write_cycle_sha256"]
            == "a4705f7f8e0308a3868c995631475ec7eb780a155f8c83f2780a968976082584"
        ),
        "embedded_dsa": summarize_key(normal_payload, load_base),
    }


def print_human(result: dict[str, Any]) -> None:
    for bank in result["banks"]:
        repeat = ""
        if "repeats_equal" in bank:
            repeat = f" repeat-equal={str(bank['repeats_equal']).lower()}"
        print(f"bank {bank['bank']}: {bank['sha256']}{repeat}")
    print(
        f"lower flash: {result['lower_flash_bytes']} bytes "
        f"sha256={result['lower_flash_sha256']}"
    )
    normal = result["normal_cms"]
    print(
        f"normal CMS: {normal['bytes']} bytes payload={normal['payload_bytes']} "
        f"sha256={normal['sha256']}"
    )
    recovery = result["recovery_cms"]
    print(
        f"recovery CMS: {recovery['bytes']} bytes "
        f"equal-normal={str(result['normal_recovery_equal']).lower()}"
    )
    print(
        f"boot: {result['boot']['bytes']} bytes "
        f"payload-sha256={result['boot_payload_sha256']}"
    )
    first_oem = result["oem"][0]
    print(
        "OEM: "
        f"copies-equal={str(result['oem_copies_equal']).lower()} "
        f"version={first_oem['config_version']} name={first_oem['name']} "
        f"id0={first_oem['upgrade_oem_id0']} "
        f"compat={first_oem['compatibility_version']} "
        f"security={first_oem['global_write_security_name']}"
    )
    for key in result["embedded_dsa"]:
        print(f"embedded DSA: {key['key_sha256']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", nargs=3, type=Path, metavar="BANK")
    parser.add_argument(
        "--repeat", nargs=3, type=Path, metavar=("BANK0", "BANK1", "BANK2")
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = inspect_flash(args.bank, args.repeat)
    except (FlashError, OSError, struct.error, zlib.error) as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_human(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
