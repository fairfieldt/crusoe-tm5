#!/usr/bin/env python3

import gzip
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cms_flash_plan import (
    NORMAL_SLOT_BYTES,
    PlanError,
    candidate_slot,
    sector_manifest,
    validate_protection_report,
)
from cms_flash_inspect import (
    INIT_CYCLE_OFFSET,
    OEM_BYTES,
    WRITE_CYCLE_BYTES,
    FlashError,
    decode_init_cycles,
    decode_write_cycle,
    inspect_oem,
    sha256,
)


def envelope(payload: bytes, version: str = "stock") -> bytes:
    header = bytearray(0x70)
    struct.pack_into("<I", header, 0x00, 0x795B6151)
    struct.pack_into("<I", header, 0x08, len(header))
    struct.pack_into("<I", header, 0x10, 0x0D)
    struct.pack_into("<I", header, 0x14, 0x43CF0A63)
    struct.pack_into("<I", header, 0x18, 0x04030009)
    struct.pack_into("<I", header, 0x1C, 0xC5)
    struct.pack_into("<I", header, 0x24, 0x8E000)
    struct.pack_into("<I", header, 0x28, len(payload))
    struct.pack_into("<I", header, 0x2C, 0x8E010)
    encoded = version.encode("ascii")
    header[0x30 : 0x30 + len(encoded)] = encoded
    compressed = gzip.compress(payload, mtime=0)
    struct.pack_into("<I", header, 0x0C, len(header) + len(compressed))
    return bytes(header) + compressed


def protection_report() -> bytes:
    fields = {
        "transmeta_romctl": "1",
        "operation": "protect-status",
        "flash_commands": "autoselect-read-reset-only",
        "rom_window_writes_nominal": "24",
        "erase_commands": "0",
        "program_commands": "0",
        "restore_value": "0x06",
        "host_vendor": "0x1279",
        "host_device": "0x0395",
        "isa_vendor": "0x10b9",
        "isa_device": "0x1533",
        "a1_initial": "06,06,06,06",
        "identity_expected": "1",
        "initial_exact": "1",
        "isa_47_readbacks": "47,47,47,47",
        "isa_identity_expected": "1",
        "flash_write_decode_exact": "1",
        "protection_repeats_equal": "1",
        "normal_groups_3_4_unprotected": "1",
        "flash_command_writes": "24",
        "protection_probe_supported": "1",
        "a1_final": "06,06,06,06",
        "pci_config_data_writes": "12",
        "final_safe": "1",
        "confirmed": "1",
    }
    selected = {0: "00,00,00,00", 1: "02,02,02,02", 2: "04,04,04,04"}
    writes = {0: "0xc0", 1: "0x02", 2: "0x04"}
    for run in (1, 2):
        for bank in range(3):
            prefix = f"protect_run{run}_bank{bank}"
            fields[f"{prefix}_write"] = writes[bank]
            fields[f"a1_{prefix}_selected"] = selected[bank]
            fields[f"{prefix}_manufacturer"] = "0x04"
            fields[f"{prefix}_device"] = "0xad"
            fields[f"{prefix}_array_restored"] = "1"
            fields[f"a1_{prefix}_after_explicit_06"] = "06,06,06,06"
            fields[f"{prefix}_after_explicit_06_register_exact"] = "1"
            fields[f"{prefix}_after_explicit_06_bios_exact"] = "1"
            for group in (bank * 2, bank * 2 + 1):
                fields[f"{prefix}_group{group}_status"] = "0x00"
    for group in range(6):
        fields[f"flash_group{group}_protected"] = "0"
    return ("\n".join(f"{key}={value}" for key, value in fields.items()) + "\n").encode()


class CandidateSlotTests(unittest.TestCase):
    def test_header_banner_may_change_without_payload_change(self) -> None:
        baseline = envelope(b"payload" * 31, "stock")
        candidate = envelope(b"payload" * 31, "trial")
        slot, details = candidate_slot(baseline, candidate)
        self.assertEqual(len(slot), NORMAL_SLOT_BYTES)
        self.assertFalse(details["payload_changed"])
        self.assertEqual(slot[: len(candidate)], candidate)
        aligned = (len(candidate) + 3) & ~3
        self.assertEqual(
            slot[len(candidate) : aligned], b"\0" * ((-len(candidate)) & 3)
        )
        self.assertEqual(
            slot[aligned:], b"\xff" * (NORMAL_SLOT_BYTES - aligned)
        )

    def test_payload_may_change_but_not_its_size(self) -> None:
        baseline = envelope(b"a" * 256)
        candidate = envelope(b"b" * 256)
        _, details = candidate_slot(baseline, candidate)
        self.assertTrue(details["payload_changed"])

    def test_fixed_header_change_is_rejected(self) -> None:
        baseline = envelope(b"a" * 256)
        candidate = bytearray(envelope(b"b" * 256))
        struct.pack_into("<I", candidate, 0x24, 0x90000)
        with self.assertRaisesRegex(PlanError, "fixed load"):
            candidate_slot(baseline, bytes(candidate))

    def test_payload_size_change_is_rejected(self) -> None:
        baseline = envelope(b"a" * 256)
        candidate = envelope(b"b" * 257)
        with self.assertRaisesRegex(PlanError, "payload size"):
            candidate_slot(baseline, candidate)


class SectorManifestTests(unittest.TestCase):
    def test_reports_exact_changed_sector(self) -> None:
        before = bytes(0x30000)
        after = bytearray(before)
        after[0x10001] = 1
        manifest = sector_manifest(before, bytes(after))
        self.assertEqual(
            [entry["sector"] for entry in manifest if entry["changed"]], [1]
        )


class ProtectionReportTests(unittest.TestCase):
    def test_accepts_two_exact_safe_runs(self) -> None:
        report = protection_report()
        result = validate_protection_report(report, sha256(report))
        self.assertTrue(result["normal_groups_unprotected"])
        self.assertEqual(result["protection_groups"], [False] * 6)
        self.assertEqual(result["erase_commands"], 0)
        self.assertEqual(result["program_commands"], 0)

    def test_rejects_a_protected_normal_group(self) -> None:
        report = protection_report().replace(
            b"flash_group3_protected=0", b"flash_group3_protected=1"
        )
        with self.assertRaisesRegex(PlanError, "flash_group3_protected"):
            validate_protection_report(report, sha256(report))

    def test_rejects_a_nonexact_restore(self) -> None:
        report = protection_report().replace(
            b"protect_run2_bank2_after_explicit_06_bios_exact=1",
            b"protect_run2_bank2_after_explicit_06_bios_exact=0",
        )
        with self.assertRaisesRegex(PlanError, "bios_exact"):
            validate_protection_report(report, sha256(report))


class OemCycleDecoderTests(unittest.TestCase):
    def test_decodes_native_control_options_as_bitmask(self) -> None:
        oem = bytearray(OEM_BYTES)
        oem[:16] = b"OEM Conf Header\0"
        oem[0x7F0:] = b"OEM Conf Footer\0"
        struct.pack_into("<I", oem, 0x424, 0x00000206)

        decoded = inspect_oem(bytes(oem), 0x7BE00)
        self.assertEqual(decoded["native_control_options_offset"], "0x424")
        self.assertEqual(decoded["native_control_options_raw"], "0x00000206")
        self.assertEqual(decoded["native_control_options_set_bits"], [1, 2, 9])
        self.assertTrue(decoded["native_47c_bit14_path_enabled_inferred"])

    def test_decodes_init_actions_and_pci_byte_lane(self) -> None:
        oem = bytearray(OEM_BYTES)
        struct.pack_into(
            "<IIBBBBI",
            oem,
            INIT_CYCLE_OFFSET,
            0,
            0x00040044,
            0x0B,
            0x08,
            0x01,
            0,
            0x06000000,
        )
        struct.pack_into(
            "<IIBBBBI",
            oem,
            INIT_CYCLE_OFFSET + 16,
            0,
            0x80,
            0x03,
            0x01,
            0x06,
            0,
            0xDD,
        )

        decoded = decode_init_cycles(bytes(oem))
        self.assertEqual(decoded["populated_records"], 2)
        pci, io = decoded["records"]
        self.assertEqual(pci["pci_device"], 7)
        self.assertEqual(pci["pci_registers"], ["0x47"])
        self.assertEqual(pci["selected_values"], ["0x06"])
        self.assertEqual(pci["actions"], ["initialization"])
        self.assertEqual(io["io_ports"], ["0x80"])
        self.assertEqual(io["actions"], ["before-upgrade", "after-upgrade"])

    def test_decodes_sony_write_cycle_shape(self) -> None:
        table = bytearray(WRITE_CYCLE_BYTES)
        struct.pack_into("<II", table, 0, 0x00501461, 0x7FF)
        records = [
            (0xFFFFF000, 0xAAA, 0x00F00000),
            (0xFFFFF000, 0xAAA, 0x00AA0000),
            (0xFFFFF000, 0x555, 0x00550000),
            (0xFFFFF000, 0xAAA, 0x00800000),
            (0xFFFFF000, 0xAAA, 0x00AA0000),
            (0xFFFFF000, 0x555, 0x00550000),
            (0xFFFFF000, 0, 0x00300000),
            (0xFFFFF000, 0xAAA, 0x00AA0000),
            (0xFFFFF000, 0x555, 0x00550000),
            (0xFFFFF000, 0xAAA, 0x00A00000),
            (0xFFFFFFFF, 0, 0x000000FF),
            (0xFFFFFFFF, 0, 0x00200080),
        ]
        for index, record in enumerate(records):
            struct.pack_into("<III", table, 8 + index * 12, *record)

        decoded = decode_write_cycle(bytes(table))
        self.assertEqual(
            decoded["counts_inferred"],
            {"reset": 1, "erase": 6, "program": 4, "poll": 1},
        )
        self.assertEqual(decoded["poll_algorithm_inferred"], 5)
        self.assertEqual(
            [entry["command_byte"] for entry in decoded["records"][:10]],
            ["0xf0", "0xaa", "0x55", "0x80", "0xaa", "0x55", "0x30", "0xaa", "0x55", "0xa0"],
        )
        self.assertTrue(all(entry["executable_bitmap_bit"] for entry in decoded["records"][:11]))
        self.assertFalse(decoded["records"][11]["executable_bitmap_bit"])

    def test_rejects_wrong_write_cycle_size(self) -> None:
        with self.assertRaisesRegex(FlashError, "wrong size"):
            decode_write_cycle(bytes(WRITE_CYCLE_BYTES - 1))


if __name__ == "__main__":
    unittest.main()
