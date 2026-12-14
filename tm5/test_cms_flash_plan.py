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
)
from cms_flash_inspect import (
    INIT_CYCLE_OFFSET,
    OEM_BYTES,
    WRITE_CYCLE_BYTES,
    FlashError,
    decode_init_cycles,
    decode_write_cycle,
    inspect_oem,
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
