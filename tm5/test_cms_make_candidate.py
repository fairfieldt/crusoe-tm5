#!/usr/bin/env python3

import gzip
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cms_make_candidate import CandidateError, VERSION_OFFSET, make_banner_candidate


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
    header[VERSION_OFFSET : VERSION_OFFSET + len(encoded)] = encoded
    compressed = gzip.compress(payload, mtime=0)
    struct.pack_into("<I", header, 0x0C, len(header) + len(compressed))
    return bytes(header) + compressed


class BannerCandidateTests(unittest.TestCase):
    def test_changes_only_version_field(self) -> None:
        baseline = envelope(b"payload" * 100, "stock")
        candidate, details = make_banner_candidate(baseline, "dross trial")
        self.assertEqual(candidate[:VERSION_OFFSET], baseline[:VERSION_OFFSET])
        self.assertEqual(candidate[0x70:], baseline[0x70:])
        self.assertEqual(len(candidate), len(baseline))
        self.assertTrue(details["payload_unchanged"])
        self.assertEqual(details["new_version"], "dross trial")

    def test_rejects_same_banner(self) -> None:
        baseline = envelope(b"payload", "stock")
        with self.assertRaisesRegex(CandidateError, "byte-identical"):
            make_banner_candidate(baseline, "stock")

    def test_rejects_long_banner(self) -> None:
        baseline = envelope(b"payload")
        with self.assertRaisesRegex(CandidateError, "fit with a NUL"):
            make_banner_candidate(baseline, "x" * (0x70 - VERSION_OFFSET))

    def test_rejects_non_ascii_banner(self) -> None:
        baseline = envelope(b"payload")
        with self.assertRaisesRegex(CandidateError, "ASCII"):
            make_banner_candidate(baseline, "tríal")


if __name__ == "__main__":
    unittest.main()
