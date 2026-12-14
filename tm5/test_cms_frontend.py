#!/usr/bin/env python3

import os
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cms_frontend import analyze, baseline, regions
from cms_native_trace import ENTRY, MATCH, MISMATCH, execute, verify


class DirectoryTests(unittest.TestCase):
    @staticmethod
    def directory():
        flash = bytearray(0x80000)
        struct.pack_into("<I", flash, 0x7FFF4, 0x7FE00)
        struct.pack_into("<3I", flash, 0x7FE00, 0xA9876543, 12, 0xB4)
        offset = 0x7FE0C
        for kind, count in enumerate((2, 2, 1, 1, 1)):
            struct.pack_into("<4I", flash, offset, kind, 0, 0, count)
            offset += 16
            for bank in range(count):
                struct.pack_into("<IiI", flash, offset, 0x200, -0x1000, bank)
                offset += 12
        struct.pack_into("<I", flash, offset, 0xFFFFFFFF)
        return flash

    def test_bank_relative(self):
        self.assertEqual(regions(self.directory())[0]["spans"],
                         [["0x7f000", "0x7f200"], ["0xff000", "0xff200"]])

    def test_overflow(self):
        for p, value in ((0x7FE18, 0xFF), (0x7FE20, -8), (0x7FEB0, 0)):
            with self.subTest(offset=p):
                flash = self.directory()
                struct.pack_into("<i", flash, p, value)
                with self.assertRaises(ValueError):
                    regions(flash)


class NativeTests(unittest.TestCase):
    def test_truncated(self):
        with self.assertRaises((ValueError, struct.error)):
            execute(b"", bytes(8), 0, 8)

    def test_unknown(self):
        with self.assertRaisesRegex(ValueError, "unsupported ALU"):
            execute(struct.pack("<2I", 0xFFFFFFFF, 0xD4B00000), bytes(8), 0, 8)

    def test_loop_bound(self):
        # Compare the zero register with itself, then branch back to the compare.
        code = struct.pack("<4I", 0x170FBFFF, 0xD4B00000, 0xA8000000 | (ENTRY >> 3),
                           0xF4B00000)
        with self.assertRaisesRegex(ValueError, "instruction budget"):
            execute(code, bytes(8), 0, 8)


@unittest.skipUnless(os.environ.get("VAIO_CMS_EVIDENCE"), "requires local Sony evidence")
class SonyTests(unittest.TestCase):
    def test_maps(self):
        public = os.environ.get("VAIO_CMS_PUBLIC")
        data = analyze(Path(os.environ["VAIO_CMS_EVIDENCE"]),
                       Path(public) if public else None, True)
        self.assertEqual(data["normalized_descriptors_sha256"],
                         "b0b3503620fa63429c3b60f37269157fb1dd166cf09886113dea582b0469d6a3")
        for mode in data["modes"]:
            self.assertEqual(len(mode["opcodes"]), 512)
            self.assertEqual(len(mode["shared_branches"]), 16)
            self.assertEqual(len(mode["opcodes"]["ff"]["group"]), 8)
            self.assertEqual(mode["opcodes"]["0f a2"]["target"], "0xf7ce8")
        self.assertEqual(data["operation_names"][0x31], "CMIT")
        self.assertEqual(data["reason_names"][0x13], "DMA write")

    def test_real_leaf(self):
        traces = verify(baseline(Path(os.environ["VAIO_CMS_EVIDENCE"])))
        self.assertEqual([t["bundles"] for t in traces], [1573, 15133])
        for trace in traces:
            self.assertEqual(trace["exit"], hex(MATCH))
            self.assertEqual(trace["changed_input_exit"], hex(MISMATCH))


if __name__ == "__main__":
    unittest.main()
