#!/usr/bin/env python3
"""Unit tests for tm5/cms_extract_isa.py."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cms_extract_isa as cei  # noqa: E402
import cms_mod_loader as cml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TM5_OPCODES_CSV = REPO_ROOT / "docs" / "TM5-opcodes.csv"
EMBEDDED_CSV = REPO_ROOT / "docs" / "TM5-cms-embedded-isa.csv"


class TestCmsExtractIsa(unittest.TestCase):
    def test_decode_index_mapping_spot_checks(self) -> None:
        self.assertEqual(cei.decode_index_info(1), ("ALU", "ALU1", 0x008))
        self.assertEqual(cei.decode_index_info(32), ("ALU", "ALU1", 0x100))
        self.assertEqual(cei.decode_index_info(106), ("FPU", "ALU1/FPU", 0x350))
        self.assertEqual(cei.decode_index_info(164), ("SYS", "ALU1/SYS", 0x520))
        self.assertEqual(cei.decode_index_info(392), ("LSU", "LSU_LD", 0x040))
        self.assertEqual(cei.decode_index_info(456), ("LSU", "LSU_ST", 0x044))
        self.assertEqual(cei.decode_index_info(560), ("ALU", "ALU0", 0x180))
        self.assertEqual(cei.decode_index_info(592), ("BR", "BRU", 0xA0))

    def test_committed_embedded_csv_schema_and_key_opcodes(self) -> None:
        if not EMBEDDED_CSV.exists():
            self.skipTest(f"{EMBEDDED_CSV} not present")
        with EMBEDDED_CSV.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), cei.OPCODE_COUNT)
        by_mnem = {r["mnemonic"]: r for r in rows}
        self.assertEqual(by_mnem["ADD"]["hw_opcode"], "0x100")
        self.assertEqual(by_mnem["ADD"]["slots"], "ALU1+ALU0")
        self.assertEqual(by_mnem["ADDI"]["hw_opcode"], "0x180")
        self.assertEqual(by_mnem["ADDI"]["slots"], "ALU0")
        self.assertEqual(by_mnem["FMOVF"]["hw_opcode"], "0x350")
        self.assertEqual(by_mnem["RDFPSEL"]["hw_opcode"], "0x520")
        self.assertEqual(by_mnem["LD"]["hw_opcode"], "0x040")
        self.assertEqual(by_mnem["ST"]["hw_opcode"], "0x044")
        self.assertEqual(by_mnem["XLATECHKI"]["hw_opcode"], "0x020")
        self.assertEqual(by_mnem["TRIADD1"]["hw_opcode"], "0x008")
        self.assertEqual(by_mnem["BR"]["hw_opcode"], "0xA0")

    def test_extract_from_cms_matches_committed_csv(self) -> None:
        if not cml.DEFAULT_EVIDENCE_DIR.exists():
            self.skipTest(f"VAIO_CMS_EVIDENCE directory not found at {cml.DEFAULT_EVIDENCE_DIR}")
        payload = cei.load_cms_payload(evidence_dir=cml.DEFAULT_EVIDENCE_DIR)
        xref = cei.load_crossref_csv(TM5_OPCODES_CSV) if TM5_OPCODES_CSV.exists() else None
        entries = cei.extract_opcodes(payload, crossref=xref)
        self.assertEqual(len(entries), 249)
        regs, conds = cei.extract_registers_and_conds(payload)
        reg_names = {n for _, n in regs}
        self.assertIn("%acpc", reg_names)
        self.assertIn("%aeflags", reg_names)
        self.assertIn("%selector0", reg_names)
        cond_names = {n for _, n in conds}
        self.assertIn("#feq", cond_names)
        if EMBEDDED_CSV.exists():
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "out.csv"
                cei.write_csv(entries, out)
                self.assertEqual(out.read_text(encoding="utf-8"), EMBEDDED_CSV.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
