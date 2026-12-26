#!/usr/bin/env python3
"""Hardware TLB for the 68040 JIT (m68k040_hwtlb.py): in every JIT build and in no other; the silicon audit; the L2
is written back before the first IRAM patch turns the I-cache off (quirk 3.3); the emulator the tests run on has the
HW TLB model (an error, not a skip, if it does not).

The handlers themselves run in the JIT tests (test_m68k040_jit), whose memory routines go through the TLB."""

import os
import struct
import unittest
from unittest import mock

import m68k040_hwtlb
from m68k040_stage2 import FLAT_CFG_MAGIC, M040_CODE_BASE, build_m68k040_binary
from m68k_stage2_bus import R_TMP, R_TMP2
from m68k_stage2_cms import build_m68k_stage2_binary, build_mac_config
from test_m68k_stage2_cms import (
    DEFAULT_QEMU,
    HWTLB_IMAGE_MARK,
    build_m68k_boot_disk,
    ensure_vaio_mbr_snapshot,
    qemu_has_hwtlb_model,
    run_m68k_on_tm5,
)
from tm5_jit_common import IRAM_DUMMY_W1

STOP_PROGRAM = struct.pack(">II", 0x8000, 0x400).ljust(0x400, b"\0") + bytes.fromhex("4e722700")   # stop #$2700


class HwTlbBuild(unittest.TestCase):
    def test_jit_builds_only(self) -> None:
        raw, syms = build_m68k040_binary(jit=True)
        self.assertIn("hwt_init", syms)
        self.assertIn("hwt_vec1", syms)
        self.assertIn(HWTLB_IMAGE_MARK, raw)
        raw, syms = build_m68k040_binary(jit=False)
        self.assertNotIn("hwt_init", syms)
        self.assertNotIn(HWTLB_IMAGE_MARK, raw)

    def test_quadra_jit_build_passes_silicon_audit(self) -> None:
        from quadra_stage2_platform import build_quadra_stage2_binary
        from test_vaio_real_silicon_audit import audit_tm5_blob

        with mock.patch.dict(os.environ, M68K040_JIT="1"):
            raw, syms = build_quadra_stage2_binary()
        self.assertIn("hwt_vec1", syms)
        audit_tm5_blob("quadra-jit-hwtlb", bytes(raw) + bytes(-len(raw) & 7))

    def test_only_the_patch_line_turns_the_icache_off(self) -> None:
        raw, syms = build_m68k040_binary(jit=True)
        m68k040_hwtlb.check_icache_off(raw, syms, M040_CODE_BASE)
        line = syms["hwt_patch_slot"] - M040_CODE_BASE
        spare = syms["hwt_init"] - M040_CODE_BASE
        call = struct.pack("<I", 0x82000000 | syms["hwt_patch_slot"] >> 3)
        for what, off, new in (("unlock elsewhere", spare + 4, raw[line + 4:line + 8]),
                               ("IRAM write elsewhere", spare, struct.pack("<I", 0x4E803303)),
                               ("call before the sweep", spare, call),
                               ("relock removed", line + 44, raw[line + 28:line + 32])):
            bad = raw[:off] + new + raw[off + 4:]
            with self.subTest(what), self.assertRaises(ValueError):
                m68k040_hwtlb.check_icache_off(bad, syms, M040_CODE_BASE)

    def test_no_register_is_saved_in_an_iram_slot(self) -> None:
        """A DMA trap that interrupts an entry can lose the slot's own LSU atom (quirk 3.8): every slot that leads to our
        handlers does stock's dummy load, and the handlers begin with both saves."""
        raw, syms = build_m68k040_binary(jit=True)
        lo, hi = (syms[k] - M040_CODE_BASE for k in ("hwt_init", "hwti_end"))
        init = struct.unpack(f"<{(hi - lo) // 4}I", raw[lo:hi])
        self.assertEqual(init.count(IRAM_DUMMY_W1), 5)
        self.assertEqual([hex(w) for w in init if w & 0xFFFFC0FF == 0x247340C1], [])
        for name in ("hwt_vec1", "hwt_v080", "hwt_v090", "hwt_v0a0", "hwt_v0b0"):
            at = syms[name] - M040_CODE_BASE
            first = [w1 & 0x1FFFFFFF for _w0, w1 in struct.iter_unpack("<II", raw[at:at + 16])]
            self.assertEqual(first, [0x47 << 20 | 13 << 14 | R_TMP << 8 | 0xC1, 0x47 << 20 | 13 << 14 | R_TMP2 << 8 | 0xC2], name)

    def run_flat(self, raw: bytes) -> tuple[str, str]:
        cfg = build_mac_config(mode=0, flags=0, max_insns=1000, vbl_every=1000, init_pc=0, init_sp=0)
        cfg += struct.pack("<16I", FLAT_CFG_MAGIC, 4 << 20, *([0] * 14))
        disk = build_m68k_boot_disk(stage2_code=raw, config_bytes=cfg, guest_ram_init=STOP_PROGRAM)
        snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
        res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=snap, timeout_s=60, stop_marker=b"M68K:END")
        return str(res["serial"]), str(res["stderr"])

    def test_code_is_written_back_before_the_icache_is_off(self) -> None:
        """The emulator stops at code that runs with the I-cache off while it may be dirty in the L2 (as on the VAIO,
        where stale DRAM ran): not with the sweep, always without it or with one too short."""
        serial, err = self.run_flat(build_m68k040_binary(jit=True)[0])
        self.assertIn("M68K:END", serial)
        self.assertNotIn("icache-off-stale-code", err)
        lo, _hi = m68k040_hwtlb.L2_SWEEP
        for size in (64, 1 << 20):
            with self.subTest(sweep=size), mock.patch.object(m68k040_hwtlb, "L2_SWEEP", (lo, lo + size)):
                serial, err = self.run_flat(build_m68k040_binary(jit=True)[0])
                self.assertNotIn("M68K:END", serial)
                self.assertIn("icache-off-stale-code", err)

    def test_emulator_has_model(self) -> None:
        self.assertTrue(qemu_has_hwtlb_model(DEFAULT_QEMU),
                        f"{DEFAULT_QEMU}: no TM5800 HW TLB model; set $QEMU_TM5 (qemu branch tm5-hwtlb-model)")


if __name__ == "__main__":
    unittest.main()
