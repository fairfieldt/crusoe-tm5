#!/usr/bin/env python3
"""ROM-free q800 Dross direct boot: host layout, loader compression, bootinfo, offline boot.

Covers the runtime-side prerequisite added for booting an external 68040 Dross kernel.elf +
boot.bundle on the VAIO through the existing netboot loader:
  - 64 MiB guest RAM at 0x01000000 and a disjoint DRAM map below VAIO ACPI (ROM/VRAM/shadow,
    relocated 24 MiB loader ELF at 0x05000000, Stage-2 package slot at 0x06900000);
  - QEMU-q800-compatible bootinfo records, reset PC vector and page-aligned initrd placement;
  - zlib payload compression in the Python builder and the C `vaio_inflate.h` decoder used by the
    x86 loader (compiled and exercised on the host);
  - JIT page-table geometry covering the 64 MiB guest at host PA 0x01000000..0x05000000;
  - an offline ROM-free run on qemu-system-tm5 (small synthetic kernel +, when available, the
    managed Dross q800 image).
"""

from __future__ import annotations

import os
import random
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
import zlib
from pathlib import Path

import quadra_stage2_common as qc
import vaio_quadra_boot as vqb

HERE = Path(__file__).resolve().parent
DEFAULT_Q800_IMAGE = Path("/Users/fairfieldt/.local/state/dross/build/builds/q800/latest")


def m68k_elf(segments: list[tuple[int, bytes, int]], *, entry: int = 0x10000) -> bytes:
    phoff, phentsize = 52, 32
    ehdr = bytearray(52)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4], ehdr[5], ehdr[6] = 1, 2, 1          # ELF32, MSB, version
    struct.pack_into(">HHIIIIIHHHHHH", ehdr, 16,
                     2, 4, 1, entry, phoff, 0, 0, 52, phentsize, len(segments), len(segments), 0, 0)
    data_off = phoff + phentsize * len(segments)
    phdrs = bytearray()
    blob = bytearray()
    for paddr, data, memsz in segments:
        phdrs += struct.pack(">8I", 1, data_off + len(blob), paddr, paddr, len(data), memsz, 5, 0x1000)
        blob += data
    return bytes(ehdr) + bytes(phdrs) + bytes(blob)


def tiny_kernel_bytes(message: bytes = b"Q800-OK\r\n") -> bytes:
    """68040 code: write `message` bytes to ESCC A data (0x5000C026), then spin."""
    code = bytearray()
    for b in message:
        code += bytes([0x10, 0x3C, 0x00, b])          # move.b #b,%d0
        code += bytes([0x13, 0xC0, 0x50, 0x00, 0xC0, 0x26])  # move.b %d0,($5000C026).l
    code += bytes([0x60, 0xFE])                        # bra.s .-0 (stay here)
    return bytes(code)


class Q800BootImage(unittest.TestCase):
    def _info(self, **kw):
        code = tiny_kernel_bytes()
        elf = m68k_elf([(0x10000, code, len(code) + 0x800)], entry=0x10000)
        bundle = b"DROSSRV1" + bytes(4088) + bytes(range(256)) * 8
        return vqb.build_q800_boot_image(elf, bundle, **kw)

    def test_bootinfo_records_and_vectors(self) -> None:
        info = self._info()
        ram_size = qc.Q_GUEST_RAM_MAX
        self.assertEqual(info["ram_size"], 64 << 20)
        self.assertEqual(info["entry"], 0x10000)
        self.assertEqual(info["records_guest_pa"] & 1, 0)
        image = bytes(info["kernel_image"])
        self.assertEqual(struct.unpack_from(">I", image, 4)[0], 0x10000)
        self.assertEqual(struct.unpack_from(">I", image, 0)[0], 0)
        records = image[info["records_guest_pa"]:info["records_guest_pa"] + info["records_len"]]
        self.assertEqual(records, info["records"])
        tags = {}
        p = 0
        while p + 4 <= len(records):
            tag, size = struct.unpack_from(">HH", records, p)
            self.assertGreaterEqual(size, 4)
            self.assertEqual(size & 1, 0)
            if tag == 0:
                tags[0] = ()
                p += size
                break
            vals = struct.unpack_from(f">{ (size - 4) // 4 }I", records, p + 4)
            tags[tag] = vals
            p += size
        self.assertEqual(p, len(records))
        # Dross quadra_boot() required tags
        self.assertEqual(tags[1], (3,))       # BI_MACHTYPE = MACH_MAC
        self.assertEqual(tags[2], (4,))       # BI_CPUTYPE = CPU_68040
        self.assertEqual(tags[3], (4,))       # BI_FPUTYPE = FPU_68040
        self.assertEqual(tags[4], (4,))       # BI_MMUTYPE = MMU_68040
        self.assertEqual(tags[0x8000], (35,)) # MAC_MODEL_Q800
        self.assertEqual(tags[0x8006], (0x5000C020,))
        self.assertEqual(tags[5], (0, ram_size))
        expected_initrd = (ram_size - info["bundle_len"]) & ~0xFFF
        self.assertEqual(info["initrd_guest_pa"], expected_initrd)
        self.assertEqual(tags[6], (expected_initrd, info["bundle_len"]))
        self.assertGreaterEqual(info["initrd_guest_pa"], info["records_guest_pa"] + 0x1000)
        self.assertEqual(info["image_end"], (info["records_guest_pa"] + 0x1000 + 0xFFF) & ~0xFFF)
        self.assertLessEqual(info["image_end"], info["initrd_guest_pa"])

    def test_dense_image_and_compression(self) -> None:
        info = self._info()
        dense = vqb.q800_dense_ram_image(info)
        self.assertEqual(len(dense), qc.Q_GUEST_RAM_MAX)
        self.assertEqual(dense[:len(info["kernel_image"])], info["kernel_image"])
        b = info["initrd_guest_pa"]
        self.assertEqual(dense[b:b + info["bundle_len"]], info["bundle"])
        comp = vqb.compress_q800_payloads(info)
        self.assertEqual(zlib.decompress(comp["kernel_z"]), info["kernel_image"])
        self.assertEqual(zlib.decompress(comp["bundle_z"]), info["bundle"])
        self.assertLess(len(comp["kernel_z"]), len(info["kernel_image"]))

    def test_rejects_overlap_and_bad_bundle(self) -> None:
        elf = m68k_elf([(0x10000, tiny_kernel_bytes(), 0x1000)], entry=0x10000)
        with self.assertRaisesRegex(ValueError, "empty"):
            vqb.build_q800_boot_image(elf, b"")
        with self.assertRaisesRegex(ValueError, "exceeds guest RAM"):
            vqb.build_q800_boot_image(elf, b"x" * 0x13000, ram_size=0x12000)
        with self.assertRaisesRegex(ValueError, "overlaps kernel/bootinfo"):
            vqb.build_q800_boot_image(elf, b"x" * 0x1000, ram_size=0x12000)
        with self.assertRaisesRegex(ValueError, "PT_LOAD"):
            vqb.build_q800_boot_image(m68k_elf([(0x10000, b"x", 1), (0x10000, b"y", 1)]), b"bundle")

    def test_rejects_elf_beyond_ram(self) -> None:
        elf = m68k_elf([(0x3F00000, b"x" * 16, 0x200000)], entry=0x3F00000)
        with self.assertRaisesRegex(ValueError, "exceeds guest RAM"):
            vqb.build_q800_boot_image(elf, b"DROSSRV1")

    def test_parse_rejects_other_abi(self) -> None:
        elf = bytearray(m68k_elf([(0x10000, b"\x4e\x71", 2)]))
        elf[5] = 1  # little-endian
        with self.assertRaisesRegex(ValueError, "big-endian"):
            vqb.parse_m68k_elf32(bytes(elf))


class DeadlinePolicy(unittest.TestCase):
    def test_deadline_covers_dross_drain_and_leaves_watchdog_margin(self):
        from quadra_stage2_s4 import S4_GRACE_SECONDS, S4_WATCHDOG_MARGIN_SECONDS

        # Dross init's storage drain budget is 20 s; the serial-A grace must cover it.
        self.assertGreaterEqual(S4_GRACE_SECONDS, 20)
        self.assertEqual(S4_GRACE_SECONDS, 30)
        self.assertEqual(S4_WATCHDOG_MARGIN_SECONDS, 10)
        # 300 s rounds up to 5 min in reg 0xCC (0x85), so the deadline is 300-30-10 = 260 s.
        regcc = vqb.wdt_regcc_for_seconds(300)
        self.assertEqual(regcc, 0x85)
        self.assertEqual(vqb.wdt_seconds_from_regcc(regcc), 300)
        self.assertEqual(vqb.s4_deadline_for_wdt_seconds(300), 260)
        self.assertEqual(vqb.s4_deadline_for_wdt_seconds(90), 50)
        # Too short to fit grace + margin: deadline disabled, watchdog remains emergency-only.
        self.assertEqual(vqb.s4_deadline_for_wdt_seconds(40), 0)
        self.assertEqual(vqb.s4_deadline_for_wdt_seconds(41), 1)
        self.assertEqual(vqb.s4_deadline_for_wdt_seconds(0), 0)


class HostLayout(unittest.TestCase):
    def test_dram_layout_is_disjoint_and_below_acpi(self) -> None:
        self.assertEqual(qc.Q_GUEST_RAM_PA, 0x01000000)
        self.assertEqual(qc.Q_GUEST_RAM_MAX, 64 << 20)
        regions = {
            **{f"low:{k}": v for k, v in vqb.LOADER_LOW_REGIONS.items()},
            "legacy hole": vqb.LEGACY_HOLE,
            **qc.quadra_payload_regions(128, qc.Q_GUEST_ROM_SIZE),
            "stage2 low": (vqb.STAGE2_PKG_LOW_PA, vqb.STAGE2_PKG_LOW_PA + 0x7FFC0),
            "stage2 high": (qc.Q_STAGE2_PKG_HIGH_PA, qc.Q_STAGE2_PKG_HIGH_PA + (1 << 20)),
            "loader ELF max": (vqb.ELF_LINK_ADDR, vqb.ELF_LINK_ADDR + vqb.VAIO_MAX_AGENT_UPLOAD),
        }
        # `_check_vaio_layout` verifies both disjointness and the ACPI ceiling
        vqb._check_vaio_layout(regions)
        self.assertLessEqual(vqb.ELF_LINK_ADDR + vqb.VAIO_MAX_AGENT_UPLOAD, qc.Q_STAGE2_PKG_HIGH_PA)
        self.assertLessEqual(qc.Q_STAGE2_PKG_HIGH_PA + (1 << 20), vqb.VAIO_ACPI_SAFE_LIMIT)
        self.assertEqual(qc.Q_GUEST_ROM_PA + qc.Q_GUEST_ROM_SIZE, qc.Q_GUEST_VRAM_PA)
        self.assertEqual(qc.Q_GUEST_VRAM_PA + qc.Q_GUEST_VRAM_SIZE, qc.Q_IO_FB_SHADOW_PA)
        self.assertLessEqual(qc.Q_IO_FB_SHADOW_PA + qc.Q_GUEST_VRAM_SIZE, qc.Q_GUEST_RAM_PA)

    def test_jit_geometry_covers_64_mib_guest(self) -> None:
        import m68k040_jit as jit
        self.assertGreaterEqual(jit.J_HOST_MAX, qc.Q_GUEST_RAM_PA + qc.Q_GUEST_RAM_MAX)
        self.assertGreaterEqual(jit.J_HOST_MAX, qc.Q_IO_FB_SHADOW_PA + qc.Q_GUEST_VRAM_SIZE)
        self.assertLessEqual(jit.J_PAGES + 8 * jit.J_PAGES_N, jit.J_HOT)
        self.assertLessEqual(jit.J_HOT, jit.J_HOT_END)
        self.assertLessEqual(jit.J_HOT_END, jit.J_COLD)
        self.assertLessEqual(jit.J_COLD, jit.J_COLD_END)
        # the tables do not overlap the jump table or the optimiser buffers
        self.assertGreater(jit.J_PAGES, jit.J_JT + 8 * jit.J_JT_ENTRIES)

    def test_q800_qcfg_no_rom(self) -> None:
        blob = vqb.build_quadra_boot_config(disk_blocks=0, mac_width=800, mac_height=600, no_rom=True)
        qflags = struct.unpack_from("<I", blob, 64 + qc.QCFG_OFF["flags"])[0]
        ram_size = struct.unpack_from("<I", blob, 64 + qc.QCFG_OFF["ram_size"])[0]
        self.assertTrue(qflags & qc.QCFG_F_NO_ROM)
        self.assertEqual(ram_size, qc.Q_GUEST_RAM_MAX)
        plain = vqb.build_quadra_boot_config(disk_blocks=0, mac_width=800, mac_height=600)
        self.assertFalse(struct.unpack_from("<I", plain, 64 + qc.QCFG_OFF["flags"])[0] & qc.QCFG_F_NO_ROM)


@unittest.skipUnless(shutil.which("cc") or shutil.which("clang") or shutil.which("zig"), "no C compiler")
class InflateHeader(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.td = tempfile.TemporaryDirectory(prefix="vi-test-")
        td = Path(cls.td.name)
        src = td / "vi_harness.c"
        src.write_text(
            '#include <stdio.h>\n#include <stdlib.h>\n#include <stdint.h>\n#include "vaio_inflate.h"\n'
            'int main(int argc, char **argv) {\n'
            '  if (argc != 4) return 2;\n'
            '  uint32_t cap = (uint32_t)atoi(argv[3]);\n'
            '  FILE *f = fopen(argv[1], "rb"); if (!f) return 3;\n'
            '  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);\n'
            '  uint8_t *z = (uint8_t *)malloc(n ? n : 1); if (n) fread(z, 1, n, f); fclose(f);\n'
            '  uint8_t *out = (uint8_t *)malloc(cap ? cap : 1); uint32_t got = 0;\n'
            '  int rc = vaio_inflate_zlib(z, (uint32_t)n, out, cap, &got);\n'
            '  if (rc) { printf("%d %u", rc, 0u); return 0; }\n'
            '  FILE *w = fopen(argv[2], "wb"); fwrite(out, 1, got, w); fclose(w);\n'
            '  printf("0 %u", got); return 0;\n'
            '}\n'
            , encoding="utf-8")
        comp = shutil.which("cc") or shutil.which("clang")
        cmd = ([comp] if comp else [shutil.which("zig"), "cc"]) + ["-O2", f"-I{HERE}", str(src),
                                                                   "-o", str(td / "vi_harness")]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise unittest.SkipTest(f"host C compile failed: {res.stderr}")
        cls.exe = td / "vi_harness"
        cls.cases = {
            "empty": b"",
            "repeat": b"ABCD" * 3000,
            "zeros": bytes(50000),
            "random": bytes(random.Random(7).getrandbits(8) for _ in range(10000)),
            "mixed": b"".join(bytes([i % 256]) * (i % 31) for i in range(1200)),
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()

    def _run(self, compressed: bytes, cap: int) -> tuple[int, bytes]:
        zpath = Path(self.td.name) / "in.z"
        opath = Path(self.td.name) / "out.bin"
        zpath.write_bytes(compressed)
        p = subprocess.run([str(self.exe), str(zpath), str(opath), str(cap)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        rc, got = map(int, p.stdout.split())
        return rc, opath.read_bytes() if rc == 0 else b""

    def test_all_zlib_levels(self) -> None:
        for name, raw in self.cases.items():
            for level in (0, 1, 6, 9):
                with self.subTest(name=name, level=level):
                    rc, out = self._run(zlib.compress(raw, level), len(raw))
                    self.assertEqual(rc, 0)
                    self.assertEqual(out, raw)

    def test_corrupt_streams_rejected(self) -> None:
        raw = b"hello world " * 500
        z = zlib.compress(raw, 9)
        self.assertNotEqual(self._run(z[:-1], len(raw))[0], 0)            # truncated
        self.assertNotEqual(self._run(z + b"\x00", len(raw))[0], 0)       # trailing
        bad = bytearray(z)
        bad[-1] ^= 1
        self.assertNotEqual(self._run(bytes(bad), len(raw))[0], 0)        # Adler mismatch
        self.assertNotEqual(self._run(b"\x78\x00" + z[2:], len(raw))[0], 0)  # bad zlib header


@unittest.skipUnless(shutil.which("zig"), "zig missing")
class Q800ElfBuild(unittest.TestCase):
    def test_builds_compressed_rom_free_elf(self) -> None:
        code = tiny_kernel_bytes()
        elf = m68k_elf([(0x10000, code, len(code) + 0x800)], entry=0x10000)
        bundle = b"DROSSRV1" + bytes(4088) + bytes(range(256)) * 16
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "q.elf"
            info = vqb.build_vaio_quadra_elf(out_path=out, hda_path=None, q800_kernel=elf,
                                             q800_bundle=bundle, wdt_sec=60, hud=False)
            self.assertTrue(info["q800"])
            self.assertEqual(info["disk_blocks"], 0)
            self.assertIsNone(info["d_drive_file"])
            self.assertEqual(info["ram_mb"], 64)
            self.assertEqual(info["initrd_guest_pa"],
                             hex((qc.Q_GUEST_RAM_MAX - len(bundle)) & ~0xFFF))
            self.assertLessEqual(out.stat().st_size, vqb.VAIO_MAX_AGENT_UPLOAD)
            lo, hi = vqb.elf_load_extent(out)
            self.assertGreaterEqual(lo, vqb.ELF_LINK_ADDR)
            self.assertLessEqual(hi, vqb.ELF_LINK_ADDR + vqb.VAIO_MAX_AGENT_UPLOAD)
            self.assertLessEqual(hi, vqb.VAIO_ACPI_SAFE_LIMIT)
            # the ELF is a 32-bit Multiboot1 i386 image with the multiboot magic in its first 32 KiB
            data = out.read_bytes()
            self.assertEqual(data[:4], b"\x7fELF")
            self.assertEqual(data[4], 1)       # ELF32
            self.assertEqual(data[5], 1)       # little-endian
            self.assertIn(struct.pack("<I", 0x1BADB002), data[:32768])

    def test_q800_argument_validation(self) -> None:
        elf = m68k_elf([(0x10000, tiny_kernel_bytes(), 0x800)], entry=0x10000)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "q.elf"
            with self.assertRaisesRegex(ValueError, "both q800_kernel"):
                vqb.build_vaio_quadra_elf(out_path=out, q800_kernel=elf)
            with self.assertRaisesRegex(ValueError, "hda_path"):
                vqb.build_vaio_quadra_elf(out_path=out, hda_path=Path("x"), q800_kernel=elf,
                                          q800_bundle=b"DROSSRV1")
            with self.assertRaisesRegex(ValueError, "bare_metal"):
                vqb.build_vaio_quadra_elf(out_path=out, bare_metal=(b"", b""), q800_kernel=elf,
                                          q800_bundle=b"DROSSRV1")

    def test_q800_disk_path_only_exact_separate_file(self) -> None:
        self.assertEqual(vqb._q800_disk_rel("DROSS\\QUADRA-DROSS.HDA"), vqb.Q800_DISK_D_DRIVE_FILE)
        self.assertEqual(vqb._q800_disk_rel("/dross/quadra-dross.hda"), vqb.Q800_DISK_D_DRIVE_FILE)
        for bad in ("dross/quadra.hda", "D:/dross/quadra.hda", "dross/mac.dsk",
                    "dross/../dross/quadra-dross.hda", "quadra-dross.hda", "x/quadra-dross.hda"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "must be exactly"):
                vqb._q800_disk_rel(bad)

    def test_q800_disk_build_uses_extents_path_never_mac_file(self) -> None:
        code = tiny_kernel_bytes()
        elf = m68k_elf([(0x10000, code, len(code) + 0x800)], entry=0x10000)
        bundle = b"DROSSRV1" + bytes(4088)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "q.elf"
            disk = Path(td) / "quadra-dross.hda"
            disk.write_bytes(bytes(1 << 20))
            info = vqb.build_vaio_quadra_elf(
                out_path=out, q800_kernel=elf, q800_bundle=bundle,
                q800_disk_file="dross/quadra-dross.hda", q800_disk_path=disk, wdt_sec=60, hud=False)
            self.assertEqual(info["disk_blocks"], (1 << 20) // 512)
            self.assertEqual(info["q800_disk_file"], "dross/quadra-dross.hda")
            self.assertEqual(info["d_drive_file"], "dross/quadra-dross.hda")
            data = out.read_bytes()
            self.assertIn(b"dross/quadra-dross.hda", data)
            self.assertNotIn(b'"dross/quadra.hda"', data)
            # no local size copy -> refuse; Mac disk name / traversal -> refuse
            with self.assertRaisesRegex(ValueError, "local copy"):
                vqb.build_vaio_quadra_elf(out_path=out, q800_kernel=elf, q800_bundle=bundle,
                                          q800_disk_file="dross/quadra-dross.hda")
            with self.assertRaisesRegex(ValueError, "must be exactly"):
                vqb.build_vaio_quadra_elf(out_path=out, q800_kernel=elf, q800_bundle=bundle,
                                          q800_disk_file="dross/quadra.hda", q800_disk_path=disk)
            with self.assertRaisesRegex(ValueError, "explicitly selected"):
                vqb.build_vaio_quadra_elf(out_path=out, q800_kernel=elf, q800_bundle=bundle,
                                          q800_disk_path=disk)


def _qemu_available() -> bool:
    try:
        from test_m68k_stage2_cms import DEFAULT_QEMU
        return Path(DEFAULT_QEMU).exists()
    except Exception:
        return False


@unittest.skipUnless(_qemu_available(), "qemu-system-tm5 missing")
class OfflineRomFreeBoot(unittest.TestCase):
    def _run(self, info: dict, *, max_insns: int, timeout_s: int = 120):
        from quadra_stage2_common import (QCFG_F_COM1_TRACE, QCFG_F_NO_ROM, QCFG_F_QEMU_EXIT,
                                          QCFG_F_TSC_CLOCK)
        from quadra_stage2_harness import run_quadra_native
        ram = vqb.q800_dense_ram_image(info)
        old = os.environ.get("M68K040_JIT")
        os.environ["M68K040_JIT"] = "0"
        try:
            return run_quadra_native(
                ram_init=ram, rom=b"", poll_every=2048, max_insns=max_insns, timeout_s=timeout_s,
                stream=False, zero_fill=False,
                qflags=QCFG_F_QEMU_EXIT | QCFG_F_TSC_CLOCK | QCFG_F_COM1_TRACE | QCFG_F_NO_ROM,
                dump=(0, 16))
        finally:
            if old is None:
                os.environ.pop("M68K040_JIT", None)
            else:
                os.environ["M68K040_JIT"] = old

    def test_synthetic_kernel_boots_rom_free_at_64_mib(self) -> None:
        code = tiny_kernel_bytes(b"Q800-ROMFREE-OK\r\n")
        elf = m68k_elf([(0x10000, code, len(code) + 0x800)], entry=0x10000)
        info = vqb.build_q800_boot_image(elf, b"DROSSRV1" + bytes(4088))
        res = self._run(info, max_insns=50_000, timeout_s=120)
        serial = str(res["serial"])
        self.assertIn("Q:SYS RAM=04000000", serial)
        self.assertIn("M68K:GO PC=00010000 SP=00000000", serial)
        self.assertIn("Q800-ROMFREE-OK", serial)
        self.assertNotIn("DOUBLEFAULT", serial)
        self.assertNotIn("Q:BERR", serial)
        rep = res.get("report")
        self.assertIsNotNone(rep, serial[-2000:])
        self.assertEqual(struct.unpack_from(">I", bytes(rep["mem"]), 4)[0], 0x10000)

    @unittest.skipUnless(
        (DEFAULT_Q800_IMAGE / "kernel.elf").exists() and (DEFAULT_Q800_IMAGE / "boot.bundle").exists(),
        "managed Dross q800 image not available")
    def test_managed_dross_kernel_reads_bootinfo_and_bundle(self) -> None:
        # Offline positive smoke: real Dross shared kernel + real boot.bundle, ROM-free 64 MiB,
        # interpreter only (M68K040_JIT=0).  Checks the kernel starts, parses the QEMU q800
        # bootinfo we generated and accounts for the bundle handed over as BI_RAMDISK.
        kernel = (DEFAULT_Q800_IMAGE / "kernel.elf").read_bytes()
        bundle = (DEFAULT_Q800_IMAGE / "boot.bundle").read_bytes()
        info = vqb.build_q800_boot_image(kernel, bundle, ram_size=64 << 20)
        self.assertEqual(info["entry"], 0x10000)
        self.assertEqual(info["initrd_guest_pa"], (qc.Q_GUEST_RAM_MAX - len(bundle)) & ~0xFFF)
        res = self._run(info, max_insns=2_000_000, timeout_s=300)
        serial = str(res["serial"])
        self.assertIn("Q:SYS RAM=04000000", serial)
        self.assertIn("M68K:GO PC=00010000", serial)
        self.assertIn("Dross/m68k: shared kernel on QEMU Quadra 800 (68040)", serial)
        self.assertIn("RAM up to 0x4000000", serial)
        self.assertNotIn("DOUBLEFAULT", serial)
        self.assertNotIn("KERNEL PANIC", serial)


if __name__ == "__main__":
    unittest.main()
