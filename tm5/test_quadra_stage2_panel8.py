#!/usr/bin/env python3
"""quadra_stage2_panel8: the host frame buffer at 8 bpp while the Mac is at 8 bpp or below.

TestPanel8Vbe       emulator display (Bochs VBE), compared pixel by pixel with the Python Quadra
TestPanel8Radeon    the VAIO path (linear frame buffer, Radeon registers).  qemu-system-tm5 has no
                    Radeon: registers and frame buffer are plain memory inside the Mac's RAM, so the
                    68040 program sees what was written.  That memory does not act on the writes."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import quadra_stage2_panel8 as p8
import test_quadra_stage2_hud as hud
from quadra_stage2_common import Q_GUEST_RAM_PA, Q_GUEST_ROM_PA, QCFG_F_TSC_CLOCK, QCFG_MAGIC, QCFG_OFF
from test_quadra_stage2_io import (DAFB_LIB, HAVE_PIL, HAVE_TOOLS, LOG, LOG_LEN, PROG_DAFB_BLIT, PROG_DAFB_PANEL,
                                   QEMU_TM5, RTC, STACK, compile_prog, diff_runs, make_ram, run_native, run_python)

CTL = {1: 0x71E, 2: 0x70E, 4: 0x706, 8: 0x702, 24: 0x7FF}
STRIDE = {1: 0x400, 2: 0x400, 4: 0x400, 8: 0x400, 24: 0x1000}

P8_LIB = DAFB_LIB + r"""
static void mode(u32 ctl) { DAFB(0x8) = 0x100; DAFB(0xC) = ctl; }
static void pal(u32 k) {
    u32 i;
    DAFB(0x200) = 0;
    for (i = 0; i < 256; i++) {
        DAFB(0x210) = (i * 13 + k) & 0xFF; DAFB(0x210) = (i * 7 + 2 * k) & 0xFF; DAFB(0x210) = (255 - i) ^ k;
    }
}
static void fill(u32 stride, u32 bytes, u32 k) {
    u32 x, y;
    for (y = 0; y < 480; y++)
        for (x = 0; x < bytes; x += 4)
            *(volatile u32 *)(VRAM + 0x1000 + y * stride + x) = (x * 0x01030507UL + y * 0x11010B03UL) ^ k;
}
static void rest(u32 n) { while (n--) __asm__ volatile(""); }
"""


def prog_depth(depth: int) -> str:
    """fill at `depth`, let it be drawn, change some pixels, then the palette"""
    return P8_LIB + f"""
int main(void) {{
    u32 x, y;
    mode({CTL[depth]:#x}); pal(1); fill({STRIDE[depth]:#x}, {640 * depth // 8}, 0);
    rest(300000);
    for (y = 50; y < 300; y += 3)
        for (x = y & 7; x < {640 * depth // 8}; x += 1 + (x & 15)) VRAM[0x1000 + y * 0x400 + x] ^= 0x5A;
    rest(300000);
    pal(77);
    L({depth});
    rest(2000000);
    return 0x9A00;
}}
"""


def prog_switch(depths: list[int]) -> str:
    """one depth after the other, each drawn before the next"""
    steps = "".join(f"    mode({CTL[d]:#x}); pal({k * 5}); fill({STRIDE[d]:#x}, {640 * d // 8 if d <= 8 else 2560}, {k:#x}); "
                    f"L({d}); rest(250000);\n" for k, d in enumerate(depths))
    return P8_LIB + "int main(void) {\n" + steps + "    rest(2000000);\n    return 0x9A01;\n}\n"


@unittest.skipUnless(HAVE_TOOLS and QEMU_TM5.exists() and HAVE_PIL, "m68k-elf toolchain / qemu-system-tm5 / PIL missing")
class TestPanel8Vbe(unittest.TestCase):
    def run_one(self, src: str, *, max_insns: int, at: int, host_bpp: int, screen: tuple[int, int] = (640, 480),
                vbe: tuple[int, int] = (800, 600)) -> None:
        from PIL import Image

        code, entry = compile_prog(src)
        ram = make_ram(code)
        py = run_python(ram, entry, max_insns=max_insns, disk=None, screen=screen)
        with tempfile.TemporaryDirectory(prefix="qp8-") as td:
            ppm = Path(td) / "screen.ppm"
            nat = run_native(ram, entry, max_insns=max_insns, disk=None, screendump_at=at, screendump_ppm=ppm,
                             screen=screen, vbe=vbe, panel8=True)
            self.assertEqual(diff_runs(nat, py), [])
            img = Image.open(ppm).convert("RGB")
        fb = py["bus"].macfb
        w, h, rgb = fb.render_rgb()
        self.assertEqual(img.size, vbe)
        x0, y0 = (vbe[0] - w) // 2, (vbe[1] - h) // 2
        got = img.crop((x0, y0, x0 + w, y0 + h)).tobytes()
        if got != rgb:
            bad = [i // 3 for i in range(0, len(rgb), 3) if got[i:i + 3] != rgb[i:i + 3]]
            b = bad[0]
            self.fail(f"{len(bad)} pixels, first ({b % w},{b // w}): native={got[3 * b:3 * b + 3].hex()} "
                      f"python={rgb[3 * b:3 * b + 3].hex()}")
        border = 0
        if host_bpp == 8:
            pal = fb.color_palette
            cols = [pal[3 * i] << 16 | pal[3 * i + 1] << 8 | pal[3 * i + 2] for i in range(256)]
            border = cols[p8.nearest(cols, 0)]
            self.assertNotEqual(border, 0)           # (so the border shows that the display is at 8 bpp)
        for box in ((0, 0, vbe[0], y0), (0, 0, x0, vbe[1]), (x0 + w, 0, vbe[0], vbe[1])):
            part = img.crop(box).tobytes()
            self.assertEqual(part, border.to_bytes(3, "big") * (len(part) // 3), "border")

    def test_8bpp(self) -> None:
        self.run_one(PROG_DAFB_BLIT, max_insns=12_000_000, at=8_000_000, host_bpp=8)

    def test_full_bleed(self) -> None:
        self.run_one(PROG_DAFB_PANEL, max_insns=14_000_000, at=10_000_000, host_bpp=8, screen=(1280, 600),
                     vbe=(1280, 600))

    def test_depths(self) -> None:
        for depth in (1, 2, 4, 8, 24):
            with self.subTest(depth=depth):
                if depth == 24:
                    self.run_one(prog_switch([24]), max_insns=12_000_000, at=9_000_000, host_bpp=32)
                else:
                    self.run_one(prog_depth(depth), max_insns=9_000_000, at=6_000_000, host_bpp=8)

    def test_switches(self) -> None:
        for depths in ([8, 24, 8, 24], [24, 8, 24, 1, 4, 24, 24, 8], [8, 24, 2]):
            with self.subTest(depths=depths):
                n = sum(5_500_000 if d == 24 else 2_600_000 for d in depths)
                self.run_one(prog_switch(depths), max_insns=n + 6_000_000, at=n, host_bpp=32 if depths[-1] == 24 else 8)


@unittest.skipUnless(HAVE_TOOLS and QEMU_TM5.exists(), "m68k-elf toolchain / qemu-system-tm5 missing")
class TestPanel8Hud(unittest.TestCase):
    def test_hud_and_recorder(self) -> None:
        """both stay readable (power-on colour table: 256 grays)"""
        from quadra_stage2_bootrec import rec_rows

        t = hud.TestHudEmulator()
        rows, nat = t.run_hud(True, 600_000, panel8=True)
        t.check(rows, nat)
        if t.rec is not None:
            self.assertEqual(list(t.rec), list(rec_rows(True)))
            self.assertEqual(t.rec["P8"], "00000101")         # one switch, at 8 bpp

    def test_nearest(self) -> None:
        self.assertEqual(p8.nearest([0x808080, 0x010203, 0x030201, 0xFFFFFF], 0), 1)


# fake registers and frame buffer, as offsets in the Mac's RAM
MMIO, FB = 0x3F0000, 0x400000
PTR = Q_GUEST_ROM_PA + 0xE0000           # where the test build looks for the MMIO base (a hole of the test ROM)

PROG_RADEON = P8_LIB + r"""
#define SWAP(v) ((v) << 24 | ((v) & 0xFF00) << 8 | ((v) >> 8 & 0xFF00) | (v) >> 24)
#define MM(o) SWAP(*(volatile u32 *)(0x3F0000UL + (o)))
#define FB ((volatile u8 *)0x400000UL)
static void regs(void) { L32(MM(0x50)); L32(MM(0x22C)); L32(MM(0x224)); L32(MM(0xB0)); L32(MM(0xB8)); }
/* pixels that differ from the Mac's 8 bpp screen: frame buffer at 8 bpp, at 32 bpp */
static void cmp(u32 k) {
    u32 x, y, n8 = 0, n32 = 0;
    for (y = 0; y < 480; y += 7)
        for (x = 0; x < 640; x++) {
            u32 p = VRAM[0x1000 + y * 0x400 + x], a = y * 640 + x;
            u32 c = ((p * 13 + k) & 0xFF) << 16 | ((p * 7 + 2 * k) & 0xFF) << 8 | ((255 - p) ^ k);
            if (FB[a] != p) n8++;
            if (SWAP(((volatile u32 *)FB)[a]) != c) n32++;
        }
    L32(n8); L32(n32);
}
int main(void) {
    u32 k;
    for (k = 1; k < 4; k++) {
        mode(0x702); pal(k); fill(0x400, 640, k); rest(1500000);
        L(k); regs(); cmp(k);
        mode(0x7FF); rest(1500000);
        L(0x10 | k); regs();
    }
    mode(0x702); pal(9); rest(1500000); L(0x20); regs();
    return 0x9A02;
}
"""


@unittest.skipUnless(HAVE_TOOLS and QEMU_TM5.exists(), "m68k-elf toolchain / qemu-system-tm5 missing")
class TestPanel8Radeon(unittest.TestCase):
    _code: bytes | None = None

    @classmethod
    def build(cls) -> bytes:
        if cls._code is None:
            from quadra_stage2_platform import build_quadra_stage2_binary
            from rv32_stage2_cms import RV32Asm

            # qemu-system-tm5 has uncached loads (ld32_mmio) only for the flash
            with (mock.patch.object(p8, "VAIO_RADEON_MMIO_PA_ADDR", PTR),
                  mock.patch.object(RV32Asm, "ld32_mmio", RV32Asm.ld32_phys)):
                raw, _ = build_quadra_stage2_binary(panel8=True)
            cls._code = raw + bytes(-len(raw) % 8)
        return cls._code

    def run_one(self, *, mmio: int = Q_GUEST_RAM_PA + MMIO, code: bytes | None = None,
                regs: dict[int, int] | None = None) -> list[tuple[int, ...]]:
        """log as [(tag, 0x50, 0x22C, 0x224, 0xB0, 0xB8[, n8, n32])]"""
        from m68k_stage2_cms import build_m68k_stage2_binary
        from quadra_stage2_harness import build_quadra_boot_config, build_quadra_disk, make_test_rom
        from test_m68k040_stage2 import parse_040_report
        from test_m68k_stage2_cms import ensure_vaio_mbr_snapshot, run_m68k_on_tm5

        prog, entry = compile_prog(PROG_RADEON)
        ram = bytearray(make_ram(prog).ljust(MMIO + 0x1000, b"\0"))
        for off, val in {0x50: p8.GEN_32BPP, 0x22C: p8.PITCH_1280, 0x224: 0, 0x210: 603 << 16,
                         0xB0: 0xA5A5A5A5, **(regs or {})}.items():
            struct.pack_into("<I", ram, MMIO + off, val)
        rom = bytearray(make_test_rom(entry, STACK))
        struct.pack_into("<I", rom, 0xE0000, mmio)
        insns = 34_000_000
        cfg = bytearray(build_quadra_boot_config(max_insns=insns, qflags=0, rtc_unix=RTC, dump=(LOG, LOG_LEN),
                                                 fb=(640, 480)))
        at = cfg.index(struct.pack("<I", QCFG_MAGIC))
        struct.pack_into("<I", cfg, at + QCFG_OFF["fb_phys"], Q_GUEST_RAM_PA + FB)
        img = build_quadra_disk(stage2_code=code or self.build(), config_bytes=bytes(cfg), ram_init=bytes(ram),
                                rom_bytes=bytes(rom))
        res = run_m68k_on_tm5(disk_bytes=img, load_mbr=ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0]),
                              stop_marker=b"M68K:END", timeout_s=600.0)
        rep = parse_040_report(str(res["serial"]))
        self.assertIsNotNone(rep, str(res["serial"])[-2000:] + str(res["stderr"])[-2000:])
        self.assertEqual(rep["d"][7], 0x9A02)
        log, out, i = rep["mem"], [], 0
        for tag in (1, 0x11, 2, 0x12, 3, 0x13, 0x20):
            n = 7 if tag < 0x10 else 5
            self.assertEqual(log[i], tag)
            out.append((tag, *struct.unpack_from(f">{n}I", log, i + 1)))
            i += 1 + 4 * n
        return out

    @staticmethod
    def pal30(k: int, i: int = 255) -> int:
        r, g, b = (i * 13 + k) & 255, (i * 7 + 2 * k) & 255, (255 - i) ^ k
        return sum((c << 2 | c >> 6) << s for c, s in ((r, 20), (g, 10), (b, 0)))

    def check(self, rows: list[tuple[int, ...]], on: bool, regs: tuple[int, int, int]) -> None:
        idx = 0xA5A5A5FF if on else 0xA5A5A5A5          # the index is written as a byte
        for row in rows:
            tag, gen, pitch, offset, index, data, *diff = row
            low = tag < 0x10 or tag == 0x20             # the Mac is at 8 bpp
            with self.subTest(tag=hex(tag)):
                self.assertEqual((pitch, offset), regs[1:])
                self.assertEqual(hex(gen), hex(p8.GEN_8BPP if on and low else regs[0]))
                self.assertEqual(hex(index), hex(idx))
                k = 9 if tag == 0x20 else tag
                self.assertEqual(hex(data), hex((self.pal30(k) if low else 0x3FFFFFFF) if on else 0))
                if diff:
                    self.assertEqual(diff[0] == 0, on, diff)
                    self.assertEqual(diff[1] == 0, not on, diff)

    GOOD = (p8.GEN_32BPP, p8.PITCH_1280, 0)

    def test_repeated_switch(self) -> None:
        self.check(self.run_one(), True, self.GOOD)

    def test_unexpected_registers(self) -> None:
        for off, val in ((0x50, 0x03000200), (0x50, 0x02000600), (0x22C, 0x00A000A8), (0x224, 0x1000)):
            with self.subTest(off=hex(off), val=hex(val)):
                regs = {0x50: p8.GEN_32BPP, 0x22C: p8.PITCH_1280, 0x224: 0, off: val}
                self.check(self.run_one(regs={off: val}), False, (regs[0x50], regs[0x22C], regs[0x224]))

    def test_no_vertical_blank(self) -> None:
        for line in (0, 599, 608):
            with self.subTest(line=line):
                self.check(self.run_one(regs={0x210: line << 16}), False, self.GOOD)

    def test_no_mmio_base(self) -> None:
        self.check(self.run_one(mmio=0), False, self.GOOD)

    def test_bad_readback(self) -> None:
        """the build writes another value than it expects to read back: 32 bpp again, for good"""
        raw = self.build()
        want = struct.pack("<I", p8.GEN_8BPP)
        lo = raw.index(want)
        code = raw[:lo] + struct.pack("<I", 0x03000300) + raw[lo + 4:]
        self.assertGreaterEqual(raw.count(want), 2)
        self.check(self.run_one(code=code), False, self.GOOD)


if __name__ == "__main__":
    unittest.main(verbosity=2)
