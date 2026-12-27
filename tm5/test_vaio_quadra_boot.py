"""VAIO Quadra boot config: framebuffer geometry handed to the native DAFB blit."""
import struct
import unittest
from pathlib import Path

import quadra_panel
from quadra_stage2_common import QCFG_F_AUDIO, QCFG_F_NO_ROM, QCFG_MAGIC, QCFG_OFF
from vaio_quadra_boot import (
    DEFAULT_QUADRA_ROM,
    DEFAULT_SCREEN,
    VAIO_RADEON_FB_PHYS,
    VAIO_RADEON_HEIGHT,
    VAIO_RADEON_STRIDE,
    VAIO_RADEON_WIDTH,
    build_quadra_boot_config,
    load_quadra_rom,
    parse_screen,
    quadra_rom_for_screen,
    wdt_regcc_for_seconds,
)


class TestVaioQuadraConfig(unittest.TestCase):
    def _qcfg(self, **kw):
        blob = build_quadra_boot_config(disk_blocks=196704, **kw)
        q = blob[64:]
        self.assertEqual(struct.unpack_from("<I", q, QCFG_OFF["magic"])[0], QCFG_MAGIC)
        return {k: struct.unpack_from("<I", q, off)[0] for k, off in QCFG_OFF.items()}

    def test_fb_is_panel_base_not_precentered(self):
        # quadra_stage2_io centers the Mac screen inside fb_width x fb_height on its own;
        # a pre-centered fb_phys shifted the desktop right/down off the panel on hardware.
        for w, h in ((640, 480), (832, 624), (512, 384)):
            q = self._qcfg(mac_width=w, mac_height=h)
            self.assertEqual(q["fb_phys"], VAIO_RADEON_FB_PHYS)
            self.assertEqual(q["fb_stride"], VAIO_RADEON_STRIDE)
            self.assertEqual(q["fb_width"], VAIO_RADEON_WIDTH)
            self.assertEqual(q["fb_height"], VAIO_RADEON_HEIGHT)
            self.assertEqual((q["mac_width"], q["mac_height"]), (w, h))

    def test_default_screen_is_full_bleed_panel(self):
        self.assertEqual(DEFAULT_SCREEN, (VAIO_RADEON_WIDTH, VAIO_RADEON_HEIGHT))
        self.assertTrue(quadra_panel.is_panel_size(*DEFAULT_SCREEN))
        self.assertEqual(parse_screen("1280x600"), (1280, 600))
        q = self._qcfg(mac_width=1280, mac_height=600)
        self.assertEqual((q["mac_width"], q["mac_height"], q["fb_width"], q["fb_height"]), (1280, 600, 1280, 600))
        from quadra_stage2_hud import hud_geometry
        self.assertIsNone(hud_geometry(VAIO_RADEON_WIDTH, VAIO_RADEON_HEIGHT, 1280))   # no border, no HUD

    @unittest.skipUnless(Path(DEFAULT_QUADRA_ROM).exists(), "Quadra 800 ROM not available")
    def test_rom_patched_only_for_panel(self):
        rom = load_quadra_rom(Path(DEFAULT_QUADRA_ROM))
        self.assertEqual(quadra_rom_for_screen(rom, 640, 480), rom)
        patched = quadra_rom_for_screen(rom, 1280, 600)
        self.assertEqual(patched, quadra_panel.patch_rom_dafb_panel(rom, 1280, 600))
        self.assertEqual(int.from_bytes(patched[:4], "big"), quadra_panel.rom_checksum(patched))

    def test_audio_flag(self):
        self.assertTrue(self._qcfg()["flags"] & QCFG_F_AUDIO, "audio is on by default for a VAIO build")
        self.assertFalse(self._qcfg(audio=False)["flags"] & QCFG_F_AUDIO)

    def test_rom_free_audio_config(self):
        flags = self._qcfg(no_rom=True)["flags"]
        self.assertEqual(flags & (QCFG_F_NO_ROM | QCFG_F_AUDIO), QCFG_F_NO_ROM | QCFG_F_AUDIO)
        self.assertEqual(self._qcfg(no_rom=True, audio=False)["flags"] ^ flags, QCFG_F_AUDIO)

    def test_wdt_encoding(self):
        self.assertEqual(wdt_regcc_for_seconds(2), 0x42)    # loader's proven 2 s reset
        self.assertEqual(wdt_regcc_for_seconds(60), 0x7C)   # loader's 60 s default
        self.assertEqual(wdt_regcc_for_seconds(64), 0x82)   # past 63 s: rounds up to 2 min
        self.assertEqual(wdt_regcc_for_seconds(180), 0x83)
        with self.assertRaises(ValueError):
            wdt_regcc_for_seconds(0)


if __name__ == "__main__":
    unittest.main()
