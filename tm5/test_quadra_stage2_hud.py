#!/usr/bin/env python3
"""Diagnostic HUD (QCFG_F_HUD) + PS/2 -> ADB autopoll, on qemu-system-tm5 -M vaio-c1msx.

A small 68k program services ADB autopoll replies the way the Mac OS VIA ADB driver does
(SR interrupt flag -> read the command byte, EVEN/ODD/EVEN/IDLE reads), records every reply,
and spins.  QMP injects keys and pointing-stick motion; the test then reads the HUD back from a
screendump (glyph matching against the HUD font) and checks that the counters moved and the
mouse reply reached the 68k.  One run uses the deterministic clock, one QCFG_F_TSC_CLOCK (real
time, the VAIO configuration).

    PYTHONPATH=tm5 python3 -m unittest tm5/test_quadra_stage2_hud.py
"""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from m68k040_jit import JIT_TIME
from m68k040_stage2 import jit_enabled
from quadra_stage2_bootrec import N_REC_ROWS, REC_ROWS, REC_TOP, rec_geometry
from quadra_stage2_hud import (
    ASCII_CHARS,
    ASCII_FONT,
    ASCII_GLYPH,
    CELL_H,
    CELL_W,
    COLOR_LABEL,
    COLOR_VALUE,
    COLS,
    GLYPHS,
    ROW_H,
    SCC_TXT_BASE,
    SCC_TXT_CELL,
    SCC_TXT_COLS,
    SCC_TXT_FONT,
    SCC_TXT_LINES,
    SCC_TXT_MODE,
    SCC_TXT_NCELLS,
    SCC_TXT_NROWS,
    SCC_TXT_ROW_H,
    SCC_TXT_SIZE,
    HUD_TOP,
    N_ROWS,
    ROWS,
    ascii_font_words,
    ascii_glyph_rows,
    font_words,
    glyph_rows,
    hud_geometry,
    scc_geometry,
    scc_rects,
)

PROG_AUTOPOLL = r"""
.macro ST s
    move.b  ORB(%a2),%d0
    andi.b  #0xCF,%d0
    ori.b   #(\s << 4),%d0
    move.b  %d0,ORB(%a2)
.endm
main:
    move.w  #0x2700,%sr
    move.b  #0x7F,IER(%a2)
    move.b  DDRB(%a2),%d0
    ori.b   #0x30,%d0
    andi.b  #0xF7,%d0
    move.b  %d0,DDRB(%a2)
    ST 3
    | Talk mouse (addr 3) register 0: sets the autopoll command/mask like the ADB Manager
    move.b  #0x1C,ACR(%a2)
    move.b  #0x3C,SR(%a2)
    ST 0
    move.b  #0x0C,ACR(%a2)
    ST 1
    ST 2
    ST 1
    ST 3
    move.b  #0x04,IFR(%a2)
    moveq   #0,%d5
1:  addq.l  #1,%d5
    btst    #2,IFR(%a2)
    beq.s   1b
    | autopoll reply: SR = command byte, then two data bytes
    moveq   #0,%d1
    move.b  SR(%a2),%d1
    lsl.l   #8,%d1
    ST 1
    move.b  SR(%a2),%d1
    lsl.l   #8,%d1
    ST 2
    move.b  SR(%a2),%d1
    ST 1
    ST 3
    move.b  #0x04,IFR(%a2)
    move.l  %d1,%d2
    andi.l  #0xFFFF,%d2
    cmpi.l  #0xFFFF,%d2
    beq.s   1b
    cmpa.l  #0x20100,%a4
    bcc.s   1b
    move.l  %d1,(%a4)+
    bra.s   1b
"""


def read_ppm(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    parts: list[bytes] = []
    i = 0
    while len(parts) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            i = data.index(b"\n", i) + 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        parts.append(data[i:j])
        i = j
    assert parts[0] == b"P6", parts[0]
    w, h = int(parts[1]), int(parts[2])
    return w, h, data[i + 1:i + 1 + 3 * w * h]


def read_hud(path: Path, mac_w: int = 640, *, boot_rec: bool = False) -> dict[str, str]:
    """Decode the HUD (or the boot recorder) from a screendump: {label: 8 hex digits}
    ("?" = unrecognized cell)."""
    w, h, px = read_ppm(path)
    geo = rec_geometry(w, h, mac_w) if boot_rec else hud_geometry(w, h, mac_w)
    assert geo is not None
    x0, y0, s = geo
    shapes = {}
    for c in GLYPHS:
        rows = glyph_rows(c) + [0]
        shapes[tuple(tuple((r >> (4 - x)) & 1 if x < 5 else 0 for x in range(CELL_W)) for r in rows)] = c

    def cell(row: int, col: int) -> str:
        bx, by = x0 + col * CELL_W * s, y0 + row * ROW_H * s
        bits = []
        for gy in range(CELL_H):
            line = []
            for gx in range(CELL_W):
                o = 3 * ((by + gy * s) * w + bx + gx * s)
                line.append(1 if sum(px[o:o + 3]) > 3 * 64 else 0)
            bits.append(tuple(line))
        return shapes.get(tuple(bits), "?")

    out = {}
    for r in range(REC_TOP, N_REC_ROWS) if boot_rec else range(HUD_TOP, HUD_TOP + len(ROWS)):
        text = "".join(cell(r, c) for c in range(COLS))
        out[text[:2]] = text[3:]
    return out



def scc_model(text: str) -> list[str]:
    """Python mirror of the scc_wr capture (quadra_stage2_io.SCC_TXT_*) + scc_draw rows."""
    grid = [[" "] * SCC_TXT_COLS for _ in range(SCC_TXT_LINES)]
    ln = [0] * SCC_TXT_LINES
    cl = cc = nl = 0
    for ch in text:
        b = ord(ch)
        if b == 0x0D:                                        # CR ignored
            continue
        if b == 0x0A:
            nl += 1
            cl = (cl + 1) % SCC_TXT_LINES
            cc = 0
            ln[cl] = 0
            continue
        if cc >= SCC_TXT_COLS:
            continue
        grid[cl][cc] = ch
        cc += 1
        ln[cl] = cc

    def show(s: str) -> str:
        out = []
        for c in s:
            b = ord(c)
            if 97 <= b <= 122:
                b -= 32
            if not 32 <= b <= 126:
                b = 32
            out.append(chr(b))
        return "".join(out)

    rows = []
    for i in range(SCC_TXT_LINES):
        li = (cl + 1 + i) % SCC_TXT_LINES
        rows.append(show("".join(grid[li][:ln[li]])).ljust(SCC_TXT_COLS))
    rows.append(("NL %08X" % (nl & 0xFFFFFFFF)).ljust(SCC_TXT_COLS))
    return rows


def read_scc_text(path: Path, mac_w: int = 640) -> list[str]:
    """Decode the SCC-A text rows from a screendump at scc_geometry (ASCII glyphs, 6x10 cells)."""
    w, h, px = read_ppm(path)
    x0, y0 = scc_geometry(w, h, mac_w)
    shapes = {}
    for c in reversed(ASCII_CHARS):
        shapes[tuple(tuple((r >> (4 - x)) & 1 for x in range(5)) for r in ascii_glyph_rows(c))] = c

    def cell(row: int, col: int) -> str:
        bx, by = x0 + col * 6, y0 + row * SCC_TXT_ROW_H
        bits = []
        for gy in range(7):
            line = []
            for gx in range(5):
                o = 3 * ((by + gy) * w + bx + gx)
                line.append(1 if sum(px[o:o + 3]) > 3 * 64 else 0)
            bits.append(tuple(line))
        return shapes.get(tuple(bits), "?")

    return ["".join(cell(r, c) for c in range(SCC_TXT_COLS)) for r in range(SCC_TXT_NROWS)]


class TestHudUnit(unittest.TestCase):
    def test_font_and_geometry(self) -> None:
        self.assertEqual(len(font_words()), 2 * len(GLYPHS))
        needed = set("".join(ROWS)) | set("0123456789ABCDEF ")
        self.assertTrue(needed <= set(GLYPHS), needed - set(GLYPHS))
        shapes = {tuple(glyph_rows(c)) for c in GLYPHS}
        self.assertEqual(len(shapes), len(GLYPHS))            # all glyphs distinguishable
        n = N_ROWS                                                    # centred vertically
        self.assertEqual(hud_geometry(1280, 600, 640), (94, (600 - 20 * n) // 2, 2))   # VAIO
        self.assertEqual(hud_geometry(800, 600, 640), (7, (600 - 10 * n) // 2, 1))     # emulator VBE
        self.assertLessEqual(20 * n, 600 - 8)
        self.assertIsNone(hud_geometry(640, 480, 640))
        self.assertNotEqual(COLOR_LABEL, COLOR_VALUE)
        self.assertEqual(rec_geometry(1280, 600, 640), (1280 - 94 - 132, 20, 2))       # boot recorder
        self.assertEqual(rec_geometry(1280, 600, 1280), (1280 - 132 - 8, 20, 2))
        self.assertTrue(set("".join(REC_ROWS)) <= set(GLYPHS))

    def test_scc_text_font_layout_and_model(self) -> None:
        from quadra_stage2_bootrec import Q_BOOTREC, REC_SIZE
        from quadra_stage2_common import (Q_GUEST_RAM_PA, Q_HUD_STATE, Q_USB_HID_PA, Q_USB_HID_SIZE,
                                          Q_RESERVED)
        from quadra_stage2_panel8 import P8_END, P8_STATE_PA

        # full printable ASCII font: the HUD's own glyphs reused, shapes distinct (lowercase = uppercase)
        self.assertEqual(len(ASCII_CHARS), 95)
        self.assertEqual(len(ascii_font_words()), 2 * 95)
        self.assertEqual(ASCII_GLYPH[" "], 0)
        self.assertEqual(ASCII_GLYPH["A"], 0x41 - 0x20)
        shapes = {tuple(ascii_glyph_rows(c)) for c in ASCII_CHARS if not c.islower()}
        self.assertEqual(len(shapes), 95 - 26)
        for c in GLYPHS:
            if c in ASCII_FONT and c != " ":
                self.assertEqual(ascii_glyph_rows(c), glyph_rows(c))
        self.assertEqual(ASCII_FONT["a"], ASCII_FONT["A"])

        # bounded state in CMS RAM, clear of the HUD/recorder/panel8 state and of guest RAM / USB DMA
        for lo, hi in ((Q_HUD_STATE, Q_HUD_STATE + 0x1000), (Q_BOOTREC, Q_BOOTREC + REC_SIZE),
                       (P8_STATE_PA, P8_END), (Q_GUEST_RAM_PA, Q_GUEST_RAM_PA + (64 << 20)),
                       (Q_USB_HID_PA, Q_USB_HID_PA + Q_USB_HID_SIZE)):
            self.assertTrue(SCC_TXT_BASE + SCC_TXT_SIZE <= lo or SCC_TXT_BASE >= hi, (hex(lo), hex(hi)))
        self.assertTrue(Q_RESERVED <= SCC_TXT_BASE < SCC_TXT_BASE + SCC_TXT_SIZE <= 0x00C00000)
        self.assertTrue(SCC_TXT_FONT < SCC_TXT_CELL < SCC_TXT_MODE < SCC_TXT_BASE + SCC_TXT_SIZE)
        self.assertEqual(SCC_TXT_NROWS, SCC_TXT_LINES + 1)
        self.assertEqual(SCC_TXT_COLS, 80)
        self.assertEqual(SCC_TXT_ROW_H, 8)
        self.assertEqual(SCC_TXT_NROWS * SCC_TXT_ROW_H, 56)               # fits the 60-px top strip
        self.assertEqual(SCC_TXT_COLS * 6, 480)

        # qualified 1280x600 / 640x480: top border at (240, 0), no overlap with HUD/Mac/recorder
        self.assertEqual(scc_geometry(1280, 600, 640), (240, 0))
        self.assertEqual(scc_geometry(800, 600, 640), (240, 0))
        self.assertEqual(scc_geometry(1024, 600, 640), (240, 0))
        # fallbacks: full-bleed/centered Mac leaves no 56-px top strip clear, or fb too small
        self.assertEqual(scc_geometry(1280, 600, 1280, 600), (8, 536))
        self.assertEqual(scc_geometry(1280, 600, 1280), (240, 0))       # 1280x480 Mac: top strip free
        self.assertEqual(scc_geometry(640, 480, 640), (8, 416))
        self.assertEqual(scc_geometry(1280, 60, 640), (8, 0))
        # prove the qualified 1280x600 layout has no pixel overlap with HUD, recorder or the Mac
        r = scc_rects(1280, 600, 640)
        self.assertEqual(r["scc"], (240, 0, 480, 56))
        self.assertEqual(r["mac"], (320, 60, 640, 480))
        self.assertEqual(r["hud"][0], 94)                                # 94..225
        self.assertEqual(r["rec"][0], 1054)                              # 1054..1185
        self.assertLessEqual(r["hud"][0] + r["hud"][2], r["scc"][0])
        self.assertLessEqual(r["scc"][0] + r["scc"][2], r["rec"][0])
        self.assertLessEqual(r["scc"][1] + r["scc"][3], r["mac"][1])
        for name in ("hud", "rec", "mac"):
            ox, oy, ow, oh = r[name]
            sx, sy, sw, sh = r["scc"]
            self.assertTrue(sx + sw <= ox or ox + ow <= sx or sy + sh <= oy or oy + oh <= sy,
                            (name, r[name], r["scc"]))
        # every common smaller layout either qualifies clear or uses the bottom-left fallback
        for fw, fh, mw, mh in ((1280, 600, 640, 480), (1280, 600, 1280, 600), (800, 600, 640, 480),
                               (640, 480, 640, 480), (1024, 600, 640, 480), (1120, 600, 640, 480)):
            sx, sy = scc_geometry(fw, fh, mw, mh)
            self.assertTrue(0 <= sx <= fw - 480 and 0 <= sy <= fh - 56, (fw, fh, mw))
            if (sx, sy) == (240, 0):
                rr = scc_rects(fw, fh, mw, mh)
                self.assertEqual(rr["scc"], (240, 0, 480, 56))
                for name in ("hud", "rec", "mac"):
                    ox, oy, ow, oh = rr[name]
                    self.assertTrue(240 + 480 <= ox or ox + ow <= 240 or oy >= 56 or oy + oh <= 0,
                                    (fw, fh, mw, name, rr[name]))

        # capture/display model: CR ignored, LF advances, lowercase uppercased, 80 cols, 6-line ring
        self.assertEqual(scc_model(""), [" " * SCC_TXT_COLS] * SCC_TXT_LINES + ["NL 00000000".ljust(SCC_TXT_COLS)])
        rows = scc_model('launcher: lists oscar-term\r\nlauncher: started "Notepad"\n')
        self.assertEqual(rows[3].rstrip(), "LAUNCHER: LISTS OSCAR-TERM")
        self.assertEqual(rows[4].rstrip(), 'LAUNCHER: STARTED "NOTEPAD"')
        self.assertEqual(rows[5].rstrip(), "")
        self.assertEqual(rows[6].rstrip(), "NL 00000002")
        rows = scc_model("x" * 85 + "\n")
        self.assertEqual(rows[4].rstrip(), "X" * 80)
        rows = scc_model("app: error: " + "abc123: " * 10 + "\n")        # 80 columns show a full error
        self.assertEqual(rows[4].rstrip(), ("APP: ERROR: " + "ABC123: " * 10)[:80])
        rows = scc_model("".join(f"line{k}\n" for k in range(1, 9)))       # 8 lines: 5 kept + current
        self.assertEqual([r.rstrip() for r in rows],
                         ["LINE4", "LINE5", "LINE6", "LINE7", "LINE8", "", "NL 00000008"])
        rows = scc_model("panic: restarting\r")
        self.assertEqual(rows[5].rstrip(), "PANIC: RESTARTING")
        self.assertEqual(rows[6].rstrip(), "NL 00000000")

    def test_hardware_config_sets_hud(self) -> None:
        from quadra_stage2_common import QCFG_F_BOOTREC, QCFG_F_HUD, QCFG_F_PS2, QCFG_F_TSC_CLOCK
        from vaio_quadra_boot import build_quadra_boot_config

        flags = struct.unpack_from("<I", build_quadra_boot_config(disk_blocks=8), 64 + 4)[0]
        self.assertEqual(flags & (QCFG_F_HUD | QCFG_F_PS2 | QCFG_F_TSC_CLOCK),
                         QCFG_F_HUD | QCFG_F_PS2 | QCFG_F_TSC_CLOCK)
        flags = struct.unpack_from("<I", build_quadra_boot_config(disk_blocks=8, hud=False), 64 + 4)[0]
        self.assertFalse(flags & QCFG_F_HUD)
        for on in (False, True):
            flags = struct.unpack_from("<I", build_quadra_boot_config(disk_blocks=8, boot_rec=on), 64 + 4)[0]
            self.assertEqual(bool(flags & QCFG_F_BOOTREC), on)


def _have_tools() -> bool:
    from test_quadra_stage2 import _have_tools as have

    return have()


@unittest.skipUnless(_have_tools(), "m68k-elf binutils / qemu-system-tm5 missing")
class TestHudEmulator(unittest.TestCase):
    def run_hud(self, tsc: bool, max_insns: int, *, panel8: bool = False) -> tuple[dict[str, str], dict[str, object]]:
        from quadra_stage2_common import (QCFG_F_BOOTREC, QCFG_F_HUD, QCFG_F_PS2, QCFG_F_QEMU_EXIT,
                                          QCFG_F_TSC_CLOCK)
        from quadra_stage2_harness import make_test_rom, qmp_send, run_quadra_native
        from test_quadra_stage2 import ORG, RESULTS, STACK, build_program

        def key(q: str, down: bool) -> dict[str, object]:
            return {"execute": "input-send-event", "arguments": {"events": [
                {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": q}}}]}}

        def cb(sock) -> None:
            qmp_send(sock, [key("a", True), key("a", False),
                            {"execute": "input-send-event", "arguments": {"events": [
                                {"type": "rel", "data": {"axis": "x", "value": 5}},
                                {"type": "rel", "data": {"axis": "y", "value": -3}}]}}],
                     delay_s=0.4)

        flags = QCFG_F_PS2 | QCFG_F_QEMU_EXIT | QCFG_F_HUD | (QCFG_F_TSC_CLOCK | QCFG_F_BOOTREC if tsc else 0)
        with tempfile.TemporaryDirectory(prefix="quadra-hud-") as td:
            png = Path(td) / "hud.png"
            nat = run_quadra_native(ram_init=build_program(PROG_AUTOPOLL), rom=make_test_rom(ORG, STACK),
                                    max_insns=max_insns, dump=(RESULTS, 0x40), qflags=flags,
                                    screendump_png=png, timeout_s=600.0, qmp_callback=cb,
                                    # events that come before the program runs are lost on it: its first
                                    # Talk would take the mouse motion.  (Happened on a loaded host.)
                                    trace_every=max_insns // 12, qmp_on_marker=b"Q:CK", panel8=panel8,
                                    keep_ppm=Path(td) / "hud.ppm")
            ppm = Path(td) / "hud.ppm"
            self.assertTrue(ppm.exists(), nat["serial"][-2000:])
            hud = read_hud(ppm)
            self.rec = read_hud(ppm, boot_rec=True) if tsc and jit_enabled() else None
        return hud, nat

    def check(self, hud: dict[str, str], nat: dict[str, object]) -> None:
        msg = "\n".join(f"{k} {v}" for k, v in hud.items())
        if JIT_TIME and "HB" not in hud:
            self.skipTest("measurement build: the screendump caught another HUD page")
        self.assertEqual(list(hud), list(ROWS), msg)
        for k, v in hud.items():
            self.assertNotIn("?", v, msg)
        val = {k: int(v, 16) for k, v in hud.items()}
        self.assertGreater(val["HB"], 0, msg)
        if "PS" in val:
            self.assertGreater(val["PS"], 0, msg)
        kbd, aux = val["KB"] >> 16, val["KB"] & 0xFFFF
        self.assertGreaterEqual(kbd, 2, msg)                  # 'a' make + break
        self.assertGreaterEqual(aux, 3, msg)                  # one 3-byte motion packet
        self.assertGreaterEqual(val["MP"] >> 16, 1, msg)
        if "OB" in val:
            self.assertEqual(val["OB"], kbd + aux, msg)
        self.assertGreater(val["MP"] & 0xFFFF, 0, msg)        # autopoll timer runs
        self.assertGreaterEqual(val["MT"] & 0xFFFF, 1, msg)   # mouse Talk R0 with data
        self.assertEqual((val["AP"] >> 16) & 0xFF, 0x3C, msg)  # autopoll command = mouse talk R0
        self.assertEqual(val["SC"], 0, msg)
        rep = nat["report"]
        self.assertIsNotNone(rep, nat["serial"][-2000:])
        words = [struct.unpack_from(">I", rep["mem"], i)[0] for i in range(0, len(rep["mem"]), 4)]
        # autopoll reply from the mouse: command 0x3C, dy = -3 (7-bit), dx = +5, button up
        self.assertIn(0x3CFD85, words, [hex(w) for w in words[:8]])

    def test_hud_deterministic_clock(self) -> None:
        hud, nat = self.run_hud(False, 12_000_000)
        self.check(hud, nat)

    def test_hud_tsc_clock(self) -> None:
        hud, nat = self.run_hud(True, 600_000)
        self.check(hud, nat)
        self.assertGreater(int(hud["TS"], 16), 0)
        if self.rec is not None:
            msg = "\n".join(f"{k} {v}" for k, v in self.rec.items())
            self.assertEqual(list(self.rec), list(REC_ROWS), msg)
            val = {k: int(v, 16) for k, v in self.rec.items()}
            self.assertLessEqual(abs((val["TS"] * 1024) // 10**9 - int(hud["TS"], 16)), 1, msg)
            self.assertEqual(val["PC"] >> 16, 0, msg)
            self.assertGreaterEqual(val["RN"] >> 16, 1, msg)      # the first draw
            self.assertGreaterEqual(val["RT"], val["RL"], msg)
            self.assertGreater(val["RL"], 0, msg)
            self.assertGreaterEqual(val["IT"], val["IL"], msg)
            self.assertEqual((val["SC"], val["S0"], val["PL"]), (0, 0, 0), msg)

    def run_scc(self, text: str, max_insns: int = 600_000) -> tuple[list[str], dict[str, str], dict[str, object]]:
        """Program writes `text` byte by byte to ESCC-A data (0x5000C006), then spins with HUD on."""
        from quadra_stage2_common import QCFG_F_HUD, QCFG_F_QEMU_EXIT, QCFG_F_TSC_CLOCK
        from quadra_stage2_harness import make_test_rom, run_quadra_native
        from test_quadra_stage2 import ORG, RESULTS, STACK, build_program

        lines = ["main:", "    move.w  #0x2700,%sr", "    lea     0x5000C000,%a0"]
        lines += [f"    move.b  #{b},6(%a0)" for b in text.encode()]
        lines += ["    move.l  #0x5CC00001,(%a4)",
                  # spin with a VIA1 read: leaves translated code so platform_poll (HUD refresh) runs
                  "9:  move.b  0x1400(%a2),%d0", "    bra.s  9b"]
        flags = QCFG_F_QEMU_EXIT | QCFG_F_HUD | QCFG_F_TSC_CLOCK
        with tempfile.TemporaryDirectory(prefix="quadra-scc-") as td:
            png = Path(td) / "scc.png"
            nat = run_quadra_native(ram_init=build_program("\n".join(lines) + "\n"),
                                    rom=make_test_rom(ORG, STACK), max_insns=max_insns,
                                    dump=(RESULTS, 0x40), qflags=flags, screendump_png=png,
                                    timeout_s=600.0, keep_ppm=Path(td) / "scc.ppm")
            ppm = Path(td) / "scc.ppm"
            self.assertTrue(ppm.exists(), nat["serial"][-2000:])
            rows = read_scc_text(ppm)
            hud_rows = read_hud(ppm)
        return rows, hud_rows, nat

    def test_scc_text(self) -> None:
        lines = ["launcher: lists oscar-term oscar-notepad",
                 "launcher: started oscar-notepad",
                 'first window frame "Untitled - Notepad"',
                 "app oscar-notepad: error: could not map window 1234567890",
                 "panic: restarting"]
        text = "".join(x + "\r\n" for x in lines)
        got, hud_rows, nat = self.run_scc(text)
        want = scc_model(text)
        self.assertEqual(got, want, "\n".join(got))
        self.assertEqual(want[-1].rstrip(), "NL 00000005")
        self.assertEqual(want[2].rstrip(), "FIRST WINDOW FRAME \"UNTITLED - NOTEPAD\"")
        self.assertEqual(want[3].rstrip(), "APP OSCAR-NOTEPAD: ERROR: COULD NOT MAP WINDOW 1234567890")
        # 800x600 / 640x480 also qualifies for the top border (240, 0): the HUD and the SCC text
        # must both decode fully from the same screendump (no overlap, nothing overwritten)
        msg = "\n".join(f"{k} {v}" for k, v in hud_rows.items())
        self.assertNotIn("?", msg)
        self.assertGreater(int(hud_rows["HB"], 16), 0, msg)
        rep = nat["report"]
        self.assertIsNotNone(rep, nat["serial"][-2000:])
        words = [struct.unpack_from(">I", rep["mem"], i)[0] for i in range(0, len(rep["mem"]), 4)]
        self.assertIn(0x5CC00001, words)                # the 68k ran on after the HUD draws


if __name__ == "__main__":
    unittest.main()
