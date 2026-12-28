#!/usr/bin/env python3
"""On-screen diagnostic HUD for the native Quadra 800 platform (QCFG_F_HUD).

There is no serial console on the VAIO, so with QCFG_F_HUD (and QCFG_F_FB) the platform draws a
column of labelled hex counters straight into the host framebuffer's left border (the area left
of the centered Mac screen), through the same `fb_store` path the DAFB blit uses (VAIO linear
Radeon LFB / qemu-tm5 banked VBE window).  It is refreshed from `platform_poll`, i.e. by the
interpreter itself, so it keeps updating while the 68k runs with interrupts masked or is
STOPped; only a hang of the native core freezes it (then HB stops).

Refresh: every HUD_PERIOD_NS of platform time with QCFG_F_TSC_CLOCK (real time, 4 Hz), else
every HUD_POLLS platform polls.  Each refresh gathers the values and redraws only the 6x8-pixel
character cells whose glyph changed (a per-cell shadow), so a refresh costs a few hundred
instructions plus ~50 (x scale^2) uncached stores per changed digit.  A DAFB mode change (the
blit clears the host framebuffer) forces a full redraw.

Geometry: border = (fb_width - mac_width) / 2; scale = min(2, border // 70,
(fb_height - 8) // (rows * 10)); scale 0 (no border) = HUD off.  The column is centered in the
border, 11 cells (2-letter label, blank, 8 hex digits) wide, one row per 10*scale lines.
VAIO 1280x600 with a 640x480 Mac: scale 2 (12x16-pixel cells), x = 94..225.  Emulator 800x600:
scale 1.

Rows (all values hex; "a|b" = a in the upper 16 bits, b in the lower 16 bits):
  HB  platform_poll calls (heartbeat)          TS  seconds since start (platform clock)
  IN  retired 68k instructions >> 20           RT  instructions retired since the last refresh
  PC  68k PC                                   SR  STOPped<<16 | SR
  IP  GLUE pending inputs<<8 | IPL             V1  VIA1 IFR,IER,ORB,SR (one byte each)
  V2  VIA2 IFR,IER,ORA,ORB                     VB  DAFB VBL interrupts
  TK  Mac Ticks (low memory $16A)              MS  Mac Mouse (low memory $830: v|h)
  PS  i8042 polls (ps2_poll_adb calls)         OB  i8042 status reads with OBF set (bytes)
  KB  keyboard bytes | aux (pointing stick) bytes
  MP  complete 3-byte mouse packets | ADB autopoll timer fires
  RB  last 4 raw PS/2 bytes (newest = low byte)
  KQ  ADB kbd queue<<16 | mouse dx<<8 | dy     KT  ADB kbd Talk R0: total | with data
  MT  ADB mouse Talk R0: total | with data     AP  autopoll EN<<28|BLK<<24|cmd<<16|mask
  SC  SCSI commands
  LD  x86 loader i8042 diag (phys 0x1FF04: st0 | cfg0<<8 | aux-ack<<16 | st1<<24)
SCC-A text (also with QCFG_F_HUD or QCFG_F_BOOTREC; quadra_stage2_io.scc_wr records every ESCC
channel A TX byte, Dross's q800 serial console): the last SCC_TXT_LINES (6) lines of up to
SCC_TXT_COLS (80) characters, uppercase ASCII, in 6x8-pixel cells (7 rows = 56 px), plus a last
row "NL xxxxxxxx" (newline count, hex).  Qualified layout: top border at (240, 0) when that
480x56 px block fits clear of the centered Mac screen, the HUD and the boot recorder (1280x600
with a 640x480 Mac: HUD x 94..225, Mac y 60..539, recorder x 1054..1185); otherwise the
bottom-left fallback (8, fb_height - 64).  Drawn only once a TX byte exists; drawn with either flag.
68040 JIT (zero in interpreter-only builds; "since refresh" = since the previous HUD refresh,
16-bit fields saturate at FFFF, 24-bit at FFFFFF).  JP, JX and JI only exist in builds that count every
exit ($M68K040_JIT_STATS=1, measurement builds) and in interpreter-only ones:
  JP  % of instructions retired in translated code since refresh << 24 | block entries from
      the dispatcher since refresh
  JX  computed or cross-page targets that were not in the jump table | lookups that hit an
      untranslatable instruction, since refresh
  JI  side exits since refresh (32 bits): translated memory accesses handed to the interpreter, and
      blocks that end at an A-line, F-line or RTE instruction.
      Causes: a soft-TLB miss (JM high), a device access (JM low), an odd address (JF low), a
      store over translated code (JC low)
  JM  soft-TLB fills | device (MMIO) accesses since refresh (interpreted ones included)
  JF  full code-cache flushes since start (low byte; always "cache full": guest CINV / CPUSH
      never flushes translations) << 24 | guest soft-TLB flushes (PFLUSHA, TC / TTR / root
      writes) since refresh, saturating at FF << 16 | odd-address word / long accesses
  JC  compiles | SMC page invalidations since refresh
Measurement builds ($M68K040_JIT_TIME=1) show these instead of V1, V2, RB, KQ, KT and LD.  T*: share of the
TSC time since the last refresh, two DECIMAL digits per phase:
  T1  in %: translated code | dispatcher | interpreted instructions | platform_poll (without the
      blit and the HUD)
  T2  in 0.1 % (99 = 9.9 % or more): compiler (without publishing) | publishing code (FLUSHC /
      INVAL) | chain patching (without publishing) | page walks (soft-TLB fills)
  T3  in %: screen blit | HUD; low 16 bits (hex): 64-byte code lines published since refresh
  CI  platform polls since refresh << 16 | TSC cycles per retired 68k instruction (hex)
  C1  measured once at boot (hex), cycles per 64-byte line of straight-line code (8 = no stall):
      in the L1 I-cache << 24 | L1 miss, L2 hit << 16 | L2 miss << 8 | 16 * cycles per taken branch
  C2  measured once at boot (hex): cycles to publish one code line << 16 | cycles per line of an
      L1-resident loop right after publishing another line << 8 (as C1's first byte: INVAL keeps the
      I-cache; as its second: INVAL empties it) | cycles per 32-byte data line, L1 miss, L2 hit
Measurement builds leave the first two rows blank and show five pages, 4 s each: the rows above;
rows 00..: microbenchmarks (decode with m68k040_jit_bench.py);
rows A0..: run-time variants; two pages with the block profile (variant A6).  From AB_START_S on,
the variants of m68k040_jit.AB_MODES run for 6 s each in the order AB_ORDER (A0 A6 A8 A7 A1 ...),
again and again; the first 2 s of each are not counted.
  A0..A8  16 * cycles per 68k instruction (without the HUD) << 16 | refreshes counted: A0 normal,
          A1 no screen blit, A2 interpreter only, A3 no chaining, A4 code aligned to 64 bytes,
          A5 threshold 64, A6 per-block profile, A7 code cache limited to 128 KB hot + 160 KB cold,
          A8 cache probe (row RE)
  B0..B4  variant A0, 16 * cycles per instruction spent in: translated | dispatcher, interpreter |
          poll, compiler | publishing, chaining | page walks, blit | HUD
Block profile: the last 4 s of each A6 run, the 12 blocks with the most TSC cycles, k = 0..B:
  Pk  guest PC of the block                    Xk  executions (chained entries included)
  Tk  cycles per execution << 16 | 16 * 68k instructions per execution (both hex, FFFF = more)
  Mk  fewest cycles of one execution << 16 | % of executions less than 32 cycles above that << 8 |
      % of executions 512 cycles or more above it (both percentages in hex); only executions that
      retire as many instructions as the first one counted (one way through the block)
  TS  sum over all blocks: cycles >> 8         XS  executions   NS  68k instructions   RS  blocks run
  RE  cache probe (variant A8): 16 * stall cycles per line when 32 private lines, last touched at the
      previous poll, are read again just before a poll << 16 | just after it (0 = still in L1D,
      ~0090 = L2, ~0650 = evicted from the L2)
  Cycles of a block run to the entry of the next block or to the end of translated code and include
  about 100 cycles of profiling code.
"""

from __future__ import annotations

from m68k040_jit import AB_MODES, AB_ORDER, AB_PROF, JIT_STATS, JIT_TIME, N_PHASES, PH_HUD, PROF_LOG2, PROF_TAB, emit_phase
from m68k040_jit_bench import N_WORDS as N_BENCH_WORDS
from m68k040_stage2 import jit_enabled
from m68k_stage2_bus import (
    OFF_HALTED,
    R_A0,
    R_A1,
    R_A2,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_PC,
    R_RET_LO,
    R_SR,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
)
from quadra_stage2_bootrec import N_REC_ROWS, emit_bootrec_draw
from quadra_stage2_common import (
    Q_GUEST_RAM_PA,
    Q_HUD_STATE,
    Q_SHARED,
    QCFG_F_BOOTREC,
    QCFG_F_FB,
    QCFG_F_HUD,
    QCFG_F_TSC_CLOCK,
    SH_POLLS,
)
from quadra_stage2_io import (
    E,
    Reg,
    SCC_TXT_BASE,
    SCC_TXT_BYTES,
    SCC_TXT_CC,
    SCC_TXT_CL,
    SCC_TXT_COLS,
    SCC_TXT_GRID,
    SCC_TXT_LEN,
    SCC_TXT_LINES,
    SCC_TXT_NL,
)
from quadra_stage2_sys import VIA1_BASE, VIA2_BASE, VB, VIER, VIFR, VSR, VA
from quadra_stage2_sys import A as SYS

HUD_PERIOD_NS = 250_000_000      # TSC mode: 4 Hz
HUD_POLLS = 256                  # deterministic clock: every N platform polls
HUD_MAX_SCALE = 2
LOADER_DIAG_PA = 0x0001FF04
COLOR_LABEL = 0x00FFD040
COLOR_VALUE = 0x00FFFFFF
COLS = 11                        # "XX" + blank + 8 hex digits
CELL_W, CELL_H, ROW_H = 6, 8, 10

# 5x7 font: 7 rows of 5 pixels ("#" = on).
_FONT_SRC = {
    "0": [" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "],
    "1": ["  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    "2": [" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"],
    "3": ["#####", "   # ", "  #  ", "   # ", "    #", "#   #", " ### "],
    "4": ["   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "],
    "5": ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "],
    "6": ["  ## ", " #   ", "#    ", "#### ", "#   #", "#   #", " ### "],
    "7": ["#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "],
    "8": [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "],
    "9": [" ### ", "#   #", "#   #", " ####", "    #", "   # ", " ##  "],
    "A": [" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    "B": ["#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "],
    "C": [" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "],
    "D": ["###  ", "#  # ", "#   #", "#   #", "#   #", "#  # ", "###  "],
    "E": ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"],
    "F": ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "],
    "H": ["#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    "I": [" ### ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    "K": ["#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"],
    "L": ["#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"],
    "M": ["#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"],
    "N": ["#   #", "#   #", "##  #", "# # #", "#  ##", "#   #", "#   #"],
    "O": [" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    "P": ["#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "],
    "Q": [" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"],
    "R": ["#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"],
    "S": [" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "],
    "T": ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
    "V": ["#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "],
    "X": ["#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"],
    "J": ["  ###", "    #", "    #", "    #", "    #", "#   #", " ### "],
    " ": ["     "] * 7,
}
GLYPHS = "0123456789ABCDEF" + "".join(c for c in _FONT_SRC if c not in "0123456789ABCDEF")
GLYPH_ID = {c: i for i, c in enumerate(GLYPHS)}
BLANK = GLYPH_ID[" "]
assert len(GLYPHS) < 0xFF


def glyph_rows(c: str) -> list[int]:
    """7 row bitmaps, bit 4 = leftmost pixel."""
    return [int(r.replace("#", "1").replace(" ", "0"), 2) for r in _FONT_SRC[c]]


def font_words() -> list[int]:
    """2 u32 per glyph: rows 0..3 in word 0 bytes 0..3, rows 4..6 in word 1 bytes 0..2."""
    out = []
    for c in GLYPHS:
        r = glyph_rows(c) + [0]
        out.append(r[0] | r[1] << 8 | r[2] << 16 | r[3] << 24)
        out.append(r[4] | r[5] << 8 | r[6] << 16 | r[7] << 24)
    return out



# ---------------------------------------------------------------------------
# SCC-A diagnostic text: scc_wr (quadra_stage2_io) records ESCC channel A TX bytes (Dross's q800
# console), scc_draw shows the last SCC_TXT_LINES lines of up to SCC_TXT_COLS chars plus the
# newline count ("NL xxxxxxxx", hex).  Full ASCII needs more than the hex HUD's 32 glyphs: its 5x7
# glyphs are reused and the missing uppercase letters and punctuation are added here (lowercase is
# drawn as uppercase; non-printables as spaces).  The state follows the capture fields in CMS RAM.
# ---------------------------------------------------------------------------
_ASCII_EXTRA = {
    "G": [" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ### "],
    "U": ["#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    "W": ["#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"],
    "Y": ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
    "Z": ["#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"],
    "!": ["  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "     ", "  #  "],
    '"': [" # # ", " # # ", "     ", "     ", "     ", "     ", "     "],
    "#": [" # # ", " # # ", "#####", " # # ", "#####", " # # ", " # # "],
    "$": ["  #  ", " ####", "# #  ", " ### ", "  # #", "#### ", "  #  "],
    "%": ["##  #", "##  #", "   # ", "  #  ", " #   ", "#  ##", "#  ##"],
    "&": [" ##  ", "#  # ", "#  # ", " ##  ", "# # #", "#  # ", " ## #"],
    "'": ["  #  ", "  #  ", "     ", "     ", "     ", "     ", "     "],
    "(": ["   # ", "  #  ", " #   ", " #   ", " #   ", "  #  ", "   # "],
    ")": [" #   ", "  #  ", "   # ", "   # ", "   # ", "  #  ", " #   "],
    "*": ["     ", "# # #", " ### ", "#####", " ### ", "# # #", "     "],
    "+": ["     ", "  #  ", "  #  ", "#####", "  #  ", "  #  ", "     "],
    ",": ["     ", "     ", "     ", "     ", "     ", "  #  ", " #   "],
    "-": ["     ", "     ", "     ", "#####", "     ", "     ", "     "],
    ".": ["     ", "     ", "     ", "     ", "     ", "     ", "  #  "],
    "/": ["    #", "    #", "   # ", "  #  ", " #   ", "#    ", "#    "],
    ":": ["     ", "  #  ", "     ", "     ", "     ", "  #  ", "     "],
    ";": ["     ", "  #  ", "     ", "     ", "     ", "  #  ", " #   "],
    "<": ["   # ", "  #  ", " #   ", "#    ", " #   ", "  #  ", "   # "],
    "=": ["     ", "     ", "#####", "     ", "#####", "     ", "     "],
    ">": [" #   ", "  #  ", "   # ", "    #", "   # ", "  #  ", " #   "],
    "?": [" ### ", "#   #", "    #", "   # ", "  #  ", "     ", "  #  "],
    "@": [" ### ", "#   #", "# ###", "# # #", "# ###", "#    ", " ### "],
    "[": [" ### ", " #   ", " #   ", " #   ", " #   ", " #   ", " ### "],
    "\\": ["#    ", "#    ", " #   ", "  #  ", "   # ", "    #", "    #"],
    "]": [" ### ", "   # ", "   # ", "   # ", "   # ", "   # ", " ### "],
    "^": ["  #  ", " # # ", "#   #", "     ", "     ", "     ", "     "],
    "_": ["     ", "     ", "     ", "     ", "     ", "     ", "#####"],
    "`": [" #   ", "  #  ", "     ", "     ", "     ", "     ", "     "],
    "{": ["   # ", "  #  ", "  #  ", " #   ", "  #  ", "  #  ", "   # "],
    "|": ["  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
    "}": [" #   ", "  #  ", "  #  ", "   # ", "  #  ", "  #  ", " #   "],
    "~": ["     ", "     ", " ## #", "#  # ", "     ", "     ", "     "],
}
ASCII_CHARS = "".join(chr(c) for c in range(0x20, 0x7F))
def _ascii_font_src(c: str) -> list[str]:
    if c in _FONT_SRC:
        return _FONT_SRC[c]
    if c in _ASCII_EXTRA:
        return _ASCII_EXTRA[c]
    u = c.upper()                               # lowercase shares its uppercase glyph
    return _FONT_SRC[u] if u in _FONT_SRC else _ASCII_EXTRA[u]


ASCII_FONT = {c: _ascii_font_src(c) for c in ASCII_CHARS}
ASCII_GLYPH = {c: i for i, c in enumerate(ASCII_CHARS)}
assert len(ASCII_CHARS) == 95
for _c, _rows in ASCII_FONT.items():
    assert len(_rows) == 7 and all(len(_r) == 5 for _r in _rows), _c
assert len({tuple(ASCII_FONT[c]) for c in ASCII_CHARS if not c.islower()}) == len(ASCII_CHARS) - 26


def ascii_glyph_rows(c: str) -> list[int]:
    """7 row bitmaps of one printable ASCII character, bit 4 = leftmost pixel."""
    return [int(r.replace("#", "1").replace(" ", "0"), 2) for r in ASCII_FONT[c]]


def ascii_font_words() -> list[int]:
    """2 u32 per ASCII glyph (0x20..0x7E), packed like font_words()."""
    out = []
    for c in ASCII_CHARS:
        r = ascii_glyph_rows(c) + [0]
        out.append(r[0] | r[1] << 8 | r[2] << 16 | r[3] << 24)
        out.append(r[4] | r[5] << 8 | r[6] << 16 | r[7] << 24)
    return out


SCC_TXT_ROW_H = 8                            # 7-px glyph + 1-px gap: 7 rows = 56 px
SCC_TXT_NROWS = SCC_TXT_LINES + 1           # text lines + "NL xxxxxxxx"
SCC_TXT_NCELLS = SCC_TXT_NROWS * SCC_TXT_COLS
SCC_TXT_MAX_SCALE = 1                       # fixed 6x8-px cells (5x7 font)
SCC_TXT_FONT = SCC_TXT_LEN + 4 * SCC_TXT_LINES              # u32 ascii_font_words()
SCC_TXT_CELL = SCC_TXT_FONT + 4 * 2 * len(ASCII_CHARS)      # u32 shadow, row * COLS + col
SCC_TXT_MODE = SCC_TXT_CELL + 4 * SCC_TXT_NCELLS            # dafb_drawn_mode last drawn (-1: redraw)
SCC_TXT_END = SCC_TXT_MODE + 4
SCC_TXT_SIZE = (SCC_TXT_END - SCC_TXT_BASE + 0xFF) & ~0xFF
assert SCC_TXT_SIZE <= 0x2000 and SCC_TXT_BASE + SCC_TXT_SIZE <= 0x00B90000


def scc_geometry(fb_w: int, fb_h: int, mac_w: int, mac_h: int = 480) -> tuple[int, int]:
    """Python mirror of scc_draw's origin and qualification.

    Qualified: the top border at (240, 0) when the 480x56 px block (80 cols x 7 rows, pitch 8)
    fits the framebuffer and is disjoint from the centered Mac screen, the HUD and the boot
    recorder columns (1280x600 with a 640x480 Mac: HUD 94..225, Mac 320..959 x 60..539, recorder
    1054..1185).  Otherwise the bottom-left fallback (8, fb_h - 64)."""
    from quadra_stage2_bootrec import N_REC_ROWS, rec_geometry

    w, h = SCC_TXT_COLS * 6, SCC_TXT_NROWS * SCC_TXT_ROW_H
    mw, mh = min(mac_w, fb_w), min(mac_h, fb_h)
    bx, by = (fb_w - mw) // 2, (fb_h - mh) // 2

    def hits(x: int, y: int, rw: int, rh: int) -> bool:
        return x < 240 + w and x + rw > 240 and y < h and y + rh > 0

    if fb_w >= 240 + w and fb_h >= h and not hits(bx, by, mw, mh):
        hg = hud_geometry(fb_w, fb_h, mac_w)
        if hg is None or not hits(hg[0], hg[1], COLS * CELL_W * hg[2], N_ROWS * ROW_H * hg[2]):
            rx, ry, rs = rec_geometry(fb_w, fb_h, mac_w)
            if not hits(rx, ry, COLS * CELL_W * rs, N_REC_ROWS * ROW_H * rs):
                return 240, 0
    return 8, max(0, fb_h - h - 8)


def scc_rects(fb_w: int, fb_h: int, mac_w: int, mac_h: int = 480) -> dict[str, tuple[int, int, int, int]]:
    """Occupied rectangles (x, y, w, h) for the non-overlap tests: SCC text, HUD, recorder, Mac."""
    from quadra_stage2_bootrec import N_REC_ROWS, rec_geometry

    x0, y0 = scc_geometry(fb_w, fb_h, mac_w, mac_h)
    hg = hud_geometry(fb_w, fb_h, mac_w)
    rx, ry, rs = rec_geometry(fb_w, fb_h, mac_w)
    mw, mh = min(mac_w, fb_w), min(mac_h, fb_h)
    return {
        "scc": (x0, y0, SCC_TXT_COLS * 6, SCC_TXT_NROWS * SCC_TXT_ROW_H),
        "hud": (0, 0, 0, 0) if hg is None else (hg[0], hg[1], COLS * CELL_W * hg[2], N_ROWS * ROW_H * hg[2]),
        "rec": (rx, ry, COLS * CELL_W * rs, N_REC_ROWS * ROW_H * rs),
        "mac": ((fb_w - mw) // 2, (fb_h - mh) // 2, mw, mh),
    }


# HUD rows: (label, value source).  See the module docstring.
ROWS = ("HB", "TS", "IN", "RT", "PC", "SR", "IP", "V1", "V2", "VB", "TK", "MS", "PS", "OB", "KB",
        "MP", "RB", "KQ", "KT", "MT", "AP", "SC", "LD", "JP", "JX", "JI", "JM", "JF", "JC")
if JIT_TIME:      # measurement build ($M68K040_JIT_TIME=1): time rows replace input diagnostics
    ROWS = tuple(r for r in ROWS if r not in ("V1", "V2", "RB", "KQ", "KT", "LD", "PS", "OB")) \
        + ("T1", "T2", "T3", "CI", "C1", "C2")
if not JIT_STATS and jit_enabled():
    ROWS = tuple(r for r in ROWS if r not in ("JP", "JX", "JI"))     # not counted
HUD_TOP = 2 if JIT_TIME else 0   # first rows left blank (the camera crops them)
N_TOP, TOP_PER_PAGE = 12, 6      # measurement build: blocks listed by the profile pages
N_PAGES = 3 + N_TOP // TOP_PER_PAGE
HUD_PAGE_DRAWS = 16              # measurement build: refreshes per page (4 s)
AB_START_S = 40                  # ... start cycling through m68k040_jit.AB_MODES after this many seconds
AB_DRAWS, AB_SKIP = 24, 8        # ... refreshes per variant (6 s), of which the first are not counted
# JIT counters sampled by the J* rows (m68k040_jit OFF_J names), deltas against JPREV[i]
JIT_HUD_VARS = ("ST_JRET", "ST_ENTER", "ST_XM", "ST_XI", "ST_XU", "ST_DV", "ST_MA", "ST_COMPILES",
                "ST_SMC", "TLB_FILLS", "TLB_FLUSHES")
N_ROWS = HUD_TOP + len(ROWS)

# HUD state (Q_HUD_STATE, u32 words)
_F = {}
_off = 0
for _n, _w in (("NEXT", 2), ("CNT", 1), ("MODE", 1), ("RET_LAST", 1), ("RET_HI", 1),
               ("RET_PREV", 1), ("RT_D", 1), ("JPREV", len(JIT_HUD_VARS)),
               *((("PTD", N_PHASES), ("PTSUM", 1), ("POLL_PREV", 1), ("LINES_PREV", 1),
                  ("DRAWS", 1), ("PAGE", 1), ("ABM", 1), ("ABN", 1), ("AINS", len(AB_MODES)), ("ACNT", len(AB_MODES)),
                  ("AB", len(AB_MODES) * N_PHASES), ("TOP", 8 * N_TOP), ("PSUM", 4), ("PK", 1)) if JIT_TIME else ()), ("X0", 1), ("Y0", 1), ("SH", 1), ("STRIDE", 1), ("ON", 1),
               ("FONT", 2 * len(GLYPHS)), ("CELL", (N_ROWS + (N_REC_ROWS if jit_enabled() else 0)) * COLS)):
    _F[_n] = Q_HUD_STATE + _off
    _off += 4 * _w
HUD_STATE_SIZE = _off
assert HUD_STATE_SIZE <= 0x1000


def H(name: str, idx: int = 0) -> int:
    return _F[name] + 4 * idx


def hud_geometry(fb_w: int, fb_h: int, mac_w: int) -> tuple[int, int, int] | None:
    """Python mirror of the native geometry: -> (x0, y0, scale) or None (no room)."""
    border = (fb_w - min(mac_w, fb_w)) // 2
    s = min(HUD_MAX_SCALE, border // 70, max(0, fb_h - 8) // (N_ROWS * ROW_H))
    if s <= 0:
        return None
    return (border - COLS * CELL_W * s) // 2, (fb_h - N_ROWS * ROW_H * s) // 2, s


def _emit_time_pages(a, e, ldh, sth, ldabs, jaddr) -> None:
    """Measurement build: page switching, the microbenchmark page and the variant (A/B) page."""
    nm = len(AB_MODES)

    # hud_ab (after the phase snapshot in PTD / PTSUM): charge it to the current variant and
    # switch variants
    a.label("hud_ab")
    e.enter()
    ldh(R_V0, "ABN")
    e.br_if(R_V0, "!=", 0, "hab_on")
    ldabs(R_V1, SYS("NOW", 1))                  # first seconds: no cycling (NOW >= AB_START_S)
    ldabs(R_V2, SYS("NOW"))
    e.li(R_V3, (AB_START_S * 1_000_000_000) >> 32)
    e.li(R_V4, (AB_START_S * 1_000_000_000) & 0xFFFFFFFF)
    e.br64_lt(R_V2, R_V1, R_V4, R_V3, "hab_ret")
    a.label("hab_on")
    a.addi(R_V0, R_V0, 1)
    sth("ABN", R_V0)
    prof = next(m for m, (f, _) in enumerate(AB_MODES) if f & AB_PROF)
    e.br_if(R_V0, "!=", AB_SKIP, "hab_nz")
    ldh(R_V5, "ABM")
    e.br_if(R_V5, "!=", prof, "hab_ret")
    e.call("jprof_zero")                        # the profile starts here
    a.br("hab_ret")
    a.label("hab_nz")
    e.br_if(R_V0, "<", AB_SKIP, "hab_ret")
    ldh(R_V5, "ABM")
    for name, src in (("AINS", "RT_D"), ("ACNT", None)):
        a.movl(R_V1, H(name))
        a.shladd(R_V1, R_V5, R_V1, 2)
        a.ld32_cms(R_V2, R_V1)
        if src:
            ldh(R_V3, src)
            a.shri(R_V3, R_V3, 8)
            a.add(R_V2, R_V2, R_V3)
        else:
            a.addi(R_V2, R_V2, 1)
        a.st32_cms(R_V1, R_V2)
    a.movl(R_V1, H("AB"))
    for _ in range(N_PHASES):
        a.shladd(R_V1, R_V5, R_V1, 2)
    for i in range(N_PHASES):
        ldh(R_V3, "PTD", i)
        a.shri(R_V3, R_V3, 8)
        a.ld32_cms(R_V2, R_V1)
        a.add(R_V2, R_V2, R_V3)
        a.st32_cms(R_V1, R_V2)
        a.addi(R_V1, R_V1, 4)
    e.br_if(R_V0, "<", AB_DRAWS, "hab_ret")
    e.li(R_V1, 1)                               # next variant (ABN stays != 0)
    sth("ABN", R_V1)
    e.br_if(R_V5, "!=", prof, "hab_np")
    e.call("hud_prof")
    ldh(R_V5, "ABM")
    ldh(R_V0, "AB", prof * N_PHASES)            # phase 0 of this variant = the sum over all blocks
    ldh(R_V1, "PSUM")
    a.add(R_V0, R_V0, R_V1)
    sth("AB", R_V0, prof * N_PHASES)
    a.label("hab_np")
    for m, nxt in zip(AB_ORDER, AB_ORDER[1:] + AB_ORDER[:1]):
        e.br_if(R_V5, "!=", m, f"hab_o{m}")
        e.li(R_V5, nxt)
        a.br("hab_m")
        a.label(f"hab_o{m}")
    a.label("hab_m")
    sth("ABM", R_V5)
    for m, (flags, thresh) in enumerate(AB_MODES):
        e.br_if(R_V5, "!=", m, f"hab_s{m}")
        e.li(R_V1, flags)
        if thresh is None:
            ldabs(R_V2, jaddr("THRESH0"))
        else:
            e.li(R_V2, thresh)
        a.label(f"hab_s{m}")
    a.movl(R_TMP, jaddr("AB"))
    a.st32_cms(R_TMP, R_V1)
    a.movl(R_TMP, jaddr("THRESH"))
    a.st32_cms(R_TMP, R_V2)
    e.call("jit_flush_all")
    a.label("hab_ret")
    e.leave()

    # hud_prof: the N_TOP records with the most cycles -> TOP (PC, executions, cycles, instructions),
    # sums over all records -> PSUM (cycles >> 8, executions, instructions, records used)
    a.label("hud_prof")
    saved = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5)
    e.enter(*saved)
    for i in range(4):
        a.addi(R_T0 + i, 63, 0)
    a.movl(R_V0, PROF_TAB)
    a.movl(R_V1, PROF_TAB + (32 << PROF_LOG2))
    a.label("hpf_s")
    a.addi(R_V2, R_V0, 4)
    a.addi(R_V3, R_V0, 8)
    a.addi(R_V4, R_V0, 12)
    a.ld32_cms(R_V5, R_V2)
    a.ld32_cms(R_V3, R_V3)
    a.ld32_cms(R_V4, R_V4)
    a.shri(R_V3, R_V3, 8)
    a.add(R_T0, R_T0, R_V3)
    a.add(R_T1, R_T1, R_V5)
    a.add(R_T2, R_T2, R_V4)
    e.br_if(R_V5, "==", 0, "hpf_z")
    a.addi(R_T3, R_T3, 1)
    a.label("hpf_z")
    a.addi(R_V0, R_V0, 32)
    e.br_if(R_V0, "<u", Reg(R_V1), "hpf_s")
    for i in range(4):
        sth("PSUM", R_T0 + i, i)
    e.li(R_T0, 0)
    a.label("hpf_k")                            # T1 = best record, T2 = its cycles
    a.movl(R_T1, PROF_TAB)
    e.li(R_T2, 0)
    a.movl(R_V0, PROF_TAB + 8)
    a.movl(R_V1, PROF_TAB + 8 + (32 << PROF_LOG2))
    a.label("hpf_m")
    a.ld32_cms(R_V2, R_V0)
    e.br_if(R_V2, "<=u", Reg(R_T2), "hpf_n")
    a.mov(R_T2, R_V2)
    a.addi(R_T1, R_V0, -8)
    a.label("hpf_n")
    a.addi(R_V0, R_V0, 32)
    e.br_if(R_V0, "<u", Reg(R_V1), "hpf_m")
    a.shli(R_V1, R_T0, 5)
    a.addl(R_V1, R_V1, H("TOP"))
    e.li(R_V3, 0)
    for i in range(8):                          # (cycles last: 0 = not chosen again)
        a.addi(R_V0, R_T1, 4 * i)
        a.ld32_cms(R_V2, R_V0)
        a.st32_cms(R_V1, R_V2)
        a.addi(R_V1, R_V1, 4)
    a.addi(R_V0, R_T1, 8)
    a.st32_cms(R_V0, R_V3)
    a.addi(R_T0, R_T0, 1)
    e.br_if(R_T0, "<", N_TOP, "hpf_k")
    e.leave(*saved)

    # hud_cpi: V0 = 16 * A1 / AINS[A0]: cycles per instruction in 1/16 (A1 = cycles >> 8)
    a.label("hud_cpi")
    e.enter()
    a.movl(R_V1, H("AINS"))
    a.shladd(R_V1, R_A0, R_V1, 2)
    a.ld32_cms(R_A2, R_V1)
    a.shri(R_A0, R_A1, 28)
    a.shli(R_A1, R_A1, 4)
    e.li(R_V0, 0)
    e.br_if(R_A2, "==", 0, "hcp_0")
    e.call("udiv64_32")
    e.br_if(R_V0, "<=u", 0xFFFF, "hcp_0")
    a.movl(R_V0, 0xFFFF)
    a.label("hcp_0")
    e.leave()

    # hud_pages (after the rows of page 0): draw page 1 / 2, switch pages
    a.label("hud_pages")
    e.enter()
    ldh(R_V0, "PAGE")
    e.br_if(R_V0, "==", 0, "hpg_next")
    e.li(R_M4, HUD_TOP)
    e.br_if(R_V0, "!=", 1, "hpg_2")
    a.label("hpg_1l")                           # microbenchmarks: rows 00..
    a.movl(R_V1, jaddr("BN_0"))
    a.shladd(R_V1, R_M4, R_V1, 2)
    a.addi(R_V1, R_V1, -4 * HUD_TOP)
    a.ld32_cms(R_M5, R_V1)
    a.addi(R_A0, R_M4, -HUD_TOP)
    e.call("hud_hexrow")
    e.br_if(R_M4, "<", HUD_TOP + N_BENCH_WORDS, "hpg_1l")
    a.br("hpg_blank")
    a.label("hpg_2")
    e.br_if(R_V0, "==", 2, "hpg_ab")
    # profile: four rows per block (P<k>, X<k>, T<k>, M<k>: see the module docstring)
    a.addi(R_V0, R_V0, -3)
    assert TOP_PER_PAGE == 6
    a.shli(R_V1, R_V0, 2)
    a.shladd(R_V0, R_V0, R_V1, 1)
    sth("PK", R_V0)                             # k (hud_row clobbers T1..T5)
    a.label("hpg_pl")
    for i in range(4):
        ldh(R_T2, "PK")
        a.shli(R_T1, R_T2, 5)
        a.addl(R_T1, R_T1, H("TOP"))
        if i < 2:
            a.addi(R_T1, R_T1, 4 * i)
            a.ld32_cms(R_M5, R_T1)
        elif i == 3:
            a.addi(R_V0, R_T1, 16)              # fewest cycles | % < 32 more | % >= 512 more
            a.ld32_cms(R_M5, R_V0)
            a.andl(R_M5, R_M5, 0xFFFF)
            a.addi(R_V0, R_T1, 20)
            a.ld32_cms(R_T3, R_V0)              # executions counted for this row
            for off in (24, 28):
                a.addi(R_V0, R_T1, off)
                a.ld32_cms(R_A1, R_V0)
                a.shli(R_V0, R_A1, 6)           # * 100 (executions of one profile: < 2^25)
                a.shli(R_V1, R_A1, 5)
                a.add(R_V0, R_V0, R_V1)
                a.shladd(R_A1, R_A1, R_V0, 2)
                a.mov(R_A2, R_T3)
                e.li(R_A0, 0)
                e.li(R_V0, 0)
                lbl = a.uid("hpgd")
                e.br_if(R_A2, "==", 0, lbl)
                e.call("udiv64_32")
                a.label(lbl)
                a.andl(R_V0, R_V0, 0xFF)
                a.shli(R_M5, R_M5, 8)
                a.or_(R_M5, R_M5, R_V0)
        else:
            e.li(R_M5, 0)
            for off, sh in ((8, 0), (12, 4)):
                a.addi(R_V0, R_T1, off)
                a.ld32_cms(R_A1, R_V0)
                a.addi(R_V0, R_T1, 4)
                a.ld32_cms(R_A2, R_V0)
                e.li(R_A0, 0)
                if sh:
                    a.shri(R_A0, R_A1, 32 - sh)
                    a.shli(R_A1, R_A1, sh)
                e.li(R_V0, 0)
                lbl = a.uid("hpgd")
                e.br_if(R_A2, "==", 0, lbl)
                e.call("udiv64_32")
                e.br_if(R_V0, "<=u", 0xFFFF, lbl)
                a.movl(R_V0, 0xFFFF)
                a.label(lbl)
                a.shli(R_M5, R_M5, 16)
                a.or_(R_M5, R_M5, R_V0)
        a.shli(R_T0, R_T2, 8)
        a.ori(R_T0, R_T0, GLYPH_ID["PXTM"[i]])
        e.call("hud_row")
        a.addi(R_M4, R_M4, 1)
    ldh(R_V0, "PK")
    a.addi(R_V0, R_V0, 1)
    sth("PK", R_V0)
    e.br_if(R_V0, "==", TOP_PER_PAGE, "hpg_pe")
    e.br_if(R_V0, "<", N_TOP, "hpg_pl")
    a.label("hpg_pe")
    # totals: first page TS cycles >> 8, XS executions, NS instructions; second page RS records
    ldh(R_V0, "PAGE")
    e.br_if(R_V0, "!=", 3, "hpg_p4")
    for i, c in enumerate("TXN"):
        ldh(R_M5, "PSUM", i)
        e.li(R_T0, GLYPH_ID[c] | GLYPH_ID["S"] << 8)
        e.call("hud_row")
        a.addi(R_M4, R_M4, 1)
    a.br("hpg_blank")
    a.label("hpg_p4")
    ldh(R_M5, "PSUM", 3)
    e.li(R_T0, GLYPH_ID["R"] | GLYPH_ID["S"] << 8)
    e.call("hud_row")
    a.addi(R_M4, R_M4, 1)
    e.li(R_M5, 0)                               # RE: cache residency probe (AA): before | after the poll
    for v in ("PB_IN", "PB_OUT"):               # 16 * cycles per line = sum * 16 / (N * 32)
        ldabs(R_A1, jaddr(v))
        ldabs(R_A2, jaddr("PB_N"))
        a.shli(R_A2, R_A2, 1)
        e.li(R_A0, 0)
        e.li(R_V0, 48)
        lbl = a.uid("hpgd")
        e.br_if(R_A2, "==", 0, lbl)
        e.call("udiv64_32")
        a.label(lbl)
        a.addi(R_V0, R_V0, -48)                 # 3 molecules per load
        a.andl(R_V0, R_V0, 0xFFFF)
        a.shli(R_M5, R_M5, 16)
        a.or_(R_M5, R_M5, R_V0)
    e.li(R_T0, GLYPH_ID["R"] | GLYPH_ID["E"] << 8)
    e.call("hud_row")
    a.addi(R_M4, R_M4, 1)
    a.br("hpg_blank")
    a.label("hpg_ab")
    for m in range(nm):                         # A0..: cycles / insn (without the HUD) | refreshes
        e.li(R_T3, 0)
        for i in range(N_PHASES):
            if i != PH_HUD:
                ldh(R_V0, "AB", m * N_PHASES + i)
                a.add(R_T3, R_T3, R_V0)
        e.li(R_A0, m)
        a.mov(R_A1, R_T3)
        e.call("hud_cpi")
        a.shli(R_M5, R_V0, 16)
        ldh(R_V0, "ACNT", m)
        a.andl(R_V0, R_V0, 0xFFFF)
        a.or_(R_M5, R_M5, R_V0)
        e.li(R_A0, 0xA0 + m)
        e.call("hud_hexrow")
    for i in range(0, N_PHASES, 2):             # per phase, normal variant
        e.li(R_A0, 0)
        ldh(R_A1, "AB", i)
        e.call("hud_cpi")
        a.shli(R_M5, R_V0, 16)
        e.li(R_A0, 0)
        ldh(R_A1, "AB", i + 1)
        e.call("hud_cpi")
        a.or_(R_M5, R_M5, R_V0)
        e.li(R_A0, 0xB0 + i // 2)
        e.call("hud_hexrow")
    a.label("hpg_blank")
    e.br_if(R_M4, ">=", N_ROWS, "hpg_next")
    for col in range(COLS):
        e.li(R_A0, BLANK)
        e.li(R_A1, col)
        e.call("hud_cell")
    a.addi(R_M4, R_M4, 1)
    a.br("hpg_blank")
    a.label("hpg_next")
    ldh(R_V0, "DRAWS")
    a.addi(R_V0, R_V0, 1)
    e.br_if(R_V0, "<", HUD_PAGE_DRAWS, "hpg_same")
    ldh(R_V1, "PAGE")
    a.addi(R_V1, R_V1, 1)
    e.br_if(R_V1, "<", N_PAGES, "hpg_p")
    e.li(R_V1, 0)
    a.label("hpg_p")
    sth("PAGE", R_V1)
    e.li(R_V0, 0)
    a.label("hpg_same")
    sth("DRAWS", R_V0)
    e.leave()

    # hud_hexrow(A0 = row label 00..FF, M4 = row, M5 = value): draw, M4 += 1
    a.label("hud_hexrow")
    e.enter()
    a.shri(R_T0, R_A0, 4)
    a.andi(R_V0, R_A0, 15)
    a.shli(R_V0, R_V0, 8)
    a.or_(R_T0, R_T0, R_V0)
    e.call("hud_row")
    a.addi(R_M4, R_M4, 1)
    e.leave()


def emit_scc_draw(a, e) -> None:
    """scc_draw: SCC-A diagnostic serial text (quadra_stage2_io.SCC_TXT_*), drawn with QCFG_F_HUD
    or QCFG_F_BOOTREC once any TX byte has been recorded.  Shows the ring's last SCC_TXT_LINES
    lines (uppercase ASCII, SCC_TXT_COLS chars each) and a row "NL xxxxxxxx" (newline count in
    hex).  Origin (scc_geometry): the top border at (240, 0) when the 480x56 px block is clear
    of the centered Mac screen, the HUD and the boot recorder (1280x600 / 640x480: HUD x
    94..225, Mac y 60..539, recorder x 1054..1185), else the bottom-left fallback (8,
    fb_height - 64).  Fixed 6x8-pixel cells; only cells whose glyph changed are drawn (shadow in
    SCC_TXT_CELL), so a refresh costs 560 shadow compares plus the changed glyphs.  Saves
    T0..T5, M0..M5, F0..F3; clobbers V0..V5, A0..A2, TMP, TMP2, like hud_draw."""
    saved = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5,
             R_F0, R_F1, R_F2, R_F3)
    w, h = SCC_TXT_COLS * 6, SCC_TXT_NROWS * SCC_TXT_ROW_H

    a.label("scc_draw")
    e.enter(*saved)
    a.movl(R_TMP, SCC_TXT_BYTES)
    a.ld32_cms(R_V0, R_TMP)
    e.br_if(R_V0, "==", 0, "sd_ret")            # nothing written yet
    e.ld(R_V0, "dafb_fb_phys")
    e.br_if(R_V0, "==", 0, "sd_ret")
    e.ld(R_A0, "dafb_drawn_mode")
    e.br_if(R_A0, "<", 0, "sd_ret")
    # invalidate the cell shadow on a mode change (the blit cleared the framebuffer)
    a.movl(R_TMP, SCC_TXT_MODE)
    a.ld32_cms(R_V1, R_TMP)
    e.br_if(R_A0, "==", Reg(R_V1), "sd_geom")
    a.movl(R_TMP, SCC_TXT_MODE)
    a.st32_cms(R_TMP, R_A0)
    a.movl(R_V0, SCC_TXT_CELL)
    a.movl(R_V1, SCC_TXT_CELL + 4 * SCC_TXT_NCELLS)
    e.li(R_V2, -1)
    a.label("sd_inv")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "sd_inv")
    a.label("sd_geom")
    e.call("dafb_mode_params")                  # A0 = mode -> V0 depth, V1 mac_w, V2 mac_h
    e.br_if(R_V0, "==", 0, "sd_ret")
    e.ld(R_V0, "dafb_fb_w")
    e.ld(R_V3, "dafb_fb_h")
    e.ld(R_M3, "dafb_fb_stride")
    e.br_if(R_V1, "<=u", Reg(R_V0), "sd_mw1")   # clamp the Mac size to the framebuffer
    a.mov(R_V1, R_V0)
    a.label("sd_mw1")
    e.br_if(R_V2, "<=u", Reg(R_V3), "sd_mh1")
    a.mov(R_V2, R_V3)
    a.label("sd_mh1")
    a.sub(R_A0, R_V0, R_V1)
    a.shri(R_A0, R_A0, 1)                       # A0 = bx (border width)
    a.sub(R_A1, R_V3, R_V2)
    a.shri(R_A1, R_A1, 1)                       # A1 = by

    def disjoint_or_fail(x: int, y: int, rw: int, rh: int, fail: str) -> None:
        """Branch to `fail` if rect (x, y, rw, rh) intersects the 480x56 block at (240, 0)."""
        sk = e.uid("sdq")
        e.li(R_TMP, 240 + w)
        e.br_if(x, ">=u", Reg(R_TMP), sk)
        a.add(R_TMP2, x, rw)
        e.li(R_TMP, 240)
        e.br_if(R_TMP2, "<=u", Reg(R_TMP), sk)
        e.li(R_TMP, h)
        e.br_if(y, ">=u", Reg(R_TMP), sk)
        a.add(R_TMP2, y, rh)
        e.br_if(R_TMP2, "==", 0, sk)
        a.br(fail)
        a.label(sk)

    e.li(R_V5, 0)                               # qualified = 0
    e.li(R_TMP, 240 + w)
    e.br_if(R_V0, "<u", Reg(R_TMP), "sd_qual_done")     # fb_w < 720
    e.li(R_TMP, h)
    e.br_if(R_V3, "<u", Reg(R_TMP), "sd_qual_done")     # fb_h < 56
    disjoint_or_fail(R_A0, R_A1, R_V1, R_V2, "sd_qual_done")    # centered Mac screen
    # HUD column, same scale rule as hud_draw (2 / 1 / off)
    e.li(R_V4, 1)
    e.li(R_TMP, 2 * 70)
    e.br_if(R_A0, "<u", Reg(R_TMP), "sd_hs1")
    e.li(R_TMP, 8 + N_ROWS * ROW_H * 2)
    e.br_if(R_V3, "<u", Reg(R_TMP), "sd_hs1")
    e.li(R_V4, 2)
    a.br("sd_hs_ok")
    a.label("sd_hs1")
    e.li(R_TMP, 70)
    e.br_if(R_A0, "<u", Reg(R_TMP), "sd_q_ok")  # no HUD column
    e.li(R_TMP, 8 + N_ROWS * ROW_H)
    e.br_if(R_V3, "<u", Reg(R_TMP), "sd_q_ok")
    a.label("sd_hs_ok")
    e.li(R_T0, COLS * CELL_W)                   # HUD w = 66*scale
    e.li(R_T3, N_ROWS * ROW_H)                  # HUD h = N_ROWS*ROW_H*scale
    hs = e.uid("sdhs")
    e.br_if(R_V4, "==", 1, hs)
    a.shli(R_T0, R_T0, 1)
    a.shli(R_T3, R_T3, 1)
    a.label(hs)
    a.sub(R_T1, R_A0, R_T0)
    a.shri(R_T1, R_T1, 1)                       # HUD x
    a.sub(R_T4, R_V3, R_T3)
    a.shri(R_T4, R_T4, 1)                       # HUD y
    disjoint_or_fail(R_T1, R_T4, R_T0, R_T3, "sd_qual_done")
    a.label("sd_q_ok")
    # boot recorder column (rec_geometry)
    e.li(R_V4, 1)
    e.li(R_TMP, 1024)
    e.br_if(R_V0, "<u", Reg(R_TMP), "sd_rs_ok")
    e.li(R_TMP, 8 + N_REC_ROWS * ROW_H * 2)
    e.br_if(R_V3, "<u", Reg(R_TMP), "sd_rs_ok")
    e.li(R_V4, 2)
    a.label("sd_rs_ok")
    e.li(R_T0, COLS * CELL_W)                   # recorder w = 66*scale
    e.li(R_T3, N_REC_ROWS * ROW_H)              # recorder h = N_REC_ROWS*ROW_H*scale
    rs = e.uid("sdrs")
    e.br_if(R_V4, "==", 1, rs)
    a.shli(R_T0, R_T0, 1)
    a.shli(R_T3, R_T3, 1)
    a.label(rs)
    e.br_if(R_A0, ">=u", Reg(R_T0), "sd_rx_b")
    a.sub(R_T1, R_V0, R_T0)
    a.addi(R_T1, R_T1, -8)
    a.br("sd_rx_done")
    a.label("sd_rx_b")
    a.sub(R_T1, R_V0, R_A0)                     # fb_w - border
    a.sub(R_TMP, R_A0, R_T0)
    a.shri(R_TMP, R_TMP, 1)
    a.add(R_T1, R_T1, R_TMP)
    a.label("sd_rx_done")
    a.sub(R_T4, R_V3, R_T3)
    a.shri(R_T4, R_T4, 1)                       # recorder y
    disjoint_or_fail(R_T1, R_T4, R_T0, R_T3, "sd_qual_done")
    e.li(R_V5, 1)                               # qualified: top border at (240, 0)
    a.label("sd_qual_done")
    e.br_if(R_V5, "!=", 0, "sd_top")
    e.li(R_M0, 8)                               # bottom-left fallback
    e.li(R_V0, h + 8)
    e.br_if(R_V3, ">=u", Reg(R_V0), "sd_yov")
    e.li(R_M1, 0)
    a.br("sd_go")
    a.label("sd_yov")
    a.sub(R_M1, R_V3, R_V0)
    a.br("sd_go")
    a.label("sd_top")
    e.li(R_M0, 240)
    e.li(R_M1, 0)
    a.label("sd_go")
    # first displayed row is the oldest line after the current one: (CL + 1) % LINES
    a.movl(R_TMP, SCC_TXT_CL)
    a.ld32_cms(R_M4, R_TMP)
    a.addi(R_M4, R_M4, 1)
    e.br_if(R_M4, "<u", SCC_TXT_LINES, "sd_cl0")
    e.li(R_M4, 0)
    a.label("sd_cl0")
    e.li(R_M2, 0)                               # display row 0..LINES-1, then LINES = count
    a.label("sd_row")
    e.br_if(R_M2, "==", SCC_TXT_LINES, "sd_nlrow")
    a.movl(R_TMP, SCC_TXT_LEN)
    a.shladd(R_TMP, R_M4, R_TMP, 2)
    a.ld32_cms(R_T0, R_TMP)                     # T0 = length of this line
    e.li(R_M5, 0)                               # col
    a.label("sd_col")
    e.li(R_A0, 0)
    e.br_if(R_M5, ">=u", Reg(R_T0), "sd_cell")
    a.shli(R_V0, R_M4, 6)
    a.shli(R_V1, R_M4, 4)
    a.add(R_V0, R_V0, R_V1)
    a.add(R_V0, R_V0, R_M5)                     # line*80 + col
    a.movl(R_V1, SCC_TXT_GRID)
    a.shladd(R_V0, R_V0, R_V1, 2)
    a.ld32_cms(R_V2, R_V0)                      # recorded byte
    a.addi(R_V1, R_V2, -97)
    e.br_if(R_V1, ">=u", 26, "sd_hi")
    a.addi(R_V2, R_V2, -32)                     # lowercase -> uppercase
    a.label("sd_hi")
    a.addi(R_A0, R_V2, -32)
    e.br_if(R_A0, "<u", len(ASCII_CHARS), "sd_cell")
    e.li(R_A0, 0)                               # non-printable -> space
    a.label("sd_cell")
    a.mov(R_A1, R_M5)
    a.movl(R_A2, COLOR_VALUE)
    e.call("scc_cell")
    a.addi(R_M5, R_M5, 1)
    e.br_if(R_M5, "<u", SCC_TXT_COLS, "sd_col")
    a.addi(R_M4, R_M4, 1)
    e.br_if(R_M4, "<u", SCC_TXT_LINES, "sd_ln")
    e.li(R_M4, 0)
    a.label("sd_ln")
    a.addi(R_M2, R_M2, 1)
    a.br("sd_row")
    # newline count row: "NL " + 8 hex digits, then blanks
    a.label("sd_nlrow")
    a.movl(R_TMP, SCC_TXT_NL)
    a.ld32_cms(R_M4, R_TMP)
    e.li(R_M5, 0)
    a.label("sd_nlcol")
    e.li(R_A0, 0)
    a.movl(R_A2, COLOR_VALUE)
    e.br_if(R_M5, "==", 0, "sd_nln")
    e.br_if(R_M5, "==", 1, "sd_nll")
    e.br_if(R_M5, "<u", 3, "sd_nlc")
    e.br_if(R_M5, ">=u", 11, "sd_nlc")
    a.shri(R_V0, R_M4, 28)
    a.andi(R_V0, R_V0, 0xF)
    a.addi(R_A0, R_V0, ASCII_GLYPH["0"])
    a.shli(R_M4, R_M4, 4)
    a.br("sd_nlc")
    a.label("sd_nln")
    e.li(R_A0, ASCII_GLYPH["N"])
    a.movl(R_A2, COLOR_LABEL)
    a.br("sd_nlc")
    a.label("sd_nll")
    e.li(R_A0, ASCII_GLYPH["L"])
    a.movl(R_A2, COLOR_LABEL)
    a.label("sd_nlc")
    a.mov(R_A1, R_M5)
    e.call("scc_cell")
    a.addi(R_M5, R_M5, 1)
    e.br_if(R_M5, "<u", SCC_TXT_COLS, "sd_nlcol")
    a.label("sd_ret")
    e.leave(*saved)

    # scc_cell(A0 = ASCII glyph 0..94, A1 = col, A2 = color; M0 = x0, M1 = y0, M2 = row, M3 =
    # fb stride): draw the 5x7 glyph at (x0 + col*6, y0 + row*8) if it differs from the shadow.
    # T1/T2 = font rows, T3 = color, T4 = rows left, T5 = line offset, F1 = pixels left,
    # F2 = bits, F3 = pixel offset.  Preserves T0, M0..M5 and A2's callers' state.
    a.label("scc_cell")
    a.shli(R_V0, R_M2, 6)
    a.shli(R_V1, R_M2, 4)
    a.add(R_V0, R_V0, R_V1)
    a.add(R_V0, R_V0, R_A1)                     # idx = row*80 + col
    a.movl(R_V1, SCC_TXT_CELL)
    a.shladd(R_V1, R_V0, R_V1, 2)
    a.ld32_cms(R_V2, R_V1)
    e.br_if(R_V2, "!=", Reg(R_A0), "sc_draw")
    a.ret()
    a.label("sc_draw")
    a.st32_cms(R_V1, R_A0)
    e.enter()
    a.mov(R_T3, R_A2)
    a.movl(R_V1, SCC_TXT_FONT)
    a.shladd(R_V1, R_A0, R_V1, 3)
    a.ld32_cms(R_T1, R_V1)
    a.addi(R_V1, R_V1, 4)
    a.ld32_cms(R_T2, R_V1)
    a.shli(R_V0, R_A1, 2)
    a.shli(R_V1, R_A1, 1)
    a.add(R_V0, R_V0, R_V1)
    a.add(R_V0, R_V0, R_M0)                     # x
    a.shli(R_T5, R_V0, 2)                       # 4*x
    a.shli(R_V0, R_M2, 3)                       # row*8 (pitch 8)
    a.add(R_A0, R_V0, R_M1)                     # y
    a.mov(R_A1, R_M3)
    e.li(R_A2, 0)
    e.call("hw_mul64")
    a.add(R_T5, R_T5, R_V0)
    e.li(R_T4, 7)
    a.label("sc_row")
    a.andl(R_F2, R_T1, 0xFF)
    a.shri(R_T1, R_T1, 8)
    a.shli(R_V0, R_T2, 24)
    a.or_(R_T1, R_T1, R_V0)
    a.shri(R_T2, R_T2, 8)
    a.label("sc_srow")
    a.mov(R_F3, R_T5)
    e.li(R_F1, 5)
    a.label("sc_px")
    a.mov(R_A1, R_T3)
    e.br_bits(R_F2, 0x10, "sc_on")
    e.li(R_A1, 0)
    a.label("sc_on")
    a.shli(R_F2, R_F2, 1)
    a.mov(R_A0, R_F3)
    e.call("fb_store")
    a.addi(R_F3, R_F3, 4)
    a.addi(R_F1, R_F1, -1)
    e.br_if(R_F1, "!=", 0, "sc_px")
    a.add(R_T5, R_T5, R_M3)
    a.addi(R_T4, R_T4, -1)
    e.br_if(R_T4, "!=", 0, "sc_row")
    e.leave()


def emit_s4_screen(a, e) -> None:
    """Full-screen legible shutdown diagnostic (S4 path only, after the guest has stopped).

    Called from s4_redraw (quadra_stage2_s4) in place of the tiny HUD/SCC overlay.  It clears
    the visible linear framebuffer ONCE per S4 entry, then on later updates clears only the
    previous text rectangle and redraws.  Draws the non-empty SCC-A ring lines (S4 status/abort
    and diagnostic lines) centred in the framebuffer with the 5x7 SCC font at a fixed scale
    chosen for 40 columns x 6 lines (up to 5), white on dark, so the last phase/abort is
    readable with no HUD overlap.  Falls back to hud_force_draw when there is no usable linear
    framebuffer (emulator/banked mode or no displayed mode).  Preserves M/V/T/A/F registers.

    Timing: the one full clear is fb_w*fb_h fb_store calls (768k at 1280x600); later updates
    clear only prev_n rows * prev_maxlen*6*s columns (~small) plus the drawn glyph pixels.
    Called from s4_redraw at S4 entry and after io_quiesce/OHCI+audio/RTC/PM1 (and on aborts);
    no rendering is done after PMU/EC prep before SLP.
    """
    BG = 0x00101820
    FG = 0x00FFFFFF
    SCR_COLS = 40                     # layout columns; scale chosen so 40 cols x 6 lines fit

    def lds(r: int, name: str, idx: int = 0) -> None:
        a.movl(R_TMP, SYS(name, idx))
        a.ld32_cms(r, R_TMP)

    def sts(name: str, r: int, idx: int = 0) -> None:
        assert r != R_TMP
        a.movl(R_TMP, SYS(name, idx))
        a.st32_cms(R_TMP, r)

    savg = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5)
    # s4_screen_glyph: A0 = x pixel, A1 = y pixel, A2 = glyph index 0..94
    a.label("s4_screen_glyph")
    e.enter(*savg)
    a.mov(R_T0, R_A0)
    a.mov(R_T1, R_A1)
    a.mov(R_T2, R_A2)
    # V2 = starting byte offset = y * fb_stride + x * 4
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_M3)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.shli(R_V2, R_T0, 2)
    a.add(R_V2, R_V2, R_V0)
    # V1 = rowstep = fb_stride * scale (after the offset multiply, which clobbers V1)
    a.mov(R_A0, R_M3)
    a.mov(R_A1, R_M2)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.mov(R_V1, R_V0)
    # V3 = font word0 (rows 0..3), V5 = font word1 (rows 4..7)
    a.movl(R_V0, SCC_TXT_FONT)
    a.shli(R_V3, R_T2, 3)
    a.add(R_V0, R_V0, R_V3)
    a.ld32_cms(R_V3, R_V0)
    a.addi(R_V0, R_V0, 4)
    a.ld32_cms(R_V5, R_V0)
    for ry in range(7):
        src = R_V3 if ry < 4 else R_V5
        sh = (ry if ry < 4 else ry - 4) * 8
        if sh:
            a.shri(R_V0, src, sh)
        else:
            a.mov(R_V0, src)
        a.andl(R_V4, R_V0, 0xFF)
        a.mov(R_T1, R_M2)                # scale sub-rows left
        a.mov(R_T2, R_V2)                # byte offset of this framebuffer row
        lsub = a.uid("s4g_sub")
        lpx = a.uid("s4g_px")
        lsc = a.uid("s4g_sc")
        lon = a.uid("s4g_on")
        ldn = a.uid("s4g_dn")
        a.label(lsub)
        a.mov(R_T0, R_V4)                # row bits for each sub-row
        a.mov(R_T3, R_T2)                # x byte offset in this row
        e.li(R_T4, 5)
        a.label(lpx)
        e.br_bits(R_T0, 0x10, lon)
        a.movl(R_A1, BG)
        a.br(ldn)
        a.label(lon)
        a.movl(R_A1, FG)
        a.label(ldn)
        a.mov(R_T5, R_M2)                # scale sub-columns left
        a.label(lsc)
        a.mov(R_A0, R_T3)
        e.call("fb_store")
        a.addi(R_T3, R_T3, 4)
        a.addi(R_T5, R_T5, -1)
        e.br_if(R_T5, "!=", 0, lsc)
        a.shli(R_T0, R_T0, 1)
        a.addi(R_T4, R_T4, -1)
        e.br_if(R_T4, "!=", 0, lpx)
        a.add(R_T2, R_T2, R_M3)
        a.addi(R_T1, R_T1, -1)
        e.br_if(R_T1, "!=", 0, lsub)
        a.add(R_V2, R_V2, R_V1)
    e.leave(*savg)

    saved = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5,
             R_V0, R_V1, R_V2, R_V3, R_V4, R_V5, R_A0, R_A1, R_A2, R_F0, R_F1, R_F2, R_F3)
    a.label("s4_screen_draw")
    e.enter(*saved)
    # Only with HUD/recorder output enabled and a linear framebuffer in a drawn mode.
    a.movl(R_TMP, SYS("FLAGS"))
    a.ld32_cms(R_V0, R_TMP)
    a.andl(R_V0, R_V0, QCFG_F_HUD | QCFG_F_BOOTREC)
    e.br_if(R_V0, "==", 0, "s4sd_fallback")
    e.ld(R_V0, "dafb_fb_phys")
    e.br_if(R_V0, "==", 0, "s4sd_fallback")
    e.ld(R_V0, "dafb_fb_kind")
    e.br_if(R_V0, "!=", 0, "s4sd_fallback")
    e.ld(R_V0, "dafb_drawn_mode")
    e.br_if(R_V0, "<", 0, "s4sd_fallback")
    e.ld(R_M0, "dafb_fb_w")
    e.ld(R_M1, "dafb_fb_h")
    e.ld(R_M3, "dafb_fb_stride")
    e.br_if(R_M0, "<u", 64, "s4sd_done")
    e.br_if(R_M1, "<u", 24, "s4sd_done")
    # First pass over the 6-line ring: count non-empty lines (V5) and max length (V1).
    a.movl(R_TMP, SCC_TXT_CL)
    a.ld32_cms(R_T0, R_TMP)
    a.addi(R_T0, R_T0, 1)
    e.br_if(R_T0, "<u", SCC_TXT_LINES, "s4sd_start_ok")
    e.li(R_T0, 0)
    a.label("s4sd_start_ok")
    a.mov(R_T3, R_T0)
    e.li(R_T4, 0)
    e.li(R_T1, 0)
    e.li(R_T2, 1)
    a.label("s4sd_cnt_loop")
    a.movl(R_TMP, SCC_TXT_LEN)
    a.shli(R_V0, R_T3, 2)
    a.add(R_TMP, R_TMP, R_V0)
    a.ld32_cms(R_V0, R_TMP)
    e.br_if(R_V0, "==", 0, "s4sd_cnt_next")
    a.addi(R_T1, R_T1, 1)
    e.br_if(R_V0, "<=u", Reg(R_T2), "s4sd_cnt_next")
    a.mov(R_T2, R_V0)
    a.label("s4sd_cnt_next")
    a.addi(R_T3, R_T3, 1)
    e.br_if(R_T3, "<u", SCC_TXT_LINES, "s4sd_idx_ok")
    e.li(R_T3, 0)
    a.label("s4sd_idx_ok")
    a.addi(R_T4, R_T4, 1)
    e.br_if(R_T4, "<u", SCC_TXT_LINES, "s4sd_cnt_loop")
    e.br_if(R_T1, "==", 0, "s4sd_done")
    sts("S4_SCR", R_T1, 3)              # new n (survives helper clobbers)
    sts("S4_SCR", R_T2, 4)              # new maxlen
    # Fixed scale for SCR_COLS x 6 lines: min((w-16)/(6*40), (h-16)/(48), 5), >= 1
    a.addi(R_A1, R_M0, -16)
    e.li(R_A2, 6 * SCR_COLS)
    a.addi(R_A0, 63, 0)
    e.call("udiv64_32")
    a.mov(R_T3, R_V0)
    a.addi(R_A1, R_M1, -16)
    e.li(R_A2, 48)
    a.addi(R_A0, 63, 0)
    e.call("udiv64_32")
    a.mov(R_V2, R_V0)
    e.br_if(R_T3, ">=u", Reg(R_V2), "s4sd_s1")
    a.mov(R_V2, R_T3)
    a.label("s4sd_s1")
    e.li(R_V3, 5)
    e.br_if(R_V2, "<=u", Reg(R_V3), "s4sd_s2")
    a.mov(R_V2, R_V3)
    a.label("s4sd_s2")
    e.br_if(R_V2, "!=", 0, "s4sd_s3")
    e.li(R_V2, 1)
    a.label("s4sd_s3")
    a.mov(R_M2, R_V2)                   # scale
    # x0 = (fb_w - SCR_COLS*6*s)/2 ; y0 = (fb_h - 6*8*s)/2
    a.mov(R_A0, R_M2)
    e.li(R_A1, 6 * SCR_COLS)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.sub(R_M4, R_M0, R_V0)
    a.shri(R_M4, R_M4, 1)
    a.shli(R_V0, R_M2, 3)               # 8*s
    a.mov(R_A0, R_V0)
    e.li(R_A1, 6)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.sub(R_M5, R_M1, R_V0)
    a.shri(R_M5, R_M5, 1)
    # Screen state: S4_SCR[0] init, [1] prev_n, [2] prev_maxlen, [3] new_n, [4] new_maxlen.
    lds(R_V3, "S4_SCR", 0)
    e.br_if(R_V3, "!=", 0, "s4sd_partial")
    # First call: full screen clear.
    a.movl(R_V4, BG)
    e.li(R_T0, 0)
    e.li(R_T1, 0)
    a.label("s4sd_clr_row")
    e.br_if(R_T0, ">=u", Reg(R_M1), "s4sd_clr_done")
    e.li(R_T2, 0)
    a.mov(R_T3, R_T1)
    a.label("s4sd_clr_px")
    e.br_if(R_T2, ">=u", Reg(R_M0), "s4sd_clr_nextrow")
    a.mov(R_A0, R_T3)
    a.mov(R_A1, R_V4)
    e.call("fb_store")
    a.addi(R_T3, R_T3, 4)
    a.addi(R_T2, R_T2, 1)
    a.br("s4sd_clr_px")
    a.label("s4sd_clr_nextrow")
    a.add(R_T1, R_T1, R_M3)
    a.addi(R_T0, R_T0, 1)
    a.br("s4sd_clr_row")
    a.label("s4sd_clr_done")
    e.li(R_V3, 1)
    sts("S4_SCR", R_V3, 0)
    a.br("s4sd_clear_ok")
    # Later calls: clear only the previous text rectangle (prev_n rows x prev_maxlen cols).
    a.label("s4sd_partial")
    lds(R_T0, "S4_SCR", 1)              # prev_n
    e.br_if(R_T0, "==", 0, "s4sd_clear_ok")
    lds(R_T2, "S4_SCR", 2)              # prev_maxlen
    a.movl(R_V4, BG)
    # rows in pixels = prev_n * 8 * scale (T0)
    a.shli(R_V3, R_M2, 3)
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_V3)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.mov(R_T0, R_V0)                   # rows left
    # pixel cols = prev_maxlen * 6 * scale (T3)
    a.mov(R_A0, R_T2)
    e.li(R_A1, 6)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.mov(R_V5, R_V0)
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_V5)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.mov(R_T4, R_V0)                   # cols per row
    # starting byte offset = y0*stride + x0*4 (T1)
    a.mov(R_A0, R_M5)
    a.mov(R_A1, R_M3)
    a.addi(R_A2, 63, 0)
    e.call("hw_mul64")
    a.mov(R_T1, R_V0)
    a.shli(R_V0, R_M4, 2)
    a.add(R_T1, R_T1, R_V0)
    a.label("s4sd_prow")
    e.br_if(R_T0, "==", 0, "s4sd_clear_ok")
    e.li(R_T2, 0)
    a.mov(R_T3, R_T1)
    a.label("s4sd_ppx")
    e.br_if(R_T2, ">=u", Reg(R_T4), "s4sd_pnext")
    a.mov(R_A0, R_T3)
    a.mov(R_A1, R_V4)
    e.call("fb_store")
    a.addi(R_T3, R_T3, 4)
    a.addi(R_T2, R_T2, 1)
    a.br("s4sd_ppx")
    a.label("s4sd_pnext")
    a.add(R_T1, R_T1, R_M3)
    a.addi(R_T0, R_T0, -1)
    a.br("s4sd_prow")
    a.label("s4sd_clear_ok")
    lds(R_V3, "S4_SCR", 3)
    sts("S4_SCR", R_V3, 1)              # prev_n = new n
    lds(R_V3, "S4_SCR", 4)
    sts("S4_SCR", R_V3, 2)              # prev_maxlen = new maxlen
    # Draw the non-empty ring lines in chronological order starting at (CL+1)%6.
    a.movl(R_TMP, SCC_TXT_CL)
    a.ld32_cms(R_T0, R_TMP)
    a.addi(R_T0, R_T0, 1)
    e.br_if(R_T0, "<u", SCC_TXT_LINES, "s4sd_draw_start_ok")
    e.li(R_T0, 0)
    a.label("s4sd_draw_start_ok")
    a.mov(R_T2, R_M5)                    # current y
    e.li(R_T1, 0)                        # slot counter
    a.label("s4sd_line_loop")
    a.movl(R_TMP, SCC_TXT_LEN)
    a.shli(R_V0, R_T0, 2)
    a.add(R_TMP, R_TMP, R_V0)
    a.ld32_cms(R_T5, R_TMP)
    e.br_if(R_T5, "==", 0, "s4sd_line_next")
    e.br_if(R_T5, "<=u", SCC_TXT_COLS, "s4sd_len_ok")
    e.li(R_T5, SCC_TXT_COLS)
    a.label("s4sd_len_ok")
    a.mov(R_V2, R_M4)                    # x
    e.li(R_T3, 0)                        # column
    a.label("s4sd_col_loop")
    e.br_if(R_T3, ">=u", Reg(R_T5), "s4sd_line_done")
    a.shli(R_V0, R_T0, 6)
    a.shli(R_V1, R_T0, 4)
    a.add(R_V0, R_V0, R_V1)
    a.add(R_V0, R_V0, R_T3)
    a.shli(R_V0, R_V0, 2)
    a.movl(R_V1, SCC_TXT_GRID)
    a.add(R_V0, R_V0, R_V1)
    a.ld32_cms(R_V1, R_V0)
    # uppercase a-z, map non-printable to space, index = ASCII - 32
    hi = a.uid("s4sd_hi")
    e.br_if(R_V1, "<u", 97, hi)
    e.br_if(R_V1, ">=u", 123, hi)
    a.addi(R_V1, R_V1, -32)
    a.label(hi)
    ok = a.uid("s4sd_chok")
    e.br_if(R_V1, ">=u", 32, ok)
    e.li(R_V1, 32)
    a.label(ok)
    a.addi(R_V1, R_V1, -32)
    a.mov(R_A0, R_V2)
    a.mov(R_A1, R_T2)
    a.mov(R_A2, R_V1)
    e.call("s4_screen_glyph")
    a.shli(R_V0, R_M2, 2)
    a.shli(R_V3, R_M2, 1)
    a.add(R_V0, R_V0, R_V3)
    a.add(R_V2, R_V2, R_V0)
    a.addi(R_T3, R_T3, 1)
    a.br("s4sd_col_loop")
    a.label("s4sd_line_done")
    a.shli(R_V0, R_M2, 3)
    a.add(R_T2, R_T2, R_V0)
    a.label("s4sd_line_next")
    a.addi(R_T0, R_T0, 1)
    e.br_if(R_T0, "<u", SCC_TXT_LINES, "s4sd_idx2_ok")
    e.li(R_T0, 0)
    a.label("s4sd_idx2_ok")
    a.addi(R_T1, R_T1, 1)
    e.br_if(R_T1, "<u", SCC_TXT_LINES, "s4sd_line_loop")
    a.br("s4sd_done")
    a.label("s4sd_fallback")
    e.call("hud_force_draw")
    a.label("s4sd_done")
    e.leave(*saved)

def emit_quadra_hud(a) -> None:
    e = E(a)

    def ldh(r: int, name: str, idx: int = 0) -> None:
        a.movl(R_TMP, H(name, idx))
        a.ld32_cms(r, R_TMP)

    def sth(name: str, r: int, idx: int = 0) -> None:
        a.movl(R_TMP, H(name, idx))
        a.st32_cms(R_TMP, r)

    def lds(r: int, name: str, idx: int = 0) -> None:
        a.movl(R_TMP, SYS(name, idx))
        a.ld32_cms(r, R_TMP)

    def ldabs(r: int, addr: int) -> None:
        a.movl(R_TMP, addr)
        a.ld32_cms(r, R_TMP)

    rec = getattr(a, "JIT", False)              # boot recorder (quadra_stage2_bootrec.py)
    shown = QCFG_F_HUD | (QCFG_F_BOOTREC if rec else 0)

    # ------------------------------------------------------------------ hud_init
    a.label("hud_init")
    e.enter()
    lds(R_V0, "FLAGS")
    e.br_bits(R_V0, shown, "hi_ret", set_=False)
    a.movl(R_V0, Q_HUD_STATE)
    a.movl(R_V1, Q_HUD_STATE + HUD_STATE_SIZE)
    e.li(R_V2, 0)
    a.label("hi_z")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "hi_z")
    for i, w in enumerate(font_words()):
        if w:
            a.movl(R_V0, w)
            sth("FONT", R_V0, i)
    e.li(R_V0, -1)
    sth("MODE", R_V0)
    # SCC-A text state (quadra_stage2_io.SCC_TXT_BASE): zero ring/lines/cells, copy its ASCII
    # font, mark the last drawn mode invalid so the first refresh draws everything.
    a.movl(R_V0, SCC_TXT_BASE)
    a.movl(R_V1, SCC_TXT_BASE + SCC_TXT_SIZE)
    e.li(R_V2, 0)
    a.label("hi_sz")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "hi_sz")
    for i, w in enumerate(ascii_font_words()):
        if w:
            a.movl(R_V0, w)
            a.movl(R_TMP, SCC_TXT_FONT + 4 * i)
            a.st32_cms(R_TMP, R_V0)
    e.li(R_V0, -1)
    a.movl(R_TMP, SCC_TXT_MODE)
    a.st32_cms(R_TMP, R_V0)
    a.label("hi_ret")
    e.leave()

    # ------------------------------------------------------------------ hud_poll (cheap path)
    # Called from platform_poll after io_poll; preserves everything but V*, A*, TMP*, LR.
    a.label("hud_poll")
    lds(R_V0, "FLAGS")
    e.br_bits(R_V0, shown, "hp_ret", set_=False)
    e.br_bits(R_V0, QCFG_F_FB, "hp_ret", set_=False)
    e.br_bits(R_V0, QCFG_F_TSC_CLOCK, "hp_tsc")
    ldh(R_V1, "CNT")
    a.addi(R_V1, R_V1, -1)
    e.br_if(R_V1, "<=", 0, "hp_cnt0")
    sth("CNT", R_V1)
    a.ret()
    a.label("hp_cnt0")
    e.li(R_V1, HUD_POLLS)
    sth("CNT", R_V1)
    a.br("hp_draw")
    a.label("hp_tsc")
    lds(R_V0, "NOW")
    lds(R_V1, "NOW", 1)
    ldh(R_V2, "NEXT")
    ldh(R_V3, "NEXT", 1)
    e.br64_lt(R_V0, R_V1, R_V2, R_V3, "hp_ret")
    a.movl(R_V2, HUD_PERIOD_NS)
    e.li(R_V3, 0)
    e.add64(R_V0, R_V1, R_V0, R_V1, R_V2, R_V3)
    sth("NEXT", R_V0)
    sth("NEXT", R_V1, 1)
    a.br("hp_draw")
    a.label("hp_ret")
    a.ret()
    # Force an immediate refresh outside the periodic hud_poll cadence (S4 status/abort paths,
    # while platform_poll is no longer running). Same gates as hp_draw; preserves T0..T5/M0..M5/
    # F0..F3 like hud_draw/scc_draw, clobbers V*, A*, TMP*.
    a.label("hud_force_draw")
    e.enter()
    lds(R_V0, "FLAGS")
    e.br_bits(R_V0, shown, "hfd_ret", set_=False)
    lds(R_V0, "FLAGS")
    e.br_bits(R_V0, QCFG_F_FB, "hfd_ret", set_=False)
    lds(R_V0, "FLAGS")
    e.br_bits(R_V0, QCFG_F_HUD, "hfd_rec", set_=False)
    e.call("hud_draw")
    a.label("hfd_rec")
    if rec:
        lds(R_V0, "FLAGS")
        e.br_bits(R_V0, QCFG_F_BOOTREC, "hfd_scc", set_=False)
        e.call("rec_draw")
        a.label("hfd_scc")
    e.call("scc_draw")
    a.label("hfd_ret")
    e.leave()
    # One refresh: the HUD (QCFG_F_HUD), the boot recorder (QCFG_F_BOOTREC, JIT builds), and
    # the SCC-A serial text (drawn with either flag).
    a.label("hp_draw")
    lds(R_V0, "FLAGS")
    e.enter()
    e.br_bits(R_V0, QCFG_F_HUD, "hp_rec", set_=False)
    e.call("hud_draw")                  # (clobbers V0..: reload the flags for the next test)
    a.label("hp_rec")
    if rec:
        lds(R_V0, "FLAGS")
        e.br_bits(R_V0, QCFG_F_BOOTREC, "hp_scc", set_=False)
        e.call("rec_draw")
        a.label("hp_scc")
    e.call("scc_draw")
    e.leave()

    # ------------------------------------------------------------------ hud_draw
    # M0 = x0, M1 = y0, M2 = scale shift (0/1), M3 = fb stride, M4 = row, M5 = row value
    saved = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5,
             R_F0, R_F1, R_F2, R_F3)
    a.label("hud_draw")
    e.enter(*saved)
    emit_phase(a, PH_HUD, push=True)
    # 64-bit retired-instruction count (own wrap tracking: works in both clock modes)
    ldh(R_V0, "RET_LAST")
    ldh(R_V1, "RET_HI")
    e.br_if(R_RET_LO, ">=u", Reg(R_V0), "hd_nw")
    a.addi(R_V1, R_V1, 1)
    sth("RET_HI", R_V1)
    a.label("hd_nw")
    sth("RET_LAST", R_RET_LO)
    # geometry from the mode the blit last drew (it clears the host FB on mode changes)
    e.ld(R_V0, "dafb_fb_phys")
    e.br_if(R_V0, "==", 0, "hd_ret")
    e.ld(R_A0, "dafb_drawn_mode")
    e.br_if(R_A0, "<", 0, "hd_ret")
    ldh(R_V1, "MODE")
    e.br_if(R_A0, "==", Reg(R_V1), "hd_geom_ok")
    sth("MODE", R_A0)
    e.call("dafb_mode_params")          # V0 depth, V1 width
    e.li(R_V5, 0)
    sth("ON", R_V5)
    e.br_if(R_V0, "==", 0, "hd_ret")
    e.ld(R_V2, "dafb_fb_w")
    e.ld(R_V3, "dafb_fb_h")
    e.br_if(R_V1, "<=u", Reg(R_V2), "hd_w_ok")
    a.mov(R_V1, R_V2)
    a.label("hd_w_ok")
    a.sub(R_V4, R_V2, R_V1)
    a.shri(R_V4, R_V4, 1)               # border width
    # scale 2 if border >= 140 and fb_h - 8 >= rows*20, else 1 if border >= 70 and fits, else off
    e.li(R_M2, 1)
    e.br_if(R_V4, "<u", 2 * 70, "hd_s1")
    e.br_if(R_V3, "<u", 8 + N_ROWS * ROW_H * 2, "hd_s1")
    a.br("hd_s_ok")
    a.label("hd_s1")
    e.li(R_M2, 0)
    e.br_if(R_V4, "<u", 70, "hd_ret")
    e.br_if(R_V3, "<u", 8 + N_ROWS * ROW_H, "hd_ret")
    a.label("hd_s_ok")
    sth("SH", R_M2)
    e.li(R_V0, COLS * CELL_W)
    a.sll(R_V0, R_V0, R_M2)
    a.sub(R_V0, R_V4, R_V0)
    a.shri(R_V0, R_V0, 1)
    sth("X0", R_V0)
    e.li(R_V0, N_ROWS * ROW_H)
    a.sll(R_V0, R_V0, R_M2)
    a.sub(R_V0, R_V3, R_V0)
    a.shri(R_V0, R_V0, 1)
    sth("Y0", R_V0)
    e.ld(R_V0, "dafb_fb_stride")
    sth("STRIDE", R_V0)
    # invalidate every cell
    a.movl(R_V0, H("CELL"))
    a.movl(R_V1, H("CELL", N_ROWS * COLS))
    e.li(R_V2, -1)
    a.label("hd_inv")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "hd_inv")
    e.li(R_V5, 1)
    sth("ON", R_V5)
    a.label("hd_geom_ok")
    ldh(R_V0, "ON")
    e.br_if(R_V0, "==", 0, "hd_ret")
    ldh(R_M0, "X0")
    ldh(R_M1, "Y0")
    ldh(R_M2, "SH")
    ldh(R_M3, "STRIDE")

    def byte_of(dst: int, src: int, shift: int) -> None:
        if shift:
            a.shri(dst, src, shift)
            a.andl(dst, dst, 0xFF)
        else:
            a.andl(dst, src, 0xFF)

    def pack_bytes(addrs: list[int]) -> None:
        """M5 = byte(addr0)<<24 | byte(addr1)<<16 | ... (u32 SYS words, low byte each)."""
        e.li(R_M5, 0)
        for addr in addrs:
            ldabs(R_V0, addr)
            a.andl(R_V0, R_V0, 0xFF)
            a.shli(R_M5, R_M5, 8)
            a.or_(R_M5, R_M5, R_V0)

    def pack16(hi: int, lo: int) -> None:
        ldabs(R_M5, hi)
        a.shli(R_M5, R_M5, 16)
        ldabs(R_V0, lo)
        a.andl(R_V0, R_V0, 0xFFFF)
        a.or_(R_M5, R_M5, R_V0)

    def guest_be32(dst: int, gpa: int) -> None:
        a.movl(R_TMP, Q_GUEST_RAM_PA + gpa)
        a.ld32_phys(dst, R_TMP)
        a.bswap32(dst, dst)

    def jaddr(name: str) -> int:
        from m68k040_jit import OFF_J
        from m68k040_stage2 import M040_STATE_BASE, OFF4_TLB_FLUSHES, OFF4_TLB_MISSES

        off = {"TLB_FILLS": OFF4_TLB_MISSES, "TLB_FLUSHES": OFF4_TLB_FLUSHES}.get(name)
        return M040_STATE_BASE + (OFF_J[name] if off is None else off)

    def jdelta(dst: int, name: str) -> None:
        """dst = JIT counter `name` - its value at the previous refresh (clobbers V0..V2)."""
        i = JIT_HUD_VARS.index(name)
        ldabs(R_V1, jaddr(name))
        ldh(R_V2, "JPREV", i)
        sth("JPREV", R_V1, i)
        a.sub(dst, R_V1, R_V2)

    def sat(r: int, mx: int) -> None:
        lbl = a.uid("hsat")
        e.br_if(r, "<=u", mx, lbl)
        a.movl(r, mx)
        a.label(lbl)

    def pct_bytes(first: int, last: int, scale: int) -> None:
        """M5 = PTD[first..last-1] * scale / PTSUM, two decimal digits each (99 = more)."""
        e.li(R_M5, 0)
        for i in range(first, last):
            ldh(R_A0, "PTD", i)
            e.li(R_A1, scale)
            e.li(R_A2, 0)
            e.call("hw_mul64")                  # V0 lo, V1 hi
            a.mov(R_A1, R_V0)
            a.mov(R_A0, R_V1)
            ldh(R_A2, "PTSUM")
            a.ori(R_A2, R_A2, 1)
            e.call("udiv64_32")
            sat(R_V0, 99)
            a.mov(R_T3, R_V0)
            a.mov(R_A1, R_V0)
            e.li(R_A0, 0)
            e.li(R_A2, 10)
            e.call("udiv64_32")                 # BCD = pct + 6 * (pct / 10)
            a.shli(R_V1, R_V0, 2)
            a.shli(R_V0, R_V0, 1)
            a.add(R_V0, R_V0, R_V1)
            a.add(R_V0, R_V0, R_T3)
            a.shli(R_M5, R_M5, 8)
            a.or_(R_M5, R_M5, R_V0)

    for row, label in enumerate(ROWS):
        if label == "HB":
            ldabs(R_M5, Q_SHARED + SH_POLLS)
        elif label == "TS":
            lds(R_A0, "NOW", 1)
            lds(R_A1, "NOW")
            a.movl(R_A2, 1_000_000_000)
            e.call("udiv64_32")
            a.mov(R_M5, R_V0)
        elif label == "IN":
            ldh(R_V0, "RET_HI")
            a.shli(R_M5, R_V0, 12)
            a.shri(R_V0, R_RET_LO, 20)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "RT":
            ldh(R_V0, "RET_PREV")
            a.sub(R_M5, R_RET_LO, R_V0)
            sth("RET_PREV", R_RET_LO)
            sth("RT_D", R_M5)
        elif label == "PC":
            a.mov(R_M5, R_PC)
        elif label == "SR":
            a.ld_st(R_V0, OFF_HALTED)
            a.shli(R_V0, R_V0, 16)
            a.andl(R_M5, R_SR, 0xFFFF)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "IP":
            lds(R_V0, "GLUE_IPR")
            a.shli(R_M5, R_V0, 8)
            lds(R_V0, "GLUE_LVL")
            a.andl(R_V0, R_V0, 0xFF)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "V1":
            pack_bytes([VIA1_BASE + VIFR, VIA1_BASE + VIER, VIA1_BASE + VB, VIA1_BASE + VSR])
        elif label == "V2":
            pack_bytes([VIA2_BASE + VIFR, VIA2_BASE + VIER, VIA2_BASE + VA, VIA2_BASE + VB])
        elif label == "VB":
            e.ld(R_M5, "hud_vbl")
        elif label == "TK":
            guest_be32(R_V0, 0x168)
            guest_be32(R_V1, 0x16C)
            a.shli(R_M5, R_V0, 16)
            a.shri(R_V1, R_V1, 16)
            a.or_(R_M5, R_M5, R_V1)
        elif label == "MS":
            guest_be32(R_M5, 0x830)
        elif label == "PS":
            lds(R_M5, "HUD_PS2P")
        elif label == "OB":
            lds(R_M5, "HUD_OBF")
        elif label == "KB":
            pack16(SYS("HUD_KBD"), SYS("HUD_AUX"))
        elif label == "MP":
            pack16(SYS("HUD_PKT"), SYS("HUD_APF"))
        elif label == "RB":
            lds(R_M5, "HUD_RAW")
        elif label == "KQ":
            pack_bytes([SYS("KBD_COUNT"), SYS("MS_DX"), SYS("MS_DY")])
        elif label == "KT":
            pack16(SYS("HUD_KT"), SYS("HUD_KTD"))
        elif label == "MT":
            pack16(SYS("HUD_MT"), SYS("HUD_MTD"))
        elif label == "AP":
            lds(R_V0, "AP_EN")
            a.shli(R_M5, R_V0, 28)
            lds(R_V0, "AP_BLK")
            a.andi(R_V0, R_V0, 0xF)
            a.shli(R_V0, R_V0, 24)
            a.or_(R_M5, R_M5, R_V0)
            lds(R_V0, "AP_CMD")
            a.andl(R_V0, R_V0, 0xFF)
            a.shli(R_V0, R_V0, 16)
            a.or_(R_M5, R_M5, R_V0)
            lds(R_V0, "AP_MASK")
            a.andl(R_V0, R_V0, 0xFFFF)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "SC":
            e.ld(R_M5, "hud_scsi")
        elif label == "LD":
            a.movl(R_TMP, LOADER_DIAG_PA)
            a.ld32_phys(R_M5, R_TMP)
        elif label == "T1":
            e.li(R_T3, 0)                       # snapshot and clear the phase accumulators
            for i in range(N_PHASES):
                e.li(R_V1, 0)
                ldabs(R_V0, jaddr(f"PT_{i}"))
                a.st32_cms(R_TMP, R_V1)
                sth("PTD", R_V0, i)
                a.add(R_T3, R_T3, R_V0)
            sth("PTSUM", R_T3)
            e.call("hud_ab")
            pct_bytes(0, 4, 100)
        elif label == "T2":
            pct_bytes(4, 8, 1000)
        elif label == "T3":
            pct_bytes(8, 10, 100)
            a.shli(R_M5, R_M5, 16)
            ldabs(R_V0, jaddr("PT_LINES"))
            ldh(R_V1, "LINES_PREV")
            sth("LINES_PREV", R_V0)
            a.sub(R_V0, R_V0, R_V1)
            sat(R_V0, 0xFFFF)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "CI":
            e.li(R_A0, 0)
            ldh(R_A1, "PTSUM")
            ldh(R_A2, "RT_D")
            e.li(R_M5, 0)
            e.br_if(R_A2, "==", 0, "hci_0")
            e.call("udiv64_32")
            sat(R_V0, 0xFFFF)
            a.mov(R_M5, R_V0)
            a.label("hci_0")
            ldabs(R_V1, Q_SHARED + SH_POLLS)
            ldh(R_V2, "POLL_PREV")
            sth("POLL_PREV", R_V1)
            a.sub(R_V0, R_V1, R_V2)
            sat(R_V0, 0xFFFF)
            a.shli(R_V0, R_V0, 16)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "C1":
            ldabs(R_M5, jaddr("PT_CAL"))
        elif label == "C2":
            ldabs(R_M5, jaddr("PT_CAL2"))
        elif label[0] == "J":
            if not getattr(a, "JIT", False):
                e.li(R_M5, 0)
            elif label == "JP":
                jdelta(R_T1, "ST_JRET")
                ldh(R_T2, "RT_D")
                # pct = jit * 100 / total (both scaled down to < 2^24 first)
                e.br_if(R_T2, "<u", 1 << 24, "hj_small")
                a.shri(R_T1, R_T1, 8)
                a.shri(R_T2, R_T2, 8)
                a.label("hj_small")
                e.li(R_M5, 0)
                e.br_if(R_T2, "==", 0, "hj_nopct")
                a.shli(R_V0, R_T1, 6)
                a.shli(R_V1, R_T1, 5)
                a.add(R_V0, R_V0, R_V1)
                a.shli(R_V1, R_T1, 2)
                a.add(R_A1, R_V0, R_V1)         # jit * 100
                e.li(R_A0, 0)
                a.mov(R_A2, R_T2)
                e.call("udiv64_32")
                a.shli(R_M5, R_V0, 24)
                a.label("hj_nopct")
                jdelta(R_V0, "ST_ENTER")
                sat(R_V0, 0xFFFFFF)
                a.or_(R_M5, R_M5, R_V0)
            elif label == "JI":
                jdelta(R_M5, "ST_XI")
            elif label in ("JX", "JM", "JC"):
                hi, lo = {"JX": ("ST_XM", "ST_XU"), "JM": ("TLB_FILLS", "ST_DV"),
                          "JC": ("ST_COMPILES", "ST_SMC")}[label]
                jdelta(R_V0, hi)
                sat(R_V0, 0xFFFF)
                a.shli(R_M5, R_V0, 16)
                jdelta(R_V0, lo)
                sat(R_V0, 0xFFFF)
                a.or_(R_M5, R_M5, R_V0)
            elif label == "JF":
                ldabs(R_V0, jaddr("ST_FLUSHES"))
                a.shli(R_M5, R_V0, 24)
                jdelta(R_V0, "TLB_FLUSHES")
                sat(R_V0, 0xFF)
                a.shli(R_V0, R_V0, 16)
                a.or_(R_M5, R_M5, R_V0)
                jdelta(R_V0, "ST_MA")
                sat(R_V0, 0xFFFF)
                a.or_(R_M5, R_M5, R_V0)
            else:  # pragma: no cover
                raise AssertionError(label)
        else:  # pragma: no cover
            raise AssertionError(label)
        e.li(R_M4, HUD_TOP + row)
        e.li(R_T0, GLYPH_ID[label[0]] | GLYPH_ID[label[1]] << 8)
        if JIT_TIME:
            ldh(R_V0, "PAGE")
            e.br_if(R_V0, "!=", 0, f"hd_np{row}")
        e.call("hud_row")
        if JIT_TIME:
            a.label(f"hd_np{row}")
    if JIT_TIME:
        e.call("hud_pages")
    a.label("hd_ret")
    emit_phase(a, PH_HUD, pop=True)
    e.leave(*saved)

    if JIT_TIME:
        _emit_time_pages(a, e, ldh, sth, ldabs, jaddr)
    if rec:
        emit_bootrec_draw(a, e, N_ROWS, saved)
    emit_scc_draw(a, e)
    emit_s4_screen(a, e)

    # hud_row(M4 = row, M5 = value, T0 = label glyph ids): update the row's 11 cells
    a.label("hud_row")
    e.enter()
    for col in range(COLS):
        if col == 0:
            a.andl(R_A0, R_T0, 0xFF)
        elif col == 1:
            byte_of(R_A0, R_T0, 8)
        elif col == 2:
            e.li(R_A0, BLANK)
        else:
            sh = 28 - 4 * (col - 3)
            if sh:
                a.shri(R_A0, R_M5, sh)
                a.andi(R_A0, R_A0, 0xF)
            else:
                a.andi(R_A0, R_M5, 0xF)
        e.li(R_A1, col)
        if col < 2:
            a.movl(R_A2, COLOR_LABEL)
        else:
            a.movl(R_A2, COLOR_VALUE)
        e.call("hud_cell")
    e.leave()

    # hud_cell(A0 = glyph, A1 = col, A2 = color; M4 = row): draw if the cell's glyph changed.
    # T1/T2 = font rows, T3 = color, T4 = pixel rows left, T5 = line offset,
    # F0 = scale rows left, F1 = pixels left in line, F2 = bits, F3 = pixel offset
    a.label("hud_cell")
    a.shli(R_V0, R_M4, 3)
    a.shli(R_V1, R_M4, 1)
    a.add(R_V0, R_V0, R_V1)
    a.add(R_V0, R_V0, R_M4)
    a.add(R_V0, R_V0, R_A1)             # idx = row*11 + col
    a.movl(R_V1, H("CELL"))
    a.shladd(R_V1, R_V0, R_V1, 2)
    a.ld32_cms(R_V2, R_V1)
    e.br_if(R_V2, "!=", Reg(R_A0), "hc_draw")
    a.ret()
    a.label("hc_draw")
    a.st32_cms(R_V1, R_A0)
    e.enter()
    a.mov(R_T3, R_A2)
    a.movl(R_V1, H("FONT"))
    a.shladd(R_V1, R_A0, R_V1, 3)
    a.ld32_cms(R_T1, R_V1)
    a.addi(R_V1, R_V1, 4)
    a.ld32_cms(R_T2, R_V1)
    # x = x0 + col*6 << sh ; y = y0 + row*10 << sh ; T5 = y*stride + 4*x
    a.shli(R_V0, R_A1, 2)
    a.shli(R_V1, R_A1, 1)
    a.add(R_V0, R_V0, R_V1)
    a.sll(R_V0, R_V0, R_M2)
    a.add(R_V0, R_V0, R_M0)
    a.shli(R_T5, R_V0, 2)               # 4*x (temporarily)
    a.shli(R_V0, R_M4, 3)
    a.shli(R_V1, R_M4, 1)
    a.add(R_V0, R_V0, R_V1)
    a.sll(R_V0, R_V0, R_M2)
    a.add(R_A0, R_V0, R_M1)
    a.mov(R_A1, R_M3)
    e.li(R_A2, 0)
    e.call("hw_mul64")
    a.add(R_T5, R_T5, R_V0)
    e.li(R_T4, CELL_H)
    a.label("hc_row")
    a.andl(R_F2, R_T1, 0xFF)            # this pixel row's bits
    a.shri(R_T1, R_T1, 8)
    a.shli(R_V0, R_T2, 24)
    a.or_(R_T1, R_T1, R_V0)
    a.shri(R_T2, R_T2, 8)
    e.li(R_F0, 1)
    a.sll(R_F0, R_F0, R_M2)             # scale rows
    a.label("hc_srow")
    a.mov(R_F3, R_T5)
    e.li(R_F1, CELL_W)
    a.label("hc_px")
    a.mov(R_A1, R_T3)
    e.br_bits(R_F2, 0x10, "hc_on")
    e.li(R_A1, 0)
    a.label("hc_on")
    a.shli(R_F2, R_F2, 1)
    a.mov(R_A0, R_F3)
    e.call("fb_store")
    a.addi(R_F3, R_F3, 4)
    e.br_if(R_M2, "==", 0, "hc_px1")
    a.shri(R_V0, R_F2, 1)               # (scale 2) same pixel again
    a.mov(R_A1, R_T3)
    e.br_bits(R_V0, 0x10, "hc_on2")
    e.li(R_A1, 0)
    a.label("hc_on2")
    a.mov(R_A0, R_F3)
    e.call("fb_store")
    a.addi(R_F3, R_F3, 4)
    a.label("hc_px1")
    a.addi(R_F1, R_F1, -1)
    e.br_if(R_F1, "!=", 0, "hc_px")
    a.shri(R_F2, R_F2, CELL_W)          # restore the row byte for the next scaled row
    a.add(R_T5, R_T5, R_M3)
    a.addi(R_F0, R_F0, -1)
    e.br_if(R_F0, "!=", 0, "hc_srow")
    a.addi(R_T4, R_T4, -1)
    e.br_if(R_T4, "!=", 0, "hc_row")
    e.leave()


__all__ = ["emit_quadra_hud", "hud_geometry", "ROWS", "GLYPHS", "font_words", "glyph_rows",
           "HUD_PERIOD_NS", "HUD_POLLS", "COLOR_LABEL", "COLOR_VALUE", "CELL_W", "CELL_H",
           "ROW_H", "COLS"]
