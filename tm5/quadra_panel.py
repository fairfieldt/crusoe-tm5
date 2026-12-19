"""Native-panel screen sizes (e.g. the VAIO PCG-C1MSX's 1280x600) for the emulated Quadra 800.

The Quadra's built-in video is DAFB; its declaration ROM lives in the main ROM (the "universal"
sResource directory at 0xF2D36 of the F1ACAD13 ROM) and only describes Apple's fixed monitor
timings (512x384 ... 1152x870).  No stock sense code gives 1280x600, and QEMU's macfb mode table
has no such mode either.  So, like `mac_plus.patch_rom_screen_size` for the 68000 build, we patch
the ROM *at load time* (the ROM is copyrighted: never commit it or bytes copied from it):

* The DAFB PrimaryInit (sExec at ROM 0xF867A) maps the monitor sense code to a "monitor id",
  then to a video sResource through the table at ROM 0xF9C64 (indexed by the VRAM-size code).
  QEMU's macfb VGA type senses as id 8 ("VGA/SVGA" family) and the VRAM probe (macfb has 4 MiB)
  reports 2 MiB, so the ROM selects sRsrc 0xCB = 640x480 at 1/2/4/8/32 bpp, with sRsrc 0xEB
  (800x600 SuperVGA) as the family alternative offered by Monitors -> Options.
* We give sRsrc 0xCB new contents -- built in the zero-filled gap at ROM 0xFF7D0..0xFFFA0 (just
  below the decl-ROM's trailing sExec block; never referenced) and wired in by repointing its
  directory entries -- so the stock DAFB PrimaryInit + driver and System 7.5.3 run unmodified:
    - video parameter blocks (VPBlocks) for 1/2/4/8/32 bpp: bounds W x H, rowBytes W (1-8 bpp,
      the DAFB convention of one row pitch for all indexed depths) or 4*W (32 bpp);
    - MinorLength = 32 bpp frame size;
    - the DAFB video-parameter block (sVidParmDir 0x7E entry, ROM directory 0xF534E): per-depth
      DAFB row words (rowBytes / 4, programmed into DAFB register 0x08 = macfb "mode_ctrl1"),
      the gray-fill geometry used by PrimaryInit/GrayPage (64-bit words per row - 1, row skip),
      and the active-height-minus-one word.  The CRTC timing words are kept (an emulator only
      scans VRAM; real DAFB timing is irrelevant here);
    - the family-mode name ("1280x600 ...", sRsrcVidNames directory 0xF327A) shown by Monitors.
* The ROM checksum is verified by the startup diagnostics, so the stored checksum (first long)
  is recomputed.  Nothing else identifies this ROM by checksum (System 7.5.3 keys its ROM
  patches on the ROM version word 0x067C and the box flag).

The emulated DAFB then needs mode-table entries for the new geometry: `panel_mode_table` gives
them in QEMU macfb `MacFbMode` form (type, depth, mode_ctrl1, mode_ctrl2, width, height, stride,
offset).  They use a display type of their own, `MACFB_DISPLAY_PANEL`, that senses exactly like
QEMU's VGA type, so the default 640x480/800x600 VGA modes and their QEMU parity are untouched.
The 800x600 entries are kept (Monitors can still pick the 0xEB SuperVGA family mode).

16 bpp would need the DAFB-II "ACDC" RAMDAC (ROM table 0xF9CC4, sRsrcs 0xE2..0xF9), which QEMU's
macfb does not model (reads of 0x220 return 0), so like QEMU we stay on the 1-8 + 32 bpp tables.
"""

from __future__ import annotations

import struct

MACFB_DISPLAY_VGA = 13
MACFB_DISPLAY_PANEL = 15                  # tm5 extension: VGA sense, ROM-patched sRsrc 0xCB
PANEL_SENSE = (MACFB_DISPLAY_PANEL, 0x7, 0x5)   # same sense/ext-sense as QEMU's VGA
PANEL_SIZES: tuple[tuple[int, int], ...] = ((1280, 600),)
PANEL_VRAM_OFFSET = 0x1000                # sRsrc 0xCB MinorBaseOS (DAFB VADDR 8 << 9)
MACFB_VRAM_SIZE = 4 << 20

ROM_SIZE = 1 << 20
ROM_CHECKSUM = 0xF1ACAD13                 # Quadra 610/650/800 (+ Centris) universal ROM
FREE_START, FREE_END = 0xFF7D0, 0xFFFA0   # zero-filled, unreferenced (sExec at 0xFFFB0)
DIR_UNIVERSAL = 0xF2D36                   # sResource directory (board + video sRsrcs)
DIR_VIDPARM = 0xF534E                     # DAFB video-parameter blocks, keyed by sRsrc id
DIR_VIDNAMES = 0xF327A                    # sRsrcVidNames blocks, keyed by sRsrc id
SRSRC_VGA_2MB = 0xCB                      # monitor id 8 (VGA/SVGA), 2 MiB VRAM
DEPTHS = (1, 2, 4, 8, 16, 32)             # order of the per-depth records in the vid params
VIDPARM_REC0, VIDPARM_REC_SIZE = 0x24, 46
# stock per-depth DAFB "mode_ctrl2" (register 0x0C) values of sRsrc 0xCB; the driver ORs in 0x100
STOCK_CTRL2 = {1: 0x61E, 2: 0x60E, 4: 0x606, 8: 0x602, 16: 0x600, 32: 0x6FF}
# QEMU macfb VGA 800x600 entries (sRsrc 0xEB, the family alternative)
_SVGA_800 = ((1, 0xD0, 0x70E, 0x340), (2, 0xD0, 0x706, 0x340), (4, 0xD0, 0x702, 0x340),
             (8, 0xD0, 0x700, 0x340), (24, 0x340, 0x100, 0xD00))


def check_panel_size(width: int, height: int) -> None:
    if (width, height) not in PANEL_SIZES:
        sizes = ", ".join(f"{w}x{h}" for w, h in PANEL_SIZES)
        raise ValueError(f"unsupported panel size {width}x{height}; supported: {sizes}")


def is_panel_size(width: int, height: int) -> bool:
    return (width, height) in PANEL_SIZES


def panel_rowbytes(width: int) -> dict[int, int]:
    """rowBytes per pixel depth: one pitch for 1-8 bpp (DAFB convention), 2x / 4x for 16 / 32."""
    return {1: width, 2: width, 4: width, 8: width, 16: 2 * width, 32: 4 * width}


def panel_mode_table(width: int, height: int) -> list[tuple[int, int, int, int, int, int, int, int]]:
    """macfb MacFbMode entries (type, depth, ctrl1, ctrl2, w, h, stride, offset) for the panel.

    ctrl1 = DAFB row words (rowBytes / 4) as written by the stock driver from our patched video
    parameters; ctrl2 = the stock per-depth value | 0x100.  Matching uses the low bytes like
    QEMU's macfb_mode_write; `_assert_unambiguous` checks that holds for the whole table."""
    check_panel_size(width, height)
    rb = panel_rowbytes(width)
    t = MACFB_DISPLAY_PANEL
    modes = [(t, d, rb[d] // 4, STOCK_CTRL2[d] | 0x100, width, height, rb[d], PANEL_VRAM_OFFSET)
             for d in (1, 2, 4, 8)]
    modes.append((t, 24, rb[32] // 4, STOCK_CTRL2[32] | 0x100, width, height, rb[32], PANEL_VRAM_OFFSET))
    modes += [(t, d, c1, c2, 800, 600, stride, 0xE00) for d, c1, c2, stride in _SVGA_800]
    _assert_unambiguous(modes)
    return modes


def _assert_unambiguous(modes) -> None:
    keys = [(m[2] & 0xFF, m[3] & 0xFF) for m in modes]
    assert len(set(keys)) == len(keys), f"ambiguous DAFB ctrl low bytes: {keys}"
    for m in modes:
        assert m[7] + m[6] * m[5] <= MACFB_VRAM_SIZE, f"mode {m} does not fit in VRAM"


# ---------------------------------------------------------------------------
# ROM patch
# ---------------------------------------------------------------------------

def _s24(v: int) -> int:
    return v - 0x1000000 if v & 0x800000 else v


def _entries(rom, a: int) -> list[tuple[int, int, int]]:
    """sResource list at `a` -> [(id, target address, entry address)] (offsets are 24-bit signed,
    relative to the entry)."""
    out = []
    while rom[a] != 0xFF:
        out.append((rom[a], a + _s24(int.from_bytes(rom[a + 1:a + 4], "big")), a))
        a += 4
        assert len(out) < 256, "runaway sResource list"
    return out


def _find(rom, a: int, ident: int) -> tuple[int, int]:
    for i, target, ea in _entries(rom, a):
        if i == ident:
            return target, ea
    raise ValueError(f"sResource id {ident:#x} not in list {a:#x}")


def _set_entry(rom: bytearray, ea: int, ident: int, target: int) -> None:
    off = target - ea
    assert -0x800000 <= off < 0x800000
    rom[ea] = ident
    rom[ea + 1:ea + 4] = (off & 0xFFFFFF).to_bytes(3, "big")


def rom_checksum(rom) -> int:
    return sum(struct.unpack(f">{(len(rom) - 4) // 2}H", bytes(rom[4:]))) & 0xFFFFFFFF


def patch_rom_dafb_panel(rom_bytes: bytes, width: int = 1280, height: int = 600, *,
                         name: str | None = None) -> bytes:
    """Return a copy of the F1ACAD13 Quadra ROM whose DAFB VGA (2 MiB) video sResource 0xCB
    describes a `width` x `height` screen at 1/2/4/8/32 bpp (see the module docstring)."""
    check_panel_size(width, height)
    rom = bytearray(rom_bytes)
    if len(rom) != ROM_SIZE or int.from_bytes(rom[:4], "big") != ROM_CHECKSUM or rom_checksum(rom) != ROM_CHECKSUM:
        raise ValueError("patch_rom_dafb_panel needs the unmodified F1ACAD13 Quadra 800 ROM")
    if any(rom[FREE_START:FREE_END]):
        raise ValueError("ROM free area is not empty")
    assert width % 64 == 0, "gray fill works in 64-bit words"
    rb = panel_rowbytes(width)
    cur = FREE_START

    def alloc(n: int) -> int:
        nonlocal cur
        a = cur
        cur = (cur + n + 3) & ~3
        assert cur <= FREE_END
        return a

    def end_list(a: int) -> None:
        rom[a:a + 4] = b"\xFF\x00\x00\x00"

    # 1. sRsrc 0xCB: new list, new mode lists and VPBlocks, MinorLength
    srsrc, dir_ea = _find(rom, DIR_UNIVERSAL, SRSRC_VGA_2MB)
    old = _entries(rom, srsrc)
    new_list = alloc(4 * len(old) + 4)
    depths = []
    for k, (ident, target, _) in enumerate(old):
        ea = new_list + 4 * k
        if 0x80 <= ident <= 0x87:              # video mode list: 01 VPBlock, 03 pages, 04 devtype
            ml = _entries(rom, target)
            nml = alloc(4 * len(ml) + 4)
            for kk, (j, q, eea) in enumerate(ml):
                if j != 1:
                    rom[nml + 4 * kk:nml + 4 * kk + 4] = rom[eea:eea + 4]    # inline data
                    continue
                blen = struct.unpack_from(">I", rom, q)[0]
                assert blen == 0x2E
                vp = alloc(blen)
                rom[vp:vp + blen] = rom[q:q + blen]
                bpp = struct.unpack_from(">H", rom, vp + 4 + 0x20)[0]         # vpPixelSize
                depths.append(bpp)
                struct.pack_into(">H", rom, vp + 4 + 4, rb[bpp])              # vpRowBytes
                struct.pack_into(">4h", rom, vp + 4 + 6, 0, 0, height, width)  # vpBounds
                _set_entry(rom, nml + 4 * kk, 1, vp)
            end_list(nml + 4 * len(ml))
            _set_entry(rom, ea, ident, nml)
        elif ident == 0x0B:                     # MinorLength
            ml = alloc(4)
            struct.pack_into(">I", rom, ml, (rb[32] * height + 0xFFF) & ~0xFFF)
            _set_entry(rom, ea, ident, ml)
        else:
            if ident == 0x0A:
                assert struct.unpack_from(">I", rom, target)[0] == PANEL_VRAM_OFFSET
            _set_entry(rom, ea, ident, target)
    end_list(new_list + 4 * len(old))
    assert depths == [1, 2, 4, 8, 32], depths
    _set_entry(rom, dir_ea, SRSRC_VGA_2MB, new_list)

    # 2. DAFB video parameters for sRsrc 0xCB
    vp_old, vp_ea = _find(rom, DIR_VIDPARM, SRSRC_VGA_2MB)
    blen = struct.unpack_from(">I", rom, vp_old)[0]
    assert blen == 4 + 0x24 + VIDPARM_REC_SIZE * len(DEPTHS), blen
    nv = alloc(blen)
    rom[nv:nv + blen] = rom[vp_old:vp_old + blen]
    data = nv + 4
    struct.pack_into(">H", rom, data + 0x14, height - 1)                     # active lines - 1
    for n, bpp in enumerate(DEPTHS):
        rec = data + VIDPARM_REC0 + VIDPARM_REC_SIZE * n
        row_words, ctrl2 = struct.unpack_from(">HH", rom, rec)
        assert ctrl2 == STOCK_CTRL2[bpp], (bpp, hex(ctrl2))
        active = width * bpp // 8
        assert struct.unpack_from(">H", rom, rec + 0x24)[0] * 8 + 8 == 640 * bpp // 8
        struct.pack_into(">H", rom, rec, rb[bpp] // 4)                     # DAFB row words
        struct.pack_into(">H", rom, rec + 0x24, active // 8 - 1)          # gray fill: words64 - 1
        struct.pack_into(">H", rom, rec + 0x2C, rb[bpp] - active)         # gray fill: row skip
    _set_entry(rom, vp_ea, SRSRC_VGA_2MB, nv)

    # 3. family-mode name (Monitors -> Options)
    nm_old, nm_ea = _find(rom, DIR_VIDNAMES, SRSRC_VGA_2MB)
    kind = rom[nm_old + 4:nm_old + 6]
    text = (name or f"{width}x{height} Panel").encode("ascii") + b"\0"
    nn = alloc(6 + len(text))
    rom[nn:nn + 4] = struct.pack(">I", 6 + len(text))
    rom[nn + 4:nn + 6] = kind
    rom[nn + 6:nn + 6 + len(text)] = text
    _set_entry(rom, nm_ea, SRSRC_VGA_2MB, nn)

    # 4. the startup diagnostics verify the ROM checksum
    struct.pack_into(">I", rom, 0, rom_checksum(rom))
    return bytes(rom)
