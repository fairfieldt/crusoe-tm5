#!/usr/bin/env python3
"""8 bits per pixel panel mode for the native Quadra 800 platform (optional build, off by default:
`build_quadra_stage2_binary(panel8=True)`, `vaio_quadra_boot.py --panel8`).

While the Mac's screen is 1, 2, 4 or 8 bpp, the host framebuffer is switched to 8 bpp and shown
through the Mac's own colour table: a 32-bit store covers four pixels instead of one, and a palette
change is at most 256 register writes instead of a redraw.  Above 8 bpp the panel is switched back
to the loader's 32 bpp mode.

VAIO (Mobility Radeon M6).  The MMIO base is what vaio_warm_loader.c left at 0x1FF20.  Registers
written, all of them volatile, all already written by the loader's radeon_m6_set_1280x600_xrgb8888:
  CRTC_GEN_CNTL   0x50  bits 8..11 (pixel width) 6 -> 2, resp. 2 -> 6; in vertical blank
  PALETTE_INDEX   0xB0  entry number (byte write, as in the loader)
  PALETTE_30_DATA 0xB8  red << 20 | green << 10 | blue, 10 bits each
CRTC_PITCH counts units of 8 pixels and stays the same.  PLL, timing, LVDS, backlight, DAC control:
never touched.  Before switching to 8 bpp, 0x50, 0x22C and 0x224 must read exactly what the loader wrote and a
vertical blank must come within VBLANK_TICKS; otherwise the panel stays at 32 bpp for good and
STATE says why.  The boot recorder shows STATE and the values read (rows P8 ...).

Emulator runs (QCFG_F_QEMU_EXIT) have a Bochs VBE display: the same switch through the DISPI
registers and the VGA palette ports.

No Mac colour is reserved: the border, the HUD and the boot recorder use the colour table entries
nearest to theirs and are drawn again when a palette change moves those.
"""

from __future__ import annotations

from m68k_stage2_bus import (
    CC_E,
    R_A0,
    R_A1,
    R_A2,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_M0,
    R_M3,
    R_M4,
    R_M5,
    R_T2,
    R_T3,
    R_T5,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
    VAIO_RADEON_MMIO_PA_ADDR,
)

P8_STATE_PA = 0x00B82400         # CMS RAM (reserved range of quadra_stage2_common), behind the recorder's
P8_FIELDS = ("ON", "STATE", "G0", "PI", "OF", "G1", "SW", "MMIO", "VER", "BG", "LABEL", "VALUE")
P8_HW = P8_STATE_PA + 4 * len(P8_FIELDS)            # colour in each hardware palette entry (-1 = unknown)
P8_END = P8_HW + 4 * 256

# STATE
P8_NEVER, P8_ACTIVE, P8_BACK = 0, 1, 2              # never switched / at 8 bpp / back at 32 bpp
P8_NO_MMIO, P8_BAD_GEN, P8_BAD_PITCH, P8_BAD_OFFSET, P8_NO_VBLANK, P8_BAD_READBACK = range(0xE1, 0xE7)

# Radeon registers; what the loader wrote
RADEON_CRTC_GEN_CNTL, RADEON_CRTC_VLINE = 0x50, 0x210
RADEON_PALETTE_INDEX, RADEON_PALETTE_30_DATA = 0xB0, 0xB8
RADEON_CRTC_OFFSET, RADEON_CRTC_PITCH = 0x224, 0x22C
GEN_32BPP, GEN_8BPP = 0x03000600, 0x03000200
PITCH_1280 = 0x00A000A0
VBLANK_LINES = (600, 608)        # of 600..639 (v_total 640): leaves ~0.8 ms of blank for the palette
VBLANK_TICKS = 13_438_281 * 40 // 1000              # 40 ms of TSC >> 6 (a frame takes 16.6 ms)

# boot recorder rows (its font has few letters): STATE | switches << 8; then 0x50, 0x22C and 0x224 as read
# before the switch, 0x50 as read back after the last one
P8_REC_ROWS = {"P8": "STATE", "R0": "G0", "R1": "PI", "R2": "OF", "R3": "G1"}


def p8_addr(name: str) -> int:
    return P8_STATE_PA + 4 * P8_FIELDS.index(name)


def nearest(colors: list[int], want: int) -> int:
    """Python mirror of p8_near: first entry with the smallest |dR| + |dG| + |dB|."""
    def dist(c: int) -> int:
        return sum(abs((c >> s & 255) - (want >> s & 255)) for s in (16, 8, 0))

    return min(range(len(colors)), key=lambda i: dist(colors[i]))


def emit_panel8(e) -> None:
    """All p8_* routines.  Unless noted they clobber V0..V5, A0..A2, TMP, TMP2."""
    from quadra_stage2_bootrec import rec_addr
    from quadra_stage2_hud import COLOR_LABEL, COLOR_VALUE, H, SCC_TXT_MODE
    from quadra_stage2_io import Reg

    a = e.a

    def ld(r: int, name: str) -> None:
        a.movl(R_TMP, p8_addr(name))
        a.ld32_cms(r, R_TMP)

    def st(name: str, r: int) -> None:
        a.movl(R_TMP, p8_addr(name))
        a.st32_cms(R_TMP, r)

    def sr8() -> None:
        lbl = a.uid("p8_sr8")
        a.label(lbl)
        a.rdcsr_sr8(R_TMP2)
        a.testi(R_TMP2, 8)
        a.br_cc(CC_E, lbl)

    def shr(d: int, x: int, n: int) -> None:
        if n:
            a.shri(d, x, n)
        else:
            a.mov(d, x)

    def settle() -> None:              # every uncached store on its own (silicon notes, MMIO coalescing)
        a.nop()
        a.nop()
        a.alu1(0x72800003)             # FLUSHB
        a.fence()

    def mmio_wr(off: int, val: int) -> None:
        """MMIO[off] = val; R_V5 = MMIO base"""
        a.addl(R_TMP, R_V5, off)
        sr8()
        a.st32_vga(R_TMP, val, vga_sel=25)
        settle()

    def mmio_rd(d: int, off: int) -> None:
        a.addl(R_TMP, R_V5, off)
        a.ld32_mmio(d, R_TMP)

    def dispi(*pairs: tuple[int, int]) -> None:
        for idx, val in pairs:
            for port, v in ((0x1CE, idx), (0x1CF, val)):
                e.li(R_A0, port)
                e.li(R_A2, port + 4)
                e.li(R_A1, v)
                e.call("port_out16_sync")
        e.sti("dafb_fb_bank", -1)

    # ------------------------------------------------------------------ p8_init (from dafb_init)
    a.label("p8_init")
    a.movl(R_V0, P8_STATE_PA)
    a.movl(R_V1, P8_END)
    e.li(R_V2, 0)
    a.label("p8i_z")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "p8i_z")
    a.movl(R_V1, VAIO_RADEON_MMIO_PA_ADDR)
    a.ld32_phys(R_V0, R_V1)
    st("MMIO", R_V0)
    a.ret()

    # ------------------------------------------------------------------ p8_vblank -> V0 = 1, or 0 on timeout
    # (V5 = MMIO base, preserved)
    a.label("p8_vblank")
    a.emit_rd_hw_time(R_V4, R_V2, R_V3)
    a.label("p8v_lp")
    mmio_rd(R_V0, RADEON_CRTC_VLINE)
    a.shri(R_V0, R_V0, 16)
    a.andl(R_V0, R_V0, 0x7FF)
    a.addl(R_V0, R_V0, -VBLANK_LINES[0] & 0xFFFFFFFF)
    e.br_if(R_V0, "<u", VBLANK_LINES[1] - VBLANK_LINES[0], "p8v_ok")
    a.emit_rd_hw_time(R_V0, R_V2, R_V3)
    a.sub(R_V0, R_V0, R_V4)
    e.br_if(R_V0, "<u", VBLANK_TICKS, "p8v_lp")
    e.li(R_V0, 0)
    a.ret()
    a.label("p8v_ok")
    e.li(R_V0, 1)
    a.ret()

    # ------------------------------------------------------------------ p8_pal(A0 = entry, A1 = 0xRRGGBB)
    # preserves everything else but V0, V1, V5, A2
    a.label("p8_pal")
    e.ld(R_V0, "dafb_fb_kind")
    e.br_if(R_V0, "!=", 0, "p8p_vga")
    ld(R_V5, "MMIO")
    # each 8-bit level c becomes c << 2 | c >> 6 (the loader's ramp)
    e.li(R_V1, 0)
    for sh, pos in ((16, 20), (8, 10), (0, 0)):
        shr(R_V0, R_A1, sh)
        a.andl(R_V0, R_V0, 0xFF)
        a.shri(R_A2, R_V0, 6)
        a.shli(R_V0, R_V0, 2)
        a.or_(R_V0, R_V0, R_A2)
        if pos:
            a.shli(R_V0, R_V0, pos)
        a.or_(R_V1, R_V1, R_V0)
    a.addl(R_TMP, R_V5, RADEON_PALETTE_INDEX)
    sr8()
    a.st8_vga(R_TMP, R_A0, vga_sel=25)
    settle()
    mmio_wr(RADEON_PALETTE_30_DATA, R_V1)
    a.ret()
    a.label("p8p_vga")
    e.li(R_V1, 0x3C8)
    sr8()
    a.out8(R_V1, R_A0)
    settle()
    e.li(R_V1, 0x3C9)
    for sh in (16, 8, 0):
        shr(R_V0, R_A1, sh)
        a.andl(R_V0, R_V0, 0xFF)
        sr8()
        a.out8(R_V1, R_V0)
        settle()
    a.ret()

    # ------------------------------------------------------------------ p8_to8 -> V0 = 1 if now at 8 bpp
    a.label("p8_to8")
    e.enter()
    e.ld(R_V0, "dafb_fb_kind")
    e.br_if(R_V0, "!=", 0, "p8t_vbe")
    ld(R_V5, "MMIO")
    e.li(R_V1, P8_NO_MMIO)
    e.br_if(R_V5, "==", 0, "p8t_no")
    for off, name in ((RADEON_CRTC_GEN_CNTL, "G0"), (RADEON_CRTC_PITCH, "PI"), (RADEON_CRTC_OFFSET, "OF")):
        mmio_rd(R_V0, off)
        st(name, R_V0)
    for name, want, code in (("G0", GEN_32BPP, P8_BAD_GEN), ("PI", PITCH_1280, P8_BAD_PITCH),
                             ("OF", 0, P8_BAD_OFFSET)):
        ld(R_V0, name)
        e.li(R_V1, code)
        e.br_if(R_V0, "!=", want, "p8t_no")
    e.call("p8_vblank")
    e.li(R_V1, P8_NO_VBLANK)
    e.br_if(R_V0, "==", 0, "p8t_no")
    a.movl(R_V0, GEN_8BPP)
    mmio_wr(RADEON_CRTC_GEN_CNTL, R_V0)
    mmio_rd(R_V0, RADEON_CRTC_GEN_CNTL)
    st("G1", R_V0)
    e.br_if(R_V0, "==", GEN_8BPP, "p8t_yes")
    a.movl(R_V0, GEN_32BPP)                # (it read GEN_32BPP a moment ago)
    mmio_wr(RADEON_CRTC_GEN_CNTL, R_V0)
    e.li(R_V1, P8_BAD_READBACK)
    a.label("p8t_no")
    st("STATE", R_V1)
    e.li(R_V0, 0)
    e.leave()
    a.label("p8t_vbe")
    dispi((4, 0), (3, 8), (4, 0xA1))       # enabled, 8-bit palette, memory not cleared
    a.label("p8t_yes")
    e.li(R_V0, 1)
    e.leave()

    # ------------------------------------------------------------------ p8_to32
    # The frame buffer is about to hold 32-bit pixels: switch even if no vertical blank is seen.
    a.label("p8_to32")
    e.enter(R_M3)
    e.ld(R_V0, "dafb_fb_kind")
    e.br_if(R_V0, "!=", 0, "p8u_vbe")
    ld(R_V5, "MMIO")
    e.call("p8_vblank")
    a.movl(R_V0, GEN_32BPP)
    mmio_wr(RADEON_CRTC_GEN_CNTL, R_V0)
    mmio_rd(R_V0, RADEON_CRTC_GEN_CNTL)
    st("G1", R_V0)
    e.li(R_M3, 0)                          # identity ramp
    a.label("p8u_lp")
    a.mov(R_A0, R_M3)
    a.shli(R_A1, R_M3, 8)
    a.or_(R_A1, R_A1, R_M3)
    a.shli(R_A1, R_A1, 8)
    a.or_(R_A1, R_A1, R_M3)
    e.call("p8_pal")
    a.addi(R_M3, R_M3, 1)
    e.br_if(R_M3, "<u", 256, "p8u_lp")
    e.leave(R_M3)
    a.label("p8u_vbe")
    dispi((4, 0), (3, 32), (4, 0x81))
    e.leave(R_M3)

    # ------------------------------------------------------------------ p8_near(A0 = color) -> V0 = entry
    # T5 = best distance, M4 = candidate
    a.label("p8_near")
    e.enter(R_T5, R_M4)
    e.li(R_V0, 0)
    e.li(R_T5, -1)
    e.li(R_M4, 0)
    a.movl(R_V1, P8_HW)
    a.label("p8n_lp")
    a.ld32_cms(R_V2, R_V1)
    e.li(R_V3, 0)
    for sh in (16, 8, 0):
        pos = a.uid("p8n_p")
        shr(R_V4, R_V2, sh)
        shr(R_V5, R_A0, sh)
        a.andl(R_V4, R_V4, 0xFF)
        a.andl(R_V5, R_V5, 0xFF)
        a.sub(R_V4, R_V4, R_V5)
        e.br_if(R_V4, ">=", 0, pos)
        a.sub(R_V4, 63, R_V4)
        a.label(pos)
        a.add(R_V3, R_V3, R_V4)
    e.br_if(R_V3, ">=u", Reg(R_T5), "p8n_nx")
    a.mov(R_T5, R_V3)
    a.mov(R_V0, R_M4)
    a.label("p8n_nx")
    a.addi(R_V1, R_V1, 4)
    a.addi(R_M4, R_M4, 1)
    e.br_if(R_M4, "<u", 256, "p8n_lp")
    e.leave(R_T5, R_M4)

    # ------------------------------------------------------------------ p8_sync(M0 = Mac depth)
    # From dafb_blit before it looks at the mode and palette: bring the panel mode and palette in line.
    # A changed frame buffer layout or background color -> dafb_drawn_mode = -1 (clear and redraw).
    a.label("p8_sync")
    e.enter(R_M3, R_M4, R_T2, R_T3)
    ld(R_V1, "ON")
    e.br_if(R_M0, "==", 24, "p8s_32")
    e.br_if(R_V1, "!=", 0, "p8s_pal")
    ld(R_V0, "STATE")
    e.br_if(R_V0, ">=u", P8_NO_MMIO, "p8s_ret")     # refused before
    e.call("p8_to8")
    e.br_if(R_V0, "==", 0, "p8s_ret")
    st("ON", R_V0)
    e.li(R_V0, P8_ACTIVE)
    e.call("p8s_switched")
    e.li(R_V0, 0)
    st("VER", R_V0)
    a.movl(R_V0, P8_HW)
    a.movl(R_V1, P8_END)
    e.li(R_V2, -1)
    a.label("p8s_inv")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "p8s_inv")
    a.label("p8s_pal")
    e.ld(R_V0, "dafb_pal_ver")
    e.st("dafb_drawn_ver", R_V0)           # (no redraw for a palette change)
    ld(R_V1, "VER")
    e.br_if(R_V0, "==", Reg(R_V1), "p8s_ret")
    st("VER", R_V0)
    e.li(R_M3, 0)
    a.movl(R_T2, e.L["pal_xrgb"])
    a.movl(R_T3, P8_HW)
    a.label("p8s_lp")
    a.ld32_cms(R_A1, R_T2)
    a.ld32_cms(R_V0, R_T3)
    e.br_if(R_V0, "==", Reg(R_A1), "p8s_nx")
    a.st32_cms(R_T3, R_A1)
    a.mov(R_A0, R_M3)
    e.call("p8_pal")
    a.label("p8s_nx")
    a.addi(R_T2, R_T2, 4)
    a.addi(R_T3, R_T3, 4)
    a.addi(R_M3, R_M3, 1)
    e.br_if(R_M3, "<u", 256, "p8s_lp")
    e.li(R_M4, 0)                          # did an entry we draw with move?
    for name, color in (("BG", 0), ("LABEL", COLOR_LABEL), ("VALUE", COLOR_VALUE)):
        same = a.uid("p8s_same")
        e.li(R_A0, color)
        e.call("p8_near")
        ld(R_V1, name)
        e.br_if(R_V0, "==", Reg(R_V1), same)
        st(name, R_V0)
        e.li(R_M4, 1)
        if name == "BG":
            e.sti("dafb_drawn_mode", -1)
        a.label(same)
    e.br_if(R_M4, "==", 0, "p8s_ret")
    a.label("p8s_redraw")                  # the HUD, recorder and SCC-A text draw all their cells again
    e.li(R_V0, -1)
    for addr in (H("MODE"), rec_addr("MODE"), SCC_TXT_MODE):
        a.movl(R_TMP, addr)
        a.st32_cms(R_TMP, R_V0)
    a.label("p8s_ret")
    e.leave(R_M3, R_M4, R_T2, R_T3)
    a.label("p8s_32")
    e.br_if(R_V1, "==", 0, "p8s_ret")
    e.call("p8_to32")
    e.li(R_V0, 0)
    st("ON", R_V0)
    e.li(R_V0, P8_BACK)
    e.call("p8s_switched")
    a.br("p8s_redraw")
    a.label("p8s_switched")                # V0 = STATE
    st("STATE", R_V0)
    ld(R_V0, "SW")
    a.addi(R_V0, R_V0, 1)
    st("SW", R_V0)
    e.sti("dafb_drawn_mode", -1)
    a.ret()

    # ------------------------------------------------------------------ stores
    # p8_store (fb_store with the panel at 8 bpp): A0 = offset of the pixel in a 32 bpp frame buffer,
    # A1 = black, COLOR_LABEL or (any other) COLOR_VALUE
    a.label("p8_store")
    a.shri(R_A0, R_A0, 2)
    for name, color in (("BG", 0), ("LABEL", COLOR_LABEL)):
        nx = a.uid("p8_c")
        e.br_if(R_A1, "!=", color, nx)
        ld(R_A1, name)
        a.br("p8_st8")
        a.label(nx)
    ld(R_A1, "VALUE")
    a.label("p8_st8")
    e.enter()
    e.call("p8_host")
    sr8()
    a.st8_vga(R_V0, R_A1, vga_sel=25)
    e.leave()

    # p8_st32(A0 = byte offset, A1 = four pixels, first one in the low byte)
    a.label("p8_st32")
    e.enter()
    e.call("p8_host")
    sr8()
    a.st32_vga(R_V0, R_A1, vga_sel=25)
    e.leave()

    # p8_host(A0 = byte offset) -> V0 = host address; preserves A0, A1
    a.label("p8_host")
    e.ld(R_V0, "dafb_fb_kind")
    e.br_if(R_V0, "!=", 0, "p8h_banked")
    e.ld(R_V0, "dafb_fb_phys")
    a.add(R_V0, R_V0, R_A0)
    a.ret()
    a.label("p8h_banked")
    a.shri(R_V1, R_A0, 16)
    e.ld(R_V2, "dafb_fb_bank")
    e.br_if(R_V1, "==", Reg(R_V2), "p8h_ok")
    e.enter(R_M3, R_M4)
    a.mov(R_M3, R_A0)
    a.mov(R_M4, R_A1)
    e.st("dafb_fb_bank", R_V1)
    e.li(R_A0, 0x1CE)
    e.li(R_A2, 0x1D2)
    e.li(R_A1, 5)                          # VBE_DISPI_INDEX_BANK
    e.call("port_out16_sync")
    e.ld(R_A1, "dafb_fb_bank")
    e.li(R_A0, 0x1CF)
    e.li(R_A2, 0x1D3)
    e.call("port_out16_sync")
    a.mov(R_A0, R_M3)
    a.mov(R_A1, R_M4)
    e.call("p8h_ok")
    e.leave(R_M3, R_M4)
    a.label("p8h_ok")
    a.andl(R_V0, R_A0, 0xFFFF)
    a.addl(R_V0, R_V0, 0xA0000)
    a.ret()

    # p8_clear: whole frame buffer = background (M3 = stride of the 32 bpp mode)
    a.label("p8_clear")
    e.enter(R_F0, R_F1, R_F2, R_F3)
    ld(R_F2, "BG")
    a.shli(R_V0, R_F2, 8)
    a.or_(R_F2, R_F2, R_V0)
    a.shli(R_V0, R_F2, 16)
    a.or_(R_F2, R_F2, R_V0)
    e.li(R_F0, 0)
    e.ld(R_F1, "dafb_fb_h")
    a.label("p8c_row")
    e.br_if(R_F1, "==", 0, "p8c_ret")
    a.shri(R_F3, R_M3, 2)                  # bytes per line
    a.mov(R_A0, R_F0)
    a.label("p8c_w")
    a.mov(R_A1, R_F2)
    e.call("p8_st32")
    a.addi(R_A0, R_A0, 4)
    a.addi(R_F3, R_F3, -4)
    e.br_if(R_F3, ">", 0, "p8c_w")
    a.shri(R_V0, R_M3, 2)
    a.add(R_F0, R_F0, R_V0)
    a.addi(R_F1, R_F1, -1)
    a.br("p8c_row")
    a.label("p8c_ret")
    e.leave(R_F0, R_F1, R_F2, R_F3)


def emit_p8_word(e, changed_only: bool) -> None:
    """In dafb_blit for a VRAM word that changed, panel at 8 bpp.  F1 = word as loaded (address order:
    first pixel in the low byte), V3 = old ^ new word, big-endian view (changed_only), M0 = depth,
    M4 = x, T2 = row's offset in a 32 bpp frame buffer.  Advances M4; keeps V4, V5 -> dbl_word_next."""
    a = e.a
    a.shri(R_A0, R_T2, 2)
    a.add(R_A0, R_A0, R_M4)
    e.br_if(R_M0, "!=", 8, "p8w_sub")
    a.mov(R_A1, R_F1)
    e.call("p8_st32")
    a.addi(R_M4, R_M4, 4)
    a.br("dbl_word_next")
    a.label("p8w_sub")                     # 1, 2, 4 bpp: expand four pixels at a time
    a.bswap32(R_F1, R_F1)
    a.mov(R_F3, R_F2)                      # pixels left
    a.label("p8w_quad")
    e.li(R_A1, 0)
    e.li(R_V2, 32)
    a.sub(R_V2, R_V2, R_M0)
    for k in range(4):
        a.srl(R_V0, R_F1, R_V2)
        a.sll(R_F1, R_F1, R_M0)
        if k:
            a.shli(R_V0, R_V0, 8 * k)
        a.or_(R_A1, R_A1, R_V0)
    if changed_only:
        a.shli(R_V1, R_M0, 2)              # bits of four pixels
        e.li(R_V2, 32)
        a.sub(R_V2, R_V2, R_V1)
        a.srl(R_V0, R_V3, R_V2)
        a.sll(R_V3, R_V3, R_V1)
        e.br_if(R_V0, "==", 0, "p8w_same")
    e.call("p8_st32")
    a.label("p8w_same")
    a.addi(R_A0, R_A0, 4)
    a.addi(R_M4, R_M4, 4)
    a.addi(R_F3, R_F3, -4)
    e.br_if(R_F3, "!=", 0, "p8w_quad")
    a.br("dbl_word_next")


__all__ = ["P8_REC_ROWS", "emit_p8_word", "emit_panel8", "nearest", "p8_addr"]
