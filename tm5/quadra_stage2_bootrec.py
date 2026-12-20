#!/usr/bin/env python3
"""Boot recorder of the native Quadra 800 platform (68040 JIT builds).

Always recorded, by the device models only (nothing in translated code): the first SCSI commands
with their times, how long the guest took to pick up SCSI interrupts, and the full screen redraws.
Shown only with QCFG_F_BOOTREC (`vaio_quadra_boot.py --boot-rec`): a column of labelled hex rows like
the HUD's (quadra_stage2_hud.py), in the border right of a centered Mac screen or, if there is none
(1280x600), on top of the right end of the Mac screen.  The first two rows are left blank.

Times count units of 1024 ns ("us" below) from the start of the platform; "a|b" = a in the upper 16
bits, b in the lower 16 bits.  16-bit durations count 16384 ns and saturate at FFFF (1.07 s).
  TS  time now                                 PC  68k PC
  IP  SR << 16 | GLUE pending inputs<<8 | IPL  SC  SCSI commands so far
  BR  time of the last SCSI bus reset before the first command
  D1  TimeDBRA ($D00) | TimeSCCDB ($D02)       D2  TimeSCSIDB ($B24) | TimeVIADB ($CEA)
  RN  full screen redraws | of these, longer than the 33 ms blit period
  RL  longest full redraw, us                  RT  total time of all full redraws, us
  IN  incremental blits (some VRAM page written; only changed pixels are stored)
  IL  longest incremental blit, us             IT  total time of them, us
  PL  palette (CLUT) byte writes: 300 hex = one complete load
then for each of the first four SCSI commands, k = 0..3:
  Sk  target << 24 | opcode << 16 | status << 8 | LUN (status FF = not completed)
  Ik  time it was issued
  Lk  issue to completion | longest time from a SCSI interrupt to the guest reading it (RINTR),
      up to the next command
In --panel8 builds the last five rows are instead:
  P8  times the panel was switched << 8 | STATE (quadra_stage2_panel8: 1 = at 8 bpp, 2 = back at 32 bpp,
      E1..E6 = refused, stays at 32 bpp)
  R0, R1, R2  CRTC_GEN_CNTL, CRTC_PITCH, CRTC_OFFSET as read before the last switch to 8 bpp
  R3  CRTC_GEN_CNTL as read back after the last switch
"""

from __future__ import annotations

from m68k_stage2_bus import (
    R_A0,
    R_A1,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_PC,
    R_SR,
    R_T0,
    R_TMP,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
)

Q_BOOTREC = 0x00B82000           # (reserved range of quadra_stage2_common)
N_CMDS = 4
REC_TOP = 2                      # blank rows
REC_ROWS = ("TS", "PC", "IP", "SC", "BR", "D1", "D2", "RN", "RL", "RT", "IN", "IL", "IT", "PL",
            *(f"{c}{k}" for k in range(N_CMDS) for c in "SIL"))
N_REC_ROWS = REC_TOP + len(REC_ROWS)
REC_REDRAW = 4                   # over the Mac screen: draw every cell again at every 4th refresh
REC_FULL, REC_INCREMENTAL = 1, 2    # KIND: what the last blit did
CMD_WORDS = 4                    # target/op/status/lun, issue, completion - issue, longest pickup
_F: dict[str, int] = {}
for _n, _w in (("CNT", 1), ("IRQ", 1), ("BRST", 1), ("DUR", 1), ("KIND", 1), ("RN", 1), ("RS", 1), ("RL", 1),
               ("RT", 1), ("IN", 1), ("IL", 1), ("IT", 1), ("MODE", 1), ("AGE", 1), ("CMD", N_CMDS * CMD_WORDS)):
    _F[_n] = Q_BOOTREC + 4 * len(_F) if _n != "CMD" else Q_BOOTREC + 0x40
REC_SIZE = 0x40 + 4 * N_CMDS * CMD_WORDS


def rec_rows(panel8: bool = False) -> tuple[str, ...]:
    """The 8 bpp panel build shows P8_REC_ROWS (quadra_stage2_panel8) in place of I2 .. L3."""
    from quadra_stage2_panel8 import P8_REC_ROWS

    return (*REC_ROWS[:-len(P8_REC_ROWS)], *P8_REC_ROWS) if panel8 else REC_ROWS


def rec_addr(name: str, idx: int = 0) -> int:
    return _F[name] + 4 * idx


def rec_geometry(fb_w: int, fb_h: int, mac_w: int) -> tuple[int, int, int]:
    """-> (x0, y0, scale) of the recorder's column."""
    from quadra_stage2_hud import CELL_W, COLS, ROW_H

    s = 2 if fb_w >= 1024 and fb_h >= 8 + 2 * N_REC_ROWS * ROW_H else 1
    w, border = COLS * CELL_W * s, (fb_w - min(mac_w, fb_w)) // 2
    x0 = fb_w - border + (border - w) // 2 if border >= w else fb_w - w - 8
    return x0, (fb_h - N_REC_ROWS * ROW_H * s) // 2, s


def emit_bootrec(e) -> None:
    """Recording hooks (called by quadra_stage2_io; clobber V0..V5, A0..A2, TMP, TMP2)."""
    from quadra_stage2_io import Reg

    a = e.a

    def ld(r: int, name: str, idx: int = 0) -> None:
        a.movl(R_TMP, rec_addr(name, idx))
        a.ld32_cms(r, R_TMP)

    def st(name: str, r: int, idx: int = 0) -> None:
        a.movl(R_TMP, rec_addr(name, idx))
        a.st32_cms(R_TMP, r)

    def cmd_addr(d: int, n: int) -> None:
        """d = record of command number n (1..N_CMDS)"""
        a.shli(d, n, 4)
        a.addl(d, d, rec_addr("CMD") - 4 * CMD_WORDS)

    assert CMD_WORDS == 4
    a.label("rec_init")
    a.movl(R_V0, Q_BOOTREC)
    a.movl(R_V1, Q_BOOTREC + REC_SIZE)
    e.li(R_V2, 0)
    a.label("rci_z")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "rci_z")
    e.li(R_V2, -1)
    st("MODE", R_V2)
    a.ret()

    a.label("rec_now")                     # -> V0 = platform clock / 1024 ns
    e.enter()
    e.call("plat_now")
    a.shri(R_V0, R_V0, 10)
    a.shli(R_V1, R_V1, 22)
    a.or_(R_V0, R_V0, R_V1)
    e.leave()

    a.label("rec_reset")                   # SCSI bus reset
    ld(R_V0, "CNT")
    e.br_if(R_V0, "!=", 0, "rcr_ret")
    e.enter()
    e.call("rec_now")
    st("BRST", R_V0)
    e.leave()
    a.label("rcr_ret")
    a.ret()

    a.label("rec_cmd")                     # new command: A0 = target << 24 | opcode << 16 | LUN
    ld(R_V0, "CNT")
    e.br_if(R_V0, ">", N_CMDS, "rcr_ret")
    a.addi(R_V0, R_V0, 1)
    st("CNT", R_V0)
    e.br_if(R_V0, ">", N_CMDS, "rcr_ret")
    e.enter()
    a.orl(R_A0, R_A0, 0xFF00)              # no status yet
    cmd_addr(R_A1, R_V0)
    a.st32_cms(R_A1, R_A0)
    a.push(R_A1)
    e.call("rec_now")
    a.pop(R_A1)
    a.addi(R_A1, R_A1, 4)
    a.st32_cms(R_A1, R_V0)
    e.leave()

    a.label("rec_done")                    # command complete: A0 = status
    ld(R_V0, "CNT")
    e.br_if(R_V0, "==", 0, "rcr_ret")
    e.br_if(R_V0, ">", N_CMDS, "rcr_ret")
    e.enter()
    cmd_addr(R_A1, R_V0)
    a.ld32_cms(R_V1, R_A1)
    a.andl(R_V1, R_V1, 0xFFFF00FF)
    a.andl(R_V2, R_A0, 0xFF)
    a.shli(R_V2, R_V2, 8)
    a.or_(R_V1, R_V1, R_V2)
    a.st32_cms(R_A1, R_V1)
    a.push(R_A1)
    e.call("rec_now")
    a.pop(R_A1)
    a.addi(R_A1, R_A1, 4)
    a.ld32_cms(R_V1, R_A1)
    a.sub(R_V0, R_V0, R_V1)
    a.addi(R_A1, R_A1, 4)
    a.st32_cms(R_A1, R_V0)
    e.leave()

    a.label("rec_irq")                     # SCSI interrupt raised
    ld(R_V0, "CNT")
    e.br_if(R_V0, "==", 0, "rcr_ret")
    e.br_if(R_V0, ">", N_CMDS, "rcr_ret")
    e.enter()
    e.call("rec_now")
    a.ori(R_V0, R_V0, 1)                   # (0 = none pending)
    st("IRQ", R_V0)
    e.leave()

    a.label("rec_intr")                    # the guest read RINTR
    ld(R_V0, "IRQ")
    e.br_if(R_V0, "==", 0, "rcr_ret")
    e.enter()
    e.call("rec_now")
    ld(R_V1, "IRQ")
    e.li(R_V2, 0)
    st("IRQ", R_V2)
    a.sub(R_V1, R_V0, R_V1)
    ld(R_V0, "CNT")
    e.br_if(R_V0, ">", N_CMDS, "rin_ret")
    e.br_if(R_V1, "<", 0, "rin_ret")       # (the or-1 above)
    cmd_addr(R_A1, R_V0)
    a.addi(R_A1, R_A1, 12)
    a.ld32_cms(R_V2, R_A1)
    e.br_if(R_V1, "<=u", Reg(R_V2), "rin_ret")
    a.st32_cms(R_A1, R_V1)
    a.label("rin_ret")
    e.leave()

    a.label("rec_blit")                    # after a blit: KIND (0 = nothing to do), DUR = ns
    ld(R_V0, "KIND")
    e.br_if(R_V0, "==", 0, "rcr_ret")
    e.li(R_V2, 0)
    st("KIND", R_V2)
    ld(R_V1, "DUR")
    a.shri(R_V3, R_V1, 10)

    def count(n: str, longest: str, total: str) -> None:
        ld(R_V2, n)
        a.addi(R_V2, R_V2, 1)
        st(n, R_V2)
        ld(R_V2, total)
        a.add(R_V2, R_V2, R_V3)
        st(total, R_V2)
        skip = a.uid("rcb")
        ld(R_V2, longest)
        e.br_if(R_V3, "<=u", Reg(R_V2), skip)
        st(longest, R_V3)
        a.label(skip)

    e.br_if(R_V0, "==", REC_FULL, "rcb_full")
    count("IN", "IL", "IT")
    a.ret()
    a.label("rcb_full")
    count("RN", "RL", "RT")
    a.movl(R_V2, _blit_period())
    e.br_if(R_V1, "<=u", Reg(R_V2), "rcr_ret")
    ld(R_V2, "RS")
    a.addi(R_V2, R_V2, 1)
    st("RS", R_V2)
    a.ret()


def _blit_period() -> int:
    from quadra_stage2_io import BLIT_PERIOD_NS

    return BLIT_PERIOD_NS


def emit_bootrec_draw(a, e, first_row: int, saved: tuple[int, ...]) -> None:
    """`rec_draw` (from hud_poll with QCFG_F_BOOTREC): the rows above through the HUD's hud_row,
    as its rows first_row + 0, 1, ... (cell cache behind the HUD's own)."""
    from quadra_stage2_common import Q_GUEST_RAM_PA
    from quadra_stage2_hud import CELL_W, COLS, GLYPH_ID, H, ROW_H
    from quadra_stage2_io import Reg
    from quadra_stage2_panel8 import P8_REC_ROWS, p8_addr
    from quadra_stage2_sys import A as SYS

    def ldabs(r: int, addr: int) -> None:
        a.movl(R_TMP, addr)
        a.ld32_cms(r, R_TMP)

    def ld(r: int, name: str, idx: int = 0) -> None:
        ldabs(r, rec_addr(name, idx))

    def st(name: str, r: int, idx: int = 0) -> None:
        a.movl(R_TMP, rec_addr(name, idx))
        a.st32_cms(R_TMP, r)

    def guest_be16(dst: int, gpa: int) -> None:
        a.movl(R_TMP, Q_GUEST_RAM_PA + (gpa & ~3))
        a.ld32_phys(dst, R_TMP)
        a.bswap32(dst, dst)
        if gpa & 2:
            a.andl(dst, dst, 0xFFFF)
        else:
            a.shri(dst, dst, 16)

    def pack(hi: int, lo: int) -> None:
        """M5 = min(hi, FFFF) << 16 | min(lo, FFFF)"""
        for r in (hi, lo):
            ok = a.uid("rdp")
            e.br_if(r, "<=u", 0xFFFF, ok)
            a.movl(r, 0xFFFF)
            a.label(ok)
        a.shli(R_M5, hi, 16)
        a.or_(R_M5, R_M5, lo)

    rows = rec_rows(getattr(a, "PANEL8", False))

    a.label("rec_draw")
    e.enter(*saved)
    e.ld(R_V0, "dafb_fb_phys")
    e.br_if(R_V0, "==", 0, "rcd_ret")
    e.ld(R_A0, "dafb_drawn_mode")
    e.br_if(R_A0, "<", 0, "rcd_ret")
    a.mov(R_M4, R_A0)
    e.call("dafb_mode_params")             # V0 depth, V1 width
    e.br_if(R_V0, "==", 0, "rcd_ret")
    e.ld(R_V2, "dafb_fb_w")
    e.ld(R_V3, "dafb_fb_h")
    e.ld(R_M3, "dafb_fb_stride")
    e.li(R_M2, 1)                          # scale shift
    e.li(R_T0, COLS * CELL_W * 2)
    e.li(R_M1, N_REC_ROWS * ROW_H * 2)
    e.br_if(R_V2, "<u", 1024, "rcd_s1")
    e.br_if(R_V3, ">=u", 8 + 2 * N_REC_ROWS * ROW_H, "rcd_s")
    a.label("rcd_s1")
    e.li(R_M2, 0)
    e.li(R_T0, COLS * CELL_W)
    e.li(R_M1, N_REC_ROWS * ROW_H)
    a.label("rcd_s")
    a.sub(R_M1, R_V3, R_M1)                # y0 - first_row rows
    a.shri(R_M1, R_M1, 1)
    e.li(R_V0, first_row * ROW_H)
    a.sll(R_V0, R_V0, R_M2)
    a.sub(R_M1, R_M1, R_V0)
    ld(R_V5, "AGE")
    e.li(R_V4, 0)                          # border
    e.br_if(R_V1, ">=u", Reg(R_V2), "rcd_b")
    a.sub(R_V4, R_V2, R_V1)
    a.shri(R_V4, R_V4, 1)
    a.label("rcd_b")
    e.br_if(R_V4, "<u", Reg(R_T0), "rcd_over")
    a.sub(R_V0, R_V4, R_T0)                # x0 = fb_w - border + (border - w) / 2
    a.shri(R_V0, R_V0, 1)
    a.sub(R_M0, R_V2, R_V4)
    a.add(R_M0, R_M0, R_V0)
    e.li(R_V5, 1)
    a.br("rcd_x")
    a.label("rcd_over")
    a.sub(R_M0, R_V2, R_T0)
    a.addi(R_M0, R_M0, -8)
    a.addi(R_V5, R_V5, 1)                  # the Mac draws over the column: draw all of it now and then
    e.br_if(R_V5, "<u", REC_REDRAW, "rcd_x")
    e.li(R_V5, 0)
    a.label("rcd_x")
    st("AGE", R_V5)
    ld(R_V0, "MODE")
    st("MODE", R_M4)
    e.br_if(R_V0, "!=", Reg(R_M4), "rcd_all")  # (a mode change cleared the framebuffer)
    e.br_if(R_V5, "!=", 0, "rcd_rows")
    a.label("rcd_all")
    a.movl(R_V0, H("CELL", first_row * COLS))
    a.movl(R_V1, H("CELL", (first_row + N_REC_ROWS) * COLS))
    e.li(R_V2, -1)
    a.label("rcd_inv")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "rcd_inv")
    a.label("rcd_rows")
    for row, label in enumerate(rows):
        k = int(label[1]) if label[0] in "SIL" and label[1].isdigit() else -1
        if label in P8_REC_ROWS:
            ldabs(R_M5, p8_addr(P8_REC_ROWS[label]))
            if label == "P8":
                ldabs(R_V0, p8_addr("SW"))
                a.shli(R_V0, R_V0, 8)
                a.or_(R_M5, R_M5, R_V0)
        elif label == "TS":
            e.call("rec_now")
            a.mov(R_M5, R_V0)
        elif label == "PC":
            a.mov(R_M5, R_PC)
        elif label == "IP":
            ldabs(R_V0, SYS("GLUE_IPR"))
            ldabs(R_V1, SYS("GLUE_LVL"))
            a.shli(R_V0, R_V0, 8)
            a.or_(R_V0, R_V0, R_V1)
            a.andl(R_V0, R_V0, 0xFFFF)
            a.shli(R_M5, R_SR, 16)
            a.or_(R_M5, R_M5, R_V0)
        elif label == "SC":
            e.ld(R_M5, "hud_scsi")
        elif label in ("BR", "RL", "RT", "IN", "IL", "IT"):
            ld(R_M5, {"BR": "BRST"}.get(label, label))
        elif label in ("D1", "D2"):
            hi, lo = {"D1": (0xD00, 0xD02), "D2": (0xB24, 0xCEA)}[label]
            guest_be16(R_V0, hi)
            guest_be16(R_V1, lo)
            pack(R_V0, R_V1)
        elif label == "RN":
            ld(R_V0, "RN")
            ld(R_V1, "RS")
            pack(R_V0, R_V1)
        elif label == "PL":
            e.ld(R_M5, "dafb_pal_ver")     # counts from 1
            a.addi(R_M5, R_M5, -1)
        elif label[0] == "S":
            ld(R_M5, "CMD", CMD_WORDS * k)
        elif label[0] == "I":
            ld(R_M5, "CMD", CMD_WORDS * k + 1)
        else:
            ld(R_V0, "CMD", CMD_WORDS * k + 2)
            ld(R_V1, "CMD", CMD_WORDS * k + 3)
            a.shri(R_V0, R_V0, 4)
            a.shri(R_V1, R_V1, 4)
            pack(R_V0, R_V1)
        e.li(R_M4, first_row + REC_TOP + row)
        e.li(R_T0, GLYPH_ID[label[0]] | GLYPH_ID[label[1]] << 8)
        e.call("hud_row")
    a.label("rcd_ret")
    e.leave(*saved)
