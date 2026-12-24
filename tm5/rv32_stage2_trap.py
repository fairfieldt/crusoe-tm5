#!/usr/bin/env python3
"""Report a trap that Stage-2 cannot handle, then end the run with the S4 power cycle.

Such a trap used to end in stock CMS's x86 rollback or in an endless loop inside the trap handler. Both freeze the machine
for good: no timer, no Stage-2 deadline, and the watchdog reset then stops at the BIOS F1 prompt.

The panel shows five rows of four words:

    cause local6[0x22]     faulting VA local6[0x08]    live LDP slots local6[0x8C]   local6[0x49]
    EPC (CSR 4e0:56)       CSR 4e0:57                  %link                         CSR 4e0:48
    R_PC                   1, or the unmapped PC       CSR 4e0:49                    R_T0
    the four molecules from EPC - 16 to EPC + 15 (two words each, the trapping one is the third)

Native PC = (EPC & 0x7FFFFF) << 3.
"""

from __future__ import annotations

import struct

REC = 0x9100  # state offset; the hardware probe's result area
FONT = REC + 0x80
WORDS = 20
SHOWN = REC + 31 * 4  # a report has been started: a trap while it draws goes straight to the power cycle
FB = 0xF0000000
RADEON_CRTC_OFFSET = 0x40110224


def emit_trap_fatal(a, syms) -> None:
    """`hw_trap_fatal` (CMIT=0, inside a trap handler; R_M3 = record word 9): leaves for `hw_trap_report`."""
    import rv32_stage2_cms as s2

    v, w = s2.R_M4, s2.R_M5
    a.label("hw_trap_fatal")
    # CMS stores are not undone by ROLLBK.
    a.st_state(REC + 9 * 4, s2.R_M3)
    for q, off in enumerate((0x22, 0x08, 0x8C, 0x49)):
        a.ld_local6(v, off)
        for _ in range(3):
            a.nop()
        a.st_state(REC + q * 4, v)
    for q, csr in ((4, 0x4E003803), (5, 0x4E003903), (6, 0x46003A03), (7, 0x4E003003), (10, 0x4E003103)):
        a.alu1(csr | (v << 14))
        for _ in range(3):
            a.nop()
        a.st_state(REC + q * 4, v)
    a.st_state(REC + 8 * 4, s2.R_PC)
    a.st_state(REC + 11 * 4, s2.R_T0)
    a.rdcsr_epc(s2.R_M3)
    for _ in range(3):
        a.nop()
    a.shli(s2.R_M3, s2.R_M3, 9)
    a.shri(s2.R_M3, s2.R_M3, 6)
    for q in range(8):
        a.addi(v, s2.R_M3, 4 * q - 16)
        a.ld32_cms(w, v)
        for _ in range(3):
            a.nop()
        a.st_state(REC + (12 + q) * 4, w)
    syms.emit_movl_sym(a, w, "hw_trap_report")
    a.shri(w, w, 3)
    a.andl(w, w, 0x7FFFFF)
    a.orl(s2.R_M2, w, 0x7F000000)
    a.wrcsr_epc(s2.R_M2)
    a.br("hw_tlb_epilogue")


FONT_4X7 = {c: rows for c, rows in zip("0123456789ABCDEF", (
    (6, 9, 9, 9, 9, 9, 6), (2, 6, 2, 2, 2, 2, 7), (6, 9, 1, 2, 4, 8, 15), (14, 1, 1, 6, 1, 1, 14), (1, 3, 5, 9, 15, 1, 1),
    (15, 8, 14, 1, 1, 9, 6), (6, 8, 8, 14, 9, 9, 6), (15, 1, 1, 2, 2, 4, 4), (6, 9, 9, 6, 9, 9, 6), (6, 9, 9, 7, 1, 1, 6),
    (6, 9, 9, 15, 9, 9, 9), (14, 9, 9, 14, 9, 9, 14), (6, 9, 8, 8, 8, 9, 6), (14, 9, 9, 9, 9, 9, 14),
    (15, 8, 8, 14, 8, 8, 15), (15, 8, 8, 14, 8, 8, 8)))}


def emit_trap_report(a, *, words: int = WORDS, shown: int = SHOWN, show_s: int = 12, before_draw=None) -> None:
    """`hw_trap_report` (CMIT=1 code): show the record for `show_s` seconds, then the S4 power cycle.  `before_draw`: emits code that
    makes the panel 32 bpp."""
    assert REC + 4 * words <= FONT
    import rv32_stage2_cms as s2
    from rv32_stage2_cms import CC_B, CC_E, CC_NE

    a.label("hw_trap_report")
    a.code.extend(struct.pack("<II", 0x44000000, 0x54800003))  # ROLLBK, CMIT=0
    a._record_write(None)
    a.nop(commit=False)
    for _ in range(4):
        a.nop()
    a.fence()
    a.movl(s2.R_STATE, s2.STAGE2_STATE_BASE)
    a.movl(s2.R_SP, s2.STAGE2_STACK_TOP)
    a.ld_state(1, shown)
    a.cmpi(1, 0)
    a.br_cc(CC_NE, "vaio_s4_cycle")
    a.addi(1, 63, 1)
    a.st_state(shown, 1)
    if before_draw:
        before_draw()
        a.movl(s2.R_STATE, s2.STAGE2_STATE_BASE)
    a.movl(s2.R_A0, RADEON_CRTC_OFFSET)  # Radeon CRTC_OFFSET = 0
    a.addi(s2.R_A1, 63, 4)
    a.mov(s2.R_A2, 63)
    a.call("mmio_write")
    for i, c in enumerate("0123456789ABCDEF"):
        w = 0
        for row in FONT_4X7[c]:
            w = w << 4 | row
        a.movl(1, w)
        a.st_state(FONT + 4 * i, 1)
    # r1 word index, r2 value, r3 digit, r4 pixel address, r5 glyph, r6 row, r7 line, r8 bit, r9 pixel, r10 colour
    a.mov(1, 63)
    a.label("htr_word")
    a.shli(2, 1, 2)
    a.addl(2, 2, s2.STAGE2_STATE_BASE + REC)
    a.ld32_cms(2, 2)
    a.shri(4, 1, 2)  # 4 words per row, 70 lines per row, 300 pixels per word
    a.movl(5, 70 * 5120)
    a.mov(6, 63)
    a.movl(12, FB + 60 * 5120 + 60 * 4)
    a.label("htr_y")
    a.cmp(6, 4)
    a.br_cc(CC_E, "htr_y_ok")
    a.add(12, 12, 5)
    a.addi(6, 6, 1)
    a.br("htr_y")
    a.label("htr_y_ok")
    a.andi(4, 1, 3)
    a.shli(5, 4, 10)
    a.shli(4, 4, 7)
    a.add(12, 12, 5)
    a.add(12, 12, 4)  # 1152 bytes = 288 pixels
    a.mov(3, 63)
    a.label("htr_digit")
    a.shri(5, 2, 28)
    a.shli(2, 2, 4)
    a.shli(5, 5, 2)
    a.addl(5, 5, s2.STAGE2_STATE_BASE + FONT)
    a.ld32_cms(5, 5)
    a.shli(5, 5, 4)
    a.mov(4, 12)
    a.mov(6, 63)
    a.label("htr_row")
    a.mov(7, 63)
    a.label("htr_line")
    a.mov(11, 5)
    a.mov(8, 63)
    a.label("htr_bit")
    a.movl(10, 0x00000060)
    a.testl(11, 0x80000000)
    a.br_cc(CC_E, "htr_dark")
    a.movl(10, 0x00FFFFFF)
    a.label("htr_dark")
    a.shli(11, 11, 1)
    a.mov(9, 63)
    a.label("htr_px")
    a.label("htr_wait")
    a.alu1(0x46000803 | (s2.R_TMP2 << 14), commit=True)
    a.testi(s2.R_TMP2, 8, commit=True)
    a.br_cc(CC_E, "htr_wait", commit=True)
    a.st32_vga(4, 10, commit=True)
    a.addi(4, 4, 4)
    a.addi(9, 9, 1)
    a.cmpi(9, 5)
    a.br_cc(CC_B, "htr_px")
    a.addi(8, 8, 1)
    a.cmpi(8, 4)
    a.br_cc(CC_B, "htr_bit")
    a.addl(4, 4, 5120 - 20 * 4)
    a.addi(7, 7, 1)
    a.cmpi(7, 5)
    a.br_cc(CC_B, "htr_line")
    a.shli(5, 5, 4)
    a.addi(6, 6, 1)
    a.cmpi(6, 7)
    a.br_cc(CC_B, "htr_row")
    a.addi(12, 12, 28 * 4)
    a.addi(3, 3, 1)
    a.cmpi(3, 8)
    a.br_cc(CC_B, "htr_digit")
    a.addi(1, 1, 1)
    a.cmpi(1, words)
    a.br_cc(CC_B, "htr_word")
    a.fence()
    for _ in range(show_s // 4):  # time for a picture
        a.movl(s2.R_A2, 0xCCCCCCCC)
        a.call("s4_delay")
    a.br("vaio_s4_cycle")
