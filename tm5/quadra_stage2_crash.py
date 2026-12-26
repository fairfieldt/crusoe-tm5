#!/usr/bin/env python3
"""End a Mac run on the VAIO cleanly when the native core cannot go on: a report on the panel, then the S4 power cycle.

Without this every such stop is an endless loop behind the last picture: a trap that belongs to nobody ended in stock
CMS's x86 rollback, a 68040 double fault or an unexpected STOP in `qemu_halt_spin`. Both look like a frozen Mac, and
only the power switch and then F1 at the BIOS prompt end them.

The panel shows eight rows of four words (rv32_stage2_trap.emit_trap_report draws them):

    0  kind                   cause local6[0x22]     faulting VA local6[0x08]   exception PC (CSR 4e0:56)
    1  %link                  local6[0x8C]           local6[0x49]               R_TICK
    2  68k PC                 68k instruction PC     SR                         instructions retired
    3  fault address          fault status           exceptions taken           TC
    4  D0                     D1                     A0                         A7
    5  native stack pointer   the three words it points to (return addresses and saved registers)
    6  the next four of those words
    7  the molecule before the trapping one    the trapping one

kind: 1 trap without an owner, 2 memory trap without a stub, 3 double fault, 4 the core stopped (report_common),
5 the reset key of the programmer's switch (Ctrl+Alt+F12),
6 the disk did not answer for 16 s (row 0: IDE status, sector, write?).
Native PC = (exception PC & 0x7FFFFF) << 3. In translated code rows 2 and 4 are those of the last block exit.

The S4 deadline (`OFF_S4_DEADLINE`, runs with a watchdog) is the one of rv32_stage2_s4.py, polled with the keyboard.
"""

from __future__ import annotations

import rv32_stage2_cms as s2
from cms_mod_loader import CC_E, CC_NE, MASK32
from m68k_stage2_bus import (
    CFG_FLAG_QUIET_COM1, OFF_A0, OFF_CFG_FLAGS, OFF_D0, OFF_EXC_COUNT, R_PC, R_RET_LO, R_SP, R_SR, R_STATE, R_TICK, R_TMP, R_TMP2, R_V0, R_V1,
    R_V2, R_V3, R_V4,
)
from rv32_stage2_s4 import (
    CMOS_DAT, CMOS_IDX, KBC_CMD, KBC_DATA, DEADLINE_HZ, OFF_S4_DEADLINE, PCI_ADDR, PCI_DATA, PM1_CNT, PM1_EN, PM1_STS,
    emit_deadline_now, emit_s4_cycle,
)
from rv32_stage2_trap import REC, emit_trap_report

KIND_TRAP, KIND_LOST, KIND_DOUBLE_FAULT, KIND_STOP, KIND_SWITCH, KIND_DISK = 1, 2, 3, 4, 5, 6
WORDS = 32
SHOWN = REC + 0xC0
OFF_PCI_ADDR = OFF_S4_DEADLINE + 4
OHCI_CPU, OHCI_BUS = 0x40100000, 0xE8100000  # the S4 sequence's address of the PCI window, and the real one


def emit_record(a, J, kind: int) -> None:
    """Rows 2 to 5 and the kind. Clobbers R_TMP, R_V0 (stores with the caller's commit setting)."""
    a.addi(R_V0, 63, kind)
    a.st_st(REC, R_V0)
    for q, r in ((7, R_TICK), (8, R_PC), (9, J.R4_IPC), (10, R_SR), (11, R_RET_LO)):
        a.st_st(REC + 4 * q, r)
    for q, off in ((12, J.OFF4_FLT_FA), (13, J.OFF4_FLT_SSW), (14, OFF_EXC_COUNT), (15, J.OFF4_TC), (16, OFF_D0),
                   (17, OFF_D0 + 4), (18, OFF_A0), (19, OFF_A0 + 28)):
        a.ld_st(R_V0, off)
        a.st_st(REC + 4 * q, R_V0)
    a.st_st(REC + 4 * 20, R_SP)
    for q in range(7):
        a.addi(R_V0, R_SP, 4 * q)
        a.ld32_cms(R_V0, R_V0)
        a.st_st(REC + 4 * (21 + q), R_V0)


def emit_trap_fatal(a, J, abs_of) -> None:
    """`hwt_fatal`, `hwt_lost_fatal` (CMIT=0, in a trap handler that saved R_TMP, R_TMP2 and V0..V4)."""
    for name, kind in (("hwt_fatal", KIND_TRAP), ("hwt_lost_fatal", KIND_LOST)):
        a.label(name)
        a.addi(R_V4, 63, kind)
        a.br("hwt_fatal_do")
    a.label("hwt_fatal_do")
    for q, off in ((1, 0x22), (2, 0x08), (5, 0x8C), (6, 0x49)):
        a.ld_local6(R_V1, off)
        for _ in range(3):
            a.nop()
        a.st_st(REC + 4 * q, R_V1)
    for q, csr in ((3, 0x4E003803), (4, 0x46003A03)):
        a.alu1(csr | (R_V1 << 14))
        for _ in range(3):
            a.nop()
        a.st_st(REC + 4 * q, R_V1)
    a.rdcsr_epc(R_V3)
    for _ in range(3):
        a.nop()
    a.shli(R_V3, R_V3, 9)
    a.shri(R_V3, R_V3, 6)
    for q in range(4):
        a.addi(R_V1, R_V3, 4 * q - 8)
        a.ld32_cms(R_V2, R_V1)
        for _ in range(3):
            a.nop()
        a.st_st(REC + 4 * (28 + q), R_V2)
    emit_record(a, J, KIND_TRAP)
    a.st_st(REC, R_V4)
    a.movl(R_V2, 0x7F000000 | (abs_of("hwt_report") >> 3) & 0x7FFFFF)
    a.wrcsr_epc(R_V2)
    a.wrs49(2)
    a.br("hwt_ret")


def emit_stop_hook(a, J, kind: int, regs: tuple[int, ...] = ()) -> None:
    """At `double_fault` / `report_common`: on the VAIO (no COM1, no QEMU) the report instead of an endless loop."""
    skip = a.uid("no_crash")
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.testi(R_V0, CFG_FLAG_QUIET_COM1)
    a.br_cc(CC_E, skip)
    for q, r in enumerate((*regs, *(63,) * 6)[:6], 1):
        a.st_st(REC + 4 * q, r)
    for q in range(28, 32):
        a.st_st(REC + 4 * q, 63)
    emit_record(a, J, kind)
    a.br("hw_trap_report")
    a.label(skip)


def emit_disk_hung(a, J) -> None:
    """`crash_disk` (from ide_wait_*: r0 = IDE status, M0 = sector, M1 = write)."""
    a.label("crash_disk")
    emit_stop_hook(a, J, KIND_DISK, (0, s2.R_M0, s2.R_M1))
    a.emit_com1_lit_str("Q:DISK HUNG\r\n")
    a.br("done_report")


def emit_deadline_init(a, deadline_s: int) -> None:
    """In platform_init (R_STATE valid; clobbers R_V0, R_V1, R_TMP)."""
    a.mov(R_V0, 63)
    if deadline_s:
        emit_deadline_now(a, R_V0, R_V1)
        a.addl(R_V0, R_V0, int(deadline_s * DEADLINE_HZ))
    a.st_st(OFF_S4_DEADLINE, R_V0)
    a.st_st(SHOWN, 63)


def emit_deadline_poll(a) -> None:
    """In ps2_poll_adb (clobbers R_V0..R_V2, R_TMP)."""
    done = a.uid("s4_nodl")
    a.ld_st(R_V0, OFF_S4_DEADLINE)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, done)
    emit_deadline_now(a, R_V1, R_V2)
    a.sub(R_V1, R_V1, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(s2.CC_S, done)
    a.br("crash_s4")
    a.label(done)


SHOW_S = 40  # long enough for a photo


def emit_devices(a) -> None:
    """`mmio_read` and `mmio_write`: the device accesses of the report and of the S4 sequence."""
    A0, A2, VAL = s2.R_A0, s2.R_A2, s2.R_M1
    P, P4, V = s2.R_M3, s2.R_M5, s2.R_M4

    def sr8() -> None:
        lbl = a.uid("crash_sr8")
        a.label(lbl)
        a.rdcsr_sr8(R_TMP2)
        a.testi(R_TMP2, 8)
        a.br_cc(CC_E, lbl)

    def written() -> None:
        a.nop()
        a.nop()
        a.alu1(0x72800003)  # FLUSHB
        a.fence()
        a.ret()

    def when(pa: int, body) -> None:
        nxt = a.uid("crash_io")
        a.cmpl(A0, pa)
        a.br_cc(CC_NE, nxt)
        body()
        a.label(nxt)

    def selector() -> None:  # P4 = selector of the latched configuration address (docs, quirk 4.1); slot 21 is not used
        a.movl(P4, s2.STAGE2_STATE_BASE + OFF_PCI_ADDR)
        a.ld32_cms(P, P4)
        a.shri(P4, P, 11)
        a.andi(P4, P4, 31)
        a.addi(P4, P4, 11)
        a.addi(R_TMP, 63, 1)
        a.sll(R_TMP, R_TMP, P4)
        a.andl(P, P, 0x7FC)
        a.or_(P4, R_TMP, P)

    def bus_address() -> None:  # P = CPU address of the device register at A0
        skip = a.uid("crash_bus")
        a.mov(P, A0)
        a.addl(R_TMP, A0, -OHCI_CPU & MASK32)
        a.cmpl(R_TMP, 0x100000)
        a.br_cc(s2.CC_AE, skip)
        a.addl(P, A0, (OHCI_BUS - OHCI_CPU) & MASK32)
        a.label(skip)

    ports8 = ((KBC_DATA, 0x60), (KBC_CMD, 0x64), (CMOS_IDX, 0x70), (CMOS_DAT, 0x71))
    ports16 = ((PM1_STS, 0x8000), (PM1_EN, 0x8002), (PM1_CNT, 0x8004))

    a.label("mmio_read")  # A0 -> VAL (32-bit; ports as the S4 sequence names them)
    for pa, port in ports8:
        def rd8(port=port) -> None:
            a.movl(s2.R_T2, port)
            a.mov(0, 63)
            a.in8_r0_r40()
            a.nop()
            a.nop()
            a.andl(VAL, 0, 0xFF)
            a.ret()
        when(pa, rd8)
    for pa, port in ports16:
        def rd16(port=port) -> None:
            a.movl(P, port)
            a.movl(P4, port + 4)
            a.in16_r0(P, P4)
            a.andl(VAL, 0, 0xFFFF)
            a.ret()
        when(pa, rd16)

    def rd_cfg() -> None:
        selector()
        a.movl(R_TMP, 0xAF)
        a.st_local6(0x13, R_TMP, commit=False)
        a.st_local6(0x0B, P4, commit=False)
        a.ld_local6(VAL, 0x1B, commit=False)
        a.nop()
        a.nop()
        a.ret()
    when(PCI_DATA, rd_cfg)
    bus_address()
    a.ld32_mmio(VAL, P)
    a.nop()
    a.nop()
    a.ret()

    a.label("mmio_write")  # [A0] = A2
    for pa, port in ports8:
        def wr8(port=port) -> None:
            a.movl(P, port)
            a.andl(V, A2, 0xFF)
            sr8()
            a.out8(P, V)
            written()
        when(pa, wr8)
    for pa, port in ports16:
        def wr16(port=port) -> None:
            a.movl(P, port)
            a.movl(P4, port + 4)
            a.andl(V, A2, 0xFFFF)
            sr8()
            a.out16(P, P4, V)
            written()
        when(pa, wr16)

    def latch() -> None:
        a.movl(P, s2.STAGE2_STATE_BASE + OFF_PCI_ADDR)
        a.st32_cms(P, A2)
        a.ret()
    when(PCI_ADDR, latch)

    def wr_cfg() -> None:
        selector()
        a.movl(R_TMP, 0xBF)
        a.st_local6(0x13, R_TMP, commit=False)
        a.st_local6(0x0B, P4, commit=False)
        a.st_local6(0x1B, A2, commit=True)
        a.fence()
        a.ret()
    when(PCI_DATA, wr_cfg)
    bus_address()
    sr8()
    a.st32_vga(P, A2)
    a.fence()
    a.ret()


def emit_crash(a, *, panel8: bool) -> None:
    """`hw_trap_report`, `vaio_s4_cycle` and the device accesses they call. Never return to the Mac."""
    emit_devices(a)

    def to_32bpp() -> None:
        if panel8:
            from quadra_stage2_panel8 import p8_addr

            skip = a.uid("crash_p8")
            a.movl(R_V0, p8_addr("ON"))
            a.ld32_cms(R_V0, R_V0)
            a.cmpi(R_V0, 0)
            a.br_cc(CC_E, skip)
            a.movl(R_STATE, s2.STAGE2_STATE_BASE)
            a.call("p8_to32")
            a.label(skip)

    emit_trap_report(a, words=WORDS, shown=SHOWN, show_s=SHOW_S, before_draw=to_32bpp)
    a.br("crash_s4")
    emit_power_cycle(a)


def emit_power_cycle(a) -> None:
    """`crash_shutdown` and `crash_s4` (need `emit_devices`; own stack and state area, so any core can branch there)."""
    A0, A2 = s2.R_A0, s2.R_A2
    a.label("crash_shutdown")  # Shut Down: time for the disk to write its cache
    a.movl(A2, 0x80000000)  # 2.5 s
    a.call("s4_delay")
    a.label("crash_s4")
    a.movl(s2.R_STATE, s2.STAGE2_STATE_BASE)
    a.br("vaio_s4_cycle")  # (its subroutines come first)
    emit_s4_cycle(a, fallback="crash_no_s4")
    a.label("crash_no_s4")  # the keyboard controller's reset
    a.movl(A0, KBC_CMD)
    a.movl(A2, 0xFE)
    a.call("mmio_write")
    a.label("crash_spin")
    a.br("crash_spin")



RESULT_S = 4  # units of 3.75 s: how long the result of a finished program stays on the panel


def emit_program_end(a) -> None:
    """The 68000 core's end of a run on the VAIO: `prog_end` shows the result for 15 s, then the power cycle."""
    emit_devices(a)
    a.label("prog_end")
    for _ in range(RESULT_S):
        a.movl(s2.R_A2, 0xC0000000)
        a.call("s4_delay")
    a.br("crash_s4")
    emit_power_cycle(a)
