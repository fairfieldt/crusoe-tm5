#!/usr/bin/env python3
"""Stage-2 S4 power cycle for the VAIO: ends a run without the BIOS stop "0211: Keyboard error, press F1".

A watchdog or keyboard-controller reset leaves the USB devices powered, and the BIOS then usually waits for F1.
`tools/vaio_s4_reboot.c` avoids that from inside Linux, but a guest that has panicked or hangs cannot run it. This is
the same sequence, through the same device accesses, in Stage-2. It runs

  - when the guest calls SBI SRST (`reboot`, `poweroff`), and
  - at a deadline shortly before the ALi watchdog fires, unless the guest has disarmed the watchdog by then.

It never switches the machine off unless the wake alarm, its enable bit and SCI_EN read back right. Otherwise it falls
back to the keyboard-controller reset.
"""

from __future__ import annotations

ACPI_PA = 0x10002000
KBC_PA = 0x10001000
CMOS_IDX, CMOS_DAT, PM1_STS, PM1_EN, PM1_CNT, PCI_ADDR, PCI_DATA = (
    ACPI_PA + o for o in (0x00, 0x04, 0x08, 0x10, 0x14, 0x54, 0x58)
)
KBC_DATA, KBC_CMD = KBC_PA, KBC_PA + 4
PMU_BDF = 0x80008800  # ALi M7101, 00:11.0
PMU_ID = 0x710110B9
OHCI_BARS = (0x000E0000, 0x40103000)
CYCLES_PER_US = 860
WAKE_SECONDS = 8
WDT_MARGIN_S = 20  # the power cycle starts this long before the watchdog
DEADLINE_HZ = 860_050_000 / (1 << 20)  # deadline unit: TSC >> 20
OFF_S4_DEADLINE = 0xC14  # state: TSC >> 20 at which to power-cycle, 0 = never


def emit_deadline_now(a, d: int, tmp: int) -> None:
    """d = TSC >> 20 (32 bits)."""
    a.rdcsr1_tsc_hi(d)
    a.rdcsr1_tsc_lo(tmp)
    a.shli(d, d, 12)
    a.shri(tmp, tmp, 20)
    a.or_(d, d, tmp)


def emit_s4_init(a, deadline_s: int) -> None:
    """At Stage-2 entry (R_STATE valid)."""
    import rv32_stage2_cms as s2

    if deadline_s > 0:
        emit_deadline_now(a, s2.R_M0, s2.R_M1)
        a.addl(s2.R_M0, s2.R_M0, int(deadline_s * DEADLINE_HZ))
        a.st_state(OFF_S4_DEADLINE, s2.R_M0)
    else:
        a.st_state(OFF_S4_DEADLINE, 63)


def emit_s4_poll(a) -> None:
    """At the end of `ps2_drain_hw` (same registers: clobbers R_M2, R_M3, R_TMP, R_TMP2), in place of its RET."""
    import rv32_stage2_cms as s2
    from rv32_stage2_cms import CC_E, CC_S

    a.ld_state(s2.R_M3, OFF_S4_DEADLINE)
    emit_deadline_now(a, s2.R_M2, s2.R_TMP2)
    a.cmpi(s2.R_M3, 0)
    a.br_cc(CC_E, "s4_poll_ret")
    a.sub(s2.R_M2, s2.R_M2, s2.R_M3)
    a.cmpi(s2.R_M2, 0)
    a.br_cc(CC_S, "s4_poll_ret")
    # Deadline: go, unless the guest has disarmed the watchdog (`vaio-s4-reboot --disarm-wdt` clears 00:11.0 reg 0xCC).
    a.push_lr(s2.R_M4)
    for r in (s2.R_A0, s2.R_A1, s2.R_A2, s2.R_M0, s2.R_M1):
        a.push(r)
    a.movl(s2.R_A2, PMU_BDF | 0xCC)
    a.call("s4_pci_rd")
    a.cmpi(s2.R_M1, 0)
    a.br_cc(s2.CC_NE, "vaio_s4_cycle")
    a.st_state(OFF_S4_DEADLINE, 63)
    for r in (s2.R_M1, s2.R_M0, s2.R_A2, s2.R_A1, s2.R_A0, s2.R_M4):
        a.pop(r)
    a.mtlr(s2.R_M4)
    a.label("s4_poll_ret")
    a.ret()


def emit_s4_cycle(a, *, fallback: str) -> None:
    """`vaio_s4_cycle`: does not return; branches to `fallback` before the power-off if a safety check fails."""
    import rv32_stage2_cms as s2
    from rv32_stage2_cms import CC_B, CC_E, CC_NE, MASK32

    A0, A1, A2, VAL, LR = s2.R_A0, s2.R_A1, s2.R_A2, s2.R_M1, s2.R_LR_SAVE
    T, T2 = s2.R_TMP, s2.R_TMP2
    # Not touched by mmio_read / mmio_write:
    SEC, MIN, HR, DAY, FMT = s2.R_T4, s2.R_T5, s2.R_T6, s2.R_T7, s2.R_T8
    V0, CNT = s2.R_T0, s2.R_T1

    # --- Subroutines ---
    def sub(name: str) -> None:
        a.label(name)
        a.push_lr(LR)

    def end() -> None:
        a.pop(LR)
        a.mtlr(LR)
        a.ret()

    def wr(pa: int) -> None:  # [pa] = A2
        a.movl(A0, pa)
        a.addi(A1, 63, 4)
        a.call("mmio_write")

    def rd(pa: int) -> None:  # VAL = [pa]
        a.movl(A0, pa)
        a.addi(A1, 63, 4)
        a.call("mmio_read")

    sub("s4_pci_rd")  # A2 = config address -> VAL
    wr(PCI_ADDR)
    rd(PCI_DATA)
    end()

    sub("s4_cmos_rd")  # A2 = register -> VAL
    wr(CMOS_IDX)
    rd(CMOS_DAT)
    a.andl(VAL, VAL, 0xFF)
    end()

    sub("s4_cmos_wr")  # A2 = register | value << 8
    a.push(A2)
    a.andl(A2, A2, 0xFF)
    wr(CMOS_IDX)
    a.pop(A2)
    a.shri(A2, A2, 8)
    wr(CMOS_DAT)
    end()

    a.label("s4_delay")  # A2 = cycles (leaf; clobbers T, T2)
    a.rdcsr1_tsc_lo(T2)
    a.label("s4_delay_loop")
    a.rdcsr1_tsc_lo(T)
    a.sub(T, T, T2)
    a.cmp(T, A2)
    a.br_cc(CC_B, "s4_delay_loop")
    a.ret()

    def delay_us(us: int) -> None:
        a.movl(A2, us * CYCLES_PER_US)
        a.call("s4_delay")

    sub("s4_kbc_ibf")  # wait until the controller takes a byte (at most 200 ms)
    a.movl(CNT, 2000)
    a.label("s4_ibf_loop")
    rd(KBC_CMD)
    a.testi(VAL, 2)
    a.br_cc(CC_E, "s4_ibf_done")
    delay_us(100)
    a.addi(CNT, CNT, -1)
    a.cmpi(CNT, 0)
    a.br_cc(CC_NE, "s4_ibf_loop")
    a.label("s4_ibf_done")
    end()

    sub("s4_kbc_cmd")  # port 0x64 <- A2
    a.push(A2)
    a.call("s4_kbc_ibf")
    a.pop(A2)
    wr(KBC_CMD)
    end()

    sub("s4_kbc_dat")  # port 0x60 <- A2
    a.push(A2)
    a.call("s4_kbc_ibf")
    a.pop(A2)
    wr(KBC_DATA)
    end()

    sub("s4_kbc_drain")  # discard bytes until none has come for 20 ms (at most 64 bytes)
    a.addi(V0, 63, 63)
    a.label("s4_drain_byte")
    a.movl(CNT, 200)
    a.label("s4_drain_wait")
    rd(KBC_CMD)
    a.testi(VAL, 1)
    a.br_cc(CC_NE, "s4_drain_got")
    delay_us(100)
    a.addi(CNT, CNT, -1)
    a.cmpi(CNT, 0)
    a.br_cc(CC_NE, "s4_drain_wait")
    a.br("s4_drain_done")
    a.label("s4_drain_got")
    rd(KBC_DATA)
    a.addi(V0, V0, -1)
    a.cmpi(V0, 0)
    a.br_cc(CC_NE, "s4_drain_byte")
    a.label("s4_drain_done")
    end()

    a.label("s4_bcd2bin")  # VAL: BCD -> binary (leaf)
    a.shri(T, VAL, 4)
    a.shli(T2, T, 2)
    a.shladd(T, T, T2, 1)  # 6 * tens
    a.sub(VAL, VAL, T)
    a.ret()
    a.label("s4_bin2bcd")  # VAL: binary (0..99) -> BCD (leaf)
    a.mov(T, 63)
    a.label("s4_b2b_loop")
    a.cmpi(VAL, 10)
    a.br_cc(CC_B, "s4_b2b_done")
    a.addi(VAL, VAL, -10)
    a.addi(T, T, 16)
    a.br("s4_b2b_loop")
    a.label("s4_b2b_done")
    a.or_(VAL, VAL, T)
    a.ret()

    def cmos_rd(reg: int) -> None:
        a.movl(A2, reg)
        a.call("s4_cmos_rd")

    def cmos_wr(reg: int, val: int) -> None:
        a.shli(A2, val, 8)
        a.ori(A2, A2, reg)
        a.call("s4_cmos_wr")

    def cmos_check(reg: int, val: int, mask: int = 0xFF) -> None:
        cmos_rd(reg)
        a.andl(VAL, VAL, mask)
        a.cmp(VAL, val)
        a.br_cc(CC_NE, fallback)

    def pmu_set(reg: int, clear: int, set_: int) -> None:
        a.movl(A2, PMU_BDF | reg)
        a.call("s4_pci_rd")
        a.andl(V0, VAL, ~clear & MASK32)
        a.orl(V0, V0, set_)
        a.mov(A2, V0)
        wr(PCI_DATA)

    # --- The sequence of tools/vaio_s4_reboot.c ---
    a.label("vaio_s4_cycle")
    a.movl(s2.R_SP, s2.STAGE2_STACK_TOP)
    a.st_state(OFF_S4_DEADLINE, 63)  # reading port 0x64 polls the deadline: do not start again
    # Root-hub power off and reset of both OHCI controllers
    for bar in OHCI_BARS:
        for off, val in ((0x50, 1), (0x54, 0x200), (0x58, 0x200), (0x5C, 0x200)):
            a.movl(A2, val)
            wr(bar + off)
        delay_us(50_000)
        a.mov(A2, 63)
        wr(bar + 0x04)
        a.addi(A2, 63, 1)
        wr(bar + 0x08)
        delay_us(20_000)
    delay_us(200_000)
    # Quiet the pointing stick (0xF5)
    a.call("s4_kbc_drain")
    a.movl(A2, 0xD4)
    a.call("s4_kbc_cmd")
    a.movl(A2, 0xF5)
    a.call("s4_kbc_dat")
    a.call("s4_kbc_drain")

    # RTC alarm: BCD and 24-hour mode only (what the BIOS sets)
    a.movl(CNT, 1000)
    a.label("s4_uip")
    cmos_rd(0x0A)
    a.testl(VAL, 0x80)
    a.br_cc(CC_E, "s4_uip_ok")
    delay_us(10)
    a.addi(CNT, CNT, -1)
    a.cmpi(CNT, 0)
    a.br_cc(CC_NE, "s4_uip")
    a.label("s4_uip_ok")
    cmos_rd(0x0B)
    a.mov(FMT, VAL)
    a.andi(T, FMT, 6)
    a.cmpi(T, 2)
    a.br_cc(CC_NE, fallback)
    for reg, dst in ((0x00, SEC), (0x02, MIN), (0x04, HR)):
        cmos_rd(reg)
        a.call("s4_bcd2bin")
        a.mov(dst, VAL)
    cmos_rd(0x07)
    a.andi(DAY, VAL, 0x3F)
    a.addi(SEC, SEC, WAKE_SECONDS)
    for cur, limit, nxt in ((SEC, 60, MIN), (MIN, 60, HR), (HR, 24, None)):
        a.cmpi(cur, limit)
        a.br_cc(CC_B, "s4_alarm_set")
        a.addi(cur, cur, -limit)
        if nxt is not None:
            a.addi(nxt, nxt, 1)
    a.mov(DAY, 63)  # past midnight: any day
    a.label("s4_alarm_set")
    for reg, src in ((0x01, SEC), (0x03, MIN), (0x05, HR)):
        a.mov(VAL, src)
        a.call("s4_bin2bcd")
        a.mov(src, VAL)
        cmos_wr(reg, src)
    cmos_rd(0x0D)
    a.andl(V0, VAL, 0xC0)
    a.or_(V0, V0, DAY)
    cmos_wr(0x0D, V0)
    cmos_rd(0x0C)
    a.ori(V0, FMT, 0x20)
    cmos_wr(0x0B, V0)
    cmos_check(0x0B, V0)
    cmos_check(0x0D, DAY, 0x3F)
    cmos_check(0x05, HR)
    cmos_check(0x03, MIN)
    cmos_check(0x01, SEC)
    # RTC wake: clear the status bits, enable, read back
    a.movl(A2, 0x8400)
    wr(PM1_STS)
    rd(PM1_EN)
    a.orl(A2, VAL, 0x0400)
    wr(PM1_EN)
    rd(PM1_EN)
    a.testl(VAL, 0x0400)
    a.br_cc(CC_E, fallback)
    rd(PM1_CNT)
    a.andl(V0, VAL, 0xFFFF)
    a.cmpl(V0, 0xFFFF)
    a.br_cc(CC_E, fallback)
    a.testi(V0, 1)  # SCI_EN
    a.br_cc(CC_E, fallback)
    a.andl(SEC, V0, 0xFFFF & ~0x3C00)  # PM1_CNT without SLP_TYP and SLP_EN
    delay_us(100_000)
    # Power management controller: cut the USB power (GP14), set the S4 bits
    a.movl(A2, PMU_BDF)
    a.call("s4_pci_rd")
    a.cmpl(VAL, PMU_ID)
    a.br_cc(CC_NE, fallback)
    pmu_set(0x88, 0x03 << 16, 0)
    pmu_set(0xBC, 0, 0x80 << 24)
    pmu_set(0x80, 0, 0x0B << 24)
    a.movl(A2, PMU_BDF | 0x88)
    a.call("s4_pci_rd")
    a.testl(VAL, 0x03 << 16)
    a.br_cc(CC_NE, fallback)
    delay_us(50_000)
    # Tell the keyboard / embedded controller about S4
    a.call("s4_kbc_drain")
    a.movl(A2, 0xB1)
    a.call("s4_kbc_cmd")
    delay_us(1000)
    a.call("s4_kbc_drain")
    a.movl(A2, 0xBE)
    a.call("s4_kbc_cmd")
    delay_us(1000)
    a.movl(A2, 0x90)
    a.call("s4_kbc_dat")
    delay_us(1000)
    a.movl(A2, 0x04)
    a.call("s4_kbc_dat")
    a.movl(CNT, 5000)  # its answer can take a while (at most 500 ms)
    a.label("s4_ack_wait")
    rd(KBC_CMD)
    a.testi(VAL, 1)
    a.br_cc(CC_NE, "s4_ack")
    delay_us(100)
    a.addi(CNT, CNT, -1)
    a.cmpi(CNT, 0)
    a.br_cc(CC_NE, "s4_ack_wait")
    a.label("s4_ack")
    rd(KBC_DATA)
    delay_us(50_000)
    # SLP_TYP = 4 (S4), then SLP_EN
    a.orl(A2, SEC, 4 << 10)
    wr(PM1_CNT)
    a.orl(A2, SEC, (4 << 10) | (1 << 13))
    wr(PM1_CNT)
    a.label("s4_off")
    a.br("s4_off", commit=True)
