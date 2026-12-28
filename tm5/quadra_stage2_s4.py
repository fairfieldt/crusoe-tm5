#!/usr/bin/env python3
"""VAIO Quadra Stage-2 shutdown / restart plumbing: quiesce, RTC S4 power cycle and
bounded deadline handling.

Two entry points end the Quadra runtime on a physical VAIO:

  * `s4_guest_shutdown` — the guest wrote VIA2 port B power-off (q800's VIA2 pR bit; the
    same write QEMU q800 turns into `qemu_system_shutdown_request`).  Dross init has already
    unmounted/drained its disks before this bit is cleared.  On an emulator build (no
    `CFG_FLAG_QUIET_COM1`) this path is *not* taken and the old `Q:SHUTDOWN`/qemu_exit flow
    remains unchanged.
  * the deadline (`s4_poll`, armed from `--wdt-sec` by the ELF builder): shortly before the
    ALi M7101 watchdog would reset the machine, Stage-2 first asks the guest's ordinary
    serial-A init console (`q800-console`, service on SCC-A channel A) to run `shutdown`.
    The command is fed one byte at a time into the emulated ESCC channel A receiver.  Only
    after the guest drains its filesystems and clears the VIA2 power-off bit do we run the
    S4 sequence.  If the guest does not confirm within the grace window, we record a timeout
    failure and leave the machine running for the watchdog (emergency fallback), never a
    forced/unclean S4.  A later guest-initiated clean VIA2 power-off is still accepted as a
    "late clean" S4 (the flush proof is still required), with its own status/text marker.

Hardware sequence (physical VAIO PCG-C1MSX, TM5800 Stage-2 takeover, SMM off):
  - quiesce ESP (cancel request, reset controller, lower IRQ/DRQ), issue ATA FLUSH CACHE
    and verify completion/status; abort without power-off if that proof fails;
  - read both ALi M5237 OHCI BAR0s from PCI config and stop each (interrupts off,
    status cleared, list enables and
    HCCA/head pointers cleared, root-hub port power off) and the ALi M5451 AC'97 audio DMA
    (stop channels, mask/clear interrupts, clear PCI bus-master);
  - quiet the pointing stick and keyboard (bounded, same commands as drossrst/vaio-agent);
  - program the CMOS RTC alarm 8 s ahead in the clock's own BCD/binary and 12/24-hour format,
    including day-of-month alarm register 0x0D bits 0-5 (0 only when crossing midnight),
    enable ALARM_ON and verify the written bytes read back;
  - clear PM1 RTC/wake status, enable RTC_EVENT and verify it reads back;
  - select the working PM1 control register: the ALi M7101's real PM1_CNT at I/O port 0x8004
    is preferred when it is not 0xFFFF and has SCI_EN (bit 0); the Sony FADT 0x8086 SMM trap
    is only a fallback (it floats 0xFFFF with SMM off; see
    docs/TM5800-REAL-SILICON-QUIRKS.md §4.2 and tools/vaio_s4_reboot.c);
  - apply the Sony S4 PMU prep (ALi M7101 GP14 USB VBUS cut + S4 bits via the northbridge
    local6[0x0B/0x13/0x1B] PCI config engine) and the H8S EC S4 handshake, all read back;
  - write PM1_CNT SLP_TYP=4 then SLP_EN (S4).  Any failed proof aborts *before* the SLP_EN
    write and leaves the machine powered for inspection / watchdog emergency reset.

Tests intercept the low-level `s4_out*`/`s4_in*`/`s4_mmio_*`/`s4_pci_*`/`s4_delay_us` labels
and execute this code on the TM5800 interpreter to assert exact register writes and order.
"""

from __future__ import annotations

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE
from rv32_stage2_cms import CC_S
from m68k_stage2_bus import (
    R_A0,
    R_A1,
    R_A2,
    R_LR,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_SP,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
    STAGE2_STACK_TOP,
)
from quadra_stage2_sys import A

# ---------------------------------------------------------------------------
# Hardware constants (proven on the VAIO; keep rationale in docs/HARDWARE.md,
# docs/TM5800-REAL-SILICON-QUIRKS.md and vaio_netboot_agent.c/drossrst.c)
# ---------------------------------------------------------------------------
CMOS_IDX = 0x70
CMOS_DAT = 0x71
KBC_DATA = 0x60
KBC_CMD = 0x64

PM1_STS = 0x8000
PM1_EN = 0x8002
PM1_CNT_REAL = 0x8004       # ALi M7101 real PM1_CNT (SMM off under Stage-2)
PM1_CNT_FADT = 0x8086       # Sony FADT PM1a_CNT, SMM proxy/trap; floats 0xFFFF with s49=0
PM1_RTC_EVENT = 0x0400
PM1_WAKE_STATUS = 0x8000
PM1_SLEEP_TYPE_SHIFT = 10
PM1_SLEEP_TYPE_MASK = 7 << PM1_SLEEP_TYPE_SHIFT
PM1_SLEEP_ENABLE = 1 << 13
PM1_S4_TYPE = 4

CMOS_REG_SEC = 0x00
CMOS_REG_SEC_ALARM = 0x01
CMOS_REG_MIN = 0x02
CMOS_REG_MIN_ALARM = 0x03
CMOS_REG_HOUR = 0x04
CMOS_REG_HOUR_ALARM = 0x05
CMOS_REG_DAY = 0x07
CMOS_REG_A = 0x0A
CMOS_REG_B = 0x0B
CMOS_REG_C = 0x0C
CMOS_REG_DAY_ALARM = 0x0D
CMOS_DAY_ALARM_MASK = 0x3F
CMOS_ALARM_ON = 0x20
CMOS_BINARY = 0x04
CMOS_HOURS_24 = 0x02
CMOS_PM = 0x80
RTC_UPDATING = 0x80

WAKE_SECONDS = 8

# Real-stage-2 deadlines: start the serial-A shutdown request early enough for Dross init's
# 20 s filesystem drain (DRAIN_NS) plus service/graphics stop, with a margin before the loader
# watchdog for the S4 execution and emergency reset.  The watchdog remains the only emergency
# fallback.  The margin must cover S4's own bounded waits (OHCI ~0.14 s, KBC/EC ~2.4 s, up to
# 3 s to observe a failed SLP_EN plus status output) without relying on the watchdog first.
# The loader also reloads the watchdog immediately before the Stage-2 handoff, so slow loader
# work (framebuffer/audio/NTFS resolve) does not silently consume this margin.
S4_GRACE_SECONDS = 30
S4_WATCHDOG_MARGIN_SECONDS = 10
TSC_HZ = 860_050_000
DEADLINE_SHIFT = 20
DEADLINE_HZ = TSC_HZ / (1 << DEADLINE_SHIFT)   # TSC >> 20 ticks per second
SERIAL_SHUTDOWN_CMD = b"shutdown\r"
SERIAL_CMD_LEN = len(SERIAL_SHUTDOWN_CMD)


def deadline_ticks(seconds: int) -> int:
    """TSC >> 20 ticks in `seconds`, floored (one tick is ~1.22 ms)."""
    return (int(seconds) * TSC_HZ) >> DEADLINE_SHIFT

# PCI config addresses / IDs (bus 0, function 0; see docs/HARDWARE.md table)
PMU_BDF = 0x80008800       # ALi M7101 00:11.0
PMU_ID = 0x710110B9
AUDIO_BDF = 0x80003000     # ALi M5451 00:06.0 (BAR0 is read from PCI config)
AUDIO_ID = 0x545110B9
OHCI_BDFS = (0x80007800, 0x8000A000)   # ALi M5237 00:0f.0 and 00:14.0
OHCI_ID = 0x523710B9
PMU_GP14_REG = PMU_BDF | 0x88
PMU_S4_BC_REG = PMU_BDF | 0xBC
PMU_S4_80_REG = PMU_BDF | 0x80
PMU_WDT_REG = PMU_BDF | 0xCC
WDT_RESET_ENABLE = 0x02000000
WDT_SECONDS_MODE = 0x00000040   # low byte 0x40 | N = seconds mode (0x80 | N = minutes)
WDT_EMERGENCY_SECONDS = 3

# OHCI BAR0 is NOT fixed: the BIOS/Linux assignment differs by boot and sibling
# (docs/HARDWARE.md: "BARs are whatever the BIOS assigned and differ between siblings: read
# them from config space").  s4_ohci_quiesce reads it from 00:0f.0 / 00:14.0 config space.

# SYS state status values (stored in S4_STATUS; reported in HUD/serial status text too)
S4_ST_IDLE = 0
S4_ST_DEADLINE_REQ = 1      # serial-A shutdown requested, waiting for guest VIA2 confirmation
S4_ST_CLEAN = 2             # guest VIA2 poweroff -> clean S4
S4_ST_CLEAN_DEADLINE = 3    # guest VIA2 after the deadline's serial-A shutdown request
S4_ST_TIMEOUT = 4           # deadline grace expired; failure, no S4 (watchdog emergency only)
S4_ST_ABORT_FLUSH = 5       # ESP/ATA flush quiesce proof failed
S4_ST_ABORT_RTC = 6         # RTC alarm programming/readback failed
S4_ST_ABORT_PM1 = 7         # no valid PM1_CNT (SCI_EN) or RTC wake enable did not read back
S4_ST_ABORT_PMU = 8         # ALi M7101 S4 prep did not read back
S4_ST_EMERGENCY = 9         # S4 write did not power off; 3 s emergency watchdog armed
S4_ST_CLEAN_LATE = 10       # guest VIA2 arrived after grace timeout; clean S4 accepted
S4_ST_ABORT_OHCI = 11       # OHCI config/invalid BAR or verified stop failed
S4_ST_ABORT_AUDIO = 12      # present audio device had invalid BAR or stop proof failed
S4_ST_CLEAN_DEGRADED = 13   # clean guest/ATA but OHCI used verified busmaster/IRQ fallback

# S4_STATE (machine flow, distinct from S4_STATUS)
S4_S_IDLE = 0
S4_S_REQ = 1
S4_S_FAILED = 2
S4_S_RUNNING = 3

# SYS state work fields (S4_WORK indices)
W_FMT = 0
W_BIN = 1
W_H24 = 2
W_SEC = 3
W_MIN = 4
W_HR = 5
W_DAY = 6
W_ASEC = 7
W_AMIN = 8
W_AHR = 9
W_ROLL = 10
W_DAY_OUT = 11
W_HOUT = 12
W_MOUT = 13
W_SOUT = 14
W_DAY_EXPECT = 15
W_FMTB_EXPECT = 16
W_PM1_PORT = 17
W_PM1_CNT = 18
W_PM = 19
# Targeted OHCI failure diagnostics (S4_WORK[20..24])
W_OHCI_BDF = 20
W_OHCI_BAR = 21
W_OHCI_CHK = 22
W_OHCI_V1 = 23
W_OHCI_V2 = 24
W_OHCI_ADDR = 25        # chosen MMIO access base (config BAR or translated CPU address)
W_OHCI_REV_BUS = 26     # HcRevision probe at the config BAR value
W_OHCI_REV_ALT = 27     # HcRevision probe at BAR-0xA8000000 (CPU window translation)
S4_WORK_WORDS = 32


def _ldv(a, r: int, name: str, idx: int = 0) -> None:
    a.movl(R_TMP, A(name, idx))
    a.ld32_cms(r, R_TMP)


def _stv(a, name: str, r: int, idx: int = 0) -> None:
    assert r != R_TMP
    a.movl(R_TMP, A(name, idx))
    a.st32_cms(R_TMP, r)


def _stvi(a, name: str, imm: int, tmp: int = R_TMP2, idx: int = 0) -> None:
    if -128 <= imm <= 127:
        a.addi(tmp, 63, imm)
    else:
        a.movl(tmp, imm & 0xFFFFFFFF)
    _stv(a, name, tmp, idx)


def _status_text(a, text: str) -> None:
    for ch in text:
        a.addi(R_A0, 63, ord(ch))
        a.call("scc_status_byte")


def _deadline_now(a, d: int, tmp: int, tmp2: int) -> None:
    """d = low 32 bits of the tear-free 64-bit TSC >> 20.

    The full 64-bit TSC is read with the stock CMS `hi, lo, hi` tear-free pattern, then
    reduced to the low 32 bits of TSC >> 20.  Callers compare the modular unsigned elapsed
    against a captured start (`S4_TSC_START`), so a carry through the 32-bit TSC>>20 boundary
    (about every 60.6 days if the firmware did not reset the TSC at boot) is harmless.
    """
    a.emit_rd_hw_time(d, tmp, tmp2)    # d = (TSC >> 6) lo, tmp = (TSC >> 6) hi
    a.shri(d, d, 14)
    a.shli(tmp, tmp, 18)
    a.or_(d, d, tmp)


def _emit_low_io(a) -> None:
    """Hardware access subroutines.  Tests intercept these labels to model the devices and log
    every register access in order.  They preserve R_M*/R_T*/R_F* and only clobber scratch."""

    # 8-bit I/O
    a.label("s4_out8")                 # R_A0=port, R_A1=val
    a.br("port_out8_sync")             # paced ISA out8 (real-silicon ordered)

    a.label("s4_in8")                  # R_A0=port -> R_V0=byte
    a.mov(R_A2, R_A0)
    a.mov(0, 63)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_V0, 0, 0xFF)
    a.ret()

    # 16-bit I/O (TM5800 uses the paired port/port+4 atom)
    a.label("s4_out16")                # R_A0=port, R_A1=val
    a.addi(R_A2, R_A0, 4)
    a.br("port_out16_sync")

    a.label("s4_in16")                 # R_A0=port -> R_V0=word
    a.addi(R_A2, R_A0, 4)
    a.in16_r0(R_A0, R_A2)
    a.andl(R_V0, 0, 0xFFFF)
    a.ret()

    # 32-bit I/O (M5451 registers)
    a.label("s4_out32")                # R_A0=port, R_A1=val
    a.addi(R_A2, R_A0, 4)
    w = a.uid("s4o32w")
    a.label(w)
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, w)
    a.out32_r0(R_A0, R_A2, R_A1)
    a.nop()
    a.nop()
    a.alu1(0x72800003)                 # FLUSHB
    a.fence()
    a.ret()

    # Uncached 32-bit PCI/VGA MMIO (OHCI BARs)
    a.label("s4_mmio_read32")          # R_A0=phys -> R_V0 (address used directly, like Radeon reads)
    a.ld32_mmio(R_V0, R_A0)
    a.nop()
    a.nop()
    a.ret()

    a.label("s4_mmio_write32")         # R_A0=phys, R_A1=val
    a.mov(R_TMP, R_A0)
    w = a.uid("s4mw")
    a.label(w)
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, w)
    a.st32_vga(R_TMP, R_A1, vga_sel=25)
    a.nop()
    a.nop()
    a.alu1(0x72800003)
    a.fence()
    a.ret()

    # TM5800 hardware PCI config engine (local6[0x0B/0x13/0x1B]); raw #io 0xCF8/0xCFC is not
    # usable from native Stage-2 (docs/TM5800-REAL-SILICON-QUIRKS.md §4.1).  cfg_addr is the
    # normal 0x80000000|bus<<16|dev<<11|fn<<8|reg value; slot 21 is the northbridge special case.
    def emit_sel(r_cfg: int) -> None:
        # R_V1 = selector; clobbers R_V1..R_V4, R_TMP
        a.shri(R_V1, r_cfg, 11)
        a.andi(R_V1, R_V1, 31)
        s21, sel = a.uid("s4p21"), a.uid("s4psel")
        a.cmpi(R_V1, 21)
        a.br_cc(CC_E, s21)
        a.addi(R_V1, R_V1, 11)
        a.br(sel)
        a.label(s21)
        a.addi(R_V1, 63, 11)
        a.label(sel)
        a.addi(R_V2, 63, 1)
        a.sll(R_V3, R_V2, R_V1)
        a.andl(R_V4, r_cfg, 0x7FC)
        a.or_(R_V3, R_V3, R_V4)

    a.label("s4_pci_read32")           # R_A0=cfg -> R_V0
    emit_sel(R_A0)
    a.movl(R_TMP, 0xAF)
    a.st_local6(0x13, R_TMP, commit=False)
    a.st_local6(0x0B, R_V3, commit=False)
    a.ld_local6(R_V0, 0x1B, commit=False)
    a.nop()
    a.nop()
    a.ret()

    a.label("s4_pci_write32")          # R_A0=cfg, R_A1=val
    emit_sel(R_A0)
    a.movl(R_TMP, 0xBF)
    a.st_local6(0x13, R_TMP, commit=False)
    a.st_local6(0x0B, R_V3, commit=False)
    a.st_local6(0x1B, R_A1, commit=True)
    a.fence()
    a.ret()

    # Append 8 uppercase hex digits of R_A0 to the SCC-A status text (diagnostic helper).
    a.label("s4_status_hex32")
    a.push_lr(R_LR)
    a.push(R_M5)
    a.push(R_M4)
    a.mov(R_M5, R_A0)
    a.movl(R_M4, 8)
    a.label("s4sh_lp")
    a.shri(R_A0, R_M5, 28)
    a.cmpi(R_A0, 10)
    a.br_cc(CC_B, "s4sh_dig")
    a.addi(R_A0, R_A0, 0x37)           # 'A' - 10
    a.br("s4sh_emit")
    a.label("s4sh_dig")
    a.addi(R_A0, R_A0, 0x30)
    a.label("s4sh_emit")
    a.call("scc_status_byte")
    a.shli(R_M5, R_M5, 4)
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "s4sh_lp")
    a.pop(R_M4)
    a.pop(R_M5)
    a.pop_lr_ret()

    # Bounded busy-wait: R_A0 = microseconds.  Uses the 64-bit TM5800 TSC; clobbers V*, A*, TMP*
    # and saves the M registers it uses (so it is safe from any S4 phase).
    a.label("s4_delay_us")
    a.push_lr(R_LR)
    for r in (R_M0, R_M1, R_M2, R_M3, R_M4):
        a.push(r)
    a.movl(R_A1, 860)                  # 860.05 MHz -> 860 cycles/us (conservative)
    a.addi(R_A2, 63, 0)                # unsigned multiply
    a.call("hw_mul64")                 # R_V0 = target cycles (fits 32 bits for our delays)
    a.mov(R_M0, R_V0)
    # start = tear-free TSC
    a.rdcsr1_tsc_hi(R_M3)
    a.rdcsr1_tsc_lo(R_M2)
    a.rdcsr1_tsc_hi(R_M4)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_S, "s4d_start_ok")
    a.mov(R_M3, R_M4)
    a.label("s4d_start_ok")
    a.label("s4d_loop")
    a.rdcsr1_tsc_hi(R_V1)
    a.rdcsr1_tsc_lo(R_V0)
    a.rdcsr1_tsc_hi(R_V2)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_S, "s4d_now_ok")
    a.mov(R_V1, R_V2)
    a.label("s4d_now_ok")
    # elapsed = now - start (64-bit)
    a.cmp(R_V0, R_M2)
    nb = a.uid("s4dnb")
    a.br_cc(CC_AE, nb)
    a.addi(R_V1, R_V1, -1)
    a.label(nb)
    a.sub(R_V3, R_V0, R_M2)
    a.sub(R_V1, R_V1, R_M3)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "s4d_done")
    a.cmp(R_V3, R_M0)
    a.br_cc(CC_B, "s4d_loop")
    a.label("s4d_done")
    for r in (R_M4, R_M3, R_M2, R_M1, R_M0):
        a.pop(r)
    a.pop_lr_ret()


def _emit_kbc(a) -> None:
    # bounded wait for i8042 input buffer empty -> R_V0 = 1
    a.label("s4_kbc_wait_ibf")
    a.push_lr(R_LR)
    a.push(R_M5)
    a.movl(R_M5, 200)
    a.label("s4kw_lp")
    a.movl(R_A0, KBC_CMD)
    a.call("s4_in8")
    a.testi(R_V0, 2)
    a.br_cc(CC_E, "s4kw_ok")
    a.movl(R_A0, 1000)                 # 1 ms
    a.call("s4_delay_us")
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "s4kw_lp")
    a.addi(R_V0, 63, 0)
    a.br("s4kw_done")
    a.label("s4kw_ok")
    a.addi(R_V0, 63, 1)
    a.label("s4kw_done")
    a.pop(R_M5)
    a.pop_lr_ret()

    a.label("s4_kbc_cmd")              # R_A0 = command byte
    a.push_lr(R_LR)
    a.push(R_M5)
    a.mov(R_M5, R_A0)
    a.call("s4_kbc_wait_ibf")
    a.movl(R_A0, KBC_CMD)
    a.mov(R_A1, R_M5)
    a.call("s4_out8")
    a.pop(R_M5)
    a.pop_lr_ret()

    a.label("s4_kbc_data")             # R_A0 = data byte
    a.push_lr(R_LR)
    a.push(R_M5)
    a.mov(R_M5, R_A0)
    a.call("s4_kbc_wait_ibf")
    a.movl(R_A0, KBC_DATA)
    a.mov(R_A1, R_M5)
    a.call("s4_out8")
    a.pop(R_M5)
    a.pop_lr_ret()

    # bounded read: R_A0 = milliseconds -> R_V0 = byte (0..255) or 0x100 on timeout.
    a.label("s4_kbc_read_ms")
    a.push_lr(R_LR)
    a.push(R_M5)
    a.mov(R_M5, R_A0)
    a.shli(R_V1, R_M5, 3)
    a.shli(R_V2, R_M5, 1)
    a.add(R_M5, R_V1, R_V2)            # ms * 10
    a.label("s4kr_lp")
    a.movl(R_A0, KBC_CMD)
    a.call("s4_in8")
    a.testi(R_V0, 1)
    a.br_cc(CC_NE, "s4kr_got")
    a.movl(R_A0, 100)                  # 100 us
    a.call("s4_delay_us")
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "s4kr_lp")
    a.movl(R_V0, 0x100)
    a.br("s4kr_done")
    a.label("s4kr_got")
    a.movl(R_A0, KBC_DATA)
    a.call("s4_in8")
    a.label("s4kr_done")
    a.pop(R_M5)
    a.pop_lr_ret()

    # bounded drain: wait 20 ms then discard up to 64 pending bytes.
    a.label("s4_kbc_drain")
    a.push_lr(R_LR)
    a.push(R_M5)
    a.movl(R_A0, 20000)
    a.call("s4_delay_us")
    a.movl(R_M5, 64)
    a.label("s4kd_lp")
    a.movl(R_A0, KBC_CMD)
    a.call("s4_in8")
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "s4kd_done")
    a.movl(R_A0, KBC_DATA)
    a.call("s4_in8")
    a.addi(R_M5, R_M5, -1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "s4kd_lp")
    a.label("s4kd_done")
    a.pop(R_M5)
    a.pop_lr_ret()

    # Quiet the stick (F5) and keyboard (FF) as BIOS finds them at power-on; bounded.
    a.label("s4_quiet_kbd_stick")
    a.push_lr(R_LR)
    a.call("s4_kbc_drain")
    a.movl(R_A0, 0xD4)                 # keyboard controller: write to auxiliary device
    a.call("s4_kbc_cmd")
    a.movl(R_A0, 0xF5)                 # pointing stick disable
    a.call("s4_kbc_data")
    a.movl(R_A0, 100)
    a.call("s4_kbc_read_ms")           # bounded ACK wait
    a.call("s4_kbc_drain")
    a.movl(R_A0, 0xFF)                 # keyboard reset
    a.call("s4_kbc_data")
    a.movl(R_A0, 100)
    a.call("s4_kbc_read_ms")
    a.movl(R_A0, 500)
    a.call("s4_kbc_read_ms")
    a.call("s4_kbc_drain")
    a.pop_lr_ret()


def _emit_cmos(a) -> None:
    a.label("s4_cmos_read")            # R_A0=reg -> R_V0=byte
    a.push_lr(R_LR)
    a.push(R_M5)
    a.mov(R_M5, R_A0)
    a.movl(R_A0, CMOS_IDX)
    a.mov(R_A1, R_M5)
    a.call("s4_out8")
    a.movl(R_A0, CMOS_DAT)
    a.call("s4_in8")
    a.pop(R_M5)
    a.pop_lr_ret()

    a.label("s4_cmos_write")           # R_A0=reg, R_A1=val
    a.push_lr(R_LR)
    a.push(R_M5)
    a.push(R_M4)
    a.mov(R_M5, R_A0)
    a.mov(R_M4, R_A1)
    a.movl(R_A0, CMOS_IDX)
    a.mov(R_A1, R_M5)
    a.call("s4_out8")
    a.movl(R_A0, CMOS_DAT)
    a.mov(R_A1, R_M4)
    a.call("s4_out8")
    a.pop(R_M4)
    a.pop(R_M5)
    a.pop_lr_ret()

    # BCD helpers (R_V0 -> R_V0; clobber R_TMP/R_TMP2 only)
    a.label("s4_bcd_decode")
    a.mov(R_TMP, R_V0)
    a.shri(R_V0, R_V0, 4)
    a.shli(R_TMP2, R_V0, 3)
    a.shli(R_V0, R_V0, 1)
    a.add(R_V0, R_V0, R_TMP2)          # tens * 10
    a.andl(R_TMP, R_TMP, 0x0F)
    a.add(R_V0, R_V0, R_TMP)
    a.ret()

    a.label("s4_bcd_encode")
    a.movl(R_TMP2, 0)
    a.label("s4be_lp")
    a.cmpi(R_V0, 10)
    a.br_cc(CC_B, "s4be_done")
    a.addi(R_V0, R_V0, -10)
    a.addi(R_TMP2, R_TMP2, 16)
    a.br("s4be_lp")
    a.label("s4be_done")
    a.or_(R_V0, R_V0, R_TMP2)
    a.ret()


def _emit_rtc_alarm(a) -> None:
    a.label("s4_rtc_set_alarm")        # -> R_V0 = 1 ok / 0 fail
    a.push_lr(R_LR)
    for r in (R_M0, R_M1, R_M2, R_M3, R_M4, R_M5):
        a.push(r)

    # Wait out an RTC update (UIP) — bounded like vaio-agent/drossrst.
    a.movl(R_M0, 1000)
    a.label("s4uip_lp")
    a.movl(R_A0, CMOS_REG_A)
    a.call("s4_cmos_read")
    a.testl(R_V0, RTC_UPDATING)
    a.br_cc(CC_E, "s4uip_ok")
    a.movl(R_A0, 10)
    a.call("s4_delay_us")
    a.addi(R_M0, R_M0, -1)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "s4uip_lp")
    a.br("s4rtc_fail")
    a.label("s4uip_ok")

    # Format/state flags
    a.movl(R_A0, CMOS_REG_B)
    a.call("s4_cmos_read")
    _stv(a, "S4_WORK", R_V0, W_FMT)
    a.andl(R_V1, R_V0, CMOS_BINARY)
    _stv(a, "S4_WORK", R_V1, W_BIN)
    a.andl(R_V2, R_V0, CMOS_HOURS_24)
    _stv(a, "S4_WORK", R_V2, W_H24)

    # Seconds (0x00)
    a.movl(R_A0, CMOS_REG_SEC)
    a.call("s4_cmos_read")
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4secbin")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_decode")
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_SEC)

    # Minutes (0x02)
    a.movl(R_A0, CMOS_REG_MIN)
    a.call("s4_cmos_read")
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4minbin")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_decode")
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_MIN)

    # Hours (0x04), handling binary/BCD and 12/24-hour formats
    a.movl(R_A0, CMOS_REG_HOUR)
    a.call("s4_cmos_read")
    _ldv(a, R_V1, "S4_WORK", W_H24)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "s4hr24")
    # 12-hour: save PM bit, decode low 7 bits, map 12 -> 0, add PM
    a.andl(R_V3, R_V0, CMOS_PM)
    a.andl(R_V0, R_V0, 0x7F)
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4hr12bin")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_decode")
    a.label(s)
    s = a.uid("s4hr12not12")
    a.cmpi(R_V0, 12)
    a.br_cc(CC_NE, s)
    a.addi(R_V0, 63, 0)
    a.label(s)
    a.cmpi(R_V3, 0)
    s = a.uid("s4hr12nopm")
    a.br_cc(CC_E, s)
    a.addi(R_V0, R_V0, 12)
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_HR)
    a.br("s4hr_done")
    a.label("s4hr24")
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4hr24bin")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_decode")
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_HR)
    a.label("s4hr_done")

    # Current day-of-month (bits 0-5)
    a.movl(R_A0, CMOS_REG_DAY)
    a.call("s4_cmos_read")
    a.andl(R_V0, R_V0, CMOS_DAY_ALARM_MASK)
    _stv(a, "S4_WORK", R_V0, W_DAY)

    # Alarm time = now + WAKE_SECONDS; handle midnight rollover by day alarm 0 (any day).
    _ldv(a, R_V0, "S4_WORK", W_SEC)
    a.addi(R_V0, R_V0, WAKE_SECONDS)
    _ldv(a, R_V1, "S4_WORK", W_MIN)
    s = a.uid("s4secok")
    a.cmpi(R_V0, 60)
    a.br_cc(CC_B, s)
    a.addi(R_V0, R_V0, -60)
    a.addi(R_V1, R_V1, 1)
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_ASEC)
    a.addi(R_V2, R_V1, 0)
    _ldv(a, R_V2, "S4_WORK", W_HR)
    s = a.uid("s4minok")
    a.cmpi(R_V1, 60)
    a.br_cc(CC_B, s)
    a.addi(R_V1, R_V1, -60)
    a.addi(R_V2, R_V2, 1)
    a.label(s)
    _stv(a, "S4_WORK", R_V1, W_AMIN)
    s = a.uid("s4hrok")
    a.cmpi(R_V2, 24)
    a.br_cc(CC_B, s)
    a.addi(R_V2, R_V2, -24)
    _stvi(a, "S4_WORK", 1, idx=W_ROLL)
    a.br("s4hr_stored")
    a.label(s)
    _stvi(a, "S4_WORK", 0, idx=W_ROLL)
    a.label("s4hr_stored")
    _stv(a, "S4_WORK", R_V2, W_AHR)

    # Encode seconds/minutes back in the clock's format
    _ldv(a, R_V0, "S4_WORK", W_ASEC)
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4asb")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_encode")
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_SOUT)

    _ldv(a, R_V0, "S4_WORK", W_AMIN)
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4amb")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_encode")
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_MOUT)

    # Hour alarm: 12-hour format needs PM bit and 1..12 encoding.
    _ldv(a, R_V0, "S4_WORK", W_AHR)
    _ldv(a, R_V1, "S4_WORK", W_H24)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "s4ah24")
    _stvi(a, "S4_WORK", 0, idx=W_PM)    # PM flag for 12-hour encoding
    a.cmpi(R_V0, 12)
    s = a.uid("s4ah12nopm")
    a.br_cc(CC_B, s)
    a.addi(R_V0, R_V0, -12)
    _stvi(a, "S4_WORK", 0x80, idx=W_PM)
    a.label(s)
    s = a.uid("s4ah12nz")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, s)
    a.addi(R_V0, 63, 12)
    a.label(s)
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4ah12bin")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_encode")
    a.label(s)
    _ldv(a, R_V1, "S4_WORK", W_PM)
    a.or_(R_V0, R_V0, R_V1)
    _stv(a, "S4_WORK", R_V0, W_HOUT)
    a.br("s4ah_done")
    a.label("s4ah24")
    _ldv(a, R_V1, "S4_WORK", W_BIN)
    a.cmpi(R_V1, 0)
    s = a.uid("s4ah24bin")
    a.br_cc(CC_NE, s)
    a.call("s4_bcd_encode")
    a.label(s)
    _stv(a, "S4_WORK", R_V0, W_HOUT)
    a.label("s4ah_done")

    # Day-of-month alarm: today, or 0 (any day) when the alarm passed midnight.
    _ldv(a, R_V0, "S4_WORK", W_ROLL)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "s4day_zero")
    _ldv(a, R_V0, "S4_WORK", W_DAY)
    a.br("s4day_store")
    a.label("s4day_zero")
    a.addi(R_V0, 63, 0)
    a.label("s4day_store")
    _stv(a, "S4_WORK", R_V0, W_DAY_OUT)

    # Program alarm bytes, day alarm (preserve bits 7-6), clear flags, enable alarm.
    a.movl(R_A0, CMOS_REG_SEC_ALARM)
    _ldv(a, R_A1, "S4_WORK", W_SOUT)
    a.call("s4_cmos_write")
    a.movl(R_A0, CMOS_REG_MIN_ALARM)
    _ldv(a, R_A1, "S4_WORK", W_MOUT)
    a.call("s4_cmos_write")
    a.movl(R_A0, CMOS_REG_HOUR_ALARM)
    _ldv(a, R_A1, "S4_WORK", W_HOUT)
    a.call("s4_cmos_write")

    a.movl(R_A0, CMOS_REG_DAY_ALARM)
    a.call("s4_cmos_read")
    a.andl(R_V0, R_V0, ~CMOS_DAY_ALARM_MASK & 0xFF)
    _ldv(a, R_V1, "S4_WORK", W_DAY_OUT)
    a.or_(R_V0, R_V0, R_V1)
    _stv(a, "S4_WORK", R_V0, W_DAY_EXPECT)
    a.mov(R_A1, R_V0)
    a.movl(R_A0, CMOS_REG_DAY_ALARM)
    a.call("s4_cmos_write")

    a.movl(R_A0, CMOS_REG_C)           # clear pending flags
    a.call("s4_cmos_read")

    _ldv(a, R_V0, "S4_WORK", W_FMT)
    a.ori(R_V0, R_V0, CMOS_ALARM_ON)
    _stv(a, "S4_WORK", R_V0, W_FMTB_EXPECT)
    a.mov(R_A1, R_V0)
    a.movl(R_A0, CMOS_REG_B)
    a.call("s4_cmos_write")

    # Readback validation of every programmed alarm field and ALARM_ON.
    a.movl(R_A0, CMOS_REG_B)
    a.call("s4_cmos_read")
    a.testl(R_V0, CMOS_ALARM_ON)
    a.br_cc(CC_E, "s4rtc_fail")

    a.movl(R_A0, CMOS_REG_DAY_ALARM)
    a.call("s4_cmos_read")
    a.andl(R_V0, R_V0, CMOS_DAY_ALARM_MASK)
    _ldv(a, R_V1, "S4_WORK", W_DAY_OUT)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "s4rtc_fail")

    for reg, field in ((CMOS_REG_HOUR_ALARM, W_HOUT), (CMOS_REG_MIN_ALARM, W_MOUT),
                       (CMOS_REG_SEC_ALARM, W_SOUT)):
        a.movl(R_A0, reg)
        a.call("s4_cmos_read")
        _ldv(a, R_V1, "S4_WORK", field)
        a.cmp(R_V0, R_V1)
        a.br_cc(CC_NE, "s4rtc_fail")

    a.addi(R_V0, 63, 1)
    a.br("s4rtc_ret")
    a.label("s4rtc_fail")
    a.addi(R_V0, 63, 0)
    a.label("s4rtc_ret")
    for r in (R_M5, R_M4, R_M3, R_M2, R_M1, R_M0):
        a.pop(r)
    a.pop_lr_ret()


def _emit_pm1_pmu(a) -> None:
    # PM1 control port selection, wake status clear, RTC_EVENT enable + readback.
    a.label("s4_pm1_select_wake")      # -> R_V0 = 1 ok / 0 fail
    a.push_lr(R_LR)
    for r in (R_M0, R_M1):
        a.push(r)

    a.movl(R_A0, PM1_CNT_REAL)
    a.call("s4_in16")
    a.mov(R_M0, R_V0)
    a.cmpl(R_M0, 0xFFFF)
    a.br_cc(CC_E, "s4pm_tryfadt")
    a.testl(R_M0, 1)
    a.br_cc(CC_E, "s4pm_tryfadt")
    a.movl(R_M1, PM1_CNT_REAL)
    a.br("s4pm_chosen")
    a.label("s4pm_tryfadt")
    a.movl(R_A0, PM1_CNT_FADT)
    a.call("s4_in16")
    a.mov(R_M0, R_V0)
    a.cmpl(R_M0, 0xFFFF)
    a.br_cc(CC_E, "s4pm_fail")
    a.testl(R_M0, 1)
    a.br_cc(CC_E, "s4pm_fail")
    a.movl(R_M1, PM1_CNT_FADT)
    a.label("s4pm_chosen")
    _stv(a, "S4_WORK", R_M1, W_PM1_PORT)
    _stv(a, "S4_WORK", R_M0, W_PM1_CNT)

    # Clear RTC wake status (write 1 to clear), enable RTC_EVENT, read back.
    a.movl(R_A0, PM1_STS)
    a.movl(R_A1, PM1_WAKE_STATUS | PM1_RTC_EVENT)
    a.call("s4_out16")
    a.movl(R_A0, PM1_EN)
    a.call("s4_in16")
    a.orl(R_V0, R_V0, PM1_RTC_EVENT)
    a.movl(R_A0, PM1_EN)
    a.mov(R_A1, R_V0)
    a.call("s4_out16")
    a.movl(R_A0, PM1_EN)
    a.call("s4_in16")
    a.testl(R_V0, PM1_RTC_EVENT)
    a.br_cc(CC_E, "s4pm_fail")
    a.addi(R_V0, 63, 1)
    a.br("s4pm_ret")
    a.label("s4pm_fail")
    a.addi(R_V0, 63, 0)
    a.label("s4pm_ret")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # Sony S4 PMU prep via real PCI config (local6 engine) and readback verification.
    a.label("s4_pmu_s4_prep")          # -> R_V0 = 1 ok / 0 fail
    a.push_lr(R_LR)
    for r in (R_M0, R_M1):
        a.push(r)
    a.movl(R_A0, PMU_BDF)
    a.call("s4_pci_read32")
    a.cmpl(R_V0, PMU_ID)
    a.br_cc(CC_NE, "s4pmu_fail")

    # GP14 &= ~0x03<<16 (cuts external USB1 VBUS, DSDT USB1.PWRF)
    a.movl(R_A0, PMU_GP14_REG)
    a.call("s4_pci_read32")
    a.andl(R_V0, R_V0, 0xFFFCFFFF)
    a.mov(R_M0, R_V0)
    a.movl(R_A0, PMU_GP14_REG)
    a.mov(R_A1, R_M0)
    a.call("s4_pci_write32")
    a.movl(R_A0, PMU_GP14_REG)
    a.call("s4_pci_read32")
    a.testl(R_V0, 0x00030000)
    a.br_cc(CC_NE, "s4pmu_fail")

    # reg 0xBF (byte 3 of dword 0xBC) |= 0x80; reg 0x83 (byte 3 of 0x80) |= 0x0B
    for reg, bits in ((PMU_S4_BC_REG, 0x80000000), (PMU_S4_80_REG, 0x0B000000)):
        a.movl(R_A0, reg)
        a.call("s4_pci_read32")
        a.orl(R_V0, R_V0, bits)
        a.mov(R_M0, R_V0)
        a.movl(R_A0, reg)
        a.mov(R_A1, R_M0)
        a.call("s4_pci_write32")
        a.movl(R_A0, reg)
        a.call("s4_pci_read32")
        a.testl(R_V0, bits)
        a.br_cc(CC_E, "s4pmu_fail")

    a.addi(R_V0, 63, 1)
    a.br("s4pmu_ret")
    a.label("s4pmu_fail")
    a.addi(R_V0, 63, 0)
    a.label("s4pmu_ret")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # Bounded H8S/2149 EC S4 handshake (same commands as the proven Stage-2 S4 path).
    a.label("s4_ec_notify")
    a.push_lr(R_LR)
    a.call("s4_kbc_drain")
    a.movl(R_A0, 0xB1)                 # pause KBC scanning (do not resume)
    a.call("s4_kbc_cmd")
    a.movl(R_A0, 1000)
    a.call("s4_delay_us")
    a.call("s4_kbc_drain")
    a.movl(R_A0, 0xBE)                 # Sony vendor EC command
    a.call("s4_kbc_cmd")
    a.movl(R_A0, 1000)
    a.call("s4_delay_us")
    a.movl(R_A0, 0x90)
    a.call("s4_kbc_data")
    a.movl(R_A0, 1000)
    a.call("s4_delay_us")
    a.movl(R_A0, 0x04)
    a.call("s4_kbc_data")
    a.movl(R_A0, 500)                  # bounded EC completion byte wait
    a.call("s4_kbc_read_ms")
    a.movl(R_A0, 50000)
    a.call("s4_delay_us")
    a.pop_lr_ret()

    a.label("s4_pm1_enter")            # write SLP_TYP=4, then SLP_EN
    a.push_lr(R_LR)
    for r in (R_M0, R_M1):
        a.push(r)
    _ldv(a, R_M0, "S4_WORK", W_PM1_PORT)
    _ldv(a, R_M1, "S4_WORK", W_PM1_CNT)
    a.andl(R_M1, R_M1, ~(PM1_SLEEP_TYPE_MASK | PM1_SLEEP_ENABLE) & 0xFFFF)
    a.mov(R_A0, R_M0)
    a.orl(R_A1, R_M1, PM1_S4_TYPE << PM1_SLEEP_TYPE_SHIFT)
    a.call("s4_out16")
    a.mov(R_A0, R_M0)
    a.orl(R_A1, R_M1, (PM1_S4_TYPE << PM1_SLEEP_TYPE_SHIFT) | PM1_SLEEP_ENABLE)
    a.call("s4_out16")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # Emergency fallback only: if S4 did not power off, arm ALi M7101 watchdog for 3 s and
    # report emergency (never normal completion).
    a.label("s4_pmu_arm_watchdog")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.movl(R_A0, PMU_WDT_REG)
    a.call("s4_pci_read32")
    a.andl(R_V0, R_V0, ~(WDT_RESET_ENABLE | 0xFF) & 0xFFFFFFFF)
    a.orl(R_V0, R_V0, WDT_RESET_ENABLE | WDT_SECONDS_MODE | WDT_EMERGENCY_SECONDS)
    a.mov(R_M0, R_V0)
    a.movl(R_A0, PMU_WDT_REG)
    a.mov(R_A1, R_M0)
    a.call("s4_pci_write32")
    a.pop(R_M0)
    a.pop_lr_ret()


def _emit_ohci_audio(a) -> None:
    def chk_fail(code: int, v1=None, v2=None, v2_imm=None) -> None:
        # Record compact per-check diagnostics in S4_WORK; caller branches to _fail.
        _stvi(a, "S4_WORK", code, idx=W_OHCI_CHK)
        if v1 is not None:
            _stv(a, "S4_WORK", v1, idx=W_OHCI_V1)
        if v2 is not None:
            _stv(a, "S4_WORK", v2, idx=W_OHCI_V2)
        elif v2_imm is not None:
            _stvi(a, "S4_WORK", v2_imm, idx=W_OHCI_V2)

    # Stop one OHCI controller: R_A0 = validated BAR0 -> R_V0 = 1 verified / 0 failed.
    # Mirrors usb_controller_stop (vaio_usb_hid.h) plus root-hub power-off and HCR, with
    # readback proof after HCR (HCR may leave HCFS=SUSPEND and MIE set on OHCI).
    a.label("s4_ohci_stop")
    a.push_lr(R_LR)
    for r in (R_M0, R_M1, R_M2):
        a.push(r)
    a.mov(R_M0, R_A0)

    # Interrupts off and clear pending status before touching the lists.
    for off, val in ((0x14, 0xFFFFFFFF), (0x0C, 0xFFFFFFFF), (0x10, 0)):
        a.addi(R_A0, R_M0, off)
        if val == 0:
            a.addi(R_A1, 63, 0)
        else:
            a.movl(R_A1, val)
        a.call("s4_mmio_write32")
    # Root hub: ClearGlobalPower / ClearPortPower for up to three ports.
    a.addi(R_A0, R_M0, 0x50)
    a.addi(R_A1, 63, 1)
    a.call("s4_mmio_write32")
    for off in (0x54, 0x58, 0x5C):
        a.addi(R_A0, R_M0, off)
        a.movl(R_A1, 0x200)
        a.call("s4_mmio_write32")
    a.movl(R_A0, 50000)
    a.call("s4_delay_us")

    # HCFS=USBRESET plus list/IE/IR clears, preserving only RWC bit 9.
    a.addi(R_A0, R_M0, 0x04)
    a.call("s4_mmio_read32")
    a.andl(R_V0, R_V0, 0x200)
    a.mov(R_M1, R_V0)
    a.addi(R_A0, R_M0, 0x04)
    a.mov(R_A1, R_M1)
    a.call("s4_mmio_write32")
    # HostControllerReset (HcCommandStatus bit 0), bounded wait for self-clear.
    a.addi(R_A0, R_M0, 0x08)
    a.addi(R_A1, 63, 1)
    a.call("s4_mmio_write32")
    a.movl(R_M2, 200)                   # 200 ms ceiling (HCR completes in ~10 us)
    a.label("s4ohs_wh")
    a.addi(R_A0, R_M0, 0x08)
    a.call("s4_mmio_read32")
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "s4ohs_hcr_ok")
    a.movl(R_A0, 1000)
    a.call("s4_delay_us")
    a.addi(R_M2, R_M2, -1)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "s4ohs_wh")
    # Timeout: reload final HcCommandStatus for the diagnostic and fail.
    a.addi(R_A0, R_M0, 0x08)
    a.call("s4_mmio_read32")
    chk_fail(5, R_V0, v2_imm=0)
    a.br("s4ohs_fail")
    a.label("s4ohs_hcr_ok")
    a.movl(R_A0, 3000)
    a.call("s4_delay_us")

    # HCR may reset HcInterruptEnable to MIE=1 and HcControl to SUSPEND; disable interrupts
    # and re-assert HCFS=USBRESET (RWC only) after HCR, then verify.
    a.addi(R_A0, R_M0, 0x14)
    a.movl(R_A1, 0xFFFFFFFF)
    a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x10)
    a.addi(R_A1, 63, 0)
    a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x04)
    a.mov(R_A1, R_M1)
    a.call("s4_mmio_write32")
    a.movl(R_A0, 3000)
    a.call("s4_delay_us")
    a.addi(R_A0, R_M0, 0x04)
    a.call("s4_mmio_read32")
    a.andl(R_V1, R_V0, 0x5FF)
    a.cmpi(R_V1, 0)
    hc_ok = a.uid("s4ohs_hcok")
    a.br_cc(CC_E, hc_ok)
    chk_fail(9, R_V0, R_M1)
    a.br("s4ohs_fail")
    a.label(hc_ok)

    # No HCCA / list head / periodic schedule DMA: zero and verify each readback.
    for off in (0x18, 0x20, 0x28, 0x40):
        a.addi(R_A0, R_M0, off)
        a.addi(R_A1, 63, 0)
        a.call("s4_mmio_write32")
    for off in (0x18, 0x20, 0x28, 0x40):
        a.addi(R_A0, R_M0, off)
        a.call("s4_mmio_read32")
        ok = a.uid("s4ohs_dmaok")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_E, ok)
        chk_fail(6, R_V0, v2_imm=off)
        a.br("s4ohs_fail")
        a.label(ok)
    # Clear interrupt status once more and verify MIE is off in HcInterruptEnable.
    a.addi(R_A0, R_M0, 0x0C)
    a.movl(R_A1, 0xFFFFFFFF)
    a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x14)
    a.movl(R_A1, 0xFFFFFFFF)
    a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x10)
    a.addi(R_A1, 63, 0)
    a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x10)
    a.call("s4_mmio_read32")
    a.testl(R_V0, 0x80000000)
    mie_ok = a.uid("s4ohs_mieok")
    a.br_cc(CC_E, mie_ok)
    chk_fail(7, R_V0, v2_imm=0)
    a.br("s4ohs_fail")
    a.label(mie_ok)
    a.addi(R_V0, 63, 1)
    a.br("s4ohs_ret")
    a.label("s4ohs_fail")
    a.addi(R_V0, 63, 0)
    a.label("s4ohs_ret")
    for r in (R_M2, R_M1, R_M0):
        a.pop(r)
    a.pop_lr_ret()

    # Print the per-controller OHCI diagnostic recorded in S4_WORK (failure or fallback).
    a.label("s4_ohci_diag")
    a.push_lr(R_LR)
    _status_text(a, "OHCI R1=")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_REV_BUS)
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, " R2=")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_REV_ALT)
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, " A=")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_ADDR)
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, "\nOHCI ")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_BDF)
    _status_text(a, "OHCI BDF=")
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_BAR)
    _status_text(a, " BAR=")
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, "\nCHK=")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_CHK)
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, " V1=")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_V1)
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, " V2=")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_V2)
    a.mov(R_A0, R_V0)
    a.call("s4_status_hex32")
    _status_text(a, "\n")
    a.pop_lr_ret()

    # Hard fallback when the full OHCI reset/verification fails: issue control-reset,
    # root-hub power-off and DMA-pointer cleanup, then require independently verified
    # PCI BUS_MASTER=0 and interrupt proof (HcInterruptEnable.MIE clear OR PCI command
    # Interrupt Disable bit10 readback set).  Returns R_V0=1 if that proof holds.
    a.label("s4_ohci_fallback")
    a.push_lr(R_LR)
    for r in (R_M0, R_M1, R_M2, R_M3):
        a.push(r)
    a.mov(R_M0, R_A0)
    for off, val in ((0x14, 0xFFFFFFFF), (0x0C, 0xFFFFFFFF), (0x10, 0)):
        a.addi(R_A0, R_M0, off)
        if val == 0:
            a.addi(R_A1, 63, 0)
        else:
            a.movl(R_A1, val)
        a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x04)
    a.call("s4_mmio_read32")
    a.andl(R_V0, R_V0, 0x200)
    a.mov(R_M1, R_V0)
    a.addi(R_A0, R_M0, 0x04)
    a.mov(R_A1, R_M1)
    a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x50)
    a.addi(R_A1, 63, 1)
    a.call("s4_mmio_write32")
    for off in (0x54, 0x58, 0x5C):
        a.addi(R_A0, R_M0, off)
        a.movl(R_A1, 0x200)
        a.call("s4_mmio_write32")
    a.movl(R_A0, 3000)
    a.call("s4_delay_us")
    for off in (0x18, 0x20, 0x28, 0x40):
        a.addi(R_A0, R_M0, off)
        a.addi(R_A1, 63, 0)
        a.call("s4_mmio_write32")
    a.addi(R_A0, R_M0, 0x10)
    a.call("s4_mmio_read32")
    a.mov(R_M2, R_V0)                  # HcInterruptEnable readback
    # Set PCI command Interrupt Disable (bit10) and clear BUS_MASTER (bit2), verify.
    _ldv(a, R_V0, "S4_WORK", W_OHCI_BDF)
    a.ori(R_A0, R_V0, 4)
    a.call("s4_pci_read32")
    a.andl(R_V0, R_V0, ~0x00000004 & 0xFFFFFFFF)
    a.orl(R_V0, R_V0, 0x00000400)
    a.mov(R_M3, R_V0)
    _ldv(a, R_V0, "S4_WORK", W_OHCI_BDF)
    a.ori(R_A0, R_V0, 4)
    a.mov(R_A1, R_M3)
    a.call("s4_pci_write32")
    _ldv(a, R_V0, "S4_WORK", W_OHCI_BDF)
    a.ori(R_A0, R_V0, 4)
    a.call("s4_pci_read32")
    a.testl(R_V0, 0x00000004)
    a.br_cc(CC_NE, "ohfb_fail")
    a.mov(R_V1, R_M2)
    irq_ok = a.uid("ohfb_irqok")
    a.testl(R_V1, 0x80000000)
    a.br_cc(CC_E, irq_ok)
    a.testl(R_V0, 0x00000400)
    a.br_cc(CC_NE, irq_ok)
    a.label("ohfb_fail")
    chk_fail(10, R_M2, R_V0)
    a.addi(R_V0, 63, 0)
    a.br("ohfb_ret")
    a.label(irq_ok)
    a.addi(R_V0, 63, 1)
    a.label("ohfb_ret")
    for r in (R_M3, R_M2, R_M1, R_M0):
        a.pop(r)
    a.pop_lr_ret()

    # Read each OHCI BAR0 from PCI config, validate the controller ID/BAR, attempt the
    # verified stop twice, then the hard fallback proof; clear/verify PCI BUS_MASTER.
    a.label("s4_ohci_quiesce")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    for bdf in OHCI_BDFS:
        _stvi(a, "S4_WORK", bdf, idx=W_OHCI_BDF)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_BAR)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_CHK)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_V1)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_V2)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_ADDR)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_REV_BUS)
        _stvi(a, "S4_WORK", 0, idx=W_OHCI_REV_ALT)
        a.movl(R_A0, bdf)
        a.call("s4_pci_read32")
        a.cmpl(R_V0, OHCI_ID)
        id_ok = a.uid("oh_idok")
        a.br_cc(CC_E, id_ok)
        chk_fail(1, R_V0, v2_imm=OHCI_ID)
        a.br("s4oh_fail")
        a.label(id_ok)
        a.movl(R_A0, bdf | 0x10)
        a.call("s4_pci_read32")
        _stv(a, "S4_WORK", R_V0, idx=W_OHCI_BAR)
        a.testi(R_V0, 1)               # memory BAR (not I/O)
        mem_ok = a.uid("oh_memok")
        a.br_cc(CC_E, mem_ok)
        chk_fail(2, R_V0, v2_imm=0)
        a.br("s4oh_fail")
        a.label(mem_ok)
        a.andl(R_V0, R_V0, 0xFFFFFFF0)
        nz = a.uid("oh_nz")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, nz)
        chk_fail(3, R_V0, v2_imm=0)
        a.br("s4oh_fail")
        a.label(nz)
        notfff = a.uid("oh_notfff")
        a.cmpl(R_V0, 0xFFFFFFF0)
        a.br_cc(CC_NE, notfff)
        chk_fail(3, R_V0, v2_imm=0)
        a.br("s4oh_fail")
        a.label(notfff)
        a.mov(R_M0, R_V0)
        # Probe HcRevision (offset 0) before any register writes.  Standard OHCI 1.0/1.1
        # reports 0x10/0x11.  If the raw config BAR value does not read as OHCI at all,
        # try the CPU-window translation BAR-0xA8000000 (raw BAR is the PCI bus address;
        # CPU PA 0x40000000..0x402FFFFF maps to bus 0xE8000000..0xE82FFFFF).  Only a probe
        # returning 0x10/0x11 is accepted; anything else aborts with CHK=4.
        a.mov(R_A0, R_M0)
        a.call("s4_mmio_read32")
        _stv(a, "S4_WORK", R_V0, idx=W_OHCI_REV_BUS)
        bus_ok = a.uid("oh_busok")
        a.cmpi(R_V0, 0x10)
        a.br_cc(CC_E, bus_ok)
        a.cmpi(R_V0, 0x11)
        a.br_cc(CC_E, bus_ok)
        probe_fail = a.uid("oh_prfail")
        a.cmpl(R_M0, 0xA8000000)
        a.br_cc(CC_BE, probe_fail)
        a.cmpl(R_M0, 0xF0000000)
        a.br_cc(CC_AE, probe_fail)
        a.addl(R_M1, R_M0, (-0xA8000000) & 0xFFFFFFFF)
        a.mov(R_A0, R_M1)
        a.call("s4_mmio_read32")
        _stv(a, "S4_WORK", R_V0, idx=W_OHCI_REV_ALT)
        alt_ok = a.uid("oh_altok")
        a.cmpi(R_V0, 0x10)
        a.br_cc(CC_E, alt_ok)
        a.cmpi(R_V0, 0x11)
        a.br_cc(CC_E, alt_ok)
        a.label(probe_fail)
        _stvi(a, "S4_WORK", 4, idx=W_OHCI_CHK)
        _ldv(a, R_V1, "S4_WORK", W_OHCI_REV_BUS)
        _ldv(a, R_V2, "S4_WORK", W_OHCI_REV_ALT)
        _stv(a, "S4_WORK", R_V1, idx=W_OHCI_V1)
        _stv(a, "S4_WORK", R_V2, idx=W_OHCI_V2)
        a.br("s4oh_fail")
        a.label(bus_ok)
        _stv(a, "S4_WORK", R_M0, idx=W_OHCI_ADDR)
        probed = a.uid("oh_probed")
        a.br(probed)
        a.label(alt_ok)
        _stv(a, "S4_WORK", R_M1, idx=W_OHCI_ADDR)
        a.mov(R_M0, R_M1)
        a.label(probed)
        a.mov(R_A0, R_M0)
        a.call("s4_ohci_stop")
        stop_ok = a.uid("oh_stopok")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, stop_ok)
        a.movl(R_A0, 5000)
        a.call("s4_delay_us")
        a.mov(R_A0, R_M0)
        a.call("s4_ohci_stop")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, stop_ok)
        # Full stop failed twice: require the hard busmaster+interrupt fallback proof.
        a.mov(R_A0, R_M0)
        a.call("s4_ohci_fallback")
        fb_ok = a.uid("oh_fbok")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, fb_ok)
        a.br("s4oh_fail")
        a.label(fb_ok)
        a.call("s4_ohci_diag")
        _status_text(a, "S4:usb-fallback\n")
        _stvi(a, "S4_STATUS", S4_ST_CLEAN_DEGRADED)
        a.label(stop_ok)
        # Clear and verify PCI command BUS_MASTER (bit 2), preserving other command bits.
        a.movl(R_A0, bdf | 0x04)
        a.call("s4_pci_read32")
        a.andl(R_V0, R_V0, ~0x00000004 & 0xFFFFFFFF)
        a.mov(R_M1, R_V0)
        a.movl(R_A0, bdf | 0x04)
        a.mov(R_A1, R_M1)
        a.call("s4_pci_write32")
        a.movl(R_A0, bdf | 0x04)
        a.call("s4_pci_read32")
        a.testl(R_V0, 0x00000004)
        bm_ok = a.uid("oh_bmok")
        a.br_cc(CC_E, bm_ok)
        chk_fail(8, R_V0, v2_imm=0)
        a.br("s4oh_fail")
        a.label(bm_ok)
    a.addi(R_V0, 63, 1)
    a.br("s4oh_ret")
    a.label("s4oh_fail")
    a.call("s4_ohci_diag")
    a.addi(R_V0, 63, 0)
    a.label("s4oh_ret")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # Stop ALi M5451 AC'97 audio DMA and interrupts (I/O BAR0 read from PCI config), clear
    # and verify PCI BUS_MASTER.  A truly absent function (ID 0xFFFFFFFF) is skipped; an
    # unexpected ID or an invalid I/O BAR is a quiesce failure (R_V0 = 0).
    a.label("s4_audio_stop")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.movl(R_A0, AUDIO_BDF)
    a.call("s4_pci_read32")
    a.cmpl(R_V0, 0xFFFFFFFF)
    a.br_cc(CC_E, "s4aud_ok")
    a.cmpl(R_V0, AUDIO_ID)
    a.br_cc(CC_NE, "s4aud_fail")
    a.movl(R_A0, AUDIO_BDF | 0x10)
    a.call("s4_pci_read32")
    a.testi(R_V0, 1)                   # I/O BAR
    a.br_cc(CC_E, "s4aud_fail")
    a.andl(R_V0, R_V0, 0xFFFFFFFC)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4aud_fail")
    a.cmpl(R_V0, 0x10000)              # 16-bit I/O port range
    a.br_cc(CC_AE, "s4aud_fail")
    a.mov(R_M1, R_V0)

    for off, val in ((0x84, 0xFFFFFFFF), (0xA4, 0), (0x98, 0xFFFFFFFF), (0xB0, 0x00008C00)):
        a.mov(R_A0, R_M1)
        a.movl(R_A2, off)
        a.add(R_A0, R_A0, R_A2)
        if val == 0:
            a.addi(R_A1, 63, 0)
        else:
            a.movl(R_A1, val)
        a.call("s4_out32")

    # Clear and verify PCI command BUS_MASTER (bit 2), preserving other command bits.
    a.movl(R_A0, AUDIO_BDF | 0x04)
    a.call("s4_pci_read32")
    a.andl(R_V0, R_V0, ~0x00000004 & 0xFFFFFFFF)
    a.mov(R_M0, R_V0)
    a.movl(R_A0, AUDIO_BDF | 0x04)
    a.mov(R_A1, R_M0)
    a.call("s4_pci_write32")
    a.movl(R_A0, AUDIO_BDF | 0x04)
    a.call("s4_pci_read32")
    a.testl(R_V0, 0x00000004)
    a.br_cc(CC_NE, "s4aud_fail")
    a.label("s4aud_ok")
    a.addi(R_V0, 63, 1)
    a.br("s4aud_ret")
    a.label("s4aud_fail")
    a.addi(R_V0, 63, 0)
    a.label("s4aud_ret")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()


def _emit_flow(a, deadline_s: int) -> None:
    def status_text(text: str) -> None:
        # scc_status_byte is provided by the IO half (stubbed in sys-only builds).
        for ch in text:
            a.addi(R_A0, 63, ord(ch))
            a.call("scc_status_byte")

    # Force HUD + SCC-A status redraw while S4 runs outside platform_poll (start/abort/emergency).
    a.label("s4_redraw")
    a.push_lr(R_LR)
    a.call("plat_now")
    a.call("hud_force_draw")
    a.pop_lr_ret()

    a.label("s4_init")
    _stvi(a, "S4_STATE", S4_S_IDLE)
    _stvi(a, "S4_STATUS", S4_ST_IDLE)
    _stvi(a, "S4_SER_IDX", 0)
    for i, ch in enumerate(SERIAL_SHUTDOWN_CMD):
        _stvi(a, "S4_SER", ch, idx=i)
    if deadline_s and deadline_s > 0:
        # Capture the start once; deadlines are modular elapsed intervals from here, so a
        # carry through the 32-bit TSC>>20 boundary (~60.6 days after TSC zero) is harmless.
        _deadline_now(a, R_V1, R_TMP, R_TMP2)
        _stv(a, "S4_TSC_START", R_V1)
        remaining = deadline_ticks(deadline_s)
        grace_end = remaining + deadline_ticks(S4_GRACE_SECONDS)
        assert 0 < remaining < grace_end < (1 << 32)
        _stvi(a, "S4_DEADLINE", remaining)
        _stvi(a, "S4_GRACE", grace_end)
    else:
        _stvi(a, "S4_TSC_START", 0)
        _stvi(a, "S4_DEADLINE", 0)
        _stvi(a, "S4_GRACE", 0)
    a.ret()

    # Called from platform_poll every poll; only scratch V/A/TMP registers are clobbered.
    a.label("s4_poll")
    a.push_lr(R_LR)
    _ldv(a, R_V0, "S4_DEADLINE")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4p_ret")
    _ldv(a, R_V0, "S4_STATE")
    a.cmpi(R_V0, S4_S_REQ)
    a.br_cc(CC_E, "s4p_req")
    a.cmpi(R_V0, S4_S_IDLE)
    a.br_cc(CC_NE, "s4p_ret")
    _deadline_now(a, R_V1, R_TMP, R_TMP2)
    _ldv(a, R_V2, "S4_TSC_START")
    a.sub(R_V1, R_V1, R_V2)            # unsigned modular elapsed since s4_init
    _ldv(a, R_V0, "S4_DEADLINE")
    a.cmp(R_V1, R_V0)
    a.br_cc(CC_B, "s4p_ret")           # elapsed < remaining
    _stvi(a, "S4_STATE", S4_S_REQ)
    _stvi(a, "S4_STATUS", S4_ST_DEADLINE_REQ)
    _stvi(a, "S4_SER_IDX", 0)
    status_text("S4:deadline\n")
    a.br("s4p_inject")
    a.label("s4p_req")
    _deadline_now(a, R_V1, R_TMP, R_TMP2)
    _ldv(a, R_V2, "S4_TSC_START")
    a.sub(R_V1, R_V1, R_V2)
    _ldv(a, R_V0, "S4_GRACE")
    a.cmp(R_V1, R_V0)
    a.br_cc(CC_B, "s4p_inject")
    # Grace expired: mark the deadline failure and leave the machine powered.  No automatic
    # S4 is forced; the watchdog is the emergency bound, but a later clean VIA2 is accepted
    # by s4_guest_shutdown as a late clean S4 (still flush-verified).
    _stvi(a, "S4_STATE", S4_S_FAILED)
    _stvi(a, "S4_STATUS", S4_ST_TIMEOUT)
    status_text("S4:timeout\n")
    a.call("s4_redraw")
    a.br("s4p_ret")
    a.label("s4p_inject")
    _ldv(a, R_V0, "S4_SER_IDX")
    a.cmpi(R_V0, SERIAL_CMD_LEN)
    a.br_cc(CC_AE, "s4p_ret")
    a.movl(R_TMP2, A("S4_SER"))
    a.shladd(R_TMP, R_V0, R_TMP2, 2)
    a.ld32_cms(R_A0, R_TMP)
    a.call("scc_a_inject")             # R_V0 = 1 if the ESCC RX register was free
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4p_ret")
    _ldv(a, R_V0, "S4_SER_IDX")
    a.addi(R_V0, R_V0, 1)
    _stv(a, "S4_SER_IDX", R_V0)
    a.label("s4p_ret")
    a.pop_lr_ret()

    # pp_shutdown branch on VAIO builds: clean guest VIA2 power-off.
    a.label("s4_guest_shutdown")
    _ldv(a, R_V0, "S4_STATE")
    a.cmpi(R_V0, S4_S_FAILED)
    a.br_cc(CC_E, "s4_clean_late")
    a.cmpi(R_V0, S4_S_REQ)
    a.br_cc(CC_E, "s4_clean_deadline")
    _stvi(a, "S4_STATUS", S4_ST_CLEAN)
    status_text("S4:clean\n")
    a.br("s4_execute")
    a.label("s4_clean_deadline")
    _stvi(a, "S4_STATUS", S4_ST_CLEAN_DEADLINE)
    status_text("S4:clean-deadline\n")
    a.br("s4_execute")
    a.label("s4_clean_late")
    _stvi(a, "S4_STATUS", S4_ST_CLEAN_LATE)
    status_text("S4:clean-late\n")
    a.br("s4_execute")

    def progress(text: str) -> None:
        status_text(text)
        a.call("s4_redraw")

    a.label("s4_execute")
    a.movl(R_SP, STAGE2_STACK_TOP)
    _stvi(a, "S4_STATE", S4_S_RUNNING)
    a.call("s4_redraw")                # show S4:clean* before any long quiesce step
    # 1. ESP/ATA quiesce + flush + deassert emulated IRQs.  A failed flush proof aborts
    #    before any poweroff decision.
    a.call("io_quiesce")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4_abort_flush")
    progress("S4:q\n")
    # 2. Host USB OHCI DMA/IRQs (BAR0 from config) and AC'97 audio DMA/IRQs.
    a.call("s4_ohci_quiesce")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4_abort_ohci")
    a.call("s4_audio_stop")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4_abort_audio")
    progress("S4:usb\n")
    # 3. Quiet keyboard/stick.
    a.call("s4_quiet_kbd_stick")
    # 4. RTC alarm + day-of-month, verified by readback.
    a.call("s4_rtc_set_alarm")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4_abort_rtc")
    progress("S4:rtc\n")
    # 5. ACPI/PM1 port selection, RTC wake event enable, readback.
    a.call("s4_pm1_select_wake")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4_abort_pm1")
    progress("S4:pm1\n")
    # 6. Sony PMU S4 prep (GP14 VBUS cut + S4 bits) and H8S EC handshake.
    a.call("s4_pmu_s4_prep")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "s4_abort_pmu")
    progress("S4:pmu\n")
    a.movl(R_A0, 50000)
    a.call("s4_delay_us")
    a.call("s4_ec_notify")
    progress("S4:ec\n")
    # 7. Enter S4; if the machine does not switch off in 3 s, arm the 3 s emergency watchdog.
    # S4_STATUS stays CLEAN / CLEAN_DEADLINE through a successful poweroff, and is overwritten
    # with EMERGENCY only if the machine is still running after the S4 write.
    a.call("s4_pm1_enter")
    a.movl(R_A0, 3000000)
    a.call("s4_delay_us")
    a.call("s4_pmu_arm_watchdog")
    _stvi(a, "S4_STATUS", S4_ST_EMERGENCY)
    progress("S4:emergency\n")
    a.br("s4_spin")

    for label, code, text in (
        ("s4_abort_flush", S4_ST_ABORT_FLUSH, "S4:abort-flush\n"),
        ("s4_abort_ohci", S4_ST_ABORT_OHCI, "S4:abort-ohci\n"),
        ("s4_abort_audio", S4_ST_ABORT_AUDIO, "S4:abort-audio\n"),
        ("s4_abort_rtc", S4_ST_ABORT_RTC, "S4:abort-rtc\n"),
        ("s4_abort_pm1", S4_ST_ABORT_PM1, "S4:abort-pm1\n"),
        ("s4_abort_pmu", S4_ST_ABORT_PMU, "S4:abort-pmu\n"),
    ):
        a.label(label)
        _stvi(a, "S4_STATUS", code)
        progress(text)
        a.br("s4_spin")
    a.label("s4_spin")
    a.br("s4_spin", commit=True)


def emit_quadra_s4(a, *, deadline_s: int = 0) -> None:
    """Emit the VAIO Quadra shutdown/restart plumbing labels (see module docstring)."""
    _emit_low_io(a)
    _emit_kbc(a)
    _emit_cmos(a)
    _emit_rtc_alarm(a)
    _emit_pm1_pmu(a)
    _emit_ohci_audio(a)
    _emit_flow(a, deadline_s)
