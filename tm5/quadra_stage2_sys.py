#!/usr/bin/env python3
"""Native (Stage-2, TM5800) Macintosh Quadra 800 platform -- the "SYS" half.

`emit_quadra_sys(a)` emits every SYS-owned label of the contract in `quadra_stage2_common.py`:

  phys_r8/16/32, phys_w8/16/32, phys_map_page     guest physical bus (q800.c memory map)
  platform_init, platform_poll                    68040 core platform hooks
  plat_now, glue_set_irq, via2_set_in             services used by the IO half

and the devices behind them: GLUE (q800-glue.c), VIA1 + VIA2 (mos6522.c + mac_via.c: T1/T2,
IFR/IER/PCR edge logic, RTC/PRAM bit-bang, ADB transceiver + keyboard + mouse + autopoll,
60.15 Hz CA1 / 1 Hz CA2, the timer-calibration hack, VIA2 NuBus/SCSI/ASC inputs), djMEMC,
IOSB, machine ID, the SONIC MAC-address PROM, ramio, ROM (+ alias), VRAM and all decode-level
bus errors.  Behavioral spec: the Python model `quadra.py` (`Q800VIA1`, `Q800VIA2`, `MOS6522`,
`ADBBus`, `ADBKeyboard`, `ADBMouse`, `Glue`, `DJMEMC`, `IOSB`, `QuadraBus._region`).

Register use
============
  r20 R_RAM  = Q_GUEST_RAM_PA, r21 R_ROM = Q_GUEST_ROM_PA, r22 QR_SHARED = Q_SHARED
  r23 QR_SPARE0 = guest RAM size in bytes (RAM fast-path bound in phys_* / phys_map_page)
All SYS labels follow the core's platform contract (clobber r0, R_V*, R_TMP*, R_A*, R_LR only).
Internally, device paths save R_T0..R_T5/R_M0..R_M5/R_F0..R_F3 once at entry (`_ctx_save`) and
the internal routines then use: R_M1 = VIA state block, R_M0 = 6522 timer block, R_F0/R_F1 =
"now" (ns) of the current access, R_F2/R_F3 = `current_time` argument of the timer updates;
everything else (R_T*, R_M2..R_M5, R_V*, R_A*) is scratch.

Clock (`plat_now`, 64-bit ns)
=============================
Deterministic (QCFG_F_TSC_CLOCK clear): now = bias + icount * ns_per_insn with
icount = retired instructions (R_RET_LO, widened to 64 bits) - vector-2 exceptions
(OFF4_ACCESS_FAULTS).  Like QEMU -icount (and `quadra_core.Clock`), the instruction being
executed is already counted (the core bumps R_RET_LO before executing it), access faults give
their instruction back, and `bias` advances when a STOPped CPU warps to the next deadline.
TSC mode: now = (TSC - TSC0) * 64e9 / tsc_hz (TSC >> 6 in 8.24 fixed point).

Deadlines: SYS keeps a 7-entry timer table (VIA1 T1/T2, VIA2 T1/T2, 60 Hz, 1 Hz, ADB autopoll).
`platform_poll` fires every SYS timer with expire <= now, calls `io_poll`, and then sets the
core's poll countdown R_TICK to the number of instructions until the earliest SYS/IO deadline
(`io_next_deadline`), the instruction budget or the next trace checkpoint (capped by the
configured poll interval).  Any timer (re)arm or GLUE level change during an instruction sets
R_TICK = 1, so timers and interrupt-level changes are acted on at the next instruction boundary
exactly like the Python model run with batch=1 (QEMU one-insn-per-tb).  A STOPped CPU wakes on
any pending GLUE level (m68k_cpu_has_work); in deterministic mode an idle STOP warps the clock.

Extension config (optional, SYS-only; at QSYS_ADDR = 0x00010080, magic "QSYS")
==========================================================================
  +0x00 magic, +0x04 rtc_unix (RTC = rtc_unix + now at clock 0; default 0x5C000000),
  +0x08 trace_every (print "Q:CK" checkpoints every N retired instructions, 0 = off),
  +0x0C dump_addr / +0x10 dump_len (guest RAM window printed by the core's final report),
  +0x14 MAC address bytes 0..3 (big-endian), +0x18 bytes 4..5 (in bits 31..16).

Deliberate simplifications / known differences (vs. quadra.py)
============================================================
* DIVx-by-zero (vector 5), CHK (vector 6) and trace (vector 9) are counted by the deterministic
  clock (the Python model gives them back like QEMU); only vector-2 faults are uncounted.
* Same-instant SYS timers fire in table order, not in QEMU (expire, arm-sequence) order (all
  such callbacks only set independent IFR bits, so the result is identical).
* GLUE has no NMI release timer (neither has quadra.py).  The ADB keyboard queue is 128
  entries like QEMU; PS/2 keys beyond that are dropped.
* VRAM pages are direct-mapped read/write (IO scans for changes); slow-path VRAM writes call
  `vram_written` (A0 = VRAM offset, A1 = value, A2 = size) and set SH_DIRTY_VRAM.
* ramio pages above installed RAM are not direct-mapped (reads 0 / writes ignored in phys_*).
"""

from __future__ import annotations

import struct
import sys

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE
from m68k040_stage2 import OFF4_ACCESS_FAULTS, OFF4_DUMP_ADDR, OFF4_DUMP_LEN, OFF4_EARLY, OFF4_POLL_EVERY
from m68k_stage2_bus import (
    CFG_FLAG_QUIET_COM1,
    HW_TSC_TICKS_PER_PS2,
    MAC_CONFIG_GUEST_ADDR,
    OFF_A0,
    OFF_CFG_FLAGS,
    OFF_D0,
    OFF_HALTED,
    OFF_MAX_INSNS,
    PS2_SET1_TO_MAC_RAW,
    R_A0,
    R_A1,
    R_A2,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_LR,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_PC,
    R_RET_LO,
    R_SP,
    R_SR,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TICK,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
)
from quadra_stage2_crash import KIND_SWITCH, emit_deadline_init, emit_deadline_poll, emit_stop_hook
from quadra_stage2_common import (
    GLUE_IN_ASC,
    GLUE_IN_SONIC,
    GLUE_IN_VIA1,
    GLUE_IN_VIA2,
    pram_addr32,
    QCFG_ADDR,
    QCFG_F_COM1_TRACE,
    QCFG_F_PS2,
    QCFG_F_TSC_CLOCK,
    QCFG_MAGIC,
    QCFG_OFF,
    QR_RAM,
    QR_ROM,
    QR_SHARED,
    QR_SPARE0,
    Q_GUEST_RAM_MAX,
    Q_GUEST_RAM_PA,
    Q_GUEST_ROM_PA,
    Q_GUEST_VRAM_PA,
    Q_SHARED,
    Q_SYS_STATE,
    SH_CFG_FLAGS,
    SH_DIRTY_VRAM,
    SH_GLUE_IPR,
    SH_NOW_HI,
    SH_NOW_LO,
    SH_POLLS,
    SH_VIA2_IN,
)
from quadra_stage2_usb import USB_FIELDS, emit_usb, emit_usb_init
from rv32_stage2_cms import CC_G, CC_GE, CC_L, CC_LE

R_QRAMSZ = QR_SPARE0           # r23 = guest RAM size

# ---------------------------------------------------------------------------
# Optional SYS extension config block (after the 64-byte QCFG)
# ---------------------------------------------------------------------------
QSYS_ADDR = 0x00010080
QSYS_MAGIC = 0x51535953        # "QSYS"
QSYS_DEFAULT_RTC = 0x5C000000  # 2018-11-28 (any fixed date; Python default is host time)
DEFAULT_MAC = b"\x08\x00\x07\x12\x34\x56"


def build_quadra_sys_config(*, rtc_unix: int = QSYS_DEFAULT_RTC, trace_every: int = 0,
                            dump_addr: int = 0, dump_len: int = 0, mac: bytes = DEFAULT_MAC) -> bytes:
    """Pack the 64-byte optional SYS extension block placed at QSYS_ADDR (0x00010080)."""
    assert len(mac) == 6
    return struct.pack("<16I", QSYS_MAGIC, rtc_unix & 0xFFFFFFFF, trace_every, dump_addr, dump_len,
                       int.from_bytes(mac[:4], "big"), int.from_bytes(mac[4:], "big") << 16,
                       *([0] * 9))


# ---------------------------------------------------------------------------
# Python-model constants
# ---------------------------------------------------------------------------
VIA_NUM, VIA_DEN = 306, 390625            # 783360 / 1e9 reduced
P60_NS = 16625800                         # VIA_60HZ_TIMER_PERIOD_NS
RTC_OFFSET = 2082844800
NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000
ADB_RATE_MS = 20
INF = 0xFFFFFFFF                          # disarmed timer: expire = 0xFFFFFFFF:FFFFFFFF
INT64_MAX_HI = 0x7FFFFFFF

# Timer ids (global SYS timer table)
TID_V1T1, TID_V1T2, TID_V2T1, TID_V2T2, TID_60HZ, TID_1HZ, TID_ADB = range(7)
N_TIMERS = 7

# VIA (6522) state block layout (byte offsets, all < 128 so `addi` reaches them)
VA, VB, VDIRA, VDIRB, VSR, VACR, VPCR, VIFR, VIER, VLAST, VGLUE, VID = (4 * i for i in range(12))
VT0, VT1 = 0x30, 0x4C                     # 6522 timer blocks (28 bytes each)
TL, TCV, TLDL, TLDH, TNIL, TNIH, TTID = (4 * i for i in range(7))
VIA_BLOCK = 0x80

# 6522 IFR bits
CA2_INT, CA1_INT, SR_INT, CB2_INT, CB1_INT, T2_INT, T1_INT = (1 << i for i in range(7))

# RTC registers (mac_via.c)
REG_TEST, REG_WPROTECT, REG_PRAM_ADDR, REG_PRAM_ADDR_LAST = 4, 5, 6, 25
REG_PRAM_SECT, REG_PRAM_SECT_LAST, REG_INVALID, REG_EMPTY = 26, 33, 34, 0xFF


def _build_layout() -> dict[str, int]:
    fields = [
        ("FLAGS", 1), ("NS", 1), ("NS_SHIFT", 1), ("RET_LAST", 1), ("RET_HI", 1), ("BIAS", 2),
        ("NOW", 2), ("TSC0", 2), ("TSC_F", 1), ("GLUE_IPR", 1), ("GLUE_AUX", 1), ("GLUE_LVL", 1),
        ("TRACE_EVERY", 1), ("TRACE_NEXT", 1), ("RTC_OFF", 1), ("POLLS", 1), ("SHUTDOWN", 1),
        ("TIMERS", 2 * N_TIMERS), ("VIA1", VIA_BLOCK // 4), ("VIA2", VIA_BLOCK // 4),
        # VIA1 RTC
        ("LAST_B", 1), ("RTC_DOUT", 1), ("RTC_DOUT_CNT", 1), ("RTC_DIN", 1), ("RTC_DIN_CNT", 1),
        ("RTC_CMD", 1), ("RTC_ALT", 1), ("RTC_WP", 1), ("THACK", 1),
        # VIA1 ADB transceiver
        ("ADB_DIN", 16), ("ADB_DOUT", 16), ("DIN_SIZE", 1), ("DIN_IDX", 1), ("DOUT_IDX", 1),
        ("AP_CMD", 1),
        # ADB bus
        ("BUS_STATUS", 1), ("BUS_PENDING", 1), ("POLL_IDX", 1), ("AP_EN", 1), ("AP_BLK", 1),
        ("AP_MASK", 1), ("REQ_OUT", 2), ("POLL_OUT", 4),
        # keyboard / mouse
        ("KBD_HANDLER", 1), ("KBD_ADDR", 1), ("KBD_RPTR", 1), ("KBD_WPTR", 1), ("KBD_COUNT", 1),
        ("KBD_BUF", 128), ("MS_HANDLER", 1), ("MS_ADDR", 1), ("MS_BTN", 1), ("MS_LBTN", 1),
        ("MS_DX", 1), ("MS_DY", 1),
        # PS/2
        ("PS2_E0", 1), ("PS2_IDX", 1), ("PS2_B0", 1), ("PS2_B1", 1), ("KMAP", 32),
        # misc chips
        ("PRAM", 256), ("PROM", 8), ("DJMEMC", 14), ("IOSB", 7), ("SCRATCH", 8),
        # PS/2 poll pacing (TSC mode) + diagnostic counters shown by the HUD (quadra_stage2_hud)
        ("PS2_TSC_LAST", 1), ("HUD_PS2P", 1), ("HUD_OBF", 1), ("HUD_KBD", 1), ("HUD_AUX", 1),
        ("HUD_PKT", 1), ("HUD_RAW", 1), ("HUD_KT", 1), ("HUD_KTD", 1), ("HUD_MT", 1),
        ("HUD_MTD", 1), ("HUD_APF", 1),
        # programmer's switch: bit 0 Ctrl held, bit 1 Alt held; level 7 wanted
        ("KBD_CHORD", 1), ("NMI_REQ", 1),
        *USB_FIELDS,
    ]
    out: dict[str, int] = {}
    off = 0
    for name, n in fields:
        if name in ("VIA1", "VIA2"):
            off = (off + 0x7F) & ~0x7F
        out[name] = off
        off += 4 * n
    out["__size"] = (off + 0xFF) & ~0xFF
    return out


LAYOUT = _build_layout()
SYS_STATE_SIZE = LAYOUT["__size"]
assert SYS_STATE_SIZE <= 0x20000


def A(name: str, idx: int = 0) -> int:
    """Absolute CMS address of SYS variable `name` (+ word index)."""
    return Q_SYS_STATE + LAYOUT[name] + 4 * idx


VIA1_BASE = A("VIA1")
VIA2_BASE = A("VIA2")

_CTX = [R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5, R_F0, R_F1, R_F2, R_F3]


# ---------------------------------------------------------------------------
# Emission helpers
# ---------------------------------------------------------------------------


def ldv(a, r: int, name: str, idx: int = 0) -> None:
    a.movl(R_TMP, A(name, idx))
    a.ld32_cms(r, R_TMP)


def stv(a, name: str, r: int, idx: int = 0) -> None:
    assert r != R_TMP
    a.movl(R_TMP, A(name, idx))
    a.st32_cms(R_TMP, r)


def stvi(a, name: str, imm: int, idx: int = 0, tmp: int = R_V5) -> None:
    """Store an immediate (clobbers `tmp`)."""
    if -128 <= imm <= 127:
        a.addi(tmp, 63, imm)
    else:
        a.movl(tmp, imm & 0xFFFFFFFF)
    stv(a, name, tmp, idx)


def ldx(a, r: int, name: str, idx_reg: int) -> None:
    assert idx_reg not in (R_TMP, R_TMP2)
    a.movl(R_TMP2, A(name))
    a.shladd(R_TMP, idx_reg, R_TMP2, 2)
    a.ld32_cms(r, R_TMP)


def stx(a, name: str, idx_reg: int, r: int) -> None:
    assert idx_reg not in (R_TMP, R_TMP2) and r not in (R_TMP, R_TMP2)
    a.movl(R_TMP2, A(name))
    a.shladd(R_TMP, idx_reg, R_TMP2, 2)
    a.st32_cms(R_TMP, r)


def ldb(a, r: int, base: int, off: int) -> None:
    a.addi(R_TMP, base, off)
    a.ld32_cms(r, R_TMP)


def stb(a, base: int, off: int, r: int) -> None:
    assert r != R_TMP
    a.addi(R_TMP, base, off)
    a.st32_cms(R_TMP, r)


def ldsh(a, r: int, off: int) -> None:
    a.addi(R_TMP, QR_SHARED, off)
    a.ld32_cms(r, R_TMP)


def stsh(a, off: int, r: int) -> None:
    assert r != R_TMP
    a.addi(R_TMP, QR_SHARED, off)
    a.st32_cms(R_TMP, r)


def inc(a, name: str, r: int = R_V0) -> None:
    """SYS counter `name` += 1 (clobbers `r`, R_TMP)."""
    ldv(a, r, name)
    a.addi(r, r, 1)
    stv(a, name, r)


def li(a, r: int, imm: int) -> None:
    imm &= 0xFFFFFFFF
    if imm < 0x80 or imm >= 0xFFFFFF80:
        a.addi(r, 63, imm - (1 << 32) if imm >= 0x80000000 else imm)
    else:
        a.movl(r, imm)


def set_tick1(a) -> None:
    a.addi(R_TICK, 63, 1)


def add64(a, dlo: int, dhi: int, alo: int, ahi: int, blo: int, bhi: int) -> None:
    """(dlo,dhi) = (alo,ahi) + (blo,bhi). Uses R_TMP2. dhi must differ from blo."""
    assert dhi != blo and R_TMP2 not in (alo, ahi, blo, bhi)
    skip = a.uid("a64")
    a.add(R_TMP2, alo, blo)
    a.add(dhi, ahi, bhi)
    a.cmp(R_TMP2, blo)
    a.br_cc(CC_AE, skip)
    a.addi(dhi, dhi, 1)
    a.label(skip)
    a.mov(dlo, R_TMP2)


def sub64(a, dlo: int, dhi: int, alo: int, ahi: int, blo: int, bhi: int) -> None:
    """(dlo,dhi) = (alo,ahi) - (blo,bhi). Uses R_TMP2. dhi must differ from alo/blo."""
    assert dhi not in (alo, blo) and R_TMP2 not in (alo, ahi, blo, bhi)
    skip = a.uid("s64")
    a.sub(R_TMP2, alo, blo)
    a.sub(dhi, ahi, bhi)
    a.cmp(alo, blo)
    a.br_cc(CC_AE, skip)
    a.addi(dhi, dhi, -1)
    a.label(skip)
    a.mov(dlo, R_TMP2)


def br64_ge(a, alo: int, ahi: int, blo: int, bhi: int, target: str) -> None:
    """Branch to `target` if (alo,ahi) >= (blo,bhi) (unsigned)."""
    no = a.uid("ge64")
    a.cmp(ahi, bhi)
    a.br_cc(CC_A, target)
    a.br_cc(CC_B, no)
    a.cmp(alo, blo)
    a.br_cc(CC_AE, target)
    a.label(no)


def br64_lt(a, alo: int, ahi: int, blo: int, bhi: int, target: str) -> None:
    """Branch to `target` if (alo,ahi) < (blo,bhi) (unsigned)."""
    no = a.uid("lt64")
    a.cmp(ahi, bhi)
    a.br_cc(CC_B, target)
    a.br_cc(CC_A, no)
    a.cmp(alo, blo)
    a.br_cc(CC_B, target)
    a.label(no)


def _ctx_save(a, regs=_CTX) -> None:
    """Push R_LR + `regs` (call-safe: first molecule is not MFLR). Keeps R_V4/V5/A0..A2."""
    n = len(regs) + 1
    a.addi(R_SP, R_SP, -4 * n)
    a.mflr(R_LR)
    allr = [R_LR] + list(regs)
    tmps = [R_V0, R_V1, R_V2, R_V3, R_TMP, R_TMP2]
    for g in range(0, n, len(tmps)):
        grp = allr[g:g + len(tmps)]
        for i, _ in enumerate(grp):
            a.addi(tmps[i], R_SP, 4 * (g + i))
        for i, r in enumerate(grp):
            a.st32_cms(tmps[i], r)


def _ctx_restore_ret(a, regs=_CTX) -> None:
    """Pop what `_ctx_save` pushed and return (keeps R_V0..R_V3)."""
    n = len(regs) + 1
    allr = [R_LR] + list(regs)
    tmps = [R_V4, R_V5, R_A0, R_A1, R_A2, R_TMP]
    for g in range(0, n, len(tmps)):
        grp = allr[g:g + len(tmps)]
        for i, _ in enumerate(grp):
            a.addi(tmps[i], R_SP, 4 * (g + i))
        for i, r in enumerate(grp):
            a.ld32_cms(r, tmps[i])
    a.addi(R_SP, R_SP, 4 * n)
    a.mtlr(R_LR)
    a.ret()


# ===========================================================================
# Arithmetic helpers
# ===========================================================================


def _emit_math(a) -> None:
    # q_muldiv: (T0,T1) = floor((T0,T1) * T2 / T3). 64x32 -> 96-bit / 32 (quotient < 2^64).
    # Clobbers T4, T5, V*, A*.
    a.label("q_muldiv")
    a.push_lr(R_LR)
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T2)
    a.addi(R_A2, 63, 0)
    a.call("hw_mul64")                 # lo * m
    a.mov(R_T4, R_V0)                  # w0
    a.mov(R_T5, R_V1)
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_T2)
    a.addi(R_A2, 63, 0)
    a.call("hw_mul64")                 # hi * m
    a.add(R_V2, R_T5, R_V0)            # w1
    a.cmp(R_V2, R_V0)
    a.br_cc(CC_AE, "qmd_nc")
    a.addi(R_V1, R_V1, 1)
    a.label("qmd_nc")
    a.mov(R_A0, R_V1)                  # w2
    a.mov(R_A1, R_V2)
    a.mov(R_A2, R_T3)
    a.call("udiv64_32")
    a.mov(R_T1, R_V0)                  # quotient hi
    a.mov(R_A0, R_V1)
    a.mov(R_A1, R_T4)
    a.mov(R_A2, R_T3)
    a.call("udiv64_32")
    a.mov(R_T0, R_V0)
    a.pop_lr_ret()

    # q_mod64: V1 = (T2,T3) mod T4 (T4 != 0). Preserves T*. Clobbers V*, A*.
    a.label("q_mod64")
    a.push_lr(R_LR)
    a.addi(R_A0, 63, 0)
    a.mov(R_A1, R_T3)
    a.mov(R_A2, R_T4)
    a.call("udiv64_32")
    a.mov(R_A0, R_V1)
    a.mov(R_A1, R_T2)
    a.mov(R_A2, R_T4)
    a.call("udiv64_32")
    a.pop_lr_ret()

    # q_mul64_32: (V0,V1) = low 64 bits of (A0 lo, A1 hi) * A2. Clobbers V2..V3, A*.
    a.label("q_mul64_32")
    a.push_lr(R_LR)
    a.mov(R_V3, R_A1)
    a.mov(R_A1, R_A2)
    a.mov(R_V2, R_A2)
    a.addi(R_A2, 63, 0)
    a.call("hw_mul64")                 # lo * m -> V0, V1
    a.push(R_V0)
    a.push(R_V1)
    a.mov(R_A0, R_V3)
    a.mov(R_A1, R_V2)
    a.call("hw_mul64")                 # hi * m (low 32 bits used)
    a.mov(R_V2, R_V0)
    a.pop(R_V1)
    a.pop(R_V0)
    a.add(R_V1, R_V1, R_V2)
    a.pop_lr_ret()


# ===========================================================================
# Platform clock
# ===========================================================================


def _emit_clock(a) -> None:
    # plat_now -> V0 = lo, V1 = hi; also SYS NOW and SH_NOW. Clobbers V*, A*, TMP*.
    a.label("plat_now")
    a.push_lr(R_LR)
    ldv(a, R_V2, "FLAGS")
    a.testi(R_V2, QCFG_F_TSC_CLOCK)
    a.br_cc(CC_NE, "pn_tsc")
    ldv(a, R_V2, "RET_LAST")
    ldv(a, R_V3, "RET_HI")
    a.cmp(R_RET_LO, R_V2)
    a.br_cc(CC_AE, "pn_nw")
    a.addi(R_V3, R_V3, 1)
    stv(a, "RET_HI", R_V3)
    a.label("pn_nw")
    stv(a, "RET_LAST", R_RET_LO)
    a.ld_st(R_V4, OFF4_ACCESS_FAULTS)
    a.sub(R_V2, R_RET_LO, R_V4)        # icount lo
    a.cmp(R_RET_LO, R_V4)
    a.br_cc(CC_AE, "pn_nb")
    a.addi(R_V3, R_V3, -1)
    a.label("pn_nb")
    ldv(a, R_V5, "NS_SHIFT")
    a.cmpi(R_V5, 0)
    a.br_cc(CC_L, "pn_mul")
    a.br_cc(CC_E, "pn_bias_v")         # shift 0: (V2,V3) already ns
    a.addi(R_V4, 63, 32)
    a.sub(R_V4, R_V4, R_V5)
    a.srl(R_V0, R_V2, R_V4)            # lo >> (32 - s)
    a.sll(R_V3, R_V3, R_V5)
    a.or_(R_V3, R_V3, R_V0)
    a.sll(R_V2, R_V2, R_V5)
    a.br("pn_bias_v")
    a.label("pn_mul")
    a.mov(R_A0, R_V2)
    a.mov(R_A1, R_V3)
    ldv(a, R_A2, "NS")
    a.call("q_mul64_32")
    a.mov(R_V2, R_V0)
    a.mov(R_V3, R_V1)
    a.label("pn_bias_v")
    ldv(a, R_V4, "BIAS")
    ldv(a, R_V5, "BIAS", 1)
    add64(a, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5)
    a.label("pn_store")
    stv(a, "NOW", R_V0)
    stv(a, "NOW", R_V1, 1)
    stsh(a, SH_NOW_LO, R_V0)
    stsh(a, SH_NOW_HI, R_V1)
    a.pop_lr_ret()

    a.label("pn_tsc")
    a.emit_rd_hw_time(R_V2, R_V3, R_V4)
    ldv(a, R_V4, "TSC0")
    ldv(a, R_V5, "TSC0", 1)
    sub64(a, R_V2, R_V3, R_V2, R_V3, R_V4, R_V5)
    a.push(R_V3)
    a.mov(R_A0, R_V2)
    ldv(a, R_A1, "TSC_F")
    a.addi(R_A2, 63, 0)
    a.call("hw_mul64")                 # p0 = lo * F
    a.mov(R_V4, R_V0)
    a.mov(R_V5, R_V1)
    a.pop(R_A0)
    ldv(a, R_A1, "TSC_F")
    a.addi(R_A2, 63, 0)
    a.call("hw_mul64")                 # p1 = hi * F
    a.add(R_V2, R_V5, R_V0)            # mid
    a.cmp(R_V2, R_V0)
    a.br_cc(CC_AE, "pn_t_nc")
    a.addi(R_V1, R_V1, 1)
    a.label("pn_t_nc")
    a.shri(R_V0, R_V4, 24)
    a.shli(R_V3, R_V2, 8)
    a.or_(R_V0, R_V0, R_V3)
    a.shri(R_V2, R_V2, 24)
    a.shli(R_V1, R_V1, 8)
    a.or_(R_V1, R_V1, R_V2)
    a.br("pn_store")


# ===========================================================================
# Timer table
# ===========================================================================


def _emit_timer_table(a) -> None:
    # timer_mod(V4 = id, V2 = lo, V3 = hi): leaf; forces a poll at the next boundary.
    a.label("timer_mod")
    a.movl(R_V5, A("TIMERS"))
    a.shladd(R_V5, R_V4, R_V5, 3)
    a.st32_cms(R_V5, R_V2)
    a.addi(R_V5, R_V5, 4)
    a.st32_cms(R_V5, R_V3)
    set_tick1(a)
    a.ret()
    # timer_del(V4 = id): leaf
    a.label("timer_del")
    a.movl(R_V5, A("TIMERS"))
    a.shladd(R_V5, R_V4, R_V5, 3)
    a.addi(R_V2, 63, -1)
    a.st32_cms(R_V5, R_V2)
    a.addi(R_V5, R_V5, 4)
    a.st32_cms(R_V5, R_V2)
    a.ret()

    # next_deadline -> V0 = lo, V1 = hi of the earliest SYS timer. Leaf. Clobbers V2..V5.
    a.label("sys_next_deadline")
    a.addi(R_V0, 63, -1)
    a.addi(R_V1, 63, -1)
    a.movl(R_V5, A("TIMERS"))
    for i in range(N_TIMERS):
        nxt = a.uid("snd")
        a.ld32_cms(R_V2, R_V5)
        a.addi(R_V5, R_V5, 4)
        a.ld32_cms(R_V3, R_V5)
        a.addi(R_V5, R_V5, 4)
        a.cmp(R_V3, R_V1)
        a.br_cc(CC_A, nxt)
        tk = a.uid("snd_t")
        a.br_cc(CC_B, tk)
        a.cmp(R_V2, R_V0)
        a.br_cc(CC_AE, nxt)
        a.label(tk)
        a.mov(R_V0, R_V2)
        a.mov(R_V1, R_V3)
        a.label(nxt)
    a.ret()

    # run_sys_timers (F0/F1 = now): fire every timer with expire <= now (rescans after each).
    a.label("run_sys_timers")
    a.push_lr(R_LR)
    a.label("rst_scan")
    a.movl(R_M2, A("TIMERS"))
    a.addi(R_M3, 63, 0)
    a.label("rst_lp")
    a.ld32_cms(R_V2, R_M2)
    a.addi(R_TMP, R_M2, 4)
    a.ld32_cms(R_V3, R_TMP)
    br64_lt(a, R_F0, R_F1, R_V2, R_V3, "rst_next")
    # due: disarm, then dispatch
    a.addi(R_V0, 63, -1)
    a.st32_cms(R_M2, R_V0)
    a.addi(R_TMP, R_M2, 4)
    a.st32_cms(R_TMP, R_V0)
    for tid, lbl in ((TID_V1T1, "cb_v1t1"), (TID_V1T2, "cb_v1t2"), (TID_V2T1, "cb_v2t1"),
                     (TID_V2T2, "cb_v2t2"), (TID_60HZ, "cb_60hz"), (TID_1HZ, "cb_1hz")):
        a.cmpi(R_M3, tid)
        sk = a.uid("rst_d")
        a.br_cc(CC_NE, sk)
        a.call(lbl)
        a.br("rst_scan")
        a.label(sk)
    a.call("cb_adb")
    a.br("rst_scan")
    a.label("rst_next")
    a.addi(R_M2, R_M2, 8)
    a.addi(R_M3, R_M3, 1)
    a.cmpi(R_M3, N_TIMERS)
    a.br_cc(CC_B, "rst_lp")
    a.pop_lr_ret()


# ===========================================================================
# 6522 core (R_M1 = VIA block, R_M0 = timer block, F0/F1 = now)
# ===========================================================================


def _emit_6522(a) -> None:
    # --- tmr_d: (T0,T1) = muldiv64(now - load_time, 783360, 1e9) ---
    a.label("tmr_d")
    a.push_lr(R_LR)
    ldb(a, R_V0, R_M0, TLDL)
    ldb(a, R_V1, R_M0, TLDH)
    sub64(a, R_T0, R_T1, R_F0, R_F1, R_V0, R_V1)
    a.movl(R_T2, VIA_NUM)
    a.movl(R_T3, VIA_DEN)
    a.call("q_muldiv")
    a.pop_lr_ret()

    # --- tmr_cnt1: V0 = timer-1-formula counter for d = (T0,T1); preserves T0,T1; T5 = latch ---
    a.label("tmr_cnt1")
    a.push_lr(R_LR)
    ldb(a, R_T4, R_M0, TCV)
    ldb(a, R_T5, R_M0, TL)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "tc1_big")
    a.addi(R_T2, R_T4, 1)
    a.cmp(R_T0, R_T2)
    a.br_cc(CC_A, "tc1_big")
    a.sub(R_V0, R_T4, R_T0)
    a.andl(R_V0, R_V0, 0xFFFF)
    a.pop_lr_ret()
    a.label("tc1_big")
    a.addi(R_T2, R_T4, 1)              # cv + 1
    a.sub(R_V0, R_T0, R_T2)
    a.mov(R_T3, R_T1)
    a.cmp(R_T0, R_T2)
    a.br_cc(CC_AE, "tc1_nb")
    a.addi(R_T3, R_T3, -1)
    a.label("tc1_nb")
    a.mov(R_T2, R_V0)
    a.addi(R_T4, R_T5, 2)
    a.call("q_mod64")
    a.sub(R_V0, R_T5, R_V1)
    a.andl(R_V0, R_V0, 0xFFFF)
    a.pop_lr_ret()

    # --- tmr_counter(A0 = 0 timer1 formula / 1 timer2 formula) -> V0 (mos6522 get_counter) ---
    a.label("tmr_counter")
    a.push_lr(R_LR)
    a.mov(R_M2, R_A0)
    a.call("tmr_d")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "tcn_t2")
    a.call("tmr_cnt1")
    a.pop_lr_ret()
    a.label("tcn_t2")
    ldb(a, R_V1, R_M0, TCV)
    a.sub(R_V0, R_V1, R_T0)
    a.andl(R_V0, R_V0, 0xFFFF)
    a.pop_lr_ret()

    # --- tmr_next: next_irq_time = get_next_irq_time(ti, current = (F2,F3)) ---
    a.label("tmr_next")
    a.push_lr(R_LR)
    a.call("tmr_d")
    a.call("tmr_cnt1")
    a.movl(R_V1, 0xFFFF)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "tn_n1")
    a.addi(R_V2, R_T5, 1)
    a.br("tn_add")
    a.label("tn_n1")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "tn_n2")
    a.addi(R_V2, R_T5, 2)
    a.br("tn_add")
    a.label("tn_n2")
    a.mov(R_V2, R_V0)
    a.label("tn_add")
    a.add(R_V3, R_T0, R_V2)
    a.cmp(R_V3, R_V2)
    a.br_cc(CC_AE, "tn_nc")
    a.addi(R_T1, R_T1, 1)
    a.label("tn_nc")
    a.mov(R_T0, R_V3)
    a.movl(R_T2, VIA_DEN)
    a.movl(R_T3, VIA_NUM)
    a.call("q_muldiv")
    ldb(a, R_V0, R_M0, TLDL)
    ldb(a, R_V1, R_M0, TLDH)
    add64(a, R_T0, R_T1, R_T0, R_T1, R_V0, R_V1)
    br64_lt(a, R_F2, R_F3, R_T0, R_T1, "tn_ok")
    a.addi(R_T0, R_F2, 1)
    a.mov(R_T1, R_F3)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "tn_ok")
    a.addi(R_T1, R_T1, 1)
    a.label("tn_ok")
    stb(a, R_M0, TNIL, R_T0)
    stb(a, R_M0, TNIH, R_T1)
    a.pop_lr_ret()

    # --- tmr1_update / tmr2_update (R_M0 = timer, F2/F3 = current_time) ---
    for n, bit in ((1, T1_INT), (2, T2_INT)):
        a.label(f"tmr{n}_update")
        a.push_lr(R_LR)
        a.call("tmr_next")
        ldb(a, R_V0, R_M1, VIER)
        a.testi(R_V0, bit)
        a.br_cc(CC_E, f"tu{n}_del")
        if n == 1:
            ldb(a, R_V0, R_M1, VACR)
            a.andl(R_V0, R_V0, 0xC0)
            a.cmpi(R_V0, 0x40)
            a.br_cc(CC_NE, f"tu{n}_del")
        ldb(a, R_V2, R_M0, TNIL)
        ldb(a, R_V3, R_M0, TNIH)
        ldb(a, R_V4, R_M0, TTID)
        a.call("timer_mod")
        a.pop_lr_ret()
        a.label(f"tu{n}_del")
        ldb(a, R_V4, R_M0, TTID)
        a.call("timer_del")
        a.pop_lr_ret()

    # --- set_counter(A0 = value) for timer R_M0 (index A1 = 1 or 2) ---
    a.label("tmr_set_counter")
    stb(a, R_M0, TLDL, R_F0)
    stb(a, R_M0, TLDH, R_F1)
    stb(a, R_M0, TCV, R_A0)
    a.mov(R_F2, R_F0)
    a.mov(R_F3, R_F1)
    a.cmpi(R_A1, 1)
    a.br_cc(CC_E, "tmr1_update")
    a.br("tmr2_update")

    # --- via_update_irq: GLUE input VGLUE = (ifr & ier) != 0 ---
    a.label("via_update_irq")
    ldb(a, R_V0, R_M1, VIFR)
    ldb(a, R_V1, R_M1, VIER)
    a.and_(R_V0, R_V0, R_V1)
    a.addi(R_A1, 63, 0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "vui_0")
    a.addi(R_A1, 63, 1)
    a.label("vui_0")
    ldb(a, R_A0, R_M1, VGLUE)
    a.br("glue_int")

    # --- via_set_irq(A0 = n 0..4, A1 = level): mos6522_set_irq ---
    a.label("via_set_irq")
    a.push_lr(R_LR)
    ldb(a, R_V0, R_M1, VLAST)
    a.srl(R_V1, R_V0, R_A0)
    a.andi(R_V1, R_V1, 1)              # last level
    a.cmpi(R_A0, 2)
    a.br_cc(CC_E, "vsi_go")            # SR: no level filter
    a.cmp(R_A1, R_V1)
    a.br_cc(CC_E, "vsi_ret")
    a.label("vsi_go")
    # positive edge unless (last == 1 and level == 0)
    a.addi(R_V2, 63, 1)                # pe
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "vsi_pe")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "vsi_pe")
    a.addi(R_V2, 63, 0)
    a.label("vsi_pe")
    ldb(a, R_V3, R_M1, VIFR)
    a.mov(R_M2, R_V3)                  # last_ifr
    a.addi(R_V4, 63, 1)
    a.sll(R_V4, R_V4, R_A0)            # 1 << n
    a.cmpi(R_A0, 2)
    a.br_cc(CC_E, "vsi_set")
    # POS-bit of the PCR control field for input n: CA2 0x04, CA1 0x01, CB2 0x40, CB1 0x10
    a.movl(R_V5, 0x10400104)           # bytes [n] = pos-bit mask (n=0..4: 04 01 .. 40 10)
    a.cmpi(R_A0, 4)
    a.br_cc(CC_NE, "vsi_m")
    a.addi(R_V5, 63, 0x10)
    a.br("vsi_m2")
    a.label("vsi_m")
    a.shli(R_TMP2, R_A0, 3)
    a.srl(R_V5, R_V5, R_TMP2)
    a.andl(R_V5, R_V5, 0xFF)
    a.label("vsi_m2")
    ldb(a, R_V0, R_M1, VPCR)
    a.and_(R_V5, R_V5, R_V0)           # pos ctrl bit set?
    a.addi(R_V0, 63, 0)
    a.cmpi(R_V5, 0)
    a.br_cc(CC_E, "vsi_c0")
    a.addi(R_V0, 63, 1)
    a.label("vsi_c0")
    a.cmp(R_V0, R_V2)                  # set iff pe == pos
    a.br_cc(CC_NE, "vsi_lv")
    a.label("vsi_set")
    a.or_(R_V3, R_V3, R_V4)
    stb(a, R_M1, VIFR, R_V3)
    a.label("vsi_lv")
    ldb(a, R_V0, R_M1, VLAST)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "vsi_lclr")
    a.or_(R_V0, R_V0, R_V4)
    a.br("vsi_lst")
    a.label("vsi_lclr")
    a.andn(R_V0, R_V0, R_V4)
    a.label("vsi_lst")
    stb(a, R_M1, VLAST, R_V0)
    a.cmp(R_V3, R_M2)
    a.br_cc(CC_E, "vsi_ret")
    a.call("via_update_irq")
    a.label("vsi_ret")
    a.pop_lr_ret()

    # --- via_ifr_clr(A0 = bits): ifr &= ~bits ---
    a.label("via_ifr_clr")
    ldb(a, R_V0, R_M1, VIFR)
    a.andn(R_V0, R_V0, R_A0)
    stb(a, R_M1, VIFR, R_V0)
    a.ret()
    a.label("via_ifr_set")
    ldb(a, R_V0, R_M1, VIFR)
    a.or_(R_V0, R_V0, R_A0)
    stb(a, R_M1, VIFR, R_V0)
    a.ret()

    # --- via_timers_check: mos6522_read prologue (T1/T2 expired -> update + IFR) ---
    a.label("via_timers_check")
    a.push_lr(R_LR)
    for n, off, bit in ((1, VT0, T1_INT), (2, VT1, T2_INT)):
        sk = a.uid("vtc")
        a.addi(R_M0, R_M1, off)
        ldb(a, R_V2, R_M0, TNIL)
        ldb(a, R_V3, R_M0, TNIH)
        br64_lt(a, R_F0, R_F1, R_V2, R_V3, sk)
        a.mov(R_F2, R_F0)
        a.mov(R_F3, R_F1)
        a.call(f"tmr{n}_update")
        a.addi(R_A0, 63, bit)
        a.call("via_ifr_set")
        a.label(sk)
    a.pop_lr_ret()

    # --- via_read(A0 = reg 0..15) -> V0 (mos6522_read) ---
    a.label("via_read")
    a.push_lr(R_LR)
    a.mov(R_M3, R_A0)
    a.call("via_timers_check")
    a.mov(R_A0, R_M3)
    for reg, lbl in ((0, "vr_b"), (1, "vr_a"), (15, "vr_a"), (2, "vr_dirb"), (3, "vr_dira"),
                     (4, "vr_t1cl"), (5, "vr_t1ch"), (6, "vr_t1ll"), (7, "vr_t1lh"), (8, "vr_t2cl"),
                     (9, "vr_t2ch"), (10, "vr_sr"), (11, "vr_acr"), (12, "vr_pcr"), (13, "vr_ifr")):
        a.cmpi(R_A0, reg)
        a.br_cc(CC_E, lbl)
    # 14: IER
    ldb(a, R_V0, R_M1, VIER)
    a.orl(R_V0, R_V0, 0x80)
    a.pop_lr_ret()

    def ret_with_irq_update(val_reg: int) -> None:
        a.mov(R_M3, val_reg)
        a.call("via_update_irq")
        a.mov(R_V0, R_M3)
        a.pop_lr_ret()

    a.label("vr_b")
    ldb(a, R_M3, R_M1, VB)
    ldb(a, R_V1, R_M1, VPCR)
    a.addi(R_A0, 63, CB1_INT)
    a.testi(R_V1, 0x20)
    a.br_cc(CC_NE, "vr_b1")
    a.addi(R_A0, 63, CB1_INT | CB2_INT)
    a.label("vr_b1")
    a.call("via_ifr_clr")
    ret_with_irq_update(R_M3)

    a.label("vr_a")
    ldb(a, R_M3, R_M1, VA)
    ldb(a, R_V1, R_M1, VPCR)
    a.addi(R_A0, 63, CA1_INT)
    a.testi(R_V1, 0x02)
    a.br_cc(CC_NE, "vr_a1")
    a.addi(R_A0, 63, CA1_INT | CA2_INT)
    a.label("vr_a1")
    a.call("via_ifr_clr")
    ret_with_irq_update(R_M3)

    for lbl, off in (("vr_dirb", VDIRB), ("vr_dira", VDIRA), ("vr_acr", VACR), ("vr_pcr", VPCR)):
        a.label(lbl)
        ldb(a, R_V0, R_M1, off)
        a.pop_lr_ret()

    a.label("vr_t1cl")
    a.addi(R_M0, R_M1, VT0)
    a.addi(R_A0, 63, 0)
    a.call("tmr_counter")
    a.andl(R_M3, R_V0, 0xFF)
    a.addi(R_A0, 63, T1_INT)
    a.call("via_ifr_clr")
    ret_with_irq_update(R_M3)

    a.label("vr_t1ch")
    a.addi(R_M0, R_M1, VT0)
    a.addi(R_A0, 63, 0)
    a.call("tmr_counter")
    a.shri(R_M3, R_V0, 8)
    ret_with_irq_update(R_M3)

    a.label("vr_t1ll")
    ldb(a, R_V0, R_M1, VT0 + TL)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()
    a.label("vr_t1lh")
    ldb(a, R_V0, R_M1, VT0 + TL)
    a.shri(R_V0, R_V0, 8)
    a.andl(R_V0, R_V0, 0xFF)
    a.pop_lr_ret()

    a.label("vr_t2cl")
    a.addi(R_M0, R_M1, VT1)
    a.addi(R_A0, 63, 1)
    a.call("tmr_counter")
    a.andl(R_M3, R_V0, 0xFF)
    a.addi(R_A0, 63, T2_INT)
    a.call("via_ifr_clr")
    ret_with_irq_update(R_M3)

    a.label("vr_t2ch")
    a.addi(R_M0, R_M1, VT1)
    a.addi(R_A0, 63, 1)
    a.call("tmr_counter")
    a.shri(R_V0, R_V0, 8)
    a.pop_lr_ret()

    a.label("vr_sr")
    ldb(a, R_M3, R_M1, VSR)
    a.addi(R_A0, 63, SR_INT)
    a.call("via_ifr_clr")
    ret_with_irq_update(R_M3)

    a.label("vr_ifr")
    ldb(a, R_V0, R_M1, VIFR)
    ldb(a, R_V1, R_M1, VIER)
    a.and_(R_V1, R_V1, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "vr_ifr1")
    a.orl(R_V0, R_V0, 0x80)
    a.label("vr_ifr1")
    a.pop_lr_ret()

    # --- via_write(A0 = reg, A1 = val) (mos6522_write; VID==2 adds the VIA2 power hook) ---
    a.label("via_write")
    a.push_lr(R_LR)
    a.mov(R_M3, R_A1)
    for reg, lbl in ((0, "vw_b"), (1, "vw_a"), (15, "vw_a"), (2, "vw_dirb"), (3, "vw_dira"),
                     (4, "vw_t1l"), (6, "vw_t1l"), (5, "vw_t1ch"), (7, "vw_t1lh"), (8, "vw_t2cl"),
                     (9, "vw_t2ch"), (10, "vw_sr"), (11, "vw_acr"), (12, "vw_pcr"), (13, "vw_ifr")):
        a.cmpi(R_A0, reg)
        a.br_cc(CC_E, lbl)
    # 14: IER
    ldb(a, R_V0, R_M1, VIER)
    a.testl(R_M3, 0x80)
    a.br_cc(CC_E, "vw_ier_clr")
    a.andi(R_V1, R_M3, 0x7F)
    a.or_(R_V0, R_V0, R_V1)
    a.br("vw_ier_st")
    a.label("vw_ier_clr")
    a.andn(R_V0, R_V0, R_M3)
    a.andl(R_V0, R_V0, 0xFF)
    a.label("vw_ier_st")
    stb(a, R_M1, VIER, R_V0)
    a.call("via_update_irq")
    a.mov(R_F2, R_F0)
    a.mov(R_F3, R_F1)
    a.addi(R_M0, R_M1, VT0)
    a.call("tmr1_update")
    a.addi(R_M0, R_M1, VT1)
    a.call("tmr2_update")
    a.pop_lr_ret()

    a.label("vw_b")
    ldb(a, R_V0, R_M1, VB)
    ldb(a, R_V1, R_M1, VDIRB)
    a.andn(R_V0, R_V0, R_V1)
    a.and_(R_V2, R_M3, R_V1)
    a.or_(R_V0, R_V0, R_V2)
    a.andl(R_V0, R_V0, 0xFF)
    stb(a, R_M1, VB, R_V0)
    # VIA2 portB_write: power off request
    ldb(a, R_V3, R_M1, VID)
    a.cmpi(R_V3, 2)
    a.br_cc(CC_NE, "vw_b_np")
    a.testi(R_V1, 0x04)
    a.br_cc(CC_E, "vw_b_np")
    a.testi(R_V0, 0x04)
    a.br_cc(CC_NE, "vw_b_np")
    stvi(a, "SHUTDOWN", 1)
    set_tick1(a)
    a.label("vw_b_np")
    ldb(a, R_V1, R_M1, VPCR)
    a.addi(R_A0, 63, CB1_INT)
    a.testi(R_V1, 0x20)
    a.br_cc(CC_NE, "vw_b1")
    a.addi(R_A0, 63, CB1_INT | CB2_INT)
    a.label("vw_b1")
    a.call("via_ifr_clr")
    a.call("via_update_irq")
    a.pop_lr_ret()

    a.label("vw_a")
    ldb(a, R_V0, R_M1, VA)
    ldb(a, R_V1, R_M1, VDIRA)
    a.andn(R_V0, R_V0, R_V1)
    a.and_(R_V2, R_M3, R_V1)
    a.or_(R_V0, R_V0, R_V2)
    a.andl(R_V0, R_V0, 0xFF)
    stb(a, R_M1, VA, R_V0)
    ldb(a, R_V1, R_M1, VPCR)
    a.addi(R_A0, 63, CA1_INT)
    a.testi(R_V1, 0x02)
    a.br_cc(CC_NE, "vw_a1")
    a.addi(R_A0, 63, CA1_INT | CA2_INT)
    a.label("vw_a1")
    a.call("via_ifr_clr")
    a.call("via_update_irq")
    a.pop_lr_ret()

    for lbl, off in (("vw_dirb", VDIRB), ("vw_dira", VDIRA), ("vw_sr", VSR), ("vw_pcr", VPCR)):
        a.label(lbl)
        a.andl(R_V0, R_M3, 0xFF)
        stb(a, R_M1, off, R_V0)
        a.pop_lr_ret()

    a.label("vw_acr")
    a.andl(R_V0, R_M3, 0xFF)
    stb(a, R_M1, VACR, R_V0)
    a.mov(R_F2, R_F0)
    a.mov(R_F3, R_F1)
    a.addi(R_M0, R_M1, VT0)
    a.call("tmr1_update")
    a.pop_lr_ret()

    a.label("vw_t1l")                  # T1CL / T1LL: latch low
    ldb(a, R_V0, R_M1, VT0 + TL)
    a.andl(R_V0, R_V0, 0xFF00)
    a.or_(R_V0, R_V0, R_M3)
    a.andl(R_V0, R_V0, 0xFFFF)
    stb(a, R_M1, VT0 + TL, R_V0)
    a.mov(R_F2, R_F0)
    a.mov(R_F3, R_F1)
    a.addi(R_M0, R_M1, VT0)
    a.call("tmr1_update")
    a.pop_lr_ret()

    for lbl, toff, bit, setc in (("vw_t1ch", VT0, T1_INT, 1), ("vw_t1lh", VT0, T1_INT, 0),
                                 ("vw_t2ch", VT1, T2_INT, 2)):
        a.label(lbl)
        ldb(a, R_V0, R_M1, toff + TL)
        a.andl(R_V0, R_V0, 0xFF)
        a.shli(R_V1, R_M3, 8)
        a.or_(R_V0, R_V0, R_V1)
        a.andl(R_V0, R_V0, 0xFFFF)
        stb(a, R_M1, toff + TL, R_V0)
        a.mov(R_M4, R_V0)
        a.addi(R_A0, 63, bit)
        a.call("via_ifr_clr")
        a.addi(R_M0, R_M1, toff)
        if setc:
            a.mov(R_A0, R_M4)
            a.addi(R_A1, 63, setc)
            a.call("tmr_set_counter")
        else:
            a.mov(R_F2, R_F0)
            a.mov(R_F3, R_F1)
            a.call("tmr1_update")
        a.pop_lr_ret()

    a.label("vw_t2cl")
    ldb(a, R_V0, R_M1, VT1 + TL)
    a.andl(R_V0, R_V0, 0xFF00)
    a.or_(R_V0, R_V0, R_M3)
    a.andl(R_V0, R_V0, 0xFFFF)
    stb(a, R_M1, VT1 + TL, R_V0)
    a.pop_lr_ret()

    a.label("vw_ifr")
    ldb(a, R_V0, R_M1, VIFR)
    a.andn(R_V0, R_V0, R_M3)
    a.andl(R_V0, R_V0, 0xFF)
    stb(a, R_M1, VIFR, R_V0)
    a.call("via_update_irq")
    a.pop_lr_ret()

    # --- 6522 timer callbacks (from run_sys_timers; F0/F1 = now) ---
    for lbl, base, toff, n, bit in (("cb_v1t1", VIA1_BASE, VT0, 1, T1_INT), ("cb_v1t2", VIA1_BASE, VT1, 2, T2_INT),
                                    ("cb_v2t1", VIA2_BASE, VT0, 1, T1_INT), ("cb_v2t2", VIA2_BASE, VT1, 2, T2_INT)):
        a.label(lbl)
        a.push_lr(R_LR)
        a.movl(R_M1, base)
        a.addi(R_M0, R_M1, toff)
        ldb(a, R_F2, R_M0, TNIL)       # current_time = ti.next_irq_time
        ldb(a, R_F3, R_M0, TNIH)
        a.call(f"tmr{n}_update")
        a.addi(R_A0, 63, bit)
        a.call("via_ifr_set")
        a.call("via_update_irq")
        a.pop_lr_ret()


# ===========================================================================
# GLUE + VIA2 inputs
# ===========================================================================


def _emit_glue(a) -> None:
    # glue_int(A0 = input, A1 = level): q800-glue.c GLUE_set_irq. Preserves M0, M1, F*.
    a.label("glue_int")
    a.push_lr(R_LR)
    ldv(a, R_V0, "GLUE_AUX")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "gi_aux0")
    a.cmpi(R_A0, GLUE_IN_SONIC)
    a.br_cc(CC_NE, "gi_c1")
    a.push(R_M0)
    a.push(R_M1)
    a.movl(R_M1, VIA2_BASE)
    a.addi(R_A0, 63, 0)                # GLUE_IRQ_NUBUS_9 -> via2 nubus irq 0
    a.call("via2_nubus")
    a.br("gi_popret")
    a.label("gi_c1")
    a.cmpi(R_A0, GLUE_IN_ASC)
    a.br_cc(CC_NE, "gi_c2")
    a.push(R_M0)
    a.push(R_M1)
    a.movl(R_M1, VIA2_BASE)
    a.xori(R_A1, R_A1, 1)              # negative edge
    a.addi(R_A0, 63, 4)                # CB1
    a.call("via_set_irq")
    a.label("gi_popret")
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()
    a.label("gi_c2")
    a.movl(R_V1, 0xF63F10)             # classic route nibbles (input -> IPR bit)
    a.br("gi_route")
    a.label("gi_aux0")
    a.movl(R_V1, 0x463215)             # A/UX route
    a.label("gi_route")
    a.shli(R_V2, R_A0, 2)
    a.srl(R_V1, R_V1, R_V2)
    a.andi(R_V1, R_V1, 15)
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V1)
    ldv(a, R_V3, "GLUE_IPR")
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "gi_clr")
    a.or_(R_V3, R_V3, R_V2)
    a.br("gi_st")
    a.label("gi_clr")
    a.andn(R_V3, R_V3, R_V2)
    a.label("gi_st")
    stv(a, "GLUE_IPR", R_V3)
    stsh(a, SH_GLUE_IPR, R_V3)
    a.addi(R_V0, 63, 0)
    for b in range(6, -1, -1):
        a.testi(R_V3, 1 << b)
        a.br_cc(CC_NE, f"gi_l{b + 1}")
    a.br("gi_lvl")
    for b in range(6, -1, -1):
        a.label(f"gi_l{b + 1}")
        a.addi(R_V0, 63, b + 1)
        a.br("gi_lvl")
    a.label("gi_lvl")
    ldv(a, R_V1, "GLUE_LVL")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "gi_ret")
    stv(a, "GLUE_LVL", R_V0)
    set_tick1(a)
    a.label("gi_ret")
    a.pop_lr_ret()

    # via2_nubus(A0 = n, A1 = level) (R_M1 = VIA2): Q800VIA2._nubus_irq_request
    a.label("via2_nubus")
    ldb(a, R_V0, R_M1, VA)
    a.addi(R_V1, 63, 1)
    a.sll(R_V1, R_V1, R_A0)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "v2n_0")
    a.andn(R_V0, R_V0, R_V1)
    a.addi(R_A1, 63, 0)
    a.br("v2n_st")
    a.label("v2n_0")
    a.or_(R_V0, R_V0, R_V1)
    a.addi(R_A1, 63, 1)
    a.label("v2n_st")
    stb(a, R_M1, VA, R_V0)
    a.addi(R_A0, 63, 1)                # CA1 (negative edge)
    a.br("via_set_irq")

    # glue_set_irq(A0, A1): contract entry
    a.label("glue_set_irq")
    _ctx_save(a)
    a.call("glue_int")
    _ctx_restore_ret(a)

    # via2_set_in(A0 = VIA2_IN_*, A1 = device level): contract entry (q800.c wiring)
    a.label("via2_set_in")
    _ctx_save(a)
    ldsh(a, R_V0, SH_VIA2_IN)
    a.addi(R_V1, 63, 1)
    a.sll(R_V1, R_V1, R_A0)
    a.andn(R_V0, R_V0, R_V1)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "v2i_l0")
    a.or_(R_V0, R_V0, R_V1)
    a.label("v2i_l0")
    stsh(a, SH_VIA2_IN, R_V0)
    a.movl(R_M1, VIA2_BASE)
    a.cmpi(R_A0, 3)
    a.br_cc(CC_E, "v2i_vid")
    a.cmpi(R_A0, 4)
    a.br_cc(CC_E, "v2i_n9")
    # 0 SCSI_DATA -> CA2 (inverted), 1 SCSI -> CB2 (inverted), 2 ASC -> CB1 (inverted)
    a.movl(R_V2, 0x00040300)
    a.shli(R_V3, R_A0, 3)
    a.srl(R_V2, R_V2, R_V3)
    a.andi(R_A0, R_V2, 0xF)
    a.xori(R_A1, R_A1, 1)
    a.call("via_set_irq")
    a.br("v2i_ret")
    a.label("v2i_vid")
    a.addi(R_A0, 63, 6)
    a.call("via2_nubus")
    a.br("v2i_ret")
    a.label("v2i_n9")
    a.addi(R_A0, 63, 0)
    a.call("via2_nubus")
    a.label("v2i_ret")
    _ctx_restore_ret(a)


# ===========================================================================
# VIA1: RTC/PRAM, ADB, calibration hack, 60 Hz / 1 Hz
# ===========================================================================


def _emit_adb(a) -> None:
    # ---- devices: kbd_reset / ms_reset (leaf) ----
    a.label("kbd_reset")
    stvi(a, "KBD_HANDLER", 1)
    stvi(a, "KBD_ADDR", 2)
    stvi(a, "KBD_RPTR", 0)
    stvi(a, "KBD_WPTR", 0)
    stvi(a, "KBD_COUNT", 0)
    a.ret()
    a.label("ms_reset")
    stvi(a, "MS_HANDLER", 2)
    stvi(a, "MS_ADDR", 3)
    for n in ("MS_BTN", "MS_LBTN", "MS_DX", "MS_DY"):
        stvi(a, n, 0)
    a.ret()

    # kbd_put(A0 = keycode): ADBKeyboard.put_keycode (leaf)
    a.label("kbd_put")
    ldv(a, R_V0, "KBD_COUNT")
    a.cmpi(R_V0, 127)
    a.br_cc(CC_A, "kp_ret")
    ldv(a, R_V1, "KBD_WPTR")
    a.andl(R_V2, R_A0, 0xFF)
    stx(a, "KBD_BUF", R_V1, R_V2)
    a.addi(R_V1, R_V1, 1)
    a.andi(R_V1, R_V1, 127)
    stv(a, "KBD_WPTR", R_V1)
    a.addi(R_V0, R_V0, 1)
    stv(a, "KBD_COUNT", R_V0)
    a.label("kp_ret")
    a.ret()

    # ---- request(T2 = b0, T3 = b1, T4 = b2, T5 = len) -> V0 olen, REQ_OUT[0..1] (leaf) ----
    def out2(r0: int, r1: int) -> None:
        stv(a, "REQ_OUT", r0, 0)
        stv(a, "REQ_OUT", r1, 1)
        a.addi(R_V0, 63, 2)
        a.ret()

    a.label("kbd_request")
    a.andi(R_V0, R_T2, 0xF)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "kr_1")
    stvi(a, "KBD_RPTR", 0)
    stvi(a, "KBD_WPTR", 0)
    stvi(a, "KBD_COUNT", 0)
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("kr_1")
    a.andi(R_V1, R_T2, 0xC)
    a.andi(R_V2, R_T2, 3)
    a.cmpi(R_V1, 8)
    a.br_cc(CC_NE, "kr_rd")
    a.cmpi(R_V2, 3)
    a.br_cc(CC_NE, "kr_ret0")
    a.cmpl(R_T4, 0xFF)
    a.br_cc(CC_E, "kr_ret0")
    a.andi(R_V3, R_T3, 0xF)
    stv(a, "KBD_ADDR", R_V3)
    a.addi(R_V4, R_T4, -1)
    a.cmpi(R_V4, 2)
    a.br_cc(CC_A, "kr_ret0")
    stv(a, "KBD_HANDLER", R_T4)
    a.label("kr_ret0")
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("kr_rd")
    a.cmpi(R_V1, 0xC)
    a.br_cc(CC_NE, "kr_ret0")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "kr_poll")
    a.cmpi(R_V2, 2)
    a.br_cc(CC_NE, "kr_r3")
    a.addi(R_V3, 63, 0)
    a.addi(R_V4, 63, 7)
    out2(R_V3, R_V4)
    a.label("kr_r3")
    a.cmpi(R_V2, 3)
    a.br_cc(CC_NE, "kr_ret0")
    ldv(a, R_V3, "KBD_ADDR")
    ldv(a, R_V4, "KBD_HANDLER")
    out2(R_V3, R_V4)
    a.label("kr_poll")
    inc(a, "HUD_KT")
    ldv(a, R_V3, "KBD_COUNT")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "kr_ret0")
    inc(a, "HUD_KTD")
    ldv(a, R_V4, "KBD_RPTR")
    ldx(a, R_V5, "KBD_BUF", R_V4)
    a.addi(R_V4, R_V4, 1)
    a.andi(R_V4, R_V4, 127)
    stv(a, "KBD_RPTR", R_V4)
    a.addi(R_V3, R_V3, -1)
    stv(a, "KBD_COUNT", R_V3)
    a.cmpi(R_V5, 0x7F)
    a.br_cc(CC_NE, "kr_pn")
    out2(R_V5, R_V5)
    a.label("kr_pn")
    a.addi(R_V4, 63, -1)
    a.andl(R_V4, R_V4, 0xFF)
    out2(R_V5, R_V4)

    a.label("ms_request")
    a.andi(R_V0, R_T2, 0xF)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "mr_1")
    ldv(a, R_V1, "MS_LBTN")
    stv(a, "MS_BTN", R_V1)
    stvi(a, "MS_DX", 0)
    stvi(a, "MS_DY", 0)
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("mr_1")
    a.andi(R_V1, R_T2, 0xC)
    a.andi(R_V2, R_T2, 3)
    a.cmpi(R_V1, 8)
    a.br_cc(CC_NE, "mr_rd")
    a.cmpi(R_V2, 3)
    a.br_cc(CC_NE, "mr_ret0")
    a.cmpi(R_T5, 3)
    a.br_cc(CC_NE, "mr_ret0")
    a.cmpl(R_T4, 0xFF)
    a.br_cc(CC_E, "mr_ret0")
    a.andi(R_V3, R_T3, 0xF)
    stv(a, "MS_ADDR", R_V3)
    a.addi(R_V4, R_T4, -1)
    a.cmpi(R_V4, 1)
    a.br_cc(CC_A, "mr_ret0")
    stv(a, "MS_HANDLER", R_T4)
    a.label("mr_ret0")
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("mr_rd")
    a.cmpi(R_V1, 0xC)
    a.br_cc(CC_NE, "mr_ret0")
    a.cmpi(R_V2, 3)
    a.br_cc(CC_NE, "mr_r0")
    ldv(a, R_V3, "MS_ADDR")
    ldv(a, R_V4, "MS_HANDLER")
    out2(R_V3, R_V4)
    a.label("mr_r0")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "mr_ret0")
    inc(a, "HUD_MT")
    # ADBMouse._poll
    ldv(a, R_V1, "MS_BTN")
    ldv(a, R_V2, "MS_LBTN")
    ldv(a, R_V3, "MS_DX")
    ldv(a, R_V4, "MS_DY")
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "mp_go")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "mp_go")
    a.cmpi(R_V4, 0)
    a.br_cc(CC_E, "mr_ret0")
    a.label("mp_go")
    inc(a, "HUD_MTD")
    for r in (R_V3, R_V4):
        hi, lo = a.uid("mp_hi"), a.uid("mp_lo")
        a.cmpi(r, 63)
        a.br_cc(CC_LE, hi)
        a.addi(r, 63, 63)
        a.label(hi)
        a.cmpi(r, -63)
        a.br_cc(CC_GE, lo)
        a.addi(r, 63, -63)
        a.label(lo)
    ldv(a, R_V5, "MS_DX")
    a.sub(R_V5, R_V5, R_V3)
    stv(a, "MS_DX", R_V5)
    ldv(a, R_V5, "MS_DY")
    a.sub(R_V5, R_V5, R_V4)
    stv(a, "MS_DY", R_V5)
    stv(a, "MS_LBTN", R_V1)
    a.andi(R_V3, R_V3, 0x7F)
    a.andi(R_V4, R_V4, 0x7F)
    a.testi(R_V1, 1)
    a.br_cc(CC_NE, "mp_l")
    a.orl(R_V4, R_V4, 0x80)
    a.label("mp_l")
    a.testi(R_V1, 2)
    a.br_cc(CC_NE, "mp_r")
    a.orl(R_V3, R_V3, 0x80)
    a.label("mp_r")
    out2(R_V4, R_V3)

    # ---- adb_do_request(T2..T5) -> V0 (signed olen); ADBBus._do_request ----
    a.label("adb_do_request")
    a.push_lr(R_LR)
    a.andi(R_V0, R_T2, 0xF)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "adr_1")
    a.call("kbd_reset")
    a.call("ms_reset")
    stvi(a, "BUS_STATUS", 0)
    a.addi(R_V0, 63, 0)
    a.pop_lr_ret()
    a.label("adr_1")
    a.addi(R_V5, 63, 0)                # pending
    ldv(a, R_V0, "KBD_COUNT")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "adr_pm")
    ldv(a, R_V1, "KBD_ADDR")
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V1)
    a.or_(R_V5, R_V5, R_V2)
    a.label("adr_pm")
    ldv(a, R_V1, "MS_BTN")
    ldv(a, R_V2, "MS_LBTN")
    ldv(a, R_V3, "MS_DX")
    ldv(a, R_V4, "MS_DY")
    a.or_(R_V3, R_V3, R_V4)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "adr_mhas")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "adr_pst")
    a.label("adr_mhas")
    ldv(a, R_V1, "MS_ADDR")
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V1)
    a.or_(R_V5, R_V5, R_V2)
    a.label("adr_pst")
    stv(a, "BUS_PENDING", R_V5)
    stvi(a, "BUS_STATUS", 0)
    a.shri(R_V2, R_T2, 4)
    ldv(a, R_V3, "KBD_ADDR")
    a.cmp(R_V2, R_V3)
    a.br_cc(CC_NE, "adr_m")
    a.call("kbd_request")
    a.br("adr_chk")
    a.label("adr_m")
    ldv(a, R_V3, "MS_ADDR")
    a.cmp(R_V2, R_V3)
    a.br_cc(CC_NE, "adr_np")
    a.call("ms_request")
    a.label("adr_chk")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "adr_ret")
    stvi(a, "BUS_STATUS", 1)
    a.addi(R_V0, 63, 0)
    a.label("adr_ret")
    a.pop_lr_ret()
    a.label("adr_np")
    stvi(a, "BUS_STATUS", 1)
    a.addi(R_V0, 63, -2)
    a.pop_lr_ret()

    # ---- adb_poll -> V0 (olen incl. command byte), POLL_OUT[0..2]; ADBBus.poll(autopoll_mask) ----
    a.label("adb_poll")
    a.push_lr(R_LR)
    ldv(a, R_M3, "AP_MASK")
    a.addi(R_M2, 63, 2)
    a.addi(R_M4, 63, 0)
    a.label("ap_lp")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "ap_done")
    ldv(a, R_V0, "POLL_IDX")
    a.cmpi(R_V0, 2)
    a.br_cc(CC_B, "ap_ok")
    a.addi(R_V0, 63, 0)
    stv(a, "POLL_IDX", R_V0)
    a.label("ap_ok")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ap_ms")
    ldv(a, R_V1, "KBD_ADDR")
    a.br("ap_dev")
    a.label("ap_ms")
    ldv(a, R_V1, "MS_ADDR")
    a.label("ap_dev")
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V1)
    a.and_(R_V2, R_V2, R_M3)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "ap_next")
    a.shli(R_T2, R_V1, 4)
    a.ori(R_T2, R_T2, 0xC)
    a.addi(R_T5, 63, 1)
    a.call("adb_do_request")
    a.mov(R_M4, R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_LE, "ap_next")
    ldv(a, R_V1, "BUS_STATUS")
    a.ori(R_V1, R_V1, 2)
    stv(a, "BUS_STATUS", R_V1)
    stv(a, "POLL_OUT", R_T2, 0)
    ldv(a, R_V1, "REQ_OUT", 0)
    stv(a, "POLL_OUT", R_V1, 1)
    ldv(a, R_V1, "REQ_OUT", 1)
    stv(a, "POLL_OUT", R_V1, 2)
    a.addi(R_V0, R_M4, 1)
    a.pop_lr_ret()
    a.label("ap_next")
    ldv(a, R_V0, "POLL_IDX")
    a.addi(R_V0, R_V0, 1)
    stv(a, "POLL_IDX", R_V0)
    a.addi(R_M2, R_M2, -1)
    a.br("ap_lp")
    a.label("ap_done")
    a.mov(R_V0, R_M4)
    a.pop_lr_ret()

    # ---- autopoll timer control (F0/F1 = now) ----
    a.label("ap_arm")                  # expire = (now_ms + 20) ms
    a.push_lr(R_LR)
    a.mov(R_A0, R_F1)
    a.mov(R_A1, R_F0)
    a.movl(R_A2, NS_PER_MS)
    a.call("udiv64_32")
    a.addi(R_A0, R_V0, ADB_RATE_MS)
    a.movl(R_A1, NS_PER_MS)
    a.addi(R_A2, 63, 0)
    a.call("hw_mul64")
    a.mov(R_V2, R_V0)
    a.mov(R_V3, R_V1)
    a.addi(R_V4, 63, TID_ADB)
    a.call("timer_mod")
    a.pop_lr_ret()

    a.label("ap_del")
    a.addi(R_V4, 63, TID_ADB)
    a.br("timer_del")

    a.label("ap_block")
    stvi(a, "AP_BLK", 1)
    ldv(a, R_V0, "AP_EN")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ap_del")
    a.ret()

    a.label("ap_unblock")
    stvi(a, "AP_BLK", 0)
    ldv(a, R_V0, "AP_EN")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ap_arm")
    a.ret()

    # ap_set_mask(A0 = mask)
    a.label("ap_set_mask")
    ldv(a, R_V0, "AP_MASK")
    a.cmp(R_V0, R_A0)
    a.br_cc(CC_E, "asm_ret")
    stv(a, "AP_MASK", R_A0)
    ldv(a, R_V0, "AP_EN")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ap_del")
    a.cmpi(R_A0, 0)
    a.br_cc(CC_NE, "ap_arm")
    a.br("ap_del")
    a.label("asm_ret")
    a.ret()

    # cb_adb: autopoll timer callback (F0/F1 = now)
    a.label("cb_adb")
    a.push_lr(R_LR)
    inc(a, "HUD_APF")
    ldv(a, R_V0, "AP_BLK")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "cba_arm")
    a.movl(R_M1, VIA1_BASE)
    a.call("adb_via_poll")
    a.label("cba_arm")
    a.call("ap_arm")
    a.pop_lr_ret()

    def b_and(mask_clear: int) -> None:
        ldb(a, R_V0, R_M1, VB)
        a.andl(R_V0, R_V0, 0xFF & ~mask_clear)
        stb(a, R_M1, VB, R_V0)

    def b_or(bits: int) -> None:
        ldb(a, R_V0, R_M1, VB)
        a.orl(R_V0, R_V0, bits)
        stb(a, R_M1, VB, R_V0)

    def raise_sr() -> None:
        a.addi(R_A0, 63, 2)
        a.addi(R_A1, 63, 1)
        a.call("via_set_irq")

    # ---- adb_via_poll (R_M1 = VIA1): Q800VIA1._adb_via_poll ----
    a.label("adb_via_poll")
    a.push_lr(R_LR)
    a.call("ap_block")
    ldv(a, R_V0, "DIN_SIZE")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_LE, "avp_else")
    ldv(a, R_V1, "DIN_IDX")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "avp_else")
    ldv(a, R_V2, "ADB_DOUT", 0)
    stb(a, R_M1, VSR, R_V2)
    a.br("avp_bint")
    a.label("avp_else")
    stvi(a, "DIN_IDX", 0)
    stvi(a, "DOUT_IDX", 0)
    a.call("adb_poll")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_LE, "avp_none")
    a.addi(R_V3, R_V0, -1)
    stv(a, "DIN_SIZE", R_V3)
    ldv(a, R_V1, "POLL_OUT", 0)
    stb(a, R_M1, VSR, R_V1)
    ldv(a, R_V1, "POLL_OUT", 1)
    stv(a, "ADB_DIN", R_V1, 0)
    ldv(a, R_V1, "POLL_OUT", 2)
    stv(a, "ADB_DIN", R_V1, 1)
    a.br("avp_bint")
    a.label("avp_none")
    ldv(a, R_V1, "AP_CMD")
    stb(a, R_M1, VSR, R_V1)
    a.movl(R_V1, 0xFF)
    stv(a, "ADB_DIN", R_V1, 0)
    stv(a, "ADB_DIN", R_V1, 1)
    stvi(a, "DIN_SIZE", 2)
    a.label("avp_bint")
    b_and(0x08)
    raise_sr()
    a.pop_lr_ret()

    # ---- adb_via_send(A0 = state, A1 = data) (R_M1 = VIA1) ----
    a.label("adb_via_send")
    a.push_lr(R_LR)
    a.mov(R_M4, R_A1)
    a.cmpi(R_A0, 3)
    a.br_cc(CC_E, "avs_idle")
    a.cmpi(R_A0, 0)
    a.br_cc(CC_NE, "avs_eo")
    a.call("ap_block")
    ldv(a, R_V0, "BUS_STATUS")
    a.testi(R_V0, 2)
    a.br_cc(CC_E, "avs_n1")
    b_and(0x08)
    a.br("avs_raise")
    a.label("avs_n1")
    b_or(0x08)
    stv(a, "ADB_DOUT", R_M4, 0)
    stvi(a, "DOUT_IDX", 1)
    a.label("avs_raise")
    raise_sr()
    a.br("avs_check")
    a.label("avs_eo")
    b_or(0x08)
    ldv(a, R_V1, "DOUT_IDX")
    a.andi(R_V2, R_V1, 15)
    stx(a, "ADB_DOUT", R_V2, R_M4)
    a.addi(R_V1, R_V1, 1)
    stv(a, "DOUT_IDX", R_V1)
    raise_sr()
    a.label("avs_check")
    ldv(a, R_T2, "ADB_DOUT", 0)
    a.addi(R_V1, 63, 1)                # send_len
    a.andi(R_V2, R_T2, 0xC)
    a.cmpi(R_V2, 8)
    a.br_cc(CC_NE, "avs_l1")
    a.andi(R_V2, R_T2, 3)
    a.cmpi(R_V2, 2)
    a.br_cc(CC_B, "avs_l1")
    a.addi(R_V1, 63, 3)
    a.label("avs_l1")
    ldv(a, R_T5, "DOUT_IDX")
    a.cmp(R_T5, R_V1)
    a.br_cc(CC_NE, "avs_ret")
    ldv(a, R_T3, "ADB_DOUT", 1)
    ldv(a, R_T4, "ADB_DOUT", 2)
    a.call("adb_do_request")
    stv(a, "DIN_SIZE", R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_LE, "avs_nocp")
    ldv(a, R_V1, "REQ_OUT", 0)
    stv(a, "ADB_DIN", R_V1, 0)
    ldv(a, R_V1, "REQ_OUT", 1)
    stv(a, "ADB_DIN", R_V1, 1)
    a.label("avs_nocp")
    stvi(a, "DIN_IDX", 0)
    ldv(a, R_V0, "BUS_STATUS")
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "avs_nto")
    a.movl(R_V1, 0xFF)
    stv(a, "ADB_DIN", R_V1, 0)
    stv(a, "ADB_DIN", R_V1, 1)
    stvi(a, "DIN_SIZE", 2)
    a.label("avs_nto")
    ldv(a, R_V0, "ADB_DOUT", 0)
    a.andi(R_V1, R_V0, 0xC)
    a.cmpi(R_V1, 0xC)
    a.br_cc(CC_NE, "avs_ret")
    stv(a, "AP_CMD", R_V0)
    a.shri(R_V1, R_V0, 4)
    a.addi(R_A0, 63, 1)
    a.sll(R_A0, R_A0, R_V1)
    a.call("ap_set_mask")
    a.label("avs_ret")
    a.pop_lr_ret()
    a.label("avs_idle")
    b_or(0x08)
    a.call("ap_unblock")
    a.pop_lr_ret()

    # ---- adb_via_receive(A0 = state) (R_M1 = VIA1) ----
    a.label("adb_via_receive")
    a.push_lr(R_LR)
    a.cmpi(R_A0, 0)
    a.br_cc(CC_NE, "avr_1")
    b_or(0x08)
    a.pop_lr_ret()
    a.label("avr_1")
    a.cmpi(R_A0, 3)
    a.br_cc(CC_NE, "avr_2")
    b_or(0x08)
    a.call("ap_unblock")
    a.pop_lr_ret()
    a.label("avr_2")
    ldv(a, R_M4, "DIN_IDX")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "avr_i1")
    ldv(a, R_V1, "ADB_DIN", 0)
    stb(a, R_M1, VSR, R_V1)
    ldv(a, R_V0, "BUS_STATUS")
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "avr_set_inc")
    a.label("avr_clr_inc")
    b_and(0x08)
    a.br("avr_inc")
    a.label("avr_set_inc")
    b_or(0x08)
    a.label("avr_inc")
    a.addi(R_M4, R_M4, 1)
    stv(a, "DIN_IDX", R_M4)
    a.br("avr_raise")
    a.label("avr_i1")
    a.cmpi(R_M4, 1)
    a.br_cc(CC_NE, "avr_i2")
    ldv(a, R_V1, "ADB_DIN", 1)
    stb(a, R_M1, VSR, R_V1)
    ldv(a, R_V0, "AP_CMD")
    a.shri(R_V0, R_V0, 4)
    a.addi(R_V1, 63, 1)
    a.sll(R_V1, R_V1, R_V0)
    ldv(a, R_V2, "BUS_PENDING")
    a.andn(R_V2, R_V2, R_V1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "avr_clr_inc")
    a.br("avr_set_inc")
    a.label("avr_i2")
    ldv(a, R_M5, "DIN_SIZE")
    a.cmp(R_M4, R_M5)
    a.br_cc(CC_GE, "avr_ge")
    a.andi(R_V2, R_M4, 15)
    ldx(a, R_V1, "ADB_DIN", R_V2)
    stb(a, R_M1, VSR, R_V1)
    b_or(0x08)
    a.br("avr_tail")
    a.label("avr_ge")
    a.br_cc(CC_NE, "avr_gt")
    ldv(a, R_V0, "BUS_STATUS")
    a.addi(R_V1, 63, 0)
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "avr_eq0")
    a.movl(R_V1, 0xFF)
    a.label("avr_eq0")
    stb(a, R_M1, VSR, R_V1)
    b_and(0x08)
    a.br("avr_tail")
    a.label("avr_gt")
    a.movl(R_V1, 0xFF)
    stb(a, R_M1, VSR, R_V1)
    b_and(0x08)
    stvi(a, "BUS_STATUS", 0)
    a.call("ap_unblock")
    a.label("avr_tail")
    a.cmp(R_M4, R_M5)
    a.br_cc(CC_G, "avr_raise")
    a.addi(R_M4, R_M4, 1)
    stv(a, "DIN_IDX", R_M4)
    a.label("avr_raise")
    raise_sr()
    a.pop_lr_ret()


def _emit_rtc(a) -> None:
    # rtc_compact(A0 = byte) -> V0 (via1_rtc_compact_cmd). Leaf.
    a.label("rtc_compact")
    a.andl(R_V1, R_A0, 0x80)           # read
    a.andi(R_V2, R_A0, 0x7F)
    a.andi(R_V3, R_V2, 0x78)
    a.cmpi(R_V3, 0x38)
    a.br_cc(CC_NE, "rc_1")
    a.andi(R_V0, R_V2, 7)
    a.addi(R_V0, R_V0, REG_PRAM_SECT)
    a.or_(R_V0, R_V0, R_V1)
    a.ret()
    a.label("rc_1")
    a.andi(R_V3, R_V2, 3)
    a.cmpi(R_V3, 1)
    a.br_cc(CC_NE, "rc_inv")
    a.shri(R_V2, R_V2, 2)
    a.andi(R_V3, R_V2, 0x18)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "rc_2")
    a.andi(R_V0, R_V2, 3)
    a.or_(R_V0, R_V0, R_V1)
    a.ret()
    a.label("rc_2")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "rc_3")
    a.cmpi(R_V2, 0x0C)
    a.br_cc(CC_NE, "rc_2b")
    a.addi(R_V0, 63, REG_TEST)
    a.ret()
    a.label("rc_2b")
    a.cmpi(R_V2, 0x0D)
    a.br_cc(CC_NE, "rc_3")
    a.addi(R_V0, 63, REG_WPROTECT)
    a.ret()
    a.label("rc_3")
    a.andi(R_V3, R_V2, 0x1C)
    a.cmpi(R_V3, 0x08)
    a.br_cc(CC_NE, "rc_4")
    a.andi(R_V0, R_V2, 3)
    a.addi(R_V0, R_V0, REG_PRAM_ADDR + 0x10)
    a.or_(R_V0, R_V0, R_V1)
    a.ret()
    a.label("rc_4")
    a.testi(R_V2, 0x10)
    a.br_cc(CC_E, "rc_inv")
    a.andi(R_V0, R_V2, 0xF)
    a.addi(R_V0, R_V0, REG_PRAM_ADDR)
    a.or_(R_V0, R_V0, R_V1)
    a.ret()
    a.label("rc_inv")
    a.addi(R_V0, 63, REG_INVALID)
    a.ret()

    def din8(val_reg: int) -> None:
        stv(a, "RTC_DIN", val_reg)
        stvi(a, "RTC_DIN_CNT", 8)

    def set_cmd_empty() -> None:
        stvi(a, "RTC_CMD", REG_EMPTY)

    # rtc_update (R_M1 = VIA1, F0/F1 = now): Q800VIA1._rtc_update
    a.label("rtc_update")
    a.push_lr(R_LR)
    ldb(a, R_M2, R_M1, VB)
    a.testi(R_M2, 0x04)
    a.br_cc(CC_NE, "ru_ret")
    ldv(a, R_M3, "LAST_B")
    ldb(a, R_V0, R_M1, VDIRB)
    a.testi(R_V0, 0x01)
    a.br_cc(CC_NE, "ru_out")
    # input: shift a bit out on the falling clock edge
    a.testi(R_M3, 0x02)
    a.br_cc(CC_E, "ru_ret")
    a.testi(R_M2, 0x02)
    a.br_cc(CC_NE, "ru_ret")
    ldv(a, R_V1, "RTC_DIN_CNT")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "ru_ret")
    ldv(a, R_V2, "RTC_DIN")
    a.shri(R_V3, R_V2, 7)
    a.andi(R_V3, R_V3, 1)
    a.andl(R_M2, R_M2, 0xFE)
    a.or_(R_M2, R_M2, R_V3)
    stb(a, R_M1, VB, R_M2)
    a.shli(R_V2, R_V2, 1)
    a.andl(R_V2, R_V2, 0xFF)
    stv(a, "RTC_DIN", R_V2)
    a.addi(R_V1, R_V1, -1)
    stv(a, "RTC_DIN_CNT", R_V1)
    a.pop_lr_ret()
    a.label("ru_out")
    a.testi(R_M3, 0x02)
    a.br_cc(CC_NE, "ru_chk8")
    a.testi(R_M2, 0x02)
    a.br_cc(CC_E, "ru_chk8")
    ldv(a, R_V1, "RTC_DOUT")
    a.shli(R_V1, R_V1, 1)
    a.andi(R_V2, R_M2, 1)
    a.or_(R_V1, R_V1, R_V2)
    a.andl(R_V1, R_V1, 0xFF)
    stv(a, "RTC_DOUT", R_V1)
    ldv(a, R_V1, "RTC_DOUT_CNT")
    a.addi(R_V1, R_V1, 1)
    stv(a, "RTC_DOUT_CNT", R_V1)
    a.label("ru_chk8")
    ldv(a, R_V1, "RTC_DOUT_CNT")
    a.cmpi(R_V1, 8)
    a.br_cc(CC_NE, "ru_ret")
    stvi(a, "RTC_DOUT_CNT", 0)
    ldv(a, R_M4, "RTC_DOUT")
    ldv(a, R_M5, "RTC_CMD")
    a.cmpl(R_M5, REG_EMPTY)
    a.br_cc(CC_NE, "ru_have")
    a.mov(R_A0, R_M4)
    a.call("rtc_compact")
    a.cmpi(R_V0, REG_INVALID)
    a.br_cc(CC_E, "ru_ret")
    a.testl(R_V0, 0x80)
    a.br_cc(CC_E, "ru_wcmd")
    a.andi(R_V1, R_V0, 0x7F)
    a.cmpi(R_V1, 3)
    a.br_cc(CC_A, "ru_rp")
    # seconds read: t = tick_offset + now // 1e9
    a.mov(R_M2, R_V0)
    a.mov(R_A0, R_F1)
    a.mov(R_A1, R_F0)
    a.movl(R_A2, NS_PER_S)
    a.call("udiv64_32")
    ldv(a, R_V1, "RTC_OFF")
    a.add(R_V0, R_V0, R_V1)
    a.andi(R_V1, R_M2, 3)
    a.shli(R_V1, R_V1, 3)
    a.srl(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFF)
    din8(R_V0)
    a.pop_lr_ret()
    a.label("ru_rp")
    a.cmpi(R_V1, REG_PRAM_ADDR_LAST)
    a.br_cc(CC_A, "ru_rsect")
    a.addi(R_V1, R_V1, -REG_PRAM_ADDR)
    ldx(a, R_V2, "PRAM", R_V1)
    din8(R_V2)
    a.pop_lr_ret()
    a.label("ru_rsect")
    stv(a, "RTC_CMD", R_V0)
    a.pop_lr_ret()
    a.label("ru_wcmd")
    a.cmpi(R_V0, REG_WPROTECT)
    a.br_cc(CC_E, "ru_wc_set")
    ldv(a, R_V1, "RTC_WP")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "ru_ret")
    a.label("ru_wc_set")
    stv(a, "RTC_CMD", R_V0)
    a.pop_lr_ret()
    a.label("ru_have")
    ldv(a, R_V0, "RTC_ALT")
    a.cmpl(R_V0, REG_EMPTY)
    a.br_cc(CC_NE, "ru_alt")
    a.andi(R_V1, R_M5, 0x7F)           # c
    a.cmpi(R_V1, REG_TEST)
    a.br_cc(CC_A, "ru_h5")
    set_cmd_empty()                    # seconds writes / test: ignored
    a.pop_lr_ret()
    a.label("ru_h5")
    a.cmpi(R_V1, REG_WPROTECT)
    a.br_cc(CC_NE, "ru_h6")
    a.shri(R_V2, R_M4, 7)
    a.andi(R_V2, R_V2, 1)
    stv(a, "RTC_WP", R_V2)
    set_cmd_empty()
    a.pop_lr_ret()
    a.label("ru_h6")
    a.cmpi(R_V1, REG_PRAM_ADDR_LAST)
    a.br_cc(CC_A, "ru_hs")
    a.addi(R_V2, R_M5, -REG_PRAM_ADDR)
    a.andl(R_V2, R_V2, 0xFF)
    stx(a, "PRAM", R_V2, R_M4)
    set_cmd_empty()
    a.pop_lr_ret()
    a.label("ru_hs")
    a.shri(R_V2, R_M4, 2)
    a.andi(R_V2, R_V2, 0x1F)           # addr
    a.addi(R_V3, R_V1, -REG_PRAM_SECT)
    a.shli(R_V3, R_V3, 5)
    a.testl(R_M5, 0x80)
    a.br_cc(CC_E, "ru_hs_w")
    a.add(R_V3, R_V3, R_V2)
    ldx(a, R_V4, "PRAM", R_V3)
    din8(R_V4)
    set_cmd_empty()
    a.pop_lr_ret()
    a.label("ru_hs_w")
    stv(a, "RTC_ALT", R_V2)
    a.pop_lr_ret()
    a.label("ru_alt")
    a.addi(R_V1, R_M5, -REG_PRAM_SECT)
    a.shli(R_V1, R_V1, 5)
    a.add(R_V1, R_V1, R_V0)
    a.andl(R_V1, R_V1, 0xFF)
    stx(a, "PRAM", R_V1, R_M4)
    stvi(a, "RTC_ALT", REG_EMPTY)
    set_cmd_empty()
    a.label("ru_ret")
    a.pop_lr_ret()


def _emit_via1(a) -> None:
    # --- timer calibration hack (A0 = reg, A1 = val); preserves A0/A1 ---
    a.label("thack")
    ldv(a, R_V0, "THACK")
    for st in range(8):
        a.cmpi(R_V0, st)
        a.br_cc(CC_E, f"th_{st}")
    a.ret()

    def is_(reg: int, val: int | None, target: str) -> None:
        """branch to target if A0 == reg (and A1 == val)."""
        no = a.uid("th_no")
        a.cmpi(R_A0, reg)
        a.br_cc(CC_NE, no if val is not None else no)
        if val is not None:
            a.cmpl(R_A1, val)
            a.br_cc(CC_NE, no)
        a.br(target)
        a.label(no)

    def set_state(n: int) -> None:
        stvi(a, "THACK", n, tmp=R_V5)
        a.ret()

    for n in range(8):
        a.label(f"th_set{n}")
        set_state(n)
    # calibrated? -> V1 = 1 if RAM[0xD00..0xD03] == 7E 00 16 D7
    a.label("th_calib")
    a.addl(R_V2, QR_RAM, 0xD00)
    a.ld32_phys(R_V1, R_V2)
    a.movl(R_V2, 0xD716007E)
    a.cmp(R_V1, R_V2)
    a.ret()                            # flags: E = calibrated

    a.label("th_0")
    is_(12, 0x22, "th_set1")
    a.ret()
    a.label("th_1")
    no = a.uid("th")
    a.cmpi(R_A0, 8)
    a.br_cc(CC_NE, no)
    a.cmpi(R_A1, 0xC)
    a.br_cc(CC_NE, no)
    a.label("th_1c")
    a.addl(R_V2, QR_RAM, 0xD00)
    a.ld32_phys(R_V1, R_V2)
    a.movl(R_V2, 0xD716007E)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_E, "th_set0")
    a.br("th_set2")
    a.label(no)
    a.ret()
    a.label("th_2")
    no = a.uid("th")
    a.cmpi(R_A0, 9)
    a.br_cc(CC_NE, no)
    a.cmpi(R_A1, 0x3)
    a.br_cc(CC_NE, no)
    a.addl(R_V2, QR_RAM, 0xD00)
    a.ld32_phys(R_V1, R_V2)
    a.movl(R_V2, 0xD716007E)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_E, "th_set0")
    a.br("th_set3")
    a.label(no)
    a.ret()
    a.label("th_3")
    no = a.uid("th")
    a.cmpi(R_A0, 14)
    a.br_cc(CC_NE, no)
    a.cmpi(R_A1, 0x20)
    a.br_cc(CC_NE, no)
    a.addl(R_V2, QR_RAM, 0xD00)
    a.movl(R_V1, 0xD716007E)           # TIMEDBRA = 0x7E00, TIMESCCB = 0x16D7 (big-endian)
    a.st32_guest(R_V2, R_V1)
    if getattr(a, "JIT", False):  # guest RAM store behind the CPU's back: drop stale JIT code
        from m68k040_jit import emit_jit_device_store
        emit_jit_device_store(a, R_V2, 4)
    a.br("th_set4")
    a.label(no)
    a.ret()
    a.label("th_4")
    no = a.uid("th")
    a.cmpi(R_A0, 12)
    a.br_cc(CC_NE, no)
    a.cmpi(R_A1, 0x22)
    a.br_cc(CC_NE, no)
    stvi(a, "THACK", 1)
    a.label(no)
    a.cmpi(R_A0, 8)
    a.br_cc(CC_NE, "th_ret")
    a.cmpl(R_A1, 0xF0)
    a.br_cc(CC_E, "th_set5")
    a.ret()
    a.label("th_5")
    a.cmpi(R_A0, 9)
    a.br_cc(CC_NE, "th_5b")
    a.cmpi(R_A1, 0x3C)
    a.br_cc(CC_E, "th_set6")
    a.br("th_set0")
    a.label("th_5b")
    a.cmpi(R_A0, 14)
    a.br_cc(CC_NE, "th_ret")
    a.cmpi(R_A1, 0x20)
    a.br_cc(CC_E, "th_set0")
    a.ret()
    a.label("th_6")
    a.cmpi(R_A0, 9)
    a.br_cc(CC_E, "th_set7")
    a.cmpi(R_A0, 14)
    a.br_cc(CC_NE, "th_set0")
    a.cmpi(R_A1, 0x20)
    a.br_cc(CC_E, "th_set7")
    a.br("th_set0")
    a.label("th_7")
    is_(12, 0x22, "th_set1")
    a.label("th_ret")
    a.ret()

    # --- via1_read(A0 = reg) -> V0 (Q800VIA1.read) ---
    a.label("via1_read")
    a.push_lr(R_LR)
    a.mov(R_M4, R_A0)
    a.call("via_read")
    a.cmpi(R_M4, 1)
    a.br_cc(CC_E, "v1r_a")
    a.cmpi(R_M4, 15)
    a.br_cc(CC_E, "v1r_a")
    a.cmpi(R_M4, 9)
    a.br_cc(CC_NE, "v1r_ret")
    ldv(a, R_V1, "THACK")
    a.cmpi(R_V1, 6)
    a.br_cc(CC_NE, "v1r_ret")
    a.testi(R_F0, 1)
    a.br_cc(CC_E, "v1r_ret")
    a.addi(R_V0, R_V0, 5)
    a.pop_lr_ret()
    a.label("v1r_a")
    a.andl(R_V0, R_V0, 0xFF & ~0x56)
    a.ori(R_V0, R_V0, 0x12)
    a.label("v1r_ret")
    a.pop_lr_ret()

    # --- via2_read(A0 = reg) -> V0 (Q800VIA2.read: live DRQ bit in IFR) ---
    a.label("via2_read")
    a.push_lr(R_LR)
    a.mov(R_M4, R_A0)
    a.call("via_read")
    a.cmpi(R_M4, 13)
    a.br_cc(CC_NE, "v2r_ret")
    ldb(a, R_V1, R_M1, VLAST)
    a.xori(R_V1, R_V1, -1)
    a.andi(R_V1, R_V1, 1)
    a.andl(R_V0, R_V0, 0xFFFFFFFE)
    a.or_(R_V0, R_V0, R_V1)
    a.label("v2r_ret")
    a.pop_lr_ret()

    # --- via1_write(A0 = reg, A1 = val) (Q800VIA1.write) ---
    a.label("via1_write")
    a.push_lr(R_LR)
    ldb(a, R_M5, R_M1, VSR)            # oldsr
    a.mov(R_M4, R_A0)
    a.call("thack")
    a.mov(R_A0, R_M4)
    a.push(R_M5)
    a.call("via_write")
    a.pop(R_M5)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_E, "v1w_b")
    a.cmpi(R_M4, 10)
    a.br_cc(CC_NE, "v1w_ret")
    # SR write: start an ADB send when state NEW stays NEW, shift-out, oldsr == 0
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "v1w_ret")
    ldv(a, R_V0, "LAST_B")
    a.testi(R_V0, 0x30)
    a.br_cc(CC_NE, "v1w_ret")
    ldb(a, R_V0, R_M1, VB)
    a.testi(R_V0, 0x30)
    a.br_cc(CC_NE, "v1w_ret")
    ldb(a, R_V0, R_M1, VACR)
    a.testi(R_V0, 0x10)
    a.br_cc(CC_E, "v1w_ret")
    a.addi(R_A0, 63, 0)
    ldb(a, R_A1, R_M1, VSR)
    a.call("adb_via_send")
    a.pop_lr_ret()
    a.label("v1w_b")
    a.call("rtc_update")
    # _adb_update
    ldv(a, R_V0, "LAST_B")
    ldb(a, R_V1, R_M1, VB)
    a.andi(R_V0, R_V0, 0x30)
    a.andi(R_V1, R_V1, 0x30)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "v1w_aux")
    a.shri(R_A0, R_V1, 4)
    ldb(a, R_V2, R_M1, VACR)
    a.testi(R_V2, 0x10)
    a.br_cc(CC_E, "v1w_recv")
    ldb(a, R_A1, R_M1, VSR)
    a.call("adb_via_send")
    a.br("v1w_aux")
    a.label("v1w_recv")
    a.call("adb_via_receive")
    a.label("v1w_aux")
    # _auxmode_update
    ldv(a, R_V0, "LAST_B")
    ldb(a, R_V1, R_M1, VB)
    a.andi(R_V0, R_V0, 0x40)
    a.andi(R_V2, R_V1, 0x40)
    a.cmp(R_V0, R_V2)
    a.br_cc(CC_E, "v1w_lastb")
    a.shri(R_V2, R_V2, 6)
    stv(a, "GLUE_AUX", R_V2)
    a.ori(R_V1, R_V1, 0x08)
    stb(a, R_M1, VB, R_V1)
    a.label("v1w_lastb")
    ldb(a, R_V1, R_M1, VB)
    stv(a, "LAST_B", R_V1)
    a.label("v1w_ret")
    a.pop_lr_ret()

    # --- 60 Hz / 1 Hz callbacks (F0/F1 = now) ---
    for lbl, n, period_kind, tid in (("cb_60hz", 1, "p60", TID_60HZ), ("cb_1hz", 0, "s", TID_1HZ)):
        a.label(lbl)
        a.push_lr(R_LR)
        a.movl(R_M1, VIA1_BASE)
        a.addi(R_A0, 63, n)
        a.addi(R_A1, 63, 0)
        a.call("via_set_irq")
        a.addi(R_A0, 63, n)
        a.addi(R_A1, 63, 1)
        a.call("via_set_irq")
        a.call(f"{lbl}_arm")
        a.pop_lr_ret()
        # re-arm: next = (now + P) // P * P   (P = 16625800 ns or 1 s)
        a.label(f"{lbl}_arm")
        a.push_lr(R_LR)
        period = P60_NS if period_kind == "p60" else NS_PER_S
        a.mov(R_A0, R_F1)
        a.mov(R_A1, R_F0)
        a.movl(R_A2, period)
        a.call("udiv64_32")
        a.addi(R_A0, R_V0, 1)
        a.movl(R_A1, period)
        a.addi(R_A2, 63, 0)
        a.call("hw_mul64")
        a.mov(R_V2, R_V0)
        a.mov(R_V3, R_V1)
        a.addi(R_V4, 63, tid)
        a.call("timer_mod")
        a.pop_lr_ret()


# ===========================================================================
# Physical bus decode
# ===========================================================================


def _emit_bus(a) -> None:
    # ---- RAM fast paths ----
    a.label("phys_r8")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pr8_s")
    a.add(R_V3, QR_RAM, R_A0)
    a.ld8_phys(R_V0, R_V3)
    a.ret()
    a.label("pr8_s")
    a.addi(R_A2, 63, 1)
    a.br("phys_rd_slow")

    a.label("phys_r16")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pr16_s")
    a.add(R_V3, QR_RAM, R_A0)
    a.ld16_raw(R_V0, R_V3)
    a.bswap16_lo(R_V0, R_V0)
    a.ret()
    a.label("pr16_s")
    a.addi(R_A2, 63, 2)
    a.br("phys_rd_slow")

    a.label("phys_r32")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pr32_s")
    a.add(R_V3, QR_RAM, R_A0)
    a.ld32_phys(R_V0, R_V3)
    a.bswap32(R_V0, R_V0)
    a.ret()
    a.label("pr32_s")
    a.addi(R_A2, 63, 4)
    a.br("phys_rd_slow")

    a.label("phys_w8")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pw8_s")
    a.add(R_V3, QR_RAM, R_A0)
    a.st8_guest(R_V3, R_A1)
    a.ret()
    a.label("pw8_s")
    a.addi(R_A2, 63, 1)
    a.andl(R_A1, R_A1, 0xFF)
    a.br("phys_wr_slow")

    a.label("phys_w16")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pw16_s")
    a.add(R_V3, QR_RAM, R_A0)
    a.bswap16_lo(R_V0, R_A1)
    a.st16_guest(R_V3, R_V0)
    a.ret()
    a.label("pw16_s")
    a.addi(R_A2, 63, 2)
    a.andl(R_A1, R_A1, 0xFFFF)
    a.br("phys_wr_slow")

    a.label("phys_w32")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pw32_s")
    a.add(R_V3, QR_RAM, R_A0)
    a.bswap32(R_V0, R_A1)
    a.st32_guest(R_V3, R_V0)
    a.ret()
    a.label("pw32_s")
    a.addi(R_A2, 63, 4)
    a.br("phys_wr_slow")

    # ---- host load/store by size (V3 = host addr, A2 = size, A1 = value) ----
    a.label("hload")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_E, "hl2")
    a.br_cc(CC_A, "hl4")
    a.ld8_phys(R_V0, R_V3)
    a.ret()
    a.label("hl2")
    a.ld16_raw(R_V0, R_V3)
    a.bswap16_lo(R_V0, R_V0)
    a.ret()
    a.label("hl4")
    a.ld32_phys(R_V0, R_V3)
    a.bswap32(R_V0, R_V0)
    a.ret()
    a.label("hstore")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_E, "hs2")
    a.br_cc(CC_A, "hs4")
    a.st8_guest(R_V3, R_A1)
    a.ret()
    a.label("hs2")
    a.bswap16_lo(R_V0, R_A1)
    a.st16_guest(R_V3, R_V0)
    a.ret()
    a.label("hs4")
    a.bswap32(R_V0, R_A1)
    a.st32_guest(R_V3, R_V0)
    a.ret()

    # ---- phys_map_page(A0 = page pa) -> V0 host page, V1 = bit0 read | bit1 write ----
    a.label("phys_map_page")
    a.cmp(R_A0, R_QRAMSZ)
    a.br_cc(CC_AE, "pm_1")
    a.add(R_V0, QR_RAM, R_A0)
    a.addi(R_V1, 63, 3)
    a.ret()
    a.label("pm_1")
    a.movl(R_V4, 0x100000)
    a.movl(R_V2, 0x40800000)
    a.sub(R_V2, R_A0, R_V2)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_B, "pm_rom")
    a.movl(R_V2, 0x40000000)
    a.sub(R_V2, R_A0, R_V2)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_B, "pm_rom")
    a.movl(R_V2, 0xF9000000)
    a.sub(R_V2, R_A0, R_V2)
    a.movl(R_V4, 0x400000)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "pm_none")
    a.movl(R_V0, Q_GUEST_VRAM_PA)
    a.add(R_V0, R_V0, R_V2)
    a.addi(R_V1, 63, 3)
    a.ret()
    a.label("pm_rom")
    a.add(R_V0, QR_ROM, R_V2)
    a.addi(R_V1, 63, 1)
    a.ret()
    a.label("pm_none")
    a.addi(R_V1, 63, 0)
    a.addi(R_V0, 63, 0)
    a.ret()

    # ---- slow reads: A0 = pa, A2 = size ----
    a.label("phys_rd_slow")
    a.shri(R_V1, R_A0, 28)
    a.cmpi(R_V1, 5)
    a.br_cc(CC_E, "rs_5")
    a.movl(R_V0, 0x40000000)
    a.cmp(R_A0, R_V0)
    a.br_cc(CC_AE, "rs_hi")
    a.addi(R_V0, 63, 0)                # ramio above installed RAM
    a.ret()
    a.label("rs_hi")
    a.cmpi(R_V1, 4)
    a.br_cc(CC_NE, "rs_f")
    a.movl(R_V4, 0x100000)
    a.movl(R_V2, 0x40800000)
    a.sub(R_V2, R_A0, R_V2)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_B, "rs_rom")
    a.movl(R_V2, 0x40000000)
    a.sub(R_V2, R_A0, R_V2)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "rs_be")
    a.label("rs_rom")
    a.add(R_V3, QR_ROM, R_V2)
    a.br("hload")
    a.label("rs_5")
    a.movl(R_V2, 0x54000000)
    a.cmp(R_A0, R_V2)
    a.br_cc(CC_B, "io_rd")
    a.movl(R_V2, 0x5FFFFFFC)
    a.cmp(R_A0, R_V2)
    a.br_cc(CC_B, "rs_be")
    a.cmpi(R_A2, 4)
    a.br_cc(CC_NE, "rs_be")
    a.movl(R_V0, 0xA55A2BAD)
    a.ret()
    a.label("rs_f")
    a.cmpi(R_V1, 15)
    a.br_cc(CC_NE, "rs_be")
    a.movl(R_V2, 0xF9000000)
    a.sub(R_V2, R_A0, R_V2)
    a.movl(R_V4, 0x400000)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "rs_dafb")
    a.movl(R_V3, Q_GUEST_VRAM_PA)
    a.add(R_V3, R_V3, R_V2)
    a.br("hload")
    a.label("rs_dafb")
    a.movl(R_V4, 0x800000)
    a.sub(R_V2, R_V2, R_V4)
    a.movl(R_V4, 0x1000)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "rs_be")
    a.mov(R_A0, R_V2)
    a.br("dafb_rd")
    a.label("rs_be")
    a.shli(R_A1, R_A2, 1)
    a.br("sys_bus_error")

    # ---- slow writes: A0 = pa, A1 = value (size-masked), A2 = size ----
    a.label("phys_wr_slow")
    a.shri(R_V1, R_A0, 28)
    a.cmpi(R_V1, 5)
    a.br_cc(CC_E, "ws_5")
    a.movl(R_V0, 0x40000000)
    a.cmp(R_A0, R_V0)
    a.br_cc(CC_AE, "ws_hi")
    a.ret()                            # ramio: ignored
    a.label("ws_hi")
    a.cmpi(R_V1, 4)
    a.br_cc(CC_NE, "ws_f")
    a.movl(R_V4, 0x100000)
    a.movl(R_V2, 0x40800000)
    a.sub(R_V2, R_A0, R_V2)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_B, "ws_ign")
    a.movl(R_V2, 0x40000000)
    a.sub(R_V2, R_A0, R_V2)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "ws_be")
    a.label("ws_ign")
    a.ret()                            # ROM: writes discarded
    a.label("ws_5")
    a.movl(R_V2, 0x54000000)
    a.cmp(R_A0, R_V2)
    a.br_cc(CC_B, "io_wr")
    a.movl(R_V2, 0x5FFFFFFC)
    a.cmp(R_A0, R_V2)
    a.br_cc(CC_B, "ws_be")
    a.cmpi(R_A2, 4)
    a.br_cc(CC_NE, "ws_be")
    a.ret()                            # machine ID: writes ignored
    a.label("ws_f")
    a.cmpi(R_V1, 15)
    a.br_cc(CC_NE, "ws_be")
    a.movl(R_V2, 0xF9000000)
    a.sub(R_V2, R_A0, R_V2)
    a.movl(R_V4, 0x400000)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "ws_dafb")
    a.movl(R_V3, Q_GUEST_VRAM_PA)
    a.add(R_V3, R_V3, R_V2)
    a.push_lr(R_LR)
    a.push(R_V2)
    a.call("hstore")
    a.addi(R_V0, 63, 1)
    stsh(a, SH_DIRTY_VRAM, R_V0)
    a.pop(R_A0)
    a.call("vram_written")
    a.pop_lr_ret()
    a.label("ws_dafb")
    a.movl(R_V4, 0x800000)
    a.sub(R_V2, R_V2, R_V4)
    a.movl(R_V4, 0x1000)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "ws_be")
    a.mov(R_A0, R_V2)
    a.br("dafb_wr")
    a.label("ws_be")
    a.shli(R_A1, R_A2, 1)
    a.ori(R_A1, R_A1, 1)
    a.br("sys_bus_error")

    a.label("sys_bus_error")           # A0 = pa, A1 = is_write | size << 1
    ldv(a, R_V0, "FLAGS")
    a.testi(R_V0, QCFG_F_COM1_TRACE)
    a.br_cc(CC_E, "bus_error_raise")
    a.push(R_A0)
    a.push(R_A1)
    a.emit_com1_lit_str("Q:BERR ")
    a.ld32_cms(R_A0, R_SP)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" ")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(R_A0, R_TMP)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.pop(R_A1)
    a.pop(R_A0)
    a.br("bus_error_raise")

    # ---- I/O slice decode ----
    def io_decode(kind: str) -> None:
        rd = kind == "rd"
        p = "ir" if rd else "iw"
        a.label(f"io_{kind}")
        a.andl(R_V5, R_A0, 0x3FFFF)
        table = [
            (0x2000, f"{p}_via1"), (0x4000, f"{p}_via2"), (0x8000, f"{p}_be"), (0x9000, f"{p}_prom"),
            (0xA000, f"{p}_be"), (0xA100, f"{p}_sonic"), (0xC000, f"{p}_be"), (0xC008, f"{p}_scca"),
            (0xC020, f"{p}_be"), (0xC028, f"{p}_scc"), (0xE000, f"{p}_be"), (0x10000, f"{p}_djm"),
            (0x10100, f"{p}_esp"), (0x10104, f"{p}_pdma"), (0x14000, f"{p}_be"), (0x16000, f"{p}_asc"),
            (0x18000, f"{p}_be"), (0x1A000, f"{p}_iosb"), (0x1E000, f"{p}_be"),
        ]
        a.movl(R_V0, 0x10000)              # the busiest first: disk data, disk controller
        a.sub(R_V1, R_V5, R_V0)
        a.cmpl(R_V1, 0x104)
        a.br_cc(CC_AE, f"{p}_tab")
        a.cmpl(R_V1, 0x100)
        a.br_cc(CC_AE, f"{p}_pdma")
        a.br(f"{p}_esp")
        a.label(f"{p}_tab")
        for lim, lbl in table:
            a.movl(R_V0, lim)
            a.cmp(R_V5, R_V0)
            a.br_cc(CC_B, lbl)
        # SWIM 0x1E000..0x1FFFF
        a.movl(R_V0, 0x1E000)
        a.sub(R_A0, R_V5, R_V0)
        a.br(f"swim_{kind}")

        a.label(f"{p}_be")
        a.shli(R_A1, R_A2, 1)
        if not rd:
            a.ori(R_A1, R_A1, 1)
        a.br("sys_bus_error")

        def rebase(base: int, target: str) -> None:
            a.movl(R_V0, base)
            a.sub(R_A0, R_V5, R_V0)
            a.br(target)

        a.label(f"{p}_sonic")
        rebase(0xA000, f"sonic_{kind}")
        a.label(f"{p}_scca")
        a.cmpi(R_A2, 1)
        a.br_cc(CC_NE, f"{p}_be")
        rebase(0xC000, f"scc_{kind}")
        a.label(f"{p}_scc")
        a.cmpi(R_A2, 1)
        a.br_cc(CC_NE, f"{p}_be")
        rebase(0xC020, f"scc_{kind}")
        a.label(f"{p}_esp")
        a.cmpi(R_A2, 1)
        if rd:
            a.br_cc(CC_NE, f"{p}_be")
        else:
            ok = a.uid("esp_ok")
            a.br_cc(CC_E, ok)
            a.cmpi(R_A2, 4)
            a.br_cc(CC_NE, f"{p}_be")
            a.label(ok)
        rebase(0x10000, f"esp_{kind}")
        a.label(f"{p}_pdma")
        rebase(0x10100, f"pdma_{kind}")
        a.label(f"{p}_asc")
        a.movl(R_V0, 0x14000)
        a.sub(R_V1, R_V5, R_V0)
        a.movl(R_V0, 0x860)
        a.cmp(R_V1, R_V0)
        a.br_cc(CC_B, f"{p}_asc_ok")
        a.movl(R_V0, 0xF00)
        a.cmp(R_V1, R_V0)
        a.br_cc(CC_B, f"{p}_be")
        a.movl(R_V0, 0xF40)
        a.cmp(R_V1, R_V0)
        a.br_cc(CC_AE, f"{p}_be")
        a.label(f"{p}_asc_ok")
        a.mov(R_A0, R_V1)
        a.br(f"asc_{kind}")

        # djMEMC: impl 4..4 (narrow accesses see/replace the top bytes of a 32-bit register)
        a.label(f"{p}_djm")
        a.movl(R_V0, 0xE000)
        a.sub(R_V1, R_V5, R_V0)
        a.testi(R_V1, 3)
        dj_inv = a.uid("djinv")
        a.br_cc(CC_NE, dj_inv)
        a.cmpi(R_V1, 0x38)
        a.br_cc(CC_AE, dj_inv)
        a.movl(R_V2, A("DJMEMC"))
        a.add(R_V2, R_V2, R_V1)
        a.addi(R_V3, 63, 4)
        a.sub(R_V3, R_V3, R_A2)
        a.shli(R_V3, R_V3, 3)              # 8 * (4 - size)
        if rd:
            a.ld32_cms(R_V0, R_V2)
            a.srl(R_V0, R_V0, R_V3)
            a.ret()
            a.label(dj_inv)
            a.addi(R_V0, 63, 0)
            a.ret()
        else:
            a.sll(R_V0, R_A1, R_V3)
            a.st32_cms(R_V2, R_V0)
            a.label(dj_inv)
            a.ret()

        # IOSB: regs at 0x000, 0x100, .. 0x600
        a.label(f"{p}_iosb")
        a.movl(R_V0, 0x18000)
        a.sub(R_V1, R_V5, R_V0)
        a.andl(R_V2, R_V1, 0xFF)
        io_inv = a.uid("iosbinv")
        a.cmpi(R_V2, 0)
        a.br_cc(CC_NE, io_inv)
        a.shri(R_V2, R_V1, 8)
        a.cmpi(R_V2, 7)
        a.br_cc(CC_AE, io_inv)
        a.movl(R_V3, A("IOSB"))
        a.shladd(R_V3, R_V2, R_V3, 2)
        if rd:
            a.ld32_cms(R_V0, R_V3)
            a.cmpi(R_A2, 2)
            m = a.uid("iosbm")
            a.br_cc(CC_A, m)
            a.andl(R_V0, R_V0, 0xFFFF)
            a.br_cc(CC_E, m)
            a.andl(R_V0, R_V0, 0xFF)
            a.label(m)
            a.ret()
            a.label(io_inv)
            a.addi(R_V0, 63, 0)
            a.ret()
        else:
            a.st32_cms(R_V3, R_A1)
            a.label(io_inv)
            a.ret()

        # SONIC MAC-address PROM (0x8000..0x8FFF): ROM, any size
        a.label(f"{p}_prom")
        if rd:
            a.movl(R_V0, 0x8000)
            a.sub(R_V1, R_V5, R_V0)
            a.addi(R_V0, 63, 0)
            a.mov(R_V4, R_A2)
            lp, z, nx = a.uid("prl"), a.uid("prz"), a.uid("prn")
            a.label(lp)
            a.shli(R_V0, R_V0, 8)
            a.cmpi(R_V1, 8)
            a.br_cc(CC_AE, nx)
            ldx(a, R_V2, "PROM", R_V1)
            a.or_(R_V0, R_V0, R_V2)
            a.label(nx)
            a.addi(R_V1, R_V1, 1)
            a.addi(R_V4, R_V4, -1)
            a.cmpi(R_V4, 0)
            a.br_cc(CC_NE, lp)
            a.label(z)
            a.ret()
        else:
            a.ret()

        # VIA1 / VIA2 (SYS devices: full context save)
        for n, base in ((1, VIA1_BASE), (2, VIA2_BASE)):
            a.label(f"{p}_via{n}")
            a.shri(R_V4, R_V5, 9)
            a.andi(R_V4, R_V4, 15)
            _ctx_save(a)
            a.movl(R_M1, base)
            a.mov(R_M2, R_V4)              # reg
            a.mov(R_M3, R_A2)              # size
            a.mov(R_M4, R_A1)              # value
            a.call("plat_now")
            a.mov(R_F0, R_V0)
            a.mov(R_F1, R_V1)
            a.mov(R_A0, R_M2)
            a.mov(R_A1, R_M4)
            if rd:
                a.call(f"via{n}_read")
                m = a.uid("viam")
                a.cmpi(R_M3, 2)
                a.br_cc(CC_A, m)
                a.andl(R_V0, R_V0, 0xFFFF)
                a.br_cc(CC_E, m)
                a.andl(R_V0, R_V0, 0xFF)
                a.label(m)
            else:
                a.call("via1_write" if n == 1 else "via_write")
            _ctx_restore_ret(a)

    io_decode("rd")
    io_decode("wr")


# ===========================================================================
# PS/2 -> ADB keyboard + mouse
# ===========================================================================


def _ps2_kmap_words() -> list[int]:
    tbl = bytearray(128)
    for sc, raw in PS2_SET1_TO_MAC_RAW.items():
        tbl[sc & 0x7F] = (raw >> 1) + 1          # ADB keycode + 1 (0 = unmapped)
    return [int.from_bytes(tbl[i:i + 4], "little") for i in range(0, 128, 4)]


PS2_E0_TO_ADB = {0x48: 0x3E, 0x50: 0x3D, 0x4B: 0x3B, 0x4D: 0x3C, 0x1C: 0x4C, 0x38: 0x37, 0x5B: 0x37,
                 0x5C: 0x37, 0x1D: 0x3A, 0x53: 0x75}


SC_CTRL, SC_ALT, SC_F11, SC_F12 = 0x1D, 0x38, 0x57, 0x58


def emit_switch_reset(a) -> None:
    emit_stop_hook(a, sys.modules["m68k040_stage2"], KIND_SWITCH)


def _emit_switch(a) -> None:
    """The programmer's switch on the keyboard.  Ctrl+Alt+F11: interrupt (one level 7 autovector, as from the switch:
    MacsBug or the ROM's debugger).  Ctrl+Alt+F12: reset (on the VAIO the crash report and a power cycle).  Both work
    as long as the core still polls, also when the Mac has all interrupts masked.  Keeps V1 (set-1 code) and M5 (0x80:
    released); clobbers V0, V2, TMP*."""
    done = a.uid("sw_done")
    ldv(a, R_V0, "KBD_CHORD")
    for sc, bit in ((SC_CTRL, 1), (SC_ALT, 2)):
        nx, put = a.uid("sw_nx"), a.uid("sw_put")
        a.cmpi(R_V1, sc)
        a.br_cc(CC_NE, nx)
        a.andl(R_V0, R_V0, ~bit & 0xFFFFFFFF)
        a.cmpi(R_M5, 0)
        a.br_cc(CC_NE, put)
        a.ori(R_V0, R_V0, bit)
        a.label(put)
        stv(a, "KBD_CHORD", R_V0)
        a.br(done)
        a.label(nx)
    a.cmpi(R_V0, 3)
    a.br_cc(CC_NE, done)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, done)
    f12 = a.uid("sw_f12")
    a.cmpi(R_V1, SC_F11)
    a.br_cc(CC_NE, f12)
    stvi(a, "NMI_REQ", 1)
    a.br("pa_lp")
    a.label(f12)
    a.cmpi(R_V1, SC_F12)
    a.br_cc(CC_NE, done)
    emit_switch_reset(a)
    a.label(done)


def _emit_ps2(a) -> None:
    a.label("ps2_poll_adb")
    a.push_lr(R_LR)
    emit_deadline_poll(a)
    inc(a, "HUD_PS2P")
    a.addi(R_M2, 63, 16)
    a.label("pa_lp")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "pa_done")
    a.addi(R_M2, R_M2, -1)
    ldv(a, R_V0, "USB_QR")             # what a USB device sent goes first, so that nothing splits it
    ldv(a, R_V1, "USB_QW")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "pa_i8042")
    ldx(a, R_M4, "USB_Q", R_V0)
    a.addi(R_V0, R_V0, 1)
    stv(a, "USB_QR", R_V0)
    a.shri(R_M3, R_M4, 3)
    a.andi(R_M3, R_M3, 0x20)           # the mouse: as the i8042's status bit 5
    a.andl(R_M4, R_M4, 0xFF)
    a.br("pa_byte")
    a.label("pa_i8042")
    a.movl(R_A2, 0x64)
    a.mov(0, 63)                       # clear r0 first, like the proven IDE status polls
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_M3, 0, 0xFF)
    a.testi(R_M3, 1)
    a.br_cc(CC_E, "pa_usb")
    a.movl(R_A2, 0x60)
    a.mov(0, 63)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_M4, 0, 0xFF)
    a.label("pa_byte")
    # HUD counters: OBF status reads, per-port byte counts, last 4 raw bytes
    inc(a, "HUD_OBF")
    ldv(a, R_V0, "HUD_RAW")
    a.shli(R_V0, R_V0, 8)
    a.or_(R_V0, R_V0, R_M4)
    stv(a, "HUD_RAW", R_V0)
    a.testi(R_M3, 0x20)
    a.br_cc(CC_NE, "pa_aux")
    inc(a, "HUD_KBD")
    # keyboard
    a.cmpl(R_M4, 0xE0)
    a.br_cc(CC_NE, "pa_k1")
    stvi(a, "PS2_E0", 1)
    a.br("pa_lp")
    a.label("pa_k1")
    a.cmpl(R_M4, 0xE1)
    a.br_cc(CC_AE, "pa_lp")
    a.andl(R_M5, R_M4, 0x80)           # break bit
    a.andi(R_V1, R_M4, 0x7F)
    _emit_switch(a)
    ldv(a, R_V0, "PS2_E0")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pa_knorm")
    stvi(a, "PS2_E0", 0)
    for sc, code in PS2_E0_TO_ADB.items():
        nx = a.uid("pe0")
        a.cmpi(R_V1, sc)
        a.br_cc(CC_NE, nx)
        a.addi(R_A0, 63, code)
        a.br("pa_kput")
        a.label(nx)
    a.br("pa_lp")
    a.label("pa_knorm")
    a.shri(R_V0, R_V1, 2)
    ldx(a, R_V2, "KMAP", R_V0)
    a.andi(R_V3, R_V1, 3)
    a.shli(R_V3, R_V3, 3)
    a.srl(R_V2, R_V2, R_V3)
    a.andl(R_V2, R_V2, 0xFF)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "pa_lp")
    a.addi(R_A0, R_V2, -1)
    a.label("pa_kput")
    a.or_(R_A0, R_A0, R_M5)
    a.call("kbd_put")
    a.br("pa_lp")
    # mouse: 3-byte packets
    a.label("pa_aux")
    inc(a, "HUD_AUX")
    a.label("pa_mouse")
    ldv(a, R_V0, "PS2_IDX")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "pa_m1")
    a.testi(R_M4, 0x08)
    a.br_cc(CC_E, "pa_lp")
    stv(a, "PS2_B0", R_M4)
    stvi(a, "PS2_IDX", 1)
    a.br("pa_lp")
    a.label("pa_m1")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "pa_m2")
    stv(a, "PS2_B1", R_M4)
    stvi(a, "PS2_IDX", 2)
    a.br("pa_lp")
    a.label("pa_m2")
    stvi(a, "PS2_IDX", 0)
    inc(a, "HUD_PKT")
    ldv(a, R_V1, "PS2_B0")
    ldv(a, R_V2, "PS2_B1")
    a.andi(R_V0, R_V1, 3)              # buttons: bit0 left, bit1 right == ADB bits
    stv(a, "MS_BTN", R_V0)
    a.testl(R_V1, 0xC0)
    a.br_cc(CC_NE, "pa_lp")
    a.testi(R_V1, 0x10)
    a.br_cc(CC_E, "pa_dxp")
    a.orl(R_V2, R_V2, 0xFFFFFF00)
    a.label("pa_dxp")
    a.mov(R_V3, R_M4)
    a.testi(R_V1, 0x20)
    a.br_cc(CC_E, "pa_dyp")
    a.orl(R_V3, R_V3, 0xFFFFFF00)
    a.label("pa_dyp")
    ldv(a, R_V4, "MS_DX")
    a.add(R_V4, R_V4, R_V2)
    stv(a, "MS_DX", R_V4)
    ldv(a, R_V4, "MS_DY")
    a.sub(R_V4, R_V4, R_V3)            # PS/2 +y = up, ADB +y = down
    stv(a, "MS_DY", R_V4)
    a.br("pa_lp")
    a.label("pa_usb")                  # the i8042 is empty: USB and the capture button, unless a sequence is half read
    ldv(a, R_V0, "PS2_E0")
    ldv(a, R_V1, "PS2_IDX")
    a.or_(R_V0, R_V0, R_V1)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "pa_done")
    a.call("usb_poll")
    ldv(a, R_V0, "USB_QW")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "pa_lp")
    a.label("pa_done")
    a.pop_lr_ret()
    emit_usb(a, sys.modules[__name__])


# ===========================================================================
# platform_poll / platform_init
# ===========================================================================


def _emit_poll(a) -> None:
    a.label("platform_poll")
    _ctx_save(a)
    ldsh(a, R_V0, SH_POLLS)
    a.addi(R_V0, R_V0, 1)
    stsh(a, SH_POLLS, R_V0)
    ldv(a, R_V0, "FLAGS")
    a.testi(R_V0, QCFG_F_PS2)
    a.br_cc(CC_E, "pp_loop")
    # Real time (TSC): pace the i8042 to ~480 Hz like the proven 68000 VAIO path
    # (m68k_stage2_bus HW_TSC_TICKS_PER_PS2): platform_poll runs at tens-hundreds of kHz on
    # silicon (STOP idle, R_TICK = 1 after device accesses) and unthrottled ISA 0x64 reads can
    # starve the Sony keyboard controller.  Deterministic clock: every poll (emulator tests).
    a.testi(R_V0, QCFG_F_TSC_CLOCK)
    a.br_cc(CC_E, "pp_ps2")
    a.emit_rd_hw_time(R_V0, R_V1, R_V2)
    ldv(a, R_V1, "PS2_TSC_LAST")
    a.sub(R_V2, R_V0, R_V1)
    a.cmpl(R_V2, HW_TSC_TICKS_PER_PS2)
    a.br_cc(CC_B, "pp_loop")
    stv(a, "PS2_TSC_LAST", R_V0)
    a.label("pp_ps2")
    a.call("ps2_poll_adb")
    a.label("pp_loop")
    a.call("plat_now")
    a.mov(R_F0, R_V0)
    a.mov(R_F1, R_V1)
    a.call("run_sys_timers")
    a.call("io_poll")
    a.call("hud_poll")                 # diagnostic HUD (preserves F0/F1; no-op without QCFG_F_HUD)
    ldv(a, R_V0, "SHUTDOWN")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "pp_shutdown")
    a.ld_st(R_V0, OFF_HALTED)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pp_run")
    ldv(a, R_V1, "GLUE_LVL")
    ldv(a, R_V2, "NMI_REQ")
    a.or_(R_V1, R_V1, R_V2)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "pp_idle")
    a.addi(R_V0, 63, 0)                # m68k_cpu_has_work: any pending level wakes STOP
    a.st_st(OFF_HALTED, R_V0)
    a.br("pp_run")
    a.label("pp_idle")
    ldv(a, R_V0, "FLAGS")
    a.testi(R_V0, QCFG_F_TSC_CLOCK)
    a.br_cc(CC_NE, "pp_ret_tick")      # real time: the core keeps polling
    a.call("next_deadline_all")
    a.addi(R_V2, 63, -1)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "pp_warp")
    a.cmp(R_V0, R_V2)
    a.br_cc(CC_E, "pp_forever")
    a.label("pp_warp")
    br64_lt(a, R_V0, R_V1, R_F0, R_F1, "pp_loop")
    sub64(a, R_V2, R_V3, R_V0, R_V1, R_F0, R_F1)
    ldv(a, R_V4, "BIAS")
    ldv(a, R_V5, "BIAS", 1)
    add64(a, R_V4, R_V5, R_V4, R_V5, R_V2, R_V3)
    stv(a, "BIAS", R_V4)
    stv(a, "BIAS", R_V5, 1)
    a.br("pp_loop")
    a.label("pp_forever")
    a.emit_com1_lit_str("Q:HALTED-FOREVER\r\n")
    a.br("flat_stop_report")
    a.label("pp_shutdown")
    a.ld_st(R_V0, OFF_CFG_FLAGS)       # the VAIO: power cycle back to the loader
    a.testi(R_V0, CFG_FLAG_QUIET_COM1)
    a.br_cc(CC_NE, "crash_shutdown")
    a.emit_com1_lit_str("Q:SHUTDOWN\r\n")
    a.br("done_report")

    a.label("pp_run")
    # trace checkpoint
    ldv(a, R_V0, "TRACE_EVERY")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pp_tick")
    ldv(a, R_V1, "TRACE_NEXT")
    a.cmp(R_RET_LO, R_V1)
    a.br_cc(CC_B, "pp_tick")
    a.add(R_V1, R_V1, R_V0)
    stv(a, "TRACE_NEXT", R_V1)
    a.emit_com1_lit_str("Q:CK ")
    a.mov(R_A0, R_RET_LO)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" ")
    a.mov(R_A0, R_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" ")
    a.mov(R_A0, R_SR)
    a.call("com1_hex32")
    for off in (OFF_D0, OFF_D0 + 4, OFF_A0 + 4 * 7):
        a.emit_com1_lit_str(" ")
        a.ld_st(R_A0, off)
        a.call("com1_hex32")
    a.emit_com1_lit_str(" ")
    ldv(a, R_A0, "GLUE_LVL")
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    if getattr(a, "JIT", False):
        a.call("jit_trace_line")       # "Q:JS ..." cumulative 68040 JIT counters

    a.label("pp_tick")
    # R_TICK = min(poll_every, insns to next deadline, budget left, next checkpoint)
    a.ld_st(R_M2, OFF4_POLL_EVERY)
    ldv(a, R_V0, "FLAGS")
    a.testi(R_V0, QCFG_F_TSC_CLOCK)
    a.br_cc(CC_NE, "pp_budget")
    a.call("next_deadline_all")
    sub64(a, R_V2, R_V3, R_V0, R_V1, R_F0, R_F1)
    br64_lt(a, R_V0, R_V1, R_F0, R_F1, "pp_one")   # already due (IO): poll next boundary
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "pp_budget")
    a.movl(R_V4, 0x40000000)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_AE, "pp_budget")
    ldv(a, R_V5, "NS")
    a.add(R_V2, R_V2, R_V5)
    a.addi(R_V2, R_V2, -1)
    ldv(a, R_V4, "NS_SHIFT")
    a.cmpi(R_V4, 0)
    a.br_cc(CC_L, "pp_div")
    a.srl(R_V0, R_V2, R_V4)
    a.br("pp_min")
    a.label("pp_div")
    a.addi(R_A0, 63, 0)
    a.mov(R_A1, R_V2)
    a.mov(R_A2, R_V5)
    a.call("udiv64_32")
    a.label("pp_min")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_GE, "pp_min2")
    a.addi(R_V0, 63, 1)
    a.label("pp_min2")
    a.cmp(R_V0, R_M2)
    a.br_cc(CC_AE, "pp_budget")
    a.mov(R_M2, R_V0)
    a.br("pp_budget")
    a.label("pp_one")
    a.addi(R_M2, 63, 1)
    a.label("pp_budget")
    a.ld_st(R_V0, OFF_MAX_INSNS)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pp_trace_cap")
    a.sub(R_V0, R_V0, R_RET_LO)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_LE, "pp_trace_cap")
    a.cmp(R_V0, R_M2)
    a.br_cc(CC_AE, "pp_trace_cap")
    a.mov(R_M2, R_V0)
    a.label("pp_trace_cap")
    ldv(a, R_V0, "TRACE_EVERY")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pp_set")
    ldv(a, R_V0, "TRACE_NEXT")
    a.sub(R_V0, R_V0, R_RET_LO)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_LE, "pp_set")
    a.cmp(R_V0, R_M2)
    a.br_cc(CC_AE, "pp_set")
    a.mov(R_M2, R_V0)
    a.label("pp_set")
    a.mov(R_TICK, R_M2)
    a.label("pp_ret")
    ldv(a, R_V0, "NMI_REQ")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pp_lvl")
    stv(a, "NMI_REQ", 63)
    a.addi(R_V0, 63, 7)
    _ctx_restore_ret(a)
    a.label("pp_lvl")
    ldv(a, R_V0, "GLUE_LVL")
    _ctx_restore_ret(a)
    a.label("pp_ret_tick")
    a.br("pp_ret")

    # next_deadline_all -> V0/V1 = min(SYS timers, io_next_deadline)
    a.label("next_deadline_all")
    a.push_lr(R_LR)
    a.call("io_next_deadline")
    a.mov(R_T4, R_V0)
    a.mov(R_T5, R_V1)
    a.call("sys_next_deadline")
    br64_lt(a, R_V0, R_V1, R_T4, R_T5, "nda_ret")
    a.mov(R_V0, R_T4)
    a.mov(R_V1, R_T5)
    a.label("nda_ret")
    a.pop_lr_ret()


def _emit_init(a, *, addr32: bool = False) -> None:
    a.label("platform_init")
    a.push_lr(R_LR)
    a.movl(QR_RAM, Q_GUEST_RAM_PA)
    a.movl(QR_ROM, Q_GUEST_ROM_PA)
    a.movl(QR_SHARED, Q_SHARED)
    emit_deadline_init(a, getattr(a, "S4_DEADLINE", 0))
    # zero SYS state + shared block
    for base, size in ((Q_SYS_STATE, SYS_STATE_SIZE), (Q_SHARED, 0x1000)):
        lp = a.uid("pi_z")
        a.movl(R_V0, base)
        a.movl(R_V1, size // 4)
        a.addi(R_V2, 63, 0)
        a.label(lp)
        a.st32_cms(R_V0, R_V2)
        a.addi(R_V0, R_V0, 4)
        a.addi(R_V1, R_V1, -1)
        a.cmpi(R_V1, 0)
        a.br_cc(CC_NE, lp)
    if addr32:                         # PRAM preset (else zeros: the ROM writes its defaults)
        for i, b in enumerate(pram_addr32()):
            if b:
                stvi(a, "PRAM", b, i)
    # QCFG
    a.movl(R_M0, QCFG_ADDR)
    a.ld32_phys(R_V0, R_M0)
    a.cmpl(R_V0, QCFG_MAGIC)
    a.br_cc(CC_E, "pi_cfg_ok")
    a.emit_com1_lit_str("Q:BADQCFG\r\n")
    a.addi(R_A0, 63, 3)
    a.call("qemu_exit")
    a.label("pi_cfg_ok")

    def qcfg(r: int, field: str) -> None:
        a.addi(R_TMP2, R_M0, QCFG_OFF[field])
        a.ld32_phys(r, R_TMP2)

    qcfg(R_V0, "flags")
    stv(a, "FLAGS", R_V0)
    stsh(a, SH_CFG_FLAGS, R_V0)
    a.andi(R_V0, R_V0, QCFG_F_TSC_CLOCK)
    a.st_st(OFF4_EARLY, R_V0)
    qcfg(R_V0, "ram_size")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pi_ram_max")
    a.movl(R_V1, Q_GUEST_RAM_MAX)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_BE, "pi_ram_ok")
    a.label("pi_ram_max")
    a.movl(R_V0, Q_GUEST_RAM_MAX)
    a.label("pi_ram_ok")
    a.andl(R_QRAMSZ, R_V0, 0xFFFFF000)
    qcfg(R_V0, "ns_per_insn")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "pi_ns_ok")
    a.addi(R_V0, 63, 32)
    a.label("pi_ns_ok")
    stv(a, "NS", R_V0)
    # NS_SHIFT = log2(ns) if power of two else -1
    a.addi(R_V1, 63, -1)
    a.addi(R_V2, 63, 0)
    a.addi(R_V3, 63, 1)
    a.label("pi_sh_lp")
    a.cmp(R_V3, R_V0)
    a.br_cc(CC_NE, "pi_sh_nx")
    a.mov(R_V1, R_V2)
    a.label("pi_sh_nx")
    a.shli(R_V3, R_V3, 1)
    a.addi(R_V2, R_V2, 1)
    a.cmpi(R_V2, 31)
    a.br_cc(CC_B, "pi_sh_lp")
    stv(a, "NS_SHIFT", R_V1)
    qcfg(R_V0, "max_insns")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "pi_nomax")
    a.st_st(OFF_MAX_INSNS, R_V0)
    a.label("pi_nomax")
    # TSC fixed point: F = (64e9 << 24) / tsc_hz
    qcfg(R_A2, "tsc_hz")
    a.cmpi(R_A2, 0)
    a.br_cc(CC_NE, "pi_tsc_ok")
    a.movl(R_A2, 860_050_000)
    a.label("pi_tsc_ok")
    k = (64_000_000_000 << 24)
    a.movl(R_A0, k >> 32)
    a.movl(R_A1, k & 0xFFFFFFFF)
    a.call("udiv64_32")
    stv(a, "TSC_F", R_V0)
    a.emit_rd_hw_time(R_V2, R_V3, R_V4)
    stv(a, "TSC0", R_V2)
    stv(a, "TSC0", R_V3, 1)
    # SYS extension block
    a.movl(R_M0, QSYS_ADDR)
    a.movl(R_V0, QSYS_DEFAULT_RTC + RTC_OFFSET & 0xFFFFFFFF)
    stv(a, "RTC_OFF", R_V0)
    mac = DEFAULT_MAC
    prom = [((int(f"{b:08b}"[::-1], 2))) for b in mac]
    chk = 0
    for b in prom:
        chk ^= b
    prom_bytes = prom + [0, (0xFF - chk) & 0xFF]
    for i, b in enumerate(prom_bytes):
        stvi(a, "PROM", b, i)
    a.ld32_phys(R_V0, R_M0)
    a.cmpl(R_V0, QSYS_MAGIC)
    a.br_cc(CC_NE, "pi_noext")

    def ext(r: int, off: int) -> None:
        a.addi(R_TMP2, R_M0, off)
        a.ld32_phys(r, R_TMP2)

    ext(R_V0, 0x04)
    a.movl(R_V1, RTC_OFFSET)
    a.add(R_V0, R_V0, R_V1)
    stv(a, "RTC_OFF", R_V0)
    ext(R_V0, 0x08)
    stv(a, "TRACE_EVERY", R_V0)
    stv(a, "TRACE_NEXT", R_V0)
    ext(R_V0, 0x0C)
    a.st_st(OFF4_DUMP_ADDR, R_V0)
    ext(R_V0, 0x10)
    a.st_st(OFF4_DUMP_LEN, R_V0)
    # MAC address -> PROM (bit-reversed bytes + checksum at [7])
    ext(R_V0, 0x14)
    ext(R_V1, 0x18)
    a.addi(R_V5, 63, 0)                # checksum
    for i in range(6):
        src, sh = (R_V0, 24 - 8 * i) if i < 4 else (R_V1, 24 - 8 * (i - 4))
        a.shri(R_V2, src, sh)
        a.andl(R_V2, R_V2, 0xFF)
        # bit reverse V2 -> V3
        a.addi(R_V3, 63, 0)
        for bit in range(8):
            a.shri(R_V4, R_V2, bit)
            a.andi(R_V4, R_V4, 1)
            a.shli(R_V4, R_V4, 7 - bit)
            a.or_(R_V3, R_V3, R_V4)
        stv(a, "PROM", R_V3, i)
        a.xor(R_V5, R_V5, R_V3)
    a.movl(R_V4, 0xFF)
    a.sub(R_V5, R_V4, R_V5)
    stv(a, "PROM", R_V5, 7)
    a.label("pi_noext")
    # PS/2 keymap
    for i, w in enumerate(_ps2_kmap_words()):
        if w:
            a.movl(R_V0, w)
            stv(a, "KMAP", R_V0, i)
    emit_usb_init(a, sys.modules[__name__])
    # timers: all disarmed
    a.addi(R_V0, 63, -1)
    for i in range(2 * N_TIMERS):
        stv(a, "TIMERS", R_V0, i)
    # IOSB reset: BCLK 33 MHz
    stvi(a, "IOSB", 1, 0)
    # RTC / ADB transceiver
    stvi(a, "RTC_CMD", REG_EMPTY)
    stvi(a, "RTC_ALT", REG_EMPTY)
    # VIA blocks: reset_6522 (frequency 0 at _set_counter time: T1 next_irq = INT64_MAX, T2 = 0)
    a.movl(R_V3, INT64_MAX_HI)
    a.addi(R_V2, 63, -1)
    a.movl(R_V1, 0xFFFF)
    for vid, base, glue in ((1, VIA1_BASE, GLUE_IN_VIA1), (2, VIA2_BASE, GLUE_IN_VIA2)):
        a.movl(R_M1, base)
        a.addi(R_V0, 63, vid)
        stb(a, R_M1, VID, R_V0)
        a.addi(R_V0, 63, glue)
        stb(a, R_M1, VGLUE, R_V0)
        stb(a, R_M1, VT0 + TL, R_V1)
        stb(a, R_M1, VT0 + TCV, R_V1)
        stb(a, R_M1, VT0 + TNIL, R_V2)
        stb(a, R_M1, VT0 + TNIH, R_V3)
        stb(a, R_M1, VT1 + TL, R_V1)
        a.addi(R_V0, 63, TID_V1T1 if vid == 1 else TID_V2T1)
        stb(a, R_M1, VT0 + TTID, R_V0)
        a.addi(R_V0, R_V0, 1)
        stb(a, R_M1, VT1 + TTID, R_V0)
    # VIA1: b = vADB_StateMask | vADBInt | vRTCEnb, dirb = 0xFF (reset_6522)
    a.movl(R_M1, VIA1_BASE)
    a.addi(R_V0, 63, 0x3C)
    stb(a, R_M1, VB, R_V0)
    a.movl(R_V0, 0xFF)
    stb(a, R_M1, VDIRB, R_V0)
    # VIA2: dirb = 0, b = 0, dira = 0, a = 0x7F
    a.movl(R_M1, VIA2_BASE)
    a.addi(R_V0, 63, 0x7F)
    stb(a, R_M1, VA, R_V0)
    # ADB bus reset + devices + autopoll enabled
    a.call("kbd_reset")
    a.call("ms_reset")
    a.movl(R_V0, 0xFFFF)
    stv(a, "AP_MASK", R_V0)
    # realize-time 60 Hz / 1 Hz timers and the autopoll timer, at now = 0
    a.addi(R_F0, 63, 0)
    a.addi(R_F1, 63, 0)
    stvi(a, "AP_EN", 1)
    a.call("ap_arm")
    a.call("cb_1hz_arm")
    a.call("cb_60hz_arm")
    # q800 reset vector trick: RAM[0] = ROM[0], RAM[4] = MACROM_ADDR + ROM[4]
    a.ld32_phys(R_V0, QR_ROM)
    a.st32_guest(QR_RAM, R_V0)
    a.addi(R_V1, QR_ROM, 4)
    a.ld32_phys(R_V0, R_V1)
    a.bswap32(R_V0, R_V0)
    a.movl(R_V2, 0x40800000)
    a.add(R_V0, R_V0, R_V2)
    a.bswap32(R_V0, R_V0)
    a.addi(R_V1, QR_RAM, 4)
    a.st32_guest(R_V1, R_V0)
    a.emit_com1_lit_str("Q:SYS RAM=")
    a.mov(R_A0, R_QRAMSZ)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.call("io_init")
    a.call("hud_init")
    a.pop_lr_ret()


def emit_quadra_sys(a, *, addr32: bool = False) -> None:
    """Emit all SYS labels (see module docstring).  `addr32`: preset PRAM to 32-bit addressing."""
    _emit_math(a)
    _emit_clock(a)
    _emit_timer_table(a)
    _emit_6522(a)
    _emit_glue(a)
    _emit_adb(a)
    _emit_rtc(a)
    _emit_via1(a)
    _emit_bus(a)
    _emit_ps2(a)
    _emit_poll(a)
    _emit_init(a, addr32=addr32)


# Labels SYS needs from the IO half (the platform module stubs any that are missing)
HUD_LABELS = ("hud_init", "hud_poll")
IO_LABELS = ("io_init", "io_poll", "io_next_deadline", "esp_rd", "esp_wr", "pdma_rd", "pdma_wr",
             "asc_rd", "asc_wr", "sonic_rd", "sonic_wr", "scc_rd", "scc_wr", "swim_rd", "swim_wr",
             "dafb_rd", "dafb_wr", "vram_written")

__all__ = ["emit_quadra_sys", "build_quadra_sys_config", "QSYS_ADDR", "QSYS_MAGIC", "LAYOUT", "A",
           "IO_LABELS", "HUD_LABELS", "SYS_STATE_SIZE", "MAC_CONFIG_GUEST_ADDR"]
