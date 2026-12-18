"""Lower Motorola 68000 instructions and basic blocks to native TM5800 VLIW bundles.

Analogous to `rv32_tm5.py`, provides:
- Direct native TM5800 VLIW lowering for Motorola 68000 data movement, all 12
  effective addressing modes, big-endian memory (`.B`, `.W`, `.L` including legal
  2-byte-aligned `.L` accesses and even-alignment Address Error guards), partial
  register preservation, exact `X/N/Z/V/C` flag materialization, shifts/rotates,
  bit manipulation, native 16x16 multiply & 32/16 divide loops, stack frames
  (`LINK`/`UNLK`/`MOVEM`/`BSR`/`JSR`/`RTS`/`RTR`/`RTE`), and branches (`BRA`/`Bcc`/`DBcc`/`Scc`).
- `Native`: single-instruction executor running compiled TM5800 VLIW bundles on
  `tm5.CPU` (no hidden integer fallback for lowered ops).
- `BlockTranslator` + `Tcache`: compiles straight-line Motorola 68000 basic blocks
  into speculative multi-bundle TM5800 native code keeping all 16 M68000 GPRs
  (`D0..D7`, `A0..A7`), `SR`, and `ALT_SP` live in TM5 hardware registers `r1..r18`,
  executing on BOTH Python `tm5.CPU` AND real `qemu-system-tm5 -M tm5-test,daemon=on`
  (`QemuTM5Daemon`), with hardware rollback + single-step replay on Address Error,
  Bus Error, Zero Divide, Privilege Violation, Line-A/Line-F, TRAP, and STOP.
- `TM5T` standalone fixture export for `qemu-system-tm5 -M tm5-test`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import struct

from m68k_frontend import (
    EA,
    MASK8,
    MASK16,
    MASK32,
    SR_CCR,
    SR_MASK,
    SR_S,
    Exit,
    Op,
    Reference,
    State,
    Trap,
    decode,
    size_mask,
    step,
)
from rv32_tm5 import Program, QemuTM5Daemon, imm, rr
from tm5 import CODE, RAM, CPU, Memory, Stop

# TM5800 Branch Condition Codes (from execute.c:922-950)
TM5_CC_O = 0
TM5_CC_NO = 1
TM5_CC_B = 2    # unsigned <  (C=1)
TM5_CC_AE = 3   # unsigned >= (C=0)
TM5_CC_E = 4    # ==          (Z=1)
TM5_CC_NE = 5   # !=          (Z=0)
TM5_CC_BE = 6   # unsigned <= (C|Z)
TM5_CC_A = 7    # unsigned >  (!C & !Z)
TM5_CC_S = 8    # negative    (S=1)
TM5_CC_NS = 9   # non-neg     (S=0)
TM5_CC_L = 12   # signed <
TM5_CC_GE = 13  # signed >=
TM5_CC_LE = 14  # signed <=
TM5_CC_G = 15   # signed >

# --- Permanent Hardware Register Map on TM5800 (62 GPRs: r0..r61; r62=sink, r63=0) ---
R_D_BASE = 1      # r1..r8   -> D0..D7
R_A_BASE = 9      # r9..r16  -> A0..A7 (r16 = active SP)
R_SR = 17         # 16-bit Status Register (bits 4:0 = X N Z V C)
R_ALT_SP = 18     # shadow USP (when S=1) or SSP (when S=0)
R_NEXT_PC = 19    # next guest PC output at block exit
R_RETIRED = 20    # retired guest instruction count at block exit
R_WIN_VA = 21     # guest RAM base (state.ram_base)
R_WIN_SZ = 22     # guest RAM length (len(state.ram))
R_WIN_OFF = 23    # guest RAM buffer offset (0 for flat RAM)
R_ADDR_MASK = 24  # 0xFFFFFFFF or 0x00FFFFFF (original 68000 24-bit bus)

# Scratch register pools (completely disjoint from architectural state r1..r24!)
T0, T1, T2, T3, T4, T5, T6, T7 = 25, 26, 27, 28, 29, 30, 31, 32
T8, T9, T10, T11, T12, T13, T14, T15 = 33, 34, 35, 36, 37, 38, 39, 40
M0, M1, M2, M3, M4, M5, M6, M7, M8, M9 = 41, 42, 43, 44, 45, 46, 47, 48, 49, 50
F0, F1, F2, F3, F4, F5, F6, F7 = 51, 52, 53, 54, 55, 56, 57, 58
R_EA_ADDR = 59

_M68K_INIT_MASK = sum(1 << r for r in range(1, 25))


def R_D(n: int) -> int:
    return R_D_BASE + n


def R_A(n: int) -> int:
    return R_A_BASE + n


# --- Low-level TM5800 Native Codegen Helpers ---

def _mov(p: Program, dst: int, src: int) -> None:
    if dst != src:
        p.alu(rr(0x100, dst, src, 63))


def _load_const(p: Program, dst: int, val: int) -> None:
    v = val & MASK32
    if v == 0:
        p.alu(imm(0x103, dst, 63, 0))
    elif -128 <= (v - 0x100000000 if v >= 0x80000000 else v) <= 127:
        p.alu(imm(0x103, dst, 63, v & 0xFF))
    else:
        p.long(dst, 63, v)


def _and_const(p: Program, dst: int, src: int, mask: int) -> None:
    m = mask & MASK32
    if m == MASK32:
        _mov(p, dst, src)
    elif 0 <= m <= 127:
        p.alu(imm(0x123, dst, src, m))
    else:
        p.alu(imm(0x1A3, dst, src, 0), m)


def _or_const(p: Program, dst: int, src: int, val: int) -> None:
    v = val & MASK32
    if v == 0:
        _mov(p, dst, src)
    elif 0 <= v <= 127:
        p.alu(imm(0x13B, dst, src, v))
    else:
        p.alu(imm(0x1BB, dst, src, 0), v)


def _add_const(p: Program, dst: int, src: int, val: int) -> None:
    sv = val & MASK32
    if sv == 0:
        _mov(p, dst, src)
    elif sv < 128 or sv >= 0xFFFFFF80:
        p.alu(imm(0x103, dst, src, sv & 0xFF))
    else:
        p.long(dst, src, sv)


def _emit_fault(p: Program, lbl: str) -> None:
    """Emit an unaligned ld.ram at `lbl` to trigger speculative TM5 rollback."""
    p.label(lbl)
    p.alu(imm(0x103, M9, 63, 1))
    p.memory(rr(0x50, 62, 20, M9))


def _emit_sext(p: Program, dst: int, src: int, bits: int) -> None:
    """Branchless sign-extend `bits` (8 or 16) from `src` into 32-bit `dst`."""
    _and_const(p, dst, src, (1 << bits) - 1)
    p.alu(imm(0x09B, M8, dst, bits - 1))   # sign bit (0 or 1)
    p.alu(imm(0x093, M8, M8, bits))        # 0 or (1 << bits)
    p.alu(rr(0x130, dst, dst, M8))         # dst - sign_val


def _emit_mask_size(p: Program, dst: int, src: int, size: int) -> None:
    _and_const(p, dst, src, size_mask(size))


def _emit_write_d(p: Program, reg: int, size: int, r_val: int) -> None:
    """Write `.B`/`.W`/`.L` into Dn, strictly preserving upper bits for `.B`/`.W`."""
    rd = R_D(reg)
    if size == 4:
        _mov(p, rd, r_val)
    elif size == 2:
        _and_const(p, M7, rd, 0xFFFF0000)
        _and_const(p, M8, r_val, 0xFFFF)
        p.alu(rr(0x138, rd, M7, M8))
    elif size == 1:
        _and_const(p, M7, rd, 0xFFFFFF00)
        _and_const(p, M8, r_val, 0xFF)
        p.alu(rr(0x138, rd, M7, M8))
    else:
        raise ValueError(f"bad size {size}")


def _emit_bswap16(p: Program, dst: int, src: int) -> None:
    """Byte-swap low 16 bits of `src` -> zero-extended 16-bit result in `dst`."""
    _and_const(p, M7, src, 0xFF)
    p.alu(imm(0x093, M7, M7, 8))           # (src & 0xFF) << 8
    p.alu(imm(0x09B, M8, src, 8))
    _and_const(p, M8, M8, 0xFF)            # (src >> 8) & 0xFF
    p.alu(rr(0x138, dst, M7, M8))


def _emit_bswap32(p: Program, dst: int, src: int) -> None:
    """Native 5-bundle TM5800 32-bit byte-swap using `0x0A3` (roli)."""
    _and_const(p, M7, src, 0x00FF00FF)
    p.alu(imm(0x093, M7, M7, 8))           # ((src & 0x00FF00FF) << 8)
    p.alu(imm(0x09B, M8, src, 8))
    _and_const(p, M8, M8, 0x00FF00FF)      # ((src >> 8) & 0x00FF00FF)
    p.alu(rr(0x138, dst, M7, M8))          # adjacent bytes swapped in each 16-bit half
    p.alu(imm(0x0A3, dst, dst, 16))        # roli 16 -> full 32-bit bswap!


def _emit_addr_check(p: Program, r_addr: int, size: int, fault_lbl: str, pfx: str) -> None:
    """Check 68000 alignment (even for W/L) and RAM window bounds; leaves:
    M0 = ram_addr, M1 = aligned (ram_addr & ~3), M2 = lane (ram_addr & 3)."""
    p.alu(rr(0x120, M0, r_addr, R_ADDR_MASK))  # masked = addr & addr_mask
    if size > 1:
        p.alu(imm(0x163, 62, M0, 1))           # test odd address
        p.br_cc(TM5_CC_NE, fault_lbl)          # odd W/L -> Address Error rollback!
    p.alu(rr(0x130, M0, M0, R_WIN_VA))         # off = masked - win_va
    p.alu(rr(0x170, 62, M0, R_WIN_SZ))         # off <u win_sz?
    p.br_cc(TM5_CC_AE, fault_lbl)
    p.alu(imm(0x103, M3, M0, size))            # end = off + size
    p.alu(rr(0x170, 62, M3, M0))               # wrap check: end <u off?
    p.br_cc(TM5_CC_B, fault_lbl)
    p.alu(rr(0x170, 62, R_WIN_SZ, M3))         # win_sz <u end?
    p.br_cc(TM5_CC_B, fault_lbl)
    p.alu(rr(0x100, M0, M0, R_WIN_OFF))        # ram_addr = off + win_off
    p.alu(imm(0x123, M1, M0, -4))              # aligned = ram_addr & ~3
    p.alu(imm(0x123, M2, M0, 3))               # lane = ram_addr & 3


def _emit_be_load(p: Program, r_addr: int, size: int, dst: int, fault_lbl: str, pfx: str) -> None:
    """Native TM5 big-endian memory load (`.B`, `.W`, `.L` including `addr & 3 == 2`)."""
    _emit_addr_check(p, r_addr, size, fault_lbl, pfx)
    if size == 1:
        p.memory(rr(0x50, M4, 20, M1))
        p.alu(imm(0x163, 62, M2, 1))
        p.br_cc(TM5_CC_E, f"{pfx}_b0")
        p.alu(imm(0x09B, M4, M4, 8))
        p.label(f"{pfx}_b0")
        p.alu(imm(0x163, 62, M2, 2))
        p.br_cc(TM5_CC_E, f"{pfx}_b1")
        p.alu(imm(0x09B, M4, M4, 16))
        p.label(f"{pfx}_b1")
        _and_const(p, dst, M4, 0xFF)
    elif size == 2:
        p.memory(rr(0x50, M4, 20, M1))
        p.alu(imm(0x163, 62, M2, 2))
        p.br_cc(TM5_CC_E, f"{pfx}_w0")
        p.alu(imm(0x09B, M4, M4, 16))
        p.label(f"{pfx}_w0")
        _emit_bswap16(p, dst, M4)
    elif size == 4:
        p.memory(rr(0x50, M4, 20, M1))
        p.alu(imm(0x163, 62, M2, 2))
        p.br_cc(TM5_CC_NE, f"{pfx}_l2")
        # 4-byte aligned fast path
        _emit_bswap32(p, dst, M4)
        p.br(f"{pfx}_ldone")
        # 2-byte aligned path (addr & 3 == 2): legal on 68000 16-bit bus!
        p.label(f"{pfx}_l2")
        p.alu(imm(0x103, M3, M1, 4))
        p.memory(rr(0x50, M5, 20, M3))
        p.alu(imm(0x09B, M4, M4, 16))
        _emit_bswap16(p, M6, M4)               # high 16 bits in BE order
        p.alu(imm(0x093, M6, M6, 16))
        _emit_bswap16(p, M5, M5)               # low 16 bits in BE order
        p.alu(rr(0x138, dst, M6, M5))
        p.label(f"{pfx}_ldone")
    else:
        raise ValueError(f"bad load size {size}")


def _emit_be_store(p: Program, r_addr: int, size: int, r_val: int, fault_lbl: str, pfx: str) -> None:
    """Native TM5 big-endian memory store (`.B`, `.W`, `.L` including `addr & 3 == 2`)."""
    _emit_addr_check(p, r_addr, size, fault_lbl, pfx)
    if size == 1:
        p.memory(rr(0x50, M4, 20, M1))
        _and_const(p, M5, r_val, 0xFF)
        _load_const(p, M6, 0xFF)
        p.alu(imm(0x163, 62, M2, 1))
        p.br_cc(TM5_CC_E, f"{pfx}_sb0")
        p.alu(imm(0x093, M5, M5, 8))
        p.alu(imm(0x093, M6, M6, 8))
        p.label(f"{pfx}_sb0")
        p.alu(imm(0x163, 62, M2, 2))
        p.br_cc(TM5_CC_E, f"{pfx}_sb1")
        p.alu(imm(0x093, M5, M5, 16))
        p.alu(imm(0x093, M6, M6, 16))
        p.label(f"{pfx}_sb1")
        p.alu(rr(0x110, M4, M4, M6))           # old & ~mask
        p.alu(rr(0x138, M4, M4, M5))           # | shifted byte
        p.memory(rr(0x44, 28, M4, M1))
    elif size == 2:
        _emit_bswap16(p, M5, r_val)
        p.memory(rr(0x50, M4, 20, M1))
        p.alu(imm(0x163, 62, M2, 2))
        p.br_cc(TM5_CC_NE, f"{pfx}_sw2")
        _and_const(p, M4, M4, 0xFFFF0000)
        p.alu(rr(0x138, M4, M4, M5))
        p.br(f"{pfx}_swst")
        p.label(f"{pfx}_sw2")
        _and_const(p, M4, M4, 0x0000FFFF)
        p.alu(imm(0x093, M5, M5, 16))
        p.alu(rr(0x138, M4, M4, M5))
        p.label(f"{pfx}_swst")
        p.memory(rr(0x44, 28, M4, M1))
    elif size == 4:
        p.alu(imm(0x163, 62, M2, 2))
        p.br_cc(TM5_CC_NE, f"{pfx}_sl2")
        # 4-byte aligned fast path
        _emit_bswap32(p, M5, r_val)
        p.memory(rr(0x44, 28, M5, M1))
        p.br(f"{pfx}_sldone")
        # 2-byte aligned path (addr & 3 == 2)
        p.label(f"{pfx}_sl2")
        p.alu(imm(0x09B, M6, r_val, 16))       # high 16 bits -> goes into upper half of [M1]
        _emit_bswap16(p, M5, M6)
        p.alu(imm(0x093, M5, M5, 16))
        p.memory(rr(0x50, M4, 20, M1))
        _and_const(p, M4, M4, 0x0000FFFF)
        p.alu(rr(0x138, M4, M4, M5))
        p.memory(rr(0x44, 28, M4, M1))
        # low 16 bits -> goes into lower half of [M1 + 4]
        _emit_bswap16(p, M5, r_val)
        p.alu(imm(0x103, M3, M1, 4))
        p.memory(rr(0x50, M4, 20, M3))
        _and_const(p, M4, M4, 0xFFFF0000)
        p.alu(rr(0x138, M4, M4, M5))
        p.memory(rr(0x44, 28, M4, M3))
        p.label(f"{pfx}_sldone")
    else:
        raise ValueError(f"bad store size {size}")


# --- Native TM5800 Flag & Condition Helpers ---

def _emit_flags_logic(p: Program, r_res: int, size: int, pfx: str) -> None:
    """Update CCR: X unchanged, N/Z from result, V=0, C=0."""
    bits = size * 8
    _emit_mask_size(p, F0, r_res, size)
    _and_const(p, R_SR, R_SR, 0xFFF0)          # preserve SR[15:5] and X (bit 4)
    p.alu(imm(0x09B, F1, F0, bits - 1))        # N bit (0 or 1)
    p.alu(imm(0x093, F1, F1, 3))               # bit 3 = SR_N
    p.alu(rr(0x138, R_SR, R_SR, F1))
    p.alu(imm(0x173, 62, F0, 0))
    p.br_cc(TM5_CC_NE, f"{pfx}_nz")
    p.alu(imm(0x13B, R_SR, R_SR, 4))           # bit 2 = SR_Z
    p.label(f"{pfx}_nz")


def _emit_flags_add(
    p: Program,
    r_d: int,
    r_s: int,
    r_res: int,
    size: int,
    pfx: str,
    *,
    x_in_reg: int | None = None,
    sticky_z: bool = False,
) -> None:
    """Compute exact 68000 ADD/ADDX flags (X, N, Z, V, C) natively into R_SR."""
    bits = size * 8
    _emit_mask_size(p, F0, r_d, size)
    _emit_mask_size(p, F1, r_s, size)
    _emit_mask_size(p, F2, r_res, size)

    # Carry / Extend -> F3 (0 or 1)
    if size < 4:
        p.alu(rr(0x100, F3, F0, F1))
        if x_in_reg is not None:
            p.alu(rr(0x100, F3, F3, x_in_reg))
        p.alu(imm(0x09B, F3, F3, bits))
    else:
        p.alu(imm(0x103, F3, 63, 0))
        if x_in_reg is None:
            p.alu(rr(0x170, 62, F2, F0))       # carry iff res <u d
            p.br_cc(TM5_CC_AE, f"{pfx}_nc")
            p.alu(imm(0x103, F3, 63, 1))
            p.label(f"{pfx}_nc")
        else:
            p.alu(rr(0x100, F4, F0, F1))       # sum1 = d + s
            p.alu(rr(0x170, 62, F4, F0))       # c1: sum1 <u d
            p.br_cc(TM5_CC_B, f"{pfx}_c1")
            p.alu(rr(0x170, 62, F2, F4))       # c2: res <u sum1
            p.br_cc(TM5_CC_AE, f"{pfx}_nc")
            p.label(f"{pfx}_c1")
            p.alu(imm(0x103, F3, 63, 1))
            p.label(f"{pfx}_nc")

    # Overflow V = ((~(d ^ s) & (d ^ res)) >> (bits - 1)) & 1 -> F4
    p.alu(rr(0x118, F4, F0, F1))               # d ^ s
    p.alu(rr(0x118, F5, F0, F2))               # d ^ res
    p.alu(rr(0x110, F4, F5, F4))               # (d ^ res) & ~(d ^ s)
    p.alu(imm(0x09B, F4, F4, bits - 1))
    p.alu(imm(0x123, F4, F4, 1))
    p.alu(imm(0x093, F4, F4, 1))               # bit 1 = SR_V

    # Negative N -> F5
    p.alu(imm(0x09B, F5, F2, bits - 1))
    p.alu(imm(0x093, F5, F5, 3))               # bit 3 = SR_N

    # X | C from F3 -> F6
    p.alu(imm(0x093, F6, F3, 4))               # bit 4 = SR_X
    p.alu(rr(0x138, F6, F6, F3))               # bit 0 = SR_C

    # Zero Z -> F7
    if sticky_z:
        p.alu(imm(0x123, F7, R_SR, 4))         # keep previous Z
        p.alu(imm(0x173, 62, F2, 0))
        p.br_cc(TM5_CC_E, f"{pfx}_zdone")
        p.alu(imm(0x103, F7, 63, 0))
        p.label(f"{pfx}_zdone")
    else:
        p.alu(imm(0x103, F7, 63, 0))
        p.alu(imm(0x173, 62, F2, 0))
        p.br_cc(TM5_CC_NE, f"{pfx}_zdone")
        p.alu(imm(0x103, F7, 63, 4))
        p.label(f"{pfx}_zdone")

    _and_const(p, R_SR, R_SR, 0xFFE0)          # clear X, N, Z, V, C
    p.alu(rr(0x138, R_SR, R_SR, F6))
    p.alu(rr(0x138, R_SR, R_SR, F5))
    p.alu(rr(0x138, R_SR, R_SR, F4))
    p.alu(rr(0x138, R_SR, R_SR, F7))


def _emit_flags_sub(
    p: Program,
    r_d: int,
    r_s: int,
    r_res: int,
    size: int,
    pfx: str,
    *,
    x_in_reg: int | None = None,
    set_x: bool = True,
    sticky_z: bool = False,
) -> None:
    """Compute exact 68000 SUB/CMP/NEG/SUBX/NEGX flags natively into R_SR."""
    bits = size * 8
    _emit_mask_size(p, F0, r_d, size)
    _emit_mask_size(p, F1, r_s, size)
    _emit_mask_size(p, F2, r_res, size)

    # Borrow C -> F3 (0 or 1)
    p.alu(imm(0x103, F3, 63, 0))
    if x_in_reg is None:
        p.alu(rr(0x170, 62, F0, F1))           # borrow iff d <u s
        p.br_cc(TM5_CC_AE, f"{pfx}_nb")
        p.alu(imm(0x103, F3, 63, 1))
        p.label(f"{pfx}_nb")
    else:
        p.alu(rr(0x170, 62, F0, F1))           # b1: d <u s
        p.br_cc(TM5_CC_B, f"{pfx}_b1")
        p.alu(rr(0x130, F4, F0, F1))           # diff1 = d - s (exact since d >=u s)
        p.alu(rr(0x170, 62, F4, x_in_reg))     # b2: diff1 <u x_in
        p.br_cc(TM5_CC_AE, f"{pfx}_nb")
        p.label(f"{pfx}_b1")
        p.alu(imm(0x103, F3, 63, 1))
        p.label(f"{pfx}_nb")

    # Overflow V = (((d ^ s) & (d ^ res)) >> (bits - 1)) & 1 -> F4
    p.alu(rr(0x118, F4, F0, F1))
    p.alu(rr(0x118, F5, F0, F2))
    p.alu(rr(0x120, F4, F4, F5))
    p.alu(imm(0x09B, F4, F4, bits - 1))
    p.alu(imm(0x123, F4, F4, 1))
    p.alu(imm(0x093, F4, F4, 1))

    # Negative N -> F5
    p.alu(imm(0x09B, F5, F2, bits - 1))
    p.alu(imm(0x093, F5, F5, 3))

    # Zero Z -> F7
    if sticky_z:
        p.alu(imm(0x123, F7, R_SR, 4))
        p.alu(imm(0x173, 62, F2, 0))
        p.br_cc(TM5_CC_E, f"{pfx}_zdone")
        p.alu(imm(0x103, F7, 63, 0))
        p.label(f"{pfx}_zdone")
    else:
        p.alu(imm(0x103, F7, 63, 0))
        p.alu(imm(0x173, 62, F2, 0))
        p.br_cc(TM5_CC_NE, f"{pfx}_zdone")
        p.alu(imm(0x103, F7, 63, 4))
        p.label(f"{pfx}_zdone")

    if set_x:
        p.alu(imm(0x093, F6, F3, 4))
        p.alu(rr(0x138, F6, F6, F3))
        _and_const(p, R_SR, R_SR, 0xFFE0)
    else:
        _mov(p, F6, F3)
        _and_const(p, R_SR, R_SR, 0xFFF0)      # preserve X!
    p.alu(rr(0x138, R_SR, R_SR, F6))
    p.alu(rr(0x138, R_SR, R_SR, F5))
    p.alu(rr(0x138, R_SR, R_SR, F4))
    p.alu(rr(0x138, R_SR, R_SR, F7))


def _emit_eval_cc(p: Program, cc: int, dst: int) -> None:
    """Branchlessly evaluate Motorola 68000 condition `cc` (0..15) from R_SR -> `dst` (0 or 1)."""
    if cc == 0:    # T
        p.alu(imm(0x103, dst, 63, 1))
    elif cc == 1:  # F
        p.alu(imm(0x103, dst, 63, 0))
    elif cc == 2:  # HI: !C & !Z -> ((SR & 5) == 0)
        p.alu(imm(0x123, F0, R_SR, 1))
        p.alu(imm(0x09B, F1, R_SR, 2))
        p.alu(imm(0x123, F1, F1, 1))
        p.alu(rr(0x138, F0, F0, F1))           # C | Z
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))         # 1 - (C|Z)
    elif cc == 3:  # LS: C | Z
        p.alu(imm(0x123, F0, R_SR, 1))
        p.alu(imm(0x09B, F1, R_SR, 2))
        p.alu(imm(0x123, F1, F1, 1))
        p.alu(rr(0x138, dst, F0, F1))
    elif cc == 4:  # CC: !C
        p.alu(imm(0x123, F0, R_SR, 1))
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))
    elif cc == 5:  # CS: C
        p.alu(imm(0x123, dst, R_SR, 1))
    elif cc == 6:  # NE: !Z
        p.alu(imm(0x09B, F0, R_SR, 2))
        p.alu(imm(0x123, F0, F0, 1))
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))
    elif cc == 7:  # EQ: Z
        p.alu(imm(0x09B, dst, R_SR, 2))
        p.alu(imm(0x123, dst, dst, 1))
    elif cc == 8:  # VC: !V
        p.alu(imm(0x09B, F0, R_SR, 1))
        p.alu(imm(0x123, F0, F0, 1))
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))
    elif cc == 9:  # VS: V
        p.alu(imm(0x09B, dst, R_SR, 1))
        p.alu(imm(0x123, dst, dst, 1))
    elif cc == 10:  # PL: !N
        p.alu(imm(0x09B, F0, R_SR, 3))
        p.alu(imm(0x123, F0, F0, 1))
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))
    elif cc == 11:  # MI: N
        p.alu(imm(0x09B, dst, R_SR, 3))
        p.alu(imm(0x123, dst, dst, 1))
    elif cc == 12:  # GE: N == V
        p.alu(imm(0x09B, F0, R_SR, 3))
        p.alu(imm(0x09B, F1, R_SR, 1))
        p.alu(rr(0x118, F0, F0, F1))
        p.alu(imm(0x123, F0, F0, 1))
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))
    elif cc == 13:  # LT: N != V
        p.alu(imm(0x09B, F0, R_SR, 3))
        p.alu(imm(0x09B, F1, R_SR, 1))
        p.alu(rr(0x118, dst, F0, F1))
        p.alu(imm(0x123, dst, dst, 1))
    elif cc == 14:  # GT: !Z & (N == V)
        p.alu(imm(0x09B, F0, R_SR, 3))
        p.alu(imm(0x09B, F1, R_SR, 1))
        p.alu(rr(0x118, F0, F0, F1))           # N ^ V
        p.alu(imm(0x09B, F1, R_SR, 2))         # Z
        p.alu(rr(0x138, F0, F0, F1))           # Z | (N ^ V)
        p.alu(imm(0x123, F0, F0, 1))
        p.alu(imm(0x103, dst, 63, 1))
        p.alu(rr(0x130, dst, dst, F0))
    elif cc == 15:  # LE: Z | (N != V)
        p.alu(imm(0x09B, F0, R_SR, 3))
        p.alu(imm(0x09B, F1, R_SR, 1))
        p.alu(rr(0x118, F0, F0, F1))
        p.alu(imm(0x09B, F1, R_SR, 2))
        p.alu(rr(0x138, dst, F0, F1))
        p.alu(imm(0x123, dst, dst, 1))
    else:
        raise ValueError(f"bad cc {cc}")


def _emit_set_sr(p: Program, r_new_sr: int, pfx: str) -> None:
    """Write `r_new_sr & SR_MASK` into R_SR, swapping A7 <-> ALT_SP if S bit toggles."""
    _and_const(p, F0, r_new_sr, SR_MASK)
    p.alu(rr(0x118, F1, R_SR, F0))             # changed bits
    _and_const(p, F1, F1, SR_S)
    p.alu(imm(0x173, 62, F1, 0))
    p.br_cc(TM5_CC_E, f"{pfx}_noswap")
    _mov(p, F2, R_A(7))
    _mov(p, R_A(7), R_ALT_SP)
    _mov(p, R_ALT_SP, F2)
    p.label(f"{pfx}_noswap")
    _mov(p, R_SR, F0)


def _emit_require_supervisor(p: Program, fault_lbl: str) -> None:
    _and_const(p, F0, R_SR, SR_S)
    p.alu(imm(0x173, 62, F0, 0))
    p.br_cc(TM5_CC_E, fault_lbl)


# --- Native TM5800 Effective Address Lowering ---

def _step_amt(reg: int, size: int) -> int:
    return 2 if (size == 1 and reg == 7) else size


def _emit_ea_addr(p: Program, ea: EA, size: int, dst: int) -> None:
    """Compute memory effective address into `dst`, applying (An)+ or -(An) side-effects."""
    m, r = ea.mode, ea.reg
    if m == 2:
        _mov(p, dst, R_A(r))
    elif m == 3:
        _mov(p, dst, R_A(r))
        _add_const(p, R_A(r), R_A(r), _step_amt(r, size))
    elif m == 4:
        _add_const(p, R_A(r), R_A(r), -_step_amt(r, size))
        _mov(p, dst, R_A(r))
    elif m == 5:
        _add_const(p, dst, R_A(r), ea.disp)
    elif m == 6:
        idx_r = R_A(ea.idx_reg) if ea.idx_is_addr else R_D(ea.idx_reg)
        if ea.idx_long:
            _mov(p, M6, idx_r)
        else:
            _emit_sext(p, M6, idx_r, 16)
        p.alu(rr(0x100, dst, R_A(r), M6))
        _add_const(p, dst, dst, ea.disp)
    elif m == 7:
        if r in (0, 1):
            _load_const(p, dst, ea.disp)
        elif r == 2:
            _load_const(p, dst, (ea.ext_pc + ea.disp) & MASK32)
        elif r == 3:
            idx_r = R_A(ea.idx_reg) if ea.idx_is_addr else R_D(ea.idx_reg)
            if ea.idx_long:
                _mov(p, M6, idx_r)
            else:
                _emit_sext(p, M6, idx_r, 16)
            _add_const(p, dst, M6, (ea.ext_pc + ea.disp) & MASK32)
        else:
            raise ValueError(f"not a memory EA: {ea}")
    else:
        raise ValueError(f"not a memory EA: {ea}")


def _emit_read_ea(p: Program, ea: EA, size: int, dst: int, fault_lbl: str, pfx: str, *, save_addr: bool = False) -> None:
    if ea.mode == 0:
        _emit_mask_size(p, dst, R_D(ea.reg), size)
    elif ea.mode == 1:
        _emit_mask_size(p, dst, R_A(ea.reg), size)
    elif ea.mode == 7 and ea.reg == 4:
        _load_const(p, dst, ea.disp & size_mask(size))
    else:
        addr_reg = R_EA_ADDR if save_addr else T14
        _emit_ea_addr(p, ea, size, addr_reg)
        _emit_be_load(p, addr_reg, size, dst, fault_lbl, pfx)


def _emit_write_ea(p: Program, ea: EA, size: int, r_val: int, fault_lbl: str, pfx: str, *, use_saved_addr: bool = False) -> None:
    if ea.mode == 0:
        _emit_write_d(p, ea.reg, size, r_val)
    elif ea.mode == 1:
        if size == 2:
            _emit_sext(p, R_A(ea.reg), r_val, 16)
        else:
            _mov(p, R_A(ea.reg), r_val)
    else:
        if use_saved_addr:
            addr_reg = R_EA_ADDR
        else:
            addr_reg = T14
            _emit_ea_addr(p, ea, size, addr_reg)
        _emit_be_store(p, addr_reg, size, r_val, fault_lbl, pfx)


# --- Native TM5800 Shift/Rotate, Multiply, and Divide Lowering ---

def _emit_shift_native(p: Program, name: str, r_val: int, r_cnt: int, size: int, r_out: int, pfx: str) -> None:
    """Emit exact Motorola 68000 shift/rotate natively in TM5 bundles; updates `r_out` and `R_SR`."""
    bits = size * 8
    mask = size_mask(size)
    sign_bit = 1 << (bits - 1)
    # T5=val, T6=cnt, T7=c, T8=x, T9=ovf, T10=tmp, T11=sign_mask
    _emit_mask_size(p, T5, r_val, size)
    _and_const(p, T6, r_cnt, 63)
    p.alu(imm(0x09B, T8, R_SR, 4))
    p.alu(imm(0x123, T8, T8, 1))               # x = old X
    p.alu(imm(0x103, T7, 63, 0))               # c = 0
    p.alu(imm(0x103, T9, 63, 0))               # ovf = 0
    _load_const(p, T11, sign_bit)

    # Handle cnt == 0
    p.alu(imm(0x173, 62, T6, 0))
    p.br_cc(TM5_CC_NE, f"{pfx}_loop")
    if name in ("roxl", "roxr"):
        _mov(p, T7, T8)                        # C = X when cnt == 0 for ROXL/ROXR!
    p.br(f"{pfx}_flags")

    p.label(f"{pfx}_loop")
    if name == "asl":
        p.alu(rr(0x120, T10, T5, T11))         # old_sign = v & sign
        p.alu(imm(0x09B, T7, T5, bits - 1))
        p.alu(imm(0x123, T7, T7, 1))           # c = old MSB
        _mov(p, T8, T7)                        # x = c
        p.alu(imm(0x093, T5, T5, 1))
        _and_const(p, T5, T5, mask)
        p.alu(rr(0x120, T12, T5, T11))         # new_sign = v & sign
        p.alu(rr(0x170, 62, T10, T12))
        p.br_cc(TM5_CC_E, f"{pfx}_noovf")
        p.alu(imm(0x103, T9, 63, 1))           # ovf = 1
        p.label(f"{pfx}_noovf")
    elif name == "asr":
        p.alu(rr(0x120, T10, T5, T11))         # sbit = v & sign
        p.alu(imm(0x123, T7, T5, 1))           # c = v & 1
        _mov(p, T8, T7)
        p.alu(imm(0x09B, T5, T5, 1))
        p.alu(rr(0x138, T5, T5, T10))
    elif name == "lsl":
        p.alu(imm(0x09B, T7, T5, bits - 1))
        p.alu(imm(0x123, T7, T7, 1))
        _mov(p, T8, T7)
        p.alu(imm(0x093, T5, T5, 1))
        _and_const(p, T5, T5, mask)
    elif name == "lsr":
        p.alu(imm(0x123, T7, T5, 1))
        _mov(p, T8, T7)
        p.alu(imm(0x09B, T5, T5, 1))
    elif name == "rol":
        p.alu(imm(0x09B, T7, T5, bits - 1))
        p.alu(imm(0x123, T7, T7, 1))
        p.alu(imm(0x093, T5, T5, 1))
        p.alu(rr(0x138, T5, T5, T7))
        _and_const(p, T5, T5, mask)
    elif name == "ror":
        p.alu(imm(0x123, T7, T5, 1))
        p.alu(imm(0x09B, T5, T5, 1))
        p.alu(imm(0x093, T10, T7, bits - 1))
        p.alu(rr(0x138, T5, T5, T10))
    elif name == "roxl":
        p.alu(imm(0x09B, T10, T5, bits - 1))
        p.alu(imm(0x123, T10, T10, 1))         # new_c = old MSB
        p.alu(imm(0x093, T5, T5, 1))
        p.alu(rr(0x138, T5, T5, T8))           # shift in old X
        _and_const(p, T5, T5, mask)
        _mov(p, T8, T10)
        _mov(p, T7, T10)
    elif name == "roxr":
        p.alu(imm(0x123, T10, T5, 1))          # new_c = old LSB
        p.alu(imm(0x09B, T5, T5, 1))
        p.alu(imm(0x093, T12, T8, bits - 1))   # old X -> MSB
        p.alu(rr(0x138, T5, T5, T12))
        _mov(p, T8, T10)
        _mov(p, T7, T10)

    p.alu(imm(0x103, T6, T6, -1))
    p.alu(imm(0x173, 62, T6, 0))
    p.br_cc(TM5_CC_NE, f"{pfx}_loop")

    p.label(f"{pfx}_flags")
    _mov(p, r_out, T5)
    # Assemble CCR: X(T8<<4) | N((T5>>(bits-1))<<3) | Z((T5==0)<<2) | V(T9<<1) | C(T7)
    _and_const(p, R_SR, R_SR, 0xFFE0)
    p.alu(imm(0x093, F0, T8, 4))
    p.alu(rr(0x138, R_SR, R_SR, F0))
    p.alu(imm(0x09B, F1, T5, bits - 1))
    p.alu(imm(0x093, F1, F1, 3))
    p.alu(rr(0x138, R_SR, R_SR, F1))
    p.alu(imm(0x093, F2, T9, 1))
    p.alu(rr(0x138, R_SR, R_SR, F2))
    p.alu(rr(0x138, R_SR, R_SR, T7))
    p.alu(imm(0x173, 62, T5, 0))
    p.br_cc(TM5_CC_NE, f"{pfx}_nz")
    p.alu(imm(0x13B, R_SR, R_SR, 4))
    p.label(f"{pfx}_nz")


def _emit_mul16_native(p: Program, signed_mul: bool, r_a: int, r_b: int, r_dst: int, pfx: str) -> None:
    """Emit native TM5 16x16->32 MULU/MULS loop into `r_dst`, updating N/Z/V=0/C=0."""
    # T5=a, T6=b, T7=acc, T8=cnt, T9=neg_sign
    if signed_mul:
        _emit_sext(p, T5, r_a, 16)
        _emit_sext(p, T6, r_b, 16)
        p.alu(rr(0x118, T9, T5, T6))
        p.alu(imm(0x09B, T9, T9, 31))          # result sign = (a < 0) ^ (b < 0)
        p.alu(imm(0x173, 62, T5, 0))
        p.br_cc(TM5_CC_GE, f"{pfx}_ap")
        p.alu(rr(0x130, T5, 63, T5))
        p.label(f"{pfx}_ap")
        p.alu(imm(0x173, 62, T6, 0))
        p.br_cc(TM5_CC_GE, f"{pfx}_bp")
        p.alu(rr(0x130, T6, 63, T6))
        p.label(f"{pfx}_bp")
    else:
        _and_const(p, T5, r_a, 0xFFFF)
        _and_const(p, T6, r_b, 0xFFFF)

    p.alu(imm(0x103, T7, 63, 0))
    p.alu(imm(0x103, T8, 63, 16))
    p.label(f"{pfx}_mloop")
    p.alu(imm(0x163, 62, T6, 1))
    p.br_cc(TM5_CC_E, f"{pfx}_mskip")
    p.alu(rr(0x100, T7, T7, T5))
    p.label(f"{pfx}_mskip")
    p.alu(imm(0x093, T5, T5, 1))
    p.alu(imm(0x09B, T6, T6, 1))
    p.alu(imm(0x103, T8, T8, -1))
    p.alu(imm(0x173, 62, T8, 0))
    p.br_cc(TM5_CC_NE, f"{pfx}_mloop")

    if signed_mul:
        p.alu(imm(0x173, 62, T9, 0))
        p.br_cc(TM5_CC_E, f"{pfx}_mdone")
        p.alu(rr(0x130, T7, 63, T7))
        p.label(f"{pfx}_mdone")

    _mov(p, r_dst, T7)
    _emit_flags_logic(p, r_dst, 4, f"{pfx}_f")


def _emit_div16_native(p: Program, signed_div: bool, r_dividend: int, r_divisor: int, r_dn: int, fault_lbl: str, pfx: str) -> None:
    """Emit native TM5 32/16->(16r:16q) DIVU/DIVS loop; traps Zero Divide via `fault_lbl`."""
    # Check divisor == 0
    _and_const(p, T6, r_divisor, 0xFFFF)
    p.alu(imm(0x173, 62, T6, 0))
    p.br_cc(TM5_CC_E, fault_lbl)

    # T5=abs_n, T6=abs_d, T7=q, T8=r, T9=cnt, T10=sn, T11=sd, T12=bit
    _mov(p, T5, r_dividend)
    if signed_div:
        _emit_sext(p, T6, T6, 16)
        p.alu(imm(0x09B, T10, T5, 31))         # sn
        p.alu(imm(0x09B, T11, T6, 31))         # sd
        p.alu(imm(0x173, 62, T5, 0))
        p.br_cc(TM5_CC_GE, f"{pfx}_np")
        p.alu(rr(0x130, T5, 63, T5))
        p.label(f"{pfx}_np")
        p.alu(imm(0x173, 62, T6, 0))
        p.br_cc(TM5_CC_GE, f"{pfx}_dp")
        p.alu(rr(0x130, T6, 63, T6))
        p.label(f"{pfx}_dp")

    # 32-iteration restoring division -> T7=abs_q, T8=abs_r
    p.alu(imm(0x103, T7, 63, 0))
    p.alu(imm(0x103, T8, 63, 0))
    p.alu(imm(0x103, T9, 63, 32))
    p.label(f"{pfx}_dloop")
    p.alu(imm(0x09B, T12, T5, 31))
    p.alu(imm(0x093, T5, T5, 1))
    p.alu(imm(0x093, T8, T8, 1))
    p.alu(rr(0x138, T8, T8, T12))
    p.alu(imm(0x093, T7, T7, 1))
    p.alu(rr(0x170, 62, T8, T6))               # r <u d?
    p.br_cc(TM5_CC_B, f"{pfx}_dlt")
    p.alu(rr(0x130, T8, T8, T6))
    p.alu(imm(0x13B, T7, T7, 1))
    p.label(f"{pfx}_dlt")
    p.alu(imm(0x103, T9, T9, -1))
    p.alu(imm(0x173, 62, T9, 0))
    p.br_cc(TM5_CC_NE, f"{pfx}_dloop")

    if signed_div:
        p.alu(rr(0x118, T12, T10, T11))        # q_neg = sn ^ sd
        p.alu(imm(0x173, 62, T12, 0))
        p.br_cc(TM5_CC_E, f"{pfx}_qpos")
        # q negative: valid iff abs_q <= 32768
        _load_const(p, T13, 32768)
        p.alu(rr(0x170, 62, T13, T7))          # 32768 <u abs_q -> overflow!
        p.br_cc(TM5_CC_B, f"{pfx}_ovf")
        p.alu(rr(0x130, T7, 63, T7))           # q = -abs_q
        p.br(f"{pfx}_rsign")
        p.label(f"{pfx}_qpos")
        # q positive: valid iff abs_q <= 32767
        _load_const(p, T13, 32767)
        p.alu(rr(0x170, 62, T13, T7))          # 32767 <u abs_q -> overflow!
        p.br_cc(TM5_CC_B, f"{pfx}_ovf")
        p.label(f"{pfx}_rsign")
        p.alu(imm(0x173, 62, T10, 0))
        p.br_cc(TM5_CC_E, f"{pfx}_store")
        p.alu(rr(0x130, T8, 63, T8))           # r = -abs_r
    else:
        _load_const(p, T13, 0xFFFF)
        p.alu(rr(0x170, 62, T13, T7))          # 0xFFFF <u q -> overflow!
        p.br_cc(TM5_CC_B, f"{pfx}_ovf")

    p.label(f"{pfx}_store")
    p.alu(imm(0x093, T8, T8, 16))
    _and_const(p, T7, T7, 0xFFFF)
    p.alu(rr(0x138, r_dn, T8, T7))
    _emit_flags_logic(p, T7, 2, f"{pfx}_f")
    p.br(f"{pfx}_done")

    p.label(f"{pfx}_ovf")
    # Overflow: Dn unchanged, X unchanged, N=0, Z=0, V=1, C=0 (matches qemu-system-m68k)
    _and_const(p, R_SR, R_SR, 0xFFF0)
    p.alu(imm(0x13B, R_SR, R_SR, 0x02))        # SR_V
    p.label(f"{pfx}_done")


# --- Instruction-Level Native TM5800 Lowering ---

_TERM_OPS = frozenset({"bra", "bsr", "bcc", "dbcc", "jmp", "jsr", "rts", "rtr", "rte"})

_LOWERABLE_OPS = frozenset({
    "nop", "moveq", "move", "movea", "lea", "pea", "exg", "swap", "ext",
    "link", "unlk", "movem",
    "move_from_sr", "move_to_ccr", "move_to_sr", "move_usp",
    "ori_ccr", "andi_ccr", "eori_ccr", "ori_sr", "andi_sr", "eori_sr",
    "add", "sub", "adda", "suba", "addi", "subi", "addq", "subq",
    "addx", "subx", "cmp", "cmpi", "cmpa", "cmpm",
    "neg", "negx", "clr", "tst", "tas", "not",
    "and", "or", "eor", "andi", "ori", "eori",
    "mulu", "muls", "divu", "divs",
    "asl", "asr", "lsl", "lsr", "rol", "ror", "roxl", "roxr",
    "btst", "bchg", "bclr", "bset",
    "scc",
    "bra", "bsr", "bcc", "dbcc", "jmp", "jsr", "rts", "rtr", "rte",
})


def _emit_op(p: Program, op_pc: int, op: Op, idx: int, fault_lbl: str) -> bool:
    """Lower one Motorola 68000 instruction to native TM5800 VLIW bundles.
    Returns True if the instruction explicitly wrote `R_NEXT_PC` (control-flow terminator)."""
    pfx = f"i{idx}"
    name = op.name
    sz = op.op_size
    fallthru = (op_pc + op.size) & MASK32

    if name == "nop":
        return False

    if name == "moveq":
        _load_const(p, R_D(op.reg), op.imm)
        _emit_flags_logic(p, R_D(op.reg), 4, f"{pfx}_f")
        return False

    if name == "move":
        assert op.src is not None and op.dst is not None
        _emit_read_ea(p, op.src, sz, T0, fault_lbl, f"{pfx}_r")
        _emit_write_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_w")
        _emit_flags_logic(p, T0, sz, f"{pfx}_f")
        return False

    if name == "movea":
        assert op.src is not None
        _emit_read_ea(p, op.src, sz, T0, fault_lbl, f"{pfx}_r")
        if sz == 2:
            _emit_sext(p, R_A(op.reg), T0, 16)
        else:
            _mov(p, R_A(op.reg), T0)
        return False

    if name == "lea":
        assert op.src is not None
        _emit_ea_addr(p, op.src, 4, R_A(op.reg))
        return False

    if name == "pea":
        assert op.src is not None
        _emit_ea_addr(p, op.src, 4, T0)
        _add_const(p, R_A(7), R_A(7), -4)
        _emit_be_store(p, R_A(7), 4, T0, fault_lbl, f"{pfx}_st")
        return False

    if name == "exg":
        if op.extra == 0x08:
            r1, r2 = R_D(op.reg), R_D(op.reg2)
        elif op.extra == 0x09:
            r1, r2 = R_A(op.reg), R_A(op.reg2)
        else:
            r1, r2 = R_D(op.reg), R_A(op.reg2)
        _mov(p, T0, r1)
        _mov(p, r1, r2)
        _mov(p, r2, T0)
        return False

    if name == "swap":
        rd = R_D(op.reg)
        p.alu(imm(0x0A3, rd, rd, 16))
        _emit_flags_logic(p, rd, 4, f"{pfx}_f")
        return False

    if name == "ext":
        rd = R_D(op.reg)
        if sz == 2:
            _emit_sext(p, T0, rd, 8)
            _emit_write_d(p, op.reg, 2, T0)
            _emit_flags_logic(p, T0, 2, f"{pfx}_f")
        else:
            _emit_sext(p, rd, rd, 16)
            _emit_flags_logic(p, rd, 4, f"{pfx}_f")
        return False

    if name == "link":
        _add_const(p, R_A(7), R_A(7), -4)
        _emit_be_store(p, R_A(7), 4, R_A(op.reg), fault_lbl, f"{pfx}_st")
        _mov(p, R_A(op.reg), R_A(7))
        _add_const(p, R_A(7), R_A(7), op.imm)
        return False

    if name == "unlk":
        _mov(p, R_A(7), R_A(op.reg))
        _emit_be_load(p, R_A(7), 4, T0, fault_lbl, f"{pfx}_ld")
        _add_const(p, R_A(7), R_A(7), 4)
        _mov(p, R_A(op.reg), T0)
        return False

    if name == "movem":
        assert op.dst is not None
        ea = op.dst
        mask = op.imm
        if op.direction == 0:
            # Reg -> Mem
            if ea.mode == 4:  # -(An): bit 0 = A7 .. bit 15 = D0
                _mov(p, T4, R_A(ea.reg))
                for bit in range(16):
                    if mask & (1 << bit):
                        ridx = 15 - bit
                        src_r = R_A(ridx - 8) if ridx >= 8 else R_D(ridx)
                        _add_const(p, T4, T4, -sz)
                        _emit_be_store(p, T4, sz, src_r, fault_lbl, f"{pfx}_m{bit}")
                _mov(p, R_A(ea.reg), T4)
            else:
                _emit_ea_addr(p, ea, sz, T4)
                for bit in range(16):
                    if mask & (1 << bit):
                        src_r = R_A(bit - 8) if bit >= 8 else R_D(bit)
                        _emit_be_store(p, T4, sz, src_r, fault_lbl, f"{pfx}_m{bit}")
                        _add_const(p, T4, T4, sz)
        else:
            # Mem -> Reg
            if ea.mode == 3:
                _mov(p, T4, R_A(ea.reg))
            else:
                _emit_ea_addr(p, ea, sz, T4)
            for bit in range(16):
                if mask & (1 << bit):
                    dst_r = R_A(bit - 8) if bit >= 8 else R_D(bit)
                    _emit_be_load(p, T4, sz, T0, fault_lbl, f"{pfx}_m{bit}")
                    if sz == 2:
                        _emit_sext(p, dst_r, T0, 16)
                    else:
                        _mov(p, dst_r, T0)
                    _add_const(p, T4, T4, sz)
            if ea.mode == 3:
                _mov(p, R_A(ea.reg), T4)
        return False

    if name == "move_from_sr":
        assert op.dst is not None
        _emit_write_ea(p, op.dst, 2, R_SR, fault_lbl, f"{pfx}_w")
        return False

    if name == "move_to_ccr":
        assert op.src is not None
        _emit_read_ea(p, op.src, 2, T0, fault_lbl, f"{pfx}_r")
        _and_const(p, T0, T0, SR_CCR)
        _and_const(p, R_SR, R_SR, ~SR_CCR)
        p.alu(rr(0x138, R_SR, R_SR, T0))
        return False

    if name == "move_to_sr":
        _emit_require_supervisor(p, fault_lbl)
        assert op.src is not None
        _emit_read_ea(p, op.src, 2, T0, fault_lbl, f"{pfx}_r")
        _emit_set_sr(p, T0, f"{pfx}_sr")
        return False

    if name == "move_usp":
        _emit_require_supervisor(p, fault_lbl)
        if op.direction == 0:
            _mov(p, R_ALT_SP, R_A(op.reg))
        else:
            _mov(p, R_A(op.reg), R_ALT_SP)
        return False

    if name in ("ori_ccr", "andi_ccr", "eori_ccr"):
        _and_const(p, T0, R_SR, SR_CCR)
        _load_const(p, T1, op.imm & SR_CCR)
        if name == "ori_ccr":
            p.alu(rr(0x138, T0, T0, T1))
        elif name == "andi_ccr":
            p.alu(rr(0x120, T0, T0, T1))
        else:
            p.alu(rr(0x118, T0, T0, T1))
        _and_const(p, R_SR, R_SR, ~SR_CCR)
        p.alu(rr(0x138, R_SR, R_SR, T0))
        return False

    if name in ("ori_sr", "andi_sr", "eori_sr"):
        _emit_require_supervisor(p, fault_lbl)
        _load_const(p, T1, op.imm & MASK16)
        if name == "ori_sr":
            p.alu(rr(0x138, T0, R_SR, T1))
        elif name == "andi_sr":
            p.alu(rr(0x120, T0, R_SR, T1))
        else:
            p.alu(rr(0x118, T0, R_SR, T1))
        _emit_set_sr(p, T0, f"{pfx}_sr")
        return False

    if name in ("add", "sub"):
        is_add = name == "add"
        if op.direction == 0:
            assert op.src is not None
            _emit_read_ea(p, op.src, sz, T1, fault_lbl, f"{pfx}_r")
            _emit_mask_size(p, T0, R_D(op.reg), sz)
            p.alu(rr(0x100 if is_add else 0x130, T2, T0, T1))
            _emit_write_d(p, op.reg, sz, T2)
        else:
            assert op.dst is not None
            _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
            _emit_mask_size(p, T1, R_D(op.reg), sz)
            p.alu(rr(0x100 if is_add else 0x130, T2, T0, T1))
            _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        if is_add:
            _emit_flags_add(p, T0, T1, T2, sz, f"{pfx}_f")
        else:
            _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f")
        return False

    if name in ("adda", "suba"):
        assert op.src is not None
        _emit_read_ea(p, op.src, sz, T1, fault_lbl, f"{pfx}_r")
        if sz == 2:
            _emit_sext(p, T1, T1, 16)
        p.alu(rr(0x100 if name == "adda" else 0x130, R_A(op.reg), R_A(op.reg), T1))
        return False

    if name in ("addi", "subi", "addq", "subq"):
        assert op.dst is not None
        is_add = name in ("addi", "addq")
        if op.dst.is_addr_reg():
            _add_const(p, R_A(op.dst.reg), R_A(op.dst.reg), op.imm if is_add else -op.imm)
            return False
        _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
        _load_const(p, T1, op.imm & size_mask(sz))
        p.alu(rr(0x100 if is_add else 0x130, T2, T0, T1))
        _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        if is_add:
            _emit_flags_add(p, T0, T1, T2, sz, f"{pfx}_f")
        else:
            _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f")
        return False

    if name in ("addx", "subx"):
        is_add = name == "addx"
        p.alu(imm(0x09B, T3, R_SR, 4))
        p.alu(imm(0x123, T3, T3, 1))           # T3 = X_in
        if op.extra == 0:
            _emit_mask_size(p, T1, R_D(op.reg2), sz)
            _emit_mask_size(p, T0, R_D(op.reg), sz)
            if is_add:
                p.alu(rr(0x100, T2, T0, T1))
                p.alu(rr(0x100, T2, T2, T3))
            else:
                p.alu(rr(0x130, T2, T0, T1))
                p.alu(rr(0x130, T2, T2, T3))
            _emit_write_d(p, op.reg, sz, T2)
        else:
            src_ea = EA(mode=4, reg=op.reg2)
            dst_ea = EA(mode=4, reg=op.reg)
            _emit_read_ea(p, src_ea, sz, T1, fault_lbl, f"{pfx}_rs")
            _emit_read_ea(p, dst_ea, sz, T0, fault_lbl, f"{pfx}_rd", save_addr=True)
            if is_add:
                p.alu(rr(0x100, T2, T0, T1))
                p.alu(rr(0x100, T2, T2, T3))
            else:
                p.alu(rr(0x130, T2, T0, T1))
                p.alu(rr(0x130, T2, T2, T3))
            _emit_write_ea(p, dst_ea, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        if is_add:
            _emit_flags_add(p, T0, T1, T2, sz, f"{pfx}_f", x_in_reg=T3, sticky_z=True)
        else:
            _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f", x_in_reg=T3, sticky_z=True)
        return False

    if name in ("cmp", "cmpi", "cmpa", "cmpm"):
        if name == "cmp":
            assert op.src is not None
            _emit_read_ea(p, op.src, sz, T1, fault_lbl, f"{pfx}_r")
            _emit_mask_size(p, T0, R_D(op.reg), sz)
            p.alu(rr(0x130, T2, T0, T1))
            _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f", set_x=False)
        elif name == "cmpi":
            assert op.dst is not None
            _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r")
            _load_const(p, T1, op.imm & size_mask(sz))
            p.alu(rr(0x130, T2, T0, T1))
            _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f", set_x=False)
        elif name == "cmpa":
            assert op.src is not None
            _emit_read_ea(p, op.src, sz, T1, fault_lbl, f"{pfx}_r")
            if sz == 2:
                _emit_sext(p, T1, T1, 16)
            _mov(p, T0, R_A(op.reg))
            p.alu(rr(0x130, T2, T0, T1))
            _emit_flags_sub(p, T0, T1, T2, 4, f"{pfx}_f", set_x=False)
        else:
            _emit_read_ea(p, EA(mode=3, reg=op.reg2), sz, T1, fault_lbl, f"{pfx}_rs")
            _emit_read_ea(p, EA(mode=3, reg=op.reg), sz, T0, fault_lbl, f"{pfx}_rd")
            p.alu(rr(0x130, T2, T0, T1))
            _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f", set_x=False)
        return False

    if name in ("neg", "negx"):
        assert op.dst is not None
        is_x = name == "negx"
        if is_x:
            p.alu(imm(0x09B, T3, R_SR, 4))
            p.alu(imm(0x123, T3, T3, 1))
        _emit_read_ea(p, op.dst, sz, T1, fault_lbl, f"{pfx}_r", save_addr=True)
        p.alu(imm(0x103, T0, 63, 0))
        p.alu(rr(0x130, T2, T0, T1))
        if is_x:
            p.alu(rr(0x130, T2, T2, T3))
        _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        _emit_flags_sub(p, T0, T1, T2, sz, f"{pfx}_f", x_in_reg=(T3 if is_x else None), sticky_z=is_x)
        return False

    if name == "clr":
        assert op.dst is not None
        _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
        p.alu(imm(0x103, T2, 63, 0))
        _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        _and_const(p, R_SR, R_SR, 0xFFF0)
        p.alu(imm(0x13B, R_SR, R_SR, 4))       # Z=1, N=V=C=0, X unchanged
        return False

    if name == "tst":
        assert op.dst is not None
        _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r")
        _emit_flags_logic(p, T0, sz, f"{pfx}_f")
        return False

    if name == "tas":
        assert op.dst is not None
        _emit_read_ea(p, op.dst, 1, T0, fault_lbl, f"{pfx}_r", save_addr=True)
        _emit_flags_logic(p, T0, 1, f"{pfx}_f")
        _or_const(p, T1, T0, 0x80)
        _emit_write_ea(p, op.dst, 1, T1, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        return False

    if name == "not":
        assert op.dst is not None
        _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
        _load_const(p, T1, size_mask(sz))
        p.alu(rr(0x118, T2, T0, T1))
        _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        _emit_flags_logic(p, T2, sz, f"{pfx}_f")
        return False

    if name in ("and", "or"):
        alu_op = 0x120 if name == "and" else 0x138
        if op.direction == 0:
            assert op.src is not None
            _emit_read_ea(p, op.src, sz, T1, fault_lbl, f"{pfx}_r")
            _emit_mask_size(p, T0, R_D(op.reg), sz)
            p.alu(rr(alu_op, T2, T0, T1))
            _emit_write_d(p, op.reg, sz, T2)
        else:
            assert op.dst is not None
            _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
            _emit_mask_size(p, T1, R_D(op.reg), sz)
            p.alu(rr(alu_op, T2, T0, T1))
            _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        _emit_flags_logic(p, T2, sz, f"{pfx}_f")
        return False

    if name == "eor":
        assert op.dst is not None
        _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
        _emit_mask_size(p, T1, R_D(op.reg), sz)
        p.alu(rr(0x118, T2, T0, T1))
        _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        _emit_flags_logic(p, T2, sz, f"{pfx}_f")
        return False

    if name in ("andi", "ori", "eori"):
        assert op.dst is not None
        alu_op = {"andi": 0x120, "ori": 0x138, "eori": 0x118}[name]
        _emit_read_ea(p, op.dst, sz, T0, fault_lbl, f"{pfx}_r", save_addr=True)
        _load_const(p, T1, op.imm & size_mask(sz))
        p.alu(rr(alu_op, T2, T0, T1))
        _emit_write_ea(p, op.dst, sz, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        _emit_flags_logic(p, T2, sz, f"{pfx}_f")
        return False

    if name in ("mulu", "muls"):
        assert op.src is not None
        _emit_read_ea(p, op.src, 2, T1, fault_lbl, f"{pfx}_r")
        _emit_mul16_native(p, name == "muls", R_D(op.reg), T1, R_D(op.reg), f"{pfx}_mul")
        return False

    if name in ("divu", "divs"):
        assert op.src is not None
        _emit_read_ea(p, op.src, 2, T1, fault_lbl, f"{pfx}_r")
        _emit_div16_native(p, name == "divs", R_D(op.reg), T1, R_D(op.reg), fault_lbl, f"{pfx}_div")
        return False

    if name in ("asl", "asr", "lsl", "lsr", "rol", "ror", "roxl", "roxr"):
        if op.extra == 2:
            assert op.dst is not None
            _emit_read_ea(p, op.dst, 2, T0, fault_lbl, f"{pfx}_r", save_addr=True)
            p.alu(imm(0x103, T1, 63, 1))
            _emit_shift_native(p, name, T0, T1, 2, T2, f"{pfx}_sh")
            _emit_write_ea(p, op.dst, 2, T2, fault_lbl, f"{pfx}_w", use_saved_addr=True)
        else:
            if op.extra == 1:
                _mov(p, T1, R_D(op.reg2))
            else:
                _load_const(p, T1, op.imm)
            _emit_shift_native(p, name, R_D(op.reg), T1, sz, T2, f"{pfx}_sh")
            _emit_write_d(p, op.reg, sz, T2)
        return False

    if name in ("btst", "bchg", "bclr", "bset"):
        assert op.dst is not None
        is_dn = op.dst.is_data_reg()
        mod_mask = 31 if is_dn else 7
        if op.extra == 1:
            _and_const(p, T1, R_D(op.reg), mod_mask)
        else:
            _load_const(p, T1, op.imm & mod_mask)
        # Build mask = (1 << T1) natively using 5 binary doubling steps (no var-shift needed!)
        p.alu(imm(0x103, T2, 63, 1))
        for shift_amt in (1, 2, 4, 8, 16):
            if shift_amt > mod_mask:
                break
            p.alu(imm(0x163, 62, T1, shift_amt))
            p.br_cc(TM5_CC_E, f"{pfx}_bs{shift_amt}")
            p.alu(imm(0x093, T2, T2, shift_amt))
            p.label(f"{pfx}_bs{shift_amt}")
        op_sz = 4 if is_dn else 1
        _emit_read_ea(p, op.dst, op_sz, T0, fault_lbl, f"{pfx}_r", save_addr=(not is_dn))
        p.alu(rr(0x120, T3, T0, T2))           # T3 = val & mask
        # Z = 1 iff bit was 0 (all other flags unchanged!)
        _and_const(p, R_SR, R_SR, ~4)
        p.alu(imm(0x173, 62, T3, 0))
        p.br_cc(TM5_CC_NE, f"{pfx}_bsetz")
        p.alu(imm(0x13B, R_SR, R_SR, 4))
        p.label(f"{pfx}_bsetz")
        if name != "btst":
            if name == "bchg":
                p.alu(rr(0x118, T0, T0, T2))
            elif name == "bclr":
                p.alu(rr(0x110, T0, T0, T2))
            else:  # bset
                p.alu(rr(0x138, T0, T0, T2))
            _emit_write_ea(p, op.dst, op_sz, T0, fault_lbl, f"{pfx}_w", use_saved_addr=(not is_dn))
        return False

    if name == "scc":
        assert op.dst is not None
        _emit_eval_cc(p, op.cc, T0)
        p.alu(rr(0x130, T0, 63, T0))           # 0 -> 0, 1 -> 0xFFFFFFFF (low byte 0xFF)
        _emit_write_ea(p, op.dst, 1, T0, fault_lbl, f"{pfx}_w")
        return False

    if name == "bra":
        _load_const(p, R_NEXT_PC, (op.extra + op.imm) & MASK32)
        return True

    if name == "bsr":
        _load_const(p, T0, fallthru)
        _add_const(p, R_A(7), R_A(7), -4)
        _emit_be_store(p, R_A(7), 4, T0, fault_lbl, f"{pfx}_st")
        _load_const(p, R_NEXT_PC, (op.extra + op.imm) & MASK32)
        return True

    if name == "bcc":
        _emit_eval_cc(p, op.cc, T0)
        _load_const(p, R_NEXT_PC, fallthru)
        p.alu(imm(0x173, 62, T0, 0))
        p.br_cc(TM5_CC_E, f"{pfx}_nt")
        _load_const(p, R_NEXT_PC, (op.extra + op.imm) & MASK32)
        p.label(f"{pfx}_nt")
        return True

    if name == "dbcc":
        _load_const(p, R_NEXT_PC, fallthru)
        _emit_eval_cc(p, op.cc, T0)
        p.alu(imm(0x173, 62, T0, 0))
        p.br_cc(TM5_CC_NE, f"{pfx}_dbdone")    # condition true -> fall through without decrement!
        _and_const(p, T1, R_D(op.reg), 0xFFFF)
        p.alu(imm(0x103, T1, T1, -1))
        _and_const(p, T1, T1, 0xFFFF)
        _emit_write_d(p, op.reg, 2, T1)
        _load_const(p, T2, 0xFFFF)
        p.alu(rr(0x170, 62, T1, T2))
        p.br_cc(TM5_CC_E, f"{pfx}_dbdone")     # reached -1 (0xFFFF) -> fall through
        _load_const(p, R_NEXT_PC, (op.extra + op.imm) & MASK32)
        p.label(f"{pfx}_dbdone")
        return True

    if name == "jmp":
        assert op.dst is not None
        _emit_ea_addr(p, op.dst, 4, R_NEXT_PC)
        return True

    if name == "jsr":
        assert op.dst is not None
        _emit_ea_addr(p, op.dst, 4, T3)
        _load_const(p, T0, fallthru)
        _add_const(p, R_A(7), R_A(7), -4)
        _emit_be_store(p, R_A(7), 4, T0, fault_lbl, f"{pfx}_st")
        _mov(p, R_NEXT_PC, T3)
        return True

    if name == "rts":
        _emit_be_load(p, R_A(7), 4, R_NEXT_PC, fault_lbl, f"{pfx}_ld")
        _add_const(p, R_A(7), R_A(7), 4)
        return True

    if name == "rtr":
        _emit_be_load(p, R_A(7), 2, T0, fault_lbl, f"{pfx}_ldc")
        _add_const(p, R_A(7), R_A(7), 2)
        _emit_be_load(p, R_A(7), 4, R_NEXT_PC, fault_lbl, f"{pfx}_ldp")
        _add_const(p, R_A(7), R_A(7), 4)
        _and_const(p, T0, T0, SR_CCR)
        _and_const(p, R_SR, R_SR, ~SR_CCR)
        p.alu(rr(0x138, R_SR, R_SR, T0))
        return True

    if name == "rte":
        _emit_require_supervisor(p, fault_lbl)
        _emit_be_load(p, R_A(7), 2, T0, fault_lbl, f"{pfx}_lds")
        _add_const(p, R_A(7), R_A(7), 2)
        _emit_be_load(p, R_A(7), 4, R_NEXT_PC, fault_lbl, f"{pfx}_ldp")
        _add_const(p, R_A(7), R_A(7), 4)
        _emit_set_sr(p, T0, f"{pfx}_sr")
        return True

    raise ValueError(f"cannot lower op {name!r}")


def _state_to_regs(state: State) -> dict[int, int]:
    regs: dict[int, int] = {}
    for i in range(8):
        regs[R_D(i)] = state.d[i] & MASK32
        regs[R_A(i)] = state.a[i] & MASK32
    regs[R_SR] = state.sr & SR_MASK
    regs[R_ALT_SP] = state.alt_sp & MASK32
    regs[R_NEXT_PC] = state.pc & MASK32
    regs[R_RETIRED] = 0
    regs[R_WIN_VA] = state.ram_base & MASK32
    regs[R_WIN_SZ] = len(state.ram) & MASK32
    regs[R_WIN_OFF] = 0
    regs[R_ADDR_MASK] = state.addr_mask & MASK32
    return regs


def _apply_regs_to_state(state: State, read_reg) -> tuple[int, int]:
    for i in range(8):
        state.d[i] = read_reg(R_D(i)) & MASK32
        state.a[i] = read_reg(R_A(i)) & MASK32
    state.sr = read_reg(R_SR) & SR_MASK
    state.alt_sp = read_reg(R_ALT_SP) & MASK32
    return read_reg(R_NEXT_PC) & MASK32, read_reg(R_RETIRED) & MASK32


class Native:
    """Single-instruction Motorola 68000 -> TM5800 VLIW executor (Python tm5.CPU)."""

    def __init__(self, trace=None):
        self.histogram = Counter()
        self.trace = trace
        self.native_bundles = 0
        self._ref = Reference()

    def evaluate(self, state: State, op: Op) -> Exit:
        if op.name not in _LOWERABLE_OPS:
            return self._ref.evaluate(state, op)

        pc = state.pc
        p = Program(commit_default=False)
        ended = _emit_op(p, pc, op, 0, "fault")
        if not ended:
            _load_const(p, R_NEXT_PC, (pc + op.size) & MASK32)
        p.alu(imm(0x103, R_RETIRED, 63, 1), commit=True)
        p.br("exit_ok", commit=True)
        _emit_fault(p, "fault")
        p.label("exit_ok")

        code = p.finalize(0)
        regs = _state_to_regs(state)
        mem = Memory()
        mem.map(CODE, 0, code)
        mem.map(RAM, 0, state.ram)
        cpu = CPU(mem, 0, regs, trace=self.trace)
        try:
            cpu.run((len(code),), budget=max(4096, len(code) * 4))
        except Stop:
            cpu.rollback()
            # Re-run on reference strictly to raise the exact typed Trap/exception
            return self._ref.evaluate(state, op)

        self.histogram.update(cpu.counts)
        self.native_bundles += cpu.steps
        next_pc, retired = _apply_regs_to_state(state, cpu.read_reg)
        state.ram[:] = mem.read(RAM, 0, len(state.ram))
        state.pc = next_pc
        state.retired += retired
        return Exit(pc, next_pc, op.name)


@dataclass
class CompiledM68kBlock:
    start_pc: int
    ops: list[tuple[int, Op]]
    code: bytes
    program: Program
    qemu_id: int = 0
    qemu_epoch: int = -1


class BlockTranslator:
    """Speculative basic-block Motorola 68000 -> TM5800 VLIW compiler with Tcache & rollback replay.

    Supports execution on BOTH the Python TM5 model (`tm5.CPU`) AND real
    `qemu-system-tm5 -M tm5-test,daemon=on,ram-file=<path>` (`QemuTM5Daemon`).
    """

    def __init__(self, *, max_insns: int = 32, trace=None, qemu: QemuTM5Daemon | None = None):
        self.max_insns = max_insns
        self.trace = trace
        self.qemu = qemu
        self.tcache: dict[tuple[int, bool], CompiledM68kBlock | None] = {}
        self.single = Native(trace=trace)
        self.hits = 0
        self.misses = 0
        self.rollbacks = 0
        self.single_steps = 0
        self.blocks_executed = 0
        self.native_bundles = 0
        self.histogram = Counter()

    def invalidate(self) -> None:
        self.tcache.clear()

    def compile_block(self, state: State, start_pc: int) -> CompiledM68kBlock | None:
        ops: list[tuple[int, Op]] = []
        pc = start_pc
        for _ in range(self.max_insns):
            try:
                op = decode(lambda a: state.read_u16(a, "instruction"), pc)
            except Trap:
                break
            if op.name not in _LOWERABLE_OPS:
                break
            ops.append((pc, op))
            pc = (pc + op.size) & MASK32
            if op.name in _TERM_OPS:
                break
        if not ops:
            return None

        p = Program(commit_default=False)
        ended = False
        for idx, (op_pc, op) in enumerate(ops):
            ended = _emit_op(p, op_pc, op, idx, "blk_fault")
        if not ended:
            _load_const(p, R_NEXT_PC, pc)
        # Single atomic committing bundle publishes all 16 M68000 GPRs, SR, ALT_SP, and pending RAM stores!
        _load_const(p, R_RETIRED, len(ops))
        p.alu(imm(0x103, 62, 63, 0), commit=True)
        p.br("blk_done", commit=True)
        _emit_fault(p, "blk_fault")
        p.label("blk_done")
        code = p.finalize(0)
        return CompiledM68kBlock(start_pc, ops, code, p)

    def _exec_qemu(self, block: CompiledM68kBlock, state: State) -> tuple[int, int, tuple[int, ...]]:
        assert self.qemu is not None
        regs = _state_to_regs(state)
        status, _pc, bundles, _commits, out_regs = self.qemu.exec_block(
            block.code,
            regs,
            data_base=0,
            budget=max(8192, len(block.code) * 4),
        )
        return status, bundles, out_regs

    def step_block(self, state: State) -> Exit:
        key = (state.pc, state.supervisor())
        block = self.tcache.get(key)
        if block is not None:
            self.hits += 1
        else:
            block = self.compile_block(state, state.pc)
            if block is None:
                self.single_steps += 1
                return step(state, self.single)
            self.misses += 1
            self.tcache[key] = block

        if self.qemu is not None:
            status, bundles, out_regs = self._exec_qemu(block, state)
            if status != 0:
                self.rollbacks += 1
                last_exit = None
                for _ in range(len(block.ops)):
                    self.single_steps += 1
                    last_exit = step(state, self.single)
                    if last_exit.trap:
                        return last_exit
                assert last_exit is not None
                return last_exit
            self.blocks_executed += 1
            self.native_bundles += bundles
            prev_pc = state.pc
            next_pc, count = _apply_regs_to_state(state, lambda r: out_regs[r])
            state.pc = next_pc
            state.retired += count
            return Exit(prev_pc, state.pc, block.ops[-1][1].name)

        # Python tm5.CPU execution
        regs = _state_to_regs(state)
        mem = Memory()
        mem.map(CODE, 0, block.code)
        mem.map(RAM, 0, state.ram)
        cpu = CPU(mem, 0, regs, trace=self.trace)
        try:
            cpu.run((len(block.code),), budget=max(8192, len(block.code) * 4))
        except Stop:
            cpu.rollback()
            self.rollbacks += 1
            last_exit = None
            for _ in range(len(block.ops)):
                self.single_steps += 1
                last_exit = step(state, self.single)
                if last_exit.trap:
                    return last_exit
            assert last_exit is not None
            return last_exit

        self.blocks_executed += 1
        self.native_bundles += cpu.steps
        self.histogram.update(cpu.counts)
        prev_pc = state.pc
        next_pc, count = _apply_regs_to_state(state, cpu.read_reg)
        state.ram[:] = mem.read(RAM, 0, len(state.ram))
        state.pc = next_pc
        state.retired += count
        return Exit(prev_pc, state.pc, block.ops[-1][1].name)

    def run_blocks(self, state: State, *, budget: int) -> Exit:
        start_retired = state.retired
        while state.retired - start_retired < budget:
            ex = self.step_block(state)
            if ex.trap:
                return ex
        raise RuntimeError("guest instruction budget exhausted")


def run_with_qemu_tm5(
    state: State,
    qemu_path: str | Path,
    *,
    budget: int = 100000,
    max_insns: int = 32,
) -> tuple[Exit, BlockTranslator]:
    """Execute a Motorola 68000 `State` natively via `qemu-system-tm5 -M tm5-test,daemon=on`.

    Backs guest RAM with a shared mmap file so both QEMU's TM5800 CPU and single-step
    exception/rollback replay see the exact same memory image.
    """
    import mmap
    import os
    import tempfile

    ram_len = len(state.ram)
    fd, ram_path_str = tempfile.mkstemp(prefix="tm5_m68k_ram_", suffix=".bin")
    ram_path = Path(ram_path_str)
    mm = None
    try:
        os.write(fd, state.ram)
        mm = mmap.mmap(fd, ram_len, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        with QemuTM5Daemon(qemu_path, ram_file=ram_path) as daemon:
            bt = BlockTranslator(max_insns=max_insns, qemu=daemon)
            start_retired = state.retired
            while state.retired - start_retired < budget:
                # Sync host RAM edits before QEMU runs, and pull QEMU writes back after
                key = (state.pc, state.supervisor())
                block = bt.tcache.get(key)
                if block is None:
                    state.ram[:] = mm[:]
                    block = bt.compile_block(state, state.pc)
                    if block is None:
                        bt.single_steps += 1
                        ex = step(state, bt.single)
                        mm[:] = state.ram
                        if ex.trap:
                            return ex, bt
                        continue
                    bt.misses += 1
                    bt.tcache[key] = block
                else:
                    bt.hits += 1

                status, bundles, out_regs = bt._exec_qemu(block, state)
                if status != 0:
                    bt.rollbacks += 1
                    state.ram[:] = mm[:]
                    last_exit = None
                    for _ in range(len(block.ops)):
                        bt.single_steps += 1
                        last_exit = step(state, bt.single)
                        mm[:] = state.ram
                        if last_exit.trap:
                            return last_exit, bt
                    continue

                bt.blocks_executed += 1
                bt.native_bundles += bundles
                next_pc, count = _apply_regs_to_state(state, lambda r: out_regs[r])
                state.pc = next_pc
                state.retired += count
            state.ram[:] = mm[:]
            raise RuntimeError("guest instruction budget exhausted")
    finally:
        if mm is not None:
            try:
                state.ram[:] = mm[:]
            except Exception:
                pass
            mm.close()
        os.close(fd)
        if ram_path.exists():
            ram_path.unlink()


def main() -> int:
    """CLI demo: run a built-in or user-supplied Motorola 68000 binary on TM5800."""
    import argparse
    import json
    from m68k_asm import (
        build_prog_crc16_and_bits,
        build_prog_insertion_sort,
        build_prog_mac_quickdraw_and_linea,
        build_prog_multiprec_muldiv,
        build_prog_recursive_fib,
    )
    from m68k_frontend import run as run_ref

    demos = {
        "fib": (build_prog_recursive_fib, False),
        "sort": (build_prog_insertion_sort, False),
        "crc": (build_prog_crc16_and_bits, False),
        "muldiv": (build_prog_multiprec_muldiv, False),
        "mac-linea": (build_prog_mac_quickdraw_and_linea, True),
    }

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=sorted(demos), default="fib")
    parser.add_argument("--binary", type=Path, help="flat big-endian 68000 binary loaded at --org")
    parser.add_argument("--org", type=lambda s: int(s, 0), default=0x400)
    parser.add_argument("--budget", type=int, default=100000)
    parser.add_argument("--qemu-tm5", type=Path, help="path to qemu-system-tm5 binary")
    args = parser.parse_args()

    if args.binary:
        code = args.binary.read_bytes()
        dispatch_exc = True
    else:
        builder, dispatch_exc = demos[args.demo]
        code = builder(org=args.org)

    ram = bytearray(0x10000)
    ram[args.org:args.org + len(code)] = code
    if not args.binary and args.demo == "mac-linea":
        # Install STOP #0x2700 at 0x800 as TRAP #0 handler
        struct.pack_into(">HH", ram, 0x800, 0x4E72, 0x2700)
        struct.pack_into(">I", ram, 32 * 4, 0x800)

    ref = State(bytearray(ram), pc=args.org, dispatch_exceptions=dispatch_exc)
    nat = State(bytearray(ram), pc=args.org, dispatch_exceptions=dispatch_exc)

    res_ref = run_ref(ref, Reference(), budget=args.budget)
    if args.qemu_tm5:
        res_nat, bt = run_with_qemu_tm5(nat, args.qemu_tm5, budget=args.budget)
        engine = "qemu-system-tm5"
    else:
        bt = BlockTranslator()
        res_nat = bt.run_blocks(nat, budget=args.budget)
        engine = "tm5.py"

    if res_nat.trap != res_ref.trap or nat != ref:
        raise RuntimeError(f"M68k TM5 disagreement! ref={res_ref} nat={res_nat}")

    print(json.dumps({
        "demo": args.demo if not args.binary else str(args.binary),
        "engine": engine,
        "trap": res_nat.trap,
        "retired": nat.retired,
        "d": [f"{v:#010x}" for v in nat.d],
        "a": [f"{v:#010x}" for v in nat.a],
        "pc": f"{nat.pc:#010x}",
        "sr": f"{nat.sr:#06x}",
        "blocks_executed": bt.blocks_executed,
        "tcache_hits": bt.hits,
        "tcache_misses": bt.misses,
        "rollbacks": bt.rollbacks,
        "single_steps": bt.single_steps,
        "native_bundles": bt.native_bundles,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
