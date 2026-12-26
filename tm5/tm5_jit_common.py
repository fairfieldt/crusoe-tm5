#!/usr/bin/env python3
"""Shared TM5800 silicon & JIT runtime primitives across RV32, 68000, and 68040 frontends.

Centralizes the real-silicon TM5800 rules (docs/TM5800-REAL-SILICON-QUIRKS.md) so all three
Stage-2 dynamic binary translators share one audited implementation:
  1. Hardware TLB constants (PTE attributes, IRAM vector slots, stock CMS branch words).
  2. Rule-7 I-cache code publication loop (`emit_rule7_publish_loop`).
  3. Stock Sony CMS 4.3.0#7 bulk main-TLB + micro-TLB invalidation (`emit_hwtlb_flush`),
     optionally 4x interleaved with zero lsu_delay NOPs.
  4. Silicon-proven TM5800 MMX 32x32->32 integer multiply (`emit_mmx_mul32`: 64-bit Form 2
     IMULS/IMULUS via local5 scratch + w30/w31, respecting ST_LOCAL->FILD>=3 & IMUL->FIST>=5).
  5. Cross-frontend static silicon audit wrapper (`audit_stage2_blob`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from cms_mod_loader import CC_AE, CC_B, CC_NE
from rv32_stage2_cms import CC_GE, MTLR_RET_GAP
from tm5_subword_audit import _flow, audit_code, audit_widths, decode, reader

# =============================================================================
# Verified Sony VAIO PCG-C1MSX TM5800 Hardware TLB & IRAM Constants
# =============================================================================
PTE_RW = 0x5F
PTE_RO = 0x1D
PTE_S_RW = 0x5B  # Supervisor-only (U=0) RW+A+D WB RAM (0x63 ^ 0x38)
PTE_S_RO = 0x19  # Supervisor-only (U=0) RO+A   WB RAM (0x21 ^ 0x38)

# IRAM vector commit slots (0x11000 + offset / 8)
IRAM_SLOT_VEC1 = 0x11002   # IRAM+0x010 (unified CMIT=1 exception vector)
IRAM_SLOT_PROT = 0x11010   # IRAM+0x080 (TLB protection / general MMU fault)
IRAM_SLOT_RMISS = 0x11012  # IRAM+0x090 (read main-TLB miss)
IRAM_SLOT_WMISS = 0x11014  # IRAM+0x0A0 (write main-TLB miss / W=0 fault)
IRAM_SLOT_UTLB = 0x11016   # IRAM+0x0B0 (32-entry micro-TLB / SMC store miss)
IRAM_SLOT_DMA0 = 0x11018   # IRAM+0x0C0 (PCI bus-master DMA vector 0)
IRAM_SLOT_DMA1 = 0x1101A   # IRAM+0x0D0 (PCI bus-master DMA vector 1)

# Exact stock Sony CMS 4.3.0#7 IRAM words (CMIT=0)
STOCK_BR_11B0A0 = (0x80023614, 0x74800003)  # BR 0x11b0a0 (stock unified dispatcher)
IRAM_NOP_W0 = 0x14800003
IRAM_BR_W1 = 0x74800003
# Second word of the first molecule of a patched vector: stock 0x11b0a0's dummy `LD.local r62, [local5+0xA5]`. The first
# LSU atom of an entry is lost when a DMA trap (cause 14) interrupts it, so it must never be a save (quirk 3.8).
IRAM_DUMMY_W1 = 0x243F85A5

# Sign and zero extension in one operation (quirk 5.1).  The two ALUs decode opcode 0x0C8 differently.
EXT8_OP = 0x0C8


def zext8_alu0(d: int, s: int) -> int:
    """ALU0 only: d = s & 0xFF"""
    return EXT8_OP << 20 | (d & 63) << 14 | 63 << 8 | (s & 63) << 2 | 3


def sext8_alu0(d: int, s: int) -> int:
    """ALU0 only: d = (int8) s"""
    return EXT8_OP << 20 | (d & 63) << 14 | (s & 63) << 8 | (s & 63) << 2 | 3


def sext16_alu1(d: int, s: int) -> int:
    """ALU1 only: d = (int16) s"""
    return EXT8_OP << 20 | (d & 63) << 14 | (s & 63) << 8 | 3


def emit_rule7_publish_loop(
    a,
    r_start: int,
    r_end: int,
    r_cur: int,
    r_lim: int,
    r_tmp: int,
    *,
    label_prefix: str = "jpub",
    per_line_hook: Callable[[], None] | None = None,
) -> None:
    """Emit the TM5800 Rule-7 I-cache publication loop over `[r_start, r_end)`.

    Performs per 64-byte line:
      FENCE -> FLUSHC(line) -> FLUSHC(line+32) -> FENCE -> MTLR(line) -> INVAL -> FENCE
    Note: `INVAL` needs MTLR + 3 NOPs + FENCE: `mtlr_inval()`, which every assembler has from `RV32Asm`.
    """
    lp = f"{label_prefix}_lp"
    done = f"{label_prefix}_done"
    a.andl(r_cur, r_start, 0xFFFFFFC0)
    a.addi(r_lim, r_end, 63)
    a.andl(r_lim, r_lim, 0xFFFFFFC0)
    a.fence()
    a.label(lp)
    a.cmp(r_cur, r_lim)
    a.br_cc(CC_AE, done)
    a.flushc(r_cur)
    a.addi(r_tmp, r_cur, 32)
    a.flushc(r_tmp)
    a.fence()
    a.mtlr_inval(r_cur)
    a.inval()
    a.fence()
    if per_line_hook is not None:
        per_line_hook()
    a.addi(r_cur, r_cur, 64)
    a.br(lp)
    a.label(done)
    a.fence()


def emit_hwtlb_flush(
    a,
    r_way: int,
    r_idx0: int,
    r_lim: int,
    *,
    r_idx1: int | None = None,
    label_prefix: str = "hwtf",
    utlb: bool = True,
) -> None:
    """Emit exact stock Sony CMS 4.3.0#7 (`0x127d00..0x127dc8`) HW-TLB bulk invalidation.

    Caller must ensure `a.commit_default = False` (quirk 3.2: flush loops run CMIT=0).
    When `r_idx1` is supplied, interleaves 4 entries per loop iteration across `(r_idx0, r_idx1)`
    for zero lsu_delay stalls and ~30% fewer molecules in identical ascending set order.
    """
    way_lbl = f"{label_prefix}_way"
    set_lbl = f"{label_prefix}_set"
    utlb_lbl = f"{label_prefix}_utlb"

    a.addi(r_way, 63, 3)
    a.movl(r_lim, 0x80001)
    a.label(way_lbl)
    if r_idx1 is not None:
        a.addi(r_idx0, 63, 1)
        a.movl(r_idx1, 0x4001)
        a.st_local6(0x20, r_way)
        a.label(set_lbl)
        for _ in range(2):
            a.st_local6(0x10, r_idx0)
            a.st_local6(0x18, 63)
            a.addl(r_idx0, r_idx0, 0x8000)
            a.st_local6(0x10, r_idx1)
            a.st_local6(0x18, 63)
            a.addl(r_idx1, r_idx1, 0x8000)
        a.cmp(r_idx0, r_lim)
        a.br_cc(CC_B, set_lbl)
    else:
        a.st_local6(0x20, r_way)
        a.addi(r_idx0, 63, 1)
        a.label(set_lbl)
        a.st_local6(0x10, r_idx0)
        a.st_local6(0x18, 63)
        a.addl(r_idx0, r_idx0, 0x4000)
        a.cmp(r_idx0, r_lim)
        a.br_cc(CC_NE, set_lbl)
    a.addi(r_way, r_way, -1)
    a.cmpi(r_way, 0)
    a.br_cc(CC_GE, way_lbl)

    if not utlb:
        return

    a.st_local6(0x50, 63)
    a.mov(r_idx0, 63)
    a.movl(r_lim, 0x20000)
    if r_idx1 is not None:
        a.movl(r_idx1, 0x1000)
        a.label(utlb_lbl)
        for _ in range(2):
            a.st_local6(0x48, r_idx0)
            a.st_local6(0x40, 63)
            a.addl(r_idx0, r_idx0, 0x2000)
            a.st_local6(0x48, r_idx1)
            a.st_local6(0x40, 63)
            a.addl(r_idx1, r_idx1, 0x2000)
        a.cmp(r_idx0, r_lim)
        a.br_cc(CC_B, utlb_lbl)
    else:
        a.label(utlb_lbl)
        a.st_local6(0x48, r_idx0)
        a.st_local6(0x40, 63)
        a.addl(r_idx0, r_idx0, 0x1000)
        a.cmp(r_idx0, r_lim)
        a.br_cc(CC_NE, utlb_lbl)


def emit_mmx_mul32(
    a,
    dst: int,
    src_a: int,
    src_b: int,
    *,
    signed: bool,
    local_slot: int = 8,
    w_a: int = 30,
    w_b: int = 31,
) -> None:
    """Emit TM5800 hardware MMX 32x32->32 integer multiply via `local5` + `w_a`/`w_b`.

    Uses strictly 64-bit Form 2 `IMULS`/`IMULUS` (quirk 2.x: never widened to 128-bit form=0),
    with explicit silicon-safe spacings:
      - `ST_LOCAL -> FILD_LOCAL >= 3`
      - `FILD_LOCAL -> IMUL >= 2`
      - `IMUL -> FIST_LOCAL >= 5`
      - `FIST_LOCAL -> LD_LOCAL >= 3`
    Requires assembler methods `st32_local5`, `fild_local5`, `imuls`/`imulus`,
    `fist_local5`, `ld32_local5`, and `nop`.
    """
    a.st32_local5(local_slot, src_a)
    a.st32_local5(local_slot + 1, src_b)
    a.nop()
    a.nop()
    a.fild_local5(w_a, local_slot)
    a.fild_local5(w_b, local_slot + 1)
    a.nop()
    (a.imuls if signed else a.imulus)(w_a, w_a, w_b)
    for _ in range(4):
        a.nop()
    a.fist_local5(local_slot, w_a)
    a.nop()
    a.nop()
    a.ld32_local5(dst, local_slot)


def audit_link_gap(code: bytes, base: int, *, skip: Iterable[tuple[int, int]] = ()) -> tuple[int, list[str]]:
    """(MTLRs, violations): along every path, a RET or CALL_LINK needs MTLR_RET_GAP molecules after the MTLR (or a
    FENCE), and no CALL may come as early either: which write of %link wins then is not known (quirk 1.4).
    `skip`: address ranges that are data."""
    read, no = reader(code, base), list(skip)
    n, bad = 0, []
    after = base
    for pc0 in range(base, base + len(code) - 7, 8):
        m = read(pc0)
        if pc0 < after or m is None or not m[1] or any(lo <= pc0 < hi for lo, hi in no):
            continue
        after = pc0 + 4 * len(m)
        slot1 = m[2] if len(m) == 4 else m[0]
        if slot1 & 0xFFFFFF03 != 0x46803A03 or (m[1] >> 29) & 3 == 3:
            continue
        n += 1
        front = set(_flow(pc0, decode(*m)[1], pc0 + 4 * len(m))[0])
        for dist in range(1, MTLR_RET_GAP + 1):
            nxt: set[int] = set()
            for pc in front:
                if (q := read(pc)) is None or not q[1]:
                    continue
                atoms, br = decode(*q)
                if br is not None and (br in (0, 0x02000000) or br >> 25 == 0x41):
                    bad.append(f"{pc0:#x} -> {pc:#x}: {'CALL' if br >> 25 == 0x41 else 'RET'} {dist} after MTLR")
                elif not any(a.unit == "lsu" and a.op == 0x2C for a in atoms):
                    nxt.update(_flow(pc, br, pc + 4 * len(q))[0])
            front = nxt
    return n, bad


def audit_stage2_blob(
    code: bytes,
    base: int,
    *,
    skip: Iterable[tuple[int, int]] = (),
    only: Iterable[tuple[int, int]] = (),
    check_widths: bool = True,
    check_subword: bool = True,
) -> tuple[list[str], list[str]]:
    """Run shared TM5800 full-width ALU and quirk-2.1 subword-load audits on a Stage-2 blob, except the ranges in `skip`
    (stored templates: data here, with audits of their own)."""
    w_bad = audit_widths(code, base, only=only, data=skip) if check_widths else []
    s_bad = audit_code(code, base, skip=skip)[1] if check_subword else []
    return w_bad, s_bad
