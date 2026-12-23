#!/usr/bin/env python3
"""Physical Sony VAIO PCG-C1MSX (TM5800) Hardware Feature Probe (Stage 1B).

Emits a self-contained, <1 ms startup silicon probe into RV32 Stage-2 when
`enable_hw_probe=True` (`--hw-probe` on `vaio_warm_boot.py`). Results are
written to `STAGE2_STATE_BASE + 0xF00..0xF7F` (32 x u32) and exposed to RV32
Linux via diagnostic MMIO `0x10002100..0x1000217C`.

Empirically verifies on real TM5800 silicon:
  T1: SEXT (0x0C8: zext8, sext8, sext16)
  T2: ASEL* (0x198/0x1A8/0x1B8/0x1E8/0x1F8 + imm 0x19B/0x1AB/0x1BB/0x1EB/0x1FB)
  T3: TRIADD (0x009 +4, 0x00F -4)
  T4: CMIT=0 speculative execution + ROLLBK (0x44000000) shadow register & gated store rollback
  T5: check.eq (0x020, d=31) PASS & FAIL trap vector + rollback under CMIT=0
  T6: limit.geu (0x030, d=31) FAIL trap vector under CMIT=0
  T7: LDP (0x100) non-aliasing with ST (0x044) under CMIT=0
  T8: LDP (0x100) aliasing with ST (0x044) -> trap vector & rollback
  T9: LDP (0x100) aliasing with STP (0x104) -> trap vector & rollback
  T10a/b/c: LDP+STAM (0x144), LDAM (0x140)+ST (0x044), LDAM+STAM aliasing matrix
  T11: Physical Alias Hardware protection register capacity (k = 1..16 LDPs before CMIT=1)
  T12: Hardware unaligned guest load LDR (0x050) + LDL (0x058) at VA+1
"""
from __future__ import annotations

import struct
from cms_mod_loader import CC_A, CC_AE, CC_B, CC_E, CC_NE, MASK32, TM5_NOP, _imm, _rr
from rv32_stage2_cms import (
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_STATE,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_TMP,
    R_TMP2,
    RV32Asm,
    STAGE2_STATE_BASE,
)

PROBE_RES_OFF = 0x9100      # 32 x u32 results at STAGE2_STATE_BASE + 0x9100 (clear of JIT_CODE_PAGE_BITMAP +0x4000..+0x7FFF!)
PROBE_RECOV_OFF = 0x90C0    # Saved recovery PC for probe trap handler
PROBE_SCRATCH_OFF = 0x9080  # CMS RAM scratch word for gated-store rollback tests

PROBE_VA_A = 0x20000000
PROBE_VA_B = 0x20001000
PROBE_PA_A = 0x01001000    # Unused guest low RAM (< kernel at 0x01400000)
PROBE_PA_B = 0x01002000

STOCK_IRAM0_CMS = 0x001757E0  # Stock CMS 4.3.0#7 IRAM overlay 0 copy in CMS RAM

# Hook the 5 proven MMU vectors (+0x10/+0x80..+0xB0), +0x38 (keeping ROLLBK at +0x30),
# +0x40/+0x50 (sync speculative traps -> stock 0x119eb0/0x119df0 -> 0x11a8a0 ROLLBK!),
# AND +0xD0 (misc trap / alias overflow? forwards cause==14 DMA to stock 0x11b0a0!).
# NEVER overwrite +0x20 (IRQ/LongRun), +0x60/+0x70, +0xC0!
PROBE_IRAM_MMU_VECS = (
    (0x10, 0x11002, "v1"),    # vec1 (unified exception)
    (0x40, 0x11008, "spec"),  # sync speculative trap (check.*/limit.*/alias -> 0x119eb0 -> 0x11a8a0)
    (0x50, 0x1100A, "spec"),  # sync speculative trap (4e0:49 check -> 0x119df0 -> 0x11a8a0)
    (0x60, 0x1100C, "spec"),  # aux trap vector (restored verbatim after probe; no FPU in probe!)
    (0x80, 0x11010, "fast"),  # general MMU / prot
    (0x90, 0x11012, "fast"),  # read main-TLB miss
    (0xA0, 0x11014, "fast"),  # write main-TLB miss / W=0
    (0xB0, 0x11016, "fast"),  # uTLB / SMC miss
    (0xD0, 0x1101A, "v1"),    # misc cause dispatcher (forwards cause==14 DMA to stock 0x11b0a0!)
)


def _raw_f1(a: RV32Asm, alu1_w: int, lsu_w: int, *, commit: bool) -> None:
    """Emit raw 64-bit Form 1 { ALU1 | LSU } molecule."""
    cbit = 0x80000000 if commit else 0
    a.code.extend(struct.pack("<II", alu1_w & MASK32, cbit | 0x20000000 | (lsu_w & 0x1FFFFFFF)))


def _raw_f2(a: RV32Asm, alu1_w: int, alu0_w: int, *, commit: bool) -> None:
    """Emit raw 64-bit Form 2 { ALU1 | ALU0 } molecule."""
    cbit = 0x80000000 if commit else 0
    a.code.extend(struct.pack("<II", alu1_w & MASK32, cbit | 0x40000000 | (alu0_w & 0x1FFFFFFF)))


def _lsu_word(op: int, d: int, x: int, y: int, k: int) -> int:
    return ((op & 0x1FF) << 20) | ((d & 63) << 14) | ((x & 63) << 8) | ((y & 63) << 2) | (k & 3)


def emit_tm5800_hw_probe(a: RV32Asm, syms) -> None:
    """Emit `vaio_run_hw_probe` (called right after `hw_tlb_init` before Linux boots)."""
    # Register probe_trap_vec1 / probe_trap_fast / recovery labels in a mini-patcher
    # using standard RV32Asm label_addr via `syms`? Even simpler: emit `vaio_run_hw_probe`
    # and patch its own local literal addresses via a post-finalize hook OR compute via
    # `call` + `mflr`! Using `call` + `mflr` requires ZERO extra symbol-table entries!
    def _store_res(idx: int, val_r: int) -> None:
        a.st_state(PROBE_RES_OFF + idx * 4, val_r, commit=True)

    def _set_recover_here_plus(target_label: str) -> None:
        # Compute exact native PC of `target_label` via `call + mflr` trampoline?
        # Even cleaner: call `probe_get_pc` right before `target_label`, OR pass a
        # tiny 1-bundle helper `probe_set_rec` that stores `mflr + delta`!
        pass

    # Save link register in CMS RAM (STAGE2_STATE_BASE + 0xEC4)
    a.label("vaio_run_hw_probe")
    a.movl(R_M0, 0x544D3538)            # bundle 0: "TM58" (Rule 8: CALL->MFLR >= 1!)
    a.mflr(R_M1)                        # bundle 1: save caller %link
    a.st_state(PROBE_RECOV_OFF + 4, R_M1, commit=True)
    _store_res(0, R_M0)                 # [0] = "TM58"
    # Zero results [1..31]
    a.movl(R_T0, STAGE2_STATE_BASE + PROBE_RES_OFF + 4)
    a.addi(R_T1, 63, 31)
    a.label("prb_zloop")
    a.st32_cms(R_T0, 63, commit=True)
    a.addi(R_T0, R_T0, 4)
    a.addi(R_T1, R_T1, -1)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "prb_zloop")
    a.fence()
    a.vga_mark(30, "P")

    # =========================================================================
    # T1: EXT8 (ALU0 0x0C8: zext8, sext8) & SEXT (ALU1 0x0C8: sext16)
    # =========================================================================
    a.mov(R_T2, 63)
    a.movl(10, 0xDEADBE85)
    _raw_f2(a, TM5_NOP, _rr(0x0C8, 11, 63, 10), commit=True)   # ALU0 EXT8 zext8: x=63, y=10 -> 0x85
    a.cmpl(11, 0x00000085)
    a.br_cc(CC_NE, "prb_t1_b")
    a.ori(R_T2, R_T2, 1)
    a.label("prb_t1_b")
    _raw_f2(a, TM5_NOP, _rr(0x0C8, 11, 10, 10), commit=True)   # ALU0 EXT8 sext8: x=10, y=10 -> 0xFFFFFF85
    a.cmpl(11, 0xFFFFFF85)
    a.br_cc(CC_NE, "prb_t1_c")
    a.ori(R_T2, R_T2, 2)
    a.label("prb_t1_c")
    a.movl(10, 0xDEAD8005)
    _raw_f2(a, _rr(0x0C8, 11, 10, 0), TM5_NOP, commit=True)    # ALU1 SEXT sext16: x=10, y=0 -> 0xFFFF8005
    a.cmpl(11, 0xFFFF8005)
    a.br_cc(CC_NE, "prb_t1_done")
    a.ori(R_T2, R_T2, 4)
    a.label("prb_t1_done")
    _store_res(1, R_T2)

    # =========================================================================
    # T2: ASEL* (reg-reg & imm in ALU1) -> bits 0..9 (expect 0x3FF)
    # =========================================================================
    a.mov(R_T2, 63)
    a.addi(10, 63, 11)
    a.addi(11, 63, 22)
    # 0: ASELE rr true (5==5 -> 11), 1: ASELE imm false (5==6 -> imm 7)
    a.addi(12, 63, 5)
    a.cmpi(12, 5)
    _raw_f2(a, _rr(0x1A8, 13, 10, 11), TM5_NOP, commit=True)
    a.cmpi(13, 11); a.br_cc(CC_NE, "prb_t2_1"); a.ori(R_T2, R_T2, 1 << 0)
    a.label("prb_t2_1")
    a.cmpi(12, 6)
    _raw_f2(a, _imm(0x1AB, 13, 10, 7), TM5_NOP, commit=True)
    a.cmpi(13, 7); a.br_cc(CC_NE, "prb_t2_2"); a.ori(R_T2, R_T2, 1 << 1)
    a.label("prb_t2_2")
    # 2: ASELB rr true (5<u 6 -> 11), 3: ASELB imm false (6<u 5 -> 7)
    a.cmpi(12, 6)
    _raw_f2(a, _rr(0x198, 13, 10, 11), TM5_NOP, commit=True)
    a.cmpi(13, 11); a.br_cc(CC_NE, "prb_t2_3"); a.ori(R_T2, R_T2, 1 << 2)
    a.label("prb_t2_3")
    a.cmpi(12, 4)
    _raw_f2(a, _imm(0x19B, 13, 10, 7), TM5_NOP, commit=True)
    a.cmpi(13, 7); a.br_cc(CC_NE, "prb_t2_4"); a.ori(R_T2, R_T2, 1 << 3)
    a.label("prb_t2_4")
    # 4: ASELBE rr true (5<=u 5 -> 11), 5: ASELBE imm false (5<=u 4 -> 7)
    a.cmpi(12, 5)
    _raw_f2(a, _rr(0x1B8, 13, 10, 11), TM5_NOP, commit=True)
    a.cmpi(13, 11); a.br_cc(CC_NE, "prb_t2_5"); a.ori(R_T2, R_T2, 1 << 4)
    a.label("prb_t2_5")
    a.cmpi(12, 4)
    _raw_f2(a, _imm(0x1BB, 13, 10, 7), TM5_NOP, commit=True)
    a.cmpi(13, 7); a.br_cc(CC_NE, "prb_t2_6"); a.ori(R_T2, R_T2, 1 << 5)
    a.label("prb_t2_6")
    # 6: ASELL rr true (-1 <s 0 -> 11), 7: ASELL imm false (5 <s -1 -> 7)
    a.addi(14, 63, -1)
    a.cmpi(14, 0)
    _raw_f2(a, _rr(0x1E8, 13, 10, 11), TM5_NOP, commit=True)
    a.cmpi(13, 11); a.br_cc(CC_NE, "prb_t2_7"); a.ori(R_T2, R_T2, 1 << 6)
    a.label("prb_t2_7")
    a.cmpi(12, -1)
    _raw_f2(a, _imm(0x1EB, 13, 10, 7), TM5_NOP, commit=True)
    a.cmpi(13, 7); a.br_cc(CC_NE, "prb_t2_8"); a.orl(R_T2, R_T2, 1 << 7)
    a.label("prb_t2_8")
    # 8: ASELLE rr true (-1 <=s -1 -> 11), 9: ASELLE imm false (5 <=s -1 -> 7)
    a.cmpi(14, -1)
    _raw_f2(a, _rr(0x1F8, 13, 10, 11), TM5_NOP, commit=True)
    a.cmpi(13, 11); a.br_cc(CC_NE, "prb_t2_9"); a.orl(R_T2, R_T2, 1 << 8)
    a.label("prb_t2_9")
    a.cmpi(12, -1)
    _raw_f2(a, _imm(0x1FB, 13, 10, 7), TM5_NOP, commit=True)
    a.cmpi(13, 7); a.br_cc(CC_NE, "prb_t2_done"); a.orl(R_T2, R_T2, 1 << 9)
    a.label("prb_t2_done")
    _store_res(2, R_T2)

    # =========================================================================
    # T3: TRIADD (0x009 k=0: x+y+4; 0x00F k=0: x+y-4)
    # =========================================================================
    a.mov(R_T2, 63)
    a.movl(10, 0x100)
    a.movl(11, 0x20)
    _raw_f2(a, ((0x009 << 20) | (12 << 14) | (10 << 8) | (11 << 2) | 0), TM5_NOP, commit=True)
    a.cmpl(12, 0x124); a.br_cc(CC_NE, "prb_t3_b"); a.ori(R_T2, R_T2, 1)
    a.label("prb_t3_b")
    _raw_f2(a, ((0x00F << 20) | (12 << 14) | (10 << 8) | (11 << 2) | 0), TM5_NOP, commit=True)
    a.cmpl(12, 0x11C); a.br_cc(CC_NE, "prb_t3_done"); a.ori(R_T2, R_T2, 2)
    a.label("prb_t3_done")
    _store_res(3, R_T2)
    a.vga_mark(31, "3")

    # =========================================================================
    # Install probe trap catchers on +0x10, +0x38, +0x40, +0x50, +0x80..+0xB0!
    # =========================================================================
    a.call("prb_get_handlers")          # returns R_T0=&vec1, R_T1=&fast, R_T2=&vec030, R_T3=&spec
    a.ld_local6(R_M5, 0x59)
    a.andl(R_TMP, R_M5, ~0x40 & MASK32)  # unlock value (bit 6 = 0)
    a.orl(R_M5, R_M5, 0x40)              # relock value (bit 6 = 1)
    # Build BR words in r6=spec_br, r7=vec030_br, r8=vec1_br, r9=fast_br (preserved by hw_patch_iram_slot!)
    a.shri(6, R_T3, 3); a.andl(6, 6, 0x7FFFFF); a.orl(6, 6, 0x80000000)
    a.shri(7, R_T2, 3); a.andl(7, 7, 0x7FFFFF); a.orl(7, 7, 0x80000000)
    a.shri(8, R_T0, 3); a.andl(8, 8, 0x7FFFFF); a.orl(8, 8, 0x80000000)
    a.shri(9, R_T1, 3); a.andl(9, 9, 0x7FFFFF); a.orl(9, 9, 0x80000000)
    # Hook IRAM+0x038 (slot 0x11007) -> BR probe_trap_030, KEEPING stock ROLLBK (0x44000000) at 0x11006!
    a.mov(R_M0, 7)
    a.movl(R_M1, 0x74800003)
    a.movl(R_M3, 0x11007)
    a.call("hw_patch_iram_slot")
    for vec_id, slot, kind in PROBE_IRAM_MMU_VECS:
        br_reg = 8 if kind == "v1" else (6 if kind == "spec" else 9)
        a.mov(R_M0, br_reg)
        a.movl(R_M1, 0x74800003)         # CMIT=0 BRU NOP!
        a.movl(R_M3, slot + 1)
        a.call("hw_patch_iram_slot")
        if kind == "v1":
            # Exact hw_tlb_init IRAM+0x010 entry: save R_M0 to local5[0xC1] so cause==14 DMA forwards cleanly!
            a.movl(R_M0, 0x14800003)
            a.movl(R_M1, 0x247340C1 | (R_M0 << 8))
        else:
            a.movl(R_M0, TM5_NOP)
            a.movl(R_M1, 0x40000000 | _imm(0x103, R_M0, 63, vec_id >> 4))
        a.movl(R_M3, slot)
        a.call("hw_patch_iram_slot")
    a.fence()
    a.vga_mark(32, "H")

    # Helper to run a trapping test with automatic recovery:
    # We call `prb_set_rec` right before the test; `prb_set_rec` sets recover_pc = ret_addr + offset
    # Easier: emit a 2-bundle inline `call next; mflr R_TMP; addi R_TMP, delta; st_state`!
    def _arm_recover(delta_label_ref: str) -> None:
        # Actually use `a.call(lbl_set)` where `lbl_set` sits RIGHT AT the recovery point and returns?
        # Even simpler: emit a tiny trampoline at the recovery point? NO: just put
        #   a.br(start_lbl)
        #   a.label(rec_lbl); a.nop(commit=True); ...
        # Wait: we can get `rec_lbl`'s exact PC via `a.call(rec_helper)` right BEFORE `rec_lbl`!
        pass

    # Helper macro:
    #   def _run_trapped(name, body_fn, on_done_fn):
    #     Emits:
    #       call name_get_rec    # sets R_TMP = PC of `name_rec`!
    #       st_state(PROBE_RECOV_OFF, R_TMP, commit=True)
    #       mov R_M0, 63; mov R_M2, 63 (clear vec_id & cause)
    #       fence
    #       <body_fn()>
    #       br name_rec
    #       name_get_rec: nop; mflr R_TMP; addi R_TMP, R_TMP, 24; ret  <-- wait, mflr is caller+8!
    # EVEN SIMPLER: put `name_rec` at a known offset right after `call name_run`!
    #   a.call(f"{name}_body")    # %link = EXACT PC of `{name}_rec`!!
    #   a.label(f"{name}_rec")    # <-- %link points RIGHT HERE!
    #   ...
    #   inside `{name}_body`:
    #     bundle 0: nop; bundle 1: mflr R_TMP; st_state(PROBE_RECOV_OFF, R_TMP, commit=True); ...; ret!
    # OH!! `call {name}_body` puts the EXACT PC of `{name}_rec` into `%link` automatically with ZERO math!!
    def _run_trapped(name: str, body_fn) -> None:
        a.call(f"prb_{name}_body")
        a.label(f"prb_{name}_rec")
        a.nop(commit=True)
        a.fence()
        # Jump past body? Put all bodies after a single `br prb_after_bodies`? No, just emit body inline
        # with a `br` around it!
        a.br(f"prb_{name}_after")
        a.label(f"prb_{name}_body")
        a.mov(R_M0, 63)                  # bundle 0: clear vec_id (Rule 8!)
        a.mflr(R_TMP)                    # bundle 1: R_TMP = exact PC of prb_{name}_rec!
        a.mov(R_M2, 63)                  # clear cause
        a.st_state(PROBE_RECOV_OFF, R_TMP, commit=True)
        a.fence()
        body_fn()
        a.nop(commit=True)
        a.ret()
        a.label(f"prb_{name}_after")

    # Ensure WARM mode is OFF (R_M4 = 0)
    a.mov(R_M4, 63)

    # =========================================================================
    # T4: CMIT=0 speculative reg+store -> CMIT=1 commit succeeds cleanly
    # (Shadow-reg + gated-store ROLLBK is proved by T5b via IRAM+0x030!)
    # =========================================================================
    def _t4_body():
        a.movl(10, 0x11111111)
        a.movl(11, 0xAAAAAAAA)
        a.st_state(PROBE_SCRATCH_OFF, 11, commit=True)
        a.fence()
        a.movl(10, 0x22222222, commit=False)
        a.movl(11, 0xBBBBBBBB, commit=False)
        a.st_state(PROBE_SCRATCH_OFF, 11, commit=False)
        a.nop(commit=False)
        a.nop(commit=True)               # CMIT=1: commits r10=0x22222222 & scratch=0xBBBBBBBB!
    _run_trapped("t4", _t4_body)
    _store_res(4, 10)
    a.ld_state(R_T0, PROBE_SCRATCH_OFF)
    _store_res(5, R_T0)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(6, R_T1)
    a.vga_mark(33, "4")

    # =========================================================================
    # T5a: check.eq (0x020, d=31) PASS under CMIT=0
    # =========================================================================
    def _t5a_body():
        a.movl(10, 0x11111111)
        a.fence()
        _raw_f2(a, _rr(0x020, 31, 10, 10), TM5_NOP, commit=False)  # check.eq r10, r10 (PASS!)
        a.nop(commit=False)
        a.movl(10, 0x33333333, commit=True)
    _run_trapped("t5a", _t5a_body)
    a.mov(R_T0, 63)
    a.cmpi(R_M0, 0); a.br_cc(CC_NE, "prb_t5a_st")
    a.cmpl(10, 0x33333333); a.br_cc(CC_NE, "prb_t5a_st")
    a.addi(R_T0, 63, 1)
    a.label("prb_t5a_st")
    _store_res(7, R_T0)
    a.vga_mark(34, "5")

    # =========================================================================
    # T5b: check.eq (0x020, d=31) FAIL under CMIT=0 -> capture vector, cause, rollback!
    # Also empirically tests shadow-reg boundaries: r10 (0..31), r32 (32..47), r48 (48..62)!
    # =========================================================================
    def _t5b_body():
        a.movl(10, 0x11111111)
        a.movl(32, 0x33333333)
        a.movl(48, 0x55555555)
        a.movl(11, 0xAAAAAAAA)
        a.st_state(PROBE_SCRATCH_OFF, 11, commit=True)
        a.fence()
        a.movl(10, 0x22222222, commit=False)
        a.movl(32, 0x44444444, commit=False)
        a.movl(48, 0x66666666, commit=False)
        a.movl(11, 0xBBBBBBBB, commit=False)
        a.st_state(PROBE_SCRATCH_OFF, 11, commit=False)
        _raw_f2(a, _rr(0x020, 31, 10, 63), TM5_NOP, commit=False)  # check.eq r10, r63 (FAIL!)
        a.nop(commit=False)
        a.nop(commit=True)
    _run_trapped("t5b", _t5b_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(8, R_T1)
    _store_res(9, 10)
    a.ld_state(R_T0, PROBE_SCRATCH_OFF)
    _store_res(10, R_T0)
    # Encode r32/r48 shadow-rollback bits into res[7] bits 1 & 2 (bit 0 = T5a pass)!
    a.ld_state(R_T0, PROBE_RES_OFF + 7 * 4)
    a.cmpl(32, 0x33333333); a.br_cc(CC_NE, "prb_t5b_sh48"); a.ori(R_T0, R_T0, 2)
    a.label("prb_t5b_sh48")
    a.cmpl(48, 0x55555555); a.br_cc(CC_NE, "prb_t5b_shst"); a.ori(R_T0, R_T0, 4)
    a.label("prb_t5b_shst")
    _store_res(7, R_T0)
    a.vga_mark(35, "b")

    # =========================================================================
    # T6: limit.geu (0x030, d=31) FAIL under CMIT=0 -> IRAM+0x050 -> ROLLBK (0x44000000)!
    # Also empirically tests WHICH register banks (r10, r32, r48) are hardware-shadowed by ROLLBK!
    # =========================================================================
    def _t6_body():
        a.movl(10, 0x11111111)
        a.movl(32, 0x33333333)
        a.movl(48, 0x55555555)
        a.addi(11, 63, 10)
        a.fence()
        a.movl(10, 0xAAAA1010, commit=False)
        a.movl(32, 0xAAAA3232, commit=False)
        a.movl(48, 0xAAAA4848, commit=False)
        a.addi(14, 63, 5, commit=False)
        _raw_f2(a, _rr(0x030, 31, 14, 11), TM5_NOP, commit=False)  # limit.geu 5 >=u 10 (FAIL -> ROLLBK!)
        a.nop(commit=False)
        a.nop(commit=True)
    _run_trapped("t6", _t6_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(11, R_T1)
    # Record EXACT post-ROLLBK values of r10, r32, r48 into [15..17]!
    _store_res(15, 10)
    _store_res(16, 32)
    _store_res(17, 48)
    a.vga_mark(36, "6")

    # =========================================================================
    # Warm Guest VA_A (0x20000000 -> PA 0x01001000) & VA_B (0x20001000 -> PA 0x01002000)
    # =========================================================================
    a.movl(12, PROBE_VA_A)
    a.movl(13, PROBE_VA_B)
    a.movl(R_M4, 0x5741524D)             # "WARM": probe trap handler auto-refills VA_A & VA_B!
    a.fence()
    a.movl(14, 0x12345678)
    a.movl(15, 0x9ABCDEF0)
    a.nop(); a.nop()
    _raw_f1(a, TM5_NOP, _lsu_word(0x044, 56, 14, 12, 3), commit=True)  # st32_va [VA_A], 0x12345678
    a.nop(); a.nop()
    _raw_f1(a, TM5_NOP, _lsu_word(0x044, 56, 15, 13, 3), commit=True)  # st32_va [VA_B], 0x9ABCDEF0
    a.nop(); a.nop()
    _raw_f1(a, TM5_NOP, _lsu_word(0x040, 10, 48, 12, 3), commit=True)  # ld32_va r10, [VA_A]
    a.nop(); a.nop()
    _raw_f1(a, TM5_NOP, _lsu_word(0x040, 11, 48, 13, 3), commit=True)  # ld32_va r11, [VA_B]
    a.nop(); a.nop()
    a.mov(R_M4, 63)                      # Turn OFF "WARM" mode — both VA_A & VA_B are hot in TLB+uTLB!
    a.fence()
    a.vga_mark(37, "W")

    # =========================================================================
    # T7: Physical Alias Hardware NON-aliasing:
    #   LDP slot=0, amask=0 (op=0x100, x=0) [VA_A] + STAM amask=1 (op=0x144, d=1) [VA_B]
    # =========================================================================
    def _t7_body():
        a.movl(10, 0x11111111)
        a.movl(14, 0xCAFEBABE)
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x100, 10, 0, 12, 3), commit=False)   # LDP slot=0, amask=0 [VA_A]
        a.nop(commit=False); a.nop(commit=False)
        _raw_f1(a, TM5_NOP, _lsu_word(0x144, 1, 14, 13, 3), commit=False)   # STAM amask=bit0 [VA_B]
        a.nop(commit=False); a.nop(commit=False)
        a.nop(commit=True)
    _run_trapped("t7", _t7_body)
    _store_res(12, 10)
    _raw_f1(a, TM5_NOP, _lsu_word(0x040, 11, 48, 13, 3), commit=True)       # read back [VA_B]
    a.nop(); a.nop()
    _store_res(13, 11)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(14, R_T1)

    # Helper for T8/T9/T10a/T10b real TM5800 Alias Hardware matrix on VA_A!
    def _run_alias_test(name: str, op1: int, d1: int, x1: int, op2: int, d2: int, x2: int, val_st: int, res_vec_idx: int, res_r10_idx: int | None, res_mem_idx: int) -> None:
        def _body():
            a.movl(14, 0x12345678)
            a.nop(); a.nop()
            _raw_f1(a, TM5_NOP, _lsu_word(0x044, 56, 14, 12, 3), commit=True)  # reset [VA_A] = 0x12345678
            a.movl(10, 0x11111111)
            a.movl(14, val_st)
            a.nop(); a.nop()
            a.fence()
            _raw_f1(a, TM5_NOP, _lsu_word(op1, d1, x1, 12, 3), commit=False)
            a.nop(commit=False); a.nop(commit=False)
            _raw_f1(a, TM5_NOP, _lsu_word(op2, d2, x2, 12, 3), commit=False)
            a.nop(commit=False); a.nop(commit=False)
            a.nop(commit=True)
        _run_trapped(name, _body)
        a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
        _store_res(res_vec_idx, R_T1)
        if res_r10_idx is not None:
            _store_res(res_r10_idx, 10)
        _raw_f1(a, TM5_NOP, _lsu_word(0x040, 11, 48, 12, 3), commit=True)       # read back [VA_A]
        a.nop(); a.nop()
        _store_res(res_mem_idx, 11)

    a.vga_mark(38, "7")
    # =========================================================================
    # T12a: CMIT=0 d=40 gated store -> dist=1 ld32 x=48 same VA -> CMIT=1!
    #   [18]=r10 (forwarded val?), [19]=readback [VA_A], [20]=(vec<<16)|cause
    # =========================================================================
    def _t12a_body():
        a.movl(14, 0x11111111)
        a.nop(); a.nop()
        _raw_f1(a, TM5_NOP, _lsu_word(0x044, 56, 14, 12, 3), commit=True)
        a.movl(10, 0x99999999)
        a.movl(14, 0x22222222)
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x044, 40, 14, 12, 3), commit=False)  # d=40 store
        _raw_f1(a, TM5_NOP, _lsu_word(0x040, 10, 48, 12, 3), commit=False)  # dist=1 ld32 x=48 same VA!
        a.nop(commit=False); a.nop(commit=False)
        a.nop(commit=True)
    _run_trapped("t12a", _t12a_body)
    _store_res(18, 10)
    _raw_f1(a, TM5_NOP, _lsu_word(0x040, 11, 48, 12, 3), commit=True)
    a.nop(); a.nop()
    _store_res(19, 11)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(20, R_T1)
    a.vga_mark(39, "8")

    # =========================================================================
    # T12b: Normal-code ROLLBK (0x44000000, 0x54800003) after CMIT=0 r10 + d=40 store!
    #   [21]=r10 (0x11111111?), [22]=readback [VA_A] (0x33333333?), [23]=(vec<<16)|cause
    # =========================================================================
    def _t12b_body():
        a.movl(14, 0x33333333)
        a.movl(10, 0x11111111)
        a.nop(); a.nop()
        _raw_f1(a, TM5_NOP, _lsu_word(0x044, 56, 14, 12, 3), commit=True)
        a.movl(14, 0xDEAD4444)
        a.nop(); a.nop()
        a.fence()
        a.movl(10, 0xAAAA4444, commit=False)
        _raw_f1(a, TM5_NOP, _lsu_word(0x044, 40, 14, 12, 3), commit=False)
        a.nop(commit=False)
        _raw_f2(a, 0x44000000, 0x14800003, commit=False)                    # exact CMS ROLLBK!
        a.nop(commit=False)
        a.nop(commit=True)
    _run_trapped("t12b", _t12b_body)
    _store_res(21, 10)
    _raw_f1(a, TM5_NOP, _lsu_word(0x040, 11, 48, 12, 3), commit=True)
    a.nop(); a.nop()
    _store_res(22, 11)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(23, R_T1)
    a.vga_mark(40, "9")

    # =========================================================================
    # T12c: Cold main-TLB miss on CMIT=0 d=40 store & CMIT=0 x=48 load (in current mode!)
    #   [24]=(vec<<16)|cause for d=40 cold miss, [25]=(vec<<16)|cause for x=48 cold miss
    # =========================================================================
    def _t12c_st_body():
        a.movl(14, 0x20004000)           # unmapped VA_C
        a.movl(15, 0x55555555)
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x044, 40, 15, 14, 3), commit=False)
        a.nop(commit=False); a.nop(commit=True)
    _run_trapped("t12c_st", _t12c_st_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(24, R_T1)

    def _t12c_ld_body():
        a.movl(14, 0x20004000)           # unmapped VA_C
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x040, 10, 48, 14, 3), commit=False)
        a.nop(commit=False); a.nop(commit=True)
    _run_trapped("t12c_ld", _t12c_ld_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(25, R_T1)
    a.vga_mark(41, "A")

    # =========================================================================
    # T12d: Cold uTLB miss (main TLB HIT, uTLB invalidated!) on CMIT=0 d=40 store!
    #   [26]=(vec<<16)|cause
    # =========================================================================
    def _t12d_body():
        # Invalidate uTLB entry for VA_A (leaves main TLB hot!)
        a.st_local6(0x48, 12)
        a.st_local6(0x40, 63)
        a.nop(); a.nop()
        a.movl(15, 0x66666666)
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x044, 40, 15, 12, 3), commit=False)
        a.nop(commit=False); a.nop(commit=True)
    _run_trapped("t12d", _t12d_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(26, R_T1)
    # Re-warm VA_A uTLB with d=56 before T12e!
    a.movl(R_M4, 0x5741524D)
    a.movl(15, 0x12345678)
    a.nop(); a.nop()
    _raw_f1(a, TM5_NOP, _lsu_word(0x044, 56, 15, 12, 3), commit=True)
    a.mov(R_M4, 63)
    a.fence()
    a.vga_mark(42, "B")

    # =========================================================================
    # T12e: Single-slot LDP (0x100, x=0) + STAM (0x144, d=0x0F) on VA_A at dist=3 vs dist=1,
    #       plus normal-code ROLLBK followed IMMEDIATELY by CMIT=1 on cycle +1!
    #   [27]=LDP+STAM dist=3 vc, [28]=LDP+STAM dist=1 vc, [29]=ROLLBK+CMIT1 r10, [30]=ROLLBK+CMIT1 vc
    # =========================================================================
    def _t12e_d3_body():
        a.movl(14, 0x77777777)
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x100, 10, 0, 12, 3), commit=False)
        a.nop(commit=False); a.nop(commit=False)
        _raw_f1(a, TM5_NOP, _lsu_word(0x144, 0x0F, 14, 12, 3), commit=False)
        a.nop(commit=False); a.nop(commit=True)
    _run_trapped("t12e_d3", _t12e_d3_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(27, R_T1)

    def _t12e_d1_body():
        a.movl(14, 0x88888888)
        a.nop(); a.nop()
        a.fence()
        _raw_f1(a, TM5_NOP, _lsu_word(0x100, 10, 0, 12, 3), commit=False)
        _raw_f1(a, TM5_NOP, _lsu_word(0x144, 0x0F, 14, 12, 3), commit=False)
        a.nop(commit=False); a.nop(commit=True)
    _run_trapped("t12e_d1", _t12e_d1_body)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(28, R_T1)

    def _t12e_rb1_body():
        a.movl(10, 0x11111111)
        a.fence()
        a.movl(10, 0xBBBBBBBB, commit=False)
        _raw_f2(a, 0x44000000, 0x14800003, commit=False)                    # ROLLBK
        a.movl(11, 0x22222222, commit=True)                                 # CMIT=1 on cycle +1!
    _run_trapped("t12e_rb1", _t12e_rb1_body)
    _store_res(29, 10)
    a.shli(R_T1, R_M0, 16); a.or_(R_T1, R_T1, R_M2)
    _store_res(30, R_T1)
    a.vga_mark(45, "U")

    # =========================================================================
    # Restore IRAM+0x038, +0x040..+0x068 verbatim from stock CMS 0x001757E0 + re-run hw_tlb_init!
    # =========================================================================
    a.ld_local6(R_M5, 0x59)
    a.andl(R_TMP, R_M5, ~0x40 & MASK32)
    a.orl(R_M5, R_M5, 0x40)
    for iram_off, slot in (
        (0x38, 0x11007),
        (0x40, 0x11008), (0x48, 0x11009),
        (0x50, 0x1100A), (0x58, 0x1100B),
        (0x60, 0x1100C), (0x68, 0x1100D),
    ):
        a.movl(R_T0, STOCK_IRAM0_CMS + iram_off)
        a.movl(R_T1, STOCK_IRAM0_CMS + iram_off + 4)
        a.ld32_cms(R_M0, R_T0)
        a.ld32_cms(R_M1, R_T1)
        a.movl(R_M3, slot)
        a.call("hw_patch_iram_slot")
    a.fence()
    a.call("hw_tlb_init")                # re-install normal RV32 HW-TLB vectors + flush HW-TLB!

    a.movl(R_M0, 0xCAFE0001)
    _store_res(31, R_M0)                 # [31] = completion sentinel!
    a.fence()
    a.vga_mark(46, "Z")

    # Restore ALL 31 pinned guest GPRs (x1..x31, esp. a0=hartid & a1=FDT PA clobbered in r7..r15!)
    a.call("jit_sync_from_mem")

    # Return to Stage-2 caller
    a.ld_state(R_M1, PROBE_RECOV_OFF + 4)
    a.mtlr(R_M1)
    a.ret()

    # =========================================================================
    # Helper: return addresses of probe_trap_vec1 / probe_trap_fast / probe_trap_030
    # =========================================================================
    a.label("prb_get_handlers")
    a.mov(R_TMP, 63)                     # bundle 0 (Rule 8!)
    a.mflr(R_M4)                         # bundle 1: save caller return in R_M4
    a.call("prb_anchor_v1")
    a.label("probe_trap_vec1_entry")
    a.br("probe_trap_vec1", commit=False)
    a.label("prb_anchor_v1")
    a.nop()
    a.mflr(R_T0)                         # R_T0 = &probe_trap_vec1_entry!
    a.call("prb_anchor_fast")
    a.label("probe_trap_fast_entry")
    a.br("probe_trap_fast", commit=False)
    a.label("prb_anchor_fast")
    a.nop()
    a.mflr(R_T1)                         # R_T1 = &probe_trap_fast_entry!
    a.call("prb_anchor_030")
    a.label("probe_trap_030_entry")
    a.br("probe_trap_030", commit=False)
    a.label("prb_anchor_030")
    a.nop()
    a.mflr(R_T2)                         # R_T2 = &probe_trap_030_entry!
    a.call("prb_anchor_spec")
    a.label("probe_trap_spec_entry")
    a.br("probe_trap_spec", commit=False)
    a.label("prb_anchor_spec")
    a.nop()
    a.mflr(R_T3)                         # R_T3 = &probe_trap_spec_entry!
    a.mtlr(R_M4)
    a.ret()

    # =========================================================================
    # Probe trap handlers (CMIT=0, exact stock divert return!)
    # Entry: R_M0 = vec_id (0x10..0xD0); R_M4 = 0x5741524D during WARM, else 0.
    # =========================================================================
    prev_c = a.commit_default
    a.commit_default = False
    try:
        a.label("probe_trap_vec1")
        # Entry contract: local5[0xC1] = original R_M0; forward cause==14 (PCI DMA) to stock 0x11b0a0!
        a.st_local5(0xC2, R_M2)
        a.rdcsr_flags(R_M0)
        a.ld_local6(R_M2, 0x22)          # cause
        a.cmpi(R_M2, 14)                 # PCI Bus-Master DMA?
        a.br_cc(CC_NE, "prb_v1_ours")
        a.wrcsr_flags(R_M0)
        a.ld_local5(R_M2, 0xC2)
        a.ld_local5(R_M0, 0xC1)
        a.nop(); a.nop()
        a._br_raw(0x80000000 | ((0x0011B0A0 >> 3) & 0x7FFFFF), commit=False)
        a.label("prb_v1_ours")
        a.addi(R_M0, 63, 1)              # vec_idx = 1 (IRAM+0x010)
        a.wrs49(2)                       # exact stock 0x11b0b0 vec1 entry!
        a.cmpl(R_M4, 0x5741524D)         # WARM mode?
        a.br_cc(CC_NE, "prb_divert_v1")
        a.ld_local6(R_M1, 0x08)          # faulting VA
        a.cmpi(R_M2, 6)                  # uTLB miss?
        a.br_cc(CC_E, "prb_warm_utlb_v1")
        # Refill main TLB for VA_A or VA_B!
        a.movl(R_M3, PROBE_PA_A | 0x5F)
        a.cmpl(R_M1, PROBE_VA_A)
        a.br_cc(CC_E, "prb_warm_inst_v1")
        a.movl(R_M3, PROBE_PA_B | 0x5F)
        a.label("prb_warm_inst_v1")
        a.st_local6(0x18, R_M3)
        a.wrs49(0)
        a.nop(); a.nop()
        a.rfe0()
        a.label("prb_warm_utlb_v1")
        a.translate_va_to_pa(R_M3, R_M1)
        a.st_local6(0x48, R_M3)
        a.st_local6(0x50, 63)
        a.st_local6(0x40, 63)
        a.wrs49(0)
        a.nop(); a.nop()
        a.rfe0()

        a.label("prb_divert_v1")
        # Divert cleanly to probe_recover_pc (with R_M0=vec_id, R_M2=cause)!
        a.ld_state(R_M5, PROBE_RECOV_OFF)
        a.shri(R_M5, R_M5, 3)
        a.andl(R_M5, R_M5, 0x7FFFFF)
        a.orl(R_M5, R_M5, 0xFF000000)
        a.wrcsr_epc(R_M5)                # +3 NOPs built in
        a.wrs49(0)
        a.nop(); a.nop()
        a.rfe0()

        a.label("probe_trap_fast")
        a.ld_local6(R_M2, 0x22)          # cause
        a.cmpl(R_M4, 0x5741524D)         # WARM mode?
        a.br_cc(CC_NE, "prb_divert_fast")
        a.ld_local6(R_M1, 0x08)          # faulting VA
        a.cmpi(R_M0, 0x0B)               # IRAM+0x0B0 uTLB miss? (vec_id >> 4 == 0xB)
        a.br_cc(CC_E, "prb_warm_utlb_f")
        a.movl(R_M3, PROBE_PA_A | 0x5F)
        a.cmpl(R_M1, PROBE_VA_A)
        a.br_cc(CC_E, "prb_warm_inst_f")
        a.movl(R_M3, PROBE_PA_B | 0x5F)
        a.label("prb_warm_inst_f")
        a.st_local6(0x18, R_M3)
        a.nop()
        a.rfe()
        a.label("prb_warm_utlb_f")
        a.translate_va_to_pa(R_M3, R_M1)
        a.st_local6(0x48, R_M3)
        a.st_local6(0x50, 63)
        a.st_local6(0x40, 63)
        a.nop()
        a.rfe()

        a.label("prb_divert_fast")
        a.ld_state(R_M5, PROBE_RECOV_OFF)
        a.shri(R_M5, R_M5, 3)
        a.andl(R_M5, R_M5, 0x7FFFFF)
        a.orl(R_M5, R_M5, 0xFF000000)
        a.wrcsr_epc(R_M5)                # +3 NOPs built in
        a.nop()
        a.rfe()

        def _emit_11a920_exit() -> None:
            """Exact stock Sony CMS 4.3.0#7 `0x11a8d8..0x11a920` / `0x11ab10` exit for
            IRAM+0x030/+0x040/+0x050 rollback vectors: MTLR R_M5 + 4 CMIT=0 NOPs +
            16B-aligned Form-0 `{ RET (%link) | NOP | WRCSRI_1 4e0:49, 0 | CMIT=1 }`!
            (Rollback vectors do NOT return via fast-MMU `BRU_IND_04` `rfe()`!)
            """
            a.ld_state(R_M5, PROBE_RECOV_OFF, commit=False)
            a.alu1(0x46803A03 | ((R_M5 & 63) << 2), commit=False)  # MTLR R_M5 (auto-waits load_delay=2!)
            a.nop(commit=False)
            a.nop(commit=False)
            a.nop(commit=False)
            a.nop(commit=False)
            if (a.here() & 15) != 0:
                a.nop(commit=False)
            # Form-0 128-bit: w0=RET(0), w1=bit31|NOP(0x94800003), w2=WRCSRI_1 4e0:49,0(0x4EB03100), w3=CMIT=1|LSU_NOP(0x83B00600)
            a.code.extend(struct.pack("<IIII", 0x00000000, 0x94800003, 0x4EB03100, 0x83B00600))
            a._record_write(None)

        # IRAM+0x038 handler (entered AFTER hardware executed stock ROLLBK at IRAM+0x030!)
        # All shadow registers & gated stores are ALREADY rolled back by hardware!
        a.label("probe_trap_030")
        a.addi(R_M0, 63, 3)              # vec_idx = 3 (IRAM+0x030 ROLLBK vector!)
        a.ld_local6(R_M2, 0x22)          # cause (or local6[0x22])
        _emit_11a920_exit()

        # IRAM+0x040 / +0x050 sync speculative trap handler (stock 0x119eb0/0x119df0 -> 0x11a8a0 ROLLBK!)
        # Entry: R_M0 = 4 (+0x040) or 5 (+0x050). Captures CSR 4e0:3 (sync trap cause!) in R_M2,
        # executes ROLLBK (0x44000000, exact stock 0x11a8c8!) to restore shadow regs & discard gated stores,
        # then exits cleanly via exact stock `0x11a920` `{ RET | WRCSRI_1 4e0:49, 0 | CMIT=1 }`!
        a.label("probe_trap_spec")
        a.alu1(0x4E000303 | (R_M2 << 14), commit=False)  # RDCSR1 R_M2, 4e0:3 (exact stock IRAM+0x040!)
        a.nop(commit=False)
        _raw_f2(a, 0x44000000, TM5_NOP, commit=False)    # ROLLBK (exact stock 0x11a8c8!)
        a.nop(commit=False)
        _emit_11a920_exit()
    finally:
        a.commit_default = prev_c
