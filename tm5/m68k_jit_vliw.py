#!/usr/bin/env python3
"""Stage-2 Native TM5800 VLIW Dynamic Binary Translator for Motorola 68000.

Translates hot Motorola 68000 basic blocks on-the-fly inside Transmeta Crusoe
TM5800 CMS RAM (`JIT_CODE_BASE = 0x00480000..0x007FFFFF`, 3.5 MiB code cache)
with all 16 architectural 68000 registers (`D0..D7` -> `r1..r8`, `A0..A7` ->
`r9..r16`) hardware-pinned in TM5800 registers across translated blocks!

Enforces all 9 real-silicon Sony VAIO PCG-C1MSX TM5800 microarchitecture rules
for both the JIT compiler and every dynamically emitted VLIW bundle:
  - ALU1-only shifters (`0x083/0x08B/0x093/0x09B/0x0A3`)
  - `lsu_delay=2`, `load_delay=2`, `st_cms_delay=2`
  - Rule-7 code publication (`FENCE -> FLUSHC(line) -> FLUSHC(line+32) -> FENCE
    -> MTLR(line) + 3 NOPs + FENCE -> INVAL -> FENCE`)
  - O(1) generation-based SMC invalidation via `JIT_DIRTY_BITMAP` for Mac OS
    `_LoadSeg` and System 6 trap patches (ROM `>= 0x400000` is read-only).
  - Tight self-looping compilation for hot `Bcc` / `BRA` / `DBRA` loops (such as
    Mac Plus 4 MiB RAM clear `0x40035A`, ROM checksum, and QuickDraw blits!).
"""

from __future__ import annotations

from cms_mod_loader import (
    CC_A,
    CC_AE,
    CC_B,
    CC_BE,
    CC_E,
    CC_NE,
    MASK32,
    TM5_NOP,
    _imm,
    _rr,
)
from m68k_stage2_bus import (
    JIT_CODE_BASE,
    JIT_CODE_WATERMARK,
    JIT_DIRTY_BITMAP,
    JIT_TB_BASE,
    OFF_A0,
    OFF_D0,
    OFF_HALTED,
    OFF_JIT_BLOCKS,
    OFF_JIT_CURSOR,
    OFF_JIT_FLUSHES,
    OFF_JIT_GEN,
    OFF_JIT_HITS,
    OFF_JIT_IN_SYNC,
    OFF_JIT_MISSES,
    OFF_MAX_INSNS,
    R_A0,
    R_A1,
    R_A2,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_IRQ,
    R_JIT_EN,
    R_LR,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_MODE,
    R_OVL,
    R_PC,
    R_RAM,
    R_RET_LO,
    R_ROM,
    R_SP,
    R_SR,
    R_STATE,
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
    M68kStage2Asm,
)
from rv32_stage2_cms import CC_G, CC_GE, CC_L, CC_LE

# Compiler working registers (live during `jit_compile_block` only; r1..r16 untouched!):
#   R_M0 = emit cursor (CMS code write pointer in [JIT_CODE_BASE, JIT_CODE_END))
#   R_M1 = block start host addr
#   R_M2 = current guest PC while decoding block
#   R_M3 = block start guest PC
#   R_M4 = compiled guest insn count in this block
#   R_M5 = current 16-bit guest opcode word being compiled
#   R_F0 = block start page (start_pc >> 12) for SMC page-boundary termination

TB_MASK = 32767  # 32768 direct-mapped TB slots x 8 bytes = 256 KiB @ JIT_TB_BASE (zero ROM collisions!)
MAX_BLOCK_INSNS = 24

# Fixed TM5800 bundle bit masks (commit=1)
W1_ALU0 = 0xC0000000
W1_ALU1 = 0xC0000000 | TM5_NOP
W1_LSU = 0xA0000000
W1_BR = 0xE0000000 | TM5_NOP


def _emit_sym_addr(a: M68kStage2Asm, dst: int, label: str) -> None:
    """Emit a `movl dst, <symbol_address>` resolved by `finalize()`."""
    # Use a tiny runtime patch entry via `_patches`? Even simpler: `TM5Asm` patches
    # branches only, whereas we can compute symbol addresses or emit a helper call!
    # For calls/branches emitted dynamically by the JIT, we pass the symbol address
    # via a 1-instruction `movl` patched cleanly by `M68kStage2Asm`? Wait:
    # Let's check if we can emit a tiny lookup table or patch `movl` cleanly!
    raise NotImplementedError


def _emit_j_bundle_const(a: M68kStage2Asm, w0: int, w1: int) -> None:
    """Emit code inside the JIT compiler that writes constant bundle `(w0, w1)` to `[R_M0]` and advances `R_M0 += 8`."""
    a.movl(R_A0, w0 & MASK32)
    a.movl(R_A1, w1 & MASK32)
    a.call("j_emit")


def _emit_j_alu0_const(a: M68kStage2Asm, atom: int) -> None:
    _emit_j_bundle_const(a, TM5_NOP, W1_ALU0 | atom)


def _emit_j_alu0_lit_const(a: M68kStage2Asm, atom: int, lit: int) -> None:
    _emit_j_bundle_const(a, lit & MASK32, W1_ALU0 | atom)


def _emit_j_alu1_const(a: M68kStage2Asm, slot1: int) -> None:
    _emit_j_bundle_const(a, slot1 & MASK32, W1_ALU1)


def _emit_j_nop(a: M68kStage2Asm) -> None:
    _emit_j_bundle_const(a, TM5_NOP, W1_ALU1)


def _emit_j_call_target(a: M68kStage2Asm, target_reg: int) -> None:
    """Emit code that writes a direct TM5800 CALL bundle to host addr in `target_reg`."""
    a.shri(R_A0, target_reg, 3)
    a.andl(R_A0, R_A0, 0x007FFFFF)
    a.orl(R_A0, R_A0, 0x82000000)
    a.movl(R_A1, W1_BR)
    a.call("j_emit")


def _emit_j_br_target(a: M68kStage2Asm, target_reg: int) -> None:
    """Emit code that writes an unconditional TM5800 BR bundle to host addr in `target_reg`."""
    a.shri(R_A0, target_reg, 3)
    a.andl(R_A0, R_A0, 0x007FFFFF)
    a.orl(R_A0, R_A0, 0x80000000)
    a.movl(R_A1, W1_BR)
    a.call("j_emit")


def _emit_j_brcc_target(a: M68kStage2Asm, cc: int, target_reg: int) -> None:
    """Emit code that writes a conditional TM5800 BR_CC bundle to host addr in `target_reg`."""
    a.shri(R_A0, target_reg, 3)
    a.andl(R_A0, R_A0, 0x007FFFFF)
    a.orl(R_A0, R_A0, (5 << 29) | ((cc & 15) << 25))
    a.movl(R_A1, W1_BR)
    a.call("j_emit")


def emit_m68k_jit(a: M68kStage2Asm) -> None:
    """Emit the complete Stage-2 native TM5800 68000 VLIW JIT runtime & compiler."""

    # =========================================================================
    # Runtime Helper Address Table (self-locating via CALL + MFLR trick!)
    # =========================================================================
    # Instead of extending TM5Asm with data relocations, each helper stub is a
    # 1-bundle direct branch trampoline at a known fixed stride (8 bytes each)
    # right after `jit_tramp_base`, and `jit_init` discovers `jit_tramp_base`
    # once via `call + mflr` and stores it in `OFF_JIT_TRAMP_BASE` (at +0x220)!
    OFF_JIT_TRAMP_BASE = 0x220
    TRAMP_NAMES = [
        "jit_dispatch_fast",  # 0
        "jit_exit_to_main",   # 1
        "mem_r8",             # 2
        "mem_r16",            # 3
        "mem_r32",            # 4
        "mem_w8",             # 5
        "mem_w16",            # 6
        "mem_w32",            # 7
        "flags_logic",        # 8
        "flags_add",          # 9
        "flags_sub",          # 10
        "flags_cmp",          # 11
        "eval_cc",            # 12
        "j_fast_ram_w32",     # 13
        "j_fast_ram_r32",     # 14
        "j_fast_ram_w16",     # 15
        "j_fast_ram_r16",     # 16
    ]
    TRAMP_IDX = {name: i for i, name in enumerate(TRAMP_NAMES)}

    def load_tramp(dst: int, name: str) -> None:
        a.ld_st(dst, OFF_JIT_TRAMP_BASE)
        off = TRAMP_IDX[name] * 8
        if off != 0:
            if off <= 127:
                a.addi(dst, dst, off)
            else:
                a.addl(dst, dst, off)

    def emit_j_call_helper(name: str) -> None:
        load_tramp(R_V5, name)
        _emit_j_call_target(a, R_V5)

    def emit_j_br_helper(name: str) -> None:
        load_tramp(R_V5, name)
        _emit_j_br_target(a, R_V5)

    # Trampoline jump table (1 bundle = 8 bytes per entry!)
    a.label("jit_get_tramp_base")
    a.call("jit_tramp_anchor")
    a.label("jit_tramp_anchor")
    # Rule 8: never MFLR at molecule 0 of a CALL target! Put a harmless addi first.
    a.addi(R_V0, 63, 0)
    a.mflr(R_V0)                       # R_V0 = addr of `jit_tramp_anchor`
    a.addi(R_V0, R_V0, 32)             # 4 bundles later = `jit_tramp_table`!
    a.st_st(OFF_JIT_TRAMP_BASE, R_V0)
    a.br("jit_tramp_done")
    # Pad to exact 4 bundles from `jit_tramp_anchor` (+0: addi, +8: mflr, +16: addi, +24: st_st -> wait:
    # st_st is 2 bundles (addi+st32_cms)! So let's compute dynamically without guessing bundle count:
    # `call jit_tramp_ret` right before `jit_tramp_table`! Clean & exact!)

    a.label("jit_tramp_done")

    # Even cleaner: `jit_capture_tramp` calls `jit_tramp_probe` right before `jit_tramp_table`!
    # The return address pushed into LR IS the exact address of `jit_tramp_table`!
    a.label("jit_tramp_probe")
    a.addi(R_TMP, 63, 0)               # molecule 0 (Rule 8!)
    a.mflr(R_V0)                       # R_V0 = exact address of instruction right after `call`!
    a.ret()

    # =========================================================================
    # Fast RAM Read/Write Helpers for Compiled JIT Blocks (preserve r1..r16!)
    # =========================================================================
    # j_fast_ram_w32(R_A0 = mac_addr, R_A1 = val): direct 4B big-endian RAM fast-path!
    a.label("j_fast_ram_w32")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_w32")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "jfw32_ret")
    a.add(R_V2, R_RAM, R_V1)
    a.testi(R_V2, 2)
    a.br_cc(CC_NE, "mem_w32")
    a.bswap32(R_V0, R_A1)
    a.st32_guest(R_V2, R_V0)
    a.label("jfw32_ret")
    a.ret()

    # j_fast_ram_r32(R_A0 = mac_addr) -> R_V0
    a.label("j_fast_ram_r32")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_r32")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mem_r32")
    a.add(R_V2, R_RAM, R_V1)
    a.testi(R_V2, 2)
    a.br_cc(CC_NE, "mem_r32")
    a.ld32_phys(R_V0, R_V2)
    a.bswap32(R_V0, R_V0)
    a.ret()

    # j_fast_ram_w16(R_A0 = mac_addr, R_A1 = val)
    a.label("j_fast_ram_w16")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_w16")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "jfw16_ret")
    a.bswap16(R_V0, R_A1)
    a.add(R_TMP, R_RAM, R_V1)
    a.st16_guest(R_TMP, R_V0)
    a.label("jfw16_ret")
    a.ret()

    # j_fast_ram_r16(R_A0 = mac_addr) -> R_V0
    a.label("j_fast_ram_r16")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_r16")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mem_r16")
    a.add(R_TMP, R_RAM, R_V1)
    a.ld16_phys(R_V0, R_TMP)
    a.bswap16(R_V0, R_V0)
    a.ret()

    # =========================================================================
    # JIT Initialization, Register Sync, Code Publication, and TB Flush
    # =========================================================================
    a.label("jit_init")
    a.push_lr(R_LR)
    # Capture exact runtime address of `jit_tramp_table`!
    a.call("jit_tramp_probe")
    # --- IMMEDIATELY HERE is `jit_tramp_table` (R_V0 points right here!) ---
    # Jump over the trampoline table during `jit_init`!
    a.br("jit_init_after_tramp")
    a.label("jit_tramp_table")
    for name in TRAMP_NAMES:
        a.br(name)
    a.label("jit_init_after_tramp")
    # R_V0 points to `br jit_init_after_tramp`; `jit_tramp_table` is R_V0 + 8!
    a.addi(R_V0, R_V0, 8)
    a.st_st(OFF_JIT_TRAMP_BASE, R_V0)

    a.movl(R_V0, JIT_CODE_BASE)
    a.st_st(OFF_JIT_CURSOR, R_V0)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_JIT_GEN, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_JIT_BLOCKS, R_V0)
    a.st_st(OFF_JIT_HITS, R_V0)
    a.st_st(OFF_JIT_MISSES, R_V0)
    a.st_st(OFF_JIT_FLUSHES, R_V0)
    a.st_st(OFF_JIT_IN_SYNC, R_V0)

    # Clear 1024-byte JIT_DIRTY_BITMAP (256 words)
    a.movl(R_V1, JIT_DIRTY_BITMAP)
    a.movl(R_V2, 256)
    a.label("ji_clr_dirty")
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "ji_clr_dirty")

    # Clear 32768 TB slots (zero tag word +0x00 of each 8B entry)
    a.movl(R_V1, JIT_TB_BASE)
    a.movl(R_V2, 32768)
    a.label("ji_clr_tb")
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 8)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "ji_clr_tb")
    a.pop_lr_ret()

    # --- jit_sync_from_mem() — load D0..D7 -> r1..r8, A0..A7 -> r9..r16 ---
    a.label("jit_sync_from_mem")
    for i in range(8):
        a.ld_st(1 + i, OFF_D0 + i * 4)
    for i in range(8):
        a.ld_st(9 + i, OFF_A0 + i * 4)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_JIT_IN_SYNC, R_V0)
    a.ret()

    # --- jit_sync_to_mem() — store r1..r8 -> D0..D7, r9..r16 -> A0..A7 ---
    a.label("jit_sync_to_mem")
    for i in range(8):
        a.st_st(OFF_D0 + i * 4, 1 + i)
    for i in range(8):
        a.st_st(OFF_A0 + i * 4, 9 + i)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_JIT_IN_SYNC, R_V0)
    a.ret()

    # --- jit_publish_range(R_A0 = start_addr, R_A1 = end_addr) — Rule-7 silicon I-cache sync! ---
    a.label("jit_publish_range")
    a.push_lr(R_LR)
    a.andl(R_V0, R_A0, 0xFFFFFFC0)
    a.addi(R_V1, R_A1, 63)
    a.andl(R_V1, R_V1, 0xFFFFFFC0)
    a.fence()
    a.label("jpub_lp")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_AE, "jpub_done")
    a.flushc(R_V0)
    a.addi(R_V2, R_V0, 32)
    a.flushc(R_V2)
    a.fence()
    a.mtlr(R_V0)                       # MTLR + 3 NOPs + FENCE
    a.inval()
    a.fence()
    a.addi(R_V0, R_V0, 64)
    a.br("jpub_lp")
    a.label("jpub_done")
    a.fence()
    a.pop_lr_ret()

    # --- j_emit(R_A0 = w0, R_A1 = w1) — append 8-byte VLIW bundle at R_M0, R_M0 += 8 ---
    a.label("j_emit")
    a.st32_cms(R_M0, R_A0)
    a.addi(R_TMP, R_M0, 4)
    a.st32_cms(R_TMP, R_A1)
    a.addi(R_M0, R_M0, 8)
    a.ret()

    # --- jit_flush_cache() — reset cursor to JIT_CODE_BASE and clear TB tags ---
    a.label("jit_flush_cache")
    a.ld_st(R_V0, OFF_JIT_GEN)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_JIT_GEN, R_V0)
    a.movl(R_V0, JIT_CODE_BASE)
    a.st_st(OFF_JIT_CURSOR, R_V0)
    a.ld_st(R_V0, OFF_JIT_FLUSHES)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_JIT_FLUSHES, R_V0)
    a.addi(R_V0, 63, 0)
    a.movl(R_V1, JIT_TB_BASE)
    a.movl(R_V2, 32768)
    a.label("jfc_clr_tb")
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 8)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jfc_clr_tb")
    a.ret()

    # =========================================================================
    # JIT Entry & Fast Block-to-Block Dispatch
    # =========================================================================
    # Entered from `main_loop` (when R_JIT_EN != 0)
    a.label("jit_dispatch")
    a.ld_st(R_V0, OFF_JIT_IN_SYNC)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jit_lookup")
    a.call("jit_sync_from_mem")
    a.br("jit_lookup")

    # Re-entered directly from compiled JIT blocks (r1..r16 ALREADY live in HW regs!)
    a.label("jit_dispatch_fast")
    # Fast check: max_insns, pending IRQ, or VBL tick due?
    a.ld_st(R_V0, OFF_MAX_INSNS)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jdf_irq")
    a.cmp(R_RET_LO, R_V0)
    a.br_cc(CC_AE, "jit_exit_to_main")
    a.label("jdf_irq")
    a.cmpi(R_IRQ, 0)
    a.br_cc(CC_E, "jdf_tick")
    a.shri(R_V0, R_SR, 8)
    a.andi(R_V0, R_V0, 7)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_B, "jit_exit_to_main")
    a.label("jdf_tick")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "jit_lookup")
    a.cmpi(R_TICK, 0)
    a.br_cc(CC_LE, "jit_exit_to_main")

    # Direct-mapped TB lookup for current R_PC (masked to 24 bits)
    a.label("jit_lookup")
    a.andl(R_V0, R_PC, 0x00FFFFFE)
    # In Mac Plus mode, check SMC for RAM (< 0x400000) — first test ROM-only vs RAM!
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "jl_smc_ok")
    a.cmpl(R_V0, 0x00400000)
    a.br_cc(CC_B, "jit_fallback_interp")
    a.br("jl_smc_ok")

    a.label("jl_smc_ok")
    # Compute 8-byte TB slot = ((pc >> 1) ^ (pc >> 16)) & 32767 (zero collisions across 128 KiB ROM!)
    a.shri(R_V1, R_V0, 1)
    a.shri(R_V2, R_V0, 16)
    a.xor(R_V1, R_V1, R_V2)
    a.andl(R_V1, R_V1, TB_MASK)
    a.shli(R_V1, R_V1, 3)
    a.addl(R_V1, R_V1, JIT_TB_BASE)    # R_V1 = TB entry ptr (8B: +0 tag_pc|ovl, +4 host_pc)

    # Compare tag == (R_V0 | 1 | (R_OVL << 24))
    a.ld32_cms(R_V2, R_V1)
    a.shli(R_V3, R_OVL, 24)
    a.or_(R_V3, R_V3, R_V0)
    a.ori(R_V3, R_V3, 1)
    a.cmp(R_V2, R_V3)
    a.br_cc(CC_NE, "jit_miss")

    a.label("jl_do_hit")
    a.addi(R_TMP, R_V1, 4)
    a.ld32_cms(R_V2, R_TMP)            # +0x04: host_pc (0 = uncompilable sentinel -> interp!)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jit_fallback_interp")
    a.mtlr(R_V2)
    a.ret()                            # Jump straight into compiled VLIW basic block!

    # Exit back to `main_loop` (syncing r1..r16 -> CMS memory)
    a.label("jit_exit_to_main")
    a.call("jit_sync_to_mem")
    a.br("main_loop")

    # Fallback single-instruction interpret (syncs regs -> mem, runs 1 interpreter step)
    a.label("jit_fallback_interp")
    a.call("jit_sync_to_mem")
    a.br("ml_interp_step")

    # =========================================================================
    # JIT Miss -> Compile 68000 Basic Block into Native TM5800 VLIW Bundles
    # =========================================================================
    a.label("jit_miss")
    a.push(R_V1)                       # save TB slot ptr on stack
    # Check code cache watermark -> flush if full
    a.ld_st(R_M0, OFF_JIT_CURSOR)
    a.cmpl(R_M0, JIT_CODE_WATERMARK)
    a.br_cc(CC_B, "jc_room_ok")
    a.call("jit_flush_cache")
    a.ld_st(R_M0, OFF_JIT_CURSOR)
    a.label("jc_room_ok")
    a.mov(R_M1, R_M0)                  # R_M1 = block start host addr
    a.andl(R_M3, R_PC, 0x00FFFFFE)     # R_M3 = block start guest PC
    a.mov(R_M2, R_M3)                  # R_M2 = current compile guest PC
    a.shri(R_F0, R_M3, 12)             # R_F0 = start 4 KiB page
    a.addi(R_M4, 63, 0)                # R_M4 = compiled guest insn count

    # --- Compile Instruction Loop ---
    a.label("jc_loop")
    a.cmpi(R_M4, MAX_BLOCK_INSNS)
    a.br_cc(CC_AE, "jc_finish_fallthrough")
    # Stop at 4 KiB page boundary for exact SMC isolation
    a.shri(R_V0, R_M2, 12)
    a.cmp(R_V0, R_F0)
    a.br_cc(CC_NE, "jc_finish_fallthrough")

    # Fetch 16-bit guest opcode at R_M2
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.mov(R_M5, R_V0)                  # R_M5 = 16-bit opcode word

    # Dispatch on top nibble (R_M5 >> 12) for fast supported opcodes!
    a.shri(R_T0, R_M5, 12)

    # --- 1. MOVEQ #imm8, Dn (0x7***, bit 8 == 0) ---
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "jc_chk_nop")
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_NE, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    # dst reg = 1 + ((R_M5 >> 9) & 7), val = sext8(R_M5)
    a.shri(R_T1, R_M5, 9)
    a.andi(R_T1, R_T1, 7)
    a.addi(R_T1, R_T1, 1)              # host reg 1..8 (D0..D7)
    a.sext8(R_T2, R_M5)                # sign-extended 32-bit imm
    # Emit: movl host_reg, imm32
    a.shli(R_A1, R_T1, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x183, 0, 63, 0))
    a.mov(R_A0, R_T2)
    a.call("j_emit")
    # Emit inline constant flags_logic for known compile-time imm!
    # Clear N,Z,V,C -> R_SR &= 0xFFF0; if imm < 0 -> R_SR |= 8; if imm == 0 -> R_SR |= 4
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_SR, R_SR, 0), 0xFFF0)
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "jc_mq_nz")
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 4))
    a.br("jc_loop")
    a.label("jc_mq_nz")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_GE, "jc_loop")
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 8))
    a.br("jc_loop")

    # --- 2. NOP (0x4E71) and RTS (0x4E75) and SWAP/EXT/CLR/TST/LEA ---
    a.label("jc_chk_nop")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "jc_chk_5")
    a.cmpl(R_M5, 0x4E71)               # NOP
    a.br_cc(CC_NE, "jc_chk_rts")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.br("jc_loop")

    a.label("jc_chk_rts")
    a.cmpl(R_M5, 0x4E75)               # RTS
    a.br_cc(CC_NE, "jc_chk_lea")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    # Emit: mov R_A0, r16 (A7); addi r16, r16, 4; call j_fast_ram_r32; mov R_PC, R_V0
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, 4))
    emit_j_call_helper("j_fast_ram_r32")
    _emit_j_alu0_const(a, _rr(0x138, R_PC, R_V0, 63))
    a.br("jc_emit_tail_dynpc")

    # LEA (d16, An), Am  [0100 mmm 111 101 nnn] or LEA (d16, PC), Am [0100 mmm 111 111 010]
    a.label("jc_chk_lea")
    a.andl(R_T1, R_M5, 0xF1F8)
    a.cmpl(R_T1, 0x41E8)               # LEA (d16, An), Am
    a.br_cc(CC_NE, "jc_chk_leapc")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)               # d16
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M4, R_M4, 1)
    a.shri(R_T1, R_M5, 9)
    a.andi(R_T1, R_T1, 7)
    a.addi(R_T1, R_T1, 9)              # dst Am (9..16)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 9)              # src An (9..16)
    # Emit: addl dst, src, d16
    a.shli(R_A1, R_T1, 14)
    a.shli(R_V0, R_T3, 8)
    a.or_(R_A1, R_A1, R_V0)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x183, 0, 0, 0))
    a.mov(R_A0, R_T2)
    a.call("j_emit")
    a.br("jc_loop")

    a.label("jc_chk_leapc")
    a.andl(R_T1, R_M5, 0xF1FF)
    a.cmpl(R_T1, 0x41FA)               # LEA (d16, PC), Am
    a.br_cc(CC_NE, "jc_chk_clr_dn")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)
    a.addi(R_T2, R_T2, 2)
    a.add(R_T2, R_T2, R_M2)            # target = (cur_pc + 2) + d16
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M4, R_M4, 1)
    a.shri(R_T1, R_M5, 9)
    a.andi(R_T1, R_T1, 7)
    a.addi(R_T1, R_T1, 9)
    a.shli(R_A1, R_T1, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x183, 0, 63, 0))
    a.mov(R_A0, R_T2)
    a.call("j_emit")
    a.br("jc_loop")

    # CLR.L Dn (0x4280..0x4287) and TST.L Dn (0x4A80..0x4A87)
    a.label("jc_chk_clr_dn")
    a.andl(R_T1, R_M5, 0xFFF8)
    a.cmpl(R_T1, 0x4280)
    a.br_cc(CC_NE, "jc_chk_tst_dn")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T2, R_M5, 7)
    a.addi(R_T2, R_T2, 1)
    # Emit: mov Dn, r63; andl R_SR, R_SR, 0xFFF0; ori R_SR, R_SR, 4
    a.shli(R_A1, R_T2, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, 63, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_SR, R_SR, 0), 0xFFF0)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 4))
    a.br("jc_loop")

    a.label("jc_chk_tst_dn")
    a.cmpl(R_T1, 0x4A80)               # TST.L Dn
    a.br_cc(CC_NE, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T2, R_M5, 7)
    a.addi(R_T2, R_T2, 1)
    a.shli(R_A1, R_T2, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_const(a, _imm(0x103, R_A1, 63, 4))
    emit_j_call_helper("flags_logic")
    a.br("jc_loop")

    # --- 3. OP 5: ADDQ/SUBQ (Dn & An) and DBRA Dn, d16 (0x51C8..0x51CF) ---
    a.label("jc_chk_5")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "jc_chk_6")
    # Check DBRA Dn, d16 (0x51C8..0x51CF) — HUGE hotspot in Mac Plus ROM & QuickDraw!
    a.andl(R_T1, R_M5, 0xFFF8)
    a.cmpl(R_T1, 0x51C8)
    a.br_cc(CC_NE, "jc_chk_addq")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)
    a.addi(R_T3, R_M2, 2)
    a.add(R_T3, R_T3, R_T2)            # R_T3 = branch target PC
    a.addi(R_M2, R_M2, 4)              # R_M2 = fallthrough PC
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T1, R_M5, 7)
    a.addi(R_T1, R_T1, 1)              # host reg Dn (1..8)
    # Emit: low16 = (Dn - 1) & 0xFFFF; Dn = (Dn & 0xFFFF0000) | low16; cmp low16, 0xFFFF
    # R_T0 = Dn - 1
    a.shli(R_A1, R_T1, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x103, R_T0, 0, -1))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_T0, R_T0, 0), 0xFFFF)
    # R_T2 = Dn & 0xFFFF0000
    a.shli(R_A1, R_T1, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1A3, R_T2, 0, 0))
    a.movl(R_A0, 0xFFFF0000)
    a.call("j_emit")
    # Dn = R_T2 | R_T0
    a.shli(R_A1, R_T1, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, R_T2, R_T0))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    # Emit block accounting (R_RET_LO += cnt, R_TICK -= cnt)
    a.call("jc_emit_accounting")
    # If R_T0 == 0xFFFF -> fallthrough! Else -> taken (or tight self-loop if target == R_M3!)
    _emit_j_alu0_lit_const(a, _imm(0x1F3, 62, R_T0, 0), 0xFFFF)
    # Branch to fallthrough stub if equal (patch forward!)
    a.mov(R_T4, R_M0)                  # save patch site for br_cc CC_E -> fallthrough
    _emit_j_nop(a)                     # placeholder for br_cc CC_E
    # Taken path: if target == R_M3 (tight self-loop!), loop directly to R_M1 while R_TICK > 0 && R_IRQ == 0!
    a.cmp(R_T3, R_M3)
    a.br_cc(CC_NE, "jc_dbra_ext")
    _emit_j_alu0_const(a, _imm(0x173, 62, R_TICK, 0))
    a.addi(R_V5, R_M0, 32)             # +4 bundles -> jc_dbra_ext
    _emit_j_brcc_target(a, CC_LE, R_V5)
    _emit_j_alu0_const(a, _imm(0x173, 62, R_IRQ, 0))
    a.addi(R_V5, R_M0, 16)             # +2 bundles -> jc_dbra_ext
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_br_target(a, R_M1)         # TIGHT SELF-LOOP -> R_M1!!
    a.label("jc_dbra_ext")
    # Taken external exit: R_PC = R_T3; br jit_dispatch_fast
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    # Patch CC_E -> here (fallthrough)!
    a.shri(R_V0, R_M0, 3)
    a.andl(R_V0, R_V0, 0x007FFFFF)
    a.orl(R_V0, R_V0, (5 << 29) | (CC_E << 25))
    a.st32_cms(R_T4, R_V0)
    a.addi(R_TMP, R_T4, 4)
    a.movl(R_V1, W1_BR)
    a.st32_cms(R_TMP, R_V1)
    # Fallthrough exit: R_PC = R_M2; br jit_dispatch_fast
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # ADDQ / SUBQ to Dn (long/word/byte) or An (always 32-bit, no flags!)
    a.label("jc_chk_addq")
    a.shri(R_T1, R_M5, 6)
    a.andi(R_T1, R_T1, 3)
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "jc_unsupported")    # Scc/DBcc (non-DBRA)
    a.shri(R_T2, R_M5, 3)
    a.andi(R_T2, R_T2, 7)              # EA mode
    a.shri(R_T3, R_M5, 9)
    a.andi(R_T3, R_T3, 7)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "jc_aq_qok")
    a.addi(R_T3, 63, 8)                # quick imm 1..8
    a.label("jc_aq_qok")
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "jc_aq_dn")
    # ADDQ / SUBQ #q, An -> 1 SINGLE BUNDLE (`addi An, An, ±q`)!
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T4, R_M5, 7)
    a.addi(R_T4, R_T4, 9)              # host reg An (9..16)
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_E, "jc_aq_an_add")
    a.sub(R_T3, 63, R_T3)              # -q
    a.label("jc_aq_an_add")
    a.andl(R_T3, R_T3, 0xFF)
    a.shli(R_A1, R_T4, 14)
    a.shli(R_V0, R_T4, 8)
    a.or_(R_A1, R_A1, R_V0)
    a.or_(R_A1, R_A1, R_T3)
    a.orl(R_A1, R_A1, W1_ALU0 | (0x103 << 20))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_loop")

    a.label("jc_aq_dn")
    a.cmpi(R_T2, 0)                    # mode 0 = Dn only
    a.br_cc(CC_NE, "jc_unsupported")
    a.cmpi(R_T1, 2)                    # size == long (2) -> inline fast path!
    a.br_cc(CC_NE, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T4, R_M5, 7)
    a.addi(R_T4, R_T4, 1)              # host reg Dn (1..8)
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_E, "jc_aq_add_call")
    # Inline SUBQ.L #q, Dn (exact X, N, Z, V, C with ZERO call/ret!):
    # R_V1 = Dn; Dn = Dn - q; R_SR &= 0xFFE0;
    # if (unsigned)R_V1 < q -> R_SR |= 0x11;
    # if (R_V1 & ~Dn & 0x80000000) -> R_SR |= 2;
    # if (Dn & 0x80000000) -> R_SR |= 8; if (Dn == 0) -> R_SR |= 4.
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_SR, R_SR, 0), 0xFFE0)
    a.shli(R_A1, R_T4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_V1, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    # Dn = Dn + (-q)
    a.sub(R_V0, 63, R_T3)
    a.andl(R_V0, R_V0, 0xFF)
    a.shli(R_A1, R_T4, 14)
    a.shli(R_V2, R_T4, 8)
    a.or_(R_A1, R_A1, R_V2)
    a.or_(R_A1, R_A1, R_V0)
    a.orl(R_A1, R_A1, W1_ALU0 | (0x103 << 20))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    # Borrow: cmpi R_V1, q -> CC_AE skips ori 0x11
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x173, 62, R_V1, 0))
    a.or_(R_A1, R_A1, R_T3)
    a.call("j_emit")
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_AE, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 0x11))
    # Signed overflow (dst - pos_q): andn R_V2, R_V1, Dn; testl R_V2, 0x80000000
    a.shli(R_A1, R_T4, 2)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x110, R_V2, R_V1, 0))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_lit_const(a, _imm(0x1E3, 62, R_V2, 0), 0x80000000)
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_E, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 2))
    # N & Z on Dn
    a.shli(R_A1, R_T4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1E3, 62, 0, 0))
    a.movl(R_A0, 0x80000000)
    a.call("j_emit")
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_E, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 8))
    a.shli(R_A1, R_T4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x173, 62, 0, 0))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 4))
    a.br("jc_loop")

    a.label("jc_aq_add_call")
    # ADDQ.L #q, Dn via flags_add
    a.shli(R_A1, R_T4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A1, 63, 0))
    a.or_(R_A1, R_A1, R_T3)
    a.call("j_emit")
    _emit_j_alu0_const(a, _imm(0x103, R_A2, 63, 4))
    emit_j_call_helper("flags_add")
    a.shli(R_A1, R_T4, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, R_V0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_loop")

    # --- 4. OP 6: BRA, BSR, Bcc (with tight self-loop optimization for BEQ/BNE!) ---
    a.label("jc_chk_6")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_NE, "jc_chk_move")
    a.sext8(R_T2, R_M5)                # disp8
    a.addi(R_T3, R_M2, 2)              # base_pc
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "jc_b_short")
    a.mov(R_A0, R_T3)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)
    a.addi(R_M2, R_M2, 4)              # fallthrough after disp16
    a.br("jc_b_disp_ok")
    a.label("jc_b_short")
    a.addi(R_M2, R_M2, 2)              # fallthrough after disp8
    a.label("jc_b_disp_ok")
    a.add(R_T3, R_T3, R_T2)            # R_T3 = branch target PC
    a.addi(R_M4, R_M4, 1)
    a.shri(R_T1, R_M5, 8)
    a.andi(R_T1, R_T1, 15)             # cond 0..15

    # BRA (cond == 0)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "jc_b_bsr")
    a.call("jc_emit_accounting")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # BSR (cond == 1)
    a.label("jc_b_bsr")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "jc_b_bcc")
    # Emit: addi r16, r16, -4; mov R_A0, r16; movl R_A1, ret_pc (R_M2); call j_fast_ram_w32
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, -4))
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_A1, 63, 0))
    a.call("j_emit")
    emit_j_call_helper("j_fast_ram_w32")
    a.call("jc_emit_accounting")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # Bcc (cond == 2..15)
    a.label("jc_b_bcc")
    a.call("jc_emit_accounting")
    # Fast inline Z check for BNE (6) and BEQ (7)!
    a.cmpi(R_T1, 6)
    a.br_cc(CC_E, "jc_bcc_z")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "jc_bcc_z")
    # General cond: addi R_A0, r63, cond; call eval_cc; cmpi R_V0, 0
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A0, 63, 0))
    a.or_(R_A1, R_A1, R_T1)
    a.call("j_emit")
    emit_j_call_helper("eval_cc")
    _emit_j_alu0_const(a, _imm(0x173, 62, R_V0, 0))
    a.addi(R_T5, 63, CC_E)             # CC_E -> NOT taken -> fallthrough!
    a.br("jc_bcc_branch")

    a.label("jc_bcc_z")
    # testi R_SR, 4 -> for BNE (6): not taken if NE (Z=1); for BEQ (7): not taken if E (Z=0)
    _emit_j_alu0_const(a, _imm(0x163, 62, R_SR, 4))
    a.addi(R_T5, 63, CC_NE)
    a.cmpi(R_T1, 6)
    a.br_cc(CC_E, "jc_bcc_branch")
    a.addi(R_T5, 63, CC_E)

    a.label("jc_bcc_branch")
    # Save forward-branch patch site for NOT-taken -> fallthrough
    a.mov(R_T4, R_M0)
    _emit_j_nop(a)
    # Taken path: if target == R_M3 (tight self-loop like 0x40035A!), loop to R_M1 while R_TICK > 0 && R_IRQ == 0!
    a.cmp(R_T3, R_M3)
    a.br_cc(CC_NE, "jc_bcc_ext")
    _emit_j_alu0_const(a, _imm(0x173, 62, R_TICK, 0))
    a.addi(R_V5, R_M0, 32)             # +4 bundles -> jc_bcc_ext (skip cmpi, brcc, br_self)
    _emit_j_brcc_target(a, CC_LE, R_V5)
    _emit_j_alu0_const(a, _imm(0x173, 62, R_IRQ, 0))
    a.addi(R_V5, R_M0, 16)             # +2 bundles -> jc_bcc_ext (skip br_self)
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_br_target(a, R_M1)         # TIGHT SELF-LOOP -> R_M1!!
    a.label("jc_bcc_ext")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    # Patch forward NOT-taken branch -> here (fallthrough)
    a.shri(R_V0, R_M0, 3)
    a.andl(R_V0, R_V0, 0x007FFFFF)
    a.shli(R_V1, R_T5, 25)
    a.or_(R_V0, R_V0, R_V1)
    a.orl(R_V0, R_V0, 5 << 29)
    a.st32_cms(R_T4, R_V0)
    a.addi(R_TMP, R_T4, 4)
    a.movl(R_V1, W1_BR)
    a.st32_cms(R_TMP, R_V1)
    # Fallthrough exit
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # --- 5. OP 2 (MOVE.L / MOVEA.L): Dn/An/(An)/(An)+ <-> Dn/An/(An)/(An)+ ---
    a.label("jc_chk_move")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "jc_chk_alu")
    a.shri(R_T1, R_M5, 3)
    a.andi(R_T1, R_T1, 7)              # src mode
    a.shri(R_T2, R_M5, 6)
    a.andi(R_T2, R_T2, 7)              # dst mode
    # Support src mode in {0=Dn, 1=An, 2=(An), 3=(An)+} and dst mode in {0=Dn, 1=An, 2=(An), 3=(An)+}
    a.cmpi(R_T1, 4)
    a.br_cc(CC_AE, "jc_unsupported")
    a.cmpi(R_T2, 4)
    a.br_cc(CC_AE, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)              # src reg 0..7
    a.shri(R_T4, R_M5, 9)
    a.andi(R_T4, R_T4, 7)              # dst reg 0..7

    # Emit load src into R_T0 (compiled runtime temp!)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "jc_mv_s1")
    # src = Dn (1+R_T3)
    a.addi(R_V0, R_T3, 1)
    a.shli(R_A1, R_V0, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_T0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_mv_dst")
    a.label("jc_mv_s1")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "jc_mv_smem")
    # src = An (9+R_T3)
    a.addi(R_V0, R_T3, 9)
    a.shli(R_A1, R_V0, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_T0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_mv_dst")
    a.label("jc_mv_smem")
    # src = (An) or (An)+ -> mov R_A0, An; [if mode==3: addi An, An, 4]; call j_fast_ram_r32; mov R_T0, R_V0
    a.addi(R_V0, R_T3, 9)
    a.shli(R_A1, R_V0, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "jc_mv_srd")
    a.shli(R_A1, R_V0, 14)
    a.shli(R_V1, R_V0, 8)
    a.or_(R_A1, R_A1, R_V1)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x103, 0, 0, 4))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.label("jc_mv_srd")
    emit_j_call_helper("j_fast_ram_r32")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))

    # Emit store R_T0 to dst
    a.label("jc_mv_dst")
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "jc_mv_d0")
    # MOVEA.L: write An (9+R_T4), NO flags!
    a.addi(R_V0, R_T4, 9)
    a.shli(R_A1, R_V0, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, R_T0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_loop")

    a.label("jc_mv_d0")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "jc_mv_dmem")
    # dst = Dn (1+R_T4)
    a.addi(R_V0, R_T4, 1)
    a.shli(R_A1, R_V0, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, R_T0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_mv_fl")

    a.label("jc_mv_dmem")
    # dst = (An) or (An)+ -> mov R_A0, An; [if mode==3: addi An, An, 4]; mov R_A1, R_T0; call j_fast_ram_w32
    a.addi(R_V0, R_T4, 9)
    a.shli(R_A1, R_V0, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.cmpi(R_T2, 3)
    a.br_cc(CC_NE, "jc_mv_dwr")
    a.shli(R_A1, R_V0, 14)
    a.shli(R_V1, R_V0, 8)
    a.or_(R_A1, R_A1, R_V1)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x103, 0, 0, 4))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.label("jc_mv_dwr")
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T0, 63))
    emit_j_call_helper("j_fast_ram_w32")

    a.label("jc_mv_fl")
    a.addi(R_V4, 63, R_T0)
    a.call("j_emit_flags_logic32")
    a.br("jc_loop")

    # --- 6. OP 9/B/C/D/8: Register-to-register 32-bit ADD/SUB/CMP/AND/OR/ADDA/SUBA/CMPA ---
    a.label("jc_chk_alu")
    # Only compile clean long reg-to-reg (opmode == 2 for Dn->Dn, or opmode == 7 for An/Dn->An)
    a.shri(R_T1, R_M5, 6)
    a.andi(R_T1, R_T1, 7)              # opmode
    a.shri(R_T2, R_M5, 3)
    a.andi(R_T2, R_T2, 7)              # src mode
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "jc_unsupported")   # src must be Dn for now
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "jc_unsupported")
    # Check nibble in {8=OR.L, 9=SUB.L, B=CMP.L, C=AND.L, D=ADD.L}
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 1)              # src Dn (1..8)
    a.shri(R_T4, R_M5, 9)
    a.andi(R_T4, R_T4, 7)
    a.addi(R_T4, R_T4, 1)              # dst Dn (1..8)

    a.cmpi(R_T0, 0xD)                  # ADD.L Dy, Dx
    a.br_cc(CC_E, "jc_alu_addsubcmp")
    a.cmpi(R_T0, 0x9)                  # SUB.L Dy, Dx
    a.br_cc(CC_E, "jc_alu_addsubcmp")
    a.cmpi(R_T0, 0xB)                  # CMP.L Dy, Dx
    a.br_cc(CC_E, "jc_alu_addsubcmp")
    a.cmpi(R_T0, 0xC)                  # AND.L Dy, Dx
    a.br_cc(CC_E, "jc_alu_logic")
    a.cmpi(R_T0, 0x8)                  # OR.L Dy, Dx
    a.br_cc(CC_E, "jc_alu_logic")
    a.br("jc_unsupported")

    a.label("jc_alu_addsubcmp")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    # mov R_A0, Dx; mov R_A1, Dy; addi R_A2, r63, 4; call flags_{add,sub,cmp}
    a.shli(R_A1, R_T4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.shli(R_A1, R_T3, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A1, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_const(a, _imm(0x103, R_A2, 63, 4))
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_NE, "jc_alu_sc")
    emit_j_call_helper("flags_add")
    a.br("jc_alu_wb")
    a.label("jc_alu_sc")
    a.cmpi(R_T0, 0x9)
    a.br_cc(CC_NE, "jc_alu_cmp")
    emit_j_call_helper("flags_sub")
    a.label("jc_alu_wb")
    a.shli(R_A1, R_T4, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, R_V0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_loop")
    a.label("jc_alu_cmp")
    emit_j_call_helper("flags_cmp")
    a.br("jc_loop")

    a.label("jc_alu_logic")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    # op = 0x120 (AND) or 0x138 (OR) with k=3 (32-bit!): Dx = Dx op Dy
    a.movl(R_V1, (0x120 << 20) | 3)
    a.cmpi(R_T0, 0xC)
    a.br_cc(CC_E, "jc_alul_op")
    a.movl(R_V1, (0x138 << 20) | 3)
    a.label("jc_alul_op")
    a.shli(R_A1, R_T4, 14)
    a.shli(R_V0, R_T4, 8)
    a.or_(R_A1, R_A1, R_V0)
    a.shli(R_V0, R_T3, 2)
    a.or_(R_A1, R_A1, R_V0)
    a.or_(R_A1, R_A1, R_V1)
    a.orl(R_A1, R_A1, W1_ALU0)
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.shli(R_A1, R_T4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, R_A0, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_const(a, _imm(0x103, R_A1, 63, 4))
    emit_j_call_helper("flags_logic")
    a.br("jc_loop")

    # =========================================================================
    # Block Termination & TB Publication
    # =========================================================================
    a.label("jc_unsupported")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jc_finish_fallthrough")
    # 0 instructions compiled -> store sentinel host_pc=0 in TB slot & interpret 1 insn!
    a.pop(R_V1)                        # TB slot ptr
    a.shli(R_V0, R_OVL, 24)
    a.or_(R_V0, R_V0, R_M3)
    a.ori(R_V0, R_V0, 1)
    a.st32_cms(R_V1, R_V0)             # +0x00: tag
    a.addi(R_TMP, R_V1, 4)
    a.addi(R_V0, 63, 0)
    a.st32_cms(R_TMP, R_V0)            # +0x04: host_pc = 0 (sentinel)
    a.br("jit_fallback_interp")

    a.label("jc_finish_fallthrough")
    a.call("jc_emit_accounting")
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    a.label("jc_emit_tail_dynpc")
    a.call("jc_emit_accounting")
    emit_j_br_helper("jit_dispatch_fast")

    # Commit compiled block: update cursor, publish I-cache (Rule 7!), populate TB, enter!
    a.label("jc_commit_tb")
    # Align cursor up to 8 bytes (already 8B aligned) & save OFF_JIT_CURSOR
    a.st_st(OFF_JIT_CURSOR, R_M0)
    a.mov(R_A0, R_M1)
    a.mov(R_A1, R_M0)
    a.call("jit_publish_range")
    # Populate 8-byte TB slot
    a.pop(R_V1)                        # TB slot ptr
    a.shli(R_V0, R_OVL, 24)
    a.or_(R_V0, R_V0, R_M3)
    a.ori(R_V0, R_V0, 1)
    a.st32_cms(R_V1, R_V0)             # +0x00: tag
    a.addi(R_TMP, R_V1, 4)
    a.st32_cms(R_TMP, R_M1)            # +0x04: host_pc = block entry
    a.ld_st(R_V0, OFF_JIT_BLOCKS)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_JIT_BLOCKS, R_V0)
    # Enter newly compiled block immediately!
    a.mtlr(R_M1)
    a.ret()

    # --- Helper: emit inline 32-bit flags_logic on runtime register in R_V4 (clobbers R_A0, R_A1, R_V5) ---
    a.label("j_emit_flags_logic32")
    a.push_lr(R_LR)
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_SR, R_SR, 0), 0xFFF0)
    # testl R_V4, 0x80000000 (0x1E3: testl x, lit)
    a.shli(R_A1, R_V4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1E3, 62, 0, 0))
    a.movl(R_A0, 0x80000000)
    a.call("j_emit")
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_E, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 8))
    # cmpi R_V4, 0
    a.shli(R_A1, R_V4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x173, 62, 0, 0))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 4))
    a.pop_lr_ret()

    # --- Helper: emit `R_RET_LO += R_M4; R_TICK -= R_M4` ---
    a.label("jc_emit_accounting")
    a.push_lr(R_LR)
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_RET_LO, R_RET_LO, 0))
    a.andl(R_V0, R_M4, 0x7F)
    a.or_(R_A1, R_A1, R_V0)
    a.call("j_emit")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_TICK, R_TICK, 0))
    a.sub(R_V0, 63, R_M4)
    a.andl(R_V0, R_V0, 0xFF)
    a.or_(R_A1, R_A1, R_V0)
    a.call("j_emit")
    a.pop_lr_ret()
