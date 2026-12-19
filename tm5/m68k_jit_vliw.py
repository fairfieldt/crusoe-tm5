#!/usr/bin/env python3
"""Stage-2 Native TM5800 VLIW Dynamic Binary Translator for Motorola 68000 (JIT v2).

Translates hot Motorola 68000 basic blocks on-the-fly inside Transmeta Crusoe
TM5800 CMS RAM (`JIT_CODE_BASE = 0x00490000..0x00C00000`, 7.44 MiB code cache)
with all 16 architectural 68000 registers (`D0..D7` -> `r1..r8`, `A0..A7` ->
`r9..r16`) hardware-pinned in TM5800 registers across translated blocks!

Enforces all real-silicon Sony VAIO PCG-C1MSX TM5800 microarchitecture rules
for both the JIT compiler and every dynamically emitted VLIW bundle:
  - ALU1-only shifters (`0x080/0x083/0x088/0x08B/0x090/0x093/0x098/0x09B/0x0A3`)
  - `lsu_delay=2`, `load_delay=2`, `st_cms_delay=2`
  - Rule-7 code publication (`FENCE -> FLUSHC(line) -> FLUSHC(line+32) -> FENCE
    -> MTLR(line) + 3 NOPs + FENCE -> INVAL -> FENCE`)
  - O(1) page-dirty SMC invalidation via `JIT_DIRTY_BITMAP` (covers both Mac ROM
    and System 6 / `_LoadSeg` RAM code!).
  - Full JIT v2 coverage:
    * Unified 11-mode EA resolver: `Dn`, `An`, `(An)`, `(An)+`, `-(An)`,
      `(d16,An)`, `(d8,An,Xn.W/L)`, `(xxx).W`, `(xxx).L`, `(d16,PC)`, `#imm`
    * `MOVE.B/W/L`, `MOVEA.W/L`, `MOVEQ`
    * `OP 0`: `ORI/ANDI/SUBI/ADDI/EORI/CMPI` (`.B/.W/.L` on `Dn` & memory EAs)
    * `OP 4`: `NOP`, `RTS`, `LEA`, `PEA`, `JSR`, `JMP`, `CLR.B/W/L`, `TST.B/W/L`,
      `SWAP`, `EXT.W/L`, `NOT.B/W/L`, `NEG.B/W/L`, `LINK`, `UNLK`,
      `MOVEM.L <list>,-(An)` & `MOVEM.L (An)+,<list>`
    * `OP 5`: `ADDQ/SUBQ` (`.B/.W/.L` on `Dn`, `An`, memory EAs), `DBRA`
    * `OP 6`: `BRA` (tight self-loop!), `BSR`, all 14 `Bcc` with inline CCR checks
      and tight self-looping
    * `OP 8/9/B/C/D`: `OR/SUB/CMP/EOR/AND/ADD` (`.B/.W/.L`, all EAs, both dirs),
      `ADDA/SUBA/CMPA` (`.W/.L`), `MULU.W/MULS.W`, `EXG`
    * `OP E`: register & immediate `ASL/ASR/LSL/LSR/ROL/ROR` (`.B/.W/.L`) with
      fast hardware ALU1 32-bit path for `LSL/LSR/ROL/ROR`!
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

TB_MASK = 32767  # 32768 direct-mapped TB slots x 8 bytes = 256 KiB @ JIT_TB_BASE
MAX_BLOCK_INSNS = 48

# Fixed TM5800 bundle bit masks (commit=1)
W1_ALU0 = 0xC0000000
W1_ALU1 = 0xC0000000 | TM5_NOP
W1_LSU = 0xA0000000
W1_BR = 0xE0000000 | TM5_NOP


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
    """Emit code that writes a conditional TM5800 BR.cc bundle to host addr in `target_reg`."""
    a.shri(R_A0, target_reg, 3)
    a.andl(R_A0, R_A0, 0x007FFFFF)
    a.orl(R_A0, R_A0, (5 << 29) | ((cc & 15) << 25))
    a.movl(R_A1, W1_BR)
    a.call("j_emit")


def _emit_j_mov_from_reg(a: M68kStage2Asm, dst_const: int, src_host_reg: int) -> None:
    """Emit code writing `mov dst_const, <reg held in src_host_reg>` (clobbers R_A0, R_A1)."""
    a.shli(R_A1, src_host_reg, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, dst_const, 0, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")


def _emit_j_mov_to_reg(a: M68kStage2Asm, dst_host_reg: int, src_const: int) -> None:
    """Emit code writing `mov <reg held in dst_host_reg>, src_const` (clobbers R_A0, R_A1)."""
    a.shli(R_A1, dst_host_reg, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, src_const, 63))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")


def _emit_j_addi_self(a: M68kStage2Asm, reg_var: int, imm_reg: int) -> None:
    """Emit code writing `addi <reg_var>, <reg_var>, <imm_reg & 0xFF>` (clobbers R_A0, R_A1, R_V0)."""
    a.shli(R_A1, reg_var, 14)
    a.shli(R_V0, reg_var, 8)
    a.or_(R_A1, R_A1, R_V0)
    a.andl(R_V0, imm_reg, 0xFF)
    a.or_(R_A1, R_A1, R_V0)
    a.orl(R_A1, R_A1, W1_ALU0 | (0x103 << 20))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")


def emit_m68k_jit(a: M68kStage2Asm) -> None:
    """Emit the complete Stage-2 native TM5800 68000 VLIW JIT v2 runtime & compiler."""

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
        "j_fast_ram_w8",      # 17
        "j_fast_ram_r8",      # 18
        "j_flags_add32",      # 19
        "j_flags_sub32",      # 20
        "j_flags_cmp32",      # 21
        "do_mul16",           # 22
        "j_shift_fast",       # 23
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

    a.label("jit_tramp_probe")
    a.addi(R_TMP, 63, 0)               # molecule 0 (Rule 8!)
    a.mflr(R_V0)
    a.ret()

    # =========================================================================
    # Fast Leaf RAM Read/Write Helpers for Compiled JIT Blocks (preserve r1..r16 & R_T0..R_T5!)
    # =========================================================================
    # j_fast_ram_w32(R_A0 = addr, R_A1 = val)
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
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "jfw32_ret")
    a.shri(R_TMP, R_V1, 12)
    a.addl(R_TMP, R_TMP, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jfw32_ret")
    a.ret()

    # j_fast_ram_r32(R_A0 = addr) -> R_V0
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

    # j_fast_ram_w16(R_A0 = addr, R_A1 = val)
    a.label("j_fast_ram_w16")
    a.andl(R_V1, R_A0, 0x00FFFFFE)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_w16")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "jfw16_ret")
    a.bswap16(R_V0, R_A1)
    a.add(R_TMP, R_RAM, R_V1)
    a.st16_guest(R_TMP, R_V0)
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "jfw16_ret")
    a.shri(R_TMP, R_V1, 12)
    a.addl(R_TMP, R_TMP, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jfw16_ret")
    a.ret()

    # j_fast_ram_r16(R_A0 = addr) -> R_V0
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

    # j_fast_ram_w8(R_A0 = addr, R_A1 = val)
    a.label("j_fast_ram_w8")
    a.andl(R_V1, R_A0, 0x00FFFFFF)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_w8")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "jfw8_ret")
    a.add(R_TMP, R_RAM, R_V1)
    a.st8_guest(R_TMP, R_A1)
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "jfw8_ret")
    a.shri(R_TMP, R_V1, 12)
    a.addl(R_TMP, R_TMP, JIT_DIRTY_BITMAP)
    a.andl(R_TMP, R_TMP, 0xFFFFFFFC)
    a.addi(R_TMP2, 63, 1)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jfw8_ret")
    a.ret()

    # j_fast_ram_r8(R_A0 = addr) -> R_V0
    a.label("j_fast_ram_r8")
    a.andl(R_V1, R_A0, 0x00FFFFFF)
    a.cmpl(R_V1, 0x00400000)
    a.br_cc(CC_AE, "mem_r8")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "mem_r8")
    a.add(R_TMP, R_RAM, R_V1)
    a.ld8_phys(R_V0, R_TMP)
    a.ret()

    # =========================================================================
    # Fast Leaf 32-bit Flag & Shift Helpers (preserve r1..r16 & R_T0..R_T5!)
    # =========================================================================
    # j_flags_add32(R_A0 = dst, R_A1 = src) -> R_V0 = dst + src, sets X,N,Z,V,C
    a.label("j_flags_add32")
    a.add(R_V0, R_A0, R_A1)
    a.andl(R_SR, R_SR, 0xFFE0)
    a.cmp(R_V0, R_A0)
    a.br_cc(CC_AE, "jfa32_v")
    a.ori(R_SR, R_SR, 0x11)            # X | C
    a.label("jfa32_v")
    a.xor(R_V1, R_A0, R_A1)
    a.xor(R_V2, R_A0, R_V0)
    a.andn(R_V1, R_V2, R_V1)
    a.testl(R_V1, 0x80000000)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 2)               # V
    a.label("jfa32_nz")
    a.testl(R_V0, 0x80000000)
    a.br_cc(CC_E, "jfa32_z")
    a.ori(R_SR, R_SR, 8)               # N
    a.ret()
    a.label("jfa32_z")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jfa32_ret")
    a.ori(R_SR, R_SR, 4)               # Z
    a.label("jfa32_ret")
    a.ret()

    # j_flags_sub32(R_A0 = dst, R_A1 = src) -> R_V0 = dst - src, sets X,N,Z,V,C
    a.label("j_flags_sub32")
    a.sub(R_V0, R_A0, R_A1)
    a.andl(R_SR, R_SR, 0xFFE0)
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_AE, "jfs32_v")
    a.ori(R_SR, R_SR, 0x11)            # X | C
    a.label("jfs32_v")
    a.xor(R_V1, R_A0, R_A1)
    a.xor(R_V2, R_A0, R_V0)
    a.and_(R_V1, R_V1, R_V2)
    a.testl(R_V1, 0x80000000)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 2)               # V
    a.br("jfa32_nz")

    # j_flags_cmp32(R_A0 = dst, R_A1 = src) -> sets N,Z,V,C (preserves X!)
    a.label("j_flags_cmp32")
    a.sub(R_V0, R_A0, R_A1)
    a.andl(R_SR, R_SR, 0xFFF0)
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_AE, "jfc32_v")
    a.ori(R_SR, R_SR, 1)               # C only
    a.label("jfc32_v")
    a.xor(R_V1, R_A0, R_A1)
    a.xor(R_V2, R_A0, R_V0)
    a.and_(R_V1, R_V1, R_V2)
    a.testl(R_V1, 0x80000000)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 2)               # V
    a.br("jfa32_nz")

    # j_shift_fast(R_A0 = val, R_A1 = cnt & 63, R_A2 = (kind<<4)|(dir<<3)|sz) -> R_V0
    # Hardware 1-cycle TM5800 ALU1 fast-path for 32-bit LSL/LSR/ROL/ROR (huge for SHA-256!),
    # falling back transparently to `do_shift` for .B/.W/ASL/ASR/ROX.
    a.label("j_shift_fast")
    a.andi(R_V1, R_A2, 7)              # size
    a.cmpi(R_V1, 4)
    a.br_cc(CC_NE, "do_shift")
    a.shri(R_V2, R_A2, 4)
    a.andi(R_V2, R_V2, 3)              # kind: 1=LS, 3=RO
    a.cmpi(R_V2, 3)
    a.br_cc(CC_E, "jsf_ro32")
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "do_shift")

    # 32-bit LSL.L / LSR.L
    a.andl(R_SR, R_SR, 0xFFF0)         # clear N,Z,V,C (preserve X if cnt==0!)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "jsf_ls_nz")
    a.mov(R_V0, R_A0)
    a.br("jfa32_nz")
    a.label("jsf_ls_nz")
    a.andl(R_SR, R_SR, 0xFFE0)         # cnt > 0: clear X too
    a.testi(R_A2, 8)                   # dir: 0=R, 1=L
    a.br_cc(CC_NE, "jsf_lsl32")
    # LSR.L
    a.cmpi(R_A1, 32)
    a.br_cc(CC_AE, "jsf_lsr_ge32")
    a.addi(R_V1, R_A1, -1)
    a.srl(R_V2, R_A0, R_V1)            # bit (cnt-1) -> bit 0
    a.srl(R_V0, R_A0, R_A1)
    a.testi(R_V2, 1)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 0x11)
    a.br("jfa32_nz")
    a.label("jsf_lsr_ge32")
    a.addi(R_V0, 63, 0)
    a.ori(R_SR, R_SR, 4)               # Z = 1
    a.cmpi(R_A1, 32)
    a.br_cc(CC_NE, "jsf_ret")
    a.testl(R_A0, 0x80000000)
    a.br_cc(CC_E, "jsf_ret")
    a.ori(R_SR, R_SR, 0x11)
    a.label("jsf_ret")
    a.ret()
    # LSL.L
    a.label("jsf_lsl32")
    a.cmpi(R_A1, 32)
    a.br_cc(CC_AE, "jsf_lsl_ge32")
    a.addi(R_V1, 63, 32)
    a.sub(R_V1, R_V1, R_A1)            # 32 - cnt
    a.srl(R_V2, R_A0, R_V1)
    a.sll(R_V0, R_A0, R_A1)
    a.testi(R_V2, 1)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 0x11)
    a.br("jfa32_nz")
    a.label("jsf_lsl_ge32")
    a.addi(R_V0, 63, 0)
    a.ori(R_SR, R_SR, 4)
    a.cmpi(R_A1, 32)
    a.br_cc(CC_NE, "jsf_ret")
    a.testi(R_A0, 1)
    a.br_cc(CC_E, "jsf_ret")
    a.ori(R_SR, R_SR, 0x11)
    a.ret()

    # 32-bit ROL.L / ROR.L (preserves X!)
    a.label("jsf_ro32")
    a.andl(R_SR, R_SR, 0xFFF0)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "jsf_ro_nz")
    a.mov(R_V0, R_A0)
    a.br("jfa32_nz")
    a.label("jsf_ro_nz")
    a.andi(R_V1, R_A1, 31)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jsf_ro_rot")
    a.mov(R_V0, R_A0)
    a.br("jsf_ro_c")
    a.label("jsf_ro_rot")
    a.addi(R_V2, 63, 32)
    a.sub(R_V2, R_V2, R_V1)            # 32 - r
    a.testi(R_A2, 8)                   # dir: 0=ROR, 1=ROL
    a.br_cc(CC_NE, "jsf_rol_do")
    a.srl(R_V0, R_A0, R_V1)
    a.sll(R_V3, R_A0, R_V2)
    a.or_(R_V0, R_V0, R_V3)
    a.br("jsf_ro_c")
    a.label("jsf_rol_do")
    a.sll(R_V0, R_A0, R_V1)
    a.srl(R_V3, R_A0, R_V2)
    a.or_(R_V0, R_V0, R_V3)
    a.label("jsf_ro_c")
    a.testi(R_A2, 8)
    a.br_cc(CC_NE, "jsf_rol_c")
    # ROR: C = bit 31 of result
    a.testl(R_V0, 0x80000000)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 1)
    a.br("jfa32_nz")
    a.label("jsf_rol_c")
    # ROL: C = bit 0 of result
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "jfa32_nz")
    a.ori(R_SR, R_SR, 1)
    a.br("jfa32_nz")

    # =========================================================================
    # JIT Initialization, Register Sync, Code Publication, and TB Flush
    # =========================================================================
    a.label("jit_init")
    a.push_lr(R_LR)
    a.call("jit_tramp_probe")
    a.br("jit_init_after_tramp")
    a.label("jit_tramp_table")
    for name in TRAMP_NAMES:
        a.br(name)
    a.label("jit_init_after_tramp")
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

    a.movl(R_V1, JIT_DIRTY_BITMAP)
    a.movl(R_V2, 256)
    a.label("ji_clr_dirty")
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "ji_clr_dirty")

    a.movl(R_V1, JIT_TB_BASE)
    a.movl(R_V2, 32768)
    a.label("ji_clr_tb")
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 8)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "ji_clr_tb")
    a.pop_lr_ret()

    # --- jit_sync_from_mem() / jit_sync_to_mem() ---
    a.label("jit_sync_from_mem")
    for i in range(8):
        a.ld_st(1 + i, OFF_D0 + i * 4)
    for i in range(8):
        a.ld_st(9 + i, OFF_A0 + i * 4)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_JIT_IN_SYNC, R_V0)
    a.ret()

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
    a.mtlr(R_V0)
    a.inval()
    a.fence()
    a.addi(R_V0, R_V0, 64)
    a.br("jpub_lp")
    a.label("jpub_done")
    a.fence()
    a.pop_lr_ret()

    # --- j_emit(R_A0 = w0, R_A1 = w1) ---
    a.label("j_emit")
    a.st32_cms(R_M0, R_A0)
    a.addi(R_TMP, R_M0, 4)
    a.st32_cms(R_TMP, R_A1)
    a.addi(R_M0, R_M0, 8)
    a.ret()

    # --- jit_flush_cache() ---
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
    # JIT Entry & Fast Block-to-Block Dispatch (with SMC-safe RAM JIT!)
    # =========================================================================
    a.label("jit_dispatch")
    a.ld_st(R_V0, OFF_JIT_IN_SYNC)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jit_lookup")
    a.call("jit_sync_from_mem")
    a.br("jit_lookup")

    a.label("jit_dispatch_fast")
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

    a.label("jit_lookup")
    a.andl(R_V0, R_PC, 0x00FFFFFE)
    # In Mac Plus mode, check SMC dirty bitmap for RAM code (< 0x400000); ROM is read-only!
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "jl_smc_ok")
    a.cmpl(R_V0, 0x00400000)
    a.br_cc(CC_AE, "jl_smc_ok")
    a.cmpi(R_OVL, 0)
    a.br_cc(CC_NE, "jl_smc_ok")        # ROM overlay at 0..0x3FFFFF is read-only
    a.shri(R_V1, R_V0, 12)
    a.addl(R_V1, R_V1, JIT_DIRTY_BITMAP)
    a.andl(R_V1, R_V1, 0xFFFFFFFC)
    a.ld32_cms(R_V2, R_V1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jl_smc_ok")
    # Page was written -> clear dirty flag & flush JIT cache cleanly (SMC safe for _LoadSeg!)
    a.addi(R_V2, 63, 0)
    a.st32_cms(R_V1, R_V2)
    a.push(R_V0)
    a.call("jit_flush_cache")
    a.pop(R_V0)

    a.label("jl_smc_ok")
    a.shri(R_V1, R_V0, 1)
    a.shri(R_V2, R_V0, 16)
    a.xor(R_V1, R_V1, R_V2)
    a.andl(R_V1, R_V1, TB_MASK)
    a.shli(R_V1, R_V1, 3)
    a.addl(R_V1, R_V1, JIT_TB_BASE)

    a.ld32_cms(R_V2, R_V1)
    a.shli(R_V3, R_OVL, 24)
    a.or_(R_V3, R_V3, R_V0)
    a.ori(R_V3, R_V3, 1)
    a.cmp(R_V2, R_V3)
    a.br_cc(CC_NE, "jit_miss")

    a.label("jl_do_hit")
    a.addi(R_TMP, R_V1, 4)
    a.ld32_cms(R_V2, R_TMP)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jit_fallback_interp")
    a.mtlr(R_V2)
    a.ret()

    a.label("jit_exit_to_main")
    a.call("jit_sync_to_mem")
    a.br("main_loop")

    a.label("jit_fallback_interp")
    a.call("jit_sync_to_mem")
    a.br("ml_interp_step")

    # =========================================================================
    # Reusable Compile-Time EA Helpers (preserve R_M0..R_M5, R_F0!)
    # =========================================================================
    # jc_ea_supported(R_F1 = mode, R_F2 = reg, R_F3 = allow_flags) -> R_V0 = 1 if OK else 0
    # allow_flags bit 0 = allow An (mode 1), bit 1 = allow imm/PC (7/2, 7/4), bit 2 = mem only (no 0/1/7:4)
    a.label("jc_ea_supported")
    a.cmpi(R_F1, 0)
    a.br_cc(CC_NE, "jeas_1")
    a.testi(R_F3, 4)
    a.br_cc(CC_NE, "jeas_no")
    a.br("jeas_yes")
    a.label("jeas_1")
    a.cmpi(R_F1, 1)
    a.br_cc(CC_NE, "jeas_26")
    a.testi(R_F3, 1)
    a.br_cc(CC_E, "jeas_no")
    a.br("jeas_yes")
    a.label("jeas_26")
    a.cmpi(R_F1, 7)
    a.br_cc(CC_B, "jeas_yes")          # modes 2..6 always supported!
    # mode 7: 0=abs.w, 1=abs.l, 2=(d16,PC), 4=#imm
    a.cmpi(R_F2, 0)
    a.br_cc(CC_E, "jeas_yes")
    a.cmpi(R_F2, 1)
    a.br_cc(CC_E, "jeas_yes")
    a.cmpi(R_F2, 2)
    a.br_cc(CC_NE, "jeas_74")
    a.testi(R_F3, 2)
    a.br_cc(CC_NE, "jeas_yes")
    a.br("jeas_no")
    a.label("jeas_74")
    a.cmpi(R_F2, 4)
    a.br_cc(CC_NE, "jeas_no")
    a.testi(R_F3, 4)
    a.br_cc(CC_NE, "jeas_no")
    a.testi(R_F3, 2)
    a.br_cc(CC_NE, "jeas_yes")
    a.label("jeas_no")
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("jeas_yes")
    a.addi(R_V0, 63, 1)
    a.ret()

    # jc_emit_ea_addr(R_F1 = mode (2..7), R_F2 = reg, R_F3 = size (1/2/4))
    # Emits code that computes memory EA into runtime reg `R_T2`, handles -(An)/(An)+
    # (including A7 byte-step = 2!), and advances compile cursor `R_M2` past extension words.
    a.label("jc_emit_ea_addr")
    a.push_lr(R_LR)
    a.cmpi(R_F1, 2)                    # (An)
    a.br_cc(CC_NE, "jea_m3")
    a.addi(R_V1, R_F2, 9)
    _emit_j_mov_from_reg(a, R_T2, R_V1)
    a.pop_lr_ret()

    a.label("jea_m3")
    a.cmpi(R_F1, 3)                    # (An)+
    a.br_cc(CC_NE, "jea_m4")
    a.addi(R_V1, R_F2, 9)
    _emit_j_mov_from_reg(a, R_T2, R_V1)
    a.mov(R_V2, R_F3)
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "jea_m3_step")
    a.cmpi(R_F2, 7)
    a.br_cc(CC_NE, "jea_m3_step")
    a.addi(R_V2, 63, 2)                # A7 byte post-inc = +2!
    a.label("jea_m3_step")
    _emit_j_addi_self(a, R_V1, R_V2)
    a.pop_lr_ret()

    a.label("jea_m4")
    a.cmpi(R_F1, 4)                    # -(An)
    a.br_cc(CC_NE, "jea_m5")
    a.addi(R_V1, R_F2, 9)
    a.mov(R_V2, R_F3)
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "jea_m4_step")
    a.cmpi(R_F2, 7)
    a.br_cc(CC_NE, "jea_m4_step")
    a.addi(R_V2, 63, 2)                # A7 byte pre-dec = -2!
    a.label("jea_m4_step")
    a.sub(R_V2, 63, R_V2)
    _emit_j_addi_self(a, R_V1, R_V2)
    _emit_j_mov_from_reg(a, R_T2, R_V1)
    a.pop_lr_ret()

    a.label("jea_m5")
    a.cmpi(R_F1, 5)                    # (d16, An)
    a.br_cc(CC_NE, "jea_m6")
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.sext16(R_V2, R_V0)
    a.addi(R_M2, R_M2, 2)
    a.addi(R_V1, R_F2, 9)
    # addl R_T2, An, d16
    a.shli(R_A1, R_V1, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x183, R_T2, 0, 0))
    a.mov(R_A0, R_V2)
    a.call("j_emit")
    a.pop_lr_ret()

    a.label("jea_m6")
    a.cmpi(R_F1, 6)                    # (d8, An, Xn.W/L)
    a.br_cc(CC_NE, "jea_m7")
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.mov(R_V4, R_V0)                  # brief extension word
    a.addi(R_M2, R_M2, 2)
    a.sext8(R_V2, R_V4)                # disp8
    # Index host reg: bit 15 = D/A (0=D->1..8, 1=A->9..16), bits [14:12] = reg 0..7
    a.shri(R_V1, R_V4, 12)
    a.andi(R_V1, R_V1, 7)
    a.addi(R_V1, R_V1, 1)
    a.testl(R_V4, 0x8000)
    a.br_cc(CC_E, "jea_m6_xreg")
    a.addi(R_V1, R_V1, 8)
    a.label("jea_m6_xreg")
    # Load index into runtime R_T3; if bit 11 == 0 (.W), sign-extend 16->32!
    _emit_j_mov_from_reg(a, R_T3, R_V1)
    a.testl(R_V4, 0x0800)
    a.br_cc(CC_NE, "jea_m6_add")
    _emit_j_alu1_const(a, _imm(0x093, R_T3, R_T3, 16))
    _emit_j_alu1_const(a, _imm(0x08B, R_T3, R_T3, 16))
    a.label("jea_m6_add")
    # R_T2 = An + R_T3; if disp8 != 0: R_T2 += disp8
    a.addi(R_V1, R_F2, 9)
    a.shli(R_A1, R_V1, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x100, R_T2, 0, R_T3))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jea_m6_done")
    a.mov(R_A0, R_V2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_T2, R_T2, 0))
    a.call("j_emit")
    a.label("jea_m6_done")
    a.pop_lr_ret()

    a.label("jea_m7")
    a.cmpi(R_F2, 0)                    # (xxx).W
    a.br_cc(CC_NE, "jea_m7_1")
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.sext16(R_V2, R_V0)
    a.addi(R_M2, R_M2, 2)
    a.mov(R_A0, R_V2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_T2, 63, 0))
    a.call("j_emit")
    a.pop_lr_ret()

    a.label("jea_m7_1")
    a.cmpi(R_F2, 1)                    # (xxx).L
    a.br_cc(CC_NE, "jea_m7_2")
    a.mov(R_A0, R_M2)
    a.call("mem_r32")
    a.mov(R_V2, R_V0)
    a.addi(R_M2, R_M2, 4)
    a.mov(R_A0, R_V2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_T2, 63, 0))
    a.call("j_emit")
    a.pop_lr_ret()

    a.label("jea_m7_2")                # (d16, PC)
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.sext16(R_V2, R_V0)
    a.add(R_V2, R_V2, R_M2)            # base = address of extension word!
    a.addi(R_M2, R_M2, 2)
    a.mov(R_A0, R_V2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_T2, 63, 0))
    a.call("j_emit")
    a.pop_lr_ret()

    # jc_emit_mem_load(R_F3 = size 1/2/4): emits load from runtime R_T2 -> runtime R_T0
    a.label("jc_emit_mem_load")
    a.push_lr(R_LR)
    _emit_j_alu0_const(a, _rr(0x138, R_A0, R_T2, 63))
    a.cmpi(R_F3, 4)
    a.br_cc(CC_NE, "jeml_2")
    emit_j_call_helper("j_fast_ram_r32")
    a.br("jeml_mv")
    a.label("jeml_2")
    a.cmpi(R_F3, 2)
    a.br_cc(CC_NE, "jeml_1")
    emit_j_call_helper("j_fast_ram_r16")
    a.br("jeml_mv")
    a.label("jeml_1")
    emit_j_call_helper("j_fast_ram_r8")
    a.label("jeml_mv")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.pop_lr_ret()

    # jc_emit_mem_store(R_F3 = size 1/2/4): emits store runtime R_T0 -> runtime [R_T2]
    a.label("jc_emit_mem_store")
    a.push_lr(R_LR)
    _emit_j_alu0_const(a, _rr(0x138, R_A0, R_T2, 63))
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T0, 63))
    a.cmpi(R_F3, 4)
    a.br_cc(CC_NE, "jems_2")
    emit_j_call_helper("j_fast_ram_w32")
    a.pop_lr_ret()
    a.label("jems_2")
    a.cmpi(R_F3, 2)
    a.br_cc(CC_NE, "jems_1")
    emit_j_call_helper("j_fast_ram_w16")
    a.pop_lr_ret()
    a.label("jems_1")
    emit_j_call_helper("j_fast_ram_w8")
    a.pop_lr_ret()

    # jc_emit_ea_load(R_F1 = mode, R_F2 = reg, R_F3 = size 1/2/4):
    # Emits load of operand into runtime `R_T0` (masked to size for .B/.W on Dn/An!).
    # For memory EAs, also leaves EA in runtime `R_T2`!
    a.label("jc_emit_ea_load")
    a.push_lr(R_LR)
    a.cmpi(R_F1, 0)                    # Dn
    a.br_cc(CC_NE, "jeal_1")
    a.addi(R_V1, R_F2, 1)
    _emit_j_mov_from_reg(a, R_T0, R_V1)
    a.br("jeal_mask")
    a.label("jeal_1")
    a.cmpi(R_F1, 1)                    # An
    a.br_cc(CC_NE, "jeal_imm")
    a.addi(R_V1, R_F2, 9)
    _emit_j_mov_from_reg(a, R_T0, R_V1)
    a.br("jeal_mask")
    a.label("jeal_imm")
    a.cmpi(R_F1, 7)
    a.br_cc(CC_NE, "jeal_mem")
    a.cmpi(R_F2, 4)                    # #imm
    a.br_cc(CC_NE, "jeal_mem")
    a.cmpi(R_F3, 4)
    a.br_cc(CC_NE, "jeal_imm16")
    a.mov(R_A0, R_M2)
    a.call("mem_r32")
    a.mov(R_V2, R_V0)
    a.addi(R_M2, R_M2, 4)
    a.br("jeal_imm_emit")
    a.label("jeal_imm16")
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.mov(R_V2, R_V0)
    a.addi(R_M2, R_M2, 2)
    a.cmpi(R_F3, 1)
    a.br_cc(CC_NE, "jeal_imm_emit")
    a.andl(R_V2, R_V2, 0xFF)
    a.label("jeal_imm_emit")
    a.mov(R_A0, R_V2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_T0, 63, 0))
    a.call("j_emit")
    a.pop_lr_ret()
    a.label("jeal_mem")
    a.call("jc_emit_ea_addr")
    a.call("jc_emit_mem_load")
    a.pop_lr_ret()
    a.label("jeal_mask")
    a.cmpi(R_F3, 4)
    a.br_cc(CC_E, "jeal_done")
    a.cmpi(R_F3, 2)
    a.br_cc(CC_NE, "jeal_m1")
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_T0, R_T0, 0), 0xFFFF)
    a.pop_lr_ret()
    a.label("jeal_m1")
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_T0, R_T0, 0), 0xFF)
    a.label("jeal_done")
    a.pop_lr_ret()

    # jc_emit_write_dn(R_F2 = dn 0..7, R_F3 = size 1/2/4): writes runtime R_T0 -> Dn preserving upper bits
    a.label("jc_emit_write_dn")
    a.push_lr(R_LR)
    a.addi(R_V1, R_F2, 1)
    a.cmpi(R_F3, 4)
    a.br_cc(CC_NE, "jwdn_2")
    _emit_j_mov_to_reg(a, R_V1, R_T0)
    a.pop_lr_ret()
    a.label("jwdn_2")
    a.cmpi(R_F3, 2)
    a.br_cc(CC_NE, "jwdn_1")
    # Dn = (Dn & 0xFFFF0000) | (R_T0 & 0xFFFF)
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_T1, R_T0, 0), 0xFFFF)
    a.shli(R_A1, R_V1, 14)
    a.shli(R_V2, R_V1, 8)
    a.or_(R_A1, R_A1, R_V2)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1A3, 0, 0, 0))
    a.movl(R_A0, 0xFFFF0000)
    a.call("j_emit")
    a.shli(R_A1, R_V1, 14)
    a.shli(R_V2, R_V1, 8)
    a.or_(R_A1, R_A1, R_V2)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, 0, R_T1))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.pop_lr_ret()
    a.label("jwdn_1")
    # Dn = (Dn & 0xFFFFFF00) | (R_T0 & 0xFF)
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_T1, R_T0, 0), 0xFF)
    a.shli(R_A1, R_V1, 14)
    a.shli(R_V2, R_V1, 8)
    a.or_(R_A1, R_A1, R_V2)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1A3, 0, 0, 0))
    a.movl(R_A0, 0xFFFFFF00)
    a.call("j_emit")
    a.shli(R_A1, R_V1, 14)
    a.shli(R_V2, R_V1, 8)
    a.or_(R_A1, R_A1, R_V2)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, 0, R_T1))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.pop_lr_ret()

    # jc_emit_flags_logic_sz(R_F3 = size 1/2/4) on runtime `R_T0` (inline N,Z,V=0,C=0!)
    a.label("jc_emit_flags_logic_sz")
    a.push_lr(R_LR)
    a.cmpi(R_F3, 4)
    a.br_cc(CC_NE, "jfl_2")
    a.addi(R_V4, 63, R_T0)
    a.call("j_emit_flags_logic32")
    a.pop_lr_ret()
    a.label("jfl_2")
    a.cmpi(R_F3, 2)
    a.br_cc(CC_NE, "jfl_1")
    _emit_j_alu1_const(a, _imm(0x093, R_T1, R_T0, 16))
    a.addi(R_V4, 63, R_T1)
    a.call("j_emit_flags_logic32")
    a.pop_lr_ret()
    a.label("jfl_1")
    _emit_j_alu1_const(a, _imm(0x093, R_T1, R_T0, 24))
    a.addi(R_V4, 63, R_T1)
    a.call("j_emit_flags_logic32")
    a.pop_lr_ret()

    # =========================================================================
    # JIT Miss -> Compile 68000 Basic Block into Native TM5800 VLIW Bundles
    # =========================================================================
    a.label("jit_miss")
    a.push(R_V1)
    a.ld_st(R_M0, OFF_JIT_CURSOR)
    a.cmpl(R_M0, JIT_CODE_WATERMARK)
    a.br_cc(CC_B, "jc_room_ok")
    a.call("jit_flush_cache")
    a.ld_st(R_M0, OFF_JIT_CURSOR)
    a.label("jc_room_ok")
    a.mov(R_M1, R_M0)
    a.andl(R_M3, R_PC, 0x00FFFFFE)
    a.mov(R_M2, R_M3)
    a.shri(R_F0, R_M3, 12)
    a.addi(R_M4, 63, 0)

    # --- Compile Instruction Loop ---
    a.label("jc_loop")
    a.cmpi(R_M4, MAX_BLOCK_INSNS)
    a.br_cc(CC_AE, "jc_finish_fallthrough")
    a.shri(R_V0, R_M2, 12)
    a.cmp(R_V0, R_F0)
    a.br_cc(CC_NE, "jc_finish_fallthrough")

    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.mov(R_M5, R_V0)
    a.shri(R_T0, R_M5, 12)

    # =========================================================================
    # 1. OP 7: MOVEQ #imm8, Dn
    # =========================================================================
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "jc_chk_move")
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_NE, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.shri(R_T1, R_M5, 9)
    a.andi(R_T1, R_T1, 7)
    a.addi(R_T1, R_T1, 1)
    a.sext8(R_T2, R_M5)
    a.shli(R_A1, R_T1, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x183, 0, 63, 0))
    a.mov(R_A0, R_T2)
    a.call("j_emit")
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

    # =========================================================================
    # 2. OP 1/2/3: MOVE.B, MOVE.L/MOVEA.L, MOVE.W/MOVEA.W (ALL 11 EAs!)
    # =========================================================================
    a.label("jc_chk_move")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "jc_mv_sz1")
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "jc_mv_sz2")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "jc_chk_0")
    a.addi(R_T5, 63, 4)                # size = 4
    a.br("jc_mv_chk_eas")
    a.label("jc_mv_sz1")
    a.addi(R_T5, 63, 1)
    a.br("jc_mv_chk_eas")
    a.label("jc_mv_sz2")
    a.addi(R_T5, 63, 2)

    a.label("jc_mv_chk_eas")
    # Check src EA (bits [5:0]): allow An (unless size==1) + imm/PC
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.addi(R_F3, 63, 3)                # allow An + imm/PC
    a.cmpi(R_T5, 1)
    a.br_cc(CC_NE, "jc_mv_chk_s")
    a.addi(R_F3, 63, 2)                # byte MOVE cannot use An
    a.label("jc_mv_chk_s")
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    # Check dst EA (mode = [8:6], reg = [11:9]): allow An (MOVEA, if size!=1), NO imm/PC
    a.shri(R_F1, R_M5, 6)
    a.andi(R_F1, R_F1, 7)
    a.shri(R_F2, R_M5, 9)
    a.andi(R_F2, R_F2, 7)
    a.addi(R_F3, 63, 1)
    a.cmpi(R_T5, 1)
    a.br_cc(CC_NE, "jc_mv_chk_d")
    a.addi(R_F3, 63, 0)
    a.label("jc_mv_chk_d")
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")

    # Both EAs validated! Advance past opcode word and compile!
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # runtime R_T0 = src value

    # Store to dst EA
    a.shri(R_F1, R_M5, 6)
    a.andi(R_F1, R_F1, 7)
    a.shri(R_F2, R_M5, 9)
    a.andi(R_F2, R_F2, 7)
    a.mov(R_F3, R_T5)
    a.cmpi(R_F1, 1)                    # MOVEA.W/L: sign-extend .W, NO flags!
    a.br_cc(CC_NE, "jc_mv_not_an")
    a.cmpi(R_F3, 2)
    a.br_cc(CC_NE, "jc_mv_an_st")
    _emit_j_alu1_const(a, _imm(0x093, R_T0, R_T0, 16))
    _emit_j_alu1_const(a, _imm(0x08B, R_T0, R_T0, 16))
    a.label("jc_mv_an_st")
    a.addi(R_V1, R_F2, 9)
    _emit_j_mov_to_reg(a, R_V1, R_T0)
    a.br("jc_loop")

    a.label("jc_mv_not_an")
    a.cmpi(R_F1, 0)                    # dst = Dn
    a.br_cc(CC_NE, "jc_mv_dmem")
    a.call("jc_emit_write_dn")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    a.label("jc_mv_dmem")
    a.call("jc_emit_ea_addr")          # runtime R_T2 = dst addr
    a.call("jc_emit_mem_store")        # writes runtime R_T0 -> [R_T2]
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    # =========================================================================
    # 3. OP 0: ORI / ANDI / SUBI / ADDI / EORI / CMPI (.B/.W/.L to Dn or mem EA)
    # =========================================================================
    a.label("jc_chk_0")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "jc_chk_4")
    # Bit 8 must be 0 (else dynamic bitop / MOVEP); bits [11:9] in {0,1,2,3,5,6}
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_NE, "jc_unsupported")
    a.shri(R_T1, R_M5, 9)
    a.andi(R_T1, R_T1, 7)              # 0=ORI, 1=ANDI, 2=SUBI, 3=ADDI, 5=EORI, 6=CMPI
    a.cmpi(R_T1, 4)
    a.br_cc(CC_E, "jc_unsupported")    # static BTST/BCHG/BCLR/BSET
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "jc_unsupported")
    a.shri(R_T2, R_M5, 6)
    a.andi(R_T2, R_T2, 3)              # 0=.B, 1=.W, 2=.L
    a.cmpi(R_T2, 3)
    a.br_cc(CC_E, "jc_unsupported")
    # Reject to-CCR / to-SR (mode=7, reg=4) and check writable EA
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.addi(R_F3, 63, 0)                # no An, no imm/PC
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    # Size in R_T5: 1 << R_T2 (1, 2, 4)
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T2)
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    # Fetch immediate into compile-time R_T4
    a.cmpi(R_T5, 4)
    a.br_cc(CC_NE, "jc0_imm16")
    a.mov(R_A0, R_M2)
    a.call("mem_r32")
    a.mov(R_T4, R_V0)
    a.addi(R_M2, R_M2, 4)
    a.br("jc0_ld_dst")
    a.label("jc0_imm16")
    a.mov(R_A0, R_M2)
    a.call("mem_r16")
    a.mov(R_T4, R_V0)
    a.addi(R_M2, R_M2, 2)
    a.cmpi(R_T5, 1)
    a.br_cc(CC_NE, "jc0_ld_dst")
    a.andl(R_T4, R_T4, 0xFF)

    a.label("jc0_ld_dst")
    # Load destination operand into runtime R_T0 (and EA in R_T2 if memory!)
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")
    # Put immediate into runtime R_A1
    a.mov(R_A0, R_T4)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_A1, 63, 0))
    a.call("j_emit")
    # Dispatch on R_T1: 0=ORI, 1=ANDI, 5=EORI vs 2=SUBI, 3=ADDI, 6=CMPI
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "jc0_or")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_E, "jc0_and")
    a.cmpi(R_T1, 5)
    a.br_cc(CC_E, "jc0_eor")
    # Arithmetic: R_A0 = R_T0 (dst), R_A1 = imm (src)
    _emit_j_alu0_const(a, _rr(0x138, R_A0, R_T0, 63))
    a.cmpi(R_T5, 4)
    a.br_cc(CC_NE, "jc0_arith_gen")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "jc0_a32_sc")
    emit_j_call_helper("j_flags_add32")
    a.br("jc0_arith_wb")
    a.label("jc0_a32_sc")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "jc0_a32_cmp")
    emit_j_call_helper("j_flags_sub32")
    a.br("jc0_arith_wb")
    a.label("jc0_a32_cmp")
    emit_j_call_helper("j_flags_cmp32")
    a.br("jc_loop")

    a.label("jc0_arith_gen")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_T5)
    a.call("j_emit")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "jc0_ag_sc")
    emit_j_call_helper("flags_add")
    a.br("jc0_arith_wb")
    a.label("jc0_ag_sc")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "jc0_ag_cmp")
    emit_j_call_helper("flags_sub")
    a.br("jc0_arith_wb")
    a.label("jc0_ag_cmp")
    emit_j_call_helper("flags_cmp")
    a.br("jc_loop")

    a.label("jc0_arith_wb")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.br("jc0_store")

    a.label("jc0_or")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_T0, R_A1))
    a.br("jc0_log_fl")
    a.label("jc0_and")
    _emit_j_alu0_const(a, _rr(0x120, R_T0, R_T0, R_A1))
    a.br("jc0_log_fl")
    a.label("jc0_eor")
    _emit_j_alu0_const(a, _rr(0x118, R_T0, R_T0, R_A1))
    a.label("jc0_log_fl")
    a.mov(R_F3, R_T5)
    a.call("jc_emit_flags_logic_sz")

    a.label("jc0_store")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.mov(R_F3, R_T5)
    a.cmpi(R_F1, 0)
    a.br_cc(CC_NE, "jc0_st_mem")
    a.call("jc_emit_write_dn")
    a.br("jc_loop")
    a.label("jc0_st_mem")
    a.call("jc_emit_mem_store")
    a.br("jc_loop")

    # =========================================================================
    # 4. OP 4: NOP, RTS, LEA, PEA, JSR, JMP, CLR, TST, SWAP, EXT, NOT, NEG, LINK, UNLK, MOVEM.L
    # =========================================================================
    a.label("jc_chk_4")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "jc_chk_5")

    # NOP (0x4E71)
    a.cmpl(R_M5, 0x4E71)
    a.br_cc(CC_NE, "jc4_rts")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.br("jc_loop")

    # RTS (0x4E75)
    a.label("jc4_rts")
    a.cmpl(R_M5, 0x4E75)
    a.br_cc(CC_NE, "jc4_link")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, 4))
    emit_j_call_helper("j_fast_ram_r32")
    _emit_j_alu0_const(a, _rr(0x138, R_PC, R_V0, 63))
    a.br("jc_emit_tail_dynpc")

    # LINK An, #d16 (0x4E50..0x4E57) & UNLK An (0x4E58..0x4E5F)
    a.label("jc4_link")
    a.andl(R_T1, R_M5, 0xFFF8)
    a.cmpl(R_T1, 0x4E50)
    a.br_cc(CC_NE, "jc4_unlk")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 9)              # host reg An (9..16)
    # SP -= 4; [SP] = An; An = SP; SP += d16
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, -4))
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    _emit_j_mov_from_reg(a, R_A1, R_T3)
    emit_j_call_helper("j_fast_ram_w32")
    _emit_j_mov_to_reg(a, R_T3, 16)
    a.mov(R_A0, R_T2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, 16, 16, 0))
    a.call("j_emit")
    a.br("jc_loop")

    a.label("jc4_unlk")
    a.cmpl(R_T1, 0x4E58)
    a.br_cc(CC_NE, "jc4_swap")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 9)
    # SP = An; An = [SP]; SP += 4
    _emit_j_mov_from_reg(a, 16, R_T3)
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, 4))
    emit_j_call_helper("j_fast_ram_r32")
    _emit_j_mov_to_reg(a, R_T3, R_V0)
    a.br("jc_loop")

    # SWAP Dn (0x4840..0x4847)
    a.label("jc4_swap")
    a.cmpl(R_T1, 0x4840)
    a.br_cc(CC_NE, "jc4_extw")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 1)
    # ALU1: roli Dn, Dn, 16
    a.shli(R_A0, R_T3, 14)
    a.shli(R_V0, R_T3, 8)
    a.or_(R_A0, R_A0, R_V0)
    a.orl(R_A0, R_A0, _imm(0x0A3, 0, 0, 16))
    a.movl(R_A1, W1_ALU1)
    a.call("j_emit")
    a.mov(R_V4, R_T3)
    a.call("j_emit_flags_logic32")
    a.br("jc_loop")

    # EXT.W Dn (0x4880..0x4887) & EXT.L Dn (0x48C0..0x48C7)
    a.label("jc4_extw")
    a.cmpl(R_T1, 0x4880)
    a.br_cc(CC_NE, "jc4_extl")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_F2, R_M5, 7)
    a.addi(R_T3, R_F2, 1)
    _emit_j_mov_from_reg(a, R_T0, R_T3)
    _emit_j_alu1_const(a, _imm(0x093, R_T0, R_T0, 24))
    _emit_j_alu1_const(a, _imm(0x08B, R_T0, R_T0, 24))
    a.addi(R_F3, 63, 2)
    a.call("jc_emit_write_dn")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    a.label("jc4_extl")
    a.cmpl(R_T1, 0x48C0)
    a.br_cc(CC_NE, "jc4_lea")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 1)
    _emit_j_mov_from_reg(a, R_T0, R_T3)
    _emit_j_alu1_const(a, _imm(0x093, R_T0, R_T0, 16))
    _emit_j_alu1_const(a, _imm(0x08B, R_T0, R_T0, 16))
    _emit_j_mov_to_reg(a, R_T3, R_T0)
    a.addi(R_V4, 63, R_T0)
    a.call("j_emit_flags_logic32")
    a.br("jc_loop")

    # LEA <mem_ea>, Am (0100 mmm 111 eee rrr)
    a.label("jc4_lea")
    a.andl(R_T2, R_M5, 0xF1C0)
    a.cmpl(R_T2, 0x41C0)
    a.br_cc(CC_NE, "jc4_pea")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.cmpi(R_F1, 3)                    # LEA rejects (An)+ / -(An)
    a.br_cc(CC_E, "jc_unsupported")
    a.cmpi(R_F1, 4)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_F3, 63, 6)                # mem only + PC-rel
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.addi(R_F3, 63, 4)
    a.call("jc_emit_ea_addr")          # runtime R_T2 = EA
    a.shri(R_T3, R_M5, 9)
    a.andi(R_T3, R_T3, 7)
    a.addi(R_T3, R_T3, 9)
    _emit_j_mov_to_reg(a, R_T3, R_T2)
    a.br("jc_loop")

    # PEA <mem_ea> (0100 1000 01 eee rrr)
    a.label("jc4_pea")
    a.andl(R_T2, R_M5, 0xFFC0)
    a.cmpl(R_T2, 0x4840)
    a.br_cc(CC_NE, "jc4_jsr_jmp")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.cmpi(R_F1, 3)
    a.br_cc(CC_E, "jc_unsupported")
    a.cmpi(R_F1, 4)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_F3, 63, 6)
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.addi(R_F3, 63, 4)
    a.call("jc_emit_ea_addr")
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, -4))
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T2, 63))
    emit_j_call_helper("j_fast_ram_w32")
    a.br("jc_loop")

    # JSR (0x4E80..0x4EBF) & JMP (0x4EC0..0x4EFF)
    a.label("jc4_jsr_jmp")
    a.cmpl(R_T2, 0x4E80)
    a.br_cc(CC_E, "jc4_jj_go")
    a.cmpl(R_T2, 0x4EC0)
    a.br_cc(CC_NE, "jc4_movem_save")
    a.label("jc4_jj_go")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.cmpi(R_F1, 3)
    a.br_cc(CC_E, "jc_unsupported")
    a.cmpi(R_F1, 4)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_F3, 63, 6)
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.addi(R_F3, 63, 4)
    a.call("jc_emit_ea_addr")          # runtime R_T2 = target PC
    a.testi(R_M5, 0x40)                # bit 6 == 0 -> JSR, bit 6 == 1 -> JMP
    a.br_cc(CC_NE, "jc4_jmp_end")
    # JSR: push return PC (R_M2)
    _emit_j_alu0_const(a, _imm(0x103, 16, 16, -4))
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 16, 63))
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_A1, 63, 0))
    a.call("j_emit")
    emit_j_call_helper("j_fast_ram_w32")
    a.label("jc4_jmp_end")
    _emit_j_alu0_const(a, _rr(0x138, R_PC, R_T2, 63))
    a.br("jc_emit_tail_dynpc")

    # MOVEM.L <list>, -(An) (0x48E0..0x48E7) — every GCC / Toolbox prologue!
    a.label("jc4_movem_save")
    a.cmpl(R_T1, 0x48E0)
    a.br_cc(CC_NE, "jc4_movem_load")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.mov(R_T2, R_V0)                  # mask (bit 0 = A7 .. bit 15 = D0 in pre-dec order!)
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 9)              # host reg An (9..16)
    a.addi(R_T4, 63, 0)                # bit index 0..15 -> host reg = 16 - bit_idx
    a.label("jc4_ms_lp")
    a.cmpi(R_T4, 16)
    a.br_cc(CC_AE, "jc_loop")
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, R_T4)
    a.and_(R_V0, R_T2, R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc4_ms_nxt")
    # Pre-decrement An by 4 and store host reg (16 - R_T4)
    a.addi(R_V2, 63, -4)
    _emit_j_addi_self(a, R_T3, R_V2)
    _emit_j_mov_from_reg(a, R_A0, R_T3)
    a.addi(R_V1, 63, 16)
    a.sub(R_V1, R_V1, R_T4)
    _emit_j_mov_from_reg(a, R_A1, R_V1)
    emit_j_call_helper("j_fast_ram_w32")
    a.label("jc4_ms_nxt")
    a.addi(R_T4, R_T4, 1)
    a.br("jc4_ms_lp")

    # MOVEM.L (An)+, <list> (0x4CD8..0x4CDF) — every GCC / Toolbox epilogue!
    a.label("jc4_movem_load")
    a.cmpl(R_T1, 0x4CD8)
    a.br_cc(CC_NE, "jc4_clr")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.mov(R_T2, R_V0)                  # mask (bit 0 = D0 .. bit 15 = A7!)
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T3, R_M5, 7)
    a.addi(R_T3, R_T3, 9)              # host reg An (9..16)
    a.addi(R_T4, 63, 0)                # bit index 0..15 -> host reg = 1 + bit_idx
    a.label("jc4_ml_lp")
    a.cmpi(R_T4, 16)
    a.br_cc(CC_AE, "jc_loop")
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, R_T4)
    a.and_(R_V0, R_T2, R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc4_ml_nxt")
    _emit_j_mov_from_reg(a, R_A0, R_T3)
    a.addi(R_V2, 63, 4)
    _emit_j_addi_self(a, R_T3, R_V2)
    emit_j_call_helper("j_fast_ram_r32")
    a.addi(R_V1, R_T4, 1)
    _emit_j_mov_to_reg(a, R_V1, R_V0)
    a.label("jc4_ml_nxt")
    a.addi(R_T4, R_T4, 1)
    a.br("jc4_ml_lp")

    # CLR.B/W/L <ea> (0x4200..0x42BF) — unlocks `clr.b (a2,d0.l)` in Sieve!
    a.label("jc4_clr")
    a.andl(R_T2, R_M5, 0xFF00)
    a.cmpl(R_T2, 0x4200)
    a.br_cc(CC_NE, "jc4_tst")
    a.shri(R_T3, R_M5, 6)
    a.andi(R_T3, R_T3, 3)
    a.cmpi(R_T3, 3)
    a.br_cc(CC_E, "jc_unsupported")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.addi(R_F3, 63, 0)                # writable, no An/imm/PC
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T3)            # size 1/2/4
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    _emit_j_alu0_const(a, _rr(0x138, R_T0, 63, 63))  # R_T0 = 0
    a.mov(R_F3, R_T5)
    a.cmpi(R_F1, 0)
    a.br_cc(CC_NE, "jc4_clr_mem")
    a.call("jc_emit_write_dn")
    a.br("jc4_clr_fl")
    a.label("jc4_clr_mem")
    a.call("jc_emit_ea_addr")
    a.call("jc_emit_mem_store")
    a.label("jc4_clr_fl")
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_SR, R_SR, 0), 0xFFF0)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 4))
    a.br("jc_loop")

    # TST.B/W/L <ea> (0x4A00..0x4ABF) — unlocks `tst.b (a2,d2.l)` in Sieve!
    a.label("jc4_tst")
    a.cmpl(R_T2, 0x4A00)
    a.br_cc(CC_NE, "jc4_not_neg")
    a.shri(R_T3, R_M5, 6)
    a.andi(R_T3, R_T3, 3)
    a.cmpi(R_T3, 3)
    a.br_cc(CC_E, "jc_unsupported")    # TAS
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.addi(R_F3, 63, 0)
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T3)
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    # NOT.B/W/L Dn (0x4600..0x4687) & NEG.B/W/L Dn (0x4400..0x4487)
    a.label("jc4_not_neg")
    a.cmpl(R_T2, 0x4600)
    a.br_cc(CC_E, "jc4_nn_go")
    a.cmpl(R_T2, 0x4400)
    a.br_cc(CC_NE, "jc_unsupported")
    a.label("jc4_nn_go")
    a.shri(R_T3, R_M5, 6)
    a.andi(R_T3, R_T3, 3)
    a.cmpi(R_T3, 3)
    a.br_cc(CC_E, "jc_unsupported")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.cmpi(R_F1, 0)
    a.br_cc(CC_NE, "jc_unsupported")   # Dn fast path
    a.andi(R_F2, R_M5, 7)
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T3)
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # R_T0 = masked Dn
    a.cmpl(R_T2, 0x4600)
    a.br_cc(CC_NE, "jc4_neg_do")
    _emit_j_alu0_lit_const(a, _imm(0x183, R_T1, 63, 0), 0xFFFFFFFF)
    _emit_j_alu0_const(a, _rr(0x118, R_T0, R_T0, R_T1))
    a.call("jc_emit_write_dn")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")
    a.label("jc4_neg_do")
    _emit_j_alu0_const(a, _rr(0x138, R_A0, 63, 63))
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T0, 63))
    a.cmpi(R_T5, 4)
    a.br_cc(CC_NE, "jc4_neg_gen")
    emit_j_call_helper("j_flags_sub32")
    a.br("jc4_neg_wb")
    a.label("jc4_neg_gen")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_T5)
    a.call("j_emit")
    emit_j_call_helper("flags_sub")
    a.label("jc4_neg_wb")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.call("jc_emit_write_dn")
    a.br("jc_loop")

    # =========================================================================
    # 5. OP 5: ADDQ/SUBQ (.B/.W/.L on Dn, An, memory EAs) and DBRA Dn, d16
    # =========================================================================
    a.label("jc_chk_5")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "jc_chk_6")
    a.andl(R_T1, R_M5, 0xFFF8)
    a.cmpl(R_T1, 0x51C8)               # DBRA Dn, d16
    a.br_cc(CC_NE, "jc_chk_addq")
    a.addi(R_A0, R_M2, 2)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)
    a.addi(R_T3, R_M2, 2)
    a.add(R_T3, R_T3, R_T2)
    a.addi(R_M2, R_M2, 4)
    a.addi(R_M4, R_M4, 1)
    a.andi(R_T1, R_M5, 7)
    a.addi(R_T1, R_T1, 1)
    a.shli(R_A1, R_T1, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x103, R_T0, 0, -1))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_T0, R_T0, 0), 0xFFFF)
    a.shli(R_A1, R_T1, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1A3, R_T2, 0, 0))
    a.movl(R_A0, 0xFFFF0000)
    a.call("j_emit")
    a.shli(R_A1, R_T1, 14)
    a.orl(R_A1, R_A1, W1_ALU0 | _rr(0x138, 0, R_T2, R_T0))
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.call("jc_emit_accounting")
    _emit_j_alu0_lit_const(a, _imm(0x1F3, 62, R_T0, 0), 0xFFFF)
    a.mov(R_T4, R_M0)
    _emit_j_nop(a)
    a.cmp(R_T3, R_M3)
    a.br_cc(CC_NE, "jc_dbra_ext")
    _emit_j_alu0_const(a, _imm(0x173, 62, R_TICK, 0))
    a.addi(R_V5, R_M0, 32)
    _emit_j_brcc_target(a, CC_LE, R_V5)
    _emit_j_alu0_const(a, _imm(0x173, 62, R_IRQ, 0))
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_br_target(a, R_M1)
    a.label("jc_dbra_ext")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.shri(R_V0, R_M0, 3)
    a.andl(R_V0, R_V0, 0x007FFFFF)
    a.orl(R_V0, R_V0, (5 << 29) | (CC_E << 25))
    a.st32_cms(R_T4, R_V0)
    a.addi(R_TMP, R_T4, 4)
    a.movl(R_V1, W1_BR)
    a.st32_cms(R_TMP, R_V1)
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # ADDQ / SUBQ (.B/.W/.L on Dn, An, memory EAs!)
    a.label("jc_chk_addq")
    a.shri(R_T1, R_M5, 6)
    a.andi(R_T1, R_T1, 3)
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "jc_unsupported")    # Scc / non-DBRA DBcc
    a.shri(R_T3, R_M5, 9)
    a.andi(R_T3, R_T3, 7)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "jc_aq_qok")
    a.addi(R_T3, 63, 8)
    a.label("jc_aq_qok")
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.cmpi(R_F1, 1)
    a.br_cc(CC_NE, "jc_aq_ea")
    # ADDQ / SUBQ #q, An -> 1 SINGLE BUNDLE!
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.addi(R_T4, R_F2, 9)
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_E, "jc_aq_an_add")
    a.sub(R_T3, 63, R_T3)
    a.label("jc_aq_an_add")
    _emit_j_addi_self(a, R_T4, R_T3)
    a.br("jc_loop")

    a.label("jc_aq_ea")
    a.addi(R_F3, 63, 0)                # writable Dn or memory EA
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T1)            # size 1/2/4
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # runtime R_T0 = dst (R_T2 = EA if mem)
    _emit_j_alu0_const(a, _rr(0x138, R_A0, R_T0, 63))
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A1, 63, 0))
    a.or_(R_A1, R_A1, R_T3)
    a.call("j_emit")
    a.cmpi(R_T5, 4)
    a.br_cc(CC_NE, "jc_aq_gen")
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_NE, "jc_aq_sub32")
    emit_j_call_helper("j_flags_add32")
    a.br("jc_aq_wb")
    a.label("jc_aq_sub32")
    emit_j_call_helper("j_flags_sub32")
    a.br("jc_aq_wb")
    a.label("jc_aq_gen")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_T5)
    a.call("j_emit")
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_NE, "jc_aq_subg")
    emit_j_call_helper("flags_add")
    a.br("jc_aq_wb")
    a.label("jc_aq_subg")
    emit_j_call_helper("flags_sub")
    a.label("jc_aq_wb")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.mov(R_F3, R_T5)
    a.cmpi(R_F1, 0)
    a.br_cc(CC_NE, "jc_aq_wmem")
    a.call("jc_emit_write_dn")
    a.br("jc_loop")
    a.label("jc_aq_wmem")
    a.call("jc_emit_mem_store")
    a.br("jc_loop")

    # =========================================================================
    # 6. OP 6: BRA (tight self-loop!), BSR, ALL 14 Bcc (inline CCR checks!)
    # =========================================================================
    a.label("jc_chk_6")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_NE, "jc_chk_alu")
    a.sext8(R_T2, R_M5)
    a.addi(R_T3, R_M2, 2)
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "jc_b_short")
    a.mov(R_A0, R_T3)
    a.call("mem_r16")
    a.sext16(R_T2, R_V0)
    a.addi(R_M2, R_M2, 4)
    a.br("jc_b_disp_ok")
    a.label("jc_b_short")
    a.addi(R_M2, R_M2, 2)
    a.label("jc_b_disp_ok")
    a.add(R_T3, R_T3, R_T2)
    a.addi(R_M4, R_M4, 1)
    a.shri(R_T1, R_M5, 8)
    a.andi(R_T1, R_T1, 15)

    # BRA (cond == 0) — with tight self-loop optimization (huge for `sieve_once`!)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "jc_b_bsr")
    a.call("jc_emit_accounting")
    a.cmp(R_T3, R_M3)
    a.br_cc(CC_NE, "jc_bra_ext")
    _emit_j_alu0_const(a, _imm(0x173, 62, R_TICK, 0))
    a.addi(R_V5, R_M0, 32)
    _emit_j_brcc_target(a, CC_LE, R_V5)
    _emit_j_alu0_const(a, _imm(0x173, 62, R_IRQ, 0))
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_br_target(a, R_M1)
    a.label("jc_bra_ext")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # BSR (cond == 1)
    a.label("jc_b_bsr")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "jc_b_bcc")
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

    # Bcc (cond == 2..15) — ALL 14 conditions inline (ZERO `eval_cc` call!)
    # Sets R_T5 = TM5800 CC that branches to FALLTHROUGH (NOT taken)!
    a.label("jc_b_bcc")
    a.call("jc_emit_accounting")
    # Even conds (HI=2, CC=4, NE=6, VC=8, PL=10): single `testi R_SR, mask` -> NOT taken if NE!
    # Odd  conds (LS=3, CS=5, EQ=7, VS=9, MI=11): single `testi R_SR, mask` -> NOT taken if E!
    a.cmpi(R_T1, 12)
    a.br_cc(CC_AE, "jc_bcc_signed")
    a.addi(R_V2, 63, 5)                # HI/LS: C|Z = 5
    a.cmpi(R_T1, 4)
    a.br_cc(CC_B, "jc_bcc_mask_ok")
    a.addi(R_V2, 63, 1)                # CC/CS: C = 1
    a.cmpi(R_T1, 6)
    a.br_cc(CC_B, "jc_bcc_mask_ok")
    a.addi(R_V2, 63, 4)                # NE/EQ: Z = 4
    a.cmpi(R_T1, 8)
    a.br_cc(CC_B, "jc_bcc_mask_ok")
    a.addi(R_V2, 63, 2)                # VC/VS: V = 2
    a.cmpi(R_T1, 10)
    a.br_cc(CC_B, "jc_bcc_mask_ok")
    a.addi(R_V2, 63, 8)                # PL/MI: N = 8
    a.label("jc_bcc_mask_ok")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x163, 62, R_SR, 0))
    a.or_(R_A1, R_A1, R_V2)
    a.call("j_emit")
    a.addi(R_T5, 63, CC_NE)            # even: taken iff (SR & mask) == 0 -> not-taken iff NE
    a.testi(R_T1, 1)
    a.br_cc(CC_E, "jc_bcc_branch")
    a.addi(R_T5, 63, CC_E)             # odd:  taken iff (SR & mask) != 0 -> not-taken iff E
    a.br("jc_bcc_branch")

    a.label("jc_bcc_signed")
    # Signed GE(12)/LT(13)/GT(14)/LE(15): R_T0 = ((R_SR >> 2) ^ R_SR) & 2 (0 iff N==V, 2 iff N!=V)
    _emit_j_alu1_const(a, _imm(0x09B, R_T0, R_SR, 2))
    _emit_j_alu0_const(a, _rr(0x118, R_T0, R_T0, R_SR))
    a.cmpi(R_T1, 14)
    a.br_cc(CC_AE, "jc_bcc_gtle")
    # GE (12): taken iff (R_T0 & 2) == 0 -> not-taken iff NE; LT (13): not-taken iff E
    _emit_j_alu0_const(a, _imm(0x163, 62, R_T0, 2))
    a.addi(R_T5, 63, CC_NE)
    a.cmpi(R_T1, 12)
    a.br_cc(CC_E, "jc_bcc_branch")
    a.addi(R_T5, 63, CC_E)
    a.br("jc_bcc_branch")
    a.label("jc_bcc_gtle")
    # GT (14): taken iff ((R_T0 & 2) | (R_SR & 4)) == 0 -> not-taken iff NE; LE (15): not-taken iff E
    _emit_j_alu0_const(a, _imm(0x123, R_T0, R_T0, 2))
    _emit_j_alu0_const(a, _imm(0x123, R_T1, R_SR, 4))
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_T0, R_T1))
    _emit_j_alu0_const(a, _imm(0x173, 62, R_T0, 0))
    a.addi(R_T5, 63, CC_NE)
    a.cmpi(R_T1, 14)
    a.br_cc(CC_E, "jc_bcc_branch")
    a.addi(R_T5, 63, CC_E)

    a.label("jc_bcc_branch")
    a.mov(R_T4, R_M0)
    _emit_j_nop(a)
    a.cmp(R_T3, R_M3)
    a.br_cc(CC_NE, "jc_bcc_ext")
    _emit_j_alu0_const(a, _imm(0x173, 62, R_TICK, 0))
    a.addi(R_V5, R_M0, 32)
    _emit_j_brcc_target(a, CC_LE, R_V5)
    _emit_j_alu0_const(a, _imm(0x173, 62, R_IRQ, 0))
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_NE, R_V5)
    _emit_j_br_target(a, R_M1)
    a.label("jc_bcc_ext")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.shri(R_V0, R_M0, 3)
    a.andl(R_V0, R_V0, 0x007FFFFF)
    a.shli(R_V1, R_T5, 25)
    a.or_(R_V0, R_V0, R_V1)
    a.orl(R_V0, R_V0, 5 << 29)
    a.st32_cms(R_T4, R_V0)
    a.addi(R_TMP, R_T4, 4)
    a.movl(R_V1, W1_BR)
    a.st32_cms(R_TMP, R_V1)
    a.mov(R_A0, R_M2)
    a.movl(R_A1, W1_ALU0 | _imm(0x183, R_PC, 63, 0))
    a.call("j_emit")
    emit_j_br_helper("jit_dispatch_fast")
    a.br("jc_commit_tb")

    # =========================================================================
    # 7. OP 8/9/B/C/D: OR, SUB/SUBA, CMP/CMPA/EOR, AND/MULU/MULS/EXG, ADD/ADDA
    # =========================================================================
    a.label("jc_chk_alu")
    a.cmpi(R_T0, 0xE)
    a.br_cc(CC_E, "jc_chk_shift")
    a.cmpi(R_T0, 8)
    a.br_cc(CC_E, "jc_alu_go")
    a.cmpi(R_T0, 9)
    a.br_cc(CC_E, "jc_alu_go")
    a.cmpi(R_T0, 0xB)
    a.br_cc(CC_E, "jc_alu_go")
    a.cmpi(R_T0, 0xC)
    a.br_cc(CC_E, "jc_alu_go")
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_NE, "jc_unsupported")

    a.label("jc_alu_go")
    a.shri(R_T1, R_M5, 6)
    a.andi(R_T1, R_T1, 7)              # opmode 0..7
    a.shri(R_T4, R_M5, 9)
    a.andi(R_T4, R_T4, 7)              # Rx 0..7
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)              # EA mode
    a.andi(R_F2, R_M5, 7)              # EA reg

    # Special cases first:
    # (a) OP C: MULU.W (opmode 3), MULS.W (opmode 7), EXG (bit8=1 & op5 in {8,9,0x11}), ABCD (opmode 4 & (m5&0x30)==0)
    a.cmpi(R_T0, 0xC)
    a.br_cc(CC_NE, "jc_alu_notC")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "jc_alu_mul")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "jc_alu_mul")
    a.testl(R_M5, 0x0100)
    a.br_cc(CC_E, "jc_alu_std")
    a.shri(R_V0, R_M5, 3)
    a.andi(R_V0, R_V0, 0x1F)
    a.cmpi(R_V0, 0x08)                 # EXG Dx, Dy
    a.br_cc(CC_E, "jc_exg_dd")
    a.cmpi(R_V0, 0x09)                 # EXG Ax, Ay
    a.br_cc(CC_E, "jc_exg_aa")
    a.cmpi(R_V0, 0x11)                 # EXG Dx, Ay
    a.br_cc(CC_E, "jc_exg_da")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "jc_alu_std")
    a.testi(R_M5, 0x30)                # ABCD -> interp
    a.br_cc(CC_E, "jc_unsupported")
    a.br("jc_alu_std")

    a.label("jc_exg_dd")
    a.addi(R_V1, R_T4, 1)
    a.addi(R_V2, R_F2, 1)
    a.br("jc_exg_emit")
    a.label("jc_exg_aa")
    a.addi(R_V1, R_T4, 9)
    a.addi(R_V2, R_F2, 9)
    a.br("jc_exg_emit")
    a.label("jc_exg_da")
    a.addi(R_V1, R_T4, 1)
    a.addi(R_V2, R_F2, 9)
    a.label("jc_exg_emit")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    _emit_j_mov_from_reg(a, R_T0, R_V1)
    _emit_j_mov_from_reg(a, R_T1, R_V2)
    _emit_j_mov_to_reg(a, R_V1, R_T1)
    _emit_j_mov_to_reg(a, R_V2, R_T0)
    a.br("jc_loop")

    # MULU.W / MULS.W <ea>, Dn
    a.label("jc_alu_mul")
    a.addi(R_F3, 63, 2)                # no An, allow imm/PC
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.addi(R_F3, 63, 2)
    a.call("jc_emit_ea_load")          # R_T0 = src16
    a.addi(R_V1, R_T4, 1)
    _emit_j_mov_from_reg(a, R_A0, R_V1)
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T0, 63))
    a.addi(R_V2, 63, 0)
    a.cmpi(R_T1, 7)
    a.br_cc(CC_NE, "jc_mul_sg")
    a.addi(R_V2, 63, 1)
    a.label("jc_mul_sg")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_V2)
    a.call("j_emit")
    emit_j_call_helper("do_mul16")
    a.addi(R_V1, R_T4, 1)
    _emit_j_mov_to_reg(a, R_V1, R_V0)
    a.addi(R_V4, 63, R_V0)
    a.call("j_emit_flags_logic32")
    a.br("jc_loop")

    # (b) OP 8: DIVU/DIVS (opmode 3/7), SBCD (opmode 4 & (m5&0x30)==0) -> interp
    a.label("jc_alu_notC")
    a.cmpi(R_T0, 8)
    a.br_cc(CC_NE, "jc_alu_not8")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "jc_unsupported")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "jc_unsupported")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "jc_alu_std")
    a.testi(R_M5, 0x30)
    a.br_cc(CC_E, "jc_unsupported")
    a.br("jc_alu_std")

    # (c) OP 9/B/D: ADDA/SUBA/CMPA (opmode 3 = .W, opmode 7 = .L)
    a.label("jc_alu_not8")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "jc_alu_addr")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "jc_alu_addr")
    # Reject ADDX/SUBX (OP 9/D, opmode 4/5/6, mode in {0,1}) and CMPM (OP B, opmode 4/5/6, mode == 1)
    a.cmpi(R_T1, 4)
    a.br_cc(CC_B, "jc_alu_std")
    a.cmpi(R_T0, 0xB)
    a.br_cc(CC_E, "jc_alu_eor_chk")
    # OP 9/D opmode 4..6: mode 0/1 = ADDX/SUBX -> interp!
    a.cmpi(R_F1, 2)
    a.br_cc(CC_B, "jc_unsupported")
    a.br("jc_alu_std")

    a.label("jc_alu_eor_chk")
    # OP B opmode 4..6: mode 1 = CMPM -> interp; mode 0 or mem = EOR.B/W/L Dn, <ea>!
    a.cmpi(R_F1, 1)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_F3, 63, 0)                # writable Dn or mem EA
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_T2, R_T1, -4)             # 0=.B, 1=.W, 2=.L
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T2)
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # R_T0 = dst (R_T2 = EA if mem)
    a.addi(R_V1, R_T4, 1)
    _emit_j_mov_from_reg(a, R_T1, R_V1)  # R_T1 = src Dn
    _emit_j_alu0_const(a, _rr(0x118, R_T0, R_T0, R_T1))
    a.shri(R_F1, R_M5, 3)
    a.andi(R_F1, R_F1, 7)
    a.andi(R_F2, R_M5, 7)
    a.mov(R_F3, R_T5)
    a.cmpi(R_F1, 0)
    a.br_cc(CC_NE, "jc_eor_mem")
    a.call("jc_emit_write_dn")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")
    a.label("jc_eor_mem")
    a.call("jc_emit_mem_store")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    # ADDA / SUBA / CMPA (.W or .L)
    a.label("jc_alu_addr")
    a.addi(R_F3, 63, 3)                # all 11 EAs (incl. An, imm, PC)
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_T5, 63, 2)
    a.cmpi(R_T1, 7)
    a.br_cc(CC_NE, "jc_aa_sz")
    a.addi(R_T5, 63, 4)
    a.label("jc_aa_sz")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # R_T0 = src
    a.cmpi(R_T5, 2)
    a.br_cc(CC_NE, "jc_aa_op")
    _emit_j_alu1_const(a, _imm(0x093, R_T0, R_T0, 16))
    _emit_j_alu1_const(a, _imm(0x08B, R_T0, R_T0, 16))
    a.label("jc_aa_op")
    a.addi(R_V1, R_T4, 9)              # host reg dst An (9..16)
    a.cmpi(R_T0, 0xB)                  # CMPA -> j_flags_cmp32(An, R_T0)!
    a.br_cc(CC_NE, "jc_aa_addsub")
    _emit_j_mov_from_reg(a, R_A0, R_V1)
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T0, 63))
    emit_j_call_helper("j_flags_cmp32")
    a.br("jc_loop")
    a.label("jc_aa_addsub")
    # ADDA (0x100) / SUBA (0x130): An = An ± R_T0 (no flags!)
    a.movl(R_V2, (0x100 << 20) | 3)
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_E, "jc_aa_emit")
    a.movl(R_V2, (0x130 << 20) | 3)
    a.label("jc_aa_emit")
    a.shli(R_A1, R_V1, 14)
    a.shli(R_V0, R_V1, 8)
    a.or_(R_A1, R_A1, R_V0)
    a.orl(R_A1, R_A1, (R_T0 << 2))
    a.or_(R_A1, R_A1, R_V2)
    a.orl(R_A1, R_A1, W1_ALU0)
    a.movl(R_A0, TM5_NOP)
    a.call("j_emit")
    a.br("jc_loop")

    # Standard OP 8/9/B/C/D:
    #   opmode 0/1/2: <ea> op Dn -> Dn (or CMP <ea>, Dn)
    #   opmode 4/5/6: Dn op <mem_ea> -> <mem_ea> (for ADD/SUB/AND/OR)
    a.label("jc_alu_std")
    a.andi(R_T2, R_T1, 3)              # 0=.B, 1=.W, 2=.L
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T2)            # size 1/2/4
    a.cmpi(R_T1, 4)
    a.br_cc(CC_AE, "jc_alu_to_mem")

    # Direction 0: <ea>, Dn (allow An if ADD/SUB/CMP & size != 1; allow imm/PC!)
    a.addi(R_F3, 63, 2)                # allow imm/PC
    a.cmpi(R_T5, 1)
    a.br_cc(CC_E, "jc_alu_chk0")
    a.cmpi(R_T0, 8)
    a.br_cc(CC_E, "jc_alu_chk0")       # OR disallows An
    a.cmpi(R_T0, 0xC)
    a.br_cc(CC_E, "jc_alu_chk0")       # AND disallows An
    a.addi(R_F3, 63, 3)                # ADD/SUB/CMP .W/.L allow An!
    a.label("jc_alu_chk0")
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # R_T0 = src (<ea>)
    a.addi(R_V1, R_T4, 1)
    _emit_j_mov_from_reg(a, R_A0, R_V1)  # R_A0 = dst (Dn)
    _emit_j_alu0_const(a, _rr(0x138, R_A1, R_T0, 63))  # R_A1 = src
    a.cmpi(R_T0, 8)
    a.br_cc(CC_E, "jc_alu0_or")
    a.cmpi(R_T0, 0xC)
    a.br_cc(CC_E, "jc_alu0_and")
    # ADD / SUB / CMP
    a.cmpi(R_T5, 4)
    a.br_cc(CC_NE, "jc_alu0_agen")
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_NE, "jc_alu0_a32_sc")
    emit_j_call_helper("j_flags_add32")
    a.br("jc_alu0_wb")
    a.label("jc_alu0_a32_sc")
    a.cmpi(R_T0, 9)
    a.br_cc(CC_NE, "jc_alu0_a32_cmp")
    emit_j_call_helper("j_flags_sub32")
    a.br("jc_alu0_wb")
    a.label("jc_alu0_a32_cmp")
    emit_j_call_helper("j_flags_cmp32")
    a.br("jc_loop")

    a.label("jc_alu0_agen")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_T5)
    a.call("j_emit")
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_NE, "jc_alu0_ag_sc")
    emit_j_call_helper("flags_add")
    a.br("jc_alu0_wb")
    a.label("jc_alu0_ag_sc")
    a.cmpi(R_T0, 9)
    a.br_cc(CC_NE, "jc_alu0_ag_cmp")
    emit_j_call_helper("flags_sub")
    a.br("jc_alu0_wb")
    a.label("jc_alu0_ag_cmp")
    emit_j_call_helper("flags_cmp")
    a.br("jc_loop")

    a.label("jc_alu0_wb")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.mov(R_F2, R_T4)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_write_dn")
    a.br("jc_loop")

    a.label("jc_alu0_or")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_A0, R_A1))
    a.br("jc_alu0_lwb")
    a.label("jc_alu0_and")
    _emit_j_alu0_const(a, _rr(0x120, R_T0, R_A0, R_A1))
    a.label("jc_alu0_lwb")
    a.mov(R_F2, R_T4)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_write_dn")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    # Direction 1: Dn op <mem_ea> -> <mem_ea>
    a.label("jc_alu_to_mem")
    a.addi(R_F3, 63, 4)                # memory only (no Dn/An/imm/PC)
    a.call("jc_ea_supported")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_ea_load")          # R_T0 = dst (<mem_ea>), R_T2 = EA
    _emit_j_alu0_const(a, _rr(0x138, R_A0, R_T0, 63))
    a.addi(R_V1, R_T4, 1)
    _emit_j_mov_from_reg(a, R_A1, R_V1)  # R_A1 = src (Dn)
    a.cmpi(R_T0, 8)
    a.br_cc(CC_E, "jc_alum_or")
    a.cmpi(R_T0, 0xC)
    a.br_cc(CC_E, "jc_alum_and")
    a.cmpi(R_T5, 4)
    a.br_cc(CC_NE, "jc_alum_agen")
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_NE, "jc_alum_s32")
    emit_j_call_helper("j_flags_add32")
    a.br("jc_alum_wb")
    a.label("jc_alum_s32")
    emit_j_call_helper("j_flags_sub32")
    a.br("jc_alum_wb")
    a.label("jc_alum_agen")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_T5)
    a.call("j_emit")
    a.cmpi(R_T0, 0xD)
    a.br_cc(CC_NE, "jc_alum_sg")
    emit_j_call_helper("flags_add")
    a.br("jc_alum_wb")
    a.label("jc_alum_sg")
    emit_j_call_helper("flags_sub")
    a.label("jc_alum_wb")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.mov(R_F3, R_T5)
    a.call("jc_emit_mem_store")
    a.br("jc_loop")

    a.label("jc_alum_or")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_A0, R_A1))
    a.br("jc_alum_lwb")
    a.label("jc_alum_and")
    _emit_j_alu0_const(a, _rr(0x120, R_T0, R_A0, R_A1))
    a.label("jc_alum_lwb")
    a.mov(R_F3, R_T5)
    a.call("jc_emit_mem_store")
    a.call("jc_emit_flags_logic_sz")
    a.br("jc_loop")

    # =========================================================================
    # 8. OP E: Register & Immediate Shifts/Rotates (ASL/ASR/LSL/LSR/ROL/ROR)
    # =========================================================================
    a.label("jc_chk_shift")
    a.shri(R_T1, R_M5, 6)
    a.andi(R_T1, R_T1, 3)              # 0=.B, 1=.W, 2=.L, 3=mem(interp)
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "jc_unsupported")
    a.addi(R_T5, 63, 1)
    a.sll(R_T5, R_T5, R_T1)            # size 1/2/4
    a.addi(R_M2, R_M2, 2)
    a.addi(R_M4, R_M4, 1)
    # R_A0 = dst Dn (1 + (R_M5 & 7))
    a.andi(R_F2, R_M5, 7)
    a.addi(R_V1, R_F2, 1)
    _emit_j_mov_from_reg(a, R_A0, R_V1)
    # R_A1 = shift count (imm 1..8 if bit5==0, else reg Dn & 63)
    a.shri(R_T2, R_M5, 9)
    a.andi(R_T2, R_T2, 7)
    a.testi(R_M5, 0x20)
    a.br_cc(CC_NE, "jc_sh_rcnt")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "jc_sh_icnt")
    a.addi(R_T2, 63, 8)
    a.label("jc_sh_icnt")
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A1, 63, 0))
    a.or_(R_A1, R_A1, R_T2)
    a.call("j_emit")
    a.br("jc_sh_meta")
    a.label("jc_sh_rcnt")
    a.addi(R_V1, R_T2, 1)
    _emit_j_mov_from_reg(a, R_A1, R_V1)
    _emit_j_alu0_const(a, _imm(0x123, R_A1, R_A1, 63))
    a.label("jc_sh_meta")
    # meta = (kind<<4) | (dir<<3) | size
    a.shri(R_T3, R_M5, 3)
    a.andi(R_T3, R_T3, 3)
    a.shli(R_T3, R_T3, 4)
    a.shri(R_T4, R_M5, 8)
    a.andi(R_T4, R_T4, 1)
    a.shli(R_T4, R_T4, 3)
    a.or_(R_T3, R_T3, R_T4)
    a.or_(R_T3, R_T3, R_T5)
    a.movl(R_A0, TM5_NOP)
    a.movl(R_A1, W1_ALU0 | _imm(0x103, R_A2, 63, 0))
    a.or_(R_A1, R_A1, R_T3)
    a.call("j_emit")
    emit_j_call_helper("j_shift_fast")
    _emit_j_alu0_const(a, _rr(0x138, R_T0, R_V0, 63))
    a.andi(R_F2, R_M5, 7)
    a.mov(R_F3, R_T5)
    a.call("jc_emit_write_dn")
    a.br("jc_loop")

    # =========================================================================
    # Block Termination & TB Publication
    # =========================================================================
    a.label("jc_unsupported")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jc_finish_fallthrough")
    a.pop(R_V1)
    a.shli(R_V0, R_OVL, 24)
    a.or_(R_V0, R_V0, R_M3)
    a.ori(R_V0, R_V0, 1)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_TMP, R_V1, 4)
    a.addi(R_V0, 63, 0)
    a.st32_cms(R_TMP, R_V0)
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

    a.label("jc_commit_tb")
    a.st_st(OFF_JIT_CURSOR, R_M0)
    a.mov(R_A0, R_M1)
    a.mov(R_A1, R_M0)
    a.call("jit_publish_range")
    a.pop(R_V1)
    a.shli(R_V0, R_OVL, 24)
    a.or_(R_V0, R_V0, R_M3)
    a.ori(R_V0, R_V0, 1)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_TMP, R_V1, 4)
    a.st32_cms(R_TMP, R_M1)
    a.ld_st(R_V0, OFF_JIT_BLOCKS)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_JIT_BLOCKS, R_V0)
    a.mtlr(R_M1)
    a.ret()

    # --- Helper: emit inline 32-bit flags_logic on runtime register in R_V4 ---
    a.label("j_emit_flags_logic32")
    a.push_lr(R_LR)
    _emit_j_alu0_lit_const(a, _imm(0x1A3, R_SR, R_SR, 0), 0xFFF0)
    a.shli(R_A1, R_V4, 8)
    a.orl(R_A1, R_A1, W1_ALU0 | _imm(0x1E3, 62, 0, 0))
    a.movl(R_A0, 0x80000000)
    a.call("j_emit")
    a.addi(R_V5, R_M0, 16)
    _emit_j_brcc_target(a, CC_E, R_V5)
    _emit_j_alu0_const(a, _imm(0x13B, R_SR, R_SR, 8))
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
