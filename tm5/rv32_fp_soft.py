#!/usr/bin/env python3
"""IEEE-754 RV32F/D soft-float module for native TM5800 VLIW Stage-2 RV32GC CMS.

Emits `exec_op_fp` (opcode 0x53) and `exec_op_fmadd` (opcodes 0x43/0x47/0x4B/0x4F)
plus compact internal `fpu_*` helpers using strictly real-silicon-safe `RV32Asm`
primitives (ALU1-only shifts/shladd, 0x07B variable shifts, lsu/load/st_cms_delay=2,
MTLR+3 NOPs+FENCE, and `push_lr` for CALL->MFLR Rule 8 safety).

Register preservation contract:
  - Never touches r16..r31 (pinned VM state).
  - Never clobbers R_INSN (r32) or R_ILEN (r33).
  - Preserves R_RD (r34), R_IMM (r37, resolved rounding mode 0..4), and R_SP (r47)
    across all internal `fpu_*` helpers.
"""

from __future__ import annotations

from rv32_stage2_cms import (
    CC_A,
    CC_AE,
    CC_B,
    CC_BE,
    CC_E,
    CC_G,
    CC_GE,
    CC_L,
    CC_NE,
    MASK32,
    OFF_F_BASE,
    OFF_FCSR,
    OFF_FMA_SCRATCH,
    OFF_FP_SCRATCH,
    OFF_HW_FPCR,
    R_A0,
    R_A1,
    R_A2,
    R_A3,
    R_IMM,
    R_INSN,
    R_LR_SAVE,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_RD,
    R_RS1,
    R_RS2,
    R_SSTATUS,
    R_STATE,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_T6,
    R_T7,
    R_T8,
    R_TMP,
    R_TMP2,
    RV32Asm,
    SSTATUS_FS,
)

# Canonical quiet NaNs (RISC-V Unprivileged Spec)
F64_QNAN_HI = 0x7FF80000
F32_QNAN = 0x7FC00000

# IEEE-754 / RISC-V fcsr.fflags exception bits (bits 4:0)
FFLAGS_NX = 0x01  # Inexact
FFLAGS_UF = 0x02  # Underflow (tininess after rounding + inexact)
FFLAGS_OF = 0x04  # Overflow
FFLAGS_DZ = 0x08  # Divide by zero
FFLAGS_NV = 0x10  # Invalid operation


def _emit_helpers(a: RV32Asm) -> None:
    """Emit shared low-level IEEE-754 hardware-FPU subroutines (`fpu_*`)."""

    # -------------------------------------------------------------------------
    # fpu_raise_flags (leaf): OR R_TMP (RISC-V fflags mask 0..0x1F) into OFF_FCSR
    # and mark sstatus.FS Dirty if non-zero. Preserves ALL regs except R_TMP, R_TMP2.
    # -------------------------------------------------------------------------
    a.label("fpu_raise_flags")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_rf_done")
    a.push(R_TMP)
    a.ld_state(R_TMP2, OFF_FCSR)
    a.pop(R_TMP)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.st_state(OFF_FCSR, R_TMP2)
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)
    a.label("fpu_rf_done")
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_hw_clear_fpsr (leaf): zero TM5800 hardware FPSR via FLDSR (CMS 0x0B0).
    # Preserves ALL regs except R_TMP, R_TMP2.
    # -------------------------------------------------------------------------
    a.label("fpu_hw_clear_fpsr")
    a.addl(R_TMP, R_STATE, OFF_FP_SCRATCH + 12)
    a.st32_cms(R_TMP, 63)
    a.fldsr_cms(R_TMP)
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_hw_harvest_fpsr (leaf): read TM5800 FPSR via FSTSR16 (CMS 0x0B4) and
    # map x87 sticky bits (IE=0, ZE=2, OE=3, UE=4, PE=5) -> RISC-V fflags in OFF_FCSR.
    # Input: R_TMP = allow_uf (1 iff packed result has biased exp == 0, enforcing
    #        RISC-V tininess-after-rounding!).
    # Preserves R_A0..R_A3, R_T0..R_T8, R_RD, R_IMM, R_INSN, R_ILEN.
    # -------------------------------------------------------------------------
    a.label("fpu_hw_harvest_fpsr")
    a.mov(R_M1, R_TMP)                 # save allow_uf
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH + 12)
    a.fstsr16_cms(R_M0)
    a.ld32_cms(R_M0, R_M0)
    a.mov(R_TMP, 63)
    a.testi(R_M0, 0x01)                # IE -> NV (0x10)
    a.br_cc(CC_E, "fpu_hf_ze")
    a.ori(R_TMP, R_TMP, FFLAGS_NV)
    a.label("fpu_hf_ze")
    a.testi(R_M0, 0x04)                # ZE -> DZ (0x08)
    a.br_cc(CC_E, "fpu_hf_oe")
    a.ori(R_TMP, R_TMP, FFLAGS_DZ)
    a.label("fpu_hf_oe")
    a.testi(R_M0, 0x08)                # OE -> OF (0x04)
    a.br_cc(CC_E, "fpu_hf_pe")
    a.ori(R_TMP, R_TMP, FFLAGS_OF)
    a.label("fpu_hf_pe")
    a.testi(R_M0, 0x20)                # PE -> NX (0x01) (+ UF iff allow_uf && UE)
    a.br_cc(CC_E, "fpu_raise_flags")
    a.ori(R_TMP, R_TMP, FFLAGS_NX)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_E, "fpu_raise_flags")
    a.testi(R_M0, 0x10)                # UE (tininess) must ALSO be set!
    a.br_cc(CC_E, "fpu_raise_flags")
    a.ori(R_TMP, R_TMP, FFLAGS_UF)
    a.br("fpu_raise_flags")

    # -------------------------------------------------------------------------
    # Shared non-leaf return epilogues (saves ~700 B across 7 callees)
    # -------------------------------------------------------------------------
    a.label("fpu_ret_qnan64")
    a.movl(R_A1, F64_QNAN_HI)
    a.mov(R_A0, 63)
    a.br("fpu_ret_lr")

    a.label("fpu_ret_inf64")
    a.orl(R_A1, R_T8, 0x7FF00000)
    a.mov(R_A0, 63)
    a.br("fpu_ret_lr")

    a.label("fpu_ret_zero64")
    a.mov(R_A1, R_T8)
    a.mov(R_A0, 63)

    a.label("fpu_ret_lr")
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.ret()

    # -------------------------------------------------------------------------
    # Shared f-register load helpers (eliminates repeated ld_freg delay NOPs)
    #   fpu_ld_a      (leaf): f[R_T2] -> (R_A0, R_A1)
    #   fpu_ld_ab     (leaf): f[R_T2] -> (R_A0, R_A1), f[R_T3] -> (R_A2, R_A3)
    #   fpu_ld_ab_fmt (non-leaf): if (R_T0 & 1) == 0 widen .s->.d, else load .d
    # -------------------------------------------------------------------------
    a.label("fpu_ld_a")
    a.ld_freg(R_A0, R_A1, R_T2)
    a.ret()

    a.label("fpu_ld_ab")
    a.ld_freg(R_A0, R_A1, R_T2)
    a.ld_freg(R_A2, R_A3, R_T3)
    a.ret()

    a.label("fpu_ld_ab_fmt")
    a.push_lr(R_LR_SAVE)
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "fpu_ld_ab_fmt_d")
    a.ld_freg(R_A0, R_A1, R_T3)
    a.call("fpu_f32_to_f64")
    a.mov(R_A2, R_A0)
    a.mov(R_A3, R_A1)
    a.ld_freg(R_A0, R_A1, R_T2)
    a.call("fpu_f32_to_f64")
    a.br("fpu_ret_lr")
    a.label("fpu_ld_ab_fmt_d")
    a.call("fpu_ld_ab")
    a.br("fpu_ret_lr")

    # -------------------------------------------------------------------------
    # fpu_cmp64_info (leaf):
    #   Inputs: a=(R_A0, R_A1), b=(R_A2, R_A3)
    #   Outputs: R_T4=a_nan (0=no, 1=qNaN, 3=sNaN), R_T5=b_nan (0=no, 1=qNaN, 3=sNaN),
    #            R_T6=-1 if key(a)<key(b), 0 if ==, +1 if > (with -0.0 < +0.0)
    # -------------------------------------------------------------------------
    a.label("fpu_cmp64_info")
    a.mov(R_T4, 63)
    a.andl(R_M0, R_A1, 0x7FFFFFFF)
    a.cmpl(R_M0, 0x7FF00000)
    a.br_cc(CC_B, "fpu_ci_bnan")
    a.br_cc(CC_A, "fpu_ci_anan_set")
    a.cmpi(R_A0, 0)
    a.br_cc(CC_E, "fpu_ci_bnan")
    a.label("fpu_ci_anan_set")
    a.addi(R_T4, 63, 1)
    a.testl(R_A1, 0x00080000)
    a.br_cc(CC_NE, "fpu_ci_bnan")
    a.addi(R_T4, 63, 3)

    a.label("fpu_ci_bnan")
    a.mov(R_T5, 63)
    a.andl(R_M1, R_A3, 0x7FFFFFFF)
    a.cmpl(R_M1, 0x7FF00000)
    a.br_cc(CC_B, "fpu_ci_keys")
    a.br_cc(CC_A, "fpu_ci_bnan_set")
    a.cmpi(R_A2, 0)
    a.br_cc(CC_E, "fpu_ci_keys")
    a.label("fpu_ci_bnan_set")
    a.addi(R_T5, 63, 1)
    a.testl(R_A3, 0x00080000)
    a.br_cc(CC_NE, "fpu_ci_keys")
    a.addi(R_T5, 63, 3)

    a.label("fpu_ci_keys")
    a.movl(R_TMP, MASK32)
    a.movl(R_TMP2, 0x80000000)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_L, "fpu_ci_ak_neg")
    a.xor(R_M1, R_A1, R_TMP2)
    a.mov(R_M0, R_A0)
    a.br("fpu_ci_bkey")
    a.label("fpu_ci_ak_neg")
    a.xor(R_M1, R_A1, R_TMP)
    a.xor(R_M0, R_A0, R_TMP)
    a.label("fpu_ci_bkey")
    a.cmpi(R_A3, 0)
    a.br_cc(CC_L, "fpu_ci_bk_neg")
    a.xor(R_M3, R_A3, R_TMP2)
    a.mov(R_M2, R_A2)
    a.br("fpu_ci_ord")
    a.label("fpu_ci_bk_neg")
    a.xor(R_M3, R_A3, R_TMP)
    a.xor(R_M2, R_A2, R_TMP)

    a.label("fpu_ci_ord")
    a.mov(R_T6, 63)
    a.cmp(R_M1, R_M3)
    a.br_cc(CC_B, "fpu_ci_lt")
    a.br_cc(CC_A, "fpu_ci_gt")
    a.cmp(R_M0, R_M2)
    a.br_cc(CC_B, "fpu_ci_lt")
    a.br_cc(CC_A, "fpu_ci_gt")
    a.ret()
    a.label("fpu_ci_lt")
    a.addi(R_T6, 63, -1)
    a.ret()
    a.label("fpu_ci_gt")
    a.addi(R_T6, 63, 1)
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_resolve_rm (leaf): R_T1 = raw 3-bit rm -> R_IMM = resolved rm (0..4)
    #   Branches directly to `illegal_insn` if rm is reserved (>= 5).
    #   (Called only with empty FP stack frame.)
    # -------------------------------------------------------------------------
    a.label("fpu_resolve_rm")
    a.mov(R_IMM, R_T1)
    a.cmpi(R_IMM, 7)
    a.br_cc(CC_NE, "fpu_rm_chk")
    a.ld_state(R_IMM, OFF_FCSR)
    a.shri(R_IMM, R_IMM, 5)
    a.andi(R_IMM, R_IMM, 7)
    a.label("fpu_rm_chk")
    a.cmpi(R_IMM, 5)
    a.br_cc(CC_AE, "illegal_insn")
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_should_round_up (leaf):
    #   Inputs: R_IMM=rm (0..4), R_T8=sign (0 or 0x80000000),
    #           R_M4=guard (0 or 1), R_M5=round_or_sticky (0 or nz), R_M0=lsb in bit 0
    #   Output: R_TMP = 1 if round magnitude up, else 0
    # -------------------------------------------------------------------------
    a.label("fpu_should_round_up")
    a.mov(R_TMP, 63)
    a.cmpi(R_IMM, 0)                   # RNE
    a.br_cc(CC_NE, "fpu_ru_not_rne")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_E, "fpu_ru_ret")
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fpu_ru_yes")
    a.testi(R_M0, 1)
    a.br_cc(CC_NE, "fpu_ru_yes")
    a.ret()

    a.label("fpu_ru_not_rne")
    a.cmpi(R_IMM, 1)                   # RTZ
    a.br_cc(CC_E, "fpu_ru_ret")
    a.cmpi(R_IMM, 4)                   # RMM
    a.br_cc(CC_NE, "fpu_ru_dir")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "fpu_ru_yes")
    a.ret()

    a.label("fpu_ru_dir")
    a.or_(R_TMP2, R_M4, R_M5)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "fpu_ru_ret")
    a.cmpi(R_IMM, 2)                   # RDN
    a.br_cc(CC_NE, "fpu_ru_rup")
    a.cmpi(R_T8, 0)
    a.br_cc(CC_NE, "fpu_ru_yes")
    a.ret()
    a.label("fpu_ru_rup")              # RUP
    a.cmpi(R_T8, 0)
    a.br_cc(CC_E, "fpu_ru_yes")
    a.label("fpu_ru_ret")
    a.ret()
    a.label("fpu_ru_yes")
    a.addi(R_TMP, 63, 1)
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_ovf_is_inf (leaf):
    #   Inputs: R_IMM=rm (0..4), R_T8=sign (0 or 0x80000000)
    #   Output: R_TMP = 1 -> ±Inf, 0 -> ±MAX_FINITE
    # -------------------------------------------------------------------------
    a.label("fpu_ovf_is_inf")
    a.addi(R_TMP, 63, 1)
    a.cmpi(R_IMM, 0)
    a.br_cc(CC_E, "fpu_ovf_ret")
    a.cmpi(R_IMM, 4)
    a.br_cc(CC_E, "fpu_ovf_ret")
    a.cmpi(R_IMM, 1)
    a.br_cc(CC_E, "fpu_ovf_max")
    a.cmpi(R_IMM, 2)
    a.br_cc(CC_NE, "fpu_ovf_rup")
    a.cmpi(R_T8, 0)
    a.br_cc(CC_NE, "fpu_ovf_ret")
    a.label("fpu_ovf_max")
    a.mov(R_TMP, 63)
    a.label("fpu_ovf_ret")
    a.ret()
    a.label("fpu_ovf_rup")
    a.cmpi(R_T8, 0)
    a.br_cc(CC_NE, "fpu_ovf_max")
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_hw_exact_binop64 (non-leaf, 100% native TM5800 HW FPU exact bracket):
    #   Inputs: (R_A0:R_A1)=a64, (R_A2:R_A3)=b64, R_T7=op (0=add,1=sub,2=mul,3=div),
    #           R_IMM=rm (0..4)
    #   Outputs: (R_A0:R_A1)=exact IEEE-754 f64 for ALL 5 RMs & ALL subnormals!
    #   Uses w28..w31 scratch; preserves R_RD, R_IMM, R_INSN, R_ILEN, R_T0.
    # -------------------------------------------------------------------------
    a.label("fpu_hw_exact_binop64")
    a.push_lr(R_LR_SAVE)
    a.push(R_T0)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)
    a.addi(R_M0, R_M0, 8)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, R_A2)
    a.st32_cms(R_M1, R_A3)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.fld64_cms(30, R_M0)              # w30 = a
    a.addi(R_M0, R_M0, 8)
    a.fld64_cms(31, R_M0)              # w31 = b

    # 1. e_dn in 64-bit extended RDN (FPCR = 0x077F) -> w28 (update_sr=True captures IE/ZE!)
    a.call("fpu_hw_clear_fpsr")
    a.movl(R_M4, 0x077F)
    a.call("fpu_hw_set_fpcr")
    a.cmpi(R_T7, 0)
    a.br_cc(CC_NE, "fpu_ex_dn1")
    a.fadd(28, 30, 31, update_sr=True)
    a.br("fpu_ex_dn_pack")
    a.label("fpu_ex_dn1")
    a.cmpi(R_T7, 1)
    a.br_cc(CC_NE, "fpu_ex_dn2")
    a.fsub(28, 30, 31, update_sr=True)
    a.br("fpu_ex_dn_pack")
    a.label("fpu_ex_dn2")
    a.cmpi(R_T7, 2)
    a.br_cc(CC_NE, "fpu_ex_dn3")
    a.fmul(28, 30, 31, update_sr=True)
    a.br("fpu_ex_dn_pack")
    a.label("fpu_ex_dn3")
    a.fdiv(28, 30, 31, update_sr=True)

    a.label("fpu_ex_dn_pack")
    a.fe2d(29, 28)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.fst64_cms(R_M0, 29)
    a.ld32_cms(R_A0, R_M0)
    a.ld32_cms(R_A1, R_M1)
    a.call("fpu_hw_canon_f64")
    a.mov(R_M2, R_A0)                  # r_dn_lo
    a.mov(R_M3, R_A1)                  # r_dn_hi

    # 2. e_up in 64-bit extended RUP (FPCR = 0x0B7F) -> w29
    a.movl(R_M4, 0x0B7F)
    a.call("fpu_hw_set_fpcr")
    a.cmpi(R_T7, 0)
    a.br_cc(CC_NE, "fpu_ex_up1")
    a.fadd(29, 30, 31)
    a.br("fpu_ex_up_pack")
    a.label("fpu_ex_up1")
    a.cmpi(R_T7, 1)
    a.br_cc(CC_NE, "fpu_ex_up2")
    a.fsub(29, 30, 31)
    a.br("fpu_ex_up_pack")
    a.label("fpu_ex_up2")
    a.cmpi(R_T7, 2)
    a.br_cc(CC_NE, "fpu_ex_up3")
    a.fmul(29, 30, 31)
    a.br("fpu_ex_up_pack")
    a.label("fpu_ex_up3")
    a.fdiv(29, 30, 31)

    a.label("fpu_ex_up_pack")
    a.fe2d(30, 29)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.fst64_cms(R_M0, 30)
    a.ld32_cms(R_A0, R_M0)             # r_up_lo
    a.ld32_cms(R_A1, R_M1)             # r_up_hi
    a.call("fpu_hw_canon_f64")

    # If r_dn == r_up -> exact or NaN/Inf -> harvest IE/ZE only (never PE/OF/UF)
    a.cmp(R_A0, R_M2)
    a.br_cc(CC_NE, "fpu_ex_call_bk")
    a.cmp(R_A1, R_M3)
    a.br_cc(CC_E, "fpu_ex_ret_exact")

    a.label("fpu_ex_call_bk")
    a.call("fpu_hw_exact_bracket64")
    a.pop(R_T0)
    a.br("fpu_ret_lr")

    a.label("fpu_ex_ret_exact")
    # Exact or NaN/Inf: harvest IE/ZE from e_dn FPSR only (not PE/OE/UE)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH + 12)
    a.fstsr16_cms(R_M0)
    a.ld32_cms(R_M0, R_M0)
    a.mov(R_TMP, 63)
    a.testi(R_M0, 0x01)
    a.br_cc(CC_E, "fpu_ex_ex_ze")
    a.ori(R_TMP, R_TMP, FFLAGS_NV)
    a.label("fpu_ex_ex_ze")
    a.testi(R_M0, 0x04)
    a.br_cc(CC_E, "fpu_ex_ex_raise")
    a.ori(R_TMP, R_TMP, FFLAGS_DZ)
    a.label("fpu_ex_ex_raise")
    a.call("fpu_raise_flags")
    a.pop(R_T0)
    a.br("fpu_ret_lr")

    # -------------------------------------------------------------------------
    # fpu_hw_exact_bracket64 (non-leaf):
    #   Shared exact IEEE-754 binary64 bracket resolver for `fpu_hw_exact_binop64`
    #   and `fpu_hw_exact_fma64` (all 5 RMs, subnormals, exact |X|>=2^1024 OF check).
    #   Inputs: w28=e_dn (<=X), w29=e_up (>=X), (R_M2,R_M3)=r_dn, (R_A0,R_A1)=r_up
    #           (r_dn != r_up; both canonicalized), R_IMM=rm (0..4).
    #   Outputs: (R_A0,R_A1)=exact f64 result; raises exact fflags in OFF_FCSR.
    #   Preserves: R_INSN, R_ILEN, R_RD, R_RS1, R_RS2, R_IMM, R_T0..R_T8, w0..w27.
    # -------------------------------------------------------------------------
    a.label("fpu_hw_exact_bracket64")
    a.push_lr(R_LR_SAVE)
    # Exact zero cancellation: r_dn == -0.0 and r_up == +0.0 -> exact (no fflags!)
    a.or_(R_TMP, R_A0, R_A1)
    a.or_(R_TMP, R_TMP, R_M2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_bk64_inexact")
    a.cmpl(R_M3, 0x80000000)
    a.br_cc(CC_NE, "fpu_bk64_inexact")
    a.cmpi(R_IMM, 2)                   # RM_RDN -> -0.0, all others -> +0.0
    a.br_cc(CC_NE, "fpu_ret_lr")
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.br("fpu_ret_lr")

    a.label("fpu_bk64_inexact")
    a.cmpi(R_IMM, 2)                   # RM_RDN
    a.br_cc(CC_E, "fpu_bk64_ret_dn")
    a.cmpi(R_IMM, 3)                   # RM_RUP
    a.br_cc(CC_E, "fpu_bk64_ret_up")
    a.cmpi(R_IMM, 1)                   # RM_RTZ -> r_up if neg else r_dn
    a.br_cc(CC_NE, "fpu_bk64_mid")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_L, "fpu_bk64_ret_up")
    a.br("fpu_bk64_ret_dn")

    # RM_RNE (0) or RM_RMM (4): compute exact midpoint w30 in 64-bit extended RNE
    a.label("fpu_bk64_mid")
    a.movl(R_M4, 0x037F)
    a.call("fpu_hw_set_fpcr")
    a.andl(R_TMP, R_A1, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_E, "fpu_bk64_mid_ovf")
    a.andl(R_TMP, R_M3, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_E, "fpu_bk64_mid_ovf")

    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, R_M2)
    a.st32_cms(R_M1, R_M3)
    a.addi(R_M0, R_M0, 8)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.fld64_cms(30, R_M0)              # w30 = r_dn
    a.addi(R_M0, R_M0, 8)
    a.fld64_cms(31, R_M0)              # w31 = r_up
    a.fadd(30, 30, 31)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.movl(R_TMP, 0x3FE00000)          # 0.5
    a.st32_cms(R_M0, 63)
    a.st32_cms(R_M1, R_TMP)
    a.fld64_cms(31, R_M0)
    a.fmul(30, 30, 31)                 # w30 = mid
    a.br("fpu_bk64_cmp_mid")

    a.label("fpu_bk64_mid_ovf")
    a.andl(R_TMP, R_M3, 0x80000000)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.movl(R_TMP2, MASK32)
    a.st32_cms(R_M0, R_TMP2)
    a.orl(R_TMP2, R_TMP, 0x7FEFFFFF)   # ±DBL_MAX
    a.st32_cms(R_M1, R_TMP2)
    a.addi(R_M0, R_M0, 8)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, 63)
    a.orl(R_TMP2, R_TMP, 0x7C900000)   # ±2^970
    a.st32_cms(R_M1, R_TMP2)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.fld64_cms(30, R_M0)
    a.addi(R_M0, R_M0, 8)
    a.fld64_cms(31, R_M0)
    a.fadd(30, 30, 31)                 # w30 = ±(DBL_MAX + 2^970)

    a.label("fpu_bk64_cmp_mid")
    a.fcom(28, 30)
    a.fbr_cc(CC_A, "fpu_bk64_ret_up")  # e_dn > mid -> pick r_up
    a.fcom(29, 30)
    a.fbr_cc(CC_B, "fpu_bk64_ret_dn")  # e_up < mid -> pick r_dn
    a.fcom(28, 30)
    a.fbr_cc(CC_NE, "fpu_bk64_chk_upeq")  # e_dn < mid -> check e_up == mid
    a.fcom(29, 30)
    a.fbr_cc(CC_A, "fpu_bk64_ret_up")  # e_dn == mid && e_up > mid -> pick r_up
    a.br("fpu_bk64_tie")
    a.label("fpu_bk64_chk_upeq")
    a.fcom(29, 30)
    a.fbr_cc(CC_E, "fpu_bk64_ret_dn")  # e_dn < mid && e_up == mid -> pick r_dn

    a.label("fpu_bk64_tie")
    a.cmpi(R_IMM, 4)                   # RM_RMM: away from zero
    a.br_cc(CC_NE, "fpu_bk64_tie_rne")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_L, "fpu_bk64_ret_dn")
    a.br("fpu_bk64_ret_up")
    a.label("fpu_bk64_tie_rne")
    a.testi(R_M2, 1)                   # RNE: even LSB
    a.br_cc(CC_E, "fpu_bk64_ret_dn")
    a.br("fpu_bk64_ret_up")

    a.label("fpu_bk64_ret_dn")
    a.mov(R_M4, R_A1)                  # preserve r_up_hi
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.br("fpu_bk64_flag_chk")
    a.label("fpu_bk64_ret_up")
    a.mov(R_M4, R_A1)
    a.label("fpu_bk64_flag_chk")
    # Exact IEEE-754 flags for inexact result:
    # 1. Chosen result is ±Inf -> OF | NX
    a.andl(R_TMP, R_A1, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_E, "fpu_bk64_flag_ovf")
    # 2. Other bracket end was ±Inf (|X| > DBL_MAX, chosen ±DBL_MAX): OF iff |X| >= 2^1024!
    a.andl(R_TMP, R_M3, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_E, "fpu_bk64_chk_2e1024")
    a.andl(R_TMP, R_M4, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_NE, "fpu_bk64_chk_uf")
    a.label("fpu_bk64_chk_2e1024")
    # Construct exact ±2^1024 = (±2^1023) + (±2^1023) in w30 (PC=3 already active!)
    a.andl(R_TMP, R_A1, 0x80000000)
    a.orl(R_TMP2, R_TMP, 0x7FE00000)   # ±2^1023
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, 63)
    a.st32_cms(R_M1, R_TMP2)
    a.fld64_cms(30, R_M0)
    a.fadd(30, 30, 30)                 # w30 = ±2^1024 exact
    a.cmpi(R_A1, 0)
    a.br_cc(CC_L, "fpu_bk64_ovf_neg")
    a.fcom(28, 30)                     # positive: X >= 2^1024 iff e_dn >= +2^1024
    a.fbr_cc(CC_AE, "fpu_bk64_flag_ovf")
    a.br("fpu_bk64_flag_nx")
    a.label("fpu_bk64_ovf_neg")
    a.fcom(29, 30)                     # negative: X <= -2^1024 iff e_up <= -2^1024
    a.fbr_cc(CC_BE, "fpu_bk64_flag_ovf")
    a.br("fpu_bk64_flag_nx")

    a.label("fpu_bk64_chk_uf")
    a.andl(R_TMP, R_A1, 0x7FF00000)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_bk64_flag_nx")
    a.addi(R_TMP, 63, FFLAGS_UF | FFLAGS_NX)
    a.br("fpu_bk64_flag_do")
    a.label("fpu_bk64_flag_ovf")
    a.addi(R_TMP, 63, FFLAGS_OF | FFLAGS_NX)
    a.br("fpu_bk64_flag_do")
    a.label("fpu_bk64_flag_nx")
    a.addi(R_TMP, 63, FFLAGS_NX)
    a.label("fpu_bk64_flag_do")
    a.call("fpu_raise_flags")
    a.br("fpu_ret_lr")

    # fpu_hw_fst64_w31 (leaf): store pre-FE2D w31 -> OFF_FP_SCRATCH -> (R_A0, R_A1).
    # Caller issued `fe2d(31, ...)` immediately before `call` (call + addl + addi + 2 nops = 5 cyc >= Rule 12!).
    a.label("fpu_hw_fst64_w31")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.nop()
    a.nop()
    a.fst64_cms(R_M0, 31)
    a.ld32_cms(R_A0, R_M0)
    a.ld32_cms(R_A1, R_M1)
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_hw_exact_fma64 (non-leaf, 100% IEEE-754 single-rounded binary64 FMA):
    #   Inputs: OFF_FMA_SCRATCH +0/+8/+16 = raw f64 (a, b, c),
    #           R_T0 = op (0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD), R_IMM = rm (0..4).
    #   Outputs: (R_A0, R_A1) = exact IEEE-754 f64 result; raises exact fflags.
    #   Preserves: R_INSN, R_ILEN, R_RD, R_RS1, R_RS2, R_IMM, R_T3..R_T8, w0..w25!
    # -------------------------------------------------------------------------
    a.label("fpu_hw_exact_fma64")
    a.push_lr(R_LR_SAVE)
    a.addl(R_M0, R_STATE, OFF_FMA_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.addi(R_M4, R_M0, 8)
    a.ld32_cms(R_A0, R_M0)             # a_lo
    a.ld32_cms(R_A1, R_M1)             # a_hi
    a.addi(R_M5, R_M0, 12)
    a.ld32_cms(R_A2, R_M4)             # b_lo
    a.ld32_cms(R_A3, R_M5)             # b_hi
    a.addi(R_T1, R_M0, 16)
    a.addi(R_T2, R_M0, 20)
    a.ld32_cms(R_M2, R_T1)             # c_lo
    a.ld32_cms(R_M3, R_T2)             # c_hi

    # Apply op sign flips: bit 1 negates a (product), bit 0 negates c
    a.movl(R_TMP, 0x80000000)
    a.testi(R_T0, 2)
    a.br_cc(CC_E, "fpu_fma64_no_nega")
    a.xor(R_A1, R_A1, R_TMP)
    a.st32_cms(R_M1, R_A1)
    a.label("fpu_fma64_no_nega")
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_fma64_no_negc")
    a.xor(R_M3, R_M3, R_TMP)
    a.st32_cms(R_T2, R_M3)
    a.label("fpu_fma64_no_negc")

    # 1. Inf/NaN special case (any biased exp == 0x7FF) -> HW PC=3 eval, harvest IE->NV only
    a.movl(R_TMP2, 0x7FF00000)
    a.and_(R_TMP, R_A1, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "fpu_fma64_special")
    a.and_(R_TMP, R_A3, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "fpu_fma64_special")
    a.and_(R_TMP, R_M3, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "fpu_fma64_special")

    # 2. Finite a == 0 || b == 0 -> exact signed zero + c (no fflags)
    a.andl(R_TMP, R_A1, 0x7FFFFFFF)
    a.or_(R_TMP, R_TMP, R_A0)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_fma64_ab_zero")
    a.andl(R_TMP, R_A3, 0x7FFFFFFF)
    a.or_(R_TMP, R_TMP, R_A2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_fma64_ab_zero")

    # 3. Finite non-zero a, b: store Dekker splitter C = 2^32 + 1 (0x41F00000_01000000)
    a.addl(R_M2, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M3, R_M2, 4)
    a.movl(R_TMP, 0x01000000)
    a.movl(R_TMP2, 0x41F00000)
    a.st32_cms(R_M2, R_TMP)
    a.st32_cms(R_M3, R_TMP2)
    a.movl(R_M4, 0x037F)               # PC=3 (64-bit sig, 15-bit exp), RNE
    a.call("fpu_hw_set_fpcr")
    a.addi(R_M4, R_M0, 8)
    a.fld64_cms(26, R_M0)              # w26 = a'
    a.fld64_cms(27, R_M4)              # w27 = b
    a.fld64_cms(28, R_M2)              # w28 = C = 2^32 + 1

    # Interleaved Veltkamp/Dekker TwoProduct(a', b) in PC=3 -> (w29=p, w26=e), exact to 106 bits!
    a.fmul(29, 26, 27)                 # w29 = p = a' * b
    a.fmul(30, 28, 26)                 # w30 = ta = C * a'
    a.fmul(31, 28, 27)                 # w31 = tb = C * b
    a.fsub(28, 30, 26)                 # w28 = ta - a'
    a.fsub(30, 30, 28)                 # w30 = ah = ta - (ta - a')
    a.fsub(28, 31, 27)                 # w28 = tb - b
    a.fsub(26, 26, 30)                 # w26 = al = a' - ah
    a.fsub(31, 31, 28)                 # w31 = bh = tb - (tb - b)
    a.fsub(27, 27, 31)                 # w27 = bl = b - bh
    a.fmul(28, 30, 31)                 # w28 = ah * bh
    a.fmul(30, 30, 27)                 # w30 = ah * bl
    a.fmul(31, 26, 31)                 # w31 = al * bh
    a.fmul(26, 26, 27)                 # w26 = al * bl
    a.fld64_cms(27, R_T1)              # w27 = c' (OFF_FMA_SCRATCH+16; hides w28 latency!)
    a.fsub(28, 28, 29)                 # w28 = ah*bh - p
    # Interleaved Dekker sum + Knuth TwoSum(p, c') -> exact a'*b + c' = w30(s) + w27(t) + w26(e)!
    a.fadd(28, 28, 30)                 # w28 = (ah*bh - p) + ah*bl
    a.fadd(30, 29, 27)                 # w30 = s = p + c'
    a.fadd(28, 28, 31)                 # w28 = ((ah*bh - p) + ah*bl) + al*bh
    a.fsub(31, 30, 29)                 # w31 = v = s - p
    a.fadd(26, 28, 26)                 # w26 = e = (((ah*bh - p) + ah*bl) + al*bh) + al*bl
    a.fsub(28, 30, 31)                 # w28 = s - v
    a.fsub(27, 27, 31)                 # w27 = c' - v
    a.fsub(29, 29, 28)                 # w29 = p - (s - v)
    a.fadd(27, 29, 27)                 # w27 = t = (p - (s - v)) + (c' - v)

    # Lower bracket in PC=3 RDN (0x077F): w28 = e_dn, (R_M2, R_M3) = r_dn
    a.movl(R_M4, 0x077F)
    a.call("fpu_hw_set_fpcr")
    a.fadd(31, 27, 26)                 # u_dn = RD_64(t + e)
    a.fadd(28, 30, 31)                 # e_dn = RD_64(s + u_dn)
    a.fe2d(31, 28)
    a.call("fpu_hw_fst64_w31")
    a.mov(R_M2, R_A0)                  # r_dn_lo
    a.mov(R_M3, R_A1)                  # r_dn_hi

    # Upper bracket in PC=3 RUP (0x0B7F): w29 = e_up, (R_A0, R_A1) = r_up
    a.movl(R_M4, 0x0B7F)
    a.call("fpu_hw_set_fpcr")
    a.fadd(31, 27, 26)                 # u_up = RU_64(t + e)
    a.fadd(29, 30, 31)                 # e_up = RU_64(s + u_up)
    a.fe2d(31, 29)
    a.call("fpu_hw_fst64_w31")         # (R_A0, R_A1) = (r_up_lo, r_up_hi)

    # Exact cancellation (a!=0 && b!=0): |r_dn|==0 && |r_up|==0 -> RDN ? -0.0 : +0.0, 0 flags!
    a.or_(R_TMP, R_A0, R_M2)
    a.or_(R_TMP2, R_A1, R_M3)
    a.andl(R_TMP2, R_TMP2, 0x7FFFFFFF)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_fma64_chk_eq")
    a.mov(R_A0, 63)
    a.mov(R_A1, 63)
    a.cmpi(R_IMM, 2)
    a.br_cc(CC_NE, "fpu_ret_lr")
    a.movl(R_A1, 0x80000000)
    a.br("fpu_ret_lr")

    # Exact finite non-zero: r_dn == r_up -> return directly with 0 flags (never read stale FPSR!)
    a.label("fpu_fma64_chk_eq")
    a.cmp(R_A0, R_M2)
    a.br_cc(CC_NE, "fpu_fma64_inex")
    a.cmp(R_A1, R_M3)
    a.br_cc(CC_E, "fpu_ret_lr")

    a.label("fpu_fma64_inex")
    a.call("fpu_hw_exact_bracket64")
    a.br("fpu_ret_lr")

    a.label("fpu_fma64_ab_zero")
    a.andl(R_TMP, R_M3, 0x7FFFFFFF)
    a.or_(R_TMP, R_TMP, R_M2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_fma64_ret_c")
    a.xor(R_TMP, R_A1, R_A3)
    a.andl(R_TMP, R_TMP, 0x80000000)   # p_sign
    a.andl(R_TMP2, R_M3, 0x80000000)   # c_sign
    a.mov(R_A0, 63)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_NE, "fpu_fma64_z_diff")
    a.mov(R_A1, R_TMP)
    a.br("fpu_ret_lr")
    a.label("fpu_fma64_z_diff")
    a.mov(R_A1, 63)
    a.cmpi(R_IMM, 2)                   # RM_RDN -> -0.0, all others -> +0.0
    a.br_cc(CC_NE, "fpu_ret_lr")
    a.movl(R_A1, 0x80000000)
    a.br("fpu_ret_lr")
    a.label("fpu_fma64_ret_c")
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.br("fpu_ret_lr")

    a.label("fpu_fma64_special")
    a.call("fpu_hw_clear_fpsr")
    a.movl(R_M4, 0x037F)
    a.call("fpu_hw_set_fpcr")
    a.addl(R_M0, R_STATE, OFF_FMA_SCRATCH)
    a.addi(R_M4, R_M0, 8)
    a.addi(R_T1, R_M0, 16)
    a.fld64_cms(26, R_M0)              # a'
    a.fld64_cms(27, R_M4)              # b
    a.fld64_cms(28, R_T1)              # c'
    a.fmul(29, 26, 27, update_sr=True)
    a.fadd(30, 29, 28, update_sr=True)
    a.fe2d(31, 30)                     # NO update_sr (harvest IE only!)
    a.call("fpu_hw_fst64_w31")
    a.call("fpu_hw_canon_f64")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH + 12)
    a.fstsr16_cms(R_M0)
    a.ld32_cms(R_M0, R_M0)
    a.testi(R_M0, 0x01)                # IE -> NV ONLY
    a.br_cc(CC_E, "fpu_ret_lr")
    a.addi(R_TMP, 63, FFLAGS_NV)
    a.call("fpu_raise_flags")
    a.br("fpu_ret_lr")

    # -------------------------------------------------------------------------
    # fpu_hw_exact_fma32 (non-leaf, 100% IEEE-754 single-rounded binary32 FMA):
    #   Inputs: OFF_FMA_SCRATCH +0/+8/+16 = raw 64-bit f-regs (a, b, c),
    #           R_T0 = op (0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD), R_IMM = rm (0..4).
    #   Outputs: R_A0 = exact f32, R_A1 = 0xFFFFFFFF (NaN-boxed); raises exact fflags.
    #   Preserves: R_INSN, R_ILEN, R_RD, R_RS1, R_RS2, R_IMM, R_T3..R_T7, w0..w25!
    # -------------------------------------------------------------------------
    a.label("fpu_hw_exact_fma32")
    a.push_lr(R_LR_SAVE)
    a.addl(R_M0, R_STATE, OFF_FMA_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.addi(R_M4, R_M0, 8)
    a.ld32_cms(R_A0, R_M0)             # a_lo
    a.ld32_cms(R_A1, R_M1)             # a_hi
    a.addi(R_M5, R_M0, 12)
    a.ld32_cms(R_A2, R_M4)             # b_lo
    a.ld32_cms(R_A3, R_M5)             # b_hi
    a.addi(R_T1, R_M0, 16)
    a.addi(R_T2, R_M0, 20)
    a.ld32_cms(R_M2, R_T1)             # c_lo
    a.ld32_cms(R_M3, R_T2)             # c_hi

    # NaN-box sanitize each operand (unboxed -> canonical qNaN, no NV)
    a.cmpl(R_A1, MASK32)
    a.br_cc(CC_E, "fpu_fma32_a_ok")
    a.movl(R_A0, F32_QNAN)
    a.label("fpu_fma32_a_ok")
    a.cmpl(R_A3, MASK32)
    a.br_cc(CC_E, "fpu_fma32_b_ok")
    a.movl(R_A2, F32_QNAN)
    a.label("fpu_fma32_b_ok")
    a.cmpl(R_M3, MASK32)
    a.br_cc(CC_E, "fpu_fma32_c_ok")
    a.movl(R_M2, F32_QNAN)
    a.label("fpu_fma32_c_ok")

    # Apply op sign flips: bit 1 negates a, bit 0 negates c
    a.movl(R_TMP, 0x80000000)
    a.testi(R_T0, 2)
    a.br_cc(CC_E, "fpu_fma32_no_nega")
    a.xor(R_A0, R_A0, R_TMP)
    a.label("fpu_fma32_no_nega")
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_fma32_no_negc")
    a.xor(R_M2, R_M2, R_TMP)
    a.label("fpu_fma32_no_negc")

    # Store sanitized 32-bit (a', b, c') at OFF_FMA_SCRATCH +0/+4/+8
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A2)
    a.st32_cms(R_M4, R_M2)

    # 1. Inf/NaN special case (any exp == 0xFF)
    a.movl(R_TMP2, 0x7F800000)
    a.and_(R_TMP, R_A0, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "fpu_fma32_special")
    a.and_(R_TMP, R_A2, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "fpu_fma32_special")
    a.and_(R_TMP, R_M2, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "fpu_fma32_special")

    # 2. Finite a == 0 || b == 0 -> exact signed zero + c (no fflags)
    a.andl(R_TMP, R_A0, 0x7FFFFFFF)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_fma32_ab_zero")
    a.andl(R_TMP, R_A2, 0x7FFFFFFF)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_fma32_ab_zero")

    # 3. Finite non-zero a, b: 24x24 = 48-bit product is 100% EXACT in a single PC=3 fmul!
    #    Boldo-Melquiond Round-to-Odd: bracket a'*b+c' as [d_dn, d_up] in binary64 (always normal,
    #    since |a'*b+c'| in [2^-298, 2^257] << [2^-1022, 2^1024]), pick the odd f64 (or equal),
    #    then `fpu_f64_to_f32` produces 100% bit-exact f32 + exact OF/UF/NX for ALL 5 RMs!
    a.movl(R_M4, 0x077F)               # PC=3, RDN
    a.call("fpu_hw_set_fpcr")
    a.addi(R_M4, R_M0, 8)
    a.fld32_cms(26, R_M0)              # w26 = a'
    a.fld32_cms(27, R_M1)              # w27 = b
    a.fld32_cms(28, R_M4)              # w28 = c'
    a.fmul(29, 26, 27)                 # w29 = a' * b EXACT (48-bit <= 64-bit!)
    a.fadd(30, 29, 28)                 # w30 = e_dn = RD_64(a'*b + c')
    a.fe2d(31, 30)
    a.call("fpu_hw_fst64_w31")
    a.mov(R_M2, R_A0)                  # d_dn_lo
    a.mov(R_M3, R_A1)                  # d_dn_hi

    a.movl(R_M4, 0x0B7F)               # PC=3, RUP
    a.call("fpu_hw_set_fpcr")
    a.fadd(30, 29, 28)                 # w30 = e_up = RU_64(a'*b + c')
    a.fe2d(31, 30)
    a.call("fpu_hw_fst64_w31")         # (R_A0, R_A1) = (d_up_lo, d_up_hi)

    # Exact cancellation (a!=0 && b!=0): |d_dn|==0 && |d_up|==0 -> RDN ? -0.0 : +0.0, 0 flags!
    a.or_(R_TMP, R_A0, R_M2)
    a.or_(R_TMP2, R_A1, R_M3)
    a.andl(R_TMP2, R_TMP2, 0x7FFFFFFF)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_fma32_rto")
    a.mov(R_A0, 63)
    a.cmpi(R_IMM, 2)
    a.br_cc(CC_NE, "fpu_fma32_box_ret")
    a.movl(R_A0, 0x80000000)
    a.br("fpu_fma32_box_ret")

    # Round-to-Odd selection: if d_dn==d_up both are identical; if adjacent, pick the odd one!
    a.label("fpu_fma32_rto")
    a.testi(R_M2, 1)
    a.br_cc(CC_E, "fpu_fma32_do_d2s")
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.label("fpu_fma32_do_d2s")
    a.call("fpu_f64_to_f32")
    a.br("fpu_ret_lr")

    a.label("fpu_fma32_box_ret")
    a.movl(R_A1, MASK32)
    a.br("fpu_ret_lr")

    a.label("fpu_fma32_ab_zero")
    a.andl(R_TMP, R_M2, 0x7FFFFFFF)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_fma32_ret_c")
    a.xor(R_TMP, R_A0, R_A2)
    a.andl(R_TMP, R_TMP, 0x80000000)   # p_sign
    a.andl(R_TMP2, R_M2, 0x80000000)   # c_sign
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_NE, "fpu_fma32_z_diff")
    a.mov(R_A0, R_TMP)
    a.br("fpu_fma32_box_ret")
    a.label("fpu_fma32_z_diff")
    a.mov(R_A0, 63)
    a.cmpi(R_IMM, 2)
    a.br_cc(CC_NE, "fpu_fma32_box_ret")
    a.movl(R_A0, 0x80000000)
    a.br("fpu_fma32_box_ret")
    a.label("fpu_fma32_ret_c")
    a.mov(R_A0, R_M2)
    a.br("fpu_fma32_box_ret")

    a.label("fpu_fma32_special")
    a.call("fpu_hw_clear_fpsr")
    a.movl(R_M4, 0x037F)
    a.call("fpu_hw_set_fpcr")
    a.addl(R_M0, R_STATE, OFF_FMA_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.addi(R_M4, R_M0, 8)
    a.fld32_cms(26, R_M0)              # a'
    a.fld32_cms(27, R_M1)              # b
    a.fld32_cms(28, R_M4)              # c'
    a.fmul(29, 26, 27, update_sr=True)
    a.fadd(30, 29, 28, update_sr=True)
    a.fe2s(30, 30)                     # NO update_sr (harvest IE only!)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.fst32_cms(R_M0, 30)
    a.ld32_cms(R_A0, R_M0)
    a.andl(R_TMP, R_A0, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7F800000)
    a.br_cc(CC_BE, "fpu_fma32_sp_ie")
    a.movl(R_A0, F32_QNAN)
    a.label("fpu_fma32_sp_ie")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH + 12)
    a.fstsr16_cms(R_M0)
    a.ld32_cms(R_M0, R_M0)
    a.testi(R_M0, 0x01)                # IE -> NV ONLY
    a.br_cc(CC_E, "fpu_fma32_box_ret")
    a.addi(R_TMP, 63, FFLAGS_NV)
    a.call("fpu_raise_flags")
    a.br("fpu_fma32_box_ret")

    # -------------------------------------------------------------------------
    # fpu_f32_to_f64 (leaf, native TM5800 HW FPU):
    #   Inputs: R_A0=f32_lo, R_A1=f32_hi (raw 64-bit f-reg; checks NaN-boxing!)
    #   Outputs: R_A0=d_lo, R_A1=d_hi (signals NV on boxed f32 sNaN; unboxed -> qNaN, no NV)
    #   Preserves: R_T0..R_T8, R_A2, R_A3, R_RS1, R_RS2, R_IMM
    # -------------------------------------------------------------------------
    a.label("fpu_f32_to_f64")
    a.cmpl(R_A1, MASK32)
    a.br_cc(CC_NE, "fpu_s2d_qnan")
    # Check boxed f32 sNaN: exp==0xFF && bit22==0 && frac!=0 -> raise NV!
    a.andl(R_TMP, R_A0, 0x7FC00000)
    a.cmpl(R_TMP, 0x7F800000)
    a.br_cc(CC_NE, "fpu_s2d_hw")
    a.andl(R_TMP, R_A0, 0x003FFFFF)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_s2d_hw")
    a.ld_state(R_TMP2, OFF_FCSR)
    a.ori(R_TMP2, R_TMP2, FFLAGS_NV)
    a.st_state(OFF_FCSR, R_TMP2)
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)
    a.br("fpu_s2d_qnan")
    a.label("fpu_s2d_hw")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.st32_cms(R_M0, R_A0)
    a.fld32_cms(30, R_M0)
    a.br("fpu_hw_store_w30_d")

    a.label("fpu_s2d_qnan")
    a.movl(R_A1, F64_QNAN_HI)
    a.mov(R_A0, 63)
    a.ret()

    # -------------------------------------------------------------------------
    # Native TM5800 Hardware IEEE-754 FPU Helpers (w30/w31 scratch ONLY!)
    # -------------------------------------------------------------------------

    # fpu_hw_set_rm_fpcr (leaf): R_IMM = rm (0..3), R_M4 = (pc_bits | 0x007F)
    a.label("fpu_hw_set_rm_fpcr")
    a.cmpi(R_IMM, 0)
    a.br_cc(CC_E, "fpu_hw_set_fpcr")
    a.cmpi(R_IMM, 1)
    a.br_cc(CC_NE, "fpu_hw_rc_23")
    a.orl(R_M4, R_M4, 0x0C00)          # RTZ -> x87 RC=3
    a.br("fpu_hw_set_fpcr")
    a.label("fpu_hw_rc_23")
    a.cmpi(R_IMM, 2)
    a.br_cc(CC_NE, "fpu_hw_rc_3")
    a.orl(R_M4, R_M4, 0x0400)          # RDN -> x87 RC=1
    a.br("fpu_hw_set_fpcr")
    a.label("fpu_hw_rc_3")
    a.orl(R_M4, R_M4, 0x0800)          # RUP -> x87 RC=2

    # fpu_hw_set_fpcr (leaf): load R_M4 into TM5800 FPCR if changed
    a.label("fpu_hw_set_fpcr")
    a.ld_state(R_TMP, OFF_HW_FPCR)
    a.cmp(R_TMP, R_M4)
    a.br_cc(CC_E, "fpu_hw_fpcr_done")
    a.st_state(OFF_HW_FPCR, R_M4)
    a.addl(R_TMP2, R_STATE, OFF_HW_FPCR)
    a.fldcr_cms(R_TMP2)
    a.label("fpu_hw_fpcr_done")
    a.ret()

    # fpu_hw_ld_w30 (leaf): load RV32 f[R_T2] into w30 (f64 if R_T0&1 else boxed f32)
    a.label("fpu_hw_ld_w30")
    a.shladd(R_M0, R_T2, R_STATE, 3)
    a.addl(R_M0, R_M0, OFF_F_BASE)
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_hw_ld30_s")
    a.fld64_cms(30, R_M0)
    a.ret()
    a.label("fpu_hw_ld30_s")
    a.addi(R_TMP, R_M0, 4)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmpl(R_TMP2, MASK32)
    a.br_cc(CC_NE, "fpu_hw_ld30_unbox")
    a.fld32_cms(30, R_M0)
    a.ret()
    a.label("fpu_hw_ld30_unbox")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.movl(R_TMP, F32_QNAN)
    a.st32_cms(R_M0, R_TMP)
    a.fld32_cms(30, R_M0)
    a.ret()

    # fpu_hw_ld_w31 (leaf): load RV32 f[R_T3] into w31 (f64 if R_T0&1 else boxed f32)
    a.label("fpu_hw_ld_w31")
    a.shladd(R_M0, R_T3, R_STATE, 3)
    a.addl(R_M0, R_M0, OFF_F_BASE)
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_hw_ld31_s")
    a.fld64_cms(31, R_M0)
    a.ret()
    a.label("fpu_hw_ld31_s")
    a.addi(R_TMP, R_M0, 4)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmpl(R_TMP2, MASK32)
    a.br_cc(CC_NE, "fpu_hw_ld31_unbox")
    a.fld32_cms(31, R_M0)
    a.ret()
    a.label("fpu_hw_ld31_unbox")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.movl(R_TMP, F32_QNAN)
    a.st32_cms(R_M0, R_TMP)
    a.fld32_cms(31, R_M0)
    a.ret()

    # fpu_hw_store_w30_d_sr (non-leaf): FE2D|4 w30 -> (R_A0, R_A1) + harvest FPSR!
    a.label("fpu_hw_store_w30_d_sr")
    a.push_lr(R_LR_SAVE)
    a.call("fpu_hw_store_w30_d")
    a.mov(R_TMP, 63)
    a.testl(R_A1, 0x7FF00000)
    a.br_cc(CC_NE, "fpu_hw_sr_go")
    a.addi(R_TMP, 63, 1)
    a.label("fpu_hw_sr_go")
    a.call("fpu_hw_harvest_fpsr")
    a.br("fpu_ret_lr")

    # fpu_hw_store_w30_s_sr (non-leaf): FE2S|4 w30 -> (R_A0, 0xFFFFFFFF) + harvest FPSR!
    a.label("fpu_hw_store_w30_s_sr")
    a.push_lr(R_LR_SAVE)
    a.call("fpu_hw_store_w30_s")
    a.mov(R_TMP, 63)
    a.testl(R_A0, 0x7F800000)
    a.br_cc(CC_NE, "fpu_hw_sr_go")
    a.addi(R_TMP, 63, 1)
    a.br("fpu_hw_sr_go")

    # fpu_hw_store_w30_d (leaf): FE2D|4 w30 -> scratch -> (R_A0, R_A1) with RISC-V canonical qNaN
    a.label("fpu_hw_store_w30_d")
    a.fe2d(30, 30, update_sr=True)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.fst64_cms(R_M0, 30)
    a.ld32_cms(R_A0, R_M0)
    a.ld32_cms(R_A1, R_M1)
    a.label("fpu_hw_canon_f64")
    a.andl(R_TMP, R_A1, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_B, "fpu_hw_cf64_ok")
    a.br_cc(CC_A, "fpu_hw_cf64_nan")
    a.cmpi(R_A0, 0)
    a.br_cc(CC_E, "fpu_hw_cf64_ok")
    a.label("fpu_hw_cf64_nan")
    a.movl(R_A1, F64_QNAN_HI)
    a.mov(R_A0, 63)
    a.label("fpu_hw_cf64_ok")
    a.ret()

    # fpu_hw_store_w30_s (leaf): FE2S|4 w30 -> scratch -> (R_A0, R_A1=0xFFFFFFFF) canonical qNaN
    a.label("fpu_hw_store_w30_s")
    a.fe2s(30, 30, update_sr=True)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.fst32_cms(R_M0, 30)
    a.ld32_cms(R_A0, R_M0)
    a.andl(R_TMP, R_A0, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7F800000)
    a.br_cc(CC_BE, "fpu_hw_cf32_ok")
    a.movl(R_A0, F32_QNAN)
    a.label("fpu_hw_cf32_ok")
    a.movl(R_A1, MASK32)
    a.ret()

    # -------------------------------------------------------------------------
    # fpu_f64_to_f32 (non-leaf):
    #   Inputs: R_A0=d_lo, R_A1=d_hi, R_IMM=rm (0..4)
    #   Outputs: R_A0=f32, R_A1=0xFFFFFFFF (NaN-boxed)
    # -------------------------------------------------------------------------
    a.label("fpu_f64_to_f32")
    a.push_lr(R_LR_SAVE)
    a.andl(R_T8, R_A1, 0x80000000)
    a.shri(R_T0, R_A1, 20)
    a.andl(R_T0, R_T0, 0x7FF)
    a.andl(R_M1, R_A1, 0x000FFFFF)
    a.mov(R_M0, R_A0)

    a.cmpl(R_T0, 0x7FF)
    a.br_cc(CC_NE, "fpu_d2s_fin")
    a.or_(R_TMP, R_M1, R_M0)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_d2s_qnan")
    a.orl(R_A0, R_T8, 0x7F800000)
    a.br("fpu_d2s_ret")

    a.label("fpu_d2s_qnan")
    a.testl(R_M1, 0x00080000)
    a.br_cc(CC_NE, "fpu_d2s_qnan_ret")
    a.addi(R_TMP, 63, FFLAGS_NV)
    a.call("fpu_raise_flags")
    a.label("fpu_d2s_qnan_ret")
    a.movl(R_A0, F32_QNAN)
    a.br("fpu_d2s_ret")

    a.label("fpu_d2s_fin")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "fpu_d2s_norm")
    a.or_(R_TMP, R_M1, R_M0)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_d2s_tiny")
    a.mov(R_A0, R_T8)
    a.br("fpu_d2s_ret")

    a.label("fpu_d2s_tiny")
    a.addi(R_TMP, 63, FFLAGS_UF | FFLAGS_NX)
    a.call("fpu_raise_flags")
    a.mov(R_M0, 63)
    a.mov(R_M4, 63)
    a.addi(R_M5, 63, 1)
    a.call("fpu_should_round_up")
    a.or_(R_A0, R_T8, R_TMP)
    a.br("fpu_d2s_ret")

    a.label("fpu_d2s_norm")
    a.addl(R_T0, R_T0, (-896) & MASK32)
    a.cmpl(R_T0, 255)
    a.br_cc(CC_GE, "fpu_d2s_ovf")
    a.shli(R_M3, R_M0, 5)
    a.shli(R_M1, R_M1, 5)
    a.shri(R_TMP, R_M0, 27)
    a.or_(R_M0, R_M1, R_TMP)
    a.orl(R_M0, R_M0, 0x02000000)

    a.cmpi(R_T0, 0)
    a.br_cc(CC_G, "fpu_d2s_round")
    a.addi(R_M2, 63, 1)
    a.sub(R_M2, R_M2, R_T0)
    a.mov(R_T0, 63)
    a.cmpi(R_M2, 26)
    a.br_cc(CC_B, "fpu_d2s_sub_sh")
    a.or_(R_M3, R_M3, R_M0)
    a.mov(R_M0, 63)
    a.br("fpu_d2s_round")
    a.label("fpu_d2s_sub_sh")
    a.addi(R_M4, 63, 32)
    a.sub(R_M4, R_M4, R_M2)
    a.sll(R_M5, R_M0, R_M4)
    a.or_(R_M3, R_M3, R_M5)
    a.srl(R_M0, R_M0, R_M2)

    a.label("fpu_d2s_round")
    a.shri(R_M4, R_M0, 1)
    a.andi(R_M4, R_M4, 1)
    a.andi(R_M5, R_M0, 1)
    a.or_(R_M5, R_M5, R_M3)
    a.shri(R_M0, R_M0, 2)
    a.call("fpu_should_round_up")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_d2s_pack")
    a.addi(R_M0, R_M0, 1)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_E, "fpu_d2s_pack")
    a.testl(R_M0, 0x01000000)
    a.br_cc(CC_E, "fpu_d2s_pack")
    a.shri(R_M0, R_M0, 1)
    a.addi(R_T0, R_T0, 1)
    a.cmpl(R_T0, 255)
    a.br_cc(CC_GE, "fpu_d2s_ovf")

    a.label("fpu_d2s_pack")
    a.or_(R_TMP, R_M4, R_M5)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_d2s_flags_done")
    a.addi(R_TMP, 63, FFLAGS_NX)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "fpu_d2s_raise")
    a.testl(R_M0, 0x00800000)
    a.br_cc(CC_NE, "fpu_d2s_raise")
    a.addi(R_TMP, 63, FFLAGS_UF | FFLAGS_NX)
    a.label("fpu_d2s_raise")
    a.call("fpu_raise_flags")
    a.label("fpu_d2s_flags_done")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "fpu_d2s_pack_norm")
    a.or_(R_A0, R_T8, R_M0)
    a.br("fpu_d2s_ret")
    a.label("fpu_d2s_pack_norm")
    a.andl(R_M0, R_M0, 0x007FFFFF)
    a.shli(R_TMP, R_T0, 23)
    a.or_(R_A0, R_M0, R_TMP)
    a.or_(R_A0, R_A0, R_T8)
    a.br("fpu_d2s_ret")

    a.label("fpu_d2s_ovf")
    a.addi(R_TMP, 63, FFLAGS_OF | FFLAGS_NX)
    a.call("fpu_raise_flags")
    a.call("fpu_ovf_is_inf")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "fpu_d2s_maxfin")
    a.orl(R_A0, R_T8, 0x7F800000)
    a.br("fpu_d2s_ret")
    a.label("fpu_d2s_maxfin")
    a.orl(R_A0, R_T8, 0x7F7FFFFF)

    a.label("fpu_d2s_ret")
    a.movl(R_A1, MASK32)
    a.br("fpu_ret_lr")

    # -------------------------------------------------------------------------
    # fpu_hw_f64_to_int32 (non-leaf, native TM5800 HW FPU for ALL 5 rms!):
    #   Inputs: R_A0:R_A1=f64, R_IMM=rm (0..4), R_T2=is_unsigned (0=.W, 1=.WU)
    #   Output: R_T1 = 32-bit int with RISC-V saturation on NaN/±Inf/OOR
    # -------------------------------------------------------------------------
    a.label("fpu_hw_f64_to_int32")
    a.push_lr(R_LR_SAVE)
    a.andl(R_T8, R_A1, 0x80000000)     # sign
    a.shri(R_T0, R_A1, 20)
    a.andl(R_T0, R_T0, 0x7FF)          # biased exp
    a.andl(R_M1, R_A1, 0x000FFFFF)

    # NaN -> saturate positive (0x7FFFFFFF signed, 0xFFFFFFFF unsigned)
    a.cmpl(R_T0, 0x7FF)
    a.br_cc(CC_NE, "fpu_d2i_chk_oor")
    a.or_(R_TMP, R_M1, R_A0)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_d2i_sat_pos")
    a.br("fpu_d2i_oor")

    # |x| >= 2^33 (biased exp >= 1056) -> guaranteed out of 32-bit range!
    a.label("fpu_d2i_chk_oor")
    a.cmpl(R_T0, 1056)
    a.br_cc(CC_AE, "fpu_d2i_oor")

    # Write f64 to OFF_FP_SCRATCH and load into w30
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)
    a.fld64_cms(30, R_M0)

    a.cmpi(R_IMM, 4)
    a.br_cc(CC_E, "fpu_d2i_rmm")
    # Hardware FE2X (exact IEEE rounding per FPCR RC, 64-bit signed int)
    a.movl(R_M4, 0x037F)
    a.call("fpu_hw_set_rm_fpcr")
    a.fe2x(30, 30)
    a.br("fpu_d2i_read64")

    # Exact hardware RMM for |x| < 2^33: FTNC64(x + copysign(0.5, x)) in 64-bit extended!
    a.label("fpu_d2i_rmm")
    a.movl(R_M4, 0x037F)
    a.call("fpu_hw_set_fpcr")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH + 8)
    a.addi(R_M1, R_M0, 4)
    a.orl(R_TMP, R_T8, 0x3FE00000)     # ±0.5 high word
    a.st32_cms(R_M0, 63)
    a.st32_cms(R_M1, R_TMP)
    a.fld64_cms(31, R_M0)
    a.fadd(30, 30, 31)
    a.ftnc64(30, 30)

    a.label("fpu_d2i_read64")
    # Store 64-bit int result at OFF_FP_SCRATCH + 8 (preserving original f64 at +0 for exact NX check!)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH + 8)
    a.fist64_cms(R_M0, 30)
    a.addi(R_M1, R_M0, 4)
    a.ld32_cms(R_T1, R_M0)             # lo
    a.ld32_cms(R_T4, R_M1)             # hi (signed)

    # Clamp 64-bit signed (R_T1, R_T4) to signed/unsigned 32-bit with RISC-V saturation
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "fpu_d2i_clamp_u")
    a.srai(R_TMP, R_T1, 31)
    a.cmp(R_T4, R_TMP)
    a.br_cc(CC_E, "fpu_d2i_inrange")
    a.cmpi(R_T4, 0)
    a.br_cc(CC_L, "fpu_d2i_sat_neg")
    a.br("fpu_d2i_sat_pos")

    a.label("fpu_d2i_clamp_u")
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "fpu_d2i_inrange")
    a.br_cc(CC_L, "fpu_d2i_sat_neg")
    a.br("fpu_d2i_sat_pos")

    # In-range: exact iff fx2e(int64_res) == original f64 (at OFF_FP_SCRATCH+0); else raise NX!
    a.label("fpu_d2i_inrange")
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.fld64_cms(30, R_M0)
    a.addi(R_M1, R_M0, 8)
    a.fild64_cms(31, R_M1)
    a.fx2e(31, 31)
    a.fcom(30, 31)
    a.fbr_cc(CC_E, "fpu_ret_lr")
    a.addi(R_TMP, 63, FFLAGS_NX)
    a.call("fpu_raise_flags")
    a.br("fpu_ret_lr")

    a.label("fpu_d2i_oor")
    a.cmpi(R_T8, 0)
    a.br_cc(CC_NE, "fpu_d2i_sat_neg")

    a.label("fpu_d2i_sat_pos")
    a.addi(R_TMP, 63, FFLAGS_NV)
    a.call("fpu_raise_flags")
    a.movl(R_T1, 0x7FFFFFFF)
    a.cmpi(R_T2, 0)
    a.br_cc(CC_E, "fpu_ret_lr")
    a.movl(R_T1, MASK32)
    a.br("fpu_ret_lr")

    a.label("fpu_d2i_sat_neg")
    a.addi(R_TMP, 63, FFLAGS_NV)
    a.call("fpu_raise_flags")
    a.mov(R_T1, 63)
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "fpu_ret_lr")
    a.movl(R_T1, 0x80000000)
    a.br("fpu_ret_lr")

    # -------------------------------------------------------------------------
    # fpu_classify (tail-branches to wb_retire):
    #   R_T4=sign(0/1), R_T5=exp, R_T6=exp_max (0xFF or 0x7FF),
    #   R_T7=frac_nz(0/nz), R_T8=qbit(0/nz)
    # -------------------------------------------------------------------------
    a.label("fpu_classify")
    a.cmp(R_T5, R_T6)
    a.br_cc(CC_NE, "fpu_cls_fin")
    a.cmpi(R_T7, 0)
    a.br_cc(CC_E, "fpu_cls_inf")
    a.movl(R_T1, 0x100)
    a.cmpi(R_T8, 0)
    a.br_cc(CC_E, "wb_retire")
    a.movl(R_T1, 0x200)
    a.br("wb_retire")
    a.label("fpu_cls_inf")
    a.movl(R_T1, 0x080)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "wb_retire")
    a.addi(R_T1, 63, 0x001)
    a.br("wb_retire")

    a.label("fpu_cls_fin")
    a.cmpi(R_T5, 0)
    a.br_cc(CC_NE, "fpu_cls_norm")
    a.cmpi(R_T7, 0)
    a.br_cc(CC_E, "fpu_cls_zero")
    a.addi(R_T1, 63, 0x020)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "wb_retire")
    a.addi(R_T1, 63, 0x004)
    a.br("wb_retire")
    a.label("fpu_cls_zero")
    a.addi(R_T1, 63, 0x010)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "wb_retire")
    a.addi(R_T1, 63, 0x008)
    a.br("wb_retire")
    a.label("fpu_cls_norm")
    a.addi(R_T1, 63, 0x040)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "wb_retire")
    a.addi(R_T1, 63, 0x002)
    a.br("wb_retire")


def _emit_exec_op_fp(a: RV32Asm) -> None:
    """Emit `exec_op_fp` (opcode 0x53) using native TM5800 hardware IEEE-754 FPU."""
    a.label("exec_op_fp")
    # Trap illegal_insn (cause=2) if sstatus.FS == 0 (Off) for Linux lazy FPU switching!
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.shri(R_T0, R_INSN, 25)           # funct7 (bits 31:25)
    a.shri(R_T1, R_INSN, 12)
    a.andi(R_T1, R_T1, 7)              # rm / funct3
    a.shri(R_RD, R_INSN, 7)
    a.andi(R_RD, R_RD, 31)             # rd
    a.shri(R_T2, R_INSN, 15)
    a.andi(R_T2, R_T2, 31)             # rs1 idx
    a.shri(R_T3, R_INSN, 20)
    a.andi(R_T3, R_T3, 31)             # rs2 idx

    # 1. Binary arithmetic: FADD/FSUB/FMUL/FDIV (.S and .D) -> Native TM5800 HW FPU!
    a.andl(R_TMP, R_T0, 0xF2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_not_binarith")
    a.call("fpu_resolve_rm")
    a.cmpi(R_IMM, 4)                   # RM_RMM (4) not in x87 FPCR -> exact soft fallback
    a.br_cc(CC_E, "fpu_bin_soft")

    # Configure FPCR: PC=2 (53-bit double) for .D, PC=0 (24-bit single) for .S
    a.movl(R_M4, 0x027F)
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "fpu_bin_hw_pc_ok")
    a.movl(R_M4, 0x007F)
    a.label("fpu_bin_hw_pc_ok")
    a.call("fpu_hw_clear_fpsr")
    a.call("fpu_hw_set_rm_fpcr")
    a.call("fpu_hw_ld_w30")
    a.call("fpu_hw_ld_w31")

    a.shri(R_TMP, R_T0, 2)             # 0=ADD, 1=SUB, 2=MUL, 3=DIV
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_hw_bin_not_add")
    a.fadd(30, 30, 31, update_sr=True)
    a.br("fpu_hw_bin_pack")
    a.label("fpu_hw_bin_not_add")
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_NE, "fpu_hw_bin_not_sub")
    a.fsub(30, 30, 31, update_sr=True)
    a.br("fpu_hw_bin_pack")
    a.label("fpu_hw_bin_not_sub")
    a.cmpi(R_TMP, 2)
    a.br_cc(CC_NE, "fpu_hw_bin_div")
    a.fmul(30, 30, 31, update_sr=True)
    a.br("fpu_hw_bin_pack")
    a.label("fpu_hw_bin_div")
    a.fdiv(30, 30, 31, update_sr=True)

    a.label("fpu_hw_bin_pack")
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_hw_bin_pack_s")
    a.call("fpu_hw_store_w30_d")
    # Guard ultra-rare x87 subnormal double-rounding on FMUL.D/FDIV.D (before harvesting FPSR!)
    a.cmpi(R_T0, 8)
    a.br_cc(CC_B, "fpu_hw_bin_harv_d")
    a.andl(R_TMP, R_A1, 0x7FF00000)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_hw_bin_harv_d")
    a.andl(R_TMP, R_A1, 0x000FFFFF)
    a.or_(R_TMP, R_TMP, R_A0)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_bin_soft")
    a.label("fpu_hw_bin_harv_d")
    a.mov(R_TMP, 63)
    a.testl(R_A1, 0x7FF00000)
    a.br_cc(CC_NE, "fpu_hw_bin_harv_go")
    a.addi(R_TMP, 63, 1)
    a.label("fpu_hw_bin_harv_go")
    a.call("fpu_hw_harvest_fpsr")
    a.br("fpu_store_retire")

    a.label("fpu_hw_bin_pack_s")
    a.call("fpu_hw_store_w30_s")
    a.cmpi(R_T0, 8)
    a.br_cc(CC_B, "fpu_hw_bin_harv_s")
    a.andl(R_TMP, R_A0, 0x7F800000)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_hw_bin_harv_s")
    a.andl(R_TMP, R_A0, 0x007FFFFF)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "fpu_bin_soft")
    a.label("fpu_hw_bin_harv_s")
    a.mov(R_TMP, 63)
    a.testl(R_A0, 0x7F800000)
    a.br_cc(CC_NE, "fpu_hw_bin_harv_go")
    a.addi(R_TMP, 63, 1)
    a.br("fpu_hw_bin_harv_go")

    # Exact HW-bracket fallback (ONLY for RM_RMM=4 or subnormal mul/div double-round)
    a.label("fpu_bin_soft")
    a.call("fpu_ld_ab_fmt")
    a.shri(R_T7, R_T0, 2)              # 0=ADD, 1=SUB, 2=MUL, 3=DIV
    a.call("fpu_hw_exact_binop64")

    a.label("fpu_bin_store")
    a.testl(R_INSN, 0x02000000)        # bit 25: 0=.S, 1=.D
    a.br_cc(CC_NE, "fpu_store_retire")
    a.call("fpu_f64_to_f32")
    a.label("fpu_store_retire")
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)  # mark sstatus.FS = Dirty!
    a.st_freg(R_RD, R_A0, R_A1)
    a.br("retire")

    # 2. FSQRT.S (0x2C) / FSQRT.D (0x2D) -> 100% Native TM5800 HW FSQRT (all 5 rms!)
    a.label("fpu_not_binarith")
    a.cmpi(R_T0, 0x2C)
    a.br_cc(CC_E, "fpu_is_sqrt")
    a.cmpi(R_T0, 0x2D)
    a.br_cc(CC_NE, "fpu_not_sqrt")
    a.label("fpu_is_sqrt")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.call("fpu_resolve_rm")
    # IEEE-754 theorem: sqrt of f32/f64 can never land on an exact midpoint -> RMM == RNE
    a.cmpi(R_IMM, 4)
    a.br_cc(CC_NE, "fpu_sqrt_rm_ok")
    a.mov(R_IMM, 63)
    a.label("fpu_sqrt_rm_ok")
    a.movl(R_M4, 0x027F)
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "fpu_sqrt_pc_ok")
    a.movl(R_M4, 0x007F)
    a.label("fpu_sqrt_pc_ok")
    a.call("fpu_hw_clear_fpsr")
    a.call("fpu_hw_set_rm_fpcr")
    a.call("fpu_hw_ld_w30")
    a.fsqrt(30, 30, update_sr=True)
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_sqrt_store_s")
    a.call("fpu_hw_store_w30_d_sr")
    a.br("fpu_store_retire")
    a.label("fpu_sqrt_store_s")
    a.call("fpu_hw_store_w30_s_sr")
    a.br("fpu_store_retire")

    # 3. FSGNJ/N/X (.S=0x10, .D=0x11; shared sign computation)
    a.label("fpu_not_sqrt")
    a.cmpi(R_T0, 0x10)
    a.br_cc(CC_E, "fpu_is_sgnj")
    a.cmpi(R_T0, 0x11)
    a.br_cc(CC_NE, "fpu_not_sgnj")
    a.label("fpu_is_sgnj")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_AE, "illegal_insn")
    a.call("fpu_ld_ab")
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "fpu_sgnj_d")
    a.cmpl(R_A1, MASK32)
    a.br_cc(CC_E, "fpu_sgnjs_a_ok")
    a.movl(R_A0, F32_QNAN)
    a.label("fpu_sgnjs_a_ok")
    a.cmpl(R_A3, MASK32)
    a.br_cc(CC_E, "fpu_sgnjs_b_ok")
    a.movl(R_A2, F32_QNAN)
    a.label("fpu_sgnjs_b_ok")
    a.mov(R_M0, R_A0)                  # word holding a's sign
    a.mov(R_M1, R_A2)                  # word holding b's sign
    a.br("fpu_sgnj_calc")
    a.label("fpu_sgnj_d")
    a.mov(R_M0, R_A1)
    a.mov(R_M1, R_A3)

    a.label("fpu_sgnj_calc")
    a.andl(R_T8, R_M1, 0x80000000)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "fpu_sgnj_apply")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "fpu_sgnj_xor")
    a.movl(R_TMP, 0x80000000)
    a.xor(R_T8, R_T8, R_TMP)
    a.br("fpu_sgnj_apply")
    a.label("fpu_sgnj_xor")
    a.andl(R_TMP, R_M0, 0x80000000)
    a.xor(R_T8, R_T8, R_TMP)
    a.label("fpu_sgnj_apply")
    a.andl(R_M0, R_M0, 0x7FFFFFFF)
    a.or_(R_M0, R_M0, R_T8)
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "fpu_sgnj_wd")
    a.mov(R_A0, R_M0)
    a.movl(R_A1, MASK32)
    a.br("fpu_store_retire")
    a.label("fpu_sgnj_wd")
    a.mov(R_A1, R_M0)
    a.br("fpu_store_retire")

    # 4. FMIN/FMAX (.S=0x14, .D=0x15; unified via f64 lossless widen/narrow)
    a.label("fpu_not_sgnj")
    a.cmpi(R_T0, 0x15)
    a.br_cc(CC_E, "fpu_minmax")
    a.cmpi(R_T0, 0x14)
    a.br_cc(CC_NE, "fpu_not_minmax")
    a.label("fpu_minmax")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_AE, "illegal_insn")
    a.mov(R_IMM, 63)
    a.call("fpu_ld_ab_fmt")
    a.call("fpu_cmp64_info")
    # Signal NV if either operand is sNaN (bit 1 of R_T4/R_T5)
    a.or_(R_TMP, R_T4, R_T5)
    a.testi(R_TMP, 2)
    a.br_cc(CC_E, "fpu_mm_no_snan")
    a.addi(R_TMP, 63, FFLAGS_NV)
    a.call("fpu_raise_flags")
    a.label("fpu_mm_no_snan")
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "fpu_mm_a_ok")
    a.cmpi(R_T5, 0)
    a.br_cc(CC_E, "fpu_mm_pick_b")
    a.movl(R_A1, F64_QNAN_HI)
    a.mov(R_A0, 63)
    a.br("fpu_bin_store")
    a.label("fpu_mm_a_ok")
    a.cmpi(R_T5, 0)
    a.br_cc(CC_NE, "fpu_bin_store")
    # R_T6: -1 (a<b), 0 (a==b), +1 (a>b). MIN (R_T1==0): pick a if R_T6<0; MAX (1): pick a if R_T6>0
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "fpu_mm_max")
    a.cmpi(R_T6, 0)
    a.br_cc(CC_L, "fpu_bin_store")
    a.br("fpu_mm_pick_b")
    a.label("fpu_mm_max")
    a.cmpi(R_T6, 0)
    a.br_cc(CC_G, "fpu_bin_store")
    a.label("fpu_mm_pick_b")
    a.mov(R_A0, R_A2)
    a.mov(R_A1, R_A3)
    a.br("fpu_bin_store")

    # 5. FCMP: FLE/FLT/FEQ (.S=0x50, .D=0x51) -> Native TM5800 HW FCOM/FUCOM + FBRCC!
    a.label("fpu_not_minmax")
    a.cmpl(R_T0, 0x51)
    a.br_cc(CC_E, "fpu_cmp")
    a.cmpl(R_T0, 0x50)
    a.br_cc(CC_NE, "fpu_not_cmp")
    a.label("fpu_cmp")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_AE, "illegal_insn")
    a.call("fpu_hw_clear_fpsr")
    a.call("fpu_hw_ld_w30")
    a.call("fpu_hw_ld_w31")
    # R_T1: 0=FLE (FCOM|4(b,a)+FBRCC_AE), 1=FLT (FCOM|4(b,a)+FBRCC_A), 2=FEQ (FUCOM|4(a,b)+!NE+!B)
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "fpu_cmp_not_eq")
    a.fucom(30, 31, update_sr=True)
    a.fbr_cc(CC_NE, "fpu_cmp_false")
    a.fbr_cc(CC_B, "fpu_cmp_false")
    a.br("fpu_cmp_true")
    a.label("fpu_cmp_not_eq")
    a.fcom(31, 30, update_sr=True)
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "fpu_cmp_le")
    a.fbr_cc(CC_A, "fpu_cmp_true")
    a.br("fpu_cmp_false")
    a.label("fpu_cmp_le")
    a.fbr_cc(CC_AE, "fpu_cmp_true")
    a.br("fpu_cmp_false")
    a.label("fpu_cmp_true")
    a.addi(R_T1, 63, 1)
    a.br("fpu_cmp_done")
    a.label("fpu_cmp_false")
    a.mov(R_T1, 63)
    a.label("fpu_cmp_done")
    a.mov(R_TMP, 63)                   # allow_uf = 0
    a.call("fpu_hw_harvest_fpsr")
    a.br("wb_retire")

    # 6. FCVT.S.D (0x20, rs2=1) & FCVT.D.S (0x21, rs2=0) -> Native TM5800 HW FPU!
    a.label("fpu_not_cmp")
    a.cmpi(R_T0, 0x20)
    a.br_cc(CC_NE, "fpu_not_cvtsd")
    a.cmpi(R_T3, 1)
    a.br_cc(CC_NE, "illegal_insn")
    a.call("fpu_resolve_rm")
    a.cmpi(R_IMM, 4)
    a.br_cc(CC_E, "fpu_cvtsd_soft")
    a.call("fpu_hw_clear_fpsr")
    a.movl(R_M4, 0x027F)
    a.call("fpu_hw_set_rm_fpcr")
    a.ori(R_T0, R_T0, 1)               # source is f64!
    a.call("fpu_hw_ld_w30")
    a.call("fpu_hw_store_w30_s_sr")
    a.br("fpu_store_retire")
    a.label("fpu_cvtsd_soft")
    a.call("fpu_ld_a")
    a.call("fpu_f64_to_f32")
    a.br("fpu_store_retire")

    a.label("fpu_not_cvtsd")
    a.cmpi(R_T0, 0x21)
    a.br_cc(CC_NE, "fpu_not_cvtds")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.call("fpu_resolve_rm")
    a.call("fpu_ld_a")
    a.call("fpu_f32_to_f64")
    a.br("fpu_store_retire")

    # 7. FCVT.W.S/WU.S (0x60) & FCVT.W.D/WU.D (0x61) -> Native TM5800 HW FPU!
    a.label("fpu_not_cvtds")
    a.cmpl(R_T0, 0x60)
    a.br_cc(CC_E, "fpu_is_cvti")
    a.cmpl(R_T0, 0x61)
    a.br_cc(CC_NE, "fpu_not_cvti")
    a.label("fpu_is_cvti")
    a.cmpi(R_T3, 2)
    a.br_cc(CC_AE, "illegal_insn")
    a.call("fpu_resolve_rm")
    a.call("fpu_ld_a")
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "fpu_cvti_call")
    a.call("fpu_f32_to_f64")
    a.label("fpu_cvti_call")
    a.mov(R_T2, R_T3)
    a.call("fpu_hw_f64_to_int32")
    a.br("wb_retire")

    # 8. FCVT.S.W/S.WU (0x68) & FCVT.D.W/D.WU (0x69) -> Native TM5800 HW FILD + FL2E/FX2E!
    a.label("fpu_not_cvti")
    a.cmpl(R_T0, 0x68)
    a.br_cc(CC_E, "fpu_is_cvtf")
    a.cmpl(R_T0, 0x69)
    a.br_cc(CC_NE, "fpu_not_cvtf")
    a.label("fpu_is_cvtf")
    a.cmpi(R_T3, 2)
    a.br_cc(CC_AE, "illegal_insn")
    a.call("fpu_resolve_rm")
    a.ld_xreg(R_A0, R_T2)
    a.addl(R_M0, R_STATE, OFF_FP_SCRATCH)
    a.st32_cms(R_M0, R_A0)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "fpu_cvtf_wu")
    a.fild32_cms(30, R_M0)
    a.fl2e(30, 30)
    a.br("fpu_cvtf_pack")
    a.label("fpu_cvtf_wu")
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M1, 63)
    a.fild64_cms(30, R_M0)
    a.fx2e(30, 30)
    a.label("fpu_cvtf_pack")
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "fpu_cvtf_to_s")
    a.call("fpu_hw_store_w30_d")
    a.br("fpu_store_retire")
    a.label("fpu_cvtf_to_s")
    a.cmpi(R_IMM, 4)
    a.br_cc(CC_NE, "fpu_cvtf_to_s_hw")
    a.call("fpu_hw_store_w30_d")
    a.call("fpu_f64_to_f32")
    a.br("fpu_store_retire")
    a.label("fpu_cvtf_to_s_hw")
    a.call("fpu_hw_clear_fpsr")
    a.movl(R_M4, 0x007F)
    a.call("fpu_hw_set_rm_fpcr")
    a.call("fpu_hw_store_w30_s_sr")
    a.br("fpu_store_retire")

    # 9. FMV.X.W (0x70, rm=0) & FCLASS.S (0x70, rm=1)
    a.label("fpu_not_cvtf")
    a.cmpl(R_T0, 0x70)
    a.br_cc(CC_NE, "fpu_not_70")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.call("fpu_ld_a")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "fpu_chk_class_s")
    a.mov(R_T1, R_A0)
    a.br("wb_retire")

    a.label("fpu_chk_class_s")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpl(R_A1, MASK32)
    a.br_cc(CC_E, "fpu_clss_boxed")
    a.movl(R_T1, 0x200)
    a.br("wb_retire")
    a.label("fpu_clss_boxed")
    a.shri(R_T4, R_A0, 31)
    a.shri(R_T5, R_A0, 23)
    a.andl(R_T5, R_T5, 0xFF)
    a.movl(R_T6, 0xFF)
    a.andl(R_T7, R_A0, 0x007FFFFF)
    a.andl(R_T8, R_A0, 0x00400000)
    a.br("fpu_classify")

    # 10. FCLASS.D (0x71, rm=1)
    a.label("fpu_not_70")
    a.cmpl(R_T0, 0x71)
    a.br_cc(CC_NE, "fpu_not_71")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "illegal_insn")
    a.call("fpu_ld_a")
    a.shri(R_T4, R_A1, 31)
    a.shri(R_T5, R_A1, 20)
    a.andl(R_T5, R_T5, 0x7FF)
    a.movl(R_T6, 0x7FF)
    a.andl(R_T7, R_A1, 0x000FFFFF)
    a.or_(R_T7, R_T7, R_A0)
    a.andl(R_T8, R_A1, 0x00080000)
    a.br("fpu_classify")

    # 11. FMV.W.X (0x78, rm=0)
    a.label("fpu_not_71")
    a.cmpl(R_T0, 0x78)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.ld_xreg(R_A0, R_T2)
    a.movl(R_A1, MASK32)
    a.br("fpu_store_retire")


def _emit_exec_op_fmadd(a: RV32Asm) -> None:
    """Emit `exec_op_fmadd` for opcodes 0x43 (FMADD), 0x47 (FMSUB), 0x4B (FNMSUB), 0x4F (FNMADD).

    Uses 100% IEEE-754 single-rounded `fpu_hw_exact_fma64` (.D) and `fpu_hw_exact_fma32` (.S)
    across all 5 rounding modes (RNE/RTZ/RDN/RUP/RMM + DYN).
    """
    a.label("exec_op_fmadd")
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.shri(R_T4, R_INSN, 25)
    a.andi(R_T4, R_T4, 3)              # fmt: 0=.S, 1=.D (preserved across fpu_hw_exact_fma*)
    a.cmpi(R_T4, 2)
    a.br_cc(CC_AE, "illegal_insn")

    a.shri(R_T1, R_INSN, 12)
    a.andi(R_T1, R_T1, 7)
    a.call("fpu_resolve_rm")           # -> R_IMM (0..4)

    a.shri(R_RD, R_INSN, 7)
    a.andi(R_RD, R_RD, 31)
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)             # rs1
    a.shri(R_T2, R_INSN, 20)
    a.andi(R_T2, R_T2, 31)             # rs2
    a.shri(R_T3, R_INSN, 27)           # rs3 (bits 31:27)

    # Copy raw 64-bit f[rs1], f[rs2], f[rs3] -> OFF_FMA_SCRATCH +0/+8/+16
    a.ld_freg(R_A0, R_A1, R_T1)
    a.addl(R_M0, R_STATE, OFF_FMA_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)
    a.ld_freg(R_A0, R_A1, R_T2)
    a.addi(R_M0, R_M0, 8)
    a.addi(R_M1, R_M1, 8)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)
    a.ld_freg(R_A0, R_A1, R_T3)
    a.addi(R_M0, R_M0, 8)
    a.addi(R_M1, R_M1, 8)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)

    # R_T0 = (R_INSN >> 2) & 3 (0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD)
    a.shri(R_T0, R_INSN, 2)
    a.andi(R_T0, R_T0, 3)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "fpu_fma_do_s")
    a.call("fpu_hw_exact_fma64")
    a.br("fpu_store_retire")
    a.label("fpu_fma_do_s")
    a.call("fpu_hw_exact_fma32")
    a.br("fpu_store_retire")


def emit_rv32_fp_ops(a: RV32Asm) -> None:
    """Emit complete RV32F/D soft-float execution handlers (`exec_op_fp`, `exec_op_fmadd`)."""
    _emit_helpers(a)
    _emit_exec_op_fp(a)
    _emit_exec_op_fmadd(a)
