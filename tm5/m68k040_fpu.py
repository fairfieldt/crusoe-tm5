#!/usr/bin/env python3
"""68040 FPU for the Stage-2 native 68040 core, on the TM5800 80-bit hardware FPU.

Emitted into the `cpu040=True` build by `m68k040_stage2.build_m68k040_binary`. Semantics
follow the 68040 reference model (`m68k_fpu040.py`) and QEMU `-cpu m68040`:

* FP0-FP7 live in the CPU state block (OFF4_FP0 + 16*n: u64 mantissa, u16 sign|exponent;
  x87 register layout, 68k value conventions: infinities have a zero integer bit). Reset
  (and FRESTORE of a null frame) loads the 68040 default NaN $7FFF_FFFFFFFF_FFFFFFFF.
* Hardware subset: FMOVE (L/S/X/W/D/B in and out; packed -> unsupported-data-type trap,
  vector 55), FMOVEM (data static/dynamic, predecrement/postincrement/control; control
  register lists incl. #imm), FADD/FSUB/FMUL/FDIV/FSQRT/FABS/FNEG + FSxxx/FDxxx,
  FSGLMUL/FSGLDIV, FCMP, FTST, FBcc/FScc/FDBcc/FTRAPcc (32 predicates, BSUN), FNOP,
  FSAVE/FRESTORE (idle frame $41000000, null-frame reset, UNIMP/BUSY frames round-trip).
* Arithmetic, rounding (FPCR RN/RZ/RM/RP) and precision (X/S/D, FSxxx/FDxxx) run on the
  TM5800 FPU (FLDCR x87 control word + FADD/FSUB/FMUL/FDIV/FSQRT with precision control,
  FE2S/FE2D/FE2X conversions). NaN propagation, 68k infinity/default-NaN canonicalisation,
  FCMP/FTST and the FPSR condition codes are done in software.
* 68040-unimplemented instructions (FINT, FMOD, transcendentals, FMOVECR, ...) raise the
  unimplemented-FP-instruction exception like silicon: vector 11, format $2 (address = <ea>,
  stacked PC = next instruction, FPIAR = instruction) and the next FSAVE stores the 68040
  UNIMP frame ($41/$30: CMDREG1B, STAG/DTAG, ETEMP, FPTEMP) that the FPSP decodes.
* Unsupported data types (packed decimal, single/double denormals, extended denormals and
  unnormals) raise vector 55 (format $0; format $3 + <ea> for FMOVE out; PC = next) with a
  BUSY frame ($41/$60); FRESTORE of a BUSY frame completes the arithmetic op with the
  operands the FPSP left in it. Verified bit-exact against `m68k_fpu040.py` running the real
  Motorola FPSP (test_m68k040_stage2.test_fpu_motorola_fpsp).
* Not maintained: the FPSR exception/accrued bytes (except BSUN/IOP from BSUN) and the
  quotient byte; FP exception traps other than BSUN. Extended results below 2^-16382 are
  produced by the x87 datapath and rescaled to the 68k exponent-0 encoding, so they can
  differ from silicon in the last significand bit.
"""

from __future__ import annotations

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE
from m68k040_stage2 import (
    M040_STATE_BASE,
    OFF4_EXC_ADDR,
    OFF4_FP0,
    OFF4_FPCR,
    OFF4_FPIAR,
    OFF4_FPSR,
    R4_IPC,
    M68k040Asm,
)
from m68k_stage2_bus import (
    R_A0,
    R_A1,
    R_A2,
    R_EA_ADDR,
    R_EA_KIND,
    R_INSN,
    R_LR,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_PC,
    R_SR,
    R_STATE,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
)
from rv32_stage2_cms import CC_G, CC_L

# --- FPU state-block slots (R_STATE-relative) ---
FT_A = 0x880            # canonical source operand for the hardware FPU
FT_B = 0x890            # canonical destination operand
FT_RES = 0x8A0          # hardware result
FT_ONE = 0x8B0          # 1.0 (rounding multiplier)
FT_SRC = 0x8C0          # converted <ea> source operand (68k form)
FT_TMP = 0x8D0          # raw int / float / packed staging (12 bytes)
FP_PEND = 0x8E0         # length of the pending FSAVE frame (0 = idle)
FT_DST = 0x8F0          # destination operand decoded from a BUSY frame (FRESTORE completion)
FP_FRAME = 0xA00        # pending FSAVE frame (<= 100 bytes, big-endian words as u32)
FCC_TAB = 0xA80         # 16 x u32: predicate -> mask over the FPSR cc nibble
FCW_TAB = 0xAC0         # 16 x u32: (prec << 2 | rnd) -> x87 control word
FOP_TAB = 0xB00         # 64 x u32: opmode $00-$3F -> op id | OPF_SD

# op ids
OP_UNIMP, OP_MOVE, OP_SQRT, OP_ABS, OP_NEG, OP_DIV, OP_ADD, OP_MUL, OP_SUB = range(9)
OP_SGLDIV, OP_SGLMUL, OP_CMP, OP_TST = 9, 10, 11, 12
OPF_SD = 0x10           # has FSxxx / FDxxx ($40-$7F) variants

_OPS = {
    0x00: OP_MOVE | OPF_SD, 0x04: OP_SQRT | OPF_SD, 0x18: OP_ABS | OPF_SD, 0x1A: OP_NEG | OPF_SD,
    0x20: OP_DIV | OPF_SD, 0x22: OP_ADD | OPF_SD, 0x23: OP_MUL | OPF_SD, 0x28: OP_SUB | OPF_SD,
    0x24: OP_SGLDIV, 0x27: OP_SGLMUL, 0x38: OP_CMP, 0x3A: OP_TST,
}

CC_NAN, CC_I, CC_Z, CC_N = 0x01000000, 0x02000000, 0x04000000, 0x08000000
UNIMP_FRAME_LEN = 52
BUSY_FRAME_LEN = 100


def _abs(off: int) -> int:
    return M040_STATE_BASE + off


def _pred(c: int, n: int, z: int, a: int) -> bool:
    return bool((
        False, z, not (a or z or n), z or not (a or n), n and not (a or z), z or (n and not a),
        not (a or z), not a, a, a or z, a or not (n or z), a or z or not n, a or (n and not z),
        a or z or n, not z, True,
    )[c])


def fcc_masks() -> list[int]:
    out = []
    for c in range(16):
        m = 0
        for cc in range(16):
            if _pred(c, (cc >> 3) & 1, (cc >> 2) & 1, cc & 1):
                m |= 1 << cc
        out.append(m)
    return out


def fcw_table() -> list[int]:
    pcx = (3, 0, 2, 3)        # 68k X, S, D, (undefined -> X)
    rcx = (0, 3, 1, 2)        # 68k RN, RZ, RM, RP -> x87 RC
    return [0x7F | (pcx[i >> 2] << 8) | (rcx[i & 3] << 10) for i in range(16)]


# =============================================================================
# Emit helpers
# =============================================================================


def _ldx(a: M68k040Asm, base: int, se: int, hi: int, lo: int) -> None:
    """(se, hi, lo) = 80-bit value at CMS address `base` (clobbers TMP/TMP2)."""
    a.addi(R_TMP, base, 4)
    a.addi(R_TMP2, base, 8)
    a.ld32_cms(lo, base)
    a.ld32_cms(hi, R_TMP)
    a.ld32_cms(se, R_TMP2)
    a.andl(se, se, 0xFFFF)


def _stx(a: M68k040Asm, base: int, se: int, hi: int, lo: int) -> None:
    """80-bit value -> CMS address `base` (`se` must be <= 0xFFFF; clobbers TMP/TMP2)."""
    a.addi(R_TMP, base, 4)
    a.addi(R_TMP2, base, 8)
    a.st32_cms(base, lo)
    a.st32_cms(R_TMP, hi)
    a.st32_cms(R_TMP2, se)


def _br_if_nan(a: M68k040Asm, se: int, hi: int, lo: int, target: str, tag: str) -> None:
    a.andl(R_TMP, se, 0x7FFF)
    a.cmpl(R_TMP, 0x7FFF)
    a.br_cc(CC_NE, f"{tag}_nn")
    a.andl(R_TMP, hi, 0x7FFFFFFF)
    a.or_(R_TMP, R_TMP, lo)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, target)
    a.label(f"{tag}_nn")


def _canon_inf(a: M68k040Asm, se: int, hi: int, tag: str) -> None:
    """68k infinity (integer bit 0) -> x87 infinity (integer bit 1). Operand is not a NaN."""
    a.andl(R_TMP, se, 0x7FFF)
    a.cmpl(R_TMP, 0x7FFF)
    a.br_cc(CC_NE, f"{tag}_ci")
    a.orl(hi, hi, 0x80000000)
    a.label(f"{tag}_ci")


def _canon(a: M68k040Asm, se: int, hi: int, lo: int, tag: str) -> None:
    """68k extended -> x87 operand: Inf gets the integer bit; exponent-0 values (68k scale
    2^-16383) become x87 denormals (scale 2^-16382, significand >> 1). Not a NaN."""
    a.andl(R_TMP, se, 0x7FFF)
    a.cmpl(R_TMP, 0x7FFF)
    a.br_cc(CC_NE, f"{tag}_cf")
    a.orl(hi, hi, 0x80000000)
    a.br(f"{tag}_cd")
    a.label(f"{tag}_cf")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, f"{tag}_cd")
    a.shri(lo, lo, 1)
    a.shli(R_TMP, hi, 31)
    a.or_(lo, lo, R_TMP)
    a.shri(hi, hi, 1)
    a.label(f"{tag}_cd")


def _hw_regs(a: M68k040Asm, slot_a: int, slot_b: int | None) -> None:
    a.movl(R_V0, _abs(slot_a))
    a.movl(R_V1, _abs(slot_a + 8))
    if slot_b is not None:
        a.movl(R_V2, _abs(slot_b))
        a.movl(R_V3, _abs(slot_b + 8))


def _hw_result(a: M68k040Asm, w: int) -> None:
    a.movl(R_V0, _abs(FT_RES))
    a.movl(R_V1, _abs(FT_RES + 8))
    a.fst80_cms(R_V0, R_V1, w)
    a.br("f_outfix")


def _slot_of_fp(a: M68k040Asm, dst: int, idx: int) -> None:
    """dst = absolute CMS address of FP[idx] (idx register 0..7)."""
    a.shli(dst, idx, 4)
    a.addl(dst, dst, _abs(OFF4_FP0))


def _mode_reg(a: M68k040Asm, mode: int, reg: int) -> None:
    a.shri(mode, R_INSN, 3)
    a.andi(mode, mode, 7)
    a.andi(reg, R_INSN, 7)


# =============================================================================
# Entry points: fpu_reset, fpu_op (F2xx), fpu_save_restore (F3xx)
# =============================================================================


def emit_040_fpu(a: M68k040Asm) -> None:
    _emit_reset(a)
    _emit_helpers(a)
    _emit_general(a)
    _emit_arith(a)
    _emit_unsupp(a)
    _emit_fmove_out(a)
    _emit_fctl(a)
    _emit_fmovem(a)
    _emit_cc_ops(a)
    _emit_save_restore(a)


def _emit_reset(a: M68k040Asm) -> None:
    # --- fpu_reset() (boot): constant tables + fpu_reset_regs ---
    a.label("fpu_reset")
    a.movl(R_V0, _abs(FT_ONE))
    a.addi(R_V1, 63, 0)
    a.movl(R_V2, 0x80000000)
    a.movl(R_V3, 0x3FFF)
    _stx(a, R_V0, R_V3, R_V2, R_V1)
    for base, vals in ((FCC_TAB, fcc_masks()), (FCW_TAB, fcw_table())):
        a.movl(R_V0, _abs(base))
        for i, v in enumerate(vals):
            a.movl(R_V1, v)
            a.st32_cms(R_V0, R_V1)
            a.addi(R_V0, R_V0, 4)
    for opm, v in sorted(_OPS.items()):
        a.movl(R_V0, _abs(FOP_TAB + 4 * opm))
        a.movl(R_V1, v)
        a.st32_cms(R_V0, R_V1)
    # fall through

    # --- fpu_reset_regs(): FP0-7 = default NaN, FPCR = FPSR = FPIAR = 0, no pending frame ---
    a.label("fpu_reset_regs")
    a.movl(R_V0, _abs(OFF4_FP0))
    a.movl(R_V1, 0xFFFFFFFF)
    a.movl(R_V2, 0x7FFF)
    for _ in range(8):
        _stx(a, R_V0, R_V2, R_V1, R_V1)
        a.addi(R_V0, R_V0, 16)
    a.addi(R_V1, 63, 0)
    a.st_st(OFF4_FPCR, R_V1)
    a.st_st(OFF4_FPSR, R_V1)
    a.st_st(OFF4_FPIAR, R_V1)
    a.st_st(FP_PEND, R_V1)
    a.ret()


def _emit_helpers(a: M68k040Asm) -> None:
    # --- fx_cc(V3 = se, V4 = hi, V5 = lo) -> V0 = FPSR condition-code bits (leaf) ---
    a.label("fx_cc")
    a.shli(R_V0, R_V3, 12)
    a.andl(R_V0, R_V0, CC_N)
    a.andl(R_V1, R_V3, 0x7FFF)
    a.cmpl(R_V1, 0x7FFF)
    a.br_cc(CC_NE, "fxcc_fin")
    a.andl(R_V1, R_V4, 0x7FFFFFFF)
    a.or_(R_V1, R_V1, R_V5)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "fxcc_inf")
    a.orl(R_V0, R_V0, CC_NAN)
    a.ret()
    a.label("fxcc_inf")
    a.orl(R_V0, R_V0, CC_I)
    a.ret()
    a.label("fxcc_fin")
    a.or_(R_V1, R_V4, R_V5)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "fxcc_ret")
    a.orl(R_V0, R_V0, CC_Z)
    a.label("fxcc_ret")
    a.ret()

    # --- fx_tag(V3, V4, V5) -> V0 = 68040 FSAVE operand tag byte (leaf) ---
    a.label("fx_tag")
    a.andl(R_V1, R_V3, 0x7FFF)
    a.cmpl(R_V1, 0x7FFF)
    a.br_cc(CC_NE, "fxt_fin")
    a.andl(R_V0, R_V4, 0x7FFFFFFF)
    a.or_(R_V0, R_V0, R_V5)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "fxt_inf")
    a.addi(R_V0, 63, 0x60)
    a.ret()
    a.label("fxt_inf")
    a.addi(R_V0, 63, 0x40)
    a.ret()
    a.label("fxt_fin")
    a.or_(R_V0, R_V4, R_V5)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fxt_nz")
    a.addi(R_V0, 63, 0x20)
    a.ret()
    a.label("fxt_nz")
    a.movl(R_V0, 0x80)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "fxt_e")
    a.testl(R_V4, 0x80000000)
    a.br_cc(CC_E, "fxt_e")
    a.addi(R_V0, 63, 0)
    a.label("fxt_e")
    a.cmpl(R_V1, 0x3FFF)
    a.br_cc(CC_A, "fxt_ret")
    a.orl(R_V0, R_V0, 0x10)
    a.label("fxt_ret")
    a.ret()

    # --- fx_unsupp(V3, V4, V5) -> V0 = 1 if a 68040 unsupported extended input (denormal or
    # unnormal: exponent 0 or integer bit clear, non-zero, not Inf/NaN) (leaf) ---
    a.label("fx_unsupp")
    a.andl(R_V1, R_V3, 0x7FFF)
    a.addi(R_V0, 63, 0)
    a.cmpl(R_V1, 0x7FFF)
    a.br_cc(CC_E, "fxu_ret")
    a.or_(R_V2, R_V4, R_V5)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "fxu_ret")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "fxu_yes")
    a.testl(R_V4, 0x80000000)
    a.br_cc(CC_NE, "fxu_ret")
    a.label("fxu_yes")
    a.addi(R_V0, 63, 1)
    a.label("fxu_ret")
    a.ret()

    # --- f_from_frame(A0 = &96-bit frame operand, A1 = tag byte, A2 = &slot): FSAVE operand
    # (exponent bit 15 in the tag's ETE15 bit) -> 68k extended (leaf) ---
    a.label("f_from_frame")
    a.addi(R_V0, R_A0, 4)
    a.addi(R_V1, R_A0, 8)
    a.ld32_cms(R_V3, R_A0)
    a.ld32_cms(R_V4, R_V0)
    a.ld32_cms(R_V5, R_V1)
    a.shri(R_V3, R_V3, 16)
    a.andl(R_V1, R_V3, 0x7FFF)
    a.andl(R_V3, R_V3, 0x8000)
    a.testi(R_A1, 0x10)
    a.br_cc(CC_E, "fff_pos")
    a.testl(R_V1, 0x4000)
    a.br_cc(CC_E, "fff_pos")
    a.movl(R_V2, 0x8000)
    a.sub(R_V2, R_V2, R_V1)            # right shift = -(exponent - 0x8000)
    a.cmpi(R_V2, 64)
    a.br_cc(CC_AE, "fff_zero")
    a.cmpi(R_V2, 32)
    a.br_cc(CC_AE, "fff_big")
    a.srl(R_V5, R_V5, R_V2)
    a.addi(R_V0, 63, 32)
    a.sub(R_V0, R_V0, R_V2)
    a.sll(R_V1, R_V4, R_V0)
    a.or_(R_V5, R_V5, R_V1)
    a.srl(R_V4, R_V4, R_V2)
    a.br("fff_st")
    a.label("fff_big")
    a.addi(R_V2, R_V2, -32)
    a.srl(R_V5, R_V4, R_V2)
    a.addi(R_V4, 63, 0)
    a.br("fff_st")
    a.label("fff_zero")
    a.addi(R_V4, 63, 0)
    a.addi(R_V5, 63, 0)
    a.br("fff_st")
    a.label("fff_pos")
    a.or_(R_V3, R_V3, R_V1)
    a.label("fff_st")
    _stx(a, R_A2, R_V3, R_V4, R_V5)
    a.ret()

    # --- f_cw(M1 = precision override: 0 = FPCR, 1 = S, 2 = D) -> T4 = &x87 CW, V2 = prec<<2 ---
    a.label("f_cw")
    a.ld_st(R_V0, OFF4_FPCR)
    a.shri(R_V1, R_V0, 4)
    a.andi(R_V1, R_V1, 3)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "fcw_ovr")
    a.shri(R_V2, R_V0, 6)
    a.andi(R_V2, R_V2, 3)
    a.br("fcw_go")
    a.label("fcw_ovr")
    a.mov(R_V2, R_M1)
    a.label("fcw_go")
    a.shli(R_V2, R_V2, 2)
    a.or_(R_V1, R_V1, R_V2)
    a.movl(R_T4, _abs(FCW_TAB))
    a.shladd(R_T4, R_V1, R_T4, 2)
    a.ret()

    # --- f_cond(M1 = predicate 0..31) -> V0 = 0/1; BSUN for predicates 16-31 on NaN ---
    a.label("f_cond")
    a.ld_st(R_V1, OFF4_FPSR)
    a.shri(R_V2, R_V1, 24)
    a.andi(R_V2, R_V2, 15)
    a.testi(R_M1, 0x10)
    a.br_cc(CC_E, "fcd_go")
    a.testi(R_V2, 1)
    a.br_cc(CC_E, "fcd_go")
    a.orl(R_V1, R_V1, 0x8080)          # EXC BSUN + AEXC IOP
    a.st_st(OFF4_FPSR, R_V1)
    a.ld_st(R_V0, OFF4_FPCR)
    a.testl(R_V0, 0x8000)
    a.br_cc(CC_E, "fcd_go")
    a.addi(R_A0, 63, 48)               # BSUN trap enabled: vector 48, format $0
    a.addi(R_A1, 63, 0)
    a.br("exc_abort")
    a.label("fcd_go")
    a.andi(R_V3, R_M1, 15)
    a.movl(R_V4, _abs(FCC_TAB))
    a.shladd(R_V3, R_V3, R_V4, 2)
    a.ld32_cms(R_V4, R_V3)
    a.srl(R_V0, R_V4, R_V2)
    a.andi(R_V0, R_V0, 1)
    a.ret()

    # --- f_outfix: hardware result (FT_RES) -> 68k form (Inf integer bit 0, invalid -> default NaN) ---
    a.label("f_outfix")
    a.nop()
    a.movl(R_V0, _abs(FT_RES))
    _ldx(a, R_V0, R_V3, R_V4, R_V5)
    a.andl(R_V0, R_V3, 0x7FFF)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fof_n0")
    a.shli(R_V4, R_V4, 1)              # x87 denormal (2^-16382) -> 68k exponent-0 (2^-16383)
    a.shri(R_V1, R_V5, 31)
    a.or_(R_V4, R_V4, R_V1)
    a.shli(R_V5, R_V5, 1)
    a.br("f_commit")
    a.label("fof_n0")
    a.cmpl(R_V0, 0x7FFF)
    a.br_cc(CC_NE, "f_commit")
    a.andl(R_V0, R_V4, 0x7FFFFFFF)
    a.or_(R_V0, R_V0, R_V5)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fof_nan")
    a.addi(R_V4, 63, 0)
    a.addi(R_V5, 63, 0)
    a.br("f_commit")
    a.label("fof_nan")
    a.movl(R_V3, 0x7FFF)
    a.movl(R_V4, 0xFFFFFFFF)
    a.movl(R_V5, 0xFFFFFFFF)
    a.br("f_commit")

    # --- f_quiet: (V3, V4, V5) NaN -> quiet NaN result ---
    a.label("f_quiet")
    a.orl(R_V4, R_V4, 0x40000000)
    # --- f_commit: FP[dst] (M2) = (V3, V4, V5); FPSR cc; FPIAR; clear pending frame ---
    a.label("f_commit")
    _stx(a, R_M2, R_V3, R_V4, R_V5)
    a.call("fx_cc")
    # --- f_setcc(V0 = cc bits): FPSR = (FPSR & $00FF00FF) | cc; FPIAR = PC; next ---
    a.label("f_setcc")
    a.ld_st(R_V1, OFF4_FPSR)
    a.andl(R_V1, R_V1, 0x00FF00FF)
    a.or_(R_V1, R_V1, R_V0)
    a.st_st(OFF4_FPSR, R_V1)
    a.label("f_done_iar")
    a.st_st(OFF4_FPIAR, R4_IPC)
    a.addi(R_V0, 63, 0)
    a.st_st(FP_PEND, R_V0)
    a.br("main_loop")


# =============================================================================
# F2xx general: opclass dispatch + <ea> source loader
# =============================================================================


def _emit_general(a: M68k040Asm) -> None:
    a.label("fpu_op")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 3)
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "fcc_group")
    a.br_cc(CC_A, "fbcc")
    a.call("fetch16")
    a.mov(R_M0, R_V0)                  # command word
    a.shri(R_T0, R_M0, 13)
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "fmove_out")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_E, "fctl")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_E, "fctl")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_AE, "fmovem")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "linef_abort")
    a.br("farith")

    # --- f_src_load(M3 = size code, R_INSN <ea>) -> FT_SRC (68k extended) or FT_TMP (packed raw
    # words); T5 = <ea> address (0 for Dn / #imm). Clobbers T0..T4, V*, A*. ---
    a.label("f_src_load")
    a.push_lr(R_LR)
    a.shli(R_V0, R_M3, 2)
    a.movl(R_V1, 0x0182CC44)           # byte counts L4 S4 X12 P12 W2 D8 B1
    a.srl(R_T3, R_V1, R_V0)
    a.andi(R_T3, R_T3, 15)
    _mode_reg(a, R_T0, R_T1)
    a.addi(R_T5, 63, 0)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "fsl_m1")
    a.cmpi(R_M3, 2)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_M3, 3)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_M3, 5)
    a.br_cc(CC_E, "illegal_abort")
    a.read_d(R_T0, R_T1)
    a.br("fsl_conv")
    a.label("fsl_m1")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "fsl_ea")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "fsl_ea")
    a.mov(R_T2, R_PC)                  # #imm: operand bytes follow in the instruction stream
    a.cmpi(R_T3, 1)
    a.br_cc(CC_NE, "fsl_imm")
    a.addi(R_T2, R_T2, 1)
    a.addi(R_PC, R_PC, 2)
    a.br("fsl_read")
    a.label("fsl_imm")
    a.add(R_PC, R_PC, R_T3)
    a.br("fsl_read")
    a.label("fsl_ea")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_T3)
    a.call("ea_decode")
    a.mov(R_T2, R_EA_ADDR)
    a.mov(R_T5, R_EA_ADDR)
    a.label("fsl_read")
    a.mov(R_A0, R_T2)
    a.cmpi(R_T3, 2)
    a.br_cc(CC_A, "fsl_r4")
    a.br_cc(CC_E, "fsl_r2")
    a.call("mem_r8")
    a.mov(R_T0, R_V0)
    a.br("fsl_conv")
    a.label("fsl_r2")
    a.call("mem_r16")
    a.mov(R_T0, R_V0)
    a.br("fsl_conv")
    a.label("fsl_r4")
    a.call("mem_r32")
    a.mov(R_T0, R_V0)
    a.cmpi(R_T3, 4)
    a.br_cc(CC_E, "fsl_conv")
    a.addi(R_A0, R_T2, 4)
    a.call("mem_r32")
    a.mov(R_T1, R_V0)
    a.cmpi(R_T3, 8)
    a.br_cc(CC_E, "fsl_conv")
    a.addi(R_A0, R_T2, 8)
    a.call("mem_r32")
    a.mov(R_T4, R_V0)

    a.label("fsl_conv")
    a.cmpi(R_M3, 1)
    a.br_cc(CC_E, "fsl_s")
    a.cmpi(R_M3, 2)
    a.br_cc(CC_E, "fsl_x")
    a.cmpi(R_M3, 3)
    a.br_cc(CC_E, "fsl_p")
    a.cmpi(R_M3, 5)
    a.br_cc(CC_E, "fsl_d")
    a.cmpi(R_M3, 4)
    a.br_cc(CC_NE, "fsl_nw")
    a.sext16(R_T0, R_T0)
    a.label("fsl_nw")
    a.cmpi(R_M3, 6)
    a.br_cc(CC_NE, "fsl_int")
    a.sext8(R_T0, R_T0)
    a.label("fsl_int")                 # int32 -> extended (exact)
    a.movl(R_V0, _abs(FT_TMP))
    a.movl(R_V1, _abs(FT_SRC))
    a.movl(R_V2, _abs(FT_SRC + 8))
    a.st32_cms(R_V0, R_T0)
    a.fild32_cms(0, R_V0)
    a.fl2e(1, 0)
    a.fst80_cms(R_V1, R_V2, 1)
    a.br("fsl_ret")
    a.label("fsl_s")
    a.movl(R_V0, _abs(FT_TMP))
    a.movl(R_V1, _abs(FT_SRC))
    a.movl(R_V2, _abs(FT_SRC + 8))
    a.st32_cms(R_V0, R_T0)
    a.fld32_cms(0, R_V0)
    a.fst80_cms(R_V1, R_V2, 0)
    a.br("fsl_ret")
    a.label("fsl_d")
    a.movl(R_V0, _abs(FT_TMP))
    a.movl(R_V3, _abs(FT_TMP + 4))
    a.movl(R_V1, _abs(FT_SRC))
    a.movl(R_V2, _abs(FT_SRC + 8))
    a.st32_cms(R_V0, R_T1)
    a.st32_cms(R_V3, R_T0)
    a.fld64_cms(0, R_V0)
    a.fst80_cms(R_V1, R_V2, 0)
    a.br("fsl_ret")
    a.label("fsl_x")
    a.shri(R_T0, R_T0, 16)
    a.movl(R_V0, _abs(FT_SRC))
    _stx(a, R_V0, R_T0, R_T1, R_T4)
    a.br("fsl_ret")
    a.label("fsl_p")
    a.movl(R_V0, _abs(FT_TMP))
    a.addi(R_V1, R_V0, 4)
    a.addi(R_V2, R_V0, 8)
    a.st32_cms(R_V0, R_T0)
    a.st32_cms(R_V1, R_T1)
    a.st32_cms(R_V2, R_T4)
    a.label("fsl_ret")
    a.pop_lr_ret()


# =============================================================================
# Arithmetic (opclass 0 / 2)
# =============================================================================


def _emit_arith(a: M68k040Asm) -> None:
    # Registers: M0 = command word, M1 = precision override, M2 = &FP[dst], M3 = size code /
    # source register, M4 = &source operand (0 = none), M5 = op id, T5 = <ea> address.
    a.label("farith")
    a.shri(R_T0, R_M0, 7)
    a.andi(R_T0, R_T0, 7)
    _slot_of_fp(a, R_M2, R_T0)
    a.shri(R_M3, R_M0, 10)
    a.andi(R_M3, R_M3, 7)
    a.andi(R_T0, R_M0, 0x7F)           # opmode
    a.addi(R_M1, 63, 0)
    a.testi(R_T0, 0x40)
    a.br_cc(CC_NE, "fa_hi")
    a.movl(R_T1, _abs(FOP_TAB))
    a.shladd(R_T1, R_T0, R_T1, 2)
    a.ld32_cms(R_M5, R_T1)
    a.andi(R_M5, R_M5, 15)
    a.br("fa_op_ok")
    a.label("fa_hi")                   # FSxxx / FDxxx
    a.andi(R_T1, R_T0, 0x3B)
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "fa_hi2")
    a.addi(R_T1, 63, 4)                # FSSQRT / FDSQRT
    a.label("fa_hi2")
    a.movl(R_T2, _abs(FOP_TAB))
    a.shladd(R_T1, R_T1, R_T2, 2)
    a.ld32_cms(R_M5, R_T1)
    a.testi(R_M5, OPF_SD)
    a.br_cc(CC_E, "linef_abort")
    a.andi(R_M5, R_M5, 15)
    a.shri(R_M1, R_T0, 2)
    a.andi(R_M1, R_M1, 1)
    a.addi(R_M1, R_M1, 1)              # 1 = single, 2 = double
    a.label("fa_op_ok")
    a.addi(R_T5, 63, 0)
    a.testl(R_M0, 0x4000)
    a.br_cc(CC_NE, "fa_ea")
    _slot_of_fp(a, R_M4, R_M3)         # register source
    a.br("fa_dispatch")
    a.label("fa_ea")
    a.cmpi(R_M3, 7)
    a.br_cc(CC_NE, "fa_notcr")
    a.cmpl(R_INSN, 0xF200)             # FMOVECR (unimplemented on the 68040)
    a.br_cc(CC_NE, "linef_abort")
    a.addi(R_M4, 63, 0)
    a.br("f_unimp")
    a.label("fa_notcr")
    a.call("f_src_load")
    a.movl(R_M4, _abs(FT_SRC))
    a.label("fa_dispatch")
    a.cmpi(R_M5, OP_UNIMP)
    a.br_cc(CC_E, "f_unimp")
    a.addi(R_V0, 63, 0)
    a.st_st(FP_PEND, R_V0)
    # 68040 unsupported data types -> vector 55 + BUSY frame (FPSP converts, FRESTORE completes)
    a.addi(R_T3, 63, 3)
    a.testl(R_M0, 0x4000)
    a.br_cc(CC_E, "fa_chk_x")
    a.cmpi(R_M3, 3)
    a.br_cc(CC_E, "f_unsupp")          # packed
    a.label("fa_chk_x")
    a.addi(R_T3, 63, 0)
    a.addi(R_T2, 63, 0)                # dyadic?
    for op in (OP_DIV, OP_ADD, OP_MUL, OP_SUB, OP_SGLDIV, OP_SGLMUL, OP_CMP):
        a.cmpi(R_M5, op)
        a.br_cc(CC_E, "fa_dy")
    a.br("fa_chk_s")
    a.label("fa_dy")
    a.addi(R_T2, 63, 1)
    _ldx(a, R_M2, R_V3, R_V4, R_V5)
    a.call("fx_unsupp")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "f_unsupp")
    a.label("fa_chk_s")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)
    a.call("fx_unsupp")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "f_unsupp")
    a.testl(R_M0, 0x4000)
    a.br_cc(CC_E, "fa_go")
    a.movl(R_V0, _abs(FT_TMP))
    a.cmpi(R_M3, 1)
    a.br_cc(CC_NE, "fa_chk_d")
    a.ld32_cms(R_V1, R_V0)             # single: exponent 0, fraction != 0
    a.andl(R_V2, R_V1, 0x7F800000)
    a.andl(R_V3, R_V1, 0x007FFFFF)
    a.addi(R_T3, 63, 1)
    a.br("fa_chk_sd")
    a.label("fa_chk_d")
    a.cmpi(R_M3, 5)
    a.br_cc(CC_NE, "fa_go")
    a.addi(R_V4, R_V0, 4)
    a.ld32_cms(R_V3, R_V0)             # low word
    a.ld32_cms(R_V1, R_V4)             # high word
    a.andl(R_V2, R_V1, 0x7FF00000)
    a.andl(R_V1, R_V1, 0x000FFFFF)
    a.or_(R_V3, R_V3, R_V1)
    a.addi(R_T3, 63, 2)
    a.label("fa_chk_sd")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "fa_go")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "f_unsupp")
    a.label("fa_go")
    a.mov(R_M3, R_M2)                  # destination input slot = FP[dst]
    a.label("fa_op")
    for op, lbl in ((OP_UNIMP, "f_unimp"), (OP_MOVE, "f_move"), (OP_ABS, "f_move"),
                    (OP_NEG, "f_move"), (OP_SQRT, "f_sqrt"), (OP_CMP, "f_cmp"), (OP_TST, "f_tst")):
        a.cmpi(R_M5, op)
        a.br_cc(CC_E, lbl)
    a.br("f_binop")

    # ---------------- FTST ----------------
    a.label("f_tst")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)
    a.call("fx_cc")
    a.br("f_setcc")

    # ---------------- FCMP: cc of (dst - src), QEMU/68040 relation semantics ----------------
    a.label("f_cmp")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)    # src
    _ldx(a, R_M3, R_T0, R_T1, R_T2)    # dst (input slot)
    _br_if_nan(a, R_V3, R_V4, R_V5, "fcmp_nan", "fcmp_s")
    _br_if_nan(a, R_T0, R_T1, R_T2, "fcmp_nan", "fcmp_d")
    for se, hi, lo, ex, tag in ((R_V3, R_V4, R_V5, R_T3, "s"), (R_T0, R_T1, R_T2, R_T4, "d")):
        a.andl(ex, se, 0x7FFF)
        a.cmpl(ex, 0x7FFF)
        a.br_cc(CC_NE, f"fcmp_ni{tag}")
        a.movl(hi, 0x80000000)
        a.addi(lo, 63, 0)
        a.label(f"fcmp_ni{tag}")
        a.or_(R_V0, hi, lo)
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, f"fcmp_nz{tag}")
        a.addi(ex, 63, 0)
        a.label(f"fcmp_nz{tag}")
    a.or_(R_V0, R_V4, R_V5)
    a.or_(R_V0, R_V0, R_T1)
    a.or_(R_V0, R_V0, R_T2)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "fcmp_eq")           # both zero (any signs)
    a.andl(R_V1, R_V3, 0x8000)         # src sign
    a.andl(R_V2, R_T0, 0x8000)         # dst sign
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_E, "fcmp_same")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "fcmp_lt")
    a.br("fcmp_gt")
    a.label("fcmp_same")
    for x, y in ((R_T4, R_T3), (R_T1, R_V4), (R_T2, R_V5)):
        a.cmp(x, y)
        a.br_cc(CC_B, "fcmp_mlt")
        a.br_cc(CC_A, "fcmp_mgt")
    a.label("fcmp_eq")
    a.movl(R_V0, CC_Z)
    a.br("f_setcc")
    a.label("fcmp_mlt")                # |dst| < |src|
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "fcmp_lt")
    a.br("fcmp_gt")
    a.label("fcmp_mgt")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "fcmp_lt")
    a.label("fcmp_gt")
    a.addi(R_V0, 63, 0)
    a.br("f_setcc")
    a.label("fcmp_lt")
    a.movl(R_V0, CC_N)
    a.br("f_setcc")
    a.label("fcmp_nan")
    a.movl(R_V0, CC_NAN)
    a.br("f_setcc")

    # ---------------- FMOVE / FABS / FNEG (+ FS/FD rounding) ----------------
    a.label("f_move")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)
    a.cmpi(R_M5, OP_ABS)
    a.br_cc(CC_NE, "fmv_nabs")
    a.andl(R_V3, R_V3, 0x7FFF)
    a.label("fmv_nabs")
    a.cmpi(R_M5, OP_NEG)
    a.br_cc(CC_NE, "fmv_nneg")
    a.movl(R_V0, 0x8000)
    a.xor(R_V3, R_V3, R_V0)
    a.label("fmv_nneg")
    _br_if_nan(a, R_V3, R_V4, R_V5, "f_quiet", "fmv")
    a.andl(R_V0, R_V3, 0x7FFF)
    a.cmpl(R_V0, 0x7FFF)
    a.br_cc(CC_NE, "fmv_ninf")
    a.addi(R_V4, 63, 0)                # infinity: 68k form (integer bit 0)
    a.addi(R_V5, 63, 0)
    a.br("f_commit")
    a.label("fmv_ninf")
    a.or_(R_V0, R_V4, R_V5)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fmv_nz")
    a.andl(R_V3, R_V3, 0x8000)         # signed zero
    a.br("f_commit")
    a.label("fmv_nz")
    a.push(R_V3)
    a.push(R_V4)
    a.push(R_V5)
    a.call("f_cw")
    a.pop(R_V5)
    a.pop(R_V4)
    a.pop(R_V3)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "f_commit")          # extended precision: exact
    a.cmpi(R_V2, 12)
    a.br_cc(CC_E, "f_commit")
    _canon(a, R_V3, R_V4, R_V5, "fmv")
    a.movl(R_V0, _abs(FT_A))
    _stx(a, R_V0, R_V3, R_V4, R_V5)
    _hw_regs(a, FT_A, FT_ONE)
    a.fldcr_cms(R_T4)
    a.fld80_cms(0, R_V0, R_V1)
    a.fld80_cms(1, R_V2, R_V3)
    a.fmul(2, 0, 1, update_sr=True)
    _hw_result(a, 2)

    # ---------------- FSQRT ----------------
    a.label("f_sqrt")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)
    _br_if_nan(a, R_V3, R_V4, R_V5, "f_quiet", "fsq")
    _canon(a, R_V3, R_V4, R_V5, "fsq")
    a.movl(R_V0, _abs(FT_A))
    _stx(a, R_V0, R_V3, R_V4, R_V5)
    a.call("f_cw")
    _hw_regs(a, FT_A, None)
    a.fldcr_cms(R_T4)
    a.fld80_cms(0, R_V0, R_V1)
    a.fsqrt(2, 0, update_sr=True)
    _hw_result(a, 2)

    # ---------------- binary: FADD/FSUB/FMUL/FDIV/FSGLMUL/FSGLDIV ----------------
    a.label("f_binop")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)    # src
    _ldx(a, R_M3, R_T0, R_T1, R_T2)    # dst (input slot)
    for op in (OP_SUB, OP_DIV, OP_SGLDIV):
        a.cmpi(R_M5, op)
        a.br_cc(CC_E, "fbo_pd")
    _br_if_nan(a, R_V3, R_V4, R_V5, "f_quiet", "fbo_s1")      # NaN: prefer source
    _br_if_nan(a, R_T0, R_T1, R_T2, "fbo_qd", "fbo_d1")
    a.br("fbo_num")
    a.label("fbo_pd")
    _br_if_nan(a, R_T0, R_T1, R_T2, "fbo_qd", "fbo_d2")       # prefer destination
    _br_if_nan(a, R_V3, R_V4, R_V5, "f_quiet", "fbo_s2")
    a.br("fbo_num")
    a.label("fbo_qd")
    a.mov(R_V3, R_T0)
    a.mov(R_V4, R_T1)
    a.mov(R_V5, R_T2)
    a.br("f_quiet")
    a.label("fbo_num")
    _canon(a, R_V3, R_V4, R_V5, "fbo_s")
    _canon(a, R_T0, R_T1, R_T2, "fbo_d")
    a.cmpi(R_M5, OP_SGLDIV)
    a.br_cc(CC_B, "fbo_nsgl")
    a.andl(R_V4, R_V4, 0xFFFFFF00)     # FSGLxxx: operands truncated to 24-bit significands
    a.addi(R_V5, 63, 0)
    a.andl(R_T1, R_T1, 0xFFFFFF00)
    a.addi(R_T2, 63, 0)
    a.addi(R_M1, 63, 1)
    a.label("fbo_nsgl")
    a.movl(R_V0, _abs(FT_A))
    _stx(a, R_V0, R_V3, R_V4, R_V5)
    a.movl(R_V0, _abs(FT_B))
    _stx(a, R_V0, R_T0, R_T1, R_T2)
    a.call("f_cw")
    for op, lbl in ((OP_ADD, "fbo_add"), (OP_SUB, "fbo_sub"), (OP_MUL, "fbo_mul"),
                    (OP_SGLMUL, "fbo_mul")):
        a.cmpi(R_M5, op)
        a.br_cc(CC_E, lbl)
    hw_ops = (("fbo_div", a.fdiv), ("fbo_add", a.fadd), ("fbo_sub", a.fsub), ("fbo_mul", a.fmul))
    for lbl, fn in hw_ops:
        a.label(lbl)
        _hw_regs(a, FT_A, FT_B)
        a.fldcr_cms(R_T4)
        a.fld80_cms(0, R_V0, R_V1)     # w0 = source
        a.fld80_cms(1, R_V2, R_V3)     # w1 = destination
        fn(2, 1, 0, update_sr=True)    # w2 = dst op src
        _hw_result(a, 2)

    # ---------------- unimplemented: vector 11, format $2 + UNIMP FSAVE frame ----------------
    a.label("f_unimp")
    a.movl(R_T0, _abs(FP_FRAME))
    a.addi(R_V0, 63, 0)
    for k in range(UNIMP_FRAME_LEN // 4):
        a.addi(R_T1, R_T0, 4 * k)
        a.st32_cms(R_T1, R_V0)

    def wf(k: int, reg: int) -> None:
        a.addi(R_T1, R_T0, 4 * k)
        a.st32_cms(R_T1, reg)

    a.movl(R_V0, 0x41300000)
    wf(0, R_V0)
    a.shli(R_V0, R_M0, 16)
    wf(4, R_V0)                        # CMDREG1B
    _ldx(a, R_M2, R_V3, R_V4, R_V5)    # FPTEMP = destination register
    a.shli(R_V0, R_V3, 16)
    wf(7, R_V0)
    wf(8, R_V4)
    wf(9, R_V5)
    a.call("fx_tag")
    a.shli(R_V0, R_V0, 24)
    wf(5, R_V0)                        # DTAG
    a.movl(R_V1, 0x00200000)           # T_BYTE: U flag
    a.testl(R_M0, 0x4000)
    a.br_cc(CC_E, "fun_np")
    a.cmpi(R_M3, 3)
    a.br_cc(CC_NE, "fun_np")
    a.movl(R_V1, 0x04200000)           # E_BYTE: E1 (packed operand)
    wf(6, R_V1)
    a.movl(R_V0, _abs(FT_TMP))
    a.ld32_cms(R_V2, R_V0)
    a.addi(R_V0, R_V0, 4)
    a.ld32_cms(R_V3, R_V0)
    a.addi(R_V0, R_V0, 4)
    a.ld32_cms(R_V4, R_V0)
    wf(9, R_V2)
    wf(11, R_V3)
    wf(12, R_V4)
    a.br("fun_go")
    a.label("fun_np")
    wf(6, R_V1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_E, "fun_go")            # FMOVECR: no source operand
    _ldx(a, R_M4, R_V3, R_V4, R_V5)    # ETEMP = source operand
    a.shli(R_V0, R_V3, 16)
    wf(10, R_V0)
    wf(11, R_V4)
    wf(12, R_V5)
    a.call("fx_tag")
    a.shli(R_V0, R_V0, 24)
    wf(3, R_V0)                        # STAG
    a.label("fun_go")
    a.addi(R_V0, 63, UNIMP_FRAME_LEN)
    a.st_st(FP_PEND, R_V0)
    a.st_st(OFF4_FPIAR, R4_IPC)
    a.st_st(OFF4_EXC_ADDR, R_T5)
    a.addi(R_A0, 63, 11)
    a.mov(R_A1, R_PC)
    a.addi(R_A2, 63, 2)
    a.call("exc_build")
    a.br("main_loop")


def _emit_unsupp(a: M68k040Asm) -> None:
    # --- f_unsupp: unsupported data type (vector 55) + 68040 BUSY FSAVE frame ($41/$60).
    # T3 = kind (0 extended operand, 1 single denormal, 2 double denormal, 3 packed,
    # 4 FMOVE-out source), T2 = dyadic, M0 = command, M2 = &FP[dst], M4 = &source,
    # T5 = <ea> (kind 4). Format $0 (format $3 + EA for kind 4), PC = next instruction. ---
    a.label("f_unsupp")
    a.movl(R_T0, _abs(FP_FRAME))
    a.addi(R_V0, 63, 0)
    for k in range(BUSY_FRAME_LEN // 4):
        a.addi(R_T1, R_T0, 4 * k)
        a.st32_cms(R_T1, R_V0)

    def wf(k: int, reg: int) -> None:
        a.addi(R_T1, R_T0, 4 * k)
        a.st32_cms(R_T1, reg)

    a.movl(R_V0, 0x41600000)
    wf(0, R_V0)
    a.mov(R_V0, R_M0)
    a.cmpi(R_T3, 4)
    a.br_cc(CC_E, "fus_cmd")
    a.andi(R_V1, R_M0, 0x7F)
    a.cmpi(R_V1, 4)
    a.br_cc(CC_NE, "fus_cmd")
    a.ori(R_V0, R_V0, 1)               # the 040 re-encodes FSQRT as opmode $05
    a.label("fus_cmd")
    a.shli(R_V0, R_V0, 16)
    wf(16, R_V0)                       # CMDREG1B
    a.movl(R_V0, 0x04000000)
    wf(18, R_V0)                       # E_BYTE: E1
    a.cmpi(R_T3, 4)
    a.br_cc(CC_E, "fus_et")
    _ldx(a, R_M2, R_V3, R_V4, R_V5)    # FPTEMP = destination register
    a.shli(R_V0, R_V3, 16)
    wf(19, R_V0)
    wf(20, R_V4)
    wf(21, R_V5)
    a.cmpi(R_T2, 0)
    a.br_cc(CC_E, "fus_et")
    a.call("fx_tag")
    a.shli(R_V0, R_V0, 24)
    wf(17, R_V0)                       # DTAG
    a.label("fus_et")
    a.cmpi(R_T3, 1)
    a.br_cc(CC_E, "fus_s")
    a.cmpi(R_T3, 2)
    a.br_cc(CC_E, "fus_d")
    a.cmpi(R_T3, 3)
    a.br_cc(CC_E, "fus_p")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)    # ETEMP = source operand
    a.shli(R_V0, R_V3, 16)
    wf(22, R_V0)
    wf(23, R_V4)
    wf(24, R_V5)
    a.call("fx_tag")
    a.shli(R_V0, R_V0, 24)
    wf(15, R_V0)                       # STAG
    a.br("fus_go")
    a.label("fus_s")                   # single denormal: tag 101, raw fraction
    a.movl(R_V0, _abs(FT_TMP))
    a.ld32_cms(R_V1, R_V0)
    a.andl(R_V2, R_V1, 0x80000000)
    wf(22, R_V2)
    a.andl(R_V2, R_V1, 0x007FFFFF)
    a.shli(R_V2, R_V2, 8)
    wf(23, R_V2)
    a.movl(R_V2, 0xA0000000)
    wf(15, R_V2)
    a.br("fus_go")
    a.label("fus_d")                   # double denormal
    a.movl(R_V0, _abs(FT_TMP))
    a.addi(R_V4, R_V0, 4)
    a.ld32_cms(R_V1, R_V0)             # low word
    a.ld32_cms(R_V3, R_V4)             # high word
    a.andl(R_V2, R_V3, 0x80000000)
    wf(22, R_V2)
    a.andl(R_V2, R_V3, 0x000FFFFF)
    a.shli(R_V2, R_V2, 11)
    a.shri(R_V5, R_V1, 21)
    a.or_(R_V2, R_V2, R_V5)
    wf(23, R_V2)
    a.shli(R_V2, R_V1, 11)
    wf(24, R_V2)
    a.movl(R_V2, 0xA0000000)
    wf(15, R_V2)
    a.br("fus_go")
    a.label("fus_p")                   # packed: raw operand for the FPSP to unpack
    a.movl(R_V0, _abs(FT_TMP))
    a.addi(R_V4, R_V0, 4)
    a.addi(R_V5, R_V0, 8)
    a.ld32_cms(R_V1, R_V0)
    a.ld32_cms(R_V2, R_V4)
    a.ld32_cms(R_V3, R_V5)
    wf(21, R_V1)                       # packed long 0 in FPTEMP_LO
    wf(23, R_V2)
    wf(24, R_V3)
    a.label("fus_go")
    a.addi(R_V0, 63, BUSY_FRAME_LEN)
    a.st_st(FP_PEND, R_V0)
    a.st_st(OFF4_FPIAR, R4_IPC)
    a.addi(R_A2, 63, 0)
    a.cmpi(R_T3, 4)
    a.br_cc(CC_NE, "fus_x")
    a.st_st(OFF4_EXC_ADDR, R_T5)
    a.addi(R_A2, 63, 3)
    a.label("fus_x")
    a.addi(R_A0, 63, 55)
    a.mov(R_A1, R_PC)
    a.call("exc_build")
    a.br("main_loop")

    # --- f_complete: FRESTORE of a BUSY frame (FP_FRAME) finishes the opclass 0/2 operation
    # with the (FPSP-normalised) operands from the frame; FPIAR is left unchanged ---
    a.label("f_complete")
    a.movl(R_T0, _abs(FP_FRAME))

    def rf(k: int, reg: int) -> None:
        a.addi(R_T1, R_T0, 4 * k)
        a.ld32_cms(reg, R_T1)

    rf(16, R_V0)
    a.shri(R_M0, R_V0, 16)
    a.testl(R_M0, 0x2000)
    a.br_cc(CC_NE, "main_loop")        # move-out: nothing to complete
    rf(18, R_V0)
    a.testl(R_V0, 0x06000000)
    a.br_cc(CC_NE, "main_loop")        # E1/E3 exception still pending
    a.andi(R_T2, R_M0, 0x7F)
    a.cmpi(R_T2, 5)
    a.br_cc(CC_NE, "fcp_op")
    a.addi(R_T2, 63, 4)
    a.label("fcp_op")
    a.addi(R_M1, 63, 0)
    a.testi(R_T2, 0x40)
    a.br_cc(CC_NE, "fcp_hi")
    a.movl(R_V1, _abs(FOP_TAB))
    a.shladd(R_V1, R_T2, R_V1, 2)
    a.ld32_cms(R_M5, R_V1)
    a.andi(R_M5, R_M5, 15)
    a.br("fcp_ok")
    a.label("fcp_hi")
    a.andi(R_V1, R_T2, 0x3B)
    a.cmpi(R_V1, 1)
    a.br_cc(CC_NE, "fcp_hi2")
    a.addi(R_V1, 63, 4)
    a.label("fcp_hi2")
    a.movl(R_V2, _abs(FOP_TAB))
    a.shladd(R_V1, R_V1, R_V2, 2)
    a.ld32_cms(R_M5, R_V1)
    a.testi(R_M5, OPF_SD)
    a.br_cc(CC_E, "main_loop")
    a.andi(R_M5, R_M5, 15)
    a.shri(R_M1, R_T2, 2)
    a.andi(R_M1, R_M1, 1)
    a.addi(R_M1, R_M1, 1)
    a.label("fcp_ok")
    a.cmpi(R_M5, OP_UNIMP)
    a.br_cc(CC_E, "main_loop")
    a.shri(R_V0, R_M0, 7)
    a.andi(R_V0, R_V0, 7)
    _slot_of_fp(a, R_M2, R_V0)
    rf(15, R_V0)
    a.shri(R_A1, R_V0, 24)
    a.movl(R_A0, _abs(FP_FRAME + 88))  # ETEMP
    a.movl(R_A2, _abs(FT_SRC))
    a.call("f_from_frame")
    a.movl(R_T0, _abs(FP_FRAME))
    rf(17, R_V0)
    a.shri(R_A1, R_V0, 24)
    a.movl(R_A0, _abs(FP_FRAME + 76))  # FPTEMP
    a.movl(R_A2, _abs(FT_DST))
    a.call("f_from_frame")
    a.movl(R_M4, _abs(FT_SRC))
    a.movl(R_M3, _abs(FT_DST))
    a.ld_st(R4_IPC, OFF4_FPIAR)        # completion does not move FPIAR
    a.br("fa_op")


# =============================================================================
# FMOVE FPn,<ea> (opclass 3)
# =============================================================================


def _emit_fmove_out(a: M68k040Asm) -> None:
    # M3 = size code, M4 = &FP[src], T0 = mode, T1 = reg, T3 = byte count, T5 = <ea> address
    a.label("fmove_out")
    a.shri(R_M3, R_M0, 10)
    a.andi(R_M3, R_M3, 7)
    a.shri(R_T0, R_M0, 7)
    a.andi(R_T0, R_T0, 7)
    _slot_of_fp(a, R_M4, R_T0)
    a.shli(R_V0, R_M3, 2)
    a.movl(R_V1, 0xC182CC44)           # L4 S4 X12 P12 W2 D8 B1 P12
    a.srl(R_T3, R_V1, R_V0)
    a.andi(R_T3, R_T3, 15)
    _mode_reg(a, R_T0, R_T1)
    a.addi(R_T5, 63, 0)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "fmo_m1")
    for sc in (2, 3, 5, 7):
        a.cmpi(R_M3, sc)
        a.br_cc(CC_E, "illegal_abort")
    a.br("fmo_ea_ok")
    a.label("fmo_m1")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "fmo_ea")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_AE, "illegal_abort")
    a.label("fmo_ea")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_T3)
    a.call("ea_decode")
    a.mov(R_T5, R_EA_ADDR)
    a.label("fmo_ea_ok")
    a.cmpi(R_M3, 3)
    a.br_cc(CC_E, "fmo_packed")
    a.cmpi(R_M3, 7)
    a.br_cc(CC_NE, "fmo_conv")
    a.label("fmo_packed")
    a.addi(R_T3, 63, 4)
    a.addi(R_T2, 63, 0)
    a.br("f_unsupp")

    a.label("fmo_conv")
    _ldx(a, R_M4, R_V3, R_V4, R_V5)
    a.call("fx_unsupp")                # denormal / unnormal source: FPSP converts and stores
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fmo_packed")
    a.cmpi(R_M3, 2)
    a.br_cc(CC_NE, "fmo_nx")
    a.shli(R_T2, R_V3, 16)             # .X: raw 96-bit image
    a.mov(R_T4, R_V4)
    a.mov(R_T1, R_V5)
    a.br("fmo_write")
    a.label("fmo_nx")
    a.cmpi(R_M3, 1)
    a.br_cc(CC_E, "fmo_ieee")
    a.cmpi(R_M3, 5)
    a.br_cc(CC_E, "fmo_ieee")

    # ---- integer (L/W/B): round per FPCR, saturate (NaN/Inf/overflow) ----
    a.andl(R_V0, R_V3, 0x7FFF)
    a.cmpl(R_V0, 0x403E)               # |x| >= 2^63 (or Inf/NaN): saturate by sign
    a.br_cc(CC_AE, "fmo_sat")
    a.movl(R_V0, _abs(FT_A))
    _stx(a, R_V0, R_V3, R_V4, R_V5)
    a.addi(R_M1, 63, 0)
    a.call("f_cw")
    _hw_regs(a, FT_A, None)
    a.movl(R_V2, _abs(FT_TMP))
    a.fldcr_cms(R_T4)
    a.fld80_cms(0, R_V0, R_V1)
    a.fe2x(1, 0)
    a.fist64_cms(R_V2, 1)
    a.addi(R_V3, R_V2, 4)
    a.ld32_cms(R_T2, R_V2)             # low 32
    a.ld32_cms(R_V1, R_V3)             # high 32
    a.srai(R_V0, R_T2, 31)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "fmo_sat_hi")       # does not fit in int32
    a.br("fmo_range")
    a.label("fmo_sat_hi")
    a.mov(R_V3, R_V1)
    a.shri(R_V3, R_V3, 16)             # sign in bit 15 like `se`
    a.label("fmo_sat")
    a.testl(R_V3, 0x8000)
    a.br_cc(CC_NE, "fmo_satn")
    a.movl(R_T2, 0x7FFFFFFF)
    a.br("fmo_range")
    a.label("fmo_satn")
    a.movl(R_T2, 0x80000000)
    a.label("fmo_range")               # T2 = int32 -> clamp to W/B range
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "fmo_iw")
    a.cmpi(R_M3, 4)
    a.br_cc(CC_NE, "fmo_rb")
    a.movl(R_V0, 0x7FFF)
    a.movl(R_V1, 0xFFFF8000)
    a.br("fmo_clamp")
    a.label("fmo_rb")
    a.movl(R_V0, 0x7F)
    a.movl(R_V1, 0xFFFFFF80)
    a.label("fmo_clamp")
    a.cmp(R_T2, R_V0)
    a.br_cc(CC_G, "fmo_chi")
    a.cmp(R_T2, R_V1)
    a.br_cc(CC_L, "fmo_clo")
    a.br("fmo_iw")
    a.label("fmo_chi")
    a.mov(R_T2, R_V0)
    a.br("fmo_iw")
    a.label("fmo_clo")
    a.mov(R_T2, R_V1)
    a.label("fmo_iw")
    a.br("fmo_write")

    # ---- single / double: FE2S / FE2D (rounding per FPCR), then FST. The converted value stays
    # in extended form in the register; only FST (0x084) packs it (quirks doc 2.6). FIST (0x08C)
    # would store the raw mantissa: 1.0 -> 8000000000000000. ----
    a.label("fmo_ieee")
    _canon_inf(a, R_V3, R_V4, "fmo")
    a.movl(R_V0, _abs(FT_A))
    _stx(a, R_V0, R_V3, R_V4, R_V5)
    a.addi(R_M1, 63, 0)
    a.call("f_cw")
    a.cmpi(R_M3, 5)
    a.br_cc(CC_E, "fmo_d")
    _hw_regs(a, FT_A, None)
    a.movl(R_V2, _abs(FT_TMP))
    a.fldcr_cms(R_T4)
    a.fld80_cms(0, R_V0, R_V1)
    a.fe2s(1, 0)
    a.fst32_cms(R_V2, 1)
    a.ld32_cms(R_T2, R_V2)
    a.br("fmo_write")
    a.label("fmo_d")
    _hw_regs(a, FT_A, None)
    a.movl(R_V2, _abs(FT_TMP))
    a.fldcr_cms(R_T4)
    a.fld80_cms(0, R_V0, R_V1)
    a.fe2d(1, 0)
    a.fst64_cms(R_V2, 1)
    a.addi(R_V3, R_V2, 4)
    a.ld32_cms(R_T4, R_V2)             # low word (written second)
    a.ld32_cms(R_T2, R_V3)             # high word (written first)

    # ---- write T3 bytes: T2 = first (most significant) word, T4 = second, T1 = third ----
    a.label("fmo_write")
    _mode_reg(a, R_T0, R_V5)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "fmo_wmem")
    a.read_d(R_V0, R_V5)               # Dn: L/S full, W/B merge
    a.cmpi(R_T3, 2)
    a.br_cc(CC_A, "fmo_wd")
    a.br_cc(CC_E, "fmo_ww")
    a.andl(R_V0, R_V0, 0xFFFFFF00)
    a.andl(R_T2, R_T2, 0xFF)
    a.br("fmo_wd_or")
    a.label("fmo_ww")
    a.andl(R_V0, R_V0, 0xFFFF0000)
    a.andl(R_T2, R_T2, 0xFFFF)
    a.label("fmo_wd_or")
    a.or_(R_T2, R_T2, R_V0)
    a.label("fmo_wd")
    a.write_d_full(R_V5, R_T2)
    a.br("fmo_done")
    a.label("fmo_wmem")
    a.mov(R_A0, R_T5)
    a.mov(R_A1, R_T2)
    a.cmpi(R_T3, 2)
    a.br_cc(CC_A, "fmo_w4")
    a.br_cc(CC_E, "fmo_w2")
    a.call("mem_w8")
    a.br("fmo_done")
    a.label("fmo_w2")
    a.call("mem_w16")
    a.br("fmo_done")
    a.label("fmo_w4")
    a.call("mem_w32")
    a.cmpi(R_T3, 4)
    a.br_cc(CC_E, "fmo_done")
    a.addi(R_A0, R_T5, 4)
    a.mov(R_A1, R_T4)
    a.call("mem_w32")
    a.cmpi(R_T3, 8)
    a.br_cc(CC_E, "fmo_done")
    a.addi(R_A0, R_T5, 8)
    a.mov(R_A1, R_T1)
    a.call("mem_w32")
    a.label("fmo_done")
    a.ld_st(R_V1, OFF4_FPSR)           # condition codes unaffected; EXC byte cleared
    a.andl(R_V1, R_V1, 0xFFFF00FF)
    a.st_st(OFF4_FPSR, R_V1)
    a.br("f_done_iar")


# =============================================================================
# FMOVE(M) control registers (opclass 4: <ea> -> regs, 5: regs -> <ea>)
# =============================================================================

_CTL = ((0x4, OFF4_FPCR, 0x0000FFF0), (0x2, OFF4_FPSR, 0x0FFFFFF8), (0x1, OFF4_FPIAR, 0xFFFFFFFF))


def _emit_fctl(a: M68k040Asm) -> None:
    # M1 = register mask (4 FPCR, 2 FPSR, 1 FPIAR), M2 = to-memory flag, M3 = count
    a.label("fctl")
    a.shri(R_M1, R_M0, 10)
    a.andi(R_M1, R_M1, 7)
    a.shri(R_M2, R_M0, 13)
    a.andi(R_M2, R_M2, 1)
    a.andi(R_M3, R_M1, 1)
    a.shri(R_V0, R_M1, 1)
    a.andi(R_V1, R_V0, 1)
    a.add(R_M3, R_M3, R_V1)
    a.shri(R_V0, R_M1, 2)
    a.add(R_M3, R_M3, R_V0)
    _mode_reg(a, R_T0, R_T1)
    a.cmpi(R_T0, 1)
    a.br_cc(CC_A, "fctl_mem")
    # Dn / An: exactly one register; An only for FPIAR
    a.cmpi(R_M3, 1)
    a.br_cc(CC_NE, "illegal_abort")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "fctl_rok")
    a.cmpi(R_M1, 1)
    a.br_cc(CC_NE, "illegal_abort")
    a.label("fctl_rok")
    a.shli(R_T2, R_T0, 3)
    a.add(R_T2, R_T2, R_T1)            # 0..15 register index
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "fctl_to_reg")
    a.shladd(R_TMP, R_T2, R_STATE, 2)
    a.ld32_cms(R_T3, R_TMP)
    for bit, off, mask in _CTL:
        a.cmpi(R_M1, bit)
        a.br_cc(CC_NE, f"fctl_rn{bit}")
        if mask != 0xFFFFFFFF:
            a.andl(R_T3, R_T3, mask)
        a.st_st(off, R_T3)
        a.br("main_loop")
        a.label(f"fctl_rn{bit}")
    a.br("main_loop")
    a.label("fctl_to_reg")
    for bit, off, _mask in _CTL:
        a.cmpi(R_M1, bit)
        a.br_cc(CC_NE, f"fctl_wn{bit}")
        a.ld_st(R_T3, off)
        a.br("fctl_wr")
        a.label(f"fctl_wn{bit}")
    a.label("fctl_wr")
    a.shladd(R_TMP, R_T2, R_STATE, 2)
    a.st32_cms(R_TMP, R_T3)
    a.br("main_loop")

    a.label("fctl_mem")
    a.shli(R_T3, R_M3, 2)              # byte count
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "fctl_chk")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "fctl_chk7")
    a.cmpi(R_M2, 0)                    # #imm: to-memory or empty list -> illegal
    a.br_cc(CC_NE, "illegal_abort")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "illegal_abort")
    a.mov(R_T5, R_PC)
    a.add(R_PC, R_PC, R_T3)
    a.br("fctl_xfer")
    a.label("fctl_chk7")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "fctl_ea")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_AE, "illegal_abort")
    a.br("fctl_ea")
    a.label("fctl_chk")
    a.cmpi(R_M3, 1)                    # single register: every memory mode (68040 UM / QEMU)
    a.br_cc(CC_E, "fctl_ea")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "fctl_chk_to")
    a.cmpi(R_T0, 4)                    # -(An) only for regs -> memory
    a.br_cc(CC_E, "illegal_abort")
    a.br("fctl_ea")
    a.label("fctl_chk_to")
    a.cmpi(R_T0, 3)                    # (An)+ only for memory -> regs
    a.br_cc(CC_E, "illegal_abort")
    a.label("fctl_ea")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_T3)
    a.call("ea_decode")
    a.mov(R_T5, R_EA_ADDR)
    a.label("fctl_xfer")
    for bit, off, mask in _CTL:
        a.testi(R_M1, bit)
        a.br_cc(CC_E, f"fctl_x{bit}")
        a.mov(R_A0, R_T5)
        a.cmpi(R_M2, 0)
        a.br_cc(CC_E, f"fctl_xr{bit}")
        a.ld_st(R_A1, off)
        a.call("mem_w32")
        a.br(f"fctl_xn{bit}")
        a.label(f"fctl_xr{bit}")
        a.call("mem_r32")
        if mask != 0xFFFFFFFF:
            a.andl(R_V0, R_V0, mask)
        a.st_st(off, R_V0)
        a.label(f"fctl_xn{bit}")
        a.addi(R_T5, R_T5, 4)
        a.label(f"fctl_x{bit}")
    a.br("main_loop")


# =============================================================================
# FMOVEM data registers (opclass 6 / 7)
# =============================================================================


def _emit_fmovem(a: M68k040Asm) -> None:
    # M1 = register mask, M2 = to-memory flag, M4 = &FP slot, M5 = mask bit, T3 = address
    a.label("fmovem")
    a.shri(R_M2, R_M0, 13)
    a.andi(R_M2, R_M2, 1)
    a.shri(R_T4, R_M0, 11)
    a.andi(R_T4, R_T4, 3)              # 0 static -(An), 1 dynamic -(An), 2 static, 3 dynamic
    _mode_reg(a, R_T0, R_T1)
    a.cmpi(R_T0, 4)
    a.br_cc(CC_E, "fmm_isp")
    a.testi(R_T4, 2)                   # not -(An): must be a postincrement/control list
    a.br_cc(CC_E, "illegal_abort")
    a.br("fmm_chk")
    a.label("fmm_isp")
    a.testi(R_T4, 2)
    a.br_cc(CC_NE, "illegal_abort")
    a.label("fmm_chk")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_BE, "illegal_abort")
    a.cmpi(R_T0, 3)
    a.br_cc(CC_NE, "fmm_c2")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "illegal_abort")
    a.label("fmm_c2")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "fmm_c3")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "fmm_c3")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_AE, "illegal_abort")
    a.label("fmm_c3")
    a.andl(R_M1, R_M0, 0xFF)
    a.testi(R_T4, 1)
    a.br_cc(CC_E, "fmm_static")
    a.shri(R_V0, R_M0, 4)
    a.andi(R_V0, R_V0, 7)
    a.read_d(R_M1, R_V0)
    a.andl(R_M1, R_M1, 0xFF)
    a.label("fmm_static")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_BE, "fmm_an")           # (An)+ / -(An): base = An
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.addi(R_A2, 63, 4)
    a.call("ea_decode")
    a.mov(R_T3, R_EA_ADDR)
    a.br("fmm_go")
    a.label("fmm_an")
    a.read_a(R_T3, R_T1)
    a.label("fmm_go")
    a.addi(R_M5, 63, 0x40)
    a.add(R_M5, R_M5, R_M5)            # 0x80
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "fmm_post")

    # -(An): FP7..FP0 (mask bit n = FPn), stored downwards
    a.movl(R_M4, _abs(OFF4_FP0 + 16 * 7))
    a.label("fmm_pd_lp")
    a.and_(R_V0, R_M1, R_M5)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "fmm_pd_nx")
    a.addi(R_T3, R_T3, -12)
    a.call("fmm_store")
    a.label("fmm_pd_nx")
    a.addi(R_M4, R_M4, -16)
    a.shri(R_M5, R_M5, 1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fmm_pd_lp")
    a.write_a(R_T1, R_T3)
    a.br("main_loop")

    # control / (An)+: FP0..FP7 (mask bit 7 = FP0), ascending
    a.label("fmm_post")
    a.movl(R_M4, _abs(OFF4_FP0))
    a.label("fmm_po_lp")
    a.and_(R_V0, R_M1, R_M5)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "fmm_po_nx")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "fmm_po_ld")
    a.call("fmm_store")
    a.br("fmm_po_adv")
    a.label("fmm_po_ld")
    a.mov(R_A0, R_T3)
    a.call("mem_r32")
    a.shri(R_T5, R_V0, 16)
    a.addi(R_A0, R_T3, 4)
    a.call("mem_r32")
    a.mov(R_T4, R_V0)
    a.addi(R_A0, R_T3, 8)
    a.call("mem_r32")
    _stx(a, R_M4, R_T5, R_T4, R_V0)
    a.label("fmm_po_adv")
    a.addi(R_T3, R_T3, 12)
    a.label("fmm_po_nx")
    a.addi(R_M4, R_M4, 16)
    a.shri(R_M5, R_M5, 1)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "fmm_po_lp")
    a.cmpi(R_T0, 3)
    a.br_cc(CC_NE, "main_loop")
    a.write_a(R_T1, R_T3)
    a.br("main_loop")

    # fmm_store(M4 = &FP slot, T3 = address): 96-bit extended image (clobbers T4, T5)
    a.label("fmm_store")
    a.push_lr(R_LR)
    _ldx(a, R_M4, R_V3, R_V4, R_V5)
    a.mov(R_T4, R_V4)
    a.mov(R_T5, R_V5)
    a.shli(R_A1, R_V3, 16)
    a.mov(R_A0, R_T3)
    a.call("mem_w32")
    a.addi(R_A0, R_T3, 4)
    a.mov(R_A1, R_T4)
    a.call("mem_w32")
    a.addi(R_A0, R_T3, 8)
    a.mov(R_A1, R_T5)
    a.call("mem_w32")
    a.pop_lr_ret()


# =============================================================================
# FScc / FDBcc / FTRAPcc (F2xx type 1), FBcc (type 2/3)
# =============================================================================


def _emit_cc_ops(a: M68k040Asm) -> None:
    a.label("fcc_group")
    a.call("fetch16")
    a.andi(R_M1, R_V0, 0x3F)
    a.cmpi(R_M1, 32)
    a.br_cc(CC_AE, "linef_abort")
    _mode_reg(a, R_T0, R_T1)
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "fdbcc")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "fscc")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_B, "fscc")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_A, "illegal_abort")
    # FTRAPcc: 2 = .W operand, 3 = .L operand, 4 = none
    a.br_cc(CC_E, "ftrap_go")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "ftrap_l")
    a.call("fetch16")
    a.br("ftrap_go")
    a.label("ftrap_l")
    a.call("fetch32")
    a.label("ftrap_go")
    a.st_st(OFF4_FPIAR, R4_IPC)
    a.call("f_cond")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "main_loop")
    a.addi(R_A0, 63, 7)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")

    # ---- FDBcc Dn,<label> ----
    a.label("fdbcc")
    a.mov(R_T3, R_PC)
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.add(R_T3, R_T3, R_V0)            # target
    a.st_st(OFF4_FPIAR, R4_IPC)
    a.call("f_cond")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "main_loop")
    a.read_d(R_T2, R_T1)
    a.addi(R_V1, R_T2, -1)
    a.andl(R_V1, R_V1, 0xFFFF)
    a.andl(R_T2, R_T2, 0xFFFF0000)
    a.or_(R_T2, R_T2, R_V1)
    a.cmpl(R_V1, 0xFFFF)
    a.br_cc(CC_E, "fdb_fall")
    a.testi(R_T3, 1)
    a.br_cc(CC_NE, "f_odd_target")
    a.mov(R_PC, R_T3)
    a.label("fdb_fall")
    a.write_d_full(R_T1, R_T2)
    a.br("main_loop")

    a.label("f_odd_target")            # T3 = odd branch target: address error, PC = instruction
    a.st_st(OFF4_EXC_ADDR, R_T3)
    a.addi(R_A0, 63, 3)
    a.addi(R_A1, 63, 2)
    a.br("exc_abort")

    # ---- FScc <ea> ----
    a.label("fscc")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.addi(R_A2, 63, 1)
    a.call("ea_decode")
    a.st_st(OFF4_FPIAR, R4_IPC)
    a.call("f_cond")
    a.addi(R_T2, 63, 0)
    a.sub(R_T2, R_T2, R_V0)            # 0 / -1
    a.andl(R_T2, R_T2, 0xFF)
    a.cmpi(R_EA_KIND, 0)
    a.br_cc(CC_NE, "fscc_mem")
    a.read_d(R_V0, R_EA_ADDR)
    a.andl(R_V0, R_V0, 0xFFFFFF00)
    a.or_(R_V0, R_V0, R_T2)
    a.write_d_full(R_EA_ADDR, R_V0)
    a.br("main_loop")
    a.label("fscc_mem")
    a.mov(R_A0, R_EA_ADDR)
    a.mov(R_A1, R_T2)
    a.call("mem_w8")
    a.br("main_loop")

    # ---- FBcc.W / FBcc.L (FNOP = FBF.W *+2) ----
    a.label("fbcc")
    a.andi(R_M1, R_INSN, 0x3F)
    a.mov(R_T3, R_PC)
    a.testi(R_INSN, 0x40)
    a.br_cc(CC_NE, "fbcc_l")
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.br("fbcc_go")
    a.label("fbcc_l")
    a.call("fetch32")
    a.label("fbcc_go")
    a.add(R_T3, R_T3, R_V0)
    a.cmpi(R_M1, 32)
    a.br_cc(CC_AE, "linef_abort")
    a.call("f_cond")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "main_loop")
    a.testi(R_T3, 1)
    a.br_cc(CC_NE, "f_odd_target")
    a.mov(R_PC, R_T3)
    a.br("main_loop")


# =============================================================================
# FSAVE / FRESTORE (F3xx, privileged)
# =============================================================================


def _emit_save_restore(a: M68k040Asm) -> None:
    a.label("fpu_save_restore")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 7)
    _mode_reg(a, R_T1, R_T2)
    a.cmpi(R_T0, 5)
    a.br_cc(CC_E, "frestore")
    a.br_cc(CC_A, "linef_abort")

    # ---- FSAVE <ea>: modes (An), -(An), (d16,An), (d8,An,Xn), abs ----
    a.cmpi(R_T1, 1)
    a.br_cc(CC_BE, "illegal_abort")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_NE, "fsv_ok")
    a.cmpi(R_T2, 2)
    a.br_cc(CC_AE, "illegal_abort")
    a.label("fsv_ok")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_E, "fsv_pd")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_T2)
    a.addi(R_A2, 63, 4)
    a.call("ea_decode")
    a.mov(R_T3, R_EA_ADDR)
    a.label("fsv_pd")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.ld_st(R_T4, FP_PEND)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_NE, "fsv_len")
    a.addi(R_T4, 63, 4)
    a.label("fsv_len")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "fsv_wr")
    a.read_a(R_T3, R_T2)
    a.sub(R_T3, R_T3, R_T4)
    a.label("fsv_wr")
    a.ld_st(R_V0, FP_PEND)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fsv_frame")
    a.mov(R_A0, R_T3)
    a.movl(R_A1, 0x41000000)           # idle frame
    a.call("mem_w32")
    a.br("fsv_done")
    a.label("fsv_frame")
    a.addi(R_T5, 63, 0)
    a.label("fsv_lp")
    a.movl(R_V0, _abs(FP_FRAME))
    a.add(R_V0, R_V0, R_T5)
    a.ld32_cms(R_A1, R_V0)
    a.add(R_A0, R_T3, R_T5)
    a.call("mem_w32")
    a.addi(R_T5, R_T5, 4)
    a.cmp(R_T5, R_T4)
    a.br_cc(CC_B, "fsv_lp")
    a.label("fsv_done")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "fsv_np")
    a.write_a(R_T2, R_T3)
    a.label("fsv_np")
    a.addi(R_V0, 63, 0)
    a.st_st(FP_PEND, R_V0)
    a.br("main_loop")

    # ---- FRESTORE <ea>: modes (An), (An)+, (d16,An), (d8,An,Xn), abs, PC-relative ----
    a.label("frestore")
    a.addi(R_M4, 63, 0)                # 1 = BUSY frame restored -> complete the instruction
    a.cmpi(R_T1, 1)
    a.br_cc(CC_BE, "illegal_abort")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_E, "illegal_abort")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_NE, "frs_ok")
    a.cmpi(R_T2, 4)
    a.br_cc(CC_AE, "illegal_abort")
    a.label("frs_ok")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "frs_pi")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_T2)
    a.addi(R_A2, 63, 4)
    a.call("ea_decode")
    a.mov(R_T3, R_EA_ADDR)
    a.br("frs_priv")
    a.label("frs_pi")
    a.read_a(R_T3, R_T2)
    a.label("frs_priv")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.mov(R_A0, R_T3)
    a.call("mem_r32")
    a.mov(R_T5, R_V0)                  # header
    a.shri(R_V1, R_T5, 24)             # version
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "frs_nn")
    a.call("fpu_reset_regs")           # null frame: FPU reset
    a.addi(R_T4, 63, 4)
    a.br("frs_done")
    a.label("frs_nn")
    a.andl(R_V1, R_V1, 0xF0)
    a.cmpl(R_V1, 0x40)
    a.br_cc(CC_NE, "frs_fmt")
    a.shri(R_V2, R_T5, 16)
    a.andl(R_V2, R_V2, 0xFF)           # frame size
    a.addi(R_T4, R_V2, 4)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "frs_idle")
    for sz in (0x28, 0x30, 0x60):
        a.cmpi(R_V2, sz)
        a.br_cc(CC_E, "frs_copy")
    a.label("frs_fmt")
    a.addi(R_A0, 63, 14)               # format error
    a.addi(R_A1, 63, 0)
    a.br("exc_abort")
    a.label("frs_idle")
    a.addi(R_V0, 63, 0)
    a.st_st(FP_PEND, R_V0)
    a.br("frs_done")
    a.label("frs_copy")
    a.addi(R_M5, 63, 0)
    a.addi(R_M4, 63, 0)
    a.label("frs_lp")
    a.add(R_A0, R_T3, R_M5)
    a.call("mem_r32")
    a.movl(R_V1, _abs(FP_FRAME))
    a.add(R_V1, R_V1, R_M5)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_M5, R_M5, 4)
    a.cmp(R_M5, R_T4)
    a.br_cc(CC_B, "frs_lp")
    a.cmpi(R_T4, BUSY_FRAME_LEN)
    a.br_cc(CC_E, "frs_busy")
    a.st_st(FP_PEND, R_T4)
    a.br("frs_done")
    a.label("frs_busy")                # BUSY frame: complete the instruction, nothing pending
    a.addi(R_V0, 63, 0)
    a.st_st(FP_PEND, R_V0)
    a.addi(R_M4, 63, 1)
    a.label("frs_done")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "frs_fin")
    a.add(R_T3, R_T3, R_T4)
    a.write_a(R_T2, R_T3)
    a.label("frs_fin")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "f_complete")
    a.br("main_loop")


__all__ = ["emit_040_fpu", "fcc_masks", "fcw_table"]
