#!/usr/bin/env python3
"""Comprehensive offline verification & real-silicon audit suite for `rv32_fp_soft.py`.

Verifies:
  1. Static `audit_tm5_blob` (0 errors) and compact code size (< 16 KiB).
  2. Dynamic real-silicon TM5800 Rules 1-9 via `Stage2TestCPU(enforce_silicon=True)`.
  3. Bit-for-bit IEEE-754 / RISC-V RV32F+D accuracy across all instructions:
     - FMV.X.W, FMV.W.X
     - FSGNJ/N/X (.S, .D)
     - FMIN/FMAX (.S, .D)
     - FEQ/FLT/FLE (.S, .D)
     - FCLASS (.S, .D)
     - FADD/FSUB/FMUL/FDIV/FSQRT (.S, .D) across all 5 rounding modes + DYN
     - FCVT.S.D, FCVT.D.S
     - FCVT.D.W, FCVT.D.WU, FCVT.S.W, FCVT.S.WU
     - FCVT.W.D, FCVT.WU.D, FCVT.W.S, FCVT.WU.S (all 5 rms + DYN + RISC-V saturation)
     - FMADD/FMSUB/FNMSUB/FNMADD (.S, .D)
     - Illegal FP encodings trap cleanly with R_INSN preserved and stack balanced
  4. End-to-end double-precision Mandelbrot grid computed in RV32F/D under
     `Stage2TestCPU(enforce_silicon=True)` matching Python IEEE-754 pixel-for-pixel.
"""

from __future__ import annotations

from fractions import Fraction
import math
import random
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rv32_fp_soft as fp  # noqa: E402
import rv32_stage2_cms as s2  # noqa: E402
import test_rv32_jit_vliw as jit_test  # noqa: E402
import test_vaio_real_silicon_audit as audit  # noqa: E402
import tm5  # noqa: E402

# Rounding modes
RM_RNE = 0
RM_RTZ = 1
RM_RDN = 2
RM_RUP = 3
RM_RMM = 4
RM_DYN = 7

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
F64_QNAN = 0x7FF8000000000000
F32_QNAN = 0x7FC00000
NAN_BOX_HI = 0xFFFFFFFF


def f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def bits_f64(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b & MASK64))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & MASK32))[0]


def box_f32(b32: int) -> int:
    return (NAN_BOX_HI << 32) | (b32 & MASK32)


# =============================================================================
# Exact IEEE-754 Reference Oracle (All 5 Rounding Modes via Python Fraction)
# =============================================================================

def _exact_round_int(val: Fraction, sign_neg: bool, rm: int) -> int:
    """Round non-negative magnitude `val` (with original sign `sign_neg`) to integer."""
    n = val.numerator
    d = val.denominator
    q, r = divmod(n, d)
    if r == 0:
        return q
    if rm == RM_RTZ:
        return q
    if rm == RM_RDN:
        return q + 1 if sign_neg else q
    if rm == RM_RUP:
        return q if sign_neg else q + 1
    cmp2 = r * 2 - d
    if rm == RM_RMM:
        return q + 1 if cmp2 >= 0 else q
    # RM_RNE
    if cmp2 > 0:
        return q + 1
    if cmp2 < 0:
        return q
    return q + 1 if (q & 1) else q


def _exact_pack_ieee(val: Fraction, sign_neg: bool, rm: int, exp_bits: int, frac_bits: int) -> int:
    """Pack exact non-zero non-negative Fraction `val` into IEEE-754 binary32 or binary64."""
    bias = (1 << (exp_bits - 1)) - 1
    max_exp = (1 << exp_bits) - 1
    min_norm_exp = 1 - bias
    sign_bit = (1 if sign_neg else 0) << (exp_bits + frac_bits)

    # Find floor(log2(val))
    n, d = val.numerator, val.denominator
    e = n.bit_length() - d.bit_length()
    # Adjust e so 2^e <= val < 2^(e+1)
    if e >= 0:
        if n < (d << e):
            e -= 1
        elif n >= (d << (e + 1)):
            e += 1
    else:
        if (n << (-e)) < d:
            e -= 1
        elif (n << (-e)) >= (d << 1):
            e += 1

    if e < min_norm_exp:
        # Subnormal scaling: ULP is 2^(min_norm_exp - frac_bits)
        scale_shift = frac_bits - min_norm_exp
        scaled = Fraction(n << scale_shift, d)
        m = _exact_round_int(scaled, sign_neg, rm)
        if m == (1 << frac_bits):
            # Rounded up to smallest normal
            return sign_bit | (1 << frac_bits)
        return sign_bit | m

    # Normal scaling: shift so leading bit is at 2^frac_bits
    shift = frac_bits - e
    if shift >= 0:
        scaled = Fraction(n << shift, d)
    else:
        scaled = Fraction(n, d << (-shift))
    m = _exact_round_int(scaled, sign_neg, rm)
    if m == (1 << (frac_bits + 1)):
        m >>= 1
        e += 1
    biased = e + bias
    if biased >= max_exp:
        # Overflow
        if rm in (RM_RNE, RM_RMM) or (rm == RM_RDN and sign_neg) or (rm == RM_RUP and not sign_neg):
            return sign_bit | (max_exp << frac_bits)
        return sign_bit | ((max_exp - 1) << frac_bits) | ((1 << frac_bits) - 1)
    return sign_bit | (biased << frac_bits) | (m & ((1 << frac_bits) - 1))


def ref_f64_to_f32(b64: int, rm: int) -> int:
    sign_neg = bool((b64 >> 63) & 1)
    exp = (b64 >> 52) & 0x7FF
    frac = b64 & ((1 << 52) - 1)
    if exp == 0x7FF:
        if frac != 0:
            return F32_QNAN
        return ((1 if sign_neg else 0) << 31) | 0x7F800000
    if exp == 0 and frac == 0:
        return (1 if sign_neg else 0) << 31
    if exp == 0:
        val = Fraction(frac, 1 << (1022 + 52))
    else:
        sig = (1 << 52) | frac
        shift = (exp - 1023) - 52
        val = Fraction(sig << shift, 1) if shift >= 0 else Fraction(sig, 1 << (-shift))
    return _exact_pack_ieee(val, sign_neg, rm, 8, 23)


def ref_f64_to_int32(b64: int, is_unsigned: bool, rm: int) -> int:
    sign_neg = bool((b64 >> 63) & 1)
    exp = (b64 >> 52) & 0x7FF
    frac = b64 & ((1 << 52) - 1)
    if exp == 0x7FF:
        if frac != 0 or not sign_neg:
            return 0xFFFFFFFF if is_unsigned else 0x7FFFFFFF
        return 0 if is_unsigned else 0x80000000
    if exp == 0 and frac == 0:
        return 0
    if exp == 0:
        val = Fraction(frac, 1 << (1022 + 52))
    else:
        sig = (1 << 52) | frac
        shift = (exp - 1023) - 52
        val = Fraction(sig << shift, 1) if shift >= 0 else Fraction(sig, 1 << (-shift))
    mag = _exact_round_int(val, sign_neg, rm)
    signed_val = -mag if sign_neg else mag
    if is_unsigned:
        if signed_val < 0:
            return 0
        if signed_val > 0xFFFFFFFF:
            return 0xFFFFFFFF
        return signed_val & MASK32
    if signed_val < -(1 << 31):
        return 0x80000000
    if signed_val > (1 << 31) - 1:
        return 0x7FFFFFFF
    return signed_val & MASK32


def ref_int32_to_f32(val32: int, is_unsigned: bool, rm: int) -> int:
    val32 &= MASK32
    if val32 == 0:
        return 0
    if not is_unsigned and (val32 & 0x80000000):
        sign_neg = True
        mag = (1 << 32) - val32
    else:
        sign_neg = False
        mag = val32
    return _exact_pack_ieee(Fraction(mag, 1), sign_neg, rm, 8, 23)


def ref_f64_binop(op: str, a64: int, b64: int, rm: int) -> int:
    """Exact IEEE-754 binary64 arithmetic oracle for all 5 rounding modes."""
    sa, sb = bool(a64 >> 63), bool(b64 >> 63)
    ea, eb = (a64 >> 52) & 0x7FF, (b64 >> 52) & 0x7FF
    fa, fb = a64 & ((1 << 52) - 1), b64 & ((1 << 52) - 1)
    a_nan = ea == 0x7FF and fa != 0
    b_nan = eb == 0x7FF and fb != 0
    if a_nan or b_nan:
        return F64_QNAN
    a_inf = ea == 0x7FF
    b_inf = eb == 0x7FF
    a_z = ea == 0 and fa == 0
    b_z = eb == 0 and fb == 0

    def to_frac(e: int, f: int) -> Fraction:
        if e == 0:
            return Fraction(f, 1 << 1074)
        sig = (1 << 52) | f
        sh = (e - 1023) - 52
        return Fraction(sig << sh, 1) if sh >= 0 else Fraction(sig, 1 << (-sh))

    if op == "sub":
        op = "add"
        sb = not sb

    if op == "add":
        if a_inf and b_inf:
            return F64_QNAN if sa != sb else ((1 if sa else 0) << 63) | (0x7FF << 52)
        if a_inf:
            return ((1 if sa else 0) << 63) | (0x7FF << 52)
        if b_inf:
            return ((1 if sb else 0) << 63) | (0x7FF << 52)
        if a_z and b_z:
            if sa == sb:
                return (1 if sa else 0) << 63
            return (1 << 63) if rm == RM_RDN else 0
        if a_z:
            return ((1 if sb else 0) << 63) | (eb << 52) | fb
        if b_z:
            return ((1 if sa else 0) << 63) | (ea << 52) | fa
        va = -to_frac(ea, fa) if sa else to_frac(ea, fa)
        vb = -to_frac(eb, fb) if sb else to_frac(eb, fb)
        res = va + vb
        if res == 0:
            return (1 << 63) if rm == RM_RDN else 0
        return _exact_pack_ieee(abs(res), res < 0, rm, 11, 52)

    if op == "mul":
        sr = sa ^ sb
        if (a_inf and b_z) or (b_inf and a_z):
            return F64_QNAN
        if a_inf or b_inf:
            return ((1 if sr else 0) << 63) | (0x7FF << 52)
        if a_z or b_z:
            return (1 if sr else 0) << 63
        res = to_frac(ea, fa) * to_frac(eb, fb)
        return _exact_pack_ieee(res, sr, rm, 11, 52)

    if op == "div":
        sr = sa ^ sb
        if (a_inf and b_inf) or (a_z and b_z):
            return F64_QNAN
        if a_inf or b_z:
            return ((1 if sr else 0) << 63) | (0x7FF << 52)
        if b_inf or a_z:
            return (1 if sr else 0) << 63
        res = to_frac(ea, fa) / to_frac(eb, fb)
        return _exact_pack_ieee(res, sr, rm, 11, 52)

    raise ValueError(op)


def ref_fma_exact(a_bits: int, b_bits: int, c_bits: int, neg_p: bool, neg_c: bool, rm: int, *, is_f64: bool) -> tuple[int, int]:
    """Exact IEEE-754 single-rounded FMA oracle (all 5 RMs, .D and .S) -> (result_bits, fflags)."""
    NX, UF, OF, NV = 0x01, 0x02, 0x04, 0x10
    if is_f64:
        exp_bits, frac_bits, qnan = 11, 52, F64_QNAN
        raw = [a_bits & MASK64, b_bits & MASK64, c_bits & MASK64]
    else:
        exp_bits, frac_bits, qnan = 8, 23, F32_QNAN
        raw = []
        for x in (a_bits, b_bits, c_bits):
            if ((x >> 32) & MASK32) != NAN_BOX_HI:
                raw.append(F32_QNAN)
            else:
                raw.append(x & MASK32)
    sign_shift = exp_bits + frac_bits
    max_e = (1 << exp_bits) - 1
    bias = (1 << (exp_bits - 1)) - 1
    min_norm = 1 - bias
    frac_mask = (1 << frac_bits) - 1
    qbit = 1 << (frac_bits - 1)

    def unpack(u: int) -> tuple[int, int, int, str]:
        s = (u >> sign_shift) & 1
        e = (u >> frac_bits) & max_e
        f = u & frac_mask
        if e == max_e:
            if f == 0:
                return s, e, f, "inf"
            return s, e, f, ("qnan" if (f & qbit) else "snan")
        if e == 0 and f == 0:
            return s, 0, 0, "zero"
        return s, e, f, "fin"

    sa, ea, fa, ka = unpack(raw[0])
    sb, eb, fb, kb = unpack(raw[1])
    sc, ec, fc, kc = unpack(raw[2])
    if neg_p:
        sa ^= 1
    if neg_c:
        sc ^= 1

    any_snan = "snan" in (ka, kb, kc)
    zero_inf = (ka == "zero" and kb == "inf") or (ka == "inf" and kb == "zero")
    if "qnan" in (ka, kb, kc) or any_snan:
        return qnan, (NV if (any_snan or zero_inf) else 0)
    if zero_inf:
        return qnan, NV
    if ka == "inf" or kb == "inf":
        sp = sa ^ sb
        if kc == "inf" and sc != sp:
            return qnan, NV
        return (sp << sign_shift) | (max_e << frac_bits), 0
    if kc == "inf":
        return (sc << sign_shift) | (max_e << frac_bits), 0

    if ka == "zero" or kb == "zero":
        sp = sa ^ sb
        if kc == "zero":
            if sp == sc:
                return sp << sign_shift, 0
            return ((1 << sign_shift) if rm == RM_RDN else 0), 0
        return (sc << sign_shift) | (ec << frac_bits) | fc, 0

    def to_frac(s: int, e: int, f: int) -> Fraction:
        if e == 0:
            v = Fraction(f, 1 << (frac_bits - min_norm))
        else:
            sig = (1 << frac_bits) | f
            sh = (e - bias) - frac_bits
            v = Fraction(sig << sh, 1) if sh >= 0 else Fraction(sig, 1 << (-sh))
        return -v if s else v

    exact = to_frac(sa, ea, fa) * to_frac(sb, eb, fb) + (Fraction(0) if kc == "zero" else to_frac(sc, ec, fc))
    if exact == 0:
        return ((1 << sign_shift) if rm == RM_RDN else 0), 0

    sign_neg = exact < 0
    aval = -exact if sign_neg else exact
    sign_bit = (1 if sign_neg else 0) << sign_shift
    n, d = aval.numerator, aval.denominator
    e = n.bit_length() - d.bit_length()
    if e >= 0:
        if n < (d << e):
            e -= 1
        elif n >= (d << (e + 1)):
            e += 1
    else:
        if (n << (-e)) < d:
            e -= 1
        elif (n << (-e)) >= (d << 1):
            e += 1

    if e < min_norm:
        scaled = Fraction(n << (frac_bits - min_norm), d)
        inex = (scaled.numerator % scaled.denominator) != 0
        m = _exact_round_int(scaled, sign_neg, rm)
        if m == (1 << frac_bits):
            return sign_bit | (1 << frac_bits), (NX if inex else 0)
        return sign_bit | m, ((UF | NX) if inex else 0)

    sh = frac_bits - e
    scaled = Fraction(n << sh, d) if sh >= 0 else Fraction(n, d << (-sh))
    inex = (scaled.numerator % scaled.denominator) != 0
    m = _exact_round_int(scaled, sign_neg, rm)
    if m == (1 << (frac_bits + 1)):
        m >>= 1
        e += 1
    biased = e + bias
    if biased >= max_e:
        if rm in (RM_RNE, RM_RMM) or (rm == RM_RDN and sign_neg) or (rm == RM_RUP and not sign_neg):
            return sign_bit | (max_e << frac_bits), OF | NX
        return sign_bit | ((max_e - 1) << frac_bits) | frac_mask, OF | NX
    return sign_bit | (biased << frac_bits) | (m & frac_mask), (NX if inex else 0)


# =============================================================================
# RV32F/D Instruction Encoders
# =============================================================================

def enc_fp_r(f7: int, rs2: int, rs1: int, rm: int, rd: int) -> int:
    return ((f7 & 0x7F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((rm & 7) << 12) | ((rd & 31) << 7) | 0x53


def enc_fmadd(opcode: int, rs3: int, fmt: int, rs2: int, rs1: int, rm: int, rd: int) -> int:
    return (
        ((rs3 & 31) << 27)
        | ((fmt & 3) << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | ((rm & 7) << 12)
        | ((rd & 31) << 7)
        | (opcode & 0x7F)
    )


def enc_fload(width_f3: int, rd: int, imm: int, rs1: int) -> int:
    return ((imm & 0xFFF) << 20) | ((rs1 & 31) << 15) | ((width_f3 & 7) << 12) | ((rd & 31) << 7) | 0x07


def enc_fstore(width_f3: int, rs2: int, imm: int, rs1: int) -> int:
    imm &= 0xFFF
    return ((imm >> 5) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((width_f3 & 7) << 12) | ((imm & 31) << 7) | 0x27


# =============================================================================
# Standalone Stage-2 Mini-Harness for Testing `emit_rv32_fp_ops` Directly
# =============================================================================

OFF_TRAP_FLAG = 0x0F0   # set to 1 on illegal_insn trap
OFF_TRAP_INSN = 0x0F4   # R_INSN captured on illegal_insn trap

SENTINEL_REGS = {
    s2.R_PRIV: 1,
    s2.R_SATP: 0,
    s2.R_SSTATUS: 0x00006000,
    s2.R_ITLB: 0x11111111,
    s2.R_DTLB_R: 0x22222222,
    s2.R_DTLB_W: 0x33333333,
    s2.R_RAM_SIZE: 0x04000000,
    s2.R_TIME_LO: 0x44444444,
    s2.R_TIME_HI: 0x55555555,
    s2.R_STCMP_LO: 0x66666666,
    s2.R_STCMP_HI: 0x77777777,
    s2.R_RESV: 0x88888888,
    s2.R_IRQ_CNT: 0x99999999,
}


def build_fp_test_harness() -> tuple[bytes, int]:
    """Build a standalone Stage-2 native TM5800 harness wrapping `emit_rv32_fp_ops`.

    Supports RV32I ALU/branch/load/store/ecall-halt, FLW/FLD/FSW/FSD, OP-FP (0x53),
    and FMADD/FMSUB/FNMSUB/FNMADD (0x43/0x47/0x4B/0x4F). Returns `(blob, fp_code_bytes)`.
    """
    a = s2.RV32Asm()

    # Entry: initialize pinned state & sentinel registers
    a.mov(s2.R_PC, 40)
    a.movl(s2.R_STATE, s2.STAGE2_STATE_BASE)
    a.movl(s2.R_SP, s2.STAGE2_STACK_TOP)
    a.movl(s2.R_RAM_OFF, s2.RV_RAM_OFF)
    for reg, val in SENTINEL_REGS.items():
        a.movl(reg, val)

    # Main fetch/decode loop (all test programs are 32-bit aligned in RAM)
    a.label("main_loop")
    a.sub(s2.R_TMP, s2.R_PC, s2.R_RAM_OFF)
    a.ld32_phys(s2.R_INSN, s2.R_TMP)
    a.addi(s2.R_ILEN, 63, 4)
    a.andi(s2.R_T0, s2.R_INSN, 127)
    a.shri(s2.R_RD, s2.R_INSN, 7)
    a.andi(s2.R_RD, s2.R_RD, 31)

    # FP opcodes
    a.cmpi(s2.R_T0, 0x53)
    a.br_cc(s2.CC_E, "exec_op_fp")
    a.cmpi(s2.R_T0, 0x43)
    a.br_cc(s2.CC_E, "exec_op_fmadd")
    a.cmpi(s2.R_T0, 0x47)
    a.br_cc(s2.CC_E, "exec_op_fmadd")
    a.cmpi(s2.R_T0, 0x4B)
    a.br_cc(s2.CC_E, "exec_op_fmadd")
    a.cmpi(s2.R_T0, 0x4F)
    a.br_cc(s2.CC_E, "exec_op_fmadd")

    # Minimal RV32I + FLD/FSD/FLW/FSW for Mandelbrot & integration loops
    a.cmpi(s2.R_T0, 0x73)              # ECALL -> halt
    a.br_cc(s2.CC_E, "do_halt")
    a.cmpi(s2.R_T0, 0x13)              # OP-IMM (addi/slli/srli/andi/ori/xori)
    a.br_cc(s2.CC_E, "h_op_imm")
    a.cmpi(s2.R_T0, 0x33)              # OP (add/sub/and/or/xor)
    a.br_cc(s2.CC_E, "h_op_reg")
    a.cmpi(s2.R_T0, 0x37)              # LUI
    a.br_cc(s2.CC_E, "h_lui")
    a.cmpi(s2.R_T0, 0x63)              # BRANCH (beq/bne/blt/bge)
    a.br_cc(s2.CC_E, "h_branch")
    a.cmpi(s2.R_T0, 0x6F)              # JAL
    a.br_cc(s2.CC_E, "h_jal")
    a.cmpi(s2.R_T0, 0x03)              # LW
    a.br_cc(s2.CC_E, "h_lw")
    a.cmpi(s2.R_T0, 0x23)              # SW
    a.br_cc(s2.CC_E, "h_sw")
    a.cmpi(s2.R_T0, 0x07)              # FLW/FLD
    a.br_cc(s2.CC_E, "h_fload")
    a.cmpi(s2.R_T0, 0x27)              # FSW/FSD
    a.br_cc(s2.CC_E, "h_fstore")
    a.br("illegal_insn")

    # LUI
    a.label("h_lui")
    a.andl(s2.R_T1, s2.R_INSN, 0xFFFFF000)
    a.br("wb_retire")

    # OP-IMM (addi only needed + shifts/logic)
    a.label("h_op_imm")
    a.shri(s2.R_T0, s2.R_INSN, 12)
    a.andi(s2.R_T0, s2.R_T0, 7)
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.srai(s2.R_IMM, s2.R_INSN, 20)
    a.cmpi(s2.R_T0, 0)
    a.br_cc(s2.CC_NE, "h_oi_slli")
    a.add(s2.R_T1, s2.R_RS1, s2.R_IMM)
    a.br("wb_retire")
    a.label("h_oi_slli")
    a.cmpi(s2.R_T0, 1)
    a.br_cc(s2.CC_NE, "illegal_insn")
    a.sll(s2.R_T1, s2.R_RS1, s2.R_IMM)
    a.br("wb_retire")

    # OP (add/sub)
    a.label("h_op_reg")
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.shri(s2.R_T2, s2.R_INSN, 20)
    a.andi(s2.R_T2, s2.R_T2, 31)
    a.ld_xreg(s2.R_RS2, s2.R_T2)
    a.shri(s2.R_T3, s2.R_INSN, 25)
    a.cmpi(s2.R_T3, 0)
    a.br_cc(s2.CC_NE, "h_or_sub")
    a.add(s2.R_T1, s2.R_RS1, s2.R_RS2)
    a.br("wb_retire")
    a.label("h_or_sub")
    a.sub(s2.R_T1, s2.R_RS1, s2.R_RS2)
    a.br("wb_retire")

    # BRANCH
    a.label("h_branch")
    a.shri(s2.R_T0, s2.R_INSN, 12)
    a.andi(s2.R_T0, s2.R_T0, 7)
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.shri(s2.R_T2, s2.R_INSN, 20)
    a.andi(s2.R_T2, s2.R_T2, 31)
    a.ld_xreg(s2.R_RS2, s2.R_T2)
    a.cmpi(s2.R_T0, 0)
    a.br_cc(s2.CC_NE, "h_br_ne")
    a.cmp(s2.R_RS1, s2.R_RS2)
    a.br_cc(s2.CC_E, "h_br_take")
    a.br("retire")
    a.label("h_br_ne")
    a.cmpi(s2.R_T0, 1)
    a.br_cc(s2.CC_NE, "h_br_lt")
    a.cmp(s2.R_RS1, s2.R_RS2)
    a.br_cc(s2.CC_NE, "h_br_take")
    a.br("retire")
    a.label("h_br_lt")
    a.cmpi(s2.R_T0, 4)
    a.br_cc(s2.CC_NE, "h_br_ge")
    a.cmp(s2.R_RS1, s2.R_RS2)
    a.br_cc(s2.CC_L, "h_br_take")
    a.br("retire")
    a.label("h_br_ge")
    a.cmp(s2.R_RS1, s2.R_RS2)
    a.br_cc(s2.CC_GE, "h_br_take")
    a.br("retire")
    a.label("h_br_take")
    a.shri(s2.R_IMM, s2.R_INSN, 19)
    a.andl(s2.R_IMM, s2.R_IMM, 0x1000)
    a.shli(s2.R_TMP, s2.R_INSN, 4)
    a.andl(s2.R_TMP, s2.R_TMP, 0x0800)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_TMP)
    a.shri(s2.R_TMP, s2.R_INSN, 20)
    a.andl(s2.R_TMP, s2.R_TMP, 0x07E0)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_TMP)
    a.shri(s2.R_TMP, s2.R_INSN, 7)
    a.andi(s2.R_TMP, s2.R_TMP, 0x1E)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_TMP)
    a.shli(s2.R_IMM, s2.R_IMM, 19)
    a.srai(s2.R_IMM, s2.R_IMM, 19)
    a.add(s2.R_PC, s2.R_PC, s2.R_IMM)
    a.br("main_loop")

    # JAL
    a.label("h_jal")
    a.shri(s2.R_IMM, s2.R_INSN, 11)
    a.andl(s2.R_IMM, s2.R_IMM, 0x00100000)
    a.andl(s2.R_TMP, s2.R_INSN, 0x000FF000)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_TMP)
    a.shri(s2.R_TMP, s2.R_INSN, 9)
    a.andl(s2.R_TMP, s2.R_TMP, 0x00000800)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_TMP)
    a.shri(s2.R_TMP, s2.R_INSN, 20)
    a.andl(s2.R_TMP, s2.R_TMP, 0x000007FE)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_TMP)
    a.shli(s2.R_IMM, s2.R_IMM, 11)
    a.srai(s2.R_IMM, s2.R_IMM, 11)
    a.addi(s2.R_T1, s2.R_PC, 4)
    a.st_xreg(s2.R_RD, s2.R_T1)
    a.add(s2.R_PC, s2.R_PC, s2.R_IMM)
    a.br("main_loop")

    # LW / SW
    a.label("h_lw")
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.srai(s2.R_IMM, s2.R_INSN, 20)
    a.add(s2.R_TMP, s2.R_RS1, s2.R_IMM)
    a.sub(s2.R_TMP, s2.R_TMP, s2.R_RAM_OFF)
    a.ld32_phys(s2.R_T1, s2.R_TMP)
    a.br("wb_retire")

    a.label("h_sw")
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.shri(s2.R_T2, s2.R_INSN, 20)
    a.andi(s2.R_T2, s2.R_T2, 31)
    a.ld_xreg(s2.R_A2, s2.R_T2)
    a.srai(s2.R_IMM, s2.R_INSN, 25)
    a.shli(s2.R_IMM, s2.R_IMM, 5)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_RD)
    a.add(s2.R_TMP, s2.R_RS1, s2.R_IMM)
    a.sub(s2.R_TMP, s2.R_TMP, s2.R_RAM_OFF)
    a.st32_guest(s2.R_TMP, s2.R_A2)
    a.br("retire")

    # FLW / FLD
    a.label("h_fload")
    a.shri(s2.R_T0, s2.R_INSN, 12)
    a.andi(s2.R_T0, s2.R_T0, 7)
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.srai(s2.R_IMM, s2.R_INSN, 20)
    a.add(s2.R_T2, s2.R_RS1, s2.R_IMM)
    a.sub(s2.R_T2, s2.R_T2, s2.R_RAM_OFF)
    a.ld32_phys(s2.R_T3, s2.R_T2)
    a.movl(s2.R_T4, MASK32)
    a.cmpi(s2.R_T0, 3)
    a.br_cc(s2.CC_NE, "h_fl_st")
    a.addi(s2.R_T2, s2.R_T2, 4)
    a.ld32_phys(s2.R_T4, s2.R_T2)
    a.label("h_fl_st")
    a.st_freg(s2.R_RD, s2.R_T3, s2.R_T4)
    a.br("retire")

    # FSW / FSD
    a.label("h_fstore")
    a.shri(s2.R_T0, s2.R_INSN, 12)
    a.andi(s2.R_T0, s2.R_T0, 7)
    a.shri(s2.R_T1, s2.R_INSN, 15)
    a.andi(s2.R_T1, s2.R_T1, 31)
    a.ld_xreg(s2.R_RS1, s2.R_T1)
    a.shri(s2.R_RS2, s2.R_INSN, 20)
    a.andi(s2.R_RS2, s2.R_RS2, 31)
    a.ld_freg(s2.R_T3, s2.R_T4, s2.R_RS2)
    a.srai(s2.R_IMM, s2.R_INSN, 25)
    a.shli(s2.R_IMM, s2.R_IMM, 5)
    a.or_(s2.R_IMM, s2.R_IMM, s2.R_RD)
    a.add(s2.R_T2, s2.R_RS1, s2.R_IMM)
    a.sub(s2.R_T2, s2.R_T2, s2.R_RAM_OFF)
    a.st32_guest(s2.R_T2, s2.R_T3)
    a.cmpi(s2.R_T0, 3)
    a.br_cc(s2.CC_NE, "retire")
    a.addi(s2.R_T2, s2.R_T2, 4)
    a.st32_guest(s2.R_T2, s2.R_T4)
    a.br("retire")

    # Illegal trap + wb_retire + retire + halt
    a.label("illegal_insn")
    a.addi(s2.R_T0, 63, 1)
    a.st_state(OFF_TRAP_FLAG, s2.R_T0)
    a.st_state(OFF_TRAP_INSN, s2.R_INSN)
    a.label("do_halt")
    a.movl(s2.R_T0, 0x00F4)
    a.mov(s2.R_T1, 63)
    a.lsu((0x44 << 20) | (10 << 14) | (s2.R_T1 << 8) | (s2.R_T0 << 2) | 1, commit=True)
    a.br("do_halt")

    a.label("wb_retire")
    a.st_xreg(s2.R_RD, s2.R_T1)
    a.label("retire")
    a.add(s2.R_PC, s2.R_PC, s2.R_ILEN)
    a.br("main_loop")

    # Emit the module under test!
    fp_start = a.here()
    fp.emit_rv32_fp_ops(a)
    fp_end = a.here()

    blob, _ = a.finalize(s2.STAGE2_CODE_BASE)
    return blob, fp_end - fp_start


class FPTestRunner:
    """Executes RV32 instruction sequences on the standalone Stage-2 FP harness."""

    def __init__(self) -> None:
        self.blob, self.fp_bytes = build_fp_test_harness()

    def run_insns(
        self,
        insns: list[int],
        *,
        xregs: dict[int, int] | None = None,
        fregs: dict[int, int] | None = None,
        fcsr: int = 0,
        extra_ram: list[tuple[int, bytes]] = (),
        budget: int = 500_000,
    ) -> tuple[jit_test.Stage2TestCPU, list[int], list[int], bool, int]:
        entry_pc = 0x80000000
        ram = bytearray(0x01200000)  # covers guest PA [0x01000000..0x01200000) -> RV [0x80000000..0x80200000)
        prog = b"".join(struct.pack("<I", w & MASK32) for w in insns) + struct.pack("<I", 0x00000073)
        off = (entry_pc - s2.RV_RAM_OFF) & MASK32
        ram[off : off + len(prog)] = prog
        for rv_pa, data in extra_ram:
            goff = (rv_pa - s2.RV_RAM_OFF) & MASK32
            ram[goff : goff + len(data)] = data

        cpu = jit_test.Stage2TestCPU(self.blob, ram, entry_pc, enforce_silicon=True)
        # Preload RV32 state directly in CMS RAM
        def write_cms(addr: int, data: bytes) -> None:
            region, roff = cpu.mem.locate(tm5.RAM, addr, len(data))
            region[roff : roff + len(data)] = data

        if xregs:
            for idx, val in xregs.items():
                if idx != 0:
                    write_cms(s2.STAGE2_STATE_BASE + idx * 4, struct.pack("<I", val & MASK32))
        if fregs:
            for idx, val64 in fregs.items():
                write_cms(s2.STAGE2_STATE_BASE + s2.OFF_F_BASE + idx * 8, struct.pack("<Q", val64 & MASK64))
        write_cms(s2.STAGE2_STATE_BASE + s2.OFF_FCSR, struct.pack("<I", fcsr & 0xFF))

        cpu.run_until_halt(budget=budget)

        # Verify TM5800 invariants: r16..r31 preserved, R_ILEN==4, R_SP balanced
        for reg, expected in SENTINEL_REGS.items():
            got = cpu.regs.get(reg, -1)
            assert got == expected, f"Pinned register r{reg} clobbered: got 0x{got:08x}, expected 0x{expected:08x}"
        assert cpu.regs.get(s2.R_SP) == s2.STAGE2_STACK_TOP, (
            f"Native SP imbalanced: got 0x{cpu.regs.get(s2.R_SP, 0):08x}, expected 0x{s2.STAGE2_STACK_TOP:08x}"
        )
        assert cpu.regs.get(s2.R_ILEN) == 4, f"R_ILEN clobbered: {cpu.regs.get(s2.R_ILEN)}"

        out_x = list(struct.unpack("<32I", cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE, 128)))
        out_x[0] = 0
        out_f = list(struct.unpack("<32Q", cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + s2.OFF_F_BASE, 256)))
        trap_flag, trap_insn = struct.unpack("<II", cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + OFF_TRAP_FLAG, 8))
        return cpu, out_x, out_f, bool(trap_flag), trap_insn


_RUNNER: FPTestRunner | None = None


def get_runner() -> FPTestRunner:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = FPTestRunner()
    return _RUNNER


# =============================================================================
# Unit Tests
# =============================================================================

class RV32FPSoftTests(unittest.TestCase):
    def test_01_silicon_audit_and_code_size(self) -> None:
        r = get_runner()
        # Audit full harness blob
        st = audit.audit_tm5_blob("STAGE2_FP", r.blob, base=s2.STAGE2_CODE_BASE)
        self.assertGreater(st["calls"], 20)
        # Audit isolated emit_rv32_fp_ops blob
        a = s2.RV32Asm()
        a.label("wb_retire")
        a.nop()
        a.label("retire")
        a.nop()
        a.label("illegal_insn")
        a.nop()
        s = a.here()
        fp.emit_rv32_fp_ops(a)
        e = a.here()
        iso_blob, _ = a.finalize(s2.STAGE2_CODE_BASE)
        audit.audit_tm5_blob("STAGE2_FP_ISO", iso_blob, base=s2.STAGE2_CODE_BASE)
        self.assertEqual(e - s, r.fp_bytes)
        self.assertLess(r.fp_bytes, 16 * 1024, f"FP module {r.fp_bytes} B exceeds 16 KiB budget")

    def test_02_fmv_and_fsgnj(self) -> None:
        r = get_runner()
        # FMV.W.X -> FMV.X.W
        _, x, f, trapped, _ = r.run_insns(
            [
                enc_fp_r(0x78, 0, 1, 0, 5),   # fmv.w.x f5, x1
                enc_fp_r(0x70, 0, 5, 0, 2),   # fmv.x.w x2, f5
            ],
            xregs={1: 0xBF800000},
        )
        self.assertFalse(trapped)
        self.assertEqual(f[5], box_f32(0xBF800000))
        self.assertEqual(x[2], 0xBF800000)

        # FSGNJ/N/X .D
        a_b, b_b = f64_bits(3.5), f64_bits(-2.0)
        _, _, f, trapped, _ = r.run_insns(
            [
                enc_fp_r(0x11, 2, 1, 0, 3),   # fsgnj.d  f3, f1, f2 -> -3.5
                enc_fp_r(0x11, 2, 1, 1, 4),   # fsgnjn.d f4, f1, f2 -> +3.5
                enc_fp_r(0x11, 2, 1, 2, 5),   # fsgnjx.d f5, f1, f2 -> -3.5
                enc_fp_r(0x11, 2, 3, 2, 6),   # fsgnjx.d f6, f3, f2 -> +3.5
            ],
            fregs={1: a_b, 2: b_b},
        )
        self.assertFalse(trapped)
        self.assertEqual(f[3], f64_bits(-3.5))
        self.assertEqual(f[4], f64_bits(3.5))
        self.assertEqual(f[5], f64_bits(-3.5))
        self.assertEqual(f[6], f64_bits(3.5))

        # FSGNJ/N/X .S including unboxed input -> canonical qNaN
        sa, sb = box_f32(f32_bits(1.25)), box_f32(f32_bits(-4.0))
        unboxed = 0x123456783F800000  # hi != 0xFFFFFFFF -> treated as +qNaN (0x7FC00000)
        _, _, f, trapped, _ = r.run_insns(
            [
                enc_fp_r(0x10, 2, 1, 0, 3),   # fsgnj.s  f3, f1, f2 -> -1.25
                enc_fp_r(0x10, 2, 1, 1, 4),   # fsgnjn.s f4, f1, f2 -> +1.25
                enc_fp_r(0x10, 2, 1, 2, 5),   # fsgnjx.s f5, f1, f2 -> -1.25
                enc_fp_r(0x10, 2, 7, 0, 6),   # fsgnj.s  f6, unboxed, -4.0 -> -qNaN (0xFFC00000)
            ],
            fregs={1: sa, 2: sb, 7: unboxed},
        )
        self.assertFalse(trapped)
        self.assertEqual(f[3], box_f32(f32_bits(-1.25)))
        self.assertEqual(f[4], box_f32(f32_bits(1.25)))
        self.assertEqual(f[5], box_f32(f32_bits(-1.25)))
        self.assertEqual(f[6], box_f32(0xFFC00000))

    def test_03_fclass_d_and_s(self) -> None:
        r = get_runner()
        d_cases = [
            (0xFFF0000000000000, 1 << 0),  # -Inf
            (f64_bits(-1.5),     1 << 1),  # -normal
            (0x8000000000000001, 1 << 2),  # -subnormal
            (0x8000000000000000, 1 << 3),  # -0
            (0x0000000000000000, 1 << 4),  # +0
            (0x0000000000000001, 1 << 5),  # +subnormal
            (f64_bits(1.5),      1 << 6),  # +normal
            (0x7FF0000000000000, 1 << 7),  # +Inf
            (0x7FF0000000000001, 1 << 8),  # sNaN
            (0x7FF8000000000000, 1 << 9),  # qNaN
            (0xFFF8000000001234, 1 << 9),  # negative qNaN
        ]
        insns = [enc_fp_r(0x71, 0, i, 1, i + 1) for i in range(len(d_cases))]
        fregs = {i: bits for i, (bits, _) in enumerate(d_cases)}
        _, x, _, trapped, _ = r.run_insns(insns, fregs=fregs)
        self.assertFalse(trapped)
        for i, (_, exp) in enumerate(d_cases):
            self.assertEqual(x[i + 1], exp, f"FCLASS.D case {i}")

        s_cases = [
            (box_f32(0xFF800000), 1 << 0),  # -Inf
            (box_f32(f32_bits(-2.0)), 1 << 1),
            (box_f32(0x80000001), 1 << 2),  # -subnormal
            (box_f32(0x80000000), 1 << 3),  # -0
            (box_f32(0x00000000), 1 << 4),  # +0
            (box_f32(0x00000001), 1 << 5),  # +subnormal
            (box_f32(f32_bits(2.0)), 1 << 6),
            (box_f32(0x7F800000), 1 << 7),  # +Inf
            (box_f32(0x7F800001), 1 << 8),  # sNaN
            (box_f32(0x7FC00000), 1 << 9),  # qNaN
            (0x000000003F800000,  1 << 9),  # unboxed -> qNaN
        ]
        insns = [enc_fp_r(0x70, 0, i, 1, i + 1) for i in range(len(s_cases))]
        fregs = {i: bits for i, (bits, _) in enumerate(s_cases)}
        _, x, _, trapped, _ = r.run_insns(insns, fregs=fregs)
        self.assertFalse(trapped)
        for i, (_, exp) in enumerate(s_cases):
            self.assertEqual(x[i + 1], exp, f"FCLASS.S case {i}")

    def test_04_fmin_fmax_and_fcmp(self) -> None:
        r = get_runner()
        # FMIN/FMAX .D
        pairs_d = [
            (f64_bits(1.0), f64_bits(2.0), f64_bits(1.0), f64_bits(2.0)),
            (f64_bits(-3.0), f64_bits(-1.0), f64_bits(-3.0), f64_bits(-1.0)),
            (0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000),  # -0 vs +0
            (0x0000000000000000, 0x8000000000000000, 0x8000000000000000, 0x0000000000000000),  # +0 vs -0
            (F64_QNAN, f64_bits(5.0), f64_bits(5.0), f64_bits(5.0)),
            (f64_bits(-5.0), 0x7FF0000000000001, f64_bits(-5.0), f64_bits(-5.0)),  # sNaN
            (F64_QNAN, 0xFFF8000000000001, F64_QNAN, F64_QNAN),
            (0xFFF0000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000000),
            (0x0000000000000001, 0x0000000000000002, 0x0000000000000001, 0x0000000000000002),
        ]
        for a, b, exp_min, exp_max in pairs_d:
            _, x, f, trapped, _ = r.run_insns(
                [
                    enc_fp_r(0x15, 2, 1, 0, 3),   # fmin.d
                    enc_fp_r(0x15, 2, 1, 1, 4),   # fmax.d
                    enc_fp_r(0x51, 2, 1, 2, 1),   # feq.d -> x1
                    enc_fp_r(0x51, 2, 1, 1, 2),   # flt.d -> x2
                    enc_fp_r(0x51, 2, 1, 0, 3),   # fle.d -> x3
                ],
                fregs={1: a, 2: b},
            )
            self.assertFalse(trapped)
            self.assertEqual(f[3], exp_min, f"fmin.d(0x{a:016x}, 0x{b:016x})")
            self.assertEqual(f[4], exp_max, f"fmax.d(0x{a:016x}, 0x{b:016x})")
            fa, fb = bits_f64(a), bits_f64(b)
            self.assertEqual(x[1], int(fa == fb))
            self.assertEqual(x[2], int(fa < fb))
            self.assertEqual(x[3], int(fa <= fb))

        # FMIN/FMAX/FCMP .S including -0/+0, NaN, subnormal, unboxed
        pairs_s = [
            (box_f32(f32_bits(-2.5)), box_f32(f32_bits(1.5)), box_f32(f32_bits(-2.5)), box_f32(f32_bits(1.5))),
            (box_f32(0x80000000), box_f32(0x00000000), box_f32(0x80000000), box_f32(0x00000000)),
            (box_f32(0x00000001), box_f32(0x80000001), box_f32(0x80000001), box_f32(0x00000001)),
            (0x000000003F800000, box_f32(f32_bits(7.0)), box_f32(f32_bits(7.0)), box_f32(f32_bits(7.0))),
            (0x000000003F800000, box_f32(F32_QNAN), box_f32(F32_QNAN), box_f32(F32_QNAN)),
        ]
        for a, b, exp_min, exp_max in pairs_s:
            _, x, f, trapped, _ = r.run_insns(
                [
                    enc_fp_r(0x14, 2, 1, 0, 3),   # fmin.s
                    enc_fp_r(0x14, 2, 1, 1, 4),   # fmax.s
                    enc_fp_r(0x50, 2, 1, 2, 1),   # feq.s
                    enc_fp_r(0x50, 2, 1, 1, 2),   # flt.s
                    enc_fp_r(0x50, 2, 1, 0, 3),   # fle.s
                ],
                fregs={1: a, 2: b},
            )
            self.assertFalse(trapped)
            self.assertEqual(f[3], exp_min)
            self.assertEqual(f[4], exp_max)
            fa = math.nan if (a >> 32) != NAN_BOX_HI else bits_f32(a & MASK32)
            fb = math.nan if (b >> 32) != NAN_BOX_HI else bits_f32(b & MASK32)
            self.assertEqual(x[1], int(fa == fb))
            self.assertEqual(x[2], int(fa < fb))
            self.assertEqual(x[3], int(fa <= fb))

    def test_05_fadd_fsub_fmul_fdiv_d_rne_and_edge_cases(self) -> None:
        r = get_runner()
        # Critical boundary values: normals, zeros, subnormals, Inf, NaN, sticky-borrow edges, overflow
        vals = [
            0x0000000000000000,  # +0.0
            0x8000000000000000,  # -0.0
            f64_bits(1.0),
            f64_bits(-1.0),
            f64_bits(1.5),
            f64_bits(3.141592653589793),
            f64_bits(-2.718281828459045),
            f64_bits(2.0**-54),          # exact half-ulp below 1.0
            f64_bits(2.0**-55),          # sticky-borrow critical case!
            f64_bits(2.0**-56),          # sticky-borrow critical case!
            f64_bits(2.0**-52),
            0x0000000000000001,          # min subnormal 2^-1074
            0x000FFFFFFFFFFFFF,          # max subnormal
            0x0010000000000000,          # min normal 2^-1022
            0x7FEFFFFFFFFFFFFF,          # max finite
            0x7FF0000000000000,          # +Inf
            0xFFF0000000000000,          # -Inf
            F64_QNAN,
        ]
        # Pair matrix covering all combinations of special + tricky values
        pairs = [
            (vals[2], vals[7]),   # 1.0 ± 2^-54
            (vals[2], vals[8]),   # 1.0 ± 2^-55
            (vals[2], vals[9]),   # 1.0 ± 2^-56
            (vals[2], vals[10]),  # 1.0 ± 2^-52
            (vals[5], vals[6]),   # pi, -e
            (vals[5], vals[5]),   # pi, pi (exact cancel on sub!)
            (vals[0], vals[1]),   # +0, -0
            (vals[1], vals[1]),   # -0, -0
            (vals[11], vals[11]), # min subnormal +/* min subnormal
            (vals[12], vals[11]), # max subnormal + min subnormal -> min normal!
            (vals[13], vals[12]), # min normal - max subnormal -> min subnormal!
            (vals[13], vals[4]),  # min normal / 1.5 -> subnormal result!
            (vals[13], f64_bits(2.0)),  # min normal / 2.0 -> subnormal!
            (vals[14], f64_bits(2.0)),  # max finite * 2 -> Inf
            (vals[14], vals[14]), # max finite + max finite -> Inf
            (vals[15], vals[16]), # +Inf, -Inf
            (vals[15], vals[0]),  # +Inf, +0
            (vals[0], vals[0]),   # 0, 0
            (vals[2], vals[0]),   # 1, 0
            (vals[2], vals[15]),  # 1, +Inf
            (vals[17], vals[2]),  # NaN, 1
            (vals[3], vals[11]),  # -1, min subnormal
            (f64_bits(1e-200), f64_bits(1e-120)),  # gradual underflow product -> subnormal
            (f64_bits(1e200), f64_bits(1e200)),    # overflow product
        ]
        ops = [("add", 0x01), ("sub", 0x05), ("mul", 0x09), ("div", 0x0D)]
        for a, b in pairs:
            insns = [enc_fp_r(f7, 2, 1, RM_RNE, 3 + idx) for idx, (_, f7) in enumerate(ops)]
            _, _, f, trapped, _ = r.run_insns(insns, fregs={1: a, 2: b})
            self.assertFalse(trapped)
            for idx, (name, _) in enumerate(ops):
                exp = ref_f64_binop(name, a, b, RM_RNE)
                self.assertEqual(
                    f[3 + idx], exp,
                    f"f{name}.d(0x{a:016x}, 0x{b:016x}): got 0x{f[3+idx]:016x}, exp 0x{exp:016x}",
                )

    def test_06_f64_all_five_rounding_modes_and_dyn(self) -> None:
        r = get_runner()
        # Test exact rounding differences across RNE, RTZ, RDN, RUP, RMM + DYN!
        cases = [
            ("add", f64_bits(1.0), f64_bits(2.0**-53)),    # exact midpoint +1
            ("add", f64_bits(-1.0), f64_bits(-(2.0**-53))),
            ("sub", f64_bits(1.0), f64_bits(1.0)),         # +0 vs -0 in RDN!
            ("add", f64_bits(1.0), f64_bits(2.0**-60)),    # tiny positive sticky
            ("add", f64_bits(-1.0), f64_bits(-(2.0**-60))),
            ("mul", 0x7FEFFFFFFFFFFFFF, f64_bits(2.0)),    # overflow -> Inf vs MAX_FINITE!
            ("mul", 0xFFEFFFFFFFFFFFFF, f64_bits(2.0)),    # neg overflow -> -Inf vs -MAX_FINITE!
            ("mul", 0x0000000000000001, f64_bits(0.5)),    # underflow below min subnormal!
            ("mul", 0x8000000000000001, f64_bits(0.5)),    # neg underflow below min subnormal!
            ("div", f64_bits(1.0), f64_bits(3.0)),         # repeating binary fraction
            ("div", f64_bits(-1.0), f64_bits(3.0)),
        ]
        f7_map = {"add": 0x01, "sub": 0x05, "mul": 0x09, "div": 0x0D}
        for op, a, b in cases:
            f7 = f7_map[op]
            insns = [enc_fp_r(f7, 2, 1, rm, 3 + rm) for rm in range(5)]
            _, _, f, trapped, _ = r.run_insns(insns, fregs={1: a, 2: b})
            self.assertFalse(trapped)
            for rm in range(5):
                exp = ref_f64_binop(op, a, b, rm)
                self.assertEqual(
                    f[3 + rm], exp,
                    f"f{op}.d rm={rm} (0x{a:016x}, 0x{b:016x}): got 0x{f[3+rm]:016x}, exp 0x{exp:016x}",
                )
        # Verify DYN (rm=7) reads FCSR[7:5] (RDN=2 -> 1.0 - 1.0 = -0.0)
        _, _, f, trapped, _ = r.run_insns(
            [enc_fp_r(0x05, 2, 1, RM_DYN, 3)],
            fregs={1: f64_bits(1.0), 2: f64_bits(1.0)},
            fcsr=(RM_RDN << 5),
        )
        self.assertFalse(trapped)
        self.assertEqual(f[3], 0x8000000000000000)

    def test_07_fsqrt_d_and_s(self) -> None:
        r = get_runner()
        d_inputs = [
            0x0000000000000000,  # +0 -> +0
            0x8000000000000000,  # -0 -> -0
            f64_bits(1.0),
            f64_bits(2.0),
            f64_bits(3.0),
            f64_bits(4.0),
            f64_bits(9.0),
            f64_bits(0.5),
            f64_bits(0.25),
            f64_bits(123456.789),
            f64_bits(1e-300),
            0x0000000000000001,  # min subnormal 2^-1074 -> 2^-537
            0x0000000000000002,  # 2^-1073 -> sqrt(2)*2^-537
            0x000FFFFFFFFFFFFF,  # max subnormal
            0x7FEFFFFFFFFFFFFF,  # max finite
            0x7FF0000000000000,  # +Inf -> +Inf
            0xFFF0000000000000,  # -Inf -> NaN
            f64_bits(-1.0),      # neg -> NaN
            F64_QNAN,
        ]
        for x64 in d_inputs:
            _, _, f, trapped, _ = r.run_insns([enc_fp_r(0x2D, 0, 1, RM_RNE, 2)], fregs={1: x64})
            self.assertFalse(trapped)
            xf = bits_f64(x64)
            if math.isnan(xf) or (xf < 0.0):
                self.assertEqual(f[2], F64_QNAN, f"fsqrt.d(0x{x64:016x})")
            elif x64 == 0x8000000000000000:
                self.assertEqual(f[2], 0x8000000000000000)
            else:
                self.assertEqual(f[2], f64_bits(math.sqrt(xf)), f"fsqrt.d(0x{x64:016x})")

        # FSQRT.S including subnormal & unboxed
        s_inputs = [
            box_f32(0x00000000),
            box_f32(0x80000000),
            box_f32(f32_bits(2.0)),
            box_f32(f32_bits(0.5)),
            box_f32(0x00000001),
            box_f32(0x7F800000),
            box_f32(f32_bits(-4.0)),
            0x0000000040800000,  # unboxed -> qNaN
        ]
        for xs in s_inputs:
            _, _, f, trapped, _ = r.run_insns([enc_fp_r(0x2C, 0, 1, RM_RNE, 2)], fregs={1: xs})
            self.assertFalse(trapped)
            if (xs >> 32) != NAN_BOX_HI:
                self.assertEqual(f[2], box_f32(F32_QNAN))
            else:
                xf = bits_f32(xs & MASK32)
                if math.isnan(xf) or xf < 0.0:
                    self.assertEqual(f[2], box_f32(F32_QNAN))
                elif (xs & MASK32) == 0x80000000:
                    self.assertEqual(f[2], box_f32(0x80000000))
                else:
                    self.assertEqual(f[2], box_f32(f32_bits(math.sqrt(xf))))

    def test_08_single_precision_arith_and_fcvt_s_d(self) -> None:
        r = get_runner()
        # FADD/FSUB/FMUL/FDIV .S verified against Python float32
        s_pairs = [
            (1.5, 2.25),
            (-3.25, 1.75),
            (1.0, 2.0**-25),
            (1.0, 2.0**-24),
            (bits_f32(0x00000001), bits_f32(0x00000001)),  # subnormals
            (bits_f32(0x00800000), 2.0),                   # min normal / 2 -> subnormal
            (bits_f32(0x7F7FFFFF), 2.0),                   # max finite * 2 -> Inf
            (0.0, -0.0),
            (math.inf, 1.0),
            (math.nan, 1.0),
        ]
        ops = [("add", 0x00), ("sub", 0x04), ("mul", 0x08), ("div", 0x0C)]
        for fa, fb in s_pairs:
            sa, sb = box_f32(f32_bits(fa)), box_f32(f32_bits(fb))
            insns = [enc_fp_r(f7, 2, 1, RM_RNE, 3 + idx) for idx, (_, f7) in enumerate(ops)]
            _, _, f, trapped, _ = r.run_insns(insns, fregs={1: sa, 2: sb})
            self.assertFalse(trapped)
            da, db = bits_f32(sa & MASK32), bits_f32(sb & MASK32)
            for idx, (name, _) in enumerate(ops):
                # Compute exact binary32 result via f64 op + ref_f64_to_f32 (double-rounding-free for RNE!)
                dres = ref_f64_binop(name, f64_bits(da), f64_bits(db), RM_RNE)
                exp = box_f32(ref_f64_to_f32(dres, RM_RNE))
                self.assertEqual(
                    f[3 + idx], exp,
                    f"f{name}.s({fa}, {fb}): got 0x{f[3+idx]:016x}, exp 0x{exp:016x}",
                )

        # FCVT.S.D across all 5 rounding modes (normal, subnormal, f64 subnormal, overflow, NaN, ±0)
        d2s_vals = [
            0x0000000000000000,
            0x8000000000000000,
            f64_bits(1.0 + 2.0**-24),          # exact midpoint for f32!
            f64_bits(1.0 + 2.0**-23 + 2.0**-24),
            f64_bits(-(1.0 + 2.0**-24)),
            f64_bits(2.0**-149),               # min f32 subnormal
            f64_bits(2.0**-150),               # exact half of min f32 subnormal
            f64_bits(-2.0**-150),
            f64_bits(2.0**-126 - 2.0**-150),   # rounds up to min f32 normal!
            0x0000000000000001,                # f64 subnormal -> tiny f32!
            0x8000000000000001,                # neg f64 subnormal
            f64_bits(1e40),                    # f32 overflow!
            f64_bits(-1e40),
            0x7FF0000000000000,
            0xFFF0000000000000,
            F64_QNAN,
        ]
        for dv in d2s_vals:
            insns = [enc_fp_r(0x20, 1, 1, rm, 3 + rm) for rm in range(5)]
            _, _, f, trapped, _ = r.run_insns(insns, fregs={1: dv})
            self.assertFalse(trapped)
            for rm in range(5):
                exp = box_f32(ref_f64_to_f32(dv, rm))
                self.assertEqual(f[3 + rm], exp, f"fcvt.s.d(0x{dv:016x}, rm={rm})")

        # FCVT.D.S (including subnormal f32 -> normal f64, Inf, NaN, unboxed)
        s2d_vals = [
            (box_f32(0x00000000), 0x0000000000000000),
            (box_f32(0x80000000), 0x8000000000000000),
            (box_f32(f32_bits(3.25)), f64_bits(3.25)),
            (box_f32(0x00000001), f64_bits(2.0**-149)),
            (box_f32(0x807FFFFF), f64_bits(-(2.0**-126 - 2.0**-149))),
            (box_f32(0x7F800000), 0x7FF0000000000000),
            (box_f32(0xFF800000), 0xFFF0000000000000),
            (box_f32(0x7F800001), F64_QNAN),
            (0x123456783F800000, F64_QNAN),
        ]
        for sv, exp in s2d_vals:
            _, _, f, trapped, _ = r.run_insns([enc_fp_r(0x21, 0, 1, RM_RNE, 2)], fregs={1: sv})
            self.assertFalse(trapped)
            self.assertEqual(f[2], exp, f"fcvt.d.s(0x{sv:016x})")

    def test_09_fcvt_int_and_float_all_rounding_modes(self) -> None:
        r = get_runner()
        # FCVT.D.W, FCVT.D.WU, FCVT.S.W, FCVT.S.WU
        int_vals = [
            0, 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF,
            0x00FFFFFF, 0x01000001, 0x01000002, 0x01000003,
            0xFFFFFF80, 0xFFFFFF81, 0xFF000001,
        ]
        for iv in int_vals:
            s_val = iv - (1 << 32) if (iv & 0x80000000) else iv
            insns = [
                enc_fp_r(0x69, 0, 1, RM_RNE, 1),  # fcvt.d.w
                enc_fp_r(0x69, 1, 1, RM_RNE, 2),  # fcvt.d.wu
            ]
            for rm in range(5):
                insns.append(enc_fp_r(0x68, 0, 1, rm, 3 + rm))   # fcvt.s.w
                insns.append(enc_fp_r(0x68, 1, 1, rm, 8 + rm))   # fcvt.s.wu
            _, _, f, trapped, _ = r.run_insns(insns, xregs={1: iv})
            self.assertFalse(trapped)
            self.assertEqual(f[1], f64_bits(float(s_val)))
            self.assertEqual(f[2], f64_bits(float(iv)))
            for rm in range(5):
                self.assertEqual(f[3 + rm], box_f32(ref_int32_to_f32(iv, False, rm)))
                self.assertEqual(f[8 + rm], box_f32(ref_int32_to_f32(iv, True, rm)))

        # FCVT.W.D & FCVT.WU.D across all 5 rounding modes + DYN + saturation!
        f64_to_i_vals = [
            0x0000000000000000,   # +0.0
            0x8000000000000000,   # -0.0
            0x0000000000000001,   # +subnormal
            0x8000000000000001,   # -subnormal
            f64_bits(0.2),
            f64_bits(-0.2),
            f64_bits(0.5),
            f64_bits(-0.5),
            f64_bits(1.5),
            f64_bits(-1.5),
            f64_bits(2.5),
            f64_bits(-2.5),
            f64_bits(42.0),
            f64_bits(-42.0),
            f64_bits(2147483647.0),
            f64_bits(2147483647.4),
            f64_bits(2147483647.5),
            f64_bits(2147483648.0),
            f64_bits(-2147483648.0),
            f64_bits(-2147483648.4),
            f64_bits(-2147483648.5),
            f64_bits(-2147483649.0),
            f64_bits(4294967295.0),
            f64_bits(4294967295.4),
            f64_bits(4294967295.5),
            f64_bits(4294967296.0),
            f64_bits(1e20),
            f64_bits(-1e20),
            0x7FF0000000000000,   # +Inf
            0xFFF0000000000000,   # -Inf
            F64_QNAN,
            0xFFF8000000000000,   # -qNaN -> still +MAX!
        ]
        for dv in f64_to_i_vals:
            insns = []
            for rm in range(5):
                insns.append(enc_fp_r(0x61, 0, 1, rm, 1 + rm))   # fcvt.w.d
                insns.append(enc_fp_r(0x61, 1, 1, rm, 6 + rm))   # fcvt.wu.d
            _, x, _, trapped, _ = r.run_insns(insns, fregs={1: dv})
            self.assertFalse(trapped)
            for rm in range(5):
                self.assertEqual(
                    x[1 + rm], ref_f64_to_int32(dv, False, rm),
                    f"fcvt.w.d(0x{dv:016x}, rm={rm})",
                )
                self.assertEqual(
                    x[6 + rm], ref_f64_to_int32(dv, True, rm),
                    f"fcvt.wu.d(0x{dv:016x}, rm={rm})",
                )

        # FCVT.W.S & FCVT.WU.S + DYN via OFF_FCSR[7:5]
        s_to_i_vals = [
            box_f32(f32_bits(1.5)),
            box_f32(f32_bits(-1.5)),
            box_f32(f32_bits(-0.25)),
            box_f32(f32_bits(2147483648.0)),
            box_f32(f32_bits(-2147483648.0)),
            box_f32(0x7F800000),
            box_f32(0xFF800000),
            box_f32(F32_QNAN),
            0x000000003F800000,  # unboxed -> NaN -> +MAX
        ]
        for sv in s_to_i_vals:
            d_equiv = F64_QNAN if (sv >> 32) != NAN_BOX_HI else f64_bits(bits_f32(sv & MASK32))
            for rm in (RM_RNE, RM_RTZ, RM_RDN, RM_RUP, RM_RMM):
                _, x, _, trapped, _ = r.run_insns(
                    [
                        enc_fp_r(0x60, 0, 1, RM_DYN, 1),
                        enc_fp_r(0x60, 1, 1, RM_DYN, 2),
                    ],
                    fregs={1: sv},
                    fcsr=(rm << 5),
                )
                self.assertFalse(trapped)
                self.assertEqual(x[1], ref_f64_to_int32(d_equiv, False, rm))
                self.assertEqual(x[2], ref_f64_to_int32(d_equiv, True, rm))

    def test_10_fmadd_family_d_and_s(self) -> None:
        r = get_runner()
        # Test 100% IEEE-754 single-rounded FMADD/FMSUB/FNMSUB/FNMADD (.D and .S) across ALL 5 RMs!
        triples = [
            (2.5, 3.0, 1.25),
            (-1.5, 4.0, -2.5),
            (0.0, 5.0, 0.0),
            (0.0, 5.0, -0.0),
            (math.inf, 0.0, 1.0),
            (1.0, 2.0, math.nan),
            (3.141592653589793, 2.718281828459045, -8.5),
            (1.0 + 2.0**-27, 1.0 + 2.0**-27, -(1.0 + 2.0**-26)),
            (1.0 + 2.0**-52, 1.0 + 2.0**-52, -(1.0 + 2.0**-51)),
        ]
        opcodes = [
            (0x43, False, False),  # +(a*b) + c
            (0x47, False, True),   # +(a*b) - c
            (0x4B, True, False),   # -(a*b) + c
            (0x4F, True, True),    # -(a*b) - c
        ]
        for rm in (RM_RNE, RM_RTZ, RM_RDN, RM_RUP, RM_RMM):
            for a, b, c in triples:
                da, db, dc = f64_bits(a), f64_bits(b), f64_bits(c)
                insns = [enc_fmadd(op, 3, 1, 2, 1, rm, 4 + i) for i, (op, _, _) in enumerate(opcodes)]
                _, _, f, trapped, _ = r.run_insns(insns, fregs={1: da, 2: db, 3: dc})
                self.assertFalse(trapped)
                for i, (op, neg_p, neg_c) in enumerate(opcodes):
                    exp, _ = ref_fma_exact(da, db, dc, neg_p, neg_c, rm, is_f64=True)
                    self.assertEqual(f[4 + i], exp, f"fmadd.d op=0x{op:02x} rm={rm} ({a}, {b}, {c})")

                # Single-precision (.s, fmt=0)
                sa, sb, sc = box_f32(f32_bits(a)), box_f32(f32_bits(b)), box_f32(f32_bits(c))
                insns_s = [enc_fmadd(op, 3, 0, 2, 1, rm, 4 + i) for i, (op, _, _) in enumerate(opcodes)]
                _, _, fs, trapped, _ = r.run_insns(insns_s, fregs={1: sa, 2: sb, 3: sc})
                self.assertFalse(trapped)
                for i, (op, neg_p, neg_c) in enumerate(opcodes):
                    exp_s, _ = ref_fma_exact(sa, sb, sc, neg_p, neg_c, rm, is_f64=False)
                    self.assertEqual(fs[4 + i], box_f32(exp_s), f"fmadd.s op=0x{op:02x} rm={rm} ({a}, {b}, {c})")

    def test_11_illegal_fp_encodings_trap(self) -> None:
        r = get_runner()
        bad_insns = [
            (enc_fp_r(0x01, 2, 1, 5, 3), 0),         # FADD.D with reserved rm=5
            (enc_fp_r(0x01, 2, 1, RM_DYN, 3), 6 << 5),  # FADD.D with DYN -> reserved frm=6
            (enc_fp_r(0x2D, 1, 1, RM_RNE, 3), 0),    # FSQRT.D with nonzero rs2
            (enc_fp_r(0x11, 2, 1, 3, 3), 0),         # FSGNJ.D with rm=3
            (enc_fp_r(0x15, 2, 1, 2, 3), 0),         # FMIN/MAX.D with rm=2
            (enc_fp_r(0x51, 2, 1, 3, 3), 0),         # FCMP.D with rm=3
            (enc_fp_r(0x20, 0, 1, RM_RNE, 3), 0),    # FCVT.S.D with rs2=0 (must be 1)
            (enc_fp_r(0x21, 1, 1, RM_RNE, 3), 0),    # FCVT.D.S with rs2=1 (must be 0)
            (enc_fp_r(0x70, 0, 1, 2, 3), 0),         # 0x70 with rm=2
            (enc_fp_r(0x71, 0, 1, 0, 3), 0),         # 0x71 with rm=0
            (enc_fp_r(0x7F, 0, 1, 0, 3), 0),         # unknown funct7
            (enc_fmadd(0x43, 3, 2, 2, 1, RM_RNE, 4), 0),  # FMADD with invalid fmt=2
        ]
        for insn, fcsr in bad_insns:
            _, _, _, trapped, trap_insn = r.run_insns([insn], fcsr=fcsr)
            self.assertTrue(trapped, f"Expected illegal_insn trap for 0x{insn:08x}")
            self.assertEqual(trap_insn, insn)

    def test_12_mandelbrot_double_precision_loop(self) -> None:
        """Run a full 8x6 double-precision Mandelbrot grid in RV32F/D under Stage2TestCPU(enforce_silicon=True)."""
        r = get_runner()
        W, H, MAX_IT = 8, 6, 16
        x_min, x_step = -2.0, 3.0 / W
        y_min, y_step = -1.2, 2.4 / H

        # Place constants in guest RV32 RAM @ 0x80010000, output array @ 0x80011000
        consts_pa = 0x80010000
        out_pa = 0x80011000
        consts = struct.pack("<6d", x_min, x_step, y_min, y_step, 4.0, 2.0)

        p = jit_test.RV32Prog(0x80000000)
        # Registers: s0=consts_pa, s1=out_ptr, t0=py, t1=px, t2=iter, t3=limit, t4=cmp_res
        p.li(jit_test.S0, consts_pa)
        p.li(jit_test.S1, out_pa)
        # Load constants: f10=x_min, f11=x_step, f12=y_min, f13=y_step, f14=4.0, f15=2.0
        for idx in range(6):
            p.w32(enc_fload(3, 10 + idx, idx * 8, jit_test.S0))

        p.li(jit_test.T0, 0)                  # py = 0
        p.label("row_loop")
        p.li(jit_test.T3, H)
        p.bge(jit_test.T0, jit_test.T3, "done")
        # f2 = ci = y_min + fcvt.d.w(py) * y_step
        p.w32(enc_fp_r(0x69, 0, jit_test.T0, RM_RNE, 2))
        p.w32(enc_fmadd(0x43, 12, 1, 13, 2, RM_RNE, 2))  # f2 = f2 * f13 + f12

        p.li(jit_test.T1, 0)                  # px = 0
        p.label("col_loop")
        p.li(jit_test.T3, W)
        p.bge(jit_test.T1, jit_test.T3, "next_row")
        # f1 = cr = x_min + fcvt.d.w(px) * x_step
        p.w32(enc_fp_r(0x69, 0, jit_test.T1, RM_RNE, 1))
        p.w32(enc_fmadd(0x43, 10, 1, 11, 1, RM_RNE, 1))  # f1 = f1 * f11 + f10

        # zr = f3 = 0.0, zi = f4 = 0.0
        p.w32(enc_fp_r(0x69, 0, jit_test.ZERO, RM_RNE, 3))
        p.w32(enc_fp_r(0x69, 0, jit_test.ZERO, RM_RNE, 4))
        p.li(jit_test.T2, 0)                  # iter = 0
        p.li(jit_test.T3, MAX_IT)

        p.label("iter_loop")
        p.bge(jit_test.T2, jit_test.T3, "iter_done")
        # f5 = zr*zr, f6 = zi*zi, f7 = f5 + f6
        p.w32(enc_fp_r(0x09, 3, 3, RM_RNE, 5))
        p.w32(enc_fp_r(0x09, 4, 4, RM_RNE, 6))
        p.w32(enc_fp_r(0x01, 6, 5, RM_RNE, 7))
        # if f7 > 4.0 (i.e. !(f7 <= 4.0)): break
        p.w32(enc_fp_r(0x51, 14, 7, 0, jit_test.T4))     # fle.d t4, f7, f14
        p.beq(jit_test.T4, jit_test.ZERO, "iter_done")
        # new_zi = (2.0 * zr) * zi + ci -> f8 = 2.0 * zr; f4 = fmadd(f8, f4, f2)
        p.w32(enc_fp_r(0x09, 3, 15, RM_RNE, 8))
        p.w32(enc_fmadd(0x43, 2, 1, 4, 8, RM_RNE, 4))
        # new_zr = zr*zr - zi*zi + cr -> f3 = f5 - f6; f3 = f3 + f1
        p.w32(enc_fp_r(0x05, 6, 5, RM_RNE, 3))
        p.w32(enc_fp_r(0x01, 1, 3, RM_RNE, 3))
        p.addi(jit_test.T2, jit_test.T2, 1)
        p.jal(jit_test.ZERO, "iter_loop")

        p.label("iter_done")
        p.sw(jit_test.T2, 0, jit_test.S1)
        p.addi(jit_test.S1, jit_test.S1, 4)
        p.addi(jit_test.T1, jit_test.T1, 1)
        p.jal(jit_test.ZERO, "col_loop")

        p.label("next_row")
        p.addi(jit_test.T0, jit_test.T0, 1)
        p.jal(jit_test.ZERO, "row_loop")

        p.label("done")
        p.ecall()

        prog_bytes = p.finalize()
        insns = list(struct.unpack(f"<{len(prog_bytes) // 4}I", prog_bytes))
        cpu, _, _, trapped, _ = r.run_insns(
            insns,
            extra_ram=[(consts_pa, consts)],
            budget=5_000_000,
        )
        self.assertFalse(trapped)

        # Compare all W*H pixels against Python IEEE-754 double reference!
        out_off = (out_pa - s2.RV_RAM_OFF) & MASK32
        got_pixels = list(struct.unpack_from(f"<{W * H}I", cpu.guest_ram, out_off))
        exp_pixels = []
        for py in range(H):
            ci = float(py) * y_step + y_min
            for px in range(W):
                cr = float(px) * x_step + x_min
                zr, zi = 0.0, 0.0
                it = 0
                while it < MAX_IT:
                    zr2 = zr * zr
                    zi2 = zi * zi
                    if not (zr2 + zi2 <= 4.0):
                        break
                    zi = (2.0 * zr) * zi + ci
                    zr = (zr2 - zi2) + cr
                    it += 1
                exp_pixels.append(it)

        self.assertEqual(got_pixels, exp_pixels)
        # Sanity check: grid contains both interior (MAX_IT) and exterior (< MAX_IT) pixels
        self.assertIn(MAX_IT, got_pixels)
        self.assertIn(1, got_pixels)

    def test_13_random_f64_and_f32_vectors(self) -> None:
        """Deterministic pseudo-random stress test across f64 & f32 ops against Python IEEE-754."""
        r = get_runner()
        rng = random.Random(0x5800F32D)

        # 30 random double pairs (spanning wide exponents, negatives, and close magnitudes)
        for idx in range(30):
            if idx % 3 == 0:
                # Close magnitudes (tests cancellation & normalization)
                exp = rng.randint(-200, 200)
                a = rng.uniform(-2.0, 2.0) * (2.0 ** exp)
                b = rng.uniform(-2.0, 2.0) * (2.0 ** (exp - rng.randint(0, 55)))
            else:
                a = rng.uniform(-1e6, 1e6) * (2.0 ** rng.randint(-100, 100))
                b = rng.uniform(-1e6, 1e6) * (2.0 ** rng.randint(-100, 100))
            da, db = f64_bits(a), f64_bits(b)
            pos_a = da & ((1 << 63) - 1)
            _, _, f, trapped, _ = r.run_insns(
                [
                    enc_fp_r(0x01, 2, 1, RM_RNE, 3),  # fadd.d
                    enc_fp_r(0x05, 2, 1, RM_RNE, 4),  # fsub.d
                    enc_fp_r(0x09, 2, 1, RM_RNE, 5),  # fmul.d
                    enc_fp_r(0x0D, 2, 1, RM_RNE, 6),  # fdiv.d
                    enc_fp_r(0x2D, 0, 7, RM_RNE, 8),  # fsqrt.d(|a|)
                    enc_fp_r(0x20, 1, 1, RM_RNE, 9),  # fcvt.s.d(a)
                ],
                fregs={1: da, 2: db, 7: pos_a},
            )
            self.assertFalse(trapped)
            fa, fb = bits_f64(da), bits_f64(db)
            self.assertEqual(f[3], f64_bits(fa + fb))
            self.assertEqual(f[4], f64_bits(fa - fb))
            self.assertEqual(f[5], f64_bits(fa * fb))
            self.assertEqual(f[6], f64_bits(fa / fb))
            self.assertEqual(f[8], f64_bits(math.sqrt(abs(fa))))
            self.assertEqual(f[9], box_f32(ref_f64_to_f32(da, RM_RNE)))

        # 25 random single pairs
        for _ in range(25):
            sa_raw = f32_bits(rng.uniform(-1e4, 1e4) * (2.0 ** rng.randint(-30, 30)))
            sb_raw = f32_bits(rng.uniform(-1e4, 1e4) * (2.0 ** rng.randint(-30, 30)))
            if (sb_raw & 0x7FFFFFFF) == 0:
                sb_raw = f32_bits(1.0)
            sa, sb = box_f32(sa_raw), box_f32(sb_raw)
            pos_sa = box_f32(sa_raw & 0x7FFFFFFF)
            _, _, f, trapped, _ = r.run_insns(
                [
                    enc_fp_r(0x00, 2, 1, RM_RNE, 3),  # fadd.s
                    enc_fp_r(0x04, 2, 1, RM_RNE, 4),  # fsub.s
                    enc_fp_r(0x08, 2, 1, RM_RNE, 5),  # fmul.s
                    enc_fp_r(0x0C, 2, 1, RM_RNE, 6),  # fdiv.s
                    enc_fp_r(0x2C, 0, 7, RM_RNE, 8),  # fsqrt.s
                ],
                fregs={1: sa, 2: sb, 7: pos_sa},
            )
            self.assertFalse(trapped)
            fa, fb = bits_f32(sa_raw), bits_f32(sb_raw)
            self.assertEqual(f[3], box_f32(f32_bits(fa + fb)))
            self.assertEqual(f[4], box_f32(f32_bits(fa - fb)))
            self.assertEqual(f[5], box_f32(f32_bits(fa * fb)))
            self.assertEqual(f[6], box_f32(f32_bits(fa / fb)))
            self.assertEqual(f[8], box_f32(f32_bits(math.sqrt(abs(fa)))))


if __name__ == "__main__":
    unittest.main()
