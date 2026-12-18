#!/usr/bin/env python3
"""Exact TM5800 (x87-compatible) 80-bit extended IEEE-754 hardware FPU functional model.

Models the real Sony VAIO PCG-C1MSX (Transmeta Crusoe TM5800) hardware FPU
registers (`w0..w31`, 80-bit extended), FPCR (16-bit control word: PC bits 9:8,
RC bits 11:10, exception masks bits 5:0), and FPSR (C3=bit 14, C2=bit 10,
C1=bit 9, C0=bit 8, sticky flags bits 5:0).

All arithmetic uses exact integer significands with sticky-bit rounding so
24-bit (single), 53-bit (double), and 64-bit (extended) precision control and
all 4 hardware rounding modes (RNE=0, RDN=1, RUP=2, RTZ=3) are bit-exact.
"""

from __future__ import annotations

import math

EXT_SIGN_BIT = 1 << 79
EXT_EXP_MASK = 0x7FFF
EXT_SIG_MASK = (1 << 64) - 1
EXT_INT_BIT = 1 << 63
EXT_QNAN_BIT = 1 << 62
EXT_QNAN_INDEF = EXT_SIGN_BIT | (0x7FFF << 64) | EXT_INT_BIT | EXT_QNAN_BIT

# FPCR rounding control values (bits 11:10)
RC_RNE = 0
RC_RDN = 1
RC_RUP = 2
RC_RTZ = 3

# Default x87 FPCR (all 6 exceptions masked, 64-bit extended, RNE)
DEFAULT_FPCR = 0x037F

# FPSR condition code & sticky exception bits (x87 / TM5800 compatible)
FPSR_IE = 0x0001   # Invalid operation
FPSR_DE = 0x0002   # Denormal operand
FPSR_ZE = 0x0004   # Zero divide
FPSR_OE = 0x0008   # Overflow
FPSR_UE = 0x0010   # Underflow
FPSR_PE = 0x0020   # Precision / Inexact
FPSR_EXC_MASK = 0x003F
FPSR_C0 = 0x0100
FPSR_C1 = 0x0200
FPSR_C2 = 0x0400
FPSR_C3 = 0x4000
FPSR_CC_MASK = FPSR_C0 | FPSR_C1 | FPSR_C2 | FPSR_C3


def fpcr_prec_rc(fpcr: int) -> tuple[int, int]:
    """Decode (significand_bits, rc) from 16-bit x87/TM5800 FPCR."""
    pc = (fpcr >> 8) & 3
    prec = 24 if pc == 0 else (53 if pc == 2 else 64)
    rc = (fpcr >> 10) & 3
    return prec, rc


def _round_shift_right_ex(sig: int, shift: int, sign: int, rc: int, sticky: bool = False) -> tuple[int, bool]:
    """Right-shift positive integer `sig` by `shift >= 0` with exact IEEE-754 rounding.
    Returns `(rounded_quotient, inexact)`."""
    if shift <= 0:
        return sig << (-shift), sticky
    if shift > sig.bit_length() + 1:
        q = 0
        rem_nonzero = sticky or (sig != 0)
        half = False
        above_half = False
    else:
        q = sig >> shift
        rem_mask = (1 << shift) - 1
        rem = sig & rem_mask
        half_bit = 1 << (shift - 1)
        rem_nonzero = sticky or (rem != 0)
        if rem > half_bit or (rem == half_bit and sticky):
            above_half = True
            half = False
        elif rem == half_bit:
            above_half = False
            half = True
        else:
            above_half = False
            half = False
    if not rem_nonzero:
        return q, False
    if rc == RC_RTZ:
        return q, True
    if rc == RC_RDN:
        return (q + 1 if sign else q), True
    if rc == RC_RUP:
        return (q if sign else q + 1), True
    # RC_RNE
    if above_half or (half and (q & 1)):
        return q + 1, True
    return q, True


def _round_shift_right(sig: int, shift: int, sign: int, rc: int, sticky: bool = False) -> int:
    return _round_shift_right_ex(sig, shift, sign, rc, sticky)[0]


def _unpack_ext80(ext: int) -> tuple[int, int, int, str]:
    """Unpack 80-bit extended into (sign, unbiased_exp, sig64_norm, kind).
    kind in ('zero', 'finite', 'inf', 'nan').
    For 'finite', sig is normalized so (1 << 63) <= sig < (1 << 64) and
    |val| = sig * 2^(unbiased_exp - 63).
    """
    sign = (ext >> 79) & 1
    e80 = (ext >> 64) & EXT_EXP_MASK
    sig = ext & EXT_SIG_MASK
    if e80 == 0x7FFF:
        if sig == EXT_INT_BIT:
            return sign, 0, sig, "inf"
        return sign, 0, sig, "nan"
    if sig == 0:
        return sign, 0, 0, "zero"
    if e80 == 0:
        # 80-bit subnormal
        bl = sig.bit_length()
        sh = 64 - bl
        return sign, -16382 - sh, sig << sh, "finite"
    exp = e80 - 16383
    if (sig & EXT_INT_BIT) == 0:
        # Unnormal input: normalize
        bl = sig.bit_length()
        sh = 64 - bl
        return sign, exp - sh, sig << sh, "finite"
    return sign, exp, sig, "finite"


def _is_snan(kind: str, sig: int) -> bool:
    return kind == "nan" and (sig & EXT_QNAN_BIT) == 0


def _quieten_nan(sign: int, sig: int) -> int:
    return (sign << 79) | (0x7FFF << 64) | EXT_INT_BIT | EXT_QNAN_BIT | (sig & EXT_SIG_MASK)


def _pack_ext80_ex(sign: int, exp: int, sig: int, sig_bits: int, prec: int, rc: int, sticky: bool = False) -> tuple[int, int]:
    """Normalize and round positive `sig` (with value sig * 2^(exp - (sig_bits - 1)))
    to `prec` bits (24, 53, or 64) and pack as 80-bit extended. Returns `(ext80, fpsr_exc)`."""
    if sig == 0:
        return sign << 79, 0
    bl = sig.bit_length()
    exp += bl - sig_bits
    if exp < -16382:
        sub_shift = (bl - prec) + (-16382 - exp)
        m, inexact = _round_shift_right_ex(sig, sub_shift, sign, rc, sticky)
        exc = (FPSR_UE | FPSR_PE) if inexact else 0
        if m == 0:
            return sign << 79, exc
        if m >= (1 << prec):
            return (sign << 79) | (1 << 64) | (m << (64 - prec - 1) if m > (1 << prec) else EXT_INT_BIT), exc
        return (sign << 79) | (m << (64 - prec)), exc

    rshift = bl - prec
    if rshift > 0:
        m, inexact = _round_shift_right_ex(sig, rshift, sign, rc, sticky)
    else:
        m = sig << (-rshift)
        inexact = sticky
        if sticky:
            if (rc == RC_RDN and sign) or (rc == RC_RUP and not sign):
                m += 1
    if m == (1 << prec):
        m >>= 1
        exp += 1
    if exp > 16383:
        exc = FPSR_OE | FPSR_PE
        if rc == RC_RNE or (rc == RC_RDN and sign) or (rc == RC_RUP and not sign):
            return (sign << 79) | (0x7FFF << 64) | EXT_INT_BIT, exc
        max_sig = ((1 << prec) - 1) << (64 - prec)
        return (sign << 79) | (0x7FFE << 64) | max_sig, exc
    return (sign << 79) | ((exp + 16383) << 64) | (m << (64 - prec)), (FPSR_PE if inexact else 0)


def _pack_ext80(sign: int, exp: int, sig: int, sig_bits: int, prec: int, rc: int, sticky: bool = False) -> int:
    return _pack_ext80_ex(sign, exp, sig, sig_bits, prec, rc, sticky)[0]


def f32_to_ext80(u32: int) -> int:
    """Lossless IEEE-754 binary32 -> 80-bit extended (TM5800 FLD k=2)."""
    u32 &= 0xFFFFFFFF
    sign = (u32 >> 31) & 1
    exp = (u32 >> 23) & 0xFF
    frac = u32 & 0x7FFFFF
    if exp == 0:
        if frac == 0:
            return sign << 79
        bl = frac.bit_length()
        sh = 64 - bl
        e80 = (16383 - 126) - (24 - bl)
        return (sign << 79) | (e80 << 64) | (frac << sh)
    if exp == 0xFF:
        if frac == 0:
            return (sign << 79) | (0x7FFF << 64) | EXT_INT_BIT
        # Preserve bit 22 (sNaN vs qNaN) in ext80 bit 62 (EXT_QNAN_BIT)
        return (sign << 79) | (0x7FFF << 64) | EXT_INT_BIT | (frac << 40)
    e80 = exp - 127 + 16383
    return (sign << 79) | (e80 << 64) | EXT_INT_BIT | (frac << 40)


def f64_to_ext80(u64: int) -> int:
    """Lossless IEEE-754 binary64 -> 80-bit extended (TM5800 FLD k=3)."""
    u64 &= 0xFFFFFFFFFFFFFFFF
    sign = (u64 >> 63) & 1
    exp = (u64 >> 52) & 0x7FF
    frac = u64 & ((1 << 52) - 1)
    if exp == 0:
        if frac == 0:
            return sign << 79
        bl = frac.bit_length()
        sh = 64 - bl
        e80 = (16383 - 1022) - (53 - bl)
        return (sign << 79) | (e80 << 64) | (frac << sh)
    if exp == 0x7FF:
        if frac == 0:
            return (sign << 79) | (0x7FFF << 64) | EXT_INT_BIT
        # Preserve bit 51 (sNaN vs qNaN) in ext80 bit 62 (EXT_QNAN_BIT)
        return (sign << 79) | (0x7FFF << 64) | EXT_INT_BIT | (frac << 11)
    e80 = exp - 1023 + 16383
    return (sign << 79) | (e80 << 64) | EXT_INT_BIT | (frac << 11)


def _ext80_to_ieee_ex(ext: int, rc: int, exp_bits: int, frac_bits: int) -> tuple[int, int]:
    bias = (1 << (exp_bits - 1)) - 1
    max_e = (1 << exp_bits) - 1
    min_norm_e = 1 - bias
    sign_shift = exp_bits + frac_bits
    frac_mask = (1 << frac_bits) - 1

    sign, exp, sig, kind = _unpack_ext80(ext)
    if kind == "zero":
        return sign << sign_shift, 0
    if kind == "inf":
        return (sign << sign_shift) | (max_e << frac_bits), 0
    if kind == "nan":
        exc = FPSR_IE if _is_snan(kind, sig) else 0
        qbit = 1 << (frac_bits - 1)
        payload = (sig >> (63 - frac_bits)) & frac_mask
        return (sign << sign_shift) | (max_e << frac_bits) | qbit | payload, exc

    # Finite non-zero: |val| = sig * 2^(exp - 63), with 2^63 <= sig < 2^64
    if exp < min_norm_e:
        rshift = (63 - frac_bits) + (min_norm_e - exp)
        m, inexact = _round_shift_right_ex(sig, rshift, sign, rc)
        # x87 sets UE on tininess before rounding when inexact (masked exceptions)
        exc = (FPSR_UE | FPSR_PE) if inexact else 0
        if m == (1 << frac_bits):
            return (sign << sign_shift) | (1 << frac_bits), exc
        return (sign << sign_shift) | (m & frac_mask), exc

    rshift = 63 - frac_bits
    m, inexact = _round_shift_right_ex(sig, rshift, sign, rc)
    if m == (1 << (frac_bits + 1)):
        m >>= 1
        exp += 1
    biased = exp + bias
    if biased >= max_e:
        exc = FPSR_OE | FPSR_PE
        if rc == RC_RNE or (rc == RC_RDN and sign) or (rc == RC_RUP and not sign):
            return (sign << sign_shift) | (max_e << frac_bits), exc
        return (sign << sign_shift) | ((max_e - 1) << frac_bits) | frac_mask, exc
    return (sign << sign_shift) | (biased << frac_bits) | (m & frac_mask), (FPSR_PE if inexact else 0)


def ext80_to_f32_ex(ext: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FE2S (0x398/0x39C): 80-bit extended -> (IEEE-754 binary32 bits, fpsr_exc)."""
    _, rc = fpcr_prec_rc(fpcr)
    return _ext80_to_ieee_ex(ext, rc, 8, 23)


def ext80_to_f64_ex(ext: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FE2D (0x3B8/0x3BC): 80-bit extended -> (IEEE-754 binary64 bits, fpsr_exc)."""
    _, rc = fpcr_prec_rc(fpcr)
    return _ext80_to_ieee_ex(ext, rc, 11, 52)


def ext80_to_f32(ext: int, fpcr: int) -> int:
    return ext80_to_f32_ex(ext, fpcr)[0]


def ext80_to_f64(ext: int, fpcr: int) -> int:
    return ext80_to_f64_ex(ext, fpcr)[0]


def int_to_ext80(val: int, bits: int) -> int:
    """TM5800 FI2E (16), FL2E (32), FX2E (64): signed integer -> 80-bit extended."""
    mask = (1 << bits) - 1
    u = val & mask
    if u == 0:
        return 0
    sign_bit = 1 << (bits - 1)
    if u & sign_bit:
        sign = 1
        mag = (1 << bits) - u
    else:
        sign = 0
        mag = u
    bl = mag.bit_length()
    sig = mag << (64 - bl)
    exp = (bl - 1) + 16383
    return (sign << 79) | (exp << 64) | sig


def ext80_to_int_ex(ext: int, bits: int, rc: int) -> tuple[int, int]:
    """TM5800 FE2I/FE2L/FE2X (per FPCR rc) and FTNC16/32/64 (rc=RC_RTZ):
    80-bit extended -> (signed `bits`-bit two's complement integer, fpsr_exc).
    Returns x87 indefinite integer (1 << (bits - 1)) + FPSR_IE on NaN/Inf/overflow.
    """
    indef = 1 << (bits - 1)
    sign, exp, sig, kind = _unpack_ext80(ext)
    if kind == "zero":
        return 0, 0
    if kind in ("inf", "nan"):
        return indef, FPSR_IE
    if exp >= bits:
        return indef, FPSR_IE
    rshift = 63 - exp
    mag, inexact = _round_shift_right_ex(sig, rshift, sign, rc)
    sval = -mag if sign else mag
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if sval < lo or sval > hi:
        return indef, FPSR_IE
    return sval & ((1 << bits) - 1), (FPSR_PE if inexact else 0)


def ext80_to_int(ext: int, bits: int, rc: int) -> int:
    return ext80_to_int_ex(ext, bits, rc)[0]


def fadd_ext80_ex(a: int, b: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FADD (0x340/0x344) -> (ext80, fpsr_exc)."""
    prec, rc = fpcr_prec_rc(fpcr)
    sa, ea, ma, ka = _unpack_ext80(a)
    sb, eb, mb, kb = _unpack_ext80(b)
    if ka == "nan" or kb == "nan":
        exc = FPSR_IE if (_is_snan(ka, ma) or _is_snan(kb, mb)) else 0
        return (_quieten_nan(sa, ma) if ka == "nan" else _quieten_nan(sb, mb)), exc
    if ka == "inf" or kb == "inf":
        if ka == "inf" and kb == "inf":
            if sa != sb:
                return EXT_QNAN_INDEF, FPSR_IE
            return a, 0
        return (a if ka == "inf" else b), 0
    if ka == "zero" and kb == "zero":
        if sa == sb:
            return sa << 79, 0
        return ((1 << 79) if rc == RC_RDN else 0), 0
    if ka == "zero":
        return _pack_ext80_ex(sb, eb, mb, 64, prec, rc)
    if kb == "zero":
        return _pack_ext80_ex(sa, ea, ma, 64, prec, rc)

    if ea < eb or (ea == eb and ma < mb):
        sa, ea, ma, sb, eb, mb = sb, eb, mb, sa, ea, ma
    diff = ea - eb
    if sa == sb:
        if diff > 68:
            return _pack_ext80_ex(sa, ea, ma, 64, prec, rc, sticky=True)
        ma_s = ma << 3
        mb_s = (mb << 3) >> diff
        sticky = (mb & ((1 << max(0, diff - 3)) - 1)) != 0 if diff > 3 else False
        return _pack_ext80_ex(sa, ea, ma_s + mb_s, 67, prec, rc, sticky=sticky)

    if diff == 0 and ma == mb:
        return ((1 << 79) if rc == RC_RDN else 0), 0
    if diff > 68:
        res = (ma << 3) - 1
        return _pack_ext80_ex(sa, ea, res, 67, prec, rc, sticky=True)
    ma_s = ma << 3
    rem_mask = (1 << max(0, diff - 3)) - 1 if diff > 3 else 0
    sticky = (mb & rem_mask) != 0 if diff > 3 else False
    mb_s = (mb << 3) >> diff
    res = ma_s - mb_s - (1 if sticky else 0)
    return _pack_ext80_ex(sa, ea, res, 67, prec, rc, sticky=sticky)


def fadd_ext80(a: int, b: int, fpcr: int) -> int:
    return fadd_ext80_ex(a, b, fpcr)[0]


def fsub_ext80_ex(a: int, b: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FSUB (0x348/0x34C): a - b -> (ext80, fpsr_exc)."""
    sa, _, ma, ka = _unpack_ext80(a)
    sb, _, mb, kb = _unpack_ext80(b)
    if ka == "nan" or kb == "nan":
        exc = FPSR_IE if (_is_snan(ka, ma) or _is_snan(kb, mb)) else 0
        return (_quieten_nan(sa, ma) if ka == "nan" else _quieten_nan(sb, mb)), exc
    return fadd_ext80_ex(a, b ^ EXT_SIGN_BIT, fpcr)


def fsub_ext80(a: int, b: int, fpcr: int) -> int:
    return fsub_ext80_ex(a, b, fpcr)[0]


def fmul_ext80_ex(a: int, b: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FMUL (0x320/0x324): a * b -> (ext80, fpsr_exc)."""
    prec, rc = fpcr_prec_rc(fpcr)
    sa, ea, ma, ka = _unpack_ext80(a)
    sb, eb, mb, kb = _unpack_ext80(b)
    if ka == "nan" or kb == "nan":
        exc = FPSR_IE if (_is_snan(ka, ma) or _is_snan(kb, mb)) else 0
        return (_quieten_nan(sa, ma) if ka == "nan" else _quieten_nan(sb, mb)), exc
    sr = sa ^ sb
    if (ka == "inf" and kb == "zero") or (ka == "zero" and kb == "inf"):
        return EXT_QNAN_INDEF, FPSR_IE
    if ka == "inf" or kb == "inf":
        return (sr << 79) | (0x7FFF << 64) | EXT_INT_BIT, 0
    if ka == "zero" or kb == "zero":
        return sr << 79, 0
    prod = ma * mb
    return _pack_ext80_ex(sr, ea + eb, prod, 127, prec, rc)


def fmul_ext80(a: int, b: int, fpcr: int) -> int:
    return fmul_ext80_ex(a, b, fpcr)[0]


def fdiv_ext80_ex(a: int, b: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FDIV (0x328/0x32C): a / b -> (ext80, fpsr_exc)."""
    prec, rc = fpcr_prec_rc(fpcr)
    sa, ea, ma, ka = _unpack_ext80(a)
    sb, eb, mb, kb = _unpack_ext80(b)
    if ka == "nan" or kb == "nan":
        exc = FPSR_IE if (_is_snan(ka, ma) or _is_snan(kb, mb)) else 0
        return (_quieten_nan(sa, ma) if ka == "nan" else _quieten_nan(sb, mb)), exc
    sr = sa ^ sb
    if (ka == "zero" and kb == "zero") or (ka == "inf" and kb == "inf"):
        return EXT_QNAN_INDEF, FPSR_IE
    if kb == "zero":
        return (sr << 79) | (0x7FFF << 64) | EXT_INT_BIT, FPSR_ZE
    if ka == "inf":
        return (sr << 79) | (0x7FFF << 64) | EXT_INT_BIT, 0
    if ka == "zero" or kb == "inf":
        return sr << 79, 0
    shift = prec + 2
    q, rem = divmod(ma << shift, mb)
    return _pack_ext80_ex(sr, ea - eb, q, shift + 1, prec, rc, sticky=(rem != 0))


def fdiv_ext80(a: int, b: int, fpcr: int) -> int:
    return fdiv_ext80_ex(a, b, fpcr)[0]


def fsqrt_ext80_ex(a: int, fpcr: int) -> tuple[int, int]:
    """TM5800 FSQRT (0x3E8/0x3EC): sqrt(a) -> (ext80, fpsr_exc)."""
    prec, rc = fpcr_prec_rc(fpcr)
    sa, ea, ma, ka = _unpack_ext80(a)
    if ka == "nan":
        return _quieten_nan(sa, ma), (FPSR_IE if _is_snan(ka, ma) else 0)
    if ka == "zero":
        return sa << 79, 0
    if sa:
        return EXT_QNAN_INDEF, FPSR_IE
    if ka == "inf":
        return a, 0
    k = prec + 3
    s = max(0, 2 * k - 63)
    if ((ea - 63 - s) & 1) != 0:
        s += 1
    shifted = ma << s
    q = math.isqrt(shifted)
    rem = shifted - q * q
    out_exp_lsb = (ea - 63 - s) // 2
    bl = q.bit_length()
    return _pack_ext80_ex(0, out_exp_lsb + bl - 1, q, bl, prec, rc, sticky=(rem != 0))


def fsqrt_ext80(a: int, fpcr: int) -> int:
    return fsqrt_ext80_ex(a, fpcr)[0]


def fcom_ext80_ex(a: int, b: int, *, unordered: bool = False) -> tuple[int, int]:
    """TM5800 FCOM (unordered=False) / FUCOM (unordered=True) -> (cc_bits, fpsr_exc).
    FCOM raises FPSR_IE on any NaN; FUCOM raises FPSR_IE only on sNaN."""
    sa, ea, ma, ka = _unpack_ext80(a)
    sb, eb, mb, kb = _unpack_ext80(b)
    if ka == "nan" or kb == "nan":
        if unordered:
            exc = FPSR_IE if (_is_snan(ka, ma) or _is_snan(kb, mb)) else 0
        else:
            exc = FPSR_IE
        return FPSR_C3 | FPSR_C2 | FPSR_C0, exc
    if ka == "zero" and kb == "zero":
        return FPSR_C3, 0
    if sa != sb:
        return (FPSR_C0 if sa else 0), 0
    if ka == "inf" and kb == "inf":
        return FPSR_C3, 0
    if ka == "inf":
        return (FPSR_C0 if sa else 0), 0
    if kb == "inf":
        return (0 if sa else FPSR_C0), 0
    if ka == "zero":
        return (0 if sb else FPSR_C0), 0
    if kb == "zero":
        return (FPSR_C0 if sa else 0), 0
    if (ea, ma) == (eb, mb):
        return FPSR_C3, 0
    a_gt_mag = (ea, ma) > (eb, mb)
    a_gt = (not a_gt_mag) if sa else a_gt_mag
    return (0 if a_gt else FPSR_C0), 0


def fcom_ext80(a: int, b: int) -> int:
    return fcom_ext80_ex(a, b, unordered=False)[0]


def fbrcc_taken(fpsr: int, cc: int) -> bool:
    """Evaluate TM5800 FBRCC condition code (top3=6, cc=(w>>25)&15) against FPSR."""
    c0 = bool(fpsr & FPSR_C0)
    c2 = bool(fpsr & FPSR_C2)
    c3 = bool(fpsr & FPSR_C3)
    if cc == 2:   # B:  C0 == 1 (< or unord)
        return c0
    if cc == 3:   # AE: C0 == 0 (>= and ordered)
        return not c0
    if cc == 4:   # E:  C3 == 1 (== or unord)
        return c3
    if cc == 5:   # NE: C3 == 0 (!= and ordered)
        return not c3
    if cc == 6:   # BE: C0 == 1 || C3 == 1 (<= or unord)
        return c0 or c3
    if cc == 7:   # A:  C0 == 0 && C3 == 0 (> and ordered)
        return (not c0) and (not c3)
    if cc == 10:  # P:  C2 == 1 (unordered)
        return c2
    if cc == 11:  # NP: C2 == 0 (ordered)
        return not c2
    raise ValueError(f"unsupported FBRCC cc={cc}")
