"""Motorola 68040 on-chip FPU for the 68040 reference core (`m68k_040.py`).

Implements the 68040 *hardware* FPU subset and makes everything else trap the
way real silicon does, so a guest FPSP (Motorola's 68040 Floating-Point Software
Package, shipped in Quadra ROMs / Linux) can emulate it:

- FP0-FP7 are 80-bit extended values (`State.fp`, int: sign<<79 | exp<<64 | mantissa);
  FPCR / FPSR / FPIAR.
- Hardware ops: FMOVE (all formats except packed), FMOVEM (data static/dynamic,
  control registers), FADD/FSUB/FMUL/FDIV/FSQRT/FABS/FNEG/FCMP/FTST/FSGLMUL/
  FSGLDIV and the FSxxx/FDxxx rounding variants, FBcc/FScc/FDBcc/FTRAPcc (all 32
  predicates incl. BSUN), FNOP, FSAVE/FRESTORE.
- Arithmetic is exact (sticky-bit rounding, all 4 rounding modes, X/S/D rounding
  precision) via `tm5_fpu`.
- 68040-unimplemented instructions (FINT/FINTRZ, FMOD/FREM, FSCALE, FGETEXP/FGETMAN,
  transcendentals, FMOVECR, undefined opmodes $00-$3F) raise the unimplemented
  F-line exception: vector 11, format $2, stacked PC = next instruction, address =
  operand EA, FPIAR = instruction.  The following FSAVE returns the 68040 "UNIMP"
  state frame (version $41, size $30) carrying CMDREG1B, STAG/DTAG, ETEMP (source
  as extended) and FPTEMP (destination register), exactly where the FPSP reads them.
- Packed-decimal operands raise the unsupported-data-type exception (vector 55).
"""

from __future__ import annotations

import importlib.util

from m68k_040 import M32, S_BIT, Exc, Illegal, Ins, _ea, _mk, _s16, h_line_f

# ---------------------------------------------------------------------------
# Exact arithmetic core: a private copy of `tm5_fpu` (exact x87-style 80-bit
# arithmetic) with the extended-format unpack/pack replaced by the 68881/68040
# rules: biased exponent 0 means 2^-16383 with an explicit integer bit, so
# results only denormalise below 2^-16383 (x87 uses 2^-16382), and exponent-0
# numbers with the integer bit set are ordinary values.
# ---------------------------------------------------------------------------


def _load_core():
    spec = importlib.util.find_spec("tm5_fpu")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load_core()


def _m68k_unpack(ext: int) -> tuple[int, int, int, str]:
    sign = (ext >> 79) & 1
    e80 = (ext >> 64) & 0x7FFF
    sig = ext & ((1 << 64) - 1)
    if e80 == 0x7FFF:
        if (sig & ((1 << 63) - 1)) == 0:
            return sign, 0, 1 << 63, "inf"
        return sign, 0, sig, "nan"
    if sig == 0:
        return sign, 0, 0, "zero"
    sh = 64 - sig.bit_length()
    return sign, e80 - 16383 - sh, sig << sh, "finite"


def _m68k_pack(sign: int, exp: int, sig: int, sig_bits: int, prec: int, rc: int,
               sticky: bool = False) -> tuple[int, int]:
    if sig == 0:
        return sign << 79, 0
    bl = sig.bit_length()
    exp += bl - sig_bits
    if exp < -16383:
        m, inexact = X._round_shift_right_ex(sig, (bl - prec) + (-16383 - exp), sign, rc, sticky)
        exc = (X.FPSR_UE | X.FPSR_PE) if inexact else 0
        if m == 0:
            return sign << 79, exc
        if m >= (1 << prec):
            return (sign << 79) | (1 << 63), exc
        return (sign << 79) | (m << (64 - prec)), exc
    rshift = bl - prec
    if rshift > 0:
        m, inexact = X._round_shift_right_ex(sig, rshift, sign, rc, sticky)
    else:
        m = sig << (-rshift)
        inexact = sticky
        if sticky and ((rc == X.RC_RDN and sign) or (rc == X.RC_RUP and not sign)):
            m += 1
    if m == (1 << prec):
        m >>= 1
        exp += 1
    if exp > 16383:
        exc = X.FPSR_OE | X.FPSR_PE
        if rc == X.RC_RNE or (rc == X.RC_RDN and sign) or (rc == X.RC_RUP and not sign):
            return (sign << 79) | (0x7FFF << 64) | (1 << 63), exc
        return (sign << 79) | (0x7FFE << 64) | (((1 << prec) - 1) << (64 - prec)), exc
    return (sign << 79) | ((exp + 16383) << 64) | (m << (64 - prec)), (X.FPSR_PE if inexact else 0)


X._unpack_ext80 = _m68k_unpack
X._pack_ext80_ex = _m68k_pack


MANT = (1 << 64) - 1
FRAC = (1 << 63) - 1
INT_BIT = 1 << 63
QBIT = 1 << 62
SIGN = 1 << 79
DEFAULT_NAN = (0x7FFF << 64) | MANT
INF = 0x7FFF << 64

# FPSR exception byte (bits 15-8), as a byte
E_BSUN, E_SNAN, E_OPERR, E_OVFL, E_UNFL, E_DZ, E_INEX2, E_INEX1 = 0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01
# FPSR condition codes (bits 27-24), as a nibble
CC_N, CC_Z, CC_I, CC_NAN = 8, 4, 2, 1

FPCR_MASK = 0x0000FFF0
FPSR_MASK = 0x0FFFFFF8

UNIMP_VEC = 11
UNSUPP_VEC = 55
BSUN_VEC = 48

_RC = (X.RC_RNE, X.RC_RTZ, X.RC_RDN, X.RC_RUP)       # m68k RN, RZ, RM, RP
_PC = (3, 0, 2, 3)                                   # m68k X, S, D, (undefined->X) -> x87 PC field
_PREC_BITS = (64, 24, 53, 64)

# Size code -> bytes
_SZ = {0: 4, 1: 4, 2: 12, 3: 12, 4: 2, 5: 8, 6: 1}

# Opmodes implemented in 68040 hardware: opmode -> (operation, forced precision or None)
_HW = {
    0x00: ("move", None), 0x40: ("move", 1), 0x44: ("move", 2),
    0x04: ("sqrt", None), 0x41: ("sqrt", 1), 0x45: ("sqrt", 2),
    0x18: ("abs", None), 0x58: ("abs", 1), 0x5C: ("abs", 2),
    0x1A: ("neg", None), 0x5A: ("neg", 1), 0x5E: ("neg", 2),
    0x20: ("div", None), 0x60: ("div", 1), 0x64: ("div", 2),
    0x22: ("add", None), 0x62: ("add", 1), 0x66: ("add", 2),
    0x23: ("mul", None), 0x63: ("mul", 1), 0x67: ("mul", 2),
    0x28: ("sub", None), 0x68: ("sub", 1), 0x6C: ("sub", 2),
    0x24: ("sgldiv", None), 0x27: ("sglmul", None),
    0x38: ("cmp", None), 0x3A: ("tst", None),
}


# ---------------------------------------------------------------------------
# Extended-precision helpers
# ---------------------------------------------------------------------------


def _exp(x: int) -> int:
    return (x >> 64) & 0x7FFF


def is_nan(x: int) -> bool:
    return ((x >> 64) & 0x7FFF) == 0x7FFF and (x & FRAC) != 0


def is_snan(x: int) -> bool:
    return is_nan(x) and not (x & QBIT)


def is_inf(x: int) -> bool:
    return ((x >> 64) & 0x7FFF) == 0x7FFF and (x & FRAC) == 0


def is_zero(x: int) -> bool:
    return ((x >> 64) & 0x7FFF) != 0x7FFF and (x & MANT) == 0


def _canon(x: int) -> int:
    """Input canonicalisation for tm5_fpu (x87 wants the integer bit set on Inf)."""
    if ((x >> 64) & 0x7FFF) == 0x7FFF and (x & FRAC) == 0:
        return x | INT_BIT
    return x


def _out(x: int) -> int:
    """tm5_fpu result -> m68k form (default Inf has a zero integer bit, like QEMU/68040)."""
    if ((x >> 64) & 0x7FFF) == 0x7FFF and (x & FRAC) == 0:
        return (x & SIGN) | INF
    return x


def cc_of(x: int) -> int:
    cc = CC_N if x & SIGN else 0
    if is_nan(x):
        return cc | CC_NAN
    if is_inf(x):
        return cc | CC_I
    if (x & MANT) == 0:
        return cc | CC_Z
    return cc


def _exc_x87(f: int) -> int:
    e = 0
    if f & X.FPSR_IE:
        e |= E_OPERR
    if f & X.FPSR_ZE:
        e |= E_DZ
    if f & X.FPSR_OE:
        e |= E_OVFL
    if f & X.FPSR_UE:
        e |= E_UNFL
    if f & X.FPSR_PE:
        e |= E_INEX2
    return e


def accrued(e: int) -> int:
    a = 0
    if e & (E_BSUN | E_SNAN | E_OPERR):
        a |= 0x80
    if e & E_OVFL:
        a |= 0x40
    if (e & E_UNFL) and (e & E_INEX2):
        a |= 0x20
    if e & E_DZ:
        a |= 0x10
    if e & (E_INEX1 | E_INEX2 | E_OVFL):
        a |= 0x08
    return a


def x87cw(fpcr: int, prec: int | None = None) -> int:
    p = (fpcr >> 6) & 3 if prec is None else prec
    return (_RC[(fpcr >> 4) & 3] << 10) | (_PC[p] << 8)


def _nan2(a: int, b: int) -> tuple[int, int]:
    """NaN propagation like QEMU's m68k softfloat (float_2nan_prop_ab)."""
    e = E_SNAN if (is_snan(a) or is_snan(b)) else 0
    r = a if is_nan(a) else b
    return r | QBIT, e


def _fix(r: int, f: int) -> tuple[int, int]:
    e = _exc_x87(f)
    if f & X.FPSR_IE:
        return DEFAULT_NAN, e
    return _out(r), e


def round_to(x: int, prec_bits: int, rc: int) -> tuple[int, int]:
    """Round a value to `prec_bits` significand bits (extended exponent range)."""
    if is_nan(x):
        return x | QBIT, (E_SNAN if not x & QBIT else 0)
    if is_inf(x):
        return (x & SIGN) | INF, 0
    if (x & MANT) == 0:
        return x & SIGN, 0
    s, e, m, _k = X._unpack_ext80(x)
    r, f = X._pack_ext80_ex(s, e, m, 64, prec_bits, rc)
    return _fix(r, f)


def arith(op: str, src: int, dst: int, fpcr: int, prec: int | None) -> tuple[int, int]:
    """Returns (result, exception byte).  Result is the new destination (or cc source)."""
    cw = x87cw(fpcr, prec)
    pbits = _PREC_BITS[(fpcr >> 6) & 3 if prec is None else prec]
    rc = _RC[(fpcr >> 4) & 3]
    if op == "move":
        return round_to(src, pbits, rc)
    if op == "abs":
        return round_to(src & ~SIGN, pbits, rc)
    if op == "neg":
        return round_to(src ^ SIGN, pbits, rc)
    if op == "sqrt":
        if is_nan(src):
            return src | QBIT, (E_SNAN if not src & QBIT else 0)
        return _fix(*X.fsqrt_ext80_ex(_canon(src), cw))
    if op == "add":
        if is_nan(src) or is_nan(dst):
            return _nan2(src, dst)
        return _fix(*X.fadd_ext80_ex(_canon(src), _canon(dst), cw))
    if op == "sub":
        if is_nan(src) or is_nan(dst):
            return _nan2(dst, src)
        return _fix(*X.fsub_ext80_ex(_canon(dst), _canon(src), cw))
    if op == "mul":
        if is_nan(src) or is_nan(dst):
            return _nan2(src, dst)
        return _fix(*X.fmul_ext80_ex(_canon(src), _canon(dst), cw))
    if op == "div":
        if is_nan(src) or is_nan(dst):
            return _nan2(dst, src)
        if is_inf(dst) and is_zero(src):
            return ((dst ^ src) & SIGN) | INF, 0
        return _fix(*X.fdiv_ext80_ex(_canon(dst), _canon(src), cw))
    if op in ("sglmul", "sgldiv"):
        a, b = (src, dst) if op == "sglmul" else (dst, src)
        if is_nan(a) or is_nan(b):
            return _nan2(a, b)
        a = round_to(a, 24, X.RC_RTZ)[0]
        b = round_to(b, 24, X.RC_RTZ)[0]
        cw = x87cw(fpcr, 1)
        if op == "sglmul":
            return _fix(*X.fmul_ext80_ex(_canon(a), _canon(b), cw))
        return _fix(*X.fdiv_ext80_ex(_canon(a), _canon(b), cw))
    raise AssertionError(op)


def compare(src: int, dst: int) -> tuple[int, int]:
    """FCMP: condition codes of (dst - src) -> (cc nibble, exception byte)."""
    if is_nan(src) or is_nan(dst):
        return CC_NAN, (E_SNAN if (is_snan(src) or is_snan(dst)) else 0)
    c, _f = X.fcom_ext80_ex(_canon(dst), _canon(src), unordered=True)
    if c & X.FPSR_C3:
        return CC_Z, 0
    if c & X.FPSR_C0:
        return CC_N, 0
    return 0, 0


def to_int(x: int, bits: int, fpcr: int) -> tuple[int, int]:
    """Convert to a `bits`-bit integer (68040: OPERR + saturation on overflow/NaN/Inf)."""
    hi = (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1))
    msk = (1 << bits) - 1
    if is_nan(x):
        return (hi if not x & SIGN else lo) & msk, E_OPERR | (E_SNAN if not x & QBIT else 0)
    if is_inf(x):
        return (lo if x & SIGN else hi) & msk, E_OPERR
    v, f = X.ext80_to_int_ex(_canon(x), bits, _RC[(fpcr >> 4) & 3])
    if f & X.FPSR_IE:
        return (lo if x & SIGN else hi) & msk, E_OPERR
    return v & msk, (E_INEX2 if f & X.FPSR_PE else 0)


def to_ieee(x: int, single: bool, fpcr: int) -> tuple[int, int]:
    rc = _RC[(fpcr >> 4) & 3]
    if single:
        r, f = X._ext80_to_ieee_ex(_canon(x), rc, 8, 23)
    else:
        r, f = X._ext80_to_ieee_ex(_canon(x), rc, 11, 52)
    if is_nan(x):
        return r, (E_SNAN if not x & QBIT else 0)
    return r, _exc_x87(f)


def from_raw(sc: int, raw: int) -> int:
    if sc == 0:
        return X.int_to_ext80(raw, 32)
    if sc == 4:
        return X.int_to_ext80(raw, 16)
    if sc == 6:
        return X.int_to_ext80(raw, 8)
    if sc == 1:
        return X.f32_to_ext80(raw)
    if sc == 5:
        return X.f64_to_ext80(raw)
    if sc == 2:
        return ((raw >> 80) << 64) | (raw & MANT)
    raise AssertionError(sc)


def ext96(x: int) -> int:
    return (((x >> 64) & 0xFFFF) << 80) | (x & MANT)


_DYADIC = frozenset(("add", "sub", "mul", "div", "cmp", "sglmul", "sgldiv"))


def _unsupported(x: int) -> bool:
    """68040 unsupported extended input: denormal (exp 0) or unnormal (integer bit clear)."""
    e = (x >> 64) & 0x7FFF
    return e != 0x7FFF and (x & MANT) != 0 and (e == 0 or not x & INT_BIT)


def _sd_denorm(sc: int, raw: int) -> bool:
    if sc == 1:
        return (raw & 0x7F800000) == 0 and (raw & 0x7FFFFF) != 0
    return (raw & 0x7FF0000000000000) == 0 and (raw & ((1 << 52) - 1)) != 0


def _from_frame(b: bytes, tag: int) -> int:
    """Decode an ETEMP/FPTEMP operand (exponent bit 15 lives in the tag byte, ETE15/FPTE15)."""
    word = int.from_bytes(b[0:2], "big")
    mant = int.from_bytes(b[4:12], "big")
    sign = word & 0x8000
    f = word & 0x7FFF
    if tag & 0x10 and f & 0x4000:
        f -= 0x8000                                    # normalised denormal: negative exponent
    if f < 0:
        return (sign << 64) | (mant >> min(-f, 64))    # back to an (exact) extended denormal
    return (sign << 64) | (f << 64) | mant


def tag_of(x: int) -> int:
    """68040 FSAVE operand tag byte: tag<<5 | ete15<<4 (0 norm, 1 zero, 2 inf, 3 NaN, 4 denorm/unnorm)."""
    e = _exp(x)
    if e == 0x7FFF:
        return 0x60 if x & FRAC else 0x40
    if (x & MANT) == 0:
        return 0x20
    t = 0x00 if (e != 0 and x & INT_BIT) else 0x80
    if e <= 0x3FFF:
        t |= 0x10
    return t


# Condition predicates: FCC[cond & 15][cc nibble]
def _pred(c: int, n: int, z: int, a: int) -> bool:
    return (
        False, z, not (a or z or n), z or not (a or n), n and not (a or z), z or (n and not a),
        not (a or z), not a, a, a or z, a or not (n or z), a or z or not n, a or (n and not z),
        a or z or n, not z, True,
    )[c]


FCC = tuple(tuple(bool(_pred(c, (cc >> 3) & 1, (cc >> 2) & 1, cc & 1)) for cc in range(16)) for c in range(16))


# ---------------------------------------------------------------------------
# FPU object
# ---------------------------------------------------------------------------


class FPU:
    """Per-engine FPU decoder/state (the architectural registers live in `State`)."""

    def __init__(self, m):
        self.m = m
        self.st = m.st
        self.pending: bytes | None = None   # internal state frame for the next FSAVE

    def on_rte(self, fmt: int) -> None:
        pass

    def reset(self) -> None:
        st = self.st
        st.fp = [DEFAULT_NAN] * 8
        st.fpcr = 0
        st.fpsr = 0
        st.fpiar = 0
        self.pending = None

    # -- helpers used by handlers ---------------------------------------------

    def cond(self, st, i, c: int) -> bool:
        cc = (st.fpsr >> 24) & 0xF
        if c & 0x10 and cc & CC_NAN:
            st.fpsr |= (E_BSUN << 8) | 0x80
            if st.fpcr & 0x8000:
                raise Exc("fp-bsun", BSUN_VEC, i.pc)
        return FCC[c & 15][cc]

    def read_bytes(self, a: int, n: int) -> int:
        m = self.m
        if n == 1:
            return m.r8(a)
        if n == 2:
            return m.r16(a)
        v = 0
        for k in range(0, n, 4):
            v = (v << 32) | m.r32((a + k) & M32)
        return v

    def write_bytes(self, a: int, n: int, v: int) -> None:
        m = self.m
        if n == 1:
            m.w8(a, v)
            return
        if n == 2:
            m.w16(a, v)
            return
        for k in range(0, n, 4):
            m.w32((a + k) & M32, (v >> (8 * (n - 4 - k))) & M32)

    def set_result(self, st, reg: int, res: int, exc: int) -> None:
        st.fp[reg] = res
        st.fpsr = (st.fpsr & 0x00FF00FF) | (cc_of(res) << 24) | (exc << 8) | accrued(exc)

    # -- decoding -------------------------------------------------------------

    def decode(self, f, pc: int, w: int, cur: int) -> Ins:
        t = (w >> 6) & 7
        if t == 0:
            return self._general(f, pc, w, cur)
        if t == 1:
            return self._cc_group(f, pc, w, cur)
        if t in (2, 3):
            return self._fbcc(f, pc, w, cur)
        if t == 4:
            return self._fsave(f, pc, w, cur)
        if t == 5:
            return self._frestore(f, pc, w, cur)
        return _linef(pc, cur, w)

    def _source(self, f, w: int, sc: int, cur: int):
        """Build getter(st) -> (raw, ea) for an <ea> source of size code `sc`."""
        mode = (w >> 3) & 7
        reg = w & 7
        n = _SZ[sc]
        if mode == 0:
            if sc not in (0, 1, 4, 6):
                raise Illegal()
            msk = (1 << (8 * n)) - 1
            return (lambda st: (st.d[reg] & msk, 0)), cur
        if mode == 1:
            raise Illegal()
        if mode == 7 and reg == 4:
            if n == 1:
                raw = f(cur) & 0xFF
                cur += 2
            else:
                raw = 0
                for _k in range(n // 2):
                    raw = (raw << 16) | f(cur)
                    cur += 2
            return (lambda st: (raw, 0)), cur
        e, cur = _ea(self.m, f, mode, reg, 0, cur, step=n)
        addr = e.addr
        rb = self.read_bytes

        def g(st):
            a = addr(st)
            return rb(a, n), a
        return g, cur

    def _general(self, f, pc: int, w: int, cur: int) -> Ins:
        ext = f(cur)
        cur += 2
        opclass = ext >> 13
        if opclass in (0, 2):
            return self._arith(f, pc, w, ext, cur)
        if opclass == 3:
            return self._fmove_out(f, pc, w, ext, cur)
        if opclass in (4, 5):
            return self._fmove_ctl(f, pc, w, ext, cur)
        if opclass in (6, 7):
            return self._fmovem(f, pc, w, ext, cur)
        return _linef(pc, cur, w)

    def _arith(self, f, pc: int, w: int, ext: int, cur: int) -> Ins:
        fpu = self
        opmode = ext & 0x7F
        dn = (ext >> 7) & 7
        rm = ext & 0x4000
        sc = (ext >> 10) & 7
        if rm and sc == 7:
            # FMOVECR (68040: unimplemented -> FPSP) with a zero <ea> field; else plain F-line.
            if w != 0xF200:
                return _linef(pc, cur - 2, w)
            i = _mk(h_fcall, "fmovecr", pc, cur)

            def fmovecr(st):
                fpu._unimp(st, i, ext, None, st.fp[dn], 0, False)
            i.aux = fmovecr
            return i
        if rm:
            get, cur = self._source(f, w, sc, cur)
        else:
            sreg = sc

            def get(st):
                return ext96(st.fp[sreg]), 0
            sc = 2
        hw = _HW.get(opmode)
        if hw is None:
            if opmode >= 0x40:
                return _linef(pc, cur, w)
            i = _mk(h_fcall, "funimp", pc, cur)
            packed = rm and sc == 3

            def unimp(st):
                raw, ea = get(st)
                fpu._unimp(st, i, ext, raw if packed else from_raw(sc, raw), st.fp[dn], ea, packed)
            i.aux = unimp
            return i
        op, prec = hw
        i = _mk(h_fcall, "f" + op, pc, cur)
        dyadic = op in _DYADIC
        setr = self.set_result
        chk = self._unsupp_in

        def fop(st):
            raw, ea = get(st)
            fpu.pending = None
            dst = st.fp[dn]
            if sc == 3:
                chk(st, i, ext, sc, raw, None, dst, ea, dyadic)
            x = from_raw(sc, raw)
            if _unsupported(x) or (dyadic and _unsupported(dst)) or (sc in (1, 5) and _sd_denorm(sc, raw)):
                chk(st, i, ext, sc, raw, x, dst, ea, dyadic)
            st.fpiar = i.pc
            if op == "cmp":
                cc, exc = compare(x, dst)
                st.fpsr = (st.fpsr & 0x00FF00FF) | (cc << 24) | (exc << 8) | accrued(exc)
            elif op == "tst":
                exc = E_SNAN if is_snan(x) else 0
                st.fpsr = (st.fpsr & 0x00FF00FF) | (cc_of(x) << 24) | (exc << 8) | accrued(exc)
            else:
                res, exc = arith(op, x, dst, st.fpcr, prec)
                setr(st, dn, res, exc)
        i.aux = fop
        return i

    def _busy_frame(self, ext: int, stag: int, dtag: int, etemp: int, fptemp: int, e_byte: int) -> bytes:
        fr = bytearray(100)
        fr[0] = 0x41
        fr[1] = 0x60
        o = 100 - 52                                   # the last 52 bytes match the UNIMP frame layout
        fr[o + 12] = stag
        fr[o + 16:o + 18] = ext.to_bytes(2, "big")
        fr[o + 20] = dtag
        fr[o + 24] = e_byte
        fr[o + 28:o + 40] = fptemp.to_bytes(12, "big")
        fr[o + 40:o + 52] = etemp.to_bytes(12, "big")
        return bytes(fr)

    def _unsupp_in(self, st, i, ext: int, sc: int, raw: int, x, dst: int, ea: int, dyadic: bool) -> None:
        """Unsupported data type (vector 55, format $0, PC = next instruction) for an opclass 0/2 input.

        The FPSP normalises/unpacks the operands in the BUSY frame and FRESTOREs it; the
        FRESTORE then completes the instruction (see `_complete`)."""
        cmd = ext
        if (cmd & 0x7F) == 0x04:
            cmd |= 0x01                                 # the 040 re-encodes FSQRT as $05
        e_byte = 0x04                                   # E1
        if sc == 3:                                     # packed: raw operand, FPSP unpacks it
            etemp = raw & MANT
            fptemp = (raw >> 64) & M32
            stag = 0
        elif sc in (1, 5) and _sd_denorm(sc, raw):      # single/double denormal: tag 101, raw fraction
            if sc == 1:
                etemp = ((raw >> 31) << 95) | ((raw & 0x7FFFFF) << 40)
            else:
                etemp = ((raw >> 63) << 95) | ((raw & ((1 << 52) - 1)) << 11)
            stag = 0xA0
            fptemp = ext96(dst)
        else:
            etemp = ext96(x)
            stag = tag_of(x)
            fptemp = ext96(dst)
        dtag = tag_of(dst) if dyadic else 0
        if sc == 3:
            fptemp = ext96(dst) & ~M32 | fptemp         # packed long 0 sits in FPTEMP_LO
        self.pending = self._busy_frame(cmd, stag, dtag, etemp, fptemp, e_byte)
        st.fpiar = i.pc
        exc = Exc("fp-unsupported-data", UNSUPP_VEC, i.pc, fmt=0, spc=i.npc)
        exc.keep = True
        raise exc

    def _complete(self, st, fr: bytes) -> None:
        """FRESTORE of a BUSY frame the FPSP prepared: finish the opclass 0/2 instruction."""
        o = len(fr) - 52
        cmd = int.from_bytes(fr[o + 16:o + 18], "big")
        if cmd & 0x2000 or fr[o + 24] & 0x06:         # move-out, or an E1/E3 exception still pending
            return
        opm = cmd & 0x7F
        if opm == 0x05:
            opm = 0x04
        hw = _HW.get(opm)
        if hw is None:
            return
        op, prec = hw
        src = _from_frame(fr[o + 40:o + 52], fr[o + 12])
        dst = _from_frame(fr[o + 28:o + 40], fr[o + 20])
        dn = (cmd >> 7) & 7
        if op == "cmp":
            cc, exc = compare(src, dst)
            st.fpsr = (st.fpsr & 0x00FF00FF) | (cc << 24) | (exc << 8) | (st.fpsr & 0xFF) | accrued(exc)
        elif op == "tst":
            st.fpsr = (st.fpsr & 0x00FF00FF) | (cc_of(src) << 24)
        else:
            res, exc = arith(op, src, dst, st.fpcr, prec)
            self.set_result(st, dn, res, exc)

    def _unimp(self, st, i, ext: int, src, dst: int, ea: int, packed: bool) -> None:
        """Raise the 68040 unimplemented-FP-instruction exception (vector 11, format $2)."""
        fr = bytearray(52)
        fr[0] = 0x41
        fr[1] = 0x30
        fr[16:18] = ext.to_bytes(2, "big")
        fr[20] = tag_of(dst)
        fr[25] = 0x20                                   # T_BYTE: U flag
        fr[28:40] = ext96(dst).to_bytes(12, "big")      # FPTEMP
        if packed:
            fr[24] = 0x04                               # E_BYTE: E1 (packed operand)
            fr[36:40] = ((src >> 64) & M32).to_bytes(4, "big")
            fr[40:44] = b"\0\0\0\0"
            fr[44:52] = (src & MANT).to_bytes(8, "big")
        elif src is not None:
            fr[12] = tag_of(src)
            fr[40:52] = ext96(src).to_bytes(12, "big")  # ETEMP
        self.pending = bytes(fr)
        st.fpiar = i.pc
        exc = Exc("fp-unimplemented", UNIMP_VEC, i.pc, fmt=2, addr=ea, spc=i.npc)
        exc.keep = True
        raise exc

    def _fmove_out(self, f, pc: int, w: int, ext: int, cur: int) -> Ins:
        fpu = self
        sc = (ext >> 10) & 7
        sreg = (ext >> 7) & 7
        mode = (w >> 3) & 7
        reg = w & 7
        if sc in (3, 7):
            n = 12
        else:
            n = _SZ[sc]
        if mode == 0:
            if sc not in (0, 1, 4, 6):
                raise Illegal()
            msk = (1 << (8 * n)) - 1
            inv = ~msk & M32

            def put(st, v):
                st.d[reg] = (st.d[reg] & inv) | (v & msk)

            def addr(st):
                return 0
        elif mode == 1 or (mode == 7 and reg >= 2):
            raise Illegal()
        else:
            e, cur = _ea(self.m, f, mode, reg, 0, cur, step=n)
            addr = e.addr
            wb = self.write_bytes
            put = None
        i = _mk(h_fcall, "fmove_out", pc, cur)

        def fmove_out(st):
            x = st.fp[sreg]
            if sc in (3, 7) or _unsupported(x):
                # packed or denormal/unnormal source: unsupported data type, post-instruction
                # format $3 frame carrying the destination EA; the FPSP converts and stores.
                a = addr(st)
                fpu.pending = fpu._busy_frame(ext, tag_of(x), 0, ext96(x), 0, 0x04)
                st.fpiar = i.pc
                exc = Exc("fp-unsupported-data", UNSUPP_VEC, i.pc, fmt=3, addr=a, spc=i.npc)
                exc.keep = True
                raise exc
            fpcr = st.fpcr
            if sc == 0:
                v, exc = to_int(x, 32, fpcr)
            elif sc == 4:
                v, exc = to_int(x, 16, fpcr)
            elif sc == 6:
                v, exc = to_int(x, 8, fpcr)
            elif sc == 1:
                v, exc = to_ieee(x, True, fpcr)
            elif sc == 5:
                v, exc = to_ieee(x, False, fpcr)
            else:
                v, exc = ext96(x), 0
            if put is not None:
                put(st, v)
            else:
                wb(addr(st), n, v)
            fpu.pending = None
            st.fpiar = i.pc
            st.fpsr = (st.fpsr & 0xFFFF00FF) | (exc << 8) | accrued(exc)
        i.aux = fmove_out
        return i

    def _fmove_ctl(self, f, pc: int, w: int, ext: int, cur: int) -> Ins:
        to_mem = bool(ext & 0x2000)        # opclass 5: control register -> <ea>
        mask = (ext >> 10) & 7
        mode = (w >> 3) & 7
        reg = w & 7
        if mask == 0:
            mask = 0                       # no registers: treated as a no-op transfer
        regs = [r for r, b in (("fpcr", 4), ("fpsr", 2), ("fpiar", 1)) if mask & b]
        count = len(regs)

        def rd(st, name):
            return getattr(st, name)

        def wr(st, name, v):
            if name == "fpcr":
                st.fpcr = v & FPCR_MASK
            elif name == "fpsr":
                st.fpsr = v & FPSR_MASK
            else:
                st.fpiar = v & M32
        if mode in (0, 1):
            if count != 1 or (mode == 1 and regs[0] != "fpiar"):
                raise Illegal()
            name = regs[0]
            i = _mk(h_fcall, "fmove_ctl", pc, cur)
            if to_mem:
                if mode == 0:
                    def ctl(st):
                        st.d[reg] = rd(st, name) & M32
                else:
                    def ctl(st):
                        st.a[reg] = rd(st, name) & M32
            else:
                if mode == 0:
                    def ctl(st):
                        wr(st, name, st.d[reg])
                else:
                    def ctl(st):
                        wr(st, name, st.a[reg])
            i.aux = ctl
            return i
        if mode == 7 and reg == 4:
            if to_mem or count == 0:
                raise Illegal()
            vals = []
            for _r in regs:
                vals.append((f(cur) << 16) | f(cur + 2))
                cur += 4
            i = _mk(h_fcall, "fmove_ctl", pc, cur)

            def ctl_imm(st):
                for name, v in zip(regs, vals):
                    wr(st, name, v)
            i.aux = ctl_imm
            return i
        if mode == 4 and not to_mem or mode == 3 and to_mem:
            raise Illegal()
        if to_mem and mode == 7 and reg >= 2:
            raise Illegal()
        nbytes = 4 * count
        e, cur = _ea(self.m, f, mode, reg, 0, cur, step=nbytes)
        addr = e.addr
        m = self.m
        i = _mk(h_fcall, "fmovem_ctl", pc, cur)

        def ctl_mem(st):
            a = addr(st)
            for k, name in enumerate(regs):
                p = (a + 4 * k) & M32
                if to_mem:
                    m.w32(p, rd(st, name))
                else:
                    wr(st, name, m.r32(p))
        i.aux = ctl_mem
        return i

    def _fmovem(self, f, pc: int, w: int, ext: int, cur: int) -> Ins:
        to_mem = bool(ext & 0x2000)
        mode = (ext >> 11) & 3            # 0 static predec, 1 dynamic predec, 2 static, 3 dynamic
        eam = (w >> 3) & 7
        reg = w & 7
        predec = (mode & 2) == 0
        if predec != (eam == 4):
            raise Illegal()
        if eam in (0, 1) or (eam == 3 and to_mem) or (to_mem and eam == 7 and reg >= 2):
            raise Illegal()
        if eam == 7 and reg == 4:
            raise Illegal()
        dyn = mode & 1
        lst = ext & 0xFF
        dreg = (ext >> 4) & 7
        m = self.m
        fpu = self
        if eam == 4:
            def base(st):
                return st.a[reg]
        elif eam == 3:
            def base(st):
                return st.a[reg]
        else:
            e, cur = _ea(m, f, eam, reg, 0, cur)
            base = e.addr
        i = _mk(h_fcall, "fmovem", pc, cur)

        def fmovem(st):
            msk = (st.d[dreg] & 0xFF) if dyn else lst
            fp = st.fp
            if predec:
                regs = [r for r in range(7, -1, -1) if msk & (1 << r)]   # bit r = FPr
            else:
                regs = [r for r in range(8) if msk & (0x80 >> r)]       # bit 7 = FP0
            a = base(st)
            if predec:
                for r in regs:
                    a = (a - 12) & M32
                    fpu.write_bytes(a, 12, ext96(fp[r]))
                st.a[reg] = a
                return
            for r in regs:
                if to_mem:
                    fpu.write_bytes(a, 12, ext96(fp[r]))
                else:
                    fp[r] = from_raw(2, fpu.read_bytes(a, 12))
                a = (a + 12) & M32
            if eam == 3:
                st.a[reg] = a
        i.aux = fmovem
        return i

    def _cc_group(self, f, pc: int, w: int, cur: int) -> Ins:
        fpu = self
        ext = f(cur)
        cur += 2
        c = ext & 0x3F
        if c >= 32:
            return _linef(pc, cur - 2, w)
        mode = (w >> 3) & 7
        reg = w & 7
        if mode == 1:                       # FDBcc
            disp = _s16(f(cur))
            tgt = (cur + disp) & M32
            cur += 2
            i = _mk(h_fcall, "fdbcc", pc, cur)

            def fdbcc(st):
                st.fpiar = i.pc
                if fpu.cond(st, i, c):
                    return
                d = st.d
                v = (d[reg] - 1) & 0xFFFF
                d[reg] = (d[reg] & 0xFFFF0000) | v
                if v != 0xFFFF:
                    if tgt & 1:
                        raise Exc("address-error", 3, i.pc, fmt=2, addr=tgt)
                    st.pc = tgt
                    raise _Jump()
            i.aux = fdbcc
            i.h = h_fcall_branch
            return i
        if mode == 7 and reg in (2, 3, 4):  # FTRAPcc
            cur += {2: 2, 3: 4, 4: 0}[reg]
            i = _mk(h_fcall, "ftrapcc", pc, cur)

            def ftrapcc(st):
                st.fpiar = i.pc
                if fpu.cond(st, i, c):
                    raise Exc("ftrapcc", 7, i.pc, fmt=2, addr=i.pc, spc=i.npc)
            i.aux = ftrapcc
            return i
        if mode == 7 and reg > 1:
            raise Illegal()
        e, cur = _ea(self.m, f, mode, reg, 1, cur)
        put = e.put
        i = _mk(h_fcall, "fscc", pc, cur)

        def fscc(st):
            st.fpiar = i.pc
            put(st, 0xFF if fpu.cond(st, i, c) else 0)
        i.aux = fscc
        return i

    def _fbcc(self, f, pc: int, w: int, cur: int) -> Ins:
        fpu = self
        c = w & 0x3F
        base = cur
        if w & 0x40:
            disp = ((f(cur) << 16) | f(cur + 2))
            disp = (disp ^ 0x80000000) - 0x80000000
            cur += 4
        else:
            disp = _s16(f(cur))
            cur += 2
        if c >= 32:
            return _linef(pc, base, w)
        tgt = (base + disp) & M32
        if c == 0 and disp == 0 and not w & 0x40:
            i = _mk(h_fcall, "fnop", pc, cur)
            i.aux = _noop
            return i
        i = _mk(h_fcall_branch, "fbcc", pc, cur)

        def fbcc(st):
            if fpu.cond(st, i, c):
                if tgt & 1:
                    raise Exc("address-error", 3, i.pc, fmt=2, addr=tgt)
                st.pc = tgt
                raise _Jump()
        i.aux = fbcc
        return i

    def _fsave(self, f, pc: int, w: int, cur: int) -> Ins:
        fpu = self
        mode = (w >> 3) & 7
        reg = w & 7
        if mode in (0, 1, 3) or (mode == 7 and reg >= 2):
            raise Illegal()
        if mode == 4:
            addr = None
        else:
            e, cur = _ea(self.m, f, mode, reg, 0, cur)
            addr = e.addr
        i = _mk(h_fcall, "fsave", pc, cur)

        def fsave(st):
            if not st.sr & S_BIT:
                raise Exc("privilege-violation", 8, i.pc)
            fr = fpu.pending if fpu.pending is not None else b"\x41\x00\x00\x00"
            if addr is None:
                a = (st.a[reg] - len(fr)) & M32
            else:
                a = addr(st)
            for k in range(0, len(fr), 4):
                fpu.m.w32((a + k) & M32, int.from_bytes(fr[k:k + 4], "big"))
            if addr is None:
                st.a[reg] = a
            fpu.pending = None
        i.aux = fsave
        return i

    def _frestore(self, f, pc: int, w: int, cur: int) -> Ins:
        fpu = self
        mode = (w >> 3) & 7
        reg = w & 7
        if mode in (0, 1, 4) or (mode == 7 and reg == 4) or (mode == 7 and reg > 4):
            raise Illegal()
        if mode == 3:
            addr = None
        else:
            e, cur = _ea(self.m, f, mode, reg, 0, cur)
            addr = e.addr
        i = _mk(h_fcall, "frestore", pc, cur)

        def frestore(st):
            if not st.sr & S_BIT:
                raise Exc("privilege-violation", 8, i.pc)
            m = fpu.m
            a = st.a[reg] if addr is None else addr(st)
            hdr = m.r32(a)
            ver = hdr >> 24
            size = (hdr >> 16) & 0xFF
            if ver == 0:
                total = 4
                fpu.reset()
            elif (ver & 0xF0) == 0x40 and size in (0x00, 0x28, 0x30, 0x60):
                total = 4 + size
                if size == 0:
                    fpu.pending = None
                else:
                    fr = bytearray()
                    for k in range(0, total, 4):
                        fr += m.r32((a + k) & M32).to_bytes(4, "big")
                    fpu.pending = None
                    if size == 0x60:
                        fpu._complete(st, bytes(fr))
                    else:
                        fpu.pending = bytes(fr)
            else:
                raise Exc("format-error", 14, i.pc)
            if addr is None:
                st.a[reg] = (a + total) & M32
        i.aux = frestore
        return i


class _Jump(Exception):
    """Internal: a taken FP branch already set st.pc."""


def _noop(st):
    pass


def _linef(pc: int, end: int, w: int) -> Ins:
    i = _mk(h_line_f, "line_f", pc, end)
    i.imm = w
    return i


def h_fcall(st, i, m):
    i.aux(st)
    st.pc = i.npc


def h_fcall_branch(st, i, m):
    try:
        i.aux(st)
    except _Jump:
        return
    st.pc = i.npc
