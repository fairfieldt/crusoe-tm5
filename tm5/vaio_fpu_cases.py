#!/usr/bin/env python3
"""Cases for the FPU page of the 68040 benchmark (tools/vaio_bench_m68k040.c): what the 68040 core asks of the
TM5800 FPU without precedent in stock CMS or in hardware runs of the RV32 JIT.

The expected results are computed here with exact rational arithmetic, so neither the emulator's FPU model nor the
core's code has a say in them.  Operands and results are 68k extended values (exponent word, high, low); extended
denormals have the scale 2^-16383.  Results below the normal range are exact in every case: the x87 datapath has
one bit less there."""

from __future__ import annotations

from fractions import Fraction as F
from math import isqrt

X, S, D = 0, 1, 2                       # precision
RN, RZ, RM, RP = 0, 1, 2, 3             # rounding
BITS = {X: 64, S: 24, D: 53}
# (the order is that of FPU_OPS in the C file: the instruction between "fmovem.x a,fp0; b,fp1" and the store)
OPS = ("add", "sub", "mul", "div", "sqrt", "fsadd", "fssub", "fsmul", "fsdiv", "fssqrt", "fsglmul", "fsgldiv",
       "out_s", "out_d")
GROUPS = ("DENORMALS", "INFINITIES", "SQUARE ROOT", "24-BIT FSXXX", "FSGLMUL/DIV", "FMOVE.S/.D OUT", "80-BIT LOAD/STORE")
INF, NAN = "inf", "nan"
NAN_BITS = (0x7FFF, 0xFFFFFFFF, 0xFFFFFFFF)


def round_bits(v: F, bits: int, rnd: int) -> tuple[int, int]:
    """|v| > 0 -> (m, e): m * 2^e, m having `bits` bits, rounded (v's sign decides for RM / RP)"""
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length() - bits
    while a / F(2) ** e >= 1 << bits:
        e += 1
    while a / F(2) ** e < 1 << (bits - 1):
        e -= 1
    q = a / F(2) ** e
    m, rest = q.numerator // q.denominator, q - q.numerator // q.denominator
    up = {RN: rest > F(1, 2) or (rest == F(1, 2) and m & 1), RZ: False, RM: rest and v < 0, RP: rest and v > 0}[rnd]
    m += bool(up)
    return (m >> 1, e + 1) if m >> bits else (m, e)


def enc(v, prec: int = X, rnd: int = RN, neg: bool = False) -> tuple[int, int, int]:
    """68k extended encoding of v (a Fraction, INF or NAN)"""
    if v == NAN:
        return NAN_BITS
    if v == INF:
        return (0x8000 * neg | 0x7FFF, 0, 0)
    if v == 0:
        return (0x8000 * neg, 0, 0)
    m, e = round_bits(v, BITS[prec], rnd)
    m, e = m << (64 - BITS[prec]), e - (64 - BITS[prec])
    exp = e + 63 + 16383
    assert exp < 0x7FFF
    if exp < 0:
        assert m % (1 << -exp) == 0, "inexact denormal"
        m, exp = m >> -exp, 0
    return (0x8000 * (v < 0) | exp, m >> 32, m & 0xFFFFFFFF)


def sqrt_rounded(v: F, prec: int, rnd: int) -> tuple[int, int, int]:
    """(an inexact root is replaced by a value with the same rounding: 80 exact bits and a sticky one)"""
    sh = 0
    while v * F(4) ** sh < F(4) ** 90:
        sh += 1
    q = v * F(4) ** sh
    n = q.numerator // q.denominator
    r = isqrt(n)
    x = F(r) + (F(1, 2) if F(r) ** 2 != q else 0)
    return enc(x / F(2) ** sh, prec, rnd)


def enc_out(v: F, dbl: bool, rnd: int) -> tuple[int, int, int]:
    """FMOVE.S / FMOVE.D result, padded with zero words"""
    m, e = round_bits(v, 53 if dbl else 24, rnd)
    if dbl:
        w = (v < 0) << 63 | (e + 52 + 1023) << 52 | (m & ((1 << 52) - 1))
        return (w >> 32, w & 0xFFFFFFFF, 0)
    return ((v < 0) << 31 | (e + 23 + 127) << 23 | (m & 0x7FFFFF), 0, 0)


def cases() -> list[tuple]:
    """[(group, op index, FPCR, a, b, expected)]: fp0 = a op b, as the 68k writes it (FDIV b,a = a / b)"""
    out = []

    def add(group: int, op: str, a, b, exp, prec: int = X, rnd: int = RN, na: bool = False, nb: bool = False) -> None:
        ea, eb = (x if isinstance(x, tuple) else enc(x, neg=n) for x, n in ((a, na), (b, nb)))
        out.append((group, OPS.index(op), prec << 6 | rnd << 4, ea, eb, exp))

    tiny = F(2) ** -16382                  # smallest normal with the x87's scale; 68k normals go one lower
    one = F(1)
    # 0: extended denormal operands and results
    d1, d2, d3 = tiny / 4, tiny * F(0x12345678, 1 << 34), tiny * F(5, 1 << 40)
    for a, b in ((d1, d1), (d1, d2), (d2, -d3), (-d1, d2), (d3, tiny), (tiny * 3, d1)):
        add(0, "add", a, b, enc(a + b))
        add(0, "sub", a, b, enc(a - b))
    for a, b in ((d1, F(2) ** 70), (d2, F(-3)), (d3, F(2) ** 16000), (tiny, F(1, 2)), (tiny * 3, F(-1, 8)),
                 (F(2) ** -9000, F(3, 2) * F(2) ** -7390)):
        add(0, "mul", a, b, enc(a * b))
    for a, b in ((d1, F(1, 4)), (d2, F(2) ** -30), (tiny * 5, F(4)), (d1, d1), (d2, d1)):
        add(0, "div", a, b, enc(a / b))
    for a in (d1, tiny / 64, tiny / F(2) ** 40 * 9):
        add(0, "sqrt", a, one, sqrt_rounded(a, X, RN))
    # 1: infinities given to the hardware
    for n in (False, True):
        for b in (one, F(-3, 7), F(0), F(2) ** 16000):
            add(1, "add", INF, b, enc(INF, neg=n), na=n)
            add(1, "sub", b, INF, enc(INF, neg=not n), nb=n)
        add(1, "add", INF, INF, enc(INF, neg=n), na=n, nb=n)
        add(1, "sub", INF, INF, NAN_BITS, na=n, nb=n)
        add(1, "mul", INF, F(-2), enc(INF, neg=not n), na=n)
        add(1, "mul", F(0), INF, NAN_BITS, nb=n)
        add(1, "div", INF, F(3), enc(INF, neg=n), na=n)
        add(1, "div", F(3), INF, enc(F(0), neg=n), nb=n)
        add(1, "div", INF, INF, NAN_BITS, na=n)
        add(1, "div", one, F(0), enc(INF, neg=n), nb=n)
    add(1, "sqrt", INF, one, enc(INF))
    add(1, "sqrt", INF, one, NAN_BITS, na=True)
    add(1, "div", F(0), F(0), NAN_BITS)
    # 2: FSQRT in every precision and rounding
    for v in (F(2), F(3), F(1, 10), F(144), F(2) ** 16001 / 7, F(2) ** -16001 * 5):
        for prec in (X, S, D):
            for rnd in (RN, RZ, RM, RP):
                a = enc(v)
                w = F(a[1] << 32 | a[2]) * F(2) ** ((a[0] & 0x7FFF) - 16383 - 63)
                add(2, "sqrt", a, one, sqrt_rounded(w, prec, rnd), prec, rnd)
    # 3, 4: 24-bit results
    vals = [F(m, 1 << 23) * F(2) ** e for m, e in ((0xB504F3, 3), (0x800001, -5), (0xFFFFFF, 0), (0xC90FDB, 10))]
    for i, a in enumerate(vals):
        b = vals[(i + 1) % 4] * (-1 if i & 1 else 1)
        for rnd in (RN, RZ, RM, RP):
            add(3, "fsadd", a, b, enc(a + b, S, rnd), X, rnd)
            add(3, "fssub", a, b, enc(a - b, S, rnd), X, rnd)
            add(3, "fsmul", a, b, enc(a * b, S, rnd), X, rnd)
            add(3, "fsdiv", a, b, enc(a / b, S, rnd), X, rnd)
            add(3, "fssqrt", a, one, sqrt_rounded(a, S, rnd), X, rnd)
            add(4, "fsglmul", a, b, enc(a * b, S, rnd), X, rnd)
            add(4, "fsgldiv", a, b, enc(a / b, S, rnd), X, rnd)
    # 5: FMOVE.S / FMOVE.D to memory, rounding on the way out
    for v in (F(1, 3), F(-1, 3), F(10) ** 10 + F(1, 3), F(-0x1FFFFFF, 1 << 10), F(0x1000001, 1 << 24), one, F(-5, 2) / F(2) ** 100):
        a = enc(v)
        w = F(a[1] << 32 | a[2]) * F(2) ** ((a[0] & 0x7FFF) - 16383 - 63) * (-1 if v < 0 else 1)
        for rnd in (RN, RZ, RM, RP):
            add(5, "out_s", a, one, enc_out(w, False, rnd), X, rnd)
            add(5, "out_d", a, one, enc_out(w, True, rnd), X, rnd)
    # 6: bit patterns through the 80-bit loads and the store: a + 0, a * 1
    for a in ((0x3FFF, 0x80000000, 1), (0xBFFE, 0xFFFFFFFF, 0xFFFFFFFF), (0x4000, 0xAAAAAAAA, 0x55555555),
              (0x7FFE, 0xFFFFFFFF, 0xFFFFFFFF), (0x8001, 0x80000000, 0), (0x0001, 0xFFFFFFFF, 0xFFFFFFFF),
              (0xC03E, 0x89ABCDEF, 0x01234567), (0x2468, 0xDEADBEEF, 0xCAFEF00D)):
        add(6, "add", a, F(0), a)
        add(6, "mul", a, one, a)
    return out


def header() -> str:
    """C source: FPU_GROUPS, FPU_CASES"""
    rows = ",\n".join("    {%d, %d, 0x%02X, {%s}, {%s}, {%s}}" % (g, op, cr, *(
        ", ".join(f"0x{w:08X}" for w in ((v[0] << 16, v[1], v[2]) if i < 2 or op < OPS.index("out_s") else v))
        for i, v in enumerate((a, b, e)))) for g, op, cr, a, b, e in cases())
    return ("/* generated by tm5/vaio_fpu_cases.py */\n"
            f"static const char *const FPU_GROUPS[{len(GROUPS)}] = {{{', '.join(f'{chr(34)}{g}{chr(34)}' for g in GROUPS)}}};\n"
            "static const struct { uint8_t group, op, fpcr; uint32_t a[3], b[3], e[3]; } FPU_CASES[] = {\n"
            f"{rows}\n}};\n")


if __name__ == "__main__":
    print(header())
