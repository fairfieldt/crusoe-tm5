#!/usr/bin/env python3
"""Comprehensive verification & benchmark suite for Track E (Native TM5800 HW FPU in Stage-2 & JIT).

Verifies under BOTH `Stage2TestCPU(enforce_silicon=True)` (all 13 real-silicon TM5800 rules)
AND static `audit_tm5_blob` (on BOTH Stage-2+JIT binary AND live dynamically emitted JIT code cache):
  1. Static audit & binary budget check.
  2. Inline JIT HW FPU double-precision arithmetic (`FADD/FSUB/FMUL/FDIV/FSQRT.D`),
     FMA (`FMADD/FMSUB/FNMSUB/FNMADD.D` incl. ±0.0 signs), `FMV.D`/`FNEG.D`,
     `FCVT.D.W`/`FCVT.D.WU`, `FLD/FSD/FLW/FSW`, and compressed `C.FLD/C.FSD/C.FLW/C.FSW/*SP`.
  3. Inline JIT `FEQ.D`/`FLT.D`/`FLE.D` across `<`, `==`, `>`, `±0.0`, `±Inf`, `qNaN`, `sNaN`, `rd=x0`.
  4. Seamless JIT <-> Stage-2 HW-FPU coherence across `f30`/`f31`, `f32` ops, `FMIN/FMAX/FCLASS/FCVT.W.D`.
  5. Exact raw 64-bit / 32-bit `FLD`->`FSD` / `FLW`->`FSW` `memcpy` bit preservation (sNaN payloads).
  6. Dynamic `RM_DYN` cache invalidation on `csrw frm` / `csrw fcsr`.
  7. Linux `sstatus.FS` lazy FPU context switch enforcement in BOTH Interpreter AND JIT:
       - `FS == 0 (Off)` traps `scause == 2` on FP insns & `fcsr`/`frm`/`fflags` CSR accesses.
       - `FS == 1 (Initial)` / `2 (Clean)` transitions to `3 (Dirty)` (+ `SD=1`) on FP writes only.
       - `FS == 3 (Dirty)` -> `csrw sstatus` (`FS=0` or `FS=2`) misses cached `FS_DIRTY` JIT blocks.
  8. Sv32 paged `FLD`/`FSD` (DTLB miss refill via `STUB_INTERP` + fast hit) & precise mid-block trap
     flush of dirty HW FP registers.
  9. End-to-end double-precision Mandelbrot benchmark (8x6 & 16x12) with pixel-exact verification.
"""

from __future__ import annotations

import math
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rv32_jit_vliw as jit  # noqa: E402
import rv32_stage2_cms as s2  # noqa: E402
import test_rv32_fp_soft as tfp  # noqa: E402
import test_rv32_jit_vliw as tjit  # noqa: E402
import test_vaio_real_silicon_audit as audit  # noqa: E402
import tm5  # noqa: E402

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
F64_QNAN = 0x7FF8000000000000

_INTERP_BIN: bytes | None = None
_JIT_BIN: bytes | None = None


def get_bins() -> tuple[bytes, bytes]:
    global _INTERP_BIN, _JIT_BIN
    if _INTERP_BIN is None:
        _INTERP_BIN, _ = s2.build_rv32_stage2()
        _JIT_BIN, _ = jit.build_rv32_stage2_with_jit()
    return _INTERP_BIN, _JIT_BIN


# =============================================================================
# Compact RV32I/C/F/D Instruction Encoders
# =============================================================================

def enc_fld(rd: int, rs1: int, imm: int) -> int:
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (3 << 12) | (rd << 7) | 0x07


def enc_flw(rd: int, rs1: int, imm: int) -> int:
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x07


def enc_fsd(rs2: int, rs1: int, imm: int) -> int:
    return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((imm & 0x1F) << 7) | 0x27


def enc_fsw(rs2: int, rs1: int, imm: int) -> int:
    return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((imm & 0x1F) << 7) | 0x27


def enc_csrrw(rd: int, csr: int, rs1: int) -> int:
    return ((csr & 0xFFF) << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x73


def enc_csrrs(rd: int, csr: int, rs1: int) -> int:
    return ((csr & 0xFFF) << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x73


def enc_csrrc(rd: int, csr: int, rs1: int) -> int:
    return ((csr & 0xFFF) << 20) | (rs1 << 15) | (3 << 12) | (rd << 7) | 0x73


def enc_csrrwi(rd: int, csr: int, uimm: int) -> int:
    return ((csr & 0xFFF) << 20) | ((uimm & 31) << 15) | (5 << 12) | (rd << 7) | 0x73


def enc_sret() -> int:
    return 0x10200073


def enc_sfence_vma() -> int:
    return 0x12000073


def enc_c_fld(rd_p: int, rs1_p: int, uimm: int) -> int:
    assert (uimm & 7) == 0 and 0 <= uimm < 256
    return (
        (1 << 13)
        | (((uimm >> 3) & 7) << 10)
        | ((rs1_p & 7) << 7)
        | (((uimm >> 6) & 3) << 5)
        | ((rd_p & 7) << 2)
        | 0
    )


def enc_c_fsd(rs2_p: int, rs1_p: int, uimm: int) -> int:
    assert (uimm & 7) == 0 and 0 <= uimm < 256
    return (
        (5 << 13)
        | (((uimm >> 3) & 7) << 10)
        | ((rs1_p & 7) << 7)
        | (((uimm >> 6) & 3) << 5)
        | ((rs2_p & 7) << 2)
        | 0
    )


def enc_c_flw(rd_p: int, rs1_p: int, uimm: int) -> int:
    assert (uimm & 3) == 0 and 0 <= uimm < 128
    return (
        (3 << 13)
        | (((uimm >> 3) & 7) << 10)
        | ((rs1_p & 7) << 7)
        | (((uimm >> 2) & 1) << 6)
        | (((uimm >> 6) & 1) << 5)
        | ((rd_p & 7) << 2)
        | 0
    )


def enc_c_fsw(rs2_p: int, rs1_p: int, uimm: int) -> int:
    assert (uimm & 3) == 0 and 0 <= uimm < 128
    return (
        (7 << 13)
        | (((uimm >> 3) & 7) << 10)
        | ((rs1_p & 7) << 7)
        | (((uimm >> 2) & 1) << 6)
        | (((uimm >> 6) & 1) << 5)
        | ((rs2_p & 7) << 2)
        | 0
    )


def enc_c_fldsp(rd: int, uimm: int) -> int:
    assert (uimm & 7) == 0 and 0 <= uimm < 512
    return (
        (1 << 13)
        | (((uimm >> 5) & 1) << 12)
        | ((rd & 31) << 7)
        | (((uimm >> 3) & 3) << 5)
        | (((uimm >> 6) & 7) << 2)
        | 2
    )


def enc_c_fsdsp(rs2: int, uimm: int) -> int:
    assert (uimm & 7) == 0 and 0 <= uimm < 512
    return (
        (5 << 13)
        | (((uimm >> 3) & 7) << 10)
        | (((uimm >> 6) & 7) << 7)
        | ((rs2 & 31) << 2)
        | 2
    )


def enc_c_flwsp(rd: int, uimm: int) -> int:
    assert (uimm & 3) == 0 and 0 <= uimm < 256
    return (
        (3 << 13)
        | (((uimm >> 5) & 1) << 12)
        | ((rd & 31) << 7)
        | (((uimm >> 2) & 7) << 4)
        | (((uimm >> 6) & 3) << 2)
        | 2
    )


def enc_c_fswsp(rs2: int, uimm: int) -> int:
    assert (uimm & 3) == 0 and 0 <= uimm < 256
    return (
        (7 << 13)
        | (((uimm >> 2) & 0xF) << 9)
        | (((uimm >> 6) & 3) << 7)
        | ((rs2 & 31) << 2)
        | 2
    )


def read_state_u32(cpu: tjit.Stage2TestCPU, off: int) -> int:
    return struct.unpack_from("<I", cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + off, 4))[0]


def read_fregs(cpu: tjit.Stage2TestCPU) -> list[int]:
    raw = cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + s2.OFF_F_BASE, 32 * 8)
    return list(struct.unpack("<32Q", raw))


def audit_live_jit_cache(cpu: tjit.Stage2TestCPU, name: str) -> int:
    cur = read_state_u32(cpu, jit.OFF_JIT_CURSOR)
    nbytes = cur - jit.JIT_CODE_BASE
    if nbytes > 0:
        blob = bytes(cpu.mem.read(tm5.RAM, jit.JIT_CODE_BASE, nbytes))
        audit.audit_tm5_blob(name, blob, base=jit.JIT_CODE_BASE)
    return nbytes


def run_both(
    prog: bytes,
    *,
    init_mem: dict[int, bytes] | None = None,
    ram_size: int = 0x40000,
    budget: int = 5_000_000,
    audit_name: str = "JIT_CACHE",
) -> tuple[tjit.Stage2TestCPU, tjit.Stage2TestCPU]:
    """Run an RV32 program identically under Phase E1 Interp AND Phase E2 JIT,
    enforcing all 13 TM5800 silicon rules + static JIT cache audit + state equivalence."""
    interp_bin, jit_bin = get_bins()
    cpus: list[tjit.Stage2TestCPU] = []
    for mode, code in (("interp", interp_bin), ("jit", jit_bin)):
        ram = bytearray(s2.RV_GUEST_BASE + ram_size)
        ram[s2.RV_GUEST_BASE : s2.RV_GUEST_BASE + len(prog)] = prog
        if init_mem:
            for va, data in init_mem.items():
                off = (va - s2.RV_RAM_OFF) & MASK32
                ram[off : off + len(data)] = data
        cpu = tjit.Stage2TestCPU(code, ram, s2.RV_RAM_BASE, enforce_silicon=True)
        cpu.run_until_halt(budget=budget)
        if mode == "jit":
            audit_live_jit_cache(cpu, audit_name)
        cpus.append(cpu)
    c_i, c_j = cpus
    # Compare x0..x31, f0..f31, fcsr (incl. fflags!), and full guest RAM
    assert c_i.read_rv_xregs(is_jit=False) == c_j.read_rv_xregs(is_jit=True), (
        f"xreg mismatch!\ninterp={c_i.read_rv_xregs()}\njit={c_j.read_rv_xregs(is_jit=True)}"
    )
    assert read_fregs(c_i) == read_fregs(c_j), "freg mismatch between interp and JIT!"
    assert read_state_u32(c_i, s2.OFF_FCSR) == read_state_u32(c_j, s2.OFF_FCSR), (
        f"fcsr mismatch: interp=0x{read_state_u32(c_i, s2.OFF_FCSR):02x} "
        f"jit=0x{read_state_u32(c_j, s2.OFF_FCSR):02x}"
    )
    assert c_i.guest_ram == c_j.guest_ram, "guest RAM mismatch between interp and JIT!"
    return c_i, c_j


class TestRV32JitHwFpu(unittest.TestCase):
    def test_01_static_audit_and_size(self) -> None:
        _, jit_bin = get_bins()
        audit.audit_tm5_blob("STAGE2_WITH_JIT_HW_FPU", jit_bin, base=s2.STAGE2_CODE_BASE)
        self.assertLess(len(jit_bin), 192 * 1024)

    def test_02_jit_inline_f64_arith_fma_and_compressed_mem(self) -> None:
        data_va = s2.RV_RAM_BASE + 0x2000
        out_va = s2.RV_RAM_BASE + 0x3000
        sp_va = s2.RV_RAM_BASE + 0x4000

        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.A1, out_va)
        p.lui(tjit.SP, sp_va)
        p.lui(tjit.S0, data_va)       # x8 (compressed rs1'=0)
        p.lui(tjit.S1, out_va)        # x9 (compressed rs1'=1)

        # Load test doubles via FLD & C.FLD:
        # f8 = 3.5, f9 = -2.25, f10 = 16.0, f11 = +0.0, f12 = -0.0
        p.w16(enc_c_fld(0, 0, 0))     # c.fld f8, 0(s0)
        p.w16(enc_c_fld(1, 0, 8))     # c.fld f9, 8(s0)
        p.w32(enc_fld(10, tjit.A0, 16))
        p.w32(enc_fld(11, tjit.A0, 24))
        p.w32(enc_fld(12, tjit.A0, 32))

        # Basic inline HW FPU ops
        p.w32(tfp.enc_fp_r(0x01, 9, 8, 0, 1))    # f1 = f8 + f9  = 1.25
        p.w32(tfp.enc_fp_r(0x05, 9, 8, 0, 2))    # f2 = f8 - f9  = 5.75
        p.w32(tfp.enc_fp_r(0x09, 9, 8, 0, 3))    # f3 = f8 * f9  = -7.875
        p.w32(tfp.enc_fp_r(0x0D, 9, 8, 0, 4))    # f4 = f8 / f9
        p.w32(tfp.enc_fp_r(0x2D, 0, 10, 0, 5))   # f5 = sqrt(16.0) = 4.0
        p.w32(tfp.enc_fp_r(0x11, 8, 8, 0, 6))    # f6 = fmv.d(f8) = 3.5
        p.w32(tfp.enc_fp_r(0x11, 8, 8, 1, 7))    # f7 = fneg.d(f8) = -3.5

        # FMA family + ±0.0 edge cases (including FNMADD(+0*+0, -0) = +0.0!)
        p.w32(tfp.enc_fmadd(0x43, 10, 1, 9, 8, 0, 13))   # f13 = f8*f9 + f10
        p.w32(tfp.enc_fmadd(0x47, 10, 1, 9, 8, 0, 14))   # f14 = f8*f9 - f10
        p.w32(tfp.enc_fmadd(0x4B, 10, 1, 9, 8, 0, 15))   # f15 = -(f8*f9) + f10
        p.w32(tfp.enc_fmadd(0x4F, 10, 1, 9, 8, 0, 16))   # f16 = -(f8*f9) - f10
        p.w32(tfp.enc_fmadd(0x4F, 12, 1, 11, 11, 0, 17)) # f17 = -(+0*+0) - (-0) = +0.0!
        p.w32(tfp.enc_fmadd(0x4F, 11, 1, 11, 11, 0, 18)) # f18 = -(+0*+0) - (+0) = -0.0!
        p.w32(tfp.enc_fmadd(0x4B, 12, 1, 11, 11, 0, 19)) # f19 = -(+0*+0) + (-0) = -0.0!

        # FCVT.D.W (negative) & FCVT.D.WU (high bit set > 2^31)
        p.addi(tjit.T0, tjit.ZERO, -42)
        p.w32(tfp.enc_fp_r(0x69, 0, tjit.T0, 0, 20))     # f20 = -42.0
        p.w32(tfp.enc_fp_r(0x69, 1, tjit.T0, 0, 21))     # f21 = 4294967254.0

        # Compressed stack & base FP stores/loads (C.FSDSP, C.FLDSP, C.FSD, C.FLW, C.FSW, C.FLWSP, C.FSWSP)
        p.w16(enc_c_fsdsp(1, 0))      # c.fsdsp f1, 0(sp)
        p.w16(enc_c_fldsp(22, 0))     # c.fldsp f22, 0(sp)
        p.w16(enc_c_fsd(0, 1, 0))     # c.fsd f8, 0(s1)
        p.w32(enc_fsd(13, tjit.A1, 8))
        p.w32(enc_fsd(17, tjit.A1, 16))
        p.w32(enc_fsd(18, tjit.A1, 24))
        p.w32(enc_fsd(20, tjit.A1, 32))
        p.w32(enc_fsd(21, tjit.A1, 40))

        # Single-precision loads/stores (FLW/FSW/C.FLW/C.FSW/C.FLWSP/C.FSWSP)
        p.w16(enc_c_flw(2, 0, 40))    # c.flw f10, 40(s0) -> NaN-boxed 0x3F800000
        p.w16(enc_c_fswsp(10, 16))    # c.fswsp f10, 16(sp)
        p.w16(enc_c_flwsp(23, 16))    # c.flwsp f23, 16(sp)
        p.w16(enc_c_fsw(2, 1, 48))    # c.fsw f10, 48(s1)

        # SBI shutdown
        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        init_data = struct.pack("<5dI", 3.5, -2.25, 16.0, 0.0, -0.0, 0x3F800000)
        _, c_j = run_both(p.finalize(), init_mem={data_va: init_data}, audit_name="JIT_CACHE_T02")

        # Verify inline FP was actually used in JIT and exact expected values
        self.assertEqual(read_state_u32(c_j, jit.OFF_JIT_FP_USED), 1)
        f = read_fregs(c_j)
        self.assertEqual(f[1], tfp.f64_bits(1.25))
        self.assertEqual(f[2], tfp.f64_bits(5.75))
        self.assertEqual(f[3], tfp.f64_bits(-7.875))
        self.assertEqual(f[4], tfp.f64_bits(3.5 / -2.25))
        self.assertEqual(f[5], tfp.f64_bits(4.0))
        self.assertEqual(f[6], tfp.f64_bits(3.5))
        self.assertEqual(f[7], tfp.f64_bits(-3.5))
        self.assertEqual(f[13], tfp.f64_bits(3.5 * -2.25 + 16.0))
        self.assertEqual(f[14], tfp.f64_bits(3.5 * -2.25 - 16.0))
        self.assertEqual(f[15], tfp.f64_bits(-(3.5 * -2.25) + 16.0))
        self.assertEqual(f[16], tfp.f64_bits(-(3.5 * -2.25) - 16.0))
        self.assertEqual(f[17], 0x0000000000000000)   # +0.0!
        self.assertEqual(f[18], 0x8000000000000000)   # -0.0!
        self.assertEqual(f[19], 0x8000000000000000)   # -0.0!
        self.assertEqual(f[20], tfp.f64_bits(-42.0))
        self.assertEqual(f[21], tfp.f64_bits(float((-42) & MASK32)))
        self.assertEqual(f[22], tfp.f64_bits(1.25))
        self.assertEqual(f[23], tfp.box_f32(0x3F800000))

    def test_03_jit_inline_fcmp_and_nan_edges(self) -> None:
        data_va = s2.RV_RAM_BASE + 0x2000
        out_va = s2.RV_RAM_BASE + 0x3000
        vals = [
            tfp.f64_bits(-3.0),
            tfp.f64_bits(2.0),
            0x0000000000000000,       # +0.0
            0x8000000000000000,       # -0.0
            0x7FF0000000000000,       # +Inf
            0xFFF0000000000000,       # -Inf
            0x7FF8000000000000,       # qNaN
            0x7FF0000000000001,       # sNaN
        ]
        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.A1, out_va)
        for i in range(len(vals)):
            p.w32(enc_fld(i, tjit.A0, i * 8))

        # Test all pairs (a, b) with FEQ.D, FLT.D, FLE.D + rd=x0
        off = 0
        pairs = [(0, 1), (1, 0), (1, 1), (2, 3), (3, 2), (4, 5), (5, 4), (6, 6), (6, 1), (1, 7), (7, 7)]
        for a_i, b_i in pairs:
            p.w32(tfp.enc_fp_r(0x51, b_i, a_i, 2, tjit.T0))  # feq.d
            p.w32(tfp.enc_fp_r(0x51, b_i, a_i, 1, tjit.T1))  # flt.d
            p.w32(tfp.enc_fp_r(0x51, b_i, a_i, 0, tjit.T2))  # fle.d
            p.w32(tfp.enc_fp_r(0x51, b_i, a_i, 0, 0))        # fle.d x0 (discard)
            p.slli(tjit.T1, tjit.T1, 1)
            p.slli(tjit.T2, tjit.T2, 2)
            p.or_(tjit.T0, tjit.T0, tjit.T1)
            p.or_(tjit.T0, tjit.T0, tjit.T2)
            p.sw(tjit.T0, off, tjit.A1)
            off += 4

        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        init_data = struct.pack(f"<{len(vals)}Q", *vals)
        _, c_j = run_both(p.finalize(), init_mem={data_va: init_data}, audit_name="JIT_CACHE_T03")
        got = struct.unpack_from(f"<{len(pairs)}I", c_j.guest_ram, (out_va - s2.RV_RAM_OFF) & MASK32)
        for idx, (a_i, b_i) in enumerate(pairs):
            fa, fb = tfp.bits_f64(vals[a_i]), tfp.bits_f64(vals[b_i])
            exp = (1 if fa == fb else 0) | ((1 if fa < fb else 0) << 1) | ((1 if fa <= fb else 0) << 2)
            self.assertEqual(got[idx], exp, f"pair ({a_i},{b_i}) failed")

    def test_04_jit_f30_f31_and_f32_fallback_coherence(self) -> None:
        data_va = s2.RV_RAM_BASE + 0x2000
        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.w32(enc_fld(1, tjit.A0, 0))                # f1 = 10.5 (JIT)
        p.w32(enc_fld(2, tjit.A0, 8))                # f2 = 2.5  (JIT)
        p.w32(tfp.enc_fp_r(0x01, 2, 1, 0, 3))        # f3 = 13.0 (JIT dirty!)
        p.w32(enc_fld(30, tjit.A0, 16))              # f30 = 7.0 (interp -> flushes f3!)
        p.w32(tfp.enc_fp_r(0x01, 30, 3, 0, 31))      # f31 = 20.0 (interp reads flushed f3!)
        p.w32(tfp.enc_fp_r(0x09, 2, 3, 0, 4))        # f4 = 32.5 (JIT reloads w0..w29!)
        p.w32(tfp.enc_fp_r(0x20, 1, 4, 0, 5))        # f5 = fcvt.s.d(f4) (interp)
        p.w32(tfp.enc_fp_r(0x21, 0, 5, 0, 6))        # f6 = fcvt.d.s(f5) (interp)
        p.w32(tfp.enc_fp_r(0x01, 6, 4, 0, 7))        # f7 = 65.0 (JIT!)
        p.w32(tfp.enc_fp_r(0x61, 0, 7, 0, tjit.A2))  # a2 = fcvt.w.d(f7) = 65 (interp!)
        p.w32(tfp.enc_fp_r(0x15, 2, 1, 0, 8))        # f8 = fmin.d(10.5, 2.5) = 2.5 (interp!)
        p.w32(tfp.enc_fp_r(0x15, 2, 1, 1, 9))        # f9 = fmax.d(10.5, 2.5) = 10.5 (interp!)
        p.w32(tfp.enc_fp_r(0x71, 0, 7, 1, tjit.A3))  # a3 = fclass.d(65.0) = 0x40 (interp!)
        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        init_data = struct.pack("<3d", 10.5, 2.5, 7.0)
        _, c_j = run_both(p.finalize(), init_mem={data_va: init_data}, audit_name="JIT_CACHE_T04")
        x = c_j.read_rv_xregs(is_jit=True)
        f = read_fregs(c_j)
        self.assertEqual(x[tjit.A2], 65)
        self.assertEqual(x[tjit.A3], 1 << 6)
        self.assertEqual(f[31], tfp.f64_bits(20.0))
        self.assertEqual(f[7], tfp.f64_bits(65.0))
        self.assertEqual(f[8], tfp.f64_bits(2.5))
        self.assertEqual(f[9], tfp.f64_bits(10.5))

    def test_05_raw_memcpy_snan_bits_preserved(self) -> None:
        src_va = s2.RV_RAM_BASE + 0x2000
        dst_va = s2.RV_RAM_BASE + 0x3000
        raw64 = [
            0x7FF0000000000001,       # +sNaN with payload 1
            0xFFF42424DEADBEEF,       # -sNaN with arbitrary payload
            0x0000000000000001,       # smallest f64 subnormal
            0xFFFFFFFF7F800001,       # NaN-boxed f32 sNaN
        ]
        raw32 = 0x7F800005            # f32 sNaN
        p = tjit.RV32Prog()
        p.lui(tjit.A0, src_va)
        p.lui(tjit.A1, dst_va)
        # First dirty f0..f3 with arithmetic, THEN overwrite them with raw FLD memcpy -> FSD!
        p.addi(tjit.T0, tjit.ZERO, 7)
        for i in range(4):
            p.w32(tfp.enc_fp_r(0x69, 0, tjit.T0, 0, i))   # dirty w0..w3!
        for i in range(4):
            p.w32(enc_fld(i, tjit.A0, i * 8))             # must clear dirty bit & preserve raw bits!
        # Also dirty a DIFFERENT register f10 to force jit_fp_sync_to_mem work on exit
        p.w32(tfp.enc_fp_r(0x69, 0, tjit.T0, 0, 10))
        p.w32(tfp.enc_fp_r(0x01, 10, 10, 0, 10))
        for i in range(4):
            p.w32(enc_fsd(i, tjit.A1, i * 8))
        p.w32(enc_flw(5, tjit.A0, 32))
        p.w32(enc_fsw(5, tjit.A1, 32))
        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        init_data = struct.pack("<4QI", *raw64, raw32)
        _, c_j = run_both(p.finalize(), init_mem={src_va: init_data}, audit_name="JIT_CACHE_T05")
        out_off = (dst_va - s2.RV_RAM_OFF) & MASK32
        got64 = list(struct.unpack_from("<4Q", c_j.guest_ram, out_off))
        got32 = struct.unpack_from("<I", c_j.guest_ram, out_off + 32)[0]
        self.assertEqual(got64, raw64)
        self.assertEqual(got32, raw32)

    def test_06_frm_change_invalidates_rm_dyn_jit_cache(self) -> None:
        data_va = s2.RV_RAM_BASE + 0x2000
        out_va = s2.RV_RAM_BASE + 0x3000
        # 1.0 + 2^-53: under RNE -> 1.0, under RUP -> 1.0 + 2^-52, under RDN -> 1.0
        # -1.0 - 2^-53: under RNE -> -1.0, under RDN -> -(1.0 + 2^-52), under RUP -> -1.0
        a_val = 1.0
        tiny = 2.0 ** -53
        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.A1, out_va)
        p.w32(enc_fld(1, tjit.A0, 0))   # 1.0
        p.w32(enc_fld(2, tjit.A0, 8))   # 2^-53
        p.w32(enc_fld(3, tjit.A0, 16))  # -1.0
        p.w32(enc_fld(4, tjit.A0, 24))  # -2^-53

        # Helper subroutine at label "do_add": f5 = f1 + f2 (RM_DYN), f6 = f3 + f4 (RM_DYN), ret
        p.w32(enc_csrrwi(0, 0x002, tfp.RM_RNE))
        p.jal(tjit.RA, "do_add")
        p.w32(enc_fsd(5, tjit.A1, 0))
        p.w32(enc_fsd(6, tjit.A1, 8))

        p.w32(enc_csrrwi(0, 0x002, tfp.RM_RUP))
        p.jal(tjit.RA, "do_add")
        p.w32(enc_fsd(5, tjit.A1, 16))
        p.w32(enc_fsd(6, tjit.A1, 24))

        p.addi(tjit.T0, tjit.ZERO, tfp.RM_RDN << 5)
        p.w32(enc_csrrw(0, 0x003, tjit.T0))
        p.jal(tjit.RA, "do_add")
        p.w32(enc_fsd(5, tjit.A1, 32))
        p.w32(enc_fsd(6, tjit.A1, 40))

        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        p.label("do_add")
        p.w32(tfp.enc_fp_r(0x01, 2, 1, tfp.RM_DYN, 5))
        p.w32(tfp.enc_fp_r(0x01, 4, 3, tfp.RM_DYN, 6))
        p.jalr(tjit.ZERO, tjit.RA, 0)

        init_data = struct.pack("<4d", a_val, tiny, -a_val, -tiny)
        _, c_j = run_both(p.finalize(), init_mem={data_va: init_data}, audit_name="JIT_CACHE_T06")
        self.assertGreaterEqual(read_state_u32(c_j, jit.OFF_JIT_FLUSHES), 2)
        out_off = (out_va - s2.RV_RAM_OFF) & MASK32
        got = struct.unpack_from("<6Q", c_j.guest_ram, out_off)
        one = tfp.f64_bits(1.0)
        one_up = one + 1
        neg_one = tfp.f64_bits(-1.0)
        neg_one_dn = neg_one + 1
        self.assertEqual(got, (one, neg_one, one_up, neg_one, one, neg_one_dn))

    def test_07_sstatus_fs_linux_lazy_fpu_interp_and_jit(self) -> None:
        """Verify Linux lazy FPU (`sstatus.FS` Off/Initial/Clean/Dirty) in BOTH Interp & JIT!"""
        data_va = s2.RV_RAM_BASE + 0x2000
        log_va = s2.RV_RAM_BASE + 0x3000

        # Build an S-mode program with a real `stvec` trap handler that logs (scause, sepc)
        # to [s2++] and skips past the faulting 2- or 4-byte instruction via `sret`!
        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.S2, log_va)         # trap log pointer
        p.addi(tjit.S3, tjit.ZERO, 0)  # trap count

        # Install stvec = trap_handler
        p.auipc(tjit.T0, 0)
        # Use a fixed offset? Easier: jump over trap_handler!
        p.jal(tjit.ZERO, "start_test")

        p.label("trap_handler")
        p.w32(enc_csrrs(tjit.T4, 0x142, 0))   # t4 = scause
        p.w32(enc_csrrs(tjit.T5, 0x141, 0))   # t5 = sepc
        p.sw(tjit.T4, 0, tjit.S2)
        p.sw(tjit.T5, 4, tjit.S2)
        p.addi(tjit.S2, tjit.S2, 8)
        p.addi(tjit.S3, tjit.S3, 1)
        # Advance sepc by 2 if compressed ((*[sepc] & 3) != 3) else 4
        p.lhu(tjit.T6, 0, tjit.T5)
        p.andi(tjit.T6, tjit.T6, 3)
        p.addi(tjit.A4, tjit.ZERO, 3)
        p.addi(tjit.T5, tjit.T5, 2)
        p.bne(tjit.T6, tjit.A4, "trap_skip_2")
        p.addi(tjit.T5, tjit.T5, 2)
        p.label("trap_skip_2")
        p.w32(enc_csrrw(0, 0x141, tjit.T5))   # sepc = next insn
        p.w32(enc_sret())

        p.label("start_test")
        # Set stvec = RV_RAM_BASE + label("trap_handler")
        # Note: p.labels["trap_handler"] is known right now because trap_handler was already emitted!
        p.lui(tjit.T0, s2.RV_RAM_BASE)
        p.addi(tjit.T0, tjit.T0, p.labels["trap_handler"])
        p.w32(enc_csrrw(0, 0x105, tjit.T0))

        # --- Phase A: Warm up an inline JIT FP helper while FS == Dirty (3) ---
        p.w32(enc_fld(1, tjit.A0, 0))         # f1 = 2.0
        p.w32(enc_fld(2, tjit.A0, 8))         # f2 = 3.0
        p.jal(tjit.RA, "fp_add_fn")           # executes inline in JIT (cached with FS_DIRTY=1!)

        # --- Phase B: Clear sstatus.FS = 0 (Off) -> ALL FP insns + CSRs + cached JIT fn MUST trap cause=2! ---
        p.lui(tjit.T0, 0x6000)                # 0x00006000? Wait: lui shifts << 12! Use addi+slli!
        p.addi(tjit.T0, tjit.ZERO, 6)
        p.slli(tjit.T0, tjit.T0, 12)          # 0x6000 = SSTATUS_FS
        p.w32(enc_csrrc(0, 0x100, tjit.T0))   # sstatus.FS = 0 (Off)!

        # 9 instructions that MUST each trap scause == 2:
        p.jal(tjit.RA, "fp_add_fn")                        # 1: cached JIT FADD.D -> must miss FS_DIRTY & trap!
        p.w32(enc_fld(4, tjit.A0, 0))                      # 2: FLD
        p.w32(enc_fsd(1, tjit.A0, 16))                     # 3: FSD
        p.w32(tfp.enc_fmadd(0x43, 1, 1, 2, 1, 0, 4))       # 4: FMADD.D
        p.w32(tfp.enc_fp_r(0x51, 2, 1, 0, tjit.T1))        # 5: FLE.D
        p.w16(enc_c_fld(0, 0, 0))                          # 6: C.FLD (2-byte!)
        p.w32(enc_csrrs(tjit.T1, 0x003, 0))                # 7: csrr fcsr
        p.w32(enc_csrrs(tjit.T1, 0x002, 0))                # 8: csrr frm
        p.w32(enc_csrrs(tjit.T1, 0x001, 0))                # 9: csrr fflags

        # --- Phase C: Set sstatus.FS = 2 (Clean = 0x4000) ---
        p.addi(tjit.T0, tjit.ZERO, 4)
        p.slli(tjit.T0, tjit.T0, 12)          # 0x4000 = FS Clean
        p.w32(enc_csrrs(0, 0x100, tjit.T0))
        # Read-only FP ops MUST NOT dirty FS (stays Clean = 0x4000, SD=0!)
        p.w32(enc_fsd(3, tjit.A0, 24))
        p.w32(tfp.enc_fp_r(0x51, 2, 1, 0, tjit.T1))
        p.w32(tfp.enc_fp_r(0x71, 0, 1, 1, tjit.T1))        # fclass.d
        p.w32(enc_csrrs(tjit.T1, 0x003, 0))                # csrr fcsr (read-only)
        p.w32(enc_csrrs(tjit.S4, 0x100, 0))                # S4 = sstatus after read-only FP (expect FS=2, SD=0)

        # Now an FP write (cached JIT fp_add_fn!) MUST transition FS 2 -> 3 (Dirty, SD=1)!
        p.jal(tjit.RA, "fp_add_fn")
        p.w32(enc_csrrs(tjit.S5, 0x100, 0))                # S5 = sstatus after FADD.D (expect FS=3, SD=1)

        # Reset FS = 1 (Initial = 0x2000), test FLD transitions FS -> 3 (Dirty, SD=1)
        p.addi(tjit.T0, tjit.ZERO, 6)
        p.slli(tjit.T0, tjit.T0, 12)
        p.w32(enc_csrrc(0, 0x100, tjit.T0))
        p.addi(tjit.T0, tjit.ZERO, 2)
        p.slli(tjit.T0, tjit.T0, 12)                       # 0x2000 = FS Initial
        p.w32(enc_csrrs(0, 0x100, tjit.T0))
        p.w32(enc_fld(4, tjit.A0, 0))
        p.w32(enc_csrrs(tjit.S6, 0x100, 0))                # S6 = sstatus after FLD (expect FS=3, SD=1)

        # Reset FS = 2 (Clean), test csrw fcsr transitions FS -> 3 (Dirty, SD=1)
        p.addi(tjit.T0, tjit.ZERO, 2)
        p.slli(tjit.T0, tjit.T0, 12)
        p.w32(enc_csrrc(0, 0x100, tjit.T0))                # 0x6000 & ~0x2000 = 0x4000 (Clean)
        p.w32(enc_csrrwi(0, 0x003, 0))                     # csrw fcsr, 0 (write!)
        p.w32(enc_csrrs(tjit.S7, 0x100, 0))                # S7 = sstatus after csrw fcsr (expect FS=3, SD=1)

        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        p.label("fp_add_fn")
        p.w32(tfp.enc_fp_r(0x01, 2, 1, 0, 3))              # f3 = f1 + f2 = 5.0
        p.jalr(tjit.ZERO, tjit.RA, 0)

        init_data = struct.pack("<4d", 2.0, 3.0, 0.0, 0.0)
        c_i, c_j = run_both(p.finalize(), init_mem={data_va: init_data}, audit_name="JIT_CACHE_T07")

        for label, cpu, is_jit in (("interp", c_i, False), ("jit", c_j, True)):
            x = cpu.read_rv_xregs(is_jit=is_jit)
            self.assertEqual(x[tjit.S3], 9, f"{label}: expected 9 illegal-insn traps when FS=Off")
            log_off = (log_va - s2.RV_RAM_OFF) & MASK32
            for i in range(9):
                scause, _sepc = struct.unpack_from("<II", cpu.guest_ram, log_off + i * 8)
                self.assertEqual(scause, s2.CAUSE_ILLEGAL_INSN, f"{label}: trap {i} wrong scause={scause}")
            # S4: Clean (0x4000), SD=0
            self.assertEqual(x[tjit.S4] & s2.SSTATUS_FS, 0x4000, f"{label}: read-only FP dirtied FS!")
            self.assertEqual(x[tjit.S4] & s2.SSTATUS_SD, 0, f"{label}: SD set when FS=Clean!")
            # S5, S6, S7: Dirty (0x6000) AND SD=1 (0x80000000)
            for reg, desc in ((tjit.S5, "FADD.D"), (tjit.S6, "FLD"), (tjit.S7, "csrw fcsr")):
                self.assertEqual(x[reg] & s2.SSTATUS_FS, 0x6000, f"{label}: {desc} failed to set FS=Dirty")
                self.assertEqual(x[reg] & s2.SSTATUS_SD, s2.SSTATUS_SD, f"{label}: {desc} missing SD=1")

    def test_08_sv32_paged_fld_fsd_and_midblock_trap_precision(self) -> None:
        """Sv32 paged FLD/FSD (DTLB miss + fast hit) & precise mid-block trap after dirty FADD.D."""
        # Identity-map 0x80000000..0x8000FFFF (4 pages: code + data + stack + trap log) via 2-level Sv32,
        # leaving 0x80010000 UNMAPPED to trigger a deterministic mid-block load page fault!
        root_va = s2.RV_RAM_BASE + 0x6000
        l0_va = s2.RV_RAM_BASE + 0x7000
        data_va = s2.RV_RAM_BASE + 0x2000
        out_va = s2.RV_RAM_BASE + 0x3000
        fault_va = s2.RV_RAM_BASE + 0x10000  # UNMAPPED!

        def pte_ptr(pa: int) -> int:
            return ((pa >> 12) << 10) | 0x01  # V=1

        def pte_leaf(pa: int) -> int:
            return ((pa >> 12) << 10) | 0xCF  # D|A|X|W|R|V

        root_pt = bytearray(4096)
        l0_pt = bytearray(4096)
        vpn1 = (s2.RV_RAM_BASE >> 22) & 0x3FF
        struct.pack_into("<I", root_pt, vpn1 * 4, pte_ptr(l0_va))
        for pg in range(8):  # 0x80000000..0x80007FFF mapped
            struct.pack_into("<I", l0_pt, pg * 4, pte_leaf(s2.RV_RAM_BASE + pg * 4096))

        satp_val = 0x80000000 | (root_va >> 12)

        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.A1, out_va)
        p.lui(tjit.A2, fault_va)
        p.jal(tjit.ZERO, "sv_start")

        # Trap handler: save f5 (computed right before faulting LW!) -> [out_va + 8], record scause, skip LW
        p.label("sv_trap")
        p.w32(enc_fsd(5, tjit.A1, 8))         # MUST see exact dirty f5 = 12.5!
        p.w32(enc_csrrs(tjit.S0, 0x142, 0))   # s0 = scause (13 = load page fault)
        p.w32(enc_csrrs(tjit.T5, 0x141, 0))
        p.addi(tjit.T5, tjit.T5, 4)
        p.w32(enc_csrrw(0, 0x141, tjit.T5))
        p.w32(enc_sret())

        p.label("sv_start")
        p.lui(tjit.T0, s2.RV_RAM_BASE)
        p.addi(tjit.T0, tjit.T0, p.labels["sv_trap"])
        p.w32(enc_csrrw(0, 0x105, tjit.T0))
        # Enable Sv32!
        p.lui(tjit.T0, satp_val & 0xFFFFF000)
        p.ori(tjit.T0, tjit.T0, satp_val & 0xFFF)
        p.w32(enc_csrrw(0, 0x180, tjit.T0))
        p.w32(enc_sfence_vma())

        # Loop 4 iterations over Sv32 FLD/FADD/FSD (iter 0 misses DTLB via STUB_INTERP; iters 1..3 hit fast!)
        p.addi(tjit.T0, tjit.ZERO, 0)
        p.addi(tjit.T1, tjit.ZERO, 4)
        p.w32(enc_fld(1, tjit.A0, 0))         # 10.0
        p.w32(enc_fld(2, tjit.A0, 8))         # 2.5
        p.w32(enc_fld(3, tjit.A0, 16))        # 0.0 (accumulator)
        p.label("sv_loop")
        p.w32(enc_fld(4, tjit.A0, 8))         # Sv32 FLD inside hot loop!
        p.w32(tfp.enc_fp_r(0x01, 4, 3, 0, 3)) # f3 += 2.5
        p.w32(enc_fsd(3, tjit.A1, 0))         # Sv32 FSD inside hot loop!
        p.addi(tjit.T0, tjit.T0, 1)
        p.blt(tjit.T0, tjit.T1, "sv_loop")

        # Mid-block precise trap test: inline FADD.D f5 = f1 + f2 (12.5) IMMEDIATELY followed by faulting LW!
        p.w32(tfp.enc_fp_r(0x01, 2, 1, 0, 5)) # f5 = 10.0 + 2.5 = 12.5 (dirty in w5!)
        p.lw(tjit.T2, 0, tjit.A2)             # LOAD PAGE FAULT at unmapped fault_va!

        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        init_mem = {
            root_va: bytes(root_pt),
            l0_va: bytes(l0_pt),
            data_va: struct.pack("<3d", 10.0, 2.5, 0.0),
        }
        _, c_j = run_both(p.finalize(), init_mem=init_mem, audit_name="JIT_CACHE_T08")
        x = c_j.read_rv_xregs(is_jit=True)
        self.assertEqual(x[tjit.S0], s2.CAUSE_LOAD_PAGE_FAULT)
        out_off = (out_va - s2.RV_RAM_OFF) & MASK32
        acc, trap_f5 = struct.unpack_from("<2d", c_j.guest_ram, out_off)
        self.assertEqual(acc, 10.0)
        self.assertEqual(trap_f5, 12.5)

    def test_09_mandelbrot_f64_interp_vs_jit_benchmark(self) -> None:
        """Double-precision Mandelbrot benchmark (8x6 exact test_rv32_fp_soft kernel + 16x12)."""
        interp_bin, jit_bin = get_bins()
        print("\n=== Track E Native TM5800 HW FPU Mandelbrot f64 Benchmark ===")
        for width, height, max_iter in ((8, 6, 32), (16, 12, 32)):
            consts = struct.pack("<6d", -2.0, 3.0 / width, -1.2, 2.4 / height, 4.0, 0.0)
            const_va = s2.RV_RAM_BASE + 0x1000
            out_va = s2.RV_RAM_BASE + 0x2000

            p = tjit.RV32Prog()
            p.lui(tjit.A0, const_va)
            p.lui(tjit.A1, out_va)
            for i in range(6):
                p.w32(enc_fld(10 + i, tjit.A0, i * 8))
            p.addi(tjit.A2, tjit.ZERO, 0)         # py
            p.addi(tjit.A3, tjit.ZERO, height)
            p.addi(tjit.A5, tjit.ZERO, width)
            p.addi(tjit.A7, tjit.ZERO, max_iter)

            p.label("y_loop")
            p.w32(tfp.enc_fp_r(0x69, 0, tjit.A2, 0, 1))   # fcvt.d.w f1, py
            p.w32(tfp.enc_fp_r(0x09, 13, 1, 0, 1))        # fmul.d f1, f1, dy
            p.w32(tfp.enc_fp_r(0x01, 12, 1, 0, 3))        # fadd.d f3, f1, y_min (ci)
            p.addi(tjit.A4, tjit.ZERO, 0)                 # px

            p.label("x_loop")
            p.w32(tfp.enc_fp_r(0x69, 0, tjit.A4, 0, 0))   # fcvt.d.w f0, px
            p.w32(tfp.enc_fp_r(0x09, 11, 0, 0, 0))        # fmul.d f0, f0, dx
            p.w32(tfp.enc_fp_r(0x01, 10, 0, 0, 2))        # fadd.d f2, f0, x_min (cr)
            p.w32(tfp.enc_fp_r(0x11, 15, 15, 0, 0))       # fmv.d zr, 0.0
            p.w32(tfp.enc_fp_r(0x11, 15, 15, 0, 1))       # fmv.d zi, 0.0
            p.addi(tjit.A6, tjit.ZERO, 0)                 # iter

            p.label("iter_loop")
            p.w32(tfp.enc_fp_r(0x09, 0, 0, 0, 4))         # zr2 = zr * zr
            p.w32(tfp.enc_fp_r(0x09, 1, 1, 0, 5))         # zi2 = zi * zi
            p.w32(tfp.enc_fp_r(0x01, 5, 4, 0, 6))         # mag2 = zr2 + zi2
            p.w32(tfp.enc_fp_r(0x51, 14, 6, 0, tjit.T0))  # fle.d t0, mag2, 4.0
            p.beq(tjit.T0, tjit.ZERO, "escaped")
            p.w32(tfp.enc_fp_r(0x09, 1, 0, 0, 8))         # zr * zi
            p.w32(tfp.enc_fp_r(0x01, 8, 8, 0, 8))         # 2 * zr * zi
            p.w32(tfp.enc_fp_r(0x01, 3, 8, 0, 1))         # zi = 2*zr*zi + ci
            p.w32(tfp.enc_fp_r(0x05, 5, 4, 0, 0))         # zr = zr2 - zi2
            p.w32(tfp.enc_fp_r(0x01, 2, 0, 0, 0))         # zr = zr + cr
            p.addi(tjit.A6, tjit.A6, 1)
            p.blt(tjit.A6, tjit.A7, "iter_loop")

            p.label("escaped")
            p.sb(tjit.A6, 0, tjit.A1)
            p.addi(tjit.A1, tjit.A1, 1)
            p.addi(tjit.A4, tjit.A4, 1)
            p.blt(tjit.A4, tjit.A5, "x_loop")
            p.addi(tjit.A2, tjit.A2, 1)
            p.blt(tjit.A2, tjit.A3, "y_loop")
            p.addi(tjit.A7, tjit.ZERO, 8)
            p.ecall()

            ref = []
            for py in range(height):
                ci = -1.2 + py * (2.4 / height)
                for px in range(width):
                    cr = -2.0 + px * (3.0 / width)
                    zr, zi = 0.0, 0.0
                    it = 0
                    while it < max_iter:
                        zr2, zi2 = zr * zr, zi * zi
                        if zr2 + zi2 > 4.0:
                            break
                        zi = 2.0 * zr * zi + ci
                        zr = zr2 - zi2 + cr
                        it += 1
                    ref.append(it)

            c_i, c_j = run_both(
                p.finalize(),
                init_mem={const_va: consts},
                budget=10_000_000,
                audit_name=f"JIT_CACHE_MANDEL_{width}x{height}",
            )
            out_off = (out_va - s2.RV_RAM_OFF) & MASK32
            got = list(c_j.guest_ram[out_off : out_off + width * height])
            self.assertEqual(got, ref)
            blks = read_state_u32(c_j, jit.OFF_JIT_BLOCKS)
            chains = read_state_u32(c_j, jit.OFF_JIT_CHAIN_PATCHES)
            cbytes = read_state_u32(c_j, jit.OFF_JIT_CURSOR) - jit.JIT_CODE_BASE
            print(
                f"  Mandelbrot {width:2d}x{height:2d} (iters={sum(ref):4d}): "
                f"E1_interp={c_i.steps:9,d}  E2_jit={c_j.steps:7,d}  "
                f"({c_i.steps / c_j.steps:5.2f}x over E1) | blocks={blks} chains={chains} cache={cbytes}B"
            )
            if (width, height) == (16, 12):
                self.assertGreater(c_i.steps / c_j.steps, 20.0)

    def test_10_fflags_nv_dz_of_uf_nx_interp_and_jit(self) -> None:
        """Verify exact IEEE-754 fcsr.fflags (NV/DZ/OF/UF/NX, tininess-after-rounding,
        sNaN vs qNaN, FMIN/FMAX/FEQ/FLT/FLE, FCVT.W/WU, FMADD) in BOTH Interp AND JIT!"""
        NX, UF, OF, DZ, NV = 0x01, 0x02, 0x04, 0x08, 0x10
        data_va = s2.RV_RAM_BASE + 0x2000
        out_va = s2.RV_RAM_BASE + 0x3000

        # Double-precision constants at data_va + i*8:
        #  0: 1.0, 1: 2^-60, 2: 3.0, 3: 2.0, 4: +0.0, 5: -0.0, 6: -1.0,
        #  7: +Inf, 8: -Inf, 9: qNaN, 10: sNaN, 11: 1e200, 12: 1e-200,
        #  13: 2^-1022 (min normal), 14: (1.0 - 2^-53) -> min_norm*(1-2^-53) rounds UP to min_norm under RNE!
        #  15: 2^-1020, 16: 2^-5 (product = exact subnormal 2^-1025!),
        #  17: 0.5, 18: -2^31 (-2147483648.0), 19: -0.9, 20: 1.5, 21: 42.0,
        #  22: DBL_MAX, 23: boxed f32 sNaN, 24: unboxed f32
        min_norm = 0x0010000000000000
        almost_one = tfp.f64_bits(1.0) - 1   # 1.0 - 2^-53; min_norm * almost_one = 2^-1022 - 2^-1075 -> rounds UP to 2^-1022 under RNE!
        sub_inex_b = tfp.f64_bits(0.5) + 1   # 0.5 + 2^-53; min_norm * (0.5 + 2^-53) = 2^-1023 + 2^-1075 -> stays subnormal, inexact (UF|NX)!
        vals = [
            tfp.f64_bits(1.0),               # 0
            tfp.f64_bits(2.0 ** -60),        # 1
            tfp.f64_bits(3.0),               # 2
            tfp.f64_bits(2.0),               # 3
            0x0000000000000000,              # 4: +0.0
            0x8000000000000000,              # 5: -0.0
            tfp.f64_bits(-1.0),              # 6
            0x7FF0000000000000,              # 7: +Inf
            0xFFF0000000000000,              # 8: -Inf
            0x7FF8000000000000,              # 9: qNaN
            0x7FF0000000000001,              # 10: sNaN
            tfp.f64_bits(1e200),             # 11
            tfp.f64_bits(1e-200),            # 12
            min_norm,                        # 13
            almost_one,                      # 14
            tfp.f64_bits(2.0 ** -1020),      # 15
            tfp.f64_bits(2.0 ** -5),         # 16
            sub_inex_b,                      # 17
            tfp.f64_bits(-2147483648.0),     # 18: -2^31
            tfp.f64_bits(-0.9),              # 19
            tfp.f64_bits(1.5),               # 20
            tfp.f64_bits(42.0),              # 21
            0x7FEFFFFFFFFFFFFF,              # 22: DBL_MAX
            tfp.box_f32(0x7F800001),         # 23: boxed f32 sNaN
            0x123456787F800001,              # 24: unboxed f32 (treated as qNaN -> NO NV!)
        ]

        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.A1, out_va)
        for i in range(len(vals)):
            p.w32(enc_fld(i, tjit.A0, i * 8))

        expected: list[tuple[str, int]] = []

        def check_case(name: str, emit_fn, exp_flags: int) -> None:
            idx = len(expected)
            p.w32(enc_csrrwi(0, 0x001, 0))   # fsflags x0 (clear fflags = 0)
            emit_fn()
            p.w32(enc_csrrs(tjit.T0, 0x001, 0))  # frflags t0
            p.sw(tjit.T0, idx * 4, tjit.A1)
            expected.append((name, exp_flags))

        # 1. Exact & NX cases
        check_case("fadd exact 1+2", lambda: p.w32(tfp.enc_fp_r(0x01, 3, 0, 0, 26)), 0)
        check_case("fadd NX 1+2^-60", lambda: p.w32(tfp.enc_fp_r(0x01, 1, 0, 0, 26)), NX)
        check_case("fadd NX then FSD then frflags", lambda: (
            p.w32(tfp.enc_fp_r(0x01, 1, 0, 0, 26)),
            p.w32(enc_fsd(26, tjit.A1, 512)),
        ), NX)
        check_case("fdiv NX 1/3", lambda: p.w32(tfp.enc_fp_r(0x0D, 2, 0, 0, 26)), NX)
        check_case("fsqrt NX sqrt(2)", lambda: p.w32(tfp.enc_fp_r(0x2D, 0, 3, 0, 26)), NX)
        check_case("fsqrt exact sqrt(-0)", lambda: p.w32(tfp.enc_fp_r(0x2D, 0, 5, 0, 26)), 0)

        # 2. DZ cases
        check_case("fdiv DZ 1/+0", lambda: p.w32(tfp.enc_fp_r(0x0D, 4, 0, 0, 26)), DZ)
        check_case("fdiv DZ -1/-0", lambda: p.w32(tfp.enc_fp_r(0x0D, 5, 6, 0, 26)), DZ)

        # 3. NV cases (arith + FMA + compares + FMIN/FMAX + FCVT)
        check_case("fadd qNaN+1 -> 0", lambda: p.w32(tfp.enc_fp_r(0x01, 0, 9, 0, 26)), 0)
        check_case("fadd sNaN+1 -> NV", lambda: p.w32(tfp.enc_fp_r(0x01, 0, 10, 0, 26)), NV)
        check_case("fadd qNaN+sNaN -> NV", lambda: p.w32(tfp.enc_fp_r(0x01, 10, 9, 0, 26)), NV)
        check_case("fsub Inf-Inf -> NV", lambda: p.w32(tfp.enc_fp_r(0x05, 7, 7, 0, 26)), NV)
        check_case("fmul 0*Inf -> NV", lambda: p.w32(tfp.enc_fp_r(0x09, 7, 4, 0, 26)), NV)
        check_case("fdiv 0/0 -> NV", lambda: p.w32(tfp.enc_fp_r(0x0D, 4, 4, 0, 26)), NV)
        check_case("fsqrt(-1) -> NV", lambda: p.w32(tfp.enc_fp_r(0x2D, 0, 6, 0, 26)), NV)
        check_case("fmadd 0*Inf+qNaN -> NV", lambda: p.w32(tfp.enc_fmadd(0x43, 9, 1, 7, 4, 0, 26)), NV)
        check_case("feq qNaN == 1 -> 0", lambda: p.w32(tfp.enc_fp_r(0x51, 0, 9, 2, tjit.T1)), 0)
        check_case("feq sNaN == 1 -> NV", lambda: p.w32(tfp.enc_fp_r(0x51, 0, 10, 2, tjit.T1)), NV)
        check_case("flt qNaN < 1 -> NV", lambda: p.w32(tfp.enc_fp_r(0x51, 0, 9, 1, tjit.T1)), NV)
        check_case("fle x0, qNaN <= 1 -> NV", lambda: p.w32(tfp.enc_fp_r(0x51, 0, 9, 0, 0)), NV)
        check_case("fmin qNaN, 1 -> 0", lambda: p.w32(tfp.enc_fp_r(0x15, 0, 9, 0, 26)), 0)
        check_case("fmin sNaN, 1 -> NV", lambda: p.w32(tfp.enc_fp_r(0x15, 0, 10, 0, 26)), NV)
        check_case("fcvt.d.s boxed sNaN -> NV", lambda: p.w32(tfp.enc_fp_r(0x21, 0, 23, 0, 26)), NV)
        check_case("fcvt.d.s unboxed -> 0", lambda: p.w32(tfp.enc_fp_r(0x21, 0, 24, 0, 26)), 0)
        check_case("fld/fsd sNaN -> 0", lambda: (
            p.w32(enc_fld(27, tjit.A0, 10 * 8)),
            p.w32(enc_fsd(27, tjit.A1, 520)),
        ), 0)

        # 4. OF|NX cases
        check_case("fmul 1e200*1e200 -> OF|NX", lambda: p.w32(tfp.enc_fp_r(0x09, 11, 11, 0, 26)), OF | NX)
        check_case("fadd DBL_MAX+DBL_MAX RTZ -> OF|NX", lambda: p.w32(tfp.enc_fp_r(0x01, 22, 22, 1, 26)), OF | NX)
        check_case("fcvt.s.d 1e200 -> OF|NX", lambda: p.w32(tfp.enc_fp_r(0x20, 1, 11, 0, 26)), OF | NX)

        # 5. UF|NX vs NX (RISC-V tininess AFTER rounding!)
        check_case("fmul 1e-200*1e-200 -> UF|NX", lambda: p.w32(tfp.enc_fp_r(0x09, 12, 12, 0, 26)), UF | NX)
        check_case("fmul exact subnormal -> 0", lambda: p.w32(tfp.enc_fp_r(0x09, 16, 15, 0, 26)), 0)
        check_case("fmul tiny->min_norm (tininess-after-round) -> NX only!", lambda: p.w32(tfp.enc_fp_r(0x09, 14, 13, 0, 26)), NX)
        check_case("fmul inexact subnormal -> UF|NX", lambda: p.w32(tfp.enc_fp_r(0x09, 17, 13, 0, 26)), UF | NX)

        # 6. FCVT.W/WU & FCVT.S.W
        check_case("fcvt.w.d(-2^31) -> 0 (in-range!)", lambda: p.w32(tfp.enc_fp_r(0x61, 0, 18, 0, tjit.T1)), 0)
        check_case("fcvt.wu.d(-0.9, rtz) -> NX (in-range 0!)", lambda: p.w32(tfp.enc_fp_r(0x61, 1, 19, 1, tjit.T1)), NX)
        check_case("fcvt.w.d(1.5) -> NX", lambda: p.w32(tfp.enc_fp_r(0x61, 0, 20, 0, tjit.T1)), NX)
        check_case("fcvt.w.d(42.0) -> 0", lambda: p.w32(tfp.enc_fp_r(0x61, 0, 21, 0, tjit.T1)), 0)
        check_case("fcvt.w.d(qNaN) -> NV", lambda: p.w32(tfp.enc_fp_r(0x61, 0, 9, 0, tjit.T1)), NV)
        check_case("fcvt.w.d(+Inf) -> NV", lambda: p.w32(tfp.enc_fp_r(0x61, 0, 7, 0, tjit.T1)), NV)
        check_case("fcvt.s.w(0x01000001) -> NX", lambda: (
            p.lui(tjit.T2, 0x01000000),
            p.addi(tjit.T2, tjit.T2, 1),
            p.w32(tfp.enc_fp_r(0x68, 0, tjit.T2, 0, 26)),
        ), NX)

        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()

        init_data = struct.pack(f"<{len(vals)}Q", *vals)
        c_i, c_j = run_both(p.finalize(), init_mem={data_va: init_data}, audit_name="JIT_CACHE_T10_FFLAGS")
        out_off = (out_va - s2.RV_RAM_OFF) & MASK32
        got = struct.unpack_from(f"<{len(expected)}I", c_j.guest_ram, out_off)
        for idx, (name, exp_f) in enumerate(expected):
            self.assertEqual(got[idx], exp_f, f"fflags mismatch on {name!r}: got 0x{got[idx]:02x}, expected 0x{exp_f:02x}")

    def test_11_exact_fma_fastpath_and_edges(self) -> None:
        """Exact fast-path + slow-path IEEE-754 binary64 FMA across normal, cancel, tie, ovf/udf, Inf/NaN."""
        cases = [
            (0.375123456789, 0.712345678912, -1.234567890123),
            (-0.812345678901, 0.456789012345, 0.256789012345),
            (1.0 + 2**-26, 1.0 - 2**-26, -1.0),
            (1.0 + 2**-52, 1.0 + 2**-52, -(1.0 + 2**-51)),
            (1.0 + 2**-52, 1.0 + 2**-52, 2**-53),
            (1.5, 2.0, -3.0),
            (0.0, 1e100, -0.0),
            (-0.0, 1.0, -0.0),
            (1e200, 1e200, -1e308),
            (1e-200, 1e-200, 1e-310),
            (float("inf"), 0.0, 1.0),
            (float("nan"), 1.0, 2.0),
        ]
        data_va = 0x80008000
        out_va = 0x80009000
        init = bytearray()
        for a, b, c in cases:
            init += struct.pack("<ddd", a, b, c)
        p = tjit.RV32Prog()
        p.lui(tjit.A0, data_va)
        p.lui(tjit.A1, out_va)
        for idx in range(len(cases)):
            off = idx * 24
            p.w32(enc_fld(1, tjit.A0, off))
            p.w32(enc_fld(2, tjit.A0, off + 8))
            p.w32(enc_fld(3, tjit.A0, off + 16))
            for k, opc in enumerate((0x43, 0x47, 0x4B, 0x4F)):
                p.w32(enc_csrrwi(0, 0x001, 0))
                p.w32(tfp.enc_fmadd(opc, 3, 1, 2, 1, 0, 4))
                p.w32(enc_csrrs(tjit.T1, 0x001, 0))
                p.w32(enc_fsd(4, tjit.A1, (idx * 4 + k) * 16))
                p.sw(tjit.T1, (idx * 4 + k) * 16 + 8, tjit.A1)
        p.addi(tjit.A7, tjit.ZERO, 8)
        p.ecall()
        run_both(p.finalize(), init_mem={data_va: bytes(init)}, budget=1_500_000, audit_name="JIT_CACHE_T11_FMA")


if __name__ == "__main__":
    unittest.main()
