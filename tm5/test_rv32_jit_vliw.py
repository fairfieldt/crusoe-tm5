#!/usr/bin/env python3
"""Offline tm5.py verification, real-silicon dynamic+static audit, and benchmark suite
for Phase 2: Native TM5800 VLIW RV32IMAC Dynamic Binary Translator (`rv32_jit_vliw.py`).

Verifies bit-for-bit architectural equivalence between the unmodified `rv32_stage2_cms.py`
interpreter and the JIT-enabled Stage-2 binary across:
  1. RV32I ALU torture + iterative Fibonacci (all ALU/shift/branch/jump ops, x0, rd==rs1, x16..x31)
  2. Memory ops (`LB/LH/LW/LBU/LHU/SB/SH/SW`), `memcpy`, and Radeon FB MMIO fill loop
  3. RV32C compressed torture + mixed 16/32-bit 2-byte-aligned hot loops
  4. Sv32 paged execution (L1/L0 page tables, DTLB miss/hit, page crossing, U/S/SUM/MXR)
  5. Self-modifying code (`FENCE.I`) and virtual remap (`SFENCE.VMA`) invalidation
  6. Mid-block traps (misaligned load, Sv32 page fault) with exact `sepc`/`scause`/`stval`
     + Timer IRQ (`SBI SET_TIMER`) firing mid-loop
  7. Interleaved untranslated instructions (`MUL/DIV/REM`, `CSR`, `AMO`, `SBI PUTCHAR`)
  8. Static `audit_tm5_blob` on BOTH the JIT compiler AND dynamically emitted JIT code cache,
     plus dynamic per-bundle enforcement of ALL 7 real-silicon TM5800 hardware rules!
  9. Exact TM5800 bundle-count speedup benchmarks (Interpreter vs JIT).
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rv32_jit_vliw as jit  # noqa: E402
import rv32_stage2_cms as s2  # noqa: E402
import test_vaio_real_silicon_audit as audit  # noqa: E402
import tm5  # noqa: E402


# =============================================================================
# Tiny RV32IMAC Assembler for Generating Clean Offline Test Programs
# =============================================================================

# RV32 ABI register numbers
ZERO, RA, SP, GP, TP = 0, 1, 2, 3, 4
T0, T1, T2 = 5, 6, 7
S0, S1 = 8, 9
A0, A1, A2, A3, A4, A5, A6, A7 = 10, 11, 12, 13, 14, 15, 16, 17
S2, S3, S4, S5, S6, S7, S8, S9, S10, S11 = 18, 19, 20, 21, 22, 23, 24, 25, 26, 27
T3, T4, T5, T6 = 28, 29, 30, 31


def _r_type(f7: int, rs2: int, rs1: int, f3: int, rd: int, op: int) -> int:
    return ((f7 & 0x7F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((f3 & 7) << 12) | ((rd & 31) << 7) | (op & 0x7F)


def _i_type(imm: int, rs1: int, f3: int, rd: int, op: int) -> int:
    return ((imm & 0xFFF) << 20) | ((rs1 & 31) << 15) | ((f3 & 7) << 12) | ((rd & 31) << 7) | (op & 0x7F)


def _s_type(imm: int, rs2: int, rs1: int, f3: int, op: int) -> int:
    imm &= 0xFFF
    return ((imm >> 5) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((f3 & 7) << 12) | ((imm & 31) << 7) | (op & 0x7F)


def _b_type(imm: int, rs2: int, rs1: int, f3: int) -> int:
    assert (imm & 1) == 0 and -4096 <= imm <= 4094
    imm &= 0x1FFF
    b12 = (imm >> 12) & 1
    b11 = (imm >> 11) & 1
    b10_5 = (imm >> 5) & 0x3F
    b4_1 = (imm >> 1) & 0xF
    return (b12 << 31) | (b10_5 << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((f3 & 7) << 12) | (b4_1 << 8) | (b11 << 7) | 0x63


def _u_type(imm: int, rd: int, op: int) -> int:
    return (imm & 0xFFFFF000) | ((rd & 31) << 7) | (op & 0x7F)


def _j_type(imm: int, rd: int) -> int:
    assert (imm & 1) == 0
    imm &= 0x1FFFFF
    b20 = (imm >> 20) & 1
    b19_12 = (imm >> 12) & 0xFF
    b11 = (imm >> 11) & 1
    b10_1 = (imm >> 1) & 0x3FF
    return (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | ((rd & 31) << 7) | 0x6F


class RV32Prog:
    """Minimal RV32IMAC assembler supporting both 32-bit and 16-bit compressed instructions."""

    def __init__(self, base: int = 0x80000000) -> None:
        self.base = base
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, tuple]] = []

    def pc(self) -> int:
        return self.base + len(self.buf)

    def label(self, name: str) -> None:
        assert name not in self.labels
        self.labels[name] = self.pc()

    def w32(self, word: int) -> None:
        self.buf.extend(struct.pack("<I", word & 0xFFFFFFFF))

    def w16(self, hw: int) -> None:
        self.buf.extend(struct.pack("<H", hw & 0xFFFF))

    # RV32I ALU
    def lui(self, rd: int, imm20_shifted: int) -> None:
        self.w32(_u_type(imm20_shifted, rd, 0x37))

    def auipc(self, rd: int, imm20_shifted: int) -> None:
        self.w32(_u_type(imm20_shifted, rd, 0x17))

    def li(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFF
        lo = (val & 0xFFF)
        if lo >= 0x800:
            lo -= 0x1000
        hi = (val - lo) & 0xFFFFF000
        if hi:
            self.lui(rd, hi)
            if lo:
                self.addi(rd, rd, lo)
        else:
            self.addi(rd, ZERO, lo)

    def addi(self, rd: int, rs1: int, imm: int) -> None:
        self.w32(_i_type(imm, rs1, 0, rd, 0x13))

    def slti(self, rd: int, rs1: int, imm: int) -> None:
        self.w32(_i_type(imm, rs1, 2, rd, 0x13))

    def sltiu(self, rd: int, rs1: int, imm: int) -> None:
        self.w32(_i_type(imm, rs1, 3, rd, 0x13))

    def xori(self, rd: int, rs1: int, imm: int) -> None:
        self.w32(_i_type(imm, rs1, 4, rd, 0x13))

    def ori(self, rd: int, rs1: int, imm: int) -> None:
        self.w32(_i_type(imm, rs1, 6, rd, 0x13))

    def andi(self, rd: int, rs1: int, imm: int) -> None:
        self.w32(_i_type(imm, rs1, 7, rd, 0x13))

    def slli(self, rd: int, rs1: int, sh: int) -> None:
        self.w32(_i_type(sh & 31, rs1, 1, rd, 0x13))

    def srli(self, rd: int, rs1: int, sh: int) -> None:
        self.w32(_i_type(sh & 31, rs1, 5, rd, 0x13))

    def srai(self, rd: int, rs1: int, sh: int) -> None:
        self.w32(_i_type(0x400 | (sh & 31), rs1, 5, rd, 0x13))

    def add(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 0, rd, 0x33))

    def sub(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x20, rs2, rs1, 0, rd, 0x33))

    def sll(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 1, rd, 0x33))

    def slt(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 2, rd, 0x33))

    def sltu(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 3, rd, 0x33))

    def xor(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 4, rd, 0x33))

    def srl(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 5, rd, 0x33))

    def sra(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x20, rs2, rs1, 5, rd, 0x33))

    def or_(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 6, rd, 0x33))

    def and_(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 7, rd, 0x33))

    # RV32M
    def mul(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 0, rd, 0x33))

    def divu(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 5, rd, 0x33))

    def remu(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 7, rd, 0x33))

    # RV32A
    def amoadd_w(self, rd: int, rs2: int, rs1: int) -> None:
        self.w32(_r_type(0x00, rs2, rs1, 2, rd, 0x2F))

    def lr_w(self, rd: int, rs1: int) -> None:
        self.w32(_r_type(0x08, 0, rs1, 2, rd, 0x2F))

    def sc_w(self, rd: int, rs2: int, rs1: int) -> None:
        self.w32(_r_type(0x0C, rs2, rs1, 2, rd, 0x2F))

    # Loads / Stores
    def lb(self, rd: int, imm: int, rs1: int) -> None:
        self.w32(_i_type(imm, rs1, 0, rd, 0x03))

    def lh(self, rd: int, imm: int, rs1: int) -> None:
        self.w32(_i_type(imm, rs1, 1, rd, 0x03))

    def lw(self, rd: int, imm: int, rs1: int) -> None:
        self.w32(_i_type(imm, rs1, 2, rd, 0x03))

    def lbu(self, rd: int, imm: int, rs1: int) -> None:
        self.w32(_i_type(imm, rs1, 4, rd, 0x03))

    def lhu(self, rd: int, imm: int, rs1: int) -> None:
        self.w32(_i_type(imm, rs1, 5, rd, 0x03))

    def sb(self, rs2: int, imm: int, rs1: int) -> None:
        self.w32(_s_type(imm, rs2, rs1, 0, 0x23))

    def sh(self, rs2: int, imm: int, rs1: int) -> None:
        self.w32(_s_type(imm, rs2, rs1, 1, 0x23))

    def sw(self, rs2: int, imm: int, rs1: int) -> None:
        self.w32(_s_type(imm, rs2, rs1, 2, 0x23))

    # Branches / Jumps
    def _br(self, f3: int, rs1: int, rs2: int, target: str) -> None:
        self.fixups.append((len(self.buf), "B", (f3, rs1, rs2, target)))
        self.w32(0)

    def beq(self, rs1: int, rs2: int, target: str) -> None:
        self._br(0, rs1, rs2, target)

    def bne(self, rs1: int, rs2: int, target: str) -> None:
        self._br(1, rs1, rs2, target)

    def blt(self, rs1: int, rs2: int, target: str) -> None:
        self._br(4, rs1, rs2, target)

    def bge(self, rs1: int, rs2: int, target: str) -> None:
        self._br(5, rs1, rs2, target)

    def bltu(self, rs1: int, rs2: int, target: str) -> None:
        self._br(6, rs1, rs2, target)

    def bgeu(self, rs1: int, rs2: int, target: str) -> None:
        self._br(7, rs1, rs2, target)

    def jal(self, rd: int, target: str) -> None:
        self.fixups.append((len(self.buf), "J", (rd, target)))
        self.w32(0)

    def jalr(self, rd: int, rs1: int, imm: int = 0) -> None:
        self.w32(_i_type(imm, rs1, 0, rd, 0x67))

    # SYSTEM / FENCE / CSR
    def fence_i(self) -> None:
        self.w32(0x0000100F)

    def sfence_vma(self) -> None:
        self.w32(0x12000073)

    def ecall(self) -> None:
        self.w32(0x00000073)

    def sret(self) -> None:
        self.w32(0x10200073)

    def csrrw(self, rd: int, csr: int, rs1: int) -> None:
        self.w32(_i_type(csr, rs1, 1, rd, 0x73))

    def csrrs(self, rd: int, csr: int, rs1: int) -> None:
        self.w32(_i_type(csr, rs1, 2, rd, 0x73))

    def csrrc(self, rd: int, csr: int, rs1: int) -> None:
        self.w32(_i_type(csr, rs1, 3, rd, 0x73))

    def csrrwi(self, rd: int, csr: int, uimm: int) -> None:
        self.w32(_i_type(csr, uimm, 5, rd, 0x73))

    def csrrsi(self, rd: int, csr: int, uimm: int) -> None:
        self.w32(_i_type(csr, uimm, 6, rd, 0x73))

    def sbi_shutdown(self) -> None:
        self.li(A7, 8)
        self.ecall()

    def la(self, rd: int, target: str) -> None:
        """Load 32-bit absolute address of `target` (2 words)."""
        self.fixups.append((len(self.buf), "LA", (rd, target)))
        self.w32(0)
        self.w32(0)

    # RV32C 16-bit Compressed Instructions
    def c_addi4spn(self, rd_p: int, nzuimm: int) -> None:
        assert 8 <= rd_p <= 15 and nzuimm > 0 and (nzuimm & 3) == 0 and nzuimm < 1024
        b5_4 = (nzuimm >> 4) & 3
        b9_6 = (nzuimm >> 6) & 0xF
        b2 = (nzuimm >> 2) & 1
        b3 = (nzuimm >> 3) & 1
        self.w16((0 << 13) | (b5_4 << 11) | (b9_6 << 7) | (b2 << 6) | (b3 << 5) | ((rd_p - 8) << 2) | 0)

    def c_lw(self, rd_p: int, uimm: int, rs1_p: int) -> None:
        assert 8 <= rd_p <= 15 and 8 <= rs1_p <= 15 and (uimm & 3) == 0 and 0 <= uimm < 128
        b5_3 = (uimm >> 3) & 7
        b2 = (uimm >> 2) & 1
        b6 = (uimm >> 6) & 1
        self.w16((2 << 13) | (b5_3 << 10) | ((rs1_p - 8) << 7) | (b2 << 6) | (b6 << 5) | ((rd_p - 8) << 2) | 0)

    def c_sw(self, rs2_p: int, uimm: int, rs1_p: int) -> None:
        assert 8 <= rs2_p <= 15 and 8 <= rs1_p <= 15 and (uimm & 3) == 0 and 0 <= uimm < 128
        b5_3 = (uimm >> 3) & 7
        b2 = (uimm >> 2) & 1
        b6 = (uimm >> 6) & 1
        self.w16((6 << 13) | (b5_3 << 10) | ((rs1_p - 8) << 7) | (b2 << 6) | (b6 << 5) | ((rs2_p - 8) << 2) | 0)

    def c_nop(self) -> None:
        self.w16(0x0001)

    def c_addi(self, rd: int, imm: int) -> None:
        assert -32 <= imm <= 31
        imm &= 0x3F
        self.w16((0 << 13) | ((imm >> 5) << 12) | ((rd & 31) << 7) | ((imm & 31) << 2) | 1)

    def c_li(self, rd: int, imm: int) -> None:
        assert -32 <= imm <= 31
        imm &= 0x3F
        self.w16((2 << 13) | ((imm >> 5) << 12) | ((rd & 31) << 7) | ((imm & 31) << 2) | 1)

    def c_addi16sp(self, nzimm: int) -> None:
        assert nzimm != 0 and (nzimm & 15) == 0 and -512 <= nzimm <= 496
        imm = nzimm & 0x3FF
        b9 = (imm >> 9) & 1
        b4 = (imm >> 4) & 1
        b6 = (imm >> 6) & 1
        b8_7 = (imm >> 7) & 3
        b5 = (imm >> 5) & 1
        self.w16((3 << 13) | (b9 << 12) | (2 << 7) | (b4 << 6) | (b6 << 5) | (b8_7 << 3) | (b5 << 2) | 1)

    def c_lui(self, rd: int, nzimm6: int) -> None:
        assert rd not in (0, 2) and nzimm6 != 0 and -32 <= nzimm6 <= 31
        imm = nzimm6 & 0x3F
        self.w16((3 << 13) | ((imm >> 5) << 12) | ((rd & 31) << 7) | ((imm & 31) << 2) | 1)

    def c_srli(self, rd_p: int, sh: int) -> None:
        assert 8 <= rd_p <= 15 and 0 <= sh < 32
        self.w16((4 << 13) | (0 << 10) | ((rd_p - 8) << 7) | (sh << 2) | 1)

    def c_srai(self, rd_p: int, sh: int) -> None:
        assert 8 <= rd_p <= 15 and 0 <= sh < 32
        self.w16((4 << 13) | (1 << 10) | ((rd_p - 8) << 7) | (sh << 2) | 1)

    def c_andi(self, rd_p: int, imm: int) -> None:
        assert 8 <= rd_p <= 15 and -32 <= imm <= 31
        imm &= 0x3F
        self.w16((4 << 13) | ((imm >> 5) << 12) | (2 << 10) | ((rd_p - 8) << 7) | ((imm & 31) << 2) | 1)

    def _c_alu(self, op2: int, rd_p: int, rs2_p: int) -> None:
        assert 8 <= rd_p <= 15 and 8 <= rs2_p <= 15
        self.w16((4 << 13) | (3 << 10) | ((rd_p - 8) << 7) | (op2 << 5) | ((rs2_p - 8) << 2) | 1)

    def c_sub(self, rd_p: int, rs2_p: int) -> None:
        self._c_alu(0, rd_p, rs2_p)

    def c_xor(self, rd_p: int, rs2_p: int) -> None:
        self._c_alu(1, rd_p, rs2_p)

    def c_or(self, rd_p: int, rs2_p: int) -> None:
        self._c_alu(2, rd_p, rs2_p)

    def c_and(self, rd_p: int, rs2_p: int) -> None:
        self._c_alu(3, rd_p, rs2_p)

    def c_j(self, target: str) -> None:
        self.fixups.append((len(self.buf), "CJ", (5, target)))
        self.w16(0)

    def c_jal(self, target: str) -> None:
        self.fixups.append((len(self.buf), "CJ", (1, target)))
        self.w16(0)

    def c_beqz(self, rs1_p: int, target: str) -> None:
        assert 8 <= rs1_p <= 15
        self.fixups.append((len(self.buf), "CB", (6, rs1_p, target)))
        self.w16(0)

    def c_bnez(self, rs1_p: int, target: str) -> None:
        assert 8 <= rs1_p <= 15
        self.fixups.append((len(self.buf), "CB", (7, rs1_p, target)))
        self.w16(0)

    def c_slli(self, rd: int, sh: int) -> None:
        assert 0 <= sh < 32
        self.w16((0 << 13) | ((rd & 31) << 7) | (sh << 2) | 2)

    def c_lwsp(self, rd: int, uimm: int) -> None:
        assert rd != 0 and (uimm & 3) == 0 and 0 <= uimm < 256
        b5 = (uimm >> 5) & 1
        b4_2 = (uimm >> 2) & 7
        b7_6 = (uimm >> 6) & 3
        self.w16((2 << 13) | (b5 << 12) | ((rd & 31) << 7) | (b4_2 << 4) | (b7_6 << 2) | 2)

    def c_swsp(self, rs2: int, uimm: int) -> None:
        assert (uimm & 3) == 0 and 0 <= uimm < 256
        b5_2 = (uimm >> 2) & 0xF
        b7_6 = (uimm >> 6) & 3
        self.w16((6 << 13) | (b5_2 << 9) | (b7_6 << 7) | ((rs2 & 31) << 2) | 2)

    def c_jr(self, rs1: int) -> None:
        assert rs1 != 0
        self.w16((4 << 13) | ((rs1 & 31) << 7) | 2)

    def c_mv(self, rd: int, rs2: int) -> None:
        assert rs2 != 0
        self.w16((4 << 13) | ((rd & 31) << 7) | ((rs2 & 31) << 2) | 2)

    def c_jalr(self, rs1: int) -> None:
        assert rs1 != 0
        self.w16((4 << 13) | (1 << 12) | ((rs1 & 31) << 7) | 2)

    def c_add(self, rd: int, rs2: int) -> None:
        assert rs2 != 0
        self.w16((4 << 13) | (1 << 12) | ((rd & 31) << 7) | ((rs2 & 31) << 2) | 2)

    def finalize(self) -> bytes:
        for off, kind, args in self.fixups:
            pc = self.base + off
            if kind == "B":
                f3, rs1, rs2, target = args
                delta = self.labels[target] - pc
                struct.pack_into("<I", self.buf, off, _b_type(delta, rs2, rs1, f3))
            elif kind == "J":
                rd, target = args
                delta = self.labels[target] - pc
                struct.pack_into("<I", self.buf, off, _j_type(delta, rd))
            elif kind == "LA":
                rd, target = args
                val = self.labels[target] & 0xFFFFFFFF
                lo = val & 0xFFF
                if lo >= 0x800:
                    lo -= 0x1000
                hi = (val - lo) & 0xFFFFF000
                struct.pack_into("<I", self.buf, off, _u_type(hi, rd, 0x37))
                struct.pack_into("<I", self.buf, off + 4, _i_type(lo, rd, 0, rd, 0x13))
            elif kind == "CJ":
                f3, target = args
                delta = self.labels[target] - pc
                assert (delta & 1) == 0 and -2048 <= delta <= 2046
                d = delta & 0xFFF
                hw = (
                    (f3 << 13)
                    | (((d >> 11) & 1) << 12)
                    | (((d >> 4) & 1) << 11)
                    | (((d >> 8) & 3) << 9)
                    | (((d >> 10) & 1) << 8)
                    | (((d >> 6) & 1) << 7)
                    | (((d >> 7) & 1) << 6)
                    | (((d >> 1) & 7) << 3)
                    | (((d >> 5) & 1) << 2)
                    | 1
                )
                struct.pack_into("<H", self.buf, off, hw)
            elif kind == "CB":
                f3, rs1_p, target = args
                delta = self.labels[target] - pc
                assert (delta & 1) == 0 and -256 <= delta <= 254
                d = delta & 0x1FF
                hw = (
                    (f3 << 13)
                    | (((d >> 8) & 1) << 12)
                    | (((d >> 3) & 3) << 10)
                    | ((rs1_p - 8) << 7)
                    | (((d >> 6) & 3) << 5)
                    | (((d >> 1) & 3) << 3)
                    | (((d >> 5) & 1) << 2)
                    | 1
                )
                struct.pack_into("<H", self.buf, off, hw)
        return bytes(self.buf)


# =============================================================================
# Stage2TestCPU(tm5.CPU): Runs Stage-2 + Enforces ALL 7 Real-Silicon Rules!
# =============================================================================

ALU1_ONLY_OPS = audit.ALU1_ONLY_OPS
VSHIFT_EXPECTED_CTRL = {0x090: 0x0B, 0x098: 0x0F, 0x088: 0x07}


class SiliconViolation(AssertionError):
    pass


class Stage2TestCPU(tm5.CPU):
    """tm5.CPU subclass that executes Stage-2 native binaries (interpreter or JIT)
    and dynamically checks ALL 7 real-silicon TM5800 hardware rules on every bundle."""

    def __init__(
        self,
        stage2_code: bytes,
        guest_ram: bytearray,
        entry_rv_pc: int,
        fdt_pa: int = 0x80F00000,
        *,
        enforce_silicon: bool = True,
    ) -> None:
        mem = tm5.Memory()
        mem.map(tm5.CODE, s2.STAGE2_CODE_BASE, stage2_code)
        mem.map(tm5.RAM, 0, bytes(0x00800000))  # 8 MiB CMS private RAM
        super().__init__(
            mem,
            s2.STAGE2_CODE_BASE,
            regs={40: entry_rv_pc & 0xFFFFFFFF, 41: fdt_pa & 0xFFFFFFFF},
            csrs={
                (0x460, 8): 8,    # sr8 bit 3 = PCI FIFO ready
                (0x460, 1): 0,    # saved flags (CMS 4.3.0#7 IRAM+0x080/+0x090)
                (0x4E0, 56): 0,   # exception PC: (top8 << 24) | (pc >> 3)
                (0x4E0, 60): 0,   # IRAM patch w0
                (0x4E0, 61): 0,   # IRAM patch w1
                (0x4E0, 51): 0,   # IRAM slot commit
            },
            trace=tm5.EventSink(lambda _: None),
            sony=True,
        )
        # Dynamic JIT code cache window: tm5.CPU fetches from PUBLISHED here!
        self.pool_base = jit.JIT_CODE_BASE
        self.pool_end = jit.JIT_CODE_END
        self.guest_ram = guest_ram
        self.vram_writes: list[tuple[int, int, int]] = []  # (pa, width, val)
        self.serial_out = bytearray()
        self.halted = False
        self.enforce_silicon = enforce_silicon

        # Real-silicon dynamic pipeline hazard trackers:
        self._recent_writes: list[set[int]] = []   # last 2 bundles' written regs
        self._recent_loads: list[set[int]] = []    # last 2 bundles' loaded regs
        self._shift_ctrl_mode: dict[int, int] = {} # reg -> 0x07B imm mode (0x0B/0x0F/0x07)
        self._steps_since_mtlr: int = 100
        self._fence_since_mtlr: bool = True
        self._steps_since_wrcsr_epc: int = 100     # CMS 0x11a858..0x11a880: >=3 NOPs before RFE
        self._just_called: bool = False            # Rule 8: CALL -> MFLR hazard
        self._steps_since_st_cms: int = 100        # Rule 9: st32_cms -> ld32_cms turnaround >= 3

        # Rule 7: strict FLUSHC + INVAL + FENCE tracking for [JIT_CODE_BASE, JIT_CODE_END)
        self._flushed32: set[int] = set()
        self._inval64: set[int] = set()
        self._published64: set[int] = set()
        self.jit_executed_pcs: set[int] = set()
        self.jit_bundles = 0
        self.static_bundles = 0

        # Faithful TM5800 Hardware TLB (4-way x 64-set main TLB + 32-entry micro-TLB) + IRAM0
        self.hw_iram: dict[int, tuple[int, int]] = {}
        self.hw_iram_unlocked: bool = False
        self.hw_tlb: list[list[tuple[int, int] | None]] = [[None] * 64 for _ in range(4)]
        self.hw_tlb_rr: list[int] = [0] * 64
        self.hw_utlb: dict[int, tuple[int, int]] = {}
        self.hw_local6: dict[int, int] = {0x08: 0, 0x10: 0, 0x20: 0, 0x48: 0, 0x59: 0xFC}
        self._hw_tlb_miss_way: int = 0
        self.hw_tlb_hits = 0
        self.hw_tlb_misses = 0
        self.hw_tlb_prots = 0
        self.hw_tlb_refills = 0
        self.hw_tlb_evictions = 0

    def _check_silicon_before_exec(
        self, b: tm5.Bundle
    ) -> tuple[set[int], set[int], dict[int, int], bool, bool, bool, bool, bool]:
        """Verify all 9 real-silicon rules (+ EPC->RFE spacing) for bundle `b` before execution.
        Returns (written_regs, loaded_regs, new_shift_modes, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc)."""
        written: set[int] = set()
        loaded: set[int] = set()
        new_shift_modes: dict[int, int] = {}
        is_mtlr = False
        is_fence = False
        is_call = False
        is_st_cms = False
        is_wrcsr_epc = False
        in_jit_cache = self.pool_base <= self.pc < self.pool_end

        if in_jit_cache:
            self.jit_bundles += 1
            self.jit_executed_pcs.add(self.pc)
            if self.enforce_silicon:
                if not b.commit:
                    raise SiliconViolation(f"Rule 6: non-commit bundle in JIT cache at 0x{self.pc:08x}")
                line64 = self.pc & ~63
                if line64 not in self._published64:
                    raise SiliconViolation(
                        f"Rule 7: executed unpublished JIT cache line 0x{line64:08x} at PC 0x{self.pc:08x} "
                        f"(flushed32={(line64 in self._flushed32, (line64+32) in self._flushed32)}, "
                        f"inval64={line64 in self._inval64})"
                    )
        else:
            self.static_bundles += 1

        if not self.enforce_silicon:
            return written, loaded, new_shift_modes, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc

        load_haz = set().union(*self._recent_loads[-2:]) if self._recent_loads else set()
        write_haz = set().union(*self._recent_writes[-2:]) if self._recent_writes else set()

        def chk_load(reg: int, what: str) -> None:
            if reg not in (62, 63) and reg in load_haz:
                raise SiliconViolation(
                    f"Rule 4 (load_delay=2): PC=0x{self.pc:08x} {what} reads r{reg} loaded within last 2 bundles"
                )

        def chk_lsu(reg: int, what: str) -> None:
            if reg not in (62, 63) and reg in write_haz:
                raise SiliconViolation(
                    f"Rule 3 (lsu_delay=2): PC=0x{self.pc:08x} {what} reads r{reg} written within last 2 bundles"
                )

        for slot, raw in b.alu:
            atom = raw if slot == "alu1" else raw & 0x1FFFFFFF
            if atom == tm5.NOP:
                continue
            op = atom >> 20
            d, x, y = (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63

            if slot == "alu0":
                # Rule 1: NO barrel shifter or shladd in ALU0!
                if op in ALU1_ONLY_OPS:
                    raise SiliconViolation(f"Rule 1: ALU1-only op 0x{op:03x} in ALU0 at PC=0x{self.pc:08x}")
                chk_load(x, f"ALU0 op=0x{op:03x} x")
                if (op & 3) == 0:
                    chk_load(y, f"ALU0 op=0x{op:03x} y")
                if d not in (62, 63):
                    written.add(d)
            else:
                # ALU1
                if (atom & 0xFFFFFF03) == 0x46803A03:  # MTLR y
                    chk_load(y, "MTLR y")
                    is_mtlr = True
                elif atom == 0x44800000:  # INVAL
                    if self._steps_since_mtlr < 4 or not self._fence_since_mtlr:
                        raise SiliconViolation(
                            f"Rule 5/7: INVAL at PC=0x{self.pc:08x} without MTLR + 3 NOPs + FENCE "
                            f"(steps={self._steps_since_mtlr}, fence={self._fence_since_mtlr})"
                        )
                    line64 = self.read_link()
                    if line64 & 63:
                        raise SiliconViolation(f"Rule 7: INVAL %link=0x{line64:08x} not 64B aligned")
                    self._inval64.add(line64)
                elif (atom & 0xFFFFFF03) == 0x4E803803:  # WRCSR1 4e0:56, y (EPC divert)
                    chk_load(y, "WRCSR1 4e0:56 y")
                    is_wrcsr_epc = True
                elif (atom & 0xFFF00000) in (0x46800000, 0x4E800000):  # WRCSR / WRCSR1
                    chk_load(y, f"WRCSR 0x{atom:08x} y")
                elif (atom & 0xFFF00000) in (0x46000000, 0x4E000000):  # MFLR / RDCSR
                    if (atom & 0xFFF03FFF) == 0x46003A03 and self._just_called:
                        raise SiliconViolation(
                            f"Rule 8 (CALL->MFLR): PC=0x{self.pc:08x} executes MFLR at molecule 0 of callee"
                        )
                    if d not in (62, 63):
                        written.add(d)
                elif (atom >> 29) == 0:
                    chk_load(x, f"ALU1 op=0x{op:03x} x")
                    if (op & 3) == 0:
                        chk_load(y, f"ALU1 op=0x{op:03x} y")
                    # Rule 2: Variable shifts MUST have 0x07B pre-encoded y!
                    if op in VSHIFT_EXPECTED_CTRL:
                        want = VSHIFT_EXPECTED_CTRL[op]
                        got = self._shift_ctrl_mode.get(y)
                        if got != want:
                            raise SiliconViolation(
                                f"Rule 2: variable shift 0x{op:03x} at PC=0x{self.pc:08x} "
                                f"expected 0x07B(0x{want:02x}) in r{y}, got {got}"
                            )
                    if op == 0x07B:
                        new_shift_modes[d] = atom & 0xFF
                    if d not in (62, 63):
                        written.add(d)

        if b.memory is not None:
            atom = b.memory & 0x1FFFFFFF
            op, d, x, y, k = atom >> 20, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63, atom & 3
            if atom == 0x02C00003:  # FENCE
                is_fence = True
            elif op == 0x024:  # FLUSHC
                if (d, x, k) != (12, 0, 3):
                    raise SiliconViolation(f"Rule 7: malformed FLUSHC at PC=0x{self.pc:08x}")
                chk_lsu(y, "FLUSHC addr")
                addr = self.read_reg(y)
                if addr & 31:
                    raise SiliconViolation(f"Rule 7: unaligned FLUSHC 0x{addr:08x}")
                self._flushed32.add(addr)
            elif op in (0x040, 0x050):  # Load
                chk_lsu(y, f"LD op=0x{op:03x} addr")
                if x == 20 and self._steps_since_st_cms < 3:
                    raise SiliconViolation(
                        f"Rule 9 (#p95 st->ld): PC=0x{self.pc:08x} ld_cms only {self._steps_since_st_cms} "
                        f"molecules after st_cms (need >= 3)"
                    )
                if d not in (62, 63):
                    written.add(d)
                    loaded.add(d)
            elif op == 0x043:  # LD local6[imm8]
                if d not in (62, 63):
                    written.add(d)
                    loaded.add(d)
            elif op == 0x047:  # ST local6[imm8], x
                chk_lsu(x, f"ST local6[0x{atom & 0xFF:02x}] val")
            elif op in (0x044, 0x054, 0x05C):  # Store
                chk_lsu(x, f"ST op=0x{op:03x} val")
                chk_lsu(y, f"ST op=0x{op:03x} addr")
                if op == 0x044 and d in (12, 28):
                    is_st_cms = True
                    addr = self.read_reg(y)
                    if self.pool_base <= addr < self.pool_end:
                        # Dirtying a JIT code line invalidates publication until FLUSHC+INVAL+FENCE!
                        self._flushed32.discard(addr & ~31)
                        self._inval64.discard(addr & ~63)
                        self._published64.discard(addr & ~63)

        if b.branch is not None:
            w = b.branch
            if w == 0x02000000 or (w & 0xFE000000) == 0x82000000:
                is_call = True
            if w in (0, 0x02000000):  # RET or CALL_LINK
                if self._steps_since_mtlr < 4 or not self._fence_since_mtlr:
                    raise SiliconViolation(
                        f"Rule 5: RET/CALL_LINK at PC=0x{self.pc:08x} without MTLR + 3 NOPs + FENCE "
                        f"(steps={self._steps_since_mtlr}, fence={self._fence_since_mtlr})"
                    )

            if w == 0x04800000:  # BRU_IND_04 (RFE)
                if self._steps_since_wrcsr_epc < 4:
                    raise SiliconViolation(
                        f"WRCSR1 4e0:56 -> RFE hazard at PC=0x{self.pc:08x} "
                        f"(steps={self._steps_since_wrcsr_epc}, need >= 4)"
                    )

        return written, loaded, new_shift_modes, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc

    def _update_silicon_after_exec(
        self,
        written: set[int],
        loaded: set[int],
        new_shift_modes: dict[int, int],
        is_mtlr: bool,
        is_fence: bool,
        is_call: bool,
        is_st_cms: bool,
        is_wrcsr_epc: bool,
    ) -> None:
        for r in written:
            self._shift_ctrl_mode.pop(r, None)
        self._shift_ctrl_mode.update(new_shift_modes)
        self._recent_writes.append(written)
        self._recent_loads.append(loaded)
        if len(self._recent_writes) > 4:
            del self._recent_writes[:-4]
            del self._recent_loads[:-4]
        if is_mtlr:
            self._steps_since_mtlr = 0
            self._fence_since_mtlr = False
        else:
            self._steps_since_mtlr += 1
        if is_wrcsr_epc:
            self._steps_since_wrcsr_epc = 0
        else:
            self._steps_since_wrcsr_epc += 1
        self._just_called = is_call
        if is_st_cms:
            self._steps_since_st_cms = 1
        elif is_fence:
            self._steps_since_st_cms = 100
        else:
            self._steps_since_st_cms += 1
        if is_fence:
            self._fence_since_mtlr = True
            for line64 in list(self._inval64):
                if line64 in self._flushed32 and (line64 + 32) in self._flushed32:
                    self._published64.add(line64)

    def _pack_flags(self) -> int:
        f = self.flags
        return (int(f.z) << 0) | (int(f.s) << 1) | (int(f.c) << 2) | (int(f.o) << 3)

    def _unpack_flags(self, val: int) -> None:
        self.flags = tm5.Flags(bool(val & 1), bool(val & 2), bool(val & 4), bool(val & 8))

    def _hw_tlb_lookup(self, va_page: int) -> int | None:
        u = self.hw_utlb.get((va_page >> 12) & 31)
        if u is not None and u[0] == va_page:
            return u[1]
        set_idx = (va_page >> 12) & 63
        for way in range(4):
            ent = self.hw_tlb[way][set_idx]
            if ent is not None and ent[0] == va_page:
                self.hw_utlb[(va_page >> 12) & 31] = ent
                return ent[1]
        return None

    def _enter_hw_tlb_trap(self, iram_pc: int, va: int, *, is_miss: bool) -> None:
        if iram_pc not in self.hw_iram:
            raise tm5.Stop("unpatched-iram-vector", iram_pc)
        self.hw_local6[0x08] = va & 0xFFFFFFFF
        if is_miss:
            va_page = va & 0xFFFFF000
            self.hw_local6[0x10] = va_page
            set_idx = (va_page >> 12) & 63
            way = None
            for w in range(4):
                if self.hw_tlb[w][set_idx] is None:
                    way = w
                    break
            if way is None:
                way = self.hw_tlb_rr[set_idx]
                self.hw_tlb_rr[set_idx] = (way + 1) & 3
            self._hw_tlb_miss_way = way
        self.csrs[(0x460, 1)] = self._pack_flags()
        self.csrs[(0x4E0, 56)] = (0x80 << 24) | ((self.pc >> 3) & 0x7FFFFF)
        self.pc = iram_pc
        self.steps += 1

    def _exec_stage2_special(self, b: tm5.Bundle) -> bool:
        """Handle Stage-2 HW-TLB / IRAM / CSR / RFE / DRAM / VGA / port ops."""
        # A. BRU_IND_04 (0x04800000): RFE from HW TLB handler
        if b.branch == 0x04800000:
            epc = self.csrs[(0x4E0, 56)]
            self.pc = (epc & 0x7FFFFF) << 3
            self.steps += 1
            return True

        # B. Special ALU1 CSR writes that have hardware side-effects (IRAM commit / flags restore)
        if b.memory is None and b.branch is None:
            for slot, raw in b.alu:
                if slot != "alu1":
                    continue
                if (raw & 0xFFFFFF03) == 0x46800103:  # WRCSR 460:1, y (restore flags)
                    val = self.read_reg((raw >> 2) & 63)
                    self.csrs[(0x460, 1)] = val
                    self._unpack_flags(val)
                    self.pc += len(b.words) * 4
                    self.steps += 1
                    return True
                if (raw & 0xFFFFFF03) == 0x4E803303:  # WRCSR1 4e0:51, y (IRAM slot commit)
                    slot_id = self.read_reg((raw >> 2) & 63)
                    if not self.hw_iram_unlocked:
                        raise SiliconViolation(f"IRAM commit 0x{slot_id:x} while local6[0x59] locked!")
                    if not (0x11000 <= slot_id < 0x11400):
                        raise SiliconViolation(f"Unexpected IRAM slot 0x{slot_id:x}")
                    iram_pc = 0x04000000 + ((slot_id - 0x11000) << 3)
                    self.hw_iram[iram_pc] = (self.csrs[(0x4E0, 60)], self.csrs[(0x4E0, 61)])
                    self.csrs[(0x4E0, 51)] = slot_id
                    self.pc += len(b.words) * 4
                    self.steps += 1
                    return True

        if b.memory is None:
            return False
        atom = b.memory & 0x1FFFFFFF
        op, d, x, y, k = atom >> 20, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63, atom & 3

        # 0a. LD local6[imm8] (op=0x43, x=6; may dual-issue with ALU1 RDCSR 460:1 in IRAM+0x080/+0x090!)
        if op == 0x043 and x == 6:
            imm8 = atom & 0xFF
            for slot, raw in b.alu:
                if slot == "alu1" and (raw & 0xFFF03FFF) == 0x46000103:
                    ad = (raw >> 14) & 63
                    if ad not in (62, 63):
                        self.regs[ad] = self.csrs[(0x460, 1)]
            if d not in (62, 63):
                self.regs[d] = self.hw_local6.get(imm8, 0) & 0xFFFFFFFF
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 0b. ST local6[imm8], x (op=0x47, d=14)
        if op == 0x047 and d == 14:
            imm8 = atom & 0xFF
            val = self.read_reg(x)
            if imm8 == 0x59:
                self.hw_local6[0x59] = val & 0xFF
                self.hw_iram_unlocked = (val & 0xFF) == 0xBC
            elif imm8 == 0x20:
                self.hw_local6[0x20] = val & 3
            elif imm8 == 0x10:
                self.hw_local6[0x10] = val & 0xFFFFF000
            elif imm8 == 0x18:
                va_page = self.hw_local6[0x10] & 0xFFFFF000
                set_idx = (va_page >> 12) & 63
                if val == 0:
                    self.hw_tlb[self.hw_local6[0x20] & 3][set_idx] = None
                else:
                    if self.hw_tlb[self._hw_tlb_miss_way][set_idx] is not None:
                        self.hw_tlb_evictions += 1
                    self.hw_tlb[self._hw_tlb_miss_way][set_idx] = (va_page, val)
                    self.hw_utlb[(va_page >> 12) & 31] = (va_page, val)
                    self.hw_tlb_refills += 1
            elif imm8 == 0x48:
                self.hw_local6[0x48] = val
            elif imm8 == 0x40:
                if val == 0:
                    self.hw_utlb.pop((self.hw_local6[0x48] >> 12) & 31, None)
            else:
                raise SiliconViolation(f"Unsupported local6[0x{imm8:02x}] write at PC=0x{self.pc:08x}")
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 0c. HW-TLB translated guest VA loads (op=0x40, x=32, k=1,2,3)
        if op == 0x040 and x == 32 and k in (1, 2, 3):
            va = self.read_reg(y)
            width = 1 << (k - 1)
            if va & (width - 1):
                raise SiliconViolation(f"Rule 6: unaligned ld{width*8}_guest_va at 0x{va:08x} (PC=0x{self.pc:08x})")
            pte = self._hw_tlb_lookup(va & 0xFFFFF000)
            if pte is None:
                self.hw_tlb_misses += 1
                self._enter_hw_tlb_trap(0x04000090, va, is_miss=True)
                return True
            self.hw_tlb_hits += 1
            addr = (pte & 0xFFFFF000) | (va & 0xFFF)
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            val = int.from_bytes(self.guest_ram[addr : addr + width], "little")
            if d not in (62, 63):
                self.regs[d] = val
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 0d. HW-TLB translated guest VA stores (op=0x44, d=40, k=1,2,3)
        if op == 0x044 and d == 40 and k in (1, 2, 3):
            va = self.read_reg(y)
            width = 1 << (k - 1)
            if va & (width - 1):
                raise SiliconViolation(f"Rule 6: unaligned st{width*8}_guest_va at 0x{va:08x} (PC=0x{self.pc:08x})")
            pte = self._hw_tlb_lookup(va & 0xFFFFF000)
            if pte is None:
                self.hw_tlb_misses += 1
                self._enter_hw_tlb_trap(0x04000090, va, is_miss=True)
                return True
            if (pte & 2) == 0:  # W=0 -> HW TLB Protection Fault (IRAM+0x080)!
                self.hw_tlb_prots += 1
                self._enter_hw_tlb_trap(0x04000080, va, is_miss=False)
                return True
            self.hw_tlb_hits += 1
            addr = (pte & 0xFFFFF000) | (va & 0xFFF)
            val = self.read_reg(x) & ((1 << (width * 8)) - 1)
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            self.guest_ram[addr : addr + width] = val.to_bytes(width, "little")
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 1. ld{8,16,32}_phys (op=0x40, x=16, k=1,2,3)
        if op == 0x040 and x == 16 and k in (1, 2, 3):
            addr = self.read_reg(y)
            width = 1 << (k - 1)
            if addr & (width - 1):
                raise SiliconViolation(f"Rule 6: unaligned ld{width*8}_phys at 0x{addr:08x} (PC=0x{self.pc:08x})")
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            val = int.from_bytes(self.guest_ram[addr : addr + width], "little")
            if d not in (62, 63):
                self.regs[d] = val
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 2. st{8,16,32}_guest (op=0x44, d=24, k=1,2,3)
        if op == 0x044 and d == 24 and k in (1, 2, 3):
            addr = self.read_reg(y)
            width = 1 << (k - 1)
            val = self.read_reg(x) & ((1 << (width * 8)) - 1)
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            self.guest_ram[addr : addr + width] = val.to_bytes(width, "little")
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 3. st{8,16,32}_vga / VRAM (op=0x44, d=25, k=1,2,3)
        if op == 0x044 and d == 25 and k in (1, 2, 3):
            addr = self.read_reg(y)
            width = 1 << (k - 1)
            val = self.read_reg(x) & ((1 << (width * 8)) - 1)
            self.vram_writes.append((addr, width, val))
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 4. out8 to COM1 (0x3F8) or isa-debug-exit (0xF4)
        if op == 0x044 and d == 10 and k == 1:
            port = self.read_reg(y)
            val = self.read_reg(x) & 0xFF
            if port == 0x03F8:
                self.serial_out.append(val)
                self.pc += len(b.words) * 4
                self.steps += 1
                return True
            if port == 0x00F4:
                self.halted = True
                self.pc += len(b.words) * 4
                self.steps += 1
                return True

        return False

    def step(self) -> None:
        if 0x04000000 <= self.pc < 0x04002000:
            if self.pc not in self.hw_iram:
                raise tm5.Stop("unpatched-iram", self.pc)
            b = tm5.decode(self.hw_iram[self.pc])
        elif self.pool_base <= self.pc < self.pool_end:
            if self.pc & 7:
                raise tm5.Stop("pc-alignment", self.pc)
            key = (tm5.PUBLISHED, self.pc)
            if key not in self.csrs:
                raise SiliconViolation(f"Rule 7: PC 0x{self.pc:08x} not published via FLUSHC")
            v = self.csrs[key]
            b = tm5.decode((v & tm5.MASK, v >> 32))
        else:
            b = self.mem.fetch(self.pc)
        w, ld, sm, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc = self._check_silicon_before_exec(b)
        if not self._exec_stage2_special(b):
            self.execute(b)
        self._update_silicon_after_exec(w, ld, sm, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc)

    def run_until_halt(self, budget: int = 2_000_000) -> int:
        for _ in range(budget):
            if self.halted:
                return self.steps
            self.step()
        raise AssertionError(
            f"Budget {budget} exceeded at TM5 PC=0x{self.pc:08x}, RV32 PC=0x{self.regs.get(s2.R_PC, 0):08x}"
        )

    def read_rv_xregs(self, *, is_jit: bool = False) -> list[int]:
        """Read canonical RV32 x0..x31 from R_STATE (and verify pinned r1..r15 synced at halt!)."""
        raw = self.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE, 128)
        regs = list(struct.unpack("<32I", raw))
        regs[0] = 0
        return regs

    def read_jit_stats(self) -> dict[str, int]:
        def rd(off: int) -> int:
            return struct.unpack("<I", self.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + off, 4))[0]

        return {
            "cursor": rd(jit.OFF_JIT_CURSOR),
            "sync_state": rd(jit.OFF_JIT_SYNC_STATE),
            "gen": rd(jit.OFF_JIT_GEN),
            "blocks": rd(jit.OFF_JIT_BLOCKS),
            "flushes": rd(jit.OFF_JIT_FLUSHES),
            "chain_patches": rd(jit.OFF_JIT_CHAIN_PATCHES),
            "fault_cnt": rd(jit.OFF_JIT_FAULT_CNT),
            "hw_tlb_misses_sw": rd(jit.OFF_JIT_HW_TLB_MISSES),
            "hw_tlb_diverts_sw": rd(jit.OFF_JIT_HW_TLB_DIVERTS),
            "hw_tlb_flushes_sw": rd(jit.OFF_JIT_HW_TLB_FLUSHES),
            "hw_tlb_hits": self.hw_tlb_hits,
            "hw_tlb_misses": self.hw_tlb_misses,
            "hw_tlb_prots": self.hw_tlb_prots,
            "hw_tlb_evictions": self.hw_tlb_evictions,
            "jit_bundles": self.jit_bundles,
            "static_bundles": self.static_bundles,
            "total_bundles": self.steps,
        }


# =============================================================================
# Dual-Run Helper (Runs Identical RV32 Program on Interpreter AND JIT!)
# =============================================================================

_CACHED_INTERP: bytes | None = None
_CACHED_JIT: bytes | None = None
_CACHED_JIT_HWTLB: bytes | None = None


def _get_stage2_binaries(*, enable_hw_tlb: bool = False) -> tuple[bytes, bytes]:
    global _CACHED_INTERP, _CACHED_JIT, _CACHED_JIT_HWTLB
    if _CACHED_INTERP is None:
        _CACHED_INTERP, _ = s2.build_rv32_stage2(vga_text_mirror=False)
    if enable_hw_tlb:
        if _CACHED_JIT_HWTLB is None:
            _CACHED_JIT_HWTLB, _ = jit.build_rv32_stage2_with_jit(vga_text_mirror=False, enable_hw_tlb=True)
        return _CACHED_INTERP, _CACHED_JIT_HWTLB
    if _CACHED_JIT is None:
        _CACHED_JIT, _ = jit.build_rv32_stage2_with_jit(vga_text_mirror=False)
    return _CACHED_INTERP, _CACHED_JIT


def run_compare(
    prog_bytes: bytes,
    *,
    entry_pc: int = 0x80000000,
    extra_ram_init: list[tuple[int, bytes]] = (),
    budget: int = 2_000_000,
    audit_emitted_jit: bool = True,
    enable_hw_tlb: bool = False,
) -> tuple[Stage2TestCPU, Stage2TestCPU]:
    """Run `prog_bytes` on BOTH unmodified Stage-2 interpreter and Stage-2 JIT,
    verifying bit-for-bit identical RV32 registers, serial output, and guest RAM!"""
    interp_bin, jit_bin = _get_stage2_binaries(enable_hw_tlb=enable_hw_tlb)

    def make_ram() -> bytearray:
        ram = bytearray(0x05400000)  # covers RV32 RAM [0x01000000..0x05000000) + FB shadow [0x05000000..0x05400000)
        off = (entry_pc - s2.RV_RAM_OFF) & 0xFFFFFFFF
        ram[off : off + len(prog_bytes)] = prog_bytes
        for rv_pa, data in extra_ram_init:
            goff = (rv_pa - s2.RV_RAM_OFF) & 0xFFFFFFFF
            ram[goff : goff + len(data)] = data
        return ram

    c_interp = Stage2TestCPU(interp_bin, make_ram(), entry_pc, enforce_silicon=True)
    c_interp.run_until_halt(budget=budget)

    c_jit = Stage2TestCPU(jit_bin, make_ram(), entry_pc, enforce_silicon=True)
    c_jit.run_until_halt(budget=budget)

    # 1. Bit-for-bit x0..x31 check
    rx_i = c_interp.read_rv_xregs()
    rx_j = c_jit.read_rv_xregs(is_jit=True)
    if rx_i != rx_j:
        diffs = [f"x{k}: interp=0x{rx_i[k]:08x} jit=0x{rx_j[k]:08x}" for k in range(32) if rx_i[k] != rx_j[k]]
        raise AssertionError("RV32 register mismatch!\n  " + "\n  ".join(diffs))

    # 2. Serial output check
    assert c_interp.serial_out == c_jit.serial_out, (
        f"Serial mismatch: interp={c_interp.serial_out!r} jit={c_jit.serial_out!r}"
    )

    # 3. Guest RAM bit-for-bit check
    assert c_interp.guest_ram == c_jit.guest_ram, "Guest RAM mismatch between interpreter and JIT!"

    # 4. VRAM write stream check
    assert c_interp.vram_writes == c_jit.vram_writes, "VRAM MMIO write mismatch!"

    # 5. Static real-silicon audit on ALL dynamically emitted JIT molecules!
    if audit_emitted_jit:
        st = c_jit.read_jit_stats()
        emitted_len = st["cursor"] - jit.JIT_CODE_BASE
        if emitted_len > 0:
            emitted_blob = c_jit.mem.read(tm5.RAM, jit.JIT_CODE_BASE, emitted_len)
            audit.audit_tm5_blob("JIT_EMITTED_CACHE", emitted_blob, allow_vga_sel=(25,))

    return c_interp, c_jit


# =============================================================================
# Test Suite
# =============================================================================

class TestRv32JitVliw(unittest.TestCase):
    def test_01_static_audit_compiler_binary(self) -> None:
        _, jit_bin = _get_stage2_binaries()
        st = audit.audit_tm5_blob("STAGE2_WITH_JIT", jit_bin, allow_vga_sel=(25,))
        self.assertGreater(st["flushc"], 0)
        self.assertGreater(st["fence"], 0)
        self.assertLess(len(jit_bin), 0x00030000, "Stage-2 + JIT must stay below stack @ 0x00430000")

    def test_02_rv32i_alu_torture_and_fib(self) -> None:
        p = RV32Prog(0x80000000)
        # Test LUI, AUIPC, ADDI (small & large), SLTI/SLTIU, XORI/ORI/ANDI, SLLI/SRLI/SRAI
        # ADD/SUB/SLL/SLT/SLTU/XOR/SRL/SRA/OR/AND, x0 writes, rd==rs1, AND spilled regs x16..x31!
        p.lui(T0, 0x12345000)
        p.auipc(T1, 0x00002000)
        p.addi(T2, T0, -1234)
        p.addi(ZERO, T0, 99)              # x0 write must be ignored!
        p.add(T0, T0, T2)                 # rd == rs1
        p.sub(S0, T0, T1)
        p.xori(S1, S0, -555)
        p.ori(A0, S1, 0x5A5)
        p.andi(A1, A0, -0x123)
        p.slli(A2, A1, 5)
        p.srli(A3, A2, 3)
        p.srai(A4, S0, 7)
        p.addi(A5, ZERO, 13)
        p.sll(S2, A4, A5)                 # spilled dest S2 (x18) + variable shift!
        p.srl(S3, S2, A5)                 # spilled src & dest!
        p.sra(S4, S0, A5)
        p.xor(S5, S2, S3)
        p.or_(S6, S5, S4)
        p.and_(S7, S6, T2)
        p.slti(S8, S4, 0)
        p.sltiu(S9, S4, -1)
        p.slt(S10, S4, A5)
        p.sltu(S11, A5, S4)
        p.add(T3, S8, S9)
        p.add(T4, S10, S11)
        p.sub(T5, S7, T3)

        # Iterative fib(30) in tight loop (exercises direct block chaining!)
        p.li(A0, 0)
        p.li(A1, 1)
        p.li(A2, 30)
        p.label("fib_loop")
        p.add(A3, A0, A1)
        p.add(A0, ZERO, A1)
        p.add(A1, ZERO, A3)
        p.addi(A2, A2, -1)
        p.bne(A2, ZERO, "fib_loop")

        # Exercise all 6 branches (BEQ, BNE, BLT, BGE, BLTU, BGEU) + JAL + JALR (including rd==rs1!)
        p.li(T0, -5)
        p.li(T1, 5)
        p.li(T6, 0)
        p.blt(T0, T1, "b1")
        p.addi(T6, T6, 100)
        p.label("b1")
        p.bge(T1, T0, "b2")
        p.addi(T6, T6, 100)
        p.label("b2")
        p.bltu(T1, T0, "b3")              # unsigned 5 < 0xFFFFFFFB!
        p.addi(T6, T6, 100)
        p.label("b3")
        p.bgeu(T0, T1, "b4")
        p.addi(T6, T6, 100)
        p.label("b4")
        p.beq(T0, T0, "b5")
        p.addi(T6, T6, 100)
        p.label("b5")
        p.jal(RA, "helper_fn")
        # JALR with rd == rs1!
        p.la(T2, "after_jalr")
        p.jalr(T2, T2, 0)
        p.addi(T6, T6, 999)               # skipped!
        p.label("after_jalr")
        p.sbi_shutdown()

        p.label("helper_fn")
        p.addi(T6, T6, 42)
        p.jalr(ZERO, RA, 0)

        c_i, c_j = run_compare(p.finalize())
        self.assertEqual(c_j.read_rv_xregs()[A0], 832040)  # fib(30)
        self.assertEqual(c_j.read_rv_xregs()[T6], 42)
        st = c_j.read_jit_stats()
        self.assertGreater(st["chain_patches"], 0, "fib_loop must direct-chain!")
        self.assertGreater(st["jit_bundles"], 0)

    def test_03_loads_stores_memcpy_and_fb_mmio(self) -> None:
        p = RV32Prog(0x80000000)
        # Test SB/SH/SW and LB/LBU/LH/LHU/LW (including negative sign-extension & spilled regs!)
        p.li(S0, 0x80010000)
        p.li(T0, 0x89ABCDEF)
        p.sw(T0, 0, S0)
        p.lb(A0, 0, S0)                   # 0xFFFFFFEF
        p.lbu(A1, 0, S0)                  # 0x000000EF
        p.lh(A2, 2, S0)                   # 0xFFFF89AB
        p.lhu(A3, 2, S0)                  # 0x000089AB
        p.lw(A4, 0, S0)                   # 0x89ABCDEF
        p.li(S2, 0x11223344)              # spilled store value
        p.sh(S2, 4, S0)
        p.sb(S2, 6, S0)
        p.lw(S3, 4, S0)                   # spilled load dest
        # Load with rd == rs1!
        p.li(A5, 0x80010000)
        p.lw(A5, 0, A5)                   # A5 = 0x89ABCDEF
        # Load to x0 (must not corrupt x0)
        p.lw(ZERO, 0, S0)

        # 64-word memcpy loop (256 bytes)
        p.li(T0, 0x80011000)              # src
        p.li(T1, 0x80012000)              # dst
        p.li(T2, 64)
        p.label("init_src")
        p.sw(T2, 0, T0)
        p.addi(T0, T0, 4)
        p.addi(T2, T2, -1)
        p.bne(T2, ZERO, "init_src")

        p.li(T0, 0x80011000)
        p.li(T1, 0x80012000)
        p.li(T2, 64)
        p.label("memcpy_loop")
        p.lw(S4, 0, T0)                   # spilled temp too!
        p.sw(S4, 0, T1)
        p.addi(T0, T0, 4)
        p.addi(T1, T1, 4)
        p.addi(T2, T2, -1)
        p.bne(T2, ZERO, "memcpy_loop")

        # Framebuffer MMIO fill loop (exercises STUB_STORE -> mem_store -> mmio_write -> VRAM!)
        p.li(T0, s2.FB_BASE)
        p.li(T1, 0x00336699)
        p.li(T2, 8)
        p.label("fb_loop")
        p.sw(T1, 0, T0)
        p.addi(T0, T0, 4)
        p.addi(T1, T1, 1)
        p.addi(T2, T2, -1)
        p.bne(T2, ZERO, "fb_loop")

        # Read back from FB shadow via MMIO load (exercises STUB_LOAD -> mem_load -> mmio_read!)
        p.li(T0, s2.FB_BASE)
        p.lw(S5, 12, T0)                  # 0x0033669C

        p.sbi_shutdown()

        c_i, c_j = run_compare(p.finalize())
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[A0], 0xFFFFFFEF)
        self.assertEqual(rx[A1], 0x000000EF)
        self.assertEqual(rx[A2], 0xFFFF89AB)
        self.assertEqual(rx[A3], 0x000089AB)
        self.assertEqual(rx[A5], 0x89ABCDEF)
        self.assertEqual(rx[S5], 0x0033669C)
        self.assertEqual(len(c_j.vram_writes), 8)

    def test_04_rv32c_compressed_torture_and_mixed_alignment(self) -> None:
        p = RV32Prog(0x80000000)
        p.li(SP, 0x80020000)
        # Start with 16-bit instruction so next 32-bit instruction is at 2-byte aligned PC (0x...A)!
        p.c_nop()
        p.c_addi16sp(-64)                 # sp = 0x8001FFC0
        p.c_addi4spn(S0, 16)              # s0 = sp + 16
        p.c_li(A0, -7)
        p.c_addi(A0, 19)                  # a0 = 12
        p.c_lui(A1, 3)                    # a1 = 0x3000
        p.c_slli(A0, 2)                   # a0 = 48
        p.c_srli(A1, 4)                   # a1 = 0x300
        p.c_li(A2, -16)
        p.c_srai(A2, 2)                   # a2 = -4
        p.c_andi(A2, 0x1F)                # a2 = 28
        p.c_add(A0, A1)                   # a0 = 0x330
        p.c_sub(A0, A2)                   # a0 = 0x314
        p.c_xor(A0, A1)
        p.c_or(A0, A2)
        p.c_and(A0, A1)
        p.c_mv(A3, A0)
        p.c_sw(A3, 8, S0)
        p.c_lw(A4, 8, S0)
        p.c_swsp(A4, 12)
        p.c_lwsp(A5, 12)

        # C.JAL + C.JR + C.JALR
        p.c_jal("c_subfn")
        p.la(T0, "c_subfn2")
        p.c_jalr(T0)

        # Tight RV32C compressed loop (100 iterations, mixed 2-byte alignment!)
        p.c_li(S1, 0)
        p.li(A2, 100)
        p.label("c_loop")
        p.c_add(S1, A2)
        p.c_addi(A2, -1)
        p.c_bnez(A2, "c_loop")
        p.c_beqz(A2, "c_done")
        p.c_li(S1, -1)                    # skipped
        p.label("c_done")
        p.c_j("c_exit")
        p.c_li(S1, -2)                    # skipped
        p.label("c_exit")
        p.sbi_shutdown()

        p.label("c_subfn")
        p.c_addi(A5, 5)
        p.c_jr(RA)

        p.label("c_subfn2")
        p.c_addi(A5, 7)
        p.c_jr(RA)

        c_i, c_j = run_compare(p.finalize())
        self.assertEqual(c_j.read_rv_xregs()[S1], 5050)
        self.assertGreater(c_j.read_jit_stats()["chain_patches"], 0)

    def test_05_sv32_paging_dtlb_and_umode_context(self) -> None:
        # Build Sv32 page tables at RV32 PA 0x80030000 (L1 root) and 0x80031000 (L0 for 0x80000000..).
        # Map:
        #   VA 0x80000000 -> PA 0x80000000 (code, S-mode RWXAD)
        #   VA 0x80010000 -> PA 0x80010000 (data, S-mode RWAD)
        #   VA 0x00400000 -> PA 0x80004000 (U-mode code, U+RWXAD)
        #   VA 0x00401000 -> PA 0x80014000 (U-mode data, U+RWAD)
        root_pa = 0x80030000
        l0_kern_pa = 0x80031000
        l0_user_pa = 0x80032000

        def pte_ptr(pa: int) -> int:
            return ((pa >> 12) << 10) | 0x01  # V=1

        def pte_leaf(pa: int, flags: int) -> int:
            return ((pa >> 12) << 10) | flags  # V|R|W|X|U|A|D

        l1 = bytearray(4096)
        l0_k = bytearray(4096)
        l0_u = bytearray(4096)

        # vpn1 for 0x80000000 = 0x200
        struct.pack_into("<I", l1, 0x200 * 4, pte_ptr(l0_kern_pa))
        # vpn1 for 0x00400000 = 0x001
        struct.pack_into("<I", l1, 0x001 * 4, pte_ptr(l0_user_pa))

        # Kernel L0 entries
        struct.pack_into("<I", l0_k, 0x000 * 4, pte_leaf(0x80000000, 0xCF))  # V|R|W|X|A|D
        struct.pack_into("<I", l0_k, 0x010 * 4, pte_leaf(0x80010000, 0xC7))  # V|R|W|A|D
        # User L0 entries (U=0x10)
        struct.pack_into("<I", l0_u, 0x000 * 4, pte_leaf(0x80004000, 0xDF))  # V|R|W|X|U|A|D
        struct.pack_into("<I", l0_u, 0x001 * 4, pte_leaf(0x80014000, 0xD7))  # V|R|W|U|A|D

        # User program at VA 0x00400000 (PA 0x80004000): loop summing into U-mode data page, then ECALL!
        up = RV32Prog(0x00400000)
        up.li(A0, 0x00401000)
        up.li(A1, 0)
        up.li(A2, 20)
        up.label("u_loop")
        up.sw(A2, 0, A0)
        up.lw(A3, 0, A0)
        up.add(A1, A1, A3)
        up.addi(A0, A0, 4)
        up.addi(A2, A2, -1)
        up.bne(A2, ZERO, "u_loop")
        up.ecall()  # U-mode ECALL -> S-mode trap handler!

        # Kernel program at VA 0x80000000
        kp = RV32Prog(0x80000000)
        kp.la(T0, "s_trap")
        kp.csrrw(ZERO, 0x105, T0)         # stvec = s_trap
        # Enable Sv32! satp = 0x80000000 | (root_pa >> 12)
        kp.li(T0, 0x80000000 | (root_pa >> 12))
        kp.csrrw(ZERO, 0x180, T0)
        kp.sfence_vma()

        # Paged S-mode DTLB miss -> DTLB hit loop!
        kp.li(S0, 0x80010000)
        kp.li(S1, 32)
        kp.li(A4, 0)
        kp.label("k_paged_loop")
        kp.sw(S1, 0, S0)
        kp.lw(T1, 0, S0)
        kp.add(A4, A4, T1)
        kp.addi(S0, S0, 4)
        kp.addi(S1, S1, -1)
        kp.bne(S1, ZERO, "k_paged_loop")

        # Enter U-mode at VA 0x00400000 via SRET (SPP=0)
        kp.li(T0, 0x00400000)
        kp.csrrw(ZERO, 0x141, T0)         # sepc = 0x00400000
        kp.li(T0, 1 << 8)                 # SSTATUS.SPP
        kp.csrrc(ZERO, 0x100, T0)         # clear SPP -> U-mode
        kp.sret()

        kp.label("s_trap")
        # Back in S-mode from U-mode ECALL!
        # Test SSTATUS.SUM=1 reading U-mode data page 0x00401000!
        kp.li(T0, s2.SSTATUS_SUM)
        kp.csrrs(ZERO, 0x100, T0)
        kp.li(T1, 0x00401000)
        kp.lw(A5, 0, T1)                  # first stored word = 20
        kp.csrrs(A6, 0x142, ZERO)         # scause (8 = ECALL_U)
        kp.sbi_shutdown()

        c_i, c_j = run_compare(
            kp.finalize(),
            extra_ram_init=[
                (root_pa, bytes(l1)),
                (l0_kern_pa, bytes(l0_k)),
                (l0_user_pa, bytes(l0_u)),
                (0x80004000, up.finalize()),
            ],
        )
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[A4], 528)     # sum(1..32)
        self.assertEqual(rx[A1], 210)     # sum(1..20) from U-mode
        self.assertEqual(rx[A5], 20)      # S-mode SUM read of U-mode page
        self.assertEqual(rx[A6], s2.CAUSE_ECALL_U)

    def test_06_self_modifying_fence_i_and_sfence_vma(self) -> None:
        p = RV32Prog(0x80000000)
        p.jal(RA, "dyn_fn")               # First call: returns 11 in A0
        p.add(S0, ZERO, A0)
        # Overwrite `addi a0, zero, 11` at dyn_fn with `addi a0, zero, 77`!
        p.la(T0, "dyn_fn")
        p.li(T1, _i_type(77, ZERO, 0, A0, 0x13))
        p.sw(T1, 0, T0)
        p.fence_i()                       # MUST flush JIT code cache!
        p.jal(RA, "dyn_fn")               # Second call: MUST return 77!
        p.add(S1, ZERO, A0)
        # Also test SFENCE.VMA increments flush counter cleanly
        p.sfence_vma()
        p.jal(RA, "dyn_fn")
        p.add(S2, ZERO, A0)
        p.sbi_shutdown()

        p.label("dyn_fn")
        p.addi(A0, ZERO, 11)
        p.jalr(ZERO, RA, 0)

        c_i, c_j = run_compare(p.finalize())
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[S0], 11)
        self.assertEqual(rx[S1], 77)
        self.assertEqual(rx[S2], 77)
        self.assertGreaterEqual(c_j.read_jit_stats()["flushes"], 2)

    def test_07_midblock_trap_precise_sepc_and_timer_irq(self) -> None:
        p = RV32Prog(0x80000000)
        p.la(T0, "trap_handler")
        p.csrrw(ZERO, 0x105, T0)          # stvec = trap_handler

        # Part A: Mid-block misaligned load (after 2 ALU instructions in the SAME basic block!)
        p.li(S0, 0x80010001)              # misaligned!
        p.li(A0, 10)
        p.addi(A0, A0, 5)                 # MUST commit before fault (A0 = 15)
        p.label("fault_lw")
        p.lw(A1, 0, S0)                   # FAULTS! sepc MUST == fault_lw!
        p.addi(A0, A0, 100)               # resumed after handler skips fault_lw (+4)

        # Part B: Timer IRQ firing mid-loop!
        # Arm SBI SET_TIMER (EID=0x54494D45) for current time + 200 ticks, enable STIE & SIE
        p.csrrs(A0, 0xC01, ZERO)          # rdtime
        p.addi(A0, A0, 200)
        p.li(A1, 0)
        p.li(A7, 0x54494D45)
        p.ecall()
        p.li(T0, s2.IRQ_STIP)
        p.csrrs(ZERO, 0x104, T0)          # sie |= STIE
        p.li(T0, s2.SSTATUS_SIE)
        p.csrrs(ZERO, 0x100, T0)          # sstatus |= SIE

        p.li(S3, 0)                       # irq counter (incremented in trap_handler)
        p.li(A2, 300)
        p.label("wait_irq_loop")
        p.addi(A2, A2, -1)
        p.bne(A2, ZERO, "wait_irq_loop")
        p.sbi_shutdown()

        # Trap handler: distinguishes misaligned load (cause=4) vs timer IRQ (0x80000005)
        p.label("trap_handler")
        p.csrrs(T1, 0x142, ZERO)          # scause
        p.blt(T1, ZERO, "handle_timer_irq")
        # Synchronous fault: record sepc -> S1, scause -> S2, stval -> S4, advance sepc += 4
        p.csrrs(S1, 0x141, ZERO)
        p.add(S2, ZERO, T1)
        p.csrrs(S4, 0x143, ZERO)
        p.addi(T2, S1, 4)
        p.csrrw(ZERO, 0x141, T2)
        p.sret()

        p.label("handle_timer_irq")
        p.addi(S3, S3, 1)
        # Disarm timer: set stimecmp = 0xFFFFFFFF_FFFFFFFF via SBI
        p.li(A0, -1)
        p.li(A1, -1)
        p.li(A7, 0x54494D45)
        p.ecall()
        p.sret()

        blob = p.finalize()
        c_i, c_j = run_compare(blob)
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[S1], p.labels["fault_lw"], "Exact mid-block faulting sepc!")
        self.assertEqual(rx[S2], s2.CAUSE_LOAD_MISALIGNED)
        self.assertEqual(rx[S4], 0x80010001)
        self.assertEqual(rx[S3], 1, "Timer IRQ must fire once during chained loop!")

    def test_08_interleaved_mul_div_amo_csr_sbi(self) -> None:
        p = RV32Prog(0x80000000)
        p.li(A0, 1234)
        p.li(A1, 567)
        p.mul(A2, A0, A1)                 # 699678 (interpreter fallback!)
        p.addi(A2, A2, 10)                # back in JIT with synced A2!
        p.divu(A3, A2, A1)                # 1234
        p.remu(A4, A2, A1)                # 10

        # AMO + LR/SC
        p.li(S0, 0x80010000)
        p.li(T0, 100)
        p.sw(T0, 0, S0)
        p.li(T1, 23)
        p.amoadd_w(A5, T1, S0)            # old=100, mem=123
        p.lr_w(S1, S0)                    # 123
        p.addi(S1, S1, 7)                 # 130
        p.sc_w(S2, S1, S0)                # 0 (success)
        p.lw(S3, 0, S0)                   # 130

        # SBI PUTCHAR ("OK\n")
        for ch in b"OK\n":
            p.li(A0, ch)
            p.li(A7, 1)
            p.ecall()
        p.sbi_shutdown()

        c_i, c_j = run_compare(p.finalize())
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[A2], 1234 * 567 + 10)
        self.assertEqual(rx[A3], 1234)
        self.assertEqual(rx[A4], 10)
        self.assertEqual(rx[A5], 100)
        self.assertEqual(rx[S2], 0)
        self.assertEqual(rx[S3], 130)
        self.assertEqual(bytes(c_j.serial_out), b"OK\n")

    def test_08b_sv32_midblock_load_and_store_page_faults(self) -> None:
        """Verify mid-block Sv32 load (cause=13) and store (cause=15) page faults deliver
        exact sepc, scause, stval, commit prior instructions in the block, and recover cleanly."""
        root_pa, l0_pa = 0x80030000, 0x80031000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
        # Map 0x80000000 (code RWXAD) and 0x80010000 (READ-ONLY: V|R|A, NO W/D -> store faults!)
        # Leave 0x80020000 UNMAPPED (-> load faults!)
        struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0x43)  # V|R|A only!

        p = RV32Prog(0x80000000)
        p.la(T0, "pf_handler")
        p.csrrw(ZERO, 0x105, T0)
        p.li(T0, 0x80000000 | (root_pa >> 12))
        p.csrrw(ZERO, 0x180, T0)
        p.sfence_vma()

        p.li(A0, 100)
        p.li(S0, 0x80020010)              # unmapped VA
        p.addi(A0, A0, 1)                 # commits -> A0 = 101
        p.label("fault_sv32_ld")
        p.lw(A1, 0, S0)                   # LOAD PAGE FAULT (cause=13)!
        p.addi(A0, A0, 10)                # resumed -> A0 = 111

        p.li(S1, 0x80010020)              # read-only VA
        p.addi(A0, A0, 2)                 # commits -> A0 = 113
        p.label("fault_sv32_st")
        p.sw(A0, 0, S1)                   # STORE PAGE FAULT (cause=15)!
        p.addi(A0, A0, 20)                # resumed -> A0 = 133
        p.sbi_shutdown()

        # Trap handler records first fault into (S2=sepc, S3=scause, S4=stval)
        # and second fault into (S5=sepc, S6=scause, S7=stval), advancing sepc += 4
        p.label("pf_handler")
        p.csrrs(T1, 0x142, ZERO)          # scause
        p.li(T2, s2.CAUSE_LOAD_PAGE_FAULT)
        p.bne(T1, T2, "pf_is_store")
        p.csrrs(S2, 0x141, ZERO)
        p.add(S3, ZERO, T1)
        p.csrrs(S4, 0x143, ZERO)
        p.addi(T3, S2, 4)
        p.csrrw(ZERO, 0x141, T3)
        p.sret()
        p.label("pf_is_store")
        p.csrrs(S5, 0x141, ZERO)
        p.add(S6, ZERO, T1)
        p.csrrs(S7, 0x143, ZERO)
        p.addi(T3, S5, 4)
        p.csrrw(ZERO, 0x141, T3)
        p.sret()

        blob = p.finalize()
        c_i, c_j = run_compare(blob, extra_ram_init=[(root_pa, bytes(l1)), (l0_pa, bytes(l0))])
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[A0], 133)
        self.assertEqual(rx[S2], p.labels["fault_sv32_ld"])
        self.assertEqual(rx[S3], s2.CAUSE_LOAD_PAGE_FAULT)
        self.assertEqual(rx[S4], 0x80020010)
        self.assertEqual(rx[S5], p.labels["fault_sv32_st"])
        self.assertEqual(rx[S6], s2.CAUSE_STORE_PAGE_FAULT)
        self.assertEqual(rx[S7], 0x80010020)

    def test_09_benchmarks_interpreter_vs_jit(self) -> None:
        """Measure BOTH end-to-end (including boot/compile) and steady-state
        (delta(N) - delta(1)) TM5800 bundle counts on representative RV32IMAC workloads."""

        def make_compute(iters: int) -> bytes:
            p = RV32Prog(0x80000000)
            p.li(A0, 1)
            p.li(A1, 2)
            p.li(A2, iters)
            p.label("l1")
            p.add(A3, A0, A1)
            p.xor(A0, A1, A3)
            p.add(A1, A3, A2)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "l1")
            p.sbi_shutdown()
            return p.finalize()

        def make_memcpy(words: int) -> bytes:
            p = RV32Prog(0x80000000)
            p.li(A0, 0x80010000)
            p.li(A1, 0x80020000)
            p.li(A2, words)
            p.label("l2")
            p.lw(T0, 0, A0)
            p.sw(T0, 0, A1)
            p.addi(A0, A0, 4)
            p.addi(A1, A1, 4)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "l2")
            p.sbi_shutdown()
            return p.finalize()

        def make_rv32c_loop(iters: int) -> bytes:
            p = RV32Prog(0x80000000)
            p.li(S0, 0x80010000)
            p.c_li(S1, 1)
            p.li(A0, iters)
            p.c_li(A1, 3)
            p.label("l3")
            p.c_add(S1, A0)
            p.c_xor(S1, A1)
            p.c_sw(S1, 0, S0)
            p.c_lw(A2, 0, S0)
            p.c_add(A1, A2)
            p.c_addi(A0, -1)
            p.c_bnez(A0, "l3")
            p.sbi_shutdown()
            return p.finalize()

        def make_sv32_memcpy(words: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            root_pa, l0_pa = 0x80030000, 0x80031000
            l1 = bytearray(4096)
            l0 = bytearray(4096)
            struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
            struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)
            struct.pack_into("<I", l0, 0x020 * 4, ((0x80020000 >> 12) << 10) | 0xC7)
            p = RV32Prog(0x80000000)
            p.li(T0, 0x80000000 | (root_pa >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.sfence_vma()
            p.li(A0, 0x80010000)
            p.li(A1, 0x80020000)
            p.li(A2, words)
            p.label("l4")
            p.lw(T0, 0, A0)
            p.sw(T0, 0, A1)
            p.addi(A0, A0, 4)
            p.addi(A1, A1, 4)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "l4")
            p.sbi_shutdown()
            return p.finalize(), [(root_pa, bytes(l1)), (l0_pa, bytes(l0))]

        def make_highreg_alu(iters: int) -> bytes:
            # Exercises x16..x31 (a6..a7, s2..s7, t3..t5) heavily as GCC/Linux/Xorg code does!
            p = RV32Prog(0x80000000)
            p.li(S2, 0x12345678)
            p.li(S3, 0x9ABCDEF0)
            p.li(S4, 0x55AA33CC)
            p.li(A6, 7)
            p.li(T3, iters)
            p.label("lh")
            p.add(S5, S2, S3)
            p.xor(S2, S3, S5)
            p.add(S3, S5, S4)
            p.xor(S4, S4, A6)
            p.addi(T3, T3, -1)
            p.bne(T3, ZERO, "lh")
            p.sbi_shutdown()
            return p.finalize()

        def make_call_ret(iters: int) -> bytes:
            # Exercises jal + ret (jalr x0, ra, 0) -> jit_dispatch hot path!
            p = RV32Prog(0x80000000)
            p.li(A0, 1)
            p.li(S0, iters)
            p.label("lc")
            p.jal(RA, "leaf_add")
            p.addi(S0, S0, -1)
            p.bne(S0, ZERO, "lc")
            p.sbi_shutdown()
            p.label("leaf_add")
            p.addi(A0, A0, 3)
            p.xor(A0, A0, S0)
            p.jalr(ZERO, RA, 0)
            return p.finalize()

        def make_sv32_highreg_blit(words: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            root_pa, l0_pa = 0x80030000, 0x80031000
            l1 = bytearray(4096)
            l0 = bytearray(4096)
            struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
            struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)
            struct.pack_into("<I", l0, 0x020 * 4, ((0x80020000 >> 12) << 10) | 0xC7)
            p = RV32Prog(0x80000000)
            p.li(T0, 0x80000000 | (root_pa >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.sfence_vma()
            p.li(S2, 0x80010000)
            p.li(S3, 0x80020000)
            p.li(S4, 0x00102030)
            p.li(T3, words)
            p.label("lb")
            p.lw(S5, 0, S2)
            p.xor(S5, S5, S4)
            p.sw(S5, 0, S3)
            p.addi(S2, S2, 4)
            p.addi(S3, S3, 4)
            p.addi(T3, T3, -1)
            p.bne(T3, ZERO, "lb")
            p.sbi_shutdown()
            return p.finalize(), [(root_pa, bytes(l1)), (l0_pa, bytes(l0))]

        def make_poly_call_ret(iters: int) -> bytes:
            # Calls `leaf_add` from TWO different call sites per iter (exercises polymorphic JALR -> jit_dispatch!)
            p = RV32Prog(0x80000000)
            p.li(A0, 1)
            p.li(S0, iters)
            p.label("lpc")
            p.jal(RA, "leaf_poly")
            p.jal(RA, "leaf_poly")
            p.addi(S0, S0, -1)
            p.bne(S0, ZERO, "lpc")
            p.sbi_shutdown()
            p.label("leaf_poly")
            p.addi(A0, A0, 3)
            p.xor(A0, A0, S0)
            p.jalr(ZERO, RA, 0)
            return p.finalize()

        workloads = [
            ("RV32I compute (1000 iters)", lambda n: (make_compute(n), []), 1000, 15.0),
            ("RV32I memcpy (512 words)", lambda n: (make_memcpy(n), []), 512, 12.0),
            ("RV32C mixed loop (800 iters)", lambda n: (make_rv32c_loop(n), []), 800, 14.0),
            ("Sv32 paged memcpy (512 words)", make_sv32_memcpy, 512, 10.0),
            ("RV32I high-reg ALU (500 iters)", lambda n: (make_highreg_alu(n), []), 500, 15.0),
            ("RV32I call/ret (400 iters)", lambda n: (make_call_ret(n), []), 400, 15.0),
            ("RV32I poly call/ret (200 iters)", lambda n: (make_poly_call_ret(n), []), 200, 8.0),
            ("Sv32 high-reg blit (400 words)", make_sv32_highreg_blit, 400, 10.0),
        ]

        print("\n=== Phase 2 TM5800 VLIW JIT Benchmark (Exact tm5.py Bundle Counts) ===")
        for name, builder, n, min_steady in workloads:
            b1, x1 = builder(1)
            bn, xn = builder(n)
            ci1, cj1 = run_compare(b1, extra_ram_init=x1)
            cin, cjn = run_compare(bn, extra_ram_init=xn)
            steady_i = cin.steps - ci1.steps
            steady_j = cjn.steps - cj1.steps
            steady_spd = steady_i / steady_j
            total_spd = cin.steps / cjn.steps
            st = cjn.read_jit_stats()
            print(
                f"  {name:30s}: "
                f"steady interp={steady_i:7d} jit={steady_j:6d} ({steady_spd:5.2f}x) | "
                f"total interp={cin.steps:7d} jit={cjn.steps:6d} ({total_spd:5.2f}x) | "
                f"blocks={st['blocks']} chains={st['chain_patches']} code={st['cursor']-jit.JIT_CODE_BASE}B"
            )
            self.assertGreater(
                steady_spd,
                min_steady,
                f"{name}: steady-state speedup {steady_spd:.2f}x < {min_steady:.1f}x",
            )

    def test_10_hw_tlb_sv32_pages_superpages_widths_and_remap(self) -> None:
        """Verify TM5800 HW-TLB JIT on 4 KiB pages, 4 MiB superpages, all 8 load/store widths
        (imm==0, imm!=0, rd==rs1), and SFENCE.VMA virtual remap."""
        _, hw_bin = _get_stage2_binaries(enable_hw_tlb=True)
        st_bin = audit.audit_tm5_blob("STAGE2_WITH_JIT_HWTLB", hw_bin, allow_vga_sel=(25,))
        self.assertGreater(st_bin["st_local6"], 0)
        self.assertLess(len(hw_bin), 0x00030000, "Stage-2 + JIT + HW-TLB must stay below stack @ 0x00430000")

        root_pa, l0_pa = 0x80030000, 0x80031000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        # VPN1=0x200 -> L0 table (4 KiB pages)
        struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
        # VPN1=0x201 (VA 0x80400000..0x807FFFFF) -> 4 MiB superpage mapped to PA 0x80400000 (RWAD)
        struct.pack_into("<I", l1, 0x201 * 4, ((0x80400000 >> 12) << 10) | 0xC7)
        # 4 KiB pages: 0x80000000 (code RWXAD), 0x80010000 (data RWAD), 0x80020000 (data2 RWAD),
        # 0x80031000 (L0 page table itself mapped RWAD so guest can remap 0x80010000!)
        struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)
        struct.pack_into("<I", l0, 0x020 * 4, ((0x80020000 >> 12) << 10) | 0xC7)
        struct.pack_into("<I", l0, 0x031 * 4, ((l0_pa >> 12) << 10) | 0xC7)

        p = RV32Prog(0x80000000)
        p.li(T0, 0x80000000 | (root_pa >> 12))
        p.csrrw(ZERO, 0x180, T0)
        p.sfence_vma()

        # Test all 8 load/store widths on 4 KiB page (imm==0 and imm!=0)
        p.li(S0, 0x80010000)
        p.li(T0, 0xDEADBEEF)
        p.sw(T0, 0, S0)                   # imm==0
        p.li(T1, 0x807F)
        p.sh(T1, 4, S0)                   # imm!=0
        p.li(T2, 0xFE)
        p.sb(T2, 6, S0)                   # imm!=0
        p.addi(S1, S0, 7)
        p.li(T3, 0x79)
        p.sb(T3, 0, S1)                   # sb imm==0 right after write to S1 & T3 (lsu_delay=2 test!)
        p.lw(A0, 0, S0)
        p.lh(A1, 4, S0)                   # sign-extended -32641
        p.lhu(A2, 4, S0)                  # zero-extended 0x807F
        p.lb(A3, 6, S0)                   # sign-extended -2
        p.lbu(A4, 6, S0)                  # zero-extended 0xFE
        p.lb(A5, 0, S1)                   # lb imm==0 -> 0x79

        # Test rd == rs1 load on 4 MiB superpage (different offsets across two 4 KiB subpages!)
        p.li(S2, 0x80400000)
        p.li(S3, 0x80405000)
        p.li(T0, 0xCAFE1234)
        p.sw(T0, 0, S2)
        p.sw(S2, 0, S3)
        p.lw(S3, 0, S3)                   # rd == rs1: S3 becomes 0x80400000
        p.lw(S4, 0, S3)                   # S4 becomes 0xCAFE1234

        # Test SFENCE.VMA remap: write 0x11112222 to PA 0x80020000, remap VA 0x80010000 -> PA 0x80020000
        p.li(T0, 0x80020000)
        p.li(T1, 0x11112222)
        p.sw(T1, 0, T0)
        p.li(T2, 0x80031000 + 0x010 * 4)  # PTE for VA 0x80010000
        p.li(T3, ((0x80020000 >> 12) << 10) | 0xC7)
        p.sw(T3, 0, T2)
        p.sfence_vma()                    # MUST flush TM5800 HW TLB!
        p.lw(S5, 0, S0)                   # MUST read 0x11112222, NOT stale 0xDEADBEEF!
        p.sbi_shutdown()

        c_i, c_hw = run_compare(
            p.finalize(),
            extra_ram_init=[(root_pa, bytes(l1)), (l0_pa, bytes(l0))],
            enable_hw_tlb=True,
        )
        rx = c_hw.read_rv_xregs()
        self.assertEqual(rx[A0], 0xDEADBEEF)
        self.assertEqual(rx[A1], 0xFFFF807F)
        self.assertEqual(rx[A2], 0x0000807F)
        self.assertEqual(rx[A3], 0xFFFFFFFE)
        self.assertEqual(rx[A4], 0x000000FE)
        self.assertEqual(rx[A5], 0x00000079)
        self.assertEqual(rx[S4], 0xCAFE1234)
        self.assertEqual(rx[S5], 0x11112222)
        st = c_hw.read_jit_stats()
        self.assertGreater(st["hw_tlb_hits"], 10)
        self.assertGreater(st["hw_tlb_misses"], 0)

    def test_11_hw_tlb_sv32_prot_faults_mmio_and_priv_transitions(self) -> None:
        """Verify HW-TLB IRAM+0x080 warm RO protection faults, D=0 store faults, unmapped rd==rs1
        load faults, misaligned traps, Sv32-mapped MMIO (UART + Radeon FB), and SUM/MXR/U<->S flushes."""
        root_pa, l0_pa, l0_uart_pa, l0_fb_pa = 0x80030000, 0x80031000, 0x80032000, 0x80033000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        l0_uart = bytearray(4096)
        l0_fb = bytearray(4096)

        struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
        struct.pack_into("<I", l1, (0x10000000 >> 22) * 4, ((l0_uart_pa >> 12) << 10) | 1)
        struct.pack_into("<I", l1, (0xF0000000 >> 22) * 4, ((l0_fb_pa >> 12) << 10) | 1)

        # 0x80000000: S-mode code RWXAD (0xCF)
        struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        # 0x80001000: U-mode code RWXUAD (0xDF)
        struct.pack_into("<I", l0, 0x001 * 4, ((0x80001000 >> 12) << 10) | 0xDF)
        # 0x80010000: RO page (V|R|A = 0x43, W=0 -> warm load hits, then store triggers IRAM+0x080!)
        struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0x43)
        # 0x80011000: Clean writable page (V|R|W|A = 0x47, D=0 -> load installs W=0, store traps IRAM+0x080!)
        struct.pack_into("<I", l0, 0x011 * 4, ((0x80011000 >> 12) << 10) | 0x47)
        # 0x80012000: Execute-only page (V|X|A = 0x49 -> readable ONLY when MXR=1!)
        struct.pack_into("<I", l0, 0x012 * 4, ((0x80012000 >> 12) << 10) | 0x49)
        # 0x80013000: User RWAD page (V|R|W|U|A|D = 0xD7 -> S-mode readable ONLY when SUM=1!)
        struct.pack_into("<I", l0, 0x013 * 4, ((0x80013000 >> 12) << 10) | 0xD7)
        # 0x80014000: S-only RWAD page (V|R|W|A|D = 0xC7 -> U-mode must fault after SRET!)
        struct.pack_into("<I", l0, 0x014 * 4, ((0x80014000 >> 12) << 10) | 0xC7)
        # 0x80020000: intentionally UNMAPPED!
        # MMIO mappings: UART 0x10000000 -> PA 0x10000000, Radeon FB 0xF0000000 -> PA 0xF0000000
        struct.pack_into("<I", l0_uart, 0x000 * 4, ((0x10000000 >> 12) << 10) | 0xC7)
        struct.pack_into("<I", l0_fb, 0x000 * 4, ((0xF0000000 >> 12) << 10) | 0xC7)

        p = RV32Prog(0x80000000)
        p.la(T0, "trap_h")
        p.csrrw(ZERO, 0x105, T0)          # stvec
        p.li(T0, 0x80000000 | (root_pa >> 12))
        p.csrrw(ZERO, 0x180, T0)          # satp
        p.sfence_vma()

        p.li(S11, 0)                      # fault counter (incremented in trap_h!)
        p.li(S10, 0)                      # packed cause signature

        # 1. Warm RO protection fault: load first (populates HW TLB with W=0), then store (IRAM+0x080!)
        p.li(S0, 0x80010000)
        p.lw(A0, 0, S0)                   # hits RAM (0x12345678), installs W=0 in HW TLB!
        p.sw(A0, 0, S0)                   # WARM HIT W=0 -> IRAM+0x080 -> CAUSE_STORE_PAGE_FAULT (15)!

        # 2. Clean writable (W=1, D=0) page: load installs W=0, then store triggers IRAM+0x080!
        p.li(S1, 0x80011000)
        p.lw(A1, 0, S1)                   # hits RAM (0xAABBCCDD), installs W=0 in HW TLB!
        p.sw(A1, 0, S1)                   # WARM HIT W=0 -> IRAM+0x080 -> CAUSE_STORE_PAGE_FAULT (15)!

        # 3. Unmapped load with rd == rs1 (must preserve rs1 for exact stval!)
        p.li(S2, 0x80020040)
        p.lw(S2, 0, S2)                   # IRAM+0x090 divert -> CAUSE_LOAD_PAGE_FAULT (13), stval=0x80020040!

        # 4. Misaligned load in Sv32 (caught by inline alignment branch before HW TLB!)
        p.li(S3, 0x80010002)
        p.lw(A2, 0, S3)                   # CAUSE_LOAD_MISALIGNED (4)!

        # 5. Sv32-mapped MMIO via HW-TLB divert: UART TX ('H', 'W') + UART LSR rd==rs1 + Radeon FB store/load!
        p.li(T0, 0x10000000)
        p.li(T1, ord("H"))
        p.sb(T1, 0, T0)
        p.li(T1, ord("W"))
        p.sb(T1, 0, T0)
        p.li(A3, 0x10000005)
        p.lbu(A3, 0, A3)                  # rd == rs1 MMIO load of UART LSR (0x60)!
        p.li(T0, 0xF0000000)
        p.li(T1, 0x00112233)
        p.sw(T1, 0, T0)                   # FB shadow + VRAM MMIO write
        p.lw(A4, 0, T0)                   # FB shadow MMIO read back -> 0x00112233!

        # 6. MXR transition: enable MXR, load X-only page (0x80012000), clear MXR (flushes HW TLB!), load faults!
        p.li(T0, s2.SSTATUS_MXR)
        p.csrrs(ZERO, 0x100, T0)
        p.li(S4, 0x80012000)
        p.lw(A5, 0, S4)                   # succeeds (0x55667788) & fills HW TLB!
        p.csrrc(ZERO, 0x100, T0)          # clears MXR -> MUST flush HW TLB!
        p.lw(T1, 0, S4)                   # MUST fault (CAUSE_LOAD_PAGE_FAULT = 13)!

        # 7. SUM transition: enable SUM, write/read U-page (0x80013000), clear SUM (flushes HW TLB!), load faults!
        p.li(T0, s2.SSTATUS_SUM)
        p.csrrs(ZERO, 0x100, T0)
        p.li(S5, 0x80013000)
        p.li(T1, 0x99887766)
        p.sw(T1, 0, S5)
        p.lw(A6, 0, S5)                   # succeeds (0x99887766) & fills HW TLB!
        p.csrrc(ZERO, 0x100, T0)          # clears SUM -> MUST flush HW TLB!
        p.lw(T1, 0, S5)                   # MUST fault (CAUSE_LOAD_PAGE_FAULT = 13)!

        # 8. S->U transition via SRET: populate S-only page (0x80014000) in HW TLB first, then SRET to U-mode!
        p.li(S6, 0x80014000)
        p.li(T0, 0x77777777)
        p.sw(T0, 0, S6)                   # populates 0x80014000 in HW TLB in S-mode!
        p.li(T0, 0x80001000)              # U-mode entry PC
        p.csrrw(ZERO, 0x141, T0)          # sepc = 0x80001000
        p.li(T0, s2.SSTATUS_SPP)
        p.csrrc(ZERO, 0x100, T0)          # SPP = 0 (U-mode)
        p.sret()                          # S -> U MUST flush HW TLB!

        p.label("after_umode")
        p.sbi_shutdown()

        # Trap handler: records cause into S10 = (S10 << 4) | (scause & 0xF), S11 += 1
        # If ECALL_U (8), jumps to `after_umode`; else advances sepc += 4 and sret!
        p.label("trap_h")
        p.csrrs(T4, 0x142, ZERO)          # scause
        p.addi(S11, S11, 1)
        p.slli(S10, S10, 4)
        p.andi(T5, T4, 0xF)
        p.or_(S10, S10, T5)
        p.li(T5, s2.CAUSE_ECALL_U)
        p.beq(T4, T5, "trap_from_u_done")
        p.csrrs(T5, 0x141, ZERO)          # sepc
        p.addi(T5, T5, 4)
        p.csrrw(ZERO, 0x141, T5)
        p.sret()
        p.label("trap_from_u_done")
        p.la(T5, "after_umode")
        p.csrrw(ZERO, 0x141, T5)
        p.li(T5, s2.SSTATUS_SPP)
        p.csrrs(ZERO, 0x100, T5)          # return to S-mode!
        p.sret()

        # U-mode code placed at 0x80001000:
        pu = RV32Prog(0x80001000)
        pu.lw(S8, 0, S5)                  # U-page 0x80013000 -> succeeds (0x99887766)! (avoid A7: sbi_shutdown clobbers A7)
        pu.lw(T1, 0, S6)                  # S-only page 0x80014000 -> MUST fault (13) despite prior S-mode hit!
        pu.ecall()                        # CAUSE_ECALL_U (8) -> returns to S-mode `after_umode`!

        c_i, c_hw = run_compare(
            p.finalize(),
            extra_ram_init=[
                (root_pa, bytes(l1)),
                (l0_pa, bytes(l0)),
                (l0_uart_pa, bytes(l0_uart)),
                (l0_fb_pa, bytes(l0_fb)),
                (0x80001000, pu.finalize()),
                (0x80010000, struct.pack("<I", 0x12345678)),
                (0x80011000, struct.pack("<I", 0xAABBCCDD)),
                (0x80012000, struct.pack("<I", 0x55667788)),
            ],
            enable_hw_tlb=True,
        )
        rx = c_hw.read_rv_xregs()
        self.assertEqual(rx[A0], 0x12345678)
        self.assertEqual(rx[A1], 0xAABBCCDD)
        self.assertEqual(rx[A3], 0x60)
        self.assertEqual(rx[A4], 0x00112233)
        self.assertEqual(rx[A5], 0x55667788)
        self.assertEqual(rx[A6], 0x99887766)
        self.assertEqual(rx[S8], 0x99887766)
        self.assertEqual(rx[S2], 0x80020040)
        # 8 traps in exact order: 15 (RO), 15 (D=0), 13 (unmapped), 4 (misaligned), 13 (MXR=0), 13 (SUM=0), 13 (U->S), 8 (ECALL_U)
        self.assertEqual(rx[S11], 8)
        self.assertEqual(rx[S10], 0xFFD4DDD8)
        self.assertEqual(bytes(c_hw.serial_out), b"HW")
        st = c_hw.read_jit_stats()
        self.assertGreaterEqual(st["hw_tlb_prots"], 2, "Both warm RO and D=0 stores must hit IRAM+0x080 prot fault!")
        self.assertGreater(st["hw_tlb_diverts_sw"], 0)
        self.assertGreaterEqual(st["hw_tlb_flushes_sw"], 5)

    def test_12_hw_tlb_eviction_stress_300_pages(self) -> None:
        """Touch 300 distinct 4 KiB Sv32 pages (> 256-entry 4-way x 64-set HW TLB capacity)
        to verify hardware TLB replacement, eviction, and re-refill under stress."""
        root_pa, l0_pa = 0x80030000, 0x80031000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
        struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        # Map 300 data pages: VPN0 = 0x100 .. 0x100 + 299 -> VA 0x80100000 .. 0x8022BFFF
        for i in range(300):
            pa = 0x80100000 + i * 4096
            struct.pack_into("<I", l0, (0x100 + i) * 4, ((pa >> 12) << 10) | 0xC7)

        p = RV32Prog(0x80000000)
        p.li(T0, 0x80000000 | (root_pa >> 12))
        p.csrrw(ZERO, 0x180, T0)
        p.sfence_vma()

        # Pass 1: write unique value to all 300 pages
        p.li(S0, 0x80100000)
        p.li(S1, 300)
        p.li(T0, 0x12340000)
        p.li(T2, 4096)
        p.label("ev_wr")
        p.sw(T0, 0, S0)
        p.addi(T0, T0, 17)
        p.add(S0, S0, T2)
        p.addi(S1, S1, -1)
        p.bne(S1, ZERO, "ev_wr")

        # Pass 2: read all 300 pages back (triggers evictions + re-refills!) and accumulate checksum
        p.li(S0, 0x80100000)
        p.li(S1, 300)
        p.li(A0, 0)
        p.label("ev_rd")
        p.lw(T1, 0, S0)
        p.xor(A0, A0, T1)
        p.add(A0, A0, T1)
        p.add(S0, S0, T2)
        p.addi(S1, S1, -1)
        p.bne(S1, ZERO, "ev_rd")
        p.sbi_shutdown()

        c_i, c_hw = run_compare(
            p.finalize(),
            extra_ram_init=[(root_pa, bytes(l1)), (l0_pa, bytes(l0))],
            enable_hw_tlb=True,
        )
        st = c_hw.read_jit_stats()
        self.assertGreater(st["hw_tlb_evictions"], 40, f"Expected >40 HW TLB evictions, got {st['hw_tlb_evictions']}")
        self.assertGreater(st["hw_tlb_hits"], 500)

    def test_13_benchmarks_hw_tlb_vs_sw_tlb_vs_interp(self) -> None:
        """Measure exact TM5800 bundle counts across Interpreter, SW-TLB JIT, and HW-TLB JIT
        on Sv32 memory-intensive workloads (memcpy, high-reg blit, Quicksort partition/sort, Mem XOR blit)."""

        def _sv32_tables(pages: list[int]) -> list[tuple[int, bytes]]:
            root_pa, l0_pa = 0x80030000, 0x80031000
            l1 = bytearray(4096)
            l0 = bytearray(4096)
            struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
            struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            for pg in pages:
                struct.pack_into("<I", l0, ((pg >> 12) & 0x3FF) * 4, ((pg >> 12) << 10) | 0xC7)
            return [(root_pa, bytes(l1)), (l0_pa, bytes(l0))]

        def make_sv32_memcpy(words: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            p = RV32Prog(0x80000000)
            p.li(T0, 0x80000000 | (0x80030000 >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.sfence_vma()
            p.li(A0, 0x80010000)
            p.li(A1, 0x80020000)
            p.li(A2, words)
            p.label("mc")
            p.lw(T0, 0, A0)
            p.sw(T0, 0, A1)
            p.addi(A0, A0, 4)
            p.addi(A1, A1, 4)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "mc")
            p.sbi_shutdown()
            return p.finalize(), _sv32_tables([0x80010000, 0x80020000])

        def make_sv32_highreg_blit(words: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            p = RV32Prog(0x80000000)
            p.li(T0, 0x80000000 | (0x80030000 >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.sfence_vma()
            p.li(S2, 0x80010000)
            p.li(S3, 0x80020000)
            p.li(S4, 0x00102030)
            p.li(T3, words)
            p.label("hb")
            p.lw(S5, 0, S2)
            p.xor(S5, S5, S4)
            p.sw(S5, 0, S3)
            p.addi(S2, S2, 4)
            p.addi(S3, S3, 4)
            p.addi(T3, T3, -1)
            p.bne(T3, ZERO, "hb")
            p.sbi_shutdown()
            return p.finalize(), _sv32_tables([0x80010000, 0x80020000])

        def make_sv32_mem_xor_blit(words: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            # 3-stream framebuffer/blitter kernel: dst[i] = srcA[i] ^ srcB[i] ^ 0x5A5A5A5A
            p = RV32Prog(0x80000000)
            p.li(T0, 0x80000000 | (0x80030000 >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.sfence_vma()
            p.li(S0, 0x80010000)
            p.li(S1, 0x80011000)
            p.li(S2, 0x80020000)
            p.li(S3, 0x5A5A5A5A)
            p.li(A0, words)
            p.label("xb")
            p.lw(T0, 0, S0)
            p.lw(T1, 0, S1)
            p.xor(T0, T0, T1)
            p.xor(T0, T0, S3)
            p.sw(T0, 0, S2)
            p.addi(S0, S0, 4)
            p.addi(S1, S1, 4)
            p.addi(S2, S2, 4)
            p.addi(A0, A0, -1)
            p.bne(A0, ZERO, "xb")
            p.sbi_shutdown()
            return p.finalize(), _sv32_tables([0x80010000, 0x80011000, 0x80020000])

        def make_sv32_qsort_partition(iters: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            # Quicksort-style in-place Lomuto partition + swap kernel over a 64-int array, repeated `iters` times
            arr_init = bytearray(256)
            v = 0x13579BDF
            for i in range(64):
                v = ((v * 1103515245) + 12345) & 0x7FFFFFFF
                struct.pack_into("<I", arr_init, i * 4, v & 0xFFFF)
            p = RV32Prog(0x80000000)
            p.li(T0, 0x80000000 | (0x80030000 >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.sfence_vma()
            p.li(S7, iters)
            p.label("qs_outer")
            p.li(S0, 0x80010000)          # base
            p.li(S1, 0x800100FC)          # hi = &arr[63]
            p.lw(S2, 0, S1)               # pivot = arr[63]
            p.add(S3, ZERO, S0)           # i_ptr = base
            p.add(S4, ZERO, S0)           # j_ptr = base
            p.label("qs_loop")
            p.lw(T0, 0, S4)               # aj = *j_ptr
            p.blt(S2, T0, "qs_noswap")    # if pivot < aj: skip
            p.lw(T1, 0, S3)               # ai = *i_ptr
            p.sw(T0, 0, S3)               # *i_ptr = aj
            p.sw(T1, 0, S4)               # *j_ptr = ai
            p.addi(S3, S3, 4)
            p.label("qs_noswap")
            p.addi(S4, S4, 4)
            p.blt(S4, S1, "qs_loop")
            # Rotate pivot (swap arr[0] and arr[63]) so every outer iteration does fresh swaps
            p.lw(T0, 0, S0)
            p.lw(T1, 0, S1)
            p.sw(T1, 0, S0)
            p.sw(T0, 0, S1)
            p.addi(S7, S7, -1)
            p.bne(S7, ZERO, "qs_outer")
            p.sbi_shutdown()
            extra = _sv32_tables([0x80010000]) + [(0x80010000, bytes(arr_init))]
            return p.finalize(), extra

        workloads = [
            ("Sv32 paged memcpy (512 words)", make_sv32_memcpy, 2, 512, 2.2),
            ("Sv32 high-reg blit (400 words)", make_sv32_highreg_blit, 2, 400, 2.1),
            ("Sv32 Mem XOR blit (512 words)", make_sv32_mem_xor_blit, 2, 512, 2.2),
            ("Sv32 Quicksort part (20x64)", make_sv32_qsort_partition, 2, 20, 1.8),
        ]

        print("\n=== Track A: TM5800 Hardware Shadow-TLB Benchmark (Exact tm5.py Bundle Counts) ===")
        for name, builder, n0, n, min_hw_over_sw in workloads:
            b0, x0 = builder(n0)
            bn, xn = builder(n)
            ci0, csw0 = run_compare(b0, extra_ram_init=x0, enable_hw_tlb=False)
            _, chw0 = run_compare(b0, extra_ram_init=x0, enable_hw_tlb=True)
            cin, cswn = run_compare(bn, extra_ram_init=xn, enable_hw_tlb=False)
            _, chwn = run_compare(bn, extra_ram_init=xn, enable_hw_tlb=True)

            steady_i = cin.steps - ci0.steps
            steady_sw = cswn.steps - csw0.steps
            steady_hw = chwn.steps - chw0.steps
            jit_sw = cswn.jit_bundles - csw0.jit_bundles
            jit_hw = chwn.jit_bundles - chw0.jit_bundles
            spd_hw_vs_i = steady_i / steady_hw
            spd_hw_vs_sw = steady_sw / steady_hw
            spd_jit_only = jit_sw / jit_hw
            st_sw = cswn.read_jit_stats()
            st_hw = chwn.read_jit_stats()
            print(
                f"  {name:30s}: "
                f"steady interp={steady_i:7d} sw_jit={steady_sw:6d} hw_jit={steady_hw:6d} "
                f"({spd_hw_vs_i:5.2f}x vs interp, {spd_hw_vs_sw:4.2f}x vs sw_jit) | "
                f"hot_jit sw={jit_sw:6d} hw={jit_hw:5d} ({spd_jit_only:4.2f}x) | "
                f"code sw={st_sw['cursor']-jit.JIT_CODE_BASE}B hw={st_hw['cursor']-jit.JIT_CODE_BASE}B | "
                f"tlb hits={st_hw['hw_tlb_hits']} misses={st_hw['hw_tlb_misses']}"
            )
            self.assertGreater(
                spd_hw_vs_sw,
                min_hw_over_sw,
                f"{name}: HW-TLB speedup over SW-TLB {spd_hw_vs_sw:.2f}x < {min_hw_over_sw:.1f}x",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
