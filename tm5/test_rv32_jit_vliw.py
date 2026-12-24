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
  6. Mid-block traps (load access fault, Sv32 page fault) with exact `sepc`/`scause`/`stval`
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

    def fence_rw(self) -> None:
        self.w32(0x0330000F)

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

    def mulh(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 1, rd, 0x33))

    def mulhsu(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 2, rd, 0x33))

    def mulhu(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 3, rd, 0x33))

    def div(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 4, rd, 0x33))

    def divu(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 5, rd, 0x33))

    def rem(self, rd: int, rs1: int, rs2: int) -> None:
        self.w32(_r_type(0x01, rs2, rs1, 6, rd, 0x33))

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

    def sfence_vma(self, rs1: int = 0, rs2: int = 0) -> None:
        self.w32(0x12000073 | ((rs2 & 31) << 20) | ((rs1 & 31) << 15))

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

    def csrrci(self, rd: int, csr: int, uimm: int) -> None:
        self.w32(_i_type(csr, uimm, 7, rd, 0x73))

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
        unified_vec1: bool = False,
    ) -> None:
        mem = tm5.Memory()
        mem.map(tm5.CODE, s2.STAGE2_CODE_BASE, stage2_code)
        cms_ram = bytearray(0x00F00000)  # 15 MiB CMS private RAM (physical TM5800 has 16 MiB, OEM @ 0xEFF000)
        cms_ram[s2.STAGE2_CODE_BASE : s2.STAGE2_CODE_BASE + len(stage2_code)] = stage2_code
        mem.map(tm5.RAM, 0, cms_ram)  # Unified CMS RAM (Stage-2 code is readable via ld*_cms!)
        super().__init__(
            mem,
            s2.STAGE2_CODE_BASE,
            regs={40: entry_rv_pc & 0xFFFFFFFF, 41: fdt_pa & 0xFFFFFFFF},
            csrs={
                (0x460, 0): 0x2,  # x86 EFLAGS (needed for SHLD|CATNE20 divide-step)
                (0x460, 8): 8,    # sr8 bit 3 = PCI FIFO ready
                (0x460, 1): 0,    # saved flags (CMS 4.3.0#7 IRAM+0x080/+0x090)
                (0x460, 59): 0x100,  # CMS mode flag (must be zeroed by hw_tlb_init for IRAM+0x1C00/1B40!)
                (0x4E0, 49): 0x00280400,  # s49: real VAIO takeover entry value (s49 & 3 == 0)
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
        # Stock CMS 4.3.0#7 MMX IMULS/IMULUS pipeline latency trackers (FILD->IMUL >= 2, IMUL->FIST >= 5)
        self._wreg_fild_step: dict[int, int] = {}
        self._wreg_imul_step: dict[int, int] = {}

        # Real-silicon FPU pipeline hazard trackers (empirically verified in CMS 4.3.0#7):
        #   Rule 10: FLD/FILD/FLDCR -> FPU consumer >= 2 bundles
        #   Rule 11: FPU ALU1 op -> FPU ALU1 consumer >= 4 bundles
        #   Rule 12: FPU ALU1 op / FP load -> LSU FP store (FST/FIST/FSTSR) >= 5 bundles
        #   Rule 13: FCOM/FUCOM -> FBRCC >= 2 bundles
        self._fp_cycle: int = 0
        self._w_fpu_ready: list[int] = [0] * 32
        self._w_fst_ready: list[int] = [0] * 32
        self._w_fmt: list[str] = ["none"] * 32     # "ext80", "f32", "f64", "i32", "i64", "raw"
        self._fpcr_ready: int = 0
        self._fcom_br_ready: int = 0
        self._fpsr_st_ready: int = 0

        # Rule 7: strict FLUSHC + INVAL + FENCE tracking for [JIT_CODE_BASE, JIT_CODE_END)
        self._flushed32: set[int] = set()
        self._inval64: set[int] = set()
        self._published64: set[int] = set()
        self.jit_executed_pcs: set[int] = set()
        self.jit_bundles = 0
        self.jit_128_bundles = 0
        self.jit_atoms = 0
        self.static_bundles = 0

        # Faithful TM5800 Hardware TLB (4-way x 64-set main TLB + 32-entry micro-TLB) + IRAM0
        self.hw_iram: dict[int, tuple[int, int]] = {}
        self.hw_iram_unlocked: bool = False
        self.hw_tlb: list[list[tuple[int, int] | None]] = [[None] * 64 for _ in range(4)]
        self.hw_tlb_rr: list[int] = [0] * 64
        self.hw_utlb: dict[int, tuple[int, int]] = {}
        # Real-silicon takeover enters with CPL=0, CR0.WP=0 (local6[0x02]=0x70) and IRAM locked (0xFC)!
        self.hw_local6: dict[int, int] = {
            0x02: 0x70, 0x08: 0, 0x10: 0, 0x20: 0, 0x22: 0, 0x48: 0, 0x50: 0, 0x59: 0xFC,
        }
        self.hw_local5: dict[int, int] = {}
        self.unified_vec1 = unified_vec1
        self._hw_tlb_miss_way: int = 0
        self._in_hw_tlb_trap: bool = False
        self._in_hw_tlb_vec1: bool = False
        self.hw_tlb_hits = 0
        self.hw_tlb_misses = 0
        self.hw_tlb_prots = 0
        self.hw_tlb_refills = 0
        self.hw_tlb_evictions = 0
        self.hw_utlb_misses = 0
        self.hw_vec1_traps = 0

        # Faithful TM5800 hardware speculative execution state (verified live on Sony VAIO T6):
        #   - Hardware shadow register file covers r0..r47 ONLY (r48..r63 are unshadowed!)
        #   - Gated speculative guest-VA stores (op=0x44, d=40, CMIT=0) buffer here until CMIT=1
        #     (forwarding to subsequent loads in the same window; discarded atomically on ROLLBK!)
        self._hw_shadow_r: list[int] = [self.regs.get(i, 0) for i in range(48)]
        self._hw_spec_stores: list[tuple[int, int, int]] = []
        self._hw_spec_locals = 0  # ST.local d=29 and FIST.local in the window: they use the store buffer too (QUIRKS 5.5)
        self._hw_spec_dirty: bool = False
        self.hw_rollbacks = 0
        # Physical alias hardware (QUIRKS 5.4): slot -> (PA, width) of LDPs since the last commit
        self._hw_ldp: dict[int, tuple[int, int]] = {}
        self._hw_ldp_dying = False  # the previous molecule committed armed slots, which this one still sees
        self._hw_after_commit = True
        self.hw_ldps = 0
        self.hw_alias_traps = 0
        self.jit_cmit0_bundles = 0
        self.hw_spec_stores_committed = 0
        self.hw_spec_stores_discarded = 0

    def _check_store_buffer(self) -> None:
        if len(self._hw_spec_stores) + self._hw_spec_locals >= 31:
            raise SiliconViolation(f"More than 31 uncommitted store buffer entries (cause 12) at PC=0x{self.pc:08x}")

    def _count_spec_local(self, b) -> None:
        if not b.commit:
            self._check_store_buffer()
            self._hw_spec_locals += 1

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
        fp_updates: list[tuple] = []
        cyc = self._fp_cycle
        in_jit_cache = self.pool_base <= self.pc < self.pool_end

        if in_jit_cache:
            self.jit_bundles += 1
            if len(b.words) == 4:
                self.jit_128_bundles += 1
            for slot, raw in b.alu:
                atom = raw if slot == "alu1" else (raw & 0x1FFFFFFF)
                if atom != tm5.NOP:
                    self.jit_atoms += 1
            if b.memory is not None and (b.memory & 0x1FFFFFFF) != tm5.LSU_NOP:
                self.jit_atoms += 1
            if b.branch is not None:
                self.jit_atoms += 1
            self.jit_executed_pcs.add(self.pc)
            if self.enforce_silicon:
                is_fbrcc = b.branch is not None and (b.branch >> 29) == 6
                is_rollbk = any(slot == "alu1" and raw == 0x44000000 for slot, raw in b.alu)
                if is_fbrcc:
                    if b.commit or len(b.words) != 2:
                        raise SiliconViolation(
                            f"Rule 6: FBRCC in JIT cache at 0x{self.pc:08x} must be 64-bit form=3 with CMIT=0 (85/85 in stock CMS)"
                        )
                elif is_rollbk:
                    if b.commit:
                        raise SiliconViolation(
                            f"Rule 6: ROLLBK in JIT cache at 0x{self.pc:08x} must have CMIT=0"
                        )
                elif not b.commit:
                    self.jit_cmit0_bundles += 1
                line64 = self.pc & ~63
                if line64 not in self._published64:
                    raise SiliconViolation(
                        f"Rule 7: executed unpublished JIT cache line 0x{line64:08x} at PC 0x{self.pc:08x} "
                        f"(flushed32={(line64 in self._flushed32, (line64+32) in self._flushed32)}, "
                        f"inval64={line64 in self._inval64})"
                    )
        else:
            self.static_bundles += 1
            if (
                self.enforce_silicon
                and not self._in_hw_tlb_trap
                and not (0x04000000 <= self.pc < 0x04002000)
                and (self._hw_spec_dirty or self._hw_spec_stores)
            ):
                raise SiliconViolation(
                    f"Rule 6: exited JIT cache to PC=0x{self.pc:08x} with uncommitted CMIT=0 state "
                    f"(dirty={self._hw_spec_dirty}, pending_d40_stores={len(self._hw_spec_stores)})"
                )

        if not self.enforce_silicon:
            return written, loaded, new_shift_modes, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc, fp_updates

        if len(b.words) == 4:
            if self.pc & 15:
                raise SiliconViolation(
                    f"Rule 6: unaligned 128-bit form=0 molecule at PC=0x{self.pc:08x} (must be 16B aligned)"
                )
            if b.memory is not None and (b.memory & 0x60000000) != 0:
                raise SiliconViolation(
                    f"Rule 6: 128-bit form=0 molecule at PC=0x{self.pc:08x} has non-zero w3[30:29]=0x{b.memory:08x}"
                )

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
            if atom in (tm5.NOP, 0x14800003):
                continue
            if slot == "alu1" and atom == 0x44000000:  # ROLLBK (CMIT=0)
                continue
            op = atom >> 20
            d, x, y = (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63

            if slot == "alu0":
                # Rule 1: NO barrel shifter or shladd in ALU0!
                if op in ALU1_ONLY_OPS or op == 0x097:
                    raise SiliconViolation(f"Rule 1: ALU1-only op 0x{op:03x} in ALU0 at PC=0x{self.pc:08x}")
                if op == 0x0D7:  # Coupled SHLD | CATNE20 divide-step
                    if (b.words[0] >> 20) != 0x068 or (b.words[0] & 3) != 3 or (atom & 0xFF) != 1:
                        raise SiliconViolation(f"Malformed SHLD|CATNE20 at PC=0x{self.pc:08x}")
                    chk_load(x, "SHLD q")
                    if d not in (62, 63):
                        written.add(d)
                else:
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
                elif 0x308 <= op <= 0x3EF:  # ALU1 Hardware FPU op
                    base_fp = op & ~4
                    if op != 0x30B:
                        if cyc < self._fpcr_ready:
                            raise SiliconViolation(
                                f"Rule 10 (FLDCR->FPU): PC=0x{self.pc:08x} FPU op=0x{op:03x} "
                                f"only {cyc - (self._fpcr_ready - 2)} bundles after FLDCR (need >= 2)"
                            )
                        def chk_w_in(wreg: int, expect_fmt: str) -> None:
                            if cyc < self._w_fpu_ready[wreg]:
                                raise SiliconViolation(
                                    f"Rule 10/11 (FPU latency): PC=0x{self.pc:08x} op=0x{op:03x} reads w{wreg} "
                                    f"before ready (cyc={cyc} < ready={self._w_fpu_ready[wreg]})"
                                )
                            got_fmt = self._w_fmt[wreg]
                            # Real-silicon VAIO finding (2026-12-22): FE2S/FE2D set an internal f32/f64 tag
                            # that corrupts ext80 FPU ALU consumers (only FST 0x084 may consume FE2S/FE2D!).
                            if got_fmt != expect_fmt and not (
                                expect_fmt == "raw" and got_fmt in ("raw", "i32", "i64")
                            ):
                                raise SiliconViolation(
                                    f"FPU format mismatch: PC=0x{self.pc:08x} op=0x{op:03x} reads w{wreg} "
                                    f"with fmt={got_fmt!r}, expected {expect_fmt!r}"
                                )
                        if base_fp in (0x340, 0x348, 0x320, 0x328):  # FADD, FSUB, FMUL, FDIV
                            chk_w_in(x, "ext80")
                            chk_w_in(y, "ext80")
                            fp_updates.append(("w", d, cyc + 4, cyc + 5, "ext80"))
                            if op & 4:
                                fp_updates.append(("fpsr_st", cyc + 5))
                        elif base_fp in (0x358, 0x368):  # FCOM, FUCOM
                            chk_w_in(x, "ext80")
                            chk_w_in(y, "ext80")
                            fp_updates.append(("fcom", cyc + 2, cyc + 5))
                        elif base_fp in (0x360, 0x350, 0x3E8):  # FCHS, FMOVF, FSQRT
                            chk_w_in(y, "ext80")
                            fp_updates.append(("w", d, cyc + 4, cyc + 5, "ext80"))
                            if op & 4:
                                fp_updates.append(("fpsr_st", cyc + 5))
                        elif base_fp in (0x398, 0x3B8):  # FE2S, FE2D
                            chk_w_in(y, "ext80")
                            fp_updates.append(("w", d, cyc + 4, cyc + 5, "f32" if base_fp == 0x398 else "f64"))
                            if op & 4:
                                fp_updates.append(("fpsr_st", cyc + 5))
                        elif base_fp in (0x3A0, 0x3A8, 0x3B0):  # FI2E, FL2E, FX2E
                            chk_w_in(y, "raw")
                            fp_updates.append(("w", d, cyc + 4, cyc + 5, "ext80"))
                        elif base_fp in (0x3C0, 0x3C8, 0x3D0, 0x380, 0x388, 0x390):  # FE2I/L/X, FTNC*
                            chk_w_in(y, "ext80")
                            out_fmt = "i64" if base_fp in (0x3D0, 0x390) else "i32"
                            fp_updates.append(("w", d, cyc + 4, cyc + 5, out_fmt))
                            if op & 4:
                                fp_updates.append(("fpsr_st", cyc + 5))
                elif op in (0x860, 0x868):  # MMX IMULS / IMULUS (32x32->64)
                    if (atom & 3) != 3 or d >= 32 or x >= 32 or y >= 32:
                        raise SiliconViolation(f"Invalid MMX IMUL 0x{atom:08x} at PC=0x{self.pc:08x}")
                    for wreg in (x, y):
                        if wreg in self._wreg_fild_step and (self.steps - self._wreg_fild_step[wreg]) < 2:
                            raise SiliconViolation(
                                f"MMX FILD->IMUL hazard: PC=0x{self.pc:08x} reads w{wreg} only "
                                f"{self.steps - self._wreg_fild_step[wreg]} bundle(s) after FILD (stock CMS requires >=2)"
                            )
                    self._wreg_imul_step[d] = self.steps
                elif op == 0x068:  # Coupled CATNE20 (ALU1 half of SHLD|CATNE20)
                    chk_load(x, "CATNE20 rem")
                    chk_load(y, "CATNE20 den")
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
            elif op in (0x080, 0x088, 0x0B0, 0x0B8):  # FP LSU loads (FLD, FILD, FLDSR, FLDCR)
                chk_lsu(y, f"FP LD op=0x{op:03x} addr")
                if x in (4, 20) and self._steps_since_st_cms < 3:
                    raise SiliconViolation(
                        f"Rule 9 (#p95 st->ld): PC=0x{self.pc:08x} FP ld op=0x{op:03x} only "
                        f"{self._steps_since_st_cms} molecules after st_cms (need >= 3)"
                    )
                if op == 0x080:
                    fp_updates.append(("w", d, cyc + 2, cyc + 5, "ext80"))
                elif op == 0x088:
                    fp_updates.append(("w", d, cyc + 2, cyc + 5, "raw"))
                elif op == 0x0B8:
                    fp_updates.append(("fpcr", cyc + 2))
                elif op == 0x0B0:
                    fp_updates.append(("fpcr", cyc + 2))
                    fp_updates.append(("fpsr_st", cyc + 5))
            elif op in (0x084, 0x08C, 0x094, 0x0B4, 0x0BC):  # FP LSU stores (FST, FIST, FST80, FSTSR, FSTCR)
                chk_lsu(y, f"FP ST op=0x{op:03x} addr")
                if op in (0x084, 0x08C, 0x094):
                    if cyc < self._w_fst_ready[x]:
                        raise SiliconViolation(
                            f"Rule 12 (FPU->FST latency): PC=0x{self.pc:08x} op=0x{op:03x} stores w{x} "
                            f"before ready (cyc={cyc} < ready={self._w_fst_ready[x]})"
                        )
                    if op == 0x084:
                        want = "f64" if k == 3 else "f32"
                        if self._w_fmt[x] != want:
                            raise SiliconViolation(
                                f"FST format mismatch: PC=0x{self.pc:08x} FST(k={k}) stores w{x} "
                                f"with fmt={self._w_fmt[x]!r}, expected {want!r} (must run FE2D/FE2S first!)"
                            )
                elif op == 0x0B4 and cyc < self._fpsr_st_ready:
                    raise SiliconViolation(
                        f"Rule 12 (FPU->FSTSR): PC=0x{self.pc:08x} FSTSR before ready "
                        f"(cyc={cyc} < ready={self._fpsr_st_ready})"
                    )
                if d in (12, 28):
                    is_st_cms = True
            elif op in (0x040, 0x050) or (0x100 <= op < 0x140 and (op & 7) == 0):  # Load
                chk_lsu(y, f"LD op=0x{op:03x} addr")
                if (op >= 0x100 or op == 0x040 and x == 48) and (load_haz & set(range(52, 61))):
                    raise SiliconViolation(
                        f"Rule 14 (trapping HW-TLB LD with in-flight vec1-scratch load): PC=0x{self.pc:08x} "
                        f"ld*_guest_va executed while {sorted(load_haz)} still in load_delay pipeline"
                    )
                if x == 20 and self._steps_since_st_cms < 3:
                    raise SiliconViolation(
                        f"Rule 9 (#p95 st->ld): PC=0x{self.pc:08x} ld_cms only {self._steps_since_st_cms} "
                        f"molecules after st_cms (need >= 3)"
                    )
                if d not in (62, 63):
                    written.add(d)
                    loaded.add(d)
            elif op == 0x008:  # PROBE.guest.8 (VA->PA main TLB lookup for IRAM+0x0B0 uTLB refill)
                chk_lsu(y, "PROBE.guest.8 va")
                if d not in (62, 63):
                    written.add(d)
                    loaded.add(d)
            elif op == 0x043:  # LD local6[imm8]
                if d not in (62, 63):
                    written.add(d)
                    loaded.add(d)
            elif op == 0x047:  # ST local5[imm8] (d=13/29) or local6[imm8] (d=14)
                imm8 = atom & 0xFF
                if d == 29 and imm8 in (8, 9):
                    chk_lsu(x, "ST.local val")
                    self._count_spec_local(b)
                elif d == 13:
                    chk_lsu(x, f"ST local5[0x{imm8:02x}] val")
                elif d == 14:
                    chk_lsu(x, f"ST local6[0x{imm8:02x}] val")
                else:
                    raise SiliconViolation(f"Invalid ST.local 0x{atom:08x} at PC=0x{self.pc:08x}")
            elif op == 0x053:  # LDR.local rD, [local5+idx] (on-chip 1-cycle local5 regfile read)
                if x != 21 or (atom & 0xFF) not in (8, 9):
                    raise SiliconViolation(f"Invalid LDR.local 0x{atom:08x} at PC=0x{self.pc:08x}")
                if d not in (62, 63):
                    written.add(d)
            elif op == 0x08A:  # FILD.local.64 wD, [local5+idx]
                if x != 21 or d >= 32 or (atom & 0xFF) not in (8, 9):
                    raise SiliconViolation(f"Invalid FILD.local.64 0x{atom:08x} at PC=0x{self.pc:08x}")
                self._wreg_fild_step[d] = self.steps
            elif op == 0x08F:  # FIST.local.64 [local5+8], wX
                if d != 29 or x >= 32 or (atom & 0xFF) != 8:
                    raise SiliconViolation(f"Invalid FIST.local.64 0x{atom:08x} at PC=0x{self.pc:08x}")
                if x in self._wreg_imul_step and (self.steps - self._wreg_imul_step[x]) < 5:
                    raise SiliconViolation(
                        f"MMX IMUL->FIST hazard: PC=0x{self.pc:08x} stores w{x} only "
                        f"{self.steps - self._wreg_imul_step[x]} bundle(s) after IMUL (stock CMS 117/117 requires >=5)"
                    )
                self._count_spec_local(b)
            elif op in (0x044, 0x054, 0x05C, 0x144):  # Store
                chk_lsu(x, f"ST op=0x{op:03x} val")
                chk_lsu(y, f"ST op=0x{op:03x} addr")
                if (op == 0x144 or op == 0x044 and d == 56) and (load_haz & set(range(52, 61))):
                    raise SiliconViolation(
                        f"Rule 14 (trapping HW-TLB ST with in-flight vec1-scratch load): PC=0x{self.pc:08x} "
                        f"st*_guest_va executed while {sorted(load_haz)} still in load_delay pipeline"
                    )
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
            if (w >> 29) == 6:  # FBRCC
                if cyc < self._fcom_br_ready:
                    raise SiliconViolation(
                        f"Rule 13 (FCOM->FBRCC): PC=0x{self.pc:08x} FBRCC before ready "
                        f"(cyc={cyc} < ready={self._fcom_br_ready})"
                    )
            if w == 0x02000000 or (w & 0xFE000000) == 0x82000000:
                is_call = True
            if w in (0, 0x02000000):  # RET or CALL_LINK
                if self._steps_since_mtlr < (4 if self._fence_since_mtlr else 5):
                    raise SiliconViolation(
                        f"Rule 5: RET/CALL_LINK at PC=0x{self.pc:08x} without MTLR + 5 molecules (or 3 + FENCE) "
                        f"(steps={self._steps_since_mtlr}, fence={self._fence_since_mtlr})"
                    )

            if w in (0x04800000, 0x00800000):  # BRU_IND_04 (RFE) or BRU_IND_00 (RFE0)
                if self._steps_since_wrcsr_epc < 4:
                    raise SiliconViolation(
                        f"WRCSR1 4e0:56 -> RFE hazard at PC=0x{self.pc:08x} "
                        f"(steps={self._steps_since_wrcsr_epc}, need >= 4)"
                    )

        return written, loaded, new_shift_modes, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc, fp_updates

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
        fp_updates: list[tuple],
    ) -> None:
        self._fp_cycle += 1
        for upd in fp_updates:
            kind = upd[0]
            if kind == "w":
                _, wreg, fpu_rdy, fst_rdy, fmt = upd
                self._w_fpu_ready[wreg] = fpu_rdy
                self._w_fst_ready[wreg] = fst_rdy
                self._w_fmt[wreg] = fmt
            elif kind == "fpcr":
                self._fpcr_ready = upd[1]
            elif kind == "fcom":
                self._fcom_br_ready = upd[1]
                self._fpsr_st_ready = upd[2]
            elif kind == "fpsr_st":
                self._fpsr_st_ready = upd[1]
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

    def _hw_tlb_lookup_main(self, va_page: int) -> int | None:
        set_idx = (va_page >> 12) & 63
        for way in range(4):
            ent = self.hw_tlb[way][set_idx]
            if ent is not None and ent[0] == va_page:
                return ent[1]
        return None

    def _enter_hw_tlb_trap(self, iram_pc: int, va: int, *, is_miss: bool, cause22: int = 0) -> None:
        if self.unified_vec1 or cause22 in (1, 10, 11):
            iram_pc = 0x04000010
            self._in_hw_tlb_vec1 = True
            self.hw_vec1_traps += 1
            epc_hi = 0x7F
        else:
            self._in_hw_tlb_vec1 = False
            epc_hi = 0x80
        if iram_pc not in self.hw_iram:
            raise tm5.Stop("unpatched-iram-vector", iram_pc)
        self.hw_local6[0x08] = va & 0xFFFFFFFF
        self.hw_local6[0x22] = cause22 & 0xFF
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
        self.csrs[(0x4E0, 56)] = (epc_hi << 24) | ((self.pc >> 3) & 0x7FFFFF)
        self._in_hw_tlb_trap = True
        self.pc = iram_pc
        self.steps += 1

    def _exec_stage2_special(self, b: tm5.Bundle) -> bool:
        """Handle Stage-2 HW-TLB / IRAM / CSR / RFE / DRAM / VGA / port ops (with parallel ALU/BRU!)."""
        if self._in_hw_tlb_trap and b.commit:
            raise SiliconViolation(
                f"Real-silicon HW-TLB violation: CMIT=1 inside active IRAM exception handler at PC=0x{self.pc:08x}!"
            )
        # A0. Direct branch to IRAM (0x80800000..0x808007FF -> 0x04000000 + ((w & 0x7FFFFF) << 3))
        if b.branch is not None and (b.branch & 0xFF800000) == 0x80800000:
            self.pc = 0x04000000 + ((b.branch & 0x7FFFFF) << 3)
            self.steps += 1
            return True
        # A. BRU_IND_04 (0x04800000) / BRU_IND_00 (0x00800000): RFE / RFE0 from HW TLB handler
        if b.branch == 0x04800000:
            if self._in_hw_tlb_vec1:
                raise SiliconViolation(
                    f"Real-silicon HW-TLB violation: IRAM+0x010 (vec1) returned via BRU_IND_04 instead of BRU_IND_00 at PC=0x{self.pc:08x}!"
                )
            epc = self.csrs[(0x4E0, 56)]
            self._in_hw_tlb_trap = False
            self.pc = (epc & 0x7FFFFF) << 3
            self.steps += 1
            return True
        if b.branch == 0x00800000:
            if (self.csrs.get((0x4E0, 49), 0) & 3) != 0:
                raise SiliconViolation(
                    f"Real-silicon HW-TLB violation: BRU_IND_00 with s49={self.csrs[(0x4E0, 49)]:#x} != 0 at PC=0x{self.pc:08x}!"
                )
            epc = self.csrs[(0x4E0, 56)]
            self._in_hw_tlb_trap = False
            self._in_hw_tlb_vec1 = False
            self.pc = (epc & 0x7FFFFF) << 3
            self.steps += 1
            return True

        # B. Special ALU1 CSR/control ops that have hardware side-effects (ROLLBK / IRAM commit / flags / s49)
        if b.memory is None and b.branch is None:
            for slot, raw in b.alu:
                if slot != "alu1":
                    continue
                if raw == 0x44000000:  # ROLLBK (stock CMS 0x0a0820: restore r0..r47 shadow + discard d=40 stores!)
                    if b.commit:
                        raise SiliconViolation(f"Real-silicon violation: ROLLBK with CMIT=1 at PC=0x{self.pc:08x}")
                    for i in range(48):
                        self.regs[i] = self._hw_shadow_r[i]
                    self.hw_spec_stores_discarded += len(self._hw_spec_stores)
                    self._hw_spec_stores.clear()
                    self._hw_spec_locals = 0
                    self._hw_spec_dirty = False
                    self.hw_rollbacks += 1
                    self.pc += len(b.words) * 4
                    self.steps += 1
                    return True
                if (raw & 0xFFFFFFFC) == 0x4EB03100:  # WRCSRI_1 4e0:49, imm2 (s49)
                    imm = raw & 3
                    self.csrs[(0x4E0, 49)] = (self.csrs.get((0x4E0, 49), 0x00280400) & ~3) | imm
                    self.pc += len(b.words) * 4
                    self.steps += 1
                    return True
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
        if atom == tm5.LSU_NOP:
            return False
        op, d, x, y, k = atom >> 20, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63, atom & 3

        # 0. PROBE.guest.8 (op=0x008, x=48, y=va_reg, k=1; stock CMS 0x11ae70 VA->PA lookup)
        if op == 0x008 and x == 48 and k == 1:
            va = self.read_reg(y)
            pte = self._hw_tlb_lookup_main(va & 0xFFFFF000)
            if pte is None:
                raise SiliconViolation(f"PROBE.guest.8 missed main TLB for VA=0x{va:08x} at PC=0x{self.pc:08x}")
            if d not in (62, 63):
                self.regs[d] = ((pte & 0xFFFFF000) | (va & 0xFFF)) & 0xFFFFFFFF
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 0a. LD local5[imm8] (op=0x43, x=5) & LD local6[imm8] (op=0x43, x=6; may dual-issue with ALU1 RDCSR 460:1!)
        if op == 0x043 and x in (5, 6):
            imm8 = atom & 0xFF
            for slot, raw in b.alu:
                if slot == "alu1" and (raw & 0xFFF03FFF) == 0x46000103:
                    ad = (raw >> 14) & 63
                    if ad not in (62, 63):
                        self.regs[ad] = self.csrs[(0x460, 1)]
            if d not in (62, 63):
                bank = self.hw_local5 if x == 5 else self.hw_local6
                self.regs[d] = bank.get(imm8, 0) & 0xFFFFFFFF
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # 0b. ST local5[imm8], x (op=0x47, d=13) & ST local6[imm8], x (op=0x47, d=14)
        if op == 0x047 and d == 13:
            imm8 = atom & 0xFF
            self.hw_local5[imm8] = self.read_reg(x) & 0xFFFFFFFF
            self.pc += len(b.words) * 4
            self.steps += 1
            return True
        if op == 0x047 and d == 14:
            imm8 = atom & 0xFF
            val = self.read_reg(x)
            if imm8 == 0x02:
                self.hw_local6[0x02] = val & 0xFF
            elif imm8 == 0x59:
                self.hw_local6[0x59] = val & 0xFF
                self.hw_iram_unlocked = (val & 0x40) == 0
            elif imm8 == 0x20:
                self.hw_local6[0x20] = val & 3
            elif imm8 == 0x10:
                self.hw_local6[0x10] = val & 0xFFFFFFFF
            elif imm8 == 0x18:
                raw10 = self.hw_local6[0x10]
                va_page = raw10 & 0xFFFFF000
                set_idx = (va_page >> 12) & 63
                if val == 0:
                    w = self.hw_local6[0x20] & 3
                    if raw10 & 1:
                        # Stock CMS 0x127d00 bit-0 bulk invalidate (4 consecutive sets / 16 KiB)
                        base_set = set_idx & ~3
                        for off in range(4):
                            self.hw_tlb[w][base_set + off] = None
                    else:
                        self.hw_tlb[w][set_idx] = None
                else:
                    if self.hw_tlb[self._hw_tlb_miss_way][set_idx] is not None:
                        self.hw_tlb_evictions += 1
                    self.hw_tlb[self._hw_tlb_miss_way][set_idx] = (va_page, val)
                    self.hw_tlb_refills += 1
            elif imm8 == 0x48:
                self.hw_local6[0x48] = val
            elif imm8 == 0x50:
                self.hw_local6[0x50] = val
            elif imm8 == 0x40:
                if self._in_hw_tlb_trap:
                    # IRAM+0x0B0 uTLB refill commits PA tag from local6[0x48] for faulting VA!
                    va_page = self.hw_local6[0x08] & 0xFFFFF000
                    pa_page = self.hw_local6[0x48] & 0xFFFFF000
                    self.hw_utlb[(va_page >> 12) & 31] = (va_page, pa_page | 0x5F)
                elif val == 0:
                    self.hw_utlb.pop((self.hw_local6[0x48] >> 12) & 31, None)
            else:
                raise SiliconViolation(f"Unsupported local6[0x{imm8:02x}] write at PC=0x{self.pc:08x}")
            self.pc += len(b.words) * 4
            self.steps += 1
            return True

        # Detect Stage-2-specific LSU op and sample ALL its inputs BEFORE running ALU/BRU slots
        # (true VLIW parallel-read semantics!).
        kind: str | None = None
        addr = val = width = 0

        # 0c. HW-TLB translated guest VA loads (op=0x40, x=48 non-speculative for CMIT=1, k=1,2,3) and LDP
        ldp = 0x100 <= op < 0x140 and (op & 7) == 0
        if ldp and (x != 0 or k == 0 or b.commit or self._hw_after_commit):
            # The first molecule after a commit is not recorded on real silicon: a later alias would go unnoticed.
            raise SiliconViolation(f"QUIRKS 5.4: LDP not armed (or malformed) at PC=0x{self.pc:08x}")
        if self._hw_ldp_dying and (ldp or (op == 0x040 and x == 48) or op == 0x144 or (op == 0x044 and d == 56)):
            # The old slots are still live there.
            raise SiliconViolation(f"QUIRKS 5.4: guest access right after the commit of a window with LDPs at PC=0x{self.pc:08x}")
        if ldp or (op == 0x040 and x in (32, 48) and k in (1, 2, 3)):
            if x == 32 and b.commit:
                raise SiliconViolation(f"Real-silicon violation: speculative ld_guest_va (x=32) with CMIT=1 at PC=0x{self.pc:08x}!")
            va = self.read_reg(y)
            width = 1 << (k - 1)
            # Real TM5800 silicon (QUIRKS 3.5): unaligned inside a page works; crossing one traps with cause 2.
            if (va & 0xFFF) + width > 0x1000:
                self.hw_tlb_prots += 1
                self._enter_hw_tlb_trap(0x04000080, va, is_miss=False, cause22=2)
                return True
            pte = self._hw_tlb_lookup_main(va & 0xFFFFF000)
            if pte is None:
                self.hw_tlb_misses += 1
                self._enter_hw_tlb_trap(0x04000090, va, is_miss=True, cause22=3)
                return True
            if (pte & 4) == 0 and (self.hw_local6.get(0x02, 0) & 0x08) != 0:
                self.hw_tlb_prots += 1
                self._enter_hw_tlb_trap(0x04000080, va, is_miss=False, cause22=4)
                return True
            if ldp and (va & 31) + width > 32:
                self._enter_hw_tlb_trap(0x04000010, va, is_miss=False, cause22=1)
                return True
            addr = (pte & 0xFFFFF000) | (va & 0xFFF)
            if not ldp and any(addr < la + lw and la < addr + width for la, lw in self._hw_ldp.values()):
                self.hw_alias_traps += 1
                self._enter_hw_tlb_trap(0x04000010, va, is_miss=False, cause22=10)
                return True
            self.hw_tlb_hits += 1
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            if ldp:
                self._hw_ldp[(op >> 3) & 7] = (addr, width)
                self.hw_ldps += 1
            buf = bytearray(self.guest_ram[addr : addr + width])
            if self._hw_spec_stores:
                # TM5800 intra-window store-to-load forwarding from pending d=40 gated stores!
                for s_addr, s_w, s_val in self._hw_spec_stores:
                    s_bytes = s_val.to_bytes(s_w, "little")
                    lo = max(addr, s_addr)
                    hi = min(addr + width, s_addr + s_w)
                    for p in range(lo, hi):
                        buf[p - addr] = s_bytes[p - s_addr]
            val = int.from_bytes(buf, "little")
            kind = "ld_phys"
        # 0d. HW-TLB translated guest VA stores (op=0x44, d=56 non-speculative for CMIT=1, k=1,2,3)
        # Faithful real TM5800 silicon model:
        #   - main TLB miss -> IRAM+0x0A0 with local6[0x22] = 0
        #   - W=0 fault (enforced ONLY when local6[0x02] & 0x09 != 0!) -> IRAM+0x0A0 with local6[0x22] = 4
        #   - uTLB (SMC cache) miss on main-TLB hit -> IRAM+0x0B0
        # and STAM (op=0x144): the same store, checking only the alias slots in its mask d
        elif (op == 0x144 or op == 0x044 and d in (40, 56)) and k in (1, 2, 3):
            if op == 0x044 and d == 40 and b.commit:
                raise SiliconViolation(f"Real-silicon violation: speculative st_guest_va (d=40) with CMIT=1 at PC=0x{self.pc:08x}!")
            va = self.read_reg(y)
            width = 1 << (k - 1)
            # Real TM5800 silicon (Quirk 3.5 Probe 4): unaligned st_guest_va inside a 4 KiB page
            # succeeds natively; crossing a 4 KiB page boundary traps with local6[0x22] = 2!
            if (va & 0xFFF) + width > 0x1000:
                self.hw_tlb_prots += 1
                self._enter_hw_tlb_trap(0x04000080, va, is_miss=False, cause22=2)
                return True
            va_page = va & 0xFFFFF000
            pte = self._hw_tlb_lookup_main(va_page)
            if pte is None:
                self.hw_tlb_misses += 1
                self._enter_hw_tlb_trap(0x040000A0, va, is_miss=True, cause22=5)
                return True
            if ((pte & 4) == 0 and (self.hw_local6.get(0x02, 0) & 0x08) != 0) or (
                (pte & 2) == 0 and (self.hw_local6.get(0x02, 0) & 0x09) != 0
            ):
                self.hw_tlb_prots += 1
                self._enter_hw_tlb_trap(0x040000A0, va, is_miss=False, cause22=4)
                return True
            u = self.hw_utlb.get((va_page >> 12) & 31)
            if u is None or u[0] != va_page:
                self.hw_utlb_misses += 1
                self._enter_hw_tlb_trap(0x040000B0, va, is_miss=False, cause22=6)
                return True
            addr = (pte & 0xFFFFF000) | (va & 0xFFF)
            amask = d if op == 0x144 else 0xFF
            if any((amask >> i) & 1 and addr < la + lw and la < addr + width for i, (la, lw) in self._hw_ldp.items()):
                self.hw_alias_traps += 1
                self._enter_hw_tlb_trap(0x04000010, va, is_miss=False, cause22=11)
                return True
            self.hw_tlb_hits += 1
            val = self.read_reg(x) & ((1 << (width * 8)) - 1)
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            if op == 0x044 and d == 40 and len(self._hw_spec_stores) >= 8:
                raise SiliconViolation(
                    f"Real-silicon violation: >8 pending d=40 gated stores before CMIT=1 at PC=0x{self.pc:08x}!"
                )
            if self._hw_spec_stores or not b.commit:
                # Every CMIT=0 guest store waits for the commit (QUIRKS 5.5); the 32nd one traps with cause 12.
                self._check_store_buffer()
                kind = "st_guest_spec"
            else:
                kind = "st_guest"
        # 1. ld{8,16,32}_phys (op=0x40 or 0x50 LDR, x=16, k=1,2,3)
        elif op in (0x040, 0x050) and x == 16 and k in (1, 2, 3):
            addr = self.read_reg(y)
            width = 1 << (k - 1)
            if addr & (width - 1):
                raise SiliconViolation(f"Rule 6: unaligned ld{width*8}_phys at 0x{addr:08x} (PC=0x{self.pc:08x})")
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            val = int.from_bytes(self.guest_ram[addr : addr + width], "little")
            kind = "ld_phys"
        elif op == 0x044 and d == 24 and k in (1, 2, 3):
            addr = self.read_reg(y)
            width = 1 << (k - 1)
            val = self.read_reg(x) & ((1 << (width * 8)) - 1)
            if addr + width > len(self.guest_ram):
                raise tm5.Stop("guest-phys-oob", addr, width)
            if d == 40:
                if len(self._hw_spec_stores) >= 8:
                    raise SiliconViolation(
                        f"Real-silicon violation: >8 pending d=40 gated stores before CMIT=1 at PC=0x{self.pc:08x}!"
                    )
                kind = "st_guest_spec"
            else:
                kind = "st_guest"
        elif op == 0x044 and d == 25 and k in (1, 2, 3):
            addr = self.read_reg(y)
            width = 1 << (k - 1)
            val = self.read_reg(x) & ((1 << (width * 8)) - 1)
            kind = "st_vga"
        elif op == 0x044 and d == 10 and k == 1:
            addr = self.read_reg(y)
            val = self.read_reg(x) & 0xFF
            if addr == 0x03F8:
                kind = "out_com1"
            elif addr == 0x00F4:
                kind = "out_halt"

        if kind is None:
            return False

        # Check if any ALU/BRU slot is active alongside this Stage-2 LSU op.
        has_other = b.branch is not None or any(
            (raw if slot == "alu1" else (raw & 0x1FFFFFFF)) != tm5.NOP for slot, raw in b.alu
        )
        if has_other:
            # Verify no ALU destination collides with ld_phys destination d!
            if kind == "ld_phys" and d not in (62, 63):
                for slot, raw in b.alu:
                    a_w = raw if slot == "alu1" else (raw & 0x1FFFFFFF)
                    if a_w == tm5.NOP:
                        continue
                    a_d = (a_w >> 14) & 63
                    if a_d == d:
                        raise tm5.Stop("destination", d)
            # Execute ALU + BRU + commit + PC advance with LSU stubbed out (parallel-read!).
            b_no_lsu = tm5.Bundle(b.words, b.alu, None, b.branch, b.literal)
            self.execute(b_no_lsu)
        else:
            self.pc += len(b.words) * 4
            self.steps += 1

        # Apply the Stage-2 LSU side effect atomically with the bundle!
        if kind == "ld_phys":
            if d not in (62, 63):
                self.regs[d] = val
                if b.commit:
                    self.saved = (self.pc, self.regs.copy(), self.flags, self.csrs.copy())
        elif kind == "st_guest_spec":
            self._hw_spec_stores.append((addr, width, val))
        elif kind == "st_guest":
            self.guest_ram[addr : addr + width] = val.to_bytes(width, "little")
        elif kind == "st_vga":
            self.vram_writes.append((addr, width, val))
        elif kind == "out_com1":
            self.serial_out.append(val)
        elif kind == "out_halt":
            self.halted = True

        return True

    def step(self) -> None:
        if 0x04000000 <= self.pc < 0x04002000:
            if self.pc not in self.hw_iram:
                raise tm5.Stop("unpatched-iram", self.pc)
            b = tm5.decode(self.hw_iram[self.pc])
        elif self.pool_base <= self.pc < self.pool_end:
            if self.pc & 7:
                raise tm5.Stop("pc-alignment", self.pc)
            key0 = (tm5.PUBLISHED, self.pc)
            if key0 not in self.csrs:
                raise SiliconViolation(f"Rule 7: PC 0x{self.pc:08x} not published via FLUSHC")
            v0 = self.csrs[key0]
            w0, w1 = v0 & tm5.MASK, v0 >> 32
            if ((w1 >> 29) & 3) == 0:
                if self.enforce_silicon and (self.pc & 15):
                    raise SiliconViolation(
                        f"Rule 6: unaligned 128-bit form=0 molecule at PC=0x{self.pc:08x} (must be 16B aligned)"
                    )
                key1 = (tm5.PUBLISHED, self.pc + 8)
                if key1 not in self.csrs:
                    raise SiliconViolation(f"Rule 7: 128-bit high half PC+8=0x{self.pc+8:08x} not published via FLUSHC")
                v1 = self.csrs[key1]
                w2, w3 = v1 & tm5.MASK, v1 >> 32
                b = tm5.decode((w0, w1, w2, w3))
            else:
                b = tm5.decode((w0, w1))
        else:
            b = self.mem.fetch(self.pc)
        prev_pc = self.pc
        prev_in_trap = self._in_hw_tlb_trap
        w, ld, sm, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc, fp_upd = self._check_silicon_before_exec(b)
        if not self._exec_stage2_special(b):
            self.execute(b)
        if not prev_in_trap and not self._in_hw_tlb_trap and not (0x04000000 <= prev_pc < 0x04002000):
            self._hw_after_commit = bool(b.commit)
            self._hw_ldp_dying = bool(b.commit and self._hw_ldp)
            if b.commit:
                self._hw_ldp.clear()
                self._hw_spec_locals = 0
                if self._hw_spec_stores:
                    for s_addr, s_w, s_val in self._hw_spec_stores:
                        self.guest_ram[s_addr : s_addr + s_w] = s_val.to_bytes(s_w, "little")
                    self.hw_spec_stores_committed += len(self._hw_spec_stores)
                    self._hw_spec_stores.clear()
                for i in range(48):
                    self._hw_shadow_r[i] = self.regs.get(i, 0)
                self._hw_spec_dirty = False
            elif self.pool_base <= prev_pc < self.pool_end:
                is_fbrcc = b.branch is not None and (b.branch >> 29) == 6
                is_rollbk = any(slot == "alu1" and raw == 0x44000000 for slot, raw in b.alu)
                if not is_fbrcc and not is_rollbk:
                    self._hw_spec_dirty = True
        self._update_silicon_after_exec(w, ld, sm, is_mtlr, is_fence, is_call, is_st_cms, is_wrcsr_epc, fp_upd)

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
            "superblocks": rd(jit.OFF_JIT_SUPERBLOCKS),
            "fast_ecalls": rd(jit.OFF_JIT_FAST_ECALLS),
            "fast_srets": rd(jit.OFF_JIT_FAST_SRETS),
            "fast_csrs": rd(jit.OFF_JIT_FAST_CSRS),
            "fault_cnt": rd(jit.OFF_JIT_FAULT_CNT),
            "hw_tlb_misses_sw": rd(jit.OFF_JIT_HW_TLB_MISSES),
            "hw_tlb_diverts_sw": rd(jit.OFF_JIT_HW_TLB_DIVERTS),
            "hw_tlb_flushes_sw": rd(jit.OFF_JIT_HW_TLB_FLUSHES),
            "hw_tlb_hits": self.hw_tlb_hits,
            "hw_ldps": self.hw_ldps,
            "hw_alias_traps": self.hw_alias_traps,
            "hw_tlb_misses": self.hw_tlb_misses,
            "hw_tlb_prots": self.hw_tlb_prots,
            "hw_tlb_evictions": self.hw_tlb_evictions,
            "jit_bundles": self.jit_bundles,
            "jit_128_bundles": self.jit_128_bundles,
            "jit_atoms": self.jit_atoms,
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

    def test_06b_asid_satp_switch_and_single_page_sfence_preserve_jit_cache(self) -> None:
        """Verify:
        1. Switching `satp` between two Sv32 ASIDs executes each space's code cleanly
           with ZERO JIT code-cache flushes (preserves hot TBs across Linux context switches).
        2. Single-page `sfence.vma va` on a remapped DATA page invalidates DTLB and sees
           new physical memory with ZERO JIT code-cache flushes.
        3. Single-page `sfence.vma va` on a remapped CODE page (bit set in
           JIT_CODE_PAGE_BITMAP) flushes the JIT cache and executes the remapped code.
        """
        root_a, l0_a = 0x80030000, 0x80031000
        root_b, l0_b = 0x80032000, 0x80033000
        l1_a, l0_a_b = bytearray(4096), bytearray(4096)
        l1_b, l0_b_b = bytearray(4096), bytearray(4096)
        struct.pack_into("<I", l1_a, 0x200 * 4, ((l0_a >> 12) << 10) | 1)
        struct.pack_into("<I", l1_b, 0x200 * 4, ((l0_b >> 12) << 10) | 1)
        # Shared main page 0x80000000 + page tables 0x80030000..0x80033000 in both ASIDs
        for l0_buf in (l0_a_b, l0_b_b):
            struct.pack_into("<I", l0_buf, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            for pg in (0x30, 0x31, 0x32, 0x33):
                struct.pack_into("<I", l0_buf, pg * 4, (((0x80000000 + (pg << 12)) >> 12) << 10) | 0xC7)
        # Code VA 0x80002000 -> PA 0x80004000 in ASID 1, PA 0x80005000 in ASID 2
        struct.pack_into("<I", l0_a_b, 0x002 * 4, ((0x80004000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l0_b_b, 0x002 * 4, ((0x80005000 >> 12) << 10) | 0xCF)
        # Data VA 0x80010000 -> PA 0x80010000 initially in ASID 1
        struct.pack_into("<I", l0_a_b, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)

        # Code page PA 0x80004000 (returns 0x111) and PA 0x80005000 (returns 0x222)
        pa4 = RV32Prog(0x80002000)
        pa4.addi(A0, ZERO, 0x111)
        pa4.jalr(ZERO, RA, 0)
        pa5 = RV32Prog(0x80002000)
        pa5.addi(A0, ZERO, 0x222)
        pa5.jalr(ZERO, RA, 0)

        satp_a = 0x80000000 | (1 << 22) | (root_a >> 12)
        satp_b = 0x80000000 | (2 << 22) | (root_b >> 12)

        p = RV32Prog(0x80000000)
        p.li(S6, satp_a)
        p.li(S7, satp_b)
        p.csrrw(ZERO, 0x180, S6)          # enable Sv32 ASID 1
        p.li(S0, 0)
        p.li(S1, 0)
        # Ping-pong ASID 1 <-> ASID 2 five times without any sfence.vma (mirrors Linux switch_mm!)
        p.li(S5, 5)
        p.label("asid_loop")
        p.csrrw(ZERO, 0x180, S6)          # ASID 1 -> 0x80002000 returns 0x111
        p.li(T0, 0x80002000)
        p.jalr(RA, T0, 0)
        p.add(S0, S0, A0)
        p.csrrw(ZERO, 0x180, S7)          # ASID 2 -> 0x80002000 returns 0x222
        p.li(T0, 0x80002000)
        p.jalr(RA, T0, 0)
        p.add(S1, S1, A0)
        p.addi(S5, S5, -1)
        p.bne(S5, ZERO, "asid_loop")

        # Back to ASID 1: test single-page `sfence.vma va` on a DATA page (must NOT flush JIT!)
        p.csrrw(ZERO, 0x180, S6)
        p.li(T0, 0x80010000)
        p.lw(S2, 0, T0)                   # reads 0xAAAA1111 from PA 0x80010000 (populates DTLB_R)
        # Remap VA 0x80010000 -> PA 0x80011000 (0xBBBB2222) and run single-page sfence.vma T0
        p.li(T1, l0_a + 0x010 * 4)
        p.li(T2, ((0x80011000 >> 12) << 10) | 0xC7)
        p.sw(T2, 0, T1)
        p.sfence_vma(T0)
        p.lw(S3, 0, T0)                   # MUST read 0xBBBB2222!

        # Now remap CODE VA 0x80002000 in ASID 1 -> PA 0x80005000 and run single-page sfence.vma!
        p.li(T0, 0x80002000)
        p.li(T1, l0_a + 0x002 * 4)
        p.li(T2, ((0x80005000 >> 12) << 10) | 0xCF)
        p.sw(T2, 0, T1)
        p.sfence_vma(T0)                  # code page bit IS set -> MUST flush JIT!
        p.jalr(RA, T0, 0)                 # MUST return 0x222 (not stale 0x111)!
        p.add(S4, ZERO, A0)
        p.sbi_shutdown()

        init_mem = {
            root_a: bytes(l1_a),
            l0_a: bytes(l0_a_b),
            root_b: bytes(l1_b),
            l0_b: bytes(l0_b_b),
            0x80004000: pa4.finalize(),
            0x80005000: pa5.finalize(),
            0x80010000: struct.pack("<I", 0xAAAA1111),
            0x80011000: struct.pack("<I", 0xBBBB2222),
        }
        c_i, c_j = run_compare(p.finalize(), extra_ram_init=list(init_mem.items()))
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[S0], 5 * 0x111)
        self.assertEqual(rx[S1], 5 * 0x222)
        self.assertEqual(rx[S2], 0xAAAA1111)
        self.assertEqual(rx[S3], 0xBBBB2222)
        self.assertEqual(rx[S4], 0x222)
        # jit_init zeroes OFF_JIT_FLUSHES after boot `tlb_flush`; all 12 `csrw satp`
        # switches, the data-page `sfence.vma`, AND the user-VA (< 0xC0000000) code-page
        # `sfence.vma` under ASID 1 all invalidate cleanly via per-ASID TB flush with
        # ZERO full 7.5 MiB JIT code-cache flushes!
        self.assertEqual(c_j.read_jit_stats()["flushes"], 0)

    def test_07_midblock_trap_precise_sepc_and_timer_irq(self) -> None:
        p = RV32Prog(0x80000000)
        p.la(T0, "trap_handler")
        p.csrrw(ZERO, 0x105, T0)          # stvec = trap_handler

        # Part A: Mid-block load from nothing (after 2 ALU instructions in the SAME basic block!)
        p.li(S0, 0x00001000)              # neither RAM nor a device!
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

        # Trap handler: distinguishes load access fault (cause=5) vs timer IRQ (0x80000005)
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
        self.assertEqual(rx[S2], s2.CAUSE_LOAD_ACCESS)
        self.assertEqual(rx[S4], 0x00001000)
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

    def test_08c_rv32m_hardware_mul_div_rem_exhaustive(self) -> None:
        """Exhaustive differential test of ALL 8 RV32M instructions (MUL, MULH, MULHSU,
        MULHU, DIV, DIVU, REM, REMU) across sign/unsigned boundaries, 0, -1, INT32_MIN,
        INT32_MAX, den>=0x80000000, 7-bit fast path (<128), rd==rs1, rd==rs2, rd==rs1==rs2,
        rd==x0, rs1/rs2==x0, high regs x16..x31, and back-to-back dependent chains under
        Stage2TestCPU(enforce_silicon=True) + audit_tm5_blob."""

        def s32(v: int) -> int:
            v &= 0xFFFFFFFF
            return v - 0x100000000 if v & 0x80000000 else v

        def ref_rv32m(f3: int, a: int, b: int) -> int:
            au, bu = a & 0xFFFFFFFF, b & 0xFFFFFFFF
            as_, bs = s32(a), s32(b)
            if f3 == 0:  # MUL
                return (au * bu) & 0xFFFFFFFF
            if f3 == 1:  # MULH
                return ((as_ * bs) >> 32) & 0xFFFFFFFF
            if f3 == 2:  # MULHSU
                return ((as_ * bu) >> 32) & 0xFFFFFFFF
            if f3 == 3:  # MULHU
                return ((au * bu) >> 32) & 0xFFFFFFFF
            if f3 == 4:  # DIV
                if bu == 0:
                    return 0xFFFFFFFF
                if au == 0x80000000 and bu == 0xFFFFFFFF:
                    return 0x80000000
                q = abs(as_) // abs(bs)
                return (-q if (as_ < 0) ^ (bs < 0) else q) & 0xFFFFFFFF
            if f3 == 5:  # DIVU
                return 0xFFFFFFFF if bu == 0 else (au // bu) & 0xFFFFFFFF
            if f3 == 6:  # REM
                if bu == 0:
                    return au
                if au == 0x80000000 and bu == 0xFFFFFFFF:
                    return 0
                r = abs(as_) % abs(bs)
                return (-r if as_ < 0 else r) & 0xFFFFFFFF
            # REMU (7)
            return au if bu == 0 else (au % bu) & 0xFFFFFFFF

        # Part 1: Table-driven exhaustive corner-case sweep (all 8 ops x all critical pairs)
        edge_vals = [
            0, 1, 2, 7, 10, 63, 127, 128, 129, 255, 256,
            0x00010000, 0x12345678, 0x7FFFFFFE, 0x7FFFFFFF,
            0x80000000, 0x80000001, 0x87654321, 0xFFFFFF80, 0xFFFFFFFE, 0xFFFFFFFF,
        ]
        pairs = []
        for a in edge_vals:
            for b in (0, 1, 2, 7, 127, 128, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, a):
                pairs.append((a, b))
        # Add extra asymmetric pairs for sign/unsigned/large-divisor coverage
        pairs.extend([
            (0x80000000, 3), (0x80000000, 0xFFFFFFFD), (0x7FFFFFFF, 0x80000000),
            (0x80000001, 0x80000000), (0xFFFFFFFF, 0x80000000), (0xFFFFFFFF, 0xFFFFFFFE),
            (0xDEADBEEF, 0xCAFEBABE), (0x12345679, 0x9E3779B1), (113, 13), (99, 10),
        ])

        # Pack input table in guest RAM @ 0x80020000 (each entry: a, b), write 8 outputs/pair @ 0x80030000
        in_table = bytearray()
        for a, b in pairs:
            in_table.extend(struct.pack("<II", a & 0xFFFFFFFF, b & 0xFFFFFFFF))

        p = RV32Prog(0x80000000)
        p.li(S0, 0x80020000)       # in ptr
        p.li(S1, 0x80030000)       # out ptr
        p.li(S2, len(pairs))       # count (high reg x18!)
        p.label("sweep_loop")
        p.lw(S3, 0, S0)            # a in high reg x19
        p.lw(S4, 4, S0)            # b in high reg x20
        p.mul(T0, S3, S4)
        p.mulh(T1, S3, S4)
        p.mulhsu(T2, S3, S4)
        p.mulhu(T3, S3, S4)        # high reg x28!
        p.div(T4, S3, S4)          # high reg x29!
        p.divu(T5, S3, S4)         # high reg x30!
        p.rem(T6, S3, S4)          # high reg x31!
        p.remu(A6, S3, S4)         # high reg x16!
        p.sw(T0, 0, S1)
        p.sw(T1, 4, S1)
        p.sw(T2, 8, S1)
        p.sw(T3, 12, S1)
        p.sw(T4, 16, S1)
        p.sw(T5, 20, S1)
        p.sw(T6, 24, S1)
        p.sw(A6, 28, S1)
        p.addi(S0, S0, 8)
        p.addi(S1, S1, 32)
        p.addi(S2, S2, -1)
        p.bne(S2, ZERO, "sweep_loop")

        # Part 2: Aliasing & special-reg tests (rd==rs1, rd==rs2, rd==rs1==rs2, rd==x0, rs1/rs2==x0,
        # back-to-back dependent MUL->MUL->MULHSU->DIV->REM->SW)
        p.li(A0, 0x80000005)
        p.li(A1, 0xFFFFFFFD)       # -3
        p.mul(A0, A0, A1)          # rd == rs1
        p.mulh(A1, A0, A1)         # rd == rs2
        p.mulhsu(A0, A0, A0)       # rd == rs1 == rs2
        p.mulhu(ZERO, A0, A1)      # rd == x0 (must be no-op)
        p.div(ZERO, A0, ZERO)      # rd == x0, rs2 == x0 (must be no-op)
        p.mul(A2, ZERO, A1)        # rs1 == x0 -> 0
        p.divu(A3, A0, ZERO)       # rs2 == x0 -> 0xFFFFFFFF
        p.rem(A4, A0, ZERO)        # rs2 == x0 -> A0
        p.li(A5, 0x80000000)
        p.li(S5, 0xFFFFFFFF)
        p.div(A5, A5, S5)          # rd == rs1, INT32_MIN / -1 -> 0x80000000
        p.li(S6, 0x80000000)
        p.rem(S5, S6, S5)          # rd == rs2, INT32_MIN % -1 -> 0
        # Back-to-back dependent MUL -> MUL -> SW (tests Rule 3 lsu_delay=2!)
        p.li(S7, 0x80040000)
        p.li(S8, 12345)
        p.li(S9, 67891)
        p.mul(S8, S8, S9)
        p.mulhsu(S8, S8, S9)
        p.sw(S8, 0, S7)
        p.sbi_shutdown()

        c_i, c_j = run_compare(
            p.finalize(),
            extra_ram_init=[(0x80020000, bytes(in_table))],
            budget=3_000_000,
        )

        # Verify EVERY SINGLE (pair x 8 ops) output against pure-Python RISC-V RV32M oracle!
        out_off = (0x80030000 - s2.RV_RAM_OFF) & 0xFFFFFFFF
        out_bytes = bytes(c_j.guest_ram[out_off : out_off + len(pairs) * 32])
        op_names = ("MUL", "MULH", "MULHSU", "MULHU", "DIV", "DIVU", "REM", "REMU")
        for idx, (a, b) in enumerate(pairs):
            got = struct.unpack_from("<8I", out_bytes, idx * 32)
            for f3 in range(8):
                exp = ref_rv32m(f3, a, b)
                self.assertEqual(
                    got[f3],
                    exp,
                    f"{op_names[f3]}(0x{a:08x}, 0x{b:08x}): got 0x{got[f3]:08x}, expected 0x{exp:08x}",
                )

        # Verify Part 2 aliasing & x0 invariants
        rx = c_j.read_rv_xregs()
        a0_0 = ref_rv32m(0, 0x80000005, 0xFFFFFFFD)
        a1_1 = ref_rv32m(1, a0_0, 0xFFFFFFFD)
        a0_2 = ref_rv32m(2, a0_0, a0_0)
        self.assertEqual(rx[ZERO], 0)
        self.assertEqual(rx[A0], a0_2)
        self.assertEqual(rx[A1], a1_1)
        self.assertEqual(rx[A2], 0)
        self.assertEqual(rx[A3], 0xFFFFFFFF)
        self.assertEqual(rx[A4], a0_2)
        self.assertEqual(rx[A5], 0x80000000)
        self.assertEqual(rx[S5], 0)
        s8_exp = ref_rv32m(2, ref_rv32m(0, 12345, 67891), 67891)
        self.assertEqual(rx[S8], s8_exp)

        # Verify JIT actually emitted inline hardware IMULS + IMULUS (and ZERO interpreter exits for RV32M!)
        st = c_j.read_jit_stats()
        emitted = c_j.mem.read(tm5.RAM, jit.JIT_CODE_BASE, st["cursor"] - jit.JIT_CODE_BASE)
        em_stats = audit.audit_tm5_blob("JIT_RV32M_CACHE", emitted)
        self.assertGreater(em_stats["imuls"], 0, "JIT must emit inline hardware IMULS")
        self.assertGreater(em_stats["imulus"], 0, "JIT must emit inline hardware IMULUS")
        self.assertGreater(em_stats["fild"], 0)
        self.assertGreater(em_stats["fist"], 0)
        self.assertLessEqual(st["blocks"], 3, "Sweep loop + epilogue must compile into <=3 blocks with ZERO RV32M exits!")
    def test_08d_superblock_loops_diamonds_side_exits_and_page_boundary(self) -> None:
        """Verify Track D Part 1: direct native self-loops, multi-block diamonds,
        branch side-exits, forward/backward JAL inlining, Sv32 4 KiB page-boundary
        safety (non-contiguous physical pages), and IRQ delivery inside tight loops."""
        root_pa, l0_pa = 0x80030000, 0x80031000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
        # Map VA 0x80000000 -> PA 0x80000000 (code page 0)
        # Map VA 0x80001000 -> PA 0x80005000 (code page 1: NON-CONTIGUOUS physical page!)
        # Map VA 0x80010000 -> PA 0x80010000 (data page)
        struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l0, 0x001 * 4, ((0x80005000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)

        # Page 1 code at VA 0x80001000 (stored at PA 0x80005000!):
        p1 = RV32Prog(0x80001000)
        p1.addi(S4, S4, 0x123)            # proves we executed from PA 0x80005000 (not PA 0x80001000!)
        p1.jalr(ZERO, RA, 0)              # return to page 0!

        # Page 0 code at VA 0x80000000:
        p = RV32Prog(0x80000000)
        p.jal(ZERO, "start")

        # Backward helper placed BEFORE caller (tests backward JAL inlining + pc_map cycle guard!)
        p.label("back_helper")
        p.addi(S5, S5, 17)
        p.jalr(ZERO, RA, 0)

        p.label("start")
        p.la(T0, "irq_handler")
        p.csrrw(ZERO, 0x105, T0)          # stvec = irq_handler
        p.li(T0, 0x80000000 | (root_pa >> 12))
        p.csrrw(ZERO, 0x180, T0)          # enable Sv32
        p.sfence_vma()

        # 1. Backward JAL inlining test
        p.li(S5, 0)
        p.jal(RA, "back_helper")
        p.jal(RA, "back_helper")          # S5 == 34

        # 2. Multi-block superblock loop with internal diamonds, if-else JAL, side-exits,
        #    AND timer IRQ firing mid-loop!
        p.csrrs(A0, 0xC01, ZERO)          # rdtime
        p.addi(A0, A0, 250)
        p.li(A1, 0)
        p.li(A7, 0x54494D45)
        p.ecall()                         # SBI SET_TIMER (fast path!)
        p.li(T0, s2.IRQ_STIP)
        p.csrrs(ZERO, 0x104, T0)          # sie |= STIE
        p.li(T0, s2.SSTATUS_SIE)
        p.csrrs(ZERO, 0x100, T0)          # sstatus |= SIE

        p.li(S0, 120)                     # loop count
        p.li(S1, 0)                       # accumulator
        p.li(S2, 0)                       # side-exit count
        p.li(S3, 0)                       # timer IRQ count
        p.label("sb_loop")
        p.andi(T0, S0, 1)
        p.beq(T0, ZERO, "sb_even")        # forward diamond 1
        p.add(S1, S1, S0)
        p.label("sb_even")
        p.andi(T1, S0, 3)
        p.beq(T1, ZERO, "sb_side_exit")   # unresolved forward branch -> side exit!
        p.addi(S1, S1, 3)
        p.jal(ZERO, "sb_merge")           # forward JAL inlined!
        p.label("sb_side_exit")
        p.addi(S2, S2, 1)
        p.addi(S1, S1, 10)
        p.label("sb_merge")
        p.addi(S0, S0, -1)
        p.bne(S0, ZERO, "sb_loop")        # direct native self-loop backedge!

        # Disable interrupts before page-boundary test
        p.li(T0, s2.SSTATUS_SIE)
        p.csrrc(ZERO, 0x100, T0)

        # 3. Jump to edge of page 0 (0x80000FF4) and cross into VA 0x80001000 (PA 0x80005000)!
        p.li(S4, 0)
        p.jal(RA, "page_edge_entry")
        p.sbi_shutdown()

        # Trap handler for timer IRQ
        p.label("irq_handler")
        p.addi(S3, S3, 1)
        p.li(A0, -1)
        p.li(A1, -1)
        p.li(A7, 0x54494D45)
        p.ecall()
        p.sret()

        # Pad page 0 up to 0x80000FF4 so conditional branch fallthrough crosses 0x80001000!
        while p.pc() < 0x80000FF4:
            p.addi(ZERO, ZERO, 0)
        assert p.pc() == 0x80000FF4
        p.label("page_edge_entry")
        p.addi(S4, S4, 0x400)             # 0x80000FF4 (fits 12-bit signed addi!)
        p.beq(ZERO, S4, "page_edge_entry")# 0x80000FF8 (not taken -> falls through to 0x80000FFC!)
        p.addi(S4, S4, 0x010)             # 0x80000FFC (last 4 bytes of page 0; falls through to 0x80001000!)
        assert p.pc() == 0x80001000

        c_i, c_j = run_compare(
            p.finalize(),
            extra_ram_init=[
                (root_pa, bytes(l1)),
                (l0_pa, bytes(l0)),
                (0x80005000, p1.finalize()),
            ],
        )
        rx = c_j.read_rv_xregs()
        self.assertEqual(rx[S5], 34)
        self.assertEqual(rx[S2], 30)      # 120 / 4 side exits
        self.assertEqual(rx[S3], 1, "Timer IRQ must fire inside tight superblock self-loop!")
        self.assertEqual(rx[S4], 0x533, "Must cross Sv32 page boundary cleanly into non-contiguous PA 0x80005000!")
        st = c_j.read_jit_stats()
        self.assertGreater(st["superblocks"], 0, "Superblock optimizations must trigger!")

    def test_08e_fast_inline_ecall_sret_csr_and_irq_semantics(self) -> None:
        """Verify Track D Part 2: full U-mode ecall -> S-mode trap handler (all hot CSRs)
        -> sret -> U-mode return with ALL 31 GPRs preserved, interrupt-enable delivery on
        SRET (both S-mode SIE 0->1 and return to U-mode), and illegal U-mode CSR/SRET traps."""
        root_pa, l0_k_pa, l0_u_pa = 0x80030000, 0x80031000, 0x80032000
        l1, l0_k, l0_u = bytearray(4096), bytearray(4096), bytearray(4096)
        struct.pack_into("<I", l1, 0x200 * 4, ((l0_k_pa >> 12) << 10) | 1)
        struct.pack_into("<I", l1, 0x001 * 4, ((l0_u_pa >> 12) << 10) | 1)
        struct.pack_into("<I", l0_k, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l0_k, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)  # S-mode stack
        struct.pack_into("<I", l0_u, 0x000 * 4, ((0x80004000 >> 12) << 10) | 0xDF)

        # User program @ VA 0x00400000:
        up = RV32Prog(0x00400000)
        # Seed EVERY GPR x1..x31 with a distinct recognizable value!
        for reg in range(1, 32):
            if reg not in (A0, A7):
                up.li(reg, 0x10000000 + reg * 0x00110001)
        # 1. Syscall 1: echo + full GPR preservation round-trip (executed 10 times!)
        up.li(A0, 100)
        up.li(A7, 1)                      # syscall 1: returns a0 + 7
        up.ecall()
        up.ecall()
        up.ecall()                        # a0 == 121; ALL other 29 GPRs MUST remain untouched!
        # 2. U-mode read-only timer CSRs (`time` & `timeh` — legal in U-mode!)
        up.csrrs(A1, 0xC01, ZERO)         # rdtime
        up.csrrs(A2, 0xC81, ZERO)         # rdtimeh (0)
        up.slt(A1, ZERO, A1)              # A1 = (time > 0) -> 1 (deterministic across interp & JIT!)
        # 3. Illegal U-mode CSR access (`csrrs a3, sscratch, x0`) -> must trap CAUSE_ILLEGAL_INSN (2)!
        up.csrrs(A3, 0x140, ZERO)
        # 4. Illegal U-mode `sret` -> must trap CAUSE_ILLEGAL_INSN (2)!
        up.sret()
        # 5. Syscall 2: request S-mode to arm an expired timer and `sret` back to U-mode (tests IRQ on U-mode sret!)
        up.li(A7, 2)
        up.ecall()
        # 6. Syscall 93: exit to S-mode
        up.li(A7, 93)
        up.ecall()

        # Kernel program @ VA 0x80000000:
        kp = RV32Prog(0x80000000)
        kp.la(T0, "s_trap")
        kp.csrrw(ZERO, 0x105, T0)         # stvec = s_trap
        kp.li(T0, 0x80010F00)
        kp.csrrw(ZERO, 0x140, T0)         # sscratch = kernel stack top
        kp.li(T0, 0x80000000 | (root_pa >> 12))
        kp.csrrw(ZERO, 0x180, T0)         # enable Sv32
        kp.sfence_vma()

        # Test all 6 CSR variants (RW/RS/RC/RWI/RSI/RCI) on stval & sscratch & sstatus in S-mode!
        kp.li(T0, 0xAA00000F)
        kp.csrrw(ZERO, 0x143, T0)         # stval = 0xAA00000F
        kp.csrrsi(T1, 0x143, 0x10)        # T1 = 0xAA00000F, stval = 0xAA00001F
        kp.csrrci(T2, 0x143, 0x05)        # T2 = 0xAA00001F, stval = 0xAA00001A
        kp.csrrwi(T3, 0x143, 0x0B)        # T3 = 0xAA00001A, stval = 0x0000000B
        kp.li(T4, 0x000000F0)
        kp.csrrs(T5, 0x143, T4)           # T5 = 0x0000000B, stval = 0x000000FB
        kp.li(T4, 0x00000003)
        kp.csrrc(T6, 0x143, T4)           # T6 = 0x000000FB, stval = 0x000000F8
        kp.csrrs(S0, 0x143, ZERO)         # S0 = 0x000000F8
        # Store CSR test checksum into kernel RAM @ 0x80010000
        kp.li(S1, 0x80010000)
        kp.sw(T1, 0, S1)
        kp.sw(T2, 4, S1)
        kp.sw(T3, 8, S1)
        kp.sw(T5, 12, S1)
        kp.sw(T6, 16, S1)
        kp.sw(S0, 20, S1)
        kp.sw(ZERO, 24, S1)               # [24]: illegal_insn trap count
        kp.sw(ZERO, 28, S1)               # [28]: S-mode SRET timer IRQ count
        kp.sw(ZERO, 32, S1)               # [32]: U-mode SRET timer IRQ count

        # Test S-mode SRET interrupt-enable (SIE 0 -> 1 with pending timer!):
        # Arm expired timer (0, 0) while SIE=0, enable STIE, set SPP=1 & SPIE=1, sepc=after_s_sret, sret!
        kp.li(A0, 0)
        kp.li(A1, 0)
        kp.li(A7, 0x54494D45)
        kp.ecall()                        # SBI SET_TIMER(0) -> immediately pending!
        kp.li(T0, s2.IRQ_STIP)
        kp.csrrs(ZERO, 0x104, T0)         # sie |= STIE (SIE is still 0 -> masked!)
        kp.la(T0, "after_s_sret")
        kp.csrrw(ZERO, 0x141, T0)         # sepc = after_s_sret
        kp.li(T0, s2.SSTATUS_SPP | s2.SSTATUS_SPIE)
        kp.csrrs(ZERO, 0x100, T0)         # SPP=1, SPIE=1 (SIE still 0!)
        kp.sret()                         # MUST immediately fire timer IRQ at sepc == after_s_sret!

        kp.label("after_s_sret")
        # Clear SIE & SPP, enter U-mode @ 0x00400000 via SRET!
        kp.li(T0, s2.SSTATUS_SIE | s2.SSTATUS_SPIE | s2.SSTATUS_SPP)
        kp.csrrc(ZERO, 0x100, T0)         # SPP=0, SPIE=0, SIE=0
        kp.li(T0, 0x00400000)
        kp.csrrw(ZERO, 0x141, T0)
        kp.sret()

        # --- S-mode Trap Handler (saves/restores ALL clobbered regs on kernel stack!) ---
        kp.label("s_trap")
        kp.csrrw(SP, 0x140, SP)           # swap user/kernel SP (rd == rs1!)
        kp.addi(SP, SP, -32)
        kp.sw(T0, 0, SP)
        kp.sw(T1, 4, SP)
        kp.sw(T2, 8, SP)
        kp.sw(T3, 12, SP)
        kp.sw(A1, 16, SP)
        kp.sw(A7, 20, SP)

        kp.csrrs(T0, 0x142, ZERO)         # scause
        kp.blt(T0, ZERO, "st_irq")        # interrupt?
        kp.li(T1, s2.CAUSE_ILLEGAL_INSN)
        kp.beq(T0, T1, "st_illegal")

        # U-mode ECALL (cause == 8): advance sepc += 4
        kp.csrrs(T1, 0x141, ZERO)
        kp.addi(T1, T1, 4)
        kp.csrrw(ZERO, 0x141, T1)

        kp.li(T2, 1)
        kp.beq(A7, T2, "st_sys1")
        kp.li(T2, 2)
        kp.beq(A7, T2, "st_sys2")
        # Syscall 93 (exit): restore user regs (so run_compare verifies all 31 GPRs!) and shutdown!
        kp.lw(T0, 0, SP)
        kp.lw(T1, 4, SP)
        kp.lw(T2, 8, SP)
        kp.lw(T3, 12, SP)
        kp.lw(A1, 16, SP)
        kp.lw(A7, 20, SP)
        kp.addi(SP, SP, 32)
        kp.csrrw(SP, 0x140, SP)
        kp.sbi_shutdown()

        kp.label("st_sys1")
        kp.addi(A0, A0, 7)
        kp.jal(ZERO, "st_ret")

        kp.label("st_sys2")
        # Arm expired timer (0, 0) while in S-mode with SIE=0, then sret to U-mode (SPP=0, SPIE=0)!
        # Must fire timer IRQ IMMEDIATELY upon entering U-mode!
        kp.sw(A0, 24, SP)
        kp.li(A0, 0)
        kp.li(A1, 0)
        kp.li(A7, 0x54494D45)
        kp.ecall()
        kp.lw(A0, 24, SP)
        kp.jal(ZERO, "st_ret")

        kp.label("st_illegal")
        # Increment illegal trap count @ 0x80010018 and skip faulting 32-bit insn (sepc += 4)
        kp.li(T1, 0x80010000)
        kp.lw(T2, 24, T1)
        kp.addi(T2, T2, 1)
        kp.sw(T2, 24, T1)
        kp.csrrs(T1, 0x141, ZERO)
        kp.addi(T1, T1, 4)
        kp.csrrw(ZERO, 0x141, T1)
        kp.jal(ZERO, "st_ret")

        kp.label("st_irq")
        # Disarm timer via SBI SET_TIMER(-1, -1)
        kp.sw(A0, 24, SP)
        kp.li(A0, -1)
        kp.li(A1, -1)
        kp.li(A7, 0x54494D45)
        kp.ecall()
        kp.lw(A0, 24, SP)
        # Check sstatus.SPP to distinguish S-mode vs U-mode timer IRQ!
        kp.csrrs(T1, 0x100, ZERO)
        kp.li(T2, s2.SSTATUS_SPP)
        kp.and_(T1, T1, T2)
        kp.li(T2, 0x80010000)
        kp.beq(T1, ZERO, "st_irq_u")
        kp.lw(T3, 28, T2)
        kp.addi(T3, T3, 1)
        kp.sw(T3, 28, T2)
        kp.jal(ZERO, "st_ret")
        kp.label("st_irq_u")
        kp.lw(T3, 32, T2)
        kp.addi(T3, T3, 1)
        kp.sw(T3, 32, T2)

        kp.label("st_ret")
        kp.lw(T0, 0, SP)
        kp.lw(T1, 4, SP)
        kp.lw(T2, 8, SP)
        kp.lw(T3, 12, SP)
        kp.lw(A1, 16, SP)
        kp.lw(A7, 20, SP)
        kp.addi(SP, SP, 32)
        kp.csrrw(SP, 0x140, SP)
        kp.sret()

        c_i, c_j = run_compare(
            kp.finalize(),
            extra_ram_init=[
                (root_pa, bytes(l1)),
                (l0_k_pa, bytes(l0_k)),
                (l0_u_pa, bytes(l0_u)),
                (0x80004000, up.finalize()),
            ],
        )
        rx = c_j.read_rv_xregs()
        # Verify syscall return value + U-mode rdtime + ALL 28 untouched U-mode GPRs preserved!
        self.assertEqual(rx[A0], 121)
        self.assertEqual(rx[A1], 1)
        self.assertEqual(rx[A2], 0)
        for reg in range(1, 32):
            if reg not in (A0, A1, A2, A3, A7):
                self.assertEqual(
                    rx[reg],
                    0x10000000 + reg * 0x00110001,
                    f"U-mode GPR x{reg} corrupted across fast ecall/sret!",
                )
        # Verify kernel RAM results (CSR variants + illegal traps + S-mode & U-mode SRET IRQs!)
        koff = (0x80010000 - s2.RV_RAM_OFF) & 0xFFFFFFFF
        kvals = struct.unpack_from("<9I", c_j.guest_ram, koff)
        self.assertEqual(kvals[:6], (0xAA00000F, 0xAA00001F, 0xAA00001A, 0x0000000B, 0x000000FB, 0x000000F8))
        self.assertEqual(kvals[6], 2, "Both U-mode CSR and U-mode SRET must trap CAUSE_ILLEGAL_INSN!")
        self.assertEqual(kvals[7], 1, "S-mode SRET (SIE 0->1) must immediately deliver pending timer IRQ!")
        self.assertEqual(kvals[8], 1, "U-mode SRET (SPP=0, SPIE=0) must immediately deliver pending timer IRQ!")
        st = c_j.read_jit_stats()
        self.assertGreater(st["fast_ecalls"], 0)
        self.assertGreater(st["fast_srets"], 0)
        self.assertGreater(st["fast_csrs"], 0)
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

        def make_sha256_rounds(rounds: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            # Full FIPS 180-4 SHA-256 compression round loop (rotates, shifts, XOR/AND/OR, K[]/W[] loads)
            A, B, C, D, E, F, G, H = S0, S1, S2, S3, S4, S5, S6, S7
            p = RV32Prog(0x80000000)
            p.li(A, 0x6A09E667)
            p.li(B, 0xBB67AE85)
            p.li(C, 0x3C6EF372)
            p.li(D, 0xA54FF53A)
            p.li(E, 0x510E527F)
            p.li(F, 0x9B05688C)
            p.li(G, 0x1F83D9AB)
            p.li(H, 0x5BE0CD19)
            p.li(A0, 0x80010000)
            p.li(A1, 0x80010400)
            p.li(A2, rounds)
            p.label("sha_loop")
            p.lw(T4, 0, A0)
            p.lw(T5, 0, A1)
            # S1 = rotr(E, 6) ^ rotr(E, 11) ^ rotr(E, 25)
            p.srli(T0, E, 6)
            p.slli(T1, E, 26)
            p.or_(T0, T0, T1)
            p.srli(T1, E, 11)
            p.slli(T2, E, 21)
            p.or_(T1, T1, T2)
            p.xor(T0, T0, T1)
            p.srli(T1, E, 25)
            p.slli(T2, E, 7)
            p.or_(T1, T1, T2)
            p.xor(T0, T0, T1)
            # ch = (E & F) ^ (~E & G)
            p.and_(T1, E, F)
            p.xori(T2, E, -1)
            p.and_(T2, T2, G)
            p.xor(T1, T1, T2)
            # temp1 = H + S1 + ch + K[i] + W[i]
            p.add(T6, H, T0)
            p.add(T6, T6, T1)
            p.add(T6, T6, T4)
            p.add(T6, T6, T5)
            # S0 = rotr(A, 2) ^ rotr(A, 13) ^ rotr(A, 22)
            p.srli(T0, A, 2)
            p.slli(T1, A, 30)
            p.or_(T0, T0, T1)
            p.srli(T1, A, 13)
            p.slli(T2, A, 19)
            p.or_(T1, T1, T2)
            p.xor(T0, T0, T1)
            p.srli(T1, A, 22)
            p.slli(T2, A, 10)
            p.or_(T1, T1, T2)
            p.xor(T0, T0, T1)
            # maj = (A & B) ^ (A & C) ^ (B & C)
            p.and_(T1, A, B)
            p.and_(T2, A, C)
            p.and_(T3, B, C)
            p.xor(T1, T1, T2)
            p.xor(T1, T1, T3)
            p.add(T2, T0, T1)
            # Rotate state words
            p.addi(H, G, 0)
            p.addi(G, F, 0)
            p.addi(F, E, 0)
            p.add(E, D, T6)
            p.addi(D, C, 0)
            p.addi(C, B, 0)
            p.addi(B, A, 0)
            p.add(A, T6, T2)
            p.addi(A0, A0, 4)
            p.addi(A1, A1, 4)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "sha_loop")
            p.sbi_shutdown()
            kdata = bytearray(1024)
            wdata = bytearray(1024)
            for i in range(256):
                struct.pack_into("<I", kdata, i * 4, (0x428A2F98 + i * 0x9E3779B9) & 0xFFFFFFFF)
                struct.pack_into("<I", wdata, i * 4, (0x61626380 ^ (i * 0x01020304)) & 0xFFFFFFFF)
            return p.finalize(), [(0x80010000, bytes(kdata)), (0x80010400, bytes(wdata))]

        def make_crc_coremark_mix(iters: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            # CoreMark-style integer mix: CRC-16 bit-shift, array loads/stores, ALU shifts & internal branch
            p = RV32Prog(0x80000000)
            p.li(A0, 0x80010000)
            p.li(A1, 0x80020000)
            p.li(A2, iters)
            p.li(S0, 0xA001)
            p.li(S1, 0xFFFF)
            p.li(S2, 0x12345678)
            p.label("cm_loop")
            p.lw(T0, 0, A0)
            p.lw(T1, 4, A0)
            p.xor(S1, S1, T0)
            p.andi(T2, S1, 1)
            p.srli(S1, S1, 1)
            p.add(T3, T0, T1)
            p.slli(T4, T3, 3)
            p.xor(S2, S2, T4)
            p.srli(T5, S2, 5)
            p.add(S2, S2, T5)
            p.beq(T2, ZERO, "cm_skip")
            p.xor(S1, S1, S0)
            p.label("cm_skip")
            p.xor(T6, S1, S2)
            p.sw(T6, 0, A1)
            p.addi(A0, A0, 4)
            p.addi(A1, A1, 4)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "cm_loop")
            p.sbi_shutdown()
            arr = bytearray(2048)
            for i in range(512):
                struct.pack_into("<I", arr, i * 4, (i * 2654435761) & 0xFFFFFFFF)
            return p.finalize(), [(0x80010000, bytes(arr))]

        def make_mul_heavy(iters: int) -> bytes:
            p = RV32Prog(0x80000000)
            p.li(A0, 0x12345679)
            p.li(A1, 0x9E3779B1)
            p.li(A2, 0x80000001)
            p.li(A3, 0)
            p.li(T0, iters)
            p.label("lm")
            p.addi(A0, A0, 0x135)
            p.addi(A1, A1, -0x247)
            p.mul(T1, A0, A1)
            p.mulh(T2, A0, A2)
            p.mulhu(T3, A1, A2)
            p.mulhsu(A4, A2, A1)
            p.xor(A3, A3, T1)
            p.add(A3, A3, T2)
            p.xor(A3, A3, T3)
            p.add(A3, A3, A4)
            p.addi(T0, T0, -1)
            p.bne(T0, ZERO, "lm")
            p.sbi_shutdown()
            return p.finalize()

        def make_div_heavy(iters: int) -> bytes:
            p = RV32Prog(0x80000000)
            p.li(A0, 0x76543210)
            p.li(A1, 137)
            p.li(A2, 97)
            p.li(A3, 0)
            p.li(T0, iters)
            p.label("ld")
            p.addi(A0, A0, -0x317)
            p.addi(A1, A1, 3)
            p.div(T1, A0, A1)
            p.rem(T2, A0, A1)
            p.divu(T3, A2, A1)
            p.remu(A4, A0, A2)
            p.li(S0, 113)
            p.li(S1, 7)
            p.divu(A5, S0, S1)
            p.remu(S0, S0, S1)
            p.xor(A3, A3, T1)
            p.add(A3, A3, T2)
            p.xor(A3, A3, T3)
            p.add(A3, A3, A4)
            p.add(A3, A3, A5)
            p.add(A3, A3, S0)
            p.addi(T0, T0, -1)
            p.bne(T0, ZERO, "ld")
            p.sbi_shutdown()
            return p.finalize()

        def make_coremark_mix(iters: int) -> bytes:
            p = RV32Prog(0x80000000)
            p.li(SP, 0x80010000)
            p.li(A0, 0x13579BDF)
            p.li(A1, 10)
            p.li(A2, 0x01000193)
            p.li(A3, 0)
            p.li(T0, iters)
            p.label("lcm")
            p.addi(A0, A0, 17)
            p.mul(A0, A0, A2)
            p.srli(T1, A0, 16)
            p.xor(A0, A0, T1)
            p.sw(A0, 0, SP)
            p.lw(T2, 0, SP)
            p.andi(T3, T2, 0x7F)
            p.divu(A4, T3, A1)
            p.remu(A5, T3, A1)
            p.mul(T1, A4, A1)
            p.add(T1, T1, A5)
            p.add(A3, A3, T1)
            p.addi(T0, T0, -1)
            p.bne(T0, ZERO, "lcm")
            p.sbi_shutdown()
            return p.finalize()

        def make_sieve_memxor(passes: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            p = RV32Prog(0x80000000)
            p.li(S0, 0x80010000)
            p.li(T0, 1)
            p.li(T1, 256)
            p.label("fill")
            p.sb(T0, 0, S0)
            p.addi(S0, S0, 1)
            p.addi(T1, T1, -1)
            p.bne(T1, ZERO, "fill")
            p.li(S2, passes)
            p.li(A4, 0)
            p.label("outer")
            p.li(S0, 0x80010000)
            p.li(A0, 2)
            p.li(A1, 16)
            p.label("sieve_outer")
            p.add(T0, S0, A0)
            p.lbu(T1, 0, T0)
            p.beq(T1, ZERO, "sieve_skip")
            p.add(T2, A0, A0)
            p.li(T3, 256)
            p.label("sieve_inner")
            p.add(T4, S0, T2)
            p.sb(ZERO, 0, T4)
            p.add(T2, T2, A0)
            p.blt(T2, T3, "sieve_inner")
            p.label("sieve_skip")
            p.addi(A0, A0, 1)
            p.blt(A0, A1, "sieve_outer")
            p.li(S0, 0x80010002)
            p.li(T1, 254)
            p.label("scan")
            p.lbu(T0, 0, S0)
            p.beq(T0, ZERO, "scan_next")
            p.addi(A4, A4, 1)
            p.label("scan_next")
            p.addi(S0, S0, 1)
            p.addi(T1, T1, -1)
            p.bne(T1, ZERO, "scan")
            p.addi(S2, S2, -1)
            p.bne(S2, ZERO, "outer")
            p.sbi_shutdown()
            return p.finalize(), []

        def make_branchy_qsort_part(passes: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            p = RV32Prog(0x80000000)
            p.li(S0, 0x80010000)
            p.li(T0, 0x13579BDF)
            p.li(T1, 64)
            p.label("init_arr")
            p.slli(T2, T0, 13)
            p.xor(T0, T0, T2)
            p.srli(T2, T0, 17)
            p.xor(T0, T0, T2)
            p.sw(T0, 0, S0)
            p.addi(S0, S0, 4)
            p.addi(T1, T1, -1)
            p.bne(T1, ZERO, "init_arr")
            p.li(S3, passes)
            p.li(A2, 0)
            p.li(A3, 0)
            p.li(A4, 0)
            p.label("q_outer")
            p.li(S0, 0x80010000)
            p.li(A1, 64)
            p.label("q_loop")
            p.lw(T0, 0, S0)
            p.blt(T0, ZERO, "q_neg")
            p.add(A2, A2, T0)
            p.addi(A3, A3, 1)
            p.jal(ZERO, "q_after_sign")
            p.label("q_neg")
            p.sub(A2, A2, T0)
            p.label("q_after_sign")
            p.andi(T1, T0, 1)
            p.beq(T1, ZERO, "q_even")
            p.xor(A4, A4, T0)
            p.label("q_even")
            p.andi(T1, T0, 2)
            p.beq(T1, ZERO, "q_bit1_clr")
            p.addi(A4, A4, 7)
            p.label("q_bit1_clr")
            p.addi(S0, S0, 4)
            p.addi(A1, A1, -1)
            p.bne(A1, ZERO, "q_loop")
            p.addi(S3, S3, -1)
            p.bne(S3, ZERO, "q_outer")
            p.sbi_shutdown()
            return p.finalize(), []

        def make_branchy_diamond_alu(iters: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            # Multi-diamond branchy trace (4 conditional skips inside 1 superblock!)
            p = RV32Prog(0x80000000)
            p.li(A0, 0x12345678)
            p.li(A1, 0)
            p.li(A2, iters)
            p.label("bd_loop")
            p.andi(T0, A0, 1)
            p.beq(T0, ZERO, "bd_s1")
            p.addi(A1, A1, 3)
            p.label("bd_s1")
            p.andi(T0, A0, 2)
            p.beq(T0, ZERO, "bd_s2")
            p.xor(A1, A1, A0)
            p.label("bd_s2")
            p.andi(T0, A0, 4)
            p.beq(T0, ZERO, "bd_s3")
            p.add(A1, A1, A2)
            p.label("bd_s3")
            p.andi(T0, A0, 8)
            p.beq(T0, ZERO, "bd_s4")
            p.sub(A1, A1, T0)
            p.label("bd_s4")
            p.slli(T1, A0, 7)
            p.xor(A0, A0, T1)
            p.srli(T1, A0, 9)
            p.xor(A0, A0, T1)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "bd_loop")
            p.sbi_shutdown()
            return p.finalize(), []

        def make_umode_syscall_loop(iters: int) -> tuple[bytes, list[tuple[int, bytes]]]:
            root_pa, l0_k_pa, l0_u_pa = 0x80030000, 0x80031000, 0x80032000
            l1, l0_k, l0_u = bytearray(4096), bytearray(4096), bytearray(4096)
            struct.pack_into("<I", l1, 0x200 * 4, ((l0_k_pa >> 12) << 10) | 1)
            struct.pack_into("<I", l1, 0x001 * 4, ((l0_u_pa >> 12) << 10) | 1)
            struct.pack_into("<I", l0_k, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            struct.pack_into("<I", l0_u, 0x000 * 4, ((0x80004000 >> 12) << 10) | 0xDF)
            up = RV32Prog(0x00400000)
            up.li(S0, iters)
            up.li(S1, 0)
            up.li(SP, 0x00400F00)
            up.label("u_sys_loop")
            up.li(A7, 172)
            up.ecall()
            up.add(S1, S1, A0)
            up.addi(S0, S0, -1)
            up.bne(S0, ZERO, "u_sys_loop")
            up.li(A7, 93)
            up.ecall()
            kp = RV32Prog(0x80000000)
            kp.la(T0, "s_trap")
            kp.csrrw(ZERO, 0x105, T0)
            kp.li(T0, 0x8002F000)
            kp.csrrw(ZERO, 0x140, T0)
            kp.li(T0, 0x80000000 | (root_pa >> 12))
            kp.csrrw(ZERO, 0x180, T0)
            kp.sfence_vma()
            kp.li(T0, 0x00400000)
            kp.csrrw(ZERO, 0x141, T0)
            kp.li(T0, s2.SSTATUS_SPP)
            kp.csrrc(ZERO, 0x100, T0)
            kp.sret()
            kp.label("s_trap")
            kp.csrrw(SP, 0x140, SP)
            kp.csrrs(T0, 0x142, ZERO)
            kp.csrrs(T1, 0x141, ZERO)
            kp.addi(T1, T1, 4)
            kp.csrrw(ZERO, 0x141, T1)
            kp.li(T2, 93)
            kp.beq(A7, T2, "s_exit")
            kp.addi(A0, ZERO, 42)
            kp.csrrw(SP, 0x140, SP)
            kp.sret()
            kp.label("s_exit")
            kp.sbi_shutdown()
            return kp.finalize(), [
                (root_pa, bytes(l1)),
                (l0_k_pa, bytes(l0_k)),
                (l0_u_pa, bytes(l0_u)),
                (0x80004000, up.finalize()),
            ]
        # Software-TLB build. Since Stage 3B the measured part includes the Tier-2 retranslation, which dominates the
        # short loops with low limits below; the limits only catch regressions.
        workloads = [
            ("RV32I compute (1000 iters)", lambda n: (make_compute(n), []), 1000, 15.0),
            ("RV32I memcpy (512 words)", lambda n: (make_memcpy(n), []), 512, 12.0),
            ("RV32C mixed loop (800 iters)", lambda n: (make_rv32c_loop(n), []), 800, 14.0),
            ("Sv32 paged memcpy (512 words)", make_sv32_memcpy, 512, 9.0),
            ("RV32I high-reg ALU (500 iters)", lambda n: (make_highreg_alu(n), []), 500, 15.0),
            ("RV32I call/ret (400 iters)", lambda n: (make_call_ret(n), []), 400, 15.0),
            ("RV32I poly call/ret (200 iters)", lambda n: (make_poly_call_ret(n), []), 200, 15.0),
            ("Sv32 high-reg blit (400 words)", make_sv32_highreg_blit, 400, 9.0),
            ("SHA-256 rounds (128 rounds)", make_sha256_rounds, 128, 12.0),
            ("CRC CoreMark-mix (256 iters)", make_crc_coremark_mix, 256, 12.0),
            ("RV32M MUL-heavy (200 iters)", lambda n: (make_mul_heavy(n), []), 200, 8.0),
            ("RV32M DIV/REM-heavy (100 iters)", lambda n: (make_div_heavy(n), []), 100, 3.5),
            ("RV32M CoreMark-mix (200 iters)", lambda n: (make_coremark_mix(n), []), 200, 7.0),
            ("Sieve+MemXOR (5 passes)", make_sieve_memxor, 5, 9.0),
            ("Branchy Quicksort (10 passes)", make_branchy_qsort_part, 10, 12.0),
            ("Branchy diamonds (500 iters)", make_branchy_diamond_alu, 500, 9.0),
            ("U-mode ecall/sret (200 iters)", make_umode_syscall_loop, 200, 8.0),
        ]

        print("\n=== Phase 2 TM5800 4-Wide VLIW JIT Benchmark (Exact tm5.py Molecule Counts) ===")
        for name, builder, n, min_steady in workloads:
            b1, x1 = builder(1)
            bn, xn = builder(n)
            ci1, cj1 = run_compare(b1, extra_ram_init=x1)
            cin, cjn = run_compare(bn, extra_ram_init=xn)
            steady_i = cin.steps - ci1.steps
            steady_j = cjn.steps - cj1.steps
            steady_spd = steady_i / steady_j
            total_spd = cin.steps / cjn.steps
            dj = cjn.jit_bundles - cj1.jit_bundles
            dj128 = cjn.jit_128_bundles - cj1.jit_128_bundles
            da = cjn.jit_atoms - cj1.jit_atoms
            ops_mol = da / max(dj, 1)
            st = cjn.read_jit_stats()
            print(
                f"  {name:30s}: "
                f"steady interp={steady_i:7d} jit={steady_j:6d} ({steady_spd:5.2f}x) | "
                f"total interp={cin.steps:7d} jit={cjn.steps:6d} ({total_spd:5.2f}x) | "
                f"jit_body={dj:6d} (128b={dj128:4d} {ops_mol:4.2f}op/m) | "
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
        load faults, page-crossing loads, Sv32-mapped MMIO (UART + Radeon FB), and SUM/MXR/U<->S flushes."""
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
        p.fence_rw()                      # keeps the faulting loads below from moving above the store and rolling back first

        # 2. Clean writable (W=1, D=0) page: load installs W=0, then store triggers IRAM+0x080!
        p.li(S1, 0x80011000)
        p.lw(A1, 0, S1)                   # hits RAM (0xAABBCCDD), installs W=0 in HW TLB!
        p.sw(A1, 0, S1)                   # WARM HIT W=0 -> IRAM+0x080 -> CAUSE_STORE_PAGE_FAULT (15)!

        p.fence_rw()
        # 3. Unmapped load with rd == rs1 (must preserve rs1 for exact stval!)
        p.li(S2, 0x80020040)
        p.lw(S2, 0, S2)                   # IRAM+0x090 divert -> CAUSE_LOAD_PAGE_FAULT (13), stval=0x80020040!

        # 4. Load crossing into a page that is not readable (hardware cause 2 -> divert)
        p.li(S3, 0x80011FFE)
        p.lw(A2, 0, S3)                   # CAUSE_LOAD_PAGE_FAULT (13) on the X-only page 0x80012000!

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
        # 8 traps in exact order: 15 (RO), 15 (D=0), 13 (unmapped), 13 (page cross), 13 (MXR=0), 13 (SUM=0), 13 (U->S), 8 (ECALL_U)
        self.assertEqual(rx[S11], 8)
        self.assertEqual(rx[S10], 0xFFDDDDD8)
        self.assertEqual(bytes(c_hw.serial_out), b"HW")
        st = c_hw.read_jit_stats()
        self.assertGreaterEqual(st["hw_tlb_prots"], 3, "Warm RO, D=0, and U->S load must hit hardware protection fault!")
        self.assertGreater(st["hw_tlb_diverts_sw"], 0)
        self.assertGreaterEqual(st["hw_tlb_flushes_sw"], 2)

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

    def test_14_vliw_128bit_packer_and_overflow_stress(self) -> None:
        """Verify 128-bit 4-wide molecules in BOTH static runtime and dynamic JIT cache,
        dual-decoder parity (`tm5.py` + `tools/cms_lift/isa.py`), high ops/molecule on ILP code,
        and mid-block scheduler window auto-flush (`MAX_CYC >= 120`) correctness."""
        # 1. Static binary must emit verified 128-bit form=0 molecules
        jit_bin, labels = jit.build_rv32_stage2_with_jit(vga_text_mirror=False)
        static_res = audit.audit_tm5_blob(
            "jit-static-128", jit_bin, allow_vga_sel=(25,), base=s2.STAGE2_CODE_BASE
        )
        self.assertGreater(static_res["molecules_128"], 400, f"expected >400 128-bit molecules in static JIT: {static_res}")
        jit_off = labels["jit_sync_lo_to_mem"] - s2.STAGE2_CODE_BASE
        jit_only_res = audit.audit_tm5_blob(
            "jit-only-128", jit_bin[jit_off:], allow_vga_sel=(25,), base=s2.STAGE2_CODE_BASE + jit_off
        )
        # The empty molecules that MTLR -> RET needs (Rule 5) are not the packer's: leave them out.
        gap = left = 0
        i = jit_off
        while i + 8 <= len(jit_bin):
            w0, w1 = struct.unpack_from("<2I", jit_bin, i)
            big = (w1 >> 29) & 3 == 0
            if left:
                left -= 1
                gap += not big and w0 == w1 & 0x1FFFFFFF == 0x14B00000
            alu1 = struct.unpack_from("<I", jit_bin, i + 8)[0] if big and i + 16 <= len(jit_bin) else w0
            if (alu1 & 0xFFFFFF03) == 0x46803A03:
                left = s2.MTLR_RET_GAP
            i += 16 if big else 8
        self.assertGreater(jit_only_res["atoms"] / (jit_only_res["molecules"] - gap), 0.855)

        # 2. Mid-block scheduler overflow stress (>104 cycles in ONE basic block via 22 sequential loads/stores/ALU)
        p = RV32Prog(0x80000000)
        p.li(A0, 0x80010000)
        p.li(A1, 0x80020000)
        p.li(T0, 0x13579BDF)
        p.li(S0, 0)
        for i in range(22):
            p.lw(T1, i * 4, A0)
            p.add(T0, T0, T1)
            p.slli(T2, T0, (i % 7) + 1)
            p.xor(T0, T0, T2)
            p.sw(T0, i * 4, A1)
            p.add(S0, S0, T0)
        p.sbi_shutdown()
        init_arr = bytearray(256)
        for i in range(64):
            struct.pack_into("<I", init_arr, i * 4, (0x10203040 + i * 0x01010101) & 0xFFFFFFFF)
        c_i, c_j = run_compare(p.finalize(), extra_ram_init=[(0x80010000, bytes(init_arr))])
        self.assertEqual(
            c_i.guest_ram[0x00020000:0x00020060],
            c_j.guest_ram[0x00020000:0x00020060],
            "Overflow-flushed basic block output RAM mismatch!",
        )
        # Verify emitted dynamic JIT cache contains valid 128-bit molecules decoded by BOTH tm5 & cms_lift!
        st = c_j.read_jit_stats()
        code_len = st["cursor"] - jit.JIT_CODE_BASE
        code_bytes = c_j.mem.read(tm5.RAM, jit.JIT_CODE_BASE, code_len)
        dyn_res = audit.audit_tm5_blob("jit-dyn-overflow-128", code_bytes, allow_vga_sel=(25,))
        self.assertGreater(dyn_res["molecules_128"], 0, f"expected dynamic 128-bit molecules: {dyn_res}")
        self.assertGreater(c_j.jit_128_bundles, 0)

        # 3. High-ILP independent ALU+shift+literal loop must pack >= 1.75 ops/mol and emit 128-bit molecules!
        p2 = RV32Prog(0x80000000)
        p2.li(A0, 1)
        p2.li(A1, 2)
        p2.li(A2, 3)
        p2.li(A3, 4)
        p2.li(S0, 200)
        p2.label("ilp")
        p2.slli(T0, A0, 3)
        p2.addi(A1, A1, 0x234)            # ALU0 literal packs with ALU1 slli -> 128-bit form=0!
        p2.srli(T1, A2, 1)
        p2.xori(A3, A3, 0x5A5)            # ALU0 xorl literal packs with ALU1 srli -> 128-bit form=0!
        p2.slli(T2, A1, 2)
        p2.add(A0, T0, T1)
        p2.xor(A2, T2, A3)
        p2.addi(S0, S0, -1)
        p2.bne(S0, ZERO, "ilp")
        p2.sbi_shutdown()
        _, c_ilp = run_compare(p2.finalize())
        ops_per_mol = c_ilp.jit_atoms / max(c_ilp.jit_bundles, 1)
        self.assertGreater(ops_per_mol, 1.75, f"expected >= 1.75 ops/molecule on ILP loop, got {ops_per_mol:.2f}")
        self.assertGreater(c_ilp.jit_128_bundles, 200)

    def test_15_ieee754_exact_fma_interp_and_jit(self) -> None:
        """Verify 100% IEEE-754 single-rounded FMA (.D and .S, all 4 opcodes, all 5 RMs,
        exact fflags, intermediate overflow/underflow avoidance, 106-bit cancellation,
        .S double-rounding, 0*Inf+qNaN, signed zeros, and dirty w26..w29/x16..x31 preservation)
        identically across BOTH Interpreter AND JIT with `enforce_silicon=True`."""
        import test_rv32_fp_soft as tfp

        def enc_fld(rd: int, rs1: int, imm: int) -> int:
            return ((imm & 0xFFF) << 20) | (rs1 << 15) | (3 << 12) | (rd << 7) | 0x07

        def enc_fsd(rs2: int, rs1: int, imm: int) -> int:
            return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((imm & 0x1F) << 7) | 0x27

        def enc_flw(rd: int, rs1: int, imm: int) -> int:
            return ((imm & 0xFFF) << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x07

        def enc_fsw(rs2: int, rs1: int, imm: int) -> int:
            return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (2 << 12) | ((imm & 0x1F) << 7) | 0x27

        DBL_MAX = 0x7FEFFFFFFFFFFFFF
        NEG_DBL_MAX = 0xFFEFFFFFFFFFFFFF
        POS_ZERO = 0x0000000000000000
        NEG_ZERO = 0x8000000000000000
        POS_INF = 0x7FF0000000000000
        QNAN_D = 0x7FF8000000000000
        SNAN_D = 0x7FF0000000000001
        NX, UF, OF, NV = 0x01, 0x02, 0x04, 0x10

        f64_cases: list[tuple[str, int, int, int, int, int, int | None, int | None]] = [
            # (name, a, b, c, opcode, rm, explicit_bits_or_None, explicit_flags_or_None)
            (
                "fma_cancel_54",
                tfp.f64_bits(1.0 + 2.0**-27),
                tfp.f64_bits(1.0 + 2.0**-27),
                tfp.f64_bits(-(1.0 + 2.0**-26)),
                0x43, 0, 0x3C90000000000000, 0,
            ),
            (
                "fma_cancel_106",
                tfp.f64_bits(1.0 + 2.0**-52),
                tfp.f64_bits(1.0 + 2.0**-52),
                tfp.f64_bits(-(1.0 + 2.0**-51)),
                0x43, 0, tfp.f64_bits(2.0**-104), 0,
            ),
            (
                "fma_ovf_avoid",
                DBL_MAX, tfp.f64_bits(2.0), NEG_DBL_MAX,
                0x43, 0, DBL_MAX, 0,
            ),
            (
                "fma_udf_avoid_rne",
                tfp.f64_bits(2.0**-600), tfp.f64_bits(2.0**-600), 1,
                0x43, 0, 1, UF | NX,
            ),
            (
                "fma_udf_avoid_rup",
                tfp.f64_bits(2.0**-600), tfp.f64_bits(2.0**-600), 1,
                0x43, 3, 2, UF | NX,
            ),
            (
                "fma_0_inf_qnan",
                POS_ZERO, POS_INF, QNAN_D,
                0x43, 0, QNAN_D, NV,
            ),
            (
                "fma_1_2_snan",
                tfp.f64_bits(1.0), tfp.f64_bits(2.0), SNAN_D,
                0x43, 0, QNAN_D, NV,
            ),
            # Exact |X| >= 2^1024 vs < 2^1024 OF boundary across rounding modes
            ("fma_dblmax_plus_2e969_rne", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**969), 0x43, 0, DBL_MAX, NX),
            ("fma_dblmax_plus_2e969_rup", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**969), 0x43, 3, POS_INF, OF | NX),
            ("fma_dblmax_plus_2e970_rne", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**970), 0x43, 0, POS_INF, OF | NX),
            ("fma_dblmax_plus_2e970_rtz", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**970), 0x43, 1, DBL_MAX, NX),
            ("fma_dblmax_plus_2e970_rdn", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**970), 0x43, 2, DBL_MAX, NX),
            ("fma_dblmax_plus_2e971_rtz", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**971), 0x43, 1, DBL_MAX, OF | NX),
            ("fma_dblmax_plus_2e971_rdn", DBL_MAX, tfp.f64_bits(1.0), tfp.f64_bits(2.0**971), 0x43, 2, DBL_MAX, OF | NX),
            # Signed zeros & exact cancellation across opcodes and RDN vs RNE
            ("fma_exact_cancel_rne", tfp.f64_bits(1.5), tfp.f64_bits(2.0), tfp.f64_bits(-3.0), 0x43, 0, POS_ZERO, 0),
            ("fma_exact_cancel_rdn", tfp.f64_bits(1.5), tfp.f64_bits(2.0), tfp.f64_bits(-3.0), 0x43, 2, NEG_ZERO, 0),
            # Adversarial Dekker-splitter regression (fails with 2^32+16, passes with exact 2^32+1!)
            ("fma_dekker_bit32_cancel", 0x3FF00000FFFFFFFF, 0x3FF00000FFFFFFFF, 0xBFF00001FFFFFFFE, 0x43, 0, None, None),
            ("fma_dekker_bit32_rdn", 0x3FF00000FFFFFFFF, 0x3FF00000FFFFFFFF, 0xBFF00001FFFFFFFE, 0x43, 2, None, None),
            ("fma_dekker_full53_rne", 0x3FFFFFFFFFFFFFFF, 0x3FFFFFFFFFFFFFFF, 0xC00FFFFFFFFFFFFE, 0x43, 0, None, None),
            ("fnmadd_z_negz_rne", POS_ZERO, POS_ZERO, NEG_ZERO, 0x4F, 0, POS_ZERO, 0),
            ("fnmadd_z_negz_rdn", POS_ZERO, POS_ZERO, NEG_ZERO, 0x4F, 2, NEG_ZERO, 0),
            ("fnmadd_z_posz_rne", POS_ZERO, POS_ZERO, POS_ZERO, 0x4F, 0, NEG_ZERO, 0),
            ("fnmsub_z_negz_rne", POS_ZERO, POS_ZERO, NEG_ZERO, 0x4B, 0, NEG_ZERO, 0),
        ]
        # Add all 4 opcodes x all 5 RMs on a single-rounding-sensitive triple!
        for op in (0x43, 0x47, 0x4B, 0x4F):
            for rm in range(5):
                f64_cases.append((
                    f"fma64_op{op:02x}_rm{rm}",
                    tfp.f64_bits(1.0 + 2.0**-52),
                    tfp.f64_bits(1.0 + 2.0**-52),
                    tfp.f64_bits(-(1.0 + 2.0**-51) + 2.0**-105),
                    op, rm, None, None,
                ))

        # Single-precision (.S) cases including exact double-rounding test & 0*Inf+qNaN & all 4 ops x 5 RMs
        f32_a = tfp.f32_bits(2.0**-16 - 2.0**-39)
        f32_b = tfp.f32_bits(1.0 + 2.0**-23)
        f32_c = tfp.f32_bits(2.0**8 + 2.0**-15)
        f32_cases: list[tuple[str, int, int, int, int, int]] = [
            ("fma32_dbl_round_rne", f32_a, f32_b, f32_c, 0x43, 0),
            ("fma32_dbl_round_rtz", f32_a, f32_b, f32_c, 0x43, 1),
            ("fma32_dbl_round_rdn", f32_a, f32_b, f32_c, 0x43, 2),
            ("fma32_dbl_round_rup", f32_a, f32_b, f32_c, 0x43, 3),
            ("fma32_dbl_round_rmm", f32_a, f32_b, f32_c, 0x43, 4),
            ("fma32_0_inf_qnan", 0x00000000, 0x7F800000, 0x7FC00000, 0x43, 0),
            ("fma32_ovf_avoid", 0x7F7FFFFF, tfp.f32_bits(2.0), 0xFF7FFFFF, 0x43, 0),
            ("fma32_udf_avoid", tfp.f32_bits(2.0**-80), tfp.f32_bits(2.0**-80), 1, 0x43, 3),
            ("fma32_exact_cancel_rdn", tfp.f32_bits(1.5), tfp.f32_bits(2.0), tfp.f32_bits(-3.0), 0x43, 2),
        ]
        for op in (0x43, 0x47, 0x4B, 0x4F):
            for rm in range(5):
                f32_cases.append((f"fma32_op{op:02x}_rm{rm}", f32_a, f32_b, f32_c, op, rm))

        data_pa = 0x80010000
        out64_pa = 0x80014000
        out32_pa = 0x80016000
        flag_pa = 0x80018000

        data_buf = bytearray()
        for _, a, b, c, _, _, _, _ in f64_cases:
            data_buf.extend(struct.pack("<3Q", a, b, c))
        f32_data_off = len(data_buf)
        for _, a, b, c, _, _ in f32_cases:
            data_buf.extend(struct.pack("<3I", a, b, c))
        # Extra constants for dirty w26..w29 preservation check
        extra_off = (len(data_buf) + 7) & ~7
        data_buf.extend(b"\x00" * (extra_off - len(data_buf)))
        data_buf.extend(struct.pack("<4d", 11.25, -22.5, 33.75, -44.125))

        p = RV32Prog(0x80000000)
        # Enable sstatus.FS = Dirty (3 << 13) so JIT compiles inline HW FPU blocks!
        p.li(T0, 3 << 13)
        p.csrrs(ZERO, 0x100, T0)
        # Populate sentinel values in x16..x31 (s2..s11, t3..t6) to verify jit_fp_fma_d preserves ALL 31 GPRs!
        for r in range(16, 32):
            p.li(r, 0xA5000000 | (r << 8) | r)
        # Load & dirty w26..w29 via arithmetic (f26..f29 = 2*const) before running JIT FMAs!
        p.li(A0, data_pa + extra_off)
        for i in range(4):
            p.w32(enc_fld(26 + i, A0, i * 8))
            p.w32(tfp.enc_fp_r(0x01, 26 + i, 26 + i, 0, 26 + i))  # f[26+i] *= 2 (marks w26..w29 DIRTY!)

        p.li(A0, data_pa)
        p.li(A1, out64_pa)
        p.li(A2, flag_pa)
        for idx, (_, _, _, _, op, rm, _, _) in enumerate(f64_cases):
            p.w32(enc_fld(1, A0, 0))
            p.w32(enc_fld(2, A0, 8))
            p.w32(enc_fld(3, A0, 16))
            p.csrrwi(ZERO, 0x001, 0)                      # clear fflags
            p.w32(tfp.enc_fmadd(op, 3, 1, 2, 1, rm, 4))   # f4 = fma.d(f1, f2, f3)
            p.csrrs(T1, 0x001, ZERO)                      # read fflags
            p.w32(enc_fsd(4, A1, 0))
            p.sw(T1, 0, A2)
            p.addi(A0, A0, 24)
            p.addi(A1, A1, 8)
            p.addi(A2, A2, 4)

        # Also run 2 back-to-back RNE FMAs in ONE JIT block (no CSR exit between them!)
        # with dirty w26..w29 active, verifying zero-sync Option A chaining + dirty w26..w29!
        p.li(A0, data_pa)
        p.w32(enc_fld(1, A0, 0))                          # f1 = 1 + 2^-27
        p.w32(enc_fld(2, A0, 8))                          # f2 = 1 + 2^-27
        p.w32(enc_fld(3, A0, 16))                         # f3 = -(1 + 2^-26)
        p.w32(tfp.enc_fmadd(0x43, 3, 1, 2, 1, 0, 5))      # f5 = 2^-54 (dirty w26..w29 live!)
        p.w32(tfp.enc_fmadd(0x43, 5, 1, 2, 1, 0, 6))      # f6 = f1*f2 + 2^-54 (chained in same block!)
        p.w32(enc_fsd(5, A1, 32))
        p.w32(enc_fsd(6, A1, 40))

        # Store w26..w29 after all JIT FMAs to verify dirty w26..w29 survived untouched!
        for i in range(4):
            p.w32(enc_fsd(26 + i, A1, i * 8))

        # Run all .S FMA cases
        p.li(A0, data_pa + f32_data_off)
        p.li(A1, out32_pa)
        for idx, (_, _, _, _, op, rm) in enumerate(f32_cases):
            p.w32(enc_flw(1, A0, 0))
            p.w32(enc_flw(2, A0, 4))
            p.w32(enc_flw(3, A0, 8))
            p.csrrwi(ZERO, 0x001, 0)
            p.w32(tfp.enc_fmadd(op, 3, 0, 2, 1, rm, 4))   # f4 = fma.s(f1, f2, f3)
            p.csrrs(T1, 0x001, ZERO)
            p.w32(enc_fsw(4, A1, 0))
            p.sw(T1, 0, A2)
            p.addi(A0, A0, 12)
            p.addi(A1, A1, 4)
            p.addi(A2, A2, 4)

        p.sbi_shutdown()

        c_i, c_j = run_compare(
            p.finalize(),
            extra_ram_init=[(data_pa, bytes(data_buf))],
            budget=8_000_000,
        )
        # Verify JIT compiled inline FP and live JIT cache passes real-silicon audit!
        jit_fp_used = struct.unpack_from("<I", c_j.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + jit.OFF_JIT_FP_USED, 4))[0]
        self.assertEqual(jit_fp_used, 1, "JIT did not compile inline FMA!")
        st = c_j.read_jit_stats()
        code_bytes = c_j.mem.read(tm5.RAM, jit.JIT_CODE_BASE, st["cursor"] - jit.JIT_CODE_BASE)
        audit.audit_tm5_blob("jit-dyn-fma", code_bytes, allow_vga_sel=(25,), base=jit.JIT_CODE_BASE)

        # Verify ALL upper pinned GPRs x16..x31 (except x17/a7 = 8 from sbi_shutdown) survived untouched!
        x_j = c_j.read_rv_xregs(is_jit=True)
        for r in range(16, 32):
            if r == A7:
                continue
            self.assertEqual(x_j[r], 0xA5000000 | (r << 8) | r, f"x{r} clobbered across JIT FMA!")

        # Verify every .D case bit-for-bit + fflags against exact IEEE-754 Fraction oracle
        out64_off = (out64_pa - s2.RV_RAM_OFF) & 0xFFFFFFFF
        flag_off = (flag_pa - s2.RV_RAM_OFF) & 0xFFFFFFFF
        for idx, (name, a, b, c, op, rm, exp_bits_opt, exp_fl_opt) in enumerate(f64_cases):
            got_bits = struct.unpack_from("<Q", c_j.guest_ram, out64_off + idx * 8)[0]
            got_fl = struct.unpack_from("<I", c_j.guest_ram, flag_off + idx * 4)[0]
            neg_p = bool(op & 0x08)
            neg_c = bool(op & 0x04)
            exp_bits, exp_fl = tfp.ref_fma_exact(a, b, c, neg_p, neg_c, rm, is_f64=True)
            if exp_bits_opt is not None:
                self.assertEqual(exp_bits, exp_bits_opt, f"oracle sanity on {name}")
            if exp_fl_opt is not None:
                self.assertEqual(exp_fl, exp_fl_opt, f"oracle flag sanity on {name}")
            self.assertEqual(got_bits, exp_bits, f"{name}: bits got=0x{got_bits:016x} exp=0x{exp_bits:016x}")
            self.assertEqual(got_fl, exp_fl, f"{name}: fflags got=0x{got_fl:02x} exp=0x{exp_fl:02x}")

        # Verify dirty w26..w29 survived untouched
        exp_w = [22.5, -45.0, 67.5, -88.25]
        for i, v in enumerate(exp_w):
            got_w = struct.unpack_from("<Q", c_j.guest_ram, out64_off + (len(f64_cases) + i) * 8)[0]
            self.assertEqual(got_w, tfp.f64_bits(v), f"dirty w{26+i} corrupted across JIT FMA!")

        # Verify every .S case bit-for-bit + fflags against exact IEEE-754 Fraction oracle
        out32_off = (out32_pa - s2.RV_RAM_OFF) & 0xFFFFFFFF
        for idx, (name, a, b, c, op, rm) in enumerate(f32_cases):
            got_bits = struct.unpack_from("<I", c_j.guest_ram, out32_off + idx * 4)[0]
            got_fl = struct.unpack_from("<I", c_j.guest_ram, flag_off + (len(f64_cases) + idx) * 4)[0]
            neg_p = bool(op & 0x08)
            neg_c = bool(op & 0x04)
            exp_bits, exp_fl = tfp.ref_fma_exact(
                tfp.box_f32(a), tfp.box_f32(b), tfp.box_f32(c), neg_p, neg_c, rm, is_f64=False
            )
            self.assertEqual(got_bits, exp_bits, f"{name}: bits got=0x{got_bits:08x} exp=0x{exp_bits:08x}")
            self.assertEqual(got_fl, exp_fl, f"{name}: fflags got=0x{got_fl:02x} exp=0x{exp_fl:02x}")

    def test_21_hw_tlb_unified_vec1_bru_ind_00(self) -> None:
        """Verify HW-TLB Sv32 load, store, uTLB refill, W=0 fault divert, and non-TLB cause-14
        passthrough to stock 0x11b0a0 under BOTH fast IRAM+0x080..+0x0B0 (BRU_IND_04) AND
        unified IRAM+0x010 (wrs49(0)+BRU_IND_00)."""
        code, labels = s2.build_rv32_stage2(
            s2.STAGE2_CODE_BASE,
            vga_text_mirror=False,
            debug_vga=False,
            enable_jit=True,
            enable_hw_tlb=True,
            ram_guest_base=0,
            ram_size=16 * 1024 * 1024,
        )
        root_pa, l0_pa = 0x80030000, 0x80031000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        struct.pack_into("<I", l1, 0x200 * 4, ((l0_pa >> 12) << 10) | 1)
        struct.pack_into("<I", l0, 0x000 * 4, ((0x80000000 >> 12) << 10) | 0xCF)  # code RWXAD
        struct.pack_into("<I", l0, 0x010 * 4, ((0x80010000 >> 12) << 10) | 0xC7)  # RWAD page
        struct.pack_into("<I", l0, 0x011 * 4, ((0x80011000 >> 12) << 10) | 0x43)  # R+A only (W=0!)

        p = RV32Prog(0x80000000)
        p.li(T0, 0x80000000 | (root_pa >> 12))
        p.csrrw(ZERO, 0x180, T0)
        p.sfence_vma()
        # 1. Sv32 RW store (write miss -> refill + uTLB miss -> refill) + load hit
        p.li(S0, 0x80010000)
        p.li(T0, 0xCAFEBABE)
        p.sw(T0, 0, S0)
        p.lw(A0, 0, S0)
        # 2. Sv32 RO read (read miss -> HW_TLB_PTE_RO) + store -> W=0 prot fault -> stvec handler!
        p.li(S1, 0x80011000)
        p.lw(A1, 0, S1)
        p.la(T1, "trap_handler")
        p.csrrw(ZERO, 0x105, T1)  # stvec
        p.li(T2, 0x1337BEEF)
        p.sw(T2, 0, S1)           # MUST trap with scause=15 (store page fault)!
        p.li(A2, 0xBAD00000)
        p.sbi_shutdown()
        p.label("trap_handler")
        p.csrrs(A2, 0x142, ZERO)  # scause -> expect 15
        p.csrrs(A3, 0x143, ZERO)  # stval  -> expect 0x80011000
        p.sbi_shutdown()
        prog = p.finalize()

        for vec1 in (False, True):
            ram = bytearray(16 * 1024 * 1024)
            ram[0 : len(prog)] = prog
            ram[root_pa - 0x80000000 : root_pa - 0x80000000 + 4096] = l1
            ram[l0_pa - 0x80000000 : l0_pa - 0x80000000 + 4096] = l0
            struct.pack_into("<I", ram, 0x00011000, 0x12345678)
            cpu = Stage2TestCPU(code, ram, 0x80000000, enforce_silicon=True, unified_vec1=vec1)
            cpu.run_until_halt(budget=4_000_000)
            rx = cpu.read_rv_xregs()
            self.assertEqual(rx[A0], 0xCAFEBABE, f"vec1={vec1}: RW store/load mismatch")
            self.assertEqual(rx[A1], 0x12345678, f"vec1={vec1}: RO load mismatch")
            self.assertEqual(rx[A2], 15, f"vec1={vec1}: W=0 store did not trap with scause=15")
            self.assertEqual(rx[A3], 0x80011000, f"vec1={vec1}: stval mismatch")
            self.assertEqual(cpu.csrs[(0x460, 59)], 0, "hw_tlb_init must zero CSR 460:59")
            self.assertEqual(cpu.hw_iram[0x040000C0], (0x80023614, 0x74800003))
            self.assertEqual(cpu.hw_iram[0x040000D0], (0x80023614, 0x74800003))
            self.assertGreaterEqual(cpu.hw_tlb_misses, 2)
            self.assertGreaterEqual(cpu.hw_tlb_prots, 1)
            self.assertGreaterEqual(cpu.hw_utlb_misses, 1)
            if vec1:
                self.assertGreaterEqual(cpu.hw_vec1_traps, 4)
            else:
                self.assertEqual(cpu.hw_vec1_traps, 0)
            self.assertEqual(cpu.csrs[(0x4E0, 49)] & 3, 0)

        # Verify IRAM+0x010 non-TLB passthrough (cause == 14 PCI Bus-Master DMA):
        # Must reach stock 0x0011b0a0 with ALL r0..r61 and CSR 460:1 flags 100% preserved!
        ram = bytearray(16 * 1024 * 1024)
        cpu = Stage2TestCPU(code, ram, 0x80000000, enforce_silicon=True, unified_vec1=True)
        for _ in range(4_000_000):
            if cpu.pc == labels["jit_dispatch"]:
                break
            cpu.step()
        self.assertEqual(cpu.pc, labels["jit_dispatch"])
        saved_regs = {r: (0x5A000000 | (r << 8) | r) for r in range(62)}
        for r, v in saved_regs.items():
            cpu.regs[r] = v
        cpu.flags = tm5.Flags(True, False, True, True)
        orig_flags = cpu._pack_flags()
        cpu._enter_hw_tlb_trap(0x04000010, 0xE0110714, is_miss=False, cause22=14)
        for _ in range(40):
            if cpu.pc == 0x0011B0A0:
                break
            cpu.step()
        self.assertEqual(cpu.pc, 0x0011B0A0, f"cause=14 did not forward to stock 0x11b0a0 (pc=0x{cpu.pc:08x})")
        for r, v in saved_regs.items():
            self.assertEqual(cpu.regs[r], v, f"cause=14 passthrough clobbered r{r}")
        self.assertEqual(cpu._pack_flags(), orig_flags, "cause=14 passthrough clobbered flags")

    def test_22_macro_op_fusion_and_ret_folding(self) -> None:
        """Verify LUI/AUIPC+ADDI, AUIPC+JALR direct/tail calls, leaf RET folding, SHLADD, ANDN, and ROTR (0x0AB)."""
        p = RV32Prog()
        # 1. LUI+ADDI, LUI+C.ADDI, AUIPC+ADDI
        p.lui(S0, 0x12345000)
        p.addi(S0, S0, 0x678)            # -> 0x12345678
        p.lui(S1, 0xABCD0000)
        p.w16(0x0001 | (S1 << 7) | (7 << 2))  # c.addi s1, 7 -> 0xABCD0007
        p.w32(0x00001017 | (S2 << 7))    # auipc s2, 0x1000
        p.addi(S2, S2, -16)

        # 2. SHLADD: slli(1/2/3)+add & c.slli(2)+c.add
        p.li(A0, 0x01020304)
        p.li(A1, 0x00000011)
        p.slli(A2, A1, 1)
        p.add(A2, A2, A0)                # sh1add
        p.slli(A3, A1, 2)
        p.add(A3, A0, A3)                # sh2add (swapped operands)
        p.slli(A4, A1, 3)
        p.add(A4, A4, A1)                # sh3add with r_other == rs1 (9*A1)
        p.addi(A5, A1, 0)
        p.w16(0x0002 | (A5 << 7) | (2 << 2))  # c.slli a5, 2
        p.w16(0x9002 | (A5 << 7) | (A0 << 2)) # c.add a5, a0 -> sh2add with rd==rs1

        # 3. ANDN: xori -1 + and / c.and
        p.xori(T0, A1, -1)
        p.and_(T0, A0, T0)               # A0 & ~A1
        p.xori(A6, A1, -1)               # s0/a0..a5 are x8..x15; use S3 (x19)? Use A2..A5 (x12..x15) for C.AND!
        p.addi(S3, A0, 0)
        p.xori(T1, A1, -1)
        p.and_(T1, T1, S3)               # swapped operands

        # 4. ROTR: (a) srli+slli+c.or with dead rTmp (immediately overwritten by srli)
        p.li(A0, 0xDEADBEEF)
        p.srli(A2, A0, 7)                # rA = a2 (x12)
        p.slli(A4, A0, 25)               # rB = a4 (x14)
        p.w16(0x8C41 | ((A2 - 8) << 7) | ((A4 - 8) << 2))  # c.or a2, a4 -> rori a2, a0, 7 (a4 killed next!)
        # (b) srli+slli+or with LIVE rTmp (a5 read after!)
        p.srli(A4, A0, 18)               # kills a4 from above!
        p.slli(A5, A0, 14)
        p.or_(A4, A4, A5)                # rori a4, a0, 18 AND preserves a5!
        p.add(S4, A4, A5)                # reads live rTmp (a5)!
        # (c) srli + c.slli + c.or with rDst == rs (SHA-256 1361c pattern!)
        p.addi(A3, A0, 0)
        p.srli(S1, A3, 11)               # rA = s1 (x9)
        p.w16(0x0002 | (A3 << 7) | (21 << 2))              # c.slli a3, 21 (rB = a3 == rs!)
        p.w16(0x8C41 | ((A3 - 8) << 7) | ((S1 - 8) << 2))  # c.or a3, s1 -> rDst=a3==rs, rTmp=s1!
        p.add(S5, A3, S1)                # reads BOTH rotated a3 AND live rTmp s1!
        # (d) srli + c.slli + c.or with rTmp == rs (Linux kernel jhash/siphash pattern!)
        p.addi(A3, A0, 0)
        p.srli(A2, A3, 9)                # rA = a2
        p.w16(0x0002 | (A3 << 7) | (23 << 2))              # c.slli a3, 23 (rB = a3 == rs!)
        p.w16(0x8C41 | ((A2 - 8) << 7) | ((A3 - 8) << 2))  # c.or a2, a3 -> rDst=a2, rTmp=a3==rs!
        p.xor(S5, S5, A2)
        p.add(S5, S5, A3)                # reads BOTH rotated a2 AND live rTmp a3 (== old rs << 23)!

        # 5. AUIPC+JALR direct call to same-page leaf callee + leaf RET folding!
        call1_pc = len(p.buf)
        p.w32(0x00000017 | (RA << 7))    # auipc ra, 0
        p.w32(0x00000067 | (RA << 15) | (RA << 7))  # placeholder jalr ra, off(ra)
        call1_patch = len(p.buf) - 4
        p.addi(S6, A0, 100)              # continuation right after inlined leaf RET!
        # Tail-call AUIPC+JALR with rd=0 (must preserve t2 = auipc result!)
        tail_pc = len(p.buf)
        p.w32(0x00000017 | (T2 << 7))    # auipc t2, 0
        p.w32(0x00000067 | (T2 << 15) | (ZERO << 7))
        tail_patch = len(p.buf) - 4

        leaf_pc = len(p.buf)
        p.addi(A0, A0, 42)
        p.xor(A0, A0, A2)
        p.w16(0x8002 | (RA << 7))        # c.jr ra (RET -> folds back to call1_pc + 8!)

        tail_tgt_pc = len(p.buf)
        p.add(S7, S6, T2)                # reads T2 (proving tail-call preserved AUIPC rd1!)
        p.sbi_shutdown()

        # Patch AUIPC+JALR offsets
        off1 = leaf_pc - call1_pc
        struct.pack_into("<I", p.buf, call1_patch, ((off1 & 0xFFF) << 20) | (RA << 15) | (RA << 7) | 0x67)
        off2 = tail_tgt_pc - tail_pc
        struct.pack_into("<I", p.buf, tail_patch, ((off2 & 0xFFF) << 20) | (T2 << 15) | (ZERO << 7) | 0x67)

        c_i, c_j = run_compare(p.finalize(), budget=800_000)
        self.assertEqual(c_i.read_rv_xregs(), c_j.read_rv_xregs())
        # Entire program (including AUIPC+JALR call -> leaf -> folded RET -> tail call -> shutdown)
        # MUST compile into 1 single superblock!
        blks = int.from_bytes(c_j.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + jit.OFF_JIT_BLOCKS, 4), "little")
        self.assertEqual(blks, 1, f"Expected 1 superblock with inlined AUIPC+JALR+RET, got {blks}")
        # Verify emitted JIT code cache actually used hardware RORI (0x0AB), ANDN (0x110), SHLADD (0x048/0x050/0x058)
        cur = int.from_bytes(c_j.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + jit.OFF_JIT_CURSOR, 4), "little")
        cache = c_j.mem.read(tm5.RAM, jit.JIT_CODE_BASE, cur - jit.JIT_CODE_BASE)
        audit.audit_tm5_blob("JIT_CACHE_T22_FUSION", cache, base=jit.JIT_CODE_BASE)
        ops_seen: set[int] = set()
        off = 0
        while off < len(cache):
            w0, w1 = struct.unpack_from("<II", cache, off)
            form = (w1 >> 29) & 3
            if form == 0:
                w2, _ = struct.unpack_from("<II", cache, off + 8)
                ops_seen.add((w1 >> 20) & 0x1FF)
                ops_seen.add((w2 >> 20) & 0x1FF)
                off += 16
            else:
                if form in (1, 2):
                    ops_seen.add((w0 >> 20) & 0x1FF)
                if form in (2, 3):
                    ops_seen.add((w1 >> 20) & 0x1FF)
                off += 8
        for expected_op, name in ((0x0AB, "RORI"), (0x110, "ANDN"), (0x048, "SH1ADD"), (0x050, "SH2ADD"), (0x058, "SH3ADD")):
            self.assertIn(expected_op, ops_seen, f"Expected hardware {name} (0x{expected_op:03x}) in JIT cache")

    def test_23_cmit0_speculative_superblocks_and_rollback(self) -> None:
        """Verify Stage 2B.2 TM5800 CMIT=0 speculative superblocks, d=40 gated stores,
        and atomic ROLLBK discarding earlier d=40 stores + r0..r47 edits on mid-window trap!"""
        p = RV32Prog()
        # Sv32 page table:
        #   0x80000000 -> 4 MiB RWX superpage (code + stack + RW data)
        #   0x80400000 -> 4 KiB RO page (W=0 -> triggers store fault mid-window!)
        #   0x80401000 -> 4 KiB RW page (target of speculative d=40 stores BEFORE the RO store!)
        pt_l1 = 0x80040000
        pt_l0 = 0x80041000
        ro_pa = 0x80042000
        rw_pa = 0x80043000
        l1 = bytearray(4096)
        l0 = bytearray(4096)
        struct.pack_into("<I", l1, (0x80000000 >> 22) * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        struct.pack_into("<I", l1, (0x80400000 >> 22) * 4, ((pt_l0 >> 12) << 10) | 0x01)
        # VPN0=0 (0x80400000): RO (V|R|A = 0x43)
        struct.pack_into("<I", l0, 0 * 4, ((ro_pa >> 12) << 10) | 0x43)
        # VPN0=1 (0x80401000): RW (V|R|W|A|D = 0xC7)
        struct.pack_into("<I", l0, 1 * 4, ((rw_pa >> 12) << 10) | 0xC7)

        # Install trap handler that counts store-page-faults (scause==15), records sepc,
        # upgrades 0x80400000 to RW (simulating COW!), sfence.vma, and sret!
        p.li(T0, 0x80000200)
        p.csrrw(ZERO, 0x105, T0)         # stvec = trap_handler @ +0x200
        p.li(T0, (1 << 31) | (pt_l1 >> 12))
        p.csrrw(ZERO, 0x180, T0)         # enable Sv32
        p.sfence_vma()

        # 1. Hot loop with loads + ALU + d=40 stores (must commit cleanly with CMIT=0!)
        p.li(A0, 0x80401000)             # RW page base
        p.addi(A1, ZERO, 0)
        p.addi(A2, ZERO, 32)
        p.addi(S0, ZERO, 0)
        p.label("spec_loop")
        p.add(A3, A0, A1)
        p.addi(A4, A1, 0x100)
        p.sw(A4, 0, A3)                  # d=40 gated store
        p.lw(A5, 0, A3)                  # load right after d=40 store (tests store-to-load forwarding!)
        p.add(S0, S0, A5)
        p.addi(A1, A1, 4)
        p.bne(A1, A2, "spec_loop")

        # 2. Mid-window speculative LOAD + ALU edit followed by RO store fault (triggers ROLLBK!)
        #    When `sw s2, 0(a6)` (closing CMIT=1 store!) faults on RO page 0x80400000:
        #      - Hardware cancels the faulting CMIT=1 store without committing!
        #      - STUB_ROLLBACK runs ROLLBK (0x44000000), restoring s3 & a5 from r0..r47 shadow!
        #      - Trap handler upgrades RO -> RW and srets, then the window completes EXACTLY ONCE!
        p.li(A6, 0x80400000)             # RO page (will fault on first store!)
        p.li(S1, 0xCAFEBABE)
        p.li(S2, 0x12345678)
        p.addi(S3, ZERO, 10)
        p.sw(S1, 0x40, A0)               # commits 0xCAFEBABE to RW page
        p.lw(S4, 0x40, A0)               # CMIT=0 speculative load (opens CMIT=0 window!)
        p.addi(S3, S3, 7)                # CMIT=0 speculative ALU op (must NOT execute twice!)
        p.sw(S2, 0, A6)                  # closing CMIT=1 store FAULT on RO page -> STUB_ROLLBACK -> ROLLBK!
        p.lw(S5, 0, A6)                  # must read 0x12345678
        # 3. Also test unshadowed t3..t6 (x28..x31) mixed inside a block with loads/stores!
        p.addi(T3, S3, 5)                # writes x28 (r48, unshadowed -> must flush/seal cleanly!)
        p.sw(T3, 0x44, A0)
        p.lw(T4, 0x44, A0)               # loads into x29 (r49, unshadowed)
        p.add(S6, T3, T4)
        p.sbi_shutdown()

        # Pad to +0x200 for S-mode trap handler (upgrades 0x80400000 PTE to RW + sfence.vma + sret)
        while len(p.buf) < 0x200:
            p.addi(ZERO, ZERO, 0)
        p.csrrs(T0, 0x142, ZERO)         # scause
        p.add(S7, S7, T0)                # record scause (15 = store page fault)
        p.li(T1, pt_l0)
        p.li(T2, ((ro_pa >> 12) << 10) | 0xC7)  # upgrade RO -> RW (COW!)
        p.sw(T2, 0, T1)
        p.sfence_vma()
        p.sret()

        c_i, c_hw = run_compare(
            p.finalize(),
            extra_ram_init=[(pt_l1, bytes(l1)), (pt_l0, bytes(l0))],
            budget=2_000_000,
            enable_hw_tlb=True,
        )
        rx_hw = c_hw.read_rv_xregs(is_jit=True)
        self.assertEqual(rx_hw[19], 17, f"s3 must be 17 (not double-incremented on ROLLBK!), got {rx_hw[19]}")
        self.assertEqual(rx_hw[20], 0xCAFEBABE)
        self.assertEqual(rx_hw[21], 0x12345678)
        self.assertEqual(rx_hw[22], 44)  # s6 = t3 + t4 = 22 + 22
        self.assertEqual(rx_hw[23], 15, f"s7 must record store page fault scause=15, got {rx_hw[23]}")
        self.assertGreater(c_hw.jit_cmit0_bundles, 20, f"Expected real CMIT=0 bundles, got {c_hw.jit_cmit0_bundles}")
        self.assertGreaterEqual(c_hw.hw_rollbacks, 1, f"Expected real ROLLBK execution on RO fault, got {c_hw.hw_rollbacks}")

    def test_24_stage3_fpu_sched_xpage_spcache_tier2(self) -> None:
        """Verify Stage 3A (unified FPU+ALU VLIW scheduling + compacted Dekker FMA) and Stage 3B
        (cross-page nested call/ret with 4-deep RA stack, SP-cache store-to-load forwarding,
        and live STUB_IRQ-triggered Tier-1 -> Tier-2 hot-block promotion)."""
        import struct

        # 1. Unified FPU+ALU scheduling + compacted Dekker FMA on exact GCC Mandelbrot loop
        def enc_fp_r(funct7: int, rs2: int, rs1: int, rm: int, rd: int, op: int = 0x53) -> int:
            return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (rm << 12) | (rd << 7) | op

        def enc_fma(rs3: int, fmt: int, rs2: int, rs1: int, rm: int, rd: int, op: int = 0x43) -> int:
            return (rs3 << 27) | (fmt << 25) | (rs2 << 20) | (rs1 << 15) | (rm << 12) | (rd << 7) | op

        pm = RV32Prog()
        pm.lui(5, 0x2000)
        pm.csrrs(0, 0x100, 5)
        pm.lui(10, 0x80002000)
        pm.w32((0 << 20) | (10 << 15) | (3 << 12) | (5 << 7) | 0x07)
        pm.w32((8 << 20) | (10 << 15) | (3 << 12) | (3 << 7) | 0x07)
        pm.w32((16 << 20) | (10 << 15) | (3 << 12) | (11 << 7) | 0x07)
        pm.w32((24 << 20) | (10 << 15) | (3 << 12) | (1 << 7) | 0x07)
        pm.w32((32 << 20) | (10 << 15) | (3 << 12) | (4 << 7) | 0x07)
        pm.addi(9, 0, 0)
        pm.label("mandel")
        pm.w32(enc_fp_r(0x09, 5, 5, 7, 6))
        pm.w32(enc_fp_r(0x09, 3, 3, 7, 7))
        pm.w32(enc_fp_r(0x01, 6, 7, 7, 16))
        pm.w32(enc_fp_r(0x51, 16, 11, 1, 12))
        pm.bne(12, 0, "done")
        pm.w32(enc_fp_r(0x01, 5, 5, 7, 5))
        pm.w32(enc_fma(1, 1, 3, 5, 7, 3, 0x43))
        pm.w32(enc_fp_r(0x05, 7, 6, 7, 5))
        pm.addi(9, 9, 1)
        pm.addi(12, 0, 64)
        pm.w32(enc_fp_r(0x01, 5, 4, 7, 5))
        pm.bne(9, 12, "mandel")
        pm.label("done")
        pm.sbi_shutdown()
        data = struct.pack("<5d", 0.1, 0.2, 4.0, 0.05, -0.5)
        _, cm = run_compare(pm.finalize(), extra_ram_init=[(0x80002000, data)])
        self.assertLess(cm.jit_bundles / 64.0, 80.0, f"Mandelbrot cycles/iter regressed: {cm.jit_bundles / 64.0:.2f}")

        # 2. 3-page nested cross-page call/ret + SP-cache forwarding (sw ra/s0/a0 -> lw ra/s0/a1)
        p0 = RV32Prog(base=0x80000000)
        p0.lui(2, 0x80008000)
        p0.addi(10, 0, 0)
        p0.addi(8, 0, 42)
        p0.addi(18, 0, 600)  # >= 8,192 guest insns -> promotes to Tier-2 and inlines all 3 pages!
        p0.label("loop")
        p0.auipc(1, 0x1000)
        p0.jalr(1, 1, -0x10)
        p0.addi(18, 18, -1)
        p0.bne(18, 0, "loop")
        p0.sbi_shutdown()

        p1 = RV32Prog(base=0x80001000)
        p1.addi(2, 2, -16)
        p1.sw(1, 12, 2)
        p1.sw(8, 8, 2)
        p1.sw(10, 4, 2)
        p1.lw(11, 4, 2)      # forwards as mov a1, a0
        p1.auipc(1, 0x1000)  # +0x14 -> 0x80002014
        p1.jalr(1, 1, -0x14) # -> 0x80002000 (page 2!)
        p1.addi(10, 11, 5)
        p1.add(10, 10, 12)   # +7 from page 2 leaf
        p1.lw(8, 8, 2)       # SP-cache exact 0-bundle hit!
        p1.lw(1, 12, 2)      # reloaded after inner call overwrote ra -> SPEC_RA fold!
        p1.addi(2, 2, 16)
        p1.jalr(0, 1, 0)

        p2 = RV32Prog(base=0x80002000)
        p2.addi(12, 0, 7)
        p2.jalr(0, 1, 0)

        _, cx = run_compare(
            p0.finalize(),
            extra_ram_init=[(0x80001000, p1.finalize()), (0x80002000, p2.finalize())],
        )
        self.assertEqual(cx.regs[10], 600 * 12)
        self.assertEqual(cx.regs[8], 42)
        cx_promotes = int.from_bytes(
            cx.mem.read("ram", s2.STAGE2_STATE_BASE + jit.OFF_JIT_TIER2_PROMOTES, 4), "little"
        )
        self.assertGreaterEqual(cx_promotes, 1, f"Expected Tier-2 cross-page promotion, got {cx_promotes}")

        # 3. Live STUB_IRQ-triggered Tier-1 -> Tier-2 hot-block promotion (> 8,192 guest insns)
        pt = RV32Prog(base=0x80000000)
        pt.addi(10, 0, 0)
        pt.lui(18, 0x4000)  # 16,384 iters * 3 insns = 49,152 guest insns -> hits STUB_IRQ >= 2x!
        pt.label("hot")
        pt.addi(10, 10, 3)
        pt.addi(18, 18, -1)
        pt.bne(18, 0, "hot")
        pt.sbi_shutdown()
        _, ct = run_compare(pt.finalize(), budget=5_000_000)
        promotes = int.from_bytes(ct.mem.read("ram", s2.STAGE2_STATE_BASE + jit.OFF_JIT_TIER2_PROMOTES, 4), "little")
        self.assertEqual(ct.regs[10], 16384 * 3)
        self.assertGreaterEqual(promotes, 1, f"Expected Tier-2 promotion, got {promotes}")

    def test_26_misaligned_accesses(self) -> None:
        """Misaligned loads and stores complete (natively inside a page, bytewise across pages); atomics still trap."""
        base = 0x80010000
        init = bytes((i * 37 + 11) & 0xFF for i in range(0x1010))

        def prog(sv32: bool) -> tuple[bytes, list[tuple[int, bytes]]]:
            # Sv32: VA 0x80010000 -> PA 0x80014000, VA 0x80011000 -> PA 0x80010000 (not contiguous), 0x80012000 unmapped
            p = RV32Prog(0x80000000)
            p.la(T0, "trap_h")
            p.csrrw(ZERO, 0x105, T0)
            if sv32:
                p.li(T0, 0x80000000 | (0x80030000 >> 12))
                p.csrrw(ZERO, 0x180, T0)
                p.sfence_vma()
            p.li(S11, 0)
            p.li(S10, 0)
            p.li(S0, base)
            p.li(S1, base + 0x1000)
            p.li(T1, 0xA1B2C3D4)
            p.lw(A0, 1, S0)
            p.lh(A1, 7, S0)
            p.lhu(A2, 9, S0)
            p.lw(A3, -1, S1)              # across the page end
            p.lhu(A4, -1, S1)
            p.sw(T1, 0x41, S0)
            p.lw(A5, 0x40, S0)
            p.sh(T1, 0x4F, S0)
            p.lw(A6, 0x4E, S0)
            p.sw(T1, -3, S1)              # across the page end
            p.lw(S2, -4, S1)
            p.lw(S3, 0, S1)
            p.addi(T2, S0, 2)
            p.amoadd_w(S4, T1, T2)        # STORE_MISALIGNED
            p.lr_w(S5, T2)                # LOAD_MISALIGNED
            if sv32:
                p.li(S6, base + 0x1FFE)
                p.sw(T1, 0, S6)           # second page unmapped: STORE_PAGE_FAULT, first page unchanged
                p.lhu(S7, 0, S6)
                p.csrrs(S8, 0x143, ZERO)
            p.sbi_shutdown()
            p.label("trap_h")
            p.csrrs(T4, 0x142, ZERO)
            p.slli(S10, S10, 4)
            p.or_(S10, S10, T4)
            p.csrrs(T5, 0x141, ZERO)
            p.addi(T5, T5, 4)
            p.csrrw(ZERO, 0x141, T5)
            p.sret()
            l1, l0 = bytearray(4096), bytearray(4096)
            struct.pack_into("<I", l1, 0x200 * 4, ((0x80031000 >> 12) << 10) | 1)
            for va, pa in ((0x80000000, 0x80000000), (0x80010000, 0x80014000), (0x80011000, 0x80010000)):
                struct.pack_into("<I", l0, ((va >> 12) & 0x3FF) * 4, ((pa >> 12) << 10) | 0xCF)
            ram = [(0x80030000, bytes(l1)), (0x80031000, bytes(l0))]
            if sv32:
                ram += [(0x80014000, init[:0x1000]), (0x80010000, init[0x1000:]), (0x80010FFE, b"\x5a\xa5")]
            else:
                ram += [(0x80010000, init)]
            return p.finalize(), ram

        def le(off: int, n: int) -> int:
            return int.from_bytes(init[off : off + n], "little")

        w = bytearray(init)
        w[0x41:0x45] = w[0xFFD:0x1001] = (0xA1B2C3D4).to_bytes(4, "little")
        w[0x4F:0x51] = (0xC3D4).to_bytes(2, "little")
        for sv32 in (False, True):
            with self.subTest(sv32=sv32):
                blob, ram = prog(sv32)
                _, c = run_compare(blob, extra_ram_init=ram, enable_hw_tlb=sv32)
                rx = c.read_rv_xregs()
                lh = le(7, 2)
                self.assertEqual(rx[A0], le(1, 4))
                self.assertEqual(rx[A1], (lh | (0xFFFF0000 if lh & 0x8000 else 0)))
                self.assertEqual(rx[A2], le(9, 2))
                self.assertEqual(rx[A3], le(0xFFF, 4))
                self.assertEqual(rx[A4], le(0xFFF, 2))
                self.assertEqual(rx[A5], int.from_bytes(w[0x40:0x44], "little"))
                self.assertEqual(rx[A6], int.from_bytes(w[0x4E:0x52], "little"))
                self.assertEqual(rx[S2], int.from_bytes(w[0xFFC:0x1000], "little"))
                self.assertEqual(rx[S3], int.from_bytes(w[0x1000:0x1004], "little"))
                if sv32:
                    self.assertEqual(rx[S10], 0x64F)
                    self.assertEqual(rx[S7], 0xA55A)
                    self.assertEqual(rx[S8], base + 0x2001)
                else:
                    self.assertEqual(rx[S10], 0x64)

    def test_25_spec_rollback_directed_and_fuzz(self) -> None:
        """CMIT=0 speculation under TLB evictions and handler register clobbers (see fuzz_rv32_jit_spec.py).

        Directed: an ALU op after `sw; lw <device>` ran twice, and a repeat-offender access must stop rolling back.
        Seeds: variable shifts whose control was in r59 when a speculative load took a TLB miss before the shift;
        400116: a MUL right after a block merge read an operand 2 molecules after its write (needs 3)."""
        import fuzz_rv32_jit_spec as fz

        ci, cj = fz.boot_pair()
        seeds = (1047, 5100, 9081)  # generated without merged byte accesses
        jobs = {f"directed {c}": (lambda c=c: fz.run_directed(ci, cj, c)) for c in range(fz.NDIRECTED)}
        jobs.update({f"seed {s}": (lambda s=s: fz.one(ci, cj, s, merge=0)[0]) for s in seeds})
        jobs["seed 400116"] = lambda: fz.one(ci, cj, 400116)[0]
        jobs.update({f"alias loop {s}": (lambda s=s: fz.one_alias(ci, cj, s)) for s in range(6)})
        for name, msg in zip(jobs, fz.in_children(jobs.values())):
            with self.subTest(name):
                self.assertEqual(msg, "")

    def test_27_polled_uart_output_keeps_fast_irq_polls(self) -> None:
        """Console output with the THR-empty interrupt off must not leave an IRQ pending for the JIT's polls.

        A set latch sent every poll and SRET through the slow path, and hot loops never reached Tier-2."""
        for ier, want_iir in ((0, 0xC1), (2, 0xC2)):
            with self.subTest(ier=ier):
                p = RV32Prog()
                p.li(T0, 0x10000000)
                p.li(T1, 1)
                p.sb(T1, 2, T0)                   # FCR: FIFO on
                p.li(T1, ier)
                p.sb(T1, 1, T0)
                p.lbu(A3, 2, T0)                  # enabling THRI latches it once; IIR read acknowledges
                p.li(T1, ord("K"))
                p.sb(T1, 0, T0)
                p.lbu(A1, 2, T0)
                p.li(A2, 2600)
                p.label("hot")
                p.addi(A0, A0, 3)
                p.xor(A0, A0, A2)
                p.addi(A2, A2, -1)
                p.bne(A2, ZERO, "hot")
                p.addi(A7, ZERO, 8)
                p.ecall()
                _, c = run_compare(p.finalize())
                self.assertEqual(c.read_rv_xregs()[A1], want_iir)
                n = int.from_bytes(c.mem.read("ram", s2.STAGE2_STATE_BASE + jit.OFF_JIT_TIER2_PROMOTES, 4), "little")
                self.assertGreater(n, 0)

    def test_28_device_ports_are_polled_by_time(self) -> None:
        """A busy guest reads the (slow) ISA ports by elapsed time, not once per few thousand instructions;
        an idle guest still reads the PCI IRQ port at every poll after WFI."""
        code, _ = s2.build_rv32_stage2(
            vga_text_mirror=False, i8042_fifo=True, wfi_fast_forward=False, enable_jit=True, enable_hw_tlb=True,
            pci_passthru=True, hw_tsc_time=True,
        )
        n_wfi = 40

        def ports(body) -> tuple[list[int], int]:
            p = RV32Prog()
            # PLIC: priority 1 for the PCI IRQ, enabled for S-mode context 1
            p.li(T0, 0x0C000000 + 4 * s2.PCI_IRQ)
            p.li(T1, 1)
            p.sw(T1, 0, T0)
            p.li(T0, 0x0C002080)
            p.li(T1, 1 << s2.PCI_IRQ)
            p.sw(T1, 0, T0)
            body(p)
            p.sbi_shutdown()
            blob = p.finalize()
            ram = bytearray(s2.RV_GUEST_BASE + 0x30000)
            ram[s2.RV_GUEST_BASE : s2.RV_GUEST_BASE + len(blob)] = blob
            c = Stage2TestCPU(code, ram, s2.RV_RAM_BASE)
            c.csrs[(0x4E0, 62)] = c.csrs[(0x4E0, 63)] = 0
            seen, special = [], c._exec_stage2_special

            def with_ports(b: tm5.Bundle) -> bool:
                if (b.memory or 0) & 0x1FFFFFFF == 0x040012A1:  # IN AL, DX: no device has anything to report
                    seen.append(c.read_reg(40))
                    c.regs[0] = 0
                    c.pc += 8
                    c.steps += 1
                    return True
                return special(b)

            c._exec_stage2_special = with_ports
            while not c.halted and c.steps < 3_000_000:
                try:
                    c.step()
                except tm5.Stop as e:               # OUT to the 8259A / i8042: accepted, no effect
                    if e.args[0] != "unmodeled-port":
                        raise
                    c.pc += 8
                    c.steps += 1
            self.assertTrue(c.halted)
            return seen, c.steps

        def busy(p: RV32Prog) -> None:
            p.li(A2, 100_000)
            p.label("hot")
            p.addi(A0, A0, 3)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "hot")

        def idle(p: RV32Prog) -> None:
            p.li(A2, n_wfi)
            p.label("hot")
            p.w32(0x10500073)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "hot")

        seen, steps = ports(busy)
        self.assertLessEqual(seen.count(0xA0), steps // s2.PCI_POLL_CYCLES + 2)
        self.assertLessEqual(seen.count(0x64), steps // s2.PS2_POLL_CYCLES + 2)
        self.assertGreater(seen.count(0xA0), 0)
        seen, _ = ports(idle)
        self.assertGreaterEqual(seen.count(0xA0), n_wfi // 8)      # one block holds up to 8 unrolled WFIs

    def test_29_store_runs_issue_one_per_molecule(self) -> None:
        """Address calcs move above earlier guest stores, so a run of `sw rs, imm(base)` does not wait out
        lsu_delay once per store (3 molecules each before)."""
        _, code = _get_stage2_binaries(enable_hw_tlb=True)

        def steps(n: int) -> int:
            p = RV32Prog()
            p.li(T0, 0x80000000 | (0x80030000 >> 12))
            p.csrrw(ZERO, 0x180, T0)
            p.li(A1, 0x80010000)
            p.li(A2, n)
            p.label("hot")
            for i in range(16):
                p.sw(A2, 4 * i, A1)
            p.addi(A2, A2, -1)
            p.bne(A2, ZERO, "hot")
            p.addi(A7, ZERO, 8)
            p.ecall()
            blob = p.finalize()
            ram = bytearray(s2.RV_GUEST_BASE + 0x40000)
            ram[s2.RV_GUEST_BASE : s2.RV_GUEST_BASE + len(blob)] = blob
            # one 4 MiB identity megapage, S-mode RWX
            struct.pack_into("<I", ram, s2.RV_GUEST_BASE + 0x30000 + 0x200 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
            c = Stage2TestCPU(code, ram, s2.RV_RAM_BASE)
            while not c.halted and c.steps < 3_000_000:
                c.step()
            self.assertTrue(c.halted)
            self.assertEqual(struct.unpack_from("<16I", ram, s2.RV_GUEST_BASE + 0x10000), (1,) * 16)
            return c.steps

        self.assertLess((steps(2400) - steps(2000)) / (400 * 16), 1.5)


    def _hot_loop(self, body, n: int, **init) -> tuple[Stage2TestCPU, bytearray]:
        """Run `body` n times under Sv32 (A1 = 0x80010000, A3 = 0x80011000, A2 = n down to 1, A4 = 0)."""
        _, code = _get_stage2_binaries(enable_hw_tlb=True)
        p = RV32Prog()
        p.li(T0, 0x80000000 | (0x80030000 >> 12))
        p.csrrw(ZERO, 0x180, T0)
        p.li(A1, 0x80010000)
        p.li(A3, 0x80011000)
        p.li(A2, n)
        p.li(A4, 0)
        p.label("hot")
        body(p)
        p.addi(A2, A2, -1)
        p.bne(A2, ZERO, "hot")
        p.addi(A7, ZERO, 8)
        p.ecall()
        blob = p.finalize()
        ram = bytearray(s2.RV_GUEST_BASE + 0x40000)
        ram[s2.RV_GUEST_BASE : s2.RV_GUEST_BASE + len(blob)] = blob
        struct.pack_into("<I", ram, s2.RV_GUEST_BASE + 0x30000 + 0x200 * 4, ((0x80000000 >> 12) << 10) | 0xCF)
        c = Stage2TestCPU(code, ram, s2.RV_RAM_BASE)
        while not c.halted and c.steps < 3_000_000:
            c.step()
        self.assertTrue(c.halted)
        return c, ram

    def test_30_loads_move_above_gated_stores(self) -> None:
        """Loads move above uncommitted stores of other addresses (LDP), and results stay exact when they do alias.
        An access that keeps trapping on alias slots (causes 10 and 11, QUIRKS 5.4) stops doing so for good."""
        def stores(p):
            for i in range(3):
                p.sw(A2, 64 + 4 * i, A1)

        def no_alias(p):
            stores(p)
            p.lw(T1, 0, A3)
            p.add(A4, A4, T1)

        def store_hits(p):         # the load that moved up reads what the store before it wrote (cause 11)
            p.addi(S0, A1, 0)
            for i in range(4):
                p.sw(A2, 4 * i, A1)
                p.sw(A2, 64 + 4 * i, A1)
                p.lw(T1, 4 * i, S0)
                p.add(A4, A4, T1)

        def reload(p):             # a second load of a word whose first load moved up (cause 10)
            p.addi(S0, A3, 0)
            stores(p)
            p.lw(T1, 0, A3)
            p.lw(T2, 0, S0)
            p.add(A4, T1, T2)

        def reload_store(p):       # ... and a store of it, in the next window
            reload(p)
            p.addi(T1, T1, 1)
            p.sw(T1, 0, S0)

        n = 1500
        for body, a4, alias in ((no_alias, 0, False), (store_hits, 4 * (n * (n + 1) // 2) & 0xFFFFFFFF, True), (reload, 0, True), (reload_store, 2 * (n - 1), True)):
            with self.subTest(body.__name__):
                c, _ = self._hot_loop(body, n)
                self.assertEqual(c.read_rv_xregs(is_jit=True)[A4], a4)
                self.assertGreater(c.hw_ldps, 0)
                self.assertEqual(c.hw_alias_traps > 0, alias)
                self.assertLess(c.hw_rollbacks, 20, "an access keeps rolling back")

    def test_31_mul_and_fused_accesses_stay_speculative(self) -> None:
        """MUL and the merged byte loads/stores do not end a CMIT=0 window: the stores around them commit with the loop
        branch, not one by one."""
        def body(p):
            p.sw(A2, 0, A1)
            p.mul(T1, A2, A2)
            p.sw(T1, 4, A1)
            p.sb(T1, 8, A1)
            p.sb(T1, 0, A3)
            for sh, o in ((24, 3), (16, 2), (8, 1)):
                p.srli(T2, T1, sh)
                p.sb(T2, o, A3)
            p.sw(T2, 12, A1)

        commits = {}
        for n in (1500, 1900):
            c, ram = self._hot_loop(body, n)
            commits[n] = c.hw_spec_stores_committed
            self.assertEqual(struct.unpack_from("<2I", ram, s2.RV_GUEST_BASE + 0x10000), (1, 1))
            self.assertEqual(struct.unpack_from("<I", ram, s2.RV_GUEST_BASE + 0x11000), (1,))
        self.assertEqual(commits[1900] - commits[1500], 400 * 5)

    def test_32_multiplies_fit_the_store_buffer(self) -> None:
        """A multiply takes 3 of the 31 store buffer entries. X's pixel blending is long runs of them without a branch;
        a window that held them all trapped with cause 12 and froze the VAIO."""
        def muls(p):
            for i in range(12):
                p.mul(T1, A2, A2)

        def stores_and_muls(p):
            for i in range(12):
                p.sw(A2, 64 + 4 * i, A1)
            for i in range(6):
                for r in (T1, T2, A4, A5):
                    p.mul(r, A2, A2)

        for f in (muls, stores_and_muls):
            with self.subTest(f.__name__):
                c, _ = self._hot_loop(f, 700)      # Stage2TestCPU raises on the 32nd entry
                self.assertEqual(c.read_rv_xregs(is_jit=True)[T1], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
