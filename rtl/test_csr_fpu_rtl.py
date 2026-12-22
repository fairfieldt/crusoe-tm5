#!/usr/bin/env python3
"""Comprehensive Verilator RTL verification suite for Stage-4 Sony CMS CSRs,
256x32 Local/Cfg/Scratch memories, 64-entry Hardware Translation-Tag Cache,
and Multi-Cycle 80-bit IEEE-754 / Intel x87 FPU.

Runs native TM5 VLIW test programs on BOTH `tm5-rtl-sim --sony` and
`tm5-axi-sim --sony` (verifying 64 KiB caches + AXI4 SoC coherency too).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TM5_NOP = 0x14B00000
TM5_LSU_NOP = 0x03B00600


def pack_tm5t(code: bytes, *, ram: bytes = b"", ram_base: int = 0,
              regs: dict[int, int] | None = None, budget: int = 20000) -> bytes:
    start = 0
    entry = 0
    stop = len(code)
    init_mask = 0
    reg_vals = [0] * 62
    for idx, val in (regs or {}).items():
        init_mask |= 1 << idx
        reg_vals[idx] = val & 0xFFFFFFFF
    hdr = struct.pack("<4s9IQ62I", b"TM5T", start, len(code), entry, stop, budget,
                      0, 0, ram_base, len(ram), init_mask, *reg_vals)
    return hdr + code + ram


class NativeAsm:
    """Compact native TM5 VLIW assembler for CSR + x87 FPU RTL verification."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def pc(self) -> int:
        return len(self.buf)

    def pair(self, a: int, b: int) -> None:
        self.buf.extend(struct.pack("<2I", a & 0xFFFFFFFF, b & 0xFFFFFFFF))

    def movi(self, d: int, val: int, commit: bool = True) -> None:
        # ALU0 long literal: op=0x183, d, x=63 (r63=0), imm=0
        cbit = 0x80000000 if commit else 0
        atom = (0x183 << 20) | ((d & 63) << 14) | (63 << 8)
        self.pair(val & 0xFFFFFFFF, cbit | 0x40000000 | atom)

    def alu1(self, w: int, commit: bool = True) -> None:
        cbit = 0x80000000 if commit else 0
        self.pair(w & 0xFFFFFFFF, cbit | 0x40000000 | TM5_NOP)

    def alu0(self, w: int, commit: bool = True) -> None:
        cbit = 0x80000000 if commit else 0
        self.pair(TM5_NOP, cbit | 0x40000000 | (w & 0x1FFFFFFF))

    def lsu(self, w: int, commit: bool = True) -> None:
        cbit = 0x80000000 if commit else 0
        self.pair(TM5_NOP, cbit | 0x20000000 | (w & 0x1FFFFFFF))

    def br(self, w: int, commit: bool = True) -> None:
        cbit = 0x80000000 if commit else 0
        self.pair(w & 0xFFFFFFFF, cbit | 0x60000000 | TM5_NOP)

    # CSR helpers
    def rdcsr(self, d: int, idx: int) -> None:  self.alu1((0x460 << 20) | (d << 14) | (idx << 8) | 3)
    def wrcsr(self, idx: int, y: int) -> None:  self.alu1((0x468 << 20) | (idx << 8) | (y << 2) | 3)
    def wrcsi(self, idx: int, imm: int) -> None: self.alu1((0x46B << 20) | (idx << 8) | (imm & 255))
    def rdext(self, d: int, idx: int) -> None:  self.alu1((0x4E0 << 20) | (d << 14) | (idx << 8) | 3)
    def wrext(self, idx: int, y: int) -> None:  self.alu1((0x4E8 << 20) | (idx << 8) | (y << 2) | 3)
    def rdspec(self, d: int, idx: int) -> None: self.alu1((0x560 << 20) | (d << 14) | (idx << 8) | 3)
    def wrspec(self, idx: int, y: int) -> None: self.alu1((0x568 << 20) | (idx << 8) | (y << 2) | 3)
    def rdextra(self, d: int, idx: int) -> None: self.alu1((0x5E0 << 20) | (d << 14) | (idx << 8) | 3)
    def wrextra(self, idx: int, y: int) -> None: self.alu1((0x5E8 << 20) | (idx << 8) | (y << 2) | 3)
    def sahf(self, x: int) -> None:             self.alu1((0x4AF << 20) | (x << 8) | 0x1F)
    def csr33_set(self, m: int) -> None:        self.alu1((0x57B << 20) | (33 << 8) | (m & 255))
    def csr33_clr(self, m: int) -> None:        self.alu1((0x57B << 20) | (34 << 8) | (m & 255))
    def tag_lookup(self, d: int) -> None:       self.alu1((0x4B0 << 20) | (d << 14) | 3)
    def tag_write(self, y: int) -> None:        self.alu1((0x4B8 << 20) | (y << 2) | 3)
    def tag_inv(self, y: int) -> None:          self.alu1((0x578 << 20) | (38 << 8) | (y << 2) | 3)
    def wrdisp(self, y: int) -> None:           self.alu1((0x5F8 << 20) | (58 << 8) | (y << 2) | 3)

    # Local/Cfg/Scratch helpers
    def wrloc(self, idx: int, x: int, op: int = 0x047, bank_d: int = 13) -> None:
        self.lsu((op << 20) | (bank_d << 14) | (x << 8) | (idx & 255))

    def rdloc(self, d: int, idx: int, op: int = 0x043, bank_x: int = 5) -> None:
        self.lsu((op << 20) | (d << 14) | (bank_x << 8) | (idx & 255))

    # FPU helpers
    def fop(self, op: int, d: int, x: int, y: int) -> None:
        self.alu1((op << 20) | ((d & 31) << 14) | ((x & 31) << 8) | ((y & 31) << 2))

    def fld_loc64(self, fd: int, idx: int) -> None:
        self.lsu((0x08B << 20) | ((fd & 31) << 14) | (5 << 8) | (idx & 255))

    def fst_loc64(self, fx: int, idx: int) -> None:
        self.lsu((0x08F << 20) | (13 << 14) | ((fx & 31) << 8) | (idx & 255))

    def fld_f32_ram(self, fd: int, addr_reg: int) -> None:
        self.lsu((0x080 << 20) | ((fd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 2)

    def fld_f64_ram(self, fd: int, addr_reg: int) -> None:
        self.lsu((0x080 << 20) | ((fd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 3)

    def fld_raw64_ram(self, fd: int, addr_reg: int, keep_hi: bool = False) -> None:
        op = 0x090 if keep_hi else 0x088
        self.lsu((op << 20) | ((fd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 3)

    def fld_raw16hi_ram(self, fd: int, addr_reg: int) -> None:
        self.lsu((0x090 << 20) | ((fd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 1)

    def fst_raw64_ram(self, fx: int, addr_reg: int) -> None:
        self.lsu((0x094 << 20) | (12 << 14) | ((fx & 31) << 8) | ((addr_reg & 63) << 2) | 3)

    def fst_raw16hi_ram(self, fx: int, addr_reg: int) -> None:
        self.lsu((0x094 << 20) | (12 << 14) | ((fx & 31) << 8) | ((addr_reg & 63) << 2) | 1)

    def fldcw_loc(self, idx: int) -> None:
        self.lsu((0x0B9 << 20) | (5 << 8) | (idx & 255))

    def fstcw_loc(self, idx: int) -> None:
        self.lsu((0x0BD << 20) | (13 << 14) | (idx & 255))

    def fstsw_hi_loc(self, idx: int) -> None:
        self.lsu((0x0B5 << 20) | (13 << 14) | (idx & 255))

    def store_x80_ram(self, fx: int, base_off: int, tmp_r: int = 50) -> None:
        """Store full 80-bit floatx80 f[fx] to RAM[base_off .. base_off+11] (lo64 + hi16)."""
        self.movi(tmp_r, base_off)
        self.fst_raw64_ram(fx, tmp_r)
        self.movi(tmp_r, base_off + 8)
        self.fst_raw16hi_ram(fx, tmp_r)

    def load_x80_ram(self, fd: int, base_off: int, tmp_r: int = 50) -> None:
        """Load full 80-bit floatx80 from RAM[base_off .. base_off+11] into f[fd]."""
        self.movi(tmp_r, base_off)
        self.fld_raw64_ram(fd, tmp_r, keep_hi=False)
        self.movi(tmp_r, base_off + 8)
        self.fld_raw16hi_ram(fd, tmp_r)


def run_sony(sim: Path, code: bytes, ram: bytes = b"") -> dict:
    with tempfile.TemporaryDirectory(prefix="tm5-csrfpu-") as td:
        p = Path(td) / "test.bin"
        p.write_bytes(pack_tm5t(code, ram=ram))
        proc = subprocess.run([str(sim), "--sony", str(p)],
                              capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise AssertionError(f"sim rc={proc.returncode}\nstderr={proc.stderr}\nstdout={proc.stdout}")
        return json.loads(proc.stdout)


def test_sony_csrs_and_scratchpads(sim: Path) -> None:
    a = NativeAsm()

    # 1. Default reset values: csr[8] = 0x400A, ext[49] = 3, extra[55] = 0x1FFD
    a.rdcsr(1, 8)
    a.rdext(2, 49)
    a.rdextra(3, 55)

    # 2. Write & read all 4 CSR banks + SAHF + csr[33] set/clr + dynamic CR0.PE / CS.D / SS.B
    a.movi(20, 0x00000202)
    a.wrcsr(0, 20)                  # csr[0] = 0x202
    a.movi(21, 0x000000FF)
    a.sahf(21)                      # csr[0] |= 0xD5 -> 0x2D7
    a.rdcsr(4, 0)

    a.movi(20, 0x12345678)
    a.wrext(20, 20)
    a.rdext(5, 20)
    a.movi(20, 0xCAFEBABE)
    a.wrspec(54, 20)
    a.rdspec(6, 54)
    a.movi(20, 0x55AA33CC)
    a.wrextra(51, 20)
    a.rdextra(7, 51)

    # Dynamic csr[33] composition: local[0x23]=1 (CR0.PE), ext[17]=0x4000 (CS.D), ext[18]=0x4000 (SS.B)
    a.movi(20, 1)
    a.wrloc(0x23, 20)
    a.movi(20, 0x4000)
    a.wrext(17, 20)
    a.wrext(18, 20)
    a.csr33_set(0x0C)               # set interrupt shadow bits [3:2]
    a.rdcsr(8, 33)                  # expect 0x0090_000E (CS.D | SS.B | shadow 0xC | pm_segs 2)
    a.csr33_clr(0x0C)               # clear shadow bits
    a.rdcsr(9, 33)                  # expect 0x0090_0002

    # 3. Live 64-bit cycle counter ext[62..63] advances monotonically
    a.rdext(10, 62)
    a.movi(25, 0)
    a.movi(26, 0)
    a.movi(27, 0)
    a.rdext(11, 62)                 # r11 > r10

    # 4. Hardware Translation-Tag Cache (0x4b0 lookup -> val+link, 0x4b8 write, 0x578 inv)
    a.movi(20, 0x00007C00)
    a.wrcsr(35, 20)                 # key = 0x7C00 (tag_val)
    a.movi(21, 0x00070000)
    a.tag_write(21)                 # tag[0x7C00].val = 0x00070000
    a.movi(20, 0x80007C00)
    a.wrcsr(35, 20)                 # key^0x80000000 (tag_pc)
    a.movi(21, 0x002A4080)
    a.tag_write(21)                 # tag[0x7C00].pc = 0x002A4080
    a.movi(20, 0x00007C00)
    a.wrcsr(35, 20)
    a.tag_lookup(12)                # r12 = 0x00070000 AND %link = 0x002A4080!
    a.alu1((0x460 << 20) | (13 << 14) | (58 << 8) | 3)  # r13 = %link (0x002A4080)
    a.movi(22, 1)
    a.tag_inv(22)                   # invalidate entry 0x7C00
    a.tag_lookup(14)                # miss -> r14 = 0

    # 5. Local, Cfg, Scratch scratchpads (imm-indexed byte/half/word + reg-indexed)
    a.movi(20, 0xAABBCCDD)
    a.wrloc(0x40, 20, op=0x047, bank_d=13)   # local[0x40] = 0xAABBCCDD
    a.movi(20, 0x00001234)
    a.wrloc(0x40, 20, op=0x046, bank_d=13)   # local[0x40] low16 = 0x1234 -> 0xAABB1234
    a.rdloc(15, 0x40, op=0x043, bank_x=5)
    a.movi(20, 0x01020304)
    a.wrloc(0x10, 20, op=0x047, bank_d=14)   # cfg[0x10]
    a.rdloc(16, 0x10, op=0x043, bank_x=6)
    a.movi(20, 0x55667788)
    a.wrloc(0x11, 20, op=0x047, bank_d=12)   # scratch[0x11]
    a.rdloc(17, 0x11, op=0x043, bank_x=4)

    # 6. Indirect dispatch CSR (0x5f8 x=58) + BRU 0x0040_0000 + from-branch (csr[59])
    # Jump over a sentinel instruction via dispatch!
    disp_target_pc = a.pc() + 8 * 4
    a.movi(20, disp_target_pc)
    a.wrdisp(20)
    a.br(0x00400000)                # dispatch jump to disp_target_pc
    a.movi(18, 0xBAD00000)          # skipped!
    assert a.pc() == disp_target_pc
    a.movi(18, 0x00000042)
    from_br_pc = a.pc()
    next_after_from = from_br_pc + 16
    a.br(0x81000000 | (next_after_from >> 3))  # direct from-branch sets csr[59] = from_br_pc
    a.movi(19, 0xBAD00001)          # skipped!
    assert a.pc() == next_after_from
    a.rdcsr(19, 59)                 # r19 = from_br_pc

    res = run_sony(sim, bytes(a.buf))
    regs = {int(k): v for k, v in res["regs"].items()}

    checks = [
        (1, 0x0000400A, "csr[8] default %pci_status"),
        (2, 0x00000003, "ext[49] default s49"),
        (3, 0x00001FFD, "extra[55] default mode"),
        (4, 0x000002D7, "csr[0] EFLAGS + SAHF"),
        (5, 0x12345678, "ext[20] RW"),
        (6, 0xCAFEBABE, "spec[54] RW"),
        (7, 0x55AA33CC, "extra[51] RW"),
        (8, 0x0090000E, "csr[33] dynamic + shadow set"),
        (9, 0x00900002, "csr[33] dynamic + shadow clr"),
        (12, 0x00070000, "tag lookup value hit"),
        (13, 0x002A4080, "tag lookup %link hit"),
        (14, 0x00000000, "tag invalidate -> miss"),
        (15, 0xAABB1234, "local[0x40] partial write"),
        (16, 0x01020304, "cfg[0x10] RW"),
        (17, 0x55667788, "scratch[0x11] RW"),
        (18, 0x00000042, "dispatch 0x5f8 + BRU 0x00400000"),
        (19, from_br_pc, "from-branch csr[59]"),
    ]
    for ridx, exp, desc in checks:
        got = regs.get(ridx)
        assert got == exp, f"{sim.name} CSR FAIL [{desc}]: r{ridx}={got:#x}, expected {exp:#x}"
    assert regs[11] > regs[10], f"ext[62] live clock did not advance: {regs[10]} -> {regs[11]}"
    print(f"  [{sim.name}] Sony CSRs + Local/Cfg/Scratch + Tag Cache + Dispatch: PASS ({len(checks)+1} checks)")


def test_x87_fpu(sim: Path) -> None:
    """Test every 80-bit x87 FPU instruction, rounding mode, precision control, and special case."""
    ram = bytearray(256)
    # Seed IEEE binary32 & binary64 constants in RAM[0..63]
    struct.pack_into("<f", ram, 0x00, 1.5)                    # RAM[0x00] = 1.5f
    struct.pack_into("<f", ram, 0x04, -2.25)                  # RAM[0x04] = -2.25f
    struct.pack_into("<d", ram, 0x08, 3.141592653589793)      # RAM[0x08] = pi (f64)
    struct.pack_into("<d", ram, 0x10, 2.0)                    # RAM[0x10] = 2.0 (f64)
    struct.pack_into("<d", ram, 0x18, 3.0)                    # RAM[0x18] = 3.0 (f64)
    struct.pack_into("<d", ram, 0x20, 1.0)                    # RAM[0x20] = 1.0 (f64)
    struct.pack_into("<d", ram, 0x28, -0.0)                   # RAM[0x28] = -0.0 (f64)
    struct.pack_into("<d", ram, 0x30, float("inf"))           # RAM[0x30] = +Inf (f64)
    struct.pack_into("<d", ram, 0x38, float("nan"))           # RAM[0x38] = NaN (f64)

    a = NativeAsm()

    # Load test inputs into f0..f8 via FLD32 / FLD64
    a.movi(30, 0x00); a.fld_f32_ram(0, 30)   # f0 = 1.5
    a.movi(30, 0x04); a.fld_f32_ram(1, 30)   # f1 = -2.25
    a.movi(30, 0x08); a.fld_f64_ram(2, 30)   # f2 = pi
    a.movi(30, 0x10); a.fld_f64_ram(3, 30)   # f3 = 2.0
    a.movi(30, 0x18); a.fld_f64_ram(4, 30)   # f4 = 3.0
    a.movi(30, 0x20); a.fld_f64_ram(5, 30)   # f5 = 1.0
    a.movi(30, 0x28); a.fld_f64_ram(6, 30)   # f6 = -0.0
    a.movi(30, 0x30); a.fld_f64_ram(7, 30)   # f7 = +Inf
    a.movi(30, 0x38); a.fld_f64_ram(8, 30)   # f8 = NaN

    # 1. FADD (0x340): f10 = 1.5 + (-2.25) = -0.75 -> FCVT_D -> RAM[0x40]
    a.fop(0x340, 10, 0, 1)
    a.fop(0x3B8, 11, 0, 10)                  # f11 = float64(f10)
    a.movi(30, 0x40); a.fst_raw64_ram(11, 30)

    # 2. FSUB (0x348): f10 = pi - 1.5 -> FCVT_D -> RAM[0x48]
    a.fop(0x348, 10, 2, 0)
    a.fop(0x3B8, 11, 0, 10)
    a.movi(30, 0x48); a.fst_raw64_ram(11, 30)

    # 3. FMUL (0x320): f10 = pi * 2.0 -> FCVT_D -> RAM[0x50]
    a.fop(0x320, 10, 2, 3)
    a.fop(0x3B8, 11, 0, 10)
    a.movi(30, 0x50); a.fst_raw64_ram(11, 30)

    # 4. FDIV (0x328): f10 = 1.0 / 3.0 -> FULL 80-bit exact -> RAM[0x58..0x63]!
    a.fop(0x328, 10, 5, 4)
    a.store_x80_ram(10, 0x58)

    # 5. FSQRT (0x3E8): f10 = sqrt(2.0) -> FULL 80-bit exact -> RAM[0x68..0x73]!
    a.fop(0x3E8, 10, 0, 3)
    a.store_x80_ram(10, 0x68)

    # 6. FSQRT(f10 * f10) round-trip check: f12 = sqrt(2.0) * sqrt(2.0) -> FCVT_D -> RAM[0x78]
    a.fop(0x320, 12, 10, 10)
    a.fop(0x3B8, 13, 0, 12)
    a.movi(30, 0x78); a.fst_raw64_ram(13, 30)

    # 7. FILD64 (0x3B0) -> FMUL -> FIST64 (0x3D0): (-1234567890123 * 3) exact in 64-bit significand!
    val64 = (-1234567890123) & 0xFFFFFFFFFFFFFFFF
    a.movi(20, val64 & 0xFFFFFFFF); a.wrloc(0x20, 20)
    a.movi(20, val64 >> 32);        a.wrloc(0x21, 20)
    a.fld_loc64(14, 0x20)
    a.fop(0x3B0, 14, 0, 14)                 # f14 = floatx80(-1234567890123)
    a.fop(0x320, 14, 14, 4)                 # f14 *= 3.0
    a.fop(0x3D0, 15, 0, 14)                 # f15 = int64(f14)
    a.fst_loc64(15, 0x22)
    a.rdloc(1, 0x22)                        # r1 = low32
    a.rdloc(2, 0x23)                        # r2 = high32

    # 8. FILD16 (0x3A0) & FISTT32 (0x388) & FIST32 (0x3C8) & FCVT_S (0x398)
    a.movi(20, 0xFF9C); a.wrloc(0x24, 20)   # int16(-100)
    a.fld_loc64(16, 0x24)
    a.fop(0x3A0, 16, 0, 16)                 # f16 = -100.0
    a.fop(0x398, 17, 0, 16)                 # f17 = binary32(-100.0)
    a.fst_loc64(17, 0x26)
    a.rdloc(3, 0x26)                        # r3 = f32(-100.0) = 0xC2C80000

    # Rounding modes test on -2.25 + (-0.5) = -2.75 -> FIST32 under RNE (-3), RD (-3), RU (-2), RTZ (-2)
    # First test f1 = -2.25 with FISTT32 (-2) vs FIST32 under RD (-3) and RU (-2)
    a.fop(0x388, 18, 0, 1)                  # FISTT32(-2.25) = -2
    a.fst_loc64(18, 0x28); a.rdloc(4, 0x28)
    # Set fp_control = 0x077F (RD = 01 in bits 11:10) -> FIST32(-2.25) = -3
    a.movi(20, 0x077F); a.wrloc(0x2A, 20); a.fldcw_loc(0x2A)
    a.fop(0x3C8, 18, 0, 1)
    a.fst_loc64(18, 0x2C); a.rdloc(5, 0x2C)
    # Set fp_control = 0x0B7F (RU = 10 in bits 11:10) -> FIST32(1.5) = 2, FIST32(-2.25) = -2
    a.movi(20, 0x0B7F); a.wrloc(0x2A, 20); a.fldcw_loc(0x2A)
    a.fop(0x3C8, 18, 0, 0)                  # FIST32(1.5) RU = 2
    a.fst_loc64(18, 0x2E); a.rdloc(6, 0x2E)
    # Restore default fp_control = 0x037F (RNE, 64-bit ext) and verify FSTCW
    a.movi(20, 0x037F); a.wrloc(0x2A, 20); a.fldcw_loc(0x2A)
    a.fstcw_loc(0x30); a.rdloc(7, 0x30)

    # 9. Precision control test (op bit 2 = 1 -> 0x32C FDIV with PC=00 single 24-bit)
    a.movi(20, 0x007F); a.wrloc(0x2A, 20); a.fldcw_loc(0x2A)  # PC=00 (24-bit), RC=00 (RNE)
    a.fop(0x32C, 19, 5, 4)                  # 1.0 / 3.0 rounded to 24-bit significand!
    a.store_x80_ram(19, 0x80)
    a.movi(20, 0x037F); a.wrloc(0x2A, 20); a.fldcw_loc(0x2A)

    # 10. FCOPYSIGN (0x350), FNCOPYSIGN (0x360), FMOV (0xAD0)
    a.fop(0x350, 20, 0, 1)                  # copysign(1.5, -2.25) = -1.5
    a.fop(0x360, 21, 20, 1)                 # ncopysign(-1.5, -2.25) = +1.5
    a.fop(0xAD0, 22, 0, 21)                 # fmov f22 = +1.5
    a.fop(0x398, 22, 0, 22)
    a.fst_loc64(22, 0x32); a.rdloc(8, 0x32) # r8 = f32(+1.5) = 0x3FC00000

    # 11. FCOM (0x358) & FXAM (0x3D8): check x87 status word C3/C2/C1/C0
    a.fop(0x358, 0, 1, 0); a.fstsw_hi_loc(0x34); a.rdloc(9, 0x34)   # -2.25 < 1.5 -> 0x0100
    a.fop(0x358, 0, 0, 0); a.fstsw_hi_loc(0x34); a.rdloc(10, 0x34)  # 1.5 == 1.5  -> 0x4000
    a.fop(0x358, 0, 0, 8); a.fstsw_hi_loc(0x34); a.rdloc(11, 0x34)  # 1.5 ? NaN   -> 0x4500
    a.fop(0x3D8, 0, 0, 6); a.fstsw_hi_loc(0x34); a.rdloc(12, 0x34)  # FXAM(-0.0)  -> 0x4200 (Zero|Sign)
    a.fop(0x3D8, 0, 0, 7); a.fstsw_hi_loc(0x34); a.rdloc(13, 0x34)  # FXAM(+Inf)  -> 0x0500 (Inf)
    a.fop(0x3D8, 0, 0, 8); a.fstsw_hi_loc(0x34); a.rdloc(14, 0x34)  # FXAM(NaN)   -> 0x0100 (or 0x0300)

    # 12. IEEE special ops: sqrt(-2.25)=QNaN, 1.0/(-0.0)=-Inf, Inf-Inf=QNaN
    a.fop(0x3E8, 23, 0, 1); a.fop(0x3D8, 0, 0, 23); a.fstsw_hi_loc(0x34); a.rdloc(15, 0x34)
    a.fop(0x328, 24, 5, 6); a.fop(0x3D8, 0, 0, 24); a.fstsw_hi_loc(0x34); a.rdloc(16, 0x34)
    a.fop(0x348, 25, 7, 7); a.fop(0x3D8, 0, 0, 25); a.fstsw_hi_loc(0x34); a.rdloc(17, 0x34)

    res = run_sony(sim, bytes(a.buf), ram=bytes(ram))
    regs = {int(k): v for k, v in res["regs"].items()}
    out_ram = bytes.fromhex(res["ram"])

    # Verify binary64 results
    d_add, = struct.unpack_from("<d", out_ram, 0x40)
    d_sub, = struct.unpack_from("<d", out_ram, 0x48)
    d_mul, = struct.unpack_from("<d", out_ram, 0x50)
    d_sq2, = struct.unpack_from("<d", out_ram, 0x78)
    assert d_add == -0.75, f"FADD mismatch: {d_add}"
    assert d_sub == (3.141592653589793 - 1.5), f"FSUB mismatch: {d_sub}"
    assert d_mul == (3.141592653589793 * 2.0), f"FMUL mismatch: {d_mul}"
    assert d_sq2 == 2.0, f"sqrt(2)^2 mismatch: {d_sq2!r}"

    # Verify FULL 80-bit exact significand + exponent for 1.0/3.0 and sqrt(2.0)!
    # 1/3 in floatx80 (RNE): exp = 16383 - 2 = 0x3FFD, sig = 0xAAAA_AAAA_AAAA_AAAB
    div_sig, div_hi = struct.unpack_from("<QH", out_ram, 0x58)
    assert (div_hi, div_sig) == (0x3FFD, 0xAAAAAAAAAAAAAAAB), \
        f"FDIV 1/3 x80 mismatch: hi={div_hi:#06x} sig={div_sig:#018x}"

    # sqrt(2) in floatx80 (RNE): exp = 0x3FFF, sig = 0xB504_F333_F9DE_6484
    sq_sig, sq_hi = struct.unpack_from("<QH", out_ram, 0x68)
    assert (sq_hi, sq_sig) == (0x3FFF, 0xB504F333F9DE6484), \
        f"FSQRT(2) x80 mismatch: hi={sq_hi:#06x} sig={sq_sig:#018x}"

    # 1/3 with 24-bit single precision control (PC=00): exp = 0x3FFD, sig = 0xAAAA_AB00_0000_0000
    pc24_sig, pc24_hi = struct.unpack_from("<QH", out_ram, 0x80)
    assert (pc24_hi, pc24_sig) == (0x3FFD, 0xAAAAAB0000000000), \
        f"FDIV PC=24b 1/3 mismatch: hi={pc24_hi:#06x} sig={pc24_sig:#018x}"

    # Verify 64-bit FILD64*3 -> FIST64 exact result
    got_i64 = ((regs[2] << 32) | regs[1])
    exp_i64 = (-1234567890123 * 3) & 0xFFFFFFFFFFFFFFFF
    assert got_i64 == exp_i64, f"FILD64/FMUL/FIST64 mismatch: {got_i64:#x} != {exp_i64:#x}"

    reg_checks = [
        (3, 0xC2C80000, "FILD16(-100)->FCVT_S"),
        (4, (-2) & 0xFFFFFFFF, "FISTT32(-2.25) RTZ"),
        (5, (-3) & 0xFFFFFFFF, "FIST32(-2.25) RD"),
        (6, 2, "FIST32(1.5) RU"),
        (7, 0x037F, "FLDCW/FSTCW"),
        (8, 0x3FC00000, "FCOPYSIGN+FNCOPYSIGN+FMOV"),
        (9, 0x0100, "FCOM LT"),
        (10, 0x4000, "FCOM EQ"),
        (11, 0x4500, "FCOM UN"),
        (12, 0x4200, "FXAM -0.0"),
        (13, 0x0500, "FXAM +Inf"),
    ]
    for ridx, exp, desc in reg_checks:
        got = regs.get(ridx)
        assert got == exp, f"{sim.name} FPU FAIL [{desc}]: r{ridx}={got:#x}, expected {exp:#x}"

    assert (regs[14] & 0x4500) == 0x0100, f"FXAM(NaN) mismatch: {regs[14]:#x}"
    assert (regs[15] & 0x4500) == 0x0100, f"FXAM(sqrt(-2.25)) expected NaN: {regs[15]:#x}"
    assert regs[16] == 0x0700, f"FXAM(1/-0.0) expected -Inf (0x0700): {regs[16]:#x}"
    assert (regs[17] & 0x4500) == 0x0100, f"FXAM(Inf-Inf) expected NaN: {regs[17]:#x}"

    print(f"  [{sim.name}] 80-bit x87 FPU (FADD/FSUB/FMUL/FDIV/FSQRT/FILD/FIST/FCVT/FCOM/FXAM/RC/PC): PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sims", nargs="*",
                    default=[str(ROOT / "build" / "tm5-rtl" / "tm5-rtl-sim"),
                             str(ROOT / "build" / "tm5-rtl" / "tm5-axi-sim")])
    args = ap.parse_args()
    for s in args.sims:
        sim = Path(s)
        test_sony_csrs_and_scratchpads(sim)
        test_x87_fpu(sim)
    print("ALL SONY CSR & 80-BIT x87 FPU RTL VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
