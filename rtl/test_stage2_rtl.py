#!/usr/bin/env python3
"""Run the real Stage-2 Native TM5 VLIW RV32GC+Sv32+OpenSBI CMS directly on Verilator RTL.

Builds `rv32_stage2_cms.build_rv32_stage2()` (19,960 B of native TM5 VLIW bundles),
assembles a real RV32GC+Sv32+OpenSBI guest program (exercising RV32I, RV32C 2-byte
aligned fetch, unaligned byte/half/word memory ops, RV32M mul/div, RV32A atomics,
Sv32 2-level + 4 MiB superpage virtual memory translation, 16550 UART MMIO -> COM1
0x3F8 + VGA 0xB8000 mirror, and OpenSBI BASE + SHUTDOWN -> port 0xF4), and executes
the whole stack cycle-accurately on `tm5_core` in Verilator.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tm5"))

from rv32_stage2_cms import build_rv32_stage2

RV_ENTRY = 0x80400000
UART_MMIO = 0x10000000


class RV32Asm:
    """Minimal RV32I + M + A + C + Zicsr + Sv32 assembler for RTL bring-up tests."""

    def __init__(self, base: int = RV_ENTRY):
        self.base = base
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []

    def pc(self) -> int:
        return self.base + len(self.buf)

    def label(self, name: str) -> None:
        self.labels[name] = self.pc()

    def w32(self, word: int) -> None:
        self.buf.extend(struct.pack("<I", word & 0xFFFFFFFF))

    def w16(self, half: int) -> None:
        self.buf.extend(struct.pack("<H", half & 0xFFFF))

    # --- Encoding helpers ---
    def r(self, op: int, rd: int, f3: int, rs1: int, rs2: int, f7: int) -> None:
        self.w32((f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op)

    def i(self, op: int, rd: int, f3: int, rs1: int, imm: int) -> None:
        assert -2048 <= imm <= 2047, f"I-imm out of range: {imm}"
        self.w32(((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op)

    def s(self, op: int, f3: int, rs1: int, rs2: int, imm: int) -> None:
        assert -2048 <= imm <= 2047, f"S-imm out of range: {imm}"
        u = imm & 0xFFF
        self.w32(((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1F) << 7) | op)

    def u(self, op: int, rd: int, imm20: int) -> None:
        self.w32((imm20 & 0xFFFFF000) | (rd << 7) | op)

    def b_lbl(self, f3: int, rs1: int, rs2: int, lbl: str) -> None:
        self.fixups.append((len(self.buf), "B", lbl, (rs2 << 20) | (rs1 << 15) | (f3 << 12) | 0x63))
        self.w32(0)

    def j_lbl(self, rd: int, lbl: str) -> None:
        self.fixups.append((len(self.buf), "J", lbl, (rd << 7) | 0x6F))
        self.w32(0)

    # --- Instructions ---
    def lui(self, rd: int, imm: int) -> None:
        self.u(0x37, rd, imm)

    def li(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFF
        lo = val & 0xFFF
        if lo >= 0x800:
            lo -= 0x1000
        hi = (val - lo) & 0xFFFFFFFF
        if hi == 0:
            self.addi(rd, 0, lo)
        else:
            self.lui(rd, hi)
            if lo != 0:
                self.addi(rd, rd, lo)

    def addi(self, rd: int, rs1: int, imm: int) -> None: self.i(0x13, rd, 0, rs1, imm)
    def slli(self, rd: int, rs1: int, sh: int) -> None:  self.i(0x13, rd, 1, rs1, sh & 31)
    def srli(self, rd: int, rs1: int, sh: int) -> None:  self.i(0x13, rd, 5, rs1, sh & 31)
    def srai(self, rd: int, rs1: int, sh: int) -> None:  self.i(0x13, rd, 5, rs1, 0x400 | (sh & 31))
    def add(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 0, a, b, 0x00)
    def sub(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 0, a, b, 0x20)
    def sll(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 1, a, b, 0x00)
    def srl(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 5, a, b, 0x00)
    def sra(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 5, a, b, 0x20)
    def xor(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 4, a, b, 0x00)

    # RV32M
    def mul(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 0, a, b, 0x01)
    def mulh(self, rd: int, a: int, b: int) -> None:     self.r(0x33, rd, 1, a, b, 0x01)
    def div(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 4, a, b, 0x01)
    def rem(self, rd: int, a: int, b: int) -> None:      self.r(0x33, rd, 6, a, b, 0x01)

    # RV32A
    def amoadd_w(self, rd: int, rs2: int, rs1: int) -> None: self.r(0x2F, rd, 2, rs1, rs2, 0x00)
    def lr_w(self, rd: int, rs1: int) -> None:               self.r(0x2F, rd, 2, rs1, 0, 0x08)
    def sc_w(self, rd: int, rs2: int, rs1: int) -> None:     self.r(0x2F, rd, 2, rs1, rs2, 0x0C)

    # Loads / Stores
    def lb(self, rd: int, rs1: int, imm: int = 0) -> None:  self.i(0x03, rd, 0, rs1, imm)
    def lh(self, rd: int, rs1: int, imm: int = 0) -> None:  self.i(0x03, rd, 1, rs1, imm)
    def lw(self, rd: int, rs1: int, imm: int = 0) -> None:  self.i(0x03, rd, 2, rs1, imm)
    def lbu(self, rd: int, rs1: int, imm: int = 0) -> None: self.i(0x03, rd, 4, rs1, imm)
    def lhu(self, rd: int, rs1: int, imm: int = 0) -> None: self.i(0x03, rd, 5, rs1, imm)
    def sb(self, rs2: int, rs1: int, imm: int = 0) -> None: self.s(0x23, 0, rs1, rs2, imm)
    def sh(self, rs2: int, rs1: int, imm: int = 0) -> None: self.s(0x23, 1, rs1, rs2, imm)
    def sw(self, rs2: int, rs1: int, imm: int = 0) -> None: self.s(0x23, 2, rs1, rs2, imm)

    # Branches / System / CSR
    def beq(self, a: int, b: int, lbl: str) -> None:  self.b_lbl(0, a, b, lbl)
    def bne(self, a: int, b: int, lbl: str) -> None:  self.b_lbl(1, a, b, lbl)
    def blt(self, a: int, b: int, lbl: str) -> None:  self.b_lbl(4, a, b, lbl)
    def jal(self, rd: int, lbl: str) -> None:         self.j_lbl(rd, lbl)
    def jalr(self, rd: int, rs1: int, imm: int = 0) -> None: self.i(0x67, rd, 0, rs1, imm)
    def ecall(self) -> None:                          self.w32(0x00000073)
    def csrw(self, csr: int, rs1: int) -> None:       self.i(0x73, 0, 1, rs1, csr)
    def sfence_vma(self) -> None:                     self.r(0x73, 0, 0, 0, 0, 0x09)

    # RV32C compressed helpers
    def c_addi(self, rd: int, nzimm: int) -> None:
        u = nzimm & 0x3F
        self.w16(((u >> 5) << 12) | ((rd & 31) << 7) | ((u & 0x1F) << 2) | 0x01)

    def c_add(self, rd: int, rs2: int) -> None:
        self.w16(0x9002 | ((rd & 31) << 7) | ((rs2 & 31) << 2))

    def finalize(self) -> bytes:
        out = bytearray(self.buf)
        for off, kind, lbl, base_w in self.fixups:
            rel = self.labels[lbl] - (self.base + off)
            if kind == "B":
                assert -4096 <= rel <= 4094 and (rel & 1) == 0, (lbl, rel)
                u = rel & 0x1FFF
                w = base_w | (((u >> 12) & 1) << 31) | (((u >> 5) & 0x3F) << 25) \
                           | (((u >> 1) & 0xF) << 8) | (((u >> 11) & 1) << 7)
            else:
                assert -(1 << 20) <= rel < (1 << 20) and (rel & 1) == 0, (lbl, rel)
                u = rel & 0x1FFFFF
                w = base_w | (((u >> 20) & 1) << 31) | (((u >> 1) & 0x3FF) << 21) \
                           | (((u >> 11) & 1) << 20) | (((u >> 12) & 0xFF) << 12)
            struct.pack_into("<I", out, off, w)
        return bytes(out)


def build_rv32_selftest() -> bytes:
    """Build a compact RV32GC+Sv32+OpenSBI guest binary testing every major subsystem."""
    a = RV32Asm(RV_ENTRY)
    # Register aliases: x1=ra, x5..x7=t0..t2, x10..x17=a0..a7, x18..x21=s2..s5
    ra, t0, t1, t2 = 1, 5, 6, 7
    a0, a1, a6, a7 = 10, 11, 16, 17
    s2, s3, s4 = 18, 19, 20

    # --- 1. RV32I + RV32C (including 2-byte aligned 32-bit fetch!) ---
    a.li(t0, -16)              # 0xFFFFFFF0
    a.srai(t1, t0, 2)          # -4 (0xFFFFFFFC)
    a.li(t2, -4)
    a.bne(t1, t2, "fail")

    a.li(t0, 10)
    a.c_addi(t0, 5)            # 16-bit compressed! PC is now 2 mod 4!
    a.li(t1, 15)               # 32-bit instruction at 2 mod 4 -> forces unaligned ld32_phys!
    a.bne(t0, t1, "fail")
    a.c_add(t0, t1)            # 16-bit compressed! t0 = 30; PC back to 0 mod 4
    a.li(t1, 30)
    a.bne(t0, t1, "fail")

    # --- 2. RV32M (mul, mulh, div, rem) ---
    a.li(t0, -123456)
    a.li(t1, 789)
    a.mul(t2, t0, t1)
    a.li(s2, (-123456 * 789) & 0xFFFFFFFF)
    a.bne(t2, s2, "fail")

    a.li(t0, 1000003)
    a.li(t1, 97)
    a.div(t2, t0, t1)
    a.li(s2, 1000003 // 97)
    a.bne(t2, s2, "fail")
    a.rem(t2, t0, t1)
    a.li(s2, 1000003 % 97)
    a.bne(t2, s2, "fail")

    # --- 3. Byte / halfword / word loads & stores across all byte lanes in guest RAM ---
    # Scratch buffer at 0x80500000
    a.li(s3, 0x80500000)
    a.li(t0, 0xAABBCCDD)
    a.sw(t0, s3, 0)            # 32-bit store at +0
    a.lw(t1, s3, 0)            # 32-bit load at +0
    a.bne(t0, t1, "fail")
    a.lhu(t1, s3, 2)           # 16-bit load at +2 -> 0xAABB
    a.li(t2, 0xAABB)
    a.bne(t1, t2, "fail")
    a.lb(t1, s3, 3)            # 8-bit signed load at +3 -> 0xFFFFFFAA
    a.li(t2, 0xFFFFFFAA)
    a.bne(t1, t2, "fail")
    a.li(t0, 0x55)
    a.sb(t0, s3, 1)            # 8-bit store at +1 -> word becomes 0xAABB55DD
    a.li(t0, 0x1234)
    a.sh(t0, s3, 2)            # 16-bit store at +2 -> word becomes 0x123455DD
    a.lw(t1, s3, 0)
    a.li(t2, 0x123455DD)
    a.bne(t1, t2, "fail")

    # --- 4. RV32A atomics (amoadd.w, lr.w / sc.w) ---
    a.li(t0, 40)
    a.sw(t0, s3, 16)
    a.li(t1, 2)
    a.addi(s2, s3, 16)
    a.amoadd_w(t2, t1, s2)     # t2 = old (40), mem = 42
    a.bne(t2, t0, "fail")
    a.lr_w(t0, s2)             # t0 = 42
    a.addi(t0, t0, 8)          # t0 = 50
    a.sc_w(t2, t0, s2)         # t2 = 0 (success), mem = 50
    a.bne(t2, 0, "fail")
    a.lw(t1, s2, 0)
    a.li(t2, 50)
    a.bne(t1, t2, "fail")

    # --- 5. Sv32 Virtual Memory (4 MiB superpage + 4 KiB remapped page) ---
    # Root L1 PT at 0x80510000, L0 PT at 0x80511000
    # - VA 0x80400000 (vpn1 = 0x201): 4 MiB identity superpage -> PA 0x80400000 (V|R|W|X|A|D = 0xCF)
    # - VA 0x10000000 (vpn1 = 0x040): 4 MiB identity superpage -> PA 0x10000000 (UART MMIO, V|R|W|A|D = 0xC7)
    # - VA 0xC0001000 (vpn1 = 0x300, vpn0 = 1): 4 KiB leaf -> PA 0x80500000 (V|R|W|A|D = 0xC7)
    a.li(s4, 0x80510000)       # L1 root PT
    # L1[0x201] = ((0x80400000 >> 12) << 10) | 0xCF
    a.li(t0, ((0x80400000 >> 12) << 10) | 0xCF)
    a.li(t2, 0x80510000 + 0x201 * 4)
    a.sw(t0, t2, 0)
    # L1[0x040] = ((0x10000000 >> 12) << 10) | 0xC7
    a.li(t0, ((0x10000000 >> 12) << 10) | 0xC7)
    a.sw(t0, s4, 0x040 * 4)
    # L1[0x300] = ((0x80511000 >> 12) << 10) | 0x01 (non-leaf pointer to L0)
    a.li(t0, ((0x80511000 >> 12) << 10) | 0x01)
    a.li(t2, 0x80510000 + 0x300 * 4)
    a.sw(t0, t2, 0)
    # L0[1] at 0x80511004 = ((0x80500000 >> 12) << 10) | 0xC7
    a.li(t1, 0x80511000)
    a.li(t0, ((0x80500000 >> 12) << 10) | 0xC7)
    a.sw(t0, t1, 4)

    # Enable Sv32: satp = (1 << 31) | (0x80510000 >> 12)
    a.li(t0, 0x80000000 | (0x80510000 >> 12))
    a.csrw(0x180, t0)
    a.sfence_vma()

    # Store 0xCAFEBABE through remapped VA 0xC0001020 and read back through identity PA 0x80500020!
    a.li(t0, 0xC0001020)
    a.li(t1, 0xCAFEBABE)
    a.sw(t1, t0, 0)
    a.lw(t2, s3, 0x20)         # s3 == 0x80500000 (covered by 4 MiB superpage 0x80400000..0x80800000)
    a.bne(t1, t2, "fail")

    # --- 6. OpenSBI BASE version check (EID=0x10, FID=0 -> a0=0, a1=0x02000000) ---
    a.li(a7, 0x10)
    a.li(a6, 0)
    a.ecall()
    a.bne(a0, 0, "fail")
    a.li(t0, 0x02000000)
    a.bne(a1, t0, "fail")

    # --- 7. Print PASS message via 16550 UART MMIO (through Sv32!) and SBI SHUTDOWN ---
    a.jal(a0, "after_pass_str")
    # Inline null-terminated ASCII string (4-byte aligned via padding)
    msg = b"RV32GC+SV32 ON TM5 RTL PASS\n\x00"
    msg += b"\x00" * ((4 - len(msg) % 4) % 4)
    a.buf.extend(msg)
    a.label("after_pass_str")
    a.jal(ra, "uart_puts")

    # OpenSBI legacy SHUTDOWN (EID=8) -> Stage-2 writes 0 to ISA port 0x00F4
    a.li(a7, 8)
    a.ecall()

    a.label("fail")
    a.jal(a0, "after_fail_str")
    fmsg = b"RV32GC+SV32 FAIL\n\x00\x00\x00"
    a.buf.extend(fmsg)
    a.label("after_fail_str")
    a.jal(ra, "uart_puts")
    a.li(a7, 8)
    a.ecall()

    # uart_puts(a0 = ptr): writes bytes to 16550 UART THR at 0x10000000
    a.label("uart_puts")
    a.li(t0, UART_MMIO)
    a.label("uart_loop")
    a.lbu(t1, a0, 0)
    a.beq(t1, 0, "uart_done")
    a.sb(t1, t0, 0)
    a.addi(a0, a0, 1)
    a.jal(0, "uart_loop")
    a.label("uart_done")
    a.jalr(0, ra, 0)

    return a.finalize()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sim", nargs="?",
                    default=str(ROOT / "build" / "tm5-rtl" / "tm5-rtl-sim"))
    ap.add_argument("--budget", type=int, default=2_000_000)
    ap.add_argument("--vcd", default=None)
    args = ap.parse_args()

    cms_code, labels = build_rv32_stage2()
    rv_bin = build_rv32_selftest()
    print(f"Built Stage-2 CMS ({len(cms_code)} B, {len(cms_code)//8} bundles, "
          f"entry={labels['stage2_entry']:#x}) + RV32GC+Sv32 guest ({len(rv_bin)} B)")

    with tempfile.TemporaryDirectory(prefix="tm5-stage2-rtl-") as tmp:
        cms_path = Path(tmp) / "stage2_cms.bin"
        rv_path = Path(tmp) / "rv32_selftest.bin"
        cms_path.write_bytes(cms_code)
        rv_path.write_bytes(rv_bin)

        cmd = [
            args.sim,
            "--stage2", str(cms_path),
            "--rv32", str(rv_path),
            "--rv32-load", hex(RV_ENTRY),
            "--rv32-entry", hex(RV_ENTRY),
            "--budget", str(args.budget),
        ]
        if args.vcd:
            cmd += ["--vcd", args.vcd]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.stderr:
            print(proc.stderr.strip())
        if proc.returncode != 0:
            raise AssertionError(f"Stage-2 RTL exited rc={proc.returncode}, stdout={proc.stdout!r}")
        if proc.stdout != "RV32GC+SV32 ON TM5 RTL PASS\n":
            raise AssertionError(f"Unexpected UART output: {proc.stdout!r}")
        if 'stage2-vga0: "RV32GC+SV32 ON TM5 RTL PASS"' not in proc.stderr:
            raise AssertionError(f"VGA text mirror mismatch: {proc.stderr!r}")

    print("STAGE-2 NATIVE TM5 RV32GC+SV32+OPENSBI RTL TEST PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
