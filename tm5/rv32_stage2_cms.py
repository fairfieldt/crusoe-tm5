#!/usr/bin/env python3
"""Stage-2 Native TM5800 VLIW RV32GC + Sv32 + OpenSBI CMS Frontend.

Self-contained native TM5 VLIW binary dynamically loaded into CMS RAM via
Stage-1 WRMSR 0x8086C0DF (flags=2, permanent takeover). Executes 100% natively
on the TM5800 CPU inside qemu-system-tm5 (and real TM5800 hardware) with zero
host Python in the execution loop.

Memory map:
  CMS RAM:
    0x00400000..0x00430000  Stage-2 native TM5 VLIW code (~40 KiB)
    0x00430000..0x0043FFF0  Native CMS stack (r47)
    0x00440000..0x00440FFF  RV32 CPU state (x0..x31, CSRs, UART, PLIC, f0..f31)
    0x00450000..0x00451FFF  ITLB (1024 x 8B direct-mapped)
    0x00452000..0x00453FFF  DTLB_R (1024 x 8B direct-mapped)
    0x00454000..0x00455FFF  DTLB_W (1024 x 8B direct-mapped)

  x86 Guest Physical RAM (CR0.PG = 0, flat identity):
    0x00000000..0x00FFFFFF  BIOS / MBR / Stage-2 descriptor
    0x01000000..0x03000000  RV32 physical RAM 0x80000000..0x82000000 (32 MiB)
                            Mapping: guest_phys = rv_phys - 0x7F000000
                            (supports up to 64 MiB: 0x01000000..0x05000000)

Stage-2 Entry ABI (passed by Stage-1 WRMSR 0x8086C0DF):
  r40 (arg0) = RV32 physical entry PC (e.g. 0x80400000)
  r41 (arg1) = RV32 physical FDT address (e.g. 0x81F00000, passed in a1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

from cms_mod_loader import (
    CC_A,
    CC_AE,
    CC_B,
    CC_BE,
    CC_E,
    CC_NE,
    MASK32,
    TM5_NOP,
    TM5Asm,
    _imm,
    _rr,
)
from rv32_stage2_s4 import emit_s4_cycle, emit_s4_init, emit_s4_poll
from rv32_stage2_trap import emit_trap_report

# Signed & sign-bit branch condition codes (execute.c:901-928)
CC_S = 8    # negative (S=1)
CC_NS = 9   # non-negative (S=0)
CC_L = 12   # signed <
CC_GE = 13  # signed >=
CC_LE = 14  # signed <=
CC_G = 15   # signed >

# Stage-2 CMS RAM addresses (1 MiB Stage-2 code window @ 0x00400000..0x004FFFFF!)
STAGE2_CODE_BASE = 0x00400000
STAGE2_STACK_TOP = 0x0050FFF0
STAGE2_STATE_BASE = 0x00510000
STAGE2_ITLB_BASE = 0x00520000
STAGE2_DTLB_R_BASE = 0x00522000
STAGE2_DTLB_W_BASE = 0x00524000
TLB_ENTRIES = 1024

# RV32 physical memory & MMIO map
RV_RAM_BASE = 0x80000000
RV_RAM_SIZE = 64 << 20        # 64 MiB (0x04000000; x86 guest PA 0x01000000..0x05000000)
RV_GUEST_BASE = 0x01000000    # x86 guest physical base for RV32 RAM
RV_RAM_OFF = (RV_RAM_BASE - RV_GUEST_BASE) & MASK32  # 0x7F000000
UART_BASE = 0x10000000
I8042_BASE = 0x10001000
ACPI_IO_BASE = 0x10002000
PLIC_BASE = 0x0C000000
PLIC_SIZE = 0x00600000
UART_IRQ = 10
PCI_IRQ = 11
I8042_IRQ = 12
# PCI Bus-0 ECAM (1 MiB @ 0x30000000) backed by x86 warm-loader snapshot @ 0x00040000 / BAR masks @ 0x00050000
PCI_ECAM_BASE = 0x30000000
PCI_ECAM_SIZE = 0x00100000
PCI_CFG_GUEST_PA = 0x00040000
PCI_MASK_GUEST_PA = 0x00050000
# ATI Mobility Radeon M6 linear framebuffer aperture (4 MiB @ 0xF0000000, mirrored in DRAM @ 0x05000000).
# When pci_passthru=True, Linux RV32 reserves [0xC03FF000..0xFFFFFFFF], so PCI MMIO windows are placed at
# CPU PA 0x40000000..0x402FFFFF -> PCI 0xE8000000..0xE82FFFFF and 0x48000000..0x4FFFFFFF -> PCI 0xF0000000..0xF7FFFFFF
# (both share the exact constant translation +0xA8000000!).
FB_BASE = 0xF0000000
FB_PCI_CPU_BASE = 0x48000000
PCI_MMIO_CPU_BASE = 0x40000000
PCI_MMIO_TRANSLATE = (0xE8000000 - PCI_MMIO_CPU_BASE) & MASK32  # 0xA8000000
FB_SIZE = 0x00400000
FB_VRAM_SIZE = 0x08000000
FB_SHADOW_BASE = 0x05000000

# Permanent pinned TM5 native registers (r16..r31, never clobbered)
R_PC = 16
R_PRIV = 17
R_SATP = 18
R_SSTATUS = 19
R_STATE = 20
R_ITLB = 21
R_DTLB_R = 22
R_DTLB_W = 23
R_RAM_OFF = 24
R_RAM_SIZE = 25
R_TIME_LO = 26
R_TIME_HI = 27
R_STCMP_LO = 28
R_STCMP_HI = 29
R_RESV = 30
R_IRQ_CNT = 31

# Scratch / decode registers (r32..r46, r48..r60; r47 = native SP)
R_INSN = 32
R_ILEN = 33
R_RD = 34
R_RS1 = 35
R_RS2 = 36
R_IMM = 37
R_T0 = 38
R_T1 = 39
R_T2 = 40
R_T3 = 41
R_T4 = 42
R_T5 = 43
R_T6 = 44
R_T7 = 45
R_T8 = 46
R_SP = 47
R_A0 = 48
R_A1 = 49
R_A2 = 50
R_A3 = 51
R_M0 = 52
R_M1 = 53
R_M2 = 54
R_M3 = 55
R_M4 = 56
R_M5 = 57
R_LR_SAVE = 58
R_TMP = 59
R_TMP2 = 60
R_FP_DIRTY = 61            # Dedicated live 32-bit bitmask of dirty JIT w0..w29 FP regs

# Offsets inside STAGE2_STATE_BASE (0x00440000)
# +0x000..+0x07C: x0..x31
OFF_SIE = 0x080
OFF_STVEC = 0x084
OFF_SCOUNTEREN = 0x088
OFF_SENVCFG = 0x08C
OFF_SSCRATCH = 0x090
OFF_SEPC = 0x094
OFF_SCAUSE = 0x098
OFF_STVAL = 0x09C
OFF_SIP = 0x0A0
OFF_FCSR = 0x0A4
OFF_UART_IER = 0x0A8
OFF_UART_FCR = 0x0AC
OFF_UART_LCR = 0x0B0
OFF_UART_MCR = 0x0B4
OFF_UART_SCR = 0x0B8
OFF_UART_DLL = 0x0BC
OFF_UART_DLM = 0x0C0
OFF_UART_THRE = 0x0C4
OFF_PLIC_PRIO = 0x0C8      # UART IRQ 10 priority
OFF_PLIC_EN_S0 = 0x0CC     # ctx 1 enable word 0
OFF_PLIC_THR_S = 0x0D0     # ctx 1 threshold
OFF_PLIC_CLM_S = 0x0D4     # ctx 1 claimed
OFF_PLIC_EN_M0 = 0x0D8     # ctx 0 enable word 0
OFF_PLIC_THR_M = 0x0DC     # ctx 0 threshold
OFF_PLIC_CLM_M = 0x0E0     # ctx 0 claimed
OFF_VGA_POS = 0x0E4        # 80x25 VGA text console cursor (0..1999)
OFF_PLIC_PRIO_PCI = 0x0E8  # PCI IRQ 11 priority (bridged to Slave 8259A IRR bit 1 = IRQ 9)
OFF_PCI_SIZING_ADDR = 0x0EC  # Active PCI BAR sizing snapshot offset (0xFFFFFFFF = inactive)
OFF_F_BASE = 0x100         # f0..f31 (32 * 8 = 256 bytes, +0x100..+0x1FC)
# Hardware TM5800 FPU control cache & scratch (+0x260..+0x27F, 8-byte aligned;
# clear of JIT counters at +0x200..+0x254 and JIT_FP_SCORE_BASE at +0x300..+0x37F)
OFF_HW_FPCR = 0x260        # Cached 16-bit TM5800 FPCR currently loaded via FLDCR
OFF_FP_SCRATCH = 0x268     # 16B (8B-aligned) HW FPU transfer scratch (+0x268..+0x277)
OFF_HW_PCI_ADDR = 0x29C    # Latched PCI Type-1 CONFIG_ADDRESS for TM5800 local6[0x0B/0x13/0x1B] engine
OFF_FMA_SCRATCH = 0x2A0    # 32B (8B-aligned) exact FMA operand/FPSR scratch (+0x2A0..+0x2BF)
OFF_JIT_FP_SYNC = 0x278    # 0 = w0..w29 live as f64 for JIT; 1 = reload from OFF_F_BASE
OFF_JIT_FP_DIRTY = 0x27C   # Compile-time spill slot for R_FP_DIRTY (r61) around jit_compile_block
# CMS-side 256-entry PS/2 ring buffer (drains hardware i8042 port 0x64/0x60 during redraws).
# Placed at +0xC00..+0x10FF to leave +0x200..+0xBFF clear for Phase 2 JIT state & stub queue.
OFF_PS2_HEAD = 0xC00       # read index (0..255)
OFF_PS2_TAIL = 0xC04       # write index (0..255)
OFF_PS2_POLL = 0xC08       # i8042 poll in check_irqs / jit_check_irqs: last TSC (hw_tsc_time) or divider
OFF_PCI_POLL = 0xC0C       # PCI IRQ 9 poll in jit_check_irqs: last TSC (hw_tsc_time) or divider
# A read of ports 0x64 / 0xA0 takes microseconds, so busy guests poll them by time, not by instruction count.
PS2_POLL_CYCLES = 430_000  # 0.5 ms at 860 MHz: under one PS/2 byte time
PCI_POLL_CYCLES = 110_000  # 128 us
OFF_PLIC_PRIO_I8042 = 0xC10  # i8042 PS/2 FIFO IRQ 12 priority
OFF_PS2_BUF = 0xD00        # 256 x 4B entries: (hw_status << 8) | data_byte (+0xD00..+0x10FF)

# RISC-V architectural constants
SSTATUS_SIE = 1 << 1
SSTATUS_SPIE = 1 << 5
SSTATUS_SPP = 1 << 8
SSTATUS_FS = 3 << 13
SSTATUS_SUM = 1 << 18
SSTATUS_MXR = 1 << 19
SSTATUS_SD = 1 << 31
SSTATUS_MASK = SSTATUS_SIE | SSTATUS_SPIE | SSTATUS_SPP | SSTATUS_FS | SSTATUS_SUM | SSTATUS_MXR

IRQ_SSIP = 1 << 1
IRQ_STIP = 1 << 5
IRQ_SEIP = 1 << 9

CAUSE_INSN_MISALIGNED = 0
CAUSE_INSN_ACCESS = 1
CAUSE_ILLEGAL_INSN = 2
CAUSE_BREAKPOINT = 3
CAUSE_LOAD_MISALIGNED = 4
CAUSE_LOAD_ACCESS = 5
CAUSE_STORE_MISALIGNED = 6
CAUSE_STORE_ACCESS = 7
CAUSE_ECALL_U = 8
CAUSE_INSN_PAGE_FAULT = 12
CAUSE_LOAD_PAGE_FAULT = 13
CAUSE_STORE_PAGE_FAULT = 15
CAUSE_IRQ_BIT = 0x80000000


MTLR_RET_GAP = 5                                  # molecules between MTLR and RET/CALL_LINK (QUIRKS 1.4)


class RV32Asm(TM5Asm):
    """Extended TM5 VLIW assembler with full integer/shift/guest-mem macros."""

    def __init__(self) -> None:
        super().__init__(commit_default=True, lsu_delay=2, load_delay=2, st_cms_delay=2)
        self._uid = 0

    def alu1(self, slot1_word: int, *, commit: bool | None = None) -> None:
        w = slot1_word & MASK32
        if self.load_delay > 0 and (w & 0xFFF00000) in (0x46800000, 0x4E800000):
            # WRCSR (468) / WRCSR1 (4e8) reads source register y = (w >> 2) & 63
            self._wait_loads([(w >> 2) & 63], commit=commit)
        super().alu1(slot1_word, commit=commit)

    def lsu(self, atom: int, *, commit: bool | None = None) -> None:
        op = (atom >> 20) & 0x1FF
        d = (atom >> 14) & 63
        x = (atom >> 8) & 63
        y = (atom >> 2) & 63
        if op == 0x047 and self.lsu_delay > 0:
            # ST local6[imm8], x_reg (op=0x047, d=14): wait for x_reg lsu_delay
            while x != 63 and x in self._recent_writes[-self.lsu_delay:]:
                self.nop(commit=commit)
        elif op == 0x008 and self.lsu_delay > 0:
            # VA->PA translate probe (op=0x008, x=48, y=va_reg, k=1; stock CMS 0x11ae70): wait for y
            while y != 63 and y in self._recent_writes[-self.lsu_delay:]:
                self.nop(commit=commit)
        super().lsu(atom, commit=commit)
        if op in (0x043, 0x008):
            # LD local6[imm8], d (op=0x43) or VA->PA translate (op=0x008): mark d as in-flight load
            self._recent_writes[-1] = None if d in (62, 63) else d
            self._recent_loads[-1] = None if d in (62, 63) else d

    def mtlr(self, y: int, *, commit: bool | None = None) -> None:
        # RET/CALL_LINK read %link early: 5 molecules after MTLR it is right at every alignment, also with cache
        # misses around it, 3 or 4 after it is not (QUIRKS 1.4). A FENCE works too, but costs 9 cycles more.
        super().mtlr(y, commit=commit)
        for _ in range(MTLR_RET_GAP):
            self.nop(commit=commit)

    def mtlr_inval(self, y: int, *, commit: bool | None = None) -> None:
        # MTLR for INVAL: 3 NOPs + FENCE (Bank-0 Stage-4 0x052658..0x052680).
        super().mtlr(y, commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)
        self.fence(commit=commit)

    def _br_raw(self, word: int, *, commit: bool | None = None) -> int:
        # Real TM5800 silicon load latency (load_delay=2) crosses branches/calls/rets,
        # and ALU->LSU delay (lsu_delay=2) can cross unconditional br/call/ret.
        # Never insert between cmp/test/fcom and conditional br_cc/fbr_cc unless a load is still in flight.
        top3 = (word >> 29) & 7
        while self.load_delay > 0 and any(r is not None for r in self._recent_loads[-self.load_delay:]):
            self.nop(commit=commit)
        if top3 not in (5, 6) and self.lsu_delay > 0:
            while any(r is not None for r in self._recent_writes[-self.lsu_delay:]):
                self.nop(commit=commit)
        if top3 not in (5, 6) and self.st_cms_delay > 0:
            while any(self._recent_cms_stores[-self.st_cms_delay:]):
                self.nop(commit=commit)
        if top3 not in (5, 6) and self.load_delay > 0:
            # Drain in-flight FPU control/ALU latencies across unconditional branches/calls/rets
            # (Rule 12 FST/FIST latency is enforced directly at the FST/FIST site in TM5Asm.lsu).
            max_fp = max(self._fpcr_ready, max(self._w_fpu_ready))
            self._wait_fp_until(max_fp, commit=commit)
        return super()._br_raw(word, commit=commit)

    def _br_alu0_raw(self, word: int, alu0_atom: int, *, commit: bool | None = None) -> int:
        """Emit 64-bit form=3 `{BRU | ALU0}` molecule (drains load_delay=2; caller ensures target has no immediate LSU hazard)."""
        while self.load_delay > 0 and any(r is not None for r in self._recent_loads[-self.load_delay:]):
            self.nop(commit=commit)
        off = len(self.code)
        self.code.extend(struct.pack("<II", word & MASK32, self._cbit(commit) | 0x60000000 | (alu0_atom & 0x1FFFFFFF)))
        d = (alu0_atom >> 14) & 63
        self._record_write(None if d in (62, 63) else d)
        return off

    def br_alu0(self, label: str, alu0_atom: int, *, commit: bool | None = None) -> None:
        off = self._br_alu0_raw(0x80000000, alu0_atom, commit=commit)
        self._patches.append((off, 0x80000000, label))

    def br_cc_alu0(self, cc: int, label: str, alu0_atom: int, *, commit: bool | None = None) -> None:
        prefix = (5 << 29) | ((cc & 15) << 25)
        off = self._br_alu0_raw(prefix, alu0_atom, commit=commit)
        self._patches.append((off, prefix, label))

    def ret_alu0(self, alu0_atom: int, *, commit: bool | None = None) -> None:
        self._br_alu0_raw(0x00000000, alu0_atom, commit=commit)

    def vga_mark(self, col: int, ch: str, *, vga_sel: int = 25, attr: int = 0x2F) -> None:
        """Write a single `sr8`-paced diagnostic marker char at row 24, `col` (clobbers R_TMP, R_TMP2)."""
        w = self.uid("vmk_w")
        self.label(w)
        self.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
        self.testi(R_TMP2, 8, commit=True)
        self.br_cc(CC_E, w, commit=True)
        self.movl(R_TMP, 0x000B8000 + (24 * 80 + col) * 2)
        self.movl(R_TMP2, (attr << 8) | (ord(ch) & 0xFF))
        self.st16_vga(R_TMP, R_TMP2, vga_sel=vga_sel, commit=True)
        self.fence(commit=True)

    def _vga_hex32(
        self,
        row: int,
        col: int,
        val_reg: int,
        regs: tuple[int, int, int, int],
        *,
        vga_sel: int = 25,
        attr: int = 0x0F,
        step: int = 4,
    ) -> None:
        r_val, r_vram, r_cnt, r_dig = regs
        self.mov(r_val, val_reg)
        self.movl(r_vram, 0x000B8000 + (row * 80 + col) * 2)
        self.addi(r_cnt, 63, 8)
        loop = self.uid("vhx_l")
        dig = self.uid("vhx_d")
        self.label(loop)
        self.shri(r_dig, r_val, 28)
        self.shli(r_val, r_val, 4)
        self.cmpi(r_dig, 10)
        self.br_cc(CC_B, dig)
        self.addi(r_dig, r_dig, 7)
        self.label(dig)
        self.addi(r_dig, r_dig, ord("0"))
        self.orl(r_dig, r_dig, attr << 8)
        w = self.uid("vhx_w")
        self.label(w)
        self.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
        self.testi(R_TMP2, 8, commit=True)
        self.br_cc(CC_E, w, commit=True)
        self.st16_vga(r_vram, r_dig, vga_sel=vga_sel, commit=True)
        self.fence(commit=True)
        self.addi(r_vram, r_vram, step)
        self.addi(r_cnt, r_cnt, -1)
        self.cmpi(r_cnt, 0)
        self.br_cc(CC_NE, loop)

    def vga_hex32_at(self, row: int, col: int, val_reg: int, *, vga_sel: int = 25, attr: int = 0x0F, step: int = 4) -> None:
        """Write 8 hex digits of `val_reg` at `(row, col)` (clobbers R_M0..R_M3, R_TMP2)."""
        self._vga_hex32(row, col, val_reg, (R_M0, R_M1, R_M2, R_M3), vga_sel=vga_sel, attr=attr, step=step)

    def vga_hex32_scratch(
        self, row: int, col: int, val_reg: int, *, vga_sel: int = 25, attr: int = 0x0F, step: int = 4
    ) -> None:
        """Write 8 hex digits of `val_reg` at `(row, col)` without touching R_M0..R_M5/J_LR (clobbers R_T5..R_T8, R_TMP2)."""
        if val_reg in (R_T5, R_T6, R_T7, R_T8, R_TMP2):
            raise ValueError(f"vga_hex32_scratch val_reg={val_reg} conflicts with scratch registers")
        self._vga_hex32(row, col, val_reg, (R_T5, R_T6, R_T7, R_T8), vga_sel=vga_sel, attr=attr, step=step)

    def uid(self, prefix: str = "L") -> str:
        self._uid += 1
        return f"{prefix}_{self._uid}"

    # --- Extra ALU0 ops verified in execute.c & sony.c.inc ---

    def and_(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x120, d, x, y), commit=commit)

    def or_(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x138, d, x, y), commit=commit)

    def andn(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x110, d, x, y), commit=commit)

    def ori(self, d: int, x: int, imm7: int, *, commit: bool | None = None) -> None:
        assert 0 <= imm7 <= 127
        self.alu0(_imm(0x13B, d, x, imm7), commit=commit)

    def andl(self, d: int, x: int, lit: int, *, commit: bool | None = None) -> None:
        self.alu0_lit(_imm(0x1A3, d, x, 0), lit, commit=commit)

    def orl(self, d: int, x: int, lit: int, *, commit: bool | None = None) -> None:
        self.alu0_lit(_imm(0x1BB, d, x, 0), lit, commit=commit)

    def testl(self, x: int, lit: int, *, commit: bool | None = None) -> None:
        self.alu0_lit(_imm(0x1E3, 62, x, 0), lit, commit=commit)

    def srai(self, d: int, x: int, sh: int, *, commit: bool | None = None) -> None:
        # Real TM5800 shifter & shladd live strictly in ALU1 (w0) — 0 hits in ALU0 in Sony CMS!
        assert 0 <= sh <= 31
        self.alu1(_imm(0x08B, d, x, sh), commit=commit)

    def sll(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        # Real TM5800 silicon variable shifts require pre-encoded shift control via
        # ALU1 op 0x07B (imm=0x0B for sll, 0x0F for srl, 0x07 for sra; 100% of Sony CMS).
        tmp = R_TMP2 if R_TMP in (d, x, y) else R_TMP
        self.alu1(_imm(0x07B, tmp, y, 0x0B), commit=commit)
        self.alu1(_rr(0x090, d, x, tmp), commit=commit)

    def srl(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        tmp = R_TMP2 if R_TMP in (d, x, y) else R_TMP
        self.alu1(_imm(0x07B, tmp, y, 0x0F), commit=commit)
        self.alu1(_rr(0x098, d, x, tmp), commit=commit)

    def sra(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        tmp = R_TMP2 if R_TMP in (d, x, y) else R_TMP
        self.alu1(_imm(0x07B, tmp, y, 0x07), commit=commit)
        self.alu1(_rr(0x088, d, x, tmp), commit=commit)

    def shladd(self, d: int, x: int, y: int, shift: int, *, commit: bool | None = None) -> None:
        # d = (x << shift) + y  (shift in 1, 2, 3) — ALU1 (w0) only on real TM5800 silicon!
        assert shift in (1, 2, 3)
        op = 0x040 + 8 * shift
        self.alu1(_rr(op, d, x, y), commit=commit)

    def nop(self, *, commit: bool | None = None) -> None:
        self.alu0(TM5_NOP, commit=commit)

    # --- Extra LSU ops (1/2/4-byte direct physical guest reads/stores: real CMS 4.3.0#7 selectors x=16 / d=24) ---

    def ld8_phys(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (16 << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def ld16_phys(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (16 << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def st8_guest(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Space 24 (#x86 physical store, #b #nm): real CMS 4.3.0#7 encoding, zero x86 TLB dependency
        self.lsu((0x44 << 20) | (24 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def st16_guest(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x44 << 20) | (24 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def st32_guest(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x44 << 20) | (24 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    # --- TM5800 Hardware-TLB Translated Guest Virtual Loads/Stores & Control Registers ---
    # All encodings verified directly against Sony VAIO CMS 4.3.0#7 (IRAM+0x080/+0x090,
    # 0x127cd0..0x127dc8, 0x1775a0..0x177690, 0x11a800..0x11a880).

    def ld8_guest_va(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Non-speculative guest virtual 8-bit load through TM5800 HW TLB (x=48; stock CMS 4.3.0#7 CMIT=1 encoding)
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (48 << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def ld16_guest_va(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (48 << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def ld32_guest_va(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (48 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def st8_guest_va(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Non-speculative guest virtual 8-bit store through TM5800 HW TLB (d=56; stock CMS 4.3.0#7 CMIT=1 encoding)
        self.lsu((0x44 << 20) | (56 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def st16_guest_va(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x44 << 20) | (56 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def st32_guest_va(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        self.lsu((0x44 << 20) | (56 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def ld32_phys_ldr(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Direct x86 physical DRAM 32-bit aligned load (`LDR`, op=0x50, x=16, k=3):
        # Exact stock Sony CMS 4.3.0#7 `0x117218`/`0x117598` CMIT=0 page-table walk encoding!
        self.lsu((0x50 << 20) | ((d & 63) << 14) | (16 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def ld_local5(self, d: int, imm8: int, *, commit: bool | None = None) -> None:
        # Read TM5800 Local Bank 5 scratchpad reg (op=0x43, x=5, imm8; stock 0x11b1b0..0x11b220)
        self.lsu((0x43 << 20) | ((d & 63) << 14) | (5 << 8) | (imm8 & 0xFF), commit=commit)

    def st_local5(self, imm8: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Write TM5800 Local Bank 5 scratchpad reg (op=0x47, d=13, x=val_reg, imm8; stock 0x11b0a8..0x11b128)
        self.lsu((0x47 << 20) | (13 << 14) | ((val_reg & 63) << 8) | (imm8 & 0xFF), commit=commit)

    def ld_local6(self, d: int, imm8: int, *, commit: bool | None = None) -> None:
        # Read TM5800 Local Bank 6 MMU/TLB control reg (op=0x43, x=6, imm8; e.g. 0x08=fault VA)
        self.lsu((0x43 << 20) | ((d & 63) << 14) | (6 << 8) | (imm8 & 0xFF), commit=commit)

    def st_local6(self, imm8: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Write TM5800 Local Bank 6 MMU/TLB control reg (op=0x47, d=14, x=val_reg, imm8;
        # e.g. 0x02=CPL/WP, 0x10=TLB VA, 0x18=TLB PTE commit, 0x20=TLB way, 0x40/0x48/0x50=uTLB, 0x59=IRAM unlock)
        self.lsu((0x47 << 20) | (14 << 14) | ((val_reg & 63) << 8) | (imm8 & 0xFF), commit=commit)

    def translate_va_to_pa(self, d: int, va_reg: int, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 `0x11ae70` VA->PA main-TLB lookup for IRAM+0x0B0 uTLB refill:
        #   op=0x008, d=dst, x=48, y=va_reg, k=1
        self.lsu((0x008 << 20) | ((d & 63) << 14) | (48 << 8) | ((va_reg & 63) << 2) | 1, commit=commit)

    def rdcsr_flags(self, d: int, *, commit: bool | None = None) -> None:
        # RDCSR d, 460:1 (exact CMS 4.3.0#7 0x175860/0x175870 saved flags)
        self.alu1(0x46000103 | ((d & 63) << 14), commit=commit)

    def wrcsr_flags(self, y: int, *, commit: bool | None = None) -> None:
        # WRCSR 460:1, y (exact CMS 4.3.0#7 0x177688/0x11a878 restore flags before RFE)
        self.alu1(0x46800103 | ((y & 63) << 2), commit=commit)

    def rdcsr_epc(self, d: int, *, commit: bool | None = None) -> None:
        # RDCSR1 d, 4e0:56 (exact CMS 4.3.0#7 0x112d58 exception PC: (top8 << 24) | (pc >> 3))
        self.alu1(0x4E003803 | ((d & 63) << 14), commit=commit)

    def wrcsr_epc(self, y: int, *, commit: bool | None = None) -> None:
        # WRCSR1 4e0:56, y + 3 NOPs (exact CMS 4.3.0#7 0x11a858..0x11a878 spacing before RFE)
        self.alu1(0x4E803803 | ((y & 63) << 2), commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)

    def wrcsr_iram_lo(self, y: int, *, commit: bool | None = None) -> None:
        # WRCSR1 4e0:60, y (IRAM patch w0; CMS 4.3.0#7 0x127cd0)
        self.alu1(0x4E803C03 | ((y & 63) << 2), commit=commit)

    def wrcsr_iram_hi(self, y: int, *, commit: bool | None = None) -> None:
        # WRCSR1 4e0:61, y (IRAM patch w1; CMS 4.3.0#7 0x127ce0)
        self.alu1(0x4E803D03 | ((y & 63) << 2), commit=commit)

    def wrcsr_iram_commit(self, y: int, *, commit: bool | None = None) -> None:
        # WRCSR1 4e0:51, y (commit w0/w1 into IRAM slot = 0x11000 + offset//8; CMS 4.3.0#7 0x127cf0)
        self.alu1(0x4E803303 | ((y & 63) << 2), commit=commit)

    def rfe(self, *, commit: bool | None = None) -> None:
        # BRU_IND_04 (0x04800000): return from fast IRAM+0x080..+0x0B0 handler to (CSR 4e0:56 & 0x7FFFFF) << 3
        self._br_raw(0x04800000, commit=commit)

    def rfe0(self, *, commit: bool | None = None) -> None:
        # BRU_IND_00 (0x00800000): return from IRAM+0x000/0x010 (vec1) handler!
        # Exact stock Sony CMS 4.3.0#7 `0x11a7e0..0x11a7f0`, `0x11b220..0x11b230`, `0x11b420..0x11b430`:
        # BR -> next 16B-aligned 128-bit form=0 bundle `00800000 94800003 14800003 03b00600`.
        lbl = self.uid("rfe0_tgt")
        if (self.here() & 15) == 0:
            self.nop(commit=commit)
        self.br(lbl, commit=commit)
        self.label(lbl)
        c = self.commit_default if commit is None else commit
        w3 = 0x83B00600 if c else 0x03B00600
        self.code.extend(struct.pack("<IIII", 0x00800000, 0x94800003, 0x14800003, w3))
        self._record_write(None)

    def rdcsr1_tsc_lo(self, d: int, *, commit: bool | None = None) -> None:
        # RDCSR1 d, 4e0:62 (exact CMS 4.3.0#7 0x0a5d10 TM5800 64-bit hardware TSC low 32 bits)
        self.alu1(0x4E003E03 | ((d & 63) << 14), commit=commit)

    def rdcsr1_tsc_hi(self, d: int, *, commit: bool | None = None) -> None:
        # RDCSR1 d, 4e0:63 (exact CMS 4.3.0#7 0x0a5d08/0x0a5d18 TM5800 64-bit hardware TSC high 32 bits)
        self.alu1(0x4E003F03 | ((d & 63) << 14), commit=commit)

    def emit_poll_due(self, off: int, cycles: int, skip: str, now: int, last: int) -> None:
        """Branch to `skip` unless `cycles` TSC cycles have passed since the stamp at `off`; else restamp it."""
        self.rdcsr1_tsc_lo(now)
        self.ld_state(last, off)
        self.sub(last, now, last)
        self.cmpl(last, cycles)
        self.br_cc(CC_B, skip)
        self.st_state(off, now)

    def emit_rd_hw_time(self, lo_reg: int, hi_reg: int, tmp_reg: int) -> None:
        # Tear-free 64-bit TM5800 hardware TSC (860.05 MHz) >> 6 = 13,438,281 Hz.
        # Exact CMS 4.3.0#7 0x0a5d08..0x0a5d20 wrap-free algorithm:
        #   hi_before = rdcsr1(63); lo = rdcsr1(62); hi_after = rdcsr1(63)
        #   if (int32_t)lo < 0: hi = hi_before; else: hi = hi_after
        self.rdcsr1_tsc_hi(hi_reg)
        self.rdcsr1_tsc_lo(lo_reg)
        self.rdcsr1_tsc_hi(tmp_reg)
        self.cmpi(lo_reg, 0)
        lbl_neg = self.uid("hwtsc_neg")
        self.br_cc(CC_S, lbl_neg)
        self.mov(hi_reg, tmp_reg)
        self.label(lbl_neg)
        self.shri(lo_reg, lo_reg, 6)
        self.shli(tmp_reg, hi_reg, 26)
        self.or_(lo_reg, lo_reg, tmp_reg)
        self.shri(hi_reg, hi_reg, 6)

    def st8_vga(self, addr_reg: int, val_reg: int, *, vga_sel: int = 25, commit: bool | None = None) -> None:
        self.lsu((0x44 << 20) | ((vga_sel & 63) << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def st32_vga(self, addr_reg: int, val_reg: int, *, vga_sel: int = 25, commit: bool | None = None) -> None:
        self.lsu((0x44 << 20) | ((vga_sel & 63) << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def ld8_mmio(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Uncached PCI/VGA MMIO 8-bit load (#86a): exact Sony CMS 4.3.0#7 encoding (0x000AAAB8..0x000AAAC8: FENCE, NOP, op=0x40 x=17 k=1)
        self.fence(commit=commit)
        self.nop(commit=commit)
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (17 << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def ld16_mmio(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Uncached PCI/VGA MMIO 16-bit load (#86a): exact Sony CMS 4.3.0#7 encoding (0x000AAA18..0x000AAA28: FENCE, NOP, op=0x40 x=17 k=2)
        self.fence(commit=commit)
        self.nop(commit=commit)
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (17 << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def ld32_mmio(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Uncached PCI/VGA MMIO 32-bit load (#86a): exact Sony CMS 4.3.0#7 encoding (0x000AB478/0x000AB608: FENCE, NOP, op=0x40 x=17 k=3)
        self.fence(commit=commit)
        self.nop(commit=commit)
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (17 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def in8_r0_r40(self, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 IN AL, DX encoding (op=0x040, d=0, x=18, y=40, k=1;
        # matches CMS 0x152280..0x152288 and qemu-tm5 sony.c.inc:4096)
        self.fence(commit=commit)
        self.lsu(0x040012A1, commit=commit)

    def in16_r0(self, port_reg: int, port4_reg: int, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 IN AX, DX pair (0x097958..0x097968 & 0x15db08..0x15db10):
        # FENCE; op=0x50 d=r0 x=18 y=port k=2; op=0x58 d=r0 x=18 y=port+4 k=2
        # Clear r0 first and add 2 committed NOPs after LDL so r0 is guaranteed settled on silicon.
        self.mov(0, 63, commit=commit)
        self.fence(commit=commit)
        self.lsu((0x50 << 20) | (0 << 14) | (18 << 8) | ((port_reg & 63) << 2) | 2, commit=commit)
        self.lsu((0x58 << 20) | (0 << 14) | (18 << 8) | ((port4_reg & 63) << 2) | 2, commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)

    def out16(self, port_reg: int, port4_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 OUT DX, AX pair (0x097ef0..0x097ef8 & 0x08fcd0..0x08fcd8):
        # op=0x54 d=10 x=val y=port k=2; op=0x5c d=10 x=val y=port+4 k=2
        self.lsu((0x54 << 20) | (10 << 14) | ((val_reg & 63) << 8) | ((port_reg & 63) << 2) | 2, commit=commit)
        self.lsu((0x5C << 20) | (10 << 14) | ((val_reg & 63) << 8) | ((port4_reg & 63) << 2) | 2, commit=commit)

    def in32_r0(self, port_reg: int, port4_reg: int, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 IN EAX, DX pair (0x0990c0..0x0990c8):
        # FENCE; op=0x50 d=r0 x=18 y=port k=3; op=0x58 d=r0 x=18 y=port+4 k=3
        self.mov(0, 63, commit=commit)
        self.fence(commit=commit)
        self.lsu((0x50 << 20) | (0 << 14) | (18 << 8) | ((port_reg & 63) << 2) | 3, commit=commit)
        self.lsu((0x58 << 20) | (0 << 14) | (18 << 8) | ((port4_reg & 63) << 2) | 3, commit=commit)
        self.nop(commit=commit)
        self.nop(commit=commit)

    def out32_r0(self, port_reg: int, port4_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Exact Sony CMS 4.3.0#7 OUT DX, EAX pair (0x099540..0x099548):
        # mov r0, val_reg; op=0x54 d=10 x=r0 y=port k=3; op=0x5c d=10 x=r0 y=port+4 k=3
        self.mov(0, val_reg, commit=commit)
        self.lsu((0x54 << 20) | (10 << 14) | (0 << 8) | ((port_reg & 63) << 2) | 3, commit=commit)
        self.lsu((0x5C << 20) | (10 << 14) | (0 << 8) | ((port4_reg & 63) << 2) | 3, commit=commit)

    # --- Hardware MMX 32x32->64 Multiply & Coupled SHLD|CATNE20 Divide-Step (verified in CMS 4.3.0#7) ---

    def st32_local5(self, idx: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 on-chip local5 scratchpad store (e.g. 0x0af270: op=0x047, d=29, x=val, imm=idx)
        assert idx in (8, 9)
        self.lsu((0x047 << 20) | (29 << 14) | ((val_reg & 63) << 8) | (idx & 0xFF), commit=commit)

    def ld32_local5(self, d: int, idx: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 on-chip local5 scratchpad load (e.g. 0x0af328: op=0x053, d=dst, x=21, imm=idx)
        assert idx in (8, 9)
        self.lsu((0x053 << 20) | ((d & 63) << 14) | (21 << 8) | (idx & 0xFF), commit=commit)

    def fild_local5(self, w_d: int, idx: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 FILD.local.64 wD, [local5+idx] (e.g. 0x0af278: op=0x08A, d=wD, x=21, imm=idx)
        assert 0 <= w_d < 32 and idx in (8, 9)
        self.lsu((0x08A << 20) | ((w_d & 63) << 14) | (21 << 8) | (idx & 0xFF), commit=commit)

    def fist_local5(self, idx: int, w_x: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 FIST.local.64 [local5+idx], wX (e.g. 0x0af388: op=0x08F, d=29, x=wX, imm=idx)
        assert 0 <= w_x < 32 and idx == 8
        self.lsu((0x08F << 20) | (29 << 14) | ((w_x & 63) << 8) | (idx & 0xFF), commit=commit)

    def imuls(self, w_d: int, w_x: int, w_y: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 MMX IMULS 32x32->64 signed (e.g. 0x0af360: ALU1 op=0x860, k=3; 110 hits, 100 CMIT=1)
        assert 0 <= w_d < 32 and 0 <= w_x < 32 and 0 <= w_y < 32
        self.alu1((0x860 << 20) | ((w_d & 63) << 14) | ((w_x & 63) << 8) | ((w_y & 63) << 2) | 3, commit=commit)

    def imulus(self, w_d: int, w_x: int, w_y: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 MMX IMULUS 32x32->64 unsigned (e.g. 0x097028: ALU1 op=0x868, k=3)
        assert 0 <= w_d < 32 and 0 <= w_x < 32 and 0 <= w_y < 32
        self.alu1((0x868 << 20) | ((w_d & 63) << 14) | ((w_x & 63) << 8) | ((w_y & 63) << 2) | 3, commit=commit)

    def div_start(self, q_reg: int, sh: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 __udivsi3/__divsi3 shift-into-CF setup (ALU1 op=0x097, sh in {1, 25})
        assert sh in (1, 25)
        self.alu1(_imm(0x097, q_reg, q_reg, sh), commit=commit)

    def div_step(self, rem_d: int, rem_x: int, den_y: int, q_reg: int, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 coupled restoring divide-step pair (Form 2):
        #   w0 (ALU1): CATNE20 rem_d, rem_x, den_y (op=0x068, k=3)
        #   w1 (ALU0): SHLD    q_reg, q_reg, 1     (op=0x0D7, imm=1)
        if self.load_delay > 0:
            self._wait_loads([rem_x, den_y, q_reg], commit=commit)
        w0 = (0x068 << 20) | ((rem_d & 63) << 14) | ((rem_x & 63) << 8) | ((den_y & 63) << 2) | 3
        w1 = self._cbit(commit) | 0x40000000 | _imm(0x0D7, q_reg, q_reg, 1)
        self.code.extend(struct.pack("<II", w0, w1))
        self._record_write(q_reg)

    def fbarr(self, *, commit: bool | None = None) -> None:
        # Stock CMS 4.3.0#7 divide-end barrier (ALU1 0x30B0000E, e.g. 0x174df8 / 0x174e68)
        self.alu1(0x30B0000E, commit=commit)

    # --- Call direct label (writes return PC to link) ---

    def call(self, label: str, *, commit: bool | None = None) -> None:
        off = self._br_raw(0x82000000, commit=commit)
        self._patches.append((off, 0x82000000, label))

    # --- High-level state & register-file macros ---

    def ld_state(self, d: int, off: int, tmp: int = R_TMP, *, commit: bool | None = None) -> None:
        if -128 <= off <= 127:
            self.addi(tmp, R_STATE, off, commit=commit)
        else:
            self.addl(tmp, R_STATE, off, commit=commit)
        self.ld32_cms(d, tmp, commit=commit)

    def st_state(self, off: int, val_reg: int, tmp: int = R_TMP, *, commit: bool | None = None) -> None:
        if tmp == val_reg:
            tmp = R_TMP2
        assert tmp != val_reg
        if -128 <= off <= 127:
            self.addi(tmp, R_STATE, off, commit=commit)
        else:
            self.addl(tmp, R_STATE, off, commit=commit)
        self.st32_cms(tmp, val_reg, commit=commit)

    def ld_xreg(self, d: int, idx_reg: int, tmp: int = R_TMP) -> None:
        if tmp == idx_reg:
            tmp = R_TMP2
        assert tmp != idx_reg
        self.shladd(tmp, idx_reg, R_STATE, 2)
        self.ld32_cms(d, tmp)

    def st_xreg(self, idx_reg: int, val_reg: int, tmp: int = R_TMP) -> None:
        if tmp in (idx_reg, val_reg):
            tmp = R_TMP2
        assert tmp not in (idx_reg, val_reg)
        # Guard x0 == 0
        skip = self.uid("x0")
        self.cmpi(idx_reg, 0)
        self.br_cc(CC_E, skip)
        self.shladd(tmp, idx_reg, R_STATE, 2)
        self.st32_cms(tmp, val_reg)
        self.label(skip)

    def ld_xreg_imm(self, d: int, idx: int, tmp: int = R_TMP) -> None:
        if idx == 0:
            self.mov(d, 63)
        else:
            self.ld_state(d, idx * 4, tmp)

    def st_xreg_imm(self, idx: int, val_reg: int, tmp: int = R_TMP) -> None:
        if idx != 0:
            self.st_state(idx * 4, val_reg, tmp)

    def ld_freg(self, d_lo: int, d_hi: int, idx_reg: int, tmp: int = R_TMP) -> None:
        if tmp == idx_reg:
            tmp = R_TMP2
        assert tmp != idx_reg
        # f[idx] at STATE + 0x100 + 8 * idx
        self.shladd(tmp, idx_reg, R_STATE, 3)
        self.addl(tmp, tmp, OFF_F_BASE)
        self.ld32_cms(d_lo, tmp)
        self.addi(tmp, tmp, 4)
        self.ld32_cms(d_hi, tmp)

    def st_freg(self, idx_reg: int, v_lo: int, v_hi: int, tmp: int = R_TMP) -> None:
        if tmp in (idx_reg, v_lo, v_hi):
            tmp = R_TMP2
        assert tmp not in (idx_reg, v_lo, v_hi)
        self.shladd(tmp, idx_reg, R_STATE, 3)
        self.addl(tmp, tmp, OFF_F_BASE)
        self.st32_cms(tmp, v_lo)
        self.addi(tmp, tmp, 4)
        self.st32_cms(tmp, v_hi)
        # RISC-V sstatus.FS: any FPR write marks FS = Dirty (3 << 13) for Linux lazy FPU save/restore
        self.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)

    def push(self, reg: int) -> None:
        self.addi(R_SP, R_SP, -4)
        self.st32_cms(R_SP, reg, commit=True)

    def pop(self, reg: int) -> None:
        self.ld32_cms(reg, R_SP)
        self.addi(R_SP, R_SP, 4)

    def push_lr(self, lr_reg: int) -> None:
        """Save %link on the native CMS stack without triggering the TM5800 CALL -> MFLR hazard.

        Real TM5800 silicon requires >= 1 intervening molecule after CALL before MFLR
        (0/779 call targets in stock CMS 4.3.0#7 place MFLR at molecule 0; 10 place it at
        molecule 1). Decrementing R_SP first is size-neutral (5 bundles, same as mflr+push)
        while preserving lsu_delay=2 for both R_SP and lr_reg.
        """
        self.addi(R_SP, R_SP, -4)
        self.mflr(lr_reg)
        self.st32_cms(R_SP, lr_reg, commit=True)


# =============================================================================
# Helper subroutines: TLB flush, Sv32 MMU, MMIO, Traps, SBI, MULDIV, FP, CSR
# =============================================================================

def _emit_tlb_flush(a: RV32Asm, *, enable_jit: bool = False, enable_hw_tlb: bool = False) -> None:
    """Subroutines `tlb_flush` and `tlb_flush_sw`:
      - `tlb_flush`: full TLB + O(1) JIT cache/TB flush (used by boot init, full
        `SFENCE.VMA x0, *`, and SBI RFNC).
      - `tlb_flush_sw`: zeroes all 1024 valid tags in ITLB, DTLB_R, DTLB_W (and
        flushes HW-TLB when enabled) WITHOUT flushing the 3.5 MiB JIT code cache.
        Used by `csrw satp` (Linux ASID context switches): every JIT TB already
        embeds & verifies full 32-bit `tag_satp == R_SATP`, so all running
        processes stay hot in the JIT cache across context switches!
    Both preserve `%link` and r1..r51.
    """
    a.label("tlb_flush")
    if enable_jit:
        from rv32_jit_vliw import (
            JIT_CODE_BASE,
            JIT_CODE_PAGE_BITMAP,
            JIT_T1_SEEN_BITMAP,
            JIT_T1_SEEN_BYTES,
            OFF_JIT_CURSOR,
            OFF_JIT_ECALL_NAT,
            OFF_JIT_FLUSHES,
            OFF_JIT_GEN,
            OFF_JIT_SRET_NAT,
        )

        # Zero compiled-code VA-page bitmap + Tier-1 seen bitmap (contiguous!)
        a.movl(R_M0, JIT_CODE_PAGE_BITMAP)
        a.movl(R_M1, JIT_T1_SEEN_BITMAP + JIT_T1_SEEN_BYTES)
        a.label("tlb_flush_bmp_loop")
        a.st32_cms(R_M0, 63)
        a.addi(R_M0, R_M0, 4)
        a.cmp(R_M0, R_M1)
        a.br_cc(CC_B, "tlb_flush_bmp_loop")

        if enable_hw_tlb:
            a.push_lr(R_LR_SAVE)
            a.call("jit_zero_fault_map")
            a.pop(R_LR_SAVE)
            a.mtlr(R_LR_SAVE)

        a.movl(R_M0, JIT_CODE_BASE)
        a.st_state(OFF_JIT_CURSOR, R_M0)
        a.st_state(OFF_JIT_ECALL_NAT, 63)
        a.st_state(OFF_JIT_SRET_NAT, 63)
        a.ld_state(R_M0, OFF_JIT_FLUSHES)
        a.addi(R_M0, R_M0, 1)
        a.st_state(OFF_JIT_FLUSHES, R_M0)
        a.ld_state(R_M0, OFF_JIT_GEN)
        a.addi(R_M0, R_M0, 1)
        a.shli(R_TMP, R_M0, 4)
        no_wrap = a.uid("tlb_jgen_ok")
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, no_wrap)
        a.push_lr(R_LR_SAVE)
        a.call("jit_zero_tb_table")
        a.pop(R_LR_SAVE)
        a.mtlr(R_LR_SAVE)
        a.addi(R_M0, 63, 1)
        a.label(no_wrap)
        a.st_state(OFF_JIT_GEN, R_M0)

    a.label("tlb_flush_sw")
    if enable_hw_tlb:
        a.push_lr(R_LR_SAVE)
        a.call("hw_tlb_flush")
    a.mov(R_M0, R_ITLB)
    a.addl(R_M1, R_ITLB, TLB_ENTRIES * 8 * 3)  # ITLB + DTLB_R + DTLB_W are contiguous!
    a.label("tlb_flush_loop")
    a.st32_cms(R_M0, 63)
    a.addi(R_M0, R_M0, 8)
    a.cmp(R_M0, R_M1)
    a.br_cc(CC_B, "tlb_flush_loop")
    a.nop(commit=True)
    if enable_hw_tlb:
        a.pop(R_LR_SAVE)
        a.mtlr(R_LR_SAVE)
    a.ret()


def _emit_sv32_walk(a: RV32Asm) -> None:
    """Leaf subroutine `sv32_walk`:
    Inputs:
      R_A0 = virtual address (va)
      R_A1 = access type: 0=INSN, 1=LOAD, 2=STORE
      R_A2 = TLB tag to store on RAM hit (already has priv/SUM/MXR/valid bits)
      R_A3 = TLB base pointer (R_ITLB / R_DTLB_R / R_DTLB_W)
    Outputs:
      R_M0 = status: 0=RAM hit (R_M1 = guest_phys), 1=MMIO/non-RAM (R_M1 = rv_pa), 2=PAGE FAULT (R_M1 = cause)
    Clobbers: R_M0..R_M5, R_TMP, R_TMP2
    """
    a.label("sv32_walk")
    # root_pa = (R_SATP & 0x3FFFFF) << 12
    a.andl(R_M0, R_SATP, 0x003FFFFF)
    a.shli(R_M0, R_M0, 12)             # R_M0 = root_pa
    # vpn1 = (va >> 22) & 0x3FF -> pte1_pa = root_pa + (vpn1 << 2)
    a.shri(R_M1, R_A0, 22)
    a.shladd(R_M2, R_M1, R_M0, 2)      # R_M2 = pte1_pa
    # Bounds check pte1_pa in RAM [0x80000000, 0x80000000 + RAM_SIZE)
    a.addl(R_TMP, R_M2, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "sv32_fault")
    # Load pte1 from guest physical RAM (pte1_pa - RAM_OFF)
    a.sub(R_TMP, R_M2, R_RAM_OFF)
    a.ld32_phys(R_M3, R_TMP)           # R_M3 = pte1
    # Check V==1 and not (R==0 && W==1)
    a.testi(R_M3, 1)
    a.br_cc(CC_E, "sv32_fault")
    a.andi(R_TMP, R_M3, 6)
    a.cmpi(R_TMP, 4)
    a.br_cc(CC_E, "sv32_fault")
    # Check if leaf (R or X set -> bits 1 or 3, mask 10)
    a.testi(R_M3, 10)
    a.br_cc(CC_NE, "sv32_superpage")

    # Non-leaf L1 -> L0 page table: check top 2 PPN bits (PA[33:32]) == 0
    a.shri(R_TMP, R_M3, 30)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "sv32_fault")
    # l0_base = (pte1 >> 10) << 12
    a.shri(R_M0, R_M3, 10)
    a.shli(R_M0, R_M0, 12)
    # vpn0 = (va >> 12) & 0x3FF
    a.shri(R_M1, R_A0, 12)
    a.andl(R_M1, R_M1, 0x3FF)
    a.shladd(R_M2, R_M1, R_M0, 2)      # R_M2 = pte0_pa
    a.addl(R_TMP, R_M2, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "sv32_fault")
    a.sub(R_TMP, R_M2, R_RAM_OFF)
    a.ld32_phys(R_M3, R_TMP)           # R_M3 = pte0
    # Must be valid leaf: V==1, !(R==0 && W==1), (R|X) != 0
    a.testi(R_M3, 1)
    a.br_cc(CC_E, "sv32_fault")
    a.andi(R_TMP, R_M3, 6)
    a.cmpi(R_TMP, 4)
    a.br_cc(CC_E, "sv32_fault")
    a.testi(R_M3, 10)
    a.br_cc(CC_E, "sv32_fault")
    a.shri(R_TMP, R_M3, 30)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "sv32_fault")
    # pa_page = (pte0 >> 10) << 12
    a.shri(R_M4, R_M3, 10)
    a.shli(R_M4, R_M4, 12)
    a.br("sv32_check_perm")

    a.label("sv32_superpage")
    # 4 MiB superpage: PPN[0] (bits 19:10) and PA[33:32] (bits 31:30) must be 0
    a.andl(R_TMP, R_M3, 0xC00FFC00)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "sv32_fault")
    # pa_page = ((pte1 >> 20) << 22) | (((va >> 12) & 0x3FF) << 12)
    a.shri(R_M4, R_M3, 20)
    a.shli(R_M4, R_M4, 22)
    a.andl(R_TMP, R_A0, 0x003FF000)
    a.or_(R_M4, R_M4, R_TMP)

    a.label("sv32_check_perm")
    # R_M3 = leaf PTE, R_M4 = pa_page
    # U-bit (16) check:
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_NE, "sv32_priv_s")
    # PRIV == U: must have U=1
    a.testi(R_M3, 16)
    a.br_cc(CC_E, "sv32_fault")
    a.br("sv32_check_rwx")

    a.label("sv32_priv_s")
    # PRIV == S: if U=1, forbid INSN and require SUM for LOAD/STORE
    a.testi(R_M3, 16)
    a.br_cc(CC_E, "sv32_check_rwx")
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "sv32_fault")
    a.testl(R_SSTATUS, SSTATUS_SUM)
    a.br_cc(CC_E, "sv32_fault")

    a.label("sv32_check_rwx")
    # A-bit (64) must be 1 for all accesses
    a.testi(R_M3, 64)
    a.br_cc(CC_E, "sv32_fault")
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "sv32_not_insn")
    # INSN: require X (8)
    a.testi(R_M3, 8)
    a.br_cc(CC_E, "sv32_fault")
    a.br("sv32_perm_ok")

    a.label("sv32_not_insn")
    a.cmpi(R_A1, 1)
    a.br_cc(CC_NE, "sv32_is_store")
    # LOAD: require R (2), or (X (8) && MXR)
    a.testi(R_M3, 2)
    a.br_cc(CC_NE, "sv32_perm_ok")
    a.testi(R_M3, 8)
    a.br_cc(CC_E, "sv32_fault")
    a.testl(R_SSTATUS, SSTATUS_MXR)
    a.br_cc(CC_E, "sv32_fault")
    a.br("sv32_perm_ok")

    a.label("sv32_is_store")
    # STORE: require W (4) and D (128) -> (pte & 0x84) == 0x84
    a.andl(R_TMP, R_M3, 0x84)
    a.cmpl(R_TMP, 0x84)
    a.br_cc(CC_NE, "sv32_fault")

    a.label("sv32_perm_ok")
    # Check if pa_page is in RAM [0x80000000, 0x80000000 + RAM_SIZE)
    a.addl(R_TMP, R_M4, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "sv32_non_ram")
    # RAM page! Cache in TLB (R_A3) at idx = (va >> 12) & 0x3FF
    a.sub(R_M5, R_M4, R_RAM_OFF)       # R_M5 = guest_page_base
    a.shri(R_TMP, R_A0, 12)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.shladd(R_TMP2, R_TMP, R_A3, 3)   # entry ptr = tlb_base + idx * 8
    a.st32_cms(R_TMP2, R_A2)           # store tag
    a.addi(R_TMP2, R_TMP2, 4)
    a.st32_cms(R_TMP2, R_M5)           # store guest_page_base
    a.andl(R_TMP, R_A0, 0xFFF)
    a.or_(R_M1, R_M5, R_TMP)           # R_M1 = guest_phys
    a.mov(R_M0, 63)                    # status = 0 (RAM)
    a.ret()

    a.label("sv32_non_ram")
    a.andl(R_TMP, R_A0, 0xFFF)
    a.or_(R_M1, R_M4, R_TMP)           # R_M1 = rv_pa
    a.addi(R_M0, 63, 1)                # status = 1 (MMIO / non-RAM)
    a.ret()

    a.label("sv32_fault")
    # Return status = 2, R_M1 = page fault cause (12 / 13 / 15)
    a.addi(R_M0, 63, 2)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "sv32_fault_not_insn")
    a.addi(R_M1, 63, CAUSE_INSN_PAGE_FAULT)
    a.ret()
    a.label("sv32_fault_not_insn")
    a.cmpi(R_A1, 1)
    a.br_cc(CC_NE, "sv32_fault_store")
    a.addi(R_M1, 63, CAUSE_LOAD_PAGE_FAULT)
    a.ret()
    a.label("sv32_fault_store")
    a.addi(R_M1, 63, CAUSE_STORE_PAGE_FAULT)
    a.ret()


def _emit_mmio(
    a: RV32Asm,
    *,
    vga_sel: int = 25,
    emit_com1: bool = True,
    vga_wait_sr8: bool = True,
    vga_text_mirror: bool = True,
    debug_vga: bool = False,
    i8042_fifo: bool = False,
    s4_cycle: bool = False,
    fb_shadow: bool = True,
    fb_shadow_base: int = FB_SHADOW_BASE,
    fb_shadow_size: int = FB_SIZE,
    pci_passthru: bool = False,
) -> None:
    """Leaf subroutines `mmio_read` and `mmio_write`:
    Inputs:
      R_A0 = rv_pa
      R_A1 = width (1, 2, 4)
      R_A2 = write_val (for mmio_write)
    Outputs:
      R_M0 = status: 0=handled, 1=unmapped (access fault)
      R_M1 = read value (for mmio_read)
    """
    # --- mmio_read ---
    a.label("mmio_read")
    if fb_shadow:
        # Check Radeon M6 linear framebuffer -> fast DRAM shadow read!
        # Supports both legacy 0xF0000000 and PCI CPU PA window 0x48000000 (when pci_passthru=True).
        a.addl(R_M2, R_A0, (-FB_BASE) & MASK32)
        a.cmpl(R_M2, fb_shadow_size)
        a.br_cc(CC_B, "fb_r_hit")
        if pci_passthru:
            a.addl(R_M2, R_A0, (-FB_PCI_CPU_BASE) & MASK32)
            a.cmpl(R_M2, fb_shadow_size)
            a.br_cc(CC_B, "fb_r_hit")
        a.br("mmio_r_uart")
        a.label("fb_r_hit")
        a.addl(R_TMP, R_M2, fb_shadow_base)
        a.mov(R_M0, 63)
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "fb_r_12")
        a.ld32_phys(R_M1, R_TMP)
        a.ret()
        a.label("fb_r_12")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "fb_r_1")
        a.ld16_phys(R_M1, R_TMP)
        a.andl(R_M1, R_M1, 0xFFFF)
        a.ret()
        a.label("fb_r_1")
        a.ld8_phys(R_M1, R_TMP)
        a.andl(R_M1, R_M1, 0xFF)
        a.ret()

    # Check UART [0x10000000, 0x10001000)
    a.label("mmio_r_uart")
    a.addl(R_M2, R_A0, (-UART_BASE) & MASK32)
    a.cmpl(R_M2, 0x1000)
    a.br_cc(CC_AE, "mmio_r_plic")
    # UART register read (off = R_M2)
    a.mov(R_M0, 63)
    a.mov(R_M1, 63)
    a.ld_state(R_M3, OFF_UART_LCR)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "ur_1")
    a.testl(R_M3, 0x80)
    a.br_cc(CC_E, "ur_ret")            # RX empty -> 0
    a.ld_state(R_M1, OFF_UART_DLL)
    a.ret()
    a.label("ur_1")
    a.cmpi(R_M2, 1)
    a.br_cc(CC_NE, "ur_2")
    a.testl(R_M3, 0x80)
    a.br_cc(CC_NE, "ur_1_dlm")
    a.ld_state(R_M1, OFF_UART_IER)
    a.ret()
    a.label("ur_1_dlm")
    a.ld_state(R_M1, OFF_UART_DLM)
    a.ret()
    a.label("ur_2")
    a.cmpi(R_M2, 2)
    a.br_cc(CC_NE, "ur_3")
    # IIR: fifo_bits | (0x02 if (ier&2 && thre) else 0x01); clear thre if returning 0x02
    a.ld_state(R_M4, OFF_UART_FCR)
    a.mov(R_M1, 63)
    a.testi(R_M4, 1)
    a.br_cc(CC_E, "ur_2_nofifo")
    a.movl(R_M1, 0xC0)
    a.label("ur_2_nofifo")
    a.ld_state(R_M4, OFF_UART_IER)
    a.testi(R_M4, 2)
    a.br_cc(CC_E, "ur_2_none")
    a.ld_state(R_M4, OFF_UART_THRE)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_E, "ur_2_none")
    a.ori(R_M1, R_M1, 2)
    a.st_state(OFF_UART_THRE, 63)
    a.ret()
    a.label("ur_2_none")
    a.ori(R_M1, R_M1, 1)
    a.ret()
    a.label("ur_3")
    a.cmpi(R_M2, 3)
    a.br_cc(CC_NE, "ur_4")
    a.mov(R_M1, R_M3)
    a.ret()
    a.label("ur_4")
    a.cmpi(R_M2, 4)
    a.br_cc(CC_NE, "ur_5")
    a.ld_state(R_M1, OFF_UART_MCR)
    a.ret()
    a.label("ur_5")
    a.cmpi(R_M2, 5)
    a.br_cc(CC_NE, "ur_6")
    a.addi(R_M1, 63, 0x60)             # THRE | TEMT
    a.ret()
    a.label("ur_6")
    a.cmpi(R_M2, 6)
    a.br_cc(CC_NE, "ur_7")
    a.movl(R_M1, 0xB0)                 # CTS | DSR | DCD
    a.ret()
    a.label("ur_7")
    a.cmpi(R_M2, 7)
    a.br_cc(CC_NE, "ur_ret")
    a.ld_state(R_M1, OFF_UART_SCR)
    a.label("ur_ret")
    a.ret()

    # Check i8042 PS/2 MMIO [0x10001000, 0x10002000): +0 = port 0x60, +4 = port 0x64,
    # +0x10/+0x14/+0x18 = x86 OHCI/i8042/LongRun diagnostics at PA 0x0001FF00..0x0001FF08.
    a.label("mmio_r_plic")
    a.addl(R_M2, R_A0, (-I8042_BASE) & MASK32)
    a.cmpl(R_M2, 0x1000)
    a.br_cc(CC_AE, "mmio_r_plic_real")
    a.mov(R_M0, 63)
    a.mov(R_M1, 63)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "i8042_r_60")
    a.cmpi(R_M2, 4)
    a.br_cc(CC_E, "i8042_r_64")
    a.cmpi(R_M2, 0x10)
    a.br_cc(CC_E, "i8042_r_d0")
    a.cmpi(R_M2, 0x14)
    a.br_cc(CC_E, "i8042_r_d1")
    a.cmpi(R_M2, 0x18)
    a.br_cc(CC_NE, "i8042_r_done")
    a.movl(R_TMP, 0x0001FF08)
    a.ld32_phys(R_M1, R_TMP)
    a.ret()
    a.label("i8042_r_d1")
    a.movl(R_TMP, 0x0001FF04)
    a.ld32_phys(R_M1, R_TMP)
    a.ret()
    a.label("i8042_r_d0")
    a.movl(R_TMP, 0x0001FF00)
    a.ld32_phys(R_M1, R_TMP)
    a.ret()

    if i8042_fifo:
        # Read port 0x64 (status): drain any waiting hardware bytes into 256-entry CMS FIFO first.
        # If FIFO is non-empty, return head entry's status (preserves AUXB bit 5 + OBF bit 0, IBF=0).
        a.label("i8042_r_64")
        a.push_lr(R_LR_SAVE)
        a.call("ps2_drain_hw")
        a.pop(R_LR_SAVE)
        a.mtlr(R_LR_SAVE)
        a.ld_state(R_M2, OFF_PS2_HEAD)
        a.ld_state(R_M3, OFF_PS2_TAIL)
        a.cmp(R_M2, R_M3)
        a.br_cc(CC_E, "i8042_r_64_raw")
        a.shladd(R_TMP, R_M2, R_STATE, 2)
        a.addl(R_TMP, R_TMP, OFF_PS2_BUF)
        a.ld32_cms(R_M1, R_TMP)
        a.shri(R_M1, R_M1, 8)
        a.ori(R_M1, R_M1, 1)
        a.andl(R_M1, R_M1, 0xFD)           # clear IBF bit 1 (FIFO head already latched)
        a.ret()
        a.label("i8042_r_64_raw")
        a.mov(R_M4, R_T2)                  # preserve R_T2 (r40)
        a.addi(R_T2, 63, 0x64)
        a.br("i8042_r_do")

        # Read port 0x60 (data): pop oldest entry from CMS FIFO if non-empty, else raw in8(0x60).
        a.label("i8042_r_60")
        a.ld_state(R_M2, OFF_PS2_HEAD)
        a.ld_state(R_M3, OFF_PS2_TAIL)
        a.cmp(R_M2, R_M3)
        a.br_cc(CC_E, "i8042_r_60_raw")
        a.shladd(R_TMP, R_M2, R_STATE, 2)
        a.addl(R_TMP, R_TMP, OFF_PS2_BUF)
        a.ld32_cms(R_M1, R_TMP)
        a.andl(R_M1, R_M1, 0xFF)
        a.addi(R_M2, R_M2, 1)
        a.andl(R_M2, R_M2, 0xFF)
        a.st_state(OFF_PS2_HEAD, R_M2)
        a.ret()
        a.label("i8042_r_60_raw")
        a.mov(R_M4, R_T2)                  # preserve R_T2 (r40)
        a.addi(R_T2, 63, 0x60)
    else:
        a.label("i8042_r_64")
        a.mov(R_M4, R_T2)                  # preserve R_T2 (r40)
        a.addi(R_T2, 63, 0x64)
        a.br("i8042_r_do")
        a.label("i8042_r_60")
        a.mov(R_M4, R_T2)                  # preserve R_T2 (r40)
        a.addi(R_T2, 63, 0x60)
    a.label("i8042_r_do")
    a.in8_r0_r40(commit=True)          # r0 = inb(r40)
    a.mov(R_T2, R_M4)                  # restore R_T2 (r40)
    a.andl(R_M1, 0, 0xFF)
    a.label("i8042_r_done")
    a.ret()

    if i8042_fifo:
        # Leaf helper `ps2_drain_hw`: drain up to 8 waiting hardware i8042 bytes into CMS ring buffer.
        # Preserves R_T0..R_T8, R_A0..R_A3, R_M0, R_M1; clobbers R_M2..R_M5, R_TMP, R_TMP2, r0.
        a.label("ps2_drain_hw")
        a.mov(R_M5, R_T2)                  # preserve R_T2 (r40)
        a.addi(R_M2, 63, 8)                # max 8 bytes per drain
        a.label("ps2_dh_loop")
        a.cmpi(R_M2, 0)
        a.br_cc(CC_E, "ps2_dh_done")
        a.addi(R_T2, 63, 0x64)
        a.in8_r0_r40(commit=True)          # r0 = inb(0x64)
        a.andl(R_M3, 0, 0xFF)
        a.testi(R_M3, 1)                   # OBF set?
        a.br_cc(CC_E, "ps2_dh_done")
        a.addi(R_T2, 63, 0x60)
        a.in8_r0_r40(commit=True)          # r0 = inb(0x60)
        a.andl(R_M4, 0, 0xFF)
        a.shli(R_TMP, R_M3, 8)
        a.or_(R_M4, R_M4, R_TMP)           # entry = (st << 8) | byte
        a.ld_state(R_M3, OFF_PS2_TAIL)     # R_M3 = tail (preserved across ld_state/st_state!)
        a.addi(R_TMP2, R_M3, 1)
        a.andl(R_TMP2, R_TMP2, 0xFF)       # R_TMP2 = next_tail
        a.ld_state(R_TMP, OFF_PS2_HEAD)    # R_TMP = head
        a.cmp(R_TMP2, R_TMP)               # full? drop newest if 255 already queued
        a.br_cc(CC_E, "ps2_dh_done")
        a.shladd(R_TMP, R_M3, R_STATE, 2)
        a.addl(R_TMP, R_TMP, OFF_PS2_BUF)
        a.st32_cms(R_TMP, R_M4)            # buf[tail] = (st << 8) | byte
        a.st_state(OFF_PS2_TAIL, R_TMP2)   # tail = next_tail
        a.addi(R_M2, R_M2, -1)
        a.br("ps2_dh_loop")
        a.label("ps2_dh_done")
        a.mov(R_T2, R_M5)                  # restore R_T2 (r40)
        if s4_cycle:
            emit_s4_poll(a)
        else:
            a.ret()

    # Check PLIC [0x0C000000, 0x0C600000)
    a.label("mmio_r_plic_real")
    a.addl(R_M2, R_A0, (-PLIC_BASE) & MASK32)
    a.cmpl(R_M2, PLIC_SIZE)
    a.br_cc(CC_AE, "mmio_r_pci" if pci_passthru else "mmio_r_unmapped")
    a.mov(R_M0, 63)
    a.mov(R_M1, 63)
    # UART priority at +0x28 (10 * 4)
    pr_after_uart = "pr_prio_pci" if pci_passthru else ("pr_prio_i8042" if i8042_fifo else "pr_en_s")
    a.cmpi(R_M2, UART_IRQ * 4)
    a.br_cc(CC_NE, pr_after_uart)
    a.ld_state(R_M1, OFF_PLIC_PRIO)
    a.ret()
    if pci_passthru:
        a.label("pr_prio_pci")
        a.cmpi(R_M2, PCI_IRQ * 4)
        a.br_cc(CC_NE, "pr_prio_i8042" if i8042_fifo else "pr_en_s")
        a.ld_state(R_M1, OFF_PLIC_PRIO_PCI)
        a.ret()
    if i8042_fifo:
        a.label("pr_prio_i8042")
        a.cmpi(R_M2, I8042_IRQ * 4)
        a.br_cc(CC_NE, "pr_en_s")
        a.ld_state(R_M1, OFF_PLIC_PRIO_I8042)
        a.ret()
    a.label("pr_en_s")
    # Context 1 (S) enable word 0 at 0x2080
    a.cmpl(R_M2, 0x2080)
    a.br_cc(CC_NE, "pr_en_m")
    a.ld_state(R_M1, OFF_PLIC_EN_S0)
    a.ret()
    a.label("pr_en_m")
    a.cmpl(R_M2, 0x2000)
    a.br_cc(CC_NE, "pr_thr_s")
    a.ld_state(R_M1, OFF_PLIC_EN_M0)
    a.ret()
    a.label("pr_thr_s")
    a.cmpl(R_M2, 0x201000)
    a.br_cc(CC_NE, "pr_clm_s")
    a.ld_state(R_M1, OFF_PLIC_THR_S)
    a.ret()
    a.label("pr_clm_s")
    # Context 1 claim at 0x201004
    a.cmpl(R_M2, 0x201004)
    a.br_cc(CC_NE, "pr_thr_m")
    a.ld_state(R_M3, OFF_PLIC_CLM_S)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_NE, "pr_ret")
    pr_clm_next = "pr_clm_pci" if pci_passthru else ("pr_clm_i8042" if i8042_fifo else "pr_ret")
    a.ld_state(R_M3, OFF_UART_IER)
    a.testi(R_M3, 2)
    a.br_cc(CC_E, pr_clm_next)
    a.ld_state(R_M3, OFF_UART_THRE)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, pr_clm_next)
    a.ld_state(R_M3, OFF_PLIC_PRIO)
    a.ld_state(R_M4, OFF_PLIC_THR_S)
    a.cmp(R_M3, R_M4)
    a.br_cc(CC_BE, pr_clm_next)
    a.ld_state(R_M3, OFF_PLIC_EN_S0)
    a.testl(R_M3, 1 << UART_IRQ)
    a.br_cc(CC_E, pr_clm_next)
    a.addi(R_M1, 63, UART_IRQ)
    a.st_state(OFF_PLIC_CLM_S, R_M1)
    a.ret()
    if pci_passthru:
        pr_clm_after_pci = "pr_clm_i8042" if i8042_fifo else "pr_ret"
        a.label("pr_clm_pci")
        a.ld_state(R_M3, OFF_PLIC_PRIO_PCI)
        a.ld_state(R_M4, OFF_PLIC_THR_S)
        a.cmp(R_M3, R_M4)
        a.br_cc(CC_BE, pr_clm_after_pci)
        a.ld_state(R_M3, OFF_PLIC_EN_S0)
        a.testl(R_M3, 1 << PCI_IRQ)
        a.br_cc(CC_E, pr_clm_after_pci)
        # Read Slave 8259A IRR (port 0xA0, OCW3 0x0A pre-selected): bit 1 = PCI IRQ 9
        a.mov(R_M5, R_T2)
        a.movl(R_T2, 0x00A0)
        a.in8_r0_r40(commit=True)
        a.mov(R_T2, R_M5)
        a.testi(0, 2)
        a.br_cc(CC_E, pr_clm_after_pci)
        a.addi(R_M1, 63, PCI_IRQ)
        a.st_state(OFF_PLIC_CLM_S, R_M1)
        a.ret()
    if i8042_fifo:
        a.label("pr_clm_i8042")
        a.ld_state(R_M3, OFF_PLIC_PRIO_I8042)
        a.ld_state(R_M4, OFF_PLIC_THR_S)
        a.cmp(R_M3, R_M4)
        a.br_cc(CC_BE, "pr_ret")
        a.ld_state(R_M3, OFF_PLIC_EN_S0)
        a.testl(R_M3, 1 << I8042_IRQ)
        a.br_cc(CC_E, "pr_ret")
        a.ld_state(R_M3, OFF_PS2_HEAD)
        a.ld_state(R_M4, OFF_PS2_TAIL)
        a.cmp(R_M3, R_M4)
        a.br_cc(CC_E, "pr_ret")
        a.addi(R_M1, 63, I8042_IRQ)
        a.st_state(OFF_PLIC_CLM_S, R_M1)
        a.ret()
    a.label("pr_thr_m")
    a.cmpl(R_M2, 0x200000)
    a.br_cc(CC_NE, "pr_ret")
    a.ld_state(R_M1, OFF_PLIC_THR_M)
    a.label("pr_ret")
    a.ret()

    if pci_passthru:
        # PCI Bus-0 ECAM [0x30000000, 0x30100000) backed by x86 snapshot @ 0x00040000 / BAR masks @ 0x00050000
        a.label("mmio_r_pci")
        a.addl(R_M2, R_A0, (-PCI_ECAM_BASE) & MASK32)
        a.cmpl(R_M2, PCI_ECAM_SIZE)
        a.br_cc(CC_AE, "mmio_r_pci_mmio")
        a.mov(R_M0, 63)
        a.andl(R_M3, R_M2, 0xFFF)
        a.cmpl(R_M3, 0x100)
        a.br_cc(CC_AE, "pci_r_ff")
        a.shri(R_M4, R_M2, 4)
        a.andl(R_M4, R_M4, 0xFF00)
        a.or_(R_M4, R_M4, R_M3)
        a.ld_state(R_TMP, OFF_PCI_SIZING_ADDR)
        a.cmp(R_M4, R_TMP)
        a.br_cc(CC_E, "pci_r_mask")
        a.addl(R_TMP, R_M4, PCI_CFG_GUEST_PA)
        a.br("pci_r_load")
        a.label("pci_r_mask")
        a.addl(R_TMP, R_M4, PCI_MASK_GUEST_PA)
        a.label("pci_r_load")
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "pci_r_12")
        a.ld32_phys(R_M1, R_TMP)
        a.ret()
        a.label("pci_r_12")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "pci_r_1")
        a.ld16_phys(R_M1, R_TMP)
        a.andl(R_M1, R_M1, 0xFFFF)
        a.ret()
        a.label("pci_r_1")
        a.ld8_phys(R_M1, R_TMP)
        a.andl(R_M1, R_M1, 0xFF)
        a.ret()
        a.label("pci_r_ff")
        a.movl(R_M1, MASK32)
        a.cmpi(R_A1, 4)
        a.br_cc(CC_E, "pci_r_ff_ret")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "pci_r_ff_1")
        a.andl(R_M1, R_M1, 0xFFFF)
        a.ret()
        a.label("pci_r_ff_1")
        a.andl(R_M1, R_M1, 0xFF)
        a.label("pci_r_ff_ret")
        a.ret()

        # Direct uncached PCI MMIO (#86a, op=0x40 x=17):
        # First check ACPI/CMOS I/O port & JIT telemetry bridge [0x10002000, 0x10002040):
        #   8-bit ISA CMOS:  +0x00=0x70, +0x04=0x71
        #   16-bit ALi ACPI: +0x08=0x8000 (PM1_STS), +0x10=0x8002 (PM1_EN),
        #                    +0x14=0x8004 (real ALi M7101 PM1_CNT; Sony FADT 0x8086 is an SMM trap
        #                                  via 00:11.0:0xA8=0x8085 that floats 0xFFFF when s49=0),
        #                    +0x18=0x8086 (FADT PM1a_CNT, diagnostic)
        #   32-bit x86 diag: +0x1C=0x0001FF0C (pm1_8086 pre<<16|post), +0x20=0x0001FF10 (pm1_8004<<16|pm1_sts)
        #   32-bit JIT/TSC:  +0x24=BLOCKS, +0x28=FLUSHES, +0x2C=CURSOR, +0x30=HW_TLB_MISSES,
        #                    +0x34=HW_TLB_DIVERTS, +0x38=HW_TLB_FLUSHES, +0x3C=live HW TSC>>6 lo
        a.label("mmio_r_pci_mmio")
        a.addl(R_M2, R_A0, (-ACPI_IO_BASE) & MASK32)
        a.cmpl(R_M2, 0x180)
        a.br_cc(CC_AE, "mmio_r_pci_mmio_real")
        a.mov(R_M0, 63)
        a.mov(R_M1, 63)
        a.mov(R_M4, R_T2)
        for off_b, port_num in ((0x00, 0x0070), (0x04, 0x0071)):
            nxt = a.uid("acpir8")
            a.cmpi(R_M2, off_b)
            a.br_cc(CC_NE, nxt)
            a.movl(R_T2, port_num)
            a.in8_r0_r40(commit=True)
            a.mov(R_T2, R_M4)
            a.andl(R_M1, 0, 0xFF)
            a.ret()
            a.label(nxt)
        for off_b, port_num in ((0x08, 0x8000), (0x10, 0x8002), (0x14, 0x8004), (0x18, 0x8086)):
            nxt = a.uid("acpir16")
            a.cmpi(R_M2, off_b)
            a.br_cc(CC_NE, nxt)
            a.movl(R_M3, port_num)
            a.movl(R_M5, port_num + 4)
            a.in16_r0(R_M3, R_M5, commit=True)
            a.mov(R_T2, R_M4)
            a.andl(R_M1, 0, 0xFFFF)
            a.ret()
            a.label(nxt)
        # 32-bit hardware PCI Type-0 config engine via TM5800 northbridge local6[0x0B/0x13/0x1B]
        # (exact Sony CMS 4.3.0#7 `0x0a48d0..0x0a48e8`; raw #io 0xCF8/0xCFC returns 0xFFFFFFFF on TM5800!)
        #   +0x54: read latched Type-1 CONFIG_ADDRESS
        #   +0x58: execute 32-bit hardware PCI config read (local6[0x13]=0xAF, local6[0x0B]=sel, ld local6[0x1B])
        nxt_pa = a.uid("acpir_pa")
        a.cmpi(R_M2, 0x54)
        a.br_cc(CC_NE, nxt_pa)
        a.ld_state(R_M1, OFF_HW_PCI_ADDR)
        a.mov(R_T2, R_M4)
        a.ret()
        a.label(nxt_pa)
        nxt_pd = a.uid("acpir_pd")
        a.cmpi(R_M2, 0x58)
        a.br_cc(CC_NE, nxt_pd)
        a.ld_state(R_M3, OFF_HW_PCI_ADDR)
        a.shri(R_M5, R_M3, 11)
        a.andi(R_M5, R_M5, 31)            # slot = (addr >> 11) & 31
        lbl_s21 = a.uid("pcir_s21")
        lbl_sel = a.uid("pcir_sel")
        a.cmpi(R_M5, 21)
        a.br_cc(CC_E, lbl_s21)
        a.addi(R_M5, R_M5, 11)            # idsel = 11 + slot
        a.br(lbl_sel)
        a.label(lbl_s21)
        a.addi(R_M5, 63, 11)              # slot 21 -> idsel 11
        a.label(lbl_sel)
        a.addi(R_TMP, 63, 1)
        a.sll(R_TMP, R_TMP, R_M5)         # 1 << idsel
        a.andl(R_M3, R_M3, 0x7FC)         # fn/reg
        a.or_(R_M5, R_TMP, R_M3)          # selector = (1 << idsel) | (addr & 0x7FC)
        a.movl(R_TMP, 0xAF)               # 0xA0 | 0x0F (32-bit PCI read)
        a.st_local6(0x13, R_TMP, commit=False)
        a.st_local6(0x0B, R_M5, commit=False)
        a.ld_local6(R_M1, 0x1B, commit=False)
        a.nop(commit=True)
        a.nop(commit=True)
        a.mov(R_T2, R_M4)
        a.ret()
        a.label(nxt_pd)
        for off_b, diag_pa in ((0x1C, 0x0001FF0C), (0x20, 0x0001FF10)):
            nxt_diag = a.uid("acpidiag")
            a.cmpi(R_M2, off_b)
            a.br_cc(CC_NE, nxt_diag)
            a.movl(R_M3, diag_pa)
            a.ld32_phys(R_M1, R_M3)
            a.mov(R_T2, R_M4)
            a.ret()
            a.label(nxt_diag)
        for off_b, st_off in (
            (0x24, 0x20C),  # OFF_JIT_BLOCKS
            (0x28, 0x210),  # OFF_JIT_FLUSHES
            (0x2C, 0x200),  # OFF_JIT_CURSOR
            (0x30, 0x248),  # OFF_JIT_HW_TLB_MISSES
            (0x34, 0x24C),  # OFF_JIT_HW_TLB_DIVERTS
            (0x38, 0x250),  # OFF_JIT_HW_TLB_FLUSHES
            (0x40, 0x254),  # OFF_JIT_FL_FENCEI
            (0x44, 0x258),  # OFF_JIT_FL_SFENCE
            (0x48, 0x25C),  # OFF_JIT_FL_FCSR
            (0x4C, 0x294),  # OFF_JIT_FL_FULL
            (0x50, 0x298),  # OFF_JIT_FL_RFNC
            (0x54, 0x3CC),  # OFF_JIT_TIER2_PROMOTES
            (0x58, 0x214),  # OFF_JIT_CHAIN_PATCHES
            (0x5C, 0x230),  # OFF_JIT_SUPERBLOCKS
            (0x60, 0x244),  # OFF_JIT_FAULT_CNT
        ):
            nxt_st = a.uid("jitstat")
            a.cmpi(R_M2, off_b)
            a.br_cc(CC_NE, nxt_st)
            a.ld_state(R_M1, st_off)
            a.mov(R_T2, R_M4)
            a.ret()
            a.label(nxt_st)
        nxt_tsc = a.uid("acpitsc")
        a.cmpi(R_M2, 0x3C)
        a.br_cc(CC_NE, nxt_tsc)
        a.emit_rd_hw_time(R_M1, R_M3, R_M5)
        a.mov(R_T2, R_M4)
        a.ret()
        a.label(nxt_tsc)
        # Stage 1B TM5800 Silicon Hardware Probe results (0x10002100..0x1000217F -> STAGE2_STATE_BASE + 0x9100);
        # when no HW probe ran ([+0x9100] == 0), expose live JIT telemetry counters at 0x10002100..0x10002147!
        nxt_prb = a.uid("acpiprb")
        a.cmpl(R_M2, 0x100)
        a.br_cc(CC_B, nxt_prb)
        a.cmpl(R_M2, 0x180)
        a.br_cc(CC_AE, nxt_prb)
        a.movl(R_M3, STAGE2_STATE_BASE + 0x9100)
        a.ld32_cms(R_M1, R_M3)
        lbl_prb_raw = a.uid("acpiprb_raw")
        a.cmpi(R_M1, 0)
        a.br_cc(CC_NE, lbl_prb_raw)
        a.cmpl(R_M2, 0x100)
        lbl_prb_t1 = a.uid("acpiprb_t1")
        a.br_cc(CC_NE, lbl_prb_t1)
        a.movl(R_M1, 0x4A495433)  # "JIT3" live telemetry sentinel
        a.mov(R_T2, R_M4)
        a.ret()
        a.label(lbl_prb_t1)
        for off_b, st_off in (
            (0x104, 0x20C),  # [01] OFF_JIT_BLOCKS
            (0x108, 0x210),  # [02] OFF_JIT_FLUSHES
            (0x10C, 0x200),  # [03] OFF_JIT_CURSOR
            (0x110, 0x3CC),  # [04] OFF_JIT_TIER2_PROMOTES
            (0x114, 0x214),  # [05] OFF_JIT_CHAIN_PATCHES
            (0x118, 0x230),  # [06] OFF_JIT_SUPERBLOCKS
            (0x11C, 0x244),  # [07] OFF_JIT_FAULT_CNT
            (0x120, 0x248),  # [08] OFF_JIT_HW_TLB_MISSES
            (0x124, 0x24C),  # [09] OFF_JIT_HW_TLB_DIVERTS
            (0x128, 0x250),  # [10] OFF_JIT_HW_TLB_FLUSHES
            (0x12C, 0x254),  # [11] OFF_JIT_FL_FENCEI
            (0x130, 0x258),  # [12] OFF_JIT_FL_SFENCE
            (0x134, 0x25C),  # [13] OFF_JIT_FL_FCSR
            (0x138, 0x294),  # [14] OFF_JIT_FL_FULL
            (0x13C, 0x298),  # [15] OFF_JIT_FL_RFNC
            (0x140, 0x3E0),  # [16] OFF_JIT_ROLLBACKS
            (0x144, 0x3E4),  # [17] OFF_JIT_RB_RETRANS
        ):
            nxt_t = a.uid("jittelem")
            a.cmpl(R_M2, off_b)
            a.br_cc(CC_NE, nxt_t)
            a.ld_state(R_M1, st_off)
            a.mov(R_T2, R_M4)
            a.ret()
            a.label(nxt_t)
        a.label(lbl_prb_raw)
        a.addl(R_M3, R_M2, STAGE2_STATE_BASE + 0x9000)
        a.ld32_cms(R_M1, R_M3)
        a.mov(R_T2, R_M4)
        a.ret()
        a.label(nxt_prb)
        a.mov(R_T2, R_M4)
        a.ret()

        a.label("mmio_r_pci_mmio_real")
        #   CPU [0x40000000, 0x40300000) -> PCI [0xE8000000, 0xE8300000) (+0xA8000000)
        #   CPU [0x48000000, 0x50000000) -> PCI [0xF0000000, 0xF8000000) (+0xA8000000)
        #   CPU [0x000C0000, 0x000E1000) -> PCI [0x000C0000, 0x000E1000) (VBIOS + OHCI #2 00:14.0)
        #   CPU [0xE8000000, 0xE8300000) / [0xF0000000, 0xF8000000) -> identity
        a.addl(R_M2, R_A0, (-PCI_MMIO_CPU_BASE) & MASK32)
        a.cmpl(R_M2, 0x00300000)
        a.br_cc(CC_B, "mmio_r_pci_xlate")
        a.addl(R_M2, R_A0, (-FB_PCI_CPU_BASE) & MASK32)
        a.cmpl(R_M2, FB_VRAM_SIZE)
        a.br_cc(CC_B, "mmio_r_pci_xlate")
        a.mov(R_M4, R_A0)
        a.addl(R_M2, R_A0, (-0x000C0000) & MASK32)
        a.cmpl(R_M2, 0x00021000)
        a.br_cc(CC_B, "mmio_r_pci_direct")
        a.addl(R_M2, R_A0, (-0xE8000000) & MASK32)
        a.cmpl(R_M2, 0x00300000)
        a.br_cc(CC_B, "mmio_r_pci_direct")
        a.addl(R_M2, R_A0, (-FB_BASE) & MASK32)
        a.cmpl(R_M2, FB_VRAM_SIZE)
        a.br_cc(CC_AE, "mmio_r_unmapped")
        a.br("mmio_r_pci_direct")
        a.label("mmio_r_pci_xlate")
        a.addl(R_M4, R_A0, PCI_MMIO_TRANSLATE)
        a.label("mmio_r_pci_direct")
        a.mov(R_M0, 63)
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "pcid_r_12")
        a.ld32_mmio(R_M1, R_M4, commit=True)
        a.ret()
        a.label("pcid_r_12")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "pcid_r_1")
        a.ld16_mmio(R_M1, R_M4, commit=True)
        a.andl(R_M1, R_M1, 0xFFFF)
        a.ret()
        a.label("pcid_r_1")
        a.ld8_mmio(R_M1, R_M4, commit=True)
        a.andl(R_M1, R_M1, 0xFF)
        a.ret()

    a.label("mmio_r_unmapped")
    a.addi(R_M0, 63, 1)
    a.ret()

    # --- mmio_write ---
    a.label("mmio_write")
    if fb_shadow:
        # Fast path: Radeon M6 linear framebuffer -> DRAM shadow + PCI VRAM (0xF0000000 + off)!
        a.addl(R_M2, R_A0, (-FB_BASE) & MASK32)
        a.cmpl(R_M2, fb_shadow_size)
        a.br_cc(CC_B, "fb_w_hit")
        if pci_passthru:
            a.addl(R_M2, R_A0, (-FB_PCI_CPU_BASE) & MASK32)
            a.cmpl(R_M2, fb_shadow_size)
            a.br_cc(CC_B, "fb_w_hit")
        a.br("mmio_w_uart")
        a.label("fb_w_hit")
        a.addl(R_TMP, R_M2, fb_shadow_base)
        a.addl(R_M4, R_M2, FB_BASE)
        a.mov(R_M0, 63)
        if vga_wait_sr8:
            a.label("fb_w_sr8")
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, "fb_w_sr8", commit=True)
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "fb_w_12")
        a.st32_guest(R_TMP, R_A2, commit=True)
        a.st32_vga(R_M4, R_A2, vga_sel=vga_sel, commit=True)
        a.ret()
        a.label("fb_w_12")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "fb_w_1")
        a.st16_guest(R_TMP, R_A2, commit=True)
        a.st16_vga(R_M4, R_A2, vga_sel=vga_sel, commit=True)
        a.ret()
        a.label("fb_w_1")
        a.st8_guest(R_TMP, R_A2, commit=True)
        a.st8_vga(R_M4, R_A2, vga_sel=vga_sel, commit=True)
        a.ret()

    a.label("mmio_w_uart")
    a.addl(R_M2, R_A0, (-UART_BASE) & MASK32)
    a.cmpl(R_M2, 0x1000)
    a.br_cc(CC_AE, "mmio_w_plic")
    a.mov(R_M0, 63)
    a.andl(R_M3, R_A2, 0xFF)
    a.ld_state(R_M4, OFF_UART_LCR)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "uw_1")
    a.testl(R_M4, 0x80)
    a.br_cc(CC_NE, "uw_0_dll")
    # THR write -> real COM1 0x3f8 + VGA 0xB8000 mirror!
    # Latch THRE only when its interrupt is enabled (IER bit 1). The JIT's IRQ poll and SRET
    # fast paths treat a set latch as pending; enabling IER bit 1 latches it anyway.
    a.ld_state(R_TMP, OFF_UART_IER)
    a.shri(R_TMP, R_TMP, 1)
    a.andi(R_TMP, R_TMP, 1)
    a.st_state(OFF_UART_THRE, R_TMP)
    a.br("console_putc")
    a.label("uw_0_dll")
    a.st_state(OFF_UART_DLL, R_M3)
    a.ret()
    a.label("uw_1")
    a.cmpi(R_M2, 1)
    a.br_cc(CC_NE, "uw_2")
    a.testl(R_M4, 0x80)
    a.br_cc(CC_NE, "uw_1_dlm")
    a.ld_state(R_M5, OFF_UART_IER)
    a.andi(R_M3, R_M3, 0x0F)
    a.st_state(OFF_UART_IER, R_M3)
    a.testi(R_M3, 2)
    a.br_cc(CC_E, "uw_1_clr")
    a.testi(R_M5, 2)
    a.br_cc(CC_NE, "uw_ret")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_UART_THRE, R_TMP)
    a.ret()
    a.label("uw_1_clr")
    a.st_state(OFF_UART_THRE, 63)
    a.ret()
    a.label("uw_1_dlm")
    a.st_state(OFF_UART_DLM, R_M3)
    a.ret()
    a.label("uw_2")
    a.cmpi(R_M2, 2)
    a.br_cc(CC_NE, "uw_3")
    a.st_state(OFF_UART_FCR, R_M3)
    a.ret()
    a.label("uw_3")
    a.cmpi(R_M2, 3)
    a.br_cc(CC_NE, "uw_4")
    a.st_state(OFF_UART_LCR, R_M3)
    a.ret()
    a.label("uw_4")
    a.cmpi(R_M2, 4)
    a.br_cc(CC_NE, "uw_7")
    a.st_state(OFF_UART_MCR, R_M3)
    a.ret()
    a.label("uw_7")
    a.cmpi(R_M2, 7)
    a.br_cc(CC_NE, "uw_ret")
    a.st_state(OFF_UART_SCR, R_M3)
    a.label("uw_ret")
    a.ret()

    # --- console_putc(R_M3 = byte): VGA 0xB8000 mirror (+ optional COM1 0x3f8) ---
    # Preserves R_M0 and R_T0..R_T8; clobbers R_M3, R_M4, R_M5, R_TMP, R_TMP2.
    a.label("console_putc")
    a.andl(R_M3, R_M3, 0xFF)
    if debug_vga:
        a.vga_mark(7, "P", vga_sel=vga_sel)
    if emit_com1:
        a.label("cp_w_io")
        if vga_wait_sr8:
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)  # RDCSR R_TMP2, sr8
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, "cp_w_io", commit=True)
        a.movl(R_TMP, 0x03F8)
        a.out8(R_TMP, R_M3, commit=True)
    if not vga_text_mirror:
        a.ret()
    a.cmpi(R_M3, 0x0D)
    a.br_cc(CC_E, "cp_ret")
    a.cmpi(R_M3, 0x09)
    a.br_cc(CC_NE, "cp_not_tab")
    a.addi(R_M3, 63, 0x20)
    a.label("cp_not_tab")
    a.ld_state(R_M4, OFF_VGA_POS)
    a.cmpi(R_M3, 0x0A)
    a.br_cc(CC_E, "cp_nl")
    # Write (0x1E00 | ch) (yellow-on-blue) to 0x000B8000 + pos * 2
    a.movl(R_TMP2, 0x000B8000)
    a.shladd(R_TMP, R_M4, R_TMP2, 1)
    a.orl(R_M5, R_M3, 0x1E00)
    if vga_wait_sr8:
        a.label("cp_w_vga")
        a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
        a.testi(R_TMP2, 8, commit=True)
        a.br_cc(CC_E, "cp_w_vga", commit=True)
    a.st16_vga(R_TMP, R_M5, vga_sel=vga_sel, commit=True)
    a.fence(commit=True)
    a.addi(R_M4, R_M4, 1)
    a.cmpl(R_M4, 20 * 80 if debug_vga else 2000)
    a.br_cc(CC_B, "cp_save")
    a.mov(R_M4, 63)
    a.label("cp_save")
    a.st_state(OFF_VGA_POS, R_M4)
    a.label("cp_ret")
    a.ret()

    a.label("cp_nl")
    # Advance to start of next 80-col row (wrapping at 1920/2000) and clear that row
    a.mov(R_M5, 63)
    a.label("cp_nl_row")
    a.addi(R_M5, R_M5, 80)
    a.cmp(R_M5, R_M4)
    a.br_cc(CC_BE, "cp_nl_row")
    a.cmpl(R_M5, 20 * 80 if debug_vga else 2000)
    a.br_cc(CC_B, "cp_nl_clr")
    a.mov(R_M5, 63)
    a.label("cp_nl_clr")
    a.st_state(OFF_VGA_POS, R_M5)
    a.movl(R_TMP2, 0x000B8000)
    a.shladd(R_TMP, R_M5, R_TMP2, 1)
    a.movl(R_M4, 0x1720)
    a.addi(R_M3, 63, 80)
    a.label("cp_clr_loop")
    if vga_wait_sr8:
        a.label("cp_w_clr")
        a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
        a.testi(R_TMP2, 8, commit=True)
        a.br_cc(CC_E, "cp_w_clr", commit=True)
    a.st16_vga(R_TMP, R_M4, vga_sel=vga_sel, commit=True)
    a.fence(commit=True)
    a.addi(R_TMP, R_TMP, 2)
    a.addi(R_M3, R_M3, -1)
    a.cmpi(R_M3, 0)
    a.br_cc(CC_NE, "cp_clr_loop")
    a.ret()

    # Check i8042 PS/2 MMIO [0x10001000, 0x10002000): +0 = port 0x60, +4 = port 0x64
    a.label("mmio_w_plic")
    a.addl(R_M2, R_A0, (-I8042_BASE) & MASK32)
    a.cmpl(R_M2, 0x1000)
    a.br_cc(CC_AE, "mmio_w_plic_real")
    a.mov(R_M0, 63)
    a.andl(R_M4, R_A2, 0xFF)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "i8042_w_60")
    a.cmpi(R_M2, 4)
    a.br_cc(CC_NE, "i8042_w_done")
    a.addi(R_M3, 63, 0x64)
    a.br("i8042_w_do")
    a.label("i8042_w_60")
    a.addi(R_M3, 63, 0x60)
    a.label("i8042_w_do")
    if vga_wait_sr8:
        a.label("i8042_w_sr8")
        a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)  # RDCSR R_TMP2, sr8
        a.testi(R_TMP2, 8, commit=True)
        a.br_cc(CC_E, "i8042_w_sr8", commit=True)
    a.out8(R_M3, R_M4, commit=True)    # exact Sony CMS 0x1162d0 / 0x0a1d40
    a.nop(commit=True)
    a.nop(commit=True)
    a.alu1(0x72800003, commit=True)    # FLUSHB (exact Sony CMS 0x1162e8)
    a.fence(commit=True)               # FENCE (exact Sony CMS 0x1162f8)
    a.label("i8042_w_done")
    a.ret()

    a.label("mmio_w_plic_real")
    a.addl(R_M2, R_A0, (-PLIC_BASE) & MASK32)
    a.cmpl(R_M2, PLIC_SIZE)
    a.br_cc(CC_AE, "mmio_w_pci" if pci_passthru else "mmio_w_unmapped")
    a.mov(R_M0, 63)
    pw_after_uart = "pw_prio_pci" if pci_passthru else ("pw_prio_i8042" if i8042_fifo else "pw_en_s")
    a.cmpi(R_M2, UART_IRQ * 4)
    a.br_cc(CC_NE, pw_after_uart)
    a.andi(R_M3, R_A2, 7)
    a.st_state(OFF_PLIC_PRIO, R_M3)
    a.ret()
    if pci_passthru:
        a.label("pw_prio_pci")
        a.cmpi(R_M2, PCI_IRQ * 4)
        a.br_cc(CC_NE, "pw_prio_i8042" if i8042_fifo else "pw_en_s")
        a.andi(R_M3, R_A2, 7)
        a.st_state(OFF_PLIC_PRIO_PCI, R_M3)
        a.ret()
    if i8042_fifo:
        a.label("pw_prio_i8042")
        a.cmpi(R_M2, I8042_IRQ * 4)
        a.br_cc(CC_NE, "pw_en_s")
        a.andi(R_M3, R_A2, 7)
        a.st_state(OFF_PLIC_PRIO_I8042, R_M3)
        a.ret()
    a.label("pw_en_s")
    a.cmpl(R_M2, 0x2080)
    a.br_cc(CC_NE, "pw_en_m")
    a.st_state(OFF_PLIC_EN_S0, R_A2)
    a.ret()
    a.label("pw_en_m")
    a.cmpl(R_M2, 0x2000)
    a.br_cc(CC_NE, "pw_thr_s")
    a.st_state(OFF_PLIC_EN_M0, R_A2)
    a.ret()
    a.label("pw_thr_s")
    a.cmpl(R_M2, 0x201000)
    a.br_cc(CC_NE, "pw_clm_s")
    a.andi(R_M3, R_A2, 7)
    a.st_state(OFF_PLIC_THR_S, R_M3)
    a.ret()
    a.label("pw_clm_s")
    a.cmpl(R_M2, 0x201004)
    a.br_cc(CC_NE, "pw_thr_m")
    a.ld_state(R_M3, OFF_PLIC_CLM_S)
    a.cmp(R_M3, R_A2)
    a.br_cc(CC_NE, "pw_ret")
    a.st_state(OFF_PLIC_CLM_S, 63)
    a.ret()
    a.label("pw_thr_m")
    a.cmpl(R_M2, 0x200000)
    a.br_cc(CC_NE, "pw_ret")
    a.andi(R_M3, R_A2, 7)
    a.st_state(OFF_PLIC_THR_M, R_M3)
    a.label("pw_ret")
    a.ret()

    if pci_passthru:
        # PCI Bus-0 ECAM write [0x30000000, 0x30100000)
        a.label("mmio_w_pci")
        a.addl(R_M2, R_A0, (-PCI_ECAM_BASE) & MASK32)
        a.cmpl(R_M2, PCI_ECAM_SIZE)
        a.br_cc(CC_AE, "mmio_w_pci_mmio")
        a.mov(R_M0, 63)
        a.andl(R_M3, R_M2, 0xFFF)
        a.cmpl(R_M3, 0x100)
        a.br_cc(CC_AE, "pci_w_ret")
        a.shri(R_M4, R_M2, 4)
        a.andl(R_M4, R_M4, 0xFF00)
        a.or_(R_M4, R_M4, R_M3)
        # Intercept 32-bit BAR / Expansion-ROM writes (0x10..0x24 or 0x30) for Linux pci_read_bases() sizing
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "pci_w_store")
        a.cmpi(R_M3, 0x30)
        a.br_cc(CC_E, "pci_w_is_bar")
        a.cmpi(R_M3, 0x10)
        a.br_cc(CC_B, "pci_w_store")
        a.cmpi(R_M3, 0x24)
        a.br_cc(CC_A, "pci_w_store")
        a.label("pci_w_is_bar")
        a.andl(R_TMP, R_A2, 0xFFFFF800)
        a.cmpl(R_TMP, 0xFFFFF800)
        a.br_cc(CC_E, "pci_w_set_sz")
        a.movl(R_TMP, MASK32)
        a.st_state(OFF_PCI_SIZING_ADDR, R_TMP)
        a.ret()
        a.label("pci_w_set_sz")
        a.st_state(OFF_PCI_SIZING_ADDR, R_M4)
        a.ret()
        a.label("pci_w_store")
        a.addl(R_TMP, R_M4, PCI_CFG_GUEST_PA)
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "pci_w_12")
        a.st32_guest(R_TMP, R_A2, commit=True)
        a.ret()
        a.label("pci_w_12")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "pci_w_1")
        a.st16_guest(R_TMP, R_A2, commit=True)
        a.ret()
        a.label("pci_w_1")
        a.st8_guest(R_TMP, R_A2, commit=True)
        a.label("pci_w_ret")
        a.ret()

        # Direct uncached PCI MMIO write (#86a, op=0x44 d=25 + FENCE)
        # First check ACPI/CMOS/PCI-CF8 I/O port bridge [0x10002000, 0x10002060)
        a.label("mmio_w_pci_mmio")
        a.addl(R_M2, R_A0, (-ACPI_IO_BASE) & MASK32)
        a.cmpl(R_M2, 0x60)
        a.br_cc(CC_AE, "mmio_w_pci_mmio_real")
        a.mov(R_M0, 63)
        for off_b, port_num in ((0x00, 0x0070), (0x04, 0x0071)):
            nxt = a.uid("acpiw8")
            a.cmpi(R_M2, off_b)
            a.br_cc(CC_NE, nxt)
            a.andl(R_M4, R_A2, 0xFF)
            a.movl(R_M3, port_num)
            a.br("acpi_w8_do")
            a.label(nxt)
        for off_b, port_num in ((0x08, 0x8000), (0x10, 0x8002), (0x14, 0x8004), (0x18, 0x8086)):
            nxt = a.uid("acpiw16")
            a.cmpi(R_M2, off_b)
            a.br_cc(CC_NE, nxt)
            a.andl(R_M4, R_A2, 0xFFFF)
            a.movl(R_M3, port_num)
            a.movl(R_M5, port_num + 4)
            a.br("acpi_w16_do")
            a.label(nxt)
        # +0x54: latch Type-1 CONFIG_ADDRESS; +0x58: execute 32-bit HW PCI config write via local6[0x0B/0x13/0x1B]
        # (exact Sony CMS 4.3.0#7 `0x0a4ac0..0x0a4ad0`: local6[0x13]=0xBF, local6[0x0B]=sel, local6[0x1B]=val [C=1])
        nxt_wpa = a.uid("acpiw_pa")
        a.cmpi(R_M2, 0x54)
        a.br_cc(CC_NE, nxt_wpa)
        a.st_state(OFF_HW_PCI_ADDR, R_A2, commit=True)
        a.ret()
        a.label(nxt_wpa)
        nxt_wpd = a.uid("acpiw_pd")
        a.cmpi(R_M2, 0x58)
        a.br_cc(CC_NE, nxt_wpd)
        a.ld_state(R_M3, OFF_HW_PCI_ADDR)
        a.shri(R_M5, R_M3, 11)
        a.andi(R_M5, R_M5, 31)
        lbl_ws21 = a.uid("pciw_s21")
        lbl_wsel = a.uid("pciw_sel")
        a.cmpi(R_M5, 21)
        a.br_cc(CC_E, lbl_ws21)
        a.addi(R_M5, R_M5, 11)
        a.br(lbl_wsel)
        a.label(lbl_ws21)
        a.addi(R_M5, 63, 11)
        a.label(lbl_wsel)
        a.addi(R_TMP, 63, 1)
        a.sll(R_TMP, R_TMP, R_M5)
        a.andl(R_M3, R_M3, 0x7FC)
        a.or_(R_M5, R_TMP, R_M3)
        a.movl(R_TMP, 0xBF)               # 0xB0 | 0x0F (32-bit PCI write)
        a.st_local6(0x13, R_TMP, commit=False)
        a.st_local6(0x0B, R_M5, commit=False)
        a.st_local6(0x1B, R_A2, commit=True)
        a.fence(commit=True)
        a.ret()
        a.label(nxt_wpd)
        a.ret()
        a.label("acpi_w8_do")
        if vga_wait_sr8:
            a.label("acpi_w8_sr8")
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, "acpi_w8_sr8", commit=True)
        a.out8(R_M3, R_M4, commit=True)
        a.nop(commit=True)
        a.nop(commit=True)
        a.alu1(0x72800003, commit=True)    # FLUSHB
        a.fence(commit=True)
        a.ret()
        a.label("acpi_w16_do")
        if vga_wait_sr8:
            a.label("acpi_w16_sr8")
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, "acpi_w16_sr8", commit=True)
        a.out16(R_M3, R_M5, R_M4, commit=True)
        a.nop(commit=True)
        a.nop(commit=True)
        a.alu1(0x72800003, commit=True)    # FLUSHB
        a.fence(commit=True)
        a.ret()
        a.label("acpi_w32_do")
        if vga_wait_sr8:
            a.label("acpi_w32_sr8")
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, "acpi_w32_sr8", commit=True)
        a.out32_r0(R_M3, R_M5, R_M4, commit=True)
        a.nop(commit=True)
        a.nop(commit=True)
        a.alu1(0x72800003, commit=True)    # FLUSHB
        a.fence(commit=True)
        a.ret()

        a.label("mmio_w_pci_mmio_real")
        a.addl(R_M2, R_A0, (-PCI_MMIO_CPU_BASE) & MASK32)
        a.cmpl(R_M2, 0x00300000)
        a.br_cc(CC_B, "mmio_w_pci_xlate")
        a.addl(R_M2, R_A0, (-FB_PCI_CPU_BASE) & MASK32)
        a.cmpl(R_M2, FB_VRAM_SIZE)
        a.br_cc(CC_B, "mmio_w_pci_xlate")
        a.mov(R_M4, R_A0)
        a.addl(R_M2, R_A0, (-0x000E0000) & MASK32)
        a.cmpl(R_M2, 0x00001000)
        a.br_cc(CC_B, "mmio_w_pci_direct")
        a.addl(R_M2, R_A0, (-0xE8000000) & MASK32)
        a.cmpl(R_M2, 0x00300000)
        a.br_cc(CC_B, "mmio_w_pci_direct")
        a.addl(R_M2, R_A0, (-FB_BASE) & MASK32)
        a.cmpl(R_M2, FB_VRAM_SIZE)
        a.br_cc(CC_AE, "mmio_w_unmapped")
        a.br("mmio_w_pci_direct")
        a.label("mmio_w_pci_xlate")
        a.addl(R_M4, R_A0, PCI_MMIO_TRANSLATE)
        a.label("mmio_w_pci_direct")
        a.mov(R_M0, 63)
        if vga_wait_sr8:
            a.label("pcid_w_sr8")
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, "pcid_w_sr8", commit=True)
        a.cmpi(R_A1, 4)
        a.br_cc(CC_NE, "pcid_w_12")
        a.st32_vga(R_M4, R_A2, vga_sel=vga_sel, commit=True)
        a.fence(commit=True)
        a.ret()
        a.label("pcid_w_12")
        a.cmpi(R_A1, 2)
        a.br_cc(CC_NE, "pcid_w_1")
        a.st16_vga(R_M4, R_A2, vga_sel=vga_sel, commit=True)
        a.fence(commit=True)
        a.ret()
        a.label("pcid_w_1")
        a.st8_vga(R_M4, R_A2, vga_sel=vga_sel, commit=True)
        a.fence(commit=True)
        a.ret()

    a.label("mmio_w_unmapped")
    a.addi(R_M0, 63, 1)
    a.ret()


def _emit_mem_accessors(a: RV32Asm) -> None:
    """Subroutines `mem_load` and `mem_store` handling misaligned accesses, Sv32+DTLB, RAM, and MMIO.

    `mem_load`:
      Inputs: R_A0 = va, R_A1 = width (1, 2, 4)
      Outputs: R_M0 = 0 (ok, R_M1 = zero-extended value) or 1 (trapped! jump directly to main_loop)
    `mem_store`:
      Inputs: R_A0 = va, R_A1 = width (1, 2, 4), R_A2 = value
      Outputs: R_M0 = 0 (ok) or 1 (trapped!)
    """
    # --- mem_load ---
    a.label("mem_load")
    a.addi(R_TMP, R_A1, -1)
    a.and_(R_TMP, R_A0, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "ml_aligned")
    # Misaligned: one byte load per byte, last byte first (each with its own translation), like the JIT's hardware
    # path, which does unaligned accesses natively. R_M2/R_M3 are free between the byte loads.
    a.push_lr(R_LR_SAVE)
    a.push(R_A0)
    a.push(R_A1)
    a.push(63)                         # value so far
    a.add(R_A0, R_A0, R_A1)
    a.label("ml_mis_loop")
    a.addi(R_A0, R_A0, -1)
    a.addi(R_A1, 63, 1)
    a.call("mem_load")
    a.pop(R_M2)
    a.shli(R_M2, R_M2, 8)
    a.or_(R_M1, R_M1, R_M2)
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(R_M3, R_TMP)            # va
    a.cmp(R_A0, R_M3)
    a.br_cc(CC_E, "ml_mis_done")
    a.push(R_M1)
    a.br("ml_mis_loop")
    a.label("ml_mis_done")
    a.pop(R_A1)
    a.pop(R_A0)
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.mov(R_M0, 63)
    a.ret()

    a.label("ml_aligned")
    # Bare mode? (R_SATP >= 0)
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "ml_sv32")
    # Bare: check RAM [0x80000000, 0x80000000 + RAM_SIZE)
    a.addl(R_TMP, R_A0, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "ml_mmio_bare")
    a.sub(R_M1, R_A0, R_RAM_OFF)
    a.br("ml_do_ram")

    a.label("ml_mmio_bare")
    a.mov(R_M1, R_A0)
    a.br("ml_do_mmio")

    a.label("ml_sv32")
    # Build DTLB_R tag = (va & ~0xFFF) | 1 | (PRIV << 1) | ((SSTATUS & SUM)?4:0) | ((SSTATUS & MXR)?8:0)
    a.andl(R_M2, R_A0, 0xFFFFF000)
    a.shli(R_TMP, R_PRIV, 1)
    a.ori(R_TMP, R_TMP, 1)
    a.or_(R_M2, R_M2, R_TMP)
    a.testl(R_SSTATUS, SSTATUS_SUM)
    a.br_cc(CC_E, "ml_nosum")
    a.ori(R_M2, R_M2, 4)
    a.label("ml_nosum")
    a.testl(R_SSTATUS, SSTATUS_MXR)
    a.br_cc(CC_E, "ml_nomxr")
    a.ori(R_M2, R_M2, 8)
    a.label("ml_nomxr")
    # DTLB_R lookup
    a.shri(R_TMP, R_A0, 12)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.shladd(R_TMP2, R_TMP, R_DTLB_R, 3)
    a.ld32_cms(R_M3, R_TMP2)
    a.cmp(R_M3, R_M2)
    a.br_cc(CC_NE, "ml_tlb_miss")
    a.addi(R_TMP2, R_TMP2, 4)
    a.ld32_cms(R_M1, R_TMP2)
    a.andl(R_TMP, R_A0, 0xFFF)
    a.or_(R_M1, R_M1, R_TMP)
    a.br("ml_do_ram")

    a.label("ml_tlb_miss")
    a.push_lr(R_LR_SAVE)
    a.push(R_A1)                       # save width
    a.addi(R_A1, 63, 1)                # access = LOAD
    a.mov(R_A2, R_M2)                  # tag
    a.mov(R_A3, R_DTLB_R)
    a.call("sv32_walk")
    a.pop(R_A1)                        # restore width
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "ml_do_ram")
    a.cmpi(R_M0, 1)
    a.br_cc(CC_E, "ml_do_mmio")
    # Page fault!
    a.mov(R_T0, R_M1)
    a.mov(R_T1, R_A0)
    a.br("take_trap_entry")

    a.label("ml_do_ram")
    # R_M1 = guest_phys, R_A1 = width (1, 2, 4)
    a.cmpi(R_A1, 4)
    a.br_cc(CC_NE, "ml_ram_12")
    a.ld32_phys(R_M1, R_M1)
    a.mov(R_M0, 63)
    a.ret()
    a.label("ml_ram_12")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_NE, "ml_ram_1")
    a.ld16_phys(R_M1, R_M1)
    a.andl(R_M1, R_M1, 0xFFFF)
    a.mov(R_M0, 63)
    a.ret()
    a.label("ml_ram_1")
    a.ld8_phys(R_M1, R_M1)
    a.andl(R_M1, R_M1, 0xFF)
    a.mov(R_M0, 63)
    a.ret()

    a.label("ml_do_mmio")
    # R_M1 = rv_pa, R_A0 = va, R_A1 = width
    a.push_lr(R_LR_SAVE)
    a.push(R_A0)
    a.mov(R_A0, R_M1)
    a.call("mmio_read")
    a.pop(R_A0)
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "ml_mmio_ok")
    a.addi(R_T0, 63, CAUSE_LOAD_ACCESS)
    a.mov(R_T1, R_A0)
    a.br("take_trap_entry")
    a.label("ml_mmio_ok")
    a.ret()

    # --- mem_store ---
    a.label("mem_store")
    a.addi(R_TMP, R_A1, -1)
    a.and_(R_TMP, R_A0, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "ms_aligned")
    # Misaligned: one byte store per byte, last byte first, so a fault on the second page changes nothing.
    a.push_lr(R_LR_SAVE)
    a.push(R_A0)
    a.push(R_A1)
    a.push(R_A2)
    a.add(R_A0, R_A0, R_A1)
    a.label("ms_mis_loop")
    a.addi(R_A0, R_A0, -1)
    a.addi(R_TMP, R_SP, 8)
    a.ld32_cms(R_M3, R_TMP)            # va
    a.ld32_cms(R_M2, R_SP)             # value
    a.sub(R_TMP, R_A0, R_M3)
    a.shli(R_TMP, R_TMP, 3)
    a.srl(R_A2, R_M2, R_TMP)
    a.andl(R_A2, R_A2, 0xFF)
    a.addi(R_A1, 63, 1)
    a.call("mem_store")
    a.addi(R_TMP, R_SP, 8)
    a.ld32_cms(R_M3, R_TMP)
    a.cmp(R_A0, R_M3)
    a.br_cc(CC_NE, "ms_mis_loop")
    a.pop(R_A2)
    a.pop(R_A1)
    a.pop(R_A0)
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.mov(R_M0, 63)
    a.ret()

    a.label("ms_aligned")
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "ms_sv32")
    a.addl(R_TMP, R_A0, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "ms_mmio_bare")
    a.sub(R_M1, R_A0, R_RAM_OFF)
    a.br("ms_do_ram")

    a.label("ms_mmio_bare")
    a.mov(R_M1, R_A0)
    a.br("ms_do_mmio")

    a.label("ms_sv32")
    a.andl(R_M2, R_A0, 0xFFFFF000)
    a.shli(R_TMP, R_PRIV, 1)
    a.ori(R_TMP, R_TMP, 1)
    a.or_(R_M2, R_M2, R_TMP)
    a.testl(R_SSTATUS, SSTATUS_SUM)
    a.br_cc(CC_E, "ms_nosum")
    a.ori(R_M2, R_M2, 4)
    a.label("ms_nosum")
    a.shri(R_TMP, R_A0, 12)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.shladd(R_TMP2, R_TMP, R_DTLB_W, 3)
    a.ld32_cms(R_M3, R_TMP2)
    a.cmp(R_M3, R_M2)
    a.br_cc(CC_NE, "ms_tlb_miss")
    a.addi(R_TMP2, R_TMP2, 4)
    a.ld32_cms(R_M1, R_TMP2)
    a.andl(R_TMP, R_A0, 0xFFF)
    a.or_(R_M1, R_M1, R_TMP)
    a.br("ms_do_ram")

    a.label("ms_tlb_miss")
    a.push_lr(R_LR_SAVE)
    a.push(R_A1)
    a.push(R_A2)
    a.addi(R_A1, 63, 2)                # access = STORE
    a.mov(R_A2, R_M2)                  # tag
    a.mov(R_A3, R_DTLB_W)
    a.call("sv32_walk")
    a.pop(R_A2)
    a.pop(R_A1)
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "ms_do_ram")
    a.cmpi(R_M0, 1)
    a.br_cc(CC_E, "ms_do_mmio")
    a.mov(R_T0, R_M1)
    a.mov(R_T1, R_A0)
    a.br("take_trap_entry")

    a.label("ms_do_ram")
    a.cmpi(R_A1, 4)
    a.br_cc(CC_NE, "ms_ram_12")
    a.st32_guest(R_M1, R_A2, commit=True)
    a.mov(R_M0, 63)
    a.ret()
    a.label("ms_ram_12")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_NE, "ms_ram_1")
    a.st16_guest(R_M1, R_A2, commit=True)
    a.mov(R_M0, 63)
    a.ret()
    a.label("ms_ram_1")
    a.st8_guest(R_M1, R_A2, commit=True)
    a.mov(R_M0, 63)
    a.ret()

    a.label("ms_do_mmio")
    a.push_lr(R_LR_SAVE)
    a.push(R_A0)
    a.mov(R_A0, R_M1)
    a.call("mmio_write")
    a.pop(R_A0)
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "ms_mmio_ok")
    a.addi(R_T0, 63, CAUSE_STORE_ACCESS)
    a.mov(R_T1, R_A0)
    a.br("take_trap_entry")
    a.label("ms_mmio_ok")
    a.ret()


def _emit_traps_irqs_sbi(
    a: RV32Asm,
    *,
    vga_sel: int = 25,
    emit_com1: bool = True,
    debug_vga: bool = False,
    i8042_fifo: bool = False,
    s4_cycle: bool = False,
    hw_reboot: bool = False,
    pci_passthru: bool = False,
    enable_jit: bool = False,
    enable_hw_tlb: bool = False,
    hw_tsc_time: bool = False,
) -> None:
    """Trap entry, interrupt poll, and OpenSBI shim."""
    # --- take_trap_entry: R_T0 = cause, R_T1 = tval ---
    a.label("take_trap_entry")
    if debug_vga:
        a.vga_mark(8, "T", vga_sel=vga_sel, attr=0x4F)
        # If stvec == 0 (unhandled early trap), dump PC / CAUSE / TVAL / INSN on row 23 and halt!
        a.ld_state(R_TMP, OFF_STVEC)
        skip_dump = a.uid("tt_has_stvec")
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, skip_dump)
        a.vga_hex32_at(8, 10, R_PC, vga_sel=vga_sel)
        a.vga_hex32_at(10, 10, R_T0, vga_sel=vga_sel)
        a.vga_hex32_at(12, 10, R_T1, vga_sel=vga_sel)
        a.vga_hex32_at(14, 10, R_INSN, vga_sel=vga_sel)
        a.vga_hex32_at(16, 10, R_TIME_LO, vga_sel=vga_sel)
        halt_t = a.uid("tt_halt")
        a.label(halt_t)
        a.br(halt_t, commit=True)
        a.label(skip_dump)
    # Reset native SP cleanly (in case we branched here from inside mem_load/mem_store)
    a.movl(R_SP, STAGE2_STACK_TOP)
    a.andl(R_T2, R_SSTATUS, SSTATUS_SIE)
    a.andl(R_SSTATUS, R_SSTATUS, (~(SSTATUS_SIE | SSTATUS_SPIE | SSTATUS_SPP)) & MASK32)
    a.cmpi(R_T2, 0)
    a.br_cc(CC_E, "tt_nosie")
    a.ori(R_SSTATUS, R_SSTATUS, SSTATUS_SPIE)
    a.label("tt_nosie")
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, "tt_wasu")
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_SPP)
    a.label("tt_wasu")
    a.st_state(OFF_SEPC, R_PC)
    a.st_state(OFF_SCAUSE, R_T0)
    a.st_state(OFF_STVAL, R_T1)
    a.addi(R_PRIV, 63, 1)
    if enable_hw_tlb:
        # Zero-flush U->S transition: update hardware CPL=0 in local6[0x02]!
        a.call("hw_tlb_set_priv")
    a.movl(R_RESV, MASK32)
    a.ld_state(R_T2, OFF_STVEC)
    a.andl(R_PC, R_T2, 0xFFFFFFFC)
    # Vectored IRQ? (stvec & 3) == 1 && (cause < 0)
    a.andi(R_TMP, R_T2, 3)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_NE, "main_loop")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_GE, "main_loop")
    a.andl(R_TMP, R_T0, 0x7FFFFFFF)
    a.shladd(R_PC, R_TMP, R_PC, 2)
    a.br("main_loop")

    # --- check_irqs: poll timer & PLIC, deliver highest-priority enabled IRQ ---
    a.label("check_irqs")
    if enable_jit:
        a.movl(R_IRQ_CNT, 4096)         # strictly > JIT_MAX_BLOCK_INSNS (120); 8x fewer STUB_IRQ exits!
    else:
        a.addi(R_IRQ_CNT, 63, 64)
    if i8042_fifo:
        # Drain hardware PS/2 i8042 every 0.5 ms (or every 8th check_irqs) so
        # keystrokes & pointing stick packets queue cleanly even during slow redraws!
        if hw_tsc_time:
            a.emit_poll_due(OFF_PS2_POLL, PS2_POLL_CYCLES, "ci_nops2", R_T2, R_T3)
        else:
            a.ld_state(R_T2, OFF_PS2_POLL)
            a.addi(R_T2, R_T2, 1)
            a.andi(R_T2, R_T2, 7)
            a.st_state(OFF_PS2_POLL, R_T2)
            a.cmpi(R_T2, 0)
            a.br_cc(CC_NE, "ci_nops2")
        a.call("ps2_drain_hw")
        a.label("ci_nops2")
    a.ld_state(R_T2, OFF_SIP)
    # Check 64-bit unsigned (TIME_HI:TIME_LO) >= (STCMP_HI:STCMP_LO)
    if hw_tsc_time:
        a.emit_rd_hw_time(R_M0, R_M1, R_M2)
        a.cmp(R_M1, R_STCMP_HI)
        a.br_cc(CC_B, "ci_notimer")
        a.br_cc(CC_A, "ci_timer_set")
        a.cmp(R_M0, R_STCMP_LO)
        a.br_cc(CC_B, "ci_notimer")
    else:
        a.cmp(R_TIME_HI, R_STCMP_HI)
        a.br_cc(CC_B, "ci_notimer")
        a.br_cc(CC_A, "ci_timer_set")
        a.cmp(R_TIME_LO, R_STCMP_LO)
        a.br_cc(CC_B, "ci_notimer")
    a.label("ci_timer_set")
    a.ori(R_T2, R_T2, IRQ_STIP)
    a.label("ci_notimer")

    # Check PLIC S-mode external IRQ pending (UART IRQ 10, PCI IRQ 11, i8042 FIFO IRQ 12)
    ci_after_uart = "ci_chk_pci" if pci_passthru else ("ci_chk_i8042" if i8042_fifo else "ci_noext")
    a.andl(R_T2, R_T2, (~IRQ_SEIP) & MASK32)
    a.ld_state(R_T3, OFF_PLIC_CLM_S)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "ci_noext")
    a.ld_state(R_T3, OFF_UART_IER)
    a.testi(R_T3, 2)
    a.br_cc(CC_E, ci_after_uart)
    a.ld_state(R_T3, OFF_UART_THRE)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_E, ci_after_uart)
    a.ld_state(R_T3, OFF_PLIC_PRIO)
    a.ld_state(R_T4, OFF_PLIC_THR_S)
    a.cmp(R_T3, R_T4)
    a.br_cc(CC_BE, ci_after_uart)
    a.ld_state(R_T3, OFF_PLIC_EN_S0)
    a.testl(R_T3, 1 << UART_IRQ)
    a.br_cc(CC_E, ci_after_uart)
    a.orl(R_T2, R_T2, IRQ_SEIP)
    if pci_passthru:
        ci_after_pci = "ci_chk_i8042" if i8042_fifo else "ci_noext"
        a.br("ci_noext")
        a.label("ci_chk_pci")
        a.ld_state(R_T3, OFF_PLIC_PRIO_PCI)
        a.ld_state(R_T4, OFF_PLIC_THR_S)
        a.cmp(R_T3, R_T4)
        a.br_cc(CC_BE, ci_after_pci)
        a.ld_state(R_T3, OFF_PLIC_EN_S0)
        a.testl(R_T3, 1 << PCI_IRQ)
        a.br_cc(CC_E, ci_after_pci)
        # Poll Slave 8259A IRR (port 0xA0, OCW3 0x0A pre-selected): bit 1 = PCI IRQ 9
        a.mov(R_M5, R_T2)
        a.movl(R_T2, 0x00A0)
        a.in8_r0_r40(commit=True)
        a.mov(R_T2, R_M5)
        a.testi(0, 2)
        a.br_cc(CC_E, ci_after_pci)
        a.orl(R_T2, R_T2, IRQ_SEIP)
    if i8042_fifo:
        a.br("ci_noext")
        a.label("ci_chk_i8042")
        a.ld_state(R_T3, OFF_PLIC_PRIO_I8042)
        a.ld_state(R_T4, OFF_PLIC_THR_S)
        a.cmp(R_T3, R_T4)
        a.br_cc(CC_BE, "ci_noext")
        a.ld_state(R_T3, OFF_PLIC_EN_S0)
        a.testl(R_T3, 1 << I8042_IRQ)
        a.br_cc(CC_E, "ci_noext")
        a.ld_state(R_T3, OFF_PS2_HEAD)
        a.ld_state(R_T4, OFF_PS2_TAIL)
        a.cmp(R_T3, R_T4)
        a.br_cc(CC_E, "ci_noext")
        a.orl(R_T2, R_T2, IRQ_SEIP)
    a.label("ci_noext")
    a.st_state(OFF_SIP, R_T2)

    a.ld_state(R_T3, OFF_SIE)
    a.and_(R_T4, R_T2, R_T3)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "main_loop_after_irq")
    # If S-mode and SSTATUS.SIE == 0, masked
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, "ci_deliver")
    a.testi(R_SSTATUS, SSTATUS_SIE)
    a.br_cc(CC_E, "main_loop_after_irq")

    a.label("ci_deliver")
    a.mov(R_T1, 63)                    # tval = 0
    a.testl(R_T4, IRQ_SEIP)
    a.br_cc(CC_E, "ci_try_ssip")
    a.movl(R_T0, CAUSE_IRQ_BIT | 9)
    a.br("take_trap_entry")
    a.label("ci_try_ssip")
    a.testi(R_T4, IRQ_SSIP)
    a.br_cc(CC_E, "ci_try_stip")
    a.movl(R_T0, CAUSE_IRQ_BIT | 1)
    a.br("take_trap_entry")
    a.label("ci_try_stip")
    a.movl(R_T0, CAUSE_IRQ_BIT | 5)
    a.br("take_trap_entry")

    # --- OpenSBI handler (entered from S-mode ECALL) ---
    a.label("handle_sbi")
    if debug_vga:
        a.vga_mark(6, "S", vga_sel=vga_sel)
    a.ld_xreg_imm(R_T0, 17)            # a7 = eid
    a.ld_xreg_imm(R_T1, 16)            # a6 = fid
    a.ld_xreg_imm(R_T2, 10)            # a0
    a.ld_xreg_imm(R_T3, 11)            # a1
    a.ld_xreg_imm(R_T4, 12)            # a2
    a.mov(R_T5, 63)                    # err = 0
    a.mov(R_T6, 63)                    # val = 0

    # EID 0x54494D45 ("TIME") or EID 0x00 (legacy SET_TIMER)
    a.cmpl(R_T0, 0x54494D45)
    a.br_cc(CC_E, "sbi_time")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "sbi_not_time")
    a.label("sbi_time")
    a.mov(R_STCMP_LO, R_T2)
    a.mov(R_STCMP_HI, R_T3)
    a.ld_state(R_TMP, OFF_SIP)
    a.andl(R_TMP, R_TMP, (~IRQ_STIP) & MASK32)
    a.st_state(OFF_SIP, R_TMP)
    a.br("sbi_done")

    a.label("sbi_not_time")
    # Legacy PUTCHAR (1)
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "sbi_not_putc")
    a.mov(R_M3, R_T2)
    a.call("console_putc")
    a.br("sbi_done")

    a.label("sbi_not_putc")
    # Legacy GETCHAR (2) -> -1
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "sbi_not_getc")
    a.addi(R_T5, 63, -1)
    a.br("sbi_done")

    a.label("sbi_not_getc")
    # Legacy CLEAR_IPI (3)
    a.cmpi(R_T0, 3)
    a.br_cc(CC_NE, "sbi_not_clripi")
    a.ld_state(R_TMP, OFF_SIP)
    a.andl(R_TMP, R_TMP, (~IRQ_SSIP) & MASK32)
    a.st_state(OFF_SIP, R_TMP)
    a.br("sbi_done")

    a.label("sbi_not_clripi")
    # Legacy SEND_IPI (4) or sPI (0x735049)
    a.cmpi(R_T0, 4)
    a.br_cc(CC_E, "sbi_sendipi")
    a.cmpl(R_T0, 0x735049)
    a.br_cc(CC_NE, "sbi_not_sendipi")
    a.label("sbi_sendipi")
    a.ld_state(R_TMP, OFF_SIP)
    a.ori(R_TMP, R_TMP, IRQ_SSIP)
    a.st_state(OFF_SIP, R_TMP)
    a.br("sbi_done")

    a.label("sbi_not_sendipi")
    # Legacy FENCE (5,6,7) or RFNC (0x52464E43)
    a.cmpl(R_T0, 0x52464E43)
    a.br_cc(CC_E, "sbi_rfnc")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_B, "sbi_not_rfnc")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_A, "sbi_not_rfnc")
    a.label("sbi_rfnc")
    a.ld_state(R_TMP, 0x298)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(0x298, R_TMP)
    a.call("tlb_flush")
    a.br("sbi_done")

    a.label("sbi_not_rfnc")
    # Legacy SHUTDOWN (8) or SRST (0x53525354)
    a.cmpi(R_T0, 8)
    a.br_cc(CC_E, "sbi_shutdown")
    a.cmpl(R_T0, 0x53525354)
    a.br_cc(CC_NE, "sbi_not_srst")
    a.label("sbi_shutdown")
    if debug_vga:
        a.vga_mark(9, "H", vga_sel=vga_sel, attr=0x2E)
    if emit_com1:
        # Write 0 to isa-debug-exit port 0xF4 (exits QEMU with rc=1), then spin on real HW
        a.movl(R_TMP, 0x00F4)
        a.out8(R_TMP, 63, commit=True)
    if s4_cycle:
        # Reboot through S4 with the USB power cut: a plain reset usually ends in the BIOS stop "0211, press F1".
        a.br("vaio_s4_cycle")
    if hw_reboot:
        # Real VAIO hardware reset via FADT keyboard-controller pulse (port 0x64 <- 0xFE),
        # with 0xCF9 fallback. After the guest has used USB, the BIOS usually stops at 0211 (F1).
        a.label("sbi_hw_rst_sr8_1")
        a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
        a.testi(R_TMP2, 8, commit=True)
        a.br_cc(CC_E, "sbi_hw_rst_sr8_1", commit=True)
        a.addi(R_M3, 63, 0x64)
        a.movl(R_M4, 0xFE)
        a.out8(R_M3, R_M4, commit=True)
        a.nop(commit=True)
        a.nop(commit=True)
        a.alu1(0x72800003, commit=True)    # FLUSHB
        a.fence(commit=True)
        # Short spin then 0xCF9 fallback
        a.movl(R_M2, 200000)
        a.label("sbi_hw_rst_wait")
        a.addi(R_M2, R_M2, -1)
        a.cmpi(R_M2, 0)
        a.br_cc(CC_NE, "sbi_hw_rst_wait")
        a.label("sbi_hw_rst_sr8_2")
        a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
        a.testi(R_TMP2, 8, commit=True)
        a.br_cc(CC_E, "sbi_hw_rst_sr8_2", commit=True)
        a.movl(R_M3, 0x0CF9)
        a.addi(R_M4, 63, 0x06)
        a.out8(R_M3, R_M4, commit=True)
        a.nop(commit=True)
        a.nop(commit=True)
        a.alu1(0x72800003, commit=True)
        a.fence(commit=True)
    a.label("sbi_halt_spin")
    a.br("sbi_halt_spin", commit=True)

    a.label("sbi_not_srst")
    # BASE (0x10)
    a.cmpi(R_T0, 0x10)
    a.br_cc(CC_NE, "sbi_not_base")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "sbi_base_1")
    a.movl(R_T6, 0x02000000)           # SBI v2.0
    a.br("sbi_done")
    a.label("sbi_base_1")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "sbi_base_2")
    a.addi(R_T6, 63, 1)                # OpenSBI impl ID
    a.br("sbi_done")
    a.label("sbi_base_2")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "sbi_base_3")
    a.movl(R_T6, 0x00010006)
    a.br("sbi_done")
    a.label("sbi_base_3")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "sbi_done")
    # probe_extension(a0): return 1 for supported EIDs
    a.cmpl(R_T2, 9)
    a.br_cc(CC_B, "sbi_probe_yes")
    for eid in (0x10, 0x54494D45, 0x735049, 0x52464E43, 0x48534D, 0x53525354, 0x4442434E):
        a.cmpl(R_T2, eid)
        a.br_cc(CC_E, "sbi_probe_yes")
    a.br("sbi_done")
    a.label("sbi_probe_yes")
    a.addi(R_T6, 63, 1)
    a.br("sbi_done")

    a.label("sbi_not_base")
    # HSM (0x48534D)
    a.cmpl(R_T0, 0x48534D)
    a.br_cc(CC_NE, "sbi_not_hsm")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "sbi_err_param")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "sbi_err_param")
    a.br("sbi_done")                   # hart 0 = STARTED (0)

    a.label("sbi_not_hsm")
    # DBCN (0x4442434E)
    a.cmpl(R_T0, 0x4442434E)
    a.br_cc(CC_NE, "sbi_err_notsup")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "sbi_dbcn_0")
    # write_byte(a0)
    a.mov(R_M3, R_T2)
    a.call("console_putc")
    a.br("sbi_done")
    a.label("sbi_dbcn_0")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "sbi_dbcn_1")
    # write(num_bytes=a0, base_lo=a1, base_hi=a2)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_NE, "sbi_err_param")
    a.addl(R_TMP, R_T3, (-RV_RAM_BASE) & MASK32)
    a.add(R_TMP2, R_TMP, R_T2)
    a.cmp(R_TMP2, R_RAM_SIZE)
    a.br_cc(CC_A, "sbi_err_param")
    a.sub(R_T7, R_T3, R_RAM_OFF)       # guest phys ptr
    a.mov(R_T6, R_T2)                  # val = num_bytes
    a.label("sbi_dbcn_loop")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_E, "sbi_done")
    a.ld8_phys(R_M3, R_T7)
    a.call("console_putc")
    a.addi(R_T7, R_T7, 1)
    a.addi(R_T2, R_T2, -1)
    a.br("sbi_dbcn_loop")
    a.label("sbi_dbcn_1")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "sbi_err_notsup")
    # read -> 0 bytes available
    a.br("sbi_done")

    a.label("sbi_err_param")
    a.addi(R_T5, 63, -3)
    a.br("sbi_done")

    a.label("sbi_err_notsup")
    a.addi(R_T5, 63, -2)

    a.label("sbi_done")
    a.st_xreg_imm(10, R_T5)
    a.cmpi(R_T0, 0x10)
    a.br_cc(CC_B, "sbi_legacy_ret")
    a.st_xreg_imm(11, R_T6)
    a.label("sbi_legacy_ret")
    a.addi(R_PC, R_PC, 4)
    a.br("retire_and_check_irq")


def _emit_muldiv(a: RV32Asm) -> None:
    """Hardware-accelerated RV32M subroutines (`hw_divu`, `hw_remu`, `hw_div`, `hw_rem`)
    and Stage-2 interpreter handler `exec_muldiv`.

    Uses TM5800 native hardware primitives verified in stock CMS 4.3.0#7:
      - MMX `IMULS` (0x860) / `IMULUS` (0x868) via `local5[8..9]` + `w16..w18`
        with exact stock CMS spacing (`FILD->IMUL >= 2`, `IMUL->FIST == 5`).
      - Coupled `CATNE20 | SHLD` (0x068 | 0x0D7) hardware restoring divide-step
        (matching stock CMS `__udivsi3`/`__divsi3`/`__umodsi3`, including 7-bit
        8-step fast path + full 32-step path + `FBARR` 0x30B0000E).

    Leaf Divide ABI (shared by BOTH Stage-2 interpreter AND native VLIW JIT!):
      Inputs:   R_T0 (r38) = dividend a, R_T1 (r39) = divisor b
      Output:   R_T0 (r38) = quotient or remainder (RISC-V exact edge cases)
      Clobbers: R_T0, R_T1, R_T2, R_M0, R_M1, R_TMP, native flags, csr(0x460, 0)
      Preserves: ALL 31 pinned RV32 GPRs (r1..r15, r32..r37, r41..r46, r48..r51),
                 ALL pinned VM state (r16..r31), and R_SP (r47)! Zero stack/MTLR!
    """
    # =========================================================================
    # Leaf Hardware Divide/Remainder Subroutines (`hw_divu`, `hw_remu`, `hw_div`, `hw_rem`)
    # R_T2 mode bits: bit 0 = return remainder (1) vs quotient (0); bit 1 = negate result (2).
    # =========================================================================

    # --- hw_remu(R_T0=a, R_T1=b) -> R_T0 = a %u b ---
    a.label("hw_remu")
    a.cmpi(R_T1, 0)                   # sets Z (b==0) AND N (b>=0x80000000) for hw_udiv_body_flagged!
    a.br_cc_alu0(CC_E, "hw_div_ret", _imm(0x103, R_T2, 63, 1))  # mode = 1 (rem, positive)
    a.br_alu0("hw_udiv_body_flagged", _rr(0x138, R_M1, R_T0, R_T1))  # R_M1 = num | den (preserves flags!)

    # --- hw_div(R_T0=a, R_T1=b) -> R_T0 = a /s b ---
    a.label("hw_div")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "hw_div_by_zero_q")  # b == 0 -> -1
    a.cmpi(R_T1, -1)
    a.br_cc(CC_NE, "hw_div_no_ovf")
    a.cmpl(R_T0, 0x80000000)
    a.br_cc(CC_E, "hw_div_ret")       # INT32_MIN / -1 -> INT32_MIN (already in R_T0!)
    a.label("hw_div_no_ovf")
    a.mov(R_T2, 63)                   # mode = 0 (quot, positive)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_GE, "hw_div_apos")
    a.sub(R_T0, 63, R_T0)
    a.addi(R_T2, 63, 2)               # negate quot
    a.label("hw_div_apos")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_GE, "hw_udiv_body")
    a.sub(R_T1, 63, R_T1)
    a.addi(R_TMP, 63, 2)
    a.xor(R_T2, R_T2, R_TMP)          # flip negate bit
    a.br("hw_udiv_body")

    # --- hw_rem(R_T0=a, R_T1=b) -> R_T0 = a %s b ---
    a.label("hw_rem")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "hw_div_ret")       # b == 0 -> a
    a.cmpi(R_T1, -1)
    a.br_cc(CC_NE, "hw_rem_no_ovf")
    a.cmpl(R_T0, 0x80000000)
    a.br_cc(CC_NE, "hw_rem_no_ovf")
    a.mov(R_T0, 63)                   # INT32_MIN % -1 -> 0
    a.ret()
    a.label("hw_rem_no_ovf")
    a.addi(R_T2, 63, 1)               # mode = 1 (rem, positive)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_GE, "hw_rem_apos")
    a.sub(R_T0, 63, R_T0)
    a.addi(R_T2, 63, 3)               # mode = 3 (rem, negate — sign follows dividend!)
    a.label("hw_rem_apos")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_GE, "hw_udiv_body")
    a.sub(R_T1, 63, R_T1)
    a.br("hw_udiv_body")

    a.label("hw_div_by_zero_q")
    a.addi(R_T0, 63, -1)
    a.ret()

    # --- hw_divu(R_T0=a, R_T1=b) -> R_T0 = a /u b ---
    a.label("hw_divu")
    a.cmpi(R_T1, 0)                   # sets Z (b==0) AND N (b>=0x80000000)!
    a.br_cc_alu0(CC_E, "hw_div_by_zero_q", _rr(0x138, R_T2, 63, 63))  # mode = 0 (quot, positive)
    a.br_alu0("hw_udiv_body_flagged", _rr(0x138, R_M1, R_T0, R_T1))  # R_M1 = num | den (preserves flags!)

    # --- Shared Unsigned Core: R_T0=num, R_T1=den (>= 1), R_T2=mode ---
    a.label("hw_udiv_body")
    # Guard den >= 0x80000000: q is 0 or 1 in 4 bundles, and guarantees den <= 0x7FFFFFFF for CATNE20!
    a.cmpi(R_T1, 0)
    a.or_(R_M1, R_T0, R_T1)           # R_M1 = num | den (preserves flags from cmpi!)
    a.label("hw_udiv_body_flagged")
    a.br_cc(CC_L, "hw_udiv_large_den")
    # Fast 7-bit path: (num | den) < 128 -> 8 hardware SHLD|CATNE20 steps (matches stock CMS __udivsi3!)
    a.testi(R_M1, -128)
    a.br_cc(CC_E, "hw_udiv_fast7")
    # Full 32-bit hardware restoring divide: 1 div_start + 32 coupled CATNE20|SHLD + FBARR
    a.div_start(R_T0, 1)
    a.div_step(R_M0, 63, R_T1, R_T0)
    for _ in range(31):
        a.div_step(R_M0, R_M0, R_T1, R_T0)
    a.fbarr()
    a.br("hw_udiv_finish")

    a.label("hw_udiv_fast7")
    a.div_start(R_T0, 25)
    a.div_step(R_M0, 63, R_T1, R_T0)
    for _ in range(7):
        a.div_step(R_M0, R_M0, R_T1, R_T0)
    a.fbarr()
    # Falls straight into hw_udiv_finish (0 extra branch bundles on hot 7-bit path!)

    a.label("hw_udiv_finish")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_E, "hw_div_ret")       # mode == 0 (divu / +div): immediate exit!
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "hw_udiv_neg")
    a.ret_alu0(_rr(0x138, R_T0, R_M0, 63))  # mode == 1 (remu / +rem): 1-cycle {RET | mov R_T0, R_M0}!
    a.label("hw_udiv_neg")
    a.testi(R_T2, 1)
    a.br_cc(CC_E, "hw_udiv_do_neg")
    a.mov(R_T0, R_M0)                 # mode == 3 (-rem)
    a.label("hw_udiv_do_neg")
    a.ret_alu0(_rr(0x130, R_T0, 63, R_T0))  # mode == 2 (-div) or 3 (-rem): {RET | sub R_T0, 0, R_T0}!
    a.label("hw_div_ret")
    a.ret()

    a.label("hw_udiv_large_den")
    a.mov(R_M0, R_T0)                 # r = num
    a.mov(R_T0, 63)                   # q = 0
    a.cmp(R_M0, R_T1)
    a.br_cc(CC_B, "hw_udiv_finish")
    a.sub(R_M0, R_M0, R_T1)           # r = num - den
    a.addi(R_T0, 63, 1)               # q = 1
    a.br("hw_udiv_finish")

    # =========================================================================
    # Stage-2 Interpreter RV32M Handler `exec_muldiv`:
    # Inputs: R_RS1 (a), R_RS2 (b), R_RD, R_T0 = funct3 (0..7)
    # =========================================================================
    a.label("exec_muldiv")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_AE, "md_divrem")

    # Hardware 32x32->64 Multiply via local5[8..9] + scratch w30..w31 (IMULS / IMULUS;
    # never clobbers JIT-pinned FP regs w0..w29! d==x verified in stock CMS 4.3.0#7.)
    a.st32_local5(8, R_RS1)
    a.st32_local5(9, R_RS2)
    a.fild_local5(30, 8)
    a.fild_local5(31, 9)
    a.cmpi(R_T0, 2)                   # fills FILD -> IMUL gap (dist = 3 >= 2)
    a.br_cc(CC_AE, "md_mul_u")
    # MUL (0) / MULH (1): signed 32x32->64 via IMULS
    a.imuls(30, 30, 31)
    a.nop()
    a.nop()
    a.nop()
    a.cmpi(R_T0, 0)                   # slot +4
    a.fist_local5(8, 30)              # slot +5 (exact 117/117 stock CMS dist=5!)
    a.br_cc(CC_NE, "md_mul_hi")
    a.ld32_local5(R_T1, 8)
    a.br("wb_retire")
    a.label("md_mul_hi")
    a.ld32_local5(R_T1, 9)
    a.br("wb_retire")

    # MULHSU (2) / MULHU (3): unsigned 32x32->64 via IMULUS + sign correction in latency slots
    a.label("md_mul_u")
    a.imulus(30, 30, 31)
    a.srai(R_TMP, R_RS1, 31)          # slot +1: sign mask of rs1
    a.and_(R_TMP, R_TMP, R_RS2)       # slot +2: (rs1 < 0) ? rs2 : 0
    a.nop()                           # slot +3
    a.cmpi(R_T0, 2)                   # slot +4: MULHSU (2) vs MULHU (3)
    a.fist_local5(8, 30)              # slot +5 (exact dist=5!)
    a.ld32_local5(R_T1, 9)
    a.br_cc(CC_NE, "wb_retire")       # MULHU done!
    a.sub(R_T1, R_T1, R_TMP)          # MULHSU: hi32 - ((rs1 >>s 31) & rs2)
    a.br("wb_retire")

    # --- DIV / DIVU / REM / REMU (funct3 = 4, 5, 6, 7) ---
    a.label("md_divrem")
    a.mov(R_T2, R_T0)
    a.mov(R_T0, R_RS1)
    a.mov(R_T1, R_RS2)
    a.cmpi(R_T2, 4)
    a.br_cc(CC_NE, "md_not_div")
    a.call("hw_div")
    a.mov(R_T1, R_T0)
    a.br("wb_retire")
    a.label("md_not_div")
    a.cmpi(R_T2, 5)
    a.br_cc(CC_NE, "md_not_divu")
    a.call("hw_divu")
    a.mov(R_T1, R_T0)
    a.br("wb_retire")
    a.label("md_not_divu")
    a.cmpi(R_T2, 6)
    a.br_cc(CC_NE, "md_remu")
    a.call("hw_rem")
    a.mov(R_T1, R_T0)
    a.br("wb_retire")
    a.label("md_remu")
    a.call("hw_remu")
    a.mov(R_T1, R_T0)
    a.br("wb_retire")


def _emit_fp(a: RV32Asm) -> None:
    """RV32F/D execution handlers:
      - `exec_fload` / `exec_fstore` (fld/fsd/flw/fsw, shared with C.FLD/C.FSD/C.FLW/C.FSW)
      - `exec_op_fp` (opcode 0x53: feq.d, flt.d, fle.d, fdiv.d, fsgnj*.s/d, fmv.x.w, fmv.w.x)
    """
    # --- Floating-point loads: R_RS1=base, R_IMM=offset, R_RD=f_rd, R_T0=width (4 or 8) ---
    a.label("exec_fload")
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.add(R_T2, R_RS1, R_IMM)          # va
    a.cmpi(R_T0, 8)
    a.br_cc(CC_NE, "flw_exec")
    # FLD: require 8-byte alignment
    a.testi(R_T2, 7)
    a.br_cc(CC_E, "fld_aligned")
    a.addi(R_T0, 63, CAUSE_LOAD_MISALIGNED)
    a.mov(R_T1, R_T2)
    a.br("take_trap_entry")
    a.label("fld_aligned")
    a.mov(R_A0, R_T2)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.mov(R_T3, R_M1)                  # lo
    a.addi(R_A0, R_T2, 4)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")                 # hi in R_M1
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)
    a.st_freg(R_RD, R_T3, R_M1)
    a.br("retire")

    a.label("flw_exec")
    a.mov(R_A0, R_T2)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.movl(R_T3, MASK32)               # NaN-box high 32 bits
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)
    a.st_freg(R_RD, R_M1, R_T3)
    a.br("retire")

    # --- Floating-point stores: R_RS1=base, R_IMM=offset, R_RS2=f_rs2_idx, R_T0=width (4 or 8) ---
    a.label("exec_fstore")
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.add(R_T2, R_RS1, R_IMM)
    a.ld_freg(R_T3, R_T4, R_RS2)       # lo=R_T3, hi=R_T4
    a.cmpi(R_T0, 8)
    a.br_cc(CC_NE, "fsw_exec")
    a.testi(R_T2, 7)
    a.br_cc(CC_E, "fsd_aligned")
    a.addi(R_T0, 63, CAUSE_STORE_MISALIGNED)
    a.mov(R_T1, R_T2)
    a.br("take_trap_entry")
    a.label("fsd_aligned")
    a.mov(R_A0, R_T2)
    a.addi(R_A1, 63, 4)
    a.mov(R_A2, R_T3)
    a.call("mem_store")
    a.addi(R_A0, R_T2, 4)
    a.addi(R_A1, 63, 4)
    a.mov(R_A2, R_T4)
    a.call("mem_store")
    a.br("retire")

    a.label("fsw_exec")
    a.mov(R_A0, R_T2)
    a.addi(R_A1, 63, 4)
    a.mov(R_A2, R_T3)
    a.call("mem_store")
    a.br("retire")

    # --- OP-FP (opcode 0x53) + FMA (0x43/0x47/0x4B/0x4F): complete IEEE-754 RV32F/D ---
    from rv32_fp_soft import emit_rv32_fp_ops
    emit_rv32_fp_ops(a)


def _emit_csr(
    a: RV32Asm,
    *,
    enable_jit: bool = False,
    enable_hw_tlb: bool = False,
    hw_tsc_time: bool = False,
) -> None:
    """CSR execution handler `exec_csr`:
    Inputs: R_INSN (full 32-bit SYSTEM CSR insn), R_T0 = funct3 (1,2,3,5,6,7), R_RD
    """
    a.label("exec_csr")
    a.shri(R_T1, R_INSN, 20)           # csr addr (0..0xFFF)
    a.shri(R_T2, R_INSN, 15)
    a.andi(R_T2, R_T2, 31)             # rs1 / uimm
    # Privilege check: R_PRIV < ((csr >> 8) & 3) -> illegal
    a.shri(R_TMP, R_T1, 8)
    a.andi(R_TMP, R_TMP, 3)
    a.cmp(R_PRIV, R_TMP)
    a.br_cc(CC_B, "illegal_insn")

    # Determine write operand R_T3 and is_write flag R_T4
    a.cmpi(R_T0, 5)
    a.br_cc(CC_AE, "csr_imm_src")
    a.ld_xreg(R_T3, R_T2)
    a.br("csr_chk_wr")
    a.label("csr_imm_src")
    a.mov(R_T3, R_T2)

    a.label("csr_chk_wr")
    # is_write = (f3 in {1,5}) || (rs1/uimm != 0)
    a.andi(R_TMP, R_T0, 3)             # 1=RW, 2=RS, 3=RC
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "csr_will_write")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "csr_will_write")
    a.mov(R_T4, 63)
    a.br("csr_do_read")
    a.label("csr_will_write")
    # Read-only CSR check: (csr >> 10) & 3 == 3 -> illegal
    a.shri(R_TMP, R_T1, 10)
    a.cmpi(R_TMP, 3)
    a.br_cc(CC_E, "illegal_insn")
    a.addi(R_T4, 63, 1)

    # Read CSR into R_T5
    a.label("csr_do_read")
    # Hot CSRs first: sstatus (0x100), time (0xC01), timeh (0xC81), sscratch (0x140), satp (0x180)
    a.cmpl(R_T1, 0x100)
    a.br_cc(CC_NE, "csrr_time")
    a.andl(R_T5, R_SSTATUS, SSTATUS_MASK)
    a.andl(R_TMP, R_T5, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "csr_read_done")
    a.orl(R_T5, R_T5, SSTATUS_SD)
    a.br("csr_read_done")

    a.label("csrr_time")
    a.cmpl(R_T1, 0xC01)
    a.br_cc(CC_NE, "csrr_timeh")
    if hw_tsc_time:
        a.emit_rd_hw_time(R_T5, R_M1, R_M2)
    else:
        a.mov(R_T5, R_TIME_LO)
    a.br("csr_read_done")

    a.label("csrr_timeh")
    a.cmpl(R_T1, 0xC81)
    a.br_cc(CC_NE, "csrr_cyc")
    if hw_tsc_time:
        a.emit_rd_hw_time(R_M0, R_T5, R_M2)
    else:
        a.mov(R_T5, R_TIME_HI)
    a.br("csr_read_done")

    a.label("csrr_cyc")
    a.cmpl(R_T1, 0xC00)
    a.br_cc(CC_E, "csrr_ret_tlo")
    a.cmpl(R_T1, 0xC02)
    a.br_cc(CC_NE, "csrr_cych")
    a.label("csrr_ret_tlo")
    a.mov(R_T5, R_TIME_LO)
    a.br("csr_read_done")

    a.label("csrr_cych")
    a.cmpl(R_T1, 0xC80)
    a.br_cc(CC_E, "csrr_ret_thi")
    a.cmpl(R_T1, 0xC82)
    a.br_cc(CC_NE, "csrr_satp")
    a.label("csrr_ret_thi")
    a.mov(R_T5, R_TIME_HI)
    a.br("csr_read_done")

    a.label("csrr_satp")
    a.cmpl(R_T1, 0x180)
    a.br_cc(CC_NE, "csrr_tbl")
    a.mov(R_T5, R_SATP)
    a.br("csr_read_done")

    a.label("csrr_tbl")
    for csr_num, off in (
        (0x140, OFF_SSCRATCH), (0x141, OFF_SEPC), (0x142, OFF_SCAUSE),
        (0x143, OFF_STVAL), (0x104, OFF_SIE), (0x105, OFF_STVEC),
        (0x144, OFF_SIP), (0x106, OFF_SCOUNTEREN), (0x10A, OFF_SENVCFG),
    ):
        nxt = a.uid("cr")
        a.cmpl(R_T1, csr_num)
        a.br_cc(CC_NE, nxt)
        a.ld_state(R_T5, off)
        a.br("csr_read_done")
        a.label(nxt)

    # FP CSRs: fflags (0x001), frm (0x002), fcsr (0x003) — trap illegal if sstatus.FS == 0 (Off)
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "csrr_fflags")
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.ld_state(R_T5, OFF_FCSR)
    a.andl(R_T5, R_T5, 0xFF)
    a.br("csr_read_done")
    a.label("csrr_fflags")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "csrr_frm")
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.ld_state(R_T5, OFF_FCSR)
    a.andi(R_T5, R_T5, 0x1F)
    a.br("csr_read_done")
    a.label("csrr_frm")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "illegal_insn")
    a.testl(R_SSTATUS, SSTATUS_FS)
    a.br_cc(CC_E, "illegal_insn")
    a.ld_state(R_T5, OFF_FCSR)
    a.shri(R_T5, R_T5, 5)
    a.andi(R_T5, R_T5, 7)

    a.label("csr_read_done")
    # If not writing, just write old value R_T5 -> R_RD and retire
    a.cmpi(R_T4, 0)
    a.br_cc(CC_E, "csr_finish")

    # Compute new value R_T6 from (R_T5=old, R_T3=src, R_T0&3 = 1:RW, 2:RS, 3:RC)
    a.andi(R_TMP, R_T0, 3)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_NE, "csrw_rs_rc")
    a.mov(R_T6, R_T3)
    a.br("csr_do_write")
    a.label("csrw_rs_rc")
    a.cmpi(R_TMP, 2)
    a.br_cc(CC_NE, "csrw_rc")
    a.or_(R_T6, R_T5, R_T3)
    a.br("csr_do_write")
    a.label("csrw_rc")
    a.andn(R_T6, R_T5, R_T3)

    a.label("csr_do_write")
    a.cmpl(R_T1, 0x100)
    a.br_cc(CC_NE, "csrw_satp")
    if enable_hw_tlb:
        a.andl(R_M0, R_T6, SSTATUS_MASK)
        a.andn(R_TMP, R_SSTATUS, R_M0)        # bits cleared (old & ~new)
        a.mov(R_SSTATUS, R_M0)
        skip_sstat_hwf = a.uid("sstat_hwf_skip")
        a.testl(R_TMP, SSTATUS_SUM | SSTATUS_MXR)
        a.br_cc(CC_E, skip_sstat_hwf)
        a.call("hw_tlb_flush")
        a.label(skip_sstat_hwf)
    else:
        a.andl(R_SSTATUS, R_T6, SSTATUS_MASK)
    a.st_xreg(R_RD, R_T5)
    a.add(R_PC, R_PC, R_ILEN)
    a.br("retire_and_check_irq")

    a.label("csrw_satp")
    a.cmpl(R_T1, 0x180)
    a.br_cc(CC_NE, "csrw_sip")
    a.cmp(R_SATP, R_T6)
    a.br_cc(CC_E, "csr_finish")
    a.mov(R_SATP, R_T6)
    # Preserve JIT code cache across satp/ASID switches (TBs check full 32-bit tag_satp).
    a.call("tlb_flush_sw")
    a.br("csr_finish")

    a.label("csrw_sip")
    a.cmpl(R_T1, 0x144)
    a.br_cc(CC_NE, "csrw_tbl")
    # Only SSIP writable
    a.ld_state(R_TMP, OFF_SIP)
    a.andl(R_TMP, R_TMP, (~IRQ_SSIP) & MASK32)
    a.andi(R_T6, R_T6, IRQ_SSIP)
    a.or_(R_TMP, R_TMP, R_T6)
    a.st_state(OFF_SIP, R_TMP)
    a.st_xreg(R_RD, R_T5)
    a.add(R_PC, R_PC, R_ILEN)
    a.br("retire_and_check_irq")

    a.label("csrw_tbl")
    for csr_num, off, recheck in (
        (0x140, OFF_SSCRATCH, False), (0x141, OFF_SEPC, False), (0x142, OFF_SCAUSE, False),
        (0x143, OFF_STVAL, False), (0x104, OFF_SIE, True), (0x105, OFF_STVEC, False),
        (0x106, OFF_SCOUNTEREN, False), (0x10A, OFF_SENVCFG, False),
    ):
        nxt = a.uid("cw")
        a.cmpl(R_T1, csr_num)
        a.br_cc(CC_NE, nxt)
        a.st_state(off, R_T6)
        if recheck:
            a.st_xreg(R_RD, R_T5)
            a.add(R_PC, R_PC, R_ILEN)
            a.br("retire_and_check_irq")
        else:
            a.br("csr_finish")
        a.label(nxt)

    # FP CSRs write (mark sstatus.FS = Dirty per RISC-V spec for Linux lazy FPU context switch!)
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "csrw_fflags")
    a.andl(R_T6, R_T6, 0xFF)
    a.st_state(OFF_FCSR, R_T6)
    if enable_jit:
        # Invalidate JIT blocks compiled for RM_DYN whenever frm (bits 7:5) changes
        a.xor(R_TMP, R_T5, R_T6)
        a.testl(R_TMP, 0xE0)
        a.br_cc(CC_E, "csr_finish")
        a.ld_state(R_TMP, 0x25C)
        a.addi(R_TMP, R_TMP, 1)
        a.st_state(0x25C, R_TMP)
        a.call("jit_flush")
    a.br("csr_finish")
    a.label("csrw_fflags")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "csrw_frm")
    a.ld_state(R_TMP, OFF_FCSR)
    a.andl(R_TMP, R_TMP, 0xE0)
    a.andi(R_T6, R_T6, 0x1F)
    a.or_(R_TMP, R_TMP, R_T6)
    a.st_state(OFF_FCSR, R_TMP)
    a.orl(R_SSTATUS, R_SSTATUS, SSTATUS_FS)
    a.br("csr_finish")
    a.label("csrw_frm")
    a.ld_state(R_TMP, OFF_FCSR)
    a.andi(R_TMP, R_TMP, 0x1F)
    a.andi(R_T6, R_T6, 7)
    a.shli(R_M1, R_T6, 5)
    a.or_(R_TMP, R_TMP, R_M1)
    a.st_state(OFF_FCSR, R_TMP)
    if enable_jit:
        a.cmp(R_T5, R_T6)
        a.br_cc(CC_E, "csr_finish")
        a.ld_state(R_TMP, 0x25C)
        a.addi(R_TMP, R_TMP, 1)
        a.st_state(0x25C, R_TMP)
        a.call("jit_flush")

    a.label("csr_finish")
    a.mov(R_T1, R_T5)
    a.br("wb_retire")


def _emit_compressed(a: RV32Asm) -> None:
    """Full RV32C 16-bit compressed decoder & executor (`exec_compressed`).
    Inputs: R_INSN = 16-bit halfword, R_ILEN = 2.
    """
    a.label("exec_compressed")
    a.andi(R_T0, R_INSN, 3)            # quad (0, 1, 2)
    a.shri(R_T1, R_INSN, 13)           # funct3 (0..7)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "c_quad12")

    # --- Quadrant 0 ---
    # rd' = 8 + ((hw >> 2) & 7), rs1' = 8 + ((hw >> 7) & 7)
    a.shri(R_RD, R_INSN, 2)
    a.andi(R_RD, R_RD, 7)
    a.addi(R_RD, R_RD, 8)
    a.shri(R_T2, R_INSN, 7)
    a.andi(R_T2, R_T2, 7)
    a.addi(R_T2, R_T2, 8)              # rs1' idx

    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "c0_not_0")
    # C.ADDI4SPN: nzuimm = [5:4]@[12:11] | [9:6]@[10:7] | [2]@[6] | [3]@[5]
    a.shri(R_IMM, R_INSN, 7)
    a.andl(R_IMM, R_IMM, 0x30)         # bits 5:4
    a.shri(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x3C0)        # bits 9:6
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 4)
    a.andi(R_TMP, R_TMP, 4)            # bit 2
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 8)            # bit 3
    a.or_(R_IMM, R_IMM, R_TMP)
    a.cmpi(R_IMM, 0)
    a.br_cc(CC_E, "illegal_insn")
    a.ld_xreg_imm(R_RS1, 2)
    a.add(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")

    a.label("c0_not_0")
    # Helper: uimm_w = [5:3]@[12:10] | [2]@[6] | [6]@[5]
    # Helper: uimm_d = [5:3]@[12:10] | [7:6]@[6:5]
    a.ld_xreg(R_RS1, R_T2)
    a.cmpi(R_T1, 2)
    a.br_cc(CC_E, "c0_lw_sw")
    a.cmpi(R_T1, 6)
    a.br_cc(CC_E, "c0_lw_sw")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "c0_lw_sw")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "c0_lw_sw")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_E, "c0_fld_fsd")
    a.cmpi(R_T1, 5)
    a.br_cc(CC_NE, "illegal_insn")

    a.label("c0_fld_fsd")
    a.shri(R_IMM, R_INSN, 7)
    a.andi(R_IMM, R_IMM, 0x38)         # bits 5:3
    a.shli(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)         # bits 7:6
    a.or_(R_IMM, R_IMM, R_TMP)
    a.addi(R_T0, 63, 8)
    a.cmpi(R_T1, 1)
    a.br_cc(CC_E, "exec_fload")
    a.mov(R_RS2, R_RD)
    a.br("exec_fstore")

    a.label("c0_lw_sw")
    a.shri(R_IMM, R_INSN, 7)
    a.andi(R_IMM, R_IMM, 0x38)         # bits 5:3
    a.shri(R_TMP, R_INSN, 4)
    a.andi(R_TMP, R_TMP, 4)            # bit 2
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x40)         # bit 6
    a.or_(R_IMM, R_IMM, R_TMP)
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "c0_not_lw")
    a.add(R_A0, R_RS1, R_IMM)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.mov(R_T1, R_M1)
    a.br("wb_retire")
    a.label("c0_not_lw")
    a.cmpi(R_T1, 6)
    a.br_cc(CC_NE, "c0_flw_fsw")
    a.ld_xreg(R_A2, R_RD)
    a.add(R_A0, R_RS1, R_IMM)
    a.addi(R_A1, 63, 4)
    a.call("mem_store")
    a.br("retire")
    a.label("c0_flw_fsw")
    a.addi(R_T0, 63, 4)
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "exec_fload")
    a.mov(R_RS2, R_RD)
    a.br("exec_fstore")

    # --- Quadrant 1 & 2 ---
    a.label("c_quad12")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "c_quad2")

    # Quadrant 1
    a.shri(R_RD, R_INSN, 7)
    a.andi(R_RD, R_RD, 31)
    # ci_imm = sext(((hw>>12)&1)<<5 | ((hw>>2)&31), 6)
    a.shri(R_IMM, R_INSN, 2)
    a.andi(R_IMM, R_IMM, 31)
    a.shri(R_TMP, R_INSN, 7)
    a.andi(R_TMP, R_TMP, 32)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_IMM, R_IMM, 26)
    a.srai(R_IMM, R_IMM, 26)

    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "c1_not_0")
    # C.ADDI
    a.ld_xreg(R_RS1, R_RD)
    a.add(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")

    a.label("c1_not_0")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "c1_not_2")
    # C.LI
    a.mov(R_T1, R_IMM)
    a.br("wb_retire")

    a.label("c1_not_2")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "c1_not_3")
    # C.ADDI16SP (rd==2) or C.LUI
    a.cmpi(R_RD, 2)
    a.br_cc(CC_NE, "c1_lui")
    # nzimm = sext([9]@[12] | [4]@[6] | [6]@[5] | [8:7]@[4:3] | [5]@[2], 10)
    a.shri(R_IMM, R_INSN, 3)
    a.andl(R_IMM, R_IMM, 0x200)        # bit 9
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x10)         # bit 4
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 1)
    a.andi(R_TMP, R_TMP, 0x40)         # bit 6
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 4)
    a.andl(R_TMP, R_TMP, 0x180)        # bits 8:7
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 3)
    a.andi(R_TMP, R_TMP, 0x20)         # bit 5
    a.or_(R_IMM, R_IMM, R_TMP)
    a.cmpi(R_IMM, 0)
    a.br_cc(CC_E, "illegal_insn")
    a.shli(R_IMM, R_IMM, 22)
    a.srai(R_IMM, R_IMM, 22)
    a.ld_xreg_imm(R_RS1, 2)
    a.add(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")

    a.label("c1_lui")
    a.cmpi(R_IMM, 0)
    a.br_cc(CC_E, "illegal_insn")
    a.shli(R_T1, R_IMM, 12)
    a.br("wb_retire")

    a.label("c1_not_3")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_E, "c1_jal_j")
    a.cmpi(R_T1, 5)
    a.br_cc(CC_NE, "c1_not_j")
    a.label("c1_jal_j")
    # C.JAL (f3=1, rd=1) / C.J (f3=5, rd=0)
    # cj = [11]@[12] | [4]@[11] | [9:8]@[10:9] | [10]@[8] | [6]@[7] | [7]@[6] | [3:1]@[5:3] | [5]@[2]
    a.shri(R_IMM, R_INSN, 1)
    a.andl(R_IMM, R_IMM, 0x800)        # bit 11
    a.shri(R_TMP, R_INSN, 7)
    a.andi(R_TMP, R_TMP, 0x10)         # bit 4
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x300)        # bits 9:8
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 2)
    a.andl(R_TMP, R_TMP, 0x400)        # bit 10
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 1)
    a.andi(R_TMP, R_TMP, 0x40)         # bit 6
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x80)         # bit 7
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x0E)         # bits 3:1
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 3)
    a.andi(R_TMP, R_TMP, 0x20)         # bit 5
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_IMM, R_IMM, 20)
    a.srai(R_IMM, R_IMM, 20)
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "c1_j_only")
    a.addi(R_TMP, R_PC, 2)
    a.st_xreg_imm(1, R_TMP)
    a.label("c1_j_only")
    a.add(R_PC, R_PC, R_IMM)
    a.br("retire_taken")

    a.label("c1_not_j")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "c1_branch")
    # f3 == 4: C.SRLI, C.SRAI, C.ANDI, C.SUB, C.XOR, C.OR, C.AND
    a.andi(R_RD, R_RD, 7)
    a.addi(R_RD, R_RD, 8)              # rd'
    a.ld_xreg(R_RS1, R_RD)
    a.shri(R_T2, R_INSN, 10)
    a.andi(R_T2, R_T2, 3)              # sub
    a.cmpi(R_T2, 2)
    a.br_cc(CC_NE, "c1_4_not_andi")
    a.and_(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("c1_4_not_andi")
    a.testl(R_INSN, 0x1000)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "c1_4_not_srli")
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 31)
    a.srl(R_T1, R_RS1, R_TMP)
    a.br("wb_retire")
    a.label("c1_4_not_srli")
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "c1_4_alu")
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 31)
    a.sra(R_T1, R_RS1, R_TMP)
    a.br("wb_retire")
    a.label("c1_4_alu")
    a.shri(R_T3, R_INSN, 2)
    a.andi(R_T3, R_T3, 7)
    a.addi(R_T3, R_T3, 8)
    a.ld_xreg(R_RS2, R_T3)
    a.shri(R_T4, R_INSN, 5)
    a.andi(R_T4, R_T4, 3)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_NE, "c1_4_xor")
    a.sub(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("c1_4_xor")
    a.cmpi(R_T4, 1)
    a.br_cc(CC_NE, "c1_4_or")
    a.xor(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("c1_4_or")
    a.cmpi(R_T4, 2)
    a.br_cc(CC_NE, "c1_4_and")
    a.or_(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("c1_4_and")
    a.and_(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")

    a.label("c1_branch")
    # f3 == 6 (C.BEQZ) or 7 (C.BNEZ)
    a.andi(R_RD, R_RD, 7)
    a.addi(R_RD, R_RD, 8)
    a.ld_xreg(R_RS1, R_RD)
    a.cmpi(R_T1, 6)
    a.br_cc(CC_NE, "c1_bnez")
    a.cmpi(R_RS1, 0)
    a.br_cc(CC_NE, "retire")
    a.br("c1_br_take")
    a.label("c1_bnez")
    a.cmpi(R_RS1, 0)
    a.br_cc(CC_E, "retire")
    a.label("c1_br_take")
    # cb = sext([8]@[12] | [4:3]@[11:10] | [7:6]@[6:5] | [2:1]@[4:3] | [5]@[2], 9)
    a.shri(R_IMM, R_INSN, 4)
    a.andl(R_IMM, R_IMM, 0x100)        # bit 8
    a.shri(R_TMP, R_INSN, 7)
    a.andi(R_TMP, R_TMP, 0x18)         # bits 4:3
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)         # bits 7:6
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x06)         # bits 2:1
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 3)
    a.andi(R_TMP, R_TMP, 0x20)         # bit 5
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_IMM, R_IMM, 23)
    a.srai(R_IMM, R_IMM, 23)
    a.add(R_PC, R_PC, R_IMM)
    a.br("retire_taken")

    # --- Quadrant 2 ---
    a.label("c_quad2")
    a.shri(R_RD, R_INSN, 7)
    a.andi(R_RD, R_RD, 31)
    a.shri(R_T2, R_INSN, 2)
    a.andi(R_T2, R_T2, 31)             # rs2 idx

    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "c2_not_0")
    # C.SLLI
    a.testl(R_INSN, 0x1000)
    a.br_cc(CC_NE, "illegal_insn")
    a.ld_xreg(R_RS1, R_RD)
    a.sll(R_T1, R_RS1, R_T2)
    a.br("wb_retire")

    a.label("c2_not_0")
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "c2_mem")
    # f3 == 4: C.JR, C.MV, C.EBREAK, C.JALR, C.ADD
    a.testl(R_INSN, 0x1000)
    a.br_cc(CC_NE, "c2_4_hi")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "c2_mv")
    # C.JR rs1
    a.cmpi(R_RD, 0)
    a.br_cc(CC_E, "illegal_insn")
    a.ld_xreg(R_PC, R_RD)
    a.andl(R_PC, R_PC, 0xFFFFFFFE)
    a.br("retire_taken")
    a.label("c2_mv")
    a.ld_xreg(R_T1, R_T2)
    a.br("wb_retire")

    a.label("c2_4_hi")
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "c2_add")
    a.cmpi(R_RD, 0)
    a.br_cc(CC_NE, "c2_jalr")
    # C.EBREAK
    a.addi(R_T0, 63, CAUSE_BREAKPOINT)
    a.mov(R_T1, R_PC)
    a.br("take_trap_entry")
    a.label("c2_jalr")
    a.ld_xreg(R_T3, R_RD)
    a.addi(R_T4, R_PC, 2)
    a.st_xreg_imm(1, R_T4)
    a.andl(R_PC, R_T3, 0xFFFFFFFE)
    a.br("retire_taken")
    a.label("c2_add")
    a.ld_xreg(R_RS1, R_RD)
    a.ld_xreg(R_RS2, R_T2)
    a.add(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")

    a.label("c2_mem")
    a.ld_xreg_imm(R_RS1, 2)            # sp
    a.cmpi(R_T1, 2)
    a.br_cc(CC_E, "c2_lwsp_flwsp")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_E, "c2_lwsp_flwsp")
    a.cmpi(R_T1, 1)
    a.br_cc(CC_E, "c2_fldsp")
    a.cmpi(R_T1, 6)
    a.br_cc(CC_E, "c2_swsp_fswsp")
    a.cmpi(R_T1, 7)
    a.br_cc(CC_E, "c2_swsp_fswsp")
    a.cmpi(R_T1, 5)
    a.br_cc(CC_NE, "illegal_insn")

    # C.FSDSP: uimm = [5:3]@[12:10] | [8:6]@[9:7]
    a.shri(R_IMM, R_INSN, 7)
    a.andi(R_IMM, R_IMM, 0x38)
    a.shri(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x1C0)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.mov(R_RS2, R_T2)
    a.addi(R_T0, 63, 8)
    a.br("exec_fstore")

    a.label("c2_fldsp")
    # uimm = [5]@[12] | [4:3]@[6:5] | [8:6]@[4:2]
    a.shri(R_IMM, R_INSN, 7)
    a.andi(R_IMM, R_IMM, 0x20)
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x18)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 4)
    a.andl(R_TMP, R_TMP, 0x1C0)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.addi(R_T0, 63, 8)
    a.br("exec_fload")

    a.label("c2_lwsp_flwsp")
    # uimm = [5]@[12] | [4:2]@[6:4] | [7:6]@[3:2]
    a.shri(R_IMM, R_INSN, 7)
    a.andi(R_IMM, R_IMM, 0x20)
    a.shri(R_TMP, R_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x1C)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_TMP, R_INSN, 4)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.cmpi(R_T1, 2)
    a.br_cc(CC_NE, "c2_flwsp")
    a.cmpi(R_RD, 0)
    a.br_cc(CC_E, "illegal_insn")
    a.add(R_A0, R_RS1, R_IMM)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.mov(R_T1, R_M1)
    a.br("wb_retire")
    a.label("c2_flwsp")
    a.addi(R_T0, 63, 4)
    a.br("exec_fload")

    a.label("c2_swsp_fswsp")
    # uimm = [5:2]@[12:9] | [7:6]@[8:7]
    a.shri(R_IMM, R_INSN, 7)
    a.andi(R_IMM, R_IMM, 0x3C)
    a.shri(R_TMP, R_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(R_IMM, R_IMM, R_TMP)
    a.cmpi(R_T1, 6)
    a.br_cc(CC_NE, "c2_fswsp")
    a.ld_xreg(R_A2, R_T2)
    a.add(R_A0, R_RS1, R_IMM)
    a.addi(R_A1, 63, 4)
    a.call("mem_store")
    a.br("retire")
    a.label("c2_fswsp")
    a.mov(R_RS2, R_T2)
    a.addi(R_T0, 63, 4)
    a.br("exec_fstore")


def _emit_main_loop(
    a: RV32Asm,
    *,
    vga_sel: int = 25,
    debug_vga: bool = False,
    wfi_fast_forward: bool = True,
    enable_jit: bool = False,
    enable_hw_tlb: bool = False,
    enable_hw_probe: bool = False,
    ram_guest_base: int = RV_GUEST_BASE,
    ram_size: int = RV_RAM_SIZE,
    s4_deadline_s: int | None = None,
) -> None:
    """Entry initialization, instruction fetch, 32-bit decode/execute, and retire loop."""
    ram_off = (RV_RAM_BASE - ram_guest_base) & MASK32
    # =========================================================================
    # Stage-2 Entry Point (offset 0):
    #   r40 = arg0 = RV32 entry PC
    #   r41 = arg1 = RV32 FDT physical address
    # =========================================================================
    a.label("stage2_entry")
    a.mov(R_PC, 40)                    # RV32 PC = arg0
    a.mov(R_T8, 41)                    # save FDT pa in R_T8 temporarily
    if debug_vga:
        a.vga_mark(0, "0", vga_sel=vga_sel)
    a.movl(R_SP, STAGE2_STACK_TOP)
    a.movl(R_STATE, STAGE2_STATE_BASE)
    a.movl(R_ITLB, STAGE2_ITLB_BASE)
    a.movl(R_DTLB_R, STAGE2_DTLB_R_BASE)
    a.movl(R_DTLB_W, STAGE2_DTLB_W_BASE)
    a.movl(R_RAM_OFF, ram_off)
    a.movl(R_RAM_SIZE, ram_size)

    # Zero RV32 state struct (0x00440000 .. +0x2C0) plus PS/2 FIFO & PCI poll counters at +0xC00
    a.mov(R_T0, R_STATE)
    a.addl(R_T1, R_STATE, 0x2C0)
    a.label("init_zero_state")
    a.st32_cms(R_T0, 63, commit=True)
    a.addi(R_T0, R_T0, 4)
    a.cmp(R_T0, R_T1)
    a.br_cc(CC_B, "init_zero_state")
    a.st_state(OFF_PS2_HEAD, 63, commit=True)
    a.st_state(OFF_PS2_TAIL, 63, commit=True)
    a.st_state(OFF_PS2_POLL, 63, commit=True)
    a.st_state(OFF_PCI_POLL, 63, commit=True)
    a.st_state(OFF_PLIC_PRIO_I8042, 63, commit=True)
    if s4_deadline_s is not None:
        emit_s4_init(a, s4_deadline_s)
    # Initialize TM5800 hardware FPU control word (0x027F = 53-bit double, RNE, all exceptions masked)
    a.mov(R_FP_DIRTY, 63)
    a.movl(R_TMP, 0x027F)
    a.st_state(OFF_HW_FPCR, R_TMP, commit=True)
    a.addl(R_TMP2, R_STATE, OFF_HW_FPCR)
    a.fldcr_cms(R_TMP2, commit=True)
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_FP_SYNC, R_TMP, commit=True)
    if debug_vga:
        a.vga_mark(1, "1", vga_sel=vga_sel)

    # Flush all 3 TLBs
    a.call("tlb_flush")
    if debug_vga:
        a.vga_mark(2, "2", vga_sel=vga_sel)

    # Initialize architectural state: priv=S(1), satp=0, sstatus=FS, a0=0, a1=dtb_pa
    a.addi(R_PRIV, 63, 1)
    a.mov(R_SATP, 63)
    a.movl(R_SSTATUS, SSTATUS_FS)
    a.mov(R_TIME_LO, 63)
    a.mov(R_TIME_HI, 63)
    a.movl(R_STCMP_LO, MASK32)
    a.movl(R_STCMP_HI, MASK32)
    a.movl(R_RESV, MASK32)
    a.st_state(OFF_PCI_SIZING_ADDR, R_RESV, commit=True)
    a.addi(R_IRQ_CNT, 63, 64)
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_UART_DLL, R_TMP, commit=True)
    a.st_xreg_imm(11, R_T8)            # a1 = FDT physical address

    # =========================================================================
    # Main Fetch-Decode-Execute Loop
    # =========================================================================
    if enable_jit:
        a.call("jit_init")
        if enable_hw_probe:
            a.call("vaio_run_hw_probe")
    a.label("main_loop")
    if enable_jit:
        a.br("jit_main_entry")
    else:
        # Single commit per retired RV32 instruction keeps s->pending small and avoids commit-snap spam
        a.addi(R_IRQ_CNT, R_IRQ_CNT, -1, commit=True)
        a.cmpi(R_IRQ_CNT, 0)
        a.br_cc(CC_LE, "check_irqs")

    a.label("main_loop_after_irq")
    if enable_jit:
        a.br("jit_main_entry")
        a.label("interp_main_step")
    # Alignment check: PC & 1 != 0 -> CAUSE_INSN_MISALIGNED
    a.testi(R_PC, 1)
    a.br_cc(CC_E, "fetch_aligned")
    a.addi(R_T0, 63, CAUSE_INSN_MISALIGNED)
    a.mov(R_T1, R_PC)
    a.br("take_trap_entry")

    a.label("fetch_aligned")
    # Real TM5800 silicon requires 4-byte alignment for ld32_phys (k=3)!
    # Route all 2-byte-aligned PCs ((PC & 2) != 0, including 0xFFE page straddles)
    # through fetch_straddle which uses naturally-aligned ld16_phys loads.
    a.testi(R_PC, 2)
    a.br_cc(CC_NE, "fetch_straddle")
    a.andl(R_T0, R_PC, 0xFFF)

    # Non-straddling fetch (99.95% of instructions): translate PC once, load 32 bits!
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "fetch_sv32")
    # Bare mode
    a.addl(R_TMP, R_PC, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "fetch_access_fault")
    a.sub(R_T1, R_PC, R_RAM_OFF)
    a.ld32_phys(R_INSN, R_T1)
    a.br("fetch_have_word")

    a.label("fetch_sv32")
    # ITLB tag = (PC & ~0xFFF) | 1 | (PRIV << 1)
    a.andl(R_M2, R_PC, 0xFFFFF000)
    a.shli(R_TMP, R_PRIV, 1)
    a.ori(R_TMP, R_TMP, 1)
    a.or_(R_M2, R_M2, R_TMP)
    a.shri(R_TMP, R_PC, 12)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.shladd(R_TMP2, R_TMP, R_ITLB, 3)
    a.ld32_cms(R_M3, R_TMP2)
    a.cmp(R_M3, R_M2)
    a.br_cc(CC_NE, "fetch_itlb_miss")
    a.addi(R_TMP2, R_TMP2, 4)
    a.ld32_cms(R_T1, R_TMP2)
    a.or_(R_T1, R_T1, R_T0)            # R_T0 already == PC & 0xFFF!
    a.ld32_phys(R_INSN, R_T1)
    a.br("fetch_have_word")

    a.label("fetch_itlb_miss")
    a.mov(R_A0, R_PC)
    a.mov(R_A1, 63)                    # access = INSN
    a.mov(R_A2, R_M2)
    a.mov(R_A3, R_ITLB)
    a.call("sv32_walk")
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "fetch_walk_err")
    a.ld32_phys(R_INSN, R_M1)
    a.br("fetch_have_word")

    a.label("fetch_walk_err")
    a.cmpi(R_M0, 2)
    a.br_cc(CC_NE, "fetch_access_fault")
    a.mov(R_T0, R_M1)
    a.mov(R_T1, R_PC)
    a.br("take_trap_entry")

    a.label("fetch_access_fault")
    a.addi(R_T0, 63, CAUSE_INSN_ACCESS)
    a.mov(R_T1, R_PC)
    a.br("take_trap_entry")

    # Slow straddle fetch ((PC & 0xFFF) == 0xFFE): fetch lo16 at PC, then hi16 at PC+2 if needed
    a.label("fetch_straddle")
    a.mov(R_A0, R_PC)
    a.call("fetch16_va")
    a.mov(R_INSN, R_M1)
    a.andi(R_TMP, R_INSN, 3)
    a.cmpi(R_TMP, 3)
    a.br_cc(CC_NE, "fetch_is_16")
    a.addi(R_A0, R_PC, 2)
    a.call("fetch16_va")
    a.shli(R_M1, R_M1, 16)
    a.or_(R_INSN, R_INSN, R_M1)
    a.addi(R_ILEN, 63, 4)
    a.br("decode_32")

    # Helper subroutine `fetch16_va` (only used on 0xFFE straddles): R_A0=va -> R_M1=u16
    a.label("fetch16_va")
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "f16_sv32")
    a.addl(R_TMP, R_A0, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "f16_access")
    a.sub(R_M1, R_A0, R_RAM_OFF)
    a.ld16_phys(R_M1, R_M1)
    a.andl(R_M1, R_M1, 0xFFFF)
    a.ret()
    a.label("f16_sv32")
    a.push_lr(R_LR_SAVE)
    a.andl(R_A2, R_A0, 0xFFFFF000)
    a.shli(R_TMP, R_PRIV, 1)
    a.ori(R_TMP, R_TMP, 1)
    a.or_(R_A2, R_A2, R_TMP)
    a.mov(R_A1, 63)
    a.mov(R_A3, R_ITLB)
    a.call("sv32_walk")
    a.pop(R_LR_SAVE)
    a.mtlr(R_LR_SAVE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "f16_err")
    a.ld16_phys(R_M1, R_M1)
    a.andl(R_M1, R_M1, 0xFFFF)
    a.ret()
    a.label("f16_err")
    a.cmpi(R_M0, 2)
    a.br_cc(CC_NE, "f16_access")
    a.mov(R_T0, R_M1)
    a.mov(R_T1, R_A0)
    a.br("take_trap_entry")
    a.label("f16_access")
    a.addi(R_T0, 63, CAUSE_INSN_ACCESS)
    a.mov(R_T1, R_A0)
    a.br("take_trap_entry")

    # Have 32-bit word in R_INSN; check if compressed (low 2 bits != 3)
    a.label("fetch_have_word")
    if debug_vga:
        skip3 = a.uid("dbg3")
        a.cmpi(R_TIME_LO, 0)
        a.br_cc(CC_NE, skip3)
        a.vga_mark(3, "3", vga_sel=vga_sel)
        a.label(skip3)
    a.andi(R_TMP, R_INSN, 3)
    a.cmpi(R_TMP, 3)
    a.br_cc(CC_E, "fetch_is_32")
    a.andl(R_INSN, R_INSN, 0xFFFF)
    a.label("fetch_is_16")
    a.addi(R_ILEN, 63, 2)
    a.br("exec_compressed")

    a.label("fetch_is_32")
    a.addi(R_ILEN, 63, 4)

    # =========================================================================
    # 32-bit Instruction Decode & Dispatch
    # =========================================================================
    a.label("decode_32")
    a.andi(R_T0, R_INSN, 127)          # opcode (bits 6:0)
    a.shri(R_RD, R_INSN, 7)
    a.andi(R_RD, R_RD, 31)

    # Hot opcodes first: OP-IMM (0x13), LOAD (0x03), STORE (0x23), BRANCH (0x63), OP (0x33)
    a.cmpi(R_T0, 0x13)
    a.br_cc(CC_E, "op_imm")
    a.cmpi(R_T0, 0x03)
    a.br_cc(CC_E, "op_load")
    a.cmpi(R_T0, 0x23)
    a.br_cc(CC_E, "op_store")
    a.cmpi(R_T0, 0x63)
    a.br_cc(CC_E, "op_branch")
    a.cmpi(R_T0, 0x33)
    a.br_cc(CC_E, "op_reg")
    a.cmpi(R_T0, 0x37)
    a.br_cc(CC_E, "op_lui")
    a.cmpi(R_T0, 0x17)
    a.br_cc(CC_E, "op_auipc")
    a.cmpi(R_T0, 0x6F)
    a.br_cc(CC_E, "op_jal")
    a.cmpi(R_T0, 0x67)
    a.br_cc(CC_E, "op_jalr")
    a.cmpi(R_T0, 0x73)
    a.br_cc(CC_E, "op_system")
    a.cmpi(R_T0, 0x2F)
    a.br_cc(CC_E, "op_amo")
    a.cmpi(R_T0, 0x0F)
    a.br_cc(CC_E, "op_fence")
    a.cmpi(R_T0, 0x07)
    a.br_cc(CC_E, "op_fload32")
    a.cmpi(R_T0, 0x27)
    a.br_cc(CC_E, "op_fstore32")
    a.cmpi(R_T0, 0x53)
    a.br_cc(CC_E, "exec_op_fp")
    a.cmpi(R_T0, 0x43)
    a.br_cc(CC_E, "exec_op_fmadd")
    a.cmpi(R_T0, 0x47)
    a.br_cc(CC_E, "exec_op_fmadd")
    a.cmpi(R_T0, 0x4B)
    a.br_cc(CC_E, "exec_op_fmadd")
    a.cmpi(R_T0, 0x4F)
    a.br_cc(CC_E, "exec_op_fmadd")
    a.br("illegal_insn")

    # --- LUI (0x37) & AUIPC (0x17) ---
    a.label("op_lui")
    a.andl(R_T1, R_INSN, 0xFFFFF000)
    a.br("wb_retire")

    a.label("op_auipc")
    a.andl(R_T1, R_INSN, 0xFFFFF000)
    a.add(R_T1, R_T1, R_PC)
    a.br("wb_retire")

    # --- JAL (0x6F) ---
    a.label("op_jal")
    # offset = sext([20]@[31] | [19:12]@[19:12] | [11]@[20] | [10:1]@[30:21], 21)
    a.shri(R_IMM, R_INSN, 11)
    a.andl(R_IMM, R_IMM, 0x00100000)   # bit 20
    a.andl(R_TMP, R_INSN, 0x000FF000)  # bits 19:12
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 9)
    a.andl(R_TMP, R_TMP, 0x00000800)   # bit 11
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 20)
    a.andl(R_TMP, R_TMP, 0x000007FE)   # bits 10:1
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_IMM, R_IMM, 11)
    a.srai(R_IMM, R_IMM, 11)
    a.addi(R_T1, R_PC, 4)
    a.st_xreg(R_RD, R_T1)
    a.add(R_PC, R_PC, R_IMM)
    a.br("retire_taken")

    # --- JALR (0x67) ---
    a.label("op_jalr")
    a.shri(R_T0, R_INSN, 15)
    a.andi(R_T0, R_T0, 31)
    a.ld_xreg(R_RS1, R_T0)
    a.srai(R_IMM, R_INSN, 20)
    a.add(R_T2, R_RS1, R_IMM)
    a.andl(R_T2, R_T2, 0xFFFFFFFE)
    a.addi(R_T1, R_PC, 4)
    a.st_xreg(R_RD, R_T1)
    a.mov(R_PC, R_T2)
    a.br("retire_taken")

    # --- BRANCH (0x63) ---
    a.label("op_branch")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)              # funct3
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.shri(R_T2, R_INSN, 20)
    a.andi(R_T2, R_T2, 31)
    a.ld_xreg(R_RS2, R_T2)

    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "br_not_eq")
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_E, "br_take")
    a.br("retire")
    a.label("br_not_eq")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "br_not_ne")
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_NE, "br_take")
    a.br("retire")
    a.label("br_not_ne")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "br_not_lt")
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_L, "br_take")
    a.br("retire")
    a.label("br_not_lt")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "br_not_ge")
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_GE, "br_take")
    a.br("retire")
    a.label("br_not_ge")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_NE, "br_not_ltu")
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_B, "br_take")
    a.br("retire")
    a.label("br_not_ltu")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_AE, "br_take")
    a.br("retire")

    a.label("br_take")
    # offset = sext([12]@[31] | [11]@[7] | [10:5]@[30:25] | [4:1]@[11:8], 13)
    a.shri(R_IMM, R_INSN, 19)
    a.andl(R_IMM, R_IMM, 0x1000)       # bit 12
    a.shli(R_TMP, R_INSN, 4)
    a.andl(R_TMP, R_TMP, 0x0800)       # bit 11
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 20)
    a.andl(R_TMP, R_TMP, 0x07E0)       # bits 10:5
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shri(R_TMP, R_INSN, 7)
    a.andi(R_TMP, R_TMP, 0x001E)       # bits 4:1
    a.or_(R_IMM, R_IMM, R_TMP)
    a.shli(R_IMM, R_IMM, 19)
    a.srai(R_IMM, R_IMM, 19)
    a.add(R_PC, R_PC, R_IMM)
    a.br("retire_taken")

    # --- LOAD (0x03) ---
    a.label("op_load")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)              # funct3: 0=lb, 1=lh, 2=lw, 4=lbu, 5=lhu
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.srai(R_IMM, R_INSN, 20)
    a.add(R_A0, R_RS1, R_IMM)
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "ld_not_w")
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.mov(R_T1, R_M1)
    a.br("wb_retire")
    a.label("ld_not_w")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "ld_not_bu")
    a.addi(R_A1, 63, 1)
    a.call("mem_load")
    a.mov(R_T1, R_M1)
    a.br("wb_retire")
    a.label("ld_not_bu")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "ld_not_b")
    a.addi(R_A1, 63, 1)
    a.call("mem_load")
    a.shli(R_T1, R_M1, 24)
    a.srai(R_T1, R_T1, 24)
    a.br("wb_retire")
    a.label("ld_not_b")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "ld_not_hu")
    a.addi(R_A1, 63, 2)
    a.call("mem_load")
    a.mov(R_T1, R_M1)
    a.br("wb_retire")
    a.label("ld_not_hu")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "illegal_insn")
    a.addi(R_A1, 63, 2)
    a.call("mem_load")
    a.shli(R_T1, R_M1, 16)
    a.srai(R_T1, R_T1, 16)
    a.br("wb_retire")

    # --- STORE (0x23) ---
    a.label("op_store")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)              # funct3: 0=sb, 1=sh, 2=sw
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.shri(R_T2, R_INSN, 20)
    a.andi(R_T2, R_T2, 31)
    a.ld_xreg(R_A2, R_T2)
    # S-imm = sext(((insn >> 25) << 5) | ((insn >> 7) & 31), 12)
    a.srai(R_IMM, R_INSN, 25)
    a.shli(R_IMM, R_IMM, 5)
    a.or_(R_IMM, R_IMM, R_RD)
    a.add(R_A0, R_RS1, R_IMM)
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "st_not_w")
    a.addi(R_A1, 63, 4)
    a.call("mem_store")
    a.br("retire")
    a.label("st_not_w")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "st_not_b")
    a.addi(R_A1, 63, 1)
    a.call("mem_store")
    a.br("retire")
    a.label("st_not_b")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "illegal_insn")
    a.addi(R_A1, 63, 2)
    a.call("mem_store")
    a.br("retire")

    # --- OP-IMM (0x13) ---
    a.label("op_imm")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.srai(R_IMM, R_INSN, 20)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "oi_not_add")
    a.add(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_not_add")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "oi_not_and")
    a.and_(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_not_and")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_NE, "oi_not_or")
    a.or_(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_not_or")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "oi_not_xor")
    a.xor(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_not_xor")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "oi_not_sll")
    a.shri(R_TMP, R_INSN, 25)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "illegal_insn")
    a.sll(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_not_sll")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "oi_not_sr")
    a.shri(R_TMP, R_INSN, 25)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "oi_sra")
    a.srl(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_sra")
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "illegal_insn")
    a.sra(R_T1, R_RS1, R_IMM)
    a.br("wb_retire")
    a.label("oi_not_sr")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "oi_sltiu")
    a.mov(R_T1, 63)
    a.cmp(R_RS1, R_IMM)
    a.br_cc(CC_GE, "wb_retire")
    a.addi(R_T1, 63, 1)
    a.br("wb_retire")
    a.label("oi_sltiu")
    a.mov(R_T1, 63)
    a.cmp(R_RS1, R_IMM)
    a.br_cc(CC_AE, "wb_retire")
    a.addi(R_T1, 63, 1)
    a.br("wb_retire")

    # --- OP (0x33): RV32I + RV32M ---
    a.label("op_reg")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)              # funct3
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.shri(R_T2, R_INSN, 20)
    a.andi(R_T2, R_T2, 31)
    a.ld_xreg(R_RS2, R_T2)
    a.shri(R_T3, R_INSN, 25)           # funct7
    a.cmpi(R_T3, 1)
    a.br_cc(CC_E, "exec_muldiv")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "or_f7_32")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "or_not_add")
    a.add(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_not_add")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "or_not_and")
    a.and_(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_not_and")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_NE, "or_not_or")
    a.or_(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_not_or")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "or_not_xor")
    a.xor(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_not_xor")
    a.cmpi(R_T0, 1)
    a.br_cc(CC_NE, "or_not_sll")
    a.sll(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_not_sll")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "or_not_srl")
    a.srl(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_not_srl")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "or_sltu")
    a.mov(R_T1, 63)
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_GE, "wb_retire")
    a.addi(R_T1, 63, 1)
    a.br("wb_retire")
    a.label("or_sltu")
    a.mov(R_T1, 63)
    a.cmp(R_RS1, R_RS2)
    a.br_cc(CC_AE, "wb_retire")
    a.addi(R_T1, 63, 1)
    a.br("wb_retire")

    a.label("or_f7_32")
    a.cmpi(R_T3, 32)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "or_sra")
    a.sub(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")
    a.label("or_sra")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "illegal_insn")
    a.sra(R_T1, R_RS1, R_RS2)
    a.br("wb_retire")

    # --- AMO / LR.W / SC.W (0x2F) ---
    a.label("op_amo")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "illegal_insn")
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)             # addr
    a.shri(R_T2, R_INSN, 20)
    a.andi(R_T2, R_T2, 31)
    a.ld_xreg(R_RS2, R_T2)             # src
    a.shri(R_T3, R_INSN, 27)           # funct5
    # Atomics stay naturally aligned: LR.W -> load misaligned, SC.W/AMO -> store misaligned
    a.testi(R_RS1, 3)
    a.br_cc(CC_E, "amo_aligned")
    a.addi(R_T0, 63, CAUSE_STORE_MISALIGNED)
    a.cmpi(R_T3, 0x02)
    a.br_cc(CC_NE, "amo_mis_trap")
    a.addi(R_T0, 63, CAUSE_LOAD_MISALIGNED)
    a.label("amo_mis_trap")
    a.mov(R_T1, R_RS1)
    a.br("take_trap_entry")
    a.label("amo_aligned")

    # LR.W (0x02)
    a.cmpi(R_T3, 0x02)
    a.br_cc(CC_NE, "amo_not_lr")
    a.mov(R_A0, R_RS1)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.mov(R_RESV, R_RS1)
    a.mov(R_T1, R_M1)
    a.br("wb_retire")

    a.label("amo_not_lr")
    # SC.W (0x03)
    a.cmpi(R_T3, 0x03)
    a.br_cc(CC_NE, "amo_rmw")
    a.cmp(R_RESV, R_RS1)
    a.movl(R_RESV, MASK32)
    a.br_cc(CC_NE, "amo_sc_fail")
    a.mov(R_A0, R_RS1)
    a.addi(R_A1, 63, 4)
    a.mov(R_A2, R_RS2)
    a.call("mem_store")
    a.mov(R_T1, 63)                    # 0 = success
    a.br("wb_retire")
    a.label("amo_sc_fail")
    a.addi(R_T1, 63, 1)                # 1 = fail
    a.br("wb_retire")

    a.label("amo_rmw")
    # Load old word, compute new word, store new word, return old word in R_RD
    a.mov(R_A0, R_RS1)
    a.addi(R_A1, 63, 4)
    a.call("mem_load")
    a.mov(R_T4, R_M1)                  # old
    a.cmpi(R_T3, 0x00)                 # amoadd.w
    a.br_cc(CC_NE, "amo_swap")
    a.add(R_A2, R_T4, R_RS2)
    a.br("amo_store")
    a.label("amo_swap")
    a.cmpi(R_T3, 0x01)                 # amoswap.w
    a.br_cc(CC_NE, "amo_xor")
    a.mov(R_A2, R_RS2)
    a.br("amo_store")
    a.label("amo_xor")
    a.cmpi(R_T3, 0x04)                 # amoxor.w
    a.br_cc(CC_NE, "amo_and")
    a.xor(R_A2, R_T4, R_RS2)
    a.br("amo_store")
    a.label("amo_and")
    a.cmpi(R_T3, 0x0C)                 # amoand.w
    a.br_cc(CC_NE, "amo_or")
    a.and_(R_A2, R_T4, R_RS2)
    a.br("amo_store")
    a.label("amo_or")
    a.cmpi(R_T3, 0x08)                 # amoor.w
    a.br_cc(CC_NE, "amo_minmax")
    a.or_(R_A2, R_T4, R_RS2)
    a.br("amo_store")
    a.label("amo_minmax")
    a.mov(R_A2, R_T4)
    a.cmpi(R_T3, 0x10)                 # amomin.w
    a.br_cc(CC_NE, "amo_max")
    a.cmp(R_RS2, R_T4)
    a.br_cc(CC_GE, "amo_store")
    a.mov(R_A2, R_RS2)
    a.br("amo_store")
    a.label("amo_max")
    a.cmpi(R_T3, 0x14)                 # amomax.w
    a.br_cc(CC_NE, "amo_minu")
    a.cmp(R_RS2, R_T4)
    a.br_cc(CC_LE, "amo_store")
    a.mov(R_A2, R_RS2)
    a.br("amo_store")
    a.label("amo_minu")
    a.cmpi(R_T3, 0x18)                 # amominu.w
    a.br_cc(CC_NE, "amo_maxu")
    a.cmp(R_RS2, R_T4)
    a.br_cc(CC_AE, "amo_store")
    a.mov(R_A2, R_RS2)
    a.br("amo_store")
    a.label("amo_maxu")
    a.cmpi(R_T3, 0x1C)                 # amomaxu.w
    a.br_cc(CC_NE, "illegal_insn")
    a.cmp(R_RS2, R_T4)
    a.br_cc(CC_BE, "amo_store")
    a.mov(R_A2, R_RS2)
    a.label("amo_store")
    a.mov(R_A0, R_RS1)
    a.addi(R_A1, 63, 4)
    a.call("mem_store")
    a.mov(R_T1, R_T4)
    a.br("wb_retire")

    # --- FENCE / FENCE.I (0x0F) ---
    a.label("op_fence")
    if enable_jit:
        skip_fi = a.uid("fence_not_i")
        fi_full = a.uid("fence_i_full")
        a.shri(R_TMP, R_INSN, 12)
        a.andi(R_TMP, R_TMP, 7)
        a.cmpi(R_TMP, 1)
        a.br_cc(CC_NE, skip_fi)
        a.ld_state(R_TMP, 0x254)
        a.addi(R_TMP, R_TMP, 1)
        a.st_state(0x254, R_TMP)
        # Under Sv32 with a non-zero user ASID (Linux `flush_icache_pte` / user SMC),
        # invalidate ONLY that ASID's TB entries (`jit_flush_asid`), keeping the global
        # kernel (`0x80000000`) and all other processes (Xorg/Fluxbox/xterm) hot in the
        # 7.5 MiB cache! Bare mode and ASID 0 (early kernel boot / static_branch / tests)
        # perform a full `jit_flush`.
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, fi_full)
        a.shri(R_A0, R_SATP, 22)
        a.andl(R_A0, R_A0, 0x1FF)
        a.cmpi(R_A0, 0)
        a.br_cc(CC_E, fi_full)
        a.call("jit_flush_asid")
        a.br(skip_fi)
        a.label(fi_full)
        a.call("jit_flush")
        a.label(skip_fi)
    a.br("retire")

    # --- FLOAD32 (0x07) & FSTORE32 (0x27) ---
    a.label("op_fload32")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.srai(R_IMM, R_INSN, 20)
    a.cmpi(R_T0, 3)
    a.br_cc(CC_NE, "fl32_w")
    a.addi(R_T0, 63, 8)
    a.br("exec_fload")
    a.label("fl32_w")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "illegal_insn")
    a.addi(R_T0, 63, 4)
    a.br("exec_fload")

    a.label("op_fstore32")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)
    a.shri(R_T1, R_INSN, 15)
    a.andi(R_T1, R_T1, 31)
    a.ld_xreg(R_RS1, R_T1)
    a.shri(R_RS2, R_INSN, 20)
    a.andi(R_RS2, R_RS2, 31)
    a.srai(R_IMM, R_INSN, 25)
    a.shli(R_IMM, R_IMM, 5)
    a.or_(R_IMM, R_IMM, R_RD)
    a.cmpi(R_T0, 3)
    a.br_cc(CC_NE, "fs32_w")
    a.addi(R_T0, 63, 8)
    a.br("exec_fstore")
    a.label("fs32_w")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "illegal_insn")
    a.addi(R_T0, 63, 4)
    a.br("exec_fstore")

    # --- SYSTEM (0x73) ---
    a.label("op_system")
    a.shri(R_T0, R_INSN, 12)
    a.andi(R_T0, R_T0, 7)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "exec_csr")

    # ECALL (0x00000073)
    a.cmpi(R_INSN, 0x73)
    a.br_cc(CC_NE, "sys_not_ecall")
    a.cmpi(R_PRIV, 1)
    a.br_cc(CC_E, "handle_sbi")
    a.addi(R_T0, 63, CAUSE_ECALL_U)
    a.mov(R_T1, 63)
    a.br("take_trap_entry")

    a.label("sys_not_ecall")
    # EBREAK (0x00100073)
    a.cmpl(R_INSN, 0x00100073)
    a.br_cc(CC_NE, "sys_not_ebreak")
    a.addi(R_T0, 63, CAUSE_BREAKPOINT)
    a.mov(R_T1, R_PC)
    a.br("take_trap_entry")

    a.label("sys_not_ebreak")
    # SRET (0x10200073)
    a.cmpl(R_INSN, 0x10200073)
    a.br_cc(CC_NE, "sys_not_sret")
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, "illegal_insn")
    a.shri(R_PRIV, R_SSTATUS, 8)
    a.andi(R_PRIV, R_PRIV, 1)          # PRIV = SPP
    if enable_hw_tlb:
        # Zero-flush S->U transition: sync hardware CPL (CPL=3 when R_PRIV==0) in local6[0x02]!
        a.call("hw_tlb_set_priv")
    a.andl(R_T1, R_SSTATUS, SSTATUS_SPIE)
    a.andl(R_SSTATUS, R_SSTATUS, (~(SSTATUS_SIE | SSTATUS_SPIE | SSTATUS_SPP)) & MASK32)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "sret_nospie")
    a.ori(R_SSTATUS, R_SSTATUS, SSTATUS_SIE)
    a.label("sret_nospie")
    a.ori(R_SSTATUS, R_SSTATUS, SSTATUS_SPIE)
    a.movl(R_RESV, MASK32)
    a.ld_state(R_PC, OFF_SEPC)
    a.br("retire_and_check_irq")

    a.label("sys_not_sret")
    # WFI (0x10500073)
    a.cmpl(R_INSN, 0x10500073)
    a.br_cc(CC_NE, "sys_not_wfi")
    if wfi_fast_forward:
        # Fast-forward time to stimecmp if armed (< 0xFFFFFFFF_FFFFFFFF) and time < stimecmp
        # (used by headless QEMU tests; disabled for interactive real-hardware builds so real
        # hardware timers like i8042 PS/2 handshakes and UI hold timers run at wall-clock pace).
        a.cmpl(R_STCMP_HI, MASK32)
        a.br_cc(CC_NE, "wfi_armed")
        a.cmpl(R_STCMP_LO, MASK32)
        a.br_cc(CC_E, "wfi_done")
        a.label("wfi_armed")
        a.cmp(R_TIME_HI, R_STCMP_HI)
        a.br_cc(CC_A, "wfi_done")
        a.br_cc(CC_B, "wfi_ff")
        a.cmp(R_TIME_LO, R_STCMP_LO)
        a.br_cc(CC_AE, "wfi_done")
        a.label("wfi_ff")
        a.mov(R_TIME_LO, R_STCMP_LO)
        a.mov(R_TIME_HI, R_STCMP_HI)
        a.label("wfi_done")
    a.addi(R_PC, R_PC, 4)
    a.br("retire_and_check_irq")

    a.label("sys_not_wfi")
    # SFENCE.VMA (funct7 = 0x09, rd = 0)
    a.shri(R_T1, R_INSN, 25)
    a.cmpi(R_T1, 0x09)
    a.br_cc(CC_NE, "illegal_insn")
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, "illegal_insn")
    # Fast single-page / per-ASID paths for SFENCE.VMA rs1, rs2:
    #   - rs1 == 0, rs2 == 0: full `tlb_flush` (SW/HW TLB + full JIT cache)
    #   - rs1 == 0, rs2 != 0: `tlb_flush_sw` + per-ASID `jit_flush_asid` (preserves 7.5 MiB cache!)
    #   - rs1 != 0: invalidate 1 SW-TLB slot (+ HW-TLB), and only touch JIT if VA page has
    #     compiled code in JIT_CODE_PAGE_BITMAP (per-ASID if rs2 != 0, else full `jit_flush`).
    a.shri(R_T0, R_INSN, 15)
    a.andi(R_T0, R_T0, 31)
    a.shri(R_T2, R_INSN, 20)
    a.andi(R_T2, R_T2, 31)
    sfence_va = a.uid("sfence_va")
    sfence_asid = a.uid("sfence_asid")
    sfence_done = a.uid("sfence_done")
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, sfence_va)
    if enable_jit:
        a.cmpi(R_T2, 0)
        a.br_cc(CC_NE, sfence_asid)
        a.ld_state(R_TMP, 0x258)
        a.addi(R_TMP, R_TMP, 1)
        a.st_state(0x258, R_TMP)
    a.call("tlb_flush")
    a.br(sfence_done)
    if enable_jit:
        a.label(sfence_asid)
        a.call("tlb_flush_sw")
        a.ld_xreg(R_A0, R_T2)
        a.call("jit_flush_asid")
        a.br(sfence_done)
    a.label(sfence_va)
    a.ld_xreg(R_T0, R_T0)
    a.shri(R_M0, R_T0, 12)
    a.andl(R_M0, R_M0, TLB_ENTRIES - 1)
    a.shli(R_M0, R_M0, 3)
    a.add(R_M1, R_ITLB, R_M0)
    a.st32_cms(R_M1, 63)
    a.add(R_M1, R_DTLB_R, R_M0)
    a.st32_cms(R_M1, 63)
    a.add(R_M1, R_DTLB_W, R_M0)
    a.st32_cms(R_M1, 63, commit=True)
    if enable_hw_tlb:
        a.call("hw_tlb_flush")
    if enable_jit:
        from rv32_jit_vliw import JIT_CODE_PAGE_BITMAP
        sfence_va_full = a.uid("sfence_va_full")
        a.shri(R_M0, R_T0, 17)
        a.shri(R_TMP, R_T0, 29)
        a.shli(R_TMP, R_TMP, 8)
        a.xor(R_M0, R_M0, R_TMP)
        a.andl(R_M0, R_M0, 0xFFF)
        a.shli(R_M0, R_M0, 2)
        a.addl(R_M0, R_M0, JIT_CODE_PAGE_BITMAP)
        a.ld32_cms(R_M1, R_M0)
        a.shri(R_M0, R_T0, 12)
        a.andi(R_M0, R_M0, 31)
        a.addi(R_TMP, 63, 1)
        a.sll(R_TMP, R_TMP, R_M0)
        a.and_(R_M1, R_M1, R_TMP)
        a.cmpi(R_M1, 0)
        a.br_cc(CC_E, sfence_done)
        a.cmpi(R_T2, 0)
        a.br_cc(CC_NE, "sfence_va_rs2")
        # For `sfence.vma va, x0` on a user VA (< 0xC0000000) under a non-zero user ASID
        # (Linux `handle_page_fault` / `ptep_set_access_flags`), invalidate only the active
        # ASID instead of wiping the entire 7.5 MiB kernel+desktop JIT cache!
        a.movl(R_TMP, 0xC0000000)
        a.cmp(R_T0, R_TMP)
        a.br_cc(CC_AE, sfence_va_full)
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, sfence_va_full)
        a.shri(R_A0, R_SATP, 22)
        a.andl(R_A0, R_A0, 0x1FF)
        a.cmpi(R_A0, 0)
        a.br_cc(CC_E, sfence_va_full)
        a.call("jit_flush_asid")
        a.br(sfence_done)
        a.label("sfence_va_rs2")
        a.ld_xreg(R_A0, R_T2)
        a.call("jit_flush_asid")
        a.br(sfence_done)
        a.label(sfence_va_full)
        a.ld_state(R_TMP, 0x258)
        a.addi(R_TMP, R_TMP, 1)
        a.st_state(0x258, R_TMP)
        a.call("jit_flush")
    a.label(sfence_done)
    a.br("retire")

    # --- Illegal instruction trap ---
    a.label("illegal_insn")
    a.addi(R_T0, 63, CAUSE_ILLEGAL_INSN)
    a.mov(R_T1, R_INSN)
    a.br("take_trap_entry")

    # =========================================================================
    # Writeback & Retire
    # =========================================================================
    a.label("wb_retire")
    a.st_xreg(R_RD, R_T1)

    a.label("retire")
    a.add(R_PC, R_PC, R_ILEN)

    a.label("retire_taken")
    a.addi(R_TIME_LO, R_TIME_LO, 1)
    if debug_vga:
        skip4 = a.uid("dbg4")
        a.cmpi(R_TIME_LO, 1)
        a.br_cc(CC_NE, skip4)
        a.vga_mark(4, "4", vga_sel=vga_sel)
        a.label(skip4)
        skip5 = a.uid("dbg5")
        a.cmpi(R_TIME_LO, 16)
        a.br_cc(CC_NE, skip5)
        a.vga_mark(5, "R", vga_sel=vga_sel)
        a.label(skip5)
    a.cmpi(R_TIME_LO, 0)
    a.br_cc(CC_NE, "main_loop")
    a.addi(R_TIME_HI, R_TIME_HI, 1)
    a.br("main_loop")

    a.label("retire_and_check_irq")
    a.addi(R_TIME_LO, R_TIME_LO, 1)
    a.cmpi(R_TIME_LO, 0)
    a.br_cc(CC_NE, "check_irqs")
    a.addi(R_TIME_HI, R_TIME_HI, 1)
    a.br("check_irqs")


def build_rv32_stage2(
    dest_addr: int = STAGE2_CODE_BASE,
    *,
    vga_sel: int = 25,
    emit_com1: bool = True,
    vga_wait_sr8: bool = True,
    vga_text_mirror: bool = True,
    debug_vga: bool = False,
    wfi_fast_forward: bool = True,
    i8042_fifo: bool = False,
    hw_reboot: bool = False,
    enable_jit: bool = False,
    enable_hw_tlb: bool = False,
    enable_hw_probe: bool = False,
    ram_guest_base: int = RV_GUEST_BASE,
    ram_size: int = RV_RAM_SIZE,
    fb_shadow: bool = True,
    fb_shadow_base: int = FB_SHADOW_BASE,
    fb_shadow_size: int = FB_SIZE,
    pci_passthru: bool = False,
    hw_tsc_time: bool = False,
    s4_deadline_s: int = 0,
) -> tuple[bytes, dict[str, int]]:
    """Assemble the complete native TM5 VLIW Stage-2 RV32GC + Sv32 CMS frontend.

    vga_sel=25 emits real TM5800 CMS 4.3.0#7 #86a MMIO stores (e.g. 0x000AAB38).
    When `enable_jit=True`, appends the Phase 2 native RV32IMAC -> TM5800 VLIW
    dynamic binary translator (JIT) and translation cache runtime.
    When `enable_hw_tlb=True` (requires `enable_jit=True`), replaces inline
    software Sv32 DTLB probes in compiled JIT blocks with single-molecule TM5800
    hardware-TLB guest-virtual loads/stores (`op=0x40 x=32` / `op=0x44 d=40`)
    backed by patched `IRAM+0x080/+0x090` Sv32 refill/divert handlers.
    When `pci_passthru=True`, exposes Bus-0 PCI ECAM (0x30000000), uncached #86a
    PCI MMIO (0xE8000000..0xE8300000, 0x000C0000..0x000E1000, 0xF0000000..0xF8000000),
    and bridges hardware PCI IRQ 9 (Slave 8259A IRR bit 1) to PLIC IRQ 11.
    On the VAIO (hw_reboot, pci_passthru, i8042_fifo and hw_tsc_time) a guest reboot becomes an S4 power cycle, and
    `s4_deadline_s` > 0 starts one after that many seconds unless the watchdog is disarmed (rv32_stage2_s4.py).
    """
    if enable_hw_tlb and not enable_jit:
        raise ValueError("enable_hw_tlb=True requires enable_jit=True")
    a = RV32Asm()
    s4_cycle = hw_reboot and pci_passthru and i8042_fifo and hw_tsc_time
    _emit_main_loop(
        a,
        vga_sel=vga_sel,
        debug_vga=debug_vga,
        wfi_fast_forward=wfi_fast_forward and not hw_tsc_time,
        enable_jit=enable_jit,
        enable_hw_tlb=enable_hw_tlb,
        enable_hw_probe=enable_hw_probe,
        ram_guest_base=ram_guest_base,
        ram_size=ram_size,
        s4_deadline_s=s4_deadline_s if s4_cycle else None,
    )
    _emit_compressed(a)
    _emit_tlb_flush(a, enable_jit=enable_jit, enable_hw_tlb=enable_hw_tlb)
    _emit_sv32_walk(a)
    _emit_mmio(
        a,
        vga_sel=vga_sel,
        emit_com1=emit_com1,
        vga_wait_sr8=vga_wait_sr8,
        vga_text_mirror=vga_text_mirror,
        debug_vga=debug_vga,
        i8042_fifo=i8042_fifo,
        s4_cycle=s4_cycle,
        fb_shadow=fb_shadow,
        fb_shadow_base=fb_shadow_base,
        fb_shadow_size=fb_shadow_size,
        pci_passthru=pci_passthru,
    )
    _emit_mem_accessors(a)
    _emit_traps_irqs_sbi(
        a,
        vga_sel=vga_sel,
        emit_com1=emit_com1,
        debug_vga=debug_vga,
        i8042_fifo=i8042_fifo,
        s4_cycle=s4_cycle,
        hw_reboot=hw_reboot,
        pci_passthru=pci_passthru,
        enable_jit=enable_jit,
        enable_hw_tlb=enable_hw_tlb,
        hw_tsc_time=hw_tsc_time,
    )
    if s4_cycle:
        emit_s4_cycle(a, fallback="sbi_hw_rst_sr8_1")
        emit_trap_report(a)
    _emit_muldiv(a)
    _emit_fp(a)
    _emit_csr(a, enable_jit=enable_jit, enable_hw_tlb=enable_hw_tlb, hw_tsc_time=hw_tsc_time)
    syms = None
    if enable_jit:
        from rv32_jit_vliw import emit_rv32_jit

        syms = emit_rv32_jit(
            a,
            i8042_fifo=i8042_fifo,
            debug_vga=debug_vga,
            vga_sel=vga_sel,
            pci_passthru=pci_passthru,
            enable_hw_tlb=enable_hw_tlb,
            hw_tsc_time=hw_tsc_time,
        )
        if enable_hw_probe:
            from vaio_tm5800_hw_probe import emit_tm5800_hw_probe

            emit_tm5800_hw_probe(a, syms)
    code, labels = a.finalize(dest_addr)
    if syms is not None:
        buf = bytearray(code)
        syms.patch_binary(buf, labels)
        code = bytes(buf)
    return code, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=lambda s: int(s, 0), default=STAGE2_CODE_BASE)
    parser.add_argument("--out", type=Path, help="Optional path to write raw Stage-2 TM5 VLIW binary")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    code, labels = build_rv32_stage2(args.dest)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(code)
    info = {
        "dest_addr": f"0x{args.dest:08x}",
        "bytes": len(code),
        "bundles": len(code) // 8,
        "sha256": hashlib.sha256(code).hexdigest(),
        "entry": f"0x{labels['stage2_entry']:08x}",
        "labels": len(labels),
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(
            f"Stage-2 RV32 CMS: {info['bytes']} B ({info['bundles']} bundles) "
            f"at {info['dest_addr']} sha256={info['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
