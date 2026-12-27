#!/usr/bin/env python3
"""Stage-2 native TM5800 Motorola 68040 CPU core (interpreter-only, `cpu040=True` build).

Extends the Stage-2 68000 interpreter (`m68k_stage2_cms.py`) with the 68040 programming
model: VBR/SFC/DFC/CACR/USP/ISP/MSP, 040 exception stack frames ($0/$1/$2/$3/$4/$7) and
RTE, restartable access errors, the full 020+ integer ISA, the 68040 MMU (TC/URP/SRP/
ITT0-1/DTT0-1/MMUSR, 4K/8K 3-level tables, U/M updates, WP/S checks, PTEST/PFLUSH) behind
a direct-mapped software TLB, and the 68040 FPU subset on the TM5800 80-bit hardware FPU.

All 68040-specific code is emitted only when `build_m68k_stage2_binary(cpu040=True)`; the
68000 build is byte-identical to the pre-040 binary.

68040 CMS RAM memory map (`cpu040=True` build)
=============================================
  0x00400000..0x004FFFFF  Stage-2 code (core + platform; <= 1 MiB Stage-2 payload; the core
                          asserts >= 128 KiB headroom is left for `platform_emit` code)
  0x00500000..0x0050FFEF  native CMS stack (R_SP = r47, top 0x0050FFF0)
  0x00510000..0x0051FFFF  CPU state block (R_STATE = r19): 68000 layout at +0x000..+0x4BF
                          (D0..D7, A0..A7, ...) + 68040 block at +0x600.. (see OFF4_*);
                          FPU: FP0-7 at +0x800, scratch/tables/FSAVE frame +0x880..+0xBFF
                          (m68k040_fpu.py)
  0x00520000..0x00537FFF  software TLB: 6 x 4096 x u32 arrays (I/R/W tags + host addends)
  0x00540000..0x00AEFFFF  JIT (jit builds, the default): TB, page table, code cache; JIT variables
                          at state block +0x8000 (m68k040_jit.py)
  0x00B00000..0x00BFFFFF  reserved for the platform (Quadra state/tables)

Platform interface (labels the platform defines via `platform_emit`; flat-mode stubs here)
==========================================================================================
  phys_r8 / phys_r16 / phys_r32 (R_A0 = paddr, naturally aligned) -> R_V0 (zero-extended)
  phys_w8 / phys_w16 / phys_w32 (R_A0 = paddr, R_A1 = value)
      Bus error: branch (do not call) to `bus_error_raise` with R_A0 = paddr,
      R_A1 = is_write | (size << 1). The core unwinds the native stack and raises a
      restartable 68040 access error (format $7) for the faulting logical address.
  phys_map_page (R_A0 = 4 KiB-aligned paddr) -> R_V0 = host x86-physical address of that
      page if it may be accessed directly with ld/st (big-endian guest byte order),
      R_V1 = bit0 direct reads OK | bit1 direct writes OK (0 => always use phys_*).
      Called only on soft-TLB misses; this is the RAM/ROM/VRAM fast-path hook.
  platform_init   called once before the 68040 reset vector fetch (phys_r32(0)/phys_r32(4)).
  platform_poll   called every OFF4_POLL_EVERY retired instructions (and repeatedly while
                  STOPped) -> R_V0 = pending autovectored interrupt level 0..7.
  cache_flush_hook (optional) called by CINV/CPUSH with R_A0 = insn word, R_A1 = An value.

  Register contract for all platform labels: may clobber r0, R_V0..R_V5, R_TMP, R_TMP2,
  R_A0..R_A2 (and R_LR if it calls). Must preserve everything else (push/pop if needed).
  r20..r23 and r25 (R_RAM, R_ROM, R_OVL, R_MODE, R_IRQ) are platform-owned: the core never
  touches them (the flat stub uses R_RAM). Platform state lives at 0x00B00000+.
"""

from __future__ import annotations

import os
import struct
import sys

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE, MASK32
from m68k_stage2_bus import (
    MAC_CONFIG_GUEST_ADDR,
    MAC_CONFIG_MAGIC,
    MAC_GUEST_RAM_BASE,
    OFF_A0,
    OFF_ALT_SP,
    OFF_CFG_FLAGS,
    OFF_D0,
    OFF_EXC_COUNT,
    OFF_HALTED,
    OFF_MAX_INSNS,
    OFF_VBL_EVERY,
    R_A0,
    R_A1,
    R_A2,
    R_EA_ADDR,
    R_EA_KIND,
    R_EA_VAL,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_INSN,
    R_LR,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_MODE,
    R_OP_SZ,
    R_PC,
    R_RAM,
    R_RET_LO,
    R_SP,
    R_SR,
    R_STATE,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TICK,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
    M68kStage2Asm,
)
from quadra_stage2_crash import KIND_DOUBLE_FAULT, KIND_STOP, emit_disk_hung, emit_stop_hook
from rv32_stage2_cms import CC_G, CC_GE, CC_L, CC_LE, CC_NS, CC_S

# --- 68040 CMS RAM memory map ---
M040_CODE_BASE = 0x00400000
JIT_DEFAULT = True                     # VLIW JIT in default builds (off: jit=False / $M68K040_JIT=0)
M040_CODE_LIMIT = 0x00500000
M040_PLATFORM_HEADROOM = 128 << 10
M040_STACK_TOP = 0x0050FFF0
M040_STATE_BASE = 0x00510000
M040_TLB_BASE = 0x00520000
M040_TLB_ENTRIES = 4096
M040_TLB_ITAG = M040_TLB_BASE + 0x00000
M040_TLB_IADD = M040_TLB_BASE + 0x04000
M040_TLB_RTAG = M040_TLB_BASE + 0x08000
M040_TLB_RADD = M040_TLB_BASE + 0x0C000
M040_TLB_WTAG = M040_TLB_BASE + 0x10000
M040_TLB_WADD = M040_TLB_BASE + 0x14000
M040_TLB_END = M040_TLB_BASE + 0x18000
M040_PLATFORM_RESERVED = (0x00B00000, 0x00C00000)
TLB_INVALID = 0xFFFFFFFF

# --- Flat-mode (no platform) guest physical layout ---
FLAT_RAM_DEFAULT = 4 << 20            # guest PA 0..4 MiB -> x86 PA 0x01000000.. (R_RAM)
FLAT_RAM_MAX = 16 << 20
FLAT_MMIO_BASE = 0xFFF00000           # +0x00 w8 putc, +0x0C r32 retired insns, +0x10 w ack timer IRQ
FLAT_CFG_MAGIC = 0x3034304D           # "M040" (second 64-byte block at MAC_CONFIG_GUEST_ADDR + 0x40)

# --- 68040 state block (R_STATE-relative; 68000 offsets +0x000..+0x4BF are shared) ---
OFF4_USP = OFF_ALT_SP                 # USP slot == 68000 ALT_SP (MOVE USP handler is shared)
OFF4_ISP = 0x600
OFF4_MSP = 0x604
OFF4_VBR = 0x608
OFF4_SFC = 0x60C
OFF4_DFC = 0x610
OFF4_CACR = 0x614
OFF4_TC = 0x618
OFF4_ITT0 = 0x61C
OFF4_ITT1 = 0x620
OFF4_DTT0 = 0x624
OFF4_DTT1 = 0x628
OFF4_MMUSR = 0x62C
OFF4_URP = 0x630
OFF4_SRP = 0x634
OFF4_FPCR = 0x638
OFF4_FPSR = 0x63C
OFF4_FPIAR = 0x640
OFF4_POLL_EVERY = 0x644
OFF4_IN_EXC = 0x648                   # 1 while stacking an exception frame (double-fault detect)
OFF4_EXC_ADDR = 0x64C                 # format $2/$3/$4 address field
OFF4_EXC_PC2 = 0x650                  # format $4 PC of faulted instruction
OFF4_FLT_FA = 0x654                   # format $7 fault address
OFF4_FLT_SSW = 0x658                  # format $7 SSW
OFF4_DUMP_ADDR = 0x65C                # flat report memory window
OFF4_DUMP_LEN = 0x660
OFF4_FLAT_RAM = 0x664                 # flat platform RAM size
OFF4_FLAT_TLVL = 0x668                # flat timer IRQ level (0 = off)
OFF4_FLAT_TPER = 0x66C                # flat timer period (polls)
OFF4_FLAT_TCNT = 0x670
OFF4_FLAT_TPEND = 0x674               # flat timer asserted until acked
OFF4_ACCESS_FAULTS = 0x678
OFF4_BUS_ERRORS = 0x67C
OFF4_TLB_MISSES = 0x680
OFF4_TLB_FLUSHES = 0x684
OFF4_FP_SCRATCH_W = 0x688
OFF4_DOUBLE_FAULT = 0x68C
OFF4_MISC0 = 0x690
OFF4_MISC1 = 0x694
OFF4_MISC2 = 0x698
OFF4_MISC3 = 0x69C
OFF4_TLB_GEN = 0x6A0                  # JIT builds: current soft-TLB generation (TLB_GEN_ONE steps)
OFF4_HWKEY = 0x6A4                    # JIT builds: the R4_SKEY that the hardware TLB's entries belong to
OFF4_HWT_ON = 0x6A8                   # JIT builds: 1 once hwt_init has set up the hardware TLB
OFF4_HWT_N = 0x6AC                    # JIT builds: entries in the fault map
OFF4_EARLY = 0x6B0                    # JIT builds: 1: the platform clock is real time, a poll may come before its
                                      # countdown has ended (platform_init)
OFF4_UNDO = 0x700                     # undo log: 32 x {u32 state_off, u32 old}
UNDO_MAX = 32
OFF4_FP0 = 0x800                      # FP0..FP7: 16 B each (x87 layout: u64 mantissa, u16 sign|exp)
OFF4_FPTMP = 0x880                    # FPU scratch slots (16 B each)
OFF4_BUF = 0x900                      # 64-byte general buffer (MOVE16, CAS2, FMOVEM)
STATE_ZERO_BYTES = 0x1000

# --- 68040 permanent register map (r1..r16 are unused by the 68000 interpreter) ---
R4_UNDO = 1        # undo-log entry count for the current instruction
R4_IPC = 2         # address of the current instruction (fault/exception PC)
R4_SR0 = 3         # SR at instruction start (CCR restored on access-error restart)
R4_SKEY = 4        # soft-TLB supervisor key: 0x800 if S=1 else 0
R4_FKEY = 5        # cached instruction-fetch page (PC & 0xFFFFF000) or 0xFFFFFFFF
R4_FADD = 6        # cached fetch page host addend (host = PC + R4_FADD)
R4_FA = 7          # logical address of the in-flight slow-path access (format $7 FA)
R4_FSSW = 8        # SSW of the in-flight slow-path access
R4_ITAG = 9
R4_IADD = 10
R4_RTAG = 11
R4_RADD = 12
R4_WTAG = 13
R4_WADD = 14
R4_X0 = 15         # core scratch (clobbered by mem slow paths)
R4_X1 = 16

SKEY_SUPER = 0x800
TLB_GEN_ONE, TLB_GEN_MASK = 0x008, 0x7F8   # soft-TLB generation in the tags (JIT builds)
# Device pages (0x50000000-0x5FFFFFFF) have soft-TLB entries too: tag | TLB_DEV_R / TLB_DEV_W, addend = physical -
# virtual.  No inline probe matches such a tag; the miss path takes the physical address from it (no table walk).
# (W: bit 2 alone is JIT_WTAG_CODE; bits 0 and 1 alone could equal the alignment bits in a probe's key.)
TLB_DEV_R, TLB_DEV_W = 4, 6

# SSW bits (68040)
SSW_ATC = 0x0400
SSW_RW = 0x0100
SSW_SZ_BYTE = 0x20
SSW_SZ_WORD = 0x40
SSW_SZ_LONG = 0x00
SSW_TM_DATA = 1
SSW_TM_CODE = 2
SSW_TM_SUPER = 4

# Access descriptors passed in R_A1 to tlb_fill / mmu_translate
ACC_WRITE = 1
ACC_CODE = 2
ACC_PTEST = 8


class M68k040Asm(M68kStage2Asm):
    """Stage-2 assembler with 68040 helpers (raw ld16 and 80-bit FPU register load/store)."""

    CPU040 = True  # emit-time gate read by m68k_stage2_cms._is040()
    JIT = False    # emit-time gate: VLIW JIT hooks (build_m68k040_binary(jit=True))

    def andi(self, d: int, x: int, imm8: int, *, commit: bool | None = None) -> None:
        assert -128 <= imm8 <= 127, f"andi immediate out of range: {imm8:#x} (use andl)"
        super().andi(d, x, imm8, commit=commit)

    def ld16_raw(self, d: int, addr_reg: int) -> None:
        # Raw x86-physical 16-bit load (op=0x40, x=16, k=2); upper bits are dirty on silicon.
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (16 << 8) | ((addr_reg & 63) << 2) | 2)

    def bswap16_lo(self, dst: int, src: int) -> None:
        """Byte-swap bits 15:0 of `src` (upper bits ignored) -> zero-extended `dst`."""
        self.andl(R_TMP, src, 0xFF)
        self.shri(R_TMP2, src, 8)
        self.shli(R_TMP, R_TMP, 8)
        self.andl(R_TMP2, R_TMP2, 0xFF)
        self.or_(dst, R_TMP, R_TMP2)

    def ld_abs(self, d: int, addr: int) -> None:
        self.movl(R_TMP, addr)
        self.ld32_cms(d, R_TMP)


# =============================================================================
# Small emit helpers
# =============================================================================


def _ld_state_reg(a: M68k040Asm, dst: int, off_reg: int) -> None:
    """dst = [R_STATE + off_reg] (clobbers R_TMP)."""
    a.add(R_TMP, R_STATE, off_reg)
    a.ld32_cms(dst, R_TMP)


def _st_state_reg(a: M68k040Asm, off_reg: int, val: int) -> None:
    a.add(R_TMP, R_STATE, off_reg)
    a.st32_cms(R_TMP, val)


def _set_tick_1(a: M68k040Asm) -> None:
    a.addi(R_TICK, 63, 1)


def _skey_s(a: M68k040Asm) -> None:
    """Compare: Z (CC_E) = the soft-TLB key is a user key."""
    if a.JIT:
        a.testl(R4_SKEY, SKEY_SUPER)
    else:
        a.cmpi(R4_SKEY, 0)


def _skey_gen(a: M68k040Asm) -> None:
    """R4_SKEY = S key just computed: add the soft-TLB generation (JIT builds; clobbers R_TMP)."""
    if a.JIT:
        a.ld_st(R_TMP, OFF4_TLB_GEN)
        a.or_(R4_SKEY, R4_SKEY, R_TMP)


def _hwt_key(a: M68k040Asm) -> None:
    """JIT builds, at the end of a leaf routine that set R4_SKEY for translated code: a new key flushes the
    hardware TLB (hwt_sync returns to the routine's caller; clobbers R_TMP)."""
    if a.JIT:
        a.ld_st(R_TMP, OFF4_HWKEY)
        a.cmp(R4_SKEY, R_TMP)
        a.br_cc(CC_NE, "hwt_sync")


def _tlb_lookup(a: M68k040Asm, va: int, key_mask: int, tag_reg: int, add_reg: int, miss: str) -> None:
    """Soft-TLB probe: on hit R_V2 = host address of `va`; else branch to `miss`.

    Clobbers R_V0..R_V4. `key_mask` folds the alignment check into the tag compare
    (misaligned accesses always miss)."""
    a.shri(R_V2, va, 10)
    a.andl(R_V2, R_V2, 0x3FFC)
    a.andl(R_V1, va, key_mask)
    a.add(R_V3, R_V2, tag_reg)
    a.add(R_V2, R_V2, add_reg)
    a.or_(R_V1, R_V1, R4_SKEY)
    a.ld32_cms(R_V4, R_V3)
    a.ld32_cms(R_V0, R_V2)
    a.cmp(R_V4, R_V1)
    a.br_cc(CC_NE, miss)
    a.add(R_V2, va, R_V0)


# =============================================================================
# Soft-TLB guest memory access: mem_r8/16/32, mem_w8/16/32, fetch16, *_sz
# =============================================================================


def emit_040_memory(a: M68k040Asm) -> None:
    if a.JIT:
        from m68k040_jit import emit_jit_count

    # ---------------- reads ----------------
    a.label("mem_r8")
    _tlb_lookup(a, R_A0, 0xFFFFF000, R4_RTAG, R4_RADD, "mr8_miss")
    a.ld8_phys(R_V0, R_V2)
    a.ret()

    a.label("mem_r16")
    _tlb_lookup(a, R_A0, 0xFFFFF001, R4_RTAG, R4_RADD, "mr16_miss")
    a.ld16_raw(R_V0, R_V2)
    a.bswap16_lo(R_V0, R_V0)
    a.ret()

    a.label("mem_r32")
    _tlb_lookup(a, R_A0, 0xFFFFF003, R4_RTAG, R4_RADD, "mr32_miss")
    a.ld32_phys(R_V0, R_V2)
    a.bswap32(R_V0, R_V0)
    a.ret()

    # ---------------- writes ----------------
    a.label("mem_w8")
    _tlb_lookup(a, R_A0, 0xFFFFF000, R4_WTAG, R4_WADD, "mw8_miss")
    a.st8_guest(R_V2, R_A1)
    a.ret()

    a.label("mem_w16")
    _tlb_lookup(a, R_A0, 0xFFFFF001, R4_WTAG, R4_WADD, "mw16_miss")
    a.bswap16_lo(R_V0, R_A1)
    a.st16_guest(R_V2, R_V0)
    a.ret()

    a.label("mem_w32")
    _tlb_lookup(a, R_A0, 0xFFFFF003, R4_WTAG, R4_WADD, "mw32_miss")
    a.bswap32(R_V0, R_A1)
    a.st32_guest(R_V2, R_V0)
    a.ret()

    a.label("mem_read_sz")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_E, "mem_r16")
    a.cmpi(R_A1, 1)
    a.br_cc(CC_E, "mem_r8")
    a.br("mem_r32")

    a.label("mem_write_sz")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_E, "mem_w16")
    a.cmpi(R_A2, 1)
    a.br_cc(CC_E, "mem_w8")
    a.br("mem_w32")

    # ---------------- aligned misses: tlb_fill then direct or phys_* ----------------
    def miss_aligned(name: str, acc: int, phys: str, kind: str) -> None:
        size = {"8": 1, "16": 2, "32": 4}[phys.split("_")[1][1:]]

        def direct_store() -> None:
            if phys == "phys_w8":
                a.st8_guest(R_V3, R_A1)
            elif phys == "phys_w16":
                a.bswap16_lo(R_V0, R_A1)
                a.st16_guest(R_V3, R_V0)
            else:
                a.bswap32(R_V0, R_A1)
                a.st32_guest(R_V3, R_V0)

        a.label(f"{name}_fill")            # (V0 = addend, V1 = tag wanted, V4 = tag: _tlb_lookup)
        walk = a.uid("mfw")
        a.xor(R_V4, R_V4, R_V1)
        a.cmpi(R_V4, TLB_DEV_W if kind == "w" else TLB_DEV_R)
        a.br_cc(CC_NE, walk)
        if a.JIT:
            emit_jit_count(a, "ST_DV")
        a.mov(R4_FA, R_A0)                 # a bus error reports them (as in tlb_fill)
        a.movl(R4_FSSW, (acc & 0x60) | SSW_TM_DATA | (0 if kind == "w" else SSW_RW))
        a.shri(R_V4, R4_SKEY, 9)
        a.andi(R_V4, R_V4, SSW_TM_SUPER)
        a.or_(R4_FSSW, R4_FSSW, R_V4)
        a.add(R_A0, R_A0, R_V0)
        a.br(phys)
        a.label(walk)
        a.push_lr(R_LR)
        if a.JIT and kind == "w":
            from m68k040_jit import emit_jit_wmiss_hook

            emit_jit_wmiss_hook(a, name, size, direct_store)
        a.push(R_A0)
        if kind == "w":
            a.push(R_A1)
        a.movl(R_A1, acc)
        a.call("tlb_fill")                 # V0 = pa, V1 = host page base, V2 = direct?
        if kind == "w":
            a.pop(R_A1)
        a.pop(R_A0)
        a.cmpi(R_V2, 0)
        a.br_cc(CC_E, f"{name}_phys")
        a.andl(R_V3, R_A0, 0xFFF)
        a.add(R_V3, R_V3, R_V1)
        if phys == "phys_r8":
            a.ld8_phys(R_V0, R_V3)
        elif phys == "phys_r16":
            a.ld16_raw(R_V0, R_V3)
            a.bswap16_lo(R_V0, R_V0)
        elif phys == "phys_r32":
            a.ld32_phys(R_V0, R_V3)
            a.bswap32(R_V0, R_V0)
        else:
            if a.JIT:
                from m68k040_jit import emit_jit_smc_direct

                emit_jit_smc_direct(a, size)
            direct_store()
        a.pop_lr_ret()
        a.label(f"{name}_phys")
        if a.JIT:
            emit_jit_count(a, "ST_DV")
        a.mov(R_A0, R_V0)
        a.call(phys)
        a.pop_lr_ret()

    a.label("mr8_miss")
    a.br("mr8_fill")
    miss_aligned("mr8", SSW_SZ_BYTE, "phys_r8", "r")

    a.label("mr16_miss")
    a.testi(R_A0, 1)
    a.br_cc(CC_E, "mr16_fill")
    # odd word: two byte reads
    if a.JIT:
        emit_jit_count(a, "ST_MA")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.call("mem_r8")
    a.pop(R_A0)
    a.push(R_V0)
    a.addi(R_A0, R_A0, 1)
    a.call("mem_r8")
    a.pop(R_V1)
    a.shli(R_V1, R_V1, 8)
    a.or_(R_V0, R_V1, R_V0)
    a.pop_lr_ret()
    miss_aligned("mr16", SSW_SZ_WORD, "phys_r16", "r")

    a.label("mr32_miss")
    a.testi(R_A0, 3)
    a.br_cc(CC_E, "mr32_fill")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.testi(R_A0, 1)
    a.br_cc(CC_NE, "mr32_odd")
    a.call("mem_r16")
    a.pop(R_A0)
    a.push(R_V0)
    a.addi(R_A0, R_A0, 2)
    a.call("mem_r16")
    a.pop(R_V1)
    a.shli(R_V1, R_V1, 16)
    a.or_(R_V0, R_V1, R_V0)
    a.pop_lr_ret()
    a.label("mr32_odd")
    if a.JIT:
        emit_jit_count(a, "ST_MA")
    a.call("mem_r8")                   # byte 0
    a.pop(R_A0)
    a.push(R_A0)
    a.push(R_V0)
    a.addi(R_A0, R_A0, 1)
    a.call("mem_r16")                  # bytes 1..2
    a.pop(R_V1)
    a.shli(R_V1, R_V1, 16)
    a.or_(R_V1, R_V1, R_V0)
    a.pop(R_A0)
    a.push(R_V1)
    a.addi(R_A0, R_A0, 3)
    a.call("mem_r8")                   # byte 3
    a.pop(R_V1)
    a.shli(R_V1, R_V1, 8)
    a.or_(R_V0, R_V1, R_V0)
    a.pop_lr_ret()
    miss_aligned("mr32", SSW_SZ_LONG, "phys_r32", "r")

    a.label("mw8_miss")
    a.br("mw8_fill")
    miss_aligned("mw8", SSW_SZ_BYTE | ACC_WRITE, "phys_w8", "w")

    a.label("mw16_miss")
    a.testi(R_A0, 1)
    a.br_cc(CC_E, "mw16_fill")
    if a.JIT:
        emit_jit_count(a, "ST_MA")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.push(R_A1)
    a.shri(R_A1, R_A1, 8)
    a.andl(R_A1, R_A1, 0xFF)
    a.call("mem_w8")
    a.pop(R_A1)
    a.pop(R_A0)
    a.addi(R_A0, R_A0, 1)
    a.andl(R_A1, R_A1, 0xFF)
    a.call("mem_w8")
    a.pop_lr_ret()
    miss_aligned("mw16", SSW_SZ_WORD | ACC_WRITE, "phys_w16", "w")

    a.label("mw32_miss")
    a.testi(R_A0, 3)
    a.br_cc(CC_E, "mw32_fill")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.push(R_A1)
    a.testi(R_A0, 1)
    a.br_cc(CC_NE, "mw32_odd")
    a.shri(R_A1, R_A1, 16)
    a.call("mem_w16")
    a.pop(R_A1)
    a.pop(R_A0)
    a.addi(R_A0, R_A0, 2)
    a.andl(R_A1, R_A1, 0xFFFF)
    a.call("mem_w16")
    a.pop_lr_ret()
    a.label("mw32_odd")
    if a.JIT:
        emit_jit_count(a, "ST_MA")
    a.shri(R_A1, R_A1, 24)
    a.call("mem_w8")
    a.pop(R_A1)
    a.pop(R_A0)
    a.push(R_A0)
    a.push(R_A1)
    a.addi(R_A0, R_A0, 1)
    a.shri(R_A1, R_A1, 8)
    a.andl(R_A1, R_A1, 0xFFFF)
    a.call("mem_w16")
    a.pop(R_A1)
    a.pop(R_A0)
    a.addi(R_A0, R_A0, 3)
    a.andl(R_A1, R_A1, 0xFF)
    a.call("mem_w8")
    a.pop_lr_ret()
    miss_aligned("mw32", SSW_SZ_LONG | ACC_WRITE, "phys_w32", "w")

    # ---------------- instruction fetch ----------------
    # fetch16() -> R_V0, R_PC += 2. Fast path: cached fetch page (no CMS loads at all).
    a.label("fetch16")
    a.andl(R_V1, R_PC, 0xFFFFF001)
    a.cmp(R_V1, R4_FKEY)
    a.br_cc(CC_NE, "f16_slow")
    a.add(R_V2, R_PC, R4_FADD)
    a.addi(R_PC, R_PC, 2)
    a.ld16_raw(R_V0, R_V2)
    a.bswap16_lo(R_V0, R_V0)
    a.ret()

    a.label("f16_slow")
    a.testi(R_PC, 1)
    a.br_cc(CC_NE, "addr_error_pc")
    # ITLB probe -> refresh the cached fetch page
    _tlb_lookup(a, R_PC, 0xFFFFF000, R4_ITAG, R4_IADD, "f16_fill")
    a.andl(R4_FKEY, R_PC, 0xFFFFF000)
    a.mov(R4_FADD, R_V0)
    a.br("fetch16")
    a.label("f16_fill")
    a.push_lr(R_LR)
    a.mov(R_A0, R_PC)
    a.movl(R_A1, SSW_SZ_WORD | ACC_CODE)
    a.call("tlb_fill")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "f16_phys")
    a.andl(R_V3, R_PC, 0xFFFFF000)
    a.mov(R4_FKEY, R_V3)
    a.sub(R4_FADD, R_V1, R_V3)
    a.pop(R_LR)
    a.mtlr(R_LR)
    a.br("fetch16")
    a.label("f16_phys")
    a.mov(R_A0, R_V0)
    a.call("phys_r16")
    a.addi(R_PC, R_PC, 2)
    a.pop_lr_ret()

    # fetch32() -> R_V0 (two extension words)
    a.label("fetch32")
    a.push_lr(R_LR)
    a.call("fetch16")
    a.push(R_V0)
    a.call("fetch16")
    a.pop(R_V1)
    a.shli(R_V1, R_V1, 16)
    a.or_(R_V0, R_V1, R_V0)
    a.pop_lr_ret()


# =============================================================================
# MMU: tlb_fill, mmu_translate (TC/TTx/table walk), PTEST support, TLB flush
# =============================================================================


def emit_040_mmu(a: M68k040Asm) -> None:
    # --- tlb_flush_all() — invalidates all soft-TLB tags + cached fetch page (clobbers V0..V2) ---
    # JIT builds: tags carry an 8-bit generation (part of R4_SKEY), so a flush just starts a new
    # one; the tables (48 KiB of stores, most of the L1 data cache) are cleared once per 255 flushes.
    a.label("tlb_flush_all")
    if a.JIT:
        a.push_lr(R_LR)
    a.movl(R4_FKEY, TLB_INVALID)
    if a.JIT:
        a.ld_st(R_V1, OFF4_TLB_FLUSHES)
        a.addi(R_V1, R_V1, 1)
        a.st_st(OFF4_TLB_FLUSHES, R_V1)
        a.ld_st(R_V0, OFF4_TLB_GEN)
        a.addi(R_V0, R_V0, TLB_GEN_ONE)
        a.andl(R_V0, R_V0, TLB_GEN_MASK)
        a.st_st(OFF4_TLB_GEN, R_V0)
        a.andl(R4_SKEY, R4_SKEY, SKEY_SUPER)
        a.or_(R4_SKEY, R4_SKEY, R_V0)
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, "tlbfa_ret")
    a.movl(R_V0, TLB_INVALID)
    for tag_reg in (R4_ITAG, R4_RTAG, R4_WTAG):
        lp = a.uid("tlbf")
        a.mov(R_V1, tag_reg)
        a.movl(R_V2, M040_TLB_ENTRIES // 4)
        a.label(lp)
        a.st32_cms(R_V1, R_V0)
        a.addi(R_TMP, R_V1, 4)
        a.st32_cms(R_TMP, R_V0)
        a.addi(R_TMP, R_V1, 8)
        a.st32_cms(R_TMP, R_V0)
        a.addi(R_TMP, R_V1, 12)
        a.st32_cms(R_TMP, R_V0)
        a.addi(R_V1, R_V1, 16)
        a.addi(R_V2, R_V2, -1)
        a.cmpi(R_V2, 0)
        a.br_cc(CC_NE, lp)
    if a.JIT:
        from m68k040_jit import emit_jit_mapping_change, jit_stale

        emit_jit_mapping_change(a)
        jit_stale(a, 2)
        a.label("tlbfa_ret")
        a.call("hwt_sync")                 # the hardware TLB caches the soft TLB: flush it too
        a.pop_lr_ret()
    else:
        a.ld_st(R_V1, OFF4_TLB_FLUSHES)
        a.addi(R_V1, R_V1, 1)
        a.st_st(OFF4_TLB_FLUSHES, R_V1)
        a.ret()

    # --- tlb_flush_page(R_A0 = va) — invalidates both S keys of va's page in all 3 tables ---
    a.label("tlb_flush_page")
    if a.JIT:
        a.push_lr(R_LR)
    a.movl(R4_FKEY, TLB_INVALID)
    a.shri(R_V2, R_A0, 10)
    a.andl(R_V2, R_V2, 0x3FFC)
    a.movl(R_V0, TLB_INVALID)
    for tag_reg in (R4_ITAG, R4_RTAG, R4_WTAG):
        a.add(R_V3, R_V2, tag_reg)
        a.st32_cms(R_V3, R_V0)
    if a.JIT:
        emit_jit_mapping_change(a)
        a.call("hwt_sync")
        a.pop_lr_ret()
    else:
        a.ret()

    # --- tlb_fill(R_A0 = va, R_A1 = ssw size bits | ACC_*) -> R_V0 = pa, R_V1 = host page, R_V2 = direct ---
    a.label("tlb_fill")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    if a.JIT:
        from m68k040_jit import PH_WALK, emit_phase

        emit_phase(a, PH_WALK, push=True)
    a.mov(R4_FA, R_A0)
    # SSW = size | RW(read) | TM
    a.andl(R_V0, R_A1, 0x60)
    a.testi(R_A1, ACC_WRITE)
    a.br_cc(CC_NE, "tf_w")
    a.orl(R_V0, R_V0, SSW_RW)
    a.label("tf_w")
    a.testi(R_A1, ACC_CODE)
    a.br_cc(CC_NE, "tf_code")
    a.ori(R_V0, R_V0, SSW_TM_DATA)
    a.br("tf_tm")
    a.label("tf_code")
    a.ori(R_V0, R_V0, SSW_TM_CODE)
    a.label("tf_tm")
    _skey_s(a)
    a.br_cc(CC_E, "tf_user")
    a.ori(R_V0, R_V0, SSW_TM_SUPER)
    a.label("tf_user")
    a.mov(R4_FSSW, R_V0)
    a.ld_st(R_V0, OFF4_TLB_MISSES)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF4_TLB_MISSES, R_V0)
    a.mov(R_A0, R_M0)
    a.mov(R_A1, R_M1)
    a.call("mmu_translate")            # V0 = status, V1 = pa, V3 = wflag
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "access_fault")
    a.mov(R_M2, R_V1)                  # pa
    a.mov(R_M3, R_V3)                  # wflag
    a.andl(R_A0, R_V1, 0xFFFFF000)
    a.call("phys_map_page")            # V0 = host page base, V1 = direct flags
    a.andl(R_V2, R_M0, 0xFFFFF000)     # va page
    a.sub(R_V3, R_V0, R_V2)            # addend
    a.or_(R_V4, R_V2, R4_SKEY)         # tag
    a.shri(R_V5, R_M0, 10)
    a.andl(R_V5, R_V5, 0x3FFC)
    a.testi(R_V1, 1)
    a.br_cc(CC_E, "tf_dev")
    a.testi(R_M1, ACC_CODE)
    a.br_cc(CC_NE, "tf_ins_i")
    a.add(R_TMP2, R_V5, R4_RTAG)
    a.st32_cms(R_TMP2, R_V4)
    a.add(R_TMP2, R_V5, R4_RADD)
    a.st32_cms(R_TMP2, R_V3)
    a.br("tf_ins_w")
    a.label("tf_ins_i")
    a.add(R_TMP2, R_V5, R4_ITAG)
    a.st32_cms(R_TMP2, R_V4)
    a.add(R_TMP2, R_V5, R4_IADD)
    a.st32_cms(R_TMP2, R_V3)
    a.label("tf_ins_w")
    a.testi(R_M1, ACC_CODE)
    a.br_cc(CC_NE, "tf_direct")
    a.testi(R_V1, 2)
    a.br_cc(CC_E, "tf_direct")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "tf_direct")
    if a.JIT:
        from m68k040_jit import emit_jit_tlbfill_hook

        emit_jit_tlbfill_hook(a)
    a.add(R_TMP2, R_V5, R4_WTAG)
    a.st32_cms(R_TMP2, R_V4)
    a.add(R_TMP2, R_V5, R4_WADD)
    a.st32_cms(R_TMP2, R_V3)
    a.br("tf_direct")
    a.label("tf_dev")                  # no host page: a device page's translation is remembered
    a.shri(R_TMP2, R_M2, 28)
    a.cmpi(R_TMP2, 5)
    a.br_cc(CC_NE, "tf_direct")
    a.testi(R_M1, ACC_CODE)
    a.br_cc(CC_NE, "tf_direct")
    a.sub(R_V3, R_M2, R_M0)
    a.testi(R_M1, ACC_WRITE)
    a.br_cc(CC_E, "tf_dev_r")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "tf_direct")
    a.ori(R_V4, R_V4, TLB_DEV_W)
    a.add(R_TMP2, R_V5, R4_WTAG)
    a.st32_cms(R_TMP2, R_V4)
    a.add(R_TMP2, R_V5, R4_WADD)
    a.st32_cms(R_TMP2, R_V3)
    a.br("tf_direct")
    a.label("tf_dev_r")
    a.ori(R_V4, R_V4, TLB_DEV_R)
    a.add(R_TMP2, R_V5, R4_RTAG)
    a.st32_cms(R_TMP2, R_V4)
    a.add(R_TMP2, R_V5, R4_RADD)
    a.st32_cms(R_TMP2, R_V3)
    a.label("tf_direct")
    # direct for this access: write -> (flags & 2) && wflag ; read/code -> flags & 1
    a.addi(R_V2, 63, 0)
    a.testi(R_M1, ACC_WRITE)
    a.br_cc(CC_NE, "tf_dw")
    a.andi(R_V2, R_V1, 1)
    a.br("tf_out")
    a.label("tf_dw")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "tf_out")
    a.andi(R_V2, R_V1, 2)
    a.label("tf_out")
    a.mov(R_V1, R_V0)                  # host page base
    a.mov(R_V0, R_M2)                  # pa
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    if a.JIT:
        emit_phase(a, PH_WALK, pop=True, regs=(R_V3, R_V4, R_V5, R_TMP2))
    a.pop_lr_ret()

    # --- mmu_translate(R_A0 = va, R_A1 = acc) -> R_V0 = status (0 ok), R_V1 = pa, R_V2 = mmusr, R_V3 = wflag ---
    # Supervisor/user from R4_SKEY. ACC_PTEST: ignore TC.E (QEMU semantics), accumulate MMUSR.
    a.label("mmu_translate")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    a.mov(R_M0, R_A0)                  # va
    a.mov(R_M1, R_A1)                  # acc
    a.addi(R_M5, 63, 0)                # mmusr
    a.addi(R_M4, 63, 0)                # accumulated WP from root/pointer
    a.testi(R_M1, ACC_PTEST)
    a.br_cc(CC_NE, "mt_tt")
    a.ld_st(R_V0, OFF4_TC)
    a.testl(R_V0, 0x8000)
    a.br_cc(CC_NE, "mt_tt")
    # MMU disabled: identity, writable
    a.mov(R_V1, R_M0)
    a.addi(R_V3, 63, 1)
    a.br("mt_ok")

    a.label("mt_tt")
    for i in range(2):
        a.testi(R_M1, ACC_CODE)
        a.br_cc(CC_NE, f"mt_tt{i}_i")
        a.ld_st(R_V2, OFF4_DTT0 + 4 * i)
        a.br(f"mt_tt{i}_go")
        a.label(f"mt_tt{i}_i")
        a.ld_st(R_V2, OFF4_ITT0 + 4 * i)
        a.label(f"mt_tt{i}_go")
        nxt = f"mt_tt{i}_no"
        a.testl(R_V2, 0x8000)
        a.br_cc(CC_E, nxt)
        a.andl(R_V3, R_V2, 0x6000)
        a.cmpi(R_V3, 0)
        a.br_cc(CC_NE, f"mt_tt{i}_s")
        _skey_s(a)               # user-only
        a.br_cc(CC_NE, nxt)
        a.br(f"mt_tt{i}_addr")
        a.label(f"mt_tt{i}_s")
        a.cmpl(R_V3, 0x2000)
        a.br_cc(CC_NE, f"mt_tt{i}_addr")
        _skey_s(a)               # super-only
        a.br_cc(CC_E, nxt)
        a.label(f"mt_tt{i}_addr")
        a.shli(R_V4, R_V2, 8)
        a.andl(R_V4, R_V4, 0xFF000000)   # ignored address bits
        a.xor(R_V5, R_V2, R_M0)
        a.andl(R_V5, R_V5, 0xFF000000)
        a.andn(R_V5, R_V5, R_V4)
        a.cmpi(R_V5, 0)
        a.br_cc(CC_NE, nxt)
        # transparent hit
        a.addi(R_M5, 63, 3)              # MMUSR T | R
        a.mov(R_V1, R_M0)
        a.addi(R_V3, 63, 1)
        a.testi(R_V2, 4)
        a.br_cc(CC_E, "mt_ok")
        a.addi(R_V3, 63, 0)
        a.testi(R_M1, ACC_WRITE)
        a.br_cc(CC_NE, "mt_fault")
        a.br("mt_ok")
        a.label(nxt)

    # --- table walk ---
    _skey_s(a)
    a.br_cc(CC_E, "mt_urp")
    a.ld_st(R_V0, OFF4_SRP)
    a.br("mt_root")
    a.label("mt_urp")
    a.ld_st(R_V0, OFF4_URP)
    a.label("mt_root")
    a.andl(R_V0, R_V0, 0xFFFFFE00)
    a.shri(R_V1, R_M0, 23)
    a.andl(R_V1, R_V1, 0x1FC)
    a.or_(R_M2, R_V0, R_V1)            # root entry address
    for lvl in ("root", "ptr"):
        a.mov(R_A0, R_M2)
        a.call("phys_r32")
        a.mov(R_M3, R_V0)                # descriptor
        a.testi(R_M3, 2)
        a.br_cc(CC_E, "mt_fault")
        a.testi(R_M3, 8)
        a.br_cc(CC_NE, f"mt_{lvl}_u")
        a.ori(R_M3, R_M3, 8)
        a.mov(R_A0, R_M2)
        a.mov(R_A1, R_M3)
        a.call("phys_w32")
        a.label(f"mt_{lvl}_u")
        a.testi(R_M3, 4)
        a.br_cc(CC_E, f"mt_{lvl}_nwp")
        a.addi(R_M4, 63, 1)
        a.ori(R_M5, R_M5, 4)             # MMUSR WP
        a.testi(R_M1, ACC_WRITE)
        a.br_cc(CC_NE, "mt_fault")
        a.label(f"mt_{lvl}_nwp")
        if lvl == "root":
            a.andl(R_V0, R_M3, 0xFFFFFE00)
            a.shri(R_V1, R_M0, 16)
            a.andl(R_V1, R_V1, 0x1FC)
            a.or_(R_M2, R_V0, R_V1)
    # page level
    a.ld_st(R_V2, OFF4_TC)
    a.testl(R_V2, 0x4000)
    a.br_cc(CC_NE, "mt_pg8k")
    a.andl(R_V0, R_M3, 0xFFFFFF00)
    a.shri(R_V1, R_M0, 10)
    a.andl(R_V1, R_V1, 0xFC)
    a.br("mt_pg")
    a.label("mt_pg8k")
    a.andl(R_V0, R_M3, 0xFFFFFF80)
    a.shri(R_V1, R_M0, 11)
    a.andl(R_V1, R_V1, 0x7C)
    a.label("mt_pg")
    a.or_(R_M2, R_V0, R_V1)
    a.mov(R_A0, R_M2)
    a.call("phys_r32")
    a.mov(R_M3, R_V0)
    a.andi(R_V1, R_M3, 3)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "mt_fault")
    a.cmpi(R_V1, 2)
    a.br_cc(CC_NE, "mt_pd")
    a.andl(R_M2, R_M3, 0xFFFFFFFC)     # indirect: descriptor address
    a.mov(R_A0, R_M2)
    a.call("phys_r32")
    a.mov(R_M3, R_V0)
    a.label("mt_pd")
    # U/M update
    a.testi(R_M1, ACC_WRITE)
    a.br_cc(CC_E, "mt_pd_rd")
    a.testi(R_M3, 4)
    a.br_cc(CC_E, "mt_pd_wr")
    a.testi(R_M3, 8)
    a.br_cc(CC_NE, "mt_pd_done")
    a.ori(R_M3, R_M3, 8)
    a.br("mt_pd_store")
    a.label("mt_pd_wr")
    a.andi(R_V1, R_M3, 0x18)
    a.cmpi(R_V1, 0x18)
    a.br_cc(CC_E, "mt_pd_done")
    a.ori(R_M3, R_M3, 0x18)
    a.br("mt_pd_store")
    a.label("mt_pd_rd")
    a.testi(R_M3, 8)
    a.br_cc(CC_NE, "mt_pd_done")
    a.ori(R_M3, R_M3, 8)
    a.label("mt_pd_store")
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.call("phys_w32")
    a.label("mt_pd_done")
    # pa
    a.ld_st(R_V2, OFF4_TC)
    a.testl(R_V2, 0x4000)
    a.br_cc(CC_NE, "mt_pa8k")
    a.andl(R_V0, R_M3, 0xFFFFF000)
    a.andl(R_V1, R_M0, 0x00000FFF)
    a.br("mt_pa")
    a.label("mt_pa8k")
    a.andl(R_V0, R_M3, 0xFFFFE000)
    a.andl(R_V1, R_M0, 0x00001FFF)
    a.label("mt_pa")
    a.or_(R_M2, R_V0, R_V1)            # pa
    # MMUSR: desc & (G|U1|U0|S|CM|M|WP) | pa & 0xFFFFF000 | R
    a.andl(R_V0, R_M3, 0x7F4)
    a.or_(R_M5, R_M5, R_V0)
    a.andl(R_V0, R_M2, 0xFFFFF000)
    a.or_(R_M5, R_M5, R_V0)
    a.ori(R_M5, R_M5, 1)
    # WP / S checks
    a.testi(R_M3, 4)
    a.br_cc(CC_E, "mt_pnwp")
    a.addi(R_M4, 63, 1)
    a.testi(R_M1, ACC_WRITE)
    a.br_cc(CC_NE, "mt_fault")
    a.label("mt_pnwp")
    a.testl(R_M3, 0x80)
    a.br_cc(CC_E, "mt_pns")
    _skey_s(a)
    a.br_cc(CC_E, "mt_fault")
    a.label("mt_pns")
    # wflag = !wp && (M set)
    a.addi(R_V3, 63, 0)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "mt_wf")
    a.testi(R_M3, 0x10)
    a.br_cc(CC_E, "mt_wf")
    a.addi(R_V3, 63, 1)
    a.label("mt_wf")
    a.mov(R_V1, R_M2)

    a.label("mt_ok")
    a.addi(R_V0, 63, 0)
    a.br("mt_ret")
    a.label("mt_fault")
    a.addi(R_V0, 63, 1)
    a.label("mt_ret")
    a.mov(R_V2, R_M5)
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()


# =============================================================================
# Exceptions, faults, SR/stack switching, push/pop, undo log
# =============================================================================


def _sp_slot_off(a: M68k040Asm, dst: int, sr: int, tag: str) -> None:
    """dst = state offset of the A7 slot selected by (S, M) in `sr`."""
    a.movl(dst, OFF4_USP)
    a.testl(sr, 0x2000)
    a.br_cc(CC_E, f"{tag}_d")
    a.movl(dst, OFF4_ISP)
    a.testl(sr, 0x1000)
    a.br_cc(CC_E, f"{tag}_d")
    a.movl(dst, OFF4_MSP)
    a.label(f"{tag}_d")


def emit_040_exceptions(a: M68k040Asm) -> None:
    # --- set_sr(R_A0 = new SR) — 040: T1 T0 S M IPL XNZVC; switches A7 between USP/ISP/MSP ---
    a.label("set_sr")
    a.andl(R_V0, R_A0, 0xF71F)
    a.xor(R_V1, R_SR, R_V0)
    a.testl(R_V1, 0x3000)
    a.br_cc(CC_E, "ssr_noswap")
    _sp_slot_off(a, R_V2, R_SR, "ssr_o")
    a.ld_st(R_V3, OFF_A0 + 28)
    _st_state_reg(a, R_V2, R_V3)
    _sp_slot_off(a, R_V2, R_V0, "ssr_n")
    _ld_state_reg(a, R_V3, R_V2)
    a.st_st(OFF_A0 + 28, R_V3)
    a.label("ssr_noswap")
    a.testl(R_V1, 0x2000)
    a.br_cc(CC_E, "ssr_nos")
    a.movl(R4_FKEY, TLB_INVALID)
    a.label("ssr_nos")
    a.testl(R_V1, 0x0700)
    a.br_cc(CC_E, "ssr_noipl")
    _set_tick_1(a)                     # re-evaluate pending interrupts at next boundary
    a.label("ssr_noipl")
    a.mov(R_SR, R_V0)
    a.shri(R_V2, R_SR, 2)
    a.andl(R4_SKEY, R_V2, SKEY_SUPER)
    _skey_gen(a)
    _hwt_key(a)
    a.ret()

    # --- skey_sync() — recompute R4_SKEY from SR (after MOVES or a fault) ---
    a.label("skey_sync")
    a.shri(R_V2, R_SR, 2)
    a.andl(R4_SKEY, R_V2, SKEY_SUPER)
    _skey_gen(a)
    _hwt_key(a)
    a.ret()

    # --- push16/push32(R_A0 = val), pop16/pop32() -> R_V0: restartable (memory first, then A7) ---
    for bits in (16, 32):
        n = bits // 8
        a.label(f"push{bits}")
        a.push_lr(R_LR)
        a.ld_st(R_V1, OFF_A0 + 28)
        a.addi(R_V1, R_V1, -n)
        a.push(R_V1)
        a.mov(R_A1, R_A0)
        a.mov(R_A0, R_V1)
        a.call(f"mem_w{bits}")
        a.pop(R_V1)
        a.st_st(OFF_A0 + 28, R_V1)
        a.pop_lr_ret()

        a.label(f"pop{bits}")
        a.push_lr(R_LR)
        a.ld_st(R_A0, OFF_A0 + 28)
        a.call(f"mem_r{bits}")
        a.ld_st(R_V1, OFF_A0 + 28)
        a.addi(R_V1, R_V1, n)
        a.st_st(OFF_A0 + 28, R_V1)
        a.pop_lr_ret()

    # --- undo_log(R_A0 = state offset of register, R_A1 = old value) — leaf, clobbers TMP/TMP2 ---
    a.label("undo_log")
    a.addl(R_TMP2, R_STATE, OFF4_UNDO)
    a.shladd(R_TMP2, R4_UNDO, R_TMP2, 3)
    a.st32_cms(R_TMP2, R_A0)
    a.addi(R_TMP2, R_TMP2, 4)
    a.st32_cms(R_TMP2, R_A1)
    a.addi(R4_UNDO, R4_UNDO, 1)
    a.ret()

    # --- undo_rollback() — restores logged registers, CCR and PC of the current instruction ---
    a.label("undo_rollback")
    a.label("urb_lp")
    a.cmpi(R4_UNDO, 0)
    a.br_cc(CC_E, "urb_done")
    a.addi(R4_UNDO, R4_UNDO, -1)
    a.addl(R_V0, R_STATE, OFF4_UNDO)
    a.shladd(R_V0, R4_UNDO, R_V0, 3)
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V0, R_V0, 4)
    a.ld32_cms(R_V2, R_V0)
    _st_state_reg(a, R_V1, R_V2)
    a.br("urb_lp")
    a.label("urb_done")
    a.andl(R_SR, R_SR, 0xFFE0)
    a.andl(R_V0, R4_SR0, 0x1F)
    a.or_(R_SR, R_SR, R_V0)
    a.mov(R_PC, R4_IPC)
    a.ret()

    # --- exc_build(R_A0 = vector, R_A1 = stacked PC, R_A2 = format) ---
    # format 2/3: address = [OFF4_EXC_ADDR]; 4: + PC2 = [OFF4_EXC_PC2]; 7: FA/SSW from OFF4_FLT_*.
    a.label("exc_build")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    a.mov(R_M2, R_A2)
    a.mov(R_M3, R_SR)                  # old SR
    a.ld_st(R_V0, OFF4_IN_EXC)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "double_fault")
    a.addi(R_V0, 63, 1)
    a.st_st(OFF4_IN_EXC, R_V0)
    a.orl(R_A0, R_SR, 0x2000)
    a.andl(R_A0, R_A0, 0x3FFF)         # S=1, T1=T0=0 (M unchanged)
    a.call("set_sr")
    a.cmpi(R_M2, 7)
    a.br_cc(CC_NE, "eb_f4")
    # format $7 (access error): PD3..PD0, WB1A/D, WB2A/D, WB3D = 0; WB3A = FA (QEMU); FA; WBnS=0; SSW; EA
    for _ in range(8):
        a.addi(R_A0, 63, 0)
        a.call("push32")
    a.ld_st(R_A0, OFF4_FLT_FA)
    a.call("push32")                   # WB3A
    a.ld_st(R_A0, OFF4_FLT_FA)
    a.call("push32")                   # FA
    for _ in range(3):
        a.addi(R_A0, 63, 0)
        a.call("push16")               # WB1S, WB2S, WB3S
    a.ld_st(R_A0, OFF4_FLT_SSW)
    a.call("push16")
    a.ld_st(R_A0, OFF4_FLT_FA)
    a.call("push32")                   # EA
    a.br("eb_common")
    a.label("eb_f4")
    a.cmpi(R_M2, 4)
    a.br_cc(CC_NE, "eb_f2")
    a.ld_st(R_A0, OFF4_EXC_PC2)
    a.call("push32")
    a.ld_st(R_A0, OFF4_EXC_ADDR)
    a.call("push32")
    a.br("eb_common")
    a.label("eb_f2")
    a.cmpi(R_M2, 2)
    a.br_cc(CC_E, "eb_f2a")
    a.cmpi(R_M2, 3)
    a.br_cc(CC_NE, "eb_common")
    a.label("eb_f2a")
    a.ld_st(R_A0, OFF4_EXC_ADDR)
    a.call("push32")
    a.label("eb_common")
    a.shli(R_A0, R_M2, 12)
    a.shli(R_V0, R_M0, 2)
    a.or_(R_A0, R_A0, R_V0)
    a.call("push16")
    a.mov(R_A0, R_M1)
    a.call("push32")
    a.mov(R_A0, R_M3)
    a.call("push16")
    a.ld_st(R_V0, OFF4_VBR)
    a.shli(R_A0, R_M0, 2)
    a.add(R_A0, R_A0, R_V0)
    a.call("mem_r32")
    a.mov(R_PC, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF4_IN_EXC, R_V0)
    a.st_st(OFF_HALTED, R_V0)
    a.ld_st(R_V0, OFF_EXC_COUNT)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_EXC_COUNT, R_V0)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- take_exception(R_A0 = vector, R_A1 = stacked PC) — 68000-compatible entry point ---
    # 040 frame format: $2 (address = this instruction) for CHK/CHK2 (6), DIV0 (5), TRAPcc/
    # TRAPV (7) and trace (9); $0 otherwise.
    a.label("take_exception")
    a.addi(R_A2, 63, 0)
    a.cmpi(R_A0, 5)
    a.br_cc(CC_B, "exc_build")
    a.cmpi(R_A0, 7)
    a.br_cc(CC_BE, "te_f2")
    a.cmpi(R_A0, 9)
    a.br_cc(CC_NE, "exc_build")
    a.label("te_f2")
    a.st_st(OFF4_EXC_ADDR, R4_IPC)
    a.addi(R_A2, 63, 2)
    a.br("exc_build")

    # --- exc_abort(R_A0 = vector, R_A1 = format) — abandon the current instruction (any native
    # call depth), roll back, stack the exception with PC = instruction address ---
    a.label("exc_abort")
    a.movl(R_SP, M040_STACK_TOP)
    a.push(R_A0)
    a.push(R_A1)
    a.call("undo_rollback")
    a.call("skey_sync")
    a.pop(R_A2)
    a.pop(R_A0)
    a.mov(R_A1, R4_IPC)
    a.call("exc_build")
    a.br("main_loop")

    a.label("illegal_abort")
    a.addi(R_A0, 63, 4)
    a.addi(R_A1, 63, 0)
    a.br("exc_abort")

    a.label("priv_abort")
    a.addi(R_A0, 63, 8)
    a.addi(R_A1, 63, 0)
    a.br("exc_abort")

    a.label("linef_abort")
    a.addi(R_A0, 63, 11)
    a.addi(R_A1, 63, 0)
    a.br("exc_abort")

    # --- addr_error_pc — odd PC instruction fetch: format $2, address = PC ---
    a.label("addr_error_pc")
    a.movl(R_SP, M040_STACK_TOP)
    a.mov(R4_IPC, R_PC)
    a.call("undo_rollback")
    a.st_st(OFF4_EXC_ADDR, R_PC)
    a.addi(R_A0, 63, 3)
    a.mov(R_A1, R_PC)
    a.addi(R_A2, 63, 2)
    a.call("exc_build")
    a.br("main_loop")

    # --- bus_error_raise (platform, R_A0 = paddr, R_A1 = is_write | size<<1) / access_fault ---
    a.label("bus_error_raise")
    a.andl(R4_FSSW, R4_FSSW, ~SSW_ATC & MASK32)
    a.ld_st(R_V0, OFF4_BUS_ERRORS)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF4_BUS_ERRORS, R_V0)
    a.br("fault_common")
    a.label("access_fault")
    a.orl(R4_FSSW, R4_FSSW, SSW_ATC)
    a.label("fault_common")
    a.movl(R_SP, M040_STACK_TOP)
    a.st_st(OFF4_FLT_FA, R4_FA)
    a.st_st(OFF4_FLT_SSW, R4_FSSW)
    a.ld_st(R_V0, OFF4_ACCESS_FAULTS)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF4_ACCESS_FAULTS, R_V0)
    a.ld_st(R_V0, OFF4_IN_EXC)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "double_fault")
    a.call("undo_rollback")
    a.call("skey_sync")
    a.addi(R_A0, 63, 2)
    a.mov(R_A1, R4_IPC)
    a.addi(R_A2, 63, 7)
    a.call("exc_build")
    a.br("main_loop")

    a.label("double_fault")
    a.movl(R_SP, M040_STACK_TOP)
    emit_stop_hook(a, sys.modules[__name__], KIND_DOUBLE_FAULT)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF4_DOUBLE_FAULT, R_V0)
    a.emit_com1_lit_str("M68K:DOUBLEFAULT FA=")
    a.ld_st(R_A0, OFF4_FLT_FA)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" IPC=")
    a.mov(R_A0, R4_IPC)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.br("done_report")

    # --- deliver_irq(R_A0 = level 1..7) — autovector 24+level; M=1 -> format $0 on MSP + $1 on ISP ---
    a.label("deliver_irq")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M3)
    a.mov(R_M0, R_A0)
    a.mov(R_M3, R_SR)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF4_IN_EXC, R_V0)
    a.andl(R_A0, R_SR, 0x38FF)         # clear T1, T0, IPL
    a.shli(R_V0, R_M0, 8)
    a.or_(R_A0, R_A0, R_V0)
    a.orl(R_A0, R_A0, 0x2000)
    a.call("set_sr")
    a.addi(R_M1, R_M0, 24)
    a.shli(R_M1, R_M1, 2)              # vector offset
    a.mov(R_A0, R_M1)
    a.call("push16")
    a.mov(R_A0, R_PC)
    a.call("push32")
    a.mov(R_A0, R_M3)
    a.call("push16")
    a.testl(R_M3, 0x1000)
    a.br_cc(CC_E, "dirq_vec")
    # throwaway frame on the interrupt stack
    a.mov(R_M3, R_SR)
    a.andl(R_A0, R_SR, 0xEFFF)
    a.call("set_sr")
    a.orl(R_A0, R_M1, 0x1000)
    a.call("push16")
    a.mov(R_A0, R_PC)
    a.call("push32")
    a.mov(R_A0, R_M3)
    a.call("push16")
    a.label("dirq_vec")
    a.ld_st(R_V0, OFF4_VBR)
    a.add(R_A0, R_V0, R_M1)
    a.call("mem_r32")
    a.mov(R_PC, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF4_IN_EXC, R_V0)
    a.st_st(OFF_HALTED, R_V0)
    a.pop(R_M3)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- RTE (040): formats $0,$1(throwaway),$2,$3,$4,$7; else format error (vector 14) ---
    a.label("op4_rte040")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.label("rte_again")
    a.ld_st(R_T0, OFF_A0 + 28)
    a.mov(R_A0, R_T0)
    a.call("mem_r16")
    a.mov(R_T1, R_V0)                  # SR
    a.addi(R_A0, R_T0, 2)
    a.call("mem_r32")
    a.mov(R_T2, R_V0)                  # PC
    a.addi(R_A0, R_T0, 6)
    a.call("mem_r16")
    a.shri(R_T3, R_V0, 12)             # format
    a.addi(R_T4, 63, 8)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_E, "rte_go")
    a.cmpi(R_T3, 1)
    a.br_cc(CC_NE, "rte_f2")
    a.addi(R_T0, R_T0, 8)
    a.st_st(OFF_A0 + 28, R_T0)
    a.mov(R_A0, R_T1)
    a.call("set_sr")
    a.br("rte_again")
    a.label("rte_f2")
    a.addi(R_T4, 63, 12)
    a.cmpi(R_T3, 2)
    a.br_cc(CC_E, "rte_go")
    a.cmpi(R_T3, 3)
    a.br_cc(CC_E, "rte_go")
    a.addi(R_T4, 63, 16)
    a.cmpi(R_T3, 4)
    a.br_cc(CC_E, "rte_go")
    a.addi(R_T4, 63, 60)
    a.cmpi(R_T3, 7)
    a.br_cc(CC_E, "rte_go")
    a.addi(R_A0, 63, 14)               # format error
    a.addi(R_A1, 63, 0)
    a.br("exc_abort")
    a.label("rte_go")
    a.add(R_T0, R_T0, R_T4)
    a.st_st(OFF_A0 + 28, R_T0)
    a.mov(R_A0, R_T1)
    a.call("set_sr")
    a.mov(R_PC, R_T2)
    a.br("main_loop")


# =============================================================================
# Effective address decode (020+/040: scaled index, full extension words, memory indirect)
# =============================================================================


def emit_040_ea(a: M68k040Asm) -> None:
    # --- ea_decode(R_A0 = mode, R_A1 = reg, R_A2 = size 1/2/4) -> R_EA_KIND, R_EA_ADDR, R_EA_VAL ---
    # Preserves R_T*, R_M*, R_F*, R_INSN, R_OP_SZ. (An)+ / -(An) updates are undo-logged.
    a.label("ea_decode")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    a.mov(R_M2, R_A2)
    a.cmpi(R_M0, 2)
    a.br_cc(CC_E, "ead_m2")
    a.br_cc(CC_A, "ead_hi")
    a.mov(R_EA_KIND, R_M0)             # mode 0 -> kind 0 (Dn), mode 1 -> kind 1 (An)
    a.mov(R_EA_ADDR, R_M1)
    a.br("ead_done")

    a.label("ead_m2")
    a.addi(R_EA_KIND, 63, 2)
    a.read_a(R_EA_ADDR, R_M1)
    a.br("ead_done")

    a.label("ead_hi")
    a.cmpi(R_M0, 5)
    a.br_cc(CC_E, "ead_m5")
    a.br_cc(CC_A, "ead_67")
    a.addi(R_EA_KIND, 63, 2)
    # (An)+ / -(An): step = size, A7 byte step = 2
    a.mov(R_V0, R_M2)
    a.cmpi(R_M1, 7)
    a.br_cc(CC_NE, "ead_step")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ead_step")
    a.addi(R_V0, 63, 2)
    a.label("ead_step")
    a.read_a(R_V1, R_M1)               # old An
    a.cmpi(R_M0, 3)
    a.br_cc(CC_NE, "ead_m4")
    a.mov(R_EA_ADDR, R_V1)
    a.add(R_V2, R_V1, R_V0)
    a.br("ead_wr_an")
    a.label("ead_m4")
    a.sub(R_EA_ADDR, R_V1, R_V0)
    a.mov(R_V2, R_EA_ADDR)
    a.label("ead_wr_an")
    a.addi(R_A0, R_M1, 8)
    a.shli(R_A0, R_A0, 2)
    a.mov(R_A1, R_V1)
    a.push(R_V2)
    a.call("undo_log")
    a.pop(R_V2)
    a.write_a(R_M1, R_V2)
    a.br("ead_done")

    a.label("ead_m5")
    a.addi(R_EA_KIND, 63, 2)
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.read_a(R_V1, R_M1)
    a.add(R_EA_ADDR, R_V1, R_V0)
    a.br("ead_done")

    a.label("ead_67")
    a.addi(R_EA_KIND, 63, 2)
    a.cmpi(R_M0, 6)
    a.br_cc(CC_NE, "ead_m7")
    a.read_a(R_M0, R_M1)               # base = An
    a.call("ea_index040")
    a.br("ead_done")

    a.label("ead_m7")
    a.cmpi(R_M1, 1)
    a.br_cc(CC_E, "ead_abs_l")
    a.br_cc(CC_A, "ead_7_2")
    a.call("fetch16")                  # (xxx).W
    a.sext16(R_EA_ADDR, R_V0)
    a.br("ead_done")
    a.label("ead_abs_l")
    a.call("fetch32")
    a.mov(R_EA_ADDR, R_V0)
    a.br("ead_done")
    a.label("ead_7_2")
    a.cmpi(R_M1, 3)
    a.br_cc(CC_E, "ead_7_3")
    a.br_cc(CC_A, "ead_7_4")
    a.mov(R_M0, R_PC)                  # (d16, PC)
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.add(R_EA_ADDR, R_M0, R_V0)
    a.br("ead_done")
    a.label("ead_7_3")
    a.mov(R_M0, R_PC)                  # (PC, Xn): base = address of extension word
    a.call("ea_index040")
    a.br("ead_done")
    a.label("ead_7_4")
    a.cmpi(R_M1, 4)
    a.br_cc(CC_NE, "illegal_abort")
    a.addi(R_EA_KIND, 63, 3)           # #imm
    a.cmpi(R_M2, 4)
    a.br_cc(CC_E, "ead_imm32")
    a.call("fetch16")
    a.cmpi(R_M2, 1)
    a.br_cc(CC_NE, "ead_imm16")
    a.andl(R_EA_VAL, R_V0, 0xFF)
    a.br("ead_done")
    a.label("ead_imm16")
    a.mov(R_EA_VAL, R_V0)
    a.br("ead_done")
    a.label("ead_imm32")
    a.call("fetch32")
    a.mov(R_EA_VAL, R_V0)

    a.label("ead_done")
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- ea_index040(R_M0 = base An/PC) -> R_EA_ADDR; brief (scaled) or full extension format ---
    # Clobbers R_M0, R_V*, R_A*; saves R_M3..R_M5.
    a.label("ea_index040")
    a.push_lr(R_LR)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    a.call("fetch16")
    a.mov(R_M3, R_V0)                  # extension word
    a.shri(R_V2, R_M3, 12)
    a.read_reg16(R_M4, R_V2)
    a.testl(R_M3, 0x0800)
    a.br_cc(CC_NE, "eix_l")
    a.sext16(R_M4, R_M4)
    a.label("eix_l")
    a.shri(R_V2, R_M3, 9)
    a.andi(R_V2, R_V2, 3)
    a.sll(R_M4, R_M4, R_V2)            # scaled index
    a.testl(R_M3, 0x0100)
    a.br_cc(CC_NE, "eix_full")
    a.sext8(R_V1, R_M3)
    a.add(R_EA_ADDR, R_M0, R_V1)
    a.add(R_EA_ADDR, R_EA_ADDR, R_M4)
    a.br("eix_ret")
    a.label("eix_full")
    a.testl(R_M3, 0x80)                # BS
    a.br_cc(CC_E, "eix_bs")
    a.addi(R_M0, 63, 0)
    a.label("eix_bs")
    a.testl(R_M3, 0x40)                # IS
    a.br_cc(CC_E, "eix_is")
    a.addi(R_M4, 63, 0)
    a.label("eix_is")
    a.shri(R_V2, R_M3, 4)
    a.andi(R_V2, R_V2, 3)              # BD size
    a.cmpi(R_V2, 2)
    a.br_cc(CC_B, "eix_bd_done")
    a.br_cc(CC_E, "eix_bd_w")
    a.call("fetch32")
    a.add(R_M0, R_M0, R_V0)
    a.br("eix_bd_done")
    a.label("eix_bd_w")
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.add(R_M0, R_M0, R_V0)
    a.label("eix_bd_done")
    a.andi(R_V2, R_M3, 7)              # I/IS
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "eix_mi")
    a.add(R_EA_ADDR, R_M0, R_M4)
    a.br("eix_ret")
    a.label("eix_mi")
    # outer displacement -> R_M5
    a.addi(R_M5, 63, 0)
    a.andi(R_V3, R_V2, 3)
    a.cmpi(R_V3, 2)
    a.br_cc(CC_B, "eix_od_done")
    a.br_cc(CC_E, "eix_od_w")
    a.call("fetch32")
    a.mov(R_M5, R_V0)
    a.br("eix_od_done")
    a.label("eix_od_w")
    a.call("fetch16")
    a.sext16(R_M5, R_V0)
    a.label("eix_od_done")
    a.testl(R_M3, 0x04)                # post-indexed?
    a.br_cc(CC_NE, "eix_post")
    a.add(R_A0, R_M0, R_M4)            # pre-indexed: [base + bd + index] + od
    a.call("mem_r32")
    a.add(R_EA_ADDR, R_V0, R_M5)
    a.br("eix_ret")
    a.label("eix_post")
    a.mov(R_A0, R_M0)                  # post-indexed: [base + bd] + index + od
    a.call("mem_r32")
    a.add(R_EA_ADDR, R_V0, R_M4)
    a.add(R_EA_ADDR, R_EA_ADDR, R_M5)
    a.label("eix_ret")
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop_lr_ret()


# =============================================================================
# Entry, main loop, interrupt polling, reporting
# =============================================================================


def emit_040_entry_and_loop(a: M68k040Asm) -> None:
    a.label("stage2_entry")
    a.movl(R_SP, M040_STACK_TOP)
    a.movl(R_STATE, M040_STATE_BASE)
    a.addi(R_RET_LO, 63, 0)
    a.addi(R_TICK, 63, 1)
    for r in (R4_UNDO, R4_IPC, R4_SR0, R4_FA, R4_FSSW, R4_X0, R4_X1):
        a.addi(r, 63, 0)
    a.movl(R4_ITAG, M040_TLB_ITAG)
    a.movl(R4_IADD, M040_TLB_IADD)
    a.movl(R4_RTAG, M040_TLB_RTAG)
    a.movl(R4_RADD, M040_TLB_RADD)
    a.movl(R4_WTAG, M040_TLB_WTAG)
    a.movl(R4_WADD, M040_TLB_WADD)
    a.movl(R4_SKEY, SKEY_SUPER)

    # Zero the CPU state block
    a.mov(R_T0, R_STATE)
    a.movl(R_T1, STATE_ZERO_BYTES // 4)
    a.addi(R_T2, 63, 0)
    a.label("e4_zero")
    a.st32_cms(R_T0, R_T2)
    a.addi(R_T0, R_T0, 4)
    a.addi(R_T1, R_T1, -1)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "e4_zero")
    a.call("fpu_reset")                # FP0-7 = NaN, FPCR/FPSR/FPIAR = 0, FPU constant tables

    # 64-byte boot config struct (shared with the 68000 build)
    a.movl(R_T0, MAC_CONFIG_GUEST_ADDR)
    a.ld32_phys(R_T1, R_T0)
    a.cmpl(R_T1, MAC_CONFIG_MAGIC)
    a.br_cc(CC_E, "e4_cfg_ok")
    a.emit_com1_lit_str("M68K:BADCFG\r\n")
    a.addi(R_A0, 63, 2)
    a.call("qemu_exit")
    a.label("e4_cfg_ok")
    a.addi(R_TMP, R_T0, 0x04)
    a.ld32_phys(R_MODE, R_TMP)         # platform-owned register; flat stub reads it
    a.addi(R_TMP, R_T0, 0x08)
    a.ld32_phys(R_T2, R_TMP)
    a.st_st(OFF_CFG_FLAGS, R_T2)
    a.emit_com1_lit_str("M68K:S2-040\r\n")
    a.addi(R_TMP, R_T0, 0x0C)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_MAX_INSNS, R_V0)
    a.addi(R_TMP, R_T0, 0x10)
    a.ld32_phys(R_V0, R_TMP)           # vbl_every -> poll interval (instructions)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "e4_poll_ok")
    a.movl(R_V0, 1000)
    a.label("e4_poll_ok")
    a.st_st(OFF4_POLL_EVERY, R_V0)
    a.st_st(OFF_VBL_EVERY, R_V0)
    a.addi(R_TMP, R_T0, 0x38)
    a.ld32_phys(R_T3, R_TMP)           # init_pc override
    a.addi(R_TMP, R_T0, 0x3C)
    a.ld32_phys(R_T4, R_TMP)           # init_sp override
    a.push(R_T3)
    a.push(R_T4)
    a.call("tlb_flush_all")
    a.call("platform_init")
    if a.JIT:
        a.call("hwt_init")                 # (before jit_init: its measurement builds run translated loads)
        a.call("jit_init")
    a.pop(R_T4)
    a.pop(R_T3)

    # 68040 reset: S=1, M=0, T=0, IPL=7; VBR=0; TC=0; ISP = [0], PC = [4]
    a.movl(R_SR, 0x2700)
    a.movl(R4_SKEY, SKEY_SUPER)
    _skey_gen(a)
    if a.JIT:
        a.call("hwt_sync")
    a.movl(R4_FKEY, TLB_INVALID)
    a.cmpi(R_T4, 0)
    a.br_cc(CC_NE, "e4_sp")
    a.addi(R_A0, 63, 0)
    a.call("phys_r32")
    a.mov(R_T4, R_V0)
    a.label("e4_sp")
    a.st_st(OFF_A0 + 28, R_T4)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "e4_pc")
    a.addi(R_A0, 63, 4)
    a.call("phys_r32")
    a.mov(R_T3, R_V0)
    a.label("e4_pc")
    a.mov(R_PC, R_T3)
    a.emit_com1_lit_str("M68K:GO PC=")
    a.mov(R_A0, R_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" SP=")
    a.ld_st(R_A0, OFF_A0 + 28)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.addi(R_TICK, 63, 1)

    # =========================================================================
    # Main loop: one countdown (R_TICK) gates all asynchronous work.
    # =========================================================================
    a.label("main_loop")
    a.addi(R_TICK, R_TICK, -1)
    a.cmpi(R_TICK, 0)
    a.br_cc(CC_LE, "ml_event")
    a.label("ml_exec")
    if a.JIT:
        from m68k040_jit import PH_INTERP, PH_POLL, emit_jit_dispatch, emit_phase

        emit_jit_dispatch(a)
        a.label("ml_exec_i")
        emit_phase(a, PH_INTERP)
    a.mov(R4_IPC, R_PC)
    a.mov(R4_SR0, R_SR)
    a.addi(R4_UNDO, 63, 0)
    a.addi(R_RET_LO, R_RET_LO, 1)
    a.andl(R_V1, R_PC, 0xFFFFF001)
    a.cmp(R_V1, R4_FKEY)
    a.br_cc(CC_NE, "ml_fetch_slow")
    a.add(R_V2, R_PC, R4_FADD)
    a.addi(R_PC, R_PC, 2)
    a.ld16_raw(R_V0, R_V2)
    a.bswap16_lo(R_INSN, R_V0)
    a.label("ml_dispatch")
    if a.JIT:
        from m68k040_jit import emit_jit_prof_hook

        emit_jit_prof_hook(a)              # debug builds only ($M68K040_JIT_PROF)
    a.shri(R_V0, R_INSN, 12)
    a.cmpi(R_V0, 8)
    a.br_cc(CC_AE, "d4_hi")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_AE, "d4_47")
    a.cmpi(R_V0, 2)
    a.br_cc(CC_E, "op_2j" if a.JIT else "op_2")
    a.br_cc(CC_A, "op_3")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "op_0")
    a.br("op_1")
    a.label("d4_47")
    a.cmpi(R_V0, 6)
    a.br_cc(CC_E, "op_6")
    a.br_cc(CC_A, "op_7")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "op_4")
    a.br("op_5")
    a.label("d4_hi")
    a.cmpi(R_V0, 12)
    a.br_cc(CC_AE, "d4_cf")
    a.cmpi(R_V0, 10)
    a.br_cc(CC_E, "op_A")
    a.br_cc(CC_A, "op_B")
    a.cmpi(R_V0, 8)
    a.br_cc(CC_E, "op_8")
    a.br("op_9")
    a.label("d4_cf")
    a.cmpi(R_V0, 14)
    a.br_cc(CC_E, "op_E")
    a.br_cc(CC_A, "op_F")
    a.cmpi(R_V0, 12)
    a.br_cc(CC_E, "op_C")
    a.br("op_D")

    a.label("ml_fetch_slow")
    a.call("fetch16")
    a.mov(R_INSN, R_V0)
    a.br("ml_dispatch")

    # --- Events: instruction budget, platform poll, interrupt delivery, STOP idle ---
    a.label("ml_event")
    if a.JIT:
        from m68k040_jit import JIT_TIME, OFF_J
        from m68k040_jit_bench import BENCH_SET

        if JIT_TIME and BENCH_SET == 3:    # boot-time replay of translated code
            a.ld_st(R_V0, OFF_J["RP_ON"])
            a.cmpi(R_V0, 0)
            a.br_cc(CC_NE, "jrp_back")
        emit_phase(a, PH_POLL)
    a.ld_st(R_TICK, OFF4_POLL_EVERY)
    a.ld_st(R_V0, OFF_MAX_INSNS)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ml_ev_poll")
    a.cmp(R_RET_LO, R_V0)
    a.br_cc(CC_AE, "done_report")
    a.label("ml_ev_poll")
    if a.JIT and JIT_TIME:
        a.call("jprobe_in")
    a.call("platform_poll")
    if a.JIT and JIT_TIME:
        a.call("jprobe_out")
    a.andi(R_V0, R_V0, 7)
    a.cmpi(R_V0, 7)                    # level 7 = NMI (not maskable)
    a.br_cc(CC_E, "ml_ev_irq")
    a.shri(R_V1, R_SR, 8)
    a.andi(R_V1, R_V1, 7)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_A, "ml_ev_irq")
    a.ld_st(R_V1, OFF_HALTED)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "ml_exec")
    a.br("ml_ev_poll")                 # STOPped: keep polling until an interrupt is deliverable
    a.label("ml_ev_irq")
    a.mov(R_A0, R_V0)
    a.call("deliver_irq")
    a.br("ml_exec")

    # =========================================================================
    # Reporting (flat STOP / instruction budget)
    # =========================================================================
    a.label("flat_stop_report")
    a.emit_com1_lit_str("M68K:STOP PC=")
    a.br("report_common")
    a.label("done_report")
    a.emit_com1_lit_str("M68K:DONE PC=")
    a.label("report_common")
    emit_stop_hook(a, sys.modules[__name__], KIND_STOP)
    a.mov(R_A0, R_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" SR=")
    a.mov(R_A0, R_SR)
    a.call("com1_hex32")
    for i in range(4):
        a.emit_com1_lit_str(f" D{i}=")
        a.ld_st(R_A0, OFF_D0 + 4 * i)
        a.call("com1_hex32")
    a.emit_com1_lit_str(" A7=")
    a.ld_st(R_A0, OFF_A0 + 28)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" RET=")
    a.mov(R_A0, R_RET_LO)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\nM68K:REGS")
    for i in range(4, 8):
        a.emit_com1_lit_str(f" D{i}=")
        a.ld_st(R_A0, OFF_D0 + 4 * i)
        a.call("com1_hex32")
    for i in range(7):
        a.emit_com1_lit_str(f" A{i}=")
        a.ld_st(R_A0, OFF_A0 + 4 * i)
        a.call("com1_hex32")
    a.emit_com1_lit_str("\r\nM68K:CTRL")
    # Store the active A7 into its slot so USP/ISP/MSP are all current
    _sp_slot_off(a, R_V2, R_SR, "rep_sp")
    a.ld_st(R_V3, OFF_A0 + 28)
    _st_state_reg(a, R_V2, R_V3)
    for name, off in (("USP", OFF4_USP), ("ISP", OFF4_ISP), ("MSP", OFF4_MSP), ("VBR", OFF4_VBR),
                      ("CACR", OFF4_CACR), ("TC", OFF4_TC), ("MMUSR", OFF4_MMUSR),
                      ("SFC", OFF4_SFC), ("DFC", OFF4_DFC), ("FPCR", OFF4_FPCR), ("FPSR", OFF4_FPSR),
                      ("FPIAR", OFF4_FPIAR), ("EXC", OFF_EXC_COUNT), ("AF", OFF4_ACCESS_FAULTS),
                      ("TLBM", OFF4_TLB_MISSES)):
        a.emit_com1_lit_str(f" {name}=")
        a.ld_st(R_A0, off)
        a.call("com1_hex32")
    a.emit_com1_lit_str("\r\nM68K:FP")
    for i in range(8):
        a.emit_com1_lit_str(" ")
        a.ld_st(R_A0, OFF4_FP0 + 16 * i + 8)
        a.call("com1_hex32")
        a.ld_st(R_A0, OFF4_FP0 + 16 * i + 4)
        a.call("com1_hex32")
        a.ld_st(R_A0, OFF4_FP0 + 16 * i)
        a.call("com1_hex32")
    # Memory window dump (big-endian words via the MMU-less physical path)
    a.ld_st(R_T1, OFF4_DUMP_LEN)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "rep_nodump")
    a.emit_com1_lit_str("\r\nM68K:MEM ")
    a.ld_st(R_T0, OFF4_DUMP_ADDR)
    a.mov(R_A0, R_T0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(":")
    a.label("rep_dump_lp")
    a.mov(R_A0, R_T0)
    a.call("phys_r32")
    a.mov(R_A0, R_V0)
    a.call("com1_hex32")
    a.addi(R_T0, R_T0, 4)
    a.addi(R_T1, R_T1, -4)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_G, "rep_dump_lp")
    a.label("rep_nodump")
    if a.JIT:
        from m68k040_jit import emit_jit_report

        emit_jit_report(a)
    a.emit_com1_lit_str("\r\nM68K:END\r\n")
    a.addi(R_A0, 63, 0)
    a.call("qemu_exit")


# =============================================================================
# Flat-mode platform stubs (no `platform_emit`): RAM at guest PA 0, bus error elsewhere
# =============================================================================


def emit_040_flat_platform(a: M68k040Asm) -> None:
    if a.JIT:
        a.label("op_2j")               # (emit_jit_copy_run: for the Quadra's disk port)
        a.br("op_2")
    a.label("hw_trap_report")          # (quadra_stage2_crash.py is part of the Quadra platform)
    a.br("qemu_halt_spin")
    # Optional second config block at MAC_CONFIG_GUEST_ADDR + 0x40:
    #   +0 magic "M040", +4 ram_size, +8 dump_addr, +0xC dump_len, +0x10 timer level, +0x14 timer period
    a.label("platform_init")
    a.movl(R_RAM, MAC_GUEST_RAM_BASE)
    a.movl(R_V0, FLAT_RAM_DEFAULT)
    a.st_st(OFF4_FLAT_RAM, R_V0)
    a.movl(R_V1, MAC_CONFIG_GUEST_ADDR + 0x40)
    a.ld32_phys(R_V2, R_V1)
    a.cmpl(R_V2, FLAT_CFG_MAGIC)
    a.br_cc(CC_NE, "fpi_done")
    a.addi(R_TMP, R_V1, 4)
    a.ld32_phys(R_V0, R_TMP)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "fpi_ram_def")
    a.cmpl(R_V0, FLAT_RAM_MAX)
    a.br_cc(CC_BE, "fpi_ram_ok")
    a.label("fpi_ram_def")
    a.movl(R_V0, FLAT_RAM_DEFAULT)
    a.label("fpi_ram_ok")
    a.st_st(OFF4_FLAT_RAM, R_V0)
    for off, st in ((8, OFF4_DUMP_ADDR), (12, OFF4_DUMP_LEN), (16, OFF4_FLAT_TLVL), (20, OFF4_FLAT_TPER)):
        a.addi(R_TMP, R_V1, off)
        a.ld32_phys(R_V0, R_TMP)
        a.st_st(st, R_V0)
    a.ld_st(R_V0, OFF4_FLAT_TPER)
    a.st_st(OFF4_FLAT_TCNT, R_V0)
    a.label("fpi_done")
    a.ret()

    # phys_map_page(R_A0 = page pa) -> R_V0 host, R_V1 flags
    a.label("phys_map_page")
    a.ld_st(R_V2, OFF4_FLAT_RAM)
    a.addi(R_V1, 63, 0)
    a.cmp(R_A0, R_V2)
    a.br_cc(CC_AE, "fpm_ret")
    a.add(R_V0, R_RAM, R_A0)
    a.addi(R_V1, 63, 3)
    a.label("fpm_ret")
    a.ret()

    def ram_check(lbl_mmio: str) -> None:
        a.ld_st(R_V2, OFF4_FLAT_RAM)
        a.cmp(R_A0, R_V2)
        a.br_cc(CC_AE, lbl_mmio)
        a.add(R_V3, R_RAM, R_A0)

    a.label("phys_r8")
    ram_check("fpr8_io")
    a.ld8_phys(R_V0, R_V3)
    a.ret()
    a.label("fpr8_io")
    a.addi(R_A1, 63, 1 << 1)
    a.br("fp_bus_err")

    a.label("phys_r16")
    ram_check("fpr16_io")
    a.ld16_raw(R_V0, R_V3)
    a.bswap16_lo(R_V0, R_V0)
    a.ret()
    a.label("fpr16_io")
    a.addi(R_A1, 63, 2 << 1)
    a.br("fp_bus_err")

    a.label("phys_r32")
    ram_check("fpr32_io")
    a.ld32_phys(R_V0, R_V3)
    a.bswap32(R_V0, R_V0)
    a.ret()
    a.label("fpr32_io")
    a.movl(R_V1, FLAT_MMIO_BASE + 0x0C)
    a.cmp(R_A0, R_V1)
    a.br_cc(CC_NE, "fpr32_be")
    a.mov(R_V0, R_RET_LO)              # retired instruction counter
    a.ret()
    a.label("fpr32_be")
    a.addi(R_A1, 63, 4 << 1)
    a.br("fp_bus_err")

    a.label("phys_w8")
    ram_check("fpw8_io")
    a.st8_guest(R_V3, R_A1)
    a.ret()
    a.label("fpw8_io")
    a.movl(R_V1, FLAT_MMIO_BASE)
    a.cmp(R_A0, R_V1)
    a.br_cc(CC_NE, "fpw8_ack")
    a.andl(R_A0, R_A1, 0xFF)
    a.br("com1_putc")
    a.label("fpw8_ack")
    a.movl(R_V1, FLAT_MMIO_BASE + 0x10)
    a.cmp(R_A0, R_V1)
    a.br_cc(CC_NE, "fpw8_be")
    a.addi(R_V0, 63, 0)
    a.st_st(OFF4_FLAT_TPEND, R_V0)
    a.ret()
    a.label("fpw8_be")
    a.addi(R_A1, 63, (1 << 1) | 1)
    a.br("fp_bus_err")

    a.label("phys_w16")
    ram_check("fpw16_io")
    a.bswap16_lo(R_V0, R_A1)
    a.st16_guest(R_V3, R_V0)
    a.ret()
    a.label("fpw16_io")
    a.addi(R_A1, 63, (2 << 1) | 1)
    a.br("fp_bus_err")

    a.label("phys_w32")
    ram_check("fpw32_io")
    a.bswap32(R_V0, R_A1)
    a.st32_guest(R_V3, R_V0)
    a.ret()
    a.label("fpw32_io")
    a.addi(R_A1, 63, (4 << 1) | 1)
    a.label("fp_bus_err")
    a.br("bus_error_raise")

    # platform_poll() -> R_V0 = level. Flat timer: every TPER polls assert TLVL until acked.
    # STOPped with nothing that could ever wake the CPU -> report and exit.
    a.label("platform_poll")
    a.ld_st(R_V2, OFF_HALTED)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "fpp_run")
    a.shri(R_V2, R_SR, 8)
    a.andi(R_V2, R_V2, 7)
    a.cmpi(R_V2, 7)
    a.br_cc(CC_E, "flat_stop_report")  # STOP #$27xx: nothing maskable can wake the CPU
    a.label("fpp_run")
    a.ld_st(R_V1, OFF4_FLAT_TLVL)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "fpp_none")
    a.ld_st(R_V2, OFF4_FLAT_TCNT)
    a.addi(R_V2, R_V2, -1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_G, "fpp_st")
    a.addi(R_V3, 63, 1)
    a.st_st(OFF4_FLAT_TPEND, R_V3)
    a.ld_st(R_V2, OFF4_FLAT_TPER)
    a.label("fpp_st")
    a.st_st(OFF4_FLAT_TCNT, R_V2)
    a.ld_st(R_V3, OFF4_FLAT_TPEND)
    a.addi(R_V0, 63, 0)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "fpp_ret")
    a.mov(R_V0, R_V1)
    a.label("fpp_ret")
    a.ret()
    a.label("fpp_none")
    a.ld_st(R_V2, OFF_HALTED)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "flat_stop_report")
    a.addi(R_V0, 63, 0)
    a.ret()


# =============================================================================
# 020+/040 integer instructions
# =============================================================================


def _sr_set_if(a: M68k040Asm, cond_branch_skip: int, bit: int, tag: str) -> None:
    """After a compare: if NOT `cond_branch_skip` then SR |= bit."""
    a.br_cc(cond_branch_skip, tag)
    a.ori(R_SR, R_SR, bit)
    a.label(tag)


def emit_040_int_helpers(a: M68k040Asm) -> None:
    # --- hw_mul64(R_A0 = x, R_A1 = y, R_A2 = signed?) -> R_V0 = lo, R_V1 = hi ---
    # TM5800 MMX IMULS/IMULUS via local5[8..9] + w30/w31 (sequence proven in rv32_stage2_cms).
    a.label("hw_mul64")
    a.st32_local5(8, R_A0)
    a.st32_local5(9, R_A1)
    a.fild_local5(30, 8)
    a.fild_local5(31, 9)
    a.cmpi(R_A2, 0)
    a.br_cc(CC_E, "hm_u")
    a.imuls(30, 30, 31)
    a.nop()
    a.nop()
    a.nop()
    a.nop()
    a.fist_local5(8, 30)
    a.ld32_local5(R_V0, 8)
    a.ld32_local5(R_V1, 9)
    a.ret()
    a.label("hm_u")
    a.imulus(30, 30, 31)
    a.nop()
    a.nop()
    a.nop()
    a.nop()
    a.fist_local5(8, 30)
    a.ld32_local5(R_V0, 8)
    a.ld32_local5(R_V1, 9)
    a.ret()

    # --- udiv64_32(R_A0 = hi, R_A1 = lo, R_A2 = den != 0) -> R_V0 = quot, R_V1 = rem, R_V2 = overflow ---
    a.label("udiv64_32")
    a.addi(R_V2, 63, 1)
    a.cmp(R_A0, R_A2)
    a.br_cc(CC_AE, "ud_ret")           # quotient >= 2^32
    a.mov(R_V1, R_A0)                  # rem
    a.mov(R_V0, R_A1)                  # quotient bits shift in
    a.movl(R_V5, 32)
    a.label("ud_lp")
    a.shri(R_V3, R_V1, 31)
    a.shli(R_V1, R_V1, 1)
    a.shri(R_V4, R_V0, 31)
    a.or_(R_V1, R_V1, R_V4)
    a.shli(R_V0, R_V0, 1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "ud_sub")
    a.cmp(R_V1, R_A2)
    a.br_cc(CC_B, "ud_next")
    a.label("ud_sub")
    a.sub(R_V1, R_V1, R_A2)
    a.ori(R_V0, R_V0, 1)
    a.label("ud_next")
    a.addi(R_V5, R_V5, -1)
    a.cmpi(R_V5, 0)
    a.br_cc(CC_NE, "ud_lp")
    a.addi(R_V2, 63, 0)
    a.label("ud_ret")
    a.ret()

    # --- rotl32(R_A0 = x, R_A1 = n 0..31) -> R_V0 ; rotr32 ---
    a.label("rotl32")
    a.andi(R_A1, R_A1, 31)
    a.sll(R_V0, R_A0, R_A1)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "rl_ret")
    a.addi(R_V1, 63, 32)
    a.sub(R_V1, R_V1, R_A1)
    a.srl(R_V1, R_A0, R_V1)
    a.or_(R_V0, R_V0, R_V1)
    a.label("rl_ret")
    a.ret()
    a.label("rotr32")
    a.andi(R_A1, R_A1, 31)
    a.srl(R_V0, R_A0, R_A1)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "rr_ret")
    a.addi(R_V1, 63, 32)
    a.sub(R_V1, R_V1, R_A1)
    a.sll(R_V1, R_A0, R_V1)
    a.or_(R_V0, R_V0, R_V1)
    a.label("rr_ret")
    a.ret()

    # --- set_nz32(R_A0 = val) — N/Z from 32-bit value, V=C=0, X kept (leaf) ---
    a.label("set_nz32")
    a.andl(R_SR, R_SR, 0xFFF0)
    a.cmpi(R_A0, 0)
    a.br_cc(CC_NE, "snz_nz")
    a.ori(R_SR, R_SR, 4)
    a.label("snz_nz")
    a.br_cc(CC_NS, "snz_ret")
    a.ori(R_SR, R_SR, 8)
    a.label("snz_ret")
    a.ret()


def emit_040_op4(a: M68k040Asm) -> None:
    # Pre-dispatch for 020+/040 encodings in line 4; everything else -> 68000 handler `op68_4`.
    a.label("op_4")
    a.andl(R_T0, R_INSN, 0x1C0)
    a.cmpl(R_T0, 0x100)
    a.br_cc(CC_E, "o4_chkl")
    a.cmpl(R_T0, 0x180)
    a.br_cc(CC_E, "o4_chkw")
    a.shri(R_T1, R_INSN, 8)
    a.andi(R_T1, R_T1, 15)
    a.cmpi(R_T1, 14)
    a.br_cc(CC_E, "o4_4e")
    a.cmpi(R_T1, 8)
    a.br_cc(CC_E, "o4_48")
    a.cmpi(R_T1, 12)
    a.br_cc(CC_E, "o4_4c")
    a.cmpi(R_T1, 9)
    a.br_cc(CC_E, "o4_49")
    a.cmpl(R_T0, 0xC0)
    a.br_cc(CC_NE, "op68_4")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "o4_move_from_sr")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_E, "o4_move_from_ccr")
    a.br("op68_4")

    # --- 0x4Exx ---
    a.label("o4_4e")
    a.cmpl(R_INSN, 0x4E75)
    a.br_cc(CC_E, "o4_rts")
    a.cmpl(R_INSN, 0x4E72)
    a.br_cc(CC_B, "op68_4")
    a.cmpl(R_INSN, 0x4E7B)
    a.br_cc(CC_A, "op68_4")
    a.cmpl(R_INSN, 0x4E73)
    a.br_cc(CC_E, "op4_rte040")
    a.cmpl(R_INSN, 0x4E72)
    a.br_cc(CC_E, "o4_stop")
    a.cmpl(R_INSN, 0x4E74)
    a.br_cc(CC_E, "o4_rtd")
    a.cmpl(R_INSN, 0x4E7A)
    a.br_cc(CC_AE, "o4_movec")
    a.cmpl(R_INSN, 0x4E78)
    a.br_cc(CC_AE, "illegal_abort")
    a.br("op68_4")                     # TRAPV, RTR

    a.label("o4_rts")
    a.call("pop32")
    a.mov(R_PC, R_V0)
    a.br("main_loop")

    a.label("o4_stop")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.call("fetch16")
    a.mov(R_A0, R_V0)
    a.call("set_sr")
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_HALTED, R_V0)
    _set_tick_1(a)
    a.br("main_loop")

    a.label("o4_rtd")
    a.call("fetch16")
    a.sext16(R_T2, R_V0)
    a.call("pop32")
    a.ld_st(R_V1, OFF_A0 + 28)
    a.add(R_V1, R_V1, R_T2)
    a.st_st(OFF_A0 + 28, R_V1)
    a.mov(R_PC, R_V0)
    a.br("main_loop")

    # --- MOVEC (0x4E7A: Rc -> Rn, 0x4E7B: Rn -> Rc) ---
    regs = (
        (0x000, OFF4_SFC, 7, False), (0x001, OFF4_DFC, 7, False), (0x002, OFF4_CACR, 0x80008000, False),
        (0x003, OFF4_TC, None, True), (0x004, OFF4_ITT0, None, True), (0x005, OFF4_ITT1, None, True),
        (0x006, OFF4_DTT0, None, True), (0x007, OFF4_DTT1, None, True),
        (0x800, OFF4_USP, None, False), (0x801, OFF4_VBR, None, False), (0x803, OFF4_MSP, None, False),
        (0x804, OFF4_ISP, None, False), (0x805, OFF4_MMUSR, None, False), (0x806, OFF4_URP, None, True),
        (0x807, OFF4_SRP, None, True),
    )
    a.label("o4_movec")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.call("fetch16")
    a.shri(R_T4, R_V0, 12)             # general register 0..15
    a.andl(R_T3, R_V0, 0xFFF)
    for code, off, mask, flush in regs:
        nxt = f"mc_n{code:x}"
        a.cmpl(R_T3, code)
        a.br_cc(CC_NE, nxt)
        a.movl(R_T5, off)
        a.testi(R_INSN, 1)
        a.br_cc(CC_E, "mc_read")
        a.read_reg16(R_T2, R_T4)
        if mask is not None:
            a.andl(R_T2, R_T2, mask)
        a.br("mc_wflush" if flush else "mc_write")
        a.label(nxt)
    a.br("illegal_abort")
    a.label("mc_read")
    _sp_slot_off(a, R_V1, R_SR, "mc_rs")
    a.cmp(R_T5, R_V1)
    a.br_cc(CC_NE, "mc_rd2")
    a.movl(R_T5, OFF_A0 + 28)          # active stack pointer lives in A7
    a.label("mc_rd2")
    _ld_state_reg(a, R_V0, R_T5)
    a.write_reg16(R_T4, R_V0)
    a.br("main_loop")
    a.label("mc_write")
    _sp_slot_off(a, R_V1, R_SR, "mc_ws")
    a.cmp(R_T5, R_V1)
    a.br_cc(CC_NE, "mc_wr2")
    a.movl(R_T5, OFF_A0 + 28)
    a.label("mc_wr2")
    _st_state_reg(a, R_T5, R_T2)
    a.br("main_loop")
    a.label("mc_wflush")
    _st_state_reg(a, R_T5, R_T2)
    a.call("tlb_flush_all")
    a.br("main_loop")

    # --- CHK.W / CHK.L (68040 flags as measured by QEMU: N = val<0, C per bounds; V/Z kept) ---
    a.label("o4_chkw")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.sext16(R_T1, R_V0)
    a.shri(R_T2, R_INSN, 9)
    a.andi(R_T2, R_T2, 7)
    a.read_d(R_T3, R_T2)
    a.sext16(R_T3, R_T3)
    a.br("o4_chk_go")
    a.label("o4_chkl")
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 4)
    a.call("ea_read")
    a.mov(R_T1, R_V0)
    a.shri(R_T2, R_INSN, 9)
    a.andi(R_T2, R_T2, 7)
    a.read_d(R_T3, R_T2)
    a.label("o4_chk_go")
    a.andl(R_SR, R_SR, 0xFFF6)
    a.cmpi(R_T3, 0)
    _sr_set_if(a, CC_GE, 8, "chk_n")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_L, "chk_ubneg")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_L, "chk_c")
    a.cmp(R_T3, R_T1)
    a.br_cc(CC_G, "chk_c")
    a.br("chk_test")
    a.label("chk_ubneg")
    a.cmp(R_T3, R_T1)
    a.br_cc(CC_LE, "chk_test")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_GE, "chk_test")
    a.label("chk_c")
    a.ori(R_SR, R_SR, 1)
    a.label("chk_test")
    a.cmpi(R_T3, 0)
    a.br_cc(CC_L, "chk_trap")
    a.cmp(R_T3, R_T1)
    a.br_cc(CC_LE, "main_loop")
    a.label("chk_trap")
    a.addi(R_A0, 63, 6)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")

    # --- 0x48xx: LINK.L (0x4808), BKPT (0x4848) ---
    a.label("o4_48")
    a.andl(R_T2, R_INSN, 0xFFF8)
    a.cmpl(R_T2, 0x4808)
    a.br_cc(CC_E, "o4_linkl")
    a.cmpl(R_T2, 0x4848)
    a.br_cc(CC_E, "illegal_abort")
    a.br("op68_4")
    a.label("o4_linkl")
    a.andi(R_T2, R_INSN, 7)
    a.call("fetch32")
    a.mov(R_T3, R_V0)
    a.read_a(R_A0, R_T2)
    a.call("push32")
    a.ld_st(R_T4, OFF_A0 + 28)
    a.write_a(R_T2, R_T4)
    a.add(R_T4, R_T4, R_T3)
    a.st_st(OFF_A0 + 28, R_T4)
    a.br("main_loop")

    # --- 0x49C0: EXTB.L ---
    a.label("o4_49")
    a.andl(R_T2, R_INSN, 0xFFF8)
    a.cmpl(R_T2, 0x49C0)
    a.br_cc(CC_NE, "op68_4")
    a.andi(R_T2, R_INSN, 7)
    a.read_d(R_T3, R_T2)
    a.sext8(R_T3, R_T3)
    a.write_d_full(R_T2, R_T3)
    a.mov(R_A0, R_T3)
    a.call("set_nz32")
    a.br("main_loop")

    # --- MOVE from SR (privileged on 68010+), MOVE from CCR ---
    a.label("o4_move_from_sr")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.mov(R_T2, R_SR)
    a.br("o4_mfs")
    a.label("o4_move_from_ccr")
    a.andi(R_T2, R_SR, 0x1F)
    a.label("o4_mfs")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.mov(R_A0, R_T2)
    a.addi(R_A1, 63, 2)
    a.call("ea_write")
    a.br("main_loop")

    # --- 0x4Cxx: MULx.L (0x4C00), DIVx.L (0x4C40); else MOVEM ---
    a.label("o4_4c")
    a.andl(R_T2, R_INSN, 0xFFC0)
    a.cmpl(R_T2, 0x4C00)
    a.br_cc(CC_E, "o4_mull")
    a.cmpl(R_T2, 0x4C40)
    a.br_cc(CC_E, "o4_divl")
    a.br("op68_4")

    a.label("o4_mull")
    a.call("fetch16")
    a.mov(R_T2, R_V0)
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 4)
    a.call("ea_read")
    a.mov(R_A1, R_V0)
    a.shri(R_T4, R_T2, 12)
    a.andi(R_T4, R_T4, 7)              # Dl
    a.read_d(R_A0, R_T4)
    a.shri(R_A2, R_T2, 11)
    a.andi(R_A2, R_A2, 1)
    a.call("hw_mul64")
    a.mov(R_T0, R_V0)
    a.mov(R_T1, R_V1)
    a.andl(R_SR, R_SR, 0xFFF0)
    a.testl(R_T2, 0x400)
    a.br_cc(CC_NE, "mull_64")
    a.write_d_full(R_T4, R_T0)
    a.cmpi(R_T0, 0)
    _sr_set_if(a, CC_NE, 4, "mull_z")
    a.cmpi(R_T0, 0)
    _sr_set_if(a, CC_NS, 8, "mull_n")
    # overflow: signed -> hi != lo >>s 31 ; unsigned -> hi != 0
    a.addi(R_V2, 63, 0)
    a.testl(R_T2, 0x800)
    a.br_cc(CC_E, "mull_v")
    a.srai(R_V2, R_T0, 31)
    a.label("mull_v")
    a.cmp(R_T1, R_V2)
    _sr_set_if(a, CC_E, 2, "mull_vs")
    a.br("main_loop")
    a.label("mull_64")
    a.andi(R_T5, R_T2, 7)              # Dh
    a.write_d_full(R_T5, R_T1)
    a.write_d_full(R_T4, R_T0)
    a.or_(R_V0, R_T0, R_T1)
    a.cmpi(R_V0, 0)
    _sr_set_if(a, CC_NE, 4, "mull64_z")
    a.cmpi(R_T1, 0)
    _sr_set_if(a, CC_NS, 8, "mull64_n")
    a.br("main_loop")

    a.label("o4_divl")
    a.call("fetch16")
    a.mov(R_T2, R_V0)
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 4)
    a.call("ea_read")
    a.mov(R_T3, R_V0)                  # divisor
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "divl_nz")
    a.andl(R_SR, R_SR, 0xFFFE)
    a.addi(R_A0, 63, 5)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")
    a.label("divl_nz")
    a.shri(R_T4, R_T2, 12)
    a.andi(R_T4, R_T4, 7)              # Dq
    a.andi(R_T5, R_T2, 7)              # Dr
    a.read_d(R_T1, R_T4)               # lo
    a.testl(R_T2, 0x400)
    a.br_cc(CC_NE, "divl_hi64")
    a.addi(R_T0, 63, 0)
    a.testl(R_T2, 0x800)
    a.br_cc(CC_E, "divl_go")
    a.srai(R_T0, R_T1, 31)
    a.br("divl_go")
    a.label("divl_hi64")
    a.read_d(R_T0, R_T5)               # hi
    a.label("divl_go")
    a.testl(R_T2, 0x800)
    a.br_cc(CC_NE, "divl_s")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_T3)
    a.call("udiv64_32")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "divl_ovf")
    a.br("divl_store")
    a.label("divl_s")
    # signed: |num| (64-bit), |den|; M0 = quotient sign, M1 = remainder sign
    a.shri(R_M1, R_T0, 31)
    a.shri(R_M0, R_T3, 31)
    a.xor(R_M0, R_M0, R_M1)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_GE, "divl_npos")
    a.sub(R_T1, 63, R_T1)              # lo = -lo
    a.movl(R_V0, 0xFFFFFFFF)
    a.xor(R_T0, R_T0, R_V0)            # hi = ~hi
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "divl_npos")
    a.addi(R_T0, R_T0, 1)
    a.label("divl_npos")
    a.mov(R_A2, R_T3)
    a.cmpi(R_A2, 0)
    a.br_cc(CC_GE, "divl_dpos")
    a.sub(R_A2, 63, R_A2)
    a.label("divl_dpos")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.call("udiv64_32")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "divl_ovf")
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "divl_qneg")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_S, "divl_ovf")          # > 0x7FFFFFFF
    a.br("divl_rsign")
    a.label("divl_qneg")
    a.movl(R_V3, 0x80000000)
    a.cmp(R_V0, R_V3)
    a.br_cc(CC_A, "divl_ovf")
    a.sub(R_V0, 63, R_V0)
    a.label("divl_rsign")
    a.cmpi(R_M1, 0)
    a.br_cc(CC_E, "divl_store")
    a.sub(R_V1, 63, R_V1)
    a.label("divl_store")
    a.mov(R_T0, R_V0)
    a.write_d_full(R_T5, R_V1)         # Dr = remainder (Dq written last)
    a.write_d_full(R_T4, R_T0)
    a.mov(R_A0, R_T0)
    a.call("set_nz32")
    a.br("main_loop")
    a.label("divl_ovf")
    a.andl(R_SR, R_SR, 0xFFF8)         # V=1, Z=0, C=0, N kept
    a.ori(R_SR, R_SR, 2)
    a.br("main_loop")


def emit_040_op0(a: M68k040Asm) -> None:
    # Entered from op_0 with R_T0 = insn[11:8] when insn[7:6] == 3 or insn[11:8] == 0xE.
    a.label("op0_040")
    a.andl(R_T1, R_INSN, 0xC0)
    a.cmpl(R_T1, 0xC0)
    a.br_cc(CC_NE, "op0_moves")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_E, "illegal_abort")     # CALLM/RTM (68020 only)
    a.br_cc(CC_A, "op0_cas")
    # --- CMP2 / CHK2 ---
    a.shri(R_V0, R_T0, 1)
    a.addi(R_OP_SZ, 63, 1)
    a.sll(R_OP_SZ, R_OP_SZ, R_V0)
    a.call("fetch16")
    a.mov(R_T2, R_V0)
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_T5, R_EA_ADDR)
    a.mov(R_A0, R_T5)
    a.mov(R_A1, R_OP_SZ)
    a.call("mem_read_sz")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("sext_sz")
    a.mov(R_T3, R_V0)                  # lb
    a.add(R_A0, R_T5, R_OP_SZ)
    a.mov(R_A1, R_OP_SZ)
    a.call("mem_read_sz")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("sext_sz")
    a.mov(R_T4, R_V0)                  # ub
    a.shri(R_V1, R_T2, 12)
    a.read_reg16(R_T1, R_V1)
    a.testl(R_T2, 0x8000)
    a.br_cc(CC_NE, "c2_go")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_OP_SZ)
    a.call("sext_sz")
    a.mov(R_T1, R_V0)
    a.label("c2_go")
    a.andl(R_SR, R_SR, 0xFFFA)
    a.cmp(R_T1, R_T3)
    a.br_cc(CC_E, "c2_z")
    a.cmp(R_T1, R_T4)
    a.br_cc(CC_NE, "c2_c")
    a.label("c2_z")
    a.ori(R_SR, R_SR, 4)
    a.label("c2_c")
    a.cmp(R_T3, R_T4)
    a.br_cc(CC_G, "c2_inv")
    a.cmp(R_T1, R_T3)
    a.br_cc(CC_L, "c2_out")
    a.cmp(R_T1, R_T4)
    a.br_cc(CC_G, "c2_out")
    a.br("main_loop")
    a.label("c2_inv")
    a.cmp(R_T1, R_T4)
    a.br_cc(CC_LE, "main_loop")
    a.cmp(R_T1, R_T3)
    a.br_cc(CC_GE, "main_loop")
    a.label("c2_out")
    a.ori(R_SR, R_SR, 1)
    a.testl(R_T2, 0x800)
    a.br_cc(CC_E, "main_loop")
    a.addi(R_A0, 63, 6)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")

    # --- CAS / CAS2 ---
    a.label("op0_cas")
    a.shri(R_V0, R_T0, 1)
    a.addi(R_V0, R_V0, -5)
    a.addi(R_OP_SZ, 63, 1)
    a.sll(R_OP_SZ, R_OP_SZ, R_V0)
    a.andi(R_V0, R_INSN, 0x3F)
    a.cmpi(R_V0, 0x3C)
    a.br_cc(CC_E, "op0_cas2")
    a.call("fetch16")
    a.mov(R_T2, R_V0)
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T3, R_V0)                  # memory operand
    a.andi(R_V1, R_T2, 7)
    a.read_d(R_A1, R_V1)               # Dc
    a.mov(R_A0, R_T3)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_cmp")
    a.testi(R_SR, 4)
    a.br_cc(CC_E, "cas_fail")
    a.shri(R_V1, R_T2, 6)
    a.andi(R_V1, R_V1, 7)
    a.read_d(R_A0, R_V1)               # Du
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")
    a.label("cas_fail")
    a.andi(R_A0, R_T2, 7)
    a.mov(R_A1, R_T3)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("main_loop")

    a.label("op0_cas2")
    a.cmpi(R_OP_SZ, 1)
    a.br_cc(CC_E, "illegal_abort")
    a.call("fetch16")
    a.mov(R_T2, R_V0)
    a.call("fetch16")
    a.mov(R_T3, R_V0)
    a.shri(R_V1, R_T2, 12)
    a.read_reg16(R_T4, R_V1)           # addr1
    a.shri(R_V1, R_T3, 12)
    a.read_reg16(R_T5, R_V1)           # addr2
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("mem_read_sz")
    a.mov(R_M0, R_V0)
    a.mov(R_A0, R_T5)
    a.mov(R_A1, R_OP_SZ)
    a.call("mem_read_sz")
    a.mov(R_M1, R_V0)
    a.andi(R_V1, R_T2, 7)
    a.read_d(R_A1, R_V1)
    a.mov(R_A0, R_M0)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_cmp")
    a.testi(R_SR, 4)
    a.br_cc(CC_E, "cas2_fail")
    a.andi(R_V1, R_T3, 7)
    a.read_d(R_A1, R_V1)
    a.mov(R_A0, R_M1)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_cmp")
    a.testi(R_SR, 4)
    a.br_cc(CC_E, "cas2_fail")
    a.shri(R_V1, R_T2, 6)
    a.andi(R_V1, R_V1, 7)
    a.read_d(R_A1, R_V1)
    a.mov(R_A0, R_T4)
    a.mov(R_A2, R_OP_SZ)
    a.call("mem_write_sz")
    a.shri(R_V1, R_T3, 6)
    a.andi(R_V1, R_V1, 7)
    a.read_d(R_A1, R_V1)
    a.mov(R_A0, R_T5)
    a.mov(R_A2, R_OP_SZ)
    a.call("mem_write_sz")
    a.br("main_loop")
    a.label("cas2_fail")
    a.andi(R_A0, R_T2, 7)
    a.mov(R_A1, R_M0)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.andi(R_A0, R_T3, 7)
    a.mov(R_A1, R_M1)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("main_loop")

    # --- MOVES (privileged; SFC/DFC select user/supervisor translation) ---
    a.label("op0_moves")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.call("decode_sz67")
    a.call("fetch16")
    a.mov(R_T2, R_V0)
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.cmpi(R_EA_KIND, 2)
    a.br_cc(CC_NE, "illegal_abort")
    a.testl(R_T2, 0x800)
    a.br_cc(CC_E, "moves_rd")
    a.shri(R_V1, R_T2, 12)
    a.read_reg16(R_A1, R_V1)
    a.ld_st(R_V0, OFF4_DFC)
    a.andi(R_V0, R_V0, 4)
    a.shli(R4_SKEY, R_V0, 9)
    _skey_gen(a)
    a.mov(R_A0, R_EA_ADDR)
    a.mov(R_A2, R_OP_SZ)
    a.call("mem_write_sz")
    a.call("skey_sync")
    a.br("main_loop")
    a.label("moves_rd")
    a.ld_st(R_V0, OFF4_SFC)
    a.andi(R_V0, R_V0, 4)
    a.shli(R4_SKEY, R_V0, 9)
    _skey_gen(a)
    a.mov(R_A0, R_EA_ADDR)
    a.mov(R_A1, R_OP_SZ)
    a.call("mem_read_sz")
    a.mov(R_T3, R_V0)
    a.call("skey_sync")
    a.shri(R_T4, R_T2, 12)
    a.testl(R_T2, 0x8000)
    a.br_cc(CC_E, "moves_dn")
    a.mov(R_A0, R_T3)
    a.mov(R_A1, R_OP_SZ)
    a.call("sext_sz")
    a.write_reg16(R_T4, R_V0)
    a.br("main_loop")
    a.label("moves_dn")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_T3)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("main_loop")


def emit_040_misc_ops(a: M68k040Asm) -> None:
    # --- TRAPcc (from op_5: R_T0 = cond, R_T2 = reg field 2/3/4) ---
    a.label("op5_trapcc")
    a.cmpi(R_T2, 4)
    a.br_cc(CC_A, "illegal_abort")
    a.br_cc(CC_E, "trapcc_go")
    a.cmpi(R_T2, 3)
    a.br_cc(CC_E, "trapcc_l")
    a.call("fetch16")
    a.br("trapcc_go")
    a.label("trapcc_l")
    a.call("fetch32")
    a.label("trapcc_go")
    a.mov(R_A0, R_T0)
    a.call("eval_cc")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "main_loop")
    a.addi(R_A0, 63, 7)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")

    # --- PACK / UNPK (from op_8: R_T0 = opmode 5/6, R_T1 = Ry) ---
    a.label("op8_packunpk")
    a.call("fetch16")
    a.mov(R_T2, R_V0)                  # adjustment
    a.andi(R_T3, R_INSN, 7)            # Rx
    a.testi(R_INSN, 8)
    a.br_cc(CC_NE, "pk_mem")
    a.read_d(R_V0, R_T3)
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "unpk_reg")
    a.add(R_V0, R_V0, R_T2)
    a.shri(R_V1, R_V0, 4)
    a.andl(R_V1, R_V1, 0xF0)
    a.andi(R_V0, R_V0, 15)
    a.or_(R_A1, R_V1, R_V0)
    a.mov(R_A0, R_T1)
    a.addi(R_A2, 63, 1)
    a.call("write_dn_sz")
    a.br("main_loop")
    a.label("unpk_reg")
    a.andl(R_V1, R_V0, 0xF0)
    a.shli(R_V1, R_V1, 4)
    a.andi(R_V0, R_V0, 15)
    a.or_(R_V0, R_V1, R_V0)
    a.add(R_V0, R_V0, R_T2)
    a.andl(R_A1, R_V0, 0xFFFF)
    a.mov(R_A0, R_T1)
    a.addi(R_A2, 63, 2)
    a.call("write_dn_sz")
    a.br("main_loop")
    a.label("pk_mem")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_NE, "unpk_mem")
    for reg_src in (R_T3, R_T3):
        a.addi(R_A0, 63, 4)
        a.mov(R_A1, reg_src)
        a.addi(R_A2, 63, 1)
        a.call("ea_decode")
        a.mov(R_A0, R_EA_ADDR)
        a.call("mem_r8")
        a.push(R_V0)
    a.pop(R_V1)                        # second read = high byte
    a.pop(R_V0)                        # first read = low byte
    a.shli(R_V1, R_V1, 8)
    a.or_(R_V0, R_V1, R_V0)
    a.add(R_V0, R_V0, R_T2)
    a.shri(R_V1, R_V0, 4)
    a.andl(R_V1, R_V1, 0xF0)
    a.andi(R_V0, R_V0, 15)
    a.or_(R_T4, R_V1, R_V0)
    a.addi(R_A0, 63, 4)
    a.mov(R_A1, R_T1)
    a.addi(R_A2, 63, 1)
    a.call("ea_decode")
    a.mov(R_A0, R_EA_ADDR)
    a.mov(R_A1, R_T4)
    a.call("mem_w8")
    a.br("main_loop")
    a.label("unpk_mem")
    a.addi(R_A0, 63, 4)
    a.mov(R_A1, R_T3)
    a.addi(R_A2, 63, 1)
    a.call("ea_decode")
    a.mov(R_A0, R_EA_ADDR)
    a.call("mem_r8")
    a.andl(R_V1, R_V0, 0xF0)
    a.shli(R_V1, R_V1, 4)
    a.andi(R_V0, R_V0, 15)
    a.or_(R_V0, R_V1, R_V0)
    a.add(R_V0, R_V0, R_T2)
    a.andl(R_T4, R_V0, 0xFFFF)
    for part in ("lo", "hi"):
        a.addi(R_A0, 63, 4)
        a.mov(R_A1, R_T1)
        a.addi(R_A2, 63, 1)
        a.call("ea_decode")
        a.mov(R_A0, R_EA_ADDR)
        if part == "lo":
            a.andl(R_A1, R_T4, 0xFF)
        else:
            a.shri(R_A1, R_T4, 8)
        a.call("mem_w8")
    a.br("main_loop")

    # --- Bitfields (from op_E): BFTST/BFEXTU/BFCHG/BFEXTS/BFCLR/BFFFO/BFSET/BFINS ---
    # M0 = ext, M1 = offset, M2 = width 1..32, M3 = field, T3 = 32 - width, R_OP_SZ = is_mem
    a.label("opE_bitfield")
    a.call("fetch16")
    a.mov(R_M0, R_V0)
    a.testl(R_M0, 0x800)
    a.br_cc(CC_E, "bf_imm_off")
    a.shri(R_V0, R_M0, 6)
    a.andi(R_V0, R_V0, 7)
    a.read_d(R_M1, R_V0)
    a.br("bf_off_ok")
    a.label("bf_imm_off")
    a.shri(R_M1, R_M0, 6)
    a.andi(R_M1, R_M1, 31)
    a.label("bf_off_ok")
    a.testi(R_M0, 0x20)
    a.br_cc(CC_E, "bf_imm_w")
    a.andi(R_V0, R_M0, 7)
    a.read_d(R_M2, R_V0)
    a.br("bf_w_ok")
    a.label("bf_imm_w")
    a.mov(R_M2, R_M0)
    a.label("bf_w_ok")
    a.addi(R_M2, R_M2, -1)
    a.andi(R_M2, R_M2, 31)
    a.addi(R_M2, R_M2, 1)
    a.addi(R_T3, 63, 32)
    a.sub(R_T3, R_T3, R_M2)
    a.shri(R_V0, R_INSN, 3)
    a.andi(R_V0, R_V0, 7)
    a.addi(R_OP_SZ, 63, 0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "bf_mem")
    # register: T4 = Dn index, T0 = value, T1 = rotation
    a.andi(R_T4, R_INSN, 7)
    a.read_d(R_T0, R_T4)
    a.andi(R_T1, R_M1, 31)
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.call("rotl32")
    a.srl(R_M3, R_V0, R_T3)
    a.br("bf_have")
    a.label("bf_mem")
    a.addi(R_OP_SZ, 63, 1)
    a.addi(R_A0, 63, 1)
    a.call("ea_decode_low")
    a.srai(R_V0, R_M1, 3)
    a.add(R_M4, R_EA_ADDR, R_V0)       # byte address
    a.andi(R_M5, R_M1, 7)              # bit offset in first byte
    a.add(R_V0, R_M5, R_M2)
    a.addi(R_V0, R_V0, 7)
    a.shri(R_T4, R_V0, 3)              # bytes touched 1..5
    a.addi(R_T0, 63, 0)
    a.addi(R_T1, 63, 0)
    a.addi(R_T2, 63, 0)
    a.label("bf_rd")
    a.cmp(R_T2, R_T4)
    a.br_cc(CC_AE, "bf_rd_done")
    a.cmpi(R_T2, 4)
    a.br_cc(CC_E, "bf_rd5")
    a.add(R_A0, R_M4, R_T2)
    a.call("mem_r8")
    a.shli(R_V1, R_T2, 3)
    a.addi(R_V2, 63, 24)
    a.sub(R_V2, R_V2, R_V1)
    a.sll(R_V0, R_V0, R_V2)
    a.or_(R_T0, R_T0, R_V0)
    a.addi(R_T2, R_T2, 1)
    a.br("bf_rd")
    a.label("bf_rd5")
    a.addi(R_A0, R_M4, 4)
    a.call("mem_r8")
    a.mov(R_T1, R_V0)
    a.label("bf_rd_done")
    a.sll(R_V0, R_T0, R_M5)
    a.addi(R_V1, 63, 8)
    a.sub(R_V1, R_V1, R_M5)
    a.srl(R_V2, R_T1, R_V1)
    a.or_(R_V0, R_V0, R_V2)
    a.srl(R_M3, R_V0, R_T3)

    a.label("bf_have")
    # mask (w bits) -> T5 ; type -> T2
    a.movl(R_T5, 0xFFFFFFFF)
    a.srl(R_T5, R_T5, R_T3)
    a.shri(R_T2, R_INSN, 8)
    a.andi(R_T2, R_T2, 7)
    a.mov(R_V3, R_M3)                  # value for flags
    a.cmpi(R_T2, 7)
    a.br_cc(CC_NE, "bf_flags")
    a.shri(R_V0, R_M0, 12)
    a.andi(R_V0, R_V0, 7)
    a.read_d(R_V3, R_V0)
    a.and_(R_V3, R_V3, R_T5)           # BFINS: flags from the inserted value
    a.label("bf_flags")
    a.andl(R_SR, R_SR, 0xFFF0)
    a.cmpi(R_V3, 0)
    _sr_set_if(a, CC_NE, 4, "bf_z")
    a.addi(R_V1, R_M2, -1)
    a.srl(R_V1, R_V3, R_V1)
    a.testi(R_V1, 1)
    _sr_set_if(a, CC_E, 8, "bf_n")
    a.shri(R_V4, R_M0, 12)
    a.andi(R_V4, R_V4, 7)              # Dn for EXTU/EXTS/FFO/INS
    a.cmpi(R_T2, 0)
    a.br_cc(CC_E, "main_loop")         # BFTST
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "bf_exts")
    a.write_d_full(R_V4, R_M3)
    a.br("main_loop")
    a.label("bf_exts")
    a.cmpi(R_T2, 3)
    a.br_cc(CC_NE, "bf_ffo")
    a.sll(R_V0, R_M3, R_T3)
    a.sra(R_V0, R_V0, R_T3)
    a.write_d_full(R_V4, R_V0)
    a.br("main_loop")
    a.label("bf_ffo")
    a.cmpi(R_T2, 5)
    a.br_cc(CC_NE, "bf_mod")
    a.sll(R_V0, R_M3, R_T3)            # field left-aligned
    a.mov(R_V1, R_M1)                  # result = offset + leading zeros
    a.mov(R_V2, R_M2)
    a.label("bf_ffo_lp")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "bf_ffo_done")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_S, "bf_ffo_done")
    a.shli(R_V0, R_V0, 1)
    a.addi(R_V1, R_V1, 1)
    a.addi(R_V2, R_V2, -1)
    a.br("bf_ffo_lp")
    a.label("bf_ffo_done")
    a.write_d_full(R_V4, R_V1)
    a.br("main_loop")
    a.label("bf_mod")
    # new field -> M3: CHG (2) ~f, CLR (4) 0, SET (6) mask, INS (7) inserted
    a.cmpi(R_T2, 2)
    a.br_cc(CC_NE, "bf_m4")
    a.xor(R_M3, R_M3, R_T5)
    a.br("bf_wb")
    a.label("bf_m4")
    a.cmpi(R_T2, 4)
    a.br_cc(CC_NE, "bf_m6")
    a.addi(R_M3, 63, 0)
    a.br("bf_wb")
    a.label("bf_m6")
    a.cmpi(R_T2, 6)
    a.br_cc(CC_NE, "bf_m7")
    a.mov(R_M3, R_T5)
    a.br("bf_wb")
    a.label("bf_m7")
    a.mov(R_M3, R_V3)
    a.label("bf_wb")
    a.cmpi(R_OP_SZ, 0)
    a.br_cc(CC_NE, "bf_wb_mem")
    # register: mask/value left-aligned then rotated right by offset
    a.movl(R_V0, 0xFFFFFFFF)
    a.sll(R_A0, R_V0, R_T3)
    a.mov(R_A1, R_T1)
    a.call("rotr32")
    a.mov(R_T5, R_V0)                  # rotated mask
    a.sll(R_A0, R_M3, R_T3)
    a.mov(R_A1, R_T1)
    a.call("rotr32")
    a.and_(R_V0, R_V0, R_T5)
    a.andn(R_T0, R_T0, R_T5)
    a.or_(R_T0, R_T0, R_V0)
    a.write_d_full(R_T4, R_T0)
    a.br("main_loop")
    a.label("bf_wb_mem")
    a.movl(R_V1, 0xFFFFFFFF)
    a.sll(R_V1, R_V1, R_T3)
    a.srl(R_V1, R_V1, R_M5)            # maskW
    a.sll(R_V2, R_M3, R_T3)
    a.srl(R_V2, R_V2, R_M5)
    a.and_(R_V2, R_V2, R_V1)
    a.andn(R_T0, R_T0, R_V1)
    a.or_(R_T0, R_T0, R_V2)
    a.cmpi(R_T4, 5)
    a.br_cc(CC_NE, "bf_wb_go")
    a.add(R_V3, R_M5, R_M2)
    a.addi(R_V3, R_V3, -32)            # spill bits 1..7
    a.addi(R_V4, 63, 8)
    a.sub(R_V4, R_V4, R_V3)
    a.movl(R_V1, 0xFF)
    a.sll(R_V1, R_V1, R_V4)
    a.andl(R_V1, R_V1, 0xFF)
    a.sll(R_V2, R_M3, R_V4)
    a.and_(R_V2, R_V2, R_V1)
    a.andn(R_T1, R_T1, R_V1)
    a.or_(R_T1, R_T1, R_V2)
    a.label("bf_wb_go")
    a.addi(R_T2, 63, 0)
    a.label("bf_wr")
    a.cmp(R_T2, R_T4)
    a.br_cc(CC_AE, "main_loop")
    a.cmpi(R_T2, 4)
    a.br_cc(CC_E, "bf_wr5")
    a.shli(R_V1, R_T2, 3)
    a.addi(R_V2, 63, 24)
    a.sub(R_V2, R_V2, R_V1)
    a.srl(R_A1, R_T0, R_V2)
    a.andl(R_A1, R_A1, 0xFF)
    a.add(R_A0, R_M4, R_T2)
    a.call("mem_w8")
    a.addi(R_T2, R_T2, 1)
    a.br("bf_wr")
    a.label("bf_wr5")
    a.addi(R_A0, R_M4, 4)
    a.mov(R_A1, R_T1)
    a.call("mem_w8")
    a.br("main_loop")


def emit_040_op_f_nonfpu(a: M68k040Asm) -> None:
    """Line F dispatch: FPU (cpid 1), CINV/CPUSH, PFLUSH/PTEST, MOVE16; else line-F trap."""
    a.label("op_F")
    a.shri(R_T0, R_INSN, 8)
    a.andi(R_T0, R_T0, 15)
    a.cmpi(R_T0, 2)
    a.br_cc(CC_E, "fpu_op")
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "fpu_save_restore")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_E, "f_cache")
    a.cmpi(R_T0, 5)
    a.br_cc(CC_E, "f_mmu")
    a.cmpi(R_T0, 6)
    a.br_cc(CC_E, "f_move16")
    a.br("linef_abort")

    # --- CINV / CPUSH (privileged): 1111 0100 cc t ss rrr ---
    a.label("f_cache")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.shri(R_V0, R_INSN, 3)
    a.andi(R_V0, R_V0, 3)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "linef_abort")
    a.andi(R_V1, R_INSN, 7)
    a.read_a(R_A1, R_V1)
    a.mov(R_A0, R_INSN)
    a.call("cache_flush_hook")
    a.br("main_loop")

    # --- PFLUSH (0xF500..0xF51F) / PTEST (0xF548 W, 0xF568 R) ---
    a.label("f_mmu")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_E, "priv_abort")
    a.andl(R_V0, R_INSN, 0xE0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "f_ptest")
    a.testi(R_INSN, 0x10)
    a.br_cc(CC_E, "f_pflush_page")
    a.call("tlb_flush_all")            # PFLUSHA / PFLUSHAN
    a.br("main_loop")
    a.label("f_pflush_page")
    a.andi(R_V1, R_INSN, 7)
    a.read_a(R_T1, R_V1)
    a.mov(R_A0, R_T1)
    a.call("tlb_flush_page")
    a.movl(R_V0, 0x1000)
    a.xor(R_A0, R_T1, R_V0)            # other 4K half of an 8K page
    a.call("tlb_flush_page")
    a.br("main_loop")
    a.label("f_ptest")
    a.andl(R_V0, R_INSN, 0xD8)
    a.cmpl(R_V0, 0x48)
    a.br_cc(CC_NE, "linef_abort")
    a.andi(R_V1, R_INSN, 7)
    a.read_a(R_A0, R_V1)
    a.ld_st(R_V1, OFF4_DFC)
    a.andi(R_V2, R_V1, 4)
    a.shli(R4_SKEY, R_V2, 9)
    _skey_gen(a)
    a.addi(R_A1, 63, ACC_PTEST)
    a.andi(R_V2, R_V1, 3)
    a.cmpi(R_V2, 2)
    a.br_cc(CC_NE, "pt_data")
    a.ori(R_A1, R_A1, ACC_CODE)
    a.label("pt_data")
    a.testi(R_INSN, 0x20)
    a.br_cc(CC_NE, "pt_read")
    a.ori(R_A1, R_A1, ACC_WRITE)
    a.label("pt_read")
    a.call("mmu_translate")
    a.st_st(OFF4_MMUSR, R_V2)
    a.call("skey_sync")
    a.br("main_loop")

    # --- MOVE16 ---
    a.label("f_move16")
    a.andl(R_V0, R_INSN, 0xFFF8)
    a.cmpl(R_V0, 0xF620)
    a.br_cc(CC_NE, "m16_abs")
    a.call("fetch16")
    a.testl(R_V0, 0x8000)
    a.br_cc(CC_E, "linef_abort")
    a.shri(R_T1, R_V0, 12)
    a.andi(R_T1, R_T1, 7)              # Ay
    a.andi(R_T0, R_INSN, 7)            # Ax
    a.read_a(R_M0, R_T0)
    a.read_a(R_M1, R_T1)
    a.call("m16_copy")
    a.addi(R_M0, R_M0, 16)
    a.write_a(R_T0, R_M0)
    a.cmp(R_T0, R_T1)
    a.br_cc(CC_E, "main_loop")
    a.read_a(R_M1, R_T1)
    a.addi(R_M1, R_M1, 16)
    a.write_a(R_T1, R_M1)
    a.br("main_loop")
    a.label("m16_abs")
    a.cmpl(R_V0, 0xF620)
    a.br_cc(CC_AE, "linef_abort")
    a.call("fetch32")
    a.mov(R_T2, R_V0)                  # absolute address
    a.andi(R_T0, R_INSN, 7)
    a.read_a(R_T3, R_T0)
    a.shri(R_T1, R_INSN, 3)
    a.andi(R_T1, R_T1, 3)              # 0 (Ay)+->abs, 1 abs->(Ay)+, 2 (Ay)->abs, 3 abs->(Ay)
    a.testi(R_T1, 1)
    a.br_cc(CC_NE, "m16_to_ay")
    a.mov(R_M0, R_T3)
    a.mov(R_M1, R_T2)
    a.br("m16_go")
    a.label("m16_to_ay")
    a.mov(R_M0, R_T2)
    a.mov(R_M1, R_T3)
    a.label("m16_go")
    a.call("m16_copy")
    a.cmpi(R_T1, 2)
    a.br_cc(CC_AE, "main_loop")
    a.addi(R_T3, R_T3, 16)
    a.write_a(R_T0, R_T3)
    a.br("main_loop")

    # m16_copy(R_M0 = src, R_M1 = dst): 16-byte aligned line copy (preserves R_T*)
    a.label("m16_copy")
    a.push_lr(R_LR)
    a.push(R_T2)
    a.push(R_T3)
    a.push(R_T4)
    a.push(R_T5)
    a.andl(R_M2, R_M0, 0xFFFFFFF0)
    a.andl(R_M3, R_M1, 0xFFFFFFF0)
    for i, r in enumerate((R_T2, R_T3, R_T4, R_T5)):
        a.addi(R_A0, R_M2, 4 * i)
        a.call("mem_r32")
        a.mov(r, R_V0)
    for i, r in enumerate((R_T2, R_T3, R_T4, R_T5)):
        a.addi(R_A0, R_M3, 4 * i)
        a.mov(R_A1, r)
        a.call("mem_w32")
    a.pop(R_T5)
    a.pop(R_T4)
    a.pop(R_T3)
    a.pop(R_T2)
    a.pop_lr_ret()


# =============================================================================
# Build
# =============================================================================


def jit_enabled(jit: bool | None = None) -> bool:
    """Resolve the JIT build flag: explicit argument, else $M68K040_JIT (0/1), else JIT_DEFAULT."""
    if jit is not None:
        return bool(jit)
    env = os.environ.get("M68K040_JIT")
    if env is not None and env.strip() != "":
        return env.strip() not in ("0", "no", "off", "false")
    return JIT_DEFAULT


def build_m68k040_binary(
    *,
    platform_emit=None,
    emit_fpu: bool = True,
    jit: bool | None = None,
) -> tuple[bytes, dict[str, int]]:
    """Assemble the 68040 Stage-2 core at M040_CODE_BASE (see module docstring).

    `jit`: include the VLIW JIT (m68k040_jit.py); None -> `jit_enabled()`."""
    from m68k_stage2_bus import emit_io_helpers
    from m68k_stage2_cms import emit_m68k_core_helpers, emit_m68k_opcodes

    a = M68k040Asm()
    a.hwt_sites = []                   # (JIT: m68k040_hwtlb fault sites)
    a.JIT = jit_enabled(jit)
    emit_040_entry_and_loop(a)
    emit_m68k_opcodes(a)
    emit_040_op4(a)
    emit_040_op0(a)
    emit_040_misc_ops(a)
    emit_040_op_f_nonfpu(a)
    if emit_fpu:
        from m68k040_fpu import emit_040_fpu

        emit_040_fpu(a)
    else:
        a.label("fpu_reset")
        a.ret()
        a.label("fpu_op")
        a.label("fpu_save_restore")
        a.br("linef_abort")
    emit_m68k_core_helpers(a)
    emit_040_ea(a)
    emit_040_int_helpers(a)
    emit_040_memory(a)
    emit_040_mmu(a)
    emit_040_exceptions(a)
    a.IDE_HUNG = "crash_disk"
    emit_io_helpers(a)
    emit_disk_hung(a, sys.modules[__name__])
    if a.JIT:
        from m68k040_jit import emit_jit

        emit_jit(a)
        from m68k040_hwtlb import emit_hwtlb

        emit_hwtlb(a, sys.modules[__name__])
    core_end = len(a.code)
    if platform_emit is not None:
        platform_emit(a)
        if a.JIT:
            from m68k040_jit import emit_jit_copy_run

            emit_jit_copy_run(a)
    else:
        emit_040_flat_platform(a)
    if "cache_flush_hook" not in a._labels:
        a.label("cache_flush_hook")
        a.ret()
    raw, syms = a.finalize(M040_CODE_BASE)
    assert syms["stage2_entry"] == M040_CODE_BASE
    assert M040_CODE_BASE + core_end + M040_PLATFORM_HEADROOM <= M040_CODE_LIMIT, (
        f"68040 core too large ({core_end} bytes): < 128 KiB platform headroom left"
    )
    assert M040_CODE_BASE + len(raw) <= M040_CODE_LIMIT, f"68040 binary too large ({len(raw)} bytes)"
    if a.JIT:
        from m68k040_hwtlb import check_icache_off

        check_icache_off(raw, syms, M040_CODE_BASE)
    syms["__core_bytes"] = core_end
    return raw, syms


if __name__ == "__main__":
    raw, syms = build_m68k040_binary()
    print(f"m68k040_stage2: {len(raw):,} bytes (core {syms['__core_bytes']:,}), {len(syms)} symbols")
