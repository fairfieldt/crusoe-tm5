#!/usr/bin/env python3
"""Phase 2: Native TM5800 VLIW Dynamic Binary Translator (RV32IMAC -> TM5800 VLIW JIT).

Self-contained native TM5800 VLIW basic-block JIT compiler and translation-cache
runtime designed to wire cleanly into `rv32_stage2_cms.py` via `enable_jit=True`.

All 9 empirically verified real-silicon Sony VAIO PCG-C1MSX (TM5800, CMS 4.3.0#7)
microarchitecture rules are enforced by construction for BOTH the JIT compiler
itself AND every dynamically emitted VLIW molecule:
  1. Heterogeneous ALUs: all shifts (0x088/0x08B/0x090/0x093/0x098/0x09B),
     0x07B shift-control, and shladd (0x048/0x050/0x058) are emitted strictly
     in ALU1 (w0), never ALU0 (w1).
  2. Variable shifts (sll/srl/sra) always pre-encode the count via ALU1 0x07B
     (imm=0x0B/0x0F/0x07).
  3. lsu_delay=2: >= 2 bundles between any register write and a dependent LSU
     address, store-data, or FLUSHC operand.
  4. load_delay=2: >= 2 bundles between any load and any consumer, including
     across branches (every emitted instruction drains its own load latency).
  5. MTLR hazard: 5 molecules between MTLR and RET/CALL_LINK (INVAL: 3 NOPs + FENCE)
     or INVAL; hot loops use direct BR/BR_CC block chaining to avoid MTLR.
  6. Alignment & commit: ld32_phys is always 4-byte aligned (compiler fetches
     mixed 16/32-bit guest streams via naturally aligned ld16_phys; runtime
     inline loads guard alignment before ld16_phys/ld32_phys); commit=True on
     all emitted bundles.
  7. Code publication: every written/patched 64-byte line in [0x00480000,
     0x00800000) is published with FENCE -> FLUSHC(line) -> FLUSHC(line+32) ->
     FENCE -> MTLR(line); 3 NOPs; FENCE; INVAL -> FENCE before branching into it.
  8. CALL -> MFLR hazard: never execute MFLR at molecule 0 of a direct CALL
     target (0/779 call targets in stock CMS 4.3.0#7 do so; min distance is 1).
     Non-leaf prologues use `RV32Asm.push_lr()` (`addi R_SP,-4; mflr; st32_cms`).
  9. Native #p95 store-to-load turnaround: >= 2 intervening molecules (or FENCE)
     between `st32_cms` and `ld32_cms` (0/2068 stores in stock CMS violate this;
     enforced automatically by `TM5Asm(st_cms_delay=2)`).

CMS RAM Layout (inside lower 8 MiB exposed window [0x00400000, 0x00800000)):
  0x00400000..0x0042FFFF  Stage-2 interpreter + JIT compiler (~55 KiB)
  0x00430000..0x0043FFF0  Native CMS stack (r47)
  0x00440000..0x004401FF  Stage-2 RV32 architectural state (x0..x31, CSRs, FP)
  0x00440200..0x0044023F  JIT runtime state (cursor, sync flag, gen, counters)
  0x00440400..0x00440BFF  JIT compile-time stub descriptor queue (64 x 32 B)
  0x00450000..0x00455FFF  ITLB / DTLB_R / DTLB_W (untouched)
  0x00460000..0x0047FFFF  Direct-mapped TB lookup table (8192 x 16 B = 128 KiB)
                            +0x00: tag_pc    = guest_pc | 1  (0 = empty)
                            +0x04: tag_satp  = full 32-bit R_SATP
                            +0x08: native_pc = block entry in [0x00480000, 0x00800000)
                            +0x0C: tag_flags = R_PRIV | ((R_SSTATUS >> 17) & 6)
  0x00480000..0x007FFFFF  JIT translation code cache (3.5 MiB, bump-allocated)

Host Register Allocation in JIT Mode (ALL 31 RV32 GPRs hardware-pinned!):
  r0        Free (used only by Stage-2's `in8_r0_r40`)
  r1..r15   Pinned RV32 x1..x15  (ra, sp, gp, tp, t0..t2, s0..s1, a0..a5)
  r16..r31  Stage-2 pinned VM state (R_PC..R_IRQ_CNT, untouched)
  r32..r37  Pinned RV32 x16..x21 (a6..a7, s2..s5; saved/restored only on compile/interp)
  r38..r40  R_T0..R_T2 compiled-code & runtime scratch
  r41..r46  Pinned RV32 x22..x27 (s6..s11; saved/restored only on compile/interp)
  r47       Native CMS stack pointer (R_SP)
  r48..r51  Pinned RV32 x28..x31 (t3..t6; saved/restored on compile/interp & slow stub)
  r52..r60  R_M0..R_M5, J_LR, R_TMP, R_TMP2 compiled-code & runtime scratch
  r63       RV32 x0 (TM5800 hardwired zero register)
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cms_mod_loader import (  # noqa: E402
    CC_A,
    CC_AE,
    CC_B,
    CC_BE,
    CC_E,
    CC_NE,
    MASK32,
    TM5_NOP,
    _imm,
    _rr,
)
from rv32_stage2_trap import emit_trap_fatal
import rv32_stage2_cms as s2  # noqa: E402
from rv32_stage2_cms import (  # noqa: E402
    CC_G,
    CC_GE,
    CC_L,
    CC_LE,
    R_A0,
    R_A1,
    R_A2,
    R_A3,
    R_DTLB_R,
    R_DTLB_W,
    R_FP_DIRTY,
    R_ILEN,
    R_IMM,
    R_INSN,
    R_IRQ_CNT,
    R_ITLB,
    R_LR_SAVE,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_PC,
    R_PRIV,
    R_RAM_OFF,
    R_RAM_SIZE,
    R_RD,
    R_RESV,
    R_RS1,
    R_RS2,
    R_SATP,
    R_SP,
    R_SSTATUS,
    R_STATE,
    R_STCMP_HI,
    R_STCMP_LO,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_T6,
    R_T7,
    R_T8,
    R_TIME_HI,
    R_TIME_LO,
    R_TMP,
    R_TMP2,
    RV32Asm,
    RV_RAM_BASE,
    SSTATUS_FS,
    SSTATUS_MXR,
    SSTATUS_SUM,
    STAGE2_CODE_BASE,
    STAGE2_STATE_BASE,
)

# =============================================================================
# JIT Memory Map & Runtime State Offsets
# =============================================================================

JIT_TB_BASE = 0x00C00000
JIT_TB_ENTRIES = 32768
JIT_TB_MASK = JIT_TB_ENTRIES - 1
JIT_TB_ENTRY_BYTES = 16
JIT_TB_BYTES = JIT_TB_ENTRIES * JIT_TB_ENTRY_BYTES  # 0x80000 (512 KiB)

JIT_CODE_BASE = 0x00540000
JIT_CODE_END = 0x00B00000                           # 5.75 MiB code cache (clear of 0xB00000..0xBFFFFF platform reserved!)
JIT_CODE_WATERMARK = 0x00AF0000                     # 64 KiB safety margin

# Max RV32 instructions per compiled superblock (strictly < 127 signed imm8 R_TIME_LO & < 128 pc_map!)
JIT_MAX_BLOCK_INSNS = 56       # Tier-1 max instructions per superblock (fast compile, compact I-cache, ~3.5 fault-map/blk)
JIT_TIER2_MAX_INSNS = 192      # Tier-2 hot-block max instructions per superblock (wide unrolling + cross-page JAL/RET inlining)
JIT_IRQ_RELOAD = 4096
JIT_IRQ_CNT_WFI = -128           # R_IRQ_CNT after WFI: below any busy expiry, so the poll knows the guest is idle

# Offsets inside STAGE2_STATE_BASE (0x00440000)
OFF_JIT_CURSOR = 0x200         # Next free native address in code cache
OFF_JIT_SYNC_STATE = 0x204     # 0 = x1..x31 live; 1 = interp ran (reload x1..x31 + LAST_TIME_LO); 2 = stub trap (reload x28..x31)
OFF_JIT_GEN = 0x208            # Monotonic flush generation (guards block-chain patching)
OFF_JIT_BLOCKS = 0x20C         # Total blocks compiled (diagnostic)
OFF_JIT_FLUSHES = 0x210        # Total JIT cache flushes (diagnostic)
OFF_JIT_CHAIN_PATCHES = 0x214  # Total direct block-chain patches applied (diagnostic)
OFF_JIT_TB_HITS = 0x218        # Reserved / optional counter
OFF_JIT_COMPILES = 0x21C       # Reserved / optional counter
OFF_JIT_LAST_TIME_LO = 0x220   # Last R_TIME_LO snapshot for lazy 64-bit R_TIME_HI carry
OFF_JIT_SEG_INSNS = 0x224      # Compile-time: RV32 insns since last R_TIME_LO update
OFF_JIT_FWD_CNT = 0x228        # Compile-time: total forward branch fixup slots allocated
OFF_JIT_FWD_ACTIVE = 0x22C     # Compile-time: currently unresolved forward branch fixups (0 -> skip scan!)
OFF_JIT_SUPERBLOCKS = 0x230    # Diagnostic: direct self-loops + inlined branches/JALs
OFF_JIT_FAST_ECALLS = 0x234    # Diagnostic: compiled fast inline ECALL sites
OFF_JIT_FAST_SRETS = 0x238     # Diagnostic: compiled fast inline SRET sites
OFF_JIT_FAST_CSRS = 0x23C      # Diagnostic: compiled fast inline CSR ops
OFF_JIT_HAS_BACK_JAL = 0x240   # Compile-time: 1 if a backward JAL was inlined (triggers pc_map cycle scan)
OFF_JIT_FAULT_CNT = 0x244      # Active entries in JIT_FAULT_MAP_BASE (HW-TLB mode)
OFF_JIT_HW_TLB_MISSES = 0x248  # Total TM5800 HW-TLB Sv32 miss refills (diagnostic)
OFF_JIT_HW_TLB_DIVERTS = 0x24C # Total HW-TLB diverts to cold stub (MMIO/fault/prot)
OFF_JIT_HW_TLB_FLUSHES = 0x250 # Total TM5800 HW-TLB flushes (diagnostic)
OFF_JIT_FL_FENCEI = 0x254      # Flush reason: FENCE.I
OFF_JIT_FL_SFENCE = 0x258      # Flush reason: SFENCE.VMA (all or VA-hit)
OFF_JIT_FL_FCSR = 0x25C        # Flush reason: CSRW fcsr/frm rounding-mode change
OFF_JIT_FL_FULL = 0x294        # Flush reason: code cache / fault map full
OFF_JIT_FL_RFNC = 0x298        # Flush reason: SBI RFNC
OFF_JIT_VEC1_FLAG = 0x2C0      # HW-TLB IRAM+0x010 unified vec1 entry flag (avoids stock 0x11b0c0 local5[0xC0]!)
OFF_JIT_L6_02_S = 0x2C4        # Saved local6[0x02] S-mode value (CPL=0, WP=1, AC=0); U-mode = | 0x08 (CPL=3)
OFF_JIT_SUM_CNT = 0x2C8        # Count of U=1 pages installed in HW-TLB during S-mode SUM=1 window
OFF_JIT_SUM_VA = 0x2CC         # Last U=1 page VA installed during S-mode SUM=1 (for 1-page flush on SUM 1->0)
OFF_JIT_FPCR_PC2 = 0x2D0       # Permanent read-only CMS constant: 0x027F (PC=2 binary64 RNE)
OFF_JIT_FPCR_PC3 = 0x2D4       # Permanent read-only CMS constant: 0x037F (PC=3 80-bit ext80 RNE)
OFF_JIT_KNOWN_RA = 0x2D8       # Compile-time known x1 (ra) for in-superblock leaf RET folding (0 = unknown)
OFF_JIT_ALIGN4_LO = 0x2DC      # Compile-time host regs 0..31 proven 4B-aligned (subset of ALIGN2_LO)
OFF_JIT_ALIGN4_HI = 0x2E0      # Compile-time host regs 32..61 proven 4B-aligned (subset of ALIGN2_HI)
OFF_JIT_ALIGN2_LO = 0x2E4      # Compile-time host regs 0..31 proven 2B-aligned
OFF_JIT_ALIGN2_HI = 0x2E8      # Compile-time host regs 32..61 proven 2B-aligned
OFF_JIT_UNROLL_CNT = 0x2EC     # Compile-time self-loop unroll count in current block (0..3)
OFF_JIT_EA_ROT = 0x2F0         # Compile-time rotating EA scratch index (0..2 -> R_T0/R_T1/R_T2)

# Track E inline HW FPU compile/runtime state (+0x280..+0x293; +0x260..+0x27F owned by Stage-2 FPU state)
OFF_JIT_FP_USED = 0x280        # 1 once any JIT block has compiled inline HW FP ops
OFF_JIT_FP_BLK_USED = 0x284    # Compile-time: 1 if current block emitted inline FP ops
OFF_JIT_FP_BLK_DIRTY = 0x288   # Compile-time: bitmask of w0..w29 (+ bit 31 FPSR) dirtied since last flush
OFF_JIT_FP_MAX_RDY = 0x28C     # Compile-time: max OFF_JIT_FP_CYC ready cycle across w0..w31
OFF_JIT_FP_CYC = 0x290         # Compile-time: emitted molecule count in current block (exact for 64 & 128-bit!)

# Compile-time FPU register scoreboard (32 x 4B = 128B: +0x300..+0x37F, clear of +0x400 stub queue)
JIT_FP_SCORE_BASE = STAGE2_STATE_BASE + 0x300
# Compile-time FPU WAW/WAR tracker (32 x 4B = 128B @ +0x1700..+0x177F): ((last_wr_abs+1)<<16)|(last_rd_abs+1)
JIT_FP_RD_BASE = STAGE2_STATE_BASE + 0x1700
# Compile-time 3-entry outer RA stack (3 x 4B = 12B @ +0x1780..+0x178B) backing TOS OFF_JIT_SPEC_RA/KNOWN_RA
JIT_RA_STACK_BASE = STAGE2_STATE_BASE + 0x1780
# Compile-time stack-slot store-to-load forwarding cache (8 x 8B = 64B @ +0x1790..+0x17CF): +0=sp_slot, +4=host_reg
JIT_SP_CACHE_BASE = STAGE2_STATE_BASE + 0x1790
JIT_SP_CACHE_MAX = 8

# 1-entry runtime native target caches for ECALL -> stvec and SRET -> sepc (+0x380..+0x39F)
OFF_JIT_ECALL_PC = 0x380
OFF_JIT_ECALL_SATP = 0x384
OFF_JIT_ECALL_FL = 0x388
OFF_JIT_ECALL_NAT = 0x38C
OFF_JIT_SRET_PC = 0x390
OFF_JIT_SRET_SATP = 0x394
OFF_JIT_SRET_FL = 0x398
OFF_JIT_SRET_NAT = 0x39C
OFF_JIT_FMA_SPLIT = 0x3A0      # Permanent 8B read-only CMS double constant: 2^27 + 1 (134217729.0) for zero-FLDCR Dekker FMA!
OFF_JIT_SPEC_RA = 0x3A8        # Compile-time predicted x1 (ra) for runtime-guarded speculative RET folding (0 = none)
OFF_JIT_UNROLL_BODY = 0x3AC    # Compile-time single-iteration J_INSNS for self-loop unroll budget sizing
OFF_JIT_FP_START_CYC = 0x3B0   # Compile-time OFF_JIT_FP_CYC snapshot at start of jit_sched_flush (for alignment pad bump)
OFF_JIT_RA_DEPTH = 0x3B4       # Compile-time saved outer RA stack depth (0..3) in JIT_RA_STACK_BASE
OFF_JIT_XPAGE_HOPS = 0x3B8     # Compile-time cross-page JAL inline count in current superblock
OFF_JIT_SP_CNT = 0x3BC         # Compile-time active entries in JIT_SP_CACHE_BASE (0..8)
OFF_JIT_SP_DELTA = 0x3C0       # Compile-time cumulative sp offset delta within current basic block
OFF_JIT_BLK_MAX_INSNS = 0x3C4  # Compile-time max insns for current block (56 Tier-1 / 192 Tier-2)
OFF_JIT_TIER2 = 0x3C8          # 1 while compiling a Tier-2 promoted hot block (0 = Tier-1)
OFF_JIT_TIER2_PROMOTES = 0x3CC # Diagnostic count of Tier-1 -> Tier-2 hot-block promotions
OFF_JIT_RB_CNT = 0x3D0         # Rollback replay: interpreter steps left before the JIT resumes (0 = not replaying)
OFF_JIT_RB_NEXT = 0x3D4        # Rollback replay: (PC after the faulting access) | 1
OFF_JIT_RB_BLK = 0x3D8         # Rollback replay: native start of the block that rolled back
OFF_JIT_RB_GEN = 0x3DC         # Rollback replay: OFF_JIT_GEN at the rollback (block is gone if it changed)
OFF_JIT_ROLLBACKS = 0x3E0      # Diagnostic: total speculative rollbacks
OFF_JIT_ALIAS_TRAP = 0x3E8     # Set by the vec1 handler on cause 10/11 (LDP alias), consumed by jit_spec_rollback
OFF_JIT_RB_ALIAS = 0x3EC       # Rollback replay: 1 = caused by an LDP alias (counted under _NOALIAS_KEY)
OFF_JIT_RB_RETRANS = 0x3E4     # Diagnostic: blocks retranslated because of a repeat-offender access

# Hardware-TLB Fault-PC -> Cold-Stub open-addressed table (1 MiB @ 0x00C80000..0x00D7FFFF,
# 2x expanded to 131,072 entries so lean Tier-1 blocks hold ~28,000 blocks with ZERO FL_FULL flushes!)
# Entry layout (8 B): +0 = faulting lsu_native_pc (0=empty), +4 = stub_native_pc
JIT_FAULT_MAP_BASE = 0x00C80000
JIT_FAULT_MAP_ENTRIES = 131072
JIT_FAULT_MAP_MASK = JIT_FAULT_MAP_ENTRIES - 1
JIT_FAULT_MAP_BYTES = JIT_FAULT_MAP_ENTRIES * 8     # 0x100000 (1 MiB, clear below OEM @ 0xEFF000!)
JIT_FAULT_MAP_WATERMARK = 98304                     # 75% max load factor (~28,000 Tier-1 blocks!)

# Verified Sony VAIO CMS 4.3.0#7 TM5800 HW TLB PTE attributes & IRAM vector slots:
#   local6[0x18] = (guest_phys_page & ~0xFFF) | attr
#   Stock CMS `0x11cb50` fills normal WB RAM page-attr table `local5[95]` with `0x38`
#   (and uncached VGA/ROM 0x80000..0xFFFFF with `0x20`), XORed at `0x117450`:
#     0x67 ^ 0x38 = 0x5F (RW+A+D, WB cacheable RAM, bit 5 SMC = 0)
#     0x25 ^ 0x38 = 0x1D (RO+A, W=0, WB cacheable RAM, bit 5 SMC = 0)
#   IRAM slot = 0x11000 + offset // 8 (IRAM+0x010=0x11002 vec1, +0x080=0x11010 prot, +0x090=0x11012 miss)
from tm5_jit_common import (
    EXT8_OP,
    IRAM_DUMMY_W1,
    IRAM_SLOT_DMA0 as IRAM_SLOT_VEC12,
    IRAM_SLOT_DMA1 as IRAM_SLOT_VEC13,
    IRAM_SLOT_PROT as IRAM_SLOT_TLB_PROT,
    IRAM_SLOT_RMISS as IRAM_SLOT_TLB_MISS,
    IRAM_SLOT_UTLB as IRAM_SLOT_UTLB_MISS,
    IRAM_SLOT_VEC1 as IRAM_SLOT_UNIFIED,
    IRAM_SLOT_WMISS as IRAM_SLOT_TLB_WMISS,
    PTE_RO as HW_TLB_PTE_RO,
    PTE_RW as HW_TLB_PTE_RW,
    PTE_S_RO as HW_TLB_PTE_S_RO,
    PTE_S_RW as HW_TLB_PTE_S_RW,
    emit_hwtlb_flush,
    emit_rule7_publish_loop,
)

# Compile-time stub descriptor queue inside free CMS RAM (+0xB000..+0xBFFF, 128 x 32 B = 4 KiB)
JIT_STUB_QUEUE_BASE = STAGE2_STATE_BASE + 0xB000
JIT_STUB_STRIDE = 32
JIT_STUB_MAX = 128

# Compile-time intra-block PC map (256 x 8 B = 2 KiB @ +0xA000..+0xA7FF):
#   +0x00: guest_pc
#   +0x04: native_pc
JIT_PC_MAP_BASE = STAGE2_STATE_BASE + 0xA000
JIT_PC_MAP_STRIDE = 8

# Tier-1 2-hit hot-block filter bitmap (16,384 bits = 2 KiB @ +0x8000..+0x87FF, contiguous after CODE_PAGE_BITMAP!)
JIT_T1_SEEN_BITMAP = STAGE2_STATE_BASE + 0x8000
JIT_T1_SEEN_BYTES = 2048

# Compile-time pending forward branch fixups (32 x 16 B = 512 B @ +0x1500..+0x16FF):
#   +0x00: br_addr
#   +0x04: br_prefix
#   +0x08: target_guest_pc (0 = resolved intra-block!)
JIT_FWD_FIXUP_BASE = STAGE2_STATE_BASE + 0x1500
JIT_FWD_FIXUP_STRIDE = 16
JIT_MAX_FWD_FIXUPS = 32

# Compile-time 4-wide VLIW window scheduler scratchpad (inside free CMS RAM 0x00442000..0x004431FF)
JIT_SCHED_SLOTS = STAGE2_STATE_BASE + 0x2000   # 128 x 32 B = 4 KiB (cycles 16..143)
JIT_SCHED_WIN = 128
JIT_SCHED_BASE_CYC = 16                        # Cycle offset so 0 means "ready long ago" (unsigned!)
JIT_SCHED_SOFT_LIMIT = 104                     # Auto-flush window when max_cyc >= 16 + 104 = 120
JIT_SCHED_SB = STAGE2_STATE_BASE + 0x3000      # 64 x 4 B = 256 B packed scoreboard (wr|rd<<10|ld<<20)
JIT_SCHED_HDR = STAGE2_STATE_BASE + 0x3100     # 20 x 4 B scheduler state header (+0x00..+0x4F)
JIT_SCHED_ARG = STAGE2_STATE_BASE + 0x3160     # 6 x 4 B argument block (OFF_SA_PATCH for branches)

# Compiled-code VA-page presence bitmap (131,072 bits = 16 KiB @ 0x00444000..0x00447FFF):
# Bit `(va >> 12) & 0x1FFFF` is set whenever a JIT block is compiled on guest VA page `va >> 12`,
# and cleared on `jit_flush` / `jit_init`. Covers 512 MiB of distinct VA pages so single-page
# `sfence.vma va` on data/CoW/stack pages almost never false-flushes the 7.5 MiB JIT code cache.
JIT_CODE_PAGE_BITMAP = STAGE2_STATE_BASE + 0x4000
JIT_CODE_PAGE_BITMAP_BYTES = 16384

# Non-speculative access sites (1024 x 8 B = 8 KiB @ +0xC000..+0xDFFF), direct-mapped on the PC after the access:
#   +0x00: (J_PC + J_ILEN) | 1   +0x04: rollbacks that ended in a completed access (device or unaligned)
# Once a site reaches JIT_NOSPEC_THRESH, new translations perform it outside any CMIT=0 window, and a block that
# still rolls back on it is retranslated in place. Accesses that end in a guest trap never count.
JIT_NOSPEC_BASE = STAGE2_STATE_BASE + 0xC000
JIT_NOSPEC_ENTRIES = 1024
JIT_NOSPEC_THRESH = 4
# The same table counts alias-slot traps (causes 10 and 11) of an access, under its key with this bit flipped: past the
# threshold it stays speculative, but starts a new window if there are live slots, and no later load moves above it.
_NOALIAS_KEY = 0x80000000
JIT_RB_MAX_REPLAY = 255

# Slot 32-byte offsets
OFF_SL_ALU0 = 0x00
OFF_SL_ALU1 = 0x04
OFF_SL_LSU = 0x08
OFF_SL_BRU = 0x0C
OFF_SL_LIT = 0x10
OFF_SL_FLAGS = 0x14
OFF_SL_PATCH = 0x18
OFF_SL_RET = 0x1C

# Slot flag bits
SLF_HAS_ALU0 = 0x001
SLF_HAS_ALU1 = 0x002
SLF_HAS_LSU = 0x004
SLF_HAS_BRU = 0x008
SLF_HAS_LIT = 0x010
SLF_WRITES_FLAGS = 0x020
SLF_ALU0_IS_FLEX = 0x040
SLF_HAS_PATCH_BR = 0x080
SLF_HAS_PATCH_RET = 0x100
SLF_SOLO_LSU = 0x200
SLF_NO_128 = 0x400             # Slot holds IMULS/IMULUS/FDIV/FSQRT: kept in 64-bit form=2 (IMULS by choice, not a silicon limit: QUIRKS 1.6)
SLF_HAS_SPEC_ST = 0x800        # Slot holds CMIT=0 rollback guard (NEVER CMIT=1!)
SLF_CMIT0 = 0x1000             # Slot belongs to an active CMIT=0 speculative sub-window
SLF_FORCE_CMIT1 = 0x2000       # Slot is a closing CMIT=1 commit boundary (branch, d=56 store, or r48..r51 write)

# Header offsets (relative to JIT_SCHED_HDR)
OFF_SH_MAX_CYC = 0x00
OFF_SH_MAX_WR_CYC = 0x04
OFF_SH_MAX_LD_CYC = 0x08
OFF_SH_FLAGS_WR = 0x0C
OFF_SH_FLAGS_RD = 0x10
OFF_SH_ST_CMS = 0x14
OFF_SH_LAST_LSU = 0x18
OFF_SH_BARRIER = 0x1C
OFF_SH_MAX_RET = 0x20
OFF_SH_INIT_HI = 0x24
OFF_SH_BR_BARRIER = 0x28       # Branch/ret barrier only (allows pure-scratch EA ops to hoist over HW-TLB LSUs!)
OFF_SH_MMX_PAIR = 0x2C         # Alternating MMX reg pair for 2-way pipelined MUL: 0=(w30,w31), 1=(w28,w29)
OFF_SH_MMX_FREE = 0x30         # Earliest cycle local5[8..9] is free after prior FILD1 / prior-prior LDR
OFF_SH_MMX_FIST = 0x34         # Cycle of previous MUL's FIST.local.64 (0 if none)
OFF_SH_MMX_LDR = 0x38          # Cycle of previous MUL's LDR.local (0 if none)
OFF_SH_MMX_W = 0x3C            # Packed (pair1_fist << 16) | pair0_fist cycles
OFF_SH_COMMIT_CYC = 0x40       # Max cycle of any non-MUL architectural write/branch (for precise lh-over-MUL hoisting!)
OFF_SH_MMX_RB_PC = 0x44        # Guest PC of oldest in-flight MUL (0 = none; rollback target if hoisted load traps!)
OFF_SH_MMX_RB_CYC = 0x48       # Max c_ldr of in-flight MULs (0 = none)
OFF_SH_SPEC_OK = 0x4C          # 1 when current window may use CMIT=0 + d=40 + ROLLBK (HW-TLB Sv32, non-FP)
OFF_SH_SPEC_PC = 0x50          # Guest PC at start of current CMIT=0 window (0 = unlatched)
OFF_SH_SPEC_ST = 0x54          # Count of gated d=40 stores in current CMIT=0 window (cap at 8!)
OFF_SH_SPEC_HAS_LSU = 0x58     # 1 once any speculative HW-TLB LSU or CMIT=0 guard entered current window
OFF_SH_SCR_CYC = 0x80          # Last cycle touching vec1-scratch r52..r60 (0 = none; +0x60..+0x77 is JIT_SCHED_ARG!)
OFF_SH_EA_BARRIER = 0x84       # Barrier for SAFL_HOIST_EA ops in CMIT=0 mode: branches, returns and CMS stores, not guest stores
# Gated guest stores (STAM, CMIT=0) and loads that move above them (LDP + physical alias hardware, QUIRKS 5.4/5.5).
# The store table, slot count and masks describe the window that starts at BR_BARRIER == OFF_SH_WIN.
OFF_SH_WIN = 0x88
OFF_SH_LDP_BAR = 0x8C          # Earliest cycle for the load being placed when LDP_ON != 0
OFF_SH_LDP_N = 0x90            # Alias slots in use
OFF_SH_LDP_ON = 0x94           # 1 = the load being placed may move above stores, 2 = it did
OFF_SH_ST_OPEN = 0x98          # 1 = the store being placed stays CMIT=0 (0 = it closes the window)
OFF_SH_LD_MIN = 0x9C           # No load moves above this cycle (FENCE, stores that keep aliasing)
OFF_SH_ST_N = 0xA0             # Gated stores in this window
OFF_SH_CLOSE = 0xA4            # Cycle of the latest window-closing store (0 = none)
OFF_SH_MUL_N = 0xAC            # Multiplies in this window
OFF_SH_NOALIAS = 0xA8          # 1 = the access being placed keeps trapping on alias slots
OFF_SH_ST_TAB = 0xC0           # JIT_SCHED_ST_MAX x {rs1, imm, imm + width, cycle}
# The store buffer holds 31 entries and the next one traps (cause 12, QUIRKS 5.5). A guest store takes one, a multiply three
# (two ST.local d=29 and one FIST.local): 12 + 6 * 3 = 30.
JIT_SCHED_ST_MAX = 12
JIT_SCHED_MUL_MAX = 6
JIT_SCHED_LDP_SLOTS = 6        # Slots a STAM mask can name
OFF_SH_LAST_ST = 0x5C          # Cycle of latest guest store in current window (0 = none; loads stay > LAST_ST!)

# Argument offsets (relative to JIT_SCHED_ARG)
OFF_SA_KIND = 0x00
OFF_SA_ATOM = 0x04
OFF_SA_LIT = 0x08
OFF_SA_REGS = 0x0C
OFF_SA_AFLAGS = 0x10
OFF_SA_PATCH = 0x14

# Scheduler atom kinds
SKIND_ALU_FLEX = 0
SKIND_ALU0_LIT = 1
SKIND_ALU1_ONLY = 2
SKIND_LSU_LD = 3
SKIND_LSU_ST = 4
SKIND_BRU = 5

# Scheduler atom flags
SAFL_WRITES_FLAGS = 0x01
SAFL_READS_FLAGS = 0x02
SAFL_IS_LD_CMS = 0x04
SAFL_IS_ST_CMS = 0x08
SAFL_IS_BLOCK_EXIT = 0x10
SAFL_HOIST_EA = 0x10           # ALU-only (kind < SKIND_LSU_LD): hoist EA calc over HW-TLB LSU barrier (respects BR_BARRIER!)
SAFL_HAS_PAIRED_ALU = 0x20
SAFL_ALU0_ONLY = 0x20          # ALU-only (SKIND_ALU_FLEX): pin strictly to ALU0 (e.g. EXT8 0x0C8 zext8/sext8!)
SAFL_HAS_PATCH_BR = 0x40
SAFL_SOLO_LSU = 0x80
SAFL_SPEC_GUARD = 0x2000       # BRU-only: CMIT=0 rollback guard (clear of internal scratch bits 8..12!)
SAFL_SPEC_ST = 0x4000          # LSU-only: gated speculative d=40 store (NEVER emitted with CMIT=1!)

# Stub kinds
STUB_IRQ = 1
STUB_CHAIN = 3
STUB_LOAD = 4
STUB_STORE = 5
STUB_IC = 6
STUB_INTERP = 7
STUB_FMA = 8
STUB_FP_BR = 9
STUB_SSTATUS = 10
STUB_ROLLBACK = 11

# =============================================================================
# Compiler-Private Register Assignments (strictly within r32..r46, r48..r60!)
# NEVER touches r0..r15 (pinned RV32 x1..x15) or r16..r31 (pinned VM state).
# =============================================================================

J_INSN = R_INSN        # r32: fetched 16-bit or 32-bit guest instruction
J_ILEN = R_ILEN        # r33: instruction length (2 or 4)
J_RD = R_RD            # r34: decoded rd (0..31)
J_RS1 = R_RS1          # r35: decoded rs1 (0..31)
J_RS2 = R_RS2          # r36: decoded rs2 (0..31)
J_IMM = R_IMM          # r37: decoded sign-extended immediate
J_OP = R_T0            # r38: decoded sub-op / funct3 / cc / width

J_W0 = R_T1            # r39: molecule w0 for jit_emit_pair
J_W1 = R_T2            # r40: molecule w1 for jit_emit_pair
J_E0 = R_T3            # r41: emitter arg 0 (d / addr / reg)
J_E1 = R_T4            # r42: emitter arg 1 (x / end / base)
J_E2 = R_T5            # r43: emitter arg 2 (y / imm / lit / target)
J_E3 = R_T6            # r44: emitter arg 3 (op / prefix)
J_E4 = R_T7            # r45: scratch / host_rs1 / va_reg
J_E5 = R_T8            # r46: scratch / host_rs2 / val_reg

# Compiler persistent state across instruction translation (r48..r55)
J_CUR = R_A0           # r48: current native write cursor in code cache
J_STUB_PTR = R_A1      # r49: next free 32-byte slot in stub queue
J_STUB_CNT = R_A2      # r50: queued stub count for current block
J_PC = R_A3            # r51: guest PC of current instruction
J_INSNS = R_M0         # r52: compiled instruction count in current block
J_PAGE_END = R_M1      # r53: (start_pc & ~0xFFF) + 0x1000
J_PHYS_BASE = R_M2     # r54: guest physical page base of current 4 KiB code page
J_BLK_START = R_M3     # r55: native entry PC of block being compiled

J_S0 = R_M4            # r56: extra scratch (LSU k / dst_host / stub ptr)
J_S1 = R_M5            # r57: extra scratch (br_addr1 / stub temp)
J_LR = R_LR_SAVE       # r58: link register save

# Encoded TM5800 fixed words (commit=1)
W1_ALU0_COMMIT = 0xC0000000
W1_ALU0_NOP = 0xD4B00000   # commit=1, form=2, ALU0=NOP (0x14B00000)
W1_LSU_COMMIT = 0xA0000000 # commit=1, form=1
W1_BRU_NOP = 0xF4B00000    # commit=1, form=3, ALU0=NOP

# Helper macro to emit compile-time constants into emitter registers and call leaf emitter
def _call_emit_alu0_rr(a: RV32Asm, op: int, d_reg: int, x_reg: int, y_reg: int) -> None:
    """Emit call to `jit_emit_alu0_rr` with runtime host-reg values in (d_reg, x_reg, y_reg)."""
    if d_reg != J_E0:
        a.mov(J_E0, d_reg)
    if x_reg != J_E1:
        a.mov(J_E1, x_reg)
    if y_reg != J_E2:
        a.mov(J_E2, y_reg)
    a.movl(J_E3, op)
    a.call("jit_emit_alu0_rr")


def _call_emit_alu0_imm_const_regs(a: RV32Asm, op: int, d_const: int, x_const: int, imm_reg: int) -> None:
    a.addi(J_E0, 63, d_const)
    a.addi(J_E1, 63, x_const)
    if imm_reg != J_E2:
        a.mov(J_E2, imm_reg)
    a.movl(J_E3, op)
    a.call("jit_emit_alu0_imm")


def _call_emit_br_abs(a: RV32Asm, prefix: int, target_label: str) -> None:
    """Emit a JIT-compiled `br` or `call` to a fixed Stage-2 label address!
    Uses `addl J_E2, 63, target` via an RV32Asm label patch?
    WAIT: RV32Asm only patches branch instructions, not `movl`!
    Instead we compute Stage-2 target addresses at runtime from a tiny pointer table
    or pass the known resolved addresses via a table emitted at finalize time!
    """
    raise NotImplementedError("use _emit_label_addr helper")


# Hardware TM5800 register pinned to each RV32 GPR x0..x31 during compiled JIT execution
RV_TO_HOST = (
    [63]
    + list(range(1, 16))   # x1..x15  -> r1..r15
    + list(range(32, 38))  # x16..x21 -> r32..r37 (R_INSN..R_IMM)
    + list(range(41, 47))  # x22..x27 -> r41..r46 (R_T3..R_T8)
    + list(range(48, 52))  # x28..x31 -> r48..r51 (R_A0..R_A3)
)


class _JitTargetTable:
    """Tracks Stage-2 symbol addresses needed as 32-bit constants by the JIT compiler.

    Since `RV32Asm` only patches branch targets (not `movl` literals), the JIT
    compiler reads exact Stage-2 label addresses (`jit_stub_load_wrap`,
    `jit_stub_store_wrap`, `jit_check_irqs`, `jit_dispatch`, `jit_chain_dispatch`,
    `jit_enter_interp`) via literal loads patched at `finalize()` time.
    """

    SYMBOLS = (
        "jit_stub_load_wrap",
        "jit_stub_store_wrap",
        "check_irqs",
        "jit_check_irqs",
        "jit_dispatch",
        "jit_chain_dispatch",
        "jit_ic_dispatch",
        "jit_enter_interp",
        "jit_spec_rollback",
        "jit_fp_store_w30_canon",
        "jit_fp_fma_d",
        "hw_div",
        "hw_divu",
        "hw_rem",
        "hw_remu",
        "jit_sync_time_hi",
        "jit_ecall_u_fast",
        "jit_ecall_s_fast",
        "jit_sret_fast",
        "jit_csr_recheck_irq",
        "jit_sstatus_recheck",
        "hw_tlb_miss_sv32",
        "hw_tlb_wmiss_sv32",
        "hw_tlb_prot_sv32",
        "hw_utlb_miss",
        "hw_tlb_vec1_dispatch",
    )

    def __init__(self) -> None:
        self.patch_sites: list[tuple[int, str]] = []

    def emit_movl_sym(self, a: RV32Asm, dst_reg: int, sym: str) -> None:
        """Emit `movl dst_reg, <sym_addr>` (patched once `finalize()` resolves labels)."""
        if hasattr(a, "emit_movl_sym_tracked"):
            a.emit_movl_sym_tracked(dst_reg, sym, self)
            return
        off = a.here()
        a.movl(dst_reg, 0x00400000)  # placeholder literal at off+0 (w0)
        self.patch_sites.append((off, sym))

    def patch_binary(self, buf: bytearray, labels: dict[str, int]) -> None:
        for off, sym in self.patch_sites:
            if sym not in labels:
                raise KeyError(f"JIT target symbol not found in Stage-2 labels: {sym}")
            struct.pack_into("<I", buf, off, labels[sym] & MASK32)


# =============================================================================
# 0. Compile-Time Python 64/128-Bit 4-Wide VLIW Packer for Stage-2 JIT Runtime
# =============================================================================

_TM5_LSU_NOP = 0x03B00600
_ALU1_ONLY_OPS = frozenset((0x048, 0x050, 0x058, 0x07B, 0x088, 0x08B, 0x090, 0x093, 0x098, 0x09B, 0x0AB))
_NATIVE_FLAG_OPS = frozenset((0x150, 0x153, 0x160, 0x163, 0x170, 0x173, 0x178, 0x17B, 0x1E3, 0x1F3))


class _PackSlot:
    __slots__ = (
        "alu0",
        "alu1",
        "lsu",
        "bru",
        "lit",
        "has_alu0",
        "alu0_is_flex",
        "has_alu1",
        "has_lsu",
        "has_bru",
        "has_lit",
        "writes_flags",
        "sym_patch",
    )

    def __init__(self) -> None:
        self.alu0: int = TM5_NOP
        self.alu1: int = TM5_NOP
        self.lsu: int = _TM5_LSU_NOP
        self.bru: int = 0
        self.lit: int = 0
        self.has_alu0: bool = False
        self.alu0_is_flex: bool = False
        self.has_alu1: bool = False
        self.has_lsu: bool = False
        self.has_bru: bool = False
        self.has_lit: bool = False
        self.writes_flags: bool = False
        self.sym_patch: tuple[_JitTargetTable, str] | None = None

    def needs_128(self) -> bool:
        if not (self.has_alu0 or self.has_alu1 or self.has_lsu or self.has_bru):
            return False
        if not self.has_bru:
            # 64-bit form=1: ALU1 + LSU (no ALU0)
            if not self.has_alu0 and self.has_lsu:
                return False
            # 64-bit form=2: (ALU1 + ALU0) or (LIT + ALU0) (no LSU)
            if not self.has_lsu and not (self.has_lit and self.has_alu1):
                return False
            return True
        # has_bru: 64-bit form=3 only fits BRU + ALU0 (no ALU1, no LSU, no LIT)
        return self.has_alu1 or self.has_lsu or self.has_lit


class _PackedAsm(RV32Asm):
    """Python-side 64/128-bit 4-wide VLIW basic-block packer wrapping an `RV32Asm`.

    Packs straight-line JIT runtime & compiler basic blocks into real-silicon-safe
    64-bit (`form=1,2,3`) and 16-byte-aligned 128-bit (`form=0`) molecules, strictly
    enforcing ALL 9 Sony VAIO TM5800 hardware rules:
      - Rule 1: Barrel shifter / shladd / 0x07B strictly in ALU1 (`w0`/`w2`).
      - Rule 2: 0x07B -> variable shift RAW/WAR ordering preserved.
      - Rule 3: lsu_delay=2 (>= 2 intervening molecules from reg write to LSU use).
      - Rule 4: load_delay=2 (>= 2 intervening molecules from load to any use/overwrite/branch).
      - Rule 5: MTLR -> 5 molecules before RET/CALL_LINK; 3 NOPs + FENCE before INVAL.
      - Rule 6: commit=True, 16-byte alignment for every 128-bit `form=0` molecule
                (using 1-bundle lookahead 0-cycle promotion!), w3[30:29]==00.
      - Rule 7: FLUSHC/FENCE/INVAL/IO ordering barriers preserved.
      - Rule 8: Never place MFLR at molecule 0 after a label (CALL -> MFLR hazard).
      - Rule 9: st32_cms -> ld32_cms >= 3 molecules (or FENCE).
    """

    def __init__(self, base: RV32Asm) -> None:
        super().__init__()
        self.load_delay = 0
        self.lsu_delay = 0
        self.st_cms_delay = 0
        self._base = base
        self.code = base.code
        self._labels = base._labels
        self._patches = base._patches
        self._slots: list[_PackSlot] = []
        self._wr_cyc: list[int] = [-100] * 64
        self._rd_cyc: list[int] = [-100] * 64
        self._ld_cyc: list[int] = [-100] * 64
        self._flags_wr_cyc: int = -100
        self._flags_rd_cyc: int = -100
        self._st_cms_cyc: int = -100
        self._fpcr_cyc: int = -100
        self._fp_ld_cyc: int = -100
        self._fpu_cyc: int = -100
        self._last_lsu_cyc: int = -100
        self._barrier_cyc: int = 0
        self._max_cyc: int = -1
        self._max_wr_cyc: int = -100
        self._max_ld_cyc: int = -100
        self._after_label: bool = True
        self._last_label: str = ""
        self._after_uncond_br: bool = False
        self._mols: int = 0                       # molecules emitted by _emit_slot_* so far
        self._mtlr_mol: int = -100                # index of the last MTLR on that count

    def uid(self, prefix: str = "L") -> str:
        return self._base.uid(prefix)

    def _reset_bb(self, *, carry_from_end: int | None = None) -> None:
        if carry_from_end is None:
            self._wr_cyc = [-100] * 64
            self._rd_cyc = [-100] * 64
            self._ld_cyc = [-100] * 64
            self._flags_wr_cyc = -100
            self._flags_rd_cyc = -100
            self._st_cms_cyc = -100
            self._fpcr_cyc = -100
            self._fp_ld_cyc = -100
            self._fpu_cyc = -100
            self._max_wr_cyc = -100
            self._max_ld_cyc = -100
        else:
            # Shift residual pipeline cycles relative to next block's cycle 0 (= carry_from_end + 1)
            shift = carry_from_end + 1
            self._wr_cyc = [max(-100, c - shift) for c in self._wr_cyc]
            self._rd_cyc = [-100] * 64
            self._ld_cyc = [max(-100, c - shift) for c in self._ld_cyc]
            self._flags_wr_cyc = max(-100, self._flags_wr_cyc - shift)
            self._flags_rd_cyc = -100
            self._st_cms_cyc = max(-100, self._st_cms_cyc - shift)
            self._fpcr_cyc = max(-100, self._fpcr_cyc - shift)
            self._fpu_cyc = max(-100, self._fpu_cyc - shift)
            self._max_wr_cyc = max(-100, self._max_wr_cyc - shift)
            self._max_ld_cyc = max(-100, self._max_ld_cyc - shift)
        self._slots.clear()
        self._last_lsu_cyc = -100
        self._barrier_cyc = 0
        self._max_cyc = -1

    def _ensure_slot(self, c: int) -> _PackSlot:
        while len(self._slots) <= c:
            self._slots.append(_PackSlot())
        if c > self._max_cyc:
            self._max_cyc = c
        return self._slots[c]

    def _emit_slot_64(self, s: _PackSlot) -> int:
        off = len(self.code)
        self._mols += 1
        if not (s.has_alu0 or s.has_alu1 or s.has_lsu or s.has_bru):
            self.code.extend(struct.pack("<II", TM5_NOP, W1_ALU0_NOP))
        elif s.has_bru:
            self.code.extend(struct.pack("<II", s.bru & MASK32, 0xE0000000 | (s.alu0 & 0x1FFFFFFF)))
        elif s.has_lsu:
            self.code.extend(struct.pack("<II", s.alu1 & MASK32, 0xA0000000 | (s.lsu & 0x1FFFFFFF)))
        else:
            w0 = (s.lit & MASK32) if s.has_lit else (s.alu1 & MASK32)
            self.code.extend(struct.pack("<II", w0, 0xC0000000 | (s.alu0 & 0x1FFFFFFF)))
            if s.sym_patch is not None:
                tbl, sym = s.sym_patch
                tbl.patch_sites.append((off, sym))
        return off

    def _emit_slot_128(self, s: _PackSlot) -> int:
        off = len(self.code)
        self._mols += 1
        assert (off & 15) == 0, f"_PackedAsm internal error: 128-bit emit at unaligned 0x{off:x}"
        # CMS 4.3.0#7 100k-bundle audit: IMULS/IMULUS, SHLD/CATNE20, FBARR, FBRCC are NEVER in form=0!
        if s.has_alu1:
            op1 = (s.alu1 >> 20) & 0xFFF
            assert op1 not in (0x860, 0x868) and (s.alu1 >> 20) != 0x068 and s.alu1 != 0x30B0000E, (
                f"_PackedAsm: forbidden ALU1 atom 0x{s.alu1:08x} in 128-bit form=0"
            )
        if s.has_alu0:
            assert ((s.alu0 >> 20) & 0x1FF) != 0x0D7, (
                f"_PackedAsm: forbidden CATNE20 atom 0x{s.alu0:08x} in 128-bit form=0"
            )
        if s.has_bru:
            assert ((s.bru >> 29) & 7) != 6, (
                f"_PackedAsm: forbidden FBRCC atom 0x{s.bru:08x} in 128-bit form=0"
            )
        if s.has_bru:
            w0 = s.bru & MASK32
            w1 = 0x80000000 | (s.alu0 & 0x1FFFFFFF)
        else:
            w0 = (s.lit & MASK32) if s.has_lit else TM5_NOP
            w1 = s.alu0 & 0x1FFFFFFF
            if s.sym_patch is not None:
                tbl, sym = s.sym_patch
                tbl.patch_sites.append((off, sym))
        w2 = s.alu1 & MASK32
        w3 = 0x80000000 | (s.lsu & 0x1FFFFFFF)
        self.code.extend(struct.pack("<IIII", w0, w1, w2, w3))
        return off

    def _flush_slots(self, *, drain_end: int = -1, track_cyc: int | None = None, carry_fallthrough: bool = False) -> int:
        end_c = max(self._max_cyc, drain_end)
        if end_c < 0:
            self._reset_bb(carry_from_end=None if not carry_fallthrough else -1)
            return len(self.code)
        self._ensure_slot(end_c)
        n = end_c + 1
        tracked_off = len(self.code)
        for i in range(n):
            s = self._slots[i]
            needs128 = s.needs_128()
            cur_off = len(self.code)
            if (cur_off & 15) == 0:
                if needs128 or (i + 1 < n and self._slots[i + 1].needs_128()):
                    emitted_off = self._emit_slot_128(s)
                else:
                    emitted_off = self._emit_slot_64(s)
            else:
                if needs128:
                    # Only reachable at i == 0 if a label landed at +8 and immediately needs 128-bit.
                    self.code.extend(struct.pack("<II", TM5_NOP, W1_ALU0_NOP))
                    emitted_off = self._emit_slot_128(s)
                else:
                    emitted_off = self._emit_slot_64(s)
            if track_cyc is not None and i == track_cyc:
                tracked_off = emitted_off
        self._after_label = False
        self._reset_bb(carry_from_end=end_c if carry_fallthrough else None)
        return tracked_off

    def flush_all(self) -> None:
        drain = max(self._max_ld_cyc + 2, self._max_wr_cyc + 2, self._st_cms_cyc + 2)
        self._flush_slots(drain_end=drain if self._max_cyc >= 0 else -1)

    def here(self) -> int:
        self._flush_slots(carry_fallthrough=True)
        return len(self.code)

    def label(self, name: str) -> None:
        if not self._after_uncond_br:
            # Fallthrough into label: drain load_delay=2 (Rule 1) and carry exact
            # wr_cyc/st_cms_cyc across fallthrough so subsequent LSUs or `ret` see them!
            if name in ("jit_zero_tb_loop", "jsr_sb_loop"):
                drain = max(self._max_ld_cyc + 2, self._max_wr_cyc + 2, self._st_cms_cyc + 2)
                self._flush_slots(drain_end=drain)
            else:
                self._flush_slots(drain_end=self._max_ld_cyc + 2, carry_fallthrough=True)
        else:
            self._flush_slots()
            # Dead code after unconditional branch/ret: 16-byte align target for free!
            if (len(self.code) & 15) == 8:
                self.code.extend(struct.pack("<II", TM5_NOP, W1_ALU0_NOP))
        if name in self._labels:
            raise ValueError(f"duplicate label: {name}")
        self._labels[name] = len(self.code)
        self._after_label = True
        self._last_label = name
        self._after_uncond_br = False

    def _min_cycle_for_regs(
        self,
        reads: tuple[int, ...],
        writes: tuple[int, ...],
        *,
        is_lsu: bool = False,
        writes_flags: bool = False,
        reads_flags: bool = False,
    ) -> int:
        e = self._barrier_cyc
        for r in reads:
            if r in (62, 63):
                continue
            need = self._wr_cyc[r] + (3 if is_lsu else 1)
            if need > e:
                e = need
            ld_need = self._ld_cyc[r] + 3
            if ld_need > e:
                e = ld_need
        for w in writes:
            if w in (62, 63):
                continue
            if self._wr_cyc[w] + 1 > e:
                e = self._wr_cyc[w] + 1
            if self._rd_cyc[w] > e:
                e = self._rd_cyc[w]
            if self._ld_cyc[w] + 3 > e:
                e = self._ld_cyc[w] + 3
        if reads_flags and self._flags_wr_cyc + 1 > e:
            e = self._flags_wr_cyc + 1
        if writes_flags:
            if self._flags_wr_cyc + 1 > e:
                e = self._flags_wr_cyc + 1
            if self._flags_rd_cyc > e:
                e = self._flags_rd_cyc
        return e

    def _record_regs(
        self,
        c: int,
        reads: tuple[int, ...],
        writes: tuple[int, ...],
        *,
        is_load: bool = False,
        writes_flags: bool = False,
        reads_flags: bool = False,
    ) -> None:
        for r in reads:
            if r not in (62, 63) and c > self._rd_cyc[r]:
                self._rd_cyc[r] = c
        for w in writes:
            if w not in (62, 63):
                self._wr_cyc[w] = c
                if c > self._max_wr_cyc:
                    self._max_wr_cyc = c
                if is_load:
                    self._ld_cyc[w] = c
                    if c > self._max_ld_cyc:
                        self._max_ld_cyc = c
        if reads_flags and c > self._flags_rd_cyc:
            self._flags_rd_cyc = c
        if writes_flags:
            self._flags_wr_cyc = c

    def _place_alu_flex(self, atom: int, reads: tuple[int, ...], writes: tuple[int, ...], writes_flags: bool) -> None:
        e = self._min_cycle_for_regs(reads, writes, writes_flags=writes_flags)
        c = e
        while True:
            s = self._ensure_slot(c)
            if writes_flags and s.writes_flags:
                c += 1
                continue
            if not s.has_alu0:
                s.alu0 = atom & 0x1FFFFFFF
                s.has_alu0 = True
                s.alu0_is_flex = True
                break
            if not s.has_alu1:
                s.alu1 = atom & 0x1FFFFFFF
                s.has_alu1 = True
                break
            c += 1
        if writes_flags:
            s.writes_flags = True
        self._record_regs(c, reads, writes, writes_flags=writes_flags)
        self._after_uncond_br = False

    def _place_alu0_lit(
        self,
        atom: int,
        literal: int,
        reads: tuple[int, ...],
        writes: tuple[int, ...],
        writes_flags: bool,
        sym_patch: tuple[_JitTargetTable, str] | None = None,
    ) -> None:
        e = self._min_cycle_for_regs(reads, writes, writes_flags=writes_flags)
        c = e
        while True:
            s = self._ensure_slot(c)
            if s.has_bru or (writes_flags and s.writes_flags):
                c += 1
                continue
            if not s.has_alu0:
                s.alu0 = atom & 0x1FFFFFFF
                s.lit = literal & MASK32
                s.has_alu0 = True
                s.alu0_is_flex = False
                s.has_lit = True
                s.sym_patch = sym_patch
                break
            if s.alu0_is_flex and not s.has_alu1:
                # Move flex ALU0 -> ALU1 to make room for literal ALU0!
                s.alu1 = s.alu0
                s.has_alu1 = True
                s.alu0 = atom & 0x1FFFFFFF
                s.lit = literal & MASK32
                s.alu0_is_flex = False
                s.has_lit = True
                s.sym_patch = sym_patch
                break
            c += 1
        if writes_flags:
            s.writes_flags = True
        self._record_regs(c, reads, writes, writes_flags=writes_flags)
        self._after_uncond_br = False

    def _place_alu1_only(
        self,
        atom: int,
        reads: tuple[int, ...],
        writes: tuple[int, ...],
        *,
        min_cyc: int = 0,
        barrier: bool = False,
    ) -> int:
        e = max(min_cyc, self._min_cycle_for_regs(reads, writes))
        if barrier:
            e = max(e, self._max_cyc + 1)
        c = e
        while True:
            s = self._ensure_slot(c)
            if not s.has_alu1:
                s.alu1 = atom & MASK32
                s.has_alu1 = True
                break
            c += 1
        self._record_regs(c, reads, writes)
        if barrier:
            self._barrier_cyc = c + 1
        self._after_uncond_br = False
        return c

    def emit_movl_sym_tracked(self, dst_reg: int, sym: str, tbl: _JitTargetTable) -> None:
        self._place_alu0_lit(_imm(0x183, dst_reg, 63, 0), 0x00400000, (), (dst_reg,), False, sym_patch=(tbl, sym))

    def alu0(self, atom: int, *, commit: bool | None = None) -> None:
        op = (atom >> 20) & 0x1FF
        if op == 0x14B:
            return  # NOPs are synthesized automatically by exact delay tracking!
        d, x, y = (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63
        reads = (x, y) if (op & 3) == 0 else (x,)
        writes = (d,)
        writes_flags = op in _NATIVE_FLAG_OPS
        self._place_alu_flex(atom, reads, writes, writes_flags)

    def alu0_lit(self, atom: int, literal: int, *, commit: bool | None = None) -> None:
        op = (atom >> 20) & 0x1FF
        d, x = (atom >> 14) & 63, (atom >> 8) & 63
        writes_flags = op in _NATIVE_FLAG_OPS
        self._place_alu0_lit(atom, literal, (x,), (d,), writes_flags)

    def alu1(self, slot1_word: int, *, commit: bool | None = None) -> None:
        w = slot1_word & MASK32
        if w == TM5_NOP:
            return
        top3 = (w >> 29) & 7
        op = (w >> 20) & 0x1FF
        d, x, y = (w >> 14) & 63, (w >> 8) & 63, (w >> 2) & 63
        if (w & 0xFFFFFF03) == 0x46803A03:  # MTLR y
            self._place_alu1_only(w, (y,), (), barrier=True)
        elif w == 0x44800000:  # INVAL
            self._place_alu1_only(w, (), (), barrier=True)
        elif (w & 0xFFF00000) == 0x46000000:  # MFLR / RDCSR
            # Rule 8: never MFLR at molecule 0 of a CALL target!
            min_c = 1 if (self._after_label and (w & 0xFFC0FFFF) == 0x46003A03) else 0
            self._place_alu1_only(w, (), (d,), min_cyc=min_c, barrier=(w & 0xFFC0FFFF) != 0x46003A03)
        elif (w & 0xFFF00000) == 0x4E000000:
            self._place_alu1_only(w, (), (d,), barrier=True)
        elif top3 == 0:
            reads = (x, y) if (op & 3) == 0 else (x,)
            self._place_alu1_only(w, reads, (d,))
        elif 0x308 <= ((w >> 20) & 0xFFF) <= 0x3EF:
            min_c = max(0, self._fpcr_cyc + 2, self._fp_ld_cyc + 2, self._fpu_cyc + 4)
            c = self._place_alu1_only(w, (), (), min_cyc=min_c, barrier=True)
            self._fpu_cyc = c
        else:
            self._place_alu1_only(w, (), (), barrier=True)

    def mtlr(self, y: int, *, commit: bool | None = None) -> None:
        # Rule 5: `_br_raw` keeps RET/CALL_LINK MTLR_RET_GAP molecules away; other work may fill them.
        c = self._place_alu1_only(0x46803A03 | ((y & 63) << 2), (y,), (), min_cyc=max(self._last_lsu_cyc, 0))
        self._mtlr_mol = self._mols + c

    def mtlr_settle(self) -> None:
        # For a path that may CALL soon after an early MTLR: that the CALL's own link write then wins is not proven.
        self._flush_slots(carry_fallthrough=True)
        for _ in range(s2.MTLR_RET_GAP):
            self.code.extend(struct.pack("<II", TM5_NOP, W1_ALU0_NOP))

    def mtlr_inval(self, y: int, *, commit: bool | None = None) -> None:
        # Rule 5/7: MTLR followed by exactly 3 NOPs + FENCE before INVAL.
        self._place_alu1_only(0x46803A03 | ((y & 63) << 2), (y,), (), barrier=True)
        self._flush_slots(carry_fallthrough=False)
        for _ in range(3):
            self.code.extend(struct.pack("<II", TM5_NOP, W1_ALU0_NOP))
        self.code.extend(struct.pack("<II", TM5_NOP, W1_LSU_COMMIT | 0x02C00003))
        self._after_uncond_br = False

    def nop(self, *, commit: bool | None = None) -> None:
        return  # Automatic delay tracking replaces manual hazard NOPs!

    def lsu(self, atom: int, *, commit: bool | None = None) -> None:
        a_w = atom & 0x1FFFFFFF
        op = (a_w >> 20) & 0x1FF
        d, x, y = (a_w >> 14) & 63, (a_w >> 8) & 63, (a_w >> 2) & 63
        is_fence = a_w == 0x02C00003
        is_flushc = op == 0x024
        is_load = op in (0x040, 0x050, 0x058)
        is_store = op in (0x044, 0x054, 0x05C)
        is_fp_ld = op in (0x080, 0x088, 0x090, 0x0B0, 0x0B8)
        is_fp_st = op in (0x084, 0x08C, 0x094, 0x0B4, 0x0BC)
        is_ld_cms = (op == 0x050 and x == 20) or (op == 0x040 and x in (16, 17, 18)) or (is_fp_ld and x in (4, 20))
        is_st_cms = (op == 0x044 and d in (12, 28, 16, 24)) or (is_fp_st and d in (12, 28))
        is_io = (is_load and x in (17, 18)) or (is_store and d in (10, 25))

        if is_fence:
            e = max(self._barrier_cyc, self._last_lsu_cyc + 1, self._max_cyc + 1)
            reads: tuple[int, ...] = ()
            writes: tuple[int, ...] = ()
        elif is_flushc:
            reads = (y,)
            writes = ()
            e = max(self._min_cycle_for_regs(reads, writes, is_lsu=True), self._last_lsu_cyc + 1, self._max_cyc + 1)
        elif is_fp_ld:
            reads = (y,)
            writes = ()
            e = max(self._min_cycle_for_regs(reads, writes, is_lsu=True), self._last_lsu_cyc + 1)
            if is_ld_cms and self._st_cms_cyc + 3 > e:
                e = self._st_cms_cyc + 3
        elif is_fp_st:
            reads = (y,)
            writes = ()
            e = max(
                self._min_cycle_for_regs(reads, writes, is_lsu=True),
                self._last_lsu_cyc + 1,
                self._fpu_cyc + 5,
                self._fp_ld_cyc + 5,
            )
        elif is_load:
            reads = (y,)
            writes = (d,)
            e = max(self._min_cycle_for_regs(reads, writes, is_lsu=True), self._last_lsu_cyc + 1)
            if is_ld_cms and self._st_cms_cyc + 3 > e:
                e = self._st_cms_cyc + 3
            if is_io:
                e = max(e, self._max_cyc + 1)
        elif is_store:
            reads = (x, y)
            writes = ()
            e = max(self._min_cycle_for_regs(reads, writes, is_lsu=True), self._last_lsu_cyc + 1)
            if is_io:
                e = max(e, self._max_cyc + 1)
        else:
            reads = (x, y)
            writes = ()
            e = max(self._min_cycle_for_regs(reads, writes, is_lsu=True), self._last_lsu_cyc + 1, self._max_cyc + 1)

        # Cross-br_cc Rule 3 & Rule 9 guard: an incoming `br_cc` could be at cycle -1
        # with a register write or st32_cms in cycle -1; placing non-loop label LSUs at
        # cycle >= 2 guarantees distance >= 3 without adding NOPs to every `br_cc`!
        if self._after_label and self._last_label not in ("jit_zero_tb_loop", "jsr_sb_loop"):
            if e < 2:
                e = 2

        c = e
        while True:
            s = self._ensure_slot(c)
            if not s.has_lsu:
                s.lsu = a_w
                s.has_lsu = True
                break
            c += 1

        self._record_regs(c, reads, writes, is_load=is_load)
        self._last_lsu_cyc = c
        if is_st_cms:
            self._st_cms_cyc = c
        if op in (0x080, 0x088, 0x090):
            self._fp_ld_cyc = c
        if op in (0x0B0, 0x0B8):  # FLDSR / FLDCR
            self._fpcr_cyc = c
        if op == 0x0B0:  # FLDSR -> FSTSR >= 5
            self._fpu_cyc = max(self._fpu_cyc, c)
        if is_fence:
            self._st_cms_cyc = -100
            self._barrier_cyc = c + 1
        elif is_flushc or is_io:
            self._barrier_cyc = c + 1
        self._after_uncond_br = False

    def br(self, target: str, *, commit: bool | None = None) -> None:
        # Internal JIT labels are guarded on entry by `_PackedAsm.lsu()` (`_after_label`),
        # so internal unconditional `br` only needs `load_delay=2` drain (not 2 dead NOPs!).
        # External Stage-2 labels (e.g. `check_irqs`, `interp_loop`) still drain everything.
        is_internal = target.startswith((
            "jit_", "jcg_", "jcb_", "jcf_", "jfb_", "jai_", "jar_", "jld_", "jst_",
            "jbr_", "jjal", "js", "jrth_", "jeai_", "jsh_", "jmd_", "jdsi_",
            "jpmf_", "jecall_", "jccr_", "jcss_", "jct_", "jcsr_",
            "jc0_", "jc1_", "jc2_", "jc_", "j32_",
        ))
        self._next_br_drain_lsu = not is_internal
        try:
            super().br(target, commit=commit)
        finally:
            self._next_br_drain_lsu = None

    def _br_raw(self, word: int, *, commit: bool | None = None) -> int:
        is_cond = ((word >> 29) & 7) == 5
        drain_lsu = getattr(self, "_next_br_drain_lsu", None)
        if drain_lsu is None:
            drain_lsu = not is_cond
        e = max(self._barrier_cyc, self._max_cyc)
        if e < 0:
            e = 0
        if is_cond and self._flags_wr_cyc + 1 > e:
            e = self._flags_wr_cyc + 1
        # Rule 4: drain load_delay=2 across ALL branches/calls/rets!
        if self._max_ld_cyc + 2 > e:
            e = self._max_ld_cyc + 2
        # Rule 10/11: drain FLDCR/FLD -> FPU >= 2 across branches/rets!
        if self._fpcr_cyc + 1 > e:
            e = self._fpcr_cyc + 1
        if self._fp_ld_cyc + 1 > e:
            e = self._fp_ld_cyc + 1
        # Rule 3 & 9: drain lsu_delay=2 & st_cms_delay=2 across external br/call/ret!
        if drain_lsu:
            if self._max_wr_cyc + 2 > e:
                e = self._max_wr_cyc + 2
            if self._st_cms_cyc + 2 > e:
                e = self._st_cms_cyc + 2
            if self._after_label and e < 2:
                e = 2
        # Rule 5: RET/CALL_LINK, and any unconditional branch (a RET may follow at its target)
        if word in (0, 0x02000000):
            e = max(e, self._mtlr_mol - self._mols + s2.MTLR_RET_GAP + 1)
        elif not is_cond:
            e = max(e, self._mtlr_mol - self._mols + s2.MTLR_RET_GAP)
        c = e
        while True:
            s = self._ensure_slot(c)
            if not s.has_bru and not s.has_lit:
                s.bru = word & MASK32
                s.has_bru = True
                break
            c += 1
        br_off = self._flush_slots(track_cyc=c, carry_fallthrough=is_cond)
        self._after_uncond_br = not is_cond
        return br_off


# =============================================================================
# 1. Low-Level Runtime & Code Publication Subroutines
# =============================================================================

def _emit_pipelined_reg_sync(a: RV32Asm, indices: list[int], *, store: bool) -> None:
    """Emit 3-way pointer-pipelined CMS-RAM save/restore of RV32 GPR `indices`
    using ONLY R_M0, R_M1, R_M2 (r52..r54) — zero `lsu_delay` NOPs and preserves
    ALL 31 pinned RV32 regs plus R_T0..R_T2 and R_M5!"""
    ptrs = (R_M0, R_M1, R_M2)
    n = len(indices)
    # Preload up to 3 initial addresses (separated by >=2 bundles before their first LSU!)
    init_k = min(3, n)
    for k in range(init_k):
        a.addi(ptrs[k], R_STATE, indices[k] * 4)
    if init_k < 3:
        for _ in range(3 - init_k):
            a.nop()
    for i, idx in enumerate(indices):
        p = ptrs[i % 3]
        h = RV_TO_HOST[idx]
        if store:
            a.st32_cms(p, h)
        else:
            a.ld32_cms(h, p)
        if i + 3 < n:
            a.addi(p, p, (indices[i + 3] - idx) * 4)


def _emit_nospec_slot(a: RV32Asm, dst: int, key: int, tmp: int) -> None:
    """dst = JIT_NOSPEC_BASE entry for key = (PC after the access) | 1."""
    a.shri(dst, key, 1)
    a.shri(tmp, key, 11)
    a.xor(dst, dst, tmp)
    a.andl(dst, dst, JIT_NOSPEC_ENTRIES - 1)
    a.shli(dst, dst, 3)
    a.addl(dst, dst, JIT_NOSPEC_BASE)


def _emit_eff_satp(a: RV32Asm, dst: int, tmp: int) -> None:
    """Compute canonical TB `satp` tag in `dst` (clobbers `tmp` and flags):
    For Sv32 S-mode kernel code (`R_SATP < 0 && R_PRIV != 0 && R_PC >= 0xC0000000`),
    returns `0x80000000` so every Linux process shares ONE hot compiled copy of the
    kernel instead of duplicating the entire kernel per user ASID.
    """
    keep = a.uid("esatp_keep")
    a.mov(dst, R_SATP)
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_GE, keep)
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, keep)
    a.movl(tmp, 0xC0000000)
    a.cmp(R_PC, tmp)
    a.br_cc(CC_B, keep)
    a.movl(dst, 0x80000000)
    a.label(keep)


def _emit_tag_flags_fs(a: RV32Asm, dst: int, eff_satp_reg: int, tmp: int) -> None:
    """OR bit 3 (`FS_DIRTY = 8`) into `dst` iff `eff_satp_reg != 0x80000000` (not Sv32 S-mode
    kernel) AND `sstatus.FS == Dirty (0x6000)`.
    Excluding `FS_DIRTY` from global Sv32 kernel TB tags prevents `handle_exception` and kernel
    blocks from thrashing whenever user processes alternate between FP-Dirty and non-FP states!
    """
    skip = a.uid("tfl_nofs")
    a.cmpl(eff_satp_reg, 0x80000000)
    a.br_cc(CC_E, skip)
    a.shli(tmp, R_SSTATUS, 1)
    a.and_(tmp, tmp, R_SSTATUS)
    a.shri(tmp, tmp, 11)
    a.andi(tmp, tmp, 8)
    a.or_(dst, dst, tmp)
    a.label(skip)


def _emit_br_if_sv32_kernel(a: RV32Asm, target: str) -> None:
    """Branch if the block being compiled is Sv32 S-mode kernel code, which never gets inline FP."""
    no = a.uid("not_krn")
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_GE, no)
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, no)
    a.movl(R_TMP, 0xC0000000)
    a.cmp(R_PC, R_TMP)
    a.br_cc(CC_AE, target)
    a.label(no)


def _emit_fp_fs_guard(a: RV32Asm, fail_label: str = "jcb_end_interp") -> None:
    """Guard inline HW FP compilation: require `sstatus.FS == Dirty (0x6000)` AND NOT Sv32 S-mode
    kernel (`R_SATP < 0 && R_PRIV != 0 && R_PC >= 0xC0000000`, matching `_emit_tag_flags_fs`)."""
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, fail_label)
    _emit_br_if_sv32_kernel(a, fail_label)


def _emit_jit_runtime(
    a: RV32Asm,
    syms: _JitTargetTable,
    *,
    i8042_fifo: bool = False,
    debug_vga: bool = False,
    vga_sel: int = 25,
    pci_passthru: bool = False,
    enable_hw_tlb: bool = False,
    hw_tsc_time: bool = False,
) -> None:
    """Emit `jit_init`, `jit_flush`, `jit_sync_*`, `jit_stub_*_wrap`,
    `jit_publish_range`, `jit_main_entry`, `jit_enter_interp`, `jit_dispatch`,
    and `jit_chain_dispatch`."""

    # --- jit_sync_lo_to_mem (leaf): store pinned x1..x15 -> R_STATE + 4..60 ---
    a.label("jit_sync_lo_to_mem")
    _emit_pipelined_reg_sync(a, list(range(1, 16)), store=True)
    a.ret()

    # --- jit_sync_to_mem (leaf): store ALL 31 pinned x1..x31 -> R_STATE + 4..124 ---
    a.label("jit_sync_to_mem")
    _emit_pipelined_reg_sync(a, list(range(1, 16)), store=True)
    # Fall through into jit_sync_hi_to_mem!

    # --- jit_sync_hi_to_mem (leaf): store pinned x16..x31 -> R_STATE + 64..124 ---
    # Preserves R_T0..R_T2, R_M5, and all x1..x15!
    a.label("jit_sync_hi_to_mem")
    _emit_pipelined_reg_sync(a, list(range(16, 32)), store=True)
    a.ret()

    # --- jit_sync_from_mem (leaf): load ALL 31 pinned x1..x31 from R_STATE + 4..124 ---
    a.label("jit_sync_from_mem")
    _emit_pipelined_reg_sync(a, list(range(1, 16)), store=False)
    # Fall through into jit_sync_hi_from_mem!

    # --- jit_sync_hi_from_mem (leaf): load pinned x16..x31 from R_STATE + 64..124 ---
    # Preserves R_T0..R_T2, R_M5, and all x1..x15!
    a.label("jit_sync_hi_from_mem")
    _emit_pipelined_reg_sync(a, list(range(16, 32)), store=False)
    a.nop()
    a.nop()
    a.ret()

    # --- jit_sync_a03_from_mem (leaf): reload ONLY x28..x31 (r48..r51) after stub trap ---
    a.label("jit_sync_a03_from_mem")
    _emit_pipelined_reg_sync(a, [28, 29, 30, 31], store=False)
    a.nop()
    a.nop()
    a.ret()

    # --- jit_fp_store_w30_canon (leaf): store pre-converted FE2D|4 w30 -> [R_M0], canonicalize qNaN ---
    # Caller issued `fe2d(30, wi, update_sr=True)` >= 4 cycles before `call`.
    # If the rounded f64 has biased exp == 0 (subnormal/zero), sets bit 30 (0x40000000) in R_FP_DIRTY
    # so `jit_fp_sync_to_mem` enforces exact RISC-V tininess-after-rounding on UF!
    # Preserves ALL 31 RV32 GPRs, R_T0..R_T2, R_M4, R_M5! Clobbers R_M0..R_M3, R_TMP.
    a.label("jit_fp_store_w30_canon")
    a.addi(R_M1, R_M0, 4)
    a.nop()
    a.fst64_cms(R_M0, 30)
    a.ld32_cms(R_M2, R_M0)            # lo (TM5Asm enforces Rule 9 st->ld >= 3 automatically)
    a.ld32_cms(R_M3, R_M1)            # hi
    a.testl(R_M3, 0x7FF00000)
    a.br_cc(CC_NE, "jfp_sw30_chknan")
    a.orl(R_FP_DIRTY, R_FP_DIRTY, 0x40000000)  # allow_uf bit for tininess-after-rounding!
    a.br("jfp_sw30_ok")
    a.label("jfp_sw30_chknan")
    a.andl(R_TMP, R_M3, 0x7FFFFFFF)
    a.cmpl(R_TMP, 0x7FF00000)
    a.br_cc(CC_B, "jfp_sw30_ok")
    a.br_cc(CC_A, "jfp_sw30_nan")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "jfp_sw30_ok")
    a.label("jfp_sw30_nan")
    a.movl(R_TMP, 0x7FF80000)
    a.st32_cms(R_M0, 63)
    a.st32_cms(R_M1, R_TMP)
    a.label("jfp_sw30_ok")
    a.ret()

    # --- jit_fp_sync_from_mem (leaf): load w0..w29 from OFF_F_BASE, ensure FPCR=0x027F & FPSR=0 ---
    # Uses ONLY R_M0, R_M1, R_M2, R_TMP (preserves all 31 GPRs, R_T0..R_T2, R_M3..R_M5).
    a.label("jit_fp_sync_from_mem")
    a.ld_state(R_M0, s2.OFF_JIT_FP_SYNC)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "jfp_sfm_ret")
    a.ld_state(R_M0, s2.OFF_HW_FPCR)
    a.cmpl(R_M0, 0x027F)
    a.br_cc(CC_E, "jfp_sfm_fpcr_ok")
    a.movl(R_M0, 0x027F)
    a.st_state(s2.OFF_HW_FPCR, R_M0)
    a.addl(R_TMP, R_STATE, s2.OFF_HW_FPCR)
    a.fldcr_cms(R_TMP)
    a.label("jfp_sfm_fpcr_ok")
    # Clear TM5800 hardware FPSR sticky flags before entering JIT
    a.addl(R_TMP, R_STATE, s2.OFF_FP_SCRATCH + 12)
    a.st32_cms(R_TMP, 63)
    a.fldsr_cms(R_TMP)
    # 3-way pointer-pipelined fld64_cms w0..w24 -> ZERO lsu_delay NOPs! (w25..w31 free for zero-FLDCR Dekker FMA & 2-way IMULS!)
    ptrs = (R_M0, R_M1, R_M2)
    for k in range(3):
        a.addl(ptrs[k], R_STATE, s2.OFF_F_BASE + k * 8)
    for i in range(25):
        p = ptrs[i % 3]
        a.fld64_cms(i, p)
        if i + 3 < 25:
            a.addi(p, p, 24)
    a.mov(R_FP_DIRTY, 63)
    a.st_state(s2.OFF_JIT_FP_DIRTY, 63)
    a.st_state(s2.OFF_JIT_FP_SYNC, 63)
    a.label("jfp_sfm_ret")
    a.ret()

    # --- jit_fp_sync_to_mem (fast-path leaf 2 bundles when R_FP_DIRTY==0; non-leaf if dirty) ---
    # Flushes dirty w0..w29 (bits 0..29 of R_FP_DIRTY) via FE2D|4 -> OFF_F_BASE with canonical NaNs,
    # harvests HW FPSR sticky flags (IE/ZE/OE/UE/PE) -> RISC-V OFF_FCSR fflags (with tininess-after-rounding),
    # clears HW FPSR & R_FP_DIRTY. Preserves ALL 31 RV32 GPRs, R_T0..R_T2, R_M4, R_M5!
    a.label("jit_fp_sync_to_mem")
    a.cmpi(R_FP_DIRTY, 0)
    a.br_cc(CC_E, "jfp_stm_fast_ret")
    a.push_lr(J_LR)
    a.ld_state(R_M0, s2.OFF_HW_FPCR)
    a.cmpl(R_M0, 0x027F)
    a.br_cc(CC_E, "jfp_stm_fpcr_ok")
    a.movl(R_M0, 0x027F)
    a.st_state(s2.OFF_HW_FPCR, R_M0)
    a.addl(R_TMP, R_STATE, s2.OFF_HW_FPCR)
    a.fldcr_cms(R_TMP)
    a.label("jfp_stm_fpcr_ok")
    for i in range(25):
        nxt = f"jfp_stm_skip_{i}"
        a.testl(R_FP_DIRTY, 1 << i)
        a.br_cc(CC_E, nxt)
        a.fe2d(30, i, update_sr=True)
        a.addl(R_M0, R_STATE, s2.OFF_F_BASE + i * 8)
        a.call("jit_fp_store_w30_canon")
        a.label(nxt)
    # Harvest TM5800 hardware FPSR (16-bit) -> RISC-V OFF_FCSR bits 4:0 (NV/DZ/OF/UF/NX)
    a.addl(R_M0, R_STATE, s2.OFF_FP_SCRATCH + 12)
    a.fstsr16_cms(R_M0)
    a.ld32_cms(R_M1, R_M0)
    a.mov(R_M2, 63)
    a.testi(R_M1, 0x01)               # IE -> NV (0x10)
    a.br_cc(CC_E, "jfp_stm_ze")
    a.ori(R_M2, R_M2, 0x10)
    a.label("jfp_stm_ze")
    a.testi(R_M1, 0x04)               # ZE -> DZ (0x08)
    a.br_cc(CC_E, "jfp_stm_oe")
    a.ori(R_M2, R_M2, 0x08)
    a.label("jfp_stm_oe")
    a.testi(R_M1, 0x08)               # OE -> OF (0x04)
    a.br_cc(CC_E, "jfp_stm_pe")
    a.ori(R_M2, R_M2, 0x04)
    a.label("jfp_stm_pe")
    a.testi(R_M1, 0x20)               # PE -> NX (0x01) (+ UF iff UE && allow_uf bit 30)
    a.br_cc(CC_E, "jfp_stm_apply_sr")
    a.ori(R_M2, R_M2, 0x01)
    a.testi(R_M1, 0x10)
    a.br_cc(CC_E, "jfp_stm_apply_sr")
    a.testl(R_FP_DIRTY, 0x40000000)
    a.br_cc(CC_E, "jfp_stm_apply_sr")
    a.ori(R_M2, R_M2, 0x02)
    a.label("jfp_stm_apply_sr")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "jfp_stm_clr_sr")
    a.ld_state(R_M3, s2.OFF_FCSR)
    a.or_(R_M3, R_M3, R_M2)
    a.st_state(s2.OFF_FCSR, R_M3)
    a.label("jfp_stm_clr_sr")
    # Clear HW FPSR so flags are never double-counted if returning to JIT (e.g. stub load/store)
    a.st32_cms(R_M0, 63)
    a.fldsr_cms(R_M0)
    a.mov(R_FP_DIRTY, 63)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jfp_stm_fast_ret")
    a.ret()

    # --- jit_fp_fma_d: zero-sync exact IEEE-754 binary64 FMA for JIT ---
    # Inputs: OFF_FMA_SCRATCH +0/+8/+16 = f64 (a, b, c), R_T0 = op (0=FMADD,1=FMSUB,2=FNMSUB,3=FNMADD).
    # Outputs: w30 = exact IEEE-754 f64 result (ext80); exact fflags raised in HW FPSR / OFF_FCSR.
    # Preserves ALL 31 pinned RV32 GPRs, w0..w29, FPCR=0x027F, and HW FPSR!
    #
    # Exact leaf fast path (using shared TM5Asm.fst80_cms from 68040):
    #   Evaluates p = RN_64(a'*b) and s = RN_64(p + c') in 80-bit PC=3 (no update_sr).
    #   When s is strictly normal in binary64 (0x3C02 <= exp_s <= 0x43FE), no cancellation
    #   occurred (exp_p <= exp_s + 1, so total |s - (a'*b+c')| <= 1.5 ulp_64(s)), and
    #   low11(s) is strictly outside [0x7FE..0x002] and [0x3FE..0x402] (checked in one shot via
    #   ((s_lo + 2) & 0x3FF) > 4), RN_53(s) is mathematically proven bit-identical to exact
    #   single-rounded IEEE-754 binary64 FMA and strictly inexact (fflags = {NX}), returning
    #   as a leaf with zero w26..w29 flush/reload and zero stack push/pop!
    #   Any edge case (Inf/NaN, zero, overflow/underflow, cancellation, midpoint/exact tie)
    #   falls through cleanly to the full Veltkamp/Dekker + bracket slow path (`fpu_hw_exact_fma64`).
    a.label("jit_fp_fma_d")
    a.addl(R_M0, R_STATE, s2.OFF_FMA_SCRATCH)   # bundle 0 (satisfies Rule 8 CALL->MFLR!)
    a.addi(R_M1, R_M0, 4)                        # &a_hi
    a.addi(R_M2, R_M0, 20)                       # &c_hi
    a.movl(R_TMP, 0x80000000)
    a.testi(R_T0, 2)
    a.br_cc(CC_E, "jfpfma_f_no_nega")
    a.ld32_cms(R_M3, R_M1)
    a.xor(R_M3, R_M3, R_TMP)
    a.st32_cms(R_M1, R_M3)
    a.label("jfpfma_f_no_nega")
    a.testi(R_T0, 1)
    a.br_cc(CC_E, "jfpfma_f_no_negc")
    a.ld32_cms(R_M3, R_M2)
    a.xor(R_M3, R_M3, R_TMP)
    a.st32_cms(R_M2, R_M3)
    a.label("jfpfma_f_no_negc")
    a.mov(R_T0, 63)                              # signs now applied in OFF_FMA_SCRATCH!
    # Switch HW FPCR to 0x037F (PC=3 64-bit ext80, RNE)
    a.movl(R_M4, 0x037F)
    a.addl(R_M5, R_STATE, s2.OFF_HW_FPCR)
    a.st32_cms(R_M5, R_M4)
    a.addi(R_M1, R_M0, 8)                        # &b
    a.addi(R_M2, R_M0, 16)                       # &c'
    a.fldcr_cms(R_M5)
    a.fld64_cms(30, R_M0)                        # w30 = a'
    a.fld64_cms(31, R_M1)                        # w31 = b
    a.fmul(30, 30, 31)                           # w30 = p = RN_64(a' * b) (no update_sr!)
    a.fld64_cms(31, R_M2)                        # w31 = c' (hides fmul latency!)
    a.addl(R_M4, R_STATE, s2.OFF_FP_SCRATCH)     # &scratch_lo
    a.addi(R_M5, R_M4, 8)                        # &scratch_se
    a.fst80_cms(R_M4, R_M5, 30)                  # spill p -> [R_M4..R_M5]
    a.fadd(31, 30, 31)                           # w31 = s = RN_64(p + c') (no update_sr!)
    a.ld32_cms(R_T1, R_M5)                       # p_se (hides fadd -> fst80_cms latency!)
    a.andl(R_T1, R_T1, 0x7FFF)                   # R_T1 = exp_p
    a.fst80_cms(R_M4, R_M5, 31)                  # spill s -> [R_M4..R_M5]
    a.ld32_cms(R_M1, R_M4)                       # R_M1 = s_lo (low 32 bits of 64-bit sig)
    a.ld32_cms(R_M2, R_M5)                       # s_se
    a.andl(R_M2, R_M2, 0x7FFF)                   # R_M2 = exp_s
    # 1. Check 0x3C02 <= exp_s <= 0x43FE (strictly normal binary64, catches Inf/NaN/0/ovf/udf)
    a.addl(R_TMP, R_M2, (-0x3C02) & MASK32)
    a.cmpl(R_TMP, 0x43FE - 0x3C02)
    a.br_cc(CC_A, "jfpfma_slow")
    # 2. Check exp_p <= exp_s + 1 (no cancellation -> |s - (a'*b+c')| <= 1.5 ulp_64(s))
    a.addi(R_TMP, R_M2, 1)
    a.cmp(R_T1, R_TMP)
    a.br_cc(CC_A, "jfpfma_slow")
    # 3. Check low11(s) not in [0x7FE..0x002] or [0x3FE..0x402] -> ((s_lo + 2) & 0x3FF) > 4
    a.addi(R_TMP, R_M1, 2)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.cmpi(R_TMP, 4)
    a.br_cc(CC_BE, "jfpfma_slow")
    # FAST EXACT HIT: round w31 -> binary64 via fe2d (raises PE/NX only!), reload as ext80 into w30,
    # restore FPCR=0x027F, and leaf ret! (fe2d produces 'f64' format; fst64+fld64 yields 'ext80'!)
    a.fe2d(30, 31, update_sr=True)
    a.movl(R_M2, 0x027F)
    a.addl(R_M5, R_STATE, s2.OFF_HW_FPCR)
    a.st32_cms(R_M5, R_M2)
    a.fst64_cms(R_M4, 30)
    a.fld64_cms(30, R_M4)
    a.fldcr_cms(R_M5)
    a.ret()

    # Slow path: full exact Dekker/TwoProduct/TwoSum + bracket (`fpu_hw_exact_fma64`)
    a.label("jfpfma_slow")
    a.push_lr(J_LR)
    a.push(R_A0)
    a.push(R_A1)
    a.push(R_A2)
    a.push(R_A3)
    a.push(R_IMM)
    # w25..w31 are permanent scratch regs (never pinned), so fpu_hw_exact_fma64 preserves all pinned w0..w24!
    # Save 16-bit HW FPSR to OFF_FMA_SCRATCH + 24 (zero full 32-bit slot first for clean fldsr!)
    a.addl(R_M0, R_STATE, s2.OFF_FMA_SCRATCH + 24)
    a.st32_cms(R_M0, 63)
    a.fstsr16_cms(R_M0)
    # Call exact IEEE-754 binary64 FMA with R_IMM = 0 (RNE); preserves r32..r36, r41..r46, w0..w25!
    a.mov(R_IMM, 63)
    a.call("fpu_hw_exact_fma64")
    # Store exact f64 result (R_A0, R_A1) -> OFF_FMA_SCRATCH +0/+4 and restore OFF_HW_FPCR = 0x027F
    a.addl(R_M0, R_STATE, s2.OFF_FMA_SCRATCH)
    a.addi(R_M1, R_M0, 4)
    a.movl(R_M4, 0x027F)
    a.st32_cms(R_M0, R_A0)
    a.st32_cms(R_M1, R_A1)
    a.st_state(s2.OFF_HW_FPCR, R_M4)
    # Reload w30 = FMA result, FPCR = 0x027F, and saved HW FPSR
    a.fld64_cms(30, R_M0)
    a.addl(R_M1, R_STATE, s2.OFF_HW_FPCR)
    a.addl(R_M2, R_STATE, s2.OFF_FMA_SCRATCH + 24)
    a.fldcr_cms(R_M1)
    a.fldsr_cms(R_M2)
    # Pop saved regs (drains fld64/fldcr/fldsr latencies before mtlr + ret!)
    a.pop(R_IMM)
    a.pop(R_A3)
    a.pop(R_A2)
    a.pop(R_A1)
    a.pop(R_A0)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_stub_load_wrap (non-leaf): R_M2=va, R_M3=width -> R_M1=loaded value ---
    # Saves x28..x31 (r48..r51) into R_STATE+112..124 and marks OFF_JIT_SYNC_STATE=2
    # so any synchronous trap inside `mem_load` cleanly restores x28..x31 at `jit_main_entry`!
    a.label("jit_stub_load_wrap")
    a.push_lr(J_LR)
    a.addi(R_TMP, R_STATE, 112)
    a.addi(R_TMP2, R_STATE, 116)
    a.addi(R_M0, R_STATE, 120)
    a.st32_cms(R_TMP, R_A0)
    a.addi(R_M1, R_STATE, 124)
    a.st32_cms(R_TMP2, R_A1)
    a.addi(R_TMP, 63, 2)
    a.st32_cms(R_M0, R_A2)
    a.st32_cms(R_M1, R_A3)
    a.st_state(OFF_JIT_SYNC_STATE, R_TMP)
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.call("jit_fp_sync_to_mem")      # flush dirty HW FP regs before mem_load (precise traps!)
    a.call("mem_load")                # returns R_M1 (or jumps to take_trap_entry!)
    a.st_state(OFF_JIT_SYNC_STATE, 63)
    a.addi(R_TMP, R_STATE, 112)
    a.addi(R_TMP2, R_STATE, 116)
    a.addi(R_M0, R_STATE, 120)
    a.ld32_cms(R_A0, R_TMP)
    a.addi(R_M2, R_STATE, 124)
    a.ld32_cms(R_A1, R_TMP2)
    a.ld32_cms(R_A2, R_M0)
    a.ld32_cms(R_A3, R_M2)
    a.pop(J_LR)
    a.mtlr(J_LR)                      # 3 NOPs + FENCE drains load_delay=2!
    a.ret()

    # --- jit_stub_store_wrap (non-leaf): R_M2=va, R_M3=width, R_M4=val ---
    a.label("jit_stub_store_wrap")
    a.push_lr(J_LR)
    a.addi(R_TMP, R_STATE, 112)
    a.addi(R_TMP2, R_STATE, 116)
    a.addi(R_M0, R_STATE, 120)
    a.st32_cms(R_TMP, R_A0)
    a.addi(R_M1, R_STATE, 124)
    a.st32_cms(R_TMP2, R_A1)
    a.addi(R_TMP, 63, 2)
    a.st32_cms(R_M0, R_A2)
    a.st32_cms(R_M1, R_A3)
    a.st_state(OFF_JIT_SYNC_STATE, R_TMP)
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    a.mov(R_A2, R_M4)
    a.call("jit_fp_sync_to_mem")      # flush dirty HW FP regs before mem_store (precise traps!)
    a.call("mem_store")               # returns or jumps to take_trap_entry!
    a.st_state(OFF_JIT_SYNC_STATE, 63)
    a.addi(R_TMP, R_STATE, 112)
    a.addi(R_TMP2, R_STATE, 116)
    a.addi(R_M0, R_STATE, 120)
    a.ld32_cms(R_A0, R_TMP)
    a.addi(R_M2, R_STATE, 124)
    a.ld32_cms(R_A1, R_TMP2)
    a.ld32_cms(R_A2, R_M0)
    a.ld32_cms(R_A3, R_M2)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_zero_tb_table (leaf): zero all 8192 tag_pc words using 4-way pipelined stores ---
    # Clobbers R_M0, R_M1, R_M2, R_M3, R_M4; ZERO lsu_delay NOPs inside the loop!
    a.label("jit_zero_tb_table")
    a.movl(R_M0, JIT_TB_BASE)
    a.movl(R_M1, JIT_TB_BASE + 16)
    a.movl(R_M2, JIT_TB_BASE + 32)
    a.movl(R_M3, JIT_TB_BASE + 48)
    a.movl(R_M4, JIT_TB_BASE + JIT_TB_BYTES)
    a.label("jit_zero_tb_loop")
    a.st32_cms(R_M0, 63, commit=True)
    a.addi(R_M0, R_M0, 64)
    a.st32_cms(R_M1, 63, commit=True)
    a.addi(R_M1, R_M1, 64)
    a.st32_cms(R_M2, 63, commit=True)
    a.addi(R_M2, R_M2, 64)
    a.st32_cms(R_M3, 63, commit=True)
    a.addi(R_M3, R_M3, 64)
    a.cmp(R_M0, R_M4)
    a.br_cc(CC_B, "jit_zero_tb_loop")
    a.ret()

    # --- jit_flush_asid (leaf): invalidate ONLY TB entries matching 9-bit ASID in R_A0 ---
    # Preserves all other ASIDs (Xorg, Fluxbox, xterm, init) and avoids nuking the 7.5 MiB
    # JIT code cache on Linux `sfence.vma x0, asid` (fork/execve/exit_mmap/munmap).
    # Clobbers R_M0..R_M4, R_TMP, R_TMP2; preserves %link and guest x1..x27.
    a.label("jit_flush_asid")
    a.movl(R_M0, JIT_TB_BASE + 4)
    a.movl(R_M4, JIT_TB_BASE + JIT_TB_BYTES + 4)
    a.andl(R_M3, R_A0, 0x1FF)
    a.shli(R_M3, R_M3, 22)
    a.movl(R_M2, 0x7FC00000)
    a.label("jit_flush_asid_loop")
    a.ld32_cms(R_M1, R_M0)
    # RISC-V Privileged Spec 4.2.1: `sfence.vma x0, rs2` (rs2 != x0) does NOT invalidate
    # global mappings! Never wipe global kernel TB entries (tag_satp == 0x80000000)!
    a.cmpl(R_M1, 0x80000000)
    a.br_cc(CC_E, "jit_flush_asid_next")
    a.and_(R_TMP, R_M1, R_M2)
    a.cmp(R_TMP, R_M3)
    a.br_cc(CC_NE, "jit_flush_asid_next")
    a.addi(R_TMP2, R_M0, 8)
    a.st32_cms(R_TMP2, 63, commit=True)
    a.label("jit_flush_asid_next")
    a.addi(R_M0, R_M0, 16)
    a.cmp(R_M0, R_M4)
    a.br_cc(CC_B, "jit_flush_asid_loop")
    a.st_state(OFF_JIT_SRET_NAT, 63)
    a.nop(commit=True)
    a.ret()

    # --- jit_flush (O(1) TB epoch bump + fault-map clear when HW-TLB enabled) ---
    # Because `tag_flags` embeds `(gen << 3)`, bumping `OFF_JIT_GEN` invalidates ALL
    # 8192 TB entries in O(1) without scanning the 128 KiB TB table!
    # On 29-bit epoch wrap (every 536M flushes), falls back to `jit_zero_tb_table`.
    a.label("jit_flush")
    if enable_hw_tlb:
        a.push_lr(J_LR)
        a.ld_state(R_TMP, OFF_JIT_FAULT_CNT)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jit_flush_skip_zfm")
        a.call("jit_zero_fault_map")
        a.label("jit_flush_skip_zfm")
    # Zero 16 KiB compiled-code VA-page bitmap + 2 KiB Tier-1 seen bitmap (contiguous, 4x unrolled!)
    a.movl(R_M0, JIT_CODE_PAGE_BITMAP)
    a.movl(R_M1, JIT_CODE_PAGE_BITMAP + 4)
    a.movl(R_M2, JIT_CODE_PAGE_BITMAP + 8)
    a.movl(R_M3, JIT_CODE_PAGE_BITMAP + 12)
    a.movl(R_M4, JIT_T1_SEEN_BITMAP + JIT_T1_SEEN_BYTES)
    a.label("jit_flush_bmp_loop")
    a.st32_cms(R_M0, 63)
    a.addi(R_M0, R_M0, 16)
    a.st32_cms(R_M1, 63)
    a.addi(R_M1, R_M1, 16)
    a.st32_cms(R_M2, 63)
    a.addi(R_M2, R_M2, 16)
    a.st32_cms(R_M3, 63)
    a.addi(R_M3, R_M3, 16)
    a.cmp(R_M0, R_M4)
    a.br_cc(CC_B, "jit_flush_bmp_loop")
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
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jit_flush_gen_wrap")
    a.st_state(OFF_JIT_GEN, R_M0)
    if enable_hw_tlb:
        a.pop(J_LR)
        a.mtlr(J_LR)
    a.ret()
    a.label("jit_flush_gen_wrap")
    a.addi(R_M0, 63, 1)
    a.st_state(OFF_JIT_GEN, R_M0)
    if enable_hw_tlb:
        a.call("jit_zero_tb_table")
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.ret()
    else:
        a.br("jit_zero_tb_table")

    # --- jit_sync_time_hi (leaf): detect 32-bit R_TIME_LO wrap and carry into R_TIME_HI ---
    # Clobbers R_M0, R_TMP, flags; preserves all guest regs and R_T0..R_T2.
    a.label("jit_sync_time_hi")
    a.ld_state(R_M0, OFF_JIT_LAST_TIME_LO)
    a.cmp(R_TIME_LO, R_M0)
    a.br_cc(CC_AE, "jsth_ok")
    a.addi(R_TIME_HI, R_TIME_HI, 1)
    a.label("jsth_ok")
    a.st_state(OFF_JIT_LAST_TIME_LO, R_TIME_LO)
    a.ret()

    # --- jit_init (non-leaf): initialize JIT runtime state & load initial x1..x15 ---
    a.label("jit_init")
    a.push_lr(J_LR)
    if debug_vga:
        a.vga_mark(10, "A", vga_sel=vga_sel, attr=0x4F)
    a.movl(R_M0, JIT_CODE_BASE)
    a.st_state(OFF_JIT_CURSOR, R_M0)
    a.st_state(OFF_JIT_ECALL_NAT, 63)
    a.st_state(OFF_JIT_SRET_NAT, 63)
    a.st_state(OFF_JIT_SYNC_STATE, 63)
    a.addi(R_M0, 63, 1)
    a.st_state(OFF_JIT_GEN, R_M0)
    a.st_state(OFF_JIT_BLOCKS, 63)
    a.st_state(OFF_JIT_FLUSHES, 63)
    a.st_state(OFF_JIT_CHAIN_PATCHES, 63)
    a.st_state(OFF_JIT_LAST_TIME_LO, R_TIME_LO)
    a.mov(R_FP_DIRTY, 63)
    a.st_state(s2.OFF_JIT_FP_DIRTY, 63)
    a.st_state(OFF_JIT_FP_USED, 63)
    a.addi(R_M0, 63, 1)
    a.st_state(s2.OFF_JIT_FP_SYNC, R_M0)
    a.st_state(OFF_JIT_SEG_INSNS, 63)
    a.st_state(OFF_JIT_FWD_CNT, 63)
    a.st_state(OFF_JIT_FWD_ACTIVE, 63)
    a.st_state(OFF_JIT_HAS_BACK_JAL, 63)
    a.st_state(OFF_JIT_KNOWN_RA, 63)
    a.st_state(OFF_JIT_SPEC_RA, 63)
    a.st_state(OFF_JIT_RA_DEPTH, 63)
    a.st_state(OFF_JIT_XPAGE_HOPS, 63)
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.st_state(OFF_JIT_SP_DELTA, 63)
    a.st_state(OFF_JIT_TIER2, 63)
    a.st_state(OFF_JIT_TIER2_PROMOTES, 63)
    a.st_state(OFF_JIT_UNROLL_CNT, 63)
    a.st_state(OFF_JIT_UNROLL_BODY, 63)
    a.st_state(OFF_JIT_EA_ROT, 63)
    a.st_state(OFF_JIT_RB_CNT, 63)
    a.st_state(OFF_JIT_ROLLBACKS, 63)
    a.st_state(OFF_JIT_RB_RETRANS, 63)
    for k, r in enumerate((R_M0, R_M1, R_M2, R_M3)):
        a.movl(r, JIT_NOSPEC_BASE + 8 * k)     # tags only: a zero tag never matches (keys are odd)
    a.movl(R_M4, JIT_NOSPEC_BASE + JIT_NOSPEC_ENTRIES * 8)
    a.label("jit_init_nospec_loop")
    for r in (R_M0, R_M1, R_M2, R_M3):
        a.st32_cms(r, 63)
        a.addi(r, r, 32)
    a.cmp(R_M0, R_M4)
    a.br_cc(CC_B, "jit_init_nospec_loop")
    a.call("jit_align_clear_all")
    a.st_state(OFF_JIT_SUPERBLOCKS, 63)
    a.st_state(OFF_JIT_FAST_ECALLS, 63)
    a.st_state(OFF_JIT_FAST_SRETS, 63)
    a.st_state(OFF_JIT_FAST_CSRS, 63)
    a.st_state(OFF_JIT_FL_FENCEI, 63)
    a.st_state(OFF_JIT_FL_SFENCE, 63)
    a.st_state(OFF_JIT_FL_FCSR, 63)
    a.st_state(OFF_JIT_FL_FULL, 63)
    a.st_state(OFF_JIT_FL_RFNC, 63)
    a.movl(R_IRQ_CNT, JIT_IRQ_RELOAD)
    # Zero TB table & code-page + Tier-1 seen bitmaps once at boot
    a.movl(R_M0, JIT_CODE_PAGE_BITMAP)
    a.movl(R_M1, JIT_CODE_PAGE_BITMAP + 4)
    a.movl(R_M2, JIT_CODE_PAGE_BITMAP + 8)
    a.movl(R_M3, JIT_CODE_PAGE_BITMAP + 12)
    a.movl(R_M4, JIT_T1_SEEN_BITMAP + JIT_T1_SEEN_BYTES)
    a.label("jit_init_bmp_loop")
    a.st32_cms(R_M0, 63)
    a.addi(R_M0, R_M0, 16)
    a.st32_cms(R_M1, 63)
    a.addi(R_M1, R_M1, 16)
    a.st32_cms(R_M2, 63)
    a.addi(R_M2, R_M2, 16)
    a.st32_cms(R_M3, 63)
    a.addi(R_M3, R_M3, 16)
    a.cmp(R_M0, R_M4)
    a.br_cc(CC_B, "jit_init_bmp_loop")
    a.call("jit_zero_tb_table")
    # Zero MMX scheduler header once at boot (jit_sched_reset skips clearing when MMX_FIST == 0)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_PAIR)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_FREE)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_FIST)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_LDR)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_W)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_RB_PC)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, JIT_SCHED_HDR + OFF_SH_MMX_RB_CYC)
    a.st32_cms(R_M0, 63)
    a.movl(R_M0, 0x027F)
    a.st_state(OFF_JIT_FPCR_PC2, R_M0)
    a.movl(R_M0, 0x037F)
    a.st_state(OFF_JIT_FPCR_PC3, R_M0)
    a.movl(R_M0, 0x02000000)          # IEEE-754 f64 2^27 + 1 = 134217729.0 (lo)
    a.st_state(OFF_JIT_FMA_SPLIT, R_M0)
    a.movl(R_M0, 0x41A00000)          # (hi)
    a.st_state(OFF_JIT_FMA_SPLIT + 4, R_M0)
    a.call("jit_sched_reset")         # Initialize 4-wide VLIW scheduler scoreboard once at boot!
    if enable_hw_tlb:
        a.st_state(OFF_JIT_FAULT_CNT, 63)
        a.st_state(OFF_JIT_HW_TLB_MISSES, 63)
        a.st_state(OFF_JIT_HW_TLB_DIVERTS, 63)
        a.st_state(OFF_JIT_HW_TLB_FLUSHES, 63)
        a.call("jit_zero_fault_map")
        a.call("hw_tlb_init")
    if debug_vga:
        a.vga_mark(12, "B", vga_sel=vga_sel, attr=0x2F)
    # Load initial x1..x15 (including a1 = FDT pa!) into pinned r1..r15
    a.call("jit_sync_from_mem")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_publish_range(J_E0 = start, J_E1 = end) ---
    # Real-silicon Rule 7: FENCE -> (FLUSHC + FLUSHC+32 + MTLR; 3 NOPs; FENCE; INVAL) -> FENCE.
    # Preserves r1..r15, r16..r31, J_CUR..J_BLK_START; clobbers J_E0, J_E1, J_E2, J_LR, R_TMP, R_TMP2.
    a.label("jit_publish_range")
    a.push_lr(J_LR)
    emit_rule7_publish_loop(a, J_E0, J_E1, J_E0, J_E1, J_E2, label_prefix="jit_pub")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_main_entry: entered from Stage-2 `main_loop` / `main_loop_after_irq` ---
    # SYNC_STATE: 0 = all 31 live; 1 = interp ran (reload x1..x31 + LAST_TIME_LO); 2 = stub trap (reload x28..x31)
    a.label("jit_main_entry")
    a.ld_state(R_M0, OFF_JIT_SYNC_STATE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "jit_dispatch")
    if enable_hw_tlb:
        a.ld_state(R_M1, OFF_JIT_RB_CNT)
        a.cmpi(R_M1, 0)
        a.br_cc(CC_NE, "jit_rb_step")
        a.label("jit_main_resume")
    a.st_state(OFF_JIT_SYNC_STATE, 63)
    a.cmpi(R_M0, 2)
    a.br_cc(CC_E, "jit_main_reload_a03")
    a.st_state(OFF_JIT_LAST_TIME_LO, R_TIME_LO)
    a.call("jit_sync_from_mem")
    # If JIT FP has ever been used, keep w0..w29 fresh from OFF_F_BASE (even if sstatus.FS is
    # toggled to Dirty later via inline `csrw sstatus` without re-entering jit_main_entry!).
    a.ld_state(R_M0, OFF_JIT_FP_USED)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "jit_dispatch")
    a.call("jit_fp_sync_from_mem")
    a.br("jit_dispatch")
    a.label("jit_main_reload_a03")
    a.call("jit_sync_a03_from_mem")
    # Fall through to jit_dispatch!

    # --- jit_dispatch: fast zero-stall pipelined direct-mapped TB lookup for R_PC ---
    # Uses ONLY R_T0..R_T2, R_M0..R_M5, R_TMP, R_TMP2 -> preserves ALL 31 pinned RV32 GPRs!
    a.label("jit_dispatch")
    # PC must be 2-byte aligned; misaligned PC traps via interpreter
    a.testi(R_PC, 1)
    a.br_cc(CC_NE, "jit_enter_interp_misaligned")
    _emit_eff_satp(a, R_TMP2, R_TMP)  # R_TMP2 = canonical kernel 0x80000000 or user R_SATP
    # Start OFF_JIT_GEN address calc early so lsu_delay=2 and load_delay=2 are 100% hidden!
    a.addl(R_M5, R_STATE, OFF_JIT_GEN)
    a.shri(R_T0, R_PC, 1)
    a.shri(R_T1, R_PC, 14)
    a.xor(R_T0, R_T0, R_T1)
    a.ld32_cms(R_M5, R_M5)            # 3 bundles after addl -> 0 lsu_delay NOPs!
    a.shri(R_T1, R_TMP2, 18)          # spread ASID/PPN across TB slots to avoid cross-process collisions
    a.xor(R_T0, R_T0, R_T1)
    a.andl(R_T0, R_T0, JIT_TB_MASK)
    a.shli(R_T0, R_T0, 4)
    a.addl(R_T0, R_T0, JIT_TB_BASE)   # 3 bundles after ld R_M5 -> R_M5 ready!
    # Precompute +4/+8/+12 pointers while building expected tags (hides lsu_delay=2!)
    a.addi(R_M1, R_T0, 4)
    a.addi(R_M2, R_T0, 8)
    a.addi(R_M3, R_T0, 12)
    a.ori(R_T1, R_PC, 1)              # expected tag_pc
    a.shri(R_T2, R_SSTATUS, 17)
    a.andi(R_T2, R_T2, 6)
    a.or_(R_T2, R_T2, R_PRIV)
    _emit_tag_flags_fs(a, R_T2, R_TMP2, R_TMP)
    a.shli(R_M5, R_M5, 4)
    a.or_(R_T2, R_T2, R_M5)           # expected tag_flags
    # Issue all 4 TB loads back-to-back -> ZERO lsu_delay and ZERO load_delay NOPs!
    a.ld32_cms(R_M0, R_T0)            # +0: tag_pc
    a.ld32_cms(R_M1, R_M1)            # +4: tag_satp
    a.ld32_cms(R_M4, R_M2)            # +8: native_pc
    a.ld32_cms(R_M3, R_M3)            # +12: tag_flags (3 after ld R_M0 -> R_M0 ready!)
    a.cmp(R_M0, R_T1)
    a.mtlr(R_M4)                      # early: the tag checks fill the gap before RET (Rule 5)
    a.br_cc(CC_NE, "jit_dispatch_miss")
    a.cmp(R_M1, R_TMP2)
    a.br_cc(CC_NE, "jit_dispatch_miss")
    a.cmp(R_M3, R_T2)
    a.br_cc(CC_NE, "jit_dispatch_miss")
    # TB HIT! Jump directly to native_pc in R_M4 (ALL 31 RV32 regs untouched)!
    a.ret()

    a.label("jit_dispatch_miss")
    a.mtlr_settle()
    # Save x16..x31 before compiler uses r32..r37, r41..r46, r48..r51 as scratch!
    a.call("jit_sync_hi_to_mem")
    a.call("jit_compile_block")       # returns native_pc in J_E0 (or 0 if must interpret)
    a.mov(R_M5, J_E0)                 # preserve native_pc across jit_sync_hi_from_mem!
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, "jit_enter_interp_hi_saved")
    a.call("jit_sync_hi_from_mem")
    if debug_vga:
        a.vga_mark(20, "F", vga_sel=vga_sel, attr=0x2F)
    a.mtlr(R_M5)
    a.ret()

    # --- jit_chain_dispatch: patch predecessor branch to direct-chain to target ---
    # Inputs: R_PC = target guest PC, R_T0 = patch_addr, R_T1 = patch_prefix
    a.label("jit_chain_dispatch")
    if debug_vga:
        a.vga_mark(22, "G", vga_sel=vga_sel, attr=0x4F)
    a.call("jit_sync_hi_to_mem")      # save x16..x31 (preserves R_T0, R_T1!)
    a.push(R_T0)                      # patch_addr
    a.push(R_T1)                      # patch_prefix
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.push(R_TMP)                     # old_gen
    # First check TB table for R_PC (maybe target is ALREADY compiled!)
    a.testi(R_PC, 1)
    a.br_cc(CC_NE, "jit_chain_to_interp")
    _emit_eff_satp(a, R_M4, R_TMP)
    a.shri(R_T0, R_PC, 1)
    a.shri(R_T1, R_PC, 14)
    a.xor(R_T0, R_T0, R_T1)
    a.shri(R_T1, R_M4, 18)
    a.xor(R_T0, R_T0, R_T1)
    a.andl(R_T0, R_T0, JIT_TB_MASK)
    a.shli(R_T0, R_T0, 4)
    a.addl(R_T0, R_T0, JIT_TB_BASE)
    a.ori(R_T1, R_PC, 1)
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.shri(R_T2, R_SSTATUS, 17)
    a.andi(R_T2, R_T2, 6)
    a.or_(R_T2, R_T2, R_PRIV)
    _emit_tag_flags_fs(a, R_T2, R_M4, R_TMP2)
    a.shli(R_TMP, R_TMP, 4)
    a.or_(R_T2, R_T2, R_TMP)
    a.ld32_cms(R_T3, R_T0)
    a.addi(R_T4, R_T0, 4)
    a.addi(R_T5, R_T0, 8)
    a.cmp(R_T3, R_T1)
    a.br_cc(CC_NE, "jit_chain_compile")
    a.ld32_cms(R_T3, R_T4)
    a.addi(R_T6, R_T0, 12)
    a.ld32_cms(R_T7, R_T5)            # native_pc -> R_T7 (distinct from R_T3!)
    a.cmp(R_T3, R_M4)
    a.br_cc(CC_NE, "jit_chain_compile")
    a.ld32_cms(R_T3, R_T6)
    a.cmp(R_T3, R_T2)
    a.br_cc(CC_NE, "jit_chain_compile")
    a.mov(J_E0, R_T7)                 # hit: target_native_pc -> J_E0
    a.br("jit_chain_have_target")

    a.label("jit_chain_compile")
    a.call("jit_compile_block")       # returns native_pc in J_E0 (or 0)
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jit_chain_to_interp")

    a.label("jit_chain_have_target")
    # Pop old_gen, patch_prefix, patch_addr (preserve J_E0 = R_T3!)
    a.pop(R_T2)                       # old_gen
    a.pop(R_T1)                       # patch_prefix
    a.pop(R_T0)                       # patch_addr
    # Guard: ONLY patch predecessor if code cache was NOT flushed during compile!
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.cmp(R_TMP, R_T2)
    a.br_cc(CC_NE, "jit_chain_jump")
    # Build patched branch word in R_T4 (NOT R_T3/J_E0!): patch_prefix | ((target_native_pc >> 3) & 0x7FFFFF)
    a.shri(R_T4, J_E0, 3)
    a.andl(R_T4, R_T4, 0x7FFFFF)
    a.or_(R_T4, R_T4, R_T1)
    a.st32_cms(R_T0, R_T4, commit=True)
    # Increment chain patch diagnostic counter
    a.ld_state(R_TMP, OFF_JIT_CHAIN_PATCHES)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_CHAIN_PATCHES, R_TMP)
    # Publish the patched 64-byte cache line (Rule 7: FENCE + FLUSHC + INVAL + FENCE)!
    a.push(J_E0)                      # save target_native_pc
    a.mov(J_E0, R_T0)                 # start = patch_addr
    a.addi(J_E1, R_T0, 8)             # end = patch_addr + 8
    a.call("jit_publish_range")
    a.pop(J_E0)                       # restore target_native_pc

    a.label("jit_chain_jump")
    a.mov(R_M5, J_E0)                 # preserve target_native_pc across restore!
    a.call("jit_sync_hi_from_mem")
    a.mtlr(R_M5)
    a.ret()

    a.label("jit_chain_to_interp")
    a.addi(R_SP, R_SP, 12)            # discard old_gen, patch_prefix, patch_addr
    a.br("jit_enter_interp_hi_saved") # x16..x31 already saved!

    # --- jit_ic_dispatch: patch monomorphic-once JALR/RET inline cache! ---
    # Inputs: R_PC = target guest PC, R_T0 = ic_cmp_addr, R_T1 = ic_br_addr (ic_miss_addr = R_T1 + 8)
    # Patches: [R_T0] = R_PC, [R_T1] = br.e target_native (preserving w1 R_TIME_LO+=N!),
    #          [R_T1+8] = br jit_dispatch (so polymorphic misses never re-patch or thrash!).
    a.label("jit_ic_dispatch")
    a.call("jit_sync_hi_to_mem")      # save x16..x31 (preserves R_T0, R_T1!)
    a.push(R_T0)                      # ic_cmp_addr
    a.push(R_T1)                      # ic_br_addr
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.push(R_TMP)                     # old_gen
    a.testi(R_PC, 1)
    a.br_cc(CC_NE, "jit_chain_to_interp")
    _emit_eff_satp(a, R_M4, R_TMP)
    a.shri(R_T0, R_PC, 1)
    a.shri(R_T1, R_PC, 14)
    a.xor(R_T0, R_T0, R_T1)
    a.shri(R_T1, R_M4, 18)
    a.xor(R_T0, R_T0, R_T1)
    a.andl(R_T0, R_T0, JIT_TB_MASK)
    a.shli(R_T0, R_T0, 4)
    a.addl(R_T0, R_T0, JIT_TB_BASE)
    a.ori(R_T1, R_PC, 1)
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.shri(R_T2, R_SSTATUS, 17)
    a.andi(R_T2, R_T2, 6)
    a.or_(R_T2, R_T2, R_PRIV)
    _emit_tag_flags_fs(a, R_T2, R_M4, R_TMP2)
    a.shli(R_TMP, R_TMP, 4)
    a.or_(R_T2, R_T2, R_TMP)
    a.ld32_cms(R_T3, R_T0)
    a.addi(R_T4, R_T0, 4)
    a.addi(R_T5, R_T0, 8)
    a.cmp(R_T3, R_T1)
    a.br_cc(CC_NE, "jit_ic_compile")
    a.ld32_cms(R_T3, R_T4)
    a.addi(R_T6, R_T0, 12)
    a.ld32_cms(R_T7, R_T5)
    a.cmp(R_T3, R_M4)
    a.br_cc(CC_NE, "jit_ic_compile")
    a.ld32_cms(R_T3, R_T6)
    a.cmp(R_T3, R_T2)
    a.br_cc(CC_NE, "jit_ic_compile")
    a.mov(J_E0, R_T7)
    a.br("jit_ic_have_target")

    a.label("jit_ic_compile")
    a.call("jit_compile_block")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jit_chain_to_interp")

    a.label("jit_ic_have_target")
    a.pop(R_T2)                       # old_gen
    a.pop(R_T1)                       # ic_br_addr (slot A br.e at +8)
    a.pop(R_T0)                       # ic_cmp_addr (slot A cmpl at +0)
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.cmp(R_TMP, R_T2)
    a.br_cc(CC_NE, "jit_chain_jump")
    # 4-entry Polymorphic Inline Cache (Slots 0..3 at +0/+8, +16/+24, +32/+40, +48/+56, miss at +64):
    # Scan Slots 0..3 for first empty literal (0xFFFFFFFF); populate it, and when filling
    # Slot 3 (last slot), patch miss branch [+64] -> `br jit_dispatch` (zero FLUSHC thrashing!).
    a.mov(R_T5, 63)                   # slot idx = 0..3
    a.label("jit_ic_slot_loop")
    a.ld32_cms(R_T4, R_T0)            # Slot[idx] cached PC literal (NEVER clobber R_T3 == J_E0!)
    a.cmpl(R_T4, 0xFFFFFFFF)
    a.br_cc(CC_E, "jit_ic_fill_slot")
    a.addi(R_T0, R_T0, 16)
    a.addi(R_T1, R_T1, 16)
    a.addi(R_T5, R_T5, 1)
    a.cmpi(R_T5, 4)
    a.br_cc(CC_B, "jit_ic_slot_loop")
    a.br("jit_chain_jump")            # all 4 slots already populated (defensive)

    a.label("jit_ic_fill_slot")
    # Populate Slot[idx]: [R_T0] = R_PC, [R_T1] = br.e target_native_pc (preserves w1 R_TIME_LO!)
    a.st32_cms(R_T0, R_PC, commit=True)
    a.shri(R_T4, J_E0, 3)
    a.andl(R_T4, R_T4, 0x7FFFFF)
    a.orl(R_T4, R_T4, (5 << 29) | (CC_E << 25))
    a.st32_cms(R_T1, R_T4, commit=True)
    a.addi(R_T6, R_T1, 8)             # publish end = R_T1 + 8 (unless last slot also patches miss!)
    a.cmpi(R_T5, 3)
    a.br_cc(CC_NE, "jit_ic_pub_slot")
    # Last slot (Slot 3): patch miss branch [R_T1 + 8] (+64) -> `br jit_dispatch`!
    syms.emit_movl_sym(a, R_T4, "jit_dispatch")
    a.shri(R_T4, R_T4, 3)
    a.andl(R_T4, R_T4, 0x7FFFFF)
    a.orl(R_T4, R_T4, 0x80000000)
    a.st32_cms(R_T6, R_T4, commit=True)
    a.addi(R_T6, R_T6, 8)             # publish end = R_T1 + 16
    a.label("jit_ic_pub_slot")
    a.ld_state(R_TMP, OFF_JIT_CHAIN_PATCHES)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_CHAIN_PATCHES, R_TMP)
    a.push(J_E0)
    a.mov(J_E0, R_T0)
    a.mov(J_E1, R_T6)
    a.call("jit_publish_range")
    a.pop(J_E0)
    a.br("jit_chain_jump")

    # --- jit_enter_interp: hand off 1 instruction to Stage-2 interpreter ---
    # Must save ALL x1..x31 and mark SYNC_STATE=1 BEFORE check_irqs (which clobbers R_T3/R_T4)!
    a.label("jit_enter_interp")
    if debug_vga:
        a.vga_mark(24, "H", vga_sel=vga_sel, attr=0x2F)
    a.call("jit_sync_hi_to_mem")
    a.label("jit_enter_interp_hi_saved")
    a.call("jit_sync_lo_to_mem")
    a.call("jit_fp_sync_to_mem")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_SYNC_STATE, R_TMP)
    a.st_state(s2.OFF_JIT_FP_SYNC, R_TMP)
    a.call("jit_sync_time_hi")
    a.addi(R_IRQ_CNT, R_IRQ_CNT, -1, commit=True)
    a.cmpi(R_IRQ_CNT, 0)
    a.br_cc(CC_LE, "check_irqs")
    a.br("interp_main_step")

    a.label("jit_enter_interp_misaligned")
    a.call("jit_sync_to_mem")
    a.call("jit_fp_sync_to_mem")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_SYNC_STATE, R_TMP)
    a.st_state(s2.OFF_JIT_FP_SYNC, R_TMP)
    a.call("jit_sync_time_hi")
    a.br("interp_main_step")

    if enable_hw_tlb:
        # --- jit_spec_rollback: STUB_ROLLBACK lands here after ROLLBK (architectural state = window start) ---
        # R_PC = window start, R_T0 = (PC after the faulting access) | 1, R_T1 = J_BLK_START of the faulting block.
        # Interprets the window up to and including the faulting access before the JIT resumes: re-entering after
        # every instruction would run into the same fault once per window instruction.
        a.label("jit_spec_rollback")
        a.st_state(OFF_JIT_RB_NEXT, R_T0)
        a.st_state(OFF_JIT_RB_BLK, R_T1)
        a.movl(R_M0, JIT_RB_MAX_REPLAY)
        a.st_state(OFF_JIT_RB_CNT, R_M0)
        a.ld_state(R_M0, OFF_JIT_GEN)
        a.st_state(OFF_JIT_RB_GEN, R_M0)
        a.ld_state(R_M0, OFF_JIT_ROLLBACKS)
        a.addi(R_M0, R_M0, 1)
        a.st_state(OFF_JIT_ROLLBACKS, R_M0)
        a.ld_state(R_M0, OFF_JIT_ALIAS_TRAP)
        a.st_state(OFF_JIT_RB_ALIAS, R_M0)
        a.st_state(OFF_JIT_ALIAS_TRAP, 63)
        a.br("jit_enter_interp")

        # --- jit_rb_step: one interpreter step of a rollback replay is done (all guest state in CMS RAM) ---
        # R_M0 = OFF_JIT_SYNC_STATE (preserved into jit_main_resume), R_M1 = OFF_JIT_RB_CNT
        a.label("jit_rb_step")
        a.ld_state(R_M2, OFF_JIT_RB_NEXT)
        a.ori(R_M3, R_PC, 1)
        a.cmp(R_M3, R_M2)
        a.br_cc(CC_E, "jit_rb_done")
        a.addi(R_M1, R_M1, -1)
        a.st_state(OFF_JIT_RB_CNT, R_M1)
        a.cmpi(R_M1, 0)
        a.br_cc(CC_E, "jit_main_resume")
        a.br("interp_main_step")

        a.label("jit_rb_done")
        a.st_state(OFF_JIT_RB_CNT, 63)
        # The access completed without a guest trap: count it against its site.
        a.ld_state(R_M3, OFF_JIT_RB_ALIAS)
        a.cmpi(R_M3, 0)
        a.br_cc(CC_E, "jit_rb_key_ok")
        a.addl(R_M2, R_M2, _NOALIAS_KEY)
        a.label("jit_rb_key_ok")
        _emit_nospec_slot(a, R_M4, R_M2, R_TMP)
        a.addi(R_M5, R_M4, 4)
        a.ld32_cms(R_M3, R_M4)
        a.ld32_cms(R_M1, R_M5)
        a.cmp(R_M3, R_M2)
        a.br_cc(CC_E, "jit_rb_count")
        a.st32_cms(R_M4, R_M2)                # new (or colliding) site: start over
        a.mov(R_M1, 63)
        a.label("jit_rb_count")
        a.addi(R_M1, R_M1, 1)
        a.st32_cms(R_M5, R_M1)
        a.cmpi(R_M1, JIT_NOSPEC_THRESH)
        a.br_cc(CC_L, "jit_main_resume")
        # Repeat offender: retranslate the block that rolled back, at its own tier, and redirect its old entry.
        a.ld_state(R_M1, OFF_JIT_RB_GEN)
        a.ld_state(R_M2, OFF_JIT_GEN)
        a.cmp(R_M1, R_M2)
        a.br_cc(CC_NE, "jit_main_resume")
        a.push(R_M0)
        a.push(R_PC)
        a.push(R_M1)                          # gen
        a.ld_state(R_M4, OFF_JIT_RB_BLK)
        a.push(R_M4)                          # old_entry
        # Bundle 1 of every block is `br.le stub0`, and stub 0 opens with `movl R_T0, guest_pc | is_tier1`.
        a.addi(R_M4, R_M4, 8)
        a.ld32_cms(R_M1, R_M4)
        a.shli(R_M1, R_M1, 9)
        a.shri(R_M1, R_M1, 6)
        a.ld32_cms(R_M1, R_M1)
        a.andl(R_PC, R_M1, 0xFFFFFFFE)
        a.andi(R_M1, R_M1, 1)
        a.addi(R_TMP, 63, 1)
        a.sub(R_M1, R_TMP, R_M1)
        a.st_state(OFF_JIT_TIER2, R_M1)
        a.call("jit_compile_block")
        a.st_state(OFF_JIT_TIER2, 63)
        a.pop(R_M4)                           # old_entry
        a.pop(R_M3)                           # gen
        a.cmpi(J_E0, 0)
        a.br_cc(CC_E, "jit_rb_retrans_done")
        a.ld_state(R_TMP, OFF_JIT_GEN)
        a.cmp(R_TMP, R_M3)
        a.br_cc(CC_NE, "jit_rb_retrans_done")
        a.shri(R_TMP, J_E0, 3)
        a.andl(R_TMP, R_TMP, 0x7FFFFF)
        a.orl(R_TMP, R_TMP, 0x80000000)       # BR new entry
        a.movl(R_TMP2, W1_BRU_NOP)
        a.st32_cms(R_M4, R_TMP, commit=True)
        a.addi(R_TMP, R_M4, 4)
        a.st32_cms(R_TMP, R_TMP2, commit=True)
        a.mov(J_E0, R_M4)
        a.addi(J_E1, R_M4, 8)
        a.call("jit_publish_range")
        a.ld_state(R_TMP, OFF_JIT_RB_RETRANS)
        a.addi(R_TMP, R_TMP, 1)
        a.st_state(OFF_JIT_RB_RETRANS, R_TMP)
        a.label("jit_rb_retrans_done")
        a.pop(R_PC)
        a.pop(R_M0)
        a.br("jit_main_resume")

    # --- jit_check_irqs (leaf fast-path for STUB_IRQ; R_T0 = blk_start_guest_pc) ---
    # 99.9% of IRQ polls have no timer/UART/SIP pending -> returns directly to the
    # compiled block in ~14 packed bundles (zero lsu_delay/load_delay/Rule-9 stalls!).
    # Whenever timer fired or UART_THRE/SIP is non-zero, falls through to full `check_irqs`.
    a.label("jit_check_irqs")
    if debug_vga:
        a.vga_mark(26, "I", vga_sel=vga_sel, attr=0x4F)
    if hw_tsc_time and pci_passthru:
        # An idle guest (WFI left R_IRQ_CNT <= JIT_IRQ_CNT_WFI) polls the PCI IRQ at once.
        a.cmpi(R_IRQ_CNT, JIT_IRQ_CNT_WFI)
        a.br_cc(CC_G, "jit_irq_busy")
        a.rdcsr1_tsc_lo(R_M1)
        a.addl(R_M1, R_M1, -s2.PCI_POLL_CYCLES & MASK32)
        a.st_state(s2.OFF_PCI_POLL, R_M1)
        a.label("jit_irq_busy")
    # Precompute all 3 state pointers up front & issue ALL 3 loads BEFORE the store (0 Rule 9 stalls!)
    a.movl(R_IRQ_CNT, JIT_IRQ_RELOAD)
    a.addl(R_M2, R_STATE, OFF_JIT_LAST_TIME_LO)
    a.addl(R_M3, R_STATE, s2.OFF_UART_THRE)
    a.addl(R_M4, R_STATE, s2.OFF_SIP)
    a.ld32_cms(R_M0, R_M2)            # LAST_TIME_LO
    a.ld32_cms(R_TMP, R_M3)           # UART_THRE
    a.ld32_cms(R_TMP2, R_M4)          # SIP
    a.cmp(R_TIME_LO, R_M0)
    a.br_cc(CC_AE, "jit_irq_no_wrap")
    a.addi(R_TIME_HI, R_TIME_HI, 1)
    a.label("jit_irq_no_wrap")
    a.or_(R_M0, R_TMP, R_TMP2)        # UART_THRE | SIP (already loaded!)
    a.st32_cms(R_M2, R_TIME_LO)       # update LAST_TIME_LO (after all 3 loads -> 0 Rule 9 stalls!)
    if i8042_fifo:
        # Drain hardware PS/2 i8042 every 0.5 ms (or every 8 * 4096 = 32768 insns)
        if hw_tsc_time:
            a.emit_poll_due(s2.OFF_PS2_POLL, s2.PS2_POLL_CYCLES, "jit_irq_nops2", R_M1, R_M2)
        else:
            a.ld_state(R_M1, s2.OFF_PS2_POLL)
            a.addi(R_M1, R_M1, 1)
            a.andi(R_M1, R_M1, 7)
            a.st_state(s2.OFF_PS2_POLL, R_M1)
            a.cmpi(R_M1, 0)
            a.br_cc(CC_NE, "jit_irq_nops2")
        a.push_lr(J_LR)
        a.call("ps2_drain_hw")
        a.pop(J_LR)
        a.mtlr(J_LR)
        # Re-read UART_THRE | SIP after ps2_drain_hw
        a.ld_state(R_TMP, s2.OFF_UART_THRE)
        a.ld_state(R_TMP2, s2.OFF_SIP)
        a.or_(R_M0, R_TMP, R_TMP2)
        a.label("jit_irq_nops2")
        # Zero-cost CMS-RAM check: if PS/2 FIFO non-empty and PLIC IRQ 12 enabled, deliver immediately!
        a.ld_state(R_M1, s2.OFF_PS2_HEAD)
        a.ld_state(R_M2, s2.OFF_PS2_TAIL)
        a.cmp(R_M1, R_M2)
        a.br_cc(CC_E, "jit_irq_nops2_irq")
        a.ld_state(R_M1, s2.OFF_PLIC_CLM_S)
        a.cmpi(R_M1, 0)
        a.br_cc(CC_NE, "jit_irq_nops2_irq")
        a.ld_state(R_M1, s2.OFF_PLIC_EN_S0)
        a.testl(R_M1, 1 << s2.I8042_IRQ)
        a.br_cc(CC_NE, "jit_irq_slow")
        a.label("jit_irq_nops2_irq")
    if pci_passthru:
        # Poll hardware PCI IRQ 9 every 128 us (or every 4 * 4096 = 16384 insns)
        if hw_tsc_time:
            a.emit_poll_due(s2.OFF_PCI_POLL, s2.PCI_POLL_CYCLES, "jit_irq_nopci", R_M1, R_M2)
        else:
            a.ld_state(R_M1, s2.OFF_PCI_POLL)
            a.addi(R_M1, R_M1, 1)
            a.andi(R_M1, R_M1, 3)
            a.st_state(s2.OFF_PCI_POLL, R_M1)
            a.cmpi(R_M1, 0)
            a.br_cc(CC_NE, "jit_irq_nopci")
        a.ld_state(R_M1, s2.OFF_PLIC_CLM_S)
        a.cmpi(R_M1, 0)
        a.br_cc(CC_NE, "jit_irq_nopci")
        a.ld_state(R_M1, s2.OFF_PLIC_EN_S0)
        a.testl(R_M1, 1 << s2.PCI_IRQ)
        a.br_cc(CC_E, "jit_irq_nopci")
        a.mov(R_M5, R_T2)
        a.movl(R_T2, 0x00A0)
        a.in8_r0_r40(commit=True)
        a.mov(R_T2, R_M5)
        a.testi(0, 2)
        a.br_cc(CC_NE, "jit_irq_slow")
        a.label("jit_irq_nopci")
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "jit_irq_slow")
    if hw_tsc_time:
        a.emit_rd_hw_time(R_M0, R_M1, R_M2)
        a.cmp(R_M1, R_STCMP_HI)
        a.br_cc(CC_A, "jit_irq_slow")
        a.br_cc(CC_B, "jit_irq_fast_ret")
        a.cmp(R_M0, R_STCMP_LO)
        a.br_cc(CC_AE, "jit_irq_slow")
    else:
        a.cmp(R_TIME_HI, R_STCMP_HI)
        a.br_cc(CC_A, "jit_irq_slow")
        a.br_cc(CC_B, "jit_irq_fast_ret")
        a.cmp(R_TIME_LO, R_STCMP_LO)
        a.br_cc(CC_AE, "jit_irq_slow")
    a.label("jit_irq_fast_ret")
    # Zero-overhead Tier-1 -> Tier-2 hot-block promotion on 2nd STUB_IRQ hit (~8,192 guest insns)!
    # R_T0 bit 0 == 1 iff caller is a Tier-1 block (R_T1 = Tier-1 J_BLK_START to patch in-place).
    a.testi(R_T0, 1)
    a.br_cc(CC_NE, "jit_tier2_check")
    a.ret()

    a.label("jit_tier2_check")
    # 2-hit filter in JIT_T1_SEEN_BITMAP (bit = (R_T1 >> 4) & 0x3FFF):
    # 1st hit sets bit and returns to Tier-1; 2nd hit promotes to Tier-2!
    a.shri(R_M0, R_T1, 9)             # word_idx = (R_T1 >> 9) & 0x1FF
    a.andl(R_M0, R_M0, 0x1FF)
    a.shli(R_M0, R_M0, 2)
    a.addl(R_M0, R_M0, JIT_T1_SEEN_BITMAP)
    a.shri(R_M1, R_T1, 4)
    a.andi(R_M1, R_M1, 31)            # bit_idx = (R_T1 >> 4) & 31
    a.addi(R_M2, 63, 1)
    a.sll(R_M2, R_M2, R_M1)           # mask = 1 << bit_idx
    a.ld32_cms(R_M3, R_M0)
    a.and_(R_M4, R_M3, R_M2)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jit_tier2_promote")
    a.or_(R_M3, R_M3, R_M2)
    a.st32_cms(R_M0, R_M3)
    a.ret()

    a.label("jit_tier2_promote")
    a.andl(R_PC, R_T0, 0xFFFFFFFE)    # strip Tier-1 bit 0 -> exact guest_pc
    a.call("jit_sync_hi_to_mem")      # save x16..x31 (preserves R_T1 = old_entry!)
    a.push(R_T1)                      # old_entry (Tier-1 J_BLK_START)
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.push(R_TMP)                     # old_gen
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_TIER2, R_TMP)
    a.call("jit_compile_block")       # J_E0 = nat2 (Tier-2 optimized block!)
    a.st_state(OFF_JIT_TIER2, 63)
    a.mov(R_M5, J_E0)                 # nat2
    a.pop(R_M3)                       # old_gen
    a.pop(R_M4)                       # old_entry
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, "jit_enter_interp_hi_saved")
    a.ld_state(R_TMP, OFF_JIT_TIER2_PROMOTES)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_TIER2_PROMOTES, R_TMP)
    # If code cache didn't flush during Tier-2 compile, patch old Tier-1 entry bundle 0 -> `br nat2`!
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.cmp(R_TMP, R_M3)
    a.br_cc(CC_NE, "jt2p_jump")
    a.cmp(R_M5, R_M4)
    a.br_cc(CC_E, "jt2p_jump")
    a.shri(R_TMP, R_M5, 3)
    a.andl(R_TMP, R_TMP, 0x7FFFFF)
    a.orl(R_TMP, R_TMP, 0x80000000)   # BR nat2
    a.movl(R_TMP2, W1_BRU_NOP)        # 64-bit form=3 commit=1 ALU0=NOP
    a.st32_cms(R_M4, R_TMP, commit=True)
    a.addi(R_TMP, R_M4, 4)
    a.st32_cms(R_TMP, R_TMP2, commit=True)
    a.push(R_M5)
    a.mov(J_E0, R_M4)
    a.addi(J_E1, R_M4, 8)
    a.call("jit_publish_range")
    a.pop(R_M5)
    a.label("jt2p_jump")
    a.call("jit_sync_hi_from_mem")
    a.mtlr(R_M5)
    a.ret()

    a.label("jit_irq_slow")
    a.andl(R_PC, R_T0, 0xFFFFFFFE)    # strip Tier-1 bit 0 before check_irqs!
    a.call("jit_sync_to_mem")         # check_irqs clobbers R_T3/R_T4 (x22/x23)!
    a.call("jit_fp_sync_to_mem")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_SYNC_STATE, R_TMP)
    a.st_state(s2.OFF_JIT_FP_SYNC, R_TMP)
    a.br("check_irqs")

    # --- jit_ecall_u_fast: zero-sync U-mode ECALL -> S-mode trap entry -> 1-entry stvec cache ---
    # Inputs: R_PC = ecall guest PC, R_PRIV == 0 (guaranteed by TB tag_flags!), R_TIME_LO updated.
    # Uses ONLY R_T0..R_T2, R_M0..R_M5 -> preserves ALL 31 pinned RV32 GPRs!
    a.label("jit_ecall_u_fast")
    a.addl(R_M4, R_STATE, s2.OFF_STVEC)
    a.addl(R_M0, R_STATE, s2.OFF_SEPC)
    a.addl(R_M1, R_STATE, s2.OFF_SCAUSE)
    a.ld32_cms(R_T2, R_M4)            # 3 bundles after addl R_M4 -> 0 lsu_delay / 0 Rule-9 NOPs!
    a.addl(R_M2, R_STATE, s2.OFF_STVAL)
    a.addi(R_T1, 63, s2.CAUSE_ECALL_U)
    a.andi(R_T0, R_SSTATUS, s2.SSTATUS_SIE)
    a.shli(R_T0, R_T0, 4)             # ALU1! bit 1 (SIE) -> bit 5 (SPIE)
    a.andl(R_SSTATUS, R_SSTATUS, (~(s2.SSTATUS_SIE | s2.SSTATUS_SPIE | s2.SSTATUS_SPP)) & MASK32)
    a.or_(R_SSTATUS, R_SSTATUS, R_T0)
    if debug_vga:
        a.cmpi(R_T2, 0)
        a.br_cc(CC_E, "jit_enter_interp")
    a.st32_cms(R_M0, R_PC)            # OFF_SEPC = ecall_pc
    a.st32_cms(R_M1, R_T1)            # OFF_SCAUSE = 8 (CAUSE_ECALL_U)
    a.st32_cms(R_M2, 63)              # OFF_STVAL = 0
    a.addi(R_PRIV, 63, 1)             # S-mode (hides st_cms_delay=2!)
    a.movl(R_RESV, MASK32)            # clear LR/SC reservation (hides st_cms_delay=2!)
    a.andl(R_PC, R_T2, 0xFFFFFFFC)    # direct/vectored base (cause=8 >= 0, synchronous!)
    # Compute expected S-mode tag_flags (R_T0) and check 1-entry ECALL native target cache!
    _emit_eff_satp(a, R_T2, R_TMP)
    a.shri(R_T0, R_SSTATUS, 17)
    a.andi(R_T0, R_T0, 6)
    a.ori(R_T0, R_T0, 1)              # R_PRIV == 1
    _emit_tag_flags_fs(a, R_T0, R_T2, R_TMP)
    a.addl(R_M0, R_STATE, OFF_JIT_ECALL_NAT)
    a.addl(R_M1, R_STATE, OFF_JIT_ECALL_PC)
    a.addl(R_M2, R_STATE, OFF_JIT_ECALL_SATP)
    a.addl(R_M4, R_STATE, OFF_JIT_ECALL_FL)
    a.ld32_cms(R_M5, R_M0)            # cached_nat
    a.ld32_cms(R_M1, R_M1)            # cached_pc
    a.ld32_cms(R_M2, R_M2)            # cached_satp (eff_satp!)
    a.ld32_cms(R_M4, R_M4)            # cached_fl
    if enable_hw_tlb:
        a.ld_state(R_M3, OFF_JIT_L6_02_S)
        a.st_local6(0x02, R_M3)       # HW CPL 0 (3 molecules before the first guest access: MTLR comes no earlier)
    a.mtlr(R_M5)                      # early: the checks fill the gap before RET (Rule 5)
    a.cmpi(R_M5, 0)
    a.br_cc(CC_E, "jec_miss")
    a.cmp(R_M1, R_PC)
    a.br_cc(CC_NE, "jec_miss")
    a.cmp(R_M2, R_T2)
    a.br_cc(CC_NE, "jec_miss")
    a.cmp(R_M4, R_T0)
    a.br_cc(CC_NE, "jec_miss")
    # 1-entry ECALL cache HIT!
    a.ret()

    a.label("jec_miss")
    # Probe JIT_TB_BASE once to populate ECALL cache if stvec is already compiled!
    a.ld_state(R_M5, OFF_JIT_GEN)
    a.shli(R_M5, R_M5, 4)
    a.or_(R_T1, R_T0, R_M5)           # full expected tag_flags
    a.shri(R_M0, R_PC, 1)
    a.shri(R_TMP, R_PC, 14)
    a.xor(R_M0, R_M0, R_TMP)
    a.shri(R_TMP, R_T2, 18)
    a.xor(R_M0, R_M0, R_TMP)
    a.andl(R_M0, R_M0, JIT_TB_MASK)
    a.shli(R_M0, R_M0, 4)
    a.addl(R_M0, R_M0, JIT_TB_BASE)
    a.addi(R_M1, R_M0, 4)
    a.addi(R_M2, R_M0, 8)
    a.addi(R_M3, R_M0, 12)
    a.ld32_cms(R_M0, R_M0)            # +0: tag_pc (R_PC | 1)
    a.ld32_cms(R_M1, R_M1)            # +4: tag_satp (eff_satp)
    a.ld32_cms(R_M2, R_M2)            # +8: native_pc
    a.ld32_cms(R_M3, R_M3)            # +12: tag_flags
    a.ori(R_TMP, R_PC, 1)
    a.cmp(R_M0, R_TMP)
    a.br_cc(CC_NE, "jit_dispatch")
    a.cmp(R_M1, R_T2)
    a.br_cc(CC_NE, "jit_dispatch")
    a.cmp(R_M3, R_T1)
    a.br_cc(CC_NE, "jit_dispatch")
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "jit_dispatch")
    # Populate 1-entry ECALL cache and jump immediately!
    a.st_state(OFF_JIT_ECALL_PC, R_PC)
    a.st_state(OFF_JIT_ECALL_SATP, R_T2)
    a.st_state(OFF_JIT_ECALL_FL, R_T0)
    a.st_state(OFF_JIT_ECALL_NAT, R_M2)
    a.mtlr(R_M2)
    a.ret()

    # --- jit_ecall_s_fast: S-mode ECALL fast path for SBI SET_TIMER (0x54494D45) ---
    # All other SBI EIDs (PUTCHAR, SHUTDOWN, RFNC, BASE, etc.) fall back cleanly to interpreter!
    a.label("jit_ecall_s_fast")
    a.cmpl(RV_TO_HOST[17], 0x54494D45)
    a.br_cc(CC_NE, "jit_enter_interp")
    a.mov(R_STCMP_LO, RV_TO_HOST[10])
    a.mov(R_STCMP_HI, RV_TO_HOST[11])
    # If timer deadline is within 16384 ticks, clamp R_IRQ_CNT = 512 so short timers fire promptly!
    a.cmp(R_STCMP_HI, R_TIME_HI)
    a.br_cc(CC_NE, "jesf_irq_ok")
    a.sub(R_M1, R_STCMP_LO, R_TIME_LO)
    a.cmpl(R_M1, 16384)
    a.br_cc(CC_AE, "jesf_irq_ok")
    a.movl(R_IRQ_CNT, 512)
    a.label("jesf_irq_ok")
    a.addl(R_M2, R_STATE, s2.OFF_SIP)
    a.nop()
    a.nop()
    a.ld32_cms(R_M0, R_M2)
    a.mov(RV_TO_HOST[10], 63)         # a0 = SBI_SUCCESS (0)
    a.mov(RV_TO_HOST[11], 63)         # a1 = 0
    a.andl(R_M0, R_M0, (~s2.IRQ_STIP) & MASK32)
    a.addi(R_PC, R_PC, 4)
    a.nop()
    a.st32_cms(R_M2, R_M0)
    a.br("jit_csr_recheck_irq")

    # --- jit_sstatus_recheck: zero-flush sstatus write handler (R_T0=old_sstatus, R_SSTATUS=new_sstatus) ---
    # Only flushes HW-TLB on MXR 1->0 (full) or SUM 1->0 (selective 1-VA flush if <=1 U-page installed)!
    a.label("jit_sstatus_recheck")
    if enable_hw_tlb:
        a.andn(R_M0, R_T0, R_SSTATUS)         # bits cleared by this sstatus write (old & ~new)
        a.testl(R_M0, s2.SSTATUS_MXR)
        a.br_cc(CC_NE, "jss_full_flush")
        a.testl(R_M0, s2.SSTATUS_SUM)
        a.br_cc(CC_E, "jit_csr_recheck_irq")
        # SUM 1 -> 0: invalidate only U=1 pages installed during SUM=1 (0 flushes if none, 1-VA if 1!)
        a.ld_state(R_M1, OFF_JIT_SUM_CNT)
        a.cmpi(R_M1, 0)
        a.br_cc(CC_E, "jit_csr_recheck_irq")
        a.st_state(OFF_JIT_SUM_CNT, 63)
        a.cmpi(R_M1, 1)
        a.br_cc(CC_NE, "jss_full_flush")
        a.ld_state(R_M1, OFF_JIT_SUM_VA)
        a.call("hw_tlb_flush_va")
        a.br("jit_csr_recheck_irq")
        a.label("jss_full_flush")
        a.st_state(OFF_JIT_SUM_CNT, 63)
        a.call("hw_tlb_flush")
    # Fall through to jit_csr_recheck_irq!

    # --- jit_csr_recheck_irq: zero-sync pending-IRQ guard after csrw sstatus / csrw sie / SBI SET_TIMER ---
    # Preserves ALL 31 pinned RV32 GPRs; jumps directly to `jit_dispatch` if IRQs disabled or none pending!
    a.label("jit_csr_recheck_irq")
    a.testi(R_SSTATUS, s2.SSTATUS_SIE)
    a.br_cc(CC_E, "jit_dispatch")             # IRQs disabled (e.g. local_irq_disable / SUM toggle): instant dispatch!
    a.addl(R_M1, R_STATE, OFF_JIT_LAST_TIME_LO)
    a.addl(R_M2, R_STATE, s2.OFF_SIP)
    a.addl(R_M5, R_STATE, s2.OFF_UART_THRE)
    a.ld32_cms(R_M3, R_M1)
    a.ld32_cms(R_M4, R_M2)
    a.ld32_cms(R_M5, R_M5)
    a.br("jit_recheck_irq_loaded")

    # --- jit_sret_fast: zero-sync S-mode SRET -> HW CPL update -> pending-IRQ check -> jit_dispatch ---
    # Inputs: R_PRIV == 1 (guaranteed by TB tag_flags!), R_TIME_LO updated.
    # Pipelines OFF_SEPC / LAST_TIME_LO / SIP / UART_THRE loads across branchless sstatus & CPL update!
    a.label("jit_sret_fast")
    if enable_hw_tlb:
        skip_sret_cpl = a.uid("sret_keep_cpl")
        a.testl(R_SSTATUS, s2.SSTATUS_SPP)
        a.br_cc(CC_NE, skip_sret_cpl)  # S->S keeps CPL=0
        # Zero-flush S->U transition: switch HW CPL 0->3 (local6[0x02] bit 3 = 1, WP=1)!
        # Hardware now blocks U-mode from all U=0 (0x5B/0x19) kernel PTEs with ZERO TLB flush!
        a.ld_state(R_M3, OFF_JIT_L6_02_S)
        a.ori(R_M3, R_M3, 0x08)
        a.st_local6(0x02, R_M3)
        a.label(skip_sret_cpl)
    a.addl(R_M0, R_STATE, s2.OFF_SEPC)
    a.addl(R_M1, R_STATE, OFF_JIT_LAST_TIME_LO)
    a.addl(R_M2, R_STATE, s2.OFF_SIP)
    a.ld32_cms(R_PC, R_M0)            # 3 after addl R_M0 -> 0 NOPs!
    a.ld32_cms(R_M3, R_M1)            # 3 after addl R_M1 -> 0 NOPs!
    a.ld32_cms(R_M4, R_M2)            # 3 after addl R_M2 -> 0 NOPs!
    a.addl(R_M5, R_STATE, s2.OFF_UART_THRE)
    a.shri(R_PRIV, R_SSTATUS, 8)      # ALU1! R_PRIV = SPP
    a.andi(R_PRIV, R_PRIV, 1)
    a.ld32_cms(R_M5, R_M5)            # 3 after addl R_M5 -> 0 NOPs!
    a.andi(R_T0, R_SSTATUS, s2.SSTATUS_SPIE)
    a.shri(R_T0, R_T0, 4)             # ALU1! bit 5 (SPIE) -> bit 1 (SIE)
    a.andl(R_SSTATUS, R_SSTATUS, (~(s2.SSTATUS_SIE | s2.SSTATUS_SPIE | s2.SSTATUS_SPP)) & MASK32)
    a.or_(R_SSTATUS, R_SSTATUS, R_T0)
    a.ori(R_SSTATUS, R_SSTATUS, s2.SSTATUS_SPIE)
    a.movl(R_RESV, MASK32)
    # Fast SRET return path: when hw_tsc_time=True, amortize 64-bit HW TSC poll via R_IRQ_CNT
    # (every <=32 syscalls = <20 us) while checking SIP|UART_THRE on EVERY sret + 1-entry SRET cache!
    if hw_tsc_time:
        a.or_(R_M4, R_M4, R_M5)
        a.cmpi(R_M4, 0)
        a.br_cc(CC_NE, "jri_slow")
        a.addi(R_IRQ_CNT, R_IRQ_CNT, -16)
        a.cmpi(R_IRQ_CNT, 0)
        a.br_cc(CC_LE, "jri_slow")
        # Compute expected return tag_flags (R_T0) and check 1-entry SRET native target cache!
        _emit_eff_satp(a, R_T2, R_TMP)
        a.shri(R_T0, R_SSTATUS, 17)
        a.andi(R_T0, R_T0, 6)
        a.or_(R_T0, R_T0, R_PRIV)
        _emit_tag_flags_fs(a, R_T0, R_T2, R_TMP)
        a.addl(R_M0, R_STATE, OFF_JIT_SRET_NAT)
        a.addl(R_M1, R_STATE, OFF_JIT_SRET_PC)
        a.addl(R_M2, R_STATE, OFF_JIT_SRET_SATP)
        a.addl(R_M4, R_STATE, OFF_JIT_SRET_FL)
        a.ld32_cms(R_M5, R_M0)        # cached_nat
        a.ld32_cms(R_M1, R_M1)        # cached_pc
        a.ld32_cms(R_M2, R_M2)        # cached_satp (eff_satp!)
        a.ld32_cms(R_M4, R_M4)        # cached_fl
        a.mtlr(R_M5)                  # early: the checks fill the gap before RET (Rule 5)
        a.cmpi(R_M5, 0)
        a.br_cc(CC_E, "jsr_miss")
        a.cmp(R_M1, R_PC)
        a.br_cc(CC_NE, "jsr_miss")
        a.cmp(R_M2, R_T2)
        a.br_cc(CC_NE, "jsr_miss")
        a.cmp(R_M4, R_T0)
        a.br_cc(CC_NE, "jsr_miss")
        a.ret()
        a.label("jsr_miss")
        a.ld_state(R_M5, OFF_JIT_GEN)
        a.shli(R_M5, R_M5, 4)
        a.or_(R_T1, R_T0, R_M5)
        a.shri(R_M0, R_PC, 1)
        a.shri(R_TMP, R_PC, 14)
        a.xor(R_M0, R_M0, R_TMP)
        a.shri(R_TMP, R_T2, 18)
        a.xor(R_M0, R_M0, R_TMP)
        a.andl(R_M0, R_M0, JIT_TB_MASK)
        a.shli(R_M0, R_M0, 4)
        a.addl(R_M0, R_M0, JIT_TB_BASE)
        a.addi(R_M1, R_M0, 4)
        a.addi(R_M2, R_M0, 8)
        a.addi(R_M3, R_M0, 12)
        a.ld32_cms(R_M0, R_M0)        # +0: tag_pc (R_PC | 1)
        a.ld32_cms(R_M1, R_M1)        # +4: tag_satp (eff_satp)
        a.ld32_cms(R_M2, R_M2)        # +8: native_pc
        a.ld32_cms(R_M3, R_M3)        # +12: tag_flags
        a.ori(R_TMP, R_PC, 1)
        a.cmp(R_M0, R_TMP)
        a.br_cc(CC_NE, "jit_dispatch")
        a.cmp(R_M1, R_T2)
        a.br_cc(CC_NE, "jit_dispatch")
        a.cmp(R_M3, R_T1)
        a.br_cc(CC_NE, "jit_dispatch")
        a.cmpi(R_M2, 0)
        a.br_cc(CC_E, "jit_dispatch")
        a.st_state(OFF_JIT_SRET_PC, R_PC)
        a.st_state(OFF_JIT_SRET_SATP, R_T2)
        a.st_state(OFF_JIT_SRET_FL, R_T0)
        a.st_state(OFF_JIT_SRET_NAT, R_M2)
        a.mtlr(R_M2)
        a.ret()
    # Fall through directly into jit_recheck_irq_loaded!

    a.label("jit_recheck_irq_loaded")
    a.cmp(R_TIME_LO, R_M3)
    a.br_cc(CC_AE, "jri_no_wrap")
    a.addi(R_TIME_HI, R_TIME_HI, 1)
    a.label("jri_no_wrap")
    a.st32_cms(R_M1, R_TIME_LO)
    if hw_tsc_time:
        a.emit_rd_hw_time(R_M1, R_M2, R_M3)
        a.cmp(R_M2, R_STCMP_HI)
        a.br_cc(CC_A, "jri_slow")
        a.br_cc(CC_B, "jri_chk_sip")
        a.cmp(R_M1, R_STCMP_LO)
        a.br_cc(CC_AE, "jri_slow")
    else:
        a.cmp(R_TIME_HI, R_STCMP_HI)
        a.br_cc(CC_A, "jri_slow")
        a.br_cc(CC_B, "jri_chk_sip")
        a.cmp(R_TIME_LO, R_STCMP_LO)
        a.br_cc(CC_AE, "jri_slow")
    a.label("jri_chk_sip")
    a.or_(R_M4, R_M4, R_M5)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jri_slow")
    a.br("jit_dispatch")
    a.label("jri_slow")
    a.call("jit_sync_to_mem")
    a.call("jit_fp_sync_to_mem")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_SYNC_STATE, R_TMP)
    a.st_state(s2.OFF_JIT_FP_SYNC, R_TMP)
    a.br("check_irqs")


# =============================================================================
# 2. Low-Level TM5800 Molecule Emitter Helpers (Leaf Subroutines!)
# =============================================================================

def _emit_jit_molecule_helpers(a: RV32Asm) -> None:
    """Leaf subroutines to dynamically emit TM5800 8-byte VLIW molecules into [J_CUR].

    All helpers preserve J_CUR (advancing it by 8 per emitted bundle), J_STUB_PTR..J_BLK_START,
    and r1..r15 / r16..r31. All emitted bundles have commit=True.
    """
    # --- jit_emit_pair(J_W0, J_W1): store 8-byte bundle at [J_CUR], J_CUR += 8, FP_CYC += 1 ---
    a.label("jit_emit_pair")
    a.st32_cms(J_CUR, J_W0, commit=True)
    a.addi(R_TMP, J_CUR, 4)
    a.st32_cms(R_TMP, J_W1, commit=True)
    a.addi(J_CUR, J_CUR, 8)
    a.ld_state(R_TMP2, OFF_JIT_FP_CYC)
    a.addi(R_TMP2, R_TMP2, 1)
    a.st_state(OFF_JIT_FP_CYC, R_TMP2)
    a.ret()

    # --- jit_emit_nop(): emit (NOP, commit|form2|NOP) ---
    a.label("jit_emit_nop")
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, W1_ALU0_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_2nops(): emit 2 NOP bundles (for lsu_delay=2 / load_delay=2) ---
    a.label("jit_emit_2nops")
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, W1_ALU0_NOP)
    a.st32_cms(J_CUR, J_W0, commit=True)
    a.addi(R_TMP, J_CUR, 4)
    a.st32_cms(R_TMP, J_W1, commit=True)
    a.addi(J_CUR, J_CUR, 8)
    a.ld_state(R_TMP2, OFF_JIT_FP_CYC)
    a.addi(R_TMP2, R_TMP2, 1)
    a.st_state(OFF_JIT_FP_CYC, R_TMP2)
    a.br("jit_emit_pair")

    # --- jit_emit_alu0_rr(J_E3=op, J_E0=d, J_E1=x, J_E2=y) ---
    # w0 = NOP, w1 = 0xC0000000 | (op<<20) | (d<<14) | (x<<8) | (y<<2) | 3
    a.label("jit_emit_alu0_rr")
    a.shli(J_W1, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W1, J_W1, R_TMP)
    a.orl(J_W1, J_W1, W1_ALU0_COMMIT | 3)
    a.movl(J_W0, TM5_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_alu0_imm(J_E3=op, J_E0=d, J_E1=x, J_E2=imm8) ---
    # w0 = NOP, w1 = 0xC0000000 | (op<<20) | (d<<14) | (x<<8) | (imm8 & 0xFF)
    a.label("jit_emit_alu0_imm")
    a.shli(J_W1, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.andl(R_TMP, J_E2, 0xFF)
    a.or_(J_W1, J_W1, R_TMP)
    a.orl(J_W1, J_W1, W1_ALU0_COMMIT)
    a.movl(J_W0, TM5_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_alu0_lit(J_E3=op, J_E0=d, J_E1=x, J_E2=lit32) ---
    # w0 = lit32, w1 = 0xC0000000 | (op<<20) | (d<<14) | (x<<8)
    a.label("jit_emit_alu0_lit")
    a.shli(J_W1, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.orl(J_W1, J_W1, W1_ALU0_COMMIT)
    a.mov(J_W0, J_E2)
    a.br("jit_emit_pair")

    # --- jit_emit_alu1_rr(J_E3=op, J_E0=d, J_E1=x, J_E2=y) ---
    # Rule 1: shifts (sll/srl/sra) and shladd MUST be in ALU1 (w0)!
    # w0 = (op<<20) | (d<<14) | (x<<8) | (y<<2) | 3, w1 = W1_ALU0_NOP
    a.label("jit_emit_alu1_rr")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.ori(J_W0, J_W0, 3)
    a.movl(J_W1, W1_ALU0_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_alu1_imm(J_E3=op, J_E0=d, J_E1=x, J_E2=imm8) ---
    # Rule 1 & 2: shli/shri/srai and 0x07B shift-control MUST be in ALU1 (w0)!
    # w0 = (op<<20) | (d<<14) | (x<<8) | (imm8 & 0xFF), w1 = W1_ALU0_NOP
    a.label("jit_emit_alu1_imm")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.andl(R_TMP, J_E2, 0xFF)
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, W1_ALU0_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_lsu(J_E3=op, J_E0=d, J_E1=x, J_E2=y, J_S0=k) ---
    # w0 = NOP, w1 = 0xA0000000 | (op<<20) | (d<<14) | (x<<8) | (y<<2) | (k & 3)
    a.label("jit_emit_lsu")
    a.shli(J_W1, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W1, J_W1, R_TMP)
    a.andi(R_TMP, J_S0, 3)
    a.or_(J_W1, J_W1, R_TMP)
    a.orl(J_W1, J_W1, W1_LSU_COMMIT)
    a.movl(J_W0, TM5_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_lsu_imm(J_E3=op, J_E0=d, J_E1=x, J_E2=imm8) ---
    # Local5 scratchpad / FILD / FIST LSU immediate form:
    # w0 = NOP, w1 = 0xA0000000 | (op<<20) | (d<<14) | (x<<8) | (imm8 & 0xFF)
    a.label("jit_emit_lsu_imm")
    a.shli(J_W1, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W1, J_W1, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.andl(R_TMP, J_E2, 0xFF)
    a.or_(J_W1, J_W1, R_TMP)
    a.orl(J_W1, J_W1, W1_LSU_COMMIT)
    a.movl(J_W0, TM5_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_br(J_E3=prefix, J_E2=target_addr) ---
    # w0 = prefix | ((target_addr >> 3) & 0x7FFFFF), w1 = W1_BRU_NOP
    a.label("jit_emit_br")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.movl(J_W1, W1_BRU_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_br_time(J_E3=prefix, J_E2=target_addr) ---
    # Form 3 dual-issue: { br/br_cc target | addi R_TIME_LO, R_TIME_LO, OFF_JIT_SEG_INSNS }!
    # Updates R_TIME_LO in ZERO extra bundles on both taken and fallthrough paths and resets
    # OFF_JIT_SEG_INSNS = 0; later STUB_CHAIN patching overwrites w0 only, preserving w1!
    a.label("jit_emit_br_time")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W1, 0xE0000000 | (0x103 << 20) | (R_TIME_LO << 14) | (R_TIME_LO << 8))
    a.or_(J_W1, J_W1, R_TMP)
    a.br("jit_emit_pair")

    # --- jit_inc_insns (leaf): increment both J_INSNS and OFF_JIT_SEG_INSNS ---
    a.label("jit_inc_insns")
    a.addi(J_INSNS, J_INSNS, 1)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SEG_INSNS, R_TMP)
    a.ret()

    # --- jit_drain_seg_insns (non-leaf): emit `addi R_TIME_LO, seg_insns` if seg_insns > 0 ---
    a.label("jit_drain_seg_insns")
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jdsi_ret")
    a.push_lr(J_LR)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.addi(J_E0, 63, R_TIME_LO)
    a.addi(J_E1, 63, R_TIME_LO)
    a.mov(J_E2, R_TMP)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jdsi_ret")
    a.ret()

    # --- jit_pcmap_find(J_E0 = guest_pc) -> J_E0 = native_pc (or 0 if absent) ---
    # Leaf; uses J_INSNS as exact entry count; clobbers J_E0, J_E1, J_E2, R_TMP only!
    a.label("jit_pcmap_find")
    a.mov(J_E1, J_INSNS)
    a.movl(J_E2, JIT_PC_MAP_BASE)
    a.label("jpmf_loop")
    a.cmpi(J_E1, 0)
    a.br_cc(CC_E, "jpmf_miss")
    a.ld32_cms(R_TMP, J_E2)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_E, "jpmf_hit")
    a.addi(J_E2, J_E2, JIT_PC_MAP_STRIDE)
    a.addi(J_E1, J_E1, -1)
    a.br("jpmf_loop")
    a.label("jpmf_hit")
    a.addi(R_TMP, J_E2, 4)
    a.ld32_cms(J_E0, R_TMP)
    a.ret()
    a.label("jpmf_miss")
    a.mov(J_E0, 63)
    a.ret()

    # --- jit_peek_insn(J_E0 = va) -> J_E0 = insn_word, J_E1 = ilen (0 if page-end or fwd-target) ---
    # Leaf; clobbers J_E0, J_E1, J_E2, R_TMP, R_TMP2 only! Preserves J_INSN..J_OP, J_E4, J_E5, J_S0, J_S1!
    a.label("jit_peek_insn")
    a.cmp(J_E0, J_PAGE_END)
    a.br_cc(CC_AE, "jpi_miss")
    a.ld_state(R_TMP, OFF_JIT_FWD_ACTIVE)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jpi_fetch")
    a.ld_state(J_E1, OFF_JIT_FWD_CNT)
    a.movl(J_E2, JIT_FWD_FIXUP_BASE + 8)
    a.label("jpi_fwd_loop")
    a.cmpi(J_E1, 0)
    a.br_cc(CC_E, "jpi_fetch")
    a.ld32_cms(R_TMP, J_E2)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_E, "jpi_miss")
    a.addi(J_E2, J_E2, JIT_FWD_FIXUP_STRIDE)
    a.addi(J_E1, J_E1, -1)
    a.br("jpi_fwd_loop")
    a.label("jpi_fetch")
    a.andl(R_TMP, J_E0, 0xFFF)
    a.or_(R_TMP, J_PHYS_BASE, R_TMP)
    a.ld16_phys(J_E2, R_TMP)
    a.andl(J_E2, J_E2, 0xFFFF)
    a.andi(R_TMP2, J_E2, 3)
    a.cmpi(R_TMP2, 3)
    a.br_cc(CC_NE, "jpi_is16")
    a.addi(R_TMP2, J_E0, 2)
    a.cmp(R_TMP2, J_PAGE_END)
    a.br_cc(CC_AE, "jpi_miss")
    a.addi(R_TMP, R_TMP, 2)
    a.ld16_phys(R_TMP2, R_TMP)
    a.shli(R_TMP2, R_TMP2, 16)
    a.or_(J_E0, J_E2, R_TMP2)
    a.addi(J_E1, 63, 4)
    a.ret()
    a.label("jpi_is16")
    a.mov(J_E0, J_E2)
    a.addi(J_E1, 63, 2)
    a.ret()
    a.label("jpi_miss")
    a.mov(J_E1, 63)
    a.ret()

    # --- jit_consume_fused_insn(J_E0 = extra_ilen) (leaf; clobbers R_TMP, R_TMP2 only!) ---
    # Accounts for an extra fused RV32 instruction in J_INSNS, pc_map, OFF_JIT_SEG_INSNS, and J_ILEN.
    a.label("jit_consume_fused_insn")
    a.addi(J_INSNS, J_INSNS, 1)
    a.shli(R_TMP, J_INSNS, 3)
    a.addl(R_TMP, R_TMP, JIT_PC_MAP_BASE)
    a.st32_cms(R_TMP, 63)             # clear skipped pc_map slot so jit_pcmap_find never false-hits
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SEG_INSNS, R_TMP)
    a.add(J_ILEN, J_ILEN, J_E0)
    a.ret()

    # --- jit_rv_to_host(J_E0 = rv_reg 0..31) -> J_E0 = pinned TM5800 reg (0 bundles emitted!) ---
    # x0 -> 63, x1..x15 -> r1..r15, x16..x21 -> r32..r37, x22..x27 -> r41..r46, x28..x31 -> r48..r51
    a.label("jit_rv_to_host")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jrth_nz")
    a.addi(J_E0, 63, 63)
    a.ret()
    a.label("jrth_nz")
    a.cmpi(J_E0, 16)
    a.br_cc(CC_B, "jrth_done")
    a.cmpi(J_E0, 22)
    a.br_cc(CC_B, "jrth_16")
    a.cmpi(J_E0, 28)
    a.br_cc(CC_B, "jrth_22")
    a.addi(J_E0, J_E0, 20)
    a.ret()
    a.label("jrth_22")
    a.addi(J_E0, J_E0, 19)
    a.ret()
    a.label("jrth_16")
    a.addi(J_E0, J_E0, 16)
    a.label("jrth_done")
    a.ret()

    # --- jit_emit_add_imm(J_E0=d, J_E1=x, J_E2=simm32) ---
    # Emits `addi` if -128 <= simm32 <= 127, else `addl` (1 bundle!).
    a.label("jit_emit_add_imm")
    a.cmpi(J_E2, -128)
    a.br_cc(CC_L, "jeai_lit")
    a.cmpi(J_E2, 127)
    a.br_cc(CC_A, "jeai_lit_chk")
    # Signed check: CC_L already ruled out < -128; check signed <= 127 via CC_LE!
    a.cmpi(J_E2, 127)
    a.br_cc(CC_LE, "jeai_small")
    a.label("jeai_lit_chk")
    a.label("jeai_lit")
    a.movl(J_E3, 0x183)               # addl
    a.br("jit_emit_alu0_lit")
    a.label("jeai_small")
    a.movl(J_E3, 0x103)               # addi
    a.br("jit_emit_alu0_imm")

    # --- jit_emit_fpu(J_E3=op, J_E0=wd, J_E1=wx, J_E2=wy) ---
    # Hardware FPU ALU1 atom (form=2, bits 1:0 = 00): w0 = (op<<20)|(wd<<14)|(wx<<8)|(wy<<2), w1 = W1_ALU0_NOP
    a.label("jit_emit_fpu")
    a.shli(J_W0, J_E3, 20)
    a.andi(R_TMP, J_E0, 31)
    a.shli(R_TMP, R_TMP, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.andi(R_TMP, J_E1, 31)
    a.shli(R_TMP, R_TMP, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.andi(R_TMP, J_E2, 31)
    a.shli(R_TMP, R_TMP, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, W1_ALU0_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_fbrcc(J_E3=cc, J_E2=target_addr) ---
    # Hardware FBRCC (64-bit form=3, top3=6, CMIT=0 -> 0x74B00000, matching 85/85 in CMS 4.3.0#7!)
    a.label("jit_emit_fbrcc")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.andi(R_TMP, J_E3, 15)
    a.shli(R_TMP, R_TMP, 25)
    a.or_(J_W0, J_W0, R_TMP)
    a.orl(J_W0, J_W0, 6 << 29)
    a.movl(J_W1, 0x74B00000)
    a.br("jit_emit_pair")

    # --- jit_fp_prepare_compile: initialize block FP scoreboard & sync w0..w29 on 1st inline FP op ---
    # Preserves J_INSN..J_IMM, J_OP, J_CUR..J_BLK_START, J_S0, J_S1, J_E4, J_E5!
    a.label("jit_fp_prepare_compile")
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jfpc_fast_ret")
    a.push_lr(J_LR)
    a.call("jit_sched_seal_spec")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_FP_BLK_USED, R_TMP)
    a.st_state(OFF_JIT_FP_USED, R_TMP)
    a.st_state(OFF_JIT_FP_BLK_DIRTY, 63)
    a.st_state(OFF_JIT_FP_MAX_RDY, 63)
    a.movl(J_E0, JIT_FP_SCORE_BASE)
    a.movl(J_E1, JIT_FP_SCORE_BASE + 128)
    a.label("jfpc_zero_loop")
    a.st32_cms(J_E0, 63)
    a.addi(J_E0, J_E0, 4)
    a.cmp(J_E0, J_E1)
    a.br_cc(CC_B, "jfpc_zero_loop")
    a.movl(J_E0, JIT_FP_RD_BASE)
    a.movl(J_E1, JIT_FP_RD_BASE + 128)
    a.label("jfpc_zero_rd_loop")
    a.st32_cms(J_E0, 63)
    a.addi(J_E0, J_E0, 4)
    a.cmp(J_E0, J_E1)
    a.br_cc(CC_B, "jfpc_zero_rd_loop")
    a.ld_state(R_TMP, s2.OFF_JIT_FP_SYNC)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jfpc_done")
    # Save J_INSNS/J_PAGE_END/J_PHYS_BASE (R_M0..R_M2) across jit_fp_sync_from_mem!
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.call("jit_fp_sync_from_mem")
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.label("jfpc_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jfpc_fast_ret")
    a.ret()

    # --- jit_fp_wait_w(J_E0 = wreg 0..31): emit NOPs until OFF_JIT_FP_CYC >= SCORE[wreg] ---
    # Preserves J_INSN..J_IMM, J_OP, J_CUR..J_S1, J_E4, J_E5; clobbers J_E0, J_W0, J_W1, R_TMP, R_TMP2.
    a.label("jit_fp_wait_w")
    a.shli(R_TMP, J_E0, 2)
    a.addl(R_TMP, R_TMP, JIT_FP_SCORE_BASE)
    a.ld32_cms(J_E0, R_TMP)
    a.ld_state(R_TMP, OFF_JIT_FP_CYC)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_AE, "jfww_fast_ret")
    a.push_lr(J_LR)
    a.label("jfww_loop")
    a.call("jit_emit_nop")
    a.ld_state(R_TMP, OFF_JIT_FP_CYC)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_B, "jfww_loop")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jfww_fast_ret")
    a.ret()

    # --- jit_fp_mark_w(J_E0 = wreg 0..31, J_E1 = lat_cycles): record ready cycle for wreg ---
    a.label("jit_fp_mark_w")
    a.ld_state(R_TMP2, OFF_JIT_FP_CYC)
    a.shli(J_E0, J_E0, 2)
    a.addl(R_TMP, J_E0, JIT_FP_RD_BASE)
    a.ld32_cms(J_W0, R_TMP)           # preserve rd_p1 in lower 16 bits
    a.andl(J_W0, J_W0, 0xFFFF)
    a.shli(J_W1, R_TMP2, 16)          # wr_p1 = (OFF_JIT_FP_CYC - 1) + 1 = OFF_JIT_FP_CYC!
    a.or_(J_W0, J_W0, J_W1)
    a.st32_cms(R_TMP, J_W0)
    a.addl(J_E0, J_E0, JIT_FP_SCORE_BASE)
    a.add(R_TMP2, R_TMP2, J_E1)
    a.st32_cms(J_E0, R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_FP_MAX_RDY)
    a.cmp(R_TMP2, R_TMP)
    a.br_cc(CC_BE, "jfmw_done")
    a.st_state(OFF_JIT_FP_MAX_RDY, R_TMP2)
    a.label("jfmw_done")
    a.ret()

    # --- jit_fp_mark_dirty(J_E0 = wreg 0..29 or 31): set bit wreg in OFF_JIT_FP_BLK_DIRTY ---
    a.label("jit_fp_mark_dirty")
    a.addi(J_E1, 63, 1)
    a.sll(J_E1, J_E1, J_E0)
    a.ld_state(R_TMP2, OFF_JIT_FP_BLK_DIRTY)
    a.or_(R_TMP2, R_TMP2, J_E1)
    a.st_state(OFF_JIT_FP_BLK_DIRTY, R_TMP2)
    a.ret()

    # --- jit_fp_flush_and_drain / jit_fp_flush_for_br ---
    # `jit_fp_flush_and_drain`: full drain (OFF_JIT_FP_CYC >= MAX_RDY) for raw FP/interp/trap exits.
    # `jit_fp_flush_for_br`: branch-tail drain (MAX_RDY - 1; br executes at MAX_RDY - 1 so target
    # bundle 0 executes at >= MAX_RDY -> exact dist >= 4 for Rule 11 even with scheduled cmp/orl!).
    a.label("jit_fp_flush_for_br")
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jffad_fast_ret")
    a.addi(J_E1, 63, 1)               # slack = 1 bundle (covered by emitted br!)
    a.br("jffad_entry")

    a.label("jit_fp_flush_and_drain")
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jffad_fast_ret")
    a.mov(J_E1, 63)                   # slack = 0 (full drain)
    a.label("jffad_entry")
    a.ld_state(J_E2, OFF_JIT_FP_BLK_DIRTY)
    a.cmpi(J_E2, 0)
    a.br_cc(CC_NE, "jffad_work")
    a.ld_state(J_E0, OFF_JIT_FP_CYC)
    a.ld_state(R_TMP2, OFF_JIT_FP_MAX_RDY)
    a.sub(R_TMP2, R_TMP2, J_E1)
    a.cmp(J_E0, R_TMP2)
    a.br_cc(CC_GE, "jffad_fast_ret")
    a.label("jffad_work")
    a.push_lr(J_LR)
    a.push(J_E1)                      # preserve slack across jit_sched_flush!
    # Schedule `orl R_FP_DIRTY, R_FP_DIRTY, blk_dirty` INTO the open VLIW window BEFORE flushing
    # so it dual-issues with pending FPU/ALU ops (0x1BB does NOT modify flags!).
    a.ld_state(J_E2, OFF_JIT_FP_BLK_DIRTY)
    a.cmpi(J_E2, 0)
    a.br_cc(CC_E, "jffad_do_flush")
    a.st_state(OFF_JIT_FP_BLK_DIRTY, 63)
    a.addi(J_E0, 63, R_FP_DIRTY)
    a.addi(J_E1, 63, R_FP_DIRTY)
    a.movl(J_E3, 0x1BB)               # orl R_FP_DIRTY, R_FP_DIRTY, blk_dirty
    a.call("jit_sched_alu0_lit")
    a.label("jffad_do_flush")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.pop(J_E1)
    a.ld_state(J_E0, OFF_JIT_FP_MAX_RDY)
    a.sub(J_E0, J_E0, J_E1)
    a.label("jffad_loop")
    a.ld_state(R_TMP, OFF_JIT_FP_CYC)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_GE, "jffad_done")
    a.call("jit_emit_nop")
    a.br("jffad_loop")
    a.label("jffad_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jffad_fast_ret")
    a.ret()


# =============================================================================
# 2b. Native TM5800 4-Wide 64/128-Bit VLIW Bundle Packer & Window Scheduler
# =============================================================================

def _emit_jit_vliw_scheduler(a: RV32Asm, *, enable_hw_tlb: bool = False) -> None:
    """Emit the native TM5800 4-wide VLIW window list scheduler (`jit_sched_*`).

    Packs atoms across consecutive RV32 instructions into real-silicon-safe
    64-bit (`form=1,2,3`) and 16-byte-aligned 128-bit (`form=0`) molecules:
      - Exact RAW/WAR/WAW + load_delay=2 + lsu_delay=2 + st_cms_delay=2 tracking
      - Heterogeneous ALUs: shifts/shladd/0x07B strictly in ALU1; literals in ALU0;
        flex ALU migrates ALU0->ALU1 automatically when an ALU0 literal arrives
      - Fills `load_delay=2` and `lsu_delay=2` shadow slots with independent ops
      - 1-bundle lookahead 0-cycle alignment promotion guarantees 16B alignment for
        every 128-bit `form=0` molecule with ZERO alignment NOPs
      - `subi.c` (0x173) loop-counter branch fusion (eliminates `cmp r, x0`)
      - Preserves `J_INSN..J_OP`, `J_E4..J_E5`, `J_CUR..J_S1` across all calls.
    """

    # --- jit_sched_reset (leaf): 8x-unrolled zero of 64-word scoreboard & reset header ---
    a.label("jit_sched_reset")
    a.movl(J_E0, JIT_SCHED_SB)
    a.movl(J_E1, JIT_SCHED_SB + 4)
    a.movl(J_E2, JIT_SCHED_SB + 8)
    a.movl(J_E3, JIT_SCHED_SB + 12)
    a.movl(J_W0, JIT_SCHED_SB + 16)
    a.movl(J_W1, JIT_SCHED_SB + 20)
    a.movl(R_TMP, JIT_SCHED_SB + 24)
    a.movl(R_TMP2, JIT_SCHED_SB + 28)
    a.label("jsr_sb_loop")
    a.st32_cms(J_E0, 63)
    a.addi(J_E0, J_E0, 32)
    a.st32_cms(J_E1, 63)
    a.addi(J_E1, J_E1, 32)
    a.st32_cms(J_E2, 63)
    a.addi(J_E2, J_E2, 32)
    a.st32_cms(J_E3, 63)
    a.addi(J_E3, J_E3, 32)
    a.st32_cms(J_W0, 63)
    a.addi(J_W0, J_W0, 32)
    a.st32_cms(J_W1, 63)
    a.addi(J_W1, J_W1, 32)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, R_TMP, 32)
    a.st32_cms(R_TMP2, 63)
    a.addi(R_TMP2, R_TMP2, 32)
    a.cmpl(J_E0, JIT_SCHED_SB + 256)
    a.br_cc(CC_B, "jsr_sb_loop")
    # Reset 10-word header at JIT_SCHED_HDR
    a.movl(J_W0, JIT_SCHED_HDR)
    a.addi(J_E0, 63, JIT_SCHED_BASE_CYC - 1)   # 15 = empty
    a.addi(J_E1, 63, JIT_SCHED_BASE_CYC)       # 16 = barrier_cyc
    a.addl(R_TMP, J_W0, OFF_SH_LDP_N)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jsr_no_slots")
    a.st32_cms(R_TMP, 63)
    a.addi(J_E1, J_E1, 1)                      # one molecule without guest accesses, see jit_sched_win_sync
    a.label("jsr_no_slots")
    a.st32_cms(J_W0, J_E0)                     # +0x00 MAX_CYC = 15
    a.addi(R_TMP, J_W0, OFF_SH_MAX_WR_CYC)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MAX_LD_CYC)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_FLAGS_WR)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_FLAGS_RD)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_ST_CMS)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_LAST_LSU)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_BARRIER)
    a.st32_cms(R_TMP, J_E1)                    # +0x1C BARRIER = 16
    a.addi(R_TMP, J_W0, OFF_SH_MAX_RET)
    a.st32_cms(R_TMP, J_E0)                    # +0x20 MAX_RET = 15
    a.addi(R_TMP, J_W0, OFF_SH_INIT_HI)
    a.st32_cms(R_TMP, 63)                      # +0x24 INIT_HI = 0
    a.addi(R_TMP, J_W0, OFF_SH_BR_BARRIER)
    a.st32_cms(R_TMP, J_E1)                    # +0x28 BR_BARRIER = 16
    a.addl(R_TMP, J_W0, OFF_SH_EA_BARRIER)
    a.st32_cms(R_TMP, J_E1)                    # +0x84 EA_BARRIER = 16
    a.addi(R_TMP, J_W0, OFF_SH_COMMIT_CYC)
    a.st32_cms(R_TMP, J_E0)                    # +0x40 COMMIT_CYC = 15 (empty)
    a.addl(R_TMP, J_W0, OFF_SH_SCR_CYC)
    a.st32_cms(R_TMP, 63)
    for off in (OFF_SH_WIN, OFF_SH_LDP_ON, OFF_SH_ST_OPEN, OFF_SH_LD_MIN, OFF_SH_CLOSE):
        a.addl(R_TMP, J_W0, off)
        a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_SPEC_PC)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_SPEC_ST)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_SPEC_HAS_LSU)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_LAST_ST)
    a.st32_cms(R_TMP, 63)
    a.mov(J_E2, 63)                            # SPEC_OK = 0 by default
    if enable_hw_tlb:
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jsr_spec_wr")
        a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "jsr_spec_wr")
        a.addi(J_E2, 63, 1)                    # Sv32 HW-TLB non-FP -> enable CMIT=0 speculative window!
        a.label("jsr_spec_wr")
    a.addi(R_TMP, J_W0, OFF_SH_SPEC_OK)
    a.st32_cms(R_TMP, J_E2)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_FIST)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jsr_mmx_clean")
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_PAIR)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_FREE)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_LDR)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_W)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_RB_PC)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_RB_CYC)
    a.st32_cms(R_TMP, 63)
    a.label("jsr_mmx_clean")
    a.ret()

    # --- jit_sched_seal_spec (non-leaf; preserves J_E4, J_E5, J_S0, J_S1, J_INSN..J_OP) ---
    # Commits any active CMIT=0 speculative window and disables SPEC_OK for the current window
    # (used before unshadowed r48..r51 loads/MULs and non-speculative AMO/Pattern-A/B/C ops).
    a.label("jit_sched_seal_spec")
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_PC)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jsss_clear")
    a.push_lr(J_LR)
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.br("jsss_done")
    a.label("jsss_clear")
    a.push_lr(J_LR)
    a.call("jit_sched_win_sync")
    a.label("jsss_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
    a.st32_cms(R_TMP, 63)
    a.ret()

    # --- jcg_site_is_nospec (leaf; clobbers J_E0, J_W0, R_TMP) -> J_E0 = 1 if the access at J_PC must not speculate ---
    a.label("jcg_site_is_nospec")
    a.add(J_W0, J_PC, J_ILEN)
    a.label("jcsn_key")
    a.ori(J_W0, J_W0, 1)
    _emit_nospec_slot(a, J_E0, J_W0, R_TMP)
    a.ld32_cms(R_TMP, J_E0)
    a.addi(J_E0, J_E0, 4)
    a.cmp(R_TMP, J_W0)
    a.br_cc(CC_NE, "jcsn_no")
    a.ld32_cms(R_TMP, J_E0)
    a.cmpi(R_TMP, JIT_NOSPEC_THRESH)
    a.br_cc(CC_L, "jcsn_no")
    a.addi(J_E0, 63, 1)
    a.ret()
    a.label("jcsn_no")
    a.mov(J_E0, 63)
    a.ret()

    # --- jcg_site_is_noalias (as above) -> J_E0 = 1 if no load may move above the store at J_PC (alias traps) ---
    a.label("jcg_site_is_noalias")
    a.add(J_W0, J_PC, J_ILEN)
    a.addl(J_W0, J_W0, _NOALIAS_KEY)
    a.br("jcsn_key")

    if enable_hw_tlb:
        # --- jcg_spec_preflight: before the address calc of a guest load/store at J_PC ---
        # Under Sv32 speculation: seal for a non-speculative site, flush when the window is nearly full (so the SPEC_PC of the
        # stub cannot go stale), then latch SPEC_PC.
        a.label("jcg_spec_preflight")
        a.push_lr(J_LR)
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jcsp_done")
        a.call("jcg_site_is_nospec")
        a.cmpi(J_E0, 0)
        a.br_cc(CC_E, "jcsp_chk")
        a.call("jit_sched_seal_spec")
        a.br("jcsp_done")
        a.label("jcsp_chk")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jcsp_done")
        a.call("jcg_alias_preflight")
        a.movl(R_TMP, JIT_SCHED_HDR)
        a.ld32_cms(R_TMP, R_TMP)          # MAX_CYC
        a.cmpi(R_TMP, JIT_SCHED_BASE_CYC + JIT_SCHED_SOFT_LIMIT - 8)
        a.br_cc(CC_B, "jcsp_latch")
        a.addi(J_E0, 63, 2)
        a.call("jit_sched_flush")
        a.label("jcsp_latch")
        a.movl(R_TMP2, JIT_SCHED_HDR + OFF_SH_SPEC_PC)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "jcsp_done")
        a.st32_cms(R_TMP2, J_PC)
        a.label("jcsp_done")
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.ret()

        # --- jcg_alias_preflight / jcg_alias_placed(J_E0 = cycle, preserved): around the placement of a guest access ---
        # An access that keeps trapping on alias slots goes to a window without live slots (the commit empties them), and no
        # later load moves above it.
        a.label("jcg_alias_preflight")
        a.push_lr(J_LR)
        a.call("jcg_site_is_noalias")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_NOALIAS)
        a.st32_cms(R_TMP, J_E0)
        a.cmpi(J_E0, 0)
        a.br_cc(CC_E, "jcap_done")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_LDP_N)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jcap_done")
        a.addi(J_E0, 63, 2)
        a.call("jit_sched_flush")
        a.label("jcap_done")
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.ret()
        a.label("jcg_alias_placed")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_NOALIAS)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jcapl_done")
        a.addi(R_TMP2, J_E0, 1)
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_LD_MIN)
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jcapl_done")
        a.ret()

    # --- jit_sched_win_sync (leaf; clobbers J_W0, R_TMP, R_TMP2) ---
    # Called by jcg_load/jcg_store with SPEC_PC latched, after the address calc. If the last window ended in a store,
    # BR_BARRIER still allows its CMIT=1 bundle: move past it, or a LATER ALU op could join that bundle and run twice on
    # ROLLBK. (Re-executing the pure-scratch address calc is harmless.) Then start a new store table in a new window.
    a.label("jit_sched_win_sync")
    a.movl(J_W0, JIT_SCHED_HDR)
    a.addl(R_TMP, J_W0, OFF_SH_CLOSE)
    a.ld32_cms(R_TMP, R_TMP)
    a.addi(R_TMP2, J_W0, OFF_SH_BR_BARRIER)
    a.ld32_cms(R_TMP2, R_TMP2)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_B, "jsws_bar_ok")
    a.addi(R_TMP2, R_TMP, 1)
    a.addi(R_TMP, J_W0, OFF_SH_BR_BARRIER)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jsws_bar_ok")
    a.addl(J_W0, J_W0, OFF_SH_WIN)
    a.ld32_cms(R_TMP, J_W0)
    a.cmp(R_TMP, R_TMP2)
    a.br_cc(CC_E, "jsws_done")
    # The old window's alias slots are still live in the molecule after its commit: keep guest accesses out of it.
    a.addi(R_TMP, J_W0, OFF_SH_LDP_N - OFF_SH_WIN)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsws_no_slots")
    a.addi(R_TMP2, R_TMP2, 1)
    a.addi(R_TMP, J_W0, OFF_SH_BR_BARRIER - OFF_SH_WIN)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jsws_no_slots")
    a.st32_cms(J_W0, R_TMP2)
    a.addi(R_TMP, J_W0, OFF_SH_LDP_N - OFF_SH_WIN)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_ST_N - OFF_SH_WIN)
    a.st32_cms(R_TMP, 63)
    a.addi(R_TMP, J_W0, OFF_SH_MUL_N - OFF_SH_WIN)
    a.st32_cms(R_TMP, 63)
    a.label("jsws_done")
    a.ret()

    # --- jit_sched_ensure_slot(J_W0 = slot_idx) (leaf; preserves J_E0..J_E5, J_S0, J_S1) ---
    a.label("jit_sched_ensure_slot")
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_INIT_HI)
    a.ld32_cms(J_W1, R_TMP)                    # init_hi
    a.cmp(J_W0, J_W1)
    a.br_cc(CC_B, "jses_done")
    a.label("jses_loop")
    a.shli(R_TMP2, J_W1, 5)
    a.addl(R_TMP2, R_TMP2, JIT_SCHED_SLOTS)
    a.movl(R_TMP, TM5_NOP)
    a.st32_cms(R_TMP2, R_TMP)                  # +0x00 alu0 = TM5_NOP
    a.addi(R_TMP2, R_TMP2, 4)
    a.st32_cms(R_TMP2, R_TMP)                  # +0x04 alu1 = TM5_NOP
    a.movl(R_TMP, _TM5_LSU_NOP)
    a.addi(R_TMP2, R_TMP2, 4)
    a.st32_cms(R_TMP2, R_TMP)                  # +0x08 lsu  = LSU_NOP
    a.addi(R_TMP2, R_TMP2, 12)
    a.st32_cms(R_TMP2, 63)                     # +0x14 flags = 0
    a.addi(J_W1, J_W1, 1)
    a.cmp(J_W0, J_W1)
    a.br_cc(CC_AE, "jses_loop")
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_INIT_HI)
    a.st32_cms(R_TMP, J_W1)
    a.label("jses_done")
    a.ret()

    # --- jit_sched_needs128(J_E0 = fl) -> J_E0 = 0 or 1 (leaf; clobbers J_E0, R_TMP) ---
    a.label("jit_sched_needs128")
    a.andi(R_TMP, J_E0, 0x0F)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsn_no")
    a.testi(J_E0, SLF_HAS_BRU)
    a.br_cc(CC_E, "jsn_nobru")
    a.testi(J_E0, SLF_HAS_ALU1 | SLF_HAS_LSU | SLF_HAS_LIT)
    a.br_cc(CC_NE, "jsn_yes")
    a.br("jsn_no")
    a.label("jsn_nobru")
    a.testi(J_E0, SLF_HAS_LSU)
    a.br_cc(CC_E, "jsn_nolsu")
    a.testi(J_E0, SLF_HAS_ALU0)
    a.br_cc(CC_NE, "jsn_yes")
    a.br("jsn_no")
    a.label("jsn_nolsu")
    a.andi(R_TMP, J_E0, SLF_HAS_LIT | SLF_HAS_ALU1)
    a.cmpi(R_TMP, SLF_HAS_LIT | SLF_HAS_ALU1)
    a.br_cc(CC_E, "jsn_yes")
    a.label("jsn_no")
    a.mov(J_E0, 63)
    a.ret()
    a.label("jsn_yes")
    a.addi(J_E0, 63, 1)
    a.ret()

    # --- jit_align_clear_all (leaf): reset proven 2B/4B register alignment bitmasks ---
    a.label("jit_align_clear_all")
    a.st_state(OFF_JIT_ALIGN4_LO, 63)
    a.st_state(OFF_JIT_ALIGN4_HI, 63)
    a.st_state(OFF_JIT_ALIGN2_LO, 63)
    a.st_state(OFF_JIT_ALIGN2_HI, 63)
    a.ret()

    # --- jit_sp_record(J_E0 = imm, J_E1 = host_reg) (leaf): cache sw host_reg, imm(sp) ---
    # Preserves J_E4, J_E5, J_S0, J_S1, J_INSN..J_OP; clobbers J_E0..J_E3, J_W0, J_W1, R_TMP, R_TMP2.
    a.label("jit_sp_record")
    a.ld_state(R_TMP, OFF_JIT_SP_DELTA)
    a.add(J_E0, J_E0, R_TMP)                  # J_E0 = sp_slot = sp_delta + imm
    a.ld_state(J_E2, OFF_JIT_SP_CNT)          # J_E2 = cnt (0..8)
    a.movl(J_W0, JIT_SP_CACHE_BASE)           # ptr
    a.shli(R_TMP, J_E2, 3)
    a.add(J_W1, J_W0, R_TMP)                  # end_ptr
    a.mov(J_E3, 63)                           # first_dead_ptr = 0
    a.label("jspr_scan")
    a.cmp(J_W0, J_W1)
    a.br_cc(CC_AE, "jspr_insert")
    a.ld32_cms(R_TMP, J_W0)                   # entry.slot
    a.addi(R_TMP2, J_W0, 4)
    a.ld32_cms(R_TMP2, R_TMP2)                # entry.host_reg
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_E, "jspr_overwrite")
    a.cmpi(R_TMP2, 62)
    a.br_cc(CC_NE, "jspr_next")
    a.cmpi(J_E3, 0)
    a.br_cc(CC_NE, "jspr_next")
    a.mov(J_E3, J_W0)                         # remember first dead slot
    a.label("jspr_next")
    a.addi(J_W0, J_W0, 8)
    a.br("jspr_scan")
    a.label("jspr_insert")
    a.cmpi(J_E3, 0)
    a.br_cc(CC_E, "jspr_append")
    a.mov(J_W0, J_E3)                         # reuse dead slot!
    a.br("jspr_overwrite")
    a.label("jspr_append")
    a.cmpi(J_E2, JIT_SP_CACHE_MAX)
    a.br_cc(CC_B, "jspr_grow")
    a.movl(J_W0, JIT_SP_CACHE_BASE)           # full: overwrite entry 0
    a.br("jspr_overwrite")
    a.label("jspr_grow")
    a.addi(J_E2, J_E2, 1)
    a.st_state(OFF_JIT_SP_CNT, J_E2)
    a.label("jspr_overwrite")
    a.st32_cms(J_W0, J_E0)
    a.addi(J_W0, J_W0, 4)
    a.st32_cms(J_W0, J_E1)
    a.ret()

    # --- jit_sp_lookup(J_E0 = imm) -> J_E0 = cached host_reg (0..61 or 63) else 62 (miss!) (leaf) ---
    a.label("jit_sp_lookup")
    a.ld_state(J_E1, OFF_JIT_SP_CNT)
    a.cmpi(J_E1, 0)
    a.br_cc(CC_E, "jspl_miss")
    a.ld_state(R_TMP, OFF_JIT_SP_DELTA)
    a.add(J_E0, J_E0, R_TMP)                  # sp_slot
    a.movl(J_W0, JIT_SP_CACHE_BASE)
    a.shli(J_E1, J_E1, 3)
    a.add(J_W1, J_W0, J_E1)                   # end_ptr
    a.label("jspl_loop")
    a.cmp(J_W0, J_W1)
    a.br_cc(CC_AE, "jspl_miss")
    a.ld32_cms(R_TMP, J_W0)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_NE, "jspl_next")
    a.addi(R_TMP2, J_W0, 4)
    a.ld32_cms(R_TMP2, R_TMP2)
    a.cmpi(R_TMP2, 62)
    a.br_cc(CC_E, "jspl_next")
    a.mov(J_E0, R_TMP2)
    a.ret()
    a.label("jspl_next")
    a.addi(J_W0, J_W0, 8)
    a.br("jspl_loop")
    a.label("jspl_miss")
    a.addi(J_E0, 63, 62)
    a.ret()

    # --- jit_align_get_host(J_E0 = host_reg) -> J_E0 = bits (bit0=align2, bit1=align4) (leaf) ---
    # Clobbers J_E0, R_TMP, R_TMP2 only; preserves J_E1..J_E5, J_S0, J_S1!
    a.label("jit_align_get_host")
    a.cmpi(J_E0, 63)
    a.br_cc(CC_NE, "jagh_not0")
    a.addi(J_E0, 63, 3)               # r63 (zero) is always 4B & 2B aligned!
    a.ret()
    a.label("jagh_not0")
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jagh_none")
    a.cmpi(J_E0, 32)
    a.br_cc(CC_AE, "jagh_hi")
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.mov(J_E0, 63)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.and_(R_TMP, R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jagh_ret")
    a.ori(J_E0, J_E0, 1)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_LO)
    a.and_(R_TMP, R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jagh_ret")
    a.ori(J_E0, J_E0, 2)
    a.ret()
    a.label("jagh_hi")
    a.addi(J_E0, J_E0, -32)
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.mov(J_E0, 63)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.and_(R_TMP, R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jagh_ret")
    a.ori(J_E0, J_E0, 1)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_HI)
    a.and_(R_TMP, R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jagh_ret")
    a.ori(J_E0, J_E0, 2)
    a.label("jagh_ret")
    a.ret()
    a.label("jagh_none")
    a.mov(J_E0, 63)
    a.ret()

    # --- jit_align_set_host(J_E0 = host_reg, J_E1 = bits: bit0=align2, bit1=align4) (leaf) ---
    # Clobbers J_E0, J_E1, R_TMP, R_TMP2 only; preserves J_E2..J_E5, J_S0, J_S1!
    a.label("jit_align_set_host")
    a.cmpi(J_E1, 0)
    a.br_cc(CC_E, "jash_ret")
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jash_ret")
    a.cmpi(J_E0, 32)
    a.br_cc(CC_AE, "jash_hi")
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_LO, R_TMP, tmp=J_E0)
    a.testi(J_E1, 2)
    a.br_cc(CC_E, "jash_ret")
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_LO)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_LO, R_TMP, tmp=J_E0)
    a.ret()
    a.label("jash_hi")
    a.addi(J_E0, J_E0, -32)
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_HI, R_TMP, tmp=J_E0)
    a.testi(J_E1, 2)
    a.br_cc(CC_E, "jash_ret")
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_HI)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_HI, R_TMP, tmp=J_E0)
    a.label("jash_ret")
    a.ret()

    # --- jit_sched_record_ext_wr(J_E0 = host_reg) (leaf): mark wr_cyc[host_reg] = 15 & MAX_WR = 15 ---
    a.label("jit_sched_record_ext_wr")
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.cmpi(J_E0, 1)
    a.br_cc(CC_NE, "jsrew_nora")
    a.st_state(OFF_JIT_KNOWN_RA, 63)
    a.label("jsrew_nora")
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jsrew_done")
    # Clear proven alignment bits for host_reg (J_E0)!
    a.cmpi(J_E0, 32)
    a.br_cc(CC_AE, "jsrew_al_hi")
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsrew_al_ok")
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.push(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_LO, R_TMP)
    a.pop(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_LO)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_LO, R_TMP)
    a.br("jsrew_al_ok")
    a.label("jsrew_al_hi")
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsrew_al_ok")
    a.addi(R_TMP2, J_E0, -32)
    a.addi(R_TMP, 63, 1)
    a.sll(R_TMP2, R_TMP, R_TMP2)
    a.push(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_HI, R_TMP)
    a.pop(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_HI)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_HI, R_TMP)
    a.label("jsrew_al_ok")
    a.shli(R_TMP, J_E0, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.addi(R_TMP2, 63, JIT_SCHED_BASE_CYC - 1)  # wr_cyc = 15 -> ALU ready @ 16, LSU waits @ 18!
    a.st32_cms(R_TMP, R_TMP2)
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MAX_WR_CYC)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jsrew_done")
    a.ret()

    # --- jit_sched_record_ext_ld(J_E0 = host_reg) (leaf): mark wr=15, ld=15, MAX_WR=15, MAX_LD=15 ---
    a.label("jit_sched_record_ext_ld")
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.cmpi(J_E0, 1)
    a.br_cc(CC_NE, "jsreld_nora")
    a.st_state(OFF_JIT_KNOWN_RA, 63)
    a.label("jsreld_nora")
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jsreld_hdr")
    a.cmpi(J_E0, 32)
    a.br_cc(CC_AE, "jsreld_al_hi")
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsreld_al_ok")
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.push(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_LO, R_TMP)
    a.pop(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_LO)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_LO, R_TMP)
    a.br("jsreld_al_ok")
    a.label("jsreld_al_hi")
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsreld_al_ok")
    a.addi(R_TMP2, J_E0, -32)
    a.addi(R_TMP, 63, 1)
    a.sll(R_TMP2, R_TMP, R_TMP2)
    a.push(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_HI, R_TMP)
    a.pop(R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_HI)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_HI, R_TMP)
    a.label("jsreld_al_ok")
    a.shli(R_TMP, J_E0, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.movl(R_TMP2, (JIT_SCHED_BASE_CYC - 1) | ((JIT_SCHED_BASE_CYC - 1) << 20))
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jsreld_hdr")
    a.addi(R_TMP2, 63, JIT_SCHED_BASE_CYC - 1)
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MAX_WR_CYC)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, R_TMP, OFF_SH_MAX_LD_CYC - OFF_SH_MAX_WR_CYC)
    a.st32_cms(R_TMP, R_TMP2)
    a.ret()

    # --- jit_sched_record_ext_st_cms (leaf): mark ST_CMS_CYC = 15 (Rule 9 guard!) ---
    a.label("jit_sched_record_ext_st_cms")
    a.addi(R_TMP2, 63, JIT_SCHED_BASE_CYC - 1)
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_ST_CMS)
    a.st32_cms(R_TMP, R_TMP2)
    a.ret()

    # --- jit_sched_place (ZERO-SPILL LEAF fast path! Register args: J_E1=kind, J_E2=aflags, J_E3=regs,
    #                      J_W0=atom, J_W1=lit_or_paired; optional patch_ptr in JIT_SCHED_ARG+OFF_SA_PATCH.
    #                      Uses only free scratch r0, r61, J_LR(r58), R_TMP, R_TMP2, J_E0; preserves
    #                      J_INSN..J_OP, J_E4..J_E5, J_CUR..J_S1, and hardware LR!) ---
    J_P0 = 0                                   # r0: JIT_SCHED_HDR (free during compilation)
    J_P1 = 61                                  # r61: SB -> raw_lat -> fl -> sb[d] (unused Stage-2 GPR!)
    J_P2 = J_LR                                # r58: sb[d] -> slot_ptr -> addr_d (leaf scratch!)

    a.label("jit_sched_place")
    a.movl(J_P0, JIT_SCHED_HDR)
    a.movl(J_P1, JIT_SCHED_SB)

    # Track compile-time known x1 (ra), unshadowed r48..r51 (x28..x31), & proven 2B/4B alignment bits!
    a.shri(J_E0, J_E3, 16)
    a.andi(J_E0, J_E0, 63)
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jsp_ra_ok")
    if enable_hw_tlb:
        # Real TM5800 silicon shadows r0..r47 ONLY (VAIO T6): r48..r51 (x28..x31) are unshadowed!
        # If writing r48..r51 while SPEC_OK==1: commit any active CMIT=0 sub-window IN PLACE
        # (ZERO flush! Simply mark slots[c_cmit] with SLF_FORCE_CMIT1 & advance BR_BARRIER!),
        # and mark this r48..r51 write itself with SAFL_SPEC_ST (reused as "force CMIT=1, reset sub-window")!
        a.cmpi(J_E0, 48)
        a.br_cc(CC_B, "jsp_spec_d_ok")
        a.cmpi(J_E0, 51)
        a.br_cc(CC_A, "jsp_spec_d_ok")
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP2, R_TMP)
        a.cmpi(R_TMP2, 0)
        a.br_cc(CC_E, "jsp_spec_d_ok")
        # A guest load into r48..r51 is itself the commit point of the open window, like a d=56 store: if it
        # traps, nothing of its bundle happens and ROLLBK undoes the rest of the window.
        a.testl(J_E2, SAFL_SOLO_LSU)
        a.br_cc(CC_NE, "jsp_spec_d_mark")
        # Commit any prior CMIT=0 ops (SPEC_PC != 0) before this unshadowed r48..r51 write!
        a.addi(R_TMP2, J_P0, OFF_SH_SPEC_PC)
        a.ld32_cms(J_P2, R_TMP2)
        a.cmpi(J_P2, 0)
        a.br_cc(CC_E, "jsp_spec_d_mark")
        a.ld32_cms(R_TMP, J_P0)                # c_cmit = MAX_CYC
        a.cmpi(R_TMP, JIT_SCHED_BASE_CYC)
        a.br_cc(CC_B, "jsp_spec_d_mark")
        # If slots[c_cmit] has SLF_HAS_SPEC_ST (rollback guard), flush cleanly! (A guest access there is fine: when it
        # traps, nothing of its bundle happens and ROLLBK undoes the rest of the window.)
        a.addi(R_TMP2, R_TMP, -JIT_SCHED_BASE_CYC)
        a.shli(R_TMP2, R_TMP2, 5)
        a.addl(R_TMP2, R_TMP2, JIT_SCHED_SLOTS + OFF_SL_FLAGS)
        a.ld32_cms(J_P2, R_TMP2)
        a.testl(J_P2, SLF_HAS_SPEC_ST)
        a.br_cc(CC_NE, "jsp_overflow_flush")
        # Promote slots[c_cmit] to CMIT=1 in place (0 extra bundles!)
        a.andl(J_P2, J_P2, (~SLF_CMIT0) & MASK32)
        a.orl(J_P2, J_P2, SLF_FORCE_CMIT1)
        a.st32_cms(R_TMP2, J_P2)
        a.addi(R_TMP, R_TMP, 1)
        a.addi(R_TMP2, J_P0, OFF_SH_BR_BARRIER)
        a.st32_cms(R_TMP2, R_TMP)
        a.addi(R_TMP2, J_P0, OFF_SH_BARRIER)
        a.st32_cms(R_TMP2, R_TMP)
        a.addi(R_TMP2, J_P0, OFF_SH_SPEC_PC)
        a.st32_cms(R_TMP2, 63)
        a.addi(R_TMP2, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.st32_cms(R_TMP2, 63)
        a.label("jsp_spec_d_mark")
        a.orl(J_E2, J_E2, SAFL_SPEC_ST)        # mark THIS r48..r51 write as CMIT=1 boundary!
        a.label("jsp_spec_d_ok")
    a.cmpi(J_E0, 1)
    a.br_cc(CC_NE, "jsp_sp_chk")
    a.st_state(OFF_JIT_KNOWN_RA, 63, tmp=R_TMP)
    a.label("jsp_sp_chk")
    # Inline SP-cache invalidation (0 extra cycles when OFF_JIT_SP_CNT == 0; J_P2 is free here!)
    a.ld_state(R_TMP, OFF_JIT_SP_CNT)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsp_al_chk")
    a.cmpi(J_E0, 2)                           # sp (r2) overwritten? Clear SP cache!
    a.br_cc(CC_NE, "jsp_sp_inv_loop_init")
    a.st_state(OFF_JIT_SP_CNT, 63, tmp=R_TMP2)
    a.br("jsp_al_chk")
    a.label("jsp_sp_inv_loop_init")
    a.movl(J_P2, JIT_SP_CACHE_BASE + 4)       # &entry[0].host_reg
    a.shli(R_TMP, R_TMP, 3)
    a.add(R_TMP, J_P2, R_TMP)                 # end_ptr
    a.label("jsp_sp_inv_loop")
    a.ld32_cms(R_TMP2, J_P2)
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_NE, "jsp_sp_inv_next")
    a.addi(R_TMP2, 63, 62)                    # mark entry dead!
    a.st32_cms(J_P2, R_TMP2)
    a.label("jsp_sp_inv_next")
    a.addi(J_P2, J_P2, 8)
    a.cmp(J_P2, R_TMP)
    a.br_cc(CC_B, "jsp_sp_inv_loop")
    a.label("jsp_al_chk")
    a.cmpi(J_E0, 32)
    a.br_cc(CC_AE, "jsp_al_hi")
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsp_ra_ok")
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_LO)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_LO, R_TMP, tmp=J_P2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_LO)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_LO, R_TMP, tmp=J_P2)
    a.br("jsp_ra_ok")
    a.label("jsp_al_hi")
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsp_ra_ok")
    a.addi(J_E0, J_E0, -32)
    a.addi(R_TMP2, 63, 1)
    a.sll(R_TMP2, R_TMP2, J_E0)
    a.ld_state(R_TMP, OFF_JIT_ALIGN2_HI)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN2_HI, R_TMP, tmp=J_P2)
    a.ld_state(R_TMP, OFF_JIT_ALIGN4_HI)
    a.andn(R_TMP, R_TMP, R_TMP2)
    a.st_state(OFF_JIT_ALIGN4_HI, R_TMP, tmp=J_P2)
    a.label("jsp_ra_ok")
    # 1. Compute addr_x (R_TMP), addr_y (R_TMP2), addr_d (J_P2), addr_bar (J_E0)
    # All 64 scoreboard slots exist and sb[62]==sb[63]==0 forever -> 100% branchless pipelined burst!
    a.shri(R_TMP, J_E3, 8)
    a.andi(R_TMP, R_TMP, 63)
    a.shladd(R_TMP, R_TMP, J_P1, 2)            # addr_x
    a.andi(R_TMP2, J_E3, 63)
    a.shladd(R_TMP2, R_TMP2, J_P1, 2)          # addr_y
    a.shri(J_P2, J_E3, 16)
    a.andi(J_P2, J_P2, 63)
    a.shladd(J_P2, J_P2, J_P1, 2)              # addr_d
    a.addi(J_E0, J_P0, OFF_SH_BARRIER)         # addr_bar (or OFF_SH_BR_BARRIER for hoistable EA / CMIT=0 ops!)
    if enable_hw_tlb:
        a.addi(J_P1, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(J_P1, J_P1)
        a.cmpi(J_P1, 0)
        a.br_cc(CC_E, "jsp_bar_nospec")
        a.cmpi(J_E1, SKIND_LSU_LD)
        a.br_cc(CC_B, "jsp_bar_spec_alu")
        a.testl(J_E2, SAFL_SOLO_LSU)
        a.br_cc(CC_E, "jsp_bar_nospec")
        a.addl(J_P1, J_P0, OFF_SH_LDP_ON)
        a.ld32_cms(J_P1, J_P1)
        a.cmpi(J_P1, 0)
        a.br_cc(CC_E, "jsp_bar_use_br")
        a.addl(J_E0, J_P0, OFF_SH_LDP_BAR)         # this load may move above the latest guest store
        a.br("jsp_bar_ok")
        a.label("jsp_bar_spec_alu")
        # An EA scratch reg is not guest state, and a trap in CMIT=0 mode always restarts at a guest PC (STUB_ROLLBACK),
        # so its calc may move above earlier guest stores. RAW on the base and WAR on the scratch still bound it.
        a.testi(J_E2, SAFL_HOIST_EA)
        a.br_cc(CC_E, "jsp_bar_use_br")
        a.addl(J_E0, J_P0, OFF_SH_EA_BARRIER)
        a.br("jsp_bar_ok")
        a.label("jsp_bar_nospec")
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_AE, "jsp_bar_ok")
    a.testi(J_E2, SAFL_HOIST_EA)
    a.br_cc(CC_E, "jsp_bar_ok")
    a.label("jsp_bar_use_br")
    a.addi(J_E0, J_P0, OFF_SH_BR_BARRIER)
    a.label("jsp_bar_ok")

    # 5 pipelined loads back-to-back (0 lsu_delay & 0 load_delay NOPs!)
    a.ld32_cms(J_E0, J_E0)                     # e = BARRIER_CYC
    a.ld32_cms(J_P1, J_P0)                     # MAX_CYC (J_P1 is now FREE of SB!)
    a.ld32_cms(J_P2, J_P2)                     # sb[d]
    a.ld32_cms(R_TMP, R_TMP)                   # sb[x]
    a.ld32_cms(R_TMP2, R_TMP2)                 # sb[y]

    # Auto-flush only on rare (<0.1%) window overflow (MAX_CYC >= 120)
    a.cmpi(J_P1, JIT_SCHED_BASE_CYC + JIT_SCHED_SOFT_LIMIT)
    a.br_cc(CC_AE, "jsp_overflow_flush")

    # 2. Compute earliest legal cycle e (J_E0) from sb[d] (J_P2), sb[x] (R_TMP), sb[y] (R_TMP2)
    # Dest d (J_P2): WAW (wr+1), WAR (rd, same-cycle allowed), load-WAW (ld+3)
    a.cmpi(J_P2, 0)
    a.br_cc(CC_E, "jsp_chk_xy")
    a.andl(J_P1, J_P2, 0x3FF)                  # wr[d]
    a.addi(J_P1, J_P1, 1)                      # wr[d] + 1
    a.cmp(J_P1, J_E0)
    a.br_cc(CC_BE, "jsp_d_rd")
    a.mov(J_E0, J_P1)
    a.label("jsp_d_rd")
    a.shri(J_P1, J_P2, 10)
    a.andl(J_P1, J_P1, 0x3FF)                  # rd[d]
    a.cmp(J_P1, J_E0)
    a.br_cc(CC_BE, "jsp_d_ld")
    a.mov(J_E0, J_P1)
    a.label("jsp_d_ld")
    a.shri(J_P1, J_P2, 20)
    a.andl(J_P1, J_P1, 0x3FF)                  # ld[d]
    a.addi(J_P1, J_P1, 3)                      # ld[d] + 3
    a.cmp(J_P1, J_E0)
    a.br_cc(CC_BE, "jsp_chk_xy")
    a.mov(J_E0, J_P1)

    # Now J_P2 is FREE; R_TMP=sb[x], R_TMP2=sb[y]!
    a.label("jsp_chk_xy")
    a.addi(J_P1, 63, 1)                        # raw_lat = 1 (3 for LSU)
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_B, "jsp_chk_x")                 # fast path: ALU kinds (0,1,2) skip LSU checks in 1 branch!
    a.cmpi(J_E1, SKIND_BRU)
    a.br_cc(CC_E, "jsp_chk_x")
    a.addi(J_P1, 63, 3)
    if enable_hw_tlb:
        # In CMIT=0 speculative mode, HW-TLB loads only need to stay after earlier STORES
        # (OFF_SH_LAST_ST + 1), allowing independent loads to reorder/hoist above slower loads!
        a.cmpi(J_E1, SKIND_LSU_LD)
        a.br_cc(CC_NE, "jsp_lsu_ord_all")
        a.testl(J_E2, SAFL_SOLO_LSU)
        a.br_cc(CC_E, "jsp_lsu_ord_all")
        a.addi(J_P2, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(J_P2, J_P2)
        a.cmpi(J_P2, 0)
        a.br_cc(CC_E, "jsp_lsu_ord_all")
        a.addl(J_P2, J_P0, OFF_SH_LDP_ON)
        a.ld32_cms(J_P2, J_P2)
        a.cmpi(J_P2, 0)
        a.br_cc(CC_NE, "jsp_lsu_ord_ok")
        a.addi(J_P2, J_P0, OFF_SH_LAST_ST)
        a.ld32_cms(J_P2, J_P2)
        a.cmpi(J_P2, 0)
        a.br_cc(CC_E, "jsp_lsu_ord_ok")
        a.addi(J_P2, J_P2, 1)
        a.cmp(J_P2, J_E0)
        a.br_cc(CC_BE, "jsp_lsu_ord_ok")
        a.mov(J_E0, J_P2)
        a.br("jsp_lsu_ord_ok")
        a.label("jsp_lsu_ord_all")
    a.addi(J_P2, J_P0, OFF_SH_LAST_LSU)
    a.ld32_cms(J_P2, J_P2)
    a.addi(J_P2, J_P2, 1)
    a.cmp(J_P2, J_E0)
    a.br_cc(CC_BE, "jsp_lsu_ord_ok")
    a.mov(J_E0, J_P2)
    a.label("jsp_lsu_ord_ok")
    a.testi(J_E2, SAFL_IS_LD_CMS)
    a.br_cc(CC_E, "jsp_chk_x")
    a.addi(J_P2, J_P0, OFF_SH_ST_CMS)
    a.ld32_cms(J_P2, J_P2)
    a.addi(J_P2, J_P2, 3)
    a.cmp(J_P2, J_E0)
    a.br_cc(CC_BE, "jsp_chk_x")
    a.mov(J_E0, J_P2)

    # Source x (R_TMP): RAW (wr + raw_lat), load_delay (ld + 3)
    a.label("jsp_chk_x")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsp_chk_y")
    a.andl(J_P2, R_TMP, 0x3FF)
    a.add(J_P2, J_P2, J_P1)
    a.cmp(J_P2, J_E0)
    a.br_cc(CC_BE, "jsp_x_ld")
    a.mov(J_E0, J_P2)
    a.label("jsp_x_ld")
    a.shri(J_P2, R_TMP, 20)
    a.andl(J_P2, J_P2, 0x3FF)
    a.addi(J_P2, J_P2, 3)
    a.cmp(J_P2, J_E0)
    a.br_cc(CC_BE, "jsp_chk_y")
    a.mov(J_E0, J_P2)

    # Source y (R_TMP2): RAW (wr + raw_lat), load_delay (ld + 3)
    a.label("jsp_chk_y")
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jsp_chk_flags")
    a.andl(J_P2, R_TMP2, 0x3FF)
    a.add(J_P2, J_P2, J_P1)
    a.cmp(J_P2, J_E0)
    a.br_cc(CC_BE, "jsp_y_ld")
    a.mov(J_E0, J_P2)
    a.label("jsp_y_ld")
    a.shri(J_P2, R_TMP2, 20)
    a.andl(J_P2, J_P2, 0x3FF)
    a.addi(J_P2, J_P2, 3)
    a.cmp(J_P2, J_E0)
    a.br_cc(CC_BE, "jsp_chk_flags")
    a.mov(J_E0, J_P2)

    # Flags & branch hazards (combined fast skip for normal non-flag non-branch atoms!)
    a.label("jsp_chk_flags")
    a.testl(J_E2, SAFL_SOLO_LSU)
    a.br_cc(CC_E, "jsp_chk_fl_norm")
    # Rule 14 (real TM5800 silicon): never issue a trapping HW-TLB LSU (ld*_guest_va / st*_guest_va)
    # while vec1-scratch R_M0 (r52) is still in the load_delay=2 pipeline (sb[R_M0].ld + 3)!
    # Fixes AMOSWAP (ld32 R_M0 -> st32 same VA) and LR.W (rd==0/rs1 -> R_M0) -> subsequent store.
    a.movl(R_TMP2, JIT_SCHED_SB + R_M0 * 4)
    a.ld32_cms(R_TMP2, R_TMP2)
    a.shri(R_TMP2, R_TMP2, 20)
    a.andl(R_TMP2, R_TMP2, 0x3FF)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jsp_solo_r14_ok")
    a.addi(R_TMP2, R_TMP2, 3)
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jsp_solo_r14_ok")
    a.mov(J_E0, R_TMP2)
    a.label("jsp_solo_r14_ok")
    if enable_hw_tlb:
        # In CMIT=0 speculative mode:
        #   - HW-TLB LOADS (x=48) hoist freely with NO MAX_CYC clamp (ROLLBK restores r0..r47!).
        #   - HW-TLB STORES (d=56) are the closing CMIT=1 commit point of the current sub-window:
        #     clamp e >= MAX_CYC ONLY (ZERO drain_mode=4 flush! Scoreboard tracks load_delay=2 seamlessly!).
        a.addi(R_TMP2, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP2, R_TMP2)
        a.cmpi(R_TMP2, 0)
        a.br_cc(CC_E, "jsp_solo_nospec")
        # Rule 15 (real TM5800 silicon): the HW-TLB handlers clobber unshadowed r52..r60, so a trapping LSU
        # must never land inside (or in the closing bundle of) a live range of one of them: e > SCR_CYC!
        a.addl(R_TMP2, J_P0, OFF_SH_SCR_CYC)
        a.ld32_cms(R_TMP2, R_TMP2)
        a.cmp(R_TMP2, J_E0)
        a.br_cc(CC_B, "jsp_solo_scr_ok")
        a.addi(J_E0, R_TMP2, 1)
        a.label("jsp_solo_scr_ok")
        a.cmpi(J_E1, SKIND_LSU_LD)
        a.br_cc(CC_NE, "jsp_solo_close")
        a.testl(J_E2, SAFL_SPEC_ST)
        a.br_cc(CC_E, "jsp_search")
        a.label("jsp_solo_close")
        # A gated store only has to follow the earlier guest accesses (LAST_LSU + 1 above).
        a.cmpi(J_E1, SKIND_LSU_ST)
        a.br_cc(CC_NE, "jsp_solo_clamp")
        a.addl(R_TMP, J_P0, OFF_SH_ST_OPEN)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "jsp_search")
        a.label("jsp_solo_clamp")
        # Closing CMIT=1 store (SKIND_LSU_ST, d=56) or load into r48..r51 for current CMIT=0 sub-window:
        a.ld32_cms(R_TMP, J_P0)                # MAX_CYC
        a.cmp(R_TMP, J_E0)
        a.br_cc(CC_BE, "jsp_search")
        a.mov(J_E0, R_TMP)
        a.br("jsp_search")
        a.label("jsp_solo_nospec")
    # Non-speculative HW-TLB LSU: never hoist before already-scheduled ops (precise exceptions!).
    # Exception: when a non-trapping scheduled MUL is in flight (OFF_SH_MMX_RB_PC != 0),
    # an independent HW-TLB LOAD may hoist above MUL's LDR.local down to OFF_SH_COMMIT_CYC,
    # and jcg_load rewrites its stub to STUB_INTERP(OFF_SH_MMX_RB_PC) for 100% precise traps!
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_NE, "jsp_solo_use_max")
    a.addi(R_TMP2, J_P0, OFF_SH_MMX_RB_PC)
    a.ld32_cms(R_TMP2, R_TMP2)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jsp_solo_use_max")
    a.addi(R_TMP, J_P0, OFF_SH_COMMIT_CYC)
    a.ld32_cms(R_TMP, R_TMP)                   # COMMIT_CYC (allows hoisting before MUL's c_ldr!)
    a.br("jsp_solo_cmp")
    a.label("jsp_solo_use_max")
    a.ld32_cms(R_TMP, J_P0)                    # MAX_CYC
    a.label("jsp_solo_cmp")
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jsp_search")
    a.mov(J_E0, R_TMP)
    a.br("jsp_search")
    a.label("jsp_chk_fl_norm")
    if enable_hw_tlb:
        # Rule 15 (other half): a write of r52..r60 never hoists above an already scheduled LSU.
        a.shri(R_TMP, J_E3, 16)
        a.andi(R_TMP, R_TMP, 63)
        a.addi(R_TMP, R_TMP, -52)
        a.cmpi(R_TMP, 8)
        a.br_cc(CC_A, "jsp_scr_wr_ok")
        a.addi(R_TMP, J_P0, OFF_SH_LAST_LSU)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmp(R_TMP, J_E0)
        a.br_cc(CC_BE, "jsp_scr_wr_ok")
        a.mov(J_E0, R_TMP)
        a.label("jsp_scr_wr_ok")
    a.testi(J_E2, SAFL_READS_FLAGS | SAFL_WRITES_FLAGS)
    a.br_cc(CC_NE, "jsp_do_flags")
    a.cmpi(J_E1, SKIND_BRU)
    a.br_cc(CC_NE, "jsp_search")
    a.br("jsp_do_bru")

    a.label("jsp_do_flags")
    a.addi(R_TMP, J_P0, OFF_SH_FLAGS_WR)
    a.ld32_cms(R_TMP, R_TMP)
    a.addi(R_TMP, R_TMP, 1)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jsp_fl_wr_ok")
    a.mov(J_E0, R_TMP)
    a.label("jsp_fl_wr_ok")
    a.testi(J_E2, SAFL_WRITES_FLAGS)
    a.br_cc(CC_E, "jsp_chk_bru")
    a.addi(R_TMP, J_P0, OFF_SH_FLAGS_RD)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jsp_chk_bru")
    a.mov(J_E0, R_TMP)

    a.label("jsp_chk_bru")
    a.cmpi(J_E1, SKIND_BRU)
    a.br_cc(CC_NE, "jsp_search")
    a.label("jsp_do_bru")
    if enable_hw_tlb:
        # CMIT=0 speculative rollback guard (e.g. alignment check -> STUB_ROLLBACK): no MAX_CYC/drain clamp!
        a.testl(J_E2, SAFL_SPEC_GUARD)
        a.br_cc(CC_NE, "jsp_search")
    a.ld32_cms(R_TMP, J_P0)                    # MAX_CYC
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jsp_bru_max_ok")
    a.mov(J_E0, R_TMP)
    a.label("jsp_bru_max_ok")
    a.testi(J_E2, SAFL_IS_BLOCK_EXIT)
    a.br_cc(CC_E, "jsp_search")
    a.addi(R_TMP, J_P0, OFF_SH_MAX_LD_CYC)
    a.ld32_cms(R_TMP, R_TMP)
    a.addi(R_TMP, R_TMP, 2)                    # target bundle 0 is >= MAX_LD_CYC + 3!
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jsp_search")
    a.mov(J_E0, R_TMP)

    # 3. Search slots starting at c = J_E0 (inlined ensure_slot; J_P2=slot_ptr, J_P1=fl!)
    a.label("jsp_search")
    a.addi(R_TMP, J_E0, -JIT_SCHED_BASE_CYC)   # slot_idx = c - 16
    a.addi(R_TMP2, J_P0, OFF_SH_INIT_HI)
    a.ld32_cms(J_P1, R_TMP2)                   # init_hi
    a.shli(J_P2, R_TMP, 5)
    a.addl(J_P2, J_P2, JIT_SCHED_SLOTS)        # slot_ptr (in load_delay shadow of init_hi!)
    a.cmp(R_TMP, J_P1)
    a.br_cc(CC_B, "jsp_slot_inited")
    # Initialize slots [init_hi .. slot_idx] inline (pipelined!)
    a.label("jsp_init_loop")
    a.shli(J_P2, J_P1, 5)
    a.addl(J_P2, J_P2, JIT_SCHED_SLOTS)        # +0x00
    a.addi(R_TMP2, J_P2, 4)                    # +0x04
    a.movl(R_TMP, TM5_NOP)
    a.st32_cms(J_P2, R_TMP)                    # alu0 = TM5_NOP
    a.st32_cms(R_TMP2, R_TMP)                  # alu1 = TM5_NOP
    a.addi(J_P2, J_P2, 8)                      # +0x08
    a.addi(R_TMP2, R_TMP2, 16)                 # +0x14
    a.movl(R_TMP, _TM5_LSU_NOP)
    a.st32_cms(J_P2, R_TMP)                    # lsu = LSU_NOP
    a.st32_cms(R_TMP2, 63)                     # flags = 0
    a.addi(J_P1, J_P1, 1)
    a.addi(R_TMP, J_E0, -JIT_SCHED_BASE_CYC)
    a.cmp(R_TMP, J_P1)
    a.br_cc(CC_AE, "jsp_init_loop")
    a.addi(R_TMP2, J_P0, OFF_SH_INIT_HI)
    a.st32_cms(R_TMP2, J_P1)
    a.addi(J_P2, J_P2, -8)                     # slot_ptr of last initialized slot (== slot_idx!)
    a.mov(J_P1, 63)                            # fl = 0 (skip ld32_cms & collision checks!)
    a.br("jsp_s_pok")

    a.label("jsp_slot_inited")
    a.addi(R_TMP, J_P2, OFF_SL_FLAGS)
    a.ld32_cms(J_P1, R_TMP)                    # fl
    # Non-speculative HW-TLB LSU starts in a fresh empty slot; in CMIT=0 speculative mode it
    # may co-bundle into compact 64-bit form=1 `{ ALU1 | LSU }` (migrating flex ALU0 -> ALU1),
    # EXCEPT never into a slot already marked SLF_FORCE_CMIT1 (e.g. an earlier unshadowed r48..r51 write)!
    a.testl(J_E2, SAFL_SOLO_LSU)
    a.br_cc(CC_E, "jsp_solo_ok")
    if enable_hw_tlb:
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_solo_need_empty")
        a.testl(J_P1, SLF_FORCE_CMIT1)
        a.br_cc(CC_NE, "jsp_next_slot")
        a.br("jsp_solo_ok")
        a.label("jsp_solo_need_empty")
    a.testi(J_P1, 0x0F)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.label("jsp_solo_ok")
    if enable_hw_tlb:
        # Never co-bundle an unshadowed r48..r51 write (SAFL_SPEC_ST) with a trapping LSU!
        a.testl(J_E2, SAFL_SPEC_ST)
        a.br_cc(CC_E, "jsp_spec_st_ok")
        a.testi(J_P1, SLF_HAS_LSU)
        a.br_cc(CC_NE, "jsp_next_slot")
        a.label("jsp_spec_st_ok")
    # Flag-write & patch-br collision check (only needed on non-empty existing slots!)
    a.testi(J_E2, SAFL_WRITES_FLAGS | SAFL_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsp_s_pok")
    a.testi(J_E2, SAFL_WRITES_FLAGS)
    a.br_cc(CC_E, "jsp_s_fok")
    a.testi(J_P1, SLF_WRITES_FLAGS)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.label("jsp_s_fok")
    a.testi(J_E2, SAFL_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsp_s_pok")
    a.testl(J_P1, SLF_HAS_PATCH_BR)
    a.br_cc(CC_NE, "jsp_next_slot")

    a.label("jsp_s_pok")
    # Dispatch on kind (J_E1); J_W0=atom, J_W1=lit_or_paired ALREADY in registers!
    a.cmpi(J_E1, SKIND_ALU_FLEX)
    a.br_cc(CC_NE, "jsp_not_flex")
    # ALU0-only ops (e.g. EXT8 0x0C8 zext8/sext8) MUST stay in ALU0 and never migrate to ALU1!
    # Keep SLF_SOLO_LSU slots compact 64-bit form=1 `(alu1, lsu)`: empirical VAIO measurement showed
    # widening trapping LSU slots to 128-bit form=0 costs 16B-alignment NOPs & 2x I-cache footprint (-3% on int loops).
    a.testi(J_E2, SAFL_ALU0_ONLY)
    a.br_cc(CC_E, "jsp_flex_norm")
    a.testl(J_P1, SLF_SOLO_LSU)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.testi(J_P1, SLF_HAS_ALU0)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.st32_cms(J_P2, J_W0)                     # +0x00 alu0 (fixed, no SLF_ALU0_IS_FLEX!)
    a.ori(J_P1, J_P1, SLF_HAS_ALU0)
    a.br("jsp_placed")
    a.label("jsp_flex_norm")
    # If slot has SLF_SOLO_LSU, prefer compact 64-bit form=1 `(alu1, lsu)` (avoids 16B alignment NOPs & I-cache bloat)
    a.testl(J_P1, SLF_SOLO_LSU)
    a.br_cc(CC_NE, "jsp_flex_try1")
    # If slot already has an LSU (and ALU1 is free), prefer ALU1 so (alu1, lsu) stays compact 64-bit form=1!
    a.testi(J_P1, SLF_HAS_LSU)
    a.br_cc(CC_E, "jsp_flex_try0")
    a.testi(J_P1, SLF_HAS_ALU1)
    a.br_cc(CC_NE, "jsp_flex_try0")
    a.addi(R_TMP, J_P2, OFF_SL_ALU1)
    a.st32_cms(R_TMP, J_W0)                    # +0x04 alu1
    a.ori(J_P1, J_P1, SLF_HAS_ALU1)
    a.br("jsp_placed")
    a.label("jsp_flex_try0")
    a.testi(J_P1, SLF_HAS_ALU0)
    a.br_cc(CC_NE, "jsp_flex_try1")
    a.st32_cms(J_P2, J_W0)                     # +0x00 alu0
    a.ori(J_P1, J_P1, SLF_HAS_ALU0 | SLF_ALU0_IS_FLEX)
    a.br("jsp_placed")
    a.label("jsp_flex_try1")
    a.testi(J_P1, SLF_HAS_ALU1)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.addi(R_TMP, J_P2, OFF_SL_ALU1)
    a.st32_cms(R_TMP, J_W0)                    # +0x04 alu1
    a.ori(J_P1, J_P1, SLF_HAS_ALU1)
    a.br("jsp_placed")

    a.label("jsp_not_flex")
    a.cmpi(J_E1, SKIND_ALU0_LIT)
    a.br_cc(CC_NE, "jsp_not_lit")
    a.testl(J_P1, SLF_SOLO_LSU | SLF_NO_128)
    a.br_cc(CC_NE, "jsp_next_slot")            # keep SOLO_LSU compact 64-bit form=1; never 128-bit on IMUL!
    a.testi(J_P1, SLF_HAS_BRU)
    a.br_cc(CC_NE, "jsp_next_slot")            # BRU and LIT mutually exclusive in w0!
    a.testi(J_P1, SLF_HAS_ALU0)
    a.br_cc(CC_NE, "jsp_lit_swap")
    a.st32_cms(J_P2, J_W0)                     # +0x00 alu0
    a.addi(R_TMP, J_P2, OFF_SL_LIT)
    a.st32_cms(R_TMP, J_W1)                    # +0x10 lit
    a.ori(J_P1, J_P1, SLF_HAS_ALU0 | SLF_HAS_LIT)
    a.br("jsp_placed")
    a.label("jsp_lit_swap")
    # If existing ALU0 is flex and ALU1 is free: migrate ALU0 -> ALU1!
    a.testi(J_P1, SLF_ALU0_IS_FLEX)
    a.br_cc(CC_E, "jsp_next_slot")
    a.testi(J_P1, SLF_HAS_ALU1)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.ld32_cms(R_TMP2, J_P2)                   # old flex alu0
    a.addi(R_TMP, J_P2, OFF_SL_ALU1)
    a.st32_cms(R_TMP, R_TMP2)                  # move to alu1
    a.st32_cms(J_P2, J_W0)                     # store lit alu0
    a.addi(R_TMP, J_P2, OFF_SL_LIT)
    a.st32_cms(R_TMP, J_W1)                    # store lit32
    a.andl(J_P1, J_P1, (~SLF_ALU0_IS_FLEX) & MASK32)
    a.ori(J_P1, J_P1, SLF_HAS_ALU1 | SLF_HAS_LIT)
    a.br("jsp_placed")

    a.label("jsp_not_lit")
    a.cmpi(J_E1, SKIND_ALU1_ONLY)
    a.br_cc(CC_NE, "jsp_not_alu1")
    a.testi(J_P1, SLF_HAS_ALU1)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.addi(R_TMP, J_P2, OFF_SL_ALU1)
    a.st32_cms(R_TMP, J_W0)                    # +0x04 alu1
    a.ori(J_P1, J_P1, SLF_HAS_ALU1)
    a.br("jsp_placed")

    a.label("jsp_not_alu1")
    a.cmpi(J_E1, SKIND_BRU)
    a.br_cc(CC_E, "jsp_is_bru")
    # KIND_LSU_LD (3) or KIND_LSU_ST (4)
    a.testl(J_P1, SLF_HAS_LSU | SLF_NO_128)
    a.br_cc(CC_NE, "jsp_next_slot")
    if enable_hw_tlb:
        # Keep SAFL_SOLO_LSU slots strictly compact 64-bit form=1 `{ ALU1 | LSU }`:
        # reject BRU/LIT slots, and migrate a flex ALU0 -> ALU1 if ALU1 is free!
        a.testl(J_E2, SAFL_SOLO_LSU)
        a.br_cc(CC_E, "jsp_lsu_put")
        a.testi(J_P1, SLF_HAS_BRU | SLF_HAS_LIT)
        a.br_cc(CC_NE, "jsp_next_slot")
        a.testi(J_P1, SLF_HAS_ALU0)
        a.br_cc(CC_E, "jsp_lsu_put")
        a.testi(J_P1, SLF_ALU0_IS_FLEX)
        a.br_cc(CC_E, "jsp_next_slot")
        a.testi(J_P1, SLF_HAS_ALU1)
        a.br_cc(CC_NE, "jsp_next_slot")
        a.ld32_cms(R_TMP2, J_P2)               # old flex alu0
        a.addi(R_TMP, J_P2, OFF_SL_ALU1)
        a.st32_cms(R_TMP, R_TMP2)              # migrate to alu1
        a.movl(R_TMP2, TM5_NOP)
        a.st32_cms(J_P2, R_TMP2)               # clear alu0 = NOP
        a.andl(J_P1, J_P1, (~(SLF_HAS_ALU0 | SLF_ALU0_IS_FLEX)) & MASK32)
        a.ori(J_P1, J_P1, SLF_HAS_ALU1)
        a.label("jsp_lsu_put")
        a.cmpi(J_E1, SKIND_LSU_ST)
        a.br_cc(CC_NE, "jsp_ldp_chk")
        a.addl(R_TMP, J_P0, OFF_SH_ST_OPEN)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_ldp_no")
        a.addl(J_W0, J_W0, (0x100 << 20) - (56 << 14))   # st d=56 -> STAM, checking no alias slot yet
        a.br("jsp_ldp_no")
        a.label("jsp_ldp_chk")
        # A load that lands above an earlier guest store becomes `LDP slot`, and jcg_load adds the slot to the masks of
        # the stores it passed: they trap (cause 11) if they hit the loaded bytes. The hardware does not record an LDP in the first molecule after a commit (OFF_SH_LDP_BAR
        # leaves one), so the slot before it has to stay CMIT=0 even if it is empty.
        a.addl(R_TMP, J_P0, OFF_SH_LDP_ON)
        a.ld32_cms(R_TMP2, R_TMP)
        a.cmpi(R_TMP2, 0)
        a.br_cc(CC_E, "jsp_ldp_no")
        a.addi(R_TMP2, J_P0, OFF_SH_LAST_ST)
        a.ld32_cms(R_TMP2, R_TMP2)
        a.cmp(J_E0, R_TMP2)
        a.br_cc(CC_AE, "jsp_ldp_no")
        a.addi(R_TMP2, 63, 2)
        a.st32_cms(R_TMP, R_TMP2)                  # LDP_ON = 2: moved
        a.addi(R_TMP, R_TMP, OFF_SH_LDP_N - OFF_SH_LDP_ON)
        a.ld32_cms(R_TMP2, R_TMP)
        a.addl(J_W0, J_W0, ((0x100 - 0x040) << 20) - (48 << 8))   # ld x=48 -> LDP slot 0
        a.shli(J_W1, R_TMP2, 23)
        a.add(J_W0, J_W0, J_W1)                    # op += 8 * slot
        a.addi(R_TMP2, R_TMP2, 1)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_P2, OFF_SL_FLAGS - 32)
        a.ld32_cms(R_TMP2, R_TMP)
        a.orl(R_TMP2, R_TMP2, SLF_CMIT0)
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jsp_ldp_no")
    a.addi(R_TMP, J_P2, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)                    # +0x08 lsu
    a.ori(J_P1, J_P1, SLF_HAS_LSU)
    a.br("jsp_placed")

    a.label("jsp_is_bru")
    a.testl(J_P1, SLF_SOLO_LSU | SLF_NO_128)
    a.br_cc(CC_NE, "jsp_next_slot")            # never co-bundle a branch with trapping HW-TLB LSU or IMUL!
    a.testi(J_P1, SLF_HAS_BRU | SLF_HAS_LIT)
    a.br_cc(CC_NE, "jsp_next_slot")
    a.testi(J_E2, SAFL_HAS_PAIRED_ALU)
    a.br_cc(CC_E, "jsp_bru_only")
    a.andi(R_TMP, J_P1, SLF_HAS_ALU0 | SLF_HAS_ALU1)
    a.cmpi(R_TMP, SLF_HAS_ALU0 | SLF_HAS_ALU1)
    a.br_cc(CC_E, "jsp_next_slot")
    a.testi(J_P1, SLF_HAS_ALU0)
    a.br_cc(CC_NE, "jsp_bru_pair1")
    a.st32_cms(J_P2, J_W1)                     # +0x00 alu0 = paired ALU
    a.ori(J_P1, J_P1, SLF_HAS_ALU0 | SLF_ALU0_IS_FLEX)
    a.br("jsp_bru_only")
    a.label("jsp_bru_pair1")
    a.addi(R_TMP, J_P2, OFF_SL_ALU1)
    a.st32_cms(R_TMP, J_W1)                    # +0x04 alu1 = paired ALU
    a.ori(J_P1, J_P1, SLF_HAS_ALU1)
    a.label("jsp_bru_only")
    a.addi(R_TMP, J_P2, OFF_SL_BRU)
    a.st32_cms(R_TMP, J_W0)                    # +0x0C bru
    a.ori(J_P1, J_P1, SLF_HAS_BRU)
    a.br("jsp_placed")

    a.label("jsp_next_slot")
    a.addi(J_E0, J_E0, 1)
    a.br("jsp_search")

    # 4. Commit slot flags & optional patch_ptr (combined fast skip for non-flag non-patch!)
    a.label("jsp_placed")
    a.testl(J_E2, SAFL_SOLO_LSU)
    a.br_cc(CC_E, "jsp_p_nosolo")
    a.orl(J_P1, J_P1, SLF_SOLO_LSU)
    if enable_hw_tlb:
        a.br("jsp_p_scr_done")
    a.label("jsp_p_nosolo")
    if enable_hw_tlb:
        # SCR_CYC = max(SCR_CYC, c) when d, x or y is r52..r60 (SWAR pre-filter: any 6-bit field in 48..61?)
        a.shli(R_TMP, J_E3, 1)
        a.and_(R_TMP, R_TMP, J_E3)             # bit5 = b5&b4, bit3 = b3&b2 of each field
        a.shli(R_TMP2, R_TMP, 2)
        a.andn(R_TMP2, R_TMP, R_TMP2)          # drop 60..63 candidates ...
        a.andl(R_TMP2, R_TMP2, 0x202020)
        a.cmpi(R_TMP2, 0)
        a.br_cc(CC_NE, "jsp_p_scr_exact")
        a.shli(R_TMP2, J_E3, 4)                # ... but keep 60/61 (b1 == 0)
        a.andn(R_TMP, R_TMP, R_TMP2)
        a.andl(R_TMP, R_TMP, 0x202020)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_p_scr_done")
        a.label("jsp_p_scr_exact")
        for sh in (16, 8, 0):
            a.shri(R_TMP, J_E3, sh)
            a.andi(R_TMP, R_TMP, 63)
            a.addi(R_TMP, R_TMP, -52)
            a.cmpi(R_TMP, 8)
            a.br_cc(CC_BE, "jsp_p_scr_mark")
        a.br("jsp_p_scr_done")
        a.label("jsp_p_scr_mark")
        a.addl(R_TMP2, J_P0, OFF_SH_SCR_CYC)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_BE, "jsp_p_scr_done")
        a.st32_cms(R_TMP2, J_E0)
        a.label("jsp_p_scr_done")
    if enable_hw_tlb:
        # Tag per-slot CMIT=0 vs CMIT=1 sub-window boundary (ZERO flush needed on br / sw / t3..t6!):
        #   - SAFL_SPEC_GUARD: SLF_HAS_SPEC_ST | SLF_CMIT0 (NEVER CMIT=1!)
        #   - SAFL_SPEC_ST (unshadowed r48..r51 write), non-guard SKIND_BRU, or SKIND_LSU_ST (d=56):
        #     clear SLF_CMIT0 and set SLF_FORCE_CMIT1 (commits current sub-window IN PLACE!)
        #   - All other ops when SPEC_OK==1: set SLF_CMIT0 (unless slot already has SLF_FORCE_CMIT1!)
        a.testl(J_E2, SAFL_SPEC_GUARD)
        a.br_cc(CC_E, "jsp_p_chk_c1")
        a.orl(J_P1, J_P1, SLF_HAS_SPEC_ST | SLF_CMIT0)
        a.br("jsp_p_cmit_done")
        a.label("jsp_p_chk_c1")
        a.testl(J_E2, SAFL_SPEC_ST)
        a.br_cc(CC_NE, "jsp_p_force_c1")
        a.cmpi(J_E1, SKIND_BRU)
        a.br_cc(CC_E, "jsp_p_force_c1")
        a.cmpi(J_E1, SKIND_LSU_ST)
        a.br_cc(CC_NE, "jsp_p_try_c0")
        a.addl(R_TMP, J_P0, OFF_SH_ST_OPEN)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_p_force_c1")
        a.label("jsp_p_try_c0")
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_p_cmit_done")
        a.testl(J_P1, SLF_FORCE_CMIT1)
        a.br_cc(CC_NE, "jsp_p_cmit_done")
        a.orl(J_P1, J_P1, SLF_CMIT0)
        # Latch OFF_SH_SPEC_PC = J_PC ONLY when an atom actually enters CMIT=0 (never when an ALU
        # co-bundles into a closing CMIT=1 store slot `{ addi ptr, 4 | st_d56 [ptr] }`!), and
        # immediately advance BR_BARRIER >= CLOSE + 1 so no later op hoists back into the CMIT=1 store!
        a.addi(R_TMP2, J_P0, OFF_SH_SPEC_PC)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "jsp_p_cmit_done")
        a.st32_cms(R_TMP2, J_PC)
        a.addl(R_TMP, J_P0, OFF_SH_CLOSE)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_p_cmit_done")
        a.addi(R_TMP, R_TMP, 1)
        a.addi(R_TMP2, J_P0, OFF_SH_BR_BARRIER)
        a.ld32_cms(J_W0, R_TMP2)
        a.cmp(R_TMP, J_W0)
        a.br_cc(CC_BE, "jsp_p_cmit_done")
        a.st32_cms(R_TMP2, R_TMP)
        a.br("jsp_p_cmit_done")
        a.label("jsp_p_force_c1")
        a.andl(J_P1, J_P1, (~SLF_CMIT0) & MASK32)
        a.orl(J_P1, J_P1, SLF_FORCE_CMIT1)
        a.label("jsp_p_cmit_done")
    a.testi(J_E2, SAFL_WRITES_FLAGS | SAFL_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsp_pp_ok")
    a.testi(J_E2, SAFL_WRITES_FLAGS)
    a.br_cc(CC_E, "jsp_pf_ok")
    a.ori(J_P1, J_P1, SLF_WRITES_FLAGS)
    a.label("jsp_pf_ok")
    a.testi(J_E2, SAFL_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsp_pp_ok")
    a.orl(J_P1, J_P1, SLF_HAS_PATCH_BR)
    a.movl(R_TMP, JIT_SCHED_ARG + OFF_SA_PATCH)
    a.ld32_cms(J_W0, R_TMP)
    a.addi(R_TMP, J_P2, OFF_SL_PATCH)
    a.st32_cms(R_TMP, J_W0)

    a.label("jsp_pp_ok")
    a.addi(R_TMP, J_P2, OFF_SL_FLAGS)
    a.st32_cms(R_TMP, J_P1)

    # 5. Update header & scoreboard (ALL loads first, then ALL stores -> ZERO Rule 9 stalls!)
    # Compute addr_x (J_W0), addr_y (J_W1), addr_d (J_P2) while hiding Rule 9 after slot.flags store!
    a.movl(J_P1, JIT_SCHED_SB)
    a.shri(J_W0, J_E3, 8)
    a.andi(J_W0, J_W0, 63)
    a.shladd(J_W0, J_W0, J_P1, 2)              # J_W0 = addr_x
    a.andi(J_W1, J_E3, 63)
    a.shladd(J_W1, J_W1, J_P1, 2)              # J_W1 = addr_y
    a.shri(J_P2, J_E3, 16)
    a.andi(J_P2, J_P2, 63)
    a.shladd(J_P2, J_P2, J_P1, 2)              # J_P2 = addr_d
    a.addi(R_TMP, J_P0, OFF_SH_MAX_WR_CYC)

    # Load MAX_CYC & MAX_WR_CYC (plus MAX_LD_CYC / FLAGS_RD ONLY if kind >= SKIND_LSU_LD!)
    a.ld32_cms(R_TMP2, J_P0)                   # MAX_CYC
    a.ld32_cms(J_P1, R_TMP)                    # MAX_WR_CYC
    # Alias check (d == x or d == y) runs in load_delay shadow of MAX_CYC & MAX_WR_CYC!
    a.cmp(J_P2, J_W0)
    a.br_cc(CC_NE, "jsp_u_chk_dy")
    a.orl(J_E2, J_E2, 0x1000)                  # bit 12: d aliases x or y
    a.br("jsp_u_alias_ok")
    a.label("jsp_u_chk_dy")
    a.cmp(J_P2, J_W1)
    a.br_cc(CC_NE, "jsp_u_alias_ok")
    a.orl(J_E2, J_E2, 0x1000)
    a.label("jsp_u_alias_ok")
    a.cmp(J_E0, R_TMP2)
    a.br_cc(CC_BE, "jsp_u_mc_ok")
    a.orl(J_E2, J_E2, 0x100)                   # bit 8: store MAX_CYC
    a.label("jsp_u_mc_ok")
    a.cmp(J_E0, J_P1)
    a.br_cc(CC_BE, "jsp_u_mw_ok")
    a.orl(J_E2, J_E2, 0x200)                   # bit 9: store MAX_WR_CYC (if d < 62)
    a.label("jsp_u_mw_ok")
    # Fast skip: ALU kinds (0, 1, 2) NEVER load or read flags!
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_B, "jsp_u_sbload")
    a.br_cc(CC_NE, "jsp_u_ml_ok")
    a.addi(R_TMP, J_P0, OFF_SH_MAX_LD_CYC)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(J_E0, R_TMP)
    a.br_cc(CC_BE, "jsp_u_sbload")
    a.orl(J_E2, J_E2, 0x400)                   # bit 10: store MAX_LD_CYC
    a.br("jsp_u_sbload")
    a.label("jsp_u_ml_ok")
    a.testi(J_E2, SAFL_READS_FLAGS)
    a.br_cc(CC_E, "jsp_u_sbload")
    a.addi(R_TMP, J_P0, OFF_SH_FLAGS_RD)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(J_E0, R_TMP)
    a.br_cc(CC_BE, "jsp_u_sbload")
    a.orl(J_E2, J_E2, 0x800)                   # bit 11: store FLAGS_RD

    # Pipelined 3-load burst for sb[x], sb[y], sb[d] (ZERO stores yet -> ZERO Rule 9 stalls!)
    # J_E3 is now FREE as scratch!
    a.label("jsp_u_sbload")
    a.ld32_cms(R_TMP, J_W0)                    # sb[x]
    a.ld32_cms(R_TMP2, J_W1)                   # sb[y]
    a.ld32_cms(J_P1, J_P2)                     # sb[d]

    # Store sb[x] if x < 62 and c > old_rd(sb[x])
    a.cmpl(J_W0, JIT_SCHED_SB + 248)
    a.br_cc(CC_AE, "jsp_st_y")
    a.shri(J_E3, R_TMP, 10)
    a.andl(J_E3, J_E3, 0x3FF)
    a.cmp(J_E0, J_E3)
    a.br_cc(CC_BE, "jsp_st_y")
    a.andl(R_TMP, R_TMP, 0xFFF003FF)
    a.shli(J_E3, J_E0, 10)
    a.or_(R_TMP, R_TMP, J_E3)
    a.st32_cms(J_W0, R_TMP)

    # Store sb[y] if y < 62 and c > old_rd(sb[y])
    a.label("jsp_st_y")
    a.cmpl(J_W1, JIT_SCHED_SB + 248)
    a.br_cc(CC_AE, "jsp_st_d")
    a.shri(J_E3, R_TMP2, 10)
    a.andl(J_E3, J_E3, 0x3FF)
    a.cmp(J_E0, J_E3)
    a.br_cc(CC_BE, "jsp_st_d")
    a.andl(R_TMP2, R_TMP2, 0xFFF003FF)
    a.shli(J_E3, J_E0, 10)
    a.or_(R_TMP2, R_TMP2, J_E3)
    a.st32_cms(J_W1, R_TMP2)

    # Store sb[d] if d < 62 (after sb[x]/sb[y], merging rd=c when d==x or d==y!)
    a.label("jsp_st_d")
    a.cmpl(J_P2, JIT_SCHED_SB + 248)
    a.br_cc(CC_AE, "jsp_st_hdr")
    a.andl(J_P1, J_P1, 0xFFFFFC00)
    a.or_(J_P1, J_P1, J_E0)                    # wr = c
    a.testl(J_E2, 0x1000)
    a.br_cc(CC_E, "jsp_d_noalias")
    a.andl(J_P1, J_P1, 0xFFF003FF)
    a.shli(J_E3, J_E0, 10)
    a.or_(J_P1, J_P1, J_E3)                    # rd = c (d==x or d==y; c >= old_rd guaranteed!)
    a.label("jsp_d_noalias")
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_NE, "jsp_d_nold")
    a.andl(J_P1, J_P1, 0xC00FFFFF)
    a.shli(J_E3, J_E0, 20)
    a.or_(J_P1, J_P1, J_E3)                    # ld = c
    a.label("jsp_d_nold")
    a.st32_cms(J_P2, J_P1)
    a.testl(J_E2, 0x200)
    a.br_cc(CC_E, "jsp_st_hdr")
    a.addi(R_TMP, J_P0, OFF_SH_MAX_WR_CYC)
    a.st32_cms(R_TMP, J_E0)

    # Store MAX_CYC & COMMIT_CYC (non-HOIST_EA guest ops) & fast leaf return for normal ALU atoms!
    a.label("jsp_st_hdr")
    a.testl(J_E2, 0x100)
    a.br_cc(CC_E, "jsp_st_commit")
    a.st32_cms(J_P0, J_E0)                     # MAX_CYC = c
    a.label("jsp_st_commit")
    # Update COMMIT_CYC = max(COMMIT_CYC, c) for all real guest ops (skip pure-scratch SAFL_HOIST_EA!)
    # Also seal any in-flight MUL rollback window (OFF_SH_MMX_RB_PC = 0, COMMIT_CYC >= RB_CYC)
    # whenever a non-MUL guest register write, store, or branch executes, so a later hoisted load
    # can NEVER roll back past an already-executed non-MUL guest instruction!
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_AE, "jsp_upd_commit")
    a.testi(J_E2, SAFL_HOIST_EA)
    a.br_cc(CC_NE, "jsp_st_fast_ret")
    a.cmpl(J_P2, JIT_SCHED_SB + 248)           # d >= 62 (flags-only cmp/testi)?
    a.br_cc(CC_AE, "jsp_upd_commit_only")
    a.label("jsp_upd_commit")
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_E, "jsp_upd_commit_only")       # jcg_load manages RB_PC itself!
    a.addi(R_TMP2, J_P0, OFF_SH_MMX_RB_PC)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsp_upd_commit_only")
    a.st32_cms(R_TMP2, 63)                     # seal RB_PC = 0
    a.addi(R_TMP2, J_P0, OFF_SH_MMX_RB_CYC)
    a.ld32_cms(R_TMP, R_TMP2)                  # rb_cyc
    a.addi(R_TMP2, J_P0, OFF_SH_COMMIT_CYC)
    a.ld32_cms(J_E3, R_TMP2)                   # old commit_cyc
    a.cmp(R_TMP, J_E3)
    a.br_cc(CC_BE, "jsp_upd_commit_only")
    a.st32_cms(R_TMP2, R_TMP)                  # advance COMMIT_CYC = rb_cyc
    a.label("jsp_upd_commit_only")
    a.addi(R_TMP2, J_P0, OFF_SH_COMMIT_CYC)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmp(J_E0, R_TMP)
    a.br_cc(CC_BE, "jsp_st_fast_ret")
    a.st32_cms(R_TMP2, J_E0)
    a.label("jsp_st_fast_ret")
    if enable_hw_tlb:
        # Unshadowed r48..r51 write (SAFL_SPEC_ST on ALU): advance BR_BARRIER = c+1 so the NEXT op
        # starts a clean fresh CMIT=0 sub-window WITHOUT flushing the scheduler!
        a.testl(J_E2, SAFL_SPEC_ST)
        a.br_cc(CC_E, "jsp_st_fast_ret_no48")
        a.addi(R_TMP2, J_E0, 1)
        a.addi(R_TMP, J_P0, OFF_SH_BR_BARRIER)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_P0, OFF_SH_BARRIER)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_PC)
        a.st32_cms(R_TMP, 63)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.st32_cms(R_TMP, 63)
        a.label("jsp_st_fast_ret_no48")
    a.cmpi(J_E1, SKIND_LSU_LD)
    a.br_cc(CC_AE, "jsp_st_special")
    a.testi(J_E2, SAFL_WRITES_FLAGS)
    a.br_cc(CC_NE, "jsp_upd_flw_only")
    a.testi(J_E2, SAFL_READS_FLAGS)
    a.br_cc(CC_NE, "jsp_upd_flr_only")
    a.ret()                                    # ZERO-SPILL LEAF FAST RETURN!

    a.label("jsp_upd_flw_only")
    a.addi(R_TMP, J_P0, OFF_SH_FLAGS_WR)
    a.st32_cms(R_TMP, J_E0)
    a.ret()

    a.label("jsp_upd_flr_only")
    a.addi(R_TMP, J_P0, OFF_SH_FLAGS_RD)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmp(J_E0, R_TMP2)
    a.br_cc(CC_BE, "jsp_upd_flr_ret")
    a.st32_cms(R_TMP, J_E0)
    a.label("jsp_upd_flr_ret")
    a.ret()

    # Special header stores ONLY for LSU (3, 4) and BRU (5)
    a.label("jsp_st_special")
    a.cmpi(J_E1, SKIND_BRU)
    a.br_cc(CC_E, "jsp_st_bru")
    # LSU (load or store): LAST_LSU = max(LAST_LSU, c) because CMIT=0 loads can hoist earlier!
    a.addi(R_TMP, J_P0, OFF_SH_LAST_LSU)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmp(J_E0, R_TMP2)
    a.br_cc(CC_BE, "jsp_st_lsu_max_ok")
    a.st32_cms(R_TMP, J_E0)
    a.label("jsp_st_lsu_max_ok")
    a.testl(J_E2, 0x400)
    a.br_cc(CC_E, "jsp_st_lsu_cms")
    a.addi(R_TMP, J_P0, OFF_SH_MAX_LD_CYC)
    a.st32_cms(R_TMP, J_E0)
    a.label("jsp_st_lsu_cms")
    a.testl(J_E2, SAFL_SOLO_LSU)
    a.br_cc(CC_E, "jsp_st_lsu_nobar")
    if enable_hw_tlb:
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP2, R_TMP)
        a.cmpi(R_TMP2, 0)
        a.br_cc(CC_E, "jsp_st_lsu_setbar")
        # CMIT=0 speculative HW-TLB LSU:
        #   - LOAD (x=48): mark SPEC_HAS_LSU=1, DO NOT raise BARRIER!
        #   - STORE (d=56): closes current CMIT=0 sub-window IN PLACE (ZERO flush!):
        #     set BR_BARRIER/BARRIER = c (NOT c+1!) so a subsequent non-BRU ALU op (e.g. `addi ptr, 4`)
        #     can still co-bundle into compact Form-1 `{ ALU1 | st_d56 }` (atomic on trap per Quirk 3.5!),
        #     and clear SPEC_PC/SPEC_HAS_LSU so the first CMIT=0 op at >c opens the next sub-window!
        #   - gated STORE (STAM, CMIT=0): no barrier at all; later loads compare against LAST_ST.
        a.cmpi(J_E1, SKIND_LSU_ST)
        a.br_cc(CC_NE, "jsp_st_lsu_spec_ld")
        a.addl(R_TMP, J_P0, OFF_SH_ST_OPEN)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jsp_st_lsu_close")
        a.addi(R_TMP, J_P0, OFF_SH_LAST_ST)
        a.st32_cms(R_TMP, J_E0)
        a.ret()
        a.label("jsp_st_lsu_close")
        a.addl(R_TMP, J_P0, OFF_SH_CLOSE)
        a.st32_cms(R_TMP, J_E0)
        a.addl(R_TMP, J_P0, OFF_SH_WIN)
        a.st32_cms(R_TMP, 63)
        a.addi(R_TMP, J_P0, OFF_SH_BR_BARRIER)
        a.st32_cms(R_TMP, J_E0)
        a.addi(R_TMP, J_P0, OFF_SH_BARRIER)
        a.st32_cms(R_TMP, J_E0)
        a.addi(R_TMP, J_P0, OFF_SH_LAST_ST)
        a.st32_cms(R_TMP, J_E0)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_PC)
        a.st32_cms(R_TMP, 63)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.st32_cms(R_TMP, 63)
        a.br("jsp_st_lsu_nobar")
        a.label("jsp_st_lsu_spec_ld")
        a.testl(J_E2, SAFL_SPEC_ST)                # load into r48..r51: window already closed above
        a.br_cc(CC_NE, "jsp_st_lsu_nobar")
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.addi(R_TMP2, 63, 1)
        a.st32_cms(R_TMP, R_TMP2)
        a.br("jsp_st_lsu_nobar")
        a.label("jsp_st_lsu_setbar")
    # Non-speculative HW-TLB LSU sets BARRIER = max(BARRIER, c)
    a.addi(R_TMP, J_P0, OFF_SH_BARRIER)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmp(J_E0, R_TMP2)
    a.br_cc(CC_BE, "jsp_st_lsu_nobar")
    a.st32_cms(R_TMP, J_E0)
    a.label("jsp_st_lsu_nobar")
    a.testi(J_E2, SAFL_IS_ST_CMS)
    a.br_cc(CC_E, "jsp_done")
    a.addi(R_TMP, J_P0, OFF_SH_ST_CMS)
    a.st32_cms(R_TMP, J_E0)
    if enable_hw_tlb:
        # Ungated CMS store (d=12) commits current CMIT=0 sub-window in place (cannot roll back!).
        a.addi(R_TMP2, J_E0, 1)
        a.addi(R_TMP, J_P0, OFF_SH_BR_BARRIER)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_P0, OFF_SH_BARRIER)
        a.st32_cms(R_TMP, R_TMP2)
        a.addl(R_TMP, J_P0, OFF_SH_EA_BARRIER)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_PC)
        a.st32_cms(R_TMP, 63)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.st32_cms(R_TMP, 63)
    a.ret()

    a.label("jsp_st_bru")
    if enable_hw_tlb:
        a.testl(J_E2, SAFL_SPEC_GUARD)
        a.br_cc(CC_E, "jsp_st_bru_norm")
        # CMIT=0 rollback guard (alignment check): marks SPEC_HAS_LSU=1 and advances BR_BARRIER=max(BR_BARRIER, c+1)
        # so the guarded ld/st NEVER hoists before its own alignment check, without committing or flushing!
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.addi(R_TMP2, 63, 1)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP2, J_E0, 1)
        a.addi(R_TMP, J_P0, OFF_SH_BR_BARRIER)
        a.ld32_cms(J_P1, R_TMP)
        a.cmp(R_TMP2, J_P1)
        a.br_cc(CC_BE, "jsp_sguard_fl")
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jsp_sguard_fl")
        a.testl(J_E2, 0x800)
        a.br_cc(CC_E, "jsp_done")
        a.addi(R_TMP, J_P0, OFF_SH_FLAGS_RD)
        a.st32_cms(R_TMP, J_E0)
        a.ret()
        a.label("jsp_st_bru_norm")
    a.addi(R_TMP2, J_E0, 1)
    a.addi(R_TMP, J_P0, OFF_SH_BARRIER)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, J_P0, OFF_SH_BR_BARRIER)
    a.st32_cms(R_TMP, R_TMP2)
    a.addl(R_TMP, J_P0, OFF_SH_EA_BARRIER)
    a.st32_cms(R_TMP, R_TMP2)
    a.testl(J_E2, 0x800)
    a.br_cc(CC_E, "jsp_bru_chk_spec")
    a.addi(R_TMP, J_P0, OFF_SH_FLAGS_RD)
    a.st32_cms(R_TMP, J_E0)
    a.label("jsp_bru_chk_spec")
    if enable_hw_tlb:
        # Branch closes current CMIT=0 sub-window IN PLACE (ZERO flush, ZERO LAST_LSU=17 stall!):
        # clear SPEC_PC/SPEC_HAS_LSU so fallthrough immediately opens a fresh CMIT=0 sub-window!
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_PC)
        a.st32_cms(R_TMP, 63)
        a.addi(R_TMP, J_P0, OFF_SH_SPEC_HAS_LSU)
        a.st32_cms(R_TMP, 63)
    a.label("jsp_done")
    a.ret()

    # Cold (<0.1%) out-of-line window overflow auto-flush path (only path that touches LR!)
    a.label("jsp_overflow_flush")
    a.push_lr(J_LR)
    a.push(J_E1)
    a.push(J_E2)
    a.push(J_E3)
    a.push(J_W0)
    a.push(J_W1)
    a.addi(J_E0, 63, 2)                        # drain_mode = 2 (drain_all)
    a.call("jit_sched_flush")
    a.pop(J_W1)
    a.pop(J_W0)
    a.pop(J_E3)
    a.pop(J_E2)
    a.pop(J_E1)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.br("jit_sched_place")

    # --- jit_sched_mark_ret(J_E0 = ret_ptr_addr) (non-leaf; preserves J_E4, J_E5, J_S0, J_S1) ---
    # Registers `return_native_pc` at c_ret = max(MAX_CYC + 1, BARRIER_CYC) WITHOUT inserting NOPs,
    # so subsequent independent RV32 ops fill load_delay=2 shadow slots starting right at c_ret!
    a.label("jit_sched_mark_ret")
    a.push_lr(J_LR)
    a.push(J_E4)
    a.mov(J_E4, J_E0)                          # save ret_ptr_addr
    a.movl(J_E1, JIT_SCHED_HDR)
    a.ld32_cms(J_E2, J_E1)                     # MAX_CYC
    a.addi(J_E2, J_E2, 1)                      # MAX_CYC + 1
    a.addi(R_TMP, J_E1, OFF_SH_BARRIER)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_E2)
    a.br_cc(CC_BE, "jsmr_c_ok")
    a.mov(J_E2, R_TMP)
    a.label("jsmr_c_ok")
    a.cmpi(J_E2, JIT_SCHED_BASE_CYC + JIT_SCHED_SOFT_LIMIT)
    a.br_cc(CC_B, "jsmr_fit")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.addi(J_E2, 63, JIT_SCHED_BASE_CYC)
    a.movl(J_E1, JIT_SCHED_HDR)
    a.label("jsmr_fit")
    a.addi(J_W0, J_E2, -JIT_SCHED_BASE_CYC)
    a.call("jit_sched_ensure_slot")
    a.shli(J_W1, J_W0, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)        # slot_ptr
    a.addi(R_TMP, J_W1, OFF_SL_RET)
    a.st32_cms(R_TMP, J_E4)                    # ret_ptr
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.orl(R_TMP2, R_TMP2, SLF_HAS_PATCH_RET)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, J_E1, OFF_SH_BARRIER)
    a.st32_cms(R_TMP, J_E2)                    # BARRIER_CYC = c_ret
    a.addi(R_TMP, J_E1, OFF_SH_BR_BARRIER)
    a.st32_cms(R_TMP, J_E2)                    # BR_BARRIER_CYC = c_ret
    a.addl(R_TMP, J_E1, OFF_SH_EA_BARRIER)
    a.st32_cms(R_TMP, J_E2)                    # EA_BARRIER_CYC = c_ret
    a.addi(R_TMP, J_E1, OFF_SH_MAX_RET)
    a.ld32_cms(R_TMP2, R_TMP)
    a.cmp(J_E2, R_TMP2)
    a.br_cc(CC_BE, "jsmr_done")
    a.st32_cms(R_TMP, J_E2)
    a.label("jsmr_done")
    a.pop(J_E4)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_sched_try_fuse_subic(J_E0 = host_rs1) -> J_E0 = 1 if fused else 0 (leaf!) ---
    # Upgrades `addi rs1, x, -k` (1 <= k <= 127) in place to `subi.c rs1, x, k` (0x173)
    # for BEQ/BNE against x0, eliminating a separate `cmp rs1, r63` bundle in every loop!
    a.label("jit_sched_try_fuse_subic")
    a.push(J_E4)
    a.push(J_E5)
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jsf_no")
    a.shli(R_TMP, J_E0, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.ld32_cms(J_W0, R_TMP)
    a.andl(J_E4, J_W0, 0x3FF)                  # c = wr_cyc[rs1]
    a.movl(J_E5, JIT_SCHED_HDR)
    a.addi(R_TMP, J_E5, OFF_SH_BARRIER)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(J_E4, R_TMP)
    a.br_cc(CC_B, "jsf_no")                    # must be >= BARRIER_CYC (>= 16)
    a.addi(R_TMP, J_E5, OFF_SH_FLAGS_WR)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(J_E4, R_TMP)
    a.br_cc(CC_BE, "jsf_no")                   # must be strictly > FLAGS_WR_CYC
    a.addi(R_TMP, J_E5, OFF_SH_FLAGS_RD)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(J_E4, R_TMP)
    a.br_cc(CC_B, "jsf_no")                    # must be >= FLAGS_RD_CYC
    a.addi(R_TMP, J_E4, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)        # slot_ptr
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(J_E1, R_TMP)                    # fl
    a.testi(J_E1, SLF_WRITES_FLAGS)
    a.br_cc(CC_NE, "jsf_no")
    # Try ALU0 (+0x00) then ALU1 (+0x04)
    a.mov(J_E2, J_W1)                          # atom_ptr = slot_ptr + 0
    a.testi(J_E1, SLF_HAS_ALU0)
    a.br_cc(CC_E, "jsf_try_alu1")
    a.ld32_cms(J_E3, J_E2)                     # atom
    a.shri(R_TMP, J_E3, 14)
    a.andi(R_TMP, R_TMP, 63)
    a.cmp(R_TMP, J_E0)                         # d == host_rs1?
    a.br_cc(CC_NE, "jsf_try_alu1")
    a.shri(R_TMP, J_E3, 20)
    a.andl(R_TMP, R_TMP, 0x1FF)
    a.cmpl(R_TMP, 0x103)                       # addi?
    a.br_cc(CC_E, "jsf_check_imm")
    a.cmpl(R_TMP, 0x123)                       # andi? (upgrades directly to 0x163 andi.c!)
    a.br_cc(CC_E, "jsf_do_andic")
    a.label("jsf_try_alu1")
    a.testi(J_E1, SLF_HAS_ALU1)
    a.br_cc(CC_E, "jsf_no")
    a.addi(J_E2, J_W1, OFF_SL_ALU1)
    a.ld32_cms(J_E3, J_E2)
    a.shri(R_TMP, J_E3, 14)
    a.andi(R_TMP, R_TMP, 63)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_NE, "jsf_no")
    a.shri(R_TMP, J_E3, 20)
    a.andl(R_TMP, R_TMP, 0x1FF)
    a.cmpl(R_TMP, 0x103)
    a.br_cc(CC_E, "jsf_check_imm")
    a.cmpl(R_TMP, 0x123)
    a.br_cc(CC_NE, "jsf_no")
    a.label("jsf_do_andic")
    # Upgrade `andi rd, rs1, imm8` (0x123) -> `andi.c rd, rs1, imm8` (0x163, real CMS 4.3.0#7 AAND!)
    a.andl(J_E3, J_E3, 0x000FFFFF)             # keep d, x, imm8 fields intact
    a.orl(J_E3, J_E3, (0x163 << 20))           # op = 0x163 (andi.c)
    a.br("jsf_commit_fuse")
    a.label("jsf_check_imm")
    a.andl(R_TMP, J_E3, 0xFF)                  # imm8
    a.cmpl(R_TMP, 0x81)                        # -127 <= simm <= -1 iff 0x81 <= imm8 <= 0xFF!
    a.br_cc(CC_B, "jsf_no")
    # pos_imm = (256 - imm8) & 0xFF (1..127)
    a.sub(R_TMP, 63, R_TMP)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.andl(J_E3, J_E3, 0x000FFF00)             # keep d and x fields
    a.orl(J_E3, J_E3, (0x173 << 20))           # op = 0x173 (subi.c / ASUBI!)
    a.or_(J_E3, J_E3, R_TMP)
    a.label("jsf_commit_fuse")
    a.st32_cms(J_E2, J_E3)
    a.ori(J_E1, J_E1, SLF_WRITES_FLAGS)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.st32_cms(R_TMP, J_E1)
    a.addi(R_TMP, J_E5, OFF_SH_FLAGS_WR)
    a.st32_cms(R_TMP, J_E4)                    # FLAGS_WR_CYC = c
    a.addi(J_E0, 63, 1)
    a.pop(J_E5)
    a.pop(J_E4)
    a.ret()
    a.label("jsf_no")
    a.mov(J_E0, 63)
    a.pop(J_E5)
    a.pop(J_E4)
    a.ret()

    # --- jit_sched_flush(J_E0 = drain_mode: 0=block_end, 1=drain_loads, 2=drain_all, 3=merge_label, 4=spec_br_commit) ---
    # Emits all scheduled bundles 16..end_cyc into [J_CUR] with 1-bundle lookahead
    # 0-cycle 16-byte alignment promotion, patches patch_ptr/ret_ptr, and resets scheduler!
    # When OFF_SH_SPEC_HAS_LSU != 0: emits cycles 16..end_cyc-1 with CMIT=0 and cycle end_cyc with CMIT=1!
    a.label("jit_sched_flush")
    a.push_lr(J_LR)
    a.push(J_E4)
    a.push(J_E5)
    a.push(J_S0)
    a.push(J_S1)
    a.mov(61, J_E0)                            # save drain_mode in free r61 across flush loop!

    a.movl(J_E1, JIT_SCHED_HDR)
    a.ld32_cms(J_E5, J_E1)                     # end_cyc = MAX_CYC
    a.addi(R_TMP, J_E1, OFF_SH_MAX_RET)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_E5)
    a.br_cc(CC_BE, "jsfl_ret_ok")
    a.mov(J_E5, R_TMP)
    a.label("jsfl_ret_ok")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jsfl_end_ready")
    a.cmpi(J_E0, 4)
    a.br_cc(CC_E, "jsfl_end_ready")            # drain_mode=4: BRU already drained load_delay, emit nothing after BRU!
    # drain_mode 1, 2, 3: drain load_delay=2
    a.addi(R_TMP, J_E1, OFF_SH_MAX_LD_CYC)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfl_ld_ok")
    a.addi(R_TMP, R_TMP, 2)
    a.cmp(R_TMP, J_E5)
    a.br_cc(CC_BE, "jsfl_ld_ok")
    a.mov(J_E5, R_TMP)
    a.label("jsfl_ld_ok")
    a.cmpi(J_E0, 2)
    a.br_cc(CC_NE, "jsfl_end_ready")
    # drain_mode == 2: also drain lsu_delay=2 & st_cms_delay=2
    a.addi(R_TMP, J_E1, OFF_SH_MAX_WR_CYC)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfl_wr_ok")
    a.addi(R_TMP, R_TMP, 2)
    a.cmp(R_TMP, J_E5)
    a.br_cc(CC_BE, "jsfl_wr_ok")
    a.mov(J_E5, R_TMP)
    a.label("jsfl_wr_ok")
    a.addi(R_TMP, J_E1, OFF_SH_ST_CMS)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfl_end_ready")
    a.addi(R_TMP, R_TMP, 2)
    a.cmp(R_TMP, J_E5)
    a.br_cc(CC_BE, "jsfl_end_ready")
    a.mov(J_E5, R_TMP)

    a.label("jsfl_end_ready")
    a.cmpi(J_E5, JIT_SCHED_BASE_CYC)
    a.br_cc(CC_B, "jsfl_empty_chk")            # empty window!
    a.addi(J_W0, J_E5, -JIT_SCHED_BASE_CYC)
    a.call("jit_sched_ensure_slot")

    # r0 tracks whether we are currently inside an active CMIT=0 sub-window (0 = CMIT=1, 1 = CMIT=0).
    # Per-slot SLF_CMIT0 opens/continues CMIT=0; SLF_FORCE_CMIT1 or closing c == J_E5 commits (CMIT=1)!
    a.mov(0, 63)
    if enable_hw_tlb:
        # Closing CMIT=1 bundle MUST NEVER hold a CMIT=0 rollback guard (SLF_HAS_SPEC_ST)!
        a.addi(R_TMP, J_E5, -JIT_SCHED_BASE_CYC)
        a.shli(R_TMP, R_TMP, 5)
        a.addl(R_TMP, R_TMP, JIT_SCHED_SLOTS + OFF_SL_FLAGS)
        a.ld32_cms(R_TMP2, R_TMP)
        a.testl(R_TMP2, SLF_HAS_SPEC_ST)
        a.br_cc(CC_E, "jsfl_spec_end_ok")
        a.addi(J_E5, J_E5, 1)
        a.addi(J_W0, J_E5, -JIT_SCHED_BASE_CYC)
        a.call("jit_sched_ensure_slot")
        a.label("jsfl_spec_end_ok")

    a.addi(J_E4, 63, JIT_SCHED_BASE_CYC)       # c = 16
    a.movl(J_S0, JIT_SCHED_SLOTS)              # slot_ptr = &slots[0]
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfl_loop")
    a.ld_state(R_TMP, OFF_JIT_FP_CYC)
    a.st_state(OFF_JIT_FP_START_CYC, R_TMP)

    a.label("jsfl_loop")
    a.addi(R_TMP, J_S0, OFF_SL_FLAGS)
    a.ld32_cms(J_S1, R_TMP)                    # fl
    # Keep SOLO_LSU compact 64-bit form=1 and IMULS/IMULUS strictly 64-bit form=2!
    a.testl(J_S1, SLF_SOLO_LSU | SLF_NO_128)
    a.br_cc(CC_NE, "jsfl_do_64")
    # Fast inline needs128 check: if (fl & 0x1C)==0 (no LSU/BRU/LIT), NEVER needs 128-bit!
    a.mov(J_E0, 63)                            # need_c = 0
    a.testi(J_S1, SLF_HAS_LSU | SLF_HAS_BRU | SLF_HAS_LIT)
    a.br_cc(CC_E, "jsfl_have_needc")
    a.mov(J_E0, J_S1)
    a.call("jit_sched_needs128")               # J_E0 = need_c (0 or 1)
    a.label("jsfl_have_needc")
    a.testi(J_CUR, 15)
    a.br_cc(CC_NE, "jsfl_at_8")

    # (J_CUR & 15) == 0: emit 128-bit if need_c==1 OR (c < end_cyc and need_{c+1}==1)!
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jsfl_do_128")
    a.cmp(J_E4, J_E5)
    a.br_cc(CC_AE, "jsfl_do_64")
    a.addi(R_TMP, J_S0, 32 + OFF_SL_FLAGS)
    a.ld32_cms(J_E0, R_TMP)                    # next_fl
    a.testi(J_E0, SLF_HAS_LSU | SLF_HAS_BRU | SLF_HAS_LIT)
    a.br_cc(CC_E, "jsfl_do_64")
    a.call("jit_sched_needs128")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jsfl_do_128")              # 0-cycle alignment promotion!
    a.br("jsfl_do_64")

    a.label("jsfl_at_8")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jsfl_do_64")
    # Rarely: 128-bit needed at +8 -> pad 1 64-bit NOP to reach 16B alignment!
    # CRITICAL: if inside a CMIT=0 speculative window (r0 != 0), pad MUST have CMIT=0 so it never prematurely commits!
    a.cmpi(0, 0)
    a.br_cc(CC_E, "jsfl_pad_c1")
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, 0x54B00000)                   # CMIT=0 NOP!
    a.call("jit_emit_pair")
    a.br("jsfl_do_128")
    a.label("jsfl_pad_c1")
    a.call("jit_emit_nop")

    # --- Emit 128-bit form=0 molecule (16 bytes, guaranteed 16B aligned!) ---
    a.label("jsfl_do_128")
    a.testl(J_S1, SLF_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsfl_128_p2")
    a.addi(R_TMP, J_S0, OFF_SL_PATCH)
    a.ld32_cms(R_TMP, R_TMP)
    a.st32_cms(R_TMP, J_CUR)
    a.label("jsfl_128_p2")
    a.testl(J_S1, SLF_HAS_PATCH_RET)
    a.br_cc(CC_E, "jsfl_128_build")
    a.addi(R_TMP, J_S0, OFF_SL_RET)
    a.ld32_cms(R_TMP, R_TMP)
    a.st32_cms(R_TMP, J_CUR)
    a.label("jsfl_128_build")
    a.ld32_cms(J_E1, J_S0)                     # alu0
    a.addi(R_TMP, J_S0, OFF_SL_ALU1)
    a.ld32_cms(J_E2, R_TMP)                    # w2 = alu1
    a.addi(R_TMP, J_S0, OFF_SL_LSU)
    a.ld32_cms(J_E3, R_TMP)                    # lsu (bit31=0 -> CMIT=0 by default)
    a.cmp(J_E4, J_E5)
    a.br_cc(CC_E, "jsfl_128_c1")
    a.testl(J_S1, SLF_FORCE_CMIT1)
    a.br_cc(CC_NE, "jsfl_128_c1")
    a.testl(J_S1, SLF_CMIT0)
    a.br_cc(CC_NE, "jsfl_128_c0")
    a.cmpi(0, 0)
    a.br_cc(CC_NE, "jsfl_128_c_ok")            # empty/neutral slot inside active CMIT=0 sub-window -> CMIT=0!
    a.label("jsfl_128_c1")
    a.mov(0, 63)                               # committed: r0 = 0
    a.orl(J_E3, J_E3, 0x80000000)              # w3 = commit | form0_00 | lsu
    a.br("jsfl_128_c_ok")
    a.label("jsfl_128_c0")
    a.addi(0, 63, 1)                           # active CMIT=0 sub-window: r0 = 1
    a.label("jsfl_128_c_ok")
    a.testi(J_S1, SLF_HAS_BRU)
    a.br_cc(CC_E, "jsfl_128_nobru")
    a.addi(R_TMP, J_S0, OFF_SL_BRU)
    a.ld32_cms(J_E0, R_TMP)                    # w0 = bru
    a.orl(J_E1, J_E1, 0x80000000)              # w1 = bit31(BRU) | alu0
    a.br("jsfl_128_store")
    a.label("jsfl_128_nobru")
    a.movl(J_E0, TM5_NOP)                      # w0 = NOP (if no literal)
    a.testi(J_S1, SLF_HAS_LIT)
    a.br_cc(CC_E, "jsfl_128_store")
    a.addi(R_TMP, J_S0, OFF_SL_LIT)
    a.ld32_cms(J_E0, R_TMP)                    # w0 = lit32
    a.label("jsfl_128_store")
    a.addi(J_W0, J_CUR, 4)
    a.addi(J_W1, J_CUR, 8)
    a.addi(R_TMP, J_CUR, 12)
    a.st32_cms(J_CUR, J_E0, commit=True)
    a.st32_cms(J_W0, J_E1, commit=True)
    a.st32_cms(J_W1, J_E2, commit=True)
    a.st32_cms(R_TMP, J_E3, commit=True)
    a.addi(J_CUR, J_CUR, 16)
    a.br("jsfl_next")

    # --- Emit 64-bit molecule (8 bytes) ---
    a.label("jsfl_do_64")
    a.testl(J_S1, SLF_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsfl_64_p2")
    a.addi(R_TMP, J_S0, OFF_SL_PATCH)
    a.ld32_cms(R_TMP, R_TMP)
    a.st32_cms(R_TMP, J_CUR)
    a.label("jsfl_64_p2")
    a.testl(J_S1, SLF_HAS_PATCH_RET)
    a.br_cc(CC_E, "jsfl_64_build")
    a.addi(R_TMP, J_S0, OFF_SL_RET)
    a.ld32_cms(R_TMP, R_TMP)
    a.st32_cms(R_TMP, J_CUR)
    a.label("jsfl_64_build")
    a.andi(R_TMP, J_S1, 0x0F)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jsfl_64_nonempty")
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, 0x54B00000)                   # form=2 NOP (CMIT bit added below!)
    a.br("jsfl_64_cmit")
    a.label("jsfl_64_nonempty")
    a.testi(J_S1, SLF_HAS_BRU)
    a.br_cc(CC_E, "jsfl_64_nobru")
    # form=3: (bru, 0x60000000 | cmit | alu0)
    a.addi(R_TMP, J_S0, OFF_SL_BRU)
    a.ld32_cms(J_W0, R_TMP)
    a.ld32_cms(J_W1, J_S0)
    a.orl(J_W1, J_W1, 0x60000000)
    a.br("jsfl_64_cmit")
    a.label("jsfl_64_nobru")
    a.testi(J_S1, SLF_HAS_LSU)
    a.br_cc(CC_E, "jsfl_64_form2")
    # form=1: (alu1, 0x20000000 | cmit | lsu)
    a.addi(R_TMP, J_S0, OFF_SL_ALU1)
    a.ld32_cms(J_W0, R_TMP)
    a.addi(R_TMP, J_S0, OFF_SL_LSU)
    a.ld32_cms(J_W1, R_TMP)
    a.orl(J_W1, J_W1, 0x20000000)
    a.br("jsfl_64_cmit")
    a.label("jsfl_64_form2")
    # form=2: (lit or alu1, 0x40000000 | cmit | alu0)
    a.ld32_cms(J_W1, J_S0)
    a.orl(J_W1, J_W1, 0x40000000)
    a.testi(J_S1, SLF_HAS_LIT)
    a.br_cc(CC_E, "jsfl_64_f2_alu1")
    a.addi(R_TMP, J_S0, OFF_SL_LIT)
    a.ld32_cms(J_W0, R_TMP)
    a.br("jsfl_64_cmit")
    a.label("jsfl_64_f2_alu1")
    a.addi(R_TMP, J_S0, OFF_SL_ALU1)
    a.ld32_cms(J_W0, R_TMP)
    a.label("jsfl_64_cmit")
    a.cmp(J_E4, J_E5)
    a.br_cc(CC_E, "jsfl_64_c1")
    a.testl(J_S1, SLF_FORCE_CMIT1)
    a.br_cc(CC_NE, "jsfl_64_c1")
    a.testl(J_S1, SLF_CMIT0)
    a.br_cc(CC_NE, "jsfl_64_c0")
    a.cmpi(0, 0)
    a.br_cc(CC_NE, "jsfl_64_store")            # empty/neutral slot inside active CMIT=0 sub-window -> CMIT=0!
    a.label("jsfl_64_c1")
    a.mov(0, 63)                               # committed: r0 = 0
    a.orl(J_W1, J_W1, 0x80000000)
    a.br("jsfl_64_store")
    a.label("jsfl_64_c0")
    a.addi(0, 63, 1)                           # active CMIT=0 sub-window: r0 = 1
    a.label("jsfl_64_store")
    a.addi(R_TMP, J_CUR, 4)
    a.st32_cms(J_CUR, J_W0, commit=True)
    a.st32_cms(R_TMP, J_W1, commit=True)
    a.addi(J_CUR, J_CUR, 8)

    a.label("jsfl_next")
    a.ld_state(R_TMP2, OFF_JIT_FP_CYC)
    a.addi(R_TMP2, R_TMP2, 1)
    a.st_state(OFF_JIT_FP_CYC, R_TMP2)
    a.addi(J_E4, J_E4, 1)
    a.addi(J_S0, J_S0, 32)
    a.cmp(J_E4, J_E5)
    a.br_cc(CC_BE, "jsfl_loop")

    # If alignment pad NOPs were inserted in an FP block (actual emitted > end_cyc - 15),
    # shift live FP scoreboard entries by `extra` so Rule 11 remains 100% exact!
    # (Strictly before `jsfl_done` so `jsfl_empty_chk -> jsfl_done` never runs this!)
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfl_done")
    a.ld_state(J_E1, OFF_JIT_FP_START_CYC)     # start_fp_cyc
    a.ld_state(J_E2, OFF_JIT_FP_CYC)           # end_fp_cyc
    a.sub(J_E2, J_E2, J_E1)                    # actual_emitted
    a.addi(R_TMP, J_E5, -(JIT_SCHED_BASE_CYC - 1))  # expected_emitted = end_cyc - 15
    a.sub(J_E2, J_E2, R_TMP)                   # extra_pads
    a.cmpi(J_E2, 0)
    a.br_cc(CC_LE, "jsfl_done")
    a.ld_state(R_TMP, OFF_JIT_FP_MAX_RDY)
    a.cmp(R_TMP, J_E1)
    a.br_cc(CC_BE, "jsfl_fp_mr_ok")
    a.add(R_TMP, R_TMP, J_E2)
    a.st_state(OFF_JIT_FP_MAX_RDY, R_TMP, tmp=R_TMP2)
    a.label("jsfl_fp_mr_ok")
    a.movl(J_E0, JIT_FP_SCORE_BASE)
    a.movl(J_E3, JIT_FP_RD_BASE)
    a.movl(J_S0, JIT_FP_SCORE_BASE + 128)
    a.label("jsfl_fp_pad_loop")
    a.ld32_cms(R_TMP, J_E0)
    a.cmp(R_TMP, J_E1)
    a.br_cc(CC_BE, "jsfl_fp_pad_rd")
    a.add(R_TMP, R_TMP, J_E2)
    a.st32_cms(J_E0, R_TMP)
    a.label("jsfl_fp_pad_rd")
    a.ld32_cms(R_TMP, J_E3)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfl_fp_pad_next")
    a.shri(R_TMP2, R_TMP, 16)
    a.andl(R_TMP, R_TMP, 0xFFFF)
    a.cmp(R_TMP, J_E1)
    a.br_cc(CC_BE, "jsfl_fp_pad_hi")
    a.add(R_TMP, R_TMP, J_E2)
    a.label("jsfl_fp_pad_hi")
    a.cmp(R_TMP2, J_E1)
    a.br_cc(CC_BE, "jsfl_fp_pad_st")
    a.add(R_TMP2, R_TMP2, J_E2)
    a.label("jsfl_fp_pad_st")
    a.shli(R_TMP2, R_TMP2, 16)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.st32_cms(J_E3, R_TMP)
    a.label("jsfl_fp_pad_next")
    a.addi(J_E0, J_E0, 4)
    a.addi(J_E3, J_E3, 4)
    a.cmp(J_E0, J_S0)
    a.br_cc(CC_B, "jsfl_fp_pad_loop")

    a.label("jsfl_done")
    a.call("jit_sched_reset")
    a.cmpi(61, 3)
    a.br_cc(CC_E, "jsfl_set_merge_guard")
    a.cmpi(61, 4)
    a.br_cc(CC_NE, "jsfl_pop_ret")
    a.label("jsfl_set_merge_guard")
    # Merge-label LSU guard: ALUs start immediately at cyc 16 (0 NOPs!), while any subsequent
    # scheduled LSU waits to cyc >= 18 (LAST_LSU=17) and raw LSU sees MAX_WR=15 / ST_CMS=15!
    a.movl(J_E1, JIT_SCHED_HDR)
    a.addi(R_TMP2, 63, JIT_SCHED_BASE_CYC + 1) # 17 -> next scheduled LSU >= 18 (2 bundles)
    a.addi(R_TMP, J_E1, OFF_SH_LAST_LSU)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP2, 63, JIT_SCHED_BASE_CYC - 1) # 15 -> raw flush(2) / ld_cms waits 2 bundles
    a.addi(R_TMP, J_E1, OFF_SH_MAX_WR_CYC)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, J_E1, OFF_SH_ST_CMS)
    a.st32_cms(R_TMP, R_TMP2)
    a.label("jsfl_pop_ret")
    a.pop(J_S1)
    a.pop(J_S0)
    a.pop(J_E5)
    a.pop(J_E4)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    a.label("jsfl_empty_chk")
    # Empty window (end_cyc < 16): skip reset for drain_mode 1/2, or just set merge guard for mode 3!
    a.cmpi(61, 3)
    a.br_cc(CC_E, "jsfl_set_merge_guard")
    a.cmpi(61, 0)
    a.br_cc(CC_NE, "jsfl_pop_ret")
    a.br("jsfl_done")

    # --- jit_sched_fpu(J_E0=wd, J_E1=wx, J_E2=wy, J_E3=fpu_op) ---
    # Schedules a TM5800 hardware FPU ALU1 atom directly into JIT_SCHED_SLOTS alongside
    # integer ALU0/LSU ops (Form-2 { FPU | ALU0 }, Form-1 { FPU | LSU }, Form-0 { LIT | ALU0 | FPU | NOP })!
    # Enforces exact Rule 11 RAW (SCORE[w]), WAW (wr_p1), WAR (rd_p1), and BARRIER_CYC.
    # Preserves J_INSN..J_OP, J_E4..J_E5, J_CUR..J_S1!
    a.label("jit_sched_fpu")
    a.push_lr(J_LR)
    a.push(J_E4)
    a.push(J_E5)
    a.push(J_S0)
    a.push(J_S1)
    a.mov(J_E4, J_E0)                          # wd (0..31)
    a.mov(J_E5, J_E1)                          # wx (0..31, or 63 = unused -> encode 0)
    a.mov(J_S0, J_E2)                          # wy (0..31)
    a.mov(J_S1, J_E3)                          # fpu_op

    a.label("jsfp_retry")
    a.ld_state(J_W1, OFF_JIT_FP_CYC)           # base = OFF_JIT_FP_CYC
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_BARRIER)
    a.ld32_cms(J_W0, R_TMP)                    # c = BARRIER_CYC (>= 16)

    # RAW on wx (if J_E5 < 32)
    a.cmpi(J_E5, 32)
    a.br_cc(CC_AE, "jsfp_chk_wy")
    a.shli(R_TMP, J_E5, 2)
    a.addl(R_TMP, R_TMP, JIT_FP_SCORE_BASE)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_W1)
    a.br_cc(CC_BE, "jsfp_chk_wy")
    a.sub(R_TMP, R_TMP, J_W1)
    a.addi(R_TMP, R_TMP, JIT_SCHED_BASE_CYC)
    a.cmp(R_TMP, J_W0)
    a.br_cc(CC_BE, "jsfp_chk_wy")
    a.mov(J_W0, R_TMP)

    # RAW on wy (if J_S0 < 32)
    a.label("jsfp_chk_wy")
    a.cmpi(J_S0, 32)
    a.br_cc(CC_AE, "jsfp_chk_wd")
    a.shli(R_TMP, J_S0, 2)
    a.addl(R_TMP, R_TMP, JIT_FP_SCORE_BASE)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_W1)
    a.br_cc(CC_BE, "jsfp_chk_wd")
    a.sub(R_TMP, R_TMP, J_W1)
    a.addi(R_TMP, R_TMP, JIT_SCHED_BASE_CYC)
    a.cmp(R_TMP, J_W0)
    a.br_cc(CC_BE, "jsfp_chk_wd")
    a.mov(J_W0, R_TMP)

    # WAW (wr_p1 -> abs_c >= wr_p1) & WAR (rd_p1 -> abs_c >= rd_p1 - 1) on wd (if J_E4 < 32)
    a.label("jsfp_chk_wd")
    a.cmpi(J_E4, 32)
    a.br_cc(CC_AE, "jsfp_search")
    a.shli(R_TMP, J_E4, 2)
    a.addl(R_TMP, R_TMP, JIT_FP_RD_BASE)
    a.ld32_cms(J_E0, R_TMP)
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jsfp_search")
    a.shri(R_TMP, J_E0, 16)                    # wr_p1 (needs abs_c >= wr_p1)
    a.cmp(R_TMP, J_W1)
    a.br_cc(CC_BE, "jsfp_chk_war")
    a.sub(R_TMP, R_TMP, J_W1)
    a.addi(R_TMP, R_TMP, JIT_SCHED_BASE_CYC)
    a.cmp(R_TMP, J_W0)
    a.br_cc(CC_BE, "jsfp_chk_war")
    a.mov(J_W0, R_TMP)
    a.label("jsfp_chk_war")
    a.andl(R_TMP, J_E0, 0xFFFF)                # rd_p1 (needs abs_c >= rd_p1 - 1)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jsfp_search")
    a.addi(R_TMP, R_TMP, -1)
    a.cmp(R_TMP, J_W1)
    a.br_cc(CC_BE, "jsfp_search")
    a.sub(R_TMP, R_TMP, J_W1)
    a.addi(R_TMP, R_TMP, JIT_SCHED_BASE_CYC)
    a.cmp(R_TMP, J_W0)
    a.br_cc(CC_BE, "jsfp_search")
    a.mov(J_W0, R_TMP)

    # Search slots starting at c = J_W0 (keep c in J_E3 across ensure_slot!)
    a.label("jsfp_search")
    a.mov(J_E3, J_W0)
    a.label("jsfp_sloop")
    a.cmpi(J_E3, JIT_SCHED_BASE_CYC + JIT_SCHED_SOFT_LIMIT)
    a.br_cc(CC_B, "jsfp_fit")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.br("jsfp_retry")
    a.label("jsfp_fit")
    a.addi(J_W0, J_E3, -JIT_SCHED_BASE_CYC)
    a.call("jit_sched_ensure_slot")            # preserves J_E0..J_E5, J_S0, J_S1!
    a.shli(J_E0, J_W0, 5)
    a.addl(J_E0, J_E0, JIT_SCHED_SLOTS)        # J_E0 = slot_ptr
    a.addi(R_TMP, J_E0, OFF_SL_FLAGS)
    a.ld32_cms(J_E1, R_TMP)                    # J_E1 = fl
    a.testl(J_E1, SLF_HAS_ALU1 | SLF_NO_128 | SLF_SOLO_LSU)
    a.br_cc(CC_NE, "jsfp_next")
    # Keep FDIV|4 (0x32C) and FSQRT|4 (0x3EC) strictly 64-bit Form-2 (no LIT/BRU/LSU)!
    a.cmpl(J_S1, 0x32C)
    a.br_cc(CC_E, "jsfp_chk_no128")
    a.cmpl(J_S1, 0x3EC)
    a.br_cc(CC_NE, "jsfp_place")
    a.label("jsfp_chk_no128")
    a.testi(J_E1, SLF_HAS_LIT | SLF_HAS_BRU | SLF_HAS_LSU)
    a.br_cc(CC_NE, "jsfp_next")
    a.orl(J_E1, J_E1, SLF_NO_128)
    a.br("jsfp_place")
    a.label("jsfp_next")
    a.addi(J_E3, J_E3, 1)
    a.br("jsfp_sloop")

    # Place FPU atom in slot_ptr[OFF_SL_ALU1]
    a.label("jsfp_place")
    a.shli(J_W0, J_S1, 20)
    a.andi(R_TMP, J_E4, 31)
    a.shli(R_TMP, R_TMP, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.cmpi(J_E5, 32)
    a.br_cc(CC_AE, "jsfp_enc_wy")
    a.shli(R_TMP, J_E5, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.label("jsfp_enc_wy")
    a.andi(R_TMP, J_S0, 31)
    a.shli(R_TMP, R_TMP, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.addi(R_TMP, J_E0, OFF_SL_ALU1)
    a.st32_cms(R_TMP, J_W0)
    a.ori(J_E1, J_E1, SLF_HAS_ALU1)
    a.addi(R_TMP, J_E0, OFF_SL_FLAGS)
    a.st32_cms(R_TMP, J_E1)

    # Update MAX_CYC & COMMIT_CYC in JIT_SCHED_HDR
    a.movl(J_E0, JIT_SCHED_HDR)
    a.ld32_cms(R_TMP, J_E0)
    a.cmp(J_E3, R_TMP)
    a.br_cc(CC_BE, "jsfp_mc_ok")
    a.st32_cms(J_E0, J_E3)
    a.label("jsfp_mc_ok")
    a.addi(R_TMP2, J_E0, OFF_SH_COMMIT_CYC)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmp(J_E3, R_TMP)
    a.br_cc(CC_BE, "jsfp_cc_ok")
    a.st32_cms(R_TMP2, J_E3)
    a.label("jsfp_cc_ok")

    # Compute abs_c = OFF_JIT_FP_CYC + (c - 16); abs_p1 = abs_c + 1 (J_E2)
    a.ld_state(J_E1, OFF_JIT_FP_CYC)
    a.addi(R_TMP, J_E3, -JIT_SCHED_BASE_CYC)
    a.add(J_E1, J_E1, R_TMP)                   # J_E1 = abs_c
    a.addi(J_E2, J_E1, 1)                      # J_E2 = abs_c + 1

    # Update rd_p1[wx] (if wx < 32)
    a.cmpi(J_E5, 32)
    a.br_cc(CC_AE, "jsfp_upd_wy")
    a.shli(R_TMP2, J_E5, 2)
    a.addl(R_TMP2, R_TMP2, JIT_FP_RD_BASE)
    a.ld32_cms(R_TMP, R_TMP2)
    a.andl(J_W0, R_TMP, 0xFFFF)
    a.cmp(J_E2, J_W0)
    a.br_cc(CC_BE, "jsfp_upd_wy")
    a.andl(R_TMP, R_TMP, 0xFFFF0000)
    a.or_(R_TMP, R_TMP, J_E2)
    a.st32_cms(R_TMP2, R_TMP)

    # Update rd_p1[wy] (if wy < 32)
    a.label("jsfp_upd_wy")
    a.cmpi(J_S0, 32)
    a.br_cc(CC_AE, "jsfp_upd_wd")
    a.shli(R_TMP2, J_S0, 2)
    a.addl(R_TMP2, R_TMP2, JIT_FP_RD_BASE)
    a.ld32_cms(R_TMP, R_TMP2)
    a.andl(J_W0, R_TMP, 0xFFFF)
    a.cmp(J_E2, J_W0)
    a.br_cc(CC_BE, "jsfp_upd_wd")
    a.andl(R_TMP, R_TMP, 0xFFFF0000)
    a.or_(R_TMP, R_TMP, J_E2)
    a.st32_cms(R_TMP2, R_TMP)

    # Update wr_p1[wd], SCORE[wd] = abs_c + 4, OFF_JIT_FP_MAX_RDY (if wd < 32)
    a.label("jsfp_upd_wd")
    a.cmpi(J_E4, 32)
    a.br_cc(CC_AE, "jsfp_done")
    a.shli(R_TMP2, J_E4, 2)
    a.addl(J_W1, R_TMP2, JIT_FP_RD_BASE)
    a.ld32_cms(R_TMP, J_W1)
    a.shri(J_W0, R_TMP, 16)
    a.cmp(J_E2, J_W0)
    a.br_cc(CC_BE, "jsfp_upd_score")
    a.andl(R_TMP, R_TMP, 0xFFFF)
    a.shli(J_W0, J_E2, 16)
    a.or_(R_TMP, R_TMP, J_W0)
    a.st32_cms(J_W1, R_TMP)
    a.label("jsfp_upd_score")
    a.addi(J_E1, J_E1, 4)                      # rdy = abs_c + 4 (Rule 11!)
    a.addl(J_W1, R_TMP2, JIT_FP_SCORE_BASE)
    a.ld32_cms(R_TMP, J_W1)
    a.cmp(J_E1, R_TMP)
    a.br_cc(CC_BE, "jsfp_upd_mr")
    a.st32_cms(J_W1, J_E1)
    a.label("jsfp_upd_mr")
    a.ld_state(R_TMP, OFF_JIT_FP_MAX_RDY)
    a.cmp(J_E1, R_TMP)
    a.br_cc(CC_BE, "jsfp_done")
    a.st_state(OFF_JIT_FP_MAX_RDY, J_E1)

    a.label("jsfp_done")
    a.pop(J_S1)
    a.pop(J_S0)
    a.pop(J_E5)
    a.pop(J_E4)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # Drop-In Tail-Call Scheduler Wrappers (ZERO memory args, ZERO frame overhead!)
    # =========================================================================

    # --- jit_sched_alu_rr(J_E3=op, J_E0=d, J_E1=x, J_E2=y) ---
    a.label("jit_sched_alu_rr")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.ori(J_W0, J_W0, 3)
    a.shli(J_W1, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.or_(J_W1, J_W1, J_E2)                    # regs
    a.mov(J_E2, 63)                            # aflags = 0
    a.cmpl(J_E3, 0x170)                        # cmp writes flags!
    a.br_cc(CC_NE, "jsarr_go")
    a.addi(J_E2, 63, SAFL_WRITES_FLAGS)
    a.label("jsarr_go")
    a.mov(J_E3, J_W1)                          # J_E3 = regs
    a.mov(J_E1, 63)                            # J_E1 = SKIND_ALU_FLEX (0)
    a.br("jit_sched_place")

    # --- jit_sched_alu0_only_rr(J_E3=op, J_E0=d, J_E1=x, J_E2=y) ---
    # Strictly pins ALU0-only ops (e.g. TM5800 EXT8 0x0C8 zext8/sext8) to ALU0!
    a.label("jit_sched_alu0_only_rr")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.ori(J_W0, J_W0, 3)                       # k=3 (32-bit)
    a.shli(J_E3, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_E3, J_E3, R_TMP)
    a.or_(J_E3, J_E3, J_E2)                    # J_E3 = regs
    a.addi(J_E2, 63, SAFL_ALU0_ONLY)           # J_E2 = SAFL_ALU0_ONLY
    a.mov(J_E1, 63)                            # J_E1 = SKIND_ALU_FLEX (0)
    a.br("jit_sched_place")

    # --- jit_sched_alu_imm(J_E3=op, J_E0=d, J_E1=x, J_E2=imm8) ---
    a.label("jit_sched_alu_imm")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.andl(R_TMP, J_E2, 0xFF)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(J_W1, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.ori(J_W1, J_W1, 63)                      # regs (y = 63)
    a.mov(J_E2, 63)                            # aflags = 0
    a.cmpl(J_E3, 0x163)                        # testi
    a.br_cc(CC_E, "jsai_fl")
    a.cmpl(J_E3, 0x173)                        # cmpi / subi.c
    a.br_cc(CC_NE, "jsai_go")
    a.label("jsai_fl")
    a.addi(J_E2, 63, SAFL_WRITES_FLAGS)
    a.label("jsai_go")
    a.mov(J_E3, J_W1)                          # J_E3 = regs
    a.mov(J_E1, 63)                            # J_E1 = SKIND_ALU_FLEX (0)
    a.br("jit_sched_place")

    # --- jit_sched_alu0_lit(J_E3=op, J_E0=d, J_E1=x, J_E2=lit32) ---
    a.label("jit_sched_alu0_lit")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.mov(J_W1, J_E2)                          # J_W1 = lit32
    a.shli(J_E0, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_E0, J_E0, R_TMP)
    a.ori(J_E0, J_E0, 63)                      # regs in J_E0
    a.mov(J_E2, 63)                            # aflags = 0
    a.cmpl(J_E3, 0x1E3)                        # testl
    a.br_cc(CC_E, "jsal_fl")
    a.cmpl(J_E3, 0x1F3)                        # cmpl
    a.br_cc(CC_NE, "jsal_go")
    a.label("jsal_fl")
    a.addi(J_E2, 63, SAFL_WRITES_FLAGS)
    a.label("jsal_go")
    a.mov(J_E3, J_E0)                          # J_E3 = regs
    a.addi(J_E1, 63, SKIND_ALU0_LIT)           # J_E1 = SKIND_ALU0_LIT (1)
    a.br("jit_sched_place")

    # --- jit_sched_alu1_rr(J_E3=op, J_E0=d, J_E1=x, J_E2=y) ---
    a.label("jit_sched_alu1_rr")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.ori(J_W0, J_W0, 3)
    a.shli(R_TMP2, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.or_(R_TMP2, R_TMP2, J_E2)                # R_TMP2 = regs
    a.mov(J_E2, 63)                            # J_E2 = aflags (0)
    a.cmpl(J_E3, 0x188)                        # ASEL* (0x188..0x1F8) reads native flags!
    a.br_cc(CC_B, "jsa1r_go")
    a.addi(J_E2, 63, SAFL_READS_FLAGS)
    a.label("jsa1r_go")
    a.mov(J_E3, R_TMP2)                        # J_E3 = regs
    a.addi(J_E1, 63, SKIND_ALU1_ONLY)          # J_E1 = SKIND_ALU1_ONLY (2)
    a.br("jit_sched_place")

    # --- jit_sched_alu1_imm(J_E3=op, J_E0=d, J_E1=x, J_E2=imm8) ---
    a.label("jit_sched_alu1_imm")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.andl(R_TMP, J_E2, 0xFF)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP2, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, 63)                  # R_TMP2 = regs
    a.mov(J_E2, 63)                            # J_E2 = aflags (0)
    a.cmpl(J_E3, 0x188)                        # ASEL* imm (0x19B/0x1AB/0x1BB/0x1EB/0x1FB) reads native flags!
    a.br_cc(CC_B, "jsa1i_go")
    a.addi(J_E2, 63, SAFL_READS_FLAGS)
    a.label("jsa1i_go")
    a.mov(J_E3, R_TMP2)                        # J_E3 = regs
    a.addi(J_E1, 63, SKIND_ALU1_ONLY)          # J_E1 = SKIND_ALU1_ONLY (2)
    a.br("jit_sched_place")

    # --- jit_sched_lsu(J_E3=op, J_E0=d, J_E1=x, J_E2=y, J_S0=k) ---
    a.label("jit_sched_lsu")
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.andi(R_TMP, J_S0, 3)
    a.or_(J_W0, J_W0, R_TMP)
    # Classify load (0x40/0x50) vs store (0x44): selector fields are NOT registers!
    a.cmpi(J_E3, 0x44)
    a.br_cc(CC_E, "jslsu_store")
    # Load: dst = J_E0, src1 = 63 (selector x is NOT a reg!), src2 = J_E2 (addr)
    a.shli(J_W1, J_E0, 16)
    a.orl(J_W1, J_W1, 63 << 8)
    a.or_(J_W1, J_W1, J_E2)
    # Real-silicon Rule 9: enforce >=2 intervening molecules after ANY RAM store before ANY RAM load!
    a.addi(R_TMP2, 63, SAFL_IS_LD_CMS)
    a.addi(J_E1, 63, SKIND_LSU_LD)
    a.mov(J_E3, J_W1)
    a.mov(J_E2, R_TMP2)
    a.br("jit_sched_place")
    a.label("jslsu_store")
    # Store: dst = 63 (selector d is NOT a reg!), src1 = J_E1 (val), src2 = J_E2 (addr)
    a.movl(J_W1, 63 << 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.or_(J_W1, J_W1, J_E2)
    a.addi(R_TMP2, 63, SAFL_IS_ST_CMS)
    a.addi(J_E1, 63, SKIND_LSU_ST)
    a.mov(J_E3, J_W1)
    a.mov(J_E2, R_TMP2)
    a.br("jit_sched_place")

    # --- jit_sched_lsu_hwt(J_E3=op, J_E0=d, J_E1=x, J_E2=y, J_S0=k, J_W1=patch_ptr) ---
    # Schedules a trapping TM5800 HW-TLB ld*_guest_va / st*_guest_va inside JIT_SCHED_SLOTS
    # WITHOUT flushing the 4-wide VLIW window! Records exact lsu_native_pc into [patch_ptr]!
    a.label("jit_sched_lsu_hwt")
    a.movl(R_TMP, JIT_SCHED_ARG + OFF_SA_PATCH)
    a.st32_cms(R_TMP, J_W1)
    a.shli(J_W0, J_E3, 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E2, 2)
    a.or_(J_W0, J_W0, R_TMP)
    a.andi(R_TMP, J_S0, 3)
    a.or_(J_W0, J_W0, R_TMP)
    a.cmpi(J_E3, 0x44)
    a.br_cc(CC_E, "jslsu_hwt_store")
    a.shli(J_W1, J_E0, 16)
    a.orl(J_W1, J_W1, 63 << 8)
    a.or_(J_W1, J_W1, J_E2)
    a.movl(J_E2, SAFL_IS_LD_CMS | SAFL_HAS_PATCH_BR | SAFL_SOLO_LSU)
    a.addi(J_E1, 63, SKIND_LSU_LD)
    a.mov(J_E3, J_W1)
    a.br("jit_sched_place")
    a.label("jslsu_hwt_store")
    a.movl(J_W1, 63 << 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W1, J_W1, R_TMP)
    a.or_(J_W1, J_W1, J_E2)
    # Per Quirk 1.5 VAIO Probe 4: d=56/40 -> x=48 has NO dist>=3 stall on TM5800 silicon (do NOT
    # set SAFL_IS_ST_CMS!). Keep SAFL_IS_LD_CMS so d=12 CMS stores still drain >=3 before trapping ST!
    # When d==40 (hardware-gated speculative store), set SAFL_SPEC_ST so it is NEVER emitted with CMIT=1!
    a.movl(J_E2, SAFL_IS_LD_CMS | SAFL_HAS_PATCH_BR | SAFL_SOLO_LSU)
    a.cmpi(J_E0, 40)
    a.br_cc(CC_NE, "jslsu_hwt_st_go")
    a.orl(J_E2, J_E2, SAFL_SPEC_ST)
    a.label("jslsu_hwt_st_go")
    a.addi(J_E1, 63, SKIND_LSU_ST)
    a.mov(J_E3, J_W1)
    a.br("jit_sched_place")

    # --- jit_sched_br(J_E3=prefix, J_E2=target, J_E0=patch_ptr, J_E1=extra_flags) ---
    a.label("jit_sched_br")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.shri(R_TMP, J_E3, 29)
    a.cmpi(R_TMP, 5)
    a.br_cc(CC_NE, "jsbr_nocond")
    a.ori(J_E1, J_E1, SAFL_READS_FLAGS)
    a.label("jsbr_nocond")
    a.testi(J_E1, SAFL_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsbr_nopatch")
    a.movl(R_TMP, JIT_SCHED_ARG + OFF_SA_PATCH)
    a.st32_cms(R_TMP, J_E0)
    a.label("jsbr_nopatch")
    a.mov(J_E2, J_E1)                          # J_E2 = aflags
    a.addi(J_E1, 63, SKIND_BRU)                # J_E1 = SKIND_BRU
    a.movl(J_E3, (63 << 16) | (63 << 8) | 63)  # J_E3 = regs (none)
    a.br("jit_sched_place")

    # --- jit_sched_br_paired(J_E3=prefix, J_E2=target, J_E0=patch_ptr, J_E1=extra_flags,
    #                         J_W0=paired_alu, J_W1=paired_regs) ---
    a.label("jit_sched_br_paired")
    a.shri(R_TMP2, J_E2, 3)
    a.andl(R_TMP2, R_TMP2, 0x7FFFFF)
    a.or_(R_TMP2, R_TMP2, J_E3)                # bru word
    a.ori(J_E1, J_E1, SAFL_HAS_PAIRED_ALU)
    a.shri(R_TMP, J_E3, 29)
    a.cmpi(R_TMP, 5)
    a.br_cc(CC_NE, "jsbp_nocond")
    a.ori(J_E1, J_E1, SAFL_READS_FLAGS)
    a.label("jsbp_nocond")
    a.testi(J_E1, SAFL_HAS_PATCH_BR)
    a.br_cc(CC_E, "jsbp_nopatch")
    a.movl(R_TMP, JIT_SCHED_ARG + OFF_SA_PATCH)
    a.st32_cms(R_TMP, J_E0)
    a.label("jsbp_nopatch")
    a.mov(J_E3, J_W1)                          # J_E3 = paired_regs
    a.mov(J_W1, J_W0)                          # J_W1 = paired_alu
    a.mov(J_W0, R_TMP2)                        # J_W0 = bru word
    a.mov(J_E2, J_E1)                          # J_E2 = aflags
    a.addi(J_E1, 63, SKIND_BRU)                # J_E1 = SKIND_BRU
    a.br("jit_sched_place")

    # --- jit_sched_add_imm(J_E0=d, J_E1=x, J_E2=simm32) ---
    a.label("jit_sched_add_imm")
    a.cmpi(J_E2, -128)
    a.br_cc(CC_L, "jsai_lit")
    a.cmpi(J_E2, 127)
    a.br_cc(CC_LE, "jsai_small")
    a.label("jsai_lit")
    a.movl(J_E3, 0x183)                        # addl
    a.br("jit_sched_alu0_lit")
    a.label("jsai_small")
    a.movl(J_E3, 0x103)                        # addi
    a.br("jit_sched_alu_imm")

    # --- jit_sched_find_lsu_slot(J_E0 = start_cyc) -> J_E0 = first free LSU slot >= start_cyc ---
    # Preserves J_E4, J_E5, J_S0, J_S1! Uses J_W0, J_W1, R_TMP, R_TMP2.
    a.label("jit_sched_find_lsu_slot")
    a.push_lr(J_LR)
    a.label("jsfls_lp")
    a.addi(J_W0, J_E0, -JIT_SCHED_BASE_CYC)
    a.call("jit_sched_ensure_slot")
    a.shli(J_W1, J_W0, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP, R_TMP)
    a.testl(R_TMP, SLF_HAS_LSU | SLF_NO_128 | SLF_SOLO_LSU)
    a.br_cc(CC_E, "jsfls_ok")
    a.addi(J_E0, J_E0, 1)
    a.br("jsfls_lp")
    a.label("jsfls_ok")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_sched_add_imm_ea(J_E0=d, J_E1=x, J_E2=simm): hoistable pure-scratch EA calc! ---
    # Same as jit_sched_add_imm, but sets SAFL_HOIST_EA so EA computation hoists before
    # prior HW-TLB LSUs (bounded by OFF_SH_BR_BARRIER), eliminating lsu_delay=2 NOPs!
    a.label("jit_sched_add_imm_ea")
    a.cmpi(J_E2, -128)
    a.br_cc(CC_L, "jsaie_lit")
    a.cmpi(J_E2, 127)
    a.br_cc(CC_LE, "jsaie_small")
    a.label("jsaie_lit")
    a.movl(J_W0, 0x183 << 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.mov(J_W1, J_E2)
    a.shli(J_E3, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_E3, J_E3, R_TMP)
    a.ori(J_E3, J_E3, 63)
    a.addi(J_E2, 63, SAFL_HOIST_EA)
    a.addi(J_E1, 63, SKIND_ALU0_LIT)
    a.br("jit_sched_place")
    a.label("jsaie_small")
    a.movl(J_W0, 0x103 << 20)
    a.shli(R_TMP, J_E0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.andl(R_TMP, J_E2, 0xFF)
    a.or_(J_W0, J_W0, R_TMP)
    a.shli(J_E3, J_E0, 16)
    a.shli(R_TMP, J_E1, 8)
    a.or_(J_E3, J_E3, R_TMP)
    a.ori(J_E3, J_E3, 63)
    a.addi(J_E2, 63, SAFL_HOIST_EA)
    a.addi(J_E1, 63, SKIND_ALU_FLEX)
    a.br("jit_sched_place")


# =============================================================================
# 3. Canonical Codegen Helpers (Shared by BOTH RV32I and RV32C Decoders!)
# =============================================================================

def _emit_jit_codegen_helpers(
    a: RV32Asm,
    syms: _JitTargetTable,
    *,
    debug_vga: bool = False,
    vga_sel: int = 25,
    enable_hw_tlb: bool = False,
) -> None:
    """Emit canonical codegen subroutines:
      - `jcg_alu_imm`: J_OP=funct3 (0=add,2=slt,3=sltu,4=xor,6=or,7=and), J_RD, J_RS1, J_IMM
      - `jcg_shift_imm`: J_OP=tm5_alu1_op (0x093=shli, 0x09B=shri, 0x08B=srai), J_RD, J_RS1, J_IMM=shamt
      - `jcg_alu_rr`: J_OP=code (0..9), J_RD, J_RS1, J_RS2
      - `jcg_load`: J_OP=funct3 (0=lb,1=lh,2=lw,4=lbu,5=lhu), J_RD, J_RS1, J_IMM
      - `jcg_store`: J_OP=funct3 (0=sb,1=sh,2=sw), J_RS1, J_RS2, J_IMM
      - `jcg_branch`: J_OP=tm5_cc, J_RS1, J_RS2, J_IMM=branch_offset (terminator!)
      - `jcg_jal`: J_RD, J_IMM=jump_offset (terminator!)
      - `jcg_jalr`: J_RD, J_RS1, J_IMM=offset (terminator!)
    """

    # --- Helper: queue a stub entry (32 bytes at J_STUB_PTR, increments J_STUB_PTR/J_STUB_CNT) ---
    # Caller fills J_STUB_PTR + 0..28 directly or via `jcg_alloc_stub` -> returns slot ptr in J_S0.
    a.label("jcg_alloc_stub")
    a.mov(J_S0, J_STUB_PTR)
    a.addi(J_STUB_PTR, J_STUB_PTR, JIT_STUB_STRIDE)
    a.addi(J_STUB_CNT, J_STUB_CNT, 1)
    # Zero br_addr2 (+8) by default; in HW-TLB mode also zero br_addr1 (+0) and lsu_pc (+12)
    if enable_hw_tlb:
        a.st32_cms(J_S0, 63)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, 63)
    if enable_hw_tlb:
        a.addi(R_TMP, J_S0, 12)
        a.st32_cms(R_TMP, 63)
    a.ret()

    # =========================================================================
    # jcg_alu_imm: J_OP=f3 (0=addi,2=slti,3=sltiu,4=xori,6=ori,7=andi), J_RD, J_RS1, J_IMM
    # =========================================================================
    a.label("jcg_alu_imm")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcg_ret_immediate")
    a.push_lr(J_LR)
    # Map rs1 -> host reg J_E4, rd -> host reg J_E5 (ALL 31 GPRs hardware-pinned!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)                 # J_E4 = host_rs1
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)                 # J_E5 = host_rd

    # Dispatch on J_OP
    a.cmpi(J_OP, 0)                   # ADDI (preserves/propagates 4B & 2B alignment when imm is aligned!)
    a.br_cc(CC_NE, "jai_not_add")
    # Preserve JIT_SP_CACHE across `addi sp, sp, simm` (x2 = r2) by shifting OFF_JIT_SP_DELTA!
    a.mov(R_TMP, 63)
    a.cmpi(J_RD, 2)
    a.br_cc(CC_NE, "jai_add_sp_saved")
    a.cmpi(J_RS1, 2)
    a.br_cc(CC_NE, "jai_add_sp_saved")
    a.ld_state(R_TMP, OFF_JIT_SP_CNT)
    a.label("jai_add_sp_saved")
    a.push(R_TMP)
    a.mov(J_E0, J_E4)
    a.call("jit_align_get_host")      # J_E0 = old alignment bits of host_rs1 (3 for r63/zero!)
    a.push(J_E0)
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_sched_add_imm")
    a.pop(J_E1)                       # old alignment bits of host_rs1
    a.pop(R_TMP)                      # saved SP_CNT (non-zero iff `addi sp, sp, simm` with live SP cache!)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jai_add_al_chk")
    a.st_state(OFF_JIT_SP_CNT, R_TMP, tmp=R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_SP_DELTA)
    a.add(R_TMP, R_TMP, J_IMM)
    a.st_state(OFF_JIT_SP_DELTA, R_TMP, tmp=R_TMP2)
    a.label("jai_add_al_chk")
    a.testi(J_IMM, 1)
    a.br_cc(CC_NE, "jai_store")       # odd imm -> unaligned
    a.testi(J_IMM, 2)
    a.br_cc(CC_E, "jai_add_al_set")
    a.andi(J_E1, J_E1, 1)             # imm % 4 == 2 -> keep only 2B alignment
    a.label("jai_add_al_set")
    a.mov(J_E0, J_E5)
    a.call("jit_align_set_host")
    a.br("jai_store")

    a.label("jai_not_add")
    a.cmpi(J_OP, 7)                   # ANDI
    a.br_cc(CC_NE, "jai_not_and")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.cmpi(J_IMM, -128)
    a.br_cc(CC_L, "jai_andl")
    a.cmpi(J_IMM, 127)
    a.br_cc(CC_LE, "jai_andi")
    a.label("jai_andl")
    a.movl(J_E3, 0x1A3)               # andl
    a.call("jit_sched_alu0_lit")
    a.br("jai_store")
    a.label("jai_andi")
    a.movl(J_E3, 0x123)               # andi
    a.call("jit_sched_alu_imm")
    a.br("jai_store")

    a.label("jai_not_and")
    a.cmpi(J_OP, 6)                   # ORI
    a.br_cc(CC_NE, "jai_not_or")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_L, "jai_orl")
    a.cmpi(J_IMM, 127)
    a.br_cc(CC_LE, "jai_ori")
    a.label("jai_orl")
    a.movl(J_E3, 0x1BB)               # orl
    a.call("jit_sched_alu0_lit")
    a.br("jai_store")
    a.label("jai_ori")
    a.movl(J_E3, 0x13B)               # ori
    a.call("jit_sched_alu_imm")
    a.br("jai_store")

    a.label("jai_not_or")
    a.cmpi(J_OP, 4)                   # XORI -> native 1-atom xori (0x11B) or xorl (0x19B)!
    a.br_cc(CC_NE, "jai_slt")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.cmpi(J_IMM, -128)
    a.br_cc(CC_L, "jai_xorl")
    a.cmpi(J_IMM, 127)
    a.br_cc(CC_LE, "jai_xori")
    a.label("jai_xorl")
    a.movl(J_E3, 0x19B)               # xorl (ALU0 lit, verified in stock CMS 4.3.0#7!)
    a.call("jit_sched_alu0_lit")
    a.br("jai_store")
    a.label("jai_xori")
    a.movl(J_E3, 0x11B)               # xori (flex ALU0/ALU1, verified in stock CMS 4.3.0#7!)
    a.call("jit_sched_alu_imm")
    a.br("jai_store")

    a.label("jai_slt")
    # Branchless 100% scheduled TM5800 ASEL* for SLTI (J_OP==2) / SLTIU (J_OP==3)!
    # Zero branches, zero scheduler flushes: addi R_TMP, 63, 1; cmpi/cmpl rs1, imm; ASELL/ASELB dst, R_TMP, 0
    a.call("jit_alloc_ea_reg")        # J_E0 = shadowed r38..r40 (HW-TLB handlers clobber R_TMP!)
    a.mov(J_S1, J_E0)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)
    a.movl(J_E3, 0x103)               # addi one, 0, 1 (packs in parallel with cmp!)
    a.call("jit_sched_alu_imm")
    a.addi(J_E0, 63, 62)              # d = 62 (flags)
    a.mov(J_E1, J_E4)                 # x = host_rs1
    a.mov(J_E2, J_IMM)
    a.cmpi(J_IMM, -128)
    a.br_cc(CC_L, "jai_cmpl")
    a.cmpi(J_IMM, 127)
    a.br_cc(CC_LE, "jai_cmpi")
    a.label("jai_cmpl")
    a.movl(J_E3, 0x1F3)               # cmpl
    a.call("jit_sched_alu0_lit")
    a.br("jai_slt_sel")
    a.label("jai_cmpi")
    a.movl(J_E3, 0x173)               # cmpi
    a.call("jit_sched_alu_imm")
    a.label("jai_slt_sel")
    a.mov(J_E0, J_E5)                 # d = host_rd
    a.mov(J_E1, J_S1)                 # x = 1 (selected when L / B)
    a.mov(J_E2, 63)                   # imm = 0 (selected when GE / AE)
    a.movl(J_E3, 0x1EB)               # ASELL (signed <)
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jai_slt_do")
    a.movl(J_E3, 0x19B)               # ASELB (unsigned <)
    a.label("jai_slt_do")
    a.call("jit_sched_alu1_imm")      # ALU1 ASEL*, SAFL_READS_FLAGS!

    a.label("jai_store")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jcg_ret_immediate")
    a.ret()

    # =========================================================================
    # jcg_shift_imm: J_OP=alu1_op (0x093/0x09B/0x08B), J_RD, J_RS1, J_IMM=shamt
    # =========================================================================
    a.label("jcg_shift_imm")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcg_ret_immediate")
    a.push_lr(J_LR)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E4)
    a.andi(J_E2, J_IMM, 31)
    a.mov(J_E3, J_OP)                 # 0x093 shli / 0x09B shri / 0x08B srai
    a.call("jit_sched_alu1_imm")      # STRICTLY ALU1 (Rule 1)!
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # jcg_alu_rr: J_OP = (0=add,1=sll,2=slt,3=sltu,4=xor,5=srl,6=or,7=and,8=sub,9=sra)
    # =========================================================================
    a.label("jcg_alu_rr")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcg_ret_immediate")
    a.push_lr(J_LR)
    # Map rs1 -> J_E4, rs2 -> J_E5, rd -> J_S0 (ALL 31 GPRs hardware-pinned!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_S0, J_E0)

    # Simple flex ALU0/ALU1 reg-reg ops: ADD(0), SUB(8), XOR(4), OR(6), AND(7)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_NE, "jarr_not_add")
    a.movl(J_E3, 0x100)
    a.br("jarr_emit_alu0")
    a.label("jarr_not_add")
    a.cmpi(J_OP, 8)
    a.br_cc(CC_NE, "jarr_not_sub")
    a.movl(J_E3, 0x130)
    a.br("jarr_emit_alu0")
    a.label("jarr_not_sub")
    a.cmpi(J_OP, 4)
    a.br_cc(CC_NE, "jarr_not_xor")
    a.movl(J_E3, 0x118)
    a.br("jarr_emit_alu0")
    a.label("jarr_not_xor")
    a.cmpi(J_OP, 6)
    a.br_cc(CC_NE, "jarr_not_or")
    a.movl(J_E3, 0x138)
    a.br("jarr_emit_alu0")
    a.label("jarr_not_or")
    a.cmpi(J_OP, 7)
    a.br_cc(CC_NE, "jarr_not_and")
    a.movl(J_E3, 0x120)
    a.label("jarr_emit_alu0")
    a.mov(J_E0, J_S0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.call("jit_sched_alu_rr")
    a.br("jarr_store")

    a.label("jarr_not_and")
    # Variable shifts (Rule 1 & Rule 2): ALU1 0x07B pre-encode + ALU1 0x090/0x098/0x088!
    a.cmpi(J_OP, 1)                   # SLL: mode=0x0B, op=0x090
    a.br_cc(CC_NE, "jarr_not_sll")
    a.addi(J_E2, 63, 0x0B)
    a.movl(J_S1, 0x090)
    a.br("jarr_emit_vshift")
    a.label("jarr_not_sll")
    a.cmpi(J_OP, 5)                   # SRL: mode=0x0F, op=0x098
    a.br_cc(CC_NE, "jarr_not_srl")
    a.addi(J_E2, 63, 0x0F)
    a.movl(J_S1, 0x098)
    a.br("jarr_emit_vshift")
    a.label("jarr_not_srl")
    a.cmpi(J_OP, 9)                   # SRA: mode=0x07, op=0x088
    a.br_cc(CC_NE, "jarr_slt")
    a.addi(J_E2, 63, 0x07)
    a.movl(J_S1, 0x088)
    a.label("jarr_emit_vshift")
    # Step 1: ALU1 0x07B ctrl, host_rs2, mode
    a.call("jit_alloc_ea_reg")        # J_E0 = shadowed r38..r40 (HW-TLB handlers clobber R_TMP!)
    a.push(J_E0)
    a.mov(J_E1, J_E5)
    a.movl(J_E3, 0x07B)
    a.call("jit_sched_alu1_imm")
    # Step 2: ALU1 (0x090/0x098/0x088) dst, host_rs1, ctrl
    a.mov(J_E0, J_S0)
    a.mov(J_E1, J_E4)
    a.pop(J_E2)
    a.mov(J_E3, J_S1)
    a.call("jit_sched_alu1_rr")
    a.br("jarr_store")

    a.label("jarr_slt")
    # Branchless 2-atom TM5800 ASEL* for SLT (J_OP==2) / SLTU (J_OP==3)!
    # cmp 62, rs2, rs1; ASELLE/ASELBE dst, r63, 1 -> (0 if rs2 <= rs1 else 1) == (1 if rs1 < rs2 else 0)!
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E5)                 # x = host_rs2
    a.mov(J_E2, J_E4)                 # y = host_rs1
    a.movl(J_E3, 0x170)               # cmp rs2, rs1
    a.call("jit_sched_alu_rr")
    a.mov(J_E0, J_S0)                 # d = host_rd
    a.addi(J_E1, 63, 63)              # x = r63 (0 when rs2 <= rs1)
    a.addi(J_E2, 63, 1)               # imm = 1 (when rs2 > rs1, i.e. rs1 < rs2)
    a.movl(J_E3, 0x1FB)               # ASELLE (signed <=)
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jarr_slt_do")
    a.movl(J_E3, 0x1BB)               # ASELBE (unsigned <=)
    a.label("jarr_slt_do")
    a.call("jit_sched_alu1_imm")      # ALU1 ASEL*, SAFL_READS_FLAGS!

    a.label("jarr_store")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # jcg_muldiv: Native inline RV32M (MUL/MULH/MULHSU/MULHU + DIV/DIVU/REM/REMU)
    # Inputs: J_OP = funct3 (0..7), J_RD, J_RS1, J_RS2
    #   - MUL/MULH/MULHU: 14 inline bundles using MMX IMULS (0x860) / IMULUS (0x868)
    #     via on-chip local5[8..9] + w16..w18 with exact stock CMS 4.3.0#7 latencies
    #     (lsu_delay=2, FILD->IMUL=2, IMUL->FIST=5).
    #   - MULHSU: 15 inline bundles (computes (rs1>>s 31)&rs2 inside IMULUS latency slots).
    #   - DIV/DIVU/REM/REMU: 4 inline bundles calling leaf `hw_div*` (SHLD|CATNE20),
    #     preserving ALL 31 pinned RV32 GPRs with zero JIT exit and zero reg sync!
    # =========================================================================
    a.label("jcg_muldiv")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcg_ret_immediate")
    a.push_lr(J_LR)
    # Map rs1 -> J_E4, rs2 -> J_E5, rd -> J_S0 (ALL 31 GPRs hardware-pinned!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_S0, J_E0)

    a.cmpi(J_OP, 4)
    a.br_cc(CC_AE, "jmd_divrem")

    # --- 2-Way Pipelined Scheduled Hardware MMX Multiply (MUL=0, MULH=1, MULHU=3) ---
    # Schedules ST.local(8/9) -> FILD(wA/wB) -> IMUL(64b form=2) -> FIST(8) -> LDR(8/9) directly
    # inside JIT_SCHED_SLOTS with ZERO jit_sched_flush and 2 alternating MMX register pairs
    # (w30/w31 and w28/w29), overlapping consecutive MULs down to ~6-7 cycles/MUL!
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jmd_flushed_mul")
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jmd_flushed_mul")

    # Commit a window that is full of multiplies, and ensure >= 20 slots headroom in the 128-slot VLIW window for 7 MUL atoms
    if enable_hw_tlb:
        a.call("jit_sched_win_sync")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MUL_N)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, JIT_SCHED_MUL_MAX)
        a.br_cc(CC_AE, "jmd_sc_new_win")
    a.movl(J_W0, JIT_SCHED_HDR)
    a.ld32_cms(R_TMP, J_W0)                    # MAX_CYC
    a.cmpi(R_TMP, JIT_SCHED_BASE_CYC + JIT_SCHED_SOFT_LIMIT - 20)
    a.br_cc(CC_B, "jmd_sc_room_ok")
    a.label("jmd_sc_new_win")
    a.addi(J_E0, 63, 2)                        # drain_mode=2: drain lsu_delay=2 before ST.local!
    a.call("jit_sched_flush")
    a.label("jmd_sc_room_ok")
    if enable_hw_tlb:
        # The whole sequence runs with CMIT=0 (QUIRKS 5.5): local5 stores forward to FILD.local/LDR.local and are redone
        # after a ROLLBK. x28..x31 are not shadowed, so their product goes through an EA scratch register.
        a.push(63)                             # [SP] = real host_rd when J_S0 is a scratch, else 0
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jmd_sc_spec_done")
        a.movl(R_TMP2, JIT_SCHED_HDR + OFF_SH_SPEC_PC)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "jmd_sc_latched")
        a.st32_cms(R_TMP2, J_PC)
        a.label("jmd_sc_latched")
        a.call("jit_sched_win_sync")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MUL_N)
        a.ld32_cms(R_TMP2, R_TMP)
        a.addi(R_TMP2, R_TMP2, 1)
        a.st32_cms(R_TMP, R_TMP2)
        a.cmpi(J_S0, 48)
        a.br_cc(CC_B, "jmd_sc_spec_done")
        a.st32_cms(R_SP, J_S0)
        a.call("jit_alloc_ea_reg")
        a.mov(J_S0, J_E0)
        a.label("jmd_sc_spec_done")

    # Compute rdy_a = max(wr[rs1]+3, ld[rs1]+3, BR_BARRIER) -> push; rdy_b -> push
    a.movl(J_W0, JIT_SCHED_HDR)
    a.addi(R_TMP, J_W0, OFF_SH_BR_BARRIER)
    a.ld32_cms(J_E1, R_TMP)                    # BR_BARRIER
    # Also respect merge-label guard (OFF_SH_LAST_LSU == 17 -> min 18 for LSU: the code before the merge may end in a write of rs1/rs2)
    a.addi(R_TMP, J_W0, OFF_SH_LAST_LSU)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, JIT_SCHED_BASE_CYC + 1)
    a.br_cc(CC_NE, "jmd_sc_ra")
    a.cmpi(J_E1, JIT_SCHED_BASE_CYC + 2)
    a.br_cc(CC_AE, "jmd_sc_ra")
    a.addi(J_E1, 63, JIT_SCHED_BASE_CYC + 2)
    a.label("jmd_sc_ra")
    a.mov(J_E2, J_E1)                          # rdy_a
    a.shli(R_TMP, J_E4, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.ld32_cms(R_TMP2, R_TMP)
    a.andl(R_TMP, R_TMP2, 0x3FF)               # wr[rs1]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_ra_ld")
    a.addi(R_TMP, R_TMP, 3)
    a.cmp(R_TMP, J_E2)
    a.br_cc(CC_BE, "jmd_sc_ra_ld")
    a.mov(J_E2, R_TMP)
    a.label("jmd_sc_ra_ld")
    a.shri(R_TMP, R_TMP2, 20)
    a.andl(R_TMP, R_TMP, 0x3FF)                # ld[rs1]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_rb")
    a.addi(R_TMP, R_TMP, 3)
    a.cmp(R_TMP, J_E2)
    a.br_cc(CC_BE, "jmd_sc_rb")
    a.mov(J_E2, R_TMP)

    a.label("jmd_sc_rb")
    a.mov(J_E3, J_E1)                          # rdy_b
    a.shli(R_TMP, J_E5, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.ld32_cms(R_TMP2, R_TMP)
    a.andl(R_TMP, R_TMP2, 0x3FF)               # wr[rs2]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_rb_ld")
    a.addi(R_TMP, R_TMP, 3)
    a.cmp(R_TMP, J_E3)
    a.br_cc(CC_BE, "jmd_sc_rb_ld")
    a.mov(J_E3, R_TMP)
    a.label("jmd_sc_rb_ld")
    a.shri(R_TMP, R_TMP2, 20)
    a.andl(R_TMP, R_TMP, 0x3FF)                # ld[rs2]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_have_rdy")
    a.addi(R_TMP, R_TMP, 3)
    a.cmp(R_TMP, J_E3)
    a.br_cc(CC_BE, "jmd_sc_have_rdy")
    a.mov(J_E3, R_TMP)

    a.label("jmd_sc_have_rdy")
    # Save (rdy_a, rdy_b) on stack; compute w_rdy_min = w_fist[pair] + 1 in J_S1!
    a.push(J_E2)                               # [SP+4] = rdy_a (after next push)
    a.push(J_E3)                               # [SP+0] = rdy_b
    a.movl(J_W0, JIT_SCHED_HDR)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_PAIR)
    a.ld32_cms(R_TMP, R_TMP)                   # pair (0 or 1)
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_W)
    a.ld32_cms(J_S1, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_w0")
    a.shri(J_S1, J_S1, 16)
    a.label("jmd_sc_w0")
    a.andl(J_S1, J_S1, 0xFFFF)
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jmd_sc_try_ov")
    a.addi(J_S1, J_S1, 1)                      # w_rdy_min = w_fist[pair] + 1

    # Try 2-way overlap strictly BEFORE prev_fist if prev_fist > 0!
    a.label("jmd_sc_try_ov")
    a.movl(J_W0, JIT_SCHED_HDR)
    a.addi(R_TMP, J_W0, OFF_SH_MMX_FIST)
    a.ld32_cms(R_TMP, R_TMP)                   # prev_fist
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_seq")
    # Overlap start = max(rdy_a, prev_free + 1)
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_FREE)
    a.ld32_cms(J_E0, R_TMP2)
    a.addi(J_E0, J_E0, 1)
    a.addi(R_TMP2, R_SP, 4)
    a.ld32_cms(R_TMP2, R_TMP2)                 # rdy_a
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ov0")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_ov0")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E1, J_E0)                          # c_st8
    a.addi(J_E0, J_E1, 1)
    a.ld32_cms(R_TMP2, R_SP)                   # rdy_b
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ov1")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_ov1")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E2, J_E0)                          # c_st9
    # c_f0 >= max(c_st8+2, c_st9+1, w_rdy_min)
    a.addi(J_E0, J_E1, 2)
    a.addi(R_TMP2, J_E2, 1)
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ov2w")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_ov2w")
    a.cmp(J_S1, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ov2")
    a.mov(J_E0, J_S1)
    a.label("jmd_sc_ov2")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E3, J_E0)                          # c_f0
    # c_f1 >= max(c_st9+2, c_f0+1, w_rdy_min)
    a.addi(J_E0, J_E2, 2)
    a.addi(R_TMP2, J_E3, 1)
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ov3w")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_ov3w")
    a.cmp(J_S1, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ov3")
    a.mov(J_E0, J_S1)
    a.label("jmd_sc_ov3")
    a.call("jit_sched_find_lsu_slot")          # J_E0 = c_f1
    # Check c_f1 < prev_fist!
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_FIST)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(J_E0, R_TMP)
    a.br_cc(CC_B, "jmd_sc_commit4")            # OVERLAP ACCEPTED!

    # Sequential placement after prev_ldr!
    a.label("jmd_sc_seq")
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_LDR)
    a.ld32_cms(J_E0, R_TMP)
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jmd_sc_seq_ra")
    a.addi(J_E0, J_E0, 1)
    a.label("jmd_sc_seq_ra")
    a.addi(R_TMP2, R_SP, 4)
    a.ld32_cms(R_TMP2, R_TMP2)                 # rdy_a
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_sq0")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_sq0")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E1, J_E0)                          # c_st8
    a.addi(J_E0, J_E1, 1)
    a.ld32_cms(R_TMP2, R_SP)                   # rdy_b
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_sq1")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_sq1")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E2, J_E0)                          # c_st9
    a.addi(J_E0, J_E1, 2)
    a.addi(R_TMP2, J_E2, 1)
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_sq2w")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_sq2w")
    a.cmp(J_S1, J_E0)
    a.br_cc(CC_BE, "jmd_sc_sq2")
    a.mov(J_E0, J_S1)
    a.label("jmd_sc_sq2")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E3, J_E0)                          # c_f0
    a.addi(J_E0, J_E2, 2)
    a.addi(R_TMP2, J_E3, 1)
    a.cmp(R_TMP2, J_E0)
    a.br_cc(CC_BE, "jmd_sc_sq3w")
    a.mov(J_E0, R_TMP2)
    a.label("jmd_sc_sq3w")
    a.cmp(J_S1, J_E0)
    a.br_cc(CC_BE, "jmd_sc_sq3")
    a.mov(J_E0, J_S1)
    a.label("jmd_sc_sq3")
    a.call("jit_sched_find_lsu_slot")          # J_E0 = c_f1

    # Commit ST8(J_E1), ST9(J_E2), FILD0(J_E3), FILD1(J_E0)!
    a.label("jmd_sc_commit4")
    a.pop(R_TMP)                               # discard rdy_b
    a.pop(R_TMP)                               # discard rdy_a
    a.push(J_E0)                               # save c_f1 on stack!
    # 1. ST.local [local5+8], host_rs1 at c_st8 (J_E1)
    a.addi(R_TMP, J_E1, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.movl(J_W0, (0x047 << 20) | (29 << 14) | 8)
    a.shli(R_TMP, J_E4, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.addi(R_TMP, J_W1, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, SLF_HAS_LSU)
    if enable_hw_tlb:
        a.movl(J_W0, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
        a.ld32_cms(J_W0, J_W0)
        a.cmpi(J_W0, 0)
        a.br_cc(CC_E, "jmd_sc_st8_c1")
        a.orl(R_TMP2, R_TMP2, SLF_CMIT0)       # the slots up to the LDR.local follow (see jit_sched_flush)
        a.label("jmd_sc_st8_c1")
    a.st32_cms(R_TMP, R_TMP2)
    # Update sb[rs1].rd = max(rd, c_st8)
    a.cmpi(J_E4, 62)
    a.br_cc(CC_AE, "jmd_sc_wr9")
    a.shli(J_W1, J_E4, 2)
    a.addl(J_W1, J_W1, JIT_SCHED_SB)
    a.ld32_cms(R_TMP2, J_W1)
    a.shri(R_TMP, R_TMP2, 10)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.cmp(J_E1, R_TMP)
    a.br_cc(CC_BE, "jmd_sc_wr9")
    a.andl(R_TMP2, R_TMP2, 0xFFF003FF)
    a.shli(R_TMP, J_E1, 10)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.st32_cms(J_W1, R_TMP2)

    # 2. ST.local [local5+9], host_rs2 at c_st9 (J_E2)
    a.label("jmd_sc_wr9")
    a.addi(R_TMP, J_E2, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.movl(J_W0, (0x047 << 20) | (29 << 14) | 9)
    a.shli(R_TMP, J_E5, 8)
    a.or_(J_W0, J_W0, R_TMP)
    a.addi(R_TMP, J_W1, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, SLF_HAS_LSU)
    a.st32_cms(R_TMP, R_TMP2)
    a.cmpi(J_E5, 62)
    a.br_cc(CC_AE, "jmd_sc_wrf")
    a.shli(J_W1, J_E5, 2)
    a.addl(J_W1, J_W1, JIT_SCHED_SB)
    a.ld32_cms(R_TMP2, J_W1)
    a.shri(R_TMP, R_TMP2, 10)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.cmp(J_E2, R_TMP)
    a.br_cc(CC_BE, "jmd_sc_wrf")
    a.andl(R_TMP2, R_TMP2, 0xFFF003FF)
    a.shli(R_TMP, J_E2, 10)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.st32_cms(J_W1, R_TMP2)

    # 3 & 4. FILD wA at c_f0 (J_E3) and FILD wB at c_f1 ([SP])
    a.label("jmd_sc_wrf")
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_PAIR)
    a.ld32_cms(J_S1, R_TMP)                    # J_S1 = pair (0 or 1)
    a.movl(J_W0, 0x08A79508)                   # FILD w30, [8]
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jmd_sc_f0_go")
    a.movl(J_W0, 0x08A71508)                   # FILD w28, [8]
    a.label("jmd_sc_f0_go")
    a.addi(R_TMP, J_E3, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.addi(R_TMP, J_W1, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, SLF_HAS_LSU)
    a.st32_cms(R_TMP, R_TMP2)

    a.ld32_cms(J_E1, R_SP)                     # c_f1
    a.movl(J_W0, 0x08A7D509)                   # FILD w31, [9]
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jmd_sc_f1_go")
    a.movl(J_W0, 0x08A75509)                   # FILD w29, [9]
    a.label("jmd_sc_f1_go")
    a.addi(R_TMP, J_E1, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.addi(R_TMP, J_W1, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, SLF_HAS_LSU)
    a.st32_cms(R_TMP, R_TMP2)

    # 5. Find c_imul >= c_f1 + 2 with !(fl & (ALU1|LSU|BRU|LIT|SOLO_LSU)) (64-bit form=2 ONLY!)
    a.addi(J_E0, J_E1, 2)
    a.label("jmd_sc_imul_lp")
    a.addi(J_W0, J_E0, -JIT_SCHED_BASE_CYC)
    a.call("jit_sched_ensure_slot")
    a.shli(J_W1, J_W0, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.testl(R_TMP2, SLF_HAS_ALU1 | SLF_HAS_LSU | SLF_HAS_BRU | SLF_HAS_LIT | SLF_SOLO_LSU)
    a.br_cc(CC_E, "jmd_sc_imul_ok")
    a.addi(J_E0, J_E0, 1)
    a.br("jmd_sc_imul_lp")
    a.label("jmd_sc_imul_ok")
    a.mov(J_E2, J_E0)                          # c_imul
    a.movl(J_W0, 0x86079E7F)                   # IMULS w30, w30, w31
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jmd_sc_im_op")
    a.movl(J_W0, 0x86071C77)                   # IMULS w28, w28, w29
    a.label("jmd_sc_im_op")
    a.cmpi(J_OP, 3)                            # MULHU -> IMULUS (bit 23 = 0x00800000!)
    a.br_cc(CC_NE, "jmd_sc_im_st")
    a.orl(J_W0, J_W0, 0x00800000)
    a.label("jmd_sc_im_st")
    a.addi(R_TMP, J_W1, OFF_SL_ALU1)
    a.st32_cms(R_TMP, J_W0)
    a.orl(R_TMP2, R_TMP2, SLF_HAS_ALU1 | SLF_NO_128)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.st32_cms(R_TMP, R_TMP2)

    # 6. FIST.local.64 [8], wA at c_fist >= max(c_imul + 5, prev_ldr + 1)
    a.addi(J_E0, J_E2, 5)
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_LDR)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_fist_find")
    a.addi(R_TMP, R_TMP, 1)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jmd_sc_fist_find")
    a.mov(J_E0, R_TMP)
    a.label("jmd_sc_fist_find")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E3, J_E0)                          # c_fist
    a.movl(J_W0, 0x08F75E08)                   # FIST [8], w30
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jmd_sc_fist_st")
    a.movl(J_W0, 0x08F75C08)                   # FIST [8], w28
    a.label("jmd_sc_fist_st")
    a.addi(R_TMP, J_E3, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.addi(R_TMP, J_W1, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, SLF_HAS_LSU)
    a.st32_cms(R_TMP, R_TMP2)

    # 7. LDR.local host_rd, [8 if MUL else 9] at c_ldr >= max(c_fist+1, wr[rd]+1, rd[rd], ld[rd]+3, BARRIER)
    a.addi(J_E0, J_E3, 1)
    a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_BARRIER)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jmd_sc_rd_sb")
    a.mov(J_E0, R_TMP)
    a.label("jmd_sc_rd_sb")
    a.shli(R_TMP, J_S0, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.ld32_cms(R_TMP2, R_TMP)
    a.andl(R_TMP, R_TMP2, 0x3FF)               # wr[rd]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_rd_rd")
    a.addi(R_TMP, R_TMP, 1)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jmd_sc_rd_rd")
    a.mov(J_E0, R_TMP)
    a.label("jmd_sc_rd_rd")
    a.shri(R_TMP, R_TMP2, 10)
    a.andl(R_TMP, R_TMP, 0x3FF)                # rd[rd]
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jmd_sc_rd_ld")
    a.mov(J_E0, R_TMP)
    a.label("jmd_sc_rd_ld")
    a.shri(R_TMP, R_TMP2, 20)
    a.andl(R_TMP, R_TMP, 0x3FF)                # ld[rd]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_ldr_find")
    a.addi(R_TMP, R_TMP, 3)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_BE, "jmd_sc_ldr_find")
    a.mov(J_E0, R_TMP)
    a.label("jmd_sc_ldr_find")
    a.call("jit_sched_find_lsu_slot")
    a.mov(J_E2, J_E0)                          # c_ldr
    a.movl(J_W0, (0x053 << 20) | (21 << 8) | 8)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "jmd_sc_ldr_slot")
    a.ori(J_W0, J_W0, 9)
    a.label("jmd_sc_ldr_slot")
    a.shli(R_TMP, J_S0, 14)
    a.or_(J_W0, J_W0, R_TMP)
    a.addi(R_TMP, J_E2, -JIT_SCHED_BASE_CYC)
    a.shli(J_W1, R_TMP, 5)
    a.addl(J_W1, J_W1, JIT_SCHED_SLOTS)
    a.addi(R_TMP, J_W1, OFF_SL_LSU)
    a.st32_cms(R_TMP, J_W0)
    a.addi(R_TMP, J_W1, OFF_SL_FLAGS)
    a.ld32_cms(R_TMP2, R_TMP)
    a.ori(R_TMP2, R_TMP2, SLF_HAS_LSU)
    a.st32_cms(R_TMP, R_TMP2)

    # Update sb[host_rd].wr = c_ldr (1-cycle ALU latency, 3-cycle LSU latency!)
    a.shli(J_W1, J_S0, 2)
    a.addl(J_W1, J_W1, JIT_SCHED_SB)
    a.ld32_cms(R_TMP2, J_W1)
    a.andl(R_TMP2, R_TMP2, 0xFFFFFC00)
    a.or_(R_TMP2, R_TMP2, J_E2)
    a.st32_cms(J_W1, R_TMP2)

    # Update header: MAX_CYC, MAX_WR_CYC, MMX_FREE = max(c_f1, old_prev_ldr), MMX_FIST = c_fist, MMX_LDR = c_ldr, MMX_W, PAIR ^= 1
    a.pop(J_E1)                                # c_f1
    a.movl(J_W0, JIT_SCHED_HDR)
    a.ld32_cms(R_TMP, J_W0)                    # MAX_CYC
    a.cmp(J_E2, R_TMP)
    a.br_cc(CC_BE, "jmd_sc_mw")
    a.st32_cms(J_W0, J_E2)
    a.label("jmd_sc_mw")
    a.addi(R_TMP2, J_W0, OFF_SH_MAX_WR_CYC)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmp(J_E2, R_TMP)
    a.br_cc(CC_BE, "jmd_sc_mmx_hdr")
    a.st32_cms(R_TMP2, J_E2)
    a.label("jmd_sc_mmx_hdr")
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_LDR)
    a.ld32_cms(R_TMP, R_TMP2)                  # old_prev_ldr
    a.st32_cms(R_TMP2, J_E2)                   # MMX_LDR = c_ldr
    a.cmp(R_TMP, J_E1)
    a.br_cc(CC_BE, "jmd_sc_free_st")
    a.mov(J_E1, R_TMP)                         # max(c_f1, old_prev_ldr)
    a.label("jmd_sc_free_st")
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_FREE)
    a.st32_cms(R_TMP2, J_E1)
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_FIST)
    a.st32_cms(R_TMP2, J_E3)
    # Update W_pair in OFF_SH_MMX_W
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_W)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmpi(J_S1, 0)
    a.br_cc(CC_NE, "jmd_sc_upw1")
    a.andl(R_TMP, R_TMP, 0xFFFF0000)
    a.or_(R_TMP, R_TMP, J_E3)
    a.br("jmd_sc_upw_st")
    a.label("jmd_sc_upw1")
    a.andl(R_TMP, R_TMP, 0x0000FFFF)
    a.shli(J_E3, J_E3, 16)
    a.or_(R_TMP, R_TMP, J_E3)
    a.label("jmd_sc_upw_st")
    a.st32_cms(R_TMP2, R_TMP)
    # Update in-flight MUL rollback window (OFF_SH_MMX_RB_PC / OFF_SH_MMX_RB_CYC) for precise lh-over-MUL!
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_RB_PC)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_sc_rb_new")
    a.addi(R_TMP, J_W0, OFF_SH_MMX_RB_CYC)
    a.ld32_cms(R_TMP, R_TMP)                   # old_rb_cyc
    a.addi(J_W1, J_W0, OFF_SH_COMMIT_CYC)
    a.ld32_cms(J_W1, J_W1)                     # commit_cyc
    a.cmp(J_W1, R_TMP)
    a.br_cc(CC_AE, "jmd_sc_rb_new")            # older MUL already committed -> start new rollback window
    a.cmp(J_E2, R_TMP)
    a.br_cc(CC_BE, "jmd_sc_rb_done")
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_RB_CYC)
    a.st32_cms(R_TMP2, J_E2)
    a.br("jmd_sc_rb_done")
    a.label("jmd_sc_rb_new")
    a.st32_cms(R_TMP2, J_PC)                   # OFF_SH_MMX_RB_PC = J_PC
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_RB_CYC)
    a.st32_cms(R_TMP2, J_E2)                   # OFF_SH_MMX_RB_CYC = c_ldr
    a.label("jmd_sc_rb_done")
    # Toggle OFF_SH_MMX_PAIR
    a.addi(R_TMP, 63, 1)
    a.xor(J_S1, J_S1, R_TMP)
    a.addi(R_TMP2, J_W0, OFF_SH_MMX_PAIR)
    a.st32_cms(R_TMP2, J_S1)
    if enable_hw_tlb:
        a.pop(J_E0)
        a.cmpi(J_E0, 0)
        a.br_cc(CC_E, "jmd_sc_rd_ok")
        a.mov(J_E1, J_S0)
        a.mov(J_S0, J_E0)
        a.addi(J_E2, 63, 63)
        a.movl(J_E3, 0x138)
        a.call("jit_sched_alu_rr")
        a.label("jmd_sc_rd_ok")
    # Invalidate alignment of host_rd
    a.mov(J_E0, J_S0)
    a.mov(J_E1, 63)
    a.call("jit_align_set_host")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- Fallback flushed MMX Multiply (MULHSU or mixed-FP blocks) ---
    a.label("jmd_flushed_mul")
    # 1. Exact lsu_delay=2 calculation for (host_rs1=J_E4, host_rs2=J_E5) before ST.local [local5+8/9]:
    #    emits only max(0, need_end - flushed_end) NOPs (0..2) instead of unconditionally 2 NOPs!
    a.movl(J_W0, JIT_SCHED_HDR)
    a.ld32_cms(J_E1, J_W0)                     # flushed_end = MAX_CYC (>= 15)
    a.addi(R_TMP, J_W0, OFF_SH_MAX_RET)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmp(R_TMP, J_E1)
    a.br_cc(CC_BE, "jmd_fe_ld")
    a.mov(J_E1, R_TMP)
    a.label("jmd_fe_ld")
    a.addi(R_TMP, J_W0, OFF_SH_MAX_LD_CYC)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_fe_ok")
    a.addi(R_TMP, R_TMP, 2)
    a.cmp(R_TMP, J_E1)
    a.br_cc(CC_BE, "jmd_fe_ok")
    a.mov(J_E1, R_TMP)
    a.label("jmd_fe_ok")
    # Compute need_end (J_S1) = max(wr[rs1]+2, wr[rs2]+2, 17 if merge_guard else 0)
    a.mov(J_S1, 63)
    a.addi(R_TMP, J_W0, OFF_SH_LAST_LSU)
    a.ld32_cms(R_TMP, R_TMP)
    a.cmpi(R_TMP, JIT_SCHED_BASE_CYC + 1)      # merge-label guard (17)?
    a.br_cc(CC_NE, "jmd_chk_r1")
    a.addi(J_S1, 63, JIT_SCHED_BASE_CYC + 1)
    a.label("jmd_chk_r1")
    a.shli(R_TMP, J_E4, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.ld32_cms(R_TMP, R_TMP)
    a.andl(R_TMP, R_TMP, 0x3FF)                # wr[rs1]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_chk_r2")
    a.addi(R_TMP, R_TMP, 2)
    a.cmp(R_TMP, J_S1)
    a.br_cc(CC_BE, "jmd_chk_r2")
    a.mov(J_S1, R_TMP)
    a.label("jmd_chk_r2")
    a.shli(R_TMP, J_E5, 2)
    a.addl(R_TMP, R_TMP, JIT_SCHED_SB)
    a.ld32_cms(R_TMP, R_TMP)
    a.andl(R_TMP, R_TMP, 0x3FF)                # wr[rs2]
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jmd_calc_nops")
    a.addi(R_TMP, R_TMP, 2)
    a.cmp(R_TMP, J_S1)
    a.br_cc(CC_BE, "jmd_calc_nops")
    a.mov(J_S1, R_TMP)
    a.label("jmd_calc_nops")
    # J_S1 = max(0, need_end - flushed_end) (0, 1, or 2; preserved across jit_sched_flush!)
    a.cmp(J_S1, J_E1)
    a.br_cc(CC_A, "jmd_has_nops")
    a.mov(J_S1, 63)
    a.br("jmd_do_flush")
    a.label("jmd_has_nops")
    a.sub(J_S1, J_S1, J_E1)
    a.label("jmd_do_flush")
    a.addi(J_E0, 63, 1)
    a.call("jit_sched_flush")
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jmd_after_nops")
    a.cmpi(J_S1, 1)
    a.br_cc(CC_E, "jmd_emit_1nop")
    a.call("jit_emit_2nops")
    a.br("jmd_after_nops")
    a.label("jmd_emit_1nop")
    a.call("jit_emit_nop")
    a.label("jmd_after_nops")
    # 2. ST.local [local5+8], host_rs1
    a.addi(J_E0, 63, 29)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, 8)
    a.movl(J_E3, 0x047)
    a.call("jit_emit_lsu_imm")
    # 3. ST.local [local5+9], host_rs2
    a.addi(J_E0, 63, 29)
    a.mov(J_E1, J_E5)
    a.addi(J_E2, 63, 9)
    a.movl(J_E3, 0x047)
    a.call("jit_emit_lsu_imm")
    # 4. FILD.local.64 w30, [local5+8] (dist=2 from ST 8; uses scratch w30/w31, never clobbers pinned w0..w29!)
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, 0xA8A79508)
    a.call("jit_emit_pair")
    # 5. FILD.local.64 w31, [local5+9] (dist=2 from ST 9)
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, 0xA8A7D509)
    a.call("jit_emit_pair")
    # 6. 1 NOP (FILD w31 -> IMUL dist=2, matching 116/117 stock CMS 4.3.0#7)
    a.call("jit_emit_nop")
    # 7. IMULS w30, w30, w31 (MUL/MULH) or IMULUS w30, w30, w31 (MULHSU/MULHU)
    a.movl(J_W0, 0x86079E7F)          # IMULS w30, w30, w31
    a.cmpi(J_OP, 2)
    a.br_cc(CC_B, "jmd_emit_imul")
    a.movl(J_W0, 0x86879E7F)          # IMULUS w30, w30, w31
    a.label("jmd_emit_imul")
    a.movl(J_W1, W1_ALU0_NOP)
    a.call("jit_emit_pair")
    # 8. Exact 4-bundle latency window before FIST (117/117 stock CMS dist=5!)
    a.cmpi(J_OP, 2)
    a.br_cc(CC_NE, "jmd_mul_4nops")
    # MULHSU: hide sign adjustment `R_TMP = (host_rs1 >>s 31) & host_rs2` in slots 1..2!
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, 31)
    a.movl(J_E3, 0x08B)               # srai (ALU1!)
    a.call("jit_emit_alu1_imm")
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_TMP)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x120)               # and_ (ALU0)
    a.call("jit_emit_alu0_rr")
    a.call("jit_emit_2nops")
    a.br("jmd_emit_fist")
    a.label("jmd_mul_4nops")
    a.call("jit_emit_2nops")
    a.call("jit_emit_2nops")
    # 9. FIST.local.64 [local5+8], w30 (writes lo32->local5[8], hi32->local5[9])
    a.label("jmd_emit_fist")
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, 0xA8F75E08)
    a.call("jit_emit_pair")
    # 10. LDR.local host_rd, [local5 + (8 if MUL else 9)]
    a.mov(J_E0, J_S0)
    a.addi(J_E1, 63, 21)
    a.addi(J_E2, 63, 8)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "jmd_ldr_slot")
    a.addi(J_E2, 63, 9)
    a.label("jmd_ldr_slot")
    a.movl(J_E3, 0x053)
    a.call("jit_emit_lsu_imm")
    # 11. MULHSU final subtract: host_rd = host_rd - R_TMP (safe for rd==rs1/rs2!)
    a.cmpi(J_OP, 2)
    a.br_cc(CC_NE, "jmd_done")
    a.mov(J_E0, J_S0)
    a.mov(J_E1, J_S0)
    a.addi(J_E2, 63, R_TMP)
    a.movl(J_E3, 0x130)               # sub (ALU0)
    a.call("jit_emit_alu0_rr")
    a.br("jmd_done")

    # --- Inline Fast Leaf Call to Hardware SHLD|CATNE20 Divider ---
    # Zero scheduler-place overhead: emits 128-bit `{CALL hw_div* | mov R_T0,rs1 | mov R_T1,rs2 | NOPM}`
    # (1 cycle, 53x in stock CMS 4.3.0#7!) when 16B-aligned, or 64-bit `{mov R_T1 | mov R_T0}` + `CALL`!
    a.label("jmd_divrem")
    # Flush scheduled window (drain load_delay=2 only; hw_div* has ZERO LSUs!)
    a.addi(J_E0, 63, 1)
    a.call("jit_sched_flush")
    # Select target hw_div / hw_divu / hw_rem / hw_remu -> J_E2
    a.cmpi(J_OP, 4)
    a.br_cc(CC_NE, "jmd_not_div")
    syms.emit_movl_sym(a, J_E2, "hw_div")
    a.br("jmd_emit_div_call")
    a.label("jmd_not_div")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_NE, "jmd_not_divu")
    syms.emit_movl_sym(a, J_E2, "hw_divu")
    a.br("jmd_emit_div_call")
    a.label("jmd_not_divu")
    a.cmpi(J_OP, 6)
    a.br_cc(CC_NE, "jmd_is_remu")
    syms.emit_movl_sym(a, J_E2, "hw_rem")
    a.br("jmd_emit_div_call")
    a.label("jmd_is_remu")
    syms.emit_movl_sym(a, J_E2, "hw_remu")
    a.label("jmd_emit_div_call")
    # Build bru_call (J_E0), alu0_mov (J_E1 = mov R_T0, host_rs1), alu1_mov (J_E2 = mov R_T1, host_rs2)
    a.shri(J_E0, J_E2, 3)
    a.andl(J_E0, J_E0, 0x7FFFFF)
    a.orl(J_E0, J_E0, 0x82000000)      # CALL target (BRU)
    a.shli(J_E1, J_E4, 8)
    a.orl(J_E1, J_E1, (0x138 << 20) | (R_T0 << 14) | (63 << 2) | 3)
    a.shli(J_E2, J_E5, 8)
    a.orl(J_E2, J_E2, (0x138 << 20) | (R_T1 << 14) | (63 << 2) | 3)
    a.testi(J_CUR, 15)
    a.br_cc(CC_NE, "jmd_div_64")
    # 16B aligned -> ONE 128-bit form=0 molecule: {CALL | mov R_T0, rs1 | mov R_T1, rs2 | NOPM}!
    a.orl(J_E1, J_E1, 0x80000000)      # w1 bit 31 = BRU present
    a.movl(J_E3, 0x80000000 | _TM5_LSU_NOP)
    a.addi(J_W0, J_CUR, 4)
    a.addi(J_W1, J_CUR, 8)
    a.addi(R_TMP, J_CUR, 12)
    a.st32_cms(J_CUR, J_E0, commit=True)
    a.st32_cms(J_W0, J_E1, commit=True)
    a.st32_cms(J_W1, J_E2, commit=True)
    a.st32_cms(R_TMP, J_E3, commit=True)
    a.addi(J_CUR, J_CUR, 16)
    a.br("jmd_div_ret_mov")
    a.label("jmd_div_64")
    # Unaligned (+8): 64-bit form=2 {mov R_T1, rs2 | mov R_T0, rs1} + form=3 {CALL | NOP}
    a.mov(J_W0, J_E2)
    a.orl(J_W1, J_E1, W1_ALU0_COMMIT)
    a.call("jit_emit_pair")
    a.mov(J_W0, J_E0)
    a.movl(J_W1, W1_BRU_NOP)
    a.call("jit_emit_pair")
    a.label("jmd_div_ret_mov")
    # Emit `mov host_rd, R_T0` directly (zero scheduler overhead; jmd_done records ext_wr!)
    a.mov(J_E0, J_S0)
    a.addi(J_E1, 63, R_T0)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")

    a.label("jmd_done")
    a.call("jit_sched_reset")          # Clear any stale ext_wr / merge-label guard from before MUL/DIV
    a.mov(J_E0, J_S0)                  # record host_rd wr_cyc=15 so subsequent LSU waits lsu_delay=2!
    a.call("jit_sched_record_ext_wr")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_alloc_ea_reg() -> J_E0 = rotating EA scratch reg (R_T0..R_T2 in HW-TLB Sv32, else R_T0) ---
    a.label("jit_alloc_ea_reg")
    if enable_hw_tlb:
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jaer_bare")
        a.ld_state(R_TMP, OFF_JIT_EA_ROT)
        a.addi(J_E0, R_TMP, R_T0)              # 0->R_T0(38), 1->R_T1(39), 2->R_T2(40)
        a.addi(R_TMP, R_TMP, 1)
        a.cmpi(R_TMP, 3)
        a.br_cc(CC_B, "jaer_st")
        a.mov(R_TMP, 63)
        a.label("jaer_st")
        a.st_state(OFF_JIT_EA_ROT, R_TMP, tmp=R_TMP2)
        a.ret()
        a.label("jaer_bare")
    a.addi(J_E0, 63, R_T0)
    a.ret()

    # =========================================================================
    # jcg_load: inline Bare / Sv32-DTLB_R fast path + STUB_LOAD slow path
    # Inputs: J_OP = funct3 (0=lb, 1=lh, 2=lw, 4=lbu, 5=lhu), J_RD, J_RS1, J_IMM
    # =========================================================================
    if enable_hw_tlb:
        # Several byte loads merged into one LW: same path, but without speculation a fault replays the guest code.
        a.label("jcg_load_fused")
        a.push_lr(J_LR)
        a.addi(J_OP, 63, 2)
        a.call("jld_no_sp_fwd_sub")
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.br("jcg_fused_stub")
        a.label("jcg_store_fused")
        a.push_lr(J_LR)
        a.addi(J_OP, 63, 2)
        a.call("jcg_store")
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.label("jcg_fused_stub")              # J_S0 = stub of the access just placed
        a.addi(J_S0, J_S0, 16)
        a.ld32_cms(R_TMP, J_S0)
        a.cmpi(R_TMP, STUB_ROLLBACK)
        a.br_cc(CC_E, "jcg_fused_done")
        a.st32_cms(J_S0, R_TMP2)
        a.label("jcg_fused_done")
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.ret()
        a.label("jld_no_sp_fwd_sub")
        a.push_lr(J_LR)
        a.br("jld_no_sp_fwd")
    a.label("jcg_load")
    a.push_lr(J_LR)
    # Fast general compile-time stack-slot store-to-load forwarding (`sw reg, imm(sp)` -> `lw rd, imm(sp)`):
    # Exception-exact because earlier `sw` already proved 4B alignment & writable/readable RAM!
    a.cmpi(J_OP, 2)                   # LW?
    a.br_cc(CC_NE, "jld_no_sp_fwd")
    a.cmpi(J_RS1, 2)                  # base == sp (x2)?
    a.br_cc(CC_NE, "jld_no_sp_fwd")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jld_no_sp_fwd")
    a.mov(J_E0, J_IMM)
    a.call("jit_sp_lookup")           # J_E0 = cached host_reg (or 62 = miss)
    a.cmpi(J_E0, 62)
    a.br_cc(CC_E, "jld_no_sp_fwd")
    a.mov(J_E4, J_E0)                 # cached host_reg
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)                 # dst host_reg
    a.cmp(J_E5, J_E4)
    a.br_cc(CC_E, "jld_sp_fwd_done")  # dst ALREADY holds exact stored value -> 0 bundles & keeps KNOWN_RA!
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov dst_host, cached_host (1 cycle, 0 LSU!)
    a.call("jit_sched_alu_rr")
    a.label("jld_sp_fwd_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()
    a.label("jld_no_sp_fwd")
    a.call("jit_fp_flush_and_drain")
    if enable_hw_tlb:
        a.call("jcg_spec_preflight")
    # 1. Map rs1 -> base_reg, compute va_reg in J_E4 (pinned rs1 if imm==0, else rotating R_T0..R_T2)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)                 # base_reg
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jld_add_imm")
    a.cmpi(J_E4, 63)
    a.br_cc(CC_NE, "jld_va_ready")    # imm==0 and base != r63 -> va_reg = base_reg directly!
    a.label("jld_add_imm")
    a.call("jit_alloc_ea_reg")        # J_E0 = rotating EA reg (R_T0..R_T2 in HW-TLB Sv32, else R_T0)
    a.push(J_E0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    if enable_hw_tlb:
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jld_add_imm_nohoist")
        a.call("jit_sched_add_imm_ea")
        a.br("jld_add_imm_done")
        a.label("jld_add_imm_nohoist")
    a.call("jit_sched_add_imm")
    a.label("jld_add_imm_done")
    a.pop(J_E4)                       # va_reg = allocated EA reg
    a.label("jld_va_ready")
    if enable_hw_tlb:
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jld_ldp_no")
        a.call("jit_sched_win_sync")
        # May this load move above gated stores of its window (LDP)?
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "jld_ldp_no")
        a.cmpi(J_RD, 28)                       # x28..x31 (r48..r51) are not shadowed: that load closes the window
        a.br_cc(CC_AE, "jld_ldp_no")
        a.movl(J_W0, JIT_SCHED_HDR)
        a.addl(R_TMP, J_W0, OFF_SH_LDP_N)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, JIT_SCHED_LDP_SLOTS)
        a.br_cc(CC_AE, "jld_ldp_no")
        a.addl(R_TMP, J_W0, OFF_SH_ST_N)
        a.ld32_cms(J_E1, R_TMP)                # stores left to look at
        a.cmpi(J_E1, 0)
        a.br_cc(CC_E, "jld_ldp_no")
        # J_E0 = earliest cycle: one molecule after the window start (see jsp_lsu_put), LD_MIN, and below every store
        # that is certain to overlap (same base register; a base changed in between only costs a chance to move up)
        a.addi(R_TMP, J_W0, OFF_SH_BR_BARRIER)
        a.ld32_cms(J_E0, R_TMP)
        a.addi(J_E0, J_E0, 1)
        a.addl(R_TMP, J_W0, OFF_SH_LD_MIN)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmp(R_TMP, J_E0)
        a.br_cc(CC_BE, "jld_ldp_min_ok")
        a.mov(J_E0, R_TMP)
        a.label("jld_ldp_min_ok")
        a.andi(R_TMP, J_OP, 3)
        a.addi(J_E2, 63, 1)
        a.sll(J_E2, J_E2, R_TMP)
        a.add(J_E2, J_E2, J_IMM)               # imm + width
        a.addl(J_E3, J_W0, OFF_SH_ST_TAB)
        a.label("jld_ldp_tab")
        a.ld32_cms(R_TMP, J_E3)
        a.cmp(R_TMP, J_RS1)
        a.br_cc(CC_NE, "jld_ldp_tab_next")
        a.addi(R_TMP2, J_E3, 4)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmp(R_TMP, J_E2)
        a.br_cc(CC_GE, "jld_ldp_tab_next")
        a.addi(R_TMP2, J_E3, 8)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmp(J_IMM, R_TMP)
        a.br_cc(CC_GE, "jld_ldp_tab_next")
        a.addi(R_TMP2, J_E3, 12)
        a.ld32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, R_TMP, 1)
        a.cmp(R_TMP, J_E0)
        a.br_cc(CC_BE, "jld_ldp_tab_next")
        a.mov(J_E0, R_TMP)
        a.label("jld_ldp_tab_next")
        a.addi(J_E3, J_E3, 16)
        a.addi(J_E1, J_E1, -1)
        a.cmpi(J_E1, 0)
        a.br_cc(CC_NE, "jld_ldp_tab")
        a.addl(R_TMP, J_W0, OFF_SH_LDP_BAR)
        a.st32_cms(R_TMP, J_E0)
        a.addi(R_TMP2, 63, 1)
        a.addl(R_TMP, J_W0, OFF_SH_LDP_ON)
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jld_ldp_no")

    # 2. Allocate STUB_LOAD entry (ptr saved on stack!)
    a.call("jcg_alloc_stub")          # J_S0 = stub_ptr
    a.push(J_S0)
    # Fill kind=STUB_LOAD (+16), arg0=J_PC (+20), arg2=(va_reg<<16)|(J_RD<<8)|J_OP (+28)
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_LOAD)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_PC)
    a.shli(R_TMP2, J_E4, 16)
    a.shli(R_TMP, J_RD, 8)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.or_(R_TMP2, R_TMP2, J_OP)
    a.addi(R_TMP, J_S0, 28)
    a.st32_cms(R_TMP, R_TMP2)

    # Determine align_mask -> J_E5 (0 for lb/lbu, 1 for lh/lhu, 3 for lw) and k -> push/J_S1 (1,2,3)
    a.andi(R_TMP, J_OP, 3)            # 0=byte, 1=half, 2=word
    a.mov(J_E5, 63)                   # align_mask = 0
    a.addi(J_S1, 63, 1)               # k = 1
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jld_width_ok")
    a.addi(J_E5, 63, 1)               # align_mask = 1
    a.addi(J_S1, 63, 2)               # k = 2
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "jld_width_ok")
    a.addi(J_E5, 63, 3)               # align_mask = 3
    a.addi(J_S1, 63, 3)               # k = 3
    a.label("jld_width_ok")
    a.push(J_S1)                      # save k on stack (below top=k, next=stub_ptr)

    # 3. Emit Bare vs Sv32 inline address translation -> guest_phys in R_T1!
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "jld_sv32")

    # --- Bare mode fast path (packs addl + sub into 1 128-bit bundle!) ---
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, (-RV_RAM_BASE) & MASK32)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, R_T1)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_RAM_OFF)
    a.movl(J_E3, 0x130)
    a.call("jit_sched_alu_rr")
    a.cmpi(J_E5, 0)
    a.br_cc(CC_E, "jld_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x163)               # testi
    a.call("jit_sched_alu_imm")
    # Record br_prefix2 (+12) and schedule { br.ne stub (patch=+8) | cmp R_TMP, R_RAM_SIZE }!
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 12)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, J_E3)
    a.addi(J_E0, J_S0, 8)             # patch_ptr = stub + 8 (br_addr2)
    a.addi(J_E1, 63, SAFL_WRITES_FLAGS | SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.movl(J_W0, _rr(0x170, 62, R_TMP, R_RAM_SIZE))
    a.movl(J_W1, (62 << 16) | (R_TMP << 8) | R_RAM_SIZE)
    a.call("jit_sched_br_paired")
    a.br("jld_bare_brae")
    a.label("jld_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_RAM_SIZE)
    a.movl(J_E3, 0x170)
    a.call("jit_sched_alu_rr")
    a.label("jld_bare_brae")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 4)
    a.movl(J_E3, (5 << 29) | (CC_AE << 25))
    a.st32_cms(R_TMP, J_E3)           # +4: br_prefix1
    a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0 (br_addr1)
    a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.call("jit_sched_br")
    a.br("jld_do_phys")

    # --- Sv32 load fast path ---
    a.label("jld_sv32")
    if enable_hw_tlb:
        # In CMIT=0 speculative mode, rewrite this load's stub to STUB_ROLLBACK(OFF_SH_SPEC_PC)!
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jld_hwt_nospec_stub")
        a.addi(R_TMP, R_SP, 4)            # +0=k, +4=stub_ptr
        a.ld32_cms(J_S0, R_TMP)
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_ROLLBACK)
        a.st32_cms(R_TMP, R_TMP2)
        a.movl(R_TMP2, JIT_SCHED_HDR + OFF_SH_SPEC_PC)
        a.ld32_cms(R_TMP2, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jld_hwt_nospec_stub")
        # TM5800 Hardware Shadow-TLB scheduled directly inside the 4-wide VLIW window!
        # No alignment check: real silicon does unaligned x=48/d=56 accesses inside a page and traps with cause 2
        # before any effect when one crosses a page (QUIRKS 3.5), which diverts to the stub like any other fault.
        a.pop(J_S1)                       # k (1, 2, or 3)
        # dst_host = R_M0 if J_RD == 0 else jit_rv_to_host(J_RD) (never clobber rotating EA R_T1!)
        a.addi(J_E5, 63, R_M0)
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "jld_hwt_dst_ok")
        a.mov(J_E0, J_RD)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)
        a.label("jld_hwt_dst_ok")
        a.ld32_cms(J_W1, R_SP)
        a.addi(J_W1, J_W1, 12)            # patch_ptr = stub_ptr + 12 (lsu_native_pc)
        a.mov(J_E0, J_E5)                 # d = dst_host
        a.addi(J_E1, 63, 48)              # x = 48 (HW-TLB guest VA load; 298 CMIT=0 sites in stock CMS!)
        a.mov(J_E2, J_E4)                 # y = va_reg
        a.mov(J_S0, J_S1)                 # k = 1, 2, or 3
        a.movl(J_E3, 0x40)                # ld*_guest_va
        a.call("jit_sched_lsu_hwt")       # returns J_E0 = placed cycle c_ld!
        a.call("jcg_alias_placed")
        a.movl(J_W0, JIT_SCHED_HDR)
        a.addl(R_TMP2, J_W0, OFF_SH_LDP_ON)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jld_ldp_done")
        a.st32_cms(R_TMP2, 63)
        a.cmpi(R_TMP, 2)
        a.br_cc(CC_NE, "jld_after_lsu")
        # It moved: every gated store after cycle J_E0 has to check its slot (LDP_N - 1).
        a.addl(R_TMP, J_W0, OFF_SH_LDP_N)
        a.ld32_cms(R_TMP, R_TMP)
        a.addi(R_TMP, R_TMP, 13)
        a.addi(J_E2, 63, 1)
        a.sll(J_E2, J_E2, R_TMP)               # 1 << (14 + slot)
        a.addl(R_TMP, J_W0, OFF_SH_ST_N)
        a.ld32_cms(J_E1, R_TMP)
        a.addl(J_E3, J_W0, OFF_SH_ST_TAB + 12)
        a.label("jld_ldp_mask")
        a.ld32_cms(R_TMP, J_E3)
        a.cmp(R_TMP, J_E0)
        a.br_cc(CC_BE, "jld_ldp_mask_next")
        a.addi(R_TMP, R_TMP, -JIT_SCHED_BASE_CYC)
        a.shli(R_TMP, R_TMP, 5)
        a.addl(R_TMP, R_TMP, JIT_SCHED_SLOTS + OFF_SL_LSU)
        a.ld32_cms(R_TMP2, R_TMP)
        a.or_(R_TMP2, R_TMP2, J_E2)
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jld_ldp_mask_next")
        a.addi(J_E3, J_E3, 16)
        a.addi(J_E1, J_E1, -1)
        a.cmpi(J_E1, 0)
        a.br_cc(CC_NE, "jld_ldp_mask")
        a.br("jld_after_lsu")
        a.label("jld_ldp_done")
        # In CMIT=0 mode, stub is ALREADY STUB_ROLLBACK(OFF_SH_SPEC_PC) — skip non-spec MMX_RB overwrite!
        a.movl(J_W0, JIT_SCHED_HDR)
        a.addi(R_TMP, J_W0, OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "jld_after_lsu")
        # Non-speculative fallback: if load hoisted over MUL, rewrite stub to STUB_INTERP(MMX_RB_PC)
        a.addi(R_TMP, J_W0, OFF_SH_MMX_RB_PC)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jld_after_lsu")
        a.addi(R_TMP2, J_W0, OFF_SH_MMX_RB_CYC)
        a.ld32_cms(R_TMP2, R_TMP2)
        a.cmp(J_E0, R_TMP2)
        a.br_cc(CC_AE, "jld_after_lsu")
        # Hoisted over MUL! Rewrite stub: kind = STUB_INTERP, arg0 = OFF_SH_MMX_RB_PC
        a.ld32_cms(J_S0, R_SP)            # stub_ptr
        a.addi(J_W1, J_S0, 16)
        a.addi(J_E1, 63, STUB_INTERP)
        a.st32_cms(J_W1, J_E1)
        a.addi(J_W1, J_S0, 20)
        a.st32_cms(J_W1, R_TMP)           # arg0 = OFF_SH_MMX_RB_PC
        # Advance COMMIT_CYC = RB_CYC and clear RB_PC so next MUL opens a fresh window
        a.addi(J_W1, J_W0, OFF_SH_COMMIT_CYC)
        a.st32_cms(J_W1, R_TMP2)
        a.addi(J_W1, J_W0, OFF_SH_MMX_RB_PC)
        a.st32_cms(J_W1, 63)
        a.br("jld_after_lsu")
    else:
        # --- Sv32 inline DTLB_R fast path (packed 128-bit tag/addr + 0 hardcoded NOPs!) ---
        a.addi(J_E0, 63, R_TMP)
        a.mov(J_E1, J_E4)
        a.addi(J_E2, 63, 12)
        a.movl(J_E3, 0x09B)               # shri (ALU1!)
        a.call("jit_sched_alu1_imm")
        a.addi(J_E0, 63, R_TMP)
        a.addi(J_E1, 63, R_TMP)
        a.movl(J_E2, 0x3FF)
        a.movl(J_E3, 0x1A3)               # andl (ALU0 lit!)
        a.call("jit_sched_alu0_lit")
        a.addi(J_E0, 63, R_TMP2)
        a.addi(J_E1, 63, R_TMP)
        a.addi(J_E2, 63, R_DTLB_R)
        a.movl(J_E3, 0x058)               # shladd (ALU1!)
        a.call("jit_sched_alu1_rr")
        a.addi(J_E0, 63, R_M4)
        a.addi(J_E1, 63, R_TMP2)
        a.addi(J_E2, 63, 4)
        a.movl(J_E3, 0x103)               # addi R_M4, R_TMP2, 4 (precomputes page_base ptr!)
        a.call("jit_sched_alu_imm")
        a.addi(J_E0, 63, R_M2)
        a.mov(J_E1, J_E4)
        a.movl(J_E2, 0xFFFFF000)
        a.movl(J_E3, 0x1A3)               # hoists into cycle 0 alongside shri!
        a.call("jit_sched_alu0_lit")
        # tag_lo = 1 | (R_PRIV<<1) | (SUM?4:0) | (MXR?8:0)
        a.shli(J_E2, R_PRIV, 1)
        a.ori(J_E2, J_E2, 1)
        a.testl(R_SSTATUS, SSTATUS_SUM)
        a.br_cc(CC_E, "jld_sv_nosum")
        a.ori(J_E2, J_E2, 4)
        a.label("jld_sv_nosum")
        a.testl(R_SSTATUS, SSTATUS_MXR)
        a.br_cc(CC_E, "jld_sv_nomxr")
        a.ori(J_E2, J_E2, 8)
        a.label("jld_sv_nomxr")
        a.addi(J_E0, 63, R_M2)
        a.addi(J_E1, 63, R_M2)
        a.movl(J_E3, 0x13B)               # ori (hoists into cycle 1 alongside andl 0x3FF!)
        a.call("jit_sched_alu_imm")
        a.addi(J_E0, 63, R_TMP)
        a.mov(J_E1, J_E4)
        a.movl(J_E2, 0xFFF)
        a.movl(J_E3, 0x1A3)               # andl (hoists into cycle 2 alongside shladd!)
        a.call("jit_sched_alu0_lit")
        # Optional alignment check fills cycle 3 & 4 (hiding R_TMP2 lsu_delay=2!)
        a.cmpi(J_E5, 0)
        a.br_cc(CC_E, "jld_sv_ld_both")
        a.addi(J_E0, 63, 62)
        a.mov(J_E1, J_E4)
        a.mov(J_E2, J_E5)
        a.movl(J_E3, 0x163)               # testi (packs into cycle 3 alongside addi R_M4!)
        a.call("jit_sched_alu_imm")
        a.addi(R_TMP, R_SP, 4)
        a.ld32_cms(J_S0, R_TMP)
        a.addi(R_TMP, J_S0, 12)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.addi(J_E0, J_S0, 8)             # patch_ptr = stub + 8 (br_addr2)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.call("jit_sched_br")            # cycle 4!
        a.label("jld_sv_ld_both")
        # Issue tag & page_base loads back-to-back (cycles 5 & 6 -> ZERO lsu_delay NOPs!)
        a.addi(J_E0, 63, R_M3)
        a.addi(J_E1, 63, 20)
        a.addi(J_E2, 63, R_TMP2)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x50)
        a.call("jit_sched_lsu")
        a.addi(J_E0, 63, R_T1)
        a.addi(J_E1, 63, 20)
        a.addi(J_E2, 63, R_M4)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x50)
        a.call("jit_sched_lsu")
        # Tag compare & paired { br.ne stub (br_addr1) | or_ R_T1, R_T1, R_TMP }
        a.addi(J_E0, 63, 62)
        a.addi(J_E1, 63, R_M3)
        a.addi(J_E2, 63, R_M2)
        a.movl(J_E3, 0x170)
        a.call("jit_sched_alu_rr")
        a.addi(R_TMP, R_SP, 4)
        a.ld32_cms(J_S0, R_TMP)
        a.addi(R_TMP, J_S0, 4)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)           # +4: br_prefix1
        a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0 (br_addr1)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.movl(J_W0, _rr(0x138, R_T1, R_T1, R_TMP))
        a.movl(J_W1, (R_T1 << 16) | (R_T1 << 8) | R_TMP)
        a.call("jit_sched_br_paired")

    # 4. Perform physical load: ld{8,16,32}_phys dst_host, R_T1 (ZERO hardcoded load_delay NOPs!)
    a.label("jld_do_phys")
    a.pop(J_S1)                       # k (1, 2, or 3)
    a.addi(J_E5, 63, R_T1)
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jld_dst_ok")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)
    a.label("jld_dst_ok")
    a.mov(J_E0, J_E5)                 # d = dst_host
    a.addi(J_E1, 63, 16)              # x = 16 (#x86 physical RAM)
    a.addi(J_E2, 63, R_T1)            # y = R_T1 (guest_phys)
    a.mov(J_S0, J_S1)                 # k = 1, 2, or 3
    a.movl(J_E3, 0x40)                # ld*_phys
    a.call("jit_sched_lsu")

    # 5. Sign/zero extension (skip if J_RD == 0 or LW; scheduler automatically waits load_delay=2!)
    a.label("jld_after_lsu")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jld_finish")
    a.cmpi(J_OP, 2)                   # LW: already 32-bit! (next insn fills load_delay shadow!)
    a.br_cc(CC_E, "jld_store_spilled")
    a.cmpi(J_OP, 4)                   # LBU: native 1-cycle TM5800 EXT8 zext8 (0x0C8, x=63, y=dst, ALU0 ONLY!)
    a.br_cc(CC_NE, "jld_not_lbu")
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, EXT8_OP)             # EXT8 zext8 in ALU0 (413 stock CMS 4.3.0#7 sites!)
    a.call("jit_sched_alu0_only_rr")
    a.br("jld_store_spilled")
    a.label("jld_not_lbu")
    a.cmpi(J_OP, 5)                   # LHU: andl 0xFFFF
    a.br_cc(CC_NE, "jld_signed")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E5)
    a.movl(J_E2, 0xFFFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_sched_alu0_lit")
    a.br("jld_store_spilled")
    a.label("jld_signed")
    # LB (f3=0) -> native 1-cycle ALU0 EXT8 sext8 (0x0C8, x=dst, y=dst; 169 stock CMS sites!)
    # LH (f3=1) -> native 1-cycle ALU1 SEXT sext16 (0x0C8, x=dst, y=0; 77 stock CMS sites!)
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E5)
    a.movl(J_E3, EXT8_OP)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_NE, "jld_sext16")
    a.mov(J_E2, J_E5)                 # sext8: y = x (ALU0 EXT8!)
    a.call("jit_sched_alu0_only_rr")
    a.br("jld_store_spilled")
    a.label("jld_sext16")
    a.mov(J_E2, 63)
    a.xor(J_E2, J_E2, J_E2)           # sext16: y = 0 (ALU1 SEXT!)
    a.call("jit_sched_alu1_rr")

    a.label("jld_store_spilled")
    a.label("jld_finish")
    # In HW-TLB Sv32 mode, STUB_LOAD diverts (MMIO/page-cross) exit cleanly to jit_dispatch at
    # (J_PC + J_ILEN) | 1 -> ZERO jit_sched_mark_ret barrier so EA calcs & ALU ops pipeline freely!
    a.pop(J_S0)
    if enable_hw_tlb:
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jld_finish_mark_ret")
        a.add(R_TMP, J_PC, J_ILEN)
        a.ori(R_TMP, R_TMP, 1)
        a.addi(R_TMP2, J_S0, 24)
        a.st32_cms(R_TMP2, R_TMP)
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.ret()
        a.label("jld_finish_mark_ret")
    a.addi(J_E0, J_S0, 24)
    a.call("jit_sched_mark_ret")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # jcg_store: inline Bare / Sv32-DTLB_W fast path + STUB_STORE slow path
    # Inputs: J_OP = funct3 (0=sb, 1=sh, 2=sw), J_RS1, J_RS2, J_IMM
    # =========================================================================
    a.label("jcg_store")
    a.push_lr(J_LR)
    a.call("jit_fp_flush_and_drain")
    if enable_hw_tlb:
        a.call("jcg_spec_preflight")
    # 1. Compute va_reg in J_E4 (pinned rs1 if imm==0, else R_T0)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jst_add_imm")
    a.cmpi(J_E4, 63)
    a.br_cc(CC_NE, "jst_va_ready")
    a.label("jst_add_imm")
    a.call("jit_alloc_ea_reg")
    a.push(J_E0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    if enable_hw_tlb:
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jst_add_imm_nohoist")
        a.call("jit_sched_add_imm_ea")
        a.br("jst_add_imm_done")
        a.label("jst_add_imm_nohoist")
    a.call("jit_sched_add_imm")
    a.label("jst_add_imm_done")
    a.pop(J_E4)
    a.label("jst_va_ready")

    # 2. Map value rs2 -> pinned val_reg in J_E5 (0 bundles emitted!)
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)

    # 3. Allocate STUB_STORE entry
    a.call("jcg_alloc_stub")          # J_S0 = stub_ptr
    a.push(J_S0)
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_STORE)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_PC)
    # width = 1 << J_OP (1, 2, 4); arg2 = (va_reg<<16)|(val_reg<<8)|width
    a.addi(R_TMP, 63, 1)
    a.sll(R_TMP, R_TMP, J_OP)         # width: 1, 2, or 4
    a.shli(R_TMP2, J_E4, 16)
    a.shli(J_S1, J_E5, 8)
    a.or_(R_TMP2, R_TMP2, J_S1)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.addi(R_TMP, J_S0, 28)
    a.st32_cms(R_TMP, R_TMP2)

    # align_mask = (0, 1, 3) for J_OP=(0, 1, 2); k = J_OP + 1 (1, 2, 3)
    a.addi(J_S1, J_OP, 1)             # k
    a.push(J_S1)                      # stack: [k, stub_ptr, ...]
    a.mov(J_S1, 63)                   # align_mask = 0
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "jst_mask_ok")
    a.addi(J_S1, 63, 1)
    a.cmpi(J_OP, 1)
    a.br_cc(CC_E, "jst_mask_ok")
    a.addi(J_S1, 63, 3)
    a.label("jst_mask_ok")

    # 4. Bare vs Sv32 inline DTLB_W
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "jst_sv32")

    # --- Bare mode store fast path ---
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, (-RV_RAM_BASE) & MASK32)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, R_T1)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_RAM_OFF)
    a.movl(J_E3, 0x130)
    a.call("jit_sched_alu_rr")
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jst_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_S1)
    a.movl(J_E3, 0x163)
    a.call("jit_sched_alu_imm")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 12)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, J_E3)
    a.addi(J_E0, J_S0, 8)
    a.addi(J_E1, 63, SAFL_WRITES_FLAGS | SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.movl(J_W0, _rr(0x170, 62, R_TMP, R_RAM_SIZE))
    a.movl(J_W1, (62 << 16) | (R_TMP << 8) | R_RAM_SIZE)
    a.call("jit_sched_br_paired")
    a.br("jst_bare_brae")
    a.label("jst_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_RAM_SIZE)
    a.movl(J_E3, 0x170)
    a.call("jit_sched_alu_rr")
    a.label("jst_bare_brae")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 4)
    a.movl(J_E3, (5 << 29) | (CC_AE << 25))
    a.st32_cms(R_TMP, J_E3)
    a.mov(J_E0, J_S0)
    a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.call("jit_sched_br")
    a.br("jst_do_phys")

    # --- Sv32 store fast path ---
    a.label("jst_sv32")
    if enable_hw_tlb:
        # In CMIT=0 speculative mode, rewrite this store's stub to STUB_ROLLBACK(OFF_SH_SPEC_PC)!
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_SPEC_OK)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "jst_hwt_nospec_stub")
        a.addi(R_TMP, R_SP, 4)            # +0=k, +4=stub_ptr
        a.ld32_cms(J_S0, R_TMP)
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_ROLLBACK)
        a.st32_cms(R_TMP, R_TMP2)
        a.movl(R_TMP2, JIT_SCHED_HDR + OFF_SH_SPEC_PC)
        a.ld32_cms(R_TMP2, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, R_TMP2)
        # Up to JIT_SCHED_ST_MAX stores stay uncommitted (STAM, CMIT=0); the next one closes the window.
        a.call("jit_sched_win_sync")
        a.movl(J_W0, JIT_SCHED_HDR)
        a.addl(R_TMP, J_W0, OFF_SH_ST_N)
        a.ld32_cms(R_TMP, R_TMP)
        a.cmpi(R_TMP, JIT_SCHED_ST_MAX)
        a.br_cc(CC_AE, "jst_hwt_nospec_stub")
        a.addi(R_TMP2, 63, 1)
        a.addl(R_TMP, J_W0, OFF_SH_ST_OPEN)
        a.st32_cms(R_TMP, R_TMP2)
        a.label("jst_hwt_nospec_stub")
        a.pop(J_S1)                       # k (1, 2, or 3)
        a.ld32_cms(J_W1, R_SP)
        a.addi(J_W1, J_W1, 12)            # patch_ptr = stub_ptr + 12 (lsu_native_pc)
        a.addi(J_E0, 63, 56)              # ALWAYS d = 56 (#nm, dist=1 forwarding safe, closing CMIT=1 commit!)
        a.mov(J_E1, J_E5)                 # x = val_reg
        a.mov(J_E2, J_E4)                 # y = va_reg
        a.mov(J_S0, J_S1)                 # k = 1, 2, or 3
        a.movl(J_E3, 0x44)                # st*_guest_va
        a.call("jit_sched_lsu_hwt")
        a.movl(J_W0, JIT_SCHED_HDR)
        a.addl(R_TMP, J_W0, OFF_SH_ST_OPEN)
        a.ld32_cms(R_TMP2, R_TMP)
        a.cmpi(R_TMP2, 0)
        a.br_cc(CC_E, "jst_st_reg_done")
        a.st32_cms(R_TMP, 63)
        a.addl(R_TMP, J_W0, OFF_SH_ST_N)
        a.ld32_cms(R_TMP2, R_TMP)
        a.addi(J_E1, R_TMP2, 1)
        a.st32_cms(R_TMP, J_E1)
        a.shli(J_E3, R_TMP2, 4)
        a.addi(J_E2, 63, 1)
        a.sll(J_E2, J_E2, J_OP)           # (sll clobbers R_TMP2)
        a.add(J_E2, J_E2, J_IMM)
        a.add(R_TMP2, J_E3, J_W0)
        a.addl(R_TMP2, R_TMP2, OFF_SH_ST_TAB)
        a.st32_cms(R_TMP2, J_RS1)
        a.addi(R_TMP2, R_TMP2, 4)
        a.st32_cms(R_TMP2, J_IMM)
        a.addi(R_TMP2, R_TMP2, 4)
        a.st32_cms(R_TMP2, J_E2)          # imm + width
        a.addi(R_TMP2, R_TMP2, 4)
        a.st32_cms(R_TMP2, J_E0)          # cycle
        a.call("jcg_alias_placed")
        a.label("jst_st_reg_done")
        a.pop(J_S0)
        # HW-TLB Sv32 STUB_STORE diverts exit cleanly to jit_dispatch at (J_PC + J_ILEN) | 1 (0 barrier!)
        a.add(R_TMP, J_PC, J_ILEN)
        a.ori(R_TMP, R_TMP, 1)
        a.addi(R_TMP2, J_S0, 24)
        a.st32_cms(R_TMP2, R_TMP)
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.ret()
    else:
        # --- Sv32 inline DTLB_W fast path (packed 128-bit tag/addr + 0 hardcoded NOPs!) ---
        a.addi(J_E0, 63, R_TMP)
        a.mov(J_E1, J_E4)
        a.addi(J_E2, 63, 12)
        a.movl(J_E3, 0x09B)
        a.call("jit_sched_alu1_imm")
        a.addi(J_E0, 63, R_TMP)
        a.addi(J_E1, 63, R_TMP)
        a.movl(J_E2, 0x3FF)
        a.movl(J_E3, 0x1A3)
        a.call("jit_sched_alu0_lit")
        a.addi(J_E0, 63, R_TMP2)
        a.addi(J_E1, 63, R_TMP)
        a.addi(J_E2, 63, R_DTLB_W)
        a.movl(J_E3, 0x058)               # shladd (ALU1!)
        a.call("jit_sched_alu1_rr")
        a.addi(J_E0, 63, R_M4)
        a.addi(J_E1, 63, R_TMP2)
        a.addi(J_E2, 63, 4)
        a.movl(J_E3, 0x103)
        a.call("jit_sched_alu_imm")
        a.addi(J_E0, 63, R_M2)
        a.mov(J_E1, J_E4)
        a.movl(J_E2, 0xFFFFF000)
        a.movl(J_E3, 0x1A3)
        a.call("jit_sched_alu0_lit")
        # tag_lo = 1 | (R_PRIV << 1) | (SUM?4:0)
        a.shli(J_E2, R_PRIV, 1)
        a.ori(J_E2, J_E2, 1)
        a.testl(R_SSTATUS, SSTATUS_SUM)
        a.br_cc(CC_E, "jst_sv_nosum")
        a.ori(J_E2, J_E2, 4)
        a.label("jst_sv_nosum")
        a.addi(J_E0, 63, R_M2)
        a.addi(J_E1, 63, R_M2)
        a.movl(J_E3, 0x13B)
        a.call("jit_sched_alu_imm")
        a.addi(J_E0, 63, R_TMP)
        a.mov(J_E1, J_E4)
        a.movl(J_E2, 0xFFF)
        a.movl(J_E3, 0x1A3)
        a.call("jit_sched_alu0_lit")
        a.cmpi(J_S1, 0)
        a.br_cc(CC_E, "jst_sv_ld_both")
        a.addi(J_E0, 63, 62)
        a.mov(J_E1, J_E4)
        a.mov(J_E2, J_S1)
        a.movl(J_E3, 0x163)
        a.call("jit_sched_alu_imm")
        a.addi(R_TMP, R_SP, 4)
        a.ld32_cms(J_S0, R_TMP)
        a.addi(R_TMP, J_S0, 12)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.addi(J_E0, J_S0, 8)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.call("jit_sched_br")
        a.label("jst_sv_ld_both")
        a.addi(J_E0, 63, R_M3)
        a.addi(J_E1, 63, 20)
        a.addi(J_E2, 63, R_TMP2)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x50)
        a.call("jit_sched_lsu")
        a.addi(J_E0, 63, R_T1)
        a.addi(J_E1, 63, 20)
        a.addi(J_E2, 63, R_M4)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x50)
        a.call("jit_sched_lsu")
        a.addi(J_E0, 63, 62)
        a.addi(J_E1, 63, R_M3)
        a.addi(J_E2, 63, R_M2)
        a.movl(J_E3, 0x170)
        a.call("jit_sched_alu_rr")
        a.addi(R_TMP, R_SP, 4)
        a.ld32_cms(J_S0, R_TMP)
        a.addi(R_TMP, J_S0, 4)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.mov(J_E0, J_S0)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.movl(J_W0, _rr(0x138, R_T1, R_T1, R_TMP))
        a.movl(J_W1, (R_T1 << 16) | (R_T1 << 8) | R_TMP)
        a.call("jit_sched_br_paired")

    # 5. Physical RAM store: st{8,16,32}_guest R_T1, val_reg (op=0x44, d=24, x=val_reg, y=R_T1, k)
    a.label("jst_do_phys")
    a.pop(J_S1)                       # k (1, 2, or 3)
    a.addi(J_E0, 63, 24)              # d = 24 (#x86 physical RAM store)
    a.mov(J_E1, J_E5)                 # x = val_reg
    a.addi(J_E2, 63, R_T1)            # y = R_T1 (guest_phys)
    a.mov(J_S0, J_S1)                 # k
    a.movl(J_E3, 0x44)
    a.call("jit_sched_lsu")

    # Register stub_ptr + 24 (arg1 = return_native_pc) at c_ret = MAX_CYC + 1
    a.label("jst_finish")
    a.pop(J_S0)
    a.addi(J_E0, J_S0, 24)
    a.call("jit_sched_mark_ret")
    # Update general stack-slot forwarding cache: cache `sw rs2, imm(sp)`, invalidate on any other store!
    a.cmpi(J_OP, 2)
    a.br_cc(CC_NE, "jst_sp_clear")
    a.cmpi(J_RS1, 2)
    a.br_cc(CC_NE, "jst_sp_clear")
    a.mov(J_E0, J_IMM)
    a.mov(J_E1, J_E5)                 # val_reg (host reg of J_RS2)
    a.call("jit_sp_record")
    a.br("jst_ret")
    a.label("jst_sp_clear")
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.label("jst_ret")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # jcg_queue_chain_br(J_E3 = br_prefix, J_E2 = target_guest_pc)
    # jcg_queue_chain_br_time(J_E3 = br_prefix, J_E2 = target_guest_pc)
    # Schedules a patchable branch (optionally paired with `addi R_TIME_LO, J_INSNS`)
    # and queues a STUB_CHAIN entry whose +0 br_addr is filled at jit_sched_flush!
    # =========================================================================
    a.label("jcg_queue_chain_br")
    a.push_lr(J_LR)
    a.call("jcg_alloc_stub")
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, J_E3)           # +4: br_prefix
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_CHAIN)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E2)           # +20: target_guest_pc
    a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0 (br_addr1)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT | SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.call("jit_sched_br")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    a.label("jcg_queue_chain_br_time")
    a.push_lr(J_LR)
    a.call("jcg_alloc_stub")
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, J_E3)           # +4: br_prefix
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_CHAIN)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E2)           # +20: target_guest_pc
    a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0 (br_addr1)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT | SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # Block Terminators & Superblock Control-Flow (Direct Loops, Diamonds, JAL Inlining!)
    # =========================================================================

    # --- jcg_branch: J_OP=tm5_cc, J_RS1, J_RS2, J_IMM=offset ---
    # 0. General TM5800 ASEL* short-diamond if-conversion: if a forward conditional branch
    #    skips a single pure 16/32-bit ALU/mov/li instruction (and no pending forward fixups
    #    target it), emit branchless `cand -> cmp -> ASEL*` and keep the superblock open!
    # 1. If taken_pc == block_start_pc (R_PC): emit direct 1-bundle native loop backedge!
    # 2. Else if superblock budget/page allows and taken_pc not already in pc_map:
    #    record pending forward fixup (resolved intra-block if reached, else STUB_CHAIN)
    #    and continue compiling the fallthrough path into the same superblock!
    # 3. Else: emit two chainable exits and finish block.
    a.label("jcg_branch")
    a.call("jit_inc_insns")
    # Map rs1 -> J_E4, rs2 -> J_E5 (0 bundles emitted!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)

    # --- Step 0: General 1-instruction TM5800 ASEL* if-conversion ---
    a.ld_state(R_TMP, OFF_JIT_FWD_ACTIVE)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jbr_no_ifconv")
    a.cmpi(J_INSNS, JIT_MAX_BLOCK_INSNS - 1)
    a.br_cc(CC_AE, "jbr_no_ifconv")
    a.sub(R_TMP, J_IMM, J_ILEN)       # skip_len
    a.cmpi(R_TMP, 2)
    a.br_cc(CC_E, "jbr_ifc_lenok")
    a.cmpi(R_TMP, 4)
    a.br_cc(CC_NE, "jbr_no_ifconv")
    a.label("jbr_ifc_lenok")
    a.add(R_TMP2, J_PC, J_IMM)        # taken_pc
    a.cmp(R_TMP2, J_PAGE_END)
    a.br_cc(CC_A, "jbr_no_ifconv")
    a.add(J_E0, J_PC, J_ILEN)         # skipped insn PC
    a.call("jit_peek_insn")           # J_E0 = word, J_E1 = ilen; preserves J_E4/J_E5/J_OP/J_IMM/J_ILEN
    a.sub(R_TMP, J_IMM, J_ILEN)
    a.cmp(J_E1, R_TMP)
    a.br_cc(CC_NE, "jbr_no_ifconv")
    # Check 16-bit vs 32-bit pure register-update insns!
    a.cmpi(J_E1, 2)
    a.br_cc(CC_NE, "jbr_ifc_32")
    # 16-bit: c.mv (0x8002, rs2!=0), c.add (0x9002, rs2!=0), c.li (0x4001), c.addi (0x0001),
    #         c.sub/c.xor/c.or/c.and (op2==1, f3==4, bits[11:10]==3)
    a.andl(R_TMP, J_E0, 0xF003)
    a.cmpl(R_TMP, 0x8002)             # c.mv rd, rs2?
    a.br_cc(CC_NE, "jbr_ifc_cadd")
    a.shri(J_S0, J_E0, 7)
    a.andi(J_S0, J_S0, 31)            # rd
    a.cmpi(J_S0, 0)
    a.br_cc(CC_E, "jbr_no_ifconv")
    a.shri(J_S1, J_E0, 2)
    a.andi(J_S1, J_S1, 31)            # rs2
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jbr_no_ifconv")    # c.jr (rs2==0) -> NOT c.mv!
    a.mov(J_E0, J_S1)
    a.call("jit_rv_to_host")
    a.mov(J_S1, J_E0)                 # cand = host_rs2 directly (zero extra op!)
    a.br("jbr_ifc_emit_sel")

    a.label("jbr_ifc_cadd")
    a.cmpl(R_TMP, 0x9002)             # c.add rd, rs2?
    a.br_cc(CC_NE, "jbr_ifc_cli")
    a.shri(J_S0, J_E0, 7)
    a.andi(J_S0, J_S0, 31)            # rd
    a.cmpi(J_S0, 0)
    a.br_cc(CC_E, "jbr_no_ifconv")
    a.shri(J_S1, J_E0, 2)
    a.andi(J_S1, J_S1, 31)            # rs2
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jbr_no_ifconv")    # c.jalr (rs2==0) -> NOT c.add!
    a.mov(J_E0, J_S0)
    a.call("jit_rv_to_host")
    a.push(J_E0)                      # host_rd (rs1)
    a.mov(J_E0, J_S1)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)                 # host_rs2
    a.pop(J_E1)                       # host_rd
    a.call("jit_alloc_ea_reg")        # J_E0 = shadowed cand r38..r40
    a.mov(J_S1, J_E0)
    a.movl(J_E3, 0x100)               # add cand, host_rd, host_rs2
    a.call("jit_sched_alu_rr")
    a.br("jbr_ifc_emit_sel")

    a.label("jbr_ifc_cli")
    a.andl(R_TMP, J_E0, 0xE003)
    a.cmpl(R_TMP, 0x4001)             # c.li rd, imm6?
    a.br_cc(CC_E, "jbr_ifc_cimm")
    a.cmpl(R_TMP, 0x0001)             # c.addi rd, nzimm6?
    a.br_cc(CC_E, "jbr_ifc_cimm")
    # c.sub (0x8C01), c.xor (0x8C21), c.or (0x8C41), c.and (0x8C61)
    a.andl(R_TMP2, J_E0, 0xFC03)
    a.cmpl(R_TMP2, 0x8C01)
    a.br_cc(CC_NE, "jbr_no_ifconv")
    a.shri(J_S0, J_E0, 7)
    a.andi(J_S0, J_S0, 7)
    a.addi(J_S0, J_S0, 8)             # rd' = rs1'
    a.shri(J_S1, J_E0, 2)
    a.andi(J_S1, J_S1, 7)
    a.addi(J_S1, J_S1, 8)             # rs2'
    a.shri(R_TMP, J_E0, 5)
    a.andi(R_TMP, R_TMP, 3)           # 0=sub, 1=xor, 2=or, 3=and
    a.movl(J_E3, 0x130)               # sub
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jbr_ifc_calu_do")
    a.movl(J_E3, 0x118)               # xor
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "jbr_ifc_calu_do")
    a.movl(J_E3, 0x138)               # or
    a.cmpi(R_TMP, 2)
    a.br_cc(CC_E, "jbr_ifc_calu_do")
    a.movl(J_E3, 0x120)               # and
    a.label("jbr_ifc_calu_do")
    a.push(J_E3)
    a.mov(J_E0, J_S0)
    a.call("jit_rv_to_host")
    a.push(J_E0)
    a.mov(J_E0, J_S1)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)
    a.pop(J_E1)
    a.pop(J_E3)
    a.call("jit_alloc_ea_reg")        # J_E0 = shadowed cand r38..r40
    a.mov(J_S1, J_E0)
    a.call("jit_sched_alu_rr")
    a.br("jbr_ifc_emit_sel")
    a.label("jbr_ifc_cimm")
    a.shri(J_S0, J_E0, 7)
    a.andi(J_S0, J_S0, 31)            # rd
    a.cmpi(J_S0, 0)
    a.br_cc(CC_E, "jbr_no_ifconv")
    # Decode sext6(imm): bit12 -> bit5, bits6:2 -> bits4:0
    a.shri(R_TMP2, J_E0, 2)
    a.andi(R_TMP2, R_TMP2, 31)
    a.shri(J_E2, J_E0, 7)
    a.andi(J_E2, J_E2, 32)
    a.or_(J_E2, J_E2, R_TMP2)
    a.shli(J_E2, J_E2, 26)
    a.srai(J_E2, J_E2, 26)            # sext6(imm) in -32..31
    a.addi(J_E1, 63, 63)              # src = r63 (for c.li)
    a.cmpl(R_TMP, 0x4001)
    a.br_cc(CC_E, "jbr_ifc_emit_addi")
    a.push(J_E2)
    a.mov(J_E0, J_S0)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E0)                 # src = host_rd (for c.addi)
    a.pop(J_E2)
    a.label("jbr_ifc_emit_addi")
    a.call("jit_alloc_ea_reg")        # J_E0 = shadowed cand r38..r40
    a.mov(J_S1, J_E0)
    a.call("jit_sched_add_imm")       # handles BOTH addi (-128..127) and addl (full 12-bit imm)!
    a.br("jbr_ifc_emit_sel")

    a.label("jbr_ifc_32")
    # 32-bit: addi rd, rs1, s12 OR add/sub/and/or/xor rd, rs1, rs2
    a.shri(J_S0, J_E0, 7)
    a.andi(J_S0, J_S0, 31)            # rd
    a.cmpi(J_S0, 0)
    a.br_cc(CC_E, "jbr_no_ifconv")
    a.andl(R_TMP, J_E0, 0x707F)
    a.cmpl(R_TMP, 0x0013)             # addi?
    a.br_cc(CC_NE, "jbr_ifc_32_rr")
    a.srai(J_E2, J_E0, 20)            # sext12(imm)
    a.push(J_E2)
    a.shri(J_E0, J_E0, 15)
    a.andi(J_E0, J_E0, 31)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E0)
    a.pop(J_E2)
    a.br("jbr_ifc_emit_addi")

    a.label("jbr_ifc_32_rr")
    a.andi(R_TMP, J_E0, 0x7F)
    a.cmpi(R_TMP, 0x33)               # OP reg-reg?
    a.br_cc(CC_NE, "jbr_no_ifconv")
    a.shri(R_TMP, J_E0, 25)           # funct7
    a.shri(R_TMP2, J_E0, 12)
    a.andi(R_TMP2, R_TMP2, 7)         # funct3
    a.movl(J_E3, 0x100)               # add
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jbr_ifc_chk_sub")
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jbr_ifc_do_rr")
    a.movl(J_E3, 0x118)               # xor
    a.cmpi(R_TMP2, 4)
    a.br_cc(CC_E, "jbr_ifc_do_rr")
    a.movl(J_E3, 0x138)               # or
    a.cmpi(R_TMP2, 6)
    a.br_cc(CC_E, "jbr_ifc_do_rr")
    a.movl(J_E3, 0x120)               # and
    a.cmpi(R_TMP2, 7)
    a.br_cc(CC_E, "jbr_ifc_do_rr")
    a.br("jbr_no_ifconv")
    a.label("jbr_ifc_chk_sub")
    a.cmpi(R_TMP, 0x20)
    a.br_cc(CC_NE, "jbr_no_ifconv")
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_NE, "jbr_no_ifconv")
    a.movl(J_E3, 0x130)               # sub
    a.label("jbr_ifc_do_rr")
    a.push(J_E0)                      # raw insn
    a.push(J_E3)                      # tm5 op
    a.shri(J_E0, J_E0, 15)
    a.andi(J_E0, J_E0, 31)
    a.call("jit_rv_to_host")
    a.mov(J_S1, J_E0)                 # host_rs1_s
    a.pop(J_E3)
    a.pop(J_E0)
    a.push(J_E3)
    a.shri(J_E0, J_E0, 20)
    a.andi(J_E0, J_E0, 31)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)                 # host_rs2_s
    a.pop(J_E3)
    a.mov(J_E1, J_S1)
    a.call("jit_alloc_ea_reg")        # J_E0 = shadowed cand r38..r40
    a.mov(J_S1, J_E0)
    a.call("jit_sched_alu_rr")        # cand = op(rs1_s, rs2_s)

    a.label("jbr_ifc_emit_sel")
    # Map skipped insn's rd (J_S0) -> host_rd (J_S0); emit cmp host_br_rs1(J_E4), host_br_rs2(J_E5)
    a.mov(J_E0, J_S0)
    a.call("jit_rv_to_host")
    a.mov(J_S0, J_E0)                 # J_S0 = host_rd, J_S1 = cand
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x170)               # cmp host_br_rs1, host_br_rs2
    a.call("jit_sched_alu_rr")
    # Map J_OP (CC_E/NE/L/GE/B/AE) -> (ASELE/ASELL/ASELB, x=taken_val, y=fall_val)!
    # If branch taken (cond true) -> keep host_rd (J_S0); else -> take cand (J_S1).
    # For negated CCs (NE/GE/AE), swap (x, y) to use the exact positive ASEL* opcode!
    a.mov(J_E0, J_S0)                 # d = host_rd
    a.mov(J_E1, J_S0)                 # x = host_rd (default: positive CC)
    a.mov(J_E2, J_S1)                 # y = cand
    a.movl(J_E3, 0x1A8)               # ASELE
    a.cmpi(J_OP, CC_E)
    a.br_cc(CC_E, "jbr_ifc_do_sel")
    a.cmpi(J_OP, CC_NE)
    a.br_cc(CC_E, "jbr_ifc_swap_sel")
    a.movl(J_E3, 0x1E8)               # ASELL
    a.cmpi(J_OP, CC_L)
    a.br_cc(CC_E, "jbr_ifc_do_sel")
    a.cmpi(J_OP, CC_GE)
    a.br_cc(CC_E, "jbr_ifc_swap_sel")
    a.movl(J_E3, 0x198)               # ASELB
    a.cmpi(J_OP, CC_B)
    a.br_cc(CC_E, "jbr_ifc_do_sel")
    a.label("jbr_ifc_swap_sel")
    a.mov(J_E1, J_S1)                 # swapped: x = cand, y = host_rd
    a.mov(J_E2, J_S0)
    a.label("jbr_ifc_do_sel")
    a.call("jit_sched_alu1_rr")       # ALU1 ASEL*, SAFL_READS_FLAGS!
    a.mov(J_E0, J_S0)
    a.mov(J_E1, 63)
    a.call("jit_align_set_host")
    a.call("jit_inc_insns")           # count the if-converted insn too!
    a.add(J_PC, J_PC, J_IMM)          # advance past BOTH branch and skipped insn!
    a.br("jcb_loop")                  # ZERO branches, superblock continues!

    a.label("jbr_no_ifconv")
    # Peephole: for BEQ/BNE against x0 (r63), fuse preceding `addi rs1, x, -k` into `subi.c`!
    a.cmpi(J_E5, 63)
    a.br_cc(CC_NE, "jbr_emit_cmp")
    a.cmpi(J_OP, CC_E)
    a.br_cc(CC_E, "jbr_try_fuse")
    a.cmpi(J_OP, CC_NE)
    a.br_cc(CC_NE, "jbr_emit_cmp")
    a.label("jbr_try_fuse")
    a.mov(J_E0, J_E4)
    a.call("jit_sched_try_fuse_subic")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jbr_after_cmp")
    a.label("jbr_emit_cmp")
    # Emit cmp host_rs1, host_rs2
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x170)               # cmp
    a.call("jit_sched_alu_rr")
    a.label("jbr_after_cmp")

    # taken_pc -> J_E4, fall_pc -> J_E5, br_prefix -> J_S1
    a.add(J_E4, J_PC, J_IMM)
    a.add(J_E5, J_PC, J_ILEN)
    a.shli(J_S1, J_OP, 25)
    a.orl(J_S1, J_S1, 5 << 29)

    # Case 1: Direct native self-loop backedge (taken_pc == block_start_pc == R_PC)!
    # Per-iteration self-loop unrolling (8x for <= 8-insn loops, 4x for <= 28-insn loops,
    # 2x for <= 56-insn loops, 2x for <= 16-insn FPU loops), including loops with cold
    # loop-exit forward branches targeting outside [R_PC, J_PC] (e.g. strcmp)!
    a.cmp(J_E4, R_PC)
    a.br_cc(CC_NE, "jbr_not_self")
    a.ld_state(R_TMP, OFF_JIT_UNROLL_CNT)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jbr_have_body")
    a.mov(R_TMP2, J_INSNS)            # iter 0: body_insns = J_INSNS
    a.br("jbr_chk_budget")
    a.label("jbr_have_body")
    a.ld_state(R_TMP2, OFF_JIT_UNROLL_BODY)
    a.label("jbr_chk_budget")
    # Tier-1 (cold/first compile): 1x (zero unrolling -> ultra-fast compile & compact I-cache!);
    # Tier-2 (hot blocks promoted via STUB_IRQ): aggressive 8x/4x/2x unrolling!
    a.ld_state(J_E0, OFF_JIT_TIER2)
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jbr_self_close")
    # Never start another unrolled iteration if it would exceed OFF_JIT_BLK_MAX_INSNS!
    a.ld_state(J_E0, OFF_JIT_BLK_MAX_INSNS)
    a.add(R_TMP, J_INSNS, R_TMP2)
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_A, "jbr_self_close")
    a.ld_state(R_TMP, OFF_JIT_UNROLL_CNT)
    # Tier-2 (hot >= 4096 entries): aggressive 8x (<=10), 4x (<=32), 2x (<=72) unrolling!
    a.cmpi(R_TMP2, 10)
    a.br_cc(CC_BE, "jbr_unroll_chk7")
    a.cmpi(R_TMP2, 32)
    a.br_cc(CC_BE, "jbr_unroll_chk3")
    a.cmpi(R_TMP2, 72)
    a.br_cc(CC_A, "jbr_self_close")
    a.cmpi(R_TMP, 1)                  # 33..72 insns/iter (SHA-256 round, CoreMark matmul): unroll 2x!
    a.br_cc(CC_AE, "jbr_self_close")
    a.br("jbr_unroll_guards")
    a.label("jbr_unroll_chk7")
    a.cmpi(R_TMP, 7)                  # <= 10 insns/iter (Sieve, Mem XOR, Quicksort, strcmp): unroll 8x!
    a.br_cc(CC_AE, "jbr_self_close")
    a.br("jbr_unroll_guards")
    a.label("jbr_unroll_chk3")
    a.cmpi(R_TMP, 3)                  # 11..32 insns/iter (SHA-256 w[0..15]/w[16..63], memcpy): unroll 4x!
    a.br_cc(CC_AE, "jbr_self_close")
    a.label("jbr_unroll_guards")
    a.ld_state(R_TMP2, OFF_JIT_FWD_ACTIVE)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jbr_unroll_fwd_ok")
    # Active forward fixups present: allow unrolling ONLY if EVERY active fixup targets
    # strictly outside [R_PC, J_PC] (cold loop-exit branch like strcmp's `beqz a2, exit`)
    # AND plenty of forward fixup slots remain!
    a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
    a.cmpi(R_TMP, JIT_MAX_FWD_FIXUPS - 8)
    a.br_cc(CC_AE, "jbr_self_close")
    a.movl(J_S0, JIT_FWD_FIXUP_BASE)
    a.label("jbr_ufwd_loop")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jbr_unroll_fwd_ok")
    a.addi(R_TMP2, J_S0, 8)
    a.ld32_cms(R_TMP2, R_TMP2)        # target_guest_pc (0 = resolved)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jbr_ufwd_next")
    a.cmp(R_TMP2, R_PC)
    a.br_cc(CC_B, "jbr_ufwd_next")
    a.cmp(R_TMP2, J_PC)
    a.br_cc(CC_BE, "jbr_self_close")  # intra-loop target -> do not unroll!
    a.label("jbr_ufwd_next")
    a.addi(J_S0, J_S0, JIT_FWD_FIXUP_STRIDE)
    a.addi(R_TMP, R_TMP, -1)
    a.br("jbr_ufwd_loop")
    a.label("jbr_unroll_fwd_ok")
    a.ld_state(R_TMP2, OFF_JIT_HAS_BACK_JAL)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_NE, "jbr_self_close")
    a.ld_state(R_TMP2, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jbr_unroll_fp_ok")
    # Small FPU self-loops (<= 16 insns/iter, e.g. 12-insn Mandelbrot): unroll 2x!
    a.cmpi(J_INSNS, 16)
    a.br_cc(CC_A, "jbr_self_close")
    a.ld_state(R_TMP, OFF_JIT_UNROLL_CNT)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_AE, "jbr_self_close")
    a.label("jbr_unroll_fp_ok")
    a.ld_state(R_TMP2, OFF_JIT_FWD_CNT)
    a.add(R_TMP2, R_TMP2, J_STUB_CNT)
    a.cmpi(R_TMP2, JIT_STUB_MAX - 24)
    a.br_cc(CC_AE, "jbr_self_close")
    # Unroll! Save single-iteration body size on iter 0, then increment OFF_JIT_UNROLL_CNT.
    a.ld_state(R_TMP, OFF_JIT_UNROLL_CNT)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jbr_unroll_inc")
    a.st_state(OFF_JIT_UNROLL_BODY, J_INSNS, tmp=R_TMP2)
    a.label("jbr_unroll_inc")
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_UNROLL_CNT, R_TMP)
    a.st_state(OFF_JIT_KNOWN_RA, 63)
    a.st_state(OFF_JIT_SPEC_RA, 63)
    a.st_state(OFF_JIT_RA_DEPTH, 63)
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.st_state(OFF_JIT_SP_DELTA, 63)
    a.addi(R_TMP2, 63, 1)
    a.xor(R_TMP, J_OP, R_TMP2)        # exact TM5800 inverted CC!
    a.shli(J_E3, R_TMP, 25)
    a.orl(J_E3, J_E3, 5 << 29)
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jbr_unroll_fp_exit")
    a.mov(J_E2, J_E5)                 # fall_pc (loop exit)
    a.call("jcg_queue_chain_br_time")
    a.mov(J_E0, R_PC)
    a.call("jit_switch_page")         # ensure J_PHYS_BASE/J_PAGE_END match loop head R_PC!
    a.mov(J_PC, R_PC)                 # restart at loop head for next unrolled iteration!
    a.br("jcb_loop")

    a.label("jbr_unroll_fp_exit")
    # Zero-flush FP unroll exit: hot fallthrough stays in the VLIW window with ZERO `orl R_FP_DIRTY`
    # and ZERO drain NOPs; cold taken exit branches to STUB_FP_BR (host_rd=63) to flush blk_dirty!
    a.call("jcg_alloc_stub")          # J_S0 = stub_ptr
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, J_E3)           # +4: br_prefix1
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_FP_BR)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_FP_BR
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E5)           # +20: arg0 = fall_pc
    a.ld_state(R_TMP2, OFF_JIT_SEG_INSNS)
    a.shli(R_TMP2, R_TMP2, 8)
    a.ori(R_TMP2, R_TMP2, 62)         # host_rd = 62 (skip write in STUB_FP_BR!)
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, R_TMP2)         # +24: arg1 = (seg_insns << 8) | 63
    a.ld_state(R_TMP2, OFF_JIT_FP_BLK_DIRTY)
    a.addi(R_TMP, J_S0, 28)
    a.st32_cms(R_TMP, R_TMP2)         # +28: arg2 = blk_dirty_mask
    a.mov(J_E0, J_S0)                 # patch_ptr = stub+0
    a.addi(J_E1, 63, SAFL_HAS_PATCH_BR | SAFL_READS_FLAGS)
    a.mov(J_E2, 63)
    a.call("jit_sched_br")
    a.mov(J_E0, R_PC)
    a.call("jit_switch_page")
    a.mov(J_PC, R_PC)                 # restart at loop head for next unrolled iteration!
    a.br("jcb_loop")

    a.label("jbr_self_close")
    a.call("jit_fp_flush_for_br")
    a.mov(J_E0, 63)                   # no patch_ptr (target J_BLK_START is already known!)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT)
    a.mov(J_E2, J_BLK_START)
    a.mov(J_E3, J_S1)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.ld_state(R_TMP, OFF_JIT_SUPERBLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SUPERBLOCKS, R_TMP)
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)
    a.call("jcg_queue_chain_br")
    a.br("jit_finish_block")

    # Case 2: Continue compiling fallthrough path into multi-block superblock!
    a.label("jbr_not_self")
    a.call("jit_fp_flush_for_br")
    a.ld_state(R_TMP, OFF_JIT_BLK_MAX_INSNS)
    a.cmp(J_INSNS, R_TMP)
    a.br_cc(CC_AE, "jbr_term_chain")
    a.cmp(J_E5, J_PAGE_END)
    a.br_cc(CC_AE, "jbr_term_chain")
    a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
    a.cmpi(R_TMP, JIT_MAX_FWD_FIXUPS)
    a.br_cc(CC_AE, "jbr_term_chain")
    a.add(R_TMP2, J_STUB_CNT, R_TMP)
    a.cmpi(R_TMP2, JIT_STUB_MAX - 4)
    a.br_cc(CC_AE, "jbr_term_chain")
    # If taken_pc could be in pc_map (backward branch or after backward JAL), check pc_map!
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_LE, "jbr_chk_pcmap")
    a.ld_state(R_TMP, OFF_JIT_HAS_BACK_JAL)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jbr_record_fwd")
    a.label("jbr_chk_pcmap")
    a.mov(J_E0, J_E4)
    a.call("jit_pcmap_find")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jbr_term_chain")

    # Record pending forward branch fixup at JIT_FWD_FIXUP_BASE[fwd_cnt++]
    # Scheduled with SAFL_HAS_PATCH_BR so jit_sched_flush writes the exact br_addr into [J_S0+0]!
    a.label("jbr_record_fwd")
    a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
    a.shli(R_TMP2, R_TMP, 4)          # * 16 (JIT_FWD_FIXUP_STRIDE)
    a.addl(J_S0, R_TMP2, JIT_FWD_FIXUP_BASE)
    a.addi(R_TMP2, J_S0, 4)
    a.st32_cms(R_TMP2, J_S1)          # +4: br_prefix
    a.addi(R_TMP2, J_S0, 8)
    a.st32_cms(R_TMP2, J_E4)          # +8: target_guest_pc
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FWD_CNT, R_TMP)
    a.ld_state(R_TMP, OFF_JIT_FWD_ACTIVE)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FWD_ACTIVE, R_TMP)
    a.mov(J_E0, J_S0)                 # patch_ptr = &fwd_fixup[k].br_addr (+0)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT | SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.mov(J_E3, J_S1)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.ld_state(R_TMP, OFF_JIT_SUPERBLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SUPERBLOCKS, R_TMP)
    a.mov(J_PC, J_E5)
    a.br("jcb_loop")

    a.label("jbr_term_chain")
    # Patchable { br_cc cc, taken_target | addi R_TIME_LO, R_TIME_LO, seg_insns } (Form 3!)
    a.mov(J_E3, J_S1)
    a.mov(J_E2, J_E4)                 # target_guest_pc
    a.call("jcg_queue_chain_br_time")
    # Patchable br fallthrough_target
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)                 # fall_guest_pc
    a.call("jcg_queue_chain_br")
    a.br("jit_finish_block")

    # --- jit_switch_page(J_E0 = new_va) -> J_E0 = 1 if ok else 0 ---
    # Switches active compile page (J_PHYS_BASE, J_PAGE_END) to `new_va`'s 4 KiB page and
    # marks `new_va >> 12` in JIT_CODE_PAGE_BITMAP so `sfence.vma va` invalidates cross-page
    # superblocks accurately! Fast-returns 1 immediately if already on `new_va`'s page.
    # Preserves J_CUR..J_BLK_START (r48..r55), J_E4, J_E5, J_S0, J_S1, J_RD, J_RS1, J_IMM, J_ILEN!
    a.label("jit_switch_page")
    a.addl(R_TMP, J_PAGE_END, (-0x1000) & MASK32)
    a.cmp(J_E0, R_TMP)
    a.br_cc(CC_B, "jspg_cross")
    a.cmp(J_E0, J_PAGE_END)
    a.br_cc(CC_AE, "jspg_cross")
    a.addi(J_E0, 63, 1)
    a.ret()

    a.label("jspg_cross")
    a.push_lr(J_LR)
    a.mov(J_W1, J_E0)                 # save new_va in J_W1 (r40)
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "jspg_sv32")
    # Bare mode: verify [RV_RAM_BASE, RV_RAM_BASE + R_RAM_SIZE)
    a.addl(R_TMP, J_W1, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "jspg_fail")
    a.andl(J_PHYS_BASE, J_W1, 0xFFFFF000)
    a.sub(J_PHYS_BASE, J_PHYS_BASE, R_RAM_OFF)
    a.andl(J_PAGE_END, J_W1, 0xFFFFF000)
    a.addl(J_PAGE_END, J_PAGE_END, 0x1000)
    a.br("jspg_ok")

    a.label("jspg_sv32")
    # Fast ITLB lookup (no sv32_walk needed on ITLB hit!)
    a.andl(J_W0, J_W1, 0xFFFFF000)
    a.shli(R_TMP, R_PRIV, 1)
    a.ori(R_TMP, R_TMP, 1)
    a.or_(J_W0, J_W0, R_TMP)          # expected ITLB tag
    a.shri(R_TMP, J_W1, 12)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.shladd(R_TMP2, R_TMP, R_ITLB, 3)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmp(R_TMP, J_W0)
    a.br_cc(CC_NE, "jspg_itlb_miss")
    a.addi(R_TMP2, R_TMP2, 4)
    a.ld32_cms(J_PHYS_BASE, R_TMP2)
    a.andl(J_PAGE_END, J_W1, 0xFFFFF000)
    a.addl(J_PAGE_END, J_PAGE_END, 0x1000)
    a.br("jspg_mark_bmp")

    a.label("jspg_itlb_miss")
    # Cold cross-page ITLB miss: save ALL compiler state across sv32_walk!
    a.push(J_CUR)
    a.push(J_STUB_PTR)
    a.push(J_STUB_CNT)
    a.push(J_PC)
    a.push(J_INSNS)
    a.push(J_PAGE_END)
    a.push(J_PHYS_BASE)
    a.push(J_BLK_START)
    a.push(J_S0)
    a.push(J_S1)
    a.push(J_E4)
    a.push(J_E5)
    a.push(J_RD)
    a.push(J_RS1)
    a.push(J_IMM)
    a.push(J_ILEN)
    a.push(J_W1)                      # new_va
    a.mov(R_A0, J_W1)                 # va
    a.mov(R_A1, 63)                   # access = INSN
    a.mov(R_A2, J_W0)                 # tag
    a.mov(R_A3, R_ITLB)
    a.call("sv32_walk")               # returns R_M0=status, R_M1=guest_phys
    a.mov(J_E1, R_M0)                 # status
    a.mov(J_E2, R_M1)                 # guest_phys
    a.pop(J_W1)
    a.pop(J_ILEN)
    a.pop(J_IMM)
    a.pop(J_RS1)
    a.pop(J_RD)
    a.pop(J_E5)
    a.pop(J_E4)
    a.pop(J_S1)
    a.pop(J_S0)
    a.pop(J_BLK_START)
    a.pop(J_PHYS_BASE)
    a.pop(J_PAGE_END)
    a.pop(J_INSNS)
    a.pop(J_PC)
    a.pop(J_STUB_CNT)
    a.pop(J_STUB_PTR)
    a.pop(J_CUR)
    a.cmpi(J_E1, 0)
    a.br_cc(CC_NE, "jspg_fail")
    a.andl(J_PHYS_BASE, J_E2, 0xFFFFF000)
    a.andl(J_PAGE_END, J_W1, 0xFFFFF000)
    a.addl(J_PAGE_END, J_PAGE_END, 0x1000)

    a.label("jspg_mark_bmp")
    # Mark `new_va` page in JIT_CODE_PAGE_BITMAP (exact twin of jfb_stubs_done!)
    a.shri(J_W0, J_W1, 17)
    a.shri(R_TMP2, J_W1, 29)
    a.shli(R_TMP2, R_TMP2, 8)
    a.xor(J_W0, J_W0, R_TMP2)
    a.andl(J_W0, J_W0, 0xFFF)
    a.shli(J_W0, J_W0, 2)
    a.addl(J_W0, J_W0, JIT_CODE_PAGE_BITMAP)
    a.shri(R_TMP2, J_W1, 12)
    a.andi(R_TMP2, R_TMP2, 31)
    a.addi(J_E0, 63, 1)
    a.sll(J_E0, J_E0, R_TMP2)
    a.ld32_cms(R_TMP2, J_W0)
    a.or_(R_TMP2, R_TMP2, J_E0)
    a.st32_cms(J_W0, R_TMP2)

    a.label("jspg_ok")
    a.addi(J_E0, 63, 1)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    a.label("jspg_fail")
    a.mov(J_E0, 63)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_ra_stack_pop (leaf): clear KNOWN_RA and pop outer SPEC_RA from JIT_RA_STACK_BASE ---
    a.label("jit_ra_stack_pop")
    a.st_state(OFF_JIT_KNOWN_RA, 63)
    a.ld_state(R_TMP, OFF_JIT_RA_DEPTH)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jrsp_empty")
    a.addi(R_TMP, R_TMP, -1)
    a.st_state(OFF_JIT_RA_DEPTH, R_TMP, tmp=R_TMP2)
    a.shli(R_TMP, R_TMP, 2)
    a.addl(R_TMP, R_TMP, JIT_RA_STACK_BASE)
    a.ld32_cms(R_TMP, R_TMP)
    a.st_state(OFF_JIT_SPEC_RA, R_TMP, tmp=R_TMP2)
    a.ret()
    a.label("jrsp_empty")
    a.st_state(OFF_JIT_SPEC_RA, 63)
    a.ret()

    # --- jcg_jal: J_RD, J_IMM=offset ---
    # 1. If target_pc == block_start_pc: direct native backedge to J_BLK_START!
    # 2. If budget allows and not in pc_map (same-page OR cross-page via jit_switch_page!):
    #    inline JAL (0 branch bundles!) and push return PC onto 4-deep JIT_RA_STACK!
    # 3. Else: chainable branch to target_pc.
    a.label("jcg_jal")
    a.call("jit_fp_flush_and_drain")
    a.call("jit_inc_insns")
    # If J_RD != 0: write (J_PC + J_ILEN) directly into pinned host_rd
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jjal_no_link")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, 63)
    a.add(J_E2, J_PC, J_ILEN)
    a.movl(J_E3, 0x183)               # movl host_rd, link_pc
    a.call("jit_sched_alu0_lit")
    a.label("jjal_no_link")
    a.add(J_E4, J_PC, J_IMM)          # target_pc
    a.cmp(J_E4, R_PC)
    a.br_cc(CC_NE, "jjal_not_self")
    a.mov(J_E0, 63)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT)
    a.mov(J_E2, J_BLK_START)
    a.movl(J_E3, 0x80000000)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.ld_state(R_TMP, OFF_JIT_SUPERBLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SUPERBLOCKS, R_TMP)
    a.br("jit_finish_block")

    a.label("jjal_not_self")
    a.ld_state(R_TMP2, OFF_JIT_BLK_MAX_INSNS)
    a.cmp(J_INSNS, R_TMP2)
    a.br_cc(CC_AE, "jjal_chain")
    # Check if target is already on current page; if cross-page, cap hops (4 Tier-1 / 12 Tier-2)!
    a.addl(R_TMP, J_PAGE_END, (-0x1000) & MASK32)
    a.cmp(J_E4, R_TMP)
    a.br_cc(CC_B, "jjal_try_xpage")
    a.cmp(J_E4, J_PAGE_END)
    a.br_cc(CC_B, "jjal_page_ready")
    a.label("jjal_try_xpage")
    # Tier-1 (cold): 0 cross-page hops (keep cold blocks compact & ~3.5 fault-map entries/blk!);
    # Tier-2 (hot): up to 4 cross-page hops (inline full hot call trees across pages!).
    a.ld_state(J_E0, OFF_JIT_TIER2, tmp=J_W0)
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jjal_chain")
    a.addi(R_TMP2, R_TMP2, -8)
    a.cmp(J_INSNS, R_TMP2)
    a.br_cc(CC_AE, "jjal_chain")
    a.ld_state(R_TMP, OFF_JIT_XPAGE_HOPS)
    a.cmpi(R_TMP, 4)
    a.br_cc(CC_AE, "jjal_chain")
    a.label("jjal_page_ready")
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_LE, "jjal_chk_pcmap")
    a.ld_state(R_TMP, OFF_JIT_HAS_BACK_JAL)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jjal_do_switch")
    a.label("jjal_chk_pcmap")
    a.mov(J_E0, J_E4)
    a.call("jit_pcmap_find")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jjal_chain")
    a.label("jjal_do_switch")
    # Switch active compile page if cross-page (fast 4-insn no-op if same page!)
    a.addl(R_TMP, J_PAGE_END, (-0x1000) & MASK32)
    a.cmp(J_E4, R_TMP)
    a.br_cc(CC_B, "jjal_sw_cross")
    a.cmp(J_E4, J_PAGE_END)
    a.br_cc(CC_B, "jjal_sw_done")
    a.label("jjal_sw_cross")
    a.mov(J_E0, J_E4)
    a.call("jit_switch_page")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jjal_chain")
    a.ld_state(R_TMP, OFF_JIT_XPAGE_HOPS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_XPAGE_HOPS, R_TMP, tmp=R_TMP2)
    a.label("jjal_sw_done")
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_GE, "jjal_do_inline")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_HAS_BACK_JAL, R_TMP)
    a.label("jjal_do_inline")
    # If calling with rd == x1 (ra), push existing SPEC_RA onto 3-deep outer stack and record new RA!
    a.cmpi(J_RD, 1)
    a.br_cc(CC_NE, "jjal_inl_nora")
    a.ld_state(R_TMP2, OFF_JIT_SPEC_RA)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jjal_inl_setra")
    a.ld_state(R_TMP, OFF_JIT_RA_DEPTH)
    a.cmpi(R_TMP, 3)
    a.br_cc(CC_AE, "jjal_inl_setra")
    a.shli(J_W0, R_TMP, 2)
    a.addl(J_W0, J_W0, JIT_RA_STACK_BASE)
    a.st32_cms(J_W0, R_TMP2)          # stack[depth] = outer spec_ra
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_RA_DEPTH, R_TMP, tmp=R_TMP2)
    a.label("jjal_inl_setra")
    a.add(R_TMP, J_PC, J_ILEN)
    a.st_state(OFF_JIT_SPEC_RA, R_TMP, tmp=R_TMP2)
    a.st_state(OFF_JIT_KNOWN_RA, 63, tmp=R_TMP2)
    a.ld_state(R_TMP2, OFF_JIT_FWD_ACTIVE, tmp=R_TMP2)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_NE, "jjal_inl_nora")
    a.st_state(OFF_JIT_KNOWN_RA, R_TMP, tmp=R_TMP2)
    a.label("jjal_inl_nora")
    a.ld_state(R_TMP, OFF_JIT_SUPERBLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SUPERBLOCKS, R_TMP)
    a.mov(J_PC, J_E4)
    a.br("jcb_loop")

    a.label("jjal_chain")
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E4)
    a.call("jcg_queue_chain_br_time")
    a.br("jit_finish_block")

    # --- jcg_jalr: J_RD, J_RS1, J_IMM=offset -> branches to jit_finish_block! ---
    a.label("jcg_jalr")
    # 1. Exact Leaf RET folding: if `ret` (`jalr x0, 0(x1)` / `c.jr x1`) and OFF_JIT_KNOWN_RA != 0,
    #    fold directly back to known return PC via jcg_jal (supports cross-page return!).
    # 2. Speculative RET folding across ra spill/reload: if OFF_JIT_SPEC_RA != 0 (same OR cross-page!),
    #    emit `movl R_M0, spec_ra; cmp r1, R_M0; br.ne STUB_INTERP(J_PC)`, pop outer RA stack,
    #    switch page via jit_switch_page, and continue compiling inline at spec_ra!
    a.cmpi(J_RD, 0)
    a.br_cc(CC_NE, "jjalr_normal")
    a.cmpi(J_RS1, 1)
    a.br_cc(CC_NE, "jjalr_normal")
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jjalr_normal")
    a.ld_state(R_TMP, OFF_JIT_KNOWN_RA)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jjalr_try_spec_ra")
    a.sub(J_IMM, R_TMP, J_PC)
    a.call("jit_ra_stack_pop")
    a.br("jcg_jal")

    a.label("jjalr_try_spec_ra")
    a.ld_state(J_E4, OFF_JIT_SPEC_RA)
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "jjalr_normal")
    a.ld_state(R_TMP, OFF_JIT_BLK_MAX_INSNS)
    a.cmp(J_INSNS, R_TMP)
    a.br_cc(CC_AE, "jjalr_normal")
    a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
    a.add(R_TMP, R_TMP, J_STUB_CNT)
    a.cmpi(R_TMP, JIT_STUB_MAX - 8)
    a.br_cc(CC_AE, "jjalr_normal")
    a.mov(J_E0, J_E4)
    a.call("jit_pcmap_find")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jjalr_normal")
    # Switch compile page back to spec_ra's page BEFORE emitting the speculative RET guard!
    a.mov(J_E0, J_E4)
    a.call("jit_switch_page")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jjalr_normal")
    # Predicted RET hit! Flush FP, emit `movl R_M0, spec_ra; cmp r1, R_M0; br.ne STUB_INTERP(J_PC)`
    a.call("jit_fp_flush_and_drain")
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)               # movl R_M0, spec_ra
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, 1)               # host[x1] == r1
    a.addi(J_E2, 63, R_M0)
    a.movl(J_E3, 0x170)               # cmp r1, R_M0
    a.call("jit_sched_alu_rr")
    a.call("jcg_alloc_stub")          # J_S0 = STUB_INTERP(J_PC) on rare RA mispredict!
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # +4: br.ne
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_INTERP)
    a.st32_cms(R_TMP, R_TMP2)         # +16: STUB_INTERP
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_PC)           # +20: J_PC (exact ret insn!)
    a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0 (br_addr)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT | SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.call("jit_inc_insns")           # count the ret insn on predicted fallthrough!
    a.ld_state(J_E4, OFF_JIT_SPEC_RA)
    a.call("jit_ra_stack_pop")        # restore outer frame's SPEC_RA (if nested call!)
    a.cmp(J_E4, J_PC)
    a.br_cc(CC_AE, "jjalr_spec_fwd")
    a.addi(R_TMP, 63, 1)
    a.st_state(OFF_JIT_HAS_BACK_JAL, R_TMP)
    a.label("jjalr_spec_fwd")
    a.ld_state(R_TMP, OFF_JIT_SUPERBLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_SUPERBLOCKS, R_TMP)
    a.mov(J_PC, J_E4)
    a.br("jcb_loop")
    a.label("jjalr_normal")
    a.call("jit_fp_flush_and_drain")
    a.call("jit_inc_insns")
    # 1. Map rs1 -> J_E4, compute R_PC = (rs1 + imm) & ~1 FIRST (handles rd == rs1!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_E, "jjalr_imm_zero")
    a.addi(J_E0, 63, R_PC)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_sched_add_imm")
    a.addi(J_E4, 63, R_PC)
    a.label("jjalr_imm_zero")
    a.addi(J_E0, 63, R_PC)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFFFFFFE)
    a.movl(J_E3, 0x1A3)               # andl R_PC, src, ~1
    a.call("jit_sched_alu0_lit")
    # 2. If J_RD != 0: write (J_PC + J_ILEN) directly into pinned host_rd
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jjalr_no_link")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, 63)
    a.add(J_E2, J_PC, J_ILEN)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.label("jjalr_no_link")
    # Flush scheduled body (draining load_delay=2) before fixed-layout 64-bit STUB_IC!
    a.addi(J_E0, 63, 1)
    a.call("jit_sched_flush")
    # 3. 4-Entry Polymorphic Inline Cache (IC) for JALR/RET!
    #    +0/+8:   Slot 0 (cmpl R_PC, lit; { br.e target | addi R_TIME_LO, seg_insns })
    #    +16/+24: Slot 1 (cmpl R_PC, lit; br.e target)
    #    +32/+40: Slot 2 (cmpl R_PC, lit; br.e target)
    #    +48/+56: Slot 3 (cmpl R_PC, lit; br.e target)
    #    +64:     br STUB_IC (fills Slots 0..3, then patches +64 -> `br jit_dispatch`!)
    a.call("jcg_alloc_stub")          # J_S0 = stub slot
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_IC)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_IC
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_CUR)          # +20: arg0 = ic_cmp_addr (Slot 0 +0)
    a.push(J_S0)
    # Slot 0 (+0, +8)
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_PC)
    a.movl(J_E2, 0xFFFFFFFF)
    a.movl(J_E3, 0x1F3)               # cmpl
    a.call("jit_emit_alu0_lit")
    a.ld32_cms(J_S0, R_SP)
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, J_CUR)          # +24: arg1 = ic_br_addr (Slot 0 +8)
    a.movl(J_E3, (5 << 29) | (CC_E << 25))
    a.mov(J_E2, 63)
    a.call("jit_emit_br_time")
    # Slots 1, 2, 3 (+16..+56)
    a.addi(J_S1, 63, 3)
    a.label("jcg_jalr_ic_slots")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_PC)
    a.movl(J_E2, 0xFFFFFFFF)
    a.movl(J_E3, 0x1F3)               # cmpl
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, (5 << 29) | (CC_E << 25))
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    a.addi(J_S1, J_S1, -1)
    a.cmpi(J_S1, 0)
    a.br_cc(CC_NE, "jcg_jalr_ic_slots")
    # Miss branch (+64 -> patched to STUB_IC!)
    a.pop(J_S0)
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1 (ic_miss_addr = Slot B + 16)
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, 0x80000000)
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix1
    a.mov(J_E3, R_TMP2)
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    a.br("jit_finish_block")

    # =========================================================================
    # Inline Native TM5800 Hardware FPU Codegen Helpers (`jcg_fp_*`)
    # =========================================================================

    # --- jcg_fp_trans_va: shared Bare / Sv32 DTLB inline translator for FLD/FLW/FSD/FSW ---
    # Inputs: J_E4=va_reg, J_E5=align_mask (3 or 7), J_S1=is_store (0=DTLB_R, 1=DTLB_W)
    # Emits inline translation -> R_T1 (ready for LSU); on miss/misaligned/non-RAM branches to STUB_INTERP.
    # Preserves J_INSN..J_IMM, J_OP, J_CUR..J_BLK_START, J_E4.
    a.label("jcg_fp_trans_va")
    a.push_lr(J_LR)
    a.call("jcg_alloc_stub")          # J_S0 = stub_ptr
    a.push(J_S0)
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_INTERP)
    a.st32_cms(R_TMP, R_TMP2)
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_PC)

    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "jfpt_sv32")

    # Bare mode (align_mask is always 3 or 7; R_T1 is written 3 bundles before exit -> 0 NOPs!)
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, (-RV_RAM_BASE) & MASK32)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_T1)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_RAM_OFF)
    a.movl(J_E3, 0x130)
    a.call("jit_emit_alu0_rr")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x163)               # testi va_reg, align_mask
    a.call("jit_emit_alu0_imm")
    a.ld32_cms(J_S0, R_SP)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, J_CUR)          # br_addr2
    a.addi(R_TMP, J_S0, 12)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # br_prefix2
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x170, 62, R_TMP, R_RAM_SIZE))
    a.call("jit_emit_pair")
    a.ld32_cms(J_S0, R_SP)
    a.st32_cms(J_S0, J_CUR)           # br_addr1
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_AE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # br_prefix1
    a.mov(J_E3, R_TMP2)
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    a.br("jfpt_done")

    # Sv32 DTLB_R / DTLB_W fast path (15 bundles, preserves R_M4 & R_M5!)
    a.label("jfpt_sv32")
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, 12)
    a.movl(J_E3, 0x09B)
    a.call("jit_emit_alu1_imm")
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_TMP)
    a.movl(J_E2, 0x3FF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_TMP2)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_DTLB_R)
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jfpt_dtlb_ok")
    a.addi(J_E2, 63, R_DTLB_W)
    a.label("jfpt_dtlb_ok")
    a.movl(J_E3, 0x058)               # shladd (ALU1!)
    a.call("jit_emit_alu1_rr")
    a.addi(J_E0, 63, R_M2)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFFFF000)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    a.shli(J_E2, R_PRIV, 1)
    a.ori(J_E2, J_E2, 1)
    a.testl(R_SSTATUS, SSTATUS_SUM)
    a.br_cc(CC_E, "jfpt_nosum")
    a.ori(J_E2, J_E2, 4)
    a.label("jfpt_nosum")
    a.cmpi(J_S1, 0)
    a.br_cc(CC_NE, "jfpt_nomxr")
    a.testl(R_SSTATUS, SSTATUS_MXR)
    a.br_cc(CC_E, "jfpt_nomxr")
    a.ori(J_E2, J_E2, 8)
    a.label("jfpt_nomxr")
    a.addi(J_E0, 63, R_M2)
    a.addi(J_E1, 63, R_M2)
    a.movl(J_E3, 0x13B)
    a.call("jit_emit_alu0_imm")
    # Bundle 6: { addi R_TMP2, R_TMP2, 4 | ld32_cms R_M3, R_TMP2 }
    a.movl(J_W0, _imm(0x103, R_TMP2, R_TMP2, 4))
    a.movl(J_W1, W1_LSU_COMMIT | (0x50 << 20) | (R_M3 << 14) | (20 << 8) | (R_TMP2 << 2) | 3)
    a.call("jit_emit_pair")
    # Bundle 7: andl R_TMP, va_reg, 0xFFF
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # Bundle 8: testi va_reg, align_mask
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x163)
    a.call("jit_emit_alu0_imm")
    # Bundle 9: ld32_cms R_T1, R_TMP2
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_TMP2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    # Bundle 10: { br.ne stub (br_addr2) | cmp R_M3, R_M2 }
    a.ld32_cms(J_S0, R_SP)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, J_CUR)
    a.addi(R_TMP, J_S0, 12)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x170, 62, R_M3, R_M2))
    a.call("jit_emit_pair")
    # Bundle 11: nop
    a.call("jit_emit_nop")
    # Bundle 12: { br.ne stub (br_addr1) | or_ R_T1, R_T1, R_TMP }
    a.ld32_cms(J_S0, R_SP)
    a.st32_cms(J_S0, J_CUR)
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x138, R_T1, R_T1, R_TMP))
    a.call("jit_emit_pair")
    # Bundles 13-14: 2 NOPs (lsu_delay=2)
    a.call("jit_emit_2nops")

    a.label("jfpt_done")
    a.pop(J_S0)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fload: inline FLD (J_OP=3) / FLW (J_OP=2) into OFF_F_BASE[J_RD] + w[J_RD] ---
    a.label("jcg_fload")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.call("jit_fp_flush_and_drain")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    # Compute va_reg in J_E4
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jfld_add_imm")
    a.cmpi(J_E4, 63)
    a.br_cc(CC_NE, "jfld_va_ok")
    a.label("jfld_add_imm")
    a.addi(J_E0, 63, R_T0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_add_imm")
    a.addi(J_E4, 63, R_T0)
    a.label("jfld_va_ok")
    a.addi(J_E5, 63, 7)               # align_mask = 7 for FLD
    a.cmpi(J_OP, 3)
    a.br_cc(CC_E, "jfld_mask_ok")
    a.addi(J_E5, 63, 3)               # align_mask = 3 for FLW
    a.label("jfld_mask_ok")
    a.mov(J_S1, 63)                   # is_store = 0 (DTLB_R)
    a.call("jcg_fp_trans_va")
    # Bundle t+0: ld32_phys R_M2, R_T1 (lo word)
    a.addi(J_E0, 63, R_M2)
    a.addi(J_E1, 63, 16)
    a.addi(J_E2, 63, R_T1)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x40)
    a.call("jit_emit_lsu")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_NE, "jfld_is_flw")
    # FLD (11 bundles total after trans_va):
    # t+1: addi R_T2, R_T1, 4
    a.addi(J_E0, 63, R_T2)
    a.addi(J_E1, 63, R_T1)
    a.addi(J_E2, 63, 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    # t+2: addl R_M0, R_STATE, OFF_F_BASE + 8*J_RD
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.shli(J_E2, J_RD, 3)
    a.addl(J_E2, J_E2, s2.OFF_F_BASE)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    # t+3: addi R_M1, R_M0, 4
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M0)
    a.addi(J_E2, 63, 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    # t+4: ld32_phys R_M3, R_T2 (hi word; R_T2 dist=3 >= 3!)
    a.addi(J_E0, 63, R_M3)
    a.addi(J_E1, 63, 16)
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x40)
    a.call("jit_emit_lsu")
    a.br("jfld_store_cms")
    a.label("jfld_is_flw")
    # FLW: t+1 addl R_M0, t+2 addi R_M1, t+3 movl R_M3, 0xFFFFFFFF (NaN-box!)
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.shli(J_E2, J_RD, 3)
    a.addl(J_E2, J_E2, s2.OFF_F_BASE)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M0)
    a.addi(J_E2, 63, 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.addi(J_E0, 63, R_M3)
    a.addi(J_E1, 63, 63)
    a.movl(J_E2, MASK32)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.label("jfld_store_cms")
    # t+5 (or t+4 for FLW): st32_cms R_M0, R_M2
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, R_M2)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    # t+6 (or t+5): andl R_FP_DIRTY, R_FP_DIRTY, ~(1 << J_RD)
    a.addi(R_TMP, 63, 1)
    a.sll(R_TMP, R_TMP, J_RD)
    a.movl(R_TMP2, MASK32)
    a.xor(J_E2, R_TMP, R_TMP2)
    a.addi(J_E0, 63, R_FP_DIRTY)
    a.addi(J_E1, 63, R_FP_DIRTY)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # t+7 (or t+6): st32_cms R_M1, R_M3 (R_M3 dist=3 >= 3 on BOTH FLD & FLW!)
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, R_M3)
    a.addi(J_E2, 63, R_M1)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    # t+8, t+9: 2 NOPs (Rule 9 #p95 st->ld >= 3)
    a.call("jit_emit_2nops")
    # t+10: fld64_cms w[J_RD], R_M0 (op=0x080, d=J_RD, x=4, y=R_M0, k=3)
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 4)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x080)
    a.call("jit_emit_lsu")
    # Mark w[J_RD] ready in +1 cycle (Rule 10: dist >= 2 from fld64_cms)
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 1)
    a.call("jit_fp_mark_w")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fstore: inline FSD (J_OP=3) / FSW (J_OP=2) from w[J_RS2] / OFF_F_BASE[J_RS2] ---
    a.label("jcg_fstore")
    a.push_lr(J_LR)
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.call("jit_fp_prepare_compile")
    a.call("jit_fp_flush_and_drain")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    # 1. Compute va_reg in J_E4 (preserved across jit_fp_store_w30_canon!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jfst_add_imm")
    a.cmpi(J_E4, 63)
    a.br_cc(CC_NE, "jfst_va_ok")
    a.label("jfst_add_imm")
    a.addi(J_E0, 63, R_T0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_add_imm")
    a.addi(J_E4, 63, R_T0)
    a.label("jfst_va_ok")
    # 2. Emit dirty-flush guard for J_RS2 (2 bundles on clean, +5 bundles if dirty)
    a.addi(J_E2, 63, 1)
    a.sll(J_E2, J_E2, J_RS2)          # bit = 1 << J_RS2
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_FP_DIRTY)
    a.movl(J_E3, 0x1E3)               # testl R_FP_DIRTY, (1 << J_RS2)
    a.call("jit_emit_alu0_lit")
    # br.e J_CUR + 48 (skips 5 bundles: fe2d, addl, andl, nop, call)
    a.movl(J_E3, (5 << 29) | (CC_E << 25))
    a.addi(J_E2, J_CUR, 48)
    a.call("jit_emit_br")
    # +8: fe2d|4 w30, w[J_RS2] (records OE/UE/PE in HW FPSR!)
    a.addi(J_E0, 63, 30)
    a.mov(J_E1, 63)
    a.mov(J_E2, J_RS2)
    a.movl(J_E3, 0x3BC)
    a.call("jit_emit_fpu")
    # +16: addl R_M0, R_STATE, OFF_F_BASE + 8*J_RS2
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.shli(J_E2, J_RS2, 3)
    a.addl(J_E2, J_E2, s2.OFF_F_BASE)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    # +24: andl R_FP_DIRTY, R_FP_DIRTY, ~(1 << J_RS2)
    a.addi(R_TMP, 63, 1)
    a.sll(R_TMP, R_TMP, J_RS2)
    a.movl(R_TMP2, MASK32)
    a.xor(J_E2, R_TMP, R_TMP2)
    a.addi(J_E0, 63, R_FP_DIRTY)
    a.addi(J_E1, 63, R_FP_DIRTY)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # +32: nop
    a.call("jit_emit_nop")
    # +40: call jit_fp_store_w30_canon (fst64 inside callee is at dist +7 >= Rule 12's 5!)
    a.movl(J_E3, 0x82000000)
    syms.emit_movl_sym(a, J_E2, "jit_fp_store_w30_canon")
    a.call("jit_emit_br")
    # 3. (+48) Load raw (R_M4, R_M5) from OFF_F_BASE[J_RS2] (preserved across jcg_fp_trans_va!)
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.shli(J_E2, J_RS2, 3)
    a.addl(J_E2, J_E2, s2.OFF_F_BASE)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M0)
    a.addi(J_E2, 63, 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.call("jit_emit_nop")
    a.addi(J_E0, 63, R_M4)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_NE, "jfst_val_ok")
    a.addi(J_E0, 63, R_M5)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_M1)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    a.label("jfst_val_ok")
    # 4. Translate va_reg -> R_T1 (hides load_delay=2 for R_M4/R_M5 completely!)
    a.addi(J_E5, 63, 7)
    a.cmpi(J_OP, 3)
    a.br_cc(CC_E, "jfst_mask_ok")
    a.addi(J_E5, 63, 3)
    a.label("jfst_mask_ok")
    a.addi(J_S1, 63, 1)               # is_store = 1 (DTLB_W)
    a.call("jcg_fp_trans_va")
    # 5. Physical RAM store(s): st32_guest R_T1, R_M4 (+ R_T1+4, R_M5 for FSD)
    a.addi(J_E0, 63, 24)
    a.addi(J_E1, 63, R_M4)
    a.addi(J_E2, 63, R_T1)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_NE, "jfst_done")
    a.addi(J_E0, 63, R_T2)
    a.addi(J_E1, 63, R_T1)
    a.addi(J_E2, 63, 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.call("jit_emit_2nops")
    a.addi(J_E0, 63, 24)
    a.addi(J_E1, 63, R_M5)
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    a.label("jfst_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_binop: J_OP=tm5_fpu_op|4 (0x344/0x34C/0x324/0x32C), J_RD, J_RS1, J_RS2 ---
    a.label("jcg_fp_binop")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.cmpi(J_RS2, 25)
    a.br_cc(CC_AE, "jfpb_rs2_mem")
    # Fast scheduled path: co-bundles FPU in ALU1 alongside integer ALU0/LSU with ZERO flush!
    a.mov(J_E0, J_RD)
    a.mov(J_E1, J_RS1)
    a.mov(J_E2, J_RS2)
    a.mov(J_E3, J_OP)
    a.call("jit_sched_fpu")
    a.br("jfpb_mark_dirty")
    a.label("jfpb_rs2_mem")
    # Unpinned RV32 f25..f31: load authoritative f64 from state[OFF_FPR + rs2*8] into scratch w25!
    a.addi(J_E0, 63, 1)
    a.call("jit_sched_flush")
    a.mov(J_E0, J_RS1)
    a.call("jit_fp_wait_w")
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.shli(J_E2, J_RS2, 3)
    a.addl(J_E2, J_E2, s2.OFF_F_BASE)
    a.movl(J_E3, 0x183)               # addl R_M0, R_STATE, OFF_FPR + rs2*8
    a.call("jit_emit_alu0_lit")
    a.call("jit_emit_2nops")          # Rule 3: lsu_delay=2 for R_M0
    a.movl(J_W0, _rr(0x100, 62, 63, 63))
    a.movl(J_W1, W1_LSU_COMMIT | (0x080 << 20) | (25 << 14) | (4 << 8) | (R_M0 << 2) | 3)  # fld64_cms w25, [R_M0]
    a.call("jit_emit_pair")
    a.call("jit_emit_2nops")          # Rule 4/Quirk 1.2: load_delay=2 for w25
    a.mov(J_E0, J_RD)
    a.mov(J_E1, J_RS1)
    a.addi(J_E2, 63, 25)
    a.mov(J_E3, J_OP)
    a.call("jit_emit_fpu")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 3)               # Rule 11: ready at +4 bundles (+3 cycles after emit)
    a.call("jit_fp_mark_w")
    a.label("jfpb_mark_dirty")
    a.mov(J_E0, J_RD)
    a.call("jit_fp_mark_dirty")
    a.addi(J_E0, 63, 31)              # bit 31 = HW FPSR may have sticky flags
    a.call("jit_fp_mark_dirty")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_unop: J_OP=tm5_fpu_op (0x3EC fsqrt|4 / 0x350 fmovf / 0x360 fchs), J_RD, J_RS1 ---
    a.label("jcg_fp_unop")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.mov(J_E0, J_RD)
    a.mov(J_E1, J_RS1)
    a.cmpl(J_OP, 0x3EC)               # FSQRT|4 encodes wx=0 (pass 63=unused), wy=rs1
    a.br_cc(CC_NE, "jfpu_wx_ok")
    a.addi(J_E1, 63, 63)
    a.label("jfpu_wx_ok")
    a.mov(J_E2, J_RS1)
    a.mov(J_E3, J_OP)
    a.call("jit_sched_fpu")
    a.mov(J_E0, J_RD)
    a.call("jit_fp_mark_dirty")
    a.cmpl(J_OP, 0x3EC)
    a.br_cc(CC_NE, "jfpu_ret")
    a.addi(J_E0, 63, 31)              # FSQRT|4 updates HW FPSR
    a.call("jit_fp_mark_dirty")
    a.label("jfpu_ret")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_cmp: J_OP=(0=FLE.D, 1=FLT.D, 2=FEQ.D), J_RD(int GPR), J_RS1, J_RS2 ---
    a.label("jcg_fp_cmp")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.addi(J_E0, 63, 1)
    a.call("jit_sched_flush")
    a.mov(J_E0, J_RS1)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RS2)
    a.call("jit_fp_wait_w")
    a.addi(J_E0, 63, 31)              # FCOM|4 / FUCOM|4 may set HW FPSR.IE (NV)
    a.call("jit_fp_mark_dirty")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_NE, "jfpcmp_has_rd")
    # rd == x0: still emit FCOM|4 or FUCOM|4 so NaN raises NV in HW FPSR!
    a.mov(J_E0, 63)
    a.mov(J_E1, J_RS1)
    a.mov(J_E2, J_RS2)
    a.movl(J_E3, 0x36C)               # FUCOM|4
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jfpcmp_x0_emit")
    a.movl(J_E3, 0x35C)               # FCOM|4
    a.label("jfpcmp_x0_emit")
    a.call("jit_emit_fpu")
    a.br("jfpcmp_done")
    a.label("jfpcmp_has_rd")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)                 # host_rd
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jfpcmp_feq")
    # Try fusing `FLE.D/FLT.D rd, rs1, rs2` + `BNE/BEQ rd, x0, off` / `C.BNEZ/C.BEQZ rd', off` into FCOM|4 + FBRCC!
    # Eliminates `jit_fp_flush_and_drain` + `orl R_FP_DIRTY` + `cmp` + `br` on hot Mandelbrot loops!
    a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
    a.add(R_TMP, R_TMP, J_STUB_CNT)
    a.cmpi(R_TMP, JIT_STUB_MAX - 8)
    a.br_cc(CC_AE, "jfpcmp_ord_plain")
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")           # J_E0 = insn2, J_E1 = len2
    a.mov(J_S1, 63)                   # J_S1 = is_beq (0 = BNE/C.BNEZ, 1 = BEQ/C.BEQZ)
    a.cmpi(J_E1, 2)
    a.br_cc(CC_E, "jfpcmp_try_cbnez")
    a.cmpi(J_E1, 4)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    # 32-bit BNE (0x1063) or BEQ (0x0063) rs1_2, rs2_2, imm: one operand == J_RD and other == 0
    a.andl(R_TMP, J_E0, 0x707F)
    a.cmpl(R_TMP, 0x1063)
    a.br_cc(CC_E, "jfpcmp_b_ops")
    a.cmpl(R_TMP, 0x0063)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    a.addi(J_S1, 63, 1)               # BEQ!
    a.label("jfpcmp_b_ops")
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)          # rs1_2
    a.shri(R_TMP2, J_E0, 20)
    a.andi(R_TMP2, R_TMP2, 31)        # rs2_2
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "jfpcmp_bne_swap")
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    a.br("jfpcmp_bne_dec")
    a.label("jfpcmp_bne_swap")
    a.cmp(R_TMP2, J_RD)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    a.label("jfpcmp_bne_dec")
    # Decode B-type imm13 -> J_E4
    a.srai(J_E4, J_E0, 31)
    a.shli(J_E4, J_E4, 12)
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 1)
    a.shli(R_TMP, R_TMP, 11)
    a.or_(J_E4, J_E4, R_TMP)
    a.shri(R_TMP, J_E0, 25)
    a.andi(R_TMP, R_TMP, 0x3F)
    a.shli(R_TMP, R_TMP, 5)
    a.or_(J_E4, J_E4, R_TMP)
    a.shri(R_TMP, J_E0, 8)
    a.andi(R_TMP, R_TMP, 0xF)
    a.shli(R_TMP, R_TMP, 1)
    a.or_(J_E4, J_E4, R_TMP)
    a.br("jfpcmp_fuse_chk_tgt")
    a.label("jfpcmp_try_cbnez")
    # 16-bit C.BNEZ (0xE001) or C.BEQZ (0xC001) rd_p, imm9
    a.andl(R_TMP, J_E0, 0xE003)
    a.cmpl(R_TMP, 0xE001)
    a.br_cc(CC_E, "jfpcmp_cb_ops")
    a.cmpl(R_TMP, 0xC001)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    a.addi(J_S1, 63, 1)               # C.BEQZ!
    a.label("jfpcmp_cb_ops")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 7)
    a.addi(R_TMP, R_TMP, 8)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "jfpcmp_ord_plain")
    # Decode CB-type imm9 -> J_E4: [12]=b8, [6:5]=b7:6, [2]=b5, [11:10]=b4:3, [4:3]=b2:1
    a.shri(J_E4, J_E0, 12)
    a.andi(J_E4, J_E4, 1)
    a.shli(J_E4, J_E4, 8)
    a.shri(R_TMP, J_E0, 5)
    a.andi(R_TMP, R_TMP, 3)
    a.shli(R_TMP, R_TMP, 6)
    a.or_(J_E4, J_E4, R_TMP)
    a.shri(R_TMP, J_E0, 2)
    a.andi(R_TMP, R_TMP, 1)
    a.shli(R_TMP, R_TMP, 5)
    a.or_(J_E4, J_E4, R_TMP)
    a.shri(R_TMP, J_E0, 10)
    a.andi(R_TMP, R_TMP, 3)
    a.shli(R_TMP, R_TMP, 3)
    a.or_(J_E4, J_E4, R_TMP)
    a.shri(R_TMP, J_E0, 3)
    a.andi(R_TMP, R_TMP, 3)
    a.shli(R_TMP, R_TMP, 1)
    a.or_(J_E4, J_E4, R_TMP)
    a.shli(J_E4, J_E4, 23)
    a.srai(J_E4, J_E4, 23)
    a.label("jfpcmp_fuse_chk_tgt")
    # target_pc = (J_PC + J_ILEN) + J_E4; skip if target == R_PC (self-loop) or intra-block forward!
    a.add(R_TMP, J_PC, J_ILEN)
    a.add(J_E4, R_TMP, J_E4)          # J_E4 = target_pc
    a.cmp(J_E4, R_PC)
    a.br_cc(CC_E, "jfpcmp_ord_plain")
    # Fused 3-bundle hot path: FCOM|4(rs2, rs1); addi host_rd, 63, is_beq; fbrcc.{cc^is_beq} STUB_FP_BR!
    a.push(J_E1)                      # save len2
    a.call("jcg_alloc_stub")          # J_S0 = stub_ptr
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_FP_BR)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_FP_BR
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E4)           # +20: arg0 = target_pc
    a.ld_state(R_TMP2, OFF_JIT_SEG_INSNS)
    a.addi(R_TMP2, R_TMP2, 2)         # includes this fp_cmp + fused branch!
    a.shli(R_TMP2, R_TMP2, 8)
    a.or_(R_TMP2, R_TMP2, J_E5)       # (seg_insns << 8) | host_rd
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jfpcmp_arg1_ok")
    a.ori(R_TMP2, R_TMP2, 0x40)       # bit 6 = 1 -> stub sets host_rd = 0 (BEQ/C.BEQZ taken!)
    a.label("jfpcmp_arg1_ok")
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, R_TMP2)         # +24: arg1 = (seg_insns << 8) | (is_beq << 7) | host_rd
    a.ld_state(R_TMP2, OFF_JIT_FP_BLK_DIRTY)
    a.addi(R_TMP, J_S0, 28)
    a.st32_cms(R_TMP, R_TMP2)         # +28: arg2 = blk_dirty_mask
    a.push(J_S0)
    # 1. FCOM|4(rs2, rs1)
    a.mov(J_E0, 63)
    a.mov(J_E1, J_RS2)
    a.mov(J_E2, J_RS1)
    a.movl(J_E3, 0x35C)
    a.call("jit_emit_fpu")
    # 2. addi host_rd, 63, is_beq (fills Rule 13 FCOM -> FBRCC >= 2 AND gives exact host_rd on fallthrough!)
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_S1)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    # 3. fbrcc.{(CC_AE if FLE else CC_A) ^ is_beq} STUB_FP_BR (patched by jfb_emit_stubs!)
    a.pop(J_S0)
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1 = J_CUR
    a.addi(J_E3, 63, CC_AE)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "jfpcmp_fuse_cc")
    a.addi(J_E3, 63, CC_A)
    a.label("jfpcmp_fuse_cc")
    a.xor(J_E3, J_E3, J_S1)           # flip AE<->B (FLE) and A<->BE (FLT) when BEQ/C.BEQZ!
    a.shli(R_TMP2, J_E3, 25)
    a.orl(R_TMP2, R_TMP2, 6 << 29)    # FBRCC prefix (op=6, CMIT=0!)
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix1
    a.mov(J_E2, 63)
    a.call("jit_emit_fbrcc")
    a.pop(J_E0)                       # len2
    a.call("jit_consume_fused_insn")
    a.br("jfpcmp_rec_wr")

    a.label("jfpcmp_ord_plain")
    # FLE.D (cc=CC_AE=3) / FLT.D (cc=CC_A=7): FCOM|4(rs2, rs1); addi host_rd, 1; fbrcc +16; mov host_rd, 0
    a.mov(J_E0, 63)
    a.mov(J_E1, J_RS2)                # swapped!
    a.mov(J_E2, J_RS1)
    a.movl(J_E3, 0x35C)               # FCOM|4
    a.call("jit_emit_fpu")
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)
    a.movl(J_E3, 0x103)               # addi host_rd, 63, 1 (fills Rule 13 FCOM->FBRCC delay!)
    a.call("jit_emit_alu0_imm")
    a.addi(J_E3, 63, CC_AE)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "jfpcmp_ord_br")
    a.addi(J_E3, 63, CC_A)
    a.label("jfpcmp_ord_br")
    a.addi(J_E2, J_CUR, 16)
    a.call("jit_emit_fbrcc")
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov host_rd, 0
    a.call("jit_emit_alu0_rr")
    a.br("jfpcmp_rec_wr")
    a.label("jfpcmp_feq")
    # FEQ.D: FUCOM|4(rs1, rs2); mov host_rd, 0; fbrcc.ne +24; fbrcc.b +16; addi host_rd, 1
    a.mov(J_E0, 63)
    a.mov(J_E1, J_RS1)
    a.mov(J_E2, J_RS2)
    a.movl(J_E3, 0x36C)               # FUCOM|4
    a.call("jit_emit_fpu")
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov host_rd, 0 (fills Rule 13!)
    a.call("jit_emit_alu0_rr")
    a.addi(J_E3, 63, CC_NE)
    a.addi(J_E2, J_CUR, 24)
    a.call("jit_emit_fbrcc")
    a.addi(J_E3, 63, CC_B)
    a.addi(J_E2, J_CUR, 16)
    a.call("jit_emit_fbrcc")
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)
    a.movl(J_E3, 0x103)               # addi host_rd, 63, 1
    a.call("jit_emit_alu0_imm")
    a.label("jfpcmp_rec_wr")
    # Notify Track B VLIW scheduler that host_rd (J_E5) was just written at cycle 15 (lsu_delay=2!)
    a.mov(J_E0, J_E5)
    a.call("jit_sched_record_ext_wr")
    a.label("jfpcmp_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # Part 2: Inline ECALL / SRET / Hot CSR Codegen (Zero 31-Reg Sync!)
    # =========================================================================

    # --- jcg_ecall: U-mode -> jit_ecall_u_fast; S-mode -> jit_ecall_s_fast (SBI SET_TIMER fast path) ---
    a.label("jcg_ecall")
    a.call("jit_fp_flush_and_drain")
    a.call("jit_inc_insns")
    a.ld_state(R_TMP, OFF_JIT_FAST_ECALLS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FAST_ECALLS, R_TMP)
    a.addi(J_E0, 63, 2)               # drain load/lsu/st_cms before fast-path ecall exit!
    a.call("jit_sched_flush")
    # movl R_PC, J_PC
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_PC)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_NE, "jecall_smode")
    syms.emit_movl_sym(a, J_E2, "jit_ecall_u_fast")
    a.call("jit_emit_br_time")
    a.br("jit_finish_block")
    a.label("jecall_smode")
    syms.emit_movl_sym(a, J_E2, "jit_ecall_s_fast")
    a.call("jit_emit_br_time")
    a.br("jit_finish_block")

    # --- jcg_sret: S-mode only (R_PRIV >= 1 checked by caller) -> jit_sret_fast ---
    a.label("jcg_sret")
    a.call("jit_fp_flush_and_drain")
    a.call("jit_inc_insns")
    a.ld_state(R_TMP, OFF_JIT_FAST_SRETS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FAST_SRETS, R_TMP)
    a.addi(J_E0, 63, 2)               # drain load/lsu/st_cms before fast-path sret exit!
    a.call("jit_sched_flush")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_sret_fast")
    a.call("jit_emit_br_time")
    a.br("jit_finish_block")

    # --- jcg_csr_term_recheck: terminate block after sstatus/sie write -> jit_csr_recheck_irq ---
    a.label("jcg_csr_term_recheck")
    a.call("jit_fp_flush_and_drain")
    a.call("jit_inc_insns")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.add(J_E2, J_PC, J_ILEN)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_csr_recheck_irq")
    a.call("jit_emit_br_time")
    a.br("jit_finish_block")

    # --- jcg_csr_cms_ram(J_OP=f3, J_RD, J_RS1=rs1/uimm, J_E4=cms_off) -> J_E0=is_write (0 or 1) ---
    # Compiles CSRRW/CSRRS/CSRRC/CSRRWI/CSRRSI/CSRRCI on CMS-RAM CSRs (sscratch, sepc, scause,
    # stval, stvec, sie, sip) directly inside JIT_SCHED_SLOTS (0 VLIW flushes, 0 hardcoded NOPs)!
    a.label("jcg_csr_cms_ram")
    a.push_lr(J_LR)
    a.ld_state(R_TMP, OFF_JIT_FAST_CSRS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FAST_CSRS, R_TMP)
    a.andi(J_S1, J_OP, 3)             # op2: 1=RW, 2=RS, 3=RC
    a.cmpi(J_S1, 1)
    a.br_cc(CC_E, "jccr_is_wr")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_NE, "jccr_is_wr")

    # Fast Path A: Pure READ (is_write == 0)
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jccr_ret_ro")
    a.addi(J_E0, 63, R_T2)
    a.addi(J_E1, 63, R_STATE)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)               # addl R_T2, R_STATE, off
    a.call("jit_sched_alu0_lit")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")          # J_E0 = host_rd
    a.addi(J_E1, 63, 20)              # #p95 CMS RAM
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)                # ld32_cms host_rd, R_T2
    a.call("jit_sched_lsu")
    a.label("jccr_ret_ro")
    a.mov(J_E0, 63)                   # is_write = 0
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    a.label("jccr_is_wr")
    # Check Fast Path B: Pure WRITE (op2 == 1 && J_RD == 0)
    a.cmpi(J_S1, 1)
    a.br_cc(CC_NE, "jccr_rmw")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_NE, "jccr_rmw")
    a.addi(J_E0, 63, R_T2)
    a.addi(J_E1, 63, R_STATE)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)               # addl R_T2, R_STATE, off
    a.call("jit_sched_alu0_lit")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jccr_pw_reg")
    # CSRRWI x0, csr, uimm
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_RS1)
    a.movl(J_E3, 0x103)               # addi R_T1, 63, uimm
    a.call("jit_sched_alu_imm")
    a.addi(J_E0, 63, 12)              # #p95 CMS RAM store
    a.addi(J_E1, 63, R_T1)
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)                # st32_cms R_T2, R_T1
    a.call("jit_sched_lsu")
    a.br("jccr_ret_wr")
    a.label("jccr_pw_reg")
    # CSRRW x0, csr, rs1
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E0)                 # x = host_rs1
    a.addi(J_E0, 63, 12)              # d = 12 (#p95 CMS RAM store)
    a.addi(J_E2, 63, R_T2)            # y = R_T2
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)                # st32_cms R_T2, host_rs1
    a.call("jit_sched_lsu")
    a.br("jccr_ret_wr")

    # General Path C: Read-Modify-Write (CSRRW rd!=0, CSRRS, CSRRC, or immediate variants)
    a.label("jccr_rmw")
    a.addi(J_E0, 63, R_T2)
    a.addi(J_E1, 63, R_STATE)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)               # addl R_T2, R_STATE, off
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, R_T0)            # R_T0 = old CSR value
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)                # ld32_cms R_T0, R_T2
    a.call("jit_sched_lsu")

    a.cmpi(J_S1, 1)                   # RW / RWI?
    a.br_cc(CC_NE, "jccr_rmw_rsrc")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jccr_rmw_rw_reg")
    # CSRRWI rd, csr, uimm
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_RS1)
    a.movl(J_E3, 0x103)
    a.call("jit_sched_alu_imm")
    a.br("jccr_rmw_st_t1")
    a.label("jccr_rmw_rw_reg")
    # CSRRW rd, csr, rs1 (handles rd == rs1 like `csrrw sp, sscratch, sp` via WAR scoreboard!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E0)
    a.addi(J_E0, 63, 12)
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)                # st32_cms R_T2, host_rs1
    a.call("jit_sched_lsu")
    a.br("jccr_rmw_wb")

    a.label("jccr_rmw_rsrc")
    a.cmpi(J_S1, 2)                   # RS / RSI?
    a.br_cc(CC_NE, "jccr_rmw_rc")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jccr_rmw_rs_reg")
    # CSRRSI: ori R_T1, R_T0, uimm
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.mov(J_E2, J_RS1)
    a.movl(J_E3, 0x13B)
    a.call("jit_sched_alu_imm")
    a.br("jccr_rmw_st_t1")
    a.label("jccr_rmw_rs_reg")
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.movl(J_E3, 0x138)               # or_ R_T1, R_T0, host_rs1
    a.call("jit_sched_alu_rr")
    a.br("jccr_rmw_st_t1")

    a.label("jccr_rmw_rc")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jccr_rmw_rc_reg")
    # CSRRCI: andl R_T1, R_T0, ~uimm
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.movl(R_TMP, MASK32)
    a.xor(J_E2, J_RS1, R_TMP)
    a.movl(J_E3, 0x1A3)               # andl
    a.call("jit_sched_alu0_lit")
    a.br("jccr_rmw_st_t1")
    a.label("jccr_rmw_rc_reg")
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.movl(J_E3, 0x110)               # andn R_T1, R_T0, host_rs1
    a.call("jit_sched_alu_rr")

    a.label("jccr_rmw_st_t1")
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, R_T1)
    a.addi(J_E2, 63, R_T2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)                # st32_cms R_T2, R_T1
    a.call("jit_sched_lsu")

    a.label("jccr_rmw_wb")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jccr_ret_wr")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, R_T0)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov host_rd, R_T0
    a.call("jit_sched_alu_rr")
    a.label("jccr_ret_wr")
    a.addi(J_E0, 63, 1)               # is_write = 1
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_cvt_dw: FCVT.D.W (J_RS2=0) / FCVT.D.WU (J_RS2=1), J_RD(fp), J_RS1(int) ---
    a.label("jcg_fp_cvt_dw")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)                 # host_rs1
    # t+0: addl R_M0, R_STATE, OFF_FP_SCRATCH
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.movl(J_E2, s2.OFF_FP_SCRATCH)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.cmpi(J_RS2, 0)
    a.br_cc(CC_NE, "jfpcvt_wu")
    # Signed int32 -> f64 (9 bundles): 2 NOPs, st32_cms, 2 NOPs, fild32_cms w30, nop, fl2e rd, w30
    a.call("jit_emit_2nops")
    a.addi(J_E0, 63, 12)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    a.call("jit_emit_2nops")
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 4)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 2)               # k=2 (int32)
    a.movl(J_E3, 0x088)               # fild32_cms
    a.call("jit_emit_lsu")
    a.call("jit_emit_nop")
    a.mov(J_E0, J_RD)
    a.mov(J_E1, 63)
    a.addi(J_E2, 63, 30)
    a.movl(J_E3, 0x3A8)               # fl2e
    a.call("jit_emit_fpu")
    a.br("jfpcvt_done")
    a.label("jfpcvt_wu")
    # Unsigned int32 -> f64 (10 bundles): addi R_M1, nop, st lo, st hi=0, 2 NOPs, fild64 w30, nop, fx2e
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M0)
    a.addi(J_E2, 63, 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.call("jit_emit_nop")
    a.addi(J_E0, 63, 12)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, R_M1)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")
    a.call("jit_emit_2nops")
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 4)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)               # k=3 (int64)
    a.movl(J_E3, 0x088)               # fild64_cms
    a.call("jit_emit_lsu")
    a.call("jit_emit_nop")
    a.mov(J_E0, J_RD)
    a.mov(J_E1, 63)
    a.addi(J_E2, 63, 30)
    a.movl(J_E3, 0x3B0)               # fx2e
    a.call("jit_emit_fpu")
    a.label("jfpcvt_done")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 3)
    a.call("jit_fp_mark_w")
    a.mov(J_E0, J_RD)
    a.call("jit_fp_mark_dirty")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_fma: J_OP=(0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD), J_RD, J_RS1, J_RS2, J_IMM=rs3 ---
    # Zero-flush inline exact 80-bit IEEE-754 binary64 FMA fast path + cold STUB_FMA slow path!
    # Operates directly on live w[rs1], w[rs2], w[rs3] with ZERO call/ret, ZERO a/b/c spill,
    # ZERO dirty-reg flush, and ZERO FPCR CMS-RAM stores! Falls out to cold STUB_FMA (<0.1%)
    # on Inf/NaN/0/ovf/udf/cancellation/midpoint-tie without touching w[rs1]/w[rs2]/w[rs3]/w[rd]!
    a.label("jcg_fp_fma")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")

    # Allocate cold STUB_FMA: arg0=(op<<24)|(rd<<16)|(rs1<<8)|rs2, arg2=rs3
    a.call("jcg_alloc_stub")          # J_S0 = stub_ptr
    a.push(J_S0)
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_FMA)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_FMA
    a.shli(R_TMP2, J_OP, 24)
    a.shli(R_TMP, J_RD, 16)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.shli(R_TMP, J_RS1, 8)
    a.or_(R_TMP2, R_TMP2, R_TMP)
    a.or_(R_TMP2, R_TMP2, J_RS2)
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, R_TMP2)         # +20: arg0
    a.addi(R_TMP, J_S0, 28)
    a.st32_cms(R_TMP, J_IMM)          # +28: arg2 = rs3

    # --- ZERO-FLDCR Exact Dekker TwoProduct + Knuth TwoSum + Sterbenz Fast Path for ALL 4 FMA Ops! ---
    # Schedule setup s0..s3 (`addl R_M0`, `addl R_M4`, `addi R_M5`, `fld64_cms w26`) directly into
    # JIT_SCHED_SLOTS so they dual-issue with preceding FPU/ALU ops (hiding 4 cycles of setup & latency!),
    # then flush(0) so fld64_cms w26 is at t <= -1 (guaranteed dist >= 3 to t=2 `fmul w28, a, w26`!).
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.movl(J_E2, OFF_JIT_FMA_SPLIT)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, R_M4)
    a.addi(J_E1, 63, R_STATE)
    a.movl(J_E2, s2.OFF_FP_SCRATCH)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, R_M5)
    a.addi(J_E1, 63, R_M4)
    a.addi(J_E2, 63, 8)
    a.movl(J_E3, 0x103)
    a.call("jit_sched_alu_imm")
    # Schedule `fld64_cms w26, [R_M0]` directly via jit_sched_place (d=63 avoids integer SB[26],
    # y=R_M0 enforces lsu_delay=2 & Rule 9 st_cms_delay=2 automatically!).
    a.movl(J_W0, (0x080 << 20) | (26 << 14) | (4 << 8) | (R_M0 << 2) | 3)
    a.movl(J_E3, (63 << 16) | (63 << 8) | R_M0)
    a.addi(J_E2, 63, SAFL_IS_LD_CMS)
    a.addi(J_E1, 63, SKIND_LSU_LD)
    a.call("jit_sched_place")
    a.mov(J_E0, 63)                   # flush(0): emit setup & preceding FPU ops with 0 extra drain NOPs!
    a.call("jit_sched_flush")
    a.mov(J_E0, J_RS1)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RS2)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_IMM)
    a.call("jit_fp_wait_w")

    def _dfpu(op: int, d: int, x_reg: int, y_reg: int, x_is_var: bool = False, y_is_var: bool = False) -> None:
        a.addi(J_E0, 63, d)
        if x_is_var:
            a.mov(J_E1, x_reg)
        else:
            a.addi(J_E1, 63, x_reg)
        if y_is_var:
            a.mov(J_E2, y_reg)
        else:
            a.addi(J_E2, 63, y_reg)
        a.movl(J_E3, op)
        a.call("jit_emit_fpu")

    # t=0: fmul w31, a, b (p_hi, rdy 4)
    _dfpu(0x320, 31, J_RS1, J_RS2, x_is_var=True, y_is_var=True)
    # t=1: nop (guarantees Quirk 1.2 dist >= 3 from fld64_cms w26 at <= -1 to t=2!)
    a.call("jit_emit_nop")
    # t=2: fmul w28, a, w26 (ta, dist=2 from fld64_cms! rdy 6)
    _dfpu(0x320, 28, J_RS1, 26, x_is_var=True)
    # t=3: fmul w29, b, w26 (tb, dist=3 from fld64_cms! rdy 7)
    _dfpu(0x320, 29, J_RS2, 26, x_is_var=True)
    # t=4: s = p_hi + c (FMADD/FNMADD) or p_hi - c (FMSUB/FNMSUB), dist=4 from w31! rdy 8
    a.shri(R_TMP, J_OP, 1)
    a.xor(R_TMP, R_TMP, J_OP)
    a.movl(J_E3, 0x340)               # fadd
    a.testi(R_TMP, 1)
    a.br_cc(CC_E, "jfma_t4_emit")
    a.movl(J_E3, 0x348)               # fsub
    a.label("jfma_t4_emit")
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 31)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_fpu")
    # t=5: fst80_hi [R_M5], w31 (p_hi_se, dist=5 from w31 at t=0!)
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, 31)
    a.addi(J_E2, 63, R_M5)
    a.addi(J_S0, 63, 1)
    a.movl(J_E3, 0x094)
    a.call("jit_emit_lsu")
    # t=6: fsub w26, w28, a (da = ta - a, dist=4 from w28! rdy 10)
    _dfpu(0x348, 26, 28, J_RS1, y_is_var=True)
    # t=7: fsub w27, w29, b (db = tb - b, dist=4 from w29! rdy 11)
    _dfpu(0x348, 27, 29, J_RS2, y_is_var=True)
    # t=8: ld32_cms R_T1, R_M5 (p_hi_se, dist=3 from fst80_hi at t=5! rdy 11)
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_M5)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    # t=9: fst80_hi [R_M4], w30 (s_se, dist=5 from w30 at t=4!)
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, 30)
    a.addi(J_E2, 63, R_M4)
    a.addi(J_S0, 63, 1)
    a.movl(J_E3, 0x094)
    a.call("jit_emit_lsu")
    # t=10: fsub w28, w28, w26 (ah = ta - da, rdy 14)
    _dfpu(0x348, 28, 28, 26)
    # t=11: fsub w29, w29, w27 (bh = tb - db, rdy 15)
    _dfpu(0x348, 29, 29, 27)
    # t=12: ld32_cms R_M2, R_M4 (s_se, dist=3 from fst80_hi at t=9! rdy 15)
    a.addi(J_E0, 63, R_M2)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_M4)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    # t=13: andl R_T1, R_T1, 0x7FFF (exp_p, dist=5 from ld32_cms)
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T1)
    a.movl(J_E2, 0x7FFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # t=14: fsub w26, a, w28 (al = a - ah, rdy 18)
    _dfpu(0x348, 26, J_RS1, 28, x_is_var=True)
    # t=15: fsub w27, b, w29 (bl = b - bh, rdy 19)
    _dfpu(0x348, 27, J_RS2, 29, x_is_var=True)
    # t=16: fmul w25, w28, w29 (hh = ah * bh, rdy 20)
    _dfpu(0x320, 25, 28, 29)
    # t=17: andl R_M2, R_M2, 0x7FFF (exp_s, dist=5 from ld32_cms)
    a.addi(J_E0, 63, R_M2)
    a.addi(J_E1, 63, R_M2)
    a.movl(J_E2, 0x7FFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # t=18: form=2 dual-issue { fmul w29, w26, w29 (lh=al*bh, rdy 22) | addi R_M1, R_M2, 50 (exp_s+50, Sterbenz!) }
    a.movl(J_W0, (0x320 << 20) | (29 << 14) | (26 << 8) | (29 << 2))
    a.movl(J_W1, W1_ALU0_COMMIT | _imm(0x103, R_M1, R_M2, 50))
    a.call("jit_emit_pair")
    # t=19: form=2 dual-issue { fmul w28, w28, w27 (hl=ah*bl, rdy 23) | cmp 62, R_T1, R_M1 (exp_p > exp_s+50?) }
    a.movl(J_W0, (0x320 << 20) | (28 << 14) | (28 << 8) | (27 << 2))
    a.movl(J_W1, W1_ALU0_COMMIT | _rr(0x170, 62, R_T1, R_M1))
    a.call("jit_emit_pair")
    # t=20: fsub w25, w25, w31 (e1 = hh - p_hi, rdy 24)
    _dfpu(0x348, 25, 25, 31)
    # t=21: fmul w26, w26, w27 (ll = al * bl, rdy 25)
    _dfpu(0x320, 26, 26, 27)
    # t=22: fsub w27, w30, w31 (v = s - p_hi, rdy 26)
    _dfpu(0x348, 27, 30, 31)
    # t=23: br.a slow_jump (+216 -> t=50!) (checks exp_p > exp_s + 50; flags from t=19 intact!)
    a.movl(J_E3, (5 << 29) | (CC_A << 25))
    a.addl(J_E2, J_CUR, 216)
    a.call("jit_emit_br")
    # t=24: fadd w25, w25, w29 (e2 = e1 + lh, rdy 28)
    _dfpu(0x340, 25, 25, 29)
    # t=25: addl R_TMP, R_M2, (-0x3C02) & MASK32
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_M2)
    a.movl(J_E2, (-0x3C02) & MASK32)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    # t=26: fsub w29, w30, w27 (u = s - v, preserves w26 = ll! rdy 30)
    _dfpu(0x348, 29, 30, 27)
    # t=27: w = c - v (FMADD/FNMADD) or -w = c + v (FMSUB/FNMSUB), rdy 31
    a.shri(R_TMP, J_OP, 1)
    a.xor(R_TMP, R_TMP, J_OP)
    a.movl(J_E3, 0x348)               # fsub
    a.testi(R_TMP, 1)
    a.br_cc(CC_E, "jfma_t27_emit")
    a.movl(J_E3, 0x340)               # fadd
    a.label("jfma_t27_emit")
    a.addi(J_E0, 63, 27)
    a.mov(J_E1, J_IMM)
    a.addi(J_E2, 63, 27)
    a.call("jit_emit_fpu")
    # t=28: fadd w25, w25, w28 (e3 = e2 + hl, dist=4 from t=24! Exact Dekker TwoProduct order! rdy 32)
    _dfpu(0x340, 25, 25, 28)
    # t=29: cmpl R_TMP, 0x07FC (checks 0x3C02 <= exp_s <= 0x43FD -> normal f64 with headroom & no Inf/NaN!)
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.movl(J_E2, 0x07FC)
    a.movl(J_E3, 0x1F3)
    a.call("jit_emit_alu0_lit")
    # t=30: fsub w29, w31, w29 (q = p_hi - u, dist=4 from t=26! rdy 34)
    _dfpu(0x348, 29, 31, 29)
    # t=31: br.ae slow_jump (+152 -> t=50!)
    a.movl(J_E3, (5 << 29) | (CC_AE << 25))
    a.addl(J_E2, J_CUR, 152)
    a.call("jit_emit_br")
    # t=32: fadd w25, w25, w26 (p_lo = e3 + ll, dist=4 from t=28! 100% exact 53-bit p_lo! rdy 36)
    _dfpu(0x340, 25, 25, 26)
    # t=33: fchs w30, w30 for FNMSUB/FNMADD (J_OP & 2), else nop (0 extra cycles! w30 unused t=27..49!)
    a.testi(J_OP, 2)
    a.br_cc(CC_E, "jfma_t33_nop")
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 30)              # x=y: FCHS takes the magnitude from x and only the sign from y (QUIRKS 1.6)
    a.addi(J_E2, 63, 30)
    a.movl(J_E3, 0x360)               # fchs w30, w30 (no |4!)
    a.call("jit_emit_fpu")
    a.br("jfma_t34")
    a.label("jfma_t33_nop")
    a.call("jit_emit_nop")
    a.label("jfma_t34")
    # t=34: s_lo = q + w (FMADD/FNMADD) or q - (-w) (FMSUB/FNMSUB), dist=4 from t=30! rdy 38
    a.shri(R_TMP, J_OP, 1)
    a.xor(R_TMP, R_TMP, J_OP)
    a.movl(J_E3, 0x340)               # fadd
    a.testi(R_TMP, 1)
    a.br_cc(CC_E, "jfma_t34_emit")
    a.movl(J_E3, 0x348)               # fsub
    a.label("jfma_t34_emit")
    a.addi(J_E0, 63, 26)
    a.addi(J_E1, 63, 29)
    a.addi(J_E2, 63, 27)
    a.call("jit_emit_fpu")
    # t=35..t=37: 3 NOPs (wait for s_lo at t=38)
    a.call("jit_emit_2nops")
    a.call("jit_emit_nop")
    # t=38: fadd w26, w26, w25 (err = s_lo + p_lo, dist=4 from t=34, dist=6 from t=32! rdy 42, FIST at 43!)
    _dfpu(0x340, 26, 26, 25)
    # t=39..t=42: 4 NOPs (Rule 11: FPU -> FIST.local.64 >= 5!)
    a.call("jit_emit_2nops")
    a.call("jit_emit_2nops")
    # t=43: form=1 { fchs w26, w26 (for FNMSUB/FNMADD) or NOP | FIST.local.64 [local5+8], w26 (dist=5 from t=38!) }
    # (FIST reads pre-fchs w26 in same cycle; fchs ready at t=47, so t=46 br.ne -> t=51 has dist=4 >= Rule 11!)
    a.movl(J_W0, TM5_NOP)
    a.testi(J_OP, 2)
    a.br_cc(CC_E, "jfma_t43_emit")
    a.movl(J_W0, (0x360 << 20) | (26 << 14) | (26 << 8) | (26 << 2))  # fchs w26, w26 (dist=5 from t=38!)
    a.label("jfma_t43_emit")
    a.movl(J_W1, 0xA8F75A08)
    a.call("jit_emit_pair")
    # t=44: LDR.local R_M1, [local5+8] (mantissa_lo, rdy 45)
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, 21)
    a.addi(J_E2, 63, 8)
    a.movl(J_E3, 0x053)
    a.call("jit_emit_lsu_imm")
    # t=45: form=1 dual-issue { cmpi 62, R_M1, 0 (ALU1) | LDR.local R_TMP, [local5+9] (mantissa_hi, rdy 46) }
    a.movl(J_W0, _imm(0x173, 62, R_M1, 0))
    a.movl(J_W1, W1_LSU_COMMIT | (0x053 << 20) | (R_TMP << 14) | (21 << 8) | 9)
    a.call("jit_emit_pair")
    # t=46: form=3 dual-issue { br.ne +40 (to t=51 fadd|4!) | cmpi 62, R_TMP, 0 (ALU0) }
    a.addi(J_W0, J_CUR, 40)
    a.shri(J_W0, J_W0, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.orl(J_W0, J_W0, (5 << 29) | (CC_NE << 25))
    a.movl(J_W1, 0xE0000000 | _imm(0x173, 62, R_TMP, 0))
    a.call("jit_emit_pair")
    # t=47: br.e +32 (to t=51 fadd|4!) (err == 0 exact fast hit!)
    a.movl(J_E3, (5 << 29) | (CC_E << 25))
    a.addi(J_E2, J_CUR, 32)
    a.call("jit_emit_br")
    # t=48: testl 62, R_TMP, 0x3FFFFFFF (midpoint ties ONLY have lo==0 & hi in {0x80000000, 0xC0000000}!)
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.movl(J_E2, 0x3FFFFFFF)
    a.movl(J_E3, 0x1E3)
    a.call("jit_emit_alu0_lit")
    # t=49: br.ne +16 (to t=51 fadd|4!) (non-tie falls straight into fadd|4; tie falls through to t=50 slow_jump!)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.addi(J_E2, J_CUR, 16)
    a.call("jit_emit_br")
    # t=50 (`slow_jump`): patchable `br STUB_FMA` (stub+0 = J_CUR, stub+4 = 0x80000000!)
    a.label("jfma_emit_slow_jump")
    a.pop(J_S0)
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1 = slow_jump
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, 0x80000000)
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix1 = BR
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    # t=51: FAST EXACT HIT! fadd|4 w[J_RD], w30, w26 -> FALLS STRAIGHT THROUGH (ZERO br done!)
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 30)
    a.addi(J_E2, 63, 26)
    a.movl(J_E3, 0x344)               # fadd|4
    a.call("jit_emit_fpu")
    # t=52 (`done`): record return_native_pc = J_CUR at stub+24!
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, J_CUR)          # +24: arg1 = return_native_pc
    # Mark w[J_RD] ready at +3 (fadd|4 just emitted at -1 -> +3 = exact dist 4 >= Rule 11!)
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 3)
    a.call("jit_fp_mark_w")
    a.mov(J_E0, J_RD)
    a.call("jit_fp_mark_dirty")
    a.addi(J_E0, 63, 31)              # HW FPSR dirty
    a.call("jit_fp_mark_dirty")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_csr_sstatus(J_OP=f3, J_RD, J_RS1=rs1/uimm) -> J_E0=need_recheck (0 or 1) ---
    a.label("jcg_csr_sstatus")
    a.push_lr(J_LR)
    a.ld_state(R_TMP, OFF_JIT_FAST_CSRS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FAST_CSRS, R_TMP)
    # Fast inline scheduled path for `csrci sstatus, uimm` with rd==x0 (e.g. `csrci sstatus, SIE`):
    # uimm is 0..31 -> cannot clear SUM/MXR/FS or set SIE -> ZERO VLIW flush, ZERO block exit!
    a.cmpi(J_OP, 7)                   # CSRRCI?
    a.br_cc(CC_NE, "jcss_chk_csrsi")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_NE, "jcss_general")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_E, "jcss_ret_inline")
    a.addi(J_E0, 63, R_SSTATUS)
    a.addi(J_E1, 63, R_SSTATUS)
    a.movl(R_TMP, MASK32)
    a.xor(J_E2, J_RS1, R_TMP)
    a.movl(J_E3, 0x1A3)               # andl R_SSTATUS, R_SSTATUS, ~uimm
    a.call("jit_sched_alu0_lit")
    a.label("jcss_ret_inline")
    a.mov(J_E0, 63)                   # need_recheck = 0 (stay inside superblock!)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # Fast inline scheduled path for `csrsi sstatus, 2` (local_irq_enable in do_trap_ecall_u!):
    # Sets SIE inline, checks OFF_SIP==0 inline, cold-branches to STUB_SSTATUS (recheck_irq) only if SIP!=0!
    a.label("jcss_chk_csrsi")
    a.cmpi(J_OP, 6)                   # CSRRSI?
    a.br_cc(CC_NE, "jcss_general")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_NE, "jcss_general")
    a.cmpi(J_RS1, s2.SSTATUS_SIE)
    a.br_cc(CC_NE, "jcss_general")
    a.addi(J_E0, 63, R_SSTATUS)
    a.addi(J_E1, 63, R_SSTATUS)
    a.addi(J_E2, 63, s2.SSTATUS_SIE)
    a.movl(J_E3, 0x13B)               # ori R_SSTATUS, R_SSTATUS, SIE
    a.call("jit_sched_alu_imm")
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.movl(J_E2, s2.OFF_SIP)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)                # ld32_cms R_M0, OFF_SIP
    a.call("jit_sched_lsu")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_M0)
    a.mov(J_E2, 63)
    a.movl(J_E3, 0x173)               # cmpi R_M0, 0
    a.call("jit_sched_alu_imm")
    a.call("jcg_alloc_stub")
    a.addi(R_TMP, J_S0, 4)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, J_E3)           # +4: br.ne
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_SSTATUS)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_SSTATUS
    a.add(R_TMP2, J_PC, J_ILEN)
    a.ori(R_TMP2, R_TMP2, 1)          # bit 0 = 1 -> jit_csr_recheck_irq
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, R_TMP2)         # +20: arg0 = next_pc | 1
    a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0
    a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.call("jit_sched_br")
    a.br("jcss_ret_inline")

    a.label("jcss_general")
    for r in (J_OP, J_RD, J_RS1):
        a.push(r)
    a.call("jit_fp_flush_and_drain")  # the guard below may leave the block: FP registers written so far count as dirty
    for r in (J_RS1, J_RD, J_OP):
        a.pop(r)
    a.addi(J_E0, 63, 2)               # drain VLIW window before raw inline sstatus emit!
    a.call("jit_sched_flush")
    a.andi(J_S1, J_OP, 3)             # op2: 1=RW, 2=RS, 3=RC
    a.mov(J_E4, 63)                   # is_write = 0
    a.cmpi(J_S1, 1)
    a.br_cc(CC_E, "jcss_mark_wr")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_E, "jcss_chk_nop")
    a.label("jcss_mark_wr")
    a.addi(J_E4, 63, 1)
    a.label("jcss_chk_nop")
    # If !is_write && J_RD == 0: no-op!
    a.or_(R_TMP, J_E4, J_RD)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jcss_done")

    # Compute old = R_SSTATUS & SSTATUS_MASK into R_T0 (plus SD if J_RD != 0)
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, R_SSTATUS)
    a.movl(J_E2, s2.SSTATUS_MASK)
    a.movl(J_E3, 0x1A3)               # andl R_T0, R_SSTATUS, SSTATUS_MASK
    a.call("jit_emit_alu0_lit")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcss_do_wr")
    # Set SSTATUS_SD (bit 31) in R_T0 if (R_T0 & SSTATUS_FS) == SSTATUS_FS
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_T0)
    a.movl(J_E2, s2.SSTATUS_FS)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.movl(J_E2, s2.SSTATUS_FS)
    a.movl(J_E3, 0x1F3)               # cmpl
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.addi(J_E2, J_CUR, 16)
    a.call("jit_emit_br")
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, R_T0)
    a.movl(J_E2, s2.SSTATUS_SD)
    a.movl(J_E3, 0x1BB)               # orl R_T0, R_T0, SSTATUS_SD
    a.call("jit_emit_alu0_lit")

    a.label("jcss_do_wr")
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "jcss_wb")
    a.cmpi(J_S1, 1)                   # RW / RWI
    a.br_cc(CC_NE, "jcss_wr_rsrc")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jcss_rw_reg")
    a.addi(J_E0, 63, R_SSTATUS)
    a.addi(J_E1, 63, 63)
    a.andl(J_E2, J_RS1, s2.SSTATUS_MASK)
    a.movl(J_E3, 0x183)               # movl R_SSTATUS, uimm & SSTATUS_MASK
    a.call("jit_emit_alu0_lit")
    a.br("jcss_wb")
    a.label("jcss_rw_reg")
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E0)
    a.addi(J_E0, 63, R_SSTATUS)
    a.movl(J_E2, s2.SSTATUS_MASK)
    a.movl(J_E3, 0x1A3)               # andl R_SSTATUS, host_rs1, SSTATUS_MASK
    a.call("jit_emit_alu0_lit")
    a.br("jcss_wb")

    a.label("jcss_wr_rsrc")
    a.cmpi(J_S1, 2)                   # RS / RSI
    a.br_cc(CC_NE, "jcss_wr_rc")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jcss_rs_reg")
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.mov(J_E2, J_RS1)
    a.movl(J_E3, 0x13B)               # ori R_T1, R_T0, uimm
    a.call("jit_emit_alu0_imm")
    a.br("jcss_mask_sstatus")
    a.label("jcss_rs_reg")
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.movl(J_E3, 0x138)               # or_ R_T1, R_T0, host_rs1
    a.call("jit_emit_alu0_rr")
    a.br("jcss_mask_sstatus")

    a.label("jcss_wr_rc")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "jcss_rc_reg")
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.movl(R_TMP, MASK32)
    a.xor(J_E2, J_RS1, R_TMP)
    a.movl(J_E3, 0x1A3)               # andl R_T1, R_T0, ~uimm
    a.call("jit_emit_alu0_lit")
    a.br("jcss_mask_sstatus")
    a.label("jcss_rc_reg")
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E2, J_E0)
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, R_T0)
    a.movl(J_E3, 0x110)               # andn R_T1, R_T0, host_rs1
    a.call("jit_emit_alu0_rr")

    a.label("jcss_mask_sstatus")
    a.addi(J_E0, 63, R_SSTATUS)
    a.addi(J_E1, 63, R_T1)
    a.movl(J_E2, s2.SSTATUS_MASK)
    a.movl(J_E3, 0x1A3)               # andl R_SSTATUS, R_T1, SSTATUS_MASK
    a.call("jit_emit_alu0_lit")

    a.label("jcss_wb")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcss_done")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.push(J_E0)
    a.addi(J_E1, 63, R_T0)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov host_rd, R_T0 (after host_rs1 consumed!)
    a.call("jit_emit_alu0_rr")
    a.pop(J_E0)
    a.call("jit_sched_record_ext_wr")
    a.label("jcss_done")
    # CSRRCI (J_OP==7) clears only bits 0..4 (never sets SIE, never touches SUM/MXR/FS) -> no block exit!
    a.cmpi(J_OP, 7)
    a.br_cc(CC_NE, "jcss_chk_inline_guard")
    a.mov(J_E4, 63)
    a.br("jcss_ret_e4")
    # Inline cold-guarded CSRRC (J_OP==3, e.g. handle_exception) & CSRRW (J_OP==1, e.g. ret_from_exception):
    # Stays in the superblock whenever SUM/MXR/FS bits aren't cleared 1->0 (and SIE isn't set for CSRRW)!
    a.label("jcss_chk_inline_guard")
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "jcss_ret_e4")
    a.cmpi(J_OP, 3)                   # CSRRC
    a.br_cc(CC_E, "jcss_emit_guard")
    a.cmpi(J_OP, 1)                   # CSRRW
    a.br_cc(CC_NE, "jcss_ret_e4")
    a.label("jcss_emit_guard")
    # R_TMP = (R_T0 & ~R_SSTATUS) & (SUM | MXR | FS).  FS: the FP code after this write was compiled for FS = Dirty and
    # must trap, or set Dirty again.  Not in the kernel, which has no inline FP and clears FS on every trap entry.
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_T0)
    a.addi(J_E2, 63, R_SSTATUS)
    a.movl(J_E3, 0x110)               # andn R_TMP, R_T0, R_SSTATUS
    a.call("jit_emit_alu0_rr")
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_TMP)
    a.movl(J_E2, s2.SSTATUS_SUM | s2.SSTATUS_MXR)
    _emit_br_if_sv32_kernel(a, "jcss_guard_mask")
    a.movl(J_E2, s2.SSTATUS_SUM | s2.SSTATUS_MXR | s2.SSTATUS_FS)
    a.label("jcss_guard_mask")
    a.movl(J_E3, 0x1A3)               # andl R_TMP, R_TMP, SUM|MXR(|FS)
    a.call("jit_emit_alu0_lit")
    a.cmpi(J_OP, 1)                   # CSRRW also checks new SIE == 1
    a.br_cc(CC_NE, "jcss_guard_cmp")
    a.addi(J_E0, 63, R_TMP2)
    a.addi(J_E1, 63, R_SSTATUS)
    a.addi(J_E2, 63, s2.SSTATUS_SIE)
    a.movl(J_E3, 0x123)               # andi R_TMP2, R_SSTATUS, SIE
    a.call("jit_emit_alu0_imm")
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_TMP2)
    a.movl(J_E3, 0x138)               # or_ R_TMP, R_TMP, R_TMP2
    a.call("jit_emit_alu0_rr")
    a.label("jcss_guard_cmp")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.mov(J_E2, 63)
    a.movl(J_E3, 0x173)               # cmpi R_TMP, 0
    a.call("jit_emit_alu0_imm")
    a.call("jcg_alloc_stub")
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1 = J_CUR (emitted raw right below!)
    a.addi(R_TMP, J_S0, 4)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, J_E3)           # +4: br.ne
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_SSTATUS)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_SSTATUS
    a.add(R_TMP2, J_PC, J_ILEN)       # bit 0 = 0 -> jit_sstatus_recheck
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, R_TMP2)         # +20: arg0 = next_pc
    a.mov(J_E2, 63)
    a.call("jit_emit_br")             # placeholder br.ne patched by jit_finish_block!
    a.mov(J_E4, 63)                   # need_recheck = 0 (stay in superblock!)
    a.label("jcss_ret_e4")
    a.mov(J_E0, J_E4)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_csr_time(J_E4 = 0 for low / 1 for high, J_RD) ---
    a.label("jcg_csr_time")
    a.push_lr(J_LR)
    a.ld_state(R_TMP, OFF_JIT_FAST_CSRS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FAST_CSRS, R_TMP)
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jct_done")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.call("jit_drain_seg_insns")     # flush pending R_TIME_LO delta so rdtime is accurate!
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "jct_lo")
    a.movl(J_E3, 0x82000000)          # call jit_sync_time_hi (leaf, preserves all 31 GPRs!)
    syms.emit_movl_sym(a, J_E2, "jit_sync_time_hi")
    a.call("jit_emit_br")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.push(J_E0)
    a.addi(J_E1, 63, R_TIME_HI)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")
    a.pop(J_E0)
    a.call("jit_sched_record_ext_wr")
    a.br("jct_done")
    a.label("jct_lo")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.push(J_E0)
    a.addi(J_E1, 63, R_TIME_LO)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")
    a.pop(J_E0)
    a.call("jit_sched_record_ext_wr")
    a.label("jct_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()


# =============================================================================
# 4. Main Basic-Block Compiler (`jit_compile_block`): RV32I + RV32C Decoders + Stub Emitter
# =============================================================================

def _emit_jit_compiler(
    a: RV32Asm,
    syms: _JitTargetTable,
    *,
    debug_vga: bool = False,
    vga_sel: int = 25,
    enable_hw_tlb: bool = False,
    hw_tsc_time: bool = False,
) -> None:
    """Emit `jit_compile_block`: translates a basic block starting at `R_PC` into
    native TM5800 VLIW bundles, publishes all touched 64B cache lines, inserts into
    the TB lookup table, and returns `J_E0 = blk_start` (or `0` to interpret)."""

    a.label("jit_compile_block")
    a.push_lr(J_LR)
    # Spill live runtime R_FP_DIRTY (r61) around compile-time Track B scheduler (uses r61 as scratch!)
    a.st_state(s2.OFF_JIT_FP_DIRTY, R_FP_DIRTY)
    if debug_vga:
        a.vga_mark(14, "C", vga_sel=vga_sel, attr=0x4F)

    # 1. Check code cache (and HW-TLB fault map) headroom; flush if >= watermark
    a.ld_state(J_CUR, OFF_JIT_CURSOR)
    a.cmpl(J_CUR, JIT_CODE_WATERMARK)
    a.br_cc(CC_AE, "jcb_need_flush")
    if enable_hw_tlb:
        a.ld_state(R_TMP, OFF_JIT_FAULT_CNT)
        a.cmpl(R_TMP, JIT_FAULT_MAP_WATERMARK)
        a.br_cc(CC_B, "jcb_space_ok")
    else:
        a.br("jcb_space_ok")
    a.label("jcb_need_flush")
    a.ld_state(R_TMP, OFF_JIT_FL_FULL)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FL_FULL, R_TMP)
    a.call("jit_flush")
    a.movl(J_CUR, JIT_CODE_BASE)
    a.label("jcb_space_ok")

    # 2. Translate R_PC's 4 KiB page ONCE to get J_PHYS_BASE (bail to interp on fault!)
    a.cmpi(R_SATP, 0)
    a.br_cc(CC_L, "jcb_trans_sv32")
    # Bare mode: check R_PC in [RV_RAM_BASE, RV_RAM_BASE + R_RAM_SIZE)
    a.addl(R_TMP, R_PC, (-RV_RAM_BASE) & MASK32)
    a.cmp(R_TMP, R_RAM_SIZE)
    a.br_cc(CC_AE, "jcb_bail_zero")
    a.andl(J_PHYS_BASE, R_PC, 0xFFFFF000)
    a.sub(J_PHYS_BASE, J_PHYS_BASE, R_RAM_OFF)
    a.br("jcb_page_ok")

    a.label("jcb_trans_sv32")
    # Check ITLB first
    a.andl(R_M2, R_PC, 0xFFFFF000)
    a.shli(R_TMP, R_PRIV, 1)
    a.ori(R_TMP, R_TMP, 1)
    a.or_(R_M2, R_M2, R_TMP)           # expected ITLB tag
    a.shri(R_TMP, R_PC, 12)
    a.andl(R_TMP, R_TMP, 0x3FF)
    a.shladd(R_TMP2, R_TMP, R_ITLB, 3)
    a.ld32_cms(R_M3, R_TMP2)
    a.cmp(R_M3, R_M2)
    a.br_cc(CC_NE, "jcb_itlb_miss")
    a.addi(R_TMP2, R_TMP2, 4)
    a.ld32_cms(J_PHYS_BASE, R_TMP2)
    a.br("jcb_page_ok")

    a.label("jcb_itlb_miss")
    # Call sv32_walk(R_A0=R_PC, R_A1=0, R_A2=tag, R_A3=R_ITLB) -> R_M0=status, R_M1=guest_phys
    a.push(J_CUR)                     # save J_CUR (R_A0) across sv32_walk!
    a.mov(R_A0, R_PC)
    a.mov(R_A1, 63)                   # access = INSN
    a.mov(R_A2, R_M2)                 # tag
    a.mov(R_A3, R_ITLB)
    a.call("sv32_walk")
    a.pop(J_CUR)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "jcb_bail_zero")   # page fault or non-RAM -> let interpreter trap!
    a.andl(J_PHYS_BASE, R_M1, 0xFFFFF000)

    a.label("jcb_page_ok")
    # 3. Initialize block compilation state (J_CUR is ALWAYS 16B aligned from JIT_CODE_BASE /
    #    jfb_stubs_done -> ZERO writes before instruction #0 so jcb_bail_zero never dirties
    #    a live 64B cache line (Rule 7)!).
    a.st_state(OFF_JIT_FP_BLK_USED, 63)
    a.st_state(OFF_JIT_FP_CYC, 63)
    a.mov(J_BLK_START, J_CUR)
    a.mov(J_PC, R_PC)
    a.mov(J_INSNS, 63)
    a.st_state(OFF_JIT_SEG_INSNS, 63)
    a.st_state(OFF_JIT_FWD_CNT, 63)
    a.st_state(OFF_JIT_FWD_ACTIVE, 63)
    a.st_state(OFF_JIT_HAS_BACK_JAL, 63)
    a.st_state(OFF_JIT_KNOWN_RA, 63)
    a.st_state(OFF_JIT_SPEC_RA, 63)
    a.st_state(OFF_JIT_RA_DEPTH, 63)
    a.st_state(OFF_JIT_XPAGE_HOPS, 63)
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.st_state(OFF_JIT_SP_DELTA, 63)
    a.st_state(OFF_JIT_UNROLL_CNT, 63)
    a.st_state(OFF_JIT_UNROLL_BODY, 63)
    a.st_state(OFF_JIT_EA_ROT, 63)
    # Set block insn budget: 112 for Tier-1, 232 for Tier-2 hot blocks!
    a.ld_state(R_TMP2, OFF_JIT_TIER2)
    a.addi(R_TMP, 63, JIT_MAX_BLOCK_INSNS)
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jcb_set_maxinsns")
    a.movl(R_TMP, JIT_TIER2_MAX_INSNS)
    a.label("jcb_set_maxinsns")
    a.st_state(OFF_JIT_BLK_MAX_INSNS, R_TMP, tmp=R_TMP2)
    a.call("jit_align_clear_all")
    a.call("jit_sched_reset")
    a.andl(J_PAGE_END, R_PC, 0xFFFFF000)
    a.addl(J_PAGE_END, J_PAGE_END, 0x1000)
    a.movl(J_STUB_PTR, JIT_STUB_QUEUE_BASE)
    a.mov(J_STUB_CNT, 63)

    # Reserve 2 bundles (16 bytes) at J_BLK_START for IRQ prologue WITHOUT writing
    # to the code cache yet (Rule 7 real-silicon fix). `jit_finish_block` populates both.
    a.addi(J_CUR, J_CUR, 16)
    a.call("jcg_alloc_stub")          # J_S0 = stub 0 (STUB_IRQ)
    a.addi(R_TMP, J_BLK_START, 8)
    a.st32_cms(J_S0, R_TMP)           # +0: br_addr = J_BLK_START + 8
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_LE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix = br.le
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_IRQ)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_IRQ
    a.mov(R_TMP2, R_PC)
    a.ld_state(R_TMP, OFF_JIT_TIER2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jcb_irq_arg0")
    a.ori(R_TMP2, R_TMP2, 1)          # Tier-1 bit 0 = 1 -> eligible for Tier-2 promotion on 2nd IRQ hit!
    a.label("jcb_irq_arg0")
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, R_TMP2)         # +20: arg0 = blk_start_guest_pc | (1 if Tier-1 else 0)

    # =========================================================================
    # Main Instruction Compile Loop (Multi-Block Superblock Compiler!)
    # =========================================================================
    a.label("jcb_loop")
    # 1. Check block insn limit, page boundary, and stub queue headroom
    a.ld_state(R_TMP, OFF_JIT_BLK_MAX_INSNS)
    a.cmp(J_INSNS, R_TMP)
    a.br_cc(CC_AE, "jcb_end_fallthrough")
    a.cmp(J_PC, J_PAGE_END)
    a.br_cc(CC_AE, "jcb_end_fallthrough")
    a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
    a.add(R_TMP, R_TMP, J_STUB_CNT)
    a.cmpi(R_TMP, JIT_STUB_MAX - 4)
    a.br_cc(CC_AE, "jcb_end_fallthrough")
    # Keep OFF_JIT_SEG_INSNS < 120 so every `addi R_TIME_LO, R_TIME_LO, seg_insns`
    # stays strictly within signed imm8 (-128..+127) even in 232-insn Tier-2 blocks!
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.cmpi(R_TMP, 120)
    a.br_cc(CC_B, "jcb_seg_ok")
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.addi(J_E0, 63, R_TIME_LO)
    a.addi(J_E1, 63, R_TIME_LO)
    a.mov(J_E2, R_TMP)
    a.movl(J_E3, 0x103)
    a.call("jit_sched_alu_imm")
    a.label("jcb_seg_ok")

    # 2. Check if J_PC is already in pc_map (ONLY possible when a backward JAL was inlined!)
    a.ld_state(R_TMP, OFF_JIT_HAS_BACK_JAL)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jcb_no_cycle")
    a.cmp(J_PC, R_PC)
    a.br_cc(CC_NE, "jcb_chk_interior_cycle")
    a.call("jit_fp_flush_and_drain")
    a.mov(J_E0, 63)
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT)
    a.mov(J_E2, J_BLK_START)
    a.movl(J_E3, 0x80000000)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.br("jit_finish_block")
    a.label("jcb_chk_interior_cycle")
    a.mov(J_E0, J_PC)
    a.call("jit_pcmap_find")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_NE, "jcb_end_fallthrough")
    a.label("jcb_no_cycle")

    # 3. Resolve any active intra-block forward branch fixups targeting J_PC!
    # CRITICAL VLIW boundary: flush scheduled window (drain_mode=2) on any matching label
    # so pending ops finish BEFORE the join, fwd_fixup.br_addr is populated, and J_CUR is exact!
    a.ld_state(R_TMP, OFF_JIT_FWD_ACTIVE)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jcb_fwd_done")
    a.ld_state(J_E4, OFF_JIT_FWD_CNT)
    a.movl(J_S0, JIT_FWD_FIXUP_BASE)
    a.label("jcb_fwd_loop")
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "jcb_fwd_done")
    a.addi(R_TMP, J_S0, 8)
    a.ld32_cms(R_TMP2, R_TMP)         # target_guest_pc
    a.cmp(R_TMP2, J_PC)
    a.br_cc(CC_NE, "jcb_fwd_next")
    # Match! Drain any pending FP dirty/latencies, then flush with drain_mode=3 (0-NOP merge label!)
    a.call("jit_align_clear_all")
    a.st_state(OFF_JIT_SP_CNT, 63)
    a.call("jit_fp_flush_and_drain")
    a.addi(J_E0, 63, 3)
    a.call("jit_sched_flush")
    # Patch [br_addr] (w0 only; preserves dual-issued w1 R_TIME_LO update!) -> J_CUR
    a.ld32_cms(R_TMP, J_S0)           # br_addr (populated by jit_sched_flush!)
    a.addi(R_TMP2, J_S0, 4)
    a.ld32_cms(J_E3, R_TMP2)          # br_prefix
    a.shri(J_W0, J_CUR, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.st32_cms(R_TMP, J_W0, commit=True)
    # Mark fixup resolved (target_guest_pc = 0) and decrement active count
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, 63)
    a.ld_state(R_TMP, OFF_JIT_FWD_ACTIVE)
    a.addi(R_TMP, R_TMP, -1)
    a.st_state(OFF_JIT_FWD_ACTIVE, R_TMP)
    a.label("jcb_fwd_next")
    a.addi(J_S0, J_S0, JIT_FWD_FIXUP_STRIDE)
    a.addi(J_E4, J_E4, -1)
    a.br("jcb_fwd_loop")
    a.label("jcb_fwd_done")

    # 4. Record (J_PC, J_CUR) into pc_map[J_INSNS] (ZERO state loads/stores!)
    a.shli(R_TMP2, J_INSNS, 3)        # * 8 (JIT_PC_MAP_STRIDE)
    a.addl(J_S0, R_TMP2, JIT_PC_MAP_BASE)
    a.st32_cms(J_S0, J_PC)
    a.addi(R_TMP2, J_S0, 4)
    a.st32_cms(R_TMP2, J_CUR)

    # Fetch low 16 bits via naturally aligned ld16_phys (Rule 6: NEVER unaligned ld32_phys!)
    a.andl(R_TMP, J_PC, 0xFFF)
    a.or_(R_TMP, J_PHYS_BASE, R_TMP)
    a.ld16_phys(J_INSN, R_TMP)
    a.andl(J_INSN, J_INSN, 0xFFFF)
    a.andi(R_TMP2, J_INSN, 3)
    a.cmpi(R_TMP2, 3)
    a.br_cc(CC_NE, "jcb_decode_16")

    # 32-bit instruction: check page straddle (J_PC + 2 == J_PAGE_END)
    a.addi(R_TMP2, J_PC, 2)
    a.cmp(R_TMP2, J_PAGE_END)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.addi(R_TMP, R_TMP, 2)
    a.ld16_phys(R_TMP2, R_TMP)
    a.shli(R_TMP2, R_TMP2, 16)
    a.or_(J_INSN, J_INSN, R_TMP2)
    a.addi(J_ILEN, 63, 4)
    a.br("jcb_decode_32")

    # =========================================================================
    # RV32C 16-bit Compressed Decoder (maps directly to canonical jcg_* helpers!)
    # =========================================================================
    a.label("jcb_decode_16")
    a.addi(J_ILEN, 63, 2)
    a.label("jcb_d16_go")
    a.andi(J_E4, J_INSN, 3)           # quad (0, 1, 2)
    a.shri(J_E5, J_INSN, 13)          # funct3 (0..7)
    a.cmpi(J_E4, 0)
    a.br_cc(CC_NE, "jc_q12")

    # --- Quadrant 0: C.ADDI4SPN (f3=0), C.LW (f3=2), C.SW (f3=6) ---
    a.shri(J_RD, J_INSN, 2)
    a.andi(J_RD, J_RD, 7)
    a.addi(J_RD, J_RD, 8)             # rd' / rs2'
    a.shri(J_RS1, J_INSN, 7)
    a.andi(J_RS1, J_RS1, 7)
    a.addi(J_RS1, J_RS1, 8)           # rs1'

    a.cmpi(J_E5, 0)
    a.br_cc(CC_NE, "jc0_not_0")
    # C.ADDI4SPN: nzuimm = [5:4]@[12:11] | [9:6]@[10:7] | [2]@[6] | [3]@[5]
    a.shri(J_IMM, J_INSN, 7)
    a.andl(J_IMM, J_IMM, 0x30)
    a.shri(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x3C0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 4)
    a.andi(R_TMP, R_TMP, 4)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 8)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_E, "jcb_end_interp")   # nzuimm==0 -> illegal!
    a.addi(J_RS1, 63, 2)              # sp (x2)
    a.mov(J_OP, 63)                   # ADDI
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("jc0_not_0")
    a.cmpi(J_E5, 2)
    a.br_cc(CC_E, "jc0_lw_sw")
    a.cmpi(J_E5, 6)
    a.br_cc(CC_E, "jc0_lw_sw")
    # Compressed FP Q0: C.FLD(1), C.FLW(3), C.FSD(5), C.FSW(7) when sstatus.FS == Dirty
    _emit_fp_fs_guard(a)
    a.cmpi(J_E5, 1)                   # C.FLD
    a.br_cc(CC_E, "jc0_fld_fsd")
    a.cmpi(J_E5, 5)                   # C.FSD
    a.br_cc(CC_E, "jc0_fld_fsd")
    a.cmpi(J_E5, 3)                   # C.FLW
    a.br_cc(CC_E, "jc0_flw_fsw")
    a.cmpi(J_E5, 7)                   # C.FSW
    a.br_cc(CC_NE, "jcb_end_interp")
    a.label("jc0_flw_fsw")
    # uimm_w = [5:3]@[12:10] | [2]@[6] | [6]@[5]
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x38)
    a.shri(R_TMP, J_INSN, 4)
    a.andi(R_TMP, R_TMP, 4)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x40)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 2)               # FLW/FSW
    a.cmpi(J_E5, 3)
    a.br_cc(CC_NE, "jc0_fsw")
    a.call("jcg_fload")
    a.br("jcb_next")
    a.label("jc0_fsw")
    a.mov(J_RS2, J_RD)
    a.call("jcg_fstore")
    a.br("jcb_next")
    a.label("jc0_fld_fsd")
    # uimm_d = [5:3]@[12:10] | [7:6]@[6:5]
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x38)
    a.shli(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 3)               # FLD/FSD
    a.cmpi(J_E5, 1)
    a.br_cc(CC_NE, "jc0_fsd")
    a.call("jcg_fload")
    a.br("jcb_next")
    a.label("jc0_fsd")
    a.mov(J_RS2, J_RD)
    a.call("jcg_fstore")
    a.br("jcb_next")
    a.label("jc0_lw_sw")
    # uimm_w = [5:3]@[12:10] | [2]@[6] | [6]@[5]
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x38)
    a.shri(R_TMP, J_INSN, 4)
    a.andi(R_TMP, R_TMP, 4)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x40)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 2)               # width=word (funct3=2)
    a.cmpi(J_E5, 2)
    a.br_cc(CC_NE, "jc0_sw")
    a.call("jcg_load")
    a.br("jcb_next")
    a.label("jc0_sw")
    a.mov(J_RS2, J_RD)
    a.call("jcg_store")
    a.br("jcb_next")

    # --- Quadrant 1 & 2 ---
    a.label("jc_q12")
    a.cmpi(J_E4, 1)
    a.br_cc(CC_NE, "jc_q2")

    # Quadrant 1
    a.shri(J_RD, J_INSN, 7)
    a.andi(J_RD, J_RD, 31)
    # ci_imm = sext([5]@[12] | [4:0]@[6:2], 6)
    a.shri(J_IMM, J_INSN, 2)
    a.andi(J_IMM, J_IMM, 31)
    a.shri(R_TMP, J_INSN, 7)
    a.andi(R_TMP, R_TMP, 32)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(J_IMM, J_IMM, 26)
    a.srai(J_IMM, J_IMM, 26)

    a.cmpi(J_E5, 0)                   # C.ADDI / C.NOP
    a.br_cc(CC_NE, "jc1_not_0")
    a.mov(J_RS1, J_RD)
    a.mov(J_OP, 63)
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("jc1_not_0")
    a.cmpi(J_E5, 2)                   # C.LI
    a.br_cc(CC_NE, "jc1_not_2")
    a.mov(J_RS1, 63)                  # x0
    a.mov(J_OP, 63)                   # ADDI rd, x0, imm
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("jc1_not_2")
    a.cmpi(J_E5, 3)                   # C.ADDI16SP / C.LUI
    a.br_cc(CC_NE, "jc1_not_3")
    a.cmpi(J_RD, 2)
    a.br_cc(CC_NE, "jc1_lui")
    # C.ADDI16SP
    a.shri(J_IMM, J_INSN, 3)
    a.andl(J_IMM, J_IMM, 0x200)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x10)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 1)
    a.andi(R_TMP, R_TMP, 0x40)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 4)
    a.andl(R_TMP, R_TMP, 0x180)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 3)
    a.andi(R_TMP, R_TMP, 0x20)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_E, "jcb_end_interp")   # nzimm==0 -> illegal!
    a.shli(J_IMM, J_IMM, 22)
    a.srai(J_IMM, J_IMM, 22)
    a.addi(J_RS1, 63, 2)
    a.mov(J_OP, 63)
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("jc1_lui")
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_E, "jcb_end_interp")   # nzimm==0 -> illegal!
    a.shli(J_IMM, J_IMM, 12)
    a.mov(J_RS1, 63)
    a.mov(J_OP, 63)                   # addl rd, r63, imm<<12
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("jc1_not_3")
    a.cmpi(J_E5, 1)                   # C.JAL
    a.br_cc(CC_E, "jc1_jal_j")
    a.cmpi(J_E5, 5)                   # C.J
    a.br_cc(CC_NE, "jc1_not_j")
    a.label("jc1_jal_j")
    # cj = sext([11]@[12]|[4]@[11]|[9:8]@[10:9]|[10]@[8]|[6]@[7]|[7]@[6]|[3:1]@[5:3]|[5]@[2], 12)
    a.shri(J_IMM, J_INSN, 1)
    a.andl(J_IMM, J_IMM, 0x800)
    a.shri(R_TMP, J_INSN, 7)
    a.andi(R_TMP, R_TMP, 0x10)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x300)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 2)
    a.andl(R_TMP, R_TMP, 0x400)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 1)
    a.andi(R_TMP, R_TMP, 0x40)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x80)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x0E)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 3)
    a.andi(R_TMP, R_TMP, 0x20)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(J_IMM, J_IMM, 20)
    a.srai(J_IMM, J_IMM, 20)
    a.mov(J_RD, 63)
    a.cmpi(J_E5, 1)
    a.br_cc(CC_NE, "jcg_jal")
    a.addi(J_RD, 63, 1)               # ra (x1) for C.JAL
    a.br("jcg_jal")

    a.label("jc1_not_j")
    a.cmpi(J_E5, 4)                   # C.SRLI, C.SRAI, C.ANDI, C.SUB/XOR/OR/AND
    a.br_cc(CC_NE, "jc1_branch")
    a.andi(J_RD, J_RD, 7)
    a.addi(J_RD, J_RD, 8)
    a.mov(J_RS1, J_RD)
    a.shri(R_TMP, J_INSN, 10)
    a.andi(R_TMP, R_TMP, 3)           # sub
    a.cmpi(R_TMP, 2)
    a.br_cc(CC_NE, "jc1_4_not_andi")
    a.addi(J_OP, 63, 7)               # ANDI
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("jc1_4_not_andi")
    a.testl(J_INSN, 0x1000)
    a.br_cc(CC_NE, "jcb_end_interp")  # bit12!=0 -> illegal on RV32C!
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jc1_4_not_srli")
    a.shri(J_IMM, J_INSN, 2)
    a.andi(J_IMM, J_IMM, 31)
    a.movl(J_OP, 0x09B)               # shri
    a.call("jcg_shift_imm")
    a.br("jcb_next")

    a.label("jc1_4_not_srli")
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_NE, "jc1_4_alu")
    a.shri(J_IMM, J_INSN, 2)
    a.andi(J_IMM, J_IMM, 31)
    a.movl(J_OP, 0x08B)               # srai
    a.call("jcg_shift_imm")
    a.br("jcb_next")

    a.label("jc1_4_alu")
    a.shri(J_RS2, J_INSN, 2)
    a.andi(J_RS2, J_RS2, 7)
    a.addi(J_RS2, J_RS2, 8)
    a.shri(R_TMP, J_INSN, 5)
    a.andi(R_TMP, R_TMP, 3)
    a.addi(J_OP, 63, 8)               # 0 -> SUB (8)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jc1_4_do")
    a.addi(J_OP, 63, 4)               # 1 -> XOR (4)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "jc1_4_do")
    a.addi(J_OP, 63, 6)               # 2 -> OR (6)
    a.cmpi(R_TMP, 2)
    a.br_cc(CC_E, "jc1_4_do")
    a.addi(J_OP, 63, 7)               # 3 -> AND (7)
    a.label("jc1_4_do")
    a.call("jcg_alu_rr")
    a.br("jcb_next")

    a.label("jc1_branch")
    # f3 == 6 (C.BEQZ) or 7 (C.BNEZ)
    a.andi(J_RS1, J_RD, 7)
    a.addi(J_RS1, J_RS1, 8)
    a.mov(J_RS2, 63)                  # x0
    # cb = sext([8]@[12]|[4:3]@[11:10]|[7:6]@[6:5]|[2:1]@[4:3]|[5]@[2], 9)
    a.shri(J_IMM, J_INSN, 4)
    a.andl(J_IMM, J_IMM, 0x100)
    a.shri(R_TMP, J_INSN, 7)
    a.andi(R_TMP, R_TMP, 0x18)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x06)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 3)
    a.andi(R_TMP, R_TMP, 0x20)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(J_IMM, J_IMM, 23)
    a.srai(J_IMM, J_IMM, 23)
    a.addi(J_OP, 63, CC_E)
    a.cmpi(J_E5, 6)
    a.br_cc(CC_E, "jcg_branch")
    a.addi(J_OP, 63, CC_NE)
    a.br("jcg_branch")

    # --- Quadrant 2 ---
    a.label("jc_q2")
    a.shri(J_RD, J_INSN, 7)
    a.andi(J_RD, J_RD, 31)
    a.shri(J_RS2, J_INSN, 2)
    a.andi(J_RS2, J_RS2, 31)

    a.cmpi(J_E5, 0)                   # C.SLLI
    a.br_cc(CC_NE, "jc2_not_0")
    a.testl(J_INSN, 0x1000)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.mov(J_RS1, J_RD)
    a.mov(J_IMM, J_RS2)
    a.br("j_slli_try_shladd")

    a.label("jc2_not_0")
    a.cmpi(J_E5, 4)                   # C.JR, C.MV, C.EBREAK, C.JALR, C.ADD
    a.br_cc(CC_NE, "jc2_mem")
    a.testl(J_INSN, 0x1000)
    a.br_cc(CC_NE, "jc2_4_hi")
    a.cmpi(J_RS2, 0)
    a.br_cc(CC_NE, "jc2_mv")
    # C.JR rs1
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcb_end_interp")   # rs1==0 -> illegal!
    a.mov(J_RS1, J_RD)
    a.mov(J_RD, 63)
    a.mov(J_IMM, 63)
    a.br("jcg_jalr")

    a.label("jc2_mv")
    a.mov(J_RS1, 63)                  # x0
    a.mov(J_OP, 63)                   # ADD rd, x0, rs2
    a.call("jcg_alu_rr")
    a.br("jcb_next")

    a.label("jc2_4_hi")
    a.cmpi(J_RS2, 0)
    a.br_cc(CC_NE, "jc2_add")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcb_end_interp")   # C.EBREAK -> interpreter!
    # C.JALR rs1
    a.mov(J_RS1, J_RD)
    a.addi(J_RD, 63, 1)               # ra (x1)
    a.mov(J_IMM, 63)
    a.br("jcg_jalr")

    a.label("jc2_add")
    a.mov(J_RS1, J_RD)
    a.mov(J_OP, 63)                   # ADD
    a.call("jcg_alu_rr")
    a.br("jcb_next")

    a.label("jc2_mem")
    a.addi(J_RS1, 63, 2)              # sp (x2)
    a.cmpi(J_E5, 2)                   # C.LWSP
    a.br_cc(CC_NE, "jc2_not_lwsp")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcb_end_interp")   # rd==0 -> illegal!
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x20)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x1C)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 4)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 2)
    a.call("jcg_load")
    a.br("jcb_next")

    a.label("jc2_not_lwsp")
    a.cmpi(J_E5, 6)                   # C.SWSP
    a.br_cc(CC_NE, "jc2_fp_sp")
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x3C)
    a.shri(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 2)
    a.call("jcg_store")
    a.br("jcb_next")

    a.label("jc2_fp_sp")
    _emit_fp_fs_guard(a)
    a.cmpi(J_E5, 1)                   # C.FLDSP
    a.br_cc(CC_NE, "jc2_not_fldsp")
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x20)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x18)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 4)
    a.andl(R_TMP, R_TMP, 0x1C0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 3)
    a.call("jcg_fload")
    a.br("jcb_next")
    a.label("jc2_not_fldsp")
    a.cmpi(J_E5, 3)                   # C.FLWSP
    a.br_cc(CC_NE, "jc2_not_flwsp")
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x20)
    a.shri(R_TMP, J_INSN, 2)
    a.andi(R_TMP, R_TMP, 0x1C)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(R_TMP, J_INSN, 4)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 2)
    a.call("jcg_fload")
    a.br("jcb_next")
    a.label("jc2_not_flwsp")
    a.cmpi(J_E5, 5)                   # C.FSDSP
    a.br_cc(CC_NE, "jc2_not_fsdsp")
    a.cmpi(J_RS2, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x38)
    a.shri(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0x1C0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 3)
    a.call("jcg_fstore")
    a.br("jcb_next")
    a.label("jc2_not_fsdsp")
    a.cmpi(J_E5, 7)                   # C.FSWSP
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_RS2, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.shri(J_IMM, J_INSN, 7)
    a.andi(J_IMM, J_IMM, 0x3C)
    a.shri(R_TMP, J_INSN, 1)
    a.andl(R_TMP, R_TMP, 0xC0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.addi(J_OP, 63, 2)
    a.call("jcg_fstore")
    a.br("jcb_next")

    # =========================================================================
    # RV32I 32-bit Instruction Decoder
    # =========================================================================
    a.label("jcb_decode_32")
    a.andi(J_E4, J_INSN, 127)         # opcode
    a.shri(J_RD, J_INSN, 7)
    a.andi(J_RD, J_RD, 31)
    a.shri(J_RS1, J_INSN, 15)
    a.andi(J_RS1, J_RS1, 31)
    a.shri(J_RS2, J_INSN, 20)
    a.andi(J_RS2, J_RS2, 31)
    a.shri(J_OP, J_INSN, 12)
    a.andi(J_OP, J_OP, 7)             # funct3

    # Hot opcodes first: OP-IMM (0x13), LOAD (0x03), STORE (0x23), BRANCH (0x63), OP (0x33)
    a.cmpi(J_E4, 0x13)
    a.br_cc(CC_E, "j32_op_imm")
    a.cmpi(J_E4, 0x03)
    a.br_cc(CC_E, "j32_load")
    a.cmpi(J_E4, 0x23)
    a.br_cc(CC_E, "j32_store")
    a.cmpi(J_E4, 0x63)
    a.br_cc(CC_E, "j32_branch")
    a.cmpi(J_E4, 0x33)
    a.br_cc(CC_E, "j32_op_reg")
    a.cmpi(J_E4, 0x37)
    a.br_cc(CC_E, "j32_lui")
    a.cmpi(J_E4, 0x17)
    a.br_cc(CC_E, "j32_auipc")
    a.cmpi(J_E4, 0x6F)
    a.br_cc(CC_E, "j32_jal")
    a.cmpi(J_E4, 0x67)
    a.br_cc(CC_E, "j32_jalr")
    # Native TM5800 HW FPU inline opcodes: OP-FP(0x53), LOAD-FP(0x07), STORE-FP(0x27), FMADD*(0x43/47/4B/4F)
    a.cmpi(J_E4, 0x53)
    a.br_cc(CC_E, "j32_op_fp")
    a.cmpi(J_E4, 0x07)
    a.br_cc(CC_E, "j32_fload")
    a.cmpi(J_E4, 0x27)
    a.br_cc(CC_E, "j32_fstore")
    a.andi(R_TMP, J_E4, 0x73)
    a.cmpi(R_TMP, 0x43)
    a.br_cc(CC_E, "j32_op_fmadd")
    a.cmpi(J_E4, 0x73)
    a.br_cc(CC_E, "j32_system")
    a.cmpi(J_E4, 0x2F)
    a.br_cc(CC_E, "j32_amo")
    a.cmpi(J_E4, 0x0F)
    a.br_cc(CC_E, "j32_misc_mem")
    # Unsupported opcode -> end block & run 1 insn in interpreter!
    a.br("jcb_end_interp")

    # --- MISC-MEM (0x0F): FENCE (f3==0) compiled inline! ---
    # RAM-only FENCE (pred/succ I=0 & O=0) is a zero-cycle no-op on UP RV32;
    # Device I/O fences (pred/succ I or O bits = 0x0CC00000, used by PCI/OHCI/Radeon DMA/MMIO
    # and Linux `do_idle`/`arch_cpu_idle`) flush the scheduler and emit a 1-cycle TM5800 FENCE
    # (`0x02C00003`) inline instead of bouncing to the interpreter! FENCE.I (f3==1) exits to interp.
    a.label("j32_misc_mem")
    a.cmpi(J_OP, 0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(R_TMP, JIT_SCHED_HDR)      # no load moves above a store across any FENCE (bus-master devices see RAM)
    a.ld32_cms(R_TMP2, R_TMP)
    a.addi(R_TMP2, R_TMP2, 1)
    a.addl(R_TMP, R_TMP, OFF_SH_LD_MIN)
    a.st32_cms(R_TMP, R_TMP2)
    a.testl(J_INSN, 0x0CC00000)
    a.br_cc(CC_E, "jcb_next")
    a.call("jit_sched_seal_spec")
    a.call("jit_sched_flush")
    a.movl(J_W0, TM5_NOP)
    a.movl(J_W1, W1_LSU_COMMIT | 0x02C00003)
    a.call("jit_emit_pair")
    a.br("jcb_next")

    # --- AMO (0x2F): inline LR.W, SC.W (fail + success), and AMOADD/SWAP/XOR/OR/AND ---
    a.label("j32_amo")
    a.cmpi(J_OP, 2)                   # funct3 == 2 (.W)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.shri(J_E5, J_INSN, 27)          # J_E5 = funct5
    a.cmpi(J_E5, 0x03)                # SC.W?
    a.br_cc(CC_E, "j32_amo_sc")
    if enable_hw_tlb:
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "jcb_end_interp")
        a.cmpi(J_RS1, 0)
        a.br_cc(CC_E, "jcb_end_interp")
        a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
        a.add(R_TMP, R_TMP, J_STUB_CNT)
        a.cmpi(R_TMP, JIT_STUB_MAX - 8)
        a.br_cc(CC_AE, "jcb_end_interp")
        a.cmpi(J_E5, 0x02)            # LR.W?
        a.br_cc(CC_E, "j32_amo_lr")
        # RMW AMOs: ADD(0x00), SWAP(0x01), XOR(0x04), OR(0x08), AND(0x0C)
        a.movl(J_E4, 0x100)           # add
        a.cmpi(J_E5, 0x00)
        a.br_cc(CC_E, "j32_amo_rmw")
        a.mov(J_E4, 63)               # 0 = swap (no ALU op needed)
        a.cmpi(J_E5, 0x01)
        a.br_cc(CC_E, "j32_amo_rmw")
        a.movl(J_E4, 0x118)           # xor (TM5800 XOR is 0x118, NOT 0x140!)
        a.cmpi(J_E5, 0x04)
        a.br_cc(CC_E, "j32_amo_rmw")
        a.movl(J_E4, 0x138)           # or_
        a.cmpi(J_E5, 0x08)
        a.br_cc(CC_E, "j32_amo_rmw")
        a.movl(J_E4, 0x120)           # and_
        a.cmpi(J_E5, 0x0C)
        a.br_cc(CC_NE, "jcb_end_interp")

        # --- Inline HW-TLB Sv32 AMO RMW (ADD/SWAP/XOR/OR/AND) ---
        # 100% atomic on uniprocessor (IRQs only fire at block prologues); 100% precise on
        # misalignment/fault/COW (writes R_M0 first, only updates host_rd after st32 succeeds!).
        a.label("j32_amo_rmw")
        a.st_state(OFF_JIT_SP_CNT, 63)
        a.call("jit_fp_flush_and_drain")
        a.push(J_E4)                  # [SP+0] = tm5_alu_op (or 0 for SWAP)
        a.mov(J_E0, J_RS1)
        a.call("jit_rv_to_host")
        a.mov(J_E4, J_E0)             # J_E4 = host_rs1
        a.mov(J_E0, J_RS2)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)             # J_E5 = host_rs2
        # Allocate STUB_INTERP(J_PC) for alignment/fault/COW/MMIO (100% precise architectural fallback!)
        a.call("jit_sched_seal_spec")
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_RB_PC)
        a.st32_cms(R_TMP, 63)         # never hoist AMO load over an in-flight MUL
        a.call("jcg_alloc_stub")      # J_S0 = store_stub (also catches misalignment)
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, J_PC)
        a.push(J_S0)                  # [SP+0] = store_stub, [SP+4] = alu_op
        a.call("jcg_alloc_stub")      # J_S0 = load_stub
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, J_PC)
        a.push(J_S0)                  # [SP+0] = load_stub, [SP+4] = store_stub, [SP+8] = alu_op
        # 4B alignment check on host_rs1 (skip if proven 4B-aligned!)
        a.mov(J_E0, J_E4)
        a.call("jit_align_get_host")
        a.testi(J_E0, 2)
        a.br_cc(CC_NE, "j32_amo_rmw_ld")
        a.addi(J_E0, 63, 62)
        a.mov(J_E1, J_E4)
        a.addi(J_E2, 63, 3)
        a.movl(J_E3, 0x163)           # testi host_rs1, 3
        a.call("jit_sched_alu_imm")
        a.addi(R_TMP, R_SP, 4)
        a.ld32_cms(J_S0, R_TMP)       # store_stub
        a.addi(R_TMP, J_S0, 4)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.mov(J_E0, J_S0)             # patch_ptr = store_stub + 0
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.call("jit_sched_br")
        a.mov(J_E0, J_E4)
        a.addi(J_E1, 63, 3)
        a.call("jit_align_set_host")
        a.label("j32_amo_rmw_ld")
        # 1. ld32_guest_va R_T0, host_rs1 (R_T0=r38 is vec1-safe! Preserves host_rd if st32 faults!)
        a.pop(J_W1)                   # load_stub
        a.addi(J_W1, J_W1, 12)        # patch_ptr = load_stub + 12
        a.addi(J_E0, 63, R_T0)
        a.addi(J_E1, 63, 48)
        a.mov(J_E2, J_E4)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x40)
        a.call("jit_sched_lsu_hwt")
        # 2. Compute new_val into R_T1 (r39 is vec1-safe! Or use host_rs2 directly for AMOSWAP)
        a.pop(J_S1)                   # store_stub
        a.pop(J_E3)                   # alu_op (0 = SWAP)
        a.mov(J_E1, J_E5)             # st_val = host_rs2
        a.cmpi(J_E3, 0)
        a.br_cc(CC_E, "j32_amo_rmw_st")
        a.addi(J_E0, 63, R_T1)
        a.addi(J_E1, 63, R_T0)
        a.mov(J_E2, J_E5)
        a.call("jit_sched_alu_rr")    # R_T1 = op(R_T0, host_rs2)
        a.addi(J_E1, 63, R_T1)        # st_val = R_T1
        a.label("j32_amo_rmw_st")
        # 3. st32_guest_va host_rs1, st_val (if cold uTLB fires vec1, r38/r39 are 100% preserved!)
        a.addi(J_W1, J_S1, 12)        # patch_ptr = store_stub + 12
        a.addi(J_E0, 63, 56)
        a.mov(J_E2, J_E4)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x44)
        a.call("jit_sched_lsu_hwt")
        # 4. Write old value (R_T0) -> host_rd (rolls back on fault!)
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "jcb_next")
        a.mov(J_E0, J_RD)
        a.call("jit_rv_to_host")
        a.addi(J_E1, 63, R_T0)
        a.addi(J_E2, 63, 63)
        a.movl(J_E3, 0x138)
        a.call("jit_sched_alu_rr")
        a.br("jcb_next")

        # --- Inline HW-TLB Sv32 LR.W (0x02): aligned ld32_guest_va + mov R_RESV, host_rs1 ---
        a.label("j32_amo_lr")
        a.cmpi(J_RS2, 0)              # RV32A requires rs2 == 0 for LR.W
        a.br_cc(CC_NE, "jcb_end_interp")
        a.call("jit_fp_flush_and_drain")
        a.call("jit_sched_seal_spec")
        a.mov(J_E0, J_RS1)
        a.call("jit_rv_to_host")
        a.mov(J_E4, J_E0)             # J_E4 = host_rs1
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_RB_PC)
        a.st32_cms(R_TMP, 63)         # never hoist LR.W over an in-flight MUL
        a.call("jcg_alloc_stub")      # J_S0 = STUB_INTERP(J_PC) (alignment + load fault/MMIO)
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, J_PC)
        a.push(J_S0)                  # [SP+0] = load_stub
        a.mov(J_E0, J_E4)
        a.call("jit_align_get_host")
        a.testi(J_E0, 2)
        a.br_cc(CC_NE, "j32_amo_lr_ld")
        a.addi(J_E0, 63, 62)
        a.mov(J_E1, J_E4)
        a.addi(J_E2, 63, 3)
        a.movl(J_E3, 0x163)           # testi host_rs1, 3
        a.call("jit_sched_alu_imm")
        a.ld32_cms(J_S0, R_SP)
        a.addi(R_TMP, J_S0, 4)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.mov(J_E0, J_S0)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.call("jit_sched_br")
        a.mov(J_E0, J_E4)
        a.addi(J_E1, 63, 3)
        a.call("jit_align_set_host")
        a.label("j32_amo_lr_ld")
        # If J_RD == 0 or J_RD == J_RS1: load into R_T0 (vec1-safe!) so host_rs1 stays intact for R_RESV!
        a.addi(J_E5, 63, R_T0)
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "j32_amo_lr_go")
        a.cmp(J_RD, J_RS1)
        a.br_cc(CC_E, "j32_amo_lr_go")
        a.mov(J_E0, J_RD)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)
        a.label("j32_amo_lr_go")
        a.pop(J_W1)                   # load_stub
        a.addi(J_W1, J_W1, 12)        # patch_ptr = load_stub + 12
        a.mov(J_E0, J_E5)
        a.addi(J_E1, 63, 48)
        a.mov(J_E2, J_E4)
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x40)
        a.call("jit_sched_lsu_hwt")
        # Record reservation R_RESV = host_rs1 (rolls back atomically if ld32 faults!)
        a.addi(J_E0, 63, R_RESV)
        a.mov(J_E1, J_E4)
        a.addi(J_E2, 63, 63)
        a.movl(J_E3, 0x138)
        a.call("jit_sched_alu_rr")
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "jcb_next")
        a.cmp(J_RD, J_RS1)
        a.br_cc(CC_NE, "jcb_next")
        a.mov(J_E0, J_E4)             # host_rd == host_rs1
        a.addi(J_E1, 63, R_T0)
        a.addi(J_E2, 63, 63)
        a.movl(J_E3, 0x138)
        a.call("jit_sched_alu_rr")
        a.br("jcb_next")
    else:
        a.br("jcb_end_interp")

    # --- Inline SC.W (0x03): fast fail when rd==x0 (ret_from_exception) & fast success when rd!=x0! ---
    a.label("j32_amo_sc")
    a.st_state(OFF_JIT_SP_CNT, 63)
    if enable_hw_tlb:
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "j32_amo_sc_fail_path")
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "j32_amo_sc_fail_path")
        a.cmpi(J_RS1, 0)
        a.br_cc(CC_E, "j32_amo_sc_fail_path")
        a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
        a.add(R_TMP, R_TMP, J_STUB_CNT)
        a.cmpi(R_TMP, JIT_STUB_MAX - 8)
        a.br_cc(CC_AE, "j32_amo_sc_fail_path")
        # Fast inline SC.W success path (e.g. cmpxchg / mutex_lock / atomics_futex):
        # cmp R_RESV, host_rs1 -> br.ne STUB_INTERP (clears R_RESV & sets rd=1 on rare fail!)
        # aligned st32_guest_va host_rs1, host_rs2 -> R_RESV = -1 -> host_rd = 0!
        a.call("jit_fp_flush_and_drain")
        a.call("jit_sched_seal_spec")
        a.mov(J_E0, J_RS1)
        a.call("jit_rv_to_host")
        a.mov(J_E4, J_E0)             # host_rs1
        a.mov(J_E0, J_RS2)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)             # host_rs2
        a.call("jcg_alloc_stub")      # J_S0 = STUB_INTERP (R_RESV != host_rs1 fail path)
        a.addi(R_TMP, J_S0, 4)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, J_PC)
        a.addi(J_E0, 63, 62)
        a.addi(J_E1, 63, R_RESV)
        a.mov(J_E2, J_E4)
        a.movl(J_E3, 0x170)           # cmp R_RESV, host_rs1
        a.call("jit_sched_alu_rr")
        a.mov(J_E0, J_S0)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.call("jit_sched_br")
        a.call("jcg_alloc_stub")      # J_S0 = STUB_INTERP(J_PC) (alignment + write fault/COW/MMIO)
        a.addi(R_TMP, J_S0, 16)
        a.addi(R_TMP2, 63, STUB_INTERP)
        a.st32_cms(R_TMP, R_TMP2)
        a.addi(R_TMP, J_S0, 20)
        a.st32_cms(R_TMP, J_PC)
        a.push(J_S0)
        a.mov(J_E0, J_E4)
        a.call("jit_align_get_host")
        a.testi(J_E0, 2)
        a.br_cc(CC_NE, "j32_amo_sc_st")
        a.addi(J_E0, 63, 62)
        a.mov(J_E1, J_E4)
        a.addi(J_E2, 63, 3)
        a.movl(J_E3, 0x163)           # testi host_rs1, 3
        a.call("jit_sched_alu_imm")
        a.ld32_cms(J_S0, R_SP)
        a.addi(R_TMP, J_S0, 4)
        a.movl(J_E3, (5 << 29) | (CC_NE << 25))
        a.st32_cms(R_TMP, J_E3)
        a.mov(J_E0, J_S0)
        a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
        a.mov(J_E2, 63)
        a.call("jit_sched_br")
        a.mov(J_E0, J_E4)
        a.addi(J_E1, 63, 3)
        a.call("jit_align_set_host")
        a.label("j32_amo_sc_st")
        a.pop(J_W1)                   # store_stub
        a.addi(J_W1, J_W1, 12)        # patch_ptr = store_stub + 12
        a.addi(J_E0, 63, 56)
        a.mov(J_E1, J_E5)             # host_rs2
        a.mov(J_E2, J_E4)             # host_rs1
        a.addi(J_S0, 63, 3)
        a.movl(J_E3, 0x44)
        a.call("jit_sched_lsu_hwt")
        # Clear reservation R_RESV = -1 and set host_rd = 0 (both roll back if st32 faults!)
        a.addi(J_E0, 63, R_RESV)
        a.addi(J_E1, 63, 63)
        a.addi(J_E2, 63, -1)
        a.movl(J_E3, 0x103)           # addi R_RESV, 63, -1
        a.call("jit_sched_alu_imm")
        a.mov(J_E0, J_RD)
        a.call("jit_rv_to_host")
        a.addi(J_E1, 63, 63)
        a.addi(J_E2, 63, 63)
        a.movl(J_E3, 0x138)           # mov host_rd, 0 (SC succeeded!)
        a.call("jit_sched_alu_rr")
        a.br("jcb_next")

    a.label("j32_amo_sc_fail_path")
    a.call("jit_fp_flush_and_drain")
    a.call("jcg_alloc_stub")          # J_S0 = STUB_INTERP at J_PC (handles active LR reservation!)
    a.addi(R_TMP, J_S0, 4)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, J_E3)           # +4: br.ne
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_INTERP)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_INTERP
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_PC)           # +20: arg0 = J_PC
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_RESV)
    a.addi(J_E2, 63, -1)              # 0xFF -> -1 (0xFFFFFFFF)
    a.movl(J_E3, 0x173)               # cmpi R_RESV, -1
    a.call("jit_sched_alu_imm")
    a.mov(J_E0, J_S0)                 # patch_ptr = stub + 0
    a.addi(J_E1, 63, SAFL_HAS_PATCH_BR)
    a.mov(J_E2, 63)
    a.movl(J_E3, (5 << 29) | (CC_NE << 25))  # br.ne (restored after jit_sched_alu_imm!)
    a.call("jit_sched_br")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jcb_next")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)               # SC failed -> rd = 1
    a.movl(J_E3, 0x103)
    a.call("jit_sched_alu_imm")
    a.br("jcb_next")

    # --- LUI (0x37) & AUIPC (0x17) with ADDI / JALR macro-op fusion! ---
    a.label("j32_lui")
    a.andl(J_IMM, J_INSN, 0xFFFFF000)
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "j32_lui_emit")
    a.br("j32_try_fuse_addi")

    a.label("j32_auipc")
    a.andl(J_IMM, J_INSN, 0xFFFFF000)
    a.add(J_IMM, J_IMM, J_PC)         # folded at compile time!
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "j32_lui_emit")
    # 1. Try AUIPC + JALR direct-call / tail-call fusion!
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")           # J_E0 = insn2, J_E1 = len2
    a.cmpi(J_E1, 4)
    a.br_cc(CC_NE, "j32_try_fuse_addi_have")
    a.andl(R_TMP, J_E0, 0x707F)
    a.cmpl(R_TMP, 0x0067)             # JALR (funct3 == 0)?
    a.br_cc(CC_NE, "j32_try_fuse_addi_have")
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)          # rs1_2
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j32_lui_emit")
    a.shri(J_E4, J_E0, 7)
    a.andi(J_E4, J_E4, 31)            # rd_2
    a.cmp(J_E4, J_RD)
    a.br_cc(CC_E, "j32_auipc_jalr_go")
    a.cmpi(J_E4, 0)
    a.br_cc(CC_NE, "j32_lui_emit")
    # Tail call (`rd_2 == 0`): preserve architectural AUIPC value in host[J_RD]!
    a.mov(J_E5, J_E0)                 # save insn2 across jit_sched_alu0_lit
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_IMM)
    a.movl(J_E3, 0x183)               # movl host[J_RD], J_IMM
    a.call("jit_sched_alu0_lit")
    a.mov(J_E0, J_E5)
    a.label("j32_auipc_jalr_go")
    a.srai(R_TMP, J_E0, 20)           # sign-extended imm12
    a.add(J_IMM, J_IMM, R_TMP)
    a.andl(J_IMM, J_IMM, 0xFFFFFFFE)  # target_pc = (auipc_val + imm12) & ~1
    a.sub(J_IMM, J_IMM, J_PC)         # J_IMM = offset from J_PC for jcg_jal!
    a.mov(J_RD, J_E4)                 # J_RD = rd_2 (0 or ra)
    a.addi(J_E0, 63, 4)
    a.call("jit_consume_fused_insn")  # J_ILEN becomes 8 -> link_pc = J_PC + 8!
    a.br("jcg_jal")

    # 2. Try LUI/AUIPC + ADDI/C.ADDI constant fusion (1 movl atom instead of 2!)
    a.label("j32_try_fuse_addi")
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")
    a.label("j32_try_fuse_addi_have")
    a.cmpi(J_E1, 4)
    a.br_cc(CC_E, "j32_fa_32")
    a.cmpi(J_E1, 2)
    a.br_cc(CC_NE, "j32_lui_emit")
    # 16-bit C.ADDI rd2, imm6: (insn2 & 0xE003) == 0x0001
    a.andl(R_TMP, J_E0, 0xE003)
    a.cmpl(R_TMP, 0x0001)
    a.br_cc(CC_NE, "j32_lui_emit")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j32_lui_emit")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 0x20)
    a.shri(R_TMP2, J_E0, 2)
    a.andi(R_TMP2, R_TMP2, 0x1F)
    a.or_(R_TMP, R_TMP, R_TMP2)
    a.shli(R_TMP, R_TMP, 26)
    a.srai(R_TMP, R_TMP, 26)
    a.add(J_IMM, J_IMM, R_TMP)
    a.addi(J_E0, 63, 2)
    a.call("jit_consume_fused_insn")
    a.br("j32_lui_emit")
    a.label("j32_fa_32")
    # 32-bit ADDI rd2, rs1_2, imm12: (insn2 & 0x707F) == 0x0013
    a.andl(R_TMP, J_E0, 0x707F)
    a.cmpl(R_TMP, 0x0013)
    a.br_cc(CC_NE, "j32_lui_emit")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j32_lui_emit")
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j32_lui_emit")
    a.srai(R_TMP, J_E0, 20)
    a.add(J_IMM, J_IMM, R_TMP)
    a.addi(J_E0, 63, 4)
    a.call("jit_consume_fused_insn")
    a.label("j32_lui_emit")
    a.mov(J_RS1, 63)
    a.mov(J_OP, 63)
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    # --- OP-IMM (0x13) with SHLADD, ROTR (0x0AB rori), and ANDN (0x110 andn) fusion! ---
    a.label("j32_op_imm")
    a.srai(J_IMM, J_INSN, 20)
    a.cmpi(J_OP, 1)                   # SLLI
    a.br_cc(CC_NE, "j32_oi_not_sll")
    a.shri(R_TMP, J_INSN, 25)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jcb_end_interp")

    # Shared SLLI / C.SLLI -> SHLADD (0x048/0x050/0x058) + SLLI 31; SRAI 31 -> flex ANDI 1; SUB 0, r!
    a.label("j_slli_try_shladd")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "j_slli_plain")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_E, "j_slli_plain")
    a.andi(R_TMP, J_IMM, 31)
    a.cmpi(R_TMP, 31)
    a.br_cc(CC_NE, "j_slli_chk_shladd")
    # Check if next insn is C.SRAI rd, 31 or 32-bit SRAI rd, rd, 31 (CoreMark CRC16 bit0 sign-mask!):
    # replaces 2 ALU1-only shifts with 2 FLEX (ALU0/ALU1) ops: `andi rd, rs1, 1; sub rd, r63, rd`!
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")
    a.cmpi(J_E1, 2)
    a.br_cc(CC_E, "j_slli31_c16")
    a.cmpi(J_E1, 4)
    a.br_cc(CC_NE, "j_slli_plain")
    # 32-bit SRAI rd, rd, 31: (insn2 & 0xFFF0707F) == 0x41F05013
    a.andl(R_TMP, J_E0, 0xFFF0707F)
    a.cmpl(R_TMP, 0x41F05013)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j_slli_plain")
    a.br("j_slli31_emit")
    a.label("j_slli31_c16")
    # 16-bit C.SRAI rd', 31: (insn2 & 0xFC7F) == 0x847D
    a.andl(R_TMP, J_E0, 0xFC7F)
    a.cmpl(R_TMP, 0x847D)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 7)
    a.addi(R_TMP, R_TMP, 8)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j_slli_plain")
    a.label("j_slli31_emit")
    a.push(J_E1)                      # len2 (2 or 4)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, 1)
    a.movl(J_E3, 0x123)               # andi host[rd], host[rs1], 1 (FLEX!)
    a.call("jit_sched_alu_imm")
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x130)               # sub host[rd], r63, host[rd] (FLEX!)
    a.call("jit_sched_alu_rr")
    a.pop(J_E0)
    a.call("jit_consume_fused_insn")
    a.br("jcb_next")

    a.label("j_slli_chk_shladd")
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_B, "j_slli_plain")
    a.cmpi(R_TMP, 3)
    a.br_cc(CC_A, "j_slli_plain")
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")           # J_E0 = insn2, J_E1 = len2
    a.cmpi(J_E1, 2)
    a.br_cc(CC_E, "j_shladd_cadd")
    a.cmpi(J_E1, 4)
    a.br_cc(CC_NE, "j_slli_plain")
    # 32-bit ADD rd2, a, b: (insn2 & 0xFE00707F) == 0x00000033
    a.andl(R_TMP, J_E0, 0xFE00707F)
    a.cmpl(R_TMP, 0x00000033)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(J_E4, J_E0, 15)
    a.andi(J_E4, J_E4, 31)            # a
    a.shri(J_E5, J_E0, 20)
    a.andi(J_E5, J_E5, 31)            # b
    a.br("j_shladd_chk_ab")
    a.label("j_shladd_cadd")
    # 16-bit C.ADD rd2, b: (insn2 & 0xF003) == 0x9002 and b != 0
    a.andl(R_TMP, J_E0, 0xF003)
    a.cmpl(R_TMP, 0x9002)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(J_E4, J_E0, 7)
    a.andi(J_E4, J_E4, 31)            # a = rd2
    a.cmp(J_E4, J_RD)
    a.br_cc(CC_NE, "j_slli_plain")
    a.shri(J_E5, J_E0, 2)
    a.andi(J_E5, J_E5, 31)            # b
    a.cmpi(J_E5, 0)
    a.br_cc(CC_E, "j_slli_plain")
    a.label("j_shladd_chk_ab")
    # Need exactly one of (J_E4, J_E5) == J_RD; put the other into J_RS2!
    a.cmp(J_E4, J_RD)
    a.br_cc(CC_NE, "j_shladd_try_b")
    a.cmp(J_E5, J_RD)
    a.br_cc(CC_E, "j_slli_plain")     # add rd, rd, rd -> don't fuse
    a.mov(J_RS2, J_E5)
    a.br("j_shladd_emit")
    a.label("j_shladd_try_b")
    a.cmp(J_E5, J_RD)
    a.br_cc(CC_NE, "j_slli_plain")
    a.mov(J_RS2, J_E4)
    a.label("j_shladd_emit")
    # Emit ALU1 sh{1,2,3}add host[J_RD], host[J_RS1], host[J_RS2]
    a.mov(J_S1, J_E1)                 # save len2
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)                 # x = host[rs1]
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)                 # y = host[r_other]
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")          # d = host[rd]
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.andi(J_E3, J_IMM, 3)
    a.shli(J_E3, J_E3, 3)
    a.addi(J_E3, J_E3, 0x40)          # 0x048 (<<1), 0x050 (<<2), 0x058 (<<3)
    a.call("jit_sched_alu1_rr")
    a.mov(J_E0, J_S1)
    a.call("jit_consume_fused_insn")
    a.br("jcb_next")

    a.label("j_slli_plain")
    a.movl(J_OP, 0x093)
    a.call("jcg_shift_imm")
    a.br("jcb_next")

    a.label("j32_oi_not_sll")
    a.cmpi(J_OP, 5)                   # SRLI / SRAI
    a.br_cc(CC_NE, "j32_oi_chk_andn")
    a.shri(R_TMP, J_INSN, 25)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "j32_oi_sra")
    # Try 3-insn ROTR fusion: srli rA, rs, k + slli/c.slli rB, rs, 32-k + or/c.or rDst, rA, rB -> rori (0x0AB)!
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "j32_oi_srli_plain")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_E, "j32_oi_srli_plain")
    a.cmp(J_RD, J_RS1)
    a.br_cc(CC_E, "j32_oi_srli_plain")
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_E, "j32_oi_srli_plain")
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")           # insn2, len2
    a.mov(J_S0, J_E1)                 # J_S0 = len2
    a.cmpi(J_E1, 4)
    a.br_cc(CC_E, "j_rotr_slli32")
    a.cmpi(J_E1, 2)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    # 16-bit C.SLLI rB, 32-k (rB must equal J_RS1!)
    a.andl(R_TMP, J_E0, 0xF003)
    a.cmpl(R_TMP, 0x0002)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(J_E4, J_E0, 7)
    a.andi(J_E4, J_E4, 31)            # rB
    a.cmp(J_E4, J_RS1)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(R_TMP, J_E0, 2)
    a.andi(R_TMP, R_TMP, 31)          # sh2
    a.add(R_TMP, R_TMP, J_IMM)
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.br("j_rotr_peek3")
    a.label("j_rotr_slli32")
    # 32-bit SLLI rB, rs, 32-k: (insn2 & 0xFE00707F) == 0x00001013
    a.andl(R_TMP, J_E0, 0xFE00707F)
    a.cmpl(R_TMP, 0x00001013)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RS1)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(R_TMP, J_E0, 20)
    a.andi(R_TMP, R_TMP, 31)          # sh2
    a.add(R_TMP, R_TMP, J_IMM)
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(J_E4, J_E0, 7)
    a.andi(J_E4, J_E4, 31)            # rB
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "j32_oi_srli_plain")
    a.cmp(J_E4, J_RD)
    a.br_cc(CC_E, "j32_oi_srli_plain")
    a.label("j_rotr_peek3")
    # J_E4 = rB, J_S0 = len2. Peek insn3 at J_PC + 4 + len2!
    a.add(J_E0, J_PC, J_ILEN)
    a.add(J_E0, J_E0, J_S0)
    a.call("jit_peek_insn")           # insn3, len3
    a.mov(J_S1, J_E1)                 # J_S1 = len3
    a.cmpi(J_E1, 2)
    a.br_cc(CC_E, "j_rotr_cor")
    a.cmpi(J_E1, 4)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    # 32-bit OR rd3, a3, b3: (insn3 & 0xFE00707F) == 0x00006033
    a.andl(R_TMP, J_E0, 0xFE00707F)
    a.cmpl(R_TMP, 0x00006033)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(J_E5, J_E0, 7)
    a.andi(J_E5, J_E5, 31)            # rd3
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)          # a3
    a.shri(R_TMP2, J_E0, 20)
    a.andi(R_TMP2, R_TMP2, 31)        # b3
    a.br("j_rotr_chk3")
    a.label("j_rotr_cor")
    # 16-bit C.OR rd3, b3: (insn3 & 0xFC63) == 0x8C41
    a.andl(R_TMP, J_E0, 0xFC63)
    a.cmpl(R_TMP, 0x8C41)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.shri(J_E5, J_E0, 7)
    a.andi(J_E5, J_E5, 7)
    a.addi(J_E5, J_E5, 8)             # rd3 = a3
    a.mov(R_TMP, J_E5)
    a.shri(R_TMP2, J_E0, 2)
    a.andi(R_TMP2, R_TMP2, 7)
    a.addi(R_TMP2, R_TMP2, 8)         # b3
    a.label("j_rotr_chk3")
    # Check {a3, b3} == {J_RD (rA), J_E4 (rB)}
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j_rotr_chk3_swap")
    a.cmp(R_TMP2, J_E4)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.br("j_rotr_match")
    a.label("j_rotr_chk3_swap")
    a.cmp(R_TMP, J_E4)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.cmp(R_TMP2, J_RD)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    a.label("j_rotr_match")
    # J_E5 = rd3 must be J_RD (rA) or J_E4 (rB). Set J_RS2 = rTmp!
    a.cmp(J_E5, J_RD)
    a.br_cc(CC_E, "j_rotr_dst_a")
    a.cmp(J_E5, J_E4)
    a.br_cc(CC_NE, "j32_oi_srli_plain")
    # rDst = rB (J_E4), rTmp = rA (J_RD), tmp_op = 0x09B (shri), tmp_sh = k
    a.mov(J_RS2, J_RD)
    a.mov(J_RD, J_E4)
    a.movl(J_OP, 0x09B)
    a.mov(J_E5, J_IMM)
    a.br("j_rotr_chk_dead")
    a.label("j_rotr_dst_a")
    # rDst = rA (J_RD), rTmp = rB (J_E4), tmp_op = 0x093 (shli), tmp_sh = 32 - k
    a.mov(J_RS2, J_E4)
    a.movl(J_OP, 0x093)
    a.addi(J_E5, 63, 32)
    a.sub(J_E5, J_E5, J_IMM)
    a.label("j_rotr_chk_dead")
    # Multi-insn (up to 4 pure ALU insns) dead-rTmp lookahead: elides ALL 6 dead rTmp shifts in SHA-256!
    # Preserves J_RD, J_RS1, J_RS2 (rTmp), J_OP, J_IMM, J_E5, J_S0, J_S1!
    a.push(J_E4)
    a.push(J_E5)
    a.add(J_E4, J_PC, J_ILEN)
    a.add(J_E4, J_E4, J_S0)
    a.add(J_E4, J_E4, J_S1)           # peek_pc
    a.addi(J_E5, 63, 4)               # up to 4 insns ahead
    a.label("j_rotr_dead_loop")
    a.cmpi(J_E5, 0)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.mov(J_E0, J_E4)
    a.call("jit_peek_insn")           # J_E0 = insn, J_E1 = ilen (0/2/4)
    a.cmpi(J_E1, 0)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.add(J_E4, J_E4, J_E1)
    a.addi(J_E5, J_E5, -1)
    a.cmpi(J_E1, 2)
    a.br_cc(CC_E, "j_rotr_dead_c16")
    # 32-bit insn: allow LUI (0x37), AUIPC (0x17), OP-IMM (0x13), OP (0x33)
    a.andi(R_TMP, J_E0, 0x7F)
    a.shri(R_TMP2, J_E0, 7)
    a.andi(R_TMP2, R_TMP2, 31)        # rd
    a.cmpi(R_TMP, 0x37)
    a.br_cc(CC_E, "j_rotr_dead_wr_only")
    a.cmpi(R_TMP, 0x17)
    a.br_cc(CC_E, "j_rotr_dead_wr_only")
    a.cmpi(R_TMP, 0x13)
    a.br_cc(CC_E, "j_rotr_dead_opimm")
    a.cmpi(R_TMP, 0x33)
    a.br_cc(CC_NE, "j_rotr_dead_no")
    # OP (0x33): check rs1 != rTmp and rs2 != rTmp!
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.shri(R_TMP, J_E0, 20)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.cmp(R_TMP2, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_yes")
    a.br("j_rotr_dead_loop")
    a.label("j_rotr_dead_opimm")
    a.shri(R_TMP, J_E0, 15)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.label("j_rotr_dead_wr_only")
    a.cmp(R_TMP2, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_yes")
    a.br("j_rotr_dead_loop")
    a.label("j_rotr_dead_c16")
    # 16-bit compressed pure ALU: C.SUB/C.XOR/C.OR/C.AND (op2==1, f3==4, bits[11:10]==3)
    a.andi(R_TMP, J_E0, 3)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_NE, "j_rotr_dead_no")
    a.shri(R_TMP, J_E0, 10)
    a.andi(R_TMP, R_TMP, 0x3F)
    a.cmpi(R_TMP, 0x23)               # (f3=4 << 3) | 3 (bit12=0, bits[11:10]=3)
    a.br_cc(CC_NE, "j_rotr_dead_no")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 7)
    a.addi(R_TMP, R_TMP, 8)           # rd' (also read!)
    a.cmp(R_TMP, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.shri(R_TMP, J_E0, 2)
    a.andi(R_TMP, R_TMP, 7)
    a.addi(R_TMP, R_TMP, 8)           # rs2'
    a.cmp(R_TMP, J_RS2)
    a.br_cc(CC_E, "j_rotr_dead_no")
    a.br("j_rotr_dead_loop")
    a.label("j_rotr_dead_yes")
    a.pop(J_E5)
    a.pop(J_E4)
    a.br("j_rotr_emit_ror")
    a.label("j_rotr_dead_no")
    a.pop(J_E5)
    a.pop(J_E4)
    a.label("j_rotr_emit_tmp")
    # CRITICAL: if rTmp == rs1 (e.g. srli rA, rs, k; slli/c.slli rs, rs, 32-k; or rA, rA, rs),
    # emit rori FIRST so host[rs1] is not clobbered before rori reads it!
    a.cmp(J_RS2, J_RS1)
    a.br_cc(CC_E, "j_rotr_ror_then_tmp")
    # rTmp != rs1 (includes rDst == rs1): emit tmp BEFORE rori!
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.mov(J_E3, J_OP)
    a.call("jit_sched_alu1_imm")
    a.label("j_rotr_emit_ror")
    # Emit single ALU1 `rori (0x0AB) host[J_RD], host[J_RS1], k`!
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E4)
    a.andi(J_E2, J_IMM, 31)
    a.movl(J_E3, 0x0AB)               # rori (ALU1!)
    a.call("jit_sched_alu1_imm")
    a.br("j_rotr_done")
    a.label("j_rotr_ror_then_tmp")
    # rTmp == rs1 (rDst != rs1): emit rori FIRST, THEN preserve architectural rTmp!
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.mov(J_E1, J_E4)
    a.andi(J_E2, J_IMM, 31)
    a.movl(J_E3, 0x0AB)               # rori (ALU1!)
    a.call("jit_sched_alu1_imm")
    a.mov(J_E0, J_E4)                 # host[rTmp] == host[rs1]
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.mov(J_E3, J_OP)
    a.call("jit_sched_alu1_imm")
    a.label("j_rotr_done")
    a.mov(J_E0, J_S0)
    a.call("jit_consume_fused_insn")
    a.mov(J_E0, J_S1)
    a.call("jit_consume_fused_insn")
    a.br("jcb_next")

    a.label("j32_oi_srli_plain")
    a.movl(J_OP, 0x09B)
    a.call("jcg_shift_imm")
    a.br("jcb_next")
    a.label("j32_oi_sra")
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x08B)
    a.call("jcg_shift_imm")
    a.br("jcb_next")

    # Try 2-insn ANDN fusion: `xori rd1, rs1, -1` + `and/c.and rd1, r_other, rd1` -> `0x110 andn`!
    a.label("j32_oi_chk_andn")
    a.cmpi(J_OP, 4)                   # XORI?
    a.br_cc(CC_NE, "j32_oi_alu")
    a.cmpi(J_IMM, -1)
    a.br_cc(CC_NE, "j32_oi_alu")
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "j32_oi_alu")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_E, "j32_oi_alu")
    a.add(J_E0, J_PC, J_ILEN)
    a.call("jit_peek_insn")           # insn2, len2
    a.cmpi(J_E1, 2)
    a.br_cc(CC_E, "j_andn_cand")
    a.cmpi(J_E1, 4)
    a.br_cc(CC_NE, "j32_oi_alu")
    # 32-bit AND rd2, a, b: (insn2 & 0xFE00707F) == 0x00007033
    a.andl(R_TMP, J_E0, 0xFE00707F)
    a.cmpl(R_TMP, 0x00007033)
    a.br_cc(CC_NE, "j32_oi_alu")
    a.shri(R_TMP, J_E0, 7)
    a.andi(R_TMP, R_TMP, 31)
    a.cmp(R_TMP, J_RD)
    a.br_cc(CC_NE, "j32_oi_alu")
    a.shri(J_E4, J_E0, 15)
    a.andi(J_E4, J_E4, 31)
    a.shri(J_E5, J_E0, 20)
    a.andi(J_E5, J_E5, 31)
    a.br("j_andn_chk_ab")
    a.label("j_andn_cand")
    # 16-bit C.AND rd2, b: (insn2 & 0xFC63) == 0x8C61
    a.andl(R_TMP, J_E0, 0xFC63)
    a.cmpl(R_TMP, 0x8C61)
    a.br_cc(CC_NE, "j32_oi_alu")
    a.shri(J_E4, J_E0, 7)
    a.andi(J_E4, J_E4, 7)
    a.addi(J_E4, J_E4, 8)
    a.cmp(J_E4, J_RD)
    a.br_cc(CC_NE, "j32_oi_alu")
    a.shri(J_E5, J_E0, 2)
    a.andi(J_E5, J_E5, 7)
    a.addi(J_E5, J_E5, 8)
    a.label("j_andn_chk_ab")
    a.cmp(J_E4, J_RD)
    a.br_cc(CC_NE, "j_andn_try_b")
    a.cmp(J_E5, J_RD)
    a.br_cc(CC_E, "j32_oi_alu")
    a.mov(J_RS2, J_E5)
    a.br("j_andn_emit")
    a.label("j_andn_try_b")
    a.cmp(J_E5, J_RD)
    a.br_cc(CC_NE, "j32_oi_alu")
    a.mov(J_RS2, J_E4)
    a.label("j_andn_emit")
    # Emit flex `0x110 andn host[J_RD], host[r_other (J_RS2)], host[J_RS1]` (r_other & ~rs1)!
    a.mov(J_S1, J_E1)                 # save len2
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)                 # x = host[r_other]
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)                 # y = host[rs1]
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")          # d = host[rd]
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x110)               # andn (flex ALU0/ALU1!)
    a.call("jit_sched_alu_rr")
    a.mov(J_E0, J_S1)
    a.call("jit_consume_fused_insn")
    a.br("jcb_next")

    a.label("j32_oi_alu")
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    # --- OP (0x33): RV32I + RV32M (inline hardware IMULS/IMULUS + SHLD|CATNE20!) ---
    a.label("j32_op_reg")
    a.shri(R_TMP, J_INSN, 25)         # funct7
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "j32_or_do")
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "j32_muldiv")
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_OP, 0)                   # SUB -> code 8
    a.br_cc(CC_NE, "j32_or_sra")
    a.addi(J_OP, 63, 8)
    a.br("j32_or_do")
    a.label("j32_or_sra")
    a.cmpi(J_OP, 5)                   # SRA -> code 9
    a.br_cc(CC_NE, "jcb_end_interp")
    a.addi(J_OP, 63, 9)
    a.label("j32_or_do")
    a.call("jcg_alu_rr")
    a.br("jcb_next")
    a.label("j32_muldiv")
    a.call("jcg_muldiv")
    a.br("jcb_next")

    # --- LOAD (0x03) ---
    a.label("j32_load")
    # Valid funct3: 0(lb), 1(lh), 2(lw), 4(lbu), 5(lhu)
    a.cmpi(J_OP, 3)
    a.br_cc(CC_E, "jcb_end_interp")
    a.cmpi(J_OP, 6)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.srai(J_IMM, J_INSN, 20)
    if enable_hw_tlb:
        # Fast-skip unless Sv32 LBU with rd!=0 and rs1!=0 and stub headroom
        a.cmpi(J_OP, 4)               # LBU?
        a.br_cc(CC_NE, "j32_load_plain")
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "j32_load_plain")
        a.cmpi(J_RD, 0)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmpi(J_RS1, 0)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmp(J_RD, J_RS1)
        a.br_cc(CC_E, "j32_load_plain")
        a.ld_state(R_TMP, OFF_JIT_FWD_CNT)
        a.add(R_TMP, R_TMP, J_STUB_CNT)
        a.cmpi(R_TMP, JIT_STUB_MAX - 8)
        a.br_cc(CC_AE, "j32_load_plain")

        # --- Pattern A: memcpy head/tail 4B copy (`lbu r3,3(s); lbu r2,2(s); lbu r1,1(s); lbu r0,0(s); sb r3..r0, 3..0(d)`) ---
        a.cmpi(J_IMM, 3)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        # +4: lbu r2, 2(src) -> (i & 0xFFFFF07F) == (0x00204003 | (src<<15))
        a.addi(J_E0, J_PC, 4)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.andl(R_TMP, J_E0, 0xFFFFF07F)
        a.shli(R_TMP2, J_RS1, 15)
        a.orl(R_TMP2, R_TMP2, 0x00204003)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shri(J_E4, J_E0, 7)
        a.andi(J_E4, J_E4, 31)        # r2
        a.cmpi(J_E4, 0)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_E4, J_RS1)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_E4, J_RD)
        a.br_cc(CC_E, "j32_ld_try_be4")
        # +8: lbu r1, 1(src)
        a.addi(J_E0, J_PC, 8)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.andl(R_TMP, J_E0, 0xFFFFF07F)
        a.shli(R_TMP2, J_RS1, 15)
        a.orl(R_TMP2, R_TMP2, 0x00104003)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shri(J_E5, J_E0, 7)
        a.andi(J_E5, J_E5, 31)        # r1
        a.cmpi(J_E5, 0)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_E5, J_RS1)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_E5, J_RD)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_E5, J_E4)
        a.br_cc(CC_E, "j32_ld_try_be4")
        # +12: lbu r0, 0(src) (r0 MAY equal src!)
        a.addi(J_E0, J_PC, 12)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.andl(R_TMP, J_E0, 0xFFFFF07F)
        a.shli(R_TMP2, J_RS1, 15)
        a.orl(R_TMP2, R_TMP2, 0x00004003)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shri(J_S0, J_E0, 7)
        a.andi(J_S0, J_S0, 31)        # r0
        a.cmpi(J_S0, 0)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S0, J_RD)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S0, J_E4)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S0, J_E5)
        a.br_cc(CC_E, "j32_ld_try_be4")
        # +16: sb r3, 3(dst) -> (i & 0xFFF07FFF) == (0x000001A3 | (r3<<20))
        a.addi(J_E0, J_PC, 16)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.andl(R_TMP, J_E0, 0xFFF07FFF)
        a.shli(R_TMP2, J_RD, 20)
        a.orl(R_TMP2, R_TMP2, 0x000001A3)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shri(J_S1, J_E0, 15)
        a.andi(J_S1, J_S1, 31)        # dst
        a.cmpi(J_S1, 0)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S1, J_RD)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S1, J_E4)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S1, J_E5)
        a.br_cc(CC_E, "j32_ld_try_be4")
        a.cmp(J_S1, J_S0)
        a.br_cc(CC_E, "j32_ld_try_be4")
        # +20: sb r2, 2(dst)
        a.addi(J_E0, J_PC, 20)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shli(R_TMP, J_E4, 20)
        a.shli(R_TMP2, J_S1, 15)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x00000123)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        # +24: sb r1, 1(dst)
        a.addi(J_E0, J_PC, 24)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shli(R_TMP, J_E5, 20)
        a.shli(R_TMP2, J_S1, 15)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x000000A3)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        # +28: sb r0, 0(dst)
        a.addi(J_E0, J_PC, 28)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        a.shli(R_TMP, J_S0, 20)
        a.shli(R_TMP2, J_S1, 15)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x00000023)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_ld_try_be4")
        # ALL 8 INSNS MATCHED! Emit ld32_guest_va R_M0, src -> st32_guest_va dst, R_M0 -> unpack r3,r2,r1,r0!
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_RB_PC)
        a.st32_cms(R_TMP, 63)         # without speculation: never hoist this load over an in-flight MUL
        a.push(J_S0)                  # [SP+12]=r0
        a.push(J_E5)                  # [SP+8]=r1
        a.push(J_E4)                  # [SP+4]=r2
        a.push(J_S1)                  # [SP+0]=dst
        a.mov(J_IMM, 63)
        a.call("jcg_load_fused")      # raw word -> host[r3] (replaying the guest code writes r3 first)
        a.pop(J_RS1)                  # dst
        a.mov(J_RS2, J_RD)
        a.mov(J_IMM, 63)
        a.call("jcg_store_fused")
        a.mov(J_E0, J_RD)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)             # raw
        # Unpack the exact architectural bytes into r2, r1, r0, then r3
        for sh in (16, 8, 0):
            a.pop(J_E0)
            a.call("jit_rv_to_host")
            if sh:
                a.push(J_E0)
                a.mov(J_E1, J_E5)
                a.addi(J_E2, 63, sh)
                a.movl(J_E3, 0x09B)   # shri
                a.call("jit_sched_alu1_imm")
                a.pop(J_E0)
                a.mov(J_E1, J_E0)
            else:
                a.mov(J_E1, J_E5)
            a.movl(J_E2, 0xFF)
            a.movl(J_E3, 0x1A3)
            a.call("jit_sched_alu0_lit")
        a.mov(J_E0, J_E5)
        a.mov(J_E1, J_E5)
        a.addi(J_E2, 63, 24)
        a.movl(J_E3, 0x09B)           # r3 = raw >> 24
        a.call("jit_sched_alu1_imm")
        for _ in range(7):
            a.addi(J_E0, 63, 4)
            a.call("jit_consume_fused_insn")
        a.br("jcb_next")

        # --- Pattern B: SHA-256 w[0..15] 4-byte Big-Endian load fusion (10 insns -> 1 ld32 + bswap!) ---
        # +0: lbu r0,off(b); +4: lbu r1,off+1(b); +8: c.slli r0,24; +10: lbu r2,off+2(b); +14: lbu r3,off+3(b);
        # +18: c.slli r1,16; +20: c.or r0,r1; +22: c.slli r2,8; +24: c.or r2,r3; +26: c.or r0,r2
        a.label("j32_ld_try_be4")
        # Require r0 in x8..x15 (so c.or applies) and off <= 2040 (off+3 fits imm12)
        a.cmpi(J_RD, 8)
        a.br_cc(CC_B, "j32_load_plain")
        a.cmpi(J_RD, 16)
        a.br_cc(CC_AE, "j32_load_plain")
        # +8: c.slli r0, 24 == 0x0062 | (r0 << 7) (fast 1-peek filter!)
        a.addi(J_E0, J_PC, 8)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.shli(R_TMP, J_RD, 7)
        a.ori(R_TMP, R_TMP, 0x0062)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_load_plain")
        # +4: lbu r1, (off+1)(base)
        a.addi(J_E0, J_PC, 4)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_load_plain")
        a.andl(R_TMP, J_E0, 0x000FF07F)
        a.shli(R_TMP2, J_RS1, 15)
        a.orl(R_TMP2, R_TMP2, 0x00004003)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.srai(R_TMP, J_E0, 20)
        a.addi(R_TMP2, J_IMM, 1)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.shri(J_E4, J_E0, 7)
        a.andi(J_E4, J_E4, 31)        # r1
        a.cmpi(J_E4, 8)
        a.br_cc(CC_B, "j32_load_plain")
        a.cmpi(J_E4, 16)
        a.br_cc(CC_AE, "j32_load_plain")
        a.cmp(J_E4, J_RD)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmp(J_E4, J_RS1)
        a.br_cc(CC_E, "j32_load_plain")
        # +10: lbu r2, (off+2)(base)
        a.addi(J_E0, J_PC, 10)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_load_plain")
        a.andl(R_TMP, J_E0, 0x000FF07F)
        a.shli(R_TMP2, J_RS1, 15)
        a.orl(R_TMP2, R_TMP2, 0x00004003)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.srai(R_TMP, J_E0, 20)
        a.addi(R_TMP2, J_IMM, 2)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.shri(J_E5, J_E0, 7)
        a.andi(J_E5, J_E5, 31)        # r2
        a.cmpi(J_E5, 8)
        a.br_cc(CC_B, "j32_load_plain")
        a.cmpi(J_E5, 16)
        a.br_cc(CC_AE, "j32_load_plain")
        a.cmp(J_E5, J_RD)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmp(J_E5, J_E4)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmp(J_E5, J_RS1)
        a.br_cc(CC_E, "j32_load_plain")
        # +14: lbu r3, (off+3)(base)
        a.addi(J_E0, J_PC, 14)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_load_plain")
        a.andl(R_TMP, J_E0, 0x000FF07F)
        a.shli(R_TMP2, J_RS1, 15)
        a.orl(R_TMP2, R_TMP2, 0x00004003)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.srai(R_TMP, J_E0, 20)
        a.addi(R_TMP2, J_IMM, 3)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.shri(J_S0, J_E0, 7)
        a.andi(J_S0, J_S0, 31)        # r3
        a.cmpi(J_S0, 8)
        a.br_cc(CC_B, "j32_load_plain")
        a.cmpi(J_S0, 16)
        a.br_cc(CC_AE, "j32_load_plain")
        a.cmp(J_S0, J_RD)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmp(J_S0, J_E4)
        a.br_cc(CC_E, "j32_load_plain")
        a.cmp(J_S0, J_E5)
        a.br_cc(CC_E, "j32_load_plain")
        # +18: c.slli r1, 16 == 0x0042 | (r1 << 7)
        a.addi(J_E0, J_PC, 18)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.shli(R_TMP, J_E4, 7)
        a.ori(R_TMP, R_TMP, 0x0042)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_load_plain")
        # +20: c.or r0, r1 == 0x8C41 | ((r0-8)<<7) | ((r1-8)<<2)
        a.addi(J_E0, J_PC, 20)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.addi(R_TMP, J_RD, -8)
        a.shli(R_TMP, R_TMP, 7)
        a.addi(R_TMP2, J_E4, -8)
        a.shli(R_TMP2, R_TMP2, 2)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x8C41)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_load_plain")
        # +22: c.slli r2, 8 == 0x0022 | (r2 << 7)
        a.addi(J_E0, J_PC, 22)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.shli(R_TMP, J_E5, 7)
        a.ori(R_TMP, R_TMP, 0x0022)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_load_plain")
        # +24: c.or r2, r3
        a.addi(J_E0, J_PC, 24)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.addi(R_TMP, J_E5, -8)
        a.shli(R_TMP, R_TMP, 7)
        a.addi(R_TMP2, J_S0, -8)
        a.shli(R_TMP2, R_TMP2, 2)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x8C41)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_load_plain")
        # +26: c.or r0, r2
        a.addi(J_E0, J_PC, 26)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 2)
        a.br_cc(CC_NE, "j32_load_plain")
        a.addi(R_TMP, J_RD, -8)
        a.shli(R_TMP, R_TMP, 7)
        a.addi(R_TMP2, J_E5, -8)
        a.shli(R_TMP2, R_TMP2, 2)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x8C41)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_load_plain")
        # ALL 10 INSNS MATCHED! Emit EA + single unaligned ld32_guest_va + 3-cycle bswap32 + exact r1/r2/r3!
        a.movl(R_TMP, JIT_SCHED_HDR + OFF_SH_MMX_RB_PC)
        a.st32_cms(R_TMP, 63)         # without speculation: never hoist this load over an in-flight MUL
        a.push(J_S0)                  # [SP+8]=r3
        a.push(J_E5)                  # [SP+4]=r2
        a.push(J_E4)                  # [SP+0]=r1
        a.call("jcg_load_fused")      # raw word -> host[r0]
        a.mov(J_E0, J_RD)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)             # host[r0]
        # 3-cycle parallel bswap32 -> host[r0] + exact host[r1], host[r2], host[r3]!
        a.addi(J_E0, 63, R_M1)
        a.mov(J_E1, J_E5)
        a.addi(J_E2, 63, 8)
        a.movl(J_E3, 0x0AB)           # rori R_M1, raw, 8
        a.call("jit_sched_alu1_imm")
        a.addi(J_E0, 63, R_M2)
        a.mov(J_E1, J_E5)
        a.addi(J_E2, 63, 24)
        a.movl(J_E3, 0x0AB)           # rori R_M2, raw, 24
        a.call("jit_sched_alu1_imm")
        a.addi(J_E0, 63, R_M1)
        a.addi(J_E1, 63, R_M1)
        a.movl(J_E2, 0xFF00FF00)
        a.movl(J_E3, 0x1A3)           # R_M1 = b0<<24 | b2<<8
        a.call("jit_sched_alu0_lit")
        a.addi(J_E0, 63, R_M2)
        a.addi(J_E1, 63, R_M2)
        a.movl(J_E2, 0x00FF00FF)
        a.movl(J_E3, 0x1A3)           # R_M2 = b1<<16 | b3
        a.call("jit_sched_alu0_lit")
        a.addi(R_TMP, R_SP, 8)
        a.ld32_cms(J_E0, R_TMP)       # r3, before host[r0] is overwritten
        a.call("jit_rv_to_host")
        a.mov(J_E1, J_E5)
        a.addi(J_E2, 63, 24)
        a.movl(J_E3, 0x09B)           # host[r3] = b3
        a.call("jit_sched_alu1_imm")
        a.mov(J_E0, J_E5)
        a.addi(J_E1, 63, R_M1)
        a.addi(J_E2, 63, R_M2)
        a.movl(J_E3, 0x138)           # host[r0] = bswap32(raw)
        a.call("jit_sched_alu_rr")
        a.pop(J_E0)                   # r1
        a.call("jit_rv_to_host")
        a.addi(J_E1, 63, R_M2)
        a.movl(J_E2, 0x00FF0000)
        a.movl(J_E3, 0x1A3)           # host[r1] = b1 << 16
        a.call("jit_sched_alu0_lit")
        a.pop(J_E0)                   # r2
        a.call("jit_rv_to_host")
        a.mov(J_E1, J_E5)
        a.movl(J_E2, 0xFFFF)
        a.movl(J_E3, 0x1A3)           # host[r2] = (b2 << 8) | b3
        a.call("jit_sched_alu0_lit")
        a.pop(R_TMP)                  # (r3 is done)
        # Consume 9 fused insns: 4, 2, 4, 4, 2, 2, 2, 2, 2 (total +24B -> J_ILEN = 28B!)
        for flen in (4, 2, 4, 4, 2, 2, 2, 2, 2):
            a.addi(J_E0, 63, flen)
            a.call("jit_consume_fused_insn")
        a.br("jcb_next")

    a.label("j32_load_plain")
    a.call("jcg_load")
    a.br("jcb_next")

    # --- STORE (0x23) ---
    a.label("j32_store")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.srai(J_IMM, J_INSN, 25)
    a.shli(J_IMM, J_IMM, 5)
    a.or_(J_IMM, J_IMM, J_RD)
    if enable_hw_tlb:
        # 4-byte store coalescing for Clang RV32 memcpy (`sb rs2,0(rs1); srli t,rs2,24; sb t,3(rs1);
        # srli t,rs2,16; sb t,2(rs1); srli t,rs2,8; sb t,1(rs1)` -> single unaligned HW-TLB st32_guest_va
        # + srli t,rs2,8! Quirk 3.5 Probe 4 verified unaligned st32 inside a page + clean cause=2 page-cross divert!)
        a.cmpi(R_SATP, 0)
        a.br_cc(CC_GE, "j32_store_plain")
        a.cmpi(J_OP, 0)               # SB?
        a.br_cc(CC_NE, "j32_store_plain")
        a.cmpi(J_IMM, 0)              # imm == 0?
        a.br_cc(CC_NE, "j32_store_plain")
        a.cmpi(J_RS1, 0)
        a.br_cc(CC_E, "j32_store_plain")
        a.cmpi(J_RS2, 0)
        a.br_cc(CC_E, "j32_store_plain")
        # +4: srli rtmp, rs2, 24 -> (i & 0xFFFFF07F) == (0x01805013 | (rs2 << 15))
        a.addi(J_E0, J_PC, 4)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_store_plain")
        a.andl(R_TMP, J_E0, 0xFFFFF07F)
        a.shli(R_TMP2, J_RS2, 15)
        a.orl(R_TMP2, R_TMP2, 0x01805013)
        a.cmp(R_TMP, R_TMP2)
        a.br_cc(CC_NE, "j32_store_plain")
        a.shri(J_E4, J_E0, 7)
        a.andi(J_E4, J_E4, 31)        # J_E4 = rtmp
        a.cmpi(J_E4, 0)
        a.br_cc(CC_E, "j32_store_plain")
        a.cmp(J_E4, J_RS1)
        a.br_cc(CC_E, "j32_store_plain")
        a.cmp(J_E4, J_RS2)
        a.br_cc(CC_E, "j32_store_plain")
        # +8: sb rtmp, 3(rs1) -> 0x000001A3 | (rtmp << 20) | (rs1 << 15)
        a.addi(J_E0, J_PC, 8)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_store_plain")
        a.shli(R_TMP, J_E4, 20)
        a.shli(R_TMP2, J_RS1, 15)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x000001A3)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_store_plain")
        # +12: srli rtmp, rs2, 16 -> 0x01005013 | (rs2 << 15) | (rtmp << 7)
        a.addi(J_E0, J_PC, 12)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_store_plain")
        a.shli(R_TMP, J_RS2, 15)
        a.shli(R_TMP2, J_E4, 7)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x01005013)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_store_plain")
        # +16: sb rtmp, 2(rs1) -> 0x00000123 | (rtmp << 20) | (rs1 << 15)
        a.addi(J_E0, J_PC, 16)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_store_plain")
        a.shli(R_TMP, J_E4, 20)
        a.shli(R_TMP2, J_RS1, 15)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x00000123)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_store_plain")
        # +20: srli rtmp, rs2, 8 -> 0x00805013 | (rs2 << 15) | (rtmp << 7)
        a.addi(J_E0, J_PC, 20)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_store_plain")
        a.shli(R_TMP, J_RS2, 15)
        a.shli(R_TMP2, J_E4, 7)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x00805013)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_store_plain")
        # +24: sb rtmp, 1(rs1) -> 0x000000A3 | (rtmp << 20) | (rs1 << 15)
        a.addi(J_E0, J_PC, 24)
        a.call("jit_peek_insn")
        a.cmpi(J_E1, 4)
        a.br_cc(CC_NE, "j32_store_plain")
        a.shli(R_TMP, J_E4, 20)
        a.shli(R_TMP2, J_RS1, 15)
        a.or_(R_TMP, R_TMP, R_TMP2)
        a.orl(R_TMP, R_TMP, 0x000000A3)
        a.cmp(J_E0, R_TMP)
        a.br_cc(CC_NE, "j32_store_plain")
        # ALL 7 INSNS MATCHED! Emit single HW-TLB st32_guest_va (divert -> STUB_INTERP at J_PC) + shri rtmp, rs2, 8!
        a.push(J_E4)
        a.call("jcg_store_fused")     # page-cross / fault: ROLLBK or STUB_INTERP replays the 7 original insns
        a.pop(J_E4)
        a.mov(J_E0, J_RS2)
        a.call("jit_rv_to_host")
        a.mov(J_E5, J_E0)             # host_rs2
        # Preserve architectural rtmp = rs2 >> 8
        a.mov(J_E0, J_E4)
        a.call("jit_rv_to_host")
        a.mov(J_E1, J_E5)
        a.addi(J_E2, 63, 8)
        a.movl(J_E3, 0x09B)           # shri (ALU1!)
        a.call("jit_sched_alu1_imm")
        for _ in range(6):
            a.addi(J_E0, 63, 4)
            a.call("jit_consume_fused_insn")
        a.br("jcb_next")
    a.label("j32_store_plain")
    a.call("jcg_store")
    a.br("jcb_next")

    # --- BRANCH (0x63) ---
    a.label("j32_branch")
    # Extract B-immediate
    a.shri(J_IMM, J_INSN, 19)
    a.andl(J_IMM, J_IMM, 0x1000)
    a.shli(R_TMP, J_INSN, 4)
    a.andl(R_TMP, R_TMP, 0x0800)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 20)
    a.andl(R_TMP, R_TMP, 0x07E0)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 7)
    a.andi(R_TMP, R_TMP, 0x001E)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(J_IMM, J_IMM, 19)
    a.srai(J_IMM, J_IMM, 19)
    # Map funct3 -> TM5800 CC
    for f3, cc in ((0, CC_E), (1, CC_NE), (4, CC_L), (5, CC_GE), (6, CC_B), (7, CC_AE)):
        nxt = a.uid("jbr_cc")
        a.cmpi(J_OP, f3)
        a.br_cc(CC_NE, nxt)
        a.addi(J_OP, 63, cc)
        a.br("jcg_branch")
        a.label(nxt)
    a.br("jcb_end_interp")

    # --- JAL (0x6F) ---
    a.label("j32_jal")
    a.shri(J_IMM, J_INSN, 11)
    a.andl(J_IMM, J_IMM, 0x00100000)
    a.andl(R_TMP, J_INSN, 0x000FF000)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 9)
    a.andl(R_TMP, R_TMP, 0x00000800)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shri(R_TMP, J_INSN, 20)
    a.andl(R_TMP, R_TMP, 0x000007FE)
    a.or_(J_IMM, J_IMM, R_TMP)
    a.shli(J_IMM, J_IMM, 11)
    a.srai(J_IMM, J_IMM, 11)
    a.br("jcg_jal")

    # --- JALR (0x67) ---
    a.label("j32_jalr")
    a.cmpi(J_OP, 0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.srai(J_IMM, J_INSN, 20)
    a.br("jcg_jalr")

    # --- LOAD-FP (0x07): FLD (f3=3) / FLW (f3=2) ---
    a.label("j32_fload")
    _emit_fp_fs_guard(a)
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "j32_fload_do")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.label("j32_fload_do")
    a.srai(J_IMM, J_INSN, 20)
    a.call("jcg_fload")
    a.br("jcb_next")

    # --- STORE-FP (0x27): FSD (f3=3) / FSW (f3=2) ---
    a.label("j32_fstore")
    _emit_fp_fs_guard(a)
    a.cmpi(J_RS2, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "j32_fstore_do")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.label("j32_fstore_do")
    a.srai(J_IMM, J_INSN, 25)
    a.shli(J_IMM, J_IMM, 5)
    a.or_(J_IMM, J_IMM, J_RD)
    a.call("jcg_fstore")
    a.br("jcb_next")

    # --- FMADD/FMSUB/FNMSUB/FNMADD.D (0x43/0x47/0x4B/0x4F, fmt=1) ---
    a.label("j32_op_fmadd")
    _emit_fp_fs_guard(a)
    a.shri(R_TMP, J_INSN, 25)
    a.andi(R_TMP, R_TMP, 3)
    a.cmpi(R_TMP, 1)                  # fmt == 1 (.D)
    a.br_cc(CC_NE, "jcb_end_interp")
    # Inline only when rm == RNE (0) or (rm == DYN (7) and frm == 0)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "j32_fma_rm_ok")
    a.cmpi(J_OP, 7)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.ld_state(R_TMP, s2.OFF_FCSR)
    a.testl(R_TMP, 0xE0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.label("j32_fma_rm_ok")
    a.shri(J_IMM, J_INSN, 27)         # rs3 (0..31)
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS2, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_IMM, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.shri(J_OP, J_E4, 2)
    a.andi(J_OP, J_OP, 3)             # 0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD
    a.call("jcg_fp_fma")
    a.br("jcb_next")

    # --- OP-FP (0x53): native HW FPU double-precision arithmetic, compares, FMV/FNEG, FCVT.D.W/WU ---
    a.label("j32_op_fp")
    _emit_fp_fs_guard(a)
    a.shri(J_E4, J_INSN, 25)          # funct7 (0..127)

    # 1. FLE.D / FLT.D / FEQ.D (f7 = 0x51, f3 = 0/1/2; J_RD is int GPR!)
    a.cmpi(J_E4, 0x51)
    a.br_cc(CC_NE, "j32_fp_not_cmp")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS2, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.call("jcg_fp_cmp")
    a.br("jcb_next")

    # 2. FMV.D / FNEG.D (f7 = 0x11, rs1 == rs2, f3 = 0 or 1)
    a.label("j32_fp_not_cmp")
    a.cmpi(J_E4, 0x11)
    a.br_cc(CC_NE, "j32_fp_not_sgnj")
    a.cmp(J_RS1, J_RS2)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_OP, 0)
    a.br_cc(CC_NE, "j32_fp_fneg")
    a.movl(J_OP, 0x350)               # FMOVF
    a.call("jcg_fp_unop")
    a.br("jcb_next")
    a.label("j32_fp_fneg")
    a.cmpi(J_OP, 1)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x360)               # FCHS
    a.call("jcg_fp_unop")
    a.br("jcb_next")

    # 3. FCVT.D.W / FCVT.D.WU (f7 = 0x69, rs2 = 0/1; exact for all valid rm 0..4!)
    a.label("j32_fp_not_sgnj")
    a.cmpi(J_E4, 0x69)
    a.br_cc(CC_NE, "j32_fp_arith")
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS2, 2)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_OP, 5)
    a.br_cc(CC_B, "j32_fp_cvt_ok")
    a.cmpi(J_OP, 7)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.ld_state(R_TMP, s2.OFF_FCSR)
    a.shri(R_TMP, R_TMP, 5)
    a.andi(R_TMP, R_TMP, 7)
    a.cmpi(R_TMP, 5)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.label("j32_fp_cvt_ok")
    a.call("jcg_fp_cvt_dw")
    a.br("jcb_next")

    # 4. FADD.D(0x01), FSUB.D(0x05), FMUL.D(0x09), FDIV.D(0x0D), FSQRT.D(0x2D, rs2=0)
    a.label("j32_fp_arith")
    # Guard rm == RNE (0) or (rm == DYN (7) and frm == 0), and J_RD/J_RS1 < 25
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "j32_fp_rm_ok")
    a.cmpi(J_OP, 7)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.ld_state(R_TMP, s2.OFF_FCSR)
    a.testl(R_TMP, 0xE0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.label("j32_fp_rm_ok")
    a.cmpi(J_RD, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 25)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_E4, 0x2D)                # FSQRT.D
    a.br_cc(CC_NE, "j32_fp_bin")
    a.cmpi(J_RS2, 0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x3EC)               # FSQRT|4
    a.call("jcg_fp_unop")
    a.br("jcb_next")
    a.label("j32_fp_bin")
    # J_RS2 may be 0..31 (jcg_fp_binop handles unpinned f25..f31 via fld64_cms w25!)
    a.cmpi(J_E4, 0x01)
    a.br_cc(CC_NE, "j32_fp_not_add")
    a.movl(J_OP, 0x344)               # FADD|4
    a.call("jcg_fp_binop")
    a.br("jcb_next")
    a.label("j32_fp_not_add")
    a.cmpi(J_E4, 0x05)
    a.br_cc(CC_NE, "j32_fp_not_sub")
    a.movl(J_OP, 0x34C)               # FSUB|4
    a.call("jcg_fp_binop")
    a.br("jcb_next")
    a.label("j32_fp_not_sub")
    a.cmpi(J_E4, 0x09)
    a.br_cc(CC_NE, "j32_fp_not_mul")
    a.movl(J_OP, 0x324)               # FMUL|4
    a.call("jcg_fp_binop")
    a.br("jcb_next")
    a.label("j32_fp_not_mul")
    a.cmpi(J_E4, 0x0D)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x32C)               # FDIV|4
    a.call("jcg_fp_binop")
    a.br("jcb_next")

    # --- SYSTEM (0x73): ECALL, SRET, and hot CSRs inline (zero 31-reg sync!) ---
    a.label("j32_system")
    a.cmpi(J_OP, 0)
    a.br_cc(CC_NE, "j32_sys_csr")
    # ECALL (0x00000073)
    a.cmpi(J_INSN, 0x73)
    a.br_cc(CC_E, "jcg_ecall")
    # SRET (0x10200073) — legal ONLY in S-mode (R_PRIV >= 1); U-mode traps via interpreter!
    a.cmpl(J_INSN, 0x10200073)
    a.br_cc(CC_NE, "j32_sys_not_sret")
    a.cmpi(R_PRIV, 0)
    a.br_cc(CC_E, "jcb_end_interp")
    a.br("jcg_sret")
    a.label("j32_sys_not_sret")
    if hw_tsc_time:
        # WFI (0x10500073) in wall-clock hw_tsc_time mode (wfi_fast_forward=False):
        # legal in S-mode (R_PRIV >= 1); set R_IRQ_CNT below zero so the next block immediately
        # checks hardware/timer IRQs without bouncing through jcb_bail_zero + interpreter!
        a.cmpl(J_INSN, 0x10500073)
        a.br_cc(CC_NE, "jcb_end_interp")
        a.cmpi(R_PRIV, 0)
        a.br_cc(CC_E, "jcb_end_interp")
        a.addi(J_E0, 63, R_IRQ_CNT)
        a.addi(J_E1, 63, 63)
        a.addi(J_E2, 63, JIT_IRQ_CNT_WFI)
        a.movl(J_E3, 0x103)
        a.call("jit_sched_alu_imm")
        a.br("jcb_next")
    else:
        a.br("jcb_end_interp")

    a.label("j32_sys_csr")
    a.cmpi(J_OP, 4)                   # funct3 == 4 is illegal!
    a.br_cc(CC_E, "jcb_end_interp")
    a.shri(J_IMM, J_INSN, 20)         # unsigned 12-bit CSR address (0..0xFFF)
    # Privilege check: R_PRIV < ((csr >> 8) & 3) -> trap via interpreter!
    a.shri(R_TMP, J_IMM, 8)
    a.andi(R_TMP, R_TMP, 3)
    a.cmp(R_PRIV, R_TMP)
    a.br_cc(CC_B, "jcb_end_interp")
    # Read-only CSR write check: if ((op&3)==1 || rs1!=0) && ((csr>>10)&3)==3 -> trap via interpreter!
    a.andi(R_TMP, J_OP, 3)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "j32_csr_chk_ro")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_E, "j32_csr_dispatch")
    a.label("j32_csr_chk_ro")
    a.shri(R_TMP, J_IMM, 10)
    a.cmpi(R_TMP, 3)
    a.br_cc(CC_E, "jcb_end_interp")

    a.label("j32_csr_dispatch")
    # 1. Non-side-effecting CMS-RAM CSRs (stay inside superblock on both read & write!):
    for csr_num, cms_off in (
        (0x140, s2.OFF_SSCRATCH),
        (0x141, s2.OFF_SEPC),
        (0x142, s2.OFF_SCAUSE),
        (0x143, s2.OFF_STVAL),
        (0x105, s2.OFF_STVEC),
    ):
        nxt = a.uid("jcsr_c")
        a.cmpl(J_IMM, csr_num)
        a.br_cc(CC_NE, nxt)
        a.movl(J_E4, cms_off)
        a.call("jcg_csr_cms_ram")
        a.br("jcb_next")
        a.label(nxt)

    # 2. sstatus (0x100): inline read stays in superblock; inline write rechecks SUM/MXR & IRQs!
    a.cmpl(J_IMM, 0x100)
    a.br_cc(CC_NE, "j32_csr_not_sstatus")
    a.call("jcg_csr_sstatus")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jcb_next")
    a.call("jit_fp_flush_and_drain")
    a.call("jit_inc_insns")
    a.addi(J_E0, 63, 2)
    a.call("jit_sched_flush")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.add(J_E2, J_PC, J_ILEN)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_sstatus_recheck")
    a.call("jit_emit_br_time")
    a.br("jit_finish_block")

    # 3. sie (0x104): inline read stays in superblock; inline write rechecks IRQs!
    a.label("j32_csr_not_sstatus")
    a.cmpl(J_IMM, 0x104)
    a.br_cc(CC_NE, "j32_csr_not_sie")
    a.movl(J_E4, s2.OFF_SIE)
    a.call("jcg_csr_cms_ram")
    a.cmpi(J_E0, 0)
    a.br_cc(CC_E, "jcb_next")
    a.br("jcg_csr_term_recheck")

    # 4. sip (0x144): inline read stays in superblock; write falls back to interpreter (SSIP mask + IRQ)
    a.label("j32_csr_not_sie")
    a.cmpl(J_IMM, 0x144)
    a.br_cc(CC_NE, "j32_csr_not_sip")
    a.andi(R_TMP, J_OP, 3)
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_E, "jcb_end_interp")
    a.cmpi(J_RS1, 0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_E4, s2.OFF_SIP)
    a.call("jcg_csr_cms_ram")
    a.br("jcb_next")

    # 5. Read-only timers/counters: cycle(0xC00)/time(0xC01)/instret(0xC02) and *h(0xC80..0xC82)
    # When hw_tsc_time=True, 0xC01/0xC81 fall through to _emit_csr (which reads TM5800 HW TSC>>6).
    a.label("j32_csr_not_sip")
    for csr_lo in ((0xC00, 0xC02) if hw_tsc_time else (0xC01, 0xC00, 0xC02)):
        a.cmpl(J_IMM, csr_lo)
        a.br_cc(CC_E, "j32_csr_tlo")
    for csr_hi in ((0xC80, 0xC82) if hw_tsc_time else (0xC81, 0xC80, 0xC82)):
        a.cmpl(J_IMM, csr_hi)
        a.br_cc(CC_E, "j32_csr_thi")
    # satp (0x180), FP CSRs, rare CSRs -> interpreter (preserves TLB/JIT flush semantics!)
    a.br("jcb_end_interp")

    a.label("j32_csr_tlo")
    a.mov(J_E4, 63)
    a.call("jcg_csr_time")
    a.br("jcb_next")
    a.label("j32_csr_thi")
    a.addi(J_E4, 63, 1)
    a.call("jcg_csr_time")
    a.br("jcb_next")

    # --- Advance to next instruction in superblock ---
    a.label("jcb_next")
    a.add(J_PC, J_PC, J_ILEN)
    a.call("jit_inc_insns")
    a.br("jcb_loop")

    # =========================================================================
    # Block Endings (Non-Branch)
    # =========================================================================

    # Ended at untranslated instruction or 0xFFE straddle
    a.label("jcb_end_interp")
    a.cmpi(J_INSNS, 0)
    a.br_cc(CC_E, "jcb_bail_zero")    # 0 insns compiled -> don't allocate block!
    a.call("jit_fp_flush_and_drain")
    # movl R_PC, J_PC; { br jit_enter_interp | addi R_TIME_LO, R_TIME_LO, OFF_JIT_SEG_INSNS }
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_PC)
    a.movl(J_E3, 0x183)
    a.call("jit_sched_alu0_lit")
    a.mov(J_E0, 63)                   # no patch_ptr
    a.addi(J_E1, 63, SAFL_IS_BLOCK_EXIT)
    syms.emit_movl_sym(a, J_E2, "jit_enter_interp")
    a.movl(J_E3, 0x80000000)
    a.ld_state(R_TMP, OFF_JIT_SEG_INSNS)
    a.st_state(OFF_JIT_SEG_INSNS, 63, tmp=R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, _imm(0x103, R_TIME_LO, R_TIME_LO, 0))
    a.or_(J_W0, J_W0, R_TMP)
    a.movl(J_W1, (R_TIME_LO << 16) | (R_TIME_LO << 8) | 63)
    a.call("jit_sched_br_paired")
    a.br("jit_finish_block")

    # Ended cleanly at MAX_BLOCK_INSNS or page boundary -> chainable fallthrough!
    a.label("jcb_end_fallthrough")
    a.call("jit_fp_flush_and_drain")
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_PC)
    a.call("jcg_queue_chain_br_time")

    # =========================================================================
    # Finalize Block: Flush VLIW Body, Flush Unresolved Forward Fixups, Backpatch Prologue, Emit Stubs, Publish
    # =========================================================================
    a.label("jit_finish_block")
    if debug_vga:
        a.vga_mark(16, "D", vga_sel=vga_sel, attr=0x2F)
    # 0a. Flush all scheduled 64/128-bit VLIW bundles & populate stub/fwd br_addr + return_native_pc!
    a.mov(J_E0, 63)                   # drain_mode = 0 (exit branches already drained load_delay!)
    a.call("jit_sched_flush")

    # 0b. Convert any remaining unresolved forward branch fixups into STUB_CHAIN entries!
    a.ld_state(J_E4, OFF_JIT_FWD_CNT)
    a.movl(J_E5, JIT_FWD_FIXUP_BASE)
    a.label("jfb_fwd_flush")
    a.cmpi(J_E4, 0)
    a.br_cc(CC_E, "jfb_fwd_done")
    a.addi(R_TMP, J_E5, 8)
    a.ld32_cms(J_E2, R_TMP)           # target_guest_pc (0 if already resolved intra-block!)
    a.cmpi(J_E2, 0)
    a.br_cc(CC_E, "jfb_fwd_next")
    a.call("jcg_alloc_stub")          # J_S0 = new stub slot
    a.ld32_cms(R_TMP, J_E5)           # br_addr
    a.st32_cms(J_S0, R_TMP)           # +0: br_addr1
    a.addi(R_TMP, J_E5, 4)
    a.ld32_cms(R_TMP2, R_TMP)         # br_prefix
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix1
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_CHAIN)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_CHAIN
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E2)           # +20: arg0 = target_guest_pc
    a.label("jfb_fwd_next")
    a.addi(J_E5, J_E5, JIT_FWD_FIXUP_STRIDE)
    a.addi(J_E4, J_E4, -1)
    a.br("jfb_fwd_flush")
    a.label("jfb_fwd_done")

    # 1. Write bundle 0 + bundle 1 w1 at J_BLK_START (dual-issue ALU1+ALU0!):
    #    w0 (ALU1): addi R_IRQ_CNT, R_IRQ_CNT, -min(J_INSNS, 127)
    #    w1 (ALU0): commit | form=2 | cmpi R_IRQ_CNT, min(J_INSNS, 127)  (samples OLD R_IRQ_CNT!)
    #    Clamp to 127 (signed imm8 max!) so Tier-2 blocks (128..232 insns) NEVER wrap positive!
    #    bundle 1 w1 (+12): W1_BRU_NOP (bundle 1 w0 at +8 is written by STUB_IRQ below!)
    a.mov(R_TMP2, J_INSNS)
    a.cmpi(R_TMP2, 127)
    a.br_cc(CC_BE, "jfb_irq_imm_ok")
    a.addi(R_TMP2, 63, 127)
    a.label("jfb_irq_imm_ok")
    a.sub(R_TMP, 63, R_TMP2)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, (0x103 << 20) | (R_IRQ_CNT << 14) | (R_IRQ_CNT << 8))
    a.or_(J_W0, J_W0, R_TMP)
    a.andl(R_TMP, R_TMP2, 0xFF)
    a.movl(J_W1, W1_ALU0_COMMIT | (0x173 << 20) | (62 << 14) | (R_IRQ_CNT << 8))
    a.or_(J_W1, J_W1, R_TMP)
    a.st32_cms(J_BLK_START, J_W0, commit=True)
    a.addi(R_TMP, J_BLK_START, 4)
    a.st32_cms(R_TMP, J_W1, commit=True)
    # Bundle 1 w1 = W1_BRU_NOP (w0 = br.le stub0 is written by stub 0 below)
    a.addi(R_TMP, J_BLK_START, 12)
    a.movl(J_W1, W1_BRU_NOP)
    a.st32_cms(R_TMP, J_W1, commit=True)

    # 2. Walk stub queue and emit each cold stub, patching br_addr1 (and br_addr2 if != 0)!
    a.movl(J_S0, JIT_STUB_QUEUE_BASE)
    a.label("jfb_stub_loop")
    a.cmpi(J_STUB_CNT, 0)
    a.br_cc(CC_E, "jfb_stubs_done")
    # Optional br_addr1 (+0, prefix +4) -> current J_CUR (only w0; preserves any dual-issued ALU0 in w1!)
    a.ld32_cms(R_TMP, J_S0)           # br_addr1 (0 for byte HW-TLB load/store stubs)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jfb_no_br1")
    a.addi(R_TMP2, J_S0, 4)
    a.ld32_cms(J_E3, R_TMP2)          # br_prefix1
    a.shri(J_W0, J_CUR, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.st32_cms(R_TMP, J_W0, commit=True)
    a.label("jfb_no_br1")
    # Optional br_addr2 (+8, prefix +12); in HW-TLB mode when +8==0, +12 holds lsu_native_pc!
    a.addi(R_TMP2, J_S0, 8)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jfb_no_br2")
    a.addi(R_TMP2, J_S0, 12)
    a.ld32_cms(J_E3, R_TMP2)
    a.shri(J_W0, J_CUR, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.st32_cms(R_TMP, J_W0, commit=True)
    if enable_hw_tlb:
        a.br("jfb_after_br2")
    a.label("jfb_no_br2")
    if enable_hw_tlb:
        a.addi(R_TMP2, J_S0, 12)
        a.ld32_cms(J_E0, R_TMP2)      # lsu_native_pc (0 if not a HW-TLB stub)
        a.cmpi(J_E0, 0)
        a.br_cc(CC_E, "jfb_after_br2")
        a.mov(J_E1, J_CUR)            # stub_native_pc
        a.call("jit_fault_map_insert")
        a.label("jfb_after_br2")

    # Load kind (+16), arg0 (+20), arg1 (+24), arg2 (+28)
    a.push(J_S0)                      # preserve stub ptr across emit calls
    a.addi(R_TMP, J_S0, 16)
    a.ld32_cms(J_OP, R_TMP)           # kind
    a.addi(R_TMP, J_S0, 20)
    a.ld32_cms(J_E4, R_TMP)           # arg0
    a.addi(R_TMP, J_S0, 24)
    a.ld32_cms(J_E5, R_TMP)           # arg1
    a.addi(R_TMP, J_S0, 28)
    a.ld32_cms(J_S1, R_TMP)           # arg2

    # --- STUB_IRQ (1): movl R_T0, arg0; [movl R_T1, J_BLK_START if Tier-1]; call jit_check_irqs; br J_BLK_START ---
    a.cmpi(J_OP, STUB_IRQ)
    a.br_cc(CC_NE, "jfb_not_irq")
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.testi(J_E4, 1)
    a.br_cc(CC_E, "jfb_irq_call")
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_BLK_START)
    a.movl(J_E3, 0x183)               # Tier-1 entry address for in-place `br nat2` promotion!
    a.call("jit_emit_alu0_lit")
    a.label("jfb_irq_call")
    a.movl(J_E3, 0x82000000)          # call jit_check_irqs
    syms.emit_movl_sym(a, J_E2, "jit_check_irqs")
    a.call("jit_emit_br")
    a.movl(J_E3, 0x80000000)          # br J_BLK_START (re-enters block with R_IRQ_CNT=64!)
    a.mov(J_E2, J_BLK_START)
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_CHAIN (3): movl R_PC, arg0; movl R_T0, br_addr1; movl R_T1, br_prefix1; br jit_chain_dispatch ---
    a.label("jfb_not_irq")
    a.cmpi(J_OP, STUB_CHAIN)
    a.br_cc(CC_NE, "jfb_not_chain")
    # movl R_PC, target_guest_pc (J_E4)
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    # Reload stub ptr from [R_SP] to read br_addr1 (+0) and br_prefix1 (+4)
    a.ld32_cms(J_S0, R_SP)
    a.ld32_cms(J_E2, J_S0)            # br_addr1
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, 63)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.ld32_cms(J_S0, R_SP)
    a.addi(R_TMP, J_S0, 4)
    a.ld32_cms(J_E2, R_TMP)           # br_prefix1
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 63)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_chain_dispatch")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_LOAD (4): arg0=insn_pc, arg1=ret_pc, arg2=(va_reg<<16)|(rd<<8)|funct3 ---
    # Calls `jit_stub_load_wrap(R_M2=va, R_M3=width) -> R_M1` (preserves x28..x31 across mem_load/traps!)
    a.label("jfb_not_chain")
    a.cmpi(J_OP, STUB_LOAD)
    a.br_cc(CC_NE, "jfb_store_stub")
    # movl R_PC, insn_pc (precise sepc!)
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    # mov R_M2, va_reg
    a.addi(J_E0, 63, R_M2)
    a.shri(J_E1, J_S1, 16)
    a.andi(J_E1, J_E1, 63)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")
    # addi R_M3, 63, width (1 << (funct3 & 3))
    a.andi(R_TMP, J_S1, 3)
    a.addi(J_E2, 63, 1)
    a.sll(J_E2, J_E2, R_TMP)
    a.addi(J_E0, 63, R_M3)
    a.addi(J_E1, 63, 63)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    # call jit_stub_load_wrap
    a.movl(J_E3, 0x82000000)
    syms.emit_movl_sym(a, J_E2, "jit_stub_load_wrap")
    a.call("jit_emit_br")
    # Sign-extend R_M1 if funct3 == 0 (LB: 24) or funct3 == 1 (LH: 16)
    a.andi(R_TMP, J_S1, 7)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jfb_ld_s8")
    a.cmpi(R_TMP, 1)
    a.br_cc(CC_NE, "jfb_ld_wb")
    a.addi(J_E2, 63, 16)
    a.br("jfb_ld_sext")
    a.label("jfb_ld_s8")
    a.addi(J_E2, 63, 24)
    a.label("jfb_ld_sext")
    a.push(J_E2)
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M1)
    a.movl(J_E3, 0x093)               # shli (ALU1!)
    a.call("jit_emit_alu1_imm")
    a.pop(J_E2)
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M1)
    a.movl(J_E3, 0x08B)               # srai (ALU1!)
    a.call("jit_emit_alu1_imm")
    a.label("jfb_ld_wb")
    # Write R_M1 directly into pinned host_rd for rd = (J_S1 >> 8) & 31
    a.shri(J_RD, J_S1, 8)
    a.andi(J_RD, J_RD, 31)
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jfb_ld_ret")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, R_M1)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov host_rd, R_M1
    a.call("jit_emit_alu0_rr")
    a.label("jfb_ld_ret")
    a.testi(J_E5, 1)
    a.br_cc(CC_NE, "jfb_ld_ret_disp")
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)                 # return_native_pc
    a.call("jit_emit_br")
    a.br("jfb_stub_next")
    a.label("jfb_ld_ret_disp")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.andl(J_E2, J_E5, 0xFFFFFFFE)    # next_guest_pc
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_dispatch")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_STORE (5): arg0=insn_pc, arg1=ret_pc, arg2=(va_reg<<16)|(val_reg<<8)|width ---
    # Calls `jit_stub_store_wrap(R_M2=va, R_M3=width, R_M4=val)` (preserves x28..x31!)
    a.label("jfb_store_stub")
    a.cmpi(J_OP, STUB_STORE)
    a.br_cc(CC_NE, "jfb_ic_stub")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_M2)
    a.shri(J_E1, J_S1, 16)
    a.andi(J_E1, J_E1, 63)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")
    a.addi(J_E0, 63, R_M3)
    a.addi(J_E1, 63, 63)
    a.andi(J_E2, J_S1, 7)             # width (1, 2, or 4)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.addi(J_E0, 63, R_M4)
    a.shri(J_E1, J_S1, 8)
    a.andi(J_E1, J_E1, 63)            # val_reg
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")
    a.movl(J_E3, 0x82000000)
    syms.emit_movl_sym(a, J_E2, "jit_stub_store_wrap")
    a.call("jit_emit_br")
    a.testi(J_E5, 1)
    a.br_cc(CC_NE, "jfb_st_ret_disp")
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)                 # return_native_pc
    a.call("jit_emit_br")
    a.br("jfb_stub_next")
    a.label("jfb_st_ret_disp")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.andl(J_E2, J_E5, 0xFFFFFFFE)    # next_guest_pc
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_dispatch")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_IC (6): arg0=ic_cmp_addr, arg1=ic_br_addr -> movl R_T0, arg0; movl R_T1, arg1; br jit_ic_dispatch ---
    a.label("jfb_ic_stub")
    a.cmpi(J_OP, STUB_IC)
    a.br_cc(CC_NE, "jfb_interp_stub")
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)                 # ic_cmp_addr
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E5)                 # ic_br_addr
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_ic_dispatch")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_INTERP (7): arg0=insn_pc -> movl R_PC, arg0; br jit_enter_interp ---
    a.label("jfb_interp_stub")
    a.cmpi(J_OP, STUB_INTERP)
    a.br_cc(CC_NE, "jfb_rollback_stub")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)                 # insn_pc
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_enter_interp")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_ROLLBACK (11): arg0=spec_window_start_pc, arg1=(PC after the access)|1 ---
    # ROLLBK (CMIT=0); movl R_PC, arg0; movl R_T0, arg1; movl R_T1, J_BLK_START; br jit_spec_rollback
    # Exact stock Sony CMS 4.3.0#7 0x0a0820 encoding: w0=0x44000000 (ROLLBK), w1=0x54800003 (CMIT=0, Form-2)!
    # Atomically restores shadowed r0..r47 and discards all gated guest stores.
    a.label("jfb_rollback_stub")
    a.cmpi(J_OP, STUB_ROLLBACK)
    a.br_cc(CC_NE, "jfb_sstatus_stub")
    a.movl(J_W0, 0x44000000)
    a.movl(J_W1, 0x54800003)
    a.call("jit_emit_pair")
    for reg, src in ((R_PC, J_E4), (R_T0, J_E5), (R_T1, J_BLK_START)):
        a.addi(J_E0, 63, reg)
        a.addi(J_E1, 63, 63)
        a.mov(J_E2, src)
        a.movl(J_E3, 0x183)
        a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_spec_rollback" if enable_hw_tlb else "jit_enter_interp")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_SSTATUS (10): cold slow path for inline sstatus write (SUM/MXR cleared or SIE/SIP pending) ---
    # arg0 (J_E4) = next_pc | (1 if jit_csr_recheck_irq else 0 for jit_sstatus_recheck)
    a.label("jfb_sstatus_stub")
    a.cmpi(J_OP, STUB_SSTATUS)
    a.br_cc(CC_NE, "jfb_fma_stub")
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.andl(J_E2, J_E4, 0xFFFFFFFE)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    a.testi(J_E4, 1)
    a.br_cc(CC_NE, "jfb_sstatus_irq")
    syms.emit_movl_sym(a, J_E2, "jit_sstatus_recheck")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")
    a.label("jfb_sstatus_irq")
    syms.emit_movl_sym(a, J_E2, "jit_csr_recheck_irq")
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_FMA (8): cold exact FMA slow path (<0.1% edge cases: Inf/NaN/0/ovf/udf/cancel/tie) ---
    # arg0 (J_E4) = (op<<24)|(rd<<16)|(rs1<<8)|rs2, arg1 (J_E5) = return_native_pc, arg2 (J_S1) = rs3.
    # Restores FPCR=PC2, spills w[rs1]/w[rs2]/w[rs3] -> OFF_FMA_SCRATCH, calls jit_fp_fma_d,
    # copies w30 -> w[rd], drains fmovf latency, and branches back to return_native_pc!
    a.label("jfb_fma_stub")
    a.cmpi(J_OP, STUB_FMA)
    a.br_cc(CC_NE, "jfb_fp_br_stub")
    a.push(J_E4)                      # save arg0
    a.push(J_E5)                      # save return_native_pc
    a.push(J_S1)                      # save rs3
    # FPCR is already permanently 0x027F (zero-FLDCR fast path never alters FPCR!)
    # fe2d|4 w30, w[rs1]
    a.addi(J_E0, 63, 30)
    a.mov(J_E1, 63)
    a.shri(J_E2, J_E4, 8)
    a.andi(J_E2, J_E2, 31)
    a.movl(J_E3, 0x3BC)
    a.call("jit_emit_fpu")
    # fe2d|4 w31, w[rs2]
    a.addi(J_E0, 63, 31)
    a.mov(J_E1, 63)
    a.andi(J_E2, J_E4, 31)
    a.movl(J_E3, 0x3BC)
    a.call("jit_emit_fpu")
    # OFF_FMA_SCRATCH +0/+8/+16 in R_M0/R_M1/R_M2
    a.addi(J_E0, 63, R_M0)
    a.addi(J_E1, 63, R_STATE)
    a.movl(J_E2, s2.OFF_FMA_SCRATCH)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_M1)
    a.addi(J_E1, 63, R_M0)
    a.addi(J_E2, 63, 8)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.addi(J_E0, 63, R_M2)
    a.addi(J_E1, 63, R_M0)
    a.addi(J_E2, 63, 16)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    # fst64_cms [R_M0], w30; fst64_cms [R_M1], w31
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, 30)
    a.addi(J_E2, 63, R_M0)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x084)
    a.call("jit_emit_lsu")
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, 31)
    a.addi(J_E2, 63, R_M1)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x084)
    a.call("jit_emit_lsu")
    # fe2d|4 w30, w[rs3]
    a.pop(J_S1)                       # rs3
    a.addi(J_E0, 63, 30)
    a.mov(J_E1, 63)
    a.mov(J_E2, J_S1)
    a.movl(J_E3, 0x3BC)
    a.call("jit_emit_fpu")
    # addi R_T0, 63, op
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_E4, R_TMP)           # peek arg0
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, 63)
    a.shri(J_E2, J_E4, 24)
    a.andi(J_E2, J_E2, 3)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.call("jit_emit_2nops")
    a.call("jit_emit_nop")
    # fst64_cms [R_M2], w30
    a.addi(J_E0, 63, 12)
    a.addi(J_E1, 63, 30)
    a.addi(J_E2, 63, R_M2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x084)
    a.call("jit_emit_lsu")
    # call jit_fp_fma_d -> exact result in w30 (ext80), FPCR=0x027F!
    a.movl(J_E3, 0x82000000)
    syms.emit_movl_sym(a, J_E2, "jit_fp_fma_d")
    a.call("jit_emit_br")
    # fmovf w[rd], w30 + 2 NOPs + br return_native_pc (w[rd] ready in +2 at return site!)
    a.pop(J_E5)                       # return_native_pc
    a.pop(J_E4)                       # arg0
    a.shri(J_E0, J_E4, 16)
    a.andi(J_E0, J_E0, 31)            # rd
    a.addi(J_E1, 63, 30)
    a.addi(J_E2, 63, 30)
    a.movl(J_E3, 0x350)               # fmovf
    a.call("jit_emit_fpu")
    a.call("jit_emit_nop")            # dist 2 before br (+2 at return site -> total >= 4!)
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)                 # return_native_pc
    a.call("jit_emit_br")
    a.br("jfb_stub_next")

    # --- STUB_FP_BR (9): cold exit for fused `FLE.D/FLT.D + BNE/C.BNEZ` (taken branch!) ---
    # arg0 (J_E4) = target_pc, arg1 (J_E5) = (seg_insns << 8) | host_rd, arg2 (J_S1) = blk_dirty_mask
    a.label("jfb_fp_br_stub")
    # 1. addi host_rd, 63, (0 if bit6(arg1) else 1) (skip if host_rd >= 62, e.g. unroll exit!)
    a.andi(J_E0, J_E5, 63)
    a.cmpi(J_E0, 62)
    a.br_cc(CC_AE, "jfbfb_skip_rd")
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)
    a.testi(J_E5, 0x40)
    a.br_cc(CC_E, "jfbfb_val_ok")
    a.mov(J_E2, 63)
    a.label("jfbfb_val_ok")
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.label("jfbfb_skip_rd")
    # 2. orl R_FP_DIRTY, R_FP_DIRTY, blk_dirty_mask (if non-zero)
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jfbfb_nodirty")
    a.addi(J_E0, 63, R_FP_DIRTY)
    a.addi(J_E1, 63, R_FP_DIRTY)
    a.mov(J_E2, J_S1)
    a.movl(J_E3, 0x1BB)
    a.call("jit_emit_alu0_lit")
    a.label("jfbfb_nodirty")
    # 3. addi R_TIME_LO, R_TIME_LO, seg_insns
    a.shri(J_E2, J_E5, 8)
    a.andl(J_E2, J_E2, 0xFF)
    a.cmpi(J_E2, 0)
    a.br_cc(CC_E, "jfbfb_notime")
    a.addi(J_E0, 63, R_TIME_LO)
    a.addi(J_E1, 63, R_TIME_LO)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")
    a.label("jfbfb_notime")
    # 4. movl R_PC, target_pc; br jit_dispatch
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_dispatch")
    a.call("jit_emit_br")

    a.label("jfb_stub_next")
    a.pop(J_S0)
    a.addi(J_S0, J_S0, JIT_STUB_STRIDE)
    a.addi(J_STUB_CNT, J_STUB_CNT, -1)
    a.br("jfb_stub_loop")

    # 3. Pad J_CUR to 16-byte alignment (so next block's J_BLK_START is 16B aligned with
    #    ZERO writes before instruction #0 -> Rule 7 safe!) and publish [J_BLK_START, J_CUR)!
    a.label("jfb_stubs_done")
    a.testi(J_CUR, 15)
    a.br_cc(CC_E, "jfb_cur_aligned")
    a.call("jit_emit_nop")
    a.label("jfb_cur_aligned")
    a.st_state(OFF_JIT_CURSOR, J_CUR)
    a.ld_state(R_TMP, OFF_JIT_BLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_BLOCKS, R_TMP)
    a.mov(J_E0, J_BLK_START)
    a.mov(J_E1, J_CUR)
    a.call("jit_publish_range")
    if debug_vga:
        a.vga_mark(18, "E", vga_sel=vga_sel, attr=0x4F)

    # 4. Register block in direct-mapped TB table at hash(R_PC, eff_satp)
    _emit_eff_satp(a, R_M5, R_TMP)
    a.shri(R_TMP, R_PC, 1)
    a.shri(R_TMP2, R_PC, 14)
    a.xor(R_TMP, R_TMP, R_TMP2)
    a.shri(R_TMP2, R_M5, 18)
    a.xor(R_TMP, R_TMP, R_TMP2)
    a.andl(R_TMP, R_TMP, JIT_TB_MASK)
    a.shli(R_TMP, R_TMP, 4)
    a.addl(J_S0, R_TMP, JIT_TB_BASE)
    a.ori(R_TMP, R_PC, 1)             # tag_pc = R_PC | 1
    a.st32_cms(J_S0, R_TMP)
    a.addi(R_TMP2, J_S0, 4)
    a.st32_cms(R_TMP2, R_M5)          # tag_satp (canonical 0x80000000 for kernel, full R_SATP for user)
    a.addi(R_TMP2, J_S0, 8)
    a.st32_cms(R_TMP2, J_BLK_START)   # native_pc
    a.ld_state(R_TMP2, OFF_JIT_GEN)
    a.shri(R_TMP, R_SSTATUS, 17)
    a.andi(R_TMP, R_TMP, 6)
    a.or_(R_TMP, R_TMP, R_PRIV)
    _emit_tag_flags_fs(a, R_TMP, R_M5, J_E0)
    a.shli(R_TMP2, R_TMP2, 4)
    a.or_(R_TMP, R_TMP, R_TMP2)       # tag_flags = (gen << 4) | FS_DIRTY | priv | SUM | MXR
    a.addi(R_TMP2, J_S0, 12)
    a.st32_cms(R_TMP2, R_TMP)

    # Mark guest VA page in JIT_CODE_PAGE_BITMAP with top-3-bit region spread so
    # 0x00000000 (user), 0xC0000000 (kernel .text), and 0xE0000000 (vmalloc/ioremap)
    # map to disjoint regions of the 16 KiB bitmap (eliminates vmalloc false flushes!).
    # Hold word address in J_S0 because `a.sll()` uses R_TMP as internal 0x07B scratch!
    a.shri(J_S0, R_PC, 17)
    a.shri(R_TMP2, R_PC, 29)
    a.shli(R_TMP2, R_TMP2, 8)
    a.xor(J_S0, J_S0, R_TMP2)
    a.andl(J_S0, J_S0, 0xFFF)
    a.shli(J_S0, J_S0, 2)
    a.addl(J_S0, J_S0, JIT_CODE_PAGE_BITMAP)
    a.shri(R_TMP2, R_PC, 12)
    a.andi(R_TMP2, R_TMP2, 31)
    a.addi(J_E0, 63, 1)
    a.sll(J_E0, J_E0, R_TMP2)
    a.ld32_cms(R_TMP2, J_S0)
    a.or_(R_TMP2, R_TMP2, J_E0)
    a.st32_cms(J_S0, R_TMP2)

    # Restore live runtime R_FP_DIRTY (r61) & return J_E0 = J_BLK_START
    a.ld_state(R_FP_DIRTY, s2.OFF_JIT_FP_DIRTY)
    a.mov(J_E0, J_BLK_START)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # Bail out with J_E0 = 0 (untranslated first insn or page fault; ZERO bytes written to code cache!)
    a.label("jcb_bail_zero")
    a.ld_state(R_FP_DIRTY, s2.OFF_JIT_FP_DIRTY)
    a.mov(J_E0, 63)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()


def _emit_hw_tlb_runtime(
    a: RV32Asm,
    syms: _JitTargetTable,
    *,
    debug_vga: bool = False,
    vga_sel: int = 25,
) -> None:
    """Emit TM5800 Hardware Shadow-TLB runtime subroutines (`enable_hw_tlb=True`):
      - `jit_zero_fault_map`: 4-way pipelined clear of 4096-entry fault-PC -> stub map
      - `jit_fault_map_insert`: open-addressed insert `(J_E0=lsu_pc, J_E1=stub_pc)`
      - `hw_tlb_flush`: full 4-way x 64-set main TLB + 32-entry micro-TLB flush
      - `hw_tlb_init`: patches IRAM+0x080/+0x090 (`0x11010..0x11013`) & flushes HW TLB
      - `hw_tlb_miss_sv32`: IRAM+0x090 Sv32 walker & HW TLB refill (preserves ALL r0..r51!)
      - `hw_tlb_prot_sv32` / `hw_tlb_divert_to_stub`: IRAM+0x080 & MMIO/fault stub divert
    """

    # --- jit_zero_fault_map (leaf): zero all 65536 keys at JIT_FAULT_MAP_BASE (packed 4-wide!) ---
    # Clobbers ONLY R_M0..R_M4, R_TMP; preserves r1..r51 and J_LR!
    pa_zfm = _PackedAsm(a)
    pa_zfm.label("jit_zero_fault_map")
    pa_zfm.movl(R_M0, JIT_FAULT_MAP_BASE)
    pa_zfm.movl(R_M1, JIT_FAULT_MAP_BASE + 8)
    pa_zfm.movl(R_M2, JIT_FAULT_MAP_BASE + 16)
    pa_zfm.movl(R_M3, JIT_FAULT_MAP_BASE + 24)
    pa_zfm.movl(R_M4, JIT_FAULT_MAP_BASE + JIT_FAULT_MAP_BYTES)
    pa_zfm.label("jit_zfm_loop")
    pa_zfm.st32_cms(R_M0, 63, commit=True)
    pa_zfm.addi(R_M0, R_M0, 32)
    pa_zfm.st32_cms(R_M1, 63, commit=True)
    pa_zfm.addi(R_M1, R_M1, 32)
    pa_zfm.st32_cms(R_M2, 63, commit=True)
    pa_zfm.addi(R_M2, R_M2, 32)
    pa_zfm.st32_cms(R_M3, 63, commit=True)
    pa_zfm.addi(R_M3, R_M3, 32)
    pa_zfm.cmp(R_M0, R_M4)
    pa_zfm.br_cc(CC_B, "jit_zfm_loop")
    pa_zfm.st_state(OFF_JIT_FAULT_CNT, 63)
    pa_zfm.ret()
    pa_zfm.flush_all()

    # --- jit_fault_map_insert(J_E0 = lsu_pc, J_E1 = stub_pc) (leaf) ---
    # Clobbers J_E2, J_E3, R_TMP, R_TMP2; preserves J_S0, J_STUB_CNT, J_CUR, J_BLK_START!
    a.label("jit_fault_map_insert")
    a.shri(J_E2, J_E0, 3)
    a.shri(J_E3, J_E0, 16)
    a.xor(J_E2, J_E2, J_E3)
    a.andl(J_E2, J_E2, JIT_FAULT_MAP_MASK)
    a.label("jfmi_probe")
    a.shli(J_E3, J_E2, 3)
    a.addl(J_E3, J_E3, JIT_FAULT_MAP_BASE)
    a.ld32_cms(R_TMP, J_E3)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jfmi_insert_new")
    a.cmp(R_TMP, J_E0)
    a.br_cc(CC_E, "jfmi_overwrite")
    a.addi(J_E2, J_E2, 1)
    a.andl(J_E2, J_E2, JIT_FAULT_MAP_MASK)
    a.br("jfmi_probe")
    a.label("jfmi_insert_new")
    a.st32_cms(J_E3, J_E0, commit=True)
    a.addi(R_TMP2, J_E3, 4)
    a.st32_cms(R_TMP2, J_E1, commit=True)
    a.ld_state(R_TMP, OFF_JIT_FAULT_CNT)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_FAULT_CNT, R_TMP)
    a.ret()
    a.label("jfmi_overwrite")
    a.addi(R_TMP2, J_E3, 4)
    a.st32_cms(R_TMP2, J_E1, commit=True)
    a.ret()

    # =========================================================================
    # TM5800 Hardware Shadow-TLB Runtime (`CMIT=0` throughout!)
    # =========================================================================
    # Stock Sony CMS 4.3.0#7 emits 100% `CMIT=0` inside every hardware exception
    # handler (`0x175860..0x175898`, `0x116e20`, `0x1775a0`, `0x11b010`, `0x11ae70`,
    # `0x11b440`, `0x11a800`) and every IRAM/TLB management routine (`0x127cd0..0x127f58`).
    # `CMIT=1` inside an exception handler commits shadow registers and corrupts
    # the trapped molecule's retry/rollback state before `RFE`.
    trap_report = "hw_trap_report" in a._labels  # images with the VAIO's S4 power cycle
    prev_commit_default = a.commit_default
    a.commit_default = False
    try:
        def _hwt_vga_mark_c1(row: int, col: int, ch: str, attr: int = 0x2F) -> None:
            """CMIT=1 sr8-paced VGA text marker (safe only in CMIT=1 code like hw_tlb_init!)."""
            if not debug_vga:
                return
            w = a.uid("hwt_w")
            a.label(w)
            a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
            a.testi(R_TMP2, 8, commit=True)
            a.br_cc(CC_E, w, commit=True)
            a.movl(R_TMP, 0x000B8000 + (row * 80 + col) * 2, commit=True)
            a.movl(R_TMP2, (attr << 8) | (ord(ch) & 0xFF), commit=True)
            a.st16_vga(R_TMP, R_TMP2, vga_sel=vga_sel, commit=True)
            a.fence(commit=True)

        def _hwt_vga_hex32_c1(row: int, col: int, val_reg: int, r_val: int, r_vram: int, attr: int = 0x1F) -> None:
            """CMIT=1 sr8-paced 8-hex-digit printer (never overflows Radeon M6 PCI VGA FIFO!)."""
            if not debug_vga:
                return
            a.mov(r_val, val_reg, commit=True)
            a.movl(r_vram, 0x000B8000 + (row * 80 + col) * 2, commit=True)
            for nib in range(8):
                w = a.uid("hwh1_w")
                a.label(w)
                a.alu1(0x46000803 | (R_TMP2 << 14), commit=True)
                a.testi(R_TMP2, 8, commit=True)
                a.br_cc(CC_E, w, commit=True)
                sh = 28 - nib * 4
                if sh > 0:
                    a.shri(R_TMP, r_val, sh, commit=True)
                    a.andi(R_TMP, R_TMP, 0xF, commit=True)
                else:
                    a.andi(R_TMP, r_val, 0xF, commit=True)
                lbl_hi = a.uid("hwh1_hi")
                lbl_go = a.uid("hwh1_go")
                a.cmpi(R_TMP, 10, commit=True)
                a.br_cc(CC_AE, lbl_hi, commit=True)
                a.addi(R_TMP, R_TMP, ord("0"), commit=True)
                a.br(lbl_go, commit=True)
                a.label(lbl_hi)
                a.addi(R_TMP, R_TMP, ord("A") - 10, commit=True)
                a.label(lbl_go)
                a.orl(R_TMP, R_TMP, attr << 8, commit=True)
                a.st16_vga(r_vram, R_TMP, vga_sel=vga_sel, commit=True)
                a.fence(commit=True)
                if nib < 7:
                    a.addi(r_vram, r_vram, 2, commit=True)

        def _hwt_vga_mark(row: int, col: int, ch: str, attr: int = 0x4F) -> None:
            """CMIT=0-safe VGA text marker (clobbers R_TMP, R_TMP2 only; preserves R_M0..R_M5 & J_LR!).
            Note: NEVER poll sr8 (CSR 460:8 bit 3) inside CMIT=0 code — sr8 bit 3 stays 0 without CMIT=1!"""
            if not debug_vga:
                return
            a.movl(R_TMP, 0x000B8000 + (row * 80 + col) * 2)
            a.movl(R_TMP2, (attr << 8) | (ord(ch) & 0xFF))
            a.st16_vga(R_TMP, R_TMP2, vga_sel=vga_sel)
            a.fence()

        def _hwt_vga_hex32(row: int, col: int, val_reg: int, r_val: int, r_vram: int, attr: int = 0x1F) -> None:
            """CMIT=0-safe 8-hex-digit printer (clobbers r_val, r_vram, R_TMP, R_TMP2; preserves all others)."""
            if not debug_vga:
                return
            a.mov(r_val, val_reg)
            a.movl(r_vram, 0x000B8000 + (row * 80 + col) * 2)
            for nib in range(8):
                sh = 28 - nib * 4
                if sh > 0:
                    a.shri(R_TMP, r_val, sh)
                    a.andi(R_TMP, R_TMP, 0xF)
                else:
                    a.andi(R_TMP, r_val, 0xF)
                lbl_hi = a.uid("hwh_hi")
                lbl_go = a.uid("hwh_go")
                a.cmpi(R_TMP, 10)
                a.br_cc(CC_AE, lbl_hi)
                a.addi(R_TMP, R_TMP, ord("0"))
                a.br(lbl_go)
                a.label(lbl_hi)
                a.addi(R_TMP, R_TMP, ord("A") - 10)
                a.label(lbl_go)
                a.orl(R_TMP, R_TMP, attr << 8)
                a.st16_vga(r_vram, R_TMP, vga_sel=vga_sel)
                a.fence()
                if nib < 7:
                    a.addi(r_vram, r_vram, 2)

        # --- hw_tlb_flush (leaf, CMIT=0): exact Sony CMS 4.3.0#7 `0x127d00..0x127dc8` ---
        # Main TLB bulk invalidate: bit 0 = 1 (`0x00001..0x7C001`, stride `0x4000`, 32 writes x 4 ways 3..0)
        # Micro-TLB invalidate: `local6[0x50] = 0`, then 32 entries (`0x00000..0x1F000` step `0x1000`).
        # Clobbers ONLY R_M0..R_M2, R_TMP; preserves ALL r0..r51, R_M3..R_M5, and J_LR!
        a.label("hw_tlb_flush")
        a.ld_state(R_M0, OFF_JIT_HW_TLB_FLUSHES)
        a.addi(R_M0, R_M0, 1)
        a.st_state(OFF_JIT_HW_TLB_FLUSHES, R_M0)
        a.st_state(OFF_JIT_SUM_CNT, 63)
        emit_hwtlb_flush(a, R_M0, R_M1, R_M2, r_idx1=R_TMP, label_prefix="hwtf", utlb=True)
        a.ret()

        # --- hw_tlb_flush_va(R_M1 = va_page) (leaf, CMIT=0): 16-bundle single-VA HW-TLB + uTLB flush ---
        # Uses exact stock bit-0=1 bulk-invalidate mode on the 4-set group containing `va_page`
        # across ways 3..0 (4 writes instead of 128!) + matching uTLB slot. Clobbers R_M0..R_M2!
        a.label("hw_tlb_flush_va")
        a.andl(R_M2, R_M1, 0x0001F000)        # uTLB slot index
        a.andl(R_M1, R_M1, 0x0007C000)
        a.ori(R_M1, R_M1, 1)                  # exact stock bit-0=1 bulk-invalidate for this 16 KiB group
        a.addi(R_M0, 63, 3)
        a.label("hwtfv_way")
        a.st_local6(0x20, R_M0)
        a.st_local6(0x10, R_M1)
        a.st_local6(0x18, 63)
        a.addi(R_M0, R_M0, -1)
        a.cmpi(R_M0, 0)
        a.br_cc(CC_GE, "hwtfv_way")
        a.st_local6(0x50, 63)
        a.st_local6(0x48, R_M2)
        a.st_local6(0x40, 63)
        a.ret()

        # --- hw_tlb_init (non-leaf, CMIT=0): patch ALL 4 IRAM MMU vectors + set local6[0x02]=0x09 ---
        # Patches IRAM+0x080 (prot), +0x090 (read miss), +0x0A0 (write miss/W=0), +0x0B0 (uTLB/SMC miss).
        # Uses RMW on local6[0x59] in strictly 3 consecutive CMIT=0 bundles per slot (never touches s49!).
        # Sets local6[0x02] = 0x09 (CPL=3 bit 3 | CR0.WP=1 bit 0, AC=0) so W=0 on HW_TLB_PTE_RO is enforced!
        # Saves %link in R_M4 (bundle 1 after independent bundle 0 -> satisfies Rule 8 CALL->MFLR >= 1).
        # --- hw_patch_iram_slot(R_M0=w0, R_M1=w1, R_M3=slot, R_TMP=0xBC, R_M5=0xFC) (leaf, CMIT=1) ---
        # 64-byte aligned, strictly inside ONE single 64-byte L1 I-cache line (48 bytes between
        # unlock and relock) so NO I-cache miss can ever occur while local6[0x59] bit 6 == 0!
        # Exact stock Sony CMS 4.3.0#7 `0x11b720..0x11b758` order & timing (4 cycles unlock->commit).
        a.commit_default = True
        while (a.here() & 63) != 0 or (a.here() & 0xFFF) < 0x100:
            a.nop()
        a.label("hw_patch_iram_slot")
        a.st_local6(0x59, R_TMP)              # +0:  unlock IRAM write gate (bit 6 = 0, CMIT=1!)
        a.wrcsr_iram_lo(R_M0)                 # +8:  4e0:60 = w0
        a.wrcsr_iram_hi(R_M1)                 # +16: 4e0:61 = w1
        a.nop()                               # +24: 4-cycle spacing matching stock 0x11b720..0x11b748
        a.wrcsr_iram_commit(R_M3)             # +32: 4e0:51 = slot (commit w0/w1 -> IRAM!)
        a.st_local6(0x59, R_M5)               # +40: relock IRAM write gate (exact stock 0x11b758!)
        a.fence()                             # +48
        a.ret()                               # +56

        a.label("hw_tlb_init")
        a.ld_local6(R_M5, 0x59)               # bundle 0: read current local6[0x59] (hides CALL->MFLR!)
        a.mflr(R_M4)                          # bundle 1: save %link in R_M4 (preserved by hw_tlb_flush)
        a.st_state(OFF_JIT_VEC1_FLAG, 63)     # clear vec1 entry flag in CMS RAM (zero collision with stock 0x11b0a0!)
        a.alu1(0x46803BFF, commit=True)       # WRCSR csr(0x460,59), r63 (stock 0x0b5b20: CMS mode for IRAM+0x1C00/1B40!)
        # Quirk 3.3 (proven VAIO probe 3 & 68040 16/16 boot fix): while local6[0x59] bit 6 == 0,
        # TM5800 fetches instructions directly from DRAM bypassing the 512 KiB L2. Read 8 MiB of
        # CMS RAM (0x00600000..0x00E00000, 64B stride, 4x unrolled) to force `hw_patch_iram_slot`
        # out of the L2 into DRAM before the very first IRAM unlock!
        a.fence()
        pa_l2 = _PackedAsm(a)
        pa_l2.movl(R_M0, 0x00600000)
        pa_l2.movl(R_M1, 0x00600040)
        pa_l2.movl(R_M2, 0x00600080)
        pa_l2.movl(R_M3, 0x006000C0)
        pa_l2.movl(J_E0, 0x00E00000)
        pa_l2.movl(J_E1, 256)
        pa_l2.label("hwti_l2_sweep")
        pa_l2.ld32_cms(R_T0, R_M0)
        pa_l2.add(R_M0, R_M0, J_E1)
        pa_l2.ld32_cms(R_T1, R_M1)
        pa_l2.add(R_M1, R_M1, J_E1)
        pa_l2.ld32_cms(R_T2, R_M2)
        pa_l2.add(R_M2, R_M2, J_E1)
        pa_l2.ld32_cms(R_TMP, R_M3)
        pa_l2.add(R_M3, R_M3, J_E1)
        pa_l2.cmp(R_M0, J_E0)
        pa_l2.br_cc(CC_B, "hwti_l2_sweep")
        pa_l2.flush_all()
        a.fence()
        _hwt_vga_hex32_c1(23, 0, R_M5, R_M0, R_M1, attr=0x1F)
        a.andl(R_TMP, R_M5, 0xFFFFFFBF)       # unlocked local6[0x59] = orig & ~0x40 (exact stock 0x11b788!)

        def _emit_patch_iram_slot(w0_reg: int, w1_reg: int, slot: int) -> None:
            if w0_reg != R_M0:
                a.mov(R_M0, w0_reg)
            if w1_reg != R_M1:
                a.mov(R_M1, w1_reg)
            a.movl(R_M3, slot)
            a.call("hw_patch_iram_slot")

        # Patch ALL fast MMU vectors (+0x080..+0x0B8) FIRST while stock IRAM+0x010 (BR 0x11b0a0)
        # remains 100% intact! Always patch slot+1 (BR) BEFORE slot+0 so no half-patched window exists.
        # IRAM+0x088 (0x11011): BR hw_tlb_prot_sv32
        syms.emit_movl_sym(a, R_M0, "hw_tlb_prot_sv32")
        a.shri(R_M0, R_M0, 3)
        a.andl(R_M0, R_M0, 0x7FFFFF)
        a.orl(R_M0, R_M0, 0x80000000)
        a.movl(R_M1, 0x74800003)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_TLB_PROT + 1)

        # IRAM+0x098 (0x11013): BR hw_tlb_miss_sv32 (read TLB miss)
        syms.emit_movl_sym(a, R_M0, "hw_tlb_miss_sv32")
        a.shri(R_M0, R_M0, 3)
        a.andl(R_M0, R_M0, 0x7FFFFF)
        a.orl(R_M0, R_M0, 0x80000000)
        a.movl(R_M1, 0x74800003)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_TLB_MISS + 1)

        # IRAM+0x0A8 (0x11015): BR hw_tlb_wmiss_sv32 (write TLB miss vs W=0 fault dispatch)
        syms.emit_movl_sym(a, R_M0, "hw_tlb_wmiss_sv32")
        a.shri(R_M0, R_M0, 3)
        a.andl(R_M0, R_M0, 0x7FFFFF)
        a.orl(R_M0, R_M0, 0x80000000)
        a.movl(R_M1, 0x74800003)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_TLB_WMISS + 1)

        # IRAM+0x0B8 (0x11017): BR hw_utlb_miss (32-entry micro-TLB / SMC store refill!)
        syms.emit_movl_sym(a, R_M0, "hw_utlb_miss")
        a.shri(R_M0, R_M0, 3)
        a.andl(R_M0, R_M0, 0x7FFFFF)
        a.orl(R_M0, R_M0, 0x80000000)
        a.movl(R_M1, 0x74800003)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_UTLB_MISS + 1)

        # Shared bundle 0 for IRAM+0x080, +0x090, +0x0B0:
        #   { RDCSR R_M0, 460:1 | LD R_M1, local6[0x08] } (exact twin of stock 0x175870!)
        a.movl(R_M0, 0x46000103 | (R_M0 << 14))
        a.movl(R_M1, 0x24300608 | (R_M1 << 14))
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_TLB_PROT)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_TLB_MISS)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_UTLB_MISS)

        # IRAM+0x0A0 (0x11014): { RDCSR R_M0, 460:1 | LD R_M2, local6[0x22] } -> hw_tlb_wmiss_sv32
        a.movl(R_M0, 0x46000103 | (R_M0 << 14))
        a.movl(R_M1, 0x24300622 | (R_M2 << 14))
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_TLB_WMISS)

        # IRAM+0x0C0 (0x11018) & IRAM+0x0D0 (0x1101A): TM5800 Software-Assisted PCI Bus-Master DMA!
        # Route BOTH slots to stock Sony CMS 4.3.0#7 `0x11b0a0` (exact stock IRAM+0x010 encoding
        # `0x80023614 0x74800003`), which saves & restores ALL 10 registers r48..r57 (x28..x31 +
        # R_M0..R_M5) plus CSRs in local5[0xBD..0xCB], dispatches cause 14 -> 0x11acb0 -> resident
        # IRAM+0x1C00 -> IRAM+0x1B40 -> IRAM+0xEE0 to serve the PCI DMA transaction, and returns
        # cleanly via 0x11b1a0..0x11b230 (BRU_IND_00) with ZERO clobbered Stage-2/JIT registers!
        # With the trap report they go through hw_tlb_vec1_dispatch, which checks for live LDP slots first.
        if trap_report:
            for slot in (IRAM_SLOT_VEC12, IRAM_SLOT_VEC13):
                syms.emit_movl_sym(a, R_M0, "hw_tlb_vec1_dispatch")
                a.shri(R_M0, R_M0, 3)
                a.andl(R_M0, R_M0, 0x7FFFFF)
                a.orl(R_M0, R_M0, 0x80000000)
                a.movl(R_M1, 0x74800003)
                _emit_patch_iram_slot(R_M0, R_M1, slot + 1)
                a.movl(R_M0, 0x14800003)
                a.movl(R_M1, IRAM_DUMMY_W1)
                _emit_patch_iram_slot(R_M0, R_M1, slot)
        else:
            a.movl(R_M0, 0x80023614)
            a.movl(R_M1, 0x74800003)
            _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_VEC12)
            _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_VEC13)
            a.movl(R_M0, 0x14800003)
            a.movl(R_M1, 0x54800003)
            _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_VEC12 + 1)
            _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_VEC13 + 1)

        # IRAM+0x010..0x018 (0x11002..0x11003): Unified CMIT=1 exception vector (`vec1`), patched LAST!
        # Patch 0x11003 (BR hw_tlb_vec1_dispatch) FIRST while 0x11002 is still stock `BR 0x11b0a0`,
        # then atomically flip 0x11002 to a dummy LD.local (ZERO half-patched window!).
        syms.emit_movl_sym(a, R_M0, "hw_tlb_vec1_dispatch")
        a.shri(R_M0, R_M0, 3)
        a.andl(R_M0, R_M0, 0x7FFFFF)
        a.orl(R_M0, R_M0, 0x80000000)
        a.movl(R_M1, 0x74800003)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_UNIFIED + 1)

        # First molecule = stock 0x11b0a0's dummy `LD.local r62, [local5+0xA5]`: the first LSU atom of a
        # vec1 entry is lost when a DMA trap (cause 14) interrupts an MMIO load, so it must never be a save!
        a.movl(R_M0, 0x14800003)
        a.movl(R_M1, IRAM_DUMMY_W1)
        _emit_patch_iram_slot(R_M0, R_M1, IRAM_SLOT_UNIFIED)

        # Enforce hardware W=0 and U=0 protection via RMW on local6[0x02]:
        # Save S-mode value (CPL=0, CR0.WP=1, AC=0) in OFF_JIT_L6_02_S; U-mode sets bit 3 (CPL=3).
        # This lets TM5800 hardware enforce U-mode isolation against U=0 (0x5B/0x19) kernel PTEs
        # with ZERO HW-TLB flushes across U<->S ecall/sret transitions!
        a.ld_local6(R_M0, 0x02)
        _hwt_vga_hex32_c1(23, 9, R_M0, R_M1, R_M2, attr=0x1E)
        a.ori(R_M0, R_M0, 0x01)               # CR0.WP = 1 (enforce W=0 even at CPL=0!)
        a.andl(R_M0, R_M0, 0xFFFFFFF3)        # clear bit 3 (CPL=0) and bit 2 (AC=0)
        a.st_state(OFF_JIT_L6_02_S, R_M0)
        a.st_state(OFF_JIT_SUM_CNT, 63)
        a.cmpi(R_PRIV, 0)
        a.br_cc(CC_NE, "hwti_cpl_wr")
        a.ori(R_M0, R_M0, 0x08)               # U-mode: CPL=3
        a.label("hwti_cpl_wr")
        a.st_local6(0x02, R_M0)
        a.nop()                               # stock CMS 0x093b48..0x093b58: 3 NOPs after ST local6[0x02]
        a.nop()
        a.nop()

        a.wrs49(0)                            # stock CMS 0x11ad50: s49 = 0 during normal execution!
        a.fence()
        a.call("hw_tlb_flush")
        _hwt_vga_mark_c1(23, 18, "I", attr=0x2F)

        a.mtlr(R_M4)
        a.ret()

        # --- hw_tlb_set_priv (leaf, CMIT=1): sync hardware CPL (local6[0x02] bit 3) with R_PRIV ---
        # Clobbers ONLY R_M0; preserves ALL r0..r51, R_M1..R_M5, J_LR!
        a.label("hw_tlb_set_priv")
        a.ld_state(R_M0, OFF_JIT_L6_02_S)
        a.cmpi(R_PRIV, 0)
        a.br_cc(CC_NE, "hwtsp_wr")
        a.ori(R_M0, R_M0, 0x08)               # R_PRIV==0 (U-mode) -> CPL=3, WP=1
        a.label("hwtsp_wr")
        a.st_local6(0x02, R_M0)
        a.nop()
        a.nop()
        a.nop()
        a.ret()

        a.commit_default = False

        # =====================================================================
        # hw_tlb_vec1_dispatch: Unified CMIT=1 IRAM+0x010 Exception Dispatcher (CMIT=0)
        # =====================================================================
        # Entry contract (from patched IRAM+0x010..0x018):
        #   ALL GPRs and CSR 460:1 flags untouched (the IRAM slot only runs a dummy LD.local)!
        # Dispatches HW-TLB causes (3, 4, 5, 6) to our fast Sv32 handlers (setting s49=2 and
        # OFF_JIT_VEC1_FLAG=1 so hw_tlb_epilogue returns via wrs49(0) + BRU_IND_00).
        # Transparently forwards ALL non-TLB causes (e.g., cause == 14 TM5800 PCI Bus-Master DMA,
        # cause == 8, cause == 16) straight to stock Sony CMS `0x11b0a0` with 100% preserved GPRs
        # and flags!
        a.label("hw_tlb_vec1_dispatch")
        a.st_local5(0xC1, R_M0)               # save r52 (never in the IRAM slot itself, see hw_tlb_init!)
        a.st_local5(0xC2, R_M2)               # save r54
        a.rdcsr_flags(R_M0)                   # save CSR 460:1 flags in r52
        a.ld_local6(R_M2, 0x22)               # load hardware exception cause
        a.cmpi(R_M2, 3)                       # read main-TLB miss (RV32Asm auto-waits load_delay=2!)
        a.br_cc(CC_E, "hw_tlb_v1_miss")
        a.cmpi(R_M2, 5)                       # write main-TLB miss
        a.br_cc(CC_E, "hw_tlb_v1_miss")
        a.cmpi(R_M2, 6)                       # 32-entry micro-TLB / SMC miss on store
        a.br_cc(CC_E, "hw_tlb_v1_utlb")
        a.cmpi(R_M2, 4)                       # W=0 or U=0 protection fault
        a.br_cc(CC_E, "hw_tlb_v1_prot")
        a.cmpi(R_M2, 2)                       # 4 KiB page-crossing access (Quirk 3.5 Probe 4 -> divert to stub!)
        a.br_cc(CC_E, "hw_tlb_v1_prot")
        a.cmpi(R_M2, 7)                       # alternate protection cause (if any)
        a.br_cc(CC_E, "hw_tlb_v1_prot")
        a.cmpi(R_M2, 11)                      # a store hit the bytes of an earlier LDP -> STUB_ROLLBACK
        a.br_cc(CC_E, "hw_tlb_v1_alias")
        a.cmpi(R_M2, 10)                      # a plain load read the bytes of a live LDP slot
        a.br_cc(CC_E, "hw_tlb_v1_alias")
        a.cmpi(R_M2, 1)                       # LDP across a 32-byte line (not executed) -> STUB_ROLLBACK
        a.br_cc(CC_E, "hw_tlb_v1_prot")
        # Only DMA (causes 14 and 16) and cause 8 belong to stock CMS. Any other cause ends in its x86 rollback, and its DMA
        # handler halts the processor if an LDP slot is live (IRAM+0x1B40, QUIRKS 3.8): report those (rv32_stage2_trap.py).
        if trap_report:
            a.cmpi(R_M2, 8)
            a.br_cc(CC_E, "hw_tlb_v1_stock")
            a.cmpi(R_M2, 14)
            a.br_cc(CC_E, "hw_tlb_v1_dma")
            a.cmpi(R_M2, 16)
            a.br_cc(CC_NE, "hw_tlb_v1_fatal")
            a.label("hw_tlb_v1_dma")
            a.ld_local6(R_M2, 0x8C)               # live LDP slots
            a.nop()
            a.nop()
            a.nop()
            a.cmpi(R_M2, 0)
            a.br_cc(CC_E, "hw_tlb_v1_stock")
            a.label("hw_tlb_v1_fatal")
            a.wrs49(2)
            a.addi(R_TMP2, 63, 1)
            a.st_state(OFF_JIT_VEC1_FLAG, R_TMP2)
            a.addi(R_M3, 63, 1)
            a.br("hw_trap_fatal")
            a.label("hw_tlb_v1_stock")
        # Non-TLB exception -> restore r54, CSR 460:1 flags, and r52, then BR 0x11b0a0!
        a.ld_local5(R_M2, 0xC2)
        a.wrcsr_flags(R_M0)
        a.ld_local5(R_M0, 0xC1)
        a.nop()                               # load_delay=2 for r52 before stock 0x11b0a0!
        a.nop()
        a.code.extend(struct.pack("<II", 0x80023614, 0x74800003))  # exact stock BR 0x11b0a0!

        a.label("hw_tlb_v1_miss")
        a.wrs49(2)                            # stock 0x11b0b0: enter vec1 mode (s49 = 2)
        a.ld_local6(R_M1, 0x08)               # load faulting VA into R_M1
        a.addi(R_TMP2, 63, 1)
        a.st_state(OFF_JIT_VEC1_FLAG, R_TMP2) # mark vec1 entry in CMS RAM -> return via wrs49(0) + BRU_IND_00!
        a.br("hw_tlb_miss_sv32")

        a.label("hw_tlb_v1_utlb")
        a.wrs49(2)
        a.ld_local6(R_M1, 0x08)
        a.addi(R_TMP2, 63, 1)
        a.st_state(OFF_JIT_VEC1_FLAG, R_TMP2)
        a.br("hw_utlb_miss")

        a.label("hw_tlb_v1_alias")
        a.addi(R_TMP2, 63, 1)
        a.st_state(OFF_JIT_ALIAS_TRAP, R_TMP2)  # CMS stores are not undone by ROLLBK
        a.label("hw_tlb_v1_prot")
        a.wrs49(2)
        a.ld_local6(R_M1, 0x08)
        a.addi(R_TMP2, 63, 1)
        a.st_state(OFF_JIT_VEC1_FLAG, R_TMP2)
        a.nop()                               # Rule 9: ensure st_cms_dist >= 3 into hw_tlb_prot_sv32!
        a.br("hw_tlb_prot_sv32")

        if trap_report:
            emit_trap_fatal(a, syms)

        # =====================================================================
        # hw_utlb_miss: TM5800 IRAM+0x0B0 Micro-TLB (SMC) Refill on Store (CMIT=0)
        # =====================================================================
        # Entry contract (from patched IRAM+0x0B0..0x0B8 or hw_tlb_vec1_dispatch):
        #   R_M0 (r52) = saved CSR 460:1 (flags)
        #   R_M1 (r53) = faulting guest VA (LD_LOC6[0x08] @ t=0, BR @ t=1 -> ready @ t=3!)
        # Uses ONLY R_M0..R_M2, R_TMP; preserves ALL r0..r51!
        # Matches stock Sony CMS 4.3.0#7 `0x11ae70..0x11aed0`.
        a.label("hw_utlb_miss")
        a.nop()                               # t=2: wait for R_M1 load latency
        a.nop()                               # t=3: R_M1 ready for LSU y-operand (lsu_delay=2!)
        a.translate_va_to_pa(R_M2, R_M1)      # op=0x008, d=R_M2, x=48, y=R_M1, k=1 (main TLB VA->PA)
        a.st_local6(0x48, R_M2)               # RV32Asm auto-inserts 2 NOPs for R_M2 load latency!
        a.st_local6(0x50, 63)                 # SMC watch mask = 0
        a.st_local6(0x40, 63)                 # commit uTLB entry
        a.br("hw_tlb_epilogue")               # return via BRU_IND_04 (fast) or wrs49(0)+BRU_IND_00 (vec1)!

        # =====================================================================
        # hw_tlb_wmiss_sv32: TM5800 IRAM+0x0A0 Write Miss vs W=0 Fault Dispatch (CMIT=0)
        # =====================================================================
        # Entry contract (from patched IRAM+0x0A0..0x0A8, twin of stock 0x175880 + 0x11b010):
        #   R_M0 (r52) = saved CSR 460:1 (flags)
        #   R_M2 (r54) = local6[0x22] cause (in-flight load @ t=0, ready @ t=3!)
        # If local6[0x22] == 4 (W=0 write-protection fault where hardware may not have latched
        # a victim way), divert cleanly to hw_tlb_prot_sv32 -> STUB_STORE; otherwise load VA
        # from local6[0x08] and fall through to hw_tlb_miss_sv32!
        a.label("hw_tlb_wmiss_sv32")
        a.ld_local6(R_M1, 0x08)               # t=2: load faulting guest VA into R_M1 (hides R_M2 load!)
        a.nop()                               # t=3: R_M2 ready!
        a.cmpi(R_M2, 4)
        a.br_cc(CC_E, "hw_tlb_prot_sv32")     # W=0 fault -> divert to STUB_STORE without touching local6[0x18]
        # Fall through to hw_tlb_miss_sv32 (R_M1 load latency already >= 2 cycles elapsed!)

        # =====================================================================
        # hw_tlb_miss_sv32: TM5800 IRAM+0x090/+0x0A0 Hardware TLB Miss Handler (CMIT=0)
        # =====================================================================
        # Entry contract (from patched IRAM+0x090..0x098, +0x0A0..+0x0A8, or hw_tlb_vec1_dispatch):
        #   R_M0 (r52) = saved CSR 460:1 (flags)
        #   R_M1 (r53) = faulting guest VA (in-flight load from local6[0x08] @ t=0; ready @ t>=3!)
        # Register invariant:
        #   Uses ONLY r52..r60 (R_M0..R_M5, J_LR, R_TMP, R_TMP2) and ZERO stack!
        #   Preserves 100% of r0..r51 (ALL 31 pinned RV32 GPRs + R_T0..R_T2 + VM state + R_SP)!
        a.label("hw_tlb_miss_sv32")
        a.rdcsr_epc(R_M2)                     # t=2: read CSR 4e0:56 (does NOT read R_M1!)
        a.shli(R_M3, R_M2, 8)                 # t=3: R_M1 load latency is now 100% drained!
        a.shri(R_M3, R_M3, 5)                 # R_M3 = fault_pc (byte addr in [0x00480000, 0x00800000))
        # Count HW TLB miss (diagnostic)
        a.ld_state(R_TMP2, OFF_JIT_HW_TLB_MISSES)
        a.addi(R_TMP2, R_TMP2, 1)
        a.st_state(OFF_JIT_HW_TLB_MISSES, R_TMP2)
        # Inspect w1 of faulting bundle at fault_pc+4: if 128-bit form=0 (bits[30:29]==00),
        # the LSU atom is in w3 at fault_pc+12! (op=0x40/0x100..0x138 load -> bit 22=0; 0x44/0x144 store -> bit 22=1)
        a.addi(R_TMP, R_M3, 4)
        a.ld32_cms(R_TMP2, R_TMP)
        a.andl(R_TMP, R_TMP2, 0x60000000)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "hwt_have_lsu_w")
        a.addi(R_TMP, R_M3, 12)
        a.ld32_cms(R_TMP2, R_TMP)
        a.label("hwt_have_lsu_w")
        a.andl(R_M3, R_TMP2, 0x00400000)      # R_M3 = 0 (LOAD) or 0x00400000 (STORE)

        # Walk Sv32 page table from R_SATP: root_pa = (R_SATP & 0x3FFFFF) << 12
        a.andl(R_M5, R_SATP, 0x003FFFFF)
        a.shli(R_M5, R_M5, 12)                # R_M5 = root_pa
        a.shri(R_TMP, R_M1, 22)               # vpn1
        a.shladd(J_LR, R_TMP, R_M5, 2)        # J_LR = pte1_pa
        a.addl(R_TMP, J_LR, (-RV_RAM_BASE) & MASK32)
        a.cmp(R_TMP, R_RAM_SIZE)
        a.br_cc(CC_AE, "hw_tlb_divert_to_stub")
        a.sub(R_TMP, J_LR, R_RAM_OFF)
        a.ld32_phys_ldr(R_M4, R_TMP)          # R_M4 = pte1 (LDR op=0x50 x=16, exact stock 0x117218!)
        # Check V==1 and !(R==0 && W==1)
        a.testi(R_M4, 1)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.andi(R_TMP, R_M4, 6)
        a.cmpi(R_TMP, 4)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        # Leaf (R|X != 0 -> superpage)?
        a.testi(R_M4, 10)
        a.br_cc(CC_NE, "hwt_superpage")

        # Non-leaf L1 -> L0 page table: PA[33:32] must be 0
        a.shri(R_TMP, R_M4, 30)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "hw_tlb_divert_to_stub")
        a.shri(R_M5, R_M4, 10)
        a.shli(R_M5, R_M5, 12)                # l0_base
        a.shri(R_TMP, R_M1, 12)
        a.andl(R_TMP, R_TMP, 0x3FF)           # vpn0
        a.shladd(J_LR, R_TMP, R_M5, 2)        # J_LR = pte0_pa
        a.addl(R_TMP, J_LR, (-RV_RAM_BASE) & MASK32)
        a.cmp(R_TMP, R_RAM_SIZE)
        a.br_cc(CC_AE, "hw_tlb_divert_to_stub")
        a.sub(R_TMP, J_LR, R_RAM_OFF)
        a.ld32_phys_ldr(R_M4, R_TMP)          # R_M4 = pte0 (LDR op=0x50 x=16, exact stock 0x117598!)
        # Must be valid leaf: V==1, !(R==0 && W==1), (R|X)!=0, PA[33:32]==0
        a.testi(R_M4, 1)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.andi(R_TMP, R_M4, 6)
        a.cmpi(R_TMP, 4)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.testi(R_M4, 10)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.shri(R_TMP, R_M4, 30)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "hw_tlb_divert_to_stub")
        a.shri(R_M5, R_M4, 10)
        a.shli(R_M5, R_M5, 12)                # R_M5 = pa_page
        a.br("hwt_check_perm")

        a.label("hwt_superpage")
        # 4 MiB superpage: PPN[0] (bits 19:10) and PA[33:32] (bits 31:30) must be 0
        a.andl(R_TMP, R_M4, 0xC00FFC00)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, "hw_tlb_divert_to_stub")
        a.shri(R_M5, R_M4, 20)
        a.shli(R_M5, R_M5, 22)
        a.andl(R_TMP, R_M1, 0x003FF000)
        a.or_(R_M5, R_M5, R_TMP)              # R_M5 = pa_page

        a.label("hwt_check_perm")
        # R_M4 = leaf PTE, R_M5 = pa_page, R_M3 = is_store
        # U-bit (16) check
        a.cmpi(R_PRIV, 0)
        a.br_cc(CC_NE, "hwt_priv_s")
        a.testi(R_M4, 16)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.br("hwt_check_rwx")
        a.label("hwt_priv_s")
        a.testi(R_M4, 16)
        a.br_cc(CC_E, "hwt_check_rwx")
        a.testl(R_SSTATUS, SSTATUS_SUM)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")

        a.label("hwt_check_rwx")
        # A-bit (64) required for all accesses
        a.testi(R_M4, 64)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.cmpi(R_M3, 0)
        a.br_cc(CC_NE, "hwt_is_store")
        # LOAD: require R (2), or (X (8) && MXR)
        a.testi(R_M4, 2)
        a.br_cc(CC_NE, "hwt_perm_ok")
        a.testi(R_M4, 8)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.testl(R_SSTATUS, SSTATUS_MXR)
        a.br_cc(CC_E, "hw_tlb_divert_to_stub")
        a.br("hwt_perm_ok")
        a.label("hwt_is_store")
        # STORE: require W (4) and D (128) -> (pte & 0x84) == 0x84
        a.andl(R_TMP, R_M4, 0x84)
        a.cmpl(R_TMP, 0x84)
        a.br_cc(CC_NE, "hw_tlb_divert_to_stub")

        a.label("hwt_perm_ok")
        # Only cache RAM [RV_RAM_BASE, RV_RAM_BASE + R_RAM_SIZE) in HW TLB; MMIO diverts to stub!
        a.addl(R_TMP, R_M5, (-RV_RAM_BASE) & MASK32)
        a.cmp(R_TMP, R_RAM_SIZE)
        a.br_cc(CC_AE, "hw_tlb_divert_to_stub")
        a.sub(R_M5, R_M5, R_RAM_OFF)          # R_M5 = guest_page_base (4 KiB aligned)
        # Install W=1 iff leaf PTE has BOTH W=1 and D=1; tag U (bit 2 = 0x04) from Sv32 PTE.U (bit 4 = 16)!
        #   Sv32 U=0 (kernel): 0x5B (RW) / 0x19 (RO) -> blocked in hardware when CPL=3 (U-mode)!
        #   Sv32 U=1 (user):   0x5F (RW) / 0x1D (RO) -> accessible in U-mode (and S-mode when SUM=1)!
        a.andl(R_TMP, R_M4, 0x84)
        a.cmpl(R_TMP, 0x84)
        a.br_cc(CC_E, "hwt_attr_rw")
        a.ori(R_M5, R_M5, HW_TLB_PTE_S_RO)
        a.br("hwt_tag_u")
        a.label("hwt_attr_rw")
        a.ori(R_M5, R_M5, HW_TLB_PTE_S_RW)
        a.label("hwt_tag_u")
        a.testi(R_M4, 16)                     # Sv32 PTE.U?
        a.br_cc(CC_E, "hwt_commit_pte")
        a.ori(R_M5, R_M5, 0x04)               # set HW TLB PTE.U bit (0x5B->0x5F, 0x19->0x1D)
        # If installed by S-mode (SUM=1), track VA so SUM 1->0 can flush ONLY this page!
        a.cmpi(R_PRIV, 0)
        a.br_cc(CC_E, "hwt_commit_pte")
        a.andl(R_TMP, R_M1, 0xFFFFF000)
        a.st_state(OFF_JIT_SUM_VA, R_TMP)
        a.ld_state(R_TMP2, OFF_JIT_SUM_CNT)
        a.addi(R_TMP2, R_TMP2, 1)
        a.st_state(OFF_JIT_SUM_CNT, R_TMP2)
        a.label("hwt_commit_pte")
        a.st_local6(0x18, R_M5)               # commit HW TLB entry for hardware-latched VA
        a.br("hw_tlb_epilogue")               # return via BRU_IND_04 (fast) or wrs49(0)+BRU_IND_00 (vec1)!

        # =====================================================================
        # hw_tlb_prot_sv32 (IRAM+0x080) & hw_tlb_divert_to_stub (CMIT=0)
        # =====================================================================
        # Redirects CSR 4e0:56 from faulting lsu_pc -> cold STUB_LOAD / STUB_STORE
        # with ALL r0..r51 intact (zero rollback!), then returns via hw_tlb_epilogue!
        a.label("hw_tlb_prot_sv32")
        a.rdcsr_epc(R_M2)                     # R_M2 = CSR 4e0:56 (t=2; never touches R_M1!)

        a.label("hw_tlb_divert_to_stub")
        a.ld_state(R_TMP2, OFF_JIT_HW_TLB_DIVERTS)
        a.addi(R_TMP2, R_TMP2, 1)
        a.st_state(OFF_JIT_HW_TLB_DIVERTS, R_TMP2)
        # fault_pc = (R_M2 << 8) >> 5
        a.shli(R_M3, R_M2, 8)
        a.shri(R_M3, R_M3, 5)
        # Probe open-addressed JIT_FAULT_MAP_BASE for fault_pc -> stub_pc (bounded + empty-slot guarded!)
        a.shri(R_M4, R_M3, 3)
        a.shri(R_M5, R_M3, 16)
        a.xor(R_M4, R_M4, R_M5)
        a.andl(R_M4, R_M4, JIT_FAULT_MAP_MASK)
        a.movl(R_TMP, JIT_FAULT_MAP_ENTRIES)
        a.label("hwtd_probe")
        a.shli(R_M5, R_M4, 3)
        a.addl(R_M5, R_M5, JIT_FAULT_MAP_BASE)
        a.ld32_cms(J_LR, R_M5)
        a.cmp(J_LR, R_M3)
        a.br_cc(CC_E, "hwtd_found")
        # Guard against empty slot or full-table wrap (unexpected trap PC -> never hang silently!)
        a.cmpi(J_LR, 0)
        a.br_cc(CC_E, "hwtd_unmapped")
        a.addi(R_TMP, R_TMP, -1)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, "hwtd_unmapped")
        a.addi(R_M4, R_M4, 1)
        a.andl(R_M4, R_M4, JIT_FAULT_MAP_MASK)
        a.br("hwtd_probe")
        a.label("hwtd_unmapped")
        if trap_report:
            a.br("hw_trap_fatal")
        # Record faulting PC into OFF_JIT_HW_TLB_DIVERTS (high bit set) and spin visibly
        a.orl(R_TMP2, R_M3, 0x80000000)
        a.st_state(OFF_JIT_HW_TLB_DIVERTS, R_TMP2)
        if debug_vga:
            a.nop(commit=True)                # terminal spin: switch to CMIT=1 so sr8-paced VGA never drops chars!
            a.fence(commit=True)
            _hwt_vga_mark_c1(23, 27, "X", attr=0x4F)
            _hwt_vga_hex32_c1(23, 30, R_M3, R_M4, R_M5, attr=0x4F)      # unmapped fault_pc
            _hwt_vga_hex32_c1(23, 39, R_M1, R_M4, R_M5, attr=0x4E)      # faulting VA
            _hwt_vga_hex32_c1(23, 48, R_M2, R_M4, R_M5, attr=0x4A)      # raw CSR 4e0:56
            _hwt_vga_hex32_c1(23, 57, R_PC, R_M4, R_M5, attr=0x1F)      # guest R_PC
            a.ld_local6(R_M1, 0x22, commit=True)
            a.ld_state(R_M2, OFF_JIT_HW_TLB_MISSES)
            a.ld_state(R_M3, OFF_JIT_HW_TLB_FLUSHES)
            a.nop(commit=True)
            a.nop(commit=True)
            _hwt_vga_hex32_c1(22, 0, R_M1, R_M4, R_M5, attr=0x4F)       # local6[0x22]
            _hwt_vga_hex32_c1(22, 9, R_M2, R_M4, R_M5, attr=0x2F)       # HW_TLB_MISSES
            _hwt_vga_hex32_c1(22, 18, R_M3, R_M4, R_M5, attr=0x3F)      # HW_TLB_FLUSHES
        a.label("hwtd_unmapped_spin")
        a.br("hwtd_unmapped_spin")
        a.label("hwtd_found")
        a.addi(R_M5, R_M5, 4)
        a.ld32_cms(R_M5, R_M5)                # R_M5 = stub_native_pc (in [0x00480000, 0x00800000))
        # Build diverted EPC keeping bit 31 = 0 (`0x7F000000 | ((stub_pc >> 3) & 0x7FFFFF)`)!
        # Per TM5800-REAL-SILICON-QUIRKS Section 3.5, setting bit 31 (`0xFF`) switches out of
        # vec1 mode into fast-vector mode where CMIT=0 traps route to unpatched IRAM+0x040/+0x050!
        a.shri(R_M5, R_M5, 3)
        a.andl(R_M5, R_M5, 0x7FFFFF)
        a.orl(R_M2, R_M5, 0x7F000000)
        a.wrcsr_epc(R_M2)                     # WRCSR1 4e0:56 + 3 NOPs (exact CMS 0x11a858 spacing!)

        # =====================================================================
        # hw_tlb_epilogue: Shared CMIT=0 Return (BRU_IND_04 fast vs BRU_IND_00 vec1!)
        # =====================================================================
        a.label("hw_tlb_epilogue")
        a.ld_state(R_TMP, OFF_JIT_VEC1_FLAG)
        a.cmpi(R_TMP, 0)                      # RV32Asm auto-waits load_delay=2 for R_TMP!
        a.br_cc(CC_NE, "hw_tlb_ret_vec1")
        a.wrcsr_flags(R_M0)                   # restore saved flags (CSR 460:1)
        a.nop()                               # stock CMS 0x11aec8: 1 NOP between WRCSR 460:1 and RFE
        a.rfe()                               # BRU_IND_04: return from fast IRAM+0x080..+0x0B0!

        a.label("hw_tlb_ret_vec1")
        a.st_state(OFF_JIT_VEC1_FLAG, 63)     # clear vec1 flag in CMS RAM
        a.wrs49(0)                            # stock CMS 0x11b1f0: restore s49 = 0 (6 cycles before BRU_IND_00!)
        a.nop()
        a.nop()
        a.wrcsr_flags(R_M0)                   # stock CMS 0x11b208: restore saved flags (CSR 460:1)
        a.nop()
        a.nop()
        a.rfe0()                              # stock CMS 0x11b220..0x11b230: BR -> 16B-aligned BRU_IND_00!
    finally:
        a.commit_default = prev_commit_default


# =============================================================================
# Public Modular API
# =============================================================================

def emit_rv32_jit(
    a: RV32Asm,
    *,
    i8042_fifo: bool = False,
    debug_vga: bool = False,
    vga_sel: int = 25,
    pci_passthru: bool = False,
    enable_hw_tlb: bool = False,
    hw_tsc_time: bool = False,
) -> _JitTargetTable:
    """Emit the complete native TM5800 VLIW RV32IMAC JIT compiler & runtime into `a`.

    Returns a `_JitTargetTable` whose `.patch_binary(buf, labels)` must be called
    after `a.finalize(dest_addr)` to resolve Stage-2 symbol literals.
    """
    syms = _JitTargetTable()
    pa = _PackedAsm(a)
    _emit_jit_runtime(
        pa,
        syms,
        i8042_fifo=i8042_fifo,
        debug_vga=debug_vga,
        vga_sel=vga_sel,
        pci_passthru=pci_passthru,
        enable_hw_tlb=enable_hw_tlb,
        hw_tsc_time=hw_tsc_time,
    )
    _emit_jit_molecule_helpers(pa)
    _emit_jit_vliw_scheduler(pa, enable_hw_tlb=enable_hw_tlb)
    _emit_jit_codegen_helpers(pa, syms, debug_vga=debug_vga, vga_sel=vga_sel, enable_hw_tlb=enable_hw_tlb)
    _emit_jit_compiler(
        pa,
        syms,
        debug_vga=debug_vga,
        vga_sel=vga_sel,
        enable_hw_tlb=enable_hw_tlb,
        hw_tsc_time=hw_tsc_time,
    )
    pa.flush_all()
    if enable_hw_tlb:
        _emit_hw_tlb_runtime(a, syms, debug_vga=debug_vga, vga_sel=vga_sel)
    return syms


def build_rv32_stage2_with_jit(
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
    enable_hw_tlb: bool = False,
) -> tuple[bytes, dict[str, int]]:
    """Assemble the complete Stage-2 RV32GC + Sv32 CMS binary with the native TM5800 JIT enabled."""
    return s2.build_rv32_stage2(
        dest_addr,
        vga_sel=vga_sel,
        emit_com1=emit_com1,
        vga_wait_sr8=vga_wait_sr8,
        vga_text_mirror=vga_text_mirror,
        debug_vga=debug_vga,
        wfi_fast_forward=wfi_fast_forward,
        i8042_fifo=i8042_fifo,
        hw_reboot=hw_reboot,
        enable_jit=True,
        enable_hw_tlb=enable_hw_tlb,
    )


if __name__ == "__main__":
    code, labels = build_rv32_stage2_with_jit()
    interp_code, _ = s2.build_rv32_stage2()
    jit_bytes = len(code) - len(interp_code)
    print(
        f"Stage-2 + JIT: {len(code)} B ({len(code)//8} bundles) "
        f"[interpreter={len(interp_code)} B, JIT delta=+{jit_bytes} B (+{jit_bytes//8} bundles)]"
    )
    print(f"  jit_dispatch       = 0x{labels['jit_dispatch']:08x}")
    print(f"  jit_compile_block  = 0x{labels['jit_compile_block']:08x}")
    print(f"  jit_publish_range  = 0x{labels['jit_publish_range']:08x}")
