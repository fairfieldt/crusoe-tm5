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
  5. MTLR hazard: MTLR is always followed by 3 NOPs + FENCE before RET/CALL_LINK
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
import rv32_stage2_cms as s2  # noqa: E402
from rv32_stage2_cms import (  # noqa: E402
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

JIT_TB_BASE = 0x00460000
JIT_TB_ENTRIES = 8192
JIT_TB_MASK = JIT_TB_ENTRIES - 1
JIT_TB_ENTRY_BYTES = 16
JIT_TB_BYTES = JIT_TB_ENTRIES * JIT_TB_ENTRY_BYTES  # 0x20000 (128 KiB)

JIT_CODE_BASE = 0x00480000
JIT_CODE_END = 0x00800000                           # 3.5 MiB code cache
JIT_CODE_WATERMARK = 0x007F0000                     # 64 KiB safety margin

# Max RV32 instructions per compiled basic block (strictly < 128 IRQ cadence & < 64 stub queue!)
JIT_MAX_BLOCK_INSNS = 48
JIT_IRQ_RELOAD = 128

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
OFF_JIT_FP_USED = 0x248        # 1 once any JIT block has compiled inline HW FP ops
OFF_JIT_FP_BLK_USED = 0x24C    # Compile-time: 1 if current block emitted inline FP ops
OFF_JIT_FP_BLK_DIRTY = 0x250   # Compile-time: bitmask of w0..w29 dirtied since last flush
OFF_JIT_FP_MAX_RDY = 0x254     # Compile-time: max J_CUR ready addr across w0..w31

# Compile-time FPU register scoreboard (32 x 4B = 128B: +0x280..+0x2FF)
JIT_FP_SCORE_BASE = STAGE2_STATE_BASE + 0x280

# Compile-time stub descriptor queue inside STAGE2_STATE_BASE (64 x 32 B = 2 KiB)
JIT_STUB_QUEUE_BASE = STAGE2_STATE_BASE + 0x400
JIT_STUB_STRIDE = 32
JIT_STUB_MAX = 64

# Stub kinds
STUB_IRQ = 1
STUB_CHAIN = 3
STUB_LOAD = 4
STUB_STORE = 5
STUB_IC = 6
STUB_INTERP = 7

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
        "jit_fp_store_w30_canon",
    )

    def __init__(self) -> None:
        self.patch_sites: list[tuple[int, str]] = []

    def emit_movl_sym(self, a: RV32Asm, dst_reg: int, sym: str) -> None:
        """Emit `movl dst_reg, <sym_addr>` (patched once `finalize()` resolves labels)."""
        off = a.here()
        a.movl(dst_reg, 0x00400000)  # placeholder literal at off+0 (w0)
        self.patch_sites.append((off, sym))

    def patch_binary(self, buf: bytearray, labels: dict[str, int]) -> None:
        for off, sym in self.patch_sites:
            if sym not in labels:
                raise KeyError(f"JIT target symbol not found in Stage-2 labels: {sym}")
            struct.pack_into("<I", buf, off, labels[sym] & MASK32)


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


def _emit_jit_runtime(
    a: RV32Asm,
    syms: _JitTargetTable,
    *,
    i8042_fifo: bool = False,
    debug_vga: bool = False,
    vga_sel: int = 25,
    pci_passthru: bool = False,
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
    # 3-way pointer-pipelined fld64_cms w0..w29 -> ZERO lsu_delay NOPs!
    ptrs = (R_M0, R_M1, R_M2)
    for k in range(3):
        a.addl(ptrs[k], R_STATE, s2.OFF_F_BASE + k * 8)
    for i in range(30):
        p = ptrs[i % 3]
        a.fld64_cms(i, p)
        if i + 3 < 30:
            a.addi(p, p, 24)
    a.mov(R_FP_DIRTY, 63)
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
    for i in range(30):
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

    # --- jit_flush (leaf, O(1)!): reset code cursor and bump 29-bit generation epoch ---
    # Because `tag_flags` embeds `(gen << 3)`, bumping `OFF_JIT_GEN` invalidates ALL
    # 8192 TB entries in O(1) (~12 bundles!) without scanning the 128 KiB TB table!
    # On 29-bit epoch wrap (every 536M flushes), falls back to `jit_zero_tb_table`.
    a.label("jit_flush")
    a.movl(R_M0, JIT_CODE_BASE)
    a.st_state(OFF_JIT_CURSOR, R_M0)
    a.ld_state(R_M0, OFF_JIT_FLUSHES)
    a.addi(R_M0, R_M0, 1)
    a.st_state(OFF_JIT_FLUSHES, R_M0)
    a.ld_state(R_M0, OFF_JIT_GEN)
    a.addi(R_M0, R_M0, 1)
    a.shli(R_TMP, R_M0, 4)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jit_flush_gen_wrap")
    a.st_state(OFF_JIT_GEN, R_M0)
    a.ret()
    a.label("jit_flush_gen_wrap")
    a.addi(R_M0, 63, 1)
    a.st_state(OFF_JIT_GEN, R_M0)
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
    a.st_state(OFF_JIT_SYNC_STATE, 63)
    a.addi(R_M0, 63, 1)
    a.st_state(OFF_JIT_GEN, R_M0)
    a.st_state(OFF_JIT_BLOCKS, 63)
    a.st_state(OFF_JIT_FLUSHES, 63)
    a.st_state(OFF_JIT_CHAIN_PATCHES, 63)
    a.st_state(OFF_JIT_LAST_TIME_LO, R_TIME_LO)
    a.mov(R_FP_DIRTY, 63)
    a.st_state(OFF_JIT_FP_USED, 63)
    a.addi(R_M0, 63, 1)
    a.st_state(s2.OFF_JIT_FP_SYNC, R_M0)
    a.movl(R_IRQ_CNT, JIT_IRQ_RELOAD)
    # Zero TB table once at boot (hardware CMS RAM may hold non-zero data across warm reset)
    a.call("jit_zero_tb_table")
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
    a.andl(J_E0, J_E0, 0xFFFFFFC0)
    a.addi(J_E1, J_E1, 63)
    a.andl(J_E1, J_E1, 0xFFFFFFC0)
    a.fence()
    a.label("jit_pub_loop")
    a.cmp(J_E0, J_E1)
    a.br_cc(CC_AE, "jit_pub_done")
    a.flushc(J_E0)
    a.addi(J_E2, J_E0, 32)
    a.flushc(J_E2)
    a.fence()
    a.mtlr(J_E0)  # RV32Asm.mtlr emits MTLR + 3 NOPs + FENCE!
    a.inval()     # Invalidates 64-byte L1 I-cache line at %link
    a.fence()
    a.addi(J_E0, J_E0, 64)
    a.br("jit_pub_loop")
    a.label("jit_pub_done")
    a.fence()
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jit_main_entry: entered from Stage-2 `main_loop` / `main_loop_after_irq` ---
    # SYNC_STATE: 0 = all 31 live; 1 = interp ran (reload x1..x31 + LAST_TIME_LO); 2 = stub trap (reload x28..x31)
    a.label("jit_main_entry")
    a.ld_state(R_M0, OFF_JIT_SYNC_STATE)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "jit_dispatch")
    a.st_state(OFF_JIT_SYNC_STATE, 63)
    a.cmpi(R_M0, 2)
    a.br_cc(CC_E, "jit_main_reload_a03")
    a.st_state(OFF_JIT_LAST_TIME_LO, R_TIME_LO)
    a.call("jit_sync_from_mem")
    # If JIT FP has been used and sstatus.FS == Dirty, reload w0..w29 from OFF_F_BASE
    a.ld_state(R_M0, OFF_JIT_FP_USED)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_E, "jit_dispatch")
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jit_dispatch")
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
    # Start OFF_JIT_GEN address calc early so lsu_delay=2 and load_delay=2 are 100% hidden!
    a.addl(R_M5, R_STATE, OFF_JIT_GEN)
    a.shri(R_T0, R_PC, 1)
    a.shri(R_T1, R_PC, 14)
    a.xor(R_T0, R_T0, R_T1)
    a.ld32_cms(R_M5, R_M5)            # 3 bundles after addl -> 0 lsu_delay NOPs!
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
    a.shli(R_TMP, R_SSTATUS, 1)
    a.and_(R_TMP, R_TMP, R_SSTATUS)
    a.shri(R_TMP, R_TMP, 11)
    a.andi(R_TMP, R_TMP, 8)           # bit 3 = 1 iff sstatus.FS == Dirty
    a.or_(R_T2, R_T2, R_TMP)
    a.shli(R_M5, R_M5, 4)
    a.or_(R_T2, R_T2, R_M5)           # expected tag_flags
    # Issue all 4 TB loads back-to-back -> ZERO lsu_delay and ZERO load_delay NOPs!
    a.ld32_cms(R_M0, R_T0)            # +0: tag_pc
    a.ld32_cms(R_M1, R_M1)            # +4: tag_satp
    a.ld32_cms(R_M4, R_M2)            # +8: native_pc
    a.ld32_cms(R_M3, R_M3)            # +12: tag_flags (3 after ld R_M0 -> R_M0 ready!)
    a.cmp(R_M0, R_T1)
    a.br_cc(CC_NE, "jit_dispatch_miss")
    a.cmp(R_M1, R_SATP)
    a.br_cc(CC_NE, "jit_dispatch_miss")
    a.cmp(R_M3, R_T2)
    a.br_cc(CC_NE, "jit_dispatch_miss")
    # TB HIT! Jump directly to native_pc in R_M4 (ALL 31 RV32 regs untouched)!
    a.mtlr(R_M4)
    a.ret()

    a.label("jit_dispatch_miss")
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
    a.shri(R_T0, R_PC, 1)
    a.shri(R_T1, R_PC, 14)
    a.xor(R_T0, R_T0, R_T1)
    a.andl(R_T0, R_T0, JIT_TB_MASK)
    a.shli(R_T0, R_T0, 4)
    a.addl(R_T0, R_T0, JIT_TB_BASE)
    a.ori(R_T1, R_PC, 1)
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.shri(R_T2, R_SSTATUS, 17)
    a.andi(R_T2, R_T2, 6)
    a.or_(R_T2, R_T2, R_PRIV)
    a.shli(R_TMP2, R_SSTATUS, 1)
    a.and_(R_TMP2, R_TMP2, R_SSTATUS)
    a.shri(R_TMP2, R_TMP2, 11)
    a.andi(R_TMP2, R_TMP2, 8)
    a.or_(R_T2, R_T2, R_TMP2)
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
    a.cmp(R_T3, R_SATP)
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
    a.shri(R_T0, R_PC, 1)
    a.shri(R_T1, R_PC, 14)
    a.xor(R_T0, R_T0, R_T1)
    a.andl(R_T0, R_T0, JIT_TB_MASK)
    a.shli(R_T0, R_T0, 4)
    a.addl(R_T0, R_T0, JIT_TB_BASE)
    a.ori(R_T1, R_PC, 1)
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.shri(R_T2, R_SSTATUS, 17)
    a.andi(R_T2, R_T2, 6)
    a.or_(R_T2, R_T2, R_PRIV)
    a.shli(R_TMP2, R_SSTATUS, 1)
    a.and_(R_TMP2, R_TMP2, R_SSTATUS)
    a.shri(R_TMP2, R_TMP2, 11)
    a.andi(R_TMP2, R_TMP2, 8)
    a.or_(R_T2, R_T2, R_TMP2)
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
    a.cmp(R_T3, R_SATP)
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
    a.pop(R_T1)                       # ic_br_addr
    a.pop(R_T0)                       # ic_cmp_addr
    a.ld_state(R_TMP, OFF_JIT_GEN)
    a.cmp(R_TMP, R_T2)
    a.br_cc(CC_NE, "jit_chain_jump")
    # 1. Patch [ic_cmp_addr] = R_PC (literal word of `cmpl R_PC, cached_pc`)
    a.st32_cms(R_T0, R_PC, commit=True)
    # 2. Patch [ic_br_addr] = br.e target_native_pc (preserves w1 `addi R_TIME_LO, N`!)
    a.shri(R_T4, J_E0, 3)
    a.andl(R_T4, R_T4, 0x7FFFFF)
    a.orl(R_T4, R_T4, (5 << 29) | (CC_E << 25))
    a.st32_cms(R_T1, R_T4, commit=True)
    # 3. Patch [ic_br_addr + 8] = `br jit_dispatch` (prevents polymorphic thrashing!)
    syms.emit_movl_sym(a, R_T5, "jit_dispatch")
    a.shri(R_T5, R_T5, 3)
    a.andl(R_T5, R_T5, 0x7FFFFF)
    a.orl(R_T5, R_T5, 0x80000000)
    a.addi(R_T6, R_T1, 8)
    a.st32_cms(R_T6, R_T5, commit=True)
    # 4. Increment chain patch counter & publish [ic_cmp_addr, ic_br_addr + 16)
    a.ld_state(R_TMP, OFF_JIT_CHAIN_PATCHES)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_CHAIN_PATCHES, R_TMP)
    a.push(J_E0)
    a.mov(J_E0, R_T0)
    a.addi(J_E1, R_T1, 16)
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

    # --- jit_check_irqs (leaf fast-path for STUB_IRQ; R_T0 = blk_start_guest_pc) ---
    # 99.9% of IRQ polls have no timer/UART/SIP pending -> returns directly to the
    # compiled block in ~18 bundles (avoiding check_irqs + jit_dispatch + MTLR!).
    # Whenever timer fired or UART_THRE/SIP is non-zero, falls through to full `check_irqs`.
    a.label("jit_check_irqs")
    if debug_vga:
        a.vga_mark(26, "I", vga_sel=vga_sel, attr=0x4F)
    a.movl(R_IRQ_CNT, JIT_IRQ_RELOAD)
    # Lazy 64-bit time carry check (runs once per 128 RV32 insns -> 0 hot-block bundles!)
    a.ld_state(R_M0, OFF_JIT_LAST_TIME_LO)
    a.cmp(R_TIME_LO, R_M0)
    a.br_cc(CC_AE, "jit_irq_no_wrap")
    a.addi(R_TIME_HI, R_TIME_HI, 1)
    a.label("jit_irq_no_wrap")
    a.st_state(OFF_JIT_LAST_TIME_LO, R_TIME_LO)
    if i8042_fifo:
        # Drain hardware PS/2 i8042 every 32nd jit_check_irqs (4096 RV32 insns ≈ 0.1-0.2ms
        # at JIT speeds) so keystrokes & pointing stick packets queue cleanly during draws
        # without adding measurable ISA port 0x64 I/O overhead.
        a.ld_state(R_M0, s2.OFF_PS2_POLL)
        a.addi(R_M0, R_M0, 1)
        a.andi(R_M0, R_M0, 31)
        a.st_state(s2.OFF_PS2_POLL, R_M0)
        a.cmpi(R_M0, 0)
        a.br_cc(CC_NE, "jit_irq_nops2")
        a.push_lr(J_LR)
        a.call("ps2_drain_hw")
        a.pop(J_LR)
        a.mtlr(J_LR)
        a.label("jit_irq_nops2")
    if pci_passthru:
        # Poll hardware PCI IRQ 9 (Slave 8259A IRR bit 1 @ port 0xA0) every 8th jit_check_irqs
        # (1024 RV32 insns ≈ 50 us), ONLY when PLIC IRQ 11 is enabled and not already claimed.
        a.ld_state(R_M0, s2.OFF_PCI_POLL)
        a.addi(R_M0, R_M0, 1)
        a.andi(R_M0, R_M0, 7)
        a.st_state(s2.OFF_PCI_POLL, R_M0)
        a.cmpi(R_M0, 0)
        a.br_cc(CC_NE, "jit_irq_nopci")
        a.ld_state(R_M0, s2.OFF_PLIC_CLM_S)
        a.cmpi(R_M0, 0)
        a.br_cc(CC_NE, "jit_irq_nopci")
        a.ld_state(R_M0, s2.OFF_PLIC_EN_S0)
        a.testl(R_M0, 1 << s2.PCI_IRQ)
        a.br_cc(CC_E, "jit_irq_nopci")
        a.mov(R_M5, R_T2)
        a.movl(R_T2, 0x00A0)
        a.in8_r0_r40(commit=True)
        a.mov(R_T2, R_M5)
        a.testi(0, 2)
        a.br_cc(CC_NE, "jit_irq_slow")
        a.label("jit_irq_nopci")
    a.cmp(R_TIME_HI, R_STCMP_HI)
    a.br_cc(CC_A, "jit_irq_slow")
    a.br_cc(CC_B, "jit_irq_chk_sip")
    a.cmp(R_TIME_LO, R_STCMP_LO)
    a.br_cc(CC_AE, "jit_irq_slow")
    a.label("jit_irq_chk_sip")
    a.addl(R_TMP, R_STATE, s2.OFF_UART_THRE)
    a.addl(R_TMP2, R_STATE, s2.OFF_SIP)
    a.nop()
    a.ld32_cms(R_M0, R_TMP)
    a.ld32_cms(R_M1, R_TMP2)
    a.or_(R_M0, R_M0, R_M1)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "jit_irq_slow")
    a.ret()
    a.label("jit_irq_slow")
    a.mov(R_PC, R_T0)
    a.call("jit_sync_to_mem")         # check_irqs clobbers R_T3/R_T4 (x22/x23)!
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
    # --- jit_emit_pair(J_W0, J_W1): store 8-byte bundle at [J_CUR], J_CUR += 8 ---
    a.label("jit_emit_pair")
    a.st32_cms(J_CUR, J_W0, commit=True)
    a.addi(R_TMP, J_CUR, 4)
    a.st32_cms(R_TMP, J_W1, commit=True)
    a.addi(J_CUR, J_CUR, 8)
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

    # --- jit_emit_br(J_E3=prefix, J_E2=target_addr) ---
    # w0 = prefix | ((target_addr >> 3) & 0x7FFFFF), w1 = W1_BRU_NOP
    a.label("jit_emit_br")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.movl(J_W1, W1_BRU_NOP)
    a.br("jit_emit_pair")

    # --- jit_emit_br_time(J_E3=prefix, J_E2=target_addr) ---
    # Form 3 dual-issue: { br/br_cc target | addi R_TIME_LO, R_TIME_LO, J_INSNS }!
    # Updates R_TIME_LO in ZERO extra bundles on both taken and fallthrough paths;
    # later STUB_CHAIN patching overwrites w0 only, preserving w1!
    a.label("jit_emit_br_time")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.andl(R_TMP, J_INSNS, 0xFF)
    a.movl(J_W1, 0xE0000000 | (0x103 << 20) | (R_TIME_LO << 14) | (R_TIME_LO << 8))
    a.or_(J_W1, J_W1, R_TMP)
    a.br("jit_emit_pair")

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
    # Hardware FBRCC (form=3, top3=6): w0 = (6<<29)|(cc<<25)|((target>>3)&0x7FFFFF), w1 = W1_BRU_NOP
    a.label("jit_emit_fbrcc")
    a.shri(J_W0, J_E2, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.andi(R_TMP, J_E3, 15)
    a.shli(R_TMP, R_TMP, 25)
    a.or_(J_W0, J_W0, R_TMP)
    a.orl(J_W0, J_W0, 6 << 29)
    a.movl(J_W1, W1_BRU_NOP)
    a.br("jit_emit_pair")

    # --- jit_fp_prepare_compile: initialize block FP scoreboard & sync w0..w29 on 1st inline FP op ---
    # Preserves J_INSN..J_IMM, J_OP, J_CUR..J_BLK_START, J_S0, J_S1, J_E4, J_E5!
    a.label("jit_fp_prepare_compile")
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jfpc_fast_ret")
    a.push_lr(J_LR)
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

    # --- jit_fp_wait_w(J_E0 = wreg 0..31): emit NOPs until J_CUR >= SCORE[wreg] ---
    # Preserves J_INSN..J_IMM, J_OP, J_CUR..J_S1, J_E4, J_E5; clobbers J_E0, J_W0, J_W1, R_TMP.
    a.label("jit_fp_wait_w")
    a.shli(R_TMP, J_E0, 2)
    a.addl(R_TMP, R_TMP, JIT_FP_SCORE_BASE)
    a.ld32_cms(J_E0, R_TMP)
    a.cmp(J_CUR, J_E0)
    a.br_cc(CC_AE, "jfww_fast_ret")
    a.push_lr(J_LR)
    a.label("jfww_loop")
    a.call("jit_emit_nop")
    a.cmp(J_CUR, J_E0)
    a.br_cc(CC_B, "jfww_loop")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jfww_fast_ret")
    a.ret()

    # --- jit_fp_mark_w(J_E0 = wreg 0..31, J_E1 = lat_bytes): record ready J_CUR for wreg ---
    a.label("jit_fp_mark_w")
    a.shli(R_TMP, J_E0, 2)
    a.addl(R_TMP, R_TMP, JIT_FP_SCORE_BASE)
    a.add(R_TMP2, J_CUR, J_E1)
    a.st32_cms(R_TMP, R_TMP2)
    a.ld_state(R_TMP, OFF_JIT_FP_MAX_RDY)
    a.cmp(R_TMP2, R_TMP)
    a.br_cc(CC_BE, "jfmw_done")
    a.st_state(OFF_JIT_FP_MAX_RDY, R_TMP2)
    a.label("jfmw_done")
    a.ret()

    # --- jit_fp_mark_dirty(J_E0 = wreg 0..29): set bit wreg in OFF_JIT_FP_BLK_DIRTY ---
    a.label("jit_fp_mark_dirty")
    a.addi(J_E1, 63, 1)
    a.sll(J_E1, J_E1, J_E0)
    a.ld_state(R_TMP2, OFF_JIT_FP_BLK_DIRTY)
    a.or_(R_TMP2, R_TMP2, J_E1)
    a.st_state(OFF_JIT_FP_BLK_DIRTY, R_TMP2)
    a.ret()

    # --- jit_fp_flush_and_drain: emit `orl R_FP_DIRTY` (if dirty) & drain in-flight FPU ops ---
    # Fast 4-bundle leaf return on pure-integer blocks! Preserves J_INSN..J_IMM, J_OP, J_CUR..J_S1, J_E4, J_E5.
    a.label("jit_fp_flush_and_drain")
    a.ld_state(R_TMP, OFF_JIT_FP_BLK_USED)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "jffad_fast_ret")
    a.push_lr(J_LR)
    a.ld_state(J_E2, OFF_JIT_FP_BLK_DIRTY)
    a.cmpi(J_E2, 0)
    a.br_cc(CC_E, "jffad_drain")
    a.st_state(OFF_JIT_FP_BLK_DIRTY, 63)
    a.addi(J_E0, 63, R_FP_DIRTY)
    a.addi(J_E1, 63, R_FP_DIRTY)
    a.movl(J_E3, 0x1BB)               # orl R_FP_DIRTY, R_FP_DIRTY, blk_dirty
    a.call("jit_emit_alu0_lit")
    a.label("jffad_drain")
    a.ld_state(J_E0, OFF_JIT_FP_MAX_RDY)
    a.label("jffad_loop")
    a.cmp(J_CUR, J_E0)
    a.br_cc(CC_AE, "jffad_done")
    a.call("jit_emit_nop")
    a.br("jffad_loop")
    a.label("jffad_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.label("jffad_fast_ret")
    a.ret()


# =============================================================================
# 3. Canonical Codegen Helpers (Shared by BOTH RV32I and RV32C Decoders!)
# =============================================================================

def _emit_jit_codegen_helpers(
    a: RV32Asm,
    syms: _JitTargetTable,
    *,
    debug_vga: bool = False,
    vga_sel: int = 25,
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
    # Zero br_addr2 (+8) by default
    a.addi(R_TMP, J_S0, 8)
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
    a.cmpi(J_OP, 0)                   # ADDI
    a.br_cc(CC_NE, "jai_not_add")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_add_imm")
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
    a.call("jit_emit_alu0_lit")
    a.br("jai_store")
    a.label("jai_andi")
    a.movl(J_E3, 0x123)               # andi
    a.call("jit_emit_alu0_imm")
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
    a.call("jit_emit_alu0_lit")
    a.br("jai_store")
    a.label("jai_ori")
    a.movl(J_E3, 0x13B)               # ori
    a.call("jit_emit_alu0_imm")
    a.br("jai_store")

    a.label("jai_not_or")
    a.cmpi(J_OP, 4)                   # XORI -> movl R_TMP, imm; xor dst, rs1, R_TMP
    a.br_cc(CC_NE, "jai_slt")
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_IMM)
    a.movl(J_E3, 0x183)               # movl R_TMP, imm
    a.call("jit_emit_alu0_lit")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_TMP)
    a.movl(J_E3, 0x118)               # xor
    a.call("jit_emit_alu0_rr")
    a.br("jai_store")

    a.label("jai_slt")
    # SLTI (J_OP==2, skip on CC_GE) / SLTIU (J_OP==3, skip on CC_AE)
    a.addi(J_E0, 63, 62)              # d = 62 (flags)
    a.mov(J_E1, J_E4)                 # x = host_rs1
    a.mov(J_E2, J_IMM)
    a.cmpi(J_IMM, -128)
    a.br_cc(CC_L, "jai_cmpl")
    a.cmpi(J_IMM, 127)
    a.br_cc(CC_LE, "jai_cmpi")
    a.label("jai_cmpl")
    a.movl(J_E3, 0x1F3)               # cmpl
    a.call("jit_emit_alu0_lit")
    a.br("jai_slt_set")
    a.label("jai_cmpi")
    a.movl(J_E3, 0x173)               # cmpi
    a.call("jit_emit_alu0_imm")
    a.label("jai_slt_set")
    # mov dst, 63 (does not clobber flags!)
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)
    a.call("jit_emit_alu0_rr")
    # br_cc (CC_GE if f3==2 else CC_AE), J_CUR + 16
    a.movl(J_E3, (5 << 29) | (CC_GE << 25))
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jai_slt_br")
    a.movl(J_E3, (5 << 29) | (CC_AE << 25))
    a.label("jai_slt_br")
    a.addi(J_E2, J_CUR, 16)
    a.call("jit_emit_br")
    # addi dst, 63, 1
    a.mov(J_E0, J_E5)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")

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
    a.call("jit_emit_alu1_imm")       # STRICTLY ALU1 (Rule 1)!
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

    # Simple ALU0 reg-reg ops: ADD(0), SUB(8), XOR(4), OR(6), AND(7)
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
    a.call("jit_emit_alu0_rr")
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
    # Step 1: ALU1 0x07B R_TMP, host_rs2, mode
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E5)
    a.movl(J_E3, 0x07B)
    a.call("jit_emit_alu1_imm")
    # Step 2: ALU1 (0x090/0x098/0x088) dst, host_rs1, R_TMP
    a.mov(J_E0, J_S0)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_TMP)
    a.mov(J_E3, J_S1)
    a.call("jit_emit_alu1_rr")
    a.br("jarr_store")

    a.label("jarr_slt")
    # SLT (J_OP==2, CC_GE) / SLTU (J_OP==3, CC_AE)
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x170)               # cmp
    a.call("jit_emit_alu0_rr")
    a.mov(J_E0, J_S0)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 63)
    a.movl(J_E3, 0x138)               # mov dst, 63
    a.call("jit_emit_alu0_rr")
    a.movl(J_E3, (5 << 29) | (CC_GE << 25))
    a.cmpi(J_OP, 2)
    a.br_cc(CC_E, "jarr_slt_br")
    a.movl(J_E3, (5 << 29) | (CC_AE << 25))
    a.label("jarr_slt_br")
    a.addi(J_E2, J_CUR, 16)
    a.call("jit_emit_br")
    a.mov(J_E0, J_S0)
    a.addi(J_E1, 63, 63)
    a.addi(J_E2, 63, 1)
    a.movl(J_E3, 0x103)
    a.call("jit_emit_alu0_imm")

    a.label("jarr_store")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # jcg_load: inline Bare / Sv32-DTLB_R fast path + STUB_LOAD slow path
    # Inputs: J_OP = funct3 (0=lb, 1=lh, 2=lw, 4=lbu, 5=lhu), J_RD, J_RS1, J_IMM
    # =========================================================================
    a.label("jcg_load")
    a.push_lr(J_LR)
    a.call("jit_fp_flush_and_drain")
    # 1. Map rs1 -> base_reg, compute va_reg in J_E4 (either pinned rs1 if imm==0, else R_T0)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)                 # base_reg
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jld_add_imm")
    a.cmpi(J_E4, 63)
    a.br_cc(CC_NE, "jld_va_ready")    # imm==0 and base != r63 -> va_reg = base_reg directly!
    a.label("jld_add_imm")
    a.addi(J_E0, 63, R_T0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_add_imm")
    a.addi(J_E4, 63, R_T0)            # va_reg = R_T0
    a.label("jld_va_ready")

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

    # --- Bare mode fast path ---
    # 1. addl R_TMP, va_reg, -RV_RAM_BASE
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, (-RV_RAM_BASE) & MASK32)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    # 2. sub R_T1, va_reg, R_RAM_OFF  (written >= 3 bundles before ld*_phys -> ZERO lsu_delay NOPs!)
    a.addi(J_E0, 63, R_T1)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_RAM_OFF)
    a.movl(J_E3, 0x130)
    a.call("jit_emit_alu0_rr")
    # 3. Optional alignment check (if align_mask != 0):
    #    testi va_reg, align_mask; { br.ne stub | cmp R_TMP, R_RAM_SIZE } (dual-issued form=3!)
    a.cmpi(J_E5, 0)
    a.br_cc(CC_E, "jld_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x163)               # testi
    a.call("jit_emit_alu0_imm")
    # Record br_addr2 (+8) and br_prefix2 (+12) into stub_ptr (at [R_SP + 4])
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, J_CUR)
    a.addi(R_TMP, J_S0, 12)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    # Dual-issue { br.ne 0 | cmp R_TMP, R_RAM_SIZE } (form=3, commit=1!)
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x170, 62, R_TMP, R_RAM_SIZE))
    a.call("jit_emit_pair")
    a.br("jld_bare_brae")
    a.label("jld_bare_noalign")
    # 4. cmp R_TMP, R_RAM_SIZE; br.ae stub (br_addr1)
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_RAM_SIZE)
    a.movl(J_E3, 0x170)
    a.call("jit_emit_alu0_rr")
    a.label("jld_bare_brae")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_AE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix1
    a.mov(J_E3, R_TMP2)
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    a.br("jld_do_phys")

    # --- Sv32 inline DTLB_R fast path (15 bundles with overlapped tag+data preload!) ---
    a.label("jld_sv32")
    # 1. shri R_TMP, va_reg, 12 (ALU1!)
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, 12)
    a.movl(J_E3, 0x09B)
    a.call("jit_emit_alu1_imm")
    # 2. andl R_TMP, R_TMP, 0x3FF
    a.addi(J_E0, 63, R_TMP)
    a.addi(J_E1, 63, R_TMP)
    a.movl(J_E2, 0x3FF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # 3. shladd R_TMP2, R_TMP, R_DTLB_R, 3 (ALU1! op=0x058)
    a.addi(J_E0, 63, R_TMP2)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_DTLB_R)
    a.movl(J_E3, 0x058)
    a.call("jit_emit_alu1_rr")
    # 4. andl R_M2, va_reg, 0xFFFFF000 (1 bundle after R_TMP2)
    a.addi(J_E0, 63, R_M2)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFFFF000)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # 5. ori R_M2, R_M2, tag_lo (2 bundles after R_TMP2!)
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
    a.movl(J_E3, 0x13B)
    a.call("jit_emit_alu0_imm")
    # 6. Dual-issue { addi R_TMP2, R_TMP2, 4 | ld32_cms R_M3, R_TMP2 } (form=1, ALU1+LSU!)
    a.movl(J_W0, _imm(0x103, R_TMP2, R_TMP2, 4))
    a.movl(J_W1, W1_LSU_COMMIT | (0x50 << 20) | (R_M3 << 14) | (20 << 8) | (R_TMP2 << 2) | 3)
    a.call("jit_emit_pair")
    # 7. andl R_TMP, va_reg, 0xFFF (1 bundle after ld R_M3 & R_TMP2+4!)
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # 8. Optional testi va_reg, align_mask (or nop) (2 bundles after R_TMP2+4 & ld R_M3!)
    a.cmpi(J_E5, 0)
    a.br_cc(CC_E, "jld_sv_noalign_pre")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x163)
    a.call("jit_emit_alu0_imm")
    a.br("jld_sv_ld_base")
    a.label("jld_sv_noalign_pre")
    a.call("jit_emit_nop")
    # 9. Speculatively preload guest_page_base: ld32_cms R_T1, R_TMP2 (3 bundles after R_TMP2+4 -> SAFE!)
    a.label("jld_sv_ld_base")
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_TMP2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    # 10-11. Check alignment (if align_mask != 0) + cmp R_M3, R_M2 (fills 2-bundle load_delay for R_T1!)
    a.cmpi(J_E5, 0)
    a.br_cc(CC_E, "jld_sv_noalign_br")
    # Bundle 10: { br.ne stub | cmp R_M3, R_M2 } (1 after ld R_T1, 4 after ld R_M3!)
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, J_CUR)          # br_addr2
    a.addi(R_TMP, J_S0, 12)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # br_prefix2
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x170, 62, R_M3, R_M2))
    a.call("jit_emit_pair")
    # Bundle 11: nop (2 after ld R_T1 -> R_T1 ready at Bundle 12!)
    a.call("jit_emit_nop")
    a.br("jld_sv_brne_tag")
    a.label("jld_sv_noalign_br")
    # Bundle 10: cmp R_M3, R_M2 (1 after ld R_T1)
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_M3)
    a.addi(J_E2, 63, R_M2)
    a.movl(J_E3, 0x170)
    a.call("jit_emit_alu0_rr")
    # Bundle 11: nop (2 after ld R_T1)
    a.call("jit_emit_nop")
    # Bundle 12: Dual-issue { br.ne stub (br_addr1) | or_ R_T1, R_T1, R_TMP } (3 after ld R_T1 -> SAFE!)
    a.label("jld_sv_brne_tag")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix1
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x138, R_T1, R_T1, R_TMP))
    a.call("jit_emit_pair")
    # Bundles 13-14: 2 NOPs (lsu_delay=2 before ld*_phys!)
    a.call("jit_emit_2nops")

    # 4. Perform physical load: ld{8,16,32}_phys dst_host, R_T1
    a.label("jld_do_phys")
    a.pop(J_S1)                       # k (1, 2, or 3)
    # dst_host = R_T1 if J_RD == 0 else jit_rv_to_host(J_RD)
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
    a.call("jit_emit_lsu")
    a.call("jit_emit_2nops")          # Rule 4: drain load_delay=2!

    # 5. Sign/zero extension (skip if J_RD == 0 or LW)
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jld_finish")
    a.cmpi(J_OP, 2)                   # LW: already 32-bit!
    a.br_cc(CC_E, "jld_store_spilled")
    a.cmpi(J_OP, 4)                   # LBU: andl 0xFF
    a.br_cc(CC_NE, "jld_not_lbu")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E5)
    a.movl(J_E2, 0xFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    a.br("jld_store_spilled")
    a.label("jld_not_lbu")
    a.cmpi(J_OP, 5)                   # LHU: andl 0xFFFF
    a.br_cc(CC_NE, "jld_signed")
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E5)
    a.movl(J_E2, 0xFFFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    a.br("jld_store_spilled")
    a.label("jld_signed")
    # LB (f3=0 -> shift 24) / LH (f3=1 -> shift 16) in ALU1!
    a.addi(J_E2, 63, 24)
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "jld_sext_do")
    a.addi(J_E2, 63, 16)
    a.label("jld_sext_do")
    a.push(J_E2)
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E5)
    a.movl(J_E3, 0x093)               # shli (ALU1!)
    a.call("jit_emit_alu1_imm")
    a.pop(J_E2)
    a.mov(J_E0, J_E5)
    a.mov(J_E1, J_E5)
    a.movl(J_E3, 0x08B)               # srai (ALU1!)
    a.call("jit_emit_alu1_imm")

    a.label("jld_store_spilled")
    a.label("jld_finish")
    # Patch stub_ptr + 24 (arg1 = return_native_pc = J_CUR)
    a.pop(J_S0)
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, J_CUR)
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
    # 1. Compute va_reg in J_E4 (pinned rs1 if imm==0, else R_T0)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_NE, "jst_add_imm")
    a.cmpi(J_E4, 63)
    a.br_cc(CC_NE, "jst_va_ready")
    a.label("jst_add_imm")
    a.addi(J_E0, 63, R_T0)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_add_imm")
    a.addi(J_E4, 63, R_T0)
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
    a.call("jit_emit_alu0_lit")
    a.addi(J_E0, 63, R_T1)
    a.mov(J_E1, J_E4)
    a.addi(J_E2, 63, R_RAM_OFF)
    a.movl(J_E3, 0x130)
    a.call("jit_emit_alu0_rr")
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jst_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_S1)
    a.movl(J_E3, 0x163)
    a.call("jit_emit_alu0_imm")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, J_CUR)
    a.addi(R_TMP, J_S0, 12)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    # Dual-issue { br.ne 0 | cmp R_TMP, R_RAM_SIZE } (form=3, commit=1!)
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x170, 62, R_TMP, R_RAM_SIZE))
    a.call("jit_emit_pair")
    a.br("jst_bare_brae")
    a.label("jst_bare_noalign")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_TMP)
    a.addi(J_E2, 63, R_RAM_SIZE)
    a.movl(J_E3, 0x170)
    a.call("jit_emit_alu0_rr")
    a.label("jst_bare_brae")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.st32_cms(J_S0, J_CUR)
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_AE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    a.mov(J_E3, R_TMP2)
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    a.br("jst_do_phys")

    # --- Sv32 inline DTLB_W fast path (15 bundles with overlapped tag+data preload!) ---
    a.label("jst_sv32")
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
    a.addi(J_E2, 63, R_DTLB_W)
    a.movl(J_E3, 0x058)               # shladd (ALU1!)
    a.call("jit_emit_alu1_rr")
    a.addi(J_E0, 63, R_M2)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFFFF000)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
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
    a.call("jit_emit_alu0_imm")
    # Bundle 6: { addi R_TMP2, R_TMP2, 4 | ld32_cms R_M3, R_TMP2 } (form=1, ALU1+LSU!)
    a.movl(J_W0, _imm(0x103, R_TMP2, R_TMP2, 4))
    a.movl(J_W1, W1_LSU_COMMIT | (0x50 << 20) | (R_M3 << 14) | (20 << 8) | (R_TMP2 << 2) | 3)
    a.call("jit_emit_pair")
    # Bundle 7: andl R_TMP, va_reg, 0xFFF
    a.addi(J_E0, 63, R_TMP)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFF)
    a.movl(J_E3, 0x1A3)
    a.call("jit_emit_alu0_lit")
    # Bundle 8: testi va_reg, align_mask (or nop)
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jst_sv_noalign_pre")
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_S1)
    a.movl(J_E3, 0x163)
    a.call("jit_emit_alu0_imm")
    a.br("jst_sv_ld_base")
    a.label("jst_sv_noalign_pre")
    a.call("jit_emit_nop")
    # Bundle 9: ld32_cms R_T1, R_TMP2 (speculative preload of guest_page_base!)
    a.label("jst_sv_ld_base")
    a.addi(J_E0, 63, R_T1)
    a.addi(J_E1, 63, 20)
    a.addi(J_E2, 63, R_TMP2)
    a.addi(J_S0, 63, 3)
    a.movl(J_E3, 0x50)
    a.call("jit_emit_lsu")
    # Bundles 10-11: align branch + cmp R_M3, R_M2
    a.cmpi(J_S1, 0)
    a.br_cc(CC_E, "jst_sv_noalign_br")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.addi(R_TMP, J_S0, 8)
    a.st32_cms(R_TMP, J_CUR)
    a.addi(R_TMP, J_S0, 12)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x170, 62, R_M3, R_M2))
    a.call("jit_emit_pair")
    a.call("jit_emit_nop")
    a.br("jst_sv_brne_tag")
    a.label("jst_sv_noalign_br")
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_M3)
    a.addi(J_E2, 63, R_M2)
    a.movl(J_E3, 0x170)
    a.call("jit_emit_alu0_rr")
    a.call("jit_emit_nop")
    # Bundle 12: { br.ne stub (br_addr1) | or_ R_T1, R_T1, R_TMP }
    a.label("jst_sv_brne_tag")
    a.addi(R_TMP, R_SP, 4)
    a.ld32_cms(J_S0, R_TMP)
    a.st32_cms(J_S0, J_CUR)
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_NE << 25))
    a.st32_cms(R_TMP, R_TMP2)
    a.mov(J_W0, R_TMP2)
    a.movl(J_W1, 0xE0000000 | _rr(0x138, R_T1, R_T1, R_TMP))
    a.call("jit_emit_pair")
    # Bundles 13-14: 2 NOPs (lsu_delay=2 before st*_guest!)
    a.call("jit_emit_2nops")

    # 5. Physical RAM store: st{8,16,32}_guest R_T1, val_reg (op=0x44, d=24, x=val_reg, y=R_T1, k)
    a.label("jst_do_phys")
    a.pop(J_S1)                       # k (1, 2, or 3)
    a.addi(J_E0, 63, 24)              # d = 24 (#x86 physical RAM store)
    a.mov(J_E1, J_E5)                 # x = val_reg
    a.addi(J_E2, 63, R_T1)            # y = R_T1 (guest_phys)
    a.mov(J_S0, J_S1)                 # k
    a.movl(J_E3, 0x44)
    a.call("jit_emit_lsu")

    # Patch stub_ptr + 24 (arg1 = return_native_pc = J_CUR)
    a.pop(J_S0)
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, J_CUR)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # jcg_queue_chain_br(J_E3 = br_prefix, J_E2 = target_guest_pc)
    # jcg_queue_chain_br_time(J_E3 = br_prefix, J_E2 = target_guest_pc)
    # Emits a placeholder branch at J_CUR (optionally dual-issued with
    # `addi R_TIME_LO, R_TIME_LO, J_INSNS` in w1!) and queues a STUB_CHAIN for it!
    # =========================================================================
    a.label("jcg_queue_chain_br")
    a.push_lr(J_LR)
    a.call("jcg_alloc_stub")
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, J_E3)           # +4: br_prefix
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_CHAIN)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E2)           # +20: target_guest_pc
    a.mov(J_E2, 63)
    a.call("jit_emit_br")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    a.label("jcg_queue_chain_br_time")
    a.push_lr(J_LR)
    a.call("jcg_alloc_stub")
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr
    a.addi(R_TMP, J_S0, 4)
    a.st32_cms(R_TMP, J_E3)           # +4: br_prefix
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_CHAIN)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_E2)           # +20: target_guest_pc
    a.mov(J_E2, 63)
    a.call("jit_emit_br_time")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # =========================================================================
    # Block Terminators (each increments J_INSNS, dual-issues R_TIME_LO+=J_INSNS, & finishes block!)
    # =========================================================================

    # --- jcg_branch: J_OP=tm5_cc, J_RS1, J_RS2, J_IMM=offset -> branches to jit_finish_block! ---
    a.label("jcg_branch")
    a.call("jit_fp_flush_and_drain")
    a.addi(J_INSNS, J_INSNS, 1)
    # Map rs1 -> J_E4, rs2 -> J_E5 (0 bundles emitted!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.mov(J_E0, J_RS2)
    a.call("jit_rv_to_host")
    a.mov(J_E5, J_E0)
    # Emit cmp host_rs1, host_rs2
    a.addi(J_E0, 63, 62)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_E5)
    a.movl(J_E3, 0x170)               # cmp
    a.call("jit_emit_alu0_rr")
    # Patchable { br_cc cc, taken_target | addi R_TIME_LO, R_TIME_LO, J_INSNS } (Form 3!)
    a.shli(J_E3, J_OP, 25)
    a.orl(J_E3, J_E3, 5 << 29)
    a.add(J_E2, J_PC, J_IMM)          # target_guest_pc
    a.call("jcg_queue_chain_br_time")
    # Patchable br fallthrough_target
    a.movl(J_E3, 0x80000000)
    a.add(J_E2, J_PC, J_ILEN)         # fall_guest_pc
    a.call("jcg_queue_chain_br")
    a.br("jit_finish_block")

    # --- jcg_jal: J_RD, J_IMM=offset -> branches to jit_finish_block! ---
    a.label("jcg_jal")
    a.call("jit_fp_flush_and_drain")
    a.addi(J_INSNS, J_INSNS, 1)
    # If J_RD != 0: write (J_PC + J_ILEN) directly into pinned host_rd
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jjal_no_link")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, 63)
    a.add(J_E2, J_PC, J_ILEN)
    a.movl(J_E3, 0x183)               # movl host_rd, link_pc
    a.call("jit_emit_alu0_lit")
    a.label("jjal_no_link")
    a.movl(J_E3, 0x80000000)
    a.add(J_E2, J_PC, J_IMM)
    a.call("jcg_queue_chain_br_time")
    a.br("jit_finish_block")

    # --- jcg_jalr: J_RD, J_RS1, J_IMM=offset -> branches to jit_finish_block! ---
    a.label("jcg_jalr")
    a.call("jit_fp_flush_and_drain")
    a.addi(J_INSNS, J_INSNS, 1)
    # 1. Map rs1 -> J_E4, compute R_PC = (rs1 + imm) & ~1 FIRST (handles rd == rs1!)
    a.mov(J_E0, J_RS1)
    a.call("jit_rv_to_host")
    a.mov(J_E4, J_E0)
    a.cmpi(J_IMM, 0)
    a.br_cc(CC_E, "jjalr_imm_zero")
    a.addi(J_E0, 63, R_PC)
    a.mov(J_E1, J_E4)
    a.mov(J_E2, J_IMM)
    a.call("jit_emit_add_imm")
    a.addi(J_E4, 63, R_PC)
    a.label("jjalr_imm_zero")
    a.addi(J_E0, 63, R_PC)
    a.mov(J_E1, J_E4)
    a.movl(J_E2, 0xFFFFFFFE)
    a.movl(J_E3, 0x1A3)               # andl R_PC, src, ~1 (1 bundle for every `ret`!)
    a.call("jit_emit_alu0_lit")
    # 2. If J_RD != 0: write (J_PC + J_ILEN) directly into pinned host_rd
    a.cmpi(J_RD, 0)
    a.br_cc(CC_E, "jjalr_no_link")
    a.mov(J_E0, J_RD)
    a.call("jit_rv_to_host")
    a.addi(J_E1, 63, 63)
    a.add(J_E2, J_PC, J_ILEN)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.label("jjalr_no_link")
    # 3. Monomorphic-once Inline Cache (IC) for JALR/RET!
    #    cmpl R_PC, 0xFFFFFFFF  (ic_cmp_addr -> patched to first target guest PC)
    #    { br.e 0 | addi R_TIME_LO, R_TIME_LO, J_INSNS }  (ic_br_addr -> patched to target native PC!)
    #    br STUB_IC             (ic_miss_addr -> patched to `br jit_dispatch` after 1st patch!)
    a.call("jcg_alloc_stub")          # J_S0 = stub slot
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_IC)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_IC
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, J_CUR)          # +20: arg0 = ic_cmp_addr
    a.push(J_S0)
    # Emit `cmpl R_PC, 0xFFFFFFFF` (odd literal guaranteed to miss on first run!)
    a.addi(J_E0, 63, 62)
    a.addi(J_E1, 63, R_PC)
    a.movl(J_E2, 0xFFFFFFFF)
    a.movl(J_E3, 0x1F3)               # cmpl
    a.call("jit_emit_alu0_lit")
    # Record ic_br_addr (+24) and emit `{ br.e 0 | addi R_TIME_LO, R_TIME_LO, J_INSNS }`
    a.ld32_cms(J_S0, R_SP)
    a.addi(R_TMP, J_S0, 24)
    a.st32_cms(R_TMP, J_CUR)          # +24: arg1 = ic_br_addr
    a.movl(J_E3, (5 << 29) | (CC_E << 25))
    a.mov(J_E2, 63)
    a.call("jit_emit_br_time")
    # Record miss branch (+0: br_addr1 = J_CUR, +4: br_prefix1 = 0x80000000) -> patched to STUB_IC!
    a.pop(J_S0)
    a.st32_cms(J_S0, J_CUR)           # +0: br_addr1 (ic_miss_addr)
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
    # Mark w[J_RD] ready in +8 bytes (Rule 10: dist >= 2 from fld64_cms)
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 8)
    a.call("jit_fp_mark_w")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fstore: inline FSD (J_OP=3) / FSW (J_OP=2) from w[J_RS2] / OFF_F_BASE[J_RS2] ---
    a.label("jcg_fstore")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.call("jit_fp_flush_and_drain")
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
    a.mov(J_E0, J_RS1)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RS2)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RD)
    a.mov(J_E1, J_RS1)
    a.mov(J_E2, J_RS2)
    a.mov(J_E3, J_OP)
    a.call("jit_emit_fpu")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 24)              # Rule 11: ready at +4 bundles (+24 bytes after J_CUR)
    a.call("jit_fp_mark_w")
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
    a.mov(J_E0, J_RS1)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RD)
    a.mov(J_E1, J_RS1)
    a.cmpl(J_OP, 0x3EC)               # FSQRT|4 encodes wx=0, wy=rs1
    a.br_cc(CC_NE, "jfpu_wx_ok")
    a.mov(J_E1, 63)
    a.label("jfpu_wx_ok")
    a.mov(J_E2, J_RS1)
    a.mov(J_E3, J_OP)
    a.call("jit_emit_fpu")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 24)
    a.call("jit_fp_mark_w")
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
    a.br("jfpcmp_done")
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
    a.label("jfpcmp_done")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_cvt_dw: FCVT.D.W (J_RS2=0) / FCVT.D.WU (J_RS2=1), J_RD(fp), J_RS1(int) ---
    a.label("jcg_fp_cvt_dw")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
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
    a.addi(J_E1, 63, 24)
    a.call("jit_fp_mark_w")
    a.mov(J_E0, J_RD)
    a.call("jit_fp_mark_dirty")
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # --- jcg_fp_fma: J_OP=(0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD), J_RD, J_RS1, J_RS2, J_IMM=rs3 ---
    a.label("jcg_fp_fma")
    a.push_lr(J_LR)
    a.call("jit_fp_prepare_compile")
    a.mov(J_E0, J_RS1)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RS2)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_IMM)
    a.call("jit_fp_wait_w")
    # w30 = rs1 * rs2 (FMUL|4 records IE/PE in HW FPSR!)
    a.addi(J_E0, 63, 30)
    a.mov(J_E1, J_RS1)
    a.mov(J_E2, J_RS2)
    a.movl(J_E3, 0x324)               # FMUL|4
    a.call("jit_emit_fpu")
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 24)
    a.call("jit_fp_mark_w")
    a.addi(J_E0, 63, 30)
    a.call("jit_fp_wait_w")
    a.cmpi(J_OP, 0)                   # FMADD: w30 + rs3
    a.br_cc(CC_NE, "jfma_not_0")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 30)
    a.mov(J_E2, J_IMM)
    a.movl(J_E3, 0x344)               # FADD|4
    a.call("jit_emit_fpu")
    a.br("jfma_done")
    a.label("jfma_not_0")
    a.cmpi(J_OP, 1)                   # FMSUB: w30 - rs3
    a.br_cc(CC_NE, "jfma_not_1")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 30)
    a.mov(J_E2, J_IMM)
    a.movl(J_E3, 0x34C)               # FSUB|4
    a.call("jit_emit_fpu")
    a.br("jfma_done")
    a.label("jfma_not_1")
    a.cmpi(J_OP, 2)                   # FNMSUB: rs3 - w30
    a.br_cc(CC_NE, "jfma_3")
    a.mov(J_E0, J_RD)
    a.mov(J_E1, J_IMM)
    a.addi(J_E2, 63, 30)
    a.movl(J_E3, 0x34C)               # FSUB|4
    a.call("jit_emit_fpu")
    a.br("jfma_done")
    a.label("jfma_3")                 # FNMADD: (-w30) - rs3
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 30)
    a.addi(J_E2, 63, 30)
    a.movl(J_E3, 0x360)               # FCHS
    a.call("jit_emit_fpu")
    a.addi(J_E0, 63, 30)
    a.addi(J_E1, 63, 24)
    a.call("jit_fp_mark_w")
    a.addi(J_E0, 63, 30)
    a.call("jit_fp_wait_w")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 30)
    a.mov(J_E2, J_IMM)
    a.movl(J_E3, 0x34C)               # FSUB|4
    a.call("jit_emit_fpu")
    a.label("jfma_done")
    a.mov(J_E0, J_RD)
    a.addi(J_E1, 63, 24)
    a.call("jit_fp_mark_w")
    a.mov(J_E0, J_RD)
    a.call("jit_fp_mark_dirty")
    a.addi(J_E0, 63, 31)              # HW FPSR dirty
    a.call("jit_fp_mark_dirty")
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
) -> None:
    """Emit `jit_compile_block`: translates a basic block starting at `R_PC` into
    native TM5800 VLIW bundles, publishes all touched 64B cache lines, inserts into
    the TB lookup table, and returns `J_E0 = blk_start` (or `0` to interpret)."""

    a.label("jit_compile_block")
    a.push_lr(J_LR)
    if debug_vga:
        a.vga_mark(14, "C", vga_sel=vga_sel, attr=0x4F)

    # 1. Check code cache headroom; flush if cursor >= JIT_CODE_WATERMARK
    a.ld_state(J_CUR, OFF_JIT_CURSOR)
    a.cmpl(J_CUR, JIT_CODE_WATERMARK)
    a.br_cc(CC_B, "jcb_space_ok")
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
    # 3. Initialize block compilation state
    a.st_state(OFF_JIT_FP_BLK_USED, 63)
    a.mov(J_BLK_START, J_CUR)
    a.mov(J_PC, R_PC)
    a.mov(J_INSNS, 63)
    a.andl(J_PAGE_END, R_PC, 0xFFFFF000)
    a.addl(J_PAGE_END, J_PAGE_END, 0x1000)
    a.movl(J_STUB_PTR, JIT_STUB_QUEUE_BASE)
    a.mov(J_STUB_CNT, 63)

    # Reserve 2 bundles (16 bytes) at J_BLK_START for IRQ prologue;
    # bundle 0 = NOP (backpatched at finalize), bundle 1 = br.le placeholder (w1 = W1_BRU_NOP)!
    a.call("jit_emit_nop")
    a.movl(J_W0, (5 << 29) | (CC_LE << 25))
    a.movl(J_W1, W1_BRU_NOP)
    a.call("jit_emit_pair")
    a.call("jcg_alloc_stub")          # J_S0 = stub 0 (STUB_IRQ)
    a.addi(R_TMP, J_BLK_START, 8)
    a.st32_cms(J_S0, R_TMP)           # +0: br_addr = J_BLK_START + 8
    a.addi(R_TMP, J_S0, 4)
    a.movl(R_TMP2, (5 << 29) | (CC_LE << 25))
    a.st32_cms(R_TMP, R_TMP2)         # +4: br_prefix = br.le
    a.addi(R_TMP, J_S0, 16)
    a.addi(R_TMP2, 63, STUB_IRQ)
    a.st32_cms(R_TMP, R_TMP2)         # +16: kind = STUB_IRQ
    a.addi(R_TMP, J_S0, 20)
    a.st32_cms(R_TMP, R_PC)           # +20: arg0 = blk_start_guest_pc

    # =========================================================================
    # Main Instruction Compile Loop
    # =========================================================================
    a.label("jcb_loop")
    # Check block insn limit and page boundary
    a.cmpi(J_INSNS, JIT_MAX_BLOCK_INSNS)
    a.br_cc(CC_AE, "jcb_end_fallthrough")
    a.cmp(J_PC, J_PAGE_END)
    a.br_cc(CC_AE, "jcb_end_fallthrough")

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
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jcb_end_interp")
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
    a.movl(J_OP, 0x093)               # shli
    a.call("jcg_shift_imm")
    a.br("jcb_next")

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
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_E5, 1)                   # C.FLDSP
    a.br_cc(CC_NE, "jc2_not_fldsp")
    a.cmpi(J_RD, 30)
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
    a.cmpi(J_RD, 30)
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
    a.cmpi(J_RS2, 30)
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
    a.cmpi(J_RS2, 30)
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
    # SYSTEM, AMO, FENCE/FENCE.I, etc. -> end block & run 1 insn in interpreter!
    a.br("jcb_end_interp")

    # --- LUI (0x37) & AUIPC (0x17) ---
    a.label("j32_lui")
    a.andl(J_IMM, J_INSN, 0xFFFFF000)
    a.mov(J_RS1, 63)
    a.mov(J_OP, 63)
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    a.label("j32_auipc")
    a.andl(J_IMM, J_INSN, 0xFFFFF000)
    a.add(J_IMM, J_IMM, J_PC)         # folded at compile time!
    a.mov(J_RS1, 63)
    a.mov(J_OP, 63)
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    # --- OP-IMM (0x13) ---
    a.label("j32_op_imm")
    a.srai(J_IMM, J_INSN, 20)
    a.cmpi(J_OP, 1)                   # SLLI
    a.br_cc(CC_NE, "j32_oi_not_sll")
    a.shri(R_TMP, J_INSN, 25)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x093)
    a.call("jcg_shift_imm")
    a.br("jcb_next")
    a.label("j32_oi_not_sll")
    a.cmpi(J_OP, 5)                   # SRLI / SRAI
    a.br_cc(CC_NE, "j32_oi_alu")
    a.shri(R_TMP, J_INSN, 25)
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_NE, "j32_oi_sra")
    a.movl(J_OP, 0x09B)
    a.call("jcg_shift_imm")
    a.br("jcb_next")
    a.label("j32_oi_sra")
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x08B)
    a.call("jcg_shift_imm")
    a.br("jcb_next")
    a.label("j32_oi_alu")
    a.call("jcg_alu_imm")
    a.br("jcb_next")

    # --- OP (0x33): RV32I only (RV32M f7==1 falls back to interpreter!) ---
    a.label("j32_op_reg")
    a.shri(R_TMP, J_INSN, 25)         # funct7
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "j32_or_do")
    a.cmpi(R_TMP, 32)
    a.br_cc(CC_NE, "jcb_end_interp")  # RV32M (f7==1) or illegal -> interpreter!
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

    # --- LOAD (0x03) ---
    a.label("j32_load")
    # Valid funct3: 0(lb), 1(lh), 2(lw), 4(lbu), 5(lhu)
    a.cmpi(J_OP, 3)
    a.br_cc(CC_E, "jcb_end_interp")
    a.cmpi(J_OP, 6)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.srai(J_IMM, J_INSN, 20)
    a.call("jcg_load")
    a.br("jcb_next")

    # --- STORE (0x23) ---
    a.label("j32_store")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.srai(J_IMM, J_INSN, 25)
    a.shli(J_IMM, J_IMM, 5)
    a.or_(J_IMM, J_IMM, J_RD)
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
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_RD, 30)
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
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_RS2, 30)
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
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jcb_end_interp")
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
    a.cmpi(J_RD, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS2, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_IMM, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.shri(J_OP, J_E4, 2)
    a.andi(J_OP, J_OP, 3)             # 0=FMADD, 1=FMSUB, 2=FNMSUB, 3=FNMADD
    a.call("jcg_fp_fma")
    a.br("jcb_next")

    # --- OP-FP (0x53): native HW FPU double-precision arithmetic, compares, FMV/FNEG, FCVT.D.W/WU ---
    a.label("j32_op_fp")
    a.andl(R_TMP, R_SSTATUS, SSTATUS_FS)
    a.cmpl(R_TMP, SSTATUS_FS)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.shri(J_E4, J_INSN, 25)          # funct7 (0..127)

    # 1. FLE.D / FLT.D / FEQ.D (f7 = 0x51, f3 = 0/1/2; J_RD is int GPR!)
    a.cmpi(J_E4, 0x51)
    a.br_cc(CC_NE, "j32_fp_not_cmp")
    a.cmpi(J_OP, 3)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS2, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.call("jcg_fp_cmp")
    a.br("jcb_next")

    # 2. FMV.D / FNEG.D (f7 = 0x11, rs1 == rs2, f3 = 0 or 1)
    a.label("j32_fp_not_cmp")
    a.cmpi(J_E4, 0x11)
    a.br_cc(CC_NE, "j32_fp_not_sgnj")
    a.cmp(J_RS1, J_RS2)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.cmpi(J_RD, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 30)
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
    a.cmpi(J_RD, 30)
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
    # Guard rm == RNE (0) or (rm == DYN (7) and frm == 0), and J_RD/J_RS1 < 30
    a.cmpi(J_OP, 0)
    a.br_cc(CC_E, "j32_fp_rm_ok")
    a.cmpi(J_OP, 7)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.ld_state(R_TMP, s2.OFF_FCSR)
    a.testl(R_TMP, 0xE0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.label("j32_fp_rm_ok")
    a.cmpi(J_RD, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_RS1, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
    a.cmpi(J_E4, 0x2D)                # FSQRT.D
    a.br_cc(CC_NE, "j32_fp_bin")
    a.cmpi(J_RS2, 0)
    a.br_cc(CC_NE, "jcb_end_interp")
    a.movl(J_OP, 0x3EC)               # FSQRT|4
    a.call("jcg_fp_unop")
    a.br("jcb_next")
    a.label("j32_fp_bin")
    a.cmpi(J_RS2, 30)
    a.br_cc(CC_AE, "jcb_end_interp")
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

    # --- Advance to next instruction in basic block ---
    a.label("jcb_next")
    a.add(J_PC, J_PC, J_ILEN)
    a.addi(J_INSNS, J_INSNS, 1)
    a.br("jcb_loop")

    # =========================================================================
    # Block Endings (Non-Branch)
    # =========================================================================

    # Ended at untranslated instruction or 0xFFE straddle
    a.label("jcb_end_interp")
    a.cmpi(J_INSNS, 0)
    a.br_cc(CC_E, "jcb_bail_repub")   # 0 insns compiled -> republish touched 64B line & bail!
    a.call("jit_fp_flush_and_drain")
    # movl R_PC, J_PC; { br jit_enter_interp | addi R_TIME_LO, R_TIME_LO, J_INSNS }
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_PC)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_enter_interp")
    a.call("jit_emit_br_time")
    a.br("jit_finish_block")

    # Ended cleanly at MAX_BLOCK_INSNS or page boundary -> chainable fallthrough!
    a.label("jcb_end_fallthrough")
    a.call("jit_fp_flush_and_drain")
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_PC)
    a.call("jcg_queue_chain_br_time")

    # =========================================================================
    # Finalize Block: Backpatch Prologue, Emit All Cold Stubs, Publish, Register TB
    # =========================================================================
    a.label("jit_finish_block")
    if debug_vga:
        a.vga_mark(16, "D", vga_sel=vga_sel, attr=0x2F)
    # 1. Backpatch bundle 0 at J_BLK_START (dual-issue ALU1+ALU0!):
    #    w0 (ALU1): addi R_IRQ_CNT, R_IRQ_CNT, -J_INSNS
    #    w1 (ALU0): commit | form=2 | cmpi R_IRQ_CNT, J_INSNS  (samples OLD R_IRQ_CNT!)
    a.sub(R_TMP, 63, J_INSNS)
    a.andl(R_TMP, R_TMP, 0xFF)
    a.movl(J_W0, (0x103 << 20) | (R_IRQ_CNT << 14) | (R_IRQ_CNT << 8))
    a.or_(J_W0, J_W0, R_TMP)
    a.andl(R_TMP, J_INSNS, 0xFF)
    a.movl(J_W1, W1_ALU0_COMMIT | (0x173 << 20) | (62 << 14) | (R_IRQ_CNT << 8))
    a.or_(J_W1, J_W1, R_TMP)
    a.st32_cms(J_BLK_START, J_W0, commit=True)
    a.addi(R_TMP, J_BLK_START, 4)
    a.st32_cms(R_TMP, J_W1, commit=True)

    # 2. Walk stub queue and emit each cold stub, patching br_addr1 (and br_addr2 if != 0)!
    a.movl(J_S0, JIT_STUB_QUEUE_BASE)
    a.label("jfb_stub_loop")
    a.cmpi(J_STUB_CNT, 0)
    a.br_cc(CC_E, "jfb_stubs_done")
    # Patch br_addr1 (+0, prefix +4) -> current J_CUR (only w0; preserves any dual-issued ALU0 in w1!)
    a.ld32_cms(R_TMP, J_S0)           # br_addr1
    a.addi(R_TMP2, J_S0, 4)
    a.ld32_cms(J_E3, R_TMP2)          # br_prefix1
    a.shri(J_W0, J_CUR, 3)
    a.andl(J_W0, J_W0, 0x7FFFFF)
    a.or_(J_W0, J_W0, J_E3)
    a.st32_cms(R_TMP, J_W0, commit=True)
    # Optional br_addr2 (+8, prefix +12)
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
    a.label("jfb_no_br2")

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

    # --- STUB_IRQ (1): movl R_T0, arg0; call jit_check_irqs; br J_BLK_START ---
    a.cmpi(J_OP, STUB_IRQ)
    a.br_cc(CC_NE, "jfb_not_irq")
    a.addi(J_E0, 63, R_T0)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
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
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)                 # return_native_pc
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
    a.movl(J_E3, 0x80000000)
    a.mov(J_E2, J_E5)                 # return_native_pc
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
    a.addi(J_E0, 63, R_PC)
    a.addi(J_E1, 63, 63)
    a.mov(J_E2, J_E4)                 # insn_pc
    a.movl(J_E3, 0x183)
    a.call("jit_emit_alu0_lit")
    a.movl(J_E3, 0x80000000)
    syms.emit_movl_sym(a, J_E2, "jit_enter_interp")
    a.call("jit_emit_br")

    a.label("jfb_stub_next")
    a.pop(J_S0)
    a.addi(J_S0, J_S0, JIT_STUB_STRIDE)
    a.addi(J_STUB_CNT, J_STUB_CNT, -1)
    a.br("jfb_stub_loop")

    # 3. Publish all 64-byte cache lines in [J_BLK_START, J_CUR) (Rule 7!)
    a.label("jfb_stubs_done")
    a.st_state(OFF_JIT_CURSOR, J_CUR)
    a.ld_state(R_TMP, OFF_JIT_BLOCKS)
    a.addi(R_TMP, R_TMP, 1)
    a.st_state(OFF_JIT_BLOCKS, R_TMP)
    a.mov(J_E0, J_BLK_START)
    a.mov(J_E1, J_CUR)
    a.call("jit_publish_range")
    if debug_vga:
        a.vga_mark(18, "E", vga_sel=vga_sel, attr=0x4F)

    # 4. Register block in direct-mapped TB table at hash(R_PC)
    a.shri(R_TMP, R_PC, 1)
    a.shri(R_TMP2, R_PC, 14)
    a.xor(R_TMP, R_TMP, R_TMP2)
    a.andl(R_TMP, R_TMP, JIT_TB_MASK)
    a.shli(R_TMP, R_TMP, 4)
    a.addl(J_S0, R_TMP, JIT_TB_BASE)
    a.ori(R_TMP, R_PC, 1)             # tag_pc = R_PC | 1
    a.st32_cms(J_S0, R_TMP)
    a.addi(R_TMP2, J_S0, 4)
    a.st32_cms(R_TMP2, R_SATP)        # tag_satp
    a.addi(R_TMP2, J_S0, 8)
    a.st32_cms(R_TMP2, J_BLK_START)   # native_pc
    a.ld_state(R_TMP2, OFF_JIT_GEN)
    a.shri(R_TMP, R_SSTATUS, 17)
    a.andi(R_TMP, R_TMP, 6)
    a.or_(R_TMP, R_TMP, R_PRIV)
    a.shli(J_E0, R_SSTATUS, 1)
    a.and_(J_E0, J_E0, R_SSTATUS)
    a.shri(J_E0, J_E0, 11)
    a.andi(J_E0, J_E0, 8)
    a.or_(R_TMP, R_TMP, J_E0)
    a.shli(R_TMP2, R_TMP2, 4)
    a.or_(R_TMP, R_TMP, R_TMP2)       # tag_flags = (gen << 4) | FS_DIRTY | priv | SUM | MXR
    a.addi(R_TMP2, J_S0, 12)
    a.st32_cms(R_TMP2, R_TMP)

    # Return J_E0 = J_BLK_START
    a.mov(J_E0, J_BLK_START)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()

    # Bail after writing 2 prologue bundles: republish touched 64B cache line (Rule 7!)
    a.label("jcb_bail_repub")
    a.mov(J_E0, J_BLK_START)
    a.mov(J_E1, J_CUR)
    a.call("jit_publish_range")

    # Bail out with J_E0 = 0 (untranslated first insn or page fault)
    a.label("jcb_bail_zero")
    a.mov(J_E0, 63)
    a.pop(J_LR)
    a.mtlr(J_LR)
    a.ret()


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
) -> _JitTargetTable:
    """Emit the complete native TM5800 VLIW RV32IMAC JIT compiler & runtime into `a`.

    Returns a `_JitTargetTable` whose `.patch_binary(buf, labels)` must be called
    after `a.finalize(dest_addr)` to resolve Stage-2 symbol literals.
    """
    syms = _JitTargetTable()
    _emit_jit_runtime(
        a,
        syms,
        i8042_fifo=i8042_fifo,
        debug_vga=debug_vga,
        vga_sel=vga_sel,
        pci_passthru=pci_passthru,
    )
    _emit_jit_molecule_helpers(a)
    _emit_jit_codegen_helpers(a, syms, debug_vga=debug_vga, vga_sel=vga_sel)
    _emit_jit_compiler(a, syms, debug_vga=debug_vga, vga_sel=vga_sel)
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
