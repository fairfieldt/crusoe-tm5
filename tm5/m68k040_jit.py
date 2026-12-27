#!/usr/bin/env python3
"""Stage-2 native TM5800 68040 VLIW JIT (copy-and-patch block translator).

Translates hot runs of 68040 integer instructions into TM5800 native code at run time, inside
the `cpu040=True` Stage-2 core (`m68k040_stage2.build_m68k040_binary(jit=True)`).  Everything
the JIT does not translate (FPU, MOVES, MMU/cache ops, privileged/SR ops, exceptions, rare EA
forms, ...) keeps running on the interpreter, which remains the reference implementation.

Translation unit, keying and validity
=====================================
  * A block is a run of up to JIT_MAX_INSNS instructions starting at a guest PC.  Conditional
    branches leave through side exits and compilation continues on the fall-through path.
    Branches, jumps and calls to constant targets are followed, and so are the returns of the calls
    followed (the return address found on the stack is compared with the expected one).  A branch
    back to the block start becomes an in-block loop, unrolled if it is short (JIT_UNROLL), and
    ends the block.
  * That is the second stage.  Translating costs about 10,000 cycles per instruction, and most code of a
    Mac never earns that back, so the first stage (JIT_FIRST_INSNS) goes straight on only: no branches,
    calls or other pages followed, no unrolling.  When an event comes due at the head of such a block, J_HEAT counts it; those
    events are frequent (some 25,000 a second) and find the blocks that take the time.  After
    JIT_HOT_SAMPLES of them the block is translated again, and the old one's head leads to the new
    one.  With threshold 1 everything is translated at once in the second stage.
  * A block may contain code of up to XP_PAGES other pages.  Where it goes there, a guard compares
    JKEY (changes with every change of a mapping or of translated pages) with the value for which
    the pages were last found to be what they were at translation.  If it differs, `jx_xpg`
    checks them (record in J_XPT) and renews the guards, or drops the block.
  * Blocks are keyed by (host page address of the PC, PC).  The dispatcher (`ml_exec`) only
    runs a block when the interpreter's cached instruction-fetch page (R4_FKEY/R4_FADD, which
    the core keeps coherent with S/U mode, TC/URP/SRP/TTx and PFLUSH) maps PC, so blocks never
    need invalidating on address-space changes: a different mapping yields a different host
    address and therefore a different key.
  * Per host page `J_PAGES` keeps a 32-bit mask of 128-byte chunks holding translated code and a
    generation number; every TB entry records the page generation it was compiled under.

Dispatch and chaining
=====================
  * `ml_exec` only looks PC up after control flow (PC - IPC outside 2..22, i.e. not the
    sequential successor of the instruction just interpreted), after a block exit (exits set
    IPC = PC) or when FORCE is set (after a side exit, or after an untranslatable control-flow
    target: the next instruction is a block-head candidate).  Hotness counts are kept in the TB
    entry; a failed compile is retried up to 15 times before the entry becomes "untranslatable".
  * From block to block the guest registers, the lazy flags and the countdown stay in host registers;
    `emit_jit_shared` holds the one entry from the interpreter (`jx_enter`) and the one way out.
  * Branches to a constant target on the block's own page (conditional ones included) are chained:
    they first lead to a cold stub, through which `jit_chain` patches the branch itself to the
    target's entry.  Chaining never leaves the page, so the target always has the source's mapping
    and page generation and chained branches never need to be undone (a page invalidation makes the
    source unreachable too).
  * Computed targets (RTS, JMP, JSR) and constant ones on other pages go through `jx_look`, which finds
    the target's entry in a small jump table.  The dispatcher enters what it runs there, after it has
    checked mapping and page generation; entries die with the mapping (soft-TLB generation and S bit
    are part of the tag) and the table is emptied whenever a page's translations are invalidated.
  * A compile-time guess of every access address (from the current guest registers) that the
    read soft TLB does not map (MMIO, untouched pages) ends the block before that instruction.

Self-modifying code
===================
  Pages holding translated code never get plain W soft-TLB entries: `tlb_fill` tags their W
  entries with bit 2 (`JIT_WTAG_CODE`), which the inline fast paths never match.  Every guest
  store into such a page therefore takes the core's write-miss path, which recognises the
  tagged entry (no table walk), checks the 128-byte chunk mask, then a map of the page's translated
  halfwords (`jit_smc_w`), and bumps the page generation if the store hits translated code.  Translated stores go through the hardware
  TLB, which holds a page read-write only for a plain W entry (m68k040_hwtlb), so a store to a
  code page diverts to the soft-TLB routine, leaves the block (precisely, before the instruction)
  and the interpreter performs it.  When a page first becomes a code page all W tags are flushed,
  and the hardware TLB with them.
  Device writes that bypass the CPU must call `jit_inval_host` (R_A0 = host addr, R_A1 = len).
  W entries are tagged only while the page holds translations.  Mac OS keeps variables beside code: a
  store there drops nothing.  An instruction that stores go on changing (a patched JMP) is left to the
  interpreter, which reads it anew each time; the code around it is translated.
  CINV/CPUSH need no JIT action: translated code is always coherent with guest stores.

Precise state
=============
  * Every memory access is checked by the soft TLB (translated loads and stores by the hardware
    TLB, which caches it and diverts to the soft-TLB routine what it refuses); misses, misaligned accesses,
    MMIO (no direct TLB entries) and stores into code pages leave the block *before* the
    instruction (no guest state modified yet) through a per-instruction side exit to
    `ml_exec_i`, where the interpreter executes the instruction (faults, MMIO, TLB fill, ...).
  * Templates do all probes before modifying guest registers / flags / memory.
  * Retired-instruction count and the event countdown (R_TICK) are exact: a block of N
    instructions only runs if R_TICK >= N, and every way out of it has subtracted the completed
    instructions from R_TICK (R_RET_LO holds the sum of both while translated code runs).
    What is left when no block fits is interpreted, or, if the platform's clock is not the
    instruction count (OFF4_EARLY), dropped: the event comes early.
  * Guest D0-D7/A0-A7 live in host registers.  N Z V C are evaluated lazily: the kind of the last
    operation (known at compile time inside a block, in register KIND between blocks) and its
    operands in CCD/CCS/CCR; X is XFA < XFB.  R_SR gets them when they are read and at `jx_out`.

Code generation
===============
  Templates are written with the normal hazard-aware assembler (`TemplateAsm`, conservative
  entry state) and embedded as unreachable code in the blob; `em_<name>` routines copy a
  template to the code cache and patch register / immediate / literal / branch fields found by
  instantiating the template twice with different placeholder values.  Code is published with
  the Rule-7 FLUSHC/INVAL sequence before it is first executed.

  The routines translate one instruction at a time; m68k040_jit_opt.py makes the final code of a block.

CMS RAM (owned by the 68040 core)
=================================
  0x00540000..0x0057FFFF  TB: 4096 sets of 4 x {host, vpc, code (0 = not translatable, <0x1000 = hit
                          count, else entry address), page generation}
  0x00580000..0x0059FFFF  J_PAGES: 16384 host pages (host < 64 MiB) x {chunk mask, generation}
  0x005A0000..0x007FFFFF  hot code (block bodies), bump allocated
  0x00800000..0x00852FFF  buffers of the block optimiser (m68k040_jit_opt.py)
  0x00853000..0x0086FFFF  segments of the block being compiled, blocks that span pages (J_XPT)
  0x00870000..0x00AEFFFF  cold code (side exits, split accesses, unpatched exits), bump allocated
  0x00AF0000..0x00AF1FFF  J_HEAT: event counts of first-stage blocks
  0x00C80000..0x00D0FFFF  exact maps of translated halfwords (J_FIDX, J_FINE), behind the fault map of m68k040_hwtlb
  0x00D10000..0x00E7FFFF  more cold code (J_COLD2)
  0x0051E000..0x0051FFFF  jump table
  State block +0x8000..   JIT variables / statistics (OFF_J*)
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE, MASK32, TM5_NOP, _imm
from m68k_stage2_bus import (
    OFF_CFG_FLAGS,
    OFF_EXC_COUNT,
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
    R_OP_SZ,
    R_PC,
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
)
from m68k040_stage2 import (
    OFF_D0,
    OFF4_EARLY,
    OFF4_VBR,
    OFF4_FP0,
    OFF4_FPCR,
    OFF4_FPIAR,
    OFF4_FPSR,
    OFF4_TLB_FLUSHES,
    OFF4_TLB_MISSES,
    OFF4_HWT_N,
    M040_CODE_BASE,
    M040_STATE_BASE,
    R4_IPC,
    R4_UNDO,
    R4_FA,
    R4_FADD,
    R4_FKEY,
    R4_IADD,
    R4_ITAG,
    R4_RADD,
    R4_RTAG,
    R4_SKEY,
    R4_SR0,
    R4_WADD,
    R4_WTAG,
    R4_X0,
    R4_X1,
    M040_TLB_ENTRIES,
    TLB_INVALID,
    M68k040Asm,
    _tlb_lookup,
)
from rv32_stage2_cms import CC_G, CC_GE, CC_L, CC_LE, CC_NS, CC_S
from tm5_jit_common import emit_rule7_publish_loop

# --- CMS RAM map ---
J_TB = 0x00540000
J_TB_ENTRIES = 16384
J_TB_WAYS = 4                           # entries of a set
J_PAGES = 0x00580000
J_PAGES_N = 16384
J_HOST_MAX = J_PAGES_N << 12           # only host pages below 64 MiB are translated
J_HOT = 0x005A0000
J_HOT_END = 0x00800000                 # (behind it the optimiser's buffers: m68k040_jit_opt)
J_COLD = 0x00870000
J_COLD_END = 0x00AF0000
J_SPACE_MARGIN = 0xA000                 # flush when less than this is left in either region
# jump table (_jt_probe): 1024 x {tag, entry address}, indexed by guest PC bits 1..10.  The tag holds
# the other PC bits, the S bit and the soft-TLB generation, so whatever changes the instruction
# mapping (S/U mode, MMU registers, PFLUSH) makes its entries miss; jt_clear empties it whenever
# translations are dropped.
J_JT = 0x0051E000
J_JT_ENTRIES = 1024

# Where the time goes: J_HEAT_N x {host address, PC, events that came due at the head of its first-stage block,
# entry of that block if it is to be replaced}
J_HEAT, J_HEAT_N = 0x00AF0000, 512

JIT_MAX_INSNS = 96                      # instructions of a block (at most 127: the countdown check)
JIT_FIRST_INSNS = 48                    # the same in the first stage: straight on only, too
JIT_HOT_SAMPLES = 32                    # second stage: when events have come due at the block's head this often
JIT_SMALL_INSNS = 24                    # the same if a table of the optimiser was full with more
JIT_UNROLL_INSNS = 48                   # a loop is unrolled up to this many instructions, and up to
JIT_UNROLL = 8                          # this many times
JIT_CALL_INSNS = 72                     # calls are followed up to this place in a block
JIT_DEFAULT_THRESHOLD = 32
JIT_WTAG_CODE = 4                       # W soft-TLB tag bit: page holds translated code
JIT_SMC_LIMIT = 4096                    # stop translating a page after this many SMC invalidations
JIT_XPG_LIMIT = 8                       # ... following other pages' code into it
JIT_SMC_MARK = 4                        # after this many, an instruction that a store changes stays with the interpreter
# Which halfwords of a page are translated, exactly (the chunk masks of J_PAGES are the quick test before it), and which
# of them stores have changed after translation.
J_FIDX = 0x00C80000                     # per host page: address of its two maps (0: none)
J_FINE, J_FINE_N, J_FINE_SZ = 0x00C90000, 1024, 512     # 2048 bits translated, 2048 bits changed
# Debug profile (env M68K040_JIT_PROF, never in normal builds): see emit_jit_prof below
J_PROF = 0x00D10000
J_PROF_N = 32768
# Cold code goes on here when J_COLD is full (the memory from 0xE90000 up is not ours)
J_COLD2 = 0x00D10000 if not os.environ.get("M68K040_JIT_PROF", "").strip() else J_PROF + 16 * J_PROF_N
J_COLD2_END = 0x00E80000
                                        # (until the next full flush)

# Runtime control through the 64-byte boot config flags word (+0x08, OFF_CFG_FLAGS):
CFG_F_JIT_OFF = 1 << 24                 # never compile (dispatcher still runs)
CFG_JIT_THRESH_SHIFT = 16               # bits 16..23: hotness threshold override (0 = default)

# $M68K040_JIT_TIME=1: measurement build.  The TSC time spent in each phase is accumulated in PT_*
# (emit_phase) and shown by the HUD rows T1, T2, CI and C1; jit_calib measures fetch costs at boot.
JIT_TIME = os.environ.get("M68K040_JIT_TIME", "0") not in ("", "0")
# $M68K040_JIT_STATS=1: count exits, lookups and instructions retired in translated code (HUD rows JP,
# JX, JI; Q:JS lines).  Always on in the measurement build, off in the normal one.
JIT_STATS = JIT_TIME or os.environ.get("M68K040_JIT_STATS", "0") not in ("", "0")
PH_JIT, PH_DISP, PH_INTERP, PH_POLL, PH_COMPILE, PH_PUBLISH, PH_CHAIN, PH_WALK, PH_BLIT, PH_HUD = range(10)
N_PHASES = 10
# run-time variants (variable AB), cycled by the HUD at idle: (flags, threshold or None = configured)
AB_NOBLIT, AB_NOCHAIN, AB_ALIGN, AB_PROF, AB_SMALL, AB_PROBE = (1, 4, 8, 32, 64, 128)
AB_MODES = ((0, None), (AB_NOBLIT, None), (0, 0xFFFFFFFF), (AB_NOCHAIN, None), (AB_ALIGN, None),
            (0, 64), (AB_PROF, None), (AB_SMALL, None), (AB_PROBE, None))
AB_ORDER = (0, 6, 8, 7, 1, 2, 3, 4, 5)   # the HUD's order
assert sorted(AB_ORDER) == list(range(len(AB_MODES)))
# AB_SMALL: code cache limited to this many bytes (hot, cold)
SMALL_HOT, SMALL_COLD = 128 << 10, 160 << 10
# AB_PROF: one 32-byte record per block start, in otherwise unused CMS RAM: guest PC, executions, TSC
# cycles, instructions; then, counting only executions that retire as many instructions as the first one
# did (other ways through the block are left out): that number << 16 | fewest cycles, executions, those
# less than 32 cycles above the fewest so far, those at least 512 above.  Linear probing by PC; a block
# compiled again keeps its record.  Cycles run to the next block's entry or to the exit from translated
# code.
PROF_TAB = 0x00B90000
PROF_LOG2 = 13                          # records (record 0: every block that found no free one)
PROF_PROBES = 32
# AB_PROBE: every platform poll times a walk over 32 private lines, 128 bytes apart, just before and
# just after platform_poll: which of the two (translated code or the poll) evicts them, and how far
PROBE_RING = PROF_TAB + (32 << PROF_LOG2)
PROBE_LINES = 32

# The block being compiled: its pieces (start and end PC), and the return addresses of the calls it has followed
J_SEGS, J_SEGS_N = 0x00853000, 32
J_RSTK, J_RSTK_N = 0x00853100, 8
J_XPG = 0x00853800                      # one bit per host page: some block of another page contains code of it
# Blocks that contain code of other pages, one record of 64 bytes each: entry, PC, end, translation-table entry,
# JKEY it was last found valid for, number of other pages, {guest page, host page, generation} x 3, times checked
J_XPT = 0x00854000
J_XPT_N = (J_COLD - J_XPT) // 64
XP_ENTRY, XP_PC, XP_END, XP_TBE, XP_KEY, XP_N, XP_PG = range(0, 28, 4)
XP_PAGES, XP_COUNT = 3, 60
XP_MAX_CHECKS = 1000

from m68k040_hwtlb import HWT_MAP_MAX  # noqa: E402
from m68k040_jit_bench import N_WORDS, emit_jit_bench  # noqa: E402
from m68k040_jit_opt import J_IR, J_IR_LIMIT, OP_BSW16, OP_BSW16Z, OP_BSW32, SIDE_EXIT, emit_jit_opt  # noqa: E402

# --- JIT variables in the CPU state block ---
_JV_NAMES = (
    "HOT", "COLD", "COLD_END", "COLD1", "THRESH", "BHOST", "PGHOST", "BSTART", "CSTART", "BVPC", "SAVSP",
    "S_JH", "S_JC", "S_KIND", "S_TKD", "S_KREG", "S_HOST", "S_NPC",
    "PEND_N", "PEND_R0", "PEND_I0", "PEND_R1", "PEND_I1",
    "LA_JH", "LA_BASE", "LA_D", "XV_USED", "WVAL",
    "EA_SZ", "EA_OUT", "EA_BASE", "EA_CONST", "EA_CHK", "EA_AN", "FORCE",
    "FX", "FX_X", "FX_OD",
    "OP", "SZ", "SRC", "DST", "IMMV", "SK", "SV", "DK", "DV", "DN", "AN", "TGT", "CC",
    "SAVE0", "SAVE1", "SAVE2", "SAVE3", "PROA",
    "FP_ACT", "FP_CW", "FP_RM", "FP_WM", "FP_LAST", "FP_IAR", "FP_STUB", "FP_PATCH",
    "JO_NOW",             # block optimiser: time stamp
    "JLIM", "UN_LEFT", "FOLLOW", "SEG_H", "SEG_PC", "SEG_N", "RS_N", "EA_ISC", "EA_CV", "RMW", "XP", "XP_USED", "XP_STALE", "FINE_N", "MARKS", "TBE", "PRED", "FIRST",
    "EARLY_AT",           # instructions retired at the last event that came before the countdown had ended
    "CK_R", "CK_V",       # last MOVEQ: data register (-1: none) known to hold the constant CK_V
    "ST_BLOCKS", "ST_INSNS", "ST_FLUSHES", "ST_SMC", "ST_NOJIT", "ST_WFLUSH", "ST_COMPILES", "ST_GBAIL", "ST_CHAIN", "ST_HOT",
    # run-time counters: JENT = R_RET_LO when translated code was last entered / left; JRET =
    # instructions retired in translated code; XC = exits with an unpatched chain slot, XM = target not
    # in the jump table, XI = side exits (JIT_STATS builds only)
    "JENT", "ST_JRET", "ST_XC", "ST_XM", "ST_XI", "ST_ENTER", "ST_LOOK",
    # why instructions are interpreted: XU = untranslatable instruction looked up, XN = not hot yet
    # (counting); DV = device (MMIO) accesses, MA = odd-address word/long accesses (all of them,
    # whoever ran the instruction; soft-TLB fills are OFF4_TLB_MISSES)
    "ST_XU", "ST_XN", "ST_DV", "ST_MA",
    *(f"ST_BL{i:X}" for i in range(16)),
    # screen blit: nonzero = some VD_TAB word is set / a page was entered at two soft-TLB indices
    "VD_ANY", "VD_MULTI",
    "ST_JOFAIL",          # blocks given up because a table of the optimiser was full
    "ST_JOAGAIN",         # attempts with values reused over shorter distances
    "ST_HWDIV",           # stores into pages with translations that the hardware TLB diverted
    # TSC at the last phase switch, address of the current phase's accumulator, accumulators,
    # phase to return to (nested phases), calibration result
    *(("PT_LAST", "PT_CUR", *(f"PT_{i}" for i in range(N_PHASES)),
       *(f"PT_S{i}" for i in range(N_PHASES)), "PT_CAL", "PT_CAL2", "PT_LINES",
       "AB", "THRESH0", "PR_SLOT", "PR_RET", "PR_CYC", "PR_INS", "PB_IN", "PB_OUT", "PB_N",
       "RP_ON", "RP_I", "RP_PC", "RP_N", "RP_SP", "RP_ENT", "RP_K", "RP_REPS", "RP_HALF", "RP_SUM", "RP_T0",
       *(f"BN_{i}" for i in range(N_WORDS)))
      if JIT_TIME else ()),
)
VD_TAB_OFF = 0xC000    # state block: one word per 4 KiB page of VRAM (1024): 0, or 1 + the W soft-TLB
                       # offset through which the page may have been written since the last blit
J_VARS_OFF = 0x8000    # state block offset (+0x1000.. is the IDE sector buffer, OFF_IDE_BUF)
OFF_J = {n: J_VARS_OFF + 4 * i for i, n in enumerate(_JV_NAMES)}
assert OFF_J[_JV_NAMES[-1]] < VD_TAB_OFF

# --- Translated-code register map ---
# guest D0-D5 -> r32-r37, D6/D7 -> r48/r49, A0-A7 -> r50-r57 (gh(n) = 32 + n + (n >= 6) * 10)
XA, XB, XH, XI, XV, XW = 26, 27, 28, 29, 30, 38   # addresses, host addresses, values
CCD, CCS, CCR = 39, 40, 61                         # lazy CCR: dst, src, result (pre-shifted)
# Live from block to block, only while translated code runs (registers the interpreter uses within one
# instruction): KIND = what NZVC are to be computed from (K_*; K_NONE: R_SR holds them); X = XFA < XFB
# (unsigned; R_SR's X is stale); JKEY = R4_SKEY >> 1, for the jump table.  R_RET_LO holds retired
# instructions + R_TICK (constant), so only R_TICK changes.  R_PC is stale.
KIND, XFA, XFB, JKEY = R4_SR0, R4_X0, R4_X1, R4_FA
BSWAP = R4_UNDO                                    # 0x00FF00FF while translated code runs, 0 outside
# arguments of the store routines jm_ss*: value (as it goes to memory), address, molecule to redirect
SS_VAL, SS_ADDR, SS_MOL = 0, R4_IPC, R_PC
SS_STUB_CALL = 16         # in a store stub: from its second molecule to the one after the call
_PLACEHOLDER_VALUES = {26, 27, 28, 29, 30, 38, 63, *range(32, 38), *range(48, 58)}


def gh(n: int) -> int:
    return 32 + n + (10 if n >= 6 else 0)


# Lazy flag kinds (compile-time)
K_NONE, K_LOGIC, K_ADD, K_SUB, K_CMP = 0, 1, 2, 3, 4
K_DYN = 6          # whatever the register KIND says (at the start of a block)
K_BIT = 5          # pseudo kind for jc_alu: materialise flags into R_SR, then the op edits Z
# Shifts and rotates by a constant: N Z from CCR.  SHF: C = X (the shift sets XFA, XFB itself), V = 0;
# ASL: the same, V = (CCD != CCS); ROT: C = bit 31 of CCS, V = 0, X unchanged.
K_SHF, K_ASL, K_ROT = 7, 8, 9

# --- Compiler registers (live only while `jit_compile` runs) ---
C_JH = R_M0      # hot cursor (also the emitters' output cursor)
C_JC = R_M1      # cold cursor
C_PC = R_M2      # vpc of the instruction being compiled
C_HOST = R_M3    # host address of the next instruction word
C_NPC = R_M4     # vpc of the next instruction word
C_N = R_M5       # instructions already in the block
C_KIND = R_F0    # lazy flag kind
C_TKD = R_F1     # instructions already subtracted from R_TICK on the hot path
C_KREG = R_F2    # the kind that register KIND (and for ADD / SUB XFA, XFB) holds already; 0xFF: none
C_STUB = R_F3    # side-exit stub of the current instruction (0 = none yet)
C_OP = R_INSN    # opcode word
C_X = R_OP_SZ    # scratch preserved across emitters
C_Y = R_EA_VAL
C_Z = 61
QREGS = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_EA_ADDR, R_EA_KIND)   # emitter parameters


class Rg(int):
    """Template argument taken from a register at compile time (vs an int constant)."""


# =============================================================================
# Template assembler
# =============================================================================


class _AnyReg:
    """Hazard-list sentinel equal to every register (conservative template entry state)."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = object.__hash__


ANY_REG = _AnyReg()
PH_BASE = 0      # placeholder register value in the stored template
PH_ALT = 25      # placeholder value in the field-discovery instance (never used by templates)


class _PhReg:
    """All register placeholders alias each other for hazard tracking."""

    def __eq__(self, other: object) -> bool:
        return other is self or (isinstance(other, int) and other in (PH_BASE, PH_ALT))

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    __hash__ = object.__hash__


PH_REG = _PhReg()


class TemplateAsm(M68k040Asm):
    """Assembler for relocatable code templates: entry assumes every register was just written
    and two RAM stores are in flight; all register placeholders alias each other."""

    def __init__(self) -> None:
        super().__init__()
        self._recent_writes = [ANY_REG, ANY_REG]
        self._recent_loads = [None, None]
        self._recent_cms_stores = [True, True]

    def _record_write(self, reg, *, is_load: bool = False, is_cms_store: bool = False) -> None:  # type: ignore[override]
        if isinstance(reg, int) and not isinstance(reg, bool) and reg in (PH_BASE, PH_ALT):
            reg = PH_REG
        super()._record_write(reg, is_load=is_load, is_cms_store=is_cms_store)

    def call(self, label: str, *, commit: bool | None = None) -> None:
        super().call(label, commit=commit)
        self._unknown()

    def call_alu0(self, label: str, atom: int) -> None:
        """{call label | atom}: for routines that expect results and stores in flight (PackAsm)."""
        self._patches.append((self._br_alu0_raw(0x82000000, atom), 0x82000000, label))
        self._unknown()

    def _unknown(self) -> None:
        self._recent_writes = [ANY_REG, ANY_REG]
        self._recent_loads = [None, None]
        self._recent_cms_stores = [True, True]

    def drain(self) -> None:
        while any(r is not None for r in self._recent_loads[-self.load_delay:]):
            self.nop()


class Template:
    def __init__(self, name: str, params: list[tuple[str, str]], body, raw: bool = False) -> None:
        self.name = name
        self.params = params
        self.body = body
        self.raw = raw                   # only for the optimiser, which schedules it: no delays
        self.code = b""
        self.nmol = 0
        self.addr = 0
        self.patches: list[tuple] = []   # (kind, word_index, extra, param_index)
        self.relocs: list[int] = []
        self.ext: dict[str, tuple[int, int]] = {}   # external branch label -> (word_index, prefix)


TEMPLATES: dict[str, Template] = {}
_PARAM_ALT = {"r": PH_ALT, "i": 0x55, "s": 0x15, "l": 0x5A5A5A5A}


def _instance(t: Template, alt: str | None) -> TemplateAsm:
    ta = TemplateAsm()
    if t.raw:
        ta.lsu_delay = ta.load_delay = ta.st_cms_delay = 0
    vals = {}
    for n, k in t.params:
        if k in ("b", "w"):
            vals[n] = f"__ph_{n}"
        elif k == "r":
            vals[n] = PH_ALT if n == alt else PH_BASE
        else:
            vals[n] = _PARAM_ALT[k] if n == alt else 0
    t.body(ta, SimpleNamespace(**vals))
    if not t.raw:
        ta.drain()
    return ta


def _build_template(t: Template) -> TemplateAsm:
    t.patches, t.relocs, t.ext = [], [], {}    # (several builds in one process)
    base = _instance(t, None)
    words = [int.from_bytes(base.code[i:i + 4], "little") for i in range(0, len(base.code), 4)]
    for pi, (n, k) in enumerate(t.params):
        if k in ("b", "w"):
            hits = [(off, pre) for off, pre, lbl in base._patches if lbl == f"__ph_{n}"]
            assert hits, f"template {t.name}: branch placeholder {n} unused"
            for off, pre in hits:
                t.patches.append((k, off // 4, pre, pi))
            continue
        alt = _instance(t, n)
        assert len(alt.code) == len(base.code), f"template {t.name}: placeholder {n} changes length"
        found = False
        for w in range(len(words)):
            wa = int.from_bytes(alt.code[4 * w:4 * w + 4], "little")
            x = wa ^ words[w]
            if not x:
                continue
            found = True
            if k == "r":
                for sh in (14, 8, 2):
                    if ((x >> sh) & 63) == PH_ALT:
                        t.patches.append(("r", w, sh, pi))
                        x &= ~(63 << sh)
                assert x == 0, f"template {t.name}: odd register diff {wa ^ words[w]:#x} for {n}"
            elif k in ("i", "s"):
                assert x == _PARAM_ALT[k], f"template {t.name}: odd imm diff {x:#x} for {n}"
                t.patches.append(("i", w, 0, pi))
            else:
                assert x == 0x5A5A5A5A and (w & 1) == 0, f"template {t.name}: odd literal diff for {n}"
                t.patches.append(("l", w, 0, pi))
        assert found, f"template {t.name}: placeholder {n} unused"
    for off, pre, lbl in base._patches:
        if lbl in base._labels:
            t.relocs.append(off // 4)
        elif not lbl.startswith("__ph_"):
            t.ext[lbl] = (off // 4, pre)
    t.code = bytes(base.code)
    t.nmol = len(t.code) // 8
    return base


def template(name: str, params: str = "", *, raw: bool = False):
    """Decorator: register a template. `params` = "r:d r:s i:n l:v b:t w:br" (kinds: register,
    imm8, shift count 0..31, 32-bit literal, branch target (prefix from the template), full branch word)."""
    plist = []
    for p in params.split():
        k, n = p.split(":")
        assert k in ("r", "i", "s", "l", "b", "w")
        plist.append((n, k))
    assert len(plist) <= len(QREGS)

    def deco(fn):
        assert TEMPLATES.get(name) is None or TEMPLATES[name].body.__code__ is fn.__code__, f"template {name} twice"
        TEMPLATES[name] = Template(name, plist, fn, raw)
        return fn

    return deco


# =============================================================================
# Templates
# =============================================================================

_SH = {1: 24, 2: 16, 4: 0}
_MSK = {1: 0xFF, 2: 0xFFFF}


def _merge(a: M68k040Asm, d: int, v: int, z: int) -> None:
    """d.low(z) = v (v already masked to z bytes)."""
    a.andl(R_V3, d, (~_MSK[z]) & MASK32)
    a.or_(d, R_V3, v)


def _addi(d: int, x: int, n: int) -> int:
    """ALU0 atom of `addi d, x, n`."""
    return _imm(0x103, d, x, n)


def _emit_traps(a: M68k040Asm) -> None:
    """jx_aline, jx_rte: R_PC = an A-line instruction or RTE that ends a block, already counted in R_TICK.  Mac OS
    calls the system with the one and returns with the other.  They do the usual case with the guest registers in
    place: supervisor mode, no trace, the frame in one page that the soft TLB knows (and without translations, if it
    is written), RTE from format $0 to the same mode and interrupt mask.  Everything is checked before anything
    is written; the interpreter does the rest.  jx_aline wants NZVC and X in R_SR."""
    from m68k040_pack import PackAsm

    p = PackAsm(a)
    H = R_TMP

    def probe(addr: int, last: int, tag: int, add: int) -> None:
        """H = host address of `addr` (even, `addr` + `last` + 1 on the same page), or to the interpreter"""
        p.shri(R_V2, addr, 10)
        p.addi(R_V1, addr, last)
        p.andl(R_V2, R_V2, 0x3FFC)
        p.add(R_V3, R_V2, add)
        p.add(R_V2, R_V2, tag)
        p.andl(R_V1, R_V1, 0xFFFFF001)
        p.or_(R_V1, R_V1, R4_SKEY)
        p.ld32_cms(R_V0, R_V3)
        p.ld32_cms(R_V3, R_V2)
        p.add(H, addr, R_V0)
        p.cmp(R_V3, R_V1)

    def swap32(d: int, x: int, t1: int, t2: int) -> None:
        p.roli(t1, x, 8)
        p.and_(t2, x, BSWAP)
        p.and_(t1, t1, BSWAP)
        p.roli(t2, t2, 24)
        p.or_(d, t1, t2)

    p.entry("jx_aline")
    p.testl(R_SR, 0x2000)
    p.br_cc(CC_E, "jxt_int", ext=True)
    p.addi(XA, gh(15), -8)
    probe(XA, 6, R4_WTAG, R4_WADD)
    p.br_cc(CC_NE, "jxt_int", ext=True)
    p.mov(XI, H)
    p.addl(R_V5, R_STATE, OFF4_VBR)
    p.ld32_cms(XB, R_V5)
    p.addi(XB, XB, 4 * 10)
    p.testi(XB, 3)
    p.br_cc(CC_NE, "jxt_int", ext=True)
    probe(XB, 2, R4_RTAG, R4_RADD)
    p.br_cc(CC_NE, "jxt_int", ext=True)
    p.ld32_phys(R_V0, H)
    swap32(XV, R_V0, R_V4, R_V5)
    p.testi(XV, 1)
    p.br_cc(CC_NE, "jxt_int", ext=True)
    p.addl(R_V5, R_STATE, OFF_EXC_COUNT)
    p.ld32_cms(R_V4, R_V5)
    p.addi(R_V4, R_V4, 1)
    p.st32_cms(R_V5, R_V4)
    p.mov(gh(15), XA)
    p.addi(KIND, 63, K_NONE)
    p.testi(XI, 2)
    p.shli(R_V0, R_SR, 16)
    p.shri(R_V1, R_PC, 16)
    p.br_cc(CC_NE, "jxa_2")
    p.or_(R_V0, R_V0, R_V1)                # SR | PC, high half
    p.shli(R_V1, R_PC, 16)
    p.ori(R_V1, R_V1, 4 * 10)              # PC, low half | format 0, vector 10
    swap32(R_V0, R_V0, R_V2, R_V3)
    swap32(R_V1, R_V1, R_V2, R_V3)
    p.addi(R_V4, XI, 4)
    p.st32_guest(XI, R_V0)
    p.st32_guest(R_V4, R_V1)
    p.mov(R_PC, XV)
    p.br("jx_look", ext=True)
    p.label("jxa_2")                       # (naturally aligned accesses only)
    swap32(R_V0, R_V0, R_V2, R_V3)
    swap32(R_V1, R_PC, R_V2, R_V3)
    p.movl(R_V2, 4 * 10 << 8)
    p.addi(R_V4, XI, 2)
    p.addi(R_V5, XI, 6)
    p.st16_guest(XI, R_V0)
    p.st32_guest(R_V4, R_V1)
    p.st16_guest(R_V5, R_V2)
    p.mov(R_PC, XV)
    p.br("jx_look", ext=True)

    p.entry("jx_rte")
    p.testl(R_SR, 0x2000)
    p.br_cc(CC_E, "jxt_int", ext=True)
    probe(gh(15), 6, R4_RTAG, R4_RADD)
    p.br_cc(CC_NE, "jxt_int", ext=True)
    p.testi(H, 2)
    p.addi(R_V4, H, 4)
    p.br_cc(CC_NE, "jxr_2")
    p.ld32_phys(R_V0, H)
    p.ld32_phys(R_V1, R_V4)
    swap32(R_V0, R_V0, R_V2, R_V3)
    swap32(R_V1, R_V1, R_V2, R_V3)
    p.shli(XV, R_V0, 16)
    p.shri(R_V2, R_V1, 16)
    p.shri(R_V0, R_V0, 16)
    p.or_(XV, XV, R_V2)                    # XV = PC, V0 = SR, V1 = format | vector (bits 15..0)
    p.br("jxr_go")
    p.label("jxr_2")
    p.addi(R_V5, H, 2)
    p.addi(R_V4, H, 6)
    p.ld16_raw(R_V0, H)
    p.ld32_phys(XV, R_V5)
    p.ld16_raw(R_V1, R_V4)
    p.andl(R_V0, R_V0, 0xFFFF)             # (silicon: the loads leave bits 31..16 as they were)
    p.andl(R_V1, R_V1, 0xFFFF)
    swap32(XV, XV, R_V2, R_V3)
    p.roli(R_V0, R_V0, 16)
    p.roli(R_V1, R_V1, 16)
    swap32(R_V0, R_V0, R_V2, R_V3)
    swap32(R_V1, R_V1, R_V2, R_V3)
    p.label("jxr_go")
    p.xor(R_V2, R_V0, R_SR)
    p.andl(R_V3, R_V0, 0xC000)
    p.andl(R_V2, R_V2, 0x3700)             # S, M, interrupt mask: must stay
    p.andl(R_V1, R_V1, 0xF000)
    p.or_(R_V2, R_V2, R_V3)
    p.andi(R_V3, XV, 1)
    p.or_(R_V2, R_V2, R_V1)
    p.or_(R_V2, R_V2, R_V3)
    p.cmpi(R_V2, 0)
    p.br_cc(CC_NE, "jxt_int", ext=True)
    p.andl(R_SR, R_V0, 0xF71F)
    p.addi(gh(15), gh(15), 8)
    p.addi(KIND, 63, K_NONE)
    p.addi(XFA, 63, 0)
    p.shri(XFB, R_V0, 4)
    p.andi(XFB, XFB, 1)
    p.mov(R_PC, XV)
    p.br("jx_look", ext=True)
    p.finish()
    a.label("jxt_int")
    a.addi(R_TICK, R_TICK, 1)
    a.br("jx_int")


def _emit_bitfields(a: M68k040Asm) -> None:
    """Bit fields.  XB = offset (any value), XH = width (the lowest 5 bits, 0 = 32), fields are handled at the left end
    of a register.

      jm_bfr    XA = address: XV = the field; "not equal" if the interpreter has to do it
      jm_bfrd   XV = register: XV = the field
      jm_bfw    the same address: the field becomes (field & XI) ^ (XV at the right end); XV = the new one, XI = the old
      jm_bfwd   the same for register XA
    All: XB = 32 - width.  In memory they read (and write back) the two aligned words the field can reach, which have to
    be on one page that the soft TLB knows; for writing, one without translations."""
    from m68k040_pack import PackAsm

    p = PackAsm(a)
    H = XA                                 # (variable shifts use R_TMP)

    def swap32(d: int, x: int, t1: int, t2: int) -> None:
        p.roli(t1, x, 8)
        p.and_(t2, x, BSWAP)
        p.and_(t1, t1, BSWAP)
        p.roli(t2, t2, 24)
        p.or_(d, t1, t2)

    def new_field() -> None:
        """V2 = mask, V3 = old field -> XI = old, XV = new"""
        p.and_(R_V3, R_V3, R_V2)
        p.sll(XV, XV, XH)
        p.and_(R_V4, R_V3, XI)
        p.mov(XI, R_V3)
        p.xor(XV, XV, R_V4)

    for name, tag, add in (("bfr", R4_RTAG, R4_RADD), ("bfw", R4_WTAG, R4_WADD)):
        no = f"jm_{name}_no"
        p.entry(f"jm_{name}")
        p.srai(R_V0, XB, 3)
        p.addi(XH, XH, -1)
        p.add(XA, XA, R_V0)                # first byte
        p.andi(XB, XB, 7)
        p.xori(XH, XH, 31)
        p.andi(XH, XH, 31)                 # 31 - ((width - 1) & 31)
        p.shri(R_V2, XA, 10)
        p.andl(R_V5, XA, 0xFFC)
        p.andl(R_V2, R_V2, 0x3FFC)
        p.andl(R_V1, XA, 0xFFFFF000)
        p.add(R_V3, R_V2, add)
        p.add(R_V2, R_V2, tag)
        p.or_(R_V1, R_V1, R4_SKEY)
        p.ld32_cms(R_V0, R_V3)
        p.ld32_cms(R_V4, R_V2)
        p.cmpl(R_V5, 0xFFC)                # the second word is on the next page
        p.br_cc(CC_E, no)
        p.add(H, XA, R_V0)
        p.cmp(R_V4, R_V1)
        p.br_cc(CC_NE, no)
        p.andi(R_V2, H, 3)
        p.andl(H, H, 0xFFFFFFFC)
        p.shli(R_V2, R_V2, 3)
        p.addi(R_V3, H, 4)
        p.add(XB, XB, R_V2)                # 0..31: the field begins there in V0:V1
        p.ld32_phys(R_V0, H)
        p.ld32_phys(R_V1, R_V3)
        swap32(R_V0, R_V0, R_V4, R_V5)
        swap32(R_V1, R_V1, R_V4, R_V5)
        p.xori(R_V5, XB, 31)
        p.sll(R_V3, R_V0, XB)
        p.shri(R_V4, R_V1, 1)
        p.srl(R_V4, R_V4, R_V5)
        p.or_(R_V3, R_V3, R_V4)
        if name == "bfr":
            p.srl(XV, R_V3, XH)
            p.sll(XV, XV, XH)
        else:
            p.addi(R_V2, 63, -1)
            p.sll(R_V2, R_V2, XH)
            new_field()
            for w, src in ((R_V0, R_V2), (R_V0, XV), (R_V1, R_V2), (R_V1, XV)):
                if w == R_V0:
                    p.srl(R_V4, src, XB)
                else:
                    p.shli(R_V4, src, 1)
                    p.sll(R_V4, R_V4, R_V5)
                (p.andn if src == R_V2 else p.or_)(w, w, R_V4)
            swap32(R_V0, R_V0, R_V3, R_V4)
            swap32(R_V1, R_V1, R_V3, R_V4)
            p.addi(R_V3, H, 4)
            p.st32_guest(H, R_V0)
            p.st32_guest(R_V3, R_V1)
        p.mov(XB, XH)
        p.cmp(63, 63)
        p.ret()
        p.label(no)
        p.cmpi(63, 1)
        p.ret()

    for name, reg in (("bfrd", XV), ("bfwd", XA)):
        p.entry(f"jm_{name}")
        p.addi(XH, XH, -1)
        p.andi(XB, XB, 31)
        p.xori(XH, XH, 31)
        p.xori(R_V5, XB, 31)
        p.andi(XH, XH, 31)
        p.sll(R_V3, reg, XB)               # the field to the left end
        p.shri(R_V4, reg, 1)
        p.srl(R_V4, R_V4, R_V5)
        p.or_(R_V3, R_V3, R_V4)
        if name == "bfrd":
            p.srl(XV, R_V3, XH)
            p.sll(XV, XV, XH)
        else:
            p.mov(R_V0, R_V3)
            p.addi(R_V2, 63, -1)
            p.sll(R_V2, R_V2, XH)
            new_field()
            p.andn(R_V0, R_V0, R_V2)
            p.or_(R_V0, R_V0, XV)
            p.srl(XA, R_V0, XB)            # and back
            p.shli(R_V4, R_V0, 1)
            p.sll(R_V4, R_V4, R_V5)
            p.or_(XA, XA, R_V4)
        p.mov(XB, XH)
        p.ret()
    p.finish()


def _x_to_sr(a: M68k040Asm) -> None:
    """R_SR.X = XFA < XFB (clobbers V0)."""
    skip = a.uid("xsr")
    a.ori(R_SR, R_SR, 0x10)
    a.cmp(XFA, XFB)
    a.br_cc(CC_B, skip)
    a.andl(R_SR, R_SR, 0xFFFFFFEF)
    a.label(skip)


def _define_templates() -> None:
    if TEMPLATES:
        return

    # ---- block entry / exits ----
    # n is patched in when the block is complete
    @template("pro", "i:n b:x")
    def _(a, p):
        a.cmpi(R_TICK, p.n)
        a.br_cc(CC_L, p.x)

    @template("slow", "l:pc")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.br("jx_slow")

    @template("slow1", "l:pc")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.br("jx_slow1")

    if JIT_TIME:
        @template("profe", "l:s")
        def _(a, p):
            a.movl(R_V4, p.s)
            a.call("jprof_enter")

    @template("tick", "i:n")
    def _(a, p):
        a.addi(R_TICK, R_TICK, p.n)

    @template("kset", "i:k")
    def _(a, p):
        a.addi(KIND, 63, p.k)

    @template("kadd")                      # X of an ADD: result < source
    def _(a, p):
        a.mov(XFA, CCR)
        a.mov(XFB, CCS)

    @template("ksub")                      # X of a SUB: destination < source
    def _(a, p):
        a.mov(XFA, CCD)
        a.mov(XFB, CCS)

    @template("xin")                       # X from R_SR
    def _(a, p):
        a.shri(XFB, R_SR, 4)
        a.andi(XFB, XFB, 1)
        a.addi(XFA, 63, 0)

    @template("xout")                      # X to R_SR
    def _(a, p):
        a.call("jm_xout")

    # side exit: the interpreter executes the instruction at pc
    @template("ex", "l:pc i:nt")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.addi(R_TICK, R_TICK, p.nt)
        a.br("jx_int")

    # constant target on another page; computed target
    @template("exm", "l:pc")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.br("jx_look")

    @template("exd", "r:s")
    def _(a, p):
        a.br_alu0("jx_look", _addi(R_PC, p.s, 0))

    # an A-line instruction or RTE at pc
    @template("trap", "l:pc b:t")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.br(p.t)

    # on to another page: its mapping and its code are those of compile time if the soft TLB is
    @template("xpg", "l:key b:x")
    def _(a, p):
        a.cmpl(JKEY, p.key)
        a.br_cc(CC_NE, p.x)

    @template("xpx", "l:pc l:rec")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.movl(R_V4, p.rec)
        a.br("jx_xpg")

    # return to a known address (XV: the one that was on the stack)
    @template("rtsp", "l:pc b:x", raw=True)
    def _(a, p):
        a.cmpl(XV, p.pc)
        a._patches.append((a._br_alu0_raw((5 << 29) | (CC_NE << 25), _addi(R_PC, XV, 0)), (5 << 29) | (CC_NE << 25), p.x))

    # chained exit to a block on the same page: the branch at `slot` comes here until jx_chain
    # patches it to the target's entry
    @template("ch", "l:pc l:slot")
    def _(a, p):
        a.movl(R_PC, p.pc)
        a.movl(R_V4, p.slot)
        a.br("jx_out")

    @template("jmp", "b:t")
    def _(a, p):
        a.br(p.t)

    for kname in ("logic", "add", "sub", "cmp", "shf", "asl", "rot"):
        @template(f"m{kname}")
        def _(a, p, kname=kname):
            a.call(f"jm_{kname}")

    @template("mdyn")
    def _(a, p):
        a.call("jm_dyn")

    # ---- moves / constants / address arithmetic ----
    @template("mov", "r:d r:s")
    def _(a, p):
        a.mov(p.d, p.s)

    @template("li", "r:d l:v")
    def _(a, p):
        a.movl(p.d, p.v)

    @template("addi", "r:d r:s i:n")
    def _(a, p):
        a.addi(p.d, p.s, p.n)

    @template("addl", "r:d r:s l:v")
    def _(a, p):
        a.addl(p.d, p.s, p.v)

    for sc in range(4):
        @template(f"idxw{sc}", "r:d r:s r:x l:v")
        def _(a, p, sc=sc):
            a.sext16(R_V5, p.x)
            a.shladd(R_V5, R_V5, p.s, sc) if sc else a.add(R_V5, R_V5, p.s)
            a.addl(p.d, R_V5, p.v)

        @template(f"idxl{sc}", "r:d r:s r:x l:v")
        def _(a, p, sc=sc):
            a.shladd(R_V5, p.x, p.s, sc) if sc else a.add(R_V5, p.x, p.s)
            a.addl(p.d, R_V5, p.v)

    @template("sxb", "r:d r:s")
    def _(a, p):
        a.sext8(p.d, p.s)

    @template("sxw", "r:d r:s")
    def _(a, p):
        a.sext16(p.d, p.s)

    # ---- guest memory: hardware-TLB accesses.  The branch right after one is not executed: it names the side
    # exit for an access that the TLB refuses (m68k040_jit_opt makes a stub of it).  Everything a template
    # writes before it is scratch.
    def _mem(a, rtn, atom, x):
        a.call_alu0(rtn, atom)
        a.br_cc(CC_NE, x)

    def _bswap(a, d, x, z):                             # (z = 2: only bits 15..0 of d); one operation until
        a.alu0((OP_BSW32 if z == 4 else OP_BSW16) << 20 | d << 14 | x << 8 | 63 << 2)   # the optimiser expands it

    for z in (1, 2, 4):
        @template(f"rd{z}", "r:a i:n b:x", raw=True)    # XV = [a + n]
        def _(a, p, z=z):
            a.addi(XA, p.a, p.n)
            {1: a.ld8_guest_va, 2: a.ld16_guest_va, 4: a.ld32_guest_va}[z](XV, XA)
            a.br_cc(CC_NE, p.x)
            if z == 4:
                _bswap(a, XV, XV, 4)
            elif z == 2:                                # (silicon: the load leaves bits 31..16 as they were)
                a.alu0(OP_BSW16Z << 20 | XV << 14 | XV << 8 | 63 << 2)
            else:
                a.andl(XV, XV, 0xFF)

        def _wr(a, addr, n, v, x, z):
            if z > 1:
                _bswap(a, R_V5, v, z)
            a.addi(XA, addr, n)
            {1: a.st8_guest_va, 2: a.st16_guest_va, 4: a.st32_guest_va}[z](XA, R_V5 if z > 1 else v)
            a.br_cc(CC_NE, x)

        @template(f"wr{z}", "r:a i:n b:x", raw=True)    # [a + n] = XV
        def _(a, p, z=z, _wr=_wr):
            _wr(a, p.a, p.n, XV, p.x, z)

        @template(f"wr{z}v", "r:a i:n b:x r:s", raw=True)   # [a + n] = s
        def _(a, p, z=z, _wr=_wr):
            _wr(a, p.a, p.n, p.s, p.x, z)

        @template(f"sth{z}")                            # [XI] = XV
        def _(a, p, z=z):
            a.call(f"jm_shp{z}")

    @template("pop4", "b:x", raw=True)                  # XV = (A7)+
    def _(a, p):
        a.ld32_guest_va(XV, gh(15))
        a.br_cc(CC_NE, p.x)
        a.addi(gh(15), gh(15), 4)
        _bswap(a, XV, XV, 4)

    @template("push4", "r:s b:x", raw=True)             # -(A7) = s
    def _(a, p):
        _bswap(a, R_V5, p.s, 4)
        a.addi(XA, gh(15), -4)
        a.st32_guest_va(XA, R_V5)
        a.br_cc(CC_NE, p.x)
        a.mov(gh(15), XA)

    @template("push4i", "l:v b:x", raw=True)            # -(A7) = v (given byte-swapped)
    def _(a, p):
        a.movl(R_V5, p.v)
        a.addi(XA, gh(15), -4)
        a.st32_guest_va(XA, R_V5)
        a.br_cc(CC_NE, p.x)
        a.mov(gh(15), XA)

    # XI = host address of a + n, for b + 2 bytes (b even, one page); b unused for one byte
    for k in ("prn", "pwn", "pw1"):
        @template(k, "r:a i:n i:b b:x")
        def _(a, p, k=k):
            a.addi(XA, p.a, p.n)                        # (first: a may be XB)
            _mem(a, f"jm_{k}", _addi(XB, 63, p.b), p.x)

    for z in (2, 4):                                    # MOVEM: one register, XI += z
        @template(f"shpv{z}", "r:s")
        def _(a, p, z=z):
            a.call_alu0(f"jm_shp{z}", _addi(XV, p.s, 0))

        @template(f"lhpv{z}", "r:d")
        def _(a, p, z=z):
            a.call(f"jm_lhp{z}")
            if z == 2:
                a.sext16(p.d, XV)
            else:
                a.mov(p.d, XV)

    # ---- data register merges ----
    for z in (1, 2):
        @template(f"mg{z}", "r:d r:s")
        def _(a, p, z=z):
            a.andl(R_V5, p.s, _MSK[z])
            _merge(a, p.d, R_V5, z)

    # ---- flag-setting ALU ops (d = destination, s = source), per size ----
    for z in (1, 2, 4):
        sh = _SH[z]

        @template(f"add{z}", "r:d r:s")
        def _(a, p, z=z, sh=sh):           # (CCD = CCR - CCS)
            if z == 4:
                a.mov(CCS, p.s)
                a.add(p.d, p.d, p.s)
                a.mov(CCR, p.d)
            else:
                a.shli(R_V5, p.d, sh)
                a.shli(CCS, p.s, sh)
                a.add(CCR, R_V5, CCS)
                a.shri(R_V5, CCR, sh)
                _merge(a, p.d, R_V5, z)

        @template(f"sub{z}", "r:d r:s")
        def _(a, p, z=z, sh=sh):
            if z == 4:
                a.mov(CCS, p.s)
                a.sub(p.d, p.d, p.s)
                a.add(CCD, p.d, CCS)       # (the optimiser can compute that at the exits; s may be d)
                a.mov(CCR, p.d)
            else:
                a.shli(CCD, p.d, sh)
                a.shli(CCS, p.s, sh)
                a.sub(CCR, CCD, CCS)
                a.shri(R_V5, CCR, sh)
                _merge(a, p.d, R_V5, z)

        @template(f"cmp{z}", "r:d r:s")
        def _(a, p, z=z, sh=sh):
            if z == 4:
                a.mov(CCD, p.d)
                a.mov(CCS, p.s)
            else:
                a.shli(CCD, p.d, sh)
                a.shli(CCS, p.s, sh)
            a.sub(CCR, CCD, CCS)

        for opn, emit in (("and", M68k040Asm.and_), ("or", M68k040Asm.or_), ("eor", M68k040Asm.xor)):
            @template(f"{opn}{z}", "r:d r:s")
            def _(a, p, z=z, sh=sh, emit=emit):
                if z == 4:
                    emit(a, p.d, p.d, p.s)
                    a.mov(CCR, p.d)
                else:
                    emit(a, R_V5, p.d, p.s)
                    a.andl(R_V5, R_V5, _MSK[z])
                    _merge(a, p.d, R_V5, z)
                    a.shli(CCR, R_V5, sh)

        @template(f"tst{z}", "r:s")
        def _(a, p, z=z, sh=sh):
            if z == 4:
                a.mov(CCR, p.s)
            else:
                a.shli(CCR, p.s, sh)

        @template(f"neg{z}", "r:d")
        def _(a, p, z=z, sh=sh):
            a.addi(CCD, 63, 0)
            if z == 4:
                a.sub(p.d, 63, p.d)
                a.sub(CCS, 63, p.d)
                a.mov(CCR, p.d)
            else:
                a.shli(CCS, p.d, sh)
                a.sub(CCR, CCD, CCS)
                a.shri(R_V5, CCR, sh)
                _merge(a, p.d, R_V5, z)

        @template(f"not{z}", "r:d")
        def _(a, p, z=z, sh=sh):
            a.addi(R_V4, 63, -1)
            if z == 4:
                a.xor(p.d, p.d, R_V4)
                a.mov(CCR, p.d)
            else:
                a.xor(R_V5, p.d, R_V4)
                a.andl(R_V5, R_V5, _MSK[z])
                _merge(a, p.d, R_V5, z)
                a.shli(CCR, R_V5, sh)

        @template(f"clr{z}", "r:d")
        def _(a, p, z=z):
            if z == 4:
                a.addi(p.d, 63, 0)
            else:
                a.andl(p.d, p.d, (~_MSK[z]) & MASK32)
            a.addi(CCR, 63, 0)

    # ---- bit ops (d = Dn: long, bit mod 32; d = loaded byte: bit mod 8); flags already in R_SR
    for z in (1, 4):
        for bop in ("btst", "bchg", "bclr", "bset"):
            @template(f"{bop}{z}", "r:d r:s")
            def _(a, p, z=z, bop=bop):
                a.andi(R_V5, p.s, z * 8 - 1)
                a.addi(R_V4, 63, 1)
                a.sll(R_V4, R_V4, R_V5)
                a.and_(R_V3, p.d, R_V4)
                a.sub(R_V2, 63, R_V3)
                a.or_(R_V2, R_V2, R_V3)
                a.shri(R_V2, R_V2, 31)
                a.shli(R_V2, R_V2, 2)          # 4 if the bit was set
                a.ori(R_SR, R_SR, 4)
                a.xor(R_SR, R_SR, R_V2)        # Z = !bit
                if bop == "bchg":
                    a.xor(p.d, p.d, R_V4)
                elif bop == "bclr":
                    a.andn(p.d, p.d, R_V4)
                elif bop == "bset":
                    a.or_(p.d, p.d, R_V4)

    # ---- read-modify-write: XI = the new value of XV, nothing else (the flags come after the store)
    for nm, op in (("add", "add"), ("sub", "sub"), ("and", "and_"), ("or", "or_"), ("eor", "xor")):
        @template(f"v{nm}", "r:s")
        def _(a, p, op=op):
            getattr(a, op)(XI, XV, p.s)

    @template("vneg")
    def _(a, p):
        a.sub(XI, 63, XV)

    @template("vnot")
    def _(a, p):
        a.xori(XI, XV, -1)

    for bop, op in (("bchg", "xor"), ("bclr", "andn"), ("bset", "or_")):      # (in memory: bytes)
        @template(f"v{bop}", "r:s")
        def _(a, p, op=op):
            a.andi(R_V5, p.s, 7)
            a.addi(R_V4, 63, 1)
            a.sll(R_V4, R_V4, R_V5)
            getattr(a, op)(XI, XV, R_V4)

    # ---- shifts / rotates by a constant 1 <= n <= width (kinds K_SHF, K_ASL, K_ROT).  XFB = the operand
    # shifted by n - 1 (left shifts: in the top bits), XFA = twice the result (right) / the result (left),
    # so that XFA < XFB says whether the last bit shifted out was set.
    # Long operands: n < 32, written so that the flags can be computed later from the result and the operand (XH).
    for nm in ("lsl", "asl", "lsr", "asr"):
        @template(f"{nm}4", "r:d s:m s:n")     # m = n - 1
        def _(a, p, nm=nm):
            sh = {"lsl": a.shli, "asl": a.shli, "lsr": a.shri, "asr": a.srai}[nm]
            a.mov(XH, p.d)
            sh(p.d, XH, p.n)
            sh(XFB, XH, p.m)
            if nm in ("lsr", "asr"):
                a.add(XFA, p.d, p.d)
            else:
                a.mov(XFA, p.d)
            if nm == "asl":                    # V: shifting back does not give the operand
                a.mov(CCD, XH)
                a.srai(CCS, p.d, p.n)
            a.mov(CCR, p.d)

    for z in (1, 2):
        sh = _SH[z]
        for nm in ("lsl", "asl"):
            @template(f"{nm}{z}", "r:d s:m" + (" s:n" if nm == "asl" else ""))     # m = 32 - width + n - 1
            def _(a, p, z=z, sh=sh, nm=nm):
                a.shli(XFB, p.d, p.m)
                if nm == "asl":
                    a.shli(CCD, p.d, sh)
                a.add(R_V4, XFB, XFB)
                if nm == "asl":
                    a.srai(CCS, R_V4, p.n)
                a.mov(XFA, R_V4)
                a.shri(R_V5, R_V4, sh)
                _merge(a, p.d, R_V5, z)
                a.mov(CCR, R_V4)

        for nm in ("lsr", "asr"):
            @template(f"{nm}{z}", "r:d s:m")   # m = n - 1 (ASR: + 32 - width)
            def _(a, p, z=z, sh=sh, nm=nm):
                if nm == "lsr":
                    a.andl(R_V5, p.d, _MSK[z])
                    a.shri(XFB, R_V5, p.m)
                    a.shri(R_V5, XFB, 1)
                    a.add(XFA, R_V5, R_V5)
                else:
                    a.shli(R_V5, p.d, sh)
                    a.srai(XFB, R_V5, p.m)
                    a.srai(R_V5, XFB, 1)
                    a.add(XFA, R_V5, R_V5)
                    a.andl(R_V5, R_V5, _MSK[z])
                _merge(a, p.d, R_V5, z)
                a.shli(CCR, R_V5, sh)

    for z in (1, 2, 4):
        sh = _SH[z]
        # n = count to the left (mod width), m = width - n; l: C = the lowest bit of the result
        for nm in ("rol", "ror"):
            @template(f"{nm}{z}", "r:d s:n" + ("" if z == 4 else " s:m"))
            def _(a, p, z=z, sh=sh, nm=nm):
                if z == 4:
                    a.roli(p.d, p.d, p.n)
                    a.mov(CCR, p.d)
                else:
                    a.andl(R_V5, p.d, _MSK[z])
                    a.shli(R_V4, R_V5, p.n)
                    a.shri(R_V5, R_V5, p.m)
                    a.or_(R_V5, R_V5, R_V4)
                    a.andl(R_V5, R_V5, _MSK[z])
                    _merge(a, p.d, R_V5, z)
                    a.shli(CCR, R_V5, sh)
                if nm == "ror":                # C: the highest bit
                    if z == 4:
                        a.mov(CCS, p.d)
                    else:
                        a.shli(CCS, R_V5, sh)
                else:
                    a.shli(CCS, p.d if z == 4 else R_V5, 31)

    # ---- other register shifts / rotates (flags straight into R_SR; js_shift) ----
    for z in (1, 2, 4):
        @template(f"sh{z}", "r:d r:c i:op")
        def _(a, p, z=z):
            a.andi(R_V1, p.c, 63)
            if z == 4:
                a.mov(R_V0, p.d)
            else:
                a.andl(R_V0, p.d, _MSK[z])
            a.addi(R_V2, 63, p.op)
            a.addi(R_V3, 63, 8 * z)
            a.call("js_shift")
            if z == 4:
                a.mov(p.d, R_V0)
            else:
                _merge(a, p.d, R_V0, z)

    # ---- MULU.W / MULS.W <src>,Dn (inline TM5800 MMX IMULUS/IMULS via local5[8..9] + w30/w31)
    for nm, sgn in (("mulu", 0), ("muls", 1)):
        @template(f"{nm}2", "r:d r:s", raw=True)
        def _(a, p, sgn=sgn):
            if sgn:
                a.sext16(R_V4, p.s)
                a.sext16(R_V5, p.d)
            else:
                a.andl(R_V4, p.s, 0xFFFF)
                a.andl(R_V5, p.d, 0xFFFF)
            a.st32_local5(8, R_V4)
            a.st32_local5(9, R_V5)
            a.fild_local5(30, 8)
            a.fild_local5(31, 9)
            (a.imuls if sgn else a.imulus)(30, 30, 31)
            a.fist_local5(8, 30)
            a.ld32_local5(p.d, 8)
            a.mov(CCR, p.d)

    # ---- Scc (flags already in R_SR): d.b = cc ? 0xFF : 0
    @template("scc1", "r:d i:cc")
    def _(a, p):
        a.addi(R_V0, 63, p.cc)
        a.call("jcc_sr")
        a.sub(R_V0, 63, R_V0)
        a.andl(R_V0, R_V0, 0xFF)
        _merge(a, p.d, R_V0, 1)

    # ---- DBcc Dn (flags already in R_SR): cc true -> fall through, else DBRA
    @template("dbcc", "i:cc r:d b:t")
    def _(a, p):
        a.addi(R_V0, 63, p.cc)
        a.call("jcc_sr")
        a.addi(R_V4, R_V0, -1)             # cc true: 0, else -1
        a.addi(R_V5, p.d, -1)
        a.xor(R_V5, R_V5, p.d)
        a.andl(R_V5, R_V5, 0xFFFF)
        a.and_(R_V5, R_V5, R_V4)
        a.xor(p.d, p.d, R_V5)
        a.movl(R_V5, 0xFFFF)
        a.andn(R_V5, R_V5, p.d)
        a.and_(R_V5, R_V5, R_V4)
        a.cmpi(R_V5, 0)
        a.br_cc(CC_NE, p.t)

    # ---- bit fields: {parameters in XA, XB, XH, XV, XI} {call}, see _emit_bitfields
    for nm in ("bfr", "bfw"):
        @template(nm, "b:x")
        def _(a, p, nm=nm):
            a.call(f"jm_{nm}")
            a.br_cc(CC_NE, p.x)

    for nm in ("bfrd", "bfwd"):
        @template(nm)
        def _(a, p, nm=nm):
            a.call(f"jm_{nm}")

    @template("bfu", "r:d")                # the field, left in XV, to the right; zeros
    def _(a, p):
        a.srl(p.d, XV, XB)

    @template("bfs", "r:d")                # sign
    def _(a, p):
        a.sra(p.d, XV, XB)

    @template("exg", "r:a r:b")
    def _(a, p):
        a.mov(R_V5, p.a)
        a.mov(p.a, p.b)
        a.mov(p.b, R_V5)

    @template("adda", "r:d r:s")
    def _(a, p):
        a.add(p.d, p.d, p.s)

    @template("suba", "r:d r:s")
    def _(a, p):
        a.sub(p.d, p.d, p.s)

    @template("cmpa", "r:d r:s")
    def _(a, p):
        a.mov(CCD, p.d)
        a.mov(CCS, p.s)
        a.sub(CCR, CCD, CCS)

    @template("extw", "r:d")
    def _(a, p):
        a.sext8(R_V5, p.d)
        a.andl(R_V5, R_V5, 0xFFFF)
        _merge(a, p.d, R_V5, 2)
        a.shli(CCR, R_V5, 16)

    @template("extl", "r:d")
    def _(a, p):
        a.sext16(p.d, p.d)
        a.mov(CCR, p.d)

    @template("extbl", "r:d")
    def _(a, p):
        a.sext8(p.d, p.d)
        a.mov(CCR, p.d)

    @template("swap", "r:d")
    def _(a, p):
        a.roli(p.d, p.d, 16)
        a.mov(CCR, p.d)

    # ---- control flow ----
    @template("dbra", "r:d b:t")
    def _(a, p):
        a.addi(R_V5, p.d, -1)
        a.andl(R_V5, R_V5, 0xFFFF)
        a.andl(p.d, p.d, 0xFFFF0000)
        a.or_(p.d, p.d, R_V5)
        a.cmpl(R_V5, 0xFFFF)
        a.br_cc(CC_NE, p.t)

    @template("dbrax", "r:d b:t")          # the same, the other way round: branches when the loop ends
    def _(a, p):
        a.addi(R_V5, p.d, -1)
        a.andl(R_V5, R_V5, 0xFFFF)
        a.andl(p.d, p.d, 0xFFFF0000)
        a.or_(p.d, p.d, R_V5)
        a.cmpl(R_V5, 0xFFFF)
        a.br_cc(CC_E, p.t)

    @template("tr", "w:br")
    def _(a, p):
        a.cmp(CCR, 63)
        a.br_cc(CC_E, p.br)

    @template("tsub", "w:br")
    def _(a, p):
        a.cmp(CCD, CCS)
        a.br_cc(CC_E, p.br)

    @template("tx", "w:br")                # carry of a K_SHF / K_ASL shift
    def _(a, p):
        a.cmp(XFA, XFB)
        a.br_cc(CC_E, p.br)

    @template("tsr", "i:cc b:t")
    def _(a, p):
        a.addi(R_V0, 63, p.cc)
        a.call("jcc_sr")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, p.t)

    # ---- transactional hardware FPU (reg-to-reg F*/FS*/FD*, FCMP.D #imm, FBcc) ----
    @template("fp_begin", "l:rm l:cw b:x", raw=True)
    def _(a, p):
        a.movl(R_V0, p.rm)
        a.movl(R_V1, p.cw)
        a.call("jf_begin")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, p.x)

    @template("fp_commit", "l:wm l:li l:iar b:x", raw=True)
    def _(a, p):
        a.movl(R_V0, p.wm)
        a.movl(R_V1, p.li)
        a.movl(R_V2, p.iar)
        a.call("jf_commit")
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, p.x)

    @template("fp_op", "l:w", raw=True)
    def _(a, p):
        a.alu1(0x32400000 ^ p.w)

    @template("fp_w9", "l:lo l:hi", raw=True)
    def _(a, p):
        a.movl(R_V0, p.lo)
        a.movl(R_V1, p.hi)
        a.call("jf_load_w9")

    @template("fp_cond", "i:pred b:x")
    def _(a, p):
        a.addi(R_V0, 63, p.pred)
        a.call("jcc_fp")
        a.mov(XV, R_V0)
        a.cmpi(XV, 1)
        a.br_cc(CC_A, p.x)

    @template("tfp_br", "b:t")
    def _(a, p):
        a.cmpi(XV, 0)
        a.br_cc(CC_NE, p.t)

    # ---- status register ----
    @template("sup", "b:x")
    def _(a, p):                           # user mode: side exit (privilege violation)
        a.testl(R_SR, 0x2000)
        a.br_cc(CC_E, p.x)

    # SR = s (supervisor mode, checked by `sup`).  A change of S or M (stack switch) or a trace bit is
    # left to the interpreter; a new interrupt mask ends the countdown with this instruction (k = what is
    # still to be subtracted from R_TICK for it), so that pending interrupts are looked at right after it (set_sr).
    @template("wsr", "r:s i:k b:x")
    def _(a, p):
        a.andl(R_V5, p.s, 0xF71F)
        a.xor(R_V4, R_V5, R_SR)
        a.testl(R_V4, 0x3000)
        a.br_cc(CC_NE, p.x)
        a.testl(R_V5, 0xC000)
        a.br_cc(CC_NE, p.x)
        a.andl(R_V4, R_V4, 0x0700)
        a.sub(R_V4, 63, R_V4)
        a.srai(R_V4, R_V4, 31)             # -1 if the mask changes, else 0
        a.addi(R_V3, 63, p.k)
        a.xor(R_V3, R_V3, R_TICK)
        a.and_(R_V3, R_V3, R_V4)
        a.sub(R_RET_LO, R_RET_LO, R_TICK)
        a.xor(R_TICK, R_TICK, R_V3)
        a.add(R_RET_LO, R_RET_LO, R_TICK)
        a.mov(R_SR, R_V5)

    for nm in ("and", "or", "eor"):
        @template(f"sr_{nm}", "r:d l:v")
        def _(a, p, nm=nm):
            a.movl(R_V5, p.v)
            {"and": a.and_, "or": a.or_, "eor": a.xor}[nm](p.d, R_SR, R_V5)

    @template("odd", "r:s b:t")
    def _(a, p):
        a.testi(p.s, 1)
        a.br_cc(CC_NE, p.t)


# =============================================================================
# Emission helpers for the compiler
# =============================================================================


def jv(name: str) -> int:
    return OFF_J[name]


def cld(a: M68k040Asm, r: int, name: str) -> None:
    a.ld_st(r, OFF_J[name])


def cst(a: M68k040Asm, name: str, r: int) -> None:
    a.st_st(OFF_J[name], r)


def li(a: M68k040Asm, r: int, v: int) -> None:
    v &= MASK32
    sv = v - (1 << 32) if v & 0x80000000 else v
    if -128 <= sv <= 127:
        a.addi(r, 63, sv)
    else:
        a.movl(r, v)


def T(a: M68k040Asm, name: str, *args, via: str | None = None) -> None:
    """Emit template `name` at C_JH: args are ints (constants) or Rg(reg) (copied at run time).
    `via`: emitter routine to call instead of em_<name> (supplies the remaining parameters)."""
    t = TEMPLATES[name]
    assert via or len(args) == len(t.params), f"{name}: expected {len(t.params)} args, got {len(args)}"
    for k, v in enumerate(args):
        if isinstance(v, Rg):
            assert int(v) not in QREGS[:k], f"{name}: arg {k} reads an already-written Q register"
    for k, v in enumerate(args):
        q = QREGS[k]
        if isinstance(v, Rg):
            if int(v) != q:
                a.mov(q, int(v))
        else:
            li(a, q, v)
    a.call(via or f"em_{name}")


def emit_templates(a: M68k040Asm) -> None:
    """Embed all templates (unreachable) and their `em_<name>` copy-and-patch emitters."""
    _define_templates()
    a.label("jt_dummy")
    a.br("main_loop")
    for t in TEMPLATES.values():
        base = _build_template(t)
        start = len(a.code)
        a.label(f"jt_{t.name}")
        t.addr = M040_CODE_BASE + start
        a.code.extend(t.code)
        for off, pre, lbl in base._patches:
            if lbl in base._labels:
                u = f"jt_{t.name}__{lbl}"
                if u not in a._labels:
                    a._labels[u] = start + base._labels[lbl]
                a._patches.append((start + off, pre, u))
            elif lbl.startswith("__ph_"):
                a._patches.append((start + off, pre, "jt_dummy"))
            else:
                a._patches.append((start + off, pre, lbl))
        a._recent_writes += [ANY_REG, ANY_REG]
        a._recent_loads += [ANY_REG, ANY_REG]
        a._recent_cms_stores += [True, True]
    a.nop()
    a.nop()
    a._recent_loads += [None, None]

    for t in TEMPLATES.values():
        a.label(f"em_{t.name}")
        a.push_lr(R_LR)
        a.movl(R_A0, t.addr)
        li(a, R_A1, t.nmol)
        a.call("jt_copy")                  # V5 = destination, V4 = relocation delta (molecules)
        for kind, w, extra, pi in t.patches:
            q = QREGS[pi]
            off = 4 * w
            if off <= 127:
                a.addi(R_V2, R_V5, off)
            else:
                a.addl(R_V2, R_V5, off)
            if kind == "r":
                a.shli(R_V0, q, extra)
                a.ld32_cms(R_V1, R_V2)
                a.or_(R_V1, R_V1, R_V0)
                a.st32_cms(R_V2, R_V1)
            elif kind == "i":
                a.andl(R_V0, q, 0xFF)
                a.ld32_cms(R_V1, R_V2)
                a.or_(R_V1, R_V1, R_V0)
                a.st32_cms(R_V2, R_V1)
            elif kind in ("l", "w"):
                a.st32_cms(R_V2, q)
            else:  # "b": branch target, prefix from the template
                a.shri(R_V0, q, 3)
                a.andl(R_V0, R_V0, 0x7FFFFF)
                a.orl(R_V0, R_V0, extra)
                a.st32_cms(R_V2, R_V0)
        for w in t.relocs:
            off = 4 * w
            if off <= 127:
                a.addi(R_V2, R_V5, off)
            else:
                a.addl(R_V2, R_V5, off)
            a.ld32_cms(R_V1, R_V2)
            a.add(R_V1, R_V1, R_V4)
            a.st32_cms(R_V2, R_V1)
        a.pop_lr_ret()


def tlen(name: str) -> int:
    """Template length in molecules (after emit_templates)."""
    return TEMPLATES[name].nmol


# =============================================================================
# Runtime: code-cache helpers, lazy-flag materialisers, SMC tracking
# =============================================================================


def _chain(a: M68k040Asm, reg: int, table: list[tuple[int, str]], default: str) -> None:
    """Branch to the label paired with the value of `reg` (else `default`)."""
    for v, lbl in table:
        if -128 <= v <= 127:
            a.cmpi(reg, v)
        else:
            a.cmpl(reg, v)
        a.br_cc(CC_E, lbl)
    a.br(default)


def emit_jit_runtime(a: M68k040Asm) -> None:
    # --- jt_copy(A0 = template, A1 = molecules) -> copies to C_JH (advanced);
    #     V5 = destination start, V4 = relocation delta in molecules ---
    a.label("jt_copy")
    a.mov(R_V5, C_JH)
    a.sub(R_V4, R_V5, R_A0)
    a.shri(R_V4, R_V4, 3)
    a.mov(R_V0, R_A0)
    a.label("jtc_lp")
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V2, R_V0, 4)
    a.ld32_cms(R_V3, R_V2)
    a.st32_cms(C_JH, R_V1)
    a.addi(R_V2, C_JH, 4)
    a.st32_cms(R_V2, R_V3)
    a.addi(R_V0, R_V0, 8)
    a.addi(C_JH, C_JH, 8)
    a.addi(R_A1, R_A1, -1)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "jtc_lp")
    a.ret()

    # --- jit_publish(A0 = start, A1 = end): Rule-7 FLUSHC/INVAL of every 64-byte line ---
    a.label("jit_publish")
    a.push_lr(R_LR)
    emit_phase(a, PH_PUBLISH, push=True)
    emit_rule7_publish_loop(
        a,
        R_A0,
        R_A1,
        R_V0,
        R_V1,
        R_V2,
        label_prefix="jpub",
        per_line_hook=(lambda: emit_jit_count(a, "PT_LINES")) if JIT_TIME else None,
    )
    emit_phase(a, PH_PUBLISH, pop=True)
    a.pop_lr_ret()

    # --- jit_clear_tb: every TB entry -> host = invalid ---
    a.label("jit_clear_tb")
    a.movl(R_V0, J_TB)
    a.movl(R_V1, J_TB_ENTRIES)
    a.movl(R_V2, TLB_INVALID)
    a.label("jctb_lp")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 16)
    a.addi(R_V1, R_V1, -1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jctb_lp")
    a.ret()

    # --- jit_flush_all: drop every translation (TB + both code regions) and its fault map entries ---
    a.label("jit_flush_all")
    a.push_lr(R_LR)
    a.call("hwt_map_reset")
    a.call("jit_clear_tb")
    a.call("jit_clear_pages")
    _jt_clear(a, R_V0, R_V1, R_V2)
    a.movl(R_V0, J_HOT)
    cst(a, "HOT", R_V0)
    a.movl(R_V0, J_COLD)
    cst(a, "COLD", R_V0)
    a.movl(R_V0, J_COLD_END)
    cst(a, "COLD_END", R_V0)
    cst(a, "XP_USED", 63)
    a.movl(R_V0, J_XPG)
    a.addi(R_V1, 63, 64)
    a.label("jfl_xp")
    for i in range(8):
        a.addi(R_V2, R_V0, 4 * i)
        a.st32_cms(R_V2, 63)
    a.addi(R_V0, R_V0, 32)
    a.addi(R_V1, R_V1, -1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jfl_xp")
    a.movl(R_V0, J_HEAT + 12)              # (the counts stay: what was hot goes straight to the second stage)
    a.addl(R_V1, R_V0, 16 * J_HEAT_N)
    a.label("jfl_ht")
    a.st32_cms(R_V0, 63)
    a.addi(R_V0, R_V0, 16)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jfl_ht")
    cld(a, R_V0, "ST_FLUSHES")
    a.addi(R_V0, R_V0, 1)
    cst(a, "ST_FLUSHES", R_V0)
    a.pop_lr_ret()

    # --- jit_init: called once after platform_init ---
    a.label("jit_init")
    a.push_lr(R_LR)
    a.addi(R_V0, 63, 0)
    for n in _JV_NAMES:
        cst(a, n, R_V0)
    a.movl(R_V0, J_HOT)
    cst(a, "HOT", R_V0)
    a.movl(R_V0, J_COLD)
    cst(a, "COLD", R_V0)
    a.movl(R_V0, J_COLD_END)
    cst(a, "COLD_END", R_V0)
    a.ld_st(R_V1, OFF_CFG_FLAGS)
    a.shri(R_V2, R_V1, CFG_JIT_THRESH_SHIFT)
    a.andl(R_V2, R_V2, 0xFF)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jin_th")
    a.addi(R_V2, 63, JIT_DEFAULT_THRESHOLD)
    a.label("jin_th")
    a.testl(R_V1, CFG_F_JIT_OFF)
    a.br_cc(CC_E, "jin_on")
    a.movl(R_V2, 0xFFFFFFFF)
    a.label("jin_on")
    cst(a, "THRESH", R_V2)
    a.call("jit_vd_clear")
    a.movl(R_V0, J_HEAT)
    a.addl(R_V1, R_V0, 16 * J_HEAT_N)
    a.label("jin_ht")
    a.st32_cms(R_V0, 63)
    a.addi(R_V0, R_V0, 4)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jin_ht")
    if JIT_TIME:
        cst(a, "THRESH0", R_V2)
        a.movl(R_V0, int(os.environ.get("M68K040_JIT_AB", "0"), 0))   # (tests: start in a variant)
        cst(a, "AB", R_V0)
        a.call("jprof_clear")
        for i in range(PROBE_LINES):           # ring i -> 5 i + 3 (every line once)
            a.movl(R_V0, PROBE_RING + 128 * i)
            a.movl(R_V1, PROBE_RING + 128 * ((5 * i + 3) % PROBE_LINES))
            a.st32_cms(R_V0, R_V1)
    a.call("jit_flush_all")
    cst(a, "ST_FLUSHES", 63)
    a.call("jo_init")
    a.call("jit_clear_pages")
    _jt_clear(a, R_V0, R_V1, R_V2)
    if JIT_TIME:
        a.addl(R_V0, R_STATE, OFF_J["PT_0"])
        cst(a, "PT_CUR", R_V0)
        a.call("jit_calib")
        a.call("jit_bench")
        a.rdcsr1_tsc_lo(R_V0)
        cst(a, "PT_LAST", R_V0)
    a.pop_lr_ret()

    # --- jit_heat(A0 = host address of PC) -> V0 = address of its count in J_HEAT, V1 = count, equal: it is its own ---
    a.label("jit_heat")
    a.shri(R_V0, R_A0, 1)
    a.shri(R_V1, R_A0, 10)
    a.xor(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, J_HEAT_N - 1)
    a.shli(R_V0, R_V0, 4)
    a.addl(R_V0, R_V0, J_HEAT)
    a.addi(R_V2, R_V0, 4)
    a.ld32_cms(R_V3, R_V0)
    a.ld32_cms(R_V2, R_V2)
    a.addi(R_V0, R_V0, 8)
    a.ld32_cms(R_V1, R_V0)
    a.xor(R_V3, R_V3, R_A0)
    a.xor(R_V2, R_V2, R_PC)
    a.or_(R_V3, R_V3, R_V2)
    a.cmpi(R_V3, 0)
    a.ret()

    # --- jit_clear_pages: every host page: no translations, generation 0 ---
    a.label("jit_clear_pages")
    a.movl(R_V0, J_PAGES)
    a.movl(R_V1, J_PAGES_N)
    a.addi(R_V2, 63, 0)
    a.movl(R_V4, J_FIDX)
    cst(a, "FINE_N", R_V2)
    a.label("jin_pg")
    a.st32_cms(R_V4, R_V2)
    a.addi(R_V4, R_V4, 4)
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V3, R_V0, 4)
    a.st32_cms(R_V3, R_V2)
    a.addi(R_V0, R_V0, 8)
    a.addi(R_V1, R_V1, -1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jin_pg")
    a.ret()

    # --- lazy CCR materialisers (called from translated code; clobber V0..V4 only) ---
    def nz(dst_n: int, dst_z: int) -> None:
        a.shri(dst_n, CCR, 28)
        a.andi(dst_n, dst_n, 8)
        a.addi(dst_z, CCR, -1)
        a.andn(dst_z, dst_z, CCR)
        a.shri(dst_z, dst_z, 31)
        a.shli(dst_z, dst_z, 2)

    a.label("jm_logic")
    nz(R_V0, R_V1)
    a.andl(R_SR, R_SR, 0xFFFFFFF0)
    a.or_(R_SR, R_SR, R_V0)
    a.or_(R_SR, R_SR, R_V1)
    a.ret()

    for name in ("add", "sub"):
        a.label(f"jm_{name}")
        if name == "sub":
            a.label("jm_cmp")
        nz(R_V0, R_V1)
        a.or_(R_V0, R_V0, R_V1)
        if name == "add":
            a.sub(CCD, CCR, CCS)
            a.and_(R_V2, CCD, CCS)
            a.or_(R_V3, CCD, CCS)
            a.andn(R_V3, R_V3, CCR)
            a.or_(R_V2, R_V2, R_V3)
            a.xor(R_V3, CCS, CCR)
            a.xor(R_V4, CCD, CCR)
        else:
            a.andn(R_V2, CCS, CCD)
            a.andn(R_V3, CCR, CCD)
            a.or_(R_V2, R_V2, R_V3)
            a.and_(R_V3, CCS, CCR)
            a.or_(R_V2, R_V2, R_V3)
            a.xor(R_V3, CCD, CCS)
            a.xor(R_V4, CCD, CCR)
        a.and_(R_V3, R_V3, R_V4)
        a.shri(R_V3, R_V3, 31)
        a.shli(R_V3, R_V3, 1)              # V
        a.shri(R_V2, R_V2, 31)             # C
        a.or_(R_V0, R_V0, R_V3)
        a.or_(R_V0, R_V0, R_V2)
        a.andl(R_SR, R_SR, 0xFFFFFFF0)
        a.or_(R_SR, R_SR, R_V0)
        a.ret()

    a.label("jm_xout")
    _x_to_sr(a)
    a.ret()

    for name in ("asl", "shf", "rot"):
        a.label(f"jm_{name}")
        nz(R_V0, R_V1)
        a.or_(R_V0, R_V0, R_V1)
        if name == "rot":
            a.shri(R_V2, CCS, 31)
            a.or_(R_V0, R_V0, R_V2)
        else:
            if name == "asl":
                a.ori(R_V1, R_V0, 2)
                a.cmp(CCD, CCS)
                a.br_cc(CC_E, "jms_v")
                a.mov(R_V0, R_V1)
                a.label("jms_v")
            a.ori(R_V1, R_V0, 1)
            a.cmp(XFA, XFB)
            a.br_cc(CC_AE, f"jm_{name}_c")
            a.mov(R_V0, R_V1)
            a.label(f"jm_{name}_c")
        a.andl(R_SR, R_SR, 0xFFFFFFF0)
        a.or_(R_SR, R_SR, R_V0)
        a.ret()

    # --- jm_dyn: NZVC into R_SR from what KIND says ---
    a.label("jm_dyn")
    _chain(a, KIND, [(K_LOGIC, "jm_logic"), (K_CMP, "jm_sub"), (K_SUB, "jm_sub"), (K_ADD, "jm_add"),
                     (K_SHF, "jm_shf"), (K_ROT, "jm_rot"), (K_ASL, "jm_asl")], "jc_ret")

    # --- Transactional hardware FPU helpers (leaf, preserve all guest GPRs & lazy CCR!) ---
    # Must match m68k040_fpu.py layout constants:
    _FT_ONE, _FT_TMP, _FP_PEND, _FCC_TAB = 0x8B0, 0x8D0, 0x8E0, 0xA80
    _CC_Z, _CC_N = 0x04000000, 0x08000000

    # jf_begin(V0 = read_mask, V1 = x87 cw) -> V0 = 0 (ok) | 1 (bail to FP_STUB)
    a.label("jf_begin")
    a.ld_st(R_V2, OFF4_FPCR)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jfb_bail")
    a.ld_st(R_V2, _FP_PEND)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jfb_bail")
    for i in range(8):
        sk = f"jfb_s{i}"
        nz = f"jfb_nz{i}"
        if i == 7:
            a.testl(R_V0, 128)
        else:
            a.testi(R_V0, 1 << i)
        a.br_cc(CC_E, sk)
        base_i = M040_STATE_BASE + OFF4_FP0 + 16 * i
        a.movl(R_TMP, base_i)
        a.addi(R_V2, R_TMP, 4)
        a.addi(R_TMP2, R_TMP, 8)
        a.ld32_cms(R_V3, R_TMP)             # lo
        a.ld32_cms(R_V4, R_V2)              # hi
        a.ld32_cms(R_V5, R_TMP2)            # se
        a.andl(R_V5, R_V5, 0x7FFF)          # exp
        a.cmpl(R_V5, 0x7FFF)
        a.br_cc(CC_E, "jfb_bail")           # Inf or NaN -> interpreter
        a.or_(R_V2, R_V3, R_V4)
        a.cmpi(R_V2, 0)
        a.br_cc(CC_E, nz)                   # exact +/-0.0 -> valid
        a.cmpi(R_V5, 0)
        a.br_cc(CC_E, "jfb_bail")           # denormal -> vector 55
        a.testl(R_V4, 0x80000000)
        a.br_cc(CC_E, "jfb_bail")           # unnormal -> vector 55
        a.label(nz)
        a.fld80_cms(i, R_TMP, R_TMP2)
        a.label(sk)
    a.movl(R_TMP, M040_STATE_BASE + _FT_ONE)
    a.addi(R_TMP2, R_TMP, 8)
    a.fld80_cms(8, R_TMP, R_TMP2)           # w8 = 1.0 (rounding multiplier)
    a.movl(R_TMP, M040_STATE_BASE + _FT_TMP)
    a.addi(R_TMP2, R_TMP, 4)
    a.st32_cms(R_TMP, R_V1)
    a.st32_cms(R_TMP2, 63)
    a.fldcr_cms(R_TMP)
    a.fldsr_cms(R_TMP2)                     # clear HW FPSR sticky flags
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("jfb_bail")
    a.addi(R_V0, 63, 1)
    a.ret()

    # jf_load_w9(V0 = f64_lo, V1 = f64_hi) -> loads w9 from immediate binary64 (leaf)
    a.label("jf_load_w9")
    a.movl(R_TMP, M040_STATE_BASE + _FT_TMP)
    a.addi(R_TMP2, R_TMP, 4)
    a.st32_cms(R_TMP, R_V0)
    a.st32_cms(R_TMP2, R_V1)
    a.fld64_cms(9, R_TMP)
    a.ret()

    # jf_commit(V0 = write_mask, V1 = last_info (0..7 or 16=FCMP), V2 = last_fpiar) -> V0 = 0 | 1
    a.label("jf_commit")
    a.cmpi(R_V1, 16)
    a.br_cc(CC_B, "jfc_chk")
    a.fbr_cc(CC_A, "jfc_gt")
    a.fbr_cc(CC_B, "jfc_lt")
    a.movl(R_V5, _CC_Z)
    a.br("jfc_chk")
    a.label("jfc_gt")
    a.addi(R_V5, 63, 0)
    a.br("jfc_chk")
    a.label("jfc_lt")
    a.movl(R_V5, _CC_N)
    a.label("jfc_chk")
    a.movl(R_TMP, M040_STATE_BASE + _FT_TMP)
    a.st32_cms(R_TMP, 63)
    a.fstsr16_cms(R_TMP)
    a.ld32_cms(R_V3, R_TMP)
    a.testl(R_V3, 0x041D)                   # C2 (unordered) | IE | DE | ZE | OE | UE
    a.br_cc(CC_NE, "jfb_bail")
    for i in range(8):
        sk = f"jfc_s{i}"
        if i == 7:
            a.testl(R_V0, 128)
        else:
            a.testi(R_V0, 1 << i)
        a.br_cc(CC_E, sk)
        base_i = M040_STATE_BASE + OFF4_FP0 + 16 * i
        a.movl(R_TMP, base_i)
        a.addi(R_TMP2, R_TMP, 8)
        a.fst80_cms(R_TMP, R_TMP2, i)
        a.label(sk)
    a.cmpi(R_V1, 16)
    a.br_cc(CC_AE, "jfc_setcc")
    a.shli(R_V3, R_V1, 4)
    a.addl(R_V3, R_V3, M040_STATE_BASE + OFF4_FP0)
    a.addi(R_TMP, R_V3, 4)
    a.addi(R_TMP2, R_V3, 8)
    a.ld32_cms(R_V0, R_V3)                  # lo
    a.ld32_cms(R_V4, R_TMP)                 # hi
    a.ld32_cms(R_V3, R_TMP2)                # se
    a.shli(R_V5, R_V3, 12)
    a.andl(R_V5, R_V5, _CC_N)
    a.or_(R_V0, R_V0, R_V4)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jfc_setcc")
    a.orl(R_V5, R_V5, _CC_Z)
    a.label("jfc_setcc")
    a.ld_st(R_V3, OFF4_FPSR)
    a.andl(R_V3, R_V3, 0x00FF00FF)
    a.or_(R_V3, R_V3, R_V5)
    a.st_st(OFF4_FPSR, R_V3)
    a.st_st(OFF4_FPIAR, R_V2)
    a.st_st(_FP_PEND, 63)
    a.addi(R_V0, 63, 0)
    a.ret()

    # jcc_fp(V0 = predicate 0..31) -> V0 = 0 (false) | 1 (true) | 2 (BSUN -> side exit)
    a.label("jcc_fp")
    a.ld_st(R_V1, OFF4_FPSR)
    a.shri(R_V2, R_V1, 24)
    a.andi(R_V2, R_V2, 15)
    a.testi(R_V0, 0x10)
    a.br_cc(CC_E, "jcfp_go")
    a.testi(R_V2, 1)
    a.br_cc(CC_E, "jcfp_go")
    a.addi(R_V0, 63, 2)                     # NaN with signaling predicate -> BSUN in interpreter
    a.ret()
    a.label("jcfp_go")
    a.andi(R_V3, R_V0, 15)
    a.movl(R_V4, M040_STATE_BASE + _FCC_TAB)
    a.shladd(R_V3, R_V3, R_V4, 2)
    a.ld32_cms(R_V4, R_V3)
    a.srl(R_V0, R_V4, R_V2)
    a.andi(R_V0, R_V0, 1)
    a.ret()

    # --- jcc_sr(V0 = 68k condition 0..15) -> V0 = 1 if true (from R_SR; clobbers V0..V5) ---
    # --- js_shift: register shifts.  V0 = operand (zero-extended), V1 = count 0..63,
    #     V2 = op (type * 2 + dir: 0 ASR 1 ASL 2 LSR 3 LSL 6 ROR 7 ROL), V3 = width 8/16/32
    #     -> V0 = result (zero-extended); N Z V C in R_SR, X (except for rotates) in XFA / XFB.
    #     Clobbers V1..V5, XA, XB, XH, R_TMP*.
    a.label("js_shift")
    a.addi(R_V4, 63, -1)
    a.cmpi(R_V3, 32)
    a.br_cc(CC_E, "jsh_m")
    a.addi(R_V4, 63, 1)
    a.sll(R_V4, R_V4, R_V3)
    a.addi(R_V4, R_V4, -1)                 # mask
    a.label("jsh_m")
    a.addi(XB, 63, 0)                      # V
    a.addi(R_V5, 63, 0)                    # C
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jsh_ro_fl")             # count 0: C = V = 0, X unchanged
    a.cmpi(R_V2, 6)
    a.br_cc(CC_AE, "jsh_rot")
    a.cmpi(R_V2, 2)
    a.br_cc(CC_E, "jsh_lsr")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jsh_asr")
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "jsh_lsl")
    a.cmp(R_V1, R_V3)                      # ASL: V = MSB changed during the shift
    a.br_cc(CC_B, "jsh_aslv")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jsh_lsl")
    a.addi(XB, 63, 1)
    a.br("jsh_lsl")
    a.label("jsh_aslv")
    a.addi(XA, 63, 32)
    a.sub(XA, XA, R_V3)
    a.sll(XH, R_V0, XA)
    a.sra(XH, XH, XA)                      # sign-extended operand
    a.addi(XA, R_V3, -1)
    a.sub(XA, XA, R_V1)
    a.sra(XH, XH, XA)                      # top count+1 bits
    a.addi(XH, XH, 1)
    a.cmpi(XH, 1)
    a.br_cc(CC_BE, "jsh_lsl")
    a.addi(XB, 63, 1)
    a.label("jsh_lsl")
    a.cmp(R_V1, R_V3)
    a.br_cc(CC_A, "jsh_zres")
    a.sub(XA, R_V3, R_V1)
    a.srl(R_V5, R_V0, XA)
    a.andi(R_V5, R_V5, 1)
    a.cmpi(R_V1, 32)
    a.br_cc(CC_AE, "jsh_zres_c")
    a.sll(R_V0, R_V0, R_V1)
    a.and_(R_V0, R_V0, R_V4)
    a.br("jsh_fl_x")
    a.label("jsh_zres")
    a.addi(R_V5, 63, 0)
    a.label("jsh_zres_c")
    a.addi(R_V0, 63, 0)
    a.br("jsh_fl_x")
    a.label("jsh_lsr")
    a.cmp(R_V1, R_V3)
    a.br_cc(CC_A, "jsh_zres")
    a.addi(XA, R_V1, -1)
    a.srl(R_V5, R_V0, XA)
    a.andi(R_V5, R_V5, 1)
    a.cmpi(R_V1, 32)
    a.br_cc(CC_AE, "jsh_zres_c")
    a.srl(R_V0, R_V0, R_V1)
    a.br("jsh_fl_x")
    a.label("jsh_asr")
    a.addi(XA, 63, 32)
    a.sub(XA, XA, R_V3)
    a.sll(XH, R_V0, XA)
    a.sra(XH, XH, XA)                      # sign-extended operand
    a.cmp(R_V1, R_V3)
    a.br_cc(CC_B, "jsh_asr2")
    a.shri(R_V5, XH, 31)
    a.srai(R_V0, XH, 31)
    a.and_(R_V0, R_V0, R_V4)
    a.br("jsh_fl_x")
    a.label("jsh_asr2")
    a.addi(XA, R_V1, -1)
    a.sra(R_V5, XH, XA)
    a.andi(R_V5, R_V5, 1)
    a.sra(R_V0, XH, R_V1)
    a.and_(R_V0, R_V0, R_V4)
    a.br("jsh_fl_x")
    a.label("jsh_rot")
    a.addi(XA, R_V3, -1)
    a.and_(XA, R_V1, XA)                   # r = count mod width
    a.cmpi(XA, 0)
    a.br_cc(CC_E, "jsh_rotc")
    a.sub(XH, R_V3, XA)
    a.cmpi(R_V2, 7)
    a.br_cc(CC_E, "jsh_rol")
    a.srl(R_V5, R_V0, XA)
    a.sll(R_V0, R_V0, XH)
    a.or_(R_V0, R_V0, R_V5)
    a.and_(R_V0, R_V0, R_V4)
    a.br("jsh_rotc")
    a.label("jsh_rol")
    a.sll(R_V5, R_V0, XA)
    a.srl(R_V0, R_V0, XH)
    a.or_(R_V0, R_V0, R_V5)
    a.and_(R_V0, R_V0, R_V4)
    a.label("jsh_rotc")
    a.cmpi(R_V2, 7)
    a.br_cc(CC_E, "jsh_rolc")
    a.addi(XA, R_V3, -1)
    a.srl(R_V5, R_V0, XA)
    a.andi(R_V5, R_V5, 1)
    a.br("jsh_ro_fl")
    a.label("jsh_rolc")
    a.andi(R_V5, R_V0, 1)
    a.label("jsh_ro_fl")                   # N Z V C, X unchanged
    a.andl(R_SR, R_SR, 0xFFFFFFF0)
    a.br("jsh_nz")
    a.label("jsh_fl_x")                    # X = C
    a.andl(R_SR, R_SR, 0xFFFFFFF0)
    a.addi(XFA, 63, 0)
    a.mov(XFB, R_V5)
    a.label("jsh_nz")
    a.or_(R_SR, R_SR, R_V5)
    a.shli(XA, XB, 1)
    a.or_(R_SR, R_SR, XA)
    a.addi(XA, R_V3, -1)
    a.srl(XH, R_V0, XA)
    a.shli(XH, XH, 3)
    a.or_(R_SR, R_SR, XH)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jsh_ret")
    a.ori(R_SR, R_SR, 4)
    a.label("jsh_ret")
    a.ret()

    a.label("jcc_sr")
    a.andi(R_V1, R_SR, 1)                  # C
    a.shri(R_V2, R_SR, 1)
    a.andi(R_V2, R_V2, 1)                  # V
    a.shri(R_V3, R_SR, 2)
    a.andi(R_V3, R_V3, 1)                  # Z
    a.shri(R_V4, R_SR, 3)
    a.andi(R_V4, R_V4, 1)                  # N
    a.xor(R_V5, R_V4, R_V2)                # N ^ V
    a.shri(R_V2, R_V0, 1)                  # pair index (reuse V2: V no longer needed)
    a.andi(R_V0, R_V0, 1)                  # 1 = odd condition (F/LS/CS/EQ/VS/MI/LT/LE)
    # odd-condition value -> V4
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jcc_1")
    a.addi(R_V4, 63, 0)                    # F
    a.br("jcc_out")
    a.label("jcc_1")
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "jcc_2")
    a.or_(R_V4, R_V1, R_V3)                # LS: C | Z
    a.br("jcc_out")
    a.label("jcc_2")
    a.cmpi(R_V2, 2)
    a.br_cc(CC_NE, "jcc_3")
    a.mov(R_V4, R_V1)                      # CS
    a.br("jcc_out")
    a.label("jcc_3")
    a.cmpi(R_V2, 3)
    a.br_cc(CC_NE, "jcc_4")
    a.mov(R_V4, R_V3)                      # EQ
    a.br("jcc_out")
    a.label("jcc_4")
    a.cmpi(R_V2, 4)
    a.br_cc(CC_NE, "jcc_5")
    a.andi(R_V4, R_SR, 2)                  # VS
    a.shri(R_V4, R_V4, 1)
    a.br("jcc_out")
    a.label("jcc_5")
    a.cmpi(R_V2, 5)
    a.br_cc(CC_E, "jcc_out")               # MI: V4 = N already
    a.cmpi(R_V2, 6)
    a.br_cc(CC_NE, "jcc_7")
    a.mov(R_V4, R_V5)                      # LT: N ^ V
    a.br("jcc_out")
    a.label("jcc_7")
    a.or_(R_V4, R_V3, R_V5)                # LE: Z | (N ^ V)
    a.label("jcc_out")
    a.xor(R_V4, R_V4, R_V0)                # even condition = !odd
    a.xori(R_V0, R_V4, 1)
    a.ret()

    def exact(hit: str, miss: str) -> None:
        """Is one of the halfwords from host address V3 to V4 (same page) translated?  At `hit`: V1 = maps, V2 = the
        halfword's number.  Clobbers V1, V2, V4, V5, TMP."""
        lp = a.uid("jex")
        a.shri(R_V1, R_V3, 12)
        a.shli(R_V1, R_V1, 2)
        a.addl(R_V1, R_V1, J_FIDX)
        a.ld32_cms(R_V1, R_V1)
        a.andl(R_V2, R_V3, 0xFFF)
        a.shri(R_V2, R_V2, 1)
        a.andl(R_V4, R_V4, 0xFFF)
        a.shri(R_V4, R_V4, 1)
        a.cmpi(R_V1, 0)                    # no maps left for this page: the chunk decides
        a.br_cc(CC_E, hit)
        a.label(lp)
        a.shri(R_V5, R_V2, 5)
        a.shli(R_V5, R_V5, 2)
        a.add(R_V5, R_V5, R_V1)
        a.ld32_cms(R_V5, R_V5)
        a.srl(R_V5, R_V5, R_V2)
        a.testi(R_V5, 1)
        a.br_cc(CC_NE, hit)
        a.addi(R_V2, R_V2, 1)
        a.cmp(R_V2, R_V4)
        a.br_cc(CC_BE, lp)
        a.br(miss)

    # --- jit_smc_w(V3 = host address of a guest store, V4 = size - 1): invalidate the host page's
    #     translations if the store touches translated code.
    #     Preserves A0..A2 and V3; clobbers V0..V2, V4, V5, TMP, TMP2. ---
    a.label("jit_smc_w")
    a.shri(R_V0, R_V3, 12)
    a.cmpl(R_V0, J_PAGES_N)
    a.br_cc(CC_AE, "jsw_ret")
    a.shli(R_V0, R_V0, 3)
    a.addl(R_V0, R_V0, J_PAGES)
    a.ld32_cms(R_V1, R_V0)                 # chunk mask
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jsw_ret")
    a.add(R_V4, R_V3, R_V4)                # last byte
    a.mov(R_TMP2, R_V4)
    a.shri(R_V4, R_V4, 7)
    a.andi(R_V4, R_V4, 31)
    a.addi(R_V5, 63, 1)
    a.sll(R_V4, R_V5, R_V4)
    a.shri(R_V2, R_V3, 7)
    a.andi(R_V2, R_V2, 31)
    a.sll(R_V2, R_V5, R_V2)
    a.or_(R_V2, R_V2, R_V4)
    a.and_(R_V2, R_V2, R_V1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jsw_ret")
    a.mov(R_V4, R_TMP2)
    exact("jsw_hit", "jsw_ret")
    a.label("jsw_hit")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jsw_inval")
    a.addi(R_V4, R_V0, 4)
    a.ld32_cms(R_V4, R_V4)                 # changed again and again: note where
    a.cmpi(R_V4, JIT_SMC_MARK)
    a.br_cc(CC_B, "jsw_inval")
    a.shri(R_V4, R_V2, 5)
    a.shli(R_V4, R_V4, 2)
    a.add(R_V4, R_V4, R_V1)
    a.addl(R_V4, R_V4, J_FINE_SZ // 2)
    a.addi(R_V5, 63, 1)
    a.sll(R_V5, R_V5, R_V2)
    a.ld32_cms(R_V1, R_V4)
    a.or_(R_V1, R_V1, R_V5)
    a.st32_cms(R_V4, R_V1)
    a.label("jsw_inval")                   # V0 = &J_PAGES[page]
    a.addi(R_V1, 63, 0)
    a.st32_cms(R_V0, R_V1)
    a.addi(R_V2, R_V0, 4)
    a.ld32_cms(R_V1, R_V2)
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_V2, R_V1)
    cld(a, R_V1, "ST_SMC")
    a.addi(R_V1, R_V1, 1)
    cst(a, "ST_SMC", R_V1)
    # other pages' blocks with code of this page must not run: their guards fail in the next generation
    a.addl(R_V1, R_V0, -J_PAGES & MASK32)
    a.shri(R_V2, R_V1, 8)
    a.shli(R_V2, R_V2, 2)
    a.addl(R_V2, R_V2, J_XPG)
    a.ld32_cms(R_V2, R_V2)
    a.shri(R_V1, R_V1, 3)
    a.andi(R_V1, R_V1, 31)
    a.srl(R_V2, R_V2, R_V1)
    a.testi(R_V2, 1)
    a.br_cc(CC_E, "jsw_nx")
    cld(a, R_V1, "XP_STALE")
    a.ori(R_V1, R_V1, 1)
    cst(a, "XP_STALE", R_V1)
    a.label("jsw_nx")
    _jt_clear(a, R_V1, R_V2, R_V4)
    a.label("jsw_ret")
    a.ret()

    # --- jit_wchk(V3 = host address, V4 = size - 1) -> V5 = 0: the store does not touch translated code.
    #     Preserves V3, A*, X*; clobbers V0..V2, V4, TMP, TMP2.
    a.label("jit_wchk")
    a.shri(R_V0, R_V3, 12)
    a.shli(R_V0, R_V0, 3)
    a.addl(R_V0, R_V0, J_PAGES)
    a.ld32_cms(R_V1, R_V0)                 # chunk mask (the page is below J_HOST_MAX: it is tagged)
    a.add(R_V4, R_V3, R_V4)
    a.mov(R_TMP2, R_V4)
    a.shri(R_V4, R_V4, 7)
    a.andi(R_V4, R_V4, 31)
    a.addi(R_V5, 63, 1)
    a.sll(R_V4, R_V5, R_V4)
    a.shri(R_V2, R_V3, 7)
    a.andi(R_V2, R_V2, 31)
    a.sll(R_V2, R_V5, R_V2)
    a.or_(R_V2, R_V2, R_V4)
    a.and_(R_V5, R_V2, R_V1)
    a.cmpi(R_V5, 0)
    a.br_cc(CC_E, "jwc_ret")
    a.mov(R_V4, R_TMP2)
    exact("jwc_hit", "jwc_no")
    a.label("jwc_no")
    a.addi(R_V5, 63, 0)
    a.ret()
    a.label("jwc_hit")
    a.addi(R_V5, 63, 1)
    a.label("jwc_ret")
    a.ret()

    # --- jit_inval_host(A0 = host address, A1 = length): device writes that bypass the CPU ---
    a.label("jit_inval_host")
    a.push_lr(R_LR)
    a.push(R_V3)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "jih_ret")
    a.add(R_A1, R_A0, R_A1)
    a.addi(R_A1, R_A1, -1)
    a.shri(R_A1, R_A1, 12)                 # last page
    a.shri(R_A0, R_A0, 12)                 # first page
    a.label("jih_lp")
    a.cmpl(R_A0, J_PAGES_N)
    a.br_cc(CC_AE, "jih_ret")
    a.shli(R_V0, R_A0, 3)
    a.addl(R_V0, R_V0, J_PAGES)
    a.ld32_cms(R_V1, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jih_nx")
    a.call("jsw_inval")
    a.label("jih_nx")
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_AE, "jih_ret")
    a.addi(R_A0, R_A0, 1)
    a.br("jih_lp")
    a.label("jih_ret")
    a.pop(R_V3)
    a.pop_lr_ret()

    # --- jit_wflush: invalidate every W soft-TLB tag (a page just became a code page) ---
    a.label("jit_wflush")
    a.mov(R_V1, R4_WTAG)
    a.movl(R_V0, TLB_INVALID)
    a.movl(R_V2, M040_TLB_ENTRIES // 4)
    a.label("jwf_lp")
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
    a.br_cc(CC_NE, "jwf_lp")
    cld(a, R_V1, "ST_WFLUSH")
    a.addi(R_V1, R_V1, 1)
    cst(a, "ST_WFLUSH", R_V1)
    a.br("hwt_sync")                       # (the hardware TLB holds W entries too; returns to our caller)

    # --- jit_mark_code(A0 = first host byte, A1 = end host byte (exclusive), same page) ---
    a.label("jit_mark_code")
    a.push_lr(R_LR)
    a.shri(R_V0, R_A0, 12)
    a.shli(R_V0, R_V0, 3)
    a.addl(R_V0, R_V0, J_PAGES)
    a.push(R_V0)
    a.ld32_cms(R_V1, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jmc_old")              # already a code page: its W entries are tagged
    a.push(R_A0)
    a.push(R_A1)
    a.call("jit_wflush")
    a.pop(R_A1)
    a.pop(R_A0)
    a.shri(R_V0, R_A0, 12)                 # nothing translated yet: empty its map
    a.shli(R_V0, R_V0, 2)
    a.addl(R_V0, R_V0, J_FIDX)
    a.ld32_cms(R_V3, R_V0)
    a.addi(R_V1, 63, J_FINE_SZ // 64)      # (32 bytes each)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "jmc_clr")
    cld(a, R_V2, "FINE_N")
    a.cmpl(R_V2, J_FINE_N)
    a.br_cc(CC_AE, "jmc_old")
    a.shli(R_V3, R_V2, J_FINE_SZ.bit_length() - 1)
    a.addl(R_V3, R_V3, J_FINE)
    a.st32_cms(R_V0, R_V3)
    a.addi(R_V2, R_V2, 1)
    cst(a, "FINE_N", R_V2)
    a.addi(R_V1, 63, J_FINE_SZ // 32)
    a.label("jmc_clr")
    for i in range(8):
        a.addi(R_V2, R_V3, 4 * i)
        a.st32_cms(R_V2, 63)
    a.addi(R_V3, R_V3, 32)
    a.addi(R_V1, R_V1, -1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jmc_clr")
    a.label("jmc_old")
    a.shri(R_V0, R_A0, 12)                 # the exact map
    a.shli(R_V0, R_V0, 2)
    a.addl(R_V0, R_V0, J_FIDX)
    a.ld32_cms(R_V3, R_V0)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "jmc_chunk")
    a.andl(R_V0, R_A0, 0xFFF)
    a.shri(R_V0, R_V0, 1)                  # from halfword V0 ...
    a.addi(R_V1, R_A1, -1)
    a.andl(R_V1, R_V1, 0xFFF)
    a.shri(R_V1, R_V1, 1)                  # ... to V1
    a.shri(R_V2, R_V0, 5)
    a.shli(R_V2, R_V2, 2)
    a.add(R_V3, R_V3, R_V2)
    a.shri(R_V4, R_V1, 5)
    a.shri(R_V2, R_V0, 5)
    a.sub(R_V4, R_V4, R_V2)                # words after the first one
    a.addi(R_V2, 63, -1)
    a.sll(R_V2, R_V2, R_V0)
    a.label("jmc_wd")
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "jmc_all")
    a.addi(R_V5, 63, -1)
    a.xori(R_V0, R_V1, 31)
    a.srl(R_V5, R_V5, R_V0)
    a.and_(R_V2, R_V2, R_V5)
    a.label("jmc_all")
    a.ld32_cms(R_V5, R_V3)
    a.or_(R_V5, R_V5, R_V2)
    a.st32_cms(R_V3, R_V5)
    a.addi(R_V3, R_V3, 4)
    a.addi(R_V2, 63, -1)
    a.addi(R_V4, R_V4, -1)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_GE, "jmc_wd")
    a.label("jmc_chunk")
    a.pop(R_V0)
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_A1, R_A1, -1)
    a.shri(R_A1, R_A1, 7)
    a.andi(R_A1, R_A1, 31)
    a.addi(R_V5, 63, 2)
    a.sll(R_V2, R_V5, R_A1)                # 2 << c1 (0 when c1 = 31)
    a.addi(R_V2, R_V2, -1)
    a.shri(R_A0, R_A0, 7)
    a.andi(R_A0, R_A0, 31)
    a.addi(R_V5, 63, 1)
    a.sll(R_V3, R_V5, R_A0)
    a.addi(R_V3, R_V3, -1)
    a.andn(R_V2, R_V2, R_V3)
    a.or_(R_V1, R_V1, R_V2)
    a.st32_cms(R_V0, R_V1)
    a.pop_lr_ret()


# =============================================================================
# Core hooks
# =============================================================================


def _tb_probe(a: M68k040Asm, far: str, miss: str, *, claim: bool = False) -> None:
    """TB lookup for R_PC (R4_FKEY maps it): V2 = host address, V3 = entry, V5 = page generation,
    A0 = code / count field; branches to `far` (host above J_HOST_MAX) or `miss` (no entry).
    An address can be in any of the four entries of its set.  `claim`: at `miss`, V3 = the entry to use for it: a
    free one, else the one with the lowest count, a live translation only if there is nothing else; the
    counts of the others fall by one, so that code that is no longer run gives way."""
    lp, nx, hit = a.uid("jtb_lp"), a.uid("jtb_nx"), a.uid("jtb_hit")
    a.add(R_V2, R_PC, R4_FADD)             # host address of the instruction
    a.cmpl(R_V2, J_HOST_MAX)
    a.br_cc(CC_AE, far)
    a.shri(R_V3, R_V2, 1)
    a.shri(R_V4, R_V2, 11)
    a.xor(R_V3, R_V3, R_V4)
    a.andl(R_V3, R_V3, J_TB_ENTRIES // J_TB_WAYS - 1)
    a.shli(R_V3, R_V3, 6)
    a.addl(R_V3, R_V3, J_TB)
    a.shri(R_V4, R_V2, 12)
    a.shli(R_V4, R_V4, 3)
    a.addl(R_V4, R_V4, J_PAGES + 4)
    a.ld32_cms(R_V5, R_V4)                 # page generation
    a.ld32_cms(R_V0, R_V3)                 # host
    a.label(lp)
    a.addi(R_A1, R_V3, 4)
    a.addi(R_A2, R_V3, 12)
    a.cmp(R_V0, R_V2)
    a.br_cc(CC_NE, nx)
    a.ld32_cms(R_V1, R_A1)                 # vpc
    a.ld32_cms(R_V4, R_A2)                 # entry generation
    a.addi(R_A1, R_V3, 8)
    a.ld32_cms(R_A0, R_A1)                 # code / count
    a.cmp(R_V1, R_PC)
    a.br_cc(CC_NE, nx)
    a.cmp(R_V4, R_V5)
    a.br_cc(CC_E, hit)
    a.label(nx)
    a.addi(R_V3, R_V3, 16)
    a.ld32_cms(R_V0, R_V3)                 # (behind the last set: J_PAGES)
    a.testi(R_V3, 16 * J_TB_WAYS - 1)
    a.br_cc(CC_NE, lp)
    if claim:
        way, free, live, cnt, have = (a.uid("jtb_" + n) for n in ("way", "free", "live", "cnt", "have"))
        a.addi(R_V3, R_V3, -16 * J_TB_WAYS)
        a.shli(R_A2, R_RET_LO, 4)          # start anywhere: of equals the first one goes
        a.andi(R_A2, R_A2, 16 * (J_TB_WAYS - 1))
        a.addi(R_A1, 63, -1)               # the lowest value so far, A0 = its entry
        a.addi(R_TMP, 63, J_TB_WAYS)
        a.label(way)
        a.add(R_TMP2, R_V3, R_A2)
        a.addi(R_V1, R_TMP2, 8)
        a.addi(R_V4, R_TMP2, 12)
        a.ld32_cms(R_V0, R_TMP2)
        a.ld32_cms(R_V1, R_V1)
        a.ld32_cms(R_V4, R_V4)
        a.cmpl(R_V0, J_HOST_MAX)           # (TLB_INVALID: cleared)
        a.br_cc(CC_AE, free)
        a.shri(R_V0, R_V0, 12)
        a.shli(R_V0, R_V0, 3)
        a.addl(R_V0, R_V0, J_PAGES + 4)
        a.ld32_cms(R_V0, R_V0)
        a.cmp(R_V0, R_V4)                  # its page was changed since
        a.br_cc(CC_NE, free)
        a.cmpl(R_V1, 0x1000)
        a.br_cc(CC_AE, live)
        a.addi(R_V0, 63, 64)               # not translatable: keep it rather than find out again
        a.cmpi(R_V1, 0)
        a.br_cc(CC_E, have)
        a.shri(R_V4, R_V1, 6)              # a count, higher after failures
        a.andl(R_V0, R_V1, 0xFF)
        a.add(R_V4, R_V4, R_V0)
        a.cmpi(R_V0, 1)
        a.mov(R_V0, R_V4)
        a.br_cc(CC_BE, have)
        a.addi(R_V1, R_V1, -1)
        a.addi(R_V4, R_TMP2, 8)
        a.st32_cms(R_V4, R_V1)
        a.br(have)
        a.label(free)
        a.addi(R_V0, 63, 0)
        a.br(have)
        a.label(live)
        a.movl(R_V0, 0x1000)
        a.label(have)
        a.cmp(R_V0, R_A1)
        a.br_cc(CC_AE, cnt)
        a.mov(R_A1, R_V0)
        a.mov(R_A0, R_TMP2)
        a.label(cnt)
        a.addi(R_A2, R_A2, 16)
        a.andi(R_A2, R_A2, 16 * (J_TB_WAYS - 1))
        a.addi(R_TMP, R_TMP, -1)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_NE, way)
        a.mov(R_V3, R_A0)
    a.br(miss)
    a.label(hit)


def emit_phase(a, n: int, *, push: bool = False, pop: bool = False,
               regs: tuple[int, int, int, int] = (R_V0, R_V1, R_V2, R_V3)) -> None:
    """Measurement builds: charge the TSC cycles since the last switch to the current phase and make
    `n` current (push: remember the interrupted phase; pop: end phase `n`, return to it)."""
    if not (JIT_TIME and getattr(a, "JIT", False)):
        return
    r0, r1, r2, r3 = regs
    a.addl(r0, R_STATE, OFF_J["PT_LAST"])
    a.rdcsr1_tsc_lo(r1)
    a.addi(r2, r0, 4)
    a.ld32_cms(r3, r0)
    a.st32_cms(r0, r1)
    a.sub(r1, r1, r3)
    a.ld32_cms(r3, r2)                     # accumulator of the phase that ends
    if push:
        a.addi(r0, r0, OFF_J[f"PT_S{n}"] - OFF_J["PT_LAST"])
        a.st32_cms(r0, r3)
        a.addi(r0, r0, OFF_J[f"PT_{n}"] - OFF_J[f"PT_S{n}"])
    elif pop:
        a.addi(r0, r0, OFF_J[f"PT_S{n}"] - OFF_J["PT_LAST"])
        a.ld32_cms(r0, r0)
    else:
        a.addi(r0, r0, OFF_J[f"PT_{n}"] - OFF_J["PT_LAST"])
    a.st32_cms(r2, r0)
    a.ld32_cms(r0, r3)
    a.add(r0, r0, r1)
    a.st32_cms(r3, r0)


def emit_jit_calib(a: M68k040Asm) -> None:
    """jit_calib: fetch and code-installation costs of this machine (values saturate).
    PT_CAL: cycles per 64-byte line of straight-line code in the L1 I-cache (32 KiB loop) << 24,
    missing the L1 but not the L2 (192 KiB) << 16, missing the L2 (2 MiB) << 8, and 16 * cycles per
    taken branch.  PT_CAL2: cycles to publish one line (jit_publish: FLUSHC x2, INVAL) << 16, cycles
    per line of the 32 KiB loop right after one such publish of another line << 8 (8: INVAL keeps the
    I-cache), cycles per 32-byte line of data read from the L2 (192 KiB, with ~8 of loop)."""
    if not JIT_TIME:
        return
    end = J_HOT + (2 << 20)
    back = M040_CODE_BASE + len(a.code)
    a.label("jcal_back")                   # end of the NOP run: V0 = which measurement
    for i in range(3):
        a.cmpi(R_V0, i)
        a.br_cc(CC_E, f"jcal_r{i}")
    a.br("jcal_r3")
    a.label("jit_calib")
    a.push_lr(R_LR)
    a.movl(R_V0, J_HOT)
    a.movl(R_V1, end)
    a.movl(R_V2, 0x14B00000)
    a.movl(R_V3, 0xD4B00000)
    a.label("jcal_fill")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V4, R_V0, 4)
    a.st32_cms(R_V4, R_V3)
    a.addi(R_V0, R_V0, 8)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jcal_fill")
    a.movl(R_V2, 0x80000000 | back >> 3)   # br jcal_back
    a.movl(R_V3, 0xF4B00000)
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V4, R_V0, 4)
    a.st32_cms(R_V4, R_V3)
    a.movl(R_A0, J_HOT)
    a.addi(R_A1, R_V0, 8)
    a.call("jit_publish")

    def sweep(i: int, size: int, *, publish: bool = False) -> None:
        """V5 = cycles of the third run over the last `size` bytes of the NOP area."""
        a.addi(R_T0, 63, 3)
        a.label(f"jcal_p{i}")
        if publish:
            a.movl(R_A0, J_HOT)
            a.addi(R_A1, R_A0, 8)
            a.call("jit_publish")
        a.movl(R_A0, end - size)
        a.addi(R_V0, 63, i)
        a.mtlr(R_A0)
        a.rdcsr1_tsc_lo(R_V5)
        a.ret()
        a.label(f"jcal_r{i}")
        a.rdcsr1_tsc_lo(R_V1)
        a.sub(R_V5, R_V1, R_V5)
        a.addi(R_T0, R_T0, -1)
        a.cmpi(R_T0, 0)
        a.br_cc(CC_NE, f"jcal_p{i}")

    def div3072() -> None:                 # x / 3 = x * 5461 >> 14 (x < 2^18)
        a.shri(R_V5, R_V5, 10)
        a.mov(R_V1, R_V5)
        for s in range(2, 14, 2):
            a.shli(R_V2, R_V5, s)
            a.add(R_V1, R_V1, R_V2)
        a.shri(R_V5, R_V1, 14)

    a.push(R_T0)
    a.push(R_T1)
    a.addi(R_A2, 63, 0)                    # result
    sweep(0, 32 << 10)
    a.shri(R_V5, R_V5, 9)
    _cal_byte(a)
    sweep(1, 192 << 10)
    div3072()
    _cal_byte(a)
    sweep(2, 2 << 20)
    a.shri(R_V5, R_V5, 15)
    _cal_byte(a)
    a.addi(R_A1, 63, 64)
    a.rdcsr1_tsc_lo(R_V5)
    a.label("jcal_blp")
    for k in range(64):
        a.br(f"jcal_b{k}")
        a.label(f"jcal_b{k}")
    a.addi(R_A1, R_A1, -1)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "jcal_blp")
    a.rdcsr1_tsc_lo(R_V1)
    a.sub(R_V5, R_V1, R_V5)
    a.shri(R_V5, R_V5, 8)
    _cal_byte(a)
    cst(a, "PT_CAL", R_A2)

    a.addi(R_T0, 63, 64)                   # publish one (dirty) line 64 times
    a.rdcsr1_tsc_lo(R_T1)
    a.label("jcal_pub")
    a.movl(R_A0, J_HOT)
    a.movl(R_V2, 0x14B00000)
    a.st32_cms(R_A0, R_V2)
    a.addi(R_A1, R_A0, 8)
    a.call("jit_publish")
    a.addi(R_T0, R_T0, -1)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "jcal_pub")
    a.rdcsr1_tsc_lo(R_V1)
    a.sub(R_A2, R_V1, R_T1)
    a.shri(R_A2, R_A2, 6)
    a.cmpl(R_A2, 0xFFFF)
    a.br_cc(CC_BE, "jcal_pok")
    a.movl(R_A2, 0xFFFF)
    a.label("jcal_pok")
    sweep(3, 32 << 10, publish=True)
    a.shri(R_V5, R_V5, 9)
    _cal_byte(a)
    a.addi(R_T0, 63, 3)                    # data: the NOP area is ordinary cached memory
    a.label("jcal_dp")
    a.movl(R_V0, end - (192 << 10))
    a.movl(R_V1, end)
    a.rdcsr1_tsc_lo(R_V5)
    a.label("jcal_dl")
    a.ld32_cms(R_V2, R_V0)
    a.addi(R_V0, R_V0, 32)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jcal_dl")
    a.rdcsr1_tsc_lo(R_V2)
    a.sub(R_V5, R_V2, R_V5)
    a.addi(R_T0, R_T0, -1)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "jcal_dp")
    a.shri(R_V5, R_V5, 1)
    div3072()
    _cal_byte(a)
    cst(a, "PT_CAL2", R_A2)
    a.pop(R_T1)
    a.pop(R_T0)
    a.pop_lr_ret()


def _rec_inc(a: M68k040Asm, off: int) -> None:
    """[V3 + off] += 1 (clobbers TMP, V5)."""
    a.addi(R_TMP, R_V3, off)
    a.ld32_cms(R_V5, R_TMP)
    a.addi(R_V5, R_V5, 1)
    a.st32_cms(R_TMP, R_V5)


def emit_jit_stamps(a: M68k040Asm) -> None:
    if not JIT_TIME:
        return
    # --- per-block profile (AB_PROF) ---
    # jprof_enter (block entry, V4 = record): end the current phase, charge what follows to the record
    a.label("jprof_enter")
    a.addl(R_V0, R_STATE, OFF_J["PT_LAST"])
    a.rdcsr1_tsc_lo(R_V1)
    a.addi(R_V2, R_V0, 4)                  # PT_CUR
    a.ld32_cms(R_V3, R_V0)
    a.st32_cms(R_V0, R_V1)
    a.sub(R_V1, R_V1, R_V3)
    a.ld32_cms(R_V3, R_V2)
    a.addi(R_V0, R_V4, 8)
    a.st32_cms(R_V2, R_V0)
    a.ld32_cms(R_V0, R_V3)
    a.add(R_V0, R_V0, R_V1)
    a.st32_cms(R_V3, R_V0)
    # the previous execution is complete: V5 = its instructions (0: it left on the countdown check;
    # PR_INS = -1: it went straight to this block), V1 = its cycles
    cld(a, R_V3, "PR_SLOT")
    cld(a, R_V1, "PR_CYC")
    cld(a, R_V5, "PR_INS")
    a.cmpi(R_V5, -1)
    a.br_cc(CC_NE, "jpe_left")
    cld(a, R_V5, "PR_RET")
    a.sub(R_V5, R_RET_LO, R_V5)
    a.sub(R_V5, R_V5, R_TICK)
    a.addi(R_V0, R_V3, 12)
    a.ld32_cms(R_V2, R_V0)
    a.add(R_V2, R_V2, R_V5)
    a.st32_cms(R_V0, R_V2)
    a.label("jpe_left")
    a.addi(R_V0, R_V4, 8)
    a.cmpi(R_V5, 0)
    a.br_cc(CC_E, "jpe_first")
    a.addi(R_V2, R_V3, 8)
    a.addi(R_V3, R_V3, 16)
    a.ld32_cms(R_V2, R_V2)
    a.sub(R_V1, R_V2, R_V1)
    a.cmpl(R_V1, 0xFFFF)
    a.br_cc(CC_B, "jpe_c")
    a.movl(R_V1, 0xFFFF)
    a.label("jpe_c")
    a.ld32_cms(R_V2, R_V3)                 # instructions << 16 | fewest cycles; 0: none counted yet
    a.shli(R_V5, R_V5, 16)
    a.or_(R_V1, R_V1, R_V5)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jpe_min")
    a.xor(R_V5, R_V1, R_V2)
    a.cmpl(R_V5, 0x10000)
    a.br_cc(CC_AE, "jpe_first")            # another way through the block: not counted
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_AE, "jpe_nm")
    a.label("jpe_min")
    a.mov(R_V2, R_V1)
    a.label("jpe_nm")
    a.st32_cms(R_V3, R_V2)
    a.sub(R_V1, R_V1, R_V2)
    _rec_inc(a, 4)
    a.cmpi(R_V1, 32)
    a.br_cc(CC_AE, "jpe_h")
    _rec_inc(a, 8)
    a.label("jpe_h")
    a.cmpl(R_V1, 512)
    a.br_cc(CC_B, "jpe_first")
    _rec_inc(a, 12)
    a.label("jpe_first")
    a.ld32_cms(R_V1, R_V0)
    cst(a, "PR_CYC", R_V1)
    a.addi(R_V1, 63, -1)
    cst(a, "PR_INS", R_V1)
    a.addl(R_V0, R_STATE, OFF_J["PR_SLOT"])
    a.addi(R_V1, R_V0, OFF_J["PR_RET"] - OFF_J["PR_SLOT"])
    a.sub(R_V5, R_RET_LO, R_TICK)
    a.st32_cms(R_V0, R_V4)
    a.st32_cms(R_V1, R_V5)
    a.addi(R_V1, R_V4, 4)
    a.ld32_cms(R_V0, R_V1)
    a.addi(R_V0, R_V0, 1)
    a.st32_cms(R_V1, R_V0)
    a.ret()
    # jprof_exit (jx_out, R_RET_LO valid again): count the instructions retired since jprof_enter
    a.label("jprof_exit")
    cld(a, R_V0, "AB")
    a.testi(R_V0, AB_PROF)
    a.br_cc(CC_E, "jpx_ret")
    a.addl(R_V0, R_STATE, OFF_J["PR_SLOT"])
    a.addi(R_V1, R_V0, OFF_J["PR_RET"] - OFF_J["PR_SLOT"])
    a.ld32_cms(R_V2, R_V0)
    a.ld32_cms(R_V3, R_V1)
    a.addi(R_V2, R_V2, 12)
    a.sub(R_V3, R_RET_LO, R_V3)
    cst(a, "PR_INS", R_V3)
    a.ld32_cms(R_V0, R_V2)
    a.add(R_V0, R_V0, R_V3)
    a.st32_cms(R_V2, R_V0)
    a.label("jpx_ret")
    a.ret()
    # jprof_slot (compiler): V0 = record of the block at PC
    a.label("jprof_slot")
    a.shri(R_V1, R_PC, 1)
    a.shri(R_V0, R_PC, 1 + PROF_LOG2)
    a.xor(R_V1, R_V1, R_V0)
    a.addi(R_V3, 63, PROF_PROBES)
    a.label("jps_lp")
    a.andl(R_V1, R_V1, (1 << PROF_LOG2) - 1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jps_next")
    a.shli(R_V0, R_V1, 5)
    a.addl(R_V0, R_V0, PROF_TAB)
    a.ld32_cms(R_V2, R_V0)
    a.cmp(R_V2, R_PC)
    a.br_cc(CC_E, "jps_ret")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jps_new")
    a.label("jps_next")
    a.addi(R_V1, R_V1, 1)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "jps_lp")
    a.movl(R_V0, PROF_TAB)
    a.ret()
    a.label("jps_new")
    a.st32_cms(R_V0, R_PC)
    a.label("jps_ret")
    a.ret()
    # jprobe_in / jprobe_out: walk the ring if AB_PROBE is on; clobbers V1..V5 only
    for name, var in (("jprobe_in", "PB_IN"), ("jprobe_out", "PB_OUT")):
        a.label(name)
        a.addl(R_V1, R_STATE, OFF_J["AB"])
        a.ld32_cms(R_V1, R_V1)
        a.testl(R_V1, AB_PROBE)
        a.br_cc(CC_E, f"{name}_r")
        a.movl(R_V1, PROBE_RING)
        a.rdcsr1_tsc_lo(R_V2)
        for _ in range(PROBE_LINES):
            a.ld32_cms(R_V1, R_V1)
        a.mov(R_V1, R_V1)
        a.rdcsr1_tsc_lo(R_V3)
        a.sub(R_V3, R_V3, R_V2)
        for v, d in ((var, R_V3), *((("PB_N", None),) if var == "PB_IN" else ())):
            a.addl(R_V4, R_STATE, OFF_J[v])
            a.ld32_cms(R_V5, R_V4)
            a.addi(R_V5, R_V5, 1) if d is None else a.add(R_V5, R_V5, d)
            a.st32_cms(R_V4, R_V5)
        a.label(f"{name}_r")
        a.ret()
    # jprof_clear: empty table;  jprof_zero: zero the counts, keep the records
    for name, keep in (("jprof_clear", False), ("jprof_zero", True)):
        a.label(name)
        a.movl(R_V0, PROF_TAB)
        a.movl(R_V1, PROF_TAB + (32 << PROF_LOG2))
        a.addi(R_V2, 63, 0)
        cst(a, "PR_INS", R_V2)
        a.label(f"{name}_l")
        if not keep:
            a.st32_cms(R_V0, R_V2)
        for o in range(4, 32, 4):
            a.addi(R_V3, R_V0, o)
            a.st32_cms(R_V3, R_V2)
        a.addi(R_V0, R_V0, 32)
        a.cmp(R_V0, R_V1)
        a.br_cc(CC_B, f"{name}_l")
        a.ret()


def _ab_prof(a: M68k040Asm, name: str) -> None:
    """In the compiler: emit the profile template `name` if the AB_PROF variant is on."""
    if not JIT_TIME:
        return
    skip = a.uid("abp")
    cld(a, R_V0, "AB")
    a.testi(R_V0, AB_PROF)
    a.br_cc(CC_E, skip)
    a.call("jprof_slot")
    T(a, name, Rg(R_V0))
    a.label(skip)


def _cal_byte(a: M68k040Asm) -> None:
    """A2 = A2 << 8 | min(V5, 255)."""
    ok = a.uid("jcs")
    a.cmpl(R_V5, 255)
    a.br_cc(CC_BE, ok)
    a.movl(R_V5, 255)
    a.label(ok)
    a.shli(R_A2, R_A2, 8)
    a.or_(R_A2, R_A2, R_V5)


def _jt_clear(a: M68k040Asm, r0: int, r1: int, r2: int) -> None:
    """Empty the jump table (clobbers r0..r2, R_TMP)."""
    lp = a.uid("jtc")
    a.movl(r0, J_JT)
    a.movl(r1, J_JT + 8 * J_JT_ENTRIES)
    a.movl(r2, TLB_INVALID)
    a.label(lp)
    for i in range(4):
        if i:
            a.addi(R_TMP, r0, 8 * i)
        a.st32_cms(R_TMP if i else r0, r2)
    a.addi(r0, r0, 32)
    a.cmp(r0, r1)
    a.br_cc(CC_B, lp)


def emit_jit_mapping_change(a: M68k040Asm) -> None:
    """Hook for what drops cached instruction mappings without starting a new soft-TLB generation
    (clobbers V0..V2, R_TMP)."""
    if a.JIT:
        _jt_clear(a, R_V0, R_V1, R_V2)
        jit_stale(a, 1)


def jit_stale(a: M68k040Asm, bit: int) -> None:
    """Blocks with code of several pages rely on the soft-TLB generation: start a new one (bit = 1), or the
    generations begin again and old ones could come back: drop all translations (2).  Done before translated code runs
    again (jd_look2).  Clobbers V0, R_TMP."""
    u = a.uid("jxst")
    cld(a, R_V0, "XP_USED")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, u)
    cld(a, R_V0, "XP_STALE")
    a.ori(R_V0, R_V0, bit)
    cst(a, "XP_STALE", R_V0)
    a.label(u)


def _jt_index(a: M68k040Asm) -> None:
    """V0 = jump-table entry for R_PC, V1 = its tag (JKEY must be set)."""
    a.andl(R_V0, R_PC, 2 * J_JT_ENTRIES - 2)
    a.shli(R_V0, R_V0, 2)
    a.addl(R_V0, R_V0, J_JT)
    a.andl(R_V1, R_PC, -2 * J_JT_ENTRIES & MASK32)
    a.or_(R_V1, R_V1, JKEY)


def _guest_regs(a, *, load: bool) -> None:
    """Load all guest registers from / store them to the CPU state block (clobbers V0..V3; `a`: a packer)."""
    tmp = (R_V0, R_V1, R_V2, R_V3)
    for g in range(16):
        t = tmp[g & 3]
        a.addi(t, R_STATE, OFF_D0 + 4 * g)
        if load:
            a.ld32_cms(gh(g), t)
        else:
            a.st32_cms(t, gh(g))


def _stat(a: M68k040Asm, name: str) -> None:
    if JIT_STATS:
        _inc(a, name)


def emit_jit_shared(a: M68k040Asm) -> None:
    """The one way into translated code and the ways out of it.

    While translated code runs, the guest registers live in host registers (gh) from block to block
    and the state block is stale; see KIND, XFA, XFB, JKEY for the flags.

      jx_enter  A0 = block entry; R_PC, R_SR, R_RET_LO, R_TICK and the state block are valid
      jx_look   R_PC = target: go to its translation, registers live, if the jump table has it
      jx_int    R_PC = instruction the interpreter has to execute (R_TICK allows it)
      jx_slow   R_PC = start of a block the countdown does not allow to run (jx_slow1: one of the first stage)
      jx_out    V4 = address of the `ch` branch to patch, R_PC = target on the same page"""
    from m68k040_pack import PackAsm

    p = PackAsm(a)
    if JIT_TIME:
        a.label("jx_enter")
        emit_phase(a, PH_JIT)
        a.br("jx_enter1")
    p.entry("jx_enter1" if JIT_TIME else "jx_enter")
    p.mtlr(R_A0)
    p.shri(JKEY, R4_SKEY, 1)
    p.shri(XFB, R_SR, 4)
    if JIT_STATS:
        cst(p, "JENT", R_RET_LO)
    p.add(R_RET_LO, R_RET_LO, R_TICK)
    p.andi(XFB, XFB, 1)
    p.addi(XFA, 63, 0)
    p.addi(KIND, 63, K_NONE)
    p.movl(BSWAP, 0x00FF00FF)
    _guest_regs(p, load=True)
    p.ret()

    # shared by every exit whose target is not known at compile time or lies on another page
    p.entry("jx_look")
    _jt_index(p)
    p.addi(R_V2, R_V0, 4)
    p.ld32_cms(R_V3, R_V0)
    p.ld32_cms(R_V4, R_V2)
    p.mtlr(R_V4)                           # early: the tag check fills the gap before the return
    p.cmp(R_V3, R_V1)
    p.br_cc(CC_NE, "jx_main", ext=True)    # (no call there before the guest registers are stored)
    p.ret()
    # not in the jump table: what the dispatcher would find, without storing the guest registers and loading them
    # again.  Everything it checks is checked here; what is not found goes there.
    p.entry("jx_main")
    p.shri(R_V2, R_PC, 10)
    p.andl(R_V1, R_PC, 0xFFFFF001)
    p.andl(R_V2, R_V2, 0x3FFC)
    p.or_(R_V1, R_V1, R4_SKEY)
    p.add(R_V3, R_V2, R4_ITAG)
    p.add(R_V2, R_V2, R4_IADD)
    p.addl(R_V0, R_STATE, OFF_J["XP_STALE"])
    p.ld32_cms(R_V4, R_V3)
    p.ld32_cms(R_A0, R_V2)
    p.ld32_cms(R_V5, R_V0)
    p.cmp(R_V4, R_V1)
    p.br_cc(CC_NE, "jx_miss", ext=True)
    p.add(XH, R_PC, R_A0)                  # host address
    p.cmpi(R_V5, 0)
    p.br_cc(CC_NE, "jx_miss", ext=True)
    p.cmpl(XH, J_HOST_MAX)
    p.shri(R_V3, XH, 1)
    p.br_cc(CC_AE, "jx_miss", ext=True)
    p.shri(R_V4, XH, 11)
    p.shri(R_V5, XH, 12)
    p.xor(R_V3, R_V3, R_V4)
    p.shli(R_V5, R_V5, 3)
    p.andl(R_V3, R_V3, J_TB_ENTRIES // J_TB_WAYS - 1)
    p.addl(R_V5, R_V5, J_PAGES + 4)
    p.shli(R_V3, R_V3, 6)
    p.addl(R_V3, R_V3, J_TB)
    p.ld32_cms(R_V5, R_V5)                 # page generation
    p.addi(XA, R_V3, 16)
    p.addi(XB, R_V3, 32)
    p.addi(XI, R_V3, 48)
    p.ld32_cms(R_V0, R_V3)
    p.ld32_cms(R_V1, XA)
    p.ld32_cms(R_V2, XB)
    p.ld32_cms(R_V4, XI)
    p.cmp(R_V0, XH)
    p.br_cc(CC_E, "jxm_hit")
    p.mov(R_V3, XA)
    p.cmp(R_V1, XH)
    p.br_cc(CC_E, "jxm_hit")
    p.mov(R_V3, XB)
    p.cmp(R_V2, XH)
    p.br_cc(CC_E, "jxm_hit")
    p.mov(R_V3, XI)
    p.cmp(R_V4, XH)
    p.br_cc(CC_NE, "jx_miss", ext=True)
    p.label("jxm_hit")
    p.addi(R_V0, R_V3, 4)
    p.addi(R_V1, R_V3, 12)
    p.addi(R_V2, R_V3, 8)
    p.ld32_cms(R_V0, R_V0)                 # vpc
    p.ld32_cms(R_V1, R_V1)                 # generation
    p.ld32_cms(R_A0, R_V2)                 # code / count
    p.cmp(R_V0, R_PC)
    p.br_cc(CC_NE, "jx_miss", ext=True)
    p.cmp(R_V1, R_V5)
    p.br_cc(CC_NE, "jx_miss", ext=True)
    p.cmpl(R_A0, 0x1000)
    p.br_cc(CC_B, "jx_miss", ext=True)
    p.mtlr(R_A0)
    _jt_index(p)
    p.addi(R_V2, R_V0, 4)
    p.st32_cms(R_V0, R_V1)
    p.st32_cms(R_V2, R_A0)
    p.ret()
    p.finish()
    _emit_traps(a)

    # V4: 0 = jx_int, 1 = jx_slow, 2 = jx_miss, 3 = jx_slow1, else the `ch` slot
    a.label("jx_int")
    a.addi(R_V4, 63, 0)
    a.br("jx_out")
    a.label("jx_miss")
    a.addi(R_V4, 63, 2)
    a.br("jx_out")
    a.label("jx_slow1")
    a.addi(R_V4, 63, 3)
    a.br("jx_out")
    a.label("jx_slow")
    a.addi(R_V4, 63, 1)
    a.br("jx_out")
    p.entry("jx_out")
    p.addi(BSWAP, 63, 0)
    p.sub(R_RET_LO, R_RET_LO, R_TICK)
    _guest_regs(p, load=False)
    _x_to_sr(p)
    p.br("jx_out1", ext=True)
    p.finish()
    a.label("jx_out1")
    if JIT_STATS or JIT_TIME:
        a.mov(R_A0, R_V4)                  # (A0..A2 = XW, CCD, CCS)
        a.cmpi(KIND, K_NONE)
        a.br_cc(CC_E, "jxo_nf0")
        a.call("jm_dyn")
        a.label("jxo_nf0")
        if JIT_TIME:
            a.call("jprof_exit")
        cld(a, R_V0, "JENT")
        cld(a, R_V1, "ST_JRET")
        a.sub(R_V0, R_RET_LO, R_V0)
        a.add(R_V1, R_V1, R_V0)
        cst(a, "ST_JRET", R_V1)
        a.mov(R_V4, R_A0)
    else:
        a.cmpi(KIND, K_NONE)
        a.br_cc(CC_E, "jxo_nf")
        a.mov(R_A0, R_V4)
        a.call("jm_dyn")
        a.mov(R_V4, R_A0)
        a.label("jxo_nf")
    a.mov(R4_IPC, R_PC)
    a.cmpi(R_V4, 3)
    a.br_cc(CC_E, "jxo_heat")
    a.cmpi(R_V4, 1)
    a.br_cc(CC_A, "jxo_to")
    a.br_cc(CC_E, "jxo_slow")
    _stat(a, "ST_XI")
    a.addi(R_V0, 63, 1)
    cst(a, "FORCE", R_V0)                  # look up the instruction after this one
    a.br("ml_exec_i")
    # An event is due and PC is the head of a first-stage block: the more often, the more time goes there.  From
    # JIT_HOT_SAMPLES on the dispatcher has it translated once more.  Till then the old block goes on, and
    # after that its head leads to the new one (jd_cok).
    a.label("jxo_heat")
    a.andl(R_V1, R_PC, 0xFFFFF000)
    a.cmp(R_V1, R4_FKEY)
    a.br_cc(CC_E, "jxh_page")
    _tlb_lookup(a, R_PC, 0xFFFFF000, R4_ITAG, R4_IADD, "jxo_slow")
    a.andl(R4_FKEY, R_PC, 0xFFFFF000)
    a.mov(R4_FADD, R_V0)
    a.label("jxh_page")
    a.add(R_A0, R_PC, R4_FADD)
    a.call("jit_heat")
    a.br_cc(CC_NE, "jxh_other")
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_V0, R_V1)
    a.cmpi(R_V1, JIT_HOT_SAMPLES)
    a.br_cc(CC_B, "jxo_slow")
    a.push(R_V0)
    _tb_probe(a, "jxh_none", "jxh_none")
    a.pop(R_V0)
    a.cmpl(R_A0, 0x1000)
    a.br_cc(CC_B, "jxo_slow")
    a.addi(R_V0, R_V0, 4)
    a.st32_cms(R_V0, R_A0)
    a.addi(R_V3, R_V3, 8)
    a.addl(R_V0, 63, 0xFE)                 # (one short of any threshold)
    a.st32_cms(R_V3, R_V0)
    a.br("jxo_slow")
    a.label("jxh_none")
    a.pop(R_V0)
    a.br("jxo_slow")
    a.label("jxh_other")                   # another block's place: ours when that one has cooled down
    a.addi(R_V1, R_V1, -1)
    a.st32_cms(R_V0, R_V1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_G, "jxo_slow")
    a.addi(R_V1, 63, 1)
    a.st32_cms(R_V0, R_V1)
    a.addi(R_V1, R_V0, 4)
    a.st32_cms(R_V1, 63)
    a.addi(R_V1, R_V0, -4)
    a.st32_cms(R_V1, R_PC)
    a.addi(R_V1, R_V0, -8)
    a.st32_cms(R_V1, R_A0)
    a.label("jxo_slow")
    a.cmpi(R_TICK, 0)
    a.br_cc(CC_LE, "ml_event")
    a.ld_st(R_V0, OFF4_EARLY)              # rather than interpret what is left of the countdown
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ml_exec_i")
    cld(a, R_V0, "EARLY_AT")               # (unless the last one did not give us more than that)
    a.cmp(R_V0, R_RET_LO)
    a.br_cc(CC_E, "ml_exec_i")
    cst(a, "EARLY_AT", R_RET_LO)
    a.br("ml_event")

    # a guard for other pages failed: V4 = the block's record in J_XPT, R_PC = where to go on.  Are the pages what
    # they were?  Then the guard passes from now on, else the block goes.  This time it leaves the block either way.
    a.label("jx_xpg")
    XR, XI_, XC = R_V4, R_V5, XH
    a.addi(R_V0, XR, XP_N)
    a.ld32_cms(XC, R_V0)
    a.addi(XI_, XR, XP_PG)
    a.label("jxp_lp")
    a.ld32_cms(R_V1, XI_)                  # guest page
    a.shri(R_V2, R_V1, 10)
    a.andl(R_V2, R_V2, 0x3FFC)
    a.add(R_V3, R_V2, R4_ITAG)
    a.ld32_cms(R_V3, R_V3)
    a.or_(R_V0, R_V1, R4_SKEY)
    a.cmp(R_V3, R_V0)
    a.br_cc(CC_NE, "jx_look")              # not known: the next time
    a.add(R_V3, R_V2, R4_IADD)
    a.ld32_cms(R_V3, R_V3)
    a.add(R_V3, R_V3, R_V1)                # host page
    a.addi(R_V0, XI_, 4)
    a.ld32_cms(R_V0, R_V0)
    a.cmp(R_V0, R_V3)
    a.br_cc(CC_NE, "jxp_kill")
    a.shri(R_V3, R_V3, 9)
    a.addl(R_V3, R_V3, J_PAGES + 4)
    a.ld32_cms(R_V3, R_V3)
    a.addi(R_V0, XI_, 8)
    a.ld32_cms(R_V0, R_V0)
    a.cmp(R_V0, R_V3)
    a.br_cc(CC_NE, "jxp_kill")
    a.addi(XI_, XI_, 12)
    a.addi(XC, XC, -1)
    a.cmpi(XC, 0)
    a.br_cc(CC_NE, "jxp_lp")
    a.addi(R_V0, XR, XP_COUNT)
    a.ld32_cms(R_V1, R_V0)
    a.cmpl(R_V1, XP_MAX_CHECKS)
    a.br_cc(CC_AE, "jxp_kill")
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_V0, R_V1)
    a.addi(R_V0, XR, XP_KEY)               # the guards: literal = old key, next word ALU0 cmpl JKEY
    a.ld32_cms(R_V3, R_V0)
    a.st32_cms(R_V0, JKEY)
    a.ld32_cms(R_V0, XR)
    a.mov(XI_, R_V0)
    a.addi(XC, XR, XP_END)
    a.ld32_cms(XC, XC)
    a.movl(R_V4, _imm(0x1F3, 62, JKEY, 0))
    a.label("jxp_sc")
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V2, R_V0, 4)
    a.ld32_cms(R_V2, R_V2)
    a.andl(R_V2, R_V2, 0x1FFFFFFF)
    a.cmp(R_V2, R_V4)
    a.br_cc(CC_NE, "jxp_nx")
    a.cmp(R_V1, R_V3)
    a.br_cc(CC_NE, "jxp_nx")
    a.st32_cms(R_V0, JKEY)
    a.label("jxp_nx")
    a.addi(R_V0, R_V0, 8)
    a.cmp(R_V0, XC)
    a.br_cc(CC_B, "jxp_sc")
    for r in (R_A0, R_A1, R_A2):           # (XW and the flags of the translated code)
        a.push(r)
    a.mov(R_A0, XI_)
    a.mov(R_A1, XC)
    a.call("jit_publish")
    a.br("jxp_out")
    # its entry in the translation table counts from 1 again, and the block sends whoever still comes to jx_look
    a.label("jxp_kill")
    for r in (R_A0, R_A1, R_A2):
        a.push(r)
    a.ld32_cms(R_A0, XR)
    a.addi(R_V0, XR, XP_TBE)
    a.ld32_cms(R_V2, R_V0)
    a.addi(R_V0, R_V2, 8)
    a.ld32_cms(R_V1, R_V0)
    a.cmp(R_V1, R_A0)
    a.br_cc(CC_NE, "jxp_k1")
    a.addi(R_V1, 63, 1)
    a.st32_cms(R_V0, R_V1)
    a.label("jxp_k1")
    a.addi(R_V0, XR, XP_PC)
    a.ld32_cms(R_V0, R_V0)
    a.addi(R_V1, R_A0, 4)
    a.addi(R_V2, R_A0, 8)
    a.addi(R_V3, R_A0, 12)
    a.st32_cms(R_A0, R_V0)                 # {R_PC = its PC} {br jx_look}
    a.movl(R_V0, 0xC0000000 | _imm(0x183, R_PC, 63, 0))
    a.st32_cms(R_V1, R_V0)
    a.movl(R_V0, 0x80000000 | (M040_CODE_BASE + a._labels["jx_look"]) >> 3)
    a.st32_cms(R_V2, R_V0)
    a.movl(R_V0, 0xE0000000 | TM5_NOP)
    a.st32_cms(R_V3, R_V0)
    a.addi(R_A1, R_A0, 16)
    a.call("jit_publish")
    _jt_clear(a, R_V0, R_V1, R_V2)
    a.label("jxp_out")
    for r in (R_A2, R_A1, R_A0):
        a.pop(r)
    a.br("jx_look")
    a.label("jxo_to")
    a.cmpi(R_TICK, 0)
    a.br_cc(CC_LE, "ml_event")
    a.cmpi(R_V4, 2)
    a.br_cc(CC_NE, "jit_chain")
    _stat(a, "ST_XM")
    a.br("ml_exec")


def emit_jit_mem(a: M68k040Asm) -> None:
    """Guest memory accesses of translated code that are not simple loads and stores (those are inline), shared by
    all blocks.

      jm_prn, jm_pwn   XI = host address of XA for XB + 2 bytes; jm_pw1 for one byte
      jm_lhp2/4        XV = [XI], XI += size       jm_shp1/2/4   [XI] = XV, the same
      jm_ss1/2/4       [SS_ADDR] = SS_VAL (in memory byte order): a store that the hardware TLB refused

    jm_p* and jm_ss* come back "equal" if they did it, "not equal" (nothing changed) if the soft TLB has
    no entry or the access crosses a page.  Stores into a page that holds translations (tag | JIT_WTAG_CODE)
    go ahead unless they hit a chunk with translated code (`jm_wcode`).  A 4-byte host-address access at 2 mod 4
    (the 68k stack is only word aligned) is split: the CPU wants naturally aligned ones.
    Clobbered: XA (= address), XH, V0-V5, TMP*, LR; the rest stays.  jm_ss* keep everything."""
    from m68k040_pack import PackAsm

    p = PackAsm(a)
    H, K = R_TMP, R_TMP2

    def index(z: int, n: int | None, rw: str, split: str = "") -> None:
        """V0 = host - guest addend, V4 = tag, V1 = tag wanted: the page of the last word, so that the
        page of XA does not match if the access crosses it.  `split`: go there if XA is 2 mod 4."""
        tag, add = (R4_RTAG, R4_RADD) if rw == "r" else (R4_WTAG, R4_WADD)
        if split:
            p.testi(XA, 2)
        p.shri(R_V2, XA, 10)
        if n is None:
            p.add(R_V1, XA, XB)
        elif n:
            p.addi(R_V1, XA, n)
        p.andl(R_V2, R_V2, 0x3FFC)
        p.add(R_V3, R_V2, add)
        p.add(R_V2, R_V2, tag)
        p.andl(R_V1, XA if n == 0 else R_V1, 0xFFFFF000 if z == 1 else 0xFFFFF001)
        p.or_(R_V1, R_V1, R4_SKEY)
        if split:
            p.br_cc(CC_NE, split)

    def probe(miss: str, split: bool = False) -> None:
        p.ld32_cms(R_V0, R_V3)
        p.ld32_cms(R_V4, R_V2)
        p.add(H, XA, R_V0)
        if split:
            p.addi(R_V3, H, 2)
        p.cmp(R_V4, R_V1)
        p.br_cc(CC_NE, miss, ext=miss == "jm_wcode")

    def swap32(d: int, x: int, t1: int, t2: int) -> None:      # K = 0x00FF00FF
        p.roli(t1, x, 8)
        p.and_(t2, x, K)
        p.and_(t1, t1, K)
        p.roli(t2, t2, 24)
        p.or_(d, t1, t2)

    def swap16(d: int, x: int, t1: int, t2: int) -> None:      # K = 0xFF
        p.shri(t1, x, 8)
        p.and_(t2, x, K)
        p.and_(t1, t1, K)
        p.shli(t2, t2, 8)
        p.or_(d, t1, t2)

    def load2(h: int) -> None:             # (literal masks: the sub-word audit has to see them)
        p.ld16_raw(XV, h)
        p.shri(R_V4, XV, 8)
        p.andl(R_V5, XV, 0xFF)
        p.andl(R_V4, R_V4, 0xFF)
        p.shli(R_V5, R_V5, 8)
        p.or_(XV, R_V4, R_V5)

    def load4(h: int, h2: int, split: bool) -> None:
        if split:
            p.ld16_raw(R_V4, h)
            p.ld16_raw(R_V5, h2)
            p.andl(R_V4, R_V4, 0xFFFF)     # silicon (quirk 2.1): bits 31:16 are not written
            p.shli(R_V5, R_V5, 16)
            p.or_(XV, R_V4, R_V5)
        else:
            p.ld32_phys(XV, h)
        p.movl(K, 0x00FF00FF)
        swap32(XV, XV, R_V4, R_V5)

    # ---- host addresses ----
    p.entry("jm_prn")
    index(2, None, "r")
    probe("jm_miss")
    p.mov(XI, H)
    p.ret()
    p.label("jm_miss", loop=True)          # (every probe's miss: "not equal" goes back)
    p.ret()
    for name, z in (("pwn", 2), ("pw1", 1)):
        p.entry(f"jm_{name}")
        index(z, None if z == 2 else 0, "w")
        if z == 2:
            p.addi(XH, XB, 1)
        else:
            p.addi(XH, 63, 0)
        probe("jm_wcode")
        p.mov(XI, H)
        p.ret()

    # ---- accesses through one ----
    p.entry("jm_lhp2", align=32)
    load2(XI)
    p.addi(XI, XI, 2)
    p.ret()
    p.entry("jm_lhp4")
    p.testi(XI, 2)
    p.mov(H, XI)
    p.br_cc(CC_NE, "jm_lhp4_2")
    for split in (False, True):
        if split:
            p.label("jm_lhp4_2")
            p.addi(R_V3, XI, 2)
        p.addi(XI, XI, 4)
        load4(H, R_V3, split)
        p.ret()
    p.entry("jm_shp1", align=32)
    p.st8_guest(XI, XV)
    p.ret()
    p.entry("jm_shp2", align=32)
    p.movl(K, 0xFF)
    p.mov(H, XI)
    swap16(R_V5, XV, R_V4, R_V5)
    p.addi(XI, XI, 2)
    p.st16_guest(H, R_V5)
    p.ret()
    p.entry("jm_shp4")
    p.movl(K, 0x00FF00FF)
    p.testi(XI, 2)
    p.mov(H, XI)
    p.addi(XI, XI, 4)
    swap32(R_V5, XV, R_V4, R_V5)
    p.br_cc(CC_NE, "jm_shp4_2")
    p.st32_guest(H, R_V5)
    p.ret()
    p.label("jm_shp4_2")
    p.addi(R_V3, H, 2)
    p.shri(R_V4, R_V5, 16)
    p.st16_guest(H, R_V5)
    p.st16_guest(R_V3, R_V4)
    p.ret()

    # ---- stores that the hardware TLB refused, called from the store stubs of translated code ----
    # No write entry in the soft TLB ("not equal": the interpreter does the instruction), a page that a load had
    # installed read-only, or a page with translations.  Every store into one of those traps (about 250 cycles),
    # and Mac OS keeps code and data in the same heap pages: 1.8 million traps in 450 M instructions of the boot,
    # 94% of them from 1000 places.  So one in 16 redirects its place, the molecule SS_MOL, straight to the stub,
    # for as long as the translation lives.  The stub is then entered with SS_MOL = 0.
    SAVED = (R_V0, R_V1, R_V2, R_V3, R_TMP)

    def ss_out(ok: bool) -> None:
        for i in range(len(SAVED) - 1, 0, -1):
            p.addi(SAVED[i], R_SP, 4 * i)
            p.ld32_cms(SAVED[i], SAVED[i])
        p.ld32_cms(R_V0, R_SP)
        p.cmpi(63, 0 if ok else 1)
        p.addi(R_SP, R_SP, 4 * len(SAVED))
        p.ret(drain=True)

    for z in (4, 2, 1):
        store = {1: p.st8_guest, 2: p.st16_guest, 4: p.st32_guest}[z]
        p.entry(f"jm_ss{z}")
        p.addi(R_SP, R_SP, -4 * len(SAVED))
        p.st32_cms(R_SP, R_V0)
        for i in range(1, len(SAVED)):
            p.addi(SAVED[i - 1], R_SP, 4 * i)
            p.st32_cms(SAVED[i - 1], SAVED[i])
        p.shri(R_V2, SS_ADDR, 10)
        p.addi(R_V1, SS_ADDR, z - 1)           # (the page of the last byte: no match if it is another one)
        p.andl(R_V2, R_V2, 0x3FFC)
        p.andl(R_V1, R_V1, 0xFFFFF000)
        p.add(R_V3, R_V2, R4_WADD)
        p.or_(R_V1, R_V1, R4_SKEY)
        p.add(R_V2, R_V2, R4_WTAG)
        p.ld32_cms(R_V3, R_V3)
        p.ld32_cms(R_V2, R_V2)
        p.add(R_V3, R_V3, SS_ADDR)             # host address
        p.cmp(R_V2, R_V1)
        p.br_cc(CC_NE, f"jm_ss{z}_c")
        store(R_V3, SS_VAL)
        p.label(f"jm_ss{z}_ok", loop=True)
        ss_out(True)
        p.label(f"jm_ss{z}_c")
        p.ori(R_V1, R_V1, JIT_WTAG_CODE)
        p.cmp(R_V2, R_V1)
        p.shri(R_V0, R_V3, 12)
        p.br_cc(CC_NE, "jm_ss_no", ext=True)
        p.shli(R_V0, R_V0, 3)
        p.addl(R_V0, R_V0, J_PAGES)
        p.ld32_cms(R_V0, R_V0)                 # chunk mask (the page is below J_HOST_MAX: it is tagged)
        p.addi(R_V2, R_V3, z - 1)
        p.shri(R_V1, R_V3, 7)
        p.shri(R_V2, R_V2, 7)
        p.andi(R_V1, R_V1, 31)
        p.andi(R_V2, R_V2, 31)
        p.srl(R_V1, R_V0, R_V1)
        p.srl(R_V2, R_V0, R_V2)
        p.or_(R_V1, R_V1, R_V2)
        p.testi(R_V1, 1)
        p.br_cc(CC_NE, f"jm_ss{z}_x")
        p.label(f"jm_ss{z}_s", loop=True)
        store(R_V3, SS_VAL)
        p.cmpi(SS_MOL, 0)
        p.br_cc(CC_E, f"jm_ss{z}_ok")
        p.addl(R_V1, R_STATE, OFF_J["ST_HWDIV"])
        p.ld32_cms(R_V0, R_V1)
        p.addi(R_V0, R_V0, 1)
        p.st32_cms(R_V1, R_V0)
        p.testi(R_V0, 15)
        p.br_cc(CC_NE, f"jm_ss{z}_ok")
        p.br("jm_ss_redir", ext=True)
        p.label(f"jm_ss{z}_x")                 # code in the same chunk: the exact map
        p.shri(R_V0, R_V3, 12)
        p.shli(R_V0, R_V0, 2)
        p.addl(R_V0, R_V0, J_FIDX)
        p.ld32_cms(R_V0, R_V0)
        p.cmpi(R_V0, 0)
        p.br_cc(CC_E, "jm_ss_no", ext=True)
        for k in {1: (0,), 2: (0, 1), 4: (0, 2, 3)}[z]:
            p.addi(R_V1, R_V3, k)
            p.andl(R_V1, R_V1, 0xFFF)
            p.shri(R_V2, R_V1, 6)
            p.shri(R_V1, R_V1, 1)
            p.shli(R_V2, R_V2, 2)
            p.add(R_V2, R_V2, R_V0)
            p.ld32_cms(R_V2, R_V2)
            p.andi(R_V1, R_V1, 31)
            p.srl(R_V2, R_V2, R_V1)
            p.testi(R_V2, 1)
            p.br_cc(CC_NE, "jm_ss_no", ext=True)
        p.br(f"jm_ss{z}_s")
    for ok in (True, False):
        p.entry("jm_ss_ok" if ok else "jm_ss_no")
        ss_out(ok)
    p.finish()

    # one molecule of translated code (SS_MOL) := {branch behind the first molecule of the store's stub, our
    # caller | SS_MOL = 0}; m68k040_jit_opt lays the stub out
    a.label("jm_ss_redir")
    a.mflr(R_V0)
    for r in (R_LR, R_TMP, R_TMP2, R_A0, R_A1, R_V0):   # (A0, A1: XW and CCD of the translated code)
        a.push(r)
    a.addi(R_V0, R_V0, -SS_STUB_CALL)
    a.shri(R_V0, R_V0, 3)
    a.andl(R_V0, R_V0, 0x7FFFFF)
    a.orl(R_V0, R_V0, 0x80000000)
    a.movl(R_V1, 0xE0000000 | _addi(SS_MOL, 63, 0))
    a.addi(R_V2, SS_MOL, 4)
    a.st32_cms(SS_MOL, R_V0)
    a.st32_cms(R_V2, R_V1)
    a.mov(R_A0, SS_MOL)
    a.addi(R_A1, SS_MOL, 8)
    a.call("jit_publish")
    for r in (R_V0, R_A1, R_A0, R_TMP2, R_TMP, R_LR):
        a.pop(r)
    a.mtlr(R_V0)
    a.br("jm_ss_ok")

    # ---- write probe failed (V0 = addend, V1 = tag wanted, V4 = tag, XA, XH = bytes - 1) ----
    # a page that holds translations is still writable from here if the bytes miss every translated
    # 128-byte chunk
    a.label("jm_wcode")
    a.ori(R_V1, R_V1, JIT_WTAG_CODE)
    a.cmp(R_V4, R_V1)
    a.br_cc(CC_NE, "jm_miss")
    a.add(R_V3, XA, R_V0)
    a.mov(R_V4, XH)
    a.mflr(R_LR)
    a.call("jit_wchk")
    a.mtlr(R_LR)
    a.cmpi(R_V5, 0)
    a.br_cc(CC_NE, "jm_miss")
    a.mov(XI, R_V3)
    a.cmp(63, 63)
    a.ret()


def emit_jit_chain(a: M68k040Asm) -> None:
    """`jit_chain` (from a `ch` exit through jx_out: V4 = address of its branch word, R_PC = target on
    the exiting block's page, guest state written back): patch the branch to the target's translation
    if there is one, else continue in the dispatcher.

    Chaining is restricted to the exiting block's own page: its mapping and page generation are then
    the target's too, so a chained jump can never reach a stale or differently mapped translation (an
    SMC invalidation of the page invalidates the source as well; translated code itself cannot change
    the mapping)."""
    a.label("jit_chain")
    _stat(a, "ST_XC")
    emit_phase(a, PH_CHAIN)
    if JIT_TIME:
        cld(a, R_V1, "AB")
        a.testi(R_V1, AB_NOCHAIN)
        a.br_cc(CC_NE, "ml_exec")
    a.push(R_V4)
    a.andl(R_V1, R_PC, 0xFFFFF000)
    a.cmp(R_V1, R4_FKEY)
    a.br_cc(CC_E, "jch_page")
    _tlb_lookup(a, R_PC, 0xFFFFF000, R4_ITAG, R4_IADD, "jch_none")
    a.andl(R4_FKEY, R_PC, 0xFFFFF000)
    a.mov(R4_FADD, R_V0)
    a.label("jch_page")
    _tb_probe(a, "jch_none", "jch_none")
    a.cmpl(R_A0, 0x1000)
    a.br_cc(CC_B, "jch_none")
    a.pop(R_V0)
    a.ld32_cms(R_V1, R_V0)                 # (keeps the condition of a conditional branch)
    a.shri(R_V2, R_A0, 3)
    a.andl(R_V1, R_V1, 0xFF800000)
    a.andl(R_V2, R_V2, 0x7FFFFF)
    a.or_(R_V1, R_V1, R_V2)
    a.st32_cms(R_V0, R_V1)
    a.push(R_A0)
    a.mov(R_A0, R_V0)
    a.addi(R_A1, R_V0, 4)
    a.call("jit_publish")
    cld(a, R_V0, "ST_CHAIN")
    a.addi(R_V0, R_V0, 1)
    cst(a, "ST_CHAIN", R_V0)
    a.pop(R_A0)
    a.br("jx_enter")
    a.label("jch_none")
    a.pop(R_V0)
    a.br("ml_exec")


def emit_jit_copy_run(a: M68k040Asm) -> None:
    """`op_2j`, in front of the interpreter's MOVE.L: MOVE.L (An),(Am)+ from the disk controller's pseudo-DMA port and
    MOVE.L (Am)+,(An) to it.  Drivers move all disk data with unrolled runs of these, so the same instruction
    is repeated here for as long as it follows itself.  The rest (first access to a page, translated code in the
    destination, another device, an odd address) goes to `op_2`.  Nothing here can fault: the port answers every
    access and both translations are in the soft TLB."""
    from m68k040_pack import PackAsm
    from m68k_stage2_bus import OFF_A0
    from m68k040_stage2 import TLB_DEV_R, TLB_DEV_W
    from quadra_stage2_common import IO_ESP_PDMA

    a.label("op_2j")
    a.andl(R_V0, R_INSN, 0xF1F8)
    a.cmpl(R_V0, 0x20D0)
    a.br_cc(CC_E, "jcr_rd")
    a.cmpl(R_V0, 0x2098)
    a.br_cc(CC_E, "jcr_wr")
    a.br("op_2")
    p = PackAsm(a)
    PA, VA, HA, RAW, FX = R_T0, R_T1, R_T2, R_T3, R_T4      # &A[m], A[m], its host address, opcode as fetched, A[n]
    for rd in (True, False):
        k = "jcr_rd" if rd else "jcr_wr"
        p.entry(k)
        lo, hi = R_V0, R_V1
        p.shli(lo, R_INSN, 2)
        p.shri(hi, R_INSN, 7)
        p.andi(lo, lo, 0x1C)
        p.andi(hi, hi, 0x1C)
        p.cmp(lo, hi)
        p.br_cc(CC_E, "op_2", ext=True)
        fx, inc = (lo, hi) if rd else (hi, lo)
        p.add(fx, fx, R_STATE)
        p.add(PA, inc, R_STATE)
        p.addi(fx, fx, OFF_A0)
        p.addi(PA, PA, OFF_A0)
        p.ld32_cms(FX, fx)
        p.shri(R_V2, R_INSN, 8)
        p.andl(RAW, R_INSN, 0xFF)
        p.shli(RAW, RAW, 8)
        p.or_(RAW, RAW, R_V2)
        # the port: a device page's entry in the soft TLB, physical address 0x5[0-3]xxxxxx with IO_ESP_PDMA in the low 18 bits
        p.shri(R_V2, FX, 10)
        p.andl(R_V1, FX, 0xFFFFF003)
        p.andl(R_V2, R_V2, 0x3FFC)
        p.or_(R_V1, R_V1, R4_SKEY)
        p.add(R_V3, R_V2, R4_RTAG if rd else R4_WTAG)
        p.add(R_V2, R_V2, R4_RADD if rd else R4_WADD)
        p.ld32_cms(R_V3, R_V3)
        p.ld32_cms(R_V2, R_V2)
        p.xor(R_V3, R_V3, R_V1)
        p.cmpi(R_V3, TLB_DEV_R if rd else TLB_DEV_W)
        p.add(R_V2, R_V2, FX)
        p.br_cc(CC_NE, "op_2", ext=True)
        p.andl(R_V2, R_V2, 0xFC03FFFF)
        p.cmpl(R_V2, 0x50000000 | IO_ESP_PDMA)
        p.br_cc(CC_NE, "op_2", ext=True)
        p.testi(FX, 3)
        p.br_cc(CC_NE, "op_2", ext=True)
        # the memory side
        p.label(f"{k}_pg", loop=True)
        p.ld32_cms(VA, PA)
        p.shri(R_V2, VA, 10)
        p.addi(R_V1, VA, 2)                    # (the page of the second word)
        p.andl(R_V2, R_V2, 0x3FFC)
        p.andl(R_V1, R_V1, 0xFFFFF001)
        p.add(R_V3, R_V2, R4_WTAG if rd else R4_RTAG)
        p.add(R_V2, R_V2, R4_WADD if rd else R4_RADD)
        p.or_(R_V1, R_V1, R4_SKEY)
        p.ld32_cms(R_V3, R_V3)
        p.ld32_cms(R_V2, R_V2)
        p.cmp(R_V3, R_V1)
        p.add(HA, VA, R_V2)
        p.br_cc(CC_NE, "op_2", ext=True)
        p.label(f"{k}_lp", loop=True)
        p.testi(HA, 2)
        if rd:
            p.addi(R_A2, 63, 4)
            p.call("pdma_rd")
            p.testi(HA, 2)
            p.mov(R_A0, R_V0)
            p.addi(R_V4, HA, 2)
        else:
            p.addi(R_V4, HA, 2)
            p.br_cc(CC_NE, f"{k}_h")
            p.ld32_phys(R_A0, HA)
            p.br(f"{k}_got")
            p.label(f"{k}_h")
            p.ld16_raw(R_V2, HA)
            p.ld16_raw(R_V3, R_V4)
            p.andl(R_V2, R_V2, 0xFFFF)
            p.shli(R_V3, R_V3, 16)
            p.or_(R_A0, R_V2, R_V3)
            p.label(f"{k}_got")
        p.roli(R_V2, R_A0, 8)
        p.andl(R_V3, R_A0, 0x00FF00FF)
        p.andl(R_V2, R_V2, 0x00FF00FF)
        p.roli(R_V3, R_V3, 24)
        p.or_(R_V2, R_V2, R_V3)
        if rd:
            p.br_cc(CC_NE, f"{k}_h")
            p.st32_guest(HA, R_V2)
            p.br(f"{k}_put")
            p.label(f"{k}_h")
            p.shri(R_V3, R_V2, 16)
            p.st16_guest(HA, R_V2)
            p.st16_guest(R_V4, R_V3)
            p.label(f"{k}_put")
            VAL = R_A0
        else:
            p.mov(R_T5, R_V2)
            p.mov(R_A1, R_V2)
            p.addi(R_A2, 63, 4)
            p.call("pdma_wr")
            VAL = R_T5
        p.addi(VA, VA, 4)
        p.addi(HA, HA, 4)
        p.st32_cms(PA, VA)
        p.shri(R_V0, VAL, 28)                  # NZVC of a move
        p.andl(R_SR, R_SR, 0xFFF0)
        p.andi(R_V0, R_V0, 8)
        p.cmpi(VAL, 0)
        p.or_(R_SR, R_SR, R_V0)
        p.br_cc(CC_NE, f"{k}_nz")
        p.ori(R_SR, R_SR, 4)
        p.label(f"{k}_nz")
        # the same once more?  (main_loop's countdown, ml_exec_i's bookkeeping)
        p.andl(R_V1, R_PC, 0xFFFFF000)
        p.add(R_V0, R_PC, R4_FADD)
        p.mov(R4_IPC, R_PC)                    # (at the exit: the dispatcher looks PC up)
        p.cmpi(R_TICK, 1)
        p.br_cc(CC_LE, "main_loop", ext=True)
        p.cmp(R_V1, R4_FKEY)
        p.br_cc(CC_NE, "main_loop", ext=True)
        p.ld16_raw(R_V0, R_V0)
        p.andl(R_V0, R_V0, 0xFFFF)
        p.cmp(R_V0, RAW)
        p.br_cc(CC_NE, "main_loop", ext=True)
        p.addi(R_TICK, R_TICK, -1)
        p.addi(R_RET_LO, R_RET_LO, 1)
        p.addi(R_PC, R_PC, 2)
        p.mov(R4_SR0, R_SR)
        p.addi(R_V1, VA, 2)
        p.andl(R_V1, R_V1, 0xFFC)              # a new page (or a word on each side of one): look it up
        p.cmpi(R_V1, 0)
        p.br_cc(CC_NE, f"{k}_lp")
        p.br(f"{k}_pg")
    p.finish()


def emit_jit_dispatch(a: M68k040Asm) -> None:
    """`ml_exec` front end (R_TICK > 0, countdown already stepped): run a translation for PC if one exists (else count / compile).

    Only control-flow targets are looked up: when the interpreter just executed the instruction
    ending at PC (2 <= PC - IPC <= 22, i.e. sequential flow, incl. untaken branches) PC goes
    straight to the interpreter.  Block exits to `main_loop` set IPC = PC to force a lookup;
    FORCE = 1 (set after a side exit or an untranslatable instruction) looks the next PC up too."""
    emit_phase(a, PH_DISP)
    a.sub(R_V0, R_PC, R4_IPC)
    a.addi(R_V0, R_V0, -2)
    a.cmpi(R_V0, 21)
    a.br_cc(CC_AE, "jd_look")
    cld(a, R_V1, "FORCE")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "ml_exec_i")
    a.addi(R_V1, 63, 0)
    cst(a, "FORCE", R_V1)
    a.br("jd_look2")
    a.label("jd_look")
    cst(a, "FORCE", 63)                    # (an exception or a branch came before the next instruction)
    a.label("jd_look2")
    cld(a, R_V0, "XP_STALE")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jd_fresh")
    cst(a, "XP_STALE", 63)
    a.testi(R_V0, 2)
    a.br_cc(CC_NE, "jd_drop")
    a.call("tlb_flush_all")
    a.br("jd_look2")
    a.label("jd_drop")
    a.call("jit_flush_all")
    a.br("jd_look2")
    a.label("jd_fresh")
    _stat(a, "ST_LOOK")
    a.testl(R_SR, 0xC000)                  # trace: always interpret
    a.br_cc(CC_NE, "ml_exec_i")
    a.andl(R_V1, R_PC, 0xFFFFF001)
    a.cmp(R_V1, R4_FKEY)
    a.br_cc(CC_NE, "jd_fkey")
    a.label("jd_go")
    _tb_probe(a, "ml_exec_i", "jd_new", claim=True)
    a.cmpl(R_A0, 0x1000)
    a.br_cc(CC_B, "jd_count")
    a.label("jd_enter")                    # A0 = block entry
    _stat(a, "ST_ENTER")
    a.shri(JKEY, R4_SKEY, 1)
    _jt_index(a)
    a.addi(R_V2, R_V0, 4)
    a.st32_cms(R_V0, R_V1)
    a.st32_cms(R_V2, R_A0)
    a.br("jx_enter")

    a.label("jd_new")                      # (re)claim the entry: count = 1
    a.st32_cms(R_V3, R_V2)
    a.addi(R_A0, R_V3, 4)
    a.st32_cms(R_A0, R_PC)
    a.addi(R_A2, R_V3, 12)
    a.st32_cms(R_A2, R_V5)
    a.addi(R_A0, 63, 1)
    a.addi(R_A1, R_V3, 8)
    a.st32_cms(R_A1, R_A0)
    cld(a, R_V0, "THRESH")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_BE, "jd_compile")
    _stat(a, "ST_XN")
    a.br("ml_exec_i")

    a.label("jd_count")
    a.cmpi(R_A0, 0)
    a.br_cc(CC_E, "jd_force")              # not translatable
    a.andl(R_V1, R_A0, 0xFF)
    a.cmpl(R_V1, 0xFF)
    a.br_cc(CC_E, "ml_exec_i")             # saturated (threshold above 254 / JIT off)
    a.addi(R_A0, R_A0, 1)
    cld(a, R_V0, "THRESH")
    a.andl(R_V1, R_A0, 0xFF)
    a.cmp(R_V1, R_V0)
    a.br_cc(CC_AE, "jd_compile")
    a.addi(R_A1, R_V3, 8)
    a.st32_cms(R_A1, R_A0)
    _stat(a, "ST_XN")
    a.br("ml_exec_i")

    a.label("jd_compile")                  # V3 = entry, V2 = host, A0 = count
    a.push(R_V3)
    a.push(R_A0)
    cst(a, "TBE", R_V3)
    a.mov(R_A0, R_V2)
    emit_phase(a, PH_COMPILE)
    a.call("jit_compile")                  # -> V0 = entry address or 0
    a.pop(R_A0)
    a.pop(R_V3)
    # failed: count again from 1 (bits 8..11 = failures so far); give up after 15 attempts
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jd_cok")
    a.shri(R_A0, R_A0, 8)
    a.cmpi(R_A0, 14)
    a.br_cc(CC_A, "jd_cok")
    a.addi(R_A0, R_A0, 1)
    a.shli(R_A0, R_A0, 8)
    a.ori(R_V0, R_A0, 1)
    a.label("jd_cok")
    a.add(R_V2, R_PC, R4_FADD)
    a.shri(R_V5, R_V2, 12)                 # the page generation now: jit_compile may have emptied the cache.  With the
    a.shli(R_V5, R_V5, 3)                  # old number the block would come back to life when the page reaches it again
    a.addl(R_V5, R_V5, J_PAGES + 4)
    a.ld32_cms(R_V5, R_V5)
    a.st32_cms(R_V3, R_V2)
    a.addi(R_A0, R_V3, 4)
    a.st32_cms(R_A0, R_PC)
    a.addi(R_A2, R_V3, 12)
    a.st32_cms(R_A2, R_V5)
    a.addi(R_A1, R_V3, 8)
    a.st32_cms(R_A1, R_V0)
    a.cmpl(R_V0, 0x1000)
    a.br_cc(CC_B, "jd_force")
    a.mov(R_A0, R_V2)                      # does it replace a block of the first stage?
    a.mov(R_A2, R_V0)
    a.call("jit_heat")
    a.br_cc(CC_NE, "jd_new1")
    a.addi(R_V0, R_V0, 4)
    a.ld32_cms(R_A0, R_V0)
    a.cmpi(R_A0, 0)
    a.br_cc(CC_E, "jd_new1")
    a.st32_cms(R_V0, 63)
    a.shri(R_V0, R_A2, 3)                  # {br to the new one} {nop}: chained branches lead to the old one
    a.orl(R_V0, R_V0, 0x80000000)
    a.st32_cms(R_A0, R_V0)
    a.movl(R_V0, 0xE0000000 | TM5_NOP)
    a.addi(R_V1, R_A0, 4)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_A0, 8)
    a.movl(R_V0, TM5_NOP)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_V1, R_A0, 12)
    a.orl(R_V0, R_V0, 0xC0000000)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_A1, R_A0, 16)
    a.push(R_A2)
    a.call("jit_publish")
    a.pop(R_A2)
    _inc(a, "ST_HOT")
    a.label("jd_new1")
    a.mov(R_A0, R_A2)
    a.br("jd_enter")

    a.label("jd_force")                    # PC is interpreted: look the next instruction up
    _stat(a, "ST_XU")
    a.addi(R_V0, 63, 1)
    cst(a, "FORCE", R_V0)
    a.br("ml_exec_i")

    a.label("jd_fkey")                     # refresh the cached fetch page from the I soft TLB
    a.testi(R_PC, 1)
    a.br_cc(CC_NE, "ml_exec_i")
    _tlb_lookup(a, R_PC, 0xFFFFF000, R4_ITAG, R4_IADD, "ml_exec_i")
    a.andl(R4_FKEY, R_PC, 0xFFFFF000)
    a.mov(R4_FADD, R_V0)
    a.br("jd_go")


def emit_jit_tlbfill_hook(a: M68k040Asm) -> None:
    """In tlb_fill before the W entry store (V0 = host page base, V4 = tag, V5 = index * 4): tag code
    pages; note VRAM pages for the screen blit, which drops the entry again (clobbers V2)."""
    from quadra_stage2_common import Q_GUEST_VRAM_PA, Q_GUEST_VRAM_SIZE

    skip = a.uid("jtf")
    novram, new = a.uid("jtv"), a.uid("jtn")
    a.addl(R_TMP, R_V0, -Q_GUEST_VRAM_PA & 0xFFFFFFFF)
    a.cmpl(R_TMP, Q_GUEST_VRAM_SIZE)
    a.br_cc(CC_AE, novram)
    a.shri(R_TMP, R_TMP, 10)
    a.add(R_TMP, R_TMP, R_STATE)
    a.addl(R_TMP, R_TMP, VD_TAB_OFF)
    a.ori(R_TMP2, R_V5, 1)
    a.ld32_cms(R_V2, R_TMP)
    a.st32_cms(R_TMP, R_TMP2)
    cst(a, "VD_ANY", R_TMP2)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, new)
    a.cmp(R_V2, R_TMP2)
    a.br_cc(CC_E, new)
    cst(a, "VD_MULTI", R_TMP2)
    a.label(new)
    a.label(novram)
    a.shri(R_TMP, R_V0, 12)
    a.cmpl(R_TMP, J_PAGES_N)
    a.br_cc(CC_AE, skip)
    a.shli(R_TMP, R_TMP, 3)
    a.addl(R_TMP, R_TMP, J_PAGES)
    a.ld32_cms(R_TMP, R_TMP)               # chunk mask: page currently holds translations
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, skip)
    a.ori(R_V4, R_V4, JIT_WTAG_CODE)
    a.label(skip)


def emit_jit_vram_written(a: M68k040Asm) -> None:
    """vram_written (slow-path VRAM store; A0 = VRAM offset): note the page for the blit."""
    a.shri(R_V0, R_A0, 10)
    a.andl(R_V0, R_V0, 0xFFC)
    a.add(R_V0, R_V0, R_STATE)
    a.addl(R_V0, R_V0, VD_TAB_OFF)
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V2, 63, 1)
    cst(a, "VD_ANY", R_V2)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jvw_ret")
    a.st32_cms(R_V0, R_V2)                 # (the blit drops W entry 0: harmless)
    a.label("jvw_ret")


def emit_jit_vram_protect(a: M68k040Asm) -> None:
    """`jit_vd_protect`: before the blit reads VRAM: drop the W soft-TLB entries of every noted page, so
    that the next store to it is noted again.  `jit_vd_clear`: forget the noted pages (after it)."""
    a.label("jit_vd_protect")
    a.push_lr(R_LR)
    a.addi(R_V0, 63, 0)
    cst(a, "VD_ANY", R_V0)
    cld(a, R_V1, "VD_MULTI")
    cst(a, "VD_MULTI", R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jvp_one")
    a.call("tlb_flush_all")                # a page with several entries: start a new generation
    a.pop_lr_ret()
    a.label("jvp_one")
    a.addl(R_V0, R_STATE, VD_TAB_OFF)
    a.addl(R_V1, R_V0, 4096)
    a.movl(R_V2, TLB_INVALID)
    a.addi(R_V4, 63, 0)
    a.label("jvp_lp")
    a.ld32_cms(R_V3, R_V0)
    a.addi(R_V0, R_V0, 4)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "jvp_nx")
    a.addi(R_V3, R_V3, -1)
    a.add(R_V3, R_V3, R4_WTAG)
    a.st32_cms(R_V3, R_V2)
    a.addi(R_V4, 63, 1)
    a.label("jvp_nx")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jvp_lp")
    a.cmpi(R_V4, 0)
    a.br_cc(CC_E, "jvp_ret")
    a.call("hwt_sync")                     # (the hardware TLB may hold the page read-write)
    a.label("jvp_ret")
    a.pop_lr_ret()
    a.label("jit_vd_clear")
    a.addl(R_V0, R_STATE, VD_TAB_OFF)
    a.addl(R_V1, R_V0, 4096)
    a.addi(R_V2, 63, 0)
    a.label("jvc_lp")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jvc_lp")
    a.ret()


def emit_jit_wmiss_hook(a: M68k040Asm, name: str, size: int, store) -> None:
    """At the start of `<name>_fill` (after push_lr) for writes: a code-page W entry means the
    page is mapped and writable; check SMC and store directly (no table walk)."""
    miss = a.uid("jwm")
    a.shri(R_V2, R_A0, 10)
    a.andl(R_V2, R_V2, 0x3FFC)
    a.andl(R_V1, R_A0, 0xFFFFF000)
    a.add(R_V3, R_V2, R4_WTAG)
    a.add(R_V2, R_V2, R4_WADD)
    a.or_(R_V1, R_V1, R4_SKEY)
    a.ori(R_V1, R_V1, JIT_WTAG_CODE)
    a.ld32_cms(R_V4, R_V3)
    a.ld32_cms(R_V0, R_V2)
    a.cmp(R_V4, R_V1)
    a.br_cc(CC_NE, miss)
    a.add(R_V3, R_A0, R_V0)
    a.addi(R_V4, 63, size - 1)
    a.call("jit_smc_w")
    store()
    a.pop_lr_ret()
    a.label(miss)


def emit_jit_device_store(a: M68k040Asm, host_reg: int, size: int) -> None:
    """Inline hook for platform code that stores into guest RAM behind the CPU's back (device DMA,
    HLE patches of low memory): emit it right after the store.  `host_reg` holds the host address
    written (any register except R_LR); `size` bytes (1..128) must not cross a 4 KiB page.  Drops
    the page's translations if the bytes overlap translated code.  Preserves every register except
    R_LR (and the link register); emits nothing in interpreter-only builds."""
    if not getattr(a, "JIT", False):
        return
    if host_reg == R_LR or not 1 <= size <= 128:
        raise ValueError("emit_jit_device_store: bad host register or size")
    saved = (R_V0, R_V1, R_V2, R_V3, R_V4, R_V5, R_TMP, R_TMP2)
    a.push_lr(R_LR)
    for r in saved:
        a.push(r)
    if host_reg != R_V3:
        a.mov(R_V3, host_reg)
    a.addi(R_V4, 63, size - 1)
    a.call("jit_smc_w")
    for r in reversed(saved):
        a.pop(r)
    a.pop(R_LR)
    a.mtlr(R_LR)


def emit_jit_count(a: M68k040Asm, name: str) -> None:
    """Count an interpreter slow-path event (clobbers R_TMP, R_TMP2)."""
    cld(a, R_TMP2, name)
    a.addi(R_TMP2, R_TMP2, 1)
    cst(a, name, R_TMP2)


def emit_jit_smc_direct(a: M68k040Asm, size: int) -> None:
    """In the write-miss direct path (V3 = host address) right before the store."""
    a.addi(R_V4, 63, size - 1)
    a.call("jit_smc_w")


# --- debug profile (env M68K040_JIT_PROF=<first retired instruction>; never in normal builds):
# histogram of interpreted instructions by PC in a 32K-entry table {pc, count, opcode, 0} at
# J_PROF, printed as "Q:PF pc count opcode" lines
# (count >= J_PROF_MIN) by the final report.
J_PROF_MIN = 64


def jit_prof_start() -> int | None:
    import os

    v = os.environ.get("M68K040_JIT_PROF", "").strip()
    return int(v, 0) if v else None


def emit_jit_prof_hook(a: M68k040Asm) -> None:
    """At `ml_dispatch` (R_INSN = opcode, R4_IPC = its PC): count the interpreted instruction."""
    start = jit_prof_start()
    if start is None:
        return
    skip = a.uid("jpf")
    new = a.uid("jpfn")
    for r in (R_V1, R_V2, R_V3):
        a.push(r)
    a.movl(R_V1, start)
    a.cmp(R_RET_LO, R_V1)
    a.br_cc(CC_B, skip)
    a.shri(R_V1, R4_IPC, 1)
    a.andl(R_V1, R_V1, J_PROF_N - 1)
    a.shli(R_V1, R_V1, 4)
    a.addl(R_V1, R_V1, J_PROF)
    a.ld32_cms(R_V2, R_V1)
    a.addi(R_V3, R_V1, 4)
    a.cmp(R_V2, R4_IPC)
    a.br_cc(CC_NE, new)
    a.ld32_cms(R_V2, R_V3)
    a.addi(R_V2, R_V2, 1)
    a.st32_cms(R_V3, R_V2)
    a.br(skip)
    a.label(new)
    a.st32_cms(R_V1, R4_IPC)
    a.addi(R_V2, 63, 1)
    a.st32_cms(R_V3, R_V2)
    a.addi(R_V3, R_V1, 8)
    a.st32_cms(R_V3, R_INSN)
    a.label(skip)
    for r in (R_V3, R_V2, R_V1):
        a.pop(r)


def emit_jit_prof_report(a: M68k040Asm) -> None:
    if jit_prof_start() is None:
        return
    a.movl(R_T0, J_PROF)
    a.movl(R_T1, J_PROF + 16 * J_PROF_N)
    a.label("jpr_lp")
    a.addi(R_V0, R_T0, 4)
    a.ld32_cms(R_T2, R_V0)
    a.cmpl(R_T2, J_PROF_MIN)
    a.br_cc(CC_B, "jpr_nx")
    a.emit_com1_lit_str("\r\nQ:PF ")
    a.ld32_cms(R_A0, R_T0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" ")
    a.mov(R_A0, R_T2)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" ")
    a.addi(R_V0, R_T0, 8)
    a.ld32_cms(R_A0, R_V0)
    a.call("com1_hex32")
    a.label("jpr_nx")
    a.addi(R_T0, R_T0, 16)
    a.cmp(R_T0, R_T1)
    a.br_cc(CC_B, "jpr_lp")


JS_FIELDS = (("ST_JRET", "JR"), ("ST_ENTER", "EN"), ("ST_LOOK", "LK"), ("ST_XC", "XC"), ("ST_XM", "XM"),
             ("ST_XI", "XI"), ("ST_CHAIN", "CH"), ("ST_COMPILES", "CP"), ("ST_HOT", "S2"), ("ST_NOJIT", "NJ"),
             ("ST_FLUSHES", "FL"), ("ST_SMC", "SM"), ("ST_WFLUSH", "WF"), ("ST_GBAIL", "GB"),
             ("ST_XU", "XU"), ("ST_XN", "XN"), ("ST_DV", "DV"), ("ST_MA", "MA"),
             (OFF4_TLB_MISSES, "TM"), (OFF4_TLB_FLUSHES, "TF"))


def emit_jit_trace_line(a: M68k040Asm) -> None:
    """`jit_trace_line`: print "Q:JS name=value ..." (cumulative counters) and CRLF.
    Clobbers V0..V3, A0..A2, TMP*, LR-scratch (com1_hex32 / com1_putc conventions)."""
    a.label("jit_trace_line")
    a.push_lr(R_LR)
    a.emit_com1_lit_str("Q:JS")
    for n, lbl in JS_FIELDS:
        a.emit_com1_lit_str(f" {lbl}=")
        a.ld_st(R_A0, n if isinstance(n, int) else OFF_J[n])
        a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.pop_lr_ret()


def emit_jit_report(a: M68k040Asm) -> None:
    a.emit_com1_lit_str("\r\nM68K:JITBAIL")
    for i in range(16):
        a.emit_com1_lit_str(f" {i:X}=")
        cld(a, R_A0, f"ST_BL{i:X}")
        a.call("com1_hex32")
    a.emit_com1_lit_str("\r\nM68K:JIT")
    for n, lbl in (("ST_BLOCKS", "BLK"), ("ST_INSNS", "INS"), ("ST_COMPILES", "CMP"),
                   ("ST_NOJIT", "NOJ"), ("ST_FLUSHES", "FLU"), ("ST_SMC", "SMC"),
                   ("ST_WFLUSH", "WFL"), ("ST_GBAIL", "GB"), ("ST_CHAIN", "CHN"), ("ST_HOT", "SEC"), ("ST_JRET", "JR"),
                   ("ST_XI", "XI"), ("ST_HWDIV", "DIV"), ("ST_JOFAIL", "JOF"), ("ST_JOAGAIN", "JOA"), ("HOT", "HOT"), ("COLD", "COLD"), ("COLD1", "COLDA")):
        a.emit_com1_lit_str(f" {lbl}=")
        cld(a, R_A0, n)
        a.call("com1_hex32")
    emit_jit_prof_report(a)


# =============================================================================
# Compiler
# =============================================================================

# ALU op codes for jc_alu (OP var)
(OP_ADD, OP_SUB, OP_CMP, OP_AND, OP_OR, OP_EOR, OP_MOVE, OP_TST, OP_NEG, OP_NOT, OP_CLR,
 OP_BTST, OP_BCHG, OP_BCLR, OP_BSET, OP_MULU, OP_MULS, OP_SCC) = range(18)
_OP_NAMES = ("add", "sub", "cmp", "and", "or", "eor", None, "tst", "neg", "not", "clr",
             "btst", "bchg", "bclr", "bset", "mulu", "muls", "scc")
# (ops >= OP_BTST take (DV, SV) operands; K_BIT: materialise the flags into R_SR first)
_OP_KIND = (K_ADD, K_SUB, K_CMP, K_LOGIC, K_LOGIC, K_LOGIC, K_LOGIC, K_LOGIC, K_SUB, K_LOGIC, K_LOGIC,
            K_BIT, K_BIT, K_BIT, K_BIT, K_LOGIC, K_LOGIC, K_BIT)
_OP_READS_DST = {OP_ADD, OP_SUB, OP_CMP, OP_AND, OP_OR, OP_EOR, OP_NEG, OP_NOT,
                 OP_BTST, OP_BCHG, OP_BCLR, OP_BSET, OP_MULU, OP_MULS}
_OP_WRITES_DST = {OP_ADD, OP_SUB, OP_AND, OP_OR, OP_EOR, OP_MOVE, OP_NEG, OP_NOT, OP_CLR,
                  OP_BCHG, OP_BCLR, OP_BSET, OP_MULU, OP_MULS, OP_SCC}
_OP_SIZES = {OP_BTST: (1, 4), OP_BCHG: (1, 4), OP_BCLR: (1, 4), OP_BSET: (1, 4),
             OP_MULU: (2,), OP_MULS: (2,), OP_SCC: (1,)}
SRC_IMM = 0x100
EA_NONE = 0x200
# address-register ops for jc_aop
AOP_MOVEA, AOP_ADDA, AOP_SUBA, AOP_CMPA = range(4)


def _bcc_action(kind: int, cc: int):
    """How to test 68k condition `cc` (2..15) under lazy flag kind `kind`."""
    if kind == K_LOGIC:
        return {2: ("tr", CC_NE), 3: ("tr", CC_E), 4: "always", 5: "never", 6: ("tr", CC_NE),
                7: ("tr", CC_E), 8: "always", 9: "never", 10: ("tr", CC_NS), 11: ("tr", CC_S),
                12: ("tr", CC_GE), 13: ("tr", CC_L), 14: ("tr", CC_G), 15: ("tr", CC_LE)}[cc]
    if kind in (K_SUB, K_CMP):
        return {2: ("tsub", CC_A), 3: ("tsub", CC_BE), 4: ("tsub", CC_AE), 5: ("tsub", CC_B),
                6: ("tsub", CC_NE), 7: ("tsub", CC_E), 8: "mat", 9: "mat", 10: ("tr", CC_NS),
                11: ("tr", CC_S), 12: ("tsub", CC_GE), 13: ("tsub", CC_L), 14: ("tsub", CC_G),
                15: ("tsub", CC_LE)}[cc]
    if kind in (K_SHF, K_ASL, K_ROT):
        c = {} if kind == K_ROT else {4: ("tx", CC_AE), 5: ("tx", CC_B)}
        if kind != K_ASL:                  # V = 0
            c.update({8: "always", 9: "never", 12: ("tr", CC_GE), 13: ("tr", CC_L), 14: ("tr", CC_G),
                      15: ("tr", CC_LE)})
        return {6: ("tr", CC_NE), 7: ("tr", CC_E), 10: ("tr", CC_NS), 11: ("tr", CC_S), **c}.get(cc, "mat")
    if kind == K_ADD:
        return {6: ("tr", CC_NE), 7: ("tr", CC_E), 10: ("tr", CC_NS), 11: ("tr", CC_S)}.get(cc, "mat")
    return "sr"


def _gh_native(a: M68k040Asm, dst: int, n: int) -> None:
    """dst = host register of guest register number in `n` (0..15)."""
    sk = a.uid("gh")
    a.addi(dst, n, 32)
    a.cmpi(n, 6)
    a.br_cc(CC_L, sk)
    a.addi(dst, dst, 10)
    a.label(sk)


def _inc(a: M68k040Asm, name: str) -> None:
    cld(a, R_V0, name)
    a.addi(R_V0, R_V0, 1)
    cst(a, name, R_V0)


def _br_word(name: str) -> int:
    """Index of the (only) branch word of template `name` that is a parameter."""
    w, = [p[1] for p in TEMPLATES[name].patches if p[0] in ("b", "w")]
    return w


def emit_jit_compiler(a: M68k040Asm) -> None:
    # one-molecule unconditional branch (patched trampolines)
    import struct as _st

    _ta = M68k040Asm()
    _ta.br_abs(0)
    assert len(_ta.code) == 8
    br_w0, br_w1 = _st.unpack("<II", bytes(_ta.code))

    # jc_tramp(A0 = trampoline address, A1 = target): write `br target` (published with the block)
    a.label("jc_tramp")
    a.shri(R_V0, R_A1, 3)
    a.andl(R_V0, R_V0, 0x7FFFFF)
    a.orl(R_V0, R_V0, br_w0)
    a.st32_cms(R_A0, R_V0)
    a.addi(R_V1, R_A0, 4)
    a.movl(R_V0, br_w1)
    a.st32_cms(R_V1, R_V0)
    a.ret()

    # ------------------------------------------------------------------ small helpers
    # jc_use(A0 = guest reg 0..15) -> V0 = host register (preserves A0..A2)
    a.label("jc_use")
    _gh_native(a, R_V0, R_A0)
    a.ret()

    # jc_fetch16 -> V0 = next instruction word (zero-extended); bails at a page end
    a.label("jc_fetch16")
    cld(a, R_V1, "PGHOST")
    a.andl(R_V2, C_HOST, 0xFFFFF000)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "jc_bail")
    cld(a, R_V1, "MARKS")                  # stores keep changing this word: the interpreter reads it anew each time
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jc_f16")
    a.andl(R_V0, C_HOST, 0xFFF)
    a.shri(R_V2, R_V0, 6)
    a.shli(R_V2, R_V2, 2)
    a.add(R_V2, R_V2, R_V1)
    a.ld32_cms(R_V2, R_V2)
    a.shri(R_V0, R_V0, 1)
    a.srl(R_V2, R_V2, R_V0)
    a.testi(R_V2, 1)
    a.br_cc(CC_NE, "jc_bail")
    a.label("jc_f16")
    a.ld16_raw(R_V0, C_HOST)
    a.bswap16_lo(R_V0, R_V0)
    a.addi(C_HOST, C_HOST, 2)
    a.addi(C_NPC, C_NPC, 2)
    a.ret()

    # jc_marks(V0 = host page): MARKS = its map of changed halfwords, or 0.  Clobbers V0
    a.label("jc_marks")
    cst(a, "PGHOST", R_V0)
    a.shri(R_V0, R_V0, 10)
    a.addl(R_V0, R_V0, J_FIDX)
    a.ld32_cms(R_V0, R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jcm_no")
    a.addl(R_V0, R_V0, J_FINE_SZ // 2)
    a.label("jcm_no")
    cst(a, "MARKS", R_V0)
    a.ret()

    a.label("jc_fetch32")
    a.push_lr(R_LR)
    a.call("jc_fetch16")
    a.push(R_V0)
    a.call("jc_fetch16")
    a.pop(R_V1)
    a.shli(R_V1, R_V1, 16)
    a.or_(R_V0, R_V0, R_V1)
    a.pop_lr_ret()

    # jc_mat_hot: emit the code that brings NZVC up to date in R_SR; kind = NONE
    a.label("jc_mat_hot")
    a.push_lr(R_LR)
    a.call("jc_savex")
    a.call("jc_mat")
    a.addi(C_KIND, 63, K_NONE)
    a.movl(C_KREG, 0xFF)
    a.pop_lr_ret()
    a.label("jc_mat")
    _chain(a, C_KIND, [(K_LOGIC, "em_mlogic"), (K_ADD, "em_madd"), (K_SUB, "em_msub"),
                       (K_CMP, "em_mcmp"), (K_DYN, "em_mdyn"), (K_SHF, "em_mshf"), (K_ROT, "em_mrot"),
                       (K_ASL, "em_masl")], "jc_ret")
    a.label("jc_ret")
    a.ret()

    # jc_savex: X of a pending ADD / SUB -> XFA, XFB unless they hold it already
    a.label("jc_savex")
    a.cmp(C_KIND, C_KREG)
    a.br_cc(CC_E, "jc_ret")
    _chain(a, C_KIND, [(K_ADD, "em_kadd"), (K_SUB, "em_ksub")], "jc_ret")

    # jc_setkind(A0 = new kind): an ADD, SUB or shift replaces the X of a pending one, other kinds keep it
    a.label("jc_setkind")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.cmpi(R_A0, K_ADD)
    a.br_cc(CC_E, "jsk_set")
    a.cmpi(R_A0, K_SUB)
    a.br_cc(CC_E, "jsk_set")
    a.cmpi(R_A0, K_SHF)
    a.br_cc(CC_E, "jsk_set")
    a.cmpi(R_A0, K_ASL)
    a.br_cc(CC_E, "jsk_set")
    a.call("jc_savex")
    a.label("jsk_set")
    a.pop(C_KIND)
    a.movl(C_KREG, 0xFF)
    a.pop_lr_ret()

    # jc_kout: register KIND (and XFA, XFB) = the current kind, before leaving the block
    a.label("jc_kout")
    a.cmp(C_KIND, C_KREG)
    a.br_cc(CC_E, "jc_ret")
    a.push_lr(R_LR)
    a.call("jc_savex")
    T(a, "kset", Rg(C_KIND))
    a.mov(C_KREG, C_KIND)
    a.pop_lr_ret()

    # jc_tick(A1 = instructions complete): bring R_TICK up to date on the hot path
    a.label("jc_tick")
    a.cmp(R_A1, C_TKD)
    a.br_cc(CC_E, "jc_ret")
    a.push_lr(R_LR)
    a.sub(R_V0, C_TKD, R_A1)
    a.mov(C_TKD, R_A1)
    T(a, "tick", Rg(R_V0))
    a.pop_lr_ret()

    # jc_swap: exchange hot/cold cursors
    a.label("jc_swap")
    a.mov(R_V0, C_JH)
    a.mov(C_JH, C_JC)
    a.mov(C_JC, R_V0)
    a.ret()

    # jc_stub -> V0 = side exit of the current instruction (state before it) -> ml_exec_i
    a.label("jc_stub")
    a.cmpi(C_STUB, 0)
    a.br_cc(CC_E, "jst_new")
    a.orl(R_V0, C_STUB, SIDE_EXIT)
    a.ret()
    a.label("jst_new")
    a.push_lr(R_LR)
    a.call("jc_swap")
    a.mov(C_STUB, C_JH)
    a.push(C_KIND)                         # state before the instruction
    a.push(C_KREG)
    cld(a, C_KIND, "S_KIND")
    cld(a, C_KREG, "S_KREG")
    a.call("jc_kout")
    a.pop(C_KREG)
    a.pop(C_KIND)
    cld(a, R_V1, "S_TKD")
    a.sub(R_V1, R_V1, C_N)
    T(a, "ex", Rg(C_PC), Rg(R_V1))
    a.call("jc_swap")
    a.orl(R_V0, C_STUB, SIDE_EXIT)
    a.pop_lr_ret()

    # jc_exit_const: leave for TGT after this instruction (jc_exit_n: after A1 instructions)
    a.label("jc_exit_const")
    a.addi(R_A1, C_N, 1)
    a.label("jc_exit_n")
    a.push_lr(R_LR)
    a.call("jc_tick")
    a.call("jc_kout")
    cld(a, R_V0, "TGT")
    cld(a, R_V1, "BVPC")
    a.xor(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFFFFF000)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jxn_far")
    a.addi(R_A1, 63, 4 * _br_word("jmp"))
    a.call("jc_link")
    T(a, "jmp", Rg(R_V0))
    a.pop_lr_ret()
    a.label("jxn_far")
    cld(a, R_V0, "TGT")
    T(a, "exm", Rg(R_V0))
    a.pop_lr_ret()

    # jc_exit_dyn(A0 = register holding the target): leave for it after this instruction
    a.label("jc_exit_dyn")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.addi(R_A1, C_N, 1)
    a.call("jc_tick")
    a.call("jc_kout")
    a.pop(R_V0)
    T(a, "exd", Rg(R_V0))
    a.pop_lr_ret()

    # jc_taken(A1 = byte offset of the branch word in the branch template emitted next)
    #   -> V0 = where a branch to TGT goes after this instruction, taken or not: R_TICK and KIND are
    #      brought up to date first
    a.label("jc_taken")
    a.push_lr(R_LR)
    a.push(R_A1)
    a.addi(R_A1, C_N, 1)
    a.call("jc_tick")
    a.call("jc_kout")
    a.pop(R_A1)
    a.call("jc_link")
    a.pop_lr_ret()

    # jc_link(A1 = byte offset of a branch word from the hot cursor) -> V0 = its target for TGT: this
    # block's entry, a cold `ch` stub (same page) or a cold `exm`
    a.label("jc_link")
    cld(a, R_V0, "TGT")
    cld(a, R_V1, "BVPC")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "jlk_1")
    cld(a, R_V0, "BSTART")
    a.ret()
    a.label("jlk_1")
    a.push_lr(R_LR)
    a.add(R_V3, C_JH, R_A1)
    a.push(C_JC)
    a.call("jc_swap")
    cld(a, R_V1, "TGT")
    cld(a, R_V2, "BVPC")
    a.xor(R_V2, R_V1, R_V2)
    a.andl(R_V2, R_V2, 0xFFFFF000)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jlk_far")
    T(a, "ch", Rg(R_V1), Rg(R_V3))
    a.br("jlk_out")
    a.label("jlk_far")
    T(a, "exm", Rg(R_V1))
    a.label("jlk_out")
    a.call("jc_swap")
    a.pop(R_V0)
    a.pop_lr_ret()

    # ------------------------------------------------------------------ pending (An)+ / -(An)
    a.label("jc_pend_add")                 # A0 = host reg, A1 = delta
    cld(a, R_V0, "PEND_N")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jpa_1")
    cst(a, "PEND_R0", R_A0)
    cst(a, "PEND_I0", R_A1)
    a.br("jpa_n")
    a.label("jpa_1")
    cst(a, "PEND_R1", R_A0)
    cst(a, "PEND_I1", R_A1)
    a.label("jpa_n")
    a.addi(R_V0, R_V0, 1)
    cst(a, "PEND_N", R_V0)
    a.ret()

    a.label("jc_chk_pend")                 # A0 = host reg: bail if it has a pending update
    cld(a, R_V0, "PEND_N")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_ret")
    cld(a, R_V1, "PEND_R0")
    a.cmp(R_V1, R_A0)
    a.br_cc(CC_E, "jc_bail")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "jc_ret")
    cld(a, R_V1, "PEND_R1")
    a.cmp(R_V1, R_A0)
    a.br_cc(CC_E, "jc_bail")
    a.ret()

    a.label("jc_apply_pend")
    a.push_lr(R_LR)
    cld(a, R_V0, "PEND_N")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jap_out")
    cld(a, R_V1, "PEND_R0")
    cld(a, R_V2, "PEND_I0")
    T(a, "addi", Rg(R_V1), Rg(R_V1), Rg(R_V2))
    cld(a, R_V0, "PEND_N")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "jap_out")
    cld(a, R_V1, "PEND_R1")
    cld(a, R_V2, "PEND_I1")
    T(a, "addi", Rg(R_V1), Rg(R_V1), Rg(R_V2))
    a.label("jap_out")
    a.addi(R_V0, 63, 0)
    cst(a, "PEND_N", R_V0)
    a.pop_lr_ret()

    # ------------------------------------------------------------------ guest memory
    # jc_aopt(A0 = address register) -> V1, V2 = register + displacement for the same address: folds an
    # `addl` / `addi` that computed A0 into the access if it was the last thing emitted
    a.label("jc_aopt")
    a.mov(R_V1, R_A0)
    a.addi(R_V2, 63, 0)
    cld(a, R_V3, "LA_JH")
    a.cmp(R_V3, C_JH)
    a.br_cc(CC_NE, "jc_ret")
    a.addi(C_JH, C_JH, -8)
    cld(a, R_V1, "LA_BASE")
    cld(a, R_V2, "LA_D")
    a.ret()
    # jc_lastadd(V1 = base, V2 = displacement): the address computation just emitted can be folded
    assert tlen("addl") == tlen("addi") == 1
    a.label("jc_lastadd")
    a.addi(R_V3, R_V2, 64)
    a.addi(R_V3, R_V3, 64)
    a.cmpl(R_V3, 256)
    a.br_cc(CC_AE, "jc_ret")
    cst(a, "LA_JH", C_JH)
    cst(a, "LA_BASE", R_V1)
    cst(a, "LA_D", R_V2)
    a.ret()

    # jc_a7pend(A0 = register, V2 = increment): equal if A0 = A7 and the pending updates are one of A7
    # by V2
    a.label("jc_a7pend")
    a.cmpi(R_A0, gh(15))
    a.br_cc(CC_NE, "jc_ret")
    cld(a, R_V0, "PEND_N")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "jc_ret")
    cld(a, R_V0, "PEND_R0")
    a.cmpi(R_V0, gh(15))
    a.br_cc(CC_NE, "jc_ret")
    cld(a, R_V0, "PEND_I0")
    a.cmp(R_V0, R_V2)
    a.ret()

    # jc_rd(A0 = address register, A1 != 0: no other access follows, A2 = size): XV = memory
    a.label("jc_rd")
    a.push_lr(R_LR)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "jrd_1")
    a.cmpi(R_A2, 4)
    a.br_cc(CC_NE, "jrd_1")
    a.addi(R_V2, 63, 4)
    a.call("jc_a7pend")
    a.br_cc(CC_NE, "jrd_1")
    a.addi(R_V0, 63, 0)
    cst(a, "PEND_N", R_V0)
    a.call("jc_stub")
    T(a, "pop4", Rg(R_V0))
    a.pop_lr_ret()
    a.label("jrd_1")
    a.addi(R_A1, 63, 0)
    a.call("jc_acc")
    a.pop_lr_ret()

    # jc_wr(A0 = address register, A1 = value register, A2 = size): memory = value.  Goes before anything
    # that changes the flags or a guest register
    a.label("jc_wr")
    a.push_lr(R_LR)
    cst(a, "WVAL", R_A1)
    a.cmpi(R_A2, 4)
    a.br_cc(CC_NE, "jwr_1")
    cld(a, R_V0, "LA_JH")
    a.cmp(R_V0, C_JH)
    a.br_cc(CC_NE, "jwr_1")
    a.push(R_A0)
    cld(a, R_A0, "LA_BASE")
    cld(a, R_V2, "LA_D")
    a.call("jc_a7pend")
    a.pop(R_A0)
    a.br_cc(CC_NE, "jwr_1")
    a.cmpi(R_V2, -4)
    a.br_cc(CC_NE, "jwr_1")
    a.addi(C_JH, C_JH, -8)
    a.addi(R_V0, 63, 0)
    cst(a, "PEND_N", R_V0)
    a.call("jc_stub")
    cld(a, R_V1, "WVAL")
    T(a, "push4", Rg(R_V1), Rg(R_V0))
    a.pop_lr_ret()
    a.label("jwr_1")
    a.cmpi(R_A1, XV)
    a.addi(R_A1, 63, 16)
    a.br_cc(CC_E, "jwr_2")
    a.addi(R_A1, 63, 32)
    a.label("jwr_2")
    a.call("jc_acc")
    a.pop_lr_ret()

    # jc_acc(A0 = address register, A1 = 0 read, 16 write XV, 32 write WVAL, A2 = size)
    a.label("jc_acc")
    a.push_lr(R_LR)
    a.add(R_A1, R_A1, R_A2)
    a.push(R_A1)
    a.call("jc_aopt")
    a.push(R_V1)
    a.push(R_V2)
    a.call("jc_stub")
    a.mov(QREGS[2], R_V0)
    cld(a, QREGS[3], "WVAL")
    a.pop(QREGS[1])
    a.pop(QREGS[0])
    a.pop(R_A1)
    a.call("jac_sel")
    a.pop_lr_ret()
    a.label("jac_sel")
    _chain(a, R_A1, [(z, f"em_rd{z}") for z in (4, 2, 1)] + [(16 + z, f"em_wr{z}") for z in (4, 2, 1)]
           + [(32 + z, f"em_wr{z}v") for z in (4, 2, 1)], "jc_panic")

    # jc_rmw(A0 = address register, A2 = size; OP, SV): XV = memory, memory = new value.  The store may be refused, so this
    # goes before anything that changes the flags or a guest register, like jc_wr; the operation itself follows
    a.label("jc_rmw")
    a.push_lr(R_LR)
    a.push(R_A2)
    a.call("jc_aopt")
    a.push(R_V2)
    a.push(R_V1)
    a.call("jc_stub")
    a.mov(QREGS[2], R_V0)
    a.ld32_cms(QREGS[0], R_SP)
    a.addi(R_V1, R_SP, 4)
    a.ld32_cms(QREGS[1], R_V1)
    a.addi(R_V1, R_SP, 8)
    a.ld32_cms(R_A1, R_V1)
    a.call("jac_sel")
    cld(a, R_V1, "OP")
    cld(a, QREGS[0], "SV")
    a.call("jrm_sel")
    a.call("jc_stub")
    a.mov(QREGS[2], R_V0)
    a.pop(QREGS[0])
    a.pop(QREGS[1])
    a.pop(R_A1)
    a.addi(R_A1, R_A1, 32)
    a.addi(QREGS[3], 63, XI)
    a.call("jac_sel")
    a.pop_lr_ret()
    a.label("jrm_sel")
    _chain(a, R_V1, [(o, f"em_v{_OP_NAMES[o]}") for o in sorted(_OP_WRITES_DST & _OP_READS_DST - {OP_MULU, OP_MULS})], "jc_panic")

    # jc_pw(A0 = address register, A2 = size): XI = host address for a value that is only written (Scc)
    a.label("jc_pw")
    a.push_lr(R_LR)
    a.push(R_A2)
    a.call("jc_aopt")
    a.push(R_V1)
    a.push(R_V2)
    a.call("jc_stub")
    a.mov(QREGS[3], R_V0)
    a.pop(QREGS[1])
    a.pop(QREGS[0])
    a.pop(R_A2)
    a.addi(QREGS[2], R_A2, -2)
    a.call("jpw_sel")
    a.pop_lr_ret()
    a.label("jpw_sel")
    a.cmpi(R_A2, 1)
    a.br_cc(CC_E, "em_pw1")
    a.br("em_pwn")
    a.label("jc_sh")                       # (A2 = size) [XI] = XV
    _chain(a, R_A2, [(z, f"em_sth{z}") for z in (1, 2, 4)], "jc_panic")

    # jc_wreg(A0 = dst data reg, A1 = src reg, A2 = size): Dn.size = src
    a.label("jc_wreg")
    a.mov(QREGS[0], R_A0)
    a.mov(QREGS[1], R_A1)
    _chain(a, R_A2, [(1, "em_mg1"), (2, "em_mg2"), (4, "em_mov")], "jc_panic")

    # jc_opsel(A0 = d (or the single operand), A1 = s, A2 = op * 8 + size)
    a.label("jc_opsel")
    a.mov(QREGS[0], R_A0)
    a.mov(QREGS[1], R_A1)
    tbl = []
    for op, nm in enumerate(_OP_NAMES):
        if nm is None:
            continue
        for z in _OP_SIZES.get(op, (1, 2, 4)):
            tbl.append((op * 8 + z, f"em_{nm}{z}"))
    _chain(a, R_A2, tbl, "jc_panic")

    # ------------------------------------------------------------------ effective addresses
    # jc_ea(A0 = mode << 3 | reg, A1 = size, A2 = address output reg)
    #   -> V0 = 0 register (V1 = host reg, V2 = guest reg), 1 memory (V1 = reg holding the
    #      address), 2 immediate (V1 = value).  Emits address arithmetic; records (An)+/-(An).
    a.label("jc_ea")
    a.push_lr(R_LR)
    cst(a, "EA_ISC", 63)
    cst(a, "EA_SZ", R_A1)
    cst(a, "EA_OUT", R_A2)
    a.andi(R_V5, R_A0, 7)
    a.shri(R_V4, R_A0, 3)
    a.cmpi(R_V4, 7)
    a.br_cc(CC_E, "jce_m7")
    a.cmpi(R_V4, 2)
    a.br_cc(CC_AE, "jce_mem")
    a.shli(R_V4, R_V4, 3)
    a.add(R_A0, R_V4, R_V5)
    a.call("jc_use")
    a.mov(R_V1, R_V0)
    a.mov(R_V2, R_A0)
    a.addi(R_V0, 63, 0)
    a.pop_lr_ret()

    a.label("jce_mem")                     # modes 2..6: base An
    a.push(R_V4)
    a.addi(R_A0, R_V5, 8)
    a.call("jc_use")
    cst(a, "EA_BASE", R_V0)
    a.pop(R_V4)                            # mode
    cst(a, "EA_AN", R_A0)
    # MOVE.L (A7)+,(A7): the source has changed An, but its register gets the new value only at the end
    a.addi(R_V5, 63, 0)
    cld(a, R_V1, "PEND_N")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jce_npend")
    cld(a, R_V2, "PEND_R0")
    a.cmp(R_V2, R_V0)
    a.br_cc(CC_NE, "jce_pend1")
    cld(a, R_V5, "PEND_I0")
    a.label("jce_pend1")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_E, "jce_pend2")
    cld(a, R_V2, "PEND_R1")
    a.cmp(R_V2, R_V0)
    a.br_cc(CC_E, "jc_bail")
    a.label("jce_pend2")
    a.cmpi(R_V5, 0)
    a.br_cc(CC_E, "jce_npend")
    cst(a, "SAVE0", R_V5)
    a.mov(R_V0, R_V5)
    a.cmpi(R_V4, 2)
    a.br_cc(CC_E, "jce_disp")
    a.cmpi(R_V4, 5)
    a.br_cc(CC_NE, "jc_bail")
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    cld(a, R_V1, "SAVE0")
    a.add(R_V0, R_V0, R_V1)
    a.br("jce_disp")
    a.label("jce_npend")
    a.cmpi(R_V4, 2)
    a.br_cc(CC_E, "jce_base")
    a.cmpi(R_V4, 5)
    a.br_cc(CC_E, "jce_d16")
    a.cmpi(R_V4, 6)
    a.br_cc(CC_E, "jce_idx")
    # (An)+ / -(An): increment = size, byte on A7 -> 2
    cld(a, R_V1, "EA_SZ")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_NE, "jce_inc")
    a.cmpi(R_A0, 15)
    a.br_cc(CC_NE, "jce_inc")
    a.addi(R_V1, 63, 2)
    a.label("jce_inc")
    a.cmpi(R_V4, 3)
    a.br_cc(CC_E, "jce_pi")
    a.sub(R_V1, 63, R_V1)                  # -(An): out = An - inc ; An = An - inc later
    cst(a, "SAVE0", R_V1)
    cld(a, R_V2, "EA_BASE")
    cld(a, R_V3, "EA_OUT")
    T(a, "addi", Rg(R_V3), Rg(R_V2), Rg(R_V1))
    cld(a, R_V1, "EA_BASE")
    cld(a, R_V2, "SAVE0")
    a.call("jc_lastadd")
    cld(a, R_A0, "EA_BASE")
    cld(a, R_A1, "SAVE0")
    a.call("jc_pend_add")
    cld(a, R_A0, "SAVE0")
    a.call("jc_gchk_an")
    cld(a, R_V1, "EA_OUT")
    a.addi(R_V0, 63, 1)
    a.pop_lr_ret()
    a.label("jce_pi")                      # (An)+: address = An ; An += inc later
    cld(a, R_A0, "EA_BASE")
    a.mov(R_A1, R_V1)
    a.call("jc_pend_add")
    a.label("jce_base")
    a.addi(R_A0, 63, 0)
    a.call("jc_gchk_an")
    cld(a, R_V1, "EA_BASE")
    a.addi(R_V0, 63, 1)
    a.pop_lr_ret()
    a.label("jce_d16")
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.label("jce_disp")
    a.mov(R_A0, R_V0)
    a.call("jc_gchk_an")
    cld(a, R_V1, "EA_OUT")
    cld(a, R_V2, "EA_BASE")
    cst(a, "SAVE1", R_V0)
    T(a, "addl", Rg(R_V1), Rg(R_V2), Rg(R_V0))
    cld(a, R_V1, "EA_BASE")
    cld(a, R_V2, "SAVE1")
    a.call("jc_lastadd")
    a.br("jce_out")
    a.label("jce_idx")
    a.addi(R_V0, 63, 0)
    cst(a, "EA_CONST", R_V0)
    a.br("jce_index")

    a.label("jce_m7")
    a.cmpi(R_V5, 0)
    a.br_cc(CC_E, "jce_absw")
    a.cmpi(R_V5, 1)
    a.br_cc(CC_E, "jce_absl")
    a.cmpi(R_V5, 2)
    a.br_cc(CC_E, "jce_pcd")
    a.cmpi(R_V5, 3)
    a.br_cc(CC_E, "jce_pcx")
    a.cmpi(R_V5, 4)
    a.br_cc(CC_NE, "jc_bail")
    # #imm
    cld(a, R_V1, "EA_SZ")
    a.cmpi(R_V1, 4)
    a.br_cc(CC_E, "jce_imml")
    a.call("jc_fetch16")
    cld(a, R_V1, "EA_SZ")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_NE, "jce_immw")
    a.andl(R_V0, R_V0, 0xFF)
    a.label("jce_immw")
    a.mov(R_V1, R_V0)
    a.addi(R_V0, 63, 2)
    a.pop_lr_ret()
    a.label("jce_imml")
    a.call("jc_fetch32")
    a.br("jce_immw")
    a.label("jce_absw")
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.br("jce_const")
    a.label("jce_absl")
    a.call("jc_fetch32")
    a.br("jce_const")
    a.label("jce_pcd")
    a.push(C_NPC)
    a.call("jc_fetch16")
    a.pop(R_V1)
    a.sext16(R_V0, R_V0)
    a.add(R_V0, R_V0, R_V1)
    a.label("jce_const")
    cst(a, "EA_CV", R_V0)
    a.addi(R_V1, 63, 1)
    cst(a, "EA_ISC", R_V1)
    a.mov(R_A0, R_V0)
    a.call("jc_gchk")
    cld(a, R_V1, "EA_OUT")
    T(a, "li", Rg(R_V1), Rg(R_V0))
    a.br("jce_out")
    a.label("jce_pcx")
    cst(a, "EA_CONST", C_NPC)
    a.addi(R_V0, 63, 63)
    cst(a, "EA_BASE", R_V0)
    a.label("jce_index")                   # brief extension word; base EA_BASE (63 = PC), EA_CONST
    a.call("jc_fetch16")
    a.testl(R_V0, 0x100)
    a.br_cc(CC_NE, "jce_full")
    a.push(R_V0)
    a.shri(R_A0, R_V0, 12)
    a.call("jc_use")
    a.mov(R_A0, R_V0)
    cst(a, "SAVE0", R_V0)
    a.call("jc_chk_pend")
    a.pop(R_V0)
    a.andl(R_V1, R_V0, 0xFF)
    a.sext8(R_V1, R_V1)
    cld(a, R_V2, "EA_CONST")
    a.add(R_V1, R_V1, R_V2)
    cst(a, "SAVE1", R_V1)
    a.shri(R_A2, R_V0, 9)
    a.andi(R_A2, R_A2, 7)                  # W/L << 2 | scale
    cld(a, R_V0, "EA_OUT")
    cld(a, R_V1, "EA_BASE")
    cld(a, R_V2, "SAVE0")
    cld(a, R_V3, "SAVE1")
    a.mov(QREGS[0], R_V0)
    a.mov(QREGS[1], R_V1)
    a.mov(QREGS[2], R_V2)
    a.mov(QREGS[3], R_V3)
    a.call("jce_idx_sel")
    a.label("jce_out")
    cld(a, R_V1, "EA_OUT")
    a.addi(R_V0, 63, 1)
    a.pop_lr_ret()

    # full extension word: base / index suppress, base displacement, memory indirect (pre / post
    # indexed) + outer displacement.  EA_OUT doubles as the host register of the pointer load;
    # its probe side-exits before the instruction changed any guest state.
    a.label("jce_full")
    cst(a, "FX", R_V0)
    a.testl(R_V0, 0x80)                    # BS: no base
    a.br_cc(CC_E, "jcf_bs")
    a.addi(R_V1, 63, 63)
    cst(a, "EA_BASE", R_V1)
    a.addi(R_V1, 63, 0)
    cst(a, "EA_CONST", R_V1)
    a.label("jcf_bs")
    a.addi(R_V1, 63, 0)
    cst(a, "FX_X", R_V1)
    a.testi(R_V0, 0x40)                    # IS: no index
    a.br_cc(CC_NE, "jcf_is")
    a.shri(R_A0, R_V0, 12)
    a.call("jc_use")
    a.mov(R_A0, R_V0)
    cst(a, "FX_X", R_V0)
    a.call("jc_chk_pend")
    a.label("jcf_is")
    cld(a, R_V0, "FX")
    a.shri(R_V0, R_V0, 4)
    a.call("jcf_disp")                     # base displacement
    cld(a, R_V1, "EA_CONST")
    a.add(R_V0, R_V0, R_V1)
    cst(a, "EA_CONST", R_V0)
    cld(a, R_V0, "FX")
    a.andi(R_V1, R_V0, 7)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jcf_last")              # no memory indirection
    a.call("jcf_disp")                     # outer displacement
    cst(a, "FX_OD", R_V0)
    cld(a, R_V0, "FX")
    a.testi(R_V0, 4)
    a.br_cc(CC_NE, "jcf_post")
    a.call("jcf_index")                    # pre-indexed: [base + bd + index] + od
    a.call("jcf_load")
    a.addi(R_V0, 63, 0)
    cst(a, "FX_X", R_V0)
    a.br("jcf_od")
    a.label("jcf_post")                    # post-indexed: [base + bd] + index + od
    cld(a, R_V0, "FX_X")
    a.push(R_V0)
    a.addi(R_V0, 63, 0)
    cst(a, "FX_X", R_V0)
    a.call("jcf_index")
    a.call("jcf_load")
    a.pop(R_V0)
    cst(a, "FX_X", R_V0)
    a.label("jcf_od")
    cld(a, R_V0, "EA_OUT")
    cst(a, "EA_BASE", R_V0)
    cld(a, R_V0, "FX_OD")
    cst(a, "EA_CONST", R_V0)
    a.label("jcf_last")
    a.call("jcf_index")
    a.br("jce_out")

    a.label("jcf_index")                   # EA_OUT = EA_BASE + FX_X (scaled; 0 = none) + EA_CONST
    cld(a, QREGS[0], "EA_OUT")
    cld(a, QREGS[1], "EA_BASE")
    cld(a, QREGS[2], "FX_X")
    cld(a, QREGS[3], "EA_CONST")
    cld(a, R_A2, "FX")
    a.shri(R_A2, R_A2, 9)
    a.andi(R_A2, R_A2, 7)                  # W/L << 2 | scale
    a.cmpi(QREGS[2], 0)
    a.br_cc(CC_NE, "jce_idx_sel")
    a.mov(QREGS[2], QREGS[3])
    a.br("em_addl")

    a.label("jcf_load")                    # EA_OUT = long at EA_OUT
    a.push_lr(R_LR)
    cld(a, R_V0, "XV_USED")
    a.cmpi(R_V0, XV)
    a.br_cc(CC_NE, "jcl_free")
    a.addi(R_V0, 63, XW)                   # the source operand is in XV already
    cst(a, "SV", R_V0)
    cst(a, "XV_USED", R_V0)
    T(a, "mov", XW, XV)
    a.label("jcl_free")
    cld(a, R_A0, "EA_OUT")
    a.addi(R_A1, 63, 0)
    a.addi(R_A2, 63, 4)
    a.call("jc_rd")
    cld(a, R_V0, "EA_OUT")
    T(a, "mov", Rg(R_V0), XV)
    a.pop_lr_ret()

    a.label("jcf_disp")                    # V0 bits 1..0: 2 = word, 3 = long, else none -> V0 = value
    a.andi(R_V0, R_V0, 3)
    a.cmpi(R_V0, 2)
    a.br_cc(CC_A, "jc_fetch32")
    a.br_cc(CC_E, "jcf_dw")
    a.addi(R_V0, 63, 0)
    a.ret()
    a.label("jcf_dw")
    a.push_lr(R_LR)
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.pop_lr_ret()

    a.label("jce_idx_sel")
    _chain(a, R_A2, [(sc, f"em_idxw{sc}") for sc in range(4)] + [(4 + sc, f"em_idxl{sc}") for sc in range(4)],
           "jc_panic")

    # jc_ea_check(A0 = mode << 3 | reg, A1 = allowed-class mask) : bail unless allowed
    # classes: 0..6 = modes, 7 abs.W, 8 abs.L, 9 d16(PC), 10 d8(PC,Xn), 11 #imm
    a.label("jc_ea_check")
    a.shri(R_V0, R_A0, 3)
    a.cmpi(R_V0, 7)
    a.br_cc(CC_NE, "jec_c")
    a.andi(R_V1, R_A0, 7)
    a.cmpi(R_V1, 4)
    a.br_cc(CC_A, "jc_bail")
    a.addi(R_V0, R_V1, 7)
    a.label("jec_c")
    a.addi(R_V1, 63, 1)
    a.sll(R_V1, R_V1, R_V0)
    a.and_(R_V1, R_V1, R_A1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jc_bail")
    a.ret()

    # jc_gchk_an(A0 = displacement): jc_gchk(current value of guest An EA_AN + A0)
    # jc_gchk(A0 = address): compile-time guess at an access address (EA_CHK != 0 only).  If
    # the read soft TLB does not map it (MMIO, or a page the interpreter has not touched) the
    # access would always side-exit: end the block before this instruction instead.
    # Preserves everything except A0 and R_TMP*.
    a.label("jc_gchk_an")
    cld(a, R_TMP2, "EA_AN")
    a.shli(R_TMP2, R_TMP2, 2)
    a.add(R_TMP2, R_TMP2, R_STATE)
    a.ld32_cms(R_TMP2, R_TMP2)             # guest An (OFF_D0 = 0)
    a.add(R_A0, R_A0, R_TMP2)
    a.label("jc_gchk")
    cld(a, R_TMP2, "EA_CHK")
    a.cmpi(R_TMP2, 0)
    a.br_cc(CC_E, "jgc_ret")
    for r in (R_V0, R_V1, R_V2, R_V3, R_V4):
        a.push(r)
    _tlb_lookup(a, R_A0, 0xFFFFF000, R4_RTAG, R4_RADD, "jgc_miss")
    for r in (R_V4, R_V3, R_V2, R_V1, R_V0):
        a.pop(r)
    a.label("jgc_ret")
    a.ret()
    a.label("jgc_miss")
    _inc(a, "ST_GBAIL")
    a.br("jc_bail")

    a.label("jc_panic")                    # compiler bug: never translate this instruction
    a.br("jc_bail")

    # ------------------------------------------------------------------ jit_compile
    # jit_compile(A0 = host address of PC) [R_PC = vpc] -> V0 = block entry or 0
    a.label("jit_compile")
    a.push_lr(R_LR)
    _inc(a, "ST_COMPILES")
    cld(a, C_JH, "HOT")
    cld(a, C_JC, "COLD")
    if JIT_TIME:
        cld(a, R_V1, "AB")
        a.testi(R_V1, AB_SMALL)
        a.br_cc(CC_E, "jc_big")
        for c, lim in ((C_JH, J_HOT + SMALL_HOT), (C_JC, J_COLD + SMALL_COLD)):
            a.movl(R_V0, lim)
            a.cmp(c, R_V0)
            a.br_cc(CC_AE, "jc_flush")
        a.label("jc_big")
    a.movl(R_V0, J_HOT_END - J_SPACE_MARGIN)
    a.cmp(C_JH, R_V0)
    a.br_cc(CC_AE, "jc_flush")
    cld(a, R_V1, "COLD_END")
    a.addl(R_V0, R_V1, -J_SPACE_MARGIN & MASK32)
    a.cmp(C_JC, R_V0)
    a.br_cc(CC_B, "jc_room")
    a.cmpl(R_V1, J_COLD_END)
    a.br_cc(CC_NE, "jc_flush")
    cst(a, "COLD1", C_JC)                  # (for m68k040_jit_audit)
    a.movl(C_JC, J_COLD2)
    cst(a, "COLD", C_JC)
    a.movl(R_V0, J_COLD2_END)
    cst(a, "COLD_END", R_V0)
    a.label("jc_room")
    a.ld_st(R_V0, OFF4_HWT_N)
    a.cmpl(R_V0, HWT_MAP_MAX)
    a.br_cc(CC_B, "jc_go")
    a.label("jc_flush")
    a.push(R_A0)
    a.call("jit_flush_all")
    a.pop(R_A0)
    cld(a, C_JH, "HOT")
    cld(a, C_JC, "COLD")
    a.label("jc_go")
    a.addi(R_V4, 63, 0)                    # which stage?  (Threshold 1: always the second)
    a.addi(R_V5, 63, JIT_MAX_INSNS)
    cld(a, R_V0, "THRESH")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_BE, "jc_stage")
    a.call("jit_heat")
    a.br_cc(CC_NE, "jc_first")
    a.cmpi(R_V1, JIT_HOT_SAMPLES)
    a.br_cc(CC_AE, "jc_stage")
    a.label("jc_first")
    a.addi(R_V4, 63, 1)
    a.addi(R_V5, 63, JIT_FIRST_INSNS)
    a.label("jc_stage")
    cst(a, "FIRST", R_V4)
    cst(a, "JLIM", R_V5)
    a.label("jc_go1")
    a.shri(R_V0, R_A0, 12)                 # SMC thrash guard: page invalidated too often
    a.shli(R_V0, R_V0, 3)
    a.addl(R_V0, R_V0, J_PAGES + 4)
    a.ld32_cms(R_V0, R_V0)
    a.cmpl(R_V0, JIT_SMC_LIMIT)
    a.br_cc(CC_AE, "jc_fail")
    cst(a, "BHOST", R_A0)
    a.andl(R_V0, R_A0, 0xFFFFF000)
    a.call("jc_marks")
    a.mov(C_HOST, R_A0)
    a.mov(C_NPC, R_PC)
    cst(a, "BVPC", R_PC)
    cst(a, "SEG_H", R_A0)
    cst(a, "SEG_PC", R_PC)
    a.addi(R_V0, 63, -1)
    cst(a, "UN_LEFT", R_V0)
    for n in ("SEG_N", "RS_N", "XP"):
        cst(a, n, 63)
    a.addi(C_N, 63, 0)
    a.addi(C_TKD, 63, 0)
    a.addi(C_KIND, 63, K_DYN)
    a.addi(C_KREG, 63, K_DYN)
    if JIT_TIME:
        cld(a, R_V0, "AB")
        a.testi(R_V0, AB_ALIGN)
        a.br_cc(CC_E, "jc_noalign")
        for r in (C_JH, C_JC):
            lp = a.uid("jca")
            a.label(lp)
            a.testi(r, 63)
            a.br_cc(CC_E, lp + "_d")
            a.addi(R_V0, r, 4)
            a.st32_cms(r, 63)
            a.st32_cms(R_V0, 63)
            a.addi(r, r, 8)
            a.br(lp)
            a.label(lp + "_d")
        a.label("jc_noalign")
    cst(a, "BSTART", C_JH)                 # (where the optimiser will put the block; always 16-byte aligned)
    a.movl(C_JH, J_IR)
    # cold region: the block's `slow` exit, then side exits and unpatched chain exits
    cst(a, "CSTART", C_JC)
    _ab_prof(a, "profe")
    a.addi(R_V0, 63, -1)
    cst(a, "CK_R", R_V0)
    a.addi(R_V0, 63, 0)
    cst(a, "FP_ACT", R_V0)
    cst(a, "PROA", C_JH)                  # (the countdown check: its n is filled in at the end)
    a.push(C_JC)
    a.call("jc_swap")
    cld(a, R_V0, "BVPC")
    cld(a, R_V1, "FIRST")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jc_slow1")
    T(a, "slow", Rg(R_V0))
    a.br("jc_slow2")
    a.label("jc_slow1")
    T(a, "slow1", Rg(R_V0))
    a.label("jc_slow2")
    a.call("jc_swap")
    a.pop(R_V0)
    T(a, "pro", 0, Rg(R_V0))

    a.label("jc_loop")
    cld(a, R_V0, "JLIM")
    a.cmp(C_N, R_V0)
    a.br_cc(CC_AE, "jc_end_here")
    a.andl(R_V0, C_HOST, 0xFFFFF000)
    cld(a, R_V1, "PGHOST")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "jc_end_here")
    a.movl(R_V0, J_IR + J_IR_LIMIT)
    a.cmp(C_JH, R_V0)
    a.br_cc(CC_AE, "jc_end_here")
    cld(a, R_V0, "COLD_END")
    a.addl(R_V0, R_V0, -0x6000 & MASK32)
    a.cmp(C_JC, R_V0)
    a.br_cc(CC_AE, "jc_end_here")
    cst(a, "S_JH", C_JH)
    cst(a, "S_JC", C_JC)
    cst(a, "S_KIND", C_KIND)
    cst(a, "S_TKD", C_TKD)
    cst(a, "S_KREG", C_KREG)
    cst(a, "S_HOST", C_HOST)
    cst(a, "S_NPC", C_NPC)
    cst(a, "SAVSP", R_SP)
    a.mov(C_PC, C_NPC)
    a.addi(C_STUB, 63, 0)
    a.addi(R_V0, 63, 0)
    cst(a, "PEND_N", R_V0)
    cst(a, "LA_JH", R_V0)
    cst(a, "XV_USED", R_V0)
    cst(a, "FOLLOW", R_V0)
    a.addi(R_V0, 63, 1)
    cst(a, "EA_CHK", R_V0)
    a.call("jc_fetch16")
    a.mov(C_OP, R_V0)
    # forget the MOVEQ constant if this instruction may write its register: line 4 always, the moves if
    # the register field at bit 9 names it, shifts see to it themselves, the others if either field does
    a.shri(R_V0, C_OP, 12)
    cld(a, R_V1, "CK_R")
    a.cmpi(R_V0, 14)
    a.br_cc(CC_E, "jc_ck_ok")
    a.cmpi(R_V0, 15)
    a.br_cc(CC_E, "jc_ck_ok")
    a.cmpi(R_V0, 6)
    a.br_cc(CC_E, "jc_ck_ok")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "jc_ck_kill")
    _field(a, R_V2, C_OP, 9, 7)
    a.cmp(R_V2, R_V1)
    a.br_cc(CC_E, "jc_ck_kill")
    a.addi(R_V3, R_V0, -1)
    a.cmpi(R_V3, 2)
    a.br_cc(CC_BE, "jc_ck_ok")
    a.andi(R_V2, C_OP, 7)
    a.cmp(R_V2, R_V1)
    a.br_cc(CC_NE, "jc_ck_ok")
    a.label("jc_ck_kill")
    a.addi(R_V1, 63, -1)
    cst(a, "CK_R", R_V1)
    a.label("jc_ck_ok")
    a.cmpi(R_V0, 15)
    a.br_cc(CC_E, "jc_disp_go")
    cld(a, R_V1, "FP_ACT")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jc_disp_go")
    a.push(R_V0)
    a.call("jc_fp_commit")
    cst(a, "S_JH", C_JH)
    cst(a, "S_JC", C_JC)
    a.pop(R_V0)
    a.label("jc_disp_go")
    _chain(a, R_V0, [(0, "jh_0"), (1, "jh_move"), (2, "jh_move"), (3, "jh_move"), (4, "jh_4"),
                     (5, "jh_5"), (6, "jh_6"), (7, "jh_7"), (8, "jh_8"), (9, "jh_9"), (10, "jh_a"), (11, "jh_b"),
                     (12, "jh_c"), (13, "jh_d"), (14, "jh_e"), (15, "jh_f")], "jc_bail")

    a.label("jc_next")
    a.addi(C_N, C_N, 1)
    a.br("jc_loop")

    a.label("jc_bail")                     # untranslatable: drop this instruction, end the block before it
    cld(a, R_SP, "SAVSP")
    a.shri(R_V0, C_OP, 12)                 # statistics: bails per opcode line
    a.andi(R_V0, R_V0, 15)
    a.shli(R_V0, R_V0, 2)
    a.add(R_V0, R_V0, R_STATE)
    a.addl(R_V0, R_V0, OFF_J["ST_BL0"])
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_V0, R_V1)
    cld(a, C_JH, "S_JH")
    cld(a, C_JC, "S_JC")
    cld(a, C_KIND, "S_KIND")
    cld(a, C_TKD, "S_TKD")
    cld(a, C_KREG, "S_KREG")
    cld(a, C_HOST, "S_HOST")
    cld(a, C_NPC, "S_NPC")
    a.cmpi(C_N, 0)
    a.br_cc(CC_E, "jc_fail")
    a.call("jc_fp_commit")
    # F-line: leave straight to the interpreter, cheaper than a chain exit and a failing lookup (counted as
    # one more instruction, so that the countdown cannot end just before it).  Others may well start a block
    # of their own.
    a.shri(R_V0, C_OP, 12)
    a.cmpi(R_V0, 15)
    a.br_cc(CC_NE, "jc_end_here")
    a.label("jc_bail_i")
    a.addi(C_STUB, 63, 0)
    a.call("jc_stub")
    T(a, "jmp", Rg(R_V0))
    a.br("jc_term")
    a.label("jc_end_here")                 # exit at C_NPC after C_N instructions
    a.cmpi(C_N, 0)
    a.br_cc(CC_E, "jc_fail")
    a.call("jc_fp_commit")
    cst(a, "TGT", C_NPC)
    a.mov(R_A1, C_N)
    a.call("jc_exit_n")
    a.br("jc_done")

    a.label("jc_end_after")                # current instruction complete; block ends after it
    a.addi(C_N, C_N, 1)
    a.br("jc_end_here")

    a.label("jc_term")                     # current instruction emitted its own final exit
    a.addi(C_N, C_N, 1)
    a.label("jc_done")
    w, = [p[1] for p in TEMPLATES["pro"].patches if p[0] == "i"]
    cld(a, R_V0, "PROA")
    if w:
        a.addi(R_V0, R_V0, 4 * w)
    a.ld32_cms(R_V1, R_V0)
    a.or_(R_V1, R_V1, C_N)
    a.st32_cms(R_V0, R_V1)
    a.call("jo_run")
    # keep HOT and COLD 16-byte aligned and publish any zeroed 8-byte tail pad (no stale 128-bit half after flush)
    for r, lbl in ((C_JH, "jcd_ah"), (C_JC, "jcd_ac")):
        a.testi(r, 8)
        a.br_cc(CC_E, lbl)
        a.addi(R_V0, r, 4)
        a.st32_cms(r, 63)
        a.st32_cms(R_V0, 63)
        a.addi(r, r, 8)
        a.label(lbl)
    # SMC tracking, publication, bookkeeping
    cld(a, R_A0, "SEG_H")
    a.mov(R_A1, C_HOST)
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_E, "jcd_nomark")            # (the last piece can be empty)
    a.call("jit_mark_code")
    a.label("jcd_nomark")
    cld(a, R_A0, "BSTART")
    a.mov(R_A1, C_JH)
    a.call("jit_publish")
    cld(a, R_A0, "CSTART")
    a.mov(R_A1, C_JC)
    a.call("jit_publish")
    cst(a, "HOT", C_JH)
    cst(a, "COLD", C_JC)
    cld(a, R_V0, "XP")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jcd_nopg")
    a.addi(R_V0, R_V0, XP_END)
    a.st32_cms(R_V0, C_JH)
    a.label("jcd_nopg")
    _inc(a, "ST_BLOCKS")
    cld(a, R_V0, "ST_INSNS")
    a.add(R_V0, R_V0, C_N)
    cst(a, "ST_INSNS", R_V0)
    cld(a, R_V0, "BSTART")
    a.pop_lr_ret()

    a.label("jc_small")                    # a table of the optimiser was full: a shorter block
    cld(a, R_SP, "SAVSP")
    cld(a, R_V0, "JLIM")
    a.cmpi(R_V0, JIT_SMALL_INSNS)
    a.br_cc(CC_E, "jc_fail")
    a.addi(R_V0, 63, JIT_SMALL_INSNS)
    cst(a, "JLIM", R_V0)
    cld(a, R_A0, "BHOST")
    cld(a, C_JH, "HOT")
    cld(a, C_JC, "COLD")
    a.br("jc_go1")

    a.label("jc_fail")
    _inc(a, "ST_NOJIT")
    a.addi(R_V0, 63, 0)
    a.pop_lr_ret()

    _emit_handlers(a)


# =============================================================================
# Instruction handlers (entered by branch from jc_loop with C_OP = opcode word)
# =============================================================================

# EA class masks for jc_ea_check
EAC_DN, EAC_AN, EAC_AI, EAC_PI, EAC_PD, EAC_D16, EAC_IDX, EAC_AW, EAC_AL, EAC_PCD, EAC_PCX, EAC_IMM = (
    1 << i for i in range(12))
EA_ALL = (1 << 12) - 1
EA_DATA = EA_ALL & ~EAC_AN
EA_DALT = EAC_DN | EAC_AI | EAC_PI | EAC_PD | EAC_D16 | EAC_IDX | EAC_AW | EAC_AL
EA_MALT = EA_DALT & ~EAC_DN
EA_CTL = EAC_AI | EAC_D16 | EAC_IDX | EAC_AW | EAC_AL | EAC_PCD | EAC_PCX


def _field(a: M68k040Asm, dst: int, src: int, shift: int, mask: int) -> None:
    if shift:
        a.shri(dst, src, shift)
        a.andl(dst, dst, mask)
    else:
        a.andl(dst, src, mask)


def _size_ss(a: M68k040Asm, dst: int, src: int) -> None:
    """dst = 1/2/4 from standard size bits 7..6 of src (0/1/2); bails on 3."""
    _field(a, dst, src, 6, 3)
    a.cmpi(dst, 3)
    a.br_cc(CC_E, "jc_bail")
    a.addi(R_TMP2, 63, 1)
    a.sll(dst, R_TMP2, dst)


def _ea_check(a: M68k040Asm, ea_reg: int, mask: int) -> None:
    a.mov(R_A0, ea_reg)
    a.movl(R_A1, mask)
    a.call("jc_ea_check")


def _set_alu(a: M68k040Asm, op: int | None, sz: int | None, src: int | None, dst: int | None) -> None:
    """Store constant jc_alu parameters (None: leave the var alone)."""
    for name, v in (("OP", op), ("SZ", sz), ("SRC", src), ("DST", dst)):
        if v is not None:
            li(a, R_V0, v)
            cst(a, name, R_V0)


def _emit_handlers(a: M68k040Asm) -> None:
    # ------------------------------------------------------------------ generic ALU
    # source operand first (memory: XV, immediate: XV, or XW if a memory destination is read too), then the
    # destination: memory that is only read: XV; written: stored before the flags change (Scc: after it, XI = the
    # host address)
    a.label("jc_alu")
    cld(a, R_V0, "OP")                     # C_X = op reads dst, C_Y = op writes dst
    a.addi(R_V1, 63, 1)
    a.sll(R_V1, R_V1, R_V0)
    a.andl(C_X, R_V1, sum(1 << o for o in _OP_READS_DST))
    a.andl(C_Y, R_V1, sum(1 << o for o in _OP_WRITES_DST))
    cld(a, R_A0, "SRC")
    a.cmpl(R_A0, SRC_IMM)
    a.br_cc(CC_E, "ja_simm")
    a.br_cc(CC_A, "ja_snone")
    cld(a, R_A1, "SZ")
    a.addi(R_A2, 63, XA)
    a.call("jc_ea")
    cst(a, "SK", R_V0)
    cst(a, "SV", R_V1)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ja_dst")
    a.cmpi(R_V0, 2)
    a.br_cc(CC_E, "ja_sli")
    a.mov(R_A0, R_V1)
    cld(a, R_V2, "DST")                    # a destination in memory may still send us to the exit
    a.addi(R_A1, 63, 1)
    a.cmpi(R_V2, 16)
    a.br_cc(CC_B, "ja_srd")
    a.cmpl(R_V2, EA_NONE)
    a.br_cc(CC_E, "ja_srd")
    a.addi(R_A1, 63, 0)
    a.label("ja_srd")
    cld(a, R_A2, "SZ")
    a.call("jc_rd")
    a.addi(R_V1, 63, XV)
    a.br("ja_sv")
    a.label("ja_simm")
    a.addi(R_V0, 63, 2)
    cst(a, "SK", R_V0)
    cld(a, R_V1, "IMMV")
    a.label("ja_sli")
    a.addi(R_V2, 63, XV)
    cld(a, R_V3, "DST")
    a.cmpi(R_V3, 16)
    a.br_cc(CC_B, "ja_sli2")
    a.cmpi(C_X, 0)
    a.br_cc(CC_E, "ja_sli2")
    a.addi(R_V2, 63, XW)
    a.label("ja_sli2")
    a.mov(C_Z, R_V2)
    T(a, "li", Rg(R_V2), Rg(R_V1))
    a.mov(R_V1, C_Z)
    a.label("ja_sv")
    cst(a, "SV", R_V1)
    cst(a, "XV_USED", R_V1)
    a.br("ja_dst")
    a.label("ja_snone")
    a.addi(R_V0, 63, 3)
    cst(a, "SK", R_V0)
    a.label("ja_dst")
    cld(a, R_A0, "DST")
    a.cmpl(R_A0, EA_NONE)
    a.br_cc(CC_E, "ja_dnone")
    cld(a, R_A1, "SZ")
    a.addi(R_A2, 63, XB)
    a.call("jc_ea")
    cst(a, "DK", R_V0)
    cst(a, "DV", R_V1)
    cst(a, "DN", R_V2)
    a.cmpi(R_V0, 2)
    a.br_cc(CC_E, "jc_bail")
    a.br("ja_spend")
    a.label("ja_dnone")
    a.addi(R_V0, 63, 3)
    cst(a, "DK", R_V0)
    a.label("ja_spend")                    # a source register must not have a pending update
    cld(a, R_V0, "SK")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ja_dmem")
    cld(a, R_A0, "SV")
    a.call("jc_chk_pend")
    a.label("ja_dmem")
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ja_pend")
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, OP_MOVE)
    a.br_cc(CC_E, "ja_dwr")
    a.cmpi(R_V0, OP_CLR)
    a.br_cc(CC_NE, "ja_drmw")
    T(a, "li", XV, 0)                      # CLR
    a.addi(R_V1, 63, XV)
    cst(a, "SV", R_V1)
    a.label("ja_dwr")
    cld(a, R_A0, "DV")
    cld(a, R_A1, "SV")
    cld(a, R_A2, "SZ")
    a.call("jc_wr")
    a.br("ja_dxv")
    a.label("ja_drmw")
    a.cmpi(C_Y, 0)
    a.br_cc(CC_NE, "ja_dpw")
    cld(a, R_V0, "SK")                     # compares and bit tests; CMPM: move the source out of XV
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ja_drd")
    T(a, "mov", XW, XV)
    a.addi(R_V1, 63, XW)
    cst(a, "SV", R_V1)
    a.label("ja_drd")
    cld(a, R_A0, "DV")
    a.addi(R_A1, 63, 0)
    cld(a, R_A2, "SZ")
    a.call("jc_rd")
    a.br("ja_dxv")
    a.label("ja_dpw")
    cld(a, R_A0, "DV")
    cld(a, R_A2, "SZ")
    cst(a, "RMW", C_X)
    a.cmpi(C_X, 0)
    a.br_cc(CC_NE, "ja_drw")
    a.call("jc_pw")
    a.br("ja_dxv")
    a.label("ja_drw")
    a.call("jc_rmw")
    a.label("ja_dxv")
    a.addi(R_V1, 63, XV)
    cst(a, "DV", R_V1)
    a.label("ja_pend")
    a.call("jc_apply_pend")
    a.label("ja_kind")
    cld(a, R_V0, "OP")
    for op, k in enumerate(_OP_KIND):
        nx = a.uid("jak")
        a.cmpi(R_V0, op)
        a.br_cc(CC_NE, nx)
        a.addi(R_A0, 63, k)
        a.label(nx)
    a.cmpi(R_A0, K_BIT)
    a.br_cc(CC_E, "ja_kbit")
    a.call("jc_setkind")
    a.br("ja_kdone")
    a.label("ja_kbit")
    a.call("jc_mat_hot")
    a.label("ja_kdone")
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, OP_MOVE)
    a.br_cc(CC_E, "ja_move")
    a.cmpi(R_V0, OP_TST)
    a.br_cc(CC_E, "ja_unary_s")
    a.cmpi(R_V0, OP_BTST)
    a.br_cc(CC_AE, "ja_binary")
    a.cmpi(R_V0, OP_NEG)
    a.br_cc(CC_AE, "ja_unary_d")
    a.label("ja_binary")
    cld(a, R_A0, "DV")
    cld(a, R_A1, "SV")
    a.br("ja_op")
    a.label("ja_unary_s")
    cld(a, R_A0, "SV")
    a.br("ja_op")
    a.label("ja_unary_d")
    cld(a, R_A0, "DV")
    a.label("ja_op")
    cld(a, R_V0, "OP")
    a.shli(R_A2, R_V0, 3)
    cld(a, R_V0, "SZ")
    a.or_(R_A2, R_A2, R_V0)
    a.call("jc_opsel")
    # write back a memory destination
    a.cmpi(C_Y, 0)
    a.br_cc(CC_E, "ja_def")
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ja_def")
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, OP_CLR)
    a.br_cc(CC_E, "ja_def")
    cld(a, R_V0, "RMW")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ja_def")
    cld(a, R_A2, "SZ")
    a.call("jc_sh")
    a.label("ja_def")
    a.cmpi(C_Y, 0)
    a.br_cc(CC_E, "jc_next")
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jc_next")
    cld(a, R_A0, "DN")
    a.br("jc_next")
    a.label("ja_move")                     # a register is written first: the flags can then come from it
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "ja_mvfl")
    cld(a, R_A0, "DV")
    cld(a, R_A1, "SV")
    cld(a, R_A2, "SZ")
    a.call("jc_wreg")
    cld(a, R_V0, "DV")
    cst(a, "SV", R_V0)
    a.label("ja_mvfl")
    cld(a, R_A0, "SV")
    cld(a, R_V0, "SZ")
    a.addi(R_A2, R_V0, OP_TST * 8)
    a.call("jc_opsel")
    a.br("jc_next")

    # ------------------------------------------------------------------ address-register ops
    # jc_aop: OP (AOP_*), SZ (2/4), SRC (EA), AN (guest 8..15)
    a.label("jc_aop")
    cld(a, R_A0, "SRC")
    cld(a, R_A1, "SZ")
    a.addi(R_A2, 63, XA)
    a.call("jc_ea")
    cst(a, "SK", R_V0)
    cst(a, "SV", R_V1)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "jao_1")
    cld(a, R_A0, "SV")
    a.addi(R_A1, 63, 1)
    cld(a, R_A2, "SZ")
    a.call("jc_rd")
    a.addi(R_V0, 63, XV)
    cst(a, "SV", R_V0)
    a.br("jao_ext")
    a.label("jao_1")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jao_imm")
    cld(a, R_A0, "SV")
    a.call("jc_chk_pend")
    a.br("jao_ext")
    a.label("jao_imm")
    cld(a, R_V1, "SV")
    cld(a, R_V0, "SZ")
    a.cmpi(R_V0, 2)
    a.br_cc(CC_NE, "jao_imm4")
    a.sext16(R_V1, R_V1)
    a.label("jao_imm4")
    T(a, "li", XV, Rg(R_V1))
    a.addi(R_V0, 63, XV)
    cst(a, "SV", R_V0)
    a.addi(R_V0, 63, 4)
    cst(a, "SZ", R_V0)
    a.label("jao_ext")                     # word source: sign-extend into XV
    cld(a, R_V0, "SZ")
    a.cmpi(R_V0, 2)
    a.br_cc(CC_NE, "jao_op")
    cld(a, R_V1, "SV")
    T(a, "sxw", XV, Rg(R_V1))
    a.addi(R_V0, 63, XV)
    cst(a, "SV", R_V0)
    a.label("jao_op")
    a.call("jc_apply_pend")
    cld(a, R_A0, "AN")
    a.call("jc_use")
    cst(a, "DV", R_V0)
    cld(a, R_V1, "OP")
    a.cmpi(R_V1, AOP_CMPA)
    a.br_cc(CC_NE, "jao_nc")
    a.addi(R_A0, 63, K_CMP)
    a.call("jc_setkind")
    a.label("jao_nc")
    cld(a, R_V0, "DV")
    cld(a, R_V1, "SV")
    cld(a, R_V2, "OP")
    a.mov(QREGS[0], R_V0)
    a.mov(QREGS[1], R_V1)
    a.call("jao_sel")
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, AOP_CMPA)
    a.br_cc(CC_E, "jc_next")
    cld(a, R_A0, "AN")
    a.br("jc_next")
    a.label("jao_sel")
    _chain(a, R_V2, [(AOP_MOVEA, "em_mov"), (AOP_ADDA, "em_adda"), (AOP_SUBA, "em_suba"),
                     (AOP_CMPA, "em_cmpa")], "jc_panic")

    # ------------------------------------------------------------------ line 0: immediate ALU ops
    # ------------------------------------------------------------------ line E: register shifts, bit fields
    # bit fields: 1110 1ooo 11 <ea> + word 0 ddd O ooooo W wwwww (O, W: offset, width in a register)
    a.label("je_bf")
    a.testl(C_OP, 0x800)
    a.br_cc(CC_E, "jc_bail")               # memory shifts: interpreter
    _field(a, R_V0, C_OP, 8, 7)
    cst(a, "OP", R_V0)
    a.cmpi(R_V0, 5)                        # BFFFO: interpreter
    a.br_cc(CC_E, "jc_bail")
    a.andl(C_X, C_OP, 0x3F)
    a.addi(R_V1, 63, 0b1011)               # BFTST, BFEXTU, BFEXTS only read
    a.srl(R_V1, R_V1, R_V0)
    a.andi(R_V1, R_V1, 1)
    cst(a, "SK", R_V1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "jbf_alt")
    _ea_check(a, C_X, EA_CTL | EAC_DN)
    a.br("jbf_ok")
    a.label("jbf_alt")
    _ea_check(a, C_X, EA_CTL & ~(EAC_PCD | EAC_PCX) | EAC_DN)
    a.label("jbf_ok")
    a.addi(R_V0, 63, -1)
    cst(a, "CK_R", R_V0)
    a.call("jc_fetch16")
    cst(a, "IMMV", R_V0)
    a.cmpi(C_X, 8)
    a.br_cc(CC_B, "jbf_par")
    a.mov(R_A0, C_X)
    a.addi(R_A1, 63, 1)
    a.addi(R_A2, 63, XA)
    a.call("jc_ea")
    a.cmpi(R_V1, XA)
    a.br_cc(CC_E, "jbf_par")
    T(a, "mov", XA, Rg(R_V1))
    a.label("jbf_par")                     # parameters: XB = offset, XH = width
    for reg, flag, sh, mask in ((XB, 0x800, 6, 31), (XH, 0x20, 0, 31)):
        cld(a, C_Y, "IMMV")
        r, done = a.uid("jbf"), a.uid("jbf")
        a.testl(C_Y, flag)
        a.br_cc(CC_NE, r)
        _field(a, R_V0, C_Y, sh, mask)
        T(a, "li", reg, Rg(R_V0))
        a.br(done)
        a.label(r)
        _field(a, R_A0, C_Y, sh, 7)
        a.call("jc_use")
        T(a, "mov", reg, Rg(R_V0))
        a.label(done)
    cld(a, R_V0, "SK")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jbf_w")
    a.cmpi(C_X, 8)
    a.br_cc(CC_B, "jbf_rd")
    a.call("jc_stub")
    T(a, "bfr", Rg(R_V0))
    a.br("jbf_r1")
    a.label("jbf_rd")
    a.mov(R_A0, C_X)
    a.call("jc_use")
    T(a, "mov", XV, Rg(R_V0))
    T(a, "bfrd")
    a.label("jbf_r1")
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jbf_fv")
    cld(a, C_Y, "IMMV")
    _field(a, R_A0, C_Y, 12, 7)
    a.call("jc_use")
    cld(a, R_V1, "OP")
    a.cmpi(R_V1, 3)
    a.br_cc(CC_E, "jbf_s")
    T(a, "bfu", Rg(R_V0))
    a.br("jbf_fv")
    a.label("jbf_s")
    T(a, "bfs", Rg(R_V0))
    a.label("jbf_fv")                      # N Z from XV
    a.addi(C_Y, 63, XV)
    a.label("jbf_fl")
    a.addi(R_A0, 63, K_LOGIC)
    a.call("jc_setkind")
    T(a, "tst4", Rg(C_Y))
    a.br("jc_next")
    a.label("jbf_w")                       # XV = what goes in, XI = -1 if it changes the old value
    cld(a, R_V1, "OP")
    a.cmpi(R_V1, 7)
    a.br_cc(CC_E, "jbf_ins")
    a.addi(R_V0, 63, 0)
    a.cmpi(R_V1, 4)
    a.br_cc(CC_E, "jbf_li")                # BFCLR
    a.addi(R_V0, 63, -1)
    a.label("jbf_li")
    T(a, "li", XV, Rg(R_V0))
    a.br("jbf_xi")
    a.label("jbf_ins")
    cld(a, C_Y, "IMMV")
    _field(a, R_A0, C_Y, 12, 7)
    a.call("jc_use")
    T(a, "mov", XV, Rg(R_V0))
    a.label("jbf_xi")
    a.addi(R_V0, 63, 0)
    cld(a, R_V1, "OP")
    a.cmpi(R_V1, 2)
    a.br_cc(CC_NE, "jbf_xi1")
    a.addi(R_V0, 63, -1)                   # BFCHG
    a.label("jbf_xi1")
    T(a, "li", XI, Rg(R_V0))
    a.cmpi(C_X, 8)
    a.br_cc(CC_B, "jbf_wd")
    a.call("jc_stub")
    T(a, "bfw", Rg(R_V0))
    a.br("jbf_w1")
    a.label("jbf_wd")
    a.mov(R_A0, C_X)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    T(a, "mov", XA, Rg(C_X))
    T(a, "bfwd")
    T(a, "mov", Rg(C_X), XA)
    a.label("jbf_w1")
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, 7)
    a.br_cc(CC_E, "jbf_fv")
    a.addi(C_Y, 63, XI)
    a.br("jbf_fl")

    a.label("jh_e")                        # 1110 ccc d ss i tt rrr
    _field(a, R_V0, C_OP, 6, 3)
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "je_bf")
    _field(a, R_V1, C_OP, 3, 3)
    a.cmpi(R_V1, 2)
    a.br_cc(CC_E, "jc_bail")               # ROXL / ROXR
    a.addi(R_V2, 63, 1)
    a.sll(R_V0, R_V2, R_V0)
    cst(a, "SZ", R_V0)
    a.shli(R_V1, R_V1, 1)
    _field(a, R_V2, C_OP, 8, 1)
    a.or_(R_V1, R_V1, R_V2)
    cst(a, "OP", R_V1)
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    a.mov(C_X, R_V0)                       # destination register
    cld(a, R_V1, "CK_R")
    _field(a, C_Y, C_OP, 9, 7)
    a.testl(C_OP, 0x20)
    a.br_cc(CC_NE, "je_reg")
    a.cmpi(C_Y, 0)
    a.br_cc(CC_NE, "je_kill")
    a.addi(C_Y, 63, 8)
    a.br("je_kill")
    a.label("je_reg")
    a.cmp(C_Y, R_V1)
    a.br_cc(CC_NE, "je_var")
    cld(a, C_Y, "CK_V")
    a.andi(C_Y, C_Y, 63)

    a.label("je_kill")                     # C_Y = constant count
    a.call("je_forget")
    cld(a, R_V0, "SZ")
    a.cmpi(C_Y, 0)
    a.br_cc(CC_NE, "je_n")
    a.addi(R_A0, 63, K_LOGIC)              # 0: N Z from the operand, V = C = 0, X unchanged
    a.call("jc_setkind")
    a.mov(R_A0, C_X)
    cld(a, R_A2, "SZ")
    a.addi(R_A2, R_A2, OP_TST * 8)
    a.call("jc_opsel")
    a.br("jc_next")
    a.label("je_n")
    a.shli(R_V2, R_V0, 3)                  # width
    cld(a, R_V1, "OP")
    a.addi(R_A0, 63, K_ROT)
    a.cmpi(R_V1, 6)
    a.br_cc(CC_AE, "je_kind")
    a.cmp(C_Y, R_V2)
    a.br_cc(CC_A, "je_var")                # (only possible with the count in a register)
    a.cmpi(C_Y, 32)
    a.br_cc(CC_E, "je_var")
    a.addi(R_A0, 63, K_SHF)
    a.cmpi(R_V1, 1)
    a.br_cc(CC_NE, "je_kind")
    a.addi(R_A0, 63, K_ASL)
    a.label("je_kind")
    a.call("jc_setkind")
    cld(a, R_V0, "SZ")
    a.shli(R_V2, R_V0, 3)
    cld(a, R_V1, "OP")
    a.mov(QREGS[0], C_X)
    a.cmpi(R_V1, 6)
    a.br_cc(CC_AE, "je_rot")
    a.addi(QREGS[1], C_Y, -1)
    a.andi(QREGS[2], C_Y, 31)
    a.cmpi(R_V1, 2)                        # all but LSR start from the operand in the top bits
    a.br_cc(CC_E, "je_emc")
    a.sub(QREGS[1], QREGS[1], R_V2)
    a.addi(QREGS[1], QREGS[1], 32)
    a.br("je_emc")
    a.label("je_rot")
    a.addi(R_V3, R_V2, -1)
    a.and_(QREGS[1], C_Y, R_V3)            # ROL: left by n mod width
    a.sub(QREGS[2], R_V2, QREGS[1])
    a.cmpi(R_V1, 7)
    a.br_cc(CC_E, "je_emc")
    a.mov(R_V3, QREGS[1])                  # ROR: left by width - n
    a.mov(QREGS[1], QREGS[2])
    a.mov(QREGS[2], R_V3)
    a.cmpi(R_V0, 4)
    a.br_cc(CC_NE, "je_emc")
    a.andi(QREGS[1], QREGS[1], 31)
    a.label("je_emc")
    a.shli(R_V1, R_V1, 3)
    a.or_(R_V1, R_V1, R_V0)
    a.call("je_sel")
    a.br("jc_next")
    a.label("je_sel")
    _chain(a, R_V1, [(op * 8 + z, f"em_{nm}{z}") for op, nm in
                     ((0, "asr"), (1, "asl"), (2, "lsr"), (3, "lsl"), (6, "ror"), (7, "rol"))
                     for z in (4, 2, 1)], "jc_panic")
    a.label("je_forget")                   # the MOVEQ constant, if its register is shifted
    cld(a, R_V1, "CK_R")
    a.andi(R_V2, C_OP, 7)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "jc_ret")
    a.addi(R_V1, 63, -1)
    cst(a, "CK_R", R_V1)
    a.ret()

    a.label("je_var")                      # count in a register
    a.call("je_forget")
    a.addi(R_A0, 63, K_NONE)
    a.call("jc_setkind")                   # (captures X from a pending ADD/SUB)
    _field(a, R_A0, C_OP, 9, 7)
    a.call("jc_use")
    a.mov(C_Y, R_V0)
    cld(a, R_V0, "OP")
    a.mov(QREGS[0], C_X)
    a.mov(QREGS[1], C_Y)
    a.mov(QREGS[2], R_V0)
    cld(a, R_V1, "SZ")
    _chain(a, R_V1, [(1, "je_e1"), (2, "je_e2")], "je_e4")
    for z in (1, 2, 4):
        a.label(f"je_e{z}")
        a.call(f"em_sh{z}")
        a.br("jc_next")

    a.label("jh_0")
    _chain(a, C_OP, [(0x007C, "j0_orsr"), (0x027C, "j0_andsr"), (0x0A7C, "j0_eorsr")], "j0_nosr")
    for nm in ("or", "and", "eor"):        # ORI / ANDI / EORI #imm,SR
        a.label(f"j0_{nm}sr")
        a.call("jc_fetch16")
        a.mov(C_X, R_V0)
        if nm == "and":
            a.orl(C_X, C_X, 0xFFFF0000)
        a.call("j4_sup")
        a.call("jc_mat_hot")
        a.call("em_xout")
        T(a, f"sr_{nm}", XV, Rg(C_X))
        a.br("j4_wsr")
    a.label("j0_nosr")
    a.testl(C_OP, 0x100)
    a.br_cc(CC_NE, "j0_bitd")              # dynamic bit ops / MOVEP
    _field(a, R_V0, C_OP, 9, 7)
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "j0_bits")               # static bit ops
    imm_ops = {0: OP_OR, 1: OP_AND, 2: OP_SUB, 3: OP_ADD, 5: OP_EOR, 6: OP_CMP}
    for k, op in imm_ops.items():
        nx = a.uid("j0")
        a.cmpi(R_V0, k)
        a.br_cc(CC_NE, nx)
        a.addi(R_V1, 63, op)
        a.br("j0_ok")
        a.label(nx)
    a.br("jc_bail")
    a.label("j0_ok")
    cst(a, "OP", R_V1)
    _size_ss(a, R_V2, C_OP)
    cst(a, "SZ", R_V2)
    andl_ea = a.uid("j0ea")
    a.andl(C_X, C_OP, 0x3F)
    a.cmpi(R_V1, OP_CMP)
    a.br_cc(CC_E, andl_ea)
    _ea_check(a, C_X, EA_DALT)
    a.br(andl_ea + "_ok")
    a.label(andl_ea)
    _ea_check(a, C_X, EA_DALT | EAC_PCD | EAC_PCX)
    a.label(andl_ea + "_ok")
    cld(a, R_V2, "SZ")
    a.cmpi(R_V2, 4)
    a.br_cc(CC_E, "j0_l")
    a.call("jc_fetch16")
    cld(a, R_V2, "SZ")
    a.cmpi(R_V2, 1)
    a.br_cc(CC_NE, "j0_imm")
    a.andl(R_V0, R_V0, 0xFF)
    a.br("j0_imm")
    a.label("j0_l")
    a.call("jc_fetch32")
    a.label("j0_imm")
    cst(a, "IMMV", R_V0)
    _set_alu(a, None, None, SRC_IMM, None)
    cst(a, "DST", C_X)
    a.br("jc_alu")

    # bit ops: OP = BTST + type, SZ = 4 for Dn else 1; C_X = destination EA
    a.label("j0_bits")                     # 0000 1000 tt <ea> + bit number word
    a.andl(C_X, C_OP, 0x3F)
    a.call("j0_bit_common")
    a.call("jc_fetch16")
    a.andl(R_V0, R_V0, 0xFF)
    cst(a, "IMMV", R_V0)
    _set_alu(a, None, None, SRC_IMM, None)
    a.br("jc_alu")
    a.label("j0_bitd")                     # 0000 rrr 1 tt <ea>
    a.andl(C_X, C_OP, 0x3F)
    a.call("j0_bit_common")
    _field(a, R_V0, C_OP, 9, 7)
    cst(a, "SRC", R_V0)                    # Dn (mode 0)
    a.br("jc_alu")
    a.label("j0_bit_common")
    a.push_lr(R_LR)
    _field(a, R_V0, C_OP, 6, 3)
    a.addi(R_V0, R_V0, OP_BTST)
    cst(a, "OP", R_V0)
    cst(a, "DST", C_X)
    a.addi(R_V1, 63, 4)
    a.cmpi(C_X, 8)
    a.br_cc(CC_B, "j0_bsz")
    a.addi(R_V1, 63, 1)
    a.label("j0_bsz")
    cst(a, "SZ", R_V1)
    a.cmpi(R_V0, OP_BTST)
    a.br_cc(CC_E, "j0_btst")
    _ea_check(a, C_X, EA_DALT)
    a.pop_lr_ret()
    a.label("j0_btst")
    _ea_check(a, C_X, EA_DALT | EAC_PCD | EAC_PCX)
    a.pop_lr_ret()

    # ------------------------------------------------------------------ lines 1-3: MOVE / MOVEA
    a.label("jh_move")
    a.shri(R_V0, C_OP, 12)                 # 1 = B, 3 = W, 2 = L
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "jm_b")
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "jm_w")
    a.addi(R_V1, 63, 4)
    a.br("jm_sz")
    a.label("jm_w")
    a.addi(R_V1, 63, 2)
    a.br("jm_sz")
    a.label("jm_b")
    a.addi(R_V1, 63, 1)
    a.label("jm_sz")
    cst(a, "SZ", R_V1)
    a.andl(C_X, C_OP, 0x3F)               # source EA
    cst(a, "SRC", C_X)
    _field(a, R_V0, C_OP, 6, 7)            # destination mode
    _field(a, R_V2, C_OP, 9, 7)            # destination reg
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "jm_movea")
    a.shli(R_V0, R_V0, 3)
    a.or_(C_Y, R_V0, R_V2)
    cst(a, "DST", C_Y)
    cld(a, R_V1, "SZ")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_E, "jm_bsrc")
    _ea_check(a, C_X, EA_ALL)
    a.br("jm_dchk")
    a.label("jm_bsrc")
    _ea_check(a, C_X, EA_DATA)
    a.label("jm_dchk")
    _ea_check(a, C_Y, EA_DALT)
    a.addi(R_V0, 63, OP_MOVE)
    cst(a, "OP", R_V0)
    a.br("jc_alu")
    a.label("jm_movea")
    cld(a, R_V1, "SZ")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_E, "jc_bail")
    a.addi(R_V2, R_V2, 8)
    cst(a, "AN", R_V2)
    _ea_check(a, C_X, EA_ALL)
    a.addi(R_V0, 63, AOP_MOVEA)
    cst(a, "OP", R_V0)
    a.br("jc_aop")

    # ------------------------------------------------------------------ line 7: MOVEQ
    a.label("jh_7")
    a.testl(C_OP, 0x100)
    a.br_cc(CC_NE, "jc_bail")
    a.addi(R_A0, 63, K_LOGIC)
    a.call("jc_setkind")
    _field(a, R_A0, C_OP, 9, 7)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.andl(R_V1, C_OP, 0xFF)
    a.sext8(R_V1, R_V1)
    cst(a, "CK_V", R_V1)
    _field(a, R_V0, C_OP, 9, 7)
    cst(a, "CK_R", R_V0)
    T(a, "li", Rg(C_X), Rg(R_V1))
    T(a, "tst4", Rg(C_X))
    a.br("jc_next")

    # ------------------------------------------------------------------ line 5: ADDQ/SUBQ, DBRA
    a.label("jh_5")
    _field(a, R_V0, C_OP, 6, 3)
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "j5_cc")
    _field(a, R_V1, C_OP, 9, 7)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "j5_q")
    a.addi(R_V1, 63, 8)
    a.label("j5_q")
    cst(a, "IMMV", R_V1)
    _size_ss(a, R_V2, C_OP)
    cst(a, "SZ", R_V2)
    a.andl(C_X, C_OP, 0x3F)
    _field(a, R_V0, C_OP, 3, 7)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "j5_an")
    _ea_check(a, C_X, EA_DALT)
    cst(a, "DST", C_X)
    a.testl(C_OP, 0x100)
    a.addi(R_V0, 63, OP_ADD)
    a.br_cc(CC_E, "j5_add")
    a.addi(R_V0, 63, OP_SUB)
    a.label("j5_add")
    cst(a, "OP", R_V0)
    _set_alu(a, None, None, SRC_IMM, None)
    a.br("jc_alu")
    a.label("j5_an")                       # ADDQ/SUBQ #q,An: no flags, always 32 bits
    cld(a, R_V2, "SZ")
    a.cmpi(R_V2, 1)
    a.br_cc(CC_E, "jc_bail")
    a.andi(R_A0, C_OP, 7)
    a.addi(R_A0, R_A0, 8)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    cld(a, R_V1, "IMMV")
    a.testl(C_OP, 0x100)
    a.br_cc(CC_E, "j5_an_add")
    a.sub(R_V1, 63, R_V1)
    a.label("j5_an_add")
    T(a, "addi", Rg(C_X), Rg(C_X), Rg(R_V1))
    a.br("jc_next")
    a.label("j5_cc")                       # DBcc / Scc
    _field(a, R_V0, C_OP, 3, 7)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "j5_scc")
    _field(a, R_V1, C_OP, 8, 15)
    a.cmpi(R_V1, 1)
    a.br_cc(CC_E, "j5_dbf")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "j5_dbcc")
    a.call("jc_fetch16")                   # DBT: no operation
    a.br("jc_next")
    a.label("j5_dbcc")
    cst(a, "CC", R_V1)
    a.call("jc_mat_hot")
    a.mov(C_Y, C_NPC)
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.add(R_V0, R_V0, C_Y)
    a.testi(R_V0, 1)
    a.br_cc(CC_NE, "jc_bail")
    cst(a, "TGT", R_V0)
    a.addi(R_A1, 63, 4 * _br_word("dbcc"))
    a.call("jc_taken")
    a.mov(C_Y, R_V0)
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    cld(a, R_V1, "CC")
    T(a, "dbcc", Rg(R_V1), Rg(R_V0), Rg(C_Y))
    a.br("jb_cont")
    a.label("j5_scc")                      # Scc <ea>: jc_alu OP_SCC, SV = condition
    a.andl(C_X, C_OP, 0x3F)
    _ea_check(a, C_X, EA_DALT)
    cst(a, "DST", C_X)
    _field(a, R_V1, C_OP, 8, 15)
    cst(a, "SV", R_V1)
    _set_alu(a, OP_SCC, 1, EA_NONE, None)
    a.br("jc_alu")
    a.label("j5_dbf")
    a.mov(C_Y, C_NPC)                      # displacement base
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.add(R_V0, R_V0, C_Y)
    a.testi(R_V0, 1)
    a.br_cc(CC_NE, "jc_bail")
    cst(a, "TGT", R_V0)
    cld(a, R_V1, "BVPC")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "j5_dbf1")
    a.call("jc_unroll")
    a.br_cc(CC_E, "j5_dbf1")
    cst(a, "TGT", C_NPC)
    a.addi(R_V0, 63, 1)
    cst(a, "FOLLOW", R_V0)
    a.addi(R_A1, 63, 4 * _br_word("dbrax"))
    a.call("jc_taken")
    a.mov(C_Y, R_V0)
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    T(a, "dbrax", Rg(R_V0), Rg(C_Y))
    a.br("jb_cont")
    a.label("j5_dbf1")
    a.addi(R_A1, 63, 4 * _br_word("dbra"))
    a.call("jc_taken")
    a.mov(C_Y, R_V0)
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    T(a, "dbra", Rg(R_V0), Rg(C_Y))
    a.br("jb_cont")

    # ------------------------------------------------------------------ going on somewhere else
    # jc_seen(V0 = PC) -> equal if the block contains it already.  Clobbers V1-V4
    a.label("jc_seen")
    cld(a, R_V1, "SEG_PC")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jse_tab")
    a.cmp(R_V0, C_NPC)
    a.br_cc(CC_B, "jse_yes")
    a.label("jse_tab")
    cld(a, R_V2, "SEG_N")
    a.movl(R_V3, J_SEGS)
    a.label("jse_lp")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jse_no")
    a.ld32_cms(R_V1, R_V3)
    a.addi(R_V4, R_V3, 4)
    a.ld32_cms(R_V4, R_V4)
    a.addi(R_V3, R_V3, 8)
    a.addi(R_V2, R_V2, -1)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jse_lp")
    a.cmp(R_V0, R_V4)
    a.br_cc(CC_AE, "jse_lp")
    a.label("jse_yes")
    a.cmp(63, 63)
    a.ret()
    a.label("jse_no")
    a.cmpi(63, 1)
    a.ret()

    # jc_page(V0 = PC) -> V1 = its host address, 0: not possible; V2 = 1 if its page needs a guard.  Clobbers V0-V5
    a.label("jc_page")
    a.push_lr(R_LR)
    a.mov(R_V5, R_V0)
    a.testi(R_V5, 1)
    a.br_cc(CC_NE, "jpg_no")
    cld(a, R_V1, "BVPC")
    a.xor(R_V2, R_V1, R_V5)
    a.andl(R_V2, R_V2, 0xFFFFF000)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jpg_oth")
    cld(a, R_V2, "BHOST")
    a.sub(R_V1, R_V2, R_V1)
    a.add(R_V1, R_V1, R_V5)
    a.addi(R_V2, 63, 0)
    a.pop_lr_ret()
    a.label("jpg_oth")
    cld(a, R_V3, "FIRST")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "jpg_no")
    cld(a, R_V3, "XP")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "jpg_new")
    a.addi(R_V0, R_V3, XP_N)
    a.ld32_cms(R_V4, R_V0)
    a.addi(R_V3, R_V3, XP_PG)
    a.label("jpg_lp")
    a.cmpi(R_V4, 0)
    a.br_cc(CC_E, "jpg_new")
    a.ld32_cms(R_V0, R_V3)
    a.xor(R_V1, R_V0, R_V5)
    a.andl(R_V2, R_V1, 0xFFFFF000)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jpg_hit")
    a.addi(R_V3, R_V3, 12)
    a.addi(R_V4, R_V4, -1)
    a.br("jpg_lp")
    a.label("jpg_hit")                     # (V1 = offset in the page)
    a.addi(R_V3, R_V3, 4)
    a.ld32_cms(R_V3, R_V3)
    a.add(R_V1, R_V1, R_V3)
    a.addi(R_V2, 63, 0)
    a.pop_lr_ret()
    a.label("jpg_new")
    cld(a, R_V3, "XP")
    a.cmpi(R_V3, 0)
    a.br_cc(CC_E, "jpg_rec")
    a.addi(R_V3, R_V3, XP_N)
    a.ld32_cms(R_V3, R_V3)
    a.cmpi(R_V3, XP_PAGES)
    a.br_cc(CC_AE, "jpg_no")
    a.br("jpg_room")
    a.label("jpg_rec")
    cld(a, R_V3, "XP_USED")
    a.cmpl(R_V3, J_XPT_N)
    a.br_cc(CC_AE, "jpg_no")
    a.label("jpg_room")
    _tlb_lookup(a, R_V5, 0xFFFFF000, R4_ITAG, R4_IADD, "jpg_no")
    a.cmpl(R_V2, J_HOST_MAX)
    a.br_cc(CC_AE, "jpg_no")
    a.mov(R_V1, R_V2)
    a.shri(R_V0, R_V1, 12)                 # invalidated too often?
    a.shli(R_V0, R_V0, 3)
    a.addl(R_V0, R_V0, J_PAGES + 4)
    a.ld32_cms(R_V0, R_V0)
    a.cmpi(R_V0, JIT_XPG_LIMIT)
    a.br_cc(CC_AE, "jpg_no")
    a.addi(R_V2, 63, 1)
    a.pop_lr_ret()
    a.label("jpg_no")
    a.addi(R_V1, 63, 0)
    a.pop_lr_ret()

    # jc_follow(TGT, V1 = its host address, V2 = 1: with a guard): the next instruction of the block is the one at TGT.
    # Goes on at jc_next
    a.label("jc_follow")
    a.push(R_V1)
    a.push(R_V2)
    cld(a, R_A0, "SEG_H")
    a.mov(R_A1, C_HOST)
    a.call("jit_mark_code")
    cld(a, R_V0, "SEG_N")
    a.cmpi(R_V0, J_SEGS_N)
    a.br_cc(CC_AE, "jcf_full")
    a.shli(R_V1, R_V0, 3)
    a.addl(R_V1, R_V1, J_SEGS)
    a.addi(R_V0, R_V0, 1)
    cst(a, "SEG_N", R_V0)
    cld(a, R_V2, "SEG_PC")
    a.st32_cms(R_V1, R_V2)
    a.addi(R_V1, R_V1, 4)
    a.st32_cms(R_V1, C_NPC)
    a.label("jcf_full")
    a.pop(R_V2)
    a.pop(C_HOST)
    cld(a, C_NPC, "TGT")
    cst(a, "SEG_H", C_HOST)
    cst(a, "SEG_PC", C_NPC)
    a.andl(R_V0, C_HOST, 0xFFFFF000)
    a.call("jc_marks")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "jc_next")
    # note the page, then the guard
    cld(a, C_X, "XP")
    a.cmpi(C_X, 0)
    a.br_cc(CC_NE, "jcf_rec")
    cld(a, R_V0, "XP_USED")
    a.addi(R_V1, R_V0, 1)
    cst(a, "XP_USED", R_V1)
    a.shli(R_V0, R_V0, 6)
    a.addl(C_X, R_V0, J_XPT)
    cst(a, "XP", C_X)
    for off, n in ((XP_ENTRY, "BSTART"), (XP_PC, "BVPC"), (XP_TBE, "TBE")):
        cld(a, R_V1, n)
        a.addi(R_V0, C_X, off)
        a.st32_cms(R_V0, R_V1)
    a.shri(R_V1, R4_SKEY, 1)
    for off, r in ((XP_KEY, R_V1), (XP_N, 63), (XP_COUNT, 63)):
        a.addi(R_V0, C_X, off)
        a.st32_cms(R_V0, r)
    a.label("jcf_rec")
    a.addi(R_V0, C_X, XP_N)
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V2, R_V1, 1)
    a.st32_cms(R_V0, R_V2)
    a.shli(R_V2, R_V1, 3)
    a.shli(R_V1, R_V1, 2)
    a.add(R_V2, R_V2, R_V1)
    a.add(R_V2, R_V2, C_X)
    a.addi(R_V2, R_V2, XP_PG)
    a.andl(R_V0, C_NPC, 0xFFFFF000)
    a.st32_cms(R_V2, R_V0)
    a.andl(R_V0, C_HOST, 0xFFFFF000)
    a.addi(R_V1, R_V2, 4)
    a.st32_cms(R_V1, R_V0)
    a.shri(R_V0, C_HOST, 12)
    a.shli(R_V1, R_V0, 3)
    a.addl(R_V1, R_V1, J_PAGES + 4)
    a.ld32_cms(R_V1, R_V1)
    a.addi(R_V2, R_V2, 8)
    a.st32_cms(R_V2, R_V1)
    a.shri(R_V1, R_V0, 5)
    a.shli(R_V1, R_V1, 2)
    a.addl(R_V1, R_V1, J_XPG)
    a.andi(R_V0, R_V0, 31)
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V0)
    a.ld32_cms(R_V0, R_V1)
    a.or_(R_V0, R_V0, R_V2)
    a.st32_cms(R_V1, R_V0)
    a.addi(R_A1, C_N, 1)
    a.call("jc_tick")
    a.call("jc_kout")
    a.push(C_JC)
    a.call("jc_swap")
    T(a, "xpx", Rg(C_NPC), Rg(C_X))
    a.call("jc_swap")
    a.pop(R_V1)
    a.orl(R_V1, R_V1, SIDE_EXIT)
    a.shri(R_V0, R4_SKEY, 1)
    T(a, "xpg", Rg(R_V0), Rg(R_V1))
    a.br("jc_next")

    # jc_unroll -> not equal: one more copy of the loop from the block's start to this instruction
    a.label("jc_unroll")
    cld(a, R_V0, "FIRST")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jcu_0")
    cld(a, R_V0, "UN_LEFT")
    a.cmpi(R_V0, -1)
    a.br_cc(CC_NE, "jcu_1")
    a.addi(R_V0, 63, 0)                    # further copies
    a.addi(R_V1, C_N, 1)
    a.addl(R_V2, C_JH, -J_IR & MASK32)     # what one takes in J_IR
    a.addi(R_V3, R_V1, 0)
    a.mov(R_V4, R_V2)
    a.label("jcu_lp")
    a.add(R_V3, R_V3, R_V1)
    a.add(R_V4, R_V4, R_V2)
    a.cmpi(R_V3, JIT_UNROLL_INSNS)
    a.br_cc(CC_A, "jcu_1")
    a.cmpl(R_V4, J_IR_LIMIT - 0x400)
    a.br_cc(CC_A, "jcu_1")
    a.addi(R_V0, R_V0, 1)
    a.cmpi(R_V0, JIT_UNROLL - 1)
    a.br_cc(CC_B, "jcu_lp")
    a.label("jcu_1")
    a.cmpi(R_V0, 0)
    a.addi(R_V1, R_V0, -1)
    a.br_cc(CC_E, "jcu_0")
    cst(a, "UN_LEFT", R_V1)
    a.cmpi(63, 1)
    a.ret()
    a.label("jcu_0")
    cst(a, "UN_LEFT", 63)
    a.cmp(63, 63)
    a.ret()

    # ------------------------------------------------------------------ line 6: Bcc / BRA / BSR
    a.label("jh_6")
    a.mov(C_Y, C_NPC)                      # displacement base = PC + 2
    a.andl(R_V0, C_OP, 0xFF)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jb_w")
    a.cmpl(R_V0, 0xFF)
    a.br_cc(CC_E, "jb_l")
    a.sext8(R_V0, R_V0)
    a.br("jb_t")
    a.label("jb_w")
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.br("jb_t")
    a.label("jb_l")
    a.call("jc_fetch32")
    a.label("jb_t")
    a.add(R_V0, R_V0, C_Y)
    a.testi(R_V0, 1)
    a.br_cc(CC_NE, "jc_bail")
    cst(a, "TGT", R_V0)
    _field(a, C_X, C_OP, 8, 15)            # condition
    a.cmpi(C_X, 1)
    a.br_cc(CC_E, "jb_bsr")
    a.br_cc(CC_A, "jb_cond")
    a.label("jb_always")                   # BRA (or a condition known true): go on there, unless the block has it already
    cld(a, R_V0, "TGT")
    cld(a, R_V1, "BVPC")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "jb_loop")
    cld(a, R_V1, "FIRST")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jb_leave")
    a.call("jc_seen")
    a.br_cc(CC_E, "jb_leave")
    cld(a, R_V1, "JLIM")
    a.addi(R_V2, C_N, 2)
    a.cmp(R_V2, R_V1)
    a.br_cc(CC_AE, "jb_leave")
    a.label("jb_goto")
    cld(a, R_V0, "TGT")
    a.call("jc_page")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jc_follow")
    a.label("jb_leave")
    a.call("jc_exit_const")
    a.br("jc_term")
    a.label("jb_loop")
    a.call("jc_unroll")
    a.br_cc(CC_NE, "jb_goto")
    a.br("jb_leave")
    a.label("jb_bsr")                      # push the return address, then the same (a call the block is in: exit)
    a.mov(R_A0, C_NPC)
    a.call("jc_push_const")
    cld(a, R_V0, "TGT")
    a.call("jc_seen")
    a.br_cc(CC_E, "jb_leave")
    a.cmpi(C_N, JIT_CALL_INSNS)
    a.br_cc(CC_AE, "jb_leave")
    cld(a, R_V1, "FIRST")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jb_leave")
    cld(a, R_V1, "JLIM")
    a.addi(R_V2, C_N, 2)
    a.cmp(R_V2, R_V1)
    a.br_cc(CC_AE, "jb_leave")
    cld(a, R_V0, "RS_N")
    a.cmpi(R_V0, J_RSTK_N)
    a.br_cc(CC_AE, "jb_leave")
    a.shli(R_V1, R_V0, 2)
    a.addl(R_V1, R_V1, J_RSTK)
    a.st32_cms(R_V1, C_NPC)
    a.addi(R_V0, R_V0, 1)
    cst(a, "RS_N", R_V0)
    a.br("jb_goto")

    a.label("jb_cond")
    cld(a, R_V0, "TGT")                    # back to the block's start: leave if the loop ends, and go on with one more
    cld(a, R_V1, "BVPC")                   # copy of it
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "jb_cond1")
    a.call("jc_unroll")
    a.br_cc(CC_E, "jb_cond1")
    a.xori(C_X, C_X, 1)
    cst(a, "TGT", C_NPC)
    a.addi(R_V0, 63, 1)
    cst(a, "FOLLOW", R_V0)
    a.label("jb_cond1")
    a.addi(C_Y, 63, 0)                     # chosen strategy
    for kind in (K_LOGIC, K_ADD, K_SUB, K_CMP, K_SHF, K_ASL, K_ROT):
        nk = a.uid("jbk")
        a.cmpi(C_KIND, kind)
        a.br_cc(CC_NE, nk)
        for cc in range(2, 16):
            act = _bcc_action(kind, cc)
            nx = a.uid("jbc")
            a.cmpi(C_X, cc)
            a.br_cc(CC_NE, nx)
            if act == "never":
                a.br("jb_nottaken")
            elif act == "always":
                a.br("jb_always")
            elif act == "mat":
                a.br("jb_mat")
            else:
                tname, hcc = act
                a.movl(C_Y, ((5 << 29) | (hcc << 25)) | {"tr": 0, "tsub": 1, "tx": 2}[tname])
                a.br("jb_emit")
            a.label(nx)
        a.br("jc_bail")
        a.label(nk)
    a.cmpi(C_KIND, K_DYN)
    a.br_cc(CC_NE, "jb_sr")
    a.label("jb_mat")
    a.call("jc_mat_hot")
    a.label("jb_sr")                       # evaluate from the materialised SR
    a.addi(R_A1, 63, 4 * _br_word("tsr"))
    a.call("jc_taken")
    T(a, "tsr", Rg(C_X), Rg(R_V0))
    a.br("jb_cont")
    a.label("jb_emit")                     # C_Y = branch prefix | 1 if tsub, 2 if tx
    assert _br_word("tr") == _br_word("tsub") == _br_word("tx")
    a.addi(R_A1, 63, 4 * _br_word("tr"))
    a.call("jc_taken")
    a.shri(R_V0, R_V0, 3)
    a.andl(R_V0, R_V0, 0x7FFFFF)
    a.andl(R_V1, C_Y, 0xFE000000)
    a.or_(R_V0, R_V0, R_V1)
    a.testi(C_Y, 1)
    a.br_cc(CC_NE, "jb_tsub")
    a.testi(C_Y, 2)
    a.br_cc(CC_NE, "jb_tx")
    T(a, "tr", Rg(R_V0))
    a.br("jb_cont")
    a.label("jb_tx")
    T(a, "tx", Rg(R_V0))
    a.br("jb_cont")
    a.label("jb_tsub")
    T(a, "tsub", Rg(R_V0))
    a.label("jb_nottaken")
    cld(a, R_V0, "FOLLOW")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_next")
    a.br("jb_again")
    a.label("jb_cont")                     # a backward branch to the block start ends the block
    cld(a, R_V0, "FOLLOW")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jb_cont1")
    a.label("jb_again")
    cld(a, R_V0, "BVPC")
    cst(a, "TGT", R_V0)
    cld(a, R_V1, "BHOST")
    a.addi(R_V2, 63, 0)
    a.br("jc_follow")
    a.label("jb_cont1")
    cld(a, R_V0, "TGT")
    cld(a, R_V1, "BVPC")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "jc_end_after")
    a.br("jc_next")

    # jc_push_const(A0 = value): A7 -= 4 ; (A7) = value  (probe first)
    a.label("jc_push_const")
    a.push_lr(R_LR)
    a.push(R_A0)
    a.call("jc_stub")
    a.mov(R_V3, R_V0)
    a.pop(R_V0)
    a.bswap32(R_V1, R_V0)
    T(a, "push4i", Rg(R_V1), Rg(R_V3))
    a.pop_lr_ret()

    # ------------------------------------------------------------------ line 4
    a.label("jh_4")
    _chain(a, C_OP, [(0x4E71, "jc_next"), (0x4E75, "j4_rts"), (0x4E73, "j4_rte")], "j4_a")
    a.label("j4_a")
    a.andl(R_V0, C_OP, 0xFFC0)
    _chain(a, R_V0, [(0x4E80, "j4_jsr"), (0x4EC0, "j4_jmp"), (0x4840, "j4_pea"),
                     (0x40C0, "j4_fsr"), (0x46C0, "j4_tsr")], "j4_b")
    a.label("j4_b")
    a.andl(R_V0, C_OP, 0xFFF8)
    _chain(a, R_V0, [(0x4E50, "j4_link"), (0x4E58, "j4_unlk"), (0x4880, "j4_extw"), (0x48C0, "j4_extl"),
                     (0x49C0, "j4_extbl")], "j4_c")
    a.label("j4_c")
    a.andl(R_V0, C_OP, 0xFB80)
    a.cmpl(R_V0, 0x4880)
    a.br_cc(CC_E, "j4_movem")
    a.andl(R_V0, C_OP, 0xF1C0)
    a.cmpl(R_V0, 0x41C0)
    a.br_cc(CC_E, "j4_lea")
    a.andl(R_V0, C_OP, 0xFF00)
    _chain(a, R_V0, [(0x4200, "j4_clr"), (0x4400, "j4_neg"), (0x4600, "j4_not"), (0x4A00, "j4_tst")],
           "jc_bail")

    for lbl, op in (("j4_clr", OP_CLR), ("j4_neg", OP_NEG), ("j4_not", OP_NOT)):
        a.label(lbl)
        _size_ss(a, R_V2, C_OP)
        cst(a, "SZ", R_V2)
        a.andl(C_X, C_OP, 0x3F)
        _ea_check(a, C_X, EA_DALT)
        cst(a, "DST", C_X)
        _set_alu(a, op, None, EA_NONE, None)
        a.br("jc_alu")
    a.label("j4_tst")
    _size_ss(a, R_V2, C_OP)
    cst(a, "SZ", R_V2)
    a.andl(C_X, C_OP, 0x3F)
    a.cmpi(R_V2, 1)
    a.br_cc(CC_E, "j4_tstb")
    _ea_check(a, C_X, EA_ALL)
    a.br("j4_tst2")
    a.label("j4_tstb")
    _ea_check(a, C_X, EA_DATA)
    a.label("j4_tst2")
    cst(a, "SRC", C_X)
    _set_alu(a, OP_TST, None, None, EA_NONE)
    a.br("jc_alu")

    a.label("j4_extw")
    a.movl(C_Y, TEMPLATES["extw"].addr)
    a.br("j4_ext")
    a.label("j4_extl")
    a.movl(C_Y, TEMPLATES["extl"].addr)
    a.br("j4_ext")
    a.label("j4_extbl")
    a.movl(C_Y, TEMPLATES["extbl"].addr)
    a.label("j4_ext")
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.addi(R_A0, 63, K_LOGIC)
    a.call("jc_setkind")
    a.mov(QREGS[0], C_X)
    a.movl(R_V0, TEMPLATES["extw"].addr)
    a.cmp(C_Y, R_V0)
    a.br_cc(CC_NE, "j4_ext1")
    a.call("em_extw")
    a.br("jc_next")
    a.label("j4_ext1")
    a.movl(R_V0, TEMPLATES["extl"].addr)
    a.cmp(C_Y, R_V0)
    a.br_cc(CC_NE, "j4_ext2")
    a.call("em_extl")
    a.br("jc_next")
    a.label("j4_ext2")
    a.call("em_extbl")
    a.br("jc_next")

    # MOVE SR,Dn / MOVE SR,-(SP)
    a.label("j4_fsr")
    a.andl(R_V0, C_OP, 0x38)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "j4_fsrd")
    a.cmpl(C_OP, 0x40E7)
    a.br_cc(CC_NE, "jc_bail")
    a.call("j4_sup")
    a.call("jc_mat_hot")
    a.call("em_xout")
    a.addi(R_A0, 63, 15)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.call("jc_stub")
    T(a, "wr2v", Rg(C_X), -2, Rg(R_V0), R_SR)
    T(a, "addi", Rg(C_X), Rg(C_X), -2)
    a.br("jc_next")
    a.label("j4_fsrd")
    a.call("j4_sup")
    a.call("jc_mat_hot")
    a.call("em_xout")
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    a.mov(R_A0, R_V0)
    a.addi(R_A1, 63, R_SR)
    a.addi(R_A2, 63, 2)
    a.call("jc_wreg")
    a.br("jc_next")
    # MOVE Dn,SR / MOVE (SP)+,SR / MOVE #imm,SR: ends the block
    a.label("j4_tsr")
    a.cmpl(C_OP, 0x46FC)
    a.br_cc(CC_E, "j4_tsri")
    a.cmpl(C_OP, 0x46DF)
    a.br_cc(CC_E, "j4_tsrp")
    a.andl(R_V0, C_OP, 0x38)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jc_bail")
    a.call("j4_sup")
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    T(a, "mov", XV, Rg(R_V0))
    a.br("j4_wsr")
    a.label("j4_tsri")
    a.call("jc_fetch16")
    a.mov(C_X, R_V0)
    a.call("j4_sup")
    T(a, "li", XV, Rg(C_X))
    a.br("j4_wsr")
    a.label("j4_tsrp")
    a.call("j4_sup")
    a.addi(R_A0, 63, 15)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.call("jc_stub")
    T(a, "rd2", Rg(C_X), 0, Rg(R_V0))
    a.call("j4_wsr1")
    T(a, "addi", Rg(C_X), Rg(C_X), 2)
    a.br("jc_end_after")
    a.label("j4_wsr")
    a.call("j4_wsr1")
    a.br("jc_end_after")
    a.label("j4_wsr1")                     # emit SR = XV; the flags now live in SR
    a.push_lr(R_LR)
    a.call("jc_stub")
    a.addi(R_V1, C_N, 1)
    a.sub(R_V1, R_V1, C_TKD)
    T(a, "wsr", XV, Rg(R_V1), Rg(R_V0))
    a.call("em_xin")
    a.addi(C_KIND, 63, K_NONE)
    a.movl(C_KREG, 0xFF)
    a.pop_lr_ret()
    a.label("j4_sup")
    a.push_lr(R_LR)
    a.call("jc_stub")
    T(a, "sup", Rg(R_V0))
    a.pop_lr_ret()

    a.label("j4_pea")
    a.andl(C_X, C_OP, 0x3F)
    a.shri(R_V0, C_X, 3)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "j4_swap")
    _ea_check(a, C_X, EA_CTL)
    a.mov(R_A0, C_X)
    a.addi(R_A1, 63, 4)
    a.addi(R_A2, 63, XA)
    a.addi(R_V0, 63, 0)
    cst(a, "EA_CHK", R_V0)              # address only: no access guess
    a.call("jc_ea")
    cst(a, "SAVE3", R_V1)
    a.call("jc_stub")
    cld(a, R_V1, "SAVE3")
    T(a, "push4", Rg(R_V1), Rg(R_V0))
    a.br("jc_next")
    # MOVEM (An / (An)+ / -(An) never in the list): one probe + page-range check, then the moves
    # vars: DK = mode, SZ = 2/4, OP = 1 for memory -> registers, IMMV = mask, DN = bytes,
    #       SV = address register, AN = guest An of (An)+ / -(An), SAVE2/3 = host addr / reg
    a.label("j4_movem")
    _field(a, R_V0, C_OP, 3, 7)
    cst(a, "DK", R_V0)
    a.addi(R_V1, 63, 2)
    a.testl(C_OP, 0x40)
    a.br_cc(CC_E, "j4m_sz")
    a.addi(R_V1, 63, 4)
    a.label("j4m_sz")
    cst(a, "SZ", R_V1)
    _field(a, R_V2, C_OP, 10, 1)
    cst(a, "OP", R_V2)
    a.call("jc_fetch16")
    cst(a, "IMMV", R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_bail")
    a.andl(C_X, C_OP, 0x3F)
    cld(a, R_V2, "OP")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "j4m_ldc")
    _ea_check(a, C_X, EAC_AI | EAC_PD | EAC_D16 | EAC_IDX | EAC_AW | EAC_AL)
    a.br("j4m_cnt")
    a.label("j4m_ldc")
    _ea_check(a, C_X, EAC_AI | EAC_PI | EAC_D16 | EAC_IDX | EAC_AW | EAC_AL | EAC_PCD | EAC_PCX)
    a.label("j4m_cnt")
    cld(a, R_V0, "IMMV")
    a.addi(R_V1, 63, 0)
    a.label("j4m_pc")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "j4m_pcd")
    a.andi(R_V2, R_V0, 1)
    a.add(R_V1, R_V1, R_V2)
    a.shri(R_V0, R_V0, 1)
    a.br("j4m_pc")
    a.label("j4m_pcd")
    a.shli(R_V1, R_V1, 1)
    cld(a, R_V2, "SZ")
    a.cmpi(R_V2, 4)
    a.br_cc(CC_NE, "j4m_tot")
    a.shli(R_V1, R_V1, 1)
    a.label("j4m_tot")
    cst(a, "DN", R_V1)                     # total bytes (<= 64)
    a.andi(R_A0, C_OP, 7)
    a.addi(R_A0, R_A0, 8)
    cst(a, "AN", R_A0)
    cst(a, "EA_AN", R_A0)
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "j4m_pi")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "j4m_pd")
    a.mov(R_A0, C_X)
    cld(a, R_A1, "SZ")
    a.addi(R_A2, 63, XA)
    a.call("jc_ea")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "jc_panic")
    cst(a, "SV", R_V1)
    a.br("j4m_probe")
    a.label("j4m_pi")                      # (An)+: bit 8 + n must be clear
    cld(a, R_V1, "IMMV")
    a.srl(R_V1, R_V1, R_A0)
    a.andi(R_V1, R_V1, 1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jc_bail")
    a.call("jc_use")
    cst(a, "SV", R_V0)
    a.addi(R_A0, R_V0, 0)
    a.call("jc_chk_pend")
    a.addi(R_A0, 63, 0)
    a.call("jc_gchk_an")
    a.br("j4m_probe")
    a.label("j4m_pd")                      # -(An): bit 7 - n (= 15 - An) must be clear
    a.addi(R_V1, 63, 15)
    a.sub(R_V1, R_V1, R_A0)
    cld(a, R_V2, "IMMV")
    a.srl(R_V2, R_V2, R_V1)
    a.andi(R_V2, R_V2, 1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jc_bail")
    a.call("jc_use")
    a.push(R_V0)
    a.mov(R_A0, R_V0)
    a.call("jc_chk_pend")
    cld(a, R_V1, "DN")
    a.sub(R_A0, 63, R_V1)
    a.call("jc_gchk_an")
    a.pop(R_V0)
    cst(a, "SV", R_V0)
    a.label("j4m_probe")                   # XI = host address, XA = guest address
    a.call("jc_stub")
    cld(a, QREGS[0], "SV")
    cld(a, QREGS[2], "DN")
    a.mov(QREGS[3], R_V0)
    a.addi(QREGS[1], 63, 0)
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_NE, "j4m_pn")
    a.sub(QREGS[1], 63, QREGS[2])
    a.label("j4m_pn")
    a.addi(QREGS[2], QREGS[2], -2)
    cld(a, R_V0, "OP")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "j4m_pr")
    a.call("em_pwn")
    a.br("j4m_pd2")
    a.label("j4m_pr")
    a.call("em_prn")
    a.label("j4m_pd2")
    cld(a, C_X, "IMMV")
    a.addi(C_Y, 63, 0)                     # register 0..15
    a.label("j4m_lp")
    a.cmpi(C_Y, 16)
    a.br_cc(CC_E, "j4m_upd")
    cld(a, R_V0, "DK")
    a.mov(R_V1, C_Y)
    a.cmpi(R_V0, 4)
    a.br_cc(CC_NE, "j4m_b")
    a.addi(R_V1, 63, 15)
    a.sub(R_V1, R_V1, C_Y)
    a.label("j4m_b")
    a.srl(R_V2, C_X, R_V1)
    a.andi(R_V2, R_V2, 1)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_E, "j4m_nx")
    a.mov(R_A0, C_Y)
    a.call("jc_use")
    a.mov(QREGS[0], R_V0)
    cld(a, R_V0, "OP")
    cld(a, R_V1, "SZ")
    a.shli(R_V0, R_V0, 3)
    a.or_(R_V0, R_V0, R_V1)
    a.call("j4m_sel")
    a.label("j4m_nx")
    a.addi(C_Y, C_Y, 1)
    a.br("j4m_lp")
    a.label("j4m_sel")
    _chain(a, R_V0, [(2, "em_shpv2"), (4, "em_shpv4"), (10, "em_lhpv2"), (12, "em_lhpv4")], "jc_panic")
    a.label("j4m_upd")
    cld(a, R_V0, "DK")
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "j4m_upi")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_NE, "jc_next")
    cld(a, R_A0, "AN")
    a.call("jc_use")
    T(a, "mov", Rg(R_V0), XA)
    a.br("jc_next")
    a.label("j4m_upi")
    cld(a, R_A0, "AN")
    a.call("jc_use")
    cld(a, R_V1, "DN")
    T(a, "addi", Rg(R_V0), Rg(R_V0), Rg(R_V1))
    a.br("jc_next")

    a.label("j4_swap")
    a.andi(R_A0, C_OP, 7)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.addi(R_A0, 63, K_LOGIC)
    a.call("jc_setkind")
    T(a, "swap", Rg(C_X))
    a.br("jc_next")

    a.label("j4_lea")
    a.andl(C_X, C_OP, 0x3F)
    _ea_check(a, C_X, EA_CTL)
    _field(a, R_A0, C_OP, 9, 7)
    a.addi(R_A0, R_A0, 8)
    cst(a, "AN", R_A0)
    a.call("jc_use")
    cst(a, "DV", R_V0)
    a.mov(R_A0, C_X)
    a.addi(R_A1, 63, 4)
    a.mov(R_A2, R_V0)
    a.addi(R_V0, 63, 0)
    cst(a, "EA_CHK", R_V0)              # address only: no access guess
    a.call("jc_ea")
    cld(a, R_V0, "DV")
    a.cmp(R_V1, R_V0)
    a.br_cc(CC_E, "j4_lea_d")
    T(a, "mov", Rg(R_V0), Rg(R_V1))
    a.label("j4_lea_d")
    cld(a, R_A0, "AN")
    a.br("jc_next")

    # A-line instructions and RTE end the block
    a.label("jh_a")
    a.call("jc_mat_hot")                   # (the flags go to the stack)
    a.call("em_xout")
    a.movl(R_A2, M040_CODE_BASE + a._labels["jx_aline"])
    a.br("jha_go")
    a.label("j4_rte")
    a.movl(R_A2, M040_CODE_BASE + a._labels["jx_rte"])
    a.label("jha_go")
    a.push(R_A2)
    a.addi(R_A1, C_N, 1)
    a.call("jc_tick")
    a.call("jc_kout")
    a.pop(R_V0)
    T(a, "trap", Rg(C_PC), Rg(R_V0))
    a.br("jc_term")

    a.label("j4_rts")
    a.addi(R_A0, 63, 15)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.call("jc_stub")
    T(a, "rd4", Rg(C_X), 0, Rg(R_V0))
    # back to a call of this block?
    cld(a, R_V0, "RS_N")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "j4_rtsx")
    a.addi(R_V0, R_V0, -1)
    cst(a, "RS_N", R_V0)
    a.shli(R_V0, R_V0, 2)
    a.addl(R_V0, R_V0, J_RSTK)
    a.ld32_cms(R_V0, R_V0)
    cst(a, "TGT", R_V0)
    a.call("jc_seen")
    a.br_cc(CC_E, "j4_rtsx")
    cld(a, R_V1, "JLIM")
    a.addi(R_V2, C_N, 2)
    a.cmp(R_V2, R_V1)
    a.br_cc(CC_AE, "j4_rtsx")
    T(a, "addi", Rg(C_X), Rg(C_X), 4)
    a.addi(R_A1, C_N, 1)
    a.call("jc_tick")
    a.call("jc_kout")
    cld(a, R_V0, "TGT")
    a.movl(R_V1, (M040_CODE_BASE + a._labels["jx_look"]) | SIDE_EXIT)
    T(a, "rtsp", Rg(R_V0), Rg(R_V1))
    a.br("jb_goto")
    a.label("j4_rtsx")
    a.orl(R_V0, C_STUB, SIDE_EXIT)
    T(a, "odd", XV, Rg(R_V0))
    T(a, "addi", Rg(C_X), Rg(C_X), 4)
    a.addi(R_A0, 63, XV)
    a.call("jc_exit_dyn")
    a.br("jc_term")

    a.label("j4_jmp")
    a.andl(C_X, C_OP, 0x3F)
    _ea_check(a, C_X, EA_CTL)
    a.mov(R_A0, C_X)
    a.addi(R_A1, 63, 4)
    a.addi(R_A2, 63, XA)
    a.addi(R_V0, 63, 0)
    cst(a, "EA_CHK", R_V0)              # address only: no access guess
    a.call("jc_ea")
    a.mov(C_X, R_V1)
    a.call("j4_const")
    a.br_cc(CC_E, "jb_always")
    a.call("jc_stub")
    T(a, "odd", Rg(C_X), Rg(R_V0))
    a.mov(R_A0, C_X)
    a.call("jc_exit_dyn")
    a.br("jc_term")
    a.label("j4_const")                    # equal: the address is the constant TGT
    cld(a, R_V0, "EA_CV")
    cst(a, "TGT", R_V0)
    a.andi(R_V0, R_V0, 1)
    cld(a, R_V1, "EA_ISC")
    a.xori(R_V1, R_V1, 1)
    a.or_(R_V0, R_V0, R_V1)
    a.cmpi(R_V0, 0)
    a.ret()

    a.label("j4_jsr")
    a.andl(C_X, C_OP, 0x3F)
    _ea_check(a, C_X, EA_CTL)
    a.cmpi(C_X, 0x17)                      # JSR (A7): target depends on the old A7
    a.br_cc(CC_E, "jc_bail")
    a.mov(R_A0, C_X)
    a.addi(R_A1, 63, 4)
    a.addi(R_A2, 63, XB)                # (the push clobbers XA)
    a.addi(R_V0, 63, 0)
    cst(a, "EA_CHK", R_V0)              # address only: no access guess
    a.call("jc_ea")
    a.mov(C_X, R_V1)
    a.call("j4_const")
    a.br_cc(CC_E, "jb_bsr")
    a.call("jc_stub")
    T(a, "odd", Rg(C_X), Rg(R_V0))
    a.mov(R_A0, C_NPC)
    a.call("jc_push_const")
    a.mov(R_A0, C_X)
    a.call("jc_exit_dyn")
    a.br("jc_term")

    a.label("j4_link")
    a.andi(R_A0, C_OP, 7)
    a.cmpi(R_A0, 7)
    a.br_cc(CC_E, "jc_bail")
    a.addi(R_A0, R_A0, 8)
    a.call("jc_use")
    a.mov(C_X, R_V0)                       # An host
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    cst(a, "SAVE3", R_V0)
    a.call("jc_stub")
    T(a, "push4", Rg(C_X), Rg(R_V0))
    T(a, "mov", Rg(C_X), gh(15))
    cld(a, R_V0, "SAVE3")
    T(a, "addl", gh(15), gh(15), Rg(R_V0))
    a.br("jc_next")

    a.label("j4_unlk")
    a.andi(R_A0, C_OP, 7)
    a.cmpi(R_A0, 7)
    a.br_cc(CC_E, "jc_bail")
    a.addi(R_A0, R_A0, 8)
    a.call("jc_use")
    a.mov(C_X, R_V0)
    a.addi(R_A0, 63, 15)
    a.call("jc_use")
    a.mov(C_Y, R_V0)
    a.call("jc_stub")
    T(a, "rd4", Rg(C_X), 0, Rg(R_V0))
    T(a, "addi", Rg(C_Y), Rg(C_X), 4)
    T(a, "mov", Rg(C_X), XV)
    a.br("jc_next")

    # ------------------------------------------------------------------ lines 8/9/B/C/D
    for line, lbl in ((8, "jh_8"), (9, "jh_9"), (11, "jh_b"), (12, "jh_c"), (13, "jh_d")):
        base_op = {8: OP_OR, 9: OP_SUB, 11: OP_CMP, 12: OP_AND, 13: OP_ADD}[line]
        a.label(lbl)
        if line == 11:                     # CMPM (Ay)+,(Ax)+
            a.andl(R_V0, C_OP, 0xF138)
            a.cmpl(R_V0, 0xB108)
            a.br_cc(CC_NE, lbl + "_0")
            _field(a, R_V1, C_OP, 6, 3)
            a.cmpi(R_V1, 3)
            a.br_cc(CC_NE, "jc_cmpm")
            a.label(lbl + "_0")
        if line == 12:
            a.andl(R_V0, C_OP, 0xF1F8)
            _chain(a, R_V0, [(0xC140, "jc_exg_dd"), (0xC148, "jc_exg_aa"), (0xC188, "jc_exg_da")], lbl + "_0")
            a.label(lbl + "_0")
        _field(a, R_V0, C_OP, 6, 7)        # opmode
        a.andl(C_X, C_OP, 0x3F)            # EA
        _field(a, R_V2, C_OP, 9, 7)        # Dn / An
        if line == 12:
            a.cmpi(R_V0, 3)
            a.br_cc(CC_E, "jc_mulu")
            a.cmpi(R_V0, 7)
            a.br_cc(CC_E, "jc_muls")
        if line in (9, 11, 13):
            a.cmpi(R_V0, 3)
            a.br_cc(CC_E, lbl + "_aw")
            a.cmpi(R_V0, 7)
            a.br_cc(CC_E, lbl + "_al")
        else:
            a.cmpi(R_V0, 3)
            a.br_cc(CC_E, "jc_bail")
            a.cmpi(R_V0, 7)
            a.br_cc(CC_E, "jc_bail")
        a.addi(R_V1, 63, base_op)
        cst(a, "OP", R_V1)
        a.addi(R_V1, 63, 1)
        a.andi(R_V3, R_V0, 3)
        a.sll(R_V1, R_V1, R_V3)
        cst(a, "SZ", R_V1)
        a.cmpi(R_V0, 4)
        a.br_cc(CC_AE, lbl + "_toea")
        # <ea>,Dn
        cst(a, "SRC", C_X)
        cst(a, "DST", R_V2)                # mode 0 reg n == n
        cld(a, R_V1, "SZ")
        if line in (8, 12):
            _ea_check(a, C_X, EA_DATA)
        else:
            a.cmpi(R_V1, 1)
            a.br_cc(CC_E, lbl + "_bs")
            _ea_check(a, C_X, EA_ALL)
            a.br("jc_alu")
            a.label(lbl + "_bs")
            _ea_check(a, C_X, EA_DATA)
        a.br("jc_alu")
        a.label(lbl + "_toea")             # Dn,<ea>
        cst(a, "SRC", R_V2)
        cst(a, "DST", C_X)
        if line == 11:                     # EOR Dn,<ea> (Dn allowed); CMPM bails
            a.addi(R_V1, 63, OP_EOR)
            cst(a, "OP", R_V1)
            _ea_check(a, C_X, EA_DALT)
        else:
            _ea_check(a, C_X, EA_MALT)
        a.br("jc_alu")
        if line in (9, 11, 13):
            aop = {9: AOP_SUBA, 11: AOP_CMPA, 13: AOP_ADDA}[line]
            for suffix, sz in (("_aw", 2), ("_al", 4)):
                a.label(lbl + suffix)
                a.addi(R_V1, 63, sz)
                cst(a, "SZ", R_V1)
                a.addi(R_V2, R_V2, 8)
                cst(a, "AN", R_V2)
                cst(a, "SRC", C_X)
                _ea_check(a, C_X, EA_ALL)
                a.addi(R_V0, 63, aop)
                cst(a, "OP", R_V0)
                a.br("jc_aop")


    for lbl, op in (("jc_mulu", OP_MULU), ("jc_muls", OP_MULS)):
        a.label(lbl)                       # MULx.W <ea>,Dn (V2 = n, C_X = EA)
        cst(a, "DST", R_V2)
        cst(a, "SRC", C_X)
        _ea_check(a, C_X, EA_DATA)
        _set_alu(a, op, 2, None, None)
        a.br("jc_alu")

    a.label("jc_cmpm")                     # V1 = size code
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, R_V1)
    cst(a, "SZ", R_V0)
    a.andi(R_V0, C_OP, 7)
    a.ori(R_V0, R_V0, 0x18)
    cst(a, "SRC", R_V0)
    _field(a, R_V0, C_OP, 9, 7)
    a.ori(R_V0, R_V0, 0x18)
    cst(a, "DST", R_V0)
    a.addi(R_V0, 63, OP_CMP)
    cst(a, "OP", R_V0)
    a.br("jc_alu")

    # EXG: 1100 xxx 1 ooooo yyy (Dx,Dy / Ax,Ay / Dx,Ay)
    for lbl, ox, oy in (("jc_exg_dd", 0, 0), ("jc_exg_aa", 8, 8), ("jc_exg_da", 0, 8)):
        a.label(lbl)
        _field(a, R_A0, C_OP, 9, 7)
        if ox:
            a.addi(R_A0, R_A0, ox)
        a.call("jc_use")
        a.mov(C_X, R_V0)
        a.andi(R_A0, C_OP, 7)
        if oy:
            a.addi(R_A0, R_A0, oy)
        a.call("jc_use")
        a.br("jc_exg_emit")
    a.label("jc_exg_emit")
    a.mov(C_Y, R_V0)
    T(a, "exg", Rg(C_X), Rg(C_Y))
    a.br("jc_next")

    # ------------------------------------------------------------------ line F (68040 inline HW FPU)
    # Transactional hardware FPU run helpers:
    #   jc_fp_begin(A0 = cw): opens a run at C_PC (FP_STUB = side exit before first FP op)
    #   jc_fp_commit(): patches FP_RM into fp_begin and emits fp_commit (no-op if FP_ACT == 0)
    a.label("jc_fp_begin")
    a.push_lr(R_LR)
    a.push(R_A0)                           # cw
    a.call("jc_stub")                      # side exit BEFORE first FP op of this run!
    cst(a, "FP_STUB", R_V0)
    cst(a, "FP_PATCH", C_JH)               # [FP_PATCH] = literal p.rm in fp_begin's molecule 0
    a.pop(R_V1)                            # cw
    cst(a, "FP_CW", R_V1)
    cld(a, R_V2, "FP_STUB")
    T(a, "fp_begin", 0, Rg(R_V1), Rg(R_V2))
    a.addi(R_V0, 63, 1)
    cst(a, "FP_ACT", R_V0)
    a.addi(R_V0, 63, 0)
    cst(a, "FP_RM", R_V0)
    cst(a, "FP_WM", R_V0)
    a.pop_lr_ret()

    a.label("jc_fp_commit")
    cld(a, R_V0, "FP_ACT")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jc_ret")
    a.push_lr(R_LR)
    cld(a, R_V0, "FP_PATCH")
    cld(a, R_V1, "FP_RM")
    a.st32_cms(R_V0, R_V1)                 # patch read_mask into fp_begin's movl R_V0, p.rm
    cld(a, R_V0, "FP_WM")
    cld(a, R_V1, "FP_LAST")
    cld(a, R_V2, "FP_IAR")
    cld(a, R_V3, "FP_STUB")
    T(a, "fp_commit", Rg(R_V0), Rg(R_V1), Rg(R_V2), Rg(R_V3))
    a.addi(R_V0, 63, 0)
    cst(a, "FP_ACT", R_V0)
    a.pop_lr_ret()

    # jh_f: reg-to-reg F*/FS*/FD* (FMOVE/FADD/FSUB/FMUL/FDIV/FSQRT/FCMP), FCMP.D #imm64, FBcc.W/L
    a.label("jh_f")
    a.andl(R_V0, C_OP, 0xFE00)
    a.cmpl(R_V0, 0xF200)
    a.br_cc(CC_NE, "jc_bail")
    _field(a, R_V0, C_OP, 6, 3)
    a.cmpi(R_V0, 2)
    a.br_cc(CC_AE, "jhf_fbcc")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jc_bail")

    # General F2xx: support 0xF200 (reg-to-reg) and 0xF23C (FCMP.D #imm64, FPn)
    a.cmpl(C_OP, 0xF200)
    a.br_cc(CC_E, "jhf_reg")
    a.cmpl(C_OP, 0xF23C)
    a.br_cc(CC_NE, "jc_bail")

    # FCMP.D #imm64, FPn: cmd & 0xFC7F == 0x5438
    a.call("jc_fetch16")
    a.mov(C_X, R_V0)
    a.andl(R_V1, C_X, 0xFC7F)
    a.cmpl(R_V1, 0x5438)
    a.br_cc(CC_NE, "jc_bail")
    a.call("jc_fetch32")                   # IEEE-754 big-endian high 32 bits
    cst(a, "SAVE1", R_V0)
    a.call("jc_fetch32")                   # low 32 bits
    cst(a, "SAVE0", R_V0)
    cld(a, R_V1, "SAVE1")
    a.andl(R_V2, R_V1, 0x7FF00000)
    a.cmpl(R_V2, 0x7FF00000)               # Inf / NaN -> interpreter
    a.br_cc(CC_E, "jc_bail")
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "jhf_cd_ok")
    a.andl(R_V2, R_V1, 0x000FFFFF)
    a.or_(R_V2, R_V2, R_V0)
    a.cmpi(R_V2, 0)                        # denormal -> vector 55 in interpreter
    a.br_cc(CC_NE, "jc_bail")
    a.label("jhf_cd_ok")
    _field(a, C_Y, C_X, 7, 7)              # dst FPn (0..7)
    cld(a, R_V0, "FP_ACT")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jhf_cd_act")
    a.movl(R_A0, 0x027F)
    a.call("jc_fp_begin")
    a.label("jhf_cd_act")
    # Mark dst in FP_RM if not already written in this run
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, C_Y)
    cld(a, R_V1, "FP_WM")
    a.and_(R_V1, R_V1, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jhf_cd_emit")
    cld(a, R_V1, "FP_RM")
    a.or_(R_V1, R_V1, R_V0)
    cst(a, "FP_RM", R_V1)
    a.label("jhf_cd_emit")
    cld(a, R_V0, "SAVE0")
    cld(a, R_V1, "SAVE1")
    T(a, "fp_w9", Rg(R_V0), Rg(R_V1))
    a.shli(R_V0, C_Y, 8)
    a.orl(R_V0, R_V0, (0x35C << 20) | (9 << 2))
    T(a, "fp_op", Rg(R_V0))
    a.addi(R_V0, 63, 16)                   # FP_LAST = 16 (FCMP)
    cst(a, "FP_LAST", R_V0)
    cst(a, "FP_IAR", C_PC)
    a.br("jc_next")

    # Reg-to-reg F200: cmd[15:13] == 0, src = cmd[12:10], dst = cmd[9:7], opm = cmd[6:0]
    a.label("jhf_reg")
    a.call("jc_fetch16")
    a.mov(C_X, R_V0)
    a.shri(R_V1, C_X, 13)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jc_bail")
    a.andi(R_V2, C_X, 0x7F)                # opmode
    a.movl(R_V3, 0x037F)                   # default cw = PC=3 (extended)
    a.mov(R_V4, R_V2)                      # base opmode
    a.testi(R_V2, 0x40)
    a.br_cc(CC_E, "jhf_base")
    a.movl(R_V3, 0x007F)                   # FS* (single)
    a.testi(R_V2, 4)
    a.br_cc(CC_E, "jhf_sd_b")
    a.movl(R_V3, 0x027F)                   # FD* (double)
    a.label("jhf_sd_b")
    a.andi(R_V4, R_V2, 0x3B)
    a.cmpi(R_V4, 1)
    a.br_cc(CC_NE, "jhf_base")
    a.addi(R_V4, 63, 4)                    # FSSQRT / FDSQRT
    a.label("jhf_base")
    cst(a, "SAVE0", R_V3)                  # cw
    # Decode base opmode R_V4 -> SAVE1 = encoded ALU1 word, SAVE2 = kind (0=mv, 1=bin, 2=sqrt, 3=cmp)
    _field(a, C_Y, C_X, 10, 7)             # src
    _field(a, C_Z, C_X, 7, 7)              # dst
    a.cmpi(R_V4, 0x00)                     # FMOVE/FSMOVE/FDMOVE -> fmul(dst, src, w8=1.0)
    a.br_cc(CC_NE, "jhf_n_mv")
    a.shli(R_V0, C_Z, 14)
    a.shli(R_V1, C_Y, 8)
    a.or_(R_V0, R_V0, R_V1)
    a.orl(R_V0, R_V0, (0x324 << 20) | (8 << 2))
    a.addi(R_V5, 63, 0)
    a.br("jhf_enc_ok")
    a.label("jhf_n_mv")
    for opm, enc, lbl in ((0x22, 0x344, "jhf_n_add"), (0x28, 0x34C, "jhf_n_sub"),
                          (0x23, 0x324, "jhf_n_mul"), (0x20, 0x32C, "jhf_n_div")):
        a.cmpi(R_V4, opm)
        a.br_cc(CC_NE, lbl)
        a.shli(R_V0, C_Z, 14)
        a.shli(R_V1, C_Z, 8)
        a.or_(R_V0, R_V0, R_V1)
        a.shli(R_V1, C_Y, 2)
        a.or_(R_V0, R_V0, R_V1)
        a.orl(R_V0, R_V0, enc << 20)
        a.addi(R_V5, 63, 1)
        a.br("jhf_enc_ok")
        a.label(lbl)
    a.cmpi(R_V4, 0x04)                     # FSQRT/FSSQRT/FDSQRT -> fsqrt(dst, src)
    a.br_cc(CC_NE, "jhf_n_sq")
    a.shli(R_V0, C_Z, 14)
    a.shli(R_V1, C_Y, 2)
    a.or_(R_V0, R_V0, R_V1)
    a.orl(R_V0, R_V0, 0x3EC << 20)
    a.addi(R_V5, 63, 2)
    a.br("jhf_enc_ok")
    a.label("jhf_n_sq")
    a.cmpi(R_V2, 0x38)                     # FCMP.X FPm, FPn (only opmode 0x38, no FS/FD)
    a.br_cc(CC_NE, "jc_bail")
    a.shli(R_V0, C_Z, 8)
    a.shli(R_V1, C_Y, 2)
    a.or_(R_V0, R_V0, R_V1)
    a.orl(R_V0, R_V0, 0x35C << 20)
    a.addi(R_V5, 63, 3)
    a.label("jhf_enc_ok")
    cst(a, "SAVE1", R_V0)                  # encoded FPU ALU1 word
    cst(a, "SAVE2", R_V5)                  # kind
    # Open FP run (or commit first if precision cw changed on a non-FCMP op!)
    cld(a, R_V0, "FP_ACT")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jhf_open")
    a.cmpi(R_V5, 3)
    a.br_cc(CC_E, "jhf_ready")
    cld(a, R_V0, "FP_CW")
    cld(a, R_V1, "SAVE0")
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_E, "jhf_ready")
    a.call("jc_fp_commit")
    a.label("jhf_open")
    cld(a, R_A0, "SAVE0")
    a.call("jc_fp_begin")
    a.label("jhf_ready")
    # Update FP_RM for src (and dst if kind in {1, 3}), then FP_WM & FP_LAST
    cld(a, R_V2, "FP_WM")
    cld(a, R_V3, "FP_RM")
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, C_Y)                 # bit(src)
    a.and_(R_V1, R_V2, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jhf_rm_d")
    a.or_(R_V3, R_V3, R_V0)
    a.label("jhf_rm_d")
    cld(a, R_V5, "SAVE2")
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, C_Z)                 # bit(dst)
    a.testi(R_V5, 1)                       # kind 1 (binop) or 3 (FCMP) reads dst too
    a.br_cc(CC_E, "jhf_rm_st")
    a.and_(R_V1, R_V2, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jhf_rm_st")
    a.or_(R_V3, R_V3, R_V0)
    a.label("jhf_rm_st")
    cst(a, "FP_RM", R_V3)
    a.cmpi(R_V5, 3)
    a.br_cc(CC_E, "jhf_last_cmp")
    a.or_(R_V2, R_V2, R_V0)
    cst(a, "FP_WM", R_V2)
    cst(a, "FP_LAST", C_Z)
    a.br("jhf_emit_op")
    a.label("jhf_last_cmp")
    a.addi(R_V0, 63, 16)
    cst(a, "FP_LAST", R_V0)
    a.label("jhf_emit_op")
    cst(a, "FP_IAR", C_PC)
    cld(a, R_V0, "SAVE1")
    T(a, "fp_op", Rg(R_V0))
    a.br("jc_next")

    # FBcc.W / FBcc.L (F280..F2FF)
    a.label("jhf_fbcc")
    a.andi(C_X, C_OP, 0x3F)                # predicate 0..31
    a.cmpi(C_X, 32)
    a.br_cc(CC_AE, "jc_bail")
    a.mov(C_Y, C_NPC)                      # displacement base = PC + 2
    a.testi(C_OP, 0x40)
    a.br_cc(CC_NE, "jhf_fb_l")
    a.call("jc_fetch16")
    a.sext16(R_V0, R_V0)
    a.br("jhf_fb_t")
    a.label("jhf_fb_l")
    a.call("jc_fetch32")
    a.label("jhf_fb_t")
    a.add(R_V0, R_V0, C_Y)
    a.testi(R_V0, 1)
    a.br_cc(CC_NE, "jc_bail")
    cst(a, "TGT", R_V0)
    a.call("jc_fp_commit")                 # commit any open FP run before testing FPSR
    a.call("jc_stub")                      # side exit at FBcc PC (for BSUN if pred >= 16 & NaN)
    T(a, "fp_cond", Rg(C_X), Rg(R_V0))
    a.addi(R_A1, 63, 4 * _br_word("tfp_br"))
    a.call("jc_taken")
    T(a, "tfp_br", Rg(R_V0))
    a.br("jb_cont")


def emit_jit(a: M68k040Asm) -> None:
    """Emit the whole JIT (templates, emitters, runtime, compiler) into the core."""
    emit_templates(a)
    emit_jit_runtime(a)
    emit_jit_shared(a)
    while len(a.code) % 64:
        a.nop()
    a.label("jm_mem_lo")
    emit_jit_mem(a)
    _emit_bitfields(a)
    a.label("jm_mem_hi")
    emit_jit_chain(a)
    emit_jit_vram_protect(a)
    emit_jit_calib(a)
    if JIT_TIME:
        emit_jit_stamps(a)
        emit_jit_bench(a)
    emit_jit_trace_line(a)
    emit_jit_compiler(a)
    # where the slot address stands in a `ch` stub, for the optimiser: molecule and second word
    global CH_SLOT_MOL, CH_SLOT_WORD
    w, = [p[1] for p in TEMPLATES["ch"].patches if p[0] == "l" and p[3] == 1]
    CH_SLOT_MOL, CH_SLOT_WORD = w // 2, int.from_bytes(TEMPLATES["ch"].code[4 * w + 4:4 * w + 8], "little")
    emit_jit_opt(a, sys.modules[__name__])
