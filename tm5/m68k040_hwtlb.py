"""TM5800 hardware TLB for the 68040 JIT ($M68K040_HWTLB=1, JIT builds only; off by default).

Step 3a: the IRAM vectors, the refill / write-protect / micro-TLB handlers, the flush and a self-test that the
68040 benchmark drives through a register in the Quadra I/O slice.  Translated code does not use the TLB yet.

The TLB caches the soft TLB (m68k040_stage2): a miss looks up the soft-TLB entry of the address and, if the
entry is valid for the current key (S bit and generation in R4_SKEY), installs host page | attributes:
read-write (0x5F) if the write tag is valid too, else read-only (0x1D).  Anything else (no soft entry, a
store to a read-only page, a vector we do not expect) diverts: the exception PC becomes the stub that the
fault map gives for the faulting molecule, with every register as it was before that molecule.

Hardware rules (docs/TM5800-REAL-SILICON-QUIRKS.md): accesses x=48 / d=56 with CMIT=1 (2.3); five IRAM
vectors, vec1 returns with s49=0 and BRU_IND_00, the others with BRU_IND_04 (3.1); handlers and flush loops
CMIT=0, no sr8 polling (3.2); IRAM patching in one 64-byte line, slot+1 before slot+0, vec1 last (3.3, 3.8);
local6[0x02] CPL=3/WP=1 so that W=0 holds (3.4); diverted EPC top byte 0xFF (3.5); flush stride 0x4000 with
bit 0 set (3.6); PTE attributes 0x5F / 0x1D (3.7); cause 14 (bus-master DMA) forwarded to stock CMS (3.8).

The handlers keep every register: R_TMP and R_TMP2 go to local5[0xC1], [0xC2] (the slots stock CMS uses
there), the others to CMS RAM.  Their CMS-RAM stores stay in the gated store buffer until a CMIT=1 molecule
completes, so when the retried access traps again (a store miss followed by a micro-TLB miss) the first
handler's stores are discarded (quirks 3.2): the counters and the fault ring miss that event.  The TLB and
micro-TLB writes (local6) are not undone."""

from __future__ import annotations

import os
import struct

from cms_mod_loader import CC_E, CC_NE
from rv32_stage2_cms import CC_GE
from m68k_stage2_bus import (R_A0, R_A1, R_A2, R_LR, R_STATE, R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_TMP, R_TMP2, R_V0, R_V1, R_V2,
                             R_V3, R_V4, R_V5)

HWTLB = os.environ.get("M68K040_HWTLB", "0") not in ("", "0")
# $M68K040_HWTLB_BISECT=A..F (hardware bisection builds): how far hwt_init goes, with progress markers drawn
# straight into the host framebuffer's left border (hwt_diag_draw).  A: nothing (hwt_init returns at once);
# B: up to WRCSR 460:59 = 0; C: + the IRAM vectors; D: + local6[0x02]; E: + the test pages and the flush
# (full init); F: full init and the self-test.  A to E skip the self-test (result word 0 = "SKIP").
BISECT = os.environ.get("M68K040_HWTLB_BISECT", "").strip().upper()
assert BISECT in ("", "A", "B", "C", "D", "E", "F"), BISECT
SKIP_WORD = 0x534B4950                  # "SKIP"

HWT_MAP = 0x00AF0000                    # fault map: (molecule address, stub address) pairs, open addressing
HWT_MAP_N = 4096
HWT_VARS = 0x00AF8000                   # counters, last fault, self-test results
HWT_END = 0x00AF9000
DIAG = 0x00AFF000                       # bisection builds: +0 passed steps, +4 local6[0x59], +8 / +12 local6[0x02]
                                        # before / after, +16 blits, +20 saved V5
# bisection markers (bit = step passed)
(MK_ENTRY, MK_MAP, MK_READ, MK_CSR59, MK_FAST, MK_DMA, MK_VEC1, MK_L602, MK_S49, MK_FILL, MK_FLUSH, MK_DONE,
 MK_TEST_IN, MK_TEST_OUT) = range(14)
N_MK = 14
# counters (HWT_VARS + ...)
V_MISS, V_REFILL, V_REFILL_RO, V_UTLB, V_PROT, V_SOFT, V_DIVERT, V_LOST, V_FWD, V_FLUSH, V_FAST = range(0, 44, 4)
V_LAST_VA, V_LAST_CAUSE, V_LAST_PC, V_L6_02, V_L6_59 = range(0x40, 0x54, 4)
V_VAS = 0x60                            # the last 8 faults: (VA, cause) pairs
V_VAS_I = 0xA0
V_RES = 0x100                           # self-test result words (read through the I/O register)
N_RES = 16
# the self-test's memory: host DRAM above everything the Quadra platform uses
HWT_TEST_PA = 0x03C00000
HWT_TEST_PAGES = 96
IO_HWT = 0x1C000                        # I/O slice offset: 0x50F1C000 write = run test n, read = result words

PTE_RW, PTE_RO = 0x5F, 0x1D
SAVE = (R_V0, R_V1, R_V2, R_V3, R_V4)  # at HWT_SAVE; R_TMP in local5[0xC1] (the IRAM slot), R_TMP2 in local5[0xC2]
HWT_SAVE = HWT_VARS + 0x300
S_MODE = 4 * len(SAVE)                  # HWT_SAVE + S_MODE: 0 = entered through vec1, 1 = through a fast vector
# IRAM slots (0x11000 + offset / 8)
SLOT_VEC1, SLOT_PROT, SLOT_RMISS, SLOT_WMISS, SLOT_UTLB, SLOT_DMA0, SLOT_DMA1 = (
    0x11002, 0x11010, 0x11012, 0x11014, 0x11016, 0x11018, 0x1101A)
STOCK_BR_11B0A0 = (0x80023614, 0x74800003)
IRAM_NOP_W0, IRAM_BR_W1 = 0x14800003, 0x74800003

# test VAs (all hit different sets: set = (va >> 12) & 63)
VA_A = 0x12345000                       # read-write, pattern page 0 (and VA_A + 0x1000: page 1, for crossings)
VA_R = 0x23457000                       # read-only (pattern page 2)
VA_U = 0x3456A000                       # no soft-TLB entry
VA_HIGH = (0xF9001000, 0xFFFFE000, 0x00003000, 0x80004000)
VA_C = 0x50100000                       # capacity: 80 pages
VA_S = 0x60200000                       # 5 pages in one set: VA_S + k * 0x40000
TESTS = ("INIT", "LOAD MISS", "LOAD HIT", "BYTE/WORD", "NO ENTRY", "FLUSH", "STORE MISS", "STORE HIT",
         "WRITE PROT", "HIGH VAS", "CAPACITY", "MISS COST", "UNALIGNED", "PAGE CROSS")


def emit_hwtlb(a, J) -> None:
    """Handlers, flush, init (hwt_init) and self-test (hwt_test).  `J`: the m68k040_stage2 module."""
    base = J.M040_CODE_BASE
    R4_SKEY, R4_RTAG, R4_RADD, R4_WTAG, R4_WADD = J.R4_SKEY, J.R4_RTAG, J.R4_RADD, J.R4_WTAG, J.R4_WADD

    def abs_of(label: str) -> int:
        return base + a._labels[label]

    def count(off: int, r: int = R_TMP2, r2: int = R_TMP) -> None:
        a.movl(r2, HWT_VARS + off)
        a.ld32_cms(r, r2)
        a.addi(r, r, 1)
        a.st32_cms(r2, r)

    def var_st(off: int, v: int, r2: int = R_TMP) -> None:
        a.movl(r2, HWT_VARS + off)
        a.st32_cms(r2, v)

    def var_ld(dst: int, off: int, r2: int = R_TMP) -> None:
        a.movl(r2, HWT_VARS + off)
        a.ld32_cms(dst, r2)

    def save(mode: int) -> None:
        a.st_local5(0xC2, R_TMP2)
        a.movl(R_TMP, HWT_SAVE)
        a.st32_cms(R_TMP, R_V0)
        for i, r in enumerate(SAVE[1:], 1):
            a.addi(R_TMP2, R_TMP, 4 * i)
            a.st32_cms(R_TMP2, r)
        a.addi(R_TMP2, R_TMP, S_MODE)
        if mode:
            a.addi(R_V0, 63, mode)
            a.st32_cms(R_TMP2, R_V0)
        else:
            a.st32_cms(R_TMP2, 63)

    def restore() -> None:
        a.movl(R_TMP, HWT_SAVE)
        for i, r in enumerate(SAVE):
            if i:
                a.addi(R_TMP2, R_TMP, 4 * i)
                a.ld32_cms(r, R_TMP2)
            else:
                a.ld32_cms(r, R_TMP)
        a.ld_local5(R_TMP2, 0xC2)
        a.ld_local5(R_TMP, 0xC1)
        a.nop()
        a.nop()

    def mode(dst: int) -> None:
        var_ld(dst, HWT_SAVE - HWT_VARS + S_MODE)

    prev = a.commit_default
    # hwt_lost: a fault without a stub.  Report and stop.
    a.label("hwt_lost")
    a.emit_com1_lit_str("Q:HWTLB LOST PC=")
    var_ld(R_A0, V_LAST_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" VA=")
    var_ld(R_A0, V_LAST_VA)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" CAUSE=")
    var_ld(R_A0, V_LAST_CAUSE)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.br("done_report")

    a.commit_default = False
    # ================================================================= handlers (CMIT=0)
    # vec1 (IRAM+0x010): {ST local5[0xC1], R_TMP} then here.  Cause in local6[0x22].
    a.label("hwt_vec1")
    save(0)
    a.rdcsr_flags(R_V3)
    a.ld_local6(R_V0, 0x22)
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "hwt_miss")
    a.cmpi(R_V0, 5)
    a.br_cc(CC_E, "hwt_miss")
    a.cmpi(R_V0, 6)
    a.br_cc(CC_E, "hwt_utlb")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "hwt_prot")
    # anything else (cause 14: bus-master DMA, ...) belongs to stock CMS, with every register as it came
    count(V_FWD)
    a.wrcsr_flags(R_V3)
    restore()
    a.code.extend(struct.pack("<II", *STOCK_BR_11B0A0))

    # fast vectors (CMIT=0 accesses; not expected): the same handling, BRU_IND_04 return
    for name, cause in (("hwt_v080", 0x80), ("hwt_v090", 3), ("hwt_v0a0", -1), ("hwt_v0b0", 6)):
        a.label(name)
        save(1)
        a.rdcsr_flags(R_V3)
        count(V_FAST)
        if cause == -1:                     # write miss or W=0 fault
            a.ld_local6(R_V0, 0x22)
            a.cmpi(R_V0, 4)
            a.br_cc(CC_E, "hwt_prot")
            a.addi(R_V0, 63, 5)
            a.br("hwt_miss")
            continue
        a.movl(R_V0, cause & 0xFF)
        a.br({0x80: "hwt_prot", 3: "hwt_miss", 6: "hwt_utlb"}[cause])

    def note(cause_reg: int) -> None:
        """counts, last VA / cause / PC, ring of the last 8 (VA, cause); V1 = VA.  Clobbers V2, V4, TMP2, TMP"""
        var_st(V_LAST_VA, R_V1)
        var_st(V_LAST_CAUSE, cause_reg)
        a.rdcsr_epc(R_V2)
        var_st(V_LAST_PC, R_V2)
        var_ld(R_V4, V_VAS_I)
        a.addi(R_TMP2, R_V4, 1)
        a.andi(R_TMP2, R_TMP2, 7)
        var_st(V_VAS_I, R_TMP2, R_V2)
        a.shli(R_V4, R_V4, 3)
        a.addl(R_V4, R_V4, HWT_VARS + V_VAS)
        a.st32_cms(R_V4, R_V1)
        a.addi(R_V4, R_V4, 4)
        a.st32_cms(R_V4, cause_reg)

    # read miss (3) / write miss (5): refill from the soft TLB.  V0 = cause, V3 = flags
    a.label("hwt_miss")
    mode(R_V4)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "hwtm_fast")
    a.wrs49(2)
    a.label("hwtm_fast")
    a.ld_local6(R_V1, 0x08)
    count(V_MISS)
    note(R_V0)
    a.shri(R_V2, R_V1, 10)
    a.andl(R_V2, R_V2, 0x3FFC)              # soft-TLB index * 4
    a.andl(R_TMP, R_V1, 0xFFFFF000)
    a.or_(R_TMP, R_TMP, R4_SKEY)            # the tag of a valid entry
    a.add(R_TMP2, R_V2, R4_RTAG)
    a.ld32_cms(R_V4, R_TMP2)
    a.cmp(R_V4, R_TMP)
    a.br_cc(CC_NE, "hwt_soft")
    a.add(R_TMP2, R_V2, R4_RADD)
    a.ld32_cms(R_V4, R_TMP2)
    a.add(R_V4, R_V4, R_V1)
    a.andl(R_V4, R_V4, 0xFFFFF000)          # host page
    a.add(R_TMP2, R_V2, R4_WTAG)
    a.ld32_cms(R_V2, R_TMP2)
    a.cmp(R_V2, R_TMP)
    a.br_cc(CC_E, "hwtm_rw")
    a.cmpi(R_V0, 5)                         # a store into a page without a write entry: the slow path decides
    a.br_cc(CC_E, "hwt_soft")
    a.ori(R_V4, R_V4, PTE_RO)
    a.st_local6(0x18, R_V4)
    count(V_REFILL_RO)
    a.br("hwt_ret")
    a.label("hwtm_rw")
    a.ori(R_V4, R_V4, PTE_RW)
    a.st_local6(0x18, R_V4)
    count(V_REFILL)
    a.br("hwt_ret")

    # micro-TLB miss on a store (6): stock 0x11ae70
    a.label("hwt_utlb")
    mode(R_V4)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "hwtu_fast")
    a.wrs49(2)
    a.label("hwtu_fast")
    a.ld_local6(R_V1, 0x08)
    count(V_UTLB)
    note(R_V0)
    a.translate_va_to_pa(R_V2, R_V1)
    a.st_local6(0x48, R_V2)
    a.st_local6(0x50, 63)
    a.st_local6(0x40, 63)
    a.br("hwt_ret")

    # W=0 fault (4) or the general MMU vector
    a.label("hwt_prot")
    mode(R_V4)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "hwtp_fast")
    a.wrs49(2)
    a.label("hwtp_fast")
    a.ld_local6(R_V1, 0x08)
    count(V_PROT)
    note(R_V0)
    a.br("hwt_divert")

    a.label("hwt_soft")
    count(V_SOFT)

    # divert: EPC = the stub of the faulting molecule
    a.label("hwt_divert")
    a.rdcsr_epc(R_V2)
    a.andl(R_V2, R_V2, 0x7FFFFF)
    a.shli(R_V2, R_V2, 3)                   # faulting molecule
    a.shri(R_V4, R_V2, 3)
    a.shri(R_TMP2, R_V2, 15)
    a.xor(R_V4, R_V4, R_TMP2)
    a.andl(R_V4, R_V4, HWT_MAP_N - 1)
    a.movl(R_V0, HWT_MAP_N)
    a.label("hwtd_lp")
    a.shli(R_TMP2, R_V4, 3)
    a.addl(R_TMP2, R_TMP2, HWT_MAP)
    a.ld32_cms(R_TMP, R_TMP2)
    a.cmp(R_TMP, R_V2)
    a.br_cc(CC_E, "hwtd_found")
    a.cmpi(R_TMP, 0)
    a.br_cc(CC_E, "hwtd_lost")
    a.addi(R_V0, R_V0, -1)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "hwtd_lost")
    a.addi(R_V4, R_V4, 1)
    a.andl(R_V4, R_V4, HWT_MAP_N - 1)
    a.br("hwtd_lp")
    a.label("hwtd_found")
    a.addi(R_TMP2, R_TMP2, 4)
    a.ld32_cms(R_V4, R_TMP2)
    count(V_DIVERT)
    a.br("hwtd_go")
    a.label("hwtd_lost")                    # no stub: hwt_lost reports it (normal code)
    count(V_LOST)
    var_st(V_LAST_PC, R_V2)
    a.movl(R_V4, abs_of("hwt_lost"))
    a.label("hwtd_go")
    a.shri(R_V4, R_V4, 3)
    a.andl(R_V4, R_V4, 0x7FFFFF)
    a.orl(R_V4, R_V4, 0xFF000000)
    a.wrcsr_epc(R_V4)

    # return: vec1 -> s49 = 0, BRU_IND_00; fast vectors -> BRU_IND_04
    a.label("hwt_ret")
    mode(R_V4)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "hwtr_fast")
    a.wrs49(0)
    a.wrcsr_flags(R_V3)
    restore()
    a.rfe0()
    a.label("hwtr_fast")
    a.wrcsr_flags(R_V3)
    restore()
    a.rfe()

    # hwt_flush (callable; clobbers V0..V2, R_TMP): stock 0x127d00..0x127dc8
    a.label("hwt_flush")
    a.addi(R_V0, 63, 3)
    a.movl(R_V2, 0x80001)
    a.label("hwtf_way")
    a.st_local6(0x20, R_V0)
    a.addi(R_V1, 63, 1)
    a.label("hwtf_set")
    a.st_local6(0x10, R_V1)
    a.st_local6(0x18, 63)
    a.addl(R_V1, R_V1, 0x4000)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "hwtf_set")
    a.addi(R_V0, R_V0, -1)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_GE, "hwtf_way")
    a.st_local6(0x50, 63)
    a.addi(R_V1, 63, 0)
    a.movl(R_V2, 0x20000)
    a.label("hwtf_utlb")
    a.st_local6(0x48, R_V1)
    a.st_local6(0x40, 63)
    a.addl(R_V1, R_V1, 0x1000)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_NE, "hwtf_utlb")
    a.commit_default = True
    a.nop()
    count(V_FLUSH, R_V0, R_TMP)
    a.ret()

    # ================================================================= normal code (CMIT=1)
    # hwt_map_add(V0 = molecule, V1 = stub) (clobbers V2..V4, R_TMP)
    a.label("hwt_map_add")
    a.shri(R_V2, R_V0, 3)
    a.shri(R_V3, R_V0, 15)
    a.xor(R_V2, R_V2, R_V3)
    a.andl(R_V2, R_V2, HWT_MAP_N - 1)
    a.label("hwtma_lp")
    a.shli(R_V3, R_V2, 3)
    a.addl(R_V3, R_V3, HWT_MAP)
    a.ld32_cms(R_V4, R_V3)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_E, "hwtma_put")
    a.cmp(R_V4, R_V0)
    a.br_cc(CC_E, "hwtma_put")
    a.addi(R_V2, R_V2, 1)
    a.andl(R_V2, R_V2, HWT_MAP_N - 1)
    a.br("hwtma_lp")
    a.label("hwtma_put")
    a.st32_cms(R_V3, R_V0)
    a.addi(R_V3, R_V3, 4)
    a.st32_cms(R_V3, R_V1)
    a.ret()

    sites = _emit_selftest(a, J, count, var_st, var_ld)

    # hwt_patch_slot(V0 = w0, V1 = w1, V3 = slot, R_TMP = local6[0x59] unlocked, V5 = locked): one 64-byte line
    while (a.here() & 63) or (a.here() & 0xFFF) < 0x100:
        a.nop()
    a.label("hwt_patch_slot")
    a.st_local6(0x59, R_TMP)
    a.wrcsr_iram_lo(R_V0)
    a.wrcsr_iram_hi(R_V1)
    a.nop()
    a.wrcsr_iram_commit(R_V3)
    a.st_local6(0x59, R_V5)
    a.fence()
    a.ret()
    assert a.here() - a._labels["hwt_patch_slot"] == 64, "hwt_patch_slot must fill exactly one 64-byte line"

    if BISECT:
        _emit_diag(a)

    def mark(k: int) -> None:
        if BISECT:
            _mark(a, k)

    def stop(step: str) -> bool:
        """bisection builds: end hwt_init before `step` (B..F)"""
        if BISECT and BISECT < step:
            mark(MK_DONE)
            a.pop_lr_ret()
            return True
        return False

    # hwt_init (from jit_init): fault map, IRAM vectors, local6[0x02], flush
    a.label("hwt_init")
    a.push_lr(R_LR)
    if BISECT:
        a.movl(R_V0, DIAG)
        for i in range(6):
            a.st32_cms(R_V0, 63)
            a.addi(R_V0, R_V0, 4)
    mark(MK_ENTRY)
    if stop("B"):
        a.commit_default = prev
        return
    a.movl(R_V0, HWT_MAP)
    a.movl(R_V1, HWT_END)
    a.label("hwti_clr")
    a.st32_cms(R_V0, 63)
    a.addi(R_V0, R_V0, 4)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "hwti_clr")
    for site, stub in sites:
        a.movl(R_V0, abs_of(site) - 8)
        a.movl(R_V1, abs_of(stub))
        a.call("hwt_map_add")
    mark(MK_MAP)
    a.ld_local6(R_V5, 0x59)
    a.ld_local6(R_V4, 0x02)
    var_st(V_L6_59, R_V5)
    var_st(V_L6_02, R_V4)
    if BISECT:
        a.movl(R_TMP, DIAG + 4)
        a.st32_cms(R_TMP, R_V5)
        a.movl(R_TMP, DIAG + 8)
        a.st32_cms(R_TMP, R_V4)
    mark(MK_READ)
    a.alu1(0x46803BFF)                      # WRCSR 460:59, r63 (stock 0x0b5b20)
    a.andl(R_TMP, R_V5, 0xFFFFFFBF)
    mark(MK_CSR59)                          # (keeps R_TMP and R_V5)
    if stop("C"):
        a.commit_default = prev
        return

    def patch(slot: int, w0: int, w1: int | None = None, *, br: str | None = None) -> None:
        if br is not None:
            a.movl(R_V0, 0x80000000 | ((abs_of(br) >> 3) & 0x7FFFFF))
            a.movl(R_V1, IRAM_BR_W1)
        else:
            a.movl(R_V0, w0)
            a.movl(R_V1, w1)
        a.movl(R_V3, slot)
        a.call("hwt_patch_slot")

    st_l5_c1 = 0x247340C1 | (R_TMP << 8)
    for slot, entry in ((SLOT_PROT, "hwt_v080"), (SLOT_RMISS, "hwt_v090"), (SLOT_WMISS, "hwt_v0a0"),
                        (SLOT_UTLB, "hwt_v0b0")):
        patch(slot + 1, 0, br=entry)
        patch(slot, IRAM_NOP_W0, st_l5_c1)
    mark(MK_FAST)
    for slot in (SLOT_DMA0, SLOT_DMA1):
        patch(slot, *STOCK_BR_11B0A0)
    for slot in (SLOT_DMA0, SLOT_DMA1):
        patch(slot + 1, IRAM_NOP_W0, 0x54800003)
    mark(MK_DMA)
    patch(SLOT_VEC1 + 1, 0, br="hwt_vec1")
    patch(SLOT_VEC1, IRAM_NOP_W0, st_l5_c1)
    mark(MK_VEC1)
    if stop("D"):
        a.commit_default = prev
        return
    a.ld_local6(R_V0, 0x02)
    a.ori(R_V0, R_V0, 0x09)
    a.andl(R_V0, R_V0, 0xFFFFFFFB)
    a.st_local6(0x02, R_V0)
    a.nop()
    a.nop()
    a.nop()
    if BISECT:
        a.ld_local6(R_V0, 0x02)
        a.movl(R_V1, DIAG + 12)
        a.st32_cms(R_V1, R_V0)
    mark(MK_L602)
    a.wrs49(0)
    a.fence()
    mark(MK_S49)
    if stop("E"):
        a.commit_default = prev
        return
    a.call("hwt_fill")
    mark(MK_FILL)
    a.call("hwt_flush")
    mark(MK_FLUSH)
    mark(MK_DONE)
    a.pop_lr_ret()
    a.commit_default = prev


# --- bisection builds: progress markers in the host framebuffer's left border -------------------------
DIAG_X, DIAG_Y, DIAG_BITS_Y = 8, 300, 322
C_GRAY, C_DARK, C_GREEN, C_WHITE, C_YELLOW, C_BLUE = 0x404040, 0x202020, 0x00D000, 0xFFFFFF, 0xFFFF00, 0x0040FF


def _mark(a, k: int) -> None:
    """step k passed: set its bit and redraw the markers (keeps R_TMP, R_V5 and the T registers)"""
    a.movl(R_V0, DIAG)
    a.ld32_cms(R_V1, R_V0)
    a.orl(R_V1, R_V1, 1 << k)
    a.st32_cms(R_V0, R_V1)
    a.call("hwt_diag_draw")


def _emit_diag(a) -> None:
    """hwt_rect, hwt_diag_draw (all markers), hwt_diag_hb (heartbeat), hwt_diag_blit (from the screen blit).
    CMIT=1 code; sr8-paced uncached stores like the platform's fb_store; nothing is drawn in emulator runs
    (QCFG_F_QEMU_EXIT: no linear framebuffer there)."""
    from quadra_stage2_common import QCFG_ADDR, QCFG_F_QEMU_EXIT, QCFG_OFF

    # hwt_rect(A0 = x, A1 = y, A2 = XRGB, V3 = width, V4 = height): clobbers V0..V4, A0, A1, R_TMP2
    a.label("hwt_rect")
    a.movl(R_V1, QCFG_ADDR + QCFG_OFF["flags"])
    a.ld32_phys(R_V0, R_V1)
    a.testi(R_V0, QCFG_F_QEMU_EXIT)
    a.br_cc(CC_NE, "hwtr_ret")
    a.movl(R_V1, QCFG_ADDR + QCFG_OFF["fb_phys"])
    a.ld32_phys(R_V0, R_V1)
    a.movl(R_V1, QCFG_ADDR + QCFG_OFF["fb_stride"])
    a.ld32_phys(R_V1, R_V1)
    a.shli(R_A0, R_A0, 2)
    a.add(R_V0, R_V0, R_A0)
    a.label("hwtr_y")
    a.cmpi(R_A1, 0)
    a.br_cc(CC_E, "hwtr_y0")
    a.add(R_V0, R_V0, R_V1)
    a.addi(R_A1, R_A1, -1)
    a.br("hwtr_y")
    a.label("hwtr_y0")
    a.mov(R_A0, R_V3)
    a.label("hwtr_row")
    a.mov(R_V2, R_V0)
    a.mov(R_V3, R_A0)
    a.label("hwtr_px")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "hwtr_px")
    a.st32_vga(R_V2, R_A2, vga_sel=25)
    a.addi(R_V2, R_V2, 4)
    a.addi(R_V3, R_V3, -1)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_NE, "hwtr_px")
    a.add(R_V0, R_V0, R_V1)
    a.addi(R_V4, R_V4, -1)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "hwtr_row")
    a.label("hwtr_ret")
    a.ret()

    def rect(x: int, y: int, w: int, h: int) -> None:
        a.movl(R_A0, x)
        a.movl(R_A1, y)
        a.movl(R_V3, w)
        a.movl(R_V4, h)
        a.call("hwt_rect")

    def color(reg: int, bit: int, on: int, off: int) -> None:
        skip = a.uid("hwtdc")
        a.movl(R_A2, off)
        a.testl(reg, 1 << bit)
        a.br_cc(CC_E, skip)
        a.movl(R_A2, on)
        a.label(skip)

    # hwt_diag_draw: step squares (green = passed), heartbeat, local6 bit rows.  Keeps R_TMP, R_V5, T regs.
    a.label("hwt_diag_draw")
    a.push_lr(R_LR)
    a.push(R_TMP)
    a.movl(R_V0, DIAG + 20)
    a.st32_cms(R_V0, R_V5)
    a.movl(R_V0, DIAG)
    a.ld32_cms(R_V5, R_V0)
    for k in range(N_MK):
        color(R_V5, k, C_GREEN, C_GRAY)
        rect(DIAG_X + 16 * k, DIAG_Y, 12, 12)
    for row, (off, mk) in enumerate(((4, MK_READ), (8, MK_READ), (12, MK_L602))):
        skip = a.uid("hwtdr")
        a.testl(R_V5, 1 << mk)
        a.br_cc(CC_E, skip)
        a.movl(R_V0, DIAG + off)
        a.ld32_cms(R_TMP, R_V0)
        for i in range(32):
            color(R_TMP, 31 - i, C_WHITE, C_DARK)
            rect(DIAG_X + 8 * i + 2 * (i // 8), DIAG_BITS_Y + 16 * row, 6, 12)
        a.label(skip)
    a.call("hwt_diag_hb")
    a.movl(R_V0, DIAG + 20)
    a.ld32_cms(R_V5, R_V0)
    a.pop(R_TMP)
    a.pop_lr_ret()

    # hwt_diag_hb: heartbeat square right of the steps, yellow / blue on alternate blits (none before the first)
    a.label("hwt_diag_hb")
    a.push_lr(R_LR)
    a.movl(R_V0, DIAG + 16)
    a.ld32_cms(R_V1, R_V0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "hwtdh_ret")
    color(R_V1, 0, C_YELLOW, C_BLUE)
    rect(DIAG_X + 16 * N_MK + 8, DIAG_Y, 12, 12)
    a.label("hwtdh_ret")
    a.pop_lr_ret()

    # hwt_diag_blit (after each screen blit; clobbers V0..V4, A0..A2, R_TMP2): count, heartbeat, and a
    # full redraw on the first blit (which clears the host framebuffer) and every 64th
    a.label("hwt_diag_blit")
    a.push_lr(R_LR)
    a.movl(R_V0, DIAG + 16)
    a.ld32_cms(R_V1, R_V0)
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_V0, R_V1)
    a.andi(R_V1, R_V1, 63)
    a.cmpi(R_V1, 1)
    a.br_cc(CC_NE, "hwtdb_hb")
    a.call("hwt_diag_draw")
    a.br("hwtdb_ret")
    a.label("hwtdb_hb")
    a.call("hwt_diag_hb")
    a.label("hwtdb_ret")
    a.pop_lr_ret()


def _host(page: int, off: int = 0) -> int:
    return HWT_TEST_PA + page * 0x1000 + off


# (va page, host page, read-write)
_MAP = ([(VA_A, 0, True), (VA_A + 0x1000, 5, True), (VA_R, 2, False)]
        + [(va, 6 + i, True) for i, va in enumerate(VA_HIGH)]
        + [(VA_S + k * 0x40000, 90 + k, True) for k in range(5)])
N_CAP = 80                              # VA_C + i * 0x1000 -> host page 10 + i


def _emit_selftest(a, J, count, var_st, var_ld) -> list[tuple[str, str]]:
    """hwt_test(A1 = test number): result words at HWT_VARS + V_RES (the 68040 benchmark judges them).
    Keeps every register but V0..V5, R_TMP, R_TMP2 and R_A0..R_A2."""
    R4_SKEY, R4_RTAG, R4_RADD, R4_WTAG, R4_WADD = J.R4_SKEY, J.R4_RTAG, J.R4_RADD, J.R4_WTAG, J.R4_WADD
    sites: list[tuple[str, str]] = []
    SNAP = HWT_VARS + 0x200

    def res(i: int, r: int) -> None:
        a.movl(R_TMP, HWT_VARS + V_RES + 4 * i)
        a.st32_cms(R_TMP, r)

    def acc(kind: str, r: int, addr: int) -> None:
        """one access through the TLB; a divert sets bit 0 of V5"""
        stub, cont = a.uid("hwts"), a.uid("hwtc")
        {"l8": a.ld8_guest_va, "l16": a.ld16_guest_va, "l32": a.ld32_guest_va}[kind](r, addr) \
            if kind[0] == "l" else {"s8": a.st8_guest_va, "s16": a.st16_guest_va, "s32": a.st32_guest_va}[kind](addr, r)
        site = a.uid("hwtx")
        a.label(site)
        sites.append((site, stub))
        if kind == "l8":
            a.andl(r, r, 0xFF)
        elif kind == "l16":
            a.andl(r, r, 0xFFFF)
        a.br(cont)
        a.label(stub)
        a.ori(R_V5, R_V5, 1)
        a.label(cont)

    def expect(dst: int, hosts: list[int]) -> None:
        """dst = little-endian bytes at the host addresses"""
        a.addi(dst, 63, 0)
        for i, h in enumerate(hosts):
            a.movl(R_TMP, h)
            a.ld8_phys(R_TMP2, R_TMP)
            if i:
                a.shli(R_TMP2, R_TMP2, 8 * i)
            a.or_(dst, dst, R_TMP2)

    def tsc(r: int) -> None:
        a.rdcsr1_tsc_lo(r)

    def snap() -> None:
        for i in range(11):
            var_ld(R_V0, 4 * i)
            a.movl(R_TMP, SNAP + 4 * i)
            a.st32_cms(R_TMP, R_V0)

    def delta(dst: int, i: int) -> None:
        var_ld(dst, 4 * i)
        a.movl(R_TMP, SNAP + 4 * i)
        a.ld32_cms(R_TMP2, R_TMP)
        a.sub(dst, dst, R_TMP2)

    # --- hwt_fill: the test pages (from hwt_init) ---
    a.label("hwt_fill")
    a.movl(R_V0, HWT_TEST_PA)
    a.movl(R_V1, HWT_TEST_PA + HWT_TEST_PAGES * 0x1000)
    a.label("hwtfl_lp")
    a.shli(R_V2, R_V0, 11)
    a.xor(R_V2, R_V2, R_V0)
    a.shri(R_V3, R_V0, 7)
    a.xor(R_V2, R_V2, R_V3)
    a.st32_guest(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "hwtfl_lp")
    a.ret()

    # --- soft-TLB entries of the tests (current key) / their removal ---
    def soft(va_reg: int, host_reg: int, rw: bool, *, clear: bool = False) -> None:
        a.shri(R_V2, va_reg, 10)
        a.andl(R_V2, R_V2, 0x3FFC)
        if clear:
            a.movl(R_V3, 0xFFFFFFFF)
            for t in (R4_RTAG, R4_WTAG):
                a.add(R_TMP, R_V2, t)
                a.st32_cms(R_TMP, R_V3)
            return
        a.or_(R_V3, va_reg, R4_SKEY)
        a.sub(R_V4, host_reg, va_reg)
        pairs = ((R4_RTAG, R4_RADD), (R4_WTAG, R4_WADD)) if rw else ((R4_RTAG, R4_RADD),)
        for t, ad in pairs:
            a.add(R_TMP, R_V2, t)
            a.st32_cms(R_TMP, R_V3)
            a.add(R_TMP, R_V2, ad)
            a.st32_cms(R_TMP, R_V4)
        if not rw:
            a.movl(R_V3, 0xFFFFFFFF)
            a.add(R_TMP, R_V2, R4_WTAG)
            a.st32_cms(R_TMP, R_V3)

    for name, clear in (("hwt_soft_set", False), ("hwt_soft_clr", True)):
        a.label(name)
        for va, page, rw in _MAP:
            a.movl(R_V0, va)
            a.movl(R_V1, _host(page))
            soft(R_V0, R_V1, rw, clear=clear)
        lp = a.uid("hwtcap")
        a.movl(R_V0, VA_C)
        a.movl(R_V1, _host(10))
        a.movl(R_V5, VA_C + N_CAP * 0x1000)
        a.label(lp)
        soft(R_V0, R_V1, True, clear=clear)
        a.addl(R_V0, R_V0, 0x1000)
        a.addl(R_V1, R_V1, 0x1000)
        a.cmp(R_V0, R_V5)
        a.br_cc(CC_NE, lp)
        a.ret()

    # --- hwt_test(A1 = n) ---
    a.label("hwt_test")
    a.push_lr(R_LR)
    for r in (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5):
        a.push(r)
    a.mov(R_T0, R_A1)
    if BISECT:
        _mark(a, MK_TEST_IN)
    a.addi(R_V0, 63, 0)
    for i in range(N_RES):
        res(i, R_V0)
    if BISECT and BISECT < "F":             # (bisection builds A..E: the TLB is not set up for the tests)
        a.movl(R_V0, SKIP_WORD)
        res(0, R_V0)
        _mark(a, MK_TEST_OUT)
        a.br("hwtt_out")
    a.call("hwt_soft_set")
    snap()
    a.addi(R_V5, 63, 0)
    for n in range(len(TESTS)):
        a.cmpi(R_T0, n)
        a.br_cc(CC_E, f"hwt_t{n}")
    a.movl(R_V0, 0xFF)
    res(0, R_V0)
    a.br("hwt_tend")

    def flush_snap() -> None:
        a.call("hwt_flush")
        snap()

    # 0 INIT: local6[0x59], local6[0x02] at init, local6[0x02] now
    a.label("hwt_t0")
    var_ld(R_V0, V_L6_59)
    res(1, R_V0)
    var_ld(R_V0, V_L6_02)
    res(2, R_V0)
    a.ld_local6(R_V0, 0x02)
    res(3, R_V0)
    a.br("hwt_tend")

    # 1 LOAD MISS
    a.label("hwt_t1")
    flush_snap()
    a.movl(R_V1, VA_A + 0x10)
    acc("l32", R_T1, R_V1)
    expect(R_T2, [_host(0, 0x10 + i) for i in range(4)])
    res(1, R_T2)
    res(2, R_T1)
    a.br("hwt_tend")

    # 2 LOAD HIT: 256 loads of a page in the TLB
    a.label("hwt_t2")
    a.movl(R_V1, VA_A + 0x10)
    acc("l32", R_T1, R_V1)
    snap()
    a.movl(R_T3, 256)
    tsc(R_T4)
    lp = a.uid("hwtl")
    a.label(lp)
    acc("l32", R_T1, R_V1)
    a.addi(R_T3, R_T3, -1)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, lp)
    tsc(R_T5)
    a.sub(R_T5, R_T5, R_T4)
    res(12, R_T5)
    expect(R_T2, [_host(0, 0x10 + i) for i in range(4)])
    res(1, R_T2)
    res(2, R_T1)
    a.br("hwt_tend")

    # 3 BYTE/WORD
    a.label("hwt_t3")
    flush_snap()
    a.movl(R_V1, VA_A + 0x12)
    acc("l8", R_T1, R_V1)
    expect(R_T2, [_host(0, 0x12)])
    res(1, R_T2)
    res(2, R_T1)
    a.movl(R_V1, VA_A + 0x12)
    acc("l16", R_T1, R_V1)
    expect(R_T2, [_host(0, 0x12), _host(0, 0x13)])
    a.shli(R_T2, R_T2, 16)
    a.or_(R_T2, R_T2, R_T1)
    res(3, R_T2)
    a.br("hwt_tend")

    # 4 NO ENTRY: diverts, every register kept
    a.label("hwt_t4")
    flush_snap()
    pats = [(R_T5, 0x11111111), (R_T2, 0x22222222), (R_T3, 0x33333333), (R_T4, 0x44444444), (R_A0, 0x55555555),
            (R_V2, 0x66666666), (R_V3, 0x77777777), (R_V4, 0x88888888), (R_TMP2, 0x99999999), (R_TMP, 0xAAAAAAAA)]
    for r, v in pats:
        a.movl(r, v)
    a.movl(R_V0, 0x5555AAAA)
    a.movl(R_V1, VA_U + 0x40)
    acc("l32", R_V0, R_V1)
    a.mov(R_T1, R_V0)
    a.addi(R_A2, 63, 0)
    for r, v in pats:
        if r != R_T1:
            a.movl(R_V0, v)
            a.xor(R_V0, R_V0, r)
            a.or_(R_A2, R_A2, R_V0)
    res(1, R_T1)
    res(2, R_A2)
    a.movl(R_V0, VA_U + 0x40)
    a.xor(R_V0, R_V0, R_V1)
    res(3, R_V0)
    a.br("hwt_tend")

    # 5 FLUSH: miss, flush (timed), miss again
    a.label("hwt_t5")
    flush_snap()
    a.movl(R_V1, VA_A + 0x10)
    acc("l32", R_T1, R_V1)
    tsc(R_T4)
    a.call("hwt_flush")
    tsc(R_T5)
    a.sub(R_T5, R_T5, R_T4)
    res(12, R_T5)
    a.movl(R_V1, VA_A + 0x10)
    acc("l32", R_T1, R_V1)
    a.br("hwt_tend")

    # 6 STORE MISS
    a.label("hwt_t6")
    flush_snap()
    a.movl(R_V1, VA_A + 0x20)
    a.movl(R_T1, 0xCAFEF00D)
    acc("s32", R_T1, R_V1)
    res(1, R_T1)
    expect(R_T2, [_host(0, 0x20 + i) for i in range(4)])
    res(2, R_T2)
    a.br("hwt_tend")

    # 7 STORE HIT: 256 stores
    a.label("hwt_t7")
    a.movl(R_V1, VA_A + 0x24)
    a.movl(R_T1, 0x0BADBEEF)
    acc("s32", R_T1, R_V1)
    snap()
    a.movl(R_T3, 256)
    tsc(R_T4)
    lp = a.uid("hwtl")
    a.label(lp)
    a.add(R_T1, R_T1, R_T3)
    acc("s32", R_T1, R_V1)
    a.addi(R_T3, R_T3, -1)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, lp)
    tsc(R_T5)
    a.sub(R_T5, R_T5, R_T4)
    res(12, R_T5)
    res(1, R_T1)
    expect(R_T2, [_host(0, 0x24 + i) for i in range(4)])
    res(2, R_T2)
    a.br("hwt_tend")

    # 8 WRITE PROT: a read-only page; the store diverts and memory stays
    a.label("hwt_t8")
    flush_snap()
    a.movl(R_V1, VA_R + 0x8)
    acc("l32", R_T1, R_V1)
    expect(R_T2, [_host(2, 0x8 + i) for i in range(4)])
    res(1, R_T2)
    a.movl(R_T1, 0x12345678)
    acc("s32", R_T1, R_V1)
    expect(R_T2, [_host(2, 0x8 + i) for i in range(4)])
    res(2, R_T2)
    a.br("hwt_tend")

    # 9 HIGH VAS
    a.label("hwt_t9")
    flush_snap()
    a.addi(R_T3, 63, 0)
    for k, va in enumerate(VA_HIGH):
        a.movl(R_V1, va + 0x40)
        acc("l32", R_T1, R_V1)
        expect(R_T2, [_host(6 + k, 0x40 + i) for i in range(4)])
        ok = a.uid("hwtk")
        a.cmp(R_T1, R_T2)
        a.br_cc(CC_NE, ok)
        a.ori(R_T3, R_T3, 1 << k)
        a.label(ok)
    res(1, R_T3)
    a.br("hwt_tend")

    def sweep(va0: int, n: int, step: int) -> None:
        lp = a.uid("hwtw")
        a.movl(R_V1, va0)
        a.movl(R_T3, n)
        a.label(lp)
        acc("l32", R_T1, R_V1)
        a.addl(R_V1, R_V1, step)
        a.addi(R_T3, R_T3, -1)
        a.cmpi(R_T3, 0)
        a.br_cc(CC_NE, lp)

    # 10 CAPACITY: 80 pages twice; 5 pages of one set twice
    a.label("hwt_t10")
    flush_snap()
    for i, (va0, n, step) in enumerate(((VA_C, N_CAP, 0x1000), (VA_C, N_CAP, 0x1000), (VA_S, 5, 0x40000),
                                         (VA_S, 5, 0x40000))):
        var_ld(R_T4, V_MISS)
        sweep(va0, n, step)
        var_ld(R_T5, V_MISS)
        a.sub(R_T5, R_T5, R_T4)
        if i:
            res(i, R_T5)
    a.br("hwt_tend")

    # 11 MISS COST: 64 misses, then 64 hits (TSC)
    a.label("hwt_t11")
    flush_snap()
    for i in range(2):
        tsc(R_T4)
        sweep(VA_C, 64, 0x1000)
        tsc(R_T5)
        a.sub(R_T5, R_T5, R_T4)
        res(1 + i, R_T5)
    a.br("hwt_tend")

    # 12 UNALIGNED: long at +2, word at +5
    a.label("hwt_t12")
    flush_snap()
    a.movl(R_V1, VA_A + 0x30)
    acc("l32", R_T1, R_V1)
    a.movl(R_V1, VA_A + 0x32)
    acc("l32", R_T1, R_V1)
    expect(R_T2, [_host(0, 0x32 + i) for i in range(4)])
    res(1, R_T2)
    res(2, R_T1)
    a.movl(R_V1, VA_A + 0x35)
    acc("l16", R_T1, R_V1)
    expect(R_T2, [_host(0, 0x35), _host(0, 0x36)])
    a.shli(R_T2, R_T2, 16)
    a.or_(R_T2, R_T2, R_T1)
    res(3, R_T2)
    a.br("hwt_tend")

    # 13 PAGE CROSS: a long over the end of VA_A's page (the next page is elsewhere in host memory)
    a.label("hwt_t13")
    flush_snap()
    a.movl(R_V1, VA_A + 0xFFE)
    acc("l32", R_T1, R_V1)
    expect(R_T2, [_host(0, 0xFFE), _host(0, 0xFFF), _host(5, 0), _host(5, 1)])
    res(1, R_T2)
    res(2, R_T1)
    a.br("hwt_tend")

    a.label("hwt_tend")
    for i, c in enumerate((V_MISS, V_REFILL, V_REFILL_RO, V_UTLB, V_PROT, V_SOFT, V_DIVERT, V_FAST)):
        delta(R_V0, c // 4)
        res(4 + i, R_V0)
    res(13, R_V5)
    var_ld(R_V0, V_LAST_VA)
    res(14, R_V0)
    var_ld(R_V0, V_LAST_CAUSE)
    res(15, R_V0)
    a.call("hwt_soft_clr")
    a.call("hwt_flush")
    if BISECT:
        _mark(a, MK_TEST_OUT)
    a.label("hwtt_out")
    for r in (R_T5, R_T4, R_T3, R_T2, R_T1, R_T0):
        a.pop(r)
    a.pop_lr_ret()
    return sites


__all__ = ["HWTLB", "BISECT", "emit_hwtlb", "HWT_VARS", "V_RES", "N_RES", "IO_HWT", "TESTS", "SKIP_WORD"]
