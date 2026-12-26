"""TM5800 hardware TLB for the 68040 JIT (every JIT build).

The IRAM vectors, the refill / write-protect / micro-TLB handlers, the flush, hwt_sync and hwt_init (before
jit_init).  Translated code's loads and stores (m68k040_jit: jm_rd1/2/4, jm_pop4, jm_wr1/2/4, jm_push4) go
through the TLB.  hwt_sync flushes the TLB whenever the soft TLB loses entries (tlb_flush_all, tlb_flush_page,
jit_wflush, jit_vd_protect) or the key changes (set_sr, skey_sync: S bit; a new generation), so a hit is
always one the soft TLB would give.

The TLB caches the soft TLB (m68k040_stage2): a miss looks up the soft-TLB entry of the address and, if the
entry is valid for the current key (S bit and generation in R4_SKEY), installs host page | attributes:
read-write (0x5F) if the write tag is valid too, else read-only (0x1D) for a load.  A write tag with
JIT_WTAG_CODE (a page holding translations) never matches, so stores into code pages always reach the slow
path and its SMC check; so do stores into VRAM pages after a blit dropped their write entries (8 bpp dirty
tracking).  Anything else (no soft entry, a store without a write entry, a page-crossing access, a vector
we do not expect) diverts: the exception PC becomes the stub that the fault map gives for the faulting
molecule, with every register as it was before that molecule.  A stub learns nothing else: no handler data
reach normal code through CMS RAM (quirk 3.5).  A store that finds the page read-only although the soft TLB
has a write entry now (a load installed it first) flushes the TLB and diverts, so the next one refills
read-write.  Fault sites: `a.hwt_sites`, (label of the faulting molecule, label of its stub, store?) that
the code emitted before emit_hwtlb registers; hwt_init enters them into the fault map (stub | 1: a store).

Hardware rules (docs/TM5800-REAL-SILICON-QUIRKS.md): accesses x=48 / d=56 with CMIT=1 (2.3); five IRAM
vectors, vec1 returns with s49=0 and BRU_IND_00, the others with BRU_IND_04 (3.1); handlers and flush loops
CMIT=0, no sr8 polling (3.2); IRAM patching in one 64-byte line that the L2 has written back to DRAM before,
slot+1 before slot+0, vec1 last (3.3, 3.8);
local6[0x02] CPL=3/WP=1 so that W=0 holds (3.4); traps arrive through vec1 with exception PC 0x7F......,
a divert keeps that top byte (3.5); flush stride 0x4000 with bit 0 set (3.6); PTE attributes 0x5F / 0x1D
(3.7); causes 14 and 16 (bus-master DMA) and 8 forwarded to stock CMS (3.8).  The fast vectors were not seen on the VAIO
(3a-G); they are patched (an unpatched one hangs, 3.1) and handled the same way, returning with BRU_IND_04.

The handlers keep every register: R_TMP and R_TMP2 go to local5[0xC1], [0xC2] (the slots stock CMS uses
there) as the first thing in the handler.  The IRAM slot itself only does stock's dummy load: a DMA trap that
interrupts the entry can lose the slot's LSU atom, so a save there could be lost.  V0..V4 go to a save area in CMS RAM that the same entry reads back (3a-G: right on every entry).  When
the retried access traps again, the first entry's CMS-RAM stores are discarded (3.2); the second entry saves
the same register values again."""

from __future__ import annotations

import struct

from cms_mod_loader import CC_E, CC_NE
from rv32_stage2_cms import CC_GE
from m68k_stage2_bus import CFG_FLAG_QUIET_COM1, OFF_CFG_FLAGS, R_A0, R_LR, R_TMP, R_TMP2, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5
from quadra_stage2_crash import emit_trap_fatal
from tm5_jit_common import (
    IRAM_BR_W1,
    IRAM_DUMMY_W1,
    IRAM_NOP_W0,
    IRAM_SLOT_DMA0 as SLOT_DMA0,
    IRAM_SLOT_DMA1 as SLOT_DMA1,
    IRAM_SLOT_PROT as SLOT_PROT,
    IRAM_SLOT_RMISS as SLOT_RMISS,
    IRAM_SLOT_UTLB as SLOT_UTLB,
    IRAM_SLOT_VEC1 as SLOT_VEC1,
    IRAM_SLOT_WMISS as SLOT_WMISS,
    PTE_RO,
    PTE_RW,
    STOCK_BR_11B0A0,
    emit_hwtlb_flush,
)

HWT_MAP = 0x00C00000                    # fault map: (molecule address, stub address) pairs, open addressing
HWT_MAP_N = 65536
HWT_MAP_MAX = 48000                     # entries (OFF4_HWT_N) at which jit_compile flushes the code cache
HWT_SAVE = 0x00AF8000                   # handler save area: V0..V4, entry mode
HWT_END = 0x00AF8040
# Read once before the first IRAM patch, to push our own code out of the L2 into DRAM (hwt_init): CMS RAM, only read.
L2_SWEEP = (0x00600000, 0x00E00000)
L2_LINE = 64

SAVE = (R_V0, R_V1, R_V2, R_V3, R_V4)  # at HWT_SAVE; R_TMP in local5[0xC1], R_TMP2 in local5[0xC2]
S_MODE = 4 * len(SAVE)                  # HWT_SAVE + S_MODE: 0 = entered through vec1, 1 = through a fast vector


def emit_hwtlb(a, J) -> None:
    """Handlers, flush and init (hwt_init).  `J`: the m68k040_stage2 module."""
    base = J.M040_CODE_BASE
    R4_SKEY, R4_RTAG, R4_RADD, R4_WTAG = J.R4_SKEY, J.R4_RTAG, J.R4_RADD, J.R4_WTAG
    sites: list[tuple[str, str, bool]] = list(getattr(a, "hwt_sites", ()))

    def abs_of(label: str) -> int:
        return base + a._labels[label]

    def save(mode: int) -> None:
        a.st_local5(0xC1, R_TMP)            # (never in the IRAM slot: IRAM_DUMMY_W1)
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

    def restore_tmp() -> None:
        a.ld_local5(R_TMP2, 0xC2)
        a.ld_local5(R_TMP, 0xC1)
        a.nop()
        a.nop()

    def restore() -> None:
        a.movl(R_TMP, HWT_SAVE)
        for i, r in enumerate(SAVE):
            if i:
                a.addi(R_TMP2, R_TMP, 4 * i)
                a.ld32_cms(r, R_TMP2)
            else:
                a.ld32_cms(r, R_TMP)
        restore_tmp()

    def mode(dst: int) -> None:
        a.movl(dst, HWT_SAVE + S_MODE)
        a.ld32_cms(dst, dst)

    def flush(utlb: bool = True) -> None:
        """invalidate every TLB entry, with `utlb` every micro-TLB entry too (stock 0x127d00..0x127dc8;
        clobbers V0..V2, TMP)"""
        emit_hwtlb_flush(a, R_V0, R_V1, R_V2, r_idx1=R_TMP, label_prefix=a.uid("hwtf"), utlb=utlb)

    prev = a.commit_default
    # hwt_lost (normal code): a fault without a stub.  V0 = raw exception PC, V1 = VA, V2 = local6[0x22].
    a.label("hwt_lost")
    a.push(R_V2)
    a.push(R_V1)
    a.push(R_V0)
    a.emit_com1_lit_str("Q:HWTLB LOST EPC=")
    a.pop(R_A0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" VA=")
    a.pop(R_A0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" CAUSE=")
    a.pop(R_A0)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.br("done_report")
    a.label("hwt_report")                   # (its address: `hw_trap_report` is emitted after the core)
    a.br("hw_trap_report")

    a.commit_default = False
    # ================================================================= handlers (CMIT=0)
    # vec1 (IRAM+0x010): a dummy load, then here with every register as it was.  Cause in local6[0x22].
    a.label("hwt_vec1")
    save(0)
    a.rdcsr_flags(R_V3)
    a.ld_local6(R_V0, 0x22)
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "hwt_miss")
    a.cmpi(R_V0, 5)
    a.br_cc(CC_E, "hwt_miss")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "hwt_prot")
    a.cmpi(R_V0, 6)
    a.br_cc(CC_E, "hwt_utlb")
    for cause in (14, 16, 8):               # bus-master DMA (and 8): stock CMS
        a.cmpi(R_V0, cause)
        a.br_cc(CC_E, "hwt_fwd")
    a.br("hwt_other")                       # another cause (2: page crossing): ours if the molecule has a stub

    # with every register as it came
    a.label("hwt_fwd")
    a.wrcsr_flags(R_V3)
    restore()
    a.code.extend(struct.pack("<II", *STOCK_BR_11B0A0))

    # fast vectors: the same handling, BRU_IND_04 return
    for name in ("hwt_v080", "hwt_v090", "hwt_v0a0", "hwt_v0b0"):
        a.label(name)
        save(1)
        a.rdcsr_flags(R_V3)
        if name == "hwt_v0a0":              # write miss or W=0 fault
            a.ld_local6(R_V0, 0x22)
            a.cmpi(R_V0, 4)
            a.br_cc(CC_E, "hwt_prot")
            a.addi(R_V0, 63, 5)
            a.br("hwt_miss")
        elif name == "hwt_v080":            # general fault (a page-crossing access, ...)
            a.br("hwt_divert")
        elif name == "hwt_v090":
            a.addi(R_V0, 63, 3)
            a.br("hwt_miss")
        else:
            a.br("hwt_utlb")

    def vec1_s49() -> None:
        """vec1 entries run with s49 = 2 (stock 0x11b0b0)"""
        skip = a.uid("hwts49")
        mode(R_V4)
        a.cmpi(R_V4, 0)
        a.br_cc(CC_NE, skip)
        a.wrs49(2)
        a.label(skip)

    def lookup(found: str, missing: str) -> None:
        """the fault map entry of the faulting molecule: V4 = stub -> `found`, else `missing`.
        Clobbers V2, V4, R_TMP, R_TMP2"""
        lp = a.uid("hwtd")
        hit = a.uid("hwtd")
        a.rdcsr_epc(R_V2)
        a.andl(R_V2, R_V2, 0x7FFFFF)
        a.shli(R_V2, R_V2, 3)                   # faulting molecule
        a.shri(R_V4, R_V2, 3)
        a.shri(R_TMP2, R_V2, 15)
        a.xor(R_V4, R_V4, R_TMP2)
        a.andl(R_V4, R_V4, HWT_MAP_N - 1)
        a.label(lp)
        a.shli(R_TMP2, R_V4, 3)
        a.addl(R_TMP2, R_TMP2, HWT_MAP)
        a.ld32_cms(R_TMP, R_TMP2)
        a.cmp(R_TMP, R_V2)
        a.br_cc(CC_E, hit)
        a.cmpi(R_TMP, 0)
        a.br_cc(CC_E, missing)              # (there are always empty entries: HWT_MAP_MAX)
        a.addi(R_V4, R_V4, 1)
        a.andl(R_V4, R_V4, HWT_MAP_N - 1)
        a.br(lp)
        a.label(hit)
        a.addi(R_TMP2, R_TMP2, 4)
        a.ld32_cms(R_V4, R_TMP2)
        a.br(found)

    # read miss (3) / write miss (5): refill from the soft TLB.  V0 = cause, V3 = flags
    a.label("hwt_miss")
    vec1_s49()
    a.ld_local6(R_V1, 0x08)
    a.shri(R_V2, R_V1, 10)
    a.andl(R_V2, R_V2, 0x3FFC)              # soft-TLB index * 4
    a.andl(R_TMP, R_V1, 0xFFFFF000)
    a.or_(R_TMP, R_TMP, R4_SKEY)            # the tag of a valid entry
    a.add(R_TMP2, R_V2, R4_RTAG)
    a.ld32_cms(R_V4, R_TMP2)
    a.cmp(R_V4, R_TMP)
    a.br_cc(CC_NE, "hwt_divert")            # no soft entry: the slow path
    a.add(R_TMP2, R_V2, R4_RADD)
    a.ld32_cms(R_V4, R_TMP2)
    a.add(R_V4, R_V4, R_V1)
    a.andl(R_V4, R_V4, 0xFFFFF000)          # host page
    a.add(R_TMP2, R_V2, R4_WTAG)
    a.ld32_cms(R_V2, R_TMP2)
    a.cmp(R_V2, R_TMP)
    a.br_cc(CC_E, "hwtm_rw")
    a.cmpi(R_V0, 5)                         # a store into a page without a write entry: the slow path decides
    a.br_cc(CC_E, "hwt_divert")
    a.mov(R_V1, R_V4)                       # (cause 3 is a load or a store: the fault map tells)
    lookup("hwtm_site", "hwtm_ro")
    a.label("hwtm_site")
    a.testi(R_V4, 1)
    a.br_cc(CC_NE, "hwtd_go")
    a.label("hwtm_ro")
    a.ori(R_V4, R_V1, PTE_RO)
    a.st_local6(0x18, R_V4)
    a.br("hwt_ret")
    a.label("hwtm_rw")
    a.ori(R_V4, R_V4, PTE_RW)
    a.st_local6(0x18, R_V4)
    a.br("hwt_ret")

    # micro-TLB miss on a store (6): stock 0x11ae70
    a.label("hwt_utlb")
    vec1_s49()
    a.ld_local6(R_V1, 0x08)
    a.translate_va_to_pa(R_V2, R_V1)
    a.st_local6(0x48, R_V2)
    a.st_local6(0x50, 63)
    a.st_local6(0x40, 63)
    a.br("hwt_ret")

    # W=0 fault (4).  With a write entry now (the slow path entered it after a load had the page installed
    # read-only), flush so that the next store refills read-write; the stub does this store either way.
    a.label("hwt_prot")
    vec1_s49()
    a.ld_local6(R_V1, 0x08)
    a.shri(R_V2, R_V1, 10)
    a.andl(R_V2, R_V2, 0x3FFC)
    a.andl(R_TMP, R_V1, 0xFFFFF000)
    a.or_(R_TMP, R_TMP, R4_SKEY)
    a.add(R_TMP2, R_V2, R4_WTAG)
    a.ld32_cms(R_V4, R_TMP2)
    a.cmp(R_V4, R_TMP)
    a.br_cc(CC_NE, "hwt_divert")
    flush(utlb=False)                       # (in a handler local6[0x40] installs a micro-TLB entry, stock 0x11ae70)
    a.br("hwt_divert")

    # another cause through vec1: a molecule of ours diverts to its stub.  Anything else would end in stock CMS's x86
    # rollback, a dead machine: report it (quadra_stage2_crash.py)
    a.label("hwt_other")
    lookup("hwto_ours", "hwt_fatal")
    a.label("hwto_ours")
    a.wrs49(2)
    a.br("hwtd_go")

    # divert: exception PC = the stub of the faulting molecule, top byte as it came
    a.label("hwt_divert")
    lookup("hwtd_go", "hwtd_lost")
    a.label("hwtd_go")                      # V4 = stub
    a.shri(R_V4, R_V4, 3)
    a.andl(R_V4, R_V4, 0x7FFFFF)
    a.rdcsr_epc(R_V2)
    a.andl(R_V2, R_V2, 0xFF000000)
    a.or_(R_V4, R_V4, R_V2)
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

    # no stub: return into hwt_lost with V0 = raw exception PC, V1 = VA, V2 = local6[0x22] (in registers)
    a.label("hwtd_lost")
    a.ld_st(R_V0, OFF_CFG_FLAGS)
    a.testi(R_V0, CFG_FLAG_QUIET_COM1)      # the VAIO: a report on the panel
    a.br_cc(CC_NE, "hwt_lost_fatal")
    a.rdcsr_epc(R_V0)
    a.andl(R_V4, R_V0, 0xFF000000)
    a.movl(R_V2, (abs_of("hwt_lost") >> 3) & 0x7FFFFF)
    a.or_(R_V4, R_V4, R_V2)
    a.wrcsr_epc(R_V4)
    a.ld_local6(R_V1, 0x08)
    a.ld_local6(R_V2, 0x22)
    mode(R_V4)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "hwtl_fast")
    a.wrs49(0)
    a.wrcsr_flags(R_V3)
    restore_tmp()
    a.rfe0()
    a.label("hwtl_fast")
    a.wrcsr_flags(R_V3)
    restore_tmp()
    a.rfe()

    emit_trap_fatal(a, J, abs_of)

    # hwt_flush (callable; clobbers V0..V2): stock 0x127d00..0x127dc8
    a.label("hwt_flush")
    flush()
    a.commit_default = True
    a.nop()
    a.ret()

    # ================================================================= normal code (CMIT=1)
    # hwt_sync: the soft TLB changed (flush, new generation or S key): flush the TLB once it is set up and
    # note the key its entries will belong to.  Keeps every register but R_TMP.
    a.label("hwt_sync")
    a.push_lr(R_LR)
    for r in (R_V0, R_V1, R_V2):
        a.push(r)
    a.ld_st(R_V0, J.OFF4_HWT_ON)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "hwts_off")
    a.call("hwt_flush")
    a.label("hwts_off")
    a.st_st(J.OFF4_HWKEY, R4_SKEY)
    for r in (R_V2, R_V1, R_V0):
        a.pop(r)
    a.pop_lr_ret()

    # hwt_map_add(V0 = molecule, V1 = stub) (clobbers V2..V4)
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
    a.ld_st(R_V2, J.OFF4_HWT_N)
    a.addi(R_V2, R_V2, 1)
    a.st_st(J.OFF4_HWT_N, R_V2)
    a.ret()

    # hwt_map_reset: only the sites of the Stage-2 image itself (clobbers V0..V4, TMP*)
    a.label("hwt_map_reset")
    a.push_lr(R_LR)
    a.movl(R_V0, HWT_MAP)
    a.movl(R_V1, HWT_MAP + 8 * HWT_MAP_N)
    a.label("hwtmr_lp")
    for i in range(4):                      # (the keys; without one the stub does not matter)
        a.addi(R_V2, R_V0, 8 * i)
        a.st32_cms(R_V2, 63)
    a.addi(R_V0, R_V0, 32)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "hwtmr_lp")
    a.st_st(J.OFF4_HWT_N, 63)
    for site, stub, store in sites:         # stub | 1: the site is a store
        assert abs_of(stub) & 7 == 0, stub
        a.movl(R_V0, abs_of(site))
        a.movl(R_V1, abs_of(stub) | store)
        a.call("hwt_map_add")
    a.pop_lr_ret()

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

    # hwt_init (before jit_init): fault map, L2 write-back, IRAM vectors, local6[0x02], flush
    a.label("hwt_init")
    a.push_lr(R_LR)
    a.call("hwt_map_reset")
    # hwt_patch_slot clears local6[0x59] bit 6: the I-cache is off and instructions come from DRAM, not from the L2
    # (quirk 3.3, VAIO probe 3).  Stage-1 has only just copied this code, so DRAM may still hold what was there
    # before; the machine then hung at the first patch (3 of 10 boots).  Reading 8 MiB of other CMS RAM evicts, and
    # so writes back, everything in the L2.  Stock CMS (0x128050) gives its shape: 4 ways x 2048 lines of 64 bytes,
    # 512 KiB.  One pass over 8 MiB brings 64 new lines into every set; with a random victim a line survives that
    # with probability (3/4)^64 = 1e-8, with (pseudo-)LRU or round robin not at all.  Nothing writes code between
    # here and the last patch.  CMS RAM is not guest memory: always there, whatever the guest maps.
    a.fence()
    a.movl(R_V0, L2_SWEEP[0])
    a.movl(R_V1, L2_SWEEP[1])
    a.label("hwti_sweep")
    a.ld32_cms(R_V2, R_V0)
    a.addi(R_V0, R_V0, L2_LINE)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_NE, "hwti_sweep")
    a.label("hwti_swept")
    a.ld_local6(R_V5, 0x59)
    a.alu1(0x46803BFF)                      # WRCSR 460:59, r63 (stock 0x0b5b20)
    a.andl(R_TMP, R_V5, 0xFFFFFFBF)         # (keeps R_TMP and R_V5 for hwt_patch_slot)

    def patch(slot: int, w0: int, w1: int | None = None, *, br: str | None = None) -> None:
        if br is not None:
            a.movl(R_V0, 0x80000000 | ((abs_of(br) >> 3) & 0x7FFFFF))
            a.movl(R_V1, IRAM_BR_W1)
        else:
            a.movl(R_V0, w0)
            a.movl(R_V1, w1)
        a.movl(R_V3, slot)
        a.call("hwt_patch_slot")

    for slot, entry in ((SLOT_PROT, "hwt_v080"), (SLOT_RMISS, "hwt_v090"), (SLOT_WMISS, "hwt_v0a0"),
                        (SLOT_UTLB, "hwt_v0b0")):
        patch(slot + 1, 0, br=entry)
        patch(slot, IRAM_NOP_W0, IRAM_DUMMY_W1)
    for slot in (SLOT_DMA0, SLOT_DMA1):
        patch(slot, *STOCK_BR_11B0A0)
    for slot in (SLOT_DMA0, SLOT_DMA1):
        patch(slot + 1, IRAM_NOP_W0, 0x54800003)
    patch(SLOT_VEC1 + 1, 0, br="hwt_vec1")
    patch(SLOT_VEC1, IRAM_NOP_W0, IRAM_DUMMY_W1)
    a.ld_local6(R_V0, 0x02)
    a.ori(R_V0, R_V0, 0x09)
    a.andl(R_V0, R_V0, 0xFFFFFFFB)
    a.st_local6(0x02, R_V0)
    a.nop()
    a.nop()
    a.nop()
    a.wrs49(0)
    a.fence()
    a.call("hwt_flush")
    a.addi(R_V0, 63, 1)
    a.st_st(J.OFF4_HWT_ON, R_V0)
    a.st_st(J.OFF4_HWKEY, R4_SKEY)
    a.pop_lr_ret()
    a.label("hwti_end")
    a.commit_default = prev


def check_icache_off(raw: bytes, syms: dict[str, int], base: int) -> None:
    """ValueError unless the only code that turns the I-cache off (ST local6[0x59]) is the one line hwt_patch_slot,
    and all its callers are in hwt_init behind the L2 sweep.  Looks at every word, whatever it is part of."""
    line, words = syms["hwt_patch_slot"], struct.unpack(f"<{len(raw) // 4}I", raw[:len(raw) & ~3])
    st59 = [base + 4 * i for i, w in enumerate(words) if w & 0x1FFFC0FF == 0x47 << 20 | 14 << 14 | 0x59]
    commits = [base + 4 * i for i, w in enumerate(words) if w & 0xFFFFFF03 == 0x4E803303]
    if line & 63 or line & 0xFFF < 0x100:
        raise ValueError(f"hwt_patch_slot at {line:#x}: not one 64-byte line away from the IRAM slots")
    if len(st59) != 2 or any(p & ~63 != line for p in st59 + commits) or len(commits) != 1:
        raise ValueError(f"local6[0x59] / IRAM writes outside hwt_patch_slot ({line:#x}): "
                         f"{[hex(p) for p in st59 + commits]}")
    calls = [base + 4 * i for i, w in enumerate(words)
             if w in (0x80000000 | line >> 3, 0x82000000 | line >> 3)]
    if not calls or not all(syms["hwt_init"] < syms["hwti_sweep"] < syms["hwti_swept"] <= p < syms["hwti_end"]
                            for p in calls):
        raise ValueError(f"hwt_patch_slot called before the L2 sweep of hwt_init: {[hex(p) for p in calls]}")


__all__ = ["check_icache_off", "emit_hwtlb", "HWT_MAP", "HWT_SAVE", "HWT_END"]
