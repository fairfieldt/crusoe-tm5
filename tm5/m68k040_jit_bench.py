#!/usr/bin/env python3
"""Boot-time microbenchmarks of the JIT measurement build ($M68K040_JIT_TIME=1).

`jit_bench` (called from jit_init, before any guest code runs) measures what single operations cost
on this machine.  Three sets, chosen at build time with $M68K040_JIT_BENCH: 1 = single operations
(BENCH1), 2 = the L2 cache (BENCH2), 3 (default) = replays of real translated code (_REPLAY).
Result i of the set is a 16-bit number in BN_<i/2> (even i: upper half), shown on HUD page 2 as rows
labelled with the hex number i/2; FFFF = saturated.  Sets 1 and 2 count 1/16 TSC cycle per operation,
with the molecules themselves (1 cycle each) already subtracted unless the name says "total": the
number is the extra stall, 0 = none.  Set 3 counts whole TSC cycles per run, molecules included.

    python3 tm5/m68k040_jit_bench.py 00=00120034 01=...      decode HUD rows (same $M68K040_JIT_BENCH)
    python3 tm5/m68k040_jit_bench.py [--ref FILE] P0=... X0=... T0=... M0=... TS=... XS=... NS=... RE=...
"""

from __future__ import annotations

import os
import sys

# (key, description); the order is the result number
BENCH1: list[tuple[str, str]] = [
    # instruction fetch: code lines in pseudo-random order, each entered by a direct taken branch
    ("j32_0", "jump to a random line, L1I hit (32K), 1 molecule per line"),
    ("j32_7", "jump, L1I hit (32K), 8 molecules per line"),
    ("j256_0", "jump, L1I miss / L2 hit (256K), 1 molecule per line"),
    ("j256_3", "jump, L1I miss / L2 hit, 4 molecules per line"),
    ("j256_7", "jump, L1I miss / L2 hit, 8 molecules per line"),
    ("j256_47", "jump into the middle of a line, L1I miss / L2 hit, last 4 molecules"),
    ("j256_31", "jump, L1I miss / L2 hit, 4 sequential lines (32 molecules) per jump"),
    ("j2m_0", "jump, L2 miss (2M), 1 molecule per line"),
    ("j2m_7", "jump, L2 miss (2M), 8 molecules per line"),
    # dependent loads (pointer chase, 64-byte stride, random order; 2 NOPs between loads)
    ("l32", "load, native memory, L1D hit (32K)"),
    ("l256", "load, native memory, L1D miss / L2 hit (256K)"),
    ("l2m", "load, native memory, L2 miss (2M)"),
    ("g32", "load, guest RAM, L1D hit (32K)"),
    ("g256", "load, guest RAM, L1D miss / L2 hit (256K)"),
    ("g2m", "load, guest RAM, L2 miss (2M)"),
    # store then load in native memory, per pair (minimum distance = 3 molecules, our silicon rule)
    ("sl_s0", "store, load of the same word 3 molecules later"),
    ("sl_s1", "... 4 molecules later"),
    ("sl_s3", "... 6 molecules later"),
    ("sl_s6", "... 9 molecules later"),
    ("sl_l0", "store, load of another word of the same line 3 molecules later"),
    ("sl_o0", "store, load of another line 3 molecules later"),
    ("sg_16", "guest: two 16-bit stores, 32-bit load over both"),
    ("sg_32", "guest: 32-bit store, 16-bit load inside it"),
    ("sg_s", "guest: 32-bit store, 32-bit load of it"),
    # stores, native memory, per store
    ("st_1", "16 stores in a row to one word"),
    ("st_8", "8 stores in a row to 8 different L1D lines"),
    ("st_8nc", "the same without CMIT on the first 7"),
    ("st_l2", "stores 32 bytes apart over 256K (L1D miss / L2 hit)"),
    ("st_ram", "stores 64 bytes apart over 2M (L2 miss)"),
    ("fence", "FENCE with nothing outstanding"),
    ("st_fen", "store followed by FENCE"),
    # guest RAM accesses, L1D hits, per access
    ("gl4", "32-bit guest load"),
    ("gl2", "16-bit guest load"),
    ("gl1", "8-bit guest load"),
    ("gs4", "32-bit guest store"),
    ("gs2", "16-bit guest store"),
    ("gs1", "8-bit guest store"),
    # branches
    ("br_nt", "conditional branch, never taken"),
    ("br_t", "conditional branch, always taken"),
    ("br_alt", "conditional branch, alternately taken and not"),
    ("callret", "call + return"),
    ("ind1", "MTLR + indirect branch, always the same target"),
    ("ind2", "MTLR + indirect branch, two alternating targets"),
    # pieces of the JIT, per execution
    ("wbrl", "write back 4 guest registers, then load the same 4"),
    ("prologue", "block prologue: countdown check, load 4 + 4 guest registers"),
    ("rprobe", "soft-TLB read probe + aligned 32-bit load + byte swap"),
    ("wprobe", "soft-TLB write probe + aligned 32-bit store with byte swap"),
    ("rmis", "read probe + split load at 2 mod 4"),
    ("dispatch", "TOTAL cycles / 16: block exit (TAIL_M) -> dispatcher -> next block, code in L1I"),
    ("stamp", "one time stamp of the block-phase mode (A3)"),
]
_SIZES = (("64", 1024), ("128", 2048), ("256", 4096), ("384", 6144), ("512", 8192), ("768", 12288),
          ("1m", 16384), ("2m", 32768))
# linear read sweeps: (key, base, what).  192 KiB each, one load per 64 bytes
_LINEAR = (("r_core", 0x00400000, "our blob (interpreter, compiler, platform)"),
           ("r_state", 0x00510000, "CPU state + soft TLB"),
           ("r_tb", 0x00540000, "JIT block table"),
           ("r_prof", 0x00B90000, "profile table"),
           ("r_ram0", 0x01000000, "guest RAM, bottom"),
           ("r_ram8", 0x01800000, "guest RAM + 8 MiB"),
           ("r_rom", 0x03000000, "guest ROM"),
           ("r_vram", 0x03100000, "guest VRAM"),
           ("r_shad", 0x03500000, "blit shadow"))
BENCH2: list[tuple[str, str]] = [
    *((f"j{k}", f"jump to a random 64-byte line of {k}, 1 molecule per line") for k, _ in _SIZES),
    *((f"l{k}", f"dependent load of a random 64-byte line of {k}") for k, _ in _SIZES),
    ("jc128", "jump, random line of 128K in the JIT's cold region"),
    ("jc256", "jump, random line of 256K in the JIT's cold region"),
    ("jhc128", "jump, random line of 64K hot + 64K cold region"),
    ("jhc256", "jump, random line of 128K hot + 128K cold region"),
    ("as16", "dependent loads, 32 lines 16K apart (4 per set if 512K / 4-way)"),
    ("as32", "dependent loads, 32 lines 32K apart (8 per set if 512K / 4-way)"),
    ("as64", "dependent loads, 32 lines 64K apart"),
    ("as128", "dependent loads, 32 lines 128K apart"),
    ("jpub", "jump, random line of 128K, right after jit_publish of one other line"),
    ("lpub", "load, random line of 128K, right after jit_publish of one other line"),
    ("lflu", "load, random line of 128K, right after FLUSHC + FENCE of one other line"),
    ("linv", "load, random line of 128K, right after INVAL + FENCE of one other line"),
    ("lin", "load, random line of 128K, right after one IN from port 0x64"),
    *((k, f"linear read of 192K, per 64-byte line: {t}") for k, _, t in _LINEAR),
]
# Replays: the JIT's own translation of some guest code, run over and over with the same guest state.
# (key, ROM address or the code's words, instructions, A7 mod 4, what).  The words run in guest RAM;
# a branch to itself ends them.  A0 and A1 point to separate zeroed buffers (A0 at A7 mod 4).
_PUSH, _POP, _LOOP = 0x2F00, 0x201F, 0x60FE
_REPLAY = (
    ("w3", (0x2F0A, 0x2F02, 0x246F, 0x000A, _LOOP), 4, 2, "block 408099B0: 2 long pushes, MOVEA.L 10(A7),A2"),
    ("w3", (0x2F0A, 0x2F02, 0x246F, 0x000A, _LOOP), 4, 0, "block 408099B0: 2 long pushes, MOVEA.L 10(A7),A2"),
    ("pop5", 0x40809A0A, 8, 2, "ROM 40809A0A (5 long pops, RTS)"),
    ("pop5", 0x40809A0A, 8, 0, "ROM 40809A0A (5 long pops, RTS)"),
    ("mpop", 0x4080DDE4, 3, 2, "ROM 4080DDE4 (byte pop + store, MOVEM pop of 10, RTS)"),
    ("mpop", 0x4080DDE4, 3, 0, "ROM 4080DDE4 (byte pop + store, MOVEM pop of 10, RTS)"),
    ("nomo", (0x11DF, 0x1EFC, 0x4E75), 2, 2, "4080DDE4 without the MOVEM"),
    ("mpsh", (0x48E7, 0x1F3E, _LOOP), 2, 2, "MOVEM push of 10"),
    ("mpsh", (0x48E7, 0x1F3E, _LOOP), 2, 0, "MOVEM push of 10"),
    ("psh8", (*[_PUSH] * 8, _LOOP), 9, 2, "8 x MOVE.L D0,-(A7)"),
    ("psh8", (*[_PUSH] * 8, _LOOP), 9, 0, "8 x MOVE.L D0,-(A7)"),
    ("pop8", (*[_POP] * 8, _LOOP), 9, 2, "8 x MOVE.L (A7)+,D0"),
    ("pop8", (*[_POP] * 8, _LOOP), 9, 0, "8 x MOVE.L (A7)+,D0"),
    ("sto8", (*[0x2280] * 8, _LOOP), 9, 0, "8 x MOVE.L D0,(A1), one address"),
    ("reg8", (*[0xD081] * 8, _LOOP), 9, 0, "8 x ADD.L D1,D0 (no memory)"),
    ("none", (_LOOP,), 1, 0, "one branch: block entry, exit and the measurement itself"),
)
_STATES = ("warm", "L1 emptied", "L1+L2 emptied")
BENCH3: list[tuple[str, str]] = [
    (f"{k}{sp}{'w12'[i]}", f"cycles, {t}, A7 = {sp} mod 4, {s}")
    for k, _, _, sp, t in _REPLAY for i, s in enumerate(_STATES)]
BENCH_SET = int(os.environ.get("M68K040_JIT_BENCH", "3"))
BENCH = {1: BENCH1, 2: BENCH2, 3: BENCH3}[BENCH_SET]
N_BENCH = len(BENCH)
N_WORDS = (N_BENCH + 1) // 2
INDEX = {k: i for i, (k, _) in enumerate(BENCH)}


def emit_jit_bench(a) -> None:
    from types import SimpleNamespace

    from m68k040_jit import (
        BLOCK_PHASES,
        J_COLD,
        J_HOT,
        J_PAGES,
        J_TB,
        J_TB_ENTRIES,
        OFF_J,
        TEMPLATES,
        XA,
        XH,
        XV,
        cld,
        cst,
        gh,
    )
    from m68k040_stage2 import (
        M040_CODE_BASE,
        OFF_D0,
        R4_FADD,
        R4_FKEY,
        R4_IPC,
        R4_RADD,
        R4_RTAG,
        R4_SKEY,
        R4_WADD,
        R4_WTAG,
        TLB_INVALID,
    )
    from cms_mod_loader import CC_AE, CC_B, CC_BE, CC_E, CC_NE
    from m68k_stage2_bus import (
        R_A0,
        R_A1,
        R_A2,
        R_F0,
        R_F1,
        R_F2,
        R_F3,
        R_LR,
        R_M0,
        R_M1,
        R_M2,
        R_M3,
        R_M4,
        R_M5,
        R_PC,
        R_RET_LO,
        R_SR,
        R_T0,
        R_T1,
        R_T2,
        R_T3,
        R_T4,
        R_T5,
        R_TICK,
        R_TMP,
        R_V0,
        R_V1,
        R_V2,
        R_V3,
        R_V4,
        R_V5,
    )
    from quadra_stage2_common import Q_GUEST_VRAM_PA
    from rv32_stage2_cms import CC_GE

    NOP0, NOP1, BR1 = 0x14B00000, 0xD4B00000, 0xF4B00000
    done: set[str] = set()

    # --- result: V5 = value -> BN_<i>
    def store(key: str) -> None:
        i = INDEX[key]
        assert key not in done
        done.add(key)
        ok = a.uid("bns")
        a.cmpl(R_V5, 0xFFFF)
        a.br_cc(CC_BE, ok)
        a.movl(R_V5, 0xFFFF)
        a.label(ok)
        cld(a, R_V0, f"BN_{i // 2}")
        if i & 1:
            a.or_(R_V0, R_V0, R_V5)
        else:
            a.shli(R_V5, R_V5, 16)
            a.or_(R_V0, R_V0, R_V5)
        cst(a, f"BN_{i // 2}", R_V0)

    def finish(key: str, n_log2: int, mol16: int, *, three: bool = False) -> None:
        """V5 = cycles of 2^n_log2 operations (three: 3 * 2^n_log2) -> result minus mol16/16 cycles of
        molecules."""
        if n_log2 > 4:
            a.shri(R_V5, R_V5, n_log2 - 4)
        elif n_log2 < 4:
            a.shli(R_V5, R_V5, 4 - n_log2)
        if three:                              # x / 3 = x * 5461 >> 14 (x < 2^18)
            a.mov(R_V1, R_V5)
            for s in range(2, 14, 2):
                a.shli(R_V0, R_V5, s)
                a.add(R_V1, R_V1, R_V0)
            a.shri(R_V5, R_V1, 14)
        if mol16:
            a.addl(R_V5, R_V5, -mol16 & 0xFFFFFFFF)
            ok = a.uid("bnf")
            a.cmpi(R_V5, 0)
            a.br_cc(CC_GE, ok)
            a.addi(R_V5, 63, 0)
            a.label(ok)
        store(key)

    def loop(key: str, n_log2: int, unroll: int, body, setup=None, *, total: bool = False,
             three: bool = False) -> None:
        """Time 2^n_log2 (three: 3 * 2^n_log2) operations, `unroll` per loop iteration (third pass counts)."""
        p, l = a.uid("bnp"), a.uid("bnl")
        loops = (3 if three else 1) * (1 << n_log2) // unroll
        a.addi(R_T0, 63, 3)
        a.label(p)
        a.movl(R_T1, loops)
        if setup:
            setup()
        a.rdcsr1_tsc_lo(R_T2)
        a.label(l)
        n0 = len(a.code)
        for k in range(unroll):
            body(k)
        a.addi(R_T1, R_T1, -1)
        a.cmpi(R_T1, 0)
        a.br_cc(CC_NE, l)
        mol = (len(a.code) - n0) // 8
        a.rdcsr1_tsc_lo(R_T3)
        a.sub(R_V5, R_T3, R_T2)
        a.addi(R_T0, R_T0, -1)
        a.cmpi(R_T0, 0)
        a.br_cc(CC_NE, p)
        finish(key, n_log2, 0 if total else (mol * 16 + unroll // 2) // unroll, three=three)

    saved = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5, R_F0, R_F1, R_F2, R_F3)

    # ------------------------------------------------------------------ random jump chains
    # jb_code(A0 = blocks, A1 = byte offset of the jump, A2 = byte offset of the entry point,
    #         V0 = log2 of the block size, V1 = base, V2 = added to the address of the upper half of
    #         the blocks): fill the area with NOPs and link the blocks in the order
    #         i -> (661 i + 299) mod 2^n, skipping numbers >= A0; the last one returns to jb_back.
    #         F2 = 1: publish one other line before each pass.  -> V5 = cycles, third pass
    back = M040_CODE_BASE + len(a.code)
    a.label("jb_back")
    a.rdcsr1_tsc_lo(R_T3)
    a.sub(R_V5, R_T3, R_T2)
    a.addi(R_T0, R_T0, -1)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "jb_pass")
    a.pop_lr_ret()
    a.label("jb_code")
    a.push_lr(R_LR)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    a.mov(R_M2, R_A2)
    a.mov(R_M3, R_V0)
    a.mov(R_F0, R_V1)
    a.mov(R_F1, R_V2)
    a.shri(R_F3, R_M0, 1)                  # first block of the upper half
    a.mov(R_V0, R_F0)
    a.sll(R_V1, R_M0, R_M3)
    a.add(R_V1, R_V1, R_V0)
    a.add(R_V1, R_V1, R_F1)
    a.mov(R_M5, R_V1)                      # end of the area
    a.movl(R_V2, NOP0)
    a.movl(R_V3, NOP1)
    a.label("jbc_fill")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V4, R_V0, 4)
    a.st32_cms(R_V4, R_V3)
    a.addi(R_V0, R_V0, 8)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jbc_fill")
    a.mov(R_A0, R_M0)
    a.call("jb_mask")                      # T4 = mask
    a.addi(R_T5, 63, 0)                    # i
    a.mov(R_M4, R_M0)                      # blocks left

    def addr(d: int, i: int) -> None:      # d = address of block i
        lo = a.uid("jbc_lo")
        a.sll(d, i, R_M3)
        a.add(d, d, R_F0)
        a.cmp(i, R_F3)
        a.br_cc(CC_B, lo)
        a.add(d, d, R_F1)
        a.label(lo)

    a.label("jbc_link")
    a.mov(R_V0, R_T5)
    a.label("jbc_skip")
    a.mov(R_V4, R_V0)
    _lcg(a, R_V0, R_V4, R_T4, R_V1)        # V0 = next i
    a.cmp(R_V0, R_M0)
    a.br_cc(CC_AE, "jbc_skip")
    addr(R_V2, R_V0)
    a.add(R_V2, R_V2, R_M2)                # target
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jbc_l1")
    a.movl(R_V2, back)
    a.label("jbc_l1")
    a.shri(R_V2, R_V2, 3)
    a.orl(R_V2, R_V2, 0x80000000)
    addr(R_V3, R_T5)
    a.add(R_V3, R_V3, R_M1)
    a.st32_cms(R_V3, R_V2)
    a.addi(R_V3, R_V3, 4)
    a.movl(R_V2, BR1)
    a.st32_cms(R_V3, R_V2)
    a.mov(R_T5, R_V0)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jbc_link")
    a.mov(R_A0, R_F0)
    a.mov(R_A1, R_M5)
    a.call("jit_publish")
    a.addi(R_T0, 63, 3)
    a.label("jb_pass")
    a.cmpi(R_F2, 0)
    a.br_cc(CC_E, "jb_nopub")
    a.mov(R_A0, R_M5)
    a.addi(R_A1, R_A0, 8)
    a.call("jit_publish")
    a.label("jb_nopub")
    a.add(R_A0, R_M2, R_F0)
    a.mtlr(R_A0)
    a.rdcsr1_tsc_lo(R_T2)
    a.ret()

    # ------------------------------------------------------------------ pointer chains
    # jb_mask(A0 = n): T4 = (smallest power of two >= n) - 1; clobbers V0
    a.label("jb_mask")
    a.addi(R_T4, R_A0, -1)
    for s in (1, 2, 4, 8, 16):
        a.shri(R_V0, R_T4, s)
        a.or_(R_T4, R_T4, R_V0)
    a.ret()

    # jb_ptr_<sp>(A0 = words, A1 = log2 of their distance, A2 = base): word i points to word next(i)
    for sp in ("c", "g"):
        a.label(f"jb_ptr_{sp}")
        a.push_lr(R_LR)
        a.call("jb_mask")
        a.mov(R_M0, R_A0)
        a.addi(R_T5, 63, 0)
        a.label(f"jbp_{sp}")
        a.mov(R_V0, R_T5)
        a.label(f"jbp_{sp}s")
        a.mov(R_V4, R_V0)
        _lcg(a, R_V0, R_V4, R_T4, R_V1)
        a.cmp(R_V0, R_M0)
        a.br_cc(CC_AE, f"jbp_{sp}s")
        a.sll(R_V2, R_V0, R_A1)
        a.add(R_V2, R_V2, R_A2)
        a.sll(R_V3, R_T5, R_A1)
        a.add(R_V3, R_V3, R_A2)
        (a.st32_cms if sp == "c" else a.st32_guest)(R_V3, R_V2)
        a.mov(R_T5, R_V0)
        a.addi(R_A0, R_A0, -1)
        a.cmpi(R_A0, 0)
        a.br_cc(CC_NE, f"jbp_{sp}")
        a.fence()
        a.pop_lr_ret()

    a.label("jb_leaf")
    a.ret()

    # ------------------------------------------------------------------ jit_bench
    a.label("jit_bench")
    a.push_lr(R_LR)
    for r in saved:
        a.push(r)
    a.addi(R_F2, 63, 0)

    def jumps(key: str, n: int, br: int = 0, entry: int = 0, sh: int = 6, base: int = J_HOT,
              delta: int = 0) -> None:
        a.movl(R_A0, n)
        a.movl(R_A1, 8 * br)
        a.movl(R_A2, 8 * entry)
        a.addi(R_V0, 63, sh)
        a.movl(R_V1, base)
        a.movl(R_V2, delta)
        a.call("jb_code")
        three = n % 3 == 0
        finish(key, (n // 3 if three else n).bit_length() - 1, 16 * (br - entry + 1), three=three)

    def loads(key: str, n: int, sp: str = "c", sh: int = 6, ops: int = 0, before=None) -> None:
        base = J_HOT if sp == "c" else Q_GUEST_VRAM_PA
        a.movl(R_A0, n)
        a.addi(R_A1, 63, sh)
        a.movl(R_A2, base)
        a.call(f"jb_ptr_{sp}")
        ld = a.ld32_cms if sp == "c" else a.ld32_phys

        def setup() -> None:
            if before:
                before()
            a.movl(R_V0, base)
        n, three = ops or n, n % 3 == 0
        loop(key, (n // 3 if three else n).bit_length() - 1, 16, lambda k: ld(R_V0, R_V0), setup, three=three)

    if BENCH_SET == 2:
        _cache_bench(a, jumps, loads, loop)
        return _bench_end(a, saved, done)
    if BENCH_SET == 3:
        done.update(INDEX)
        a.call("jit_replay")
        _bench_end(a, saved, done)
        return _emit_replay(a)
    for key, n, br, entry, sh in (("j32_0", 512, 0, 0, 6), ("j32_7", 512, 7, 0, 6), ("j256_0", 4096, 0, 0, 6),
                                  ("j256_3", 4096, 3, 0, 6), ("j256_7", 4096, 7, 0, 6),
                                  ("j256_47", 4096, 7, 4, 6), ("j256_31", 1024, 31, 0, 8),
                                  ("j2m_0", 32768, 0, 0, 6), ("j2m_7", 32768, 7, 0, 6)):
        jumps(key, n, br, entry, sh)

    for key, n, sp in (("l32", 512, "c"), ("l256", 4096, "c"), ("l2m", 32768, "c"),
                       ("g32", 512, "g"), ("g256", 4096, "g"), ("g2m", 32768, "g")):
        loads(key, n, sp)

    # pointers: M0..M5, F0, F1 = 8 L1D lines of native memory, F2 / F3 = guest word / halfword
    lines = (R_M0, R_M1, R_M2, R_M3, R_M4, R_M5, R_F0, R_F1)
    for k, r in enumerate(lines):
        a.movl(r, J_HOT + 0x1000 + 32 * k)
    a.addi(R_T4, R_M0, 4)
    a.movl(R_F2, Q_GUEST_VRAM_PA + 0x1000)
    a.addi(R_F3, R_F2, 2)
    a.movl(R_V4, NOP0)                     # (nonzero; leaves valid molecules in the code area)

    def pair(st, gap: int, ld):
        def body(_k: int) -> None:
            st()
            for _ in range(gap):
                a.nop()
            ld()
            a.nop()
            a.nop()
        return body

    def stc() -> None:
        a.st32_cms(R_M0, R_V4)

    for key, gap, p in (("sl_s0", 2, R_M0), ("sl_s1", 3, R_M0), ("sl_s3", 5, R_M0), ("sl_s6", 8, R_M0),
                        ("sl_l0", 2, R_T4), ("sl_o0", 2, R_M1)):
        loop(key, 12, 8, pair(stc, gap, lambda p=p: a.ld32_cms(R_V0, p)))

    def st2x() -> None:
        a.st16_guest(R_F2, R_V4)
        a.st16_guest(R_F3, R_V4)

    loop("sg_16", 12, 8, pair(st2x, 2, lambda: a.ld32_phys(R_V0, R_F2)))
    loop("sg_32", 12, 8, pair(lambda: a.st32_guest(R_F2, R_V4), 2, lambda: a.ld16_phys(R_V0, R_F3)))
    loop("sg_s", 12, 8, pair(lambda: a.st32_guest(R_F2, R_V4), 2, lambda: a.ld32_phys(R_V0, R_F2)))

    loop("st_1", 12, 16, lambda k: a.st32_cms(R_M0, R_V4))
    loop("st_8", 12, 8, lambda k: a.st32_cms(lines[k], R_V4))
    loop("st_8nc", 12, 8, lambda k: a.st32_cms(lines[k], R_V4, commit=k == 7))

    def sweep(step: int):
        def body(_k: int) -> None:
            a.st32_cms(R_V0, R_V4)
            a.addi(R_V0, R_V0, step)
        return body

    loop("st_l2", 13, 8, sweep(32), lambda: a.movl(R_V0, J_HOT))
    loop("st_ram", 15, 8, sweep(64), lambda: a.movl(R_V0, J_HOT))
    loop("fence", 10, 8, lambda k: a.fence())

    def stf(_k: int) -> None:
        a.st32_cms(R_M0, R_V4)
        a.fence()

    loop("st_fen", 10, 8, stf)
    loop("gl4", 12, 8, lambda k: a.ld32_phys((R_V0, R_V1, R_V2, R_V3)[k & 3], R_F2))
    loop("gl2", 12, 8, lambda k: a.ld16_raw((R_V0, R_V1, R_V2, R_V3)[k & 3], R_F3))
    loop("gl1", 12, 8, lambda k: _ld8_raw(a, (R_V0, R_V1, R_V2, R_V3)[k & 3], R_F3))
    loop("gs4", 12, 8, lambda k: a.st32_guest(R_F2, R_V4))
    loop("gs2", 12, 8, lambda k: a.st16_guest(R_F3, R_V4))
    loop("gs1", 12, 8, lambda k: a.st8_guest(R_F3, R_V4))

    def cond(taken) -> object:
        def body(k: int) -> None:
            x = a.uid("bnb")
            a.cmpi(R_V4, 0)                # V4 != 0
            a.br_cc(CC_NE if taken(k) else CC_E, x)
            a.nop()
            a.label(x)
        return body

    loop("br_nt", 12, 8, cond(lambda k: False))
    loop("br_t", 12, 8, cond(lambda k: True))     # (the skipped NOP counts as a molecule)

    def alt(_k: int) -> None:
        x = a.uid("bnb")
        a.xori(R_V0, R_V0, 1)
        a.cmpi(R_V0, 0)
        a.br_cc(CC_E, x)
        a.nop()
        a.label(x)

    loop("br_alt", 12, 1, alt, lambda: a.addi(R_V0, 63, 0))
    loop("callret", 12, 8, lambda k: a.call("jb_leaf"))

    # indirect branches: the targets' addresses are taken from a `call` at set-up time
    def ind(two: bool):
        n = a.uid("bni")

        def setup() -> None:
            a.movl(R_V2, 0x5A5A5A5A)
            off = len(a.code) - 8
            pend.append((off, f"{n}_0"))
            a.movl(R_V3, 0x5A5A5A5A)
            off = len(a.code) - 8
            pend.append((off, f"{n}_1" if two else f"{n}_0"))
            a.xor(R_V3, R_V3, R_V2)
            a.mov(R_V1, R_V2)

        def body(_k: int) -> None:
            a.xor(R_V1, R_V1, R_V3) if two else a.mov(R_V1, R_V2)
            a.mtlr(R_V1)
            a.ret()
            a.label(f"{n}_0")
            a.nop()
            a.label(f"{n}_1")
        return setup, body

    pend: list[tuple[int, str]] = []
    for key, two in (("ind1", False), ("ind2", True)):
        s, b = ind(two)
        loop(key, 12, 1, b, s)
    for off, lbl in pend:
        a.code[off:off + 4] = (M040_CODE_BASE + a._labels[lbl]).to_bytes(4, "little")

    # ------------------------------------------------------------------ JIT pieces
    tp = {n: t.body for n, t in TEMPLATES.items()}
    ns = SimpleNamespace
    # guest registers D0..D3 = T0..T3 hold the loop counters: use A2..A5 (r52..r55) = M4, M5, F0, F1
    regs4 = {f"r{i}": gh(10 + i) for i in range(4)} | {f"o{i}": OFF_D0 + 4 * (10 + i) for i in range(4)}
    other = {f"r{i}": (R_M0, R_M1, R_M2, R_M3)[i] for i in range(4)} | {f"o{i}": OFF_D0 + 4 * i for i in range(4)}

    def wbrl(_k: int) -> None:
        tp["stg4"](a, ns(**regs4))
        tp["ldg4"](a, ns(**regs4))

    tp["ldg4"](a, ns(**regs4))             # (the guest state must not change)
    loop("wbrl", 10, 1, wbrl)

    def prologue(_k: int) -> None:
        a.cmpi(R_TICK, -100)
        a.br_cc(CC_E, "jb_never")
        tp["ldg4"](a, ns(**regs4))
        tp["ldg4"](a, ns(**other))

    loop("prologue", 10, 1, prologue)

    # soft-TLB entries for guest page 0x00345000 -> a scratch page
    va, host = 0x00345000, Q_GUEST_VRAM_PA + 0x1000
    idx = (va >> 10) & 0x3FFC
    for base, val in ((R4_RTAG, None), (R4_WTAG, None), (R4_RADD, host - va), (R4_WADD, host - va)):
        if val is None:
            a.movl(R_V0, va)
            a.or_(R_V0, R_V0, R4_SKEY)
        else:
            a.movl(R_V0, val & 0xFFFFFFFF)
        a.addl(R_V1, base, idx)
        a.st32_cms(R_V1, R_V0)
    a.movl(XA, va + 0x40)
    a.movl(R_T4, 0x11223344)

    def rprobe(_k: int) -> None:
        tp["prr4"](a, ns(a=XA, h=XH, x="jb_never"))
        tp["ld4"](a, ns(d=XV, h=XH, x="jb_never"))
        tp["bsw4"](a, ns(d=XV))

    loop("rprobe", 10, 1, rprobe)

    def wprobe(_k: int) -> None:
        tp["prw4"](a, ns(a=XA, h=XH, x="jb_never"))
        tp["st4"](a, ns(h=XH, s=R_T4, x="jb_never"))

    loop("wprobe", 10, 1, wprobe)
    a.movl(XA, va + 0x42)

    def rmis(_k: int) -> None:
        x, k1, c, k2 = (a.uid("bnm") for _ in range(4))
        tp["prr4"](a, ns(a=XA, h=XH, x=x))
        a.label(x)                             # (always taken: 2 mod 4)
        tp["rmis"](a, ns(a=XA, h=XH, x="jb_never", k=k1))
        a.label(k1)
        tp["ld4"](a, ns(d=XV, h=XH, x=c))
        a.label(c)
        tp["ld4c"](a, ns(d=XV, h=XH, k=k2))
        a.label(k2)
        tp["bsw4"](a, ns(d=XV))

    loop("rmis", 10, 1, rmis)
    for base in (R4_RTAG, R4_WTAG):
        a.movl(R_V0, TLB_INVALID)
        a.addl(R_V1, base, idx)
        a.st32_cms(R_V1, R_V0)

    # dispatcher round trip: a block-table entry for a fake PC whose code is jb_blk below
    for r in (R_PC, R_SR, R_TICK, R_RET_LO, R4_IPC, R4_FKEY, R4_FADD):
        a.push(r)
    pc, hostpc = 0x00345100, 0x02345100
    tbe = J_TB + 16 * (((hostpc >> 1) ^ (hostpc >> 11)) & (J_TB_ENTRIES - 1))
    a.movl(R_PC, pc)
    a.movl(R_SR, 0x2700)
    a.movl(R_TICK, 1 << 20)
    a.movl(R4_FKEY, pc & ~0xFFF)
    a.movl(R4_FADD, hostpc - pc)
    a.movl(R_V2, J_PAGES + 4 + 8 * (hostpc >> 12))
    a.ld32_cms(R_V3, R_V2)
    blk: list[int] = []
    for k, v in enumerate((hostpc, pc, None, R_V3)):
        a.movl(R_V0, tbe + 4 * k)
        if k == 2:
            a.movl(R_V1, 0x5A5A5A5A)
            blk.append(len(a.code) - 8)
            a.st32_cms(R_V0, R_V1)
        elif k == 3:
            a.st32_cms(R_V0, R_V3)
        else:
            a.movl(R_V1, v)
            a.st32_cms(R_V0, R_V1)
    a.movl(R_T1, 1024)
    a.movl(R_T0, 3)
    a.rdcsr1_tsc_lo(R_T2)
    a.mov(R4_IPC, R_PC)
    a.br("main_loop")
    a.label("jb_blk")
    a.code[blk[0]:blk[0] + 4] = (M040_CODE_BASE + a._labels["jb_blk"]).to_bytes(4, "little")
    a.addi(R_T1, R_T1, -1)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "jb_blke")
    tp["tail_m"](a, ns())
    a.label("jb_blke")
    a.rdcsr1_tsc_lo(R_T3)
    a.sub(R_V5, R_T3, R_T2)
    finish("dispatch", 14, 0)              # 2^10 round trips; / 16: raw cycles
    a.movl(R_V0, tbe)
    a.movl(R_V1, TLB_INVALID)
    a.st32_cms(R_V0, R_V1)
    for r in (R4_FADD, R4_FKEY, R4_IPC, R_RET_LO, R_TICK, R_SR, R_PC):
        a.pop(r)

    loop("stamp", 10, 8, lambda k: a.call(f"jstamp_{k % len(BLOCK_PHASES)}"), total=True)

    # the guest VRAM was scratch: clear it
    a.movl(R_V0, Q_GUEST_VRAM_PA)
    a.movl(R_V1, Q_GUEST_VRAM_PA + (2 << 20))
    a.addi(R_V2, 63, 0)
    a.label("jb_clr")
    a.st32_guest(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jb_clr")
    a.fence()
    _bench_end(a, saved, done)


def _emit_replay(a) -> None:
    """BENCH3.  Each entry: cycles from entering the translation until ml_event (the countdown ends with
    the last instruction), averaged over the second half of the runs; raw cycles, the few molecules of
    measurement included (entry "none" has little else)."""
    from cms_mod_loader import CC_AE, CC_B, CC_E, CC_NE
    from m68k040_jit import J_COLD, OFF_J, _JV_NAMES, _tb_probe, cld, cst
    from m68k040_stage2 import (
        OFF4_TLB_FLUSHES,
        OFF4_TLB_MISSES,
        OFF_D0,
        R4_FADD,
        R4_FKEY,
        R4_IPC,
    )
    from m68k_stage2_bus import (
        R_A0, R_A1, R_A2, R_F0, R_F2, R_LR, R_M2, R_PC, R_RET_LO, R_SR, R_STATE, R_T0, R_TICK,
        R_V0, R_V1, R_V2, R_V5,
    )
    from quadra_stage2_common import Q_GUEST_RAM_PA, Q_GUEST_ROM_PA

    base = 0x00100000                      # guest RAM used: base .. base + 0x8000
    chain, data, big = J_COLD + 0x100000, J_COLD + 0x120000, J_COLD + 0x140000
    log2_reps = (6, 4, 3)

    a.label("jit_replay")
    a.push_lr(R_LR)
    a.movl(R_V0, Q_GUEST_ROM_PA + 0x99B0)  # only with a real ROM (not in the CPU tests)
    a.ld32_phys(R_V0, R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jrp_out")
    keep = (R_PC, R_SR, R_TICK, R_RET_LO, R4_IPC, R4_FKEY, R4_FADD)
    for r in keep:
        a.push(r)
    for n in ("AB", "THRESH"):
        cld(a, R_V0, n)
        a.push(R_V0)
    for i in range(16):
        a.ld_st(R_V0, OFF_D0 + 4 * i)
        a.push(R_V0)
    a.addi(R_V0, 63, 0)
    cst(a, "AB", R_V0)
    cst(a, "RP_I", R_V0)
    a.addi(R_V0, 63, 1)
    cst(a, "THRESH", R_V0)
    # the chain that empties the L1 I-cache (run once here)
    a.movl(R_A0, 2048)
    a.addi(R_A1, 63, 0)
    a.addi(R_A2, 63, 0)
    a.addi(R_V0, 63, 6)
    a.movl(R_V1, chain)
    a.addi(R_V2, 63, 0)
    a.call("jb_code")
    a.call("jrp_clear")                    # (RTS pops 0)
    prog = base + 0x100
    for _k, code, n, sp, _t in _REPLAY:
        if isinstance(code, int):
            pc = code
        else:
            pc, prog = prog, prog + 0x40
            for i, w in enumerate(code):
                a.movl(R_V0, Q_GUEST_RAM_PA + pc + 2 * i)
                a.movl(R_V1, (w >> 8) | (w & 0xFF) << 8)
                a.st16_guest(R_V0, R_V1)
        a.movl(R_A0, pc)
        a.addi(R_A1, 63, n)
        a.movl(R_A2, sp)
        a.call("jrp_run")
    # leave no trace: guest RAM, translations, soft TLB, counters
    a.call("jrp_clear")
    a.call("jit_flush_all")
    a.call("tlb_flush_all")
    a.call("jit_vd_clear")
    a.addi(R_V0, 63, 0)
    for n in _JV_NAMES:
        if n.startswith("ST_") or n in ("FORCE", "VD_ANY", "VD_MULTI"):
            cst(a, n, R_V0)
    a.st_st(OFF4_TLB_FLUSHES, R_V0)
    a.st_st(OFF4_TLB_MISSES, R_V0)
    for i in reversed(range(16)):
        a.pop(R_V0)
        a.st_st(OFF_D0 + 4 * i, R_V0)
    for n in ("THRESH", "AB"):
        a.pop(R_V0)
        cst(a, n, R_V0)
    for r in reversed(keep):
        a.pop(r)
    a.label("jrp_out")
    a.pop_lr_ret()

    a.label("jrp_clear")                   # zero the guest RAM used
    a.movl(R_V0, Q_GUEST_RAM_PA + base)
    a.movl(R_V1, Q_GUEST_RAM_PA + base + 0x8000)
    a.addi(R_V2, 63, 0)
    a.label("jrp_clr")
    a.st32_guest(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.cmp(R_V0, R_V1)
    a.br_cc(CC_B, "jrp_clr")
    a.ret()

    # jrp_run(A0 = guest PC, A1 = instructions, A2 = A7 mod 4): the three numbers of one entry
    a.label("jrp_run")
    a.push_lr(R_LR)
    cst(a, "RP_PC", R_A0)
    cst(a, "RP_N", R_A1)
    cst(a, "RP_SP", R_A2)
    a.addi(R_V0, 63, 0)
    cst(a, "RP_K", R_V0)
    a.label("jrp_state")
    cld(a, R_V1, "RP_K")
    for k, lg in enumerate(log2_reps):
        nx = a.uid("jrp")
        a.cmpi(R_V1, k)
        a.br_cc(CC_NE, nx)
        a.addi(R_V0, 63, 1 << lg)
        a.label(nx)
    cst(a, "RP_REPS", R_V0)
    a.shri(R_V0, R_V0, 1)
    cst(a, "RP_HALF", R_V0)
    a.addi(R_V0, 63, 0)
    cst(a, "RP_SUM", R_V0)
    cst(a, "RP_ENT", R_V0)
    a.label("jrp_lp")
    cld(a, R_V0, "RP_K")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "jrp_warm")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "jrp_l1")
    a.movl(R_A0, big)                      # 1 MiB of reads: the L2
    a.movl(R_A1, big + (1 << 20))
    a.call("jrp_read")
    a.label("jrp_l1")                      # 128K of reads, 128K of code: the L1s
    a.movl(R_A0, data)
    a.movl(R_A1, data + (128 << 10))
    a.call("jrp_read")
    a.call("jrp_chain")
    a.label("jrp_warm")
    a.addi(R_V0, 63, 0)                    # guest state
    for i in range(16):
        if i not in (8, 9, 15):
            a.st_st(OFF_D0 + 4 * i, R_V0)
    cld(a, R_V1, "RP_SP")
    a.addl(R_V2, R_V1, base + 0x3000)
    a.st_st(OFF_D0 + 4 * 8, R_V2)
    a.movl(R_V2, base + 0x5000)
    a.st_st(OFF_D0 + 4 * 9, R_V2)
    a.addl(R_V2, R_V1, base + 0x7800)      # (mid-page: no access crosses a page)
    a.st_st(OFF_D0 + 4 * 15, R_V2)
    cld(a, R_PC, "RP_PC")
    cld(a, R_TICK, "RP_N")
    a.mov(R4_IPC, R_PC)
    a.movl(R_SR, 0x2700)
    a.addi(R_V0, 63, 1)
    cst(a, "RP_ON", R_V0)
    cst(a, "JENT", R_RET_LO)
    cld(a, R_A0, "RP_ENT")
    a.cmpi(R_A0, 0)
    a.br_cc(CC_E, "jrp_first")
    a.fence()
    a.addl(R_V1, R_STATE, OFF_J["RP_T0"])
    a.mtlr(R_A0)
    a.rdcsr1_tsc_lo(R_V0)
    a.st32_cms(R_V1, R_V0)
    a.ret()
    a.label("jrp_first")                   # through the dispatcher, which compiles it
    a.addi(R_TICK, R_TICK, 1)
    a.br("main_loop")

    a.label("jrp_back")                    # from ml_event while RP_ON is set
    a.rdcsr1_tsc_lo(R_V5)
    a.addi(R_V0, 63, 0)
    cst(a, "RP_ON", R_V0)
    cld(a, R_V1, "RP_ENT")
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "jrp_count")
    cld(a, R_PC, "RP_PC")
    a.andl(R_V0, R_PC, 0xFFFFF000)
    a.cmp(R_V0, R4_FKEY)
    a.br_cc(CC_NE, "jrp_again")
    _tb_probe(a, "jrp_again", "jrp_again")
    a.cmpl(R_A0, 0x1000)
    a.br_cc(CC_B, "jrp_again")
    cst(a, "RP_ENT", R_A0)
    a.br("jrp_lp")
    a.label("jrp_again")                   # e.g. a TLB miss on the first fetch: interpreted once
    cld(a, R_V0, "RP_REPS")
    a.addi(R_V0, R_V0, -1)
    cst(a, "RP_REPS", R_V0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jrp_lp")               # no translation after all runs: FFFF
    a.movl(R_V5, 0xFFFF)
    a.call("jrp_put")
    a.br("jrp_next")
    a.label("jrp_count")
    cld(a, R_V1, "RP_T0")
    a.sub(R_V5, R_V5, R_V1)
    cld(a, R_V0, "RP_REPS")
    a.addi(R_V0, R_V0, -1)
    cst(a, "RP_REPS", R_V0)
    cld(a, R_V1, "RP_HALF")
    a.cmp(R_V0, R_V1)
    skip = a.uid("jrp")
    a.br_cc(CC_AE, skip)
    cld(a, R_V2, "RP_SUM")
    a.add(R_V2, R_V2, R_V5)
    cst(a, "RP_SUM", R_V2)
    a.label(skip)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "jrp_lp")
    cld(a, R_V5, "RP_SUM")
    cld(a, R_V1, "RP_HALF")
    a.label("jrp_div")
    a.shri(R_V1, R_V1, 1)
    a.cmpi(R_V1, 0)
    dv = a.uid("jrp")
    a.br_cc(CC_E, dv)
    a.shri(R_V5, R_V5, 1)
    a.br("jrp_div")
    a.label(dv)
    a.call("jrp_put")
    a.label("jrp_next")
    cld(a, R_V1, "RP_K")
    a.addi(R_V1, R_V1, 1)
    cst(a, "RP_K", R_V1)
    a.cmpi(R_V1, len(_STATES))
    a.br_cc(CC_NE, "jrp_state")
    a.pop_lr_ret()

    a.label("jrp_put")                     # V5 -> the next 16-bit result
    ok = a.uid("jrp")
    a.cmpl(R_V5, 0xFFFF)
    a.br_cc(CC_B, ok)
    a.movl(R_V5, 0xFFFF)
    a.label(ok)
    cld(a, R_V0, "RP_I")
    a.addi(R_V1, R_V0, 1)
    cst(a, "RP_I", R_V1)
    a.shri(R_V1, R_V0, 1)
    a.shli(R_V1, R_V1, 2)
    a.add(R_V1, R_V1, R_STATE)
    a.addl(R_V1, R_V1, OFF_J["BN_0"])
    a.ld32_cms(R_V2, R_V1)
    a.testi(R_V0, 1)
    lo = a.uid("jrp")
    a.br_cc(CC_NE, lo)
    a.shli(R_V5, R_V5, 16)
    a.label(lo)
    a.or_(R_V2, R_V2, R_V5)
    a.st32_cms(R_V1, R_V2)
    a.ret()

    a.label("jrp_read")                    # A0 .. A1, every 32 bytes
    a.ld32_cms(R_V0, R_A0)
    a.addi(R_A0, R_A0, 32)
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_B, "jrp_read")
    a.ret()

    a.label("jrp_chain")                   # one pass over jb_code's chain
    a.push_lr(R_LR)
    a.movl(R_F0, chain)
    a.addi(R_M2, 63, 0)
    a.addi(R_F2, 63, 0)
    a.addi(R_T0, 63, 1)
    a.br("jb_pass")                        # (its end pops LR and returns)


def _cache_bench(a, jumps, loads, loop) -> None:
    """BENCH2: size and associativity of the L2, what empties it, which memory it holds."""
    from m68k040_jit import J_COLD, J_HOT
    from m68k_stage2_bus import R_A0, R_A1, R_A2, R_F2, R_V0, R_V1

    for k, n in _SIZES:
        jumps(f"j{k}", n)
    for k, n in _SIZES:
        loads(f"l{k}", n)
    jumps("jc128", 2048, base=J_COLD)
    jumps("jc256", 4096, base=J_COLD)
    jumps("jhc128", 2048, delta=J_COLD - J_HOT)
    jumps("jhc256", 4096, delta=J_COLD - J_HOT)
    for sh in (14, 15, 16, 17):            # more lines than L1D ways, all in one L1D set
        loads(f"as{1 << (sh - 10)}", 32, sh=sh, ops=1024)
    a.addi(R_F2, 63, 1)
    jumps("jpub", 2048)
    a.addi(R_F2, 63, 0)
    other = J_HOT + (1 << 20)

    def publish() -> None:
        a.movl(R_A0, other)
        a.addi(R_A1, R_A0, 8)
        a.call("jit_publish")

    def flush() -> None:
        a.movl(R_V0, other)
        a.fence()
        a.flushc(R_V0)
        a.fence()

    def inval() -> None:
        a.movl(R_V0, other)
        a.mtlr(R_V0)
        a.inval()
        a.fence()

    def port() -> None:
        a.movl(R_A2, 0x64)
        a.in8_r0_r40()

    for key, f in (("lpub", publish), ("lflu", flush), ("linv", inval), ("lin", port)):
        loads(key, 2048, before=f)

    for key, base, _ in _LINEAR:
        ld = a.ld32_cms if base < 0x01000000 else a.ld32_phys

        def rd(_k: int, ld=ld) -> None:
            ld(R_V0, R_V1)
            a.addi(R_V1, R_V1, 64)

        loop(key, 10, 16, rd, lambda base=base: a.movl(R_V1, base), three=True)


def _bench_end(a, saved, done) -> None:
    from cms_mod_loader import CC_B
    from m68k040_jit import J_HOT
    from m68k_stage2_bus import R_A0, R_A1, R_V0, R_V1, R_V2

    if BENCH_SET == 2:                     # no pointers left behind in the code area
        a.movl(R_V0, J_HOT)
        a.movl(R_V1, J_HOT + (4 << 20) + 64)
        a.addi(R_V2, 63, 0)
        a.label("jbe_clr")
        a.st32_cms(R_V0, R_V2)
        a.addi(R_V0, R_V0, 4)
        a.cmp(R_V0, R_V1)
        a.br_cc(CC_B, "jbe_clr")
        for off in (128 << 10, 1 << 20):   # the lines published by jpub / lpub: publish them empty
            a.movl(R_A0, J_HOT + off)
            a.addi(R_A1, R_A0, 8)
            a.call("jit_publish")
    a.label("jb_never")
    for r in reversed(saved):
        a.pop(r)
    a.pop_lr_ret()
    assert done == set(INDEX), set(INDEX) - done


def _lcg(a, d: int, i: int, mask: int, t: int) -> None:
    """d = (661 i + 299) & mask: every residue once (661 = 1 mod 4, odd increment)."""
    a.addl(d, i, 299)
    for s in (2, 4, 7, 9):                 # 661 = 1 + 4 + 16 + 128 + 512
        a.shli(t, i, s)
        a.add(d, d, t)
    a.and_(d, d, mask)


def _ld8_raw(a, d: int, addr: int) -> None:
    a.lsu((0x40 << 20) | (d << 14) | (16 << 8) | (addr << 2) | 1)


def decode(rows: dict[int, int], mol: dict[str, int]) -> str:
    """mol: the same numbers from the emulator with the TSC counting molecules (BENCH3)."""
    out = []
    for i, (key, text) in enumerate(BENCH):
        if i // 2 not in rows:
            continue
        v = rows[i // 2] >> 16 if i % 2 == 0 else rows[i // 2] & 0xFFFF
        if BENCH_SET == 3:
            m = mol.get(key)
            out.append(f"{key:9s} {'none' if v == 0xFFFF else v:>6}"
                       + (f"  {m:5d} molecules, stall {v - m:5d}" if m else "") + f"  {text}")
            continue
        out.append(f"{key:9s} {'>4095' if v == 0xFFFF else format(v / 16, '.1f'):>8s}  {text}")
    return "\n".join(out)


def decode_profile(rows: dict[str, int], ref: dict[int, tuple[float, ...]]) -> str:
    """The block profile pages (P<k>, X<k>, T<k>, M<k>, TS, XS, NS); ref: guest PC -> (molecules per
    execution, instructions per execution, executions per 68k instruction, fewest molecules of one
    execution) in the emulator, profiling code included there as well."""
    out = ["k  guest PC  executions  cycles/exec  insns/exec  cycles/insn  % of JIT time  emulator mol/exec  stall/exec"
           "  fewest cycles  emulator fewest  % within 32  % 512+ above"]
    for k in "0123456789ABCDEF":
        if "T" + k not in rows or "P" + k not in rows:
            continue
        pc, t, x = rows["P" + k], rows["T" + k], rows.get("X" + k, 0)
        cyc, ins = t >> 16, (t & 0xFFFF) / 16
        share = f"{100 * x * cyc / (rows['TS'] << 8):.1f}" if rows.get("TS") else "?"
        mol, *_, low = ref.get(pc, (None, None))
        out.append(f"{k}  {pc:08X}  {x:10d}  {cyc:11d}  {ins:10.1f}  {cyc / max(ins, 0.1):11.1f}  {share:>13s}  "
                   + (f"{mol:17.0f}  {cyc - mol:10.0f}" if mol is not None else f"{'-':>17s}  {'-':>10s}")
                   + (f"  {m >> 16:13d}  {'-' if low is None else round(low):>15}  {m >> 8 & 255:11d}  {m & 255:12d}" if (m := rows.get("M" + k)) else ""))
    if all(k in rows for k in ("TS", "XS", "NS")):
        ts, xs, ns = rows["TS"] << 8, max(rows["XS"], 1), max(rows["NS"], 1)
        out.append(f"all blocks: {xs} executions, {ts / xs:.0f} cycles/exec, {ns / xs:.2f} insns/exec, "
                   f"{ts / ns:.1f} cycles/insn")
    if "RE" in rows:
        out.append(f"cache probe: {(rows['RE'] >> 16) / 16:.1f} cycles per line before a poll, "
                   f"{(rows['RE'] & 0xFFFF) / 16:.1f} after it")
    return "\n".join(out)


def main(argv: list[str]) -> None:
    ref, mol = {}, {}
    if argv and argv[0] == "--ref":            # lines: PC, then decode_profile's four numbers,
        with open(argv[1]) as f:               # or: = benchmark molecules
            for pc, *v in (ln.split() for ln in f if ln.strip()):
                if pc == "=":
                    mol[v[0]] = int(v[1])
                else:
                    ref[int(pc, 16)] = tuple(map(float, v))
        argv = argv[2:]
    rows = {k: int(v, 16) for k, v in (s.split("=") for s in argv)}
    bench = {int(k, 16): v for k, v in rows.items() if k[0] in "0123456789"}
    if bench:
        print(decode(bench, mol))
    if any(k[0] in "PXTM" for k in rows) or "RE" in rows:
        print(decode_profile(rows, ref))


if __name__ == "__main__":
    main(sys.argv[1:])
