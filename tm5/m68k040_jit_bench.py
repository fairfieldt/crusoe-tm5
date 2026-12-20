#!/usr/bin/env python3
"""Boot-time microbenchmarks of the JIT measurement build ($M68K040_JIT_TIME=1).

`jit_bench` (called from jit_init, before any guest code runs) measures what single operations cost
on this machine.  BENCH lists them; result i is a 16-bit number in BN_<i/2> (even i: upper half), shown on
HUD page 2 as rows labelled with the hex number i/2.  Units: 1/16 TSC cycle per operation.  Except
where the name says "total", the molecules themselves (1 cycle each) are already subtracted: the number
is the extra stall, 0 = none.  FFFF = saturated.

    python3 tm5/m68k040_jit_bench.py 00=00120034 01=...      decode HUD rows
"""

from __future__ import annotations

import sys

# (key, description); the order is the result number
BENCH: list[tuple[str, str]] = [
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
N_BENCH = len(BENCH)
N_WORDS = (N_BENCH + 1) // 2
INDEX = {k: i for i, (k, _) in enumerate(BENCH)}


def emit_jit_bench(a) -> None:
    from types import SimpleNamespace

    from m68k040_jit import (
        BLOCK_PHASES,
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
    from cms_mod_loader import CC_B, CC_BE, CC_E, CC_NE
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

    def finish(key: str, n_log2: int, mol16: int) -> None:
        """V5 = cycles of 2^n_log2 operations -> result minus mol16/16 cycles of molecules."""
        if n_log2 > 4:
            a.shri(R_V5, R_V5, n_log2 - 4)
        elif n_log2 < 4:
            a.shli(R_V5, R_V5, 4 - n_log2)
        if mol16:
            a.addl(R_V5, R_V5, -mol16 & 0xFFFFFFFF)
            ok = a.uid("bnf")
            a.cmpi(R_V5, 0)
            a.br_cc(CC_GE, ok)
            a.addi(R_V5, 63, 0)
            a.label(ok)
        store(key)

    def loop(key: str, n_log2: int, unroll: int, body, setup=None, *, total: bool = False) -> None:
        """Time 2^n_log2 operations, `unroll` per loop iteration (third pass counts)."""
        p, l = a.uid("bnp"), a.uid("bnl")
        loops = (1 << n_log2) // unroll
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
        finish(key, n_log2, 0 if total else (mol * 16 + unroll // 2) // unroll)

    saved = (R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5, R_F0, R_F1, R_F2, R_F3)

    # ------------------------------------------------------------------ random jump chains
    # jb_code(A0 = blocks (2^n), A1 = byte offset of the jump, A2 = byte offset of the entry point,
    #         V0 = log2 of the block size): fill J_HOT with NOPs and link the blocks in the order
    #         i -> (661 i + 299) mod n; the last one returns to jb_back.  -> V5 = cycles, third pass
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
    a.movl(R_V0, J_HOT)
    a.sll(R_V1, R_M0, R_M3)
    a.add(R_V1, R_V1, R_V0)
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
    a.addi(R_T4, R_M0, -1)                 # mask
    a.addi(R_T5, 63, 0)                    # i
    a.mov(R_M4, R_M0)                      # blocks left
    a.label("jbc_link")
    _lcg(a, R_V0, R_T5, R_T4, R_V1)        # V0 = next i
    a.sll(R_V2, R_V0, R_M3)
    a.addl(R_V2, R_V2, J_HOT)
    a.add(R_V2, R_V2, R_M2)                # target
    a.addi(R_M4, R_M4, -1)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jbc_l1")
    a.movl(R_V2, back)
    a.label("jbc_l1")
    a.shri(R_V2, R_V2, 3)
    a.orl(R_V2, R_V2, 0x80000000)
    a.sll(R_V3, R_T5, R_M3)
    a.addl(R_V3, R_V3, J_HOT)
    a.add(R_V3, R_V3, R_M1)
    a.st32_cms(R_V3, R_V2)
    a.addi(R_V3, R_V3, 4)
    a.movl(R_V2, BR1)
    a.st32_cms(R_V3, R_V2)
    a.mov(R_T5, R_V0)
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "jbc_link")
    a.movl(R_A0, J_HOT)
    a.mov(R_A1, R_M5)
    a.call("jit_publish")
    a.addi(R_T0, 63, 3)
    a.label("jb_pass")
    a.addl(R_A0, R_M2, J_HOT)
    a.mtlr(R_A0)
    a.rdcsr1_tsc_lo(R_T2)
    a.ret()

    # ------------------------------------------------------------------ pointer chains
    # jb_ptr_<sp>(A0 = words (2^n), A2 = base): word i (64 bytes apart) points to word next(i)
    for sp in ("c", "g"):
        a.label(f"jb_ptr_{sp}")
        a.addi(R_T4, R_A0, -1)
        a.addi(R_T5, 63, 0)
        a.label(f"jbp_{sp}")
        _lcg(a, R_V0, R_T5, R_T4, R_V1)
        a.shli(R_V2, R_V0, 6)
        a.add(R_V2, R_V2, R_A2)
        a.shli(R_V3, R_T5, 6)
        a.add(R_V3, R_V3, R_A2)
        (a.st32_cms if sp == "c" else a.st32_guest)(R_V3, R_V2)
        a.mov(R_T5, R_V0)
        a.addi(R_A0, R_A0, -1)
        a.cmpi(R_A0, 0)
        a.br_cc(CC_NE, f"jbp_{sp}")
        a.fence()
        a.ret()

    a.label("jb_leaf")
    a.ret()

    # ------------------------------------------------------------------ jit_bench
    a.label("jit_bench")
    a.push_lr(R_LR)
    for r in saved:
        a.push(r)

    for key, n, br, entry, sh in (("j32_0", 512, 0, 0, 6), ("j32_7", 512, 7, 0, 6), ("j256_0", 4096, 0, 0, 6),
                                  ("j256_3", 4096, 3, 0, 6), ("j256_7", 4096, 7, 0, 6),
                                  ("j256_47", 4096, 7, 4, 6), ("j256_31", 1024, 31, 0, 8),
                                  ("j2m_0", 32768, 0, 0, 6), ("j2m_7", 32768, 7, 0, 6)):
        a.movl(R_A0, n)
        a.movl(R_A1, 8 * br)
        a.movl(R_A2, 8 * entry)
        a.addi(R_V0, 63, sh)
        a.call("jb_code")
        finish(key, n.bit_length() - 1, 16 * (br - entry + 1))

    for key, n, sp in (("l32", 512, "c"), ("l256", 4096, "c"), ("l2m", 32768, "c"),
                       ("g32", 512, "g"), ("g256", 4096, "g"), ("g2m", 32768, "g")):
        base = J_HOT if sp == "c" else Q_GUEST_VRAM_PA
        a.movl(R_A0, n)
        a.movl(R_A2, base)
        a.call(f"jb_ptr_{sp}")
        ld = a.ld32_cms if sp == "c" else a.ld32_phys
        loop(key, n.bit_length() - 1, 16, lambda k, ld=ld: ld(R_V0, R_V0),
             lambda base=base: a.movl(R_V0, base))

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


def decode(rows: dict[int, int]) -> str:
    out = []
    for i, (key, text) in enumerate(BENCH):
        if i // 2 not in rows:
            continue
        v = rows[i // 2] >> 16 if i % 2 == 0 else rows[i // 2] & 0xFFFF
        out.append(f"{key:9s} {'>4095' if v == 0xFFFF else format(v / 16, '.1f'):>8s}  {text}")
    return "\n".join(out)


if __name__ == "__main__":
    print(decode({int(k, 16): int(v, 16) for k, v in (s.split("=") for s in sys.argv[1:])}))
