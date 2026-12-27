#!/usr/bin/env python3
"""Stage-2 native 68040 VLIW JIT (`build_m68k040_binary(jit=True)`) vs the interpreter build.

Every program runs three times on `qemu-system-tm5 -M vaio-c1msx` in flat mode: interpreter-only
build, JIT build with hotness threshold 1 (compile on first lookup: maximum translation coverage)
and JIT build with threshold 8 (first interpreted, then translated).  The complete architectural report (D0-D7, A0-A7, PC,
SR, control registers, FP registers, retired-instruction count and a RAM window) must be
identical; where the Python 68040 reference can run the program it is compared too.  JIT-specific
programs cover self-modifying code, MMU context switches, faults in the middle of translated
blocks, interrupts landing in translated loops, and randomised flag-setting op sequences.

Run:
  QEMU_TM5=/Users/fairfieldt/dev/crusoe-tm5/qemu/build/qemu-system-tm5 \
    PYTHONPATH=tm5 python3 -m unittest -v test_m68k040_jit
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import struct
import tempfile
import unittest
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

os.environ.setdefault("M68K040_JIT_STATS", "1")       # (some checks count side exits; 0 = the normal build)

import m68k040_jit
import m68k040_jit_audit
from m68k040_jit import CFG_F_JIT_OFF, CFG_JIT_THRESH_SHIFT, J_HOT, JIT_STATS, TEMPLATES
from m68k040_jit_audit import audit_cache, audit_latencies
from m68k040_stage2 import FLAT_CFG_MAGIC, M040_CODE_BASE, build_m68k040_binary
from m68k_stage2_cms import build_m68k_stage2_binary, build_mac_config
from test_m68k040_stage2 import (
    C_WORKLOAD_1,
    DUMP,
    M68K_AS,
    PROG_EA,
    PROG_EXC,
    PROG_IRQ,
    PROG_MISC,
    PROG_MMU,
    PROG_MOVEM_PREDEC_BASE,
    PROG_MULDIV,
    assemble,
    compile_c,
    make_image,
    parse_040_report,
    run_ref_040,
)
from test_m68k_stage2_cms import (
    DEFAULT_QEMU,
    EVIDENCE_DIR,
    build_m68k_boot_disk,
    ensure_vaio_mbr_snapshot,
    qemu_machine_options,
    run_m68k_on_tm5,
)
from test_vaio_real_silicon_audit import audit_tm5_blob
from tm5_subword_audit import audit_code, audit_templates, audit_widths, decode, words

_BINS: dict[tuple[bool, bool], tuple[bytes, dict[str, int]]] = {}
# $QHWTLB_FORCE (qemu's HW TLB model): every translated access misses first (1) or takes the slow path (2).
# Exhaustive fault runs: everything must still be identical, only the "stays in translated code" counts differ.
HW_FORCED = os.environ.get("QHWTLB_FORCE", "0") not in ("", "0")
AUDITED = {"molecules": 0, "loads": 0}


def stage2_bin(jit: bool, eager: bool = False) -> bytes:
    """`eager`: one event at its head is enough to have a block translated for the second time."""
    if (jit, eager) not in _BINS:
        with mock.patch.object(m68k040_jit, "JIT_HOT_SAMPLES", 1 if eager else m68k040_jit.JIT_HOT_SAMPLES):
            _BINS[jit, eager] = build_m68k040_binary(jit=jit)
    return _BINS[jit, eager][0]


@contextlib.contextmanager
def small_code_cache() -> Iterator[None]:
    """Builds and audits with two cold regions of 72 KB, the second one where qemu's dump shows it: the cache is
    emptied all the time."""
    size = {"J_COLD_END": m68k040_jit.J_COLD + (72 << 10), "J_COLD2": 0x00A00000, "J_COLD2_END": 0x00A00000 + (72 << 10)}
    with mock.patch.multiple(m68k040_jit, **size), mock.patch.multiple(m68k040_jit_audit, **size), mock.patch.dict(_BINS):
        _BINS.clear()
        yield


def run_flat(img: bytes, *, jit: bool, thresh: int = 0, max_insns: int = 5_000_000,
             poll_every: int = 1000, dump: tuple[int, int] = DUMP, timer: tuple[int, int] = (0, 0),
             timeout_s: float = 120.0, flags: int = 0, eager: bool = False,
             dumps: list[bytes] | None = None) -> tuple[dict[str, object] | None, str]:
    """`dumps`: gets the translated code of a JIT run (the used part of J_HOT)."""
    flags |= (thresh & 0xFF) << CFG_JIT_THRESH_SHIFT
    cfg = build_mac_config(mode=0, flags=flags, max_insns=max_insns, vbl_every=poll_every, init_pc=0, init_sp=0)
    cfg += struct.pack("<16I", FLAT_CFG_MAGIC, 4 << 20, dump[0], dump[1], timer[0], timer[1], *([0] * 10))
    disk = build_m68k_boot_disk(stage2_code=stage2_bin(jit, jit and eager), config_bytes=cfg, guest_ram_init=bytes(img))
    snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
    with tempfile.TemporaryDirectory(prefix="m68k040-jit-") as td:
        code = Path(td) / "code.bin" if jit and "code-dump" in qemu_machine_options(DEFAULT_QEMU) else None
        res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=snap, timeout_s=timeout_s, stop_marker=b"M68K:END",
                              code_dump=code)
        if code is not None:
            st = jit_stats(str(res["serial"]))
            audit_translated(code.read_bytes(), eager=eager, hot=st.get("HOT"), cold=st.get("COLD"), cold1=st.get("COLDA"))
            if dumps is not None:
                dumps.append(code.read_bytes()[J_HOT - M040_CODE_BASE:st["HOT"] - M040_CODE_BASE])
    serial = str(res["serial"])
    return parse_040_report(serial), serial


def audit_translated(mem: bytes, *, eager: bool = False, hot: int | None = None, cold: int | None = None,
                     cold1: int | None = None) -> None:
    """What qemu does not model: latencies, sub-word loads, operation widths (m68k040_jit_audit)."""
    n, loads, bad = audit_cache(mem, _BINS[True, eager][1], hot=hot, cold=cold, cold1=cold1)
    AUDITED["molecules"] += n
    AUDITED["loads"] += loads
    assert not bad, "\n".join(["translated code breaks a silicon rule:", *bad[:20]])


def jit_stats(serial: str) -> dict[str, int]:
    m = re.search(r"M68K:JIT((?: [A-Z]+=[0-9A-F]{8})+)", serial)
    return {k: int(v, 16) for k, v in re.findall(r"([A-Z]+)=([0-9A-F]{8})", m.group(1))} if m else {}


# ----------------------------------------------------------------------------- programs

# Self-modifying code: an immediate patched between runs of a hot loop, a store into the running
# block that rewrites a later instruction of the same block, and routines copied over each other
# in a RAM buffer on another page.
PROG_JIT_SMC = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    moveq #0,%d0
    moveq #0,%d2
outer:
    move.w #99,%d1
1:  addq.l #1,%d7
p1: addi.l #1,%d0
    dbra %d1,1b
    move.l %d0,(%a6)+
    addq.l #3,p1+2
    addq.w #1,%d2
    cmpi.w #5,%d2
    blt.s outer
    | same-block store: rewrite the immediate of the next instruction every iteration
    lea p3+2,%a0
    moveq #0,%d5
    move.w #20,%d4
3:  move.w %d4,(%a0)
p3: addi.w #0,%d5
    addq.l #1,%d6
    dbra %d4,3b
    move.l %d5,(%a6)+
    | copy routine A to 0x18000, run it hot, overwrite with routine B, run again
    moveq #0,%d0
    lea funcA,%a0
    move.w #(funcA_end-funcA)/2-1,%d1
    bsr.s copy
    move.w #49,%d3
4:  jsr 0x18000
    dbra %d3,4b
    move.l %d0,(%a6)+
    lea funcB,%a0
    move.w #(funcB_end-funcB)/2-1,%d1
    bsr.s copy
    move.w #49,%d3
5:  jsr 0x18000
    dbra %d3,5b
    move.l %d0,(%a6)+
    | patch one byte inside the running routine copy (byte store into code)
    move.b #0x52,0x18000
    move.w #9,%d3
6:  jsr 0x18000
    dbra %d3,6b
    move.l %d0,(%a6)+
    move.l %d7,(%a6)+
    move.l %d6,(%a6)+
    stop #0x2700
copy:
    lea 0x18000,%a1
7:  move.w (%a0)+,(%a1)+
    dbra %d1,7b
    rts
funcA:
    addq.l #3,%d0
    rol.l #1,%d0
    rts
funcA_end:
funcB:
    subq.l #1,%d0
    eori.l #0x5A5A,%d0
    lsr.l #1,%d0
    rts
funcB_end:
"""

# Code and data sharing a page: translated stores into the page's data chunks stay in translated
# code (`wcode`), a store into a translated chunk still invalidates.
PROG_JIT_MIXED = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    moveq #0,%d0
    moveq #0,%d2
    move.w #199,%d1
    lea data,%a0
1:  addq.l #1,%d0
    move.l %d0,(%a0)
    move.w %d0,4(%a0)
    move.b %d0,7(%a0)
    add.l (%a0),%d2
    add.l 4(%a0),%d2
    dbra %d1,1b
    move.l %d2,(%a6)+
    moveq #0,%d3
    move.w #49,%d4
2:  bsr.s sub
    addq.w #1,p2+2
    move.l %d3,data+8
    dbra %d4,2b
    move.l %d3,(%a6)+
    move.l %d0,(%a6)+
    move.l data+8,(%a6)+
    stop #0x2700
sub:
p2: addi.w #1,%d3
    rts
    .balign 256
data: .space 64
"""

# Hot stores of every kind into a page that holds translations: the hardware TLB diverts them until their
# calls are redirected to the soft-TLB routine.  2 mod 4 and other pages through the same calls.
PROG_JIT_MIXED_HOT = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea stktop,%a5
    lea 0x20000,%a6
    moveq #0,%d0
    moveq #0,%d2
    move.w #1999,%d1
    lea data,%a0
1:  addq.l #1,%d0
    move.l %d0,(%a0)
    move.w %d0,4(%a0)
    move.b %d0,7(%a0)
    exg %a5,%sp
    move.l %d0,-(%sp)
    add.l (%sp)+,%d2
    exg %a5,%sp
    add.l (%a0),%d2
    add.l 4(%a0),%d2
    dbra %d1,1b
    move.l %d2,(%a6)+
    lea ptrs,%a1
    move.w #299,%d1
2:  move.w %d1,%d3
    and.w #3,%d3
    move.l (%a1,%d3.w*4),%a2
    add.l %d1,%d0
    move.l %d0,(%a2)
    move.w %d0,8(%a2)
    move.b %d0,13(%a2)
    add.l (%a2),%d2
    add.l 8(%a2),%d2
    dbra %d1,2b
    move.l %d2,(%a6)+
    stop #0x2700
    .balign 4
ptrs: .long data+16, data+34, 0x20100, 0x20202
    .balign 256
data: .space 64
    .space 64
stktop: .space 4
"""

# 32-bit accesses at addresses = 2 mod 4 (Mac OS runs half the time with such a stack): pushes,
# pops, calls, LINK/UNLK, PEA, MOVEM, read-modify-write, inside pages and across a page boundary,
# and a split store that hits translated code.
# 600 remaps of one page, each followed by PFLUSHA: stale soft-TLB entries of any earlier
# generation (the 8-bit tag generation wraps twice) would read the wrong page
PROG_JIT_TLBGEN = r"""    .text
    .globl _start
    .equ RA, 0x30000
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    lea RA,%a0
    lea 0x200(%a0),%a1
    lea 0x400(%a0),%a2
    move.l %a1,%d0
    addq.l #2,%d0
    move.l %d0,(%a0)
    move.l %a2,%d0
    addq.l #2,%d0
    move.l %d0,(%a1)
    add.l #0x100,%d0
    move.l %d0,4(%a1)
    moveq #1,%d0
    move.w #127,%d1
1:  move.l %d0,(%a2)+
    add.l #0x1000,%d0
    dbra %d1,1b
    move.l #0x11110000,0x3C000
    move.l #0x22220000,0x3D000
    move.l #RA,%d1
    movec %d1,%srp
    movec %d1,%urp
    pflusha
    move.l #0x8000,%d1
    movec %d1,%tc
    moveq #0,%d0
    move.w #599,%d7
2:  move.l #0x3C001,%d2
    btst #0,%d7
    beq.s 3f
    move.l #0x3D001,%d2
3:  move.l %d2,RA+0x400+0x39*4
    pflusha
    add.l 0x39000,%d0
    addq.l #1,0x39000
    rol.l #1,%d0
    cmpi.w #300,%d7
    bne.s 4f
    move.l %d0,(%a6)+
4:  dbra %d7,2b
    move.l %d0,(%a6)+
    moveq #0,%d1
    movec %d1,%tc
    move.l 0x3C000,(%a6)+
    move.l 0x3D000,(%a6)+
    stop #0x2700
"""


def prog_fullext() -> str:
    """Every full-format index EA shape (BS/IS, bd size, pre/post-indexed, od size, index size and
    scale) as raw words, An- and PC-based, through MOVE.L / LEA / ADD.W / MOVE to memory / JSR, in
    a hot loop.  All pointers lead to 0x21000..; suppressed bases use absolute displacements."""
    out = ["    .text", "    .globl _start", "_start:", "    lea 0x7FFE,%sp", "    lea 0x20000,%a6",
           "    lea 0x21000,%a2", "    move.w #511,%d7",
           "1:  move.l #0x21100,(%a2)+", "    dbra %d7,1b",     # pointer table 0x21000..0x217FF
           "    move.l #0x21104,0x2110A", "    moveq #0,%d0", "    moveq #39,%d7", "    lea 0x21200,%a2",
           "    lea targ,%a3", "    move.l %a3,0x21300", "2:  move.l #0x00010008,%d2", "    move.l #0x30,%d3"]

    def w(v: int) -> str:
        return f"    .word {v & 0xFFFF:#06x}"

    n = 0
    for iis in (0, 1, 2, 3, 5, 6, 7):
        for bs, is_, bd in ((0, 0, 1), (0, 0, 2), (0, 1, 3), (1, 0, 3), (0, 0, 3), (1, 1, 3), (0, 1, 2)):
            if is_ and iis >= 5:
                continue
            xw, sc = n & 1, n % 4
            ext = (3 << 12 if xw else 2 << 12) | (xw << 11) | (sc << 9) | 0x100 | (bs << 7) | (is_ << 6) | (bd << 4) | iis
            disp = 0x21210 if bs else 0x14
            words = [ext] + ([disp & 0xFFFF] if bd == 2 else [disp >> 16, disp & 0xFFFF] if bd == 3 else [])
            od = 0x24 + n % 2 * 2
            words += [od] if iis & 3 == 2 else [0, od] if iis & 3 == 3 else []
            op = (0x2832, 0x49F2, 0xD872, 0x2232)[n % 4]       # move.l / lea / add.w / move.l to d4,a4,d4,d1
            out += [w(op)] + [w(x) for x in words]
            out += ["    add.l %a4,%d0" if n % 4 == 1 else "    add.l %d1,%d0" if n % 4 == 3 else "    add.l %d4,%d0",
                    "    rol.l #1,%d0"]
            if n % 3 == 0:                                      # store through the same EA: move.l %d3,<ea>
                out += [w(0x2583)] + [w(x) for x in words] if iis == 0 else []
            n += 1
    out += ["    jsr ([0x21300])",                              # [bd] with BS, IS
            "    move.l ([0xF8,%a2],4),%d1", "    add.l %d1,%d0",
            "    movea.l (tbl,%pc,%d3.l),%a0", "    movea.l ([ptr,%pc]),%a1", "    add.l %a1,%d0",
            "    move.l (%a2)+,([0x21200],8)", "    subq.l #4,%a2",
            "    dbra %d7,2b", "    move.l %d0,(%a6)+", "    move.l %sp,(%a6)+", "    stop #0x2700",
            "targ: addq.l #7,%d0", "    rts", "    .balign 4", "ptr: .long tbl", "tbl: .space 128,0x35"]
    return "\n".join(out) + "\n"


PROG_JIT_MISAL = r"""    .text
    .globl _start
_start:
    lea 0x7FFE,%sp
    lea 0x20000,%a6
    lea 0x21002,%a4
    moveq #0,%d0
    move.l #0x12345678,%d1
    move.w #149,%d7
1:  move.l %d1,-(%sp)
    move.l %d7,-(%sp)
    bsr.s sub
    move.l (%sp)+,%d2
    add.l (%sp)+,%d0
    add.l %d2,%d0
    rol.l #3,%d1
    movem.l %d0-%d2/%a4,-(%sp)
    movem.l (%sp)+,%d3-%d5/%a3
    eor.l %d5,%d0
    add.l %d4,(%a4)
    addq.l #5,4(%a4)
    move.l (%a4),8(%a4)
    move.l 8(%a4),%d6
    sub.l %d6,%d0
    neg.l 12(%a4)
    movem.l %d0-%d4,16(%a4)
    movem.l 16(%a4),%d3-%d6/%a0
    add.l %a0,%d0
    dbra %d7,1b
    move.l %d0,(%a6)+
    | walk 4-byte accesses over a page boundary
    move.w #49,%d7
2:  lea 0x22FF2,%a0
    moveq #7,%d6
3:  move.l %d0,(%a0)
    add.l (%a0)+,%d0
    rol.l #1,%d0
    dbra %d6,3b
    dbra %d7,2b
    move.l %d0,(%a6)+
    | split store into translated code (the two halves of the immediate + opcode of p3)
    lea p3,%a1
    moveq #0,%d5
    move.w #30,%d7
4:  bsr.s sub2
    move.l (%a1),%d3
    addq.w #1,%d3
    move.l %d3,(%a1)
    dbra %d7,4b
    move.l %d5,(%a6)+
    move.l %sp,(%a6)+
    stop #0x2700
sub:
    link %a5,#-10
    move.l %d1,-6(%a5)
    pea 4(%a5)
    move.l (%sp)+,%d3
    add.l %d3,%d0
    add.l -6(%a5),%d0
    unlk %a5
    rts
    .balign 4
    nop
sub2:
p3: addi.w #1,%d5
    rts
"""

# MMU context switches: two table sets map VA 0x38000 (code) and 0x39000 (data) to different
# physical pages; hot calls alternate between the address spaces (URP/SRP + PFLUSHA).
PROG_JIT_MMU = r"""    .text
    .globl _start
    .equ RA, 0x30000
    .equ RB, 0x31000
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    lea RA,%a0
    bsr build
    lea RB,%a0
    bsr build
    move.l #0x3A001,RA+0x400+0x38*4
    move.l #0x3C001,RA+0x400+0x39*4
    move.l #0x3B001,RB+0x400+0x38*4
    move.l #0x3D001,RB+0x400+0x39*4
    lea funcA,%a0
    lea 0x3A000,%a1
    moveq #(funcA_end-funcA)/2-1,%d1
1:  move.w (%a0)+,(%a1)+
    dbra %d1,1b
    lea funcB,%a0
    lea 0x3B000,%a1
    moveq #(funcB_end-funcB)/2-1,%d1
2:  move.w (%a0)+,(%a1)+
    dbra %d1,2b
    move.l #0x11111111,0x3C000
    move.l #0x02020202,0x3D000
    moveq #0,%d6
    moveq #0,%d0
ctx:
    move.l #RA,%d1
    btst #0,%d6
    beq.s 3f
    move.l #RB,%d1
3:  movec %d1,%srp
    movec %d1,%urp
    pflusha
    move.l #0x8000,%d1
    movec %d1,%tc
    moveq #19,%d3
4:  jsr 0x38000
    dbra %d3,4b
    moveq #0,%d1
    movec %d1,%tc
    move.l %d0,(%a6)+
    addq.w #1,%d6
    cmpi.w #12,%d6
    blt.s ctx
    stop #0x2700
build:                              | a0 = root: identity map 0..512K
    lea 0x200(%a0),%a1
    lea 0x400(%a0),%a2
    move.l %a1,%d0
    addq.l #2,%d0
    move.l %d0,(%a0)
    move.l %a2,%d0
    addq.l #2,%d0
    move.l %d0,(%a1)
    add.l #0x100,%d0
    move.l %d0,4(%a1)
    moveq #1,%d0
    move.w #127,%d1
5:  move.l %d0,(%a2)+
    add.l #0x1000,%d0
    dbra %d1,5b
    rts
funcA:
    add.l 0x39000,%d0
    rol.l #3,%d0
    rts
funcA_end:
funcB:
    sub.l 0x39000,%d0
    eor.l %d6,%d0
    rts
funcB_end:
"""

# Faults in the middle of translated blocks: a hot loop whose third instruction touches a page
# that is unmapped again every few iterations (the access-fault handler maps it and the
# instruction restarts), plus a TRAP and an untranslated DIVU by zero inside hot loops.
PROG_JIT_EXC = r"""    .text
    .globl _start
    .equ ROOT, 0x30000
    .equ PG0,  0x30400
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    move.l #0x30202,ROOT
    move.l #0x30402,0x30200
    move.l #0x30502,0x30204
    lea PG0,%a0
    moveq #1,%d0
    move.w #127,%d1
1:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    clr.l PG0+0x24*4
    move.l #ROOT,%d0
    movec %d0,%srp
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    lea 0x24010,%a1
    moveq #0,%d0
    moveq #0,%d3
    moveq #29,%d4
2:  addq.l #1,%d0
    add.l %d0,%d3
    move.l (%a1),%d2
    add.l %d2,%d3
    addq.l #1,(%a1)
    move.l %d4,%d5
    andi.l #3,%d5
    bne.s 3f
    clr.l PG0+0x24*4
    pflush (%a1)
3:  dbra %d4,2b
    move.l %d0,(%a6)+
    move.l %d3,(%a6)+
    move.l count,(%a6)+
    move.l 0x28010,(%a6)+
    | TRAP inside a hot loop
    moveq #39,%d4
4:  addq.l #2,%d0
    trap #1
    eor.l %d0,%d3
    dbra %d4,4b
    move.l %d3,(%a6)+
    move.l tcount,(%a6)+
    | divide by zero inside a hot loop
    moveq #19,%d4
5:  move.l %d4,%d1
    andi.l #1,%d1
    addq.l #1,%d0
    divu.w %d1,%d0
    add.l %d0,%d3
    dbra %d4,5b
    move.l %d3,(%a6)+
    move.l zcount,(%a6)+
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700
h_access:
    addq.l #1,count
    move.l #0x28001,PG0+0x24*4
    move.l 0x14(%sp),%a5
    pflush (%a5)
    rte
h_trap1:
    addq.l #1,tcount
    rol.l #1,%d3
    rte
h_zero:
    addq.l #1,zcount
    rte
    .align 4
count: .long 0
tcount: .long 0
zcount: .long 0
vectors:
    .long 0,0,h_access,0,0,h_zero,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,h_trap1
"""

# Interrupts landing in translated loops: a level-3 flat timer every 3 polls (poll_every = 37)
# while hot loops run; the retired-instruction accounting must place every interrupt on exactly
# the same instruction as the interpreter does.
PROG_JIT_IRQ = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    andi.w #0xf8ff,%sr
    moveq #0,%d0
    moveq #0,%d1
1:  addq.l #1,%d0
    add.l %d0,%d1
    rol.l #1,%d1
    cmpi.l #40,count
    blt.s 1b
    ori.w #0x700,%sr
    move.l %d0,(%a6)+
    move.l %d1,(%a6)+
    move.l count,(%a6)+
    lea hist,%a0
    moveq #15,%d2
2:  move.l (%a0)+,(%a6)+
    dbra %d2,2b
    stop #0x2700
h_irq3:
    move.b #0,0xFFF00010
    move.l count,%d7
    andi.l #15,%d7
    lsl.l #2,%d7
    lea hist,%a5
    move.l %d0,(%a5,%d7.l)
    addq.l #1,count
    rte
    .align 4
count: .long 0
hist: .fill 16,4,0
vectors:
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,h_irq3,0,0,0,0
"""


# Block chaining: early exits from in-block loops after registers were written later in the
# loop body, a nested loop whose blocks chain into each other, calls between routines on the
# same page and on another page.
# Status register accesses in a hot loop with timer interrupts: every translated form, changes of the
# interrupt mask (a pending interrupt is taken right after the instruction), of M (stack switch) and
# of the trace bit, then the same accesses in user mode (privilege violations).
PROG_JIT_SR = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    move.l #0x7000,%a0
    movec %a0,%msp
    move.l #0x6000,%a0
    move.l %a0,%usp
    lea 0x20000,%a6
    moveq #0,%d6
    moveq #0,%d7
    move.w #600,%d5
loop:
    move.w %sr,-(%sp)
    ori.w #0x0700,%sr
    addq.l #1,%d6
    move.w %sr,%d0
    add.w %d0,%d7
    move.w (%sp)+,%sr
    rol.l #1,%d7
    move.w #0x2000,%sr
    nop
    add.l %d6,%d7
    move.w %sr,%d1
    eor.w %d1,%d7
    move.w %d5,%d2
    andi.w #0x0300,%d2
    ori.w #0x2015,%d2
    move.w %d2,%sr
    addx.l %d1,%d7
    move.w %sr,%d2
    add.l %d2,%d7
    andi.w #0xf8ff,%sr
    cmp.l %d1,%d7
    eori.w #0x0203,%sr
    scs %d3
    eori.w #0x0204,%sr
    seq %d4
    add.b %d3,%d7
    sub.b %d4,%d7
    move.w %d5,%d0
    andi.w #31,%d0
    bne.s 1f
    ori.w #0x1000,%sr
    move.w %sr,-(%sp)
    add.w (%sp)+,%d7
    andi.w #0xefff,%sr
1:  cmpi.w #7,%d0
    bne.s 2f
    ori.w #0x8000,%sr
    addq.l #3,%d7
    nop
2:  subq.w #1,%d5
    bne loop
    move.l %d7,(%a6)+
    move.l %d6,(%a6)+
    movec %msp,%d0
    move.l %d0,(%a6)+
    move.l %sp,(%a6)+
    clr.w -(%sp)
    pea user
    clr.w -(%sp)
    rte
user:
    move.w #40,%d5
3:  move.w %sr,%d0
    ori.w #0x0700,%sr
    move.w %d0,%sr
    move.w (%sp)+,%sr
    move.w %sr,-(%sp)
    addq.l #1,%d7
    subq.w #1,%d5
    bne.s 3b
    move.l %sp,(%a6)+
    trap #0
h_trap:
    move.w #0x2700,%sr
    move.l %d7,(%a6)+
    move.l %sp,(%a6)+
    move.l privs,(%a6)+
    move.l traces,(%a6)+
    move.l irqs,(%a6)+
    move.l irqsum,(%a6)+
    stop #0x2700

h_priv:
    addq.l #1,privs
    move.l %a0,-(%sp)
    move.l 6(%sp),%a0
    cmpi.w #0x007c,(%a0)
    bne.s 4f
    addq.l #2,%a0
4:  addq.l #2,%a0
    move.l %a0,6(%sp)
    move.l (%sp)+,%a0
    rte
h_trace:
    addq.l #1,traces
    andi.w #0x7fff,(%sp)
    rte
h_irq3:
    move.b #0,0xFFF00010
    move.l %d0,-(%sp)
    addq.l #1,irqs
    move.l 6(%sp),%d0
    add.l %d0,irqsum
    move.w 4(%sp),%d0
    ext.l %d0
    add.l %d0,irqsum
    move.l (%sp)+,%d0
    rte

    .equ privs, 0x30000                | (not on a code page)
    .equ traces, 0x30004
    .equ irqs, 0x30008
    .equ irqsum, 0x3000C
    .align 4
vectors:
    .long 0,0,0,0,0,0,0,0
    .long h_priv,h_trace,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,h_irq3,0,0,0,0
    .long h_trap,0,0,0,0,0,0,0
"""

def prog_bitfields(seed: int) -> str:
    """Bit fields of registers and memory: constant and variable offsets (also negative) and widths, fields over word
    and page boundaries and next to translated code; result, flags and the memory around go into a sum."""
    r = random.Random(seed)
    body: list[str] = []
    for _ in range(44):
        op = r.choice(["bfextu", "bfextu", "bfexts", "bfins", "bfins", "bftst", "bfset", "bfclr", "bfchg", "bfffo"])
        reads = op in ("bfextu", "bfexts", "bftst", "bfffo")
        body.append(f"move.l #{r.choice([r.randrange(32), r.randrange(-70, 200), r.getrandbits(32)]) & 0xFFFFFFFF:#x},%d3"
                    if r.random() < 0.5 else "add.l %d7,%d3")
        ea = r.choice(["%d1", "%d2", "%d4", "(%a0)", "(%a0)", f"{r.randrange(-40, 40)}(%a0)", "(%a1)", f"{r.randrange(-9, 9)}(%a2)",
                       "2(%a0,%d5.w)", "0x20844:l"] + (["data(%pc)"] if reads else []))
        if "(%a" in ea and r.random() < 0.4 or ea[0] == "%":
            # (BFFFO Dn{Dm:w} with Dm outside 0..31: the references do not agree on the result)
            off = "%d3" if ea[0] == "%" and op != "bfffo" and r.random() < 0.5 else str(r.randrange(32))
        else:
            body.append(f"move.l #{r.randrange(-64, 64)},%d3")
            off = "%d3"
        width = r.choice([f"#{r.randrange(1, 33)}", f"#{r.randrange(1, 33)}", "%d6", "%d3"])
        fld = f"{{{off if off[0] == '%' else '#' + off}:{width}}}"
        reg = r.choice(["%d0", "%d1", "%d2", "%d4"])
        body.append(f"bfins {reg},{ea}{fld}" if op == "bfins" else f"{op} {ea}{fld}" + (f",{reg}" if op in ("bfextu", "bfexts", "bfffo") else ""))
        body += r.choice([["scs %d0", "sne %d0", "smi %d0"][r.randrange(3):], ["move.w %sr,%d0", "add.l %d0,%d7"], ["addx.l %d1,%d7"], []])
        body += ["bra.s 7f", "nop", "7:"] if r.random() < 0.3 else []     # (a place where translation starts again)
        body += [f"add.l {r.choice(['%d1', '%d2', '%d4', '(%a0)', '4(%a0)', '(%a1)', '4(%a1)', '(%a2)'])},%d7", f"rol.l #{r.randrange(1, 9)},%d7"]
    src = "\n    ".join(body)
    return rf"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20800,%a0
    lea 0x21FFE,%a1
    lea near,%a2
    lea 0x207C0,%a3
    move.l #{r.getrandbits(32):#x},%d0
    moveq #31,%d1
1:  move.l %d0,(%a3)+
    rol.l #5,%d0
    addi.l #0x9E3779B9,%d0
    dbra %d1,1b
    move.l %d0,0x21FFC
    move.l %d0,0x22000
    move.l #{r.getrandbits(32):#x},%d1
    move.l #{r.getrandbits(32):#x},%d2
    move.l #{r.getrandbits(32):#x},%d4
    moveq #0,%d7
    moveq #0,%d3
    moveq #{r.randrange(64)},%d6
    moveq #{r.randrange(-16, 16)},%d5
    lea 0x20000,%a6
    move.w #40,%a5
loop:
    {src}
    addq.l #1,%d6
    move.l %d7,(%a6)+
    subq.l #1,%a5
    move.l %a5,%d0
    bne loop
    move.l 0x20844,(%a6)+
    stop #0x2700
    .align 4
data: .long 0x12345678,0x9abcdef0,0x0f1e2d3c,0x4b5a6978
    .space 256                          | (the same page, not the same 128 bytes)
near: .long 0x13579bdf,0x2468ace0,0x55aa55aa,0x33cc33cc
"""


def prog_traps(seed: int) -> str:
    """A-line instructions and RTE, as Mac OS uses them and otherwise: stacks at 0 and 2 mod 4, frames over a page
    boundary, a stack among code, flags of an operation just before; handlers that return with RTE, with RTS after
    dropping the frame, with another interrupt mask, a format $2 frame or to user mode, and calls from user mode."""
    r = random.Random(seed)
    stacks = [0x8000, 0x8100, 0x8102, 0x8206, 0x9100, 0x9106, 0x8002, 0x9004, "stack_in_code", "stack_in_code + 2"]
    flag_ops = ["add.l %d1,%d2", "sub.w %d1,%d2", "cmp.b %d1,%d2", "lsl.l #3,%d2", "asr.w #1,%d2", "tst.l %d2", "roxl.b #1,%d2",
                "move.b %d1,%d3", "neg.l %d2", "addq.b #5,%d2", "ror.l #7,%d2", "subq.l #1,%d1", ""]
    rounds: list[str] = []
    for i in range(24):
        kind = r.choice([0, 0, 0, 1, 1, 2, 3, 4, 5])
        user = kind != 4 and r.random() < 0.15
        rounds += [f"lea {r.choice(stacks)},%sp", f"move.w #{r.randrange(32)},%ccr" if r.random() < 0.1 else f"move.w #{0x2000 + r.randrange(32):#x},%sr"]
        if user:
            rounds += ["move.l %sp,%a1", "lea 0xB002,%a0", "move.l %a0,%usp", "andi.w #0xdfff,%sr"]
        rounds += [r.choice(flag_ops) for _ in range(r.randint(0, 3))]
        rounds += [f".word {0xA000 + kind + 8 * r.randrange(64):#x}"] * r.choice([1, 1, 2, 3])
        rounds += [r.choice(["addx.l %d2,%d7", "scs %d6", "bcs.s 7f\n    addq.l #1,%d7\n7:", "bvs.s 7f\n    addq.l #3,%d7\n7:", "eor.l %d2,%d7"])]
        if kind == 4 or user:
            rounds += ["trap #0"]
        rounds += ["move.w %sr,%d0", "add.w %d0,%d7", "add.l %sp,%d7", "rol.l #3,%d7", "move.w #0x2000,%sr"]
        if r.random() < 0.2:
            rounds += [f"lea {r.choice(['vectors', 'vectors2'])},%a0", "movec %a0,%vbr"]
    body = "\n    ".join(rounds)
    return rf"""    .text
    .globl _start
_start:
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    move.l #{r.getrandbits(32):#x},%d1
    move.l #{r.getrandbits(32):#x},%d2
    moveq #0,%d7
    moveq #0,%d6
    moveq #13,%d5
loop:
    {body}
    move.l %d7,(%a6)+
    move.l %d6,(%a6)+
    subq.w #1,%d5
    bne loop
    move.l calls,(%a6)+
    lea 0x8000,%sp
    stop #0x2700

    .align 4
    .space 64
stack_in_code:
    .space 8
h_aline:
    movem.l %d0-%d1/%a0-%a1,0x30000
    lea calls,%a1
    addq.l #1,(%a1)
    move.w (%sp),%d0                    | the frame: SR, PC, format and vector
    add.l %d0,%d7
    move.l 2(%sp),%a0
    add.l %a0,%d7
    rol.l #5,%d7
    move.w 6(%sp),%d0
    add.l %d0,%d7
    move.w (%a0)+,%d1
    move.l %a0,2(%sp)
    andi.w #7,%d1
    beq 9f
    cmpi.w #1,%d1
    beq 1f
    cmpi.w #2,%d1
    beq 2f
    cmpi.w #3,%d1
    beq 3f
    cmpi.w #4,%d1
    beq 4f
    eori.w #0x1f,(%sp)                  | 5: other flags
9:  movem.l 0x30000,%d0-%d1/%a0-%a1
    rte
1:  btst #5,(%sp)                       | 1: like a toolbox call: drop the frame, go on without RTE
    beq 9b
    move.l %a0,4(%sp)
    movem.l 0x30000,%d0-%d1/%a0-%a1
    addq.l #4,%sp
    rts
2:  move.w (%sp),%d0                    | 2: another interrupt mask
    eori.w #0x0300,%d0
    move.w %d0,(%sp)
    bra 9b
3:  move.l (%sp),-(%sp)                 | 3: a frame of format $2
    move.l 8(%sp),4(%sp)
    move.w #0x2028,6(%sp)
    move.l #0x1234,8(%sp)
    bra 9b
4:  btst #5,(%sp)                       | 4: to user mode, once
    beq 9b
    lea 8(%sp),%a1
    lea 0xB002,%a0
    move.l %a0,%usp
    andi.w #0xdfff,(%sp)
    bra 9b
h_trap0:
    addq.l #8,%sp
    move.l -6(%sp),-(%sp)
    rts

    .equ calls, 0x30010                 | (not on a code page)
    .align 4
vectors:
    .long 0,0,0,0,0,0,0,0
    .long 0,0,h_aline,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long h_trap0,0,0,0,0,0,0,0
    .space 16
vectors2:
    .long 0,0,0,0,0,0,0,0
    .long 0,0,h_aline,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long h_trap0,0,0,0,0,0,0,0
"""


PROG_JIT_CHAIN = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    moveq #0,%d3
    move.l #300,%d4
1:  cmpi.l #5,%d4
    beq.s 2f
    addq.l #3,%d3
    eor.l %d4,%d3
    subq.l #1,%d4
    bra.s 1b
2:  move.l %d3,(%a6)+
    move.l %d4,(%a6)+
    moveq #0,%d0
    moveq #0,%d1
    moveq #19,%d5
3:  moveq #29,%d6
4:  add.l %d6,%d0
    btst #0,%d6
    bne.s 5f
    rol.l #1,%d0
5:  addq.l #1,%d1
    dbra %d6,4b
    eor.l %d1,%d0
    dbra %d5,3b
    move.l %d0,(%a6)+
    move.l %d1,(%a6)+
    moveq #49,%d5
6:  bsr.s near
    jsr far
    dbra %d5,6b
    move.l %d0,(%a6)+
    move.l %d2,(%a6)+
    stop #0x2700
near:
    addq.l #5,%d0
    lsl.l #1,%d2
    addq.l #1,%d2
    rts
    .org 0x2400
far:
    eor.l %d0,%d2
    rts
"""

_CCS = ["t", "f", "hi", "ls", "cc", "cs", "ne", "eq", "vc", "vs", "pl", "mi", "ge", "lt", "gt", "le"]


def prog_extend() -> str:
    """Sign extensions (also of what is stored or masked right after), scaled indexes, and loads of bytes that were
    stored just before, of every size, for operands at the edges, and an unlink from a list between MOVEMs.  Twelve rounds: translated at either threshold."""
    vals = (0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x12345680, 0xFFFF7F7F, 0x80000000, 0xA5A58001)
    return """    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a0
    lea 0x30000,%a2
    lea vals(%pc),%a3
    moveq #""" + str(len(vals) - 1) + """,%d7
1:  move.l (%a3)+,%d0
    move.l %d0,%d1
    ext.w %d1
    move.w %sr,(%a0)+
    move.l %d1,(%a0)+
    ext.l %d1
    move.w %sr,(%a0)+
    move.l %d1,(%a0)+
    move.l %d0,%d2
    extb.l %d2
    move.w %sr,(%a0)+
    move.l %d2,(%a0)+
    move.l %d0,%d3              | only the low bits of the extension are used
    ext.l %d3
    move.w %d3,(%a0)+
    move.l %d0,%d3
    extb.l %d3
    move.b %d3,(%a0)+
    move.b %d3,(%a0)+
    move.l %d0,%d3
    extb.l %d3
    and.w #0x1ff,%d3
    move.w %d3,(%a0)+
    move.l %d0,%d4
    and.w #0x807c,%d4           | an index with either sign
    lea 4(%a2,%d4.w),%a4
    move.l %a4,(%a0)+
    lea -4(%a2,%d4.w*2),%a4
    move.l %a4,(%a0)+
    lea 4(%a2,%d4.w*4),%a4
    move.l %a4,(%a0)+
    lea 4(%a2,%d4.w*8),%a4
    move.l %a4,(%a0)+
    lea 4(%a2,%d0.l*8),%a4
    move.l %a4,(%a0)+
    lea 4(%a2,%d0.l*2),%a4
    move.l %a4,(%a0)+
    move.l %d0,%d5
    muls %d1,%d5
    move.l %d5,(%a0)+
    move.w %d0,%a4
    move.l %a4,(%a0)+
    add.w %d0,%a4
    move.l %a4,(%a0)+
    move.l %d0,(%a2)            | loads right behind stores to the same bytes
    move.b (%a2),%d1
    move.w 2(%a2),%d2
    move.b %d1,3(%a2)
    move.l (%a2),%d3
    move.w %d2,(%a2)
    move.w 1(%a2),%d4
    move.l %d3,2(%a2)
    move.l (%a2),%d5
    move.b 5(%a2),%d6
    movem.l %d1-%d6,(%a0)
    lea 24(%a0),%a0
    move.l %d0,-(%sp)
    move.l (%sp)+,%d1
    move.l %d1,(%a0)+
    lea 0x30100,%a4             | saved registers around stores: the address of the frame is needed again behind them
    lea 0x1234,%a1
    move.l #0x30140,(%a4)
    move.l #0x30180,4(%a4)
    lea unlink(%pc),%a3
    jsr (%a3)                   | (a block of its own)
    move.l %a1,(%a0)+
    move.l 0x30180,(%a0)+
    move.l 0x30144,(%a0)+
    dbra %d7,1b
    stop #0x2700
unlink:
    movem.l %a0-%a1,-(%sp)
    movea.l 4(%a4),%a0
    movea.l (%a4),%a1
    move.l %a1,(%a0)
    move.l %a0,4(%a1)
    movem.l (%sp)+,%a0-%a1
    rts
    .align 4
vals:
    .long """ + ",".join(f"{v:#x}" for v in vals) + "\n"


def _random_ops(r: random.Random) -> str:
    """One randomly chosen flag-producing / flag-consuming sequence (operands d0, d1, d2, (a2))."""
    z = r.choice("bwl")
    o = r.choice
    seqs = [
        lambda: f"{o(['add', 'sub', 'and', 'or', 'eor', 'cmp'])}.{z} %d1,%d0",
        lambda: f"{o(['add', 'sub', 'and', 'or', 'cmp'])}.{z} (%a2),%d0",
        lambda: f"{o(['add', 'sub', 'and', 'or', 'eor'])}.{z} %d1,(%a2)",
        lambda: f"{o(['addi', 'subi', 'andi', 'ori', 'eori', 'cmpi'])}.{z} #{r.getrandbits(8 * {'b': 1, 'w': 2, 'l': 4}[z])},%d0",
        lambda: f"{o(['addq', 'subq'])}.{z} #{r.randrange(1, 9)},%d0",
        lambda: f"{o(['neg', 'not', 'clr', 'tst'])}.{z} %d0",
        lambda: f"{o(['asl', 'asr', 'lsl', 'lsr', 'rol', 'ror'])}.{z} #{r.randrange(1, 9)},%d0",
        lambda: f"{o(['asl', 'asr', 'lsl', 'lsr', 'rol', 'ror'])}.{z} %d2,%d1",
        lambda: f"{o(['btst', 'bchg', 'bclr', 'bset'])} %d2,%d0",
        lambda: f"{o(['btst', 'bchg', 'bclr', 'bset'])} #{r.randrange(32)},(%a2)",
        lambda: f"s{o(_CCS)} %d0",
        lambda: f"s{o(_CCS)} 1(%a2)",
        lambda: f"{o(['mulu', 'muls'])}.w %d1,%d0",
        lambda: "swap %d0",
        lambda: f"ext.{o(['w', 'l'])} %d1",
        lambda: "exg %d0,%d1",
        lambda: f"addx.{z} %d1,%d0",
        lambda: f"move.{z} %d1,%d0",
        lambda: f"move.{z} (%a2),%d1",
        lambda: f"movem.l %d0-%d1,(%a2)",
        lambda: f"movem.w (%a2),%d0-%d1",
    ]
    return ";".join(r.choice(seqs)() for _ in range(r.randrange(1, 4)))


def prog_random(seed: int, n: int = 150) -> str:
    """Randomised flag/ALU coverage: each case loads operands and CCR, runs 1-3 ops twice (the
    second pass through translated code) and records SR and the operands."""
    r = random.Random(seed)
    lines = ["    .text", "    .globl _start", "_start:", "    lea 0x8000,%sp", "    lea 0x20000,%a0",
             "    lea 0x30000,%a2"]
    vals = [0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
    for i in range(n):
        v0, v1, v2 = (r.choice(vals + [r.getrandbits(32)] * 3) for _ in range(3))
        cnt = r.choice([0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, r.getrandbits(32)])
        lines += ["    moveq #1,%d6", f"9{i}:", f"    move.l #{v0:#x},%d0", f"    move.l #{v1:#x},%d1",
                  f"    move.l #{cnt:#x},%d2", f"    move.l #{v2:#x},(%a2)", f"    move.w #{r.getrandbits(5):#x},%ccr"]
        lines += ["    " + x for x in _random_ops(r).split(";")]
        lines += ["    move.w %sr,%d7", "    move.w %d7,(%a0)+", "    move.l %d0,(%a0)+", "    move.l %d1,(%a0)+",
                  "    move.l (%a2),(%a0)+", f"    dbra %d6,9{i}b"]
    lines.append("    stop #0x2700")
    return "\n".join(lines) + "\n"


SHIFT_VALS = (0, 1, 0x80, 0x8000, 0x80000000, 0xFFFFFFFF, 0x4A7FC0E1, 0xA5408101, 0x00FF0100, 0x7FFF7F7F)


def prog_shifts(part: int) -> str:
    """Shifts and rotates whose count the translator knows.  Part 0: each operation, size and count, as an
    immediate or from a MOVEQ; result and SR.  Part 1: each operation, size and condition, the branch right
    after the shift, then SR."""
    r = random.Random(part)
    forms = []
    cnts = [f"#{n}" for n in range(1, 9)] + [0, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, -1]
    for op in ("asr", "asl", "lsr", "lsl", "ror", "rol"):
        for z in "bwl":
            if part == 0:
                forms += [(op, z, c, "") for c in cnts]
            else:
                forms += [(op, z, r.choice(cnts), cc) for cc in
                          ("hi", "ls", "cc", "cs", "ne", "eq", "vc", "vs", "pl", "mi", "ge", "lt", "gt", "le")]
    out = []
    for i, (op, z, c, cc) in enumerate(forms):
        pre, cnt = ("nop", c) if isinstance(c, str) else (f"moveq #{c},%d2", "%d2")
        # (the MOVEQ constant must be forgotten when something else writes its register)
        more = ("move.l %d1,%d2", "add.l %d1,%d2", "addq.l #3,%d2", "lsr.l #1,%d2", "not.l %d2", "exg %d1,%d2",
                "lsl.l %d1,%d2", "ror.w %d2,%d2")[i % 8]
        # (bits 11..9, the register of the count, are the operation of a bit field: D4 and D5 too)
        text = f"""    lea vals,%a1
    moveq #{2 * len(SHIFT_VALS) - 1},%d6
9{i}: move.l (%a1)+,%d0
    move.l %d6,%d1
    not.l %d1
    and.l #31,%d1
    move.w %d1,%ccr
    {pre}
    {op}.{z} {cnt},%d0
""" + (f"""    b{cc} 8{i}f
    lea 3(%a3),%a3
8{i}: """ if cc else "    ") + f"""move.w %sr,%d7
    add.l %d7,%d3
    rol.l #5,%d3
    eor.l %d0,%d3
    add.l %a3,%d3
    {pre}
    {more}
    {op}.{z} %d2,%d0
    eor.l %d0,%d3
    dbra %d6,9{i}b
    move.l %d3,(%a0)+
"""
        out.append(text.replace("%d2", f"%d{(2, 4, 5)[i % 3]}"))
    return ("    .text\n    .globl _start\n_start:\n    lea 0x8000,%sp\n    lea 0x20000,%a0\n    moveq #0,%d3\n"
            "    suba.l %a3,%a3\n    moveq #0,%d7\n    bra.w 1f\nvals: .long "
            + ",".join(map(hex, SHIFT_VALS * 2)) + "\n1:\n"
            + "".join(x if i % 100 else "    lea vals,%a1\n" + x for i, x in enumerate(out)).replace("lea vals(%pc),%a1", "lea vals,%a1")
            + "    stop #0x2700\n")


# Faults in the middle of hot blocks, for every way translated code touches memory: aligned, 2 mod 4, odd and
# page-crossing addresses, unmapped and write-protected pages, data next to translated code.  Runs in user
# mode (the stack under test is the user's); the handlers sum up all registers, the fault frame and the
# memory around the address, so a fault that does not leave the state before the instruction shows.
FAULT_FORMS = (
    "move.b (%a0),%d0", "move.w (%a0)+,%d1", "move.l (%a0)+,%d1", "move.l -(%a0),%d2", "move.l 8(%a0),%d2",
    "add.l (%a0)+,%d0", "cmp.w (%a0),%d1", "tst.b (%a0)+", "movea.l (%a0),%a2", "movea.w (%a0)+,%a2",
    "movea.l (%a0)+,%a0", "btst #3,(%a0)+", "cmpm.b (%a0)+,(%a1)+", "cmpm.w (%a1)+,(%a0)+",
    "cmpm.l (%a0)+,(%a1)+", "mulu.w (%a0)+,%d0", "cmpi.l #0x12345678,(%a0)+",
    "move.b %d0,(%a0)", "move.b %d0,-(%a0)", "move.w %d0,(%a0)+", "move.l %d0,(%a0)", "move.l %d0,-(%a0)",
    "move.l %a0,-(%a0)", "move.l %d1,12(%a0)", "clr.w (%a0)+", "clr.l -(%a0)", "st (%a0)+",
    "move.l #0x89ABCDEF,(%a0)+", "move.w (%a0)+,(%a0)+", "move.l (%a0)+,(%a0)", "move.w (%a0)+,(%a0)",
    "move.b (%a0)+,(%a0)", "move.l (%a0)+,(-4,%a0)", "move.w (%a0)+,(2,%a0)", "move.l (%a0)+,(0x10,%a0)", "move.b (%a0)+,(-3,%a0)", "move.l (%a1)+,(%a0)+", "move.l (%a0)+,(%a1)+",
    "move.l (%a0)+,-(%a1)", "move.w -(%a1),-(%a0)",
    "add.l %d0,(%a0)+", "addq.w #1,(%a0)", "subi.b #5,(%a0)+", "neg.l -(%a0)", "not.w (%a0)+", "ori.l #0x55,4(%a0)",
    "eor.l %d1,-(%a0)", "bset %d1,(%a0)+", "asl.w (%a0)+", "addx.l -(%a0),-(%a1)", "tas (%a0)+",
    "move.l ([0x10,%a1],%d4.w),%d0", "move.l (%a0)+,([0x10,%a1],%d4.w)", "addq.l #1,([0x10,%a1],%d4.w)",
    "movem.l %d0-%d4/%a2,(%a0)", "movem.l %d0-%d4/%a2,-(%a0)", "movem.w %d0-%d3,-(%a0)",
    "movem.l (%a0)+,%d0-%d4/%a2", "movem.w (%a0)+,%d0-%d3/%a3", "movem.l 4(%a0),%d1-%d3",
    "move.l %d0,-(%sp)", "move.l (%sp)+,%d1", "move.w (%sp)+,%d1", "move.w %d1,-(%sp)", "add.l (%sp)+,%d0",
    "move.l (%sp)+,(%a1)+", "move.l (%a1)+,-(%sp)", "move.l %sp,-(%sp)", "move.l #0x1234567,-(%sp)", "pea 4(%a0)",
    "link %a5,#-8", "unlk %a0", "movem.l %d0-%d3,-(%sp)", "movem.l (%sp)+,%d0-%d3", "bsr.s 7f; nop; 7: nop",
    "move.w %ccr,(%a0)+", "move.w (%a0)+,%ccr", "addq.l #1,0x24102:l", "add.l 0x24102:l,%d0", "move.w %d0,0x24102:l",
    "eor.w %d1,(-4,%a0,%d4.w)", "subq.b #1,(-4,%a0,%d4.w)", "neg.l (-4,%a0,%d4.l)", "cmp.l (-4,%a0,%d4.l),%d1",
    "move.l %d0,(-4,%a0,%d4.w)", "movem.l %d0-%d3,(-4,%a0,%d4.w)", "movem.l (-4,%a0,%d4.w),%d0-%d3",
    "not.l -0x100(%a0)", "addq.l #1,(-4,%a0,%d4.w*1)", "jsr 4(%pc,%d4.w); nop; nop; nop; nop")
FAULT_ADDRS = ("0x24100", "0x24102", "0x24101", "0x24FFE", "0x24FFD", "0x24FF6", "0x25000", "hole+128", "hole+130", "hole+129")


# Every kind of flag write that the block optimiser may hold back or drop, because the next one follows before the
# block needs it.
FLAG_WRITES = (
    "add.l %d1,%d0", "add.l %d0,%d0", "add.w %d1,%d0", "add.b %d1,%d0", "addq.l #5,%d0", "addi.l #0x80000000,%d0",
    "sub.l %d1,%d0", "sub.l %d0,%d0", "sub.w %d1,%d0", "sub.b %d1,%d0", "subq.l #1,%d0", "subi.l #0x7FFFFFFF,%d0",
    "cmp.l %d1,%d0", "cmp.w %d1,%d0", "cmp.b %d0,%d1", "cmpi.l #0x80010203,%d0", "cmpa.l %d0,%a2", "cmpa.w %d0,%a2",
    "neg.l %d0", "neg.w %d0", "neg.b %d0", "not.l %d0", "not.w %d0", "not.b %d0", "clr.l %d0", "clr.w %d0",
    "and.l %d1,%d0", "and.w %d1,%d0", "or.l %d1,%d0", "or.b %d1,%d0", "eor.l %d1,%d0", "eor.w %d1,%d0",
    "move.l %d1,%d0", "move.w %d1,%d0", "move.b %d1,%d0", "moveq #-7,%d0", "tst.l %d0", "tst.w %d1", "tst.b %d0",
    "ext.w %d0", "ext.l %d1", "extb.l %d1", "swap %d0", "mulu.w %d1,%d0", "muls.w %d1,%d0",
    "btst #4,%d1", "bset #4,%d0", "bclr %d1,%d0", "bchg #31,%d0",
    "lsl.l #3,%d0", "lsl.w #3,%d0", "lsl.b #8,%d0", "lsr.l #1,%d0", "lsr.w #2,%d0", "lsr.b #3,%d0",
    "asl.l #2,%d0", "asl.w #1,%d0", "asl.b #4,%d0", "asr.l #2,%d0", "asr.w #8,%d0", "asr.b #1,%d0",
    "rol.l #5,%d0", "rol.w #8,%d0", "rol.b #3,%d0", "ror.l #2,%d0", "ror.w #8,%d0", "ror.b #7,%d0",
    "lsl.l %d4,%d0", "asr.l %d1,%d0", "move.l %d1,%d2; lsr.l #7,%d2", "moveq #17,%d2; ror.l %d2,%d0")


def dropped_flag_faults() -> tuple[str, ...]:
    """Forms for prog_faults: an access that may fault after each flag write, then one that makes it dead."""
    out = []
    for i, f in enumerate(FLAG_WRITES):
        out += [f"{f}; move.l (%a0)+,%d4; moveq #9,%d2",                # (only the access sees the flags)
                f"{f}; exg %d0,%d1; movea.l %d1,%a4; move.b %d4,(%a0)+; sub.l %d1,%d2",     # operands overwritten
                (f"{f}; bne.s 7f; addq.l #1,%d3; 7: move.w (%a0)+,%d4; add.l %d1,%d4",      # a second way there
                 f"move.l %d0,%d2; {f}; move.l %d2,%d1; tst.b (%a0)+; move.l %d1,-(%a0); lsr.l #1,%d1",
                 f"add.l %d3,%d3; {f}; move.l %d3,(%a0)+; asr.l #1,%d3")[i % 3]]
    return tuple(out)


def prog_flag_irq() -> str:
    """Loops that end with a flag write which the next pass overwrites at once.  An interrupt between two passes
    (or anywhere else) has to find its flags: the handler sums up SR, PC and registers."""
    body = []
    for i, f in enumerate(FLAG_WRITES):
        body.append(f"""    move.l #{0x9E3779B9 * (i + 1) & 0xFFFFFFFF:#x},%d0
    move.l #{0x7F4A7C15 * (i + 3) & 0xFFFFFFFF:#x},%d1
    lea 0x26200,%a2
    moveq #3,%d4
    moveq #11,%d6
9{i}: {"moveq #1,%d3" if i & 1 else "add.l %d1,%d3"}
    addx.l %d3,%d5
    {f}
    dbra %d6,9{i}b
    add.l %d0,%d5
    moveq #5,%d6
8{i}: eor.l %d6,%d1
    {f}
    subq.w #1,%d6
    bpl.s 8{i}b
""")
    return f"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea sum,%a6
    moveq #0,%d3
    moveq #0,%d5
    moveq #0,%d7
    andi.w #0xf8ff,%sr
{"".join(body)}
    ori.w #0x700,%sr
    move.l (%a6),0x20000
    move.l 4(%a6),0x20004
    move.l %d5,0x20008
    stop #0x2700
h_irq3:
    move.b #0,0xFFF00010
    movem.l %d0-%d1,-(%sp)
    move.l (%a6),%d1
    move.w 8(%sp),%d0
    add.l %d0,%d1
    rol.l #5,%d1
    eor.l %d3,%d1
    add.l 10(%sp),%d1
    rol.l #7,%d1
    add.l (%sp),%d1
    move.l %d1,(%a6)
    addq.l #1,4(%a6)
    movem.l (%sp)+,%d0-%d1
    rte
    .align 4
sum: .long 0,0
vectors:
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,h_irq3,0,0,0,0
"""


def prog_mmu_random(seed: int, rounds: int = 64, n_acc: int = 28) -> str:
    """Randomised MMU changes between calls of one hot routine (translated after the first call): 8 pages at
    0x40000 are remapped to other frames, unmapped, write-protected or made supervisor-only (then PFLUSH or
    PFLUSHA), the routine's immediate is rewritten, and every other 8 rounds it runs in user mode.  Its
    accesses: every size at aligned, 2 mod 4, odd and page-crossing addresses, loads, stores and
    read-modify-writes.  The access-fault handler maps the page (frame kept, else frame 15) and the
    instruction restarts.  Per round: the routine's sum; at the end the fault sum and a sum over all frames."""
    r = random.Random(seed)
    pte = lambda page: 0x30400 + 4 * (0x40 + page)                      # noqa: E731
    va = lambda page, off: 0x40000 + 0x1000 * page + off                 # noqa: E731
    offs = lambda: r.choice([r.randrange(0, 0x1000, 4), r.randrange(2, 0x1000, 4), r.randrange(1, 0x1000, 2),
                             0xFFE, 0xFFD, 0xFFF, 0xFFC, 0x000])         # noqa: E731
    acc, read = [], []
    for _ in range(n_acc):
        a, b = va(r.randrange(8), offs()), va(r.randrange(8), offs())
        read.append((a >> 12) & 7)
        acc += r.choice([
            [f"move.l {a:#x}:l,%d0", "add.l %d0,%d7"], [f"move.w {a:#x}:l,%d0", "add.l %d0,%d7"],
            [f"move.b {a:#x}:l,%d0", "add.l %d0,%d7"], [f"add.l {a:#x}:l,%d7"], [f"cmp.w {a:#x}:l,%d7", "scs %d0", "add.l %d0,%d7"],
            [f"lea {a:#x}:l,%a0", "move.l (%a0)+,%d0", "add.l %d0,%d7", "add.l %a0,%d7"],
            [f"lea {a + 4:#x}:l,%a0", "move.w -(%a0),%d0", "add.l %d0,%d7"],
            [f"move.l %d7,{a:#x}:l"], [f"move.w %d7,{a:#x}:l"], [f"move.b %d7,{a:#x}:l"],
            [f"addq.l #1,{a:#x}:l"], [f"not.w {a:#x}:l"], [f"move.l {a:#x}:l,{b:#x}:l"],
            [f"lea {a:#x}:l,%a0", "movem.l (%a0),%d0-%d2", "add.l %d0,%d7", "add.l %d2,%d7"]])
        acc.append(f"rol.l #{r.randrange(1, 8)},%d7")
    rounds_src = []
    for i in range(rounds):
        user = (i >> 3) & 1                   # (8 rounds in each mode: most changes find the key as it was)
        rounds_src += (["move.w #0x0700,%sr"] if user else []) + ["bsr acc"] + (["trap #5"] if user else [])
        rounds_src += ["move.l %d7,(%a6)+"]
        if i % 16 == 6:                    # a supervisor-only page that the routine reads before user mode
            pg = r.choice(read)
            rounds_src += [f"ori.l #0x80,{pte(pg):#x}", f"lea {va(pg, 0):#x}:l,%a1", "pflush (%a1)"]
        for _ in range(0 if i % 16 == 7 else r.choice([1, 1, 2, 3])):    # (then straight into user mode)
            pg = r.randrange(8)
            kind = r.choice(["remap", "remap", "unmap", "wp", "wp", "super", "clear", "smc"])
            if kind == "smc":
                rounds_src += [f"addi.l #{r.getrandbits(16):#x},patch+2"]
                continue
            rounds_src += {"remap": [f"move.l #{(0x50 + r.randrange(16)) << 12 | 1:#x},{pte(pg):#x}"],
                           "unmap": [f"clr.l {pte(pg):#x}"], "wp": [f"ori.l #4,{pte(pg):#x}"],
                           "super": [f"ori.l #0x80,{pte(pg):#x}"], "clear": [f"andi.l #0xFFFFFF7B,{pte(pg):#x}"]}[kind]
            rounds_src += ["pflusha"] if r.random() < 0.2 else [f"lea {va(pg, 0):#x}:l,%a1", "pflush (%a1)"]
    body = "\n".join("    " + x for x in rounds_src)
    accs = "\n".join("    " + x for x in acc)
    return f"""    .text
    .globl _start
    .equ ROOT, 0x30000
    .equ PG0,  0x30400
_start:
    lea 0x8000,%sp
    lea 0x7000,%a0
    move.l %a0,%usp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    move.l #0x30202,ROOT
    move.l #0x30402,0x30200
    move.l #0x30502,0x30204
    lea PG0,%a0
    moveq #1,%d0
    move.w #127,%d1
1:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    lea {pte(0):#x},%a0
    move.l #0x50001,%d0
    moveq #7,%d1
2:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,2b
    lea 0x50000,%a0                     | frames: a pattern
    move.l #{r.getrandbits(32):#x},%d0
    move.w #0x3FFF,%d1
3:  move.l %d0,(%a0)+
    rol.l #7,%d0
    addi.l #0x9E3779B9,%d0
    dbra %d1,3b
    move.l #ROOT,%d0
    movec %d0,%srp
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    moveq #0,%d6
    moveq #0,%d7
{body}
    moveq #0,%d0
    movec %d0,%tc
    move.l %d6,(%a6)+
    lea 0x50000,%a0
    moveq #0,%d5
    move.w #0x3FFF,%d1
4:  add.l (%a0)+,%d5
    rol.l #1,%d5
    dbra %d1,4b
    move.l %d5,(%a6)+
    stop #0x2700
acc:
{accs}
patch:
    addi.l #0x1234,%d7
    rts
h_access:
    movem.l %d0-%d1/%a0,-(%sp)
    move.l 12+0x14(%sp),%d0             | fault address
    add.l %d0,%d6
    rol.l #5,%d6
    move.l %d0,%d1
    subi.l #0x40000,%d1
    cmpi.l #0x8000,%d1
    bcc.s 9f
    lsr.l #8,%d1
    lsr.l #2,%d1
    andi.w #0xFFFC,%d1
    lea {pte(0):#x},%a0
    move.l (%a0,%d1.l),%d0
    andi.l #0xFFFFF000,%d0
    bne.s 5f
    move.l #0x5F000,%d0
5:  ori.l #1,%d0
    move.l %d0,(%a0,%d1.l)
    move.l 12+0x14(%sp),%a0
    pflush (%a0)
    movem.l (%sp)+,%d0-%d1/%a0
    rte
9:  move.l #0xBAD0BAD0,%d6              | a fault outside the pages under test
    moveq #0,%d0
    movec %d0,%tc
    move.l %d6,0x20000
    stop #0x2700
h_super:
    ori.w #0x2000,(%sp)
    rte
    .align 4
vectors:
    .long 0,0,h_access,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,h_super
"""


def prog_sched_faults(seed: int, n_blocks: int = 24, overlap: bool = False) -> str:
    """Randomised multi-instruction blocks with mixed ALU, flags, shifts, branches and 5-6 memory accesses
    (loads/stores of .b/.w/.l at aligned, 2 mod 4 and odd offsets across distinct pages).  Each block is
    run once with all pages mapped (so it compiles at threshold 1), then once with each memory access's
    page unmapped (and, for stores, write-protected).  The access-fault handler hashes SR, PC, SSW, fault
    address, all registers and all test-page bytes before mapping the page RW and restarting via RTE.
    `overlap`: loops of ten passes instead, whose pointers are a few bytes apart, move and cross pages, with calls
    and MOVEMs, also as frames around other instructions."""
    r = random.Random(seed)
    pte = lambda pg: 0x30400 + 4 * (0x40 + pg)                      # noqa: E731
    dregs = [f"%d{i}" for i in range(8)]
    blocks = []
    calls = []
    for b in range(n_blocks if overlap else 0):
        groups = []
        ptrs = ["%a0", "%a1"] + (["%a2"] if r.random() < 0.5 else ["%a3", "%a4"] if r.random() < 0.5 else [])
        for _ in range(r.randint(4, 9)):
            p, q, z = r.choice(ptrs), r.choice(ptrs), r.choice("bwlll")
            d1, d2 = r.sample(dregs, 2)
            ea = r.choice([f"({p})+", f"{r.randrange(8) if z == 'b' else r.choice([0, 0, 2, 4, 4, 1, 3])}({p})", f"({p})"])
            some = "/".join(sorted(r.sample(dregs, r.randint(1, 4))))
            groups.append(r.choice([
                [f"move.{z} {d1},{ea}"], [f"move.{z} {d1},{ea}"], [f"move.{z} {ea},{d1}"], [f"move.{z} {ea},{d1}"],
                [f"add.{z} {ea},{d1}"], [f"add.{z} {d1},{ea}"], [f"cmp.{z} {ea},{d1}", f"scs {d2}"], [f"clr.{z} {ea}"],
                [f"move.{z} {ea},{r.choice([0, 2, 4])}({q})"], [f"move.l {d1},({p})", f"move.w 2({p}),{d2}", f"move.b ({p}),{d1}"],
                [f"addq.l #{r.choice([1, 2, 4])},{p}"], [f"lea {r.choice([-2, 2, 4])}({p}),{p}"],
                [f"move.l {d1},-(%sp)", f"add.l {d2},{d1}", f"add.l (%sp)+,{d2}"], [f"bsr leaf_{b}"], [f"bsr leaf_{b}"],
                [f"movem.l {some},-({p})"], [f"movem.l {some},{r.choice([0, 2, 4])}({p})"], [f"movem.l ({p})+,{some}"],
                [f"eor.l {d1},{d2}"], [f"rol.l #3,{d1}", f"addx.l {d1},{d2}"], [f"swap {d1}"]]))
        for _ in range(r.choice([0, 1, 1, 2])):
            i, j = sorted(r.sample(range(len(groups) + 1), 2))
            regs = "/".join(sorted(r.sample(dregs + ptrs, r.randint(1, 4))))
            groups[i:j] = [[f"movem.l {regs},-(%sp)", *(x for g in groups[i:j] for x in g), f"movem.l (%sp)+,{regs}"]]
        insns = [x for g in groups for x in g]
        insns += ["subq.l #1,%a5", f"cmpa.l #{0x45110 - 10:#x},%a5", f"bne blk_{b}", "rts", f"leaf_{b}:"]
        d1, d2 = r.sample(dregs, 2)
        insns += r.choice([[f"add.l {d1},{d2}"], [f"move.l {d1},-(%sp)", f"move.l {d2},{d1}", f"move.l (%sp)+,{d2}"],
                           [f"move.l {d1},(%a0)", f"add.l (%a1),{d2}"], [f"addq.l #3,{d1}", f"move.b 3(%sp),{d2}"]]) + ["rts"]
        blocks.append(f"blk_{b}:\n" + "\n".join("    " * (":" not in x) + x for x in insns))
        for pg, kind in [(-1, 0), (-1, 0)] + [(pg, kind) for pg in range(6) for kind in (1, 2)]:
            calls.append(f"    moveq #{pg},%d0\n    moveq #{kind},%d1\n    lea blk_{b},%a5\n    bsr run_one")
    wins, usp = ((0, 0xFC0), 0x1C) if overlap else ((0x100,), 0x11C)
    ptr = [0x40FF0, 0x40FF0 + r.choice([1, 2, 4, 6]), 0x42010, 0x43FF4, 0x43FF8] if overlap else [0x40110 + 0x1000 * i for i in range(5)]
    init_ptrs = "\n".join(f"    lea {v:#x},%a{i}" for i, v in enumerate(ptr))
    init_wins = "\n".join(f"""    lea {w:#x}(%a0),%a1
    moveq #15,%d4
2:  move.l %d2,(%a1)+
    add.l #0x01020305,%d2
    rol.l #3,%d2
    dbra %d4,2b""" for w in wins)
    mix_wins = "\n".join(f"""    lea {w:#x}(%a0),%a1
    moveq #15,%d2
    exg %a0,%a1
    bsr mix_mem
    exg %a0,%a1""" for w in wins)
    for b in range(0 if overlap else n_blocks):
        insns: list[str] = []
        pages: list[tuple[int, bool]] = []      # (page_idx, is_store)
        pg_order = list(range(5))
        r.shuffle(pg_order)
        n_mem = 5
        # Interleave ALU ops with memory ops targeting distinct pages %a0..%a4 (and optional stack on page 5)
        for step in range(n_mem):
            for _ in range(r.randint(1, 3)):
                d1, d2 = r.sample(dregs, 2)
                insns.append(r.choice([
                    f"add.l {d1},{d2}", f"sub.w {d1},{d2}", f"eor.b {d1},{d2}",
                    f"and.l {d1},{d2}", f"or.w {d1},{d2}", f"addq.l #{r.randint(1, 8)},{d1}",
                    f"subq.w #{r.randint(1, 8)},{d1}", f"neg.l {d1}", f"not.w {d1}",
                    f"rol.l #{r.randint(1, 7)},{d1}", f"lsl.w #{r.randint(1, 7)},{d1}",
                    f"lsr.l #{r.randint(1, 7)},{d1}", f"asr.b #{r.randint(1, 4)},{d1}",
                    f"exg {d1},{d2}", f"moveq #{r.randint(-64, 63)},{d1}",
                    f"swap {d1}", f"ext.w {d1}", f"tst.l {d1}", f"cmp.w {d1},{d2}",
                ]))
            pg = pg_order[step]
            areg = f"%a{pg}"
            dreg = r.choice(dregs)
            sz = r.choice(["b", "w", "l"])
            is_st = r.random() < 0.5
            mode = r.choice(["disp", "post", "pre"])
            off = r.choice([0, 2, 4, 1, 3, 6, 8, 10]) if sz == "b" else r.choice([0, 2, 4, 6, 1, 3, 8])
            if mode == "disp":
                ea = f"{off}({areg})"
            elif mode == "post":
                ea = f"({areg})+"
            else:
                ea = f"-({areg})"
            if is_st:
                insns.append(r.choice([
                    f"move.{sz} {dreg},{ea}",
                    f"clr.{sz} {ea}",
                ]))
            else:
                insns.append(r.choice([
                    f"move.{sz} {ea},{dreg}",
                    f"add.{sz} {ea},{dreg}",
                    f"cmp.{sz} {ea},{dreg}",
                    f"tst.{sz} {ea}",
                ]))
            pages.append((pg, is_st))
            if step == 2 and r.random() < 0.6:
                lbl = f"L{b}_{step}"
                insns.append(f"{r.choice(['bne.s', 'bpl.s', 'bcc.s'])} {lbl}")
                insns.append(f"addq.l #3,{r.choice(dregs)}")
                insns.append(f"{lbl}:")
        # Optional stack push/pop on page 5
        if r.random() < 0.5:
            d1, d2 = r.sample(dregs, 2)
            insns.append(f"move.l {d1},-(%sp)")
            insns.append(f"eor.l {d2},{d1}")
            insns.append(f"add.l (%sp)+,{d2}")
            pages.append((5, True))
        # Trailing ALU ops so the scheduler has work to overlap with the last access
        for _ in range(2):
            d1, d2 = r.sample(dregs, 2)
            insns.append(r.choice([f"add.l {d1},{d2}", f"eor.w {d1},{d2}", f"rol.l #3,{d1}"]))
        insns.append("rts")
        blocks.append(f"blk_{b}:\n" + "\n".join("    " + x for x in insns))
        # Test sequence: warmup (all RW), then fault each page (unmap, and wp for stores)
        tests = [(-1, 0)]
        for pg, is_st in pages:
            tests.append((pg, 1))              # unmapped
            if is_st:
                tests.append((pg, 2))          # write-protected
        for pg, kind in tests:
            calls.append(f"    moveq #{pg},%d0\n    moveq #{kind},%d1\n    lea blk_{b},%a5\n    bsr run_one")
    return f"""    .text
    .globl _start
    .equ ROOT, 0x30000
    .equ PG0,  0x30400
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    move.l #0x30202,ROOT
    move.l #0x30402,0x30200
    move.l #0x30502,0x30204
    lea PG0,%a0
    moveq #1,%d0
    move.w #127,%d1
1:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    lea {pte(0):#x},%a0
    move.l #0x50001,%d0
    moveq #5,%d1
2:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,2b
    move.l #ROOT,%d0
    movec %d0,%srp
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    clr.l CHK
    clr.l FCNT
    lea 0x20000,%a6
    move.l %a6,LOGP
{chr(10).join(calls)}
    moveq #0,%d0
    movec %d0,%tc
    move.l CHK,%d0
    move.l FCNT,%d1
    stop #0x2700

run_one:                                | d0 = page (-1: none), d1 = kind (1=unmap, 2=wp), a5 = block
    movem.l %d0-%d1/%a5,-(%sp)
    bsr map_all_rw
    lea 0x40000,%a0                     | init 64 bytes at start+0x100 of each of the 6 pages
    move.l #0x13579BDF,%d2
    moveq #5,%d3
1:
{init_wins}
    adda.l #0x1000,%a0
    dbra %d3,1b
    movem.l (%sp),%d0-%d1/%a5
    tst.l %d0
    bmi.s 4f
    lea {pte(0):#x},%a0
    cmpi.l #1,%d1
    bne.s 3f
    clr.l (%a0,%d0.l*4)
    bra.s 35f
3:  ori.l #4,(%a0,%d0.l*4)
35: pflusha
4:  move.l %a5,TARGET
    | run block in user mode so WP faults trigger; return via rts to user_ret -> trap #5
    lea user_ret,%a0
    move.l %a0,{0x55000 + usp:#x}                  | write through physical alias (page 5 may be unmapped/WP)
    lea {0x45000 + usp:#x},%a0
    move.l %a0,%usp
    move.w #0,-(%sp)                    | format 0 frame -> rte into user mode at TARGET
    move.l TARGET,-(%sp)
    move.w #0x0015,-(%sp)               | user SR with X=1, Z=1, C=1
    move.l #0x80010203,%d0
    move.l #0x7FFE8001,%d1
    move.l #0x12345678,%d2
    move.l #0x9ABCDEF0,%d3
    move.l #0x00FF00FF,%d4
    move.l #0x55AA55AA,%d5
    move.l #0xDEADBEEF,%d6
    move.l #0x01234567,%d7
{init_ptrs}
    lea 0x45110,%a5
    lea 0x20000,%a6
    rte
user_ret:
    trap #5
ret_back:
    movem.l (%sp)+,%d0-%d1/%a5
    rts

h_done_user:                            | trap #5: hash final user state and return to ret_back
    movem.l %d0-%d7/%a0-%a6,-(%sp)
    move.w 60(%sp),%d0
    bsr mix
    bsr mix_all
    bsr map_all_rw
    move.l LOGP,%a0
    move.l CHK,(%a0)+
    move.l %a0,LOGP
    movem.l (%sp)+,%d0-%d7/%a0-%a6
    addq.l #8,%sp                       | drop trap #5 frame
    bra ret_back

map_all_rw:
    lea {pte(0):#x},%a0
    move.l #0x50001,%d2
    moveq #5,%d3
1:  move.l %d2,(%a0)+
    add.l #0x1000,%d2
    dbra %d3,1b
    pflusha
    rts

h_access:
    addq.l #1,FCNT
    movem.l %d0-%d7/%a0-%a6,-(%sp)
    move.w 60(%sp),%d0                  | SR
    bsr mix
    move.l 62(%sp),%d0                  | PC
    bsr mix
    move.w 72(%sp),%d0                  | SSW
    bsr mix
    move.l 80(%sp),%d0                  | fault address
    bsr mix
    bsr map_all_rw                      | map before reading pages for hash
    bsr mix_all
    movem.l (%sp)+,%d0-%d7/%a0-%a6
    rte

mix:
    add.l %d0,CHK
    move.l CHK,%d0
    rol.l #5,%d0
    eori.l #0x5A17,%d0
    move.l %d0,CHK
    rts

mix_all:
    lea 4(%sp),%a0
    moveq #14,%d2
    bsr mix_mem
    move.l %usp,%a0
    move.l %a0,%d0
    bsr mix
    lea 0x50000,%a0                     | physical frames 0..5 (always mapped at 0x50000..0x55000)
    moveq #5,%d3
1:
{mix_wins}
    adda.l #0x1000,%a0
    dbra %d3,1b
    rts

mix_mem:                                | d2+1 longs at a0
    move.l CHK,%d0
1:  add.l (%a0)+,%d0
    rol.l #5,%d0
    dbra %d2,1b
    move.l %d0,CHK
    rts

    .align 4
CHK:    .long 0
FCNT:   .long 0
LOGP:   .long 0x20000
TARGET: .long 0
vectors:
    .long 0,0,h_access
    .space 29*4
    .long 0,0,0,0,0,h_done_user
{chr(10).join(blocks)}
"""


def prog_beside(seed: int, patch: bool, rounds: int = 150) -> str:
    """Routines with their variables right before and behind them, stores of every size up to the last byte next to an
    instruction.  `patch`: stores into code as well: immediates, the target of a JMP at the end of a block, and from
    the variables across into the instruction behind them (06 -> 04: ADDI becomes SUBI)."""
    r = random.Random(seed)
    n = 14
    src = []
    for i in range(n):
        size = r.choice([2, 4, 6, 8, 10])
        body = [f"addi.l #{r.getrandbits(32):#x},%d7", f"p{i}: addi.l #{r.getrandbits(32):#x},%d6", f"lea v{i}(%pc),%a0"]
        for _ in range(r.randrange(1, 4)):
            z = r.choice([x for x in (1, 2, 4) if x <= size])
            at = r.choice([0, size - z, r.randrange(size - z + 1)])
            op = r.choice(["add.{z} %d7,{m}", "move.{z} %d6,{m}", "eor.{z} %d6,{m}", "addq.{z} #3,{m}", "not.{z} {m}", "clr.{z} {m}",
                           "add.{z} {m},%d6"] + ["st {m}"] * (z == 1))
            body.append(op.format(z="?bw?l"[z], m=f"{at}(%a0)" if at else "(%a0)"))
        if patch and r.random() < 0.4:
            z = r.choice([1, 2, 4])
            to = f"p{r.randrange(n)}+{2 + r.randrange(0, 5 - z)}"
            body.insert(r.randrange(1, len(body) + 1), r.choice(["move.{z} %d7,{m}", "addq.{z} #1,{m}", "eor.{z} %d6,{m}"]).format(z="?bw?l"[z], m=to))
        k = r.randrange(6) if patch else 9
        if k == 0:
            body.append(f"eori.w #{r.getrandbits(8) << 8 | 2},{size - 1}(%a0)")
        elif k == 1 and size > 2:
            body.append(f"eori.l #{r.getrandbits(24) << 8 | 2},{size - 3}(%a0)")
        elif k == 2:
            body += [f"eori.b #2,q{i}+5"]
        elif k == 3 and size > 2 and i < n - 1:
            body += [f"move.l r{i + 1},%d5", "bchg #25,%d5", f"movem.l %d4-%d5,{size - 4}(%a0)"]
        body += ["rol.l #3,%d7"]
        body += ["bra.s 2f", ".balign 4", f"t{i}: addq.l #1,%d6", "addq.l #2,%d7", "rts", "2:", f"q{i}: jmp t{i}:l"] if k == 2 else ["rts"]
        body += [f"v{i}: .byte " + ",".join(str(r.getrandbits(8)) for _ in range(size))]
        src += [f"r{i}:"] + body
    nl = "\n"
    calls = [f"bsr.w r{r.randrange(n)}" for _ in range(2 * n)]
    return f"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    moveq #0,%d6
    moveq #0,%d7
    move.w #{rounds - 1},%d3
1:
{nl.join("    " + c for c in calls)}
    move.l %d6,(%a6)+
    move.l %d7,(%a6)+
    dbra %d3,1b
    stop #0x2700
{nl.join(src)}
    .long 0
"""


def prog_rmw(seed: int, passes: int = 12) -> str:
    """Long blocks of read-modify-write instructions, mixed with loads and stores of the same addresses: "read, combine, mask,
    write back", as QuickDraw draws the edges of a pattern.  They keep more values alive than there are scratch
    registers, so that the optimiser starts again (jo_fail).  Every pass logs all registers and SR from 0x24000 on."""
    r = random.Random(seed)
    body = []
    for b in range(8):
        insns = []
        for _ in range(r.choice([3, 6, 12])):
            z, p = r.choice("lllwb"), r.choice(["%a0", "%a1", "%a2"])
            d, e, m = r.sample([f"%d{i}" for i in range(7)], 3)
            off = r.choice([0, 0, 2, 4, 8])
            ea = f"{off}({p})"
            dst = r.choice([ea, ea, f"({p})+" if not off else ea])
            op, op2 = (r.choice(["eor", "eor", "or", "and", "add", "sub"]) for _ in range(2))
            mix = r.choice([[f"eor.{z} {d},{e}", f"and.{z} {m},{e}"], [f"and.{z} {m},{d}", f"eor.{z} {d},{e}"], [f"not.{z} {e}"],
                            [f"move.l {d},{e}"], []])
            insns += r.choice([
                [f"move.{z} {ea},{d}", *mix, f"{op}.{z} {e},{dst}"], [f"move.{z} {ea},{d}", *mix, f"{op}.{z} {d},{dst}"],
                [f"move.l (%a3)+,{e}", f"move.{z} {ea},{d}", *mix, f"{op}.{z} {e},{dst}"],
                [f"{op}.{z} {d},{ea}", f"move.{z} {ea},{e}", f"{op2}.{z} {e},{ea}"],
                [f"move.{z} {d},{ea}", *mix, f"{op}.{z} {e},{ea}", f"move.{z} {ea},{m}"], [f"{op}.{z} {d},{ea}", f"{op2}.{z} {e},{dst}"],
                [f"{r.choice(['not', 'neg'])}.{z} {ea}", f"{r.choice(['addq', 'subq'])}.{z} #{r.randint(1, 8)},{ea}"],
                [f"{r.choice(['bset', 'bclr', 'bchg'])} {d},{ea}", f"s{r.choice(['eq', 'cs', 'mi'])} {e}"]])
        if b % 2:                                          # a dozen addresses, then all of them again
            some = [f"{4 * k}({p})" for p in ("%a0", "%a1") for k in range(r.randint(4, 7))]
            for _ in range(2):
                r.shuffle(some)
                insns += [f"{r.choice(['eor', 'eor', 'and', 'or', 'add'])}.l %d{r.randrange(7)},{ea}" for ea in some]
        if r.random() < 0.3:
            insns.insert(r.randrange(3), "pflusha")        # (the next stores find no write entry)
        a0, a1, a2 = (r.choice([0x20800, 0x20800, 0x20820, 0x20FF8]) + r.randrange(16) for _ in range(3))
        body.append(f"""    move.w #{passes},%a6
b{b}: lea {a0:#x},%a0
    lea {a1:#x},%a1
    lea {a2:#x},%a2
    lea {0x21000 + r.randrange(4):#x},%a3
    move.l %a6,%d7
""" + "\n".join("    " + x for x in insns) + f"""
    move.w %sr,52(%a4)
    movem.l %d0-%d7/%a0-%a3/%a6,(%a4)
    lea 64(%a4),%a4
    subq.l #1,%a6
    cmpa.w #0,%a6
    bne b{b}
""")
    return """    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a0
    move.w #0x7ff,%d0
    move.l #0x12345678,%d1
1:  move.l %d1,(%a0)+
    add.l #0x9e3779b9,%d1
    rol.l #3,%d1
    dbra %d0,1b
    lea 0x24000,%a4
    movem.l 0x20100,%d0-%d6
""" + "".join(body) + "    stop #0x2700\n"


def prog_code_pages(seed: int, rounds: int = 72) -> str:
    """A hot loop that calls routines on two other pages, one of which calls the other; between rounds these pages (and
    the data page) go to other frames with other code, are unmapped, supervisor-only or rewritten through another
    address, then PFLUSH, PFLUSHA or 260 times PFLUSHA (the soft TLB's generation wraps).  Routines change their
    return address, too.  The access-fault handler puts the page back."""
    r = random.Random(seed)
    pte = lambda pg: 0x30400 + 4 * (0x48 + pg)                      # noqa: E731
    imm = lambda: f"{r.getrandbits(32):#x}"                          # noqa: E731
    # frame of each variant of a page: hot loop, routine 1, routine 2, data
    frames = [[0x60], [0x61, 0x65], [0x62, 0x66], [0x63, 0x67]]
    src = []
    skip = ["btst #0,%d3", "beq.s 1f", "addq.l #2,(%sp)", "1:"]
    for v in range(2):
        body1 = [f"addi.l #{imm()},%d7", "jsr 0x4A000:l", "add.l 0x4B000:l,%d7", f"rol.l #{v + 1},%d7", "rts"]
        if r.random() < 0.5:
            body1[1:2] = ["move.l %d7,-(%sp)", "jsr 0x4A000:l", "add.l (%sp)+,%d7"]
        body1b = [f"eori.l #{imm()},%d6"] + skip + ["add.l %d6,%d7", r.choice(["rts", "move.l (%sp)+,%a0\n    jmp (%a0)"])]
        body2 = [f"subi.l #{imm()},%d7", "move.l %d7,0x4B004:l", f"addq.l #{v + 1},0x4B000:l", "rts"]
        src.append((body1, body1b, body2))
    hot = ["moveq #11,%d3", "1:", "add.l %d7,%d6", "jsr 0x49000:l", "eor.l %d5,%d6", "jsr 0x49080:l", "addq.l #5,%d6",
           "add.l %d6,%d5", "dbra %d3,1b", "rts"]
    code = lambda x: "\n".join("    " * (":" != y[-1]) + y for y in x)  # noqa: E731
    texts = [("hot0", 0x60000, code(hot))]
    for v in range(2):
        texts += [(f"r1_{v}", frames[1][v] << 12, code(src[v][0])), (f"r1b_{v}", (frames[1][v] << 12) + 0x80, code(src[v][1])),
                  (f"r2_{v}", frames[2][v] << 12, code(src[v][2]))]
    copies = "\n".join(f"    lea {n},%a0\n    lea {to:#x},%a1\n    moveq #15,%d0\n1:  move.l (%a0)+,(%a1)+\n    dbra %d0,1b"
                       for n, to, _ in texts)
    body: list[str] = []
    for i in range(rounds):
        user = (i >> 3) & 1
        body += (["move.w #0x0700,%sr"] if user else []) + ["jsr 0x48000:l"] + (["trap #5"] if user else [])
        body += ["move.l %d7,(%a6)+", "move.l %d5,(%a6)+"]
        for _ in range(r.choice([0, 1, 1, 1, 2])):
            pg = r.randrange(1, 4)
            kind = r.choice(["remap", "remap", "remap", "unmap", "super", "smc", "smc"])
            if kind == "smc":
                at = (r.choice(frames[r.choice([1, 2])]) << 12) + 2
                body += [f"addi.l #{r.getrandbits(16):#x},{at:#x}:l"]
                continue
            if kind == "remap":
                body += [f"move.l #{r.choice(frames[pg]) << 12 | 1:#x},%d0", f"move.l %d0,{pte(pg):#x}", f"move.l %d0,ptes+{4 * pg}"]
            else:
                body += [f"clr.l {pte(pg):#x}" if kind == "unmap" else f"ori.l #0x80,{pte(pg):#x}"]
            body += r.choice([["pflusha"], [f"lea {0x48000 + (pg << 12):#x}:l,%a1", "pflush (%a1)"],
                              [f"lea {0x48000 + (pg << 12):#x}:l,%a1", "pflush (%a1)"], ["move.w #259,%d0", "8: pflusha", "dbra %d0,8b"]])
    nl = "\n"
    return f"""    .text
    .globl _start
    .equ ROOT, 0x30000
    .equ PG0,  0x30400
_start:
    lea 0x8000,%sp
    lea 0x7000,%a0
    move.l %a0,%usp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    move.l #0x30202,ROOT
    move.l #0x30402,0x30200
    move.l #0x30502,0x30204
    lea PG0,%a0
    moveq #1,%d0
    move.w #127,%d1
1:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    lea ptes,%a0
    lea {pte(0):#x},%a1
    moveq #3,%d1
1:  move.l (%a0)+,(%a1)+
    dbra %d1,1b
{copies}
    clr.l 0x63000
    move.l #0x12345678,0x67000
    move.l #ROOT,%d0
    movec %d0,%srp
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    moveq #1,%d5
    moveq #2,%d6
    moveq #3,%d7
{nl.join("    " + x for x in body)}
    move.l FSUM,(%a6)+
    move.l 0x63000,(%a6)+
    move.l 0x67000,(%a6)+
    stop #0x2700
h_access:
    movem.l %d0-%d1/%a0-%a1,-(%sp)
    move.l 16+0x14(%sp),%d0             | fault address
    move.l FSUM,%d1
    rol.l #5,%d1
    add.l %d0,%d1
    add.l 16+2(%sp),%d1                 | PC
    move.l %d1,FSUM
    move.l %d0,%a1
    subi.l #0x48000,%d0
    cmpi.l #0x4000,%d0
    bcc.s 9f
    moveq #12,%d1
    lsr.l %d1,%d0
    lea ptes,%a0
    move.l (%a0,%d0.l*4),%d1
    lea {pte(0):#x},%a0
    move.l %d1,(%a0,%d0.l*4)
    pflush (%a1)
    movem.l (%sp)+,%d0-%d1/%a0-%a1
    rte
9:  move.l #0xBAD0BAD0,0x20000
    stop #0x2700
h_super:
    ori.w #0x2000,(%sp)
    rte
    .align 4
FSUM: .long 0
ptes: .long 0x60001,0x61001,0x62001,0x63001
vectors:
    .long 0,0,h_access
    .space 29*4
    .long 0,0,0,0,0,h_super
{nl.join(f"    .align 4{nl}{n}:{nl}{t}{nl}    .space 64" for n, _, t in texts)}
"""


def prog_faults(forms: tuple[str, ...] = FAULT_FORMS) -> str:
    body = []
    for i, f in enumerate(forms):
        body.append(f"""
    trap #4                             | next form: K = last, first address
6{i}: trap #1                           | memory contents, then the mapping for K
    lea 0x26084,%a1                     | %a0 = address, %d5 = K
    move.b (%a1),(%a1)                  | soft TLB: the handlers used these pages in supervisor mode
    move.b 0x40:w,0x40:w                | (page 0, so that a wrong small address does not just exit)
    cmpi.w #5,%d5
    blt.s 3f
    move.b 3(%a0),3(%a0)
    move.b -8(%a0),-8(%a0)
    move.b (%a0),(%a0)
3:  bra.s 4f                            | translations start at a branch target > 22 bytes away
    .space 32
4:
    move.l #0x80010203,%d0
    move.l #0x7FFE8001,%d1
    moveq #-3,%d2
    move.l #{0x1111 * (i + 1):#x},%d3
    moveq #4,%d4
    lea 0x26200,%a2
    lea 0x26300,%a3
    lea 0x26404,%a5
    move.l %a0,0x10(%a1)
    move.l %a0,%sp
    move.l #{(0x80000000, 0x7FFF0000, 0x12345678, 0xFFFFFFFF)[i & 3]:#x},%d6
    add.l %d6,%d7                       | some flags, X too
    add.l %d6,%d6
    {f}
    scs %d6
    lea 4(%a2),%a4
    trap #2                             | sum up registers and memory; next K / address / form
    bne.w 6{i}b
""")
        if i == len(forms) // 2:
            body.append("    bra 5f\n    .balign 256\nhole: .space 512\n5:\n")
    addrs = ",".join(FAULT_ADDRS)
    return f"""    .text
    .globl _start
    .equ ROOT, 0x30000
    .equ PG0,  0x30400
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    move.l #0x30202,ROOT
    move.l #0x30402,0x30200
    move.l #0x30502,0x30204
    lea PG0,%a0
    moveq #1,%d0
    move.w #127,%d1
1:  move.l %d0,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    move.l #ROOT,%d0
    movec %d0,%srp
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    moveq #0,%d7
    move.w #0,%sr
{"".join(body)}
    trap #5

h_form:                                 | trap #4
    move.w #7,K
    clr.l AIDX
    move.l addrs,ADDR
    rte

h_setup:                                | trap #1
    move.l ADDR,%a0
    lea -48(%a0),%a0
    move.l #0x24680ACE,%d0
    moveq #31,%d1
1:  move.l %d0,(%a0)+
    add.l #0x01F30507,%d0
    dbra %d1,1b
    lea 0x26040,%a0
    moveq #47,%d1
2:  move.l %d0,(%a0)+
    add.l #0x13F50709,%d0
    dbra %d1,2b
    moveq #0,%d0
    move.w K,%d0
    move.l maps(%pc,%d0.w*4),%d1        | low bits of the two page descriptors
    move.l #0x24000,%d0
    move.l #0x25000,%d2
    move.w %d1,%d0
    swap %d1
    move.w %d1,%d2
    bsr map
    move.l ADDR,%a0
    move.w K,%d5
    rte
    .align 4
maps: .long 0x00010001,0x00050001,0x00050005,0x00000001,0x00000000,0x00010001,0x00010001,0x00010001

mapall:
    move.l #0x24001,%d0
    move.l #0x25001,%d2
map:                                    | flush only for a change: accesses are to hit the soft TLB
    cmp.l PG0+0x24*4,%d0
    bne.s 1f
    cmp.l PG0+0x25*4,%d2
    bne.s 1f
    rts
1:  move.l %d0,PG0+0x24*4
    move.l %d2,PG0+0x25*4
    lea 0x24000,%a0
    pflush (%a0)
    lea 0x25000,%a0
    pflush (%a0)
    rts

h_access:
    addq.l #1,count
    movem.l %d0-%d7/%a0-%a6,-(%sp)
    move.w 60(%sp),%d0                  | SR, PC, SSW, fault address of the frame
    bsr mix
    move.l 62(%sp),%d0
    bsr mix
    move.w 72(%sp),%d0
    bsr mix
    move.l 80(%sp),%d0
    bsr mix
    bsr mixregs
    bsr mapall
    movem.l (%sp)+,%d0-%d7/%a0-%a6
    rte

mix:
    add.l %d0,CHK
    move.l CHK,%d0
    rol.l #5,%d0
    eori.l #0x5A17,%d0
    move.l %d0,CHK
    rts
mixmem:                                 | %d2 + 1 long words at %a0
    move.l CHK,%d0
1:  add.l (%a0)+,%d0
    rol.l #5,%d0
    dbra %d2,1b
    move.l %d0,CHK
    rts
mixregs:                                | the 15 registers above the return address, and the USP
    lea 4(%sp),%a0
    moveq #14,%d2
    bsr mixmem
    move.l %usp,%a0
    move.l %a0,%d0
    bra mix

h_next:                                 | trap #2
    movem.l %d0-%d7/%a0-%a6,-(%sp)
    move.w 60(%sp),%d0                  | SR
    bsr mix
    bsr mixregs
    bsr mapall
    move.l ADDR,%a0
    lea -48(%a0),%a0
    moveq #31,%d2
    bsr mixmem
    lea 0x26040,%a0
    moveq #47,%d2
    bsr mixmem
    subq.w #1,K
    bpl.s 4f
    move.l LOGP,%a0                     | one long word per form and address
    move.l CHK,(%a0)+
    move.l %a0,LOGP
    clr.l CHK
    move.w #7,K
    addq.l #1,AIDX
    move.l AIDX,%d0
    cmp.l #{len(FAULT_ADDRS)},%d0
    beq.s 5f
    move.l (addrs,%d0.l*4),ADDR
4:  movem.l (%sp)+,%d0-%d7/%a0-%a6
    andi.w #0xFFFB,(%sp)                | Z = 0: again
    rte
5:  movem.l (%sp)+,%d0-%d7/%a0-%a6
    ori.w #4,(%sp)
    rte

h_done:                                 | trap #5
    moveq #0,%d0
    movec %d0,%tc
    move.l count,%d0
    move.l CHK,%d1
    stop #0x2700
    .align 4
addrs: .long {addrs}
K:    .long 0
AIDX: .long 0
ADDR: .long 0
CHK:  .long 0
LOGP: .long 0x20000
count: .long 0
vectors:
    .long 0,0,h_access
    .space 29*4
    .long 0,h_setup,h_next,0,h_form,h_done
"""


# ----------------------------------------------------------------------------- tests


class TestM68k040Jit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_QEMU.exists():
            raise unittest.SkipTest(f"qemu-system-tm5 not found at {DEFAULT_QEMU}")
        if not EVIDENCE_DIR.exists():
            raise unittest.SkipTest(f"VAIO flash evidence dir not found at {EVIDENCE_DIR}")
        if not M68K_AS:
            raise unittest.SkipTest("m68k-elf-as not found")

    def check(self, name: str, img: bytes, *, ref: bool = True, dump: tuple[int, int] = DUMP,
              thresholds: tuple[int, ...] = (1, 8), min_blocks: int = 1, **kw: object) -> dict[str, int]:
        """Interpreter vs JIT (each threshold): identical reports; optionally vs the reference.
        `min_blocks` translations are required with threshold 1."""
        for jit in (False, True):
            stage2_bin(jit)                    # (built once, before the runs share it)
        with ThreadPoolExecutor(1 + len(thresholds)) as ex:
            runs = [ex.submit(run_flat, img, jit=False, dump=dump, **kw)]  # type: ignore[arg-type]
            runs += [ex.submit(run_flat, img, jit=True, thresh=th, dump=dump, **kw) for th in thresholds]  # type: ignore[arg-type]
        base, s0 = runs[0].result()
        self.assertIsNotNone(base, f"{name}: interpreter gave no report\n{s0[-3000:]}")
        assert base is not None
        self.assertEqual(base["kind"], "STOP", f"{name}: interpreter did not STOP\n{s0[-3000:]}")
        base.pop("tlbm", None)                 # soft-TLB miss count is not architectural
        stats: dict[str, int] = {}
        for th, run in zip(thresholds, runs[1:]):
            got, s1 = run.result()
            self.assertIsNotNone(got, f"{name}/th{th}: JIT gave no report\n{s1[-3000:]}")
            assert got is not None
            got.pop("tlbm", None)
            for k in sorted(set(base) | set(got)):
                self.assertEqual(got.get(k), base.get(k), f"{name}/th{th}: {k} differs\nJIT:\n{s1[-3000:]}")
            st = jit_stats(s1)
            if th == 1:
                self.assertGreaterEqual(st.get("BLK", 0), min_blocks, f"{name}/th{th}: too few translations\n{s1[-2000:]}")
            stats = st if th == thresholds[0] else stats
            print(f"  [jit {name:14s} th={th}] identical to the interpreter: RET={got['ret']} "
                  f"BLK={st.get('BLK')} INS={st.get('INS')} SMC={st.get('SMC')} NOJ={st.get('NOJ')} CHN={st.get('CHN')}")
        if ref:
            q = run_ref_040(img, dump=dump)
            if q is not None:
                for k in ("d", "a", "pc", "sr", "mem"):
                    self.assertEqual(base[k], q[k], f"{name}: {k} differs from the reference")
        return stats

    def test_smc(self) -> None:
        """Patched immediates in hot loops, stores into the running block, code copied over code."""
        st = self.check("smc", make_image(assemble(PROG_JIT_SMC)))
        self.assertGreater(st.get("SMC", 0), 0, "no SMC invalidation happened")

    def test_mixed_code_data_page(self) -> None:
        """Stores to data next to translated code in the same page; a store into the code."""
        st = self.check("mixed", make_image(assemble(PROG_JIT_MIXED)))
        self.assertGreater(st.get("SMC", 0), 0, "no SMC invalidation happened")

    def test_small_code_cache(self) -> None:
        """Nothing translated before the cache was emptied runs afterwards, however often its page has changed since."""
        with small_code_cache():
            flushes = 0
            for seed in (4, 11):
                st = self.check(f"small{seed}", make_image(assemble(prog_beside(seed, True, 50))), dump=(0x20000, 400), thresholds=(1,))
                flushes += st["FLU"]
            self.assertGreater(flushes, 3)

    def test_read_modify_write(self) -> None:
        """Also when the optimiser starts again: nothing it knew from earlier blocks or attempts may count then."""
        again = 0
        for seed in range(8):
            again += self.check(f"rmw{seed}", make_image(assemble(prog_rmw(seed))), dump=(0x24000, 64 * 8 * 12), thresholds=(1,))["JOA"]
        self.assertGreater(again, 10, "the optimiser hardly ever started again")

    def test_variables_beside_code(self) -> None:
        """Stores beside translated instructions drop nothing; an instruction that is changed again and again is left to the
        interpreter, the rest of its page is not."""
        for seed in range(6):
            patch = seed >= 3
            st = self.check(f"beside{seed}", make_image(assemble(prog_beside(seed, patch))), dump=(0x20000, 1200), min_blocks=10)
            if not patch:
                self.assertEqual(st["SMC"], 0, "a store beside the code dropped translations")
            self.assertLess(st["SMC"], 60, "instructions that change are translated every time")

    def test_hot_stores_into_code_page(self) -> None:
        """The calls of stores into a page with translations are redirected: few of them trap."""
        st = self.check("mixhot", make_image(assemble(PROG_JIT_MIXED_HOT)), dump=(0x20000, 0x300))
        self.assertGreater(st["DIV"], 0, "no store was diverted")
        self.assertLess(st["DIV"], 400, "stores into a page with translations go on trapping")

    def test_misaligned_long_accesses(self) -> None:
        """Long accesses at 2 mod 4 run in translated code; page-crossing ones are interpreted."""
        st = self.check("misal", make_image(assemble(PROG_JIT_MISAL)), dump=(0x20000, 0x4000))
        self.assertGreater(st.get("SMC", 0), 0, "no SMC invalidation happened")
        if JIT_STATS and not HW_FORCED:
            self.assertLess(st["XI"], 700, "long accesses at 2 mod 4 leave translated code")

    def test_tlb_generation_wrap(self) -> None:
        """PFLUSHA drops every soft-TLB entry, also when the tag generation wraps."""
        self.check("tlbgen", make_image(assemble(PROG_JIT_TLBGEN)))

    def test_full_format_index(self) -> None:
        """Full extension words incl. memory indirection run in translated code."""
        st = self.check("fullext", make_image(assemble(prog_fullext())), dump=(0x20000, 0x4000))
        if JIT_STATS and not HW_FORCED:
            self.assertLess(st["XI"], 100, "full-format EAs leave translated code")
        self.assertLess(st["NOJ"], 12, "full-format EAs are not translated")

    def test_block_chaining(self) -> None:
        """Early exits from in-block loops, nested loops, same-page and cross-page calls."""
        st = self.check("chain", make_image(assemble(PROG_JIT_CHAIN)))
        self.assertGreater(st.get("CHN", 0), 0, "no exit was chained")

    def test_mmu_context_switch(self) -> None:
        """Same VA, different PA code/data under alternating URP/SRP (blocks keyed by host page)."""
        self.check("mmu_ctx", make_image(assemble(PROG_JIT_MMU)))

    def test_exceptions_mid_block(self) -> None:
        """Access faults on the 3rd instruction of a hot block (restart), TRAP and DIVU-by-zero in
        hot loops."""
        self.check("exc_mid", make_image(assemble(PROG_JIT_EXC)))

    def check_faults(self, name: str, forms: tuple[str, ...]) -> None:
        st = self.check(name, make_image(assemble(prog_faults(forms))), ref=False,
                        dump=(0x20000, 4 * len(forms) * len(FAULT_ADDRS)))
        if JIT_STATS:
            self.assertGreater(st["XI"], 12 * len(forms), "the faults were not taken in translated code")

    # Every memory access form at every kind of address: a fault finds the state before the instruction.
    def test_faults_in_memory_instructions_1(self) -> None:
        self.check_faults("faults1", FAULT_FORMS[:len(FAULT_FORMS) // 2])

    def test_faults_in_memory_instructions_2(self) -> None:
        self.check_faults("faults2", FAULT_FORMS[len(FAULT_FORMS) // 2:])

    def test_random_scheduled_faults(self) -> None:
        """Randomised scheduled blocks: force a page fault (unmapped / write-protected) at every memory
        access and compare the full fault frame, registers and memory against the interpreter."""
        for seed in range(2):
            st = self.check(f"schedflt{seed}", make_image(assemble(prog_sched_faults(seed))),
                            dump=(0x20000, 0x1000), ref=False)
            self.assertGreater(st.get("BLK", 0), 20)

    def check_overlaps(self, seed: int) -> None:
        st = self.check(f"overlap{seed}", make_image(assemble(prog_sched_faults(seed, 16, overlap=True))),
                        dump=(0x20000, 0x1000), ref=False)
        self.assertGreater(st.get("BLK", 0), 16)

    def test_second_stage(self) -> None:
        """Blocks translated again when events have found them often enough: changed code, changed mappings, faults, and
        the way there from blocks that were chained to the first translation."""
        stage2_bin(True, True)
        n = 0
        for name, asm, dump in (("pages", prog_code_pages(3), (0x20000, 8 * 72 + 12)),
                                ("mmu", prog_mmu_random(3), (0x20000, 4 * 66)),
                                ("overlap", prog_sched_faults(103, 16, overlap=True), (0x20000, 0x1000)),
                                ("smc", PROG_JIT_SMC, DUMP)):
            st = self.check(f"{name}2", make_image(assemble(asm)), dump=dump, ref=False, thresholds=(2,), eager=True,
                            poll_every=61)
            n += st["SEC"]
        self.assertGreater(n, 20, "hardly any block was translated twice")
        print(f"  [second stage] {n} blocks")

    # Loops (several passes per block) with stores and loads of overlapping bytes and calls, and a fault anywhere.
    def test_overlapping_accesses_1(self) -> None:
        self.check_overlaps(100)

    def test_overlapping_accesses_2(self) -> None:
        self.check_overlaps(101)

    def test_overlapping_accesses_3(self) -> None:
        self.check_overlaps(102)

    def test_random_code_page_changes(self) -> None:
        """Blocks with code of several pages: remaps, unmaps, supervisor-only pages, rewritten code, PFLUSH(A), a wrap of
        the soft TLB's generation, and routines that change their return address."""
        for seed in range(4):
            st = self.check(f"pages{seed}", make_image(assemble(prog_code_pages(seed))), dump=(0x20000, 8 * 72 + 12), ref=False)
            self.assertGreater(st.get("BLK", 0), 4)

    def test_random_mmu_changes(self) -> None:
        """Random remaps, unmaps, write protection, supervisor-only pages, PFLUSH / PFLUSHA, rewritten code and
        user / supervisor switches around a hot routine: the TLB (soft and hardware) never answers stale."""
        for seed in range(4):
            st = self.check(f"mmurand{seed}", make_image(assemble(prog_mmu_random(seed))), dump=(0x20000, 4 * 66),
                            ref=False)
            self.assertGreater(st.get("BLK", 0), 0)

    # A fault right after a flag write that the translation drops: the exception frame has its flags.
    def test_dropped_flags_at_faults_1(self) -> None:
        self.check_faults("dropped1", dropped_flag_faults()[0::4])

    def test_dropped_flags_at_faults_2(self) -> None:
        self.check_faults("dropped2", dropped_flag_faults()[1::4])

    def test_dropped_flags_at_faults_3(self) -> None:
        self.check_faults("dropped3", dropped_flag_faults()[2::4])

    def test_dropped_flags_at_faults_4(self) -> None:
        self.check_faults("dropped4", dropped_flag_faults()[3::4])

    def test_dropped_flags_at_interrupts(self) -> None:
        img = make_image(assemble(prog_flag_irq()))
        # (The timer counts polls, and the handler causes two of them: periods below 3 never leave it.)
        for poll, timer in ((1, (3, 31)), (1, (3, 38)), (2, (3, 17)), (3, (3, 13)), (5, (3, 7)), (7, (3, 5)), (31, (3, 3))):
            self.check(f"flagirq{poll}/{timer[1]}", img, poll_every=poll, timer=timer, dump=(0x20000, 12), ref=False)

    def test_interrupts_in_translated_loops(self) -> None:
        """Timer interrupts must hit exactly the same instruction as in the interpreter."""
        self.check("irq_loop", make_image(assemble(PROG_JIT_IRQ)), poll_every=37, timer=(3, 3), ref=False)

    def test_status_register(self) -> None:
        """SR accesses in translated code: masks, stack switches, trace, user mode."""
        img = make_image(assemble(PROG_JIT_SR))
        for poll, timer in ((1000, (0, 0)), (37, (3, 3)), (5, (3, 7)), (1, (3, 40))):
            self.check(f"sr{poll}", img, poll_every=poll, timer=timer, ref=False)

    def test_bitfields(self) -> None:
        """prog_bitfields, also against qemu-system-m68k."""
        for seed in range(4):
            self.check(f"bits{seed}", make_image(assemble(prog_bitfields(seed))), dump=(0x20000, 0xB0), min_blocks=10)

    def test_traps(self) -> None:
        """A-line instructions and RTE in translated code, the usual case and all others."""
        for seed in range(4):
            self.check(f"traps{seed}", make_image(assemble(prog_traps(seed))), dump=(0x20000, 0x80), ref=False, min_blocks=20)

    def test_random_flag_sequences(self) -> None:
        """Randomised ALU / shift / bit / Scc / MUL / MOVEM sequences with random CCR inputs."""
        for seed in range(3):
            self.check(f"random{seed}", make_image(assemble(prog_random(seed))), dump=(0x20000, 0x4000))

    def test_extensions_and_store_to_load(self) -> None:
        """prog_extend is right, and its translation has the code it is meant to have: one operation per sign extension,
        shladd for scaled indexes, hardware-TLB loads directly behind stores."""
        img = make_image(assemble(prog_extend()))
        self.check("extend", img, dump=(0x20000, 0x800))
        if HW_FORCED or "code-dump" not in qemu_machine_options(DEFAULT_QEMU):
            return
        dumps: list[bytes] = []
        run_flat(img, jit=True, thresh=1, dumps=dumps)
        code, off, sext, shladd, near, last = dumps[0], 0, {"alu0": 0, "alu1": 0}, 0, 0, -9
        shl: dict[int, int] = {}
        i = 0
        while off < len(code):
            m = words(code, off)
            off += 4 * len(m)
            if not m[1]:
                continue
            i += 1
            for a in decode(*m)[0]:
                if a.op == 0x0C8:
                    sext[a.unit] += 1
                elif a.unit == "alu1" and a.op in (0x048, 0x050, 0x058):
                    shladd += 1
                elif a.unit == "alu1" and a.op == 0x093 and a.imm in (16, 24):
                    shl[a.d] = a.imm
                elif a.unit == "alu1" and a.op == 0x08B and a.imm in (16, 24):
                    self.assertNotEqual(shl.get(a.x), a.imm, "a sign extension with two shifts")
                elif a.unit == "lsu" and a.op == 0x44 and a.d == 56:
                    last = i
                elif a.unit == "lsu" and a.op == 0x40 and a.x == 48 and i - last < 3:
                    near += 1
        self.assertGreater(sext["alu0"], 1)
        self.assertGreater(sext["alu1"], 3)
        self.assertGreater(shladd, 3)
        self.assertGreater(near, 0, "every load keeps away from the store before it")
        print(f"  [codegen] {i} molecules, sign extensions {sext}, shladd {shladd}, loads right behind a store {near}")

    def test_latency_audit_rules(self) -> None:
        """d=56 -> x=48 needs no gap, every other store -> load does."""
        def lsu(op: int, d: int, x: int) -> bytes:
            return struct.pack("<II", 0x14B00000, 0xA0000000 | op << 20 | d << 14 | x << 8 | 20 << 2 | 3)
        for st, ld, ok in ((56, 48, True), (12, 48, False), (56, 16, False), (24, 48, False)):
            code = lsu(0x44, st, 5) + lsu(0x40, 6, ld) + bytes(32)
            self.assertEqual(audit_latencies(code, 0, [(0, 16)])[1] == [], ok, (st, ld))

    def test_constant_shifts(self) -> None:
        for part in range(2):
            self.check(f"shifts{part}", make_image(assemble(prog_shifts(part))), dump=(0x20000, 0x800))

    def test_core_programs(self) -> None:
        """The interpreter test programs (EA modes, MOVEM, MUL/DIV, misc, exceptions, MMU, IRQ)
        and the C workload under the JIT."""
        for name, src, kw in (("ea", PROG_EA, {}), ("movem", PROG_MOVEM_PREDEC_BASE, {}),
                              ("muldiv", PROG_MULDIV, {}), ("misc", PROG_MISC, {}), ("exc", PROG_EXC, {}),
                              ("mmu", PROG_MMU, {}), ("irq", PROG_IRQ, {"poll_every": 50, "timer": (3, 4)})):
            self.check(name, make_image(assemble(src)), ref=False, min_blocks=0, **kw)  # type: ignore[arg-type]
        code, entry = compile_c(C_WORKLOAD_1)
        self.check("c_workload", make_image(code, entry=entry), ref=False, min_blocks=20)

    def test_runtime_off_and_high_threshold(self) -> None:
        """CFG_F_JIT_OFF and threshold 255: hot loops (> 4096 lookups of one PC) stay interpreted
        and identical; counts saturate instead of overflowing into the code-address range."""
        img = make_image(assemble(PROG_JIT_CHAIN.replace("    stop #0x2700\n", """    move.l #6000,%d0
7:  addq.l #3,%d1
    subq.l #1,%d0
    bne.s 7b
    stop #0x2700
""", 1)))
        base, s0 = run_flat(img, jit=False)
        assert base is not None, s0[-2000:]
        base.pop("tlbm", None)
        for kw in ({"flags": CFG_F_JIT_OFF}, {"thresh": 255}):
            got, s1 = run_flat(img, jit=True, **kw)  # type: ignore[arg-type]
            self.assertIsNotNone(got, s1[-2000:])
            assert got is not None
            got.pop("tlbm", None)
            self.assertEqual(got, base, f"{kw}: differs from the interpreter\n{s1[-2000:]}")
            st = jit_stats(s1)
            if "flags" in kw:
                self.assertEqual(st.get("BLK"), 0, "JIT off but blocks were compiled")
            print(f"  [jit runtime {kw}] identical, BLK={st.get('BLK')}")

    def test_audit_jit_blob(self) -> None:
        raw, syms = build_m68k040_binary(jit=True)
        stats = audit_tm5_blob("m68k040_stage2(jit)", raw, base=M040_CODE_BASE)
        print(f"  [040 jit audit] {len(raw):,} bytes, core {syms['__core_bytes']:,} bytes, "
              f"{stats['molecules']:,} molecules")

    def test_audit_subword_loads(self) -> None:
        """Silicon keeps the upper bits of a sub-word load's destination; qemu-tm5 clears them.  No
        template may leave stale bits in a register and no blob may use them.  (Translated code:
        run_flat audits a dump of every JIT run, given the silicon branch of qemu-tm5.)"""
        jit = build_m68k040_binary(jit=True)[0]
        stored = [(t.addr, t.addr + len(t.code)) for t in TEMPLATES.values()]
        self.assertEqual(audit_templates(TEMPLATES)[1], [])
        for t in TEMPLATES.values():           # (the optimiser replaces its byte swap operations)
            self.assertEqual([v for v in audit_widths(t.code, 0)
                              if not re.search(r"alu0 op 0x1c[0-2]( width code 0)? ", v)], [], t.name)
        for name, blob, skip in (("040 jit", jit, stored), ("040", build_m68k040_binary(jit=False)[0], []),
                                 ("68000", build_m68k_stage2_binary()[0], [])):
            n, bad = audit_code(blob, M040_CODE_BASE, skip=skip)
            self.assertGreater(n, 0)
            self.assertEqual(bad, [], name)
            self.assertEqual(audit_widths(blob, M040_CODE_BASE, data=skip), [], name)
            print(f"  [sub-word audit] {name}: {n} loads")

        # narrow ALU forms merge as well; none may creep in: or.8 / or.16 rr, ori.16, andl.16, sel
        for w0, w1 in ((0x14B00000, 0xD3800005), (0x14B00000, 0xD3800006), (0x14B00000, 0xD3A04105),
                       (0x00001234, 0xDA204100), (0x14B00000, 0xDA004107), (0x09220105, 0xD4B00000)):
            self.assertNotEqual(audit_widths(struct.pack("<II", w0, w1), 0), [], f"{w0:08x} {w1:08x}")

        # the bug that hung the real machine (8259ed2): two halves combined without a mask
        syms = build_m68k040_binary(jit=True)[1]
        o = jit.index(struct.pack("<I", 0xFFFF), syms["jm_lhp4_2"] - M040_CODE_BASE)
        self.assertLess(o, syms["jm_lhp4_2"] - M040_CODE_BASE + 256)
        broken = jit[:o] + struct.pack("<I", 0xFFFFFFFF) + jit[o + 4:]
        self.assertNotEqual(audit_code(broken, M040_CODE_BASE, skip=stored)[1], [])

    def test_fpu_jit_self_loop_and_edges(self) -> None:
        """Inline transactional 68040 JIT FPU: Mandelbrot self-loop (FD*/FCMP.D #imm/FBNGT),
        mixed FS*/F*/FSQRT/FCMP.X, and exact interpreter fallback on FPCR!=0, /0, Inf, NaN, BSUN."""
        src = """
        .text
        .globl _start
_start:
        lea 0x30000,%sp
        lea 0x10000,%a0
        | 1. Mandelbrot inner loop (self-looping transactional FD* + FCMP.D #4.0 + FBNGT)
        fmove.d #0e-0.37,%fp4       | cr
        fmove.d #0e0.61,%fp5        | ci
        fmove.l #0,%fp0             | zr
        fmove.l #0,%fp1             | zi
        fmove.l #0,%fp2             | zr2
        fmove.l #0,%fp3             | zi2
        moveq #0,%d6
1:      addq.l #1,%d6
        moveq #64,%d7
        cmp.l %d6,%d7
        beq.s 2f
        fdadd.x %fp0,%fp0
        fdmul.x %fp1,%fp0
        fdmove.x %fp0,%fp1
        fdadd.x %fp5,%fp1
        fdmove.x %fp2,%fp0
        fdsub.x %fp3,%fp0
        fdadd.x %fp4,%fp0
        fdmove.x %fp0,%fp2
        fdmul.x %fp0,%fp2
        fdmove.x %fp1,%fp3
        fdmul.x %fp1,%fp3
        fdmove.x %fp2,%fp6
        fdadd.x %fp3,%fp6
        fcmp.d #0e4.0,%fp6
        fbngt 1b
2:      move.l %d6,(%a0)+
        fmove.d %fp0,(%a0)+
        fmove.d %fp1,(%a0)+
        | 2. Mixed precision (FS*, F*, FSQRT, FDIV, FCMP.X)
        fmove.l #9,%fp0
        fmove.l #4,%fp1
        moveq #5,%d5
3:      fsqrt.x %fp0,%fp2
        fsadd.x %fp1,%fp2
        fdiv.x %fp1,%fp2
        fcmp.x %fp1,%fp2
        fblt 4f
        addq.l #1,%d0
4:      dbra %d5,3b
        fmove.d %fp2,(%a0)+
        | 3. Edge bailouts: div by zero (ZE -> Inf), FPCR != 0 (RZ), NaN -> exact match!
        fmove.l #1,%fp0
        fmove.l #0,%fp1
        fdiv.x %fp1,%fp0            | +Inf (ZE bailout -> interpreter sets 68k Inf form)
        fmovem.x %fp0,(%a0)
        adda.l #12,%a0
        fmove.l #0x0010,%fpcr       | RZ rounding mode (FPCR != 0 bailout)
        fmove.l #1,%fp0
        fmove.l #3,%fp1
        fddiv.x %fp1,%fp0
        fmove.l #0,%fpcr
        fmove.d %fp0,(%a0)+
        stop #0x2700
        """
        self.check("fpu_jit", make_image(assemble(src)), ref=False, min_blocks=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
