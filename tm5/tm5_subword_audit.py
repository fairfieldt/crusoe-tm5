#!/usr/bin/env python3
"""Static check for TM5800 silicon quirk 2.1: sub-word loads keep the destination's upper bits.

`ld8` / `ld16` (op 0x40, k = 1 / 2) write only bits 7:0 / 15:0 on the real chip; qemu-tm5
zero-extends, so code that forgets the mask passes every emulator run.  (8259ed2 hung the VAIO
this way.)  This module follows the result of every sub-word load forward through the control
flow and reports each use that depends on the unwritten bits.

A register fact is (register, n): bits n-1..0 are valid, the rest may be stale.  Masks and left
shifts that remove the stale bits end it, copies and ALU ops spread it, and a compare, address,
wider store, right-aligned shift-out, special register or function result (V0 at a return) that
can see stale bits is a violation.

    audit_widths(code, base)          no narrow (8/16-bit) ALU, shift or select form: their results
                                      merge into the old register too, and we use none of them
    audit_code(code, base)            every sub-word load in a finished blob (branches resolved)
    audit_templates(TEMPLATES)        copy-and-patch templates: additionally nothing stale may
                                      leave a template, because the next one is unknown

Code the JIT emits at run time is checked with audit_code over a memory dump, taken with the
silicon branch of qemu-tm5 (-M vaio-c1msx,code-dump=FILE).  Its other option, subword-merge=on,
makes every load behave as on the chip; the test harness turns it on where available.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterable

ZERO, SINK = 63, 62
R_RET = 41                     # V0: function result
NOP = 0x14B
LSU_NOP = 0x03B00600                # memory slot of a 128-bit molecule without an access
# register-register ALU ops whose low n result bits depend only on the low n operand bits
_LOWBITS_RR = {0x100, 0x130, 0x118, 0x138, 0x120, 0x110, 0x140, 0x148, 0x150, 0x158}
_AND_IMM = {0x123}
_LOWBITS_IMM = {0x103, 0x13B, 0x11B, 0x133, 0x113}
_LIT_AND = {0x1A3}
_LIT_LOW = {0x183, 0x1BB, 0x19B, 0x1B3}
_LIT_TEST, _IMM_TEST = {0x1E3}, {0x163}
_LIT_OPS = _LIT_AND | _LIT_LOW | _LIT_TEST | {0x1F3}


# Every ALU operation our code may contain: full-width (32-bit) forms only.  An 8/16-bit ALU, shift or
# select result also merges into the old register on silicon (CMS 4.3.0#7: docs/P95-TM5-NARROW-WRITES.md
# on branch p95-emu-narrow); audit_widths rejects those and anything not listed here.
_FULL_ALU0 = {0x100, 0x103, 0x110, 0x118, 0x11B, 0x120, 0x123, 0x130, 0x133, 0x138, 0x13B, 0x163, 0x170, 0x173}
_LOADS_STORES = {0x08, 0x24, 0x2C, 0x40, 0x43, 0x44, 0x47, 0x50, 0x53, 0x54, 0x58, 0x5C,
                 0x80, 0x84, 0x88, 0x8A, 0x8C, 0x8F, 0x90, 0x94, 0xB0, 0xB4, 0xB8}      # 0x80..: x87 memory forms
                                                                             # 0x08: VA->PA probe (stock 0x11ae70)
# Molecules copied verbatim from stock CMS 4.3.0#7 into the hardware TLB handlers (m68k040_hwtlb, CMIT=0):
# the vec1 return bundle (BRU_IND_00, stock 0x11b220) and the IRAM slot's branch to stock 0x11b0a0.
STOCK_MOLECULES = {(0x00800000, 0x94800003, 0x14800003, 0x03B00600), (0x80023614, 0x74800003),
                   (0x44000000, 0x54800003)}       # (ROLLBK)
# ALU0 operations in the ALU1 slot: only those the RV32 JIT's translations of the benchmark kernels run there,
# i.e. that the VAIO has executed with correct checksums (results/vaio-rv32-hwtlb-bench-20261218.log; OR
# immediate, 0x13B, in its soft-TLB probe: results/vaio-rv32-perf-s4-bench-20261218.log).
ALU0_IN_ALU1 = {0x100, 0x103, 0x118, 0x11B, 0x120, 0x123, 0x130, 0x138, 0x13B}
_EXT8 = 0x0C8                   # sign / zero extension: another set of forms in each ALU (quirk 5.1), see _ext_bits
_FULL_ALU1 = ALU0_IN_ALU1 | {0x048, 0x050, 0x058, 0x07B, 0x088, 0x08B, 0x090, 0x093, 0x098, 0x09B, 0x0A3}


class Atom:
    """One decoded operation: kind, destination, sources {name: reg}, immediate."""

    __slots__ = ("unit", "op", "d", "x", "y", "imm", "k")

    def __init__(self, unit: str, w: int, imm: int | None = None) -> None:
        self.unit = unit
        self.op = (w >> 20) & 0x1FF
        self.d, self.x, self.k = (w >> 14) & 63, (w >> 8) & 63, w & 3
        self.y = (w >> 2) & 63
        self.imm = (w & 0xFF) if imm is None else imm


def decode(w0: int, w1: int, w2: int = 0, w3: int = 0) -> tuple[list[Atom], int | None]:
    """(atoms, branch word or None) of a 64-bit molecule, or a 128-bit one (`words`)."""
    form = (w1 >> 29) & 3
    atoms: list[Atom] = []
    branch = None
    if form == 0:                                # {branch or literal, ALU0, ALU1, memory}
        if not w3:
            raise ValueError(f"128-bit molecule without its second half: {w0:08x} {w1:08x}")
        atoms, branch = decode(w0, (w1 & 0x1FFFFFFF) | (0x60000000 if w1 >> 31 else 0x40000000))
        return atoms + decode(w2, (w3 & 0x1FFFFFFF) | 0x20000000)[0], branch
    lo = w1 & 0x1FFFFFFF
    lo_op = (lo >> 20) & 0x1FF
    if form == 2 and lo_op in _LIT_OPS:
        atoms.append(Atom("lit", lo, w0))
        return atoms, None
    if form == 3:
        branch = w0
    elif (w0 >> 29) == 0:
        if (w0 >> 20) & 0x1FF != NOP:
            atoms.append(Atom("alu1", w0))
    else:
        atoms.append(Atom("sys", w0))
        atoms[-1].op = w0 >> 20
    if lo_op != NOP and not (form == 1 and lo == LSU_NOP):
        atoms.append(Atom("lsu" if form == 1 else "alu0", lo))
    return atoms, branch


def words(code: bytes, off: int) -> tuple[int, ...]:
    """The words of the molecule at `off`: 4 for a 128-bit one (16-byte aligned), else 2."""
    w = struct.unpack_from("<II", code, off)
    if w[1] and not (w[1] >> 29) & 3 and not off & 15 and off + 16 <= len(code):
        return struct.unpack_from("<4I", code, off)
    return w


def _ext_bits(a: Atom) -> int:
    """Source bits of a well-formed sign or zero extension (op 0x0C8), else 0."""
    if a.op != _EXT8 or a.k != 3:
        return 0
    if a.unit == "alu0":                         # zext8 d,y (x = 63) / sext8 d,x (y = x)
        return 8 if a.x in (63, a.y) and a.y < SINK else 0
    return 16 if a.unit == "alu1" and a.y == 0 and a.x < SINK else 0


def narrow_or_unknown(a: Atom) -> str | None:
    """Why this ALU operation is not a known full-width one (None: it is).  Width field: the two low
    opcode bits of immediate forms, the two low bits of the word of register forms; 3 = 32 bits."""
    if a.unit == "lit":
        return None                              # decode() only takes the 32-bit literal forms
    if a.unit == "lsu":                          # sub-word loads of these: followed by audit_code
        return None if a.op in _LOADS_STORES else f"memory op {a.op:#x}"
    if a.unit == "sys":                          # CSR reads are 32 bits wide with width code 3
        return None if a.op not in (0x460, 0x4E0) or a.k == 3 else f"CSR read width code {a.k}"
    if a.op == _EXT8:
        return None if _ext_bits(a) else f"{a.unit} EXT8/SEXT form x={a.x} y={a.y} k={a.k}"
    if a.op & 3 == 0 and a.k != 3:
        return f"{a.unit} op {a.op:#x} width code {a.k}"
    return None if a.op in (_FULL_ALU0 if a.unit == "alu0" else _FULL_ALU1) else f"{a.unit} op {a.op:#x}"


def audit_widths(code: bytes, base: int, *, only: Iterable[tuple[int, int]] = (),
                 data: Iterable[tuple[int, int]] = ()) -> list[str]:
    """Narrow or unknown ALU operations (and misaligned 128-bit molecules) in `code`.  Words with
    w1 = 0 (unused memory) and the ranges in `data` are skipped."""
    yes, no, bad = list(only), list(data), []
    for lo, hi in yes or [(base, base + len(code))]:
        nxt = lo
        for pc in range(lo, hi, 8):
            if pc < nxt or any(p <= pc < q for p, q in no):
                continue
            m = words(code, pc - base)
            w0, w1 = m[:2]
            if not w1:                       # unused memory or old CMS data in an alignment gap:
                continue                     # every molecule we emit has form or operation bits in w1
            if m in STOCK_MOLECULES:
                nxt = pc + 4 * len(m)
                continue
            if (w1 >> 29) & 3 == 0 and (len(m) == 2 or not m[3] >> 31 or (m[3] >> 29) & 3):
                bad.append(f"{pc:#x}: malformed 128-bit molecule {w0:08x} {w1:08x}")
                continue
            nxt = pc + 4 * len(m)
            bad += [f"{pc:#x}: {why} ({w0:08x} {w1:08x})" for a in decode(*m)[0]
                    if (why := narrow_or_unknown(a))]
    return bad


def is_subword_load(a: Atom) -> int:
    """Valid result bits of a sub-word load, else 0."""
    if a.unit == "lsu" and a.op in (0x40, 0x50, 0x58) and a.k in (1, 2):
        if a.op != 0x40 and a.x != 18:
            return 0
        return 8 * a.k
    return 0


def _step(a: Atom, r: int, n: int) -> tuple[str | None, int | None, bool]:
    """Effect of atom `a` on the fact (r, n): (violation, new valid bits of a.d, d overwritten)."""
    def spread(v: int) -> tuple[str | None, int | None, bool]:
        return (None, v if v < 32 else None, True) if v > 0 else ("only stale bits used", None, True)

    if a.unit == "lit":
        if a.x != r:
            return None, None, a.d != SINK
        if a.op in _LIT_AND:
            return None, (None if a.imm >> n == 0 else n), True
        if a.op in _LIT_TEST:
            return (None if a.imm >> n == 0 else f"test with mask {a.imm:#x}"), None, False
        if a.op in _LIT_LOW:
            return None, n, True
        return "compare", None, False
    if a.op == _EXT8 and a.unit in ("alu0", "alu1"):
        if r != (a.y if a.x == ZERO else a.x):   # (y = r0 of sext16 is no operand)
            return None, None, a.d not in (SINK, ZERO)
        return None, (None if n >= _ext_bits(a) else n), True
    if a.unit == "alu0" or (a.unit == "alu1" and (a.op & ~3) not in (0x088, 0x090, 0x098, 0x078, 0x094)):
        rr = a.op & 3 == 0
        used = a.x == r or (rr and a.y == r)
        if not used:
            return None, None, a.d not in (SINK, ZERO)
        if a.op in _IMM_TEST:
            m = a.imm if a.imm < 0x80 else a.imm | 0xFFFFFF00
            return (None if m >> n == 0 else f"test with mask {m:#x}"), None, False
        if a.d == SINK:
            return "compare", None, False
        if a.op in _AND_IMM:
            m = a.imm if a.imm < 0x80 else a.imm | 0xFFFFFF00
            return None, (None if m >> n == 0 else n), True
        if a.op in _LOWBITS_RR or a.op in _LOWBITS_IMM:
            return None, n, True
        return f"ALU op {a.op:#x}", None, True
    if a.unit == "alu1":
        if a.x != r and not (a.op & 3 == 0 and a.y == r):
            return None, None, True
        if a.x == r and a.op == 0x093:      # shli
            return spread(n + a.imm)
        if a.x == r and a.op in (0x09B, 0x08B):   # shri / srai
            return spread(n - a.imm)
        return f"shift op {a.op:#x}", None, True
    if a.unit == "lsu":
        if a.op in (0x40, 0x50, 0x58, 0x43, 0x53, 0x08):
            by_reg = a.op in (0x40, 0x50, 0x58, 0x08)
            return ("load address" if by_reg and a.y == r else None), None, True
        if a.op in (0x44, 0x54, 0x5C, 0x47):
            if a.op != 0x47 and a.y == r:
                return "store address", None, False
            width = 8 << (a.k - 1) if a.op != 0x47 else 32
            return (f"{width}-bit store" if a.x == r and width > n else None), None, False
        if a.op == 0x24:
            return ("flushc address" if a.y == r else None), None, False
        return None, None, False
    if a.unit == "sys" and a.op in (0x468, 0x4E8):      # special register writes
        return ("special register" if a.y == r else None), None, False
    if a.unit == "sys" and a.op in (0x460, 0x4E0):      # ... and reads
        return None, None, True
    return None, None, False


def _flow(pc: int, branch: int | None, nxt: int) -> tuple[list[int], bool]:
    """(successors, is_return) of the molecule at `pc`, the next one being at `nxt`."""
    if branch is None:
        return [nxt], False
    top = branch >> 29
    tgt = (branch & 0x7FFFFF) << 3
    if top in (5, 6) or (top == 4 and branch & 0x02000000):     # conditional branch / call
        return [tgt, nxt], False
    if top == 4:
        return [tgt], False
    return ([], True) if branch in (0, 0x02000000) else ([], False)


def follow(read: Callable[[int], tuple[int, ...] | None], pc0: int, *, limit: int = 200_000,
           exits: Callable[[int], bool] | None = None,
           edge: Callable[[int, int, int, int | None], bool | None] | None = None) -> list[str]:
    """Violations of every sub-word load in the molecule at `pc0`.  `exits(pc)`: pc is outside the
    code under test and nothing stale may reach it (template ends).  `edge(pc, successor, register,
    called routine or None)`: False: the stale register does not matter there, None: it may not get there, True: follow it."""
    m = read(pc0)
    assert m is not None
    atoms, br = decode(*m)
    work: list[tuple[int, int, int]] = []
    for a in atoms:
        n = is_subword_load(a)
        if n and a.d < SINK:
            work += [(s, a.d, n) for s in _flow(pc0, br, pc0 + 4 * len(m))[0]]
    seen: set[tuple[int, int, int]] = set()
    bad: list[str] = []
    while work:
        fact = work.pop()
        if fact in seen:
            continue
        seen.add(fact)
        if len(seen) > limit:
            bad.append(f"load at {pc0:#x}: too many paths")
            break
        pc, r, n = fact
        if exits is not None and exits(pc):
            bad.append(f"load at {pc0:#x}: r{r} leaves the template with only {n} valid bits")
            continue
        m = read(pc)
        if m is None:
            continue
        atoms, br = decode(*m)
        killed = False
        facts: list[tuple[int, int]] = []
        for a in atoms:
            why, v, writes = _step(a, r, n)
            if why:
                bad.append(f"load at {pc0:#x}: r{r} ({n} valid bits) -> {why} at {pc:#x}")
            if writes and a.d < SINK and v is not None:
                facts.append((a.d, v))
            if writes and a.d == r:
                killed = True
        if not killed:
            facts.append((r, n))
        succ, is_ret = _flow(pc, br, pc + 4 * len(m))
        if is_ret:
            bad += [f"load at {pc0:#x}: function result r{q} has only {v} valid bits at {pc:#x}"
                    for q, v in facts if q == R_RET]
        call = (br & 0x7FFFFF) << 3 if br is not None and br >> 25 == 0x41 else None
        for s, (q, v) in ((s, f) for s in succ for f in facts):
            go = edge is None or edge(pc, s, q, call)
            if go:
                work.append((s, q, v))
            elif go is None:
                bad.append(f"load at {pc0:#x}: r{q} ({v} valid bits) goes from {pc:#x} to {s:#x}")
    return sorted(set(bad))


def reader(code: bytes, base: int) -> Callable[[int], tuple[int, ...] | None]:
    def read(pc: int) -> tuple[int, ...] | None:
        o = pc - base
        return words(code, o) if 0 <= o <= len(code) - 8 else None
    return read


def subword_sites(code: bytes, base: int) -> list[int]:
    out = []
    nxt = 0
    for o in range(0, len(code) - 7, 8):
        if o < nxt:
            continue
        m = words(code, o)
        nxt = o + 4 * len(m)
        w = m[3] if len(m) == 4 else m[1]
        if (len(m) == 4 or (w >> 29) & 3 == 1) and is_subword_load(Atom("lsu", w & 0x1FFFFFFF)):
            out.append(base + o)
    return out


def audit_code(code: bytes, base: int, *, skip: Iterable[tuple[int, int]] = (),
               only: Iterable[tuple[int, int]] = (),
               edge: Callable[[int, int, int, int | None], bool | None] | None = None) -> tuple[int, list[str]]:
    """(sub-word loads checked, violations).  `skip`: address ranges that are not code as it runs
    (stored templates, whose branches are placeholders: audit_templates covers them).  `only`:
    check loads in these ranges, e.g. the JIT's code cache in a memory dump; paths may leave them.
    `edge`: see `follow`."""
    read, no, yes = reader(code, base), list(skip), list(only)
    sites = [pc for pc in subword_sites(code, base) if not any(lo <= pc < hi for lo, hi in no)
             and (not yes or any(lo <= pc < hi for lo, hi in yes))]
    return len(sites), [v for pc in sites for v in follow(read, pc, edge=edge)]


def _swap_as_extension(m: tuple[int, ...] | None) -> tuple[int, ...] | None:
    """The byte swap operations of m68k040_jit_opt (it replaces them before anything runs): the swap of a halfword
    reads what a zero extension reads, and OP_BSW16's undefined upper half may only be stored as a halfword."""
    if m is None or (m[1] >> 20) & 0x1FF not in (0x1C1, 0x1C2):
        return m
    x, d = (m[1] >> 8) & 63, (m[1] >> 14) & 63
    return (0x0C8 << 20 | d << 14 | x << 8 | 3, (m[1] & 0xE0000000) | NOP << 20, *m[2:])     # zext16 d,x


def audit_templates(templates: dict) -> tuple[int, list[str]]:
    """Stored templates: a stale register may not leave one through its end or any branch."""
    bad, count = [], 0
    for t in templates.values():
        read = reader(t.code, 0)
        ext = {4 * w for _k, w, _e, _p in t.patches if _k in ("b", "w")} | {4 * w for w, _ in t.ext.values()}
        # In raw HW-TLB templates, the branch right after a VA load is a trap-divert annotation consumed by
        # m68k040_jit_opt; on a trap the load does not write its destination (quirk 3.5), and on a hit execution
        # always falls through to the mask/swap.
        traps = {pc + 4 * len(m) for pc in subword_sites(t.code, 0)
                 if getattr(t, "raw", False) and (m := read(pc)) is not None}

        def rd(pc: int, read=read, ext=ext, traps=traps) -> tuple[int, ...] | None:
            m = _swap_as_extension(read(pc))
            if m is not None and pc in traps and pc in ext:
                return (NOP << 20, 0xC0000000 | (NOP << 20))
            if m is not None and pc in ext:          # leaves the template: send it past the end
                return (m[0] & 0xFF800000) | 0x7FFFFF, *m[1:]
            return m
        for pc in subword_sites(t.code, 0):
            count += 1
            bad += [f"template {t.name}: {v}" for v in follow(rd, pc, exits=lambda p, e=len(t.code): p >= e)]
    return count, bad
