"""Static checks of what the 68040 JIT wrote to its code cache (a dump of native code memory after a run:
-M vaio-c1msx,code-dump=FILE of the silicon branch of qemu-tm5).  qemu-tm5 has no latencies, so a scheduling
mistake is only visible here and on the real machine.

  - only full-width ALU operations, in a slot that has them; well-formed, aligned 128-bit molecules
  - no use of the upper bits of a sub-word load (quirk 2.1)
  - register write -> address or value of an access: 3 molecules; load -> use or overwrite of its register: 3;
    store -> load: 3, except d=56 -> x=48 (quirk 5.7); along every path, also into and out of the exit stubs and into the shared routines
  - no molecule writes a register twice
  - an access through the hardware TLB has CMIT=1 and no branch in its molecule (not tried on the VAIO)"""

from __future__ import annotations

import struct

from m68k040_jit import J_COLD, J_COLD2, J_COLD2_END, J_COLD_END, J_HOT, J_HOT_END, SS_MOL, SS_VAL, XA, XB, XH, XI, XV, XW
from m68k040_stage2 import M040_CODE_BASE
from m68k_stage2_bus import R_LR, R_TMP, R_TMP2, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5
from tm5_subword_audit import LSU_NOP, NOP, SINK, Atom, _flow, audit_code, audit_widths, decode, words

SCRATCH = frozenset((SS_VAL, XA, XB, XH, XI, XV, XW, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5, R_TMP, R_TMP2, R_LR))
_LOAD, _STORE = 0x40, 0x44
_LSU_NOP_OP = (LSU_NOP >> 20) & 0x1FF
_DELAY = 3
_REDIRECTED = 0xE0000000 | 0x103 << 20 | SS_MOL << 14 | 63 << 8       # {branch | SS_MOL = 0}


class _Mol:
    """Registers read (by an access / by an ALU operation), written, loaded; store, load, what follows."""

    def __init__(self, pc: int, w: tuple[int, ...]) -> None:
        atoms, br = decode(*w)
        self.lsu_rd: set[int] = set()
        self.alu_rd: set[int] = set()
        self.wr: list[int] = []
        self.ld: set[int] = set()
        self.st_local: set[int] = set()
        self.fild_local: set[int] = set()
        self.store = self.load = self.va = self.near = self.other = False
        self.imul = self.fist_local = self.fpu = False
        self.fpu_rd: set[int] = set()
        self.fpu_wr: set[int] = set()
        self.wide = len(w) == 4
        self.branch = br
        self.succ, _ = _flow(pc, br, pc + 4 * len(w))
        for a in atoms:
            self._atom(a)

    def _atom(self, a: Atom) -> None:
        if a.unit == "lsu":
            if a.op in (_LOAD, 0x50, 0x58):
                self.lsu_rd.add(a.y)
                self.ld.add(a.d)
                self.wr.append(a.d)
                self.load = True
                self.va = a.op == _LOAD and a.x in (32, 48)
                self.near = a.op == _LOAD and a.x == 48
            elif a.op in (_STORE, 0x54, 0x5C):
                self.lsu_rd |= {a.x, a.y}
                self.store = True
                self.va = a.op == _STORE and a.d in (40, 56)
                self.near = a.op == _STORE and a.d == 56
            elif a.op == 0x47:
                self.lsu_rd.add(a.x)
                self.st_local.add(a.imm)
            elif a.op == 0x53:
                self.wr.append(a.d)
            elif a.op == 0x8A:
                self.fild_local.add(a.imm)
            elif a.op == 0x8F:
                self.fist_local = True
            elif a.op != _LSU_NOP_OP:
                self.other = True
            return
        if a.op == NOP:
            return
        if a.unit == "sys":
            if a.op in (0x860, 0x868):
                self.imul = True
            elif 0x320 <= a.op <= 0x3EF:
                self.fpu = True
                if a.op != 0x3EC:
                    self.fpu_rd.add(a.x & 31)
                self.fpu_rd.add(a.y & 31)
                if a.op not in (0x358, 0x35C):
                    self.fpu_wr.add(a.d & 31)
            else:
                self.other = True
            return
        self.alu_rd.add(a.x)
        if a.op & 3 == 0:
            self.alu_rd.add(a.y)
        if a.d < SINK:
            self.wr.append(a.d)


def audit_latencies(mem: bytes, base: int = M040_CODE_BASE,
                    only: list[tuple[int, int]] | None = None) -> tuple[int, list[str]]:
    """(molecules, violations) of the code cache"""
    cache: dict[int, _Mol | None] = {}

    def mol(pc: int) -> _Mol | None:
        if pc not in cache:
            off = pc - base
            w = words(mem, off) if 0 <= off <= len(mem) - 16 else (0, 0)
            cache[pc] = _Mol(pc, w) if w[1] else None
        return cache[pc]

    bad: list[str] = []
    n = 0
    for lo, hi in (only if only is not None else [(J_HOT, J_COLD_END)]):
        pc = lo
        while pc < hi:
            w = words(mem, pc - base)
            if not w[1]:
                pc += 8
                continue
            m = mol(pc)
            assert m is not None
            n += 1
            real = [r for r in m.wr if r < SINK]
            if len(set(real)) != len(real):
                bad.append(f"{pc:#x}: register written twice")
            if m.va and m.branch is not None:
                bad.append(f"{pc:#x}: hardware TLB access next to a branch")
            if m.va and not w[-1] >> 31:
                bad.append(f"{pc:#x}: hardware TLB access without CMIT")
            if m.imul and m.wide:
                bad.append(f"{pc:#x}: IMULS/IMULUS in 128-bit form=0 molecule")
            if m.fpu and m.wide:
                bad.append(f"{pc:#x}: FPU ALU1 in 128-bit form=0 molecule")
            front = {pc}
            max_d = 5 if (m.imul or m.fpu) else _DELAY
            for dist in range(1, max_d):
                front = {s for p in front if (q := mol(p)) is not None for s in q.succ}
                for p in front:
                    if (q := mol(p)) is None:
                        continue
                    if dist < _DELAY:
                        for r in set(real) & q.lsu_rd:
                            bad.append(f"{pc:#x} -> {p:#x}: r{r} is an address or value {dist} after it was written")
                        for r in m.ld & (q.alu_rd | set(q.wr)) - {SINK, 63}:
                            bad.append(f"{pc:#x} -> {p:#x}: r{r} used or overwritten {dist} after its load")
                        if m.store and q.load and not (m.near and q.near):
                            bad.append(f"{pc:#x} -> {p:#x}: load {dist} after a store")
                    if dist < 2 and (m.st_local & q.fild_local):
                        bad.append(f"{pc:#x} -> {p:#x}: FILD.local {dist} after ST.local")
                    if dist < 2 and m.fild_local and q.imul:
                        bad.append(f"{pc:#x} -> {p:#x}: IMUL {dist} after FILD.local")
                    if m.imul and q.fist_local:
                        bad.append(f"{pc:#x} -> {p:#x}: FIST.local {dist} after IMUL (need >= 5)")
                    if dist < 4 and (m.fpu_wr & q.fpu_rd):
                        bad.append(f"{pc:#x} -> {p:#x}: FPU RAW hazard at dist {dist} (need >= 4)")
                    if m.fpu and q.branch is not None and (q.branch >> 24) == 0x82:
                        bad.append(f"{pc:#x} -> {p:#x}: CALL {dist} after FPU op (need >= 5)")
            pc += 4 * len(w)
    return n, bad


def audit_cache(mem: bytes, syms: dict[str, int], base: int = M040_CODE_BASE, *,
                hot: int | None = None, cold: int | None = None, cold1: int | None = None) -> tuple[int, int, list[str]]:
    """(molecules, sub-word loads, violations) of the code cache in the dump `mem` of the build with `syms`"""
    def at(*names: str) -> list[int]:
        return [syms[f"jm_{n}"] for n in names]

    ss = at("ss1", "ss2", "ss4")                               # (these save and restore what they use)
    mat = at("add", "asl", "cmp", "dyn", "logic", "rot", "shf", "sub", "xout")
    lh, prn = at("lh1", "lh2", "lh4", "lhp2", "lhp4"), at("prn", "pwn", "pw1")
    sets = {**dict.fromkeys(lh, XV), **dict.fromkeys(prn, XI)}
    args = {**dict.fromkeys(ss, (SS_VAL,)), **dict.fromkeys(mat, ()), **dict.fromkeys(lh, (XI,)), **dict.fromkeys(prn, (XA, XB)),
            **dict.fromkeys(at("shp1", "shp2", "shp4"), (XI, XV)), syms["js_shift"]: (R_V0, R_V1, R_V2, R_V3),
            syms["jcc_sr"]: (R_V0,), syms["hw_mul64"]: (XW,),
            **({syms[k]: v for k, v in (("jf_begin", (R_V0, R_V1)), ("jf_load_w9", (R_V0, R_V1)),
                                        ("jf_commit", (R_V0, R_V1, R_V2)), ("jcc_fp", (R_V0,))) if k in syms}),
            **({syms["jprof_enter"]: (R_V4,)} if "jprof_enter" in syms else {})}

    def edge(pc: int, to: int, reg: int, call: int | None) -> bool | None:
        """Scratch registers are dead where translated code is left for good, everything else is exact there.
        Over a call only XA, XB, XI, XV, XW live on, unless the routine sets them."""
        if not (J_HOT <= pc < J_COLD_END or J_COLD2 <= pc < J_COLD2_END):
            return True
        if call is not None and to == call:
            return reg not in SCRATCH or reg in args.get(call, SCRATCH)
        if call is not None:
            return (call in ss and reg != SS_VAL) or reg not in SCRATCH or (reg in (XA, XB, XI, XV, XW) and sets.get(call) != reg)
        if J_HOT <= to < J_COLD_END or J_COLD2 <= to < J_COLD2_END:
            return True
        return False if reg in SCRATCH else None

    # live code regions only (after a cache flush, bytes past HOT/COLD are stale pre-flush code)
    hot_hi = hot if hot is not None and J_HOT <= hot <= J_HOT_END else J_HOT_END
    cold_hi = cold if cold is not None and J_COLD <= cold <= J_COLD_END else J_COLD_END
    cold2 = J_COLD2
    if cold is not None and J_COLD2 <= cold <= J_COLD2_END:    # the first part is full
        cold2, cold_hi = cold, cold1 or J_COLD_END
    # stores that jm_ss_redir sent straight to their stub: if the molecule had 128 bits, its second half is dead
    code = bytearray(mem)
    code[hot_hi - base:J_HOT_END - base] = bytes(J_HOT_END - hot_hi)
    code[cold_hi - base:J_COLD_END - base] = bytes(J_COLD_END - cold_hi)
    for off in range(J_HOT - base, hot_hi - base, 16):
        _w0, w1, _w2, w3 = struct.unpack_from("<4I", code, off)
        if w1 == _REDIRECTED and w3 >> 29 == 4:
            code[off + 8:off + 16] = bytes(8)
    mem = bytes(code)
    only = [(J_HOT, hot_hi), (J_COLD, cold_hi), (J_COLD2, min(cold2, base + len(mem) - 16))]     # (QEMU's dump ends at 0xC00000)
    loads, bad = audit_code(mem, base, only=only, edge=edge)
    n, late = audit_latencies(mem, base, only=only)
    return n, loads, bad + audit_widths(mem, base, only=only) + late


__all__ = ["audit_cache", "audit_latencies"]
