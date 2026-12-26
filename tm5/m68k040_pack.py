"""Instruction packer for the hand-written shared routines of the 68040 JIT.

`M68k040Asm` puts one operation in every molecule.  `PackAsm` takes the same calls, moves every
operation of a basic block to the earliest molecule its operands and the silicon rules allow, and
emits 64-bit molecules ({ALU1|ALU0}, {literal|ALU0}, {ALU1|LSU}, {BRU|ALU0}) or 16-byte aligned
128-bit ones.  The rules are the ones `rv32_jit_vliw._PackedAsm` proved on the VAIO (docs/
TM5800-REAL-SILICON-QUIRKS.md):

  - shifts, rotates and shladd only in ALU1, literals only in ALU0 (and not next to a branch)
  - register write -> use by a load / store as address or value: 3 molecules
  - load -> use or overwrite of the register: 3 molecules, also across branches, calls, returns
  - store -> load: 3 molecules
  - compare -> conditional branch: the next molecule or later
  - MTLR -> return: MTLR_RET_GAP (5) molecules in between, which other operations may fill (quirk 1.4)

Differences to `_PackedAsm`: pipeline state is tracked through forward branches to local labels (all
its sources are known when the label is placed), and it is checked at backward ones.  A routine starts
in the worst state a caller can leave: every register and memory written in the molecule before, no
load in flight.  It may return (`ret`) with ALU results and stores still in flight, so it must only be
called from code templates, which assume that state too; use `ret(drain=True)` otherwise.

Writing two operations that only have to be in program order is enough; `par=` puts one more ALU
operation into the molecule of a branch (executed whether the branch is taken or not).
"""

from __future__ import annotations

import struct

from cms_mod_loader import TM5_NOP
from m68k040_stage2 import M68k040Asm
from rv32_stage2_cms import MTLR_RET_GAP
from tm5_subword_audit import ALU0_IN_ALU1

_LSU_NOP = 0x03B00600
_FENCE = 0x02C00003
_FAR = -100
_FLAG_OPS = frozenset((0x150, 0x153, 0x160, 0x163, 0x170, 0x173, 0x178, 0x17B, 0x1E3, 0x1F3))
_LOADS = (0x040, 0x050)
_N = 64


class _Mol:
    __slots__ = ("alu0", "flex0", "lit", "alu1", "lsu", "bru", "label")

    def __init__(self) -> None:
        self.alu0 = self.lit = self.alu1 = self.lsu = self.bru = None
        self.flex0 = False
        self.label = None                  # target of bru

    def wide(self) -> bool:
        if self.bru is not None:
            return self.alu1 is not None or self.lsu is not None
        if self.lsu is not None:
            return self.alu0 is not None
        return self.lit is not None and self.alu1 is not None


class _State:
    """Cycles of the last register writes / loads / store, relative to the start of a basic block."""

    def __init__(self, wr: int = _FAR, st: int = _FAR) -> None:
        self.wr = [wr] * _N
        self.ld = [_FAR] * _N
        self.st = st
        self.fl = self.lr = _FAR           # last compare, last MTLR

    def shifted(self, by: int) -> "_State":
        s = _State()
        s.wr = [c - by for c in self.wr]
        s.ld = [c - by for c in self.ld]
        s.st, s.fl, s.lr = self.st - by, self.fl - by, self.lr - by
        return s

    def merge(self, o: "_State") -> None:
        self.wr = [max(a, b) for a, b in zip(self.wr, o.wr)]
        self.ld = [max(a, b) for a, b in zip(self.ld, o.ld)]
        self.st, self.fl, self.lr = max(self.st, o.st), max(self.fl, o.fl), max(self.lr, o.lr)

    def covers(self, o: "_State") -> bool:
        return (all(a >= min(b, -1) or b < -2 for a, b in zip(self.wr, o.wr))
                and all(a >= b or b < -2 for a, b in zip(self.ld, o.ld)) and (self.st >= o.st or o.st < -2)
                and (self.lr >= o.lr or o.lr < -MTLR_RET_GAP))


class PackAsm(M68k040Asm):
    def __init__(self, base: M68k040Asm) -> None:
        super().__init__()
        self._base = base
        self._mols: list[_Mol] = []
        self._cur: _State | None = None        # None: unreachable (after an unconditional branch)
        self._rd = [_FAR] * _N
        self._frd = _FAR                       # last molecule reading the flags
        self._floor = 0                        # nothing may be placed before this molecule
        self._last_lsu = _FAR
        self._pending: dict[str, _State] = {}  # forward branches: state at the target
        self._loops: dict[str, _State] = {}
        self.stats = [0, 0, 0]                 # molecules, of these 128-bit, operations
        self._sites: list[tuple[int, str]] = []  # (molecule, label) of hardware-TLB accesses

    def uid(self, prefix: str = "L") -> str:
        return self._base.uid(prefix)

    # ---- placement ----
    def _mol(self, c: int) -> _Mol:
        while len(self._mols) <= c:
            self._mols.append(_Mol())
        return self._mols[c]

    def _earliest(self, reads, writes, *, lsu: bool = False, wfl: bool = False) -> int:
        s = self._cur
        assert s is not None, "unreachable code"
        e = self._floor
        for r in reads:
            if r < 62:
                e = max(e, s.wr[r] + (3 if lsu else 1), s.ld[r] + 3)
        for r in writes:
            if r < 62:
                e = max(e, s.wr[r] + 1, s.ld[r] + 3, self._rd[r])
        if wfl:
            e = max(e, s.fl + 1, self._frd)
        return e

    def _done(self, c: int, reads, writes, *, load: bool = False, wfl: bool = False) -> None:
        s = self._cur
        for r in reads:
            if r < 62:
                self._rd[r] = max(self._rd[r], c)
        for r in writes:
            if r < 62:
                s.wr[r] = c
                if load:
                    s.ld[r] = c
        if wfl:
            s.fl = c
        self.stats[2] += 1

    @staticmethod
    def _regs(atom: int) -> tuple[int, int, int, int]:
        return (atom >> 20) & 0x1FF, (atom >> 14) & 63, (atom >> 8) & 63, (atom >> 2) & 63

    def alu0(self, atom: int, *, commit: bool | None = None) -> None:
        op, d, x, y = self._regs(atom)
        if op == 0x14B:
            return
        reads, wfl = ((x, y) if (op & 3) == 0 else (x,)), op in _FLAG_OPS
        flex = op in ALU0_IN_ALU1
        c = self._earliest(reads, (d,), wfl=wfl)
        while True:
            m = self._mol(c)
            if m.alu0 is None:
                m.alu0, m.flex0 = atom, flex
                break
            if m.alu1 is None and flex:        # (compares stay in ALU0)
                m.alu1 = atom
                break
            c += 1
        self._done(c, reads, (d,), wfl=wfl)

    def alu0_lit(self, atom: int, literal: int, *, commit: bool | None = None) -> None:
        op, d, x, _ = self._regs(atom)
        wfl = op in _FLAG_OPS
        c = self._earliest((x,), (d,), wfl=wfl)
        while True:
            m = self._mol(c)
            if m.alu0 is not None and m.flex0 and m.lit is None and m.alu1 is None:
                m.alu1, m.alu0 = m.alu0, None
            if m.alu0 is None:
                m.alu0, m.lit, m.flex0 = atom, literal & 0xFFFFFFFF, False
                break
            c += 1
        self._done(c, (x,), (d,), wfl=wfl)

    def alu1(self, slot1_word: int, *, commit: bool | None = None) -> None:
        w = slot1_word & 0xFFFFFFFF
        op, d, x, y = self._regs(w)
        if w == TM5_NOP:
            return
        if (w & 0xFFFC3FFF) == 0x46003A03:     # MFLR
            reads, writes = (), (d,)
            c = self._earliest(reads, writes)
            assert self._state_is_not_entry(c), "MFLR in the first molecule of a routine"
        else:
            assert (w >> 29) == 0, f"unsupported ALU1 word {w:#x}"
            reads, writes = ((x, y) if (op & 3) == 0 else (x,)), (d,)
            c = self._earliest(reads, writes)
        while self._mol(c).alu1 is not None:
            c += 1
        self._mol(c).alu1 = w
        self._done(c, reads, writes)

    def _state_is_not_entry(self, c: int) -> bool:
        return c > 0 or len(self._mols) > 1 or not self._at_entry

    def lsu(self, atom: int, *, commit: bool | None = None) -> None:
        op, d, x, y = self._regs(atom)
        s = self._cur
        if atom == _FENCE:
            c = max(len(self._mols), self._floor)
            self._mol(c).lsu = atom
            s.st, self._floor = _FAR, c + 1
            return
        if op in _LOADS:
            reads, writes = (y,), (d,)
            c = max(self._earliest(reads, (), lsu=True), self._earliest((), writes), s.st + 3)
        else:
            assert op == 0x044 and d in (12, 16, 24, 28, 56), f"unsupported LSU atom {atom:#x}"
            reads, writes = (x, y), ()
            c = self._earliest(reads, (), lsu=True)
        c = max(c, self._last_lsu + 1)
        while self._mol(c).lsu is not None:
            c += 1
        self._mol(c).lsu = atom
        self._last_lsu = c
        self._done(c, reads, writes, load=op in _LOADS)
        if op not in _LOADS:
            s.st = c

    def site(self, stub: str, *, store: bool = False) -> None:
        """The access just placed goes through the hardware TLB: its molecule gets a label, entered with
        `stub` in the fault map (m68k040_hwtlb: base.hwt_sites; `store`: the access is a store).  Nothing
        placed after this goes before that molecule, so a divert sees no later operation done."""
        c = self._last_lsu
        name = self.uid("hws")
        self._sites.append((c, name))
        self._base.hwt_sites.append((name, stub, store))
        self._floor = max(self._floor, c)

    def ld8_raw(self, d: int, addr_reg: int) -> None:
        """8-bit load; the upper bits of d are dirty on silicon."""
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (16 << 8) | ((addr_reg & 63) << 2) | 1)

    def nop(self, *, commit: bool | None = None) -> None:
        return

    def mtlr(self, y: int, *, commit: bool | None = None) -> None:
        """%link = y.  `_branch` keeps returns away.  Issue it as early as y is known: what follows fills the gap.
        The target of an `ext` conditional branch in the gap must not call or return in its first 5 molecules."""
        c = max(self._earliest((y,), ()), 0)
        while self._mol(c).alu1 is not None:
            c += 1
        self._mol(c).alu1 = 0x46803A03 | (y << 2)
        self._done(c, (y,), ())
        self._cur.lr = c

    # ---- branches ----
    def _drain_cycle(self, c: int, *, full: bool) -> int:
        s = self._cur
        c = max(c, max(s.ld) + 2)
        if full:
            c = max(c, max(s.wr) + 2, s.st + 2)
        return c

    def _branch(self, word: int, label: str | None, par, *, cond: bool, local: bool, full: bool) -> None:
        s = self._cur
        assert s is not None, "unreachable branch"
        c = max(self._floor, len(self._mols) - 1, 0)
        if cond:
            c = max(c, s.fl + 1)
        if not local:
            c = self._drain_cycle(c, full=full)
            if not cond:                       # a return, or a branch or call to where one may follow
                c = max(c, s.lr + MTLR_RET_GAP + (word == 0))
        while self._mol(c).bru is not None or self._mol(c).lit is not None:
            c += 1
        m = self._mol(c)
        if par is not None:                    # one operation executed with the branch
            t = PackAsm(self._base)
            t._cur = _State()
            par(t)
            assert len(t._mols) == 1 and t._mols[0].alu0 is not None and t._mols[0].lit is None
            at = t._mols[0].alu0
            op, d, x, y = self._regs(at)
            reads, wfl = ((x, y) if (op & 3) == 0 else (x,)), op in _FLAG_OPS
            need = self._earliest(reads, (d,))
            while need > c or self._mol(c).alu0 is not None:
                if self._mol(c).alu0 is not None and self._mol(c).alu1 is None and self._mol(c).flex0 and need <= c:
                    self._mol(c).alu1, self._mol(c).alu0 = self._mol(c).alu0, None
                    continue
                c += 1
            m = self._mol(c)
            m.alu0 = at
            self._done(c, reads, (d,), wfl=wfl)
            if not local:
                assert self._drain_cycle(c, full=full) <= c, "parallel operation still in flight"
        m.bru, m.label = word, label
        self.stats[2] += 1
        if cond:
            self._frd = max(self._frd, c)
        self._floor = c + 1
        if label is not None and local:
            st = s.shifted(c + 1)
            if label in self._labels:
                assert self._loops[label].covers(st), f"loop state at {label}"
            elif label in self._pending:
                self._pending[label].merge(st)
            else:
                self._pending[label] = st
        if not cond:
            self._cur = None if word != 0x82000000 else _State(c, c)

    # ext: the target is not one of ours; no loads in flight there (br: no writes and stores either)
    def br_cc(self, cc: int, label: str, *, par=None, ext: bool = False, commit: bool | None = None) -> None:
        self._branch((5 << 29) | ((cc & 15) << 25), label, par, cond=True, local=not ext, full=False)

    def br(self, label: str, *, par=None, ext: bool = False, commit: bool | None = None) -> None:
        self._branch(0x80000000, label, par, cond=False, local=not ext, full=ext)

    def call(self, label: str, *, par=None, commit: bool | None = None) -> None:
        self._branch(0x82000000, label, par, cond=False, local=False, full=True)

    def ret(self, *, par=None, drain: bool = False, commit: bool | None = None) -> None:
        self._branch(0, None, par, cond=False, local=False, full=drain)

    # ---- output ----
    def _flush(self) -> None:
        mols, n = self._mols, len(self._mols)
        for i, m in enumerate(mols):
            off = len(self._base.code)
            wide = m.wide()
            if wide and off & 15:
                self._base.code.extend(struct.pack("<II", TM5_NOP, 0xC0000000 | TM5_NOP))
                off += 8
                self.stats[0] += 1
            elif not wide and not off & 15 and i + 1 < n and mols[i + 1].wide():
                wide = True                    # keeps the next molecule aligned at no cost
            for c, name in self._sites:
                if c == i:
                    self._base._labels[name] = off
            alu0 = TM5_NOP if m.alu0 is None else m.alu0
            alu1 = TM5_NOP if m.alu1 is None else m.alu1
            lsu = _LSU_NOP if m.lsu is None else m.lsu
            self.stats[0] += 1
            if m.bru is not None:
                if m.label is not None:
                    self._base._patches.append((off, m.bru, m.label))
                if wide:
                    ws = (m.bru, 0x80000000 | alu0, alu1, 0x80000000 | lsu)
                else:
                    ws = (m.bru, 0xE0000000 | alu0)
            elif wide:
                ws = (TM5_NOP if m.lit is None else m.lit, alu0, alu1, 0x80000000 | lsu)
            elif m.lsu is not None:
                ws = (alu1, 0xA0000000 | lsu)
            else:
                ws = (alu1 if m.lit is None else m.lit, 0xC0000000 | alu0)
            self.stats[1] += wide
            self._base.code.extend(struct.pack(f"<{len(ws)}I", *ws))
        if self._cur is not None:
            self._cur = self._cur.shifted(n)
        assert all(c < n for c, _ in self._sites)
        self._sites = []
        self._mols = []
        self._rd = [_FAR] * _N
        self._frd = _FAR
        self._floor = 0
        self._last_lsu = _FAR

    def entry(self, name: str, align: int = 64) -> None:
        """Start a routine (called or branched to from code templates)."""
        assert self._cur is None and not self._pending, f"{name}: open code or undefined {list(self._pending)}"
        self._flush()
        while len(self._base.code) % align:
            self._base.code.extend(struct.pack("<II", TM5_NOP, 0xC0000000 | TM5_NOP))
        self._base.label(name)
        self._cur = _State(-1, -1)
        self._at_entry = True

    def label(self, name: str, *, loop: bool = False) -> None:
        """A local branch target; `loop`: branched to from further down."""
        self._flush()
        st = self._pending.pop(name, None)
        if loop:
            st = _State(-1, -1) if st is None else (st.merge(_State(-1, -1)) or st)
        if self._cur is None:
            assert st is not None, f"{name}: unreachable"
            self._cur = st
        elif st is not None:
            self._cur.merge(st)
        if loop:
            self._loops[name] = self._cur.shifted(0)
        self._labels[name] = len(self._base.code)
        self._base.label(name)
        self._at_entry = False

    def finish(self) -> None:
        assert self._cur is None and not self._pending, f"undefined labels {list(self._pending)}"
        self._flush()
        b = self._base                         # the next code must not rely on what ran before
        b._recent_writes += [None, None]
        b._recent_loads += [None, None]
        b._recent_cms_stores += [True, True]
