"""Motorola 68040 CPU core for the m68k reference model (`State.cpu_model == "68040"`).

Selected from `m68k_frontend.step()/run()` when a `State` is created with
`cpu_model="68040"`.  The 68000 path in `m68k_frontend` is untouched.

Design (performance-oriented, pure Python):
- Instructions are decoded once into `Ins` objects holding a handler function plus
  pre-built operand closures, cached by logical PC (+S bit when the MMU is on).
  The decode cache is kept coherent with CPU writes at 256-byte physical-line
  granularity; external writers (DMA, ROM overlay remaps) must call
  `State.invalidate_code()`.  CINV/CPUSH of the instruction cache also flushes it.
- Memory: the physical bus (`State.bus`, or the flat `State.ram`) only ever sees
  physical, naturally aligned accesses; misaligned data accesses are split like the
  040 bus does.  `BusError` raised by the bus becomes an access-error exception
  (vector 2, format $7, restart model like QEMU).
- 040 MMU (TC/URP/SRP, ITTx/DTTx, 4K/8K pages, indirect descriptors, U/M/WP/S),
  with a small ATC dict flushed by PFLUSH and MMU register writes.
- Exceptions use the 040 stack frames ($0, $1 throwaway, $2, $3, $4, $7) through VBR.
- The FPU (68040 hardware subset + unimplemented-instruction traps) lives in
  `m68k_fpu040.py`.
"""

from __future__ import annotations

from m68k_frontend import BusError, Exit, State, Trap, _bcd_add, _bcd_sub, _eval_shift, eval_cc

M32 = 0xFFFFFFFF
MSK = (0, 0xFF, 0xFFFF, 0, 0xFFFFFFFF)
SGN = (0, 0x80, 0x8000, 0, 0x80000000)
SR_MASK_040 = 0xF71F
S_BIT = 0x2000
M_BIT = 0x1000

# Condition table: CCT[cc][sr & 0xF] -> bool
CCT = tuple(tuple(eval_cc(cc, sr) for sr in range(16)) for cc in range(16))

# SSW bits (040 access error frame)
SSW_ATC = 0x0400
SSW_RW = 0x0100
SSW_SIZE = {1: 0x20, 2: 0x40, 4: 0x00, 16: 0x60}


def _ssw(write: bool, size: int, sup: bool, code: bool, atc: bool, tt: int = 0) -> int:
    s = (SSW_ATC if atc else 0) | (0 if write else SSW_RW) | SSW_SIZE.get(size, 0) | tt
    return s | (4 if sup else 0) | (2 if code else 1)


def _s16(v: int) -> int:
    return ((v & 0xFFFF) ^ 0x8000) - 0x8000


def _s8(v: int) -> int:
    return ((v & 0xFF) ^ 0x80) - 0x80


def _s32(v: int) -> int:
    return ((v & M32) ^ 0x80000000) - 0x80000000


class Exc(Trap):
    """A 68040 exception raised while executing an instruction."""

    def __init__(self, reason: str, vector: int, pc: int, fmt: int = 0, addr: int = 0, *, spc: int | None = None):
        super().__init__(reason, pc, vector)
        self.fmt = fmt
        self.spc = pc if spc is None else spc   # stacked PC
        self.addr = addr & M32                  # format $2/$3/$4 address field
        self.pc2 = 0                            # format $4 second long (PC of faulted insn)
        self.ccr = None                         # CCR left by the instruction (CHK/DIV0)
        self.keep = False                       # keep D/A side effects (FP post-EA traps)


class AccessFault(Exception):
    """MMU fault or bus error (vector 2, format $7)."""

    def __init__(self, addr: int, ssw: int):
        super().__init__(f"access fault at {addr & M32:#010x} ssw={ssw:#06x}")
        self.addr = addr & M32
        self.ssw = ssw


class _FlatBus:
    """Physical bus over `State.ram` (used when `State.bus is None`)."""

    def __init__(self, st: State):
        self.st = st

    def _off(self, a: int, n: int, w: bool) -> int:
        st = self.st
        off = a - st.ram_base
        if off < 0 or off + n > len(st.ram):
            raise BusError(a, w, n)
        return off

    def read_u8(self, a: int, kind: str = "load") -> int:
        return self.st.ram[self._off(a, 1, False)]

    def read_u16(self, a: int, kind: str = "load") -> int:
        o = self._off(a, 2, False)
        r = self.st.ram
        return (r[o] << 8) | r[o + 1]

    def read_u32(self, a: int, kind: str = "load") -> int:
        o = self._off(a, 4, False)
        return int.from_bytes(self.st.ram[o:o + 4], "big")

    def write_u8(self, a: int, v: int, kind: str = "store") -> None:
        self.st.ram[self._off(a, 1, True)] = v & 0xFF

    def write_u16(self, a: int, v: int, kind: str = "store") -> None:
        o = self._off(a, 2, True)
        r = self.st.ram
        r[o] = (v >> 8) & 0xFF
        r[o + 1] = v & 0xFF

    def write_u32(self, a: int, v: int, kind: str = "store") -> None:
        o = self._off(a, 4, True)
        self.st.ram[o:o + 4] = (v & M32).to_bytes(4, "big")


class Ins:
    """A decoded 68040 instruction (cached)."""

    __slots__ = ("h", "name", "pc", "npc", "sz", "msk", "sgn", "inv", "s", "d", "r", "r2",
                 "imm", "cc", "x", "tgt", "fn", "rd", "wr", "ext", "aux")

    def __init__(self, h, name: str, pc: int, end: int):
        self.h = h
        self.name = name
        self.pc = pc
        self.npc = end & M32
        self.sz = 0
        self.msk = M32
        self.sgn = 0x80000000
        self.inv = 0
        self.s = None
        self.d = None
        self.r = 0
        self.r2 = 0
        self.imm = 0
        self.cc = 0
        self.x = 0
        self.tgt = 0
        self.fn = None
        self.rd = None
        self.wr = None
        self.ext = 0
        self.aux = None

    def size(self, sz: int) -> "Ins":
        self.sz = sz
        self.msk = MSK[sz]
        self.sgn = SGN[sz]
        self.inv = ~MSK[sz] & M32
        return self


class EA:
    """Decoded effective address with pre-built access closures."""

    __slots__ = ("mode", "reg", "k", "addr", "get", "put", "v")

    def is_data(self) -> bool:
        return self.mode != 1

    def is_mem(self) -> bool:
        return self.k == 2

    def is_alt(self) -> bool:
        return not (self.mode == 7 and self.reg >= 2)

    def is_data_alt(self) -> bool:
        return self.mode != 1 and not (self.mode == 7 and self.reg >= 2)

    def is_mem_alt(self) -> bool:
        return self.k == 2 and not (self.mode == 7 and self.reg >= 2)

    def is_ctl(self) -> bool:
        return self.mode in (2, 5, 6) or (self.mode == 7 and self.reg <= 3)

    def is_ctl_alt(self) -> bool:
        return self.mode in (2, 5, 6) or (self.mode == 7 and self.reg <= 1)


class Illegal(Exception):
    """Raised by the decoder for an invalid encoding."""


def _ill() -> None:
    raise Illegal()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class Engine:
    """Per-State 68040 execution engine (decode cache, ATC, accessors)."""

    def __init__(self, st: State):
        self.st = st
        self.icache: dict[int, Ins] = {}
        self.lines: dict[int, list[int]] = {}
        self.atc: dict[int, int] = {}
        self.nmi_latched = False
        self.bus_obj = object()
        self.mmu_sig = None
        self.fpu = None
        self.bind()

    # -- binding / caches ------------------------------------------------------

    def _mmu_signature(self):
        st = self.st
        return (st.tc, st.urp, st.srp, st.itt0, st.itt1, st.dtt0, st.dtt1)

    def sync(self) -> None:
        """Re-bind if the bus object or MMU registers were changed from outside."""
        st = self.st
        if st.bus is not self.bus_obj or self._mmu_signature() != self.mmu_sig:
            self.bind()

    def flush_code(self) -> None:
        self.icache.clear()
        self.lines.clear()

    def inval_line(self, line: int) -> None:
        keys = self.lines.pop(line, None)
        if keys:
            ic = self.icache
            for k in keys:
                ic.pop(k, None)

    def invalidate_code(self, paddr: int | None = None, length: int = 1) -> None:
        if paddr is None:
            self.flush_code()
            return
        first = (paddr & M32) >> 8
        last = ((paddr + max(length, 1) - 1) & M32) >> 8
        if last - first > 4096:
            self.flush_code()
            return
        for line in range(first, last + 1):
            if line in self.lines:
                self.inval_line(line)

    def mmu_changed(self) -> None:
        self.atc.clear()
        self.flush_code()
        self.bind()

    def bind(self) -> None:
        st = self.st
        self.bus_obj = st.bus
        bus = st.bus if st.bus is not None else _FlatBus(st)
        self.bus = bus
        self.mmu_sig = self._mmu_signature()
        self.mmu_on = bool(st.tc & 0x8000)
        self.atc.clear()
        self.flush_code()
        br8, br16, br32 = bus.read_u8, bus.read_u16, bus.read_u32
        bw8, bw16, bw32 = bus.write_u8, bus.write_u16, bus.write_u32
        lines = self.lines
        inval = self.inval_line

        if not self.mmu_on:
            def r8(a):
                return br8(a, "load")

            def r16(a):
                if a & 1:
                    return (br8(a, "load") << 8) | br8((a + 1) & M32, "load")
                return br16(a, "load")

            def r32(a):
                if a & 3:
                    if a & 1:
                        return ((br8(a, "load") << 24) | (br16((a + 1) & M32, "load") << 8)
                                | br8((a + 3) & M32, "load"))
                    return (br16(a, "load") << 16) | br16((a + 2) & M32, "load")
                return br32(a, "load")

            def w8(a, v):
                if (a >> 8) in lines:
                    inval(a >> 8)
                bw8(a, v & 0xFF, "store")

            def w16(a, v):
                if a & 1:
                    w8(a, v >> 8)
                    w8((a + 1) & M32, v)
                    return
                if (a >> 8) in lines:
                    inval(a >> 8)
                bw16(a, v & 0xFFFF, "store")

            def w32(a, v):
                if a & 3:
                    if a & 1:
                        w8(a, v >> 24)
                        w16((a + 1) & M32, v >> 8)
                        w8((a + 3) & M32, v)
                    else:
                        w16(a, v >> 16)
                        w16((a + 2) & M32, v)
                    return
                if (a >> 8) in lines:
                    inval(a >> 8)
                bw32(a, v & M32, "store")

            def fetch(a):
                try:
                    return br16(a, "instruction"), a
                except BusError:
                    raise AccessFault(a, _ssw(False, 2, bool(st.sr & S_BIT), True, False)) from None
        else:
            atc = self.atc
            walk = self.walk

            def xr(a, n):
                key = ((a >> 12) << 3) | ((st.sr >> 11) & 4)
                p = atc.get(key)
                if p is None:
                    p = walk(a, 0, 0, (st.sr >> 13) & 1, key, n)
                return p | (a & 0xFFF)

            def xw(a, n):
                key = ((a >> 12) << 3) | ((st.sr >> 11) & 4) | 1
                p = atc.get(key)
                if p is None:
                    p = walk(a, 1, 0, (st.sr >> 13) & 1, key, n)
                return p | (a & 0xFFF)

            def berr(a, w, n):
                return AccessFault(a, _ssw(w, n, bool(st.sr & S_BIT), False, False))

            def r8(a):
                p = xr(a, 1)
                try:
                    return br8(p, "load")
                except BusError:
                    raise berr(a, False, 1) from None

            def r16(a):
                if a & 1:
                    return (r8(a) << 8) | r8((a + 1) & M32)
                p = xr(a, 2)
                try:
                    return br16(p, "load")
                except BusError:
                    raise berr(a, False, 2) from None

            def r32(a):
                if a & 3:
                    if a & 1:
                        return (r8(a) << 24) | (r16((a + 1) & M32) << 8) | r8((a + 3) & M32)
                    return (r16(a) << 16) | r16((a + 2) & M32)
                p = xr(a, 4)
                try:
                    return br32(p, "load")
                except BusError:
                    raise berr(a, False, 4) from None

            def w8(a, v):
                p = xw(a, 1)
                if (p >> 8) in lines:
                    inval(p >> 8)
                try:
                    bw8(p, v & 0xFF, "store")
                except BusError:
                    raise berr(a, True, 1) from None

            def w16(a, v):
                if a & 1:
                    w8(a, v >> 8)
                    w8((a + 1) & M32, v)
                    return
                p = xw(a, 2)
                if (p >> 8) in lines:
                    inval(p >> 8)
                try:
                    bw16(p, v & 0xFFFF, "store")
                except BusError:
                    raise berr(a, True, 2) from None

            def w32(a, v):
                if a & 3:
                    if a & 1:
                        w8(a, v >> 24)
                        w16((a + 1) & M32, v >> 8)
                        w8((a + 3) & M32, v)
                    else:
                        w16(a, v >> 16)
                        w16((a + 2) & M32, v)
                    return
                p = xw(a, 4)
                if (p >> 8) in lines:
                    inval(p >> 8)
                try:
                    bw32(p, v & M32, "store")
                except BusError:
                    raise berr(a, True, 4) from None

            def fetch(a):
                sup = (st.sr >> 13) & 1
                key = ((a >> 12) << 3) | (sup << 2) | 2
                p = atc.get(key)
                if p is None:
                    p = walk(a, 0, 1, sup, key, 2)
                p |= a & 0xFFF
                try:
                    return br16(p, "instruction"), p
                except BusError:
                    raise AccessFault(a, _ssw(False, 2, bool(sup), True, False)) from None

        self.r8, self.r16, self.r32 = r8, r16, r32
        self.w8, self.w16, self.w32 = w8, w16, w32
        self.rdn = (None, r8, r16, None, r32)
        self.wrn = (None, w8, w16, None, w32)
        self.fetch = fetch

    # -- function-code (MOVES / PTEST) accessors ------------------------------

    def _xlate_fc(self, a: int, write: int, fc: int) -> int:
        if not self.mmu_on:
            return a
        sup = 1 if fc & 4 else 0
        code = 1 if (fc & 3) == 2 else 0
        key = ((a >> 12) << 3) | (sup << 2) | (code << 1) | write
        p = self.atc.get(key)
        if p is None:
            p = self.walk(a, write, code, sup, key, 4)
        return p | (a & 0xFFF)

    def read_fc(self, a: int, n: int, fc: int) -> int:
        a &= M32
        if n == 4 and a & 3:
            return (self.read_fc(a, 2, fc) << 16) | self.read_fc((a + 2) & M32, 2, fc) if not a & 1 else (
                (self.read_fc(a, 1, fc) << 24) | (self.read_fc((a + 1) & M32, 2, fc) << 8)
                | self.read_fc((a + 3) & M32, 1, fc))
        if n == 2 and a & 1:
            return (self.read_fc(a, 1, fc) << 8) | self.read_fc((a + 1) & M32, 1, fc)
        p = self._xlate_fc(a, 0, fc)
        try:
            return (None, self.bus.read_u8, self.bus.read_u16, None, self.bus.read_u32)[n](p, "load")
        except BusError:
            raise AccessFault(a, _ssw(False, n, bool(fc & 4), (fc & 3) == 2, False)) from None

    def write_fc(self, a: int, n: int, v: int, fc: int) -> None:
        a &= M32
        if n == 4 and a & 3:
            if a & 1:
                self.write_fc(a, 1, v >> 24, fc)
                self.write_fc((a + 1) & M32, 2, v >> 8, fc)
                self.write_fc((a + 3) & M32, 1, v, fc)
            else:
                self.write_fc(a, 2, v >> 16, fc)
                self.write_fc((a + 2) & M32, 2, v, fc)
            return
        if n == 2 and a & 1:
            self.write_fc(a, 1, v >> 8, fc)
            self.write_fc((a + 1) & M32, 1, v, fc)
            return
        p = self._xlate_fc(a, 1, fc)
        self.invalidate_code(p, n)
        try:
            (None, self.bus.write_u8, self.bus.write_u16, None, self.bus.write_u32)[n](p, v & MSK[n], "store")
        except BusError:
            raise AccessFault(a, _ssw(True, n, bool(fc & 4), (fc & 3) == 2, False)) from None

    # -- MMU table walk --------------------------------------------------------

    def walk(self, a: int, write: int, code: int, sup: int, key: int | None, size: int,
             ptest: bool = False) -> int:
        """Translate logical `a`; returns the 4K-aligned physical base (cached in ATC)."""
        st = self.st
        a &= M32

        def fault():
            if ptest:
                return AccessFault(a, 0)
            return AccessFault(a, _ssw(bool(write), size, bool(sup), bool(code), True))

        for tt in ((st.itt0, st.itt1) if code else (st.dtt0, st.dtt1)):
            if not tt & 0x8000:
                continue
            sf = tt & 0x6000
            if sf == 0x0000 and sup:
                continue
            if sf == 0x2000 and not sup:
                continue
            mask = ((tt & 0x00FF0000) ^ 0x00FF0000) << 8
            if (a & mask) != (tt & 0xFF000000 & mask):
                continue
            if ptest:
                st.mmusr = 0x3  # T | R
            if write and (tt & 4):
                raise fault()
            base = a & 0xFFFFF000
            if key is not None:
                self.atc[key] = base
            return base

        bus = self.bus

        def rdp(pa):
            try:
                return bus.read_u32(pa, "load")
            except BusError:
                raise fault() from None

        def wrp(pa, v):
            try:
                bus.write_u32(pa, v, "store")
            except BusError:
                raise fault() from None

        root = st.srp if sup else st.urp
        e1 = (root & ~0x1FF & M32) | ((a >> 23) & 0x1FC)
        d1 = rdp(e1)
        if not d1 & 2:
            raise fault()
        if not d1 & 8:
            wrp(e1, d1 | 8)
        if d1 & 4:
            if ptest:
                st.mmusr |= 0x4
            if write:
                raise fault()
        e2 = (d1 & ~0x1FF & M32) | ((a >> 16) & 0x1FC)
        d2 = rdp(e2)
        if not d2 & 2:
            raise fault()
        if not d2 & 8:
            wrp(e2, d2 | 8)
        if d2 & 4:
            if ptest:
                st.mmusr |= 0x4
            if write:
                raise fault()
        big = bool(st.tc & 0x4000)
        if big:
            e3 = (d2 & ~0x7F & M32) | ((a >> 11) & 0x7C)
        else:
            e3 = (d2 & ~0xFF & M32) | ((a >> 10) & 0xFC)
        d3 = rdp(e3)
        dt = d3 & 3
        if dt == 0:
            raise fault()
        pe = e3
        if dt == 2:  # indirect descriptor
            pe = d3 & ~3 & M32
            d3 = rdp(pe)
            if (d3 & 3) in (0, 2):
                raise fault()
        if write:
            if d3 & 4:
                if not d3 & 8:
                    wrp(pe, d3 | 8)
                    d3 |= 8
            elif (d3 & 0x18) != 0x18:
                d3 |= 0x18
                wrp(pe, d3)
        elif not d3 & 8:
            d3 |= 8
            wrp(pe, d3)
        psize = 0x2000 if big else 0x1000
        phys = ((d3 & ~(psize - 1)) | (a & (psize - 1))) & M32
        if ptest:
            st.mmusr |= (d3 & 0x7F4) | (phys & 0xFFFFF000) | 1
        if write and (d3 & 4):
            raise fault()
        if (d3 & 0x80) and not sup:
            raise fault()
        base = phys & 0xFFFFF000
        if key is not None:
            self.atc[key] = base
        return base

    def ptest(self, a: int, write: bool) -> None:
        st = self.st
        st.mmusr = 0
        dfc = st.dfc
        try:
            self.walk(a, 1 if write else 0, 1 if (dfc & 3) == 2 else 0, 1 if dfc & 4 else 0, None, 4, ptest=True)
        except AccessFault:
            pass  # MMUSR keeps the bits found so far (R stays set for WP/S violations, like QEMU)

    # -- SR / stack pointers ---------------------------------------------------

    def set_sr(self, v: int) -> None:
        st = self.st
        v &= SR_MASK_040
        old = st.sr
        if (old ^ v) & (S_BIT | M_BIT):
            sp = st.a[7]
            if old & S_BIT:
                if old & M_BIT:
                    st.msp = sp
                else:
                    st.isp = sp
            else:
                st.usp = sp
            if v & S_BIT:
                st.a[7] = st.msp if v & M_BIT else st.isp
            else:
                st.a[7] = st.usp
        st.sr = v

    def get_sp(self, which: str) -> int:
        st = self.st
        s = st.sr
        active = "usp" if not s & S_BIT else ("msp" if s & M_BIT else "isp")
        return st.a[7] if which == active else getattr(st, which)

    def put_sp(self, which: str, v: int) -> None:
        st = self.st
        s = st.sr
        active = "usp" if not s & S_BIT else ("msp" if s & M_BIT else "isp")
        if which == active:
            st.a[7] = v & M32
        else:
            setattr(st, which, v & M32)

    def push16(self, v: int) -> None:
        a = self.st.a
        sp = (a[7] - 2) & M32
        self.w16(sp, v)
        a[7] = sp

    def push32(self, v: int) -> None:
        a = self.st.a
        sp = (a[7] - 4) & M32
        self.w32(sp, v)
        a[7] = sp

    # -- exceptions -----------------------------------------------------------

    def exception(self, vec: int, fmt: int, spc: int, addr: int = 0, *, ipl: int | None = None,
                  ssw: int = 0, pc2: int = 0) -> bool:
        """Take an exception; returns False if not dispatched (vector==0 / disabled)."""
        st = self.st
        if not st.dispatch_exceptions:
            return False
        old_sr = st.sr
        st.sr = old_sr | S_BIT
        try:
            handler = self.r32((st.vbr + vec * 4) & M32)
        except (AccessFault, BusError):
            st.sr = old_sr
            st.halted = True
            raise DoubleFault(vec) from None
        st.sr = old_sr
        if handler == 0:
            return False
        sr = (old_sr | S_BIT) & ~0xC000
        if ipl is not None:
            sr = (sr & ~0x0700) | (ipl << 8)
        self.set_sr(sr)
        try:
            if ipl is not None and (sr & M_BIT):
                self._frame(0, vec, old_sr, spc)
                sr2 = st.sr
                self.set_sr(sr2 & ~M_BIT)
                self._frame(1, vec, sr2, spc)
            else:
                self._frame(fmt, vec, old_sr, spc, addr, ssw, pc2)
        except (AccessFault, BusError):
            st.halted = True
            raise DoubleFault(vec) from None
        st.pc = handler
        st.halted = False
        return True

    def _frame(self, fmt: int, vec: int, sr: int, pc: int, addr: int = 0, ssw: int = 0, pc2: int = 0) -> None:
        p32, p16 = self.push32, self.push16
        if fmt == 7:
            for _ in range(8):      # PD3, PD2, PD1, WB1D/PD0, WB1A, WB2D, WB2A, WB3D
                p32(0)
            p32(addr)               # WB3A (QEMU stores the fault address here)
            p32(addr)               # FA
            p16(0)                  # WB1S
            p16(0)                  # WB2S
            p16(0)                  # WB3S
            p16(ssw)                # SSW
            p32(addr)               # EA
        elif fmt == 4:
            p32(pc2)
            p32(addr)
        elif fmt in (2, 3):
            p32(addr)
        p16(((fmt & 0xF) << 12) | ((vec * 4) & 0xFFF))
        p32(pc)
        p16(sr)

    def check_irq(self) -> bool:
        """Deliver `State.pending_ipl` if unmasked; returns True if taken."""
        st = self.st
        ipl = st.pending_ipl
        if ipl < 7:
            self.nmi_latched = False
        if not ipl:
            return False
        mask = (st.sr >> 8) & 7
        if ipl == 7:
            if self.nmi_latched:
                return False
            self.nmi_latched = True
        elif ipl <= mask:
            return False
        return self.take_irq(ipl)

    def take_irq(self, ipl: int) -> bool:
        st = self.st
        try:
            ok = self.exception(24 + ipl, 0, st.pc, ipl=ipl)
        except DoubleFault:
            return False
        if ok:
            st.halted = False
        return ok

    # -- decode cache ---------------------------------------------------------

    def decode_at(self, pc: int, key: int) -> Ins:
        if pc & 1:
            raise Exc("address-error", 3, pc, fmt=2, addr=pc)
        lines = set()
        fetch = self.fetch

        def f(a):
            v, p = fetch(a & M32)
            lines.add(p >> 8)
            return v

        try:
            ins = _decode(self, f, pc)
        except Illegal:
            ins = Ins(h_illegal, "illegal", pc, pc + 2)
        if self.st.decode_cache:
            self.icache[key] = ins
            ld = self.lines
            for ln in lines:
                lst = ld.get(ln)
                if lst is None:
                    ld[ln] = [key]
                else:
                    lst.append(key)
        return ins

    # -- execution ------------------------------------------------------------

    def run(self, budget: int, *, stop_on_trap: bool = True) -> tuple[int, Exit | None]:
        """Execute up to `budget` instructions; returns (executed, exit-or-None).

        Stops early (returning an Exit) on STOP with no deliverable interrupt,
        on an undispatched exception, or on a double fault.
        """
        st = self.st
        self.sync()
        icache = self.icache
        done = 0
        while done < budget:
            if st.pending_ipl and self.check_irq():
                pass
            if st.halted:
                return done, Exit(st.pc, st.pc, "stop", trap=("stop", st.sr))
            pc = st.pc
            ins = icache.get(pc if not self.mmu_on else pc | ((st.sr & S_BIT) << 19))
            d = st.d
            a = st.a
            sd = d[:]
            sa = a[:]
            ssr = st.sr
            try:
                if ins is None:
                    ins = self.decode_at(pc, pc if not self.mmu_on else pc | ((st.sr & S_BIT) << 19))
                    icache = self.icache
                ins.h(st, ins, self)
            except Exception as exc:  # noqa: BLE001 - CPU exceptions of several kinds
                if type(exc) is Exc and exc.keep:
                    st.sr = ssr if exc.ccr is None else (ssr & 0xFFE0) | exc.ccr
                else:
                    d[:] = sd
                    a[:] = sa
                    st.sr = ssr
                    if type(exc) is Exc and exc.ccr is not None:
                        st.sr = (ssr & 0xFFE0) | exc.ccr
                st.pc = pc
                ex = self.handle(exc, pc, ins)
                icache = self.icache
                done += 1
                if ex is not None:
                    return done, ex
                continue
            done += 1
            st.retired += 1
            if ssr & 0x8000:
                ex = self.handle(Exc("trace", 9, pc, fmt=2, addr=pc, spc=st.pc), pc, ins)
                if ex is not None:
                    return done, ex
        return done, None

    def handle(self, exc: BaseException, pc: int, ins) -> Exit | None:
        st = self.st
        name = ins.name if ins is not None else "decode"
        try:
            if isinstance(exc, Exc):
                if self.exception(exc.vector, exc.fmt, exc.spc, exc.addr, pc2=exc.pc2):
                    st.retired += 1
                    return None
                if exc.reason == "stop":
                    return None
                return Exit(pc, pc, "trap", trap=(exc.reason, exc.detail))
            if isinstance(exc, AccessFault):
                if self.exception(2, 7, pc, exc.addr, ssw=exc.ssw):
                    st.retired += 1
                    return None
                return Exit(pc, pc, "trap", trap=("access-fault", exc.addr))
            if isinstance(exc, BusError):
                addr = getattr(exc, "address", 0) & M32
                ssw = _ssw(bool(getattr(exc, "is_write", False)), getattr(exc, "size", 4) or 4,
                           bool(st.sr & S_BIT), False, False)
                if self.exception(2, 7, pc, addr, ssw=ssw):
                    st.retired += 1
                    return None
                return Exit(pc, pc, "trap", trap=("bus-error", addr))
            if isinstance(exc, Trap):
                vec = exc.vector if exc.vector is not None else 4
                if self.exception(vec, 0, pc):
                    st.retired += 1
                    return None
                return Exit(pc, pc, "trap", trap=(exc.reason, exc.detail))
        except DoubleFault as df:
            st.halted = True
            return Exit(pc, pc, "trap", trap=("double-fault", df.vector))
        raise exc

    def step(self) -> Exit:
        st = self.st
        pc = st.pc
        retired = st.retired
        n, ex = self.run(1)
        if ex is not None:
            return ex
        name = "exception" if st.retired == retired else "step"
        return Exit(pc, st.pc, name)


class DoubleFault(Exception):
    def __init__(self, vector: int):
        super().__init__(f"double fault while taking vector {vector}")
        self.vector = vector


def engine(st: State) -> Engine:
    e = st.__dict__.get("_m040")
    if e is None or e.st is not st:
        e = Engine(st)
        st.__dict__["_m040"] = e
    return e


def step(st: State) -> Exit:
    return engine(st).step()


def run(st: State, budget: int) -> Exit:
    """`m68k_frontend.run` contract: run until trap/STOP or raise when budget is exhausted."""
    e = engine(st)
    n, ex = e.run(budget)
    if ex is not None:
        return ex
    raise RuntimeError("guest instruction budget exhausted")


def run_for(st: State, budget: int) -> int:
    """Fast batch API for machine loops: execute up to `budget` instructions.

    Returns the number executed.  Returns early when the CPU is stopped (STOP)
    with no deliverable `State.pending_ipl`, on an undispatched exception, or a
    double fault (`State.halted` is then True).
    """
    n, _ = engine(st).run(budget)
    return n


def reset(st: State) -> None:
    """68040 reset: ISP <- (0), PC <- (4) via the physical bus; MMU/TT/caches off."""
    st.sr = 0x2700
    st.vbr = 0
    st.tc = 0
    st.itt0 = st.itt1 = st.dtt0 = st.dtt1 = 0
    st.cacr = 0
    st.halted = False
    e = engine(st)
    e.sync()
    e.mmu_changed()
    st.a[7] = e.r32(0)
    st.isp = st.a[7]
    st.pc = e.r32(4)


# ---------------------------------------------------------------------------
# Effective addresses
# ---------------------------------------------------------------------------


def _index_fn(ext: int):
    """Return f(st) -> scaled index value for a brief/full extension word."""
    xr = (ext >> 12) & 7
    sc = (ext >> 9) & 3
    if ext & 0x8000:
        if ext & 0x0800:
            return lambda st: st.a[xr] << sc
        return lambda st: _s16(st.a[xr]) << sc
    if ext & 0x0800:
        return lambda st: st.d[xr] << sc
    return lambda st: _s16(st.d[xr]) << sc


def _indexed_addr(m: Engine, f, ext: int, ext_pc: int, cur: int, areg: int | None):
    """Decode brief/full extension format; `areg` None means PC-relative."""
    if not ext & 0x100:
        d8 = _s8(ext)
        xr = (ext >> 12) & 7
        sc = (ext >> 9) & 3
        is_a = bool(ext & 0x8000)
        is_l = bool(ext & 0x0800)
        if areg is None:
            base = (ext_pc + d8) & M32
            if is_a:
                if is_l:
                    return (lambda st: (base + (st.a[xr] << sc)) & M32), cur
                return (lambda st: (base + (_s16(st.a[xr]) << sc)) & M32), cur
            if is_l:
                return (lambda st: (base + (st.d[xr] << sc)) & M32), cur
            return (lambda st: (base + (_s16(st.d[xr]) << sc)) & M32), cur
        r = areg
        if is_a:
            if is_l:
                return (lambda st: (st.a[r] + (st.a[xr] << sc) + d8) & M32), cur
            return (lambda st: (st.a[r] + (_s16(st.a[xr]) << sc) + d8) & M32), cur
        if is_l:
            return (lambda st: (st.a[r] + (st.d[xr] << sc) + d8) & M32), cur
        return (lambda st: (st.a[r] + (_s16(st.d[xr]) << sc) + d8) & M32), cur

    # Full extension word format (68020+)
    bdsz = (ext >> 4) & 3
    bd = 0
    if bdsz == 2:
        bd = _s16(f(cur))
        cur += 2
    elif bdsz == 3:
        bd = (f(cur) << 16) | f(cur + 2)
        cur += 4
    iis = ext & 7
    od = 0
    if (iis & 3) == 2:
        od = _s16(f(cur))
        cur += 2
    elif (iis & 3) == 3:
        od = (f(cur) << 16) | f(cur + 2)
        cur += 4
    base_sup = bool(ext & 0x80)
    pre = (ext & 0x44) == 0
    post = (ext & 0x44) == 4
    memind = (iis & 3) != 0
    idx = _index_fn(ext)
    r32 = m.r32
    r = areg

    def addr(st):
        if base_sup:
            x = bd
        elif r is None:
            x = ext_pc + bd
        else:
            x = st.a[r] + bd
        if pre:
            x += idx(st)
        x &= M32
        if memind:
            x = r32(x)
            if post:
                x += idx(st)
            x = (x + od) & M32
        return x

    return addr, cur


def _ea(m: Engine, f, mode: int, reg: int, sz: int, cur: int, step: int | None = None):
    """Decode an EA field.  sz: 0 = unsized (address only), 1/2/4 = operand size.

    `step` overrides the (An)+/-(An) increment (FPU sizes 8/12)."""
    e = EA()
    e.mode = mode
    e.reg = reg
    e.v = 0
    e.addr = None
    e.get = None
    e.put = None
    msk = MSK[sz] if sz in (1, 2, 4) else M32
    if mode == 0:
        e.k = 0
        r = reg
        if sz in (1, 2):
            inv = ~msk & M32
            e.get = lambda st: st.d[r] & msk

            def put(st, v):
                d = st.d
                d[r] = (d[r] & inv) | (v & msk)
        else:
            e.get = lambda st: st.d[r]

            def put(st, v):
                st.d[r] = v & M32
        e.put = put
        return e, cur
    if mode == 1:
        e.k = 1
        r = reg
        if sz in (1, 2):
            e.get = lambda st: st.a[r] & msk
        else:
            e.get = lambda st: st.a[r]

        def puta(st, v):
            st.a[r] = v & M32
        e.put = puta
        return e, cur
    rd = m.rdn[sz] if sz in (1, 2, 4) else None
    wr = m.wrn[sz] if sz in (1, 2, 4) else None
    if step is None:
        step = sz if sz in (1, 2, 4) else 4
    if step == 1 and reg == 7:
        step = 2
    e.k = 2
    r = reg
    const = None
    if mode == 2:
        def addr(st):
            return st.a[r]
        if rd:
            e.get = lambda st: rd(st.a[r])
            e.put = lambda st, v: wr(st.a[r], v)
    elif mode == 3:
        def addr(st):
            a = st.a
            x = a[r]
            a[r] = (x + step) & M32
            return x
    elif mode == 4:
        def addr(st):
            a = st.a
            x = (a[r] - step) & M32
            a[r] = x
            return x
    elif mode == 5:
        d16 = _s16(f(cur))
        cur += 2

        def addr(st):
            return (st.a[r] + d16) & M32
        if rd:
            e.get = lambda st: rd((st.a[r] + d16) & M32)
            e.put = lambda st, v: wr((st.a[r] + d16) & M32, v)
    elif mode == 6:
        ext_pc = cur
        ext = f(cur)
        cur += 2
        addr, cur = _indexed_addr(m, f, ext, ext_pc, cur, reg)
    elif mode == 7:
        if reg == 0:
            const = _s16(f(cur)) & M32
            cur += 2
        elif reg == 1:
            const = (f(cur) << 16) | f(cur + 2)
            cur += 4
        elif reg == 2:
            const = (cur + _s16(f(cur))) & M32
            cur += 2
        elif reg == 3:
            ext_pc = cur
            ext = f(cur)
            cur += 2
            addr, cur = _indexed_addr(m, f, ext, ext_pc, cur, None)
        elif reg == 4:
            e.k = 3
            if sz == 1:
                v = f(cur) & 0xFF
                cur += 2
            elif sz == 2:
                v = f(cur)
                cur += 2
            elif sz == 4:
                v = (f(cur) << 16) | f(cur + 2)
                cur += 4
            else:
                raise Illegal()
            e.v = v
            e.get = lambda st: v
            return e, cur
        else:
            raise Illegal()
    else:
        raise Illegal()
    if const is not None:
        c = const

        def addr(st):
            return c
        if rd:
            e.get = lambda st: rd(c)
            e.put = lambda st, v: wr(c, v)
    e.addr = addr
    if rd and e.get is None:
        e.get = lambda st: rd(addr(st))
        e.put = lambda st, v: wr(addr(st), v)
    return e, cur


# ---------------------------------------------------------------------------
# Flag helpers
# ---------------------------------------------------------------------------


def op_add(st, dv, sv, msk, sg):
    res = dv + sv
    rm = res & msk
    cc = 0x11 if res > msk else 0
    if rm & sg:
        cc |= 8
    if not rm:
        cc |= 4
    if (dv ^ rm) & (sv ^ rm) & sg:
        cc |= 2
    st.sr = (st.sr & 0xFFE0) | cc
    return rm


def op_sub(st, dv, sv, msk, sg):
    rm = (dv - sv) & msk
    cc = 0x11 if sv > dv else 0
    if rm & sg:
        cc |= 8
    if not rm:
        cc |= 4
    if (dv ^ sv) & (dv ^ rm) & sg:
        cc |= 2
    st.sr = (st.sr & 0xFFE0) | cc
    return rm


def op_cmp(st, dv, sv, msk, sg):
    rm = (dv - sv) & msk
    cc = 1 if sv > dv else 0
    if rm & sg:
        cc |= 8
    if not rm:
        cc |= 4
    if (dv ^ sv) & (dv ^ rm) & sg:
        cc |= 2
    st.sr = (st.sr & 0xFFF0) | cc
    return None


def op_and(st, dv, sv, msk, sg):
    r = dv & sv
    st.sr = (st.sr & 0xFFF0) | (8 if r & sg else 0) | (0 if r else 4)
    return r


def op_or(st, dv, sv, msk, sg):
    r = (dv | sv) & msk
    st.sr = (st.sr & 0xFFF0) | (8 if r & sg else 0) | (0 if r else 4)
    return r


def op_eor(st, dv, sv, msk, sg):
    r = (dv ^ sv) & msk
    st.sr = (st.sr & 0xFFF0) | (8 if r & sg else 0) | (0 if r else 4)
    return r


def _logic(st, r, sg):
    st.sr = (st.sr & 0xFFF0) | (8 if r & sg else 0) | (0 if r else 4)


# ---------------------------------------------------------------------------
# Handlers: generic binary ops
# ---------------------------------------------------------------------------


def h_bin_d(st, i, m):
    """op <ea>,Dn  (Dn is destination)."""
    sv = i.s.get(st)
    d = st.d
    r = i.r
    res = i.fn(st, d[r] & i.msk, sv, i.msk, i.sgn)
    if res is not None:
        d[r] = (d[r] & i.inv) | res
    st.pc = i.npc


def h_bin_m(st, i, m):
    """op <src>,<mem ea> (read-modify-write memory destination)."""
    sv = i.s.get(st)
    a = i.d.addr(st)
    res = i.fn(st, i.rd(a), sv, i.msk, i.sgn)
    if res is not None:
        i.wr(a, res)
    st.pc = i.npc


def h_add_dd(st, i, m):
    """add.l Dx,Dy fast path (i.r = dst, i.r2 = src)."""
    d = st.d
    dv = d[i.r]
    sv = d[i.r2]
    res = dv + sv
    rm = res & M32
    d[i.r] = rm
    cc = 0x11 if res > M32 else 0
    if rm & 0x80000000:
        cc |= 8
    if not rm:
        cc |= 4
    if (dv ^ rm) & (sv ^ rm) & 0x80000000:
        cc |= 2
    st.sr = (st.sr & 0xFFE0) | cc
    st.pc = i.npc


def h_cmp_d(st, i, m):
    sv = i.s.get(st)
    msk = i.msk
    dv = st.d[i.r] & msk
    rm = (dv - sv) & msk
    sg = i.sgn
    cc = 1 if sv > dv else 0
    if rm & sg:
        cc |= 8
    if not rm:
        cc |= 4
    if (dv ^ sv) & (dv ^ rm) & sg:
        cc |= 2
    st.sr = (st.sr & 0xFFF0) | cc
    st.pc = i.npc


def h_cmp_ea(st, i, m):
    """cmpi #imm,<ea> (any readable ea)."""
    sv = i.s.get(st)
    dv = i.d.get(st)
    op_cmp(st, dv, sv, i.msk, i.sgn)
    st.pc = i.npc


def h_adda(st, i, m):
    sv = i.s.get(st)
    if i.sz == 2:
        sv = _s16(sv)
    a = st.a
    a[i.r] = (a[i.r] + sv) & M32
    st.pc = i.npc


def h_suba(st, i, m):
    sv = i.s.get(st)
    if i.sz == 2:
        sv = _s16(sv)
    a = st.a
    a[i.r] = (a[i.r] - sv) & M32
    st.pc = i.npc


def h_cmpa(st, i, m):
    sv = i.s.get(st)
    if i.sz == 2:
        sv = _s16(sv) & M32
    op_cmp(st, st.a[i.r], sv, M32, 0x80000000)
    st.pc = i.npc


def h_addq_a(st, i, m):
    a = st.a
    a[i.r] = (a[i.r] + i.imm) & M32
    st.pc = i.npc


def h_subq_a(st, i, m):
    a = st.a
    a[i.r] = (a[i.r] - i.imm) & M32
    st.pc = i.npc


def h_q_d(st, i, m):
    """addq/subq #n,Dn."""
    d = st.d
    r = i.r
    res = i.fn(st, d[r] & i.msk, i.imm, i.msk, i.sgn)
    d[r] = (d[r] & i.inv) | res
    st.pc = i.npc


def h_q_m(st, i, m):
    a = i.d.addr(st)
    i.wr(a, i.fn(st, i.rd(a), i.imm, i.msk, i.sgn))
    st.pc = i.npc


def h_addx(st, i, m):
    x = (st.sr >> 4) & 1
    msk = i.msk
    sg = i.sgn
    if i.x:  # -(Ay),-(Ax)
        a = st.a
        st_ = 2 if (i.sz == 1 and i.r2 == 7) else i.sz
        sa = (a[i.r2] - st_) & M32
        a[i.r2] = sa
        sv = i.rd(sa)
        dt = 2 if (i.sz == 1 and i.r == 7) else i.sz
        da = (a[i.r] - dt) & M32
        a[i.r] = da
        dv = i.rd(da)
    else:
        d = st.d
        sv = d[i.r2] & msk
        dv = d[i.r] & msk
    if i.name == "addx":
        res = dv + sv + x
        rm = res & msk
        cc = 0x11 if res > msk else 0
        if (dv ^ rm) & (sv ^ rm) & sg:
            cc |= 2
    else:
        rm = (dv - sv - x) & msk
        cc = 0x11 if sv + x > dv else 0
        if (dv ^ sv) & (dv ^ rm) & sg:
            cc |= 2
    if rm & sg:
        cc |= 8
    if not rm:
        cc |= st.sr & 4
    st.sr = (st.sr & 0xFFE0) | cc
    if i.x:
        i.wr(da, rm)
    else:
        d[i.r] = (d[i.r] & i.inv) | rm
    st.pc = i.npc


def h_cmpm(st, i, m):
    a = st.a
    sz = i.sz
    s_ = a[i.r2]
    a[i.r2] = (s_ + (2 if sz == 1 and i.r2 == 7 else sz)) & M32
    sv = i.rd(s_)
    d_ = a[i.r]
    a[i.r] = (d_ + (2 if sz == 1 and i.r == 7 else sz)) & M32
    dv = i.rd(d_)
    op_cmp(st, dv, sv, i.msk, i.sgn)
    st.pc = i.npc


# ---------------------------------------------------------------------------
# Handlers: moves
# ---------------------------------------------------------------------------


def h_move(st, i, m):
    v = i.s.get(st)
    i.d.put(st, v)
    st.sr = (st.sr & 0xFFF0) | (8 if v & i.sgn else 0) | (0 if v else 4)
    st.pc = i.npc


def h_move_dd(st, i, m):
    """move.l Ds,Dd fast path."""
    d = st.d
    v = d[i.r2]
    d[i.r] = v
    st.sr = (st.sr & 0xFFF0) | (8 if v & 0x80000000 else 0) | (0 if v else 4)
    st.pc = i.npc


def h_movea(st, i, m):
    v = i.s.get(st)
    if i.sz == 2:
        v = _s16(v) & M32
    st.a[i.r] = v
    st.pc = i.npc


def h_moveq(st, i, m):
    v = i.imm
    st.d[i.r] = v
    st.sr = (st.sr & 0xFFF0) | (8 if v & 0x80000000 else 0) | (0 if v else 4)
    st.pc = i.npc


def h_lea(st, i, m):
    st.a[i.r] = i.s.addr(st)
    st.pc = i.npc


def h_pea(st, i, m):
    v = i.s.addr(st)
    m.push32(v)
    st.pc = i.npc


def h_exg(st, i, m):
    d, a = st.d, st.a
    if i.x == 0x08:
        d[i.r], d[i.r2] = d[i.r2], d[i.r]
    elif i.x == 0x09:
        a[i.r], a[i.r2] = a[i.r2], a[i.r]
    else:
        d[i.r], a[i.r2] = a[i.r2], d[i.r]
    st.pc = i.npc


def h_swap(st, i, m):
    d = st.d
    v = d[i.r]
    v = ((v & 0xFFFF) << 16) | (v >> 16)
    d[i.r] = v
    _logic(st, v, 0x80000000)
    st.pc = i.npc


def h_ext(st, i, m):
    d = st.d
    r = i.r
    v = d[r]
    if i.x == 0:    # ext.w
        res = _s8(v) & 0xFFFF
        d[r] = (v & 0xFFFF0000) | res
        _logic(st, res, 0x8000)
    elif i.x == 1:  # ext.l
        res = _s16(v) & M32
        d[r] = res
        _logic(st, res, 0x80000000)
    else:           # extb.l
        res = _s8(v) & M32
        d[r] = res
        _logic(st, res, 0x80000000)
    st.pc = i.npc


def h_link(st, i, m):
    a = st.a
    r = i.r
    sp = (a[7] - 4) & M32
    m.w32(sp, a[r])
    if r != 7:
        a[r] = sp
    a[7] = (sp + i.imm) & M32
    st.pc = i.npc


def h_unlk(st, i, m):
    a = st.a
    src = a[i.r]
    v = m.r32(src)
    a[i.r] = v
    a[7] = (src + 4) & M32
    st.pc = i.npc


def h_movem_rm(st, i, m):
    """movem regs -> memory."""
    mask = i.imm
    sz = i.sz
    wr = i.wr
    d, a = st.d, st.a
    ea = i.d
    if ea.mode == 4:
        r0 = ea.reg
        addr = a[r0]
        init = addr
        for k in range(15, -1, -1):          # k = register index 15=A7 .. 0=D0
            if mask & (1 << (15 - k)):
                addr = (addr - sz) & M32
                if k == r0 + 8:
                    wr(addr, (init - sz) & M32)
                else:
                    wr(addr, a[k - 8] if k >= 8 else d[k])
        a[r0] = addr
    else:
        addr = ea.addr(st)
        for k in range(16):
            if mask & (1 << k):
                wr(addr, a[k - 8] if k >= 8 else d[k])
                addr = (addr + sz) & M32
    st.pc = i.npc


def h_movem_mr(st, i, m):
    """movem memory -> regs."""
    mask = i.imm
    sz = i.sz
    rd = i.rd
    d, a = st.d, st.a
    ea = i.d
    addr = a[ea.reg] if ea.mode == 3 else ea.addr(st)
    vals = []
    for k in range(16):
        if mask & (1 << k):
            v = rd(addr)
            if sz == 2:
                v = _s16(v) & M32
            vals.append((k, v))
            addr = (addr + sz) & M32
    for k, v in vals:
        if k >= 8:
            a[k - 8] = v
        else:
            d[k] = v
    if ea.mode == 3:
        a[ea.reg] = addr
    st.pc = i.npc


def h_movep(st, i, m):
    addr = (st.a[i.r2] + i.imm) & M32
    d = st.d
    r = i.r
    if i.x == 0:   # mem -> reg
        if i.sz == 2:
            v = (m.r8(addr) << 8) | m.r8((addr + 2) & M32)
            d[r] = (d[r] & 0xFFFF0000) | v
        else:
            d[r] = ((m.r8(addr) << 24) | (m.r8((addr + 2) & M32) << 16)
                    | (m.r8((addr + 4) & M32) << 8) | m.r8((addr + 6) & M32))
    else:
        v = d[r]
        if i.sz == 2:
            m.w8(addr, v >> 8)
            m.w8((addr + 2) & M32, v)
        else:
            m.w8(addr, v >> 24)
            m.w8((addr + 2) & M32, v >> 16)
            m.w8((addr + 4) & M32, v >> 8)
            m.w8((addr + 6) & M32, v)
    st.pc = i.npc


# ---------------------------------------------------------------------------
# Handlers: unary
# ---------------------------------------------------------------------------


def h_tst(st, i, m):
    v = i.d.get(st)
    st.sr = (st.sr & 0xFFF0) | (8 if v & i.sgn else 0) | (0 if v else 4)
    st.pc = i.npc


def h_clr(st, i, m):
    i.d.put(st, 0)
    st.sr = (st.sr & 0xFFF0) | 4
    st.pc = i.npc


def _unary(st, i, fn):
    ea = i.d
    if ea.k == 0:
        d = st.d
        r = ea.reg
        res = fn(st, d[r] & i.msk, i)
        d[r] = (d[r] & i.inv) | res
    else:
        a = ea.addr(st)
        i.wr(a, fn(st, i.rd(a), i))
    st.pc = i.npc


def _f_not(st, v, i):
    r = ~v & i.msk
    _logic(st, r, i.sgn)
    return r


def _f_neg(st, v, i):
    return op_sub(st, 0, v, i.msk, i.sgn)


def _f_negx(st, v, i):
    x = (st.sr >> 4) & 1
    msk, sg = i.msk, i.sgn
    rm = (0 - v - x) & msk
    cc = 0x11 if (v + x) > 0 else 0
    if rm & sg:
        cc |= 8
    if not rm:
        cc |= st.sr & 4
    if v & rm & sg:
        cc |= 2
    st.sr = (st.sr & 0xFFE0) | cc
    return rm


def _f_nbcd(st, v, i):
    x = (st.sr >> 4) & 1
    res, borrow = _bcd_sub(0, v, x)
    cc = 0x11 if borrow else 0
    if res == 0:
        cc |= st.sr & 4
    st.sr = (st.sr & 0xFFE0) | cc
    return res


def h_not(st, i, m):
    _unary(st, i, _f_not)


def h_neg(st, i, m):
    _unary(st, i, _f_neg)


def h_negx(st, i, m):
    _unary(st, i, _f_negx)


def h_nbcd(st, i, m):
    _unary(st, i, _f_nbcd)


def h_tas(st, i, m):
    ea = i.d
    if ea.k == 0:
        d = st.d
        v = d[ea.reg] & 0xFF
        _logic(st, v, 0x80)
        d[ea.reg] |= 0x80
    else:
        a = ea.addr(st)
        v = m.r8(a)
        _logic(st, v, 0x80)
        m.w8(a, v | 0x80)
    st.pc = i.npc


def h_scc(st, i, m):
    i.d.put(st, 0xFF if CCT[i.cc][st.sr & 0xF] else 0)
    st.pc = i.npc


def h_bcd(st, i, m):
    x = (st.sr >> 4) & 1
    add = i.name == "abcd"
    if i.x:
        a = st.a
        sa = (a[i.r2] - (2 if i.r2 == 7 else 1)) & M32
        a[i.r2] = sa
        sv = m.r8(sa)
        da = (a[i.r] - (2 if i.r == 7 else 1)) & M32
        a[i.r] = da
        dv = m.r8(da)
    else:
        d = st.d
        sv = d[i.r2] & 0xFF
        dv = d[i.r] & 0xFF
    res, carry = _bcd_add(dv, sv, x) if add else _bcd_sub(dv, sv, x)
    cc = 0x11 if carry else 0
    if res == 0:
        cc |= st.sr & 4
    st.sr = (st.sr & 0xFFE0) | cc
    if i.x:
        m.w8(da, res)
    else:
        d[i.r] = (d[i.r] & 0xFFFFFF00) | res
    st.pc = i.npc


def h_pack(st, i, m):
    adj = i.imm
    if i.x:  # -(Ax),-(Ay)
        a = st.a
        sa = (a[i.r2] - 1) & M32
        lo = m.r8(sa)
        sa = (sa - 1) & M32
        hi = m.r8(sa)
        a[i.r2] = sa
        v = (((hi << 8) | lo) + adj) & 0xFFFF
        da = (a[i.r] - 1) & M32
        m.w8(da, ((v >> 4) & 0xF0) | (v & 0x0F))
        a[i.r] = da
    else:
        d = st.d
        v = ((d[i.r2] & 0xFFFF) + adj) & 0xFFFF
        d[i.r] = (d[i.r] & 0xFFFFFF00) | ((v >> 4) & 0xF0) | (v & 0x0F)
    st.pc = i.npc


def h_unpk(st, i, m):
    adj = i.imm
    if i.x:
        a = st.a
        sa = (a[i.r2] - 1) & M32
        b = m.r8(sa)
        a[i.r2] = sa
        v = ((((b & 0xF0) << 4) | (b & 0x0F)) + adj) & 0xFFFF
        da = (a[i.r] - 1) & M32
        m.w8(da, v & 0xFF)
        da = (da - 1) & M32
        m.w8(da, v >> 8)
        a[i.r] = da
    else:
        d = st.d
        b = d[i.r2] & 0xFF
        v = ((((b & 0xF0) << 4) | (b & 0x0F)) + adj) & 0xFFFF
        d[i.r] = (d[i.r] & 0xFFFF0000) | v
    st.pc = i.npc


# ---------------------------------------------------------------------------
# Handlers: shifts, bits
# ---------------------------------------------------------------------------


def _shift(name: str, v: int, cnt: int, sz: int, sr: int):
    """Closed-form 68k shift/rotate -> (result, ccr)."""
    if cnt == 0 or name in ("roxl", "roxr"):
        return _eval_shift(name, v, cnt, sz, sr)
    bits = sz * 8
    msk = MSK[sz]
    sg = SGN[sz]
    x = sr & 0x10
    vflag = 0
    if name == "lsl" or name == "asl":
        if cnt <= bits:
            c = (v >> (bits - cnt)) & 1
            r = (v << cnt) & msk
        else:
            c = 0
            r = 0
        x = 0x10 if c else 0
        if name == "asl":
            if cnt >= bits:
                vflag = 2 if v else 0
            else:
                top = v >> (bits - cnt - 1)        # top cnt+1 bits
                allm = (1 << (cnt + 1)) - 1
                vflag = 0 if (top == 0 or top == allm) else 2
    elif name == "lsr":
        if cnt <= bits:
            c = (v >> (cnt - 1)) & 1
            r = v >> cnt
        else:
            c = 0
            r = 0
        x = 0x10 if c else 0
    elif name == "asr":
        sv = v - (1 << bits) if v & sg else v
        if cnt >= bits:
            c = 1 if v & sg else 0
            r = msk if v & sg else 0
        else:
            c = (sv >> (cnt - 1)) & 1
            r = (sv >> cnt) & msk
        x = 0x10 if c else 0
    elif name == "rol":
        k = cnt % bits
        r = ((v << k) | (v >> (bits - k))) & msk if k else v
        c = r & 1
    else:  # ror
        k = cnt % bits
        r = ((v >> k) | (v << (bits - k))) & msk if k else v
        c = (r >> (bits - 1)) & 1
    cc = x | vflag | (1 if c else 0)
    if r & sg:
        cc |= 8
    if not r:
        cc |= 4
    return r, cc


def h_shift_r(st, i, m):
    d = st.d
    r = i.r
    cnt = (d[i.r2] & 63) if i.x else i.imm
    res, cc = _shift(i.name, d[r] & i.msk, cnt, i.sz, st.sr)
    d[r] = (d[r] & i.inv) | res
    st.sr = (st.sr & 0xFFE0) | cc
    st.pc = i.npc


def h_shift_m(st, i, m):
    a = i.d.addr(st)
    res, cc = _shift(i.name, m.r16(a), 1, 2, st.sr)
    m.w16(a, res)
    st.sr = (st.sr & 0xFFE0) | cc
    st.pc = i.npc


def h_bitop(st, i, m):
    bit = st.d[i.r] if i.x else i.imm
    ea = i.d
    name = i.name
    if ea.k == 0:
        bit &= 31
        d = st.d
        v = d[ea.reg]
        z = not (v >> bit) & 1
        if name == "bchg":
            d[ea.reg] = v ^ (1 << bit)
        elif name == "bclr":
            d[ea.reg] = v & ~(1 << bit) & M32
        elif name == "bset":
            d[ea.reg] = v | (1 << bit)
    else:
        bit &= 7
        if name == "btst":
            v = ea.get(st)
            z = not (v >> bit) & 1
        else:
            a = ea.addr(st)
            v = m.r8(a)
            z = not (v >> bit) & 1
            if name == "bchg":
                m.w8(a, v ^ (1 << bit))
            elif name == "bclr":
                m.w8(a, v & ~(1 << bit))
            else:
                m.w8(a, v | (1 << bit))
    st.sr = (st.sr & 0xFFFB) | (4 if z else 0)
    st.pc = i.npc


def _bf_params(st, i):
    ext = i.ext
    if ext & 0x0800:
        ofs = _s32(st.d[(ext >> 6) & 7])
    else:
        ofs = (ext >> 6) & 31
    if ext & 0x20:
        w = st.d[ext & 7] & 31
    else:
        w = ext & 31
    return ofs, (w or 32)


def h_bf_reg(st, i, m):
    ext = i.ext
    ofs, w = _bf_params(st, i)
    d = st.d
    dr = i.r
    o = ofs & 31
    v = d[dr]
    rot = ((v << o) | (v >> (32 - o))) & M32 if o else v      # field now at top
    field = rot >> (32 - w)
    fmask = ((1 << w) - 1) << (32 - w)
    regmask = ((fmask >> o) | (fmask << (32 - o))) & M32 if o else fmask
    op = i.x
    n_val = field
    if op == 7:  # bfins
        n_val = d[(ext >> 12) & 7] & ((1 << w) - 1)
    st.sr = (st.sr & 0xFFF0) | (8 if n_val >> (w - 1) & 1 else 0) | (0 if n_val else 4)
    if op == 1:      # bfextu
        d[(ext >> 12) & 7] = field
    elif op == 3:    # bfexts
        d[(ext >> 12) & 7] = (field - (1 << w) if field >> (w - 1) & 1 else field) & M32
    elif op == 5:    # bfffo (QEMU: register offset taken modulo 32)
        n = (field << (32 - w)) & M32
        pos = (32 - n.bit_length()) if n else w
        base = (st.d[(ext >> 6) & 7] & 31) if ext & 0x0800 else ofs
        d[(ext >> 12) & 7] = (base + pos) & M32
    elif op == 2:    # bfchg
        d[dr] = v ^ regmask
    elif op == 4:    # bfclr
        d[dr] = v & ~regmask & M32
    elif op == 6:    # bfset
        d[dr] = v | regmask
    elif op == 7:    # bfins
        ins = (n_val << (32 - w)) & M32
        ins = ((ins >> o) | (ins << (32 - o))) & M32 if o else ins
        d[dr] = (v & ~regmask & M32) | ins
    st.pc = i.npc


def h_bf_mem(st, i, m):
    ext = i.ext
    ofs, w = _bf_params(st, i)
    base = i.d.addr(st)
    addr = (base + (ofs >> 3)) & M32
    bo = ofs & 7
    nbytes = (bo + w + 7) >> 3
    r8 = m.r8
    data = 0
    for k in range(nbytes):
        data = (data << 8) | r8((addr + k) & M32)
    tot = nbytes * 8
    sh = tot - bo - w
    field = (data >> sh) & ((1 << w) - 1)
    fmask = ((1 << w) - 1) << sh
    op = i.x
    d = st.d
    n_val = field
    if op == 7:
        n_val = d[(ext >> 12) & 7] & ((1 << w) - 1)
    st.sr = (st.sr & 0xFFF0) | (8 if n_val >> (w - 1) & 1 else 0) | (0 if n_val else 4)
    new = None
    if op == 1:
        d[(ext >> 12) & 7] = field
    elif op == 3:
        d[(ext >> 12) & 7] = (field - (1 << w) if field >> (w - 1) & 1 else field) & M32
    elif op == 5:
        pos = (w - field.bit_length()) if field else w
        d[(ext >> 12) & 7] = (ofs + pos) & M32
    elif op == 2:
        new = data ^ fmask
    elif op == 4:
        new = data & ~fmask
    elif op == 6:
        new = data | fmask
    elif op == 7:
        new = (data & ~fmask) | (n_val << sh)
    if new is not None:
        w8 = m.w8
        for k in range(nbytes):
            w8((addr + k) & M32, (new >> (8 * (nbytes - 1 - k))) & 0xFF)
    st.pc = i.npc


# ---------------------------------------------------------------------------
# Handlers: multiply / divide / chk
# ---------------------------------------------------------------------------


def h_mulw(st, i, m):
    sv = i.s.get(st)
    d = st.d
    r = i.r
    if i.x:
        res = (_s16(d[r]) * _s16(sv)) & M32
    else:
        res = ((d[r] & 0xFFFF) * sv) & M32
    d[r] = res
    _logic(st, res, 0x80000000)
    st.pc = i.npc


def _div0(st, i):
    e = Exc("zero-divide", 5, i.pc, fmt=2, addr=i.pc, spc=i.npc)
    e.ccr = st.sr & 0x1F
    e.keep = True   # post-instruction trap: (An)+/-(An) updates stand (QEMU rolls them back)
    raise e


def h_divw(st, i, m):
    sv = i.s.get(st)
    d = st.d
    r = i.r
    st.sr &= ~1 & 0xFFFF
    if sv == 0:
        _div0(st, i)
    if i.x:  # divs
        num = _s32(d[r])
        den = _s16(sv)
        q = abs(num) // abs(den)
        if (num < 0) != (den < 0):
            q = -q
        rem = num - q * den
        if q < -0x8000 or q > 0x7FFF:
            st.sr = (st.sr & 0xFFF8) | 2
            st.pc = i.npc
            return
    else:
        num = d[r]
        q, rem = divmod(num, sv)
        if q > 0xFFFF:
            st.sr = (st.sr & 0xFFF8) | 2
            st.pc = i.npc
            return
    d[r] = ((rem & 0xFFFF) << 16) | (q & 0xFFFF)
    _logic(st, q & 0xFFFF, 0x8000)
    st.pc = i.npc


def h_mull(st, i, m):
    sv = i.s.get(st)
    ext = i.ext
    d = st.d
    dl = (ext >> 12) & 7
    dh = ext & 7
    signed = bool(ext & 0x800)
    if signed:
        p = _s32(d[dl]) * _s32(sv)
    else:
        p = d[dl] * sv
    if ext & 0x400:  # 64-bit result
        p &= (1 << 64) - 1
        d[dh] = p >> 32
        d[dl] = p & M32
        st.sr = (st.sr & 0xFFF0) | (8 if p >> 63 else 0) | (0 if p else 4)
    else:
        lo = p & M32
        if signed:
            ovf = p != _s32(lo)
        else:
            ovf = p > M32
        d[dl] = lo
        st.sr = (st.sr & 0xFFF0) | (8 if lo & 0x80000000 else 0) | (0 if lo else 4) | (2 if ovf else 0)
    st.pc = i.npc


def h_divl(st, i, m):
    sv = i.s.get(st)
    ext = i.ext
    d = st.d
    dq = (ext >> 12) & 7
    dr = ext & 7
    signed = bool(ext & 0x800)
    st.sr &= ~1 & 0xFFFF
    if sv == 0:
        _div0(st, i)
    if ext & 0x400:
        num = (d[dr] << 32) | d[dq]
        if signed:
            num = num - (1 << 64) if num >> 63 else num
    else:
        num = d[dq]
        if signed:
            num = _s32(num)
    den = _s32(sv) if signed else sv
    q = abs(num) // abs(den)
    if (num < 0) != (den < 0):
        q = -q
    rem = num - q * den
    if (signed and not -0x80000000 <= q <= 0x7FFFFFFF) or (not signed and q > M32):
        st.sr = (st.sr & 0xFFF8) | 2
        st.pc = i.npc
        return
    d[dr] = rem & M32
    d[dq] = q & M32
    qm = q & M32
    st.sr = (st.sr & 0xFFF0) | (8 if qm & 0x80000000 else 0) | (0 if qm else 4)
    st.pc = i.npc


def h_chk(st, i, m):
    ub = i.s.get(st)
    if i.sz == 2:
        ub = _s16(ub)
        val = _s16(st.d[i.r])
    else:
        ub = _s32(ub)
        val = _s32(st.d[i.r])
    c = (val < 0 or val > ub) if 0 <= ub else (ub < val < 0)
    st.sr = (st.sr & 0xFFF6) | (8 if val < 0 else 0) | (1 if c else 0)
    if val < 0 or val > ub:
        e = Exc("chk", 6, i.pc, fmt=2, addr=i.pc, spc=i.npc)
        e.ccr = st.sr & 0x1F
        e.keep = True   # post-instruction trap: EA register updates stand (QEMU rolls them back)
        raise e
    st.pc = i.npc


def h_chk2(st, i, m):
    ext = i.ext
    sz = i.sz
    a = i.s.addr(st)
    rd = i.rd
    lb = rd(a)
    ub = rd((a + sz) & M32)
    sx = _s8 if sz == 1 else (_s16 if sz == 2 else _s32)
    lb, ub = sx(lb), sx(ub)
    rn = (ext >> 12) & 7
    if ext & 0x8000:
        val = _s32(st.a[rn])
    else:
        val = sx(st.d[rn])
    z = val == lb or val == ub
    c = (val < lb or val > ub) if lb <= ub else (ub < val < lb)
    st.sr = (st.sr & 0xFFFA) | (4 if z else 0) | (1 if c else 0)
    if c and (ext & 0x0800):
        e = Exc("chk", 6, i.pc, fmt=2, addr=i.pc, spc=i.npc)
        e.ccr = st.sr & 0x1F
        e.keep = True   # post-instruction trap: EA register updates stand (QEMU rolls them back)
        raise e
    st.pc = i.npc


def h_cas(st, i, m):
    ext = i.ext
    a = i.d.addr(st)
    v = i.rd(a)
    d = st.d
    dc = ext & 7
    du = (ext >> 6) & 7
    cmpv = d[dc] & i.msk
    op_cmp(st, v, cmpv, i.msk, i.sgn)
    if v == cmpv:
        i.wr(a, d[du] & i.msk)
    else:
        d[dc] = (d[dc] & i.inv) | v
    st.pc = i.npc


def h_cas2(st, i, m):
    e1, e2 = i.ext, i.x
    d, a = st.d, st.a
    rn1 = (e1 >> 12) & 0xF
    rn2 = (e2 >> 12) & 0xF
    a1 = a[rn1 - 8] if rn1 >= 8 else d[rn1]
    a2 = a[rn2 - 8] if rn2 >= 8 else d[rn2]
    dc1, du1 = e1 & 7, (e1 >> 6) & 7
    dc2, du2 = e2 & 7, (e2 >> 6) & 7
    msk, sg = i.msk, i.sgn
    l1 = i.rd(a1)
    l2 = i.rd(a2)
    c1 = d[dc1] & msk
    c2 = d[dc2] & msk
    if l1 == c1 and l2 == c2:
        i.wr(a1, d[du1])
        i.wr(a2, d[du2])
    if c1 != l1:
        op_cmp(st, l1, c1, msk, sg)
    else:
        op_cmp(st, l2, c2, msk, sg)
    d[dc2] = (d[dc2] & i.inv) | l2
    d[dc1] = (d[dc1] & i.inv) | l1
    st.pc = i.npc


# ---------------------------------------------------------------------------
# Handlers: control flow
# ---------------------------------------------------------------------------


def _jump(st, i, t):
    if t & 1:
        raise Exc("address-error", 3, i.pc, fmt=2, addr=t)
    st.pc = t


def h_bra(st, i, m):
    st.pc = i.tgt


def h_bcc(st, i, m):
    st.pc = i.tgt if CCT[i.cc][st.sr & 0xF] else i.npc


def h_bsr(st, i, m):
    m.push32(i.npc)
    st.pc = i.tgt


def h_br_odd(st, i, m):
    if i.cc == 0 or i.cc == 1 or CCT[i.cc][st.sr & 0xF]:
        raise Exc("address-error", 3, i.pc, fmt=2, addr=i.tgt)
    st.pc = i.npc


def h_dbcc(st, i, m):
    if CCT[i.cc][st.sr & 0xF]:
        st.pc = i.npc
        return
    d = st.d
    r = i.r
    w = (d[r] - 1) & 0xFFFF
    d[r] = (d[r] & 0xFFFF0000) | w
    if w != 0xFFFF:
        _jump(st, i, i.tgt)
    else:
        st.pc = i.npc


def h_jmp(st, i, m):
    _jump(st, i, i.d.addr(st))


def h_jsr(st, i, m):
    t = i.d.addr(st)
    if t & 1:
        _jump(st, i, t)
    m.push32(i.npc)
    st.pc = t


def h_rts(st, i, m):
    a = st.a
    sp = a[7]
    t = m.r32(sp)
    _jump(st, i, t)
    a[7] = (sp + 4) & M32


def h_rtd(st, i, m):
    a = st.a
    sp = a[7]
    t = m.r32(sp)
    _jump(st, i, t)
    a[7] = (sp + 4 + i.imm) & M32


def h_rtr(st, i, m):
    a = st.a
    sp = a[7]
    ccr = m.r16(sp)
    t = m.r32((sp + 2) & M32)
    _jump(st, i, t)
    a[7] = (sp + 6) & M32
    st.sr = (st.sr & 0xFFE0) | (ccr & 0x1F)


def h_rte(st, i, m):
    if not st.sr & S_BIT:
        raise Exc("privilege-violation", 8, i.pc)
    a = st.a
    while True:
        sp = a[7]
        sr = m.r16(sp)
        pc = m.r32((sp + 2) & M32)
        fw = m.r16((sp + 6) & M32)
        fmt = fw >> 12
        if fmt == 1:
            a[7] = (sp + 8) & M32
            m.set_sr(sr)
            continue
        size = {0: 8, 2: 12, 3: 12, 4: 16, 7: 60}.get(fmt)
        if size is None:
            raise Exc("format-error", 14, i.pc)
        if pc & 1:
            raise Exc("address-error", 3, i.pc, fmt=2, addr=pc)
        a[7] = (sp + size) & M32
        m.set_sr(sr)
        st.pc = pc
        if fmt in (3, 4) and m.fpu is not None:
            m.fpu.on_rte(fmt)
        return


def h_trap(st, i, m):
    raise Exc(f"trap-{i.imm}", 32 + i.imm, i.pc, spc=i.npc)


def h_trapv(st, i, m):
    if st.sr & 2:
        raise Exc("trapv", 7, i.pc, fmt=2, addr=i.pc, spc=i.npc)
    st.pc = i.npc


def h_trapcc(st, i, m):
    if CCT[i.cc][st.sr & 0xF]:
        raise Exc("trapcc", 7, i.pc, fmt=2, addr=i.pc, spc=i.npc)
    st.pc = i.npc


def h_illegal(st, i, m):
    raise Exc("illegal-instruction", 4, i.pc)


def h_line_a(st, i, m):
    raise Exc("line-a", 10, i.pc)


def h_line_f(st, i, m):
    raise Exc("line-f", 11, i.pc)


def h_nop(st, i, m):
    st.pc = i.npc


# ---------------------------------------------------------------------------
# Handlers: privileged / system
# ---------------------------------------------------------------------------


def _priv(st, i):
    if not st.sr & S_BIT:
        raise Exc("privilege-violation", 8, i.pc)


def h_stop(st, i, m):
    _priv(st, i)
    m.set_sr(i.imm)
    st.pc = i.npc
    st.halted = True


def h_reset(st, i, m):
    _priv(st, i)
    hook = getattr(st.bus, "cpu_reset_instruction", None)
    if hook is not None:
        hook()
    st.pc = i.npc


def h_move_from_sr(st, i, m):
    _priv(st, i)
    i.d.put(st, st.sr)
    st.pc = i.npc


def h_move_from_ccr(st, i, m):
    i.d.put(st, st.sr & 0x1F)
    st.pc = i.npc


def h_move_to_ccr(st, i, m):
    v = i.s.get(st)
    st.sr = (st.sr & 0xFFE0) | (v & 0x1F)
    st.pc = i.npc


def h_move_to_sr(st, i, m):
    _priv(st, i)
    v = i.s.get(st)
    m.set_sr(v)
    st.pc = i.npc


def h_ccr_imm(st, i, m):
    c = st.sr & 0x1F
    v = i.imm
    if i.x == 0:
        c |= v
    elif i.x == 1:
        c &= v
    else:
        c ^= v
    st.sr = (st.sr & 0xFFE0) | (c & 0x1F)
    st.pc = i.npc


def h_sr_imm(st, i, m):
    _priv(st, i)
    s = st.sr
    v = i.imm
    if i.x == 0:
        s |= v
    elif i.x == 1:
        s &= v
    else:
        s ^= v
    m.set_sr(s)
    st.pc = i.npc


def h_move_usp(st, i, m):
    _priv(st, i)
    if i.x:  # USP -> An
        st.a[i.r] = st.usp
    else:
        st.usp = st.a[i.r]
    st.pc = i.npc


_CREG = {0x000: "sfc", 0x001: "dfc", 0x002: "cacr", 0x003: "tc", 0x004: "itt0", 0x005: "itt1",
         0x006: "dtt0", 0x007: "dtt1", 0x800: "usp", 0x801: "vbr", 0x803: "msp", 0x804: "isp",
         0x805: "mmusr", 0x806: "urp", 0x807: "srp"}
_MMU_REGS = frozenset(("tc", "itt0", "itt1", "dtt0", "dtt1", "urp", "srp"))


def h_movec(st, i, m):
    _priv(st, i)
    ext = i.ext
    name = _CREG.get(ext & 0xFFF)
    if name is None:
        raise Exc("illegal-instruction", 4, i.pc)
    rn = (ext >> 12) & 0xF
    if i.x:  # Rn -> control register
        v = st.a[rn - 8] if rn >= 8 else st.d[rn]
        if name in ("sfc", "dfc"):
            v &= 7
        elif name == "cacr":
            v &= 0x80008000
        if name in ("usp", "msp", "isp"):
            m.put_sp(name, v)
        else:
            setattr(st, name, v & M32)
        if name in _MMU_REGS:
            st.pc = i.npc
            m.mmu_changed()
            return
    else:
        if name in ("usp", "msp", "isp"):
            v = m.get_sp(name)
        else:
            v = getattr(st, name)
        if rn >= 8:
            st.a[rn - 8] = v & M32
        else:
            st.d[rn] = v & M32
    st.pc = i.npc


def h_moves(st, i, m):
    _priv(st, i)
    ext = i.ext
    rn = (ext >> 12) & 0xF
    sz = i.sz
    a = i.d.addr(st)
    if ext & 0x0800:  # reg -> <ea> using DFC
        v = st.a[rn - 8] if rn >= 8 else st.d[rn]
        if rn >= 8 and i.d.mode in (3, 4) and rn - 8 == i.d.reg:
            v = st.a[rn - 8]
        m.write_fc(a, sz, v & MSK[sz], st.dfc)
    else:
        v = m.read_fc(a, sz, st.sfc)
        if rn >= 8:
            st.a[rn - 8] = (_s8(v) if sz == 1 else _s16(v) if sz == 2 else v) & M32
        else:
            d = st.d
            d[rn] = (d[rn] & ~MSK[sz] & M32) | v
    st.pc = i.npc


def h_cache(st, i, m):
    """CINV / CPUSH (no data effect; hook + decode-cache flush for the I-cache)."""
    _priv(st, i)
    caches = i.x          # bit0 = data, bit1 = instruction
    scope = i.cc          # 1 line, 2 page, 3 all
    addr = st.a[i.r]
    sname = {0: "none", 1: "line", 2: "page", 3: "all"}[scope]
    st.pc = i.npc
    if caches & 2 and scope:
        if scope == 3:
            m.flush_code()
        elif scope == 2:
            m.invalidate_code(addr & ~0xFFF & M32, 0x1000)
        else:
            m.invalidate_code(addr & ~0xF & M32, 16)
    hook = st.on_cache_flush
    if hook is not None and scope:
        hook(sname, addr)


def h_pflush(st, i, m):
    _priv(st, i)
    st.pc = i.npc
    m.atc.clear()
    m.flush_code()


def h_ptest(st, i, m):
    _priv(st, i)
    m.ptest(st.a[i.r], not i.x)
    st.pc = i.npc


def h_move16(st, i, m):
    a = st.a
    if i.x == 5:   # (Ax)+,(Ay)+
        src = a[i.r]
        dst = a[i.r2]
        _copy_line(m, src, dst)
        ay = a[i.r2]
        a[i.r] = (a[i.r] + 16) & M32
        a[i.r2] = (ay + 16) & M32
    else:
        opm = i.x
        reg = a[i.r]
        absa = i.imm
        if opm & 1:   # (xxx).L -> (Ay)
            _copy_line(m, absa, reg)
        else:         # (Ay) -> (xxx).L
            _copy_line(m, reg, absa)
        if not opm & 2:
            a[i.r] = (reg + 16) & M32
    st.pc = i.npc


def _copy_line(m, src, dst):
    src &= ~0xF & M32
    dst &= ~0xF & M32
    vals = [m.r32((src + k) & M32) for k in (0, 4, 8, 12)]
    for k, v in zip((0, 4, 8, 12), vals):
        m.w32((dst + k) & M32, v)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

_SZ3 = (1, 2, 4)
_BITOPS = ("btst", "bchg", "bclr", "bset")
_SHIFTS = (("asr", "asl"), ("lsr", "lsl"), ("roxr", "roxl"), ("ror", "rol"))
_BIN_FN = {"add": op_add, "sub": op_sub, "and": op_and, "or": op_or, "eor": op_eor, "cmp": op_cmp}


def _mk(h, name, pc, end, sz=0):
    i = Ins(h, name, pc, end)
    if sz:
        i.size(sz)
    return i


def _bin_to_ea(m, name, pc, end, sz, src, dst):
    """Binary op with <ea> destination (Dn or memory)."""
    i = _mk(None, name, pc, end, sz)
    i.fn = _BIN_FN[name]
    i.s = src
    i.d = dst
    if dst.k == 0:
        i.h = h_bin_d
        i.r = dst.reg
    else:
        i.h = h_bin_m
        i.rd = m.rdn[sz]
        i.wr = m.wrn[sz]
    return i


def _decode(m: Engine, f, pc: int) -> Ins:
    w = f(pc)
    cur = pc + 2
    return _GROUP[w >> 12](m, f, pc, w, cur)


def _g0(m, f, pc, w, cur):
    mode = (w >> 3) & 7
    reg = w & 7
    if w & 0x0100:
        if mode == 1:  # MOVEP
            disp = _s16(f(cur))
            i = _mk(h_movep, "movep", pc, cur + 2, 4 if w & 0x40 else 2)
            i.r = (w >> 9) & 7
            i.r2 = reg
            i.imm = disp
            i.x = (w >> 7) & 1
            return i
        name = _BITOPS[(w >> 6) & 3]
        dst, cur = _ea(m, f, mode, reg, 1, cur)
        if mode == 1 or (name != "btst" and not dst.is_data_alt()):
            raise Illegal()
        i = _mk(h_bitop, name, pc, cur)
        i.d = dst
        i.r = (w >> 9) & 7
        i.x = 1
        return i
    if (w & 0xFF00) == 0x0800:  # static bit op
        name = _BITOPS[(w >> 6) & 3]
        bit = f(cur) & 0xFF
        cur += 2
        dst, cur = _ea(m, f, mode, reg, 1, cur)
        if mode == 1 or dst.k == 3 or (name != "btst" and not dst.is_data_alt()):
            raise Illegal()
        i = _mk(h_bitop, name, pc, cur)
        i.d = dst
        i.imm = bit
        return i
    szc = (w >> 6) & 3
    if (w & 0xFF00) == 0x0E00 and szc != 3:  # MOVES
        sz = _SZ3[szc]
        ext = f(cur)
        cur += 2
        dst, cur = _ea(m, f, mode, reg, sz, cur)
        if not dst.is_mem_alt():
            raise Illegal()
        i = _mk(h_moves, "moves", pc, cur, sz)
        i.ext = ext
        i.d = dst
        return i
    if szc == 3:
        if w in (0x0CFC, 0x0EFC):  # CAS2
            e1 = f(cur)
            e2 = f(cur + 2)
            sz = 2 if w == 0x0CFC else 4
            i = _mk(h_cas2, "cas2", pc, cur + 4, sz)
            i.ext = e1
            i.x = e2
            i.rd = m.rdn[sz]
            i.wr = m.wrn[sz]
            return i
        if (w & 0xF9C0) == 0x08C0 and (w & 0x0600):  # CAS
            sz = (0, 1, 2, 4)[(w >> 9) & 3]
            ext = f(cur)
            cur += 2
            dst, cur = _ea(m, f, mode, reg, sz, cur)
            if not dst.is_mem_alt():
                raise Illegal()
            i = _mk(h_cas, "cas", pc, cur, sz)
            i.ext = ext
            i.d = dst
            i.rd = m.rdn[sz]
            i.wr = m.wrn[sz]
            return i
        if (w & 0xF9C0) == 0x00C0 and ((w >> 9) & 3) != 3:  # CHK2/CMP2
            sz = _SZ3[(w >> 9) & 3]
            ext = f(cur)
            cur += 2
            src, cur = _ea(m, f, mode, reg, 0, cur)
            if not src.is_ctl():
                raise Illegal()
            i = _mk(h_chk2, "chk2" if ext & 0x800 else "cmp2", pc, cur, sz)
            i.ext = ext
            i.s = src
            i.rd = m.rdn[sz]
            return i
        raise Illegal()
    sub = (w >> 8) & 0xF
    if sub in (0x0, 0x2, 0xA) and (w & 0x3F) == 0x3C:  # to CCR / SR
        x = {0x0: 0, 0x2: 1, 0xA: 2}[sub]
        opn = ("ori", "andi", "eori")[x]
        if szc == 0:
            i = _mk(h_ccr_imm, opn + "_ccr", pc, cur + 2)
            i.imm = f(cur) & 0xFF
            i.x = x
            return i
        if szc == 1:
            i = _mk(h_sr_imm, opn + "_sr", pc, cur + 2)
            i.imm = f(cur)
            i.x = x
            return i
        raise Illegal()
    ops = {0x0: "or", 0x2: "and", 0x4: "sub", 0x6: "add", 0xA: "eor", 0xC: "cmp"}
    if sub not in ops:
        raise Illegal()
    sz = _SZ3[szc]
    src, cur = _ea(m, f, 7, 4, sz, cur)
    dst, cur = _ea(m, f, mode, reg, sz, cur)
    name = ops[sub]
    if name == "cmp":
        if mode == 1 or dst.k == 3:
            raise Illegal()
        i = _mk(h_cmp_ea, "cmpi", pc, cur, sz)
        i.s = src
        i.d = dst
        return i
    if not dst.is_data_alt():
        raise Illegal()
    i = _bin_to_ea(m, name, pc, cur, sz, src, dst)
    i.name = name + "i"
    return i


def _gmove(m, f, pc, w, cur):
    sz = {1: 1, 3: 2, 2: 4}[w >> 12]
    smode = (w >> 3) & 7
    sreg = w & 7
    dreg = (w >> 9) & 7
    dmode = (w >> 6) & 7
    if sz == 1 and smode == 1:
        raise Illegal()
    src, cur = _ea(m, f, smode, sreg, sz, cur)
    if dmode == 1:
        if sz == 1:
            raise Illegal()
        i = _mk(h_movea, "movea", pc, cur, sz)
        i.s = src
        i.r = dreg
        return i
    dst, cur = _ea(m, f, dmode, dreg, sz, cur)
    if not dst.is_data_alt():
        raise Illegal()
    if sz == 4 and smode == 0 and dmode == 0:
        i = _mk(h_move_dd, "move", pc, cur, sz)
        i.r = dreg
        i.r2 = sreg
        return i
    i = _mk(h_move, "move", pc, cur, sz)
    i.s = src
    i.d = dst
    return i


def _g4(m, f, pc, w, cur):
    mode = (w >> 3) & 7
    reg = w & 7
    simple = {0x4AFC: (h_illegal, "illegal"), 0x4E70: (h_reset, "reset"), 0x4E71: (h_nop, "nop"),
              0x4E73: (h_rte, "rte"), 0x4E75: (h_rts, "rts"), 0x4E76: (h_trapv, "trapv"),
              0x4E77: (h_rtr, "rtr")}
    if w in simple:
        h, n = simple[w]
        return _mk(h, n, pc, cur)
    if w == 0x4E72:
        i = _mk(h_stop, "stop", pc, cur + 2)
        i.imm = f(cur)
        return i
    if w == 0x4E74:
        i = _mk(h_rtd, "rtd", pc, cur + 2)
        i.imm = _s16(f(cur))
        return i
    if w in (0x4E7A, 0x4E7B):
        i = _mk(h_movec, "movec", pc, cur + 2)
        i.ext = f(cur)
        i.x = w & 1
        return i
    hi = w & 0xFFF8
    if (w & 0xFFF0) == 0x4E40:
        i = _mk(h_trap, "trap", pc, cur)
        i.imm = w & 0xF
        return i
    if hi == 0x4E50:
        i = _mk(h_link, "link", pc, cur + 2)
        i.r = reg
        i.imm = _s16(f(cur))
        return i
    if hi == 0x4808:
        i = _mk(h_link, "link", pc, cur + 4)
        i.r = reg
        i.imm = _s32((f(cur) << 16) | f(cur + 2))
        return i
    if hi == 0x4E58:
        i = _mk(h_unlk, "unlk", pc, cur)
        i.r = reg
        return i
    if (w & 0xFFF0) == 0x4E60:
        i = _mk(h_move_usp, "move_usp", pc, cur)
        i.r = reg
        i.x = (w >> 3) & 1
        return i
    if (w & 0xFF80) == 0x4E80:
        dst, cur = _ea(m, f, mode, reg, 0, cur)
        if not dst.is_ctl():
            raise Illegal()
        i = _mk(h_jmp if w & 0x40 else h_jsr, "jmp" if w & 0x40 else "jsr", pc, cur)
        i.d = dst
        return i
    if hi == 0x4840:
        i = _mk(h_swap, "swap", pc, cur)
        i.r = reg
        return i
    if hi == 0x4848:
        return _mk(h_illegal, "bkpt", pc, cur)
    if hi in (0x4880, 0x48C0, 0x49C0):
        i = _mk(h_ext, "ext" if hi != 0x49C0 else "extb", pc, cur)
        i.r = reg
        i.x = {0x4880: 0, 0x48C0: 1, 0x49C0: 2}[hi]
        return i
    if (w & 0xFB80) == 0x4880:  # MOVEM
        load = bool(w & 0x0400)
        sz = 4 if w & 0x40 else 2
        mask = f(cur)
        cur += 2
        if mode in (0, 1) or (load and mode == 4) or (not load and mode == 3):
            raise Illegal()
        ea, cur = _ea(m, f, mode, reg, sz, cur)
        if load:
            if not (ea.is_ctl() or mode == 3):
                raise Illegal()
        elif not (ea.is_ctl_alt() or mode == 4):
            raise Illegal()
        i = _mk(h_movem_mr if load else h_movem_rm, "movem", pc, cur, sz)
        i.d = ea
        i.imm = mask
        i.rd = m.rdn[sz]
        i.wr = m.wrn[sz]
        return i
    top = w & 0xFFC0
    if top == 0x4800:
        dst, cur = _ea(m, f, mode, reg, 1, cur)
        if not dst.is_data_alt():
            raise Illegal()
        i = _mk(h_nbcd, "nbcd", pc, cur, 1)
        i.d = dst
        i.rd, i.wr = m.r8, m.w8
        return i
    if top == 0x4840:
        src, cur = _ea(m, f, mode, reg, 0, cur)
        if not src.is_ctl():
            raise Illegal()
        i = _mk(h_pea, "pea", pc, cur)
        i.s = src
        return i
    if top == 0x4AC0:
        dst, cur = _ea(m, f, mode, reg, 1, cur)
        if not dst.is_data_alt():
            raise Illegal()
        i = _mk(h_tas, "tas", pc, cur, 1)
        i.d = dst
        return i
    if top in (0x4C00, 0x4C40):
        ext = f(cur)
        cur += 2
        src, cur = _ea(m, f, mode, reg, 4, cur)
        if mode == 1:
            raise Illegal()
        i = _mk(h_mull if top == 0x4C00 else h_divl, "mull" if top == 0x4C00 else "divl", pc, cur, 4)
        i.s = src
        i.ext = ext
        return i
    if top == 0x40C0 or top == 0x42C0:
        dst, cur = _ea(m, f, mode, reg, 2, cur)
        if not dst.is_data_alt():
            raise Illegal()
        i = _mk(h_move_from_sr if top == 0x40C0 else h_move_from_ccr,
                "move_from_sr" if top == 0x40C0 else "move_from_ccr", pc, cur, 2)
        i.d = dst
        return i
    if top == 0x44C0 or top == 0x46C0:
        src, cur = _ea(m, f, mode, reg, 2, cur)
        if mode == 1:
            raise Illegal()
        i = _mk(h_move_to_ccr if top == 0x44C0 else h_move_to_sr,
                "move_to_ccr" if top == 0x44C0 else "move_to_sr", pc, cur, 2)
        i.s = src
        return i
    if (w & 0xFF00) == 0x4A00:  # TST (szc 0..2)
        sz = _SZ3[(w >> 6) & 3]
        dst, cur = _ea(m, f, mode, reg, sz, cur)
        if mode == 1 and sz == 1:
            raise Illegal()
        i = _mk(h_tst, "tst", pc, cur, sz)
        i.d = dst
        return i
    sub = (w >> 8) & 0xF
    szc = (w >> 6) & 3
    if sub in (0x0, 0x2, 0x4, 0x6) and szc != 3:
        sz = _SZ3[szc]
        dst, cur = _ea(m, f, mode, reg, sz, cur)
        if not dst.is_data_alt():
            raise Illegal()
        h, n = {0x0: (h_negx, "negx"), 0x2: (h_clr, "clr"), 0x4: (h_neg, "neg"), 0x6: (h_not, "not")}[sub]
        i = _mk(h, n, pc, cur, sz)
        i.d = dst
        i.rd = m.rdn[sz]
        i.wr = m.wrn[sz]
        return i
    if (w & 0x01C0) == 0x01C0:  # LEA
        src, cur = _ea(m, f, mode, reg, 0, cur)
        if not src.is_ctl():
            raise Illegal()
        i = _mk(h_lea, "lea", pc, cur)
        i.s = src
        i.r = (w >> 9) & 7
        return i
    if (w & 0x01C0) in (0x0180, 0x0100):  # CHK.W / CHK.L
        sz = 2 if (w & 0x01C0) == 0x0180 else 4
        src, cur = _ea(m, f, mode, reg, sz, cur)
        if mode == 1:
            raise Illegal()
        i = _mk(h_chk, "chk", pc, cur, sz)
        i.s = src
        i.r = (w >> 9) & 7
        return i
    raise Illegal()


def _g5(m, f, pc, w, cur):
    mode = (w >> 3) & 7
    reg = w & 7
    szc = (w >> 6) & 3
    if szc == 3:
        cc = (w >> 8) & 0xF
        if mode == 1:
            disp = _s16(f(cur))
            i = _mk(h_dbcc, "dbcc", pc, cur + 2)
            i.r = reg
            i.cc = cc
            i.tgt = (cur + disp) & M32
            return i
        if mode == 7 and reg in (2, 3, 4):
            end = cur + {2: 2, 3: 4, 4: 0}[reg]
            i = _mk(h_trapcc, "trapcc", pc, end)
            i.cc = cc
            return i
        dst, cur = _ea(m, f, mode, reg, 1, cur)
        if not dst.is_data_alt():
            raise Illegal()
        i = _mk(h_scc, "scc", pc, cur, 1)
        i.d = dst
        i.cc = cc
        return i
    sz = _SZ3[szc]
    data = (w >> 9) & 7 or 8
    sub = bool(w & 0x100)
    dst, cur = _ea(m, f, mode, reg, sz, cur)
    if not dst.is_alt() or (sz == 1 and mode == 1):
        raise Illegal()
    name = "subq" if sub else "addq"
    if mode == 1:
        i = _mk(h_subq_a if sub else h_addq_a, name, pc, cur, sz)
        i.r = reg
        i.imm = data
        return i
    i = _mk(h_q_d if mode == 0 else h_q_m, name, pc, cur, sz)
    i.fn = op_sub if sub else op_add
    i.imm = data
    i.r = reg
    i.d = dst
    i.rd = m.rdn[sz]
    i.wr = m.wrn[sz]
    return i


def _g6(m, f, pc, w, cur):
    cc = (w >> 8) & 0xF
    d8 = w & 0xFF
    base = cur
    if d8 == 0:
        disp = _s16(f(cur))
        cur += 2
    elif d8 == 0xFF:
        disp = _s32((f(cur) << 16) | f(cur + 2))
        cur += 4
    else:
        disp = _s8(d8)
    tgt = (base + disp) & M32
    if tgt & 1:
        i = _mk(h_br_odd, "bcc", pc, cur)
    elif cc == 0:
        i = _mk(h_bra, "bra", pc, cur)
    elif cc == 1:
        i = _mk(h_bsr, "bsr", pc, cur)
    else:
        i = _mk(h_bcc, "bcc", pc, cur)
    i.cc = cc
    i.tgt = tgt
    return i


def _g7(m, f, pc, w, cur):
    if w & 0x100:
        raise Illegal()
    i = _mk(h_moveq, "moveq", pc, cur, 4)
    i.r = (w >> 9) & 7
    i.imm = _s8(w) & M32
    return i


def _g8(m, f, pc, w, cur):
    reg = (w >> 9) & 7
    opm = (w >> 6) & 7
    mode = (w >> 3) & 7
    ereg = w & 7
    if opm in (3, 7):
        src, cur = _ea(m, f, mode, ereg, 2, cur)
        if mode == 1:
            raise Illegal()
        i = _mk(h_divw, "divs" if opm == 7 else "divu", pc, cur, 2)
        i.s = src
        i.r = reg
        i.x = opm == 7
        return i
    if opm in (4, 5, 6) and mode in (0, 1):
        if opm == 4:
            i = _mk(h_bcd, "sbcd", pc, cur, 1)
        else:
            i = _mk(h_pack if opm == 5 else h_unpk, "pack" if opm == 5 else "unpk", pc, cur + 2)
            i.imm = f(cur)
        i.r = reg
        i.r2 = ereg
        i.x = mode
        return i
    return _logic_arith(m, f, pc, w, cur, "or")


def _logic_arith(m, f, pc, w, cur, name):
    reg = (w >> 9) & 7
    opm = (w >> 6) & 7
    mode = (w >> 3) & 7
    ereg = w & 7
    sz = _SZ3[opm & 3]
    ea, cur = _ea(m, f, mode, ereg, sz, cur)
    if opm >= 4:  # Dn,<ea>
        if not ea.is_mem_alt():
            raise Illegal()
        src, _ = _ea(m, f, 0, reg, sz, 0)
        return _bin_to_ea(m, name, pc, cur, sz, src, ea)
    if mode == 1 and (name in ("and", "or") or sz == 1):
        raise Illegal()
    if name == "add" and sz == 4 and mode == 0:
        i = _mk(h_add_dd, "add", pc, cur, 4)
        i.r = reg
        i.r2 = ereg
        return i
    dst, _ = _ea(m, f, 0, reg, sz, 0)
    return _bin_to_ea(m, name, pc, cur, sz, ea, dst)


def _gaddsub(m, f, pc, w, cur):
    name = "add" if (w >> 12) == 0xD else "sub"
    reg = (w >> 9) & 7
    opm = (w >> 6) & 7
    mode = (w >> 3) & 7
    ereg = w & 7
    if opm in (3, 7):
        sz = 4 if opm == 7 else 2
        src, cur = _ea(m, f, mode, ereg, sz, cur)
        i = _mk(h_adda if name == "add" else h_suba, name + "a", pc, cur, sz)
        i.s = src
        i.r = reg
        return i
    if opm in (4, 5, 6) and mode in (0, 1):
        sz = _SZ3[opm - 4]
        i = _mk(h_addx, name + "x", pc, cur, sz)
        i.r = reg
        i.r2 = ereg
        i.x = mode
        i.rd = m.rdn[sz]
        i.wr = m.wrn[sz]
        return i
    return _logic_arith(m, f, pc, w, cur, name)


def _ga(m, f, pc, w, cur):
    i = _mk(h_line_a, "line_a", pc, cur)
    i.imm = w
    return i


def _gb(m, f, pc, w, cur):
    reg = (w >> 9) & 7
    opm = (w >> 6) & 7
    mode = (w >> 3) & 7
    ereg = w & 7
    if opm in (3, 7):
        sz = 4 if opm == 7 else 2
        src, cur = _ea(m, f, mode, ereg, sz, cur)
        i = _mk(h_cmpa, "cmpa", pc, cur, sz)
        i.s = src
        i.r = reg
        return i
    if opm < 3:
        sz = _SZ3[opm]
        src, cur = _ea(m, f, mode, ereg, sz, cur)
        if sz == 1 and mode == 1:
            raise Illegal()
        i = _mk(h_cmp_d, "cmp", pc, cur, sz)
        i.s = src
        i.r = reg
        return i
    sz = _SZ3[opm - 4]
    if mode == 1:
        i = _mk(h_cmpm, "cmpm", pc, cur, sz)
        i.r = reg
        i.r2 = ereg
        i.rd = m.rdn[sz]
        return i
    dst, cur = _ea(m, f, mode, ereg, sz, cur)
    if not dst.is_data_alt():
        raise Illegal()
    src, _ = _ea(m, f, 0, reg, sz, 0)
    return _bin_to_ea(m, "eor", pc, cur, sz, src, dst)


def _gc(m, f, pc, w, cur):
    reg = (w >> 9) & 7
    opm = (w >> 6) & 7
    mode = (w >> 3) & 7
    ereg = w & 7
    if opm in (3, 7):
        src, cur = _ea(m, f, mode, ereg, 2, cur)
        if mode == 1:
            raise Illegal()
        i = _mk(h_mulw, "muls" if opm == 7 else "mulu", pc, cur, 2)
        i.s = src
        i.r = reg
        i.x = opm == 7
        return i
    if opm == 4 and mode in (0, 1):
        i = _mk(h_bcd, "abcd", pc, cur, 1)
        i.r = reg
        i.r2 = ereg
        i.x = mode
        return i
    if (w & 0x01F8) in (0x0140, 0x0148, 0x0188):
        i = _mk(h_exg, "exg", pc, cur)
        i.r = reg
        i.r2 = ereg
        i.x = {0x0140: 0x08, 0x0148: 0x09, 0x0188: 0x11}[w & 0x01F8]
        return i
    return _logic_arith(m, f, pc, w, cur, "and")


def _ge(m, f, pc, w, cur):
    szc = (w >> 6) & 3
    mode = (w >> 3) & 7
    reg = w & 7
    if szc == 3:
        if w & 0x0800:  # bitfield
            op = (w >> 8) & 7
            ext = f(cur)
            cur += 2
            names = ("bftst", "bfextu", "bfchg", "bfexts", "bfclr", "bfffo", "bfset", "bfins")
            if mode == 0:
                i = _mk(h_bf_reg, names[op], pc, cur)
                i.r = reg
            else:
                dst, cur = _ea(m, f, mode, reg, 0, cur)
                if op in (2, 4, 6, 7):
                    ok = dst.is_ctl_alt()
                else:
                    ok = dst.is_ctl()
                if not ok:
                    raise Illegal()
                i = _mk(h_bf_mem, names[op], pc, cur)
                i.d = dst
            i.ext = ext
            i.x = op
            return i
        kind = (w >> 9) & 3
        name = _SHIFTS[kind][(w >> 8) & 1]
        dst, cur = _ea(m, f, mode, reg, 2, cur)
        if not dst.is_mem_alt():
            raise Illegal()
        i = _mk(h_shift_m, name, pc, cur, 2)
        i.d = dst
        return i
    sz = _SZ3[szc]
    name = _SHIFTS[(w >> 3) & 3][(w >> 8) & 1]
    i = _mk(h_shift_r, name, pc, cur, sz)
    i.r = reg
    cr = (w >> 9) & 7
    if w & 0x20:
        i.x = 1
        i.r2 = cr
    else:
        i.imm = cr or 8
    return i


def _gf(m, f, pc, w, cur):
    if 0xF200 <= w < 0xF400:
        if m.fpu is None:
            import m68k_fpu040
            m.fpu = m68k_fpu040.FPU(m)
        return m.fpu.decode(f, pc, w, cur)
    if (w & 0xFF00) == 0xF400:  # CINV / CPUSH
        i = _mk(h_cache, "cpush" if w & 0x20 else "cinv", pc, cur)
        i.x = (w >> 6) & 3
        i.cc = (w >> 3) & 3
        i.r = w & 7
        return i
    if (w & 0xFFE0) == 0xF500:
        i = _mk(h_pflush, "pflush", pc, cur)
        i.r = w & 7
        i.x = (w >> 3) & 3
        return i
    if (w & 0xFFD8) == 0xF548:
        i = _mk(h_ptest, "ptest", pc, cur)
        i.r = w & 7
        i.x = (w >> 5) & 1
        return i
    if (w & 0xFFE0) == 0xF600:
        i = _mk(h_move16, "move16", pc, cur + 4)
        i.x = (w >> 3) & 3
        i.r = w & 7
        i.imm = (f(cur) << 16) | f(cur + 2)
        return i
    if (w & 0xFFF8) == 0xF620:
        ext = f(cur)
        if not ext & 0x8000:
            raise Illegal()
        i = _mk(h_move16, "move16", pc, cur + 2)
        i.x = 5
        i.r = w & 7
        i.r2 = (ext >> 12) & 7
        return i
    i = _mk(h_line_f, "line_f", pc, cur)
    i.imm = w
    return i


_GROUP = (_g0, _gmove, _gmove, _gmove, _g4, _g5, _g6, _g7, _g8, _gaddsub, _ga, _gb, _gc, _gaddsub, _ge, _gf)
