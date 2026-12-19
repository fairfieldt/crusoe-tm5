"""Shared infrastructure for the Macintosh Quadra 800 model (`quadra.py`).

Mirrors the small subset of QEMU's device-model plumbing that the q800 machine
relies on, so device ports can stay line-for-line close to the QEMU sources:

* `Clock` / `Timer`  -- QEMU_CLOCK_VIRTUAL driven by the retired-instruction
  count (QEMU `-icount shift=N,sleep=off`), with QEMU timer-list semantics
  (`timer_mod`, `timer_del`, ordered expiry, run-to-now).
* `IRQ`             -- qemu_irq: a (handler, n) pair; `set(level)` calls the
  handler every time (no edge filtering), exactly like `qemu_set_irq`.
* `MMIORegion` + `mmio_read` / `mmio_write` -- QEMU's
  `memory_region_access_valid` + `access_with_adjusted_size` for big-endian
  devices (DEVICE_NATIVE_ENDIAN == big endian on m68k).  An invalid access
  raises `BusError` (QEMU: MEMTX_DECODE_ERROR -> m68k access fault).
"""

from __future__ import annotations

import heapq

try:  # The 68040 CPU agent adds BusError to m68k_frontend; fall back until then.
    from m68k_frontend import BusError  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - depends on concurrent CPU work
    class BusError(Exception):
        """Physical bus error (QEMU MEMTX_DECODE_ERROR / transaction failure)."""

        def __init__(self, address: int, is_write: bool = False, size: int = 1):
            super().__init__(f"bus error @ {address:#010x} ({'W' if is_write else 'R'}{size})")
            self.address = address
            self.is_write = is_write
            self.size = size


NANOSECONDS_PER_SECOND = 1_000_000_000
SCALE_NS = 1
SCALE_US = 1_000
SCALE_MS = 1_000_000
INT64_MAX = (1 << 63) - 1


def muldiv64(a: int, b: int, c: int) -> int:
    """QEMU muldiv64: (a * b) / c with a 128-bit intermediate (unsigned)."""
    return (a * b) // c


# ---------------------------------------------------------------------------
# Virtual clock & timers
# ---------------------------------------------------------------------------


class Clock:
    """QEMU_CLOCK_VIRTUAL under `-icount shift=S,sleep=off`.

    now = bias + icount * ns_per_insn.  `icount` is the number of instructions
    the CPU has *started* (QEMU charges a TB's instructions before executing it,
    so device accesses made by instruction k observe icount = k + 1).  `bias`
    grows when the CPU is idle (STOP) and the clock warps to the next deadline.
    """

    def __init__(self, ns_per_insn: int = 32):
        self.ns_per_insn = ns_per_insn
        self._icount = 0
        # When a CPU is attached, icount = _icount + (cpu.retired - cpu_base) + inflight,
        # where inflight = 1 while the CPU is executing an instruction (QEMU charges the
        # instruction before it runs) and 0 while timers/host code run between insns.
        self.cpu = None
        self.cpu_base = 0
        self.inflight = 0
        self.bias = 0
        self._heap: list[tuple[int, int, Timer]] = []
        self._seq = 0
        # Cached earliest pending deadline (ns) for the run loop's fast check.
        self.next_deadline = INT64_MAX

    @property
    def icount(self) -> int:
        cpu = self.cpu
        if cpu is None:
            return self._icount
        return self._icount + cpu.retired - self.cpu_base + self.inflight

    @icount.setter
    def icount(self, value: int) -> None:
        if self.cpu is not None:
            self.cpu_base = self.cpu.retired
            self.inflight = 0
        self._icount = value

    def attach_cpu(self, cpu) -> None:
        """Derive icount from `cpu.retired` from now on (keeps the current time)."""
        cur = self.icount
        self.cpu = cpu
        self.cpu_base = cpu.retired
        self.inflight = 0
        self._icount = cur

    def now_ns(self) -> int:
        cpu = self.cpu
        if cpu is None:
            return self.bias + self._icount * self.ns_per_insn
        return self.bias + (self._icount + cpu.retired - self.cpu_base + self.inflight) * self.ns_per_insn

    def now_ms(self) -> int:
        return self.now_ns() // SCALE_MS

    def new_timer(self, cb, opaque=None, scale: int = SCALE_NS, name: str = "") -> "Timer":
        return Timer(self, cb, opaque, scale, name)

    # -- timer list management (lazy-deletion heap ordered by (expire, seq)) --
    def _arm(self, t: "Timer") -> None:
        self._seq += 1
        t._seq = self._seq
        heapq.heappush(self._heap, (t.expire_ns, self._seq, t))
        if t.expire_ns < self.next_deadline:
            self.next_deadline = t.expire_ns

    def _recompute_deadline(self) -> None:
        h = self._heap
        while h and (h[0][2]._seq != h[0][1] or h[0][2].expire_ns < 0):
            heapq.heappop(h)
        self.next_deadline = h[0][0] if h else INT64_MAX

    def deadline(self) -> int:
        self._recompute_deadline()
        return self.next_deadline

    def run_timers(self) -> bool:
        """Fire every timer whose deadline <= now (QEMU timerlist_run_timers)."""
        current = self.now_ns()
        fired = False
        h = self._heap
        while True:
            while h and (h[0][2]._seq != h[0][1] or h[0][2].expire_ns < 0):
                heapq.heappop(h)
            if not h or h[0][0] > current:
                break
            _, _, t = heapq.heappop(h)
            t.expire_ns = -1
            t._seq = 0
            fired = True
            t.cb(t.opaque)
        self.next_deadline = h[0][0] if h else INT64_MAX
        return fired

    def warp_to_next_deadline(self) -> bool:
        """CPU idle: jump virtual time to the next timer deadline (sleep=off)."""
        d = self.deadline()
        if d == INT64_MAX:
            return False
        now = self.now_ns()
        if d > now:
            self.bias += d - now
        return True


class Timer:
    __slots__ = ("clock", "cb", "opaque", "scale", "name", "expire_ns", "_seq")

    def __init__(self, clock: Clock, cb, opaque, scale: int, name: str):
        self.clock = clock
        self.cb = cb
        self.opaque = opaque
        self.scale = scale
        self.name = name
        self.expire_ns = -1
        self._seq = 0

    def mod_ns(self, expire_ns: int) -> None:
        """timer_mod_ns: (re)arm at an absolute virtual-clock time in ns."""
        if expire_ns < 0:
            expire_ns = 0
        self.expire_ns = expire_ns
        self.clock._arm(self)

    def mod(self, expire: int) -> None:
        """timer_mod: expire in the timer's scale units (ns for timer_new_ns...)."""
        self.mod_ns(expire * self.scale)

    def delete(self) -> None:
        if self._seq:
            self._seq = 0
            self.expire_ns = -1
            # lazily removed from the heap; refresh cached deadline
            self.clock._recompute_deadline()

    def pending(self) -> bool:
        return self._seq != 0


# ---------------------------------------------------------------------------
# IRQ lines
# ---------------------------------------------------------------------------


class IRQ:
    """qemu_irq: calling set() always invokes handler(n, level)."""

    __slots__ = ("handler", "n", "name")

    def __init__(self, handler, n: int = 0, name: str = ""):
        self.handler = handler
        self.n = n
        self.name = name

    def set(self, level) -> None:
        self.handler(self.n, 1 if level else 0)

    def raise_(self) -> None:
        self.handler(self.n, 1)

    def lower(self) -> None:
        self.handler(self.n, 0)


def irq_invert(irq: IRQ) -> IRQ:
    """qemu_irq_invert."""
    return IRQ(lambda _n, level: irq.set(not level), 0, f"~{irq.name}")


NULL_IRQ = IRQ(lambda _n, _l: None, 0, "null")


def or_irq(out: IRQ, nlines: int) -> list[IRQ]:
    """TYPE_OR_IRQ: returns input lines whose logical OR drives `out`."""
    levels = [0] * nlines

    def handler(n: int, level: int) -> None:
        levels[n] = level
        out.set(any(levels))

    return [IRQ(handler, i, f"or{i}") for i in range(nlines)]


# ---------------------------------------------------------------------------
# MMIO regions (QEMU MemoryRegionOps semantics, big-endian devices)
# ---------------------------------------------------------------------------


class MMIORegion:
    """Base class for an I/O MemoryRegion.

    Subclasses implement `read(offset, size) -> int` and
    `write(offset, value, size)` exactly like QEMU's `.read`/`.write` ops.
    Class attributes mirror `MemoryRegionOps.valid` / `.impl`:
      valid_min / valid_max : 0 for valid_max means "all sizes valid" (QEMU compat)
      valid_unaligned       : allow unaligned accesses
      impl_min / impl_max   : 0 means QEMU defaults (1 / 4)
    `accepts(offset, size, is_write)` may be overridden (valid.accepts).
    `read_tx` / `write_tx` (read_with_attrs) may return False to signal
    MEMTX_DECODE_ERROR; default implementations wrap read/write.
    """

    name = "mmio"
    size = 0
    valid_min = 1
    valid_max = 4
    valid_unaligned = False
    impl_min = 0
    impl_max = 0
    has_accepts = False

    def accepts(self, offset: int, size: int, is_write: bool) -> bool:  # pragma: no cover
        return True

    def read(self, offset: int, size: int) -> int:
        return 0

    def write(self, offset: int, value: int, size: int) -> None:
        pass


def _access_valid(mr: MMIORegion, off: int, size: int, is_write: bool) -> bool:
    if mr.has_accepts and not mr.accepts(off, size, is_write):
        return False
    if not mr.valid_unaligned and (off & (size - 1)):
        return False
    if not mr.valid_max:
        return True
    return mr.valid_min <= size <= mr.valid_max


def mmio_read(mr: MMIORegion, off: int, size: int, paddr: int) -> int:
    """memory_region_dispatch_read for a big-endian device region."""
    if not _access_valid(mr, off, size, False):
        raise BusError(paddr, False, size)
    amin = mr.impl_min or 1
    amax = mr.impl_max or 4
    access_size = max(min(size, amax), amin)
    if access_size == size:
        return mr.read(off, size) & ((1 << (8 * size)) - 1)
    access_mask = (1 << (access_size * 8)) - 1
    value = 0
    i = 0
    while i < size:
        tmp = mr.read(off + i, access_size) & access_mask
        shift = (size - access_size - i) * 8
        value |= (tmp << shift) if shift >= 0 else (tmp >> -shift)
        i += access_size
    return value & ((1 << (8 * size)) - 1)


def mmio_write(mr: MMIORegion, off: int, value: int, size: int, paddr: int) -> None:
    """memory_region_dispatch_write for a big-endian device region."""
    if not _access_valid(mr, off, size, True):
        raise BusError(paddr, True, size)
    amin = mr.impl_min or 1
    amax = mr.impl_max or 4
    access_size = max(min(size, amax), amin)
    if access_size == size:
        mr.write(off, value, size)
        return
    access_mask = (1 << (access_size * 8)) - 1
    i = 0
    while i < size:
        shift = (size - access_size - i) * 8
        tmp = ((value >> shift) if shift >= 0 else (value << -shift)) & access_mask
        mr.write(off + i, tmp, access_size)
        i += access_size


class Container(MMIORegion):
    """memory_region_init container: subregions at offsets, holes -> fallback.

    `fallback` is the region used for holes (QEMU renders the parent's own ops
    behind its subregions); None means unassigned (bus error).
    Subregions are (offset, size, region); later-added regions with equal
    priority take precedence, matching QEMU's insertion order.
    """

    def __init__(self, name: str, size: int, fallback: MMIORegion | None = None):
        self.name = name
        self.size = size
        self.fallback = fallback
        self.subs: list[tuple[int, int, MMIORegion]] = []

    def add(self, offset: int, region: MMIORegion, size: int | None = None) -> None:
        self.subs.insert(0, (offset, size if size is not None else region.size, region))

    def lookup(self, off: int) -> tuple[MMIORegion | None, int]:
        for base, sz, r in self.subs:
            if base <= off < base + sz:
                if isinstance(r, Container):
                    sub, soff = r.lookup(off - base)
                    if sub is not None:
                        return sub, soff
                    continue
                return r, off - base
        if self.fallback is not None:
            return self.fallback, off
        return None, off

    def dispatch_read(self, off: int, size: int, paddr: int) -> int:
        r, roff = self.lookup(off)
        if r is None:
            raise BusError(paddr, False, size)
        return mmio_read(r, roff, size, paddr)

    def dispatch_write(self, off: int, value: int, size: int, paddr: int) -> None:
        r, roff = self.lookup(off)
        if r is None:
            raise BusError(paddr, True, size)
        mmio_write(r, roff, value, size, paddr)


class Fifo8:
    """util/fifo8.c: fixed-capacity byte ring buffer."""

    __slots__ = ("data", "capacity", "head", "num")

    def __init__(self, capacity: int):
        self.data = bytearray(capacity)
        self.capacity = capacity
        self.head = 0
        self.num = 0

    def reset(self) -> None:
        self.num = 0
        self.head = 0

    def push(self, v: int) -> None:
        assert self.num < self.capacity
        self.data[(self.head + self.num) % self.capacity] = v & 0xFF
        self.num += 1

    def push_all(self, buf, n: int | None = None) -> None:
        if n is None:
            n = len(buf)
        assert self.num + n <= self.capacity
        for i in range(n):
            self.data[(self.head + self.num) % self.capacity] = buf[i] & 0xFF
            self.num += 1

    def pop(self) -> int:
        assert self.num > 0
        v = self.data[self.head]
        self.head = (self.head + 1) % self.capacity
        self.num -= 1
        return v

    def pop_buf(self, maxlen: int) -> bytes:
        """fifo8_pop_buf: pop up to maxlen bytes (handles wrap)."""
        n = min(maxlen, self.num)
        out = bytearray(n)
        for i in range(n):
            out[i] = self.data[self.head]
            self.head = (self.head + 1) % self.capacity
        self.num -= n
        return bytes(out)

    def drop(self, n: int) -> None:
        n = min(n, self.num)
        self.head = (self.head + n) % self.capacity
        self.num -= n

    def peek_contiguous(self, maxlen: int) -> bytes:
        """fifo8_peek_bufptr: contiguous bytes from head (may be < maxlen on wrap)."""
        n = min(maxlen, self.num, self.capacity - self.head)
        return bytes(self.data[self.head:self.head + n])

    def num_used(self) -> int:
        return self.num

    def num_free(self) -> int:
        return self.capacity - self.num

    def is_empty(self) -> bool:
        return self.num == 0

    def is_full(self) -> bool:
        return self.num == self.capacity
