"""Quadra 800 peripherals: ESCC (Z8530 SCC), DP8393X (SONIC), SWIM, ASC/EASC.

Faithful Python ports of the QEMU 11.1 device models that `-M q800` builds in
hw/m68k/q800.c:

* `ESCC`     <- hw/char/escc.c   (disabled=0, frequency=3686418, it_shift=1,
                                  bit_swap=true, chnA/B type = serial,
                                  no chardev backends)
* `DP8393X`  <- hw/net/dp8393x.c (it_shift=2, big_endian=true, dma_mr =
                                  system memory, no network backend)
* `SWIM`     <- hw/block/swim.c  (no floppy drives)
* `ASC`      <- hw/audio/asc.c   (asctype=ASC_TYPE_EASC by default) plus a
                                  deterministic model of the `-audiodev none`
                                  mixing-engine pipeline that drives
                                  asc_out_cb() from QEMU_CLOCK_VIRTUAL.

Every function cites the QEMU function it ports.  IRQ lines are driven with
`IRQ.set()` exactly where QEMU calls qemu_set_irq / qemu_irq_raise / lower.
Migration, tracing and host-audio plumbing are omitted.

Region map (offsets relative to IO_BASE = 0x50000000, the q800 "mac-io"
container; the parent maps them):

    DP8393X.mmio  0x0a000  size 0x100   (SONIC_REG_COUNT << 2)
    ESCC.mmio     0x0c020  size 0x008   (ESCC_SIZE << 1)
    ESCC.alias    0x0c000  size 0x008   ("escc-alias": alias of ESCC.mmio 0..8)
    ASC.mmio      0x14000  size 0x2000  (Container; holes -> BusError)
    SWIM.mmio     0x1e000  size 0x2000  (Container; IWM or ISM sub-region)

The SONIC MAC PROM (0x08000, ROM, built by q800.c) is not a device region;
`q800_sonic_prom(mac)` returns its contents for the parent to map as ROM.
"""

from __future__ import annotations

import collections
import zlib

from quadra_core import (
    NANOSECONDS_PER_SECOND,
    SCALE_US,
    Clock,
    Container,
    IRQ,
    MMIORegion,
)

M8 = 0xFF
M16 = 0xFFFF
M32 = 0xFFFF_FFFF
M64 = 0xFFFF_FFFF_FFFF_FFFF


def _s16(v: int) -> int:
    """C conversion of an int to int16_t (two's complement wrap)."""
    v &= M16
    return v - 0x10000 if v & 0x8000 else v


def _s8(v: int) -> int:
    """C (int8_t) cast."""
    v &= M8
    return v - 0x100 if v & 0x80 else v


def _s32(v: int) -> int:
    """C conversion to int / int32_t (two's complement wrap)."""
    v &= M32
    return v - 0x1_0000_0000 if v & 0x8000_0000 else v


def _cdiv(a: int, b: int) -> int:
    """C integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _muldiv64(a: int, b: int, c: int) -> int:
    """include/qemu/host-utils.h muldiv64: (__int128)(uint64)a * b / c -> uint64."""
    return (((a & M64) * b) // c) & M64


# ---------------------------------------------------------------------------
# Generic region helpers (local; quadra_core only provides the base class)
# ---------------------------------------------------------------------------


class IORegion(MMIORegion):
    """memory_region_init_io(): a region whose MemoryRegionOps are callables.

    `valid_*` / `impl_*` mirror MemoryRegionOps.valid / .impl (0 = QEMU
    default), so `quadra_core.mmio_read/mmio_write` apply QEMU's
    memory_region_access_valid + access_with_adjusted_size unchanged.
    """

    def __init__(self, name: str, size: int, read, write, *,
                 valid_min: int = 1, valid_max: int = 4,
                 valid_unaligned: bool = False,
                 impl_min: int = 0, impl_max: int = 0):
        self.name = name
        self.size = size
        self._read = read
        self._write = write
        self.valid_min = valid_min
        self.valid_max = valid_max
        self.valid_unaligned = valid_unaligned
        self.impl_min = impl_min
        self.impl_max = impl_max

    def read(self, offset: int, size: int) -> int:
        return self._read(offset, size)

    def write(self, offset: int, value: int, size: int) -> None:
        self._write(offset, value, size)


def _container_set_only(container: Container, offset: int, region: MMIORegion) -> None:
    """memory_region_del_subregion(old) + memory_region_add_subregion(new).

    Used by SWIM, whose container always holds exactly one sub-region.
    """
    container.subs.clear()
    container.add(offset, region)


# ===========================================================================
# ESCC -- hw/char/escc.c
# ===========================================================================

MAC_CLOCK = 3686418          # q800.c: ESCC "frequency"
ESCC_SIZE = 4
ESCC_SERIAL_REGS = 16
ESCC_SERIO_QUEUE_SIZE = 256

ESCC_CHN_A, ESCC_CHN_B = 0, 1          # ESCCChnID
ESCC_SERIAL, ESCC_KBD, ESCC_MOUSE = 0, 1, 2   # ESCCChnType

SERIAL_CTRL, SERIAL_DATA = 0, 1

# Write registers
W_CMD, W_INTR, W_IVEC, W_RXCTRL, W_TXCTRL1, W_TXCTRL2 = 0, 1, 2, 3, 4, 5
W_SYNC1, W_SYNC2, W_TXBUF, W_MINTR, W_MISC1, W_CLOCK = 6, 7, 8, 9, 10, 11
W_BRGLO, W_BRGHI, W_MISC2, W_EXTINT = 12, 13, 14, 15

CMD_PTR_MASK = 0x07
CMD_CMD_MASK = 0x38
CMD_HI = 0x08
CMD_CLR_TXINT = 0x28
CMD_CLR_IUS = 0x38
INTR_INTALL = 0x01
INTR_TXINT = 0x02
INTR_PAR_SPEC = 0x04
INTR_RXMODEMSK = 0x18
INTR_RXINT1ST = 0x08
INTR_RXINTALL = 0x10
INTR_WTRQ_TXRX = 0x20
RXCTRL_RXEN = 0x01
RXCTRL_HUNT = 0x10
TXCTRL1_PAREN = 0x01
TXCTRL1_PAREV = 0x02
TXCTRL1_1STOP = 0x04
TXCTRL1_2STOP = 0x0C
TXCTRL1_STPMSK = 0x0C
TXCTRL1_CLK1X = 0x00
TXCTRL1_CLK16X = 0x40
TXCTRL1_CLK32X = 0x80
TXCTRL1_CLKMSK = 0xC0
TXCTRL2_TXCRC = 0x01
TXCTRL2_TXEN = 0x08
TXCTRL2_BITMSK = 0x60
TXCTRL2_5BITS = 0x00
TXCTRL2_7BITS = 0x20
TXCTRL2_6BITS = 0x40
TXCTRL2_8BITS = 0x60
MINTR_VIS = 0x01
MINTR_NV = 0x02
MINTR_STATUSHI = 0x10
MINTR_SOFTIACK = 0x20
MINTR_RST_MASK = 0xC0
MINTR_RST_B = 0x40
MINTR_RST_A = 0x80
MINTR_RST_ALL = 0xC0
MISC1_ENC_MASK = 0x60
CLOCK_TRXC = 0x08
MISC2_BRG_EN = 0x01
MISC2_BRG_SRC = 0x02
MISC2_LCL_LOOP = 0x10
MISC2_PLLCMD0 = 0x20
MISC2_PLLCMD1 = 0x40
MISC2_PLLCMD2 = 0x80
EXTINT_DCD = 0x08
EXTINT_SYNCINT = 0x10
EXTINT_CTSINT = 0x20
EXTINT_TXUNDRN = 0x40
EXTINT_BRKINT = 0x80

# Read registers
R_STATUS, R_SPEC, R_IVEC, R_INTR, R_IPEN = 0, 1, 2, 3, 4
R_TXCTRL1, R_TXCTRL2, R_BC, R_RXBUF, R_RXCTRL = 5, 6, 7, 8, 9
R_MISC, R_MISC1, R_BRGLO, R_BRGHI, R_MISC1I, R_EXTINT = 10, 11, 12, 13, 14, 15

STATUS_RXAV = 0x01
STATUS_ZERO = 0x02
STATUS_TXEMPTY = 0x04
STATUS_DCD = 0x08
STATUS_SYNC = 0x10
STATUS_CTS = 0x20
STATUS_TXUNDRN = 0x40
STATUS_BRK = 0x80
SPEC_ALLSENT = 0x01
SPEC_BITS8 = 0x06
IVEC_TXINTB = 0x00
IVEC_LONOINT = 0x06
IVEC_LORXINTA = 0x0C
IVEC_LORXINTB = 0x04
IVEC_LOTXINTA = 0x08
IVEC_HINOINT = 0x60
IVEC_HIRXINTA = 0x30
IVEC_HIRXINTB = 0x20
IVEC_HITXINTA = 0x10
INTR_EXTINTB = 0x01
INTR_TXINTB = 0x02
INTR_RXINTB = 0x04
INTR_EXTINTA = 0x08
INTR_TXINTA = 0x10
INTR_RXINTA = 0x20
MISC_2CLKMISS = 0x40

# escc_mem_write SERIAL_CTRL: write registers that are simply stored
# ("case W_INTR ... W_IVEC / W_SYNC1 ... W_TXBUF / W_MISC1 ... W_CLOCK /
#  W_MISC2 ... W_EXTINT").
_ESCC_PLAIN_WREGS = frozenset({W_INTR, W_IVEC, W_SYNC1, W_SYNC2, W_TXBUF,
                               W_MISC1, W_CLOCK, W_MISC2, W_EXTINT})


class ESCCChannel:
    """ESCCChannelState (serial type only: kbd/mouse paths are not used by q800).

    `chn` is the channel ID (ESCC_CHN_A / ESCC_CHN_B).  QEMU stores channel B
    in chn[0] and channel A in chn[1] (escc_init1: chn[i].chn = 1 - i).
    """

    def __init__(self, chn: int, irq: IRQ):
        self.irq = irq
        self.chn = chn
        self.type = ESCC_SERIAL
        self.disabled = 0
        self.clock = 0
        self.otherchn: ESCCChannel | None = None
        self.reg = 0
        self.wregs = bytearray(ESCC_SERIAL_REGS)
        self.rregs = bytearray(ESCC_SERIAL_REGS)
        self.rxint = self.txint = 0
        self.rxint_under_svc = self.txint_under_svc = 0
        self.rx = self.tx = 0
        # ESCCSERIOQueue (only used by kbd/mouse channel types)
        self.queue = bytearray(ESCC_SERIO_QUEUE_SIZE)
        self.q_rptr = self.q_wptr = self.q_count = 0
        self.e0_mode = self.led_mode = self.caps_lock_mode = self.num_lock_mode = 0
        self.sunmouse_dx = self.sunmouse_dy = self.sunmouse_buttons = 0
        # Host "chardev" (off by default == q800 with no serial backend).
        self.chr_connected = False
        self.host_rx: collections.deque[int] = collections.deque()
        self.host_tx = bytearray()
        self.host_tx_cb = None


class ESCC:
    """Z85C30 ESCC as configured by q800_machine_init().

    Constructor: ESCC(clock, irq_a, irq_b).  `irq_a` is sysbus IRQ 1
    (chn[1], channel A), `irq_b` is sysbus IRQ 0 (chn[0], channel B); q800
    ORs them (TYPE_OR_IRQ) into GLUE_IRQ_IN_ESCC.

    Host serial API (opt-in; default is QEMU with chrA/chrB = NULL):
      host_attach('A'|'B', on_tx=None) -> behave as if a chardev is attached
      host_inject('A'|'B', data)       -> bytes "received" from the chardev
      host_take_tx('A'|'B') -> bytes   -> bytes the guest transmitted
    """

    def __init__(self, clock: Clock, irq_a: IRQ, irq_b: IRQ, *,
                 frequency: int = MAC_CLOCK, it_shift: int = 1,
                 bit_swap: bool = True, disabled: int = 0):
        self.clock = clock
        self.frequency = frequency
        self.it_shift = it_shift
        self.bit_swap = bit_swap
        self.disabled = disabled
        # escc_init1: chn[0] = channel B, chn[1] = channel A
        self.chn = [ESCCChannel(ESCC_CHN_B, irq_b), ESCCChannel(ESCC_CHN_A, irq_a)]
        self.chn[0].otherchn = self.chn[1]
        self.chn[1].otherchn = self.chn[0]
        # escc_realize
        for c in self.chn:
            c.disabled = disabled
        # escc_mem_ops: DEVICE_NATIVE_ENDIAN, valid 1..1
        self.mmio = IORegion("escc", ESCC_SIZE << it_shift,
                             self.mem_read, self.mem_write,
                             valid_min=1, valid_max=1)
        # q800.c "escc-alias": memory_region_init_alias(mmio, 0, 0x8).  The
        # alias covers the whole 8-byte region at offset 0, so it is the same
        # region object; map it at SCC_BASE - IO_BASE - 0x20 with size 8.
        self.alias = self.mmio
        self.alias_size = 0x8
        self.reset()

    # -- address decode (reg_shift / chn_shift) --
    def _reg_shift(self) -> int:
        return self.it_shift + 1 if self.bit_swap else self.it_shift

    def _chn_shift(self) -> int:
        return self.it_shift if self.bit_swap else self.it_shift + 1

    # -- SERIO queue (clear_queue/put_queue/get_queue; kbd/mouse only) --
    @staticmethod
    def _clear_queue(s: ESCCChannel) -> None:
        s.q_rptr = s.q_wptr = s.q_count = 0

    def _get_queue(self, s: ESCCChannel) -> int:
        if s.q_count == 0:
            return 0
        val = s.queue[s.q_rptr]
        s.q_rptr = (s.q_rptr + 1) % ESCC_SERIO_QUEUE_SIZE
        s.q_count -= 1
        if s.q_count > 0:
            self._serial_receive_byte(s, 0)
        return val

    # -- IRQ (escc_update_irq_chn / escc_update_irq) --
    @staticmethod
    def _update_irq_chn(s: ESCCChannel) -> int:
        w1 = s.wregs[W_INTR]
        if (((w1 & INTR_TXINT) and s.txint == 1)
                or (((w1 & INTR_RXMODEMSK) == INTR_RXINT1ST
                     or (w1 & INTR_RXMODEMSK) == INTR_RXINTALL) and s.rxint == 1)
                or ((s.wregs[W_EXTINT] & EXTINT_BRKINT)
                    and (s.rregs[R_STATUS] & STATUS_BRK))):
            return 1
        return 0

    def _update_irq(self, s: ESCCChannel) -> None:
        irq = self._update_irq_chn(s) | self._update_irq_chn(s.otherchn)
        s.irq.set(irq)

    # -- resets --
    def _reset_chn(self, s: ESCCChannel) -> None:
        """escc_reset_chn."""
        s.reg = 0
        s.rx = s.tx = 0
        s.rxint = s.txint = 0
        s.rxint_under_svc = s.txint_under_svc = 0
        s.e0_mode = s.led_mode = s.caps_lock_mode = s.num_lock_mode = 0
        s.sunmouse_dx = s.sunmouse_dy = s.sunmouse_buttons = 0
        self._clear_queue(s)

    def _soft_reset_chn(self, s: ESCCChannel) -> None:
        """escc_soft_reset_chn."""
        self._reset_chn(s)
        w, r = s.wregs, s.rregs
        w[W_CMD] = 0
        w[W_INTR] &= INTR_PAR_SPEC | INTR_WTRQ_TXRX
        w[W_RXCTRL] &= ~RXCTRL_RXEN & M8
        w[W_TXCTRL1] |= TXCTRL1_1STOP
        w[W_TXCTRL2] &= TXCTRL2_TXCRC | TXCTRL2_8BITS
        w[W_MINTR] &= ~MINTR_SOFTIACK & M8
        w[W_MISC1] &= MISC1_ENC_MASK
        w[W_MISC2] &= MISC2_BRG_EN | MISC2_BRG_SRC | MISC2_PLLCMD1 | MISC2_PLLCMD2
        w[W_MISC2] |= MISC2_PLLCMD0
        w[W_EXTINT] = (EXTINT_DCD | EXTINT_SYNCINT | EXTINT_CTSINT
                       | EXTINT_TXUNDRN | EXTINT_BRKINT)
        r[R_STATUS] &= STATUS_DCD | STATUS_SYNC | STATUS_CTS | STATUS_BRK
        r[R_STATUS] |= STATUS_TXEMPTY | STATUS_TXUNDRN
        if s.disabled:
            r[R_STATUS] |= STATUS_DCD | STATUS_SYNC | STATUS_CTS
        r[R_SPEC] &= SPEC_ALLSENT
        r[R_SPEC] |= SPEC_BITS8
        r[R_INTR] = 0
        r[R_MISC] &= MISC_2CLKMISS

    def _hard_reset_chn(self, s: ESCCChannel) -> None:
        """escc_hard_reset_chn."""
        self._soft_reset_chn(s)
        w = s.wregs
        w[W_MINTR] &= MINTR_VIS | MINTR_NV
        w[W_MINTR] |= MINTR_RST_B | MINTR_RST_A
        w[W_MISC1] = 0
        w[W_CLOCK] = CLOCK_TRXC
        w[W_MISC2] &= MISC2_PLLCMD1 | MISC2_PLLCMD2
        w[W_MISC2] |= MISC2_LCL_LOOP | MISC2_PLLCMD0

    def reset(self) -> None:
        """escc_reset (legacy device reset): zero all regs, set TXEMPTY."""
        for cs in self.chn:
            for j in range(ESCC_SERIAL_REGS):
                cs.rregs[j] = 0
                cs.wregs[j] = 0
            cs.rregs[R_STATUS] |= STATUS_TXEMPTY
            self._reset_chn(cs)

    # -- interrupt bookkeeping (set_rxint / set_txint / clr_rxint / clr_txint) --
    def _set_rxint(self, s: ESCCChannel) -> None:
        s.rxint = 1
        s.rxint_under_svc = 1
        o = s.otherchn
        if s.chn == ESCC_CHN_A:
            s.rregs[R_INTR] |= INTR_RXINTA
            o.rregs[R_IVEC] = IVEC_HIRXINTA if s.wregs[W_MINTR] & MINTR_STATUSHI else IVEC_LORXINTA
        else:
            o.rregs[R_INTR] |= INTR_RXINTB
            s.rregs[R_IVEC] = IVEC_HIRXINTB if s.wregs[W_MINTR] & MINTR_STATUSHI else IVEC_LORXINTB
        self._update_irq(s)

    def _set_txint(self, s: ESCCChannel) -> None:
        s.txint = 1
        if not s.rxint_under_svc:
            s.txint_under_svc = 1
            o = s.otherchn
            if s.chn == ESCC_CHN_A:
                if s.wregs[W_INTR] & INTR_TXINT:
                    s.rregs[R_INTR] |= INTR_TXINTA
                o.rregs[R_IVEC] = IVEC_HITXINTA if s.wregs[W_MINTR] & MINTR_STATUSHI else IVEC_LOTXINTA
            else:
                s.rregs[R_IVEC] = IVEC_TXINTB
                if s.wregs[W_INTR] & INTR_TXINT:
                    o.rregs[R_INTR] |= INTR_TXINTB
            self._update_irq(s)

    def _clr_rxint(self, s: ESCCChannel) -> None:
        s.rxint = 0
        s.rxint_under_svc = 0
        o = s.otherchn
        noint = IVEC_HINOINT if s.wregs[W_MINTR] & MINTR_STATUSHI else IVEC_LONOINT
        if s.chn == ESCC_CHN_A:
            o.rregs[R_IVEC] = noint
            s.rregs[R_INTR] &= ~INTR_RXINTA & M8
        else:
            s.rregs[R_IVEC] = noint
            o.rregs[R_INTR] &= ~INTR_RXINTB & M8
        if s.txint:
            self._set_txint(s)
        self._update_irq(s)

    def _clr_txint(self, s: ESCCChannel) -> None:
        s.txint = 0
        s.txint_under_svc = 0
        o = s.otherchn
        noint = IVEC_HINOINT if s.wregs[W_MINTR] & MINTR_STATUSHI else IVEC_LONOINT
        if s.chn == ESCC_CHN_A:
            o.rregs[R_IVEC] = noint
            s.rregs[R_INTR] &= ~INTR_TXINTA & M8
        else:
            o.rregs[R_INTR] &= ~INTR_TXINTB & M8
            s.rregs[R_IVEC] = noint
            o.rregs[R_INTR] &= ~INTR_TXINTB & M8
        if s.rxint:
            self._set_rxint(s)
        self._update_irq(s)

    def _update_parameters(self, s: ESCCChannel) -> None:
        """escc_update_parameters: only issues a chardev ioctl; no-op without
        a backend (and the host API has no use for line parameters)."""
        return

    # -- receive path (serial_can_receive / serial_receive_byte / ...) --
    @staticmethod
    def _serial_can_receive(s: ESCCChannel) -> int:
        if (s.wregs[W_RXCTRL] & RXCTRL_RXEN) == 0 or (s.rregs[R_STATUS] & STATUS_RXAV):
            return 0
        return 1

    def _serial_receive_byte(self, s: ESCCChannel, ch: int) -> None:
        s.rregs[R_STATUS] |= STATUS_RXAV
        s.rx = ch & M8
        self._set_rxint(s)

    def _serial_receive_break(self, s: ESCCChannel) -> None:
        s.rregs[R_STATUS] |= STATUS_BRK
        self._update_irq(s)

    # -- MMIO (escc_mem_write / escc_mem_read) --
    def mem_write(self, addr: int, val: int, size: int) -> None:
        val &= 0xFF
        saddr = (addr >> self._reg_shift()) & 1
        s = self.chn[(addr >> self._chn_shift()) & 1]
        if saddr == SERIAL_CTRL:
            newreg = 0
            reg = s.reg
            if reg == W_CMD:
                newreg = val & CMD_PTR_MASK
                val &= CMD_CMD_MASK
                if val == CMD_HI:
                    newreg |= CMD_HI
                elif val == CMD_CLR_TXINT:
                    self._clr_txint(s)
                elif val == CMD_CLR_IUS:
                    if s.rxint_under_svc:
                        s.rxint_under_svc = 0
                        if s.txint:
                            self._set_txint(s)
                    elif s.txint_under_svc:
                        s.txint_under_svc = 0
                    self._update_irq(s)
            elif reg == W_RXCTRL:
                s.wregs[reg] = val
                if val & RXCTRL_HUNT:
                    s.rregs[R_STATUS] |= STATUS_SYNC
            elif reg in _ESCC_PLAIN_WREGS:
                s.wregs[reg] = val
            elif reg == W_TXCTRL1:
                s.wregs[reg] = val
                s.rregs[R_SPEC] |= SPEC_ALLSENT
                self._update_parameters(s)
            elif reg == W_TXCTRL2:
                s.wregs[reg] = val
                self._update_parameters(s)
            elif reg in (W_BRGLO, W_BRGHI):
                s.wregs[reg] = val
                s.rregs[reg] = val
                self._update_parameters(s)
            elif reg == W_MINTR:
                rst = val & MINTR_RST_MASK
                if rst == MINTR_RST_B:
                    self._soft_reset_chn(self.chn[0])
                    self._host_pump_all()
                    return          # NB: QEMU returns without touching s->reg
                if rst == MINTR_RST_A:
                    self._soft_reset_chn(self.chn[1])
                    self._host_pump_all()
                    return
                if rst == MINTR_RST_ALL:
                    self._hard_reset_chn(self.chn[0])
                    self._hard_reset_chn(self.chn[1])
                    self._host_pump_all()
                    return
            if s.reg == 0:
                s.reg = newreg
            else:
                s.reg = 0
            self._host_pump(s)
        else:  # SERIAL_DATA
            # Lower the irq when data is written to the Tx buffer...
            s.txint = 0
            self._update_irq(s)
            s.tx = val
            if s.wregs[W_TXCTRL2] & TXCTRL2_TXEN:
                if s.wregs[W_MISC2] & MISC2_LCL_LOOP:
                    self._serial_receive_byte(s, s.tx)
                elif s.chr_connected:
                    # qemu_chr_fe_write_all(&s->chr, &s->tx, 1)
                    s.host_tx.append(s.tx)
                    if s.host_tx_cb is not None:
                        s.host_tx_cb(s.tx)
                # escc_kbd path not reachable (q800: serial channels)
            s.rregs[R_STATUS] |= STATUS_TXEMPTY
            s.rregs[R_SPEC] |= SPEC_ALLSENT
            self._set_txint(s)

    def mem_read(self, addr: int, size: int) -> int:
        saddr = (addr >> self._reg_shift()) & 1
        s = self.chn[(addr >> self._chn_shift()) & 1]
        if saddr == SERIAL_CTRL:
            ret = s.rregs[s.reg]
            s.reg = 0
            return ret
        # SERIAL_DATA
        s.rregs[R_STATUS] &= ~STATUS_RXAV & M8
        self._clr_rxint(s)
        if s.type in (ESCC_KBD, ESCC_MOUSE):
            ret = self._get_queue(s)
        else:
            ret = s.rx
        # qemu_chr_fe_accept_input(&s->chr)
        self._host_pump(s)
        return ret

    # -- host serial API ---------------------------------------------------
    def _chan(self, which) -> ESCCChannel:
        if which in ("A", "a", ESCC_CHN_A):
            return self.chn[1]
        if which in ("B", "b", ESCC_CHN_B):
            return self.chn[0]
        raise ValueError(f"bad ESCC channel {which!r}")

    def host_attach(self, which, on_tx=None) -> None:
        """Opt in: channel behaves as if a chardev backend were connected
        (escc_realize: clock = frequency / 2; TX bytes go to the host)."""
        s = self._chan(which)
        s.chr_connected = True
        s.clock = self.frequency // 2
        s.host_tx_cb = on_tx

    def host_inject(self, which, data: bytes) -> None:
        """Queue bytes from the host side.  Delivered one at a time through
        serial_can_receive/serial_receive1, as QEMU's chardev frontend does."""
        s = self._chan(which)
        if not s.chr_connected:
            return  # no chardev: QEMU never receives anything
        s.host_rx.extend(data)
        self._host_pump(s)

    def host_break(self, which) -> None:
        """serial_event(CHR_EVENT_BREAK)."""
        s = self._chan(which)
        if s.chr_connected:
            self._serial_receive_break(s)

    def host_take_tx(self, which) -> bytes:
        s = self._chan(which)
        out = bytes(s.host_tx)
        s.host_tx.clear()
        return out

    def _host_pump(self, s: ESCCChannel) -> None:
        # Approximation: QEMU's main loop polls can_read asynchronously; here
        # pending host bytes are offered after inject, after every control
        # write and after every data read (qemu_chr_fe_accept_input).
        if s.chr_connected and s.host_rx and self._serial_can_receive(s):
            self._serial_receive_byte(s, s.host_rx.popleft())   # serial_receive1

    def _host_pump_all(self) -> None:
        for c in self.chn:
            self._host_pump(c)


# ===========================================================================
# DP8393X (SONIC) -- hw/net/dp8393x.c
# ===========================================================================

SONIC_REG_COUNT = 0x40

SONIC_CR, SONIC_DCR, SONIC_RCR, SONIC_TCR = 0x00, 0x01, 0x02, 0x03
SONIC_IMR, SONIC_ISR, SONIC_UTDA, SONIC_CTDA = 0x04, 0x05, 0x06, 0x07
SONIC_TPS, SONIC_TFC, SONIC_TSA0, SONIC_TSA1 = 0x08, 0x09, 0x0A, 0x0B
SONIC_TFS, SONIC_URDA, SONIC_CRDA, SONIC_CRBA0 = 0x0C, 0x0D, 0x0E, 0x0F
SONIC_CRBA1, SONIC_RBWC0, SONIC_RBWC1, SONIC_EOBC = 0x10, 0x11, 0x12, 0x13
SONIC_URRA, SONIC_RSA, SONIC_REA, SONIC_RRP = 0x14, 0x15, 0x16, 0x17
SONIC_RWP, SONIC_TRBA0, SONIC_TRBA1, SONIC_LLFA = 0x18, 0x19, 0x1A, 0x1F
SONIC_TTDA, SONIC_CEP, SONIC_CAP2, SONIC_CAP1 = 0x20, 0x21, 0x22, 0x23
SONIC_CAP0, SONIC_CE, SONIC_CDP, SONIC_CDC = 0x24, 0x25, 0x26, 0x27
SONIC_SR, SONIC_WT0, SONIC_WT1, SONIC_RSC = 0x28, 0x29, 0x2A, 0x2B
SONIC_CRCT, SONIC_FAET, SONIC_MPT, SONIC_MDT = 0x2C, 0x2D, 0x2E, 0x2F
SONIC_DCR2 = 0x3F

SONIC_CR_HTX = 0x0001
SONIC_CR_TXP = 0x0002
SONIC_CR_RXDIS = 0x0004
SONIC_CR_RXEN = 0x0008
SONIC_CR_STP = 0x0010
SONIC_CR_ST = 0x0020
SONIC_CR_RST = 0x0080
SONIC_CR_RRRA = 0x0100
SONIC_CR_LCAM = 0x0200
SONIC_CR_MASK = 0x03BF

SONIC_DCR_DW = 0x0020
SONIC_DCR_LBR = 0x2000
SONIC_DCR_EXBUS = 0x8000

SONIC_RCR_PRX = 0x0001
SONIC_RCR_LBK = 0x0002
SONIC_RCR_FAER = 0x0004
SONIC_RCR_CRCR = 0x0008
SONIC_RCR_CRS = 0x0020
SONIC_RCR_LPKT = 0x0040
SONIC_RCR_BC = 0x0080
SONIC_RCR_MC = 0x0100
SONIC_RCR_LB0 = 0x0200
SONIC_RCR_LB1 = 0x0400
SONIC_RCR_AMC = 0x0800
SONIC_RCR_PRO = 0x1000
SONIC_RCR_BRD = 0x2000
SONIC_RCR_RNT = 0x4000

SONIC_TCR_PTX = 0x0001
SONIC_TCR_BCM = 0x0002
SONIC_TCR_FU = 0x0004
SONIC_TCR_EXC = 0x0040
SONIC_TCR_CRSL = 0x0080
SONIC_TCR_NCRS = 0x0100
SONIC_TCR_EXD = 0x0400
SONIC_TCR_CRCI = 0x2000
SONIC_TCR_PINT = 0x8000

SONIC_ISR_RBAE = 0x0010
SONIC_ISR_RBE = 0x0020
SONIC_ISR_RDE = 0x0040
SONIC_ISR_TC = 0x0080
SONIC_ISR_TXDN = 0x0200
SONIC_ISR_PKTRX = 0x0400
SONIC_ISR_PINT = 0x0800
SONIC_ISR_LCD = 0x1000

SONIC_DESC_EOL = 0x0001
SONIC_DESC_ADDR = 0xFFFE

ETH_ZLEN = 60
SONIC_TX_BUFFER_SIZE = 0x10000

# dp8393x_write: registers with special write semantics (table-driven).
#   "ro"  : read-only, write ignored (CAP2/1/0, SR, MDT)
#   mask  : stored as val & mask
#   "inv" : stored as val ^ 0xffff (CRCT, FAET, MPT)
_SONIC_WRITE_MASK = {SONIC_TCR: 0xF000, SONIC_RCR: 0xFFE0}
_SONIC_WRITE_RO = frozenset({SONIC_CAP2, SONIC_CAP1, SONIC_CAP0, SONIC_SR, SONIC_MDT})
_SONIC_WRITE_INV = frozenset({SONIC_CRCT, SONIC_FAET, SONIC_MPT})
_SONIC_WRITE_PTR = frozenset({SONIC_RSA, SONIC_REA, SONIC_RRP, SONIC_RWP})


def _revbit8(x: int) -> int:
    return int(f"{x & 0xFF:08b}"[::-1], 2)


def q800_sonic_prom(mac: bytes, size: int = 0x1000) -> bytes:
    """q800_machine_init: contents of the "dp8393x-q800.prom" ROM at
    SONIC_PROM_BASE (bit-reversed MAC + checksum byte at offset 7)."""
    prom = bytearray(size)
    checksum = 0
    for i in range(6):
        prom[i] = _revbit8(mac[i])
        checksum ^= prom[i]
    prom[7] = (0xFF - checksum) & 0xFF
    return bytes(prom)


class DP8393X:
    """National Semiconductor DP83932 SONIC (q800: it_shift=2, big_endian).

    Constructor: DP8393X(clock, irq, mac, dma_read(addr, n) -> bytes,
    dma_write(addr, data)).  DMA accesses go to the system address space
    (q800 sets dma_mr = get_system_memory()); the parent must return n bytes
    for any address (QEMU's unassigned-read value for holes) and ignore
    writes to holes.  There is no network backend: transmitted frames are
    dropped (optionally recorded via `on_tx` / `tx_log`) and nothing is ever
    received from outside; RCR loopback mode delivers to ourselves exactly
    like qemu_receive_packet().
    """

    def __init__(self, clock: Clock, irq: IRQ, mac: bytes, dma_read, dma_write, *,
                 it_shift: int = 2, big_endian: bool = True, on_tx=None,
                 tx_log_len: int = 0):
        self.clock = clock
        self.irq = irq
        self.mac = bytes(mac)
        self.dma_read = dma_read
        self.dma_write = dma_write
        self.it_shift = it_shift
        self.big_endian = big_endian
        self.on_tx = on_tx
        self.tx_log: collections.deque[bytes] = collections.deque(maxlen=tx_log_len or None)
        self._log_tx = tx_log_len > 0
        # dp8393xState (zero-initialised object)
        self.last_rba_is_full = False
        self.irq_level = 0
        self.wt_last_update = 0
        self.cam = [[0, 0, 0] for _ in range(16)]
        self.regs = [0] * SONIC_REG_COUNT
        self.tx_buffer = bytearray(SONIC_TX_BUFFER_SIZE)
        self.loopback_packet = 0
        # dp8393x_realize
        # dp8393x_ops: .impl.min_access_size = 2, NATIVE endian, valid default
        self.mmio = IORegion("dp8393x-regs", SONIC_REG_COUNT << it_shift,
                             self.mem_read, self.mem_write, impl_min=2)
        self.watchdog = clock.new_timer(self._watchdog_cb, None, name="dp8393x.watchdog")
        self.reset()

    # -- concatenated register accessors --
    def _cdp(self) -> int:
        return ((self.regs[SONIC_URRA] << 16) | self.regs[SONIC_CDP]) & M32

    def _crba(self) -> int:
        return ((self.regs[SONIC_CRBA1] << 16) | self.regs[SONIC_CRBA0]) & M32

    def _crda(self) -> int:
        return ((self.regs[SONIC_URDA] << 16) | (self.regs[SONIC_CRDA] & SONIC_DESC_ADDR)) & M32

    def _rbwc(self) -> int:
        return ((self.regs[SONIC_RBWC1] << 16) | self.regs[SONIC_RBWC0]) & M32

    def _rrp(self) -> int:
        return ((self.regs[SONIC_URRA] << 16) | self.regs[SONIC_RRP]) & M32

    def _tsa(self) -> int:
        return ((self.regs[SONIC_TSA1] << 16) | self.regs[SONIC_TSA0]) & M32

    def _ttda(self) -> int:
        return ((self.regs[SONIC_UTDA] << 16) | (self.regs[SONIC_TTDA] & SONIC_DESC_ADDR)) & M32

    def _wt(self) -> int:
        return ((self.regs[SONIC_WT1] << 16) | self.regs[SONIC_WT0]) & M32

    # -- descriptor DMA (dp8393x_get / dp8393x_put) --
    def _get(self, addr: int, offset: int) -> int:
        order = "big" if self.big_endian else "little"
        if self.regs[SONIC_DCR] & SONIC_DCR_DW:
            raw = self.dma_read(addr + (offset << 2), 4)     # address_space_ldl_*
        else:
            raw = self.dma_read(addr + (offset << 1), 2)     # address_space_lduw_*
        return int.from_bytes(raw, order) & M16              # uint16_t val

    def _put(self, addr: int, offset: int, val: int) -> None:
        order = "big" if self.big_endian else "little"
        val &= M16
        if self.regs[SONIC_DCR] & SONIC_DCR_DW:
            self.dma_write(addr + (offset << 2), val.to_bytes(4, order))
        else:
            self.dma_write(addr + (offset << 1), val.to_bytes(2, order))

    def _update_irq(self) -> None:
        """dp8393x_update_irq."""
        level = 1 if (self.regs[SONIC_IMR] & self.regs[SONIC_ISR]) else 0
        if level != self.irq_level:
            self.irq_level = level
        self.irq.set(level)

    # -- commands --
    def _do_load_cam(self) -> None:
        """dp8393x_do_load_cam."""
        r = self.regs
        width = 2 if r[SONIC_DCR] & SONIC_DCR_DW else 1
        size = 2 * 4 * width
        while r[SONIC_CDC] & 0x1F:
            index = self._get(self._cdp(), 0) & 0xF
            self.cam[index][0] = self._get(self._cdp(), 1)
            self.cam[index][1] = self._get(self._cdp(), 2)
            self.cam[index][2] = self._get(self._cdp(), 3)
            r[SONIC_CDC] = (r[SONIC_CDC] - 1) & M16
            r[SONIC_CDP] = (r[SONIC_CDP] + size) & M16
        r[SONIC_CE] = self._get(self._cdp(), 0)
        r[SONIC_CR] &= ~SONIC_CR_LCAM & M16
        r[SONIC_ISR] |= SONIC_ISR_LCD
        self._update_irq()

    def _do_read_rra(self) -> None:
        """dp8393x_do_read_rra."""
        r = self.regs
        width = 2 if r[SONIC_DCR] & SONIC_DCR_DW else 1
        size = 2 * 4 * width
        r[SONIC_CRBA0] = self._get(self._rrp(), 0)
        r[SONIC_CRBA1] = self._get(self._rrp(), 1)
        r[SONIC_RBWC0] = self._get(self._rrp(), 2)
        r[SONIC_RBWC1] = self._get(self._rrp(), 3)
        r[SONIC_RRP] = (r[SONIC_RRP] + size) & M16
        if r[SONIC_RRP] == r[SONIC_REA]:
            r[SONIC_RRP] = r[SONIC_RSA]
        if r[SONIC_RRP] == r[SONIC_RWP]:
            r[SONIC_ISR] |= SONIC_ISR_RBE
            self._update_irq()
        self.last_rba_is_full = False

    def _do_software_reset(self) -> None:
        """dp8393x_do_software_reset."""
        self.watchdog.delete()
        self.regs[SONIC_CR] &= ~(SONIC_CR_LCAM | SONIC_CR_RRRA | SONIC_CR_TXP
                                 | SONIC_CR_HTX) & M16
        self.regs[SONIC_CR] |= SONIC_CR_RST | SONIC_CR_RXDIS

    def _set_next_tick(self) -> None:
        """dp8393x_set_next_tick: WT counts down at 5 MHz on QEMU_CLOCK_VIRTUAL."""
        if self.regs[SONIC_CR] & SONIC_CR_STP:
            self.watchdog.delete()
            return
        ticks = self._wt()
        self.wt_last_update = self.clock.now_ns()
        delay = NANOSECONDS_PER_SECOND * ticks // 5000000
        self.watchdog.mod_ns(self.wt_last_update + delay)

    def _update_wt_regs(self) -> None:
        """dp8393x_update_wt_regs.  NB: QEMU computes elapsed with the wrong
        sign (last_update - now <= 0), so reading WT0/WT1 *increases* the
        count; reproduced verbatim (C truncating division)."""
        if self.regs[SONIC_CR] & SONIC_CR_STP:
            self.watchdog.delete()
            return
        elapsed = self.wt_last_update - self.clock.now_ns()
        val = self._wt()
        val = (val - _cdiv(elapsed, 5000000)) & M32
        self.regs[SONIC_WT1] = (val >> 16) & M16
        self.regs[SONIC_WT0] = val & M16
        self._set_next_tick()

    def _do_start_timer(self) -> None:
        self.regs[SONIC_CR] &= ~SONIC_CR_STP & M16
        self._set_next_tick()

    def _do_stop_timer(self) -> None:
        self.regs[SONIC_CR] &= ~SONIC_CR_ST & M16
        self._update_wt_regs()

    def _can_receive(self) -> bool:
        """dp8393x_can_receive."""
        return bool(self.regs[SONIC_CR] & SONIC_CR_RXEN)

    def _do_receiver_enable(self) -> None:
        self.regs[SONIC_CR] &= ~SONIC_CR_RXDIS & M16
        # qemu_flush_queued_packets(): nothing is ever queued (no backend).

    def _do_receiver_disable(self) -> None:
        self.regs[SONIC_CR] &= ~SONIC_CR_RXEN & M16

    def _do_transmit_packets(self) -> None:
        """dp8393x_do_transmit_packets.

        NB: like QEMU, if CR.HTX is set the descriptor loop never terminates
        (the footer/EOL is only read when HTX is clear)."""
        r = self.regs
        while True:
            r[SONIC_TTDA] = r[SONIC_CTDA]
            tx_len = 0
            ttda = self._ttda()
            r[SONIC_TCR] = self._get(ttda, 1) & 0xF000
            r[SONIC_TPS] = self._get(ttda, 2)
            r[SONIC_TFC] = self._get(ttda, 3)
            r[SONIC_TSA0] = self._get(ttda, 4)
            r[SONIC_TSA1] = self._get(ttda, 5)
            r[SONIC_TFS] = self._get(ttda, 6)

            if r[SONIC_TCR] & SONIC_TCR_PINT:
                r[SONIC_ISR] |= SONIC_ISR_PINT
            else:
                r[SONIC_ISR] &= ~SONIC_ISR_PINT & M16

            i = 0
            while i < r[SONIC_TFC]:
                ln = r[SONIC_TFS]
                if tx_len + ln > SONIC_TX_BUFFER_SIZE:
                    ln = SONIC_TX_BUFFER_SIZE - tx_len
                if ln > 0:
                    data = self.dma_read(self._tsa(), ln)     # address_space_read
                    self.tx_buffer[tx_len:tx_len + ln] = data
                tx_len += ln
                i = (i + 1) & M16
                if i != r[SONIC_TFC]:
                    r[SONIC_TSA0] = self._get(ttda, 4 + 3 * i)
                    r[SONIC_TSA1] = self._get(ttda, 5 + 3 * i)
                    r[SONIC_TFS] = self._get(ttda, 6 + 3 * i)

            if r[SONIC_TCR] & SONIC_TCR_CRCI:
                tx_len -= 4     # remove existing FCS
                if tx_len < 0:
                    break
            # else: don't append FCS (look like slirp packets)

            pkt = bytes(self.tx_buffer[:tx_len])
            if r[SONIC_RCR] & (SONIC_RCR_LB1 | SONIC_RCR_LB0):
                # Loopback
                r[SONIC_TCR] |= SONIC_TCR_CRSL
                if self._can_receive():
                    self.loopback_packet = 1
                    self._qemu_receive_packet(pkt)
            else:
                # qemu_send_packet(): no backend -> frame is dropped.
                if self._log_tx:
                    self.tx_log.append(pkt)
                if self.on_tx is not None:
                    self.on_tx(pkt)
            r[SONIC_TCR] |= SONIC_TCR_PTX

            self._put(ttda, 0, r[SONIC_TCR] & 0x0FFF)

            if not (r[SONIC_CR] & SONIC_CR_HTX):
                r[SONIC_CTDA] = self._get(ttda, 4 + 3 * r[SONIC_TFC])
                if r[SONIC_CTDA] & SONIC_DESC_EOL:
                    break

        r[SONIC_CR] &= ~SONIC_CR_TXP & M16
        r[SONIC_ISR] |= SONIC_ISR_TXDN
        self._update_irq()

    def _do_command(self, command: int) -> None:
        """dp8393x_do_command."""
        r = self.regs
        command &= M16
        if (r[SONIC_CR] & SONIC_CR_RST) and not (command & SONIC_CR_RST):
            r[SONIC_CR] &= ~SONIC_CR_RST & M16
            return
        r[SONIC_CR] |= command & SONIC_CR_MASK
        if command & SONIC_CR_HTX:
            pass  # dp8393x_do_halt_transmission: nothing to do
        if command & SONIC_CR_TXP:
            self._do_transmit_packets()
        if command & SONIC_CR_RXDIS:
            self._do_receiver_disable()
        if command & SONIC_CR_RXEN:
            self._do_receiver_enable()
        if command & SONIC_CR_STP:
            self._do_stop_timer()
        if command & SONIC_CR_ST:
            self._do_start_timer()
        if command & SONIC_CR_RST:
            self._do_software_reset()
        if command & SONIC_CR_RRRA:
            self._do_read_rra()
            r[SONIC_CR] &= ~SONIC_CR_RRRA & M16
        if command & SONIC_CR_LCAM:
            self._do_load_cam()

    # -- MMIO (dp8393x_read / dp8393x_write) --
    def mem_read(self, addr: int, size: int) -> int:
        reg = addr >> self.it_shift
        r = self.regs
        if reg in (SONIC_WT0, SONIC_WT1):
            self._update_wt_regs()
            return r[reg]
        if reg in (SONIC_CAP2, SONIC_CAP1, SONIC_CAP0):
            if r[SONIC_CR] & SONIC_CR_RST:
                return self.cam[r[SONIC_CEP] & 0xF][SONIC_CAP0 - reg]
            return 0
        return r[reg]

    def mem_write(self, addr: int, val: int, size: int) -> None:
        reg = addr >> self.it_shift
        r = self.regs
        val &= M16      # regs are uint16_t (and do_command takes uint16_t)
        if reg == SONIC_CR:
            self._do_command(val)
        elif reg in _SONIC_WRITE_RO:
            pass
        elif reg == SONIC_DCR:
            if r[SONIC_CR] & SONIC_CR_RST:
                r[reg] = val & 0xBFFF
        elif reg == SONIC_DCR2:
            if r[SONIC_CR] & SONIC_CR_RST:
                r[reg] = val & 0xF017
        elif reg in _SONIC_WRITE_MASK:
            r[reg] = val & _SONIC_WRITE_MASK[reg]
        elif reg == SONIC_IMR:
            r[reg] = val & 0x7FFF
            self._update_irq()
        elif reg == SONIC_ISR:
            val &= r[reg]
            r[reg] &= ~val & M16
            if val & SONIC_ISR_RBE:
                self._do_read_rra()
            self._update_irq()
        elif reg in _SONIC_WRITE_PTR:
            r[reg] = val & (0xFFFC if r[SONIC_DCR] & SONIC_DCR_DW else 0xFFFE)
        elif reg in _SONIC_WRITE_INV:
            r[reg] = val ^ 0xFFFF
        else:
            r[reg] = val
        if reg in (SONIC_WT0, SONIC_WT1):
            self._set_next_tick()

    def _watchdog_cb(self, _opaque) -> None:
        """dp8393x_watchdog: general-purpose timer underflow."""
        if self.regs[SONIC_CR] & SONIC_CR_STP:
            return
        self.regs[SONIC_WT1] = 0xFFFF
        self.regs[SONIC_WT0] = 0xFFFF
        self._set_next_tick()
        self.regs[SONIC_ISR] |= SONIC_ISR_TC
        self._update_irq()

    # -- receive path (only reachable through loopback) --
    def _qemu_receive_packet(self, pkt: bytes) -> None:
        """net/net.c qemu_receive_packet -> queue -> dp8393x_receive.
        NICs pad short loopback frames to ETH_ZLEN (net_client_needs_padding)."""
        if not self._can_receive():          # qemu_can_receive_packet
            return
        if len(pkt) < ETH_ZLEN:
            pkt = pkt + bytes(ETH_ZLEN - len(pkt))
        self._receive(pkt)

    def _receive_filter(self, buf: bytes) -> int:
        """dp8393x_receive_filter."""
        r = self.regs
        if (r[SONIC_RCR] & SONIC_RCR_PRO) and (buf[0] & 1) == 0:
            return 0
        if (r[SONIC_RCR] & SONIC_RCR_AMC) and (buf[0] & 1) == 1:
            return SONIC_RCR_MC
        if (r[SONIC_RCR] & SONIC_RCR_BRD) and buf[:6] == b"\xff" * 6:
            return SONIC_RCR_BC
        for i in range(16):
            if r[SONIC_CE] & (1 << i):
                # memcmp(buf, s->cam[i], 6): cam entries are host-endian uint16
                cam = b"".join(w.to_bytes(2, "little") for w in self.cam[i])
                if buf[:6] == cam:
                    return 0
        return -1

    def _receive(self, buf: bytes) -> int:
        """dp8393x_receive."""
        r = self.regs
        pkt_size = len(buf)
        r[SONIC_RCR] &= ~(SONIC_RCR_PRX | SONIC_RCR_LBK | SONIC_RCR_FAER
                          | SONIC_RCR_CRCR | SONIC_RCR_LPKT | SONIC_RCR_BC
                          | SONIC_RCR_MC) & M16
        if self.last_rba_is_full:
            return pkt_size
        rx_len = pkt_size + 4
        if r[SONIC_DCR] & SONIC_DCR_DW:
            padded_len = ((rx_len - 1) | 3) + 1
        else:
            padded_len = ((rx_len - 1) | 1) + 1

        if padded_len > ((self._rbwc() * 2) & M32):
            r[SONIC_ISR] |= SONIC_ISR_RBAE
            self._update_irq()
            r[SONIC_RCR] |= SONIC_RCR_LPKT
        else:
            packet_type = self._receive_filter(buf)
            if packet_type < 0:
                return -1
            if r[SONIC_LLFA] & SONIC_DESC_EOL:
                r[SONIC_LLFA] = self._get(self._crda(), 5)
                if r[SONIC_LLFA] & SONIC_DESC_EOL:
                    return -1
                self._put(self._crda(), 6, 0x0000)
                r[SONIC_CRDA] = r[SONIC_LLFA]
                r[SONIC_ISR] |= SONIC_ISR_PKTRX

            r[SONIC_TRBA1] = r[SONIC_CRBA1]
            r[SONIC_TRBA0] = r[SONIC_CRBA0]
            checksum = zlib.crc32(buf) & M32

            address = self._crba()
            self.dma_write(address, buf)
            address += pkt_size
            self.dma_write(address, checksum.to_bytes(4, "little"))  # cpu_to_le32
            address += 4
            if rx_len < padded_len:
                size = padded_len - rx_len
                self.dma_write(address, b"\xff" * size)
                address += size

            r[SONIC_CRBA1] = (address >> 16) & M16
            r[SONIC_CRBA0] = address & M16
            available = (self._rbwc() - (padded_len >> 1)) & M32
            r[SONIC_RBWC1] = available >> 16
            r[SONIC_RBWC0] = available & M16

            if self._rbwc() < r[SONIC_EOBC]:
                r[SONIC_RCR] |= SONIC_RCR_LPKT
            r[SONIC_RCR] |= packet_type
            r[SONIC_RCR] |= SONIC_RCR_PRX
            if self.loopback_packet:
                r[SONIC_RCR] |= SONIC_RCR_LBK
                self.loopback_packet = 0

            crda = self._crda()
            self._put(crda, 0, r[SONIC_RCR])
            self._put(crda, 1, rx_len)
            self._put(crda, 2, r[SONIC_TRBA0])
            self._put(crda, 3, r[SONIC_TRBA1])
            self._put(crda, 4, r[SONIC_RSC])

            r[SONIC_LLFA] = self._get(self._crda(), 5)
            if r[SONIC_LLFA] & SONIC_DESC_EOL:
                r[SONIC_ISR] |= SONIC_ISR_RDE
            else:
                self._put(self._crda(), 6, 0x0000)
                r[SONIC_CRDA] = r[SONIC_LLFA]
                r[SONIC_ISR] |= SONIC_ISR_PKTRX

            self._update_irq()
            r[SONIC_RSC] = (r[SONIC_RSC] & 0xFF00) | ((r[SONIC_RSC] + 1) & 0x00FF)

        # done:
        if r[SONIC_RCR] & SONIC_RCR_LPKT:
            if r[SONIC_RRP] == r[SONIC_RWP]:
                self.last_rba_is_full = True
            else:
                self._do_read_rra()
        return pkt_size

    def reset(self) -> None:
        """dp8393x_reset (legacy reset).  cam[], last_rba_is_full,
        irq_level and wt_last_update are not touched, as in QEMU."""
        self.watchdog.delete()
        r = self.regs
        for i in range(SONIC_REG_COUNT):
            r[i] = 0
        r[SONIC_SR] = 0x0004
        r[SONIC_CR] = SONIC_CR_RST | SONIC_CR_STP | SONIC_CR_RXDIS
        r[SONIC_DCR] &= ~(SONIC_DCR_EXBUS | SONIC_DCR_LBR) & M16
        r[SONIC_RCR] &= ~(SONIC_RCR_LB0 | SONIC_RCR_LB1 | SONIC_RCR_BRD
                          | SONIC_RCR_RNT) & M16
        r[SONIC_TCR] |= SONIC_TCR_NCRS | SONIC_TCR_PTX
        r[SONIC_TCR] &= ~SONIC_TCR_BCM & M16
        r[SONIC_IMR] = 0
        r[SONIC_ISR] = 0
        r[SONIC_DCR2] = 0
        r[SONIC_EOBC] = 0x02F8
        r[SONIC_RSC] = 0
        r[SONIC_CE] = 0
        r[SONIC_RCR] |= SONIC_RCR_CRS
        self._update_irq()


# ===========================================================================
# SWIM -- hw/block/swim.c
# ===========================================================================

REG_SHIFT = 9
SWIM_MODE_STATUS_BIT = 6
SWIM_MODE_IWM = 0
SWIM_MODE_ISM = 1
SWIM_MAX_FD = 2

IWM_READALLONES = 0
IWM_WRITESETMODE = 6

SWIM_WRITE_DATA, SWIM_WRITE_MARK, SWIM_WRITE_CRC, SWIM_WRITE_PARAMETER = 0, 1, 2, 3
SWIM_WRITE_PHASE, SWIM_WRITE_SETUP, SWIM_WRITE_MODE0, SWIM_WRITE_MODE1 = 4, 5, 6, 7
SWIM_READ_DATA, SWIM_READ_MARK, SWIM_READ_ERROR, SWIM_READ_PARAMETER = 8, 9, 10, 11
SWIM_READ_PHASE, SWIM_READ_SETUP, SWIM_READ_STATUS, SWIM_READ_HANDSHAKE = 12, 13, 14, 15

SWIM_DRIVE_PRESENT = 0x077
SWIM_SENSE = 0x08


class SWIM:
    """SWIM floppy controller, no drives.  Constructor: SWIM(clock).

    `mmio` is the "swim" container (0x2000) holding exactly one of the
    "iwm" / "ism" 0x2000 I/O regions; the IWM->ISM magic sequence and the
    MODE0 write swap them like memory_region_del/add_subregion.
    """

    def __init__(self, clock: Clock):
        self.clock = clock
        # SWIMCtrl, zero-initialised
        self.mode = 0
        self.iwm_switch = 0
        self.iwm_latches = 0
        self.iwmregs = bytearray(8)
        self.ismregs = bytearray(16)
        self.swim_phase = 0
        self.swim_mode = 0
        self.swim_status = 0
        self.pram = bytearray(16)
        self.pram_idx = 0
        # sysbus_swim_init: container + two io regions (ops: BIG_ENDIAN,
        # no valid/impl constraints)
        self.mmio = Container("swim", 0x2000)
        self.iwm = IORegion("iwm", 0x2000, self.iwmctrl_read, self.iwmctrl_write)
        self.ism = IORegion("ism", 0x2000, self.ismctrl_read, self.ismctrl_write)
        # sysbus_swim_realize: default register set is IWM
        _container_set_only(self.mmio, 0, self.iwm)
        self.reset()

    def _iwm_latch(self, addr: int) -> int:
        """Shared prologue of iwmctrl_read/write: A3-A1 select a latch,
        A0 gives its value; returns the selected IWM register."""
        addr >>= REG_SHIFT
        latch = (addr >> 1) & 7
        if addr & 1:
            self.iwm_latches |= 1 << latch
        else:
            self.iwm_latches &= ~(1 << latch) & M8
        return ((self.iwm_latches & 0xC0) >> 5) | ((self.iwm_latches & 0x10) >> 4)

    def iwmctrl_write(self, addr: int, value: int, size: int) -> None:
        reg = self._iwm_latch(addr)
        self.iwmregs[reg] = value & M8
        if reg == IWM_WRITESETMODE:
            # detect sequence 1,0,1,1 of bit 6 to switch from IWM to SWIM mode
            ism_bit = value & (1 << SWIM_MODE_STATUS_BIT)
            sw = self.iwm_switch
            if sw == 0:
                if ism_bit:
                    self.iwm_switch += 1
            elif sw == 1:
                if not ism_bit:
                    self.iwm_switch += 1
            elif sw == 2:
                if ism_bit:
                    self.iwm_switch += 1
            elif sw == 3:
                if ism_bit:
                    self.iwm_switch += 1
                    self.mode = SWIM_MODE_ISM
                    self.swim_mode |= 1 << SWIM_MODE_STATUS_BIT
                    self.iwm_switch = 0
                    _container_set_only(self.mmio, 0, self.ism)

    def iwmctrl_read(self, addr: int, size: int) -> int:
        reg = self._iwm_latch(addr)
        return 0xFF if reg == IWM_READALLONES else 0

    def ismctrl_write(self, reg: int, value: int, size: int) -> None:
        reg >>= REG_SHIFT
        if reg == SWIM_WRITE_PHASE:
            self.swim_phase = value & M8
        elif reg == SWIM_WRITE_MODE0:
            self.swim_mode &= ~value & M8
            self.pram_idx = 0
            if not (self.swim_mode & (1 << SWIM_MODE_STATUS_BIT)):
                self.mode = SWIM_MODE_IWM
                self.iwm_latches = 0
                _container_set_only(self.mmio, 0, self.iwm)
        elif reg == SWIM_WRITE_MODE1:
            self.swim_mode = (self.swim_mode | value) & M8
        elif reg == SWIM_WRITE_PARAMETER:
            self.pram[self.pram_idx] = value & M8
            self.pram_idx = (self.pram_idx + 1) & 0xF
        # DATA / MARK / CRC / SETUP (and regs 8..15): ignored

    def ismctrl_read(self, reg: int, size: int) -> int:
        reg >>= REG_SHIFT
        value = 0
        if reg == SWIM_READ_PHASE:
            value = self.swim_phase
        elif reg == SWIM_READ_HANDSHAKE:
            if self.swim_phase == SWIM_DRIVE_PRESENT:
                value = SWIM_SENSE      # always answer "no drive present"
        elif reg == SWIM_READ_PARAMETER:
            value = self.pram[self.pram_idx]
            self.pram_idx = (self.pram_idx + 1) & 0xF
        elif reg == SWIM_READ_STATUS:
            value = self.swim_status & ~(1 << SWIM_MODE_STATUS_BIT)
            # NB: QEMU compares the whole mode byte with SWIM_MODE_ISM (1).
            if self.swim_mode == SWIM_MODE_ISM:
                value |= 1 << SWIM_MODE_STATUS_BIT
        return value

    def reset(self) -> None:
        """sysbus_swim_reset.  NB: does not remap the IWM region, nor clear
        iwm_latches / pram / pram_idx / swim_status (as in QEMU)."""
        self.mode = 0
        self.iwm_switch = 0
        for i in range(8):
            self.iwmregs[i] = 0
        self.swim_phase = 0
        self.swim_mode = 0
        for i in range(16):
            self.ismregs[i] = 0
        # fd_recalibrate(): empty


# ===========================================================================
# ASC / EASC -- hw/audio/asc.c  (+ audio/*.c "none" backend timing model)
# ===========================================================================

ASC_FREQ = 22257
ASC_TYPE_ASC = 0
ASC_TYPE_EASC = 1

ASC_SIZE = 0x2000
ASC_FIFO_OFFSET = 0x0
ASC_FIFO_SIZE = 0x400
ASC_REG_OFFSET = 0x800
ASC_REG_SIZE = 0x60
ASC_EXTREG_OFFSET = 0xF00
ASC_EXTREG_SIZE = 0x20

ASC_VERSION = 0x00
ASC_MODE = 0x01
ASC_CONTROL = 0x02
ASC_FIFOMODE = 0x03
ASC_FIFOIRQ = 0x04
ASC_WAVECTRL = 0x05
ASC_VOLUME = 0x06
ASC_CLOCK = 0x07
ASC_PLAYRECA = 0x0A
ASC_TEST = 0x0F
ASC_WAVETABLE = 0x10

ASC_FIFO_STATUS_HALF_FULL = 1
ASC_FIFO_STATUS_FULL_EMPTY = 2

ASC_EXTREGS_FIFOCTRL = 0x8
ASC_EXTREGS_INTCTRL = 0x9
ASC_EXTREGS_CDXA_DECOMP_FILT = 0x10

ASC_FIFO_CYCLE_TIME = (NANOSECONDS_PER_SECOND // ASC_FREQ) * 0x400   # 46007296 ns

# asc_read version register per type
_ASC_VERSION_VALUE = {ASC_TYPE_ASC: 0x00, ASC_TYPE_EASC: 0xB0}


class _NoAudioOut:
    """Deterministic model of QEMU's audio pipeline for one output voice on
    `-audiodev none` (mixing-engine on, fixed-settings on: the defaults).

    Ported pieces (audio/audio-mixeng-be.c unless noted):
      * HW voice: 44100 Hz, 2 ch, S16 (audio_validate_per_direction_opts
        defaults) -> 4 bytes/frame; no_init_out: hw->samples = 1024, so
        mix_buf is 1024 frames and buf_emul (audio_generic_*) 4096 bytes.
      * SW voice (the ASC): 22257 Hz, 2 ch, U8 -> 2 bytes/frame;
        resample_buf.size = muldiv64(1024, 22257, 44100) + 1 = 517 frames
        (audio_pcm_sw_alloc_resources_out); get_buffer_size_out = 1034 bytes.
      * st_rate_start/st_rate_frames_in/st_rate_flow_mix (audio/mixeng.c,
        rate_template.h): only the ipos/opos bookkeeping is kept -- sample
        values never influence frame counts.
      * audio_timer / audio_reset_timer: QEMU_CLOCK_VIRTUAL, period 10 ms
        (timer-period default 10000 us), timer_mod_anticipate_ns.
      * audio_run_out, audio_pcm_sw_write, audio_pcm_sw_resample_out,
        audio_pcm_hw_run_out, audio_generic_{get,put,run}_buffer_out,
        audio_generic_buffer_get_free.
      * noaudio.c no_write/no_enable_out + audio_rate_* (RateCtl): the none
        backend consumes 176400 bytes/s of virtual time.
    Not modelled (no effect on callback timing): volume/mute, capture
    voices, input voices, conversion/clipping of sample data, runstate
    changes (VM assumed running), replay.
    """

    HW_FREQ = 44100
    HW_BPF = 4                       # S16 stereo
    HW_BYTES_PER_SECOND = HW_FREQ * HW_BPF
    HW_SAMPLES = 1024                # no_init_out
    SIZE_EMUL = HW_SAMPLES * HW_BPF  # audio_generic_initialize_buffer_out
    SW_BPF = 2                       # U8 stereo
    PERIOD_NS = 10000 * SCALE_US     # dev->timer_period default 10000 us

    def __init__(self, clock: Clock, sw_freq: int, callback):
        self.clock = clock
        self.callback = callback     # sw->callback.fn(opaque, free_bytes)
        # HWVoiceOut
        self.enabled = False
        self.pending_disable = False
        self.mix_pos = 0             # hw->mix_buf.pos
        self.buf_emul_allocated = False
        self.pos_emul = 0
        self.pending_emul = 0
        # NoVoiceOut.rate (RateCtl)
        self.rate_start_ticks = 0
        self.rate_bytes_sent = 0
        self.rate_peeked_frames = 0
        # SWVoiceOut
        self.active = False
        self.empty = True
        self.total_hw_samples_mixed = 0
        self.resample_size = _muldiv64(self.HW_SAMPLES, sw_freq, self.HW_FREQ) + 1
        self.resample_pos = 0
        # struct rate (st_rate_start(sw freq, hw freq))
        self.opos = 0
        self.opos_inc = (sw_freq << 32) // self.HW_FREQ
        self.ipos = 0
        # AudioMixengBackend.ts
        self.timer = clock.new_timer(self._audio_timer, None, name="audio.timer")

    # -- audio/mixeng.c rate converter (counts only) --
    def _rate_frames_in(self, frames_out: int) -> int:
        """st_rate_frames_in."""
        frames_out &= M32
        if self.opos_inc == 1 << 32:
            return frames_out
        if frames_out:
            opos_start = self.opos
            ipos_start = self.ipos
        else:
            offset = (self.opos_inc + (1 << 32) - 1) & ~((1 << 32) - 1)
            opos_start = (self.opos + offset) & M64
            ipos_start = (self.ipos + (offset >> 32)) & M32
        opos_end = (opos_start - self.opos_inc + self.opos_inc * frames_out) & M64
        ipos_end = ((opos_end >> 32) + 1) & M32
        end1 = (ipos_end + 1) & M32
        return (end1 - ipos_start) & M32 if end1 > ipos_start else 0

    def _rate_flow_mix(self, isamp: int, osamp: int) -> tuple[int, int]:
        """rate_template.h st_rate_flow_mix: returns (*isamp, *osamp)."""
        if self.opos_inc == 1 << 32:
            n = min(isamp, osamp)
            return n, n
        if isamp <= 0:
            return 0, 0
        i = o = 0
        while True:
            # read as many input samples so that ipos > opos
            finished = False
            while self.ipos <= (self.opos >> 32):
                i += 1
                self.ipos = (self.ipos + 1) & M32
                if i >= isamp:
                    finished = True
                    break
            if finished:
                break
            if o >= osamp:
                break
            if self.ipos >= 0x10001:
                self.ipos = 1
                self.opos &= 0xFFFFFFFF
            o += 1
            self.opos = (self.opos + self.opos_inc) & M64
        return i, o

    # -- noaudio.c / RateCtl --
    def _rate_start(self) -> None:
        self.rate_start_ticks = self.clock.now_ns()
        self.rate_bytes_sent = 0
        self.rate_peeked_frames = 0

    def _rate_get_bytes(self, bytes_avail: int) -> int:
        """audio_rate_get_bytes (peek + add)."""
        ticks = self.clock.now_ns() - self.rate_start_ticks
        nbytes = _muldiv64(ticks, self.HW_BYTES_PER_SECOND, NANOSECONDS_PER_SECOND)
        frames = _cdiv(nbytes - self.rate_bytes_sent, self.HW_BPF)
        self.rate_peeked_frames = frames
        avail = 0 if frames < 0 else frames * self.HW_BPF
        used = min(avail, bytes_avail)
        if self.rate_peeked_frames < 0 or self.rate_peeked_frames > 65536:
            self._rate_start()
        self.rate_bytes_sent += used
        return used

    # -- HW buffer (audio_generic_* for the none backend) --
    def _hw_get_free(self) -> int:
        """audio_pcm_hw_get_free (frames)."""
        if self.buf_emul_allocated:
            free_b = self.SIZE_EMUL - self.pending_emul
        else:
            free_b = self.HW_SAMPLES * self.HW_BPF
        return free_b // self.HW_BPF

    def _run_buffer_out(self) -> None:
        """audio_generic_run_buffer_out -> no_write."""
        while self.pending_emul:
            if self.pos_emul >= self.pending_emul:          # audio_ring_posb
                start = self.pos_emul - self.pending_emul
            else:
                start = self.SIZE_EMUL - self.pending_emul + self.pos_emul
            write_len = min(self.pending_emul, self.SIZE_EMUL - start)
            written = self._rate_get_bytes(write_len)
            self.pending_emul -= written
            if written < write_len:
                break

    def _hw_run_out(self, live: int) -> int:
        """audio_pcm_hw_run_out."""
        clipped = 0
        while live:
            self.buf_emul_allocated = True               # get_buffer_out allocates
            size = min(self.SIZE_EMUL - self.pending_emul, self.SIZE_EMUL - self.pos_emul)
            if size == 0:
                break
            decr = min(size // self.HW_BPF, live)
            # put_buffer_out
            nbytes = decr * self.HW_BPF
            self.pending_emul += nbytes
            self.pos_emul = (self.pos_emul + nbytes) % self.SIZE_EMUL
            proc = decr
            live -= proc
            clipped += proc
            self.mix_pos = (self.mix_pos + proc) % self.HW_SAMPLES
            if proc == 0 or proc < decr:
                break
        self._run_buffer_out()
        return clipped

    # -- SW voice write (audio_pcm_sw_write / audio_pcm_sw_resample_out) --
    def write(self, buf_len: int) -> int:
        """audio_be_write(sw, buf, buf_len) -> bytes accepted."""
        if not self.enabled:
            return 0          # "audio: Writing to disabled voice"
        live = self.total_hw_samples_mixed
        if live == self.HW_SAMPLES:
            return 0
        dead = self.HW_SAMPLES - live
        hw_free = self._hw_get_free()
        hw_free = hw_free - live if hw_free > live else 0
        frames_out_max = min(dead, hw_free)
        sw_max = self._rate_frames_in(frames_out_max)
        fe_max = min(buf_len // self.SW_BPF + self.resample_pos, self.resample_size)
        frames_in_max = min(sw_max, fe_max)
        if not frames_in_max:
            return 0

        # audio_pcm_sw_resample_out
        wpos = (self.mix_pos + live) % self.HW_SAMPLES
        fin, fout = self._rate_flow_mix(frames_in_max,
                                        min(frames_out_max, self.HW_SAMPLES - wpos))
        wpos += fout
        total_in, total_out = fin, fout
        if frames_in_max - fin > 0 and wpos == self.HW_SAMPLES:
            fin2, fout2 = self._rate_flow_mix(frames_in_max - fin, frames_out_max - fout)
            total_in += fin2
            total_out += fout2

        self.total_hw_samples_mixed += total_out
        self.empty = self.total_hw_samples_mixed == 0

        if frames_in_max - total_in == 1:
            total_in += 1 - self.resample_pos
            self.resample_pos = 1
        elif total_in >= self.resample_pos:
            total_in -= self.resample_pos
            self.resample_pos = 0
        return total_in * self.SW_BPF

    def buffer_size_out(self) -> int:
        """audio_mixeng_backend_get_buffer_size_out (bytes)."""
        return self.resample_size * self.SW_BPF

    # -- activation / timer --
    def _reset_timer(self) -> None:
        """audio_reset_timer (+ timer_mod_anticipate_ns)."""
        if self.enabled:
            expire = self.clock.now_ns() + self.PERIOD_NS
            if not self.timer.pending() or self.timer.expire_ns > expire:
                self.timer.mod_ns(expire)
        else:
            self.timer.delete()

    def set_active(self, on: bool) -> None:
        """audio_mixeng_backend_set_active_out."""
        on = bool(on)
        if self.active == on:
            return
        if on:
            self.pending_disable = False
            if not self.enabled:
                self.enabled = True
                self._rate_start()        # no_enable_out(hw, true)
                self._reset_timer()
        else:
            if self.enabled:
                nb_active = 1 if self.active else 0
                self.pending_disable = nb_active == 1
        self.active = on

    def _audio_timer(self, _opaque) -> None:
        """audio_timer -> audio_run (output part) -> audio_reset_timer."""
        self._run_out()
        self._reset_timer()

    def _run_out(self) -> None:
        """audio_run_out (mixing engine path, single HW + single SW voice)."""
        if not self.enabled:
            return
        hw_free = self._hw_get_free()
        if self.active:
            sw_free = self.HW_SAMPLES - self.total_hw_samples_mixed
            if hw_free > self.total_hw_samples_mixed:
                free = self._rate_frames_in(min(sw_free, hw_free - self.total_hw_samples_mixed))
            else:
                free = 0
            if free > self.resample_pos:
                free = min(free, self.resample_size) - self.resample_pos
                self.callback(free * self.SW_BPF)

        nb_live = 1 if (self.active or not self.empty) else 0
        live = self.total_hw_samples_mixed if nb_live else 0

        if self.pending_disable and not nb_live:
            self.enabled = False
            self.pending_disable = False
            return                         # no_enable_out(hw, false): no-op
        if not live:
            self._run_buffer_out()
            return
        played = self._hw_run_out(live)
        # audio_capture_mix_and_clear: no captures
        if not (not self.active and self.empty):
            if played > self.total_hw_samples_mixed:
                played = self.total_hw_samples_mixed
            self.total_hw_samples_mixed -= played
            if not self.total_hw_samples_mixed:
                self.empty = True


class ASCFIFO:
    """ASCFIFOState."""

    def __init__(self, index: int):
        self.index = index
        self.fifo = bytearray(ASC_FIFO_SIZE)
        self.int_status = 0
        self.cnt = 0
        self.wptr = 0
        self.rptr = 0
        self.extregs = bytearray(ASC_EXTREG_SIZE)
        self.xa_cnt = 0
        self.xa_val = 0
        self.xa_flags = 0
        self.xa_last = [0, 0]

    def extreg_oob(self, idx: int) -> int:
        """Byte `idx` of extregs[] *including* C out-of-bounds reads.

        generate_fifo() reads extregs[0x10 + (filter << 1) + 1] with filter up
        to 15, i.e. up to index 0x2f -- past the 0x20-byte array into the
        following ASCFIFOState fields.  Modelled for a little-endian LP64
        host: int xa_cnt @0x20, u8 xa_val @0x24, u8 xa_flags @0x25,
        int16 xa_last[2] @0x26, then zero padding."""
        if idx < ASC_EXTREG_SIZE:
            return self.extregs[idx]
        tail = ((self.xa_cnt & M32).to_bytes(4, "little")
                + bytes([self.xa_val & M8, self.xa_flags & M8])
                + (self.xa_last[0] & M16).to_bytes(2, "little")
                + (self.xa_last[1] & M16).to_bytes(2, "little")
                + bytes(6))
        return tail[idx - ASC_EXTREG_SIZE]


class ASC:
    """Apple Sound Chip / Enhanced ASC.  Constructor: ASC(clock, irq, easc=True).

    `mmio` is the 0x2000 "asc" container: fifoA @0x000, fifoB @0x400 (0x400
    each), regs @0x800 (0x60), and for EASC extregsA @0xf00 / extregsB
    @0xf20 (0x20 each).  Everything else is a container hole: unassigned
    -> BusError (QEMU MEMTX_DECODE_ERROR -> m68k access fault).

    Audio output is driven by `_NoAudioOut` (see its docstring), which
    calls `asc_out_cb(free_b)` from a 10 ms QEMU_CLOCK_VIRTUAL timer while
    the voice is active (MODE != 0).  Generated samples are discarded; the
    last `output_ring` bytes of mixbuf output are kept in `self.output`.
    """

    def __init__(self, clock: Clock, irq: IRQ, easc: bool = True, *, output_ring: int = 8192):
        self.clock = clock
        self.irq = irq
        self.type = ASC_TYPE_EASC if easc else ASC_TYPE_ASC
        self.fifos = [ASCFIFO(0), ASCFIFO(1)]
        self.regs = bytearray(ASC_REG_SIZE)
        self.fifo_empty_ns = 0
        self.output = collections.deque(maxlen=output_ring)
        self.out_cb_calls = 0          # statistics for tests / debugging

        # asc_init: container + fifo/regs sub-regions
        self.mmio = Container("asc", ASC_SIZE)
        for fs in self.fifos:
            # asc_fifo_ops: impl 1..1, BIG_ENDIAN
            fs.mem_fifo = IORegion(f"asc.fifo{'AB'[fs.index]}", ASC_FIFO_SIZE,
                                   self._fifo_reader(fs), self._fifo_writer(fs),
                                   impl_min=1, impl_max=1)
            # asc_extregs_ops: impl 1..1
            fs.mem_extregs = IORegion(f"asc.extregs{'AB'[fs.index]}", ASC_EXTREG_SIZE,
                                      self._ext_reader(fs), self._ext_writer(fs),
                                      impl_min=1, impl_max=1)
        self.mmio.add(ASC_FIFO_OFFSET, self.fifos[0].mem_fifo)
        self.mmio.add(ASC_FIFO_OFFSET + ASC_FIFO_SIZE, self.fifos[1].mem_fifo)
        # asc_regs_ops: impl 1..1
        self.mem_regs = IORegion("asc.regs", ASC_REG_SIZE, self.asc_read, self.asc_write,
                                 impl_min=1, impl_max=1)
        self.mmio.add(ASC_REG_OFFSET, self.mem_regs)

        # asc_realize: open the voice, size buffers, map EASC extregs
        self.voice = _NoAudioOut(clock, ASC_FREQ, self.asc_out_cb)
        self.shift = 1
        self.samples = self.voice.buffer_size_out() >> self.shift     # 517
        if self.type == ASC_TYPE_EASC:
            self.mmio.add(ASC_EXTREG_OFFSET, self.fifos[0].mem_extregs)
            self.mmio.add(ASC_EXTREG_OFFSET + ASC_EXTREG_SIZE, self.fifos[1].mem_extregs)
        self.reset()

    # -- IRQ --
    def _raise_irq(self) -> None:
        self.irq.set(1)

    def _lower_irq(self) -> None:
        self.irq.set(0)

    # -- FIFO engine --
    def _fifo_get(self, fs: ASCFIFO) -> int:
        """asc_fifo_get."""
        fifo_half_irq_enabled = fs.extregs[ASC_EXTREGS_INTCTRL] & 1
        assert fs.cnt
        val = fs.fifo[fs.rptr]
        fs.rptr = (fs.rptr + 1) & 0x3FF
        fs.cnt -= 1
        if fs.cnt <= 0x1FF:
            fs.int_status |= ASC_FIFO_STATUS_HALF_FULL
        else:
            fs.int_status &= ~ASC_FIFO_STATUS_HALF_FULL & M8
        if fs.cnt == 0x1FF and fifo_half_irq_enabled:
            self._raise_irq()
        if fs.cnt == 0:
            fs.int_status |= ASC_FIFO_STATUS_FULL_EMPTY
            self._raise_irq()
        return val

    def _generate_fifo(self, maxsamples: int) -> bytes:
        """generate_fifo: returns the generated interleaved U8 stereo frames."""
        now = self.clock.now_ns()
        buf = bytearray()
        wcount = 0
        while wcount < maxsamples:
            hasdata = False
            frame = [0x80, 0x80]
            for i in range(2):
                fs = self.fifos[i]
                mode = fs.extregs[ASC_EXTREGS_FIFOCTRL] & 0x83
                if mode == 0x82:
                    val = self._cdxa_sample(fs)
                    if val is None:
                        val = 0x80
                    else:
                        hasdata = True
                else:
                    # default / 0x80: raw mode
                    if fs.cnt:
                        val = self._fifo_get(fs)
                        hasdata = True
                    else:
                        val = 0x80
                frame[i] = val
            if not hasdata:
                break
            buf += bytes(frame)
            wcount += 1

        # MacOS leaves the FIFO engine running and expects one FIFO-empty
        # interrupt per FIFO cycle even when no data is written.
        if self.fifos[0].cnt == 0 and self.fifos[1].cnt == 0:
            if not self.fifo_empty_ns:
                self.fifo_empty_ns = now
            elif now > self.fifo_empty_ns + ASC_FIFO_CYCLE_TIME:
                for fs in self.fifos:
                    fs.int_status |= ASC_FIFO_STATUS_HALF_FULL | ASC_FIFO_STATUS_FULL_EMPTY
                self.fifo_empty_ns = now
                self._raise_irq()
        else:
            self.fifo_empty_ns = 0
        return bytes(buf)

    def _cdxa_sample(self, fs: ASCFIFO):
        """generate_fifo case 0x82 (CD-XA BRR); returns val or None when the
        C code does `val = 0x80; break` without data."""
        if not fs.cnt:
            return None
        if fs.xa_cnt == -1:
            fs.xa_flags = self._fifo_get(fs)
            fs.xa_cnt = 0
        shift = fs.xa_flags & 0xF
        filt = fs.xa_flags >> 4
        f0 = _s8(fs.extreg_oob(ASC_EXTREGS_CDXA_DECOMP_FILT + (filt << 1) + 1))
        f1 = _s8(fs.extreg_oob(ASC_EXTREGS_CDXA_DECOMP_FILT + (filt << 1)))
        if (fs.xa_cnt & 1) == 0:
            if not fs.cnt:
                return None
            fs.xa_val = self._fifo_get(fs)
            d = _s16((fs.xa_val & 0xF) << 12)
        else:
            d = _s16((fs.xa_val & 0xF0) << 8)
        t = (d >> shift) + (((fs.xa_last[0] * f0) + (fs.xa_last[1] * f1) + 32) >> 6)
        t = _s32(t)
        if t < -32768:
            t = -32768
        elif t > 32767:
            t = 32767
        val = ((_cdiv(t, 256) & M8) ^ 0x80) & M8
        fs.xa_cnt += 1
        fs.xa_last[1] = fs.xa_last[0]
        fs.xa_last[0] = _s16(t)
        if fs.xa_cnt == 28:
            fs.xa_cnt = -1
        return val

    def _generate_wavetable(self, maxsamples: int) -> bytes:
        """generate_wavetable."""
        buf = bytearray()
        regs = self.regs
        for _ in range(maxsamples):
            left = right = 0
            for channel in range(4):
                fs = self.fifos[channel >> 1]
                chanreg = ASC_WAVETABLE + (channel << 3)
                phase = int.from_bytes(regs[chanreg:chanreg + 4], "big")
                incr = int.from_bytes(regs[chanreg + 4:chanreg + 8], "big")
                phase = (phase + incr) & M32
                offset = (phase >> 15) & 0x1FF
                sample = fs.fifo[0x200 * (channel >> 1) + offset]
                regs[chanreg:chanreg + 4] = phase.to_bytes(4, "big")
                left += sample
                right += sample
            buf.append((left >> 2) & M8)
            buf.append((right >> 2) & M8)
        return bytes(buf)

    def asc_out_cb(self, free_b: int) -> None:
        """asc_out_cb: called by the audio timer with the free byte count."""
        if free_b == 0:
            return
        self.out_cb_calls += 1
        samples = min(self.samples, free_b >> self.shift)
        mode = self.regs[ASC_MODE] & 3
        if mode == 1:
            out = self._generate_fifo(samples)
        elif mode == 2:
            out = self._generate_wavetable(samples)
        else:
            out = b""
        generated = len(out) >> self.shift

        if not generated:
            # Workaround for the Windows dsound underflow bug: the comparison
            # uses `int silent_samples = muldiv64(...)` (truncated to 32 bits).
            now = self.clock.now_ns()
            silent_samples = _s32(_muldiv64(now - self.fifo_empty_ns,
                                            NANOSECONDS_PER_SECOND, ASC_FREQ))
            if silent_samples > ASC_FIFO_CYCLE_TIME // 2:
                self.voice.write(samples << self.shift)     # silentbuf
            return
        self.output.extend(out)
        self.voice.write(generated << self.shift)

    # -- MMIO: FIFO --
    def _fifo_reader(self, fs: ASCFIFO):
        def asc_fifo_read(addr: int, size: int) -> int:
            return fs.fifo[addr]
        return asc_fifo_read

    def _fifo_writer(self, fs: ASCFIFO):
        def asc_fifo_write(addr: int, value: int, size: int) -> None:
            fifo_half_irq_enabled = fs.extregs[ASC_EXTREGS_INTCTRL] & 1
            if self.regs[ASC_MODE] == 1:
                fs.fifo[fs.wptr] = value & M8
                fs.wptr = (fs.wptr + 1) & 0x3FF
                fs.cnt += 1
                if fs.cnt <= 0x1FF:
                    fs.int_status |= ASC_FIFO_STATUS_HALF_FULL
                else:
                    fs.int_status &= ~ASC_FIFO_STATUS_HALF_FULL & M8
                if fs.cnt == 0x200 and fifo_half_irq_enabled:
                    self._raise_irq()
                if fs.cnt == 0x3FF:
                    fs.int_status |= ASC_FIFO_STATUS_FULL_EMPTY
                    self._raise_irq()
            else:
                fs.fifo[addr] = value & M8
        return asc_fifo_write

    # -- MMIO: registers --
    def asc_read(self, addr: int, size: int) -> int:
        if addr == ASC_VERSION:
            return _ASC_VERSION_VALUE.get(self.type, 0)
        if addr == ASC_FIFOIRQ:
            prev = (self.fifos[0].int_status & 0x3) | ((self.fifos[1].int_status & 0x3) << 2)
            self.fifos[0].int_status = 0
            self.fifos[1].int_status = 0
            self._lower_irq()
            return prev
        return self.regs[addr]

    def asc_write(self, addr: int, value: int, size: int) -> None:
        value &= M8
        if addr == ASC_MODE:
            value &= 3
            if value != self.regs[ASC_MODE]:
                self._fifo_reset(self.fifos[0])
                self._fifo_reset(self.fifos[1])
                self._lower_irq()
                self.voice.set_active(value != 0)
        elif addr == ASC_FIFOMODE:
            if value & 0x80:
                self._fifo_reset(self.fifos[0])
                self._fifo_reset(self.fifos[1])
                self._lower_irq()
        elif addr == ASC_WAVECTRL:
            pass
        elif addr == ASC_VOLUME:
            pass   # audio_be_set_volume_out_lr(): host volume only
        self.regs[addr] = value

    # -- MMIO: EASC extended registers --
    @staticmethod
    def _ext_reader(fs: ASCFIFO):
        def asc_ext_read(addr: int, size: int) -> int:
            return fs.extregs[addr]
        return asc_ext_read

    @staticmethod
    def _ext_writer(fs: ASCFIFO):
        def asc_ext_write(addr: int, value: int, size: int) -> None:
            fs.extregs[addr] = value & M8
        return asc_ext_write

    # -- reset --
    @staticmethod
    def _fifo_reset(fs: ASCFIFO) -> None:
        """asc_fifo_reset."""
        fs.wptr = 0
        fs.rptr = 0
        fs.cnt = 0
        fs.xa_cnt = -1
        fs.int_status = 0

    def reset(self) -> None:
        """asc_reset_hold.  NB: fifo data, extregs (except INTCTRL on plain
        ASC) and xa_val/xa_flags/xa_last survive reset, as in QEMU."""
        self.voice.set_active(False)
        for i in range(ASC_REG_SIZE):
            self.regs[i] = 0
        self._fifo_reset(self.fifos[0])
        self._fifo_reset(self.fifos[1])
        self.fifo_empty_ns = 0
        if self.type == ASC_TYPE_ASC:
            self.fifos[0].extregs[ASC_EXTREGS_INTCTRL] = 1
            self.fifos[1].extregs[ASC_EXTREGS_INTCTRL] = 1
