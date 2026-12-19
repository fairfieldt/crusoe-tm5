"""Fast unit tests for quadra_periph (ESCC, DP8393X, SWIM, ASC)."""

import pytest

from quadra_core import IRQ, BusError, Clock, mmio_read, mmio_write
from quadra_periph import (
    ASC,
    ASC_FIFO_CYCLE_TIME,
    DP8393X,
    ESCC,
    SWIM,
    _NoAudioOut,
    q800_sonic_prom,
)


class Line:
    """IRQ sink recording every qemu_set_irq call."""

    def __init__(self):
        self.level = 0
        self.calls = []
        self.irq = IRQ(self._h)

    def _h(self, _n, level):
        self.level = level
        self.calls.append(level)


def advance(clock: Clock, ns: int) -> None:
    """Advance QEMU_CLOCK_VIRTUAL by ns, firing timers exactly at their
    deadlines (what -icount does)."""
    target = clock.now_ns() + ns
    while True:
        d = clock.deadline()
        if d > target:
            break
        clock.icount = max(clock.icount, d)
        clock.run_timers()
    clock.icount = target
    clock.run_timers()


def rd(region, off, size=1):
    return mmio_read(region, off, size, 0x50000000 + off)


def wr(region, off, val, size=1):
    mmio_write(region, off, val, size, 0x50000000 + off)


# ---------------------------------------------------------------------------
# ESCC
# ---------------------------------------------------------------------------
# q800: it_shift=1, bit_swap -> addr bit1 = channel (0=B, 1=A), bit2 = data
B_CTRL, A_CTRL, B_DATA, A_DATA = 0, 2, 4, 6


def make_escc():
    clock = Clock(ns_per_insn=1)
    a, b = Line(), Line()
    return ESCC(clock, a.irq, b.irq), a, b


def escc_rr(e, ctrl, n):
    if n:
        wr(e.mmio, ctrl, n)
    return rd(e.mmio, ctrl)


def test_escc_region_and_reset_values():
    e, _, _ = make_escc()
    assert e.mmio.size == 8
    assert e.alias is e.mmio and e.alias_size == 8
    for ctrl in (A_CTRL, B_CTRL):
        assert escc_rr(e, ctrl, 0) == 0x04          # RR0: TXEMPTY only
        assert escc_rr(e, ctrl, 1) == 0x00          # RR1 zeroed by escc_reset
    with pytest.raises(BusError):                    # valid.max_access_size = 1
        rd(e.mmio, 0, 2)


def test_escc_pointer_protocol_and_hard_reset():
    e, _, _ = make_escc()
    wr(e.mmio, A_CTRL, 12)       # point at WR12
    wr(e.mmio, A_CTRL, 0x5A)     # BRG low
    assert e.chn[1].reg == 0     # pointer returns to 0 after the value write
    assert escc_rr(e, A_CTRL, 12) == 0x5A
    assert e.chn[1].reg == 0     # ...and after the read
    # Pointer + "point high" command: 0x08|0x04 -> WR12? no: 0x0C -> reg 4|8
    wr(e.mmio, B_CTRL, 0x0C)
    assert e.chn[0].reg == 12
    rd(e.mmio, B_CTRL)
    # Hard reset via WR9 = 0xC0
    wr(e.mmio, A_CTRL, 9)
    wr(e.mmio, A_CTRL, 0xC0)
    for ctrl in (A_CTRL, B_CTRL):
        assert escc_rr(e, ctrl, 0) == 0x44          # TXEMPTY | TXUNDRN
        assert escc_rr(e, ctrl, 1) == 0x06          # SPEC_BITS8
    assert e.chn[1].wregs[9] == 0xC0 and e.chn[1].wregs[11] == 0x08


def test_escc_tx_interrupt_and_host_tx():
    e, a, b = make_escc()
    e.host_attach("A")
    wr(e.mmio, A_CTRL, 5)
    wr(e.mmio, A_CTRL, 0x68)     # WR5: 8 bits, TX enable
    wr(e.mmio, A_CTRL, 1)
    wr(e.mmio, A_CTRL, 0x02)     # WR1: TX int enable
    wr(e.mmio, A_DATA, ord("Q"))
    assert e.host_take_tx("A") == b"Q"
    assert a.level == 1
    assert escc_rr(e, A_CTRL, 3) == 0x10            # RR3 (on A): TXINTA
    wr(e.mmio, A_CTRL, 0x28)     # reset TX int pending
    assert a.level == 0
    # Without host_attach (QEMU: no chardev) nothing is collected.
    wr(e.mmio, B_CTRL, 5)
    wr(e.mmio, B_CTRL, 0x68)
    wr(e.mmio, B_DATA, 0x41)
    assert e.host_take_tx("B") == b""


def test_escc_host_rx():
    e, a, _ = make_escc()
    e.host_attach("A")
    e.host_inject("A", b"hi")
    assert escc_rr(e, A_CTRL, 0) & 0x01 == 0        # RX not enabled yet
    wr(e.mmio, A_CTRL, 1)
    wr(e.mmio, A_CTRL, 0x10)     # WR1: Rx int on all chars
    wr(e.mmio, A_CTRL, 3)
    wr(e.mmio, A_CTRL, 0xC1)     # WR3: Rx enable
    assert escc_rr(e, A_CTRL, 0) & 0x01
    assert a.level == 1
    assert rd(e.mmio, A_DATA) == ord("h")
    assert escc_rr(e, A_CTRL, 0) & 0x01                # next byte delivered
    assert rd(e.mmio, A_DATA) == ord("i")
    assert escc_rr(e, A_CTRL, 0) & 0x01 == 0
    assert a.level == 0


# ---------------------------------------------------------------------------
# DP8393X (SONIC)
# ---------------------------------------------------------------------------


class Mem:
    def __init__(self, size=0x10000):
        self.b = bytearray(size)

    def read(self, addr, n):
        return bytes(self.b[addr:addr + n])

    def write(self, addr, data):
        self.b[addr:addr + len(data)] = data

    def w16(self, addr, v):
        self.b[addr:addr + 2] = v.to_bytes(2, "big")

    def r16(self, addr):
        return int.from_bytes(self.b[addr:addr + 2], "big")


MAC = bytes([0x08, 0x00, 0x07, 0x12, 0x34, 0x56])


def make_sonic():
    clock = Clock(ns_per_insn=1)
    line = Line()
    mem = Mem()
    s = DP8393X(clock, line.irq, MAC, mem.read, mem.write, tx_log_len=8)
    return s, clock, line, mem


def sreg(s, reg, size=4):
    return rd(s.mmio, reg << 2, size)


def swr(s, reg, val, size=4):
    wr(s.mmio, reg << 2, val, size)


def test_sonic_reset_values():
    s, _, line, _ = make_sonic()
    assert s.mmio.size == 0x100
    assert sreg(s, 0x00) == 0x0094      # CR: RST | STP | RXDIS
    assert sreg(s, 0x28) == 0x0004      # SR (revision)
    assert sreg(s, 0x02) == 0x0020      # RCR: CRS
    assert sreg(s, 0x03) == 0x0101      # TCR: NCRS | PTX
    assert sreg(s, 0x13) == 0x02F8      # EOBC
    assert sreg(s, 0x05) == 0 and sreg(s, 0x04) == 0
    assert line.calls == [0]            # dp8393x_reset -> update_irq
    # 16-bit access at the register's slot.  A byte access is widened to a
    # 2-byte impl access and shifted right by 8 (access_with_adjusted_size,
    # big-endian), so any byte lane returns the register's high byte.
    assert sreg(s, 0x13, 2) == 0x02F8
    assert rd(s.mmio, (0x13 << 2) + 1, 1) == 0x02


def test_sonic_reg_write_read_and_software_reset():
    s, _, line, _ = make_sonic()
    swr(s, 0x01, 0xFFFF)                # DCR writable in reset mode
    assert sreg(s, 0x01) == 0xBFFF
    swr(s, 0x00, 0x0000)                # leave reset (clears RST only)
    assert sreg(s, 0x00) == 0x0014
    swr(s, 0x01, 0x0000)                # DCR now read-only
    assert sreg(s, 0x01) == 0xBFFF
    swr(s, 0x04, 0xFFFF)                # IMR ignores bit 15
    assert sreg(s, 0x04) == 0x7FFF
    swr(s, 0x2C, 0x1234)                # CRCT stored inverted
    assert sreg(s, 0x2C) == 0x1234 ^ 0xFFFF
    swr(s, 0x28, 0x9999)                # SR read-only
    assert sreg(s, 0x28) == 0x0004
    swr(s, 0x00, 0x0080)                # CR.RST: software reset
    assert sreg(s, 0x00) == 0x0094
    assert line.level == 0


def test_sonic_watchdog_timer_irq():
    s, clock, line, _ = make_sonic()
    swr(s, 0x00, 0)                     # out of reset
    swr(s, 0x04, 0x0080)                # IMR: TC
    swr(s, 0x29, 5)                     # WT0 = 5 ticks of 5 MHz = 1000 ns
    swr(s, 0x2A, 0)
    swr(s, 0x00, 0x0020)                # CR.ST: start timer
    assert sreg(s, 0x00) & 0x0010 == 0
    advance(clock, 999)
    assert line.level == 0
    advance(clock, 1)
    assert sreg(s, 0x05) & 0x0080
    assert line.level == 1
    swr(s, 0x05, 0x0080)                # ack
    assert line.level == 0


def test_sonic_transmit_completes():
    s, _, line, mem = make_sonic()
    swr(s, 0x00, 0)
    swr(s, 0x04, 0x0200)                # IMR: TXDN
    # Transmit descriptor at 0x100 (16-bit mode): status, config, size,
    # frag_count, ptr0, ptr1, frag_size, link
    td = 0x100
    for i, v in enumerate([0, 0, 64, 1, 0x0400, 0, 64, 0x0001]):
        mem.w16(td + 2 * i, v)
    mem.write(0x400, bytes(range(64)))
    swr(s, 0x06, 0)                     # UTDA
    swr(s, 0x07, td)                    # CTDA
    swr(s, 0x00, 0x0002)                # TXP
    assert sreg(s, 0x00) & 0x0002 == 0
    assert sreg(s, 0x05) & 0x0200
    assert line.level == 1
    assert mem.r16(td) == 0x0001        # status: PTX
    assert list(s.tx_log) == [bytes(range(64))]


def test_sonic_prom():
    prom = q800_sonic_prom(MAC)
    assert prom[0] == 0x10 and prom[1] == 0x00 and prom[2] == 0xE0
    x = 0
    for i in range(6):
        x ^= prom[i]
    assert prom[7] == 0xFF - x


# ---------------------------------------------------------------------------
# SWIM
# ---------------------------------------------------------------------------


def swim_rd(sw, off):
    return sw.mmio.dispatch_read(off, 1, 0x5001E000 + off)


def swim_wr(sw, off, val):
    sw.mmio.dispatch_write(off, val, 1, 0x5001E000 + off)


def test_swim_iwm_to_ism_and_back():
    sw = SWIM(Clock())
    assert sw.mmio.size == 0x2000
    assert swim_rd(sw, 0x0000) == 0xFF               # IWM READALLONES
    assert sw.mmio.lookup(0)[0] is sw.iwm
    # Select WRITESETMODE: latches L6, L7 set, motor (L4) off.
    swim_rd(sw, 13 << 9)                             # L6 = 1
    for v in (0x40, 0x00, 0x40, 0x40):               # magic 1,0,1,1 sequence
        swim_wr(sw, 15 << 9, v)                      # L7 = 1 -> reg 6
    assert sw.mode == 1
    assert sw.mmio.lookup(0)[0] is sw.ism
    # ISM registers
    swim_wr(sw, 4 << 9, 0x77)                        # WRITE_PHASE
    assert swim_rd(sw, 12 << 9) == 0x77              # READ_PHASE
    assert swim_rd(sw, 15 << 9) == 0x08              # HANDSHAKE: SENSE (no drive)
    assert swim_rd(sw, 14 << 9) == 0x00              # STATUS (QEMU: mode byte == 1?)
    swim_wr(sw, 3 << 9, 0xAB)                        # PARAMETER
    swim_wr(sw, 6 << 9, 0x00)                        # MODE0 (clear nothing) -> pram_idx 0
    assert sw.mode == 1
    assert swim_rd(sw, 11 << 9) == 0xAB
    swim_wr(sw, 6 << 9, 0x40)                        # MODE0 clears ISM bit -> IWM
    assert sw.mode == 0
    assert sw.mmio.lookup(0)[0] is sw.iwm
    assert swim_rd(sw, 0) == 0xFF


# ---------------------------------------------------------------------------
# ASC
# ---------------------------------------------------------------------------


def make_asc(easc=True):
    clock = Clock(ns_per_insn=1)
    line = Line()
    return ASC(clock, line.irq, easc=easc), clock, line


def asc_rd(a, off, size=1):
    return a.mmio.dispatch_read(off, size, 0x50014000 + off)


def asc_wr(a, off, val, size=1):
    a.mmio.dispatch_write(off, val, size, 0x50014000 + off)


def test_asc_version_layout_and_holes():
    a, _, _ = make_asc()
    assert a.mmio.size == 0x2000
    assert asc_rd(a, 0x800) == 0xB0
    assert asc_rd(a, 0x800, 4) == 0xB0000000         # 4 x 1-byte impl accesses
    asc_wr(a, 0xF09, 0x01)                           # EASC extregs A
    assert asc_rd(a, 0xF09) == 0x01
    assert asc_rd(a, 0xF29) == 0x00                  # extregs B
    for hole in (0x860, 0xF40, 0x1000, 0x1FFF):
        with pytest.raises(BusError):
            asc_rd(a, hole)
    plain, _, _ = make_asc(easc=False)
    assert asc_rd(plain, 0x800) == 0x00
    with pytest.raises(BusError):
        asc_rd(plain, 0xF00)
    assert a.samples == 517


def test_asc_fifo_counts_and_status():
    a, _, line = make_asc()
    asc_wr(a, 0x400, 0x11)                           # mode 0: direct store
    assert a.fifos[1].fifo[0] == 0x11 and a.fifos[1].cnt == 0
    asc_wr(a, 0x801, 1)                              # FIFO mode
    assert line.calls[-1] == 0
    for i in range(10):
        asc_wr(a, 0x000, i)
    assert a.fifos[0].cnt == 10 and a.fifos[0].wptr == 10
    assert asc_rd(a, 0x804) == 0x01                  # A half-full (less than half)
    assert asc_rd(a, 0x804) == 0x00                  # cleared on read
    for i in range(0x3FF - 10):
        asc_wr(a, 0x000, 0x80)
    assert a.fifos[0].cnt == 0x3FF
    assert line.level == 1                           # FIFO full IRQ
    assert asc_rd(a, 0x804) == 0x02
    assert line.level == 0
    asc_wr(a, 0x803, 0x80)                           # clear FIFO
    assert a.fifos[0].cnt == 0


def test_asc_fifo_empty_cycle_irq():
    a, clock, line = make_asc()
    asc_wr(a, 0x801, 1)
    assert a.voice.enabled and a.voice.timer.pending()
    advance(clock, 40_000_000)
    assert line.level == 0                           # < one FIFO cycle
    advance(clock, 30_000_000)
    assert line.level == 1                           # empty-cycle IRQ
    assert asc_rd(a, 0x804) == 0x0F
    assert line.level == 0
    # Next one arrives roughly one FIFO cycle later.
    advance(clock, ASC_FIFO_CYCLE_TIME + 10_000_000)
    assert line.level == 1


def test_asc_fifo_drains_at_audio_rate():
    a, clock, line = make_asc()
    asc_wr(a, 0x801, 1)
    for _ in range(0x3FF):
        asc_wr(a, 0x000, 0x90)
    asc_rd(a, 0x804)
    advance(clock, 10_000_000)                       # first callback: 517 frames
    assert a.out_cb_calls == 1
    assert a.fifos[0].cnt == 0x3FF - 517
    assert line.level == 0
    advance(clock, 30_000_000)
    assert a.fifos[0].cnt == 0
    assert line.level == 1                           # FIFO empty IRQ
    assert asc_rd(a, 0x804) & 0x02
    assert bytes(a.output)[:4] == b"\x90\x80\x90\x80"


def test_asc_mode_off_stops_timer():
    a, clock, _ = make_asc()
    asc_wr(a, 0x801, 1)
    advance(clock, 25_000_000)
    asc_wr(a, 0x801, 0)
    assert a.voice.pending_disable
    advance(clock, 100_000_000)
    assert not a.voice.enabled and not a.voice.timer.pending()


def test_rate_converter_counts():
    v = _NoAudioOut(Clock(), 22257, lambda _b: None)
    assert v.resample_size == 517
    assert v._rate_frames_in(1024) == 518   # st_rate_frames_in from a fresh rate
    assert v._rate_flow_mix(517, 1024) == (517, 1023)
    assert v.ipos == 517 and v.opos >> 32 == 516
