#!/usr/bin/env python3
"""Native (Stage-2, TM5800) Macintosh Quadra 800 platform -- the "IO" half.

`emit_quadra_io(a)` emits every IO-owned label of the contract in `quadra_stage2_common.py`:

  io_init, io_poll, io_next_deadline
  esp_rd / esp_wr, pdma_rd / pdma_wr      NCR 53C96 ESP + pseudo-DMA + scsi-hd target 0
  dafb_rd / dafb_wr, vram_written         DAFB video registers, sense, modes, CLUT, VBL, blit
  asc_rd / asc_wr                         Apple Sound Chip / EASC (FIFO + wavetable + timing)
  sonic_rd / sonic_wr                     DP83932 SONIC (no network; MAC loopback works)
  scc_rd / scc_wr                         Z85C30 ESCC (no serial backend)
  swim_rd / swim_wr                       SWIM in IWM/ISM mode, no drives

Behavioral spec: the Python Quadra model (`quadra.py` ESP/MacFB, `quadra_scsi.py`,
`quadra_periph.py`), itself a port of QEMU q800.  Every device below is a line-by-line port of
the corresponding Python method (names in comments); deliberate simplifications are listed at
the end of this docstring.

Calling convention
==================
All labels follow the core's platform register contract: they may clobber r0, R_V0..R_V5,
R_TMP, R_TMP2, R_A0..R_A2 and R_LR; everything else is preserved.  Internal helpers use the
same convention; routines that keep values across calls push/pop R_M*/R_T*/R_F*.
The IO-owned persistent register QR_SPARE1 (r25) is not used (free for future use).
Reads return the zero-extended value in R_V0.  `*_rd`/`*_wr` get R_A0 = offset in the device
region, R_A1 = value (writes), R_A2 = access size (1/2/4) and perform QEMU's
access_with_adjusted_size themselves (e.g. a 32-bit PDMA access = two 16-bit accesses, a
16-bit ASC access = two byte accesses, SONIC byte accesses = 16-bit accesses).

IRQs: device output levels (1 = asserted) go to SYS through `via2_set_in` (ESP IRQ/DRQ,
DAFB VBL) and `glue_set_irq` (ASC, SONIC, SCC); SYS applies the q800 wiring.

State (CMS RAM, Q_IO_STATE = 0x00B20000..0x00B7FFFF): see `IOLayout` (all fields are u32;
byte arrays that the guest addresses byte-wise are stored one byte per u32 slot, SCSI data
buffers are packed 4 bytes per word, little-endian within the word like the IDE PIO buffer).

Time: `plat_now` (64-bit ns).  IO timers (DAFB VBL, ASC audio-engine tick, SONIC watchdog)
keep 64-bit deadlines and fire from `io_poll` when now >= deadline, earliest first (the
Python Clock's timer list); `io_next_deadline` exports the earliest one so SYS can poll on
time.  The DAFB VBL re-arm `(now + P) // P * P` and all ASC/audio-pipeline arithmetic
(`_NoAudioOut`: rate converter positions, RateCtl muldiv64, silence muldiv64) are exact
64/96-bit integer ports.

SCSI disk backend
=================
QCFG disk_mode selects the backing store of the scsi-hd at ID 0 (QDISK_NONE: no target, every
selection times out): 512-byte sectors through `ide_rw_sector` (IDE PIO, slave 0xF0 /
master 0xE0) or through `extent_translate_lba` (VAIO D: file, drive 0xE0).  Disk size =
QCFG disk_blocks.  QEMU's SCSI_DMA_BUF_SIZE (128 KiB) chunking is kept exactly (it is visible
to the ESP state machine), but the chunk buffer is virtual: sectors are read on demand into a
one-sector cache when the FIFO needs their bytes and written back as soon as the guest has
supplied a whole sector (same guest-visible result, 1 KiB of buffers instead of 128 KiB).
SYNCHRONIZE CACHE flushes the ATA drive's write cache (`ide_flush_cache`) when a validated
backing disk is present, so all completed writes are durable before the command reports GOOD.
The Python model's in-memory disk has no write cache, so it remains guest-visible identical.

Framebuffer blit (QCFG_F_FB)
============================
Guest VRAM is direct-mapped by SYS, so there are no write traps.  Every ~33 ms of platform
time `io_poll` compares the visible part of VRAM (current mode offset/stride, width*depth bits
per row) 32 bits at a time against a host-DRAM shadow (Q_IO_FB_SHADOW_PA, 4 MiB) and converts
only the changed words through the CLUT (1/2/4/8 bpp), RGB555 (16 bpp) or xRGB (24 bpp) into
the 32bpp host framebuffer (centered, clipped to fb_width x fb_height), with sr8-paced
uncached stores.  A CLUT or mode change forces a full redraw (a mode change also clears the
host framebuffer, unless the mode covers all of it: a native-panel mode such as 1280x600 on the
VAIO's 1280x600 LFB is drawn full-bleed, see quadra_panel.py).  An unchanged screen costs one
sequential read pass of the visible VRAM plus the shadow (~600 KB/frame at 640x480x8, < 1% of
the CPU; 1.5 MB at 1280x600x8, 6 MB at 1280x600x32).  `vram_written` is a no-op.

Deliberate simplifications (vs. the Python model)
=================================================
* Decode-level bus errors are SYS's job: holes inside the ASC container, ESP register
  accesses of size 2, and SCC accesses wider than a byte read as 0 / are ignored here.
* SCSI: only the scsi-hd at ID 0 exists.  The Python model (like QEMU's default_cdrom) adds
  an empty scsi-cd at ID 2 when no disk is configured; natively ID 2 never answers.
  MODE SELECT checks the header (lengths, block-descriptor length, PF/SP via the Apple
  quirk), validates pages and applies the caching page's WCE bit, but ignores block-descriptor
  block-size changes.  WRITE SAME and UNMAP complete GOOD without touching the disk.
  READ TOC answers INVALID FIELD.  ATA PASS-THROUGH transfer lengths are taken as plain CDB
  lengths.  Nothing in the Mac OS SCSI Manager / Apple HD SC driver path sends these to a
  hard disk.  A request cancelled in the middle of a write chunk keeps the sectors already
  completed (QEMU writes the chunk only when it is complete).
* Host framebuffer: real silicon (VAIO) uses the linear VBE LFB; under qemu-system-tm5
  (QCFG_F_QEMU_EXIT) TM5 stores to the std-VGA LFB BAR are not displayed, so the blit goes
  through the banked 64 KiB VBE window at 0xA0000 instead (bank register via port 0x1CE/0x1CF).
* ASC: with QCFG_F_AUDIO clear (the default emulator build) generated samples are not played.
  With QCFG_F_AUDIO set and the VAIO loader's M5451 telemetry valid (BAR0/private 4 KiB ring at
  PA 0x00060000, SW-test sentinel BAR0=0xFFFF for unit tests), the generated U8 stereo ASC
  frames (FIFO raw and wavetable modes, or QEMU's silentbuf workaround) are mixed (L+R)>>1 and
  streamed into that proven 8-bit unsigned mono ring using the same CSO lead / trailing-silence
  discipline as mac_audio_vbl; ASC mode/FIFO resets flush the ring to 0x80.  CD-XA (FIFOCTRL
  mode 0x82) still consumes FIFO bytes exactly like the BRR decoder but its decoded value is
  emitted as 0x80 silence (no Quadra CD source).  No M5451 port or ring is touched unless the
  telemetry validates; hardware mode accepts only the private loader ring.
* SONIC: transmitted frames are dropped (no backend), RCR loopback frames are received
  exactly.  Descriptor and buffer DMA reach guest RAM only (other addresses read 0, writes
  are dropped).  With CR.HTX set QEMU's transmit loop never terminates; here it stops after
  one descriptor.
* SCC: no serial backend (exactly QEMU q800 with no chardev).
* Timers that expire at the same instant fire in the fixed order VBL, audio, SONIC watchdog
  (the Python Clock orders ties by arming order).
"""

from __future__ import annotations

import struct

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE, MASK32
from m68k_stage2_bus import (
    OFF_IDE_BUF,
    VAIO_AUDIO_BAR0_ADDR,
    VAIO_AUDIO_MAGIC,
    VAIO_AUDIO_MAGIC_ADDR,
    VAIO_AUDIO_RING_ADDR,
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
    R_STATE,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
)
from quadra_stage2_bootrec import REC_FULL, REC_INCREMENTAL, emit_bootrec, rec_addr
from quadra_stage2_common import (
    GLUE_IN_ASC,
    GLUE_IN_ESCC,
    GLUE_IN_SONIC,
    Q_GUEST_RAM_MAX,
    Q_GUEST_RAM_PA,
    Q_GUEST_VRAM_PA,
    Q_IO_STATE,
    Q_SHARED,
    QCFG_ADDR,
    QCFG_F_AUDIO,
    QCFG_F_BOOTREC,
    QCFG_F_COM1_TRACE,
    QCFG_F_FB,
    QCFG_F_HUD,
    QCFG_OFF,
    QDISK_EXTENTS,
    QDISK_IDE_MASTER,
    QDISK_IDE_SLAVE,
    QDISK_NONE,
    SH_CFG_FLAGS,
    SH_DIRTY_VRAM,
    VIA2_IN_NUBUS_VIDEO,
    VIA2_IN_SCSI,
    VIA2_IN_SCSI_DATA,
)
from m68k040_jit import (
    AB_NOBLIT,
    JIT_TIME,
    OFF_J,
    PH_BLIT,
    VD_TAB_OFF,
    emit_jit_vram_written,
    emit_phase,
)
from quadra_panel import MACFB_DISPLAY_PANEL, PANEL_SIZES
from quadra_stage2_panel8 import emit_p8_word, emit_panel8, p8_addr
from rv32_stage2_cms import CC_G, CC_GE, CC_L, CC_LE

try:  # optional contract constant (added by the IO agent); fall back to the same value
    from quadra_stage2_common import Q_IO_FB_SHADOW_PA  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    Q_IO_FB_SHADOW_PA = 0x00600000

Q_IO_STATE_END = 0x00B80000

U32 = 0xFFFFFFFF


# =============================================================================
# State layout
# =============================================================================


class IOLayout:
    """Bump allocator for IO state fields (absolute CMS RAM addresses, u32 granularity)."""

    def __init__(self, base: int = Q_IO_STATE, end: int = Q_IO_STATE_END) -> None:
        self.base = base
        self.end = end
        self.cur = base
        self.f: dict[str, int] = {}

    def field(self, name: str, words: int = 1, align: int = 4) -> int:
        assert name not in self.f, name
        self.cur = (self.cur + align - 1) & ~(align - 1)
        addr = self.cur
        self.cur += 4 * words
        assert self.cur <= self.end, f"IO state overflow at {name}"
        self.f[name] = addr
        return addr

    def __getitem__(self, name: str) -> int:
        return self.f[name]


def build_layout() -> IOLayout:
    L = IOLayout()
    F = L.field
    # ---- generic ----
    F("cfg_flags")
    F("scratch", 16)
    F("div_w", 8)                      # multiword division scratch
    # ---- timers (lo, hi, pending) ----
    for t in ("vbl", "aud", "sonwd", "blit"):
        F(f"t_{t}_lo")
        F(f"t_{t}_hi")
        F(f"t_{t}_pend")
    F("poll_lo")                       # plat_now at the current io_poll
    F("poll_hi")
    # ---- ESP ----
    F("esp_rregs", 16)
    F("esp_wregs", 16)
    F("esp_fifo", 16)
    F("esp_fifo_head")
    F("esp_fifo_num")
    F("esp_cfifo", 32)
    F("esp_cfifo_head")
    F("esp_cfifo_num")
    for n in ("tchi_written", "ti_size", "status", "dma", "async_len", "async_off",
              "data_ready", "cdb_off", "lun", "drq_state", "asc_mode", "cur_req", "cur_dev"):
        F(f"esp_{n}")
    F("dafb_fb_kind")                  # 0 = linear LFB, 1 = banked VBE window (emulator)
    F("dafb_fb_bank")
    F("ab_kind")                       # async buffer: 0 = EBUF, 1 = disk stream
    F("ab_sector")                     # disk stream: first sector of the current chunk
    F("scsi_optab", 256)               # per-opcode descriptor (see _scsi_opcode_table)
    # ---- SCSI request (single slot) + device ----
    F("rq_cmd", 16)                    # CDB bytes (u32 each)
    for n in ("enq", "kind", "status", "xfer", "lba_lo", "lba_hi", "mode", "residual",
              "sense_len", "lun", "canceled", "sector", "count", "qiov", "iov_len", "len",
              "buflen", "op", "cdblen", "ua_ops"):
        F(f"rq_{n}")
    F("rq_sense", 20)                  # u32 per byte
    F("dev_sense", 20)
    for n in ("ua", "sense_len", "sense_is_ua", "max_lba", "wce", "cyls", "heads", "secs",
              "present", "blocks", "mode", "drive", "sc_lba", "sc_valid"):
        F(f"dev_{n}")
    F("ebuf", 1024, align=64)          # 4 KiB emulated-command data buffer (packed LE)
    F("secbuf", 128, align=64)         # one-sector cache (packed LE)
    F("wsecbuf", 128, align=64)        # sector being written (packed LE)
    # ---- DAFB ----
    F("dafb_regs", 128)
    F("pal", 768)                      # color_palette[] u32 per byte
    F("pal_xrgb", 256)                 # derived XRGB8888 per CLUT index
    for n in ("pal_cur", "mode", "type", "irq", "pal_ver", "drawn_ver", "drawn_mode",
              "fb_phys", "fb_stride", "fb_w", "fb_h"):
        F(f"dafb_{n}")
    # ---- ASC ----
    F("asc_regs", 0x60)
    F("asc_fifo0", 1024)
    F("asc_fifo1", 1024)
    F("asc_ext0", 32)
    F("asc_ext1", 32)
    for i in (0, 1):
        for n in ("int_status", "cnt", "wptr", "rptr", "xa_cnt", "xa_val", "xa_flags",
                  "xa_last0", "xa_last1"):
            F(f"asc{i}_{n}")
    for n in ("empty_lo", "empty_hi", "irq",
              # _NoAudioOut
              "enabled", "pending_disable", "mix_pos", "emul_alloc", "pos_emul",
              "pending_emul", "rs_lo", "rs_hi", "sent_lo", "sent_hi", "peeked", "active",
              "empty", "mixed", "resample_pos", "opos_lo", "opos_hi", "ipos"):
        F(f"asc_{n}")
    # QCFG_F_AUDIO: generated U8 stereo ASC frames (one byte per u32 slot, max 517 * 2)
    # staged for the VAIO ALi M5451 ring streamer below.
    F("asc_mixbuf", 1088)
    # VAIO audio output ring (loader telemetry at VAIO_AUDIO_BAR0_ADDR / VAIO_AUDIO_RING_ADDR)
    for n in ("enabled", "bar0", "ring", "wpos", "synced"):
        F(f"va_{n}")
    # ---- SONIC ----
    F("son_regs", 64)
    F("son_cam", 48)
    for n in ("irq", "wt_lo", "wt_hi", "last_rba_full", "loopback", "ramsz"):
        F(f"son_{n}")
    F("son_txbuf", 0x10000 // 4)       # TX frame assembly buffer (packed bytes)
    # ---- SCC (index 0 = channel B, 1 = channel A as QEMU chn[]) ----
    for c in (0, 1):
        F(f"scc{c}_w", 16)
        F(f"scc{c}_r", 16)
        for n in ("reg", "rxint", "txint", "rx_svc", "tx_svc", "rx", "tx", "lvl"):
            F(f"scc{c}_{n}")
    # ---- SWIM ----
    for n in ("mode", "iwm_switch", "iwm_latches", "phase", "swim_mode", "status", "pram_idx", "map"):
        F(f"swim_{n}")
    F("swim_iwmregs", 8)
    F("swim_pram", 16)
    # ---- diagnostic counters (read by quadra_stage2_hud) ----
    F("hud_scsi")                      # SCSI commands enqueued
    F("hud_vbl")                       # DAFB VBL timer fires
    return L


LAYOUT = build_layout()


# =============================================================================
# Emission helpers
# =============================================================================

_CC = {"==": CC_E, "!=": CC_NE, "<u": CC_B, "<=u": CC_BE, ">u": CC_A, ">=u": CC_AE,
       "<": CC_L, "<=": CC_LE, ">": CC_G, ">=": CC_GE}
_INV = {"==": "!=", "!=": "==", "<u": ">=u", ">=u": "<u", "<=u": ">u", ">u": "<=u",
        "<": ">=", ">=": "<", "<=": ">", ">": "<="}


class E:
    """Tiny structured-assembly layer over the Stage-2 assembler."""

    def __init__(self, a) -> None:
        self.a = a
        self.L = LAYOUT

    # -- labels / branches --
    def uid(self, p: str = "io") -> str:
        return self.a.uid(p)

    def label(self, name: str) -> None:
        self.a.label(name)

    def bcc(self, cc: int, label: str) -> None:
        """br_cc that keeps lsu_delay=2 valid at the (branch) target."""
        a = self.a
        while a._recent_writes and a._recent_writes[-1] is not None:
            a.nop()
        a.br_cc(cc, label)

    def br_if(self, x: int, op: str, rhs, label: str) -> None:
        a = self.a
        if isinstance(rhs, Reg):
            a.cmp(x, rhs.r)
        elif isinstance(rhs, int):
            if -128 <= rhs <= 127:
                a.cmpi(x, rhs)
            else:
                a.cmpl(x, rhs & U32)
        else:
            raise TypeError(rhs)
        self.bcc(_CC[op], label)

    def br_unless(self, x: int, op: str, rhs, label: str) -> None:
        self.br_if(x, _INV[op], rhs, label)

    def br_bits(self, x: int, mask: int, label: str, *, set_: bool = True) -> None:
        """Branch if (x & mask) != 0 (set_=True) or == 0 (set_=False)."""
        a = self.a
        if -128 <= mask <= 127:
            a.testi(x, mask)
        else:
            a.testl(x, mask & U32)
        self.bcc(CC_NE if set_ else CC_E, label)

    def br(self, label: str) -> None:
        self.a.br(label)

    # -- immediates --
    def li(self, d: int, v: int) -> None:
        v &= U32
        if v <= 127 or v >= 0xFFFFFF80:
            self.a.addi(d, 63, v - (1 << 32) if v >= 0x80000000 else v)
        else:
            self.a.movl(d, v)

    def addi(self, d: int, x: int, v: int) -> None:
        if -128 <= v <= 127:
            self.a.addi(d, x, v)
        else:
            self.a.addl(d, x, v & U32)

    def andi(self, d: int, x: int, v: int) -> None:
        if 0 <= v <= 127:
            self.a.andi(d, x, v)
        else:
            self.a.andl(d, x, v & U32)

    def ori(self, d: int, x: int, v: int) -> None:
        if 0 <= v <= 127:
            self.a.ori(d, x, v)
        else:
            self.a.orl(d, x, v & U32)

    def clr_bits(self, d: int, x: int, mask: int) -> None:
        self.andi(d, x, ~mask & U32)

    # -- absolute CMS state --
    def addr(self, name: str, idx: int = 0) -> int:
        return self.L[name] + 4 * idx

    def ld(self, d: int, name: str, idx: int = 0) -> None:
        assert d not in (R_TMP,)
        self.a.movl(R_TMP, self.addr(name, idx))
        self.a.ld32_cms(d, R_TMP)

    def st(self, name: str, v: int, idx: int = 0) -> None:
        assert v not in (R_TMP,)
        self.a.movl(R_TMP, self.addr(name, idx))
        self.a.st32_cms(R_TMP, v)

    def sti(self, name: str, imm: int, idx: int = 0, *, tmp: int = R_TMP2) -> None:
        self.li(tmp, imm)
        self.st(name, tmp, idx)

    def ldx(self, d: int, name: str, idx_reg: int, shift: int = 2) -> None:
        """d = word[name + (idx_reg << shift)] (shift 2 = u32 index)."""
        a = self.a
        assert idx_reg not in (R_TMP, R_TMP2)
        a.movl(R_TMP2, self.L[name])
        a.shladd(R_TMP, idx_reg, R_TMP2, shift)
        a.ld32_cms(d, R_TMP)

    def stx(self, name: str, idx_reg: int, v: int, shift: int = 2) -> None:
        a = self.a
        assert idx_reg not in (R_TMP, R_TMP2) and v not in (R_TMP, R_TMP2)
        a.movl(R_TMP2, self.L[name])
        a.shladd(R_TMP, idx_reg, R_TMP2, shift)
        a.st32_cms(R_TMP, v)

    # -- calls / frames --
    def call(self, label: str) -> None:
        self.a.call(label)

    def ret(self) -> None:
        self.a.ret()

    def enter(self, *regs: int) -> None:
        a = self.a
        a.push_lr(R_LR)
        for r in regs:
            a.push(r)

    def leave(self, *regs: int) -> None:
        a = self.a
        for r in reversed(regs):
            a.pop(r)
        a.pop_lr_ret()

    # -- 64-bit helpers on register pairs --
    def add64(self, dlo: int, dhi: int, alo: int, ahi: int, blo: int, bhi: int) -> None:
        """(dlo,dhi) = (alo,ahi) + (blo,bhi); d may alias a (not b); clobbers R_V5 if needed."""
        a = self.a
        assert dlo not in (blo, bhi) and dhi not in (blo, bhi)
        skip = self.uid("a64")
        a.add(dhi, ahi, bhi)
        a.add(dlo, alo, blo)
        a.cmp(dlo, blo)
        self.bcc(CC_AE, skip)
        a.addi(dhi, dhi, 1)
        self.label(skip)

    def sub64(self, dlo: int, dhi: int, alo: int, ahi: int, blo: int, bhi: int) -> None:
        """(dlo,dhi) = (alo,ahi) - (blo,bhi); d may alias a (not b)."""
        a = self.a
        assert dlo not in (blo, bhi) and dhi not in (blo, bhi)
        skip = self.uid("s64")
        a.sub(dhi, ahi, bhi)
        a.cmp(alo, blo)
        self.bcc(CC_AE, skip)
        a.addi(dhi, dhi, -1)
        self.label(skip)
        a.sub(dlo, alo, blo)

    def br64_lt(self, alo: int, ahi: int, blo: int, bhi: int, label: str, *, signed: bool = False) -> None:
        """Branch if (ahi:alo) < (bhi:blo)."""
        a = self.a
        nxt = self.uid("c64")
        a.cmp(ahi, bhi)
        self.bcc(CC_L if signed else CC_B, label)
        self.bcc(CC_NE, nxt)
        a.cmp(alo, blo)
        self.bcc(CC_B, label)
        self.label(nxt)


class Reg:
    """Register operand marker for E.br_if (plain ints are immediates)."""

    __slots__ = ("r",)

    def __init__(self, r: int) -> None:
        self.r = r


# =============================================================================
# Arithmetic helpers (rarely called; simple loops)
# =============================================================================


def emit_arith(e: E) -> None:
    a = e.a

    # udiv32(R_A0 = n, R_A1 = d != 0) -> R_V0 = q, R_V1 = r      (restoring, 32 steps)
    a.label("io_udiv32")
    a.addi(R_V0, 63, 0)
    a.addi(R_V1, 63, 0)
    a.mov(R_V2, R_A0)
    a.addi(R_V3, 63, 32)
    a.label("iud_lp")
    a.shri(R_V4, R_V1, 31)             # r overflow bit
    a.shli(R_V1, R_V1, 1)
    a.shri(R_V5, R_V2, 31)
    a.or_(R_V1, R_V1, R_V5)
    a.shli(R_V2, R_V2, 1)
    a.shli(R_V0, R_V0, 1)
    e.br_if(R_V4, "!=", 0, "iud_sub")
    e.br_if(R_V1, "<u", Reg(R_A1), "iud_nx")
    a.label("iud_sub")
    a.sub(R_V1, R_V1, R_A1)
    a.ori(R_V0, R_V0, 1)
    a.label("iud_nx")
    a.addi(R_V3, R_V3, -1)
    e.br_if(R_V3, "!=", 0, "iud_lp")
    a.ret()

    # umul32(R_A0, R_A1) -> R_V0 = lo, R_V1 = hi                  (shift-add)
    a.label("io_umul32")
    a.addi(R_V0, 63, 0)
    a.addi(R_V1, 63, 0)
    a.mov(R_V2, R_A0)                  # m lo
    a.addi(R_V3, 63, 0)                # m hi
    a.mov(R_V4, R_A1)                  # multiplier
    a.label("ium_lp")
    e.br_if(R_V4, "==", 0, "ium_done")
    e.br_bits(R_V4, 1, "ium_shift", set_=False)
    e.add64(R_V0, R_V1, R_V0, R_V1, R_V2, R_V3)
    a.label("ium_shift")
    a.shli(R_V3, R_V3, 1)
    a.shri(R_V5, R_V2, 31)
    a.or_(R_V3, R_V3, R_V5)
    a.shli(R_V2, R_V2, 1)
    a.shri(R_V4, R_V4, 1)
    a.br("ium_lp")
    a.label("ium_done")
    a.ret()

    # udiv96(R_A0 = w0 (lo), R_A1 = w1, R_A2 = w2 (hi), R_V3 = d (< 2^31))
    #   -> R_V0, R_V1, R_V2 = quotient words (lo..hi), R_V4 = remainder
    a.label("io_udiv96")
    a.mov(R_V0, R_A0)
    a.mov(R_V1, R_A1)
    a.mov(R_V2, R_A2)
    a.addi(R_V4, 63, 0)
    a.addi(R_A0, 63, 96)
    a.label("iu96_lp")
    a.shli(R_V4, R_V4, 1)
    a.shri(R_V5, R_V2, 31)
    a.or_(R_V4, R_V4, R_V5)
    a.shli(R_V2, R_V2, 1)
    a.shri(R_V5, R_V1, 31)
    a.or_(R_V2, R_V2, R_V5)
    a.shli(R_V1, R_V1, 1)
    a.shri(R_V5, R_V0, 31)
    a.or_(R_V1, R_V1, R_V5)
    a.shli(R_V0, R_V0, 1)
    e.br_if(R_V4, "<u", Reg(R_V3), "iu96_nx")
    a.sub(R_V4, R_V4, R_V3)
    a.ori(R_V0, R_V0, 1)
    a.label("iu96_nx")
    a.addi(R_A0, R_A0, -1)
    e.br_if(R_A0, "!=", 0, "iu96_lp")
    a.ret()

    # io_mul64x32(R_A0 = lo, R_A1 = hi, R_A2 = m) -> R_V0 = w0, R_V1 = w1, R_V2 = w2 (96-bit)
    a.label("io_mul64x32")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    a.mov(R_M0, R_A1)
    a.mov(R_M1, R_A2)
    a.mov(R_A1, R_A2)
    e.call("io_umul32")                # lo * m -> p0, c0
    a.mov(R_M2, R_V0)
    a.mov(R_M3, R_V1)
    a.mov(R_A0, R_M0)
    a.mov(R_A1, R_M1)
    e.call("io_umul32")                # hi * m -> p1, c1
    a.add(R_V4, R_M3, R_V0)            # w1 = c0 + p1
    a.mov(R_V2, R_V1)                  # w2 = c1 (+ carry)
    e.br_if(R_V4, ">=u", Reg(R_V0), "im64_nc")
    a.addi(R_V2, R_V2, 1)
    a.label("im64_nc")
    a.mov(R_V0, R_M2)
    a.mov(R_V1, R_V4)
    e.leave(R_M0, R_M1, R_M2, R_M3)


# =============================================================================
# ESP 53C96 (quadra.py class ESP) + scsi-hd target (quadra_scsi.py)
# =============================================================================

ESP_TCLO, ESP_TCMID, ESP_FIFO, ESP_CMD, ESP_RSTAT, ESP_RINTR, ESP_RSEQ, ESP_RFLAGS = range(8)
ESP_CFG1, ESP_RRES1, ESP_RRES2, ESP_CFG2, ESP_CFG3, ESP_RES3, ESP_TCHI, ESP_RES4 = range(8, 16)
ESP_WBUSID = 4
CMD_DMA = 0x80
CMD_TI, CMD_ICCS, CMD_PAD = 0x10, 0x11, 0x18
CMD_SEL, CMD_SELATN, CMD_SELATNS = 0x41, 0x42, 0x43
STAT_DO, STAT_DI, STAT_CD, STAT_ST, STAT_MO, STAT_MI = 0, 1, 2, 3, 6, 7
STAT_TC = 0x10
STAT_INT = 0x80
INTR_FC, INTR_BS, INTR_DC, INTR_IL, INTR_RST = 0x08, 0x10, 0x20, 0x40, 0x80
SEQ_MO, SEQ_CD = 0x1, 0x4
TCHI_FAS100A = 0x4

# request kinds
K_INVOP, K_INVFIELD, K_UA, K_TARGET, K_DMA, K_EMUL = 1, 2, 3, 4, 5, 6
XFER_NONE, XFER_FROM_DEV, XFER_TO_DEV = 0, 1, 2
GOOD, CHECK_CONDITION = 0, 2
EBUF_BYTES = 1024                      # physically stored part of the emulated-data buffer
DMA_CHUNK_SECTORS = 256                # SCSI_DMA_BUF_SIZE / 512


def _sense(key: int, asc: int, ascq: int) -> int:
    return (key << 16) | (asc << 8) | ascq


SENSE_NO = 0
SENSE_INVALID_OPCODE = _sense(5, 0x20, 0)
SENSE_LBA_OUT_OF_RANGE = _sense(5, 0x21, 0)
SENSE_INVALID_FIELD = _sense(5, 0x24, 0)
SENSE_INVALID_PARAM = _sense(5, 0x26, 0)
SENSE_INVALID_PARAM_LEN = _sense(5, 0x1A, 0)
SENSE_LUN_NOT_SUPPORTED = _sense(5, 0x25, 0)
SENSE_SAVING_PARAMS = _sense(5, 0x39, 0)
SENSE_LUN_NOT_READY = _sense(2, 0x04, 0x03)
SENSE_RESET = _sense(6, 0x29, 0)


def _scsi_opcode_table() -> dict[int, int]:
    """Per-opcode descriptor: bits 0-3 xfer rule, bit 4 TO_DEV, bit 5 DMA reqops, bit 6 ATA."""
    import quadra_scsi as s

    R_DEFAULT, R_ZERO, R_VERIFY, R_WSAME, R_C8, R_C6, R_RW6, R_BLOCK, R_FORMAT, R_INQ, R_24, \
        R_PRO, R_SVT, R_ATA12, R_ATA16 = range(15)
    rule: dict[int, int] = {}
    for op in s._XFER_ZERO_OPCODES:
        rule[op] = R_ZERO
    for op in (s.VERIFY_10, s.VERIFY_12, s.VERIFY_16):
        rule[op] = R_VERIFY
    for op in (s.WRITE_SAME_10, s.WRITE_SAME_16):
        rule[op] = R_WSAME
    rule[s.READ_CAPACITY_10] = R_C8
    rule[s.READ_BLOCK_LIMITS] = R_C6
    rule[s.SEND_VOLUME_TAG] = R_SVT
    for op in (s.WRITE_6, s.READ_6, s.READ_REVERSE):
        rule[op] = R_RW6
    for op in s._XFER_BLOCK_OPCODES:
        rule[op] = R_BLOCK
    rule[s.FORMAT_UNIT] = R_FORMAT
    for op in (s.INQUIRY, s.RECEIVE_DIAGNOSTIC, s.SEND_DIAGNOSTIC):
        rule[op] = R_INQ
    for op in (s.READ_CD, s.READ_BUFFER, s.WRITE_BUFFER, s.SEND_CUE_SHEET):
        rule[op] = R_24
    rule[s.PERSISTENT_RESERVE_OUT] = R_PRO
    rule[s.ATA_PASSTHROUGH_12] = R_ATA12
    rule[s.ATA_PASSTHROUGH_16] = R_ATA16
    # elif-chain order of scsi_req_xfer: ZERO first, then VERIFY, MODE_SENSE (default), ...
    for op in s._XFER_ZERO_OPCODES:
        rule[op] = R_ZERO
    tbl: dict[int, int] = {}
    dma_ops = s._DMA_READ_OPS | s._DMA_WRITE_OPS
    for op in range(256):
        v = rule.get(op, R_DEFAULT)
        if op in s._XFER_TO_DEV_OPCODES:
            v |= 0x10
        if op in dma_ops:
            v |= 0x20
        if op in (s.ATA_PASSTHROUGH_12, s.ATA_PASSTHROUGH_16):
            v |= 0x40
        if v:
            tbl[op] = v
    return tbl


def _vpd_templates() -> dict[int, bytes]:
    """INQUIRY EVPD pages exactly as the Python scsi-hd builds them (q800 defaults)."""
    import quadra_scsi as s

    disk = s.SCSIHardDisk(bytearray(512 * 64))
    bus = s.SCSIBus(None)
    bus.attach(disk, 0)
    disk.reset()
    out = {}
    for page in (0x00, 0x80, 0x83, 0xB0, 0xB1, 0xB2):
        req = s.DiskEmulateReq(disk, 0, 0, None)
        cmd = s.SCSICommand()
        cmd.buf[:6] = bytes((0x12, 1, page, 0, 0xFF, 0))
        req.cmd = cmd
        buf = bytearray(4096)
        n = disk._emulate_vpd_page(req, buf)
        if n >= 0:
            out[page] = bytes(buf[:max(n, 0x40 if page == 0xB1 else n)])
    return out


def _std_inquiry_template() -> bytes:
    import quadra_scsi as s

    disk = s.SCSIHardDisk(bytearray(512 * 64))
    bus = s.SCSIBus(None)
    bus.attach(disk, 0)
    disk.reset()
    req = s.DiskEmulateReq(disk, 0, 0, None)
    cmd = s.SCSICommand()
    cmd.buf[:6] = bytes((0x12, 0, 0, 0, 36, 0))
    cmd.xfer = 36
    req.cmd = cmd
    buf = bytearray(4096)
    disk._emulate_inquiry(req, buf)
    return bytes(buf[:36])


def _emit_fill_ebuf(e: E, data: bytes, base_off: int = 0) -> None:
    """Store constant bytes into the (zeroed) EBUF at base_off (word aligned)."""
    a = e.a
    assert base_off % 4 == 0
    padded = data + bytes((-len(data)) % 4)
    for i in range(0, len(padded), 4):
        w = int.from_bytes(padded[i:i + 4], "little")
        if w:
            e.li(R_V0, w)
            a.movl(R_TMP, e.L["ebuf"] + base_off + i)
            a.st32_cms(R_TMP, R_V0)


def emit_esp(e: E) -> None:
    a = e.a
    L = e.L

    def rr(d: int, i: int) -> None:
        e.ld(d, "esp_rregs", i)

    def rr_st(i: int, v: int) -> None:
        e.st("esp_rregs", v, i)

    def rr_or(i: int, mask: int, t: int = R_V0) -> None:
        rr(t, i)
        e.ori(t, t, mask)
        rr_st(i, t)

    def rr_sti(i: int, imm: int) -> None:
        e.sti("esp_rregs", imm, i)

    def set_phase(p: int) -> None:
        rr(R_V0, ESP_RSTAT)
        a.andi(R_V0, R_V0, 0xF8 - 0x100)
        if p:
            a.ori(R_V0, R_V0, p)
        rr_st(ESP_RSTAT, R_V0)

    def phase(d: int) -> None:
        rr(d, ESP_RSTAT)
        a.andi(d, d, 7)

    # ------------------------------------------------------------------ IRQ / DRQ
    a.label("esp_raise_irq")
    rr(R_V0, ESP_RSTAT)
    e.br_bits(R_V0, STAT_INT, "eri_ret")
    e.ori(R_V0, R_V0, STAT_INT)
    rr_st(ESP_RSTAT, R_V0)
    if getattr(a, "JIT", False):
        e.enter()
        e.call("rec_irq")
        e.li(R_A0, VIA2_IN_SCSI)
        e.li(R_A1, 1)
        e.call("via2_set_in")
        e.leave()
    else:
        e.li(R_A0, VIA2_IN_SCSI)
        e.li(R_A1, 1)
        a.br("via2_set_in")
    a.label("eri_ret")
    a.ret()

    a.label("esp_lower_irq")
    rr(R_V0, ESP_RSTAT)
    e.br_bits(R_V0, STAT_INT, "eli_ret", set_=False)
    a.andi(R_V0, R_V0, 0x7F)
    rr_st(ESP_RSTAT, R_V0)
    e.li(R_A0, VIA2_IN_SCSI)
    e.li(R_A1, 0)
    a.br("via2_set_in")
    a.label("eli_ret")
    a.ret()

    a.label("esp_raise_drq")
    e.ld(R_V0, "esp_drq_state")
    e.br_if(R_V0, "!=", 0, "erd_ret")
    e.sti("esp_drq_state", 1)
    e.li(R_A0, VIA2_IN_SCSI_DATA)
    e.li(R_A1, 1)
    a.br("via2_set_in")
    a.label("erd_ret")
    a.ret()

    a.label("esp_lower_drq")
    e.ld(R_V0, "esp_drq_state")
    e.br_if(R_V0, "==", 0, "eld_ret")
    e.sti("esp_drq_state", 0)
    e.li(R_A0, VIA2_IN_SCSI_DATA)
    e.li(R_A1, 0)
    a.br("via2_set_in")
    a.label("eld_ret")
    a.ret()

    # esp_update_drq: phases MO/CD/DO -> to_device, DI/ST/MI -> from device, else nothing
    a.label("esp_update_drq")
    phase(R_V1)
    e.li(R_V2, 1)
    a.sll(R_V2, R_V2, R_V1)
    e.ld(R_V3, "esp_dma")
    e.ld(R_V4, "esp_fifo_num")
    e.br_bits(R_V2, 0x45, "eud_to")
    e.br_bits(R_V2, 0x8A, "eud_ret", set_=False)
    e.br_if(R_V3, "==", 0, "esp_lower_drq")
    e.br_if(R_V4, "<u", 2, "esp_lower_drq")
    a.br("esp_raise_drq")
    a.label("eud_to")
    e.br_if(R_V3, "==", 0, "esp_lower_drq")
    e.br_if(R_V4, ">u", 14, "esp_lower_drq")      # num_free < 2
    a.br("esp_raise_drq")
    a.label("eud_ret")
    a.ret()

    # ------------------------------------------------------------------ FIFO
    # esp_fifo_push_raw(R_A0 = byte): push if not full (no DRQ update); clobbers V0..V2
    a.label("esp_fifo_push_raw")
    e.ld(R_V1, "esp_fifo_num")
    e.br_if(R_V1, ">=u", 16, "efpr_ret")
    e.ld(R_V0, "esp_fifo_head")
    a.add(R_V2, R_V0, R_V1)
    a.andi(R_V2, R_V2, 15)
    a.andl(R_V0, R_A0, 0xFF)
    e.stx("esp_fifo", R_V2, R_V0)
    a.addi(R_V1, R_V1, 1)
    e.st("esp_fifo_num", R_V1)
    a.label("efpr_ret")
    a.ret()

    # esp_fifo_push(R_A0): fifo_push = push + update_drq
    a.label("esp_fifo_push")
    e.enter()
    e.call("esp_fifo_push_raw")
    e.call("esp_update_drq")
    e.leave()

    # esp_fifo_pop_raw -> R_V0 (0 if empty), no DRQ update; clobbers V0..V2
    a.label("esp_fifo_pop_raw")
    e.ld(R_V1, "esp_fifo_num")
    e.li(R_V0, 0)
    e.br_if(R_V1, "==", 0, "efpo_ret")
    e.ld(R_V2, "esp_fifo_head")
    e.ldx(R_V0, "esp_fifo", R_V2)
    a.addi(R_V2, R_V2, 1)
    a.andi(R_V2, R_V2, 15)
    e.st("esp_fifo_head", R_V2)
    a.addi(R_V1, R_V1, -1)
    e.st("esp_fifo_num", R_V1)
    a.label("efpo_ret")
    a.ret()

    # esp_fifo_pop -> R_V0 (fifo_pop: pop + update_drq)
    a.label("esp_fifo_pop")
    e.enter(R_M0)
    e.call("esp_fifo_pop_raw")
    a.mov(R_M0, R_V0)
    e.call("esp_update_drq")
    a.mov(R_V0, R_M0)
    e.leave(R_M0)

    # esp_fifo_to_cmd(R_A0 = max bytes to pop) -> R_V0 = n pushed into cmdfifo
    #   buf = fifo_pop_buf(maxlen); n = min(cmdfifo free, len(buf)); cmdfifo.push_all(buf, n)
    a.label("esp_fifo_to_cmd")
    e.enter(R_M0, R_M1, R_M2)
    e.ld(R_V1, "esp_fifo_num")
    e.br_if(R_A0, "<=u", Reg(R_V1), "eftc_n")
    a.mov(R_A0, R_V1)
    a.label("eftc_n")
    a.mov(R_M0, R_A0)                  # popped count
    e.addi(R_M1, 63, 0)                # pushed count
    a.label("eftc_lp")
    e.br_if(R_M0, "==", 0, "eftc_done")
    e.call("esp_fifo_pop_raw")
    a.addi(R_M0, R_M0, -1)
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, ">=u", 32, "eftc_lp")
    e.ld(R_V2, "esp_cfifo_head")
    a.add(R_V2, R_V2, R_V1)
    a.andi(R_V2, R_V2, 31)
    e.stx("esp_cfifo", R_V2, R_V0)
    a.addi(R_V1, R_V1, 1)
    e.st("esp_cfifo_num", R_V1)
    a.addi(R_M1, R_M1, 1)
    a.br("eftc_lp")
    a.label("eftc_done")
    e.call("esp_update_drq")
    a.mov(R_V0, R_M1)
    e.leave(R_M0, R_M1, R_M2)

    # ------------------------------------------------------------------ TC
    a.label("esp_get_tc")              # -> R_V0
    rr(R_V0, ESP_TCLO)
    rr(R_V1, ESP_TCMID)
    rr(R_V2, ESP_TCHI)
    a.shli(R_V1, R_V1, 8)
    a.shli(R_V2, R_V2, 16)
    a.or_(R_V0, R_V0, R_V1)
    a.or_(R_V0, R_V0, R_V2)
    a.ret()

    a.label("esp_get_stc")             # -> R_V0
    e.ld(R_V0, "esp_wregs", ESP_TCLO)
    e.ld(R_V1, "esp_wregs", ESP_TCMID)
    e.ld(R_V2, "esp_wregs", ESP_TCHI)
    a.shli(R_V1, R_V1, 8)
    a.shli(R_V2, R_V2, 16)
    a.or_(R_V0, R_V0, R_V1)
    a.or_(R_V0, R_V0, R_V2)
    a.ret()

    # esp_set_tc(R_A0 = dmalen) ; clobbers V0..V3
    a.label("esp_set_tc")
    rr(R_V3, ESP_TCLO)
    rr(R_V1, ESP_TCMID)
    rr(R_V2, ESP_TCHI)
    a.or_(R_V3, R_V3, R_V1)
    a.or_(R_V3, R_V3, R_V2)            # old_tc != 0 ?
    a.andl(R_V0, R_A0, 0xFF)
    rr_st(ESP_TCLO, R_V0)
    a.shri(R_V0, R_A0, 8)
    a.andl(R_V0, R_V0, 0xFF)
    rr_st(ESP_TCMID, R_V0)
    a.shri(R_V0, R_A0, 16)
    a.andl(R_V0, R_V0, 0xFF)
    rr_st(ESP_TCHI, R_V0)
    e.br_if(R_V3, "==", 0, "estc_ret")
    a.andl(R_V0, R_A0, 0xFFFFFF)
    e.br_if(R_V0, "!=", 0, "estc_ret")
    rr_or(ESP_RSTAT, STAT_TC)
    a.label("estc_ret")
    a.ret()

    # esp_dma_ti_check: if tc == 0 and fifo < 2: rintr |= BS; raise_irq
    a.label("esp_dma_ti_check")
    e.enter()
    e.call("esp_get_tc")
    e.br_if(R_V0, "!=", 0, "edtc_ret")
    e.ld(R_V0, "esp_fifo_num")
    e.br_if(R_V0, ">=u", 2, "edtc_ret")
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.label("edtc_ret")
    e.leave()

    # ------------------------------------------------------------------ selection
    # esp_select -> R_V0 = 0 (target present) / -1
    a.label("esp_select")
    e.enter(R_M0)
    e.ld(R_M0, "esp_wregs", ESP_WBUSID)
    a.andi(R_M0, R_M0, 7)
    e.sti("esp_ti_size", 0)
    rr_sti(ESP_RSEQ, 0)
    e.ld(R_V0, "esp_cur_req")
    e.br_if(R_V0, "==", 0, "esel_nocancel")
    e.call("scsi_req_cancel")
    a.label("esel_nocancel")
    e.ld(R_V0, "dev_present")
    e.br_if(R_M0, "==", 0, "esel_t0")
    e.li(R_V0, 0)
    a.label("esel_t0")
    e.st("esp_cur_dev", R_V0)
    e.br_if(R_V0, "!=", 0, "esel_ok")
    rr_sti(ESP_RSTAT, 0)
    e.sti("esp_asc_mode", 0)
    rr_sti(ESP_RINTR, INTR_DC)
    e.call("esp_raise_irq")
    e.li(R_V0, -1)
    e.leave(R_M0)
    a.label("esel_ok")
    e.sti("esp_asc_mode", 1)
    e.li(R_V0, 0)
    e.leave(R_M0)

    # esp_do_command_phase
    a.label("esp_do_command_phase")
    e.enter(R_M0, R_M1)
    e.ld(R_M0, "esp_cfifo_num")
    e.br_if(R_M0, "==", 0, "edcp_ret")
    e.ld(R_V0, "esp_cur_dev")
    e.br_if(R_V0, "==", 0, "edcp_ret")
    # buf = cmdfifo.pop_buf(cmdlen) -> rq_cmd[0..15] (bytes past 16 are never parsed)
    e.ld(R_V1, "esp_cfifo_head")
    e.addi(R_M1, 63, 0)
    a.label("edcp_cp")
    e.br_if(R_M1, ">=u", Reg(R_M0), "edcp_cp_done")
    a.add(R_V2, R_V1, R_M1)
    a.andi(R_V2, R_V2, 31)
    e.ldx(R_V3, "esp_cfifo", R_V2)
    e.br_if(R_M1, ">=u", 16, "edcp_cp_skip")
    e.stx("rq_cmd", R_M1, R_V3)
    a.label("edcp_cp_skip")
    a.addi(R_M1, R_M1, 1)
    a.br("edcp_cp")
    a.label("edcp_cp_done")
    e.sti("esp_cfifo_num", 0)
    a.add(R_V1, R_V1, R_M0)
    a.andi(R_V1, R_V1, 31)
    e.st("esp_cfifo_head", R_V1)
    # current_req = req_new(...); datalen = enqueue()
    e.sti("esp_cur_req", 1)
    a.mov(R_A0, R_M0)
    e.call("scsi_new_enqueue")
    a.mov(R_M1, R_V0)
    e.st("esp_ti_size", R_M1)
    e.sti("esp_cfifo_num", 0)
    e.sti("esp_cfifo_head", 0)
    e.sti("esp_data_ready", 0)
    e.br_if(R_M1, "==", 0, "edcp_ret")
    e.br_if(R_M1, "<", 0, "edcp_do")
    set_phase(STAT_DI)
    a.br("edcp_cont")
    a.label("edcp_do")
    set_phase(STAT_DO)
    a.label("edcp_cont")
    e.call("scsi_req_continue")
    a.label("edcp_ret")
    e.leave(R_M0, R_M1)

    # esp_do_message_phase
    a.label("esp_do_message_phase")
    e.ld(R_V0, "esp_cdb_off")
    e.br_if(R_V0, "==", 0, "edmp_2")
    e.ld(R_V1, "esp_cfifo_num")
    e.li(R_V3, 0)
    e.br_if(R_V1, "==", 0, "edmp_msg")
    e.ld(R_V2, "esp_cfifo_head")
    e.ldx(R_V3, "esp_cfifo", R_V2)
    a.addi(R_V2, R_V2, 1)
    a.andi(R_V2, R_V2, 31)
    e.st("esp_cfifo_head", R_V2)
    a.addi(R_V1, R_V1, -1)
    e.st("esp_cfifo_num", R_V1)
    a.label("edmp_msg")
    a.andi(R_V3, R_V3, 7)
    e.st("esp_lun", R_V3)
    a.addi(R_V0, R_V0, -1)
    e.st("esp_cdb_off", R_V0)
    a.label("edmp_2")
    e.ld(R_V0, "esp_cdb_off")
    e.br_if(R_V0, "==", 0, "edmp_ret")
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V0, "<=u", Reg(R_V1), "edmp_drop")
    a.mov(R_V0, R_V1)
    a.label("edmp_drop")
    e.ld(R_V2, "esp_cfifo_head")
    a.add(R_V2, R_V2, R_V0)
    a.andi(R_V2, R_V2, 31)
    e.st("esp_cfifo_head", R_V2)
    a.sub(R_V1, R_V1, R_V0)
    e.st("esp_cfifo_num", R_V1)
    e.sti("esp_cdb_off", 0)
    a.label("edmp_ret")
    a.ret()

    a.label("esp_do_cmd")
    e.enter()
    e.call("esp_do_message_phase")
    e.call("esp_do_command_phase")
    e.leave()

    # esp_run_xfer: dma ? do_dma : do_nodma
    a.label("esp_run_xfer")
    e.ld(R_V0, "esp_dma")
    e.br_if(R_V0, "!=", 0, "esp_do_dma")
    a.br("esp_do_nodma")

    for name, ph, zero_cdb in (("esp_handle_satn", STAT_MO, False),
                               ("esp_handle_s_without_atn", STAT_CD, True),
                               ("esp_handle_satn_stop", STAT_MO, True)):
        a.label(name)
        e.enter()
        e.call("esp_select")
        sk = e.uid("hs")
        e.br_if(R_V0, "<", 0, sk)
        set_phase(ph)
        if zero_cdb:
            e.sti("esp_cdb_off", 0)
        e.call("esp_run_xfer")
        a.label(sk)
        e.leave()

    # esp_cdb_ready -> R_V0 (bool)
    a.label("esp_cdb_ready")
    e.ld(R_V1, "esp_cfifo_num")
    e.li(R_V0, 0)
    e.br_if(R_V1, "==", 0, "ecr_ret")
    e.ld(R_V2, "esp_cfifo_head")
    e.li(R_V3, 32)
    a.sub(R_V3, R_V3, R_V2)            # contiguous = min(n, 32 - head)
    e.br_if(R_V3, "<=u", Reg(R_V1), "ecr_c")
    a.mov(R_V3, R_V1)
    a.label("ecr_c")
    e.ld(R_V4, "esp_cdb_off")
    a.addi(R_V5, R_V4, 1)              # limit
    e.br_if(R_V3, "<u", Reg(R_V5), "ecr_ret")
    a.add(R_V2, R_V2, R_V4)
    a.andi(R_V2, R_V2, 31)
    e.ldx(R_V4, "esp_cfifo", R_V2)
    a.shri(R_V4, R_V4, 5)              # group
    e.li(R_V5, 6)
    e.br_if(R_V4, "==", 0, "ecr_len")
    e.li(R_V5, 10)
    e.br_if(R_V4, "==", 1, "ecr_len")
    e.br_if(R_V4, "==", 2, "ecr_len")
    e.li(R_V5, 16)
    e.br_if(R_V4, "==", 4, "ecr_len")
    e.li(R_V5, 12)
    e.br_if(R_V4, "!=", 5, "ecr_ret")
    a.label("ecr_len")
    e.br_if(R_V1, "<u", Reg(R_V5), "ecr_ret")
    e.li(R_V0, 1)
    a.label("ecr_ret")
    a.ret()

    # ------------------------------------------------------------------ async buffer <-> FIFO
    # esp_async_to_fifo(R_A0 = n): fifo_push_buf(async_buf[async_off:+n]); async_off += n;
    #   async_len -= n; ti_size -= n   (DI phase)
    a.label("esp_async_to_fifo")
    e.enter(R_M0, R_M1, R_M2)
    a.mov(R_M0, R_A0)
    e.ld(R_M1, "esp_async_off")
    e.addi(R_M2, 63, 0)
    a.label("eatf_lp")
    e.br_if(R_M2, ">=u", Reg(R_M0), "eatf_done")
    a.add(R_A0, R_M1, R_M2)
    e.call("async_get_byte")
    a.mov(R_A0, R_V0)
    e.call("esp_fifo_push_raw")
    a.addi(R_M2, R_M2, 1)
    a.br("eatf_lp")
    a.label("eatf_done")
    e.call("esp_update_drq")
    a.add(R_M1, R_M1, R_M0)
    e.st("esp_async_off", R_M1)
    e.ld(R_V0, "esp_async_len")
    a.sub(R_V0, R_V0, R_M0)
    e.st("esp_async_len", R_V0)
    e.ld(R_V0, "esp_ti_size")
    a.sub(R_V0, R_V0, R_M0)
    e.st("esp_ti_size", R_V0)
    e.leave(R_M0, R_M1, R_M2)

    # esp_fifo_to_async(R_A0 = n, R_A1 = pad (1 = write zeros, no FIFO access)):
    #   async_buf[async_off:+n] = fifo_pop_buf(n) / zeros; async_off += n; async_len -= n;
    #   ti_size += n   (DO phase)
    a.label("esp_fifo_to_async")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    a.mov(R_M0, R_A0)
    a.mov(R_M3, R_A1)
    e.ld(R_M1, "esp_async_off")
    e.addi(R_M2, 63, 0)
    a.label("efta_lp")
    e.br_if(R_M2, ">=u", Reg(R_M0), "efta_done")
    e.li(R_V0, 0)
    e.br_if(R_M3, "!=", 0, "efta_put")
    e.call("esp_fifo_pop_raw")
    a.label("efta_put")
    a.mov(R_A1, R_V0)
    a.add(R_A0, R_M1, R_M2)
    e.call("async_put_byte")
    a.addi(R_M2, R_M2, 1)
    a.br("efta_lp")
    a.label("efta_done")
    e.br_if(R_M3, "!=", 0, "efta_nodrq")
    e.call("esp_update_drq")
    a.label("efta_nodrq")
    a.add(R_M1, R_M1, R_M0)
    e.st("esp_async_off", R_M1)
    e.ld(R_V0, "esp_async_len")
    a.sub(R_V0, R_V0, R_M0)
    e.st("esp_async_len", R_V0)
    e.ld(R_V0, "esp_ti_size")
    a.add(R_V0, R_V0, R_M0)
    e.st("esp_ti_size", R_V0)
    e.leave(R_M0, R_M1, R_M2, R_M3)

    def min_reg(d: int, x: int) -> None:
        """d = min(d, x) unsigned."""
        sk = e.uid("mn")
        e.br_if(d, "<=u", Reg(x), sk)
        a.mov(d, x)
        a.label(sk)

    # ------------------------------------------------------------------ esp_do_dma
    a.label("esp_do_dma")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    e.call("esp_get_tc")
    a.mov(R_M2, R_V0)                  # length
    rr(R_M0, ESP_CMD)
    phase(R_M1)
    e.br_if(R_M1, "==", STAT_MO, "edd_mo")
    e.br_if(R_M1, "==", STAT_CD, "edd_cd")
    e.br_if(R_M1, "==", STAT_DO, "edd_do")
    e.br_if(R_M1, "==", STAT_DI, "edd_di")
    e.br_if(R_M1, "==", STAT_ST, "edd_st")
    e.br_if(R_M1, "==", STAT_MI, "edd_mi")
    a.label("edd_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3)

    a.label("edd_mo")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    e.ld(R_V1, "esp_cdb_off")
    a.add(R_V1, R_V1, R_V0)
    e.st("esp_cdb_off", R_V1)
    e.br_if(R_M0, "==", CMD_SELATN | CMD_DMA, "edd_mo_satn")
    e.br_if(R_M0, "==", CMD_SELATNS | CMD_DMA, "edd_mo_satns")
    e.br_if(R_M0, "!=", CMD_TI | CMD_DMA, "edd_ret")
    e.call("esp_get_tc")
    e.br_if(R_V0, "!=", 0, "edd_ret")
    set_phase(STAT_CD)
    rr_sti(ESP_CMD, 0)
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.br("edd_ret")
    a.label("edd_mo_satn")
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, "==", 0, "edd_ret")
    set_phase(STAT_CD)
    rr_sti(ESP_RSEQ, SEQ_CD)
    e.sti("esp_cdb_off", 1)
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, "<=u", 1, "edd_ret")
    e.call("esp_do_dma")
    a.br("edd_ret")
    a.label("edd_mo_satns")
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, "!=", 1, "edd_ret")
    rr_sti(ESP_RSEQ, SEQ_MO)
    e.sti("esp_cdb_off", 1)
    rr_or(ESP_RINTR, INTR_BS | INTR_FC)
    e.call("esp_raise_irq")
    a.br("edd_ret")

    a.label("edd_cd")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    e.sti("esp_ti_size", 0)
    e.call("esp_get_tc")
    e.br_if(R_V0, "!=", 0, "edd_ret")
    e.call("esp_do_cmd")
    a.br("edd_ret")

    a.label("edd_do")
    e.ld(R_V0, "esp_cur_req")
    e.br_if(R_V0, "==", 0, "edd_ret")
    e.ld(R_M3, "esp_async_len")
    e.br_if(R_M3, "!=", 0, "edd_do_go")
    e.call("esp_get_tc")
    e.br_if(R_V0, "!=", 0, "edd_ret")
    a.label("edd_do_go")
    e.br_if(R_M0, "==", CMD_TI | CMD_DMA, "edd_do_ti")
    e.br_if(R_M0, "!=", CMD_PAD | CMD_DMA, "edd_do_chk")
    # PAD: n = min(async_len, 16, fifo free)
    e.ld(R_V1, "esp_fifo_num")
    e.li(R_A0, 16)
    a.sub(R_V1, R_A0, R_V1)
    min_reg(R_A0, R_M3)
    min_reg(R_A0, R_V1)
    e.li(R_A1, 1)
    e.call("esp_fifo_to_async")
    a.br("edd_do_chk")
    a.label("edd_do_ti")
    e.ld(R_V1, "esp_fifo_num")
    e.li(R_A0, 16)
    min_reg(R_A0, R_M3)
    min_reg(R_A0, R_V1)
    e.li(R_A1, 0)
    e.call("esp_fifo_to_async")
    a.label("edd_do_chk")
    e.ld(R_V0, "esp_async_len")
    e.br_if(R_V0, "!=", 0, "edd_tic")
    e.ld(R_V0, "esp_fifo_num")
    e.br_if(R_V0, ">=u", 2, "edd_tic")
    e.call("scsi_req_continue")
    a.br("edd_ret")
    a.label("edd_tic")
    e.call("esp_dma_ti_check")
    a.br("edd_ret")

    a.label("edd_di")
    e.ld(R_V0, "esp_cur_req")
    e.br_if(R_V0, "==", 0, "edd_ret")
    e.ld(R_M3, "esp_async_len")
    e.br_if(R_M3, "!=", 0, "edd_di_go")
    e.br_if(R_M2, "!=", 0, "edd_ret")          # async_len == 0 and tc != 0 (tc == length here)
    a.label("edd_di_go")
    min_reg(R_M2, R_M3)                        # length = min(tc, async_len)
    e.ld(R_V1, "esp_fifo_num")
    e.li(R_V2, 16)
    a.sub(R_V2, R_V2, R_V1)
    a.mov(R_A0, R_M2)
    min_reg(R_A0, R_V2)                        # n = min(length, fifo free)
    e.br_if(R_M0, "==", CMD_TI | CMD_DMA, "edd_di_ti")
    e.br_if(R_M0, "!=", CMD_PAD | CMD_DMA, "edd_di_chk")
    a.mov(R_M3, R_A0)
    e.ld(R_V0, "esp_async_off")
    a.add(R_V0, R_V0, R_M3)
    e.st("esp_async_off", R_V0)
    e.ld(R_V0, "esp_async_len")
    a.sub(R_V0, R_V0, R_M3)
    e.st("esp_async_len", R_V0)
    e.ld(R_V0, "esp_ti_size")
    a.sub(R_V0, R_V0, R_M3)
    e.st("esp_ti_size", R_V0)
    a.br("edd_di_tc")
    a.label("edd_di_ti")
    a.mov(R_M3, R_A0)
    e.call("esp_async_to_fifo")
    a.label("edd_di_tc")
    e.call("esp_get_tc")
    a.sub(R_A0, R_V0, R_M3)
    e.call("esp_set_tc")
    a.label("edd_di_chk")
    e.ld(R_V0, "esp_async_len")
    e.br_if(R_V0, "!=", 0, "edd_tic")
    e.ld(R_V1, "esp_ti_size")
    e.br_if(R_V1, "!=", 0, "edd_di_c2")
    e.call("esp_get_tc")
    e.br_if(R_V0, "==", 0, "edd_di_c2")
    e.call("scsi_req_continue")
    a.br("edd_ret")
    a.label("edd_di_c2")
    e.ld(R_V0, "esp_fifo_num")
    e.br_if(R_V0, ">=u", 2, "edd_tic")
    e.call("scsi_req_continue")
    a.br("edd_ret")

    a.label("edd_st")
    e.br_if(R_M0, "==", CMD_ICCS | CMD_DMA, "edd_st_iccs")
    e.ld(R_V0, "esp_fifo_num")
    e.br_if(R_V0, ">=u", 2, "edd_ret")
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.br("edd_ret")
    a.label("edd_st_iccs")
    e.br_if(R_M2, "==", 0, "edd_ret")
    e.ld(R_A0, "esp_status")
    e.call("esp_fifo_push")
    e.call("esp_get_tc")
    a.addi(R_A0, R_V0, -1)
    e.call("esp_set_tc")
    set_phase(STAT_MI)
    e.call("esp_get_tc")
    e.br_if(R_V0, "==", 0, "edd_ret")
    e.call("esp_do_dma")
    a.br("edd_ret")

    a.label("edd_mi")
    e.br_if(R_M0, "!=", CMD_ICCS | CMD_DMA, "edd_ret")
    e.br_if(R_M2, "==", 0, "edd_ret")
    e.li(R_A0, 0)
    e.call("esp_fifo_push")
    e.call("esp_get_tc")
    a.addi(R_A0, R_V0, -1)
    e.call("esp_set_tc")
    rr_or(ESP_RINTR, INTR_FC)
    e.call("esp_raise_irq")
    a.br("edd_ret")

    # ------------------------------------------------------------------ esp_do_nodma
    a.label("esp_do_nodma")
    e.enter(R_M0, R_M1)
    rr(R_M0, ESP_CMD)
    phase(R_M1)
    e.br_if(R_M1, "==", STAT_MO, "edn_mo")
    e.br_if(R_M1, "==", STAT_CD, "edn_cd")
    e.br_if(R_M1, "==", STAT_DI, "edn_di")
    e.br_if(R_M1, "==", STAT_ST, "edn_st")
    e.br_if(R_M1, "==", STAT_MI, "edn_mi")
    a.label("edn_ret")
    e.leave(R_M0, R_M1)

    a.label("edn_mo")
    e.br_if(R_M0, "==", CMD_SELATN, "edn_mo_satn")
    e.br_if(R_M0, "==", CMD_SELATNS, "edn_mo_satns")
    e.br_if(R_M0, "!=", CMD_TI, "edn_ret")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    e.ld(R_V0, "esp_cfifo_num")
    e.st("esp_cdb_off", R_V0)
    set_phase(STAT_CD)
    rr_sti(ESP_CMD, 0)
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.br("edn_ret")
    a.label("edn_mo_satn")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, "==", 0, "edn_ret")
    set_phase(STAT_CD)
    rr_sti(ESP_RSEQ, SEQ_CD)
    e.sti("esp_cdb_off", 1)
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, "<=u", 1, "edn_ret")
    e.call("esp_do_nodma")
    a.br("edn_ret")
    a.label("edn_mo_satns")
    e.li(R_A0, 1)
    e.call("esp_fifo_to_cmd")
    e.ld(R_V1, "esp_cfifo_num")
    e.br_if(R_V1, "==", 0, "edn_ret")
    rr_sti(ESP_RSEQ, SEQ_MO)
    e.sti("esp_cdb_off", 1)
    rr_or(ESP_RINTR, INTR_BS | INTR_FC)
    e.call("esp_raise_irq")
    a.br("edn_ret")

    a.label("edn_cd")
    e.br_if(R_M0, "==", CMD_TI, "edn_cd_ti")
    e.br_if(R_M0, "==", CMD_SEL | CMD_DMA, "edn_cd_seldma")
    e.br_if(R_M0, "==", CMD_SELATN | CMD_DMA, "edn_cd_seldma")
    e.br_if(R_M0, "==", CMD_SEL, "edn_cd_sel")
    e.br_if(R_M0, "!=", CMD_SELATN, "edn_ret")
    a.label("edn_cd_sel")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    e.call("esp_do_cmd")
    a.br("edn_ret")
    a.label("edn_cd_seldma")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    e.call("esp_cdb_ready")
    e.br_if(R_V0, "==", 0, "edn_ret")
    e.call("esp_do_cmd")
    a.br("edn_ret")
    a.label("edn_cd_ti")
    e.li(R_A0, 16)
    e.call("esp_fifo_to_cmd")
    a.mov(R_M1, R_V0)
    e.call("esp_cdb_ready")
    e.br_if(R_V0, "==", 0, "edn_cd_ti2")
    e.call("esp_do_cmd")
    a.br("edn_ret")
    a.label("edn_cd_ti2")
    e.br_if(R_M1, "==", 0, "edn_ret")
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.br("edn_ret")

    a.label("edn_di")
    e.ld(R_V0, "esp_cur_req")
    e.br_if(R_V0, "==", 0, "edn_ret")
    e.ld(R_V0, "esp_async_len")
    e.br_if(R_V0, "==", 0, "edn_ret")
    e.ld(R_V0, "esp_fifo_num")
    e.br_if(R_V0, "!=", 0, "edn_di_2")
    e.li(R_A0, 1)
    e.call("esp_async_to_fifo")        # fifo_push(byte) + counters
    a.label("edn_di_2")
    e.ld(R_V0, "esp_async_len")
    e.br_if(R_V0, "!=", 0, "edn_di_3")
    e.call("scsi_req_continue")
    a.br("edn_ret")
    a.label("edn_di_3")
    rr(R_V0, ESP_CMD)
    e.br_if(R_V0, "!=", CMD_TI, "edn_ret")
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.br("edn_ret")

    a.label("edn_st")
    e.br_if(R_M0, "!=", CMD_ICCS, "edn_ret")
    e.ld(R_A0, "esp_status")
    e.call("esp_fifo_push")
    set_phase(STAT_MI)
    e.call("esp_do_nodma")
    a.br("edn_ret")

    a.label("edn_mi")
    e.br_if(R_M0, "!=", CMD_ICCS, "edn_ret")
    e.li(R_A0, 0)
    e.call("esp_fifo_push")
    rr_or(ESP_RINTR, INTR_FC)
    e.call("esp_raise_irq")
    a.br("edn_ret")

    # esp_nodma_ti_dataout
    a.label("esp_nodma_ti_dataout")
    e.enter()
    e.ld(R_V0, "esp_cur_req")
    e.br_if(R_V0, "==", 0, "entd_ret")
    e.ld(R_V1, "esp_async_len")
    e.br_if(R_V1, "==", 0, "entd_ret")
    e.ld(R_V2, "esp_fifo_num")
    e.li(R_A0, 16)
    min_reg(R_A0, R_V1)
    min_reg(R_A0, R_V2)
    e.li(R_A1, 0)
    e.call("esp_fifo_to_async")
    e.ld(R_V0, "esp_async_len")
    e.br_if(R_V0, "!=", 0, "entd_irq")
    e.call("scsi_req_continue")
    a.br("entd_ret")
    a.label("entd_irq")
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.label("entd_ret")
    e.leave()

    def br_cmd_in(reg: int, cmds, label: str) -> None:
        for c in cmds:
            e.br_if(reg, "==", c, label)

    # esp_command_complete (ESP.complete)
    a.label("esp_command_complete")
    e.enter(R_M0)
    e.sti("esp_async_len", 0)
    e.ld(R_V0, "rq_status")
    e.st("esp_status", R_V0)
    if getattr(a, "JIT", False):
        a.mov(R_A0, R_V0)
        e.call("rec_done")
    e.sti("esp_ti_size", 0)
    rr(R_M0, ESP_CMD)
    br_cmd_in(R_M0, (CMD_SEL | CMD_DMA, CMD_SEL, CMD_SELATN | CMD_DMA, CMD_SELATN), "ecc_sel")
    br_cmd_in(R_M0, (CMD_TI | CMD_DMA, CMD_TI), "ecc_ti")
    a.br("ecc_st")
    a.label("ecc_sel")
    rr_or(ESP_RINTR, INTR_BS | INTR_FC)
    rr_sti(ESP_RSEQ, SEQ_CD)
    a.br("ecc_st")
    a.label("ecc_ti")
    rr_sti(ESP_CMD, 0)
    a.label("ecc_st")
    set_phase(STAT_ST)
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    e.sti("esp_cur_req", 0)            # (if current_req: current_req = current_dev = None)
    e.ld(R_V0, "esp_cur_req")
    e.sti("esp_cur_dev", 0)
    e.leave(R_M0)

    # esp_transfer_data(R_A0 = len)
    a.label("esp_transfer_data")
    e.enter(R_M0)
    e.st("esp_async_len", R_A0)
    e.sti("esp_async_off", 0)
    e.ld(R_V0, "esp_data_ready")
    e.br_if(R_V0, "!=", 0, "etd_go")
    e.sti("esp_data_ready", 1)
    rr(R_M0, ESP_CMD)
    br_cmd_in(R_M0, (CMD_SEL | CMD_DMA, CMD_SEL, CMD_SELATN | CMD_DMA, CMD_SELATN), "etd_sel")
    br_cmd_in(R_M0, (CMD_SELATNS | CMD_DMA, CMD_SELATNS), "etd_selns")
    br_cmd_in(R_M0, (CMD_TI | CMD_DMA, CMD_TI), "etd_ti")
    a.br("etd_go")
    a.label("etd_sel")
    rr_or(ESP_RINTR, INTR_BS | INTR_FC)
    rr_sti(ESP_RSEQ, SEQ_CD)
    e.call("esp_raise_irq")
    a.br("etd_go")
    a.label("etd_selns")
    rr_or(ESP_RINTR, INTR_BS)
    rr_sti(ESP_RSEQ, SEQ_MO)
    e.call("esp_raise_irq")
    a.br("etd_go")
    a.label("etd_ti")
    rr_sti(ESP_CMD, 0)
    rr_or(ESP_RINTR, INTR_BS)
    e.call("esp_raise_irq")
    a.label("etd_go")
    rr(R_M0, ESP_CMD)
    e.br_if(R_M0, "==", CMD_TI | CMD_DMA, "etd_dma")
    e.br_if(R_M0, "!=", CMD_TI, "etd_ret")
    e.call("esp_do_nodma")
    a.br("etd_ret")
    a.label("etd_dma")
    e.call("esp_dma_ti_check")
    e.call("esp_do_dma")
    a.label("etd_ret")
    e.leave(R_M0)

    # esp_handle_ti
    a.label("esp_handle_ti")
    e.enter()
    e.ld(R_V0, "esp_dma")
    e.br_if(R_V0, "==", 0, "eht_nodma")
    e.call("esp_do_dma")
    e.leave()
    a.label("eht_nodma")
    e.call("esp_do_nodma")
    phase(R_V0)
    e.br_if(R_V0, "!=", STAT_DO, "eht_ret")
    e.call("esp_nodma_ti_dataout")
    a.label("eht_ret")
    e.leave()

    # esp_hard_reset
    a.label("esp_hard_reset")
    e.li(R_V0, 0)
    for i in range(16):
        rr_st(i, R_V0)
        e.st("esp_wregs", R_V0, i)
    for n in ("tchi_written", "ti_size", "async_len", "fifo_head", "fifo_num", "cfifo_head",
              "cfifo_num", "dma", "asc_mode"):
        e.st(f"esp_{n}", R_V0)
    rr_sti(ESP_CFG1, 7)
    a.ret()

    # esp_soft_reset: irq.lower(); drq_irq.lower(); hard_reset
    a.label("esp_soft_reset")
    e.enter()
    e.li(R_A0, VIA2_IN_SCSI)
    e.li(R_A1, 0)
    e.call("via2_set_in")
    e.li(R_A0, VIA2_IN_SCSI_DATA)
    e.li(R_A1, 0)
    e.call("via2_set_in")
    e.call("esp_hard_reset")
    e.leave()

    # esp_run_cmd
    a.label("esp_run_cmd")
    e.enter(R_M0)
    rr(R_M0, ESP_CMD)
    e.br_bits(R_M0, CMD_DMA, "erc_dma")
    e.sti("esp_dma", 0)
    a.br("erc_go")
    a.label("erc_dma")
    e.sti("esp_dma", 1)
    e.call("esp_get_stc")
    e.br_if(R_V0, "!=", 0, "erc_stc")
    e.li(R_V0, 0x10000)
    a.label("erc_stc")
    a.mov(R_A0, R_V0)
    e.call("esp_set_tc")
    a.label("erc_go")
    a.andi(R_M0, R_M0, 0x7F)
    e.br_if(R_M0, "==", 0x01, "erc_flush")
    e.br_if(R_M0, "==", 0x02, "erc_reset")
    e.br_if(R_M0, "==", 0x03, "erc_busreset")
    e.br_if(R_M0, "==", CMD_TI, "erc_ti")
    e.br_if(R_M0, "==", CMD_ICCS, "erc_xfer")
    e.br_if(R_M0, "==", 0x12, "erc_msgacc")
    e.br_if(R_M0, "==", CMD_PAD, "erc_xfer")
    e.br_if(R_M0, "==", CMD_SEL, "erc_sel")
    e.br_if(R_M0, "==", CMD_SELATN, "erc_satn")
    e.br_if(R_M0, "==", CMD_SELATNS, "erc_satns")
    e.br_if(R_M0, "==", 0x44, "erc_ensel")
    e.br_if(R_M0, "==", 0x45, "erc_dissel")
    a.label("erc_ret")
    e.leave(R_M0)
    a.label("erc_flush")
    e.sti("esp_fifo_num", 0)
    e.sti("esp_fifo_head", 0)
    a.br("erc_ret")
    a.label("erc_reset")
    e.call("esp_soft_reset")
    a.br("erc_ret")
    a.label("erc_busreset")
    e.call("scsi_bus_reset")
    if getattr(a, "JIT", False):
        e.call("rec_reset")
    e.ld(R_V0, "esp_wregs", ESP_CFG1)
    e.br_bits(R_V0, 0x40, "erc_ret")
    rr_or(ESP_RINTR, INTR_RST)
    e.call("esp_raise_irq")
    a.br("erc_ret")
    a.label("erc_ti")
    e.call("esp_handle_ti")
    a.br("erc_ret")
    a.label("erc_xfer")
    e.call("esp_run_xfer")
    a.br("erc_ret")
    a.label("erc_msgacc")
    e.sti("esp_asc_mode", 0)
    rr_or(ESP_RINTR, INTR_DC)
    rr_sti(ESP_RSEQ, 0)
    rr_sti(ESP_RFLAGS, 0)
    e.call("esp_raise_irq")
    a.br("erc_ret")
    a.label("erc_sel")
    e.call("esp_handle_s_without_atn")
    a.br("erc_ret")
    a.label("erc_satn")
    e.call("esp_handle_satn")
    a.br("erc_ret")
    a.label("erc_satns")
    e.call("esp_handle_satn_stop")
    a.br("erc_ret")
    a.label("erc_ensel")
    rr_sti(ESP_RINTR, 0)
    a.br("erc_ret")
    a.label("erc_dissel")
    rr_sti(ESP_RINTR, 0)
    e.call("esp_raise_irq")
    a.br("erc_ret")

    # ------------------------------------------------------------------ registers
    # esp_rd(R_A0 = offset, R_A2 = size) -> R_V0
    a.label("esp_rd")
    e.li(R_V0, 0)
    e.br_if(R_A2, "!=", 1, "eserd_ret")          # ESPRegs.accepts: reads are byte-only
    a.shri(R_A0, R_A0, 4)
    a.andi(R_A0, R_A0, 15)
    e.br_if(R_A0, "==", ESP_FIFO, "eserd_fifo")
    e.br_if(R_A0, "==", ESP_RINTR, "eserd_intr")
    e.br_if(R_A0, "==", ESP_TCHI, "eserd_tchi")
    e.br_if(R_A0, "==", ESP_RFLAGS, "eserd_flags")
    e.ldx(R_V0, "esp_rregs", R_A0)
    a.label("eserd_ret")
    a.ret()
    a.label("eserd_fifo")
    e.enter()
    e.call("esp_fifo_pop")
    rr_st(ESP_FIFO, R_V0)
    e.leave()
    a.label("eserd_intr")
    e.enter(R_M0)
    rr(R_M0, ESP_RINTR)
    rr_sti(ESP_RINTR, 0)
    e.call("esp_lower_irq")
    if getattr(a, "JIT", False):
        e.call("rec_intr")
    rr(R_V0, ESP_RSTAT)
    a.andi(R_V0, R_V0, STAT_TC | 7)
    rr_st(ESP_RSTAT, R_V0)
    a.mov(R_V0, R_M0)
    e.leave(R_M0)
    a.label("eserd_tchi")
    e.ld(R_V1, "esp_tchi_written")
    e.li(R_V0, TCHI_FAS100A)
    e.br_if(R_V1, "==", 0, "eserd_ret")
    rr(R_V0, ESP_TCHI)
    a.ret()
    a.label("eserd_flags")
    e.ld(R_V0, "esp_fifo_num")
    a.ret()

    # esp_wr(R_A0 = offset, R_A1 = value, R_A2 = size)
    a.label("esp_wr")
    e.br_if(R_A2, "==", 2, "ewr_ret0")         # accepts: size 1 or 4-byte write
    a.shri(R_A0, R_A0, 4)
    a.andi(R_A0, R_A0, 15)
    a.andl(R_A1, R_A1, 0xFF)
    e.enter(R_M0, R_M1)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    e.br_if(R_M0, "==", ESP_TCHI, "ewr_tc_hi")
    e.br_if(R_M0, "==", ESP_TCLO, "ewr_tc")
    e.br_if(R_M0, "==", ESP_TCMID, "ewr_tc")
    e.br_if(R_M0, "==", ESP_FIFO, "ewr_fifo")
    e.br_if(R_M0, "==", ESP_CMD, "ewr_cmd")
    for r_ in (ESP_CFG1, ESP_CFG2, ESP_CFG3, ESP_RES3, ESP_RES4):
        e.br_if(R_M0, "==", r_, "ewr_cfg")
    a.br("ewr_w")                              # WBUSID..WSYNO, WCCF/WTEST: wregs only
    a.label("ewr_tc_hi")
    e.sti("esp_tchi_written", 1)
    a.label("ewr_tc")
    rr(R_V0, ESP_RSTAT)
    a.andi(R_V0, R_V0, ~STAT_TC)
    rr_st(ESP_RSTAT, R_V0)
    a.br("ewr_w")
    a.label("ewr_fifo")
    e.ld(R_V0, "esp_fifo_num")
    e.br_if(R_V0, ">=u", 16, "ewr_fifo2")
    a.mov(R_A0, R_M1)
    e.call("esp_fifo_push")
    a.label("ewr_fifo2")
    e.call("esp_do_nodma")
    a.br("ewr_w")
    a.label("ewr_cmd")
    rr_st(ESP_CMD, R_M1)
    # cmd_is_valid
    a.shri(R_V0, R_M1, 4)
    a.andi(R_V0, R_V0, 7)
    e.br_if(R_V0, "==", 0, "ewr_cmd_ok")
    e.ld(R_V1, "esp_asc_mode")
    e.li(R_V2, 4)
    e.br_if(R_V1, "==", 0, "ewr_cmd_grp")
    e.li(R_V2, 1)
    a.label("ewr_cmd_grp")
    e.br_if(R_V0, "==", Reg(R_V2), "ewr_cmd_ok")
    rr_or(ESP_RSTAT, INTR_IL)
    e.call("esp_raise_irq")
    a.br("ewr_w")
    a.label("ewr_cmd_ok")
    e.call("esp_run_cmd")
    a.br("ewr_w")
    a.label("ewr_cfg")
    e.stx("esp_rregs", R_M0, R_M1)
    a.label("ewr_w")
    e.stx("esp_wregs", R_M0, R_M1)
    e.leave(R_M0, R_M1)
    a.label("ewr_ret0")
    a.ret()

    # ------------------------------------------------------------------ PDMA
    # esp_pdma_write(R_A0 = byte)
    a.label("esp_pdma_write")
    e.enter(R_M0)
    e.call("esp_get_tc")
    a.mov(R_M0, R_V0)
    e.call("esp_fifo_push")
    e.br_if(R_M0, "==", 0, "epw_ret")
    e.ld(R_V0, "esp_drq_state")
    e.br_if(R_V0, "==", 0, "epw_ret")
    a.addi(R_A0, R_M0, -1)
    e.call("esp_set_tc")
    a.label("epw_ret")
    e.leave(R_M0)

    # pdma16_rd -> R_V0 (one impl access: size 1 or 2 in R_A2)
    a.label("pdma_rd16")
    e.enter(R_M0, R_M1)
    a.mov(R_M1, R_A2)
    e.call("esp_fifo_pop")
    a.mov(R_M0, R_V0)
    e.br_if(R_M1, "==", 1, "prd_dma")
    e.call("esp_fifo_pop")
    a.shli(R_M0, R_M0, 8)
    a.or_(R_M0, R_M0, R_V0)
    a.label("prd_dma")
    e.call("esp_do_dma")
    a.mov(R_V0, R_M0)
    e.leave(R_M0, R_M1)

    a.label("pdma_rd")
    e.br_if(R_A2, "!=", 4, "pdma_rd16")
    e.enter(R_M0)
    e.li(R_A2, 2)
    e.call("pdma_rd16")
    a.shli(R_M0, R_V0, 16)
    e.li(R_A2, 2)
    e.call("pdma_rd16")
    a.or_(R_V0, R_V0, R_M0)
    e.leave(R_M0)

    # pdma_wr16(R_A1 = value, R_A2 = 1/2)
    a.label("pdma_wr16")
    e.enter(R_M0, R_M1)
    a.mov(R_M0, R_A1)
    a.mov(R_M1, R_A2)
    e.br_if(R_M1, "==", 1, "pwr_lo")
    a.shri(R_A0, R_M0, 8)
    a.andl(R_A0, R_A0, 0xFF)
    e.call("esp_pdma_write")
    a.label("pwr_lo")
    a.andl(R_A0, R_M0, 0xFF)
    e.call("esp_pdma_write")
    e.call("esp_do_dma")
    e.leave(R_M0, R_M1)

    a.label("pdma_wr")
    e.br_if(R_A2, "!=", 4, "pdma_wr16")
    e.enter(R_M0)
    a.mov(R_M0, R_A1)
    a.shri(R_A1, R_M0, 16)
    e.li(R_A2, 2)
    e.call("pdma_wr16")
    a.andl(R_A1, R_M0, 0xFFFF)
    e.li(R_A2, 2)
    e.call("pdma_wr16")
    e.leave(R_M0)


# ----------------------------------------------------------------------------- SCSI target

OP_TUR, OP_REQUEST_SENSE, OP_FORMAT_UNIT, OP_INQUIRY = 0x00, 0x03, 0x04, 0x12
OP_MODE_SELECT, OP_RESERVE, OP_RELEASE, OP_MODE_SENSE, OP_START_STOP = 0x15, 0x16, 0x17, 0x1A, 0x1B
OP_ALLOW_MEDIUM_REMOVAL, OP_READ_CAPACITY_10, OP_VERIFY_10, OP_SEEK_10 = 0x1E, 0x25, 0x2F, 0x2B
OP_SYNCHRONIZE_CACHE, OP_READ_TOC, OP_WRITE_SAME_10, OP_UNMAP = 0x35, 0x43, 0x41, 0x42
OP_MODE_SELECT_10, OP_RESERVE_10, OP_RELEASE_10, OP_MODE_SENSE_10 = 0x55, 0x56, 0x57, 0x5A
OP_VERIFY_16, OP_WRITE_SAME_16, OP_SAI_16, OP_REPORT_LUNS, OP_VERIFY_12 = 0x8F, 0x93, 0x9E, 0xA0, 0xAF
OP_GET_CONFIGURATION, OP_GESN = 0x46, 0x4A
ROM_ONLY_OPS = (0x51, 0x46, 0xBD, 0x4A, 0xAD)  # READ DISC INFO, GET CONFIG, MECH STATUS, GESN, READ DVD STRUCT
SENSE_LEN = 18
MODE_PAGES = (0x00, 0x01, 0x04, 0x05, 0x08)   # scsi-hd pages (mode_sense_valid & TYPE_DISK, Apple quirk)
MS_SCR_CUR, MS_SCR_CHG = 768, 896             # EBUF scratch for MODE SELECT checks


def emit_scsi(e: E) -> None:
    a = e.a
    L = e.L

    def cdb(d: int, i: int) -> None:
        e.ld(d, "rq_cmd", i)

    def wb(off: int, val: int) -> None:
        """EBUF byte store (constant offset / value)."""
        e.li(R_A0, off)
        e.li(R_A1, val)
        e.call("ebuf_wb")

    def wb_r(base: int, k: int, val_reg: int) -> None:
        a.addi(R_A0, base, k) if -128 <= k <= 127 else a.addl(R_A0, base, k)
        a.mov(R_A1, val_reg)
        e.call("ebuf_wb")

    def wb_ri(base: int, k: int, val: int) -> None:
        a.addi(R_A0, base, k)
        e.li(R_A1, val)
        e.call("ebuf_wb")

    def check(code: int) -> None:
        e.li(R_A0, code)
        e.call("scsi_check_condition")

    # ------------------------------------------------------------------ EBUF helpers
    # ebuf_wb(R_A0 = off, R_A1 = byte): packed-LE byte store (off >= EBUF_BYTES dropped)
    a.label("ebuf_wb")
    e.br_if(R_A0, ">=u", EBUF_BYTES, "ewb_ret")
    a.andi(R_V1, R_A0, 3)
    a.shli(R_V1, R_V1, 3)              # shift
    e.li(R_V2, 0xFF)
    a.sll(R_V2, R_V2, R_V1)            # mask
    a.andl(R_V0, R_A1, 0xFF)
    a.sll(R_V0, R_V0, R_V1)
    a.shri(R_V1, R_A0, 2)
    e.ldx(R_V3, "ebuf", R_V1)
    a.andn(R_V3, R_V3, R_V2)
    a.or_(R_V3, R_V3, R_V0)
    e.stx("ebuf", R_V1, R_V3)
    a.label("ewb_ret")
    a.ret()

    # ebuf_rb(R_A0 = off) -> R_V0 (0 past EBUF_BYTES)
    a.label("ebuf_rb")
    e.li(R_V0, 0)
    e.br_if(R_A0, ">=u", EBUF_BYTES, "erb_ret")
    a.shri(R_V1, R_A0, 2)
    e.ldx(R_V0, "ebuf", R_V1)
    a.andi(R_V1, R_A0, 3)
    a.shli(R_V1, R_V1, 3)
    a.srl(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFF)
    a.label("erb_ret")
    a.ret()

    # ebuf_zero(R_A0 = byte offset (word aligned), R_A1 = words)
    a.label("ebuf_zero")
    a.movl(R_V0, L["ebuf"])
    a.add(R_V0, R_V0, R_A0)
    e.li(R_V1, 0)
    a.label("ez_lp")
    e.br_if(R_A1, "==", 0, "ez_ret")
    a.st32_cms(R_V0, R_V1)
    a.addi(R_V0, R_V0, 4)
    a.addi(R_A1, R_A1, -1)
    a.br("ez_lp")
    a.label("ez_ret")
    a.ret()

    # cdb_be(R_A0 = first byte, R_A1 = nbytes) -> R_V0 (big-endian, <= 4 bytes)
    a.label("cdb_be")
    e.li(R_V0, 0)
    a.label("cbe_lp")
    e.br_if(R_A1, "==", 0, "cbe_ret")
    a.shli(R_V0, R_V0, 8)
    e.ldx(R_V1, "rq_cmd", R_A0)
    a.or_(R_V0, R_V0, R_V1)
    a.addi(R_A0, R_A0, 1)
    a.addi(R_A1, R_A1, -1)
    a.br("cbe_lp")
    a.label("cbe_ret")
    a.ret()

    def be(d: int, off: int, n: int) -> None:
        e.li(R_A0, off)
        e.li(R_A1, n)
        e.call("cdb_be")
        if d != R_V0:
            a.mov(d, R_V0)

    # ------------------------------------------------------------------ disk backend
    # disk_read_sector(R_A0 = lba) -> secbuf, dev_sc_lba/valid
    a.label("disk_read_sector")
    e.enter(R_M4, R_M5)
    a.mov(R_M5, R_A0)
    e.call("disk_select")              # R_A0 = physical lba or -1, R_M4 = drive
    e.br_if(R_A0, "==", -1, "drs_zero")
    e.li(R_A1, 0)
    e.call("ide_rw_sector")
    a.addl(R_V0, R_STATE, OFF_IDE_BUF)
    a.movl(R_V1, L["secbuf"])
    e.li(R_V2, 128)
    a.label("drs_cp")
    a.ld32_cms(R_V3, R_V0)
    a.st32_cms(R_V1, R_V3)
    a.addi(R_V0, R_V0, 4)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V2, R_V2, -1)
    e.br_if(R_V2, "!=", 0, "drs_cp")
    a.br("drs_done")
    a.label("drs_zero")
    a.movl(R_V1, L["secbuf"])
    e.li(R_V2, 128)
    e.li(R_V3, 0)
    a.label("drs_z")
    a.st32_cms(R_V1, R_V3)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V2, R_V2, -1)
    e.br_if(R_V2, "!=", 0, "drs_z")
    a.label("drs_done")
    e.st("dev_sc_lba", R_M5)
    e.sti("dev_sc_valid", 1)
    e.leave(R_M4, R_M5)

    # disk_write_sector(R_A0 = lba) <- wsecbuf
    a.label("disk_write_sector")
    e.enter(R_M4, R_M5)
    a.mov(R_M5, R_A0)
    e.ld(R_V0, "dev_sc_lba")
    e.br_if(R_V0, "!=", Reg(R_M5), "dws_keep")
    e.sti("dev_sc_valid", 0)
    a.label("dws_keep")
    e.call("disk_select")
    e.br_if(R_A0, "==", -1, "dws_ret")
    a.addl(R_V0, R_STATE, OFF_IDE_BUF)
    a.movl(R_V1, L["wsecbuf"])
    e.li(R_V2, 128)
    a.label("dws_cp")
    a.ld32_cms(R_V3, R_V1)
    a.st32_cms(R_V0, R_V3)
    a.addi(R_V0, R_V0, 4)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V2, R_V2, -1)
    e.br_if(R_V2, "!=", 0, "dws_cp")
    e.li(R_A1, 1)
    e.call("ide_rw_sector")
    a.label("dws_ret")
    e.leave(R_M4, R_M5)

    # disk_flush() — SYNCHRONIZE CACHE: flush the backing ATA drive's write cache.
    # disk_select's LBA-0 probe also rejects QDISK_NONE and an invalid QDISK_EXTENTS table,
    # so a missing or unvalidated D: file never sends an ATA command (R_M4 = drive select).
    a.label("disk_flush")
    e.enter()
    e.li(R_A0, 0)
    e.call("disk_select")
    e.br_if(R_A0, "==", -1, "dfl_ret")
    e.call("ide_flush_cache")
    a.label("dfl_ret")
    e.leave()

    # disk_select(R_A0 = lba) -> R_A0 = physical lba (-1: none), R_M4 = drive select
    a.label("disk_select")
    e.ld(R_V0, "dev_mode")
    e.li(R_M4, 0xF0)
    e.br_if(R_V0, "==", QDISK_IDE_SLAVE, "dsel_ret")
    e.li(R_M4, 0xE0)
    e.br_if(R_V0, "==", QDISK_IDE_MASTER, "dsel_ret")
    e.br_if(R_V0, "!=", QDISK_EXTENTS, "dsel_none")
    e.enter()
    e.call("extent_translate_lba")
    a.mov(R_A0, R_V0)
    e.leave()
    a.label("dsel_none")
    e.li(R_A0, -1)
    a.label("dsel_ret")
    a.ret()

    # ------------------------------------------------------------------ async buffer bytes
    # async_get_byte(R_A0 = offset) -> R_V0
    a.label("async_get_byte")
    e.ld(R_V0, "ab_kind")
    e.br_if(R_V0, "==", 0, "ebuf_rb")
    e.ld(R_V1, "ab_sector")
    a.shri(R_V2, R_A0, 9)
    a.add(R_V1, R_V1, R_V2)            # sector
    e.ld(R_V2, "dev_sc_valid")
    e.ld(R_V3, "dev_sc_lba")
    e.br_if(R_V2, "==", 0, "agb_miss")
    e.br_if(R_V3, "==", Reg(R_V1), "agb_hit")
    a.label("agb_miss")
    e.enter(R_M0)
    a.mov(R_M0, R_A0)
    a.mov(R_A0, R_V1)
    e.call("disk_read_sector")
    a.mov(R_A0, R_M0)
    e.call("agb_hit")
    e.leave(R_M0)
    a.label("agb_hit")                 # leaf: byte (R_A0 & 511) of secbuf
    a.shri(R_V1, R_A0, 2)
    a.andi(R_V1, R_V1, 127)
    e.ldx(R_V0, "secbuf", R_V1)
    a.andi(R_V1, R_A0, 3)
    a.shli(R_V1, R_V1, 3)
    a.srl(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFF)
    a.ret()

    # async_put_byte(R_A0 = offset, R_A1 = byte)
    a.label("async_put_byte")
    e.ld(R_V0, "ab_kind")
    e.br_if(R_V0, "==", 0, "ebuf_wb")
    a.shri(R_V1, R_A0, 2)
    a.andi(R_V1, R_V1, 127)
    e.ldx(R_V3, "wsecbuf", R_V1)
    a.andi(R_V2, R_A0, 3)
    a.shli(R_V2, R_V2, 3)
    e.li(R_V4, 0xFF)
    a.sll(R_V4, R_V4, R_V2)
    a.andn(R_V3, R_V3, R_V4)
    a.andl(R_V0, R_A1, 0xFF)
    a.sll(R_V0, R_V0, R_V2)
    a.or_(R_V3, R_V3, R_V0)
    e.stx("wsecbuf", R_V1, R_V3)
    a.andl(R_V0, R_A0, 511)
    e.br_if(R_V0, "!=", 511, "apb_ret")
    e.ld(R_V1, "ab_sector")
    a.shri(R_V2, R_A0, 9)
    a.add(R_A0, R_V1, R_V2)
    a.br("disk_write_sector")
    a.label("apb_ret")
    a.ret()

    # ------------------------------------------------------------------ request life cycle
    # scsi_req_complete(R_A0 = status)
    a.label("scsi_req_complete")
    e.st("rq_status", R_A0)
    e.br_if(R_A0, "!=", GOOD, "src_1")
    e.sti("rq_sense_len", 0)
    a.label("src_1")
    e.ld(R_V0, "rq_sense_len")
    e.br_if(R_V0, "==", 0, "src_nos")
    e.st("dev_sense_len", R_V0)
    e.ld(R_V0, "rq_sense")
    e.st("dev_sense", R_V0)
    e.ld(R_V0, "rq_kind")
    e.li(R_V1, 0)
    e.br_if(R_V0, "!=", K_UA, "src_ua")
    e.li(R_V1, 1)
    a.label("src_ua")
    e.st("dev_sense_is_ua", R_V1)
    a.br("src_deq")
    a.label("src_nos")
    e.sti("dev_sense_len", 0)
    e.sti("dev_sense_is_ua", 0)
    a.label("src_deq")
    e.sti("rq_enq", 0)
    a.br("esp_command_complete")

    # scsi_check_condition(R_A0 = packed sense)
    a.label("scsi_check_condition")
    e.st("rq_sense", R_A0)
    e.sti("rq_sense_len", SENSE_LEN)
    e.li(R_A0, CHECK_CONDITION)
    a.br("scsi_req_complete")

    # scsi_illegal: _illegal_request (INVALID FIELD unless already completed) -> R_V0 = 0
    a.label("scsi_illegal")
    e.enter()
    e.ld(R_V0, "rq_status")
    e.br_if(R_V0, "!=", -1, "sil_ret")
    check(SENSE_INVALID_FIELD)
    a.label("sil_ret")
    e.li(R_V0, 0)
    e.leave()

    # scsi_req_cancel (scsi_req_cancel + esp request_cancelled)
    a.label("scsi_req_cancel")
    e.ld(R_V0, "rq_enq")
    e.br_if(R_V0, "==", 0, "srcn_ret")
    e.sti("rq_enq", 0)
    e.sti("rq_canceled", 1)
    e.sti("esp_cur_req", 0)
    e.sti("esp_cur_dev", 0)
    e.sti("esp_async_len", 0)
    a.label("srcn_ret")
    a.ret()

    # scsi_bus_reset: bus_cold_reset -> scsi_disk_reset of the disk
    a.label("scsi_bus_reset")
    e.ld(R_V0, "dev_present")
    e.br_if(R_V0, "==", 0, "sbr_ret")
    e.enter()
    e.call("scsi_req_cancel")          # scsi_device_purge_requests
    e.call("scsi_dev_reset")
    e.leave()
    a.label("sbr_ret")
    a.ret()

    a.label("scsi_dev_reset")
    e.sti("dev_ua", SENSE_RESET)
    e.ld(R_V0, "dev_blocks")
    e.br_if(R_V0, "==", 0, "sdr_1")
    a.addi(R_V0, R_V0, -1)
    a.label("sdr_1")
    e.st("dev_max_lba", R_V0)
    a.ret()

    # scsi_req_data(R_A0 = len): if !canceled: esp_transfer_data(len)
    a.label("scsi_req_data")
    e.ld(R_V0, "rq_canceled")
    e.br_if(R_V0, "==", 0, "esp_transfer_data")
    a.ret()

    # scsi_req_continue
    a.label("scsi_req_continue")
    e.ld(R_V0, "rq_canceled")
    e.br_if(R_V0, "!=", 0, "srco_ret")
    e.ld(R_V0, "rq_kind")
    e.ld(R_V1, "rq_mode")
    e.br_if(R_V0, "==", K_DMA, "srco_dma")
    e.br_if(R_V0, "==", K_EMUL, "srco_emul")
    e.br_if(R_V0, "==", K_TARGET, "target_read_data")
    a.label("srco_ret")
    a.ret()
    a.label("srco_dma")
    e.br_if(R_V1, "==", XFER_TO_DEV, "dma_write_data")
    a.br("dma_read_data")
    a.label("srco_emul")
    e.br_if(R_V1, "==", XFER_TO_DEV, "emul_write_data")
    a.br("emul_read_data")

    # ------------------------------------------------------------------ scsi_req_new + enqueue
    # scsi_new_enqueue(R_A0 = cmdlen) -> R_V0 = datalen (signed)
    a.label("scsi_new_enqueue")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    e.ld(R_V0, "hud_scsi")
    a.addi(R_V0, R_V0, 1)
    e.st("hud_scsi", R_V0)
    a.mov(R_M0, R_A0)
    e.li(R_V0, 0)
    for n in ("canceled", "sense_len", "xfer", "mode", "iov_len", "len", "qiov", "count",
              "sector", "lba_lo", "lba_hi"):
        e.st(f"rq_{n}", R_V0)
    e.li(R_V0, 1)
    e.st("rq_enq", R_V0)
    e.li(R_V0, -1)
    e.st("rq_status", R_V0)
    e.ld(R_M3, "esp_lun")
    e.st("rq_lun", R_M3)
    e.li(R_M2, K_INVOP)
    e.br_if(R_M0, "==", 0, "sne_kind")
    cdb(R_M1, 0)
    e.st("rq_op", R_M1)
    if getattr(a, "JIT", False):
        e.ld(R_V0, "esp_wregs", ESP_WBUSID)
        a.andi(R_V0, R_V0, 7)
        a.shli(R_V0, R_V0, 24)
        a.shli(R_A0, R_M1, 16)
        a.or_(R_A0, R_A0, R_V0)
        a.or_(R_A0, R_A0, R_M3)
        e.call("rec_cmd")
    e.li(R_M2, 0)
    # unit attention?
    e.ld(R_V0, "dev_ua")
    e.br_if(R_V0, "==", 0, "sne_tgt")
    for op in (OP_INQUIRY, OP_REPORT_LUNS, OP_GET_CONFIGURATION, OP_GESN):
        e.br_if(R_M1, "==", op, "sne_tgt")
    e.br_if(R_M1, "!=", OP_REQUEST_SENSE, "sne_ua")
    e.ld(R_V0, "dev_sense_is_ua")
    e.br_if(R_V0, "!=", 0, "sne_tgt")
    a.label("sne_ua")
    e.li(R_M2, K_UA)
    a.br("sne_parse")
    a.label("sne_tgt")
    e.br_if(R_M3, "!=", 0, "sne_is_tgt")
    e.br_if(R_M1, "==", OP_REPORT_LUNS, "sne_is_tgt")
    e.br_if(R_M1, "!=", OP_REQUEST_SENSE, "sne_parse")
    e.ld(R_V0, "dev_sense_len")
    e.br_if(R_V0, "==", 0, "sne_parse")
    a.label("sne_is_tgt")
    e.li(R_M2, K_TARGET)
    a.label("sne_parse")
    # scsi_cdb_length
    a.shri(R_V0, R_M1, 5)
    e.li(R_V1, 6)
    e.br_if(R_V0, "==", 0, "sne_len")
    e.li(R_V1, 10)
    e.br_if(R_V0, "<=u", 2, "sne_len")
    e.li(R_V1, 16)
    e.br_if(R_V0, "==", 4, "sne_len")
    e.li(R_V1, 12)
    e.br_if(R_V0, "==", 5, "sne_len")
    a.br("sne_invop")
    a.label("sne_len")
    e.br_if(R_V1, ">u", Reg(R_M0), "sne_invop")
    e.st("rq_cdblen", R_V1)
    e.call("scsi_parse_xfer")          # -> V0 xfer, V1 too-big flag
    e.br_if(R_V1, "!=", 0, "sne_invfield")
    e.st("rq_xfer", R_V0)
    # scsi_cmd_xfer_mode
    e.li(R_V2, XFER_NONE)
    e.br_if(R_V0, "==", 0, "sne_mode")
    e.ldx(R_V3, "scsi_optab", R_M1)
    e.li(R_V2, XFER_TO_DEV)
    e.br_bits(R_V3, 0x10, "sne_mode")
    e.li(R_V2, XFER_FROM_DEV)
    e.br_bits(R_V3, 0x40, "sne_mode", set_=False)
    cdb(R_V0, 2)
    e.br_bits(R_V0, 8, "sne_mode")
    e.li(R_V2, XFER_TO_DEV)
    a.label("sne_mode")
    e.st("rq_mode", R_V2)
    e.call("scsi_cmd_lba")
    e.br_if(R_M2, "!=", 0, "sne_kind")
    e.ldx(R_V3, "scsi_optab", R_M1)
    e.li(R_M2, K_EMUL)
    e.br_bits(R_V3, 0x20, "sne_kind", set_=False)
    e.li(R_M2, K_DMA)
    a.br("sne_kind")
    a.label("sne_invop")
    e.li(R_M2, K_INVOP)
    a.br("sne_kind")
    a.label("sne_invfield")
    e.li(R_M2, K_INVFIELD)
    a.label("sne_kind")
    e.st("rq_kind", R_M2)
    e.br_if(R_M2, "==", K_DMA, "sne_dma")
    e.br_if(R_M2, "==", K_EMUL, "sne_emul")
    e.br_if(R_M2, "==", K_TARGET, "sne_target")
    e.br_if(R_M2, "==", K_UA, "sne_send_ua")
    e.br_if(R_M2, "==", K_INVFIELD, "sne_send_if")
    check(SENSE_INVALID_OPCODE)
    a.br("sne_ret0")
    a.label("sne_send_if")
    check(SENSE_INVALID_FIELD)
    a.br("sne_ret0")
    a.label("sne_send_ua")
    e.ld(R_A0, "dev_ua")               # scsi_fetch_unit_attention_sense
    e.sti("dev_ua", 0)
    e.call("scsi_check_condition")
    a.label("sne_ret0")
    e.li(R_V0, 0)
    a.br("sne_ret")
    a.label("sne_dma")
    e.call("dma_send_command")
    a.br("sne_ret")
    a.label("sne_emul")
    e.call("emul_send_command")
    a.br("sne_ret")
    a.label("sne_target")
    e.call("target_send_command")
    a.label("sne_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3)

    # scsi_parse_xfer (scsi_req_xfer for TYPE_DISK) -> R_V0 = xfer, R_V1 = 1 if > INT32_MAX
    a.label("scsi_parse_xfer")
    e.enter(R_M0, R_M1, R_M2)
    e.ld(R_M0, "rq_op")
    a.shri(R_M1, R_M0, 5)              # group
    # scsi_cdb_xfer
    e.li(R_M2, -1)
    e.br_if(R_M1, "!=", 0, "spx_g1")
    cdb(R_M2, 4)
    a.br("spx_rule")
    a.label("spx_g1")
    e.br_if(R_M1, ">u", 2, "spx_g4")
    be(R_M2, 7, 2)
    a.br("spx_rule")
    a.label("spx_g4")
    e.br_if(R_M1, "!=", 4, "spx_g5")
    be(R_M2, 10, 4)
    a.br("spx_rule")
    a.label("spx_g5")
    e.br_if(R_M1, "!=", 5, "spx_rule")
    be(R_M2, 6, 4)
    a.label("spx_rule")
    e.ldx(R_V3, "scsi_optab", R_M0)
    a.andi(R_V3, R_V3, 15)
    # R_DEFAULT 0, ZERO 1, VERIFY 2, WSAME 3, C8 4, C6 5, RW6 6, BLOCK 7, FORMAT 8, INQ 9,
    # 24 10, PRO 11, SVT 12, ATA12 13, ATA16 14
    e.br_if(R_V3, "==", 0, "spx_done")
    e.li(R_V0, 0)
    e.br_if(R_V3, "==", 1, "spx_set")
    e.br_if(R_V3, "!=", 2, "spx_r3")
    cdb(R_V1, 1)
    e.br_bits(R_V1, 2, "spx_v1")
    e.li(R_M2, 0)
    a.br("spx_done")
    a.label("spx_v1")
    e.br_bits(R_V1, 4, "spx_blk", set_=False)
    e.li(R_M2, 1)
    a.br("spx_blk")
    a.label("spx_r3")
    e.br_if(R_V3, "!=", 3, "spx_r4")
    cdb(R_V1, 1)
    e.li(R_V0, 0)
    e.br_bits(R_V1, 1, "spx_set")
    e.li(R_V0, 512)
    a.br("spx_set")
    a.label("spx_r4")
    e.li(R_V0, 8)
    e.br_if(R_V3, "==", 4, "spx_set")
    e.li(R_V0, 6)
    e.br_if(R_V3, "==", 5, "spx_set")
    e.br_if(R_V3, "!=", 6, "spx_r7")
    e.br_if(R_M2, "!=", 0, "spx_blk")
    e.li(R_M2, 256)
    a.br("spx_blk")
    a.label("spx_r7")
    e.br_if(R_V3, "==", 7, "spx_blk")
    e.br_if(R_V3, "!=", 8, "spx_r9")
    cdb(R_V1, 1)
    e.li(R_V0, 0)
    e.br_bits(R_V1, 16, "spx_set", set_=False)
    e.li(R_V0, 4)
    e.br_bits(R_V1, 32, "spx_set", set_=False)
    e.li(R_V0, 8)
    a.br("spx_set")
    a.label("spx_r9")
    e.br_if(R_V3, "!=", 9, "spx_r10")
    be(R_V0, 3, 2)
    a.br("spx_set")
    a.label("spx_r10")
    e.br_if(R_V3, "!=", 10, "spx_r11")
    be(R_V0, 6, 3)
    a.br("spx_set")
    a.label("spx_r11")
    e.br_if(R_V3, "!=", 11, "spx_r12")
    be(R_V0, 5, 4)
    a.br("spx_set")
    a.label("spx_r12")
    e.br_if(R_V3, "!=", 12, "spx_ata")
    be(R_V0, 8, 2)                     # non-ROM: buf[9] | buf[8] << 8
    a.br("spx_set")
    a.label("spx_ata")                 # simplified: plain CDB transfer length
    a.br("spx_done")
    a.label("spx_blk")                 # xfer = M2 * 512 (flag if > INT32_MAX)
    e.li(R_V1, 1)
    e.br_if(R_M2, ">u", 0x3FFFFF, "spx_ret")
    a.shli(R_V0, R_M2, 9)
    e.li(R_V1, 0)
    a.br("spx_ret")
    a.label("spx_set")
    a.mov(R_M2, R_V0)
    a.label("spx_done")
    a.mov(R_V0, R_M2)
    e.li(R_V1, 0)
    e.br_if(R_V0, ">=", 0, "spx_ret")
    e.li(R_V1, 1)
    a.label("spx_ret")
    e.leave(R_M0, R_M1, R_M2)

    # scsi_cmd_lba -> rq_lba_lo / rq_lba_hi
    a.label("scsi_cmd_lba")
    e.enter(R_M0)
    e.ld(R_M0, "rq_op")
    a.shri(R_M0, R_M0, 5)
    e.li(R_V0, -1)
    e.st("rq_lba_hi", R_V0)
    e.br_if(R_M0, "!=", 0, "scl_g1")
    be(R_V0, 1, 3)
    a.andl(R_V0, R_V0, 0x1FFFFF)
    a.br("scl_lo")
    a.label("scl_g1")
    e.br_if(R_M0, "==", 4, "scl_g4")
    e.br_if(R_M0, "==", 3, "scl_none")
    e.br_if(R_M0, ">u", 5, "scl_none")
    be(R_V0, 2, 4)
    a.label("scl_lo")
    e.st("rq_lba_lo", R_V0)
    e.sti("rq_lba_hi", 0)
    e.leave(R_M0)
    a.label("scl_g4")
    be(R_V0, 2, 4)
    e.st("rq_lba_hi", R_V0)
    be(R_V0, 6, 4)
    e.st("rq_lba_lo", R_V0)
    e.leave(R_M0)
    a.label("scl_none")
    e.li(R_V0, -1)
    e.st("rq_lba_lo", R_V0)
    e.leave(R_M0)

    # ------------------------------------------------------------------ scsi_disk_dma_reqops
    a.label("dma_send_command")
    e.enter(R_M0, R_M1)
    e.ld(R_M0, "rq_op")
    # length = scsi_data_cdb_xfer
    a.shri(R_V0, R_M0, 5)
    e.br_if(R_V0, "!=", 0, "dsc_g")
    cdb(R_M1, 4)
    e.br_if(R_M1, "!=", 0, "dsc_len")
    e.li(R_M1, 256)
    a.br("dsc_len")
    a.label("dsc_g")
    e.br_if(R_V0, ">u", 2, "dsc_g4")
    be(R_M1, 7, 2)
    a.br("dsc_len")
    a.label("dsc_g4")
    e.br_if(R_V0, "!=", 4, "dsc_g5")
    be(R_M1, 10, 4)
    a.br("dsc_len")
    a.label("dsc_g5")
    be(R_M1, 6, 4)
    a.label("dsc_len")
    # protection information (scsi_version 5 > 2)
    cdb(R_V0, 1)
    e.br_bits(R_V0, 0xE0, "dsc_invf")
    # check_lba_range
    e.ld(R_V0, "rq_lba_hi")
    e.br_if(R_V0, "!=", 0, "dsc_oor")
    e.ld(R_V0, "rq_lba_lo")
    a.add(R_V1, R_V0, R_M1)
    e.br_if(R_V1, "<u", Reg(R_V0), "dsc_oor")     # carry
    e.ld(R_V2, "dev_max_lba")
    a.addi(R_V2, R_V2, 1)
    e.br_if(R_V1, ">u", Reg(R_V2), "dsc_oor")
    e.st("rq_sector", R_V0)
    e.st("rq_count", R_M1)
    e.br_if(R_M1, "!=", 0, "dsc_n")
    e.li(R_A0, GOOD)
    e.call("scsi_req_complete")
    a.label("dsc_n")
    a.shli(R_V0, R_M1, 9)
    e.ld(R_V1, "rq_mode")
    e.br_if(R_V1, "!=", XFER_TO_DEV, "dsc_ret")
    a.sub(R_V0, 63, R_V0)
    a.br("dsc_ret")
    a.label("dsc_invf")
    check(SENSE_INVALID_FIELD)
    e.li(R_V0, 0)
    a.br("dsc_ret")
    a.label("dsc_oor")
    check(SENSE_LBA_OUT_OF_RANGE)
    e.li(R_V0, 0)
    a.label("dsc_ret")
    e.leave(R_M0, R_M1)

    # dma_read_data (scsi_read_data + scsi_do_read + scsi_read_complete_noio)
    a.label("dma_read_data")
    e.ld(R_V0, "rq_count")
    e.br_if(R_V0, "!=", 0, "drd_go")
    e.li(R_A0, GOOD)
    a.br("scsi_req_complete")
    a.label("drd_go")
    e.li(R_V1, DMA_CHUNK_SECTORS)
    e.br_if(R_V0, ">=u", Reg(R_V1), "drd_n")
    a.mov(R_V1, R_V0)
    a.label("drd_n")
    e.ld(R_V2, "rq_sector")
    e.sti("ab_kind", 1)
    e.st("ab_sector", R_V2)
    a.add(R_V2, R_V2, R_V1)
    e.st("rq_sector", R_V2)
    a.sub(R_V0, R_V0, R_V1)
    e.st("rq_count", R_V0)
    a.shli(R_A0, R_V1, 9)
    e.st("rq_qiov", R_A0)
    a.br("scsi_req_data")

    # dma_write_data (scsi_write_data + scsi_write_complete_noio); the data of the previous
    # chunk is already on disk (written per sector by async_put_byte)
    a.label("dma_write_data")
    e.ld(R_V1, "rq_qiov")
    e.ld(R_V0, "rq_count")
    a.shri(R_V1, R_V1, 9)              # n (0 on the first call)
    e.ld(R_V3, "rq_sector")
    a.add(R_V3, R_V3, R_V1)
    e.st("rq_sector", R_V3)
    a.sub(R_V0, R_V0, R_V1)
    e.st("rq_count", R_V0)
    e.br_if(R_V0, "!=", 0, "dwd_more")
    e.li(R_A0, GOOD)
    a.br("scsi_req_complete")
    a.label("dwd_more")
    e.li(R_V1, DMA_CHUNK_SECTORS)
    e.br_if(R_V0, ">=u", Reg(R_V1), "dwd_n")
    a.mov(R_V1, R_V0)
    a.label("dwd_n")
    e.sti("ab_kind", 1)
    e.st("ab_sector", R_V3)
    a.shli(R_A0, R_V1, 9)
    e.st("rq_qiov", R_A0)
    a.br("scsi_req_data")

    # ------------------------------------------------------------------ reqops_target_command
    a.label("target_send_command")
    e.enter(R_M0, R_M1, R_M2)
    e.ld(R_M0, "rq_op")
    e.ld(R_M1, "rq_lun")
    e.ld(R_M2, "rq_xfer")
    e.sti("ab_kind", 0)
    e.br_if(R_M1, "==", 0, "tsc_1")
    e.br_if(R_M0, "==", OP_INQUIRY, "tsc_1")
    e.br_if(R_M0, "==", OP_REQUEST_SENSE, "tsc_1")
    check(SENSE_LUN_NOT_SUPPORTED)
    a.br("tsc_ret0")
    a.label("tsc_1")
    e.li(R_A0, 0)
    e.li(R_A1, 16)
    e.call("ebuf_zero")
    e.sti("rq_len", 0)
    e.br_if(R_M0, "==", OP_REPORT_LUNS, "tsc_rl")
    e.br_if(R_M0, "==", OP_INQUIRY, "tsc_inq")
    e.br_if(R_M0, "==", OP_REQUEST_SENSE, "tsc_rs")
    e.br_if(R_M0, "==", OP_TUR, "tsc_fin")
    check(SENSE_INVALID_OPCODE)
    a.br("tsc_ret0")
    a.label("tsc_rl")
    e.br_if(R_M2, "<u", 16, "tsc_ill")
    cdb(R_V0, 2)
    e.br_if(R_V0, ">u", 2, "tsc_ill")
    wb(3, 8)
    e.andi(R_V0, R_M2, 0xFFFFFFF8)
    e.li(R_V1, 16)
    e.br_if(R_V0, "<=u", Reg(R_V1), "tsc_setlen")
    a.mov(R_V0, R_V1)
    a.br("tsc_setlen")
    a.label("tsc_inq")
    cdb(R_V0, 1)
    e.br_bits(R_V0, 2, "tsc_ill")
    e.br_bits(R_V0, 1, "tsc_inq_std", set_=False)
    cdb(R_V1, 2)
    e.br_if(R_V1, "!=", 0, "tsc_ill")
    wb(2, 1)
    e.li(R_V1, 4)
    a.br("tsc_minx")
    a.label("tsc_inq_std")
    cdb(R_V1, 2)
    e.br_if(R_V1, "!=", 0, "tsc_ill")
    wb(0, 0x7F)                        # TYPE_NO_LUN
    e.li(R_V1, 36)
    a.label("tsc_minx")                # len = min(xfer, V1)
    a.mov(R_V0, R_M2)
    e.br_if(R_V0, "<=u", Reg(R_V1), "tsc_setlen")
    a.mov(R_V0, R_V1)
    a.br("tsc_setlen")
    a.label("tsc_rs")
    e.li(R_A1, SENSE_LUN_NOT_SUPPORTED)
    e.br_if(R_M1, "!=", 0, "tsc_rs_b")
    e.li(R_A1, SENSE_NO)
    e.ld(R_V0, "dev_sense_len")
    e.br_if(R_V0, "==", 0, "tsc_rs_b")
    e.ld(R_A1, "dev_sense")
    a.label("tsc_rs_b")
    a.mov(R_A0, R_M2)
    cdb(R_A2, 1)
    a.andi(R_A2, R_A2, 1)              # 1 = descriptor
    e.call("scsi_build_sense_buf")
    a.mov(R_M1, R_V0)
    e.ld(R_V1, "dev_sense_is_ua")
    e.br_if(R_V1, "==", 0, "tsc_rs_c")
    e.sti("dev_sense_len", 0)
    e.sti("dev_sense_is_ua", 0)
    a.label("tsc_rs_c")
    a.mov(R_V0, R_M1)
    a.label("tsc_setlen")
    e.st("rq_len", R_V0)
    a.label("tsc_fin")
    e.ld(R_V0, "rq_len")
    e.br_if(R_V0, "!=", 0, "tsc_ret")
    e.li(R_A0, GOOD)
    e.call("scsi_req_complete")
    a.br("tsc_ret0")
    a.label("tsc_ill")
    check(SENSE_INVALID_FIELD)
    a.label("tsc_ret0")
    e.li(R_V0, 0)
    a.label("tsc_ret")
    e.leave(R_M0, R_M1, R_M2)

    a.label("target_read_data")
    e.ld(R_A0, "rq_len")
    e.br_if(R_A0, "==", 0, "trd_c")
    e.sti("rq_len", 0)
    e.sti("ab_kind", 0)
    a.br("scsi_req_data")
    a.label("trd_c")
    e.li(R_A0, GOOD)
    a.br("scsi_req_complete")

    # scsi_build_sense_buf(R_A0 = size, R_A1 = packed sense, R_A2 = 1 descriptor) -> R_V0 = n
    # (writes the full sense at EBUF offset 0; only n bytes are ever transferred)
    a.label("scsi_build_sense_buf")
    e.enter(R_M0, R_M1, R_M2)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    a.mov(R_M2, R_A2)
    e.br_if(R_M2, "!=", 0, "sbs_desc")
    wb(0, 0x70)
    wb(7, 10)
    e.li(R_A0, 2)
    a.shri(R_A1, R_M1, 16)
    e.call("ebuf_wb")
    e.li(R_A0, 12)
    a.shri(R_A1, R_M1, 8)
    e.call("ebuf_wb")
    e.li(R_A0, 13)
    a.mov(R_A1, R_M1)
    e.call("ebuf_wb")
    e.li(R_V0, 18)
    a.br("sbs_min")
    a.label("sbs_desc")
    wb(0, 0x72)
    for i in (1, 2, 3):
        e.li(R_A0, i)
        a.shri(R_A1, R_M1, 8 * (3 - i)) if i < 3 else a.mov(R_A1, R_M1)
        e.call("ebuf_wb")
    e.li(R_V0, 8)
    a.label("sbs_min")
    e.br_if(R_V0, "<=u", Reg(R_M0), "sbs_ret")
    a.mov(R_V0, R_M0)
    a.label("sbs_ret")
    e.leave(R_M0, R_M1, R_M2)

    # ------------------------------------------------------------------ scsi_disk_emulate_reqops
    # ebuf_w32be(R_A0 = off, R_A1 = value)
    a.label("ebuf_w32be")
    e.enter(R_M0, R_M1)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    for k in range(4):
        a.addi(R_A0, R_M0, k)
        a.shri(R_A1, R_M1, 24 - 8 * k) if k < 3 else a.mov(R_A1, R_M1)
        e.call("ebuf_wb")
    e.leave(R_M0, R_M1)

    vpd = _vpd_templates()
    std_inq = _std_inquiry_template()

    a.label("emul_send_command")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)
    e.ld(R_M0, "rq_op")
    e.ld(R_M2, "rq_xfer")
    e.sti("ab_kind", 0)
    e.br_if(R_M2, ">u", 65536, "esc_ill")
    e.li(R_A0, 0)
    e.li(R_A1, EBUF_BYTES // 4)
    e.call("ebuf_zero")
    cdb(R_M1, 1)
    sw = [
        (OP_TUR, "esc_fin"), (OP_INQUIRY, "esc_inq"), (OP_MODE_SENSE, "esc_ms"),
        (OP_MODE_SENSE_10, "esc_ms"), (OP_READ_TOC, "esc_ill"), (OP_RESERVE, "esc_rsv"),
        (OP_RELEASE, "esc_rsv"), (OP_RESERVE_10, "esc_rsv10"), (OP_RELEASE_10, "esc_rsv10"),
        (OP_START_STOP, "esc_fin"), (OP_ALLOW_MEDIUM_REMOVAL, "esc_fin"),
        (OP_READ_CAPACITY_10, "esc_rc10"), (OP_REQUEST_SENSE, "esc_rs"),
        (OP_SAI_16, "esc_sai"), (OP_SYNCHRONIZE_CACHE, "esc_sync"), (OP_SEEK_10, "esc_seek"),
        (OP_MODE_SELECT, "esc_fin"), (OP_MODE_SELECT_10, "esc_fin"), (OP_UNMAP, "esc_fin"),
        (OP_WRITE_SAME_10, "esc_fin"), (OP_WRITE_SAME_16, "esc_fin"), (OP_FORMAT_UNIT, "esc_fin"),
        (OP_VERIFY_10, "esc_vfy"), (OP_VERIFY_12, "esc_vfy"), (OP_VERIFY_16, "esc_vfy"),
    ] + [(op, "esc_ill") for op in ROM_ONLY_OPS]
    for op, lab in sw:
        e.br_if(R_M0, "==", op, lab)
    check(SENSE_INVALID_OPCODE)
    a.br("esc_ret0")

    a.label("esc_ill")
    e.call("scsi_illegal")
    a.label("esc_ret0")
    e.li(R_V0, 0)
    a.br("esc_ret")

    a.label("esc_rsv")
    e.br_bits(R_M1, 1, "esc_ill")
    a.br("esc_fin")
    a.label("esc_rsv10")
    e.br_bits(R_M1, 3, "esc_ill")
    a.br("esc_fin")
    a.label("esc_vfy")
    e.br_bits(R_M1, 6, "esc_ill")
    a.br("esc_fin")
    a.label("esc_sync")
    e.call("disk_flush")               # SYNCHRONIZE CACHE -> ATA FLUSH CACHE (durable writes)
    e.li(R_A0, GOOD)
    e.call("scsi_req_complete")
    a.br("esc_ret0")
    a.label("esc_seek")
    e.ld(R_V0, "rq_lba_lo")
    e.ld(R_V1, "dev_max_lba")
    e.br_if(R_V0, "<=u", Reg(R_V1), "esc_fin")
    check(SENSE_LBA_OUT_OF_RANGE)
    a.br("esc_ret0")

    a.label("esc_rs")                  # REQUEST SENSE without pending sense: NO SENSE
    e.li(R_A0, 4096)
    e.li(R_A1, SENSE_NO)
    a.andi(R_A2, R_M1, 1)
    e.call("scsi_build_sense_buf")
    a.br("esc_fin")

    a.label("esc_rc10")
    e.ld(R_V0, "dev_blocks")
    e.br_if(R_V0, "!=", 0, "esc_rc10a")
    check(SENSE_LUN_NOT_READY)
    a.br("esc_ret0")
    a.label("esc_rc10a")
    cdb(R_V1, 8)
    e.br_bits(R_V1, 1, "esc_rc10b")
    e.ld(R_V1, "rq_lba_lo")
    e.br_if(R_V1, "!=", 0, "esc_ill")
    a.label("esc_rc10b")
    a.addi(R_V0, R_V0, -1)
    e.st("dev_max_lba", R_V0)
    e.li(R_A0, 0)
    a.mov(R_A1, R_V0)
    e.call("ebuf_w32be")
    wb(6, 2)
    a.br("esc_fin")

    a.label("esc_sai")
    a.andi(R_V0, R_M1, 31)
    e.br_if(R_V0, "!=", 0x10, "esc_ill")
    e.ld(R_V0, "dev_blocks")
    e.br_if(R_V0, "!=", 0, "esc_sai_a")
    check(SENSE_LUN_NOT_READY)
    a.br("esc_ret0")
    a.label("esc_sai_a")
    cdb(R_V1, 14)
    e.br_bits(R_V1, 1, "esc_sai_b")
    e.ld(R_V1, "rq_lba_lo")
    e.ld(R_V2, "rq_lba_hi")
    a.or_(R_V1, R_V1, R_V2)
    e.br_if(R_V1, "!=", 0, "esc_ill")
    a.label("esc_sai_b")
    a.addi(R_V0, R_V0, -1)
    e.st("dev_max_lba", R_V0)
    e.li(R_A0, 4)
    a.mov(R_A1, R_V0)
    e.call("ebuf_w32be")
    wb(10, 2)
    wb(14, 0x80)                       # TPE (discard_granularity != 0)
    a.br("esc_fin")

    a.label("esc_inq")
    cdb(R_V0, 2)
    e.br_bits(R_M1, 1, "esc_inq_std", set_=False)
    for page, data in sorted(vpd.items()):
        nx = e.uid("vpd")
        e.br_if(R_V0, "!=", page, nx)
        _emit_fill_ebuf(e, data)
        a.br("esc_fin")
        a.label(nx)
    a.br("esc_ill")
    a.label("esc_inq_std")
    e.br_if(R_V0, "!=", 0, "esc_ill")
    _emit_fill_ebuf(e, std_inq)
    a.mov(R_V0, R_M2)                  # buflen = min(xfer, 256)
    e.li(R_V1, 256)
    e.br_if(R_V0, "<=u", Reg(R_V1), "esc_inq_b")
    a.mov(R_V0, R_V1)
    a.label("esc_inq_b")
    e.br_if(R_V0, "<=u", 36, "esc_fin")
    e.li(R_A0, 4)
    a.addi(R_A1, R_V0, -5)
    e.call("ebuf_wb")
    a.br("esc_fin")

    # MODE SENSE(6/10): M1 = cdb[1], M3 = page, M4 = page control, M5 = p
    a.label("esc_ms")
    cdb(R_V0, 2)
    a.andi(R_M3, R_V0, 0x3F)
    a.shri(R_M4, R_V0, 6)
    a.andi(R_M4, R_M4, 3)
    e.br_if(R_M0, "!=", OP_MODE_SENSE, "esc_ms10")
    wb(2, 0x10)                        # dpofua; writable
    e.li(R_M5, 4)
    a.br("esc_ms_bd")
    a.label("esc_ms10")
    wb(3, 0x10)
    e.li(R_M5, 8)
    a.label("esc_ms_bd")
    e.br_bits(R_M1, 8, "esc_ms_pc")    # DBD
    e.ld(R_V0, "dev_blocks")
    e.br_if(R_V0, "==", 0, "esc_ms_pc")
    e.li(R_A0, 3)
    e.br_if(R_M0, "==", OP_MODE_SENSE, "esc_ms_bdl")
    e.li(R_A0, 7)
    a.label("esc_ms_bdl")
    e.li(R_A1, 8)
    e.call("ebuf_wb")
    e.ld(R_V0, "dev_blocks")
    e.br_if(R_V0, "<=u", 0xFFFFFF, "esc_ms_nb")
    e.li(R_V0, 0)
    a.label("esc_ms_nb")
    a.mov(R_M1, R_V0)
    a.addi(R_A0, R_M5, 1)
    a.shri(R_A1, R_M1, 16)
    e.call("ebuf_wb")
    a.addi(R_A0, R_M5, 2)
    a.shri(R_A1, R_M1, 8)
    e.call("ebuf_wb")
    wb_r(R_M5, 3, R_M1)
    wb_ri(R_M5, 6, 2)
    a.addi(R_M5, R_M5, 8)
    a.label("esc_ms_pc")
    e.br_if(R_M4, "!=", 3, "esc_ms_pg")
    check(SENSE_SAVING_PARAMS)
    a.br("esc_ill")
    a.label("esc_ms_pg")
    e.br_if(R_M3, "!=", 0x3F, "esc_ms_one")
    for pg in MODE_PAGES:
        e.li(R_A0, pg)
        a.mov(R_A1, R_M4)
        a.mov(R_A2, R_M5)
        e.call("ms_page")
        a.mov(R_M5, R_V0)
    a.br("esc_ms_hdr")
    a.label("esc_ms_one")
    a.mov(R_A0, R_M3)
    a.mov(R_A1, R_M4)
    a.mov(R_A2, R_M5)
    e.call("ms_page")
    e.br_if(R_V0, "==", -1, "esc_ill")
    a.mov(R_M5, R_V0)
    a.label("esc_ms_hdr")
    e.br_if(R_M0, "!=", OP_MODE_SENSE, "esc_ms_hdr10")
    e.li(R_A0, 0)
    a.addi(R_A1, R_M5, -1)
    e.call("ebuf_wb")
    a.br("esc_fin")
    a.label("esc_ms_hdr10")
    a.addi(R_M5, R_M5, -2)
    e.li(R_A0, 0)
    a.shri(R_A1, R_M5, 8)
    e.call("ebuf_wb")
    e.li(R_A0, 1)
    a.mov(R_A1, R_M5)
    e.call("ebuf_wb")

    a.label("esc_fin")
    e.st("rq_iov_len", R_M2)
    e.br_if(R_M2, "!=", 0, "esc_fin2")
    e.li(R_A0, GOOD)
    e.call("scsi_req_complete")
    a.label("esc_fin2")
    a.mov(R_V0, R_M2)
    e.ld(R_V1, "rq_mode")
    e.br_if(R_V1, "!=", XFER_TO_DEV, "esc_ret")
    a.sub(R_V0, 63, R_V0)
    a.label("esc_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)

    # ms_page(R_A0 = page, R_A1 = page control (1 = changeable), R_A2 = EBUF offset)
    #   -> R_V0 = offset past the page, or -1 (page not supported by scsi-hd)
    a.label("ms_page")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    a.mov(R_M0, R_A0)
    a.mov(R_M2, R_A2)
    e.li(R_M1, 0)
    e.br_if(R_A1, "!=", 1, "msp_c")
    e.li(R_M1, 1)
    a.label("msp_c")
    plen = {0x00: 2, 0x01: 10, 0x04: 0x16, 0x05: 0x1E, 0x08: 0x12}
    for pg in MODE_PAGES:
        e.br_if(R_M0, "==", pg, f"msp_{pg}")
    e.li(R_V0, -1)
    e.leave(R_M0, R_M1, R_M2, R_M3)

    def body(k: int, val: int) -> None:
        wb_ri(R_M2, 2 + k, val)

    def body_r(k: int, reg: int, shift: int = 0) -> None:
        a.addi(R_A0, R_M2, 2 + k)
        if shift:
            a.shri(R_A1, reg, shift)
        else:
            a.mov(R_A1, reg)
        e.call("ebuf_wb")

    for pg in MODE_PAGES:
        a.label(f"msp_{pg}")
        wb_ri(R_M2, 0, pg)
        wb_ri(R_M2, 1, plen[pg])
        skip = e.uid("msp")
        if pg == 0x00:
            e.br_if(R_M1, "==", 0, skip)
            body(0, 0xFF)
            body(1, 0xFF)
        elif pg == 0x01:
            e.br_if(R_M1, "!=", 0, skip)
            body(0, 0x80)
        elif pg == 0x04:
            e.br_if(R_M1, "!=", 0, skip)
            e.ld(R_M3, "dev_cyls")
            for base in (0, 4, 7):
                body_r(base, R_M3, 16)
                body_r(base + 1, R_M3, 8)
                body_r(base + 2, R_M3)
            e.ld(R_V0, "dev_heads")
            body_r(3, R_V0)
            body(11, 200)
            for k in (12, 13, 14):
                body(k, 0xFF)
            body(18, 5400 >> 8)
            body(19, 5400 & 0xFF)
        elif pg == 0x05:
            e.br_if(R_M1, "!=", 0, skip)
            body(0, 5000 >> 8)
            body(1, 5000 & 0xFF)
            e.ld(R_V0, "dev_heads")
            body_r(2, R_V0)
            e.ld(R_V0, "dev_secs")
            body_r(3, R_V0)
            body(4, 2)
            e.ld(R_M3, "dev_cyls")
            for base in (6, 8, 10):
                body_r(base, R_M3, 8)
                body_r(base + 1, R_M3)
            for k in (13, 14, 16, 17, 18):
                body(k, 1)
            body(26, 5400 >> 8)
            body(27, 5400 & 0xFF)
        elif pg == 0x08:
            e.br_if(R_M1, "!=", 0, f"msp8_w")
            e.ld(R_V0, "dev_wce")
            e.br_if(R_V0, "==", 0, skip)
            a.label("msp8_w")
            body(0, 4)
        a.label(skip)
        a.addi(R_V0, R_M2, 2 + plen[pg])
        e.leave(R_M0, R_M1, R_M2, R_M3)

    a.label("emul_read_data")
    e.ld(R_A0, "rq_iov_len")
    e.br_if(R_A0, "==", 0, "erdd_c")
    e.sti("rq_iov_len", 0)
    e.sti("ab_kind", 0)
    a.br("scsi_req_data")
    a.label("erdd_c")
    e.li(R_A0, GOOD)
    a.br("scsi_req_complete")

    a.label("emul_write_data")
    e.ld(R_A0, "rq_iov_len")
    e.br_if(R_A0, "==", 0, "ewdd_c")
    e.sti("rq_iov_len", 0)
    e.sti("ab_kind", 0)
    a.br("scsi_req_data")
    a.label("ewdd_c")
    e.ld(R_V0, "rq_op")
    e.br_if(R_V0, "==", OP_MODE_SELECT, "mode_select")
    e.br_if(R_V0, "==", OP_MODE_SELECT_10, "mode_select")
    for op in (OP_VERIFY_10, OP_VERIFY_12, OP_VERIFY_16):
        e.br_if(R_V0, "==", op, "ewdd_vfy")
    e.li(R_A0, GOOD)                   # UNMAP / WRITE SAME (simplified) / FORMAT UNIT
    a.br("scsi_req_complete")
    a.label("ewdd_vfy")
    e.ld(R_V0, "rq_status")
    e.br_if(R_V0, "!=", -1, "ewdd_ret")
    e.li(R_A0, SENSE_INVALID_FIELD)
    a.br("scsi_check_condition")
    a.label("ewdd_ret")
    a.ret()

    def rb(d: int, off_reg: int, k: int = 0) -> None:
        a.addi(R_A0, off_reg, k)
        e.call("ebuf_rb")
        if d != R_V0:
            a.mov(d, R_V0)

    # mode_select (scsi_disk_emulate_mode_select; PF/SP check off by the Apple quirk;
    # block-descriptor block-size changes are ignored)
    a.label("mode_select")
    e.enter(R_M0, R_M1, R_M2)
    e.ld(R_M0, "rq_op")
    e.ld(R_M1, "rq_xfer")
    e.li(R_M2, 4)
    e.br_if(R_M0, "==", OP_MODE_SELECT, "msel_h")
    e.li(R_M2, 8)
    a.label("msel_h")
    e.br_if(R_M1, "<u", Reg(R_M2), "msel_plen")
    e.br_if(R_M0, "!=", OP_MODE_SELECT, "msel_bd10")
    e.li(R_A0, 3)
    e.call("ebuf_rb")
    a.mov(R_M0, R_V0)
    a.br("msel_bd")
    a.label("msel_bd10")
    e.li(R_A0, 6)
    e.call("ebuf_rb")
    a.shli(R_M0, R_V0, 8)
    e.li(R_A0, 7)
    e.call("ebuf_rb")
    a.or_(R_M0, R_M0, R_V0)
    a.label("msel_bd")                 # M0 = bd_len, M1 = length, M2 = off
    a.sub(R_M1, R_M1, R_M2)
    e.br_if(R_M1, "<", Reg(R_M0), "msel_plen")
    e.br_if(R_M0, "==", 0, "msel_ok")
    e.br_if(R_M0, "!=", 8, "msel_param")
    a.label("msel_ok")
    a.sub(R_M1, R_M1, R_M0)
    a.add(R_M2, R_M2, R_M0)
    for chg in (0, 1):
        a.mov(R_A0, R_M2)
        a.mov(R_A1, R_M1)
        e.li(R_A2, chg)
        e.call("ms_pages")
        e.br_if(R_V0, "!=", 0, "msel_ret")
    e.li(R_A0, GOOD)
    e.call("scsi_req_complete")
    a.br("msel_ret")
    a.label("msel_plen")
    check(SENSE_INVALID_PARAM_LEN)
    a.br("msel_ret")
    a.label("msel_param")
    check(SENSE_INVALID_PARAM)
    a.label("msel_ret")
    e.leave(R_M0, R_M1, R_M2)

    # ms_pages(R_A0 = off, R_A1 = length, R_A2 = change) -> R_V0 = 0 / -1 (check condition sent)
    a.label("ms_pages")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    a.mov(R_M2, R_A2)
    a.label("msps_lp")
    e.li(R_V0, 0)
    e.br_if(R_M1, "<=", 0, "msps_ret")
    rb(R_M3, R_M0)
    e.br_bits(R_M3, 0x40, "msps_sub")
    e.br_if(R_M1, "<", 2, "msps_plen")
    rb(R_M4, R_M0, 1)
    a.addi(R_M0, R_M0, 2)
    a.addi(R_M1, R_M1, -2)
    a.br("msps_pg")
    a.label("msps_sub")
    e.br_if(R_M1, "<", 4, "msps_plen")
    rb(R_V0, R_M0, 1)
    e.br_if(R_V0, "!=", 0, "msps_param")
    rb(R_M4, R_M0, 2)
    a.shli(R_M4, R_M4, 8)
    rb(R_V0, R_M0, 3)
    a.or_(R_M4, R_M4, R_V0)
    a.addi(R_M0, R_M0, 4)
    a.addi(R_M1, R_M1, -4)
    a.label("msps_pg")                 # M3 = page byte, M4 = page_len
    a.andi(R_M3, R_M3, 0x3F)
    e.br_if(R_M4, ">", Reg(R_M1), "msps_plen")
    e.br_if(R_M2, "!=", 0, "msps_apply")
    a.mov(R_A0, R_M3)
    a.mov(R_A1, R_M0)
    a.mov(R_A2, R_M4)
    e.call("check_mode_select")
    e.br_if(R_V0, "!=", 0, "msps_param")
    a.br("msps_next")
    a.label("msps_apply")
    e.br_if(R_M3, "!=", 8, "msps_next")
    e.br_if(R_M4, "==", 0, "msps_next")
    rb(R_V0, R_M0)
    a.shri(R_V0, R_V0, 2)
    a.andi(R_V0, R_V0, 1)
    e.st("dev_wce", R_V0)
    a.label("msps_next")
    a.add(R_M0, R_M0, R_M4)
    a.sub(R_M1, R_M1, R_M4)
    a.br("msps_lp")
    a.label("msps_plen")
    check(SENSE_INVALID_PARAM_LEN)
    e.li(R_V0, -1)
    a.br("msps_ret")
    a.label("msps_param")
    check(SENSE_INVALID_PARAM)
    e.li(R_V0, -1)
    a.label("msps_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4)

    # check_mode_select(R_A0 = page, R_A1 = off of the page body, R_A2 = inlen) -> R_V0 0/-1
    a.label("check_mode_select")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    a.addi(R_M2, R_A2, 2)              # expected_len
    e.br_if(R_M2, ">u", 256, "cms_bad")
    e.br_if(R_M0, "==", 0x3F, "cms_bad")
    e.li(R_A0, MS_SCR_CUR)
    e.li(R_A1, (EBUF_BYTES - MS_SCR_CUR) // 4)
    e.call("ebuf_zero")
    a.mov(R_A0, R_M0)
    e.li(R_A1, 0)
    e.li(R_A2, MS_SCR_CUR)
    e.call("ms_page")
    e.br_if(R_V0, "==", -1, "cms_bad")
    e.addi(R_V0, R_V0, -MS_SCR_CUR)
    e.br_if(R_M2, ">u", Reg(R_V0), "cms_bad")
    a.mov(R_A0, R_M0)
    e.li(R_A1, 1)
    e.li(R_A2, MS_SCR_CHG)
    e.call("ms_page")
    e.li(R_M3, 2)
    a.label("cms_lp")
    e.br_if(R_M3, ">=u", Reg(R_M2), "cms_ok")
    e.addi(R_A0, R_M3, MS_SCR_CUR)
    e.call("ebuf_rb")
    a.mov(R_M0, R_V0)
    a.add(R_A0, R_M1, R_M3)
    a.addi(R_A0, R_A0, -2)
    e.call("ebuf_rb")
    a.xor(R_M0, R_M0, R_V0)
    e.addi(R_A0, R_M3, MS_SCR_CHG)
    e.call("ebuf_rb")
    a.andn(R_M0, R_M0, R_V0)
    e.br_if(R_M0, "!=", 0, "cms_bad")
    a.addi(R_M3, R_M3, 1)
    a.br("cms_lp")
    a.label("cms_ok")
    e.li(R_V0, 0)
    e.leave(R_M0, R_M1, R_M2, R_M3)
    a.label("cms_bad")
    e.li(R_V0, -1)
    e.leave(R_M0, R_M1, R_M2, R_M3)

    # ------------------------------------------------------------------ geometry / init
    # scsi_geometry: hd_geometry_guess from sector 0 + disk_blocks -> dev_cyls/heads/secs
    a.label("scsi_geometry")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    e.ld(R_M0, "dev_blocks")
    e.li(R_A0, 0)
    e.call("disk_read_sector")

    def sb(d: int, off: int, reg: int | None = None) -> None:
        if reg is None:
            e.li(R_A0, off)
        else:
            a.addi(R_A0, reg, off)
        e.call("agb_hit")
        if d != R_V0:
            a.mov(d, R_V0)

    sb(R_V0, 510)
    e.br_if(R_V0, "!=", 0x55, "sg_guess")
    sb(R_V0, 511)
    e.br_if(R_V0, "!=", 0xAA, "sg_guess")
    e.li(R_M1, 0x1BE)
    a.label("sg_lp")
    e.br_if(R_M1, ">=u", 0x1FE, "sg_guess")
    sb(R_M2, 5, R_M1)                  # end_head
    e.br_if(R_M2, "==", 0, "sg_next")
    sb(R_V0, 12, R_M1)
    a.mov(R_M3, R_V0)
    for k in (13, 14, 15):
        sb(R_V0, k, R_M1)
        a.or_(R_M3, R_M3, R_V0)        # nr_sects != 0 ?
    e.br_if(R_M3, "==", 0, "sg_next")
    sb(R_M3, 6, R_M1)
    a.andi(R_M3, R_M3, 63)             # sectors
    e.br_if(R_M3, "==", 0, "sg_next")
    a.addi(R_M2, R_M2, 1)              # heads
    a.mov(R_A0, R_M2)
    a.mov(R_A1, R_M3)
    e.call("io_umul32")
    a.mov(R_A1, R_V0)
    a.mov(R_A0, R_M0)
    e.call("io_udiv32")                # cylinders
    e.br_if(R_V0, "==", 0, "sg_next")
    e.br_if(R_V0, ">u", 16383, "sg_next")
    e.br_if(R_M2, ">u", 16, "sg_guess")
    e.st("dev_cyls", R_V0)
    e.st("dev_heads", R_M2)
    e.st("dev_secs", R_M3)
    e.leave(R_M0, R_M1, R_M2, R_M3)
    a.label("sg_next")
    a.addi(R_M1, R_M1, 16)
    a.br("sg_lp")
    a.label("sg_guess")
    a.mov(R_A0, R_M0)
    e.li(R_A1, 16 * 63)
    e.call("io_udiv32")
    e.br_if(R_V0, "<=u", 16383, "sg_g1")
    e.li(R_V0, 16383)
    a.label("sg_g1")
    e.br_if(R_V0, ">=u", 2, "sg_g2")
    e.li(R_V0, 2)
    a.label("sg_g2")
    e.st("dev_cyls", R_V0)
    e.sti("dev_heads", 16)
    e.sti("dev_secs", 63)
    e.leave(R_M0, R_M1, R_M2, R_M3)

    # esp_scsi_init: optab, ESP hard reset, scsi-hd realize + reset
    a.label("esp_scsi_init")
    e.enter()
    for op, desc in sorted(_scsi_opcode_table().items()):
        e.sti("scsi_optab", desc, op, tmp=R_V0)
    e.call("esp_hard_reset")
    e.li(R_V0, 0)
    a.movl(R_V1, QCFG_ADDR)
    a.ld32_phys(R_V2, R_V1)
    e.br_if(R_V2, "!=", 0x51445241, "esi_nodisk")
    a.addi(R_TMP, R_V1, QCFG_OFF["disk_mode"])
    a.ld32_phys(R_V0, R_TMP)
    a.addi(R_TMP, R_V1, QCFG_OFF["disk_blocks"])
    a.ld32_phys(R_V2, R_TMP)
    e.st("dev_blocks", R_V2)
    e.br_if(R_V2, "!=", 0, "esi_nodisk")
    e.li(R_V0, QDISK_NONE)
    a.label("esi_nodisk")
    e.st("dev_mode", R_V0)
    e.br_if(R_V0, "==", QDISK_NONE, "esi_ret")
    e.sti("dev_present", 1)
    e.sti("dev_wce", 1)
    e.call("scsi_dev_reset")
    e.call("scsi_geometry")
    a.label("esi_ret")
    e.leave()


# =============================================================================
# DAFB (quadra.py MacFB = hw/display/macfb.c) + framebuffer blit
# =============================================================================

MACFB_DISPLAY_APPLE_21_COLOR, MACFB_DISPLAY_VGA = 0, 13
DAFB_INTR_VBL_PERIOD_NS = 16625800
BLIT_PERIOD_NS = 33_000_000


def _macfb_tables():
    import quadra as q

    return q.MACFB_MODE_TABLE, q.MACFB_SENSE_TABLE


def emit_dafb(e: E) -> None:
    a = e.a
    modes, senses = _macfb_tables()

    def reg(d: int, off: int) -> None:
        e.ld(d, "dafb_regs", off >> 2)

    # dafb_mode_params(R_A0 = mode index) -> V0 depth, V1 width, V2 height, V3 stride, V4 offset
    a.label("dafb_mode_params")
    for i, m in enumerate(modes):
        nx = e.uid("dmp")
        e.br_if(R_A0, "!=", i, nx)
        e.li(R_V0, m[1])
        e.li(R_V1, m[4])
        e.li(R_V2, m[5])
        e.li(R_V3, m[6])
        e.li(R_V4, m[7])
        a.ret()
        a.label(nx)
    e.li(R_V0, 0)
    a.ret()

    # dafb_init: mode from QCFG (mac_width/height/depth; default 640x480x8), regs, reset
    a.label("dafb_init")
    e.enter(R_M0, R_M1, R_M2)
    a.movl(R_V1, QCFG_ADDR)
    a.ld32_phys(R_V0, R_V1)
    e.li(R_M0, 640)
    e.li(R_M1, 480)
    e.li(R_M2, 8)
    e.br_if(R_V0, "!=", 0x51445241, "dfi_def")
    for reg_, key in ((R_M0, "mac_width"), (R_M1, "mac_height"), (R_M2, "mac_depth")):
        a.addi(R_TMP, R_V1, QCFG_OFF[key])
        a.ld32_phys(reg_, R_TMP)
    for key, fld in (("fb_phys", "dafb_fb_phys"), ("fb_stride", "dafb_fb_stride"),
                     ("fb_width", "dafb_fb_w"), ("fb_height", "dafb_fb_h")):
        a.addi(R_TMP, R_V1, QCFG_OFF[key])
        a.ld32_phys(R_V0, R_TMP)
        e.st(fld, R_V0)
    a.label("dfi_def")
    # type: APPLE_21_COLOR for 1152x870, PANEL for a native panel size (ROM patched by the
    # loader, quadra_panel.patch_rom_dafb_panel), else VGA
    e.li(R_V3, MACFB_DISPLAY_VGA)
    e.br_if(R_M0, "!=", 1152, "dfi_p")
    e.br_if(R_M1, "!=", 870, "dfi_p")
    e.li(R_V3, MACFB_DISPLAY_APPLE_21_COLOR)
    a.label("dfi_p")
    for pw, ph in PANEL_SIZES:
        nx = e.uid("dfp")
        e.br_if(R_M0, "!=", pw, nx)
        e.br_if(R_M1, "!=", ph, nx)
        e.li(R_V3, MACFB_DISPLAY_PANEL)
        a.label(nx)
    a.label("dfi_t")
    e.st("dafb_type", R_V3)
    e.li(R_V4, 3)                       # 640x480x8 fallback (index 3)
    for i, m in enumerate(modes):
        nx = e.uid("dfm")
        e.br_if(R_V3, "!=", m[0], nx)
        e.br_if(R_M0, "!=", m[4], nx)
        e.br_if(R_M1, "!=", m[5], nx)
        e.br_if(R_M2, "!=", m[1], nx)
        e.li(R_V4, i)
        a.br("dfi_m")
        a.label(nx)
    e.li(R_V3, MACFB_DISPLAY_VGA)
    e.st("dafb_type", R_V3)
    a.label("dfi_m")
    e.st("dafb_mode", R_V4)
    for i, m in enumerate(modes):
        nx = e.uid("dfc")
        e.br_if(R_V4, "!=", i, nx)
        e.sti("dafb_regs", m[2], 2)
        e.sti("dafb_regs", m[3], 3)
        a.label(nx)
    # reset: palette_current = 0; palette[i] = 255 - i (gray); VRAM is zeroed by the loader
    e.sti("dafb_pal_cur", 0)
    a.movl(R_V0, e.L["pal"])
    a.movl(R_V1, e.L["pal_xrgb"])
    e.li(R_V2, 255)
    a.label("dfi_pal")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    a.shli(R_V3, R_V2, 8)
    a.or_(R_V3, R_V3, R_V2)
    a.shli(R_V3, R_V3, 8)
    a.or_(R_V3, R_V3, R_V2)
    a.st32_cms(R_V1, R_V3)
    a.addi(R_V1, R_V1, 4)
    a.addi(R_V2, R_V2, -1)
    e.br_if(R_V2, ">=", 0, "dfi_pal")
    e.sti("dafb_pal_ver", 1)
    e.sti("dafb_drawn_ver", 0)
    e.sti("dafb_drawn_mode", -1)
    e.sti("t_blit_lo", 0)
    e.sti("t_blit_hi", 0)
    e.sti("dafb_fb_bank", -1)
    e.ld(R_V0, "cfg_flags")
    a.shri(R_V0, R_V0, 1)               # QCFG_F_QEMU_EXIT -> banked VBE window
    a.andi(R_V0, R_V0, 1)
    e.st("dafb_fb_kind", R_V0)
    a.movl(R_V1, QCFG_ADDR + QCFG_OFF["flags"])
    a.ld32_phys(R_V0, R_V1)
    e.br_bits(R_V0, QCFG_F_COM1_TRACE, "dfi_ret", set_=False)
    a.emit_com1_lit_str("Q:FB ")
    for fld in ("dafb_fb_phys", "dafb_fb_stride", "dafb_fb_w", "dafb_fb_h", "dafb_mode"):
        e.ld(R_A0, fld)
        e.call("com1_hex32")
        a.emit_com1_lit_str(" ")
    a.emit_com1_lit_str("\r\n")
    a.label("dfi_ret")
    if getattr(a, "PANEL8", False):
        e.call("p8_init")
    e.leave(R_M0, R_M1, R_M2)

    # dafb_update_irq: irq.set(STAT & MASK)
    a.label("dafb_update_irq")
    reg(R_V0, 0x108)
    reg(R_V1, 0x104)
    a.and_(R_V0, R_V0, R_V1)
    e.li(R_A1, 0)
    e.br_if(R_V0, "==", 0, "dui_s")
    e.li(R_A1, 1)
    a.label("dui_s")
    e.li(R_A0, VIA2_IN_NUBUS_VIDEO)
    a.br("via2_set_in")

    # dafb_next_vbl(R_A0 = now lo, R_A1 = now hi) -> t_vbl = (now + P) // P * P
    a.label("dafb_arm_vbl")
    e.enter()
    e.li(R_V2, DAFB_INTR_VBL_PERIOD_NS)
    e.li(R_V3, 0)
    e.add64(R_A0, R_A1, R_A0, R_A1, R_V2, R_V3)
    e.li(R_A2, 0)
    e.li(R_V3, DAFB_INTR_VBL_PERIOD_NS)
    e.call("io_udiv96")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_V1)
    e.li(R_A2, DAFB_INTR_VBL_PERIOD_NS)
    e.call("io_mul64x32")
    e.st("t_vbl_lo", R_V0)
    e.st("t_vbl_hi", R_V1)
    e.leave()

    # VBL timer (io_poll dispatches expired timers in deadline order; poll_lo/hi = now)
    # dafb_vbl_fire: VBL timer expired (io_poll dispatches in deadline order)
    a.label("dafb_vbl_fire")
    e.enter()
    e.ld(R_V0, "hud_vbl")
    a.addi(R_V0, R_V0, 1)
    e.st("hud_vbl", R_V0)
    reg(R_V0, 0x108)
    a.ori(R_V0, R_V0, 4)
    e.st("dafb_regs", R_V0, 0x108 >> 2)
    e.call("dafb_update_irq")
    e.ld(R_A0, "poll_lo")
    e.ld(R_A1, "poll_hi")
    e.call("dafb_arm_vbl")
    e.leave()

    # ------------------------------------------------------------------ registers
    # dafb_rd(R_A0 = off, R_A2 = size) -> R_V0
    a.label("dafb_rd")
    e.br_if(R_A0, "==", 0x1C, "drd_sense")
    e.li(R_V0, 0)
    e.br_if(R_A0, "<u", 0x200, "drd_reg")
    e.br_if(R_A0, "<u", 0x210, "drd_ret")
    e.br_if(R_A0, ">u", 0x213, "drd_ret")
    e.ld(R_V1, "dafb_pal_cur")
    e.ldx(R_V0, "pal", R_V1)
    a.addi(R_V1, R_V1, 1)
    e.br_if(R_V1, "<u", 768, "drd_pc")
    e.li(R_V1, 0)
    a.label("drd_pc")
    e.st("dafb_pal_cur", R_V1)
    a.br("drd_ret")
    a.label("drd_reg")
    a.shri(R_V1, R_A0, 2)
    e.ldx(R_V0, "dafb_regs", R_V1)
    a.br("drd_mask")
    a.label("drd_sense")
    reg(R_V1, 0x1C)
    a.xori(R_V1, R_V1, 7)
    a.andi(R_V1, R_V1, 7)               # ~reg & 7
    e.ld(R_V2, "dafb_type")
    e.li(R_V0, 0)
    for t, sb, ext in (senses[MACFB_DISPLAY_VGA], senses[MACFB_DISPLAY_APPLE_21_COLOR],
                       senses[MACFB_DISPLAY_PANEL]):
        nx = e.uid("dsn")
        e.br_if(R_V2, "!=", t, nx)
        if sb == 7:
            for bit, m in ((1, 3), (2, 6), (4, 5)):
                if ext & bit:
                    continue
                sk = e.uid("dsb")
                e.br_bits(R_V1, m, sk, set_=False)
                e.ori(R_V0, R_V1, m)
                a.label(sk)
        else:
            e.ori(R_V0, R_V1, (~sb) & 7)
        a.br("drd_mask")
        a.label(nx)
    a.label("drd_mask")
    e.br_if(R_A2, ">=u", 4, "drd_ret")
    e.li(R_V1, 0xFF)
    e.br_if(R_A2, "==", 1, "drd_m")
    e.li(R_V1, 0xFFFF)
    a.label("drd_m")
    a.and_(R_V0, R_V0, R_V1)
    a.label("drd_ret")
    a.ret()

    # dafb_wr(R_A0 = off, R_A1 = value, R_A2 = size)
    a.label("dafb_wr")
    e.br_if(R_A2, ">=u", 4, "dwr_v")
    e.li(R_V1, 0xFF)
    e.br_if(R_A2, "==", 1, "dwr_m")
    e.li(R_V1, 0xFFFF)
    a.label("dwr_m")
    a.and_(R_A1, R_A1, R_V1)
    a.label("dwr_v")
    e.br_if(R_A0, "==", 0, "dwr_reg")
    e.br_if(R_A0, "==", 4, "dwr_reg")
    e.br_if(R_A0, "<u", 8, "dwr_lo")
    e.br_if(R_A0, "<=u", 0xF, "dwr_ctrl")
    e.br_if(R_A0, "==", 0x1C, "dwr_reg")
    e.br_if(R_A0, "==", 0x104, "dwr_mask")
    e.br_if(R_A0, "==", 0x10C, "dwr_clear")
    e.br_if(R_A0, "==", 0x200, "dwr_lutidx")
    e.br_if(R_A0, "<u", 0x200, "dwr_reg")
    e.br_if(R_A0, "<u", 0x210, "dwr_ret")
    e.br_if(R_A0, "<=u", 0x213, "dwr_lut")
    a.label("dwr_ret")
    a.ret()
    a.label("dwr_lo")
    a.label("dwr_reg")
    a.shri(R_V1, R_A0, 2)
    e.stx("dafb_regs", R_V1, R_A1)
    a.ret()
    a.label("dwr_ctrl")
    a.shri(R_V1, R_A0, 2)
    e.stx("dafb_regs", R_V1, R_A1)
    e.br_if(R_A1, "==", 0, "dwr_ret")
    # _mode_write
    reg(R_V0, 0x8)
    a.andl(R_V0, R_V0, 0xFF)
    reg(R_V1, 0xC)
    a.andl(R_V1, R_V1, 0xFF)
    e.ld(R_V2, "dafb_type")
    for i, m in enumerate(modes):
        nx = e.uid("dmw")
        e.br_if(R_V2, "!=", m[0], nx)
        e.br_if(R_V0, "!=", m[2] & 0xFF, nx)
        e.br_if(R_V1, "!=", m[3] & 0xFF, nx)
        e.sti("dafb_mode", i)
        a.ret()
        a.label(nx)
    a.ret()
    a.label("dwr_mask")
    e.st("dafb_regs", R_A1, 0x104 >> 2)
    e.br_bits(R_A1, 4, "dwr_arm")
    e.sti("t_vbl_lo", -1)
    e.sti("t_vbl_hi", -1)
    a.ret()
    a.label("dwr_arm")
    e.enter()
    e.call("plat_now")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_V1)
    e.call("dafb_arm_vbl")
    e.leave()
    a.label("dwr_clear")
    reg(R_V0, 0x108)
    e.clr_bits(R_V0, R_V0, 4)
    e.st("dafb_regs", R_V0, 0x108 >> 2)
    a.br("dafb_update_irq")
    a.label("dwr_lutidx")
    a.andl(R_V0, R_A1, 0xFF)
    a.shli(R_V1, R_V0, 1)
    a.add(R_V0, R_V0, R_V1)
    e.st("dafb_pal_cur", R_V0)
    a.ret()
    a.label("dwr_lut")
    e.ld(R_V1, "dafb_pal_cur")
    a.andl(R_V0, R_A1, 0xFF)
    e.stx("pal", R_V1, R_V0)
    # refresh pal_xrgb[pal_cur / 3]
    e.li(R_V2, 0)                       # V2 = index, V3 = pal_cur - 3*index
    a.mov(R_V3, R_V1)
    a.label("dwl_div")
    e.br_if(R_V3, "<u", 3, "dwl_dd")
    a.addi(R_V3, R_V3, -3)
    a.addi(R_V2, R_V2, 1)
    e.br_if(R_V3, ">=u", 3, "dwl_div")
    a.label("dwl_dd")
    a.sub(R_V3, R_V1, R_V3)             # first byte of the entry
    e.ldx(R_V4, "pal", R_V3)
    a.addi(R_V3, R_V3, 1)
    e.ldx(R_V5, "pal", R_V3)
    a.shli(R_V4, R_V4, 8)
    a.or_(R_V4, R_V4, R_V5)
    a.addi(R_V3, R_V3, 1)
    e.ldx(R_V5, "pal", R_V3)
    a.shli(R_V4, R_V4, 8)
    a.or_(R_V4, R_V4, R_V5)
    e.stx("pal_xrgb", R_V2, R_V4)
    e.ld(R_V0, "dafb_pal_ver")
    a.addi(R_V0, R_V0, 1)
    e.st("dafb_pal_ver", R_V0)
    a.addi(R_V1, R_V1, 1)
    e.br_if(R_V1, "<u", 768, "dwl_pc")
    e.li(R_V1, 0)
    a.label("dwl_pc")
    e.st("dafb_pal_cur", R_V1)
    a.ret()

    emit_blit(e)
    if getattr(a, "PANEL8", False):
        emit_panel8(e)


def emit_blit(e: E) -> None:
    """Framebuffer blit: diff guest VRAM against the shadow, convert, store to the host LFB."""
    a = e.a
    panel8 = getattr(a, "PANEL8", False)

    # dafb_blit_check (from io_poll, after the timers): pace + blit
    a.label("dafb_blit_check")
    e.ld(R_V0, "cfg_flags")
    e.br_bits(R_V0, QCFG_F_FB, "dbc_ret", set_=False)
    e.ld(R_V0, "dafb_fb_phys")
    e.br_if(R_V0, "==", 0, "dbc_ret")
    if JIT_TIME and getattr(a, "JIT", False):
        a.ld_st(R_V0, OFF_J["AB"])
        e.br_bits(R_V0, AB_NOBLIT, "dbc_ret")
    e.ld(R_V0, "poll_lo")
    e.ld(R_V1, "poll_hi")
    e.ld(R_V2, "t_blit_lo")
    e.ld(R_V3, "t_blit_hi")
    e.br64_lt(R_V0, R_V1, R_V2, R_V3, "dbc_ret")
    e.li(R_V2, BLIT_PERIOD_NS)
    e.li(R_V3, 0)
    e.add64(R_V0, R_V1, R_V0, R_V1, R_V2, R_V3)
    e.st("t_blit_lo", R_V0)
    e.st("t_blit_hi", R_V1)
    # The blit may take longer than the period (full redraw of a large screen).  Were the next one due
    # at once, every poll would redraw.  The Mac OS driver's CLUT load then got 7 instructions per
    # redraw: 256 entries, each a reason for a full redraw and each with a VIA1 read, which asks for a
    # poll if a timer has expired.  So the guest gets at least as much time as the blit took (none on
    # the instruction clock).
    e.enter()
    e.call("dafb_blit")
    e.call("plat_now")
    e.ld(R_V2, "poll_lo")
    a.sub(R_V2, R_V0, R_V2)
    if getattr(a, "JIT", False):
        a.movl(R_TMP, rec_addr("DUR"))
        a.st32_cms(R_TMP, R_V2)
    e.li(R_V3, 0)
    e.add64(R_V0, R_V1, R_V0, R_V1, R_V2, R_V3)
    e.ld(R_V2, "t_blit_lo")
    e.ld(R_V3, "t_blit_hi")
    e.br64_lt(R_V0, R_V1, R_V2, R_V3, "dbc_paced")
    e.st("t_blit_lo", R_V0)
    e.st("t_blit_hi", R_V1)
    a.label("dbc_paced")
    if getattr(a, "JIT", False):
        e.call("rec_blit")
    e.leave()
    a.label("dbc_ret")
    a.ret()

    def vga_store(off: int, val: int) -> None:
        """Host framebuffer store of pixel `val` at byte offset `off` (fb_store contract)."""
        a.mov(R_A0, off)
        a.mov(R_A1, val)
        e.call("fb_store")

    # fb_store(R_A0 = byte offset in the host framebuffer, R_A1 = XRGB8888 pixel)
    #   linear: sr8-paced uncached store to fb_phys + off (VAIO Radeon LFB)
    #   banked (emulator runs, QCFG_F_QEMU_EXIT): Bochs VBE 64 KiB bank window at 0xA0000
    #   (qemu-system-tm5 does not route TM5 stores to the std-VGA PCI LFB BAR)
    a.label("fb_store")
    if panel8:
        a.movl(R_TMP, p8_addr("ON"))
        a.ld32_cms(R_V0, R_TMP)
        e.br_if(R_V0, "!=", 0, "p8_store")
    e.ld(R_V0, "dafb_fb_kind")
    e.br_if(R_V0, "!=", 0, "fbs_banked")
    e.ld(R_V0, "dafb_fb_phys")
    a.add(R_V0, R_V0, R_A0)
    a.label("fbs_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "fbs_sr8")
    a.st32_vga(R_V0, R_A1, vga_sel=25)
    a.ret()
    a.label("fbs_banked")
    a.shri(R_V1, R_A0, 16)
    e.ld(R_V2, "dafb_fb_bank")
    e.br_if(R_V1, "==", Reg(R_V2), "fbs_bank_ok")
    e.enter(R_M0, R_M1)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A1)
    e.st("dafb_fb_bank", R_V1)
    e.li(R_A0, 0x1CE)
    e.li(R_A2, 0x1D2)
    e.li(R_A1, 5)                       # VBE_DISPI_INDEX_BANK
    e.call("port_out16_sync")
    e.ld(R_A1, "dafb_fb_bank")
    e.li(R_A0, 0x1CF)
    e.li(R_A2, 0x1D3)
    e.call("port_out16_sync")
    a.mov(R_A0, R_M0)
    a.mov(R_A1, R_M1)
    e.call("fbs_bank_ok")
    e.leave(R_M0, R_M1)
    a.label("fbs_bank_ok")
    a.andl(R_V0, R_A0, 0xFFFF)
    a.addl(R_V0, R_V0, 0xA0000)
    a.label("fbs_sr8b")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "fbs_sr8b")
    a.st32_vga(R_V0, R_A1, vga_sel=25)
    a.ret()

    # dafb_blit: full redraw on mode/CLUT change, else only changed VRAM words.
    # Registers: T0 = vram row ptr (host phys), T1 = shadow row ptr, T2 = dst row ptr,
    #   T3 = words per row, T4 = rows, T5 = full flag, M0 = depth, M1 = visible width (px),
    #   M2 = VRAM stride, M3 = fb_stride, M4 = x (px) within row, M5 = word counter, F0 = dst ptr,
    #   F1 = word, F2 = px per word, F3 = scratch
    #   V3 (JIT builds) = old ^ new word, shifted like F1: only changed pixels are stored (a store
    #   into the VAIO's framebuffer takes ~130 cycles); all ones for a full redraw
    changed_only = getattr(a, "JIT", False)
    a.label("dafb_blit")
    e.enter(R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5,
            R_F0, R_F1, R_F2, R_F3)
    emit_phase(a, PH_BLIT, push=True)
    e.ld(R_A0, "dafb_mode")
    e.call("dafb_mode_params")          # V0 depth, V1 w, V2 h, V3 stride, V4 offset
    e.br_if(R_V0, "==", 0, "dbl_ret")
    a.mov(R_M0, R_V0)
    a.mov(R_M1, R_V1)
    a.mov(R_M2, R_V3)
    a.mov(R_T4, R_V2)
    if panel8:
        a.mov(R_T0, R_V4)
        e.call("p8_sync")               # panel depth and palette; may ask for a clear and redraw
        a.mov(R_V4, R_T0)
    a.movl(R_T0, Q_GUEST_VRAM_PA)
    a.add(R_T0, R_T0, R_V4)
    a.movl(R_T1, Q_IO_FB_SHADOW_PA)
    a.add(R_T1, R_T1, R_V4)
    e.ld(R_M3, "dafb_fb_stride")
    e.li(R_T5, 0)
    e.ld(R_V0, "dafb_mode")
    e.ld(R_V1, "dafb_drawn_mode")
    e.br_if(R_V0, "==", Reg(R_V1), "dbl_same_mode")
    e.st("dafb_drawn_mode", R_V0)
    e.li(R_T5, 1)
    # clear the host framebuffer -- unless the full redraw below covers all of it (full-bleed)
    e.ld(R_V2, "dafb_fb_w")
    e.br_if(R_M1, "<u", Reg(R_V2), "dbl_clr")
    e.ld(R_V2, "dafb_fb_h")
    e.br_if(R_T4, ">=u", Reg(R_V2), "dbl_same_mode")
    a.label("dbl_clr")
    if panel8:
        a.movl(R_TMP, p8_addr("ON"))
        a.ld32_cms(R_V0, R_TMP)
        e.br_if(R_V0, "==", 0, "dbl_clr32")
        e.call("p8_clear")
        a.br("dbl_same_mode")
        a.label("dbl_clr32")
    rows = R_F2 if panel8 else R_V2     # (a bank switch, emulator only, changes V2: the rest is not cleared)
    e.li(R_F0, 0)
    e.ld(rows, "dafb_fb_h")
    e.ld(R_V3, "dafb_fb_w")
    e.li(R_V4, 0)
    a.label("dbl_clr_row")
    e.br_if(rows, "==", 0, "dbl_same_mode")
    a.mov(R_F1, R_F0)
    a.mov(R_V5, R_V3)
    a.label("dbl_clr_px")
    e.br_if(R_V5, "==", 0, "dbl_clr_next")
    vga_store(R_F1, R_V4)
    a.addi(R_F1, R_F1, 4)
    a.addi(R_V5, R_V5, -1)
    a.br("dbl_clr_px")
    a.label("dbl_clr_next")
    a.add(R_F0, R_F0, R_M3)
    a.addi(rows, rows, -1)
    a.br("dbl_clr_row")
    a.label("dbl_same_mode")
    e.ld(R_V0, "dafb_pal_ver")
    e.ld(R_V1, "dafb_drawn_ver")
    e.br_if(R_V0, "==", Reg(R_V1), "dbl_geom")
    e.st("dafb_drawn_ver", R_V0)
    e.li(R_T5, 1)
    a.label("dbl_geom")
    # clip/center: rows = min(h, fb_h); x0/y0 centering; visible width = min(w, fb_w)
    e.ld(R_V0, "dafb_fb_h")
    e.ld(R_V1, "dafb_fb_w")
    e.li(R_V2, 0)                       # y0
    e.br_if(R_T4, "<=u", Reg(R_V0), "dbl_h_ok")
    a.mov(R_T4, R_V0)
    a.label("dbl_h_ok")
    a.sub(R_V2, R_V0, R_T4)
    a.shri(R_V2, R_V2, 1)
    e.li(R_V3, 0)                       # x0
    e.br_if(R_M1, "<=u", Reg(R_V1), "dbl_w_ok")
    a.mov(R_M1, R_V1)
    a.label("dbl_w_ok")
    a.mov(R_A0, R_V2)
    a.mov(R_A1, R_M3)
    e.call("io_umul32")                 # y0 * fb_stride
    a.mov(R_T2, R_V0)
    e.ld(R_V1, "dafb_fb_w")
    a.sub(R_V3, R_V1, R_M1)
    a.shri(R_V3, R_V3, 1)               # x0
    a.shli(R_V3, R_V3, 2)
    a.add(R_T2, R_T2, R_V3)
    # pixels per 32-bit VRAM word: 32 / depth (depth 24 is stored as 32-bit xRGB)
    e.li(R_F2, 1)
    e.br_if(R_M0, "==", 24, "dbl_ppw")
    e.li(R_F2, 32)
    a.mov(R_V0, R_M0)
    a.label("dbl_ppw_lp")
    e.br_if(R_V0, "==", 1, "dbl_ppw")
    a.shri(R_F2, R_F2, 1)
    a.shri(R_V0, R_V0, 1)
    a.br("dbl_ppw_lp")
    a.label("dbl_ppw")
    # words per row = ceil(visible width / ppw)
    a.add(R_T3, R_M1, R_F2)
    a.addi(R_T3, R_T3, -1)
    a.mov(R_V0, R_F2)
    a.label("dbl_wpr")
    e.br_if(R_V0, "==", 1, "dbl_start")
    a.shri(R_T3, R_T3, 1)
    a.shri(R_V0, R_V0, 1)
    a.br("dbl_wpr")

    a.label("dbl_start")
    if getattr(a, "JIT", False):
        # 040 JIT builds know which VRAM pages may have been written (W soft-TLB fills)
        a.ld_st(R_V0, OFF_J["VD_ANY"])
        a.or_(R_V0, R_V0, R_T5)
        e.br_if(R_V0, "==", 0, "dbl_ret")
        e.li(R_V1, REC_INCREMENTAL)
        e.br_if(R_T5, "==", 0, "dbl_rec")
        e.li(R_V1, REC_FULL)
        a.label("dbl_rec")
        a.movl(R_TMP, rec_addr("KIND"))
        a.st32_cms(R_TMP, R_V1)
        e.call("jit_vd_protect")
    a.label("dbl_rows")
    if getattr(a, "JIT", False):
        e.br_if(R_T4, "==", 0, "dbl_done")
        e.br_if(R_T5, "!=", 0, "dbl_row_scan")
        a.addl(R_V0, R_T0, -Q_GUEST_VRAM_PA & 0xFFFFFFFF)
        a.shladd(R_V1, R_T3, R_V0, 2)
        a.addi(R_V1, R_V1, -1)
        for r in (R_V0, R_V1):              # VD_TAB entries of the row's first and last page
            a.shri(r, r, 12)
            a.shli(r, r, 2)
            a.add(r, r, R_STATE)
            a.addl(r, r, VD_TAB_OFF)
        a.label("dbl_row_pg")
        a.ld32_cms(R_V2, R_V0)
        a.addi(R_V0, R_V0, 4)
        e.br_if(R_V2, "!=", 0, "dbl_row_scan")
        e.br_if(R_V0, "<=u", Reg(R_V1), "dbl_row_pg")
        a.br("dbl_row_next")
        a.label("dbl_row_scan")
    else:
        e.br_if(R_T4, "==", 0, "dbl_ret")
    e.li(R_M4, 0)
    a.mov(R_M5, R_T3)
    a.mov(R_V4, R_T0)
    a.mov(R_V5, R_T1)
    a.label("dbl_word")
    e.br_if(R_M5, "==", 0, "dbl_row_next")
    a.ld32_phys(R_F1, R_V4)
    if changed_only:
        e.li(R_V3, -1)
    e.br_if(R_T5, "!=", 0, "dbl_dirty")
    a.ld32_phys(R_V0, R_V5)
    if changed_only:
        a.xor(R_V3, R_V0, R_F1)
        a.bswap32(R_V3, R_V3)
    e.br_if(R_V0, "!=", Reg(R_F1), "dbl_dirty")
    a.add(R_M4, R_M4, R_F2)
    a.br("dbl_word_next")
    a.label("dbl_dirty")
    a.st32_guest(R_V5, R_F1)
    if panel8:
        a.movl(R_TMP, p8_addr("ON"))
        a.ld32_cms(R_V0, R_TMP)
        e.br_if(R_V0, "!=", 0, "dbl_p8")
    a.bswap32(R_F1, R_F1)               # big-endian view: first pixel in the top bits
    # dst = T2 + 4*x
    a.shli(R_F0, R_M4, 2)
    a.add(R_F0, R_F0, R_T2)
    e.br_if(R_M0, "==", 24, "dbl_24")
    # indexed: emit pixels MSB-first within each byte; bytes in address order (LE word)
    a.mov(R_F3, R_F2)                   # pixels left in word
    a.label("dbl_px")
    e.br_if(R_F3, "==", 0, "dbl_word_next")
    e.br_if(R_M4, ">=u", Reg(R_M1), "dbl_skip_rest")
    e.li(R_V2, 32)
    a.sub(R_V2, R_V2, R_M0)
    if changed_only:
        a.srl(R_V0, R_V3, R_V2)
        a.sll(R_V3, R_V3, R_M0)
        e.br_if(R_V0, "==", 0, "dbl_px_next")
    a.srl(R_V0, R_F1, R_V2)             # index = word_be >> (32 - depth)
    a.shli(R_V0, R_V0, 2)
    a.movl(R_V2, e.L["pal_xrgb"])
    a.add(R_V2, R_V2, R_V0)
    a.ld32_cms(R_V1, R_V2)
    vga_store(R_F0, R_V1)
    if changed_only:
        a.label("dbl_px_next")
    a.sll(R_F1, R_F1, R_M0)
    a.addi(R_F0, R_F0, 4)
    a.addi(R_M4, R_M4, 1)
    a.addi(R_F3, R_F3, -1)
    a.br("dbl_px")
    a.label("dbl_skip_rest")
    a.add(R_M4, R_M4, R_F3)
    a.br("dbl_word_next")
    a.label("dbl_24")                   # bytes x,R,G,B -> 0x00RRGGBB
    a.andl(R_V0, R_F1, 0x00FFFFFF)
    vga_store(R_F0, R_V0)
    a.addi(R_M4, R_M4, 1)
    if panel8:
        a.br("dbl_word_next")
        a.label("dbl_p8")
        emit_p8_word(e, changed_only)
    a.label("dbl_word_next")
    a.addi(R_V4, R_V4, 4)
    a.addi(R_V5, R_V5, 4)
    a.addi(R_M5, R_M5, -1)
    a.br("dbl_word")
    a.label("dbl_row_next")
    a.add(R_T0, R_T0, R_M2)
    a.add(R_T1, R_T1, R_M2)
    a.add(R_T2, R_T2, R_M3)
    a.addi(R_T4, R_T4, -1)
    a.br("dbl_rows")
    if getattr(a, "JIT", False):
        a.label("dbl_done")
        e.call("jit_vd_clear")
    a.label("dbl_ret")
    emit_phase(a, PH_BLIT, pop=True)
    e.leave(R_T0, R_T1, R_T2, R_T3, R_T4, R_T5, R_M0, R_M1, R_M2, R_M3, R_M4, R_M5,
            R_F0, R_F1, R_F2, R_F3)


# =============================================================================
# EASC (quadra_periph.py ASC + _NoAudioOut = hw/audio/asc.c + QEMU's -audiodev none pipeline)
# =============================================================================

ASC_MODE, ASC_FIFOMODE, ASC_FIFOIRQ, ASC_VERSION = 0x01, 0x03, 0x04, 0x00
ASC_EASC_VERSION = 0xB0
ASC_FIFO_CYCLE_TIME = (1_000_000_000 // 22257) * 0x400      # 46007296
# VAIO ALi M5451 audio hand-off (QCFG_F_AUDIO): the loader's private 4 KiB ring at PA 0x00060000
# (vaio_warm_loader.c m5451_init_mac_audio), 8-bit unsigned mono looping @ 22,253.91 Hz.
VAIO_AUDIO_RING_PA = 0x00060000
VAIO_AUDIO_RING_SIZE = 4096
VAIO_AUDIO_RING_MASK = 0xFFF
VAIO_AUDIO_SW_TEST_BAR0 = 0xFFFF      # Mac Plus/emulator SW ring test sentinel: no BAR0 I/O
VAIO_AUDIO_DRAM_LIMIT = 0x06E00000    # VAIO ACPI-tables limit; SW test ring must stay below
VAIO_AUDIO_LEAD = 740                 # ~33 ms lead ahead of CSO, same as mac_audio_vbl
VAIO_AUDIO_LEAD_LOW = 370             # < ~16.6 ms lead -> resync
VAIO_AUDIO_LEAD_HIGH = 2048           # > ~92 ms lead -> resync
VAIO_AUDIO_PAD = 740                  # trailing silence cushion (does not advance WPOS)
AUD_PERIOD_NS = 10_000_000
AUD_OPOS_INC = (22257 << 32) // 44100
AUD_RESAMPLE_SIZE = (1024 * 22257) // 44100 + 1             # 517
AUD_HW_SAMPLES, AUD_SIZE_EMUL = 1024, 4096


def emit_asc(e: E) -> None:
    a = e.a
    assert AUD_OPOS_INC < (1 << 32) and AUD_RESAMPLE_SIZE == 517

    def ldf(d: int, n: str) -> None:
        e.ld(d, f"asc_{n}")

    def stf(n: str, v: int) -> None:
        e.st(f"asc_{n}", v)

    def stfi(n: str, imm: int) -> None:
        e.sti(f"asc_{n}", imm)

    def min_u(d: int, x: int) -> None:
        sk = e.uid("mn")
        e.br_if(d, "<=u", Reg(x), sk)
        a.mov(d, x)
        a.label(sk)

    # ------------------------------------------------------------------ arithmetic
    # io_muldiv64(R_A0 = lo, R_A1 = hi, R_A2 = b, R_V3 = c < 2^31) -> R_V0/R_V1 = (a*b // c) mod 2^64
    a.label("io_muldiv64")
    e.enter(R_M0)
    a.mov(R_M0, R_V3)
    e.call("io_mul64x32")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_V1)
    a.mov(R_A2, R_V2)
    a.mov(R_V3, R_M0)
    e.call("io_udiv96")
    e.leave(R_M0)

    # ------------------------------------------------------------------ IRQ
    a.label("asc_raise_irq")
    e.li(R_A1, 1)
    a.br("asc_set_irq")
    a.label("asc_lower_irq")
    e.li(R_A1, 0)
    a.label("asc_set_irq")
    stf("irq", R_A1)
    e.li(R_A0, GLUE_IN_ASC)
    a.br("glue_set_irq")

    # ------------------------------------------------------------------ FIFO engine (per FIFO)
    for i in (0, 1):
        f = f"asc{i}_"
        # asc_fifo_get{i}: pop one byte (value unused: no audio backend)
        a.label(f"asc_fifo_get{i}")
        e.ld(R_V0, f + "rptr")
        a.addi(R_V0, R_V0, 1)
        e.andi(R_V0, R_V0, 0x3FF)
        e.st(f + "rptr", R_V0)
        e.ld(R_V1, f + "cnt")
        a.addi(R_V1, R_V1, -1)
        e.st(f + "cnt", R_V1)
        e.ld(R_V2, f + "int_status")
        e.clr_bits(R_V2, R_V2, 1)
        e.br_if(R_V1, ">u", 0x1FF, f"afg{i}_h")
        a.ori(R_V2, R_V2, 1)
        a.label(f"afg{i}_h")
        e.st(f + "int_status", R_V2)
        e.br_if(R_V1, "!=", 0x1FF, f"afg{i}_e")
        e.ld(R_V3, f"asc_ext{i}", 9)
        e.br_bits(R_V3, 1, f"afg{i}_r", set_=False)
        a.br("asc_raise_irq")                           # cnt == 0x1FF: not empty
        a.label(f"afg{i}_e")
        e.br_if(R_V1, "!=", 0, f"afg{i}_r")
        a.ori(R_V2, R_V2, 2)
        e.st(f + "int_status", R_V2)
        a.br("asc_raise_irq")
        a.label(f"afg{i}_r")
        a.ret()

        # asc_cdxa{i} -> R_V0 = 1 if a sample was produced (consumption pattern of the BRR decoder)
        a.label(f"asc_cdxa{i}")
        e.ld(R_V0, f + "cnt")
        e.br_if(R_V0, "==", 0, f"acx{i}_none")
        e.enter()
        e.ld(R_V1, f + "xa_cnt")
        e.br_if(R_V1, "!=", -1, f"acx{i}_1")
        e.call(f"asc_fifo_get{i}")       # xa_flags
        e.sti(f + "xa_cnt", 0)
        a.label(f"acx{i}_1")
        e.ld(R_V1, f + "xa_cnt")
        e.br_bits(R_V1, 1, f"acx{i}_2")
        e.ld(R_V0, f + "cnt")
        e.br_if(R_V0, "!=", 0, f"acx{i}_get")
        e.li(R_V0, 0)
        e.leave()
        a.label(f"acx{i}_get")
        e.call(f"asc_fifo_get{i}")       # xa_val
        a.label(f"acx{i}_2")
        e.ld(R_V1, f + "xa_cnt")
        a.addi(R_V1, R_V1, 1)
        e.br_if(R_V1, "!=", 28, f"acx{i}_3")
        e.li(R_V1, -1)
        a.label(f"acx{i}_3")
        e.st(f + "xa_cnt", R_V1)
        e.li(R_V0, 1)
        e.leave()
        a.label(f"acx{i}_none")
        e.li(R_V0, 0)
        a.ret()

        # asc_fifo_reset{i}
        a.label(f"asc_fifo_reset{i}")
        e.li(R_V0, 0)
        for n in ("wptr", "rptr", "cnt", "int_status"):
            e.st(f + n, R_V0)
        e.sti(f + "xa_cnt", -1)
        a.ret()

    # asc_generate_fifo(R_A0 = maxsamples) -> R_V0 = frames generated
    # Also stages the stereo U8 frames QEMU's generate_fifo() returns for the VAIO audio
    # ring (asc_mixbuf, one byte per u32 slot).  CD-XA BRR keeps its existing simplified
    # consumption (decoded value 0x80 silence: no Quadra CD source uses it).
    a.label("asc_generate_fifo")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4)
    a.mov(R_M0, R_A0)
    e.li(R_M1, 0)                       # wcount
    a.label("agf_lp")
    e.br_if(R_M1, ">=u", Reg(R_M0), "agf_done")
    e.li(R_M2, 0)                       # hasdata
    a.shli(R_M3, R_M1, 1)               # slot 2*wcount (channel A)
    e.li(R_V0, 0x80)
    e.stx("asc_mixbuf", R_M3, R_V0)
    a.addi(R_M4, R_M3, 1)               # slot 2*wcount+1 (channel B)
    e.stx("asc_mixbuf", R_M4, R_V0)
    for i in (0, 1):
        f = f"asc{i}_"
        raw = e.uid("agf_raw")
        nxt = e.uid("agf_nx")
        e.ld(R_V0, f"asc_ext{i}", 8)
        e.andi(R_V0, R_V0, 0x83)
        e.br_if(R_V0, "!=", 0x82, raw)
        e.call(f"asc_cdxa{i}")
        a.or_(R_M2, R_M2, R_V0)
        a.br(nxt)
        a.label(raw)
        e.ld(R_V0, f + "cnt")
        e.br_if(R_V0, "==", 0, nxt)
        e.ld(R_V4, f + "rptr")          # sample byte before asc_fifo_get pops it
        e.ldx(R_V0, f"asc_fifo{i}", R_V4)
        e.stx("asc_mixbuf", R_M3 if i == 0 else R_M4, R_V0)
        e.call(f"asc_fifo_get{i}")
        e.li(R_M2, 1)
        a.label(nxt)
    e.br_if(R_M2, "==", 0, "agf_done")
    a.addi(R_M1, R_M1, 1)
    a.br("agf_lp")
    a.label("agf_done")
    # FIFO-empty interrupt once per FIFO cycle while both FIFOs stay empty
    e.ld(R_V0, "asc0_cnt")
    e.ld(R_V1, "asc1_cnt")
    a.or_(R_V0, R_V0, R_V1)
    e.br_if(R_V0, "==", 0, "agf_empty")
    stfi("empty_lo", 0)
    stfi("empty_hi", 0)
    a.br("agf_ret")
    a.label("agf_empty")
    ldf(R_V2, "empty_lo")
    ldf(R_V3, "empty_hi")
    e.ld(R_V0, "poll_lo")
    e.ld(R_V1, "poll_hi")
    a.or_(R_V4, R_V2, R_V3)
    e.br_if(R_V4, "!=", 0, "agf_e1")
    stf("empty_lo", R_V0)
    stf("empty_hi", R_V1)
    a.br("agf_ret")
    a.label("agf_e1")
    e.li(R_V4, ASC_FIFO_CYCLE_TIME)
    e.li(R_V5, 0)
    e.add64(R_V2, R_V3, R_V2, R_V3, R_V4, R_V5)
    # now > empty + cycle  <=>  empty + cycle < now
    e.br64_lt(R_V2, R_V3, R_V0, R_V1, "agf_fire")
    a.br("agf_ret")
    a.label("agf_fire")
    stf("empty_lo", R_V0)
    stf("empty_hi", R_V1)
    for i in (0, 1):
        e.ld(R_V2, f"asc{i}_int_status")
        a.ori(R_V2, R_V2, 3)
        e.st(f"asc{i}_int_status", R_V2)
    e.call("asc_raise_irq")
    a.label("agf_ret")
    a.mov(R_V0, R_M1)
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4)

    # asc_generate_wavetable(R_A0 = samples): QEMU generate_wavetable(), one output sample at a
    # time (each of the 4 channels adds incr, reads FIFO RAM at (phase >> 15) & 0x1ff and adds
    # it to left/right; both output bytes are (sum >> 2)).  Also stages the stereo U8 frame in
    # asc_mixbuf for the VAIO audio ring.
    a.label("asc_generate_wavetable")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4)
    a.mov(R_M0, R_A0)
    e.li(R_M1, 0)                       # count
    a.label("agw_lp")
    e.br_if(R_M1, ">=u", Reg(R_M0), "agw_done")
    e.li(R_M2, 0)                       # sum of the 4 channels
    e.li(R_M3, 0)                       # channel 0..3
    a.label("agw_ch")
    a.movl(R_M4, e.L["asc_regs"] + 0x40)
    a.shli(R_V5, R_M3, 5)               # 8 bytes * 4 u32 slots
    a.add(R_M4, R_M4, R_V5)
    e.li(R_V0, 0)                       # phase (big-endian 32-bit)
    e.li(R_V1, 0)                       # increment
    for k in range(4):
        a.addi(R_TMP, R_M4, 4 * k)
        a.ld32_cms(R_TMP2, R_TMP)
        a.shli(R_V0, R_V0, 8)
        a.or_(R_V0, R_V0, R_TMP2)
        a.addi(R_TMP, R_M4, 16 + 4 * k)
        a.ld32_cms(R_TMP2, R_TMP)
        a.shli(R_V1, R_V1, 8)
        a.or_(R_V1, R_V1, R_TMP2)
    a.add(R_V0, R_V0, R_V1)             # phase += incr (mod 2^32)
    for k in range(4):
        if k < 3:
            a.shri(R_TMP2, R_V0, 24 - 8 * k)
        else:
            a.mov(R_TMP2, R_V0)
        e.andi(R_TMP2, R_TMP2, 0xFF)
        a.addi(R_TMP, R_M4, 4 * k)
        a.st32_cms(R_TMP, R_TMP2)
    a.shri(R_V0, R_V0, 15)
    e.andi(R_V0, R_V0, 0x1FF)           # sample offset
    e.br_if(R_M3, "<u", 2, "agw_f0")
    e.addi(R_V0, R_V0, 0x200)
    e.ldx(R_V0, "asc_fifo1", R_V0)
    a.br("agw_add")
    a.label("agw_f0")
    e.ldx(R_V0, "asc_fifo0", R_V0)
    a.label("agw_add")
    a.add(R_M2, R_M2, R_V0)
    a.addi(R_M3, R_M3, 1)
    a.cmpi(R_M3, 4)
    a.br_cc(CC_NE, "agw_ch")
    a.shri(R_M2, R_M2, 2)
    e.andi(R_M2, R_M2, 0xFF)            # left and right are identical
    a.shli(R_V4, R_M1, 1)
    e.stx("asc_mixbuf", R_V4, R_M2)
    a.addi(R_V4, R_V4, 1)
    e.stx("asc_mixbuf", R_V4, R_M2)
    a.addi(R_M1, R_M1, 1)
    a.br("agw_lp")
    a.label("agw_done")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4)

    # asc_out_cb(R_A0 = free bytes)
    a.label("asc_out_cb")
    e.br_if(R_A0, "==", 0, "aoc_ret0")
    e.enter(R_M0, R_M1)
    a.shri(R_M0, R_A0, 1)
    e.li(R_V0, AUD_RESAMPLE_SIZE)
    min_u(R_M0, R_V0)                   # samples
    e.ld(R_V0, "asc_regs", ASC_MODE)
    a.andi(R_V0, R_V0, 3)
    e.li(R_M1, 0)
    e.br_if(R_V0, "==", 1, "aoc_fifo")
    e.br_if(R_V0, "!=", 2, "aoc_gen")
    a.mov(R_A0, R_M0)
    e.call("asc_generate_wavetable")
    a.mov(R_M1, R_M0)
    a.br("aoc_gen")
    a.label("aoc_fifo")
    a.mov(R_A0, R_M0)
    e.call("asc_generate_fifo")
    a.mov(R_M1, R_V0)
    a.label("aoc_gen")
    e.br_if(R_M1, "!=", 0, "aoc_write")
    # silent_samples = (int32) muldiv64(now - fifo_empty_ns, 1e9, ASC_FREQ)
    e.ld(R_A0, "poll_lo")
    e.ld(R_A1, "poll_hi")
    ldf(R_V0, "empty_lo")
    ldf(R_V1, "empty_hi")
    e.sub64(R_A0, R_A1, R_A0, R_A1, R_V0, R_V1)
    e.li(R_A2, 1_000_000_000)
    e.li(R_V3, 22257)
    e.call("io_muldiv64")
    e.li(R_V1, ASC_FIFO_CYCLE_TIME // 2)
    e.br_if(R_V0, "<=", Reg(R_V1), "aoc_ret")
    # QCFG_F_AUDIO: mirror QEMU's silentbuf workaround into the VAIO ring as silence
    a.mov(R_A0, R_M0)
    e.li(R_A1, 1)
    e.call("va_audio_stream")
    a.shli(R_A0, R_M0, 1)
    e.call("aud_write")
    a.br("aoc_ret")
    a.label("aoc_write")
    # QCFG_F_AUDIO: stream the generated ASC U8 stereo frame to the VAIO ring
    a.mov(R_A0, R_M1)
    e.li(R_A1, 0)
    e.call("va_audio_stream")
    a.shli(R_A0, R_M1, 1)
    e.call("aud_write")
    a.label("aoc_ret")
    e.leave(R_M0, R_M1)
    a.label("aoc_ret0")
    a.ret()

    # ------------------------------------------------------------------ VAIO ALi M5451 ring (QCFG_F_AUDIO)
    # Stage-2 side of the existing VAIO audio hand-off: vaio_warm_loader.c m5451_init_mac_audio()
    # resets the ALi M5451 + YMF753 AC'97, fills its private 4 KiB DMA ring at PA 0x00060000 with
    # 0x80 silence and starts channel 0 in 8-bit unsigned mono looping mode @ 22,253.91 Hz, then
    # publishes BAR0 / ring PA at VAIO_AUDIO_BAR0_ADDR / VAIO_AUDIO_RING_ADDR.  The emulated
    # ASC's generated U8 stereo frames (22257 Hz) are mixed down ((L + R) >> 1) and streamed into
    # that same ring using the proven mac_audio_vbl CSO lead / trailing-silence discipline.
    # Hardware mode accepts ONLY the loader's private ring PA; 0xFFFF is the emulator/unit-test
    # SW-ring sentinel (no BAR0 I/O, ring in host DRAM).  With QCFG_F_AUDIO clear (or no M5451 /
    # invalid telemetry) no port or ring address is ever touched.

    # va_ring_silence(R_A0 = ring offset, R_A1 = count): write 0x80 bytes (wrapping the 4 KiB
    # ring), then FLUSHB.  Preserves R_M0..R_M2.
    a.label("va_ring_silence")
    e.enter(R_M0, R_M1, R_M2)
    e.br_if(R_A1, "==", 0, "vrs_ret")
    e.ld(R_M0, "va_ring")
    e.andi(R_A0, R_A0, VAIO_AUDIO_RING_MASK)
    a.mov(R_M1, R_A0)                   # ring offset
    a.mov(R_M2, R_A1)                   # remaining count
    e.li(R_V0, 0x80)
    a.label("vrs_lp")
    a.add(R_TMP, R_M0, R_M1)
    a.label("vrs_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "vrs_sr8")
    a.st8_vga(R_TMP, R_V0, vga_sel=25)  # uncached #86a store -> immediately visible to M5451 DMA
    a.addi(R_M1, R_M1, 1)
    e.andi(R_M1, R_M1, VAIO_AUDIO_RING_MASK)
    a.addi(R_M2, R_M2, -1)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "vrs_lp")
    a.alu1(0x72800003)                  # FLUSHB
    a.fence()
    a.label("vrs_ret")
    e.leave(R_M0, R_M1, R_M2)

    # va_audio_flush(): clean reset of the output to silence (ASC mode change / FIFO clear /
    # init): the whole 4 KiB ring becomes 0x80 and the next hardware-mode stream resyncs to CSO.
    a.label("va_audio_flush")
    e.enter()
    e.ld(R_V0, "va_enabled")
    e.br_if(R_V0, "==", 0, "vaf_ret")
    e.sti("va_wpos", 0)
    e.sti("va_synced", 0)
    e.li(R_A0, 0)
    e.li(R_A1, VAIO_AUDIO_RING_SIZE)
    e.call("va_ring_silence")
    a.label("vaf_ret")
    e.leave()

    # va_audio_init(): validate QCFG_F_AUDIO + loader telemetry; only then enable the ring.
    a.label("va_audio_init")
    e.enter(R_M0, R_M1)
    e.sti("va_enabled", 0)
    e.sti("va_bar0", 0)
    e.sti("va_ring", 0)
    e.sti("va_wpos", 0)
    e.sti("va_synced", 0)
    e.ld(R_V0, "cfg_flags")
    e.br_bits(R_V0, QCFG_F_AUDIO, "vai_fail", set_=False)
    a.movl(R_V1, VAIO_AUDIO_MAGIC_ADDR)
    a.ld32_phys(R_V0, R_V1)             # loader completed m5451_init_mac_audio()
    e.br_if(R_V0, "!=", VAIO_AUDIO_MAGIC, "vai_fail")
    a.movl(R_V1, VAIO_AUDIO_BAR0_ADDR)
    a.ld32_phys(R_M0, R_V1)             # ALi M5451 BAR0 I/O port (0 = loader did not start it)
    a.movl(R_V1, VAIO_AUDIO_RING_ADDR)
    a.ld32_phys(R_M1, R_V1)             # private ring PA (0 = none)
    e.br_if(R_M0, "==", 0, "vai_fail")
    e.br_if(R_M1, "==", 0, "vai_fail")
    e.st("va_bar0", R_M0)
    e.st("va_ring", R_M1)
    e.br_if(R_M0, "==", VAIO_AUDIO_SW_TEST_BAR0, "vai_test")
    # hardware mode: 16-bit I/O BAR range and ONLY the loader's private 4 KiB ring
    e.br_if(R_M0, ">u", 0xFFFC, "vai_fail")
    e.br_if(R_M1, "!=", VAIO_AUDIO_RING_PA, "vai_fail")
    e.sti("va_enabled", 1)
    e.call("va_audio_flush")
    a.br("vai_done")
    a.label("vai_test")
    # emulator/unit-test SW ring: 4-byte-aligned 4 KiB window in host DRAM below ACPI tables
    e.br_bits(R_M1, 3, "vai_fail")
    e.br_if(R_M1, "<u", 0x00100000, "vai_fail")
    e.br_if(R_M1, ">=u", VAIO_AUDIO_DRAM_LIMIT - VAIO_AUDIO_RING_SIZE, "vai_fail")
    e.sti("va_enabled", 1)
    e.call("va_audio_flush")
    a.br("vai_done")
    a.label("vai_fail")
    e.sti("va_enabled", 0)
    e.sti("va_bar0", 0)
    e.sti("va_ring", 0)
    e.sti("va_synced", 0)
    a.label("vai_done")
    e.leave(R_M0, R_M1)

    # va_audio_sync(): select channel 0, read CSO, resync (clear [CSO, CSO+LEAD) to silence and
    # place WPOS at CSO+LEAD) when the lead is below LEAD_LOW or above LEAD_HIGH.  Hardware mode
    # only.  Preserves R_M0..R_M2.
    a.label("va_audio_sync")
    e.enter(R_M0, R_M1, R_M2)
    e.ld(R_M0, "va_bar0")
    a.addl(R_A0, R_M0, 0xA0)            # GC_CIR: select channel 0
    a.addi(R_A1, 63, 0)
    e.call("port_out8_sync")
    a.addl(R_A0, R_M0, 0xE0)            # dword CSO_ALPHA_FMS -> CSO in bits 31:16
    a.addl(R_A2, R_M0, 0xE4)
    a.in32_r0(R_A0, R_A2)
    a.shri(R_V0, 0, 16)
    e.andi(R_V0, R_V0, VAIO_AUDIO_RING_MASK)
    a.mov(R_M2, R_V0)                   # M2 = live CSO
    e.ld(R_V1, "va_synced")
    e.br_if(R_V1, "==", 0, "vas_resync")
    e.ld(R_V1, "va_wpos")
    a.sub(R_V1, R_V1, R_M2)
    e.andi(R_V1, R_V1, VAIO_AUDIO_RING_MASK)
    e.br_if(R_V1, "<u", VAIO_AUDIO_LEAD_LOW, "vas_resync")
    e.br_if(R_V1, "<=u", VAIO_AUDIO_LEAD_HIGH, "vas_done")
    a.label("vas_resync")
    a.mov(R_A0, R_M2)
    e.li(R_A1, VAIO_AUDIO_LEAD)
    e.call("va_ring_silence")
    e.addi(R_V2, R_M2, VAIO_AUDIO_LEAD)
    e.andi(R_V2, R_V2, VAIO_AUDIO_RING_MASK)
    e.st("va_wpos", R_V2)
    e.sti("va_synced", 1)
    a.label("vas_done")
    e.leave(R_M0, R_M1, R_M2)

    # va_audio_stream(R_A0 = frames, R_A1 = 0 mix asc_mixbuf stereo / 1 silence): stream U8
    # mono frames into the ring, advance WPOS, pad VAIO_AUDIO_PAD bytes of trailing 0x80 after
    # WPOS without advancing it.  Preserves R_M0..R_M4.
    a.label("va_audio_stream")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4)
    a.mov(R_M0, R_A0)
    a.mov(R_M4, R_A1)
    e.ld(R_V0, "va_enabled")
    e.br_if(R_V0, "==", 0, "vast_ret")
    e.br_if(R_M0, "==", 0, "vast_ret")
    e.ld(R_M3, "va_ring")
    e.ld(R_V0, "va_bar0")
    e.br_if(R_V0, "==", VAIO_AUDIO_SW_TEST_BAR0, "vast_synced")
    e.call("va_audio_sync")
    a.label("vast_synced")
    e.ld(R_M2, "va_wpos")
    e.li(R_M1, 0)                       # source slot index 2*k
    a.label("vast_lp")
    e.br_if(R_M4, "!=", 0, "vast_sil")
    e.ldx(R_V0, "asc_mixbuf", R_M1)     # L
    a.addi(R_V4, R_M1, 1)
    e.ldx(R_V1, "asc_mixbuf", R_V4)     # R
    a.add(R_V0, R_V0, R_V1)
    a.shri(R_V0, R_V0, 1)               # (L + R) >> 1
    a.br("vast_store")
    a.label("vast_sil")
    e.li(R_V0, 0x80)
    a.label("vast_store")
    a.add(R_TMP, R_M3, R_M2)
    a.label("vast_sr8")
    a.rdcsr_sr8(R_TMP2)
    a.testi(R_TMP2, 8)
    a.br_cc(CC_E, "vast_sr8")
    a.st8_vga(R_TMP, R_V0, vga_sel=25)
    a.addi(R_M2, R_M2, 1)
    e.andi(R_M2, R_M2, VAIO_AUDIO_RING_MASK)
    a.addi(R_M1, R_M1, 2)
    a.addi(R_M0, R_M0, -1)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "vast_lp")
    e.st("va_wpos", R_M2)
    a.mov(R_A0, R_M2)
    e.li(R_A1, VAIO_AUDIO_PAD)
    e.call("va_ring_silence")
    a.label("vast_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4)

    # ------------------------------------------------------------------ _NoAudioOut
    # aud_rate_start
    a.label("aud_rate_start")
    e.enter()
    e.call("plat_now")
    stf("rs_lo", R_V0)
    stf("rs_hi", R_V1)
    stfi("sent_lo", 0)
    stfi("sent_hi", 0)
    e.leave()

    # aud_rate_get_bytes(R_A0 = bytes_avail) -> R_V0 = used
    a.label("aud_rate_get_bytes")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    a.mov(R_M0, R_A0)
    e.call("plat_now")
    ldf(R_V2, "rs_lo")
    ldf(R_V3, "rs_hi")
    e.sub64(R_A0, R_A1, R_V0, R_V1, R_V2, R_V3)      # ticks
    e.li(R_A2, 176400)
    e.li(R_V3, 1_000_000_000)
    e.call("io_muldiv64")                            # nbytes
    ldf(R_V2, "sent_lo")
    ldf(R_V3, "sent_hi")
    e.sub64(R_M1, R_M2, R_V0, R_V1, R_V2, R_V3)      # diff = nbytes - sent
    e.li(R_M3, 0)                                    # restart flag
    e.br_if(R_M2, ">=", 0, "arg_pos")
    # negative: frames = -((-diff) // 4) < 0 iff -diff >= 4 ; avail = 0
    e.li(R_V2, 0)
    e.li(R_V3, 0)
    e.sub64(R_V0, R_V1, R_V2, R_V3, R_M1, R_M2)      # -diff
    e.li(R_V4, 0)                                    # avail
    e.br_if(R_V1, "!=", 0, "arg_neg_rs")
    e.br_if(R_V0, "<u", 4, "arg_used")
    a.label("arg_neg_rs")
    e.li(R_M3, 1)
    a.br("arg_used")
    a.label("arg_pos")
    e.andi(R_V4, R_M1, 0xFFFFFFFC)                  # avail (low word; high word -> saturate)
    e.br_if(R_M2, "!=", 0, "arg_big")
    e.br_if(R_M1, ">=u", 65537 * 4, "arg_big_rs")
    a.br("arg_used")
    a.label("arg_big")
    e.li(R_V4, -1)                                   # avail >= 2^32 > bytes_avail
    a.label("arg_big_rs")
    e.li(R_M3, 1)
    a.label("arg_used")
    min_u(R_V4, R_M0)                                # used = min(avail, bytes_avail)
    a.mov(R_M0, R_V4)
    e.br_if(R_M3, "==", 0, "arg_add")
    e.call("aud_rate_start")
    a.label("arg_add")
    ldf(R_V0, "sent_lo")
    ldf(R_V1, "sent_hi")
    e.li(R_V3, 0)
    e.add64(R_V0, R_V1, R_V0, R_V1, R_M0, R_V3)
    stf("sent_lo", R_V0)
    stf("sent_hi", R_V1)
    a.mov(R_V0, R_M0)
    e.leave(R_M0, R_M1, R_M2, R_M3)

    # aud_hw_get_free -> R_V0 frames
    a.label("aud_hw_get_free")
    e.li(R_V0, AUD_SIZE_EMUL)
    ldf(R_V1, "emul_alloc")
    e.br_if(R_V1, "==", 0, "ahf_r")
    ldf(R_V1, "pending_emul")
    a.sub(R_V0, R_V0, R_V1)
    a.label("ahf_r")
    a.shri(R_V0, R_V0, 2)
    a.ret()

    # aud_run_buffer_out (audio_generic_run_buffer_out -> no_write)
    a.label("aud_run_buffer_out")
    e.enter(R_M0, R_M1)
    a.label("arb_lp")
    ldf(R_V0, "pending_emul")
    e.br_if(R_V0, "==", 0, "arb_ret")
    ldf(R_V1, "pos_emul")
    e.br_if(R_V1, "<u", Reg(R_V0), "arb_wrap")
    a.sub(R_V2, R_V1, R_V0)                          # start
    a.br("arb_len")
    a.label("arb_wrap")
    e.li(R_V2, AUD_SIZE_EMUL)
    a.sub(R_V2, R_V2, R_V0)
    a.add(R_V2, R_V2, R_V1)
    a.label("arb_len")
    e.li(R_M0, AUD_SIZE_EMUL)
    a.sub(R_M0, R_M0, R_V2)
    min_u(R_M0, R_V0)                                # write_len
    a.mov(R_A0, R_M0)
    e.call("aud_rate_get_bytes")
    ldf(R_V1, "pending_emul")
    a.sub(R_V1, R_V1, R_V0)
    stf("pending_emul", R_V1)
    e.br_if(R_V0, ">=u", Reg(R_M0), "arb_lp")
    a.label("arb_ret")
    e.leave(R_M0, R_M1)

    # aud_hw_run_out(R_A0 = live) -> R_V0 = clipped
    a.label("aud_hw_run_out")
    e.enter(R_M0, R_M1)
    a.mov(R_M0, R_A0)
    e.li(R_M1, 0)
    a.label("ahr_lp")
    e.br_if(R_M0, "==", 0, "ahr_done")
    stfi("emul_alloc", 1)
    ldf(R_V0, "pending_emul")
    ldf(R_V1, "pos_emul")
    e.li(R_V2, AUD_SIZE_EMUL)
    a.sub(R_V3, R_V2, R_V0)
    a.sub(R_V4, R_V2, R_V1)
    min_u(R_V3, R_V4)                                # size
    e.br_if(R_V3, "==", 0, "ahr_done")
    a.shri(R_V3, R_V3, 2)
    min_u(R_V3, R_M0)                                # decr
    e.br_if(R_V3, "==", 0, "ahr_done")
    a.shli(R_V4, R_V3, 2)
    a.add(R_V0, R_V0, R_V4)
    stf("pending_emul", R_V0)
    a.add(R_V1, R_V1, R_V4)
    e.andi(R_V1, R_V1, AUD_SIZE_EMUL - 1)
    stf("pos_emul", R_V1)
    a.sub(R_M0, R_M0, R_V3)
    a.add(R_M1, R_M1, R_V3)
    ldf(R_V0, "mix_pos")
    a.add(R_V0, R_V0, R_V3)
    e.andi(R_V0, R_V0, AUD_HW_SAMPLES - 1)
    stf("mix_pos", R_V0)
    a.br("ahr_lp")
    a.label("ahr_done")
    e.call("aud_run_buffer_out")
    a.mov(R_V0, R_M1)
    e.leave(R_M0, R_M1)

    # aud_rate_frames_in(R_A0 = frames_out) -> R_V0  (st_rate_frames_in)
    a.label("aud_rate_frames_in")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    ldf(R_M0, "opos_lo")
    ldf(R_M1, "opos_hi")
    ldf(R_M2, "ipos")
    e.br_if(R_A0, "!=", 0, "arf_1")
    a.addi(R_M1, R_M1, 1)                            # opos + (1 << 32)
    a.addi(R_M2, R_M2, 1)
    a.label("arf_1")
    e.li(R_A1, AUD_OPOS_INC)
    e.call("io_umul32")                              # inc * frames_out -> V0/V1
    e.add64(R_M0, R_M1, R_M0, R_M1, R_V0, R_V1)
    e.li(R_V2, AUD_OPOS_INC)
    e.li(R_V3, 0)
    e.sub64(R_M0, R_M1, R_M0, R_M1, R_V2, R_V3)      # opos_end
    a.addi(R_V0, R_M1, 2)                            # end1 = (opos_end >> 32) + 1 + 1
    e.li(R_V1, 0)
    e.br_if(R_V0, "<=u", Reg(R_M2), "arf_r")
    a.sub(R_V1, R_V0, R_M2)
    a.label("arf_r")
    a.mov(R_V0, R_V1)
    e.leave(R_M0, R_M1, R_M2, R_M3)

    # aud_rate_flow_mix(R_A0 = isamp, R_A1 = osamp) -> R_V0 = i, R_V1 = o  (st_rate_flow_mix counts)
    a.label("aud_rate_flow_mix")
    e.li(R_V0, 0)
    e.li(R_V1, 0)
    e.br_if(R_A0, "<=", 0, "afm_ret")
    ldf(R_V2, "opos_lo")
    ldf(R_V3, "opos_hi")
    ldf(R_V4, "ipos")
    a.label("afm_lp")
    a.label("afm_in")
    e.br_if(R_V4, ">u", Reg(R_V3), "afm_out")
    a.addi(R_V0, R_V0, 1)
    a.addi(R_V4, R_V4, 1)
    e.br_if(R_V0, ">=", Reg(R_A0), "afm_done")
    a.br("afm_in")
    a.label("afm_out")
    e.br_if(R_V1, ">=", Reg(R_A1), "afm_done")
    e.br_if(R_V4, "<u", 0x10001, "afm_o")
    e.li(R_V4, 1)
    e.li(R_V3, 0)
    a.label("afm_o")
    a.addi(R_V1, R_V1, 1)
    e.li(R_V5, AUD_OPOS_INC)
    a.add(R_V2, R_V2, R_V5)
    e.br_if(R_V2, ">=u", Reg(R_V5), "afm_lp")
    a.addi(R_V3, R_V3, 1)
    a.br("afm_lp")
    a.label("afm_done")
    stf("opos_lo", R_V2)
    stf("opos_hi", R_V3)
    stf("ipos", R_V4)
    a.label("afm_ret")
    a.ret()

    # aud_write(R_A0 = buf_len): audio_pcm_sw_write bookkeeping
    #   M0 = buf_len, M1 = live, M2 = frames_out_max, M3 = frames_in_max, M4 = total_in, M5 = total_out
    a.label("aud_write")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)
    a.mov(R_M0, R_A0)
    ldf(R_V0, "enabled")
    e.br_if(R_V0, "==", 0, "aw_ret")
    ldf(R_M1, "mixed")
    e.br_if(R_M1, "==", AUD_HW_SAMPLES, "aw_ret")
    e.call("aud_hw_get_free")
    e.li(R_V1, 0)
    e.br_if(R_V0, "<=u", Reg(R_M1), "aw_hf")
    a.sub(R_V1, R_V0, R_M1)
    a.label("aw_hf")
    e.li(R_M2, AUD_HW_SAMPLES)
    a.sub(R_M2, R_M2, R_M1)                          # dead
    min_u(R_M2, R_V1)                                # frames_out_max
    a.mov(R_A0, R_M2)
    e.call("aud_rate_frames_in")
    a.mov(R_M3, R_V0)                                # sw_max
    a.shri(R_V1, R_M0, 1)
    ldf(R_V2, "resample_pos")
    a.add(R_V1, R_V1, R_V2)
    e.li(R_V2, AUD_RESAMPLE_SIZE)
    min_u(R_V1, R_V2)                                # fe_max
    min_u(R_M3, R_V1)                                # frames_in_max
    e.br_if(R_M3, "==", 0, "aw_ret")
    ldf(R_V0, "mix_pos")
    a.add(R_M0, R_V0, R_M1)
    e.andi(R_M0, R_M0, AUD_HW_SAMPLES - 1)           # wpos (M0 reused)
    e.li(R_A1, AUD_HW_SAMPLES)
    a.sub(R_A1, R_A1, R_M0)
    min_u(R_A1, R_M2)
    a.mov(R_A0, R_M3)
    e.call("aud_rate_flow_mix")
    a.mov(R_M4, R_V0)
    a.mov(R_M5, R_V1)
    a.add(R_M0, R_M0, R_V1)                          # wpos += fout
    a.sub(R_V0, R_M3, R_M4)
    e.br_if(R_V0, "<=", 0, "aw_tot")
    e.br_if(R_M0, "!=", AUD_HW_SAMPLES, "aw_tot")
    a.mov(R_A0, R_V0)
    a.sub(R_A1, R_M2, R_M5)
    e.call("aud_rate_flow_mix")
    a.add(R_M4, R_M4, R_V0)
    a.add(R_M5, R_M5, R_V1)
    a.label("aw_tot")
    ldf(R_V0, "mixed")
    a.add(R_V0, R_V0, R_M5)
    stf("mixed", R_V0)
    e.li(R_V1, 0)
    e.br_if(R_V0, "!=", 0, "aw_emp")
    e.li(R_V1, 1)
    a.label("aw_emp")
    stf("empty", R_V1)
    ldf(R_V2, "resample_pos")
    a.sub(R_V0, R_M3, R_M4)
    e.br_if(R_V0, "!=", 1, "aw_ge")
    stfi("resample_pos", 1)
    a.br("aw_ret")
    a.label("aw_ge")
    e.br_if(R_M4, "<u", Reg(R_V2), "aw_ret")
    stfi("resample_pos", 0)
    a.label("aw_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)

    # aud_reset_timer (audio_reset_timer + timer_mod_anticipate_ns)
    a.label("aud_reset_timer")
    ldf(R_V0, "enabled")
    e.br_if(R_V0, "!=", 0, "art_en")
    e.sti("t_aud_lo", -1)
    e.sti("t_aud_hi", -1)
    a.ret()
    a.label("art_en")
    e.enter()
    e.call("plat_now")
    e.li(R_V2, AUD_PERIOD_NS)
    e.li(R_V3, 0)
    e.add64(R_V0, R_V1, R_V0, R_V1, R_V2, R_V3)      # expire
    e.ld(R_V2, "t_aud_lo")
    e.ld(R_V3, "t_aud_hi")
    e.br64_lt(R_V2, R_V3, R_V0, R_V1, "art_keep")    # pending deadline earlier: keep
    e.br_if(R_V2, "!=", Reg(R_V0), "art_set")
    e.br_if(R_V3, "==", Reg(R_V1), "art_keep")
    a.label("art_set")
    e.st("t_aud_lo", R_V0)
    e.st("t_aud_hi", R_V1)
    a.label("art_keep")
    e.leave()

    # aud_set_active(R_A0 = on)
    a.label("aud_set_active")
    ldf(R_V0, "active")
    e.br_if(R_V0, "==", Reg(R_A0), "asa_ret")
    e.enter(R_M0)
    a.mov(R_M0, R_A0)
    e.br_if(R_M0, "==", 0, "asa_off")
    stfi("pending_disable", 0)
    ldf(R_V0, "enabled")
    e.br_if(R_V0, "!=", 0, "asa_done")
    stfi("enabled", 1)
    e.call("aud_rate_start")
    e.call("aud_reset_timer")
    a.br("asa_done")
    a.label("asa_off")
    ldf(R_V0, "enabled")
    e.br_if(R_V0, "==", 0, "asa_done")
    ldf(R_V0, "active")                              # nb_active == 1
    stf("pending_disable", R_V0)
    a.label("asa_done")
    stf("active", R_M0)
    e.leave(R_M0)
    a.label("asa_ret")
    a.ret()

    # asc_timer_fire: audio timer callback (audio_timer -> audio_run_out -> audio_reset_timer)
    a.label("asc_timer_fire")
    e.enter()
    e.sti("t_aud_lo", -1)
    e.sti("t_aud_hi", -1)
    e.call("aud_run_out")
    e.call("aud_reset_timer")
    e.leave()

    # aud_run_out (audio_run_out, mixing engine, one HW + one SW voice)
    a.label("aud_run_out")
    ldf(R_V0, "enabled")
    e.br_if(R_V0, "==", 0, "aro_ret0")
    e.enter(R_M0, R_M1)
    e.call("aud_hw_get_free")
    ldf(R_V1, "active")
    e.br_if(R_V1, "==", 0, "aro_live")
    ldf(R_V1, "mixed")
    e.br_if(R_V0, "<=u", Reg(R_V1), "aro_live")      # free = 0
    a.sub(R_A0, R_V0, R_V1)                          # hw_free - mixed
    e.li(R_V2, AUD_HW_SAMPLES)
    a.sub(R_V2, R_V2, R_V1)                          # sw_free
    min_u(R_A0, R_V2)
    e.call("aud_rate_frames_in")
    ldf(R_V1, "resample_pos")
    e.br_if(R_V0, "<=u", Reg(R_V1), "aro_live")
    e.li(R_V2, AUD_RESAMPLE_SIZE)
    min_u(R_V0, R_V2)
    a.sub(R_V0, R_V0, R_V1)
    a.shli(R_A0, R_V0, 1)
    e.call("asc_out_cb")
    a.label("aro_live")
    ldf(R_M0, "active")
    ldf(R_V0, "empty")
    e.li(R_M1, 1)                                    # nb_live
    e.br_if(R_M0, "!=", 0, "aro_nl")
    e.br_if(R_V0, "==", 0, "aro_nl")
    e.li(R_M1, 0)
    a.label("aro_nl")
    ldf(R_V0, "pending_disable")
    e.br_if(R_V0, "==", 0, "aro_l2")
    e.br_if(R_M1, "!=", 0, "aro_l2")
    stfi("enabled", 0)
    stfi("pending_disable", 0)
    a.br("aro_ret")
    a.label("aro_l2")
    e.li(R_A0, 0)
    e.br_if(R_M1, "==", 0, "aro_l3")
    ldf(R_A0, "mixed")
    a.label("aro_l3")
    e.br_if(R_A0, "!=", 0, "aro_run")
    e.call("aud_run_buffer_out")
    a.br("aro_ret")
    a.label("aro_run")
    e.call("aud_hw_run_out")                         # played
    ldf(R_V1, "active")
    ldf(R_V2, "empty")
    e.br_if(R_V1, "!=", 0, "aro_sub")
    e.br_if(R_V2, "!=", 0, "aro_ret")
    a.label("aro_sub")
    ldf(R_V1, "mixed")
    min_u(R_V0, R_V1)
    a.sub(R_V1, R_V1, R_V0)
    stf("mixed", R_V1)
    e.br_if(R_V1, "!=", 0, "aro_ret")
    stfi("empty", 1)
    a.label("aro_ret")
    e.leave(R_M0, R_M1)
    a.label("aro_ret0")
    a.ret()

    # ------------------------------------------------------------------ MMIO
    # asc_rd8(R_A0 = offset) -> R_V0
    a.label("asc_rd8")
    e.br_if(R_A0, ">=u", 0x800, "ar8_hi")
    e.ldx(R_V0, "asc_fifo0", R_A0)                   # asc_fifo0/1 are contiguous (2 x 1024)
    a.ret()
    a.label("ar8_hi")
    e.br_if(R_A0, ">=u", 0xF00, "ar8_ext")
    e.br_if(R_A0, ">=u", 0x860, "ar8_zero")
    e.addi(R_V1, R_A0, -0x800)
    e.br_if(R_V1, "==", ASC_VERSION, "ar8_ver")
    e.br_if(R_V1, "==", ASC_FIFOIRQ, "ar8_irq")
    e.ldx(R_V0, "asc_regs", R_V1)
    a.ret()
    a.label("ar8_ver")
    e.li(R_V0, ASC_EASC_VERSION)
    a.ret()
    a.label("ar8_irq")
    e.ld(R_V0, "asc0_int_status")
    a.andi(R_V0, R_V0, 3)
    e.ld(R_V1, "asc1_int_status")
    a.andi(R_V1, R_V1, 3)
    a.shli(R_V1, R_V1, 2)
    a.or_(R_V0, R_V0, R_V1)
    e.sti("asc0_int_status", 0)
    e.sti("asc1_int_status", 0)
    e.enter(R_M0)
    a.mov(R_M0, R_V0)
    e.call("asc_lower_irq")
    a.mov(R_V0, R_M0)
    e.leave(R_M0)
    a.label("ar8_ext")
    e.addi(R_V1, R_A0, -0xF00)
    e.br_if(R_V1, ">=u", 0x40, "ar8_zero")
    e.ldx(R_V0, "asc_ext0", R_V1)                    # asc_ext0/1 are contiguous (2 x 32)
    a.ret()
    a.label("ar8_zero")
    e.li(R_V0, 0)
    a.ret()

    # asc_wr8(R_A0 = offset, R_A1 = byte)
    a.label("asc_wr8")
    a.andl(R_A1, R_A1, 0xFF)
    e.br_if(R_A0, ">=u", 0x800, "aw8_hi")
    e.ld(R_V0, "asc_regs", ASC_MODE)
    e.br_if(R_V0, "==", 1, "aw8_push")
    e.stx("asc_fifo0", R_A0, R_A1)
    a.ret()
    a.label("aw8_push")
    e.br_if(R_A0, ">=u", 0x400, "aw8_push1")
    for i in (0, 1):
        f = f"asc{i}_"
        if i == 1:
            a.label("aw8_push1")
        e.ld(R_V0, f + "wptr")
        e.stx(f"asc_fifo{i}", R_V0, R_A1)
        a.addi(R_V0, R_V0, 1)
        e.andi(R_V0, R_V0, 0x3FF)
        e.st(f + "wptr", R_V0)
        e.ld(R_V1, f + "cnt")
        a.addi(R_V1, R_V1, 1)
        e.st(f + "cnt", R_V1)
        e.ld(R_V2, f + "int_status")
        e.clr_bits(R_V2, R_V2, 1)
        sk = e.uid("awh")
        e.br_if(R_V1, ">u", 0x1FF, sk)
        a.ori(R_V2, R_V2, 1)
        a.label(sk)
        e.st(f + "int_status", R_V2)
        sk2 = e.uid("awh")
        e.br_if(R_V1, "!=", 0x200, sk2)
        e.ld(R_V3, f"asc_ext{i}", 9)
        e.br_bits(R_V3, 1, sk2, set_=False)
        a.br("asc_raise_irq")                           # cnt == 0x200: not full
        a.label(sk2)
        sk3 = e.uid("awh")
        e.br_if(R_V1, "!=", 0x3FF, sk3)
        a.ori(R_V2, R_V2, 2)
        e.st(f + "int_status", R_V2)
        a.br("asc_raise_irq")
        a.label(sk3)
        a.ret()
    a.label("aw8_hi")
    e.br_if(R_A0, ">=u", 0xF00, "aw8_ext")
    e.br_if(R_A0, ">=u", 0x860, "aw8_ret")
    e.addi(R_V1, R_A0, -0x800)
    e.br_if(R_V1, "==", ASC_MODE, "aw8_mode")
    e.br_if(R_V1, "!=", ASC_FIFOMODE, "aw8_reg")
    e.br_bits(R_A1, 0x80, "aw8_reg", set_=False)
    e.enter(R_M0)
    a.mov(R_M0, R_A1)
    e.call("asc_fifo_reset0")
    e.call("asc_fifo_reset1")
    e.call("asc_lower_irq")
    e.call("va_audio_flush")
    e.st("asc_regs", R_M0, ASC_FIFOMODE)
    e.leave(R_M0)
    a.label("aw8_mode")
    a.andi(R_A1, R_A1, 3)
    e.ld(R_V0, "asc_regs", ASC_MODE)
    e.br_if(R_V0, "==", Reg(R_A1), "aw8_reg")
    e.enter(R_M0)
    a.mov(R_M0, R_A1)
    e.call("asc_fifo_reset0")
    e.call("asc_fifo_reset1")
    e.call("asc_lower_irq")
    e.call("va_audio_flush")
    e.li(R_A0, 0)
    e.br_if(R_M0, "==", 0, "aw8_act")
    e.li(R_A0, 1)
    a.label("aw8_act")
    e.call("aud_set_active")
    e.st("asc_regs", R_M0, ASC_MODE)
    e.leave(R_M0)
    a.label("aw8_reg")
    e.stx("asc_regs", R_V1, R_A1)
    a.label("aw8_ret")
    a.ret()
    a.label("aw8_ext")
    e.addi(R_V1, R_A0, -0xF00)
    e.br_if(R_V1, ">=u", 0x40, "aw8_ret")
    e.stx("asc_ext0", R_V1, R_A1)
    a.ret()

    # asc_rd / asc_wr: impl 1..1 -> big-endian byte accesses
    a.label("asc_rd")
    e.br_if(R_A2, "==", 1, "asc_rd8")
    e.enter(R_M0, R_M1, R_M2)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A2)
    e.li(R_M2, 0)
    a.label("ard_lp")
    a.mov(R_A0, R_M0)
    e.call("asc_rd8")
    a.shli(R_M2, R_M2, 8)
    a.or_(R_M2, R_M2, R_V0)
    a.addi(R_M0, R_M0, 1)
    a.addi(R_M1, R_M1, -1)
    e.br_if(R_M1, "!=", 0, "ard_lp")
    a.mov(R_V0, R_M2)
    e.leave(R_M0, R_M1, R_M2)

    a.label("asc_wr")
    e.br_if(R_A2, "==", 1, "asc_wr8")
    e.enter(R_M0, R_M1, R_M2)
    a.mov(R_M0, R_A0)
    a.mov(R_M1, R_A2)
    a.mov(R_M2, R_A1)
    a.label("awr_lp")
    a.addi(R_M1, R_M1, -1)
    a.mov(R_A0, R_M0)
    a.shli(R_V0, R_M1, 3)
    a.srl(R_A1, R_M2, R_V0)
    e.call("asc_wr8")
    a.addi(R_M0, R_M0, 1)
    e.br_if(R_M1, "!=", 0, "awr_lp")
    e.leave(R_M0, R_M1, R_M2)

    # asc_init (asc_reset_hold; voice inactive; FIFO data and extregs start zeroed)
    a.label("asc_init")
    e.enter()
    e.call("asc_fifo_reset0")
    e.call("asc_fifo_reset1")
    stfi("empty", 1)
    e.call("va_audio_init")
    e.leave()


# =============================================================================
# SCC (quadra_periph.ESCC: Z85C30, q800 wiring, no chardev backends)
# =============================================================================

# SCC-A diagnostic text (drawn by quadra_stage2_hud.scc_draw).  ESCC channel A is Dross's q800
# serial console; the physical VAIO has no serial port, so scc_wr records each TX byte in a
# bounded u32 cell while QCFG_F_HUD or QCFG_F_BOOTREC is set, and the HUD shows the last lines.
# CMS RAM in the integrator-reserved range (Q_RESERVED), clear of guest RAM and the USB HID DMA.
SCC_TXT_BASE = 0x00B83000
SCC_TXT_CL = SCC_TXT_BASE + 0x00        # line being filled (0..SCC_TXT_LINES-1)
SCC_TXT_CC = SCC_TXT_BASE + 0x04        # column in it (0..SCC_TXT_COLS)
SCC_TXT_NL = SCC_TXT_BASE + 0x08        # newline (0x0A) count (u32, wraps)
SCC_TXT_BYTES = SCC_TXT_BASE + 0x0C     # TX bytes seen (0 = nothing to draw)
SCC_TXT_LINES = 6                       # ring of lines displayed (oldest .. current)
SCC_TXT_COLS = 80                       # 80 chars x 6 px = 480 px (full error lines) at pitch 8
SCC_TXT_GRID = SCC_TXT_BASE + 0x10      # u32 cell[SCC_TXT_LINES][SCC_TXT_COLS]
SCC_TXT_LEN = SCC_TXT_GRID + 4 * SCC_TXT_LINES * SCC_TXT_COLS     # u32 length[lines] (0..COLS)
assert SCC_TXT_LEN + 4 * SCC_TXT_LINES <= 0x00B90000


def emit_scc(e: E) -> None:
    """chn[0] = channel B, chn[1] = channel A (QEMU order); offsets 0..7: bit 1 = channel,
    bit 2 = data/control (it_shift 1, bit_swap).  No host backend: TX bytes are dropped
    unless the channel is in local loopback (MISC2_LCL_LOOP)."""
    a = e.a

    def ldw(d: int, c: int, i: int) -> None:
        e.ld(d, f"scc{c}_w", i)

    def ldr(d: int, c: int, i: int) -> None:
        e.ld(d, f"scc{c}_r", i)

    def str_(c: int, i: int, v: int) -> None:
        e.st(f"scc{c}_r", v, i)

    def stw(c: int, i: int, v: int) -> None:
        e.st(f"scc{c}_w", v, i)

    def rmw(kind: str, c: int, i: int, and_mask: int | None = None, or_mask: int = 0) -> None:
        name = f"scc{c}_{kind}"
        e.ld(R_V5, name, i)
        if and_mask is not None:
            e.andi(R_V5, R_V5, and_mask & 0xFF)
        if or_mask:
            e.ori(R_V5, R_V5, or_mask)
        e.st(name, R_V5, i)

    def noint(d: int, c: int) -> None:
        """d = IVEC_HINOINT if s.wregs[W_MINTR] & MINTR_STATUSHI else IVEC_LONOINT."""
        hilo(d, c, 0x60, 0x06)

    def hilo(d: int, c: int, hi: int, lo: int) -> None:
        sk = e.uid("shl")
        e.li(d, lo)
        e.ld(R_V5, f"scc{c}_w", 9)
        e.br_bits(R_V5, 0x10, sk, set_=False)
        e.li(d, hi)
        a.label(sk)

    # scc_irq_out: GLUE_IN_ESCC = chn0 line | chn1 line
    a.label("scc_irq_out")
    e.ld(R_A1, "scc0_lvl")
    e.ld(R_V0, "scc1_lvl")
    a.or_(R_A1, R_A1, R_V0)
    e.li(R_A0, GLUE_IN_ESCC)
    a.br("glue_set_irq")

    for c in (0, 1):
        o = 1 - c
        is_a = c == 1
        # scc{c}_chn_irq -> R_V0 (escc_update_irq_chn for channel c; clobbers V0..V2, V5)
        a.label(f"scc{c}_chn_irq")
        ldw(R_V1, c, 1)
        e.li(R_V0, 1)
        sk = e.uid("sci")
        e.br_bits(R_V1, 0x02, sk, set_=False)
        e.ld(R_V2, f"scc{c}_txint")
        e.br_if(R_V2, "==", 1, f"scc{c}_ci_r")
        a.label(sk)
        e.andi(R_V2, R_V1, 0x18)
        sk2 = e.uid("sci")
        e.br_if(R_V2, "==", 0x08, sk2)
        e.br_if(R_V2, "!=", 0x10, f"scc{c}_ci_brk")
        a.label(sk2)
        e.ld(R_V2, f"scc{c}_rxint")
        e.br_if(R_V2, "==", 1, f"scc{c}_ci_r")
        a.label(f"scc{c}_ci_brk")
        ldw(R_V1, c, 15)
        ldr(R_V2, c, 0)
        a.and_(R_V1, R_V1, R_V2)
        e.br_bits(R_V1, 0x80, f"scc{c}_ci_r")
        e.li(R_V0, 0)
        a.label(f"scc{c}_ci_r")
        a.ret()

    for c in (0, 1):
        o = 1 - c
        is_a = c == 1
        # scc{c}_upd: escc_update_irq(s) -> s.irq.set(chn(s) | chn(other))
        a.label(f"scc{c}_upd")
        e.enter(R_M0)
        e.call(f"scc{c}_chn_irq")
        a.mov(R_M0, R_V0)
        e.call(f"scc{o}_chn_irq")
        a.or_(R_M0, R_M0, R_V0)
        e.st(f"scc{c}_lvl", R_M0)
        e.call("scc_irq_out")
        e.leave(R_M0)

        # scc{c}_setrx
        a.label(f"scc{c}_setrx")
        e.sti(f"scc{c}_rxint", 1)
        e.sti(f"scc{c}_rx_svc", 1)
        if is_a:
            rmw("r", c, 3, or_mask=0x20)
            hilo(R_V0, c, 0x30, 0x0C)
            str_(o, 2, R_V0)
        else:
            rmw("r", o, 3, or_mask=0x04)
            hilo(R_V0, c, 0x20, 0x04)
            str_(c, 2, R_V0)
        a.br(f"scc{c}_upd")

        # scc{c}_settx
        a.label(f"scc{c}_settx")
        e.sti(f"scc{c}_txint", 1)
        e.ld(R_V0, f"scc{c}_rx_svc")
        e.br_if(R_V0, "!=", 0, f"scc{c}_stx_r")
        e.sti(f"scc{c}_tx_svc", 1)
        ldw(R_V1, c, 1)
        sk = e.uid("stx")
        if is_a:
            e.br_bits(R_V1, 0x02, sk, set_=False)
            rmw("r", c, 3, or_mask=0x10)
            a.label(sk)
            hilo(R_V0, c, 0x10, 0x08)
            str_(o, 2, R_V0)
        else:
            e.li(R_V0, 0)
            str_(c, 2, R_V0)
            e.br_bits(R_V1, 0x02, sk, set_=False)
            rmw("r", o, 3, or_mask=0x02)
            a.label(sk)
        a.br(f"scc{c}_upd")
        a.label(f"scc{c}_stx_r")
        a.ret()

        # scc{c}_clrrx
        a.label(f"scc{c}_clrrx")
        e.sti(f"scc{c}_rxint", 0)
        e.sti(f"scc{c}_rx_svc", 0)
        noint(R_V0, c)
        if is_a:
            str_(o, 2, R_V0)
            rmw("r", c, 3, and_mask=~0x20)
        else:
            str_(c, 2, R_V0)
            rmw("r", o, 3, and_mask=~0x04)
        e.ld(R_V0, f"scc{c}_txint")
        e.br_if(R_V0, "==", 0, f"scc{c}_upd")
        e.enter()
        e.call(f"scc{c}_settx")
        e.call(f"scc{c}_upd")
        e.leave()

        # scc{c}_clrtx
        a.label(f"scc{c}_clrtx")
        e.sti(f"scc{c}_txint", 0)
        e.sti(f"scc{c}_tx_svc", 0)
        noint(R_V0, c)
        if is_a:
            str_(o, 2, R_V0)
            rmw("r", c, 3, and_mask=~0x10)
        else:
            rmw("r", o, 3, and_mask=~0x02)
            str_(c, 2, R_V0)
        e.ld(R_V0, f"scc{c}_rxint")
        e.br_if(R_V0, "==", 0, f"scc{c}_upd")
        e.enter()
        e.call(f"scc{c}_setrx")
        e.call(f"scc{c}_upd")
        e.leave()

        # scc{c}_soft: escc_soft_reset_chn (no IRQ update, as in QEMU)
        a.label(f"scc{c}_soft")
        e.li(R_V0, 0)
        for n in ("reg", "rx", "tx", "rxint", "txint", "rx_svc", "tx_svc"):
            e.st(f"scc{c}_{n}", R_V0)
        stw(c, 0, R_V0)
        rmw("w", c, 1, and_mask=0x24)
        rmw("w", c, 3, and_mask=~0x01)
        rmw("w", c, 4, or_mask=0x04)
        rmw("w", c, 5, and_mask=0x61)
        rmw("w", c, 9, and_mask=~0x20)
        rmw("w", c, 10, and_mask=0x60)
        rmw("w", c, 14, and_mask=0xC3, or_mask=0x20)
        e.li(R_V0, 0xF8)
        stw(c, 15, R_V0)
        rmw("r", c, 0, and_mask=0xB8, or_mask=0x44)
        rmw("r", c, 1, and_mask=0x01, or_mask=0x06)
        e.li(R_V0, 0)
        str_(c, 3, R_V0)
        rmw("r", c, 10, and_mask=0x40)
        a.ret()

        # scc{c}_hard: escc_hard_reset_chn
        a.label(f"scc{c}_hard")
        e.enter()
        e.call(f"scc{c}_soft")
        rmw("w", c, 9, and_mask=0x03, or_mask=0xC0)
        e.li(R_V0, 0)
        stw(c, 10, R_V0)
        e.li(R_V0, 0x08)
        stw(c, 11, R_V0)
        rmw("w", c, 14, and_mask=0xC0, or_mask=0x30)
        e.leave()

    # scc_rd(R_A0 = offset 0..7) -> R_V0
    a.label("scc_rd")
    e.br_bits(R_A0, 2, "scc_rd_c1")
    for c in (0, 1):
        if c == 1:
            a.label("scc_rd_c1")
        e.br_bits(R_A0, 4, f"scc{c}_rd_data")
        e.ld(R_V1, f"scc{c}_reg")
        e.ldx(R_V0, f"scc{c}_r", R_V1)
        e.sti(f"scc{c}_reg", 0)
        a.ret()
        a.label(f"scc{c}_rd_data")
        rmw("r", c, 0, and_mask=~0x01)
        e.enter()
        e.call(f"scc{c}_clrrx")
        e.ld(R_V0, f"scc{c}_rx")
        e.leave()

    # scc_wr(R_A0 = offset 0..7, R_A1 = value)
    a.label("scc_wr")
    a.andl(R_A1, R_A1, 0xFF)
    e.br_bits(R_A0, 2, "scc_wr_c1")
    for c in (0, 1):
        p = f"scc{c}_w_"
        if c == 1:
            a.label("scc_wr_c1")
        e.br_bits(R_A0, 4, p + "data")
        e.enter(R_M0, R_M1)
        a.mov(R_M1, R_A1)
        e.li(R_M0, 0)                               # newreg
        e.ld(R_V0, f"scc{c}_reg")
        e.br_if(R_V0, "!=", 0, p + "n0")
        # W_CMD
        e.andi(R_M0, R_M1, 0x07)
        e.andi(R_V1, R_M1, 0x38)
        e.br_if(R_V1, "!=", 0x08, p + "c1")
        a.ori(R_M0, R_M0, 0x08)
        a.br(p + "tail")
        a.label(p + "c1")
        e.br_if(R_V1, "!=", 0x28, p + "c2")
        e.call(f"scc{c}_clrtx")
        a.br(p + "tail")
        a.label(p + "c2")
        e.br_if(R_V1, "!=", 0x38, p + "tail")
        e.ld(R_V0, f"scc{c}_rx_svc")
        e.br_if(R_V0, "==", 0, p + "ius2")
        e.sti(f"scc{c}_rx_svc", 0)
        e.ld(R_V0, f"scc{c}_txint")
        e.br_if(R_V0, "==", 0, p + "ius3")
        e.call(f"scc{c}_settx")
        a.br(p + "ius3")
        a.label(p + "ius2")
        e.sti(f"scc{c}_tx_svc", 0)                 # (no-op when already 0)
        a.label(p + "ius3")
        e.call(f"scc{c}_upd")
        a.br(p + "tail")
        a.label(p + "n0")
        e.br_if(R_V0, "!=", 3, p + "n3")
        stw(c, 3, R_M1)
        e.br_bits(R_M1, 0x10, p + "tail", set_=False)
        rmw("r", c, 0, or_mask=0x10)
        a.br(p + "tail")
        a.label(p + "n3")
        e.br_if(R_V0, "!=", 4, p + "n4")
        stw(c, 4, R_M1)
        rmw("r", c, 1, or_mask=0x01)
        a.br(p + "tail")
        a.label(p + "n4")
        e.br_if(R_V0, "==", 12, p + "brg")
        e.br_if(R_V0, "!=", 13, p + "n13")
        a.label(p + "brg")
        e.stx(f"scc{c}_w", R_V0, R_M1)
        e.stx(f"scc{c}_r", R_V0, R_M1)
        a.br(p + "tail")
        a.label(p + "n13")
        e.br_if(R_V0, "!=", 9, p + "plain")
        e.andi(R_V1, R_M1, 0xC0)
        e.br_if(R_V1, "==", 0, p + "tail")
        e.br_if(R_V1, "!=", 0x40, p + "r2")
        e.call("scc0_soft")
        e.leave(R_M0, R_M1)
        a.label(p + "r2")
        e.br_if(R_V1, "!=", 0x80, p + "r3")
        e.call("scc1_soft")
        e.leave(R_M0, R_M1)
        a.label(p + "r3")
        e.call("scc0_hard")
        e.call("scc1_hard")
        e.leave(R_M0, R_M1)
        a.label(p + "plain")                         # W_INTR, W_IVEC, 5..8, 10, 11, 14, 15
        e.stx(f"scc{c}_w", R_V0, R_M1)
        a.label(p + "tail")
        e.ld(R_V0, f"scc{c}_reg")
        e.br_if(R_V0, "==", 0, p + "set")
        e.li(R_M0, 0)
        a.label(p + "set")
        e.st(f"scc{c}_reg", R_M0)
        e.leave(R_M0, R_M1)
        # SERIAL_DATA
        a.label(p + "data")
        e.enter(R_M0)
        a.mov(R_M0, R_A1)
        e.sti(f"scc{c}_txint", 0)
        e.call(f"scc{c}_upd")
        e.st(f"scc{c}_tx", R_M0)
        if c == 1:
            # Diagnostics for ESCC channel A TX (ROM-free q800 Dross logs over it; otherwise no
            # host backend).  Both are gated by one flags load; R_M0 (the byte) and R_V0 (the
            # flags) stay live across the text record for the COM1 test below.
            a.movl(R_V1, QCFG_ADDR)
            a.addi(R_TMP, R_V1, QCFG_OFF["flags"])
            a.ld32_phys(R_V0, R_TMP)
            # QCFG_F_HUD | QCFG_F_BOOTREC: bounded per-char record for quadra_stage2_hud.scc_draw.
            # One u32 cell, a column, the line length, a byte counter; always the same small work.
            sct_t = e.uid("scc_txt")
            a.testl(R_V0, QCFG_F_HUD | QCFG_F_BOOTREC)
            e.bcc(CC_E, sct_t)
            a.movl(R_TMP, SCC_TXT_BYTES)
            a.ld32_cms(R_V1, R_TMP)
            a.addi(R_V1, R_V1, 1)
            a.st32_cms(R_TMP, R_V1)
            sc_cr = e.uid("scc_cr")
            a.cmpi(R_M0, 0x0D)                  # CR: ignored ("\r\n" counts one newline)
            e.bcc(CC_E, sc_cr)
            sc_nl = e.uid("scc_nl")
            a.cmpi(R_M0, 0x0A)                  # LF: next line, newline count
            e.bcc(CC_E, sc_nl)
            a.movl(R_TMP, SCC_TXT_CC)
            a.ld32_cms(R_V1, R_TMP)             # col
            e.br_if(R_V1, ">=u", SCC_TXT_COLS, sc_cr)   # line full: byte dropped
            a.movl(R_TMP, SCC_TXT_CL)
            a.ld32_cms(R_V2, R_TMP)             # line
            a.shli(R_A0, R_V2, 6)
            a.shli(R_A1, R_V2, 4)
            a.add(R_A0, R_A0, R_A1)             # line * 80
            a.add(R_A0, R_A0, R_V1)             # + col
            a.movl(R_A1, SCC_TXT_GRID)
            a.shladd(R_A0, R_A0, R_A1, 2)
            a.st32_cms(R_A0, R_M0)              # the byte (u32 cell, capitalised when drawn)
            a.addi(R_V1, R_V1, 1)
            a.movl(R_TMP, SCC_TXT_CC)
            a.st32_cms(R_TMP, R_V1)
            a.movl(R_TMP, SCC_TXT_LEN)
            a.shladd(R_TMP, R_V2, R_TMP, 2)
            a.st32_cms(R_TMP, R_V1)             # length[line] = col + 1
            e.br(sc_cr)
            a.label(sc_nl)
            a.movl(R_TMP, SCC_TXT_NL)
            a.ld32_cms(R_V1, R_TMP)
            a.addi(R_V1, R_V1, 1)
            a.st32_cms(R_TMP, R_V1)
            a.movl(R_TMP, SCC_TXT_CL)
            a.ld32_cms(R_V2, R_TMP)
            a.addi(R_V2, R_V2, 1)
            sc_cl = e.uid("scc_cl")
            e.br_if(R_V2, "<u", SCC_TXT_LINES, sc_cl)
            e.li(R_V2, 0)
            a.label(sc_cl)
            a.movl(R_TMP, SCC_TXT_CL)
            a.st32_cms(R_TMP, R_V2)
            a.movl(R_TMP, SCC_TXT_CC)
            e.li(R_V3, 0)
            a.st32_cms(R_TMP, R_V3)
            a.movl(R_TMP, SCC_TXT_LEN)
            a.shladd(R_TMP, R_V2, R_TMP, 2)
            a.st32_cms(R_TMP, R_V3)             # length[new line] = 0
            a.label(sc_cr)
            a.label(sct_t)
            # QCFG_F_COM1_TRACE: mirror the byte to COM1.
            a.testi(R_V0, QCFG_F_COM1_TRACE)
            sct = e.uid("sctrace")
            e.bcc(CC_E, sct)
            a.mov(R_A0, R_M0)
            a.call("com1_putc")
            a.label(sct)
        ldw(R_V0, c, 5)
        e.br_bits(R_V0, 0x08, p + "dn", set_=False)
        ldw(R_V0, c, 14)
        e.br_bits(R_V0, 0x10, p + "dn", set_=False)
        rmw("r", c, 0, or_mask=0x01)                # serial_receive_byte (local loopback)
        e.st(f"scc{c}_rx", R_M0)
        e.call(f"scc{c}_setrx")
        a.label(p + "dn")
        rmw("r", c, 0, or_mask=0x04)
        rmw("r", c, 1, or_mask=0x01)
        e.call(f"scc{c}_settx")
        e.leave(R_M0)

    # scc_a_inject(R_A0 = byte) -> R_V0 = 1 if the channel-A receiver accepted it, 0 if busy.
    # Used by the VAIO Stage-2 deadline to type the ordinary `shutdown` command into the
    # guest's SCC-A console (q800-console) exactly as a host serial chardev would.
    a.label("scc_a_inject")
    e.enter(R_M0)
    a.mov(R_M0, R_A0)
    e.ld(R_V0, "scc1_rxint")
    sai_busy = e.uid("sai_b")
    sai_done = e.uid("sai_d")
    e.br_if(R_V0, "!=", 0, sai_busy)
    e.st("scc1_rx", R_M0)
    rmw("r", 1, 0, or_mask=0x01)        # RR0.RXAV
    e.sti("scc1_rxint", 1)
    e.sti("scc1_rx_svc", 1)
    rmw("r", 1, 3, or_mask=0x20)        # RR3.RX char available
    hilo(R_V0, 1, 0x30, 0x0C)
    str_(0, 2, R_V0)
    e.call("scc1_upd")
    a.addi(R_V0, 63, 1)
    a.br(sai_done)
    a.label(sai_busy)
    a.addi(R_V0, 63, 0)
    a.label(sai_done)
    e.leave(R_M0)

    # scc_status_byte(R_A0 = byte): append a byte to the same bounded SCC-A diagnostic text
    # ring the HUD draws (and mirror to COM1 when QCFG_F_COM1_TRACE is set).  The S4/status
    # messages are thus visible to the camera and serial logs without touching guest state.
    a.label("scc_status_byte")
    e.enter(R_M0, R_V0, R_V1, R_V2)
    a.mov(R_M0, R_A0)
    a.movl(R_TMP, QCFG_ADDR)
    a.addi(R_TMP, R_TMP, QCFG_OFF["flags"])
    a.ld32_phys(R_V0, R_TMP)
    ssb_skip = e.uid("ssb_s")
    a.testl(R_V0, QCFG_F_HUD | QCFG_F_BOOTREC)
    e.bcc(CC_E, ssb_skip)
    a.movl(R_TMP, SCC_TXT_BYTES)
    a.ld32_cms(R_V1, R_TMP)
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_TMP, R_V1)
    ssb_cr = e.uid("ssb_cr")
    a.cmpi(R_M0, 0x0D)
    e.bcc(CC_E, ssb_cr)
    ssb_nl = e.uid("ssb_nl")
    a.cmpi(R_M0, 0x0A)
    e.bcc(CC_E, ssb_nl)
    a.movl(R_TMP, SCC_TXT_CC)
    a.ld32_cms(R_V1, R_TMP)
    e.br_if(R_V1, ">=u", SCC_TXT_COLS, ssb_cr)
    a.movl(R_TMP, SCC_TXT_CL)
    a.ld32_cms(R_V2, R_TMP)
    a.shli(R_A0, R_V2, 6)
    a.shli(R_A1, R_V2, 4)
    a.add(R_A0, R_A0, R_A1)
    a.add(R_A0, R_A0, R_V1)
    a.movl(R_A1, SCC_TXT_GRID)
    a.shladd(R_A0, R_A0, R_A1, 2)
    a.st32_cms(R_A0, R_M0)
    a.addi(R_V1, R_V1, 1)
    a.movl(R_TMP, SCC_TXT_CC)
    a.st32_cms(R_TMP, R_V1)
    a.movl(R_TMP, SCC_TXT_LEN)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.st32_cms(R_TMP, R_V1)
    e.br(ssb_cr)
    a.label(ssb_nl)
    a.movl(R_TMP, SCC_TXT_NL)
    a.ld32_cms(R_V1, R_TMP)
    a.addi(R_V1, R_V1, 1)
    a.st32_cms(R_TMP, R_V1)
    a.movl(R_TMP, SCC_TXT_CL)
    a.ld32_cms(R_V2, R_TMP)
    a.addi(R_V2, R_V2, 1)
    ssb_cl = e.uid("ssb_cl")
    e.br_if(R_V2, "<u", SCC_TXT_LINES, ssb_cl)
    e.li(R_V2, 0)
    a.label(ssb_cl)
    a.movl(R_TMP, SCC_TXT_CL)
    a.st32_cms(R_TMP, R_V2)
    a.movl(R_TMP, SCC_TXT_CC)
    e.li(R_V3, 0)
    a.st32_cms(R_TMP, R_V3)
    a.movl(R_TMP, SCC_TXT_LEN)
    a.shladd(R_TMP, R_V2, R_TMP, 2)
    a.st32_cms(R_TMP, R_V3)
    a.label(ssb_cr)
    a.testi(R_V0, QCFG_F_COM1_TRACE)
    ssb_tr = e.uid("ssb_tr")
    e.bcc(CC_E, ssb_tr)
    a.mov(R_A0, R_M0)
    a.call("com1_putc")
    a.label(ssb_tr)
    a.label(ssb_skip)
    e.leave(R_M0, R_V0, R_V1, R_V2)

    # scc_init: escc_reset (state already zeroed by io_init)
    a.label("scc_init")
    for c in (0, 1):
        e.li(R_V0, 0x04)
        str_(c, 0, R_V0)
    a.ret()


# =============================================================================
# SWIM (quadra_periph.SWIM: no drives)
# =============================================================================


def emit_swim(e: E) -> None:
    """IWM/ISM register personalities; `swim_map` tracks which one is mapped (reset does
    not remap, as in QEMU)."""
    a = e.a

    def latch() -> None:
        """R_V0 = IWM register selected by offset R_A0 (updates iwm_latches; clobbers V1, V2)."""
        a.shri(R_V1, R_A0, 9)
        a.shri(R_V2, R_V1, 1)
        a.andi(R_V2, R_V2, 7)
        e.li(R_V0, 1)
        a.sll(R_V2, R_V0, R_V2)                     # 1 << latch
        e.ld(R_V0, "swim_iwm_latches")
        st, done = e.uid("swl"), e.uid("swl")
        e.br_bits(R_V1, 1, st)
        a.andn(R_V0, R_V0, R_V2)
        a.br(done)
        a.label(st)
        a.or_(R_V0, R_V0, R_V2)
        a.label(done)
        e.st("swim_iwm_latches", R_V0)
        e.andi(R_V1, R_V0, 0x10)
        a.shri(R_V1, R_V1, 4)
        e.andi(R_V0, R_V0, 0xC0)
        a.shri(R_V0, R_V0, 5)
        a.or_(R_V0, R_V0, R_V1)

    # swim_rd(R_A0 = offset) -> R_V0
    a.label("swim_rd")
    e.ld(R_V0, "swim_map")
    e.br_if(R_V0, "!=", 0, "swr_ism")
    latch()
    a.mov(R_V1, R_V0)
    e.li(R_V0, 0)
    e.br_if(R_V1, "!=", 0, "swr_ret")              # IWM_READALLONES
    e.li(R_V0, 0xFF)
    a.ret()
    a.label("swr_ism")
    a.shri(R_V1, R_A0, 9)
    e.li(R_V0, 0)
    e.br_if(R_V1, "!=", 12, "swr_n12")             # READ_PHASE
    e.ld(R_V0, "swim_phase")
    a.ret()
    a.label("swr_n12")
    e.br_if(R_V1, "!=", 15, "swr_n15")             # READ_HANDSHAKE
    e.ld(R_V1, "swim_phase")
    e.br_if(R_V1, "!=", 0x77, "swr_ret")
    e.li(R_V0, 0x08)
    a.ret()
    a.label("swr_n15")
    e.br_if(R_V1, "!=", 11, "swr_n11")             # READ_PARAMETER
    e.ld(R_V1, "swim_pram_idx")
    e.ldx(R_V0, "swim_pram", R_V1)
    a.addi(R_V1, R_V1, 1)
    e.andi(R_V1, R_V1, 0xF)
    e.st("swim_pram_idx", R_V1)
    a.ret()
    a.label("swr_n11")
    e.br_if(R_V1, "!=", 14, "swr_ret")             # READ_STATUS
    e.ld(R_V0, "swim_status")
    e.clr_bits(R_V0, R_V0, 0x40)
    e.ld(R_V1, "swim_swim_mode")
    e.br_if(R_V1, "!=", 1, "swr_ret")
    a.ori(R_V0, R_V0, 0x40)
    a.label("swr_ret")
    a.ret()

    # swim_wr(R_A0 = offset, R_A1 = value)
    a.label("swim_wr")
    a.andl(R_A1, R_A1, 0xFF)
    e.ld(R_V0, "swim_map")
    e.br_if(R_V0, "!=", 0, "sww_ism")
    latch()
    e.stx("swim_iwmregs", R_V0, R_A1)
    e.br_if(R_V0, "!=", 6, "sww_ret")              # IWM_WRITESETMODE: 1,0,1,1 on bit 6
    e.ld(R_V1, "swim_iwm_switch")
    e.andi(R_V2, R_A1, 0x40)
    e.br_if(R_V1, "==", 1, "sww_s1")
    e.br_if(R_V1, "==", 3, "sww_s3")
    e.br_if(R_V1, ">u", 3, "sww_ret")
    e.br_if(R_V2, "==", 0, "sww_ret")              # states 0, 2: need bit set
    a.label("sww_inc")
    a.addi(R_V1, R_V1, 1)
    e.st("swim_iwm_switch", R_V1)
    a.ret()
    a.label("sww_s1")
    e.br_if(R_V2, "==", 0, "sww_inc")
    a.ret()
    a.label("sww_s3")
    e.br_if(R_V2, "==", 0, "sww_ret")
    e.sti("swim_mode", 1)
    e.ld(R_V0, "swim_swim_mode")
    a.ori(R_V0, R_V0, 0x40)
    e.st("swim_swim_mode", R_V0)
    e.sti("swim_iwm_switch", 0)
    e.sti("swim_map", 1)
    a.ret()
    a.label("sww_ism")
    a.shri(R_V1, R_A0, 9)
    e.br_if(R_V1, "!=", 4, "sww_n4")               # WRITE_PHASE
    e.st("swim_phase", R_A1)
    a.ret()
    a.label("sww_n4")
    e.br_if(R_V1, "!=", 6, "sww_n6")               # WRITE_MODE0
    e.ld(R_V0, "swim_swim_mode")
    a.andn(R_V0, R_V0, R_A1)
    e.st("swim_swim_mode", R_V0)
    e.sti("swim_pram_idx", 0)
    e.br_bits(R_V0, 0x40, "sww_ret")
    e.sti("swim_mode", 0)
    e.sti("swim_iwm_latches", 0)
    e.sti("swim_map", 0)
    a.ret()
    a.label("sww_n6")
    e.br_if(R_V1, "!=", 7, "sww_n7")               # WRITE_MODE1
    e.ld(R_V0, "swim_swim_mode")
    a.or_(R_V0, R_V0, R_A1)
    e.st("swim_swim_mode", R_V0)
    a.ret()
    a.label("sww_n7")
    e.br_if(R_V1, "!=", 3, "sww_ret")              # WRITE_PARAMETER
    e.ld(R_V1, "swim_pram_idx")
    e.stx("swim_pram", R_V1, R_A1)
    a.addi(R_V1, R_V1, 1)
    e.andi(R_V1, R_V1, 0xF)
    e.st("swim_pram_idx", R_V1)
    a.label("sww_ret")
    a.ret()

    # swim_init: sysbus_swim_reset on zeroed state (IWM mapped)
    a.label("swim_init")
    a.ret()


# =============================================================================
# SONIC (quadra_periph.DP8393X: q800 it_shift 2, big-endian, no network backend)
# =============================================================================

SONIC_TXBUF_BYTES = 0x10000


def emit_sonic(e: E) -> None:
    """Register file, commands, CAM load, RRA, watchdog timer, transmit (frames dropped) and
    RCR loopback receive.  Descriptor/buffer DMA reaches guest RAM only (other addresses read
    as 0 and ignore writes).  CR.HTX transmit loops stop after one pass instead of spinning."""
    import quadra_periph as P

    a = e.a
    R = {k[6:]: v for k, v in vars(P).items() if k.startswith("SONIC_") and isinstance(v, int)}
    CR, DCR, RCR, TCR, IMR, ISR = R["CR"], R["DCR"], R["RCR"], R["TCR"], R["IMR"], R["ISR"]
    DW = R["DCR_DW"]

    def rg(d: int, reg: int) -> None:
        e.ld(d, "son_regs", reg)

    def sg(reg: int, v: int) -> None:
        e.st("son_regs", v, reg)

    def rmw(reg: int, and_mask: int | None = None, or_mask: int = 0) -> None:
        rg(R_V5, reg)
        if and_mask is not None:
            e.andi(R_V5, R_V5, and_mask & 0xFFFF)
        if or_mask:
            e.ori(R_V5, R_V5, or_mask)
        sg(reg, R_V5)

    def pair(d: int, hi: int, lo: int, lo_mask: int = 0xFFFF) -> None:
        """d = (regs[hi] << 16) | (regs[lo] & lo_mask)   (clobbers R_V5)"""
        rg(d, hi)
        a.shli(d, d, 16)
        rg(R_V5, lo)
        if lo_mask != 0xFFFF:
            e.andi(R_V5, R_V5, lo_mask)
        a.or_(d, d, R_V5)

    # ------------------------------------------------------------------ DMA (guest RAM only)
    # son_rd8(R_A0 = guest PA) -> R_V0           (clobbers V1)
    a.label("son_rd8")
    e.li(R_V0, 0)
    e.ld(R_V1, "son_ramsz")
    e.br_if(R_A0, ">=u", Reg(R_V1), "srd8_r")
    a.movl(R_V1, Q_GUEST_RAM_PA)
    a.add(R_V1, R_V1, R_A0)
    a.ld8_phys(R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFF)
    a.label("srd8_r")
    a.ret()

    # son_wr8(R_A0 = guest PA, R_A1 = byte)       (clobbers V1)
    a.label("son_wr8")
    e.ld(R_V1, "son_ramsz")
    e.br_if(R_A0, ">=u", Reg(R_V1), "swr8_r")
    a.movl(R_V1, Q_GUEST_RAM_PA)
    a.add(R_V1, R_V1, R_A0)
    a.st8_guest(R_V1, R_A1)
    if getattr(a, "JIT", False):  # guest RAM store behind the CPU's back: drop stale JIT code
        from m68k040_jit import emit_jit_device_store
        emit_jit_device_store(a, R_V1, 1)
    a.label("swr8_r")
    a.ret()

    # son_get(R_A0 = addr, R_A1 = word offset) -> R_V0 (u16)   (dp8393x_get; clobbers A0, V1, V2)
    a.label("son_get")
    e.enter(R_M0)
    rg(R_V0, DCR)
    e.br_bits(R_V0, DW, "sget_dw")
    a.shli(R_V1, R_A1, 1)
    a.add(R_A0, R_A0, R_V1)
    a.br("sget_rd")
    a.label("sget_dw")
    a.shli(R_V1, R_A1, 2)
    a.add(R_A0, R_A0, R_V1)
    a.addi(R_A0, R_A0, 2)                           # low 16 bits of the BE 32-bit word
    a.label("sget_rd")
    e.call("son_rd8")
    a.shli(R_M0, R_V0, 8)
    a.addi(R_A0, R_A0, 1)
    e.call("son_rd8")
    a.or_(R_V0, R_V0, R_M0)
    e.leave(R_M0)

    # son_put(R_A0 = addr, R_A1 = word offset, R_A2 = value)  (dp8393x_put)
    a.label("son_put")
    e.enter(R_M0)
    a.andl(R_M0, R_A2, 0xFFFF)
    rg(R_V0, DCR)
    e.br_bits(R_V0, DW, "sput_dw")
    a.shli(R_V1, R_A1, 1)
    a.add(R_A0, R_A0, R_V1)
    a.br("sput_wr")
    a.label("sput_dw")
    a.shli(R_V1, R_A1, 2)
    a.add(R_A0, R_A0, R_V1)
    e.li(R_A1, 0)
    e.call("son_wr8")
    a.addi(R_A0, R_A0, 1)
    e.li(R_A1, 0)
    e.call("son_wr8")
    a.addi(R_A0, R_A0, 1)
    a.label("sput_wr")
    a.shri(R_A1, R_M0, 8)
    e.call("son_wr8")
    a.addi(R_A0, R_A0, 1)
    a.andl(R_A1, R_M0, 0xFF)
    e.call("son_wr8")
    e.leave(R_M0)

    def get(dst_reg: int | None, base_fn, off: int | None = None, off_reg: int | None = None) -> None:
        """R_V0 = son_get(base, off); optionally regs[dst_reg] = R_V0."""
        base_fn(R_A0)
        if off_reg is not None:
            a.mov(R_A1, off_reg)
        else:
            e.li(R_A1, off)
        e.call("son_get")
        if dst_reg is not None:
            sg(dst_reg, R_V0)

    cdp = lambda d: pair(d, R["URRA"], R["CDP"])            # noqa: E731
    rrp = lambda d: pair(d, R["URRA"], R["RRP"])            # noqa: E731
    crda = lambda d: pair(d, R["URDA"], R["CRDA"], 0xFFFE)  # noqa: E731
    ttda = lambda d: pair(d, R["UTDA"], R["TTDA"], 0xFFFE)  # noqa: E731

    # ------------------------------------------------------------------ IRQ
    a.label("son_update_irq")
    rg(R_V0, IMR)
    rg(R_V1, ISR)
    a.and_(R_V0, R_V0, R_V1)
    e.li(R_A1, 0)
    e.br_if(R_V0, "==", 0, "sui_l")
    e.li(R_A1, 1)
    a.label("sui_l")
    e.st("son_irq", R_A1)
    e.li(R_A0, GLUE_IN_SONIC)
    a.br("glue_set_irq")

    # ------------------------------------------------------------------ CAM / RRA
    def desc_size(d: int) -> None:
        """d = 2 * 4 * width (8, or 16 with DCR.DW)."""
        sk = e.uid("dsz")
        e.li(d, 8)
        rg(R_V5, DCR)
        e.br_bits(R_V5, DW, sk, set_=False)
        e.li(d, 16)
        a.label(sk)

    a.label("son_load_cam")
    e.enter(R_M0)
    a.label("slc_lp")
    rg(R_V0, R["CDC"])
    e.br_bits(R_V0, 0x1F, "slc_done", set_=False)
    get(None, cdp, 0)
    a.andi(R_M0, R_V0, 0xF)
    a.shli(R_V0, R_M0, 1)
    a.add(R_M0, R_M0, R_V0)                         # 3 * index
    for j in range(3):
        get(None, cdp, j + 1)
        a.addi(R_V1, R_M0, j) if j else a.mov(R_V1, R_M0)
        e.stx("son_cam", R_V1, R_V0)
    rg(R_V0, R["CDC"])
    a.addi(R_V0, R_V0, -1)
    a.andl(R_V0, R_V0, 0xFFFF)
    sg(R["CDC"], R_V0)
    desc_size(R_V1)
    rg(R_V0, R["CDP"])
    a.add(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFFFF)
    sg(R["CDP"], R_V0)
    a.br("slc_lp")
    a.label("slc_done")
    get(R["CE"], cdp, 0)
    rmw(CR, and_mask=~R["CR_LCAM"])
    rmw(ISR, or_mask=R["ISR_LCD"])
    e.call("son_update_irq")
    e.leave(R_M0)

    a.label("son_read_rra")
    e.enter()
    for j, n in enumerate(("CRBA0", "CRBA1", "RBWC0", "RBWC1")):
        get(R[n], rrp, j)
    desc_size(R_V1)
    rg(R_V0, R["RRP"])
    a.add(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFFFF)
    rg(R_V1, R["REA"])
    e.br_if(R_V0, "!=", Reg(R_V1), "srr_1")
    rg(R_V0, R["RSA"])
    a.label("srr_1")
    sg(R["RRP"], R_V0)
    rg(R_V1, R["RWP"])
    e.br_if(R_V0, "!=", Reg(R_V1), "srr_2")
    rmw(ISR, or_mask=R["ISR_RBE"])
    e.call("son_update_irq")
    a.label("srr_2")
    e.sti("son_last_rba_full", 0)
    e.leave()

    # ------------------------------------------------------------------ watchdog timer (WT counts at 5 MHz)
    a.label("son_wd_delete")
    e.sti("t_sonwd_lo", -1)
    e.sti("t_sonwd_hi", -1)
    a.ret()

    a.label("son_set_next_tick")
    rg(R_V0, CR)
    e.br_bits(R_V0, R["CR_STP"], "son_wd_delete")
    e.enter()
    e.call("plat_now")
    e.st("son_wt_lo", R_V0)
    e.st("son_wt_hi", R_V1)
    pair(R_A0, R["WT1"], R["WT0"])
    e.li(R_A1, 1_000_000_000 // 5_000_000)
    e.call("io_umul32")                             # delay = ticks * 200 ns
    e.ld(R_V2, "son_wt_lo")
    e.ld(R_V3, "son_wt_hi")
    e.add64(R_V0, R_V1, R_V0, R_V1, R_V2, R_V3)
    e.st("t_sonwd_lo", R_V0)
    e.st("t_sonwd_hi", R_V1)
    e.leave()

    a.label("son_update_wt")
    rg(R_V0, CR)
    e.br_bits(R_V0, R["CR_STP"], "son_wd_delete")
    e.enter(R_M0)
    e.call("plat_now")
    e.ld(R_V2, "son_wt_lo")
    e.ld(R_V3, "son_wt_hi")
    e.sub64(R_A0, R_A1, R_V0, R_V1, R_V2, R_V3)     # now - last_update (>= 0)
    e.li(R_A2, 0)
    e.li(R_V3, 5_000_000)
    e.call("io_udiv96")
    a.mov(R_M0, R_V0)
    pair(R_V0, R["WT1"], R["WT0"])
    a.add(R_V0, R_V0, R_M0)                         # val - trunc(elapsed / 5e6), elapsed <= 0
    a.shri(R_V1, R_V0, 16)
    sg(R["WT1"], R_V1)
    a.andl(R_V0, R_V0, 0xFFFF)
    sg(R["WT0"], R_V0)
    e.call("son_set_next_tick")
    e.leave(R_M0)

    a.label("sonic_wd_fire")
    e.sti("t_sonwd_lo", -1)
    e.sti("t_sonwd_hi", -1)
    rg(R_V0, CR)
    e.br_bits(R_V0, R["CR_STP"], "swf_r")
    e.enter()
    e.li(R_V0, 0xFFFF)
    sg(R["WT1"], R_V0)
    sg(R["WT0"], R_V0)
    e.call("son_set_next_tick")
    rmw(ISR, or_mask=R["ISR_TC"])
    e.call("son_update_irq")
    e.leave()
    a.label("swf_r")
    a.ret()

    # ------------------------------------------------------------------ TX buffer (packed bytes)
    # son_txb_wb(R_A0 = idx, R_A1 = byte) / son_txb_rb(R_A0 = idx) -> R_V0  (clobber V1..V3)
    a.label("son_txb_wb")
    a.andi(R_V1, R_A0, 3)
    a.shli(R_V1, R_V1, 3)
    e.li(R_V2, 0xFF)
    a.sll(R_V2, R_V2, R_V1)
    a.andl(R_V0, R_A1, 0xFF)
    a.sll(R_V0, R_V0, R_V1)
    a.shri(R_V1, R_A0, 2)
    e.ldx(R_V3, "son_txbuf", R_V1)
    a.andn(R_V3, R_V3, R_V2)
    a.or_(R_V3, R_V3, R_V0)
    e.stx("son_txbuf", R_V1, R_V3)
    a.ret()

    a.label("son_txb_rb")
    a.shri(R_V1, R_A0, 2)
    e.ldx(R_V0, "son_txbuf", R_V1)
    a.andi(R_V1, R_A0, 3)
    a.shli(R_V1, R_V1, 3)
    a.srl(R_V0, R_V0, R_V1)
    a.andl(R_V0, R_V0, 0xFF)
    a.ret()

    # ------------------------------------------------------------------ transmit
    #   M0 = ttda, M1 = tx_len, M2 = i, M3 = scratch
    a.label("son_transmit")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)
    a.label("stx_lp")
    rg(R_V0, R["CTDA"])
    sg(R["TTDA"], R_V0)
    e.li(R_M1, 0)
    ttda(R_M0)
    for off, n in ((1, "TCR"), (2, "TPS"), (3, "TFC"), (4, "TSA0"), (5, "TSA1"), (6, "TFS")):
        a.mov(R_A0, R_M0)
        e.li(R_A1, off)
        e.call("son_get")
        if n == "TCR":
            e.andi(R_V0, R_V0, 0xF000)
        sg(R[n], R_V0)
    rg(R_V0, TCR)
    e.br_bits(R_V0, R["TCR_PINT"], "stx_pint")
    rmw(ISR, and_mask=~R["ISR_PINT"])
    a.br("stx_frag0")
    a.label("stx_pint")
    rmw(ISR, or_mask=R["ISR_PINT"])
    a.label("stx_frag0")
    e.li(R_M2, 0)
    a.label("stx_frag")
    rg(R_V0, R["TFC"])
    e.br_if(R_M2, ">=u", Reg(R_V0), "stx_fdone")
    rg(R_M3, R["TFS"])                              # ln
    a.add(R_V0, R_M1, R_M3)
    e.li(R_V1, SONIC_TXBUF_BYTES)
    e.br_if(R_V0, "<=u", Reg(R_V1), "stx_ln")
    a.sub(R_M3, R_V1, R_M1)
    a.label("stx_ln")
    e.br_if(R_M3, "==", 0, "stx_next")
    # copy ln bytes from tsa to txbuf[tx_len..]
    pair(R_M4, R["TSA1"], R["TSA0"])
    a.mov(R_M5, R_M3)
    a.label("stx_cp")
    a.mov(R_A0, R_M4)
    e.call("son_rd8")
    a.mov(R_A1, R_V0)
    a.mov(R_A0, R_M1)
    e.call("son_txb_wb")
    a.addi(R_M4, R_M4, 1)
    a.addi(R_M1, R_M1, 1)
    a.addi(R_M5, R_M5, -1)
    e.br_if(R_M5, "!=", 0, "stx_cp")
    a.label("stx_next")
    a.addi(R_M2, R_M2, 1)
    a.andl(R_M2, R_M2, 0xFFFF)
    rg(R_V0, R["TFC"])
    e.br_if(R_M2, "==", Reg(R_V0), "stx_frag")
    a.shli(R_M3, R_M2, 1)
    a.add(R_M3, R_M3, R_M2)                         # 3 * i
    for k, n in ((4, "TSA0"), (5, "TSA1"), (6, "TFS")):
        a.mov(R_A0, R_M0)
        a.addi(R_A1, R_M3, k)
        e.call("son_get")
        sg(R[n], R_V0)
    a.br("stx_frag")
    a.label("stx_fdone")
    rg(R_V0, TCR)
    e.br_bits(R_V0, R["TCR_CRCI"], "stx_nocrc", set_=False)
    e.addi(R_M1, R_M1, -4)
    e.br_if(R_M1, "<", 0, "stx_end")
    a.label("stx_nocrc")
    rg(R_V0, RCR)
    e.andi(R_V0, R_V0, R["RCR_LB1"] | R["RCR_LB0"])
    e.br_if(R_V0, "==", 0, "stx_ptx")              # no backend: frame dropped
    rmw(TCR, or_mask=R["TCR_CRSL"])
    rg(R_V0, CR)
    e.br_bits(R_V0, R["CR_RXEN"], "stx_ptx", set_=False)
    e.sti("son_loopback", 1)
    a.mov(R_A0, R_M1)
    e.call("son_rx_packet")
    a.label("stx_ptx")
    rmw(TCR, or_mask=R["TCR_PTX"])
    rg(R_A2, TCR)
    e.andi(R_A2, R_A2, 0x0FFF)
    a.mov(R_A0, R_M0)
    e.li(R_A1, 0)
    e.call("son_put")
    rg(R_V0, CR)
    e.br_bits(R_V0, R["CR_HTX"], "stx_end")        # QEMU would loop forever here
    rg(R_V0, R["TFC"])
    a.shli(R_A1, R_V0, 1)
    a.add(R_A1, R_A1, R_V0)
    a.addi(R_A1, R_A1, 4)
    a.mov(R_A0, R_M0)
    e.call("son_get")
    sg(R["CTDA"], R_V0)
    e.br_bits(R_V0, R["DESC_EOL"], "stx_lp", set_=False)
    a.label("stx_end")
    rmw(CR, and_mask=~R["CR_TXP"])
    rmw(ISR, or_mask=R["ISR_TXDN"])
    e.call("son_update_irq")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)

    # ------------------------------------------------------------------ loopback receive
    # son_crc32(R_A0 = len) -> R_V0 = zlib.crc32(txbuf[:len])
    a.label("son_crc32")
    e.enter(R_M0, R_M1, R_M2)
    a.mov(R_M0, R_A0)
    e.li(R_M1, 0)
    e.li(R_M2, -1)
    a.label("scrc_lp")
    e.br_if(R_M1, ">=u", Reg(R_M0), "scrc_done")
    a.mov(R_A0, R_M1)
    e.call("son_txb_rb")
    a.xor(R_M2, R_M2, R_V0)
    for _ in range(8):
        a.andi(R_V1, R_M2, 1)
        a.sub(R_V1, 63, R_V1)                       # 0 or 0xFFFFFFFF
        a.andl(R_V1, R_V1, 0xEDB88320)
        a.shri(R_M2, R_M2, 1)
        a.xor(R_M2, R_M2, R_V1)
    a.addi(R_M1, R_M1, 1)
    a.br("scrc_lp")
    a.label("scrc_done")
    a.xori(R_V0, R_M2, -1)
    e.leave(R_M0, R_M1, R_M2)

    # son_filter() -> R_V0 = packet type (0 / MC / BC) or -1    (dp8393x_receive_filter)
    a.label("son_filter")
    e.enter(R_M0, R_M1, R_M2)
    e.li(R_A0, 0)
    e.call("son_txb_rb")
    a.mov(R_M0, R_V0)                               # buf[0]
    rg(R_V1, RCR)
    e.br_bits(R_V1, R["RCR_PRO"], "sfl_1", set_=False)
    e.br_bits(R_M0, 1, "sfl_1")
    e.li(R_V0, 0)
    e.leave(R_M0, R_M1, R_M2)
    a.label("sfl_1")
    rg(R_V1, RCR)
    e.br_bits(R_V1, R["RCR_AMC"], "sfl_2", set_=False)
    e.br_bits(R_M0, 1, "sfl_2", set_=False)
    e.li(R_V0, R["RCR_MC"])
    e.leave(R_M0, R_M1, R_M2)
    a.label("sfl_2")
    rg(R_V1, RCR)
    e.br_bits(R_V1, R["RCR_BRD"], "sfl_cam", set_=False)
    e.li(R_M1, 0)
    a.label("sfl_bl")
    a.mov(R_A0, R_M1)
    e.call("son_txb_rb")
    e.br_if(R_V0, "!=", 0xFF, "sfl_cam")
    a.addi(R_M1, R_M1, 1)
    e.br_if(R_M1, "<u", 6, "sfl_bl")
    e.li(R_V0, R["RCR_BC"])
    e.leave(R_M0, R_M1, R_M2)
    a.label("sfl_cam")
    e.li(R_M0, 0)                                   # cam index
    a.label("sfl_cl")
    rg(R_V0, R["CE"])
    a.srl(R_V0, R_V0, R_M0)
    e.br_bits(R_V0, 1, "sfl_cn", set_=False)
    e.li(R_M1, 0)                                   # byte index
    a.label("sfl_cb")
    a.mov(R_A0, R_M1)
    e.call("son_txb_rb")
    a.mov(R_M2, R_V0)
    # cam[i][j>>1] little-endian byte (j & 1)
    a.shli(R_V1, R_M0, 1)
    a.add(R_V1, R_V1, R_M0)
    a.shri(R_V2, R_M1, 1)
    a.add(R_V1, R_V1, R_V2)
    e.ldx(R_V0, "son_cam", R_V1)
    e.br_bits(R_M1, 1, "sfl_hi", set_=False)
    a.shri(R_V0, R_V0, 8)
    a.label("sfl_hi")
    a.andl(R_V0, R_V0, 0xFF)
    e.br_if(R_V0, "!=", Reg(R_M2), "sfl_cn")
    a.addi(R_M1, R_M1, 1)
    e.br_if(R_M1, "<u", 6, "sfl_cb")
    e.li(R_V0, 0)
    e.leave(R_M0, R_M1, R_M2)
    a.label("sfl_cn")
    a.addi(R_M0, R_M0, 1)
    e.br_if(R_M0, "<u", 16, "sfl_cl")
    e.li(R_V0, -1)
    e.leave(R_M0, R_M1, R_M2)

    # son_rx_packet(R_A0 = len): qemu_receive_packet (pad to ETH_ZLEN) + dp8393x_receive
    #   M0 = pkt_size, M1 = rx_len, M2 = padded_len, M3 = packet type / address, M4, M5 scratch
    a.label("son_rx_packet")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)
    a.mov(R_M0, R_A0)
    a.label("srx_pad")
    e.br_if(R_M0, ">=u", P.ETH_ZLEN, "srx_go")
    a.mov(R_A0, R_M0)
    e.li(R_A1, 0)
    e.call("son_txb_wb")
    a.addi(R_M0, R_M0, 1)
    a.br("srx_pad")
    a.label("srx_go")
    rmw(RCR, and_mask=~(R["RCR_PRX"] | R["RCR_LBK"] | R["RCR_FAER"] | R["RCR_CRCR"]
                        | R["RCR_LPKT"] | R["RCR_BC"] | R["RCR_MC"]))
    e.ld(R_V0, "son_last_rba_full")
    e.br_if(R_V0, "!=", 0, "srx_ret")
    a.addi(R_M1, R_M0, 4)
    a.addi(R_M2, R_M1, -1)
    rg(R_V0, DCR)
    e.br_bits(R_V0, DW, "srx_dw")
    a.ori(R_M2, R_M2, 1)
    a.br("srx_pl")
    a.label("srx_dw")
    a.ori(R_M2, R_M2, 3)
    a.label("srx_pl")
    a.addi(R_M2, R_M2, 1)
    pair(R_V0, R["RBWC1"], R["RBWC0"])
    a.shli(R_V0, R_V0, 1)
    e.br_if(R_M2, "<=u", Reg(R_V0), "srx_fits")
    rmw(ISR, or_mask=R["ISR_RBAE"])
    e.call("son_update_irq")
    rmw(RCR, or_mask=R["RCR_LPKT"])
    a.br("srx_done")
    a.label("srx_fits")
    e.call("son_filter")
    e.br_if(R_V0, "<", 0, "srx_ret")
    a.mov(R_M3, R_V0)
    rg(R_V0, R["LLFA"])
    e.br_bits(R_V0, R["DESC_EOL"], "srx_desc", set_=False)
    get(R["LLFA"], crda, 5)
    e.br_bits(R_V0, R["DESC_EOL"], "srx_ret")
    crda(R_A0)
    e.li(R_A1, 6)
    e.li(R_A2, 0)
    e.call("son_put")
    rg(R_V0, R["LLFA"])
    sg(R["CRDA"], R_V0)
    rmw(ISR, or_mask=R["ISR_PKTRX"])
    a.label("srx_desc")
    rg(R_V0, R["CRBA1"])
    sg(R["TRBA1"], R_V0)
    rg(R_V0, R["CRBA0"])
    sg(R["TRBA0"], R_V0)
    a.mov(R_A0, R_M0)
    e.call("son_crc32")
    a.push(R_M3)
    a.mov(R_M5, R_V0)                               # crc
    pair(R_M3, R["CRBA1"], R["CRBA0"])              # address
    e.li(R_M4, 0)
    a.label("srx_cp")
    e.br_if(R_M4, ">=u", Reg(R_M0), "srx_crc")
    a.mov(R_A0, R_M4)
    e.call("son_txb_rb")
    a.mov(R_A1, R_V0)
    a.mov(R_A0, R_M3)
    e.call("son_wr8")
    a.addi(R_M3, R_M3, 1)
    a.addi(R_M4, R_M4, 1)
    a.br("srx_cp")
    a.label("srx_crc")
    for k in range(4):
        a.mov(R_A0, R_M3)
        a.andl(R_A1, R_M5, 0xFF)
        e.call("son_wr8")
        a.shri(R_M5, R_M5, 8)
        a.addi(R_M3, R_M3, 1)
    a.sub(R_M4, R_M2, R_M1)                         # pad bytes (0xFF)
    a.label("srx_padff")
    e.br_if(R_M4, "==", 0, "srx_addr")
    a.mov(R_A0, R_M3)
    e.li(R_A1, 0xFF)
    e.call("son_wr8")
    a.addi(R_M3, R_M3, 1)
    a.addi(R_M4, R_M4, -1)
    a.br("srx_padff")
    a.label("srx_addr")
    a.shri(R_V0, R_M3, 16)
    sg(R["CRBA1"], R_V0)
    a.andl(R_V0, R_M3, 0xFFFF)
    sg(R["CRBA0"], R_V0)
    a.pop(R_M3)
    pair(R_V0, R["RBWC1"], R["RBWC0"])
    a.shri(R_V1, R_M2, 1)
    a.sub(R_V0, R_V0, R_V1)
    a.shri(R_V1, R_V0, 16)
    sg(R["RBWC1"], R_V1)
    a.andl(R_V1, R_V0, 0xFFFF)
    sg(R["RBWC0"], R_V1)
    rg(R_V1, R["EOBC"])
    e.br_if(R_V0, ">=u", Reg(R_V1), "srx_e1")
    rmw(RCR, or_mask=R["RCR_LPKT"])
    a.label("srx_e1")
    rg(R_V0, RCR)
    a.or_(R_V0, R_V0, R_M3)
    a.ori(R_V0, R_V0, R["RCR_PRX"])
    e.ld(R_V1, "son_loopback")
    e.br_if(R_V1, "==", 0, "srx_e2")
    a.ori(R_V0, R_V0, R["RCR_LBK"])
    e.sti("son_loopback", 0)
    a.label("srx_e2")
    sg(RCR, R_V0)
    for k, src in enumerate((RCR, None, R["TRBA0"], R["TRBA1"], R["RSC"])):
        crda(R_A0)
        e.li(R_A1, k)
        if src is None:
            a.mov(R_A2, R_M1)
        else:
            rg(R_A2, src)
        e.call("son_put")
    get(R["LLFA"], crda, 5)
    e.br_bits(R_V0, R["DESC_EOL"], "srx_rde")
    crda(R_A0)
    e.li(R_A1, 6)
    e.li(R_A2, 0)
    e.call("son_put")
    rg(R_V0, R["LLFA"])
    sg(R["CRDA"], R_V0)
    rmw(ISR, or_mask=R["ISR_PKTRX"])
    a.br("srx_irq")
    a.label("srx_rde")
    rmw(ISR, or_mask=R["ISR_RDE"])
    a.label("srx_irq")
    e.call("son_update_irq")
    rg(R_V0, R["RSC"])
    a.addi(R_V1, R_V0, 1)
    a.andl(R_V1, R_V1, 0xFF)
    a.andl(R_V0, R_V0, 0xFF00)
    a.or_(R_V0, R_V0, R_V1)
    sg(R["RSC"], R_V0)
    a.label("srx_done")
    rg(R_V0, RCR)
    e.br_bits(R_V0, R["RCR_LPKT"], "srx_ret", set_=False)
    rg(R_V0, R["RRP"])
    rg(R_V1, R["RWP"])
    e.br_if(R_V0, "!=", Reg(R_V1), "srx_rra")
    e.sti("son_last_rba_full", 1)
    a.br("srx_ret")
    a.label("srx_rra")
    e.call("son_read_rra")
    a.label("srx_ret")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4, R_M5)

    # ------------------------------------------------------------------ commands
    a.label("son_command")                          # R_A0 = command (u16)
    e.enter(R_M0)
    a.mov(R_M0, R_A0)
    rg(R_V0, CR)
    e.br_bits(R_V0, R["CR_RST"], "scm_go", set_=False)
    e.br_bits(R_M0, R["CR_RST"], "scm_go")
    rmw(CR, and_mask=~R["CR_RST"])
    e.leave(R_M0)
    a.label("scm_go")
    e.andi(R_V1, R_M0, R["CR_MASK"])
    rg(R_V0, CR)
    a.or_(R_V0, R_V0, R_V1)
    sg(CR, R_V0)
    steps = [
        ("CR_TXP", lambda: e.call("son_transmit")),
        ("CR_RXDIS", lambda: rmw(CR, and_mask=~R["CR_RXEN"])),
        ("CR_RXEN", lambda: rmw(CR, and_mask=~R["CR_RXDIS"])),
        ("CR_STP", lambda: (rmw(CR, and_mask=~R["CR_ST"]), e.call("son_update_wt"))),
        ("CR_ST", lambda: (rmw(CR, and_mask=~R["CR_STP"]), e.call("son_set_next_tick"))),
        ("CR_RST", lambda: e.call("son_soft_reset")),
        ("CR_RRRA", lambda: (e.call("son_read_rra"), rmw(CR, and_mask=~R["CR_RRRA"]))),
        ("CR_LCAM", lambda: e.call("son_load_cam")),
    ]
    for bit, fn in steps:
        sk = e.uid("scm")
        e.br_bits(R_M0, R[bit], sk, set_=False)
        fn()
        a.label(sk)
    e.leave(R_M0)

    a.label("son_soft_reset")
    rmw(CR, and_mask=~(R["CR_LCAM"] | R["CR_RRRA"] | R["CR_TXP"] | R["CR_HTX"]),
        or_mask=R["CR_RST"] | R["CR_RXDIS"])
    a.br("son_wd_delete")

    # ------------------------------------------------------------------ MMIO
    # sonic_rd(R_A0 = offset, R_A2 = size) -> R_V0
    a.label("sonic_rd")
    e.enter(R_M0, R_M1)
    a.mov(R_M1, R_A2)
    a.shri(R_M0, R_A0, 2)
    e.andi(R_M0, R_M0, 0x3F)
    e.br_if(R_M0, "==", R["WT0"], "snr_wt")
    e.br_if(R_M0, "!=", R["WT1"], "snr_cap")
    a.label("snr_wt")
    e.call("son_update_wt")
    a.br("snr_reg")
    a.label("snr_cap")
    e.br_if(R_M0, "<u", R["CAP2"], "snr_reg")
    e.br_if(R_M0, ">u", R["CAP0"], "snr_reg")
    e.li(R_V0, 0)
    rg(R_V1, CR)
    e.br_bits(R_V1, R["CR_RST"], "snr_sz", set_=False)
    rg(R_V1, R["CEP"])
    a.andi(R_V1, R_V1, 0xF)
    a.shli(R_V2, R_V1, 1)
    a.add(R_V1, R_V1, R_V2)
    e.li(R_V2, R["CAP0"])
    a.add(R_V1, R_V1, R_V2)
    a.sub(R_V1, R_V1, R_M0)                         # 3 * index + (CAP0 - reg)
    e.ldx(R_V0, "son_cam", R_V1)
    a.br("snr_sz")
    a.label("snr_reg")
    e.ldx(R_V0, "son_regs", R_M0)
    a.label("snr_sz")
    e.br_if(R_M1, "!=", 1, "snr_ret")
    a.shri(R_V0, R_V0, 8)                           # impl.min 2: byte = high half of the u16
    a.andl(R_V0, R_V0, 0xFF)
    a.label("snr_ret")
    e.leave(R_M0, R_M1)

    # sonic_wr(R_A0 = offset, R_A1 = value, R_A2 = size)
    a.label("sonic_wr")
    e.enter(R_M0, R_M1)
    a.shri(R_M0, R_A0, 2)
    e.andi(R_M0, R_M0, 0x3F)
    e.br_if(R_A2, "!=", 1, "snw_w16")
    a.shli(R_A1, R_A1, 8)
    a.label("snw_w16")
    a.andl(R_M1, R_A1, 0xFFFF)
    e.br_if(R_M0, "!=", CR, "snw_n0")
    a.mov(R_A0, R_M1)
    e.call("son_command")
    e.leave(R_M0, R_M1)
    a.label("snw_n0")
    for reg in sorted(P._SONIC_WRITE_RO):
        e.br_if(R_M0, "==", reg, "snw_ret")
    for reg, mask in ((DCR, 0xBFFF), (R["DCR2"], 0xF017)):
        sk = e.uid("snw")
        e.br_if(R_M0, "!=", reg, sk)
        rg(R_V0, CR)
        e.br_bits(R_V0, R["CR_RST"], "snw_ret", set_=False)
        e.andi(R_V0, R_M1, mask)
        sg(reg, R_V0)
        a.br("snw_ret")
        a.label(sk)
    for reg, mask in P._SONIC_WRITE_MASK.items():
        sk = e.uid("snw")
        e.br_if(R_M0, "!=", reg, sk)
        e.andi(R_V0, R_M1, mask)
        sg(reg, R_V0)
        a.br("snw_ret")
        a.label(sk)
    e.br_if(R_M0, "!=", IMR, "snw_nimr")
    e.andi(R_V0, R_M1, 0x7FFF)
    sg(IMR, R_V0)
    e.call("son_update_irq")
    a.br("snw_ret")
    a.label("snw_nimr")
    e.br_if(R_M0, "!=", ISR, "snw_nisr")
    rg(R_V0, ISR)
    a.and_(R_M1, R_M1, R_V0)
    a.andn(R_V0, R_V0, R_M1)
    sg(ISR, R_V0)
    e.br_bits(R_M1, R["ISR_RBE"], "snw_isr2", set_=False)
    e.call("son_read_rra")
    a.label("snw_isr2")
    e.call("son_update_irq")
    a.br("snw_ret")
    a.label("snw_nisr")
    for reg in sorted(P._SONIC_WRITE_PTR):
        e.br_if(R_M0, "==", reg, "snw_ptr")
    for reg in sorted(P._SONIC_WRITE_INV):
        e.br_if(R_M0, "==", reg, "snw_inv")
    e.stx("son_regs", R_M0, R_M1)
    a.br("snw_wt")
    a.label("snw_ptr")
    e.li(R_V1, 0xFFFE)
    rg(R_V0, DCR)
    e.br_bits(R_V0, DW, "snw_ptr2", set_=False)
    e.li(R_V1, 0xFFFC)
    a.label("snw_ptr2")
    a.and_(R_V0, R_M1, R_V1)
    e.stx("son_regs", R_M0, R_V0)
    a.br("snw_ret")
    a.label("snw_inv")
    e.li(R_V0, 0xFFFF)
    a.xor(R_V0, R_V0, R_M1)
    e.stx("son_regs", R_M0, R_V0)
    a.br("snw_ret")
    a.label("snw_wt")
    e.br_if(R_M0, "==", R["WT0"], "snw_tick")
    e.br_if(R_M0, "!=", R["WT1"], "snw_ret")
    a.label("snw_tick")
    e.call("son_set_next_tick")
    a.label("snw_ret")
    e.leave(R_M0, R_M1)

    # sonic_init: guest RAM bound for DMA + dp8393x_reset on zeroed state
    a.label("sonic_init")
    e.enter()
    a.movl(R_V1, QCFG_ADDR)
    a.addi(R_TMP2, R_V1, QCFG_OFF["ram_size"])
    a.ld32_phys(R_V0, R_TMP2)
    a.movl(R_V2, Q_GUEST_RAM_MAX)
    e.br_if(R_V0, "==", 0, "sin_max")
    e.br_if(R_V0, "<=u", Reg(R_V2), "sin_ok")
    a.label("sin_max")
    a.mov(R_V0, R_V2)
    a.label("sin_ok")
    a.andl(R_V0, R_V0, 0xFFFFF000)
    e.st("son_ramsz", R_V0)
    for reg, v in ((R["SR"], 0x0004),
                   (CR, R["CR_RST"] | R["CR_STP"] | R["CR_RXDIS"]),
                   (TCR, R["TCR_NCRS"] | R["TCR_PTX"]),
                   (R["EOBC"], 0x02F8),
                   (RCR, R["RCR_CRS"])):
        e.li(R_V0, v)
        sg(reg, R_V0)
    e.call("son_wd_delete")
    e.call("son_update_irq")
    e.leave()


# =============================================================================
# Devices still to be ported (temporary stubs)
# =============================================================================


def emit_stub_devices(e: E) -> None:
    a = e.a
    for dev in ("dafb", "asc", "sonic", "scc", "swim"):
        if f"{dev}_rd" not in a._labels:
            a.label(f"{dev}_rd")
            e.li(R_V0, 0)
            a.ret()
        if f"{dev}_wr" not in a._labels:
            a.label(f"{dev}_wr")
            a.ret()
        if f"{dev}_init" not in a._labels:
            a.label(f"{dev}_init")
            a.ret()
    for lab in ("dafb_vbl_fire", "asc_timer_fire", "sonic_wd_fire", "dafb_blit_check"):
        if lab not in a._labels:
            a.label(lab)
            a.ret()


# =============================================================================
# io_init / io_poll / io_next_deadline
# =============================================================================


_IO_TIMERS = ("vbl", "aud", "sonwd")
_IO_TIMER_FIRE = {"vbl": "dafb_vbl_fire", "aud": "asc_timer_fire", "sonwd": "sonic_wd_fire"}


def emit_io_core(e: E) -> None:
    a = e.a
    L = e.L

    if getattr(a, "JIT", False):
        emit_bootrec(e)
    a.label("io_init")
    e.enter()
    if getattr(a, "JIT", False):
        e.call("rec_init")
    a.movl(R_V0, L.base)
    a.movl(R_V1, L.cur)
    e.li(R_V2, 0)
    a.label("ioi_z")
    a.st32_cms(R_V0, R_V2)
    a.addi(R_V0, R_V0, 4)
    e.br_if(R_V0, "<u", Reg(R_V1), "ioi_z")
    a.movl(R_V1, QCFG_ADDR)
    a.ld32_phys(R_V2, R_V1)
    e.li(R_V0, 0)
    e.br_if(R_V2, "!=", 0x51445241, "ioi_nocfg")
    a.addi(R_TMP, R_V1, QCFG_OFF["flags"])
    a.ld32_phys(R_V0, R_TMP)
    a.label("ioi_nocfg")
    e.st("cfg_flags", R_V0)
    for n in ("vbl", "aud", "sonwd", "blit"):
        e.sti(f"t_{n}_lo", -1)
        e.sti(f"t_{n}_hi", -1)
    e.call("esp_scsi_init")
    for dev in ("sonic", "scc", "asc", "swim", "dafb"):
        e.call(f"{dev}_init")
    e.leave()

    # io_poll: run expired IO timers (each device checks its own deadline), blit pacing
    a.label("io_poll")
    e.enter()
    e.call("plat_now")
    e.st("poll_lo", R_V0)
    e.st("poll_hi", R_V1)
    # fire expired timers earliest-first (ties: vbl, aud, sonwd), re-scanning after each
    # callback because a callback may (re)arm another timer.
    a.label("iop_lp")
    e.li(R_V0, -1)
    e.li(R_V1, -1)
    e.li(R_V4, -1)                      # slot index
    for k, n in enumerate(_IO_TIMERS):
        sk = e.uid("iop")
        e.ld(R_V2, f"t_{n}_lo")
        e.ld(R_V3, f"t_{n}_hi")
        e.br64_lt(R_V0, R_V1, R_V2, R_V3, sk)
        e.br_if(R_V2, "!=", Reg(R_V0), f"{sk}_t")
        e.br_if(R_V3, "==", Reg(R_V1), sk)
        a.label(f"{sk}_t")
        a.mov(R_V0, R_V2)
        a.mov(R_V1, R_V3)
        e.li(R_V4, k)
        a.label(sk)
    e.br_if(R_V4, "<", 0, "iop_done")
    e.ld(R_V2, "poll_lo")
    e.ld(R_V3, "poll_hi")
    e.br64_lt(R_V2, R_V3, R_V0, R_V1, "iop_done")        # now < earliest deadline
    for k, n in enumerate(_IO_TIMERS):
        sk = e.uid("iop")
        e.br_if(R_V4, "!=", k, sk)
        e.call(_IO_TIMER_FIRE[n])
        a.br("iop_lp")
        a.label(sk)
    a.label("iop_done")
    e.call("dafb_blit_check")
    e.leave()

    # io_next_deadline -> R_V0 lo, R_V1 hi (min over the timer slots)
    a.label("io_next_deadline")
    e.li(R_V0, -1)
    e.li(R_V1, -1)
    for n in _IO_TIMERS:
        sk = e.uid("ind")
        e.ld(R_V2, f"t_{n}_lo")
        e.ld(R_V3, f"t_{n}_hi")
        e.br64_lt(R_V0, R_V1, R_V2, R_V3, sk)
        a.mov(R_V0, R_V2)
        a.mov(R_V1, R_V3)
        a.label(sk)
    a.ret()

    a.label("vram_written")
    if getattr(a, "JIT", False):
        emit_jit_vram_written(a)
    a.ret()


def emit_quiesce(e: E) -> None:
    """Shutdown quiesce hooks for the VAIO S4 sequence (quadra_stage2_s4)."""
    a = e.a

    # Paced 8-bit ISA read: io_in8(R_A0=port) -> R_V0=byte (test hook for the flush path).
    a.label("io_in8")
    a.mov(R_A2, R_A0)
    a.mov(0, 63)
    a.in8_r0_r40()
    a.nop()
    a.nop()
    a.andl(R_V0, 0, 0xFF)
    a.ret()

    # Bounded wait for ATA BSY clear (10 s); -> R_V0=1 ok, 0 timeout.
    a.label("ide_wait_not_bsy_bounded")
    e.enter(R_M0, R_M1, R_M2, R_M3)
    e.li(R_M2, 0x540BE400)             # 10,000,000,000 ns lo
    e.li(R_M3, 2)                      # 10 s hi
    e.call("plat_now")
    a.mov(R_M0, R_V0)
    a.mov(R_M1, R_V1)
    a.label("iwnbb_lp")
    e.li(R_A0, 0x3F6)
    e.call("io_in8")
    e.br_bits(R_V0, 0x80, "iwnbb_ok", set_=False)
    e.call("plat_now")
    e.sub64(R_V2, R_V3, R_V0, R_V1, R_M0, R_M1)
    e.br64_lt(R_V2, R_V3, R_M2, R_M3, "iwnbb_lp")
    e.li(R_V0, 0)
    a.br("iwnbb_done")
    a.label("iwnbb_ok")
    e.li(R_V0, 1)
    a.label("iwnbb_done")
    e.leave(R_M0, R_M1, R_M2, R_M3)

    # ide_flush_cache_checked(R_A0 = drive select 0xE0/0xF0) -> R_V0 = 1 ok / 0 failed or timeout.
    # ATA FLUSH CACHE (0xE7) with bounded BSY waits and status ERR/DF verification.
    a.label("ide_flush_cache_checked")
    e.enter(R_M0, R_M1, R_M2, R_M3, R_M4)
    a.mov(R_M4, R_A0)
    e.call("ide_wait_not_bsy_bounded")
    e.br_if(R_V0, "==", 0, "ifcc_fail")
    e.li(R_A0, 0x1F6)
    a.mov(R_A1, R_M4)
    e.call("port_out8_sync")
    for _ in range(4):
        e.li(R_A0, 0x3F6)
        e.call("io_in8")
    e.li(R_A0, 0x1F7)
    e.li(R_A1, 0xE7)
    e.call("port_out8_sync")
    e.call("ide_wait_not_bsy_bounded")
    e.br_if(R_V0, "==", 0, "ifcc_fail")
    e.li(R_A0, 0x1F7)
    e.call("io_in8")
    e.br_bits(R_V0, 0x21, "ifcc_fail")  # ERR or DF after FLUSH CACHE
    e.li(R_V0, 1)
    a.br("ifcc_done")
    a.label("ifcc_fail")
    e.li(R_V0, 0)
    a.label("ifcc_done")
    e.leave(R_M0, R_M1, R_M2, R_M3, R_M4)

    # disk_flush_checked() -> R_V0 = 1 ok / 0 failed.  Diskless (QDISK_NONE) has nothing to
    # flush; a configured disk that cannot be selected or whose flush fails returns 0.
    a.label("disk_flush_checked")
    e.enter()
    e.ld(R_V0, "dev_mode")
    dfc_none = e.uid("dfc_n")
    dfc_bad = e.uid("dfc_b")
    e.br_if(R_V0, "==", QDISK_NONE, dfc_none)
    e.li(R_A0, 0)
    e.call("disk_select")
    e.br_if(R_A0, "==", -1, dfc_bad)
    a.mov(R_A0, R_M4)
    e.call("ide_flush_cache_checked")
    a.br("dfc_done")
    a.label(dfc_none)
    e.li(R_V0, 1)
    a.br("dfc_done")
    a.label(dfc_bad)
    e.li(R_V0, 0)
    a.label("dfc_done")
    e.leave()

    # io_quiesce() -> R_V0 = 1 ok / 0 failed.  Cancel pending ESP work and drop its IRQ/DRQ,
    # lower emulated ASC/SONIC glue IRQs, then flush the backing ATA write cache.
    a.label("io_quiesce")
    e.enter()
    e.call("scsi_req_cancel")
    e.call("esp_soft_reset")
    e.li(R_A0, GLUE_IN_ASC)
    e.li(R_A1, 0)
    e.call("glue_set_irq")
    e.li(R_A0, GLUE_IN_SONIC)
    e.li(R_A1, 0)
    e.call("glue_set_irq")
    e.call("disk_flush_checked")
    e.leave()


def emit_quadra_io(a) -> None:
    """Emit every IO-owned label of the Quadra platform contract (see module docstring)."""
    e = E(a)
    emit_arith(e)
    emit_esp(e)
    emit_scsi(e)
    for name in ("emit_dafb", "emit_asc", "emit_sonic", "emit_scc", "emit_swim"):
        fn = globals().get(name)
        if fn is not None:
            fn(e)
    emit_stub_devices(e)
    emit_quiesce(e)
    emit_io_core(e)


if __name__ == "__main__":
    from m68k040_stage2 import M68k040Asm  # noqa: F401  (assembler class check)

    asm = None
    try:
        from m68k040_stage2 import M68k040Asm as _A

        asm = _A()
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"cannot create assembler: {exc}")
    for lab in ("plat_now", "glue_set_irq", "via2_set_in", "ide_rw_sector", "ide_flush_cache",
                "extent_translate_lba", "com1_putc", "com1_hex32", "port_out16_sync"):
        asm.label(lab)
        asm.ret()
    emit_quadra_io(asm)
    raw, syms = asm.finalize(0x00400000)
    print(f"quadra_stage2_io: {len(raw):,} bytes, {len(syms)} symbols, state {LAYOUT.cur - LAYOUT.base:#x} bytes")
