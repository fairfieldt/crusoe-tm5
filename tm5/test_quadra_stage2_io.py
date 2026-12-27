#!/usr/bin/env python3
"""Differential tests for the native Quadra 800 IO half (`quadra_stage2_io.py`).

Each test compiles a small freestanding 68040 C program that drives one device the way Mac OS
does (ESP + pseudo-DMA SCSI transactions, DAFB mode/CLUT programming, ASC FIFO, ...), logging
every register value it reads into a RAM window.  The program runs on the full native platform
(SYS + IO, `quadra_stage2_harness.run_quadra_native` on `qemu-system-tm5 -M vaio-c1msx`) and on
the Python Quadra model (`quadra.QuadraBus`, batch=1 lockstep); the logs, registers and retired
instruction counts must match exactly.

    PYTHONPATH=tm5 python3 -m unittest tm5/test_quadra_stage2_io.py -v
"""

from __future__ import annotations

import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import quadra_panel as q_panel
from quadra_stage2_common import QCFG_F_QEMU_EXIT, QCFG_F_TSC_CLOCK, QCFG_MAGIC, QCFG_OFF

M68K_AS = shutil.which("m68k-elf-as")
M68K_GCC = shutil.which("m68k-elf-gcc")
M68K_LD = shutil.which("m68k-elf-ld")
M68K_OBJCOPY = shutil.which("m68k-elf-objcopy")
HAVE_TOOLS = all((M68K_AS, M68K_GCC, M68K_LD, M68K_OBJCOPY))
try:
    import PIL  # noqa: F401

    HAVE_PIL = True
except ImportError:  # pragma: no cover
    HAVE_PIL = False

try:
    from test_m68k_stage2_cms import DEFAULT_QEMU as QEMU_TM5
except Exception:  # pragma: no cover
    QEMU_TM5 = Path("/nonexistent")

ORG = 0x1000
STACK = 0xF000
LOG = 0x20000
LOG_LEN = 0x1000
RTC = 0x5C000000

# ----------------------------------------------------------------------------- program build

CRT0 = f"""
    .text
    .globl _start
_start:
    move.w #0x2700,%sr
    lea {STACK:#x},%sp
    jsr main
    move.l %d0,%d7
1:  bra.s 1b
"""

COMMON_H = r"""
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned long u32;
#define ESPB 0x50010000UL
#define REG(n) (*(volatile u8 *)(ESPB + ((n) << 4)))
#define PD8  (*(volatile u8 *)(ESPB + 0x100))
#define PD16 (*(volatile u16 *)(ESPB + 0x100))
#define PD32 (*(volatile u32 *)(ESPB + 0x100))
#define VIA2(n) (*(volatile u8 *)(0x50002000UL + ((n) << 9)))
static volatile u8 *lp = (volatile u8 *)0x20000;
static void L(u32 v) { *lp++ = (u8)v; }
static void L32(u32 v) { L(v >> 24); L(v >> 16); L(v >> 8); L(v); }
static void via2(void) { L(VIA2(13)); VIA2(13) = 0x7F; }
"""


def compile_prog(csrc: str) -> tuple[bytes, int]:
    with tempfile.TemporaryDirectory(prefix="qio-cc-") as td:
        p = Path(td)
        (p / "crt0.s").write_text(CRT0)
        (p / "prog.c").write_text(COMMON_H + csrc)
        subprocess.run([M68K_AS, "-m68040", "-o", str(p / "crt0.o"), str(p / "crt0.s")], check=True)
        subprocess.run([M68K_GCC, "-m68040", "-O2", "-ffreestanding", "-fno-builtin", "-nostdlib", "-c",
                        "-o", str(p / "prog.o"), str(p / "prog.c")], check=True)
        libgcc = subprocess.run([M68K_GCC, "-m68040", "-print-libgcc-file-name"], check=True,
                                capture_output=True, text=True).stdout.strip()
        subprocess.run([M68K_LD, "-Ttext", hex(ORG), "-e", "_start", "-o", str(p / "t.elf"),
                        str(p / "crt0.o"), str(p / "prog.o"), libgcc], check=True)
        subprocess.run([M68K_OBJCOPY, "-O", "binary", str(p / "t.elf"), str(p / "t.bin")], check=True)
        nm = subprocess.run([M68K_GCC.replace("gcc", "nm"), str(p / "t.elf")], check=True,  # type: ignore[union-attr]
                            capture_output=True, text=True).stdout
        entry = int(re.search(r"^([0-9a-f]+) T _start$", nm, re.M).group(1), 16)  # type: ignore[union-attr]
        return (p / "t.bin").read_bytes(), entry


def make_ram(code: bytes) -> bytes:
    img = bytearray(0x40000)
    img[ORG:ORG + len(code)] = code
    return bytes(img)


def make_disk(blocks: int, *, seed: int = 1, mbr: bool = True) -> bytearray:
    rnd = random.Random(seed)
    disk = bytearray(rnd.getrandbits(8) for _ in range(blocks * 512))
    if mbr:
        disk[0x1BE:0x1FE] = bytes(64)
        # one partition: end head 15 (16 heads), end sector 32 -> CHS 16/32
        disk[0x1BE + 5] = 15
        disk[0x1BE + 6] = 32
        struct.pack_into("<I", disk, 0x1BE + 12, blocks - 1)
        disk[510], disk[511] = 0x55, 0xAA
    return disk


# ----------------------------------------------------------------------------- runners


def run_python(ram_init: bytes, entry: int, *, max_insns: int, disk: bytearray | None,
               screen: tuple[int, int] = (640, 480)) -> dict[str, object]:
    import quadra
    from quadra_stage2_harness import NS_PER_INSN, make_test_rom

    rom = make_test_rom(entry, STACK)
    bus = quadra.QuadraBus(rom, ram_mb=32, ns_per_insn=NS_PER_INSN, rtc_time=RTC,
                           disk=bytearray(disk) if disk is not None else None,
                           width=screen[0], height=screen[1])
    bus.ram[8:len(ram_init)] = ram_init[8:]
    state = quadra._make_state(bus)
    r = quadra.run(state, bus, max_insns, batch=1)
    return {"d": list(state.d), "a": list(state.a), "pc": state.pc, "sr": state.sr,
            "ret": state.retired, "reason": r.reason, "mem": bytes(bus.ram[LOG:LOG + LOG_LEN]),
            "bus": bus}


def run_native(ram_init: bytes, entry: int, *, max_insns: int, disk: bytearray | None,
               poll_every: int = 1000, screendump_at: int = 0, screendump_ppm: Path | None = None,
               timeout_s: float = 600.0, screen: tuple[int, int] = (640, 480),
               vbe: tuple[int, int] | None = None, realtime_hz: int = 0,
               panel8: bool = False, extents: tuple[int, ...] = ()) -> dict[str, object]:
    """Full native platform (SYS + IO) on qemu-system-tm5.  With `screendump_at`, a QMP screendump
    of the host framebuffer (`vbe`, default 800x600x32 VBE) is taken when the SYS trace prints its checkpoint at
    `screendump_at` retired instructions (the program must keep the screen static afterwards).
    `realtime_hz`: platform clock from the TSC, taken to run at this rate, and a framebuffer.
    `extents`: the disk is a file on the master drive as on the VAIO, in pieces of these many sectors (the rest: one
    more), every other piece moved to the end."""
    from m68k_stage2_bus import VAIO_EXTENT_TABLE_PA
    from m68k_stage2_cms import build_m68k_stage2_binary
    from quadra_stage2_common import QDISK_EXTENTS, QDISK_IDE_SLAVE, QDISK_NONE
    from quadra_stage2_harness import (VBE_H, VBE_W, build_quadra_boot_config, build_quadra_disk,
                                       make_test_rom, quadra_binary)
    from test_m68k040_stage2 import parse_040_report
    from test_m68k_stage2_cms import _qmp_screendump, ensure_vaio_mbr_snapshot, run_m68k_on_tm5

    rom = make_test_rom(entry, STACK)
    code, _ = quadra_binary(with_io=True, panel8=panel8)
    fb = (vbe or (VBE_W, VBE_H)) if screendump_ppm is not None or realtime_hz else None
    with tempfile.TemporaryDirectory(prefix="qio-hda-") as td:
        hda = None
        table, pieces = b"", []
        if extents:
            assert disk is not None
            sizes = [*extents, len(disk) // 512 - sum(extents)]
            at, far, src = 16384, 16384 + len(disk) // 512, 0
            for i, n in enumerate(sizes):      # a moved piece leaves a gap of its size: its neighbours do not touch
                pieces.append((far if i & 1 else at, n, src))
                at, far, src = at + n, far + (n if i & 1 else 0), src + n
            words = [0x4D414345, len(disk) // 512, len(pieces), 0]
            for lba, n, _ in pieces:
                words += [lba, n]
            for w in words[:3] + words[4:]:
                words[3] ^= w
            table = struct.pack(f"<{len(words)}I", *words)
        elif disk is not None:
            hda = Path(td) / "disk.hda"
            hda.write_bytes(bytes(disk))
        cfg = build_quadra_boot_config(max_insns=max_insns, poll_every=poll_every, qflags=QCFG_F_QEMU_EXIT | int(os.environ.get("QIO_QFLAGS", "0"), 0),
                                       disk_mode=QDISK_EXTENTS if extents else QDISK_IDE_SLAVE if hda else QDISK_NONE,
                                       disk_blocks=len(disk) // 512 if disk is not None else 0, fb=fb,
                                       rtc_unix=RTC, trace_every=screendump_at, dump=(LOG, LOG_LEN),
                                       mac_screen=screen)
        if realtime_hz:
            q = bytearray(cfg)
            at = q.index(struct.pack("<I", QCFG_MAGIC))
            for field, v in (("flags", QCFG_F_TSC_CLOCK), ("tsc_hz", 0)):
                off = at + QCFG_OFF[field]
                v |= struct.unpack_from("<I", q, off)[0] if v else realtime_hz
                struct.pack_into("<I", q, off, v)
            cfg = bytes(q)
        img = build_quadra_disk(stage2_code=code, config_bytes=cfg, ram_init=ram_init, rom_bytes=rom, vbe=fb,
                                extra=((VAIO_EXTENT_TABLE_PA, table),) if extents else ())
        if extents:
            assert len(img) <= 16384 * 512
            whole = bytearray(img) + bytes((16384 + 2 * (len(disk) // 512)) * 512 - len(img))
            for lba, n, src in pieces:
                whole[lba * 512:(lba + n) * 512] = disk[src * 512:(src + n) * 512]
            img = bytes(whole)
        snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
        kw: dict[str, object] = {}
        if screendump_ppm is not None:
            kw = dict(qmp_on_marker=b"Q:CK", qmp_on_marker_count=1,
                      qmp_callback=lambda sock: _qmp_screendump(sock, screendump_ppm))
        res = run_m68k_on_tm5(disk_bytes=img, load_mbr=snap, slave_disk_path=hda, stop_marker=b"M68K:END",
                              timeout_s=timeout_s, **kw)
    res["report"] = parse_040_report(str(res["serial"]))
    return res


def diff_runs(nat: dict[str, object], py: dict[str, object]) -> list[str]:
    rep = nat.get("report")
    if rep is None:
        return ["native: no report\n" + str(nat.get("serial"))[-3000:]]
    diffs = []
    for k in ("pc", "sr", "ret"):
        if rep[k] != py[k]:
            diffs.append(f"{k}: native={rep[k]:08x} python={py[k]:08x}")
    for nm in ("d", "a"):
        for i in range(8):
            if rep[nm][i] != py[nm][i] & 0xFFFFFFFF:
                diffs.append(f"{nm.upper()}{i}: native={rep[nm][i]:08x} python={py[nm][i]:08x}")
    nm_, pm = rep["mem"], py["mem"]
    for off in range(0, max(len(nm_), len(pm)), 16):
        x, y = nm_[off:off + 16], pm[off:off + 16]
        if x != y:
            diffs.append(f"log[{off:#05x}]: native={x.hex()} python={y.hex()}")
    return diffs


def differential(csrc: str, *, max_insns: int, disk: bytearray | None = None, poll_every: int = 1000,
                 screendump_at: int = 0, screendump_ppm: Path | None = None,
                 screen: tuple[int, int] = (640, 480),
                 vbe: tuple[int, int] | None = None,
                 panel8: bool = False, extents: tuple[int, ...] = ()) -> tuple[dict, dict, list[str]]:
    code, entry = compile_prog(csrc)
    ram = make_ram(code)
    py = run_python(ram, entry, max_insns=max_insns, disk=disk, screen=screen)
    nat = run_native(ram, entry, max_insns=max_insns, disk=disk, poll_every=poll_every,
                     screendump_at=screendump_at, screendump_ppm=screendump_ppm, screen=screen, vbe=vbe,
                     panel8=panel8, extents=extents)
    return nat, py, diff_runs(nat, py)


# ----------------------------------------------------------------------------- programs

SCSI_LIB = r"""
#define BUF ((volatile u8 *)0x30000)
static u32 wait_int(void) {
    u32 n;
    for (n = 0; n < 3000; n++)
        if (REG(4) & 0x80) break;
    L(n > 255 ? 255 : n);
    L(REG(4)); L(REG(6)); L(REG(7));
    { u32 in = REG(5); L(in); L(REG(4)); via2(); return in; }
}
static void sel(u32 tgt, const u8 *cdb, u32 n, u32 cmd) {
    u32 i;
    REG(3) = 0x01;
    REG(4) = tgt;
    if (cmd != 0x41 && cmd != 0xC1) REG(2) = 0x80;
    for (i = 0; i < n; i++) REG(2) = cdb[i];
    REG(3) = cmd;
    wait_int();
}
static void set_tc(u32 len) { REG(0) = len; REG(1) = len >> 8; REG(14) = len >> 16; }
static u32 dma_in(u32 len, u32 w) {
    u32 i, sum = 0;
    set_tc(len);
    REG(3) = 0x90;
    for (i = 0; i < len; i += w) {
        u32 v;
        if (w == 1) v = PD8; else if (w == 2) v = PD16; else v = PD32;
        sum = (sum << 1 | sum >> 31) ^ v;
        if (i < 64) { if (w == 1) BUF[i] = v; else if (w == 2) { BUF[i] = v >> 8; BUF[i + 1] = v; }
                      else { BUF[i] = v >> 24; BUF[i + 1] = v >> 16; BUF[i + 2] = v >> 8; BUF[i + 3] = v; } }
        if ((i & 1023) == 0) { L(REG(4)); L(REG(7)); }
    }
    L32(sum);
    wait_int();
    return sum;
}
static void dma_out(u32 len, u32 w, u32 seed) {
    u32 i;
    set_tc(len);
    REG(3) = 0x90;
    for (i = 0; i < len; i += w) {
        u32 v = (i * 2654435761UL) ^ seed;
        if (w == 1) PD8 = v; else if (w == 2) PD16 = v; else PD32 = v;
        if ((i & 1023) == 0) { L(REG(4)); L(REG(7)); }
    }
    wait_int();
}
static void fifo_in(u32 len) {          /* non-DMA TI, one byte per TI */
    u32 i;
    for (i = 0; i < len; i++) {
        REG(3) = 0x10;
        if (wait_int() & 0x20) break;
        L(REG(2));
        if ((REG(4) & 7) != 1) break;
    }
}
static void status(void) {
    REG(3) = 0x11; wait_int();
    L(REG(7)); L(REG(2)); L(REG(2));
    REG(3) = 0x12; wait_int();
}
static void dump_buf(u32 n) { u32 i; for (i = 0; i < n; i++) L(BUF[i]); }
"""

PROG_PDMA = SCSI_LIB + r"""
static u8 cdb[10];
static void rw(u32 op, u32 lba, u32 n) {
    cdb[0] = op; cdb[3] = lba >> 16; cdb[4] = lba >> 8; cdb[5] = lba; cdb[7] = n >> 8; cdb[8] = n;
    sel(0, cdb, 10, 0x42);
}
static void regs(void) { L(REG(0)); L(REG(1)); L(REG(14)); L(REG(4)); L(REG(6)); L(REG(7)); via2(); }
static u32 sum;
static void in4(u32 n) { while (n--) sum = (sum << 1 | sum >> 31) ^ PD32; }
static void out4(u32 n) { while (n--) { sum = sum * 1664525 + 1013904223; PD32 = sum; } }
int main(void) {
    static const u8 tur[6] = {0x00, 0, 0, 0, 0, 0};
    u32 i, j;
    for (i = 0; i < 10; i++) cdb[i] = 0;
    sel(0, tur, 6, 0x42); status();
    /* write and read back, whole transfers */
    rw(0x2a, 100, 3); dma_out(3 * 512, 4, 0x5678); status();
    rw(0x28, 100, 3); dma_in(3 * 512, 4); dump_buf(32); status();
    L(0xC0);
    /* widths mixed at every alignment, registers in between */
    rw(0x28, 99, 5);
    set_tc(5 * 512); REG(3) = 0x90;
    for (i = 0, j = 0; i + 12 <= 5 * 512; j++) {
        u32 k = j & 7;
        in4(1); i += 4;
        if (k == 2 || k == 5) { sum += PD16; i += 2; }
        if (k == 3 || k == 6) { sum += PD8; i++; }
        if ((j & 15) == 9) { L(sum); regs(); }
    }
    for (; i < 5 * 512; i++) sum = (sum << 3 | sum >> 29) ^ PD8;
    wait_int(); L32(sum); status();
    L(0xC1);
    rw(0x2a, 200, 4);
    set_tc(4 * 512); REG(3) = 0x90;
    for (i = 0, j = 0; i + 8 <= 4 * 512; j++) {
        u32 k = j % 37;
        out4(1); i += 4;
        if (k == 11 || k == 30) { PD16 = sum >> 3; i += 2; }
        if ((j & 15) == 9) regs();
    }
    for (; i < 4 * 512; i += 2) PD16 = i * 77;
    wait_int(); status();
    rw(0x28, 200, 4); dma_in(4 * 512, 4); dump_buf(16); status();
    L(0xC2);
    /* one command in several transfers, counters that are no multiple of 256 or of 4 */
    rw(0x28, 300, 2);
    set_tc(300); REG(3) = 0x90; in4(75); wait_int(); regs();
    set_tc(2); REG(3) = 0x90; L(PD16); wait_int();
    set_tc(722); REG(3) = 0x90; in4(180); L(PD16); wait_int(); L32(sum); status();
    rw(0x2a, 310, 2);
    set_tc(300); REG(3) = 0x90; out4(75); wait_int(); regs();
    set_tc(724); REG(3) = 0x90; out4(181); wait_int(); status();
    rw(0x28, 310, 2); dma_in(1024, 4); status();
    /* longs from every offset, as a driver that aligns its own buffer reads them */
    for (j = 1; j < 4; j++) {
        rw(0x28, 320, 20);
        set_tc(j); REG(3) = 0x90;              /* (the FIFO starts again at its first slot after this) */
        for (i = 0; i < j; i++) sum += PD8;
        wait_int();
        set_tc(20 * 512 - 104 - j); REG(3) = 0x90; /* (the counter's low byte is not 0 between sectors) */
        in4(20 * 128 - 26 - 1);
        for (; i < 4; i++) sum = (sum << 3 | sum >> 29) ^ PD8;
        wait_int();
        set_tc(104); REG(3) = 0x90; in4(26); wait_int(); L32(sum); status();
    }
    /* a sector written that a read command had brought along */
    rw(0x28, 340, 8);
    set_tc(8 * 512); REG(3) = 0x90; in4(40);
    REG(3) = 0x02; regs();
    sel(0, tur, 6, 0x42); status();
    rw(0x2a, 343, 1); dma_out(512, 4, 0x9ABC); status();
    rw(0x28, 341, 6); dma_in(6 * 512, 4); status();
    rw(0x28, 338, 7); dma_in(7 * 512, 2); status();
    L(0xC3);
    /* the FIFO read through its register in the middle, then a bus reset */
    rw(0x28, 101, 1);
    set_tc(512); REG(3) = 0x90; in4(9); regs();
    for (i = 0; i < 5; i++) L(REG(2));
    regs(); in4(3); L32(sum); regs();
    REG(3) = 0x02; regs();
    L(0xC4);
    /* longer than one chunk of the disk emulation (128 KiB) */
    sel(0, tur, 6, 0x42); status();
    rw(0x28, 400, 260);
    set_tc(260 * 512UL); REG(3) = 0x90; in4(260 * 128); wait_int(); L32(sum); status();
    return 0x9D3A;
}
"""

PROG_SCSI = SCSI_LIB + r"""
int main(void) {
    static const u8 tur[6] = {0x00, 0, 0, 0, 0, 0};
    static const u8 rs[6] = {0x03, 0, 0, 0, 18, 0};
    static const u8 inq[6] = {0x12, 0, 0, 0, 36, 0};
    static const u8 inq_vpd[6] = {0x12, 1, 0x83, 0, 64, 0};
    static const u8 inq_lun1[6] = {0x12, 0x20, 0, 0, 36, 0};
    static const u8 rc10[10] = {0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static const u8 ms_all[6] = {0x1a, 0, 0x3f, 0, 0xff, 0};
    static const u8 ms10_chg[10] = {0x5a, 0x08, 0x44, 0, 0, 0, 0, 0, 0xff, 0};
    static const u8 bad[6] = {0xC7, 0, 0, 0, 0, 0};
    static const u8 rd10[10] = {0x28, 0, 0, 0, 0, 2, 0, 0, 3, 0};
    static const u8 rd6[6] = {0x08, 0, 0, 7, 1, 0};
    static const u8 wr10[10] = {0x2a, 0, 0, 0, 0, 9, 0, 0, 2, 0};
    static const u8 rd10b[10] = {0x2a - 2, 0, 0, 0, 0, 9, 0, 0, 2, 0};
    static const u8 oor[10] = {0x28, 0, 0, 0, 0x7f, 0xff, 0, 0, 1, 0};
    static const u8 sync[10] = {0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    static const u8 msel[6] = {0x15, 0x10, 0, 0, 24, 0};
    u32 i;
    L(0xA5); L(REG(14)); L(REG(8)); L(REG(4)); via2();
    /* missing target -> selection timeout (disconnect) */
    sel(3, tur, 6, 0x42);
    L(0xB0);
    /* TUR: unit attention (power-on reset), then REQUEST SENSE through the FIFO */
    sel(0, tur, 6, 0x42); status();
    L(0xB1);
    sel(0, rs, 6, 0x42); fifo_in(18); status();
    L(0xB2);
    sel(0, tur, 6, 0x42); status();
    L(0xB3);
    sel(0, inq, 6, 0x42); dma_in(36, 2); dump_buf(36); status();
    L(0xB4);
    sel(0, inq_vpd, 6, 0x42); dma_in(64, 1); dump_buf(64); status();
    sel(0, inq_lun1, 6, 0x42); dma_in(36, 2); dump_buf(8); status();
    L(0xB5);
    sel(0, rc10, 10, 0x42); dma_in(8, 2); dump_buf(8); status();
    sel(0, ms_all, 6, 0x42); dma_in(0xff, 1); dump_buf(64); status();
    sel(0, ms10_chg, 10, 0x42); dma_in(0xff, 1); dump_buf(64); status();
    L(0xB6);
    sel(0, bad, 6, 0x42); status();
    sel(0, rs, 6, 0x42); dma_in(18, 2); dump_buf(18); status();
    L(0xB7);
    sel(0, rd10, 10, 0x42); dma_in(3 * 512, 2); dump_buf(32); status();
    sel(0, rd6, 6, 0x42); dma_in(512, 4); dump_buf(16); status();
    sel(0, rd10, 10, 0xC2); dma_in(3 * 512, 2); status();
    L(0xB8);
    sel(0, wr10, 10, 0x42); dma_out(2 * 512, 2, 0x1234); status();
    sel(0, rd10b, 10, 0x42); dma_in(2 * 512, 2); dump_buf(16); status();
    sel(0, oor, 10, 0x42); status();
    sel(0, rs, 6, 0x42); dma_in(18, 2); dump_buf(18); status();
    sel(0, sync, 10, 0x42); status();
    L(0xB9);
    /* MODE SELECT: caching page with WCE off, then read it back */
    sel(0, msel, 6, 0x42);
    set_tc(24); REG(3) = 0x90;
    { static const u8 pl[24] = {0, 0, 0, 0, 0x08, 0x12, 0};
      for (i = 0; i < 24; i += 2) PD16 = (pl[i] << 8) | pl[i + 1]; }
    wait_int(); status();
    sel(0, ms_all, 6, 0x42); dma_in(0xff, 1); dump_buf(64); status();
    L(0xBA);
    /* SELATNS + message out, bus reset, invalid command group */
    REG(3) = 0x01; REG(4) = 0; REG(2) = 0x80; REG(3) = 0x43; wait_int();
    REG(2) = 0; REG(2) = 0; L(REG(7)); REG(3) = 0x03; wait_int();
    REG(3) = 0x44; L(REG(4)); REG(3) = 0x24; wait_int();
    REG(3) = 0x02; L(REG(4)); L(REG(14)); via2();
    L(0xBB);
    return 0x600D;
}
"""

DAFB_LIB = r"""
#define DAFB(o) (*(volatile u32 *)(0xF9800000UL + (o)))
#define DAFB8(o) (*(volatile u8 *)(0xF9800000UL + (o)))
#define DAFB16(o) (*(volatile u16 *)(0xF9800000UL + (o)))
#define VRAM ((volatile u8 *)0xF9000000UL)
"""

PROG_DAFB_REGS = DAFB_LIB + r"""
int main(void) {
    u32 i, n;
    L(0xD0);
    L32(DAFB(0x0)); L32(DAFB(0x4)); L32(DAFB(0x8)); L32(DAFB(0xC)); L32(DAFB(0x1C)); L32(DAFB(0x108));
    for (i = 0; i < 8; i++) { DAFB(0x1C) = i; L(DAFB(0x1C)); L(DAFB8(0x1F)); }
    DAFB(0x10) = 0x12345678; L32(DAFB(0x10)); L(DAFB8(0x13)); L32(DAFB16(0x12));
    DAFB8(0x21) = 0xAB; L32(DAFB(0x20)); L32(DAFB(0x200)); L32(DAFB(0x300));
    /* CLUT: read entries 0..3, program entries 5..6, read back across the wrap */
    DAFB(0x200) = 0; for (i = 0; i < 12; i++) L(DAFB(0x210));
    DAFB(0x200) = 5; for (i = 0; i < 6; i++) DAFB8(0x213) = 0x10 + i * 0x21;
    DAFB(0x200) = 4; for (i = 0; i < 12; i++) L(DAFB8(0x211));
    DAFB(0x200) = 255; for (i = 0; i < 6; i++) L(DAFB(0x210));
    /* mode switches: 1bpp, bogus, back to 8bpp */
    DAFB(0x8) = 0x100; DAFB(0xC) = 0x71E; L32(DAFB(0xC));
    DAFB(0xC) = 0x7AA; DAFB(0xC) = 0; DAFB(0xC) = 0x702; L32(DAFB(0x8));
    /* VBL: enable, wait for the status bit, count iterations, clear */
    L(0xD1); via2();
    DAFB(0x104) = 4;
    for (n = 0; n < 1000000; n++) if (DAFB(0x108) & 4) break;
    L32(n); via2();
    DAFB(0x10C) = 4; L32(DAFB(0x108)); via2();
    for (n = 0; n < 1000000; n++) if (DAFB(0x108) & 4) break;
    L32(n);
    for (n = 0; n < 200000; n++) if (!(DAFB(0x108) & 4)) break;
    L32(n);
    DAFB(0x104) = 0; DAFB(0x10C) = 0; L32(DAFB(0x108)); via2();
    for (n = 0; n < 150000; n++) if (DAFB(0x108) & 4) break;
    L32(n); L(0xD2);
    return 0xDAFB;
}
"""

PROG_DAFB_BLIT = DAFB_LIB + r"""
int main(void) {
    u32 i, x, y, n;
    DAFB(0x200) = 0;
    for (i = 0; i < 256; i++) { DAFB(0x210) = i; DAFB(0x210) = (i * 7) & 0xFF; DAFB(0x210) = 255 - i; }
    for (y = 0; y < 480; y++)
        for (x = 0; x < 640; x += 4)
            *(volatile u32 *)(VRAM + 0x1000 + y * 0x400 + x) =
                ((x + y) & 0xFF) << 24 | ((x ^ y) & 0xFF) << 16 | (y & 0xFF) << 8 | (x & 0xFF);
    for (n = 0; n < 300000; n++) __asm__ volatile("");      /* let a blit draw this */
    for (y = 100; y < 200; y++)                              /* then change single pixels */
        for (x = y & 3; x < 640; x += 1 + (x & 7))
            VRAM[0x1000 + y * 0x400 + x] ^= 0x5A;
    L(0xE0);
    for (n = 0; n < 2000000; n++) __asm__ volatile("");
    return 0xB117;
}
"""

# Colours that change under a picture: a blit after a palette write redraws only the pixels of the colours that differ
# (and those that changed themselves).
PROG_DAFB_COLOURS = DAFB_LIB + r"""
static void colour(u32 i, u32 rg, u32 b) {
    DAFB(0x200) = i; DAFB(0x210) = rg; DAFB(0x210) = rg ^ 0x3C; DAFB(0x210) = b;
}
static void blit(void) { u32 n; for (n = 0; n < 250000; n++) __asm__ volatile(""); }
int main(void) {
    u32 i, x, y;
    for (i = 0; i < 256; i++) colour(i, (i * 5) & 0xFF, 255 - i);
    for (y = 0; y < 480; y++)
        for (x = 0; x < 640; x += 4)
            *(volatile u32 *)(VRAM + 0x1000 + y * 0x400 + x) =
                ((x + y) & 0xFF) << 24 | ((x ^ y) & 0xFF) << 16 | (y & 0xFF) << 8 | ((x >> 2) & 0xFF);
    blit();
    for (i = 3; i < 256; i += 7) colour(i, 200 - (i >> 1), i);
    for (y = 50; y < 90; y++)                /* in the same blit: pixels to and from those colours */
        for (x = y & 7; x < 640; x += 5) VRAM[0x1000 + y * 0x400 + x] = (x & 1) ? 3 + 7 * (x & 31) : x;
    blit();
    for (i = 3; i < 256; i += 14) colour(i, (i * 5) & 0xFF, 255 - i);      /* some go back */
    colour(9, 9 * 5, 255 - 9);               /* written, not changed */
    blit();
    for (y = 300; y < 310; y++) for (x = 0; x < 640; x++) VRAM[0x1000 + y * 0x400 + x] = x;
    colour(17, 1, 2);
    L(0xE2);
    for (i = 0; i < 6; i++) blit();
    return 0xC010;
}
"""

# 8 bpp dirty tracking with translated stores: one VRAM page (held read-write by the hardware TLB) gets a
# store every 2000 instructions, a different word for each value, over several blits.  Each blit must see
# the page written again (jit_vd_protect drops the write entry and flushes the TLB).  Rare stores and a
# long poll period, so that the interpreter (which runs the instructions before each platform poll) seldom
# does one of them and notes the page anyway.
PROG_DAFB_ONE_PAGE = DAFB_LIB + r"""
int main(void) {
    u32 i, j, k, n;
    volatile u32 *row = (volatile u32 *)(VRAM + 0x1000 + 41 * 0x400);
    DAFB(0x200) = 0;
    for (i = 0; i < 256; i++) { DAFB(0x210) = i; DAFB(0x210) = 255 - i; DAFB(0x210) = (i * 3) & 0xFF; }
    for (i = 0; i < 480 * 0x400; i += 4) *(volatile u32 *)(VRAM + 0x1000 + i) = 0;
    for (j = 0; j < 196; j++) {
        volatile u32 *w = row + (j & 0x7F);
        __asm__("" : "+a"(w));                /* (a plain move.l d1,(a0)) */
        for (n = 0; n < 10; n++) {
            for (k = 0; k < 1000; k++) __asm__ volatile("");
            *w = 0x10203040 + j;
        }
    }
    L(0xE1);
    for (n = 0; n < 800000; n++) __asm__ volatile("");
    return 0x1BA6;
}
"""

# Palette loads the way the Mac OS video driver does them (interrupts off, per entry 3 CLUT writes and
# a VIA1 read, which asks for a platform poll if a VIA timer expired meanwhile) on the real-time clock, with
# a screen redraw that takes longer than the blit period.  Counts the VBL status bits seen between entries: a redraw
# spans at least two VBLs, so this bounds the number of redraws.  Gives up after 60.
PROG_CLUT_PACING = DAFB_LIB + r"""
#define VIA1(n) (*(volatile u8 *)(0x50000000UL + ((n) << 9)))
int main(void) {
    u32 i, pass, vbls = 0, entries = 0;
    DAFB(0x104) = 4;                     /* VBL status on */
    VIA1(11) = 0x40; VIA1(14) = 0xC0; VIA1(4) = 0xFF; VIA1(5) = 0x1F;   /* T1 every 10 ms */
    for (pass = 0; pass < 8 && vbls < 60; pass++) {
        DAFB(0x200) = 0;
        for (i = 0; i < 256 && vbls < 60; i++) {
            DAFB(0x210) = i; DAFB(0x210) = i ^ pass; DAFB(0x210) = 255 - i;
            VIA1(0);
            entries++;
            if (DAFB(0x108) & 4) { DAFB(0x10C) = 0; vbls++; }
        }
    }
    L32(entries); L32(vbls);
    return 0xC107;
}
"""

# Native panel (quadra_panel.py): the DAFB comes up in the panel type at 1280x600x8; the program
# switches it with the row words / ctrl values the patched ROM's driver writes (1 bpp, then 8 bpp),
# checks the sense lines read like VGA and fills all 600 rows of the 1280-byte pitch.
PROG_DAFB_PANEL = DAFB_LIB + r"""
int main(void) {
    u32 i, x, y, n;
    for (i = 0; i < 8; i++) { DAFB(0x1C) = i; L(DAFB(0x1C)); }
    DAFB16(0xA) = 0x140; DAFB16(0xE) = 0x71E; L32(DAFB(0x8)); L32(DAFB(0xC));
    DAFB(0x200) = 0;
    for (i = 0; i < 256; i++) { DAFB(0x210) = 255 - i; DAFB(0x210) = (i * 5) & 0xFF; DAFB(0x210) = i; }
    for (y = 0; y < 600; y++)
        for (x = 0; x < 1280; x += 4)
            *(volatile u32 *)(VRAM + 0x1000 + y * 1280 + x) =
                ((x + y) & 0xFF) << 24 | ((x ^ y) & 0xFF) << 16 | ((x >> 3) & 0xFF) << 8 | (y & 0xFF);
    DAFB16(0xE) = 0x702; L32(DAFB(0xC));
    L(0xE0);
    for (n = 0; n < 2000000; n++) __asm__ volatile("");
    return 0x1280;
}
"""

ASC_LIB = r"""
#define ASC8(o) (*(volatile u8 *)(0x50014000UL + (o)))
#define ASC16(o) (*(volatile u16 *)(0x50014000UL + (o)))
#define ASC32(o) (*(volatile u32 *)(0x50014000UL + (o)))
static u32 nlog;
/* poll FIFOIRQ (read-to-clear) + VIA2 IFR for `iters`, logging every change */
static void watch(u32 iters) {
    u32 n, s, v, last = 0x100;
    for (n = 0; n < iters; n++) {
        s = ASC8(0x804);
        v = VIA2(13) & 0x10;
        if (s != last || v) {
            if (nlog < 400) { L32(n); L(s); L(v); nlog++; }
            last = s;
            if (v) VIA2(13) = 0x10;
        }
    }
    L(0xEE); L32(nlog);
}
"""

PROG_ASC = ASC_LIB + r"""
int main(void) {
    u32 i;
    L(0xA0); L(ASC8(0x800)); L(ASC8(0x801)); L32(ASC32(0x800)); L32(ASC32(0x804)); L32(ASC16(0x802));
    /* mode 0: FIFO RAM directly addressable; EASC extregs */
    for (i = 0; i < 16; i++) ASC8(0x10 + i) = i * 17;
    ASC32(0x400) = 0xCAFEBABE; ASC16(0x7FE) = 0x1234;
    L32(ASC32(0x10)); L32(ASC32(0x14)); L32(ASC32(0x400)); L(ASC8(0x403)); L32(ASC32(0x7FC));
    ASC8(0xF09) = 1; ASC32(0xF20) = 0x11223344;
    L32(ASC32(0xF08)); L32(ASC32(0xF20)); L(ASC8(0xF3F)); L32(ASC32(0x830));
    via2();
    /* mode 1: 0x1FF bytes, then the 0x200th -> half IRQ (INTCTRL bit 0) */
    ASC8(0x801) = 0x81; L(ASC8(0x801)); L(ASC8(0x804)); via2();
    for (i = 0; i < 0x1FF; i++) ASC8(0) = i;
    L(ASC8(0x804)); via2();
    ASC8(0) = 0x55; via2(); L(ASC8(0x804)); via2();
    for (i = 0x200; i < 0x3FF; i++) ASC8(0) = i;
    via2(); L(ASC8(0x804)); via2();
    for (i = 0; i < 64; i++) ASC32(0x400) = i * 0x01010101UL;
    L(ASC8(0x804)); via2();
    L(0xA1); watch(250000);
    /* refill after the silent period (exercises the underflow workaround path) */
    for (i = 0; i < 0x300; i++) ASC8(0x400) = i;
    L(0xA2); watch(150000);
    /* FIFOMODE reset bit */
    for (i = 0; i < 0x40; i++) ASC8(0) = i;
    ASC8(0x803) = 0x80; L(ASC8(0x803)); L(ASC8(0x804)); via2();
    /* mode 2: wavetable phase accumulators */
    ASC8(0x801) = 2;
    ASC32(0x814) = 0x10000; ASC32(0x81C) = 0x23456; ASC32(0x824) = 0x7FFFFFFF; ASC32(0x82C) = 3;
    L(0xA3); watch(60000);
    L32(ASC32(0x810)); L32(ASC32(0x818)); L32(ASC32(0x820)); L32(ASC32(0x828));
    /* mode 0 (voice goes inactive), then back to mode 1 with empty FIFOs */
    ASC8(0x801) = 0; L32(ASC32(0x810));
    L(0xA4); watch(40000);
    ASC8(0x801) = 1;
    L(0xA5); watch(100000);
    L(0xA6);
    return 0xA5C;
}
"""

IRQ_LIB = r"""
/* autovector handler: count + remember the vector, return with the IPL mask raised */
volatile u32 irqcnt, irqvec;
__asm__(".globl irqh\n"
        "irqh: move.l %d0,-(%sp)\n"
        "      move.w 10(%sp),%d0\n"
        "      and.l #0xfff,%d0\n"
        "      move.l %d0,irqvec\n"
        "      addq.l #1,irqcnt\n"
        "      or.w #0x0700,4(%sp)\n"
        "      move.l (%sp)+,%d0\n"
        "      rte\n");
extern void irqh(void);
static void irq_setup(void) { u32 v; for (v = 25; v < 32; v++) ((void (**)(void))0)[v] = irqh; }
/* open the IPL window briefly and log what was taken */
static void chk(void) {
    irqcnt = 0; irqvec = 0;
    __asm__ volatile("move.w #0x2000,%%sr\n nop\n nop\n nop\n nop\n move.w #0x2700,%%sr" ::: "memory");
    L(irqcnt); L(irqvec >> 2);
}
"""

SCC_LIB = r"""
#define SCC(o) (*(volatile u8 *)(0x5000C000UL + (o)))
#define BCTL 0
#define ACTL 2
#define BDAT 4
#define ADAT 6
static void wr(u32 ch, u32 r, u32 v) { if (r) SCC(ch) = r; SCC(ch) = v; }
static u32 rd(u32 ch, u32 r) { if (r) SCC(ch) = r; return SCC(ch); }
static void dumpregs(void) { u32 r; for (r = 0; r < 16; r++) { L(rd(BCTL, r)); L(rd(ACTL, r)); } }
"""

PROG_SCC_SWIM = IRQ_LIB + SCC_LIB + r"""
#define SWIM(r) (*(volatile u8 *)(0x5001E000UL + ((r) << 9)))
int main(void) {
    u32 i;
    irq_setup();
    L(0xC0); dumpregs(); chk();
    wr(ACTL, 9, 0xC0);                     /* hard reset */
    L(0xC1); dumpregs(); chk();
    /* channel B: async 8N1, local loopback, RX int on all + TX int */
    wr(BCTL, 4, 0x44); wr(BCTL, 3, 0xC1); wr(BCTL, 5, 0x68); wr(BCTL, 14, 0x10);
    wr(BCTL, 12, 0x0A); wr(BCTL, 13, 0x00); wr(BCTL, 15, 0x80); wr(BCTL, 2, 0x50);
    L(rd(BCTL, 12)); L(rd(BCTL, 13)); L(rd(BCTL, 1)); chk();
    wr(BCTL, 1, 0x12); L(rd(BCTL, 0)); L(rd(ACTL, 3)); chk();
    SCC(BDAT) = 0x5A;
    L(rd(BCTL, 0)); L(rd(ACTL, 3)); L(rd(BCTL, 2)); L(rd(ACTL, 2)); chk();
    L(SCC(BDAT)); L(rd(BCTL, 0)); L(rd(ACTL, 3)); L(rd(BCTL, 2)); chk();
    SCC(BCTL) = 0x28;                      /* reset TX int pending */
    L(rd(ACTL, 3)); L(rd(BCTL, 2)); chk();
    SCC(BCTL) = 0x38;                      /* reset highest IUS */
    L(rd(ACTL, 3)); chk();
    /* channel A without loopback: TX goes nowhere, TX int only */
    wr(ACTL, 5, 0x68); wr(ACTL, 1, 0x02); wr(ACTL, 3, 0xD1);
    SCC(ADAT) = 0x41; L(rd(ACTL, 0)); L(rd(ACTL, 3)); L(rd(BCTL, 2)); chk();
    SCC(ACTL) = 0x28; L(rd(ACTL, 3)); chk();
    /* both channels pending, then IUS juggling */
    SCC(BDAT) = 0x11; SCC(ADAT) = 0x22; L(rd(ACTL, 3)); L(rd(BCTL, 2)); L(rd(ACTL, 2)); chk();
    SCC(BCTL) = 0x38; SCC(ACTL) = 0x38; L(rd(ACTL, 3)); L(rd(BCTL, 2)); chk();
    L(SCC(BDAT)); L(rd(ACTL, 3)); chk();
    /* alias window + pointer high bit */
    L(*(volatile u8 *)0x5000C020UL); SCC(BCTL) = 0x08; L(SCC(BCTL));
    wr(BCTL, 9, 0x40); L(0xC2); dumpregs(); chk();
    wr(BCTL, 9, 0x80); L(0xC3); dumpregs(); chk();
    /* ---- SWIM: IWM latches, IWM->ISM switch, ISM regs, back to IWM ---- */
    L(0x5E);
    for (i = 0; i < 16; i++) L(SWIM(i));
    for (i = 0; i < 16; i++) L(SWIM(i));
    (void)SWIM(8); (void)SWIM(13);         /* motor off, Q6 on; writes at 15 set Q7 */
    SWIM(15) = 0x40; SWIM(15) = 0x40; SWIM(15) = 0x00; SWIM(15) = 0x40; SWIM(15) = 0x40;
    for (i = 0; i < 16; i++) L(SWIM(i));
    SWIM(4) = 0x77; L(SWIM(12)); L(SWIM(15));
    SWIM(4) = 0x33; L(SWIM(12)); L(SWIM(15));
    for (i = 0; i < 20; i++) SWIM(3) = 0x30 + i;
    for (i = 0; i < 20; i++) L(SWIM(11));
    SWIM(7) = 0x05; L(SWIM(14)); SWIM(6) = 0x04; L(SWIM(14));
    SWIM(6) = 0x41; L(SWIM(14));
    for (i = 0; i < 16; i++) L(SWIM(i));
    L(*(volatile u16 *)0x5001E000UL); L32(*(volatile u32 *)0x5001E000UL);
    L(0x5F);
    return 0x5CC;
}
"""

PROG_SONIC = IRQ_LIB + r"""
#define SN(n) (*(volatile u16 *)(0x5000A000UL + ((n) << 2) + 2))
#define SN8(n) (*(volatile u8 *)(0x5000A000UL + ((n) << 2) + 3))
#define SN32(n) (*(volatile u32 *)(0x5000A000UL + ((n) << 2)))
#define W16(a) (*(volatile u16 *)(a))
static void L16(u32 v) { L(v >> 8); L(v); }
static void dump(void) { u32 r; for (r = 0; r < 0x40; r++) L16(SN(r)); }
static void dumpmem(u32 a, u32 n) { u32 i; for (i = 0; i < n; i++) L(*(volatile u8 *)(a + i)); }
static void tx(u32 cfg, u32 hdrlen, u32 paylen) {
    W16(0x31000) = 0; W16(0x31002) = cfg; W16(0x31004) = hdrlen + paylen; W16(0x31006) = 2;
    W16(0x31008) = 0x2000; W16(0x3100A) = 3; W16(0x3100C) = hdrlen;
    W16(0x3100E) = 0x2100; W16(0x31010) = 3; W16(0x31012) = paylen;
    W16(0x31014) = 0x1001;                 /* link | EOL */
    SN(6) = 3; SN(7) = 0x1000;             /* UTDA / CTDA */
    SN(0) = 0x0002;                        /* TXP */
    L16(SN(5)); L16(SN(2)); L16(SN(3)); L16(SN(7)); L16(SN(0x20)); L16(W16(0x31000));
    L16(SN(0xE)); L16(SN(0xF)); L16(SN(0x10)); L16(SN(0x11)); L16(SN(0x12)); L16(SN(0x1F)); L16(SN(0x2B));
    chk(); SN(5) = 0x7FFF; L16(SN(5)); chk();
}
int main(void) {
    u32 i, n;
    irq_setup();
    L(0x50); dump(); L(SN8(0)); L32(SN32(0x28)); chk();
    SN(1) = 0x0000; SN(0x3F) = 0xFFFF; SN(2) = 0xFFFF; SN(3) = 0xFFFF; SN(0x2C) = 0x1234;
    SN8(0x13) = 0x12; SN(0x28) = 0x5555;
    L16(SN(1)); L16(SN(0x3F)); L16(SN(2)); L16(SN(3)); L16(SN(0x2C)); L16(SN(0x13)); L16(SN(0x28));
    SN(0x13) = 0x02F8; SN(2) = 0x0000;
    SN(0) = 0;                             /* leave reset */
    L16(SN(0)); SN(1) = 0x0020; L16(SN(1));
    /* CAM load: 2 entries, then CE */
    W16(0x30000) = 0; W16(0x30002) = 0x0008; W16(0x30004) = 0x1207; W16(0x30006) = 0x5634;
    W16(0x30008) = 5; W16(0x3000A) = 0xAAAA; W16(0x3000C) = 0xBBBB; W16(0x3000E) = 0xCCCC;
    W16(0x30010) = 0x0001;
    SN(0x14) = 3; SN(0x26) = 0; SN(0x27) = 2; SN(4) = 0x1000;
    SN(0) = 0x0200;
    L16(SN(0)); L16(SN(5)); L16(SN(0x25)); L16(SN(0x26)); L16(SN(0x27)); chk();
    SN(5) = 0x1000; chk();
    SN(0) = 0x0080; SN(0x21) = 5; L16(SN(0x22)); L16(SN(0x23)); L16(SN(0x24));
    SN(0x21) = 0; L16(SN(0x24)); SN(0) = 0; L16(SN(0x24));
    /* watchdog: 1000 ticks at 5 MHz */
    SN(4) = 0x0080; SN(0x29) = 1000; SN(0x2A) = 0;
    SN(0) = 0x0020;
    L16(SN(0)); L16(SN(0x29));
    for (n = 0; n < 100000; n++) if (SN(5) & 0x80) break;
    L32(n); L16(SN(0x29)); L16(SN(0x2A)); chk();
    SN(5) = 0x0080; L16(SN(5));
    for (n = 0; n < 20000; n++) if (SN(5) & 0x80) break;
    L32(n); chk(); SN(5) = 0x80;
    SN(0) = 0x0010; L16(SN(0)); L16(SN(0x29)); L16(SN(0x2A));
    /* receive resource area + RRRA */
    for (i = 0; i < 4; i++) {
        W16(0x34000 + i * 8) = 0x5000 + i * 0x800; W16(0x34002 + i * 8) = 3;
        W16(0x34004 + i * 8) = 0x400; W16(0x34006 + i * 8) = 0;
    }
    SN(0x15) = 0x4000; SN(0x16) = 0x4020; SN(0x17) = 0x4000; SN(0x18) = 0x4018;
    SN(4) = 0x7FFF; SN(0) = 0x0100;
    L16(SN(0)); L16(SN(0xF)); L16(SN(0x10)); L16(SN(0x11)); L16(SN(0x12)); L16(SN(0x17)); L16(SN(5));
    /* receive descriptors */
    for (i = 0; i < 3; i++) {
        u32 d = 0x33000 + i * 14;
        W16(d) = 0; W16(d + 2) = 0; W16(d + 4) = 0; W16(d + 6) = 0; W16(d + 8) = 0;
        W16(d + 10) = (i == 2) ? 1 : (0x3000 + (i + 1) * 14); W16(d + 12) = 0xFFFF;
    }
    SN(0xD) = 3; SN(0xE) = 0x3000;
    /* frame: dst = CAM entry 0, src, type, payload */
    W16(0x32000) = 0x0800; W16(0x32002) = 0x0712; W16(0x32004) = 0x3456;
    W16(0x32006) = 0x0211; W16(0x32008) = 0x2233; W16(0x3200A) = 0x4455; W16(0x3200C) = 0x0800;
    for (i = 0; i < 200; i++) *(volatile u8 *)(0x32100 + i) = i * 7 + 3;
    SN(2) = 0x0200;                        /* MAC loopback, no promiscuous */
    SN(0) = 0x0008;                        /* RXEN */
    L(0x51); tx(0x0000, 14, 30);
    L(0x52); dumpmem(0x33000, 28); dumpmem(0x35000, 72);
    L(0x53); tx(0x2000, 14, 100);          /* CRCI: 4 bytes less */
    dumpmem(0x3300E, 14); dumpmem(0x35048, 16);
    /* non-matching destination: filtered */
    *(volatile u8 *)0x32005 = 0x57;
    L(0x54); tx(0x8000, 14, 30);
    /* broadcast accepted with BRD */
    for (i = 0; i < 6; i++) *(volatile u8 *)(0x32000 + i) = 0xFF;
    SN(2) = 0x2200;
    L(0x55); tx(0x0000, 14, 50);
    L(0x56); dumpmem(0x33000, 42);
    /* no loopback: frame dropped, TXDN only */
    SN(2) = 0x0000;
    L(0x57); tx(0x0000, 14, 30);
    SN(0) = 0x0080; L16(SN(0)); SN(0) = 0x0000; L16(SN(0));
    L(0x58); dump();
    return 0x50C;
}
"""


@unittest.skipUnless(HAVE_TOOLS and QEMU_TM5.exists(), "m68k-elf toolchain / qemu-system-tm5 missing")
class QuadraIODifferential(unittest.TestCase):
    maxDiff = None

    def check(self, nat, py, diffs) -> None:
        if diffs:
            self.fail("\n".join(diffs[:40]))

    def test_build_and_audit(self) -> None:
        from m68k040_jit import TEMPLATES
        from m68k040_stage2 import M040_CODE_BASE
        from quadra_stage2_harness import quadra_binary
        from test_vaio_real_silicon_audit import audit_tm5_blob
        from tm5_subword_audit import audit_code, audit_widths

        raw, syms = quadra_binary(with_io=True)
        self.assertEqual(syms["__io_stubs"], 0)
        audit_tm5_blob("quadra-stage2-io", raw)
        stored = [(t.addr, t.addr + len(t.code)) for t in TEMPLATES.values()]
        self.assertEqual(audit_code(raw, M040_CODE_BASE, skip=stored)[1], [])
        self.assertEqual(audit_widths(raw, M040_CODE_BASE, data=stored), [])

    def test_disk_that_never_answers(self) -> None:
        """The core gives up on the drive (crash report on the VAIO) instead of waiting for ever."""
        import quadra_stage2_harness as harness
        from quadra_stage2_common import QDISK_IDE_SLAVE
        from unittest import mock

        real = harness.build_quadra_boot_config

        def no_slave(**kw):
            return real(**{**kw, "disk_mode": QDISK_IDE_SLAVE, "disk_blocks": 64})

        code, entry = compile_prog(SCSI_LIB + r"""
int main(void) {
    static const u8 tur[6] = {0x00, 0, 0, 0, 0, 0};
    static const u8 rd6[6] = {0x08, 0, 0, 7, 1, 0};
    sel(0, tur, 6, 0x42);
    sel(0, rd6, 6, 0x42);
    dma_in(512, 2);
    return 0x1BA6;
}
""")
        with mock.patch.object(harness, "build_quadra_boot_config", no_slave):
            nat = run_native(make_ram(code), entry, max_insns=2_000_000, disk=None, timeout_s=120.0)
        self.assertIn("Q:DISK HUNG", nat["serial"] if isinstance(nat["serial"], str) else nat["serial"].decode("latin-1"))

    def test_esp_scsi_disk(self) -> None:
        disk = make_disk(4096)
        nat, py, diffs = differential(PROG_SCSI, max_insns=400_000, disk=disk)
        self.assertEqual(py["d"][7], 0x600D, py["reason"])
        self.check(nat, py, diffs)

    def test_pseudo_dma_words(self) -> None:
        """Four-byte pseudo-DMA (the core has a fast path for it in the middle of a transfer) mixed with everything
        that must leave that path or see its effects."""
        disk = make_disk(4096)
        nat, py, diffs = differential(PROG_PDMA, max_insns=1_500_000, disk=disk)
        self.assertEqual(py["d"][7], 0x9D3A, py["reason"])
        self.assertFalse(any(py["mem"][-64:]), "log too long")
        self.check(nat, py, diffs)

    def test_disk_in_pieces(self) -> None:
        """The same on a disk image that is a fragmented file (VAIO): a read command must stop where a piece ends."""
        disk = make_disk(4096)
        pieces = (99, 1, 1, 1, 98, 5, 119, 2, 5, 3, 1, 5, 2, 60, 7)
        nat, py, diffs = differential(PROG_PDMA, max_insns=1_500_000, disk=disk, extents=pieces)
        self.assertEqual(py["d"][7], 0x9D3A, py["reason"])
        self.check(nat, py, diffs)

    def test_dafb_regs_vbl(self) -> None:
        nat, py, diffs = differential(PROG_DAFB_REGS, max_insns=5_000_000)
        self.assertEqual(py["d"][7], 0xDAFB, py["reason"])
        self.check(nat, py, diffs)

    def test_asc_fifo_timing(self) -> None:
        nat, py, diffs = differential(PROG_ASC, max_insns=9_000_000)
        self.assertEqual(py["d"][7], 0xA5C, py["reason"])
        self.check(nat, py, diffs)

    def test_scc_swim(self) -> None:
        nat, py, diffs = differential(PROG_SCC_SWIM, max_insns=300_000)
        self.assertEqual(py["d"][7], 0x5CC, py["reason"])
        self.check(nat, py, diffs)

    def test_sonic(self) -> None:
        nat, py, diffs = differential(PROG_SONIC, max_insns=1_000_000)
        self.assertEqual(py["d"][7], 0x50C, py["reason"])
        self.check(nat, py, diffs)

    @unittest.skipUnless(HAVE_PIL, "PIL missing")
    def test_dafb_blit_8bpp(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="qio-png-") as td:
            ppm = Path(td) / "screen.ppm"
            nat, py, diffs = differential(PROG_DAFB_BLIT, max_insns=12_000_000, screendump_at=8_000_000,
                                          screendump_ppm=ppm)
            self.assertEqual(py["d"][7], 0xB117, py["reason"])
            self.check(nat, py, diffs)
            self.assertTrue(ppm.exists(), "no screendump")
            img = Image.open(ppm).convert("RGB")
        w, h, rgb = py["bus"].macfb.render_rgb()
        self.assertEqual(img.size, (800, 600))
        x0, y0 = (800 - w) // 2, (600 - h) // 2
        got = img.crop((x0, y0, x0 + w, y0 + h)).tobytes()
        if got != rgb:
            bad = next(i for i in range(0, len(rgb), 3) if got[i:i + 3] != rgb[i:i + 3]) // 3
            self.fail(f"pixel ({bad % w},{bad // w}): native={got[3 * bad:3 * bad + 3].hex()} "
                      f"python={rgb[3 * bad:3 * bad + 3].hex()}")
        border = img.crop((0, 0, 800, y0)).tobytes()
        self.assertEqual(border, bytes(len(border)))

    @unittest.skipUnless(HAVE_PIL, "PIL missing")
    def test_dafb_colours_change(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="qio-png-") as td:
            ppm = Path(td) / "screen.ppm"
            nat, py, diffs = differential(PROG_DAFB_COLOURS, max_insns=9_000_000, screendump_at=6_000_000,
                                          screendump_ppm=ppm)
            self.assertEqual(py["d"][7], 0xC010, py["reason"])
            self.check(nat, py, diffs)
            self.assertTrue(ppm.exists(), "no screendump")
            img = Image.open(ppm).convert("RGB")
        w, h, rgb = py["bus"].macfb.render_rgb()
        x0, y0 = (800 - w) // 2, (600 - h) // 2
        got = img.crop((x0, y0, x0 + w, y0 + h)).tobytes()
        if got != rgb:
            bad = next(i for i in range(0, len(rgb), 3) if got[i:i + 3] != rgb[i:i + 3]) // 3
            self.fail(f"pixel ({bad % w},{bad // w}): native={got[3 * bad:3 * bad + 3].hex()} "
                      f"python={rgb[3 * bad:3 * bad + 3].hex()}")

    @unittest.skipUnless(HAVE_PIL, "PIL missing")
    def test_dafb_one_page_between_blits(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="qio-png-") as td:
            ppm = Path(td) / "screen.ppm"
            nat, py, diffs = differential(PROG_DAFB_ONE_PAGE, max_insns=6_500_000, screendump_at=5_600_000,
                                          screendump_ppm=ppm, poll_every=50_000)
            self.assertEqual(py["d"][7], 0x1BA6, py["reason"])
            self.check(nat, py, diffs)
            self.assertTrue(ppm.exists(), "no screendump")
            img = Image.open(ppm).convert("RGB")
        w, h, rgb = py["bus"].macfb.render_rgb()
        x0, y0 = (800 - w) // 2, (600 - h) // 2
        got = img.crop((x0, y0, x0 + w, y0 + h)).tobytes()
        if got != rgb:
            bad = next(i for i in range(0, len(rgb), 3) if got[i:i + 3] != rgb[i:i + 3]) // 3
            self.fail(f"pixel ({bad % w},{bad // w}): native={got[3 * bad:3 * bad + 3].hex()} "
                      f"python={rgb[3 * bad:3 * bad + 3].hex()}")

    @unittest.skipUnless(HAVE_PIL, "PIL missing")
    def test_dafb_panel_full_bleed(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="qio-png-") as td:
            ppm = Path(td) / "screen.ppm"
            nat, py, diffs = differential(PROG_DAFB_PANEL, max_insns=14_000_000, screendump_at=10_000_000,
                                          screendump_ppm=ppm, screen=(1280, 600), vbe=(1280, 600))
            self.assertEqual(py["d"][7], 0x1280, py["reason"])
            self.check(nat, py, diffs)
            self.assertTrue(ppm.exists(), "no screendump")
            img = Image.open(ppm).convert("RGB")
        fb = py["bus"].macfb
        self.assertEqual((fb.type, fb.width, fb.height, fb.depth), (q_panel.MACFB_DISPLAY_PANEL, 1280, 600, 8))
        w, h, rgb = fb.render_rgb()
        self.assertEqual(img.size, (w, h))           # full-bleed: no border at all
        got = img.tobytes()
        if got != rgb:
            bad = next(i for i in range(0, len(rgb), 3) if got[i:i + 3] != rgb[i:i + 3]) // 3
            self.fail(f"pixel ({bad % w},{bad // w}): native={got[3 * bad:3 * bad + 3].hex()} "
                      f"python={rgb[3 * bad:3 * bad + 3].hex()}")

    def test_clut_load_with_slow_redraw(self) -> None:
        """A full redraw that outlasts the blit period must not starve a guest loading the palette."""
        code, entry = compile_prog(PROG_CLUT_PACING)
        nat = run_native(make_ram(code), entry, max_insns=3_000_000, disk=None, realtime_hz=860_050_000,
                         screen=(1280, 600), vbe=(1280, 600))
        rep = nat["report"]
        self.assertIsNotNone(rep, str(nat["serial"])[-3000:])
        self.assertEqual(rep["d"][7], 0xC107)
        entries, vbls = struct.unpack(">II", rep["mem"][:8])
        print(f"[clut pacing: {entries} entries, {vbls} VBLs]", end=" ", flush=True)
        self.assertGreater(vbls, 2)              # at least one redraw outlasted the period
        self.assertEqual(entries, 8 * 256)       # (about 180 when every entry costs a redraw)


if __name__ == "__main__":
    unittest.main()
