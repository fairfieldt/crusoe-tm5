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

from quadra_stage2_common import QCFG_F_QEMU_EXIT

M68K_AS = shutil.which("m68k-elf-as")
M68K_GCC = shutil.which("m68k-elf-gcc")
M68K_LD = shutil.which("m68k-elf-ld")
M68K_OBJCOPY = shutil.which("m68k-elf-objcopy")
HAVE_TOOLS = all((M68K_AS, M68K_GCC, M68K_LD, M68K_OBJCOPY))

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


def run_python(ram_init: bytes, entry: int, *, max_insns: int, disk: bytearray | None) -> dict[str, object]:
    import quadra
    from quadra_stage2_harness import NS_PER_INSN, make_test_rom

    rom = make_test_rom(entry, STACK)
    bus = quadra.QuadraBus(rom, ram_mb=32, ns_per_insn=NS_PER_INSN, rtc_time=RTC,
                           disk=bytearray(disk) if disk is not None else None)
    bus.ram[8:len(ram_init)] = ram_init[8:]
    state = quadra._make_state(bus)
    r = quadra.run(state, bus, max_insns, batch=1)
    return {"d": list(state.d), "a": list(state.a), "pc": state.pc, "sr": state.sr,
            "ret": state.retired, "reason": r.reason, "mem": bytes(bus.ram[LOG:LOG + LOG_LEN]),
            "bus": bus}


def run_native(ram_init: bytes, entry: int, *, max_insns: int, disk: bytearray | None,
               screendump_png: Path | None = None, timeout_s: float = 300.0) -> dict[str, object]:
    from quadra_stage2_harness import make_test_rom, run_quadra_native

    rom = make_test_rom(entry, STACK)
    with tempfile.TemporaryDirectory(prefix="qio-hda-") as td:
        hda = None
        if disk is not None:
            hda = Path(td) / "disk.hda"
            hda.write_bytes(bytes(disk))
        res = run_quadra_native(ram_init=ram_init, rom=rom, max_insns=max_insns, poll_every=1,
                                dump=(LOG, LOG_LEN), rtc_unix=RTC, qflags=QCFG_F_QEMU_EXIT, hda=hda,
                                screendump_png=screendump_png, timeout_s=timeout_s)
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


def differential(csrc: str, *, max_insns: int, disk: bytearray | None = None,
                 screendump_png: Path | None = None) -> tuple[dict, dict, list[str]]:
    code, entry = compile_prog(csrc)
    ram = make_ram(code)
    py = run_python(ram, entry, max_insns=max_insns, disk=disk)
    nat = run_native(ram, entry, max_insns=max_insns, disk=disk, screendump_png=screendump_png)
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


@unittest.skipUnless(HAVE_TOOLS and QEMU_TM5.exists(), "m68k-elf toolchain / qemu-system-tm5 missing")
class QuadraIODifferential(unittest.TestCase):
    maxDiff = None

    def check(self, nat, py, diffs) -> None:
        if diffs:
            self.fail("\n".join(diffs[:40]))

    def test_build_and_audit(self) -> None:
        from quadra_stage2_harness import quadra_binary
        from test_vaio_real_silicon_audit import audit_tm5_blob

        raw, syms = quadra_binary(with_io=True)
        self.assertEqual(syms["__io_stubs"], 0)
        audit_tm5_blob("quadra-stage2-io", raw)

    def test_esp_scsi_disk(self) -> None:
        disk = make_disk(4096)
        nat, py, diffs = differential(PROG_SCSI, max_insns=400_000, disk=disk)
        self.assertEqual(py["d"][7], 0x600D, py["reason"])
        self.check(nat, py, diffs)


if __name__ == "__main__":
    unittest.main()
