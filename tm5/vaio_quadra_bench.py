#!/usr/bin/env python3
"""Bare-metal 68040 benchmark (tools/vaio_bench_m68k040.c) on the native Quadra 800 platform.

  --out bench.elf   Multiboot ELF for the VAIO, built and launched like vaio_quadra_boot.py's
  --emulate         run it on qemu-system-tm5 and print the results; the platform clock then counts
                    QTSC cycles per molecule ($QTSC, emulators that have it), so the rates are a model.
                    QTSC=1 came within 11 % of the VAIO in all seven tests (2026-12-20)
$M68K040_JIT=1 selects the JIT, as everywhere else.  $M68K040_HWTLB=1 (with the JIT) adds the hardware TLB
self-test pages (m68k040_hwtlb.py) before the FPU page: results and traps, in the native and then the translated
delivery mode; the emulator needs its HW TLB model ($QHWTLB=1) for them.
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import tempfile
from pathlib import Path

import vaio_fpu_cases
from m68k040_hwtlb import HWTLB as _HWTLB, TESTS as _HWT_TESTS
from m68k040_stage2 import jit_enabled

HWTLB = _HWTLB and jit_enabled()          # the self-test exists only in JIT builds

TOOLS = Path(__file__).resolve().parent.parent / "tools"
ORG = 0x1000
STACK = 0x00080000
HWT_N, HWT_W = 15, 32                     # HWTLB builds: tests and result words a test, in two modes
assert HWT_N == len(_HWT_TESTS)
LOG_BASE_LEN = 16 + 2 * 7 * 16 + 12
# (HWTLB builds: the log with the self-test results does not fit below ORG; it lies under the stack)
LOG, LOG_LEN = (0x00070000, LOG_BASE_LEN + 2 * HWT_N * HWT_W * 4 + 2 * HWT_N * 4) if HWTLB else (0x800, LOG_BASE_LEN)
LOG_MAGIC = 0x42454E43
POLL_EVERY = 25_000              # instructions between platform polls: build_mac_config's default, used on the VAIO
TESTS = ("SHA-256 MiB/s", "Sieve runs/s", "Dhrystone-class DMIPS", "CoreMark-mix iter/s", "Quicksort Mkeys/s",
         "Mem XOR MiB/s", "FP Mandelbrot MFLOPS")
CHECKSUMS = (0x2575E4CD, 0x0000561C, 0xD5AEC27B, 0x0C7CE436, 0x7FB12DD5, 0x43DD7E4D, 0xD6084E76)
QUICK_CHECKSUMS = (0xBFD006B1, 0x00002578, 0x32C8AA7B, 0x4B6ED64F, 0x81522275, 0x43DD7E4D, 0x2D8D9568)
# same options as the 68000 and RV32 builds of the kernels, except for the CPU
CFLAGS = ["-m68040", "-O2", "-ffreestanding", "-nostdlib"]
# characters the HUD font does not have
_FONT_MORE = {
    ".": ["     "] * 5 + [" ##  ", " ##  "],
    "/": ["    #", "    #", "   # ", "  #  ", " #   ", "#    ", "#    "],
    "-": ["     "] * 3 + ["#####"] + ["     "] * 3,
    "G": [" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ####"],
    "U": ["#   #"] * 6 + [" ### "],
    "W": ["#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"],
    "Y": ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
    "Z": ["#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"],
}


def font_header() -> str:
    from quadra_stage2_hud import _FONT_SRC

    font = {**_FONT_SRC, **_FONT_MORE}
    rows = [font.get(chr(c), font[" "]) for c in range(ord(" "), ord("Z") + 1)]
    body = ",\n".join("{" + ",".join(str(int(r.replace("#", "1").replace(" ", "0"), 2)) for r in g) + "}" for g in rows)
    return f"#define FONT_FIRST 32\n#define FONT_LAST 90\nstatic const unsigned char font5x7[][7] = {{\n{body}}};\n"


def build_bench(*, quick: bool = False, poweroff: bool = False, tag: str = "", keep_elf: Path | None = None,
                cflags: tuple[str, ...] = ()) -> tuple[bytes, bytes]:
    """-> (guest RAM image, ROM with the reset vectors)"""
    from quadra_stage2_harness import make_test_rom

    with tempfile.TemporaryDirectory(prefix="m68k040_bench_") as td:
        (Path(td) / "bench_font.h").write_text(font_header())
        (Path(td) / "bench_fpu_cases.h").write_text(vaio_fpu_cases.header())
        elf, raw = Path(td) / "bench.elf", Path(td) / "bench.bin"
        if HWTLB:
            cflags = (*cflags, "-DHWTLB", f"-DLOG_ADDR=0x{LOG:08X}UL")
        subprocess.run(["m68k-elf-gcc", *CFLAGS, *cflags, f"-DBENCH_QUICK={int(quick)}", f"-DBENCH_POWEROFF={int(poweroff)}",
                        f'-DBENCH_TAG="{tag.upper()[:20]}"', f"-I{td}", "-Wl,--no-warn-rwx-segments",
                        "-T", str(TOOLS / "vaio_bench_m68k040.ld"), str(TOOLS / "vaio_bench_m68k040.c"),
                        "-lgcc", "-o", str(elf)], check=True)
        subprocess.run(["m68k-elf-objcopy", "-O", "binary", str(elf), str(raw)], check=True)
        if keep_elf:
            keep_elf.write_bytes(elf.read_bytes())
        code = raw.read_bytes()
    return bytes(ORG) + code, make_test_rom(ORG, STACK)


def parse_log(mem: bytes) -> dict[str, object] | None:
    magic, done, pages, ms = struct.unpack_from(">4I", mem)
    if magic != LOG_MAGIC or not done:
        return None
    rows = [struct.unpack_from(">4I", mem, 16 + 16 * i) for i in range(14)]
    hwt = hwt_judge = None
    if HWTLB:
        o = LOG_BASE_LEN
        hwt = [[list(struct.unpack_from(f">{HWT_W}I", mem, o + 4 * HWT_W * (HWT_N * m + n))) for n in range(HWT_N)]
               for m in range(2)]
        o += 4 * HWT_W * HWT_N * 2
        hwt_judge = [list(struct.unpack_from(f">{HWT_N}I", mem, o + 4 * HWT_N * m)) for m in range(2)]
    return {"pages": pages, "ms": ms, "rows": [rows[:7], rows[7:]], "fpu": struct.unpack_from(">3I", mem, 16 + 16 * 14),
            "hwt": hwt, "hwt_judge": hwt_judge}


def run_emulator(*, quick: bool, realtime: bool = True, timeout_s: float = 3600.0, png: Path | None = None,
                 max_insns: int = 0xF0000000, tag: str = "") -> dict[str, object]:
    """Both setups on qemu-system-tm5.  `realtime`: the hardware's clock source (TSC), else 32 ns per instruction."""
    from quadra_stage2_common import QCFG_F_QEMU_EXIT, QCFG_F_TSC_CLOCK
    from quadra_stage2_harness import run_quadra_native

    ram, rom = build_bench(quick=quick, poweroff=True, tag=tag)
    res = run_quadra_native(ram_init=ram, rom=rom, max_insns=max_insns, dump=(LOG, LOG_LEN), timeout_s=timeout_s,
                            poll_every=POLL_EVERY if realtime else 1000,
                            qflags=QCFG_F_QEMU_EXIT | (QCFG_F_TSC_CLOCK if realtime else 0), screendump_png=png)
    rep = res["report"]
    res["bench"] = parse_log(rep["mem"]) if rep else None
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--wdt-sec", type=int, default=60)
    ap.add_argument("--tag", default="", help="text shown on the screen, e.g. the commit")
    ap.add_argument("--hud", action="store_true", help="draw the platform's diagnostic counters left of the screen")
    ap.add_argument("--emulate", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smaller working sets, other checksums (emulator tests)")
    ap.add_argument("--png", type=Path, help="with --emulate: screen dump")
    args = ap.parse_args()
    if args.out:
        from vaio_quadra_boot import build_vaio_quadra_elf

        info = build_vaio_quadra_elf(out_path=args.out, hda_path=None, d_drive_file="dross/quadra.hda",
                                     wdt_sec=args.wdt_sec, mac_width=640, mac_height=480, hud=args.hud,
                                     bare_metal=build_bench(quick=args.quick, tag=args.tag))
        print(f"[vaio_quadra_bench] built {info}")
    if args.emulate:
        res = run_emulator(quick=args.quick, png=args.png, tag=args.tag)
        bench = res["bench"]
        if bench is None:
            print(str(res["serial"])[-3000:])
            return 1
        print(f"{'':24}{'MMU off':>10}{'Sys7 MMU':>10}  checksums")
        for i, name in enumerate(TESTS):
            a, b = bench["rows"][0][i], bench["rows"][1][i]
            ok = " OK" if a[2] == b[2] == (QUICK_CHECKSUMS if args.quick else CHECKSUMS)[i] else " BAD"
            print(f"{name:24}{a[0] / 100:10.2f}{b[0] / 100:10.2f}  {a[2]:08x} {b[2]:08x}{ok}")
        print(f"FPU cases: {bench['fpu'][0]} of {bench['fpu'][1]} OK, {bench['fpu'][2]} through vector 55")
        if HWTLB:
            from m68k040_hwtlb import TESTS as HWT_TESTS
            for m, mode in enumerate(("native", "translated")):
                for name, r, j in zip(HWT_TESTS, bench["hwt"][m], bench["hwt_judge"][m]):
                    print(f"HWTLB {mode:10} {name:12}{('OK', 'BAD', 'INFO', 'SKIP', '-')[min(j, 4)]:5}"
                          + " ".join(f"{w:08x}" for w in r))
        print(f"mapped pages {bench['pages']}, {bench['ms'] / 1000:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
