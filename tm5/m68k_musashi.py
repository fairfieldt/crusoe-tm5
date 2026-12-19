#!/usr/bin/env python3
"""Run Musashi's CPU test programs (`test/mc68000`, `test/mc68040`) on the Python reference.

Musashi (https://github.com/kstenerud/Musashi) is NOT vendored: point `M68K_MUSASHI_DIR` at a
checkout.  The test sources are assembled here with `m68k-elf-as -march=68040` and linked at
0x10000 (`m68k-elf-ld -Ttext 0x10000 --oformat binary`), exactly like `test/Makefile`, into a
temporary directory; nothing is built or run inside the checkout.

`MusashiBus` mirrors `test/test_driver.c`: RAM 0x000000-0x00FFFF (vectors 0xDEADBEEF, SSP 0x3F0,
PC 0x10000), ROM 0x010000-0x04FFFF (test binary, writes = bus error), test device at 0x100000
(long write to +0 = fail, +4 = pass, +0xC = IRQ level, byte write to +0x14 = stdout), RAM
0x300000-0x30FFFF; everything else is a bus error.  A test passes if it reports at least one
pass and no fail before STOP.

Usage:
  M68K_MUSASHI_DIR=/tmp/cpu-suites/musashi PYTHONPATH=tm5 python3 tm5/m68k_musashi.py [--cpu 68000|68040]
"""

from __future__ import annotations

import argparse
import os
import struct
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from m68k_frontend import BusError, Reference, State, step

ENV = "M68K_MUSASHI_DIR"
AS = shutil.which("m68k-elf-as")
LD = shutil.which("m68k-elf-ld")
ROM_BASE, ROM_SIZE = 0x10000, 0x40000
DEV_BASE = 0x100000
RAM2_BASE = 0x300000


def test_dir() -> Path | None:
    p = os.environ.get(ENV)
    if not p:
        return None
    d = Path(p)
    if (d / "test").is_dir():
        d = d / "test"
    return d if (d / "entry.s").is_file() else None


def tests(d: Path, group: str) -> list[Path]:
    """Test sources listed in `<group>/Makefile` (.TESTS_68000 / .TESTS_68040)."""
    mk = (d / group / "Makefile").read_text()
    body = mk.split("=", 1)[1].split("\n\n", 1)[0].replace("\\\n", " ")
    return [d / group / n for n in body.split() if n.endswith(".s")]


def build(src: Path, inc: Path, out_dir: Path) -> bytes:
    obj = out_dir / (src.stem + ".o")
    binf = out_dir / (src.stem + ".bin")
    subprocess.run([AS, "-march=68040", f"-I{inc}", "-o", str(obj), str(src)], check=True,
                   cwd=out_dir, capture_output=True)
    subprocess.run([LD, "-Ttext", "0x10000", "--oformat", "binary", "-o", str(binf), str(obj)], check=True,
                   cwd=out_dir, capture_output=True)
    return binf.read_bytes()


@dataclass
class MusashiBus:
    rom: bytes
    ram: bytearray = field(default_factory=lambda: bytearray(0x10000))
    ram2: bytearray = field(default_factory=lambda: bytearray(0x10000))
    passed: int = 0
    failed: int = 0
    irq: int = 0
    out: str = ""

    def __post_init__(self) -> None:
        self.rom = bytes(self.rom[:ROM_SIZE]).ljust(ROM_SIZE, b"\0")
        for i in range(64):
            self.ram[i * 4:i * 4 + 4] = (0xDEADBEEF).to_bytes(4, "big")
        self.ram[0:8] = (0x3F0).to_bytes(4, "big") + (0x10000).to_bytes(4, "big")

    def _rd(self, a: int, n: int) -> int:
        if a < 0x10000:
            if a + n > 0x10000:
                raise BusError(a, False, n)
            return int.from_bytes(self.ram[a:a + n], "big")
        if ROM_BASE <= a < ROM_BASE + ROM_SIZE:
            o = a - ROM_BASE
            if o + n > ROM_SIZE:
                raise BusError(a, False, n)
            return int.from_bytes(self.rom[o:o + n], "big")
        if RAM2_BASE <= a < RAM2_BASE + 0x10000:
            o = a - RAM2_BASE
            if o + n > 0x10000:
                raise BusError(a, False, n)
            return int.from_bytes(self.ram2[o:o + n], "big")
        if DEV_BASE <= a < DEV_BASE + 0x10000:
            return 0
        raise BusError(a, False, n)

    def _wr(self, a: int, v: int, n: int) -> None:
        if a < 0x10000 and a + n <= 0x10000:
            self.ram[a:a + n] = (v & ((1 << 8 * n) - 1)).to_bytes(n, "big")
            return
        if RAM2_BASE <= a and a + n <= RAM2_BASE + 0x10000:
            o = a - RAM2_BASE
            self.ram2[o:o + n] = (v & ((1 << 8 * n) - 1)).to_bytes(n, "big")
            return
        if DEV_BASE <= a < DEV_BASE + 0x10000:
            o = a - DEV_BASE
            if n == 4 and o == 0:
                self.failed += 1
            elif n == 4 and o == 4:
                self.passed += 1
            elif n == 4 and o == 0xC:
                self.irq = v & 7
            elif n == 1 and o == 0x14:
                self.out += chr(v & 0xFF)
            return
        raise BusError(a, True, n)

    def read_u8(self, a: int, kind: str = "load") -> int:
        return self._rd(a, 1)

    def read_u16(self, a: int, kind: str = "load") -> int:
        return self._rd(a, 2)

    def read_u32(self, a: int, kind: str = "load") -> int:
        return self._rd(a, 4)

    def write_u8(self, a: int, v: int, kind: str = "store") -> None:
        self._wr(a, v, 1)

    def write_u16(self, a: int, v: int, kind: str = "store") -> None:
        self._wr(a, v, 2)

    def write_u32(self, a: int, v: int, kind: str = "store") -> None:
        self._wr(a, v, 4)


def run_binary(rom: bytes, cpu: str, budget: int = 2_000_000) -> tuple[bool, str]:
    bus = MusashiBus(rom)
    st = State(ram=bytearray(0), cpu_model=cpu, dispatch_exceptions=True, bus=bus)
    if cpu == "68040":
        import m68k_040
        m68k_040.reset(st)
    else:
        st.sr = 0x2700
        st.a[7] = bus.read_u32(0)
        st.pc = bus.read_u32(4)
    be = Reference()
    note = ""
    for _ in range(budget):
        if cpu == "68040":
            st.pending_ipl = bus.irq
        elif bus.irq:
            st.deliver_irq(bus.irq)
        try:
            ex = step(st, be)
        except BusError as exc:          # 68000 model: bus errors are not modelled
            note = f"bus error {exc} at pc={st.pc:#x}"
            break
        if st.halted and not (cpu == "68040" and bus.irq):
            break
        if ex.trap:
            note = f"trap {ex.trap} at pc={ex.pc:#x}"
            break
    else:
        note = "budget exhausted"
    ok = bus.passed > 0 and bus.failed == 0
    detail = f"pass={bus.passed} fail={bus.failed} pc={st.pc:#x} sr={st.sr:#06x}"
    if note:
        detail += " " + note
    if bus.out:
        detail += f" out={bus.out!r}"
    return ok, detail


def run_all(cpu: str, groups: tuple[str, ...] | None = None) -> list[tuple[str, bool, str]]:
    d = test_dir()
    if d is None:
        raise FileNotFoundError(f"set {ENV} to a Musashi checkout")
    if groups is None:
        groups = ("mc68000",) if cpu == "68000" else ("mc68000", "mc68040")
    res = []
    with tempfile.TemporaryDirectory(prefix="musashi-") as td:
        for g in groups:
            for src in tests(d, g):
                rom = build(src, d, Path(td))
                ok, detail = run_binary(rom, cpu)
                res.append((f"{g}/{src.stem}", ok, detail))
    return res


# ----------------------------------------------------------------------------- batched (native) mode
#
# All tests of a group are linked at their own base (0x200000 + k*0x2000) into ONE flat RAM image
# with a small driver at 0x1000.  `entry.s` is replaced by a copy whose two `stop #0x2700` become
# `jmp` back to the driver, every vector except CHK/TRAPV points at a crash stub, and the test
# device registers are plain RAM: the driver seeds TEST_FAIL_REG/TEST_PASS_REG with -1 and after
# each test prints `T<idx>:<fail>:<pass>:<crash vector>` through the platform putc port.  The same
# image runs on the Python model and on the native Stage-2 cores.  interrupt.s needs the
# write-triggered IRQ of test_driver.c and is not batched.

BATCH_BASE = 0x200000
BATCH_STRIDE = 0x2000
DRIVER = 0x1000
DRIVER_DONE = 0x1004
BATCH_SKIP = {"interrupt"}


def _driver_src(n: int, putc: int) -> str:
    stubs = "\n".join(f"v{v}: move.w #{v},0xF04.w\n    bra.w crashed" for v in range(2, 64))
    vt = ",".join(f"v{v}" for v in range(2, 64))
    tests = ",".join(f"{BATCH_BASE + k * BATCH_STRIDE:#x}" for k in range(n)) + ",0"
    return f"""
    .text
    .globl _start
_start:
    bra.w next
    jmp done.l
next:
    move.w #0x2700,%sr
    lea 0x3f0.w,%sp
    lea vtab(%pc),%a0
    lea 8.w,%a1
    moveq #61,%d0
1:  move.l (%a0)+,(%a1)+
    dbra %d0,1b
    move.l #-1,0x100000
    move.l #-1,0x100004
    clr.w 0xF04.w
    move.l 0xF00.w,%d0
    lsl.l #2,%d0
    lea tests(%pc),%a0
    move.l (%a0,%d0.l),%d0
    beq.s fin
    move.l %d0,%a0
    jmp (%a0)
crashed:
done:
    move.w #0x2700,%sr
    lea 0x3f0.w,%sp
    move.b #'T',{putc:#x}
    lea 0xF00.w,%a0
    moveq #3,%d3
    bsr.s hex
    lea 0x100000,%a0
    moveq #7,%d3
    bsr.s hex
    lea 0xF04.w,%a0
    moveq #1,%d3
    bsr.s hex
    move.b #10,{putc:#x}
    addq.l #1,0xF00.w
    bra.w next
fin:
    stop #0x2700
hex:
    move.b (%a0)+,%d0
    move.b %d0,%d1
    lsr.b #4,%d1
    and.w #15,%d1
    move.b hexdig(%pc,%d1.w),{putc:#x}
    and.w #15,%d0
    move.b hexdig(%pc,%d0.w),{putc:#x}
    dbra %d3,hex
    rts
hexdig: .ascii "0123456789abcdef"
    .even
{stubs}
vtab: .long {vt}
tests: .long {tests}
"""


def build_batch(srcs: list[Path], inc: Path, putc: int) -> bytes:
    """One flat image (from address 0) holding the driver and every test in `srcs`."""
    with tempfile.TemporaryDirectory(prefix="musashi-batch-") as td:
        d = Path(td)
        entry = (inc / "entry.s").read_text().replace("stop #0x2700", f"jmp {DRIVER_DONE:#x}")
        (d / "entry.s").write_text(entry)
        img = bytearray(BATCH_BASE + BATCH_STRIDE * len(srcs))
        struct.pack_into(">II", img, 0, 0x3F0, DRIVER)
        for k, src in enumerate(srcs):
            obj = d / f"t{k}.o"
            subprocess.run([AS, "-march=68040", f"-I{d}", "-o", str(obj), str(src)], check=True, cwd=d,
                           capture_output=True)
            subprocess.run([LD, "-Ttext", hex(BATCH_BASE + k * BATCH_STRIDE), "--oformat", "binary", "-o",
                            str(d / f"t{k}.bin"), str(obj)], check=True, cwd=d, capture_output=True)
            blob = (d / f"t{k}.bin").read_bytes()
            assert len(blob) <= BATCH_STRIDE, src
            base = BATCH_BASE + k * BATCH_STRIDE
            img[base:base + len(blob)] = blob
        (d / "drv.s").write_text(_driver_src(len(srcs), putc))
        subprocess.run([AS, "-m68040", "-o", str(d / "drv.o"), str(d / "drv.s")], check=True, cwd=d)
        subprocess.run([LD, "-Ttext", hex(DRIVER), "--oformat", "binary", "-o", str(d / "drv.bin"),
                        str(d / "drv.o")], check=True, cwd=d)
        drv = (d / "drv.bin").read_bytes()
        assert DRIVER + len(drv) <= 0x3000
        img[DRIVER:DRIVER + len(drv)] = drv
    return bytes(img)


def parse_batch(out: str, names: list[str]) -> list[tuple[str, bool, str]]:
    res = []
    lines = [ln.strip() for ln in out.replace("\r", "").splitlines() if ln.startswith("T")]
    for k, name in enumerate(names):
        if k >= len(lines):
            res.append((name, False, "no result (run ended early)"))
            continue
        h = lines[k][1:]
        idx, fail, pas, crash = int(h[0:8], 16), int(h[8:16], 16), int(h[16:24], 16), int(h[24:28], 16)
        ok = idx == k and fail == 0xFFFFFFFF and pas == 1 and crash == 0
        detail = ("pass" if ok else
                  f"crash vector {crash}" if crash else "fail" if fail != 0xFFFFFFFF else f"pass reg {pas:#x}")
        res.append((name, ok, detail))
    return res


def batch_sources(cpu: str) -> list[Path]:
    d = test_dir()
    assert d is not None
    groups = ("mc68000",) if cpu == "68000" else ("mc68000", "mc68040")
    return [s for g in groups for s in tests(d, g) if s.stem not in BATCH_SKIP]


def run_batch_model(cpu: str) -> list[tuple[str, bool, str]]:
    from m68k_singlestep_native import TARGETS, FlatBus
    t = TARGETS[cpu]
    srcs = batch_sources(cpu)
    img = build_batch(srcs, test_dir(), t.putc)  # type: ignore[arg-type]
    ram = bytearray(t.ram)
    ram[:len(img)] = img
    bus = FlatBus(t, ram)
    st = State(ram=bytearray(0), cpu_model=cpu, dispatch_exceptions=True, bus=bus)
    if cpu == "68040":
        import m68k_040
        m68k_040.reset(st)
    else:
        st.sr, st.a[7], st.pc = 0x2700, 0x3F0, DRIVER
    be = Reference()
    for _ in range(20_000_000):
        ex = step(st, be)
        if st.halted or ex.trap:
            break
    return parse_batch(bus.out.decode("latin1"), [f"{s.parent.name}/{s.stem}" for s in srcs])


def run_batch_native(cpu: str) -> tuple[list[tuple[str, bool, str]], float]:
    from m68k_singlestep_native import TARGETS, run_native
    t = TARGETS[cpu]
    srcs = batch_sources(cpu)
    img = build_batch(srcs, test_dir(), t.putc)  # type: ignore[arg-type]
    from m68k_singlestep_native import _records  # noqa: F401  (same serial plumbing)
    _, res = run_native(img, t, entry=DRIVER, sp=0x3F0)
    return parse_batch(str(res["serial"]), [f"{s.parent.name}/{s.stem}" for s in srcs]), float(res["elapsed_s"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", default="68040", choices=("68000", "68040"))
    ap.add_argument("--mode", default="python", choices=("python", "batch", "native"),
                    help="python: per-test runs with the test_driver.c memory map; batch: the batched "
                         "flat image on the Python model; native: the batched image on qemu-system-tm5")
    a = ap.parse_args(argv)
    if test_dir() is None or AS is None or LD is None:
        print(f"skipped: need {ENV} and m68k-elf-as/ld", file=sys.stderr)
        return 2
    if a.mode == "python":
        res = run_all(a.cpu)
    elif a.mode == "batch":
        res = run_batch_model(a.cpu)
    else:
        res, secs = run_batch_native(a.cpu)
        print(f"(native run {secs:.1f}s)")
    for name, ok, detail in res:
        print(f"{'PASS' if ok else 'FAIL'} {name:28s} {detail}")
    npass = sum(ok for _, ok, _ in res)
    print(f"\n{a.cpu} [{a.mode}]: {npass}/{len(res)} Musashi tests pass")
    return 0 if npass == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
