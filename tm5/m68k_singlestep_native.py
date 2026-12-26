#!/usr/bin/env python3
"""SingleStepTests/m68000 cases batched onto the native Stage-2 cores (differential vs Python).

Each emulator boot runs one generated RAM image that executes many suite cases in sequence on
`qemu-system-tm5 -M vaio-c1msx` (flat mode); the very same image is run on the Python model
(`m68k_frontend`, same CPU model) with a bus that mimics the native flat platform, and the
per-case result records printed by the guest are compared.  The Python model is validated
against the suite itself by `m68k_singlestep.py`, so native == Python means native == suite
up to the categories reported there.

Guest image layout (both targets; [0, HARNESS_END) belongs to the harness):
  0x000000  vector table: every vector -> its capture stub (68040: VBR = 0)
  0x000400  capture stubs (`move.w #vec,CAPVEC; bra capture`), capture + hex output code
  0x003000  capture record (case#, vector, D0-D7/A0-A7, USP, 8 stack words, result bytes)
  0x007FF0  harness stack
  0x008000  per-case code: plant the case's initial RAM bytes and an ILLEGAL breakpoint at the
            next PC (computed by the Python model), set USP, build an RTE frame on the case
            SSP, MOVEM the registers and RTE into the instruction.  The breakpoint (vector 4)
            or the instruction's own exception lands in a capture stub, which prints
            `R<hex record>` through the flat putc port and jumps to the next case.
Case inputs are adapted to the native flat platforms (same inputs on both sides): A0-A6/USP/
SSP truncated to 24 bits, trace bits cleared; cases whose accesses (recorded on the Python
model) leave the platform RAM, hit the harness, alias each other (68000: RAM is 4 MiB mirrored)
or execute STOP are skipped and counted.

Usage:
  M68K_SST_DIR=/tmp/cpu-suites/singlesteptests QEMU_TM5=.../qemu-system-tm5 PYTHONPATH=tm5 \
      python3 tm5/m68k_singlestep_native.py --cpu 68040 [--per-file 40] [--batch 600] [--only ADD.w]
"""

from __future__ import annotations

import argparse
import random
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from m68k_frontend import BusError, Reference, State, Trap, step
from m68k_singlestep import M24, M32, Case, load, suite_dir

HARNESS_END = 0x80000
CAPVEC = 0x3000          # .w case index, .w vector, 16 x .l regs, .l usp, 8 x .w frame, result bytes
REC_FIXED = 2 + 2 + 64 + 4 + 16
NEXTP = 0x2F00
RESP = 0x2F04
HSTACK = 0x7FF0
CODE0 = 0x8000
STUBS = 0x400


@dataclass(frozen=True)
class Target:
    cpu: str
    ram: int            # platform RAM size (guest PA 0..ram)
    alias: int          # address mask applied by the RAM (68000 flat: 4 MiB mirror)
    io_limit: int       # raw addresses >= this are platform I/O (never touched by cases)
    putc: int
    fmt_word: bool      # RTE frame carries a format word


TARGETS = {
    "68000": Target("68000", 4 << 20, 0x3FFFFF, 0x00F80000, 0x00F80000, False),
    "68040": Target("68040", 16 << 20, M32, 16 << 20, 0xFFF00000, True),
}


class FlatBus:
    """Python model of the native flat platform: RAM (+mirror), putc port, bus errors."""

    def __init__(self, t: Target, ram: bytearray):
        self.t = t
        self.ram = ram
        self.out = bytearray()
        self.log: list[tuple[int, int, str]] | None = None

    def _off(self, a: int, n: int, w: bool, kind: str = "") -> int:
        if self.log is not None:
            self.log.append((a, n, kind))
        t = self.t
        if a >= t.io_limit:
            raise BusError(a, w, n)
        return a & t.alias

    def read_u8(self, a: int, kind: str = "load") -> int:
        return self.ram[self._off(a, 1, False, kind)]

    def read_u16(self, a: int, kind: str = "load") -> int:
        o = self._off(a, 2, False, kind)
        return (self.ram[o] << 8) | self.ram[(o + 1) & self.t.alias]

    def read_u32(self, a: int, kind: str = "load") -> int:
        return (self.read_u16(a, kind) << 16) | self.read_u16(a + 2, kind)

    def write_u8(self, a: int, v: int, kind: str = "store") -> None:
        if a == self.t.putc:
            self.out.append(v & 0xFF)
            return
        self.ram[self._off(a, 1, True, kind)] = v & 0xFF

    def write_u16(self, a: int, v: int, kind: str = "store") -> None:
        o = self._off(a, 2, True, kind)
        self.ram[o] = (v >> 8) & 0xFF
        self.ram[(o + 1) & self.t.alias] = v & 0xFF

    def write_u32(self, a: int, v: int, kind: str = "store") -> None:
        self.write_u16(a, v >> 16, kind)
        self.write_u16(a + 2, v, kind)


# ----------------------------------------------------------------------------- case preparation

@dataclass
class Prepared:
    case: Case
    regs: list[int]          # D0-D7, A0-A6
    usp: int
    ssp: int
    sr: int
    pc: int
    init: dict[int, int]     # aliased address -> byte
    results: list[int]       # aliased addresses read back after the instruction
    bp: int | None           # ILLEGAL breakpoint address (None: the instruction traps)


def _adapt(case: Case) -> tuple[list[int], int, int, int]:
    ini = case.init
    regs = [ini[f"d{i}"] for i in range(8)] + [ini[f"a{i}"] & M24 for i in range(7)]
    return regs, ini["usp"] & M24, ini["ssp"] & M24, ini["sr"] & 0x3FFF


def _model_state(t: Target, bus: FlatBus) -> State:
    st = State(ram=bytearray(0), cpu_model=t.cpu, dispatch_exceptions=True, bus=bus, decode_cache=False)
    return st


def _stub(v: int) -> int:
    return STUBS + 10 * v


def prepare(case: Case, t: Target) -> tuple[Prepared | None, str]:
    """Adapt a case to the platform; returns (prepared, "") or (None, skip reason)."""
    if case.opword == 0x4E72:
        return None, "STOP halts the platform"
    regs, usp, ssp, sr = _adapt(case)
    raw: dict[int, int] = {}
    for addr, word in case.init["ram"]:
        raw[addr & M24] = word >> 8
        raw[(addr | 1) & M24] = word & 0xFF
    # The vector table belongs to the harness (its entries point at the capture stubs).
    raw = {a: b for a, b in raw.items() if a >= 0x400}
    raw_fin = {a & M24 for addr, _ in case.final["ram"] for a in (addr, addr | 1)} - set(range(0x400))
    touched = set(raw) | raw_fin
    if len({a & t.alias for a in touched}) != len(touched):
        return None, "case RAM aliases on the platform"
    init = {a & t.alias: b for a, b in raw.items()}
    fin = {a & t.alias for a in raw_fin}
    if any(a < HARNESS_END for a in init) or any(a < HARNESS_END for a in fin):
        return None, "case RAM overlaps the harness"
    if not (HARNESS_END + 64 <= ssp & t.alias <= t.ram - 64) or ssp & 1 or ssp + 64 >= t.io_limit:
        return None, "SSP outside platform RAM"
    frame = 8 if t.fmt_word else 6
    if any((ssp - frame) & t.alias <= a < ssp & t.alias for a in init):
        return None, "case RAM overlaps the RTE frame"
    pc = case.insn_pc & M24
    if pc & t.alias < HARNESS_END:
        return None, "instruction inside the harness region"
    # Single-step on the Python model with the harness vector table to record every access.
    ram = bytearray(t.ram)
    for a, b in init.items():
        ram[a] = b
    for v in range(256):
        struct.pack_into(">I", ram, 4 * v, _stub(v))
    bus = FlatBus(t, ram)
    st = _model_state(t, bus)
    st.d = regs[:8]
    st.a = regs[8:] + [0]
    st.pc, st.sr = pc, sr
    if t.cpu == "68000":
        st.a[7], st.alt_sp = (ssp, usp) if sr & 0x2000 else (usp, ssp)
    else:
        st.usp, st.isp, st.msp = usp, ssp, ssp
        st.a[7] = ssp if sr & 0x2000 else usp
    bus.log = []
    try:
        ex = step(st, Reference())
    except BusError:
        return None, "access outside platform RAM"
    if ex.trap:
        return None, f"model trap {ex.trap[0]}"
    if st.halted:
        return None, "halts"
    data: set[int] = set()
    for a, n, kind in bus.log:
        if 8 <= a < 0x400 and kind != "store":
            continue                        # vector fetch / read of the harness vector table
        if a >= t.io_limit or a & t.alias < HARNESS_END:
            return None, "access outside platform RAM / into harness"
        if kind != "instruction":
            data.update((a + k) & t.alias for k in range(n))
    if t.cpu == "68000":
        post_ssp = st.a[7] if st.sr & 0x2000 else st.alt_sp
    else:
        post_ssp = st.a[7] if st.sr & 0x2000 else (st.msp if st.sr & 0x1000 else st.isp)
    if t.cpu == "68000" and post_ssp & 1:
        return None, "odd SSP after the instruction (68000 capture would double-fault)"
    if not (HARNESS_END + 64 <= post_ssp & t.alias <= t.ram - 64) or post_ssp + 64 >= t.io_limit:
        return None, "SSP after the instruction outside platform RAM"
    if t.cpu == "68040" and case.opword == 0x4E5F and sr & 0x2000:
        # UNLK A7: the native core loads A7 from (A7) like a 68000; the model gives old A7 + 4.
        # Keep the case only if the native (loaded) SSP is also usable by the capture code.
        ld = bus.read_u32(ssp)
        if not (HARNESS_END + 64 <= ld <= t.ram - 64) or ld & 1:
            return None, "UNLK A7 loads an SSP outside platform RAM (native 68000-style result)"
    npc = st.pc
    bp = None
    if not (STUBS <= npc < STUBS + 10 * 256):
        if npc & 1 or npc >= t.io_limit or npc & t.alias < HARNESS_END:
            return None, "next PC outside platform RAM"
        bp = npc & t.alias
        if bp in data or bp + 1 in data:
            return None, "next PC is data of the instruction"
    elif t.cpu == "68000" and npc == _stub(3):
        return None, "address error (not emulated by the native 68000 build)"
    results = sorted(fin | set(init))
    return Prepared(case, regs, usp, ssp, sr, pc, init, results, bp), ""


# ----------------------------------------------------------------------------- image generation

def _asm_common(t: Target) -> str:
    putc = f"{t.putc:#x}"
    vecs = "\n".join(f"    .long {_stub(v):#x}" for v in range(2, 256))
    stubs = "\n".join(f"    move.w #{v},{CAPVEC + 2:#x}.w\n    bra.w capture" for v in range(256))
    return f"""
    .text
    .globl _start
    .org 0
vectors:
    .long {HSTACK:#x}, _start
{vecs}
    .org {STUBS:#x}
stubs:
{stubs}
capture:
    movem.l %d0-%d7/%a0-%a7,{CAPVEC + 4:#x}.w
    move.l %usp,%a0
    move.l %a0,{CAPVEC + 68:#x}.w
    move.l %a7,%a0
    lea {CAPVEC + 72:#x}.w,%a1
    moveq #7,%d0
1:  move.w (%a0)+,(%a1)+
    dbra %d0,1b
    lea {HSTACK:#x}.l,%a7
    move.l {RESP:#x}.w,%a2
    move.w (%a2)+,%d2
    lea {CAPVEC + REC_FIXED:#x}.w,%a1
    bra.s 3f
2:  move.l (%a2)+,%a0
    move.b (%a0),(%a1)+
3:  dbra %d2,2b
    move.b #'R',{putc}
    lea {CAPVEC:#x}.w,%a0
    move.l %a1,%d3
    sub.l %a0,%d3
    subq.w #1,%d3
4:  move.b (%a0)+,%d0
    move.b %d0,%d1
    lsr.b #4,%d1
    and.w #15,%d1
    move.b hexdig(%pc,%d1.w),{putc}
    and.w #15,%d0
    move.b hexdig(%pc,%d0.w),{putc}
    dbra %d3,4b
    move.b #10,{putc}
    move.l {NEXTP:#x}.w,%a0
    jmp (%a0)
hexdig: .ascii "0123456789abcdef"
    .even
_start:
    move.w #0x2700,%sr
    lea {HSTACK:#x}.l,%a7
"""


def _asm_case(i: int, p: Prepared, t: Target) -> str:
    lines = [f"case{i}:",
             "    move.w #0x2700,%sr",
             f"    lea {HSTACK:#x}.l,%a7",
             f"    move.w #{i & 0xFFFF},{CAPVEC:#x}.w",
             f"    move.l #res{i},{RESP:#x}.w",
             f"    move.l #case{i + 1},{NEXTP:#x}.w"]
    for a, b in sorted(p.init.items()):
        lines.append(f"    move.b #{b},{a:#x}.l")
    if p.bp is not None:
        lines.append(f"    move.w #0x4afc,{p.bp:#x}.l")
    lines += [f"    move.l #{p.usp:#x},%a0", "    move.l %a0,%usp", f"    movea.l #{p.ssp:#x},%a7"]
    if t.cpu == "68040":
        lines.append("    movec %a7,%msp")
    if t.fmt_word:
        lines.append("    clr.w -(%a7)")
    lines += [f"    move.l #{p.pc:#x},-(%a7)", f"    move.w #{p.sr:#x},-(%a7)",
              f"    movem.l regs{i}(%pc),%d0-%d7/%a0-%a6", "    rte",
              f"regs{i}: .long " + ",".join(f"{r:#x}" for r in p.regs),
              f"res{i}: .word {len(p.results)}"]
    if p.results:
        lines.append("    .long " + ",".join(f"{a:#x}" for a in p.results))
    return "\n".join(lines) + "\n"


def build_image(cases: list[Prepared], t: Target) -> bytes:
    src = _asm_common(t) + f"    jmp case0\n    .org {CODE0:#x}\n"
    src += "".join(_asm_case(i, p, t) for i, p in enumerate(cases))
    src += f"case{len(cases)}:\n    move.w #0x2700,%sr\n    stop #0x2700\n"
    with tempfile.TemporaryDirectory(prefix="sst-native-") as td:
        d = Path(td)
        (d / "h.s").write_text(src)
        subprocess.run(["m68k-elf-as", "-m68040", "-o", str(d / "h.o"), str(d / "h.s")], check=True)
        subprocess.run(["m68k-elf-ld", "-Ttext", "0", "-e", "_start", "-o", str(d / "h.elf"), str(d / "h.o")],
                       check=True)
        subprocess.run(["m68k-elf-objcopy", "-O", "binary", str(d / "h.elf"), str(d / "h.bin")], check=True)
        img = (d / "h.bin").read_bytes()
    if len(img) > HARNESS_END:
        raise ValueError(f"batch image {len(img):#x} bytes exceeds the harness region")
    return img


def _records(out: str) -> list[str]:
    return [ln[1:].strip() for ln in out.splitlines() if ln.startswith("R")]


def run_model(img: bytes, t: Target, budget: int = 50_000_000) -> list[str]:
    ram = bytearray(t.ram)
    ram[:len(img)] = img
    bus = FlatBus(t, ram)
    st = _model_state(t, bus)
    if t.cpu == "68040":
        import m68k_040
        m68k_040.reset(st)
    else:
        st.sr, st.a[7], st.pc = 0x2700, HSTACK, struct.unpack_from(">I", img, 4)[0]
    be = Reference()
    for _ in range(budget):
        ex = step(st, be)
        if st.halted or ex.trap:
            break
    return _records(bus.out.decode("latin1"))


def run_native(img: bytes, t: Target, timeout_s: float = 600.0, *, entry: int | None = None,
               sp: int = HSTACK) -> tuple[list[str], dict]:
    from m68k_stage2_cms import build_m68k_stage2_binary, build_mac_config
    from test_m68k_stage2_cms import build_m68k_boot_disk, ensure_vaio_mbr_snapshot, run_m68k_on_tm5
    snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
    if t.cpu == "68040":
        from m68k040_stage2 import FLAT_CFG_MAGIC
        code = build_m68k_stage2_binary(cpu040=True)[0]
        import os
        jit_flags = (int(os.environ.get("M68K040_JIT_THRESH", "0")) & 0xFF) << 16
        cfg = build_mac_config(mode=0, flags=jit_flags, max_insns=0, vbl_every=1000, init_pc=0, init_sp=0)
        cfg += struct.pack("<16I", FLAT_CFG_MAGIC, t.ram, 0, 0, 0, 0, *([0] * 10))
    else:
        import os
        from m68k_jit_vliw import emit_m68k_jit
        from m68k_stage2_bus import CFG_FLAG_ENABLE_JIT
        jit = os.environ.get("M68K_JIT", "0") not in ("", "0")  # through the 68000 JIT
        code = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit if jit else None)[0]
        cfg = build_mac_config(mode=0, flags=CFG_FLAG_ENABLE_JIT if jit else 0, max_insns=0, init_pc=struct.unpack_from(">I", img, 4)[0] if entry is None
                               else entry, init_sp=sp)
    disk = build_m68k_boot_disk(stage2_code=code, config_bytes=cfg, guest_ram_init=bytes(img),
                                guest_ram_zero=t.ram)
    res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=snap, timeout_s=timeout_s,
                          stop_marker=b"M68K:END" if t.cpu == "68040" else b"M68K:STOP")
    return _records(str(res["serial"]).replace("\r", "")), res


# ----------------------------------------------------------------------------- driver

def _fmt_rec(rec: str, p: Prepared) -> str:
    b = bytes.fromhex(rec)
    if len(b) < REC_FIXED:
        return f"short record {rec}"
    vec = struct.unpack_from(">H", b, 2)[0]
    regs = struct.unpack_from(">16I", b, 4)
    usp = struct.unpack_from(">I", b, 68)[0]
    frame = b[72:88].hex()
    res = b[REC_FIXED:]
    names = [f"d{i}" for i in range(8)] + [f"a{i}" for i in range(8)]
    return (f"vec={vec} " + " ".join(f"{n}={v:08x}" for n, v in zip(names, regs)) + f" usp={usp:08x} "
            f"frame={frame} ram=" + " ".join(f"{a:06x}:{x:02x}" for a, x in zip(p.results, res)))


def _frame_len(rec: bytes, t: Target) -> int:
    """Bytes of the captured stack that belong to the exception frame (the rest is stale)."""
    if not t.fmt_word:
        return 6
    fmt = rec[78] >> 4 if len(rec) > 78 else 0
    return {0: 8, 1: 8, 2: 12, 3: 12, 4: 16}.get(fmt, 16)


def same_record(a: str, b: str, t: Target) -> bool:
    if a == b:
        return True
    ra, rb = bytes.fromhex(a), bytes.fromhex(b)
    if len(ra) != len(rb) or len(ra) < REC_FIXED:
        return False
    n = _frame_len(rb, t)
    keep = [i for i in range(len(ra)) if not (72 + n <= i < 88)]
    return all(ra[i] == rb[i] for i in keep)


def diff_records(a: str, b: str, p: Prepared) -> str:
    fa, fb = _fmt_rec(a, p).split(), _fmt_rec(b, p).split()
    return " ".join(f"{x}!={y.split('=', 1)[-1]}" for x, y in zip(fa, fb) if x != y) or "(length)"


def select(t: Target, per_file: int, only: set[str] | None, seed: int) -> tuple[list[Prepared], Counter]:
    d = suite_dir()
    if d is None:
        raise SystemExit("set M68K_SST_DIR")
    rnd = random.Random(seed)
    chosen: list[Prepared] = []
    skips: Counter = Counter()
    for f in sorted(d.glob("*.json.bin")):
        stem = f.name.removesuffix(".json.bin")
        if only and stem not in only:
            continue
        cases = load(f)
        rnd.shuffle(cases)
        n = 0
        for c in cases:
            if n >= per_file:
                break
            p, why = prepare(c, t)
            if p is None:
                skips[why] += 1
                continue
            chosen.append(p)
            n += 1
    return chosen, skips


def run_batches(t: Target, prepared: list[Prepared], batch: int, verbose: int = 3) -> dict:
    stats: dict = {"pass": Counter(), "fail": Counter(), "examples": defaultdict(list), "dropped": 0}
    i = 0
    while i < len(prepared):
        chunk = prepared[i:i + batch]
        i += batch
        img = build_image(chunk, t)
        want = run_model(img, t)
        got, res = run_native(img, t)
        print(f"  batch {i // batch}: {len(chunk)} cases, image {len(img) // 1024} KiB, "
              f"native {res['elapsed_s']:.1f}s ({res['stopped']}), records model={len(want)} native={len(got)}",
              flush=True)
        if len(want) != len(chunk):
            print(f"    model produced {len(want)} records for {len(chunk)} cases", flush=True)
        for k, p in enumerate(chunk):
            fam = p.case.name.split()[1] if " " in p.case.name else p.case.name
            if k >= len(want):
                stats["dropped"] += 1
                continue
            if k < len(got) and same_record(got[k], want[k], t):
                stats["pass"][fam] += 1
                continue
            stats["fail"][fam] += 1
            if len(stats["examples"][fam]) < verbose:
                why = diff_records(got[k], want[k], p) if k < len(got) else "no record (native derailed/stopped)"
                stats["examples"][fam].append(f"{p.case.name!r} op={p.case.opword:04x}: native {why}")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", default="68040", choices=tuple(TARGETS))
    ap.add_argument("--per-file", type=int, default=40)
    ap.add_argument("--batch", type=int, default=700)
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-v", "--examples", type=int, default=3)
    a = ap.parse_args(argv)
    t = TARGETS[a.cpu]
    prepared, skips = select(t, a.per_file, set(a.only.split(",")) if a.only else None, a.seed)
    print(f"{a.cpu}: {len(prepared)} cases selected; skipped: " + ", ".join(f"{k} x{v}" for k, v in skips.most_common()))
    st = run_batches(t, prepared, a.batch, a.examples)
    fams = sorted(set(st["pass"]) | set(st["fail"]))
    for f in fams:
        line = f"{f:14s} {st['pass'][f]:5d} pass {st['fail'][f]:4d} fail"
        print(line)
        for ex in st["examples"].get(f, []):
            print("    " + ex)
    npass, nfail = sum(st["pass"].values()), sum(st["fail"].values())
    print(f"\nnative {a.cpu}: {npass}/{npass + nfail} cases identical to the Python model"
          + (f" ({st['dropped']} not produced by the model)" if st["dropped"] else ""))
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
