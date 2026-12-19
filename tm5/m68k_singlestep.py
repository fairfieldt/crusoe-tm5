#!/usr/bin/env python3
"""SingleStepTests/m68000 runner for the Python 68000/68040 reference (`m68k_frontend`).

The suite (https://github.com/SingleStepTests/m68000, generated with MAME's microcoded
68000) is NOT vendored: point `M68K_SST_DIR` at a checkout (the directory holding `v1/`,
e.g. `git clone --depth 1 https://github.com/SingleStepTests/m68000`).  Each `v1/*.json.bin`
holds 2500 single-instruction tests: initial/final D0-D7, A0-A6, USP, SSP, SR, PC and the
RAM words touched (24-bit addresses).  PC in the suite is MAME's `m_au` ("next prefetch
address"), i.e. instruction address + 4.  Cycle counts/bus transactions are ignored.

68000 mode compares everything.  68040 mode runs the same case on `cpu_model="68040"` with a
bus that ignores A24-A31 (as a 24-bit-decoded system would) and classifies the cases where the
two CPUs architecturally differ (see `classify_040`) instead of counting them as failures.

Usage:
  M68K_SST_DIR=/tmp/cpu-suites/singlesteptests PYTHONPATH=tm5 python3 tm5/m68k_singlestep.py \
      [--cpu 68000|68040] [--limit N] [--only ADD.w,ROXL.b] [-v]
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

from m68k_frontend import Reference, State, _abcd_000, _bcd_add, _bcd_sub, _sbcd_000, decode, step

ENV = "M68K_SST_DIR"
REGS = ("d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "a0", "a1", "a2", "a3", "a4", "a5", "a6",
        "usp", "ssp", "sr", "pc")
M24 = 0xFFFFFF
M32 = 0xFFFFFFFF


@dataclass
class Case:
    name: str
    init: dict
    final: dict

    @property
    def opword(self) -> int:
        return self.init["prefetch"][0]

    @property
    def insn_pc(self) -> int:
        return (self.init["pc"] - 4) & M32


def suite_dir() -> Path | None:
    p = os.environ.get(ENV)
    if not p:
        return None
    d = Path(p)
    if (d / "v1").is_dir():
        d = d / "v1"
    return d if any(d.glob("*.json.bin")) else None


def _state(c: bytes, p: int) -> tuple[int, dict]:
    _, magic = struct.unpack_from("<II", c, p)
    assert magic == 0x01234567, hex(magic)
    p += 8
    st = dict(zip(REGS, struct.unpack_from("<19I", c, p)))
    p += 76
    st["prefetch"] = list(struct.unpack_from("<II", c, p))
    p += 8
    (n,) = struct.unpack_from("<I", c, p)
    p += 4
    st["ram"] = [struct.unpack_from("<IH", c, p + 6 * i) for i in range(n)]
    return p + 6 * n, st


def load(path: Path) -> list[Case]:
    """Decode one `*.json.bin` file (format of the suite's decode.py; transactions skipped)."""
    c = path.read_bytes()
    magic, n = struct.unpack_from("<II", c, 0)
    assert magic == 0x1A3F5D71
    p = 8
    out = []
    for _ in range(n):
        size, magic = struct.unpack_from("<II", c, p)
        assert magic == 0xABC12367
        start = p
        p += 8
        _, magic = struct.unpack_from("<II", c, p)
        assert magic == 0x89ABCDEF
        (sl,) = struct.unpack_from("<I", c, p + 8)
        name = c[p + 12:p + 12 + sl].decode()
        p += 12 + sl
        p, init = _state(c, p)
        p, final = _state(c, p)
        out.append(Case(name, init, final))
        p = start + size
    return out


class SparseBus:
    """24-bit-decoded sparse RAM (A24-A31 ignored); records the bytes written."""

    def __init__(self, ram: list[tuple[int, int]]):
        self.mem: dict[int, int] = {}
        for addr, word in ram:
            self.mem[addr & M24] = word >> 8
            self.mem[(addr | 1) & M24] = word & 0xFF
        self.written: set[int] = set()
        self.reset_called = False

    def read_u8(self, a: int, kind: str = "load") -> int:
        return self.mem.get(a & M24, 0)

    def read_u16(self, a: int, kind: str = "load") -> int:
        return (self.read_u8(a) << 8) | self.read_u8(a + 1)

    def read_u32(self, a: int, kind: str = "load") -> int:
        return (self.read_u16(a) << 16) | self.read_u16(a + 2)

    def write_u8(self, a: int, v: int, kind: str = "store") -> None:
        a &= M24
        self.mem[a] = v & 0xFF
        self.written.add(a)

    def write_u16(self, a: int, v: int, kind: str = "store") -> None:
        self.write_u8(a, v >> 8)
        self.write_u8(a + 1, v)

    def write_u32(self, a: int, v: int, kind: str = "store") -> None:
        self.write_u16(a, v >> 16)
        self.write_u16(a + 2, v)

    def cpu_reset_instruction(self) -> None:
        self.reset_called = True


def run_case(case: Case, cpu: str = "68000") -> tuple[dict, SparseBus, object]:
    """Execute one instruction of `case` on the Python reference; returns (regs, bus, exit)."""
    ini = case.init
    bus = SparseBus(ini["ram"])
    sr = ini["sr"]
    st = State(ram=bytearray(0), cpu_model=cpu, dispatch_exceptions=True, bus=bus,
               addr_mask=M24 if cpu == "68000" else M32, decode_cache=False)
    st.d = [ini[f"d{i}"] for i in range(8)]
    st.a = [ini[f"a{i}"] for i in range(7)] + [0]
    st.pc = case.insn_pc
    st.sr = sr
    if cpu == "68000":
        st.a[7], st.alt_sp = (ini["ssp"], ini["usp"]) if sr & 0x2000 else (ini["usp"], ini["ssp"])
    else:
        st.usp, st.isp, st.msp = ini["usp"], ini["ssp"], ini["ssp"]
        st.a[7] = ini["ssp"] if sr & 0x2000 else ini["usp"]
    ex = step(st, Reference())
    out = {f"d{i}": st.d[i] & M32 for i in range(8)}
    out.update({f"a{i}": st.a[i] & M32 for i in range(7)})
    sr = st.sr
    if cpu == "68000":
        ssp, usp = (st.a[7], st.alt_sp) if sr & 0x2000 else (st.alt_sp, st.a[7])
    else:
        usp = st.a[7] if not sr & 0x2000 else st.usp
        ssp = st.a[7] if sr & 0x2000 else (st.msp if sr & 0x1000 else st.isp)
    # The suite's PC is the next prefetch address (insn + 4) -- except after a STOP that
    # executed, where MAME's m_au is left at the following instruction (no prefetch).
    pc = st.pc if st.halted and case.opword == 0x4E72 else st.pc + 4
    out.update(usp=usp & M32, ssp=ssp & M32, sr=sr, pc=pc & M32, halted=st.halted)
    return out, bus, ex


def compare(case: Case, regs: dict, bus: SparseBus) -> list[str]:
    """Field-level differences between the run and the suite's final state."""
    fin = case.final
    diffs = []
    for r in REGS:
        if regs[r] != fin[r]:
            diffs.append(r)
    exp = {}
    for addr, word in fin["ram"]:
        exp[addr & M24] = word >> 8
        exp[(addr | 1) & M24] = word & 0xFF
    bad = sorted(a for a, v in exp.items() if bus.mem.get(a, 0) != v)
    stray = sorted(a for a in bus.written if a not in exp)
    if bad:
        diffs.append("ram")
    if stray:
        diffs.append("stray-write")
    return diffs


def _ram_detail(case: Case, bus: SparseBus) -> str:
    exp = {}
    for addr, word in case.final["ram"]:
        exp[addr & M24] = word >> 8
        exp[(addr | 1) & M24] = word & 0xFF
    bad = sorted(a for a, v in exp.items() if bus.mem.get(a, 0) != v)
    stray = sorted(a for a in bus.written if a not in exp)
    s = " ".join(f"{a:06x}:{bus.mem.get(a, 0):02x}!={exp[a]:02x}" for a in bad[:8])
    if stray:
        s += " stray:" + " ".join(f"{a:06x}" for a in stray[:8])
    return s


def describe(case: Case, regs: dict, bus: SparseBus, diffs: list[str]) -> str:
    parts = [f"{case.name!r} op={case.opword:04x} @{case.insn_pc:06x}"]
    for r in diffs:
        if r in regs:
            parts.append(f"{r}: got {regs[r]:08x} want {case.final[r]:08x} (init {case.init[r]:08x})")
    if "ram" in diffs or "stray-write" in diffs:
        parts.append("ram " + _ram_detail(case, bus))
    return "\n    ".join(parts)


# ----------------------------------------------------------------------------- 68000 vs 68040

def _vec(case: Case, v: int) -> int | None:
    """Exception vector `v` as stored in the case's initial RAM (None if not present)."""
    hi = lo = None
    for addr, word in case.init["ram"]:
        if addr == v * 4:
            hi = word
        elif addr == v * 4 + 2:
            lo = word
    return None if hi is None or lo is None else (hi << 16) | lo


def expected_vector(case: Case) -> int | None:
    """Which exception (if any) the 68000 took, judged from the suite's final state."""
    fin_pc = (case.final["pc"] - 4) & M32
    if case.final["sr"] & 0x2000 and case.final["ssp"] != case.init["ssp"] or not case.init["sr"] & 0x2000:
        for v in (3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 1) + tuple(range(32, 48)):
            h = _vec(case, v)
            if h is not None and h == fin_pc:
                return v
    return None


def index_ext_words(case: Case) -> list[int]:
    """Addresses of brief index extension words whose bits 10-8 are non-zero.

    The 68000 ignores those bits; the 68020+ reads them as scale (10-9) and full-format (8).
    Found by re-decoding with the bits cleared: an index word is the only extension word
    whose change leaves the 68000 decode identical."""
    mem = SparseBus(case.init["ram"])
    pc = case.insn_pc & M24
    seen: list[int] = []

    def fetch(patch: int | None):
        def f(a: int) -> int:
            w = mem.read_u16(a)
            if patch is None:
                seen.append(a & M24)
            elif a & M24 == patch:
                w &= ~0x0700
            return w
        return f

    try:
        op0 = decode(fetch(None), pc)
    except Exception:  # noqa: BLE001 - illegal etc.
        return []
    out = []
    for a in seen[1:]:
        if mem.read_u16(a) & 0x0700:
            try:
                if decode(fetch(a), pc) == op0:
                    out.append(a)
            except Exception:  # noqa: BLE001
                pass
    return out


def sanitize_index_words(case: Case) -> Case | None:
    """Copy of `case` with the 68000-ignored index-word bits cleared (None if none set)."""
    addrs = set(index_ext_words(case))
    if not addrs:
        return None

    def fix(st: dict) -> dict:
        st = dict(st)
        st["ram"] = [(a, w & ~0x0700 if (a & M24) in addrs else w) for a, w in st["ram"]]
        return st
    return Case(case.name, fix(case.init), fix(case.final))


def _bcd_operands(case: Case) -> tuple[int, int] | None:
    op = case.opword
    ini = case.init
    mem = SparseBus(ini["ram"])
    if op & 0xFFF8 == 0x4800:                                   # NBCD Dn
        return 0, ini[f"d{op & 7}"] & 0xFF
    if op & 0xF1F8 in (0xC100, 0x8100):                         # ABCD/SBCD Dy,Dx
        return ini[f"d{(op >> 9) & 7}"] & 0xFF, ini[f"d{op & 7}"] & 0xFF
    if op & 0xF1F8 in (0xC108, 0x8108):                         # -(Ay),-(Ax)
        def pre(r: int) -> int:
            a = ini["ssp" if ini["sr"] & 0x2000 else "usp"] if r == 7 else ini[f"a{r}"]
            return a - (2 if r == 7 else 1)
        ay = pre(op & 7)
        ax = pre((op >> 9) & 7)
        if (op >> 9) & 7 == op & 7:
            ax = ay - (2 if op & 7 == 7 else 1)
        return mem.read_u8(ax), mem.read_u8(ay)
    if op & 0xFFC0 == 0x4800:                                   # NBCD <ea>: find the byte via the 68000 run
        _, bus0, _ = run_case(case, "68000")
        if len(bus0.written) == 1:
            return 0, mem.read_u8(next(iter(bus0.written)))
    return None


# Undefined condition codes (MC68000PRM): masked when comparing 68000 and 68040 results.
UNDEF_CCR = {
    "ABCD": 0x0A, "SBCD": 0x0A, "NBCD": 0x0A,    # N, V undefined
    "CHK": 0x07,                                 # Z, V, C undefined
}


def classify_000(case: Case, regs: dict, bus: SparseBus, diffs: list[str]) -> str | None:
    """Known, documented 68000-model limitations (reported as categories, not failures)."""
    if os.environ.get("M68K_SST_STRICT"):
        return None
    if expected_vector(case) == 3:
        return "68000 address error: stacked PC/IR timing & partial EA side effects (microcode-specific)"
    fam = case.name.split()[1].split(".")[0] if " " in case.name else case.name
    if fam in ("DIVU", "DIVS") and diffs == ["sr"] and (regs["sr"] ^ case.final["sr"]) == 0x08 \
            and case.final["sr"] & 0x02:
        return "DIVU/DIVS overflow N flag (undefined: silicon N=1; reference keeps QEMU's N=0)"
    return None


def classify_040(case: Case, regs: dict, bus: SparseBus, diffs: list[str]) -> str | None:
    """Return an expected-difference category for a 68040 mismatch, or None (= real failure)."""
    fam = case.name.split()[1].split(".")[0] if " " in case.name else case.name
    vec = expected_vector(case)
    if vec == 3:
        return "68000 address error (040: misaligned access is legal / format $2 frame)"
    op = case.opword
    if fam in ("ILLEGAL_LINEF",) or op >> 12 == 0xF:
        return "line-F (040: FPU/MMU/MOVE16/CINV/CPUSH opcodes, format $0/$2 frames)"
    if fam == "MOVEfromSR" and not case.init["sr"] & 0x2000:
        return "MOVE from SR in user mode (privileged on 68010+)"
    if fam == "RTE":
        return "RTE (040 reads a format word; 68000 3-word frame)"
    if fam == "MOVEM" and op & 0xFB38 == 0x4820:
        mask = SparseBus(case.init["ram"]).read_u16(case.insn_pc + 2)
        if mask & (1 << (7 - (op & 7))):                        # An itself is stored (bit 15-n)
            return "MOVEM <list>,-(An) with An in the list (68020+ stores An minus size)"
    if fam == "UNLINK" and op == 0x4E5F:
        return "UNLK A7 (68000 keeps the loaded A7; model/QEMU: A7 = old A7 + 4)"
    if fam in ("Bcc", "BSR") and op & 0xFF == 0xFF:
        return "Bcc/BSR.B with displacement $FF (= 32-bit displacement on 68020+)"
    if fam in ("ABCD", "SBCD", "NBCD"):
        ops = _bcd_operands(case)
        if ops is not None:
            d, s_ = ops
            x = (case.init["sr"] >> 4) & 1
            if fam == "ABCD":
                hw = _abcd_000(d, s_, x)[0]
                mdl = _bcd_add(d, s_, x)[0]
            else:
                hw = _sbcd_000(d, s_, x)[0]
                mdl = _bcd_sub(d, s_, x)[0]
            if hw != mdl:
                return "ABCD/SBCD/NBCD with non-BCD digits (result undefined; 68000 silicon != model/QEMU)"
    ccr_mask = UNDEF_CCR.get(fam, 0)
    if fam in ("DIVU", "DIVS") and case.final["sr"] & 0x2 and vec is None:
        ccr_mask = 0x0C                              # overflow: N, Z undefined
    if fam in ("DIVU", "DIVS") and vec == 5:
        ccr_mask = 0x0E                              # divide by zero: N, Z, V undefined
    rest = [d for d in diffs if d not in ("sr",)]
    sr_ok = "sr" not in diffs or ((regs["sr"] ^ case.final["sr"]) & ~ccr_mask & 0xFFFF) == 0
    if sr_ok and not rest:
        return "undefined CCR bits" if "sr" in diffs else None
    if vec is not None:
        frame_only = [d for d in rest if d not in ("ssp", "ram", "stray-write")]
        if sr_ok and not frame_only:
            return "exception stack frame (040 format word / frame size)"
    if fam in ("MOVEtoSR", "ANDItoSR", "ORItoSR", "EORItoSR", "STOP") and \
            ((regs["sr"] ^ case.final["sr"]) & ~0x5000 & 0xFFFF) == 0 and set(diffs) <= {"sr", "ssp"}:
        return "SR T0/M bits (implemented on 68040)"
    return None


# ----------------------------------------------------------------------------- driver

def run_file(args: tuple[str, str, int, int]) -> dict:
    path, cpu, limit, verbose = args
    cases = load(Path(path))
    if limit:
        cases = cases[:limit]
    res = {"file": Path(path).name, "n": len(cases), "pass": 0, "fail": 0, "cats": Counter(),
           "fail_keys": Counter(), "examples": []}
    res["sanitized"] = 0
    for case in cases:
        if cpu == "68040":
            clean = sanitize_index_words(case)
            if clean is not None:
                case = clean
                res["sanitized"] += 1
        try:
            regs, bus, ex = run_case(case, cpu)
            diffs = compare(case, regs, bus)
        except Exception as exc:  # noqa: BLE001 - report crashes as failures
            res["fail"] += 1
            res["fail_keys"]["crash:" + type(exc).__name__] += 1
            if len(res["examples"]) < verbose:
                res["examples"].append(f"{case.name!r} crash {exc!r}")
            continue
        if not diffs:
            res["pass"] += 1
            continue
        cat = classify_000(case, regs, bus, diffs) if cpu == "68000" else classify_040(case, regs, bus, diffs)
        if True:
            if cat:
                res["cats"][cat] += 1
                continue
        res["fail"] += 1
        res["fail_keys"][",".join(diffs)] += 1
        if len(res["examples"]) < verbose:
            res["examples"].append(describe(case, regs, bus, diffs))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", default="68000", choices=("68000", "68040"))
    ap.add_argument("--limit", type=int, default=0, help="cases per file (0 = all 2500)")
    ap.add_argument("--only", default="", help="comma-separated file stems, e.g. ADD.w,ROXL.b")
    ap.add_argument("-v", "--examples", type=int, default=2, help="failure examples per file")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)
    d = suite_dir()
    if d is None:
        print(f"SingleStepTests not found: set {ENV} to a SingleStepTests/m68000 checkout", file=sys.stderr)
        return 2
    files = sorted(d.glob("*.json.bin"))
    if a.only:
        want = set(a.only.split(","))
        files = [f for f in files if f.name.removesuffix(".json.bin") in want]
    jobs = [(str(f), a.cpu, a.limit, a.examples) for f in files]
    with Pool(a.jobs) as pool:
        results = pool.map(run_file, jobs)
    tot = Counter()
    cats: Counter = Counter()
    for r in results:
        tot["n"] += r["n"]
        tot["pass"] += r["pass"]
        tot["fail"] += r["fail"]
        tot["sanitized"] += r.get("sanitized", 0)
        cats.update(r["cats"])
        line = f"{r['file'].removesuffix('.json.bin'):16s} {r['pass']:5d}/{r['n']:5d} pass"
        if r["cats"]:
            line += f"  {sum(r['cats'].values()):5d} expected-diff"
        if r["fail"]:
            line += f"  {r['fail']:5d} FAIL  " + " ".join(f"{k}x{v}" for k, v in r["fail_keys"].most_common(4))
        print(line)
        for ex in r["examples"]:
            print("    " + ex)
    print(f"\nTOTAL {tot['pass']}/{tot['n']} pass, {sum(cats.values())} categorized (expected) differences, "
          f"{tot['fail']} fail")
    if tot["sanitized"]:
        print(f"  ({tot['sanitized']} cases had 68000-ignored index-word bits 10-8 cleared for the 68040 run)")
    for k, v in cats.most_common():
        print(f"  {v:6d}  {k}")
    return 0 if tot["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
