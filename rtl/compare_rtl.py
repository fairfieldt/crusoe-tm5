#!/usr/bin/env python3
"""Compare the Verilator RTL tm5_core against the Python tm5.py reference model.

Exercises the exact TM5T fixture suite from runners/compare.py:
  - 17 synthetic native bundle tests
  - 14 Gate-2 RV32I native microprograms
  - 8 real Sony VAIO flash/CMS tests (when --evidence is provided):
      4 ROM copy/checksum loops, 1 CMS entry check, 3 SHA-1 compression runs
Plus hardware-specific RTL tests (1-cycle shadow RF + GSB rollback, GSB coalescing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tm5"))
sys.path.insert(0, str(ROOT / "runners"))

from cms_frontend import baseline
from compare import fixture, reference
from rv32_frontend import State, run as run_guest
from rv32_tm5 import Native, Program, imm, rr
from tm5 import NOP


def flash_payload(flash: bytes) -> bytes:
    from tm5_boot import Board
    cms = Board(flash).cms
    return cms[0x11ADD0 - 0x8E000:0x11ADD0 - 0x8E000 + 32]


def run_suite(sim_bin: Path, scratch: Path, evidence: str | None,
              skip_rollback: bool = False) -> int:
    binary = scratch / "fixture.bin"
    passed: list[str] = []
    total_bundles = 0
    total_cycles = 0

    def check(name: str, code: bytes, *, start: int = 0, entry: int | None = None,
              stop: int | None = None, regs: dict[int, int] | None = None,
              rom: tuple[int, bytes] = (0, b""), ram: tuple[int, bytes] = (0, b""),
              budget: int = 20000):
        nonlocal total_bundles, total_cycles
        args = (start, code, entry if entry is not None else start,
                stop if stop is not None else start + len(code),
                regs or {}, rom, ram, budget)
        expected = reference(*args)
        binary.write_bytes(fixture(*args))
        proc = subprocess.run([str(sim_bin), str(binary), "--stats"],
                              capture_output=True, timeout=30, text=True)
        rc = 0 if expected["stop"] == "boundary" else 2
        if proc.returncode != rc:
            raise AssertionError((name, f"rc={proc.returncode} expected={rc}",
                                  proc.stderr[:400], proc.stdout[:400]))
        actual = json.loads(proc.stdout)
        if actual != expected:
            diff = {k: [str(v)[:160], str(actual.get(k))[:160]]
                    for k, v in expected.items() if v != actual.get(k)}
            raise AssertionError((name, diff))
        cycles = 0
        for tok in proc.stderr.split():
            if tok.startswith("cycles="):
                cycles = int(tok.split("=")[1])
        total_bundles += actual["bundles"]
        total_cycles += cycles
        cpb = f"{cycles / actual['bundles']:.2f}" if actual["bundles"] else "-"
        passed.append(name)
        print(f"{name:22s} {actual['bundles']:6d} bundles  {cycles:6d} cyc  "
              f"cpb={cpb:>4s}  {actual['stop']:22s} pc={actual['pc']:#x}")
        return actual

    def pair(a: int, b: int) -> bytes:
        return struct.pack("<2I", a, b)

    def alu(atom: int, literal: int = NOP) -> bytes:
        return pair(literal, atom | 0xC0000000)

    def load_long(d: int, v: int) -> bytes:
        return alu(imm(0x183, d, 63, 0), v)

    # 1. Hardware 1-cycle rollback & GSB flush self-test
    if not skip_rollback:
        rb = subprocess.run([str(sim_bin), "--test-rollback"],
                            capture_output=True, timeout=10, text=True)
        if rb.returncode != 0:
            raise AssertionError(("rollback-selftest", rb.stderr, rb.stdout))
        print(rb.stdout.strip())
        passed.append("rtl-rollback-selftest")

    # 2. All 17 synthetic cases from runners/compare.py
    check("first", alu(imm(0x103, 0, 63, 7)))
    check("xor-self", alu(rr(0x118, 40, 40, 40)))
    check("xor-two", alu(rr(0x118, 0, 1, 2)), regs={1: 0xDEADBEEF, 2: 0x12345678})
    check("parallel", alu(imm(0x103, 1, 0, -8), imm(0x103, 0, 0, 4)), regs={0: 8})
    check("wide", load_long(0, 0x80000000) + load_long(1, 0xFFFFFFFF) +
          b"".join(alu(rr(op, 2, 0, 1)) for op in (0x100, 0x120, 0x130, 0x138, 0x170)) +
          b"".join(alu(imm(op, 3, 0, 7)) for op in (0x103, 0x123, 0x13B, 0x163, 0x173,
                                                     0x093, 0x09B)) +
          alu(imm(0x1BB, 4, 63, 0), 0x80808080) + alu(imm(0x1A3, 5, 4, 0), 0xFF) +
          alu(imm(0x1F3, 62, 0, 0), 1))
    check("link-return", pair(0x82000002, 0xF4B00000) + pair(0x80000003, 0xF4B00000)
          + pair(0, 0xF4B00000))
    check("memory", pair(NOP, 0x20000000 | rr(0x44, 28, 1, 63)) +
          pair(NOP, 0xA0000000 | rr(0x50, 2, 20, 63)), regs={1: 0xDEADBEEF},
          ram=(0, bytes(4)))
    check("unknown", alu(0x1FF00000))
    check("unknown-slot", pair(0xFFFFFFFF, imm(0x103, 0, 63, 1) | 0xC0000000))
    check("unaligned", pair(NOP, 0xA0000000 | rr(0x50, 1, 4, 0)), regs={0: 1})
    check("overlap", alu(imm(0x103, 0, 63, 1), imm(0x103, 0, 63, 2)))
    check("unseeded", alu(imm(0x103, 0, 1, 7)))
    check("unmapped", pair(NOP, 0xA0000000 | rr(0x44, 28, 63, 63)))
    check("unsupported-csr", alu(NOP, 0x5600F603))
    check("budget", pair(0x80000000, 0xF4B00000), budget=5)
    check("prior-flags", alu(rr(0x170, 62, 0, 0)) +
          pair(0xA8000003, 0xE0000000 | imm(0x173, 62, 0, 1)) +
          alu(0x1FF00000), regs={0: 2})
    check("truncated", pair(0, NOP))

    # Extra GSB coalescing + multi-store drain check (matches tm5.py dict semantics)
    check("gsb-coalesce-drain",
          pair(NOP, 0x20000000 | rr(0x44, 28, 1, 63)) +          # spec store RAM[0] = r1
          pair(NOP, 0x20000000 | rr(0x44, 28, 2, 63)) +          # overwrite RAM[0] = r2
          pair(NOP, 0x20000000 | rr(0x44, 28, 3, 4)) +           # spec store RAM[4] = r3
          pair(NOP, 0x20000000 | rr(0x50, 5, 20, 63)) +          # forward load r5 = RAM[0]
          pair(NOP, 0xA0000000 | rr(0x50, 6, 20, 4)),            # commit + forward load r6 = RAM[4]
          regs={1: 0x11111111, 2: 0x22222222, 3: 0x33333333, 4: 4},
          ram=(0, bytes(8)))

    # 3. All 14 Gate-2 RV32I differential microprograms
    guest = struct.pack("<7I", 0x00300093, 0x00110133, 0xFFF08093, 0xFE009CE3,
                        0x04000093, 0x0020A023, 0x0010A183)
    state = State(bytearray(guest).ljust(128, b"\0"))
    execute = Program.execute
    launches = 0

    def differential(program, registers, histogram, trace, *, data=None, budget=None):
        nonlocal launches
        launches += 1
        program.finalize(0)
        check(f"rv32-{launches:02d}", bytes(program.code), regs=registers,
              ram=(0, bytes(data) if data is not None else b""),
              budget=budget or 4096)
        return execute(program, registers, histogram, trace, data=data, budget=budget)

    with patch.object(Program, "execute", differential):
        result = run_guest(state, Native(), budget=20)
    if (result.trap != ("load-misaligned", 65) or state.retired != 12
            or state.ram[64:68] != bytes.fromhex("06000000") or launches != 14):
        raise AssertionError(("RV32I differential run", launches, result))

    # 4. All 8 real Sony VAIO flash/CMS tests (if evidence directory supplied)
    if evidence:
        flash = baseline(Path(evidence))
        code = flash[0x722CC:0x7232C]
        for start, end, dst in ((0x73A6C, 0x74298, 0x519C4), (0x7429C, 0x79168, 0x521F4)):
            for bad in (False, True):
                source = bytearray(flash[start:end + 4])
                source[0] ^= int(bad)
                src = 0xFFF80000 + start
                name = f"sony-{start:x}" + ("-bad" if bad else "")
                res = check(name, code, start=0x50678, stop=0x506C0 if bad else 0x506D8,
                            regs={40: src, 41: src + len(source) - 4, 42: dst},
                            rom=(src, bytes(source)), ram=(dst, bytes(end - start)))
                if res["stop"] != "boundary" or bytes.fromhex(res["ram"]) != source[:-4]:
                    raise AssertionError(name)
        check("sony-cms-entry", flash_payload(flash), start=0x11ADD0)
        from tm5_boot import Board, compressor_case
        cms = Board(flash).cms
        for msg in (b"", b"abc", bytes(range(55))):
            code = pair(0x82000000 | (0xAE420 >> 3), 0xF4B00000)
            code += bytes(8) + cms[0xAE420 - 0x8E000:0xAE690 - 0x8E000]
            res = check(f"sony-sha1-{len(msg)}", code, start=0xAE410,
                        stop=0xAE418, regs={40: 0x60000, 41: 0x60020},
                        ram=(0x60000, compressor_case(msg)))
            words = struct.unpack_from("<5I", bytes.fromhex(res["ram"]))
            if struct.pack(">5I", *words) != hashlib.sha1(msg).digest():
                raise AssertionError("native SHA-1 digest")

    avg_cpb = total_cycles / total_bundles if total_bundles else 0.0
    print(f"\nALL {len(passed)} RTL DIFFERENTIAL TESTS PASSED "
          f"({total_bundles} bundles, {total_cycles} cycles, avg {avg_cpb:.2f} cycles/bundle)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sim", nargs="?",
                    default=str(ROOT / "build" / "tm5-rtl" / "tm5-rtl-sim"),
                    help="Path to compiled Verilator tm5-rtl-sim binary")
    ap.add_argument("--evidence", default=None,
                    help="Path to Sony VAIO flash evidence directory")
    ap.add_argument("--skip-rollback", action="store_true",
                    help="Skip --test-rollback (used for AXI SoC simulator)")
    args = ap.parse_args()
    sim_bin = Path(args.sim)
    if not sim_bin.is_file():
        print(f"error: simulator not found at {sim_bin} (run rtl/build.sh first)",
              file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="tm5-rtl-") as tmp:
        return run_suite(sim_bin, Path(tmp), args.evidence, args.skip_rollback)


if __name__ == "__main__":
    raise SystemExit(main())
