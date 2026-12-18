#!/usr/bin/env python3
"""Differential test suite for the Motorola 68000 -> Transmeta Crusoe TM5800 frontend.

Verifies:
  1. Single-instruction and basic-block lowering: `m68k_frontend.Reference` vs
     `m68k_tm5.Native` vs `m68k_tm5.BlockTranslator` (Python `tm5.CPU`).
  2. Big-endian memory (.B/.W/.L at offsets 0..3, 2-byte aligned .L, odd-address
     Address Error traps, and 24-bit original Macintosh address bus masking).
  3. All 12 Motorola 68000 effective addressing modes, including A7 byte +-2 stack
     alignment and source-before-destination MOVE evaluation order.
  4. Exact X/N/Z/V/C flag semantics across .B/.W/.L, ADDX/SUBX/NEGX sticky-Z,
     all 8 shifts/rotates (including cnt=0, 32, 63, ASL V-flag, ROXL/ROXR C=X),
     bit ops, and all 16 condition codes x all 16 (N,Z,V,C) states.
  5. Stack frames, MOVEM (.W sign-extension, reversed -(An) mask), MULU/MULS/
     DIVU/DIVS (overflow & zero-divide rollback), privilege mode & USP/SSP swap.
  6. Four-way differential verification on real guest programs against BOTH
     `qemu-system-tm5 -M tm5-test,daemon=on` (Transmeta Crusoe emulator) AND
     `qemu-system-m68k -M virt -cpu m68000` (independent third-party 68000 oracle),
     plus standalone `TM5T` fixture execution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from m68k_asm import (
    A,
    D,
    M68kAsm,
    SP,
    abs_l,
    abs_w,
    build_prog_crc16_and_bits,
    build_prog_insertion_sort,
    build_prog_mac_quickdraw_and_linea,
    build_prog_multiprec_muldiv,
    build_prog_recursive_fib,
    disp,
    idx,
    imm,
    ind,
    pc_idx,
    pc_rel,
    post,
    pre,
)
from m68k_frontend import (
    MASK32,
    SR_C,
    SR_N,
    SR_S,
    SR_V,
    SR_X,
    SR_Z,
    Reference,
    State,
    run,
    step,
)
from m68k_tm5 import BlockTranslator, Native, _state_to_regs, run_with_qemu_tm5


def _find_qemu_tm5() -> Path | None:
    env = os.environ.get("QEMU_TM5")
    if env and Path(env).is_file():
        return Path(env)
    repo_root = Path(__file__).resolve().parents[1]
    direct = repo_root / "qemu" / "build" / "qemu-system-tm5"
    if direct.is_file():
        return direct
    # If running inside a git worktree, check the shared parent repo's qemu/build
    try:
        common = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parent_repo = (repo_root / common).resolve().parent
        cand = parent_repo / "qemu" / "build" / "qemu-system-tm5"
        if cand.is_file():
            return cand
    except Exception:
        pass
    which = shutil.which("qemu-system-tm5")
    return Path(which) if which else None


def _find_qemu_m68k() -> Path | None:
    env = os.environ.get("QEMU_M68K")
    if env and Path(env).is_file():
        return Path(env)
    which = shutil.which("qemu-system-m68k")
    return Path(which) if which else None


def run_qemu_m68k_oracle(
    qemu_m68k: Path,
    code: bytes,
    *,
    org: int = 0x400,
    ram_size: int = 0x10000,
    ram_dump: tuple[int, int] | None = None,
    vectors: dict[int, int] | None = None,
    extra_blobs: list[tuple[int, bytes]] | None = None,
) -> tuple[list[int], list[int], int, int, bytes]:
    """Run raw big-endian 68000 machine code on `qemu-system-m68k -M virt -cpu m68000` via QMP."""
    img = bytearray(ram_size)
    img[org:org + len(code)] = code
    if extra_blobs:
        for addr, blob in extra_blobs:
            img[addr:addr + len(blob)] = blob
    if vectors:
        for vec, addr in vectors.items():
            struct.pack_into(">I", img, vec * 4, addr)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(img)
        bin_path = f.name
    dump_path = bin_path + ".ram"

    try:
        proc = subprocess.Popen(
            [
                str(qemu_m68k), "-M", "virt", "-cpu", "m68000", "-m", "16M",
                "-device", f"loader,file={bin_path},addr=0x0,force-raw=on",
                "-device", f"loader,addr={hex(org)},cpu-num=0",
                "-display", "none", "-S", "-qmp", "stdio",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def recv() -> dict:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("qemu-system-m68k QMP EOF")
            return json.loads(line)

        def qmp(execute: str, arguments: dict | None = None) -> dict:
            msg: dict = {"execute": execute}
            if arguments is not None:
                msg["arguments"] = arguments
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            while True:
                resp = recv()
                if "return" in resp or "error" in resp:
                    return resp

        recv()  # greeting
        qmp("qmp_capabilities")
        qmp("cont")
        time.sleep(0.08)
        qmp("stop")
        regs_txt = qmp("human-monitor-command", {"command-line": "info registers"})["return"]
        dumped = b""
        if ram_dump is not None:
            raddr, rlen = ram_dump
            qmp("pmemsave", {"val": raddr, "size": rlen, "filename": dump_path})
            dumped = Path(dump_path).read_bytes()
        qmp("quit")
        proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()

        d = [0] * 8
        a = [0] * 8
        for m in re.finditer(r"D(\d) = ([0-9a-fA-F]{8})\s+A(\d) = ([0-9a-fA-F]{8})", regs_txt):
            d[int(m.group(1))] = int(m.group(2), 16)
            a[int(m.group(3))] = int(m.group(4), 16)
        m_pc = re.search(r"PC = ([0-9a-fA-F]{8})\s+SR = ([0-9a-fA-F]{4})", regs_txt)
        assert m_pc is not None, f"failed to parse QEMU registers:\n{regs_txt}"
        pc = int(m_pc.group(1), 16)
        sr = int(m_pc.group(2), 16)
        return d, a, pc, sr, dumped
    finally:
        for path in (bin_path, dump_path):
            if os.path.exists(path):
                os.unlink(path)


def _make_state(
    code: bytes,
    *,
    org: int = 0x400,
    ram_size: int = 0x10000,
    d: dict[int, int] | None = None,
    a: dict[int, int] | None = None,
    sr: int = 0x2700,
    alt_sp: int = 0,
    ram_patch: dict[int, bytes] | None = None,
    addr_mask: int = MASK32,
    dispatch_exceptions: bool = False,
) -> State:
    ram = bytearray(ram_size)
    ram[org:org + len(code)] = code
    if ram_patch:
        for off, blob in ram_patch.items():
            ram[off:off + len(blob)] = blob
    st = State(
        ram=ram,
        pc=org,
        sr=sr,
        alt_sp=alt_sp,
        addr_mask=addr_mask,
        dispatch_exceptions=dispatch_exceptions,
    )
    if d:
        for k, v in d.items():
            st.d[k] = v & MASK32
    if a:
        for k, v in a.items():
            st.a[k] = v & MASK32
    return st


class TestM68kTM5Semantics(unittest.TestCase):
    """Comprehensive instruction, flag, addressing, memory, stack, and rollback differential tests."""

    def _diff_step(self, code: bytes, **kw) -> tuple[State, Native]:
        ref = _make_state(code, **kw)
        nat = ref.clone()
        blk = ref.clone()
        ref_be, nat_be, blk_be = Reference(), Native(), BlockTranslator(max_insns=16)
        ex_r = step(ref, ref_be)
        ex_n = step(nat, nat_be)
        self.assertEqual(ex_n, ex_r)
        self.assertEqual(nat, ref)
        # Also test single-block execution when instruction doesn't immediately trap
        if not ex_r.trap:
            bt_one = BlockTranslator(max_insns=1)
            ex_b = bt_one.step_block(blk)
            self.assertEqual(ex_b, ex_r)
            self.assertEqual(blk, ref)
        return nat, nat_be

    def _diff_run(self, code: bytes, *, budget: int = 5000, **kw) -> tuple[State, BlockTranslator]:
        ref = _make_state(code, **kw)
        nat = ref.clone()
        blk = ref.clone()
        ex_r = run(ref, Reference(), budget=budget)
        ex_n = run(nat, Native(), budget=budget)
        bt = BlockTranslator(max_insns=32)
        ex_b = bt.run_blocks(blk, budget=budget)
        self.assertEqual(ex_n.trap, ex_r.trap)
        self.assertEqual(ex_b.trap, ex_r.trap)
        self.assertEqual(nat, ref)
        self.assertEqual(blk, ref)
        return blk, bt

    def test_big_endian_memory_all_offsets_and_24bit_bus(self):
        # Write bytes, words, 4-byte-aligned longs, and 2-byte-aligned longs (addr & 3 == 2!)
        a = M68kAsm(0x400)
        a.lea(abs_l(0x2000), A(0))
        # Individual big-endian bytes at offsets 0, 1, 2, 3
        a.move("B", imm(0x11), disp(0, 0))
        a.move("B", imm(0x22), disp(1, 0))
        a.move("B", imm(0x33), disp(2, 0))
        a.move("B", imm(0x44), disp(3, 0))
        a.move("L", disp(0, 0), D(0))          # -> 0x11223344
        a.move("W", disp(0, 0), D(1))          # -> 0x00001122
        a.move("W", disp(2, 0), D(2))          # -> 0x00003344
        # Word store at offset 2 preserving bytes 0..1
        a.move("W", imm(0xCAFE), disp(2, 0))
        a.move("L", disp(0, 0), D(3))          # -> 0x1122CAFE
        # Legal 68000 2-byte-aligned .L store & load at 0x2006 (addr & 3 == 2!)
        a.move("L", imm(0xDEADBEEF), disp(6, 0))
        a.move("L", disp(6, 0), D(4))          # -> 0xDEADBEEF
        a.move("W", disp(6, 0), D(5))          # -> 0x0000DEAD
        a.move("W", disp(8, 0), D(6))          # -> 0x0000BEEF
        # Byte store at offset 7 preserving adjacent bytes
        a.move("B", imm(0x55), disp(7, 0))
        a.move("L", disp(6, 0), D(7))          # -> 0xDE55BEEF
        a.stop(0x2700)

        st, bt = self._diff_run(a.assemble())
        self.assertEqual(st.d[0], 0x11223344)
        self.assertEqual(st.d[1], 0x00001122)
        self.assertEqual(st.d[2], 0x00003344)
        self.assertEqual(st.d[3], 0x1122CAFE)
        self.assertEqual(st.d[4], 0xDEADBEEF)
        self.assertEqual(st.d[5], 0x0000DEAD)
        self.assertEqual(st.d[6], 0x0000BEEF)
        self.assertEqual(st.d[7], 0xDE55BEEF)
        self.assertEqual(st.ram[0x2000:0x200A], bytes.fromhex("1122cafe0000de55beef"))
        self.assertEqual(bt.rollbacks, 0)

        # Classic Macintosh 24-bit address bus: upper 8 bits (handle flags!) ignored when addr_mask=0x00FFFFFF
        b = M68kAsm(0x400)
        b.move("L", imm(0x80002000), A(0))     # high byte 0x80 = Mac locked handle flag
        b.move("L", imm(0x01234567), ind(0))
        b.move("L", abs_l(0xFF002000), D(0))   # alias through high byte 0xFF
        b.stop(0x2700)
        st2, _ = self._diff_run(b.assemble(), addr_mask=0x00FFFFFF)
        self.assertEqual(st2.d[0], 0x01234567)
        self.assertEqual(st2.ram[0x2000:0x2004], bytes.fromhex("01234567"))

    def test_odd_address_error_and_speculative_rollback(self):
        # Mid-block odd .W load must roll back speculative block, commit prior instructions,
        # and trap precisely with ("load-address-error", 0x2001)!
        a = M68kAsm(0x400)
        a.moveq(42, D(0))                      # must commit on replay
        a.move("L", D(0), abs_l(0x2000))       # must commit on replay
        a.move("W", abs_l(0x2001), D(1))       # odd address -> Address Error!
        a.moveq(99, D(2))                      # must NEVER execute
        a.stop(0x2700)

        st, bt = self._diff_run(a.assemble())
        self.assertEqual(st.d[0], 42)
        self.assertEqual(st.d[1], 0)
        self.assertEqual(st.d[2], 0)
        self.assertEqual(st.ram[0x2000:0x2004], bytes.fromhex("0000002a"))
        self.assertEqual(st.pc, 0x408)
        self.assertEqual(bt.rollbacks, 1)

        # Mid-block odd .L store must also roll back & preserve RAM!
        b = M68kAsm(0x400)
        b.moveq(7, D(0))
        b.move("L", imm(0x12345678), abs_l(0x2003))
        b.stop(0x2700)
        st2, bt2 = self._diff_run(b.assemble())
        self.assertEqual(st2.d[0], 7)
        self.assertEqual(st2.ram[0x2000:0x2008], bytes(8))
        self.assertEqual(bt2.rollbacks, 1)

    def test_all_12_addressing_modes_and_a7_byte_step(self):
        a = M68kAsm(0x400)
        a.lea(abs_l(0x8000), SP)
        # Mode 7.0 (xxx).W sign-extended positive address 0x2000
        a.move("L", imm(0xAABBCCDD), abs_w(0x2000))
        # Mode 7.1 (xxx).L
        a.move("L", abs_l(0x2000), D(0))
        # Mode 5 (d16,An)
        a.lea(abs_l(0x2004), A(0))
        a.move("L", disp(-4, 0), D(1))         # reads 0x2000 -> 0xAABBCCDD
        # Mode 6 (d8,An,Xn.W) with negative 16-bit index sign extension!
        a.move("L", imm(0x1234FFFC), D(2))     # low word = -4, high word garbage 0x1234
        a.move("L", idx(0, 0, D(2), long_idx=False), D(3))  # A0 + (-4) = 0x2000
        # Mode 6 (d8,An,Xn.L)
        a.move("L", imm(-4 & MASK32), D(4))
        a.move("L", idx(0, 0, D(4), long_idx=True), D(5))   # A0 + (-4) = 0x2000
        # Mode 7.2 (d16,PC) & Mode 7.3 (d8,PC,Xn.W)
        a.move("W", pc_rel("tbl"), D(6))       # reads 0x5678
        a.moveq(2, D(7))
        a.lea(pc_rel("tbl"), A(1))
        # Compute offset from pc_idx ext_pc to tbl+2 using (d8,PC,D7.W)
        # Put a small label right at the pc_idx instruction
        a.move("W", idx(0, 1, D(7), long_idx=False), D(7))  # reads tbl[1] = 0x9ABC
        # Mode 3/4: A7 byte push/pop steps by 2; A2 byte push/pop steps by 1
        a.lea(abs_l(0x2100), A(2))
        a.move("B", imm(0x42), pre(2))         # A2 -> 0x20FF
        a.move("B", imm(0x42), pre(7))         # SP -> 0x7FFE (step by 2!)
        # Source-before-destination MOVE (A3)+, (A3)+
        a.lea(abs_l(0x2200), A(3))
        a.move("W", imm(0xBEEF), ind(3))
        a.move("W", post(3), post(3))          # reads [0x2200], A3->0x2202, writes [0x2202], A3->0x2204
        a.stop(0x2700)
        a.label("tbl")
        a.w16(0x5678)
        a.w16(0x9ABC)

        st, _ = self._diff_run(a.assemble())
        self.assertEqual(st.d[0], 0xAABBCCDD)
        self.assertEqual(st.d[1], 0xAABBCCDD)
        self.assertEqual(st.d[3], 0xAABBCCDD)
        self.assertEqual(st.d[5], 0xAABBCCDD)
        self.assertEqual(st.d[6], 0x00005678)
        self.assertEqual(st.d[7], 0x00009ABC)
        self.assertEqual(st.a[2], 0x20FF)
        self.assertEqual(st.a[7], 0x7FFE)
        self.assertEqual(st.a[3], 0x2204)
        self.assertEqual(st.ram[0x2200:0x2204], bytes.fromhex("beefbeef"))

        # Explicitly test Mode 7.3 (d8,PC,Xn.W) with known offset!
        c = M68kAsm(0x400)
        # Instruction at 0x400 is 4 bytes (ext word at 0x402), data word at 0x408 (offset +6 from 0x402)
        c.move("W", pc_idx(4, D(0), long_idx=False), D(1))  # 0x402 + 4 + D0(=2) = 0x408
        c.stop(0x2700)
        c.w16(0xCAFE)                          # @ 0x408
        st_pc, _ = self._diff_run(c.assemble(), d={0: 2})
        self.assertEqual(st_pc.d[1], 0x0000CAFE)

    def test_arithmetic_flags_partial_regs_and_sticky_z(self):
        # Exhaustive edge values for ADD/SUB/CMP/NEG across .B, .W, .L with X=0 and X=1
        edges = {
            "B": (0x00, 0x01, 0x7F, 0x80, 0xFF, 0x40, 0xC0),
            "W": (0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFF, 0x4000, 0xC000),
            "L": (0x00000000, 0x00000001, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF),
        }
        for sz in ("B", "W", "L"):
            for opname in ("add", "sub", "cmp"):
                a = M68kAsm(0x400)
                getattr(a, opname)(sz, D(1), D(0))
                code = a.assemble()
                for x_init in (0, SR_X):
                    for d0 in edges[sz]:
                        for d1 in edges[sz]:
                            # Seed upper bits of D0 with 0xDEAD0000 to verify partial preservation!
                            self._diff_step(
                                code,
                                d={0: 0xDEAD0000 ^ d0, 1: 0xBEEF0000 ^ d1},
                                sr=0x2700 | x_init,
                            )

        # ADDX / SUBX / NEGX with all (X_in, Z_in) combinations and sticky-Z verification!
        for sz in ("B", "W", "L"):
            for fn in ("addx", "subx"):
                a = M68kAsm(0x400)
                getattr(a, fn)(sz, D(1), D(0))
                code = a.assemble()
                for flags in (0, SR_X, SR_Z, SR_X | SR_Z):
                    for d0, d1 in ((0, 0), (0, 1), (1, 0), (0xFF, 0), (0xFFFF, 0), (MASK32, 0), (0x80, 0x80), (0x80000000, 0x80000000)):
                        self._diff_step(code, d={0: d0, 1: d1}, sr=0x2700 | flags)

            # NEG and NEGX
            for fn in ("neg", "negx"):
                a = M68kAsm(0x400)
                getattr(a, fn)(sz, D(0))
                code = a.assemble()
                for flags in (0, SR_X, SR_Z, SR_X | SR_Z):
                    for d0 in edges[sz]:
                        self._diff_step(code, d={0: 0xCAFE0000 ^ d0}, sr=0x2700 | flags)

    def test_all_8_shifts_rotates_and_bit_ops(self):
        # All 8 shift/rotate ops across .B, .W, .L, register counts (0, 1, 7, 8, 16, 31, 32, 63),
        # immediate counts, and 1-bit memory word shifts!
        shift_names = ("asl", "asr", "lsl", "lsr", "rol", "ror", "roxl", "roxr")
        for sname in shift_names:
            for sz in ("B", "W", "L"):
                a = M68kAsm(0x400)
                getattr(a, sname)(sz, D(1), D(0))
                code = a.assemble()
                for cnt in (0, 1, 2, 7, 8, 15, 16, 31, 32, 63):
                    for val in (0x00000000, 0x00000001, 0x204080FF, 0x80000001, 0x7FFFFFFF, 0xFFFFFFFF):
                        for x_bit in (0, SR_X):
                            self._diff_step(code, d={0: val, 1: cnt}, sr=0x2700 | x_bit)
            # Memory 1-bit shift on 16-bit word
            am = M68kAsm(0x400)
            getattr(am, sname)("W", 1, abs_l(0x2000))
            mcode = am.assemble()
            for wval in (0x0000, 0x0001, 0x4000, 0x8000, 0x8001, 0xFFFF):
                for x_bit in (0, SR_X):
                    self._diff_step(
                        mcode,
                        sr=0x2700 | x_bit,
                        ram_patch={0x2000: struct.pack(">H", wval)},
                    )

        # Bit ops BTST/BCHG/BCLR/BSET (dynamic & static, Dn mod-32 and mem mod-8)
        for bname in ("btst", "bchg", "bclr", "bset"):
            a1 = M68kAsm(0x400)
            getattr(a1, bname)(D(1), D(0))
            a2 = M68kAsm(0x400)
            getattr(a2, bname)(D(1), abs_l(0x2000))
            for bit in (0, 3, 7, 8, 31, 35):
                self._diff_step(a1.assemble(), d={0: 0xA55A00FF, 1: bit}, sr=0x271B)
                self._diff_step(a2.assemble(), d={1: bit}, sr=0x271B, ram_patch={0x2000: b"\xA5"})

    def test_all_16_conditions_scc_bcc_dbcc(self):
        conds = ("T", "F", "HI", "LS", "CC", "CS", "NE", "EQ", "VC", "VS", "PL", "MI", "GE", "LT", "GT", "LE")
        for cc_name in conds:
            a_scc = M68kAsm(0x400)
            a_scc.scc(cc_name, D(0))
            code_scc = a_scc.assemble()

            a_db = M68kAsm(0x400)
            a_db.dbcc(cc_name, D(0), -4)
            code_db = a_db.assemble()

            code_bcc = None
            if cc_name not in ("T", "F"):
                a_bcc = M68kAsm(0x400)
                a_bcc.bcc(cc_name, 16)
                code_bcc = a_bcc.assemble()

            # Sweep ALL 16 combinations of (N, Z, V, C)!
            for nzvc in range(16):
                sr = 0x2700 | nzvc
                self._diff_step(code_scc, d={0: 0x12345600}, sr=sr)
                for cnt in (0, 1, 0xFFFF):
                    self._diff_step(code_db, d={0: 0xABCD0000 | cnt}, sr=sr)
                if code_bcc is not None:
                    self._diff_step(code_bcc, sr=sr)

    def test_mul_div_edge_cases_and_zero_divide_rollback(self):
        rand = random.Random(68000)
        # MULU & MULS
        for opname in ("mulu", "muls"):
            a = M68kAsm(0x400)
            getattr(a, opname)(D(1), D(0))
            code = a.assemble()
            for x in (0, 1, 0x7FFF, 0x8000, 0xFFFF, 0x1234):
                for y in (0, 1, 0x7FFF, 0x8000, 0xFFFF, 0xFFFE):
                    self._diff_step(code, d={0: 0xCAFE0000 | x, 1: y}, sr=0x2710)

        # DIVU & DIVS (normal, negative, overflow, and randomized)
        for opname in ("divu", "divs"):
            a = M68kAsm(0x400)
            getattr(a, opname)(D(1), D(0))
            code = a.assemble()
            pairs = [
                (0, 1), (100000, 300), (0x00020000, 1), (0x00010000, 1),
                (0x80000000, 0xFFFF), (0x80000000, 0x8000), (0xFFFF0000, 0x0002),
                (-100000 & MASK32, 300), (100000, -300 & 0xFFFF), (-100000 & MASK32, -300 & 0xFFFF),
            ]
            for _ in range(16):
                pairs.append((rand.getrandbits(32), rand.randint(1, 0xFFFF)))
            for num, den in pairs:
                self._diff_step(code, d={0: num, 1: den}, sr=0x2710)

        # Mid-block Zero Divide triggers speculative rollback & precise trap!
        z = M68kAsm(0x400)
        z.moveq(55, D(2))
        z.moveq(0, D(1))
        z.divu(D(1), D(0))                     # Zero Divide!
        z.moveq(99, D(3))
        z.stop(0x2700)
        st, bt = self._diff_run(z.assemble(), d={0: 100})
        self.assertEqual(st.d[2], 55)
        self.assertEqual(st.d[3], 0)
        self.assertEqual(bt.rollbacks, 1)

    def test_movem_word_signext_and_privilege_violation(self):
        # MOVEM.W mem->reg MUST sign-extend every 16-bit word into both Dn and An!
        a = M68kAsm(0x400)
        a.lea(abs_l(0x8000), SP)
        a.lea(abs_l(0x2000), A(0))
        a.movem_from_mem("W", post(0), [D(0), D(1), A(2), A(3)])
        a.movem_to_mem("W", [D(0), D(1), A(2), A(3)], pre(7))
        a.stop(0x2700)
        patch = {0x2000: struct.pack(">4H", 0x8001, 0x7FFE, 0xFFFF, 0x0004)}
        st, _ = self._diff_run(a.assemble(), ram_patch=patch)
        self.assertEqual(st.d[0], 0xFFFF8001)
        self.assertEqual(st.d[1], 0x00007FFE)
        self.assertEqual(st.a[2], 0xFFFFFFFF)
        self.assertEqual(st.a[3], 0x00000004)
        self.assertEqual(st.a[7], 0x7FF8)
        self.assertEqual(st.ram[0x7FF8:0x8000], patch[0x2000])

        # Privilege violation in User Mode (SR.S == 0): MOVE to SR must roll back & trap!
        u = M68kAsm(0x400)
        u.moveq(11, D(0))
        u.move_to_sr(imm(0x2700))              # privileged -> Privilege Violation!
        u.moveq(22, D(1))
        st_u, bt_u = self._diff_run(u.assemble(), sr=0x0000)
        self.assertEqual(st_u.d[0], 11)
        self.assertEqual(st_u.d[1], 0)
        self.assertFalse(st_u.supervisor())
        self.assertEqual(bt_u.rollbacks, 1)


class TestM68kFourWayQEMUVerification(unittest.TestCase):
    """Four-way verification: Reference vs tm5.py vs qemu-system-tm5 vs qemu-system-m68k!"""

    def _build_flag_shift_div_stress(self, org: int = 0x400) -> bytes:
        a = M68kAsm(org)
        a.lea(abs_l(0x8000), SP)
        # DIVU overflow with X=1
        a.move("L", imm(0x00020000), D(0))
        a.move_to_ccr(imm(0x10))
        a.divu(imm(1), D(0))
        a.move_from_sr(abs_l(0x2500))
        # DIVS overflow with X=0
        a.move("L", imm(0x00010000), D(1))
        a.move_to_ccr(imm(0x00))
        a.divs(imm(1), D(1))
        a.move_from_sr(abs_l(0x2502))
        # ROXL cnt=0 with X=1 -> C=1, X=1
        a.move("L", imm(0x12345678), D(2))
        a.moveq(0, D(3))
        a.move_to_ccr(imm(0x10))
        a.roxl("L", D(3), D(2))
        a.move_from_sr(abs_l(0x2504))
        # ASL.B #2 of 0x20 -> 0x80, V=1, N=1
        a.move("L", imm(0xAAAA0020), D(4))
        a.asl("B", 2, D(4))
        a.move_from_sr(abs_l(0x2506))
        # ROXR.W #3 of 0x8001 with X=1
        a.move("L", imm(0xBBBB8001), D(5))
        a.move_to_ccr(imm(0x10))
        a.roxr("W", 3, D(5))
        a.move_from_sr(abs_l(0x2508))
        # CMPM.B (A1)+, (A0)+ and EXG
        a.lea(abs_l(0x2500), A(0))
        a.lea(abs_l(0x2502), A(1))
        a.cmpm("B", post(1), post(0))
        a.move_from_sr(abs_l(0x250A))
        a.exg(D(4), D(5))
        # EXT.W + EXT.L + RTR
        a.move("L", imm(0x12345680), D(6))
        a.ext("W", D(6))
        a.ext("L", D(6))
        a.pea(pc_rel("after_rtr"))
        a.move("W", imm(0x0015), pre(7))       # X=1, Z=1, C=1
        a.rtr()
        a.label("after_rtr")
        a.move_from_sr(abs_l(0x250C))
        a.stop(0x2700)
        return a.assemble()

    def test_four_way_real_programs(self):
        qemu_tm5 = _find_qemu_tm5()
        qemu_m68k = _find_qemu_m68k()

        cases = [
            ("recursive_fib_12", build_prog_recursive_fib(), (0x2000, 4), False, None, None),
            ("insertion_sort", build_prog_insertion_sort(), (0x2100, 40), False, None, None),
            ("crc16_and_bits", build_prog_crc16_and_bits(), (0x2200, 8), False, None, None),
            ("multiprec_muldiv", build_prog_multiprec_muldiv(), (0x2300, 16), False, None, None),
            ("flag_shift_div_stress", self._build_flag_shift_div_stress(), (0x2500, 14), False, None, None),
            (
                "mac_quickdraw_linea",
                build_prog_mac_quickdraw_and_linea(),
                (0x3000, 16),
                True,
                {32: 0x800},
                [(0x800, struct.pack(">HH", 0x4E72, 0x2700))],
            ),
        ]

        for name, code, (raddr, rlen), disp_exc, vectors, extra_blobs in cases:
            with self.subTest(program=name):
                ram_patch: dict[int, bytes] = {}
                if extra_blobs:
                    for addr, blob in extra_blobs:
                        ram_patch[addr] = blob
                if vectors:
                    for vec, addr in vectors.items():
                        ram_patch[vec * 4] = struct.pack(">I", addr)

                # 1. Reference interpreter
                s_ref = _make_state(code, ram_patch=ram_patch, dispatch_exceptions=disp_exc)
                ex_ref = run(s_ref, Reference(), budget=50000)
                self.assertEqual(ex_ref.trap, ("stop", 0x2700))

                # 2. BlockTranslator on Python tm5.CPU
                s_py = _make_state(code, ram_patch=ram_patch, dispatch_exceptions=disp_exc)
                bt_py = BlockTranslator(max_insns=32)
                ex_py = bt_py.run_blocks(s_py, budget=50000)
                self.assertEqual(ex_py.trap, ex_ref.trap)
                self.assertEqual(s_py, s_ref)
                self.assertGreater(bt_py.native_bundles, 0)

                # 3. BlockTranslator on real qemu-system-tm5 (Transmeta Crusoe!)
                if qemu_tm5 is not None:
                    s_tm5 = _make_state(code, ram_patch=ram_patch, dispatch_exceptions=disp_exc)
                    ex_tm5, bt_tm5 = run_with_qemu_tm5(s_tm5, qemu_tm5, budget=50000)
                    self.assertEqual(ex_tm5.trap, ex_ref.trap)
                    self.assertEqual(s_tm5, s_ref)
                    self.assertEqual(bt_tm5.native_bundles, bt_py.native_bundles)

                # 4. Independent third-party oracle: real qemu-system-m68k -cpu m68000!
                if qemu_m68k is not None:
                    qd, qa, qpc, qsr, qram = run_qemu_m68k_oracle(
                        qemu_m68k,
                        code,
                        ram_dump=(raddr, rlen),
                        vectors=vectors,
                        extra_blobs=extra_blobs,
                    )
                    self.assertEqual(s_ref.d, qd, f"{name} D regs mismatch vs qemu-system-m68k")
                    self.assertEqual(s_ref.a, qa, f"{name} A regs mismatch vs qemu-system-m68k")
                    self.assertEqual(s_ref.pc, qpc, f"{name} PC mismatch vs qemu-system-m68k")
                    self.assertEqual(s_ref.sr, qsr, f"{name} SR mismatch vs qemu-system-m68k")
                    self.assertEqual(bytes(s_ref.ram[raddr:raddr + rlen]), qram, f"{name} RAM mismatch vs qemu-system-m68k")

    def test_standalone_tm5t_fixture_export(self):
        """Export a compiled 68000 basic block as a standalone TM5T fixture and run it on qemu-system-tm5."""
        qemu_tm5 = _find_qemu_tm5()
        if qemu_tm5 is None:
            self.skipTest("qemu-system-tm5 not found")

        a = M68kAsm(0x400)
        a.moveq(21, D(0))
        a.add("L", D(0), D(0))                 # D0 = 42
        a.move("L", D(0), abs_l(0x2000))       # big-endian 0x0000002A @ 0x2000
        a.stop(0x2700)
        st = _make_state(a.assemble())
        bt = BlockTranslator(max_insns=16)
        blk = bt.compile_block(st, 0x400)
        assert blk is not None

        fixture = blk.program.to_tm5t_fixture(
            start=0,
            regs=_state_to_regs(st),
            ram=(0, bytes(st.ram)),
            budget=4096,
        )
        with tempfile.NamedTemporaryFile(suffix=".tm5t", delete=False) as f:
            f.write(fixture)
            fpath = f.name
        try:
            out = subprocess.check_output(
                [str(qemu_tm5), "-M", "tm5-test", "-kernel", fpath, "-accel", "tcg", "-nodefaults", "-display", "none"],
                text=True,
                stderr=subprocess.PIPE,
                timeout=10,
            )
            res = json.loads(out)
            self.assertEqual(res["stop"], "boundary")
            self.assertEqual(res["regs"]["1"], 42)  # r1 = M68000 D0!
            self.assertEqual(res["regs"]["20"], 3)  # r20 = 3 retired 68000 instructions!
            self.assertGreater(res["bundles"], 0)
            # Also verify big-endian RAM byte output in standalone TM5T JSON!
            if "ram" in res:
                ram_out = bytes.fromhex(res["ram"])
                self.assertEqual(ram_out[0x2000:0x2004], bytes.fromhex("0000002a"))
        finally:
            os.unlink(fpath)


if __name__ == "__main__":
    unittest.main()
