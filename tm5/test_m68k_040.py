"""68040 CPU model tests: differential vs `qemu-system-m68k -M virt -cpu m68040`,
gcc -m68040 C workloads, and unit tests for frames/RTE, MMU, and FPU traps.

Programs are assembled at test time with `m68k-elf-as -m68040` (no committed
binaries).  Tests skip gracefully if the cross tools or QEMU are missing.

Run:  PYTHONPATH=tm5 python3 -m unittest -v test_m68k_040
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import m68k_040
from m68k_frontend import BusError, Reference, State, run, step

QEMU = os.environ.get("QEMU_M68K") or shutil.which("qemu-system-m68k")
AS = shutil.which("m68k-elf-as")
LD = shutil.which("m68k-elf-ld")
OBJCOPY = shutil.which("m68k-elf-objcopy")
NM = shutil.which("m68k-elf-nm")
GCC = shutil.which("m68k-elf-gcc")
HAVE_BINUTILS = all((AS, LD, OBJCOPY, NM))

ORG = 0x1000
LOG = 0x40000          # snapshot log area
LOG_LEN = 0x30000
STACK = 0x3F000


# ---------------------------------------------------------------------------
# Toolchain / oracle helpers
# ---------------------------------------------------------------------------


def assemble(src: str, org: int = ORG, objs=()) -> tuple[bytes, dict[str, int]]:
    d = tempfile.mkdtemp()
    try:
        Path(d, "a.s").write_text(src)
        subprocess.run([AS, "-m68040", "-o", f"{d}/a.o", f"{d}/a.s"], check=True, capture_output=True, text=True)
        subprocess.run([LD, "-Ttext", hex(org), "-e", hex(org), "-o", f"{d}/a.elf", f"{d}/a.o", *objs],
                       check=True, capture_output=True, text=True)
        return _flatten(d, org)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"assembly failed:\n{e.stderr}") from None
    finally:
        shutil.rmtree(d)


def compile_c(csrc: str, asm_start: str, org: int = ORG) -> tuple[bytes, dict[str, int]]:
    d = tempfile.mkdtemp()
    try:
        Path(d, "w.c").write_text(csrc)
        Path(d, "s.s").write_text(asm_start)
        subprocess.run([GCC, "-m68040", "-O2", "-ffreestanding", "-nostdlib", "-fno-builtin", "-c",
                        "-o", f"{d}/w.o", f"{d}/w.c"], check=True, capture_output=True, text=True)
        subprocess.run([AS, "-m68040", "-o", f"{d}/s.o", f"{d}/s.s"], check=True, capture_output=True, text=True)
        libgcc = subprocess.run([GCC, "-m68040", "-print-libgcc-file-name"], check=True, capture_output=True,
                                text=True).stdout.strip()
        subprocess.run([LD, "-Ttext", hex(org), "-e", hex(org), "-o", f"{d}/a.elf", f"{d}/s.o", f"{d}/w.o", libgcc],
                       check=True, capture_output=True, text=True)
        return _flatten(d, org)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"compile failed:\n{e.stderr}") from None
    finally:
        shutil.rmtree(d)


def _flatten(d: str, org: int) -> tuple[bytes, dict[str, int]]:
    subprocess.run([OBJCOPY, "-O", "binary", f"{d}/a.elf", f"{d}/a.bin"], check=True)
    nm = subprocess.run([NM, f"{d}/a.elf"], check=True, capture_output=True, text=True).stdout
    syms = {}
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)
    return Path(d, "a.bin").read_bytes(), syms


def parse_qemu_regs(txt: str) -> dict:
    r: dict = {"d": [0] * 8, "a": [0] * 8, "fp": [0] * 8}
    for mm in re.finditer(r"D(\d) = ([0-9a-fA-F]{8})\s+A(\d) = ([0-9a-fA-F]{8})\s+F(\d) = ([0-9a-fA-F]{4}) "
                          r"([0-9a-fA-F]{16})", txt):
        r["d"][int(mm.group(1))] = int(mm.group(2), 16)
        r["a"][int(mm.group(3))] = int(mm.group(4), 16)
        r["fp"][int(mm.group(5))] = (int(mm.group(6), 16) << 64) | int(mm.group(7), 16)
    mm = re.search(r"PC = ([0-9a-fA-F]{8})\s+SR = ([0-9a-fA-F]{4})", txt)
    r["pc"], r["sr"] = int(mm.group(1), 16), int(mm.group(2), 16)
    r["fpsr"] = int(re.search(r"FPSR = ([0-9a-fA-F]{8})", txt).group(1), 16)
    r["fpcr"] = int(re.search(r"FPCR =\s+([0-9a-fA-F]{4})", txt).group(1), 16)
    mm = re.search(r"A7\(MSP\) = ([0-9a-fA-F]{8})\s+(?:->)?A7\(USP\) = ([0-9a-fA-F]{8})\s+(?:->)?A7\(ISP\) = "
                   r"([0-9a-fA-F]{8})", txt)
    r["msp"], r["usp"], r["isp"] = (int(mm.group(k), 16) for k in (1, 2, 3))
    r["vbr"] = int(re.search(r"VBR = 0x([0-9a-fA-F]+)", txt).group(1), 16)
    r["mmusr"] = int(re.search(r"MMUSR ([0-9a-fA-F]{8})", txt).group(1), 16)
    return r


def run_qemu(blobs, start_pc: int, done_pc: int, dumps=(), timeout: float = 20.0):
    """Run raw code on qemu-system-m68k -M virt -cpu m68040 until PC == done_pc."""
    d = tempfile.mkdtemp()
    procs = []
    try:
        args = [QEMU, "-M", "virt", "-cpu", "m68040", "-m", "16M", "-display", "none", "-S", "-qmp", "stdio"]
        for k, (addr, blob) in enumerate(blobs):
            fn = f"{d}/b{k}.bin"
            Path(fn).write_bytes(blob)
            args += ["-device", f"loader,file={fn},addr={hex(addr)},force-raw=on"]
        args += ["-device", f"loader,addr={hex(start_pc)},cpu-num=0"]
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        procs.append(p)

        def recv():
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("qemu EOF: " + p.stderr.read())
            return json.loads(line)

        def qmp(cmd, arguments=None):
            msg = {"execute": cmd}
            if arguments is not None:
                msg["arguments"] = arguments
            p.stdin.write(json.dumps(msg) + "\n")
            p.stdin.flush()
            while True:
                resp = recv()
                if "return" in resp or "error" in resp:
                    return resp

        recv()
        qmp("qmp_capabilities")
        qmp("cont")
        t0 = time.time()
        while True:
            time.sleep(0.03)
            qmp("stop")
            txt = qmp("human-monitor-command", {"command-line": "info registers"})["return"]
            pc = int(re.search(r"PC = ([0-9a-fA-F]{8})", txt).group(1), 16)
            if pc == done_pc:
                break
            if time.time() - t0 > timeout:
                raise RuntimeError(f"qemu did not reach done (pc={pc:#x})")
            qmp("cont")
        mem = {}
        for addr, ln in dumps:
            fn = f"{d}/dump_{addr:x}"
            qmp("pmemsave", {"val": addr, "size": ln, "filename": fn})
            mem[addr] = Path(fn).read_bytes()
        qmp("quit")
        p.wait(timeout=5)
        return parse_qemu_regs(txt), mem
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
            for s in (p.stdin, p.stdout, p.stderr):
                if not s.closed:
                    s.close()
        shutil.rmtree(d)


def make_state(blobs, pc: int, ram_size: int = 0x100000, **kw) -> State:
    st = State(ram=bytearray(ram_size), pc=pc, cpu_model="68040", dispatch_exceptions=True, **kw)
    for addr, blob in blobs:
        st.ram[addr:addr + len(blob)] = blob
    return st


def run_model(blobs, start_pc: int, done_pc: int, budget: int = 5_000_000, **kw) -> State:
    st = make_state(blobs, start_pc, **kw)
    e = m68k_040.engine(st)
    n = 0
    while st.pc != done_pc:
        k, ex = e.run(1)
        n += 1
        if ex is not None:
            raise AssertionError(f"model stopped: {ex} at pc={st.pc:#x}")
        if n > budget:
            raise AssertionError("model budget exhausted")
    return st


PRELUDE = f"""
    .text
    .globl _start
_start:
    lea {STACK:#x},%sp
    lea {LOG:#x},%a6
    bra.w main
    .macro SNAP
    movem.l %d0-%d7/%a0-%a5,(%a6)
    lea 56(%a6),%a6
    move.w %sr,(%a6)+
    .endm
"""
EPILOGUE = """
done:
    bra.s done
"""


@unittest.skipUnless(QEMU and HAVE_BINUTILS, "needs qemu-system-m68k and m68k-elf binutils")
class DiffBase(unittest.TestCase):
    maxDiff = 4000

    def diff(self, body: str, *, extra_blobs=(), dumps=(), log_len: int = LOG_LEN, fp: bool = False,
             check_regs: bool = True, data: str = ""):
        src = PRELUDE + "main:\n" + body + EPILOGUE + data
        code, syms = assemble(src)
        blobs = [(ORG, code), *extra_blobs]
        dumps = [(LOG, log_len), *dumps]
        q, qmem = run_qemu(blobs, ORG, syms["done"], dumps)
        st = run_model(blobs, ORG, syms["done"])
        mlog = bytes(st.ram[LOG:LOG + log_len])
        qlog = qmem[LOG]
        if mlog != qlog:
            for off in range(0, log_len, 58):
                if mlog[off:off + 58] != qlog[off:off + 58]:
                    regs = lambda b: [hex(x) for x in struct.unpack(">14I", b[:56])] + [hex(struct.unpack(">H", b[56:58])[0])]
                    self.fail(f"snapshot #{off // 58} differs\n model: {regs(mlog[off:off + 58])}\n qemu : "
                              f"{regs(qlog[off:off + 58])}")
        for addr, ln in dumps[1:]:
            self.assertEqual(bytes(st.ram[addr:addr + ln]).hex(), qmem[addr].hex(), f"memory @{addr:#x}")
        if check_regs:
            self.assertEqual([hex(x) for x in st.d], [hex(x) for x in q["d"]], "D regs")
            self.assertEqual([hex(x) for x in st.a], [hex(x) for x in q["a"]], "A regs")
            self.assertEqual(hex(st.sr), hex(q["sr"]), "SR")
        if fp:
            self.assertEqual([hex(x) for x in st.fp], [hex(x) for x in q["fp"]], "FP regs")
            self.assertEqual(hex(st.fpsr), hex(q["fpsr"]), "FPSR")
            self.assertEqual(hex(st.fpcr), hex(q["fpcr"]), "FPCR")
        return st, q, syms


VALS = [0, 1, 2, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000,
        0xFFFFFFFF, 0x12345678, 0xFEDCBA98, 0x00FF00FF, 0x80008000]


def _pairs(n: int, seed: int):
    rnd = random.Random(seed)
    out = [(a, b) for a in VALS[::3] for b in VALS[1::4]]
    while len(out) < n:
        out.append((rnd.choice(VALS + [rnd.getrandbits(32)]), rnd.choice(VALS + [rnd.getrandbits(32)])))
    return out[:n]


class TestIntegerDiff(DiffBase):
    def test_alu_flags_reg_and_mem(self):
        lines = []
        for k, (a, b) in enumerate(_pairs(40, 1)):
            for op in ("add", "sub", "cmp", "and", "or", "eor"):
                for sz in "bwl":
                    ccr = 0x10 if k & 1 else 0x04
                    lines += [f"move.l #{a:#x},%d0", f"move.l #{b:#x},%d1", f"move #{ccr},%ccr",
                              f"{op}.{sz} %d0,%d1" if op != "eor" else f"eor.{sz} %d0,%d1", "SNAP"]
            for sz in "bwl":
                lines += [f"move.l #{a:#x},%d0", f"move.l #{b:#x},%d1", "move #0x14,%ccr",
                          f"addx.{sz} %d0,%d1", "SNAP", "move #0x10,%ccr", f"subx.{sz} %d0,%d1", "SNAP",
                          f"negx.{sz} %d1", "SNAP", f"neg.{sz} %d0", "SNAP", f"not.{sz} %d0", "SNAP",
                          f"tst.{sz} %d1", "SNAP"]
        body = "\n".join(lines)
        self.diff(body, log_len=0x2F000)

    def test_alu_memory_immediate_quick_forms(self):
        lines = ["lea buf,%a0"]
        for k, (a, b) in enumerate(_pairs(24, 2)):
            for sz in "bwl":
                lines += [f"move.l #{a:#x},(%a0)", f"move.l #{b:#x},%d1",
                          f"add.{sz} %d1,(%a0)", "move.l (%a0),%d2", "SNAP",
                          f"sub.{sz} %d1,(%a0)", "move.l (%a0),%d2", "SNAP",
                          f"addi.{sz} #{b & 0xFF:#x},(%a0)", "move.l (%a0),%d2", "SNAP",
                          f"subi.{sz} #{b & {'b': 0xFF, 'w': 0xFFFF, 'l': 0xFFFFFFFF}[sz]:#x},%d1", "SNAP",
                          f"cmpi.{sz} #{b & 0x7F:#x},(%a0)", "SNAP",
                          f"eori.{sz} #{b & 0xFF:#x},(%a0)", "move.l (%a0),%d2", "SNAP",
                          f"addq.{sz} #3,(%a0)", "move.l (%a0),%d2", "SNAP",
                          f"subq.{sz} #8,%d1", "SNAP",
                          f"negx.{sz} (%a0)", "move.l (%a0),%d2", "SNAP",
                          f"clr.{sz} (%a0)", "move.l (%a0),%d2", "SNAP"]
        lines += ["addq.w #4,%a0", "subq.l #2,%a0", "adda.w #-6,%a0", "suba.l #-0x10,%a0", "cmpa.w #0x7f,%a0",
                  "SNAP", "cmpa.l %a0,%a0", "SNAP"]
        self.diff("\n".join(lines), data="buf: .long 0,0,0,0\n", log_len=0x20000)

    def test_shifts_rotates_all_counts(self):
        lines = []
        for op in ("asl", "asr", "lsl", "lsr", "rol", "ror", "roxl", "roxr"):
            for sz in "bwl":
                for v in (0x81, 0x4000C001, 0xFFFFFFFF):
                    for cnt in (0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65):
                        lines += [f"move.l #{v:#x},%d1", f"moveq #{cnt if cnt < 64 else cnt - 128},%d2",
                                  "move #0x10,%ccr" if cnt & 1 else "move #0,%ccr", f"{op}.{sz} %d2,%d1", "SNAP"]
                    lines += [f"move.l #{v:#x},%d1", f"{op}.{sz} #3,%d1", "SNAP", f"{op}.{sz} #8,%d1", "SNAP"]
            # QEMU decodes memory LSx/ASx "logical" from EA bit 3 (bug): use modes where that agrees
            mem = "2(%a0)" if op in ("lsl", "lsr") else "(%a0)"
            lines += ["lea buf,%a0", "move.w #0x8001,2(%a0)", "move.w #0x8001,(%a0)", f"{op}.w {mem}",
                      f"move.w {mem},%d3", "SNAP"]
        self.diff("\n".join(lines), data="buf: .long 0\n", log_len=0x2F000)

    def test_mul_div_long_and_word(self):
        lines = []
        for a, b in _pairs(36, 3):
            if b == 0:
                b = 7
            if b == 0xFFFFFFFF and a == 0x80000000:
                b = 0xFFFFFFFE  # INT_MIN / -1 is host-undefined in QEMU's divsl helper
            b16 = (b & 0xFFFF) or 3
            lines += [f"move.l #{a:#x},%d0", f"move.l #{b:#x},%d1",
                      "move.l %d0,%d2", "mulu.l %d1,%d2", "SNAP",
                      "move.l %d0,%d2", "muls.l %d1,%d2", "SNAP",
                      "move.l %d0,%d3", "mulu.l %d1,%d2:%d3", "SNAP",
                      "move.l %d0,%d3", "muls.l %d1,%d2:%d3", "SNAP",
                      "move.l %d0,%d3", "mulu.w %d1,%d3", "SNAP",
                      "move.l %d0,%d3", "muls.w %d1,%d3", "SNAP",
                      "move.l %d0,%d3", "divu.l %d1,%d3", "SNAP",
                      "move.l %d0,%d3", "divul.l %d1,%d4:%d3", "SNAP",
                      "move.l %d0,%d3", "divsl.l %d1,%d4:%d3", "SNAP",
                      "move.l %d0,%d3", "moveq #0,%d4", "divu.l %d1,%d4:%d3", "SNAP",
                      "move.l %d0,%d3", "move.l #3,%d4", "divu.l %d1,%d4:%d3", "SNAP",
                      "move.l %d0,%d3", "moveq #-1,%d4", "divs.l %d1,%d4:%d3", "SNAP",
                      f"move.l %d0,%d3", f"move.w #{b16:#x},%d5", "divu.w %d5,%d3", "SNAP",
                      f"move.l %d0,%d3", "divs.w %d5,%d3", "SNAP"]
        self.diff("\n".join(lines), log_len=0x20000)

    def test_bitfields_register_and_memory(self):
        lines = ["lea buf+8,%a0"]
        rnd = random.Random(5)
        ops = ("bftst", "bfextu", "bfexts", "bfffo", "bfchg", "bfclr", "bfset", "bfins")
        for k in range(90):
            ofs = rnd.choice([0, 1, 3, 7, 8, 15, 24, 28, 31])
            wid = rnd.choice([1, 2, 5, 8, 13, 16, 24, 31, 32])
            op = ops[k % len(ops)]
            v = rnd.getrandbits(32)
            lines += [f"move.l #{v:#x},%d1", f"move.l #{rnd.getrandbits(32):#x},%d2",
                      f"move.l #{rnd.getrandbits(32):#x},(%a0)", f"move.l #{rnd.getrandbits(32):#x},4(%a0)",
                      f"move.l #{rnd.getrandbits(32):#x},-4(%a0)"]
            fld = f"{{{ofs}:{wid}}}"
            if op in ("bfextu", "bfexts", "bfffo"):
                lines += [f"{op} %d1{fld},%d3", "SNAP", f"{op} (%a0){fld},%d3", "SNAP"]
            elif op == "bfins":
                lines += [f"bfins %d2,%d1{fld}", "SNAP", f"bfins %d2,(%a0){fld}", "move.l (%a0),%d4",
                          "move.l 4(%a0),%d5", "SNAP"]
            else:
                lines += [f"{op} %d1{fld}", "SNAP", f"{op} (%a0){fld}", "move.l (%a0),%d4", "move.l 4(%a0),%d5",
                          "SNAP"]
            # dynamic offset/width (negative memory offsets too)
            dofs = rnd.choice([-37, -9, -1, 0, 5, 33, 70])
            dw = rnd.choice([0, 1, 9, 32, 40])
            lines += [f"move.l #{dofs & 0xFFFFFFFF:#x},%d6", f"moveq #{dw},%d7"]
            if op in ("bfextu", "bfexts", "bfffo"):
                lines += [f"{op} (%a0){{%d6:%d7}},%d3", "SNAP"]
                if op != "bfffo":
                    lines += [f"{op} %d1{{%d6:%d7}},%d3", "SNAP"]
            elif op == "bfins":
                lines += ["bfins %d2,(%a0){%d6:%d7}", "move.l -4(%a0),%d3", "move.l (%a0),%d4", "move.l 4(%a0),%d5",
                          "SNAP", "bfins %d2,%d1{%d6:%d7}", "SNAP"]
            else:
                lines += [f"{op} (%a0){{%d6:%d7}}", "move.l -8(%a0),%d2", "move.l -4(%a0),%d3", "move.l (%a0),%d4",
                          "move.l 4(%a0),%d5", "SNAP", f"{op} %d1{{%d6:%d7}}", "SNAP"]
        self.diff("\n".join(lines), data="buf: .long 0,0,0,0,0,0\n", log_len=0x20000)

    def test_full_extension_word_addressing(self):
        # tables: ptr -> data; exercise every bd/od size, pre/post index, suppress, scale and PC-relative
        lines = ["lea tbl,%a0", "moveq #2,%d1", "move.l #-1,%d2", "move.w #3,%d2", "lea ptrs,%a1"]
        forms = [
            "(%a0,%d1.l*4)", "(%a0,%d1.w*8)", "(2,%a0,%d1.l*2)", "(%a0,%d2.w*4)",
            "([%a1])", "([4,%a1])", "([%a1],8)", "([4,%a1],-4)", "([%a1,%d1.l*4])", "([%a1,%d1.l*4],4)",
            "([%a1],%d1.l*2)", "([4,%a1],%d1.w*4,4)", "([0x10000,%a1],%d1.l)",
            "(tbl,%d1.l*4)", "(tbl)", "([ptrs],4)", "([ptrs,%d1.l*4],8)", "([%a1],%d2.w*4,0x10000)",
            "(tbl,%pc,%d1.l*4)", "(4,%pc)", "([ptrs,%pc])", "([ptrs,%pc],%d1.l*4)", "([ptrs,%pc,%d1.l*4],4)",
            "(%za0,%d1.l*4)", "([ptrs,%za1],4)",
        ]
        for fm in forms:
            lines += [f"lea {fm},%a2", "moveq #0,%d0", f"move.l {fm},%d0" if "%pc" not in fm or "[" in fm or "tbl" in fm
                      else "nop", "SNAP"]
        lines += ["lea ptrs,%a3", "move.l #0x55aa,([%a3],4)", "move.l tbl+4,%d5", "SNAP"]
        data = ("    .align 4\ntbl: .long " + ",".join(str(0x1000 * k + k) for k in range(40)) + "\n"
                "ptrs: .long tbl, tbl+8, tbl+16, tbl+24, tbl+32, tbl+40, tbl+48, tbl+56, tbl+64, tbl+72\n"
                "    .space 0x10100\n")
        self.diff("\n".join(lines), data=data, log_len=0x4000)

    def test_misc_020_040_integer(self):
        body = r"""
    moveq #-128,%d0
    extb.l %d0
    SNAP
    move.l #0x1234ff80,%d0
    extb.l %d0
    SNAP
    link.l %a5,#-0x12345
    move.l %sp,%d1
    unlk %a5
    SNAP
    lea buf,%a0
    move.l #0x10200000,(%a0)
    moveq #0x15,%d2
    move #0,%ccr
    chk2.b (%a0),%d2
    SNAP
    move #0,%ccr
    cmp2.w (%a0),%d2
    SNAP
    moveq #0x30,%d2
    move #0,%ccr
    cmp2.b (%a0),%d2
    SNAP
    moveq #0x10,%d2
    move #0,%ccr
    cmp2.b (%a0),%d2
    SNAP
    move.l #5,(%a0)
    moveq #5,%d3
    moveq #9,%d4
    cas.l %d3,%d4,(%a0)
    move.l (%a0),%d5
    SNAP
    cas.l %d3,%d4,(%a0)
    move.l (%a0),%d5
    SNAP
    move.w #7,(%a0)
    moveq #7,%d3
    cas.b %d3,%d4,(%a0)
    move.l (%a0),%d5
    SNAP
    lea buf2,%a1
    move.l #1,(%a0)
    move.l #2,(%a1)
    moveq #1,%d0
    moveq #2,%d1
    moveq #11,%d2
    moveq #22,%d3
    cas2.l %d0:%d1,%d2:%d3,(%a0):(%a1)
    move.l (%a0),%d4
    move.l (%a1),%d5
    SNAP
    cas2.l %d0:%d1,%d2:%d3,(%a0):(%a1)
    SNAP
    cas2.w %d0:%d1,%d2:%d3,(%a0):(%a1)
    SNAP
    move #0x1f,%ccr
    move.w %ccr,%d3
    SNAP
    move #0x0a,%ccr
    move.w %ccr,(buf)
    move.w buf,%d4
    SNAP
    lea buf,%a0
    tst.l %a0
    SNAP
    tst.w (4,%pc)
    SNAP
    tst.l #0
    SNAP
    cmpi.l #0x4e71,(buf,%pc)
    SNAP
    cmp.l (buf,%pc),%d4
    SNAP
    moveq #0,%d0
    bra.l 1f
    moveq #1,%d0
1:  beq.l 2f
    moveq #2,%d0
2:  bne.l 3f
    moveq #3,%d1
3:  bsr.l sub1
    SNAP
    pea 4f
    move.l #0x10,-(%sp)
    move.l #0x20,-(%sp)
    bsr.w sub2
    move.l %sp,%d6
    SNAP
4:  moveq #0,%d7
    trapne.w #5
    trapcs.l #6
    trapf
    trapvs
    SNAP
    move.l #0x11223344,%d0
    lea buf,%a0
    movep.l %d0,0(%a0)
    movep.w 2(%a0),%d1
    move.l (%a0),%d2
    move.l 4(%a0),%d3
    SNAP
    moveq #0x45,%d0
    moveq #0x38,%d1
    move #0x10,%ccr
    abcd %d0,%d1
    SNAP
    sbcd %d0,%d1
    SNAP
    nbcd %d1
    SNAP
    movem.l %d0-%d3/%a0-%a1,-(%sp)
    movem.l (%sp)+,%d4-%d7/%a2-%a3
    SNAP
    lea buf,%a0
    movem.w %d0-%d2,(%a0)
    movem.w (%a0),%a1/%d4/%d5
    SNAP
    move.l %sp,%a0
    movem.l %a0/%d0,-(%a0)
    move.l (%a0),%d1
    move.l 4(%a0),%d2
    SNAP
    lea buf,%a0
    lea buf2,%a1
    move.l #0xdeadbeef,(%a0)
    move.l #0xcafef00d,4(%a0)
    tas (%a0)
    move.l (%a0),%d0
    SNAP
    exg %d0,%a1
    exg %a0,%a1
    exg %d0,%d1
    swap %d2
    SNAP
    move.l #0x00000305,%d0
    lea buf,%a0
    bset %d0,(%a0)
    bchg #1,%d0
    btst #9,%d0
    bclr %d0,%d1
    move.l (%a0),%d2
    SNAP
    moveq #10,%d0
    lea buf,%a0
    move.l #0x12345678,(%a0)
    move.l #0x9abcdef0,4(%a0)
    move.l 1(%a0),%d1
    move.w 3(%a0),%d2
    move.l %d0,5(%a0)
    move.l 2(%a0),%d3
    move.l 4(%a0),%d4
    SNAP
    scs %d0
    sne (%a0)
    move.l (%a0),%d1
    moveq #3,%d2
5:  addq.l #1,%d3
    dbra %d2,5b
    SNAP
    rts
sub1:
    moveq #0x77,%d2
    rts
sub2:
    move.l (%sp)+,%a0
    move.l (%sp)+,%d4
    move.l (%sp)+,%d5
    jmp (%a0)
"""
        body = body.replace("    rts\nsub1:", "    bra.w done\nsub1:")
        self.diff(body, data="    .align 4\nbuf: .long 0,0,0,0\nbuf2: .long 0,0,0,0\n", log_len=0x2000,
                  dumps=[])

    def test_control_registers_and_moves_move16(self):
        body = r"""
    move.l #0x80008000,%d0
    movec %d0,%cacr
    movec %cacr,%d1
    moveq #5,%d0
    movec %d0,%sfc
    moveq #1,%d0
    movec %d0,%dfc
    movec %sfc,%d2
    movec %dfc,%d3
    move.l #0x2000,%d0
    movec %d0,%vbr
    movec %vbr,%d4
    move.l #0x3000,%a0
    move.l %a0,%usp
    move.l %usp,%a1
    movec %usp,%d5
    SNAP
    move.l #0x5000,%d0
    movec %d0,%msp
    movec %msp,%d6
    movec %isp,%d7
    moveq #0,%d0
    movec %d0,%vbr
    SNAP
    lea buf,%a0
    move.l #0x11223344,%d0
    moves.l %d0,(%a0)
    moves.w 2(%a0),%d1
    moves.b 1(%a0),%a2
    moves.l (%a0)+,%d2
    SNAP
    lea src16,%a0
    lea dst16,%a1
    move16 (%a0)+,(%a1)+
    move16 (%a0)+,(%a1)+
    lea dst16+32,%a2
    move16 (%a2),src16
    move16 src16+16,(%a2)
    lea src16,%a3
    move16 (%a3)+,dst16+48
    move16 dst16,(%a3)+
    movem.l dst16,%d0-%d7
    SNAP
    movem.l dst16+32,%d0-%d7
    SNAP
    movem.l dst16+56,%d0-%d3
    move.l %a0,%d4
    move.l %a1,%d5
    move.l %a2,%d6
    move.l %a3,%d7
    SNAP
    cinva %bc
    cpusha %dc
    cinvl %ic,(%a0)
    cpushp %bc,(%a1)
    pflusha
    pflush (%a0)
    pflushn (%a0)
    pflushan
    nop
    SNAP
"""
        data = ("    .align 16\nbuf: .long 0,0,0,0\n"
                "    .align 16\nsrc16: .long " + ",".join(hex(0x01010101 * k) for k in range(1, 17)) + "\n"
                "    .align 16\ndst16: .space 80\n")
        self.diff(body, data=data, log_len=0x1000)


# Generic exception handler: logs SR/PC/format(+addr), the handler SR and SP,
# skips 2-byte faulting instructions (illegal/privilege/line-A/line-F) and
# lets TRAP #15 return to supervisor mode.
EXC_HANDLER = r"""
handler:
    movem.l %d0/%a0,-(%sp)
    lea 8(%sp),%a0
    move.l (%a0),(%a6)+
    move.l 4(%a0),(%a6)+
    move.w 6(%a0),%d0
    lsr.w #8,%d0
    lsr.w #4,%d0
    cmp.w #2,%d0
    bne.s 1f
    move.l 8(%a0),(%a6)+
1:  move.w %sr,(%a6)+
    move.l %a0,(%a6)+
    move.w 6(%a0),%d0
    and.w #0xfff,%d0
    cmp.w #0x10,%d0
    beq.s 2f
    cmp.w #0x20,%d0
    beq.s 2f
    cmp.w #0x28,%d0
    beq.s 2f
    cmp.w #0x2c,%d0
    beq.s 2f
    cmp.w #0xbc,%d0
    bne.s 3f
    move.w #0x2700,(%a0)
    bra.s 3f
2:  addq.l #2,2(%a0)
3:  movem.l (%sp)+,%d0/%a0
    rte
"""


def _vector_table(base: int, handler: int) -> bytes:
    return b"".join(struct.pack(">I", handler) for _ in range(256))


class TestExceptionsDiff(DiffBase):
    def test_exception_frames_vbr_and_stacks(self):
        body = r"""
    move.l #0x800,%d0
    movec %d0,%vbr
    trap #3
    SNAP
    move #2,%ccr
    trapv
    SNAP
    moveq #-5,%d1
    moveq #10,%d2
    chk.w %d2,%d1
    SNAP
    move.l #100,%d1
    chk.l %d2,%d1
    SNAP
    moveq #0,%d3
    moveq #7,%d4
    divu.w %d3,%d4
    SNAP
    divs.l %d3,%d4
    SNAP
    move #4,%ccr
    trapeq.w #1
    SNAP
    illegal
    SNAP
    .word 0xa123
    SNAP
    .word 0xf800
    SNAP
    lea bnd,%a0
    moveq #50,%d2
    move #0,%ccr
    chk2.b (%a0),%d2
    SNAP
    move.l #0x7000,%a0
    move.l %a0,%usp
    move #0x0010,%sr
    move.l %usp,%a0
    SNAP
    trap #15
    SNAP
    move.l #0x6000,%d0
    movec %d0,%msp
    move #0x3700,%sr
    move.l %sp,%d5
    trap #2
    move.l %sp,%d6
    SNAP
    move #0x2700,%sr
    move.l %sp,%d7
    movec %msp,%d5
    movec %isp,%d6
    SNAP
""" + "    bra.w done\n" + EXC_HANDLER
        code, syms = assemble(PRELUDE + "main:\n" + body + EPILOGUE + "bnd: .byte 1,10\n")
        blobs = [(ORG, code), (0x800, _vector_table(0x800, syms["handler"]))]
        q, qmem = run_qemu(blobs, ORG, syms["done"], [(LOG, 0x800)])
        st = run_model(blobs, ORG, syms["done"])
        self.assertEqual(bytes(st.ram[LOG:LOG + 0x800]).hex(), qmem[LOG].hex())
        self.assertEqual([hex(x) for x in st.d], [hex(x) for x in q["d"]])
        self.assertEqual([hex(x) for x in st.a], [hex(x) for x in q["a"]])
        self.assertEqual(hex(st.sr), hex(q["sr"]))

    def test_mmu_tables_tt_ptest_and_access_faults(self):
        # Page tables: root @0x80000, pointer @0x80200, page tables @0x81000 (identity 0..1M, 4K pages)
        # plus a special page table for logical 0x10000000.. at 0x82000.
        body = r"""
    move.l #0x800,%d0
    movec %d0,%vbr
    lea 0x80000,%a0
    moveq #127,%d0
1:  clr.l (%a0)+
    dbra %d0,1b
    move.l #0x80203,0x80000         | root[0] -> pointer table (UDT=3)
    move.l #0x80403,0x80000+0x20    | root[8] (0x10000000) -> pointer table 2
    lea 0x80200,%a0
    moveq #127,%d0
2:  clr.l (%a0)+
    dbra %d0,2b
    lea 0x80400,%a0
    moveq #127,%d0
3:  clr.l (%a0)+
    dbra %d0,3b
    move.l #0x81003,0x80200
    move.l #0x81103,0x80204
    move.l #0x81203,0x80208
    move.l #0x81303,0x8020c
    move.l #0x82003,0x80400
    lea 0x81000,%a0
    move.l #0x00000001,%d1
    move.w #255,%d0
4:  move.l %d1,(%a0)+
    add.l #0x1000,%d1
    dbra %d0,4b
    lea 0x82000,%a0
    moveq #63,%d0
5:  clr.l (%a0)+
    dbra %d0,5b
    move.l #0x00050001,0x82000      | 0x10000000 -> 0x50000 RW
    move.l #0x00051005,0x82004      | 0x10001000 -> 0x51000 WP
    move.l #0x00052081,0x82008      | 0x10002000 -> 0x52000 supervisor-only
    move.l #0x00083002,0x8200c      | 0x10003000 -> indirect -> desc @0x83000
    move.l #0x00053019,0x83000      | page 0x53000, U|M preset
    move.l #0x00000000,0x82010      | 0x10004000 invalid
    move.l #0x80000,%d0
    movec %d0,%urp
    movec %d0,%srp
    move.l #0x0000c000,%d0          | ITT0: 0x00xxxxxx transparent, both modes
    movec %d0,%itt0
    moveq #0,%d0
    movec %d0,%dtt0
    move.l #0x4000c004,%d0          | DTT1: 0x40xxxxxx transparent, write-protected
    movec %d0,%dtt1
    move.l #0xa1a2a3a4,0x50000
    move.l #0xb1b2b3b4,0x51000
    move.l #0xc1c2c3c4,0x52000
    move.l #0xd1d2d3d4,0x53000
    move.w #0x8000,%d0
    movec %d0,%tc
    pflusha
    move.l #0x11111111,0x10000004   | write first (sets U|M)
    move.l 0x10000000,%d1
    move.l 0x10001000,%d2
    move.l 0x10002000,%d3
    move.l 0x10003000,%d4
    move.l 0x10003004,%d5
    SNAP
    moveq #5,%d0
    movec %d0,%dfc
    lea 0x10001000,%a0
    ptestr (%a0)
    movec %mmusr,%d1
    ptestw (%a0)
    movec %mmusr,%d2
    lea 0x10004000,%a0
    ptestr (%a0)
    movec %mmusr,%d3
    lea 0x10003000,%a0
    ptestr (%a0)
    movec %mmusr,%d4
    lea 0x40001234,%a0
    ptestr (%a0)
    movec %mmusr,%d5
    moveq #1,%d0
    movec %d0,%dfc
    lea 0x10002000,%a0
    ptestr (%a0)
    movec %mmusr,%d6
    SNAP
    lea fixup,%a5
    move.l #0x99,0x10001008         | WP fault -> handler clears WP, retries
    move.l 0x10001008,%d1
    move.l 0x10004010,%d2           | invalid -> handler maps it
    move.l 0x4000000c,%d3           | TT read ok (phys 0x4000000c is outside RAM? -> no, use low addr)
    SNAP
    moveq #0,%d0
    movec %d0,%tc
    pflusha
    movem.l 0x80200,%d0-%d3
    movem.l 0x82000,%d4-%d7
    SNAP
    move.l 0x83000,%d0
    move.l 0x81050,%d1
    SNAP
    bra.w done
fixup:
    | access fault handler: log SSW/FA, then fix the mapping and retry
    movem.l %d0/%a0,-(%sp)
    lea 8(%sp),%a0
    move.w 6(%a0),(%a6)+            | format/vector
    move.l 2(%a0),(%a6)+            | PC
    move.w 12(%a0),(%a6)+           | SSW
    move.l 20(%a0),(%a6)+           | FA
    move.l 20(%a0),%d0
    and.l #0xfffff000,%d0
    cmp.l #0x10001000,%d0
    bne.s 1f
    and.l #0xfffffffb,0x82004
    bra.s 2f
1:  move.l #0x00054001,0x82010
2:  pflusha
    movem.l (%sp)+,%d0/%a0
    rte
"""
        body = body.replace("    move.l 0x4000000c,%d3           | TT read ok (phys 0x4000000c is outside RAM? -> no, use low addr)\n",
                            "")
        code, syms = assemble(PRELUDE + "main:\n" + body + EPILOGUE)
        vt = b"".join(struct.pack(">I", syms["fixup"] if k == 2 else 0) for k in range(256))
        blobs = [(ORG, code), (0x800, vt)]
        q, qmem = run_qemu(blobs, ORG, syms["done"], [(LOG, 0x400), (0x50000, 0x5000)])
        st = run_model(blobs, ORG, syms["done"])
        self.assertEqual(bytes(st.ram[LOG:LOG + 0x400]).hex(), qmem[LOG].hex())
        self.assertEqual(bytes(st.ram[0x50000:0x55000]), qmem[0x50000])
        self.assertEqual([hex(x) for x in st.d], [hex(x) for x in q["d"]])


# ---------------------------------------------------------------------------
# FPU differential tests (68040 hardware subset)
# ---------------------------------------------------------------------------

FLOG = 0x80000
FREC = 104             # 8 x 96-bit FP regs, FPSR, flags

# (sign/exponent word, mantissa) operands
FVALS = [
    (0x3FFF, 0x8000000000000000),   # 1.0
    (0xBFFF, 0x8000000000000000),   # -1.0
    (0x4000, 0xC000000000000000),   # 3.0
    (0x3FFB, 0xCCCCCCCCCCCCCCCD),   # 0.1
    (0x4000, 0xC90FDAA22168C235),   # pi
    (0xC000, 0xA000000000000000),   # -2.5
    (0x4020, 0x9502F90000000000),   # 1e10
    (0x3FDD, 0xDBE6FECEBDEDD5BF),   # ~1e-10
    (0x7FFE, 0xFFFFFFFFFFFFFFFF),   # max
    (0x0001, 0x8000000000000000),   # min normal
    (0x0000, 0x0000000000000000),   # +0
    (0x8000, 0x0000000000000000),   # -0
    (0x7FFF, 0x0000000000000000),   # +inf
    (0xFFFF, 0x0000000000000000),   # -inf
    (0x7FFF, 0xC000000000001234),   # QNaN
    (0xFFFF, 0xA000000000000055),   # SNaN (negative)
    (0x4003, 0xFFFFFF0000000000),   # 31.999998 (single-exact)
    (0x3FFE, 0xAAAAAAAAAAAAAAAB),   # 2/3
    (0xC03E, 0xFFFFFFFFFFFFFFFF),   # -(2^64 - 1)
    (0x401D, 0xBFFFFFFF80000000),   # 1610612735.5
]
FVALS_DATA = "fvals:\n" + "".join(f"    .long {e << 16:#010x},{m >> 32:#010x},{m & 0xFFFFFFFF:#010x}\n"
                                  for e, m in FVALS)
FPRELUDE = PRELUDE.replace("bra.w main", f"lea {FLOG:#x},%a5\n    lea fvals,%a4\n    bra.w main") + """
    .macro FSNAP flags=0
    fmovem.x %fp0-%fp7,(%a5)
    fmove.l %fpsr,96(%a5)
    move.l #\\flags,100(%a5)
    lea 104(%a5),%a5
    .endm
"""
SNAP_NO_CC = 1        # FPSR condition codes not compared (FMOVE out: QEMU sets them, the 040 does not)
SNAP_NO_ACCRUED = 2   # FPSR accrued byte not compared
SNAP_NO_FPSR = 4      # FPSR not compared


def fload(k: int, reg: int) -> str:
    return f"fmovem.x {12 * k}(%a4),%fp{reg}"


class FPDiffBase(DiffBase):
    """FPU results vs QEMU.  The FPSR exception byte is not compared (QEMU never sets it)."""

    def fdiff(self, steps, *, data: str = ""):
        """steps: list of (label, asm-lines, flags); each step ends with an FSNAP record."""
        lines = []
        for label, asm, flags in steps:
            lines += ["fmove.l #0,%fpsr", *asm, f"FSNAP {flags}"]
        src = FPRELUDE + "main:\n" + "\n".join(lines) + "\n" + EPILOGUE + FVALS_DATA + data
        code, syms = assemble(src)
        return self.fcompare(steps, code, syms)

    def fcompare(self, steps, code: bytes, syms: dict):
        n = len(steps)
        blobs = [(ORG, code)]
        q, qmem = run_qemu(blobs, ORG, syms["done"], [(FLOG, FREC * n)], timeout=60)
        st = run_model(blobs, ORG, syms["done"])
        ml, ql = bytes(st.ram[FLOG:FLOG + FREC * n]), qmem[FLOG]
        bad = []
        for k in range(n):
            a, b = ml[k * FREC:(k + 1) * FREC], ql[k * FREC:(k + 1) * FREC]
            flags = steps[k][2]
            mask = 0xFFFF00FF
            if flags & SNAP_NO_CC:
                mask &= ~0x0F000000
            if flags & SNAP_NO_ACCRUED:
                mask &= ~0xF8
            if flags & SNAP_NO_FPSR:
                mask = 0
            fa = struct.unpack(">I", a[96:100])[0] & mask
            fb = struct.unpack(">I", b[96:100])[0] & mask
            if a[:96] != b[:96] or fa != fb:
                regs = [f"fp{r}: {a[r * 12:r * 12 + 12].hex()} vs {b[r * 12:r * 12 + 12].hex()}"
                        for r in range(8) if a[r * 12:r * 12 + 12] != b[r * 12:r * 12 + 12]]
                bad.append(f"{steps[k][0]}: {'; '.join(regs)} fpsr {fa:08x} vs {fb:08x}")
        self.assertFalse(bad, f"{len(bad)} of {n} FP steps differ (model vs qemu):\n" + "\n".join(bad[:25]))
        self.assertEqual([hex(x) for x in st.d], [hex(x) for x in q["d"]], "D regs")
        return st, q



class TestFPUDiff(FPDiffBase):
    def test_dyadic_ops_all_operand_pairs(self):
        steps = []
        nv = len(FVALS)
        for op in ("fadd", "fsub", "fmul", "fdiv", "fcmp", "fsglmul", "fsgldiv"):
            for i in range(nv):
                for j in range(nv):
                    flags = SNAP_NO_ACCRUED if op.startswith("fsgl") else 0
                    if op.startswith("fsgl") and (8 in (i, j) or 9 in (i, j)):
                        continue          # QEMU rounds tiny single-precision results with x87 denormal scaling
                    if op == "fdiv" and i == 8:
                        flags = SNAP_NO_ACCRUED   # QEMU flags UNFL for results in [2^-16383, 2^-16382)
                    if op == "fcmp" and (i in (14, 15) or j in (14, 15)):
                        flags = SNAP_NO_ACCRUED   # QEMU's FCMP is a signalling compare (IOP on QNaN)
                    steps.append((f"{op} v{i},v{j}", [fload(i, 1), fload(j, 2), f"{op}.x %fp1,%fp2"], flags))
        self.fdiff(steps)

    def test_rounding_modes_and_precisions(self):
        steps = []
        rnd = random.Random(7)
        nv = len(FVALS)
        pairs = [(rnd.randrange(nv), rnd.randrange(nv)) for _ in range(4)] + [(3, 4), (17, 7), (0, 3), (8, 8)]
        for fpcr in (0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0):
            for i, j in pairs:
                for op in ("fadd", "fsub", "fmul", "fdiv", "fsadd", "fdadd", "fssub", "fdsub", "fsmul", "fdmul",
                           "fsdiv", "fddiv"):
                    steps.append((f"fpcr={fpcr:#x} {op} v{i},v{j}",
                                  [f"fmove.l #{fpcr},%fpcr", fload(i, 1), fload(j, 2), f"{op}.x %fp1,%fp2"], 0))
                for op in ("fsqrt", "fssqrt", "fdsqrt", "fabs", "fsabs", "fdabs", "fneg", "fsneg", "fdneg",
                           "fsmove", "fdmove", "ftst"):
                    steps.append((f"fpcr={fpcr:#x} {op} v{i}",
                                  [f"fmove.l #{fpcr},%fpcr", fload(i, 1), fload(j, 2), f"{op}.x %fp1,%fp2"
                                   if op != "ftst" else "ftst.x %fp1"], 0))
        steps.append(("restore fpcr", ["fmove.l #0,%fpcr"], 0))
        self.fdiff(steps)

    def test_conversions_in_and_out(self):
        steps = []
        ints = [0, 1, -1, 127, -128, 255, 32767, -32768, 0x7FFFFFFF, -0x80000000, 0x12345678, 0x01000001]
        # (single/double denormals trap to the FPSP on the 040: see TestFPSP)
        singles = [0x3F800000, 0xBF800000, 0x7F7FFFFF, 0x00800000, 0x80000000, 0x7F800000,
                   0xFF800000, 0x7FC00000, 0x3EAAAAAB, 0x4B800001, 0x7FA00000]
        doubles = [0x3FF0000000000000, 0xC00921FB54442D18, 0x7FEFFFFFFFFFFFFF, 0x0010000000000000,
                   0x7FF0000000000000, 0x3FB999999999999A, 0x7FF4000000000000]
        for v in ints:
            for sz, lim in (("b", 0xFF), ("w", 0xFFFF), ("l", 0xFFFFFFFF)):
                steps.append((f"fmove.{sz} #{v}", [f"move.l #{v & 0xFFFFFFFF:#x},%d0", f"fmove.{sz} %d0,%fp3",
                                                   f"fadd.{sz} %d0,%fp3"], 0))
                steps.append((f"fmove.{sz} mem {v}", [f"move.l #{v & 0xFFFFFFFF:#x},cbuf",
                                                      f"fmove.{sz} cbuf+{ {'b': 3, 'w': 2, 'l': 0}[sz]},%fp4"], 0))
        for v in singles:
            steps.append((f"fmove.s {v:#x}", [f"move.l #{v:#x},%d0", "fmove.s %d0,%fp5", f"fmul.s #{v:#x},%fp6"], 0))
        for v in doubles:
            steps.append((f"fmove.d {v:#x}", [f"move.l #{v >> 32:#x},cbuf", f"move.l #{v & 0xFFFFFFFF:#x},cbuf+4",
                                              "fmove.d cbuf,%fp5", f"fsub.d #0r1.5,%fp5"], 0))
        steps.append(("fmove.x imm", ["fmove.x #0x400000008000000000000000,%fp0",
                                      "fadd.x #0x3fff0000c000000000000000,%fp0"], 0))
        # out: every value, every format, all rounding modes
        for fpcr in (0x00, 0x10, 0x20, 0x30):
            for k in range(len(FVALS)):
                asm = [f"fmove.l #{fpcr},%fpcr", fload(k, 0)]
                for sz in ("b", "w", "l", "s"):
                    asm.append(f"fmove.{sz} %fp0,%d{'bwls'.index(sz)}")
                # QEMU writes the whole int32 to Dn for .b/.w (the 040 only writes the low byte/word)
                asm += ["and.l #0xff,%d0", "and.l #0xffff,%d1"]
                asm += ["fmove.d %fp0,cbuf", "move.l cbuf,%d4", "move.l cbuf+4,%d5", "fmove.x %fp0,cbuf",
                        "move.l cbuf,%d6", "move.l cbuf+8,%d7", "fmove.s %fp0,cbuf", "move.l cbuf,%a0",
                        "fmove.w %fp0,cbuf", "fmove.b %fp0,cbuf+2", "move.l cbuf,%a1",
                        "move.l %d0,%d1", "SNAP"]
                # integer conversions of NaN/Inf/out-of-range values are 040-specific (saturation + OPERR;
                # QEMU converts to int32 and truncates)
                e, mnt = FVALS[k]
                ex = (e & 0x7FFF) - 16383
                mag = 2.0 ** ex * (mnt / 2.0 ** 63) if ex < 64 else float("inf")
                for sz, lim in (("b", 127), ("w", 32767), ("l", 2147483647)):
                    if mag >= lim:
                        asm = [x for x in asm if not re.match(rf"fmove\.{sz} %fp0", x)]
                steps.append((f"fpcr={fpcr:#x} out v{k}", asm, SNAP_NO_CC))
        steps.append(("restore fpcr", ["fmove.l #0,%fpcr"], 0))
        self.fdiff(steps, data="    .align 4\ncbuf: .long 0,0,0,0\n")

    def test_fmovem_control_regs_and_conditionals(self):
        steps = []
        steps.append(("fmovem static postinc", ["lea fbuf,%a0", fload(4, 0), fload(2, 3), fload(5, 7),
                                                "fmovem.x %fp0/%fp3/%fp7,(%a0)", "fmovem.x (%a0)+,%fp1-%fp2/%fp4",
                                                "move.l %a0,%d0", "SNAP"], 0))
        steps.append(("fmovem predec", ["lea fbuf+96,%a0", fload(0, 1), fload(3, 6),
                                        "fmovem.x %fp1/%fp6,-(%a0)", "move.l %a0,%d1",
                                        "fmovem.x 12(%a0),%fp5", "fmovem.x (%a0),%fp4", "SNAP"], 0))
        steps.append(("fmovem dynamic", ["lea fbuf+96,%a0", "moveq #0x22,%d2", "fmovem.x %d2,-(%a0)",
                                         "moveq #0x18,%d3", "fmovem.x (%a0)+,%d3", "move.l %a0,%d1", "SNAP"], 0))
        steps.append(("fmovem d16/index", ["lea fbuf,%a0", "moveq #12,%d0", "fmovem.x %fp0-%fp1,8(%a0,%d0.l)",
                                           "fmovem.x 20(%a0),%fp6-%fp7"], 0))
        for v in (0x0000, 0x3FF0, 0x0090, 0xFF00):
            steps.append((f"fpcr {v:#x}", [f"move.l #{v:#x},%d0", "fmove.l %d0,%fpcr", "fmove.l %fpcr,%d1",
                                           "fmove.l %fpcr,cbuf", "move.l cbuf,%d2", "fmove.l #0,%fpcr",
                                           "fmove.l cbuf,%fpcr", "fmove.l %fpcr,%d3", "fmove.l #0,%fpcr",
                                           "SNAP"], 0))
        for v in (0x0F000000, 0x08000000, 0x04000000, 0x02000000, 0x01000000, 0x00FF00F8):
            steps.append((f"fpsr {v:#x}", [f"fmove.l #{v:#x},%fpsr", "fmove.l %fpsr,%d1", "SNAP"], 0))
        # all 32 predicates against every condition-code combination
        for cc in range(16):
            asm = []
            for c in range(32):
                if (cc & 1) and c >= 16:
                    continue        # BSUN: the 040 sets the BSUN/IOP status bits, QEMU does not
                asm += [f"fmove.l #{cc << 24:#x},%fpsr", f"fs{_FCOND[c]} %d{c % 8}"]
                if c % 8 == 7:
                    asm.append("SNAP")
            asm += [f"fmove.l #{cc << 24:#x},%fpsr", "moveq #0,%d0"]
            for c in range(32):
                if (cc & 1) and c >= 16:
                    continue
                asm += [f"fb{_FCOND[c]} 1f", "addq.l #1,%d0", "1:"]   # (QEMU does not implement FDBcc)
            asm += ["SNAP", "moveq #0,%d1"]
            for c in range(32):
                if (cc & 1) and c >= 16:
                    continue
                asm += [f"ftrap{_FCOND[c]}.w #1", "addq.l #1,%d1"]
            asm.append("SNAP")
            steps.append((f"predicates cc={cc:#x}", asm, 0))
        steps.insert(0, ("vbr", ["lea vtab,%a0", "movec %a0,%vbr"], 0))
        self.fdiff(steps, data="    .align 4\ncbuf: .long 0,0,0,0\nfbuf: .space 192\n"
                              "vtab: .long 0,0,0,0,0,0,0,trap7\n .space 992\n"
                              "trap7: add.l #0x100,%d1\n rte\n")

    def test_c_float_double_workload(self):
        if not GCC:
            self.skipTest("needs m68k-elf-gcc")
        csrc = r"""
typedef unsigned long u32;
static double horner(const double *c, int n, double x) { double r = 0; for (int i = n - 1; i >= 0; --i) r = r * x + c[i]; return r; }
static double newton_sqrt(double a) { double x = a > 1 ? a : 1; for (int i = 0; i < 40; ++i) x = 0.5 * (x + a / x); return x; }
static float fsum(const float *v, int n) { float s = 0; for (int i = 0; i < n; ++i) s += v[i] * v[i]; return s; }
volatile u32 out[64];
void work(void) {
    static const double c[6] = {1.0, -0.5, 0.25, -0.125, 0.0625, 1e-3};
    float fv[16]; double acc = 0;
    for (int i = 0; i < 16; ++i) fv[i] = (float)i / 3.0f - 2.0f;
    for (int i = 0; i < 20; ++i) acc += horner(c, 6, i * 0.37) / (1.0 + i);
    double s = newton_sqrt(acc * 1000.0);
    float f = fsum(fv, 16);
    long long ll = (long long)(acc * 1e6);
    union { double d; u32 w[2]; } u; union { float f; u32 w; } uf;
    u.d = acc; out[0] = u.w[0]; out[1] = u.w[1];
    u.d = s;   out[2] = u.w[0]; out[3] = u.w[1];
    uf.f = f;  out[4] = uf.w;
    out[5] = (u32)(ll >> 32); out[6] = (u32)ll;
    out[7] = (u32)(int)(s * -3.75);
    out[8] = (acc > s) | ((acc < 0) << 1) | ((f == f) << 2);
}
"""
        start = """
    .text
    .globl _start
_start:
    lea 0x3f000,%sp
    jsr work
done:
    bra.s done
"""
        code, syms = compile_c(csrc, start)
        blobs = [(ORG, code)]
        out = syms["out"]
        q, qmem = run_qemu(blobs, ORG, syms["done"], [(out, 256)])
        st = run_model(blobs, ORG, syms["done"])
        self.assertEqual(bytes(st.ram[out:out + 256]).hex(), qmem[out].hex())
        self.assertEqual([hex(x) for x in st.fp], [hex(x) for x in q["fp"]])


_FCOND = ("f", "eq", "ogt", "oge", "olt", "ole", "ogl", "or", "un", "ueq", "ugt", "uge", "ult", "ule", "ne", "t",
          "sf", "seq", "gt", "ge", "lt", "le", "gl", "gle", "ngle", "ngl", "nle", "nlt", "nge", "ngt", "sne", "st")


# ---------------------------------------------------------------------------
# Motorola 68040 FPSP end-to-end tests
#
# The real Motorola FPSP (as shipped in Linux, arch/m68k/fpsp040) is built at
# test time and installed as the guest's vector 11 / 55 handlers; QEMU computes
# the same operations natively, so results are compared directly.  Point
# M68K_FPSP040_SRC at a checkout of that directory, e.g.
#   for f in $(curl -s https://api.github.com/repos/torvalds/linux/contents/arch/m68k/fpsp040 \
#              | grep -o '"name": "[^"]*"' | cut -d'"' -f4); do
#     curl -sO https://raw.githubusercontent.com/torvalds/linux/master/arch/m68k/fpsp040/$f; done
# ---------------------------------------------------------------------------

FPSP_SRC = os.environ.get("M68K_FPSP040_SRC")
FPSP_ORDER = ("bindec binstr decbin do_func gen_except get_op kernel_ex res_func round sacos sasin satan satanh "
              "scosh setox sgetem sint slog2 slogn smovecr srem_mod scale ssin ssinh stan stanh sto_res stwotox "
              "tbldo util x_bsun x_fline x_operr x_ovfl x_snan x_store x_unfl x_unimp x_unsupp bugfix").split()
# Minimal replacement for the Linux kernel glue (skeleton.S): run in supervisor mode,
# report any "real_*" (unexpected) exception in D7 and stop.
FPSP_GLUE = r"""
#include "fpsp.h"
	.text
	.global real_bsun, real_fline, real_inex, real_operr, real_ovfl, real_snan, real_trace, real_unfl
	.global real_dz, real_unsupp, fpsp_done, fpsp_fmt_error, mem_read, mem_write, fpsp_panic
real_bsun:
real_fline:
real_inex:
real_operr:
real_ovfl:
real_snan:
real_trace:
real_unfl:
real_dz:
real_unsupp:
fpsp_panic:
	movel	#0xdead0000,%d7
	movew	6(%sp),%d7
	jmp	done
fpsp_fmt_error:
	movel	#0xdeadf000,%d7
	jmp	done
fpsp_done:
	rte
mem_write:
mem_read:
	moveb	(%a0)+,(%a1)+
	subql	#1,%d0
	bnes	mem_read
	rts
"""
_fpsp_objs: list[str] | None = None


def build_fpsp() -> list[str]:
    global _fpsp_objs
    if _fpsp_objs is None:
        d = tempfile.mkdtemp(prefix="fpsp040-")
        objs = []
        Path(d, "glue.S").write_text(FPSP_GLUE)
        for name, path in [(n, f"{FPSP_SRC}/{n}.S") for n in FPSP_ORDER] + [("glue", f"{d}/glue.S")]:
            subprocess.run([GCC, "-m68040", "-E", "-x", "assembler-with-cpp", "-I", FPSP_SRC, path,
                            "-o", f"{d}/{name}.i"], check=True, capture_output=True)
            subprocess.run([AS, "-m68040", f"{d}/{name}.i", "-o", f"{d}/{name}.o"], check=True, capture_output=True)
            objs.append(f"{d}/{name}.o")
        _fpsp_objs = objs
    return _fpsp_objs


def _fpsp_vtab() -> str:
    vt = ["fpsp_panic"] * 256
    vt[11], vt[48], vt[51], vt[52], vt[53], vt[54], vt[55] = (
        "fpsp_fline", "fpsp_bsun", "fpsp_unfl", "fpsp_operr", "fpsp_ovfl", "fpsp_snan", "fpsp_unsupp")
    return "    .align 4\nvtab:\n" + "".join(f"    .long {x}\n" for x in vt)


@unittest.skipUnless(FPSP_SRC and GCC and os.path.isdir(FPSP_SRC or ""), "set M68K_FPSP040_SRC (Linux arch/m68k/fpsp040)")
class TestFPSP(FPDiffBase):
    """68040 unimplemented-instruction / unsupported-data-type traps driving the real FPSP."""

    def run_fpsp(self, steps, data: str = "", qemu: bool = True):
        lines = []
        for _label, asm, flags in steps:
            lines += ["fmove.l #0,%fpsr", *asm, f"FSNAP {flags}"]
        src = (FPRELUDE.replace("bra.w main", "lea vtab,%a0\n    movec %a0,%vbr\n    bra.w main")
               + "main:\n" + "\n".join(lines) + "\n    .globl done\n" + EPILOGUE + FVALS_DATA
               + "    .align 4\n" + data + _fpsp_vtab())
        code, syms = assemble(src, objs=build_fpsp())
        if qemu:
            st, _q = self.fcompare(steps, code, syms)
        else:
            st = run_model([(ORG, code)], ORG, syms["done"])
        self.assertEqual(st.d[7] >> 16, 0, f"FPSP took an unexpected exit: d7={st.d[7]:#x}")
        return st

    def test_unimplemented_instructions_emulated_by_fpsp(self):
        ops1 = ["fint", "fintrz", "fsinh", "flognp1", "fetoxm1", "ftanh", "fatan", "fasin", "fatanh", "fsin",
                "ftan", "fetox", "ftwotox", "ftentox", "flogn", "flog10", "flog2", "fcosh", "facos", "fcos",
                "fgetexp", "fgetman"]
        vals = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 16, 17, 19]
        steps = [(f"{op} v{v}", [fload(v, 1), f"{op}.x %fp1,%fp2"], SNAP_NO_ACCRUED) for op in ops1 for v in vals]
        for op in ("fmod", "frem", "fscale"):
            for a in (0, 2, 4, 5, 6, 17):
                for b in (0, 2, 3, 4, 5, 10, 12):
                    # QEMU's FREM quotient byte / inexact differ from the FPSP; values must match
                    steps.append((f"{op} v{a},v{b}", [fload(a, 1), fload(b, 2), f"{op}.x %fp1,%fp2"],
                                  SNAP_NO_FPSR if op == "frem" else SNAP_NO_ACCRUED))
        for k in (0, 0xB, 0xC, 0xD, 0xE, 0xF, 0x30, 0x31, 0x32, 0x33, 0x34, 0x3F, 0x10):
            # FMOVECR: the FPSP sets INEX2/cc for rounded constants, QEMU does not
            steps.append((f"fmovecr {k:#x}", [f"fmovecr #{k},%fp3"], SNAP_NO_FPSR))
        steps.append(("fsincos", [fload(3, 1), "fsincos.x %fp1,%fp4:%fp5"], SNAP_NO_ACCRUED))
        steps.append(("fsin.d (a0)+ / fetox.s #imm", ["lea cbuf,%a0", "move.l #0x3ff00000,(%a0)", "clr.l 4(%a0)",
                                                     "fsin.d (%a0)+,%fp6", "move.l %a0,%d0",
                                                     "fetox.s #0x3f000000,%fp7", "fatan.l #-3,%fp0"],
                      SNAP_NO_ACCRUED))
        self.run_fpsp(steps, "cbuf: .long 0,0,0,0\n")

    def test_unsupported_denormal_inputs_completed_after_fpsp_frestore(self):
        den = [(0x0000, 0x4000000000000000), (0x8000, 0x0000000000012345)]
        data = "dvals:\n" + "".join(f"    .long {e << 16:#010x},{m >> 32:#010x},{m & 0xFFFFFFFF:#010x}\n" for e, m in den)
        steps = []
        for k in range(len(den)):
            for j in (0, 2, 3, 9, 10, 12, 14):
                for op in ("fadd", "fsub", "fmul", "fdiv", "fcmp", "fsadd"):
                    if op == "fsadd" and j in (9, 10):
                        continue      # tiny single-rounded results: QEMU scales them like x87 denormals
                    fl = SNAP_NO_ACCRUED if op == "fcmp" and j == 14 else 0
                    steps.append((f"{op} d{k},v{j}", ["lea dvals,%a3", f"fmovem.x {12 * k}(%a3),%fp1", fload(j, 2),
                                                      f"{op}.x %fp1,%fp2"], fl))
                    steps.append((f"{op} v{j},d{k}", ["lea dvals,%a3", f"fmovem.x {12 * k}(%a3),%fp2", fload(j, 1),
                                                      f"{op}.x %fp1,%fp2"], fl))
            for op in ("fmove", "fabs", "fneg", "ftst") + (("fsqrt",) if k == 0 else ()):
                steps.append((f"{op} d{k}", ["lea dvals,%a3", f"{op}.x {12 * k}(%a3),%fp3" if op != "ftst"
                                             else f"ftst.x {12 * k}(%a3)"], 0))
            for sz in ("s", "d", "x", "l"):
                steps.append((f"fmove.{sz} out d{k}", ["lea dvals,%a3", f"fmovem.x {12 * k}(%a3),%fp4",
                                                       f"fmove.{sz} %fp4,cbuf", f"fmove.{sz} cbuf,%fp5"], SNAP_NO_CC))
        for v in (0x00000001, 0x80400000, 0x007FFFFF):
            steps.append((f"single denormal {v:#x}", ["fmove.l #3,%fp6", f"fadd.s #{v:#x},%fp6",
                                                      f"fmove.s #{v:#x},%fp7"], 0))
        for v in (0x0000000000000001, 0x800FFFFFFFFFFFFF):
            steps.append((f"double denormal {v:#x}", [f"move.l #{v >> 32:#x},cbuf", f"move.l #{v & 0xFFFFFFFF:#x},cbuf+4",
                                                      "fmove.l #3,%fp6", "fmul.d cbuf,%fp6", "fmove.d cbuf,%fp7"], 0))
        self.run_fpsp(steps, data + "cbuf: .long 0,0,0,0\n")

    def test_packed_decimal_via_fpsp(self):
        data = ("pk15: .long 0x00000001,0x50000000,0x00000000\n"
                "pkneg: .long 0xc0020003,0x14159265,0x35897932\n"
                "cbuf: .long 0,0,0,0\ncbuf2: .long 0,0,0,0\n")
        steps = [("packed", ["fmove.p pk15,%fp0", "fmove.p pkneg,%fp1", "fmove.l #2,%fp2", "fadd.p pk15,%fp2",
                             "fmove.p %fp0,cbuf{#3}", "fmove.p %fp1,cbuf2{#-4}", "lea cbuf,%a0",
                             "movem.l (%a0),%d0-%d2", "lea cbuf2,%a0", "movem.l (%a0),%d3-%d5"], 0)]
        st = self.run_fpsp(steps, data, qemu=False)
        self.assertEqual(st.fp[0], 0x3FFFC000000000000000)                    # 1.5
        self.assertEqual(st.fp[1] >> 60, 0xBFFA8)                             # -3.14159...e-2
        self.assertEqual(st.fp[2], 0x4000E000000000000000)                    # 3.5
        self.assertEqual(st.d[:3], [0x00000001, 0x50000000, 0])               # 1.50E+0  (k = 3)
        self.assertEqual(st.d[3:6], [0xC0020003, 0x14000000, 0])              # -3.14E-2 (k = -4)


# ---------------------------------------------------------------------------
# Unit tests (model only)
# ---------------------------------------------------------------------------

UNIT_PRELUDE = """
    .text
    .globl _start
_start:
    lea 0x3f000,%sp
    lea vtab,%a0
    movec %a0,%vbr
    lea 0x40000,%a6
    bra.w main
"""


def _unit_vtab(handlers: dict[int, str], default: str = "unexpected") -> str:
    return "    .align 4\nvtab:\n" + "".join(f"    .long {handlers.get(k, default)}\n" for k in range(256))


@unittest.skipUnless(HAVE_BINUTILS, "needs m68k-elf binutils")
class UnitBase(unittest.TestCase):
    def build(self, body: str, handlers: dict[int, str], extra: str = "", **kw):
        src = (UNIT_PRELUDE + "main:\n" + body + "\ndone:\n    bra.s done\nunexpected:\n    move.l #0xbad0bad0,%d7\n"
               "    move.w 6(%sp),%d6\n    bra.s done\n" + extra + _unit_vtab(handlers))
        code, syms = assemble(src)
        st = make_state([(ORG, code)], ORG, **kw)
        return st, syms

    def run_to(self, st, pc: int, budget: int = 200000):
        e = m68k_040.engine(st)
        for _ in range(budget):
            if st.pc == pc:
                return
            _n, ex = e.run(1)
            if ex is not None:
                self.fail(f"model stopped: {ex}")
        self.fail("budget exhausted")

    def mem32(self, st, a: int, n: int = 1):
        return list(struct.unpack(f">{n}I", bytes(st.ram[a:a + 4 * n])))



class TestUnits(UnitBase):
    # -- FPU traps ---------------------------------------------------------------

    def test_unimplemented_fp_instruction_frame_and_fsave_unimp_frame(self):
        body = """
    fmove.l #-2,%fp2
    lea buf,%a0
    fsin.d (%a0)+,%fp2
after:
    move.l %a0,%d1
"""
        extra = """
h11:
    movem.l (%sp),%d2-%d4            | SR/PC, PC/fmt, EA
    fmove.l %fpiar,%d5
    fsave -(%sp)
    lea (%sp),%a1
    movem.l (%a1),%d0/%a2-%a5        | first 20 bytes of the 52-byte frame
    lea 0x40000,%a3
    moveq #12,%d0
1:  move.l (%a1)+,(%a3)+
    dbra %d0,1b
    lea 52(%sp),%sp
    rte
    .align 4
buf: .long 0x3ff00000,0
"""
        st, syms = self.build(body, {11: "h11"}, extra)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[7], 0)
        sr_pc, pc_fmt, ea = st.d[2], st.d[3], st.d[4]
        self.assertEqual(((sr_pc & 0xFFFF) << 16) | (pc_fmt >> 16), syms["after"], "stacked PC = next insn")
        self.assertEqual(pc_fmt & 0xFFFF, 0x202C, "format $2, vector 11")
        self.assertEqual(ea, syms["buf"], "EA field")
        self.assertEqual(st.d[1], syms["buf"] + 8, "(An)+ side effect kept")
        self.assertEqual(st.d[5], syms["after"] - 4, "FPIAR = faulting instruction")
        fr = bytes(st.ram[0x40000:0x40000 + 52])
        self.assertEqual(fr[:4], b"\x41\x30\x00\x00")
        self.assertEqual(int.from_bytes(fr[16:18], "big"), 0x550E)              # CMDREG1B = ext word
        self.assertEqual(fr[12], 0x10)                                           # STAG: norm, ete15
        self.assertEqual(fr[20], 0x00)                                           # DTAG: -2.0 normal
        self.assertEqual(fr[25] & 0x20, 0x20)                                    # U flag
        self.assertEqual(fr[40:52].hex(), "3fff00008000000000000000")            # ETEMP = 1.0
        self.assertEqual(fr[28:40].hex(), "c00000008000000000000000")            # FPTEMP = -2.0
        self.assertEqual(st.fp[2], 0xC0008000000000000000, "destination untouched")

    def test_fmovecr_and_unknown_opmodes(self):
        body = """
    .short 0xf201,0x5c00             | FMOVECR with a non-zero <ea> field: plain F-line
l1:
    fmovecr #0,%fp0                  | FMOVECR: unimplemented (format $2)
l2:
    .short 0xf200,0x0005             | opmode $05: unimplemented on the 040
l3:
"""
        extra = """
h11:
    move.w 6(%sp),(%a6)+
    move.l 2(%sp),(%a6)+
    cmp.w #0x002c,6(%sp)
    bne.s 1f
    addq.l #4,2(%sp)                 | format $0 F-line: skip the instruction
1:  rte                              | format $2: PC already points past it
"""
        st, syms = self.build(body, {11: "h11"}, extra)
        self.run_to(st, syms["done"])
        log = bytes(st.ram[0x40000:0x40000 + 18])
        recs = [struct.unpack(">HI", log[k:k + 6]) for k in range(0, 18, 6)]
        self.assertEqual(recs[0], (0x002C, syms["l1"] - 4))
        self.assertEqual(recs[1], (0x202C, syms["l2"]))
        self.assertEqual(recs[2], (0x202C, syms["l3"]))

    def test_unsupported_data_type_frame_and_frestore_completion(self):
        body = """
    fmove.l #3,%fp1
    fadd.x den,%fp1
after:
    nop
"""
        extra = """
h55:
    move.l (%sp),%d2
    move.l 4(%sp),%d3
    fsave -(%sp)
    move.l (%sp),%d4
    move.b 72(%sp),%d5               | E_BYTE
    bclr #2,72(%sp)                  | clear E1: the FPSP would normalise ETEMP here
    move.l #0x3fff0000,88(%sp)       | ETEMP := 1.0 (pretend the denormal was 1.0)
    move.l #0x80000000,92(%sp)
    clr.l 96(%sp)
    frestore (%sp)+                  | completes FADD: fp1 = 3 + 1
    rte
    .align 4
den: .long 0x00000000,0x40000000,0
"""
        st, syms = self.build(body, {55: "h55"}, extra)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[7], 0)
        self.assertEqual(((st.d[2] & 0xFFFF) << 16) | (st.d[3] >> 16), syms["after"], "PC = next instruction")
        self.assertEqual(st.d[3] & 0xFFFF, 0x00DC, "format $0, vector 55")
        self.assertEqual(st.d[4], 0x41600000, "BUSY frame")
        self.assertEqual(st.d[5] & 0x04, 0x04, "E1")
        self.assertEqual(st.fp[1], 0x4001_8000000000000000, "completed after FRESTORE")

    def test_frestore_null_idle_and_privilege(self):
        body = """
    fmove.l #5,%fp3
    fmove.l #0x30,%fpcr
    fsave -(%sp)
    move.l (%sp)+,%d1                | idle frame
    clr.l -(%sp)
    frestore (%sp)+                  | null frame: FPU reset
    fmove.l %fpcr,%d2
    move.l #0x12340000,-(%sp)
    frestore (%sp)+                  | bad version: format error
    andi.w #0xdfff,%sr               | user mode
    fsave -(%sp)                     | privilege violation
"""
        extra = """
h14:
    move.w 6(%sp),%d3
    addq.l #2,2(%sp)
    rte
h8:
    move.w 6(%sp),%d4
    bra done
"""
        st, syms = self.build(body, {14: "h14", 8: "h8"}, extra)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[1], 0x41000000)
        self.assertEqual(st.d[2], 0)
        self.assertEqual(st.fp[3], m68k_frontend_FP_NAN())
        self.assertEqual(st.d[3] & 0xFFF, 14 * 4)
        self.assertEqual(st.d[4] & 0xFFF, 8 * 4)

    def test_bsun_fdbcc_and_ftrapcc(self):
        body = """
    fmove.l #0x01000000,%fpsr        | NaN condition code
    fbueq 1f                         | non-signalling: no BSUN
1:  fmove.l %fpsr,%d1
    fbsf 2f                          | signalling predicate, BSUN disabled: status only
2:  fmove.l %fpsr,%d2
    fmove.l #0x8000,%fpcr            | enable BSUN
    fbgt 3f
3:  fmove.l #0,%fpcr
    fmove.l #0x04000000,%fpsr        | Z
    moveq #5,%d5
    moveq #0,%d6
4:  addq.l #1,%d6
    fdbeq %d5,4b                     | condition true: falls through at once
    moveq #3,%d5
5:  addq.l #1,%d6
    fdbne %d5,5b                     | condition false: loops until counter -1
"""
        extra = """
h48:
    move.w 6(%sp),%d3
    move.l 2(%sp),%d4
    addq.l #4,2(%sp)
    rte
"""
        st, syms = self.build(body, {48: "h48"}, extra)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[1] & 0xFFFF, 0)
        self.assertEqual(st.d[2] & 0xFFFF, 0x8080, "BSUN + IOP")
        self.assertEqual(st.d[3] & 0xFFF, 48 * 4)
        self.assertEqual(st.d[6], 1 + 4)
        self.assertEqual(st.d[5] & 0xFFFF, 0xFFFF)

    # -- integer / system -------------------------------------------------------

    def test_address_error_bus_error_restart(self):
        class Bus:
            def __init__(self, ram):
                self.ram = ram
                self.fail = {0x200000}

            def _chk(self, a, n, w):
                if a in self.fail:
                    raise BusError(a, w, n)

            def read_u8(self, a, kind="load"):
                self._chk(a, 1, False)
                return self.ram[a]

            def read_u16(self, a, kind="load"):
                self._chk(a, 2, False)
                return int.from_bytes(self.ram[a:a + 2], "big")

            def read_u32(self, a, kind="load"):
                self._chk(a, 4, False)
                return int.from_bytes(self.ram[a:a + 4], "big")

            def write_u8(self, a, v, kind="store"):
                self._chk(a, 1, True)
                self.ram[a] = v

            def write_u16(self, a, v, kind="store"):
                self._chk(a, 2, True)
                self.ram[a:a + 2] = v.to_bytes(2, "big")

            def write_u32(self, a, v, kind="store"):
                self._chk(a, 4, True)
                self.ram[a:a + 4] = v.to_bytes(4, "big")
        body = """
    lea odd,%a0
    jmp (%a0)                        | address error (odd target)
back:
    move.l #0x11223344,0x200000      | bus error, retried after the handler
    move.l 0x200000,%d2
"""
        extra = """
h3:
    move.w 6(%sp),%d0
    move.l 8(%sp),%d1                | address field
    move.l #back,2(%sp)
    rte
h2:
    move.w 6(%sp),%d3
    move.w 12(%sp),%d4               | SSW
    move.l 20(%sp),%d5               | fault address
    clr.l bus_fail
    rte
    .align 4
bus_fail: .long 1
odd = back+1
"""
        st, syms = self.build(body, {3: "h3", 2: "h2"}, extra, ram_size=0x300000)
        bus = Bus(st.ram)
        st.bus = bus
        e = m68k_040.engine(st)
        for _ in range(1000):
            if st.pc == syms["done"]:
                break
            if st.pc == syms["h2"]:
                bus.fail.clear()
            _n, ex = e.run(1)
            self.assertIsNone(ex)
        self.assertEqual(st.d[0] & 0xF0FF, 0x200C)
        self.assertEqual(st.d[1], syms["back"] + 1)
        self.assertEqual(st.d[3] & 0xF0FF, 0x7008)
        self.assertEqual(st.d[4] & 0x0160, 0x0000, "write, long")
        self.assertEqual(st.d[5], 0x200000)
        self.assertEqual(st.d[2], 0x11223344)

    def test_interrupts_master_stack_stop_and_rte(self):
        body = """
    move.l #0x30000,%d0
    movec %d0,%msp
    ori.w #0x1000,%sr                 | M=1: interrupts build a throwaway frame on the ISP
    andi.w #0xf8ff,%sr               | IPL 0
    move.l %sp,%d1
    stop #0x3000
    nop
"""
        extra = """
h26:
    move.l %sp,%d2
    move.w %sr,%d3
    movec %msp,%d4
    move.l %d4,%a0
    move.w 6(%a0),%d5                | format/vector of the MSP frame
    rte
"""
        st, syms = self.build(body, {26: "h26"}, extra)
        e = m68k_040.engine(st)
        while st.pc != syms["main"] + 0x24 and not st.halted:
            e.run(1)
        n, ex = e.run(1)
        self.assertEqual(ex.op, "stop")
        st.pending_ipl = 2
        self.run_to(st, syms["h26"] + 2)
        st.pending_ipl = 0
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[3] & 0x3700, 0x2200, "S=1, M=0, IPL=2")
        self.assertEqual(st.d[5], 0x0068, "format $0 vector 26 on the MSP")
        self.assertEqual(st.d[2], 0x3F000 - 8, "throwaway format $1 frame on the ISP")
        self.assertEqual(st.sr & 0x1000, 0x1000, "RTE through the throwaway frame restores M")

    def test_self_modifying_code_and_cache_hooks(self):
        body = """
    moveq #0,%d0
    moveq #2,%d7
1:  move.w #0x5280,patch             | addq.l #1,%d0
patch:
    nop
    move.w #0x5480,patch             | addq.l #2,%d0 for the next round
    dbra %d7,1b
    cinva %bc
    cpushl %dc,(%a0)
    moveq #0,%d7
"""
        st, syms = self.build(body, {})
        calls = []
        st.on_cache_flush = lambda scope, addr: calls.append(scope)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[0], 3, "each round executes the freshly written instruction")
        self.assertTrue(calls)
        # external write + invalidate_code()
        st2, syms2 = self.build("    moveq #1,%d0\nl:\n    moveq #5,%d1\n    nop\nl2:\n", {})
        self.run_to(st2, syms2["l2"])
        st2.ram[syms2["l"]:syms2["l"] + 2] = bytes.fromhex("7209")      # moveq #9,%d1
        st2.invalidate_code(syms2["l"], 2)
        st2.pc = syms2["l"]
        self.run_to(st2, syms2["l2"])
        self.assertEqual(st2.d[1], 9)

    def test_pack_unpk_known_answers(self):
        body = """
    move.w #0x0102,%d0
    pack %d0,%d1,#0
    move.b #0x34,%d2
    unpk %d2,%d3,#0x3030
    lea src+2,%a0
    lea dst+1,%a1
    pack -(%a0),-(%a1),#0x0000
    move.b dst,%d4
"""
        extra = "src: .byte 0x05,0x06\ndst: .byte 0,0\n"
        st, syms = self.build(body, {}, extra)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[1] & 0xFF, 0x12)
        self.assertEqual(st.d[3] & 0xFFFF, 0x3334)
        self.assertEqual(st.d[4] & 0xFF, 0x56)

    def test_clone_and_68000_mode_rejects_020_opcodes(self):
        st = make_state([(ORG, bytes.fromhex("49c0"))], ORG)        # extb.l %d0
        st.d[0] = 0x80
        st.vbr = 0x1234
        st.fp[3] = 0x3FFF8000000000000000
        c = st.clone()
        self.assertEqual((c.cpu_model, c.vbr, c.fp[3]), ("68040", 0x1234, st.fp[3]))
        m68k_040.engine(st).run(1)
        self.assertEqual(st.d[0], 0xFFFFFF80)
        old = State(ram=bytearray(0x10000), pc=ORG)
        old.ram[ORG:ORG + 2] = bytes.fromhex("49c0")
        ex = step(old, Reference())
        self.assertEqual(ex.op, "trap")


def m68k_frontend_FP_NAN() -> int:
    from m68k_frontend import FP_RESET_NAN
    return FP_RESET_NAN


@unittest.skipUnless(HAVE_BINUTILS, "needs m68k-elf binutils")
class TestMMUUnits(UnitBase):
    def test_8k_pages_indirect_descriptor_and_used_modified_bits(self):
        body = """
    move.l #0x0000c000,%d0
    movec %d0,%itt0
    movec %d0,%dtt0                  | 0x00xxxxxx transparent
    move.l #0x80000,%d0
    movec %d0,%urp
    movec %d0,%srp
    move.l #0xc000,%d0
    movec %d0,%tc                    | enable, 8K pages
    pflusha
    move.l 0x10002468,%d1            | page 0 (direct)
    move.l #0xcafef00d,0x10003ff0    | same page, write -> M bit
    move.l 0x1000600c,%d2            | page 3 (indirect descriptor)
    lea 0x10002000,%a0
    ptestr (%a0)
    movec %mmusr,%d3
    moveq #0,%d0
    movec %d0,%tc
"""
        st, syms = self.build(body, {})
        r = st.ram

        def put(a, v):
            r[a:a + 4] = v.to_bytes(4, "big")
        L = 0x10002468
        put(0x80000 + ((L >> 25) & 0x7F) * 4, 0x81000 | 2)
        put(0x81000 + ((L >> 18) & 0x7F) * 4, 0x82000 | 2)
        put(0x82000 + ((L >> 13) & 0x1F) * 4, 0x0A0000 | 1)          # page 1 -> phys 0xA0000
        put(0x82000 + ((0x1000600C >> 13) & 0x1F) * 4, 0x83000 | 2)  # page 3 -> indirect
        put(0x83000, 0x0C0000 | 1)                                    # -> phys 0xC0000
        put(0x0A0000 + 0x0468, 0x11111111)
        put(0x0C0000 + 0x000C, 0x33333333)
        self.run_to(st, syms["done"])
        self.assertEqual(st.d[1], 0x11111111)
        self.assertEqual(self.mem32(st, 0x0A0000 + 0x1FF0)[0], 0xCAFEF00D)
        self.assertEqual(st.d[2], 0x33333333)
        pd = self.mem32(st, 0x82000 + ((L >> 13) & 0x1F) * 4)[0]
        self.assertEqual(pd & 0x18, 0x18, "U and M set in the page descriptor")
        self.assertEqual(self.mem32(st, 0x83000)[0] & 0x08, 0x08, "U set in the indirect target")
        self.assertEqual(st.d[3] & 0xFFFFE000, 0x0A0000, "MMUSR physical address")
        self.assertEqual(st.d[3] & 1, 1, "MMUSR R")


class TestCWorkloads(DiffBase):
    def test_c_int64_math_bitfields_and_sorting(self):
        if not GCC:
            self.skipTest("needs m68k-elf-gcc")
        csrc = r"""
typedef unsigned long long u64; typedef long long s64; typedef unsigned long u32;
struct bf { unsigned a:3; signed b:7; unsigned c:13; unsigned d:9; } __attribute__((packed));
volatile u32 out[64];
static u64 rng = 0x123456789abcdefULL;
static u64 next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static void isort(s64 *v, int n) { for (int i = 1; i < n; ++i) { s64 x = v[i]; int j = i - 1; while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; } v[j + 1] = x; } }
void work(void) {
    s64 v[24]; struct bf b[8]; u64 h = 1469598103934665603ULL; u32 k = 0;
    for (int i = 0; i < 24; ++i) v[i] = (s64)next() >> (i & 15);
    isort(v, 24);
    for (int i = 0; i < 24; ++i) { h ^= (u64)v[i]; h *= 1099511628211ULL; }
    u64 q = h / 0x1234567ULL, r = h % 0x89abcdefULL; s64 sq = (s64)h / -77LL;
    for (int i = 0; i < 8; ++i) { b[i].a = i * 3; b[i].b = -i * 9; b[i].c = i * 1000 + 7; b[i].d = 511 - i; }
    for (int i = 0; i < 8; ++i) k = k * 31 + b[i].a + (u32)b[i].b + b[i].c * 3 + b[i].d;
    out[0] = (u32)(h >> 32); out[1] = (u32)h; out[2] = (u32)(q >> 32); out[3] = (u32)q;
    out[4] = (u32)(r >> 32); out[5] = (u32)r; out[6] = (u32)((u64)sq >> 32); out[7] = (u32)sq; out[8] = k;
    out[9] = (u32)(v[0] >> 32); out[10] = (u32)v[23]; out[11] = __builtin_clzll(h | 1) + __builtin_popcountll(q);
}
"""
        start = """
    .text
    .globl _start
_start:
    lea 0x3f000,%sp
    jsr work
done:
    bra.s done
"""
        code, syms = compile_c(csrc.replace("__builtin_clzll(h | 1) + __builtin_popcountll(q)", "(u32)(h % 1000003)"),
                               start)
        blobs = [(ORG, code)]
        out = syms["out"]
        q, qmem = run_qemu(blobs, ORG, syms["done"], [(out, 256)])
        st = run_model(blobs, ORG, syms["done"])
        self.assertEqual(bytes(st.ram[out:out + 256]).hex(), qmem[out].hex())
        self.assertEqual([hex(x) for x in st.d], [hex(x) for x in q["d"]])
        self.assertEqual([hex(x) for x in st.a], [hex(x) for x in q["a"]])
