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


def assemble(src: str, org: int = ORG) -> tuple[bytes, dict[str, int]]:
    d = tempfile.mkdtemp()
    try:
        Path(d, "a.s").write_text(src)
        subprocess.run([AS, "-m68040", "-o", f"{d}/a.o", f"{d}/a.s"], check=True, capture_output=True, text=True)
        subprocess.run([LD, "-Ttext", hex(org), "-e", hex(org), "-o", f"{d}/a.elf", f"{d}/a.o"],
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
