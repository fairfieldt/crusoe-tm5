#!/usr/bin/env python3
"""Stage-2 native TM5800 68040 core (`build_m68k_stage2_binary(cpu040=True)`) vs QEMU m68040.

Every program is assembled with `m68k-elf-as -m68040` (or compiled with `m68k-elf-gcc
-m68040`), run in flat mode on `qemu-system-tm5 -M vaio-c1msx` (guest PA 0..4 MiB = RAM, the
flat platform stubs, STOP with no interrupt source = report + exit) and on
`qemu-system-m68k -M virt -cpu m68040 -m 4M` (QMP `info registers` + `pmemsave`), and the
architectural state is compared: D0-D7, A0-A7, PC, SR, USP/ISP/MSP, VBR, SFC/DFC, TC, MMUSR,
FP0-FP7 (80-bit), FPCR/FPSR and a RAM window. Each binary also passes `audit_tm5_blob`.

Run:
  QEMU_TM5=/Users/fairfieldt/dev/crusoe-tm5/qemu/build/qemu-system-tm5 \
    PYTHONPATH=tm5 python3 -m unittest -v test_m68k040_stage2
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from m68k040_stage2 import FLAT_CFG_MAGIC, M040_CODE_BASE, build_m68k040_binary
from m68k_stage2_cms import build_m68k_stage2_binary, build_mac_config
from test_m68k_stage2_cms import (
    DEFAULT_QEMU,
    EVIDENCE_DIR,
    build_m68k_boot_disk,
    ensure_vaio_mbr_snapshot,
    run_m68k_on_tm5,
)
from test_vaio_real_silicon_audit import audit_tm5_blob

QEMU_M68K = shutil.which("qemu-system-m68k")
M68K_AS = shutil.which("m68k-elf-as")
M68K_GCC = shutil.which("m68k-elf-gcc")
M68K_LD = shutil.which("m68k-elf-ld")
M68K_OBJCOPY = shutil.which("m68k-elf-objcopy")

ORG = 0x1000
STACK = 0x8000
IMG_SIZE = 0x40000
DUMP = (0x20000, 0x100)                # RAM window compared after every program

_BIN_CACHE: dict[str, bytes] = {}


def stage2_040() -> bytes:
    if "flat" not in _BIN_CACHE:
        raw, _ = build_m68k_stage2_binary(cpu040=True)
        _BIN_CACHE["flat"] = raw
    return _BIN_CACHE["flat"]


def assemble(src: str, *, org: int = ORG) -> bytes:
    """Assemble 68040 GNU-as source (entry `_start` first) into a flat binary based at `org`."""
    with tempfile.TemporaryDirectory(prefix="m040-as-") as td:
        p = Path(td)
        (p / "t.s").write_text(src)
        subprocess.run([M68K_AS, "-m68040", "-o", str(p / "t.o"), str(p / "t.s")], check=True)
        subprocess.run([M68K_LD, "-Ttext", hex(org), "-e", "_start", "-o", str(p / "t.elf"), str(p / "t.o")],
                       check=True)
        subprocess.run([M68K_OBJCOPY, "-O", "binary", str(p / "t.elf"), str(p / "t.bin")], check=True)
        return (p / "t.bin").read_bytes()


def compile_c(csrc: str, *, org: int = ORG, opt: str = "-O2") -> tuple[bytes, int]:
    """Compile a freestanding C program with m68k-elf-gcc -m68040 (crt0 sets SP, calls main, STOPs).

    Returns (flat binary based at `org`, entry address of `_start`)."""
    crt0 = f"""
    .text
    .globl _start
_start:
    lea {STACK:#x},%sp
    jsr main
    move.l %d0,0x{DUMP[0]:x}
    stop #0x2700
"""
    with tempfile.TemporaryDirectory(prefix="m040-cc-") as td:
        p = Path(td)
        (p / "crt0.s").write_text(crt0)
        (p / "prog.c").write_text(csrc)
        subprocess.run([M68K_AS, "-m68040", "-o", str(p / "crt0.o"), str(p / "crt0.s")], check=True)
        subprocess.run([M68K_GCC, "-m68040", opt, "-ffreestanding", "-fno-builtin", "-nostdlib", "-c",
                        "-o", str(p / "prog.o"), str(p / "prog.c")], check=True)
        libgcc = subprocess.run([M68K_GCC, "-m68040", "-print-libgcc-file-name"], check=True,
                                capture_output=True, text=True).stdout.strip()
        subprocess.run([M68K_LD, "-Ttext", hex(org), "-e", "_start", "-o", str(p / "t.elf"),
                        str(p / "crt0.o"), str(p / "prog.o"), libgcc], check=True)
        subprocess.run([M68K_OBJCOPY, "-O", "binary", str(p / "t.elf"), str(p / "t.bin")], check=True)
        nm = subprocess.run([M68K_GCC.replace("gcc", "nm"), str(p / "t.elf")], check=True,  # type: ignore[union-attr]
                            capture_output=True, text=True).stdout
        entry = int(re.search(r"^([0-9a-f]+) T _start$", nm, re.M).group(1), 16)  # type: ignore[union-attr]
        return (p / "t.bin").read_bytes(), entry


def make_image(code: bytes, *, entry: int = ORG, extra: list[tuple[int, bytes]] | None = None) -> bytearray:
    img = bytearray(IMG_SIZE)
    struct.pack_into(">II", img, 0, STACK, entry)
    img[ORG:ORG + len(code)] = code
    for addr, blob in extra or []:
        img[addr:addr + len(blob)] = blob
    return img


# ----------------------------------------------------------------------------- TM5 side

_HEX = r"([0-9A-Fa-f]{8})"


def parse_040_report(serial: str) -> dict[str, object] | None:
    m = re.search(r"M68K:(STOP|DONE) PC=" + _HEX + r" SR=" + _HEX + r" D0=" + _HEX + " D1=" + _HEX
                  + " D2=" + _HEX + " D3=" + _HEX + " A7=" + _HEX + " RET=" + _HEX, serial)
    if not m:
        return None
    r: dict[str, object] = {"kind": m.group(1), "pc": int(m.group(2), 16), "sr": int(m.group(3), 16),
                            "ret": int(m.group(9), 16)}
    d = [0] * 8
    a = [0] * 8
    for i in range(4):
        d[i] = int(m.group(4 + i), 16)
    a[7] = int(m.group(8), 16)
    m2 = re.search(r"M68K:REGS((?: [DA]\d=[0-9A-Fa-f]{8})+)", serial)
    assert m2 is not None, serial
    for name, val in re.findall(r"([DA]\d)=([0-9A-Fa-f]{8})", m2.group(1)):
        (d if name[0] == "D" else a)[int(name[1])] = int(val, 16)
    r["d"], r["a"] = d, a
    m3 = re.search(r"M68K:CTRL((?: [A-Z]+=[0-9A-Fa-f]{8})+)", serial)
    assert m3 is not None, serial
    for name, val in re.findall(r"([A-Z]+)=([0-9A-Fa-f]{8})", m3.group(1)):
        r[name.lower()] = int(val, 16)
    m4 = re.search(r"M68K:FP((?: [0-9A-Fa-f]{24})+)", serial)
    assert m4 is not None, serial
    fps = re.findall(r"[0-9A-Fa-f]{24}", m4.group(1))
    r["fp"] = [(int(x[:8], 16) & 0xFFFF, int(x[8:], 16)) for x in fps]
    m5 = re.search(r"M68K:MEM ([0-9A-Fa-f]{8}):([0-9A-Fa-f]*)", serial)
    r["mem"] = bytes.fromhex(m5.group(2)) if m5 else b""
    return r


def run_tm5_040(
    img: bytes,
    *,
    max_insns: int = 2_000_000,
    poll_every: int = 1000,
    dump: tuple[int, int] = DUMP,
    timer_level: int = 0,
    timer_period: int = 0,
    timeout_s: float = 60.0,
) -> tuple[dict[str, object] | None, dict[str, object]]:
    code = stage2_040()
    cfg = build_mac_config(mode=0, max_insns=max_insns, vbl_every=poll_every, init_pc=0, init_sp=0)
    cfg += struct.pack("<16I", FLAT_CFG_MAGIC, 4 << 20, dump[0], dump[1], timer_level, timer_period,
                       *([0] * 10))
    disk = build_m68k_boot_disk(stage2_code=code, config_bytes=cfg, guest_ram_init=bytes(img))
    snap = ensure_vaio_mbr_snapshot(stage2_code=build_m68k_stage2_binary()[0])
    res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=snap, timeout_s=timeout_s,
                          stop_marker=b"M68K:END")
    return parse_040_report(str(res["serial"])), res


# ----------------------------------------------------------------------------- QEMU side


def run_qemu_040(img: bytes, *, dump: tuple[int, int] = DUMP, settle_s: float = 0.25) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="m040-q-") as td:
        bin_path = Path(td) / "img.bin"
        dump_path = Path(td) / "dump.bin"
        bin_path.write_bytes(img)
        proc = subprocess.Popen(
            [QEMU_M68K, "-M", "virt", "-cpu", "m68040", "-m", "4M",
             "-device", f"loader,file={bin_path},addr=0x0,force-raw=on",
             "-device", f"loader,addr={struct.unpack_from('>I', img, 4)[0]:#x},cpu-num=0",
             "-display", "none", "-S", "-qmp", "stdio"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdin is not None and proc.stdout is not None

        def qmp(execute: str, arguments: dict | None = None) -> dict:
            msg: dict = {"execute": execute}
            if arguments is not None:
                msg["arguments"] = arguments
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            while True:
                resp = json.loads(proc.stdout.readline())
                if "return" in resp or "error" in resp:
                    return resp

        json.loads(proc.stdout.readline())
        qmp("qmp_capabilities")
        # The QEMU loader sets PC only; mirror the 68040 reset SSP fetch.
        qmp("cont")
        time.sleep(settle_s)
        qmp("stop")
        txt = qmp("human-monitor-command", {"command-line": "info registers"})["return"]
        qmp("pmemsave", {"val": dump[0], "size": dump[1], "filename": str(dump_path)})
        mem = dump_path.read_bytes()
        qmp("quit")
        proc.wait(timeout=5)
        for s in (proc.stdin, proc.stdout, proc.stderr):
            if s is not None:
                s.close()
    r: dict[str, object] = {"mem": mem, "txt": txt}
    d = [0] * 8
    a = [0] * 8
    fp: list[tuple[int, int]] = [(0, 0)] * 8
    for m in re.finditer(r"D(\d) = ([0-9a-f]{8})\s+A(\d) = ([0-9a-f]{8})\s+F(\d) = ([0-9a-f]{4}) ([0-9a-f]{16})", txt):
        d[int(m.group(1))] = int(m.group(2), 16)
        a[int(m.group(3))] = int(m.group(4), 16)
        fp[int(m.group(5))] = (int(m.group(6), 16), int(m.group(7), 16))
    r["d"], r["a"], r["fp"] = d, a, fp
    m = re.search(r"PC = ([0-9a-f]{8})\s+SR = ([0-9a-f]{4})", txt)
    assert m, txt
    r["pc"], r["sr"] = int(m.group(1), 16), int(m.group(2), 16)
    m = re.search(r"FPSR = ([0-9a-f]{8})", txt)
    r["fpsr"] = int(m.group(1), 16) if m else 0
    m = re.search(r"FPCR =\s+([0-9a-f]{4})", txt)
    r["fpcr"] = int(m.group(1), 16) if m else 0
    m = re.search(r"A7\(MSP\) = ([0-9a-f]{8}).*A7\(USP\) = ([0-9a-f]{8}).*A7\(ISP\) = ([0-9a-f]{8})", txt)
    assert m, txt
    r["msp"], r["usp"], r["isp"] = (int(m.group(i), 16) for i in (1, 2, 3))
    # QEMU prints the stale banked copy for the active stack: use A7 instead
    sr = int(r["sr"])  # type: ignore[arg-type]
    act = "usp" if not sr & 0x2000 else ("msp" if sr & 0x1000 else "isp")
    r[act] = a[7]
    m = re.search(r"VBR = 0x([0-9a-f]+)", txt)
    r["vbr"] = int(m.group(1), 16) if m else 0
    m = re.search(r"SFC = (\d) DFC (\d)", txt)
    if m:
        r["sfc"], r["dfc"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"TCR ([0-9a-f]{8}) URP ([0-9a-f]{8}) SRP ([0-9a-f]{8})", txt)
    if m:
        r["tc"], r["urp"], r["srp"] = (int(m.group(i), 16) for i in (1, 2, 3))
    m = re.search(r"MMUSR ([0-9a-f]{8})", txt)
    if m:
        r["mmusr"] = int(m.group(1), 16)
    return r


# ----------------------------------------------------------------------------- Python reference


def run_ref_040(img: bytes, *, dump: tuple[int, int] = DUMP, budget: int = 2_000_000) -> dict[str, object] | None:
    """Python 68040 reference (`m68k_frontend.State(cpu_model="68040")`), if available."""
    try:
        import m68k_040
        from m68k_frontend import Reference, State, run
    except ImportError:
        return None
    st = State(ram=bytearray(img), cpu_model="68040", dispatch_exceptions=True)
    m68k_040.reset(st)
    ex = run(st, Reference(), budget=budget)
    sr = st.sr
    r: dict[str, object] = {"d": list(st.d), "a": list(st.a), "pc": st.pc, "sr": sr, "exit": ex,
                            "mem": bytes(st.ram[dump[0]:dump[0] + dump[1]]), "vbr": st.vbr,
                            "usp": st.usp, "isp": st.isp, "msp": st.msp, "sfc": st.sfc, "dfc": st.dfc,
                            "tc": st.tc, "mmusr": st.mmusr, "fpcr": st.fpcr, "fpsr": st.fpsr,
                            "fp": [((x >> 64) & 0xFFFF, x & ((1 << 64) - 1)) for x in st.fp],
                            "txt": f"ref exit={ex} pc={st.pc:#x} sr={sr:#x}"}
    act = "usp" if not sr & 0x2000 else ("msp" if sr & 0x1000 else "isp")
    r[act] = st.a[7]
    return r



# ----------------------------------------------------------------------------- programs

PROG_MOVEM_PREDEC_BASE = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20040,%a2
    moveq #0x11,%d1
    movem.l %d1/%a2,-(%a2)
    lea 0x20080,%a3
    movem.w %d1/%a3,-(%a3)
    move.l %sp,%a6
    lea 0x200c0,%sp
    movem.l %d1/%sp,-(%sp)
    move.l %sp,%d7
    move.l %a6,%sp
    stop #0x2700
"""


PROG_EA = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a0
    lea tab,%a1
    moveq #3,%d1
    move.l (%a1,%d1.l*4),(%a0)+
    move.l (-4,%a1,%d1.w*4),(%a0)+
    move.l (0x100,%a1,%d1.l*8),(%a0)+
    lea (0x12345678,%a1,%d1.l*2),%a2
    move.l %a2,(%a0)+
    move.l ([ptrs-tab,%a1]),(%a0)+
    move.l ([ptrs-tab,%a1],%d1.l*4,0),(%a0)+
    move.l ([ptrs-tab,%a1,%d1.l*4],-4),(%a0)+
    move.l ([ptrs,%pc]),(%a0)+
    move.l ([ptrs,%pc],%d1.w*2,8),(%a0)+
    move.l (tab,%pc,%d1.l*4),(%a0)+
    move.l (tab,%za1,%d1.l*4),(%a0)+
    lea ([8,%a1],%zd1),%a3
    move.l %a3,(%a0)+
    lea ([ptrs]),%a4
    move.l %a4,(%a0)+
    move.w #-2,%d2
    move.l (8,%a1,%d2.w),(%a0)+
    move.l #-8,%d2
    move.l (12,%a1,%d2.l*1),(%a0)+
    move.l (%a1)+,%d4
    move.l -(%a1),%d5
    move.b (%a1)+,%d6
    stop #0x2700
    .align 4
tab: .long 0x11111111,0x22222222,0x33333333,0x44444444,0x55555555,0x66666666,0x77777777,0x88888888
ptrs: .long tab+16, tab+20, tab+24, tab+28
"""

PROG_MULDIV = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a0
    move.l #0x12345678,%d0
    move.l #0x9abcdef0,%d1
    move.l %d0,%d2
    mulu.l %d1,%d2
    move.l %d2,(%a0)+
    move.w %sr,(%a0)+
    move.l %d0,%d2
    mulu.l %d1,%d3:%d2
    move.l %d2,(%a0)+
    move.l %d3,(%a0)+
    move.w %sr,(%a0)+
    move.l %d0,%d2
    muls.l %d1,%d3:%d2
    move.l %d2,(%a0)+
    move.l %d3,(%a0)+
    move.w %sr,(%a0)+
    move.l #-7,%d2
    muls.l #3,%d2
    move.l %d2,(%a0)+
    move.w %sr,(%a0)+
    move.l #0x10000,%d2
    muls.l #0x10000,%d2
    move.w %sr,(%a0)+
    move.l %d2,(%a0)+
    move.l #100000,%d2
    divu.l #7,%d2
    move.l %d2,(%a0)+
    move.w %sr,(%a0)+
    move.l #-100000,%d2
    divs.l #7,%d3:%d2
    move.l %d2,(%a0)+
    move.l %d3,(%a0)+
    move.l #-100001,%d2
    divsl.l #-7,%d4:%d2
    move.l %d2,(%a0)+
    move.l %d4,(%a0)+
    move.w %sr,(%a0)+
    move.l #5,%d3
    move.l #0x12345678,%d2
    divu.l #0x10000,%d3:%d2
    move.l %d2,(%a0)+
    move.l %d3,(%a0)+
    move.w %sr,(%a0)+
    moveq #1,%d3
    move.l #0,%d2
    divu.l #1,%d3:%d2
    move.w %sr,(%a0)+
    move.l %d2,(%a0)+
    move.l #0xFFFFFFFF,%d3
    move.l #0x00000000,%d2
    divs.l #2,%d3:%d2
    move.l %d2,(%a0)+
    move.l %d3,(%a0)+
    move.w %sr,(%a0)+
    | divide by zero -> vector 5 format 2
    move.l #123,%d2
    moveq #0,%d5
    divu.l %d5,%d2
    divu.w %d5,%d2
    | divu.w overflow (040 keeps N)
    move.l #0x7fffffff,%d2
    ori #8,%ccr
    divu.w #1,%d2
    move.w %sr,(%a0)+
    move.l %d2,(%a0)+
    move.l #-65536,%d2
    divs.w #2,%d2
    move.w %sr,(%a0)+
    move.l #0x10,%d6
    extb.l %d6
    move.l #0xF0,%d7
    extb.l %d7
    move.w %sr,(%a0)+
    move.l %d7,(%a0)+
    move.l divcount,(%a0)+
    move.w lastframe+2,(%a0)+
    move.l lastframe+4,(%a0)+
    move.l lastframe+8,(%a0)+
    stop #0x2700

div0:
    addq.l #1,divcount
    move.l (%sp),lastframe
    move.l 4(%sp),lastframe+4
    move.l 8(%sp),lastframe+8
    rte

    .align 4
divcount: .long 0
lastframe: .long 0,0,0
    .align 4
vectors:
    .long 0,0,0,0,0,div0,0,0
"""

PROG_BITFIELD = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a0
    lea bits,%a1
    move.l #0x12345678,%d0
    bfextu %d0{#4:#8},%d1
    move.l %d1,(%a0)+
    bfexts %d0{#28:#8},%d1
    move.l %d1,(%a0)+
    move.w %sr,(%a0)+
    bfexts %d0{#0:#0},%d1
    move.l %d1,(%a0)+
    moveq #-3,%d2
    moveq #12,%d3
    bfextu (%a1){%d2:%d3},%d1
    move.l %d1,(%a0)+
    move.w %sr,(%a0)+
    moveq #29,%d2
    bfextu (%a1){%d2:#32},%d1
    move.l %d1,(%a0)+
    bfexts 2(%a1){#7:#3},%d1
    move.l %d1,(%a0)+
    move.w %sr,(%a0)+
    bfffo %d0{#0:#32},%d1
    move.l %d1,(%a0)+
    bfffo (%a1){#40:#16},%d1
    move.l %d1,(%a0)+
    move.l #0,%d4
    bfffo %d4{#5:#7},%d1
    move.l %d1,(%a0)+
    move.w %sr,(%a0)+
    bftst %d0{#3:#2}
    move.w %sr,(%a0)+
    move.l %d0,%d5
    bfchg %d5{#30:#4}
    move.l %d5,(%a0)+
    bfclr %d5{#8:#8}
    move.l %d5,(%a0)+
    bfset %d5{#28:#8}
    move.l %d5,(%a0)+
    move.w %sr,(%a0)+
    move.l #0xABC,%d6
    bfins %d6,%d5{#20:#12}
    move.l %d5,(%a0)+
    bfins %d6,%d5{#26:#12}
    move.l %d5,(%a0)+
    move.w %sr,(%a0)+
    lea buf,%a2
    bfset (%a2){#3:#32}
    bfchg 4(%a2){#5:#11}
    moveq #-9,%d2
    bfclr 8(%a2){%d2:#20}
    move.l #0xFFFFFFFF,%d6
    bfins %d6,12(%a2){#7:#13}
    move.l #0x5,%d6
    moveq #-17,%d2
    bfins %d6,(16,%a2){%d2:#3}
    move.w %sr,(%a0)+
    moveq #0,%d2
    bfins %d2,20(%a2){#0:#8}
    move.w %sr,(%a0)+
    move.l (%a2),(%a0)+
    move.l 4(%a2),(%a0)+
    move.l 8(%a2),(%a0)+
    move.l 12(%a2),(%a0)+
    move.l 16(%a2),(%a0)+
    move.l 20(%a2),(%a0)+
    move.l 24(%a2),(%a0)+
    move.b 28(%a2),(%a0)+
    stop #0x2700
    .align 4
    .long 0x89abcdef
bits: .long 0xdeadbeef,0x0f0f00f0,0x80000001
    .align 4
buf: .long 0x00000000,0x11111111,0xffffffff,0x00000000,0x55555555,0xa5a5a5a5,0,0
"""

PROG_MISC = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a0
    lea data,%a1
    | CAS
    move.l #0x11112222,%d1
    move.l #0xdeadbeef,%d2
    cas.l %d1,%d2,(%a1)
    move.w %sr,(%a0)+
    move.l (%a1),(%a0)+
    move.l #0x99999999,%d1
    cas.l %d1,%d2,(%a1)
    move.w %sr,(%a0)+
    move.l %d1,(%a0)+
    moveq #0x33,%d3
    move.w #0x7777,%d4
    cas.w %d3,%d4,6(%a1)
    move.w %sr,(%a0)+
    move.l %d3,(%a0)+
    cas.b %d3,%d4,7(%a1)
    move.w %sr,(%a0)+
    move.l 4(%a1),(%a0)+
    | CAS2
    lea 8(%a1),%a2
    lea 12(%a1),%a3
    move.l (%a2),%d1
    move.l (%a3),%d2
    move.l #0xAAAA0001,%d3
    move.l #0xBBBB0002,%d4
    cas2.l %d1:%d2,%d3:%d4,(%a2):(%a3)
    move.w %sr,(%a0)+
    move.l (%a2),(%a0)+
    move.l (%a3),(%a0)+
    moveq #0,%d1
    moveq #0,%d2
    cas2.w %d1:%d2,%d3:%d4,(%a2):(%a3)
    move.w %sr,(%a0)+
    move.l %d1,(%a0)+
    move.l %d2,(%a0)+
    | CHK2 in range / out of range
    moveq #5,%d5
    chk2.b bounds,%d5
    move.w %sr,(%a0)+
    moveq #10,%d5
    chk2.b bounds,%d5
    move.w %sr,(%a0)+
    moveq #20,%d5
    chk2.b bounds,%d5
    move.l #0x1000,%a5
    chk2.w bounds+2,%a5
    move.w %sr,(%a0)+
    | CHK.L
    move.l #100,%d6
    chk.l #200,%d6
    move.w %sr,(%a0)+
    chk.l #50,%d6
    move.l #-1,%d6
    chk.l #50,%d6
    | TRAPcc
    trapeq
    trapne.w #1
    trapf.l #2
    | PACK/UNPK
    move.w #0x0304,%d0
    pack %d0,%d1,#0
    move.l %d1,(%a0)+
    move.b #0x79,%d0
    unpk %d0,%d1,#0x3030
    move.l %d1,(%a0)+
    lea src+2,%a3
    lea dst+1,%a4
    pack -(%a3),-(%a4),#0x1111
    lea src+3,%a3
    lea dst+4,%a4
    unpk -(%a3),-(%a4),#0x3030
    move.l dst,(%a0)+
    move.l dst+4,(%a0)+
    | LINK.L / RTD
    move.l %sp,%d7
    link.l %a6,#-0x10000
    move.l %sp,%d0
    sub.l %d7,%d0
    move.l %d0,(%a0)+
    unlk %a6
    pea 0x1234
    bsr.l sub_rtd
    move.l %sp,%d0
    sub.l %d7,%d0
    move.l %d0,(%a0)+
    | MOVE from CCR
    moveq #-1,%d0
    move.w %ccr,%d1
    move.l %d1,(%a0)+
    | MOVE16
    lea line1,%a3
    lea line2,%a4
    move16 (%a3)+,(%a4)+
    move.l %a3,(%a0)+
    move.l %a4,(%a0)+
    move16 line1,(%a4)
    move.l 16(%a4),(%a0)+
    move.l line2,(%a0)+
    | MOVES (MMU off: SFC/DFC address space ignored)
    moveq #1,%d0
    movec %d0,%sfc
    movec %d0,%dfc
    move.l #0xCAFEF00D,%d1
    moves.l %d1,(%a0)+
    moves.w data,%a5
    move.l %a5,(%a0)+
    | Bcc.L
    moveq #0,%d0
    beq.l 1f
    moveq #-1,%d0
1:  move.l %d0,(%a0)+
    | MOVEC readback
    movec %sfc,%d1
    move.l %d1,(%a0)+
    move.l #0x80008000,%d1
    movec %d1,%cacr
    movec %cacr,%d2
    move.l %d2,(%a0)+
    movec %vbr,%d2
    move.l %d2,(%a0)+
    move.l count6,(%a0)+
    move.l count7,(%a0)+
    stop #0x2700

sub_rtd:
    rtd #4
chk:
    addq.l #1,count6
    rte
trapv:
    addq.l #1,count7
    rte

    .align 4
count6: .long 0
count7: .long 0
data: .long 0x11112222, 0x33445566, 0x01020304, 0x05060708
bounds: .byte 3, 10
    .word 0x0800, 0x2000
src: .byte 0x34,0x35,0x47
    .align 16
line1: .long 1,2,3,4
line2: .long 5,6,7,8, 9,10,11,12
dst: .long 0,0
vectors:
    .long 0,0,0,0,0,0,chk,trapv
"""

PROG_EXC = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    moveq #0x15,%d0
    move.w %d0,%ccr
    trap #3
    .word 0xa123
    .word 0xf800
    illegal
    move.l #0x6000,%a0
    move.l %a0,%usp
    andi.w #0xdfff,%sr
    move.l %sp,(%a6)+
    move.w %sr,%d0
    reset
    rte
    move.w %ccr,(%a6)+
    trap #0
    move.l %sp,(%a6)+
    move.l #0x7000,%a0
    movec %a0,%msp
    ori.w #0x1000,%sr
    move.l %sp,(%a6)+
    trap #1
    move.l %sp,(%a6)+
    andi.w #0xefff,%sr
    move.l %sp,(%a6)+
    movec %msp,%d1
    movec %isp,%d2
    movec %usp,%d3
    move.l %d1,(%a6)+
    move.l %d2,(%a6)+
    move.l %d3,(%a6)+
    | format error
    move.w #0xF000,-(%sp)
    pea fmt_back
    move.w #0x2700,-(%sp)
    rte
fmt_back:
    move.l %sp,(%a6)+
    | RTE with format 2 frame built by hand
    move.l #0x12345678,-(%sp)
    move.w #0x2018,-(%sp)
    pea f2_back
    move.w #0x2704,-(%sp)
    rte
f2_back:
    move.w %sr,(%a6)+
    move.l %sp,(%a6)+
    | trapv / trapcc frames
    move.w #2,%ccr
    trapv
    | odd PC address error
    lea oddpc+1,%a0
    jmp (%a0)
oddpc:
    nop
    nop
after_odd:
    move.l count,(%a6)+
    stop #0x2700

h_log:
    move.w (%sp),(%a6)+
    move.l 2(%sp),(%a6)+
    move.w 6(%sp),(%a6)+
    move.w 6(%sp),%d7
    andi.w #0xf000,%d7
    cmpi.w #0x2000,%d7
    bne.s 1f
    move.l 8(%sp),(%a6)+
1:  addq.l #1,count
    rts
h_skip2:
    bsr.s h_log
    addq.l #2,2(%sp)
    rte
h_trap:
    bsr.s h_log
    rte
h_trap0:
    bsr.s h_log
    ori.w #0x2000,(%sp)
    rte
h_fmt:
    bsr.s h_log
    lea 8(%sp),%sp
    jmp fmt_back
h_addr:
    bsr.s h_log
    lea 12(%sp),%sp
    jmp after_odd

    .align 4
count: .long 0
vectors:
    .long 0,0,0,h_addr,h_skip2,0,0,h_trap
    .long h_skip2,0,h_skip2,h_skip2,0,0,h_fmt,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long h_trap0,h_trap,h_trap,h_trap,h_trap,h_trap,h_trap,h_trap
"""

PROG_MMU = r"""    .text
    .globl _start
    .equ ROOT, 0x30000
    .equ PTR,  0x30200
    .equ PG0,  0x30400
    .equ PG1,  0x30500
    .equ IND,  0x30600
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    | build tables: root[0] -> PTR, ptr[0] -> PG0, ptr[1] -> PG1
    move.l #PTR+2,ROOT
    move.l #PG0+2,PTR
    move.l #PG1+2,PTR+4
    | identity map 0..512K (128 pages), resident, U/M clear
    lea PG0,%a0
    moveq #0,%d0
    move.w #127,%d1
1:  move.l %d0,%d2
    ori.l #1,%d2
    move.l %d2,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    | page 0x21000 -> pa 0x22000 ; 0x23000 WP ; 0x24000 invalid ; 0x25000 supervisor-only ; 0x26000 indirect -> 0x27000
    move.l #0x22001,PG0+0x21*4
    move.l #0x23005,PG0+0x23*4
    clr.l PG0+0x24*4
    move.l #0x25081,PG0+0x25*4
    move.l #IND+2,PG0+0x26*4
    move.l #0x27001,IND
    move.l #0xAAAA5555,0x22010
    move.l #0x12121212,0x27020
    | enable MMU
    move.l #ROOT,%d0
    movec %d0,%srp
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    move.l 0x21010,(%a6)+
    move.l 0x26020,(%a6)+
    move.l #0x77777777,0x21014
    move.l 0x22014,(%a6)+
    | WP write -> fault, resume
    move.l #wp_resume,resume
    move.l #0x99,0x23000
wp_resume:
    move.l 0x23000,(%a6)+
    | invalid page -> handler maps it to pa 0x28000 and restarts
    move.l #0,resume
    move.l #0xBEEF0001,0x24008
    move.l 0x24008,(%a6)+
    move.l 0x28008,(%a6)+
    | ptest
    moveq #5,%d0
    movec %d0,%dfc
    lea 0x21000,%a0
    ptestr (%a0)
    movec %mmusr,%d1
    move.l %d1,(%a6)+
    lea 0x23004,%a0
    ptestw (%a0)
    movec %mmusr,%d1
    move.l %d1,(%a6)+
    lea 0x3f0000,%a0
    ptestr (%a0)
    movec %mmusr,%d1
    move.l %d1,(%a6)+
    | transparent translation DTT0: 0x00xxxxxx all
    move.l #0x0000C000,%d0
    movec %d0,%dtt0
    move.l 0x22010,(%a6)+
    move.l 0x21010,(%a6)+
    moveq #0,%d0
    movec %d0,%dtt0
    move.l 0x21010,(%a6)+
    | user mode: supervisor-only page -> fault
    move.l #0x6000,%a0
    move.l %a0,%usp
    move.l #user_resume,resume
    andi.w #0xdfff,%sr
    move.l 0x21010,%d5
    move.l 0x25000,%d6
user_resume:
    trap #0
    | MOVES with SFC=1 (user data) to supervisor page -> fault
    moveq #1,%d0
    movec %d0,%sfc
    move.l #moves_resume,resume
    lea 0x25000,%a0
    moves.l (%a0),%d4
moves_resume:
    | pflush (an) after changing mapping of 0x21000 -> 0x27000
    move.l #0x27001,PG0+0x21*4
    lea 0x21000,%a0
    pflush (%a0)
    move.l 0x21020,(%a6)+
    | snapshot U/M bits of interesting descriptors
    move.l PG0+0x20*4,(%a6)+
    move.l PG0+0x21*4,(%a6)+
    move.l PG0+0x23*4,(%a6)+
    move.l PG0+0x24*4,(%a6)+
    move.l PG0+0x26*4,(%a6)+
    move.l IND,(%a6)+
    move.l PG0+0x01*4,(%a6)+
    move.l ROOT,(%a6)+
    move.l PTR,(%a6)+
    move.l PTR+4,(%a6)+
    move.l count,(%a6)+
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700

h_access:
    move.l 0x14(%sp),(%a6)+     | FA
    move.w 0x0c(%sp),(%a6)+     | SSW
    move.w 6(%sp),(%a6)+        | format/vector
    move.l 2(%sp),(%a6)+        | PC
    addq.l #1,count
    tst.l resume
    beq.s 1f
    move.l resume,2(%sp)
    rte
1:  move.l #0x28001,PG0+0x24*4
    move.l 0x14(%sp),%a5
    pflush (%a5)
    rte
h_trap0:
    ori.w #0x2000,(%sp)
    rte

    .align 4
count: .long 0
resume: .long 0
vectors:
    .long 0,0,h_access,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long h_trap0
"""

def prog_pflush_dfc_4k():
    """4K-page PFLUSH(An): DFC 1/2 user, 5/6 supervisor, 0/3/4/7 conservative both-mode fallback,
    and no 4K neighbor invalidation.  Returns (source, expected 32-bit log words)."""
    exp = []
    body = []
    def log(reg="%d1"):
        body.append(f"    move.l {reg},(%a6)+")
    def set_dfc(v):
        body.append(f"    moveq #{v},%d0")
        body.append("    movec %d0,%dfc")
    def super_read(va, reg="%d1"):
        body.append(f"    lea {va:#x},%a0")
        body.append(f"    move.l (%a0),{reg}")
    def user_read(va=0x100000, reg="%d1"):
        body.append(f"    lea {va:#x},%a0")
        body.append("    moves.l (%a0),%d1")
        if reg != "%d1":
            body.append(f"    move.l %d1,{reg}")
    def pflush(va=0x100000):
        body.append(f"    lea {va:#x},%a0")
        body.append("    pflush (%a0)")
    def set_spte(off, pa):
        body.append(f"    move.l #{pa | 1:#x},PG_S+{off}")

    body += ["    moveq #1,%d0", "    movec %d0,%sfc"]
    set_dfc(5)
    user_read(); log(); exp.append(0x11111111)
    body.append("    move.l #0x202001,PG_U")      # remap user X -> 0x202000, no user flush
    pflush()
    user_read(); log(); exp.append(0x11111111)   # supervisor PFLUSH leaves user ATC alone
    set_dfc(1)
    pflush(); user_read(); log(); exp.append(0x22222222)
    body.append("    move.l #0x204001,PG_U")
    set_dfc(2); pflush(); user_read(); log(); exp.append(0x44444444)

    set_dfc(5)
    super_read(0x100000); log(); exp.append(0x11111111)
    set_spte(0, 0x203000)
    set_dfc(1); pflush(); super_read(0x100000); log(); exp.append(0x11111111)
    set_dfc(5); pflush(); super_read(0x100000); log(); exp.append(0x33333333)
    set_spte(0, 0x205000)
    set_dfc(6); pflush(); super_read(0x100000); log(); exp.append(0x55555555)

    for d in (0, 3, 4, 7):                        # undefined DFCs flush both modes
        user_read(); log(); exp.append(0x44444444)
        body.append("    move.l #0x202001,PG_U")
        set_dfc(d); pflush(); user_read(); log(); exp.append(0x22222222)
        super_read(0x100000); log(); exp.append(0x55555555)
        set_spte(0, 0x203000)
        set_dfc(d); pflush(); super_read(0x100000); log(); exp.append(0x33333333)
        body.append("    move.l #0x204001,PG_U")
        set_spte(0, 0x205000)

    set_dfc(5)
    set_spte(0, 0x200000)
    set_spte(4, 0x201000)
    body.append("    pflusha")
    super_read(0x100000); log(); exp.append(0x11111111)
    super_read(0x101000); log(); exp.append(0x12121212)
    set_spte(0, 0x203000)
    set_spte(4, 0x205000)
    pflush(0x100000)
    super_read(0x100000); log(); exp.append(0x33333333)
    super_read(0x101000); log(); exp.append(0x12121212)  # other 4K page preserved
    pflush(0x101000)
    super_read(0x101000); log(); exp.append(0x55555555)

    src = f"""
    .text
    .globl _start
    .equ ROOT_S, 0x30000
    .equ PTR_S,  0x30200
    .equ PG_ID,  0x30400
    .equ PG_S,   0x30500
    .equ ROOT_U, 0x30600
    .equ PTR_U,  0x30800
    .equ PG_U,   0x30A00
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    move.l #0x11111111,0x200000:l
    move.l #0x12121212,0x201000:l
    move.l #0x22222222,0x202000:l
    move.l #0x33333333,0x203000:l
    move.l #0x44444444,0x204000:l
    move.l #0x55555555,0x205000:l
    move.l #{0x30200+2:#x},ROOT_S
    move.l #{0x30400+2:#x},PTR_S
    move.l #{0x30500+2:#x},PTR_S+0x10
    move.l #{0x30800+2:#x},ROOT_U
    move.l #{0x30A00+2:#x},PTR_U+0x10
    lea PG_ID,%a0
    moveq #0,%d0
    moveq #63,%d1
1:  move.l %d0,%d2
    ori.l #1,%d2
    move.l %d2,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    move.l #0x200001,PG_S
    move.l #0x201001,PG_S+4
    move.l #0x200001,PG_U
    move.l #ROOT_S,%d0
    movec %d0,%srp
    move.l #ROOT_U,%d0
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
{chr(10).join(body)}
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700
"""
    return src, exp


def prog_pflush_8k():
    """8K-page PFLUSH(An): both 4K soft-TLB halves must be invalidated after an 8K remap."""
    exp = []
    body = []
    def log(reg="%d1"):
        body.append(f"    move.l {reg},(%a6)+")
    def set_dfc(v):
        body.append(f"    moveq #{v},%d0")
        body.append("    movec %d0,%dfc")
    def super_read(va, reg="%d1"):
        body.append(f"    lea {va:#x},%a0")
        body.append(f"    move.l (%a0),{reg}")
    def user_read(va, reg="%d1"):
        body.append(f"    lea {va:#x},%a0")
        body.append("    moves.l (%a0),%d1")
        if reg != "%d1":
            body.append(f"    move.l %d1,{reg}")
    def pflush(va):
        body.append(f"    lea {va:#x},%a0")
        body.append("    pflush (%a0)")
    A, B = 0x100000, 0x101000
    set_dfc(5)
    super_read(A); log(); exp.append(0x11111111)
    super_read(B); log(); exp.append(0x12121212)
    body.append("    move.l #0x204001,PG_S")
    pflush(A)
    super_read(A); log(); exp.append(0x44444444)
    super_read(B); log(); exp.append(0x45454545)

    body += ["    moveq #1,%d0", "    movec %d0,%sfc"]
    set_dfc(1)
    user_read(A); log(); exp.append(0x88888888)
    user_read(B); log(); exp.append(0x89898989)
    body.append("    move.l #0x20C001,PG_U")
    pflush(A)
    user_read(A); log(); exp.append(0xCCCCCCCC)
    user_read(B); log(); exp.append(0xCDCDCDCD)

    src = f"""
    .text
    .globl _start
    .equ ROOT_S, 0x30000
    .equ PTR_S,  0x30200
    .equ PG_ID,  0x30400
    .equ PG_S,   0x30500
    .equ ROOT_U, 0x30600
    .equ PTR_U,  0x30800
    .equ PG_U,   0x30A00
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    move.l #0x11111111,0x200000:l
    move.l #0x12121212,0x201000:l
    move.l #0x44444444,0x204000:l
    move.l #0x45454545,0x205000:l
    move.l #0x88888888,0x208000:l
    move.l #0x89898989,0x209000:l
    move.l #0xCCCCCCCC,0x20C000:l
    move.l #0xCDCDCDCD,0x20D000:l
    move.l #{0x30200+2:#x},ROOT_S
    move.l #{0x30400+2:#x},PTR_S
    move.l #{0x30500+2:#x},PTR_S+0x10
    move.l #{0x30800+2:#x},ROOT_U
    move.l #{0x30A00+2:#x},PTR_U+0x10
    lea PG_ID,%a0
    moveq #0,%d0
    moveq #31,%d1
1:  move.l %d0,%d2
    ori.l #1,%d2
    move.l %d2,(%a0)+
    add.l #0x2000,%d0
    dbra %d1,1b
    move.l #0x200001,PG_S
    move.l #0x208001,PG_U
    move.l #ROOT_S,%d0
    movec %d0,%srp
    move.l #ROOT_U,%d0
    movec %d0,%urp
    pflusha
    move.l #0xC000,%d0
    movec %d0,%tc
{chr(10).join(body)}
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700
"""
    return src, exp


def prog_pflush_code_remap():
    """Supervisor code page remapped between two compiled functions with PFLUSH(An); user-only
    flush must not corrupt the shared physical supervisor mapping/translated blocks."""
    body = []
    def set_dfc(v):
        body.append(f"    moveq #{v},%d0")
        body.append("    movec %d0,%dfc")
    def pflush(va):
        body.append(f"    lea {va:#x},%a0")
        body.append("    pflush (%a0)")
    def calls(label):
        body.append("    moveq #19,%d7")
        body.append(f"{label}:")
        body.append("    jsr 0x100000")
        body.append("    add.l %d0,%d2")
        body.append(f"    dbra %d7,{label}")
        body.append("    move.l %d2,(%a6)+")
    calls("L1")
    body.append("    move.l #0x201001,PG_S")
    set_dfc(5); pflush(0x100000); calls("L2")
    body.append("    move.l #0x200001,PG_S")
    body.append("    move.l #0x200001,PG_U")
    set_dfc(5); pflush(0x100000); calls("L3")
    body.append("    move.l #0x201001,PG_U")
    set_dfc(1); pflush(0x100000); calls("L4")
    body.append("    move.l #0x201001,PG_S")
    set_dfc(5); pflush(0x100000); calls("L5")
    src = f"""
    .text
    .globl _start
    .equ ROOT_S, 0x30000
    .equ PTR_S,  0x30200
    .equ PG_ID,  0x30400
    .equ PG_S,   0x30500
    .equ ROOT_U, 0x30600
    .equ PTR_U,  0x30800
    .equ PG_U,   0x30A00
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    lea funcA,%a0
    lea 0x200000,%a1
    move.w #((funcA_end-funcA)/2-1),%d1
1:  move.w (%a0)+,(%a1)+
    dbra %d1,1b
    lea funcB,%a0
    lea 0x201000,%a1
    move.w #((funcB_end-funcB)/2-1),%d1
2:  move.w (%a0)+,(%a1)+
    dbra %d1,2b
    move.l #{0x30200+2:#x},ROOT_S
    move.l #{0x30400+2:#x},PTR_S
    move.l #{0x30500+2:#x},PTR_S+0x10
    move.l #{0x30800+2:#x},ROOT_U
    move.l #{0x30A00+2:#x},PTR_U+0x10
    lea PG_ID,%a0
    moveq #0,%d0
    moveq #63,%d1
3:  move.l %d0,%d2
    ori.l #1,%d2
    move.l %d2,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,3b
    move.l #0x200001,PG_S
    move.l #0x200001,PG_U
    move.l #ROOT_S,%d0
    movec %d0,%srp
    move.l #ROOT_U,%d0
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    moveq #0,%d2
{chr(10).join(body)}
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700
funcA:
    move.l #0x11111111,%d0
    rts
funcA_end:
funcB:
    move.l #0x22222222,%d0
    rts
funcB_end:
"""
    a = 0x11111111 * 20 & 0xFFFFFFFF
    exp = [a, (a + 0x22222222 * 20) & 0xFFFFFFFF]
    exp.append((exp[-1] + 0x11111111 * 20) & 0xFFFFFFFF)
    exp.append((exp[-1] + 0x11111111 * 20) & 0xFFFFFFFF)
    exp.append((exp[-1] + 0x22222222 * 20) & 0xFFFFFFFF)
    return src, exp


def prog_pflush_self_page():
    """PFLUSH(An) on the currently executing supervisor code page must drop R4_FKEY so the next
    sequential fetch uses the new physical mapping.  Returns (source, expected D0)."""
    src = f"""
    .text
    .globl _start
    .equ ROOT_S, 0x30000
    .equ PTR_S,  0x30200
    .equ PG_ID,  0x30400
    .equ PG_S,   0x30500
    .equ ROOT_U, 0x30600
    .equ PTR_U,  0x30800
    .equ PG_U,   0x30A00
_start:
    lea 0x8000,%sp
    lea 0x20000,%a6
    lea codeA,%a0
    lea 0x200000,%a1
    move.w #((codeA_end-codeA)/2-1),%d1
1:  move.w (%a0)+,(%a1)+
    dbra %d1,1b
    lea codeB,%a0
    lea 0x201000,%a1
    move.w #((codeB_end-codeB)/2-1),%d1
2:  move.w (%a0)+,(%a1)+
    dbra %d1,2b
    move.l #{0x30200+2:#x},ROOT_S
    move.l #{0x30400+2:#x},PTR_S
    move.l #{0x30500+2:#x},PTR_S+0x10
    move.l #{0x30800+2:#x},ROOT_U
    move.l #{0x30A00+2:#x},PTR_U+0x10
    lea PG_ID,%a0
    moveq #0,%d0
    moveq #63,%d1
3:  move.l %d0,%d2
    ori.l #1,%d2
    move.l %d2,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,3b
    move.l #0x200001,PG_S
    move.l #ROOT_S,%d0
    movec %d0,%srp
    move.l #ROOT_U,%d0
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    moveq #5,%d0
    movec %d0,%dfc
    moveq #0,%d0
    jsr 0x100000                | cache page mapping PA 0x200000
    move.l #0x201001,PG_S       | remap without flushing
    lea 0x100000,%a0
    move.l #0x12345678,%d0
    jsr 0x100100                | executes PFLUSH on its own page from cache
    move.l %d0,(%a6)+
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700
codeA:
    rts
    .space 254
    pflush (%a0)
    move.l #0x11111111,%d0
    rts
codeA_end:
codeB:
    rts
    .space 256
    move.l #0x22222222,%d0
    rts
codeB_end:
"""
    return src, 0x22222222


def prog_pflush_alias_copy(calls=999):
    """Representative alias + syscall + compiler-copy model workload: TRAP #0 handler
    remaps a supervisor alias page, PFLUSH(An) with DFC=5, then runs a compiler-style
    4-byte memcpy or memset loop with MOVE CCR save/restore every 4 bytes."""
    src = f"""
    .text
    .globl _start
    .equ ROOT_S, 0x30000
    .equ PTR_S,  0x30200
    .equ PG_ID,  0x30400
    .equ PG_S,   0x30500
    .equ ROOT_U, 0x30600
    .equ PTR_U,  0x30800
    .equ PG_U,   0x30A00
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x24000,%a6
    lea 0x22000,%a2
    move.l #0x13579BDF,%d5
    move.w #63,%d7
fill:
    move.l %d5,(%a2)+
    add.l #0x01030507,%d5
    dbra %d7,fill
    move.l #{0x30200+2:#x},ROOT_S
    move.l #{0x30400+2:#x},PTR_S
    move.l #{0x30500+2:#x},PTR_S+0x10
    move.l #{0x30800+2:#x},ROOT_U
    move.l #{0x30A00+2:#x},PTR_U+0x10
    lea PG_ID,%a0
    moveq #0,%d0
    moveq #63,%d1
1:  move.l %d0,%d2
    ori.l #1,%d2
    move.l %d2,(%a0)+
    add.l #0x1000,%d0
    dbra %d1,1b
    move.l #0x200001,PG_S
    move.l #ROOT_S,%d0
    movec %d0,%srp
    move.l #ROOT_U,%d0
    movec %d0,%urp
    pflusha
    move.l #0x8000,%d0
    movec %d0,%tc
    moveq #5,%d0
    movec %d0,%dfc
    move.w #{calls-1 & 0xffff:#x},%d7
sys_loop:
    move.l %d7,%d0
    trap #0
    move.l %d0,(%a6)+
    dbra %d7,sys_loop
    moveq #0,%d0
    movec %d0,%tc
    stop #0x2700

h_trap:
    move.l %d0,%d1
    andi.l #1,%d1
    tst.l %d1
    bne.s map_b
    move.l #0x200001,PG_S
    bra.s map_done
map_b:
    move.l #0x201001,PG_S
map_done:
    lea 0x100000,%a0
    pflush (%a0)
    tst.l %d1
    bne.s do_memset
    lea 0x22000,%a1
    lea 0x100000,%a0
    move.l #0x100100,%d3
mem_cpy_loop:
    move.l (%a1),(%a0)
    move.l %a1,%d0
    add.l #4,%d0
    move.l %a0,%d2
    add.l #4,%d2
    move.l %d2,%d4
    sub.l %d3,%d4
    move.w %ccr,%d4
    movea.l %d2,%a0
    move.w %d4,%ccr
    move.w %ccr,%d2
    movea.l %d0,%a1
    move.w %d2,%ccr
    bcs.s mem_cpy_loop
    move.l 0x1000FC,%d0
    rte
do_memset:
    move.l #0x5A5A5A5A,%d5
    lea 0x100000,%a1
    move.l #0x100100,%d3
    move.l %a1,%d4
    movea.l %d4,%a0
mem_set_loop:
    move.l %d5,(%a0)
    move.l %a0,%d4
    add.l #4,%d4
    move.l %d4,%d6
    sub.l %d3,%d6
    move.w %ccr,%d6
    movea.l %d4,%a0
    move.w %d6,%ccr
    bcs.s mem_set_loop
    move.l 0x1000FC,%d0
    rte
vectors:
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long h_trap,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
"""
    last = (0x13579BDF + 63 * 0x01030507) & 0xFFFFFFFF
    vals = [0x5A5A5A5A if (d7 & 1) else last for d7 in range(calls - 1, -1, -1)]
    return src, vals


PROG_IRQ = r"""    .text


    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a6
    move.l #0x7000,%a0
    movec %a0,%msp
    andi.w #0xf8ff,%sr
1:  cmpi.l #3,count
    blt.s 1b
    ori.w #0x1000,%sr
2:  cmpi.l #4,count
    blt.s 2b
    move.l %sp,(%a6)+
    andi.w #0xefff,%sr
3:  stop #0x2000
    cmpi.l #6,count
    blt.s 3b
    ori.w #0x700,%sr
    move.l count,(%a6)+
    movec %msp,%d1
    movec %isp,%d2
    move.l %d1,(%a6)+
    move.l %d2,(%a6)+
    move.w %sr,(%a6)+
    stop #0x2700

h_irq3:
    move.b #0,0xFFF00010
    addq.l #1,count
    cmpi.l #4,count
    bne.s 1f
    move.l %sp,(%a6)+
    move.w (%sp),(%a6)+
    move.w 6(%sp),(%a6)+
    movec %msp,%d0
    move.l %d0,(%a6)+
    move.l %d0,%a0
    move.w (%a0),(%a6)+
    move.w 6(%a0),(%a6)+
1:  move.w %sr,(%a6)+
    rte

    .align 4
count: .long 0
vectors:
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long 0,0,0,h_irq3,0,0,0,0
"""

C_WORKLOAD_1 = r"""typedef unsigned int u32;
typedef unsigned long long u64;
static u32 seed = 12345;
static u32 lcg(void) { seed = seed * 1103515245u + 12345u; return seed >> 8; }
static int arr[300];
static void qs(int *a, int lo, int hi) {
    while (lo < hi) {
        int p = a[(lo + hi) / 2], i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { int t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (j - lo < hi - i) { qs(a, lo, j); lo = i; } else { qs(a, i, hi); hi = j; }
    }
}
static u32 crc32(const unsigned char *p, int n) {
    u32 c = 0xFFFFFFFFu;
    while (n--) { c ^= *p++; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1)); }
    return ~c;
}
struct bf { unsigned a:3, b:7, c:13, d:9; };
volatile u32 *out = (u32 *)0x20004;
int main(void) {
    for (int i = 0; i < 300; i++) arr[i] = (int)(lcg() % 100000) - 50000;
    qs(arr, 0, 299);
    for (int i = 1; i < 300; i++) if (arr[i - 1] > arr[i]) return -1;
    u32 c = crc32((unsigned char *)arr, sizeof arr);
    out[0] = c;
    u64 acc = 1;
    for (int i = 1; i < 40; i++) { acc = acc * 2654435761u + (u64)i * 977; acc ^= acc >> 17; }
    out[1] = (u32)(acc >> 32); out[2] = (u32)acc;
    out[3] = (u32)(acc / 1000003u); out[4] = (u32)(acc % 1000003u);
    long long s = -(long long)acc;
    out[5] = (u32)(s / -77777); out[6] = (u32)(s % 77777);
    struct bf b = {5, 100, 4000, 300};
    for (int i = 0; i < 50; i++) { b.a += 3; b.b ^= i; b.c += b.a * 7; b.d -= b.b; }
    out[7] = b.a | (b.b << 3) | (b.c << 10); out[8] = b.d;
    int sw = 0;
    for (int i = 0; i < 64; i++) switch ((i * 7) & 15) { case 0: sw += 1; break; case 1: sw ^= 3; break; case 2: sw <<= 1; break;
        case 3: sw -= 5; break; case 5: sw *= 3; break; case 8: sw /= 2; break; case 11: sw += i; break; default: sw--; }
    out[9] = sw;
    return (int)(c ^ (u32)acc);
}
"""


# ----------------------------------------------------------------------------- tests


PROG_FPU = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea 0x20000,%a0
    lea consts,%a1
    | ---- loads in every format ----
    fmove.l #-7,%fp0
    fmove.w #300,%fp1
    fmove.b #-3,%fp2
    fmove.s (%a1)+,%fp3
    fmove.d (%a1)+,%fp4
    fmove.x (%a1)+,%fp5
    move.l #123456789,%d1
    fmove.l %d1,%fp6
    fmove.s #0r0.1,%fp7
    fmovem.x %fp0-%fp7,(%a0)
    lea 96(%a0),%a0
    fmove.d #0r2.5,%fp0
    move.w #-1234,%d2
    fmove.w %d2,%fp1
    move.b #0x85,%d2
    fmove.b %d2,%fp2
    .word 0xf23c,0x4b00,0xbffe,0x0000,0xc000,0x0000,0x0000,0x0000  | fmove.x #-0.75,%fp6
    fmove.s consts,%fp7
    fmovem.x %fp0-%fp2/%fp6/%fp7,(%a0)
    lea 60(%a0),%a0
    | ---- arithmetic ----
    fmove.x %fp3,%fp0
    fadd.x %fp4,%fp0
    fsub.d #0r0.5,%fp0
    fmul.x %fp3,%fp0
    fdiv.l #3,%fp0
    fsqrt.x %fp0,%fp1
    fabs.w #-5,%fp2
    fneg.x %fp1,%fp6
    fmovem.x %fp0-%fp2/%fp6,(%a0)
    lea 48(%a0),%a0
    fsadd.x %fp3,%fp4
    fdmul.x %fp3,%fp5
    fsdiv.x %fp3,%fp1
    fssqrt.x %fp5,%fp6
    fdsub.l #1,%fp7
    fsglmul.x %fp3,%fp0
    fmove.x %fp5,%fp2
    fsgldiv.x %fp3,%fp2
    fdabs.x %fp6,%fp6
    fsneg.x %fp7,%fp7
    fmovem.x %fp0-%fp2/%fp4-%fp7,(%a0)
    lea 84(%a0),%a0
    | ---- stores in every format, rounding modes ----
    fmove.x %fp5,%fp0
    fmul.l #1000,%fp0
    moveq #3,%d3
    moveq #0,%d4
rnd_loop:
    fmove.l %d4,%fpcr
    fmove.l %fp0,(%a0)+
    fmove.w %fp3,(%a0)+
    fmove.b %fp3,(%a0)+
    fmove.b %fp2,(%a0)+
    fmove.s %fp4,(%a0)+
    fmove.d %fp4,(%a0)+
    fdiv.l #7,%fp4
    add.l #0x10,%d4
    dbra %d3,rnd_loop
    fmove.l #0,%fpcr
    fmove.x %fp4,(%a0)+
    fneg.x %fp0
    fmove.l %fp0,%d5
    move.l #0x11223344,%d6
    fmove.w %fp3,%d6
    move.l #0x55667788,%d7
    fmove.b %fp3,%d7
    fmove.s %fp3,%d4
    | ---- specials ----
    fmove.l #1,%fp0
    fdiv.l #0,%fp0
    fmove.x %fp0,%fp1
    fsub.x %fp0,%fp1
    fmove.l #-1,%fp2
    fsqrt.x %fp2
    fmove.l #0,%fp6
    fneg.x %fp6
    fmove.s %fp0,(%a0)+
    fmove.d %fp0,(%a0)+
    fmove.l %fp0,(%a0)+
    fmovem.x %fp0-%fp2/%fp6,(%a0)
    lea 48(%a0),%a0
    | ---- condition codes: FTST / FCMP + FScc ----
    lea 0x20200,%a2
    fmove.l #2,%fp0
    fmove.l #3,%fp1
    fmove.l #2,%fp2
    ftst.x %fp6
    bsr scc_all
    ftst.x %fp0
    bsr scc_all
    fneg.x %fp0,%fp7
    ftst.x %fp7
    bsr scc_all
    fcmp.x %fp1,%fp0
    bsr scc_all
    fcmp.x %fp0,%fp1
    bsr scc_all
    fcmp.x %fp2,%fp0
    bsr scc_all
    fcmp.l #2,%fp0
    bsr scc_all
    fmove.l #0,%fp5
    fdiv.x %fp5,%fp5
    fcmp.x %fp5,%fp0
    bsr scc_all
    ftst.x %fp3
    fmove.l %fpsr,%d0
    and.l #0x0F000000,%d0
    move.l %d0,(%a2)+
    | ---- FBcc / FDBcc ----
    moveq #0,%d0
    fmove.l #10,%fp0
    fmove.l #1,%fp1
fb_loop:
    addq.l #1,%d0
    fsub.x %fp1,%fp0
    fcmp.l #4,%fp0
    fbgt fb_loop
    fbne.l fb_bad
    fbeq fb_ok
fb_bad:
    move.l #0xBAD,%d0
fb_ok:
    move.l %d0,(%a2)+
    moveq #5,%d1
    moveq #0,%d0
    fmove.l #0,%fp0
fdb_lp:
    addq.l #1,%d0
    fadd.l #1,%fp0
    fcmp.l #3,%fp0
    fdbge %d1,fdb_lp
    move.l %d0,(%a2)+
    move.l %d1,(%a2)+
    fnop
    | ---- FMOVEM predecrement / dynamic / postincrement ----
    lea 0x7000,%a3
    fmovem.x %fp0-%fp3,-(%a3)
    moveq #0x0C,%d2
    fmovem.x %d2,-(%a3)
    move.l %a3,(%a2)+
    fmove.l #0,%fp0
    fmove.l #0,%fp3
    fmovem.x (%a3)+,%fp1/%fp2
    move.l #0xC0,%d2
    fmovem.x (%a3)+,%d2
    move.l %a3,(%a2)+
    fmove.l %fpcr,%d3
    fmove.l #0x00000070,%fpcr
    fmove.l %fpcr,(%a2)
    addq.l #4,%a2
    fmove.l #0,%fpcr
    fmove.l #0x12345678,%fpiar
    fmove.l %fpiar,%d4
    ftst.x %fp2
    stop #0x2700

scc_all:
    fseq (%a2)+
    fsne (%a2)+
    fsgt (%a2)+
    fsngt (%a2)+
    fsge (%a2)+
    fsnge (%a2)+
    fslt (%a2)+
    fsnlt (%a2)+
    fsle (%a2)+
    fsnle (%a2)+
    fsgl (%a2)+
    fsngl (%a2)+
    fsogt (%a2)+
    fsule (%a2)+
    fsoge (%a2)+
    fsult (%a2)+
    fsolt (%a2)+
    fsuge (%a2)+
    fsole (%a2)+
    fsugt (%a2)+
    fsogl (%a2)+
    fsueq (%a2)+
    fsor (%a2)+
    fsun (%a2)+
    rts

    .align 4
consts:
    .long 0x40490fdb
    .long 0x3FD55555,0x55555555
    .long 0x40000000,0xC90FDAA2,0x2168C235
"""

PROG_FPU_TRAPS = r"""    .text
    .globl _start
_start:
    lea 0x8000,%sp
    lea vectors,%a0
    movec %a0,%vbr
    lea 0x20000,%a0
    lea consts,%a1
    | ---- FSAVE idle, FRESTORE idle ----
    fsave (%a0)
    addq.l #4,%a0
    fmove.l #1,%fp0
    | ---- unimplemented: FSIN reg, FETOX.S mem, FINT.X (d16,An), FMOVECR, FMOD ----
    fmove.l #3,%fp1
    fsin.x %fp0,%fp1
    fetox.s 4(%a1),%fp2
    fint.x 16(%a1),%fp3
    fmovecr #0x0f,%fp4
    fmod.l #7,%fp1
    fgetexp.d (%a1)+,%fp5
    | ---- packed: unimp with packed src (frame E1), hw op with packed src (vector 55) ----
    lea pk,%a2
    fsin.p (%a2),%fp6
    lea r0_ok,%a6
    fadd.p (%a2),%fp6
r0_ok:
    lea r1_ok,%a6
    fmove.p %fp0,(%a2){#2}
r1_ok:
    | ---- integer saturation / NaN / Inf conversions ----
    fmove.l #1000,%fp0
    fmove.b %fp0,(%a0)+
    fneg.x %fp0
    fmul.l #1000000,%fp0
    fmove.w %fp0,(%a0)+
    fmove.l #0,%fp1
    fdiv.x %fp1,%fp1
    fmove.l %fp1,(%a0)+
    fneg.x %fp1
    fmove.l %fp1,(%a0)+
    fmove.l #-1,%fp2
    fdiv.l #0,%fp2
    fmove.l %fp2,(%a0)+
    fmove.w %fp2,(%a0)+
    fmove.b %fp2,(%a0)+
    fmove.b %fp1,(%a0)+
    fmove.d #0r1e30,%fp3
    fmove.l %fp3,(%a0)+
    | round-half cases in each mode
    moveq #0,%d4
    moveq #3,%d3
rh_lp:
    fmove.l %d4,%fpcr
    fmove.s #0r2.5,%fp0
    fmove.l %fp0,(%a0)+
    fmove.s #0r-3.5,%fp0
    fmove.w %fp0,(%a0)+
    fmove.s #0r-2.5,%fp0
    fmove.b %fp0,(%a0)+
    fmove.b %fp0,(%a0)+
    add.l #0x10,%d4
    dbra %d3,rh_lp
    | ---- FMOVE / FABS / FNEG rounding to FPCR precision ----
    lea consts,%a1
    move.l %a0,%d0
    addq.l #3,%d0
    and.w #0xFFFC,%d0
    move.l %d0,%a0
    fmove.l #0x40,%fpcr
    fmove.x 12(%a1),%fp0
    fneg.x 12(%a1),%fp1
    fmove.l #0x90,%fpcr
    fabs.x 12(%a1),%fp2
    fmove.l #0x60,%fpcr
    fadd.x %fp0,%fp2
    fmove.l #0,%fpcr
    fmovem.x %fp0-%fp2,(%a0)
    lea 36(%a0),%a0
    | ---- NaN propagation (two NaNs: source vs destination priority) ----
    fmove.x nan1,%fp0
    fmove.x nan2,%fp1
    fmove.x %fp1,%fp2
    fadd.x %fp0,%fp2
    fmove.x %fp1,%fp3
    fsub.x %fp0,%fp3
    fmove.x %fp1,%fp4
    fmul.x %fp0,%fp4
    fmove.x %fp1,%fp5
    fdiv.x %fp0,%fp5
    fmove.l #2,%fp6
    fsub.x %fp0,%fp6
    fmove.x snan,%fp7
    fabs.x %fp7
    fmovem.x %fp2-%fp7,(%a0)
    lea 72(%a0),%a0
    fmove.x snan,%fp7
    fmove.s %fp7,(%a0)+
    fmove.d %fp7,(%a0)+
    | ---- specials: inf arithmetic, signed zeros, overflow/underflow, single denormal ----
    fmove.l #1,%fp0
    fdiv.l #0,%fp0
    fmove.x %fp0,%fp1
    fadd.x %fp0,%fp1
    fmove.x %fp0,%fp2
    fmul.l #0,%fp2
    fmove.l #0,%fp3
    fneg.x %fp3
    fmove.l #0,%fp4
    fadd.x %fp3,%fp4
    fmove.l #0x20,%fpcr
    fmove.l #0,%fp5
    fadd.x %fp3,%fp5
    fmove.l #0,%fpcr
    lea r6_ok,%a6
    fmove.s 8(%a1),%fp6
r6_ok:
    fmove.x 24(%a1),%fp7
    fsmul.x %fp7,%fp7
    fmovem.x %fp0-%fp7,(%a0)
    lea 96(%a0),%a0
    fmove.x 24(%a1),%fp7
    fmove.s %fp7,(%a0)+
    fmove.s %fp6,(%a0)+
    fmove.d %fp6,(%a0)+
    | ---- FCMP with infinities / zeros ----
    fcmp.x %fp0,%fp1
    fmove.l %fpsr,%d0
    and.l #0x0F000000,%d0
    move.l %d0,(%a0)+
    fcmp.x %fp3,%fp4
    fmove.l %fpsr,%d0
    and.l #0x0F000000,%d0
    move.l %d0,(%a0)+
    fneg.x %fp0,%fp1
    fcmp.x %fp0,%fp1
    fmove.l %fpsr,%d0
    and.l #0x0F000000,%d0
    move.l %d0,(%a0)+
    | ---- control registers: FMOVEM.L lists, FPIAR ----
    fmove.l #0x1230,%fpcr
    fmovem.l %fpcr/%fpsr/%fpiar,-(%sp)
    move.l (%sp),(%a0)+
    move.l 8(%sp),(%a0)+
    fmove.l #0,%fpsr
    fmovem.l (%sp)+,%fpcr/%fpsr/%fpiar
    fmovem.l %fpcr/%fpiar,(%a0)
    addq.l #8,%a0
    fmove.l %fpiar,%a5
    fmove.l #0,%fpcr
    | ---- FTRAPcc ----
    fmove.l #1,%fp0
    ftst.x %fp0
    ftrapeq
    ftrapne.w #0x1234
    ftrapgt.l #0x12345678
    | ---- BSUN ----
    fmove.l #0,%fp1
    fdiv.x %fp1,%fp1
    ftst.x %fp1
    fbgt bsun_bad
    fmove.l %fpsr,%d0
    and.l #0x0F008000,%d0
    move.l %d0,(%a0)+
    fmove.l #0x8000,%fpcr
    lea r3_ok,%a6
    fbgt bsun_bad
r3_ok:
    lea r4_ok,%a6
    fsgt %d1
r4_ok:
    fmove.l #0,%fpcr
    fbngle bsun_ok
bsun_bad:
    move.l #0xBAD,(%a0)+
bsun_ok:
    | ---- FDBcc with odd target -> address error ----
    | ---- FRESTORE: format error, null frame reset ----
    move.l #0x12340000,-(%sp)
    lea r2_ok,%a6
    frestore (%sp)
r2_ok:
    addq.l #4,%sp
    clr.l -(%sp)
    frestore (%sp)+
    fmovem.x %fp0/%fp1,(%a0)
    lea 24(%a0),%a0
    fmove.l %fpcr,(%a0)
    addq.l #4,%a0
    fmove.l %fpsr,(%a0)
    addq.l #4,%a0
    | ---- FSAVE in user mode -> privilege violation ----
    lea 0x6000,%a3
    move.l %a3,%usp
    lea r5_ok,%a6
    andi.w #0xDFFF,%sr
    fsave -(%sp)
r5_ok:
    trap #0
back_super:
    move.l %a0,%d7
    move.l %a1,%d6
    stop #0x2700

| exception handlers: record vector offset, address field, FSAVE frame
h_unimp:
    move.w 6(%sp),(%a0)+
    move.l 8(%sp),(%a0)+
    fsave -(%sp)
    moveq #12,%d7
    move.l %sp,%a4
1:  move.l (%a4)+,(%a0)+
    dbra %d7,1b
    frestore (%sp)+
    fsave -(%sp)
    move.l (%sp),(%a0)+
    lea 52(%sp),%sp
    fsave -(%sp)
    move.l (%sp)+,(%a0)+
    fmove.l %fpiar,%d0
    move.l %d0,(%a0)+
    rte
h_other:
    move.w 6(%sp),(%a0)+
    move.l 2(%sp),(%a0)+
    move.w 6(%sp),%d0
    and.w #0xF000,%d0
    beq 2f
    move.l 8(%sp),(%a0)+
2:  move.w 6(%sp),%d0
    and.w #0x0FFF,%d0
    cmp.w #0x80,%d0
    bne 3f
    move.l #back_super,2(%sp)
    or.w #0x2000,(%sp)
    rte
3:  cmp.w #0x1C,%d0
    beq 5f
    move.l %a6,2(%sp)
5:  rte

    .align 4
consts:
    .long 0x3FF00000,0x00000000      | 1.0 double
    .long 0x00000001                 | single denormal
    .long 0x3FFF0000,0xAAAAAAAA,0xAAAAAAAB   | 4/3 extended (offset 12)
    .long 0x00010000,0x80000000,0x00000000   | tiny extended (offset 24)
nan1: .long 0x7FFF0000,0xC0000000,0x00000011
nan2: .long 0xFFFF0000,0xC0000000,0x00000022
snan: .long 0xFFFF0000,0x80000000,0x00000033
pk:   .long 0x00010001,0x00000000,0x00000000
    .align 4
vectors:
    .long 0,0,0,h_other,h_other,0,0,h_other
    .long h_other,0,0,h_unimp,0,0,h_other,0
    .rept 16
    .long 0
    .endr
    .long h_other,0,0,0,0,0,0,0
    .long 0,0,0,0,0,0,0,0
    .long h_other,0,0,0,0,0,0,h_other
"""

PROG_FPSP = r"""    .text
    .globl _start, done
_start:
    lea 0x1F000,%sp
    lea vtab,%a0
    movec %a0,%vbr
    lea 0x20000,%a5
    moveq #0,%d7
    lea vals,%a4
    | unimplemented monadic ops on a few values
    moveq #4,%d6
1:  fmove.x (%a4),%fp1
    fsin.x %fp1,%fp2
    fetox.x %fp1,%fp3
    fatan.x %fp1,%fp4
    fint.x %fp1,%fp5
    fgetexp.x %fp1,%fp6
    fmovem.x %fp2-%fp6,(%a5)
    lea 60(%a5),%a5
    lea 12(%a4),%a4
    dbra %d6,1b
    fmovecr #0x0f,%fp0
    fmovecr #0x30,%fp1
    fmove.l #7,%fp2
    fmod.l #3,%fp2
    fmove.d #0r100.5,%fp3
    fscale.l #-3,%fp3
    fsincos.x %fp0,%fp4:%fp5
    flog2.s #0r1024.0,%fp6
    lea cbuf,%a0
    move.l #0x3ff00000,(%a0)
    clr.l 4(%a0)
    fsin.d (%a0)+,%fp7
    move.l %a0,(%a5)+
    fmovem.x %fp0-%fp7,(%a5)
    lea 96(%a5),%a5
    | denormal inputs (unsupported data type -> FPSP -> FRESTORE completion)
    lea dvals,%a3
    fmovem.x (%a3),%fp1
    fmove.l #3,%fp2
    fadd.x %fp1,%fp2
    fmove.x %fp1,%fp3
    fmul.l #1000,%fp3
    fmove.x 12(%a3),%fp4
    fabs.x %fp4
    fmove.l #2,%fp5
    fcmp.x %fp1,%fp5
    fmove.l %fpsr,%d0
    and.l #0x0F000000,%d0
    move.l %d0,(%a5)+
    fmove.l #3,%fp6
    fadd.s #0x00000001,%fp6
    fmove.s #0x80400000,%fp7
    fmovem.x %fp1-%fp7,(%a5)
    lea 84(%a5),%a5
    fmovem.x (%a3),%fp1
    fmove.d %fp1,(%a5)+
    fmove.s %fp1,(%a5)+
    fmove.x %fp1,(%a5)+
    | packed decimal
    fmove.p pk15,%fp0
    fmove.p pkneg,%fp1
    fmove.l #2,%fp2
    fadd.p pk15,%fp2
    fmovem.x %fp0-%fp2,(%a5)
    lea 36(%a5),%a5
    fmove.p %fp0,(%a5){#3}
    lea 12(%a5),%a5
    fmove.p %fp1,(%a5){#-4}
    lea 12(%a5),%a5
done:
    move.l %d7,(%a5)+
    stop #0x2700

    .align 4
vals:
    .long 0x3FFF0000,0x80000000,0x00000000
    .long 0xBFFE0000,0xC0000000,0x00000000
    .long 0x40020000,0xA0000000,0x00000000
    .long 0x00000000,0x00000000,0x00000000
    .long 0x3FFB0000,0xCCCCCCCC,0xCCCCCCCD
dvals:
    .long 0x00000000,0x40000000,0x00000000
    .long 0x80000000,0x00000000,0x00012345
pk15: .long 0x00000001,0x50000000,0x00000000
pkneg: .long 0xc0020003,0x14159265,0x35897932
cbuf: .long 0,0,0,0
"""

C_WORKLOAD_FP = r"""typedef unsigned int u32;
static volatile u32 *const out = (u32 *)0x20000;
static double my_sqrt(double x) { double g = x / 2; for (int i = 0; i < 30; i++) g = 0.5 * (g + x / g); return g; }
static float polyf(float x) { return ((0.25f * x - 1.5f) * x + 3.0f) * x - 7.0f; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void isort(double *v, int n) { for (int i = 1; i < n; i++) { double t = v[i]; int j = i - 1; while (j >= 0 && cmp_d(&v[j], &t) > 0) { v[j + 1] = v[j]; j--; } v[j + 1] = t; } }
int main(void) {
    double v[16]; u32 k = 0;
    unsigned s = 12345;
    for (int i = 0; i < 16; i++) { s = s * 1103515245u + 12345u; v[i] = ((int)(s >> 8) % 20001 - 10000) / 7.0; }
    isort(v, 16);
    for (int i = 0; i < 16; i++) { union { double d; u32 w[2]; } u; u.d = v[i]; out[k++] = u.w[0]; out[k++] = u.w[1]; }
    double acc = 0; for (int i = 1; i <= 200; i++) acc += 1.0 / ((double)i * i);
    union { double d; u32 w[2]; } u; u.d = acc; out[k++] = u.w[0]; out[k++] = u.w[1];
    u.d = my_sqrt(2.0); out[k++] = u.w[0]; out[k++] = u.w[1];
    for (int i = -5; i <= 5; i++) { union { float f; u32 w; } q; q.f = polyf(i * 1.37f); out[k++] = q.w; out[k++] = (u32)(int)(q.f * 100.0f); }
    float ff = 1.0f; for (int i = 0; i < 40; i++) ff *= 1.7f; out[k++] = *(u32 *)&ff; out[k++] = (u32)(long long)ff;
    double big = 1e300; big *= 1e10; u.d = big; out[k++] = u.w[0];
    out[k++] = (u32)(-7.9 < -7.0) | ((u32)(acc >= 1.6) << 1) | ((u32)(acc != acc) << 2);
    return (int)(acc * 1000000.0);
}
"""


@unittest.skipUnless(QEMU_M68K and M68K_AS and M68K_LD and M68K_OBJCOPY, "m68k cross tools / qemu-system-m68k missing")
class TestM68k040Stage2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_QEMU.exists():
            raise unittest.SkipTest(f"qemu-system-tm5 not found at {DEFAULT_QEMU}")
        if not EVIDENCE_DIR.exists():
            raise unittest.SkipTest(f"VAIO flash evidence dir not found at {EVIDENCE_DIR}")

    def compare(self, name: str, img: bytes, *, oracles: tuple[str, ...] = ("qemu", "ref"),
                ctrl: tuple[str, ...] = (), fp: bool = False, fpsr: bool = False,
                fpsr_mask: int = 0x0F000000, dump: tuple[int, int] = DUMP,
                max_insns: int = 2_000_000, **kw: object) -> dict[str, object]:
        tm5, res = run_tm5_040(img, max_insns=max_insns, dump=dump, **kw)  # type: ignore[arg-type]
        self.assertIsNotNone(tm5, f"{name}: no report\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}")
        assert tm5 is not None
        self.assertEqual(tm5["kind"], "STOP", f"{name}: did not STOP\n{res['serial']}")
        checked = []
        for oracle in oracles:
            q = run_qemu_040(img, dump=dump) if oracle == "qemu" else run_ref_040(img, dump=dump)
            if q is None:
                continue
            checked.append(oracle)
            ctx = f"{name} vs {oracle}\nTM5 serial:\n{res['serial']}\n{oracle}:\n{q['txt']}"
            for i in range(8):
                self.assertEqual(tm5["d"][i], q["d"][i], f"D{i} {tm5['d'][i]:08X} != {q['d'][i]:08X}\n{ctx}")  # type: ignore[index]
                self.assertEqual(tm5["a"][i], q["a"][i], f"A{i} {tm5['a'][i]:08X} != {q['a'][i]:08X}\n{ctx}")  # type: ignore[index]
            self.assertEqual(tm5["pc"], q["pc"], f"PC\n{ctx}")
            self.assertEqual(tm5["sr"], q["sr"], f"SR {tm5['sr']:04X} != {q['sr']:04X}\n{ctx}")
            self.assertEqual(tm5["mem"].hex(), q["mem"].hex(), f"RAM window\n{ctx}")  # type: ignore[union-attr]
            for c in ctrl:
                self.assertEqual(tm5[c], q[c], f"{c.upper()} {tm5[c]:08X} != {q[c]:08X}\n{ctx}")
            if fp:
                for i in range(8):
                    self.assertEqual(tm5["fp"][i], q["fp"][i], f"FP{i}\n{ctx}")  # type: ignore[index]
            if fpsr:
                self.assertEqual(tm5["fpsr"] & fpsr_mask, q["fpsr"] & fpsr_mask,  # type: ignore[operator]
                                 f"FPSR {tm5['fpsr']:08X} != {q['fpsr']:08X}\n{ctx}")
        self.assertTrue(checked, f"{name}: no oracle available")
        print(f"  [040 {name:22s}] OK vs {'+'.join(checked):9s} in {res['elapsed_s']:.2f}s "
              f"(RET={tm5['ret']}, PC={tm5['pc']:08X})")
        return tm5

    def test_ea_full_extension_words(self) -> None:
        """Scaled index, full-format bd/od, memory indirect pre/post-indexed, suppressed base/index."""
        self.compare("ea_modes", make_image(assemble(PROG_EA)))

    def test_movem_predec_base_register(self) -> None:
        """MOVEM <list>,-(An) with An in the list stores An minus the size on 020+ (68000: An)."""
        self.compare("movem_predec_base", make_image(assemble(PROG_MOVEM_PREDEC_BASE)))

    def test_muldiv_long(self) -> None:
        """MULU/MULS.L 32/64, DIVU/DIVS(L).L 32/64 incl. overflow, DIV0 frames (format $2), EXTB."""
        self.compare("muldiv_long", make_image(assemble(PROG_MULDIV)), ctrl=("vbr",))

    def test_bitfields(self) -> None:
        """BFTST/BFEXTU/BFEXTS/BFFFO/BFCHG/BFCLR/BFSET/BFINS, register and 5-byte memory fields."""
        self.compare("bitfields", make_image(assemble(PROG_BITFIELD)))

    def test_cas_chk2_misc(self) -> None:
        """CAS/CAS2/CHK2/CHK.L/TRAPcc/LINK.L/RTD/MOVE16/MOVES/MOVEC/Bcc.L (+PACK/UNPK vs reference:
        QEMU 11.1 does not implement PACK/UNPK)."""
        cut = PROG_MISC.index("    | PACK/UNPK"), PROG_MISC.index("    | LINK.L / RTD")
        self.compare("misc_no_pack", make_image(assemble(PROG_MISC[:cut[0]] + PROG_MISC[cut[1]:])),
                     ctrl=("sfc", "dfc"))
        self.compare("misc_pack_unpk", make_image(assemble(PROG_MISC)), oracles=("ref",))

    def test_exceptions_vbr_frames_rte(self) -> None:
        """TRAP/line A/line F/ILLEGAL/privilege (user mode)/MSP-ISP switching/TRAPV; RTE formats
        $0/$2; format error + odd-PC address error vs reference (QEMU models neither)."""
        cut = PROG_EXC.index("    | format error"), PROG_EXC.index("    | RTE with format 2")
        cut2 = PROG_EXC.index("    | odd PC address error"), PROG_EXC.index("after_odd:")
        q_src = PROG_EXC[:cut[0]] + PROG_EXC[cut[1]:cut2[0]] + PROG_EXC[cut2[1]:]
        q_src = q_src.replace("    jmp fmt_back\n", "    rte\n").replace("    jmp after_odd\n", "    rte\n")
        self.compare("exceptions", make_image(assemble(q_src)), ctrl=("usp", "isp", "msp", "vbr"))
        self.compare("exceptions_full", make_image(assemble(PROG_EXC)), oracles=("ref",),
                     ctrl=("usp", "isp", "msp", "vbr"))

    def test_mmu_tables_faults_ptest(self) -> None:
        """TC.E 4K tables, remap, WP, invalid page fault + restart, supervisor-only from user,
        indirect descriptor, PTEST/MMUSR, DTT0, PFLUSH, U/M updates (vs reference: QEMU's softmmu
        TLB misses M-bit updates, DTTx-write flushes and indirect-descriptor U updates)."""
        self.compare("mmu", make_image(assemble(PROG_MMU)), oracles=("ref",),
                     ctrl=("usp", "isp", "vbr", "sfc", "dfc", "tc", "mmusr"))

    def test_pflush_dfc_4k_8k_and_undefined(self) -> None:
        """PFLUSH(An): DFC 1/2 user-only, 5/6 supervisor-only, undefined DFC fallback both;
        4K only one half, 8K both 4K soft-TLB halves.  Model expectation is 68040 manual semantics
        (QEMU/Python references clear the whole ATC and cannot be the oracle for selective keeps)."""
        for name, gen in (("pflush_4k", prog_pflush_dfc_4k), ("pflush_8k", prog_pflush_8k)):
            src, exp = gen()
            tm5, res = run_tm5_040(make_image(assemble(src)), dump=(0x20000, 4 * len(exp)))
            self.assertIsNotNone(tm5, f"{name}: {res['serial'][-2000:]}")
            assert tm5 is not None
            vals = list(struct.unpack_from(">" + str(len(exp)) + "I", tm5["mem"]))
            self.assertEqual(vals, exp, f"{name}: {vals} != {exp}\n{res['serial'][-2000:]}")
            self.assertEqual(tm5["kind"], "STOP")
            print(f"  [040 {name:22s}] OK in {res['elapsed_s']:.2f}s ({len(exp)} log words)")

    def test_interrupts_msp_throwaway_stop(self) -> None:
        """Autovectored level-3 flat timer: IPL masking, M=1 -> format $0 on MSP + $1 throwaway on
        ISP, RTE through the throwaway frame, STOP wake-up (self-checking)."""
        tm5, res = run_tm5_040(make_image(assemble(PROG_IRQ)), poll_every=50, timer_level=3, timer_period=4)
        self.assertIsNotNone(tm5, res["serial"])
        assert tm5 is not None
        mem = tm5["mem"]
        exp = bytes.fromhex("230923092309" "00007FF8" "3309" "106C" "00006FF8" "3009" "006C" "2300"
                            "00007000" "2300" "2300" "00000006" "00007000" "00008000" "2700")
        self.assertEqual(mem[:len(exp)].hex(), exp.hex(), res["serial"])  # type: ignore[index]
        self.assertEqual(tm5["kind"], "STOP")
        print(f"  [040 interrupts            ] OK in {res['elapsed_s']:.2f}s (RET={tm5['ret']})")

    def test_c_workload_sort_crc_int64(self) -> None:
        """m68k-elf-gcc -m68040 -O2: quicksort, CRC32, 64-bit mul/div (libgcc), bitfield structs,
        switch jump tables."""
        code, entry = compile_c(C_WORKLOAD_1)
        self.compare("c_sort_crc_int64", make_image(code, entry=entry))

    def test_fpu_formats_arith_cc(self) -> None:
        """FMOVE in/out (L/S/X/W/D/B, #imm, Dn), FADD..FSQRT + FS*/FD*/FSGL*, all 4 rounding modes,
        Inf/NaN/-0 specials, FCMP/FTST + 24 FScc predicates, FBcc.W/.L, FMOVEM static/dynamic
        -(An)/(An)+, FPCR/FPIAR. QEMU 11.1 lacks FDBcc/FPIAR and writes all of Dn for FMOVE.W/.B."""
        dump = (0x20000, 0x300)
        a, b = PROG_FPU.index("    moveq #5,%d1\n    moveq #0,%d0\n    fmove.l #0,%fp0\nfdb_lp:"), PROG_FPU.index("    fnop\n")
        q_src = (PROG_FPU[:a] + PROG_FPU[b:]).replace("    move.l #0x11223344,%d6\n", "    moveq #0,%d6\n")
        q_src = q_src.replace("    move.l #0x55667788,%d7\n", "    moveq #0,%d7\n")
        q_src = q_src.replace("    fmove.l #0x12345678,%fpiar\n    fmove.l %fpiar,%d4\n", "")
        self.compare("fpu_qemu_subset", make_image(assemble(q_src)), fp=True, fpsr=True, dump=dump)
        self.compare("fpu_full", make_image(assemble(PROG_FPU)), oracles=("ref",), fp=True, fpsr=True,
                     dump=dump)

    def test_fpu_traps_frames(self) -> None:
        """68040 FPU traps vs the reference: unimplemented FSIN/FETOX/FINT/FMOD/FGETEXP/FMOVECR
        (vector 11, format $2, UNIMP FSAVE frame, FRESTORE round trip), packed/denormal operands
        (vector 55, BUSY frame, format $3 for FMOVE out), BSUN, FTRAPcc, int saturation, FPCR
        precision on FMOVE/FABS/FNEG, NaN propagation, FRESTORE null/format error, FSAVE privilege."""
        self.compare("fpu_traps", make_image(assemble(PROG_FPU_TRAPS)), oracles=("ref",), fp=True,
                     fpsr=True, fpsr_mask=0xFFFFFFFF, dump=(0x20000, 0x600))

    @unittest.skipUnless(os.environ.get("M68K_FPSP040_SRC"), "set M68K_FPSP040_SRC (Linux arch/m68k/fpsp040)")
    def test_fpu_motorola_fpsp(self) -> None:
        """The real Motorola 68040 FPSP (Linux arch/m68k/fpsp040) as the vector 11/55 handlers:
        transcendentals, FMOVECR, FMOD/FSCALE, denormal inputs completed by FRESTORE of the BUSY
        frame, packed decimal in/out — bit-exact vs the reference."""
        import test_m68k_040 as ref_tests

        objs = ref_tests.build_fpsp()
        with tempfile.TemporaryDirectory(prefix="m040-fpsp-") as td:
            p = Path(td)
            (p / "p.s").write_text(PROG_FPSP.replace("lea 0x8000,%sp", "lea 0x1F000,%sp") + ref_tests._fpsp_vtab())
            subprocess.run([M68K_AS, "-m68040", "-o", str(p / "p.o"), str(p / "p.s")], check=True)
            subprocess.run([M68K_LD, "-Ttext", hex(ORG), "-e", "_start", "-o", str(p / "t.elf"),
                            str(p / "p.o"), *objs], check=True)
            subprocess.run([M68K_OBJCOPY, "-O", "binary", str(p / "t.elf"), str(p / "t.bin")], check=True)
            code = (p / "t.bin").read_bytes()
        tm5 = self.compare("fpu_fpsp", make_image(code), oracles=("ref",), fp=True, fpsr=True,
                           fpsr_mask=0xFFFFFFFF, max_insns=5_000_000, dump=(0x20000, 0x300))
        self.assertEqual(tm5["d"][7], 0, "FPSP took an unexpected exit")  # type: ignore[index]

    def test_c_workload_double_float(self) -> None:
        """m68k-elf-gcc -m68040 -O2 floating point: insertion sort of doubles, series sums, Newton
        sqrt, float polynomials, float/double <-> int conversions (FPCR round-to-zero), overflow."""
        code, entry = compile_c(C_WORKLOAD_FP)
        self.compare("c_double_float", make_image(code, entry=entry), fp=True, fpsr=True)

    def test_audit_tm5_blob(self) -> None:
        raw = stage2_040()
        stats = audit_tm5_blob("m68k040_stage2(flat)", raw, base=M040_CODE_BASE)
        self.assertGreater(stats["molecules"], 1000)
        _raw, syms = build_m68k040_binary()
        raw_nofpu, syms_nofpu = build_m68k040_binary(emit_fpu=False)
        audit_tm5_blob("m68k040_stage2(nofpu)", raw_nofpu, base=M040_CODE_BASE)
        print(f"  [040 audit] {len(raw):,} bytes, core {syms['__core_bytes']:,} bytes "
              f"(FPU {syms['__core_bytes'] - syms_nofpu['__core_bytes']:,}), {stats['molecules']:,} molecules")


if __name__ == "__main__":
    unittest.main(verbosity=2)
