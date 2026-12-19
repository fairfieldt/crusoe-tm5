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
                max_insns: int = 2_000_000, **kw: object) -> dict[str, object]:
        tm5, res = run_tm5_040(img, max_insns=max_insns, **kw)  # type: ignore[arg-type]
        self.assertIsNotNone(tm5, f"{name}: no report\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}")
        assert tm5 is not None
        self.assertEqual(tm5["kind"], "STOP", f"{name}: did not STOP\n{res['serial']}")
        checked = []
        for oracle in oracles:
            q = run_qemu_040(img) if oracle == "qemu" else run_ref_040(img)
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
                self.assertEqual(tm5["fpsr"], q["fpsr"], f"FPSR\n{ctx}")
        self.assertTrue(checked, f"{name}: no oracle available")
        print(f"  [040 {name:22s}] OK vs {'+'.join(checked):9s} in {res['elapsed_s']:.2f}s "
              f"(RET={tm5['ret']}, PC={tm5['pc']:08X})")
        return tm5

    def test_ea_full_extension_words(self) -> None:
        """Scaled index, full-format bd/od, memory indirect pre/post-indexed, suppressed base/index."""
        self.compare("ea_modes", make_image(assemble(PROG_EA)))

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

    def test_audit_tm5_blob(self) -> None:
        raw = stage2_040()
        stats = audit_tm5_blob("m68k040_stage2(flat)", raw, base=M040_CODE_BASE)
        self.assertGreater(stats["molecules"], 1000)
        raw_nofpu, syms = build_m68k040_binary(emit_fpu=False)
        audit_tm5_blob("m68k040_stage2(nofpu)", raw_nofpu, base=M040_CODE_BASE)
        print(f"  [040 audit] {len(raw):,} bytes, core {syms['__core_bytes']:,} bytes")


if __name__ == "__main__":
    unittest.main(verbosity=2)
