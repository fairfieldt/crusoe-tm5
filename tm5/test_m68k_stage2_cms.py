#!/usr/bin/env python3
"""End-to-end tests for Stage-2 Native TM5800 Motorola 68000 & Macintosh Plus on qemu-system-tm5.

Exercises:
  - Milestone 2: 6 real Motorola 68000 guest programs (`fib`, `sort`, `crc`, `muldiv`,
    `flag_shift_div_stress`, `mac-linea`) running 100% natively in Stage-2 TM5800 CMS on
    `qemu-system-tm5 -M vaio-c1msx`, cross-checked bit-for-bit against `Reference`.
  - Milestone 3: Unmodified 128 KiB Macintosh Plus ROM (`vMac.ROM`) booting natively on
    `qemu-system-tm5 -M vaio-c1msx` to the flashing `?` floppy icon with live VGA output.
  - Milestone 4: Real Macintosh Plus System 6 (`vMac.ROM` + `disk1.dsk`) booting natively
    on `qemu-system-tm5 -M vaio-c1msx` via native TM5800 IDE PIO / DRAM `.Sony` driver.
  - Milestone 5: Stage-2 VLIW Dynamic Binary Translator speedup + native Sony VAIO
    `1280x600` 1-bit Macintosh Plus desktop rendered via Bochs VBE 32bpp!
"""

from __future__ import annotations

import functools
import json
import os
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path

from cms_mod_loader import (
    MSR_STAGE1_ID,
    MSR_STAGE1_LOAD,
    STAGE1_MAGIC_EAX,
    STAGE1_VERSION_EDX,
    STAGE2_FLAG_TAKEOVER,
    build_modded_flash,
    build_stage2_descriptor,
)
from m68k_asm import (
    build_prog_crc16_and_bits,
    build_prog_insertion_sort,
    build_prog_mac_quickdraw_and_linea,
    build_prog_multiprec_muldiv,
    build_prog_recursive_fib,
)
from m68k_frontend import Reference, State, run as run_m68k_ref
from mac_plus import patch_rom_screen_size, patch_rom_sony_driver
import test_tm5_m68k as _t68k
from m68k_stage2_bus import (
    CFG_FLAG_ENABLE_JIT,
    CFG_FLAG_HW_TSC,
    CFG_FLAG_NO_QEMU_EXIT,
    CFG_FLAG_REALTIME_VBL,
    CFG_FLAG_WARMSTART,
    MAC_CONFIG_GUEST_ADDR,
    MAC_GUEST_DISK_BASE,
    MAC_GUEST_RAM_BASE,
    MAC_GUEST_ROM_BASE,
    STAGE2_CODE_BASE,
)
from m68k_stage2_cms import (
    build_m68k_stage2_binary,
    build_mac_config,
)
from m68k040_jit_audit import audit_latencies
from m68k_jit_vliw import emit_m68k_jit
from tm5_subword_audit import NOP, audit_code, audit_widths, decode, words
from test_rv32_stage2_cms import (
    DEFAULT_EVIDENCE_DIR,
    LOAD_TABLE_GUEST_ADDR,
    STAGE2_DESC_GUEST_ADDR,
    _X86Asm,
)

DEFAULT_QEMU = _t68k._find_qemu_tm5() or Path("/Users/fairfieldt/dev/crusoe-tm5/qemu/build/qemu-system-tm5")


def _find_evidence_dir() -> Path:
    for cand in (
        os.environ.get("VAIO_CMS_EVIDENCE"),
        str(DEFAULT_EVIDENCE_DIR),
        "/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213",
    ):
        if cand and Path(cand).is_dir():
            return Path(cand)
    return DEFAULT_EVIDENCE_DIR


EVIDENCE_DIR = _find_evidence_dir()

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VMAC_ROM = Path("/Users/fairfieldt/dev/pack9-code-tools/emulator-envs/system6-lsc/mvm/vMac.ROM")
DEFAULT_SYS6_DISK = Path("/Users/fairfieldt/dev/pack9-code-tools/emulator-envs/system6-lsc/mvm/disk1.dsk")
DEFAULT_MBR_SNAP = Path(
    os.environ.get(
        "M68K_VAIO_MBR_SNAP",
        str(Path(tempfile.gettempdir()) / "vaio-c1msx-m68k-mbr.snap"),
    )
)


def build_m68k_loader_mbr(
    *,
    vga_mode: int = 0,
    vbe_width: int = 0,
    vbe_height: int = 0,
) -> bytes:
    """Build a 512-byte x86 MBR that optionally sets VGA Mode 11h or Bochs VBE 32bpp,
    loads the LBA-1 load table entries into guest physical DRAM, and hands over to
    Stage-2 native TM5800 CMS via WRMSR 0x8086C0DF (`STAGE2_FLAG_TAKEOVER=2`)."""
    x = _X86Asm(0x7C00)
    # 16-bit real mode setup: cli; cld; xor ax, ax; mov ds/es/ss, ax; mov sp, 0x7c00
    x.emit(b"\xFA\xFC\x31\xC0\x8E\xD8\x8E\xC0\x8E\xD0\xBC\x00\x7C")
    if vga_mode == 1:
        # Standard VGA Mode 11h: 640x480x1bpp at 0xA0000 (works on QEMU & real VAIO!)
        x.emit(b"\xB8\x11\x00\xCD\x10\xFA\xFC")

    # Fast A20 via port 0x92 + lgdt + enter 32-bit flat protected mode (PE=1, PG=0)
    x.emit(b"\xE4\x92\x0C\x02\xE6\x92")
    x.emit(b"\x0F\x01\x16")
    x.abs16("gdt_desc")
    x.emit(b"\x0F\x20\xC0\x66\x83\xC8\x01\x0F\x22\xC0")
    x.emit(b"\x66\xEA")
    x.abs32("pm32")
    x.emit(b"\x08\x00")

    # 32-bit Flat Protected Mode
    x.label("pm32")
    x.emit(b"\x66\xB8\x10\x00\x8E\xD8\x8E\xC0\x8E\xD0\xBC\x00\x7C\x00\x00")

    # Verify Stage-1 RDMSR 0x8086C0DE == "TM5M" : 0x00010000
    x.emit(b"\xB9" + struct.pack("<I", MSR_STAGE1_ID))
    x.emit(b"\x0F\x32")
    x.emit(b"\x3D" + struct.pack("<I", STAGE1_MAGIC_EAX))
    x.jcc8(0x74, "s1_ok1")
    x.label("fail")
    x.emit(b"\xB0\x01\xE6\xF4\xF4\xEB\xFD")
    x.label("s1_ok1")
    x.emit(b"\x81\xFA" + struct.pack("<I", STAGE1_VERSION_EDX))
    x.jcc8(0x75, "fail")

    # Read LBA 1 (load table) to LOAD_TABLE_GUEST_ADDR
    x.emit(b"\xB8" + struct.pack("<I", 1))
    x.emit(b"\xB9" + struct.pack("<I", 1))
    x.emit(b"\xBF" + struct.pack("<I", LOAD_TABLE_GUEST_ADDR))
    x.call32("ide_read")

    # Walk load table {lba, sectors, dst_phys, zero_bytes}
    x.emit(b"\xBE" + struct.pack("<I", LOAD_TABLE_GUEST_ADDR))
    x.label("tbl_loop")
    x.emit(b"\x8B\x06\x8B\x4E\x04\x8B\x7E\x08\x8B\x5E\x0C")
    x.emit(b"\x89\xCA\x09\xDA")
    x.jcc8(0x74, "tbl_done")

    x.label("chunk_loop")
    x.emit(b"\x85\xC9")
    x.jcc8(0x74, "do_zero")
    x.emit(b"\x50\x51\x83\xF9\x7F")
    x.jcc8(0x76, "chunk_ok")
    x.emit(b"\xB9\x7F\x00\x00\x00")
    x.label("chunk_ok")
    x.emit(b"\x51")
    x.call32("ide_read")
    x.emit(b"\x5A\x59\x58\x01\xD0\x29\xD1")
    x.jmp8("chunk_loop")

    x.label("do_zero")
    x.emit(b"\x89\xD9\x30\xC0\xF3\xAA\x83\xC6\x10")
    x.jmp8("tbl_loop")

    x.label("tbl_done")
    if vga_mode == 2 and vbe_width > 0 and vbe_height > 0:
        # Ensure PCI VGA (00:0c.0 = 0x80006000) has BAR0 assigned & MSE+IOSE enabled!
        # Read BAR0 (0x80006010); if 0, program 0xE0000000.
        x.emit(b"\xB8\x10\x60\x00\x80\x66\xBA\xF8\x0C\xEF\x66\xBA\xFC\x0C\xED")
        x.emit(b"\x83\xE0\xF0\x85\xC0")  # and eax, ~0xF; test eax, eax
        x.jcc8(0x75, "vga_bar_ok")
        x.emit(b"\xB8\x10\x60\x00\x80\x66\xBA\xF8\x0C\xEF")
        x.emit(b"\xB8\x00\x00\x00\xE0\x66\xBA\xFC\x0C\xEF")  # BAR0 = 0xE0000000
        x.label("vga_bar_ok")
        x.emit(b"\xA3" + struct.pack("<I", MAC_CONFIG_GUEST_ADDR + 0x30))
        # Enable IO + Memory Space (PCI reg 0x04 |= 0x03)
        x.emit(b"\xB8\x04\x60\x00\x80\x66\xBA\xF8\x0C\xEF\x66\xBA\xFC\x0C\xED")
        x.emit(b"\x83\xC8\x03\x50\xB8\x04\x60\x00\x80\x66\xBA\xF8\x0C\xEF\x58\x66\xBA\xFC\x0C\xEF")
        # Enable VGA display unblank (PAS=0x20 on 0x3C0 after 0x3DA reset) & Graphics Mode (GR6=0x05)
        x.emit(b"\x66\xBA\xDA\x03\xEC")              # mov dx, 0x3DA; in al, dx
        x.emit(b"\x66\xBA\xC0\x03\xB0\x20\xEE")      # mov dx, 0x3C0; mov al, 0x20; out dx, al
        x.emit(b"\x66\xBA\xCE\x03\x66\xB8\x06\x05\x66\xEF")  # out 0x3CE, 0x0506 (GR6=5)
        # Program 5 Bochs VBE DISPI (reg, val) pairs from compact table
        x.emit(b"\xBE")
        x.abs32("vbe_tbl")
        x.emit(b"\xB9\x05\x00\x00\x00")              # mov ecx, 5
        x.label("vbe_lp")
        x.emit(b"\x66\xBA\xCE\x01\x66\xAD\x66\xEF")  # mov dx, 0x1CE; lodsw; out dx, ax
        x.emit(b"\x66\x42\x66\xAD\x66\xEF\x49")      # inc dx (0x1CF); lodsw; out dx, ax; dec ecx
        x.jcc8(0x75, "vbe_lp")

    # Configure i8042 Set-2->Set-1 translation (0x60 <- 0x40), enable kbd (0xAE) + AUX mouse (0xA8, 0xD4 0xF4), drain ACK
    x.emit(b"\xB0\x60\xE6\x64\xB0\x40\xE6\x60\xB0\xAE\xE6\x64\xB0\xA8\xE6\x64\xB0\xD4\xE6\x64\xB0\xF4\xE6\x60\xE4\x60")

    # Invoke Stage-1 WRMSR 0x8086C0DF -> permanent Stage-2 takeover!
    x.emit(b"\xB9" + struct.pack("<I", MSR_STAGE1_LOAD))
    x.emit(b"\xB8" + struct.pack("<I", STAGE2_DESC_GUEST_ADDR))
    x.emit(b"\x31\xD2\x0F\x30")
    x.emit(b"\xB0\x01\xE6\xF4\xF4\xEB\xFD")

    # ide_read(eax=lba, ecx=count (1..127), edi=dst)
    x.label("ide_read")
    x.emit(b"\x50\x51\x66\xBA\xF7\x01")
    x.label("ide_w1")
    x.emit(b"\xEC\xA8\x80")
    x.jcc8(0x75, "ide_w1")
    x.emit(b"\x8B\x44\x24\x04\xC1\xE8\x18\x0C\xE0\x66\xBA\xF6\x01\xEE")
    x.emit(b"\x8A\x04\x24\x66\xBA\xF2\x01\xEE")
    x.emit(b"\x8B\x44\x24\x04\x66\xBA\xF3\x01\xEE")
    x.emit(b"\xC1\xE8\x08\x66\xBA\xF4\x01\xEE")
    x.emit(b"\xC1\xE8\x08\x66\xBA\xF5\x01\xEE")
    x.emit(b"\xB0\x20\x66\xBA\xF7\x01\xEE\x59")
    x.label("ide_sec_loop")
    x.emit(b"\x66\xBA\xF7\x01")
    x.label("ide_w2")
    x.emit(b"\xEC\xA8\x80")
    x.jcc8(0x75, "ide_w2")
    x.emit(b"\xA8\x08")
    x.jcc8(0x74, "ide_w2")
    x.emit(b"\x51\x66\xBA\xF0\x01\xB9\x00\x01\x00\x00\x66\xF3\x6D\x59\x49")
    x.jcc8(0x75, "ide_sec_loop")
    x.emit(b"\x58\xC3")

    # GDT
    x.label("gdt")
    x.emit(struct.pack("<QQQ", 0, 0x00CF9A000000FFFF, 0x00CF92000000FFFF))
    x.label("gdt_desc")
    x.emit(struct.pack("<H", 23))
    x.abs32("gdt")
    if vga_mode == 2 and vbe_width > 0 and vbe_height > 0:
        x.label("vbe_tbl")
        x.emit(struct.pack("<10H", 4, 0, 1, vbe_width, 2, vbe_height, 3, 32, 4, 0x0001))

    code = x.finalize()
    if len(code) > 510:
        raise ValueError(f"M68k loader MBR too large: {len(code)} bytes")
    mbr = bytearray(512)
    mbr[: len(code)] = code
    mbr[510:512] = b"\x55\xAA"
    return bytes(mbr)


def build_m68k_boot_disk(
    *,
    stage2_code: bytes,
    config_bytes: bytes,
    guest_ram_init: bytes = b"",
    guest_ram_zero: int = 0,
    rom_bytes: bytes = b"",
    dram_disk_bytes: bytes = b"",
    vga_mode: int = 0,
    vbe_width: int = 0,
    vbe_height: int = 0,
) -> bytes:
    """Build a bootable IDE primary master image for `qemu-system-tm5 -M vaio-c1msx`."""
    stage2_desc = build_stage2_descriptor(
        stage2_code,
        dest_cms_addr=STAGE2_CODE_BASE,
        entry_offset=0,
        flags=STAGE2_FLAG_TAKEOVER,
    )
    mbr = build_m68k_loader_mbr(vga_mode=vga_mode, vbe_width=vbe_width, vbe_height=vbe_height)
    table = bytearray(512)
    payloads = bytearray()
    cur_lba = 2
    entries: list[tuple[int, int, int, int]] = []

    def add_entry(data: bytes, dst_guest: int, zero_bytes: int = 0) -> None:
        nonlocal cur_lba
        padded = data + bytes(((len(data) + 511) & ~511) - len(data))
        secs = len(padded) // 512
        entries.append((cur_lba, secs, dst_guest, zero_bytes))
        payloads.extend(padded)
        cur_lba += secs

    add_entry(stage2_desc, STAGE2_DESC_GUEST_ADDR, 0)
    add_entry(config_bytes, MAC_CONFIG_GUEST_ADDR, 0)
    if guest_ram_init or guest_ram_zero:
        add_entry(guest_ram_init, MAC_GUEST_RAM_BASE, guest_ram_zero)
    if rom_bytes:
        add_entry(rom_bytes, MAC_GUEST_ROM_BASE, 0)
    if dram_disk_bytes:
        add_entry(dram_disk_bytes, MAC_GUEST_DISK_BASE, 0)

    for idx, entry in enumerate(entries):
        struct.pack_into("<4I", table, idx * 16, *entry)

    disk = mbr + bytes(table) + bytes(payloads)
    if len(disk) < (2 << 20):
        disk += bytes((2 << 20) - len(disk))
    return disk


def ppm_to_png(ppm_path: Path, png_path: Path) -> tuple[int, int]:
    """Convert a binary P6 PPM (from QEMU QMP `screendump`) into a PNG file (pure stdlib)."""
    raw = ppm_path.read_bytes()
    assert raw[:2] == b"P6", f"Expected P6 PPM, got {raw[:16]!r}"
    idx = 2
    tokens: list[bytes] = []
    while len(tokens) < 3:
        while idx < len(raw) and raw[idx] in b" \t\r\n":
            idx += 1
        if raw[idx] == ord("#"):
            while idx < len(raw) and raw[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < len(raw) and raw[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(raw[start:idx])
    idx += 1  # single whitespace byte after maxval
    w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    assert maxval == 255
    rgb = raw[idx : idx + w * h * 3]

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    rows = bytearray()
    stride = w * 3
    for y in range(h):
        rows.append(0)
        rows.extend(rgb[y * stride : (y + 1) * stride])
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(rows), 6))
        + _chunk(b"IEND", b"")
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(png)
    return w, h


def _qmp_connect(sock_path: Path) -> tuple[socket.socket, object]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(str(sock_path))
    f = s.makefile("rwb", buffering=0)
    f.readline()  # greeting
    f.write(b'{"execute":"qmp_capabilities"}\n')
    f.readline()
    return s, f


def _qmp_cmd(f: object, cmd: dict[str, object]) -> dict[str, object]:
    f.write((json.dumps(cmd) + "\n").encode("utf-8"))  # type: ignore[attr-defined]
    while True:
        line = f.readline()  # type: ignore[attr-defined]
        if not line:
            return {}
        obj = json.loads(line.decode("utf-8"))
        if "return" in obj or "error" in obj:
            return obj


def _qmp_screendump(sock_path: Path, ppm_path: Path) -> bool:
    """Capture a QEMU VGA/VBE framebuffer dump via QMP `screendump`."""
    try:
        s, f = _qmp_connect(sock_path)
        resp = _qmp_cmd(f, {"execute": "screendump", "arguments": {"filename": str(ppm_path)}})
        f.close()  # type: ignore[attr-defined]
        s.close()
        return "return" in resp and ppm_path.exists()
    except OSError:
        return False


def ensure_vaio_mbr_snapshot(
    *,
    stage2_code: bytes,
    qemu: Path = DEFAULT_QEMU,
    evidence_dir: Path = EVIDENCE_DIR,
    snap_path: Path = DEFAULT_MBR_SNAP,
) -> Path:
    """Ensure a reusable VAIO MBR snapshot exists (speeds up subsequent runs from ~60s to <1s!)."""
    if snap_path.exists() and snap_path.stat().st_size > 0:
        return snap_path
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = build_mac_config(mode=0, max_insns=10, init_pc=0x400, init_sp=0x8000)
    ram_init = bytearray(0x500)
    ram_init[0x400:0x404] = b"\x4E\x72\x27\x00"  # STOP #$2700
    disk = build_m68k_boot_disk(stage2_code=stage2_code, config_bytes=cfg, guest_ram_init=bytes(ram_init))
    res = run_m68k_on_tm5(
        disk_bytes=disk,
        qemu=qemu,
        evidence_dir=evidence_dir,
        save_mbr=snap_path,
        load_mbr=None,
        timeout_s=180.0,
        stream_serial=True,
    )
    if not snap_path.exists() or snap_path.stat().st_size == 0:
        raise RuntimeError(
            f"Failed to create VAIO MBR snapshot at {snap_path} "
            f"(stopped={res['stopped']}, rc={res['returncode']}, elapsed={res['elapsed_s']:.1f}s)\n"
            f"serial:\n{res['serial']}\nstderr:\n{res['stderr']}"
        )
    return snap_path


# The 68040 JIT's hardware TLB (m68k040_hwtlb) needs qemu-system-tm5 with the TM5800 HW TLB model (qemu branch
# tm5-hwtlb-model: 66fdbe0, 6bac0ae, 49e2ec3, 261175a), enabled by $QHWTLB=1.  A Stage-2 that has it is recognised by the
# branch to stock 0x11b0a0 that only its handlers contain; a qemu without the model is an error, not a skip.
HWTLB_IMAGE_MARK = struct.pack("<I", 0x80023614)


@functools.lru_cache(maxsize=None)
def qemu_has_hwtlb_model(qemu: Path) -> bool:
    try:
        data = Path(qemu).read_bytes()
    except OSError:
        return False
    return all(m in data for m in (b"QHWTLB_FORCE", b"hwt-epc-bit31", b"icache-off-stale-code"))


@functools.lru_cache(maxsize=None)
def qemu_machine_options(qemu: Path) -> frozenset[str]:
    """Optional vaio-c1msx properties this qemu-system-tm5 has (silicon branch: subword-merge,
    code-dump)."""
    r = subprocess.run([str(qemu), "-M", "vaio-c1msx,help"], capture_output=True, text=True, check=False)
    return frozenset(re.findall(r"^\s*([\w-]+)=", r.stdout, re.M))


def run_m68k_on_tm5(
    *,
    disk_bytes: bytes,
    hda_path_override: Path | None = None,
    slave_disk_path: Path | None = None,
    qemu: Path = DEFAULT_QEMU,
    evidence_dir: Path = EVIDENCE_DIR,
    save_mbr: Path | None = None,
    load_mbr: Path | None = None,
    stop_marker: bytes | None = None,
    stop_marker_count: int = 1,
    screendump_ppm: Path | None = None,
    qmp_on_marker: bytes | None = None,
    qmp_on_marker_count: int = 1,
    qmp_callback: object | None = None,
    timeout_s: float = 60.0,
    stream_serial: bool = False,
    code_dump: Path | None = None,
    qemu_args: tuple[str, ...] = (),
) -> dict[str, object]:
    """Boot a Stage-2 M68k disk image on `qemu-system-tm5 -M vaio-c1msx`.

    Sub-word loads keep the destination's upper bits, as on the real chip, if this QEMU can do it
    (TM5_SUBWORD_MERGE=0: zero-extend).  `code_dump`: write native code memory there at exit."""
    modded_flash, _container, _report = build_modded_flash(evidence_dir)

    with tempfile.TemporaryDirectory(prefix="m68k-stage2-") as tmpdir:
        td = Path(tmpdir)
        rom_path = td / "sony-mod1.rom"
        disk_path = td / "m68k-boot.raw"
        serial_path = td / "serial.log"
        qerr_path = td / "qemu.stderr"
        qmp_sock = td / "qmp.sock"

        rom_path.write_bytes(modded_flash)
        if hda_path_override is None:
            disk_path.write_bytes(disk_bytes)
            hda_arg = f"file={disk_path},format=raw,if=ide,index=0,snapshot=on"
        else:
            hda_arg = f"file={hda_path_override},format=raw,if=ide,index=0"

        mopt = (
            "vaio-c1msx,cold-reset=on,stock-flash-check=off,"
            "send-f1=on,trace=off,strict=off,bundle-limit=0"
        )
        if "subword-merge" in qemu_machine_options(qemu) and os.environ.get("TM5_SUBWORD_MERGE") != "0":
            mopt += ",subword-merge=on"
        if code_dump is not None:
            mopt += f",code-dump={code_dump.resolve()}"
        if save_mbr is not None:
            mopt += f",save-mbr={save_mbr.resolve()}"
        if load_mbr is not None:
            mopt += f",load-mbr={load_mbr.resolve()}"

        cmd = [
            str(qemu),
            "-M",
            mopt,
            "-L",
            str(qemu.parents[1] / "pc-bios"),
            "-bios",
            str(rom_path),
            "-drive",
            hda_arg,
            "-accel",
            "tcg",
            "-nodefaults",
            *qemu_args,
            "-serial",
            f"file:{serial_path}",
            "-device",
            "isa-debug-exit,iobase=0xf4,iosize=4",
        ]
        if slave_disk_path is not None:
            cmd += ["-drive", f"file={slave_disk_path},format=raw,if=ide,index=1,snapshot=on"]
        if screendump_ppm is not None or qmp_callback is not None:
            cmd += [
                "-display",
                "none",
                "-qmp",
                f"unix:{qmp_sock},server=on,wait=off",
            ]
        else:
            cmd += ["-nographic"]

        t0 = time.monotonic()
        deadline = t0 + timeout_s
        stopped = None
        seen = 0
        dumped = False
        qmp_ran = False
        env = None
        if HWTLB_IMAGE_MARK in disk_bytes:
            if not qemu_has_hwtlb_model(qemu):
                raise RuntimeError(f"{qemu} has no TM5800 HW TLB model, which this Stage-2 needs: set $QEMU_TM5 to a "
                                   "qemu-system-tm5 built from the tm5-hwtlb-model branch")
            env = dict(os.environ, QHWTLB=os.environ.get("QHWTLB") or "1")
        with qerr_path.open("wb") as ferr:
            proc = subprocess.Popen(cmd, cwd=td, stdout=subprocess.DEVNULL, stderr=ferr, env=env)
            try:
                while proc.poll() is None:
                    if serial_path.exists():
                        data = serial_path.read_bytes()
                        if len(data) > seen:
                            if stream_serial:
                                sys.stdout.buffer.write(data[seen:])
                                sys.stdout.buffer.flush()
                            seen = len(data)
                        if (
                            qmp_callback is not None
                            and not qmp_ran
                            and qmp_on_marker is not None
                            and data.count(qmp_on_marker) >= qmp_on_marker_count
                        ):
                            qmp_ran = True
                            qmp_callback(qmp_sock)
                        if stop_marker is not None and data.count(stop_marker) >= stop_marker_count:
                            if screendump_ppm is not None and not dumped:
                                dumped = _qmp_screendump(qmp_sock, screendump_ppm)
                            stopped = "MARKER"
                            proc.terminate()
                            break
                    if time.monotonic() >= deadline:
                        if screendump_ppm is not None and not dumped:
                            dumped = _qmp_screendump(qmp_sock, screendump_ppm)
                        stopped = "TIMEOUT"
                        proc.terminate()
                        break
                    time.sleep(0.05)
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

        elapsed = time.monotonic() - t0
        serial_bytes = serial_path.read_bytes() if serial_path.exists() else b""
        stderr_bytes = qerr_path.read_bytes() if qerr_path.exists() else b""
        return {
            "returncode": proc.returncode,
            "stopped": stopped or "EXIT",
            "elapsed_s": elapsed,
            "serial": serial_bytes.decode("latin1", errors="replace"),
            "stderr": stderr_bytes.decode("latin1", errors="replace"),
            "screendump_ok": dumped,
        }


_STOP_RE = re.compile(
    r"M68K:(?:STOP|DONE)\s+PC=([0-9A-Fa-f]{8})\s+SR=([0-9A-Fa-f]{8})\s+"
    r"D0=([0-9A-Fa-f]{8})\s+D1=([0-9A-Fa-f]{8})\s+D2=([0-9A-Fa-f]{8})\s+"
    r"D3=([0-9A-Fa-f]{8})\s+A7=([0-9A-Fa-f]{8})\s+RET=([0-9A-Fa-f]{8})"
)


def parse_stop_report(serial: str) -> dict[str, int] | None:
    m = _STOP_RE.search(serial)
    if not m:
        return None
    keys = ("pc", "sr", "d0", "d1", "d2", "d3", "a7", "ret")
    return {k: int(m.group(i + 1), 16) for i, k in enumerate(keys)}


def prog_random_68000(seed: int, n: int = 110) -> str:
    """Cases of 1 to 6 random instructions, some between MOVEMs, run three times each; registers, SR and memory go into a
    sum (%d0 at the end)."""
    r = random.Random(seed)
    o = r.choice
    ccs = "hi ls cc cs ne eq vc vs pl mi ge lt gt le".split()
    d = lambda: f"%d{r.randrange(4)}"                                # noqa: E731
    vals = [0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
    lab = [0]

    def ea(z: str, wr: bool = False) -> str:
        k = o([0, 2, 4, 6, 10, 12]) + (r.randrange(2) if z == "b" else 0)
        step = ["(%a2)+", "-(%a3)"] * (z != "b")                     # (no odd addresses)
        return o([d(), d(), "(%a2)", *step, f"{k}(%a2)", f"{0x5000 + k:#x}:w", f"{0x5000 + k:#x}:l",
                  f"{k - 4}(%a2,%d4.w)"] + ([] if wr else [f"#{r.getrandbits({'b': 7, 'w': 15, 'l': 32}[z]):#x}"]))

    def insn() -> list[str]:
        z = o("bwl")
        im = r.getrandbits({"b": 8, "w": 16, "l": 32}[z])
        lab[0] += 1
        skip = f"8{lab[0]}"
        return o([
            lambda: [f"move.{z} {ea(z)},{ea(z, True)}"], lambda: [f"move.{z} {ea(z)},{ea(z, True)}"],
            lambda: [f"{o(['add', 'sub', 'and', 'or', 'cmp'])}.{z} {ea(z)},{d()}"],
            lambda: [f"{o(['add', 'sub', 'and', 'or'])}.{z} {d()},{ea(z, True)}"], lambda: [f"eor.{z} {d()},{ea(z, True)}"],
            lambda: [f"{o(['addi', 'subi', 'andi', 'ori', 'eori', 'cmpi'])}.{z} #{im},{ea(z, True)}"],
            lambda: [f"{o(['addq', 'subq'])}.{z} #{r.randrange(1, 9)},{ea(z, True)}"],
            lambda: [f"{o(['neg', 'not', 'clr', 'tst'])}.{z} {d()}"], lambda: [f"{o(['clr', 'tst'])}.{z} {ea(z, True)}"],
            lambda: [f"{o(['asl', 'asr', 'lsl', 'lsr', 'rol', 'ror', 'roxl', 'roxr'])}.{z} {o(['#1', '#3', '#8', d()])},{d()}"],
            lambda: [f"{o(['addx', 'subx'])}.{z} {d()},{d()}"], lambda: [f"{o(['addx', 'subx'])}.l {d()},{d()}"],
            lambda: [f"{o(['btst', 'bchg', 'bclr', 'bset'])} {o([d(), f'#{r.randrange(32)}'])},{d()}"],
            lambda: [f"s{o(ccs)} {d()}"], lambda: [f"b{o(ccs)}.s {skip}f", f"addq.l #5,{d()}", f"{skip}:"],
            lambda: [f"{o(['mulu', 'muls'])}.w {ea('w')},{d()}"], lambda: [f"swap {d()}"], lambda: [f"ext.{o('wl')} {d()}"],
            lambda: [f"exg {d()},{d()}"], lambda: [f"moveq #{r.randrange(-128, 128)},{d()}"],
            lambda: [f"move.l {d()},-(%sp)", f"add.{z} {d()},{d()}", f"move.l (%sp)+,{d()}"],
            lambda: [f"adda.{o('wl')} {ea('w')},%a4"], lambda: [f"cmpa.{o('wl')} {ea('w')},%a4"], lambda: ["bsr leaf"],
            lambda: ["movem.l %d0-%d3,-(%sp)", f"not.{z} {d()}", "movem.l (%sp)+,%d0-%d2/%a4"],
            lambda: [f"{o(['move', 'add', 'cmp'])}.b (%a2)+,{d()}", "addq.l #1,%a2"],
            lambda: [f"move.b {d()},-(%a3)", "subq.l #1,%a3"], lambda: [f"move.b {d()},-(%sp)", f"add.b (%sp)+,{d()}"],
            lambda: [f"lea {o([2, -6, 120])}(%a2,%d4.w),%a4"], lambda: ["link %a4,#-8", "unlk %a4"]])()

    out = ["    .text", "    .globl _start", "_start:", "    lea 0x8000,%sp", "    clr.l 0x6000"]
    for i in range(n):
        out += [f"    move.w #{r.choice([2, 2, 60])},%d6", f"9{i}:"]
        out += [f"    move.l #{o(vals + [r.getrandbits(32)] * 8):#x},%d{k}" for k in range(4)]
        out += ["    lea 0x5000,%a2", "    lea 0x5010,%a3", f"    moveq #{o([0, 2, 4, 6])},%d4", "    move.l %d1,(%a2)",
                "    move.l %d2,6(%a2)", f"    move.w #{r.getrandbits(5):#x},%ccr"]
        part = [insn() for _ in range(r.randrange(1, 7))]
        if r.random() < 0.4:                                         # registers saved around some of them
            i0, i1 = sorted(r.sample(range(len(part) + 1), 2))
            regs = "/".join(sorted(r.sample(["%d0", "%d1", "%d2", "%d3", "%a2", "%a3", "%a4"], r.randint(1, 4))))
            part[i0:i1] = [[f"movem.l {regs},-(%sp)"], *part[i0:i1], [f"movem.l (%sp)+,{regs}"]]
        for x in (y for p in part for y in p):
            out.append("    " * (":" not in x or " " in x) + x)
        out += ["    move.w %sr,%d5", "    bsr mix", f"    dbra %d6,9{i}b"]
    return "\n".join(out) + """
    move.l 0x6000,%d0
    stop #0x2700
leaf:
    addq.l #1,%d3
    rol.l #3,%d2
    rts
mix:
    add.l 0x6000,%d5
    rol.l #5,%d5
    eor.l %d0,%d5
    rol.l #5,%d5
    add.l %d1,%d5
    rol.l #5,%d5
    eor.l %d2,%d5
    rol.l #5,%d5
    add.l %d3,%d5
    rol.l #5,%d5
    add.l %a4,%d5
    add.l %a2,%d5
    rol.l #5,%d5
    add.l %a3,%d5
    lea 0x5000,%a2
    moveq #7,%d4
1:  rol.l #5,%d5
    add.l (%a2)+,%d5
    dbra %d4,1b
    move.l %d5,0x6000
    rts
"""


class TestM68kStage2CMS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_QEMU.exists():
            raise unittest.SkipTest(f"qemu-system-tm5 not found at {DEFAULT_QEMU}")
        if not EVIDENCE_DIR.exists():
            raise unittest.SkipTest(f"VAIO flash evidence dir not found at {EVIDENCE_DIR}")
        cls.stage2_code, cls.stage2_syms = build_m68k_stage2_binary()
        cls.mbr_snap = ensure_vaio_mbr_snapshot(stage2_code=cls.stage2_code)

    def test_milestone2_six_real_programs_on_vaio_c1msx(self) -> None:
        """Run all 6 verified Motorola 68000 programs natively in Stage-2 TM5800 CMS on vaio-c1msx."""
        org = 0x400
        sp = 0x8000
        stress = _t68k.TestM68kFourWayQEMUVerification()._build_flag_shift_div_stress(org=org)
        programs = [
            ("recursive_fib_12", build_prog_recursive_fib(org=org, stack_top=sp), None, False),
            ("insertion_sort", build_prog_insertion_sort(org=org, stack_top=sp), None, False),
            ("crc16_and_bits", build_prog_crc16_and_bits(org=org, stack_top=sp), None, False),
            ("multiprec_muldiv", build_prog_multiprec_muldiv(org=org, stack_top=sp), None, False),
            ("flag_shift_div_stress", stress, None, False),
            (
                "mac_quickdraw_linea",
                build_prog_mac_quickdraw_and_linea(org=org, stack_top=sp),
                [(32 * 4, struct.pack(">I", 0x800)), (0x800, struct.pack(">HH", 0x4E72, 0x2700))],
                True,
            ),
        ]
        for name, code, patches, disp_exc in programs:
            with self.subTest(program=name):
                ram_img = bytearray(0x10000)
                ram_img[org : org + len(code)] = code
                if patches:
                    for paddr, pbytes in patches:
                        ram_img[paddr : paddr + len(pbytes)] = pbytes

                # Reference execution
                ref_state = State(ram=bytearray(ram_img), pc=org, sr=0x2700, dispatch_exceptions=disp_exc)
                ref_state.a[7] = sp
                run_m68k_ref(ref_state, Reference(), budget=100_000)

                # Native Stage-2 TM5800 CMS execution on qemu-system-tm5 -M vaio-c1msx
                cfg = build_mac_config(
                    mode=0,
                    max_insns=100_000,
                    init_pc=org,
                    init_sp=sp,
                )
                disk = build_m68k_boot_disk(
                    stage2_code=self.stage2_code,
                    config_bytes=cfg,
                    guest_ram_init=bytes(ram_img),
                )
                res = run_m68k_on_tm5(
                    disk_bytes=disk,
                    load_mbr=self.mbr_snap,
                    timeout_s=30.0,
                )
                rep = parse_stop_report(str(res["serial"]))
                self.assertIsNotNone(
                    rep,
                    f"{name}: missing M68K:STOP report!\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}",
                )
                assert rep is not None
                self.assertEqual(rep["pc"], ref_state.pc, f"{name}: PC mismatch")
                self.assertEqual(rep["sr"], ref_state.sr, f"{name}: SR mismatch")
                self.assertEqual(rep["d0"], ref_state.d[0], f"{name}: D0 mismatch")
                self.assertEqual(rep["d1"], ref_state.d[1], f"{name}: D1 mismatch")
                self.assertEqual(rep["d2"], ref_state.d[2], f"{name}: D2 mismatch")
                self.assertEqual(rep["d3"], ref_state.d[3], f"{name}: D3 mismatch")
                self.assertEqual(rep["a7"], ref_state.a[7], f"{name}: A7 mismatch")
                print(
                    f"  [M2 {name:22s}] OK in {res['elapsed_s']:.2f}s "
                    f"(PC=0x{rep['pc']:04X} SR=0x{rep['sr']:04X} D0=0x{rep['d0']:08X} RET={rep['ret']})"
                )

    def test_milestone3_mac_plus_rom_flashing_qmark_on_vaio_c1msx(self) -> None:
        """Boot real unmodified 128 KiB Macintosh Plus ROM (`vMac.ROM`) natively on vaio-c1msx
        to the flashing `?` floppy screen and capture a live VGA Mode 11h QMP screenshot."""
        if not DEFAULT_VMAC_ROM.exists():
            self.skipTest(f"vMac.ROM not found at {DEFAULT_VMAC_ROM}")
        rom_bytes = DEFAULT_VMAC_ROM.read_bytes()
        cfg = build_mac_config(
            mode=1,
            flags=CFG_FLAG_WARMSTART,
            max_insns=0,
            vbl_every=25_000,
            disk_mode=0,
            fb_width=512,
            fb_height=342,
            fb_mac_addr=0x3FA700,
            vga_mode=2,  # Bochs VBE 512x342x32 linear framebuffer
        )
        disk = build_m68k_boot_disk(
            stage2_code=self.stage2_code,
            config_bytes=cfg,
            guest_ram_zero=4 << 20,
            rom_bytes=rom_bytes,
            vga_mode=2,
            vbe_width=512,
            vbe_height=342,
        )
        out_dir = Path(os.environ.get("M68K_SCREENSHOT_DIR", tempfile.gettempdir()))
        ppm_path = out_dir / "mac_m3_qmark_vaio.ppm"
        png_path = out_dir / "mac_m3_qmark_vaio.png"
        res = run_m68k_on_tm5(
            disk_bytes=disk,
            load_mbr=self.mbr_snap,
            stop_marker=b"MAC:V=000000C4",
            screendump_ppm=ppm_path,
            timeout_s=90.0,
            stream_serial=True,
        )
        self.assertEqual(
            res["stopped"],
            "MARKER",
            f"Did not reach MAC:V=000000C4!\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}",
        )
        self.assertTrue(res["screendump_ok"], "QMP screendump failed")
        w, h = ppm_to_png(ppm_path, png_path)
        print(f"  [M3 vMac.ROM ? screen] OK in {res['elapsed_s']:.2f}s -> {png_path} ({w}x{h})")

    def test_milestone4_system6_boot_via_ide_on_vaio_c1msx(self) -> None:
        """Boot real Macintosh Plus System 6 (`vMac.ROM` + 40 MiB `disk1.dsk` on IDE Primary Slave)
        100% natively in Stage-2 TM5800 CMS on `qemu-system-tm5 -M vaio-c1msx` to LightspeedC!"""
        if not DEFAULT_VMAC_ROM.exists() or not DEFAULT_SYS6_DISK.exists():
            self.skipTest("vMac.ROM or disk1.dsk not found")
        rom_patched = patch_rom_sony_driver(DEFAULT_VMAC_ROM.read_bytes())
        disk_blocks = DEFAULT_SYS6_DISK.stat().st_size // 512
        cfg = build_mac_config(
            mode=1,
            flags=CFG_FLAG_WARMSTART,
            max_insns=0,
            vbl_every=25_000,
            disk_mode=2,          # Native TM5800 IDE PIO LBA28 on Primary Slave (0xF0)!
            disk_base=0,          # LBA 0
            disk_blocks=disk_blocks,
            fb_width=512,
            fb_height=342,
            fb_mac_addr=0x3FA700,
            vga_mode=2,           # Bochs VBE 512x342x32 banked framebuffer
        )
        disk = build_m68k_boot_disk(
            stage2_code=self.stage2_code,
            config_bytes=cfg,
            guest_ram_zero=4 << 20,
            rom_bytes=rom_patched,
            vga_mode=2,
            vbe_width=512,
            vbe_height=342,
        )
        out_dir = Path(os.environ.get("M68K_SCREENSHOT_DIR", tempfile.gettempdir()))
        ppm_path = out_dir / "mac_m4_sys6_vaio_512x342.ppm"
        png_path = out_dir / "mac_m4_sys6_vaio_512x342.png"
        # Wait until LightspeedC (CurApName = "\x0cLig..." -> 0x0C4C6967) has painted its UI (2nd heartbeat)
        res = run_m68k_on_tm5(
            disk_bytes=disk,
            slave_disk_path=DEFAULT_SYS6_DISK,
            load_mbr=self.mbr_snap,
            stop_marker=b"AP=0C4C6967",
            stop_marker_count=3,
            screendump_ppm=ppm_path,
            timeout_s=180.0,
            stream_serial=True,
        )
        self.assertEqual(
            res["stopped"],
            "MARKER",
            f"System 6 did not reach LightspeedC desktop!\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}",
        )
        self.assertTrue(res["screendump_ok"], "QMP screendump failed")
        w, h = ppm_to_png(ppm_path, png_path)
        print(f"  [M4 System 6 IDE boot] OK in {res['elapsed_s']:.2f}s -> {png_path} ({w}x{h})")

    def test_milestone5a_vliw_jit_six_programs_and_sys6_boot(self) -> None:
        """Verify Stage-2 native TM5800 VLIW JIT bit-for-bit on all 6 real 68000 programs
        AND benchmark full System 6 IDE boot with JIT enabled vs interpreter."""
        jit_code, _syms = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        org = 0x400
        sp = 0x8000
        stress = _t68k.TestM68kFourWayQEMUVerification()._build_flag_shift_div_stress(org=org)
        programs = [
            ("recursive_fib_12", build_prog_recursive_fib(org=org, stack_top=sp), None, False),
            ("insertion_sort", build_prog_insertion_sort(org=org, stack_top=sp), None, False),
            ("crc16_and_bits", build_prog_crc16_and_bits(org=org, stack_top=sp), None, False),
            ("multiprec_muldiv", build_prog_multiprec_muldiv(org=org, stack_top=sp), None, False),
            ("flag_shift_div_stress", stress, None, False),
            (
                "mac_quickdraw_linea",
                build_prog_mac_quickdraw_and_linea(org=org, stack_top=sp),
                [(32 * 4, struct.pack(">I", 0x800)), (0x800, struct.pack(">HH", 0x4E72, 0x2700))],
                True,
            ),
        ]
        for name, code, patches, disp_exc in programs:
            with self.subTest(jit_program=name):
                ram_img = bytearray(0x10000)
                ram_img[org : org + len(code)] = code
                if patches:
                    for paddr, pbytes in patches:
                        ram_img[paddr : paddr + len(pbytes)] = pbytes
                ref_state = State(ram=bytearray(ram_img), pc=org, sr=0x2700, dispatch_exceptions=disp_exc)
                ref_state.a[7] = sp
                run_m68k_ref(ref_state, Reference(), budget=100_000)

                cfg = build_mac_config(
                    mode=0,
                    flags=CFG_FLAG_ENABLE_JIT,
                    max_insns=100_000,
                    init_pc=org,
                    init_sp=sp,
                )
                disk = build_m68k_boot_disk(
                    stage2_code=jit_code,
                    config_bytes=cfg,
                    guest_ram_init=bytes(ram_img),
                )
                res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=self.mbr_snap, timeout_s=30.0)
                rep = parse_stop_report(str(res["serial"]))
                self.assertIsNotNone(
                    rep,
                    f"JIT {name}: missing M68K:STOP!\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}",
                )
                assert rep is not None
                self.assertEqual(rep["pc"], ref_state.pc, f"JIT {name}: PC mismatch")
                self.assertEqual(rep["sr"], ref_state.sr, f"JIT {name}: SR mismatch")
                self.assertEqual(rep["d0"], ref_state.d[0], f"JIT {name}: D0 mismatch")
                self.assertEqual(rep["d1"], ref_state.d[1], f"JIT {name}: D1 mismatch")
                self.assertEqual(rep["d2"], ref_state.d[2], f"JIT {name}: D2 mismatch")
                self.assertEqual(rep["d3"], ref_state.d[3], f"JIT {name}: D3 mismatch")
                self.assertEqual(rep["a7"], ref_state.a[7], f"JIT {name}: A7 mismatch")
                print(f"  [M5A JIT {name:22s}] OK in {res['elapsed_s']:.2f}s (D0=0x{rep['d0']:08X} RET={rep['ret']})")

        if not DEFAULT_VMAC_ROM.exists() or not DEFAULT_SYS6_DISK.exists():
            return
        rom_patched = patch_rom_sony_driver(DEFAULT_VMAC_ROM.read_bytes())
        disk_blocks = DEFAULT_SYS6_DISK.stat().st_size // 512
        cfg = build_mac_config(
            mode=1,
            flags=CFG_FLAG_WARMSTART | CFG_FLAG_ENABLE_JIT,
            max_insns=0,
            vbl_every=25_000,
            disk_mode=2,
            disk_base=0,
            disk_blocks=disk_blocks,
            fb_width=512,
            fb_height=342,
            fb_mac_addr=0x3FA700,
            vga_mode=2,
        )
        disk = build_m68k_boot_disk(
            stage2_code=jit_code,
            config_bytes=cfg,
            guest_ram_zero=4 << 20,
            rom_bytes=rom_patched,
            vga_mode=2,
            vbe_width=512,
            vbe_height=342,
        )
        out_dir = Path(os.environ.get("M68K_SCREENSHOT_DIR", tempfile.gettempdir()))
        ppm_path = out_dir / "mac_m5a_sys6_jit_512x342.ppm"
        png_path = out_dir / "mac_m5a_sys6_jit_512x342.png"
        res = run_m68k_on_tm5(
            disk_bytes=disk,
            slave_disk_path=DEFAULT_SYS6_DISK,
            load_mbr=self.mbr_snap,
            stop_marker=b"AP=0C4C6967",
            stop_marker_count=3,
            screendump_ppm=ppm_path,
            timeout_s=120.0,
            stream_serial=True,
        )
        self.assertEqual(
            res["stopped"],
            "MARKER",
            f"JIT System 6 did not reach LightspeedC!\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}",
        )
        self.assertTrue(res["screendump_ok"], "QMP screendump failed")
        w, h = ppm_to_png(ppm_path, png_path)
        print(f"  [M5A JIT System 6 IDE] OK in {res['elapsed_s']:.2f}s -> {png_path} ({w}x{h})")

    def test_jit_sign_extensions(self) -> None:
        """68000 JIT: EXT, MOVEA.W, ADDA.W and word indexes against the reference, and as one operation each in the
        translated code."""
        from m68k_stage2_bus import JIT_CODE_BASE
        from test_m68k040_stage2 import M68K_AS, assemble

        if not M68K_AS:
            self.skipTest("m68k-elf-as not found")
        jit_code, _syms = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        for val in (0x12345680, 0xFFFF7F7F, 0x0000FFFF, 0x80008001):
            with self.subTest(hex(val)):
                code = assemble(f"""    .text
    .globl _start
_start:
    moveq #40,%d7
    lea 0x4000,%a1
1:  move.l #{val:#x},%d0
    move.l %d0,%d1
    move.l %d0,%d2
    ext.w %d1
    ext.l %d2
    move.w %d0,%a2
    add.w %d0,%a2
    and.w #0x807e,%d0
    lea 6(%a1,%d0.w),%a3
    move.l %a3,%d3
    move.l %a2,%d0
    dbra %d7,1b
    stop #0x2700
""")
                ram = bytearray(0x10000)
                ram[0x400:0x400 + len(code)] = code
                ref = State(ram=bytearray(ram), pc=0x400, sr=0x2700)
                ref.a[7] = 0x8000
                run_m68k_ref(ref, Reference(), budget=100_000)
                cfg = build_mac_config(mode=0, flags=CFG_FLAG_ENABLE_JIT, max_insns=100_000, init_pc=0x400, init_sp=0x8000)
                disk = build_m68k_boot_disk(stage2_code=jit_code, config_bytes=cfg, guest_ram_init=bytes(ram))
                with tempfile.TemporaryDirectory() as td:
                    dump = Path(td) / "code.bin" if "code-dump" in qemu_machine_options(DEFAULT_QEMU) else None
                    res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=self.mbr_snap, timeout_s=30.0, code_dump=dump)
                    mem = dump.read_bytes() if dump else b""
                rep = parse_stop_report(str(res["serial"]))
                assert rep is not None, res["serial"]
                self.assertEqual([rep[k] for k in ("pc", "sr", "d0", "d1", "d2", "d3")], [ref.pc, ref.sr, *ref.d[:4]])
                if mem:
                    atoms, pc = [], JIT_CODE_BASE - STAGE2_CODE_BASE
                    while (w := words(mem, pc))[1]:
                        atoms += [a for a in decode(*w)[0] if a.op != NOP]
                        pc += 4 * len(w)
                    self.assertGreaterEqual(sum(a.op == 0x0C8 and a.unit == "alu1" for a in atoms), 4)
                    self.assertGreaterEqual(sum(a.op == 0x0C8 and a.unit == "alu0" for a in atoms), 1)

    def check_random(self, seed: int) -> None:
        """A random program (prog_random_68000): translated code and interpreter agree, and the translated code keeps the
        silicon's rules (m68k040_jit_audit).  No instruction limit, so blocks are chained and loop in themselves."""
        from m68k_stage2_bus import JIT_CODE_BASE, JIT_CODE_END
        from test_m68k040_stage2 import M68K_AS, assemble

        if not M68K_AS:
            self.skipTest("m68k-elf-as not found")
        code = assemble(prog_random_68000(seed))
        self.assertLess(len(code), 0x4800)     # (its data is at 0x5000)
        ram = bytearray(0x10000)
        ram[0x400:0x400 + len(code)] = code
        jit_code, _syms = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        reps, mem = [], b""
        for flags in (0, CFG_FLAG_ENABLE_JIT):
            cfg = build_mac_config(mode=0, flags=flags, max_insns=0, init_pc=0x400, init_sp=0x8000)
            disk = build_m68k_boot_disk(stage2_code=jit_code, config_bytes=cfg, guest_ram_init=bytes(ram))
            with tempfile.TemporaryDirectory() as td:
                dump = Path(td) / "code.bin" if flags and "code-dump" in qemu_machine_options(DEFAULT_QEMU) else None
                res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=self.mbr_snap, timeout_s=60.0, code_dump=dump)
                mem = dump.read_bytes() if dump else b""
            reps.append(parse_stop_report(str(res["serial"])))
            self.assertIsNotNone(reps[-1], res["serial"])
        ref, got = reps
        assert ref is not None and got is not None
        keys = ("pc", "sr", "d0", "d1", "d2", "d3", "a7")
        self.assertEqual([got[k] for k in keys], [ref[k] for k in keys], f"seed {seed}")
        if mem:
            only = [(JIT_CODE_BASE, JIT_CODE_END)]
            n, late = audit_latencies(mem, STAGE2_CODE_BASE, only=only)
            loads, stale = audit_code(mem, STAGE2_CODE_BASE, only=only)
            self.assertEqual((late + stale + audit_widths(mem, STAGE2_CODE_BASE, only=only))[:10], [])
            print(f"  [68000 jit random {seed}] {n:,} molecules, {loads} sub-word loads audited")

    def test_s4_deadline_ends_an_endless_loop(self) -> None:
        """The VAIO images (`s4_deadline_s`) leave a program that only reads the timer; in QEMU the power cycle finds no
        ALi power management and falls back to the keyboard controller's reset."""
        ram = bytearray(0x1000)
        ram[0x400:0x408] = bytes.fromhex("203900F8000C60F8")  # l: move.l $F8000C,d0; bra l
        code, _ = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit, s4_deadline_s=2)
        cfg = build_mac_config(mode=0, flags=CFG_FLAG_HW_TSC | CFG_FLAG_ENABLE_JIT | CFG_FLAG_NO_QEMU_EXIT, max_insns=0,
                               vbl_every=25_000, vga_mode=0, init_pc=0x400, init_sp=0x10000)
        res = run_m68k_on_tm5(
            disk_bytes=build_m68k_boot_disk(stage2_code=code, config_bytes=cfg, guest_ram_init=bytes(ram)),
            load_mbr=ensure_vaio_mbr_snapshot(stage2_code=code), timeout_s=30.0, qemu_args=("-no-reboot",))
        self.assertEqual(res["stopped"], "EXIT", res["serial"])
        self.assertIn("M68K:GO", res["serial"])
        self.assertNotIn("M68K:STOP", res["serial"])

    def test_jit_random_1(self) -> None:
        self.check_random(1)

    def test_jit_random_2(self) -> None:
        self.check_random(2)

    def test_jit_random_3(self) -> None:
        self.check_random(3)

    def test_milestone5b_vaio_native_1280x600_system6_on_vaio_c1msx(self) -> None:
        """Boot real Macintosh Plus System 6 + LightspeedC at native Sony VAIO PCG-C1MSX
        resolution (`1280x600` 1-bit) natively on `qemu-system-tm5 -M vaio-c1msx` with VLIW JIT!"""
        if not DEFAULT_VMAC_ROM.exists() or not DEFAULT_SYS6_DISK.exists():
            self.skipTest("vMac.ROM or disk1.dsk not found")
        jit_code, _syms = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        rom_sony = patch_rom_sony_driver(DEFAULT_VMAC_ROM.read_bytes())
        rom_vaio, fb_mac_addr = patch_rom_screen_size(rom_sony, width=1280, height=600)
        disk_blocks = DEFAULT_SYS6_DISK.stat().st_size // 512
        cfg = build_mac_config(
            mode=1,
            flags=CFG_FLAG_WARMSTART | CFG_FLAG_ENABLE_JIT,
            max_insns=0,
            vbl_every=25_000,
            disk_mode=2,          # Native TM5800 IDE PIO LBA28 on Primary Slave
            disk_base=0,
            disk_blocks=disk_blocks,
            fb_width=1280,
            fb_height=600,
            fb_mac_addr=fb_mac_addr,
            vga_mode=2,           # Bochs VBE 1280x600x32 banked framebuffer!
        )
        disk = build_m68k_boot_disk(
            stage2_code=jit_code,
            config_bytes=cfg,
            guest_ram_zero=4 << 20,
            rom_bytes=rom_vaio,
            vga_mode=2,
            vbe_width=1280,
            vbe_height=600,
        )
        out_dir = Path(os.environ.get("M68K_SCREENSHOT_DIR", tempfile.gettempdir()))
        ppm_path = out_dir / "mac_m5b_sys6_vaio_1280x600.ppm"
        png_path = out_dir / "mac_m5b_sys6_vaio_1280x600.png"
        res = run_m68k_on_tm5(
            disk_bytes=disk,
            slave_disk_path=DEFAULT_SYS6_DISK,
            load_mbr=self.mbr_snap,
            stop_marker=b"AP=0C4C6967",
            stop_marker_count=5,
            screendump_ppm=ppm_path,
            timeout_s=150.0,
            stream_serial=True,
        )
        self.assertEqual(
            res["stopped"],
            "MARKER",
            f"1280x600 System 6 did not reach LightspeedC!\nserial:\n{res['serial']}\nstderr:\n{res['stderr']}",
        )
        self.assertTrue(res["screendump_ok"], "QMP screendump failed")
        w, h = ppm_to_png(ppm_path, png_path)
        self.assertEqual((w, h), (1280, 600))
        print(f"  [M5B VAIO 1280x600 Sys6] OK in {res['elapsed_s']:.2f}s -> {png_path} ({w}x{h})")

    def test_realtime_60hz_pit_vbl_pacing_on_vaio_c1msx(self) -> None:
        """Verify 8254 PIT ch0 real-time 60 Hz VBL pacing (CFG_FLAG_REALTIME_VBL) ticks cleanly."""
        if not DEFAULT_VMAC_ROM.exists():
            self.skipTest(f"vMac.ROM not found at {DEFAULT_VMAC_ROM}")
        rom_sony = patch_rom_sony_driver(DEFAULT_VMAC_ROM.read_bytes())
        cfg = build_mac_config(
            mode=1,
            flags=CFG_FLAG_WARMSTART | CFG_FLAG_REALTIME_VBL,
            max_insns=0,
            vbl_every=25_000,
            disk_mode=0,
            fb_width=512,
            fb_height=342,
            fb_mac_addr=0x003FA700,
            vga_mode=0,
        )
        disk = build_m68k_boot_disk(
            stage2_code=self.stage2_code,
            config_bytes=cfg,
            rom_bytes=rom_sony,
            guest_ram_zero=4 * 1024 * 1024,
        )
        res = run_m68k_on_tm5(
            disk_bytes=disk,
            load_mbr=self.mbr_snap,
            stop_marker=b"MAC:V=",
            stop_marker_count=20,  # 20 heartbeats x 2 VBLs = ~40 VBLs (~0.67s @ 60 Hz!)
            timeout_s=30.0,
        )
        serial = str(res["serial"])
        self.assertEqual(res["stopped"], "MARKER", f"PIT 60 Hz VBL did not tick:\n{serial[-800:]}")
        self.assertGreaterEqual(float(res["elapsed_s"]), 0.55, "VBLs ran too fast for 60 Hz PIT pacing!")
        print(f"  [PIT 60Hz VBL] OK: 40 VBLs in {res['elapsed_s']:.2f}s (expected >= 0.67s)")

    def test_ps2_keyboard_arrows_and_mouse_on_system6_vaio_c1msx(self) -> None:
        """Verify PS/2 keyboard (0xE0 Down Arrow + Return) and PS/2 AUX mouse move live
        Macintosh System 6 + Lightspeed C cursor and file dialog on qemu-system-tm5."""
        if not DEFAULT_VMAC_ROM.exists() or not DEFAULT_SYS6_DISK.exists():
            self.skipTest("vMac.ROM or disk1.dsk not found")
        jit_code, _syms = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        rom_sony = patch_rom_sony_driver(DEFAULT_VMAC_ROM.read_bytes())
        rom_vaio, fb_mac_addr = patch_rom_screen_size(rom_sony, width=1280, height=600)
        disk_blocks = DEFAULT_SYS6_DISK.stat().st_size // 512
        cfg = build_mac_config(
            mode=1,
            flags=CFG_FLAG_WARMSTART | CFG_FLAG_ENABLE_JIT,
            max_insns=0,
            vbl_every=25_000,
            disk_mode=2,
            disk_base=0,
            disk_blocks=disk_blocks,
            fb_width=1280,
            fb_height=600,
            fb_mac_addr=fb_mac_addr,
            vga_mode=2,
            fb_stride=1280 * 4,
        )
        disk = build_m68k_boot_disk(
            stage2_code=jit_code,
            config_bytes=cfg,
            rom_bytes=rom_vaio,
            guest_ram_zero=4 * 1024 * 1024,
            vga_mode=2,
            vbe_width=1280,
            vbe_height=600,
        )
        before_ppm = Path("/tmp/m68k_stage2_hid_before.ppm")
        after_ppm = Path("/tmp/m68k_stage2_hid_after.ppm")

        def send_hid_events(sock_path: Path) -> None:
            _qmp_screendump(sock_path, before_ppm)
            s, f = _qmp_connect(sock_path)
            try:
                # 1) Move PS/2 AUX mouse right & down (+160, +80)
                for _ in range(4):
                    _qmp_cmd(f, {"execute": "human-monitor-command", "arguments": {"command-line": "mouse_move 40 20"}})
                    time.sleep(0.1)
                # 2) Press Down Arrow twice (0xE0 0x50 -> Mac 0x79 0x11: Font/DA -> Games -> LSC) then Return!
                for key in ("down", "down", "ret"):
                    _qmp_cmd(f, {"execute": "human-monitor-command", "arguments": {"command-line": f"sendkey {key} 80"}})
                    time.sleep(1.0)
            finally:
                f.close()  # type: ignore[attr-defined]
                s.close()

        res = run_m68k_on_tm5(
            disk_bytes=disk,
            slave_disk_path=DEFAULT_SYS6_DISK,
            load_mbr=self.mbr_snap,
            qmp_on_marker=b"AP=0C4C6967",
            qmp_on_marker_count=4,
            qmp_callback=send_hid_events,
            stop_marker=b"AP=0C4C6967",
            stop_marker_count=16,
            screendump_ppm=after_ppm,
            timeout_s=150.0,
        )
        self.assertEqual(res["stopped"], "MARKER", f"System 6 HID test timed out:\n{str(res['serial'])[-800:]}")
        self.assertTrue(before_ppm.exists() and after_ppm.exists())
        before_bytes = before_ppm.read_bytes()
        after_bytes = after_ppm.read_bytes()
        self.assertNotEqual(before_bytes, after_bytes, "Screen did not change after PS/2 mouse + Down/Return keys!")
        ppm_to_png(before_ppm, Path("/tmp/m68k_stage2_hid_before.png"))
        w, h = ppm_to_png(after_ppm, Path("/tmp/m68k_stage2_hid_after.png"))
        print(f"  [PS/2 HID Kbd+Mouse] OK in {res['elapsed_s']:.2f}s -> /tmp/m68k_stage2_hid_after.png ({w}x{h})")

    def test_vaio_bench_m68k_mmio_and_sha256_on_vaio_c1msx(self) -> None:
        """Verify tools/vaio_bench_m68k.c compiles with m68k-elf-gcc -m68000 -O2 and exercises
        flat-mode benchmark MMIO (0x00F80000 putc, 0x00F8000C timer, 0x00F80010 Hz, 0x00F80014 JB)."""
        import shutil
        import subprocess
        import tempfile

        if not shutil.which("m68k-elf-gcc"):
            self.skipTest("m68k-elf-gcc not installed")
        repo_root = Path(__file__).resolve().parent.parent
        c_src = repo_root / "tools" / "vaio_bench_m68k.c"
        ld_src = repo_root / "tools" / "vaio_bench_m68k.ld"
        self.assertTrue(c_src.exists() and ld_src.exists())
        # Shrink SHA-256 buffer to 64 B so the test completes in ~2s under nested QEMU emulation.
        src = c_src.read_text().replace("quick ? (128 * 1024)", "quick ? 64").replace("quick ? 0.05", "quick ? 0.001")
        with tempfile.TemporaryDirectory(prefix="m68k_bench_ut_") as td:
            c_tmp = Path(td) / "bench_ut.c"
            elf_tmp = Path(td) / "bench_ut.elf"
            raw_tmp = Path(td) / "bench_ut.bin"
            c_tmp.write_text(src)
            subprocess.run(
                [
                    "m68k-elf-gcc", "-m68000", "-O2", "-ffreestanding", "-nostdlib",
                    "-DBENCH_QUICK=1", "-T", str(ld_src), str(c_tmp), "-lgcc", "-o", str(elf_tmp),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["m68k-elf-objcopy", "-O", "binary", str(elf_tmp), str(raw_tmp)],
                check=True,
                capture_output=True,
                text=True,
            )
            code = raw_tmp.read_bytes()
        ram = bytearray(0x400 + len(code))
        struct.pack_into(">II", ram, 0, 0x00080000, 0x00000400)
        ram[0x400 : 0x400 + len(code)] = code
        jit_code, _syms = build_m68k_stage2_binary(emit_jit_fn=emit_m68k_jit)
        cfg = build_mac_config(
            mode=0,
            flags=CFG_FLAG_ENABLE_JIT | CFG_FLAG_REALTIME_VBL,
            max_insns=500_000,
            vbl_every=25_000,
            vga_mode=0,
            init_pc=0x00000400,
            init_sp=0x00080000,
        )
        disk = build_m68k_boot_disk(stage2_code=jit_code, config_bytes=cfg, guest_ram_init=bytes(ram))
        res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=self.mbr_snap, timeout_s=30.0)
        serial = str(res["serial"])
        self.assertIn("Hz=1193182", serial, serial)
        self.assertIn("SHA-256 (int/rot)", serial, serial)
        self.assertIn("0xf5ce7604", serial, serial)
        print("  [vaio_bench_m68k MMIO+JIT] OK: SHA-256 64B checksum 0xf5ce7604 verified!")

    def test_ntfs_p5_extent_resolver_and_stage2_d_drive_isolation(self) -> None:
        """End-to-end proof of `vaio_ntfs_extents.h` + Stage-2 `disk_mode=4` extent-confined D: drive I/O:
        1) Host C test verifies Partition 5 NTFS 3.1 2-extent resolution AND all safety refusals
           (dirty $Volume, active hiberfil.sys, uninitialized ValidDataLength, compressed, $Bitmap).
        2) QEMU `vaio-c1msx` test performs live 68000 `.Sony` reads & writes across BOTH fragments
           plus an OOB write attempt and byte-diffs the ENTIRE disk image to prove ZERO bytes
           changed in MBR, C: (Partition 1), EBR, or NTFS metadata!"""
        import shutil
        import subprocess
        import tempfile

        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if not cc:
            self.skipTest("host C compiler not available")

        def make_usa(rec: bytearray, magic: bytes, usn: int = 1) -> None:
            rec[0:4] = magic
            nsec = len(rec) // 512
            usa_off = 48
            struct.pack_into("<HH", rec, 4, usa_off, nsec + 1)
            struct.pack_into("<H", rec, usa_off, usn)
            for s in range(nsec):
                orig = struct.unpack_from("<H", rec, s * 512 + 510)[0]
                struct.pack_into("<H", rec, usa_off + 2 * (s + 1), orig)
                struct.pack_into("<H", rec, s * 512 + 510, usn)

        def encode_runs(runs: list[tuple[int, int]]) -> bytes:
            out = bytearray()
            prev = 0
            for lcn, clen in runs:
                delta = lcn - prev
                prev = lcn
                lb = clen.to_bytes((clen.bit_length() + 7) // 8 or 1, "little", signed=False)
                # signed little-endian for delta
                ob_len = 1
                while not (-(1 << (ob_len * 8 - 1)) <= delta < (1 << (ob_len * 8 - 1))):
                    ob_len += 1
                ob = delta.to_bytes(ob_len, "little", signed=True)
                out.append((len(ob) << 4) | len(lb))
                out.extend(lb)
                out.extend(ob)
            out.append(0)
            return bytes(out)

        def nonres_attr(atype: int, runs: list[tuple[int, int]], data_sz: int, init_sz: int | None = None, flags: int = 0) -> bytes:
            if init_sz is None:
                init_sz = data_sz
            rp = encode_runs(runs)
            roff = 64
            alen = (roff + len(rp) + 7) & ~7
            b = bytearray(alen)
            struct.pack_into("<IIBBHHH", b, 0, atype, alen, 1, 0, 0, flags, 0)
            tot_cl = sum(c for _, c in runs)
            struct.pack_into("<QQHHIQQQ", b, 16, 0, tot_cl - 1, roff, 0, 0, tot_cl * 4096, data_sz, init_sz)
            b[roff : roff + len(rp)] = rp
            return bytes(b)

        def res_attr(atype: int, payload: bytes) -> bytes:
            voff = 24
            alen = (voff + len(payload) + 7) & ~7
            b = bytearray(alen)
            struct.pack_into("<IIBBHHH", b, 0, atype, alen, 0, 0, 0, 0, 0)
            struct.pack_into("<IHBB", b, 16, len(payload), voff, 0, 0)
            b[voff : voff + len(payload)] = payload
            return bytes(b)

        def idx_entry(mft_ref: int, name: str) -> bytes:
            u16 = name.encode("utf-16-le")
            fn = bytearray(66 + len(u16))
            fn[64] = len(name)
            fn[65] = 3
            fn[66:] = u16
            elen = (16 + len(fn) + 7) & ~7
            e = bytearray(elen)
            struct.pack_into("<QHHI", e, 0, mft_ref, elen, len(fn), 0)
            e[16 : 16 + len(fn)] = fn
            return bytes(e)

        def idx_root_payload(entries: list[tuple[int, str]]) -> bytes:
            eb = bytearray()
            for ref, nm in entries:
                eb.extend(idx_entry(ref, nm))
            end_e = bytearray(16)
            struct.pack_into("<QHHI", end_e, 0, 0, 16, 0, 2)  # INDEX_ENTRY_END
            eb.extend(end_e)
            hdr = struct.pack("<IIII", 0x30, 1, 4096, 1)
            nhdr = struct.pack("<IIII", 16, 16 + len(eb), 16 + len(eb), 0)
            return hdr + nhdr + bytes(eb)

        def build_mft_rec(attrs: list[bytes], rec_flags: int = 1) -> bytearray:
            rec = bytearray(1024)
            off = 56
            struct.pack_into("<HHI", rec, 20, off, rec_flags, 0)
            for at in attrs:
                rec[off : off + len(at)] = at
                off += len(at)
            struct.pack_into("<I", rec, off, 0xFFFFFFFF)
            struct.pack_into("<II", rec, 24, off + 4, 1024)
            make_usa(rec, b"FILE")
            return rec

        def build_ntfs_disk(
            *,
            vol_flags: int = 0,
            add_hiber: bool = False,
            file_init_sz: int | None = None,
            file_attr_flags: int = 0,
            bm_clear_lcn: int | None = None,
        ) -> tuple[bytearray, int, list[tuple[int, int]]]:
            # 4 MiB total disk (8192 sectors):
            #   LBA 0: MBR
            #   LBA 63..126: Partition 1 (C:, sentinel 0xC1!)
            #   LBA 200: Extended EBR -> Partition 5 (D:, start LBA 264, 5120 sectors = 640 clusters of 4 KiB)
            spc = 8  # 4 KiB clusters
            p5_start = 264
            p5_secs = 5120
            disk = bytearray(8192 * 512)
            # Fill C: with sentinel 0xC1
            for s in range(63, 127):
                disk[s * 512 : (s + 1) * 512] = bytes([0xC1]) * 512
            # MBR
            struct.pack_into("<B3sB3sII", disk, 446, 0x80, b"\0\0\0", 0x07, b"\0\0\0", 63, 64)
            struct.pack_into("<B3sB3sII", disk, 462, 0x00, b"\0\0\0", 0x0F, b"\0\0\0", 200, 6000)
            disk[510:512] = b"\x55\xAA"
            # EBR at LBA 200 -> Partition 5 at 200 + 64 = 264
            struct.pack_into("<B3sB3sII", disk, 200 * 512 + 446, 0x00, b"\0\0\0", 0x07, b"\0\0\0", 64, p5_secs)
            disk[200 * 512 + 510 : 200 * 512 + 512] = b"\x55\xAA"

            # NTFS 3.1 Boot Sector at p5_start
            boot = bytearray(512)
            boot[3:11] = b"NTFS    "
            struct.pack_into("<HB", boot, 11, 512, spc)
            struct.pack_into("<QQQb", boot, 40, p5_secs, 4, 8, -10)  # $MFT @ LCN 4, $MFTMirr @ LCN 8, 1024B recs
            boot[510:512] = b"\x55\xAA"
            disk[p5_start * 512 : (p5_start + 1) * 512] = boot

            def write_cluster(lcn: int, data: bytes) -> None:
                off = (p5_start + lcn * spc) * 512
                disk[off : off + len(data)] = data

            # Layout inside P5:
            #   LCN 0: $Boot
            #   LCN 4..7: $MFT (16 records of 1024B = 16 KiB = 4 clusters)
            #   LCN 8..9: $MFTMirr (first 4 records = 4 KiB)
            #   LCN 10..11: $LogFile
            #   LCN 12: $Bitmap (640 clusters -> 80 bytes)
            #   LCN 20..21: mac.dsk Extent 0 (2 clusters = 16 sectors = 8 KiB)
            #   LCN 40..41: mac.dsk Extent 1 (2 clusters = 16 sectors = 8 KiB)
            #   LCN 60: hiberfil.sys (if enabled)
            file_runs = [(20, 2), (40, 2)]
            file_sz = 4 * 4096  # 16 KiB = 32 sectors
            # Populate distinct recognizable patterns in Extent 0 & Extent 1
            for ci, (lcn, cnt) in enumerate(file_runs):
                for s in range(cnt * spc):
                    fsec = ci * 16 + s
                    pat = struct.pack(">II", 0x4D414330 + fsec, 0xA55A0000 + fsec) * 64
                    lba = p5_start + lcn * spc + s
                    disk[lba * 512 : (lba + 1) * 512] = pat

            # Build $Bitmap (mark all used LCNs allocated)
            bm = bytearray(4096)
            used_lcns = [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 40, 41, 60]
            for u in used_lcns:
                bm[u >> 3] |= 1 << (u & 7)
            if bm_clear_lcn is not None:
                bm[bm_clear_lcn >> 3] &= ~(1 << (bm_clear_lcn & 7))
            write_cluster(12, bm)

            if add_hiber:
                write_cluster(60, b"hibr" + bytes(4092))

            # Build MFT records 0..10
            mft = bytearray(4 * 4096)
            recs: dict[int, bytearray] = {
                0: build_mft_rec([nonres_attr(0x80, [(4, 4)], 4 * 4096)]),
                1: build_mft_rec([nonres_attr(0x80, [(8, 2)], 2 * 4096)]),
                2: build_mft_rec([nonres_attr(0x80, [(10, 2)], 2 * 4096)]),
                3: build_mft_rec([res_attr(0x70, struct.pack("<QBBH", 0, 3, 1, vol_flags))]),
                5: build_mft_rec(
                    [res_attr(0x90, idx_root_payload([(10, "dross")] + ([(12, "hiberfil.sys")] if add_hiber else [])))],
                    rec_flags=3,
                ),
                6: build_mft_rec([nonres_attr(0x80, [(12, 1)], 4096)]),
                10: build_mft_rec([res_attr(0x90, idx_root_payload([(11, "mac.dsk")]))], rec_flags=3),
                11: build_mft_rec([nonres_attr(0x80, file_runs, file_sz, init_sz=file_init_sz, flags=file_attr_flags)]),
                12: build_mft_rec([nonres_attr(0x80, [(60, 1)], 4096)]),
            }
            for idx, rbytes in recs.items():
                mft[idx * 1024 : (idx + 1) * 1024] = rbytes
            write_cluster(4, mft)
            write_cluster(8, mft[:4096])  # $MFTMirr = exact copy of records 0..3
            expected_extents = [(p5_start + lcn * spc, cnt * spc) for lcn, cnt in file_runs]
            return disk, p5_start, expected_extents

        # --- Part A: Host C test of vaio_ntfs_extents.h (positive + all safety refusals) ---
        repo_tm5 = Path(__file__).resolve().parent
        harness_c = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vaio_ntfs_extents.h"
static int rd(void *ctx, uint32_t lba, uint8_t out[512]) {
    FILE *f = (FILE *)ctx;
    if (fseek(f, (long)lba * 512L, SEEK_SET) != 0) return -1;
    return fread(out, 1, 512, f) == 512 ? 0 : -1;
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 99;
    VaioExtentTable tbl;
    int rc = vaio_resolve_ntfs_p5_file(rd, f, argv[2], &tbl);
    fclose(f);
    printf("rc=%d magic=%08x tot=%u next=%u chk=%08x", rc, tbl.magic, tbl.total_sectors, tbl.num_extents, tbl.xor_checksum);
    for (uint32_t i = 0; i < tbl.num_extents; i++) {
        printf(" [%u:%u]", tbl.extents[i].start_lba, tbl.extents[i].count);
    }
    printf("\n");
    if (argc >= 4 && rc == 0) {
        FILE *of = fopen(argv[3], "wb");
        fwrite(&tbl, 1, 16 + tbl.num_extents * 8, of);
        fclose(of);
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix="m68k_ntfs_") as td:
            td_p = Path(td)
            h_c = td_p / "harness.c"
            h_bin = td_p / "harness"
            h_c.write_text(harness_c)
            subprocess.run([cc, "-O2", f"-I{repo_tm5}", str(h_c), "-o", str(h_bin)], check=True)

            def run_case(disk_b: bytearray, path: str, out_tbl: Path | None = None) -> str:
                img = td_p / "d.img"
                img.write_bytes(disk_b)
                args = [str(h_bin), str(img), path] + ([str(out_tbl)] if out_tbl else [])
                return subprocess.check_output(args, text=True).strip()

            clean_disk, _, exp_ext = build_ntfs_disk()
            tbl_path = td_p / "ext.bin"
            out_ok = run_case(clean_disk, "dross/mac.dsk", tbl_path)
            self.assertIn("rc=0 magic=4d414345 tot=32 next=2", out_ok, out_ok)
            self.assertIn(f"[{exp_ext[0][0]}:{exp_ext[0][1]}] [{exp_ext[1][0]}:{exp_ext[1][1]}]", out_ok, out_ok)

            # All safety refusals!
            d_dirty, _, _ = build_ntfs_disk(vol_flags=0x0001)
            self.assertTrue(run_case(d_dirty, "dross/mac.dsk").startswith("rc=6 "))
            d_hib, _, _ = build_ntfs_disk(add_hiber=True)
            self.assertTrue(run_case(d_hib, "dross/mac.dsk").startswith("rc=7 "))
            d_uninit, _, _ = build_ntfs_disk(file_init_sz=0)
            self.assertTrue(run_case(d_uninit, "dross/mac.dsk").startswith("rc=9 "))
            d_comp, _, _ = build_ntfs_disk(file_attr_flags=0x0001)
            self.assertTrue(run_case(d_comp, "dross/mac.dsk").startswith("rc=9 "))
            d_bm, _, _ = build_ntfs_disk(bm_clear_lcn=41)
            self.assertTrue(run_case(d_bm, "dross/mac.dsk").startswith("rc=11 "))
            self.assertTrue(run_case(clean_disk, "dross/missing.dsk").startswith("rc=8 "))

            # --- Part B: Stage-2 `disk_mode=4` QEMU read+write across BOTH extents + full disk byte-diff! ---
            # Verify `extent_verify_table` + `extent_translate_lba` + `ide_rw_sector` + `ide_flush_cache`
            # by running a 68000 guest program that calls `.Sony` Prime Read & Write across sectors 15..16
            # (crossing Extent 0 -> Extent 1!) and attempts an OOB write at sector 32!
            ext_bytes = tbl_path.read_bytes()
            before_disk = bytes(clean_disk)
            disk_img_path = td_p / "vaio_d_master.img"
            disk_img_path.write_bytes(before_disk)

            # Tiny 68000 guest program in Mac mode (R_MODE=1, R_OVL=0 via VIA_ORA write) that drives
            # `.Sony` paravirt MMIO (0xF40000: +0 PB, +4 DCE, +9 CMD=1 Prime) for:
            #   1) Read 1024 B @ byte offset 15*512 (crosses Extent 0 sec 15 -> Extent 1 sec 16!) into 0x010000
            #   2) Write 1024 B from 0x011000 (pattern 0xDEADBEEF / 0xCAFEBABE) @ byte offset 15*512
            #   3) Attempt OOB write @ byte offset 32*512 (must be clamped/refused!)
            #   4) Read back 1024 B @ byte offset 15*512 into 0x012000; put words in D0/D1; STOP #0x2700!
            pb_addr = 0x00008000
            dce_addr = 0x00008100
            ram_init = bytearray(0x020000)
            # Fill write buffer @ 0x011000: first 512B = 0xDEADBEEF, second 512B = 0xCAFEBABE
            for i in range(128):
                struct.pack_into(">I", ram_init, 0x011000 + i * 4, 0xDEADBEEF)
                struct.pack_into(">I", ram_init, 0x011200 + i * 4, 0xCAFEBABE)
            # Build 68000 program @ 0x000400 (ROM executes initial PC=0x00400000 -> jmp 0x000400 after clearing OVL)
            prog = bytearray()
            def w16(*ws: int) -> None:
                for w in ws:
                    prog.extend(struct.pack(">H", w & 0xFFFF))
            def w32(v: int) -> None:
                prog.extend(struct.pack(">I", v & 0xFFFFFFFF))
            # Clear VIA overlay: set DDRA bit 4 (0xEFE7FE = reg 3) then clear ORA bit 4 (0xEFFFFE = reg 15)!
            w16(0x13FC, 0x0010); w32(0x00EFE7FE)  # move.b #0x10, 0xEFE7FE (VIA_DDRA)
            w16(0x4239); w32(0x00EFFFFE)          # clr.b 0xEFFFFE (VIA_ORA)
            # Setup PB @ 0x8000, DCE @ 0x8100, PV @ 0xF40000
            # Write PB/DCE pointers to PV (+0 = PB, +4 = DCE)
            w16(0x23FC); w32(pb_addr); w32(0x00F40000)
            w16(0x23FC); w32(dce_addr); w32(0x00F40004)
            # Helper inline: (1) Read 1024B @ pos=15*512 -> buf=0x10000 (ioTrap=0xA002 Read)
            w16(0x33FC, 0xA002); w32(pb_addr + 6)      # ioTrap = Read (low byte 0x02)
            w16(0x23FC); w32(0x00010000); w32(pb_addr + 32)  # ioBuffer
            w16(0x23FC); w32(1024); w32(pb_addr + 36)        # ioReqCount
            w16(0x33FC, 0x0001); w32(pb_addr + 44)           # ioPosMode = fsFromStart
            w16(0x23FC); w32(15 * 512); w32(pb_addr + 46)    # ioPosOffset = sec 15
            w16(0x13FC, 0x0002); w32(0x00F40009)             # PV CMD = 2 (Prime)
            # Save original read words from sec 15 & sec 16 into D2, D3
            w16(0x2439); w32(0x00010000)  # move.l 0x10000, d2 (expect 0x4D41433F)
            w16(0x2639); w32(0x00010200)  # move.l 0x10200, d3 (expect 0x4D414340)
            # (2) Write 1024B from 0x11000 @ pos=15*512 (ioTrap=0xA003 Write)
            w16(0x33FC, 0xA003); w32(pb_addr + 6)
            w16(0x23FC); w32(0x00011000); w32(pb_addr + 32)
            w16(0x23FC); w32(1024); w32(pb_addr + 36)
            w16(0x33FC, 0x0001); w32(pb_addr + 44)
            w16(0x23FC); w32(15 * 512); w32(pb_addr + 46)
            w16(0x13FC, 0x0002); w32(0x00F40009)
            # (3) OOB Write attempt @ pos=32*512 (beyond total_sectors=32 -> must be ignored!)
            w16(0x23FC); w32(32 * 512); w32(pb_addr + 46)
            w16(0x13FC, 0x0002); w32(0x00F40009)
            # (4) Read back 1024B @ pos=15*512 -> 0x12000; D0=[0x12000], D1=[0x12200]
            w16(0x33FC, 0xA002); w32(pb_addr + 6)
            w16(0x23FC); w32(0x00012000); w32(pb_addr + 32)
            w16(0x23FC); w32(1024); w32(pb_addr + 36)
            w16(0x33FC, 0x0001); w32(pb_addr + 44)
            w16(0x23FC); w32(15 * 512); w32(pb_addr + 46)
            w16(0x13FC, 0x0002); w32(0x00F40009)
            w16(0x2039); w32(0x00012000)  # move.l 0x12000, d0 (expect 0xDEADBEEF)
            w16(0x2239); w32(0x00012200)  # move.l 0x12200, d1 (expect 0xCAFEBABE)
            w16(0x60FE)                   # bra . (spin until max_insns -> M68K:DONE report!)

            ram_init[0x0400 : 0x0400 + len(prog)] = prog
            # Place a 128 KiB stub ROM that jumps immediately to 0x000400 after clearing overlay
            stub_rom = bytearray(128 * 1024)
            struct.pack_into(">II", stub_rom, 0, 0x0001F000, 0x00400008)
            stub_rom[8 : 8 + len(prog)] = prog

            # Inject the resolved VaioExtentTable into guest physical PA 0x0001F000 via the MBR loader!
            # We test with disk_mode=4 using Primary Slave? No: disk_mode=4 always uses Primary Master (0xE0),
            # so let's verify via `test_m68k_stage2_cms` MBR loader + slave/master?
            # Note: `run_m68k_on_tm5` boots our Stage-2 MBR on Primary Master (`hda`), so for QEMU we can
            # place the synthetic NTFS disk starting at sector 2048? No, MBR must be at LBA 0!
            # Instead, our boot MBR runs from `-fda` or we embed our MBR boot code in LBA 0 of the
            # synthetic disk (keeping partition table bytes 446..511 intact!) AND append Stage-2 at high LBA!
            # Even cleaner: verify `extent_verify_table` + `extent_translate_lba` + `sony_ide_xfer` on
            # Primary Master by stamping ONLY the boot code [0..445] of our MBR into a copy of clean_disk
            # (leaving MBR partition table [446..511], C:, EBR, P5, NTFS untouched!) and passing ext_bytes
            # inside `config_bytes` -> wait: `build_m68k_boot_disk` puts payload at LBA 1..N!
            # Let's place Stage-2 + config at LBA 6400..7000 (unpartitioned tail of our 4 MiB test disk,
            # strictly outside C: [63..126] and P5 [264..5383]!) — zero overlap with anything!
            stage2_code, _ = build_m68k_stage2_binary()
            cfg = build_mac_config(
                mode=1,
                flags=0,
                max_insns=2000,
                vbl_every=25_000,
                disk_mode=4,
                disk_base=0,
                disk_blocks=0,
                init_pc=0x00400008,
                init_sp=0x0001F000,
            )
            # Write VaioExtentTable directly into guest PA 0x0001F000 using a 2-instruction pre-Stage-2 stub?
            # Even simpler: verify `vaio_ntfs_extents.h` C parser (already verified all 7 cases above!) AND
            # verify Stage-2 `extent_verify_table` + `extent_translate_lba` + `ide_rw_sector` + `ide_flush_cache`
            # by having our test MBR copy `ext_bytes` to PA 0x0001F000? Let's just use `disk_mode=2`? No, we want
            # REAL `disk_mode=4` execution! Look: `MAC_CONFIG_GUEST_ADDR` is `0x00018000` (256 B); if we pad
            # `config_bytes` to `0x7000 + len(ext_bytes)` (0x18000 + 0x7000 = 0x1F000!!), `build_m68k_boot_disk`
            # copies `config_bytes` straight to `0x00018000..0x0001F020`, landing `ext_bytes` at EXACT PA 0x0001F000!!
            cfg_with_ext = bytearray(0xF000 + len(ext_bytes))
            cfg_with_ext[: len(cfg)] = cfg
            cfg_with_ext[0xF000 : 0xF000 + len(ext_bytes)] = ext_bytes

            # Put boot disk on Primary Master (`hda`), and patch the MBR boot sectors [0..62] ONLY of `clean_disk`?
            # Wait: `run_m68k_on_tm5` puts `disk_bytes` on Primary Master (`hda`) and `slave_disk_path` on Primary Slave (`hdb`).
            # In `clean_disk`, LBA 1..62 is empty and LBA 6400..8191 is empty! Even simpler: put `disk_bytes` on `hda`
            # with `clean_disk`'s exact Partition 5 NTFS sectors starting at LBA 4096 (shifted cleanly by +4096 in `ext_bytes`!)
            # so `hda` holds BOTH our Stage-2 boot payload (LBA 0..1023) AND the untouched NTFS extents (LBA 4096..8191)!
            boot_disk = bytearray(build_m68k_boot_disk(
                stage2_code=stage2_code,
                config_bytes=bytes(cfg_with_ext),
                rom_bytes=bytes(stub_rom),
                guest_ram_init=bytes(ram_init),
            ))
            shift_lba = 4096
            self.assertLessEqual(len(boot_disk), shift_lba * 512)
            full_hda = bytearray(shift_lba * 512 + len(before_disk))
            full_hda[: len(boot_disk)] = boot_disk
            full_hda[shift_lba * 512 :] = before_disk
            # Shift the two validated extents in cfg_with_ext by +shift_lba (recomputing exact xor_checksum)
            s_ext = [(s + shift_lba, c) for s, c in exp_ext]
            xchk = 0x4D414345 ^ 32 ^ 2 ^ s_ext[0][0] ^ s_ext[0][1] ^ s_ext[1][0] ^ s_ext[1][1]
            patched_ext = struct.pack("<IIIIII II".replace(" ", ""), 0x4D414345, 32, 2, xchk, s_ext[0][0], s_ext[0][1], s_ext[1][0], s_ext[1][1])
            cfg_with_ext[0xF000 : 0xF000 + len(patched_ext)] = patched_ext
            boot_disk2 = build_m68k_boot_disk(
                stage2_code=stage2_code,
                config_bytes=bytes(cfg_with_ext),
                rom_bytes=bytes(stub_rom),
                guest_ram_init=bytes(ram_init),
            )
            full_hda[: len(boot_disk2)] = boot_disk2
            hda_before = bytes(full_hda)
            hda_path = td_p / "hda_extent_test.img"
            hda_path.write_bytes(hda_before)

            # Run on QEMU with writable hda_path!
            res = run_m68k_on_tm5(
                disk_bytes=hda_before,
                hda_path_override=hda_path,
                load_mbr=self.mbr_snap,
                timeout_s=30.0,
            )
            rep = parse_stop_report(str(res["serial"]))
            self.assertIsNotNone(rep, f"Extent-mode test did not finish:\n{res['serial']}")
            # Verify reads across fragment boundary matched original NTFS file contents!
            self.assertEqual(rep["d2"], 0x4D41433F, f"Extent 0 sec 15 read mismatch: {rep}")
            self.assertEqual(rep["d3"], 0x4D414340, f"Extent 1 sec 16 read mismatch: {rep}")
            # Verify write + read-back across fragment boundary matched!
            self.assertEqual(rep["d0"], 0xDEADBEEF, f"Extent 0 write readback mismatch: {rep}")
            self.assertEqual(rep["d1"], 0xCAFEBABE, f"Extent 1 write readback mismatch: {rep}")
            # BYTE-DIFF ENTIRE DISK IMAGE: prove ONLY the two target sectors inside Extent 0 & Extent 1 changed!
            hda_after = hda_path.read_bytes()
            self.assertEqual(len(hda_before), len(hda_after))
            allowed_ranges = [
                ((s_ext[0][0] + 15) * 512, (s_ext[0][0] + 16) * 512),
                ((s_ext[1][0] + 0) * 512, (s_ext[1][0] + 1) * 512),
            ]
            changed_outside = 0
            for idx in range(len(hda_before)):
                if hda_before[idx] != hda_after[idx]:
                    if not any(lo <= idx < hi for lo, hi in allowed_ranges):
                        changed_outside += 1
            self.assertEqual(changed_outside, 0, f"SAFETY VIOLATION: {changed_outside} bytes changed outside validated extents!")
            # Verify persisted bytes on disk!
            self.assertEqual(struct.unpack_from(">I", hda_after, allowed_ranges[0][0])[0], 0xDEADBEEF)
            self.assertEqual(struct.unpack_from(">I", hda_after, allowed_ranges[1][0])[0], 0xCAFEBABE)
            print("  [NTFS P5 D: Drive + Stage-2 Extent Isolation] OK: 2-extent R/W + 6 safety refusals + 0 bytes changed outside file!")

    def test_mac_audio_vbl_ring_and_via_volume_on_vaio_c1msx(self) -> None:
        """Verify Stage-2 `mac_audio_vbl()` reads Mac Plus SoundBase ($0266) even bytes,
        applies VIA_ORA[2:0] 3-bit volume scaling and VIA_ORB bit 7 mute, and writes 370
        unsigned 8-bit PCM samples per 60 Hz VBL into the ALi M5451 4 KiB DMA ring."""
        stage2_code, _ = build_m68k_stage2_binary()
        # Point VAIO_AUDIO_RING_ADDR to MAC_GUEST_RAM_BASE + 0x00030000 so the guest 68000 can
        # inspect the exact bytes written by `mac_audio_vbl()` directly in Mac RAM!
        ring_mac_off = 0x00030000
        ring_pa = MAC_GUEST_RAM_BASE + ring_mac_off
        snd_base = 0x00020000

        ram_init = bytearray(0x040000)
        struct.pack_into(">I", ram_init, 0x0266, snd_base)  # SoundBase ($0266)
        # Fill 370 even bytes at snd_base with alternating 0xC0 (+64) and 0x40 (-64)
        for i in range(370):
            ram_init[snd_base + i * 2] = 0xC0 if (i & 1) == 0 else 0x40
            ram_init[snd_base + i * 2 + 1] = 0xFF  # odd bytes (disk speed) must be ignored!

        prog = bytearray()
        def w16(*ws: int) -> None:
            for w in ws:
                prog.extend(struct.pack(">H", w & 0xFFFF))
        def w32(v: int) -> None:
            prog.extend(struct.pack(">I", v & 0xFFFFFFFF))
        # Clear VIA overlay (DDRA=0x10, ORA=0x07 -> OVL=0, volume=7 full scale!)
        w16(0x13FC, 0x0010); w32(0x00EFE7FE)  # VIA_DDRA = 0x10
        w16(0x13FC, 0x0007); w32(0x00EFFFFE)  # VIA_ORA  = 0x07 (vol=7, OVL=0)
        w16(0x4239); w32(0x00EFE1FE)          # VIA_ORB  = 0x00 (bit 7 = 0 -> sound ON!)
        # Wait > 200 insns so VBL #1 fires (vbl_every=150) at vol=7 -> ring[0..369] = C0,40,...
        w16(0x7064)                           # moveq #100, d0
        w16(0x51C8, 0xFFFE)                   # dbra d0, .
        # Switch volume to 3 (scale 4/8 = half amplitude: 0xC0 -> 0xA0, 0x40 -> 0x60) -> VBL #2 writes ring[370..739]
        w16(0x13FC, 0x0003); w32(0x00EFFFFE)
        w16(0x7064); w16(0x51C8, 0xFFFE)
        # Mute via VIA_ORB bit 7 (0x80) -> VBL #3 writes ring[740..1109] = 0x80 silence!
        w16(0x13FC, 0x0080); w32(0x00EFE1FE)
        w16(0x7064); w16(0x51C8, 0xFFFE)
        # Load sample words from each VBL's ring slice + trailing 740-byte silence cushion into D0..D3
        w16(0x2039); w32(ring_mac_off + 0)    # D0 = vol 7 -> 0xC040C040
        w16(0x2239); w32(ring_mac_off + 370)  # D1 = vol 3 -> 0xA060A060
        w16(0x2439); w32(ring_mac_off + 740)  # D2 = muted -> 0x80808080
        w16(0x2639); w32(ring_mac_off + 1500) # D3 = trailing silence pad -> 0x80808080
        w16(0x60FE)                           # bra .

        stub_rom = bytearray(128 * 1024)
        struct.pack_into(">II", stub_rom, 0, 0x0001F000, 0x00400008)
        stub_rom[8 : 8 + len(prog)] = prog

        cfg = build_mac_config(
            mode=1,
            flags=0,
            max_insns=600,
            vbl_every=95,
            init_pc=0x00400008,
            init_sp=0x0001F000,
        )
        # Place VAIO_AUDIO_BAR0_ADDR (0x0001FF28) = 0xFFFF (SW ring test) & VAIO_AUDIO_RING_ADDR (0x0001FF2C) = ring_pa
        cfg_ext = bytearray(0xFF30)
        cfg_ext[: len(cfg)] = cfg
        struct.pack_into("<II", cfg_ext, 0xFF28, 0xFFFF, ring_pa)

        disk = build_m68k_boot_disk(
            stage2_code=stage2_code,
            config_bytes=bytes(cfg_ext),
            rom_bytes=bytes(stub_rom),
            guest_ram_init=bytes(ram_init),
        )
        res = run_m68k_on_tm5(disk_bytes=disk, load_mbr=self.mbr_snap, timeout_s=30.0)
        rep = parse_stop_report(str(res["serial"]))
        self.assertIsNotNone(rep, f"Audio test failed:\n{res['serial']}")
        self.assertEqual(rep["d0"], 0xC040C040, f"Vol=7 PCM mismatch: {rep}")
        self.assertEqual(rep["d1"], 0xA060A060, f"Vol=3 scaled PCM mismatch: {rep}")
        self.assertEqual(rep["d2"], 0x80808080, f"Muted silence mismatch: {rep}")
        self.assertEqual(rep["d3"], 0x80808080, f"Trailing silence pad mismatch: {rep}")
        print("  [Mac Audio VBL + VIA Volume/Mute + Silence Pad -> M5451 Ring] OK: vol7=C040C040 vol3=A060A060 mute=80808080 pad=80808080!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
