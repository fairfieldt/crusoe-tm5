#!/usr/bin/env python3
"""End-to-end cold-reset qemu-system-tm5 test booting RV32 Dross (and RV32 Linux)
100% natively on TM5800 via Stage-1 Modded VAIO CMS + Stage-2 Native TM5 RV32 CMS.

Zero host Python runs during RV32 execution:
  Cold reset (0x03FF0000) -> Sony VAIO Boot ROM -> Stage-1 Modded CMS ->
  PhoenixBIOS POST -> 512-byte x86 PM MBR -> IDE PIO loads Stage-2 + RV32 kernel
  + bundle/initrd + FDT into DRAM -> WRMSR 0x8086C0DF (flags=2 takeover) ->
  Stage-2 Native TM5 VLIW RV32GC + Sv32 CMS boots RV32 Dross to
  "init: all checks passed" directly on VAIO COM1 (0x3f8).
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from cms_mod_loader import (
    DEFAULT_EVIDENCE_DIR,
    MSR_STAGE1_ID,
    MSR_STAGE1_LOAD,
    STAGE1_MAGIC_EAX,
    STAGE1_VERSION_EDX,
    STAGE2_FLAG_TAKEOVER,
    build_modded_flash,
    build_stage2_descriptor,
)
from rv32_cms import RAM_BASE, build_fdt
from rv32_stage2_cms import (
    RV_RAM_OFF,
    RV_RAM_SIZE,
    STAGE2_CODE_BASE,
    build_rv32_stage2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QEMU = Path(os.environ.get("QEMU_TM5", str(REPO_ROOT / "qemu" / "build" / "qemu-system-tm5")))
DEFAULT_DROSS_KERNEL = Path(os.environ.get("RV32_DROSS_KERNEL", str(REPO_ROOT / "build" / "rv32-check.kernel")))
DEFAULT_DROSS_BUNDLE = Path(os.environ.get("RV32_DROSS_BUNDLE", str(REPO_ROOT / "build" / "rv32-check.bundle")))
DEFAULT_LINUX_KERNEL = Path(os.environ.get("RV32_LINUX_KERNEL", str(REPO_ROOT / "build" / "vmlinux-rv32")))
DEFAULT_LINUX_INITRD = Path(os.environ.get("RV32_LINUX_INITRD", str(REPO_ROOT / "build" / "initramfs-rv32.cpio")))

STAGE2_DESC_GUEST_ADDR = 0x00020000
LOAD_TABLE_GUEST_ADDR = 0x00009000


def _flatten_elf32(
    elf: bytes, *, ram_base: int = RAM_BASE, load_offset: int = 0x00400000
) -> tuple[int, int, bytes, int]:
    """Flatten ELF32 PT_LOAD segments into (entry_pa, load_pa, file_blob, bss_zero_bytes)."""
    if len(elf) < 52 or elf[:6] != b"\x7fELF\x01\x01":
        raise ValueError("expected little-endian ELF32")
    e_entry, e_phoff = struct.unpack_from("<II", elf, 24)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 42)
    segs = []
    for i in range(e_phnum):
        p_type, p_off, p_va, p_pa, p_filesz, p_memsz, _p_flags, _p_align = struct.unpack_from(
            "<8I", elf, e_phoff + i * e_phentsize
        )
        if p_type == 1 and p_memsz > 0:
            segs.append((p_off, p_va, p_pa, p_filesz, p_memsz))
    if not segs:
        raise ValueError("ELF32 has no PT_LOAD segments")
    min_pa_raw = min(s[2] for s in segs)
    reloc = (ram_base + load_offset - min_pa_raw) if min_pa_raw < ram_base else 0
    phys_entry = e_entry
    placed = []
    for p_off, p_va, p_pa, p_filesz, p_memsz in segs:
        pa = (p_pa + reloc) & 0xFFFFFFFF
        placed.append((pa, p_off, p_filesz, p_memsz))
        if reloc and p_va <= e_entry < p_va + p_memsz:
            phys_entry = (pa + (e_entry - p_va)) & 0xFFFFFFFF
    base_pa = min(p[0] for p in placed)
    max_file_end = max(p[0] + p[2] for p in placed)
    max_mem_end = max(p[0] + p[3] for p in placed)
    blob = bytearray(max_file_end - base_pa)
    for pa, p_off, p_filesz, _ in placed:
        if p_filesz:
            blob[pa - base_pa : pa - base_pa + p_filesz] = elf[p_off : p_off + p_filesz]
    # Round file blob to 512 bytes so trailing partial sector is zeroed automatically
    aligned_len = (len(blob) + 511) & ~511
    blob.extend(bytes(aligned_len - len(blob)))
    bss_zero = max(0, max_mem_end - (base_pa + aligned_len))
    return phys_entry, base_pa, bytes(blob), bss_zero


class _X86Asm:
    """Tiny mixed 16-bit / 32-bit x86 assembler for the 512-byte IDE PIO loader MBR."""

    def __init__(self, org: int = 0x7C00):
        self.org = org
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []  # (off, label, kind)

    def here(self) -> int:
        return self.org + len(self.buf)

    def label(self, name: str) -> None:
        self.labels[name] = self.here()

    def emit(self, b: bytes) -> None:
        self.buf.extend(b)

    def jcc8(self, opcode: int, label: str) -> None:
        self.emit(bytes([opcode]))
        self.fixups.append((len(self.buf), label, "rel8"))
        self.emit(b"\x00")

    def jmp8(self, label: str) -> None:
        self.jcc8(0xEB, label)

    def call32(self, label: str) -> None:
        self.emit(b"\xE8")
        self.fixups.append((len(self.buf), label, "rel32"))
        self.emit(b"\x00\x00\x00\x00")

    def abs32(self, label: str) -> None:
        self.fixups.append((len(self.buf), label, "abs32"))
        self.emit(b"\x00\x00\x00\x00")

    def abs16(self, label: str) -> None:
        self.fixups.append((len(self.buf), label, "abs16"))
        self.emit(b"\x00\x00")

    def finalize(self) -> bytes:
        for off, name, kind in self.fixups:
            tgt = self.labels[name]
            if kind == "rel8":
                rel = tgt - (self.org + off + 1)
                if not -128 <= rel <= 127:
                    raise ValueError(f"rel8 to {name} out of range: {rel}")
                self.buf[off] = rel & 0xFF
            elif kind == "rel32":
                rel = tgt - (self.org + off + 4)
                struct.pack_into("<i", self.buf, off, rel)
            elif kind == "abs32":
                struct.pack_into("<I", self.buf, off, tgt)
            elif kind == "abs16":
                struct.pack_into("<H", self.buf, off, tgt & 0xFFFF)
        return bytes(self.buf)


def build_rv32_loader_mbr() -> bytes:
    """Build a 512-byte x86 MBR that enters 32-bit flat PM (CR0.PG=0), verifies Stage-1,
    loads all entries in LBA 1 via IDE PIO LBA28, and hands off via WRMSR 0x8086C0DF."""
    x = _X86Asm(0x7C00)

    # --- 16-bit Real Mode Entry ---
    # cli; cld; xor ax, ax; mov ds, ax; mov es, ax; mov ss, ax; mov sp, 0x7c00
    x.emit(b"\xFA\xFC\x31\xC0\x8E\xD8\x8E\xC0\x8E\xD0\xBC\x00\x7C")
    # Enable A20 via port 0x92: in al, 0x92; or al, 2; out 0x92, al
    x.emit(b"\xE4\x92\x0C\x02\xE6\x92")
    # lgdt [gdt_desc] (0F 01 16 imm16)
    x.emit(b"\x0F\x01\x16")
    x.abs16("gdt_desc")
    # mov eax, cr0; or eax, 1; mov cr0, eax  (PE=1, PG=0!)
    x.emit(b"\x0F\x20\xC0\x66\x83\xC8\x01\x0F\x22\xC0")
    # Far jump 32-bit: 66 EA <abs32 pm32> 08 00
    x.emit(b"\x66\xEA")
    x.abs32("pm32")
    x.emit(b"\x08\x00")

    # --- 32-bit Flat Protected Mode (CR0.PG = 0) ---
    x.label("pm32")
    # mov ax, 0x10; mov ds, ax; mov es, ax; mov ss, ax; mov esp, 0x7c00
    x.emit(b"\x66\xB8\x10\x00\x8E\xD8\x8E\xC0\x8E\xD0\xBC\x00\x7C\x00\x00")

    # Verify Stage-1 RDMSR 0x8086C0DE == "TM5M" : 0x00010000
    x.emit(b"\xB9" + struct.pack("<I", MSR_STAGE1_ID))       # mov ecx, 0x8086C0DE
    x.emit(b"\x0F\x32")                                       # rdmsr
    x.emit(b"\x3D" + struct.pack("<I", STAGE1_MAGIC_EAX))     # cmp eax, 0x544D354D
    x.jcc8(0x75, "fail")
    x.emit(b"\x81\xFA" + struct.pack("<I", STAGE1_VERSION_EDX))  # cmp edx, 0x00010000
    x.jcc8(0x75, "fail")

    # Print "S1:TM5M\r\n"
    x.emit(b"\xBE")
    x.abs32("msg_s1")
    x.call32("puts32")

    # Read LBA 1 (1 sector = load table) to LOAD_TABLE_GUEST_ADDR (0x9000)
    # ide_read(eax=lba, ecx=count, edi=dst)
    x.emit(b"\xB8" + struct.pack("<I", 1))                    # mov eax, 1
    x.emit(b"\xB9" + struct.pack("<I", 1))                    # mov ecx, 1
    x.emit(b"\xBF" + struct.pack("<I", LOAD_TABLE_GUEST_ADDR))  # mov edi, 0x9000
    x.call32("ide_read")

    # Walk load table entries at esi = 0x9000: {lba, sectors, dst_phys, zero_bytes}
    x.emit(b"\xBE" + struct.pack("<I", LOAD_TABLE_GUEST_ADDR))  # mov esi, 0x9000
    x.label("tbl_loop")
    x.emit(b"\x8B\x06")          # mov eax, [esi+0] (lba)
    x.emit(b"\x8B\x4E\x04")      # mov ecx, [esi+4] (sectors)
    x.emit(b"\x8B\x7E\x08")      # mov edi, [esi+8] (dst_phys)
    x.emit(b"\x8B\x5E\x0C")      # mov ebx, [esi+12] (zero_bytes)
    # Terminate if sectors == 0 && zero_bytes == 0
    x.emit(b"\x89\xCA\x09\xDA")  # mov edx, ecx; or edx, ebx
    x.jcc8(0x74, "tbl_done")

    # Read `sectors` sectors in chunks of up to 128 sectors
    x.label("chunk_loop")
    x.emit(b"\x85\xC9")          # test ecx, ecx
    x.jcc8(0x74, "do_zero")
    x.emit(b"\x50\x51")          # push eax (lba); push ecx (rem)
    x.emit(b"\x83\xF9\x7F")      # cmp ecx, 127
    x.jcc8(0x76, "chunk_ok")     # jbe chunk_ok
    x.emit(b"\xB9\x7F\x00\x00\x00")  # mov ecx, 127
    x.label("chunk_ok")
    x.emit(b"\x51")              # push ecx (this_chunk)
    x.call32("ide_read")         # advances edi by this_chunk * 512
    x.emit(b"\x5A\x59\x58")      # pop edx (this_chunk); pop ecx (rem); pop eax (lba)
    x.emit(b"\x01\xD0\x29\xD1")  # add eax, edx; sub ecx, edx
    x.jmp8("chunk_loop")

    x.label("do_zero")
    # Zero `ebx` bytes at edi (rep stosb)
    x.emit(b"\x89\xD9\x30\xC0\xF3\xAA")  # mov ecx, ebx; xor al, al; rep stosb
    x.emit(b"\x83\xC6\x10")              # add esi, 16
    x.jmp8("tbl_loop")

    x.label("tbl_done")
    # Print "S2:GO\r\n"
    x.emit(b"\xBE")
    x.abs32("msg_go")
    x.call32("puts32")

    # Invoke Stage-1 WRMSR 0x8086C0DF with EAX = STAGE2_DESC_GUEST_ADDR (flags=2 takeover!)
    x.emit(b"\xB9" + struct.pack("<I", MSR_STAGE1_LOAD))
    x.emit(b"\xB8" + struct.pack("<I", STAGE2_DESC_GUEST_ADDR))
    x.emit(b"\x31\xD2")          # xor edx, edx
    x.emit(b"\x0F\x30")          # wrmsr -> permanent takeover!

    # If WRMSR somehow returned (error!), fail cleanly via port 0xF4
    x.label("fail")
    x.emit(b"\xBE")
    x.abs32("msg_fail")
    x.call32("puts32")
    x.emit(b"\xB0\x01\xE6\xF4\xF4\xEB\xFD")  # mov al, 1; out 0xf4, al; hlt; jmp $

    # --- ide_read(eax=lba, ecx=count (1..127), edi=dst): clobbers eax,ecx,edx; advances edi ---
    x.label("ide_read")
    x.emit(b"\x50\x51")          # push eax (lba); push ecx (count)
    # Wait BSY == 0
    x.emit(b"\x66\xBA\xF7\x01")  # mov dx, 0x1f7
    x.label("ide_w1")
    x.emit(b"\xEC\xA8\x80")      # in al, dx; test al, 0x80
    x.jcc8(0x75, "ide_w1")
    # Write drive/head + LBA[27:24] -> 0x1f6
    x.emit(b"\x8B\x44\x24\x04")  # mov eax, [esp+4] (lba)
    x.emit(b"\xC1\xE8\x18\x0C\xE0")  # shr eax, 24; or al, 0xE0
    x.emit(b"\x66\xBA\xF6\x01\xEE")  # mov dx, 0x1f6; out dx, al
    # Sector count -> 0x1f2
    x.emit(b"\x8A\x04\x24")      # mov al, [esp] (count)
    x.emit(b"\x66\xBA\xF2\x01\xEE")  # mov dx, 0x1f2; out dx, al
    # LBA[7:0], [15:8], [23:16] -> 0x1f3, 0x1f4, 0x1f5
    x.emit(b"\x8B\x44\x24\x04")  # mov eax, [esp+4]
    x.emit(b"\x66\xBA\xF3\x01\xEE")  # out 0x1f3, al
    x.emit(b"\xC1\xE8\x08\x66\xBA\xF4\x01\xEE")  # shr eax, 8; out 0x1f4, al
    x.emit(b"\xC1\xE8\x08\x66\xBA\xF5\x01\xEE")  # shr eax, 8; out 0x1f5, al
    # Command 0x20 (READ SECTORS) -> 0x1f7
    x.emit(b"\xB0\x20\x66\xBA\xF7\x01\xEE")
    # Sector loop
    x.emit(b"\x59")              # pop ecx (count)
    x.label("ide_sec_loop")
    x.emit(b"\x66\xBA\xF7\x01")  # mov dx, 0x1f7
    x.label("ide_w2")
    x.emit(b"\xEC\xA8\x80")      # in al, dx; test al, 0x80 (BSY)
    x.jcc8(0x75, "ide_w2")
    x.emit(b"\xA8\x08")          # test al, 0x08 (DRQ)
    x.jcc8(0x74, "ide_w2")
    x.emit(b"\x51")              # push ecx
    x.emit(b"\x66\xBA\xF0\x01")  # mov dx, 0x1f0
    x.emit(b"\xB9\x00\x01\x00\x00")  # mov ecx, 256
    x.emit(b"\x66\xF3\x6D")      # rep insw (256 words = 512 bytes -> [edi])
    x.emit(b"\x59")              # pop ecx
    x.emit(b"\x49")              # dec ecx
    x.jcc8(0x75, "ide_sec_loop")
    x.emit(b"\x58\xC3")          # pop eax; ret

    # --- puts32(esi=str): clobbers eax, edx, esi ---
    x.label("puts32")
    x.emit(b"\x66\xBA\xF8\x03")  # mov dx, 0x3f8
    x.label("p32_loop")
    x.emit(b"\xAC\x84\xC0")      # lodsb; test al, al
    x.jcc8(0x74, "p32_done")
    x.emit(b"\xEE")              # out dx, al
    x.jmp8("p32_loop")
    x.label("p32_done")
    x.emit(b"\xC3")

    # --- GDT (3 entries: null, 32-bit flat code 0x08, 32-bit flat data 0x10) ---
    x.label("gdt")
    x.emit(struct.pack("<QQQ", 0, 0x00CF9A000000FFFF, 0x00CF92000000FFFF))
    x.label("gdt_desc")
    x.emit(struct.pack("<H", 23))
    x.abs32("gdt")

    x.label("msg_s1")
    x.emit(b"S1:TM5M\r\n\0")
    x.label("msg_go")
    x.emit(b"S2:GO\r\n\0")
    x.label("msg_fail")
    x.emit(b"S2:FAIL\r\n\0")

    code = x.finalize()
    if len(code) > 510:
        raise ValueError(f"RV32 loader MBR too large: {len(code)} bytes")
    mbr = bytearray(512)
    mbr[: len(code)] = code
    mbr[510:512] = b"\x55\xAA"
    return bytes(mbr)


def build_rv32_boot_disk(
    kernel_elf: bytes,
    *,
    bundle: bytes | None = None,
    bootargs: str | None = None,
    ram_size: int = RV_RAM_SIZE,
    enable_jit: bool = False,
) -> tuple[bytes, dict[str, object]]:
    """Build a complete IDE disk image containing MBR + load table + Stage-2 RV32 CMS
    + RV32 kernel + optional bundle/initramfs + synthesized FDT."""
    entry_pa, kernel_pa, kernel_blob, bss_zero = _flatten_elf32(kernel_elf, ram_base=RAM_BASE)
    initrd = None
    initrd_pa = RAM_BASE + 0x01000000
    if bundle is not None:
        initrd = (initrd_pa, initrd_pa + len(bundle))
    dtb = build_fdt(ram_base=RAM_BASE, ram_size=ram_size, initrd=initrd, bootargs=bootargs)
    dtb_pa = RAM_BASE + ram_size - 0x00100000

    stage2_code, stage2_labels = build_rv32_stage2(STAGE2_CODE_BASE, enable_jit=enable_jit)
    stage2_desc = build_stage2_descriptor(
        stage2_code,
        dest_cms_addr=STAGE2_CODE_BASE,
        entry_offset=0,
        flags=STAGE2_FLAG_TAKEOVER,
        arg0=entry_pa,
        arg1=dtb_pa,
    )

    mbr = build_rv32_loader_mbr()
    table = bytearray(512)
    payloads = bytearray()
    cur_lba = 2
    entries = []

    def add_entry(data: bytes, dst_guest: int, zero_bytes: int = 0) -> None:
        nonlocal cur_lba
        padded = data + bytes(((len(data) + 511) & ~511) - len(data))
        secs = len(padded) // 512
        entries.append((cur_lba, secs, dst_guest, zero_bytes))
        payloads.extend(padded)
        cur_lba += secs

    add_entry(stage2_desc, STAGE2_DESC_GUEST_ADDR, 0)
    add_entry(kernel_blob, (kernel_pa - RV_RAM_OFF) & 0xFFFFFFFF, bss_zero)
    if bundle is not None:
        add_entry(bundle, (initrd_pa - RV_RAM_OFF) & 0xFFFFFFFF, 0)
    add_entry(dtb, (dtb_pa - RV_RAM_OFF) & 0xFFFFFFFF, 0)

    for idx, entry in enumerate(entries):
        struct.pack_into("<4I", table, idx * 16, *entry)

    disk = mbr + bytes(table) + bytes(payloads)
    # Pad disk to at least 2 MiB so IDE identifies a clean geometry
    if len(disk) < (2 << 20):
        disk += bytes((2 << 20) - len(disk))

    return disk, {
        "entry_pa": f"0x{entry_pa:08x}",
        "kernel_pa": f"0x{kernel_pa:08x}",
        "kernel_file_bytes": len(kernel_blob),
        "kernel_bss_bytes": bss_zero,
        "dtb_pa": f"0x{dtb_pa:08x}",
        "dtb_bytes": len(dtb),
        "stage2_bytes": len(stage2_code),
        "stage2_bundles": len(stage2_code) // 8,
        "disk_bytes": len(disk),
        "entries": len(entries),
    }


def run_rv32_on_tm5(
    *,
    kernel_path: Path = DEFAULT_DROSS_KERNEL,
    bundle_path: Path | None = DEFAULT_DROSS_BUNDLE,
    bootargs: str | None = None,
    stop_marker: bytes = b"init: all checks passed",
    qemu: Path = DEFAULT_QEMU,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    timeout_s: float = 240.0,
    save_mbr: Path | None = None,
    load_mbr: Path | None = None,
    stream_serial: bool = False,
    enable_jit: bool = False,
) -> dict[str, object]:
    """Boot Stage-1 Modded VAIO CMS + Stage-2 Native TM5 RV32 CMS on qemu-system-tm5."""
    modded_flash, _container, flash_report = build_modded_flash(evidence_dir)
    disk, disk_info = build_rv32_boot_disk(
        kernel_path.read_bytes(),
        bundle=bundle_path.read_bytes() if bundle_path is not None else None,
        bootargs=bootargs,
        enable_jit=enable_jit,
    )

    with tempfile.TemporaryDirectory(prefix="rv32-stage2-test-") as tmpdir:
        td = Path(tmpdir)
        rom_path = td / "sony-mod1.rom"
        disk_path = td / "rv32-boot.raw"
        serial_path = td / "serial.log"
        qerr_path = td / "qemu.stderr"

        rom_path.write_bytes(modded_flash)
        disk_path.write_bytes(disk)

        mopt = (
            "vaio-c1msx,cold-reset=on,stock-flash-check=off,"
            "send-f1=on,trace=off,strict=off,bundle-limit=0"
        )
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
            f"file={disk_path},format=raw,if=ide,index=0,snapshot=on",
            "-accel",
            "tcg",
            "-nodefaults",
            "-nographic",
            "-serial",
            f"file:{serial_path}",
            "-device",
            "isa-debug-exit,iobase=0xf4,iosize=4",
        ]

        t0 = time.monotonic()
        deadline = t0 + timeout_s
        stopped = None
        seen = 0
        with qerr_path.open("wb") as ferr:
            proc = subprocess.Popen(cmd, cwd=td, stdout=subprocess.DEVNULL, stderr=ferr)
            try:
                while proc.poll() is None:
                    if serial_path.exists():
                        data = serial_path.read_bytes()
                        if len(data) > seen:
                            if stream_serial:
                                sys.stdout.buffer.write(data[seen:])
                                sys.stdout.buffer.flush()
                            seen = len(data)
                        if stop_marker in data:
                            stopped = "MARKER"
                            time.sleep(0.2)
                            break
                        if b"S2:FAIL" in data or b"init: checks FAILED" in data:
                            stopped = "FAILED"
                            time.sleep(0.1)
                            break
                    if time.monotonic() >= deadline:
                        stopped = "TIMEOUT"
                        break
                    time.sleep(0.1)
            finally:
                rc = proc.poll()
                if rc is None:
                    proc.kill()
                    rc = proc.wait()
        elapsed = time.monotonic() - t0
        serial_text = serial_path.read_text(errors="replace") if serial_path.exists() else ""
        stderr_text = qerr_path.read_text(errors="replace") if qerr_path.exists() else ""
        if stopped is None:
            stopped = "EXITED"

    return {
        "stopped": stopped,
        "returncode": rc,
        "elapsed_s": round(elapsed, 2),
        "serial": serial_text,
        "stderr": stderr_text,
        "disk_info": disk_info,
        "flash_sha256": flash_report["flash_sha256"],
    }


class TestRv32Stage2Cms(unittest.TestCase):
    def test_build_stage2_and_disk(self) -> None:
        code, labels = build_rv32_stage2(STAGE2_CODE_BASE)
        self.assertGreater(len(code), 4096)
        self.assertLess(len(code), 65536)
        self.assertEqual(len(code) & 7, 0)
        self.assertEqual(labels["stage2_entry"], STAGE2_CODE_BASE)
        if DEFAULT_DROSS_KERNEL.exists() and DEFAULT_DROSS_BUNDLE.exists():
            disk, info = build_rv32_boot_disk(
                DEFAULT_DROSS_KERNEL.read_bytes(),
                bundle=DEFAULT_DROSS_BUNDLE.read_bytes(),
            )
            self.assertEqual(disk[510:512], b"\x55\xAA")
            self.assertEqual(info["entry_pa"], "0x80400000")

    def test_cold_reset_boot_rv32_dross(self) -> None:
        if not DEFAULT_EVIDENCE_DIR.exists():
            self.skipTest(f"VAIO_CMS_EVIDENCE directory not found at {DEFAULT_EVIDENCE_DIR}")
        if not DEFAULT_QEMU.exists():
            self.skipTest(f"qemu-system-tm5 not found at {DEFAULT_QEMU}")
        if not DEFAULT_DROSS_KERNEL.exists() or not DEFAULT_DROSS_BUNDLE.exists():
            self.skipTest("rv32-check kernel/bundle not built")
        res = run_rv32_on_tm5(
            kernel_path=DEFAULT_DROSS_KERNEL,
            bundle_path=DEFAULT_DROSS_BUNDLE,
            stop_marker=b"init: all checks passed",
            timeout_s=240.0,
        )
        serial = str(res["serial"])
        self.assertIn("S1:TM5M", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn("S2:GO", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn("paging: Sv32 ready", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn(
            "init: all checks passed",
            serial,
            f"stopped={res['stopped']} elapsed={res['elapsed_s']}s\nserial={serial!r}\nstderr={res['stderr']!r}",
        )

    def test_cold_reset_boot_rv32_linux(self) -> None:
        if not DEFAULT_EVIDENCE_DIR.exists():
            self.skipTest(f"VAIO_CMS_EVIDENCE directory not found at {DEFAULT_EVIDENCE_DIR}")
        if not DEFAULT_QEMU.exists():
            self.skipTest(f"qemu-system-tm5 not found at {DEFAULT_QEMU}")
        if not DEFAULT_LINUX_KERNEL.exists() or not DEFAULT_LINUX_INITRD.exists():
            self.skipTest("vmlinux-rv32 / initramfs-rv32.cpio not built")
        res = run_rv32_on_tm5(
            kernel_path=DEFAULT_LINUX_KERNEL,
            bundle_path=DEFAULT_LINUX_INITRD,
            bootargs="console=ttyS0,115200 earlycon=sbi rdinit=/init",
            stop_marker=b"=== RV32 LINUX BOOT PASSED",
            timeout_s=240.0,
        )
        serial = str(res["serial"])
        self.assertIn("S1:TM5M", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn("S2:GO", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn("Linux version 6.12.20", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn("hello from rv32 busybox sh: 42", serial, f"serial={serial!r}\nstderr={res['stderr']!r}")
        self.assertIn(
            "=== RV32 LINUX BOOT PASSED ===",
            serial,
            f"stopped={res['stopped']} elapsed={res['elapsed_s']}s\nserial={serial!r}\nstderr={res['stderr']!r}",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=["dross", "linux"], help="Run target directly and stream COM1")
    parser.add_argument("--qemu", type=Path, default=DEFAULT_QEMU)
    parser.add_argument("--save-mbr", type=Path, default=None)
    parser.add_argument("--load-mbr", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--jit", action="store_true", help="Enable Phase 2 native TM5800 VLIW JIT")
    args, remaining = parser.parse_known_args()
    if args.run:
        if args.run == "dross":
            res = run_rv32_on_tm5(
                kernel_path=DEFAULT_DROSS_KERNEL,
                bundle_path=DEFAULT_DROSS_BUNDLE,
                stop_marker=b"init: all checks passed",
                qemu=args.qemu,
                timeout_s=args.timeout,
                save_mbr=args.save_mbr,
                load_mbr=args.load_mbr,
                stream_serial=True,
                enable_jit=args.jit,
            )
            ok = "init: all checks passed" in str(res["serial"])
        else:
            res = run_rv32_on_tm5(
                kernel_path=DEFAULT_LINUX_KERNEL,
                bundle_path=DEFAULT_LINUX_INITRD,
                bootargs="console=ttyS0,115200 earlycon=sbi rdinit=/init",
                stop_marker=b"=== RV32 LINUX BOOT PASSED",
                qemu=args.qemu,
                timeout_s=args.timeout,
                save_mbr=args.save_mbr,
                load_mbr=args.load_mbr,
                stream_serial=True,
                enable_jit=args.jit,
            )
            ok = "=== RV32 LINUX BOOT PASSED" in str(res["serial"])
        print(
            f"\n[rv32_stage2] target={args.run} stopped={res['stopped']} "
            f"rc={res['returncode']} elapsed={res['elapsed_s']}s "
            f"stage2={res['disk_info']['stage2_bytes']}B",
            file=sys.stderr,
        )
        if res["stderr"]:
            print(f"[qemu stderr]\n{res['stderr']}", file=sys.stderr)
        return 0 if ok else 1
    sys.argv = [sys.argv[0]] + remaining
    unittest.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
