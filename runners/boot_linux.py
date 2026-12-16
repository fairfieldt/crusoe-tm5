#!/usr/bin/env python3
"""Boot a 32-bit x86 (i586/Crusoe) Linux bzImage + initramfs on vaio-c1msx (i386 or tm5).

Uses a minimal real-mode INT 13h BIOS bootloader implementing the standard Linux x86
boot protocol (real-mode setup at 0x9000:0000, protected-mode kernel at 0x00100000,
initramfs at 0x01000000, cmdline at 0x9e000, far jump to 0x9020:0000).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

BOOT_ASM = r"""
.code16
.section .text.stage1, "ax"
.global _start
_start:
    cli
    xor %ax, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov $0x7c00, %sp
    sti
    mov %dl, boot_drive

    /* Load stage2 (sectors 1..4 -> 0x8000) via INT 13h AH=42h */
    mov $dap, %si
    movw $4, 2(%si)
    movw $0x8000, 4(%si)
    movw $0x0000, 6(%si)
    movl $1, 8(%si)
    movl $0, 12(%si)
    mov $0x42, %ah
    mov boot_drive, %dl
    int $0x13
    jc s1_fail
    ljmp $0x0000, $stage2

s1_fail:
    mov $'!', %al
    out %al, $0xe9
    mov $0x33, %al
    out %al, $0xf4
1:  hlt
    jmp 1b

boot_drive: .byte 0x80
.align 4
dap:
    .byte 0x10, 0
    .word 0
    .word 0, 0
    .long 0, 0

.section .text.stage2, "ax"
stage2:
    mov $'L', %al
    out %al, $0xe9
    mov $'X', %al
    out %al, $0xe9
    mov $'\n', %al
    out %al, $0xe9

    /* Enable A20 via port 0x92 */
    in $0x92, %al
    or $2, %al
    and $0xfe, %al
    out %al, $0x92

    /* Load real-mode setup sectors to 0x90000 */
    mov hdr_setup_lba, %eax
    mov hdr_setup_secs, %ecx
    mov $0x90000, %edi
    call load_to_high

    /* Load protected-mode bzImage kernel to 0x00100000 */
    mov hdr_pm_lba, %eax
    mov hdr_pm_secs, %ecx
    mov $0x00100000, %edi
    call load_to_high

    /* Load initramfs to 0x03000000 (48 MiB, clear of decompressed vmlinux) */
    mov hdr_rd_lba, %eax
    mov hdr_rd_secs, %ecx
    mov $0x03000000, %edi
    call load_to_high

    /* Copy command line to 0x9e000 */
    mov $0x9000, %ax
    mov %ax, %es
    mov $cmdline_buf, %si
    mov $0xe000, %di
    mov $256, %cx
    cld
    rep movsb

    /* Patch Linux boot header at 0x9000:0x0210..0x022c */
    movb $0xff, %es:0x0210          /* type_of_loader = undefined */
    orb  $0x80, %es:0x0211          /* loadflags |= CAN_USE_HEAP */
    movw $0xde00, %es:0x0224        /* heap_end_ptr = 0xe000 - 0x200 */
    movl $0x03000000, %es:0x0218    /* ramdisk_image */
    mov  hdr_rd_bytes, %eax
    movl %eax, %es:0x021c           /* ramdisk_size */
    movl $0x0009e000, %es:0x0228    /* cmd_line_ptr */

    mov $'G', %al
    out %al, $0xe9
    mov $'O', %al
    out %al, $0xe9
    mov $'\n', %al
    out %al, $0xe9

    cli
    mov $0x9000, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %fs
    mov %ax, %gs
    mov %ax, %ss
    mov $0xe000, %sp
    ljmp $0x9020, $0x0000

/* Load ECX sectors from LBA EAX to physical address EDI via 0x10000 bounce + 32-bit PM copy */
load_to_high:
    mov %eax, cur_lba
    mov %ecx, cur_secs
    mov %edi, cur_dst
load_loop:
    mov cur_secs, %eax
    test %eax, %eax
    jz load_done
    cmp $127, %eax
    jbe 1f
    mov $127, %eax
1:
    mov %eax, cur_chunk
    mov $s2_dap, %si
    mov %ax, 2(%si)
    movw $0x0000, 4(%si)
    movw $0x1000, 6(%si)    /* 0x1000:0x0000 = 0x10000 */
    mov cur_lba, %eax
    mov %eax, 8(%si)
    movl $0, 12(%si)
    mov $0x42, %ah
    mov boot_drive, %dl
    int $0x13
    jc load_fail

    mov $'.', %al
    out %al, $0xe9

    cli
    lgdt gdt_desc
    mov %cr0, %eax
    or $1, %eax
    mov %eax, %cr0
    ljmp $0x08, $pm32_copy

.code32
pm32_copy:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov $0x10000, %esi
    mov cur_dst, %edi
    mov cur_chunk, %ecx
    shl $7, %ecx
    cld
    rep movsl
    mov $0x20, %ax
    mov %ax, %ds
    mov %ax, %es
    ljmp $0x18, $pm16_back

.code16
pm16_back:
    mov %cr0, %eax
    and $~1, %eax
    mov %eax, %cr0
    ljmp $0x0000, $rm_back

rm_back:
    xor %ax, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    sti
    mov cur_chunk, %eax
    add %eax, cur_lba
    sub %eax, cur_secs
    shl $9, %eax
    add %eax, cur_dst
    jmp load_loop

load_done:
    ret

load_fail:
    mov $'F', %al
    out %al, $0xe9
    mov $0x34, %al
    out %al, $0xf4
1:  hlt
    jmp 1b

.align 8
gdt_start:
    .quad 0
    .quad 0x00cf9a000000ffff   /* 0x08: 32-bit code */
    .quad 0x00cf92000000ffff   /* 0x10: 32-bit data */
    .quad 0x00009a000000ffff   /* 0x18: 16-bit code */
    .quad 0x000092000000ffff   /* 0x20: 16-bit data */
gdt_end:
gdt_desc:
    .word gdt_end - gdt_start - 1
    .long gdt_start

.align 4
s2_dap:
    .byte 0x10, 0
    .word 0
    .word 0, 0
    .long 0, 0
cur_lba:   .long 0
cur_secs:  .long 0
cur_dst:   .long 0
cur_chunk: .long 0

.balign 16
.global boot_hdr
boot_hdr:
    .ascii "LXHDR001"
hdr_setup_lba:  .long 0
hdr_setup_secs: .long 0
hdr_pm_lba:     .long 0
hdr_pm_secs:    .long 0
hdr_rd_lba:     .long 0
hdr_rd_secs:    .long 0
hdr_rd_bytes:   .long 0
cmdline_buf:
    .space 256, 0
"""

LINKER_LD = """
SECTIONS {
    . = 0x7c00;
    .stage1 : { *(.text.stage1) }
    . = 0x7dfe;
    .sig : { SHORT(0xaa55) }
    . = 0x8000;
    .stage2 : { *(.text.stage2) }
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
"""


def build_loader(tmp: Path) -> tuple[bytes, bytes]:
    asm = tmp / "boot.S"
    ld = tmp / "boot.ld"
    elf = tmp / "boot.elf"
    asm.write_text(BOOT_ASM)
    ld.write_text(LINKER_LD)
    subprocess.run(
        ["zig", "cc", "-target", "x86-freestanding-none", "-m32",
         "-nostdlib", "-ffreestanding", "-T", str(ld), str(asm), "-o", str(elf)],
        check=True,
    )
    data = elf.read_bytes()
    e_phoff = struct.unpack_from("<I", data, 28)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 42)
    mem = bytearray(0x9000)
    for i in range(e_phnum):
        p_type, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, _, _ = struct.unpack_from(
            "<8I", data, e_phoff + i * e_phentsize
        )
        if p_type == 1 and p_filesz:
            mem[p_paddr:p_paddr + p_filesz] = data[p_offset:p_offset + p_filesz]
    return bytes(mem[0x7c00:0x7e00]), bytes(mem[0x8000:0x8800])


def build_disk(bzimage: Path, initramfs: Path, cmdline: str, out_img: Path, tmp: Path) -> None:
    s1, s2 = build_loader(tmp)
    bz = bzimage.read_bytes()
    rd = initramfs.read_bytes()
    setup_sects = bz[0x1f1] or 4
    setup_bytes = (setup_sects + 1) * 512
    if bz[0x202:0x206] != b"HdrS":
        raise RuntimeError("bzImage missing HdrS signature")
    setup_data = bz[:setup_bytes]
    pm_data = bz[setup_bytes:]

    def pad512(b: bytes) -> bytes:
        rem = len(b) & 511
        return b + (b"\0" * (512 - rem) if rem else b"")

    setup_p = pad512(setup_data)
    pm_p = pad512(pm_data)
    rd_p = pad512(rd)

    setup_lba = 5
    setup_secs = len(setup_p) // 512
    pm_lba = setup_lba + setup_secs
    pm_secs = len(pm_p) // 512
    rd_lba = pm_lba + pm_secs
    rd_secs = len(rd_p) // 512

    s2_m = bytearray(s2)
    off = s2_m.find(b"LXHDR001")
    assert off >= 0
    struct.pack_into("<7I", s2_m, off + 8, setup_lba, setup_secs, pm_lba, pm_secs, rd_lba, rd_secs, len(rd))
    cmd_b = cmdline.encode("ascii")[:255] + b"\0"
    s2_m[off + 36:off + 36 + len(cmd_b)] = cmd_b

    disk = bytearray(s1)
    disk.extend(s2_m)
    disk.extend(setup_p)
    disk.extend(pm_p)
    disk.extend(rd_p)
    min_sz = max(32 << 20, len(disk))
    disk.extend(b"\0" * (min_sz - len(disk)))
    out_img.write_bytes(disk)
    print(f"Linux disk: setup={setup_secs}s pm={pm_secs}s initrd={rd_secs}s ({len(rd)}B)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("qemu", type=Path)
    p.add_argument("--arch", choices=("i386", "tm5"), required=True)
    p.add_argument("--evidence", type=Path, default=os.getenv("VAIO_CMS_EVIDENCE"),
                   required="VAIO_CMS_EVIDENCE" not in os.environ)
    p.add_argument("--bzimage", type=Path, required=True)
    p.add_argument("--initramfs", type=Path, required=True)
    p.add_argument("--cmdline", default="console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 rdinit=/init notsc=0")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--load-mbr", type=Path)
    p.add_argument("--cold-reset", action="store_true")
    args = p.parse_args()

    qemu = args.qemu.resolve()
    ev = args.evidence.resolve()
    with tempfile.TemporaryDirectory(dir=qemu.parent) as td:
        td = Path(td)
        disk_img = td / "linux.raw"
        build_disk(args.bzimage.resolve(), args.initramfs.resolve(), args.cmdline, disk_img, td)
        con = td / "debugcon"
        serial = td / "serial.log"
        t0 = time.monotonic()
        deadline = t0 + args.timeout
        stopped = None
        seen_len = 0

        if args.arch == "i386":
            bios = ev / "transmeta-system-rom-20261213.bin"
            vga = qemu.parents[1] / "pc-bios" / "vgabios-stdvga.bin"
            trace = td / "boot.trace"
            cmd = [
                str(qemu), "-M", "vaio-c1msx,acpi=off,usb=off",
                "-cpu", "pentium3,model=4,family=5,stepping=3,vendor=GenuineTMx86,apic=off",
                "-accel", "tcg", "-nodefaults", "-nographic", "-no-reboot",
                "-bios", str(bios), "-device", f"VGA,addr=0xc,romfile={vga}",
                "-drive", f"file={disk_img},format=raw,if=ide,index=0,snapshot=on",
                "-serial", f"file:{serial}",
                "-debugcon", f"file:{con}", "-monitor", "stdio",
                "-d", "in_asm", "-D", str(trace),
            ]
            sent_f1 = False
            with subprocess.Popen(cmd, cwd=td, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as proc:
                try:
                    while proc.poll() is None:
                        if serial.exists():
                            sdata = serial.read_bytes()
                            if len(sdata) > seen_len:
                                chunk = sdata[seen_len:].decode("utf-8", "replace")
                                seen_len = len(sdata)
                                for line in chunk.splitlines():
                                    if line.strip():
                                        print(f"[{time.monotonic()-t0:6.1f}s] {line}", flush=True)
                            if b"=== LINUX BOOT PASSED ===" in sdata:
                                stopped = "PASSED"
                                time.sleep(0.3)
                                break
                        if time.monotonic() >= deadline:
                            stopped = "TIMEOUT"
                            break
                        if not sent_f1 and trace.exists() and b"0x000eea83:" in trace.read_bytes():
                            proc.stdin.write(b"sendkey f1\n")
                            proc.stdin.flush()
                            sent_f1 = True
                            print("Sent F1", flush=True)
                        time.sleep(0.1)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
            if serial.exists():
                sdata = serial.read_bytes()
                if len(sdata) > seen_len:
                    for line in sdata[seen_len:].decode("utf-8", "replace").splitlines():
                        if line.strip():
                            print(f"[{time.monotonic()-t0:6.1f}s] {line}", flush=True)
                if b"=== LINUX BOOT PASSED ===" in sdata:
                    stopped = "PASSED"
            print(f"i386 {stopped or proc.returncode} dt={time.monotonic()-t0:.2f}s debugcon={con.read_bytes() if con.exists() else b''!r}")
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tm5"))
            from tm5_sony import image
            bios = td / "sony.rom"
            bios.write_bytes(image(ev))
            mopt = "vaio-c1msx,send-f1=on,trace=off,strict=off,bundle-limit=0"
            if args.cold_reset:
                mopt += ",cold-reset=on"
            if args.load_mbr:
                mopt += f",load-mbr={args.load_mbr.resolve()}"
            cmd = [
                str(qemu), "-M", mopt,
                "-L", str(qemu.parents[1] / "pc-bios"), "-bios", str(bios),
                "-drive", f"file={disk_img},format=raw,if=ide,index=0,snapshot=on",
                "-accel", "tcg", "-nodefaults", "-nographic",
                "-serial", f"file:{serial}",
                "-debugcon", f"file:{con}",
            ]
            qout = td / "qemu.stdout"
            qerr = td / "qemu.stderr"
            with qout.open("wb") as fout, qerr.open("wb") as ferr:
                with subprocess.Popen(cmd, cwd=td, stdout=fout, stderr=ferr) as proc:
                    try:
                        con_seen = 0
                        while proc.poll() is None:
                            if con.exists():
                                cdata = con.read_bytes()
                                if len(cdata) > con_seen:
                                    cnew = cdata[con_seen:].decode("ascii", "replace")
                                    con_seen = len(cdata)
                                    print(f"[{time.monotonic()-t0:6.1f}s] debugcon+{cnew!r}", flush=True)
                            if serial.exists():
                                sdata = serial.read_bytes()
                                if len(sdata) > seen_len:
                                    chunk = sdata[seen_len:].decode("utf-8", "replace")
                                    seen_len = len(sdata)
                                    for line in chunk.splitlines():
                                        if line.strip():
                                            print(f"[{time.monotonic()-t0:6.1f}s] {line}", flush=True)
                                if b"=== LINUX BOOT PASSED ===" in sdata:
                                    stopped = "PASSED"
                                    time.sleep(0.3)
                                    break
                            if time.monotonic() >= deadline:
                                stopped = "TIMEOUT"
                                break
                            time.sleep(0.2)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                        proc.wait()
            dt = time.monotonic() - t0
            print(f"tm5 {stopped or f'rc={proc.returncode}'} dt={dt:.2f}s debugcon={con.read_bytes() if con.exists() else b''!r}")
            if qout.exists() and qout.stat().st_size:
                print("stdout:", qout.read_text(errors="replace")[:500])
            if qerr.exists() and qerr.stat().st_size:
                err_s = qerr.read_text(errors="replace")
                if len(err_s) > 4000:
                    print("stderr_head:", err_s[:2500])
                print("stderr:", err_s[-4000:] if len(err_s) > 4000 else err_s)


if __name__ == "__main__":
    main()
