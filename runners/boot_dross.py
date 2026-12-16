#!/usr/bin/env python3
"""Build a raw BIOS-bootable Multiboot 1 disk image for Dross i586 and boot it
under qemu-system-i386 or qemu-system-tm5 on the vaio-c1msx machine."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

STAGE1_AND_2_ASM = r"""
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
    mov %dl, 0x7df0
    sti

    /* Read 8 sectors of stage2 from CHS 0/0/2 into 0000:8000 */
    mov $0x0208, %ax
    mov $0x0002, %cx
    mov $0x00, %dh
    mov 0x7df0, %dl
    mov $0x8000, %bx
    int $0x13
    jc stage1_fail
    ljmp $0x0000, $0x8000

stage1_fail:
    mov $'1', %al
    out %al, $0xe9
    mov $0x33, %al
    out %al, $0xf4
1:  hlt
    jmp 1b

.section .text.stage2, "ax"
.global stage2_entry
stage2_entry:
    /* Header at 0x8004 (first 4 bytes are jmp stage2_main + nop) */
    jmp stage2_main
    .balign 4
hdr_k_lba:     .long 0
hdr_k_secs:    .long 0
hdr_k_dst:     .long 0
hdr_k_entry:   .long 0
hdr_bss_dst:   .long 0
hdr_bss_bytes: .long 0
hdr_m_lba:     .long 0
hdr_m_secs:    .long 0
hdr_m_dst:     .long 0
hdr_m_bytes:   .long 0
hdr_mem_upper: .long 0

/* LBA Disk Address Packet at fixed offset */
.balign 4
dap:
    .byte 16, 0
dap_count:
    .word 0
dap_off:
    .word 0
dap_seg:
    .word 0x1000
dap_lba_lo:
    .long 0
dap_lba_hi:
    .long 0

.balign 8
gdt:
    .quad 0
    .quad 0x00cf9a000000ffff   /* 0x08: 32-bit flat code */
    .quad 0x00cf92000000ffff   /* 0x10: 32-bit flat data */
    .quad 0x00009a000000ffff   /* 0x18: 16-bit code */
    .quad 0x000092000000ffff   /* 0x20: 16-bit data */
gdt_desc:
    .word (5 * 8 - 1)
    .long gdt

cur_lba:   .long 0
cur_secs:  .long 0
cur_dst:   .long 0
cur_chunk: .long 0
chs_spt:   .word 63
chs_heads: .word 16

stage2_main:
    cli
    xor %ax, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov $0x7c00, %sp
    sti

    mov $'S', %al
    out %al, $0xe9
    mov $'2', %al
    out %al, $0xe9
    mov $'\n', %al
    out %al, $0xe9

    /* Enable A20 via fast A20 port 0x92 */
    in $0x92, %al
    or $0x02, %al
    and $0xfe, %al
    out %al, $0x92

    /* Query drive geometry via INT 13h AH=08h for CHS fallback */
    mov $0x08, %ah
    mov 0x7df0, %dl
    int $0x13
    jc 1f
    and $0x3f, %cx
    test %cx, %cx
    jz 1f
    mov %cx, chs_spt
    movzbw %dh, %ax
    inc %ax
    mov %ax, chs_heads
1:

    /* Load kernel */
    mov hdr_k_lba, %eax
    mov %eax, cur_lba
    mov hdr_k_secs, %eax
    mov %eax, cur_secs
    mov hdr_k_dst, %eax
    mov %eax, cur_dst
    call load_span

    /* Load module */
    mov hdr_m_lba, %eax
    mov %eax, cur_lba
    mov hdr_m_secs, %eax
    mov %eax, cur_secs
    mov hdr_m_dst, %eax
    mov %eax, cur_dst
    call load_span

    /* Build Multiboot 1 info at 0x9000 */
    xor %ax, %ax
    mov %ax, %es
    mov $0x9000, %di
    mov $128, %cx
    rep stosw
    /* flags = MEMORY (1) | MODULES (8) = 9 */
    movl $9, 0x9000
    movl $640, 0x9004
    mov hdr_mem_upper, %eax
    mov %eax, 0x9008
    movl $1, 0x9014
    movl $0x9100, 0x9018
    /* Module entry at 0x9100: mod_start, mod_end, string, reserved */
    mov hdr_m_dst, %eax
    mov %eax, 0x9100
    add hdr_m_bytes, %eax
    mov %eax, 0x9104
    movl $0, 0x9108
    movl $0, 0x910c

    mov $'G', %al
    out %al, $0xe9
    mov $'O', %al
    out %al, $0xe9
    mov $'\n', %al
    out %al, $0xe9

    /* Switch to 32-bit protected mode, zero BSS, jump to kernel */
    cli
    lgdt gdt_desc
    mov %cr0, %eax
    or $1, %eax
    mov %eax, %cr0
    ljmp $0x08, $pm_boot

/* Read cur_secs sectors from cur_lba into physical cur_dst */
load_span:
load_loop:
    mov cur_secs, %eax
    test %eax, %eax
    jz load_done
    cmp $127, %eax
    jbe 1f
    mov $127, %eax
1:
    mov %eax, cur_chunk
    /* Try LBA Extended Read (INT 13h AH=42h) */
    movw %ax, dap_count
    movw $0, dap_off
    movw $0x1000, dap_seg
    mov cur_lba, %eax
    mov %eax, dap_lba_lo
    movl $0, dap_lba_hi
    mov $0x42, %ah
    mov 0x7df0, %dl
    mov $dap, %si
    int $0x13
    jnc copy_up

    /* CHS fallback: read 1 sector at a time into 0x1000:0 */
    movl $1, cur_chunk
    mov cur_lba, %eax
    xor %edx, %edx
    movzwl chs_spt, %ecx
    div %ecx              /* eax = track, edx = sector-1 */
    inc %edx
    mov %dl, %cl
    xor %edx, %edx
    movzwl chs_heads, %ebx
    div %ebx              /* eax = cyl, edx = head */
    mov %al, %ch
    shl $6, %ah
    and $0xc0, %ah
    or %ah, %cl
    mov %dl, %dh
    mov 0x7df0, %dl
    mov $0x1000, %ax
    mov %ax, %es
    xor %bx, %bx
    mov $0x0201, %ax
    int $0x13
    jc load_fail
    xor %ax, %ax
    mov %ax, %es

copy_up:
    mov $'.', %al
    out %al, $0xe9
    /* Copy cur_chunk * 512 bytes from 0x10000 to cur_dst in 32-bit PM */
    cli
    lgdt gdt_desc
    mov %cr0, %eax
    or $1, %eax
    mov %eax, %cr0
    ljmp $0x08, $pm_copy

.code32
pm_copy:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov $0x10000, %esi
    mov cur_dst, %edi
    mov cur_chunk, %ecx
    shl $7, %ecx          /* sectors * 128 dwords */
    cld
    rep movsl
    /* Return to 16-bit real mode */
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

.code32
pm_boot:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %fs
    mov %ax, %gs
    mov %ax, %ss
    mov $0x7c00, %esp

    /* Zero kernel BSS */
    mov hdr_bss_dst, %edi
    mov hdr_bss_bytes, %ecx
    xor %eax, %eax
    cld
    rep stosb

    mov $0x2badb002, %eax
    mov $0x9000, %ebx
    mov hdr_k_entry, %edx
    jmp *%edx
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
    asm.write_text(STAGE1_AND_2_ASM)
    ld.write_text(LINKER_LD)
    subprocess.run([
        "zig", "cc", "-target", "x86-freestanding", "-nostdlib",
        "-T", str(ld), str(asm), "-o", str(elf),
    ], check=True)
    # Extract stage1 (0x7c00, 512B) and stage2 (0x8000, up to 4096B) from ELF PT_LOAD
    data = elf.read_bytes()
    e_phoff = struct.unpack_from("<I", data, 28)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 42)
    s1 = bytearray(512)
    s2 = bytearray(4096)
    for i in range(e_phnum):
        p_type, p_off, p_vaddr, p_paddr, p_filesz, p_memsz, _, _ = struct.unpack_from(
            "<8I", data, e_phoff + i * e_phentsize)
        if p_type != 1:
            continue
        blob = data[p_off:p_off + p_filesz]
        if p_vaddr >= 0x7c00 and p_vaddr + p_filesz <= 0x7e00:
            s1[p_vaddr - 0x7c00:p_vaddr - 0x7c00 + p_filesz] = blob
        elif p_vaddr >= 0x8000 and p_vaddr + p_filesz <= 0x9000:
            s2[p_vaddr - 0x8000:p_vaddr - 0x8000 + p_filesz] = blob
    assert s1[510:512] == b"\x55\xaa", "missing boot signature"
    return bytes(s1), bytes(s2)


def build_disk(kernel_path: Path, bundle_path: Path, out_disk: Path, tmp: Path):
    s1, s2 = build_loader(tmp)
    s2 = bytearray(s2)
    kdata = kernel_path.read_bytes()
    e_entry, e_phoff = struct.unpack_from("<II", kdata, 24)
    e_phentsize, e_phnum = struct.unpack_from("<HH", kdata, 42)

    segs = []
    for i in range(e_phnum):
        p_type, p_off, p_vaddr, p_paddr, p_filesz, p_memsz, _, _ = struct.unpack_from(
            "<8I", kdata, e_phoff + i * e_phentsize)
        if p_type == 1 and p_memsz > 0:
            segs.append((p_paddr, p_off, p_filesz, p_memsz))
    segs.sort()
    k_base = segs[0][0]
    k_file_end = max(p + f for p, _, f, _ in segs if f > 0)
    k_mem_end = max(p + m for p, _, _, m in segs)

    flat_k = bytearray(k_file_end - k_base)
    for p_paddr, p_off, p_filesz, _ in segs:
        if p_filesz:
            flat_k[p_paddr - k_base:p_paddr - k_base + p_filesz] = kdata[p_off:p_off + p_filesz]
    bss_start = k_file_end
    bss_bytes = k_mem_end - k_file_end

    mdata = bundle_path.read_bytes()
    k_lba = 16
    k_secs = (len(flat_k) + 511) // 512
    m_lba = k_lba + k_secs
    m_secs = (len(mdata) + 511) // 512
    m_dst = (k_mem_end + 0xfff) & ~0xfff

    # Patch stage2 header at offset 4
    struct.pack_into(
        "<11I", s2, 4,
        k_lba, k_secs, k_base, e_entry,
        bss_start, bss_bytes,
        m_lba, m_secs, m_dst, len(mdata),
        111 * 1024,  # 112 MiB - 1 MiB
    )

    with out_disk.open("wb") as f:
        f.write(s1)
        f.write(s2)
        f.seek(k_lba * 512)
        f.write(flat_k)
        f.seek(m_lba * 512)
        f.write(mdata)
        f.truncate(max(32 << 20, (m_lba + m_secs + 64) * 512))
    print(f"Disk built: kernel={k_base:#x}+{len(flat_k):#x} (bss {bss_bytes:#x}) "
          f"entry={e_entry:#x} mod={m_dst:#x}+{len(mdata):#x} total_secs={m_lba+m_secs}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("qemu", type=Path)
    p.add_argument("--arch", choices=("i386", "tm5"), required=True)
    p.add_argument("--evidence", type=Path, default=os.getenv("VAIO_CMS_EVIDENCE"), required="VAIO_CMS_EVIDENCE" not in os.environ)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--save-mbr", type=Path)
    p.add_argument("--load-mbr", type=Path)
    p.add_argument("--cold-reset", action="store_true")
    p.add_argument("--bundle-limit", type=int, default=0)
    args = p.parse_args()

    qemu = args.qemu.resolve()
    ev = args.evidence.resolve()
    with tempfile.TemporaryDirectory(dir=qemu.parent) as td:
        td = Path(td)
        disk_img = td / "dross.raw"
        build_disk(args.kernel.resolve(), args.bundle.resolve(), disk_img, td)
        con = td / "debugcon"
        serial = td / "serial.log"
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
                "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
                "-debugcon", f"file:{con}", "-monitor", "stdio",
                "-d", "in_asm", "-D", str(trace),
            ]
            sent_f1 = False
            deadline = time.monotonic() + args.timeout
            with subprocess.Popen(cmd, cwd=td, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as proc:
                try:
                    while proc.poll() is None:
                        if time.monotonic() >= deadline:
                            print("TIMEOUT")
                            break
                        if not sent_f1 and trace.exists() and b"0x000eea83:" in trace.read_bytes():
                            proc.stdin.write(b"sendkey f1\n")
                            proc.stdin.flush()
                            sent_f1 = True
                            print("Sent F1", flush=True)
                        if serial.exists() and b"all checks passed" in serial.read_bytes():
                            time.sleep(0.5)
                            break
                        time.sleep(0.1)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            print("debugcon:", con.read_bytes() if con.exists() else b"")
            print("--- SERIAL ---")
            print(serial.read_text(errors="replace") if serial.exists() else "(none)")
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tm5"))
            from tm5_sony import image
            bios = td / "sony.rom"
            bios.write_bytes(image(ev))
            mopt = f"vaio-c1msx,send-f1=on,trace=off,strict=off,bundle-limit={args.bundle_limit}"
            if args.cold_reset:
                mopt += ",cold-reset=on"
            if args.save_mbr:
                mopt += f",save-mbr={args.save_mbr.resolve()}"
            if args.load_mbr:
                mopt += f",load-mbr={args.load_mbr.resolve()}"
            cmd = [
                str(qemu), "-M", mopt,
                "-L", str(qemu.parents[1] / "pc-bios"), "-bios", str(bios),
                "-drive", f"file={disk_img},format=raw,if=ide,index=0,snapshot=on",
                "-accel", "tcg", "-nodefaults", "-nographic",
                "-serial", f"file:{serial}",
                "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
                "-debugcon", f"file:{con}",
            ]
            t0 = time.monotonic()
            deadline = t0 + args.timeout
            stopped = None
            seen_len = 0
            qout = td / "qemu.stdout"
            qerr = td / "qemu.stderr"
            with qout.open("wb") as fout, qerr.open("wb") as ferr:
                with subprocess.Popen(cmd, cwd=td, stdout=fout, stderr=ferr) as proc:
                    try:
                        while proc.poll() is None:
                            if serial.exists():
                                sdata = serial.read_bytes()
                                if len(sdata) > seen_len:
                                    chunk = sdata[seen_len:].decode("utf-8", "replace")
                                    seen_len = len(sdata)
                                    now_dt = time.monotonic() - t0
                                    for line in chunk.splitlines():
                                        if line.strip():
                                            print(f"[{now_dt:6.1f}s] {line}", flush=True)
                                if b"init: all checks passed" in sdata:
                                    stopped = "PASSED"
                                    time.sleep(0.2)
                                    break
                                if b"init: checks FAILED" in sdata:
                                    stopped = "FAILED"
                                    time.sleep(0.2)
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
            out_s = qout.read_text(errors="replace") if qout.exists() else ""
            err_s = qerr.read_text(errors="replace") if qerr.exists() else ""
            if stopped:
                print(f"tm5 {stopped} dt={dt:.2f}s")
            else:
                print(f"tm5 rc={proc.returncode} dt={dt:.2f}s")
            if out_s:
                print("stdout:", out_s[:500])
            if err_s:
                print("stderr:", err_s[-6000:] if len(err_s) > 6000 else err_s)
            print("debugcon:", con.read_bytes() if con.exists() else b"")
            print("--- SERIAL ---")
            print(serial.read_text(errors="replace") if serial.exists() else "(none)")


if __name__ == "__main__":
    main()
