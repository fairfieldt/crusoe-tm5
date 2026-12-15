#!/usr/bin/env python3
"""Boot the captured C1MSX Phoenix ROM on the *upstream x86* target."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

BIOS_SHA256 = "c41bece0836ac298156e0a4451c681d8715af49c8ea1b2df027e83127c5078ce"
VGABIOS_SHA256 = "e8fc9e55790dbe3cb31f019a3deb57206ba6c54f5e581adb2ab2677a9d391472"
OK, BAD = b"VAIO INT13 PASS\n", b"VAIO INT13 FAIL\n"
CPU = "pentium3,model=4,family=5,stepping=3,vendor=GenuineTMx86,apic=off"


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def report(message, code):
    # Display a marker through debugcon and return (2 * code) + 1 to the host.
    return (b"".join(bytes((0xb0, c, 0xe6, 0xe9)) for c in message)
            + bytes((0xb0, code, 0xe6, 0xf4, 0xf4)))


def disk(valid):
    """First sector asks Phoenix to read CHS 0/0/2. Only that sector can pass."""
    stage1 = bytearray.fromhex(
        "fa 31c0 8ed8 8ec0 8ed0 bc007c fb "     # SS=DS=ES=0, SP=7c00
        "80fa80 7500 "                           # cmp dl,80h / jne fail
        "bb007e b80102 b90200 30f6 cd13 7200 "   # read sector two / jc fail
        "813e007e544d 7500 "                     # cmp [7e00],'TM' / jne fail
        "ea027e0000")                            # far jump 0000:7e02
    for opcode, pos in ((0x75, 16), (0x72, 31), (0x75, 39)):
        check(stage1[pos:pos + 2] == bytes((opcode, 0)), "bad fixture branch")
        stage1[pos + 1] = len(stage1) - pos - 2
    stage1.extend(report(BAD, 0x2b))
    stage2 = (b"TM" if valid else b"XX") + report(OK, 0x2a)
    return stage1.ljust(510, b"\0") + b"\x55\xaa" + stage2.ljust(512, b"\0")


def ordered(text, tokens):
    start = 0
    for token in tokens:
        offset = text.find(token, start)
        check(offset >= 0, f"missing ordered boot event {token}")
        start = offset + len(token)


def boot(qemu, bios, vga, directory, valid):
    raw = directory / "test.raw"
    trace = directory / "boot.trace"
    console = directory / "console"
    with raw.open("wb") as fp:
        fp.write(disk(valid))
        fp.truncate(32 * 1024 * 1024)
    args = [
        qemu, "-M", "vaio-c1msx,acpi=off,usb=off", "-cpu", CPU,
        "-accel", "tcg", "-nodefaults", "-nographic", "-no-reboot",
        "-bios", bios, "-device", f"VGA,addr=0xc,romfile={vga}",
        "-drive", "file=test.raw,format=raw,if=ide,index=0,snapshot=on",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
        "-debugcon", "file:console", "-monitor", "stdio",
        "-d", "in_asm", "-D", "boot.trace", "-trace", "ide_dma_cb",
        "-trace", "mc146818_rtc_ioport_read",
    ]
    # Wait for a real firmware keyboard wait. Never modify guest memory or PC.
    sent_f1 = False
    deadline = time.monotonic() + 30
    with subprocess.Popen(args, cwd=directory, stdin=subprocess.PIPE,
                          stdout=subprocess.DEVNULL) as proc:
        try:
            while proc.poll() is None:
                check(time.monotonic() < deadline, f"boot timeout, F1 sent={sent_f1}")
                if not sent_f1 and trace.exists() and b"0x000eea83:" in trace.read_bytes():
                    proc.stdin.write(b"sendkey f1\n")
                    proc.stdin.flush()
                    sent_f1 = True
                time.sleep(0.05)
        finally:
            if proc.poll() is None:
                proc.kill()
    marker, exit_code = (OK, 85) if valid else (BAD, 87)
    check(proc.returncode == exit_code, f"unexpected host exit {proc.returncode}")
    check(console.read_bytes() == marker, "unexpected disk marker")
    text = trace.read_text()
    path = ["0xfffffff0:", "0x000f361b:", "0x000e0030:", "0x000a8000:",
            "0x000c0003:", "0x000eb277:", "sector_num=0 n=1 cmd=DMA READ",
            "0x000eb287:", "0x000eb1cf:", "0x00007c00:",
            "sector_num=1 n=1 cmd=DMA READ"]
    if valid:
        path.append("0x00007e02:")
    else:
        check("0x00007e02:" not in text, "corrupt second sector ran")
    ordered(text, path)
    reads = re.findall(r"mc146818_rtc_ioport_read \[0x(..)\] -> 0x(..)", text)
    check(reads[:15] == [(f"{x:02x}", f"{v:02x}") for x, v in enumerate(
          bytes.fromhex("00edf00503800200fc0100004634d6"), 0x10)], "CMOS trace")
    print(f"i386 vaio-c1msx valid={valid} F1={sent_f1} exit={exit_code} "
          f"{marker.decode().strip()} " + " -> ".join(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qemu", type=Path)
    parser.add_argument("--evidence", type=Path, default=os.getenv("VAIO_CMS_EVIDENCE"),
                        required="VAIO_CMS_EVIDENCE" not in os.environ)
    args = parser.parse_args()
    qemu = args.qemu.resolve()
    bios = args.evidence.resolve() / "transmeta-system-rom-20261213.bin"
    vga = qemu.parents[1] / "pc-bios" / "vgabios-stdvga.bin"
    for image, expected in ((bios, BIOS_SHA256), (vga, VGABIOS_SHA256)):
        check(hashlib.sha256(image.read_bytes()).hexdigest() == expected, f"wrong {image}")
    for valid in (True, False):
        with tempfile.TemporaryDirectory(dir=qemu.parent) as tmp:
            boot(qemu, bios, vga, Path(tmp), valid)


if __name__ == "__main__":
    main()
