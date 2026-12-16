#!/usr/bin/env python3
"""Exercise Phoenix INT 13h through the captured CMS and QEMU's native TM5 CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from boot_sony import BAD, OK, VGABIOS_SHA256, check, disk, ordered

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tm5"))
from tm5_sony import image

ROM_SHA256 = "17b19a5ec90c75675c1a6fa3cf39b91c160acf1fd1ee91c20a010227b5d85a73"
# The full trace contains millions of guest loads and stores. Retain only
# the firmware checkpoints and all IDE transfers. Keep guest fetches
# separate from CPU-side reads of bytes at the same physical address.
TRACE_FILTER = (
    r"^seed |^fixture |^module |^longrun-|^dma-|^ide_dma_cb |^inta |^smi |"
    r"^publish 000e8410 00efd000|^native 00efd3e0 00efd3e8|"
    r"^out [0-9a-f]+ (0080|01f7|140.|00e9|00f4) |^in [0-9a-f]+ 0060 3b|"
    r"^fetch 0010b5b0 (fffffff0|000e0030|000a8000|000c0003|000ef6a1|000eea83|"
    r"00007c..|00007e..) |^qemu|^ERROR|^Assertion"
)
MODULES = (
    "module 000f87be 00007842 90c71d47e959ae57b0bdbccc8fce81aed3d88fac84e12fa0a1cb0a5912b8b482",
    "module 00070d90 0000b270 92a9c85468152b8f57ea87cbe4ce101bd280a9cdb87bfe0a75a4f3c38a079df6",
    "module 000e54b0 0000d780 458739a7cd5c607ba93d250d0aab5aa3b192c9bf160a313a0cd8f93239486560",
    "module 0004f350 00007cb0 14e074d2223447b93d000a527da0af7ac1c75b04fbc57f0bd8f9045a2dd472bc",
)


def validate(text, valid, console, exit_code):
    expected, code = (OK, 85) if valid else (BAD, 87)
    check(exit_code == code, f"unexpected exit {exit_code}")
    check(console == expected, f"unexpected console {console!r}")
    sectors = disk(valid)
    edata = re.findall(r"^dma-write (\w{8}) (\w{8})$", text, re.M)
    addresses = [int(addr, 16) for addr, _ in edata]
    check(addresses == list(range(0x7C00, 0x8000, 4)), "unexpected DMA layout")
    transferred = b"".join(int(v, 16).to_bytes(4, "little") for _, v in edata)
    check(transferred == sectors, "sector contents do not match disk")
    check(len(re.findall(r"^seed ", text, re.M)) == 6, "unexpected startup discontinuity")
    path = [
        "seed 0011ae10 001164e0", "seed 001167e0 000ed300",
        "seed 000b3c48 000ed900", "seed 000ed940 00129e28",
        "seed 000b3d30 00125560", "seed 001258c0 00109b20",
        "fetch 0010b5b0 fffffff0 1 000000ea", "fetch 0010b5b0 000e0030 1 00000081",
        "publish 000e8410 00efd000", "native 00efd3e0 00efd3e8", *MODULES,
        "fetch 0010b5b0 000a8000 1 000000ea", "fetch 0010b5b0 000c0003 1 000000e9",
        "out 0008f720 0080 60", "out 0008f720 0080 62",
        "out 0008f720 0080 90", "out 0008f720 01f7 ec", "out 0008f720 01f7 91",
        "out 0008f720 0080 ba", "fetch 0010b5b0 000ef6a1 1 0000000f",
        "longrun-irq 00124be0 00124bf0", "longrun-resume 0011aca8 00124bf0",
        "fetch 0010b5b0 000eea83 1 0000009a", "fixture f1-down 000eea83",
        "inta 000b6370 09", "in 0008ea60 0060 3b", "fixture f1-up 0060",
        "out 0008f720 0080 b2", "out 0008f720 0080 91",
    ]
    for i, address in enumerate((0x7C00, 0x7E00)):
        path.extend((
            "out 00099540 1404 9b360", "out 0008f720 01f7 c8",
            f"dma-read 0009b360 {address:08x}", "dma-read 0009b364 80000200",
            f"sector_num={i} n=1 cmd=DMA READ",
            f"dma-write {address:08x}", f"dma-write {address+508:08x}",
            "inta 000b6370 76",
        ))
        if not i:
            path.extend(("fetch 0010b5b0 00007c00 1 000000fa",
                         "fetch 0010b5b0 00007c1d 1 000000cd"))
    path.append("fetch 0010b5b0 00007c27 1 00000075")
    if valid:
        path.append("fetch 0010b5b0 00007e02 1 000000b0")
    else:
        check("fetch 0010b5b0 00007e02" not in text, "corrupt sector executed")
        path.append("fetch 0010b5b0 00007c2e 1 000000b0")
    path.extend(f"out 0008f5d0 00e9 {byte:02x}" for byte in expected)
    path.append(f"out 0008f5d0 00f4 {code >> 1:02x}")
    ordered(text, path)
    print(f"TM5 seeded valid={valid} exit={exit_code} {console.decode().strip()} "
          f"DMA sha256={hashlib.sha256(transferred).hexdigest()}")
    return path


def boot(qemu, bios, directory, valid):
    raw = directory / "test.raw"
    with raw.open("wb") as output:
        output.write(disk(valid))
        output.truncate(32 << 20)
    args = [
        qemu, "-M", "vaio-c1msx,send-f1=on,bundle-limit=2000000000",
        "-L", qemu.parents[1] / "pc-bios", "-bios", bios,
        "-drive", "file=test.raw,format=raw,if=ide,index=0,snapshot=on",
        "-accel", "tcg", "-nodefaults", "-nographic", "-trace", "ide_dma_cb",
        "-debugcon", "file:console", "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
    ]
    with (directory / "trace").open("wb") as log:
        with subprocess.Popen(args, cwd=directory, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc:
            try:
                with subprocess.Popen(["grep", "-E", TRACE_FILTER],
                                      env=dict(os.environ, LC_ALL="C"),
                                      stdin=proc.stderr, stdout=log) as filt:
                    proc.stderr.close()
                    try:
                        summary = proc.stdout.read()
                        proc.wait()
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                    check(filt.wait() == 0, "missing boot trace")
            finally:
                if proc.poll() is None:
                    proc.kill()
    text = (directory / "trace").read_text()
    if summary:
        state = json.loads(summary)
        raise RuntimeError(f'{state["stop"]} at N {state["pc"]:x} after '
                           f'{state["bundles"]} bundles\n{text[-500:]}')
    return validate(text, valid, (directory / "console").read_bytes(), proc.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qemu", type=Path)
    parser.add_argument("--evidence", type=Path, default=os.getenv("VAIO_CMS_EVIDENCE"),
                        required="VAIO_CMS_EVIDENCE" not in os.environ)
    args = parser.parse_args()
    qemu = args.qemu.resolve()
    vga = qemu.parents[1] / "pc-bios" / "vgabios-stdvga.bin"
    check(hashlib.sha256(vga.read_bytes()).hexdigest() == VGABIOS_SHA256, "VGA ROM hash")
    capture = image(args.evidence.resolve())
    check(hashlib.sha256(capture).hexdigest() == ROM_SHA256, "four-bank ROM hash")
    for valid in (True, False):
        with tempfile.TemporaryDirectory(dir=qemu.parent) as tmp:
            directory = Path(tmp)
            bios = directory / "sony.rom"
            bios.write_bytes(capture)
            boot(qemu, bios, directory, valid)


if __name__ == "__main__":
    main()
