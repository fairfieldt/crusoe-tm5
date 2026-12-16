#!/usr/bin/env python3
"""Compare a real qemu-system-tm5 process against the Python TM5 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tm5"))

from cms_frontend import baseline
from tm5 import CODE, LINK, RAM, ROM, CPU, Memory, NOP, Stop
from rv32_frontend import State, run as run_guest
from rv32_tm5 import Native, Program, imm, rr


def fixture(start, code, entry, stop, regs, rom, ram, budget):
    bitmap = sum(1 << r for r in regs)
    header = struct.pack("<4s9IQ62I", b"TM5T", start, len(code), entry, stop, budget,
                         rom[0], len(rom[1]), ram[0], len(ram[1]), bitmap,
                         *(regs.get(i, 0) for i in range(62)))
    return header + code + rom[1] + ram[1]


def reference(start, code, entry, stop, regs, rom, ram, budget):
    m = Memory()
    m.map(CODE, start, code)
    if rom[1]:
        m.map(ROM, *rom)
    if ram[1]:
        m.map(RAM, *ram)
    cpu = CPU(m, entry, regs)
    reason = "boundary"
    try:
        cpu.run((stop,), budget)
    except Stop as exc:
        reason = exc.reason
    flags = cpu.flags
    bits = 0 if flags is None else (16 | int(flags.z) | (int(flags.s) << 1)
                                    | (int(flags.c) << 2) | (int(flags.o) << 3))
    return dict(stop=reason, pc=cpu.pc, bundles=cpu.steps, commits=cpu.commits,
                pending=len(cpu.pending), flags=bits, link=cpu.csrs.get(LINK),
                regs={str(r): v for r, v in cpu.regs.items()},
                ram=m.read(RAM, ram[0], len(ram[1])).hex() if ram[1] else "")


def run(qemu, scratch, evidence):
    binary = Path(scratch) / "fixture.bin"
    cmd = [qemu, "-M", "tm5-test", "-accel", "tcg", "-nodefaults", "-nographic",
           "-kernel", str(binary)]
    passed = []

    def check(name, code, *, start=0, entry=None, stop=None, regs=None,
              rom=(0, b""), ram=(0, b""), budget=20000):
        args = (start, code, entry if entry is not None else start,
                stop if stop is not None else start + len(code), regs or {}, rom, ram, budget)
        expected = reference(*args)
        binary.write_bytes(fixture(*args))
        proc = subprocess.run(cmd, capture_output=True, timeout=10, text=True)
        rc = 0 if expected["stop"] == "boundary" else 2
        if proc.returncode != rc:
            raise AssertionError((name, proc.returncode, proc.stderr[:400], proc.stdout[:400]))
        actual = json.loads(proc.stdout)
        if actual != expected:
            diff = {k: [str(v)[:160], str(actual.get(k))[:160]]
                    for k, v in expected.items() if v != actual.get(k)}
            raise AssertionError((name, diff))
        passed.append(name)
        print(f'{name}  {actual["bundles"]} bundles  {actual["stop"]}  pc={actual["pc"]:#x}')
        return actual

    def pair(a, b):
        return struct.pack("<2I", a, b)

    def alu(atom, literal=NOP):
        return pair(literal, atom | 0xC0000000)

    def long(d, v):
        return alu(imm(0x183, d, 63, 0), v)

    check("first", alu(imm(0x103, 0, 63, 7)))
    check("xor-self", alu(rr(0x118, 40, 40, 40)))
    check("xor-two", alu(rr(0x118, 0, 1, 2)), regs={1: 0xDEADBEEF, 2: 0x12345678})
    check("parallel", alu(imm(0x103, 1, 0, -8), imm(0x103, 0, 0, 4)), regs={0: 8})
    check("wide", long(0, 0x80000000) + long(1, 0xFFFFFFFF) +
          b"".join(alu(rr(op, 2, 0, 1)) for op in (0x100, 0x120, 0x130, 0x138, 0x170)) +
          b"".join(alu(imm(op, 3, 0, 7)) for op in (0x103, 0x123, 0x13B, 0x163, 0x173,
                                                     0x093, 0x09B)) +
          alu(imm(0x1BB, 4, 63, 0), 0x80808080) + alu(imm(0x1A3, 5, 4, 0), 0xFF) +
          alu(imm(0x1F3, 62, 0, 0), 1))
    check("link-return", pair(0x82000002, 0xF4B00000) + pair(0x80000003, 0xF4B00000)
          + pair(0, 0xF4B00000))
    check("memory", pair(NOP, 0x20000000 | rr(0x44, 28, 1, 63)) +
          pair(NOP, 0xA0000000 | rr(0x50, 2, 20, 63)), regs={1: 0xDEADBEEF},
          ram=(0, bytes(4)))
    check("unknown", alu(0x1FF00000))
    check("unknown-slot", pair(0xFFFFFFFF, imm(0x103, 0, 63, 1) | 0xC0000000))
    check("unaligned", pair(NOP, 0xA0000000 | rr(0x50, 1, 4, 0)), regs={0: 1})
    check("overlap", alu(imm(0x103, 0, 63, 1), imm(0x103, 0, 63, 2)))
    check("unseeded", alu(imm(0x103, 0, 1, 7)))
    check("unmapped", pair(NOP, 0xA0000000 | rr(0x44, 28, 63, 63)))
    check("unsupported-csr", alu(NOP, 0x5600F603))
    check("budget", pair(0x80000000, 0xF4B00000), budget=5)
    check("prior-flags", alu(rr(0x170, 62, 0, 0)) +
          pair(0xA8000003, 0xE0000000 | imm(0x173, 62, 0, 1)) +
          alu(0x1FF00000), regs={0: 2})
    check("truncated", pair(0, NOP))
    # Exercise the actual gate-2 emitter. Trace each complete microprogram
    # in QEMU before the Python backend publishes the corresponding result.
    guest = struct.pack("<7I", 0x00300093, 0x00110133, 0xFFF08093, 0xFE009CE3,
                        0x04000093, 0x0020A023, 0x0010A183)
    state = State(bytearray(guest).ljust(128, b"\0"))
    execute = Program.execute
    launches = 0

    def differential(program, registers, histogram, trace, *, data=None, budget=None):
        nonlocal launches
        launches += 1
        program.finalize(0)
        check(f"rv32-{launches:02d}", bytes(program.code), regs=registers,
              ram=(0, bytes(data) if data is not None else b""),
              budget=budget or 4096)
        return execute(program, registers, histogram, trace, data=data, budget=budget)

    with patch.object(Program, "execute", differential):
        result = run_guest(state, Native(), budget=20)
    if (result.trap != ("load-misaligned", 65) or state.retired != 12
            or state.ram[64:68] != bytes.fromhex("06000000") or launches != 14):
        raise AssertionError(("RV32I differential run", launches, result))

    if evidence:
        flash = baseline(evidence)
        code = flash[0x722CC:0x7232C]
        for start, end, dst in ((0x73A6C, 0x74298, 0x519C4), (0x7429C, 0x79168, 0x521F4)):
            for bad in (False, True):
                source = bytearray(flash[start:end + 4])
                source[0] ^= int(bad)
                src = 0xFFF80000 + start
                name = f"sony-{start:x}" + ("-bad" if bad else "")
                result = check(name, code, start=0x50678, stop=0x506C0 if bad else 0x506D8,
                               regs={40: src, 41: src + len(source) - 4, 42: dst},
                               rom=(src, bytes(source)), ram=(dst, bytes(end - start)))
                if result["stop"] != "boundary" or bytes.fromhex(result["ram"]) != source[:-4]:
                    raise AssertionError(name)
        check("sony-cms-entry", flash_payload(flash), start=0x11ADD0)
        from tm5_boot import Board, compressor_case
        cms = Board(flash).cms
        for msg in (b"", b"abc", bytes(range(55))):
            # Native caller in front of the captured function supplies s58.
            code = pair(0x82000000 | (0xAE420 >> 3), 0xF4B00000)
            code += bytes(8) + cms[0xAE420 - 0x8E000:0xAE690 - 0x8E000]
            result = check(f"sony-sha1-{len(msg)}", code, start=0xAE410,
                           stop=0xAE418, regs={40: 0x60000, 41: 0x60020},
                           ram=(0x60000, compressor_case(msg)))
            words = struct.unpack_from("<5I", bytes.fromhex(result["ram"]))
            if struct.pack(">5I", *words) != hashlib.sha1(msg).digest():
                raise AssertionError("native SHA-1 digest")
        from tm5_sony import NATIVE_CONFIG, image, native_config, run as sony
        raw = image(evidence)
        binary.write_bytes(raw)
        from boot_sony import VGABIOS_SHA256, disk
        bios_dir = qemu.resolve().parents[1] / "pc-bios"
        vga_rom = (bios_dir / "vgabios-stdvga.bin").read_bytes()
        if hashlib.sha256(vga_rom).hexdigest() != VGABIOS_SHA256:
            raise AssertionError("VGA option ROM")
        drive = Path(scratch) / "test.raw"
        with drive.open("wb") as output:
            output.write(disk(True))
            output.truncate(32 << 20)
        # Compare both models immediately after Phoenix POST 60. Further
        # device tests use QEMU's real IDE/PIC path and boot_tm5.py.
        budget = 295_000_000
        sony_cmd = [qemu, "-M", f"vaio-c1msx,bundle-limit={budget}", "-accel", "tcg", "-nodefaults",
                    "-nographic", "-L", str(bios_dir), "-bios", str(binary),
                    "-drive", f"file={drive},format=raw,if=ide,index=0,snapshot=on"]
        for profile in ("", "40190188:001d0000:02180b5e:002d0d6b:12345678:9abcdef0"):
            config = native_config(profile) if profile else NATIVE_CONFIG
            events, expected = sony(raw, config=config, vga_rom=vga_rom, budget=budget)
            if expected["stop"] != "budget" or expected["bundles"] != budget:
                raise AssertionError(("premature stop", expected["stop"], hex(expected["pc"])))
            # Transmeta-observe hardware record, CPUID 80860001h and 80860002h.
            # Both initial profiles converge before CMS rebuilds the table.
            tm = struct.pack("<8I", 0x543, 0x01040100, 867, 0x4e, 0, 0x04030009, 197, 0)
            bounds = struct.pack("<4I", 0x262000, 0xeff000, 0x2ec000, 0xeff000)
            if expected["cpuid_tm"] != tm.hex() or expected["arena"] != bounds.hex():
                raise AssertionError(("warm restart", expected["cpuid_tm"], expected["arena"]))
            previous = -1
            restart = ("out 001162d0 0090 31", "fixture rom-flags 00258c60 32 20 28",
                       "out 000b38c8 0090 86")
            for event in (*restart,
                          "fetch 0010b5b0 000e076e 1 00000066",
                          "fetch 0010b5b0 000e0770 1 00000066",
                          "pci-read 000a48e8 800088b4 00000e00",
                          "out 0008f720 8043 a1", "out 0008f720 8047 02",
                          "out 0008f720 8042 ff", "publish 000e8410 00efd000",
                          "native 00efd3e0 00efd3e8", "out 0008f720 8040 10", *restart,
                          "guest-store 000f63a0 00000000 4 c3c3c3c3",
                          "guest-store 000f63a0 02000000 4 a5125243",
                          "guest-store 000f63a0 08000000 4 a5094352",
                          "guest-store 000f63a0 20000000 4 550153aa",
                          *restart, *restart, "out 0008f720 0080 cb", "out 0008f720 0080 2a",
                          "guest-store 00105d30 00000000 4 00000000",
                          "guest-store 00105d30 0009fffc 4 00000000",
                          "guest-store 00105d30 00100000 4 00000000",
                          "guest-store 00105d30 003ffffc 4 00000000",
                          *("out 0008f720 0080 " + code for code in ("2c", "2e", "0a", "3a", "2f", "38")),
                          "guest-store 00101bb0 00012c30 4 35ba2f93",
                          "guest-store 00101bb0 000187bc 4 15ec0000",
                          "fetch 0010b5b0 00017cba 1 000000e8",
                          "fetch 0010b5b0 000158af 1 000000c3",
                          "guest-store 00105d30 000c0000 4 ffffffff",
                          "guest-store 00105d30 000efffc 4 ffffffff",
                          "guest-store 00103040 00070420 1 0000001e",
                          "guest-store 00103040 000f2c30 1 00000093",
                          "guest-store 00103040 000f87bc 1 00000000",
                          "native 00efd2d0 001c0850",
                          "fetch 0010b5b0 00070420 1 0000001e",
                          "fetch 0010b5b0 00070837 1 00000087",
                          "fetch 0010b5b0 000706a0 1 000000ac",
                          "native 00efda90 001789d8",
                          "fetch 0010b5b0 000705cb 1 0000009d",
                          "fetch 0010b5b0 0001397c 1 000000c3",
                          "guest-store 00105940 00070d90 4 061e6066",
                          "guest-store 00105940 000e54b0 4 86b866f9",
                          "guest-store 00105940 0004f350 4 9a525066",
                          "fetch 0010b5b0 00017e4f 1 000000b0",
                          # Reference memory at the same guest PC on the upstream i386 target.
                          "module 000f87be 00007842 90c71d47e959ae57b0bdbccc8fce81aed3d88fac84e12fa0a1cb0a5912b8b482",
                          "module 00070d90 0000b270 92a9c85468152b8f57ea87cbe4ce101bd280a9cdb87bfe0a75a4f3c38a079df6",
                          "module 000e54b0 0000d780 458739a7cd5c607ba93d250d0aab5aa3b192c9bf160a313a0cd8f93239486560",
                          "module 0004f350 00007cb0 14e074d2223447b93d000a527da0af7ac1c75b04fbc57f0bd8f9045a2dd472bc",
                          "fetch 0010b5b0 000f9101 1 00000053",
                          "out 0008f5d0 0064 a7", "in 0008ea60 0064 18",
                          "out 0008f5d0 0064 ad", "in 0008ecb0 0064 18",
                          "in 0008ea60 0060 00", "out 0008f5d0 0064 be",
                          "out 0008f5d0 0060 88",
                          *(item for value in [0x20] * 7 + [0] for item in
                            ("in 0008ea60 0064 19", f"in 0008ea60 0060 {value:02x}")),
                          "fetch 0010b5b0 00017d36 1 00000088",
                          "guest-store 000f5e60 000fffff 1 00000033",
                          "fetch 0010b5b0 000f39bc 1 0000000f",
                          "guest-store 000f6010 000f9bbd 2 00000001",
                          "guest-store 000fbcc0 000f9bb9 4 00ffffff",
                          *("guest-store 000f6260 000f9bb9 4 " + mask for mask in
                            ("00f3ffff", "00c3ffff", "0003ffff")),
                          *("out 0008f720 0080 " + code for code in ("d5", "01", "20", "29")),
                          "fetch 0010b5b0 000f9af3 1 00000080",
                          "fetch 0010b5b0 000ff071 1 000000d1",
                          "out 0008f5d0 0072 02", "in 0008ea60 0073 ff",
                          "fetch 0010b5b0 000f9b3c 1 0000008b",
                          "fetch 0010b5b0 000f41bb 1 000000f7",
                          *("out 0008f720 0080 " + code for code in ("33", "2b", "c1", "3b", "09")),
                          "out 0008f5d0 0070 8a", "out 0008f5d0 0071 26",
                          "in 0008ea60 0071 0a 26", "in 0008ea60 0071 04 01",
                          "in 0008ea60 0071 00 48", "in 0008ea60 0071 02 15",
                          "in 0008ecb0 0080 ff",
                          *("out 0008f720 0080 " + code for code in ("ce", "3a", "0b", "d1", "0f")),
                          "pci-read 000a48e8 80008004 00000000",
                          "pci-write 000a4ad0 80008050 02",
                          "out 0008f720 0080 10", "out 0008f720 0080 14",
                          "out 0008f5d0 0064 aa", "out 0008f720 0080 1a",
                          "out 0008f5d0 0008 00", "out 0008f5d0 00d6 c0",
                          "out 0008f720 0080 1c", "out 0008f5d0 0020 11",
                          "out 0008f5d0 00a0 11", "out 0008f5d0 00f1 00",
                          "out 0008f720 0080 22", "in 0008ecb0 0064 1d",
                          "in 0008ea60 0060 55", "out 0008f5d0 0064 60",
                          "out 0008f5d0 0060 55", "out 0008f720 0080 c8",
                          "out 0008f720 0080 32",
                          *("fetch 0010b5b0 000" + pc + " 1 0000000f"
                            for pc in ("741ff", "74221", "74233", "7423b")),
                          "out 0008f720 0080 67", "out 0008f720 0080 69",
                          "out 0008f5d0 0064 be", "out 0008f5d0 0060 8c",
                          "out 0008f5d0 0064 ff", "in 0008ea60 0060 55",
                          "out 0008f5d0 0064 b2",
                          "out 0008f720 8003 00", "out 0008f720 8021 00",
                          "out 0008f5d0 00b1 00", "smi 00109b50 000f70c5 001c0038",
                          "guest-store 000a8b00 0003fff0 4 000070c5",
                          "guest-store 000a8b40 0003fff4 4 00000046",
                          "fetch 0010b5b0 00038000 1 000000ea",
                          "guest-store 000f63f0 0003fef8 4 000a0000",
                          "guest-store 000f5d60 0003fff4 1 00000042",
                          "fetch 0010b5b0 000f70c5 1 0000007a",
                          "out 0008f5d0 00b1 01", "smi 00109b50 000f70c5 001c0038",
                          "fetch 0010b5b0 000a8000 1 000000ea",
                          "fetch 0010b5b0 000f70c5 1 0000007a",
                          "out 0008f720 0080 6b", "out 0008f720 0080 3c",
                          "fetch 0010b5b0 000f2c9e 1 000000db",
                          *("out 0008f720 0080 " + code for code in ("3d", "42", "46", "45", "47", "49")),
                          "pci-read 000a48e8 80004848 000000ff", "pci-write 000a4ad0 80004848 ff",
                          "pci-read 000a48e8 80003808 06010000",
                          "pci-read 000a48e8 80006008 03000002",
                          "pci-read 000a48e8 80008008 0101a0c4",
                          "pci-read 000a48e8 80008800 000010b9",
                          "pci-read 000a48e8 8000f800 0000ffff",
                          "trap 000a2760 00eea098 0011a8a0 30",
                          "pci-read 000a48e8 80006000 11111234",
                          "pci-write 000a4ad0 80006010 08",
                          "pci-read 000a48e8 80008000 522910b9",
                          "pci-write 000a4ad0 80008020 01", "pci-write 000a4ad0 80008021 14",
                          "out 0008f5d0 0060 ec", "in 0008ea60 0060 fe",
                          "out 0008f720 0279 6a", "in 0008ecb0 020b ff", "in 0008ecb0 020f ff",
                          "in 0008ecb0 03f8 ff", "in 0008ecb0 0378 ff", "in 0008ecb0 03f4 ff",
                          "in 0008ecb0 01f7 50", "in 0008ecb0 0177 00",
                          "fetch 000f5f20 000c8000 2 00000000", "fetch 000f5f20 000c0000 2 00000000",
                          "pci-read 000a48e8 80008020 fffffff1", "pci-read 000a48e8 80006030 ffff0001",
                          "fetch 000f5f20 fea00000 2 0000aa55", "fetch 000f61e0 fea0987c 4 52494350",
                          "fetch 000f61e0 fea09880 4 11111234", "fetch 00105920 fea00000 4 e94daa55",
                          "fetch 00105920 fea099fc 4 00000000",
                          *("out 0008f720 0080 " + code for code in ("c6", "c5", "48", "4a")),
                          "in 0008ecb0 03d5 ff", "in 0008ecb0 03b5 55"):
                previous = events.index(event, previous + 1)
            key = bytearray(2)
            value = 0x6A
            for _ in range(32):
                key.append(value)
                value = value >> 1 | (((value ^ (value >> 1)) & 1) << 7)
            stream = bytes(int(e.split()[3], 16) for e in events if e.startswith("out 0008f720 0279 "))
            if not stream.startswith(key + b"\x02\x02" + key):
                raise AssertionError("ISA Plug and Play initiation key")
            copied = b"".join(int(e.split()[4], 16).to_bytes(4, "little")
                              for e in events if e.startswith("fetch 00105920 fea0"))
            if copied != vga_rom:
                raise AssertionError("VGA ROM readback")
            for event in ("out 00097ef0 01cf b0c0", "in 00097960 01cf b0c0", "out 0008f720 0080 d3",
                          "out 00097ef0 01cf 10", "out 00097ef0 01cf 280", "out 00097ef0 01cf 1e0",
                          "out 00097ef0 01cf 01"):
                previous = events.index(event, previous + 1)
            for bank in range(10):
                for event in ("out 00097ef0 01ce 05", f"out 00097ef0 01cf {bank:02x}",
                              "out 00097ef0 01ce 05", f"in 00097960 01cf {bank:02x}"):
                    previous = events.index(event, previous + 1)
            for event in ("out 0008f720 0080 52", "out 0008f5d0 0060 ff", "in 0008ea60 0060 fa",
                          "out 0008f5d0 0021 fd", "fetch 0010b5b0 00073ce2 1 00000051",
                          "intr 0010b580 00073ce3 001c0038", "inta 000b6370 09",
                          "fetch 0008f1c8 00000024 2 00002d5c", "fetch 0008f1d0 00000026 2 0000f000",
                          "out 0008f5d0 0080 d2", "in 0008ecb0 0020 02", "out 0008f5d0 0020 20",
                          "guest-store 000f5e60 0000046b 1 00000002", "fetch 0010b5b0 00073ce3 1 000000b7",
                          "in 0008ea60 0060 aa", "out 0008f720 0080 54", "out 0008f720 0080 9d",
                          "smi 00109b50 000f70c5 001c0038",
                          "guest-store 000a8ac0 000affd0 4 33f50001",
                          "guest-store 000a8b00 000afff0 4 000070c5",
                          "guest-store 000a8b40 000afff4 4 00000046",
                          "fetch 0010b5b0 000a8000 1 000000ea", "out 0008f720 0080 60"):
                previous = events.index(event, previous + 1)
            if [e for e in events if e.startswith("fixture tom ")] != [
                    f"fixture tom {a:08x} 08f0 0700" for a in (0x221DEA, 0x221DEB) * 2]:
                raise AssertionError("PCI top-of-memory fixture")
            # Later option-ROM initialization uses the decompressor again.
            # Scope these exact counts and byte copies to the boot modules.
            boot = events[:events.index("fetch 0010b5b0 00017e4f 1 000000b0")]
            if (boot.count("fetch 0010b5b0 00070420 1 0000001e") != 4 or
                    boot.count("fetch 0010b5b0 0001397c 1 000000c3") != 4):
                raise AssertionError("Phoenix decompressor calls")
            decomp = bytes(int(e.split()[4], 16) for e in boot
                           if e.startswith("guest-store 00103040 ") and
                           0x70420 <= int(e.split()[2], 16) < 0x70850)
            if decomp != raw[0x1ffbc0:0x1ffff0]:
                raise AssertionError("Phoenix decompressor relocation")
            copy = b"".join(int(e.split()[4], 16).to_bytes(4, "little") for e in boot
                            if e.startswith("guest-store 00101bb0 "))
            del boot
            if copy != raw[0x1f2c30:0x1f87c0]:
                raise AssertionError("REP MOVSD did not copy Phoenix boot block")
            early = events[:events.index("out 0008f5d0 0064 a7")]
            if (early.count("out 0008f720 8043 a1") != 3 or
                    early.count("in 0008ecb0 8040 10") != 3 * 512 + 1):
                raise AssertionError("SMBus retry trace")
            cmd = sony_cmd.copy()
            if profile:
                cmd[2] += ",native-config=" + profile
            proc = subprocess.run(cmd, capture_output=True, timeout=480, text=True)
            actual = json.loads(proc.stdout) if proc.stdout else {}
            observed = proc.stderr.splitlines()
            if proc.returncode != 2 or observed != events or actual != expected:
                mismatch = next((i for i, (a, b) in enumerate(zip(observed, events)) if a != b),
                                min(len(observed), len(events)))
                diffs = {k: (str(actual.get(k))[:100], str(expected.get(k))[:100])
                         for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)}
                raise AssertionError((cmd[2], proc.returncode, mismatch,
                                      observed[mismatch:mismatch + 3], events[mismatch:mismatch + 3], diffs))
            print(f'{cmd[2]} {expected["bundles"]} bundles {expected["stop"]} '
                  f'pc={expected["pc"]:#x} path={expected["path"]}')
            passed.append(cmd[2])
        cmd = sony_cmd.copy()
        cmd[2] += ",native-config=40190188:000e0000:04381adx"
        proc = subprocess.run(cmd, capture_output=True, timeout=10, text=True)
        if proc.returncode != 1 or "expects eight hex digits" not in proc.stderr:
            raise AssertionError("invalid mode word accepted")
        binary.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        proc = subprocess.run(sony_cmd, capture_output=True, timeout=10, text=True)
        if proc.returncode != 1 or "unrecognized Sony flash image" not in proc.stderr:
            raise AssertionError("changed Sony flash accepted")
    print(f"{len(passed)} differential cases passed")


def flash_payload(flash):
    from cms_flash_inspect import NORMAL_START, envelope_at
    cms = envelope_at(flash, NORMAL_START, "normal")[1]
    return cms[0x8CDD0:0x8CDE0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qemu", type=Path)
    parser.add_argument("--evidence", type=Path, default=os.environ.get("VAIO_CMS_EVIDENCE"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.qemu.parent) as scratch:
        run(args.qemu, scratch, args.evidence)
