#!/usr/bin/env python3
"""Offline + end-to-end cold-reset qemu-system-tm5 tests for the Stage-1 CMS Mod Loader."""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from cms_flash_inspect import NORMAL_START, decompress_envelope, u32
from cms_flash_plan import (
    EXPECTED_NORMAL_PAYLOAD_SHA256,
    FULL_FLASH_BYTES,
    NORMAL_SECTORS,
    NORMAL_SLOT_BYTES,
    NORMAL_SLOT_END,
    build_plan,
)
from cms_mod_loader import (
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_VERSION,
    ERR_BAD_CHECKSUM,
    MSR_STAGE1_ID,
    MSR_STAGE1_LOAD,
    STAGE1_CODE_BASE,
    STAGE1_CODE_LIMIT,
    STAGE1_MAGIC_EAX,
    STAGE1_VERSION_EDX,
    STAGE2_FLAG_CALL,
    STAGE2_HEADER_BYTES,
    TM5Asm,
    build_modded_flash,
    build_stage2_descriptor,
    evidence_paths,
)

DEFAULT_QEMU = Path(
    os.environ.get("QEMU_TM5", str(Path(__file__).resolve().parents[1] / "qemu" / "build" / "qemu-system-tm5"))
)

STAGE2_DEST_ADDR = 0x00E00000
STAGE2_ARG0 = 0x12345678
STAGE2_ARG1 = 0x0000BEEF
STAGE2_PROOF_WORD = 0xCAFEBABE
STAGE2_EXPECT_EAX = ((STAGE2_ARG0 ^ 0xA5A55A5A) + STAGE2_ARG1) & 0xFFFFFFFF  # 0xB791CB11
STAGE2_EXPECT_EDX = ((STAGE2_ARG0 + STAGE2_ARG1) ^ 0x13572468) & 0xFFFFFFFF  # 0x0162310F


def build_stage2_demo_payload(dest_addr: int = STAGE2_DEST_ADDR) -> bytes:
    """Build a small native TM5 VLIW Stage-2 payload.

    Inputs from Stage-1:
      r40 = arg0, r41 = arg1, r42 = dest_cms_addr, r43 = guest_phys_addr, r44 = flags
    Actions:
      1. Emits "S2!" directly over COM1 (I/O port 0x3f8) from native TM5 code.
      2. Writes STAGE2_PROOF_WORD (0xCAFEBABE) to guest physical RAM [guest_phys_addr + 0x20].
      3. Returns r40 = (arg0 ^ 0xA5A55A5A) + arg1 (-> x86 EAX)
         and     r41 = (arg0 + arg1) ^ 0x13572468 (-> x86 EDX).
    """
    a = TM5Asm(commit_default=True)
    # Use r34..r39 as scratch; preserve r40..r43 until consumed.
    a.movl(34, 0x03F8)
    for ch in b"S2!":
        a.movl(35, ch)
        a.out8(34, 35)

    # Write 0xCAFEBABE into guest RAM [r43 + 0x20] via space 40 (CMS guest store)
    a.addi(36, 43, 0x20)
    a.movl(37, STAGE2_PROOF_WORD)
    a.st32_guest(36, 37)

    # r38 = (arg0 ^ 0xA5A55A5A) + arg1
    a.movl(35, 0xA5A55A5A)
    a.xor(38, 40, 35)
    a.add(38, 38, 41)

    # r39 = (arg0 + arg1) ^ 0x13572468
    a.add(39, 40, 41)
    a.movl(35, 0x13572468)
    a.xor(39, 39, 35)

    # Return values in r40 (-> EAX) and r41 (-> EDX)
    a.mov(40, 38)
    a.mov(41, 39)
    a.ret()

    code, _ = a.finalize(dest_addr)
    return code


class _X86_16:
    """Tiny 16-bit real-mode x86 assembler for the MBR test harness."""

    def __init__(self, org: int = 0x7C00):
        self.org = org
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, int]] = []  # (offset, label, kind: 1=rel8, 2=abs16)

    def here(self) -> int:
        return self.org + len(self.buf)

    def label(self, name: str) -> None:
        self.labels[name] = self.here()

    def emit(self, data: bytes) -> None:
        self.buf.extend(data)

    def mov_si_label(self, name: str) -> None:
        self.emit(b"\xBE")
        self.fixups.append((len(self.buf), name, 2))
        self.emit(b"\x00\x00")

    def call_label(self, name: str) -> None:
        self.emit(b"\xE8")
        self.fixups.append((len(self.buf), name, 3))  # rel16
        self.emit(b"\x00\x00")

    def jne(self, name: str) -> None:
        self.emit(b"\x75")
        self.fixups.append((len(self.buf), name, 1))
        self.emit(b"\x00")

    def jmp(self, name: str) -> None:
        self.emit(b"\xEB")
        self.fixups.append((len(self.buf), name, 1))
        self.emit(b"\x00")

    def mov_ecx_imm32(self, val: int) -> None:
        self.emit(b"\x66\xB9" + struct.pack("<I", val & 0xFFFFFFFF))

    def mov_eax_imm32(self, val: int) -> None:
        self.emit(b"\x66\xB8" + struct.pack("<I", val & 0xFFFFFFFF))

    def mov_edx_imm32(self, val: int) -> None:
        self.emit(b"\x66\xBA" + struct.pack("<I", val & 0xFFFFFFFF))

    def cmp_eax_imm32(self, val: int) -> None:
        self.emit(b"\x66\x3D" + struct.pack("<I", val & 0xFFFFFFFF))

    def cmp_edx_imm32(self, val: int) -> None:
        self.emit(b"\x66\x81\xFA" + struct.pack("<I", val & 0xFFFFFFFF))

    def finalize(self) -> bytes:
        for off, name, kind in self.fixups:
            target = self.labels[name]
            if kind == 1:  # rel8
                rel = target - (self.org + off + 1)
                if not -128 <= rel <= 127:
                    raise ValueError(f"rel8 branch to {name} out of range: {rel}")
                self.buf[off] = rel & 0xFF
            elif kind == 2:  # abs16
                struct.pack_into("<H", self.buf, off, target & 0xFFFF)
            elif kind == 3:  # rel16
                rel = target - (self.org + off + 2)
                struct.pack_into("<h", self.buf, off, rel)
        return bytes(self.buf)


def build_test_mbr() -> bytes:
    """Build a self-contained 512-byte x86 MBR that proves Stage-1 RDMSR + Stage-2 WRMSR."""
    desc_src_off = 0x100
    desc_dst_addr = 0x8000
    stage2_code = build_stage2_demo_payload(STAGE2_DEST_ADDR)
    desc_blob = build_stage2_descriptor(
        stage2_code,
        dest_cms_addr=STAGE2_DEST_ADDR,
        entry_offset=0,
        flags=STAGE2_FLAG_CALL,
        arg0=STAGE2_ARG0,
        arg1=STAGE2_ARG1,
    )
    if desc_src_off + len(desc_blob) > 510:
        raise ValueError(
            f"Stage-2 descriptor+payload ({len(desc_blob)} B) does not fit in 512-byte MBR"
        )

    x = _X86_16(0x7C00)
    # cli; cld; xor ax, ax; mov ds, ax; mov es, ax; mov ss, ax; mov sp, 0x7c00
    x.emit(b"\xFA\xFC\x31\xC0\x8E\xD8\x8E\xC0\x8E\xD0\xBC\x00\x7C")

    # Copy Stage-2 descriptor+payload from 0x7d00 -> 0x8000 (clean data page, avoids SMC)
    # mov si, 0x7d00; mov di, 0x8000; mov cx, len(desc_blob); rep movsb
    x.emit(b"\xBE" + struct.pack("<H", 0x7C00 + desc_src_off))
    x.emit(b"\xBF" + struct.pack("<H", desc_dst_addr))
    x.emit(b"\xB9" + struct.pack("<H", len(desc_blob)))
    x.emit(b"\xF3\xA4")

    # --- Test 1: RDMSR 0x8086C0DE ---
    x.mov_ecx_imm32(MSR_STAGE1_ID)
    x.emit(b"\x0F\x32")  # rdmsr
    x.cmp_eax_imm32(STAGE1_MAGIC_EAX)
    x.jne("fail")
    x.cmp_edx_imm32(STAGE1_VERSION_EDX)
    x.jne("fail")
    x.mov_si_label("msg_s1")
    x.call_label("puts")

    # --- Test 2: WRMSR 0x8086C0DF with corrupted checksum -> ERR_BAD_CHECKSUM ---
    # xor dword ptr [0x8014], 1
    x.emit(b"\x66\x83\x36" + struct.pack("<H", desc_dst_addr + 0x14) + b"\x01")
    x.mov_ecx_imm32(MSR_STAGE1_LOAD)
    x.mov_eax_imm32(desc_dst_addr)
    x.mov_edx_imm32(0)
    x.emit(b"\x0F\x30")  # wrmsr
    x.cmp_eax_imm32(ERR_BAD_CHECKSUM)
    x.jne("fail")
    # Restore checksum: xor dword ptr [0x8014], 1
    x.emit(b"\x66\x83\x36" + struct.pack("<H", desc_dst_addr + 0x14) + b"\x01")
    x.mov_si_label("msg_ck")
    x.call_label("puts")

    # --- Test 3: WRMSR 0x8086C0DF with valid Stage-2 native TM5 payload ---
    x.mov_ecx_imm32(MSR_STAGE1_LOAD)
    x.mov_eax_imm32(desc_dst_addr)
    x.mov_edx_imm32(0)
    x.emit(b"\x0F\x30")  # wrmsr -> Stage-2 prints "S2!" over COM1, computes EAX:EDX, writes [0x8020]
    x.cmp_eax_imm32(STAGE2_EXPECT_EAX)
    x.jne("fail")
    x.cmp_edx_imm32(STAGE2_EXPECT_EDX)
    x.jne("fail")
    # Verify guest RAM writeback: cmp dword ptr [0x8020], STAGE2_PROOF_WORD
    x.emit(
        b"\x66\x81\x3E"
        + struct.pack("<H", desc_dst_addr + 0x20)
        + struct.pack("<I", STAGE2_PROOF_WORD)
    )
    x.jne("fail")

    x.mov_si_label("msg_s2")
    x.call_label("puts")
    # Clean exit via isa-debug-exit port 0xf4 (al=0 -> exit status 1)
    # xor al, al; out 0xf4, al; hlt; jmp $
    x.emit(b"\x30\xC0\xE6\xF4\xF4\xEB\xFD")

    x.label("fail")
    x.mov_si_label("msg_fail")
    x.call_label("puts")
    # Fail exit via isa-debug-exit port 0xf4 (al=1 -> exit status 3)
    x.emit(b"\xB0\x01\xE6\xF4\xF4\xEB\xFD")

    # puts(ds:si): emit NUL-terminated string to COM1 (0x3f8)
    x.label("puts")
    x.emit(b"\xBA\xF8\x03")  # mov dx, 0x3f8
    x.label("puts_loop")
    x.emit(b"\xAC")          # lodsb
    x.emit(b"\x84\xC0")      # test al, al
    x.emit(b"\x74\x03")      # jz puts_done (+3 bytes: EE EB F8)
    x.emit(b"\xEE")          # out dx, al
    x.jmp("puts_loop")
    x.label("puts_done")
    x.emit(b"\xC3")          # ret

    x.label("msg_s1")
    x.emit(b"STAGE1 OK TM5M\r\n\0")
    x.label("msg_ck")
    x.emit(b"CKSUM ERR OK\r\n\0")
    x.label("msg_s2")
    x.emit(b" STAGE2 OK\r\n\0")
    x.label("msg_fail")
    x.emit(b"MODTEST FAIL\r\n\0")

    code = x.finalize()
    if len(code) > desc_src_off:
        raise ValueError(f"MBR code ({len(code)} B) overlaps descriptor offset {desc_src_off:#x}")

    mbr = bytearray(512)
    mbr[: len(code)] = code
    mbr[desc_src_off : desc_src_off + len(desc_blob)] = desc_blob
    mbr[510:512] = b"\x55\xAA"
    return bytes(mbr)


def run_cold_reset_e2e(
    *,
    qemu: Path = DEFAULT_QEMU,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    timeout_s: float = 180.0,
) -> dict[str, object]:
    """Run full cold-reset (0x03FF0000) boot through modded CMS + PhoenixBIOS -> MBR -> Stage-2."""
    modded_flash, container, build_report = build_modded_flash(evidence_dir)
    mbr = build_test_mbr()

    with tempfile.TemporaryDirectory(prefix="cms-mod-test-") as tmpdir:
        td = Path(tmpdir)
        rom_path = td / "sony-mod1.rom"
        disk_path = td / "mbr-test.raw"
        serial_path = td / "serial.log"
        qerr_path = td / "qemu.stderr"

        rom_path.write_bytes(modded_flash)
        # 1 MiB raw disk image with our 512-byte MBR at LBA 0
        with disk_path.open("wb") as fp:
            fp.write(mbr)
            fp.truncate(1 << 20)

        mopt = (
            "vaio-c1msx,cold-reset=on,stock-flash-check=off,"
            "send-f1=on,trace=off,strict=off,bundle-limit=0"
        )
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
        with qerr_path.open("wb") as ferr:
            proc = subprocess.Popen(
                cmd,
                cwd=td,
                stdout=subprocess.DEVNULL,
                stderr=ferr,
            )
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                serial_text = serial_path.read_text(errors="replace") if serial_path.exists() else ""
                stderr_text = qerr_path.read_text(errors="replace") if qerr_path.exists() else ""
                raise AssertionError(
                    f"qemu-system-tm5 timed out after {timeout_s:.1f}s\n"
                    f"serial={serial_text!r}\nstderr={stderr_text!r}"
                )
        elapsed = time.monotonic() - t0
        serial_text = serial_path.read_text(errors="replace") if serial_path.exists() else ""
        stderr_text = qerr_path.read_text(errors="replace") if qerr_path.exists() else ""

    return {
        "returncode": rc,
        "elapsed_s": round(elapsed, 2),
        "serial": serial_text,
        "stderr": stderr_text,
        "build_report": build_report,
        "stage2_bytes": len(build_stage2_demo_payload()),
    }


class TestCmsModLoader(unittest.TestCase):
    def test_stage1_build_and_flash_plan_invariants(self) -> None:
        if not DEFAULT_EVIDENCE_DIR.exists():
            self.skipTest(f"VAIO_CMS_EVIDENCE directory not found at {DEFAULT_EVIDENCE_DIR}")
        modded_flash, container, report = build_modded_flash(DEFAULT_EVIDENCE_DIR)
        self.assertEqual(len(modded_flash), FULL_FLASH_BYTES)
        self.assertLessEqual(len(container), NORMAL_SLOT_BYTES)

        # Verify container envelope and decompressed payload length
        payload, details = decompress_envelope(container, "mod1")
        self.assertEqual(details["header_bytes"], 0x70)
        self.assertEqual(details["trailing_bytes"], 0)
        self.assertEqual(details["version"], DEFAULT_VERSION)
        self.assertEqual(len(payload), 1165345)
        self.assertNotEqual(hashlib.sha256(payload).hexdigest(), EXPECTED_NORMAL_PAYLOAD_SHA256)

        # Verify Stage-1 code fits cleanly inside the dead GC_VERIFY string region
        self.assertLessEqual(
            report["container"]["stage1_bytes"],
            STAGE1_CODE_LIMIT - STAGE1_CODE_BASE,
        )

        # Verify cms_flash_plan sector isolation independently
        bank_paths, repeat_paths, bios_path, prot_path = evidence_paths(DEFAULT_EVIDENCE_DIR)
        with tempfile.NamedTemporaryFile(suffix=".cru") as tmp:
            tmp.write(container)
            tmp.flush()
            plan = build_plan(bank_paths, repeat_paths, bios_path, Path(tmp.name), prot_path)
        self.assertTrue(set(plan["changed_sectors"]).issubset(set(NORMAL_SECTORS)))
        self.assertTrue(all(v["equal"] for v in plan["protected"].values()))
        self.assertEqual(plan["hardware_writes_performed"], 0)

        # Verify stock flash byte-equality outside 0xc0000..0x140000
        stock_lower = b"".join(p.read_bytes() for p in bank_paths)
        stock_flash = stock_lower + bios_path.read_bytes()
        self.assertEqual(modded_flash[:NORMAL_START], stock_flash[:NORMAL_START])
        self.assertEqual(modded_flash[NORMAL_SLOT_END:], stock_flash[NORMAL_SLOT_END:])

    def test_cold_reset_qemu_stage1_and_stage2(self) -> None:
        if not DEFAULT_EVIDENCE_DIR.exists():
            self.skipTest(f"VAIO_CMS_EVIDENCE directory not found at {DEFAULT_EVIDENCE_DIR}")
        if not DEFAULT_QEMU.exists():
            self.skipTest(f"qemu-system-tm5 binary not found at {DEFAULT_QEMU}")
        res = run_cold_reset_e2e(qemu=DEFAULT_QEMU, evidence_dir=DEFAULT_EVIDENCE_DIR)
        serial = str(res["serial"])
        # isa-debug-exit with al=0 exits with status (0 << 1) | 1 = 1
        self.assertEqual(
            res["returncode"],
            1,
            f"unexpected QEMU exit {res['returncode']} serial={serial!r} stderr={res['stderr']!r}",
        )
        self.assertIn("STAGE1 OK TM5M", serial)
        self.assertIn("CKSUM ERR OK", serial)
        self.assertIn("S2! STAGE2 OK", serial)
        self.assertNotIn("MODTEST FAIL", serial)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2e-only", action="store_true", help="Run cold-reset E2E and print summary")
    parser.add_argument("--qemu", type=Path, default=DEFAULT_QEMU)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--timeout", type=float, default=180.0)
    args, remaining = parser.parse_known_args()
    if args.e2e_only:
        res = run_cold_reset_e2e(qemu=args.qemu, evidence_dir=args.evidence_dir, timeout_s=args.timeout)
        print(f"returncode={res['returncode']} elapsed={res['elapsed_s']}s")
        print(f"serial:\n{res['serial']}")
        if res["stderr"]:
            print(f"stderr:\n{res['stderr']}")
        ok = (
            res["returncode"] == 1
            and "STAGE1 OK TM5M" in str(res["serial"])
            and "CKSUM ERR OK" in str(res["serial"])
            and "S2! STAGE2 OK" in str(res["serial"])
        )
        return 0 if ok else 1
    sys.argv = [sys.argv[0]] + remaining
    unittest.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
