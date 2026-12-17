#!/usr/bin/env python3
"""Build zero-flash Multiboot1 ELF32 loaders for real Sony VAIO PCG-C1MSX TM5800.

Generates standalone 32-bit i586 Multiboot1 ELF32 binaries (bootable by GRUB2 on
real VAIO hardware with zero touches to Windows XP, partitions, or flash ROM):

  --mode probe      Read-only PCI 00:00.0:0x4c shrink + CMS_BASE detection + restore
  --mode vliw-hello Plants native TM5800 VLIW hello at CMS 0x057070 -> VGA + COM1
  --mode rv32       Plants Stage-2 Native TM5800 RV32GC+Sv32 CMS + RV32 Dross/Linux
                    and warm-resets straight into native RISC-V on the VAIO LCD!
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cms_mod_loader import (  # noqa: E402
    CC_B,
    CC_E,
    CC_NE,
    MASK32,
    MSR_STAGE1_ID,
    MSR_STAGE1_LOAD,
    RDMSR_HOOK_PC,
    STAGE1_CODE_BASE,
    STAGE2_FLAG_TAKEOVER,
    TM5Asm,
    WRMSR_HOOK_PC,
    build_stage1_code,
    build_stage2_descriptor,
)
from rv32_cms import RAM_BASE, build_fdt  # noqa: E402
from rv32_stage2_cms import (  # noqa: E402
    RV_RAM_OFF,
    RV_RAM_SIZE,
    STAGE2_CODE_BASE,
    build_rv32_stage2,
)
from test_rv32_stage2_cms import _flatten_elf32  # noqa: E402

WARM_RESUME_PAD_VA = 0x00057070
# Untouched low #p95 region (PA 0x07130200): inside the first 256 KiB (< 0x7FFF8)
# right next to proven 0x057070, with ZERO writes across Bank-0 ROM, Trampoline B, Stages 2/3/4!
WARM_HI_LADDER_VA = 0x00030200
# Persistent RAM breadcrumb array (PA 0x07100500..0x0710051F): right above warm-resume
# descriptor 0x000400..0x000444, untouched by Bank-0, Stage 1-4, AND CMS 4.3.0#7!
WARM_BREADCRUMB_VA = 0x00000500

LINKER_SCRIPT = """\
ENTRY(_start)
SECTIONS {
    . = 0x00100000;
    .text : ALIGN(4K) {
        KEEP(*(.multiboot))
        *(.text.entry)
        *(.text*)
    }
    .rodata : ALIGN(4K) {
        *(.rodata*)
    }
    .data : ALIGN(4K) {
        *(.data*)
    }
    .bss : ALIGN(4K) {
        *(COMMON)
        *(.bss*)
    }
}
"""


def build_vliw_hello_payload(
    base_va: int = WARM_RESUME_PAD_VA,
    hi_base_va: int = WARM_HI_LADDER_VA,
    *,
    hop_limit: int = 4,
) -> tuple[bytes, bytes]:
    """Build the 4-stage zero-flash VAIO Bank-0 ROM hook ladder (v19):

      Adds a 35-second ALi M7101 hardware watchdog (PCI 00:11.0 reg 0xCC = 0x02000063) +
      persistent RAM breadcrumbs at #p95 0x00030F00 (PA 0x07130F00) right inside P1 (0x59=0x8C),
      so any downstream Bank-0 hang auto-reboots back to Pass 2 / XP in 35s and reports the
      exact last hop reached — zero manual power cycles!

      - Payload 1 stub @ 0x057070 (8 B): BR 0x00030200 (fits cleanly in [0x057070, 0x0570C0))
      - Payload 1 body @ 0x00030200: BREAD[0]=0x11110001 -> arm 35s ALi M7101 WDT ->
        BREAD[1]=0x11110002 -> patch [0x050090] -> BR 0x00030400 -> BR 0x050040
      - Payload 2 @ 0x00030400: BREAD[2]=0x22220001 -> patch [0x050c08] -> BR 0x00030600 -> BR 0x0506f0
      - Payload 3 @ 0x00030600: compact 32B patch [0x0521a0] -> BR 0x00030800 (if hop_limit >= 3) -> BR 0x051a00
      - Payload 4 @ 0x00030800: BREAD[4]=0x44440001 -> patch [0x052730] -> BR 0x00030A00 -> BR 0x052240
      - Payload 5 @ 0x00030A00: BREAD[5]=0x55550001 -> fib(20)=6765 -> patches 64B CMS 0x001A8674 -> RET via sr58!

    Returns (p1_stub @ 0x057070, hi_blob @ 0x00030200).
    """
    p1_body_va = hi_base_va + 0x000
    p2_va = hi_base_va + 0x200
    p3_va = hi_base_va + 0x400
    p4_va = hi_base_va + 0x600
    p5_va = hi_base_va + 0x800

    def emit_bread(a: TM5Asm, slot: int, magic: int) -> None:
        a.movl(26, WARM_BREADCRUMB_VA + slot * 4, commit=True)
        a.movl(27, magic, commit=True)
        a.st32_cms_nm(26, 27, commit=True)
        a.fence(commit=True)

    def emit_out32_pci(a: TM5Asm, port: int, val: int, tag: str) -> None:
        # Bounded poll of sr8 (%pci_status) bit 3 (exact Bank-0 0x71d88 protocol), then CMS 4.3.0#7
        # split OUT32 pair: op=0x054 [port], val + op=0x05c [port+4], val (0x099540/0x099548, 0x15da78/0x15daa8) + FLUSHB!
        a.movl(29, 4096, commit=True)
        a.label(f"pci_wait_{tag}")
        a.rdcsr_sr8(28, commit=True)
        a.testi(28, 8, commit=True)
        a.br_cc(CC_NE, f"pci_go_{tag}", commit=True)
        a.addi(29, 29, -1, commit=True)
        a.cmpi(29, 0, commit=True)
        a.br_cc(CC_NE, f"pci_wait_{tag}", commit=True)
        a.label(f"pci_go_{tag}")
        a.movl(26, port, commit=True)
        a.movl(25, port + 4, commit=True)
        a.movl(27, val, commit=True)
        a.out32(26, 27, commit=True)
        a.out32_hi(25, 27, commit=True)
        a.fence(commit=True)

    def emit_out8_pci(a: TM5Asm, port: int, val: int, tag: str) -> None:
        # Exact Bank-0 Stage-1 OUT8 protocol (0x70650 / 0x71d88 / 0x74868): poll sr8 bit 3 + op=0x044 d=10 k=1 + FLUSHB
        a.movl(29, 4096, commit=True)
        a.label(f"pci8_wait_{tag}")
        a.rdcsr_sr8(28, commit=True)
        a.testi(28, 8, commit=True)
        a.br_cc(CC_NE, f"pci8_go_{tag}", commit=True)
        a.addi(29, 29, -1, commit=True)
        a.cmpi(29, 0, commit=True)
        a.br_cc(CC_NE, f"pci8_wait_{tag}", commit=True)
        a.label(f"pci8_go_{tag}")
        a.movl(26, port, commit=True)
        a.movl(27, val & 0xFF, commit=True)
        a.out8(26, 27, commit=True)
        a.fence(commit=True)

    def make_patch_hop(
        patch_addr: int,
        hook_target: int,
        resume_target: int,
        *,
        do_cache_sync: bool = True,
        compact_32b: bool = False,
        bread_slot: int | None = None,
        bread_magic: int = 0,
        arm_wdt: bool = False,
        wdt_byte: int | None = None,
        base_addr: int = 0,
    ) -> bytes:
        a = TM5Asm()
        if bread_slot is not None and not compact_32b:
            emit_bread(a, bread_slot, bread_magic)
        if arm_wdt:
            # Arm 35-second ALi M7101 (PCI 00:11.0 reg 0xCC = 0x02000063: reset + seconds + 35s)
            emit_out32_pci(a, 0x00000CF8, 0x800088CC, "cf8")
            emit_out32_pci(a, 0x00000CFC, 0x02000063, "cfc")
            emit_bread(a, 1, 0x11110002)
        if wdt_byte is not None and not compact_32b:
            # Update ALi M7101 00:11.0:CC byte 0 via Bank-0-proven OUT8 (assumes 0xCF8=0x800088CC):
            # simultaneously refreshes hardware WDT (~36-40s) AND stores exact hop breadcrumb!
            emit_out8_pci(a, 0x00000CFC, wdt_byte, f"wdt_{wdt_byte:02x}")
        a.movl(26, patch_addr, commit=True)
        a.movl(27, 0x80000000 | ((hook_target >> 3) & 0x7FFFFF), commit=True)
        a.st32_cms_nm(26, 27, commit=True)
        if not compact_32b:
            a.fence(commit=True)                 # FLUSHB (0x02C00003)
            if do_cache_sync:
                a.movl(26, patch_addr & ~63, commit=True)
                a.mtlr(26, commit=True)          # %link := 64B-aligned line
                a.flushc(26, commit=True)        # D-cache WB first 32B half
                a.addi(26, 26, 32, commit=True)
                a.flushc(26, commit=True)        # D-cache WB second 32B half
                a.inval(commit=True)             # INVAL (0x44800000): L1 I-cache invalidate line at %link!
                a.fence(commit=True)             # FLUSHB (0x02C00003) after FLUSHC+INVAL
        a.br_abs(resume_target, commit=True)
        code, _ = a.finalize(base_addr)
        if compact_32b:
            assert len(code) == 32, f"compact_32b hop must be exactly 32 bytes, got {len(code)}"
        return code

    def make_passthrough(resume_target: int) -> bytes:
        a = TM5Asm()
        a.br_abs(resume_target, commit=True)
        code, _ = a.finalize(0)
        return code

    p1 = make_passthrough(p1_body_va)  # 8 bytes @ 0x057070 -> BR 0x00030200

    hi_buf = bytearray(0x0E00)

    def place_hi(va: int, code: bytes) -> None:
        off = va - hi_base_va
        assert 0 <= off and off + len(code) <= len(hi_buf), f"payload @ 0x{va:x} out of range"
        hi_buf[off : off + len(code)] = code

    place_hi(
        p1_body_va,
        make_patch_hop(
            0x050090,
            p2_va,
            0x050040,
            do_cache_sync=True,
            bread_slot=0,
            bread_magic=0x11110001,
            arm_wdt=True,
            base_addr=p1_body_va,
        ),
    )
    place_hi(
        p2_va,
        make_patch_hop(
            0x050C08,
            p3_va,
            0x0506F0,
            do_cache_sync=True,
            bread_slot=2,
            bread_magic=0x22220001,
            wdt_byte=0x64,
            base_addr=p2_va,
        )
        if hop_limit >= 2
        else make_passthrough(0x0506F0),
    )
    if hop_limit == 30:
        # Diagnostic: 32-byte P3 writes stock 0x8000A448 (BR 0x052240) back to [0x0521A0]
        place_hi(p3_va, make_patch_hop(0x0521A0, 0x052240, 0x051A00, compact_32b=True, base_addr=p3_va))
    else:
        place_hi(
            p3_va,
            make_patch_hop(0x0521A0, p4_va, 0x051A00, compact_32b=True, base_addr=p3_va)
            if hop_limit >= 3
            else make_passthrough(0x051A00),
        )
    place_hi(
        p4_va,
        make_patch_hop(
            0x052730,
            p5_va,
            0x052240,
            do_cache_sync=True,
            bread_slot=4,
            bread_magic=0x44440001,
            base_addr=p4_va,
        )
        if (hop_limit >= 4 and hop_limit != 30)
        else make_passthrough(0x052240),
    )

    # Payload 5 @ 0x00500A00: runs right after Stage-4 decompresses CMS 4.3.0#7 into 0x08e000!
    # Preserves r40, r41, r42, and sr58 (uses only r10..r14, r26, r27).
    a = TM5Asm()
    emit_bread(a, 5, 0x55550001)
    # 1) Compute fib(20) = 6765 (0x1A6D) live in native TM5800 VLIW!
    a.mov(10, 63, commit=True)
    a.addi(11, 63, 1, commit=True)
    a.addi(12, 63, 20, commit=True)
    a.label("fib_loop")
    a.add(13, 10, 11, commit=True)
    a.mov(10, 11, commit=True)
    a.mov(11, 13, commit=True)
    a.addi(12, 12, -1, commit=True)
    a.cmpi(12, 0, commit=True)
    a.br_cc(CC_NE, "fib_loop", commit=True)
    # Verify r10 == 6765 (0x1A6D) dynamically -> choose "6765" (0x35363736) vs "FAIL" (0x4C494146)
    a.cmpl(10, 6765, commit=True)
    a.br_cc(CC_NE, "fib_bad", commit=True)
    a.movl(14, 0x35363736, commit=True)  # "6765" little-endian
    a.br("fib_done", commit=True)
    a.label("fib_bad")
    a.movl(14, 0x4C494146, commit=True)  # "FAIL"
    a.label("fib_done")

    # 2) Patch CMS 4.3.0#7 CPUID 0x80860000 vendor string at 0x00183b58:
    #    "TransmetaCPU" -> "VLIW6765VAIO" (or "VLIWFAILVAIO" if fib failed!)
    a.movl(26, 0x00183B58, commit=True)
    a.movl(27, 0x57494C56, commit=True)  # "VLIW"
    a.st32_cms_nm(26, 27, commit=True)
    a.addi(26, 26, 4, commit=True)
    a.st32_cms_nm(26, 14, commit=True)   # "6765" (from live fib(20)!)
    a.addi(26, 26, 4, commit=True)
    a.movl(27, 0x4F494156, commit=True)  # "VAIO"
    a.st32_cms_nm(26, 27, commit=True)

    # 3) Patch ALL 64 bytes of CMS 4.3.0#7 version string at 0x001a8674 (CPUID 0x80860003..0x80860006):
    #    NOTE: 0x0008e030 is live startup code; the actual 64-byte version table is at 0x001a8674!
    #    We embed the live fib(20) result register r14 ("6765" vs "FAIL") at bytes [36..40]
    #    so CPUID 0x80860003..0x80860006 proves BOTH live VLIW execution AND live computation!
    ver = b"20020207 23:55 ZERO-FLASH fib(20) = XXXX!\x00" + bytes(22)
    assert len(ver) == 64 and ver[36:40] == b"XXXX"
    a.movl(26, 0x001A8674, commit=True)
    for off in range(0, 64, 4):
        if off == 36:
            a.st32_cms_nm(26, 14, commit=True)  # dynamic "6765" (or "FAIL") from live fib(20)!
        else:
            w = struct.unpack_from("<I", ver, off)[0]
            if w == 0:
                a.st32_cms_nm(26, 63, commit=True)
            else:
                a.movl(27, w, commit=True)
                a.st32_cms_nm(26, 27, commit=True)
        a.addi(26, 26, 4, commit=True)

    # 4) Hardware fence + RET (0x00000000) through sr58 -> seamlessly enter RAM-patched CMS 4.3.0#7!
    a.fence(commit=True)
    a.ret(commit=True)

    p5, _ = a.finalize(p5_va)
    place_hi(p5_va, p5)
    return p1, bytes(hi_buf[: (p5_va - hi_base_va) + len(p5)])


def build_stage1_install_payload(
    base_va: int = WARM_RESUME_PAD_VA,
    hi_base_va: int = WARM_HI_LADDER_VA,
) -> tuple[bytes, bytes]:
    """Build the 4-stage zero-flash Bank-0 ROM hook ladder that installs Stage-1
    (RDMSR 0x8086C0DE / WRMSR 0x8086C0DF) live into decompressed CMS 4.3.0#7 RAM!

    Layout in untouched high #p95 RAM (PA 0x07600400..0x07602000):
      - 0x00500400: Payload 2 ([0x050c08] -> BR 0x00500600, FLUSHC + FENCE, BR 0x0506f0)
      - 0x00500600: Payload 3 ([0x0521a0] -> BR 0x00500800, FLUSHC + FENCE, BR 0x051a00)
      - 0x00500800: Payload 4 ([0x052730] -> BR 0x00500A00, FLUSHC + FENCE, BR 0x052240)
      - 0x00500A00: Payload 5:
          1) Copies Stage-1 blob from 0x00501000 -> CMS 0x0017AF00 (4-byte word loop)
          2) Flushes every 32-byte line of [0x0017AF00, end) via FLUSHC (op=0x024, d=12, x=0, k=3)
          3) Patches RDMSR_HOOK_PC (0x000A7500) word 0 := BR_NE rdmsr_hook + 64B FLUSHC
          4) Patches WRMSR_HOOK_PC (0x000A6C48) word 0 := BR_NE wrmsr_hook + 64B FLUSHC
          5) Patches all 64 bytes of CMS 0x001A8674 := "20020207 23:55 ZERO-FLASH STAGE1 RV32!\\0..."
          6) FENCE (0x02C00003) + RET (0x00000000) via sr58 -> RAM-patched Stage-1 CMS 4.3.0#7!
      - 0x00501000: Stage-1 native TM5800 VLIW code blob (from cms_mod_loader.build_stage1_code)

    Returns (p1_blob @ 0x057070, hi_blob @ 0x00500400).
    """
    p2_va = hi_base_va + 0x000
    p3_va = hi_base_va + 0x200
    p4_va = hi_base_va + 0x400
    p5_va = hi_base_va + 0x600
    s1_src_va = hi_base_va + 0xC00  # 0x00501000

    stage1_code, labels = build_stage1_code(STAGE1_CODE_BASE)
    assert len(stage1_code) % 8 == 0
    s1_copy_len = len(stage1_code)
    s1_flush_end = (STAGE1_CODE_BASE + s1_copy_len + 31) & ~31
    rdmsr_br = (5 << 29) | (CC_NE << 25) | ((labels["rdmsr_hook"] >> 3) & 0x7FFFFF)
    wrmsr_br = (5 << 29) | (CC_NE << 25) | ((labels["wrmsr_hook"] >> 3) & 0x7FFFFF)

    def make_patch_hop(patch_addr: int, hook_target: int, resume_target: int, *, do_flushc: bool) -> bytes:
        a = TM5Asm()
        a.movl(26, patch_addr, commit=True)
        a.movl(27, 0x80000000 | ((hook_target >> 3) & 0x7FFFFF), commit=True)
        a.st32_cms_nm(26, 27, commit=True)
        if do_flushc:
            a.movl(26, patch_addr & ~63, commit=True)
            a.flushc(26, commit=True)
            a.addi(26, 26, 32, commit=True)
            a.flushc(26, commit=True)
        a.fence(commit=True)
        a.br_abs(resume_target, commit=True)
        code, _ = a.finalize(0)
        return code

    p1 = make_patch_hop(0x050090, p2_va, 0x050040, do_flushc=False)

    total_hi_len = (s1_src_va - hi_base_va) + len(stage1_code)
    hi_buf = bytearray(total_hi_len)

    def place_hi(va: int, code: bytes) -> None:
        off = va - hi_base_va
        assert 0 <= off and off + len(code) <= len(hi_buf), f"payload @ 0x{va:x} out of range"
        hi_buf[off : off + len(code)] = code

    place_hi(p2_va, make_patch_hop(0x050C08, p3_va, 0x0506F0, do_flushc=False))
    place_hi(p3_va, make_patch_hop(0x0521A0, p4_va, 0x051A00, do_flushc=True))
    place_hi(p4_va, make_patch_hop(0x052730, p5_va, 0x052240, do_flushc=True))
    place_hi(s1_src_va, stage1_code)

    # Payload 5 @ 0x00500A00: preserves r40..r42 and sr58 (uses only r10..r14, r26, r27)
    a = TM5Asm()
    # 1) Copy Stage-1 blob from s1_src_va -> STAGE1_CODE_BASE (0x0017AF00)
    a.movl(10, s1_src_va, commit=True)
    a.movl(11, STAGE1_CODE_BASE, commit=True)
    a.movl(12, STAGE1_CODE_BASE + s1_copy_len, commit=True)
    a.label("s1_copy")
    a.ld32_cms(13, 10, commit=True)
    a.st32_cms_nm(11, 13, commit=True)
    a.addi(10, 10, 4, commit=True)
    a.addi(11, 11, 4, commit=True)
    a.cmp(11, 12, commit=True)
    a.br_cc(CC_B, "s1_copy", commit=True)

    # 2) Flush every 32-byte I-cache line of Stage-1 code [0x0017AF00, s1_flush_end)
    a.movl(11, STAGE1_CODE_BASE & ~31, commit=True)
    a.movl(12, s1_flush_end, commit=True)
    a.label("s1_flush")
    a.flushc(11, commit=True)
    a.addi(11, 11, 32, commit=True)
    a.cmp(11, 12, commit=True)
    a.br_cc(CC_B, "s1_flush", commit=True)

    # 3) Patch RDMSR_HOOK_PC (0x000A7500) word 0 := BR_NE rdmsr_hook + 64B FLUSHC
    a.movl(26, RDMSR_HOOK_PC, commit=True)
    a.movl(27, rdmsr_br, commit=True)
    a.st32_cms_nm(26, 27, commit=True)
    a.movl(26, RDMSR_HOOK_PC & ~63, commit=True)
    a.flushc(26, commit=True)
    a.addi(26, 26, 32, commit=True)
    a.flushc(26, commit=True)

    # 4) Patch WRMSR_HOOK_PC (0x000A6C48) word 0 := BR_NE wrmsr_hook + 64B FLUSHC
    a.movl(26, WRMSR_HOOK_PC, commit=True)
    a.movl(27, wrmsr_br, commit=True)
    a.st32_cms_nm(26, 27, commit=True)
    a.movl(26, WRMSR_HOOK_PC & ~63, commit=True)
    a.flushc(26, commit=True)
    a.addi(26, 26, 32, commit=True)
    a.flushc(26, commit=True)

    # 5) Patch all 64 bytes of CMS 4.3.0#7 version string at 0x001A8674
    ver = b"20020207 23:55 ZERO-FLASH STAGE1 RV32!\x00" + bytes(25)
    assert len(ver) == 64
    a.movl(26, 0x001A8674, commit=True)
    for off in range(0, 64, 4):
        w = struct.unpack_from("<I", ver, off)[0]
        if w == 0:
            a.st32_cms_nm(26, 63, commit=True)
        else:
            a.movl(27, w, commit=True)
            a.st32_cms_nm(26, 27, commit=True)
        a.addi(26, 26, 4, commit=True)

    # 6) FENCE + RET via sr58 straight into RAM-patched Stage-1 CMS 4.3.0#7!
    a.fence(commit=True)
    a.ret(commit=True)

    p5, _ = a.finalize(p5_va)
    assert len(p5) <= (s1_src_va - p5_va), f"Stage-1 installer P5 ({len(p5)} B) overlaps 0x{s1_src_va:x}"
    place_hi(p5_va, p5)
    return p1, bytes(hi_buf)


def build_rv32_entry_shim(
    *,
    entry_pc: int,
    fdt_pa: int,
    stage2_base: int = STAGE2_CODE_BASE,
    stage2_len: int = 0x6000,
    base_va: int = WARM_RESUME_PAD_VA,
) -> bytes:
    """Build native TM5800 VLIW shim at CMS 0x057070 that flushes I-cache and launches Stage-2."""
    a = TM5Asm()
    # Flush I-cache lines covering Stage-2 (real-silicon FLUSHC op=0x024, d=12, x=0, k=3, 32B stride)
    a.movl(38, stage2_base, commit=True)
    a.movl(39, (stage2_base + stage2_len + 0x1F) & ~0x1F, commit=True)
    a.label("flush_ic")
    a.flushc(38, commit=True)
    a.addi(38, 38, 32, commit=True)
    a.cmp(38, 39, commit=True)
    a.br_cc(CC_NE, "flush_ic", commit=True)
    a.lsu(0x02C00003, commit=True)  # FENCE before branching into flushed Stage-2 code
    # Stage-2 ABI: r40=rv32_entry_pc, r41=rv32_fdt_pa, r42=dest, r43=0, r44=2 (takeover)
    a.movl(40, entry_pc, commit=True)
    a.movl(41, fdt_pa, commit=True)
    a.movl(42, stage2_base, commit=True)
    a.mov(43, 63, commit=True)
    a.addi(44, 63, 2, commit=True)
    # Branch directly to STAGE2_CODE_BASE (0x00400000)
    a.br_abs(stage2_base, commit=True)
    code, _ = a.finalize(base_va)
    return code


def _c_array(name: str, data: bytes) -> str:
    if not data:
        return f"static const uint8_t {name}[1] = {{0}};\n"
    lines = [f"static const uint8_t {name}[{len(data)}] = {{"]
    for off in range(0, len(data), 16):
        chunk = data[off : off + 16]
        lines.append("    " + ", ".join(f"0x{b:02X}" for b in chunk) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def build_multiboot_elf(
    *,
    out_path: Path,
    mode: str = "probe",
    rv32_target: str | None = None,
    kernel_path: Path | None = None,
    initrd_path: Path | None = None,
    hop_limit: int = 4,
) -> dict[str, object]:
    mode_id = {"probe": 0, "vliw-hello": 1, "rv32": 2, "stage1-install": 5, "rv32-wrmsr": 6}[mode]
    vliw_hello_p1, vliw_hello_hi = build_vliw_hello_payload(hop_limit=hop_limit)
    stage1_install_p1, stage1_install_hi = build_stage1_install_payload()

    stage2_bin = b""
    stage2_pkg = b""
    entry_shim = b""
    k_blob = b""
    k_bss = 0
    k_guest_pa = 0
    initrd_blob = b""
    initrd_guest_pa = 0
    fdt_blob = b""
    fdt_guest_pa = 0
    entry_pc = 0
    fdt_pa = 0

    if mode in ("rv32", "stage1-install", "rv32-wrmsr"):
        if kernel_path is None or not kernel_path.exists():
            raise FileNotFoundError(f"RV32 kernel not found: {kernel_path}")
        if initrd_path is None or not initrd_path.exists():
            raise FileNotFoundError(f"RV32 initrd/bundle not found: {initrd_path}")
        is_linux = (rv32_target == "linux")
        k_raw = kernel_path.read_bytes()
        initrd_blob = initrd_path.read_bytes()
        entry_pc, k_load_pa, k_blob, k_bss = _flatten_elf32(
            k_raw,
            ram_base=RAM_BASE,
            load_offset=0x00400000 if is_linux else 0x00200000,
        )
        k_end = (k_load_pa + len(k_blob) + k_bss + 0xFFF) & ~0xFFF
        initrd_pa = (k_end + 0x10000) & ~0xFFF
        fdt_pa = (initrd_pa + len(initrd_blob) + 0x10000) & ~0xFFF
        if fdt_pa + 0x10000 > RAM_BASE + RV_RAM_SIZE:
            raise ValueError("RV32 kernel + initrd + FDT exceed 32 MiB RV32 RAM window")

        bootargs = (
            "earlycon=sbi console=ttyS0,115200n8 rdinit=/init keep_bootcon"
            if is_linux
            else None
        )
        fdt_blob = build_fdt(
            ram_base=RAM_BASE,
            ram_size=RV_RAM_SIZE,
            initrd=(initrd_pa, initrd_pa + len(initrd_blob)),
            bootargs=bootargs,
        )
        k_guest_pa = (k_load_pa - RV_RAM_OFF) & MASK32
        initrd_guest_pa = (initrd_pa - RV_RAM_OFF) & MASK32
        fdt_guest_pa = (fdt_pa - RV_RAM_OFF) & MASK32

        stage2_bin, _ = build_rv32_stage2(STAGE2_CODE_BASE)
        stage2_pkg = build_stage2_descriptor(
            stage2_bin,
            dest_cms_addr=STAGE2_CODE_BASE,
            entry_offset=0,
            flags=STAGE2_FLAG_TAKEOVER,
            arg0=entry_pc,
            arg1=fdt_pa,
        )
        entry_shim = build_rv32_entry_shim(entry_pc=entry_pc, fdt_pa=fdt_pa)

    header_src = "\n".join([
        f"#define DEFAULT_MODE {mode_id}",
        f"#define VLIW_HELLO_P1_LEN {len(vliw_hello_p1)}U",
        f"#define VLIW_HELLO_HI_VA 0x{WARM_HI_LADDER_VA:08X}U",
        f"#define VLIW_HELLO_HI_LEN {len(vliw_hello_hi)}U",
        f"#define STAGE1_INSTALL_P1_LEN {len(stage1_install_p1)}U",
        f"#define STAGE1_INSTALL_HI_LEN {len(stage1_install_hi)}U",
        f"#define STAGE2_PKG_LEN {len(stage2_pkg)}U",
        f"#define RV32_ENTRY_SHIM_LEN {len(entry_shim)}U",
        f"#define STAGE2_CMS_LEN {len(stage2_bin)}U",
        f"#define RV32_KERNEL_LEN {len(k_blob)}U",
        f"#define RV32_KERNEL_BSS_LEN {k_bss}U",
        f"#define RV32_KERNEL_GUEST_PA 0x{k_guest_pa:08X}U",
        f"#define RV32_INITRD_LEN {len(initrd_blob)}U",
        f"#define RV32_INITRD_GUEST_PA 0x{initrd_guest_pa:08X}U",
        f"#define RV32_FDT_LEN {len(fdt_blob)}U",
        f"#define RV32_FDT_GUEST_PA 0x{fdt_guest_pa:08X}U",
        "",
        _c_array("vliw_hello_p1_bin", vliw_hello_p1),
        _c_array("vliw_hello_hi_bin", vliw_hello_hi),
        _c_array("stage1_install_p1_bin", stage1_install_p1),
        _c_array("stage1_install_hi_bin", stage1_install_hi),
        _c_array("stage2_pkg_bin", stage2_pkg),
        _c_array("rv32_entry_shim_bin", entry_shim),
        _c_array("stage2_cms_bin", stage2_bin),
        _c_array("rv32_kernel_bin", k_blob),
        _c_array("rv32_initrd_bin", initrd_blob),
        _c_array("rv32_fdt_bin", fdt_blob),
    ])

    zig = shutil.which("zig")
    if not zig:
        raise RuntimeError("zig is required to compile vaio_warm_loader.c")

    c_src = Path(__file__).resolve().parent / "vaio_warm_loader.c"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vaio-warm-") as td:
        td_path = Path(td)
        (td_path / "vaio_warm_payloads.h").write_text(header_src, encoding="utf-8")
        ld_path = td_path / "linker.ld"
        ld_path.write_text(LINKER_SCRIPT, encoding="utf-8")
        cmd = [
            zig, "cc",
            "-target", "x86-freestanding-none",
            "-mcpu=i586",
            "-O2",
            "-ffreestanding",
            "-fno-pic",
            "-fno-pie",
            "-nostdlib",
            "-Wall", "-Wextra",
            f"-I{td_path}",
            f"-Wl,-T,{ld_path}",
            "-Wl,--build-id=none",
            str(c_src),
            "-o", str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"zig cc failed:\n{res.stderr}\n{res.stdout}")

    return {
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
        "mode": mode,
        "vliw_hello_p1_bytes": len(vliw_hello_p1),
        "vliw_hello_hi_bytes": len(vliw_hello_hi),
        "stage2_bytes": len(stage2_bin),
        "entry_pc": hex(entry_pc),
        "fdt_pa": hex(fdt_pa),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("probe", "vliw-hello", "rv32", "stage1-install", "rv32-wrmsr"),
        default="probe",
    )
    parser.add_argument("--rv32-target", choices=("dross", "linux"), default="dross")
    parser.add_argument("--kernel", type=Path, default=None)
    parser.add_argument("--initrd", type=Path, default=None)
    parser.add_argument("--hop-limit", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = build_multiboot_elf(
        out_path=args.out,
        mode=args.mode,
        rv32_target=args.rv32_target,
        kernel_path=args.kernel,
        initrd_path=args.initrd,
        hop_limit=args.hop_limit,
    )
    print(f"[vaio_warm_boot] built {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
