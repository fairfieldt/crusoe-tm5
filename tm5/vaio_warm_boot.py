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


def _build_stage1_bypass_ladder(
    p5_va: int,
    hi_base_va: int = WARM_HI_LADDER_VA,
    *,
    enable_patch: bool = True,
) -> tuple[bytes, bytes, bytes]:
    """Build the v20 2-hop 0x8C-only Stage-1 in-place bypass (verified end-to-end in tm5.py
    for both selector=0 and selector=1, audited by Daybreak Blue #2727):

      - P1 @ 0x057070 (40 B, <= 80 B, LOCAL+6:0x59=0x8C):
          patches [0x050090] := BR P2 (0x030400), FLUSHB, BR 0x050040.
      - P2 @ 0x030400 (312 B, LOCAL+6:0x59=0x8C, right after Stage 1 copied 0x0500A4..0x0519C0):
          copies 64 B in-place hook (from 0x030580) into 0x0500B0..0x0500EF (replacing the
          POST-code debug logger), patches 0x0506E0 (16B copy-helper exit molecule) to
          (BR 0x0500B0, 0xF4B00000), flushes+invalidates 64 B lines 0x050080/0x0500C0/0x0506C0
          under proven 0x8C, and branches to Stage 2 (0x0506F0).
      - In-place hook @ 0x0500B0 (64 B, inside [0x050000..0x050700)):
          tests %link == 0x051FF8 (Stage 3 returning from copying Stage 4, LOCAL+6:0x59=0xEC).
          On all earlier calls (including every 0x59=0xCC call): ZERO RAM stores, ZERO FLUSHC/INVAL,
          ZERO fetches outside [0x050000..0x050700) — just FLUSHB + RET.
          On %link == 0x051FF8 (0x59=0xEC): writes [0x052730] := BR P5, FLUSHB, RET — and Stage 3's
          own native 0x052008/0x0520C0 FLUSHC+INVAL loops immediately publish [0x052730]!

    Returns (p1_code @ 0x057070, p2_code @ hi_base_va+0x200, hook_code @ hi_base_va+0x380).
    """
    p2_va = hi_base_va + 0x200
    hook_src_va = hi_base_va + 0x380

    # 1) 64-byte in-place Stage-1 hook (installed to 0x0500B0..0x0500EF by P2 under 0x8C)
    ah = TM5Asm()
    ah.mflr(24, commit=True)
    ah.cmpl(24, 0x051FF8, commit=True)
    ah.br_cc(CC_NE, "ret_now", commit=True)
    if enable_patch:
        ah.movl(26, 0x00052730, commit=True)
        ah.movl(27, 0x80000000 | ((p5_va >> 3) & 0x7FFFFF), commit=True)
        ah.st32_cms_nm(26, 27, commit=True)
    ah.label("ret_now")
    ah.fence(commit=True)
    ah.ret(commit=True)
    hook_code, _ = ah.finalize(0x0500B0)
    assert len(hook_code) <= 0xC0, f"in-place hook ({len(hook_code)} B) exceeds POST logger 0x0500B0..0x050170"

    # 2) P1 @ 0x057070 (40 B <= 80 B): patches [0x050090] -> BR P2 under proven 0x8C
    ap1 = TM5Asm()
    ap1.movl(26, 0x00050090, commit=True)
    ap1.movl(27, 0x80000000 | ((p2_va >> 3) & 0x7FFFFF), commit=True)
    ap1.st32_cms_nm(26, 27, commit=True)
    ap1.fence(commit=True)
    ap1.br_abs(0x050040, commit=True)
    p1_code, _ = ap1.finalize(WARM_RESUME_PAD_VA)

    # 3) P2 @ 0x030400: runs under proven 0x8C right after Stage 1 copied 0x0500A4..0x0519C0
    ap2 = TM5Asm()
    ap2.movl(24, hook_src_va, commit=True)
    ap2.movl(26, 0x000500B0, commit=True)
    ap2.movl(25, len(hook_code) // 4, commit=True)
    ap2.label("cp_hook")
    ap2.ld32_cms(27, 24, commit=True)
    ap2.st32_cms_nm(26, 27, commit=True)
    ap2.addi(24, 24, 4, commit=True)
    ap2.addi(26, 26, 4, commit=True)
    ap2.addi(25, 25, -1, commit=True)
    ap2.cmpi(25, 0, commit=True)
    ap2.br_cc(CC_NE, "cp_hook", commit=True)
    ap2.movl(26, 0x000506E0, commit=True)
    ap2.movl(27, 0x80000000 | ((0x0500B0 >> 3) & 0x7FFFFF), commit=True)
    ap2.st32_cms_nm(26, 27, commit=True)
    ap2.movl(26, 0x000506E4, commit=True)
    ap2.movl(27, 0xF4B00000, commit=True)
    ap2.st32_cms_nm(26, 27, commit=True)
    ap2.fence(commit=True)
    flush_lines = sorted(
        {(a & ~63) for a in list(range(0x0500B0, 0x0500B0 + len(hook_code), 4)) + [0x0506E0, 0x0506E4]}
    )
    for line in flush_lines:
        ap2.movl(26, line, commit=True)
        ap2.mtlr(26, commit=True)
        ap2.flushc(26, commit=True)
        ap2.addi(26, 26, 32, commit=True)
        ap2.flushc(26, commit=True)
        ap2.inval(commit=True)
        ap2.fence(commit=True)
    ap2.br_abs(0x0506F0, commit=True)
    p2_code, _ = ap2.finalize(p2_va)
    assert len(p2_code) <= (hook_src_va - p2_va), f"P2 ({len(p2_code)} B) overlaps hook_src @ 0x{hook_src_va:x}"
    return p1_code, p2_code, hook_code


def build_vliw_hello_payload(
    base_va: int = WARM_RESUME_PAD_VA,
    hi_base_va: int = WARM_HI_LADDER_VA,
    *,
    hop_limit: int = 4,
) -> tuple[bytes, bytes]:
    """Build the v20 zero-flash VAIO Bank-0 2-hop 0x8C-only Stage-1 bypass + fib(20)=6765 payload.

    Returns (p1_code @ 0x057070, hi_blob @ 0x00030200).
    """
    p2_va = hi_base_va + 0x200
    hook_src_va = hi_base_va + 0x380
    p5_va = hi_base_va + 0x800

    p1, p2, hook_code = _build_stage1_bypass_ladder(
        p5_va, hi_base_va, enable_patch=(hop_limit >= 4)
    )

    hi_buf = bytearray(0x0E00)

    def place_hi(va: int, code: bytes) -> None:
        off = va - hi_base_va
        assert 0 <= off and off + len(code) <= len(hi_buf), f"payload @ 0x{va:x} out of range"
        hi_buf[off : off + len(code)] = code

    place_hi(p2_va, p2)
    place_hi(hook_src_va, hook_code)

    # Payload 5 @ 0x00030A00: runs right after Stage-4 decompresses CMS 4.3.0#7 into 0x08e000!
    # Preserves r40, r41, r42, and sr58 (uses only r10..r14, r26, r27).
    a = TM5Asm()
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
    """Build the v20 2-hop 0x8C-only Stage-1 bypass that installs Stage-1
    (RDMSR 0x8086C0DE / WRMSR 0x8086C0DF) live into decompressed CMS 4.3.0#7 RAM!

    Layout in untouched low #p95 RAM (0x00030200..):
      - 0x057070: P1 (40 B, 0x8C) -> patches [0x050090] := BR P2
      - 0x030400: P2 (312 B, 0x8C) -> installs 64 B in-place hook @ 0x0500B0, patches 0x0506E0 -> 0x0500B0
      - 0x030580: 64 B in-place hook source (patches [0x052730] := BR P5 only on %link==0x051FF8 under 0xEC!)
      - 0x030A00: P5:
          1) Saves sr58 (%link = 0x11ADD0) in r15
          2) Copies Stage-1 blob from 0x031000 -> CMS 0x0017AF00 (4-byte word loop)
          3) Flushes & invalidates every 64-byte line of [0x0017AF00, end) via FLUSHC + INVAL
          4) Patches RDMSR_HOOK_PC (0x000A7500) + WRMSR_HOOK_PC (0x000A6C48) + 64B FLUSHC + INVAL
          5) Patches all 64 bytes of CMS 0x001A8674 := "20020207 23:55 ZERO-FLASH STAGE1 RV32!\\0..."
          6) Restores sr58 (MTLR r15), FLUSHB, RET -> RAM-patched Stage-1 CMS 4.3.0#7!
      - 0x031000: Stage-1 native TM5800 VLIW code blob (from cms_mod_loader.build_stage1_code)

    Returns (p1_blob @ 0x057070, hi_blob @ 0x00030200).
    """
    p2_va = hi_base_va + 0x200
    hook_src_va = hi_base_va + 0x380
    p5_va = hi_base_va + 0x800
    s1_src_va = hi_base_va + 0xE00  # 0x00031000

    stage1_code, labels = build_stage1_code(STAGE1_CODE_BASE)
    assert len(stage1_code) % 8 == 0
    s1_copy_len = len(stage1_code)
    s1_flush_end = (STAGE1_CODE_BASE + s1_copy_len + 63) & ~63
    rdmsr_br = (5 << 29) | (CC_NE << 25) | ((labels["rdmsr_hook"] >> 3) & 0x7FFFFF)
    wrmsr_br = (5 << 29) | (CC_NE << 25) | ((labels["wrmsr_hook"] >> 3) & 0x7FFFFF)

    p1, p2, hook_code = _build_stage1_bypass_ladder(p5_va, hi_base_va, enable_patch=True)

    total_hi_len = (s1_src_va - hi_base_va) + len(stage1_code)
    hi_buf = bytearray(total_hi_len)

    def place_hi(va: int, code: bytes) -> None:
        off = va - hi_base_va
        assert 0 <= off and off + len(code) <= len(hi_buf), f"payload @ 0x{va:x} out of range"
        hi_buf[off : off + len(code)] = code

    place_hi(p2_va, p2)
    place_hi(hook_src_va, hook_code)
    place_hi(s1_src_va, stage1_code)

    # Payload 5 @ 0x00030A00: preserves r40..r42 and sr58 (saved in r15 around MTLR+INVAL)
    a = TM5Asm()
    a.mflr(15, commit=True)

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
    a.fence(commit=True)

    # 2) Flush & invalidate every 64-byte line of Stage-1 code [0x0017AF00, s1_flush_end)
    a.movl(11, STAGE1_CODE_BASE & ~63, commit=True)
    a.movl(12, s1_flush_end, commit=True)
    a.label("s1_flush")
    a.mtlr(11, commit=True)
    a.flushc(11, commit=True)
    a.addi(11, 11, 32, commit=True)
    a.flushc(11, commit=True)
    a.inval(commit=True)
    a.addi(11, 11, 32, commit=True)
    a.cmp(11, 12, commit=True)
    a.br_cc(CC_B, "s1_flush", commit=True)
    a.fence(commit=True)

    # 3) Patch RDMSR_HOOK_PC (0x000A7500) word 0 := BR_NE rdmsr_hook + 64B FLUSHC + INVAL
    a.movl(26, RDMSR_HOOK_PC, commit=True)
    a.movl(27, rdmsr_br, commit=True)
    a.st32_cms_nm(26, 27, commit=True)
    a.fence(commit=True)
    a.movl(26, RDMSR_HOOK_PC & ~63, commit=True)
    a.mtlr(26, commit=True)
    a.flushc(26, commit=True)
    a.addi(26, 26, 32, commit=True)
    a.flushc(26, commit=True)
    a.inval(commit=True)
    a.fence(commit=True)

    # 4) Patch WRMSR_HOOK_PC (0x000A6C48) word 0 := BR_NE wrmsr_hook + 64B FLUSHC + INVAL
    a.movl(26, WRMSR_HOOK_PC, commit=True)
    a.movl(27, wrmsr_br, commit=True)
    a.st32_cms_nm(26, 27, commit=True)
    a.fence(commit=True)
    a.movl(26, WRMSR_HOOK_PC & ~63, commit=True)
    a.mtlr(26, commit=True)
    a.flushc(26, commit=True)
    a.addi(26, 26, 32, commit=True)
    a.flushc(26, commit=True)
    a.inval(commit=True)
    a.fence(commit=True)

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

    # 6) Restore sr58 (0x11ADD0), FENCE + RET straight into RAM-patched Stage-1 CMS 4.3.0#7!
    a.mtlr(15, commit=True)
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
