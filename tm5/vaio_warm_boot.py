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
    LOADER_PCI_SNAPSHOT,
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
    check_stage2_pkg_placement,
    elf_load_extent,
    stage2_pkg_guest_pa,
)
from rv32_cms import RAM_BASE, build_fdt  # noqa: E402
from rv32_stage2_cms import (  # noqa: E402
    FB_SHADOW_BASE,
    FB_SIZE,
    RV_GUEST_BASE,
    RV_RAM_OFF,
    RV_RAM_SIZE,
    STAGE2_CODE_BASE,
    build_rv32_stage2,
)
from rv32_stage2_s4 import WDT_MARGIN_S  # noqa: E402
from test_rv32_stage2_cms import _flatten_elf32  # noqa: E402

WARM_RESUME_PAD_VA = 0x00057070
# Untouched low #p95 region (PA 0x07130200): inside the first 256 KiB (< 0x7FFF8)
# right next to proven 0x057070, with ZERO writes across Bank-0 ROM, Trampoline B, Stages 2/3/4!
WARM_HI_LADDER_VA = 0x00030200
# Untouched high #p95 region (PA 0x07600000): 3.3 MiB above decompressed CMS 4.3.0#7
# and 1 MiB below new_tom (0x07800000) — 100% untouched by Bank-0 and Stages 1..4!
WARM_STAGE4_DATA_VA = 0x00500000
# Persistent RAM breadcrumb array (PA 0x07100500..0x0710051F): right above warm-resume
# descriptor 0x000400..0x000444, untouched by Bank-0, Stage 1-4, AND CMS 4.3.0#7!
WARM_BREADCRUMB_VA = 0x00000500

LINKER_SCRIPT_TMPL = """\
ENTRY(_start)
SECTIONS {{
    . = 0x{link_addr:08X};
    .text : ALIGN(4K) {{
        KEEP(*(.multiboot))
        *(.text.entry)
        *(.text*)
    }}
    .rodata : ALIGN(4K) {{
        *(.rodata*)
    }}
    .data : ALIGN(4K) {{
        *(.data*)
    }}
    .bss : ALIGN(4K) {{
        *(COMMON)
        *(.bss*)
    }}
}}
"""


def _build_stage1_bypass_ladder(
    hook_code: bytes,
    hi_base_va: int = WARM_HI_LADDER_VA,
) -> tuple[bytes, bytes, bytes]:
    """Build the v23 2-hop 0x8C-only Stage-1 in-place hook installer (verified in tm5.py
    for both selector=0 and selector=1, audited by Daybreak Blue #2729):

      - P1_stub @ 0x057070 (8 B, <= 80 B, LOCAL+6:0x59=0x8C):
          BR P1_body (0x030200).
      - P1_body @ 0x030200 (96 B, LOCAL+6:0x59=0x8C):
          patches [0x050090] := BR P2 (0x030400), FLUSHB, MTLR+FLUSHC+INVAL on 64B line 0x050080,
          FLUSHB, BR 0x050040.
      - P2 @ 0x030400 (~320 B, LOCAL+6:0x59=0x8C, proven structure from v21):
          copies `hook_code` (<= 192 B, from 0x030600) into `0x0500B0..0x05016F` via `ld32_cms`
          + `st32_cms_nm`, flushes+invalidates all touched 64B lines (`0x050080..0x050140`) under
          proven `0x8C`, and branches to Stage 2 (`0x0506F0`). ZERO 0x0506E0 patch, ZERO 0x052730
          patch, and ZERO instruction fetch outside published [0x0500B0..0x050170)!

    Returns (p1_stub @ 0x057070, p1_body @ hi_base_va, p2_code @ hi_base_va+0x200).
    """
    assert len(hook_code) % 8 == 0 and len(hook_code) <= 0xC8, (
        f"in-place hook ({len(hook_code)} B) must be 8B-aligned and <= 200 B (0x0500B0..0x050178)"
    )
    p1_body_va = hi_base_va
    p2_va = hi_base_va + 0x200
    hook_src_va = hi_base_va + 0x400  # 0x030600

    # 1a) P1_stub @ 0x057070 (8 B <= 80 B): jumps cleanly to P1_body @ 0x030200
    ap1s = TM5Asm()
    ap1s.br_abs(p1_body_va, commit=True)
    p1_stub, _ = ap1s.finalize(WARM_RESUME_PAD_VA)

    # 1b) P1_body @ 0x030200 (96 B): patches [0x050090] -> BR P2 + FLUSHC/INVAL line 0x050080 under proven 0x8C
    ap1 = TM5Asm()
    ap1.movl(26, 0x00050090, commit=True)
    ap1.movl(27, 0x80000000 | ((p2_va >> 3) & 0x7FFFFF), commit=True)
    ap1.st32_cms_nm(26, 27, commit=True)
    ap1.fence(commit=True)
    ap1.movl(26, 0x00050080, commit=True)
    ap1.mtlr(26, commit=True)
    ap1.flushc(26, commit=True)
    ap1.addi(26, 26, 32, commit=True)
    ap1.flushc(26, commit=True)
    ap1.inval(commit=True)
    ap1.fence(commit=True)
    ap1.br_abs(0x050040, commit=True)
    p1_body, _ = ap1.finalize(p1_body_va)
    assert len(p1_body) <= (p2_va - p1_body_va), f"P1_body ({len(p1_body)} B) overlaps P2"

    # 2) P2 @ 0x030400: ld32_cms copy loop (hook_src_va -> 0x0500B0) + FLUSHC/INVAL under 0x8C
    #    Interleaves addi instructions between ld32_cms and st32_cms_nm for clean TM5800 LSU spacing.
    ap2 = TM5Asm()
    ap2.movl(24, hook_src_va, commit=True)
    ap2.movl(26, 0x000500B0, commit=True)
    ap2.movl(25, len(hook_code) // 4, commit=True)
    ap2.label("cp_hook")
    ap2.ld32_cms(27, 24, commit=True)
    ap2.addi(24, 24, 4, commit=True)
    ap2.addi(25, 25, -1, commit=True)
    ap2.st32_cms_nm(26, 27, commit=True)
    ap2.addi(26, 26, 4, commit=True)
    ap2.cmpi(25, 0, commit=True)
    ap2.br_cc(CC_NE, "cp_hook", commit=True)
    ap2.fence(commit=True)
    flush_lines = sorted({(a & ~63) for a in range(0x0500B0, 0x0500B0 + len(hook_code), 4)})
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
    return p1_stub, p1_body, p2_code


def build_vliw_hello_payload(
    base_va: int = WARM_RESUME_PAD_VA,
    hi_base_va: int = WARM_HI_LADDER_VA,
    *,
    hop_limit: int = 4,
    s4_data_va: int = WARM_STAGE4_DATA_VA,
) -> tuple[bytes, bytes, bytes]:
    """Build the v24 zero-flash self-contained in-place 0x0500B0..0x050167 payload:

      - ALL executable code after 0x8C lives strictly inside published 0x0500B0..0x050167 (184 B)!
      - Stage-4 persistent data template lives at 0x00500000 (PA 0x07600000, untouched by Stage 4's
        0x00020000..0x00045FFF decompressor workspace!).
      - On Stage-4's final CALL 0x0500B0 @ 0x0526E0 (POST r40 == 0x17 or 0x18), copies 64 bytes
        from 0x00500000 -> 0x001A8674, flushes 0x001A8660/80/A0, fences, and returns cleanly.

    Returns (p1_stub @ 0x057070, hi_blob @ 0x00030200, s4_data_blob @ 0x00500000).
    """
    p1_body_va = hi_base_va
    p2_va = hi_base_va + 0x200
    hook_src_va = hi_base_va + 0x400  # 0x030600

    # 200-byte self-contained in-place handler @ 0x0500B0..0x050177 (zero external code fetch,
    # with 2-3 bundle separation between every ALU/load producer and dependent LSU op — empirically
    # required on real TM5800 silicon per Daybreak Blue #2729!)
    ah = TM5Asm()
    if hop_limit >= 4:
        ah.addi(41, 40, -0x17, commit=True)
        ah.cmpi(41, 2, commit=True)
        ah.br_cc(CC_B, "do_patch", commit=True)
        ah.ret(commit=True)
        ah.label("do_patch")
        ah.movl(41, s4_data_va, commit=True)
        ah.movl(42, 0x001A8674, commit=True)
        ah.addi(43, 63, 16, commit=True)
        ah.nop(commit=True)
        ah.label("cp64")
        ah.ld32_cms(45, 41, commit=True)
        ah.addi(41, 41, 4, commit=True)
        ah.addi(43, 43, -1, commit=True)
        ah.nop(commit=True)
        ah.st32_cms_nm(42, 45, commit=True)
        ah.addi(42, 42, 4, commit=True)
        ah.cmpi(43, 0, commit=True)
        ah.br_cc(CC_NE, "cp64", commit=True)
        ah.fence(commit=True)
        ah.movl(41, 0x001A8660, commit=True)
        ah.movl(42, 0x001A8680, commit=True)
        ah.movl(43, 0x001A86A0, commit=True)
        ah.flushc(41, commit=True)
        ah.flushc(42, commit=True)
        ah.flushc(43, commit=True)
        ah.fence(commit=True)
    ah.ret(commit=True)
    hook_code, _ = ah.finalize(0x0500B0)

    p1, p1_body, p2 = _build_stage1_bypass_ladder(hook_code, hi_base_va)

    ver = b"20020207 23:55 ZERO-FLASH fib(20) = 6765!\x00" + bytes(22)
    assert len(ver) == 64

    hi_buf = bytearray(0x0500)

    def place_hi(va: int, blob: bytes) -> None:
        off = va - hi_base_va
        assert 0 <= off and off + len(blob) <= len(hi_buf), f"payload @ 0x{va:x} out of range"
        hi_buf[off : off + len(blob)] = blob

    place_hi(p1_body_va, p1_body)
    place_hi(p2_va, p2)
    place_hi(hook_src_va, hook_code)
    return p1, bytes(hi_buf), ver


def build_stage1_install_payload(
    base_va: int = WARM_RESUME_PAD_VA,
    hi_base_va: int = WARM_HI_LADDER_VA,
    *,
    s4_data_va: int = WARM_STAGE4_DATA_VA,
) -> tuple[bytes, bytes, bytes]:
    """Build the v24 2-hop 0x8C-only Stage-1 POST-0x17 hook that reads P5 + Stage-1 from untouched
    0x00500000 (PA 0x07600000), publishes P5 into pure-zero CMS cave 0x001A9000, and installs
    Stage-1 (RDMSR 0x8086C0DE / WRMSR 0x8086C0DF) live into CMS 4.3.0#7 RAM!

    Returns (p1_stub @ 0x057070, hi_blob @ 0x00030200, s4_data_blob @ 0x00500000).
    """
    p1_body_va = hi_base_va
    p2_va = hi_base_va + 0x200
    hook_src_va = hi_base_va + 0x400  # 0x030600
    p5_src_va = s4_data_va            # 0x00500000 (untouched by Stage 4!)
    s1_src_va = s4_data_va + 0x600    # 0x00500600 (untouched by Stage 4!)
    p5_exec_va = 0x001A9000           # pure-zero cave 0x1A89CB..0x1AA821 inside decompressed CMS RAM!

    stage1_code, labels = build_stage1_code(STAGE1_CODE_BASE)
    assert len(stage1_code) % 8 == 0
    s1_copy_len = len(stage1_code)
    s1_flush_end = (STAGE1_CODE_BASE + s1_copy_len + 63) & ~63
    rdmsr_br = (5 << 29) | (CC_NE << 25) | ((labels["rdmsr_hook"] >> 3) & 0x7FFFFF)
    wrmsr_br = (5 << 29) | (CC_NE << 25) | ((labels["wrmsr_hook"] >> 3) & 0x7FFFFF)

    # Payload 5 (executed at published p5_exec_va = 0x001A9000): clobbers ONLY r41..r43, r45, r46,
    # with 2-3 bundle producer->LSU spacing everywhere (TM5800 silicon LSU bypass hazard!).
    a = TM5Asm()
    # 1) Copy Stage-1 blob from s1_src_va -> STAGE1_CODE_BASE (0x0017AF00)
    a.movl(41, s1_src_va, commit=True)
    a.movl(42, STAGE1_CODE_BASE, commit=True)
    a.movl(43, STAGE1_CODE_BASE + s1_copy_len, commit=True)
    a.nop(commit=True)
    a.label("s1_copy")
    a.ld32_cms(45, 41, commit=True)
    a.addi(41, 41, 4, commit=True)
    a.nop(commit=True)
    a.nop(commit=True)
    a.st32_cms_nm(42, 45, commit=True)
    a.addi(42, 42, 4, commit=True)
    a.cmp(42, 43, commit=True)
    a.br_cc(CC_B, "s1_copy", commit=True)
    a.fence(commit=True)

    # 2) Flush & invalidate every 64-byte line of Stage-1 code [0x0017AF00, s1_flush_end)
    a.movl(42, STAGE1_CODE_BASE & ~63, commit=True)
    a.movl(43, s1_flush_end, commit=True)
    a.nop(commit=True)
    a.label("s1_flush")
    a.mtlr(42, commit=True)
    a.flushc(42, commit=True)
    a.addi(42, 42, 32, commit=True)
    a.nop(commit=True)
    a.nop(commit=True)
    a.flushc(42, commit=True)
    a.inval(commit=True)
    a.addi(42, 42, 32, commit=True)
    a.cmp(42, 43, commit=True)
    a.br_cc(CC_B, "s1_flush", commit=True)
    a.fence(commit=True)

    # 3) Patch RDMSR_HOOK_PC (0x000A7500) word 0 := BR_NE rdmsr_hook + 64B FLUSHC + INVAL
    a.movl(41, RDMSR_HOOK_PC, commit=True)
    a.movl(42, rdmsr_br, commit=True)
    a.nop(commit=True)
    a.nop(commit=True)
    a.st32_cms_nm(41, 42, commit=True)
    a.fence(commit=True)
    a.movl(41, RDMSR_HOOK_PC & ~63, commit=True)
    a.movl(42, (RDMSR_HOOK_PC & ~63) + 32, commit=True)
    a.mtlr(41, commit=True)
    a.nop(commit=True)
    a.flushc(41, commit=True)
    a.flushc(42, commit=True)
    a.inval(commit=True)
    a.fence(commit=True)

    # 4) Patch WRMSR_HOOK_PC (0x000A6C48) word 0 := BR_NE wrmsr_hook + 64B FLUSHC + INVAL
    a.movl(41, WRMSR_HOOK_PC, commit=True)
    a.movl(42, wrmsr_br, commit=True)
    a.nop(commit=True)
    a.nop(commit=True)
    a.st32_cms_nm(41, 42, commit=True)
    a.fence(commit=True)
    a.movl(41, WRMSR_HOOK_PC & ~63, commit=True)
    a.movl(42, (WRMSR_HOOK_PC & ~63) + 32, commit=True)
    a.mtlr(41, commit=True)
    a.nop(commit=True)
    a.flushc(41, commit=True)
    a.flushc(42, commit=True)
    a.inval(commit=True)
    a.fence(commit=True)

    # 5) Patch all 64 bytes of CMS 4.3.0#7 version string at 0x001A8674
    ver = b"20020207 23:55 ZERO-FLASH STAGE1 RV32!\x00" + bytes(25)
    assert len(ver) == 64
    a.movl(41, 0x001A8674, commit=True)
    for off in range(0, 64, 4):
        w = struct.unpack_from("<I", ver, off)[0]
        if w == 0:
            a.nop(commit=True)
            a.nop(commit=True)
            a.st32_cms_nm(41, 63, commit=True)
        else:
            a.movl(42, w, commit=True)
            a.nop(commit=True)
            a.nop(commit=True)
            a.st32_cms_nm(41, 42, commit=True)
        a.addi(41, 41, 4, commit=True)

    # 6) Flush modified 0x001A8674 lines, restore sr58 (saved in r46 by hook), FENCE + RET!
    a.fence(commit=True)
    a.movl(41, 0x001A8660, commit=True)
    a.movl(42, 0x001A8680, commit=True)
    a.movl(43, 0x001A86A0, commit=True)
    a.flushc(41, commit=True)
    a.flushc(42, commit=True)
    a.flushc(43, commit=True)
    a.mtlr(46, commit=True)
    a.fence(commit=True)
    a.ret(commit=True)

    p5, _ = a.finalize(p5_exec_va)
    assert len(p5) <= 0x1000, f"Stage-1 installer P5 ({len(p5)} B) exceeds 0x1A9000..0x1AA000 zero cave"
    assert len(p5) <= (s1_src_va - p5_src_va), f"Stage-1 installer P5 ({len(p5)} B) overlaps 0x{s1_src_va:x}"
    p5_flush_end = (p5_exec_va + len(p5) + 63) & ~63

    # In-place 0x0500B0 trampoline (200 B <= 200 B, with clean TM5800 producer->LSU spacing!):
    ah = TM5Asm()
    ah.addi(41, 40, -0x17, commit=True)
    ah.cmpi(41, 2, commit=True)
    ah.br_cc(CC_B, "go_s1", commit=True)
    ah.ret(commit=True)
    ah.label("go_s1")
    ah.mflr(46, commit=True)
    ah.movl(41, p5_src_va, commit=True)
    ah.movl(42, p5_exec_va, commit=True)
    ah.movl(43, p5_exec_va + len(p5), commit=True)
    ah.label("cp_p5")
    ah.ld32_cms(45, 41, commit=True)
    ah.addi(41, 41, 4, commit=True)
    ah.nop(commit=True)
    ah.st32_cms_nm(42, 45, commit=True)
    ah.addi(42, 42, 4, commit=True)
    ah.cmp(42, 43, commit=True)
    ah.br_cc(CC_B, "cp_p5", commit=True)
    ah.movl(42, p5_exec_va, commit=True)
    ah.fence(commit=True)
    ah.movl(43, p5_flush_end, commit=True)
    ah.label("fl_p5")
    ah.flushc(42, commit=True)
    ah.addi(42, 42, 32, commit=True)
    ah.cmp(42, 43, commit=True)
    ah.br_cc(CC_B, "fl_p5", commit=True)
    ah.inval(commit=True)
    ah.fence(commit=True)
    ah.br_abs(p5_exec_va, commit=True)
    hook_code, _ = ah.finalize(0x0500B0)

    p1, p1_body, p2 = _build_stage1_bypass_ladder(hook_code, hi_base_va)

    hi_buf = bytearray(0x0500)

    def place_hi(va: int, code: bytes) -> None:
        off = va - hi_base_va
        assert 0 <= off and off + len(code) <= len(hi_buf), f"payload @ 0x{va:x} out of range"
        hi_buf[off : off + len(code)] = code

    place_hi(p1_body_va, p1_body)
    place_hi(p2_va, p2)
    place_hi(hook_src_va, hook_code)

    s4_buf = bytearray((s1_src_va - s4_data_va) + len(stage1_code))
    s4_buf[0 : len(p5)] = p5
    s4_buf[s1_src_va - s4_data_va : (s1_src_va - s4_data_va) + len(stage1_code)] = stage1_code
    return p1, bytes(hi_buf), bytes(s4_buf)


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
    enable_fb: bool = False,
    no_wdt: bool = False,
    wdt_min: int = 0,
    enable_jit: bool = False,
    debug_vga: bool = False,
    enable_pci: bool = False,
    ram_mb: int = 64,
    fb_shadow: bool = True,
    bootargs_extra: str = "",
    enable_hw_tlb: bool = False,
    enable_hw_probe: bool = False,
    hw_tsc_time: bool = False,
) -> dict[str, object]:
    mode_id = {"probe": 0, "vliw-hello": 1, "rv32": 2, "stage1-install": 5, "rv32-wrmsr": 6}[mode]
    vliw_hello_p1, vliw_hello_hi, vliw_hello_s4 = build_vliw_hello_payload(hop_limit=hop_limit)
    stage1_install_p1, stage1_install_hi, stage1_install_s4 = build_stage1_install_payload()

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

    vbios_in_vram = bool(enable_pci and "radeon.modeset=1" in (bootargs_extra or ""))
    if vbios_in_vram:
        fb_shadow = False
    fb_offset = 0x00040000 if vbios_in_vram else 0

    use_low_ram = ram_mb > 64
    ram_guest_base = 0x00100000 if use_low_ram else RV_GUEST_BASE
    ram_size = ram_mb << 20
    ram_off = (RAM_BASE - ram_guest_base) & MASK32
    if use_low_ram:
        if fb_shadow:
            assert ram_mb <= 106, f"ram_mb={ram_mb} with fb_shadow exceeds 106 MiB below 0x06B00000 shadow"
            fb_shad_base = 0x06B00000
            fb_shad_size = 0x00300000  # 3 MiB (covers 1280x600x32, ends 0x06E00000 < 0x06EF0000 ACPI)
        else:
            assert ram_mb <= 109, f"ram_mb={ram_mb} exceeds 109 MiB below 0x06EF0000 ACPI tables"
            fb_shad_base = 0
            fb_shad_size = 0
        elf_link_addr = 0x03800000  # 56 MiB: disjoint from [0x00100000..0x037FFFFF] copy dests and < 0x06E00000
    else:
        fb_shad_base = FB_SHADOW_BASE if fb_shadow else 0
        fb_shad_size = FB_SIZE if fb_shadow else 0
        elf_link_addr = 0x00100000

    s4_deadline_s = 0 if no_wdt else (min(wdt_min, 63) * 60 if wdt_min > 0 else 60) - WDT_MARGIN_S
    stage2_labels: dict[str, int] = {}
    if mode in ("rv32", "rv32-wrmsr") or (mode == "stage1-install" and kernel_path is not None):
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
        if fdt_pa + 0x10000 > RAM_BASE + ram_size:
            raise ValueError(f"RV32 kernel + initrd + FDT exceed {ram_mb} MiB RV32 RAM window")

        bootargs = (
            ("console=tty0 earlycon=sbi console=ttyS0,115200n8 rdinit=/init"
             if enable_fb
             else "earlycon=sbi console=ttyS0,115200n8 rdinit=/init keep_bootcon")
            if is_linux
            else None
        )
        if bootargs and bootargs_extra:
            bootargs = f"{bootargs} {bootargs_extra}"
        fb_base_pa = (0x48000000 if enable_pci else 0xF0000000) + fb_offset
        fb_spec = (fb_base_pa, 1280, 600, 1280 * 4, "x8r8g8b8") if enable_fb else None
        fdt_blob = build_fdt(
            ram_base=RAM_BASE,
            ram_size=ram_size,
            initrd=(initrd_pa, initrd_pa + len(initrd_blob)),
            bootargs=bootargs,
            fb=fb_spec,
            i8042=enable_fb,
            pci=enable_pci,
            ram_guest_base=ram_guest_base,
            timebase_hz=13438281 if hw_tsc_time else 10_000_000,
        )
        k_guest_pa = (k_load_pa - ram_off) & MASK32
        initrd_guest_pa = (initrd_pa - ram_off) & MASK32
        fdt_guest_pa = (fdt_pa - ram_off) & MASK32
        if use_low_ram and fdt_guest_pa + len(fdt_blob) + 0x10000 > elf_link_addr:
            raise ValueError(
                f"RV32 copy destination end 0x{fdt_guest_pa + len(fdt_blob):x} overlaps "
                f"loader link address 0x{elf_link_addr:x}"
            )

        stage2_bin, stage2_labels = build_rv32_stage2(
            STAGE2_CODE_BASE,
            emit_com1=False,
            vga_wait_sr8=True,
            vga_text_mirror=not enable_fb,
            debug_vga=debug_vga,
            wfi_fast_forward=not (enable_fb or no_wdt or enable_pci),
            i8042_fifo=enable_fb,
            hw_reboot=enable_fb or enable_pci,
            enable_jit=enable_jit,
            enable_hw_tlb=enable_hw_tlb,
            enable_hw_probe=enable_hw_probe,
            ram_guest_base=ram_guest_base,
            ram_size=ram_size,
            fb_shadow=fb_shadow,
            fb_shadow_base=fb_shad_base,
            fb_shadow_size=fb_shad_size,
            pci_passthru=enable_pci,
            hw_tsc_time=hw_tsc_time,
            s4_deadline_s=s4_deadline_s,
        )
        stage2_pkg = build_stage2_descriptor(
            stage2_bin,
            dest_cms_addr=STAGE2_CODE_BASE,
            entry_offset=0,
            flags=STAGE2_FLAG_TAKEOVER,
            arg0=entry_pc,
            arg1=fdt_pa,
        )
        entry_shim = build_rv32_entry_shim(entry_pc=entry_pc, fdt_pa=fdt_pa, stage2_len=len(stage2_bin))

    # Printed by the loader; tools/vaio_desktop_check.py refuses images without it
    s4_note = f"s4-deadline={s4_deadline_s} s" if s4_deadline_s and "vaio_s4_cycle" in stage2_labels else ""

    # Place Stage-2 package at 0x20000 when it fits below PCI snapshot (0x40000),
    # 0x60000 when it fits below the 0xA0000 VGA hole (<= 256 KiB), or 0x800000
    # (contiguous free RAM above 1 MiB, supporting the full 1 MiB Stage-1 ceiling!).
    stage2_pkg_pa = 0x00020000
    if stage2_pkg and enable_pci and (0x00020000 + len(stage2_pkg) > LOADER_PCI_SNAPSHOT[0]):
        stage2_pkg_pa = 0x00060000
    if stage2_pkg and (stage2_pkg_pa + len(stage2_pkg) > 0x000A0000):
        stage2_pkg_pa = 0x00800000 if not use_low_ram else (ram_guest_base + ram_size)

    header_src = "\n".join([
        f"#define DEFAULT_MODE {mode_id}",
        f"#define STAGE2_PKG_GUEST_PA 0x{stage2_pkg_pa:08X}U",
        f"#define VLIW_HELLO_P1_LEN {len(vliw_hello_p1)}U",
        f"#define VLIW_HELLO_HI_VA 0x{WARM_HI_LADDER_VA:08X}U",
        f"#define VLIW_HELLO_HI_LEN {len(vliw_hello_hi)}U",
        f"#define WARM_STAGE4_DATA_VA 0x{WARM_STAGE4_DATA_VA:08X}U",
        f"#define VLIW_HELLO_S4_LEN {len(vliw_hello_s4)}U",
        f"#define STAGE1_INSTALL_P1_LEN {len(stage1_install_p1)}U",
        f"#define STAGE1_INSTALL_HI_LEN {len(stage1_install_hi)}U",
        f"#define STAGE1_INSTALL_S4_LEN {len(stage1_install_s4)}U",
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
        f"#define RV32_FB_WIDTH {1280 if enable_fb else 0}U",
        f"#define RV32_FB_HEIGHT {600 if enable_fb else 0}U",
        f"#define RV32_FB_OFFSET 0x{fb_offset:08X}U",
        f"#define RV32_VBIOS_IN_VRAM {1 if vbios_in_vram else 0}U",
        f"#define RV32_FB_SHADOW_BASE 0x{fb_shad_base:08X}U",
        f"#define RV32_PCI_PASSTHRU {1 if enable_pci else 0}U",
        f"#define RV32_NO_WATCHDOG {1 if no_wdt else 0}U",
        f'#define RV32_S4_NOTE "{s4_note}"',
        f"#define RV32_WDT_REGCC 0x{(0x80 | min(max(wdt_min, 1), 63)) if wdt_min > 0 else 0x7C:02X}U",
        "",
        _c_array("vliw_hello_p1_bin", vliw_hello_p1),
        _c_array("vliw_hello_hi_bin", vliw_hello_hi),
        _c_array("vliw_hello_s4_bin", vliw_hello_s4),
        _c_array("stage1_install_p1_bin", stage1_install_p1),
        _c_array("stage1_install_hi_bin", stage1_install_hi),
        _c_array("stage1_install_s4_bin", stage1_install_s4),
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
        ld_path.write_text(LINKER_SCRIPT_TMPL.format(link_addr=elf_link_addr), encoding="utf-8")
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

    elf_bytes = out_path.stat().st_size
    if stage2_pkg:
        # the loader copies the package to 0x20000 (no other place here): it must end below the VGA hole and
        # clear everything else the loader writes before Stage-1 takes it
        pkg_regions = {
            "RV32 kernel + bss": (k_guest_pa, k_guest_pa + len(k_blob) + k_bss),
            "RV32 initrd": (initrd_guest_pa, initrd_guest_pa + len(initrd_blob)),
            "RV32 FDT": (fdt_guest_pa, fdt_guest_pa + len(fdt_blob)),
            **({"framebuffer shadow": (fb_shad_base, fb_shad_base + fb_shad_size)} if fb_shad_base else {}),
            **({"PCI snapshot": LOADER_PCI_SNAPSHOT} if enable_pci else {}),
            "x86 loader ELF": elf_load_extent(out_path),
        }
        check_stage2_pkg_placement(stage2_pkg_pa, len(stage2_pkg), pkg_regions)
    if use_low_ram and elf_link_addr + elf_bytes >= 0x06E00000:
        raise ValueError(
            f"ELF end 0x{elf_link_addr + elf_bytes:x} approaches VAIO ACPI tables at 0x06EF0000"
        )

    return {
        "out": str(out_path),
        "bytes": elf_bytes,
        "mode": mode,
        "ram_mb": ram_mb,
        "pci": enable_pci,
        "elf_link_addr": hex(elf_link_addr),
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
    parser.add_argument("--fb", action="store_true", help="Enable 1280x600x32 Radeon M6 simple-framebuffer")
    parser.add_argument("--no-wdt", action="store_true", help="Disable Stage-2 safety watchdog (interactive demo)")
    parser.add_argument("--wdt-min", type=int, default=0, help="ALi M7101 safety watchdog timeout in minutes (1..63; 0=60s default)")
    parser.add_argument("--jit", action="store_true", help="Enable Phase 2 native RV32->TM5800 VLIW JIT")
    parser.add_argument("--hw-tlb", action="store_true", help="Enable Track D TM5800 hardware Shadow-TLB for Sv32 loads/stores")
    parser.add_argument("--hw-probe", action="store_true", help="Run Stage 1B TM5800 silicon hardware probe at Stage-2 boot")
    parser.add_argument("--hw-tsc", action="store_true", help="Drive RISC-V rdtime & timer IRQs from real TM5800 860.05MHz TSC>>6 (13.438MHz)")
    parser.add_argument("--pci", action="store_true", help="Enable Bus-0 PCI ECAM + #86a MMIO + PCI IRQ 9 -> PLIC 11")
    parser.add_argument("--ram-mb", type=int, default=64, help="RV32 RAM size in MiB (64 default; 106 with FB shadow; 109 direct)")
    parser.add_argument("--no-fb-shadow", action="store_true", help="Disable DRAM FB shadow (direct Radeon VRAM, unlocks 109 MiB)")
    parser.add_argument("--bootargs-extra", type=str, default="", help="Extra Linux kernel cmdline arguments")
    parser.add_argument("--debug-vga", action="store_true", help="Enable Stage-2 VGA text diagnostic markers & early trap dump")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = build_multiboot_elf(
        out_path=args.out,
        mode=args.mode,
        rv32_target=args.rv32_target,
        kernel_path=args.kernel,
        initrd_path=args.initrd,
        hop_limit=args.hop_limit,
        enable_fb=args.fb,
        no_wdt=args.no_wdt,
        wdt_min=args.wdt_min,
        enable_jit=args.jit,
        enable_hw_tlb=args.hw_tlb,
        enable_hw_probe=args.hw_probe,
        hw_tsc_time=args.hw_tsc,
        debug_vga=args.debug_vga,
        enable_pci=args.pci,
        ram_mb=args.ram_mb,
        fb_shadow=not args.no_fb_shadow,
        bootargs_extra=args.bootargs_extra,
    )
    print(f"[vaio_warm_boot] built {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
