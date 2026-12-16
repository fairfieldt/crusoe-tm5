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
from cms_mod_loader import CC_E, CC_NE, MASK32, TM5Asm  # noqa: E402
from rv32_cms import RAM_BASE, build_fdt  # noqa: E402
from rv32_stage2_cms import (  # noqa: E402
    RV_RAM_OFF,
    RV_RAM_SIZE,
    STAGE2_CODE_BASE,
    build_rv32_stage2,
)
from test_rv32_stage2_cms import _flatten_elf32  # noqa: E402

WARM_RESUME_PAD_VA = 0x00057070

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


def build_vliw_hello_payload(base_va: int = WARM_RESUME_PAD_VA) -> bytes:
    """Build native TM5800 VLIW code at CMS 0x057070 printing a banner to VGA 0xB8000 + COM1."""
    msg = b"*** HELLO FROM NATIVE TM5800 VLIW! (ZERO FLASH WARM RESET) ***"
    a = TM5Asm()
    # r20 = 0x000B8000 (VGA text row 12, col 8 -> +1936 bytes)
    # r21 = 0x03F8 (COM1)
    # r22 = 0x1E00 (bright yellow on blue attribute)
    a.movl(20, 0x000B8000 + 12 * 160 + 8 * 2)
    a.movl(21, 0x03F8)
    # Clear row 11, 12, 13 to blue banner background (0x1F20)
    a.movl(23, 0x000B8000 + 11 * 160)
    a.movl(24, 0x1F20)
    a.movl(25, 240)
    a.label("clr")
    a.lsu((0x44 << 20) | (8 << 14) | (24 << 8) | (23 << 2) | 2, commit=True)  # st16_phys
    a.addi(23, 23, 2)
    a.addi(25, 25, -1)
    a.cmpi(25, 0)
    a.br_cc(CC_NE, "clr")

    # Emit each character of msg to VGA 0xB8000 (sel=8) + COM1 0x3f8 (sel=10)
    for ch in msg:
        a.movl(22, 0x1E00 | ch)
        a.lsu((0x44 << 20) | (8 << 14) | (22 << 8) | (20 << 2) | 2, commit=True)
        a.out8(21, 22, commit=True)
        a.addi(20, 20, 2)
    a.movl(22, 0x0D)
    a.out8(21, 22, commit=True)
    a.movl(22, 0x0A)
    a.out8(21, 22, commit=True)
    a.label("spin")
    a.br("spin", commit=True)
    code, _ = a.finalize(base_va)
    return code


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
    # Flush I-cache lines covering Stage-2 (FLUSHC op=0x024, 32-byte stride)
    a.movl(38, stage2_base)
    a.movl(39, (stage2_base + stage2_len + 0x1F) & ~0x1F)
    a.label("flush_ic")
    a.lsu((0x024 << 20) | (12 << 14) | (38 << 2), commit=True)
    a.addi(38, 38, 32)
    a.cmp(38, 39)
    a.br_cc(CC_NE, "flush_ic")
    # Stage-2 ABI: r40=rv32_entry_pc, r41=rv32_fdt_pa, r42=dest, r43=0, r44=2 (takeover)
    a.movl(40, entry_pc)
    a.movl(41, fdt_pa)
    a.movl(42, stage2_base)
    a.mov(43, 63)
    a.addi(44, 63, 2)
    # Branch directly to STAGE2_CODE_BASE (0x00400000)
    a._br_raw(0x80000000 | ((stage2_base >> 3) & 0x001FFFFF), commit=True)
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
) -> dict[str, object]:
    mode_id = {"probe": 0, "vliw-hello": 1, "rv32": 2}[mode]
    vliw_hello = build_vliw_hello_payload()

    stage2_bin = b""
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

    if mode == "rv32":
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
        entry_shim = build_rv32_entry_shim(entry_pc=entry_pc, fdt_pa=fdt_pa)

    header_src = "\n".join([
        f"#define DEFAULT_MODE {mode_id}",
        f"#define VLIW_HELLO_LEN {len(vliw_hello)}U",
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
        _c_array("vliw_hello_bin", vliw_hello),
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
        "vliw_hello_bytes": len(vliw_hello),
        "stage2_bytes": len(stage2_bin),
        "entry_pc": hex(entry_pc),
        "fdt_pa": hex(fdt_pa),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("probe", "vliw-hello", "rv32"), default="probe")
    parser.add_argument("--rv32-target", choices=("dross", "linux"), default="dross")
    parser.add_argument("--kernel", type=Path, default=None)
    parser.add_argument("--initrd", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = build_multiboot_elf(
        out_path=args.out,
        mode=args.mode,
        rv32_target=args.rv32_target,
        kernel_path=args.kernel,
        initrd_path=args.initrd,
    )
    print(f"[vaio_warm_boot] built {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
