#!/usr/bin/env python3
"""Boot a real RV32GC Linux 6.12.20 kernel + BusyBox initramfs on Verilator TM5 RTL.

Loads the native TM5 VLIW Stage-2 RV32GC+Sv32+OpenSBI CMS (including Sony `RDCSR sr8`
pacing) + RV32GC Linux 6.12.20 kernel + BusyBox initramfs + FDT into either:
  - `build/tm5-rtl/tm5-rtl-sim` (pipelined `tm5_core` + Sony CSRs + 80-bit x87 FPU)
  - `build/tm5-rtl/tm5-axi-sim` (full `tm5_axi_top` SoC with 64 KiB L1I + 64 KiB 2-way WB L1D + AXI4 DDR4)

Can read either a pre-packed Multiboot ELF (`vaio-rv32-linux.elf`) or standalone
`--kernel vmlinux-rv32 --initrd initramfs-rv32.cpio`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tm5"))

from rv32_cms import RAM_BASE, build_fdt
from rv32_stage2_cms import RV_RAM_SIZE, STAGE2_CODE_BASE, build_rv32_stage2
from test_rv32_stage2_cms import _flatten_elf32


def extract_warm_elf(elf_path: Path) -> dict[str, object]:
    """Extract embedded stage2 CMS, flattened Linux kernel, initrd, FDT, and load PAs."""
    elf = elf_path.read_bytes()
    e_shoff, = struct.unpack_from("<I", elf, 32)
    e_shentsize, e_shnum, _ = struct.unpack_from("<HHH", elf, 46)
    shs = [struct.unpack_from("<10I", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    blobs: dict[str, bytes] = {}
    for sh in shs:
        if sh[1] == 2:  # SHT_SYMTAB
            sym_off, sym_sz, sym_link, sym_entsz = sh[4], sh[5], sh[6], sh[9]
            strtab = elf[shs[sym_link][4] : shs[sym_link][4] + shs[sym_link][5]]
            for o in range(0, sym_sz, sym_entsz):
                st_name, st_val, st_size, _, _, st_shndx = struct.unpack_from("<IIIBBH", elf, sym_off + o)
                nm = strtab[st_name : strtab.index(0, st_name)].decode()
                if nm in ("stage2_cms_bin", "rv32_kernel_bin", "rv32_initrd_bin",
                          "rv32_fdt_bin", "rv32_entry_shim_bin"):
                    sec = shs[st_shndx]
                    foff = sec[4] + (st_val - sec[3])
                    blobs[nm] = elf[foff : foff + st_size]

    # Parse entry_pc (movl r40, ...) and fdt_pa (movl r41, ...) from entry shim
    shim = blobs["rv32_entry_shim_bin"]
    entry_pc, fdt_pa = 0x80400000, 0x806EF000
    for off in range(0, len(shim), 8):
        a, b = struct.unpack_from("<2I", shim, off)
        op = (b >> 20) & 0x1FF
        d = (b >> 14) & 63
        if op == 0x183 and d == 40:
            entry_pc = a
        elif op == 0x183 and d == 41:
            fdt_pa = a

    # Parse linux,initrd-start from FDT
    fdt = blobs["rv32_fdt_bin"]
    off_struct, off_str = struct.unpack_from(">II", fdt, 8)
    initrd_pa = 0x806A3000
    p = off_struct
    while p < len(fdt):
        tok, = struct.unpack_from(">I", fdt, p)
        p += 4
        if tok == 1:
            p = (fdt.index(0, p) + 4) & ~3
        elif tok == 3:
            plen, nameoff = struct.unpack_from(">II", fdt, p)
            p += 8
            pname = fdt[off_str + nameoff : fdt.index(0, off_str + nameoff)].decode()
            pval = fdt[p : p + plen]
            p = (p + plen + 3) & ~3
            if pname == "linux,initrd-start" and len(pval) == 4:
                initrd_pa, = struct.unpack(">I", pval)
        elif tok == 9:
            break

    return {
        "cms": blobs["stage2_cms_bin"],
        "kernel": blobs["rv32_kernel_bin"],
        "initrd": blobs["rv32_initrd_bin"],
        "fdt": fdt,
        "entry_pc": entry_pc,
        "kernel_load": 0x80400000,
        "initrd_load": initrd_pa,
        "fdt_pa": fdt_pa,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sim", nargs="?",
                    default=str(ROOT / "build" / "tm5-rtl" / "tm5-rtl-sim"))
    ap.add_argument("--warm-elf", type=Path,
                    default=Path(os.environ.get("TM5_LINUX_ELF",
                                                "/Users/fairfieldt/dev/crusoe-tm5/build/vaio-rv32-linux.elf")))
    ap.add_argument("--kernel", type=Path, default=None, help="Standalone ELF32 vmlinux-rv32")
    ap.add_argument("--initrd", type=Path, default=None, help="Standalone initramfs-rv32.cpio")
    ap.add_argument("--budget", type=int, default=2_500_000_000)
    ap.add_argument("--stop-marker", default="=== RV32 LINUX BOOT PASSED ===")
    ap.add_argument("--rd-lat", type=int, default=None)
    ap.add_argument("--wr-lat", type=int, default=None)
    ap.add_argument("--progress", type=int, default=0)
    args = ap.parse_args()

    if args.kernel and args.initrd:
        cms_bin, _ = build_rv32_stage2(STAGE2_CODE_BASE)
        entry_pc, k_load, k_blob, k_bss = _flatten_elf32(
            args.kernel.read_bytes(), ram_base=RAM_BASE, load_offset=0x00400000
        )
        initrd_bin = args.initrd.read_bytes()
        k_end = (k_load + len(k_blob) + k_bss + 0xFFF) & ~0xFFF
        initrd_pa = (k_end + 0x10000) & ~0xFFF
        fdt_pa = (initrd_pa + len(initrd_bin) + 0x10000) & ~0xFFF
        fdt_bin = build_fdt(
            ram_base=RAM_BASE,
            ram_size=RV_RAM_SIZE,
            initrd=(initrd_pa, initrd_pa + len(initrd_bin)),
            bootargs="earlycon=sbi console=ttyS0,115200n8 rdinit=/init keep_bootcon",
        )
        pkg = {
            "cms": cms_bin, "kernel": k_blob, "initrd": initrd_bin, "fdt": fdt_bin,
            "entry_pc": entry_pc, "kernel_load": k_load, "initrd_load": initrd_pa, "fdt_pa": fdt_pa,
        }
    else:
        if not args.warm_elf.is_file():
            raise FileNotFoundError(f"RV32 Linux image not found: {args.warm_elf}")
        pkg = extract_warm_elf(args.warm_elf)

    print(f"Booting RV32GC Linux 6.12.20 on {Path(args.sim).name}: "
          f"cms={len(pkg['cms'])}B kernel={len(pkg['kernel'])}B@{pkg['kernel_load']:#x} "
          f"initrd={len(pkg['initrd'])}B@{pkg['initrd_load']:#x} "
          f"fdt={len(pkg['fdt'])}B@{pkg['fdt_pa']:#x} entry={pkg['entry_pc']:#x}")

    with tempfile.TemporaryDirectory(prefix="tm5-linux-rtl-") as tmp:
        td = Path(tmp)
        cms_p = td / "cms.bin"
        k_p = td / "kernel.bin"
        rd_p = td / "initrd.bin"
        fdt_p = td / "fdt.bin"
        cms_p.write_bytes(pkg["cms"])
        k_p.write_bytes(pkg["kernel"])
        rd_p.write_bytes(pkg["initrd"])
        fdt_p.write_bytes(pkg["fdt"])

        cmd = [
            args.sim,
            "--stage2", str(cms_p),
            "--rv32", str(k_p),
            "--rv32-load", hex(pkg["kernel_load"]),
            "--rv32-entry", hex(pkg["entry_pc"]),
            "--initrd", str(rd_p),
            "--initrd-load", hex(pkg["initrd_load"]),
            "--fdt", str(fdt_p),
            "--rv32-fdt", hex(pkg["fdt_pa"]),
            "--budget", str(args.budget),
            "--stop-marker", args.stop_marker,
            "--echo-uart",
        ]
        if args.rd_lat is not None:
            cmd += ["--rd-lat", str(args.rd_lat)]
        if args.wr_lat is not None:
            cmd += ["--wr-lat", str(args.wr_lat)]
        if args.progress > 0 and Path(args.sim).name == "tm5-rtl-sim":
            cmd += ["--progress", str(args.progress)]

        # Stream stdout live while forwarding stderr live (and capturing stdout for assertions)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        out_chunks: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            out_chunks.append(line)
        rc = proc.wait()
        uart_txt = "".join(out_chunks)

        if rc != 0:
            raise AssertionError(f"Linux RTL boot exited rc={rc}")
        needles = ["Linux version 6.12.20", args.stop_marker]
        if args.stop_marker == "=== RV32 LINUX BOOT PASSED ===":
            needles += ["Unpacking initramfs...", "hello from rv32 busybox sh: 42"]
        for needle in needles:
            if needle not in uart_txt:
                raise AssertionError(f"Missing expected Linux boot output: {needle!r}")

    print("\nLINUX 6.12.20 RV32GC + BUSYBOX BOOT ON SYNTHESIZABLE TM5 RTL PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
