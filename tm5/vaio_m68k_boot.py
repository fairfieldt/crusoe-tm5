#!/usr/bin/env python3
"""Build zero-flash Multiboot1 ELF32 loaders for Motorola 68000 / Macintosh Plus
on real Sony VAIO PCG-C1MSX Transmeta Crusoe TM5800 silicon.

Reuses the proven zero-flash 2-pass Stage-1 + WRMSR `0x8086C0DF` launcher
(`vaio_warm_loader.c`) with:
  - Mandatory `audit_tm5_blob` real-silicon hazard verification before linking
  - Mandatory ALi M7101 hardware safety watchdog (`--wdt-min`, default 60s)
  - The run ends in an S4 power cycle back to netboot: 15 s after the program, at the latest 20 s before the watchdog
  - LongRun 867 MHz boost, OHCI SMM handoff, i8042 prep
  - 80x25 VGA text mode (`fib-test`) or native Radeon M6 1280x600x32 (`mac-qmark`, `mac-sys6`)

Stage on the VAIO netboot agent ONLY via:
  curl -fsS -X POST --data-binary @/tmp/vaio-m68k.elf \
    "http://192.168.77.2:8099/stage-cycle?once=2&next=netboot&args=mode=stage1-install"
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cms_mod_loader import (  # noqa: E402
    LOADER_AUDIO_RING,
    STAGE2_FLAG_TAKEOVER,
    STAGE2_PKG_LOW_PA,
    build_stage2_descriptor,
    check_stage2_pkg_placement,
    elf_load_extent,
    stage2_pkg_guest_pa,
)
from m68k_asm import A, D, M68kAsm, abs_l, disp, ind, post, pre  # noqa: E402
from m68k_jit_vliw import emit_m68k_jit  # noqa: E402
from m68k_stage2_bus import (  # noqa: E402
    CFG_FLAG_ENABLE_JIT,
    CFG_FLAG_HW_TSC,
    CFG_FLAG_NO_QEMU_EXIT,
    CFG_FLAG_QUIET_COM1,
    CFG_FLAG_REALTIME_VBL,
    CFG_FLAG_VGA_TEXT_LOG,
    CFG_FLAG_WARMSTART,
    MAC_CONFIG_GUEST_ADDR,
    MAC_GUEST_DISK_BASE,
    MAC_GUEST_RAM_BASE,
    MAC_GUEST_ROM_BASE,
    STAGE2_CODE_BASE,
)
from m68k_stage2_cms import build_m68k_stage2_binary, build_mac_config  # noqa: E402
from mac_plus import patch_rom_screen_size, patch_rom_sony_driver  # noqa: E402
from rv32_stage2_s4 import WDT_MARGIN_S  # noqa: E402
from vaio_warm_boot import (  # noqa: E402
    LINKER_SCRIPT_TMPL,
    WARM_HI_LADDER_VA,
    WARM_STAGE4_DATA_VA,
    _c_array,
    build_stage1_install_payload,
    build_vliw_hello_payload,
)

DEFAULT_VMAC_ROM = Path("/Users/fairfieldt/dev/pack9-code-tools/emulator-envs/system6-lsc/mvm/vMac.ROM")
DEFAULT_SYS6_DISK = Path("/Users/fairfieldt/dev/pack9-code-tools/emulator-envs/system6-lsc/mvm/disk1.dsk")
VAIO_RADEON_FB_PHYS = 0xF0000000
VAIO_RADEON_WIDTH = 1280
VAIO_RADEON_HEIGHT = 600
VAIO_RADEON_STRIDE = VAIO_RADEON_WIDTH * 4  # 5120 bytes
VAIO_MAX_AGENT_UPLOAD = 24 * 1024 * 1024
# Stage-2 package when it does not fit at 0x20000 below the VGA hole: between the Mac ROM (0x01400000) and
# the in-DRAM disk (0x02000000); the loader's ELF sits at 1 MiB or 0x05100000
MAC_STAGE2_PKG_HIGH_PA = 0x01800000
VAIO_ACPI_SAFE_LIMIT = 0x06E00000


def _audit_stage2_blob(name: str, blob: bytes) -> dict[str, int]:
    """Run real-silicon TM5800 static hazard audit (imported from main repo or worktree)."""
    candidates = [
        HERE,
        Path("/Users/fairfieldt/dev/crusoe-tm5/tm5"),
    ]
    for p in candidates:
        if (p / "test_vaio_real_silicon_audit.py").exists():
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            from test_vaio_real_silicon_audit import audit_tm5_blob  # type: ignore

            return audit_tm5_blob(name, blob)
    raise RuntimeError("test_vaio_real_silicon_audit.py not found; refusing unaudited silicon build!")


def build_fib_probe_ram() -> tuple[bytes, int, int]:
    """Build a self-contained 68000 validation program for real TM5800 silicon Probe 1.

    Computes:
      D0 = recursive_fib(12)  = 144       (0x00000090)
      D1 = factorial(10)      = 3,628,800 (0x00375F00)
      D2 = sum(1..100)        = 5,050     (0x000013BA)
      D3 = QuickDraw Line-A   = 0x0000A893 (proves Mac Toolbox A-trap vector 10!)
      A7 = 0x00010000
    Then executes `STOP #$2700`.
    """
    a = M68kAsm(org=0x0400)
    # 1) Set Line-A trap vector (vector 10 @ 0x0028) to our handler
    a.lea(abs_l("linea_handler"), A(0))
    a.move("l", A(0), abs_l(0x0028))

    # 2) Compute recursive_fib(12) -> D4
    a.moveq(12, D(0))
    a.bsr("fib")
    a.move("l", D(0), D(4))

    # 3) Compute factorial(10) -> D5 (32x16 multiply via MULU + SWAP)
    a.moveq(1, D(5))
    a.moveq(10, D(6))
    a.label("fact_loop")
    a.move("l", D(5), D(0))
    a.swap(D(0))
    a.mulu(D(6), D(0))
    a.swap(D(0))
    a.andi("l", 0xFFFF0000, D(0))
    a.mulu(D(6), D(5))
    a.add("l", D(0), D(5))
    a.subq("l", 1, D(6))
    a.bcc("ne", "fact_loop")

    # 4) Compute sum(1..100) -> D2
    a.moveq(0, D(2))
    a.moveq(100, D(6))
    a.label("sum_loop")
    a.add("l", D(6), D(2))
    a.subq("l", 1, D(6))
    a.bcc("ne", "sum_loop")

    # 5) Fire Macintosh QuickDraw Line-A trap 0xA893 (_FillRect) -> handler stores opcode in D3!
    a.moveq(0, D(3))
    a.line_a(0xA893)

    # 6) Place results in D0..D3 and STOP #$2700
    a.move("l", D(4), D(0))   # D0 = 0x00000090 (144)
    a.move("l", D(5), D(1))   # D1 = 0x00375F00 (3,628,800)
    # D2 = 0x000013BA (5,050), D3 = 0x0000A893
    a.stop(0x2700)

    # Recursive Fibonacci: D0 = fib(D0), uses stack + BSR + RTS
    a.label("fib")
    a.cmpi("l", 2, D(0))
    a.bcc("lt", "fib_base")
    a.move("l", D(1), pre(7))       # push D1
    a.move("l", D(0), pre(7))       # push n
    a.subq("l", 1, D(0))
    a.bsr("fib")
    a.move("l", D(0), D(1))         # D1 = fib(n-1)
    a.move("l", post(7), D(0))      # pop n
    a.subq("l", 2, D(0))
    a.move("l", D(1), pre(7))       # push fib(n-1)
    a.bsr("fib")                    # D0 = fib(n-2)
    a.move("l", post(7), D(1))      # pop fib(n-1)
    a.add("l", D(1), D(0))          # D0 = fib(n-1) + fib(n-2)
    a.move("l", post(7), D(1))      # restore D1
    a.label("fib_base")
    a.rts()

    # Line-A trap handler: reads trapped opcode at stacked PC (2(SP)), stores in D3, advances PC += 2, RTE
    a.label("linea_handler")
    a.movea("l", disp(2, 7), A(1))  # A1 = stacked PC (at 2(A7))
    a.moveq(0, D(3))
    a.move("w", ind(1), D(3))       # D3.w = opcode (0xA893)
    a.addq("l", 2, A(1))            # A1 += 2
    a.move("l", A(1), disp(2, 7))   # store updated PC back to 2(A7)
    a.rte()

    code = a.assemble()
    ram = bytearray(0x1000)
    struct.pack_into(">II", ram, 0, 0x00010000, 0x00000400)
    ram[0x0400 : 0x0400 + len(code)] = code
    return bytes(ram), 0x00000400, 0x00010000


def pack_sparse_disk(disk_bytes: bytes) -> tuple[bytes, int, int]:
    """Pack a raw disk image into (bitmap + non-zero 512B blocks) for fast loader unpacking."""
    assert len(disk_bytes) % 512 == 0
    n_blocks = len(disk_bytes) // 512
    bm_len = (n_blocks + 7) // 8
    # Pad bitmap length to 4-byte alignment so uint32_t *src is aligned
    bm_len_aligned = (bm_len + 3) & ~3
    bm = bytearray(bm_len_aligned)
    chunks: list[bytes] = []
    nz_count = 0
    for blk in range(n_blocks):
        sec = disk_bytes[blk * 512 : (blk + 1) * 512]
        if any(sec):
            bm[blk >> 3] |= 1 << (blk & 7)
            chunks.append(sec)
            nz_count += 1
    packed = bytes(bm) + b"".join(chunks)
    return packed, n_blocks, bm_len_aligned


def build_bench_ram(*, quick: bool = False) -> tuple[bytes, int, int]:
    """Compile tools/vaio_bench_m68k.c with m68k-elf-gcc -m68000 -O2 into 4 MiB RAM image."""
    repo_root = Path(__file__).resolve().parent.parent
    c_src = repo_root / "tools" / "vaio_bench_m68k.c"
    ld_src = repo_root / "tools" / "vaio_bench_m68k.ld"
    if not c_src.exists() or not ld_src.exists():
        raise FileNotFoundError(f"Missing m68k benchmark sources: {c_src}, {ld_src}")
    with tempfile.TemporaryDirectory(prefix="m68k_bench_") as td:
        elf = Path(td) / "vaio_bench_m68k.elf"
        raw = Path(td) / "vaio_bench_m68k.bin"
        cc = [
            "m68k-elf-gcc", "-m68000", "-O2", "-ffreestanding", "-nostdlib",
            f"-DBENCH_QUICK={1 if quick else 0}",
            "-T", str(ld_src), str(c_src), "-lgcc", "-o", str(elf),
        ]
        res = subprocess.run(cc, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"m68k-elf-gcc failed:\n{res.stderr}\n{res.stdout}")
        res2 = subprocess.run(
            ["m68k-elf-objcopy", "-O", "binary", str(elf), str(raw)],
            capture_output=True, text=True,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"m68k-elf-objcopy failed:\n{res2.stderr}")
        code = raw.read_bytes()
    ram = bytearray(0x400 + len(code))
    struct.pack_into(">II", ram, 0, 0x00080000, 0x00000400)
    ram[0x400 : 0x400 + len(code)] = code
    return bytes(ram), 0x00000400, 0x00080000


def build_vaio_m68k_elf(
    *,
    target: str,
    out_path: Path,
    enable_jit: bool = False,
    realtime_vbl: bool = True,
    use_pit_vbl: bool = False,
    radeon_2d: bool = False,
    enable_audio: bool = True,
    audio_eapd_inv: bool = False,
    d_drive_file: str | None = None,
    no_fallback_disk: bool = False,
    quick: bool = False,
    wdt_min: int = 0,
    width: int = 1280,
    height: int = 600,
    rom_path: Path = DEFAULT_VMAC_ROM,
    disk_path: Path = DEFAULT_SYS6_DISK,
) -> dict[str, object]:
    """Assemble audited Stage-2 m68k CMS + link zero-flash Multiboot1 ELF32 for real VAIO."""
    vliw_hello_p1, vliw_hello_hi, vliw_hello_s4 = build_vliw_hello_payload(hop_limit=4)
    stage1_install_p1, stage1_install_hi, stage1_install_s4 = build_stage1_install_payload()

    wdt_s = min(max(wdt_min, 1), 63) * 60
    stage2_bin, syms = build_m68k_stage2_binary(
        emit_jit_fn=emit_m68k_jit if enable_jit else None,
        s4_deadline_s=wdt_s - WDT_MARGIN_S,
    )
    audit_stats = _audit_stage2_blob(f"m68k-{target}{'-jit' if enable_jit else ''}", stage2_bin)

    stage2_pkg = build_stage2_descriptor(
        stage2_bin,
        dest_cms_addr=STAGE2_CODE_BASE,
        entry_offset=0,
        flags=STAGE2_FLAG_TAKEOVER,
        arg0=0,
        arg1=0,
    )

    sparse_disk_bytes = b""
    sparse_disk_blocks = 0
    sparse_disk_bm_len = 0

    if target == "fib-test":
        enable_fb = False
        ram_blob, init_pc, init_sp = build_fib_probe_ram()
        ram_bss = (4 * 1024 * 1024) - len(ram_blob)
        rom_blob = b""
        flags = CFG_FLAG_QUIET_COM1 | CFG_FLAG_VGA_TEXT_LOG | CFG_FLAG_NO_QEMU_EXIT
        if enable_jit:
            flags |= CFG_FLAG_ENABLE_JIT
        cfg_blob = build_mac_config(
            mode=0,
            flags=flags,
            max_insns=500_000,
            vbl_every=25_000,
            vga_mode=0,
            init_pc=init_pc,
            init_sp=init_sp,
        )
        elf_link_addr = 0x00100000
    elif target == "bench":
        enable_fb = False
        ram_blob, init_pc, init_sp = build_bench_ram(quick=quick)
        ram_bss = (4 * 1024 * 1024) - len(ram_blob)
        rom_blob = b""
        flags = CFG_FLAG_QUIET_COM1 | CFG_FLAG_VGA_TEXT_LOG | CFG_FLAG_NO_QEMU_EXIT
        flags |= CFG_FLAG_REALTIME_VBL if use_pit_vbl else CFG_FLAG_HW_TSC
        if enable_jit:
            flags |= CFG_FLAG_ENABLE_JIT
        cfg_blob = build_mac_config(
            mode=0,
            flags=flags,
            max_insns=0,
            vbl_every=25_000,
            vga_mode=0,
            init_pc=init_pc,
            init_sp=init_sp,
        )
        elf_link_addr = 0x00100000
    elif target in ("mac-qmark", "mac-sys6", "mac-diag"):
        enable_fb = (target != "mac-diag")
        if not rom_path.exists():
            raise FileNotFoundError(f"Mac Plus ROM not found: {rom_path}")
        rom_raw = rom_path.read_bytes()
        rom_patched = patch_rom_sony_driver(rom_raw)
        if (width, height) != (512, 342):
            rom_patched, fb_mac_addr = patch_rom_screen_size(rom_patched, width=width, height=height)
        else:
            fb_mac_addr = 0x003FA700
        rom_blob = rom_patched
        ram_blob = bytes(4096)  # small non-zero len so loader copies & zeroes full 4 MiB Mac RAM!
        ram_bss = (4 * 1024 * 1024) - len(ram_blob)

        # Center smaller screens inside 1280x600 Radeon M6 FB; fullscreen if 1280x600
        x_off = max(0, (VAIO_RADEON_WIDTH - width) // 2)
        y_off = max(0, (VAIO_RADEON_HEIGHT - height) // 2)
        fb_phys = VAIO_RADEON_FB_PHYS + y_off * VAIO_RADEON_STRIDE + x_off * 4

        disk_mode = 0
        disk_base = 0
        disk_blocks = 0
        elf_link_addr = 0x00100000

        if target == "mac-sys6":
            if d_drive_file:
                disk_mode = 4  # Extent-confined D: drive NTFS 3.1 file via ATA PIO LBA28!
                if not no_fallback_disk and disk_path.exists():
                    raw_disk = disk_path.read_bytes()
                    sparse_disk_bytes, sparse_disk_blocks, sparse_disk_bm_len = pack_sparse_disk(raw_disk)
                    disk_base = MAC_GUEST_DISK_BASE
                    disk_blocks = sparse_disk_blocks
                    elf_link_addr = 0x05100000
                else:
                    disk_base = 0
                    disk_blocks = 0
                    elf_link_addr = 0x00100000
            else:
                if not disk_path.exists():
                    raise FileNotFoundError(f"System 6 disk not found: {disk_path}")
                raw_disk = disk_path.read_bytes()
                sparse_disk_bytes, sparse_disk_blocks, sparse_disk_bm_len = pack_sparse_disk(raw_disk)
                disk_mode = 1  # in-DRAM disk @ MAC_GUEST_DISK_BASE (0x02000000)
                disk_base = MAC_GUEST_DISK_BASE
                disk_blocks = sparse_disk_blocks
                # Link above 40 MiB unpacked disk [0x02000000..0x047FFFFF] and FB shadow [0x05000000..0x050FFFFF]
                elf_link_addr = 0x05100000

        flags = CFG_FLAG_WARMSTART | CFG_FLAG_QUIET_COM1 | CFG_FLAG_NO_QEMU_EXIT
        if target == "mac-diag":
            flags |= CFG_FLAG_VGA_TEXT_LOG
        elif realtime_vbl:
            flags |= CFG_FLAG_REALTIME_VBL if use_pit_vbl else CFG_FLAG_HW_TSC
        if enable_jit:
            flags |= CFG_FLAG_ENABLE_JIT
        cfg_blob = build_mac_config(
            mode=1,
            flags=flags,
            max_insns=50_000 if target == "mac-diag" else 0,
            vbl_every=25_000,
            disk_mode=disk_mode,
            disk_base=disk_base,
            disk_blocks=disk_blocks,
            fb_width=width,
            fb_height=height,
            fb_mac_addr=fb_mac_addr,
            vga_mode=0 if target == "mac-diag" else (4 if radeon_2d else 3),
            fb_phys=fb_phys,
            fb_stride=VAIO_RADEON_STRIDE,
        )
    else:
        raise ValueError(f"Unknown target: {target}")

    wdt_regcc = (0x80 | min(max(wdt_min, 1), 63)) if wdt_min > 0 else 0x7C  # 0x7C = 60s default!

    # where the loader leaves the Stage-2 package for Stage-1 (0x20000 unless it would reach the VGA hole)
    audio_on = enable_audio and target in ("mac-qmark", "mac-sys6")
    pkg_regions = {
        "boot config": (MAC_CONFIG_GUEST_ADDR, MAC_CONFIG_GUEST_ADDR + len(cfg_blob)),
        "Mac RAM": (MAC_GUEST_RAM_BASE, MAC_GUEST_RAM_BASE + len(ram_blob) + ram_bss),
        "Mac ROM": (MAC_GUEST_ROM_BASE, MAC_GUEST_ROM_BASE + len(rom_blob)),
        **({"in-DRAM disk": (MAC_GUEST_DISK_BASE, MAC_GUEST_DISK_BASE + sparse_disk_blocks * 512)}
           if sparse_disk_blocks else {}),
        **({"audio ring": LOADER_AUDIO_RING} if audio_on else {}),
    }
    pkg_pa = stage2_pkg_guest_pa(len(stage2_pkg), MAC_STAGE2_PKG_HIGH_PA)
    check_stage2_pkg_placement(pkg_pa, len(stage2_pkg), pkg_regions)

    header_lines = [
        "#define DEFAULT_MODE 5",
        f"#define VLIW_HELLO_P1_LEN {len(vliw_hello_p1)}U",
        f"#define VLIW_HELLO_HI_VA 0x{WARM_HI_LADDER_VA:08X}U",
        f"#define VLIW_HELLO_HI_LEN {len(vliw_hello_hi)}U",
        f"#define WARM_STAGE4_DATA_VA 0x{WARM_STAGE4_DATA_VA:08X}U",
        f"#define VLIW_HELLO_S4_LEN {len(vliw_hello_s4)}U",
        f"#define STAGE1_INSTALL_P1_LEN {len(stage1_install_p1)}U",
        f"#define STAGE1_INSTALL_HI_LEN {len(stage1_install_hi)}U",
        f"#define STAGE1_INSTALL_S4_LEN {len(stage1_install_s4)}U",
        f"#define STAGE2_PKG_LEN {len(stage2_pkg)}U",
        *([f"#define STAGE2_PKG_GUEST_PA 0x{pkg_pa:08X}U"] if pkg_pa != STAGE2_PKG_LOW_PA else []),
        "#define RV32_ENTRY_SHIM_LEN 0U",
        f"#define STAGE2_CMS_LEN {len(stage2_bin)}U",
        f"#define RV32_KERNEL_LEN {len(ram_blob)}U",
        f"#define RV32_KERNEL_BSS_LEN {ram_bss}U",
        f"#define RV32_KERNEL_GUEST_PA 0x{MAC_GUEST_RAM_BASE:08X}U",
        f"#define RV32_INITRD_LEN {len(rom_blob)}U",
        f"#define RV32_INITRD_GUEST_PA 0x{MAC_GUEST_ROM_BASE:08X}U",
        f"#define RV32_FDT_LEN {len(cfg_blob)}U",
        f"#define RV32_FDT_GUEST_PA 0x{MAC_CONFIG_GUEST_ADDR:08X}U",
        f"#define RV32_FB_WIDTH {VAIO_RADEON_WIDTH if enable_fb else 0}U",
        f"#define RV32_FB_HEIGHT {VAIO_RADEON_HEIGHT if enable_fb else 0}U",
        "#define RV32_FB_OFFSET 0x00000000U",
        "#define RV32_VBIOS_IN_VRAM 0U",
        "#define RV32_FB_SHADOW_BASE 0x00000000U",
        "#define RV32_PCI_PASSTHRU 0U",
        "#define RV32_NO_WATCHDOG 0U",
        f"#define RV32_WDT_REGCC 0x{wdt_regcc:02X}U",
    ]
    if enable_audio and target in ("mac-qmark", "mac-sys6"):
        header_lines.append("#define M68K_AUDIO_ENABLE 1")
        if audio_eapd_inv:
            header_lines.append("#define M68K_AUDIO_EAPD_INV 1")
    if d_drive_file and target == "mac-sys6":
        safe_rel = d_drive_file.replace("\\", "/").strip("/")
        header_lines.append(f'#define M68K_D_DRIVE_FILE "{safe_rel}"')
    if sparse_disk_blocks > 0:
        header_lines.extend([
            f"#define M68K_SPARSE_DISK_BLOCKS {sparse_disk_blocks}U",
            f"#define M68K_SPARSE_DISK_BM_LEN {sparse_disk_bm_len}U",
            f"#define M68K_SPARSE_DISK_GUEST_PA 0x{MAC_GUEST_DISK_BASE:08X}U",
            "extern const uint8_t m68k_sparse_disk_bin[];",
        ])
    header_lines.extend([
        "",
        _c_array("vliw_hello_p1_bin", vliw_hello_p1),
        _c_array("vliw_hello_hi_bin", vliw_hello_hi),
        _c_array("vliw_hello_s4_bin", vliw_hello_s4),
        _c_array("stage1_install_p1_bin", stage1_install_p1),
        _c_array("stage1_install_hi_bin", stage1_install_hi),
        _c_array("stage1_install_s4_bin", stage1_install_s4),
        _c_array("stage2_pkg_bin", stage2_pkg),
        _c_array("rv32_entry_shim_bin", b""),
        _c_array("stage2_cms_bin", stage2_bin),
        _c_array("rv32_kernel_bin", ram_blob),
        _c_array("rv32_initrd_bin", rom_blob),
        _c_array("rv32_fdt_bin", cfg_blob),
    ])
    header_src = "\n".join(header_lines)

    zig = shutil.which("zig")
    if not zig:
        raise RuntimeError("zig is required to compile vaio_warm_loader.c")

    c_src = HERE / "vaio_warm_loader.c"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vaio-m68k-") as td:
        td_path = Path(td)
        (td_path / "vaio_warm_payloads.h").write_text(header_src, encoding="utf-8")
        ld_path = td_path / "linker.ld"
        ld_path.write_text(LINKER_SCRIPT_TMPL.format(link_addr=elf_link_addr), encoding="utf-8")
        extra_srcs: list[str] = []
        if sparse_disk_blocks > 0:
            bin_path = td_path / "sparse_disk.bin"
            bin_path.write_bytes(sparse_disk_bytes)
            asm_path = td_path / "sparse_disk.S"
            asm_path.write_text(
                ".section .rodata\n"
                ".balign 16\n"
                ".global m68k_sparse_disk_bin\n"
                "m68k_sparse_disk_bin:\n"
                f'.incbin "{bin_path}"\n',
                encoding="utf-8",
            )
            extra_srcs.append(str(asm_path))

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
            *extra_srcs,
            "-o", str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"zig cc failed:\n{res.stderr}\n{res.stdout}")

    elf_bytes = out_path.stat().st_size
    if elf_bytes > VAIO_MAX_AGENT_UPLOAD:
        raise ValueError(
            f"ELF size ({elf_bytes:,} B) exceeds VAIO netboot agent limit ({VAIO_MAX_AGENT_UPLOAD:,} B)"
        )
    if elf_link_addr + elf_bytes >= VAIO_ACPI_SAFE_LIMIT:
        raise ValueError(
            f"ELF end 0x{elf_link_addr + elf_bytes:08X} exceeds safe limit 0x{VAIO_ACPI_SAFE_LIMIT:08X} "
            "(VAIO ACPI tables at 0x06EF0000)"
        )
    check_stage2_pkg_placement(pkg_pa, len(stage2_pkg), {**pkg_regions, "x86 loader ELF": elf_load_extent(out_path)})

    return {
        "out": str(out_path),
        "target": target,
        "bytes": elf_bytes,
        "elf_link_addr": hex(elf_link_addr),
        "elf_end": hex(elf_link_addr + elf_bytes),
        "stage2_bytes": len(stage2_bin),
        "stage2_molecules": audit_stats["molecules"],
        "jit": enable_jit,
        "vbl_clock": ("none" if not realtime_vbl or target not in ("mac-qmark", "mac-sys6")
                      else ("pit-ch0" if use_pit_vbl else "hw-tsc")),
        "radeon_2d": bool(radeon_2d and enable_fb),
        "audio": bool(enable_audio and target in ("mac-qmark", "mac-sys6")),
        "d_drive_file": d_drive_file if target == "mac-sys6" else None,
        "fb": f"{width}x{height}" if enable_fb else "VGA-text-80x25",
        "wdt_regcc": hex(wdt_regcc),
        "sparse_disk_bytes": len(sparse_disk_bytes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("fib-test", "bench", "mac-qmark", "mac-sys6", "mac-diag"), required=True)
    parser.add_argument("--jit", action="store_true", help="Enable Stage-2 VLIW JIT")
    parser.add_argument("--quick", action="store_true", help="Use --quick working sets for --target bench")
    parser.add_argument("--no-realtime", action="store_true", help="Disable 60 Hz real-time VBL pacing (turbo mode)")
    parser.add_argument("--pit-vbl", action="store_true", help="Use 8254 PIT ch0 instead of TM5800 HW TSC for 60 Hz VBL")
    parser.add_argument("--radeon-2d", action="store_true", help="Use ATI Radeon M6 2D engine HOST_DATA 1-bit mono expansion (vga_mode=4)")
    parser.add_argument("--no-audio", action="store_true", help="Disable ALi M5451 + YMF753 AC'97 Mac Plus audio")
    parser.add_argument("--audio-eapd-inv", action="store_true", help="Invert AC'97 EAPD bit (0x8100 vs 0x0100) for internal VAIO speaker testing")
    parser.add_argument("--d-drive-file", type=str, default=None, help="Persistent NTFS 3.1 Mac disk image path on VAIO D: drive (e.g. dross/mac.dsk)")
    parser.add_argument("--no-fallback-disk", action="store_true", help="Omit embedded 20 MiB fallback disk when --d-drive-file is set (~280 KiB ELF!)")
    parser.add_argument("--wdt-min", type=int, default=0, help="ALi M7101 WDT timeout in minutes (0=60s default)")
    parser.add_argument("--width", type=int, default=1280, help="Mac Plus FB width (1280 or 512)")
    parser.add_argument("--height", type=int, default=600, help="Mac Plus FB height (600 or 342)")
    parser.add_argument("--rom", type=Path, default=DEFAULT_VMAC_ROM)
    parser.add_argument("--disk", type=Path, default=DEFAULT_SYS6_DISK)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = build_vaio_m68k_elf(
        target=args.target,
        out_path=args.out,
        enable_jit=args.jit,
        realtime_vbl=not args.no_realtime,
        use_pit_vbl=args.pit_vbl,
        radeon_2d=args.radeon_2d,
        enable_audio=not args.no_audio,
        audio_eapd_inv=args.audio_eapd_inv,
        d_drive_file=args.d_drive_file,
        no_fallback_disk=args.no_fallback_disk,
        quick=args.quick,
        wdt_min=args.wdt_min,
        width=args.width,
        height=args.height,
        rom_path=args.rom,
        disk_path=args.disk,
    )
    print(f"[vaio_m68k_boot] built {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
