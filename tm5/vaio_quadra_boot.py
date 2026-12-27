#!/usr/bin/env python3
"""Build a zero-flash Multiboot1 ELF32 that boots the native Stage-2 68040 / Macintosh Quadra 800
platform on a real Sony VAIO PCG-C1MSX (Transmeta TM5800).

Same proven launch path as `vaio_m68k_boot.py` (Mac Plus): `vaio_warm_loader.c` installs Stage-1,
copies the payloads into DRAM, sets the Radeon M6 to 1280x600x32, resolves the System 7.5.3 disk
file on D: (NTFS, read-only resolver -> VaioExtentTable @ 0x0001F000), arms the ALi M7101 safety
watchdog and fires WRMSR 0x8086C0DF into the Stage-2 68040 interpreter + native Quadra platform.

Payload placement (see `quadra_stage2_common.py`):
  guest RAM  (zeroed, 32 MiB)  -> Q_GUEST_RAM_PA  0x01000000   ("kernel" slot + bss)
  Quadra ROM (1 MiB, F1ACAD13) -> Q_GUEST_ROM_PA  0x03000000   ("initrd" slot)
  boot config (64 B Mac block + 64 B QCFG) -> 0x00010000       ("fdt" slot)
  Stage-2 package (descriptor + code) -> 0x00020000, or Q_STAGE2_PKG_HIGH_PA 0x00E00000 when it would
                                        reach the VGA hole at 0xA0000 (quadra_stage2_pkg_pa)

Stage on the VAIO netboot agent ONLY via:
  curl -fsS -X POST --data-binary @/tmp/vaio-quadra.elf \
    "http://192.168.77.2:8099/stage-cycle?once=2&next=netboot&args=mode=stage1-install"
The watchdog bounds the session (--wdt-sec, default DEFAULT_WDT_SEC); when it fires the VAIO returns to netboot.

Screen: `--screen WxH`, default 1280x600 = the panel's native size, drawn full-bleed.  The Quadra
ROM has no such DAFB mode, so the loaded copy is patched at build time
(`quadra_panel.patch_rom_dafb_panel`: the VGA monitor's video sResource becomes 1280x600 at
1/2/4/8/32 bpp; the DAFB model has matching mode entries).  `--screen 640x480` (or 800x600,
832x624, ...) runs a stock QEMU-style mode centered on the panel.

The platform draws diagnostic counters (QCFG_F_HUD, see `quadra_stage2_hud.py` for the row
meanings) in the black border left of a centered Mac screen; `--no-hud` turns them off.  A
full-bleed screen leaves no border, so the HUD only shows with a smaller `--screen`.

Audio (default on; `--no-audio` disables it): the loader's `M68K_AUDIO_ENABLE` resets the
ALi M5451 + Yamaha YMF753 AC'97 and starts channel 0 in its proven 8-bit unsigned mono looping
mode at 22,253.91 Hz over a private 4 KiB ring at PA 0x00060000 (the same path Mac Plus uses);
the Quadra stage-2 streams the emulated EASC output into that ring when QCFG_F_AUDIO is set
(see `quadra_stage2_io.py` and `docs/QUADRA-VAIO-AUDIO.md`).  `--audio-eapd-inv` inverts the
codec EAPD bit for internal-speaker testing.

Parameter RAM starts preset to 32-bit addressing (what the Memory control panel would set);
`--addr24` leaves it empty, and the ROM then defaults to 24-bit addressing with 8 MiB in use.
PRAM lives in memory only: changes made in control panels are lost when the machine restarts.

The ROM is copyrighted: it is read from disk at build time and only ever embedded in the
locally built ELF, never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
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
)
from m68k_stage2_bus import (  # noqa: E402
    CFG_FLAG_NO_QEMU_EXIT,
    CFG_FLAG_QUIET_COM1,
    MAC_CONFIG_GUEST_ADDR,
)
from m68k_stage2_cms import build_mac_config  # noqa: E402
from m68k040_stage2 import M040_CODE_BASE  # noqa: E402
from quadra_panel import is_panel_size, patch_rom_dafb_panel  # noqa: E402
from quadra_stage2_common import (  # noqa: E402
    Q_GUEST_RAM_MAX,
    Q_GUEST_RAM_PA,
    Q_GUEST_ROM_PA,
    Q_GUEST_ROM_SIZE,
    QCFG_F_AUDIO,
    QCFG_F_FB,
    QCFG_F_BOOTREC,
    QCFG_F_HUD,
    QCFG_F_PS2,
    QCFG_F_TSC_CLOCK,
    QDISK_EXTENTS,
    QDISK_NONE,
    build_quadra_config,
    quadra_payload_regions,
    quadra_stage2_pkg_pa,
)
from vaio_m68k_boot import (  # noqa: E402
    VAIO_ACPI_SAFE_LIMIT,
    VAIO_MAX_AGENT_UPLOAD,
    VAIO_RADEON_FB_PHYS,
    VAIO_RADEON_HEIGHT,
    VAIO_RADEON_STRIDE,
    VAIO_RADEON_WIDTH,
    _audit_stage2_blob,
)
from vaio_warm_boot import (  # noqa: E402
    LINKER_SCRIPT_TMPL,
    WARM_HI_LADDER_VA,
    WARM_STAGE4_DATA_VA,
    _c_array,
    build_stage1_install_payload,
    build_vliw_hello_payload,
)

DEFAULT_QUADRA_ROM = Path.home() / ".local/state/crusoe-tm5/roms/Quadra800-F1ACAD13.ROM"
QUADRA_ROM_CHECKSUM = 0xF1ACAD13
DEFAULT_D_DRIVE_FILE = "dross/quadra.hda"
DEFAULT_SCREEN = (VAIO_RADEON_WIDTH, VAIO_RADEON_HEIGHT)   # native panel, full-bleed
ELF_LINK_ADDR = 0x00100000


def load_quadra_rom(path: Path) -> bytes:
    rom = path.read_bytes()
    if len(rom) != Q_GUEST_ROM_SIZE:
        raise ValueError(f"{path}: expected a 1 MiB Quadra ROM, got {len(rom)} bytes")
    stored = int.from_bytes(rom[:4], "big")
    calc = sum(int.from_bytes(rom[i:i + 2], "big") for i in range(4, len(rom), 2)) & 0xFFFFFFFF
    if stored != QUADRA_ROM_CHECKSUM or calc != stored:
        raise ValueError(f"{path}: ROM checksum stored={stored:08X} computed={calc:08X}, want F1ACAD13")
    return rom


def quadra_rom_for_screen(rom: bytes, mac_width: int, mac_height: int) -> bytes:
    """The verified stock ROM, patched at build time when the screen is a native panel size."""
    if is_panel_size(mac_width, mac_height):
        return patch_rom_dafb_panel(rom, mac_width, mac_height)
    return rom


def parse_screen(text: str) -> tuple[int, int]:
    w, h = (int(x) for x in text.lower().split("x"))
    return w, h


def hda_blocks(path: Path) -> int:
    size = path.stat().st_size
    if size % 4096:
        raise ValueError(f"{path}: size {size} is not a multiple of 4 KiB (NTFS extent resolver rule)")
    return size // 512


# Hardware sessions are bounded by the watchdog: keep this the minimum that reaches the desktop.
DEFAULT_WDT_SEC = 90  # measured: ~60 s from Mac start to the System 7.5.3 desktop on the VAIO


def wdt_regcc_for_seconds(sec: int) -> int:
    """ALi M7101 reg 0xCC low byte: 0x40|N = N seconds, 0x80|N = N minutes (N = 1..63)."""
    if sec <= 0:
        raise ValueError("watchdog must be armed on hardware sessions")
    if sec <= 63:
        return 0x40 | sec
    return 0x80 | min(-(-sec // 60), 63)


def build_quadra_boot_config(
    *,
    disk_blocks: int,
    mac_width: int = 640,
    mac_height: int = 480,
    mac_depth: int = 8,
    ram_size: int = Q_GUEST_RAM_MAX,
    ps2: bool = True,
    hud: bool = True,
    boot_rec: bool = False,
    audio: bool = True,
) -> bytes:
    """128-byte boot config: the 64-byte Mac config block followed by the 64-byte QCFG block."""
    # The DAFB blit (quadra_stage2_io) centers the Mac screen inside fb_width x fb_height
    # itself, so QCFG gets the panel base: pre-offsetting here centers twice.
    fb_phys = VAIO_RADEON_FB_PHYS
    mac_cfg = build_mac_config(
        mode=2,  # 2 = Quadra platform (the 040 core ignores it; informative for logs)
        flags=CFG_FLAG_QUIET_COM1 | CFG_FLAG_NO_QEMU_EXIT,
        fb_width=VAIO_RADEON_WIDTH,
        fb_height=VAIO_RADEON_HEIGHT,
        vga_mode=3,
        fb_phys=VAIO_RADEON_FB_PHYS,
        fb_stride=VAIO_RADEON_STRIDE,
    )
    flags = QCFG_F_TSC_CLOCK | QCFG_F_FB | (QCFG_F_PS2 if ps2 else 0) | (QCFG_F_HUD if hud else 0) \
        | (QCFG_F_BOOTREC if boot_rec else 0) | (QCFG_F_AUDIO if audio else 0)
    qcfg = build_quadra_config(
        flags=flags,
        ram_size=ram_size,
        disk_mode=QDISK_EXTENTS if disk_blocks else QDISK_NONE,
        disk_blocks=disk_blocks,
        fb_phys=fb_phys,
        fb_stride=VAIO_RADEON_STRIDE,
        fb_width=VAIO_RADEON_WIDTH,
        fb_height=VAIO_RADEON_HEIGHT,
        mac_width=mac_width,
        mac_height=mac_height,
        mac_depth=mac_depth,
    )
    assert len(mac_cfg) == 64 and len(qcfg) == 64
    return mac_cfg + qcfg


def build_vaio_quadra_elf(
    *,
    out_path: Path,
    rom_path: Path = DEFAULT_QUADRA_ROM,
    hda_path: Path | None,
    d_drive_file: str = DEFAULT_D_DRIVE_FILE,
    wdt_sec: int = DEFAULT_WDT_SEC,
    no_wdt: bool = False,
    mac_width: int = DEFAULT_SCREEN[0],
    mac_height: int = DEFAULT_SCREEN[1],
    hud: bool = True,
    boot_rec: bool = False,
    addr32: bool = True,
    panel8: bool = False,
    audio: bool = True,
    audio_eapd_inv: bool = False,
    bare_metal: tuple[bytes, bytes] | None = None,
) -> dict[str, object]:
    """`bare_metal`: (guest RAM image, ROM) to run instead of the Quadra ROM and disk (vaio_quadra_bench.py)."""
    from quadra_stage2_platform import build_quadra_stage2_binary

    vliw_hello_p1, vliw_hello_hi, vliw_hello_s4 = build_vliw_hello_payload(hop_limit=4)
    stage1_install_p1, stage1_install_hi, stage1_install_s4 = build_stage1_install_payload()

    stage2_bin, syms = build_quadra_stage2_binary(addr32=addr32, panel8=panel8)
    if len(stage2_bin) & 7:
        stage2_bin += bytes(8 - (len(stage2_bin) & 7))
    audit_stats = _audit_stage2_blob("quadra-040", stage2_bin)
    stage2_pkg = build_stage2_descriptor(
        stage2_bin,
        dest_cms_addr=M040_CODE_BASE,
        entry_offset=0,
        flags=STAGE2_FLAG_TAKEOVER,
        arg0=0,
        arg1=0,
    )

    if bare_metal:
        ram_blob, rom_blob = bare_metal
        disk_blocks = 0
    else:
        ram_blob = bytes(4096)  # non-empty so the loader copies it and zeroes the rest of guest RAM
        rom_blob = quadra_rom_for_screen(load_quadra_rom(rom_path), mac_width, mac_height)
        disk_blocks = hda_blocks(hda_path)
    cfg_blob = build_quadra_boot_config(disk_blocks=disk_blocks, mac_width=mac_width, mac_height=mac_height,
                                        hud=hud, boot_rec=boot_rec, audio=audio)
    ram_bss = Q_GUEST_RAM_MAX - len(ram_blob)
    pkg_pa = quadra_stage2_pkg_pa(len(stage2_pkg), len(cfg_blob), len(rom_blob))

    wdt_regcc = 0 if no_wdt else wdt_regcc_for_seconds(wdt_sec)
    safe_rel = d_drive_file.replace("\\", "/").strip("/")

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
        f"#define RV32_KERNEL_GUEST_PA 0x{Q_GUEST_RAM_PA:08X}U",
        f"#define RV32_INITRD_LEN {len(rom_blob)}U",
        f"#define RV32_INITRD_GUEST_PA 0x{Q_GUEST_ROM_PA:08X}U",
        f"#define RV32_FDT_LEN {len(cfg_blob)}U",
        f"#define RV32_FDT_GUEST_PA 0x{MAC_CONFIG_GUEST_ADDR:08X}U",
        f"#define RV32_FB_WIDTH {VAIO_RADEON_WIDTH}U",
        f"#define RV32_FB_HEIGHT {VAIO_RADEON_HEIGHT}U",
        "#define RV32_FB_OFFSET 0x00000000U",
        "#define RV32_VBIOS_IN_VRAM 0U",
        "#define RV32_FB_SHADOW_BASE 0x00000000U",
        "#define RV32_PCI_PASSTHRU 0U",
        f"#define RV32_NO_WATCHDOG {1 if no_wdt else 0}U",
        f"#define RV32_WDT_REGCC 0x{wdt_regcc:02X}U",
        f'#define M68K_D_DRIVE_FILE "{safe_rel}"',
        *(["#define M68K_AUDIO_ENABLE 1"] if audio else []),
        *(["#define M68K_AUDIO_EAPD_INV 1"] if audio and audio_eapd_inv else []),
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
    ]

    zig = shutil.which("zig")
    if not zig:
        raise RuntimeError("zig is required to compile vaio_warm_loader.c")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vaio-quadra-") as td:
        td_path = Path(td)
        (td_path / "vaio_warm_payloads.h").write_text("\n".join(header_lines), encoding="utf-8")
        ld_path = td_path / "linker.ld"
        ld_path.write_text(LINKER_SCRIPT_TMPL.format(link_addr=ELF_LINK_ADDR), encoding="utf-8")
        cmd = [
            zig, "cc", "-target", "x86-freestanding-none", "-mcpu=i586", "-O2", "-ffreestanding",
            "-fno-pic", "-fno-pie", "-nostdlib", "-Wall", "-Wextra", f"-I{td_path}",
            f"-Wl,-T,{ld_path}", "-Wl,--build-id=none", str(HERE / "vaio_warm_loader.c"),
            "-o", str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"zig cc failed:\n{res.stderr}\n{res.stdout}")

    elf_bytes = out_path.stat().st_size
    if elf_bytes > VAIO_MAX_AGENT_UPLOAD:
        raise ValueError(f"ELF size {elf_bytes:,} exceeds the netboot agent limit {VAIO_MAX_AGENT_UPLOAD:,}")
    if ELF_LINK_ADDR + elf_bytes >= Q_GUEST_RAM_PA:
        raise ValueError(f"ELF end 0x{ELF_LINK_ADDR + elf_bytes:08X} overlaps guest RAM at 0x{Q_GUEST_RAM_PA:08X}")
    # the package must survive until Stage-1 copies it: not in the hole, the payload slots or the loader itself
    regions = {**quadra_payload_regions(len(cfg_blob), len(rom_blob)),
               "x86 loader ELF": elf_load_extent(out_path)}
    if audio:
        regions["audio ring"] = LOADER_AUDIO_RING
    check_stage2_pkg_placement(pkg_pa, len(stage2_pkg), regions)
    assert Q_GUEST_ROM_PA + Q_GUEST_ROM_SIZE < VAIO_ACPI_SAFE_LIMIT
    return {
        "out": str(out_path),
        "bytes": elf_bytes,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()[:16],
        "stage2_bytes": len(stage2_bin),
        "stage2_molecules": audit_stats.get("molecules") if isinstance(audit_stats, dict) else None,
        "d_drive_file": safe_rel,
        "disk_blocks": disk_blocks,
        "mac_screen": f"{mac_width}x{mac_height}x8",
        "rom_patched": is_panel_size(mac_width, mac_height),
        "wdt_regcc": hex(wdt_regcc),
        "hud": hud,
        "boot_rec": boot_rec,
        "addr32": addr32,
        "panel8": panel8,
        "audio": bool(audio),
        "stage2_pkg_pa": hex(pkg_pa),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rom", type=Path, default=DEFAULT_QUADRA_ROM)
    ap.add_argument("--hda", type=Path, required=True, help="local copy of the .hda staged on D: (for its size)")
    ap.add_argument("--d-drive-file", default=DEFAULT_D_DRIVE_FILE)
    ap.add_argument("--wdt-sec", type=int, default=DEFAULT_WDT_SEC,
                    help="ALi M7101 watchdog: session length in seconds (<=63 exact, else rounded up to minutes)")
    ap.add_argument("--no-wdt", action="store_true",
                    help="leave the ALi M7101 watchdog disarmed (for interactive desktop sessions)")
    ap.add_argument("--screen", type=parse_screen, default=DEFAULT_SCREEN,
                    help="Mac screen WxH (default %(default)s: native panel, full-bleed via a "
                         "build-time ROM patch; 640x480 / 800x600 / ...: stock modes, centered)")
    ap.add_argument("--width", type=int, default=None, help="deprecated: use --screen")
    ap.add_argument("--height", type=int, default=None, help="deprecated: use --screen")
    ap.add_argument("--no-hud", action="store_true",
                    help="disable the diagnostic counters drawn in the left screen border (QCFG_F_HUD; "
                         "needs a border, i.e. a --screen smaller than the panel)")
    ap.add_argument("--boot-rec", action="store_true",
                    help="show the boot recorder (first SCSI commands, full redraws, palette writes: "
                         "quadra_stage2_bootrec.py) right of the Mac screen, or over it at 1280x600; "
                         "recording itself is always on in 040 JIT builds (M68K040_JIT=1)")
    ap.add_argument("--addr24", action="store_true",
                    help="start with empty PRAM: the Mac defaults to 24-bit addressing and uses only 8 MiB "
                         "(default: 32-bit addressing, all of RAM; quadra_stage2_common.PRAM_ADDR32)")
    ap.add_argument("--panel8", action="store_true",
                    help="switch the panel to 8 bpp while the Mac is at 8 bpp or below (quadra_stage2_panel8.py)")
    ap.add_argument("--no-audio", action="store_true",
                    help="disable ALi M5451 + YMF753 AC'97 output (M68K_AUDIO_ENABLE and QCFG_F_AUDIO); "
                         "by default the loader's proven M5451 init + private 4 KiB ring is enabled")
    ap.add_argument("--audio-eapd-inv", action="store_true",
                    help="invert the AC'97 EAPD bit (0x8100 vs 0x0100) for internal VAIO speaker testing")
    args = ap.parse_args()
    width, height = args.screen
    width = args.width or width
    height = args.height or height
    info = build_vaio_quadra_elf(
        out_path=args.out, rom_path=args.rom, hda_path=args.hda, d_drive_file=args.d_drive_file,
        wdt_sec=args.wdt_sec, no_wdt=args.no_wdt, mac_width=width, mac_height=height, hud=not args.no_hud,
        boot_rec=args.boot_rec, addr32=not args.addr24, panel8=args.panel8,
        audio=not args.no_audio, audio_eapd_inv=args.audio_eapd_inv,
    )
    print(f"[vaio_quadra_boot] built {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
