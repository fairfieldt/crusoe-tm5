#!/usr/bin/env python3
"""Build a zero-flash Multiboot1 ELF32 that boots the native Stage-2 68040 / Macintosh Quadra 800
platform on a real Sony VAIO PCG-C1MSX (Transmeta TM5800).

Same proven launch path as `vaio_m68k_boot.py` (Mac Plus): `vaio_warm_loader.c` installs Stage-1,
copies the payloads into DRAM, sets the Radeon M6 to 1280x600x32, resolves the System 7.5.3 disk
file on D: (NTFS, read-only resolver -> VaioExtentTable @ 0x0001F000), arms the ALi M7101 safety
watchdog and fires WRMSR 0x8086C0DF into the Stage-2 68040 interpreter + native Quadra platform.

Payload placement (see `quadra_stage2_common.py`; all host PAs below VAIO ACPI 0x06EF0000):
  0x00010000  boot config (64 B Mac block + 64 B QCFG + QSYS)
  0x00100000  Quadra ROM (1 MiB, F1ACAD13) / unused in ROM-free q800 boot
  0x00200000  4 MiB DAFB VRAM
  0x00600000  4 MiB IO framebuffer shadow
  0x01000000  64 MiB guest RAM (zeroed; Q_GUEST_RAM_PA)
  0x05000000  relocated x86 loader ELF (<= 24 MiB netboot agent cap, ends <= 0x06800000)
  0x06900000  Q_STAGE2_PKG_HIGH_PA (<= 1 MiB) or 0x00020000 when the package fits below the VGA hole

ROM-free q800 Dross direct boot (`--q800-kernel KERNEL.ELF --q800-bundle BOOT.BUNDLE`, Python API
`build_vaio_quadra_elf(..., q800_kernel=..., q800_bundle=...)`):
  embeds zlib-compressed kernel RAM image and boot.bundle; the x86 loader zeroes guest RAM and
  inflates both directly to their final guest addresses (no double copy in guest RAM).  The
  kernel gets QEMU `-M q800` bootinfo records at its __bootinfo (`BI_RAMDISK` points at the plain
  DROSSRV1 bundle placed at `(ram_size - len) & ~0xFFF`), reset PC vector at guest PA 4, and no
  Quadra ROM or D:/dross/quadra.hda access.  An explicit q800 data image may be enabled ONLY at the
  exact D:/dross/quadra-dross.hda (`q800_disk_file=...`, CLI `--q800-disk-file` plus a local size
  copy via `--q800-disk-path`/`--hda`): QCFG uses QDISK_EXTENTS, the loader resolves+validates the
  extent table (checksum, sectors, extents) and halts before Stage-2 if validation fails.

Stage on the VAIO netboot agent ONLY via:
  curl -fsS -X POST --data-binary @/tmp/vaio-quadra.elf \
    "http://192.168.77.2:8099/stage-cycle?once=2&next=netboot&args=mode=stage1-install"
The watchdog is the emergency bound (--wdt-sec, default DEFAULT_WDT_SEC).  Before it fires the
runtime asks the guest's SCC-A init console to shut down (30 s grace), then runs the validated
ACPI S4 + RTC alarm power cycle once the guest writes the q800 VIA2 power-off bit; the
watchdog itself is only the emergency fallback (a warm reset stops at BIOS 0211/F1).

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
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cms_mod_loader import (  # noqa: E402
    LEGACY_HOLE,
    LOADER_LOW_REGIONS,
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
    Q_GUEST_VRAM_PA,
    Q_GUEST_VRAM_SIZE,
    Q_IO_FB_SHADOW_PA,
    Q_USB_HID_PA,
    QCFG_F_AUDIO,
    QCFG_F_FB,
    QCFG_F_BOOTREC,
    QCFG_F_HUD,
    QCFG_F_NO_ROM,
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
# The loader ELF is linked above the 64 MiB guest RAM (0x01000000..0x05000000) so the full 24 MiB
# netboot agent upload limit can be used for compressed payloads: 0x05000000..0x06800000, still below
# the Stage-2 high package slot (0x06900000) and VAIO ACPI tables (0x06EF0000, builders cap at 0x06E00000).
ELF_LINK_ADDR = 0x05000000
Q800_VIDEO_BASE = 0xF9000000
Q800_DEFAULT_SCREEN = (800, 600)
Q800_BOOTINFO_MAC_VADDR = Q800_VIDEO_BASE + 0xE00   # QEMU macfb default 800x600x8 mode offset
Q800_BOOTINFO_MAC_VROW = 0x340
Q800_BOOTINFO_SCCBASE = 0x5000C020
# The only D: path allowed for a q800 data image.  Never the Mac disk (DEFAULT_D_DRIVE_FILE = dross/quadra.hda).
Q800_DISK_D_DRIVE_FILE = "dross/quadra-dross.hda"


def _q800_disk_rel(path: str) -> str:
    """Normalise and strictly validate the explicit q800 D: disk path; never fall back to the Mac file."""
    rel = str(path).replace("\\", "/").strip("/")
    while "//" in rel:
        rel = rel.replace("//", "/")
    parts = [part for part in rel.split("/") if part not in ("", ".")]
    if len(parts) != 2 or parts[0].lower() != "dross" or parts[1].lower() != "quadra-dross.hda":
        raise ValueError(
            f"q800 disk path must be exactly D:/{Q800_DISK_D_DRIVE_FILE} "
            f"(never D:/{DEFAULT_D_DRIVE_FILE} or another file): {path!r}")
    return Q800_DISK_D_DRIVE_FILE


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


def wdt_seconds_from_regcc(regcc: int) -> int:
    """Actual seconds represented by a `wdt_regcc_for_seconds()` value."""
    n = regcc & 0x3F
    return n * 60 if (regcc & 0x80) else n


def s4_deadline_for_wdt_seconds(wdt_real_sec: int) -> int:
    """Seconds after Stage-2 entry at which the runtime asks the guest to shut down.

    Dross init's storage drain budget is 20 s (`storage_shutdown::DRAIN_NS`) plus service and
    graphics stop, so the serial-A `shutdown` request is sent `S4_GRACE_SECONDS` (30 s) before
    the loader watchdog, leaving `S4_WATCHDOG_MARGIN_SECONDS` (10 s) after the grace window for
    the S4 sequence and emergency status.  The loader reloads the watchdog immediately before
    the Stage-2 handoff so pre-Stage-2 work does not consume this window.  If the commanded
    window is not positive the deadline is disabled and the watchdog stays the only (emergency)
    bound.
    """
    from quadra_stage2_s4 import S4_GRACE_SECONDS, S4_WATCHDOG_MARGIN_SECONDS

    deadline = int(wdt_real_sec) - int(S4_GRACE_SECONDS) - int(S4_WATCHDOG_MARGIN_SECONDS)
    return deadline if deadline > 0 else 0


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
    no_rom: bool = False,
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
        | (QCFG_F_BOOTREC if boot_rec else 0) | (QCFG_F_NO_ROM if no_rom else 0) | (QCFG_F_AUDIO if audio else 0)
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


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def parse_m68k_elf32(elf_bytes: bytes) -> tuple[int, list[tuple[int, int, int, int]], int]:
    """Parse a big-endian ELF32/EM_68K executable's PT_LOAD segments.

    Returns `(entry, [(paddr, filesz, memsz, file_offset), ...], high)` where `high` is the QEMU
    `load_elf()` end of the highest PT_LOAD segment (paddr + memsz, zero-fill included)."""
    if len(elf_bytes) < 52 or elf_bytes[:4] != b"\x7fELF":
        raise ValueError("q800 kernel: not an ELF file")
    if elf_bytes[4] != 1 or elf_bytes[5] != 2 or elf_bytes[6] != 1:
        raise ValueError("q800 kernel: expected ELF32 big-endian (MSB) executable")
    e_type, e_machine = struct.unpack_from(">HH", elf_bytes, 16)
    if e_type != 2 or e_machine != 4:
        raise ValueError(f"q800 kernel: expected ET_EXEC/EM_68K, got type={e_type} machine={e_machine}")
    entry, phoff = struct.unpack_from(">II", elf_bytes, 24)
    phentsize, phnum = struct.unpack_from(">HH", elf_bytes, 42)
    if phentsize < 32 or phoff + phentsize * phnum > len(elf_bytes):
        raise ValueError("q800 kernel: invalid ELF program header table")
    segments: list[tuple[int, int, int, int]] = []
    for i in range(phnum):
        p_type, p_offset, _p_vaddr, p_paddr, p_filesz, p_memsz, _flags, _align = struct.unpack_from(
            ">8I", elf_bytes, phoff + i * phentsize)
        if p_type != 1 or p_memsz == 0:
            continue
        if p_filesz > p_memsz:
            raise ValueError(f"q800 kernel: PT_LOAD {i} filesz {p_filesz:#x} > memsz {p_memsz:#x}")
        if p_offset + p_filesz > len(elf_bytes):
            raise ValueError(f"q800 kernel: PT_LOAD {i} extends past end of file")
        if p_paddr + p_memsz < p_paddr:
            raise ValueError(f"q800 kernel: PT_LOAD {i} address wraps")
        segments.append((p_paddr, p_filesz, p_memsz, p_offset))
    if not segments:
        raise ValueError("q800 kernel: no PT_LOAD segments")
    segments.sort()
    prev_end = -1
    for paddr, _filesz, memsz, _off in segments:
        if paddr < prev_end:
            raise ValueError("q800 kernel: overlapping PT_LOAD segments")
        prev_end = paddr + memsz
    high = max(paddr + memsz for paddr, _f, memsz, _o in segments)
    return entry, segments, high


def build_q800_bootinfo(*, ram_size: int, initrd_base: int, initrd_len: int) -> bytes:
    """QEMU `-M q800 -kernel -initrd` bootinfo records (big-endian Linux/m68k `bi_record`s).

    Dross's `quadra_boot()` checks BI_MACHTYPE/BI_CPUTYPE/BI_MMUTYPE/BI_MAC_MODEL/BI_MAC_SCCBASE/
    BI_MEMCHUNK/BI_RAMDISK; the video records match QEMU's default 800x600x8 macfb mode."""
    def rec(tag: int, *values: int) -> bytes:
        return struct.pack(f">HH{len(values)}I", tag, 4 + 4 * len(values), *values)

    return b"".join([
        rec(0x0001, 3),                       # BI_MACHTYPE, MACH_MAC
        rec(0x0002, 4),                       # BI_CPUTYPE, CPU_68040
        rec(0x0003, 4),                       # BI_FPUTYPE, FPU_68040
        rec(0x0004, 4),                       # BI_MMUTYPE, MMU_68040
        rec(0x800A, 2),                       # BI_MAC_CPUID, CPUB_68040
        rec(0x8000, 35),                      # BI_MAC_MODEL, MAC_MODEL_Q800
        rec(0x8009, ram_size >> 20),          # BI_MAC_MEMSIZE (MiB)
        rec(0x0005, 0, ram_size),             # BI_MEMCHUNK (address, size)
        rec(0x8001, Q800_BOOTINFO_MAC_VADDR), # BI_MAC_VADDR
        rec(0x8002, 8),                       # BI_MAC_VDEPTH (default 8 bpp mode)
        rec(0x8004, (600 << 16) | 800),       # BI_MAC_VDIM (height << 16 | width)
        rec(0x8003, Q800_BOOTINFO_MAC_VROW),  # BI_MAC_VROW
        rec(0x8006, Q800_BOOTINFO_SCCBASE),   # BI_MAC_SCCBASE
        rec(0x0006, initrd_base, initrd_len), # BI_RAMDISK (address, size)
        struct.pack(">HH", 0, 4),             # BI_LAST
    ])


def build_q800_boot_image(
    kernel_elf: bytes,
    bundle: bytes,
    *,
    ram_size: int = Q_GUEST_RAM_MAX,
) -> dict[str, object]:
    """Lay out a ROM-free QEMU-q800-style direct boot image of `kernel_elf` + `bundle` in guest RAM.

    Mirrors QEMU `hw/m68k/q800.c`: the ELF's PT_LOAD segments load at their physical addresses,
    bootinfo records go at the highest PT_LOAD end (`__bootinfo`), PC is written to guest PA 4
    (big-endian reset vector, SP at PA 0 stays 0; the Dross entry code sets its own SP), and the
    initrd/bundle goes at `(ram_size - len(bundle)) & ~0xFFF`.  The kernel receives the bundle as
    its BI_RAMDISK initrd; the outer VAIO loader inflates both into guest RAM."""
    if ram_size <= 0 or ram_size > Q_GUEST_RAM_MAX or (ram_size & 0xFFF):
        raise ValueError(f"q800: invalid guest RAM size {ram_size:#x}")
    if not bundle:
        raise ValueError("q800: boot bundle is empty")
    entry, segments, high = parse_m68k_elf32(kernel_elf)
    if entry >= ram_size:
        raise ValueError(f"q800 kernel: entry {entry:#x} is outside {ram_size:#x} guest RAM")
    for paddr, _filesz, memsz, _off in segments:
        if paddr + memsz > ram_size:
            raise ValueError(f"q800 kernel: PT_LOAD {paddr:#x}..{paddr + memsz:#x} exceeds guest RAM")
    if len(bundle) > ram_size:
        raise ValueError(f"q800: boot bundle {len(bundle):,} bytes exceeds guest RAM {ram_size:,}")
    records_pa = (high + 1) & ~1
    initrd_base = (ram_size - len(bundle)) & ~0xFFF
    if initrd_base + len(bundle) > ram_size:
        raise ValueError("q800: boot bundle does not fit in guest RAM")
    if initrd_base < records_pa + 0x1000:
        raise ValueError(
            f"q800: boot bundle at {initrd_base:#x} overlaps kernel/bootinfo at {records_pa:#x} "
            f"(needs more guest RAM)")
    records = build_q800_bootinfo(ram_size=ram_size, initrd_base=initrd_base, initrd_len=len(bundle))
    if len(records) > 0x1000:
        raise ValueError("q800: bootinfo records exceed one page")
    image_end = _align_up(records_pa + 0x1000, 0x1000)
    if image_end > initrd_base:
        raise ValueError(f"q800: kernel image end {image_end:#x} overlaps initrd at {initrd_base:#x}")
    image = bytearray(image_end)
    for paddr, filesz, _memsz, offset in segments:
        image[paddr:paddr + filesz] = kernel_elf[offset:offset + filesz]
    struct.pack_into(">I", image, 4, entry)        # 68040 reset PC vector (PA 4)
    image[records_pa:records_pa + len(records)] = records
    return {
        "kernel_image": bytes(image),
        "image_end": image_end,
        "entry": entry,
        "elf_high": high,
        "records_guest_pa": records_pa,
        "records": records,
        "records_len": len(records),
        "bundle": bytes(bundle),
        "bundle_len": len(bundle),
        "initrd_guest_pa": initrd_base,
        "ram_size": ram_size,
        "segments": segments,
    }


def q800_dense_ram_image(info: dict[str, object]) -> bytes:
    """Dense guest RAM image (test/emulator helper): kernel image at 0, bundle at initrd_guest_pa."""
    ram = bytearray(int(info["ram_size"]))
    image = bytes(info["kernel_image"])
    bundle = bytes(info["bundle"])
    ram[:len(image)] = image
    base = int(info["initrd_guest_pa"])
    ram[base:base + len(bundle)] = bundle
    return bytes(ram)


def compress_q800_payloads(info: dict[str, object], *, level: int = 9) -> dict[str, bytes]:
    """Compress the kernel RAM image and bundle as zlib (RFC1950) streams for the outer loader."""
    kernel_z = zlib.compress(bytes(info["kernel_image"]), level)
    bundle_z = zlib.compress(bytes(info["bundle"]), level)
    if zlib.decompress(kernel_z) != bytes(info["kernel_image"]):
        raise RuntimeError("q800 kernel compression round-trip failed")
    if zlib.decompress(bundle_z) != bytes(info["bundle"]):
        raise RuntimeError("q800 bundle compression round-trip failed")
    return {"kernel_z": kernel_z, "bundle_z": bundle_z}


def _check_vaio_layout(regions: dict[str, tuple[int, int]]) -> None:
    """Every host-DRAM region must lie below the VAIO ACPI safe limit and be pairwise disjoint."""
    items = list(regions.items())
    for name, (lo, hi) in items:
        if lo < 0 or hi > VAIO_ACPI_SAFE_LIMIT:
            raise ValueError(
                f"{name} 0x{lo:08X}..0x{hi:08X} is outside safe DRAM below 0x{VAIO_ACPI_SAFE_LIMIT:08X}")
    for i in range(len(items)):
        n1, (lo1, hi1) = items[i]
        for j in range(i + 1, len(items)):
            n2, (lo2, hi2) = items[j]
            if lo1 < hi2 and lo2 < hi1:
                raise ValueError(f"{n1} 0x{lo1:08X}..0x{hi1:08X} overlaps {n2} 0x{lo2:08X}..0x{hi2:08X}")


def _as_bytes(value: bytes | bytearray | memoryview | Path | str) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return Path(value).read_bytes()


def build_vaio_quadra_elf(
    *,
    out_path: Path,
    rom_path: Path = DEFAULT_QUADRA_ROM,
    hda_path: Path | None = None,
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
    q800_kernel: bytes | Path | None = None,
    q800_bundle: bytes | Path | None = None,
    q800_disk_file: str | None = None,
    q800_disk_path: Path | None = None,
) -> dict[str, object]:
    """Build the Multiboot1 ELF.

    `bare_metal`: (guest RAM image, ROM) to run instead of the Quadra ROM and disk (vaio_quadra_bench.py).
    `q800_kernel` / `q800_bundle`: ROM-free QEMU-q800-style direct boot of an external 68040 Dross
    kernel ELF + boot.bundle (no Quadra ROM, no disk, no D:/dross/quadra.hda access).  Both images are
    zlib-compressed in the ELF and inflated by the loader straight into final guest RAM; the kernel
    sees plain DROSSRV1 through BI_RAMDISK and QEMU-compatible bootinfo records at __bootinfo."""
    from quadra_stage2_platform import build_quadra_stage2_binary

    vliw_hello_p1, vliw_hello_hi, vliw_hello_s4 = build_vliw_hello_payload(hop_limit=4)
    stage1_install_p1, stage1_install_hi, stage1_install_s4 = build_stage1_install_payload()

    wdt_regcc = 0 if no_wdt else wdt_regcc_for_seconds(wdt_sec)
    s4_deadline_s = 0 if no_wdt else s4_deadline_for_wdt_seconds(wdt_seconds_from_regcc(wdt_regcc))
    stage2_bin, syms = build_quadra_stage2_binary(addr32=addr32, panel8=panel8,
                                                   s4_deadline_s=s4_deadline_s)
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

    q800_mode = q800_kernel is not None or q800_bundle is not None
    q800_info: dict[str, object] | None = None
    q800_comp: dict[str, bytes] | None = None
    disk_rel: str | None = None
    if q800_mode:
        if q800_kernel is None or q800_bundle is None:
            raise ValueError("q800 direct boot needs both q800_kernel (ELF) and q800_bundle (boot.bundle)")
        if bare_metal is not None:
            raise ValueError("q800 direct boot cannot be combined with bare_metal")
        if q800_disk_file is not None:
            disk_rel = _q800_disk_rel(q800_disk_file)
            local_disk = q800_disk_path if q800_disk_path is not None else hda_path
            if local_disk is None:
                raise ValueError("q800 disk needs q800_disk_path (or hda_path) pointing at a local copy for its size")
            disk_blocks = hda_blocks(Path(local_disk))
        else:
            disk_rel = None
            if q800_disk_path is not None or hda_path is not None:
                raise ValueError(
                    f"q800 direct boot is diskless unless q800_disk_file={Q800_DISK_D_DRIVE_FILE!r} is "
                    "explicitly selected (hda_path alone is refused)")
            disk_blocks = 0
        kernel_bytes = _as_bytes(q800_kernel)
        bundle_bytes = _as_bytes(q800_bundle)
        q800_info = build_q800_boot_image(kernel_bytes, bundle_bytes, ram_size=Q_GUEST_RAM_MAX)
        q800_comp = compress_q800_payloads(q800_info)
        ram_blob = b""
        rom_blob = b""
        mac_width, mac_height = Q800_DEFAULT_SCREEN
        cfg_blob = build_quadra_boot_config(disk_blocks=disk_blocks, mac_width=mac_width, mac_height=mac_height,
                                            mac_depth=8, hud=hud, boot_rec=boot_rec, ram_size=Q_GUEST_RAM_MAX,
                                            no_rom=True, audio=audio)
    elif bare_metal:
        ram_blob, rom_blob = bare_metal
        disk_blocks = 0
        cfg_blob = build_quadra_boot_config(disk_blocks=disk_blocks, mac_width=mac_width, mac_height=mac_height,
                                            hud=hud, boot_rec=boot_rec, audio=audio)
    else:
        if hda_path is None:
            raise ValueError("hda_path is required for a Quadra Mac ROM boot (use q800_kernel/q800_bundle for ROM-free)")
        ram_blob = bytes(4096)  # non-empty so the loader copies it and zeroes the rest of guest RAM
        rom_blob = quadra_rom_for_screen(load_quadra_rom(rom_path), mac_width, mac_height)
        disk_blocks = hda_blocks(hda_path)
        cfg_blob = build_quadra_boot_config(disk_blocks=disk_blocks, mac_width=mac_width, mac_height=mac_height,
                                            hud=hud, boot_rec=boot_rec, audio=audio)
    ram_bss = 0 if q800_mode else Q_GUEST_RAM_MAX - len(ram_blob)
    rom_reserved = len(rom_blob) or Q_GUEST_ROM_SIZE
    pkg_pa = quadra_stage2_pkg_pa(len(stage2_pkg), len(cfg_blob), rom_reserved)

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
        f"#define USB_HID_GUEST_PA 0x{Q_USB_HID_PA:08X}U",
        *(
            [f'#define M68K_D_DRIVE_FILE "{disk_rel if q800_mode else safe_rel}"']
            if ((not q800_mode) or (q800_mode and disk_rel is not None)) else []
        ),
        *(
            [
                "#define Q800_BOOT 1",
                f"#define Q800_GUEST_RAM_HOST_PA 0x{Q_GUEST_RAM_PA:08X}U",
                f"#define Q800_GUEST_RAM_SIZE 0x{Q_GUEST_RAM_MAX:08X}U",
                f"#define Q800_KERNEL_HOST_PA 0x{Q_GUEST_RAM_PA:08X}U",
                f"#define Q800_KERNEL_Z_LEN {len(q800_comp['kernel_z'])}U",
                f"#define Q800_KERNEL_RAW_LEN {len(q800_info['kernel_image'])}U",
                f"#define Q800_BUNDLE_HOST_PA 0x{Q_GUEST_RAM_PA + int(q800_info['initrd_guest_pa']):08X}U",
                f"#define Q800_BUNDLE_Z_LEN {len(q800_comp['bundle_z'])}U",
                f"#define Q800_BUNDLE_RAW_LEN {len(q800_info['bundle'])}U",
                *(
                    ["#define Q800_DISK_REQUIRED 1", f"#define Q800_DISK_BLOCKS {disk_blocks}U"]
                    if disk_rel is not None else []
                ),
            ]
            if q800_mode else []
        ),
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
        *(
            ["extern const uint8_t q800_kernel_z_bin[];", "extern const uint8_t q800_bundle_z_bin[];"]
            if q800_mode else
            [_c_array("rv32_kernel_bin", ram_blob), _c_array("rv32_initrd_bin", rom_blob)]
        ),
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
        extra_srcs: list[str] = []
        if q800_mode:
            assert q800_comp is not None
            kz_path = td_path / "q800_kernel_z.bin"
            bz_path = td_path / "q800_bundle_z.bin"
            kz_path.write_bytes(q800_comp["kernel_z"])
            bz_path.write_bytes(q800_comp["bundle_z"])
            asm_path = td_path / "q800_payloads.S"
            asm_path.write_text(
                ".section .rodata\n.balign 16\n"
                ".global q800_kernel_z_bin\nq800_kernel_z_bin:\n"
                f'.incbin "{kz_path}"\n'
                ".balign 16\n"
                ".global q800_bundle_z_bin\nq800_bundle_z_bin:\n"
                f'.incbin "{bz_path}"\n',
                encoding="utf-8",
            )
            extra_srcs.append(str(asm_path))
        cmd = [
            zig, "cc", "-target", "x86-freestanding-none", "-mcpu=i586", "-O2", "-ffreestanding",
            "-fno-pic", "-fno-pie", "-nostdlib", "-Wall", "-Wextra", f"-I{td_path}", f"-I{HERE}",
            f"-Wl,-T,{ld_path}", "-Wl,--build-id=none", str(HERE / "vaio_warm_loader.c"),
            *extra_srcs,
            "-o", str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"zig cc failed:\n{res.stderr}\n{res.stdout}")

    elf_bytes = out_path.stat().st_size
    if elf_bytes > VAIO_MAX_AGENT_UPLOAD:
        raise ValueError(f"ELF size {elf_bytes:,} exceeds the netboot agent limit {VAIO_MAX_AGENT_UPLOAD:,}")
    elf_lo, elf_hi = elf_load_extent(out_path)
    payload_regions = quadra_payload_regions(len(cfg_blob), rom_reserved)
    if audio:
        payload_regions["audio ring"] = LOADER_AUDIO_RING
    _check_vaio_layout({
        **{f"loader low: {name}": region for name, region in LOADER_LOW_REGIONS.items()},
        "legacy VGA / BIOS hole": LEGACY_HOLE,
        **payload_regions,
        "Stage-2 package": (pkg_pa, pkg_pa + len(stage2_pkg)),
        "x86 loader ELF": (elf_lo, elf_hi),
    })
    # the package must survive until Stage-1 copies it: not in the hole, the payload slots or the loader itself
    check_stage2_pkg_placement(pkg_pa, len(stage2_pkg), {**payload_regions,
                                                         "x86 loader ELF": (elf_lo, elf_hi)})
    assert Q_GUEST_ROM_PA + Q_GUEST_ROM_SIZE < VAIO_ACPI_SAFE_LIMIT
    info: dict[str, object] = {
        "out": str(out_path),
        "bytes": elf_bytes,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()[:16],
        "elf_link_addr": hex(ELF_LINK_ADDR),
        "elf_end": hex(elf_hi),
        "stage2_bytes": len(stage2_bin),
        "stage2_molecules": audit_stats.get("molecules") if isinstance(audit_stats, dict) else None,
        "d_drive_file": (disk_rel if q800_mode else safe_rel),
        "disk_blocks": disk_blocks,
        "mac_screen": f"{mac_width}x{mac_height}x8",
        "rom_patched": is_panel_size(mac_width, mac_height),
        "wdt_regcc": hex(wdt_regcc),
        "s4_deadline_s": s4_deadline_s,
        "hud": hud,
        "boot_rec": boot_rec,
        "addr32": addr32,
        "panel8": panel8,
        "audio": bool(audio),
        "stage2_pkg_pa": hex(pkg_pa),
    }
    if q800_mode:
        assert q800_info is not None and q800_comp is not None
        info.update({
            "q800": True,
            "ram_mb": Q_GUEST_RAM_MAX >> 20,
            "kernel_bytes": len(kernel_bytes),
            "bundle_bytes": len(bundle_bytes),
            "bundle_len": int(q800_info["bundle_len"]),
            "kernel_image_bytes": len(q800_info["kernel_image"]),
            "kernel_z_bytes": len(q800_comp["kernel_z"]),
            "bundle_z_bytes": len(q800_comp["bundle_z"]),
            "entry": hex(int(q800_info["entry"])),
            "records_guest_pa": hex(int(q800_info["records_guest_pa"])),
            "initrd_guest_pa": hex(int(q800_info["initrd_guest_pa"])),
            "q800_disk_file": disk_rel,
            "q800_disk_blocks": disk_blocks if disk_rel else 0,
        })
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rom", type=Path, default=DEFAULT_QUADRA_ROM)
    ap.add_argument("--hda", type=Path, default=None,
                    help="local copy of the .hda staged on D: (for its size; required for Mac ROM boot; "
                         "also accepted as the local size copy for --q800-disk-file)")
    ap.add_argument("--q800-kernel", type=Path, default=None,
                    help="ROM-free q800 direct boot: external 68040 Dross kernel.elf")
    ap.add_argument("--q800-bundle", type=Path, default=None,
                    help="ROM-free q800 direct boot: external Dross boot.bundle (DROSSRV1)")
    ap.add_argument("--q800-disk-file", default=None,
                    help="explicit q800 data image on D: (only D:/dross/quadra-dross.hda is accepted; "
                         "never the Mac dross/quadra.hda); omit for diskless boot")
    ap.add_argument("--q800-disk-path", type=Path, default=None,
                    help="local copy of the q800 D: data image, used for its size (or pass --hda)")
    ap.add_argument("--d-drive-file", default=DEFAULT_D_DRIVE_FILE)
    ap.add_argument("--wdt-sec", type=int, default=DEFAULT_WDT_SEC,
                    help="ALi M7101 watchdog emergency bound in seconds (<=63 exact, else rounded up "
                         "to minutes); the runtime asks the guest to shut down 30 s earlier + 10 s margin")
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
    q800 = args.q800_kernel is not None or args.q800_bundle is not None
    if q800 and (args.q800_kernel is None or args.q800_bundle is None):
        ap.error("--q800-kernel and --q800-bundle must be given together")
    if not q800 and (args.q800_disk_file is not None or args.q800_disk_path is not None):
        ap.error("--q800-disk-file/--q800-disk-path are only for q800 direct boot")
    if q800 and args.q800_disk_file is None:
        if args.hda is not None or args.q800_disk_path is not None:
            ap.error("q800 disk needs an explicit --q800-disk-file dross/quadra-dross.hda")
    if q800 and args.q800_disk_file is not None:
        if args.q800_disk_path is not None and args.hda is not None:
            ap.error("give only one of --q800-disk-path and --hda for the q800 local size copy")
        if args.q800_disk_path is None and args.hda is None:
            ap.error("--q800-disk-file needs a local copy for its size: --q800-disk-path or --hda")
    if not q800 and args.hda is None:
        ap.error("--hda is required unless --q800-kernel and --q800-bundle are given")
    width, height = args.screen
    width = args.width or width
    height = args.height or height
    local_q800_disk = args.q800_disk_path if args.q800_disk_path is not None else args.hda
    info = build_vaio_quadra_elf(
        out_path=args.out, rom_path=args.rom, hda_path=None if q800 else args.hda,
        d_drive_file=args.d_drive_file,
        wdt_sec=args.wdt_sec, no_wdt=args.no_wdt, mac_width=width, mac_height=height, hud=not args.no_hud,
        boot_rec=args.boot_rec, addr32=not args.addr24, panel8=args.panel8,
        q800_kernel=args.q800_kernel, q800_bundle=args.q800_bundle,
        q800_disk_file=args.q800_disk_file,
        q800_disk_path=local_q800_disk if q800 else None,
        audio=not args.no_audio, audio_eapd_inv=args.audio_eapd_inv,
    )
    print(f"[vaio_quadra_boot] built {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
