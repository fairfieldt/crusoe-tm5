# VAIO ROM-free q800 Dross direct boot (runtime prerequisites)

This documents the Crusoe Quadra runtime side needed to boot an external, ROM-free 68040 Dross
`kernel.elf` + `boot.bundle` on the Sony VAIO PCG-C1MSX through the existing Multiboot1 /
netboot agent / Stage-1 path.  Nothing here changes Dross, writes flash/CMS, touches
`D:\dross\quadra.hda` or any Windows XP data.

## Host DRAM map (64 MiB guest, all below VAIO ACPI)

VAIO visible DRAM reaches 0x06EFFFFF (ACPI tables at 0x06EF0000; builders use 0x06E00000 as the
safe ceiling; TOM 0x07000000).  The Quadra runtime now uses:

| host physical range | use |
|---|---|
| `0x00010000..0x000100C0` | boot config (64 B Mac block + 64 B QCFG + QSYS) |
| `0x00100000..0x00200000` | 1 MiB Quadra ROM (Mac boot) / reserved, unused for ROM-free q800 |
| `0x00200000..0x00600000` | 4 MiB DAFB VRAM (guest PA `0xF9000000..0xF93FFFFF`) |
| `0x00600000..0x00A00000` | 4 MiB IO framebuffer shadow for blit diffing |
| `0x01000000..0x05000000` | **64 MiB guest RAM** (guest PA `0x00000000..0x03FFFFFF`) |
| `0x05000000..0x06800000` | relocated x86 loader ELF (`ELF_LINK_ADDR`, 24 MiB upload cap) |
| `0x06900000..0x06A00000` | high Stage-2 package slot (only when package > 0x7FFC0; else `0x00020000`) |

Every range is checked pairwise disjoint and `<= 0x06E00000` by
`vaio_quadra_boot._check_vaio_layout` at build time.  The loader's low regions (IVT, D: extent
table 0x1F000, PCI snapshot 0x40000, optional audio ring 0x00060000) remain clear.  Note
`Q_GUEST_RAM_MAX = 64 MiB`, replacing the old 32 MiB.

The 68040 JIT page table was extended for the larger guest: `J_PAGES_N = 20480` host pages
(`J_HOST_MAX = 0x05000000`, 80 MiB), `J_PAGES` at `0x00580000..0x005A7FFF`, and `J_HOT` moved to
`0x005A8000` (hot cache remains ~2.5 MiB; cold/opt tables unchanged).  Host pages of guest RAM,
the low ROM/VRAM/shadow and the DAFB blit are therefore all inside the JIT's translated range.

## External kernel + bundle interface

Python (`tm5/vaio_quadra_boot.py`):

```python
from vaio_quadra_boot import build_vaio_quadra_elf

info = build_vaio_quadra_elf(
    out_path=Path("/tmp/vaio-quadra-q800.elf"),
    q800_kernel=Path("kernel.elf"),        # big-endian ELF32 EM_68K ET_EXEC (Dross shared kernel)
    q800_bundle=Path("boot.bundle"),       # plain DROSSRV1 bundle
    wdt_sec=90, hud=True,
)
```

CLI:

```sh
PYTHONPATH=tm5 python3 tm5/vaio_quadra_boot.py \
  --out /tmp/vaio-quadra-q800.elf \
  --q800-kernel "$IMAGE/kernel.elf" --q800-bundle "$IMAGE/boot.bundle"
```

`q800_kernel` and `q800_bundle` must be given together.  Diskless is the default: `--hda` /
`hda_path` alone is refused and no `D:/dross/quadra.hda` lookup is compiled into the loader.

An optional q800 data image can be selected **only** with the exact separate path
`D:/dross/quadra-dross.hda`:

```python
info = build_vaio_quadra_elf(
    out_path=Path("/tmp/vaio-quadra-q800.elf"),
    q800_kernel=Path("kernel.elf"), q800_bundle=Path("boot.bundle"),
    q800_disk_file="dross/quadra-dross.hda",      # case/slashes normalised; any other path refused
    q800_disk_path=Path("/tmp/quadra-dross.hda"), # local copy used for its size
)
```

```sh
python3 tm5/vaio_quadra_boot.py --out /tmp/vaio-quadra-q800.elf \
  --q800-kernel kernel.elf --q800-bundle boot.bundle \
  --q800-disk-file dross/quadra-dross.hda --q800-disk-path /tmp/quadra-dross.hda
# --hda may stand in for --q800-disk-path (local size copy) when --q800-disk-file is given
```

`_q800_disk_rel` accepts only `dross/quadra-dross.hda` (case- and slash-insensitive, canonicalised
to that exact header string) and refuses `dross/quadra.hda`, traversal and every other name.  The
local copy must be 4 KiB-aligned in size; its sectors become QCFG `disk_blocks` and
`QDISK_EXTENTS`.  In the loader, `vaio_resolve_d_drive_mac_disk` clears the extent-table slot,
resolves the NTFS extent table and then verifies `VNE_OK`, magic, checksum, extent bounds and
`total_sectors == Q800_DISK_BLOCKS`; any failure prints a diagnostic, arms the 25 s watchdog and
halts **before** Stage-2 (no diskless fallback).  The runtime ESP SCSI implementation includes
2865's SYNCHRONIZE CACHE -> ATA FLUSH CACHE durability prerequisite (commits 47bf267a, 20cf963b).

Stage the resulting ELF through the existing netboot agent exactly as before; the 24 MiB
`VAIO_MAX_AGENT_UPLOAD` limit is enforced and never bypassed.

What the builder does:

1. Parses the kernel ELF's `PT_LOAD` segments (`parse_m68k_elf32`).
2. Mirrors QEMU `hw/m68k/q800.c` direct boot (`build_q800_boot_image`):
   - loads segments at their physical addresses and zero-fills `memsz - filesz`;
   - writes the 68040 reset PC vector (big-endian) at guest PA 4 (SP at PA 0 stays 0; the Dross
     entry code loads its own SP);
   - writes big-endian `bi_record` bootinfo at the highest PT_LOAD end (`__bootinfo`, also
     `records_guest_pa`): `BI_MACHTYPE=MACH_MAC`, `BI_CPUTYPE/FPUTYPE/MMUTYPE=68040`,
     `BI_MAC_CPUID`, `BI_MAC_MODEL=MAC_MODEL_Q800(35)`, `BI_MAC_MEMSIZE=64`,
     `BI_MEMCHUNK=(0,64 MiB)`, default macfb video records, `BI_MAC_SCCBASE=0x5000C020`,
     `BI_RAMDISK=(base,size)`, `BI_LAST`;
   - places the bundle at `(ram_size - len(bundle)) & ~0xFFF` (page aligned, top of guest RAM);
     the kernel receives the plain `DROSSRV1` bundle as its initrd.
3. Compresses the kernel RAM image (through the bootinfo page) and bundle with zlib RFC1950
   (`compress_q800_payloads`).
4. Emits a Multiboot1 ELF linked at `0x05000000` with the compressed streams as raw `.rodata`
   (`.incbin`), `Q800_BOOT=1`, and QCFG flag **`QCFG_F_NO_ROM` (`1 << 8`)**.  The 64-byte QCFG
   layout, `QCFG_OFF` and bits 0..7 are unchanged (bit 5 remains `QCFG_F_AUDIO`).

The x86 loader (`vaio_warm_loader.c`) handles `Q800_BOOT` by zeroing all 64 MiB of guest RAM and
inflating the two zlib streams directly into their final guest addresses with the freestanding
decoder `vaio_inflate.h` (no temporary expanded copy; stored/fixed/dynamic blocks, Adler-32
checked).  Any failure prints `Q800: ... inflate failed rc=N`, arms the 25 s watchdog and halts
back to netboot.  `QCFG_F_NO_ROM` tells `quadra_stage2_sys.platform_init` not to overwrite
guest RAM[0..7] with the (absent) Quadra ROM reset vectors; the Stage-2 core fetches the reset
vectors from guest RAM.

For diagnostics, when `QCFG_F_COM1_TRACE` is set, ESCC channel A TX bytes (Dross's q800 console)
are mirrored to COM1 (`com1_putc`); with the flag clear the SCC still has no host backend, as
before.  On physical VAIO builds `CFG_FLAG_QUIET_COM1` is set, so no COM1 port wait is emitted.

## Verification (source-level / offline)

- `tm5/test_vaio_q800_boot.py`: bootinfo/vector/initrd layout, host-layout disjointness below
  ACPI, JIT geometry, QCFG NO_ROM bit, host-compiled `vaio_inflate.h` across zlib levels and
  corrupt streams, compressed Multiboot ELF build (including the explicit
  `dross/quadra-dross.hda` extents option and Mac-file refusals), a synthetic ROM-free 64 MiB
  boot on `qemu-system-tm5`, and (when a managed q800 image is present) an interpreter
  (`M68K040_JIT=0`) boot of the real Dross shared kernel + `boot.bundle` at 64 MiB that reaches
  the kernel banner and reports `RAM up to 0x4000000`.
- Native JIT (extended `J_PAGES`/`J_HOT` geometry) was also exercised with the HW-TLB QEMU build
  `/tmp/m040jit/qfst-build/qemu-system-tm5` (`QEMU_TM5=...`, `M68K040_JIT=1`): a ROM-free 64 MiB
  synthetic boot passed and reported `JIT ... HOT=005A8020` with no faults.  The default
  `qemu/build/qemu-system-tm5` lacks the HW-TLB model and needs the interpreter fallback:
  build with `M68K040_JIT=0` in the environment before invoking `vaio_quadra_boot.py` /
  `build_vaio_quadra_elf` (fresh process; the embedded Stage-2 is then interpreter-only and
  needs no `QHWTLB`/HW-TLB QEMU features).  `CFG_F_JIT_OFF` (`1 << 24` in the Mac config flags
  word) remains available as a runtime dispatcher-only switch in JIT builds.
- Managed image inputs: `cargo xtask image q800 --out DIR` in Dross produces `kernel.elf` and
  `boot.bundle`; the latest managed builds live under
  `~/.local/state/dross/build/builds/q800/`.  The compact image (source `9193f7ca6b99`,
  `boot.bundle` 30,285,824 B, `kernel.elf` 5,176,260 B) builds a 13,407,460 B ELF with the disk
  option (12.8 MiB, below the 24 MiB cap), `disk_blocks=524288` for a 256 MiB disposable ext4.
  Diagnostic compatibility check only; Dross source is not modified here.
- ESP + disposable ext4: off-system `qemu-system-m68k -M q800` with the same managed compact image
  and a fresh 256 MiB disposable `mke2fs` image (UUID `d0550000-0000-4000-8000-713830300001`,
  label `dross-q800`, `/home` + `/settings`) reaches `q800-scsi: 524288 blocks`, `fsd: ext4
  ready`, `init: wait fsready 60000: Ok("ready")`, `init: all checks passed`,
  `oscar-windowd: first frame`, `oscar-launcher: started oscar-notepad`, and the Notepad window.
  On the TM5800 runtime, 68040 ESP tests read 8/32/128-sector chunks (up to 64 KiB, both
  bulk PDMA and the RFLAGS-polling transfer shape used by `q800-scsi`) from the disposable image
  through `QDISK_IDE_SLAVE` successfully (D7=`0x600D`), and the same managed image + disk reaches
  `q800-scsi: 524288 blocks` and `fsd: no GPT: the filesystem is the whole disk` under the
  TM5800 emulator.  Full desktop completion under `qemu-system-tm5` TCG is not practical: it
  emulates only ~50–300k 68040 instructions/s, so a desktop boot takes tens of minutes; this is
  emulator throughput, not an ESP stall.  Use `qemu-system-m68k` for fast full-desktop
  qualification and real VAIO silicon for the physical run.  The 2865 SYNCHRONIZE CACHE flush is
  included in the ESP model and its extents/write/flush differential test passes.

## Separate constraints (not solved by this boot prerequisite)

**Disk.**  This mode boots diskless (`QDISK_NONE`; the loader does not even resolve a D: file).
Dross's q800 disk build expects the ESP SCSI controller with target 0; a separate ext4 image on
the VAIO D: drive would need (a) a loader-side NTFS resolver for a new path (the existing
`M68K_D_DRIVE_FILE` resolver is tied to the Mac `dross/quadra.hda`, which must not be overwritten
or reused for Dross), (b) exposing it as `QDISK_EXTENTS` SCSI target 0 at 64 MiB, and (c) operator
permission to provision that separate image on the VAIO.  Not exercised on hardware here.

**Audio.**  `quadra_stage2_io` models the EASC/ASC registers/FIFO/timing and its timing/IRQ
behaviour, but does not play generated samples (`QCFG_F_AUDIO` is ignored by the native Quadra
IO path; the ALi M5451 init in the loader is only enabled for the Mac Plus build).  Dross's
`q800-audio` driver therefore has no audible output on the VAIO until a separate runtime change
wires EASC output to the ALi M5451 AC'97 (task #2866).  This prerequisite leaves
`QCFG_F_AUDIO` / bit 5 and the QCFG word layout untouched.
