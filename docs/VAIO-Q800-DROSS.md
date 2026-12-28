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
| `0x00A00000..0x00A02000` | 8 KiB USB HID OHCI queues (loader-owned DMA region; Stage-2 reads reports) |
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

## USB keyboard and mouse

`tm5/vaio_usb_hid.h` is included by the x86 loader (`USB_HID_GUEST_PA` = `0x00A00000`): after
`ohci_bios_handoff()` it starts both OHCI controllers, walks any hubs, scans every interface of
each configuration descriptor (the Pi gadget's configuration 1 puts CDC-ECM first, then HID boot
keyboard and mouse), enables boot protocol on the HID interfaces and queues their interrupt-IN
transfers.  The controller writes reports into the bounded 8 KiB region while Stage-2 runs;
`tm5/quadra_stage2_usb.py` validates the header magic, size guard and fixed endpoint slots, reads
finished reports via `ld32_phys`, turns them into PS/2 bytes and feeds the existing PS/2-to-ADB
keyboard/mouse path.  Linux gadget zero-length reports are skipped.  A controller that ends with
no HID endpoint is stopped cleanly (interrupts off, HCFS reset, list registers cleared); devices
plugged in after the loader's scan are not seen until the next start.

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

With the existing debug HUD/boot-recorder flags (`QCFG_F_HUD`, or `QCFG_F_BOOTREC` in JIT builds;
no new option) the same ESCC channel A TX bytes are also recorded in a bounded ring of
`quadra_stage2_io.SCC_TXT_BASE` (reserved CMS RAM 0x00B83000, no guest-RAM or USB-DMA overlap):
one u32 cell per character, `\r` ignored, `\n` starts the next of 6 lines (80 characters each,
beyond that dropped) and increments the newline count.  `quadra_stage2_hud.scc_draw` shows the
last 6 lines in uppercase ASCII at 6x8-pixel cells (5x7 font, full ASCII) plus a final
`NL xxxxxxxx` row (newline count in hex): 80 columns x 7 rows = 480x56 px.  When that block is
clear of the centered Mac screen, the left HUD column and the right boot-recorder column it is
drawn in the top border at (240, 0) — the qualified 1280x600 panel with a 640x480 Mac has the
HUD at x 94..225, the Mac at y 60..539 and the recorder at x 1054..1185, so nothing overlaps and
no refresh overwrites anything else; otherwise it falls back to the bottom-left overlay
(8, fb_height - 64).  It draws only cells whose glyph changed and only once a byte has been seen;
read ESCC channel A data (GPA 0x5000C006 / 0x5000C026) writes for the text, e.g.
`launcher: lists ...`, `launcher: started ...`, `first window frame`, `panic: restarting`.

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

The TM5800 model also passed ESP reads of 8, 32 and 128 sectors on a disposable
`QDISK_IDE_SLAVE` image, including the RFLAGS polling used by Dross. ESP writes,
extent boundaries and `SYNCHRONIZE CACHE` were checked separately. With the
complete Dross image the TM5800 model reached SCSI geometry and fsd's
whole-disk probe. This is not a full desktop result on the Crusoe runtime:
the measured TCG runs ranged from about 50,000 to 300,000 guest instructions
per second, and the runs stopped at their instruction budgets. The same
image and disk mounted ext4 and drew Notepad on `qemu-system-m68k`.

## Shutdown, restart and the probe deadline (runtime side)

Quadra builds end a run through the VAIO's ACPI S4 + RTC alarm cold cycle, never by relying on the
ALi M7101 watchdog's warm reset (which stops POST at BIOS `0211`/F1 after USB use).  The code is
in `tm5/quadra_stage2_s4.py` with the shutdown quiesce hooks in `tm5/quadra_stage2_io.py`.

- **Guest handshake.**  The q800 VIA2 power-off bit (`PRB` bit 2 clear with `DDRB` bit 2 output)
  is the only clean guest-shutdown signal.  Dross init must finish its filesystem drain before
  the kernel writes VIA2 (the q800 kernel/init side is a separate Dross task; a failed drain or
  panic never writes VIA2).  On emulator builds (`CFG_FLAG_QUIET_COM1` clear) the old
  `Q:SHUTDOWN`/qemu_exit path is unchanged; VAIO builds branch to the S4 path.
- **Quiesce and S4 order.**  `io_quiesce` cancels pending ESP work, resets ESP and drops its
  IRQ/DRQ, lowers emulated ASC/SONIC IRQs, then issues a bounded ATA FLUSH CACHE (`0xE7`) and
  checks BSY/status.  A failed or timed-out flush aborts before any power-off decision.  Major
  work then reads the two OHCI BAR0s from PCI config (`00:0f.0`, `00:14.0`; they are
  BIOS/Linux-assigned, never fixed — e.g. `0x40103000`/`0x000E0000` in a Linux boot, and an
  absent controller or invalid memory BAR aborts with `S4:abort-ohci`).  Before any OHCI
  register write it probes HcRevision (offset 0) via `ld32_mmio` (`#86a`) at the raw config
  BAR and accepts only `0x10`/`0x11`; if that fails and the BAR is inside the documented PCI
  memory window `0xE8000000..0xE8300000` (CPU `0x40000000..0x40300000`) it probes the
  CPU-window translation `BAR-0xA8000000` (e.g. `0xE8103000` -> `0x40103000`) with the same
  required value.  No other address range is translated.  Both probe results and the chosen
  access base are recorded and printed (`OHCI R1=... R2=... A=...`); if neither probe returns
  a valid OHCI revision it aborts with `CHK=4` and no register writes occur.  `s4_mmio_read32`
  keeps the original `mov R_TMP,R_A0; ld32_mmio(R_V0,R_TMP); nop; nop; ret` wrapper: native
  instruction tests execute both wrappers for real and confirm arguments/results are not
  clobbered, so a direct-`R_A0` variant was reverted as speculative.  The physical
  `CHK=9 V1=F0002D5C` read is not an OHCI control value; if a load did not take effect, `R_V0`
  would still hold the raw TSC low 32 bits left by `s4_delay_us`, so that value alone does not
  identify a register bit pattern.  The subsequent physical probe run returned `R1=R2=FFFFFFFF`
  and `A=00000000`, aborting `CHK=4` before any register write.  Stock CMS/ISA identify
  `op=0x40 x=17` as a ROM/flash-context load (`ld.rom`, used for the `0xFFFFFE00` bank footer),
  not a proven native PCI MMIO read; the Python/QEMU models map it to ROM/emulated MMIO and
  therefore cannot validate PCI reachability.  The probe is retained only as a fail-closed
  guard; no further #86a address probes should be added.  It then stops both ALi M5237
  OHCI controllers with verified readback: interrupts disabled, root-hub power off, HcControl
  HCFS/list/IE/IR cleared (RWC preserved), bounded wait for HcCommandStatus.HCR self-clear;
  because HCR leaves OHCI in SUSPEND with HcInterruptEnable.MIE set, interrupts are disabled
  again (HcInterruptDisable, not a write of 0 to the write-1-to-set Enable register) and
  HcControl is re-asserted to USBRESET/RWC and re-read, then HCCA/control/bulk head pointers
  and periodic start are re-read as zero and MIE is verified clear.  HcFmInterval is never
  written (ALi M5237 quirk).  Then clear and verify PCI command BUS_MASTER for each controller.
  A missing ID, invalid memory BAR, failed HcRevision probe at both candidate bases (CHK=4),
  stuck HCR/HCFS/DMA/MIE or BUS_MASTER readback aborts `S4:abort-ohci`; diagnostics are
  emitted only on failure as three SCC-A/HUD lines: `OHCI R1=xxxxxxxx R2=xxxxxxxx A=xxxxxxxx`,
  `OHCI BDF=xxxxxxxx BAR=xxxxxxxx` and `CHK=xxxxxxxx V1=xxxxxxxx V2=xxxxxxxx`, with
  CHK codes 1=ID, 2=BAR not memory, 3=BAR zero/all-ones, 4=HcRevision probe failed (V1=raw
  BAR read, V2=translated read), 5=HCR timeout, 6=DMA readback,
  7=MIE still set, 8=BUS_MASTER readback, 9=post-HCR HcControl state (V1=readback,
  V2=expected/offset).  It reads
  the ALi M5451 I/O BAR0 from config, stops its AC'97 audio DMA/channels, and clears/verifies
  PCI BUS_MASTER; a truly absent function (ID `0xFFFFFFFF`) is skipped, while a present device
  with an unexpected ID or invalid/out-of-range I/O BAR aborts `S4:abort-audio`.  Then it
  quiets the pointing stick/keyboard, programs and reads back
  the CMOS RTC alarm 8 s ahead (including day register `0x0D` bits 0-5, with day `0` when the
  alarm crosses midnight; BCD/binary and 12/24-hour formats supported), clears PM1 RTC/wake
  status and enables/verifies `RTC_EVENT`, performs the Sony ALi M7101 PMU GP14/S4 prep plus
  H8S EC handshake, and writes `SLP_TYP=4` then `SLP_EN`.
- **PM1 control port.**  Under Stage-2 takeover (SMM off) the real ALi M7101 `PM1_CNT` is I/O
  port `0x8004`; the Sony FADT `0x8086` is an SMM trap that floats `0xFFFF` when SMM is off
  (`docs/TM5800-REAL-SILICON-QUIRKS.md` §4.2).  The S4 code probes both, prefers `0x8004` when
  it is not `0xFFFF` and has `SCI_EN` (bit 0), and only falls back to `0x8086` when that is the
  valid one; otherwise it aborts without power-off.
- **Abort vs. emergency.**  Any failed proof (flush, OHCI config, RTC readback/UIP timeout,
  no valid `PM1_CNT`/`SCI_EN`, OHCI/audio config or stop proof, RTC wake-enable readback, PMU
  GP14/S4 readback) records a status
  and spins **without** writing `SLP_EN`; the loader watchdog is then the only emergency bound.
  If the S4 write itself does not switch the machine off within 3 s, the runtime arms the ALi
  M7101 watchdog for 3 s and records `S4_ST_EMERGENCY`, never clean completion.
- **Visible S4 progress/abort.**  `s4_guest_shutdown` runs synchronously inside `platform_poll`
  and does not return once it starts the S4 sequence, so the periodic HUD stops.  The runtime
  therefore force-redraws the HUD and the SCC-A text (`hud_force_draw`, independent of the
  250 ms cadence) at S4 entry, after each completed phase and on every abort/timeout/emergency.
  Progress lines in the retained SCC-A text are `S4:q` (after io quiesce), `S4:usb` (OHCI/audio),
  `S4:rtc`, `S4:pm1`, `S4:pmu`, `S4:ec`; a failure immediately appends and redraws
  `S4:abort-ohci`, `S4:abort-flush`, `S4:abort-rtc`, `S4:abort-pm1`, `S4:abort-pmu`,
  `S4:abort-audio`,
  `S4:timeout`, or `S4:emergency`.  Thus a frozen last frame followed by the watchdog no longer
  hides which check failed.  The guest q800 kernel's compiled `SYSTEM_EXIT` path writes
  `DDRB`/`PRB` at `0x50002400`/`0x50002000` and then executes `stop #0x2700`; native Stage-2
  processes the VIA2 PRB write to set `SHUTDOWN` and checks it before handling the STOPped CPU,
  so the guest STOP cannot suppress the S4 dispatch.
- **Probe deadline.**  The ELF builder derives the deadline from `--wdt-sec`: actual watchdog
  seconds minus a 30 s shutdown-request grace (covering Dross init's 20 s `DRAIN_NS` plus
  service/graphics stop) and a 10 s margin for the S4 sequence/emergency status.  For
  `--wdt-sec 300` (reg `0xCC=0x85`, 300 s) the deadline fires at 260 s; for `--no-wdt` or a
  watchdog too short for grace+margin, no deadline is emitted.  `vaio_warm_loader.c` reloads
  the watchdog with the configured value immediately before the Stage-2 `WRMSR` handoff (the
  earlier arm still catches a hang in framebuffer/audio/NTFS-resolve work), so the full window
  starts at Stage-2 entry instead of being silently eaten by loader work.  At the deadline
  Stage-2 injects the ordinary `shutdown\r` command one byte at a time into SCC-A RX (the
  guest's `q800-console` service calls its initctl power-off path).  It waits up to the 30 s
  grace for the guest's VIA2 power-off; if that arrives, the S4 sequence runs as
  `S4_ST_CLEAN_DEADLINE`; if the grace expires first, the runtime records
  `S4_ST_TIMEOUT`/`S4:timeout`, does **not** force an unclean S4, and leaves the watchdog as the
  only emergency fallback.  A guest VIA2 power-off arriving after the grace timeout is still
  accepted as `S4_ST_CLEAN_LATE`/`S4:clean-late`, but only after the same flush proof passes.
- **Clock accounting.**  The deadline uses the TM5800 hardware TSC (`CSR 4e0:62/63`) at the
  fixed nominal 860.05 MHz (same as the proven RV32 S4 code and platform clock), not emulated
  instruction time.  The runtime does not dynamically calibrate it; physical Dross guest logs
  calibrating TSC against the 8254 read 860.033-860.086 MHz (~0.02% spread, under 0.1 s over
  300 s).  `s4_init` captures the start once and every poll compares modular unsigned elapsed
  ticks (`now - start` mod 2^32) against the remaining/grace limits, so crossing the low-32
  boundary of TSC>>20 (about 60.6 days after TSC zero if firmware did not reset it) cannot
  invert the comparison.
- **Status.**  `S4_STATUS` in SYS state records idle/request/clean/clean-deadline/timeout/
  abort-flush/abort-ohci/abort-rtc/abort-pm1/abort-pmu/emergency/clean-late.  The same events are appended
  to the SCC-A diagnostic text ring shown by the HUD/camera (`S4:clean`, `S4:clean-deadline`,
  `S4:deadline`, `S4:timeout`, `S4:abort-flush`, `S4:abort-ohci`, `S4:abort-rtc`,
  `S4:abort-pm1`, `S4:abort-pmu`, `S4:abort-audio`, `S4:emergency`, `S4:clean-late`, plus
  progress lines above).  `s4_redraw` only calls `plat_now` + `hud_force_draw`; tests assert
  it does not alter `S4_STATE`/`S4_STATUS`/deadline/grace or the `S4_WORK` scratch array.
- **Offline tests.**  `tm5/test_quadra_stage2_s4.py` executes the generated Stage-2 binary on
  the TM5800 interpreter with device models for CMOS/PM1/PMU/PCI/KBC/OHCI/M5451/SCC and asserts
  exact register writes, ordering, all abort paths, deadline injection/grace timeout and the
  bounded ATA flush; `tm5/test_vaio_q800_boot.py` checks the deadline policy.  No physical VAIO
  run is part of this branch.

## Checking a physical run

Use the netboot agent's S4 cold cycle, not a warm reboot from XP. If a new
D: file must be provisioned in XP, use the documented DrossRestart cold
cycle for the return to netboot; a plain Windows restart can stall at BIOS
`0211`/F1. Verify the new disk by readback and never replace an existing Mac
or i586 image. A bounded trial can stay up for five minutes (`--wdt-sec 300`)
to let an observer check the panel and keyboard. Staging plus watchdog
return to Linux netboot alone does **not** prove a presented app frame,
storage persistence or audible playback.

## Audio and memory limits

The EASC output goes to the loader's private ALi M5451 AC'97 ring when the
loader reports a valid device. The runtime downmixes to mono; there is no
capture path. `--no-audio` skips M5451 initialization for diagnosis. See
[the audio notes](QUADRA-VAIO-AUDIO.md) for the difference between the tested
ASC-to-ring behavior and physical speaker verification.

Dross's desktop image expects ESP SCSI target 0. Use the explicit separate
Dross data file above for that image; diskless mode is for diagnostics and
does not satisfy the desktop's fsd readiness check. Never use the old Mac
disk or the i586 boot-slot image as Dross's data disk.

The managed q800 VM ordinarily has 128 MiB. At this runtime's 64 MiB, the
compact Dross image passed each app individually with Notepad open in q800
QEMU; several large app windows open at once can exhaust the guest's RAM.
