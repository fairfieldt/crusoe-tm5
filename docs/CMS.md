# Transmeta CMS archaeology

The current end-to-end recovery record is [CMS-ARCHAEOLOGY.md](CMS-ARCHAEOLOGY.md). It includes the successful
two-pass bank dump, reconstructed Sony images, and recovered capsule verifier. The earlier investigation notes below
are retained for their experimental detail; where their interim status differs, the dated recovery record supersedes
it.

The goal is not only to recover the Sony VAIO PCG-C1MSX's Code Morphing Software, but to boot a deliberately modified
CMS without making the machine unrecoverable. No CMS or flash write has been attempted.

## Machine layout

The machine reports CMS revision 4.3.0-9-197. Its fitted 128 MiB of RAM ends at 0x08000000, while PCI configuration
register 0x4a reports top-of-x86-memory 0x0700. The hidden range is therefore 0x07000000-0x08000000, 16 MiB.

The PCG-C1MW service manual applies to this C1MSX generation. Its block diagram shows:

- a 2 MiB Fujitsu MBM29F016A parallel flash on the southbridge X-Bus;
- a separate 93LC56BT mode-bit EEPROM; and
- a 30-pin Transmeta Debug Module connector.

The TM5800 design guide explains the combined-ROM wiring. EPROMA[2:1] select four 512 KiB banks. The lower three banks
hold CMS and the upper bank holds the x86 BIOS. Once CMS has decompressed, the processor fixes EPROMA[2:1] at 11b so
x86 sees only the BIOS bank. The lower banks are normally sector-protected; CMS temporarily unprotects them during an
authorized upgrade.

References:

- Sony block diagram: https://www.manualslib.com/manual/161158/Sony-Vaio-Pcg-C1mw.html?page=4
- TM5800 combined ROM: https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_SysDesGuide_7-17-02.pdf#page=96
- TM5800 debug connector: https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_SysDesGuide_7-17-02.pdf#page=108
- MBM29F016A data sheet: https://www.alldatasheet.com/datasheet-pdf/pdf/61791/FUJITSU/MBM29F016A.html
- IDE-DMA report: https://www.realworldtech.com/crusoe-exposed/3/

Sony's R0248E0 BIOS updater expands to a 512 KiB BIOS body plus its update metadata, consistent with the upper bank.
It is not a full 2 MiB flash image and contains no recoverable CMS copy:
https://s2.download.vaiolibrary.com/ftp.vaio-link.com/PUB/VAIO/BIOS/R0248E0_WP.EXE

## IDE DMA capture

`vaio/cms-dump.conf` asks the ALi M5229 IDE controller to write physical 0x07000000-0x08000000 to unused tail sectors.
Before the physical address is used, the kit:

1. parses and validates the complete MBR/EBR partition map;
2. PIO-saves 255 sectors at 0x950e4d1, after the last partition and a 16-sector guard;
3. proves an ordinary memory-to-disk DMA write there and PIO-compares it;
4. captures the hidden range in 129 transfers and reads each transfer back by PIO; and
5. stops DMA, PIO-restores the saved sectors, flushes, and compares them before releasing the capture.

Two cold-boot runs produced byte-identical files:

```text
bytes=16777216
zero=0
ff=16777216
fnv1a=2e1c9dc5
sha256=dffab0dd410657cb30c7b2fd7f2586a4792e8472e58882b3532581f8111a646d
```

The diagnostic run recorded:

```text
host_revision=0x02
host_command=0x0006
host_status=0x2200
top_of_memory_register=0x0700
sm_ram_control=0x0a
extended_sm_ram_control=0x3f
ide_status_before=0x0290
ide_status_after=0x0290
bus_master_before=0x20
bus_master_after=0x24
```

TOM confirms the intended boundary. The unchanged IDE status and clear bus-master failure bit make a disk-controller
or target-abort failure unlikely. On this TM5800 revision the host bridge services or filters the protected range as
all ones; IDE DMA does not expose it.

The captures and run logs are in `results/vaio-cms-dump-20261213/` in the primary checkout. Both original capture
files also remain on the VAIO data disk.

## Vendor MSR mailbox

Compaq SoftPaq SP24459 contains the Transmeta XP driver used by the official upgrade tool. Reverse engineering that
driver found a private MSR mailbox rather than ordinary physical loads. The analyzed XP driver
(`F1539_CMSDrv.sys`) has SHA-256 `a27237bf8e291eb6a7b1def60564d2c428a55dfe323e351ba2b003b2bd1887f8`; its
user DLL (`F1949_CMSDll.dll`) has SHA-256 `a94b8adaa784c95d71b1403d95e2c55b98c431c14d75ac9a1c2207dbe693babb`.

- selectors 0x80868001 through 0x80868005 name five upload/download regions;
- RDMSR of a selector returns status in EAX and dword count in EDX;
- a read writes the kernel buffer pointer in EAX and selector in EDX to MSR 0x80868000, then reads status from that
  MSR; and
- a write puts the buffer pointer in EAX and dword count in EDX into the selector MSR, then reads status from
  0x80868000.

The DLL maps upload IOCTLs 0x9c406440-0x9c406450 to the five selectors. Its size IOCTLs are 0x9c406454, 0x9c40645c,
0x9c406458, 0x9c406460 and 0x9c406464. Download uses 0x9c40e418-0x9c40e428 and a second pass at
0x9c40e42c-0x9c40e43c. The driver only moves bytes through the mailbox; the running CMS decides whether a request is
allowed.

A read-only probe against the unmodified vendor driver on this Sony returned:

```text
CMS version: 4.3.0-9-197
recovery mode: 0
region 0: 0 bytes
region 1: 0 bytes
region 2: 2048 bytes, all ff
region 3: 65536 bytes, all ff
region 4: 296 bytes, 222 zero and 30 ff bytes
```

The two upload classes associated with the main update paths explicitly report zero length. Region 4 is a small
register/configuration block, not the translator. This path confirms the mailbox protocol, but this production CMS
does not permit a resident-image upload. The temporary XP driver and probe were removed immediately afterward, and
the machine was returned to resident Dross.

`vaio/cms-msr-read.c` is the exact read-only probe. It deliberately contains no download IOCTL and uses `CREATE_NEW`
for every output. Build an XP-compatible, no-CRT binary with:

```sh
i686-w64-mingw32-gcc -std=c11 -Os -Wall -Wextra -Werror -ffreestanding -fno-stack-protector -nostdlib \
  -Wl,--subsystem,console -Wl,--entry,mainCRTStartup \
  -o target/cms-msr-read.exe vaio/cms-msr-read.c -lkernel32
```

## A genuine update image

Internet Archive item `compaqtc1000tabletpc` contains SP24459, Transmeta's CMS Upgrade Tool 1.1.21 for the Compaq
tc1000. The relevant hashes are:

```text
SP24459.exe
  sha256 65f285307c9f266339dba6e86c386008548f7e7b45bde81d3a190785315704a5
F1995_cms62.0.14.4.01.cru
  bytes  484644
  sha256 f646909fcb9554c3b07af1cca02c20dbf0832b6cdae8be5f41d3d32129d44883
uncompressed payload
  bytes  1196641
  sha256 d926d128803db9a7997b72ee950da7497bbe5e77a0fb139d6ea34c988efeebcc
```

The `.cru` file has a 192-byte header, a gzip stream at offset 0xc0, and a 60-byte trailer. Its version is
`20030501 16:35 official release 62.0.1-4.4.0#1`. Header field 0x24 is 0x8e000, matching the reported tc1000 flash
offset. The payload contains native CMS strings and `dsa_verify`; the trailer is three 20-byte values. That is strong
evidence of an authenticated update, but the precise signed ranges and key policy are not yet proved.

The public archive is at https://archive.org/details/compaqtc1000tabletpc. A period experiment also records an
installed CMS and recovery CMS marked `Unsigned`, so unsigned development builds existed even though the field
updater normally carries signature material:
https://phantom.sannata.org/viewtopic.php?start=22&t=23634

The tc1000 package is useful as a format and protocol specimen. It must not be installed on the Sony: the OEM
compatibility data and flash layout have not been shown compatible, and no complete Sony flash backup exists yet.

## Software avenues checked on 2026-12-13

The detailed reports and read-only captures are in `results/vaio-cms-software-20261213/` in the primary checkout.
No CMS download, flash command, SDRAM-controller write, or nonvolatile write was issued.

1. **Sony recovery media:** all ten C1MSX/C1MZX discs were hash-checked and their PAC files, InstallShield sets,
   archives and factory images were expanded and searched. They contain no Sony CMS image, `.cru`, CMS updater,
   CMS driver, key or update log. `sony-recovery.md` records the complete negative result.
2. **Official update protocol:** the Compaq driver and DLL expose five CMS-mediated regions: normal CMS, recovery
   CMS, OEM configuration, boot code and the write-cycle table. Downloads synchronously validate and program flash;
   the second IOCTL family is an error fallback, not stage/commit. There is no volatile loader, next-boot selector or
   recovery-mode setter. `upgrade-protocol.md` has the IOCTL and MSR maps.
3. **Capsule authentication:** two public capsules have the same valid embedded DSA-1024 public parameters, but none
   of the tested trailer assignments, byte orders or common SHA-1 ranges verifies with that key. There is no repeated
   DSA component, obvious unsigned-field bypass, or Windows-side signature check: acceptance is inside CMS.
   `cru_inspect.py` reproduces the format and cryptographic tests; `capsule-auth.md` records their limits.
4. **Recovery mode:** CPUID reports recovery inactive. The official software can query this bit, but contains no
   supported transition into recovery. Its only recovery-CMS operation is a nonvolatile download. Forcing an
   undocumented transition without a complete flash image would not be a recoverable experiment.
5. **Virtual ROM-bank control:** a read-only Dross observer found host-bridge A1 equal to `0x06`, which happens to
   equal the later TM5900 ROMCTL default for parallel bank 3. The TM5800 guide, however, explicitly reserves A1-A3.
   Two guarded attempts to use only the successor's `0xc0`/`0x40` mode commands returned by watchdog/reboot but did
   not produce the proof-of-restoration report, so no bank-select write was attempted. The captured 512 KiB system
   window is the Sony/Phoenix x86 BIOS bank, not CMS. The unproved ROMCTL experiment was removed rather than retained
   as an option.
6. **SDRAM aliasing:** function 1 reports `SD_CTRL=0x00000100`: bank 1 is the valid live bank, while bank 0 and its
   geometry are zero. The documented VERIFY operation can only change the error register; COMMIT is what applies an
   address-map change, and a failed commit can clear VALID. Reprogramming the live SDRAM controller is therefore not
   a safe read primitive for the hidden 16 MiB.

The successful observer also saved the top 512 KiB ROM window and the 64 KiB legacy window. It wrote only PCI
configuration address port 0xcf8, never configuration data, and mapped both ROM ranges read-only. Its evidence is
`transmeta-observe-20261213.txt`, `transmeta-system-rom-20261213.bin` and
`transmeta-legacy-rom-20261213.bin`.

### Boot path for later probes

The repository's older one-off-kit path deliberately stages a kernel and bundle through XP, so the inventory run and
the guarded A1 attempts each made an XP round trip. Resident Dross already supports full `boot.bin` trial images over
SSH, with a chipset-watchdog rollback. Further hardware probes must use that resident trial path, or a direct
resident native service; XP is not the default experiment harness anymore.

## Path to a modified CMS

The order matters:

1. **Continue off-machine Sony-specific recovery.** Analyze the captured Phoenix BIOS for vendor flash/bank-control
   code, and search period Sony service releases and Transmeta development material for a C1-series capsule, a debug
   mailbox, or Crusoe upgrade-security definitions. These are now the least risky software leads.
2. **Recover and map the Sony image.** If a safe bank-read primitive is found, capture each 512 KiB bank twice and
   compare it before interpreting primary/recovery CMS and OEM/configuration records. Do not assume the successor's
   ROMCTL semantics apply to TM5800.
3. **Resolve authentication off-machine.** Trace the `.cru` header and three 20-byte trailer values into the
   payload's `dsa_verify` call sites. Determine whether verification protects only field updates, the booted image,
   or both. Do not infer that physical programming bypasses boot verification.
4. **Back up the nonvolatile state before any write.** If software still cannot produce a complete verified dump,
   read the 2 MiB MBM29F016A and separate 93LC56BT externally before issuing an update or changing a mode bit.
5. **Use the TDM connector for the first modified boot.** The design guide says the 30-pin TDCA is used for flashing
   CMS and mode ROM, JTAG/ICE, and processor reset, and that the TDM can supply its own serial flash. An external,
   level-safe flash emulator or recovered TDM is therefore the best candidate for selecting a test image without
   erasing the Sony flash. First identify the connector orientation and continuity on this board; do not attach a
   generic JTAG adapter blindly.
6. **Make the smallest observable modification.** Once a reversible boot path exists, change a version/banner datum
   or another inert payload byte, rebuild the exact container, and prove the modified bytes ran. Native VLIW code
   changes come only after the image format, decompression and verification boundaries are understood.

Other PCI bus masters are now low priority: they reach the same host bridge that returned ones to IDE. SMRAM control
does not expose CMS RAM, and the x86-visible X-Bus window is held on the BIOS bank by EPROMA[2:1]. The remaining
software-only dump leads are Sony-specific flash/bank code in the captured BIOS, an undiscovered CMS debug mailbox,
or a documented TM5800-safe way to control those bank signals.
