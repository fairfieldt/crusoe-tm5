# Sony VAIO TM5800 CMS recovery

Date: 2026-12-14

Machine: Sony VAIO PCG-C1MSX, Transmeta TM5800, active CMS 4.3.0-9-197.

The immediate objective was to recover Sony's Code Morphing Software (CMS) without changing nonvolatile state. The
longer-term objective is to boot a deliberately modified CMS while retaining a reliable way back to the factory
image.

The main recovery result is complete: all four 512 KiB views of the 2 MiB parallel flash are represented in the
captures. The three lower banks containing CMS, boot code, and OEM data were each read twice with identical results;
the upper bank is the captured Phoenix x86 BIOS. The normal and recovery CMS images have been reconstructed and
decompressed. No flash erase, flash program command, ROM-window write, mode-EEPROM write, or CMS download has been
issued.

This is a recovery of the **flash-resident CMS image**, not yet a dump of the separate 16 MiB hidden RAM range used by
the running translator. The flash recovery is sufficient to begin constructing a modified persistent image. A later
instrumented CMS may also provide the cleanest software route to exporting its live hidden RAM.

## Hardware model

The machine has 128 MiB of SDRAM. Host-bridge top-of-x86-memory is 112 MiB, leaving physical
`0x07000000..0x08000000` hidden from ordinary x86 accesses. That 16 MiB range is where the running CMS keeps native
code and translation state.

The Sony service documentation and TM5800 design guide show a 2 MiB Fujitsu MBM29F016A parallel flash on the
southbridge X-Bus. Processor outputs EPROMA[2:1] select one of four 512 KiB banks. After CMS startup, x86 normally sees
bank 3 at `0xfff80000..0xffffffff`; banks 0 through 2 contain the CMS-related data.

The recovered logical flash layout is:

| Flash range | Bank | Recovered contents |
|---|---:|---|
| `0x000000..0x07ffff` | 0 | recovery CMS prefix, boot envelope, and two OEM-table copies |
| `0x080000..0x0fffff` | 1 | recovery CMS continuation and the beginning of normal CMS |
| `0x100000..0x17ffff` | 2 | remainder of normal CMS and erased space |
| `0x180000..0x1fffff` | 3 | Sony/Phoenix x86 BIOS R0248E0 |

The board also has a separate 93LC56BT mode-bit EEPROM. It was not needed for these reads and has not been changed or
dumped as part of this work.

## Safety model

Every live ROM-bank experiment followed these rules:

1. Require PCI vendor `0x1279`, device `0x0395`, and four consecutive initial A1 readbacks of `0x06`.
2. Map the 512 KiB system-ROM window read-only.
3. Save the entire bank-3 BIOS window before changing A1.
4. After each selected-bank snapshot, explicitly write `0x06` and require both four exact A1 readbacks and a
   byte-for-byte match of the complete BIOS window.
5. If any readback is unexpected, the TOW bit appears, or the BIOS comparison fails, withhold disk startup and let
   the already-armed ALi M7101 watchdog reset the unconfirmed trial.
6. Start writable storage only after the register and BIOS-window restoration checks pass.
7. Create evidence files exclusively, sync them, read them back, and never overwrite an earlier capture.
8. Leave the trial boot unconfirmed so the watchdog returns to the resident image after the evidence is durable.

The probe has no flash-command implementation and maps the ROM window without write permission. The successful dump
performed 12 PCI configuration-data writes: six bank selections and six explicit `0x06` restorations.

The implementation is in `dross/user/pcid/src/bin/transmeta-romctl.rs`; the final boot graph is
`dross/vaio/transmeta-romctl-dump.conf`.

## Investigation sequence

### 1. Establishing the hidden-memory boundary

CPUID reports CMS 4.3.0-9-197. The host bridge reports top-of-x86-memory `0x0700`, corresponding to 112 MiB, while
the fitted memory ends at 128 MiB. This confirmed the expected 16 MiB CMS reservation at
`0x07000000..0x08000000`.

Ordinary x86 loads cannot address that memory, so the first experiment followed the period Real World Technologies
report and used the ALi M5229 IDE controller as a bus master.

### 2. IDE-DMA capture attempt

The DMA experiment first parsed and validated the disk partition map, saved unused tail sectors, proved an ordinary
memory-to-disk DMA transfer in the scratch area, and read it back through PIO. It then directed 129 bounded DMA
transfers at the hidden 16 MiB range, PIO-read every result, restored the saved sectors, flushed, and compared the
restoration.

Two cold-boot runs were identical and entirely `0xff`:

```text
bytes=16777216
zero=0
ff=16777216
sha256=dffab0dd410657cb30c7b2fd7f2586a4792e8472e58882b3532581f8111a646d
```

The controller did not report a bus-master or target-abort failure. The useful conclusion was negative: this TM5800
host bridge services or filters DMA reads of the protected range as all ones. Trying another conventional PCI bus
master was therefore unlikely to change the result.

### 3. Vendor update stack and recovery media

The Sony C1MSX/C1MZX recovery set was hash-checked and expanded through its PAC files, InstallShield sets, archives,
and factory-image streams. It contains the stock Microsoft `crusoe.sys`, but no Sony CMS capsule, CMS updater,
private key, driver, or update log.

The Transmeta update stack shipped for Compaq machines was then reversed. Its XP driver is only a transport for a
private MSR mailbox. Five selectors represent normal CMS, recovery CMS, OEM configuration, boot code, and the flash
write-cycle table. A download is a synchronous, potentially nonvolatile CMS operation; there is no volatile loader,
stage/commit split, recovery selector, or next-boot operation in the Windows side.

A deliberately read-only probe of the unmodified vendor driver returned:

```text
normal CMS       0 bytes
recovery CMS     0 bytes
OEM table     2048 bytes, all ff through this interface
boot code    65536 bytes, all ff through this interface
write cycle    296 bytes
```

The production Sony CMS therefore exposes the protocol but refuses to upload its main resident images. The 296-byte
mailbox result later became a useful cross-check against the same structure recovered directly from flash.

SDRAM-controller aliasing was also rejected. The only valid SDRAM bank is the live bank, and applying an alias would
require a COMMIT operation capable of changing or invalidating the running memory map. It is not a safe read
primitive.

### 4. Phoenix BIOS and X-Bus analysis

The captured bank-3 image identifies Sony Corporation and PhoenixBIOS 4.0 Release 6.0.5 R0248E0. Its SHA-256 is
`c41bece0836ac298156e0a4451c681d8715af49c8ea1b2df027e83127c5078ce`.

The PCI configuration helper was found around image offset `0x6a220` (runtime `FFFE:A220`), with wrappers beginning
near `A255`. Direct and shadowed callers were checked. None accesses host bridge `00:00.0` register A1. The BIOS does
touch ALi ISA/X-Bus function `00:07.0` registers `0x77` and `0x4b`, but no bank-selection primitive was found.
Literal A1 I/O-port operations elsewhere belong to legacy PIC/keyboard code, not PCI configuration.

This negative result matters: the Sony BIOS does not provide an obvious callable bank-switch routine, but it also
does not contradict the register state left behind by CMS.

### 5. Recovering the A1 bank selector

The TM5800 BIOS guide marks host-bridge A1-A3 reserved. A later TM5700/TM5900 guide names A1 as ROMCTL, gives its
normal direct-mode value as `0x06`, and documents `0xc0` as a mode-preserving transition. The Sony's live A1 value was
four stable reads of `0x06`, making the later documentation a useful hypothesis rather than proof.

The experiment was split into progressively stronger trials:

1. A read-only calibration proved that the trial, evidence handoff, delayed disk startup, and watchdog return all
   worked without a PCI configuration-data write.
2. A guarded `0xc0` write read back as four exact `0x00` values and exposed a non-BIOS 512 KiB window.
3. Writing explicit `0x06` restored four exact `0x06` values and the complete BIOS window byte-for-byte.
4. The `0xc0 -> 0x00` capture was repeated twice; both bank-0 images were identical.
5. The observed direct-mode bank field was extended to `0x02` and `0x04` for banks 1 and 2. Each selection had to
   read back exactly before a snapshot was accepted, and every snapshot was followed by the full `0x06` restoration
   check.

For bank 0 the final dumper retained the hardware-observed `0xc0` write rather than assuming that a direct `0x00`
write was equivalent. Banks 1 and 2 used direct values `0x02` and `0x04`. The complete sequence was run twice:

```text
run 1: c0 -> 00, restore 06; 02 -> 02, restore 06; 04 -> 04, restore 06
run 2: c0 -> 00, restore 06; 02 -> 02, restore 06; 04 -> 04, restore 06
final: 06,06,06,06 and complete BIOS window exact
```

The result report records `flash_commands=0`, `rom_window_writes=0`, `all_repeats_equal=1`, `final_safe=1`, and
`confirmed=1`.

### 6. Two-pass flash capture

Each lower bank is exactly 524,288 bytes. The two reads of each bank have the same SHA-256:

| Bank | Selector behavior | SHA-256 |
|---:|---|---|
| 0 | write `0xc0`, read `0x00` | `e4c31dba69a994446e15495e503b8632f9101c77fa0d4fd23aed2adb317db74a` |
| 1 | write/read `0x02` | `a1e1dffe3c63f2a83584c9def1a2b246e98e419540378de2007724844135b276` |
| 2 | write/read `0x04` | `d5ec9268677132dc677f9fa77d9123adb0becb6b2bb5d150e2278b3acbfb239d` |

Concatenating one verified copy of banks 0, 1, and 2 produces 1,572,864 bytes with SHA-256
`33b292994434b9b091e60af653a19723bb40b5fa4fcb2fc888c33163577eebb3`.

The raw dump report is `results/vaio-cms-software-20261213/transmeta-romctl-dump-20261213.txt`, SHA-256
`aa11c45f35da25954d44ccf902036c66e2e122e260839b6bc0d60f7690cbd6af`.

### 7. Reconstructing the Sony images

`dross/vaio/cms_flash_inspect.py` validates bank sizes and repeat hashes, reconstructs the split recovery image,
decompresses each envelope, parses both OEM records, and finds embedded DSA parameters.

The normal CMS starts at logical flash offset `0xc0000`. It has a 112-byte header followed by gzip data:

```text
container bytes  460773 (0x707e5)
container SHA-256 fdc5fb2b1a8dc5de42c85b85b09df8b59558b883e40fb87e1a758ed4ebac489e
load base        0x8e000
payload bytes    1165345
payload SHA-256  411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f
version string   20020207 23:55 official release 4.3.0#7
```

The recovery header starts at `0x10000`, but its logical container is split around the boot/OEM area. Its first
`0x60000` bytes come from flash `0x10000..0x70000`; the remaining `0x107e5` bytes come from
`0x80000..0x907e5`. After this reconstruction, the recovery container and payload are byte-for-byte identical to the
normal CMS, including both SHA-256 values above.

The boot envelope begins at `0x7916c`, is 11,344 bytes, loads at `0x46000`, and expands to 29,472 bytes. The payload
SHA-256 is `b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d`.

The two 2,048-byte OEM records at `0x7be00` and `0x7e200` are identical:

```text
SHA-256                 fe2910f1812b3f980d3f25826e9d15cf4262ddc630e6b38d8c73f15130c8c695
configuration version   12
OEM name                 Transmeta
upgrade OEM ID 0         0x00020485
upgrade OEM ID 1         0x00000000
compatibility version    0x0000000b
upgrade policy           0x00000000
```

Sony's CMS code reads the policy dword at OEM offset `0x438` and masks its low two bits. The period policy mapping
classifies value zero as the secure/default update policy. A later TM5700/TM5900 guide names bit 2 as the option
that exposes processor GPIO through virtual ROMCTL bit 5. Sony's entire policy dword is zero, so that later virtual
GPIO route is not configured here. Because the document is for a later Crusoe generation, this is a safe exclusion,
not proof of the TM5800's positive unlock mechanism.

Each OEM table embeds the same 296-byte write-cycle record at offset `0x43c`. Its SHA-256 is
`a4705f7f8e0308a3868c995631475ec7eb780a155f8c83f2780a968976082584`, exactly matching the earlier mailbox capture.
That independent match supports both the flash layout and the updater-region interpretation.

The 32-entry initialization-cycle table at OEM offset `0x220` has eight populated records. All have action value
`0x01`, meaning initialization only; none has the documented `0x02` before-upgrade or `0x04` after-upgrade action.
The records write `0xdd` to I/O ports `0x80` and `0x90`, then repeat ALi device 7 function 0 writes of `0x06` to
PCI register `0x47` and `0x01` to register `0x7f`. Register `0x47` is the ALi BIOS chip-select control register. The
exact `0x06` value does not set its flash-read/write bit, so these records are initialization, not Sony's flash
unlock.

The write-cycle header is `0x00501461` with bitmap `0x000007ff`. Its encoded shape is one reset record, six erase
records, four program records, and one poll descriptor. The command bytes reproduce the Fujitsu/AMD x8 sequence:
reset `f0`; sector erase `aa 55 80 aa 55 30`; byte program `aa 55 a0` followed by the dynamic address/data record;
then DQ7/DQ5 polling. The flash command algorithm is therefore no longer an unknown.

### 8. Recovering the updater signature verifier

Two authentic public Transmeta capsules were used as known-good specimens:

| Capsule | Version | Capsule SHA-256 |
|---|---|---|
| Compaq SP23689 / F1980 | `4.4.0#3` | `f2644890db044c7517ebecf7ab788c181218c793e4fafcf06856b1553be0d23e` |
| Compaq SP24459 / F1995 | `62.0.1-4.4.0#1` | `f646909fcb9554c3b07af1cca02c20dbf0832b6cdae8be5f41d3d32129d44883` |

Both payloads contain the same valid DSA-1024 public key. The same key is present in the Sony CMS payload, with
fingerprint `ed576333d96c48673846084d2ebaf205867494631ebe57c562cfe8db05e0ab25`.

Clean-room native disassembly identified the Sony update parser around native address `0xac860`, its SHA-1 call near
`0xab010`, and the DSA verification call at `0xab368` into `0xae840`. The SHA-1 initializer, finalizer, and compressor
are at `0xae690`, `0xae700`, and `0xae420` respectively.

The exact verifier reproduced by `dross/vaio/cru_inspect.py` is:

1. Authenticate capsule bytes `[8, file_length - 40)`. This includes the first 20-byte trailer component and excludes
   the final two 20-byte DSA components.
2. Reverse the bytes inside each 32-bit input word, then apply standard SHA-1. This models the native code's
   little-endian word loads feeding its numeric SHA-1 compressor.
3. Interpret the five SHA-1 words as low bignum limbs first.
4. Interpret trailer component 1 as DSA `r` and component 2 as DSA `s`, with each integer stored little-endian.
5. Verify against the embedded public key. Trailer component 0 is opaque signed material, not a separately supplied
   digest.

This interpretation independently verifies both public capsules. Their native-equivalent SHA-1 values are:

```text
SP23689  7d0dbb4f9c84b75a67aadfe896465ec61613891a
SP24459  65b733b22fd1f5640547d82c9d0b07e6fde5dd40
```

The parser receives a flag whose low bit controls whether DSA verification is required. The caller mapping is now
complete. The five mailbox selectors use state structures at `0x1bc924` through `0x1bc964` in 16-byte steps for
normal CMS, recovery CMS, OEM configuration, boot code, and the write-cycle table. Normal/recovery reach the parser
at `0xad830` with the flag set. In selector 2's paired validation, boot code reaches `0xada30` with the flag set and
OEM configuration reaches `0xadaa0` with the flag clear. The sole unsigned parser path is therefore the OEM table,
not normal CMS, recovery CMS, or a general capsule bypass.

The Sony normal and recovery resident containers have neither the signed marker nor the 60-byte signature trailer,
yet the machine boots them. DSA is therefore an admission rule for signed field-update capsules, not a universal
boot-time signature over the resident CMS. This does not rule out other layout or integrity checks during boot.

### 9. Static write-path trace and rollback plan

The native update route wraps programming with helpers at `0xaa6f8` and `0xaa790`. The OEM dword at `+0x424` is a
bitmask, not a literal native-register selector. Sony's two OEM copies contain `0x00000206`, with bits 1, 2, and 9
set. The clear helper explicitly tests mask `0x04`; when enabled, it reads native location `0x47c`, clears bit
`0x4000`, and writes the value back. The set helper uses the same OEM field and native location, setting `0x4000`.

The primary flash transaction calls the set helper before the programming operation and the clear helper after it.
An error-cleanup path also calls the clear helper. Two other routines, at `0xb37b0` and `0xb4558`, explicitly test
the same OEM mask `0x04` before accessing `0x47c`; they force `0x8000` high and `0x4000` low. The public CMS 4.4
payload independently contains the same structure at shifted native addresses (`0xaabe0`, `0xaac70`, `0xb3fa0`,
and `0xb4d28`). This confirms that Sony's bit 2 enables the native `0x47c` path; it does not disable it.

The call ordering strongly identifies `0x47c` bit `0x4000` as the temporary-unprotect assertion, with clearing it as
the fail-safe state. The period public documents do not name native location `0x47c`, however, and it has not been
observed live. The connection from this native bit to processor output G2 therefore remains a high-confidence
inference rather than a measured fact. The live protection result below makes that native route unnecessary for the
initial normal-CMS write, because the two target protection groups are already unprotected.

The later virtual-ROMCTL GPIO alternative is also unavailable under Sony's OEM policy: its documented enable bit,
`upgrade_options` bit 2, is clear. A write to A1 bit 5 would therefore be an unsupported live experiment, not an
evidence-based unlock probe, and is excluded from the current plan.

The TM5800 board guide says temporary sector unprotection raises the parallel flash RESET# pin to roughly 12 V under
control of processor output G2/SB_GPIO_B, which x86 cannot directly drive. The recovered code supplies the likely
processor-side assertion and deassertion sequence, but it executes inside native CMS code. This remains useful if a
future image needs a protected group; it is no longer a first-write blocker for this machine.

The read-only `protect-status` trial measured the Fujitsu protection state twice across banks 0 through 2. Its exact
report is retained as `protection-trial-20261214/transmeta-flash-protection-20261214.txt`, SHA-256
`8dc4fa5afded7bee09951f0e7d64dc2d5fa1fe71e7f8775da68feca2124e2b3a`. Each of the six observations identified
manufacturer `0x04`, device `0xad`, and each of protection groups 0 through 5 returned status `0x00`. Normal CMS
occupies groups 3 and 4, so both target groups are unprotected.

The probe exposed only the fixed `aa 55 90` autoselect sequence and `f0` array reset. Its optimized machine code was
audited before deployment and contained no `80`, `30`, `a0`, or `10` erase/program command path. The live run issued
24 command writes, all autoselect or reset; it issued zero erase and zero program commands. After every selected-bank
transaction it compared the full 512 KiB window byte-for-byte, explicitly restored A1 to `0x06`, required four exact
readbacks, and compared the full Phoenix BIOS window. Both runs, all array restores, all A1 restores, and the final
safe-state check passed. The trial was never confirmed, and the chipset watchdog returned to the prior resident Dross
image after preserving the report on disk.

`dross/vaio/cms_flash_plan.py` is a fail-closed offline planner for the first modified image. It:

1. requires the exact six two-pass lower-bank captures, the exact Phoenix BIOS hash, and the exact live protection
   report above;
2. revalidates normal/recovery equality, both OEM copies, policy, write recipe, and the erased tail of the normal slot;
3. accepts a candidate only with the stock load, entry, compatibility fields, and decompressed payload size;
4. constructs the proposed 2 MiB image in memory and permits differences only in sectors `0x0c` through `0x13`, the
   `0xc0000..0x140000` normal-CMS slot;
5. requires the recovery prefix and continuation, boot code, both OEM tables, BIOS, and every byte outside that slot
   to remain exact; and
6. records the measured unprotected status of normal groups 3 and 4; and
7. emits per-sector before/after hashes and an explicit `hardware_write_authorized: false` result.

Running it against the retained evidence with the unmodified normal image reports no changed sectors, every
protected range exact, and zero hardware writes. A live writer has deliberately not been implemented.

The first deterministic candidate is made by `dross/vaio/cms_make_candidate.py`. It changes only the resident
container's version field from `20020207 23:55 official release 4.3.0#7` to
`20020207 23:55 dross trial 4.3.0#7`; the compressed payload remains byte-for-byte stock. The candidate is 460,773
bytes with SHA-256 `f1af4663df84cb1a746b6d7df0946dddad3c6571e79a59d726e05632eb2c7d8d`. There are 24 changed bytes, all in
the 112-byte header and all in flash sector `0x0c`.

`dross/vaio/transmeta-flash-preflight.conf` packages that candidate read-only for a live, write-disabled preflight.
Before its fixed autoselect/reset probe, it requires the exact candidate size, hash, header, and version; exact BIOS
hash; two exact reads of each bank; stock normal and recovery hashes and equality; erased normal-slot tail; exactly
24 banner-only changes; and a computed changed-sector mask containing only sector `0x0c`. It reports
`writer_present=0` and `hardware_write_authorized=0`; there is no erase or program method.

The optimized i586 preflight binary was audited after the final build. Its only ROM-window stores are the fixed
Fujitsu autoselect/reset values: `aa` at `0x555`, `55` at `0x2aa`, `90` at `0x555`, and `f0` at offset zero. There is
no `80`, `30`, `a0`, or `10` erase/program store. The candidate planner still reports both remaining blockers:
normal-to-recovery boot selection has not been demonstrated on this Sony, and no live writer or post-program readback
path exists.

The live preflight was then run as unconfirmed boot-slot trial `03987fd1c16b…-34`. Its retained report is
`preflight-trial-20261214/transmeta-flash-preflight-20261214.txt`, SHA-256
`f44104fd0f51ac8cf58a52ac3ef0019cbc2314e876d75a51cf86fd913b72a55b`. Every preflight predicate passed: both
reads of banks 0 through 2 matched their retained hashes; normal and recovery reconstructed to the exact stock hash;
the candidate had exactly 24 banner-only differences; the computed sector mask was `0x00001000`, only sector
`0x0c`; all six protection groups again read unprotected; all six array restores and all 24 explicit A1/BIOS restore
checks passed; and the final A1 value was `06,06,06,06` with `final_safe=1` and `confirmed=1`. The run reports
`writer_present=0`, `hardware_write_authorized=0`, 24 autoselect/reset command writes, zero erase commands, and zero
program commands.

The trial was deliberately not confirmed. The M7101 watchdog restarted the machine, GRUB selected the preserved
previous image, and boot-update restored that image as current. Its exact boot SHA-256 remained
`aeab95a0ee0f429cc14a16bf9f6a88b531861fc55dc52e55c9315b073e935712`; the trial and rollback markers were clear
afterward. This proves the preflight and Dross boot-slot rollback path, not the processor's separate CMS recovery
selection path.

### 10. Recovery selector and first-write engine

The reset area is a set of relocated fragments, not one linear image. With those relocations corrected, the loader
chain is visible statically. Native `0x52240` copies the 32-byte footer at flash `0x7ffd0` to `0x52740`. The first
envelope load at `0x52520..0x52570` uses footer `+0x14`, value `0xfffc0000`, which identifies the normal allocation.
If that loader reports failure, `0x525b0..0x525c0` sets `r30=1` and `0x525e0..0x525f0` retries the same loader with
footer `+0x18`, value `0xfff90000`, which identifies recovery. Before CMS handoff, `0x526f0..0x52730` copies `r30`
into bit 2 of the working RAM copy of OEM `+0x438`. CMS then reflects that value into the documented CPUID recovery
bit. This establishes normal-first, recovery-second selection for an envelope-load failure. It does not yet prove
fallback after a valid CMS starts and later hangs.

A read-only live trial checked the only later-chip recovery-status MSRs that documentation suggested. On this TM5800,
both reads of `0x80868074` and both reads of `0x80868075` faulted; the documented CPUID recovery bit read zero. The
retained report is `recovery-info-trial-20261214/transmeta-recovery-info-20261214.txt`, SHA-256
`ca6fa75933a527c62dbd9236071fe7f2bcf739876fa50cb1f7f6197cc5ec99ec`. The trial issued no MSR writes, PCI writes,
flash commands, ROM-window writes, or mode-EEPROM writes. The watchdog again restored the exact stock boot image.
This rules out those Efficeon-era status MSRs as a TM5800 recovery control; it does not supply a software force-
recovery mechanism.

`dross/user/pcid/src/transmeta_flash.rs` now models the first physical transaction offline. Its public operation can
address only logical sector `0x0c` through bank 1 offset `0x40000`; recovery, boot, OEM, BIOS, and mode EEPROM ranges
are absent from its interface. Before its first command it requires:

1. the exact stock sector SHA-256 `a7a207d648747199ee19ab5af8ece88f49f37e0e2642e96ded42ec34a144286e`;
2. the exact candidate sector SHA-256 `f47e009b606251ea3a61b5f4570b0307afcdee2827bab6803252d3d1bacc1270`;
3. exactly 24 changes, all at offsets `0x3f..0x56`; and
4. a byte-for-byte match between the live selected sector and the supplied stock sector.

It implements the Fujitsu sector erase and byte-program sequences, bounded DQ7/DQ5 polling with the required DQ5
confirmation read, an `f0` reset after erase and programming, full erased-sector verification, and a full candidate
readback. Every error after the first command resets and stops. The simulator covers successful rewrite, wrong length,
policy and live-baseline rejection before any command, DQ5 and timeout on erase and program, corrupt erased state, and
corrupt final readback. This is not a live writer: there is no Dross handle, physical mapping, bank selector, or
executable entry point connected to the model.

## Reproducing the offline analysis

From the repository root, set the evidence directory to the primary checkout's retained results and run:

```sh
evidence_dir=/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213
python3 dross/vaio/cms_flash_inspect.py \
  "$evidence_dir/transmeta-flash-bank0-run1-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank1-run1-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank2-run1-20261213.bin" \
  --repeat \
  "$evidence_dir/transmeta-flash-bank0-run2-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank1-run2-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank2-run2-20261213.bin"
```

Add `--json` for offsets, lengths, versions, and all component hashes. The command is read-only.

To validate a proposed replacement without producing or writing a flash image:

```sh
evidence_dir=/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213
python3 dross/vaio/cms_flash_plan.py \
  "$evidence_dir/transmeta-flash-bank0-run1-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank1-run1-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank2-run1-20261213.bin" \
  --repeat \
  "$evidence_dir/transmeta-flash-bank0-run2-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank1-run2-20261213.bin" \
  "$evidence_dir/transmeta-flash-bank2-run2-20261213.bin" \
  --bios "$evidence_dir/transmeta-system-rom-20261213.bin" \
  --protection-report \
  "$evidence_dir/protection-trial-20261214/transmeta-flash-protection-20261214.txt" \
  --candidate /path/to/rebuilt-normal.cru --json
```

The planner has no hardware access and always withholds write authorization.

To make the exact banner-only candidate used by the preflight:

```sh
mkdir -p target/vaio-cms-preflight
python3 dross/vaio/cms_make_candidate.py \
  target/vaio-romctl-direct-dump/sony-normal.cru \
  target/vaio-cms-preflight/sony-normal-dross-banner.cru \
  --version '20020207 23:55 dross trial 4.3.0#7' --json
```

The generator refuses to replace an output, decompresses both containers, and requires an identical payload and no
change outside the version field.

For either public `.cru` specimen:

```sh
python3 dross/vaio/cru_inspect.py path/to/capsule.cru
```

A valid specimen reports `recovered CMS-parser signature: verified=true`. The inspector does not contain a private
key and cannot create a signed capsule.

The final hardware trial was built from the checked-in graph documented at the top of
`dross/vaio/transmeta-romctl-dump.conf`. Run this part from the repository's `dross/` subdirectory:

```sh
cd dross
FEATURES=filedisk/native i586/build.sh bundle transmeta-romctl-dump \
  vaio/transmeta-romctl-dump.conf atad filedisk fsd \
  pcid=transmeta-romctl service-check=initctl-fixture
```

It was deployed as an unconfirmed resident Dross trial with chipset-watchdog rollback. Re-running a hardware trial is
not required for ordinary image analysis; the retained two-pass captures are the inputs.

The write-disabled preflight is built from `dross/` with:

```sh
FEATURES=filedisk/native i586/build.sh bundle transmeta-flash-preflight \
  vaio/transmeta-flash-preflight.conf atad filedisk fsd \
  pcid=transmeta-romctl service-check=initctl-fixture \
  normal-cms=../target/vaio-cms-preflight/sony-normal-dross-banner.cru
```

## What this means for a modified CMS

The signing key is not the boot barrier it first appeared to be. The official updater accepts signed capsules under
the secure OEM policy, and creating another accepted signed capsule would require Transmeta's private key. The actual
normal and recovery images stored in flash are unsigned, however. A separately controlled flash-programming route can
therefore install a rebuilt resident image without forging the updater signature, provided all boot-time layout and
integrity requirements are honored.

The recovery copy being byte-identical to normal gives a useful rollback asset, but only if it remains untouched.
Static code now establishes normal-first, recovery-second selection when envelope loading fails. A successful forced
recovery boot, and fallback after a valid image begins executing and then fails, remain unproved. A binary backup is
not by itself a recovery mechanism.

The next safe sequence is:

1. Demonstrate a recovery boot without changing either image, or establish an independent external restoration path.
2. Keep the already-built banner-only candidate and write-disabled live preflight as the fixed first-write inputs.
3. Connect the tested transaction engine to a separately audited, fixed bank-1 mapping only after the executable can
   re-prove every preflight predicate and cannot name any sector except `0x0c`.
4. For the first explicitly authorized write, forbid the recovery image, boot code, both OEM tables, BIOS bank, and
   mode-bit EEPROM. Read back and hash the complete programmed sector before reboot.
5. Once a modified CMS runs, add a bounded export primitive for the hidden 16 MiB range. This can recover the exact
   live translator image and runtime state that ordinary x86 and IDE DMA cannot see.

No flash-write experiment should begin merely because the image format is understood. It still needs a reviewed
write path, verified recovery transition, stable external power, and explicit authorization for the nonvolatile
operation. The native `0x47c`/12 V route is a fallback for protected groups, not a requirement for normal groups 3
and 4 on the measured chip.

## Evidence and source trail

Primary retained evidence is under `results/vaio-cms-software-20261213/`:

- `transmeta-flash-bank{0,1,2}-run{1,2}-20261213.bin`: six raw lower-bank captures;
- `transmeta-romctl-dump-20261213.txt`: exact register readbacks and safety decisions;
- `transmeta-system-rom-20261213.bin`: bank-3 Sony/Phoenix BIOS;
- `transmeta-romctl-calibration-20261214.txt`: read-only evidence-path calibration;
- `transmeta-romctl-c0-capture-20261214.txt` and its two images: the intermediate bank-0 proof;
- `protection-trial-20261214/transmeta-flash-protection-20261214.txt`: repeated live Fujitsu identification,
  protection status, exact restoration, and zero erase/program proof;
- `preflight-trial-20261214/transmeta-flash-preflight-20261214.txt`: live candidate, baseline, sector-plan,
  protection, restore, and zero erase/program preflight proof, with the same directory's boot-slot rollback logs;
- `recovery-info-trial-20261214/transmeta-recovery-info-20261214.txt`: read-only TM5800 recovery indications and
  unsupported later-chip MSRs, with no writes or flash commands;
- `software-avenues.md`, `sony-recovery.md`, `upgrade-protocol.md`, and `capsule-auth.md`: contemporaneous detailed
  avenue reports. Their interim conclusions are superseded where this later recovery record says otherwise.

Relevant branch history, in experimental order:

```text
2eeb4b397  Calibrate ROMCTL evidence handoff read-only
6fded2ec3  Return ROMCTL trials through chipset watchdog
2b6a6c34b  Capture the observed TM5800 C0 window twice
7747f0aac  Dump TM5800 CMS banks through direct selectors
```

Period and hardware references:

- [Crusoe Exposed, part 3](https://www.realworldtech.com/crusoe-exposed/3/), the original IDE-DMA approach;
- [TM5800 System Design Guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_SysDesGuide_7-17-02.pdf#page=96), combined BIOS/CMS flash wiring;
- [TM5800 BIOS Programmer's Guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf), the processor's documented host bridge;
- [TM5700/TM5900 BIOS Programmer's Guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5900/tm5900_bisoguide_040123.pdf#page=39), later ROMCTL semantics used only as a hypothesis until observed on hardware;
- [Sony PCG-C1MW service manual](https://www.manualslib.com/manual/161158/Sony-Vaio-Pcg-C1mw.html?page=4), board block diagram for this generation;
- [Crusoe Exposed clean-room disassembler](https://archive.org/download/Transmeta-crusoe-exposed/CrusoeReport-Part2-Disasm.cpp), used to decode the recovered native CMS payload.
