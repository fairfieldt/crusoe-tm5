# Official Transmeta CMS upgrade protocol

Static analysis date: 2026-12-13. No code in this investigation ran on the VAIO. In particular, no CMS download/write
IOCTL was issued. The temporary package, extraction tree, and decompiler projects were kept under
`target/upgrade-protocol-agent/` and removed after this report was written.

## Result

The Compaq updater exposes a complete five-region mailbox protocol, but it does **not** expose a volatile CMS loader.
The normal-CMS download call passes an update envelope to the CMS that is already running. That CMS validates the
envelope and programs ROM synchronously; the user interface then shuts Windows down, and a separate post-reboot tool
only uploads the active CMS to compare its version.

The two download IOCTL families are not a stage/commit pair. They select the same five MSRs and execute the same
mailbox transaction. The second family sets a boolean that calls `rom_open`/`rom_close`, but those two symbols alias the
same three-byte no-op (`ret 8`) in both packaged drivers. For regions 1 through 4 the DLL tries the second family only
after CMS status 16 or 17 (ROM write/erase failure or ROM not found). Region 0 also uses it as an error fallback while
iterating multi-image candidates.

The Sony's 296-byte region 4 is now identified by the official UI as **Write Cycle**, not a generic configuration
block. Its contents are consistent with a Fujitsu/AMD parallel-flash command and polling recipe. That interpretation is
strong but remains an inference; the record field names and eight-byte header have not been recovered.

## Evidence and provenance

The public source was Internet Archive item [`compaqtc1000tabletpc`](https://archive.org/details/compaqtc1000tabletpc),
under `Compaq TC1000 Tablet PC/Transmeta Crusoe Code Morphing Software Upgrade (fixes USB dropping issues)/SP24459.exe`.
Hashes were recomputed from a fresh download.

| File | Bytes | SHA-256 | Relevant version |
|---|---:|---|---|
| `SP24459.exe` | 1,250,452 | `65f285307c9f266339dba6e86c386008548f7e7b45bde81d3a190785315704a5` | Compaq SoftPaq 24459 |
| `440USBFX.Msi` | 1,342,464 | `a16eaa3fe562d620b339d25456d7384ef0af62407282ec9816f65e2777bb4f84` | outer installer |
| `F1539_CMSDrv.sys` | 7,040 | `a27237bf8e291eb6a7b1def60564d2c428a55dfe323e351ba2b003b2bd1887f8` | 1.0.1.0, PE OS/subsystem 5.0 |
| `F1542_CMSDrv.sys` | 11,076 | `289eb0f34e324258668b3ed3f76a3c23f6646fedc0fc3734e48a7b37bbb7391a` | 1.0.1.0, PE OS/subsystem 4.0, COFF symbols retained |
| `F1949_CMSDll.dll` | 147,456 | `a94b8adaa784c95d71b1403d95e2c55b98c431c14d75ac9a1c2207dbe693babb` | 1.0.2.1 |
| `F1687_SoftPatch.exe` | 69,632 | `733d7acb72ddac1edb1fcfe578d3b63a390b74085e2fb1b158880ddcc7a78fa5` | file 1.0.3.3; UI 1.1.9 (TC1000) |
| `F1996_SoftPatchConfirm.exe` | 24,576 | `d7522fe2ca83ee110698cf971b1bc7907b48aa618c3189330b217c10e0394e3a` | 1.0.3.0 |
| `F1995_cms62.0.14.4.01.cru` | 484,644 | `f646909fcb9554c3b07af1cca02c20dbf0832b6cdae8be5f41d3d32129d44883` | `20030501 16:35 official release 62.0.1-4.4.0#1` |
| uncompressed `.cru` gzip member | 1,196,641 | `d926d128803db9a7997b72ee950da7497bbe5e77a0fb139d6ea34c988efeebcc` | CMS payload specimen |

`F1539` is the NT5/XP-targeted binary used by the earlier read-only probe. `F1542` has the same protocol and control
flow, with retained Microsoft C++ symbols; it supplies the function names below. Calling `F1542` the NT4 variant is a
reasonable packaging inference from its PE version fields, not a fact needed by the protocol analysis.

Evidence labels used below:

- **Fact**: directly present in executable code, resources, or captured bytes.
- **Inference**: a conclusion from those bytes whose original type or design documentation is unavailable.

## Kernel driver

### Entry points and useful symbols

The retained-symbol driver has image base `0x00010000`. Its useful VAs (RVA is VA minus `0x10000`) are:

| VA | Symbol |
|---:|---|
| `0x10344` | `PHDIoCreate` |
| `0x1034a` | `PHDIoClose` |
| `0x10380` | `wrmsr_i` |
| `0x10392` | `rdmsr_i` |
| `0x103aa` | `wrmsr` |
| `0x103c8` | `rdmsr` |
| `0x103de` | `rom_open` and `rom_close` (same no-op address) |
| `0x103e2` | `FindPCIDevice` (stores zero and returns true) |
| `0x10423` | `IsValidROM` |
| `0x104a2` | `CheckROMExist` |
| `0x1058c` | `IoctlCheckROM` |
| `0x1066a` | `IoctlCMSGetCMSSize` |
| `0x1077c` | `IoctlCMSWriteCMS` |
| `0x1087f` | `IoctlCMSReadCMS` |
| `0x10954` | `IoctlCMSGetCMSVersion` |
| `0x109fb` | `IoctlCMSGetRecoveryMode` |
| `0x10aba` | `IoctlCMSCrusoeExisted` |
| `0x10b9d` | `IoctlCMSGetPSNID` |
| `0x10cd2` | `IoctlAPCMSR` |
| `0x10dba` | `PHDIoDispatch` |

The stripped NT5 binary corroborates the implementation at `CheckROMExist=0x10440`, `IoctlCheckROM=0x1052a`,
`GetCMSSize=0x10608`, `WriteCMS=0x1071a`, `ReadCMS=0x1081d`, `GetCMSVersion=0x108f2`,
`GetRecoveryMode=0x10999`, `CrusoeExisted=0x10a58`, `GetPSNID=0x10b3b`, `APCMSR=0x10c70`, and
`PHDIoDispatch=0x10d58`.

The device names are `\\Device\\CMSDrv` and `\\DosDevices\\CMSDrv`; user mode opens `\\.\\CMSDrv`. All IOCTLs
use `METHOD_BUFFERED`, custom device type `0x9c40`. The driver itself contains no flash erase/program loop and does not
map a ROM window. It moves a kernel buffer address and length/selector through Transmeta MSRs and lets the running CMS
perform the operation.

### Mailbox transaction

Five selector MSRs correspond one-for-one to the five regions:

```text
selector 0 = 0x80868001
selector 1 = 0x80868002
selector 2 = 0x80868003
selector 3 = 0x80868004
selector 4 = 0x80868005
mailbox    = 0x80868000
AP control = 0x80868010
```

The exact transactions are facts:

```text
size(selector):
    RDMSR selector                -> EDX = dword count
    RDMSR 0x80868000              -> EAX = CMS status
    output = { u32 status, u32 byte_count = EDX * 4 }

upload(selector, output):
    zero output payload
    WRMSR 0x80868000,
          EAX = kernel &output[4], EDX = selector
    RDMSR 0x80868000              -> EAX = CMS status
    output = { u32 status, payload... }

download(selector, input):
    WRMSR selector,
          EAX = kernel input pointer, EDX = ceil(input_bytes / 4)
    RDMSR 0x80868000              -> EAX = CMS status
    overwrite SystemBuffer[0..3] with status for user mode
```

Because these are buffered IOCTLs, the download input and output share one kernel `SystemBuffer`. The running CMS must
consume the input synchronously before the driver overwrites its first dword with status. The DLL supplies an eight-byte
output buffer for downloads. For upload it asks for `payload_size + 8`, reads status at offset 0, and copies payload from
offset 4; the final four bytes are unused padding. On upload failure, the driver reports only the four-byte status.

### Complete IOCTL map

`R`, `W`, and `RW` in the access column are the Windows handle access bits encoded in the IOCTL. They do not by
themselves describe persistence. Safety is classified from the implementation.

| IOCTL | Function | Access | Operation / selector | Intended buffer | Safety |
|---:|---:|:---:|---|---|---|
| `0x9c406400` | `0x900` | R | identify Crusoe | out `[u32 0, u8 genuine_transmeta, 3 pad]` | read-only hardware; sets one driver-extension capability byte |
| `0x9c406404` | `0x901` | R | check selector 2 OEM ROM | out `[u32 status, u16 pci_id=0, 2 pad]` | read-only mailbox |
| `0x9c40a408` | `0x902` | W | set AP/LongRun bounds | in `[s32 low_percent, s32 high_percent]` | **transient mutation** of MSR `0x80868010` |
| `0x9c40640c` | `0x903` | R | get AP/LongRun bounds | out `[u32 EAX, u32 EDX]` from MSR `0x80868010` | read-only |
| `0x9c406410` | `0x904` | R | active CMS version | out `[u32 0, u32 CPUID.80860002.EBX, u32 CPUID.80860002.EDX]` | read-only |
| `0x9c406414` | `0x905` | R | recovery mode | out `[u32 0, u8 CPUID.80860001.EDX.bit0, 3 pad]` | read-only |
| `0x9c40e418` | `0x906` | RW | download normal CMS / `0x80868001` | raw update bytes in; status dword out | **nonvolatile/dangerous** |
| `0x9c40e41c` | `0x907` | RW | download recovery CMS / `0x80868002` | same | **nonvolatile/dangerous** |
| `0x9c40e420` | `0x908` | RW | download OEM config / `0x80868003` | same | **nonvolatile/dangerous** |
| `0x9c40e424` | `0x909` | RW | download boot code / `0x80868004` | same | **nonvolatile/dangerous** |
| `0x9c40e428` | `0x90a` | RW | download write cycle / `0x80868005` | same | **nonvolatile/dangerous** |
| `0x9c40e42c` | `0x90b` | RW | fallback normal CMS / `0x80868001` | same; calls no-op ROM hook | **nonvolatile/dangerous** |
| `0x9c40e430` | `0x90c` | RW | fallback recovery CMS / `0x80868002` | same; calls no-op ROM hook | **nonvolatile/dangerous** |
| `0x9c40e434` | `0x90d` | RW | fallback OEM config / `0x80868003` | same; calls no-op ROM hook | **nonvolatile/dangerous** |
| `0x9c40e438` | `0x90e` | RW | fallback boot code / `0x80868004` | same; calls no-op ROM hook | **nonvolatile/dangerous** |
| `0x9c40e43c` | `0x90f` | RW | fallback write cycle / `0x80868005` | same; calls no-op ROM hook | **nonvolatile/dangerous** |
| `0x9c406440` | `0x910` | R | upload normal CMS / `0x80868001` | out `[u32 status, bytes...]` | read-only mailbox |
| `0x9c406444` | `0x911` | R | upload recovery CMS / `0x80868002` | same | read-only mailbox |
| `0x9c406448` | `0x912` | R | upload OEM config / `0x80868003` | same | read-only mailbox |
| `0x9c40644c` | `0x913` | R | upload boot code / `0x80868004` | same | read-only mailbox |
| `0x9c406450` | `0x914` | R | upload write cycle / `0x80868005` | same | read-only mailbox |
| `0x9c406454` | `0x915` | R | size normal CMS / `0x80868001` | out `[u32 status, u32 bytes]` | read-only mailbox |
| `0x9c406458` | `0x916` | R | size OEM config / `0x80868003` | same | read-only mailbox |
| `0x9c40645c` | `0x917` | R | size recovery CMS / `0x80868002` | same | read-only mailbox |
| `0x9c406460` | `0x918` | R | size boot code / `0x80868004` | same | read-only mailbox |
| `0x9c406464` | `0x919` | R | size write cycle / `0x80868005` | same | read-only mailbox |
| `0x9c406468` | `0x91a` | R | processor serial number | out `[u32 0, u32 EBX, u32 EDX, u32 ECX]` from CPUID leaf 3 | read-only |

The AP setter clamps each signed input to 0..100, sorts the pair to low <= high, then writes the MSR. `CMSDll` saves
the old pair, writes `(0, 0)` around upload/download, and restores it. Direct callers do not get that automatic restore.

`IoctlCheckROM` obtains selector 2's size, uploads it, then requires `"OEM Conf Header"` at payload offset 0 and
`"Transmeta(tm) Crusoe(tm) Processor"` at payload offset `0x1be`. `FindPCIDevice` and the ROM hooks are stubs, so the
returned PCI ID is zero. This check is another mailbox upload, not an independent flash read.

## Region meanings

The region names are facts from SoftPatch's Advanced UI and its per-region confirmation text.

| DLL index | Selector MSR | Official name | Sony read-only result |
|---:|---:|---|---|
| 0 | `0x80868001` | normal CMS | size 0 |
| 1 | `0x80868002` | recovery CMS | size 0 |
| 2 | `0x80868003` | OEM Config Table | 2,048 bytes, all `ff` |
| 3 | `0x80868004` | Boot Code | 65,536 bytes, all `ff` |
| 4 | `0x80868005` | Write Cycle | 296-byte structured value |

The size/upload values come from the previously captured read-only probe in
`results/vaio-cms-dump-20261213/`. Zero normal/recovery upload sizes mean this production Sony CMS does not expose its
resident translator through this protocol. They do not mean the flash lacks those regions.

## User-mode DLL

### Exports

The relevant `CMSDll.dll` exports and RVAs are:

| Ordinal | RVA | Export |
|---:|---:|---|
| 3 | `0x22f0` | `CMSCrusoeExisted(void *device, char *version, unsigned length)` |
| 4 | `0x1bc0` | `CMSDownload(void *device, char *work, void *original_hglobal, unsigned bytes, int region, unsigned char *started)` |
| 5 | `0x12e0` | `CMSGetInformation(void *device, CMS_INFORMATION_STRUCT *info)` |
| 6 | `0x20f0` | `CMSGetOemID0(void *device, unsigned long *id)` |
| 7 | `0x19c0` | `CMSGetRecoveryMode(void *device, unsigned char *active)` |
| 8 | `0x1160` | `CMSGetSignedFileCMSVersion(...)` |
| 9 | `0x2040` | `CMSGetUploadSize(void *device, unsigned long *bytes, int region)` |
| 10 | `0x2510` | `CMSOutputInformToFile(...)` |
| 11 | `0x3540` | `CMSOutputStatusToFile(...)` |
| 12 | `0x1f00` | `CMSUpload(void *device, char *out, unsigned bytes, int region)` |

Ordinal 1 is the class constructor at RVA `0x3740`, ordinal 2 its assignment operator at `0x1000`, and ordinal 13 is
the exported `nCMSDll` data symbol.

### Download behavior

The facts relevant to a future modified image are:

1. For normal and recovery CMS inputs longer than nine bytes, helper RVA `0x1ba0` writes a converted local-time value
   to input offset `+4` immediately before submission. The public `.cru` has zero there on disk. Whether this field is
   excluded from the authenticated range or canonicalized by CMS is not yet proved.
2. The DLL saves AP control, sets `(0,0)`, calls the download IOCTL, and restores AP control. The `started` output byte
   is set before each call.
3. For regions 1..4, status other than 16/17 returns immediately. Status 16/17 invokes the corresponding fallback
   family. For region 0, failures are accumulated while the DLL tries the fallback and, for a multi-image envelope,
   later candidates. Status 11 receives special preference in its final error selection.
4. The output's first dword is the running CMS's status. A successful call is already the programming operation; there
   is no later commit IOCTL.
5. Recovery mode is only queried through CPUID. Neither the DLL nor driver has an operation to enter it or choose a
   recovery image for the next boot.

The normal Compaq `.cru` begins with dword `0x795b6151`. The DLL also recognizes a second container magic,
`0x97b51615`, at input offset 0. That format contains multiple processor-specific variants: it requests the CPUID PSN
through IOCTL `0x9c406468`, chooses a record whose three PSN dwords match, and reconstructs a sparse image into the
work buffer before download. Selecting by explicit candidate index is also supported for the region-0 retry loop. A
missing matching record becomes DLL status `0x19` (“No matching PSN found”). The exact producer-side format names are
unknown, but the parser establishes a 16-byte outer header, 20-byte variant descriptors, and variable sparse-copy
records.

### Signed-image and information parsing

For `CMSGetSignedFileCMSVersion`, dword `0x1f3d5b7a` or `0x1f3d5b7b` at update offset `0x30` marks the input signed.
Its version string then starts at `0x80`; otherwise the DLL treats a string at `0x30` as the version. The Compaq sample
has `0x1f3d5b7b` and the version at `0x80`. It consists of a 192-byte header, a gzip stream at `0xc0`, and a 60-byte
trailer. This identifies container structure, not the exact signed ranges or key policy.

`CMS_INFORMATION_STRUCT` is a packed 1,103-byte structure:

| Offset | Size | Meaning |
|---:|---:|---|
| `0x000` | 100 | normal CMS version string |
| `0x064` | 1 | normal CMS signed flag |
| `0x065` | 100 | recovery CMS version string |
| `0x0c9` | 1 | recovery CMS signed flag |
| `0x0ca` | 100 | OEM config version string |
| `0x12e` | 100 | boot-code version string |
| `0x192` | 100 | OEM config name/ID string |
| `0x1f6` | 100 | upgrade OEM ID 0, formatted `%08lx` |
| `0x25a` | 100 | upgrade OEM ID 1, formatted `%08lx` |
| `0x2be` | 100 | active CPUID CMS version string |
| `0x322` | 1 | recovery-mode flag |
| `0x323` | 100 | upgrade compatibility version, formatted `%08lx` |
| `0x387` | 100 | processor revision string |
| `0x3eb` | 100 | processor serial number string |

From an OEM-config payload (status dword already removed), the DLL reads:

- signed byte `+0x12` as the decimal OEM config version;
- the NUL-terminated string at `+0x1ee` as the OEM config name;
- dwords `+0x428` and `+0x42c` as upgrade OEM IDs 0 and 1; and
- dword `+0x614` as the compatibility version.

`CMSGetOemID0` independently returns payload dword `+0x428`. The boot-code “version” is not a field: it is calculated as
the signed-byte sum of the boot-code payload minus twice the signed-byte sum of the OEM-config payload, masked to 16
bits. The processor revision is formatted from the four bytes of CPUID `0x80860001.EBX` plus EDX. These are parsing
facts; the semantic names of undocumented OEM bytes remain those implied by the UI.

## SoftPatch and reboot semantics

SoftPatch's observed sequence is:

1. install/start `CMSDrv`, open `\\.\\CMSDrv` for read/write;
2. call `CMSCrusoeExisted`, `CMSGetOemID0`, `CMSGetRecoveryMode`, and `CMSGetInformation`;
3. load a `.cru` into movable global memory;
4. write `softpatch.ini` section `SoftPatch`, keys `CONFIRMIT` and `CMS VERSION`;
5. call `CMSDownload` once for the selected UI region; and
6. on success, tell the user a restart is required and call `ExitWindowsEx(..., shutdown)`.

The Advanced UI exposes all five names in the region table. Its warnings say the machine may freeze for seconds or
minutes depending on ROM type and that interruption can require replacement. Error text names ROM erase, program,
verification, layout, and polling failures. These independent strings corroborate that download is a flash operation.

`SoftPatchConfirm.exe` runs after reboot only when `CONFIRMIT` requests it. It opens the same driver, gets normal-CMS
size (region 0), uploads the active normal CMS, parses its version, and compares it with `CMS VERSION`. If they differ,
it says the user failed to restart and offers to check again next boot. It does not commit an image, change a boot
selector, set recovery mode, or issue any download IOCTL.

The updater's CMS status strings are useful protocol evidence:

| Status | Shipped meaning |
|---:|---|
| 1 | internal inconsistency |
| 2 | bad upgrade arguments |
| 3 | bad upgrade envelope |
| 4 | vendor ID or OEM-config incompatibility |
| 5 | signature verification failure |
| 6 | ROM write verification failure |
| 7 | recovery CMS is corrupted |
| 8 | did not boot from serial ROM |
| 9 | unexpected ROM layout |
| 10 | bad upgrade CMS image |
| 11 | image is not signed for this processor |
| 12 | image buffer is not normal linear memory |
| 13 | no information to program parallel ROM |
| 14 | image is not aligned to quantum |
| 15 | write-cycle poll algorithm unavailable |
| 16 | ROM write/erase failure |
| 17 | cannot find ROM to upgrade |
| 18 | upgrade during power-management snoop |
| 20 | upgrade compatibility-version check failed |

DLL-only status `0x15` is a Win32/`DeviceIoControl` failure, `0x16` means no Transmeta CPU, `0x17` allocation/lock
failure, and `0x19` no matching PSN variant. `CheckROMExist` also uses decimal 19 when the uploaded OEM header fails its
two string checks; the UI's general “Cannot find CMS” text is consistent with that use. No distinct CMS status-19
description was present in the numbered resource block.

## Sony 296-byte Write Cycle region

Capture: `results/vaio-cms-dump-20261213/cms-msr-4.bin`, 296 bytes, SHA-256
`a4705f7f8e0308a3868c995631475ec7eb780a155f8c83f2780a968976082584`.

**Facts:** it is exactly an eight-byte header followed by room for 24 twelve-byte records. The header dwords are
`0x00501461` and `0x000007ff`. The first 12 records are populated and the remaining 12 are all zero:

| Offset | Word 0 | Word 1 | Word 2 |
|---:|---:|---:|---:|
| `0x08` | `fffff000` | `00000aaa` | `00f00000` |
| `0x14` | `fffff000` | `00000aaa` | `00aa0000` |
| `0x20` | `fffff000` | `00000555` | `00550000` |
| `0x2c` | `fffff000` | `00000aaa` | `00800000` |
| `0x38` | `fffff000` | `00000aaa` | `00aa0000` |
| `0x44` | `fffff000` | `00000555` | `00550000` |
| `0x50` | `fffff000` | `00000000` | `00300000` |
| `0x5c` | `fffff000` | `00000aaa` | `00aa0000` |
| `0x68` | `fffff000` | `00000555` | `00550000` |
| `0x74` | `fffff000` | `00000aaa` | `00a00000` |
| `0x80` | `ffffffff` | `00000000` | `000000ff` |
| `0x8c` | `ffffffff` | `00000000` | `00200080` |

**Inference:** the `AAA/555` address sequence and `F0`, `AA`, `55`, `80`, `30`, and `A0` command bytes are the standard
shape of an AMD/Fujitsu byte-wide parallel-flash reset, unlock, sector-erase, and byte-program algorithm. The command
byte occupies bits 23:16 of word 2. The final two records appear to describe status polling/masks. Word 0 appears to
constrain or mask command addresses. The precise header, record types, and poll encoding are not proved and should not
be synthesized for a write until code that consumes this structure is found.

This structure also explains shipped status 15, “The write cycles' poll algorithm not yet available.” The earlier
description of region 4 as a small control/configuration block should therefore be corrected to “Write Cycle recipe.”

## Implications for a modified CMS

### Established facts

- The official stack is useful for understanding update envelopes, compatibility fields, and flash algorithms.
- Its only operation accepting CMS bytes is a nonvolatile download handled synchronously by the currently running CMS.
- There is no exposed stage-only call, commit call, next-boot selector, recovery-mode setter, or RAM execution trigger.
- The second download family is not a hidden commit path in these binaries.
- The Sony refuses normal and recovery uploads by returning size zero, so this stack cannot extract the resident CMS.
- The running CMS enforces at least envelope, OEM/vendor, processor, signature, layout, alignment, recovery-integrity,
  and compatibility checks, as evidenced by its returned status vocabulary.

### Best software-only avenues after this track

1. Finish the `.cru` authentication map off-machine: trace the header and three 20-byte trailer values into the
   payload's `dsa_verify` call sites and determine exactly which bytes include the DLL-written timestamp.
2. Find a Sony C1-series CMS updater or factory recovery package. A Sony-signed envelope would reveal the correct OEM
   IDs, compatibility version, flash offsets, and possibly a recoverable CMS body without risking this machine.
3. Search CMS binaries and period SDK material for mailbox selectors beyond `0x80868001..05` or a development/debug
   loader. The official Windows stack contains no such command, so this should stay static/emulated until identified.
4. Treat bypassing the running CMS validator—by a parser flaw, unsigned development mode, or debug state—as a separate
   research hypothesis, not as an available feature. Do not fuzz download envelopes on the Sony.

Even if a valid modified envelope can be produced, the official path remains an in-place flash update. It should not
be attempted until the entire 2 MiB flash and the separate mode EEPROM have verified external backups and there is a
tested recovery mechanism. A genuinely volatile first boot still requires a different primitive: a documented debug
mailbox, TDM/serial-flash override, or another way to redirect CMS boot before altering the Sony flash.

