# VAIO CMS software avenues

Date: 2026-12-13

Machine: Sony VAIO PCG-C1MSX, Transmeta TM5800, CMS 4.3.0-9-197.

Goal: recover the Sony CMS and establish a reversible route to booting a modified image. This investigation did not
issue a CMS download, flash command, memory-controller write, ROM-bank-select write, or other nonvolatile write.

## Outcome

| Avenue | Result | Boundary |
|---|---|---|
| Sony recovery media | Closed for the complete C1MSX/C1MZX sets examined | No CMS image, capsule, updater, key or update log in ten verified discs and their extractable payloads |
| Official updater | Useful protocol specimen, not a volatile loader | CMS downloads synchronously validate and program flash; no stage/commit, recovery setter or next-boot operation |
| Capsule authentication | Format substantially mapped; authorization unresolved | Two capsules share valid DSA-1024 parameters, but no tested trailer/range interpretation verifies and no bypass was found |
| Recovery mode | Query only | The Sony reports recovery inactive; the official stack has no supported transition into recovery |
| Virtual ROM banks | Promising register clue, unsafe on this revision | A1 reads `0x06`, but TM5800 documents A1-A3 as reserved and the later-chip mode semantics did not produce restoration proof |
| SDRAM aliasing | Rejected as a dump primitive | Bank 1 is the live valid bank; applying an alias requires COMMIT and can invalidate or reconfigure live SDRAM |

The best remaining software work is offline: inspect the captured Sony/Phoenix BIOS for its flash and bank-control
implementation, search for Sony/Transmeta development material or an undocumented debug mailbox, and continue
mapping capsule authentication. A write experiment still requires a complete verified flash backup and rollback.

## Avenues 1-3

`sony-recovery.md`, `upgrade-protocol.md` and `capsule-auth.md` are the detailed reports.

The recovery-media scan covered all ten C1MSX/C1MZX images, 16,160 CRC-verified PAC files, first- and second-level
InstallShield sets, conventional archives and expanded factory streams. It found Microsoft's stock `crusoe.sys`, but
no Sony or Transmeta CMS update material.

The official Compaq stack maps five selectors to normal CMS, recovery CMS, OEM configuration, boot code and the write
cycle table. The driver is a buffer/MSR transport. The DLL's two download families execute the same synchronous CMS
transaction; the second is an error fallback after ROM failures. The Windows components do not authenticate `.cru`
files and contain no volatile execution primitive.

Two public `.cru` capsules parse as a 0xc0-byte header, one valid gzip member, alignment padding and a 60-byte tail.
Both decompressed payloads contain the same mathematically valid DSA-1024 parameters. Exhaustive component-role tests,
common byte/word orders, common SHA-1 ranges and repeated-component checks found no verification hit or nonce reuse.
The running or recovery CMS therefore remains the authorization boundary.

## Read-only TM5800 observation

The Dross observer performed no PCI configuration-data writes. It wrote only the mechanism-1 address selector at
0xcf8, mapped both ROM windows read-only and saved through the normal PIO disk path.

Key values:

```text
recovery_active=0
host_tom=0x0700
host_smram=0x0a
host_extended_smram=0x3f
host_lock=0x00
host_a1=0x06
host_oemopt=0x00000000
memory_control=0x00000100
bank0_geometry1=0x00000000
bank0_geometry2=0x00000000
bank0_error=0x00000000
bank1_geometry1=0x00040000
bank1_geometry2=0x00400000
bank1_error=0x00000000
```

The top 512 KiB window is nontrivial and identifies Sony Corporation and PhoenixBIOS 4.0 Release 6.0.5. Its first
64 KiB is all `ff`. The legacy 64 KiB window differs from the corresponding system-ROM bytes in 42,274 positions,
consistent with BIOS shadowing/decompression rather than another direct flash bank. This is the x86 BIOS view, not a
CMS dump.

The TM5800 BIOS guide says SD_CTRL bit 8 makes bank 1 valid; bank 0 is invalid here. VERIFY only potentially changes
the bank's error register. COMMIT applies the configuration, failed commits can clear VALID, and error 5 means the bank
is under CMS control. With zero bank-0 geometry, a VERIFY result would not reveal CMS bytes; a COMMIT would risk the
live address map. No SDRAM-controller write was made.

## Guarded A1 boundary

The later TM5900 guide defines host-bridge A1 as ROMCTL, with default `0x06`: parallel ROM, bank 3, direct view. It
documents literal `0xc0` and `0x40` writes as mode changes that preserve bits 0:5. The TM5800 guide for this processor,
however, marks A1-A3 reserved.

The hardware probe therefore had strict guards: require the exact TM5800 device ID and initial A1 value, make only the
two successor-documented mode writes, never select another bank, map the ROM read-only, and keep the disk stopped until
A1 read back exactly `0x06`. A six-minute chipset watchdog bounded the run.

The first run had an init-channel naming error. The corrected run also returned through the watchdog/reboot path but
created no report. The producer intentionally withholds the disk-safe signal if A1 does not read back as exactly
`0x06`; failure before the handoff is another possible explanation. A 112 MiB QEMU reproduction proved that the 2 MiB
handoff allocation itself succeeds and preserved the expected refusal behavior for a non-Transmeta host, but cannot
identify the hardware's final volatile A1 value.

This is not sufficient proof that successor ROMCTL semantics exist on TM5800. No `0x80`, `0x82`, `0x84` or `0x86`
virtual bank-select value was written, and the experimental writer was removed from the branch. Reboot reinitialized
the machine and resident Dross is running normally.

## Boot-path correction

The repository documents XP as the harness for one-off kernel-plus-bundle kits, while resident Dross's boot-slot tool
accepts full `boot.bin` trials over SSH and automatically rolls an unconfirmed trial back. That choice caused the
inventory run and guarded mode attempts to make repeated Dross-XP-kit-XP-Dross trips.

Further hardware probes should be packaged as resident `boot.bin` trials or run as a capability-scoped resident native
service. They should not use XP merely to stage a kit.

## Evidence

| File | Bytes | SHA-256 |
|---|---:|---|
| `sony-recovery.md` | 9,819 | `8f2e10f28abd0c2fac25064c3784c758bc52abf2805f8951381c6434ff05e372` |
| `upgrade-protocol.md` | 22,975 | `76ae7483e834ef869e884eaf504c1eb75bf97a7dd2172eb005115cc9f0df536d` |
| `capsule-auth.md` | 13,283 | `9a75cb05c0b7adb8e03a1cf1a80ea8739e9b50f603cd1467a00aadceb2c8f19a` |
| `transmeta-observe-20261213.txt` | 3,792 | `bff901b50396b105cfb879fca08ec017f95a477917741b438b53837281437927` |
| `transmeta-system-rom-20261213.bin` | 524,288 | `c41bece0836ac298156e0a4451c681d8715af49c8ea1b2df027e83127c5078ce` |
| `transmeta-legacy-rom-20261213.bin` | 65,536 | `9926ed4c227fafbd72aab1dd19711579882cf7081ca7394a013da81336de88fc` |
| `transmeta-romctl-mode-qemu.log` | 3,940 | `ad1bba83eab76e48c3cb792b26b04f42dd6f7ba5bdac7091eb28aa56b8b48634` |

References:

- [TM5800 BIOS Guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf)
- [TM5900 BIOS Guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5900/tm5900_bisoguide_040123.pdf)
- [TM5800 System Design Guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_SysDesGuide_7-17-02.pdf)
- [Crusoe IDE-DMA experiment](https://www.realworldtech.com/crusoe-exposed/3/)
