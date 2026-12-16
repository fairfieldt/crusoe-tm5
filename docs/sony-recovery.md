# Sony PCG-C1MSX/C1MZX recovery-media archaeology

Date: 2026-12-13

## Result

No Sony/Transmeta CMS firmware image or update stack was found in either recovery set. In particular, the scan found no `CMSDrv.sys`, `CMSDll.dll`, `SoftPatch`, `.cru` capsule, DSA key, CMS update log, CMS OEM identifier, or Transmeta flash utility. This is a negative result for the complete media sets and all extractable nested archives described below, not a claim about every Sony service release that may once have existed.

The only Crusoe-specific executable found in the installed factory images is Microsoft's stock Windows processor driver, `crusoe.sys`. It is not a Sony or Transmeta firmware loader:

- C1MSX factory image: 33,280-byte PE, timestamp `2001-08-17T20:48:37Z`, version `5.1.2600.0 (xpclient.010817-1148)`, description `Processor Device Driver`, company `Microsoft Corporation`.
- C1MZX factory image: 33,408-byte PE, timestamp `2002-05-31T22:35:49Z`, version `5.1.2600.46 (xpclnt_qfe.010827-1803)`, same Microsoft description/company.
- The factory setup log identifies `ACPI\GenuineTMx86_-_x86_Family_5_Model_4\_0` as `Transmeta Crusoe Processor`, `MfgName = Transmeta`, and `ProviderName = Microsoft`.

The Sony restore software (`BLITTER.DLL`, `CMX.DLL`, and `RECOVERY.EXE`) is a disk-image restore stack. `CMX.DLL` is not `CMSDll.dll`, and no recovery component contains a CMS update payload.

## Sources and verified disc hashes

### PCG-C1MSX

Source item: <https://archive.org/details/sonyvaioc1msx>

Direct files use `https://archive.org/download/sonyvaioc1msx/FILE`.

| File | Bytes | SHA-1 (matches Internet Archive metadata) | SHA-256 |
|---|---:|---|---|
| `RECOVERYCD_APP1.ISO` | 651,304,960 | `3b7b4610c4b6b99fb49badf747d118041ac32a38` | `0296dcd7c9df960d2cbc3d3f98dff0efa37afab39d28e0ca03f026fdc2407124` |
| `RECOVERYCD_APP2.ISO` | 517,201,920 | `d13904fa043fe0a0b9d741af69b2d81d0c97b3f1` | `439b37a461df471bbce3420fde9c5b86e7cfa9bf87e00122d382c7cbb694b36e` |
| `RECOVERYCD_SYS1.ISO` | 670,164,992 | `a9ce1520222dcc0374b2a2031ee4518d9dcf49db` | `e21d2e14f52e697e986a0e7578e8d76e32946c2a76cd7fd5a4c51422fb000a3a` |
| `RECOVERYCD_SYS2.ISO` | 549,787,648 | `9702ab45f3f10bffbafbfc180f390ad0042b4b81` | `22d29acb2edb94da0ad0cec5c2179348a71e12217328586f47b9fb88fb79f885` |

### PCG-C1MZX

Source item: <https://archive.org/details/sonyvaioc1mzx>

Direct files use `https://archive.org/download/sonyvaioc1mzx/FILE`.

| File | Bytes | SHA-1 (matches Internet Archive metadata) | SHA-256 |
|---|---:|---|---|
| `PCGA-DVRW1.ISO` | 544,757,760 | `a485f2edc332c85f04dde76b568cf101f6495623` | `386b850b4c1ea4caf6ece4ec9ebede44dfb004d93b638a195c4775c6cd0193b2` |
| `RECOVERYCD_APP1.ISO` | 584,902,656 | `3a71c49b785e083e943a167142df674657a69479` | `f714c943e4bf20aee08b1f64353c74bbaba1cd29d7e7f8bb9c0d6973f139054b` |
| `RECOVERYCD_APP2.ISO` | 492,679,168 | `87e7fc35e675ee076131bb4915d801607bb0a6a8` | `1c2738484d74beb60abdca31388cfd409e7f24af9410329ab09b63f89e0afc5b` |
| `RECOVERYCD_APP3.ISO` | 534,474,752 | `9a51cd6c99ce3912c3a54f445543a4495ec62059` | `e266e97051b286859e9188763f71e490e20643b3fa61c26993346eba6bae0818` |
| `RECOVERYCD_SYS1.ISO` | 659,671,040 | `d5bce33d1abf954872d4091802f8c8b5094fc59d` | `19d9d90db5d4a84ec2d7018f9b807bf157380874d20e4004793c02d5ebfde00c` |
| `RECOVERYCD_SYS2.ISO` | 588,568,576 | `e326e53cdaddc810ebc7cc5c784738506f6f2590` | `7710c88e5a84d34ced9c7a09fb40d54a035394961fffe3324823e191883284f8` |

All ten local downloads matched their source SHA-1 metadata before analysis.

## Application PAC extraction

Sony's KCap PAC format is obfuscated with the repeating 16-byte key `Sony Corporation`. After XOR, the archive has a `Sony` header, directory/file records, raw DEFLATE payloads, and a CRC-32 for every file. A native read-only extractor was implemented from the archived KCap utility and every extracted file was checked for both declared size and CRC-32.

Archived KCap source used for format confirmation:

- URL: <https://web.archive.org/web/20060209192912id_/http://www.math.utexas.edu:80/users/rogoyski/work/tr5ap_winxp/kcap.exe>
- Size: 77,824 bytes
- PE timestamp: `2000-11-15T10:06:14Z`; no PE version resource
- SHA-256: `5947957d2085d049570715191b108f0ebf47cba28b1c0b9ae932bab151427efb`
- SHA-1: `9260cce2583c4f8bb252723b5642f4a1b1f5e417`
- MD5: `7fcdf4fc7629efec7c949fc83b3c8828`

The C1MSX PAC inventory was:

| Disc path | SHA-256 | Verified contents |
|---|---|---:|
| APP1 `/SONYSUPH.PAC` | `d5d2993da61b33b7c6ec63a3bf9de78791c026ec1797e99edc352ddf23f99544` | 6,109 files, 30 directories |
| APP1 `/Sony.pac` | `103b0659823567de922ade1a72012328617d231a47ed3d9ec7819bb4bb6813a9` | 607 files, 95 directories |
| APP2 `/Sony2.pac` | `cfc9df7129bcb717382495aa242835fcbc2d57203bc4c2609bc51b880fe75ef8` | 1,532 files, 299 directories |

The C1MZX PAC inventory was:

| Disc path | SHA-256 | Verified contents |
|---|---|---:|
| APP1 `/SONYSUPH.PAC` | `e798c75c97c72c48defdc508422a0d9028d144cb9a0cb641289077bd25847e19` | 6,109 files, 30 directories |
| APP1 `/Sony.pac` | `502933cfa5a27346f190759a028dbb97d5e5b85d05164bf74cef60cd7afe6b16` | 916 files, 145 directories |
| APP2 `/Sony2.pac` | `a585d5d8d145db1e2df47c040500419e5ebff48f2808dc6476a46f8938194aa5` | 822 files, 120 directories |
| APP3 `/Sony3.pac` | `d6f214ffaea2ba3cde78a552566eb3f63b88fbf13ea239e0fcea0e9688f15d94` | 65 files, 18 directories |

The two extracted `SONYSUPH.PAC` trees are byte-identical except for the case of one Microsoft hotfix filename (`Q308402_WXP_SP1_X86_JPN.EXE`).

Nested coverage:

- C1MSX: 54 InstallShield sets (10,705 extracted payload files), two second-level InstallShield sets (265 files), and 16 Microsoft CAB/ZIP archives (707 files).
- C1MZX: 41 InstallShield sets (15,128 extracted payload files) and one second-level InstallShield set (34 files). Its support CAB/ZIP tree is the same as C1MSX.
- InstallShield extraction used `unshield` commit `3914dffb32ad05ebcb3e7f64a033e69b59127f47`.
- Filename and binary-content scans covered ASCII and UTF-16 forms of `CMSDrv`, `CMSDll`, `SoftPatch`, `Transmeta`, `Crusoe`, `LongRun`, `TM5800`, `Code Morphing`, `.cru`, and `.cms`.

No CMS firmware/update artifact was present in these payloads.

## System-image extraction and scan

The factory system image is a two-volume Sony TCJN container: SYS1 `/SONY.IMG` begins a zlib stream and SYS2 `/sony.i01` continues it. Header interpretation was cross-checked against xxfclib commit `574307730ceef477aeb87b6aa060b436984adfa6` (<https://github.com/horsicq/xxfclib>), then the zlib stream was joined directly.

| Model | Component | Bytes | SHA-256 |
|---|---|---:|---|
| C1MSX | SYS1 `/SONY.IMG` | 576,731,447 | `c77bc97e9852c74e3463c22ebedf56a67db08ebaf719349db379f8cbcf6d4b67` |
| C1MSX | SYS2 `/sony.i01` | 340,901,666 | `0aeb254ecf08b7d86d6542e29b23fd90e7170103f67bbf385881337310dc0223` |
| C1MZX | SYS1 `/SONY.IMG` | 566,233,164 | `ac17f5582267eee3ab9ce833e7a9a3bea684ef8092d7e89373f43871916c414c` |
| C1MZX | SYS2 `/sony.i01` | 373,827,342 | `3c81b539306c2417b162821e8b1a4d8b72fab7b34f2fd5baa91a59cec50e46f9` |

Decompressed, reproducible scan streams:

- C1MSX: 1,726,400,886 bytes, SHA-256 `f8157b71e26cc6bce21c3fea1ef96da865b5868abbde4c6aa76cdd5a58a67584`.
- C1MZX: 1,804,181,940 bytes, SHA-256 `00cf85facfe090e72f8bcd5afaeac9903da2ce783ed759a5cc0a6accfedd889d`.

The decompressed data is Sony Blitter's sparse NTFS representation, not a directly mountable raw partition. Full-stream ASCII/UTF-16 scans and validated-PE scans (3,051 candidates for C1MSX, 3,079 for C1MZX) found no `CMSDrv`, `CMSDll`, `SoftPatch`, or `.cru` capsule. Because files can be fragmented in this representation, hashes of contiguous PE carves are not treated as hashes of original installed files.

Relevant Sony restore binaries on C1MSX SYS1:

| Disc path | Bytes | SHA-256 | Identification |
|---|---:|---|---|
| `/SONY/BLITTER.DLL` | 548,864 | `95e2cc50fabb15288e0de49b27faa7333c8ffefbea65b7da7302e28347cc5528` | Sony disk-image engine; exports `grabber`, `restorer`, `verify`, `inspect`, and related functions |
| `/SONY/CMX.DLL` | 53,248 | `10425476f2f784120f0849ff3dc7725f6f223b0353b82acb03a1b9c772d82e56` | Sony recovery support DLL, including `BiosCheck`; not Transmeta CMS |
| `/SONY/RECOVERY.EXE` | 69,632 | `b4a1845f58fa81334de7cda94c8ebd7e96d5211df74ec220b8d4a3bacd53ca34` | `VAIO System Recovery Utility` |

## False positives resolved

- `SONYSUPH.PAC/SP002764/BIN/{DOSNET.INF,DRVINDEX.INF,LAYOUT.INF,TXTSETUP.SIF}` references `crusoe.sys`; `LAYOUT.INF` declares 33,280 bytes. This is the Microsoft processor driver described above.
- `MSCMS.DL_` is the Microsoft Color Management System; `CMSTP.EX_` and `%s.cms` strings belong to Windows Connection Manager profiles; `CMSnapin.CMS` is a Microsoft MMC snap-in ProgID. None means Code Morphing Software.
- C1MZX application strings `Crusoe`, `C1_CRUSOE`, and manual text are platform detection/documentation only. For example, APP2 `SP004342` is the `URecSight 2` application installer.
- Random `.cru`/`.cms` byte sequences inside compressed InstallShield data, media, and antivirus definitions disappeared after extraction or resolved to unrelated data.
- `CRUISE.HTM`/`CRUISE.TXT`, `OCMSN.DL_`, and similar names are stock Windows support files, not Transmeta capsules.

## Conclusion for the software-only plan

The Sony factory media is useful for reconstructing the original OS and Microsoft's Crusoe power-management driver, but it does not contain a Sony CMS image or authenticated CMS updater that can be repurposed to dump or replace the 16 MiB translation region. Recovery-media archaeology therefore does not supply the missing CMS read/write primitive. The next software work should focus on the known Compaq/Transmeta update capsules and their authentication/update protocol, not on Sony recovery payloads.
