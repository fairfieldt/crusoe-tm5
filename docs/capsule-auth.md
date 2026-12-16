# Transmeta `.cru` capsule authentication

Date: 2026-12-13

This was an offline analysis. It did not access the VAIO, issue a CMS download request, or write flash.

## Result

Two independent public tc1000 capsules are recoverable and parse consistently. They use a 0xc0-byte header, one
ordinary gzip member, zero padding to a four-byte boundary, and a 60-byte tail. Both decompressed images contain
the same mathematically valid DSA-1024 public-key parameters and SHA-1 code. Neither capsule's tail verifies with
that embedded key under the tested field assignments and byte orders. The exact meaning of the three 20-byte tail
values and the signed byte range therefore remain unresolved.

The examined Windows-side DLL and driver do not authenticate the capsule. `CMSGetSignedFileCMSVersion` only
recognizes a header marker as “signed”; the driver moves update bytes through the Transmeta MSR mailbox. The
synchronous download protocol and lack of cryptography in those components place real acceptance in the running
or recovery CMS. The most likely blocker is the still-unrecovered recovery CMS, including its trusted update key
and parser.

No signature bypass, mutable authenticated field, reused DSA nonce, or boot-time authentication result was found.

Run the reproducible inspector on one or more capsules with:

```sh
python3 dross/vaio/cru_inspect.py F1980_cms4.4.03raptor.cru F1995_cms62.0.14.4.01.cru
```

Use `--json` for all header words, embedded parameters, and machine-readable comparison results.

## Public corpus

| SoftPaq | Public source | Capsule | Capsule SHA-256 | Payload SHA-256 |
|---|---|---|---|---|
| SP23689, 1.00 Rev C | [Compaq FTP mirror](https://ftpmirror.infania.net/sites/ftp.compaq.com/pub/softpaq/sp23501-24000/sp23689.exe) | `F1980_cms4.4.03raptor.cru` | `f2644890db044c7517ebecf7ab788c181218c793e4fafcf06856b1553be0d23e` | `02252dc83335563c593ff97b9acac0152f0185210804f604defad71cbb44fdf7` |
| SP24459, 2.00 Rev B | [Compaq FTP mirror](https://ftpmirror.infania.net/sites/ftp.compaq.com/pub/softpaq/sp24001-24500/sp24459.exe), [Internet Archive tc1000 image](https://archive.org/details/compaqtc1000tabletpc) | `F1995_cms62.0.14.4.01.cru` | `f646909fcb9554c3b07af1cca02c20dbf0832b6cdae8be5f41d3d32129d44883` | `d926d128803db9a7997b72ee950da7497bbe5e77a0fb139d6ea34c988efeebcc` |

SP23689 itself is 1,253,040 bytes with SHA-256
`ab6e80abea21dab20ce30b74cec8441e4fe681b79647253d4589b342c099a903`. The SP24459 wrappers from the FTP mirror
and recovery image differ, but both contain the byte-identical capsule above. Their wrapper SHA-256 values are
`216a97d8ce014411136b957fff58bd1d8a41f7ec272da59f2890ab86f0b3c02d` and
`65f285307c9f266339dba6e86c386008548f7e7b45bde81d3a190785315704a5`, respectively.

The [SP24459 release note](https://ftpmirror.infania.net/sites/ftp.compaq.com/pub/softpaq/sp24001-24500/sp24459.txt)
says it supersedes SP24321 and SP23689. SP24321 is absent from the two complete Compaq FTP mirrors checked, the
Wayback CDX index, and Archive.org text/file-name search. A
[2024 independent tc1000 investigation](https://dgmag.in/N47/DowngradeN47.pdf#page=16) likewise reports only
SP23689 and SP24459 as recoverable and calls out the unavailable SP24321. No Sony `.cru` or Sony CMS updater was
found. A
[contemporary support discussion](https://groups.google.com/g/linux.debian.maint.x/c/sDp_w-jAglY) describes a
PCG-C1MZX owner asking Sony for a 4.4/4.5 update rather than identifying a released Sony package.
Archive.org's server-side inner-file listings for all six
[C1MZX recovery ISOs](https://archive.org/details/sonyvaioc1mzx) also contain no directly named `.cru`, Crusoe,
Transmeta, LongRun, or CMS-upgrade file. That filename check does not exclude an image inside an opaque Sony
recovery archive.

## Container

The fields below are established by both capsules or by the updater disassembly. Unknown words should remain
unknown until the CMS parser is recovered.

| Header offset | SP23689 | SP24459 | Established meaning |
|---:|---:|---:|---|
| `0x00` | `0x795b6151` | same | observed capsule magic |
| `0x08` | `0xc0` | same | gzip member offset/header size |
| `0x0c` | `0x76508` | `0x76524` | complete capsule bytes |
| `0x24` | `0x8e000` | same | payload load base; also resolves embedded runtime pointers |
| `0x28` | `0x124261` | same | decompressed bytes, 1,196,641 |
| `0x2c` | `0x121f30` | same | unknown; hashing this payload prefix does not match the tail |
| `0x30` | `0x1f3d5b7b` | same | marker that the Windows DLL labels signed |
| `0x40` | `0x76409` | `0x76428` | exact gzip member bytes |
| `0x70` | `0x3e2ec540` | `0x3eb24bb3` | Unix timestamps, 2003-01-22 16:22:24Z and 2003-05-02 10:42:59Z |
| `0x78` | `0x2f` | same | unknown, plausibly the version-string field capacity |
| `0x80` | version text | version text | NUL-terminated version string for marked-signed capsules |

Other differing words include `0x14`, `0x1c`, `0x74`, and `0x7c`; none has been assigned a meaning. Field `0x14`
does not equal the tested CRC-32, Adler-32, byte sum, or word sum of the header, gzip member, payload, or common
concatenations.

The exact boundaries are:

| Capsule | Gzip range | Zero padding | 60-byte tail |
|---|---|---|---|
| SP23689 | `[0xc0, 0x764c9)` | `[0x764c9, 0x764cc)`, three bytes | `[0x764cc, 0x76508)` |
| SP24459 | `[0xc0, 0x764e8)` | none | `[0x764e8, 0x76524)` |

Both gzip CRC and ISIZE footers validate. Both decompress to exactly `0x124261` bytes. The alignment difference is
why treating the last 60 bytes as the tail is correct while treating all bytes after the gzip member as the tail is
not correct for SP23689.

Versions:

```text
SP23689: 20030114 19:26 official release 4.4.0#3
SP24459: 20030501 16:35 official release 62.0.1-4.4.0#1
```

## The three 20-byte values

SP23689:

```text
62b3fe8a11c5bd8b0dc2c876276cfd2c79c95d73
26ad3ccf4f99cd48e7226f8fa4a0e17bdddf1371
0614066fe823b6ac366b55a5019c864f984dc455
```

SP24459:

```text
f288400d8322fdd6d0b97bd1852951aacb178a16
65b37506087b5bf53ba0f1fb2180a4d75b78673c
354580542b0a65e8a47175e094628fc77c53686e
```

The 20+20+20 shape is compatible with a SHA-1 digest and raw DSA `r,s`, but size alone is not proof. Tests performed
by `cru_inspect.py` found:

- no tail value equal to SHA-1 of the header, gzip member, raw deflate body, complete payload, header plus gzip,
  aligned capsule prefix, or payload prefix ending at header word `0x2c`;
- no match after whole-byte reversal, 32-bit byte swapping, or 32-bit word-order reversal;
- no standard DSA verification when every tail field is tried as digest/`r`/`s`, using four common byte/word
  encodings, with either order of the last two embedded group elements; and
- no standard DSA verification when SHA-1 of each common range is used directly as the digest and every ordered
  pair of tail fields is tried as `r,s`, using the same encodings and group-element orders; and
- no repeated 20-byte component between the two capsules. Thus there is no repeated-`r`/nonce evidence regardless
  of which fixed tail position might eventually prove to be `r`.

This does not disprove DSA. A signature under a public key held only by recovery CMS would produce exactly this
result. It also does not establish which header fields are inside the signed range.

## Embedded DSA and SHA-1

Both payloads have the same layout around `dsa_verify`:

| Item | Payload offset | Runtime address | Size |
|---|---:|---:|---:|
| `p` data | `0xf4654` | `0x182654` | 128 bytes |
| `q` data | `0xf46d4` | `0x1826d4` | 20 bytes |
| `g` data | `0xf46e8` | `0x1826e8` | 128 bytes |
| public `y` data | `0xf4768` | `0x182768` | 128 bytes |
| four descriptors | `0xf47e8` | — | 64 bytes |
| `dsa_verify` string | `0xf4828` | — | 11 bytes including NUL |

The runtime/file delta is exactly the header load base `0x8e000`. The four descriptors have observed forms
`(32,32,1,0x182654)`, `(5,5,1,0x1826d4)`, `(32,32,1,0x1826e8)`, and
`(32,32,1,0x182768)`. Decoding their pointed-to arrays as little-endian, least-significant-word-first bignums gives:

```text
p = 97ea1ec35746ea5ccd3df5d9d7838a8d57c7fd3d252d95427cd7f46bc1bbd558
    d5dc1132ba93143727a5161a3e26f9bd944704f6ad59da5ea7dd4dea6b985f7c
    6cf8262417ac212d52710f4c4e632c695a0efeb23759d1209ca89ca98837deaae
    fa7c532d1878a88c847b8371c0babcc3be17578d274dbb21f56e6deb3d10305
q = 800f502a4020e2fb2a2a828d490c4fb5f4af9b9b
g = 6f57fd008c06fcefe5293567ebf7aaaf34b8e95230de987338269d053c917588
    b9bd8932703677a54e79fa646fe45edb4d59e0d8253ff9aa82d4472579a90317
    90d8fbf66f99fca6cf2a70475736e260dd8a6058371c4f320563d69e38d5c091
    d21ee59a5c69b9983ce915086e4d0520c2b97734f31df79ec1c65ca539d3c00
y = 325f5733da83a88ea53ca90660c0630046fe7c793090fbcd945fdb48e1f44ccb
    49b3f66ec6976a67d06152d6b3b06a388e9a6c5046f0548205e94ed3402a94c8
    dede45274c5440891a30ba0e94562981cbe53e41591f14bbe49899227c84688bb
    e098fe9c22fb1dfb653e6b47aa660e19ced8406e194cc94698d7055f3b1a938
```

The invariants `(p-1) mod q == 0`, `g^q mod p == 1`, and `y^q mod p == 1` all hold. The concatenated raw parameter
fingerprint is SHA-256 `ed576333d96c48673846084d2ebaf205867494631ebe57c562cfe8db05e0ab25` in both
payloads. SHA-1 initialization words occur at payload offsets `0x21020`, `0x21030`, `0x21040`, `0x21050`, and
`0x21060`; its four round constants occur at `0x20e20`, `0x20e98`, `0x20f00`, and `0x20f70`.

This proves that the downloadable CMS contains SHA-1/DSA machinery and a reused public key. It does not prove that
this key authenticates `.cru` files. The native DSA call site has not been mapped, and the failed verification does
not distinguish a different trusted key from a custom signed representation that the simple-range tests missed.

## Where verification occurs

`F1949_CMSDll.dll` is byte-identical in both SoftPaqs, SHA-256
`a94b8adaa784c95d71b1403d95e2c55b98c431c14d75ac9a1c2207dbe693babb`. Its exported
`CMSGetSignedFileCMSVersion` at RVA `0x1160` effectively does this after reading the header:

```c
is_signed = header->word_30 == 0x1f3d5b7b ||
            header->word_30 == 0x1f3d5b7a;
version = (char *)header + (is_signed ? 0x80 : 0x30);
```

It does not verify the 60-byte tail. The DLL imports no CryptoAPI routine and contains no SHA-1 initialization or
round constant. The 7,040-byte `F1539_CMSDrv.sys` contains no gzip or SHA-1 implementation; its relevant routines
are mailbox and flash transport. Changing word `0x30` could therefore change what the Windows UI reports, but is
not evidence that the CMS would accept a modified capsule.

`CMSDownload` performs synchronous update requests. Selectors 1 and 2 are normal and recovery CMS, selector 3 is
OEM configuration, selector 4 boot code, and selector 5 the write-cycle table. The alternate IOCTL is used only
after CMS statuses `0x10` or `0x11`; it is not a staged volatile-boot route. This places decompression, compatibility
checks, and cryptographic acceptance on the CMS side before or during the update. Whether recovery CMS, running
CMS, or both verify a particular component remains unproved until those images are recovered.

## Development/insecure policy

The [Transmeta Efficeon Development Tools Guide](https://manualzz.com/doc/38405757/transmeta-tm8x00-1.x-2.x-development-tools--6.x-code-morp...)
documents an OEM configuration field `upgrade_options.global_write_security` with values 0 for secure/default, 1
for a required hardware dongle, and 2 for insecure. It says an insecure development configuration can update from
an arbitrary ROM image, while a secure update requires a Transmeta-signed image. It also says the signed-upgrade
mechanism operates independently of the ROM write-protection settings. Relevant passages are under “Upgrade
Security Options” and “Signed Upgrades” around lines 716-794 in the text rendering.

That document describes Efficeon 6.x, not this Crusoe 4.x Sony. It is evidence for a concrete policy to look for,
not evidence that the Sony is insecure or that the field layout is identical. Likewise, the
[period report of CMS images labeled `Unsigned`](https://phantom.sannata.org/viewtopic.php?start=22&t=23634)
shows that unsigned development builds existed; it does not establish this machine's acceptance policy. The Sony's
current selector-3 read returning all `ff` does not reveal the active policy.

## Safe next checks

1. Recover the Sony primary/recovery CMS and OEM tables. Search the recovery image for these DSA parameters and for
   additional DSA-1024 keys, then rerun all trailer permutations with each key.
2. Trace the recovered recovery CMS's `.cru` parser around its SHA-1 and DSA calls. This is required to establish
   the signed range, length precedence, component roles, and whether a modified CMS is checked again at boot.
3. Decode the Sony OEM upgrade-security policy and platform identifiers. The documented insecure-development path
   is the strongest software-only lead, but must be confirmed for Crusoe rather than inferred from Efficeon.
4. Continue searching recovery media and private driver archives for SP24321, a Sony package, the Transmeta “Code
   Morphing Software Upgrade API” document, or development-tool release bundles.

Until those checks are complete, a syntactically rebuilt capsule is only a parser experiment, not an installable
modified CMS.
