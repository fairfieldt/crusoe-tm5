# A RISC-V frontend for the VAIO’s Crusoe TM5800

Sony VAIO PCG-C1MSX · CMS 4.3.0-9-197 · 2026-12-14 · analysis baseline `6f953dfc3`

**The strongest boundary found is between two x86 decoders and a set of shared native helpers.**
The image has an interpreter-style dispatch table and a separate descriptor-driven decoder. In each
of four operand/address modes, 16 opcodes reach identical native branch targets through both structures.
The two maps even survive a release change. This gives us specific routines to model and compare.
A stable function for submitting arbitrary intermediate operations to the optimizer remains unproven.

**From flash to Phoenix.** The standalone model runs the Sony ROM, inflates the boot
code and either CMS copy in native code, and enters the captured x86 BIOS. Both paths
reach the same far jump and CLI without restarting the CPU between routines.
Section 2 lists the assumed reset inputs and the first translation experiment.

**Offline execution now works for a recovered subset.** The RV32I frontend runs
a small guest on a reference backend and on native
bundles. The QEMU TM5 target agrees with the interpreter in 39 shared cases
and two Sony configurations. The captured CMS interprets and recompiles Phoenix,
which unpacks four modules and begins executing the decompressed code. All
four SHA-256s match the independent upstream i386 run. QEMU also runs
the recovered CMS through Phoenix's SMI setup, VGA mode changes, the
keyboard interrupt, RAM test, IDE identification and LongRun transition.
**The native TM5 target boots a two-sector x86 disk through the captured
CMS and Phoenix firmware.** This is an assisted run from six startup intervals
with a pre-inflated CMS and a simulated F1 key. Section 2 describes the
separate raw flash reset experiment. Section 8 separates the continuous
QEMU run from the earlier replays.

**The separate upstream i386 machine boots a disk through the captured Phoenix
BIOS.** Two test sectors and a deliberately damaged control exercise real
firmware disk services. This provides an x86 reference trace for the native
CMS model. See section 9 for the POST warnings and device approximations.

The eventual RISC-V target is a **guest ISA implemented by CMS on a real Crusoe**. The QEMU
target implements part of **Crusoe’s native VLIW ISA** and runs bundles on another computer.
These are different translation directions.

## Scope and evidence

- **Observed** means present in the captured bytes, a retained hardware report or a reproducible computation.
- **Inferred** means supported by code and data flow, sometimes using a partial native decoder.
- **Hypothesis** names a candidate interpretation and a way to challenge it.
- **Proposed** describes new design choices. Unknowns remain explicit.

Use `F` for logical offsets in bank order, `N` for native addresses, and `G` for guest addresses.
Intervals are half open. All multibyte fields below are little-endian unless stated otherwise.
For a decoded CMS byte, file offset = `N - 0x8e000`. For a decoded boot byte, subtract `0x46000`.
Raw reset fragments require their own relocation map. Neither formula converts to x86 physical RAM.

The [capture history](CMS-ARCHAEOLOGY.md) and [earlier machine notes](CMS.md) establish the
hardware and provenance. The [TM5800 system guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_SysDesGuide_7-17-02.pdf#page=96)
describes the combined flash arrangement. The VAIO has 128 MiB, with a 16 MiB reservation above
G `0x07000000`. We have the **complete stored CMS images**, their boot environment and BIOS.
We do not have a snapshot of the reservation after boot. Native stack, heap, generated translation
blocks and mutable guest state cannot be read out of a gzip file.

### Reproduce offline

From the worktree root with the retained results on this machine, run

```sh
export VAIO_CMS_EVIDENCE=/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213
python3 -B dross/vaio/cms_frontend.py "$VAIO_CMS_EVIDENCE"
python3 -B dross/vaio/cms_native_trace.py "$VAIO_CMS_EVIDENCE"
python3 -B -m unittest discover -s dross/vaio -p 'test_cms*.py'
```

[The map reader](cms_frontend.py) verifies the exact Sony bank hashes and repeat reads,
BIOS, both envelopes and both decoded payloads. It emits the flash directory, seven
LE32 sums, both opcode maps in summary, common branch targets, and the operation and reason
dictionaries. Add `--details` for all 2,048 opcode entries, their 40-byte descriptors and
eight-way subgroups. The numeric mode labels are an interpretation discussed below.
For the cross-release check, pass `--public /path/to/decompressed-4.4.0-3.bin` or set
`VAIO_CMS_PUBLIC` to that path for the tests. That independent specimen is optional.
Without `VAIO_CMS_EVIDENCE` the tests skip the two real-image cases.

The tools read local files and print to standard output. They never attach to the laptop,
create an installable image, or change a captured file. No binary fixture belongs in Git.
[The existing flash inspector](cms_flash_inspect.py) provides the full OEM and envelope inventory.
The original evidence consists of `transmeta-flash-bank{0,1,2}-run{1,2}-20261213.bin`,
`transmeta-system-rom-20261213.bin` and `transmeta-observe-20261213.txt`.

| Object | SHA-256 |
|---|---|
| F `000000–080000` bank 0, both passes | `e4c31dba69a994446e15495e503b8632f9101c77fa0d4fd23aed2adb317db74a` |
| F `080000–100000` bank 1, both passes | `a1e1dffe3c63f2a83584c9def1a2b246e98e419540378de2007724844135b276` |
| F `100000–180000` bank 2, both passes | `d5ec9268677132dc677f9fa77d9123adb0becb6b2bb5d150e2278b3acbfb239d` |
| Banks 0–2 concatenated | `33b292994434b9b091e60af653a19723bb40b5fa4fcb2fc888c33163577eebb3` |
| F `180000–200000` Phoenix BIOS | `c41bece0836ac298156e0a4451c681d8715af49c8ea1b2df027e83127c5078ce` |
| Each reconstructed CMS envelope | `fdc5fb2b1a8dc5de42c85b85b09df8b59558b883e40fb87e1a758ed4ebac489e` |
| Each decoded CMS | `411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f` |
| Raw F `70000–7916c` | `aa26a43231c89923e67c325d28aa3a277ea46edbaabd533a651a2829c9b9ee51` |
| Boot envelope | `5c8b9ea66e20b543d0660e4a8ec3c781b6096d7cde2d43b60f59652adaff502b` |
| Decoded boot | `b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d` |
| Each OEM record | `fe2910f1812b3f980d3f25826e9d15cf4262ddc630e6b38d8c73f15130c8c695` |

## 1. The flash describes its own geometry

**Observed.** The word at F `7fff4` is `0007fe00`. Follow it to magic `a9876543`,
version `0c` and length `b4`. A compare at CMS N `ab640` uses this magic.
Each entry starts with four words, here called `kind, extra0, extra1, count`. Each of
`count` extents is `u32 length, i32 displacement, u32 bank`. Its logical start
is `(bank + 1) * 0x80000 + displacement`. F `7feb0` holds `ffffffff`.
The two extra words and high half of kind have no fully recovered type definitions.

| Entry F | Raw kind | Extents F in order | Interpretation |
|---|---|---|---|
| `7fe0c` | `00000000` | `c0000–100000`, `100000–180000` | Normal CMS allocation |
| `7fe34` | `00000001` | `10000–70000`, `80000–c0000` | Recovery allocation |
| `7fe5c` | `00050002` | `7be00–7c600` | OEM A |
| `7fe78` | `00010003` | `7e200–7ea00` | OEM B |
| `7fe94` | `00010004` | `70000–80000` | Shared boot sector, includes the OEM areas |

Allocation and occupancy differ. Normal occupies F `c0000–1307e5`. Three zero bytes precede
`ff` fill to `180000`. Recovery occupies F `10000–70000` followed by `80000–907e5`.
F `00000–10000` and `907e5–c0000` are zero. Removing the boot sector from the recovery
stream yields **exact byte equality before and after decompression**. There is one software
build, reachable by two storage paths. A separate reduced recovery translator was unnecessary.
The [planner](cms_flash_plan.py) deliberately caps its candidate at F `140000`.
The directory’s larger normal extent confers no assurance about safe alteration.

### Envelope fields

| Offset | Normal and recovery | Boot | Evidence |
|---|---|---|---|
| `00,04` | `795b6151,0` | same | `Qa[y` and a zero word |
| `08,0c` | `70,707e5` | `30,2c50` | Gzip offset and total envelope bytes |
| `10,14` | `d,43cf0a63` | `9,0` | Flags and unidentified value, interpretation open |
| `18,1c` | `04030009,c5` | `0,0` | CMS version and build also present in CPUID |
| `20` | `0` | `0` | Unknown |
| `24,28` | `8e000,11c821` | `46000,7320` | Native load base and decoded length |
| `2c` | `11add0` | `46000` | Handoff value, code for CMS and a table for boot |
| `30–70` | `20020207 23:55 official release 4.3.0#7` plus zeros | absent | 64-byte banner |

The CMS member consumes 460,661 bytes with no tail. The boot member consumes 11,295 bytes
followed by one zero. All three decode as gzip directly, with no observed confidentiality
layer. Capsule authentication is a separate question.

## 2. Reset, boot, and recovery selection

**Observed.** F `70000–7916c` comprises multiple fragments. A single linear origin such as
`50400` used by an early exploratory listing produces misleading branch targets. For example,
F `77ad8` belongs at N `55a30`. A direct branch from F `77ae0` then lands on the error arm
at N `55a80`. Its companion at F `77b20` returns to N `55a40`.

Each sum below is the low 32 bits of the sum of unsigned little-endian dwords over the interval.
The following dword at the exclusive end equals that sum in all seven cases. Some intervals start
with zeros. A matching sum alone cannot uniquely locate their starts.

| F interval | Sum at end | Mapping and evidence |
|---|---|---|
| `70000–71b2c` | `d3d88a7e` | Early ROM code, direct branch coordinates around `03ff0000` and data literals `ffffxxxx` |
| `71b30–71b50` | `bb551a76` | Four instruction-store pairs, indices `11000..11003`, observed at F `713f0` |
| `71b64–71c04` | `200b07f2` | F `71630,71640,71650` name source, end and N `50000` |
| `71cf8–73614` | `35677c96` | F `71ba4,71bb4,71bbc` name source, end and N `500a4` |
| `73618–73a68` | `6781c666` | Second instruction-store overlay, 138 pairs installed at N `50630` |
| `73a6c–74298` | `f99972f4` | N `50ba8–50bc0` supplies source, end and N `519c4` to `50678` |
| `7429c–79168` | `e6449ffb` | N `51fd8–51ff0` supplies source, end and N `521f4` to `50678` |

A second transfer at F `70330–70398` references F `71c08–71cf8` and N `50000`.
The overlap suggests alternate or successive contents in this range. A single merged static
image would lose that distinction. F `7e000` begins with `80fffc00`, whose low 23 bits
shifted left three give `03ffe000`. A Transmeta copyright follows at F `7e024`. The word
cannot establish the silicon reset PC by itself.

### Executing the reset ROM through N 506f0

Run `python3 -B dross/vaio/tm5_boot.py "$VAIO_CMS_EVIDENCE" --reset`.
Add `--trace` for individual bundles on stderr. The standalone
[probe](tm5_boot.py) starts with bank 0 and empty RAM. It never
loads the decoded CMS or maps ROM fragments at their RAM destinations.
This is a separate experiment from the QEMU disk test in section 8.
The experiment does not use the QEMU startup seeds.

**Input assumptions.** Start at N `03ff0000`, clear working registers
and the four-word resume marker at RAM `400`, use the two native word
profiles from section 8 and run both values of selector `740/7f8`.
The initial bridge, unoccupied tag slots, S54=6 and idle state are
fixtures. A late CMS reading cannot verify the power-on values.
The clock model advances through delay loops in four-bundle steps.

**Observed execution under these assumptions.** F `70000..700b8`
spills registers to local 5, including dword indices `100..111`.
The sequence at F `700a8/700b8` transfers the link via r62. The
inverse pattern is visible at F `71cb0..71ce8`. This is evidence
against a universal discard-register interpretation. The model only
permits that extra write on the exact early-ROM read-link atom.
The OEM selector at F `700f0` picks `ffffe200`. The lookup at
F `702e0` walks the nonlinear table described in section 8. F
`70550` programs `047c[20:16]` at each step, changing the initial
value 14 to 16 in one write, or 29 to 16 in thirteen. These are
decimal field values. The ROM sums 1,739 dwords at F `70840`.
Local 6 indices `09` and `53` both become `07000000` and index
`01` becomes `07100000`. This independently supports the 112 MiB
guest boundary used at the Phoenix RAM test.

F `712a0` selects eight entries at `2000..2e00` in steps of
`200` and reads back cell `4e0[60]`. The functional model requires
an explicit value for each, currently zero. F `713f0` installs the
32 bytes at F `71b30`. F `71660..71878` copies and sums 160 bytes
from F `71b64`. F `71850` branches to N `03ffe000`.

**Inferred overlay transition.** F `7e000` writes `cc` via both
`74b[16]` and local `6[59]` while branching to its own address.
The newly installed code contains two branches to `50010`. The
second writes `8c` to the same cells. The hypothesis is that these
branches first select the instruction store and then the RAM copy.
The emulator requires the exact three destinations, both mode writes
and identical transferred bytes. It fetches directly from the store
and the newly populated RAM, including pending native stores before
the first commit bit. N `50060..50070` then performs 1,607 iterations
and copies F `71cf8..73614` to N `500a4..519c0` before entering
N `506f0`. Both RAM fragments match bank 0 byte for byte at entry.

| Initial profile | Selector 0 bundles | Selector 1 bundles | Commits | Final 047c |
|---|---:|---:|---:|---|
| High | 11,336 | 11,252 | 4,828 | `00100000` |
| Low | 11,392 | 11,308 | 4,828 | `00100000` |

Changing one bit of each checksum in private test buffers at F
`71b2c`, `71b50` or `71c04` transfers control to F `70958`,
`71430` or `71880` respectively. Missing native configuration or
tag values stop before the attempted read. These checks constrain
the ROM path without establishing exact hardware reset state.

### From bank 0 to the first boot callback

Run `python3 -B dross/vaio/tm5_boot.py "$VAIO_CMS_EVIDENCE" --loader`.
The emulator starts again at N `03ff0000` with the captured bank 0 bytes
and empty RAM. It stops on the indirect call to N `463a8`. An independent
gzip decoder compares the image only after control has reached that address.
No boot or CMS code is preloaded at its destination.

**Snapshot and memory test.** Selector zero takes the long path.
N `51010..517e0` saves local and special registers. The 83 pairs in
N `51870..519bc` each contain a 16-bit destination offset relative to
`66000` followed by a 16-bit native byte address. N `51840` reads
one aligned space-6 dword and N `51850` stores it. The destination runs
from `66270` through `663b8`. The final seven reads are `041c,043c,045c,
049c,04bc,04fc,04dc`. The fixture supplies explicit zeros to otherwise
unknown diagnostic slots. Missing slots fault. The table records state,
so a successful copy gives no evidence for the actual values.
The test then uses the 138 pairs installed from F `73618..73a68` to
walk one set bit and its inverse through 64 bits at RAM address zero.
It writes and reads back bytes at each power-of-two address from 1 through
`800000`, restoring the original bytes. Selector one skips these tests.

**Shared path.** The model starts its 32 wide registers at zero. The
paired stores at N `50dc0..50fc0` save 64 low bits and 16 high bits
in successive 16-byte slots at `8c3c0`. Both selectors complete 9,216
diagnostic reads and 20,480 local cache queries with empty arrays.
The operation `78800003` at N `50a28` lies between barriers. Its exact
effect is unknown. The emulator only accepts it after the expected
readout counts, with no pending stores and a zeroed 64 KiB result.

N `51f78` copies the OEM block from F `7e200` to `eff000`.
For the explicit initial `0814 = 0` fixture, N `52120..52150` writes
512 pairs of index and value through `0834` and `0894`. The index
starts at `f0000000` and the value is `23`. N `520c0..520c8` writes
159 entries at `02000a43` through `02000ae1` with value `25`.
These correspond to 128-byte regions covering the loader. An analogous
loop later writes 231 entries for the decompressed boot image.
The inferred purpose is tracking code pages. Permission and eviction
semantics are still unknown.

**Native inflate.** N `52350` calls the loader at `55768` with source
`ffff916c`. The actual boot member begins at F `7919c`. Its Huffman
decoder stores an operation byte and bit count in the low two bytes of
the first word of an eight-byte table entry. Preserving the upper bytes
when changing the operation at N `532c8` and `533b0` is necessary
for this path. N `52d58` XORs each output byte with the CRC state.
The final complemented CRC-32 is `399335e9`. RAM `46000..4d320`
matches all 29,472 expected bytes, SHA-256
`b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d`.
The loader synchronizes the resulting code, returns `46000` and
N `52400` calls the pointer there with a return link of `52410`.

| Initial profile | Selector 0 bundles | Selector 1 bundles | Selector 0 commits | Selector 1 commits |
|---|---:|---:|---:|---:|
| High | 1,209,969 | 1,204,999 | 1,202,569 | 1,197,683 |
| Low | 1,210,025 | 1,205,055 | 1,202,569 | 1,197,683 |

**Control.** Changing one bit of F `7bdb3` in a private test buffer
alters only the gzip CRC. It still produces 29,472 bytes. The loader
now returns zero to N `52360`, takes the failure path at `52370`
and never publishes the image or calls the boot table.

### Both stored copies to the x86 reset vector

Run these longer checks separately from the short ROM tests. Each starts a
fresh standalone CPU at N `03ff0000`. The input checks compare two captures
of each lower bank and verify the system ROM hash. The native loader sees the
raw bytes. Only its output is compared to the known decompressed CMS hash.

```sh
python3 -B dross/vaio/tm5_boot.py "$VAIO_CMS_EVIDENCE" --cms normal
python3 -B dross/vaio/tm5_boot.py "$VAIO_CMS_EVIDENCE" --cms recovery
```

**Inputs.** Both use the high profile from section 8, selector 1, empty
tags, 15 MiB of zeroed RAM within the 16 MiB reservation, and initial
space-6 words `0814 = 0` and `04bc = 003e1f5a`. The latter comes from
the LongRun constructor's clock table. It remains an assumed power-on
value. The guest sees the captured BIOS at `fff80000` and its last
128 KiB at `e0000`. The CMOS window from section 8 starts at index
`10`. The full reset assumptions are in `reset_cpu`, `loader_cpu` and
`cms_path`. The run uses no pre-inflated guest code, saved state or
replacement register files between startup intervals.

**Control.** Recovery flips bit 0 of the normal envelope magic at
F `c0000` in a private copy. In both cases N `52400` calls the
boot callback at `463a8`, which returns to `52410`. N `52550`
writes 2 to special register `560[54]` before trying the normal
envelope at `fffc0000`. For these banked dword reads from `fff80000`
up, the model uses bits 2:1 of that register as a 512 KiB bank index.
N `525c0` writes 0 on fallback and N `525f0` tries `fff90000`.
N `52b60` changes banks mid-stream. N `52480` restores 6. The
reads below are the compressed input refills at N `55ac0` and
`52b00`, including 27 bytes of read-ahead. The recovery stream
skips the entire shared boot sector.

| Path | Register 54 writes | F refill ranges | RAM `eff438` | Bundles to N `11add0` | Commits |
|---|---|---|---|---:|---:|
| Normal | 2, 4, 6 | `c0070..130800` | 0 | 29,358,603 | 29,113,534 |
| Recovery | 2, 0, 2, 6 | `10070..70000`, `80000..90800` | 4 | 29,358,784 | 29,113,715 |

The CRC loop at N `52d58` runs once per output byte, 29,472 boot plus
1,165,345 CMS. N `55c58` runs 231 plus 9,105 times. The two native
outputs at N `8e000..1aa821` have SHA-256
`411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f`.
At the N `52730` handoff, r40, r41, r42 are `1, 07100000, 00eff000`.
The last points to the working OEM record, including the fallback flag.
This tests one initial rejection. It provides no evidence that a hang
after handoff would re-enter the alternate path.

**Startup order.** N `11add0` installs the 1,002 pairs in section 8
and reaches N `116220` in another 5,032 bundles. The instruction
store SHA-256 is
`e6207a9ce6f66cf70c802be1b54a04af14ebbff0c655e6699ca85cba31579522`.
N `1164e0` prepares the 3,240 return stubs, checked as 812 half-lines
including boundary padding. N `116608` restarts the modeled timestamp.
N `116788..1167b0` clears 1,024 pairs of local words. N `116b58`
calls the LongRun constructor before N `b3c40` calls the allocator
and N `b3d20` calls the optimizer initializer. N `b3d68` sets
`460[33]` to 1. The sixteen branches at N `b5148` take the encoded
target with r40 counting down from 16. Clearing a return stack is a
hypothesis. The model checks this exact loop and leaves other uses open.

**First guest instructions.** N `10b5b0` reads `ea` at G `fffffff0`.
N `f9d90, f9dc0, f9dd0` read `556a, 00, f0` at G `fffffff1, fffffff3,
fffffff4`. The next opcode is `fa` at G `f556a`. At N `109b20` after
CLI, r11 = `f0000`, r8 = `556b` and r2 = `543`. Each path hash
covers little-endian u32 PC, next PC and the two or four raw words of
each successfully executed bundle since reset. Counts stop before the
named instruction. These are regression hashes of the functional model.

| Path to N `109b20` | Bundles | Commits | SHA-256 |
|---|---:|---:|---|
| Normal | 33,142,031 | 32,865,260 | `483949f08c388965054f48ba87b7ebd9c3e9ef5a5d349b7dd8742208a12020dd` |
| Recovery | 33,142,213 | 32,865,442 | `022d4555336f4d274b820853d2414d604269d3058d7bbcf9d183a8a463f2b6a1` |

### From cold startup to the first published translation

The same `--cms` commands continue in the same CPU. N `256320` and
`256324` now hold the allocator's own bounds `2db000..eff000`, or
3,108 pages. The primary page directory at N `260000`, secondary
directory at N `27c400` and flag array at N `258b80` also come from
the captured code. The harness validates the bounds and uses them as
the generated-code window. It never supplies the translated instructions.

The CMS publishes the two halves of a 64-byte line at N `e8410` and
`e8420`. The leading 32 bytes at N `efd000` match the three bundles
at N `302000` in section 8 byte for byte. These encode the OR and OUT
in the Phoenix CMOS checksum loop. The address changed with the
allocator bounds. Both entry paths generate identical code.

At N `e8430` the harness makes a private copy for a negative control.
The control stops on `guest-check(31)` at N `ccdb8` before the first
execution of N `efd000`. The CMS first writes `38` throughout the flag
array at N `11cb90` and then `20` to the low-memory hole at N `11ccc0`.
The subsequent call from N `a8088` restores `38` only from G `80000`
through `9ffff`. N `ccd38` therefore reads `20` at N `258c73` for
G `f361b`. N `ccda0` computes `20 & 08 = 0` before the check.
The correct relationship between real ROM mappings, these flags
and native checks remains open.

The assisted path uses the same explicit ROM fixture as the warm
restarts in section 8. It verifies that the high and low BIOS aliases
match and that the 32 flag bytes at `258c60` are all `20`, then
sets them to `28`. The model executes `efd000, efd010, efd018`
once each, including the output helper at `8f5d0` that sends
`9f` to port `70`. It stops on the exit to `b5170`.

| Path | Bundles to publication | Bundles to control stop | Bundles to assisted exit | SHA-256 through publication |
|---|---:|---:|---:|---|
| Normal | 33,167,515 | 33,168,510 | 33,169,577 | `a70778c344d6333ff2bf73bed97358085b2b159625dd7bafe01a329fbc09994a` |
| Recovery | 33,167,697 | 33,168,692 | 33,169,759 | `f1908cc0a36fa318dda52485741c10fb090811c87e3eede4d798a8cb1c92b001` |

Independent runs ending at N `11add0` and at N `109b20` reproduced
the corresponding prefix hashes on each path. The JSON logs are in
`results/vaio-cms-software-20261213/tm5-native-20261215/cold/`.

The JSON records the reset-vector checkpoint at the top level.
`translation` contains the publication counts and code bytes,
`translation.control` the independent failure, and
`translation.assisted` the fixture and port event. The optional
`--trace` stream follows the assisted path only and can be very
large. This standalone run and the seeded QEMU disk run establish
separate results. A single cold-reset-to-disk run remains untested.

### Handoff graph

**Inferred from native instructions.** Addresses in this graph refer to the loaded fragments.
Edges indicate likely data flow or branch destinations. Arrows omit intervening instructions.
Section 5 identifies which fragments were subsequently executed in isolation.

```text
early ROM                       select OEM copy, relocate small fragments
    50bc0 -> 50678              copy to 519c4 and sum
    51ff0 -> 50678              copy to 521f4 and sum
    52240 .. 522c0              copy 32 bytes at F 7ffd0 into N 52740
    52348 .. 52350 -> 55768     boot envelope at ROM address ffff916c
    523c0 .. 52400              load [46000], call 463a8
    52520 .. 52570 -> 55768     normal, source [52740 + 14]
    525b0 .. 525c0              nonzero result -> 52430, zero sets r30 = 1
    525e0 .. 525f0 -> 55768     alternate, source [52740 + 18]
    526f0 .. 52730              reflect r30 into working OEM flags, transfer via r25
    11add0 -> 11b700            CMS entry and early range transfer
           -> 116220            initialization, reference to nuc_initialize at 1166c0
```

The copied footer words are `1004,80000,10000,ffff0000,fffffe00,fffc0000,fff90000,0`.
The last two nonzero values agree with the directory’s normal and recovery displacements.
The shifts at `52538–52550` and `525a0–525c0` extract bank-related bits from `1004`.
The first path feeds `fffc0000`, the alternate `fff90000`. N `55768` consumes an
envelope address in `r40`, derives offsets `08,24,28,2c` at `557b8–55810`, and compares
the magic at `55a30` or `55a70`. It reaches helpers `55180` and `55268` and a range loop
at `55bb8`. One path returns zero via `55930`. Another moves `r32` into `r40` at `55c78`.
The traces above confirm both bank transitions and fallback on the damaged
magic in this model. Other error paths remain untested.

**Boot table.** Decoded N `46000–4d320` begins with `463a8,47f04,46a08,47158,49f20`
and zeros. The main path reads the first word. N `524b8–524e0` loads the second and dereferences
it again, consistent with `47f04` being a mutable cell, initially zero and unaligned for code.
N `52640–52680` uses the third. Native `47178` also branches to `46a08`.
Both `463e8` and `46a70` target `4c1d0`. These are concrete anchors for extracting the
call interface. Names for the boot callbacks, their return codes and their device dependencies
are still unknown. Starting an emulator by fetching instructions at `46000` would execute data.

### OEM data and the recovery indication

The two `800`-byte records are identical. `OEM Conf Header`, configured length `6a4` at `+10`,
version `0c` at `+12`, and `OEM Conf Footer` at `+7f0` frame each record.
F `7ea00` holds `fabbaabe` immediately after the second. F `700d8–70120` refers to the
marker, compares it with this literal and handles addresses `ffffe200` and `ffffbe00`.
The marker also corresponds to the directory’s `ffffea00` field for both OEM regions.

| OEM offset | Observed contents and role |
|---|---|
| `+1c` | `01000000` bytes. N `51f60..51f70` subtracts `101000` to locate the working OEM page at `eff000` |
| `+40–88`, `+88–d0` | Identical `48`-byte arrays, precise field meanings unknown |
| `+1be`, `+1ee` | TM5800 processor string and `Transmeta` |
| `+220–420` | 32 initialization records of 16 bytes, eight populated, involving ports 80/90 and ALi PCI function 7.0 registers 47/7f |
| `+424` | Native control options `206` |
| `+428,+42c` | OEM identifiers `20485,0` |
| `+430,+434` | Both initially zero. N `522d0–522f0` writes a native control value and the directory displacement into the working copy |
| `+438` | Initially zero. The low two bits govern update policy. The loader separately writes bit 2 in RAM |
| `+43c–564` | 296-byte flash-cycle description matching the update mailbox capture |
| `+614` | Compatibility value `b` |

**Observed in the functional model.** N `526f0–52728` prepares the handoff through `r25` and replaces
bit 2 of working OEM `+438` with `r30 << 2`. CMS N `a66c0–a6700` tests that bit and
conditionally ORs bit 0 into the CPUID table’s `+1c` word. This is leaf `80860001` EDX.
The [TM5800 BIOS guide, pp. 15–16](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf#page=15)
calls EDX bit 0 the recovery indication. The retained normal-boot reading is `4e`, with bit 0 clear.
Replaying the cold CMS initialization from N `116220` gave table words
`00000543 01040100 00000363 0000004e` at N `183a40`. Recovery executes
one more bundle, N `a6700`, and the last word becomes `0000004f`.
The isolated `test_cms_recovery_cpuid` varies OEM flags from 0 through 7
and checks that only bit 2 selects this change. These observations
concern the table in emulated RAM. We have no independent capture of
the physical laptop booting recovery.

**Authentication.** The stored CMS and signed update files use distinct conventions.
For the official path, the existing [capsule analysis](CMS-ARCHAEOLOGY.md) and
[inspector](cru_inspect.py) identify the parser at N `ac860`, SHA-1 path around `ab010`,
and DSA verification call `ab368 → ae840`. The two signed public capsules verify against the
same public key embedded in both Sony copies. The resident images have no matching trailer.
This says nothing about acceptance of arbitrary replacement code, nor does it supply a signing key.

## 3. Native runtime and guest-facing interfaces

### CMS entry and memory

**Observed.** The handoff `11add0` is at byte offset `8cdd0` in the decoded CMS. Start
disassembling there. A linear sweep from `8e000` can consume this instruction as the upper
half of a preceding zero-filled bundle. At `11add8,11ade0,11adf0` the code sets `r48,r49,r47`
to `1757e0,177730,1cc360`. The first two also open a range table at `1836e0`.

| N interval | Evidence and probable use |
|---|---|
| `8e000–179ab0` | Code-rich region with embedded data and tables. Final branch-like word at `179aa8` followed by a northbridge diagnostic |
| `1757e0–177730` | `1f50` bytes. `11b700` works in `1000`-byte steps, compares `r48/r49` and loads alternating words. Candidate local program-memory image |
| `177730–177a10–177d10–178040–178850` | Four more contiguous ranges in `1836e0` table. Other callers of `11b700` include `a5740,a57c0,a5890,127390,127440` |
| `179ab0–1aa821` | Diagnostics, auxiliary instruction patterns, tables, descriptors, version data and other mixed content. Some words here are executable templates |
| Above `1aa821` | Stack seed `1cc360`, literal `258b74` into `r43` at `11ae10` and other references imply mutable storage outside the image |

**Inference.** N `116220` copies `r40,r41,r42,r43` into `r28,r30,r27,r29`.
The path uses `r27+56c` and native location `7f8`. At the final earlier handoff
N `52730`, `r40=1`, `r41` derives from `r29` and `r42` from `r26`, a plausible
working OEM pointer. Parallel-slot timing and intervening calls matter. A register assignment
at an entry is not a stable callable ABI. The `1f50` span fits the 8 KiB local program
store discussed in the [independent Crusoe report](https://archive.org/download/Transmeta-crusoe-exposed/CrusoeExposed.pdf).
Sections 2 and 8 trace the installed words and indices in the emulator.

### From a fetched x86 byte to a native handler

**Observed.** Three code references at `109ab0,109b20,109b60` contain `17d6c4`.
The next `2000` bytes at that address are 8 × 256 LE32 entries. Let `O` mean
32-bit operand size, `A` mean 32-bit address size and `E` mean a preceding `0f`.
For Boolean values zero or one, the inferred lookup is

```text
cell    = 0x17d6c4 + 0x1000*E + 0x800*O + 0x400*A + 4*opcode
word    = read32(cell)
handler = word & ~7
tag     = word & 7
```

| x86 bytes | O16 A16 | O16 A32 | O32 A16 | O32 A32 | Meaning |
|---|---|---|---|---|---|
| `00` | `fd055` | `fd056` | `fd055` | `fd056` | ADD byte |
| `01` | `fd085` | `fd086` | `fd0d5` | `fd0d6` | ADD word or dword |
| `0f` | `10a1d4` | `10a1d4` | `10a1d4` | `10a1d4` | Escape |
| `66` | `10a68c` | `10a68c` | `10a0c4` | `10a0c4` | Operand prefix |
| `67` | `10a424` | `10a09c` | `10a424` | `10a09c` | Address prefix |
| `90` | `10b570` | `10b570` | `10b570` | `10b570` | NOP / common continuation |
| `b8` | `109750` | `109750` | `109778` | `109778` | Immediate to AX or EAX |
| `c3` | `f9790` | `f9790` | `f97b0` | `f97b0` | Near return |
| `0f 31` | `f9500` | `f9500` | `f9500` | `f9500` | RDTSC |
| `0f a2` | `f7ce8` | `f7ce8` | `f7ce8` | `f7ce8` | CPUID |

These are **raw words**. For example `10a68c` targets `10a688`. That prefix path adds
`800` at `10a698`. The `67` path adds `400` at `10a430`, and `0f` adds `1000` at
`10a1d0`. All three return to `109cc8`. These independently recover the strides.
The fetch loop around `10b5b0–10b600` and prefix loop at `109cd0–109d18` combine a
fetched byte and a table pointer, test low bits, and prepare an indirect target. The tags
change from 1/5 to 2/6 with address size. Bit 2 occurs on several prefixes and also
ordinary instructions. Their complete semantics remain open. Each extended page has
101 entries pointing to `f5998`, a likely shared exceptional or unsupported path.

**Guest-state evidence.** The eight `b8–bf` immediate MOV dword handlers start at
`109778 + 60*i`, in hexadecimal. At each target `+20` the apparent destination field
is `i`. At `+28` the branch is `800216ae`, targeting `10b570`. The handlers consume
four bytes against two on the other path. This independently supports the native mapping

| Native | Guest or local role in these paths | Confidence |
|---|---|---|
| `r0,r1,r2,r3` | EAX, ECX, EDX, EBX | Strong, MOV and CPUID agree |
| `r4,r5,r6,r7` | ESP, EBP, ESI, EDI | Strong for MOV, unproved across helper calls |
| `r8,r24` | Saved/current and tentative instruction positions | Hypothesis from `10b570` and `10b5c0` |
| `r34` | Byte fetch cursor advanced by instruction length | Strong within the loop |
| `r30,r36` | Selected dispatch page and prefix-adjusted working page | Strong within the loop |
| `r47` | Native stack pointer, distinct from guest ESP | Strong from frame adjustments |
| `r62,r63` | Usually a discarded result and a zero source in the recovered subset | See section 2 for the r62 link spill exception |

These assignments are path-specific. For example `116220` is an initialization context,
and `a6820` allocates a native frame. It would be unsafe to appropriate an apparently
unused register across a callback. The independent report proposes 48 shadowed integer
registers. The image’s diagnostic area includes `%weflags` at `181562`, `%aeflags` at
`181559`, selector and limit names at `181508` and `1814b3`, `%fl_stack_eip` at
`18146d`, `%link` at `1813e4` and `%from` at `1813de`. The strings are evidence
of modeled state. They do not specify a physical register encoding.

### A second decoder, including its groups

The literal at `bca50` selects a second structure. Four `2800`-byte primary pages begin
at `18415c`. Each entry is **40 decimal bytes**, ten little-endian dwords. This time
the mode index is `m = O + 2*A`. Reusing the dispatch page order transposes two cases.

| O, A sizes | Dispatch primary | Descriptor primary | Descriptor extended | Auxiliary base |
|---|---|---|---|---|
| 16,16 | `17d6c4` | `18415c` | `18e15c` | `17b8c4` |
| 32,16 | `17dec4` | `18695c` | `19275c` | `17c040` |
| 16,32 | `17dac4` | `18915c` | `196d5c` | `17c7bc` |
| 32,32 | `17e2c4` | `18b95c` | `19b35c` | `17cf38` |

**Observed.** The first word selects the role of the second. All four modes satisfy

| Kind | Cases | Second word |
|---|---|---|
| 0 | Ordinary, special and empty leaves | Auxiliary pointer or zero |
| 1 | `0f` | Corresponding extended page |
| 2 | `67` | Primary page `m XOR 2` |
| 3 | 17 primary and 7 extended groups | Eight consecutive descriptors, likely ModR/M.reg |
| 4 | `f0` | Zero |
| 5 | `66` | Primary page `m XOR 1` |
| 6,7 | `f3,f2` | Zero |
| 8 | `26,2e,36,3e,64,65` | Segment indices `a–f` |

Each extended page has `2800` bytes of opcodes followed by 24 groups of `140` bytes
each, total stride `4600`. The extended groups are `00,01,71,72,73,ba,c7`.
The first primary group `80` points to `19121c` in mode 0, the final `ff` to
`19261c`. The four modes together account for 2,816 records through `19f95c`.
Prefix edges express table connectivity. Repeated prefixes also encounter runtime
state tests, so blindly toggling the page for every prefix is insufficient.

**Field hypotheses.** In mode zero, `00` has words
`0 17b8c4 8 0 ffff 10040003 0 0 3f 0`. Word `+08` behaves like a class
selector, with `2c` for immediate register MOV, `12` for short conditional jumps,
and `3c` for CPUID. The `40–47` INC series encodes its register at bits 27–25
of `+14`. The `+20` value `3e` for INC against `3f` for ADD is consistent with
an arithmetic flag-write mask that excludes carry for INC. `+18` differs between
ADD, AND and SUB. No complete bitfield definitions are established for these words.

The auxiliary region is heterogeneous. Every mode has 397 distinct non-null leaf
references within a `77c`-byte span. The entries for `b8–bf` point at words
`100–107`, and those for `70–7f` point at `100–10f`. By contrast the CPUID
auxiliary pointer in mode zero is `17ba30`, holding `83014d04 74800003`. The
direct branch target is `a6820`, exactly as in the independent handler at
`f7ce8` with first word `82014d04`. The differing upper bits deserve separate
analysis. Across each mode, 16 pairs have matching direct first-branch targets,
including `cc`, `cf`, `ec–ef`, `fa`, `fb`, `0f 33`, `0f a2` and `0f aa`.
The target of `cf` moves from `97ae0` to `99240` for 32-bit operands.

**Inference.** The first map resembles an interpreter and the second an instruction
analysis or translation frontend. Mixed data and branch templates plus the shared
helpers explain how two paths can agree on difficult operations. The role of the
second map in final code generation still needs a producer-to-consumer trace.

**Cross-release control.** Decompressed public CMS 4.4.0-3, SHA-256
`02252dc83335563c593ff97b9acac0152f0185210804f604defad71cbb44fdf7`, moves
the three bases to `185174,18b288,183334`. All 2,048 low tag values match.
So do **all 2,816 descriptors**, after expressing kinds 1/2/3/5 relative to the
descriptor base and nonzero kind-0 pointers as one plus their offset from the
auxiliary base. Null remains zero. The equal SHA-256 values for each pair of maps are

```text
tags         c2c2b56b22a6df2f969633a9a2ca16fc5840a5dfcb168c2babc7170310ce0dc8
descriptors  b0b3503620fa63429c3b60f37269157fb1dd166cf09886113dea582b0469d6a3
```

The comparison deliberately excludes actual handler addresses and auxiliary contents.
It establishes structural continuity across two releases, without assuming identical
helper implementations or a supported extension interface.

### Worked path through CPUID

`0f a2 → f7ce8 → a6820` reaches register-dependent table selection. The fixed
regions start at `183980` for standard leaves, `1839c0` for `80000000` and
`183a30` for `80860000`. N `a68c0–a6910` bounds the Transmeta range at
`80860007` and also calls `124380` for dynamic values. N `a6928–a6940` loads
the four results into `r0,r3,r1,r2` for EAX, EBX, ECX, EDX. The retained CPUID
report independently gives `04030009,c5` in leaf 2 EBX/ECX, as at `183a54–183a5c`.

Leaves 3–6 at `183a60–183aa0` begin zero. N `a6718` computes that destination and
`a6740` loads `1a8674`. A byte-copy loop at `a6790–a67d0` on one path supplies
the payload’s 64-byte build string, which duplicates the envelope field.
**A change confined to the outer header may therefore leave CPUID unchanged.**
Do not use the displayed banner alone as proof of which image executed.

## 4. What survives of the translation pipeline

The [Transmeta architecture paper, pp. 7–13](https://datasheets.chipdb.org/Transmeta/pdfs/paper_aklaiber_19jan00.pdf#page=9)
describes interpretation, optimization of frequently executed code, reuse of translated
blocks, shadowed register state, gated stores and replay on faults. The following
Sony-specific evidence is consistent with that architecture. It does not yield a
pass order, hot threshold or complete in-memory structure layout.

| Evidence N | What it establishes |
|---|---|
| `b3610 → 17a288` | Diagnostic for `x86simb_initialize` |
| `1166c0 → 17f82c` | Diagnostic for `nuc_initialize` |
| `128330 → 17fe34`, `128340 → 17fe46` | Scheduler atoms and input |
| `13e2f0 → 180edf` | End of a transform named `PDCM`, expansion of the acronym unknown |
| `143ae0 → 180fb4` | Diagnostic coupling virtual time, commit and cycle placement |
| `182250–182634` | 249 pointers to operation names in reverse string storage |
| `183c84–183d14` | 36 pointers to padded reason strings at `17a000–17a264` |

The operation-name indices include `08 ADD`, `0a ADDI`, `20 BR`, `21 BR_UNLK`,
`31 CMIT`, `33 DEAD`, `73 LABEL`, `74 LD`, `78 LDCHK`, `7f LOCK`, `80 MOV`,
`b2 ROLLBK`, `b8 SEGCKR`, `b9 SEGCKW`, `cb ST`, `cf STCHK`, `e2 VTIME`,
`e6 WRCSR` and `f2–f4 XLATE/XLATECHK/XLATECHKI`. The mostly alphabetical order
and entries like `DEAD` and `LABEL` make this a plausible compiler or diagnostics
vocabulary. **Do not feed the indices to a native assembler.** For instance, the
copy loop’s addition uses native opcode `100`.

The reason dictionary includes `02 Self Check Fails`, `05 Store buf full`,
`0a XLATE failed`, `12 Excess SelfReval`, `13 DMA write`, `1b Trial Promoted`,
`1d Sibling Promoted` and `22 Excess Rollbacks`. These support hypotheses about
translation invalidation and multiple versions, without proving how often any occurs.

### Translation cache ownership

Embedded `GC_VERIFY` messages let us recover invariants even before identifying field
offsets. The left addresses below are code literals and the right addresses are strings.

| Code → diagnostic N | Structural inference |
|---|---|
| `ec970 → 17aa6c`, `ec8a0 → 17ab24` | A region named `Attack` has `gtcp` records, accounting for active/free bytes and a zero-size terminal record |
| `eedc0 → 17ae08` | Unassigned blocks must remain on a free list |
| `f0e70 → 17af48`, `f0ef0 → 17afb0`, `f0f48 → 17b00c` | A `Logue` participates in a circular list with a `tc` and has a checked main-loop target and branch opcode |
| `f1750 → 17b238`, `f1818 → 17b284` | A `Tblock` must be reachable from a global block list and a physical-page map |
| `f3600 → 17b64c`, `f34b0 → 17b69c` | A `Tcache` block refers to `Tblock` objects, with reverse membership and self-revalidation checks |

**Working model.** Guest physical page → one or more Tblocks ↔ translation cache
entries ↔ dispatch or link records. A page change can invalidate many entries and links.
The direction and cardinality of every edge still need checking against native loads
and stores. The strongest next experiment is to follow `f1818` backward to its page
index expression and `f3600` to its back-pointer comparisons. Only then assign
structure offsets. A first RISC-V implementation can replace this machinery with
whole-cache invalidation until it has a differential test for each finer-grained policy.

## 5. Native emulation and QEMU

### Gate 1 result, recovered integer and boot-fragment model

**Passed for this explicit subset.** [tm5.py](tm5.py) now executes a native bundle
at a time. [tm5_boot.py](tm5_boot.py) runs independent, bounded entry probes. The
table here reports only the original isolated probes with minimal state.
The later Sony model in sections 2 and 8 executes beyond many of these
boundaries. The `118` integer operation is now identified as XOR.
A whole-system emulator still needs native privilege, device, pipeline
and recovery semantics.

```sh
python3 -B dross/vaio/tm5_boot.py "$VAIO_CMS_EVIDENCE"
python3 -B -m unittest discover -s dross/vaio -p 'test_tm5*.py'
```

Add `--trace` for per-bundle JSON lines on standard error. Standard output
contains deterministic per-probe hashes, operation counts, unique PCs, commit
counts, final raw bundle, stop reason and operands. The test pins the canonical
summary, including every trace hash, to SHA-256
`ef4679873ef76f29eb166ba5c8b3f4506cc743276db9ecc05d33c6ff83795003`.
Across 31 probes the model executed 33,731 bundles, 33,693 modeled commits,
and 28 distinct operation names. Seven probes reached designated exits. The
remaining 24 stopped on a classified unknown. These counts include loops and
negative controls. They do not measure the percentage of the ISA recovered.

| Entry or group | What executed | Remaining boundary |
|---|---|---|
| ROM `03ff0000`, CMS `11add0` | Decoded first bundle | LSU `47` at ROM start and ALU1 `4eb` at CMS start |
| `50ba8` and `51fd8` | Both callers and copy loops. Each copied section and sum matches. Two changed inputs take mismatch arm | Success `506d8` LSU `2c`, failure `506c0` LSU `45` |
| `52240` | Copied all 32 footer bytes and consumed the directory displacement | `52328` accesses unmapped RAM `20000` |
| `52348,52520,525e0` | Decoded three independent envelope headers through `55818` | `55830` writes unmodeled special state |
| `523c0,524b8,52640` and four boot-table code addresses | Loaded vectors or entered bodies independently | LSU `2c` or unmodeled CSR in the fifth slot |
| `52520` with no seeded CSR | Stop before a bank-control read | `52530`, special register 54 |
| `525a0` with simulated prior loader result, then `526f0` separately | Two selector paths and working OEM bits `0/4` | Diagnostic helper `500b8`, handoff LSU `2c` at `52730` |
| `55a28` | All three real magic checks reach `55a98`. Each changed word reaches `55a80` | Explicit stop before next loader step |
| `11add8,116220` | Partial setup and initialization | LSU `47` and ALU `740` at `11ade0,116250` |
| `a6920` | Read CPUID leaf 2 into the four output registers. Matches the machine report exactly | Explicit stop at `a68a8` |

The three header probes produced the following register tuples, in order
`r25` source, `r26` compressed member, `r27` load base, `r28` length and `r32` handoff.

```text
boot       ffff916c  ffff919c  46000    7320   46000
normal     fffc0000  fffc0070  8e000  11c821  11add0
recovery   fff90000  fff90070  8e000  11c821  11add0
```

**Independent arithmetic check.** The normal and recovery payloads share the
compression function at `ae420`. Its schedule iterates 64 times through `ae440`,
then four groups of 20 rounds visit `ae4c0`, `ae518`, `ae580` and `ae5e8`.
The Python and QEMU tests supply the standard five initial words, a padded
single block in numerical word order and space for the schedule. They execute
the captured function, including its return. All five words match SHA-1 for
the empty input, `abc` and the byte sequence 00 through 36 hex.

These computations strongly support 32-bit register XOR for `118` with low
bits 3, including the self-XOR at reset. They also exercise AND-NOT `110`,
rotate left `0a3`, compare `137` and the `ec` loop branch. Integer r58
changes during compression while the return target survives in separate
special register s58. The SHA-1 result establishes a hash primitive only.
It says nothing about encryption or acceptance of a changed image.

**Explicit inputs.** The harness maps code, data and ROM separately, creates fresh
private RAM on every probe, and selects the ROM bank before entry. It seeds stack,
working OEM pointer, callback arguments and a small number of special-register
values. For example the seeded selector reads 6 from class `560` index 54. The
unseeded control stops there. These stand-ins do not switch a physical bus.
The preloaded boot and CMS code came from independent gzip decoding in Python.
The harness never skips an unknown instruction and resumes in the same trace.
Starting a new probe after an unknown is an explicit, independent experiment.

**Supported CPU contract.** The decoder recognizes all four bundle length and
slot forms below. Execution supports the observed forms of add, subtract, AND,
AND-NOT, XOR, OR, rotate left, signed 8-bit and selected long immediates, immediate logical shifts, subtract
and AND flags, selected conditional branches, direct and link transfers, aligned
LE32 loads/stores and explicit special-register cells. A bundle samples prior
registers and flags, including for its branch and memory address. It rejects
competing destinations, missing register values, unsupported encodings, invalid
addresses and unmodeled CSR accesses before publishing state. A step budget
bounds every run. [Tests](test_tm5.py) exercise every implemented family,
including comparisons, aliasing, forwarding, rollback and fault atomicity.

Uncommitted stores forward to reads while remaining invisible in backing RAM.
A commit publishes them and snapshots modeled state. Explicit harness rollback
restores that point and discards pending stores. These are functional reference
rules. They do not establish the TM5800’s precise shadow mask, exception timing,
permission checks, memory ordering, floating point or native replay behavior.

### Independent checksum-loop control

[The native test interpreter](cms_native_trace.py) fetches captured bytes from
F `722cc`, corresponding to N `50678` in the `500a4` fragment. Inputs are
`r40` source, `r41` exclusive end with the expected sum at that address, and
`r42` destination. The model uses a bounded read-only ROM region and a private
byte array for destination RAM. It decodes only the observed bundle forms, operands
and branches. Unsupported operations, ambiguous writes, unsupported commit cases,
out-of-bounds data and excessive steps stop the run. It has no device model.

| PC N | Inferred action |
|---|---|
| `50678` | Clear `r46` |
| `50680` | Load word through old `r40` while advancing `r40` by four |
| `50688` | Compare advanced source with exclusive end |
| `50690` | Add word to `r46` modulo 2³², store through old `r42`, advance `r42`, branch back while below end |
| `506a0` | Read expected sum |
| `506b0` | Compare sum, also produce all ones in `r43` |
| `506b8` | Branch to `506d8` for equal, otherwise fall through to `506c0` |

The real `50690` bundle is `a400a0d0 900baeb7 103aaa04 84472dab`.
Its branch uses prior comparison state, the store uses the old address and the addition
and pointer advance become visible together. Reordering the slots naively as scalar
instructions can silently produce a shifted copy. The interpreter stops *before* either
exit executes. All exercised bundles carry the putative commit bit. The test says
nothing about long speculative runs or recovery from a real native fault.

| Source F | Destination N | Bytes equal | Executed bundles | Sum | Exit | One-bit change in private input |
|---|---|---:|---:|---|---|---|
| `73a6c` | `519c4` | 2,092 | 1,573 | `f99972f4` | `506d8` | `506c0` |
| `7429c` | `521f4` | 20,172 | 15,133 | `e6449ffb` | `506d8` | `506c0` |

This is a **consistency test using the stored sums and exact source bytes**. We have
no independent silicon instruction trace. The model deliberately avoids generalizing
the comparison to cases where signed and unsigned ordering differ. The expected
bundle count is `4 + 3 * (bytes / 4)`. The negative controls change the first byte
in a temporary data buffer. They never alter the source files.

### The next CPU model

Use the [independent report](https://archive.org/download/Transmeta-crusoe-exposed/CrusoeExposed.pdf)
and its [partial disassembler](https://archive.org/download/Transmeta-crusoe-exposed/CrusoeReport-Part2-Disasm.cpp)
as hypotheses. Keep the raw dwords beside every decoded instruction. The known
decoder has unrecognized opcodes and uncertain interpretations of branch-link and
indirect fields. The observed bundle fields support this starting table.

| `(word1 >> 29) & 3` | Bytes | Word order, low address first |
|---|---:|---|
| 0 | 16 | Long literal or BRU, ALU0, ALU1, LSU. Word 1 bit 31 selects BRU |
| 1 | 8 | ALU1, LSU |
| 2 | 8 | ALU1 or long literal, ALU0. The published decoder tests `(op & 187) == 183` in hex |
| 3 | 8 | BRU, ALU0 |

For typical ALU words the proposed fields are `op[28:20], d[19:14], a[13:8]`
and `b[7:2]` or an 8-bit immediate. LSU fields depend on the memory space and
operation. The leaf uses `040` with space field 1 for source and `044` with
field 28 for destination. Those field values alone do not identify a complete
address-space architecture. Direct BRU destinations here use `(word & 7fffff) << 3`.
Do not globally infer a 26-bit virtual address width from a branch field.

**Proposed interpreter boundary.** Make `step_bundle` take immutable pre-state and
a memory interface, then return proposed writes, next PC, commit and fault information.
Keep current and shadow register files, store queue and special state explicit. Test
ordinary, exceptional and replay paths separately. Log PC, raw words, reads, writes,
branch decision, pending stores and committed guest PC. Missing semantics should
produce a structured stop with the exact PC. A guessed zero from an unknown device
can produce a convincing but false successful boot.

| Stage | What to model next | Exit test |
|---|---|---|
| 1. Native functions | Precise slot legality, immediate extension, flags, direct/indirect branches, link/return and spill frames | Reproduce both checksum cases. Then run individual `b8–bf` and `66/67/0f` handlers against known bytes and register deltas |
| 2. Guest state | Segment and privilege checks, CPUID dispatch, helper calling convention, memory-space routing | Reproduce fixed vendor/version leaves and show exactly which values require runtime state |
| 3. Speculation | Shadow masks, commit groups, gated stores, alias checks, rollback, replay, exception and interrupt priority | Inject a synthetic fault before/after a store. No duplicate effects and an exact restart PC |
| 4. Firmware | Independent ROM and native RAM maps, overlays, local stores, bank controls, reset inputs, working OEM/boot data and stop-on-unknown MMIO | Trace the real `52240` path, including both footer inputs and the transfer to `11add0` in isolated runs |
| 5. Whole machine | Native CPU plus TM5800 chipset, guest buses, interrupts, timer, relevant power and reset devices | Compare cold boot, BIOS-visible state, CPUID and PCI traces against retained observations |

The [TM5800 BIOS guide](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf)
and the captured PCI functions `1279:0395/0396/0397` give external constraints. The
combined-ROM window, ALi southbridge and X-Bus, mode EEPROM, DRAM bounds and interrupt
routing still require board models. Firmware-facing I/O, x86 virtual MSRs, LongRun
state, the vendor update mailbox and real native special registers are separate
interfaces. A guest RDMSR result does not establish a native CSR number. Keep all
ROM content read-only and all device effects local to the test model.

### Remaining work beyond the fixture board

- Section 7 describes the running QEMU target. Before adding chaining, preserve a map
  from host faults back to native bundle PCs and the last guest commit point.
  See [QEMU translator internals](https://www.qemu.org/docs/master/devel/tcg.html)
  and [TCG operations](https://www.qemu.org/docs/master/devel/tcg-ops.html).
- Use [QEMU memory regions and address spaces](https://www.qemu.org/docs/master/devel/memory.html)
  for ROM views, RAM, chipset windows and MMIO. Invalidate translated native code
  when firmware relocates a fragment or writes a new translation. CMS’s x86 cache and
  QEMU’s cache of translated native bundles are different layers.
- Defer a full board until firmware traces identify the first necessary peripherals.
  If the immediate objective is an independently generated RV block, direct execution
  in a function harness provides a much smaller validation surface.

## 6. Building a RISC-V frontend

### Gate 2 result, one RV32I hart

**Passed for flat memory with host retirement.** [rv32_frontend.py](rv32_frontend.py)
defines the proposed CMS-facing interface and reference semantics.
[rv32_tm5.py](rv32_tm5.py) emits real native bundle encodings into private code
memory, runs them on the gate 1 CPU and compares every guest exit and complete
architectural state against the reference. This is a new offline interface.
The Sony scheduler has no known public ABI for accepting these objects.

```sh
python3 -B dross/vaio/rv32_tm5.py
python3 -B dross/vaio/rv32_tm5.py --native-trace
python3 -B -m unittest discover -s dross/vaio -p 'test_tm5*.py'
```

The demonstration sums 3 + 2 + 1, stores `06000000` at guest address 64, then
traps on a word load at address 65. It retires 12 instructions, leaves PC at 24
and reports exactly one native store. The CLI also accepts a flat binary loaded
at zero in 64 KiB of zero-filled RAM. A guest trap is a reported exit. A backend
disagreement or budget exhaustion fails the comparison. No host system call
is dispatched on guest ECALL.

| Interface | Contract |
|---|---|
| `State` | Guest bytearray, PC, x0–x31 and retired count. Initial x0 must be zero |
| `decode(u32) → Op` | Base operation, destination, two sources and reconstructed immediate. Unsupported extensions trap |
| `Backend.evaluate(state, op) → Exit` | No guest mutation. Return next PC, optional register result, optional staged store, or raise a guest trap |
| `step(state, backend)` | Fetch with 4-byte alignment, decode, evaluate and publish exactly once. A trap leaves state at the faulting instruction |
| `Program.execute` | Native `r0/r1` hold prior source operands, `r2` guest PC, `r3/r4` temporary results. A fresh instance per microprogram avoids an implicit state ABI |

All 40 RV32I base operations have test cases. The native backend uses integer
bundles for arithmetic, target and address computation, compare flags and
private word transfers. The host interprets flags for guest branches, specializes
register shifts to the current low five bits, checks guest addresses, handles
subword lanes and retires state. FENCE has no outstanding work to order in this
single-hart model. ECALL and EBREAK are exits. There is no hidden fallback to
the reference evaluator when a native bundle fails.

[Tests](test_tm5_rv32.py) compare 1,040 seeded single-instruction cases, exhaust
the B/I/S immediate domains, check J immediate boundaries, exercise algebraic
identities and verify traps, including a load to x0 and misaligned JALR with
overlapping source and destination. Both paths share decoding, address checks
and retirement. Direct encoding and expected-result tests complement the
differential checks. This is not independent hardware conformance evidence.

**Scope.** One little-endian RV32I hart in flat RAM, aligned
32-bit instructions, deterministic misaligned-data traps and no devices. The
[RV32I specification](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv32.html)
is the guest contract. Make illegal instructions, ECALL, EBREAK and memory faults
explicit exits. This target tests translation on a 32-bit native core. Booting the
existing Dross RV64 kernel is a later and substantially larger target.

```text
RV bytes + context -> decode -> reference step -> architectural result or trap
                           |
                           +-> explicit IR -> native bundle scheduler -> native model
                                                           |
                          compare register, PC, memory and trap effects at retirement
```

Keep a guest state of `pc, x[32], pending_trap, context, retired` and a memory
interface with distinct fetch, load and store operations. Enforce `x0 = 0` on read and
discard writes only after computing side effects. Begin with a memory-backed register
array and short-lived native temporaries. Thirty-one writable RISC-V registers plus
guest PC, fault state and temporaries compete with CMS’s implicit register conventions.
The proposed 48 shadowed registers do not constitute 48 free guest registers.

A first independent IR need only express register reads, integer operations, checked
loads, staged stores, conditional exits, traps and retirement with the **source guest PC**.
Serialize memory and branches initially. For each operation record operand widths,
sign extension, source PC, fall-through, possible faults and observable side effects.
The existing operation-name strings supply vocabulary. Recovering an actual internal
IR constructor would require tracking allocations, node fields, producer/consumer
relationships, liveness and the exit-to-state map through the scheduler.

| Existing component | Recommendation |
|---|---|
| Raw boot, OEM initialization, DRAM and power sequencing | Preserve as the board-specific substrate while learning the calling convention |
| x86 prefixes, ModR/M, segmentation, flag dependencies, x87 state, CPUID and BIOS contract | Replace with an explicit guest contract or isolate behind a deliberate x86 compatibility path |
| Checked memory, commits, alias handling, scheduling and block links | Candidates for reuse only after exact semantics and fault behavior are tested |
| `Tblock`/`Tcache` invalidation | Start with a simple independent cache. Key by guest PC, ISA/context and physical source-page generation |
| Phoenix BIOS | Expects x86 execution. A pure RISC-V environment needs its own entry state, memory map, timer and console instead of falling into the BIOS reset vector |

### Differential corpus before native integration

1. **Immediate and aliasing.** `addi x0,x1,1` discards its result. `addi x1,x1,-1`
   wraps at 32 bits. Test shifts by zero and 31 and signed versus unsigned branches.
2. **Control flow.** `jalr x1,0(x1)` uses the old source, clears target bit 0 and
   writes the link only on success. With no compressed extension a taken target
   misaligned by two traps at the branch. An untaken branch does not.
3. **Memory and faults.** `lw x0,0(x1)` must still perform checks and can fault.
   Check little-endian byte lanes, signed/unsigned loads, page ends, a fault after a
   staged store and a replay next to a mock device read. Count the device effect once.
4. **Code changes.** Add [Zifencei](https://docs.riscv.org/reference/isa/v20260120/unpriv/zifencei.html)
   explicitly when introducing translated code reuse. Modify a translated page, execute
   `FENCE.I`, then verify a subsequent fetch on this hart observes the new instruction.
   Test two virtual aliases of one physical page before adding direct block links.
5. **Kernel target.** Audit Dross’s [RV64 paging](../kernel/src/arch/riscv64/paging.rs),
   [interrupts](../kernel/src/arch/riscv64/interrupts.rs) and actual compiled ISA
   requirements. Plan for 64-bit execution and address arithmetic, privilege transitions,
   CSRs, timer/IPI and SBI services, atomics and an [Sv39 MMU](https://docs.riscv.org/reference/isa/v20260120/priv/supervisor.html).
   RV32I success alone cannot boot that kernel.

### Decision point

The differential demonstration now includes a faulting load. A useful next test
would chain multiple guest operations into one native speculation interval
and prove precise replay. In parallel, follow a single existing `b8` descriptor
through native code to identify the first stable output object of the second decoder.
If that object binds every operation to EIP, segment or flag state, maintain an
independent frontend and backend. If a narrow operation interface survives, test it
against the same corpus before considering deeper reuse. Neither experiment requires
a firmware installation or a working full-system emulator.

## 7. Gate 3 result, a native Crusoe system target in QEMU

**Passed for the native fixture board.** The [source patch](tm5-qemu/0001-native-tm5.patch)
adds `tm5-softmmu`, a QOM CPU and a `tm5-test` machine. Upstream is
[QEMU 11.1.0](https://download.qemu.org/qemu-11.1.0.tar.xz), tag commit
`84f07211cc5b4fc6a371559bf8a5de4fb068e648`, release archive SHA-256
`6ee1d1a61f68212476b27108c26da5f449dc09b626d42f8279ba0dc2e08fa858`.
The [build script](tm5-qemu/build.sh) checks the archive before extraction.
It builds `qemu-system-tm5` and `qemu-system-i386`, runs
[the differential suite](tm5-qemu/compare.py), and, with the evidence directory
set, runs the [upstream x86](tm5-qemu/boot_sony.py) and
[native TM5](tm5-qemu/boot_tm5.py) Phoenix boot tests.
The release sources, build and temporary fixtures stay under `target/vaio-tm5-qemu`.

```sh
export VAIO_CMS_EVIDENCE=/Users/fairfieldt/dev/dross/results/vaio-cms-software-20261213
JOBS=20 dross/vaio/tm5-qemu/build.sh
qemu=target/vaio-tm5-qemu/qemu-11.1.0/build/qemu-system-tm5
"$qemu" -machine help
python3 -B dross/vaio/tm5-qemu/compare.py "$qemu" --evidence "$VAIO_CMS_EVIDENCE"
```

Verified from a fresh extraction on macOS arm64 using Clang, Python 3.14.7,
Homebrew GLib 2.90.1, pkg-config and Ninja 1.13.0. The QEMU build creates a
Python environment and may fetch dependencies. Without the evidence directory,
31 generated tests are available. Ten additional real-image tests use the Sony
captures. No CMS binaries are included in the patch.

The translator fetches little-endian native words using QEMU’s instruction
translator API. A translation block covers one 8- or 16-byte bundle, with TCG
constants passed to an independent C helper that validates and executes the slots
transactionally. The C helper publishes the next PC and QEMU dispatches the
next block. All Python interaction is outside the QEMU process. The test runner
launches `-M tm5-test -accel tcg -nodefaults -nographic -kernel FILE` and
compares the JSON result against the Python model. Comparisons include PC,
all initialized registers, flags, bundle and commit counts, pending-store count,
every byte in the declared RAM region, and stop reason.

| Suite | Cases | Observed result |
|---|---:|---|
| Synthetic native | 17 | Arithmetic, parallel slots, old flags, link and return, memory forwarding and rejection of invalid inputs agree |
| Gate 2 RV32I example | 14 | Every native microprogram emitted by the sum and fault demonstration agrees, with the host retaining guest control flow and retirement |
| Stored Sony loops | 4 | Valid inputs reach `506d8`. Changed inputs reach `506c0`. Both implementations run 1,573 or 15,133 bundles with byte-identical copies |
| Stored CMS entry | 1 | Both stop on ALU1 `4eb` at `11add0` before publishing effects |
| Sony SHA-1 | 3 | A native call, 1,173 captured bundles and a return produce the expected 160-bit digest |
| Sony machine | 2 | High and low clock fixtures match across all intervals, guest fetches, port events, LongRun records, state and path digest in section 8 |

**Fixture ABI.** The 296-byte little-endian `TM5T` header holds four magic bytes,
nine u32 fields, one u64 initial-register bitmap, and 62 u32 values for r0–r61.
The fields in order are code base, code length, entry, stop PC, bundle budget, ROM
base, ROM length, RAM base, RAM length. The three byte arrays follow in that order.
Reaching the requested boundary returns process status zero. Bad fixture input
returns 1. Unknown operations, bad memory, and budget stops return 2.

This initial machine limits code addresses and each data view to 2 MiB, uses a
64-entry pending store queue and caps the budget at one million bundles. Registers
and flags are functional state. The helper handles only the supported integer,
link and memory forms. It rejects special registers, including those that the
Python harness can deliberately supply. It does not emulate a real TM5800 reset,
the Sony chipset, store replay on asynchronous faults, floating point, migration
or native debugger support. A bootable Sony board requires independent evidence
for the remaining opaque operations and devices.

## 8. Sony firmware, native x86 interpreter and generated code

**Verified scope.** [tm5_sony.py](tm5_sony.py) and
`qemu-system-tm5 -M vaio-c1msx` execute the recovered native interpreter. Neither backend
decodes x86 opcodes in host code. The real CMS reads the captured BIOS bytes,
selects handlers and executes native atoms, including atoms it constructs at
runtime. The CMS profiles the Phoenix checksum loop, publishes and
executes generated native code, completes the first 38-record chipset
table, links generated exits, switches into and out of protected mode,
programs the PIT, walks a Super I/O table, handles a profiling check,
checksums the top of the BIOS and enters the Phoenix E segment after POST `28`.
It then services the BIOS DRAM probe, moves the CMS reservation,
re-enters N `11add0`, executes the SMBus retries in generated native
code, and resumes again with the BIOS memory-probe bounds. It decompresses
the Phoenix modules, enumerates PCI functions, sends the ISA PnP key,
reads the PCI VGA ROM and probes the two CRTC ports.
The harness provides startup entry points and working RAM. The QEMU
target also drives PCI bus master IDE through the CMS and executes
the boot sectors. Hardware cold reset is a separate open question.

```sh
python3 -B dross/vaio/tm5_sony.py "$VAIO_CMS_EVIDENCE" \
    --vga-rom "$(dirname "$qemu")/../pc-bios/vgabios-stdvga.bin"
python3 -B dross/vaio/tm5-qemu/compare.py "$qemu" --evidence "$VAIO_CMS_EVIDENCE"
```

The second command creates the 2 MiB image in a temporary build directory from
banks 0, 1, 2 and the system ROM in that order. It launches
`-M vaio-c1msx -accel tcg -nodefaults -nographic -bios FILE`. QEMU checks SHA-256
`17b19a5ec90c75675c1a6fa3cf39b91c160acf1fd1ee91c20a010227b5d85a73`,
inflates the boot and normal gzip members in C, and rejects a changed input. The test
checks every reported BIOS read and port transaction, the SHA-256 over little-endian
`pc, next_pc, raw words` for every successful bundle, the live register file,
saved guest registers and flags, one profile byte, the first block and two
instruction records, the size classes, the first allocated object and page
trailer, six intermediate records, emitted native code, a page pointer, a
two-way lookup row, counts and termination reason. A `publish` line names
the native issuer and line address. Each `native` line gives the current
and next PC of a bundle in a published heap page.
Use `--trace` on the first command for complete native JSON lines. Each `fetch`
record has native PC, guest physical address, byte count and little-endian value.
An unsupported operation returns status 2 from QEMU. The differential test requires
the same controlled stop in both models.

### Native entries and discontinuities

The counts below use the original four-page test pool. The normal run
now sets r26 to `2c4000` and r29 to 64 at step 4. Its extra 60 pages
take 1,500 additional committed bundles before steps 5 through 7. The upper
bound remains `304000`, so initial allocation addresses do not move.
Python regression tests can still select `page_count=4` for exact
comparison with earlier traces.

1. Start at N `11add0` with the inflated code at `8e000`. The native call to
   `11b700` loads 1,002 pairs of words via special-register cells 60 and 61.
   Writes of indices `11000..111ff` and `19000..191e9` to cell 51 install them.
   The resulting 8,016 bytes match `1757e0..177730` exactly. The install ends at
   `11ae10` after 5,030 bundles. The emulator uses `1c0000` as a distinct
   instruction-store alias. For example `8280018b` calls byte offset `c58`,
   whose bytes originate at `176438`. CMS itself names these slots from
   `04000000`, as seen in the address conversion at `11c860`.
2. `seed 0011ae10 001164e0 5030 5030` enters a startup routine that
   reads the image's final byte (zero) and copies the pair from `11ae30`
   into 3,240 eight-byte slots from `1aa830` to `1b0d70` exclusive.
   The model validates every copy before exposing the range as code.
   A later call to `1aca60` really does enter this generated code.
   The template jumps to local `3e8`, then runs through a return at
   local `400`. Treating every call past the gzip member as a missing
   module would misidentify these generated return stubs.
3. `seed 001167e0 000ed300 17999 17999` enters the allocator constructor.
   Its caller at `b3c40` supplies the link. Use stack top `1cc360`, clear
   r25..r31 as placeholders for preserved registers and set flags to 2.
4. `seed 000b3c48 000ed900 52847 31211` enters the page loader with
   r25 = `256318`, r26 = `300000`, r27 = `256324`, r29 = 4. Supply
   four zeroed pages at `300000..304000` and their two bounds at
   `256320` and `256324`. This placement and count are **model inputs**.
   The real physical range depends on the preceding RAM setup. The call
   at `ed910` links the pages into the list at `2563cc` through `ed1e0`.
   The head is `303000`, followed by `302000`, `301000` and `300000`.
   A single page exhausted the list on the code allocation.
5. `seed 000ed940 00129e28 52938 31302` enters the actual optimizer
   initializer called by `b3d20` with r40 = 1. Its `129660` and
   `129dd0` calls build tables and save both `1a89e0..1a91a0` and
   `1a91a0..1a9900` to contiguous backups starting at `1a9900`.
   It sets local 4[89] to `1cca00`, 4[9c] to `1dca00` and bit 16 of
   4[8b], later consumed at `12a090`. These outputs survive the seed.
6. `seed 000b3d30 00125560 105956 80047` enters the LongRun
   constructor called from N `116b58`. The run preserves the installed
   instruction store and OEM data and supplies a fresh stack, r25–30
   placeholders and the native configuration words. The entry is an
   independent startup interval, ordered here for regression tests.
   It does not imply that the optimizer precedes LongRun on silicon.
7. `seed 001258c0 00109b20 109349 82427` starts a fresh
   interpreter context with the installed code. This **does not execute**
   the intervening CMS initialization. The model supplies real-mode x86 reset
   state, empty translation tables, no pending events, selected special and
   local-register values, stack and a working OEM copy from F `7be00`. The
   complete input list is in `reset_interpreter`. Initial register choices
   are anchored by `b36f8`, `b3d68..b4120`, `b5040` and `116340`.
   In particular `b3db0` supplies CR0 `60000010`, `b3dd0` supplies IP
   `fff0`, `b3f10` supplies the hidden base `ffff0000`, and `b40c0`
   loads EDX from `183990` (`543`, consistent with CPUID). The model maps
   the system ROM at `fff80000` and its final 128 KiB at `e0000`. Only the
   specific fetches in the trace constrain those aliases.

### What the guest did

| Guest address | Observed execution |
|---|---|
| `fffffff0` | `ea 6a 55 00 f0` dispatches via N `17da6c` to `f9d80`. Two unaligned word loads resolve the far transfer to `f000:556a`. |
| `f556a` | CLI, read CR0, AND EAX with `7ffaffd1`, write CR0, clear EAX, write CR3, branch to `f515e`. The ModR/M XOR handler at `fd600` produces `11c00003` through `fcf80`. The atom executes via `1c000000` at `10b550`. |
| `f515e` | Shift EDX left 16, load BX with `5168`, branch to `f3613`. |
| `f3613` | BSWAP EBX, set AX to `10`, clear BX. This preserves `6851` in the high half of EBX. |
| `f361b` | CMOS checksum loop. The actual CMS output helper at `8f5d0` writes `90..9e` to port `70`. The input helper at `8ea60` reads the selected bytes from port `71`. BL accumulates the low byte of the sum. |

The port model uses only configuration indices `10..2f` from two matching
windows in `results/vaio-c1msx-unattended-20261212/probe-{1,2}-xp/Cmos.bin`.
Their complete SHA-256 values are
`fa4ec7ae87785057300a815686c61179008bc80c76a5cac22ddfd0f01efe7616` and
`7201f8e8edeff58ed490614ccf5022c9c515a1b0ea5edbf5e6fd10e52e4ce015`.
The configuration bytes sum to `0be6`, equal to the big-endian checksum at
`2e..2f`. Timekeeping, interrupts and the separate mode-bit EEPROM remain open.

**First hot loop.** On the 15th backward branch a counter reaches the threshold
`0f` at N `183b0c`. The real path leaves `f5818` for `f5730`, then
`b6b80 → b68a0 → b5730`. The last routine saves guest GPRs in local slots 0–7.
EAX is `d69f`, EDX is `05430000`, EBX is `685100b4` and EFLAGS is `83`,
consistent with the BIOS instructions and the 15 observed input bytes.
At `b6910`, CMS calls `d8d30` with r40 = 4, r41 = 100 and r42 = 15.
The first interpreter checkpoint at `d8d98` follows 119,570 cumulative bundles
with trace SHA-256
`297c0db3d0946cee73eac4d11fe56db7b470e41b9f94e2a7b01cbf5e55b3bdb8`.

**Model assumptions.** The Sony profile is experimental. It models alignment
and segment checks only for the observed real-mode accesses. It assumes a flat
guest physical mapping, empty translation caches and no asynchronous devices.
It gives synchronization atoms functional effects only, models invalidation
of empty slots, and treats undefined flag bits deterministically. The mapping
of special state, ephemeral upper register bits and cache operations remains
inferred. The models share these assumptions. Agreement catches implementation
drift and enables repeatable tests, but cannot validate those assumptions against
silicon. The generic `tm5-test` machine still rejects the Sony-specific forms.

### The hot path invokes the second decoder

**Observed in both models.** The call to `d8d30` consumes saved CS and IP.
N `d8f90` calls `f3740`. With the count at `242aa0` zero the helper returns
all ones. The compare at `d8f98` uses signed byte immediate `ff` extended to
32 bits. Treating this as 255 would wrongly enter `1248b0`. The observed
path goes through `d9080` to `d8aa0`. At `d8ad0` the guest PC is `f361b`.

N `d8440` uses two end pointers at `19fa90` and `19fa94` to clear two
areas via `b45d0 → b4f30`. The recovered 64-bit clear form is `09c`
with d=28 and x=16. The first area spans `1bd348..1c80b8` (300 × 148 bytes),
the second `1bd078..1bd348` (20 × 36 bytes). Subsequent allocations
advance the pointers by exactly those strides. The native data space and
the model's instruction-store alias at `1c0000` are separate.

N `d8980 → dc3c0` starts a block. The hash lookup at `b24b0` uses
`222a98 + 4 * ((IP >> 12) + linear_address & 7fff)`, with the sum masked
before scaling. On this empty table it misses. N `dcbd0 → d99f0 → bca10`
enters the second decoder. N `bcb08` reads a guest byte, then `bcb18` and
`bcb20` multiply its value by 5 and by 8 respectively. Both opcodes below
use the 16/16 table at `18415c` and the zero-index target at `17a310`,
which leads through the local instruction store to `bcda8`. N `d9af0`
reads the opcode again. N `d9668` fetches the immediate.

| Field in a 148-byte record | N `1bd348` | N `1bd3dc` |
|---|---|---|
| Guest instruction | OR AL,80h | OUT 70h,AL |
| +00 IP, +04 linear, +08 following IP | `361b f361b 361d` | `361d f361d 361f` |
| +24 length | 2 | 2 |
| +30 descriptor flags | `10000040` | `1040` |
| +38 pointer = `18415c + 40 × opcode` | `18433c` | `18654c` |
| +46 opcode byte | `0c` | `e6` |
| +4c sign-extended immediate | `ffffff80` | `70` |
| +7c, +84, +90 links | `1bd3dc 0 1bd3dc` | `0 1bd348 0` |

The 36-byte record at `1bd078` begins with pointers to both instructions
and holds `361b`, `f361b` at +0c, +10. Its +20 word is 2. At N `d87a0`
the cumulative trace is 126,861 bundles, 90,286 commits, no pending stores,
SHA-256 `f1a8a02ef7f94003c1dd17ce4c1c66bc5d3cf13cea70b8ad285e81c98ce5d69d`.
The optimization decoder has **not** issued another port write. Its output
is a pair of linked instruction descriptions, not yet executable code.

**Inferred.** Comparisons `134/137/1b7`, logical tests `124/127/1a7` and
their associated selects and branches use the x86 flag bank. The native
`170/173/1f3` family can update independently in the same bundle. The
interpreter has saved guest flags `83` to slot 21 before repurposing the
live flags. This distinction matters to a future RV32 decoder. Retain
the architectural snapshot across optimizer calls and treat the x86
descriptor fields as inputs to study, not an established general-purpose IR.
The model assumes zero-initialized working RAM for the two arrays, queue,
stack, null-page speculative reads and the flags at local 4[39,49], 5[e4].
Only the observed real-mode linear address, successful checking operations,
and shift counts are covered. Other address modes require independent traces.

### From two guest instructions to six internal records

**Observed with the inputs above.** N `ed300` executes 34,848 bundles and
returns with 40 in `256e28`. Each halfword at `25641c + 2i` holds a size.
Each halfword at `256620 + 8i` equals 4,080 divided by that size, rounded
down. The tests derive all 40 pairs independently by retaining the largest
size with each count for sizes 36, 44, …, 2,044 and then 2,048. The layout
leaves 16 bytes of metadata at the end of each 4 KiB page.

The division loops in `174928` and `174cd0` use a shifted dividend, eight
or 32 coupled `0d7` and `068` pairs and a final `30b0000e`. One pair
shifts the remainder in with the previous high dividend bit, conditionally
subtracts the divisor and shifts the quotient in with the comparison result.
This is a functional model for the observed nonnegative operands. The
`08a`, `860`, `08f` sequence through local 5[08] models only the low
product. Other vector operations, rounding and exceptional inputs remain
uncharacterized.

N `f2120` requests 48 bytes. N `ed030` selects class 2 (52 bytes) and
N `f1f30` constructs a list of 78 cells. After the first allocation,
`303ff0` holds the next free cell `303034`. The final four bytes are
`4d 00 02 01`, consistent with 77 free cells, class 2 and a status byte.
The allocated object contains guest IP `361b` at +04, linear address
`f361b` at +08 and next IP `361f` at +24. Local 4[24] starts at zero
from N `b49e0`. Local 4[31] starts at `b52b0 >> 3` from N `b8f50..b8fb0`.

N `bd048` indexes `17a340` by the word at decoded instruction +28.
N `bd070` sets the indirect link. N `bd080` jumps to local `420`,
which reaches the selected handler via local `430`. Class 3 selects
`c0520`, class 60 selects `bd100`. The first handler calls `d0ee0`.
It constructs `13d00080` and passes it to `14ea60`. The byte OR at
`d1080` must preserve the upper bits of its in-place destination.
Clearing those bits instead changes the operation to `13c00080` and
loses the immediate `ffffff80` in the emitted record. N `14ea60` calls
`14ed10` for a new 76-byte entry and then `14ee10`, whose lookup at
`1819f4 + 2 × 39` yields `84`. This is a *different* representation
from the 148-byte decoder records. N `14ed10` uses the cursor at `1a4018`
and limit at `182188`, spanning `2101c0..2199c0` (512 entries).

| N at checkpoint `c9600` | +00 word | +08 next | +14 value | +1c value |
|---|---|---|---|---|
| `21033c` | `00310031` | `2101c0` | 0 | 0 |
| `2101c0` | `18840084` | `21020c` | `ffffff80` | `ffffff80` |
| `21020c` | `300a000a` | `210258` | `361d` | `361d` |
| `210258` | `10080008` | `2102a4` | `70` | `70` |
| `2102a4` | `00200020` | `2102f0` | 0 | `11e88` |
| `2102f0` | `00200020` | 0 | 0 | `16a2e` |

The final allocated entry precedes the earlier five in list order.
N `14d620` changes the insertion point before the call to `14e7c0`.
The checkpoint has 129,457 bundles, 92,882 commits and trace SHA-256
`a292a01dcac3711e74f293c00e8b85e4da7dde51fcd483499559d50bc43c9d45`.
These are intermediate records. The handlers have yet to run generated
code or produce any additional RTC transactions at this checkpoint.

**Implication for RISC-V.** The first record uses x86 operand-size and flag
information to select an internal operation. The next records carry the
faulting guest IP, immediate port and two possible code references. Before
reusing the record builder, establish how the scheduler consumes those
fields, including its exception and restart obligations. The allocation
contract is separable from that ISA-specific work.

### The first translation executes

**Observed in both emulators.** After the interpreter's fifteenth loop,
the recovered normal CMS processes the records above, runs the scheduler
around N `1281d0 → 1437b0` and emits the following little-endian words.
N `303000+14` points to `302000`. Neither the native backend nor the board
contains this block as input. Both receive it through native stores.

| Native PC | Words | Effect in the trace |
|---|---|---|
| `302000` | `0000361d 18323f00 101a3f70 83b00600` | Set r8 to the guest IP of OUT and r40 to port 70 |
| `302010` | `83011e88 73d00080` | OR AL with 80, update x86 flags and call N `8f440` with link `302018` |
| `302018` | `81016a2e 74b00000` | Transfer to exit N `b5170`, then N `b5360` with r41 = 24 hex |

The call target word `83011e88` also occurs at N `17bf80`, `17c6fc`,
`17ce78` and `17d5f4`. The helper performs the real byte OUT at N
`8f5d0`. This selects CMOS index `1f` with value `9f` on port `70`.
Local `530` returns to the translator's last bundle. N `b5380` reads
special register 59, clears it and calls `b1750`. That routine recovers
the block at `303000` using the address of the branch at `302018`.
N `b53a0` adds `24` to this block pointer. N `b53b0` reads the guest
resume IP `361f` from there. The next guest byte fetched is `86` at
`f361f`. The input helper reads CMOS byte `47` from index `1f`.
The BIOS accumulates BL = `fb`, consistent with `b4 + 47`. The next
backward branch finds and executes the same translation again.

**Evidence for the lookup structures.**

* N `b3c10..b3c30` writes `8000` to `25633c`. The model seeds this
  value and the 32 KiB zeroed array cleared by `ed948..ed950`. The
  lookup at `d2f30` uses `base + ((native_pc >> 1) & 7ffc)`, compares
  page numbers, and calls `e74b0` on a miss. The metadata at `302fec`
  starts with the size 4 in eight-byte units followed by the three-byte
  pointer `303000 >> 2`. The helper at `b1848` reverses this packing.
* N `cccd0` reads a guest-page pointer from `[25626c] + 4 × page`.
  The fixture places this array at `260000`, a second page array at
  `284000` and a byte flag array at `27c000`, sized for the observed
  112 MiB visible RAM. N `f12a8` creates a 64-byte cell at `301000` for
  page `f3`. The pointer at `2603cc` then refers to this cell. A
  member of the cell points back to `303000`. N `ccdb8` requires bit
  3 of the page flags. The ROM-page fixture supplies this bit. Other
  bits remain unknown. Bit 5 invokes the invalidation path at `ce728`.
* N `b6a78` calls local `c60`. It reads a bucket from
  `222a98 + 4 × (((IP >> 12) + linear) & 7fff)`. A match requires
  the guest IP, linear address, limit and context values to agree.
  This returns r61 = `303000`. N `b6a90` reads the code pointer and
  branches to local `b80`, then local `c40` jumps to `302000`.
* On the next iteration local `ac0` selects between two slots,
  `161b0` and `161a0`, using a low counter bit and two IP comparisons.
  Local `b30..b60` stores four words `302000 f361b 1 ffff` and
  records IP `361b` in a paired array at `5868`. The same code also
  updates the tag and pointer special registers. The model uses a
  deterministic counter, one tick per interpreter bundle, and keys tag
  writes by the IP in special register 35. Physical replacement policy,
  alias handling and timing remain unknown.

**Inferences and test limits.** LSU `024` at `e8410/e8420` touches each
32-byte half of an aligned 64-byte range after a fence. The functional
model copies committed bytes to instruction storage there and refuses
unpublished fetches. Republishing a modified line replaces its executable
copy. QEMU updates only the native instruction MemoryRegion and invalidates
cached translations when committed bytes change.
No hardware cache-line size is assumed. The direct branches with bit 24
set record their own PC in register 59, consistent with the CMS string
`%from` and the exit lookup. This detail matters even when the link
register is unused. The local entry at `c40` uses the indirect variant.
Local 4[4c] is clear as at `b6194`. The two scratch values 4[6f,70]
are modeled as zero for the optional match at `14d7f0`. The tag test
at `ce5c0` models the initial miss only.

ALU1 `740ec08f` at N `e8670` takes input `7f8`. The backing mechanism
remains unknown. This differs from the native space 6 LSU reads below.
Both selector fixtures reach local `b70` after the first generated
execution. The default reaches 137,231 bundles, 100,136 commits,
SHA-256 `1dc40de80aa4d59c4631aebfd3f0a182c01810738f27c3c843577e7c196623ca`.
The alternate takes six extra committed bundles with identical generated
code and port sequence. See `test_first_translation` for both results.

**RISC-V implication.** The native publication and lookup functions
consume metadata about page ownership, the PC at each guest-visible
exit, register state, and the code pointer. A different decoder must
specify these fields even if it bypasses the x86 flag machinery. A
minimal RV32 emitter should first give its generated block a known
native exit and explicit guest PC, and check that the metadata maps the
exit PC back to its owner. The observed x86 segment limit and context
checks are specific to this dispatch path.

### Second generated translation and early PCI transactions

**Observed under the same seeds.** The first translation runs 15 times.
Phoenix ends its CMOS sum with a second translation for G `f361f`,
`XCHG AL, AH` followed by `IN AL,71h`. This reuses a line at N
`302020` that was published with the first translation. N `302020`
sets r8 to `3621`, N `302030` branches to `8e858` with the byte
exchange and port number in the bundle, and N `302040` exits at
`b5170`. CMOS inputs are offsets `10..2d` followed by `2f`.
The low sum is `e6`, matching the byte read back. Phoenix takes
the success branch at G `f3635` to `f364d` and continues through
`f5168` and `f6e66` to PCI setup. The test pins the 40 generated
bytes, both dispatch counts, all CMOS reads and the PCI transactions.

**Inferred PCI mechanism.** N `a26b0..a26c0` maintains the CF8 selector
at `2220a0`, masked with `80fffffc`. For type 0 cycles, native local
space 6 index `13` contains `a0` for reads or `b0` for writes, ORed
with a byte-enable nibble. Index `0b` holds a one-hot device select
above bit 10 with function and aligned offset below. For example,
`10000080` means device 17, function 0, offset `80`. Index `1b` at
N `a48e8` reads and at N `a4ad0` writes enabled data lanes. Unknown
devices, offsets, selectors and transaction types stop before any
device effect. The observed synchronization at N `a4840` orders
this operation with speculative stack stores still pending.

The M7101 PMU fixture starts registers `80,d1,e0..e3` at zero. The
firmware writes `80=00 e1=80 e0=00 e3=80 e2=40 d1=06`. The resulting
bases `8000` and `8040` and byte `d1` agree with the later XP
captures at PCI record offset `c68`. Offset `80` is `76` at XP.
The captures establish runtime values only. See
`test_second_translation_and_pmu_setup` for the 168,751-bundle
checkpoint before N `109c10` and its independent trace digest.

The next guest instruction uses the CS override prefix. N `109c10`
sets a dispatch address with ALU1 class `5f8`. Branch `00400000`
at `109c40` reaches N `10aed0` while preserving the link. In the
observed case dynamic atom `1c002100` with descriptor `04304000`
checks a byte at the r33 offset against the CS limit in special
register 25 before the paired guest load. Other segments, faults,
privilege checks and paging require separate evidence.

### The compiler handles CS-relative data and an indirect branch

G `f500f..f5119` is a 38-entry array of seven-byte records. The two
little-endian 16-bit handler offsets are followed by register, value
and mask bytes. G `f51ad` walks the array using BP. Handler pair
`6e66/6e69` accesses the ALi PMU, and `606d/6073` uses the bridge
device number at G `f7fa6` (7). Both implementations restrict PCI
operations to the known records and the preceding PMU setup. The
guest computes and writes the values, including an intermediate
`7c=90` followed by `7c=31` on the bridge. The backing register
defaults for the bridge are from QEMU's PIIX fixture. Silicon reset
values and most device effects remain unverified.

**Observed.** N `302048..302118` is 17 bundles for G `f51bc`.
Its SHA-256 is `5dcd073952490d84563f4788e4376a4a4ce8c056fbe4181d8c12c03fadc50fd8`.
The code reads three operands with LSU `140`. On the first run they
are byte `ff` at G `f5077`, word `6073` at G `f5073` and byte
`00` at G `f5076`. These match the mask, write target and value
for the 15th entry. The emitted instructions compute the masked byte,
set BX to `51d3`, and load IP from the write target. N `302100`
records the exit PC for the indirect branch. N `302110` then jumps
to `b51d0`. The interpreter fetches G `f6073` and the bridge write
sets `45=00`. The first 15 entries are checked against independently
computed masked writes in `test_translated_cs_table_read`.

**Model choices.** The CMS emitter explicitly constructs `deadbabe`
at N `143f00`. It appears in otherwise unused literal slots of the
generated code. The emulator accepts this padding only in published
native code. The N `302060/302070` pair checks the identity-mapped
ROM page `f5`. Page flags use the same bit 3 for the entire low ROM
alias. The segment checks cover the observed offsets within CS only.
N `140630` reads a word at `24c214 + 16 × ffff` just before a
branch on a descriptor flag skips the consumer. Replacing the zero
fixture at `34c204` by `abcdef01` gave the same third block hash,
same PMU/bridge result and same 201,592 interpreter-phase bundles
through N `dce58`. This is evidence for a discarded speculative
load, with no implication for arbitrary memory faults.

In the original four-page run before the LongRun interval was added,
the next allocation ran out of
pages. Both emulators reach the non-null assertion at N `ea5a0`
after 364,674 bundles, 266,450 commits and path SHA-256
`ee73b7c7d89d6300c56697fcbdbe9f2b116c49b3d65404a39734f248e34b86d8`.

### Chaining live native translations

With 64 fixture pages the guest reaches G `f51d8` after all 38 table
entries. Both engines agree at 475,389 bundles, 328,338 commits, path
`5fbd341f006d543ee657db00509a074398d3db1e5e1d2c38072859aebc9a06b5`.
For each record `test_patched_native_chaining_and_all_pci_records`
derives the expected write from the handler, prior value and mask.
The skipped second table at `f5119` follows a literal zero at
G `f518d` and the conditional branch at G `f5192`.

* N `302118..3021a0` implements the advance by seven and comparison
  against SP, then reads the new register and indirect read target.
  It executes 24 times. Twenty-three take the exit at `302198`
  and the last one leaves through `302140` with BP = `5119`.
* N `3021a0..302200` spans the jump from G `f6e69` to G `f7110`,
  validating two ROM pages. It constructs the CF8 selector and calls
  N `99490` four times. The `13a` partial write to BX must keep
  the high half containing return offset `518a`.
* N `b8e30` changes the comparison literal at `3020a0` from 1 to
  `6e69`. N `b15b0` changes the exit word at `302100` from
  `a9016a3a` to `a9060434`. Its target field now decodes as
  `60434 × 8 = 3021a0`. Both stores pair with ALU1 `7c000003`,
  followed by republication of the containing line. The third block
  exits indirectly 22 times and directly to the fifth block twice.
  Its new SHA-256 is `14051c720017ce60cf55d336a44bf6ae4c3415bdb7bf6af7c8b1b5f857920a48`.

The model treats this `7c0` pair as a committed store to published
code. Other ordering, concurrency and cache effects are unknown.
N `ee438` stores a packed 24-bit pointer, the low three lanes of
the word at `30308c`, via LSU `05c`. N `ee450..ee458` reads the
field, multiplies it by four and checks the pointer against r40.
This gives a local check on both the packing and the width.

### The first protected-mode interval and POST

At N `d1940` the seeded native run has executed **797,430 bundles**
with 500,713 commits. The path hash at this checkpoint is
`aebaf5d138a2665cd62110b3c7ee48d3269ed91ddf624307d3bc8e254c17a5e2`.
`test_phoenix_protected_mode_and_post` checks the following sequence.

* N `b3ed0..b40b0` provides evidence for selector bank
  `460[16..21]` (ES, CS, SS, DS, FS, GS), limits in `460[24..29]`
  and access words in `4e0[16..21]`. The fixture supplies the reset
  values. G `f570d` executes `2e 0f 01 14` (LGDT with CS override)
  on G `f5754`. N `f9650` and `f9660` write base `f573c` to
  `4e0[30]` and limit `17` to `460[30]` respectively.
* G `f5716` sets PE. N `93b10` changes local bank 5 index `23`
  from `60000010` to `60000011`. DS, ES, FS and GS take selector 8
  in order. G `f5728` clears PE and G `f572b` reloads CS via a far
  jump. The four data selectors return to zero. Their cached limits
  remain `ffffffff`. CS and SS retain `ffff`.
* **Correction.** The earlier model reported selector 8 but entered
  the real-mode load path even with PE set. This left DS unable to
  address the BIOS memory test. N `f8d10..f8d28` reads bit 1 of
  `460[33]` to choose between a simple selector load and a call to
  `a5960`. The model now derives that read bit from CR0.PE for this
  path. N `a5970..a5990` executes ALUs `510/500`, LSU `078`,
  then ALU `538`. The model enforces selector 8, checks GDTR bounds
  and reads G `f5744` and `f5748`. It accepts exactly the captured
  present, writable, flat data descriptor `008f93000000ffff`.
  The corresponding ES/FS/GS sequences perform independent reads.
  This is evidence for the sequence as a whole. Precise division of
  checks between these atoms, other descriptor types, privilege faults
  and the behavior of bit 1 during virtual 8086 operation remain open.
* G `f569a` emits POST bytes `c3 c2 02 c8 c9 24 04` on port 80.
  N `302258..302337` contains a generated dispatch for G `f5333`.
  Its conditional exits `eb016a2e` and `eb016a2f` depend on guest
  ZF. The former falls through five times before the checkpoint.
* Starting at G `f5cab`, Phoenix uses CPUID leaf 1 and scans nine-byte
  records from G `f593e`. Family/model/stepping `0543` selects the
  entry at `f5959`. The byte at offset 3 is `97`. G `f5a7e`
  executes CS:XLAT, which updates **only AL** via N `fc130`.
  Preserving AH here is independently observable. The BIOS writes
  `97` back to CMOS byte `34` in both the CMS and upstream i386 runs.
  Zero-extending the byte load produces an incorrect write of zero
  without changing the path hash.

CMOS bytes `10..7f` agree in the two XP captures under
`results/vaio-c1msx-unattended-20261212/probe-{1,2}-xp/Cmos.bin`.
Guest writes update the local CMOS image. RTC status D = `80`,
the i8042 status read of `18` at port 64 and PM1 control high byte
zero at `8005` are QEMU reset assumptions. The XP status-D snapshot
is `8d`. No clock or keyboard traffic is inferred from these samples.

### ISA setup, host bridge and regenerated code

The checkpoint immediately before N `302998` executes has 1,705,162
bundles, 1,247,494 commits and path SHA-256
`242dba9f1d749701c3ac80ec9675b56543ac2510547efe4152e8b351e40e2ebf`.
The POST bytes after `04` are `06 18 07 08 c4 11`.
`test_isa_setup_and_recompiled_exit` checks the following effects.

* G `f388c` and adjacent code write the DMA reset and video mode ports.
  The model records those writes and ELCR writes. It has no active DMA,
  IRQ delivery or display. RTC B and C start at 2 and 0.
  G `f3853..f3889` programs channels 0 and 2 with zero (65,536)
  and channel 1 with byte `12` from G `f7fe7`. The port 61 sequence
  is write `fd`, read `31`, write `30`. As in QEMU's PC speaker
  model, reads report the gate, data and alternating refresh bit.
  The fixture assumes high mode-3 output before reload and no elapsed ticks.
* N `a1e28..a1ef8` initializes the host bridge profile at `221da0`.
  The XP PCI capture supports IDs `1279:0395/0396/0397` on functions
  0–2. The interpreter starts with this profile, command 6 and register
  `59` = `0f` on function 0. Its selection during cold boot is open.
  N `a4730` consumes the low fragment of an unaligned LSU `050` read.
  The first guest write at G `f42fb` clears mask `70`, leaving `0f`.
* N `a8100` unpacks 16 nibbles from local bank 6 slots `31/39`.
  Both are cleared by N `11cbd0/11cbe0` on the installation path.
  The ranges at N `179c84` include 16 KiB intervals from `c0000`
  to `f0000`, the F segment and `80000..9ffff`. The page flag bytes
  at N `27c080` are 96 zeroes and 32 eights. The fixture uses pointers
  `219bd0` and `221bc8` in local bank 5 slots `ab/ac` from N
  `11cc50/11cc80`. OEM+`d4` specifies 128 MiB. For the N
  `a1a80..a1b10` descriptors at `2220b8` and local bank 4 slot
  `23`, assume a 16 MiB CMS reservation.
* G `f44d4/f44f6` use the Super I/O port at G `f8113`. G `f35cc`
  begins with command `2e` and 15 indexed records. The test derives
  the expected OUTs and read/modify/write cycles directly from these
  bytes. Data reads return `ff` as on the upstream i386 fixture.
  This provides no evidence of the actual peripheral's reset state.
* The generated byte operation at N `302818` must preserve the high
  part of r18. Clearing it changes the branch at N `302838`, missing
  the compare at G `f5c0c` and skipping table entries. N `3027e0`
  executes 17 times. CMS replaces the indirect exit at N `302718`
  for G `f585d` with a path to N `302998`. Atom `578026a3` at
  N `1c0ab0` removes the matching translation tag. The model treats
  `578025ff` at N `eb0f0` as synchronization on this path only.

### Profiling check, cache scan and BIOS checksum

The next checkpoint is N `a3ff0`, at 2,443,970 bundles.
The path hash is
`9c1b1913115dd0559d1ceb2b748c8b8b4380aeef9e01a6e4308a7bdb2cbf0010`.
Python and QEMU agree on events and final state.
`test_phoenix_checksum_and_far_jump` compares every byte consumed by
the checksum routine with the independently reconstructed bank data.

* The installed lookup decrements local bank 5 slot `65` at
  N `1c08b8..1c0930`. The lookup's signed select puts one in r29.
  The exact bundle at N `1c0940` includes `0235dd00`, a check
  with reason 23 decimal. The model rolls back the register, flag,
  link and counter changes since the commit at N `1c08b0`. It
  rejects a pending store here. The trace records the checked PC,
  resume PC, dispatcher and reason.
* **Inferred entry protocol.** The harness supplies reason 23 in r48,
  IRAM addresses `040008b8` and `04000940` in `4e0[59/56]`, and
  starts the actual dispatcher at N `11a8a0`. N `b5050` provides
  the IRAM base evidence. N `116380..116410` and `116598` supply a
  matching vector-base fixture in `4e0[48]` and local bank 5 slot
  `a4`. Slots `7e/82`, diagnostic mask at `222a08` and the
  unused fault metadata read from bank 6 slot 8 start at zero.
  The low-level vector preceding the dispatcher is unverified.
  Atom `44000000` is treated as ordering only on this path.
* The firmware itself indexes `183d5c + 23*4` and branches through
  the link to N `bc1b0`. The code at N `bc230` saves the originating
  generated PC `302708` from `460[59]`. N `ba748..ba780` reloads
  slot `65` from the image word `183bd4`, decimal 4,000. CMS
  inspects the generated block and resumes the guest. The checkpoint
  counter is 3,997. The handler is consistent with translation sampling.
* POST `0e 0c` precedes G `f4560` (WBINVD). N `127f80..128040`
  saves `4e0[49]` = 3 and bank 6 slot `59` = `fc` (set at
  N `11b758`), writes 0 and `dc`, scans 4,096 even indices from
  `4000` through `5ffe` via slots `92/b2`, then restores both.
  The functional model returns clean tags. It has no dirty cache lines
  and cannot test the writeback arm. The separate `0814` read at N
  `128068` uses the same clear-bit fixture as N `129b60`.
* After POST `16`, G `f3d55..f3d7f` sums bytes from the segment
  specified by the word at G `f7f4d` up to the wrap to zero.
  This is the entire range `f2c30..fffff`, 54,224 bytes. N `101ec0`
  interprets 29 LODSDs, N `302c08` loads another 31 dwords and
  N `302cd8` loads the remaining 13,496. The three loops read each
  dword exactly once in order. Generated `172` decrements CX and
  sets native flags while retaining the outer loop count in ECX.
  The low checksum byte is zero. POST `17 28` follows, then the far
  jump at G `f2c82` changes CS to `e002`. N `10b5b0` fetches
  opcode `8e` at G `e0020`, also observed in the i386 trace.

### The host bridge and LongRun inputs

**Observed.** G `e0030` compares BP with `0395`. Phoenix takes the
Transmeta path. It accesses function 1 register `40` and writes
`0404` at G `e0055`. CMS processes the update through N `a3950`,
then calls `122e80` from `a34e8..a34f8`. The model seeds the bridge
from the paths at N `112f18..113180`, `116a38` and `a1ac0..a1b00`.
In particular OEM+20a gives latency `20`. The fixture takes PCI
quiescence to occur synchronously when bank 6 slot `3b` bit 25
is asserted. N `aa258..aa348` reads `460[8]` bit 27. Bit 14 high,
slot `67` bit 10 high and the exact initial command/status bits
are model inputs. Bus arbitration and DMA are outside this test.

**Clock fixtures.** These are post-setup values for the seeded
interpreter. They are in native address order `045c:047c:049c[:04bc]`.
Pass one string to Python as `--native-config WORDS`, or to QEMU as
`-M vaio-c1msx,native-config=WORDS`. Both accept exactly eight hex
digits per word. Neither tuple has been read directly from the machine.

| State | Native words | PCI function 0 FC..FF | CMS r41, r42, r43, r44 at N `120640` |
|---|---|---|---|
| High, default | `40190188:000e0000:04381ad6` | `63 03 78 1a` | 2600, 1300, 1300, 8 |
| Low | `40190188:001d0000:02180b5e` | `63 03 34 0b` | 1100, 950, 950, 4 |

* `results/vaio-cms-software-20261213/transmeta-observe-20261213.txt`
  gives the first PCI value and CPUID `80860007` EAX/EBX = 867/1300.
  `results/vaio-c1msx-unattended-20261212/probe-1-xp/Pci.bin` at
  file offset `104` hex gives the second PCI value. The independent
  `results/vaio-c1msx-desktop-20261212/desktop-1-kernel.log` line 11
  lists five operating points from 367 MHz at 950 mV through 867 MHz
  at 1300 mV. The XP PCI bytes alone do not measure voltage.
* N `a42b8..a4370` formats the nominal frequency and clock fields.
  PCI FE agrees with `049c[22:19]` in its high nibble and
  `049c[26:23]` in its low nibble. PCI FF agrees with
  `049c[12:8]`. The fixture assumes `049c[7:3]` also holds
  the multiplier, `049c[2:1]` = 3 and `045c[19:17]` = 4.
  N `122fe0..1230a8` indexes the four 32-bit values 90, 180,
  200 and 100 at `183ab0` and multiplies by 26 or 11. Dividing
  by three and rounding gives the measured MHz.
* N `122f70..122fb0` uses a cached index in `1a0c64` into the
  OEM voltage table. The constructor performs the search at N
  `125ff0..126210`. Code 14 selects index 16, code 29 selects 2.
  The corresponding magnitudes 52 and 38 scale by 1000 divided
  by OEM+5bc (40). The alternate N `123110` path scans the table
  directly. `test_native_clock_table` executes both for both profiles,
  including the full product of mV and `66666667` at N `120758`.
* The emulators log native dword reads at N `122f18`, `122f20`,
  `11cd18`, `122fe0`, `1206a8` and `121908` and the change to
  `047c` bit 3 at N `122dd0`. These observations show why a
  single resident snapshot cannot establish cold-reset inputs.

### LongRun table construction

N `125560..1258c0` runs for 3,393 bundles and 2,380 commits in the
high profile or 3,254 and 2,241 in the low profile. The interval
includes the out-of-line body starting at `125930` and local calls
into the installed instruction store. Both profiles construct the
same five 208-byte records at `222260 + d0*i`. The count at
`219bcc` is five. The SHA-256 of those 1,040 bytes **at constructor
exit** is `389c8a704e0be13486afd7b61e66473a2cf7218eedcdcc1907745abab5773a96`.
The BIOS-triggered DRAM update later modifies those records.

| i | +bc u16 MHz | +be u16 MHz × 3 before rounding | +a8 u32 mV | +c1 u8 performance % | +c2 u8 OEM voltage index |
|---:|---:|---:|---:|---:|---:|
| 0 | 867 | 2600 | 1300 | 100 | 16 |
| 1 | 800 | 2400 | 1250 | 86 | 14 |
| 2 | 667 | 2000 | 1200 | 60 | 12 |
| 3 | 533 | 1600 | 1100 | 33 | 8 |
| 4 | 367 | 1100 | 950 | 0 | 2 |

* N `125930` scans the set bits in OEM+5c4, `00015104`, to
  write indices 16, 14, 12, 8, 2. The second mask at OEM+5c8,
  `00144420`, selects 26, 24, 20, 16 and 11. At N `125b28`
  each is multiplied by 100 from the table at `1a0ca0`. N
  `125b80` and `125be8` use high product words to implement
  division by 3 and 100. The native path rounds the MHz field.
  N `1266b0` computes mV. The observed MHz, mV and performance
  values all agree with the independent desktop kernel log.
* **Inferred.** The first ten bytes hold the extended-precision
  ratio of the largest multiplier to the current one. The two
  `3a8` atoms at N `1265d8/e0` convert integers to extended
  values. N `126600` uses `328`, interpreted as division, then
  `094` stores the significand and exponent separately. The
  first record encodes 1.0, the last 26/11. The inactive path
  at `1258a0` stores the 1.0 constant loaded from `17fc10`.
  Python uses exact integer division with ties to even. QEMU
  uses SoftFloat. Agreement tests this interpretation, with
  no independent silicon readout of the extended values yet.
* N `125fe0` sets bit 13 of `047c` and inserts the low five
  bits of OEM+5be into bits 21–25. The high fixture becomes
  `00ae2000` before the interpreter changes it to `00ae2008`.
  The next startup call at `1258c0` goes to `124fa0` for an
  additional clock transition. Section 2 traverses this call in
  the standalone cold run. The QEMU disk test still seeds across it.
  N `125098` reads aligned dword `04bc` in native space 6,
  between the reads of `045c` and `047c` at N `125070/1250a0`.
  Preserve this fourth word and the contemporaneous CPUID
  `80860007` and PCI FC..FF in any resident capture.

### First dynamic LongRun transition

**Observed execution.** The handler enters N `127560`, `127040`,
`117660` and reads the pending clock word at `117828`. The fourth
fixture word, when supplied, takes precedence over the constructor's
stack word at `1cc320` (`003e1f5a` high, `002d0d6b` low). This
default is an inference from `1257d8..1257f0` across the discontinuity
at `1258c0`. It is not a measurement of native `04bc`.

1. The CMS uses its original pair loader at `11b700` to replace the
   first 258 instruction pairs with `178040..178850`. QEMU invalidates
   changed translations when publishing each pair. Call `8280107c`
   at `1273a0` enters offset `83e0` in this overlay, corresponding
   to `1c03e0` in the model's instruction store.
2. Both fixtures program `002c416b` into `04bc` at `1c0570`, pulse
   bits in `047c` and return them to the initial setting. Only the high
   fixture issues 14 additional writes to `047c` at `1c0648` with VID
   codes 16 through 29. These lead to the lowest table entry. The
   captured instructions execute in software with no connection to
   hardware. The model has no PLL or analog voltage simulation.
3. Control returns at `1273b0`. At `127440` the CMS reinstalls the
   original `1757e0..177730` image. The restored code reads the low
   and high halves of a running timestamp at native `04dc` and `04fc`
   (`1c1d78` and `1c1d80`). See also `116608` and `a6c50`. No static
   reset values are needed for these two words.

**Timing assumptions.** The model advances one tick per bundle.
Two four-bundle polls in this overlay (`1c0520`, `1c0660`) advance
to the last poll in multiples of four ticks when no external event
can intervene. The high fixture records 14 skips of 443,904 ticks
at `1c0660`. Skips affect elapsed time only. Bank 6 slot `15` is
seeded with `480` for a quiescent second channel. Bank 5 scratch
slots 10 through 28 decimal are zero before save and restore.

Both implementations subsequently reach N `a4b40` in the bridge
handler. The high profile takes 2,465,207 bundles and 1,746,419
commits with path hash
`5a14cf68caa010d8d8c6b8eda60a8994462672da214d0ad760ea4641399e3cd3`.
The low profile takes 2,464,788 bundles and 1,746,000 commits with
`ba813d17b640d1ee1b8758f00e64aa5ac4b47efccb8ccd8db47fe6498dadf270`.

### Moving the private reservation during BIOS memory sizing

The [TM5800 BIOS guide, pp. 57–58](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf#page=57)
explains G `e0055`. Phoenix clears both VALID bits and sets both COMMIT
bits in SD_CTRL. This temporarily presents empty banks to the BIOS.
The software must preserve its own execution context across that change.

**Working copy and memory bounds.** N `51f48..51f70` reads the OEM
dword at +1c and adds `ffeff000` modulo 32 bits. Both ROM copies
give `eff000`. N `51f78..51fc8` copies 256 pairs and clears the rest
of the page, including the original footer. N `521a0` passes that
address in r41 and reads local 6[1] into r40. N `52240..52250`
keeps these values in r26/r28 and r29. N `52730` hands them to the
CMS in r42/r41. The interpreter now seeds the OEM page at `eff000`
and uses that address as local 4[22], the allocator ceiling passed
through N `b3b38..b3ba0` to `ed640`. The test page pool inside that
ceiling still uses its earlier bounds. The isolated ROM probes keep
their original scratch address. The interpreter fixture clears the footer
and sets OEM+430 and +434 to the assumed s54 value 6 and the captured
directory displacement, respectively. The full boot loader has not run.

**Native control flow.** N `a3500..a3558` reads the two sizes in
`24beb0..24beb8` and passes zero as their sum to `a4af0`. The handler
writes these nine dwords to `1bc684` in the default fixture.

```text
08000000 01000000 01000000 00000000 01000000
00f00000 00f00000 01000000 00eff000
```

* N `a5740` installs the 92 pairs at `177730..177a10`. Branches
  now refer to instruction RAM offsets starting at `2000`. The loader
  puts all five images at physical pair zero. The model checks the
  entire source range, the cursor and each word before committing a
  pair. The other two ranges at `177a10` and `177d10` have statically
  observed links at `4000` and `6000`. Neither executes here.
* The first local call to `2180` scans 4,096 tags, using the same
  write-through assumption as WBINVD. N `a57a8` enters local `2000`.
  This run uses the zero fixture at `0814`, so it takes the branch
  around `2250`. The routine then changes bank 6 slots `29,01,09`
  to `00100000,08100000,08100000` respectively.
* Local `2070..2130` reads and writes 16,777,216 eight-byte values
  using LSU `098` with x=16 and `09c` with d=24. The `ad0` ALU1
  operations move the next four wide registers while the parallel
  stores still use their old values. Each 64-bundle iteration rotates
  eight 32-byte lines by one position with wraparound. Over 524,288
  iterations this moves the final 16 MiB into the first position.
* After a second tag scan, N `177868..177888` writes bank 6 slots
  `29,01,09,53` to `0,01000000,00f00000,00f00000`. N `11b780`
  clears 64 entries in each of the two tag ranges at `16000` and
  `1e000`. N `a4eb0..a5048` transfers to `11add0` with
  r40=`11`, r41=`01000000`, r42=`00eff000`. It reinstalls the
  original 1,002 pairs. No seed is used on this second entry.

**Checks.** The model supplies a 128 MiB aperture starting at 1 MiB.
Its last 16 MiB are the native RAM fixture including boot code, CMS,
tables, stack, translations and OEM. All other bytes start at zero.
This assumption does not describe the contents of RAM on the laptop.
The high fixture has SHA-256
`76b112ba1773afd50e0c6ba03a35eb8f0166caf524aff1778dbd8397f4b9e24c`
before and `2a14eb552a3e0418bed01c1a3655b491504973f68fae627382511559a5602263`
after the rotation. Each implementation verifies the recovered CMS region
before releasing the temporary aperture. QEMU executes all 33,554,432
bundles. Python checks the loop image, runs the first and last iterations,
rotates the intervening bytes in bulk and feeds the repeated bundle trace
into SHA-256. Python `--trace` uses scalar execution throughout. A separate
test uses 256 distinct bytes to expose reversed lanes or wrong carry
registers. The Sony budget is 60 million bundles per run.

At the second visit to N `11ae10`, the high profile totals 36,115,703
bundles and 35,396,877 commits with path hash
`a88a36934ce1012574fd8df9d3283c775fffaa90961f0a4cbcda2f7eb0431ae2`.
The low profile totals 36,115,284 bundles with path hash
`690cb0563e5428bd6059b5b1f2c26d6536c26400386fe399b64f602c0caca3fa`.

### Warm restart and guest resumption

The second N `11ae10` is a continuous path. The initial explicit
startup seeds described above are still necessary on the first visit.
At `11ae10` and `11ae20` the model accepts the two startup controls
only with the main overlay installed, no pending writes and special
register `4e0[49]` clear. Their other effects are unresolved.
N `116220` tests bit 4 in r40 (`11` hex), writes progress byte
`31` via the OEM port `90` at `1162d0` and skips the cold-start stub
generator. The `478034ff` form at `1169d0` clears `460[52]` by
inference from its readback. The paired `01700000` at `116a78`
is accepted only with `4e8038ff` and an empty store buffer.
N `125620` branches past clock-table construction to `1258d0`.

N `b3580` starts the warm setup. N `b3b10`, `b3b40` and `b4e30`
use a timer pair. The low word wraps at one billion as inferred from
the subtraction code. The clock model advances a tick per bundle.
N `b3b58..b3b60` writes lower and upper bounds `259b80` and
`eff000`. N `ed640` rounds the lower bound up to `25a000`. The
clear loop at N `b4f60..b4f90` writes 32 bytes per pass. QEMU executes
all 1,657,344 loop bundles. Python checks bounds and loop bytes,
executes the first and last passes, and reproduces the stores, path
hash and counters for identical middle passes. Tracing uses scalar
execution throughout.

The two initial page arrays each span `4000` bytes at `25a000` and
`25e000`. After further allocations, the four dwords at N `256318`
are `25a000 eff000 2a4000 eff000`. N `ed900..ed940` now initializes
the 3,163-page free list from the live allocator. N `2563d0` holds
`c5b c5b c5b efe000`. N `b5078` clears tags in descending index
order from 127 to zero. The model flushes the table at index zero,
as no lookup intervenes. N `129e28` runs again without a new seed.

N `a6468..a6548` uses signed multiplication by `aaaaaaab`
and correction to divide by three. A zero-extended multiply in
atom `860` predicted 2167 MHz. With sign extension, both initial
clock fixtures yield exactly the observed CPUID record at N `183a40`.
The comparison script checks all eight words against the hardware
record in `transmeta-observe-20261213.txt`.

| Leaf | EAX | EBX | ECX | EDX |
|---|---|---|---|---|
| `80860001` | `00000543` | `01040100` | `00000363` | `0000004e` |
| `80860002` | `00000000` | `04030009` | `000000c5` | `00000000` |

N `b5730` saved the guest integer registers, flags and EIP in
local bank 5. N `b5630..b5720` restores those values. After progress
byte `86` at N `b38c8`, the guest retries the OUT instruction at G
`e076e`, proceeds to `e0770`, and reads M7101 byte `b5` at G `e01a3`.
The PCI response matches the i386 machine. The comparison checks these
events in order to distinguish successful retry from earlier visits.

### SMBus retries and a second restart

**Assumption affecting the trace.** The reset-interpreter fixture has
always supplied bit 3 on low BIOS pages. After each warm restart,
N `11cb50` and the host-bridge setup instead leave the bytes for
`e0000..fffff` at `20`. Without bit 3, the compiler's check at
N `ccdb8` fails on the first E-segment translation. At N `b38c8`
both models verify the table pointer, prior flags and configuration
word, then log `fixture rom-flags 00258c60 32 20 28` and reapply the
permission to just these 32 pages. They still read the captured BIOS.
The hardware cause of this discrepancy remains unresolved. All further
native results depend on the fixture.

**Controller.** Both QEMU machines use `vaio_pm_store` for ALi M7101
ports `8040..8047`. The Python model implements the same byte protocol
independently. The BIOS requests wire address `a1`, command `02`,
protocol `20` three times. The absent SPD device returns status `10`.
There are 512 status polls per attempt and a final read. The EEPROM
at `ae/af` is a separate volatile device used later by the i386 machine.
The unit test covers erased reads, write/readback and an invalid port.

**Generated code.** After the first restart, publication uses
`2a4000..eff000` exclusive. The old line validity map is discarded.
The CMS publishes N `efd000` from N `e8410`. G `e055b` compares AL
with `14` before LOOPNE. N `efd3e0` executes atoms `1357c014` and
`17204101` in parallel, updating guest flags from AL and native flags
from the 16-bit CX decrement. The generated branches at N `efd3e8`
and `efd3f0` test the two sets of flags separately. This pair executes
1,085 times during the retry sequence on the default profile.

**New bounds.** The model starts local bank 6 slots `07` and `0f`
at zero. These are provisional. A reset-ROM path at F `715d0..715e8`
and F `717c8..717dc` loads the pair from N `420` and `424` and
copies them to those slots. During the BIOS probe N `a3b20` checks
them and N `a3d18..a3d20` programs `0` and `40000000`. The CMS
restarts with a temporary `41000000` span including its own 16 MiB.
Phoenix uses this span to probe memory geometry. The installed
capacity remains 128 MiB.
Bounds at N `256318` now read `29a000 eff000 4e4000 eff000`.
The array at N `258b80` grows to `41000` bytes. At the next
N `b38c8`, the CMS retries the guest access and advances to G
`e0a58`, the first 32-bit pattern store of Phoenix's memory test.

### Phoenix DRAM geometry and POST CB, 2A

N `f63a0` pairs the dynamic DS check `0830c003` with a guest
store, LSU `044` with destination field 56. A guest word can be
forwarded from a pending store. Commit adds it to the guest word map.
Rollback drops the store. The model rejects reads of unwritten words.
The captured routine uses aligned 32-bit accesses and disabled paging.

The first four stores at G `0, 4, 8, c` have values `c3c3c3c3`,
`d2d2d2d2`, `2d2d2d2d`, `3c3c3c3c`. G `e0a85` checks them
after WBINVD. The subsequent writes address 4, 16, 32 MiB, 1 KiB,
64, 128 MiB, 2 KiB, 8 MiB and 512 MiB. During this test the first
4 KiB of the 32 MiB and 128 MiB probe offsets alias address zero.
QEMU uses the same offsets in both machines. The i386 model enables
them for PCI 00:00.1 register 41 = 05. The native model enables them
while local bank 6 slot 29 reports `40000000`. The result is a
behavioral fixture with no timing or DIMM-level electrical model.

Four BIOS reconfigurations now return through N `b38c8` in order.
The second through fourth entries reuse the arena and drop published
translations. Each return includes the explicit ROM flags fixture.
The lower page boundary is the next 4 KiB boundary after N `258b80`
plus one byte per page. Two dword arrays then consume eight bytes per
page, followed by `42000` bytes of additional allocations.

| Restart | Total span | Arena start | First free page | Arena end |
|---|---|---|---|---|
| 1 | `01000000` | `25a000` | `2a4000` | `eff000` |
| 2 | `41000000` | `29a000` | `4e4000` | `eff000` |
| 3 | `01000000` | `25a000` | `2a4000` | `eff000` |
| 4 | `09000000` | `262000` | `2ec000` | `eff000` |

The final span includes the CMS reservation beyond the guest area at
`08000000`. This is where firmware memory sizing leaves the boundary.
The i386 disk test exposes 112 MiB after reserving 16 MiB. Subsequent
native behavior must establish the final operating system view.
The BIOS emits POST bytes `cb 2a` and reaches G `f3ada`, a 32-bit
REP STOSD to zero the first 640 KiB.
Immediately before N `105cd0` the high profile reaches 52,063,659
bundles, path hash
`3948a1d67ff34fdd18ebbb32e2eee39ceeeac281c3c757c79881abf896c329df`.
The low profile reaches 52,062,892 bundles, path hash
`82fee2f84472a04eb67054a459e7facf4d9543508aac3146b0d92aec1e00b6ff`.

### Phoenix low-memory copy and shadow RAM

**Observed.** G `f3ada` and `f3af6` clear `00000..9ffff` and
`100000..3fffff`. The CMS checks the segment bounds, advances the
index and stores at N `105d30`. Each non-final iteration executes
18 bundles with two commits. The PIT control and walking-bit test
exercise RCR and RCL through the saved carry bit. Phoenix emits
POST `2c 2e 0a 3a 2f 38`. G `f405d` executes REP MOVSD. The
differential test compares the entire sequence of 5,860 dword
stores at N `101bb0` against flash bytes `1f2c30..1f87bf`.
The destination is G `12c30..187bf`. The far return enters the
copy at G `17cba` in CS `1000`. Its first CALL reaches G `158af`.

**Model.** The CMS's PCI image at N `221da0` now has PAB0 bytes
`59..5f = 3f 33 33 33 33 33 33`. The low-memory decoder uses
the high pair at offset `59` for the F segment and two fields
per byte at `5a..5f` for the twelve preceding 16 KiB regions.
See the [TM5800 BIOS guide, p. 34](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf#page=34).
Reads and writes have separate enables. The high ROM alias stays
immutable. Phoenix fills G `c0000..effff` with FF, walks a list of
modules in high ROM and issues REP MOVSB at G `17e1f`. The native
store at N `103040` writes G `f2c30` with byte `93`. Unaligned
stores preserve adjacent lanes. A byte write initializes only that
lane. Both implementations retain missing-byte masks through
forwarding, commit and rollback. Tests cover every byte offset at
widths 1, 2 and 4, including reads spanning two backing words.

**Limits.** The page-tag probe at N `105cd0`, `101b08` and
`102f98` models a hit for mapped, unpaged code. No hardware timing
or replacement policy is claimed. Python folds only the three
known REP STOSD profiles with fixed code hash, bounds, direction,
segment and control state. It executes the first and last iterations,
hashes the repeated path and samples the first and last store per
4 KiB page. QEMU executes every bundle. Both run the copy loops
without folding. At the first translated near RET exit N `efd2d0`
the high profile records 71,791,742 bundles and path SHA-256
`797ed2a16773c5bc7018218017406c0b4eb338d5d7c213485cd6cece3c230e6a`.
The low profile records 71,790,975 bundles and
`78dee8d179d02fef81fa2b9d930e7cacf2035d7db1e2d746eee4ac3f524f067f`.

### Translated CALL, RET and the Phoenix module loader

G `17dd5` reads the next module pointer and calls the one-byte RET at
G `158af`. N `efd2d8..efd318` eventually implements the pointer
test, AL mask, next-pointer read and call. The compiler sets r8 to
the return IP `7dec`, writes it to `460[32]` and to the guest stack,
then uses `89` to exit with a recorded source PC. The same exit
later points directly to the translated RET at N `efd2a0`.
An `88` branch reaches an in-page call target without the source-PC
write. The model checks that a return IP has been supplied. Any
additional hardware return-stack prediction remains unknown.

The translated RET reads a word from SS:SP, adds two to SP, and
stores the popped IP to `460[35]`. Its exit word is `08c00000`.
**Inferred functional dispatch.** The model records the exit PC
and reuses the installed software path at IRAM+`850`. That path
reads the guest tag, checks the CS limit, compares the linear PC
and jumps via the paired link on a hit. On a miss it reaches
IRAM+`8b0`, the address configured in `460[37]`. Special
registers 35 and 36 identify the guest IP and native code pointer
when atom `4b8` publishes a tag. Keeping only the most recent
global link incorrectly returns to the wrong caller when a
different IP hits. The paired link restores the high-ROM module
walk. The exact hardware implementation and timing are unknown.
The profile trap also occurs with the generated-mode value
`1ffd` in `5e0[55]`.

**Observed.** G `17daa` consumes a Phoenix record with a next
pointer at +0, header length at +9, compression byte at +10,
destination at +11, and payload count at +19 (decimal offsets).
The translated code at N `efd370` uses address additions of
9, 11 and 26 bytes. The byte at +26 distinguishes the fragment
path to G `17e97`. One record at G `fffffba5` specifies a
`1b`-byte header, G `70420` destination and `430`-byte body.
The test compares the copied body byte-for-byte with the ROM.
The processor runs the copied x86 code via the CMS and enters
G `70837` and `706a0`, as in the upstream i386 trace.

**Model.** The decompressor builds working tables in DS
`2000`. During compilation N `d3c08` tests two page attributes.
For the observed unpaged data page with software flags `38`,
the model supplies a valid tag with the masked bits `18` set.
The complete translation tag encoding remains unknown.
At N `efda90` generated code invokes N `1789d8` for REP STOSW.
This routine duplicates AX into a word pair through local slots
8 and 9, then uses wide register 16 and LSU `094` to write
four words per aligned operation. The trace contains both dwords.
LSU `054/05c` is restricted here to the aligned halfword path.
The address and validity of guest pages are checked separately
from native RAM. At N `ee570` and `ee6d0` the compiler uses
16 rounds of paired `0d6/068` (last round `0d2/068`) to
calculate a remainder within an allocator page. The standalone
test compares the pairs with unsigned `divmod`.

At the first generated G `705d3` ADD immediate to DI (N `ef5438`),
the high profile has 76,643,128 bundles and path SHA-256
`d7e95c7521d5cb50abf55456ba0fcad6dc2bd90dda07831811cb684e081547cb`.
The low profile has 76,642,361 bundles and
`cf825ec85d9363918ebe5c7ad745a42b90e24d14937cadd4842ff5c3d85224eb`.

### Phoenix unpacks and enters the BIOS modules

**Observed.** The firmware calls G `70420` four times and returns to
G `1397c` four times. The first input is a fragmented stream assembled at
G `200000`. The others reside in high ROM. The caller supplies DS scratch
at G `20000` and copies the output in chunks of up to 8 KiB. At the first
fetch of G `17e4f`, before Phoenix clears the temporary stream, all four
regions have the following SHA-256s. Addresses and lengths are hexadecimal.

| Record | First input byte | Output | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| ffff87bf | 00200000 | 000f87be | 7842 | `90c71d47e959ae57b0bdbccc8fce81aed3d88fac84e12fa0a1cb0a5912b8b482` |
| fffbe569 | fffbe584 | 00070d90 | b270 | `92a9c85468152b8f57ea87cbe4ce101bd280a9cdb87bfe0a75a4f3c38a079df6` |
| fffb4d4b | fffb4d66 | 000e54b0 | d780 | `458739a7cd5c607ba93d250d0aab5aa3b192c9bf160a313a0cd8f93239486560` |
| fffaf657 | fffaf672 | 0004f350 | 7cb0 | `14e074d2223447b93d000a527da0af7ac1c75b04fbc57f0bd8f9045a2dd472bc` |

The references came from reading memory with `cpu_memory_rw_debug`
on the upstream i386 machine at first translation of G `17e4f` and
G `f9101`. To reproduce in a debugger, pause at the first of those
guest addresses, use the QEMU monitor's `pmemsave` with each output
address and byte count prefixed by `0x`, and hash the four files.
Both TM5 models emit `module` events for the earlier point.
`compare.py` checks the hashes, event order and first fetched opcode
at G `f9101`. Only the hashes are retained in the repository.

**Inferred.** N `ff5d0` and `ff6a0` advance SI and DI with
`100` width 2. Preserving the high half matters even in the CMS
interpreter. On the first pass, an earlier model lost EDI bits
16–31 at G `705e3` and copied to G `87be` instead of G `f87be`.
The corrected high halves and the chunk data agree with i386.
N `178c90/178ca0` uses paired LSU `054/05c` on unaligned STOSD.
The model queues both parts at the head and validates the tail
before the loop commits. N `d3c08` accepts read mask `08` for
scratch pages with flags `38`, alongside mask `18`. The aligned
copy loop N `1791d0..179240` uses wide registers 16–19 and LSU
`090/094`. The fixed Phoenix trace uses the scalar path for all
three later module destinations.

The high profile reaches the first i8042 command (G `f99dd`,
N `8f5d0`) at 95,128,231 bundles, path SHA-256
`ccf26aae6cab8af4bee58a72738c84078b6f47f865ab53402ba8dcfed381e884`.
The low profile reaches it at 95,127,464 bundles, path SHA-256
`85c27200a747644eb27d6fcee6379ba291abe824804d36441d9790701fb6fd03`.
These include all seeded phases, pre-commit stores and generated
instruction bytes in the comparison. A full cold boot remains open.

### From Phoenix decompression to the IDE setup

**Controller.** Both machines route ports 60 and 64 to QEMU's i8042
through the same Sony overlay. After commands `a7 ad`, G `72806` uses
`be 88` and reads eight bytes into G `ebd6f` via G `f45e7`. The
version reply consists of seven spaces and a NUL. This is a placeholder.
The later SMBus transfer at G `eb616` uses device 57 (wire bytes
`ae af`) and returns 128 fixture bytes to G `ebc4d..ebccc`.
It provides no evidence about the separate native mode EEPROM.

**Generated calls.** N `ef4398` pushes CX, CS and IP, then enters
`ea0f:1526` for G `eb616`. A tag hit at N `ef4438` must install
the paired native link before `81800104` enters IRAM+820. The return
goes through N `ef4348` and restores CX at `ef44c8`. Omitting that
link produced a bad return after 31 calls. N `b2e58` atom `578025ff`
is modeled as an ordering fence. N `a7d48..a7d70` walks 32-byte lines
from G `f0000` to the 1 MiB boundary. Our write-through model has no
stale lines to flush. N `a7e70` uses the same `0814` fixture.

**Shadow RAM.** At G `14210`, the sequence
`mov cl,cs:[di+4] / not cl / and ah,cl / or ah,ch` provided a useful
counterexample to replacing an entire register with a temporary.
With ECX = `00000302` and r35 = `00014203`, N `ef4d30` atom
`0e1` must produce ECX = `000003fc`. Taking CH from r35 instead
introduced `42` into the PCI mask. With the corrected byte merge,
PAB0:59 follows `3f → 1f → 3f` (i440FX `30 → 10 → 30`).
G `17d36` writes the checksum byte `33` at G `fffff` through the
writable shadow. G `f39bc` sets bit 0 at G `f9bbd`. The mask at
G `f9bb9` changes from `00ffffff` through `00f3ffff` and
`00c3ffff` to `0003ffff`. After protection, attempted writes are
logged and leave the shadow unchanged. POST emits `d5 01 20 29`.

**CMOS and time.** The CRC loop uses `ADC DH,0` at G `f9af3`
and `ROR DX,1 / XOR DX,a001` at G `ff071`. G `f5370` uses
`SHR CL,4` and a byte mask. Here too preserving the temporary's
upper lanes matters. G `f60aa..f60b0` selects 02 at port 72 and
reads FF at 73, as on the upstream machine with no extended CMOS.
POST emits `33 2b c1 3b 09`. G `79ff1` executes signed 16-bit
`IMUL DI,DI,12h` through N `97088..97100`, using local bank 5
slots 8 and 9 and wide multiply `860`. G `76c44` writes RTC
register A = `26`. The BCD clock seen by G `76d58..76d66` is
fixed to the upstream trace sample (2026-12-15 01:15:48). It does
not advance. Writes to status C and D have no effect. G `7a77c`
uses `SHLD EDX,EAX,16` via N `fad98..fadf0`. A read of POST port
80 returns FF. POST emits `ce 3a 0b d1 0f`.

The generated N `ef28b0` bundle pairs `CMP BX,327a` with a write
of the next guest IP. Both must retire. The first differential run
lost the carry update in QEMU, diverging at event 22,113,008
(zero-based) on the G `f6be4` conditional jump. The fixed high
profile reaches the first IDE configuration read at G `f6009`,
N `a48e8`, after 133,735,113 bundles and 65,588,087 commits.
The path SHA-256 up to that boundary is
`9b7de2ce02639b80af1750b1c8011adcc3c9ffea625c2b920be21e30ae6bf883`.
The low profile takes 133,734,346 bundles and 65,587,320 commits.
Its path SHA-256 is
`f0adb0b710c52265354e62d730b28348851329a020b2914127ef62c1aea531df`.
### LongRun power query, x87 and interrupt vectors

**Measured in the seeded run.** Phoenix reads IDE command 00 at
00:10.0+04 and changes +50 from 03 to 02. The M7101 model covers the
additional registers accessed through this point, with status bytes
42, 43, 48–4b, 4d and 51–53 cleared by writing ones. POST advances
through `10 14 1a 1c 22 c8 32`. Port 64 command AA queues self-test
result 55. The i8042 status changes from 18 to 1d and then to 1c after
the data read. Phoenix writes controller mode 55. In QEMU the two
i8259 PICs and i8257 DMA controllers receive the actual ISA writes.
The parent INTR line is sampled but delivery to TM5 is unimplemented.

G `741ff` executes CPUID with EAX = `80860001`. The CMS caller at
N `a68f0` also refreshes leaf `80860007` through N `124380` when
OEM+578 bit 0 is set. N `20a658` selects an operating point at
`222260 + d0*i`. At 867 MHz this supplies 1300 mV, 100 percent and
index 16 decimal. The call at N `124530` passes r41 = 1 to N
`122b20`. G `74221..7423b` uses the LongRun MSR `80868010`,
including the read through N `a7940` and N `1241c0`.

**Calibration inputs are inferred.** N `125350` supplies the low
five bits at N `2225ec`, yielding 11 at N `210110`. N `1253c0`
copies 32 halfwords to N `219b54`. The routine at N
`178260..178330` appears to accumulate changes in native
`04bc[31:23]` modulo 512. We have no measured reset-time series.
The model seeds only row 16 with count 45. The other rows are
zero-filled and give no calibrated power estimate. The separate
captured high-profile CPUID leaf reports EDX = `5675` hex.

The recovered routine saves the control word and status at
N `1cc5a0/4`, loads control `0340` from N `1a0c9c`, multiplies 11
by 100 from the table at N `183ab0`, converts both integer inputs
to extended precision and evaluates the equivalent of
`round(3000000000 × count / (1100 × 5544.96))`. N `17faf0` supplies
the first factor when r41 = 1. N `17fb00` instead holds 30000000.
N `17fb10` supplies the denominator constant. The emulators use
the actual extended-precision payloads, Python integer arithmetic
and QEMU SoftFloat. The test executes N `122b20` on counts 44, 45
and 46, producing 21641, 22133 and 22625 decimal. Agreement on
the middle point constrains that count under these model inputs.
It cannot validate the physical calibration mechanism.

POST `67 69 6b 3c` brackets controller commands B1, BE/8C, FF and
B2, and accesses at 8003 and 8021. G `f2c9e` executes `DB E3`
(FNINIT). N `10b770` saves the status at `1c950c`. Table entry
`[1a0188 + 3e3] = 1d` selects the handler at N `10efd0` through
`[1a0a44 + 8*1d + 4]`. N `10b9e8` and `10f038` set then clear
bit 0 of `047c`. The path through N `9a910`, `9ea10`, `a0990`
and `99a28` leaves control `037f`, status zero and r23's low byte
FF. The x87 subset is limited to the exercised reset and power
calculation paths.

After POST 3D, G `f5867` uses BSF. The helpers at N `972b0` and
`97300` select the least or most significant set bit and update
ZF via atom `4ac03af3`. After POST 42, the guest initializes 120
interrupt vectors at G `00000..001df`, using two stores per vector.
POST 46 precedes the checksum at G `74d2f`, including ADC AH,0
in generated code. POST `45 47 49` follows. The PCI helper at
G `fa342` uses SHRD through N `faef8..faf50`. These observations
cover a seeded run. The native target has yet to boot a disk.

At the first PCI read for 00:09.0+48 (G `fa32c`, N `a48e8`), the
high profile has executed 136,523,308 bundles with 66,517,452 commits,
path SHA-256 `cd081e4c14de5287086b153e056a56af48ab0d3562b3455cb8595496c881c830`.
The low profile takes 136,522,541 bundles with 66,516,685 commits,
path SHA-256 `52033943f215d98d47bf723a977c036e4c1e86e32976a927c84f2ef8e69f5f6b`.

### External PCI enumeration and the generated OUT path

On the seeded board, 00:09.0 has no responder. Its byte at 48
reads FF and the write has no effect. G `76962` uses `66 F7 F1`
(DIV ECX). At N `98710..98960` the CMS uses an unrolled restoring
division. At N `98720/28`, atoms `028` and `038` check for a zero
divisor or quotient overflow before touching EAX or EDX. These cases
stop before exception delivery. With EDX zero, the loop length is
8, 16 or 32 bits according to EAX OR ECX. With nonzero EDX it is 32.
ALU1 `068` shifts the previous remainder left with carry input,
subtracting the divisor when the result is at least that large.
ALU0 `0d5/6/7` appends that decision bit to the quotient and feeds
the next dividend bit through carry. The final `0d1/2/3` writes
the quotient. Tests compare the captured routine with `divmod`.
G `4f896` runs REPNE SCASW (`F2 67 AF`) searching the heap at
G `110000` for `c596`. Its N `103b70/103c90` loads use LSU
`040`, x = 56. G `53d1b` uses a generated FS-relative load.

G `51d46` and `520ff` participate in the bus-zero scan from
slot 00 through 1f. N `a4850/a4a78` construct type-zero selectors.
Both models check the selector against the CF8 value at N `2220a0`.
Slots 0 through 20 decimal select bits 11 through 31. Slot 21
selects bit 11 and slots 22 through 31 select no line. This describes
the observed CMS computation, not a measured bus waveform.
The CMS handles its integrated Transmeta functions itself.

The native QEMU machine has a PCI root bus with separate 4 GiB
memory space to keep device mappings away from the private TM5
address space. The board uses QEMU's standard VGA at 00:0c.0
(`1234:1111`) and PIIX3 IDE at 00:10.0 with the same M5229
header as the i386 machine (`10b9:5229`, class/revision
`0101a0c4`, BAR4 `1401`). Reads and writes use QEMU's PCI
configuration handlers under the big QEMU lock. The ISA bridge
at 00:07.0 (`10b9:1533`) and PMU at 00:11.0 (`10b9:7101`)
use the existing register models. The configuration responders
are a boot fixture. They do not establish physical VGA identity,
complete PCI topology, DMA or interrupt delivery.

G `fa31b..fa33c` exercises generated PCI writes. A call from
N `eeced0` enters N `99490` (OUT DX,EAX), then N `a0f70` and
`a2688`. Atom `0207a4ff` at N `a2760` raises event 30 decimal
when r36, loaded from `460[59]`, holds the generated source PC.
The model infers rollback to N `eece98` with saved registers,
flags, link and bank-5 slots 84/85 hex. It requires mode `1ffd`
and no pending stores. It enters N `11a8a0` with r48 = 30 and
`4e0[59/56]` = `eece98/a2760`. The table at N `183d5c + 4×30`
selects N `bc810`. The actual code runs through N `b5ae8`
and `bbee0`, clears the generated origin and retries in the
interpreter. The second execution of N `a2760` passes.
Eight such exits precede the keyboard command EC and reply FE.
There are 44 in total before the first ISA PnP write to port 0279.

Both implementations match through G `52bd1` at N `8f6b0` (port
`0279`), including all traced events, native path digest and final
state. The high profile uses 145,338,115 bundles and 71,909,277
commits, path SHA-256
`9c7571ec70c8af7517cb1bbf6f8c2815681099a288a3391207d2f22bef96b353`.
The low profile uses 145,337,348 bundles and 71,908,510 commits,
path SHA-256
`fc7602728f18d5a376796cb28d8e4ee97f87ea2f2bd9d8408bcde158b216f6a9`.

### ISA PnP, PCI ROM sizing and VGA discovery

G `52bcc..52be4` writes two zeroes and a 32-byte ISA Plug and Play
initiation key to port `0279`. Each successive byte shifts right and
inserts old bits 0 XOR 1 in bit 7, starting at `6a`. The generated
loop N `ee99d0..ee9a00` rotates AL right with `0a9`, rotates bytes
within a 32-bit temporary with `0ab`, replaces its low byte with
`139`, copies it with `13b`, shifts the low byte with `09141307`,
rotates back and XORs with `11c`. The shift has to preserve the
other lanes of r16. Zero extension corrupts the end of the key.
The regression tests reconstruct the key independently and check
two complete initiations. G `50c0b..50c31` tries READ_DATA ports
`020b` and `020f`. There are 64 reads of FF at each port on this
empty ISA PnP bus. G `7aaa2`, `7aa8e` and `7ab1d` probe serial,
parallel and floppy controllers. G `72b89` reads IDE status `50`
and `00` at `01f7` and `0177` with the test disk on primary master.

G `fc332` uses a byte multiply. N `96db0..96e10` supplies two
operands through bank-5 scratch slots `68/69`, uses wide atom
`868`, and tests AH to set CF and OF. The result replaces AX.
N `974f8..97590` divides DX:AX by a word and leaves the high
halves of EAX and EDX unchanged. G `56c55` uses generated atom
`0da1ff01` to load DI with `8000`. Only this encoding is modeled.

G `55044` probes `c8000..df800` at 2 KiB intervals, and G `5206a`
tests `c0000`. These unassigned option ROM addresses read zero
before shadowing. Phoenix assigns the QEMU VGA BARs `fd000008`
(16 MiB) and `fc100000` (4 KiB). Sizing the ROM BAR at offset
`30` returns `ffff0001`. With PCI command bit 1 set and ROM BAR
`fea00001`, G `52377` sees the word `aa55` at `fea00000`. The
PCIR structure at +`987c` reports PCI vendor/device `1234:1111`.
The 9,856 reads at N `105920` account for all `4d` sectors.
The differential test compares all 39,424 bytes to the pinned
QEMU option ROM, whose hash is in section 9.

After POST `c6 c5 48 4a`, G `5280d` writes CRTC index `0f` and
data `55`. Reading back the data gives `ff` at `03d5` and `55`
at `03b5`, consistent with the initial monochrome I/O setting.

At commit `d4461a666`, both profiles agreed between backends through the next INT 10h
(G `52777`, N `8ee90`). High profile 211,317,170 bundles,
108,409,597 commits and path SHA-256
`d4c48689d04b6f1d6bb927c1aa62f567f7f15bfce96a01cb7a21e1f852ee3ef9`.
Low profile 211,316,403 bundles, 108,408,830 commits and path SHA-256
`ba4482b4d9c1ed6f252f5db475d43d02a64bb236d4efbe9544f72bfc2cf12733`.
G `70420` runs a fifth time after the four verified module returns.
The four-call assertion ends at G `17e4f` to exclude later users of
the same decompressor.

### Phoenix SMI installation and native page remapping

**Correction to the earlier path.** The former implementation zeroed
AH when rotating AL. At G `f5ae5`, `ROR AL,CL` must preserve AH. The
subsequent `AND AL,AH` then preserves the byte `97` read from CMOS
index `34`. G `f6634` compares it with the byte at G `f6eae`. The
corrected path goes through G `72535`. It executes **two** software
SMIs between POST `69` and `6b`. This changes the generated-code
layout, including the event-30 rollback address from N `eece98` to
`eea098`. Counts and path digests for older checkpoints after POST
`69` describe the earlier model.

**Observed install sequence.** Phoenix writes `48` to host bridge
byte `72`. N `a5580..a56d0` and N `11c920` update the two remap
windows in local bank 4, indices `4d..50`. N `11c860` changes
the low word at N `175878` and `179aa8` from `80022dc4` to
`80022dec`. The high word stays `73bc7f21`. N `11c8e0/11c8f0`
synchronize both lines. N `127cf0` issues the actual instruction
store at index `11013`. Thus IRAM offset `98` now branches to
N `116f60` in place of `116e20`. The models require both pending
writes to agree before replacing the pair. No replacement overlay
is loaded.

The first mapping is `ff00,08f40000`. N `116fa0..116fc8` shifts
the address right by 14, extracts the slot, tests the mask and adds
the displacement. The modeled A/B window maps G `a0000..bffff`
onto `8fe0000..8ffffff` for the compiler and its lookup tags. The
data model retains a distinct backing store keyed by the guest
address. A later configuration also has `ff00,fc000000` in the
second pair. Its full semantics remain unresolved. The model accepts
only these observed pairs. With bit 3 of host byte `72` set, bit 6
or active SMM permits the CPU to see this RAM. Otherwise stores go
to the VGA device. The first 16 bytes at G `a8000` start at zero
in the fixture. The inactive PCI aperture at `d0000..d3fff` reads
zero and ignores writes, consistent with the i386 SMM KBC path
through G `e7978`.

**Delivery.** G `f70c3` writes the command to port `b1`. Both
machines latch it and set bit 6 in M7101 PCI byte `43`. On the
native machine, at the interpreter boundary N `109b50 → 10b590`
the model delivers an event at IRAM+`38` with `4e0[49] = 43`
(hex). The recovered code executes through N `11aa70 → b5f70 →
b5fc8`. It pulses bit 8 of space-6 word `047c` at N `b6018/b6048`
and enters N `aa040 → a86d0`. The save, mode change and return
are CMS instructions. No x86 helper from the upstream CPU executes
these operations in the TM5 machine.

| Guest observation | Address or value |
|---|---|
| First entry, command 00 | `3000:8000`, then JMP `f000:65d8` |
| N `a8ac0..a8af8` | EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI at G `3ffd0..3ffec` |
| N `a8b00..a8b50` | EIP `70c5`, EFLAGS `46`, CR3 `0`, CR0 `10` at G `3fff0..3fffc` |
| First handler | Writes `000a0000` to G `3fef8` and `42` to G `3fff4` |
| G `f63ed` | RSM (`0f aa`), resume at G `f70c5`, JP falls through |
| Second entry, command 01 | `a000:8000`, JMP `a040:58a5`, saves EIP and EFLAGS at `afff0/afff4` |
| Third entry, after POST 9D | EAX `33f50001`, ECX `439da9d1`, EDX `0`, EBX `fbf271b6`, ESP `7be2`, EBP `44390000`, ESI `96420000`, EDI `7dbd0000` |

All eight third-entry registers, EIP and flags match QEMU i386
`-d int`. At the first entry EDX is `00000e34` on TM5 versus
`00060e34` on i386. The source of that high-half difference is open.

**Compiler evidence.** At G `a0764`, N `cccd0` requires the
physical backing page `8fe0` in the translation metadata. Using
page `a0` reaches a failed guest check at N `ccdb8`. The generated
atom `06b08fe0` compares all 20 page bits against r32 shifted right
12. Later the IRAM+`860` tag hit for G `a0769` carries `08fe0769`
and selects the matching native return address. Comparing a linear
address instead can reenter the previous translation. Generated
`88` and `89` branches require a nonzero `460[32]` and take the
encoded target in observed blocks. `89` also updates `460[59]`.
A previous theory that `88` independently tests a following
`81016a2e 66bxxxxx` pair had an unreachable check in both models.
Miss semantics remain unverified.

### Video, interrupt delivery and the extended memory test

**Memory boundary assumption.** The BIOS reads the high 16 bits of
the installed memory limit via PCI `00:00.0` offset `4a`. On this
VAIO [the observed word](CMS.md) was `0700`. See the
[TM5800 BIOS guide, p. 33](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_BIOSGuide_6-14-02.pdf#page=33).
The seeded warm restart computes `08f0`. N `a4af0..a4bc8` derives
144 MiB from the fixture's 128 MiB and 16 MiB reservation. After a
1 MiB subtraction, N `a3ee0..a3f20` exports `[2220b0] >> 16`.
Without correction, G `75075` starts clearing at `8e00000`.
N `a4730` now checks the exact source word and memory profile,
logs `fixture tom 00221dea 08f0 0700` and the corresponding high
byte read, and supplies the measured word to the guest. The raw
native table remains unchanged. Phoenix then clears the MiB at
`6e00000`, matching i386. This is an explicit fixture. A correct
cold initialization of the original table is still needed.

**INT 10h.** At G `52777` the CMS reads IDTR from local bank 5
`44/45`, checks the limit, and uses N `961c0` to push flags, CS
and IP. G `ff065` leads to IRET at G `fff53` and resumes G
`52779`. G `c0003` then enters the pinned QEMU VGA ROM at G
`c55c3`. Word I/O goes through N `97ef0/97ef8` and `97960/97968`.
QEMU's non-x86 VGA device exposes the DISPI data port via the aligned
alias `1d0`. The guest observes a single word transfer at `1cf`.
The models agree on the intended ID `b0c0`, framebuffer BAR
`fd000000`, and 256 EDID bytes from `fc100000` (SHA-256
`e2020bcce3f0c2edfbd7be364150dd7d45e737f75df86433308bcba84f9079c1`).
Python uses a fixture from the QEMU device. The original Sony GPU
and display have not been emulated.

The VGA ROM clears the four planes in mode 12h. G `1f57e`
requests VBE mode `111`, 640 × 480 × 16. The BIOS switches banks
0 through 9 while writing `25800` dwords in the A000 window.
The recovered code exercises generated RCL, byte SBB, signed
multiply, integer divide, scaled addressing and the MOV SS
interrupt shadow. G `c569b` sets mask `0c` in `460[33]`. The
next instruction clears it via `57b0220c` at N `10b578`.

**IRQ1.** At POST 52, the guest reads reset ACK `fa`, changes port
`21` from `ff` to `fd` and executes STI at G `73ce1`. PUSH CX at
`73ce2` completes before delivery. With the PIC output asserted and
IF set, the model enters IRAM+`38` after N `10b580`, saving G
`73ce3` as the resume point and `4e0[49] = 0b`. N `b6370` reads
the vector from space 6 index `1b`. QEMU acknowledges the real
emulated PIC, which returns 09. N `8f1c8/8f1d0` read the IVT entry
at `24/26`. The ISR at `f000:2d5c` emits POST D2, reads ISR bits
00 and 02, sends EOI, writes 02 at G `46b` and returns to
G `73ce3`. The BIOS consumes `aa` and issues POST 54. The Python
model implements the corresponding single keyboard request. Neither
model establishes arbitrary interrupt timing on real TM5800 hardware.

**RAM test.** After POST 9D and another command 01, Phoenix reaches
POST 60. The x86 code at G `76454` clears memory with REP STOSD,
then places successive powers of two at power-of-two offsets. At
G `764b0`, REPE SCASD scans zeros until it finds the next pattern.
N `104ec0` reads ES:EDI, N `104ed0` compares it against EAX and
increments EDI, then N `104ee0` decrements ECX and tests the previous
comparison. G `764b6` verifies the nonzero value before clearing it.
These operations execute against modeled guest memory.

The clean QEMU run reached N `105de8` at 400,000,000 bundles and
147,348,297 commits, writing at G `014bb700`. The bundle path
SHA-256 was `f153742605a0a82fe594f4240caefd910e9de0acc62f1c33f217caace2848a82`.
This is an intermediate POST checkpoint for the warm fixture.

### End of RAM, input devices and IDE

**The first absent megabyte matters.** The code generated for G `76410`
includes N `ec3cf8` atoms `134f8003 34400073` and N `ec3d10` atom
`134f830f`. The optimized check compares each pattern register to
itself. That assumes ordinary memory with store forwarding. Outside
RAM, those comparisons would let the guest continue past the boundary.
The emulator infers a retry via event 30, resuming the CMS dispatcher
at N `11a8a0` with previous PC N `ec3cf0`. The handler at N `bc810`
retries G `76410` through the CMS interpreter at N `10b5b0`.
N `f63f0` writes 1 and 0 at G `07000000` and `07000004`. Both
writes fall outside RAM, and N `f61e0` reads back zero. The JNE to
G `76500` and then G `766e9` matches the independent i386 trace and
all eight integer registers. This supports the retry's effect. It
does not establish the precise hardware signal used by TM5800.

POST advances through `62 64 66 68 6a 6c ca 70 72 4f cd 7d 7e`.
G `75321` executes FNSTCW (`d9 3e 67 00`). N `10f0b0` atom
`0bce0089` stores the two-byte control word `037f` to G `467`.
The keyboard returns `fa ab 41` for F2, then acknowledges each byte
of LED commands `ed 02 ed 00`. IRQ1 dispatch via N `10b580` and
IRET via N `109b10` service the guest at G `f9957`. AUX reset
`d4 ff` returns `fa aa 00`. The empty CardBus aperture covers four
pages at G `d4000`. No card image is required.

**IDE.** The TM5 machine connects the CMS port operations to QEMU's
IDE controllers. A warm run with the 32 MiB test disk reached POST
`90`, device diagnostic `90`, IDENTIFY DEVICE `ec`, 256 data reads
from `1f0` and IRQ14/15 vectors `76/77` at G `eca8a`. Both the native
and upstream i386 runs recorded 257,496 zero reads at `177` while
probing the empty secondary channel. The native trace includes
RCR AL,1 at G `77252`, multiply at N `97028`, byte DIV at N `96bc0`
and CMPSB at G `78533`. POST continues through `8b 95 92 b6 98`.

The order of split accesses affects BIOS callbacks. N `179350`
and `179360` read the high fragment before the low one, yielding
`41010036` at G `27700` from G `fcf8a`. G `79063` builds a
16-byte IDE record from G `7abbe`. N `1795d0` and `1795e0`
place dwords `9e3e0100 241870d9` at G `fb338`. N `f88d0` and
`f8900` read the resulting far pointer at G `fb33a` as
`70d9:9e3e`, resolving to G `7abce` (`b0 00 ea c8 1e d9 70`).
This agrees with the i386 run. Discarding the earlier high fragment
had caused a jump to `70d9:0000`.

A continuous warm run reached ATA command `91` and N `fe260`
before the ADC addition, at 1,119,047,904 bundles, 224,337,218
commits and path SHA-256
`92161d76be69da7e1a895b8fcf6b2200eeda780d31fe12d49d405c344b3c65ef`.
A separate development replay, with IDE and interrupt state
reinitialized, observed commands `c6 b0 b0 ef ef` and POST
`93 9c c7 9e a0 a2 cf a4 c2 ba`. The shared IDE patch decodes
SMART autosave from the sector count register. The BIOS then reads
MSR `80868003` at G `ef6a1` and the CMS waits for a LongRun request.
The replay is diagnostic only. For the cross-engine comparison,
`compare.py` stops both engines at 295 million bundles after POST 60,
before QEMU's live IDE path diverges from the standalone model.
Two parallel comparisons ran the 39 shared cases plus one profile
each. Both matched in the full event stream and terminal state.

| Profile | PC at 295,000,000 | Native path SHA-256 |
|---|---|---|
| High | `105dd8` | `5c3a3f9b0409c4e004b73552fe54be0125575b422c14d4dadd0b229af8916c15` |
| Low | `105da0` | `c1f06593c0c260cdb345c62b4ef7a4f5d3e12c309ba007475a4d33dc05151fd5` |

### LongRun transition and OEM table read

After POST BA, G `ef6a1` reads MSR `80868003`. The path through N
`a6b40 → a6b90 → ae0f0 → aacf0 → aa820 → 124b08 → 123c10` reaches
the LongRun request. At N `123df0` the requested index at `256310`
goes from 16 to 2, matching `20a630`. N `124bf0` waits for the
request at `24e210` to clear.

**Inferred timer model.** For this exact pending request, N `124be0`
reenables events (`5e0[55]` changes from `f81` to `1f81`) with
`5e0[48] = 6f` and `560[56] = 0`. The device makes the timer negative,
sets bit `400` in `4e0[49]`, saves the next PC and flags and vectors via
IRAM+38. This timing and the event source are hypotheses. The response
is actual CMS code. N `175818 → 11aa70` tests the pending mask, N
`11ac10` checks the sign and N `11ac28` calls `1197b0`. N `11b980`
switches stacks via `20e8e4` and enters `118030`. N `117940` runs
the routines at `1c1968/1c1970/1c19b0` and writes configuration
`04bc = 002cc16b` and `047c = 00bda03c/00bda000`.

N `117be8..117cf0` adjusts timestamp accounting. N `11ba10..11bab0`
saves and restores two ten-byte FP registers. Atoms `3b0/320/3d0`
convert a signed 64-bit input to extended precision, multiply by the
ratio at N `2225a0` and convert back with nearest-even rounding. The
QEMU implementation uses SoftFloat. CMS clears its own request and
acknowledges the timer at N `118908..118910`. N `11aca8` resumes
`124bf0` only after the event state has cleared.

G `ef6b2` writes MSR `80868000` with EDX `80868003`, EAX `1bcc20`.
While events are masked, N `aa528/aa550` change the low three bits
of `560[54]`. N `ab608` reads 128 dwords from native space 17 at
`fffffe00` into N `1bc724`. This is the bank 0 footer at F `7fe00`,
magic `a9876543`. After the page checks at N `ade18/ade80`, N
`abce0` copies 512 dwords from `ffffe200` to G `1bcc20`. The bytes
match F `7e200`, starting with `OEM `. G `ef6ba` reads MSR
`80868004`. The x86 reset alias continues to show Phoenix.

### Phoenix prompt and boot sectors on TM5

The generated pair `0233d400 4233d601` checks r20=0 and r22=1.
On failure, the model rolls back to the last committed output and
dispatches event 15 via N `11a8a0`. This event number is inferred.
The boot path also uses 32-bit BSF/BSR at N `984e0/98530` and
split odd-address REP MOVSW at `179868/179870`. G `f591b` latches
PIT channel 2 and G `f5921` reads port 42. The mode 3 counter uses
the bundle count and the current MHz field at N `222230`. This is
an approximation for the speaker delay. Short generated REP STOSB
and MOVSB use QEMU VGA at G `a04b0` and the ROM page at G `c7420`.

The machine property `send-f1=on` supplies a key press through QEMU's
i8042 when CMS fetches the instruction at G `eea83`. IRQ1 and the
read of scan code `3b` at N `8ea60` trigger release. A continuous
warm run reached this point at POST B7 and stopped at N `a48e8`
on PMU offset A8, after 1,438,819,046 bundles and 254,045,860 commits.
Path SHA-256 was
`95828064e5dca09e07a23b5df04e07f00c591e1c80bee232a8bd6fd9089610fe`.
The machine now stores the accessed PMU bytes at `00:11.0` offsets
`5a/a8/a9` and M1533 bytes at `00:07.0` offsets `6e/6f`.
At G `f571b`, the GDT at `f573c` supplies the real-mode-sized
data descriptor `000093000000ffff` at selector 10h.

**Bus master IDE.** The model routes PCI DMA to the first 640 KiB
of committed x86 RAM. The native TM5 address space is separate.
QEMU's IDE engine reads the guest PRD at `9b360` via port `1404`.
The first entry is `00007c00 80000200`, the next transfer uses
`00007e00 80000200`. Each ATA command C8 transfers one sector and
raises IRQ14. The narrow model accepts aligned dwords in this window.
It has no general high-memory DMA support.

**Continuous boot evidence at `70162206c`.** Two new QEMU processes
started from the six startup intervals above. After the last seed,
N `109b20`, the CMS fetched G `fffffff0` and ran continuously to the
guest's debug exit. Neither run restored a saved state. Each trace
contains four ROM-page flag fixtures, four TOM-byte overrides, one
F1 press and release, G `eb277`, the two PRDs, 256 transferred
dwords, and guest instruction fetches at G `7c00`, `7c1d` (INT 13h)
and `7c27` (conditional branch). All 1,024 transferred bytes matched
the corresponding disk. Changing bytes 512 and 513 selected the error
branch in sector one. No instruction at G `7e02` was fetched in that run.

| Disk | Branch destination | Debug console | Host exit | SHA-256 of the two transferred sectors |
|---|---|---|---:|---|
| Tag TM | `7e02` | `VAIO INT13 PASS` | 85 | `f6bbec1d3c92b822aee11522f1a4b1a6de20316fc3f469ffe6c8864ae12ada5a` |
| Tag XX | `7c2e` | `VAIO INT13 FAIL` | 87 | `43fd5b7debe1a4954ae418bbf13ab2d8c2079eb55f0251d293ef725934b0d2d2` |

The [reproduction harness](tm5-qemu/boot_tm5.py) also checked the
`publish` event at N `e8410` and execution at N `efd3e0` in the
same run as each boot. The two independent runs passed. The retained
logs are `results/vaio-cms-software-20261213/tm5-native-20261215/tm5-{valid,bad}-live.trace`.
The test sets a limit of two billion bundles.
The disk guest fits in two sectors and terminates via an emulated
debug device. This does not establish boot of Windows or a general OS.

The standalone model separately runs the CMS routine N `11ba00`
with known FP input registers. The tests check positive, negative,
zero and half-way timestamps, overflow and preservation of f0 and f1.
The QEMU machine supplies live IDE and interrupt devices for the full test.

### Configuration evidence required for reset

The [TM5800 System Design Guide, §6.4, p. 89](https://datasheets.chipdb.org/Transmeta/Crusoe/TM5800/TM5800_SysDesGuide_7-17-02.pdf#page=89)
places mode-bit loading at power-on, before normal processor execution.
The captured flash contains no identified copy of that separate 2 Kbit
device. The code below reads native space 6, with no proof of a direct
offset mapping to EEPROM, x86 physical memory, PCI configuration or MSRs.
The addresses here are **native byte addresses**. All reads use LSU
`040`, x = 6, width bits 3 (one aligned 32-bit word).

| F bundle / atom | Atom | Address | Destination and use |
|---|---|---|---|
| `700e0 / 700ec` | `040ac6a7` | `045c` | r43, extract bits 17–19 and compare with 4 |
| `70100 / 7010c` | `040d06b3` | `049c` | r52, fields below |
| `702c0 / 702cc` | `040cc6a3` | `047c` | r51, conditional on OEM+5d0 bit 0, extract bits 16–20 |
| `709d0 / 709d4` | `240c86b7` | `045c` | r50, repeated extraction of bits 17–19 |
| `718b0 / 718b4` | `240c060b` | `045c` | r48, alternative control path |
| `718b8 / 718bc` | `240a86a3` | `049c` | r42, alternative control path |

In execution order after the initial spill, the first two reads bracket a
ROM read of `ffffea00` (Sony value `fabbaabe`). The selected OEM base is
`ffffe200` or `ffffbe00`. Both copies have `01 0f 00 00 00 00` at +5d0.
The comparison at +5d2 combines bit 5 of `049c >> 9` with the low five
bits of `049c >> 3`. The next three comparisons use two bits at shift 1,
four at shift 19 and four at shift 23. Zero expected bytes skip these
checks, so the image cannot determine the input values. The +57c table
contains 31 pairs with first members counting down from 31 to 0
**skipping 15**, followed by `ff 00`. Inspect `047c` bits 16–20
against the first members. F `70330`
also reads special bank `560`, index 54, and tests bit 5. This is a
separate register class. The branches determine which later reads occur.

**Capture contract.** Preserve source, machine, CMS version, CPUID
`80860001`, reset type, phase, timestamp, address space, address, width,
raw value and repetition number. Capture `045c,049c,047c` in that order,
twice, and retain any differences. Preserve the special register separately
if accessible. A resident reading is a later snapshot. It cannot establish
reset values without evidence that the cells are unchanged. If the mode ROM
is captured, retain two full reads in device order (128 × 16-bit words),
explicit byte order, original data and separate SHA-256 digests. Agreement
of reads is necessary for reproducibility. A mapping from that device
to the three native cells remains to be demonstrated.

**Additional constraints from the warm path.** N `a5ef0..a6060`
checks `045c` fields [11:1] = `c4`, [16:15] = 2, [19:17] > 1,
[21:20] = 1 and a lookup in the eight bytes at N `179bb8` indexed
by [27:25]. The earlier provisional `00080000` fails N `a5f60`.
For a word w, the observed CPUID `80860001` EBX construction is
`01000000 | ((w >> 1) & 70000) | (((w >> 30) & 3) << 8) | ((w >> 28) & 3)`
in hexadecimal. The hardware result constrains [19:17] to 4 and
[31:28] to 4. Both profiles use `40190188`, choosing zero for
unconstrained fields. This remains a fixture.

N `a61a8..a61b8` also reads aligned words `043c` and `041c` in
space 6. With selector 0 and N `221c8c` zero, the three words
`045c 043c 041c` appear in order at N `1839b4..1839bc`, the EBX,
ECX and EDX slots of CPUID leaf 3. Later serial-number policy can
hide them. The smallest useful resident check is to record CPUID
leaf 0 maximum, leaf 1 EDX bit 18 and leaf `80860001`, then read
leaf 3 twice if enumerated and enabled. Check EBX against the
constraints above. Keep any serial number local. A hidden or zero
record gives no reset value. The optional six-word fixture is
`045c:047c:049c:04bc:043c:041c`. Missing ID words use synthetic zeros.
This protocol requires no modification of the device or its policy.

N `129b60` also reads native space 6 at byte address `0814`, one
aligned 32-bit word, during optimizer startup. Bit 0 selects between
the loops at `129b98` and `129c20`. Both move four 64-bit pairs per
iteration. The first also issues `060004a3` before storing to the
destination. The functional model checks the destination range only.
The default fixture uses bit 0 clear. Python tests both paths. With
bit 0 set the initializer takes 53,020 bundles instead of 53,018,
producing identical backup tables. Record this space-6 value separately
if available. N `a17a0` also reads this word during SMM setup. These
observations do not establish its reset value.

## 9. Booting the real Phoenix firmware with upstream x86

The [patch](tm5-qemu/0001-native-tm5.patch) registers `vaio-c1msx` on two
system targets. The executable selects the CPU. The machines share the
captured CMOS configuration, BIOS reset bytes and visible memory boundary.
The two disk tests use the same generated sectors.

| QEMU executable | CPU and firmware path | Evidence |
|---|---|---|
| `qemu-system-i386` | Upstream x86 TCG, 512 KiB Phoenix system ROM, PC devices with VAIO configuration | POST, SMI, VGA ROM, BIOS disk service, guest code in two distinct sectors |
| `qemu-system-tm5` | TM5 TCG, 2 MiB combined ROM, recovered CMS interpreter and optimizer | Seeded reset vector through Phoenix POST, SMI, VGA, IRQ1, RAM, IDE and LongRun, then the same two-sector test. See section 8 |

No handoff joins these executions. Feeding upstream x86 instructions to
TCG skips the processor's private CMS translation step. Booting this way
answers whether the system firmware, memory map and peripheral models can
cooperate. The TM5 executable has its own native translation and execution trace.

### Reproduction

Run the section 7 build with an absolute `VAIO_CMS_EVIDENCE` path. To repeat
the two disk tests without a rebuild, use

```sh
python3 -B dross/vaio/tm5-qemu/boot_sony.py \
    target/vaio-tm5-qemu/qemu-11.1.0/build/qemu-system-i386 \
    --evidence "$VAIO_CMS_EVIDENCE"
python3 -B dross/vaio/tm5-qemu/boot_tm5.py \
    target/vaio-tm5-qemu/qemu-11.1.0/build/qemu-system-tm5 \
    --evidence "$VAIO_CMS_EVIDENCE"
```

The test checks the captured `transmeta-system-rom-20261213.bin` against
SHA-256 `c41bece0836ac298156e0a4451c681d8715af49c8ea1b2df027e83127c5078ce`.
It uses QEMU's standard VGA ROM, SHA-256
`e8fc9e55790dbe3cb31f019a3deb57206ba6c54f5e581adb2ab2677a9d391472`.
PCI identification and resource assignments come from
`results/vaio-c1msx-unattended-20261212/probe-1-xp/Pci.bin`,
SHA-256 `6d167bd3b6ba0427151f33818ece5f09f2abf4ec7d0147b999adba16ae48db4a`,
and the two CMOS captures in section 8. The 32 MiB raw disks are generated
in the build tree, attached in snapshot mode and removed at exit. Neither
the laptop's disk nor any Windows installation is part of this test.

**Upstream x86 trace.** The harness waits for Phoenix's keyboard loop at
G `eea83` and sends an ordinary F1 through the QEMU monitor. POST reports
configuration warnings, including CMOS, floppy and IDE resource errors.
This is an assisted boot. The harness never sets PC, patches guest RAM,
replaces interrupt vectors or writes the firmware. It checks these events
in order, plus the first 15 CMOS reads against the native run.

| Event | Check |
|---|---|
| `fffffff0 → f361b → e0030` | CPU reset, CMOS loop, Transmeta bridge check |
| `a8000 → c0003` | System management handler, then VGA option ROM |
| `eb277 → eb283` | Phoenix prepares AH=02, AL=1, BX=7c00, CX=1, DX=80 and issues INT 13h |
| DMA LBA 0, `eb287 → eb1cf → 7c00` | Signature check, firmware return, first-sector execution on drive 80h |
| DMA LBA 1 | The guest asks the same BIOS service to read CHS 0/0/2 to address 7e00 |
| Positive control | Tag `TM` dispatches to `7e02`, prints `VAIO INT13 PASS` and exits with host status 85 |
| Negative control | Tag `XX` takes the error branch in the first sector, prints `VAIO INT13 FAIL` and exits with status 87. The trace must exclude `7e02` |

### What the platform implements

* **CPU.** The harness sets the Pentium III model's family, model, stepping
  and vendor string to reproduce signature `543` and `GenuineTMx86`. It
  disables the local APIC as on the capture. PIC IRQ1 then delivers the
  keyboard event. Other feature bits, Transmeta leaves and MSRs remain
  incomplete. TCG flushes address translations across SMI and RSM so the
  same addresses can select SMRAM and the banked VGA aperture correctly.
* **Host and memory.** A PC i440FX foundation supplies PAM and SMRAM. The
  BIOS sees `1279:0395/0396/0397` at 00:00.0–2. A narrow geometry model
  presents the first 4 KiB at the 32 and 128 MiB probe addresses during
  function 1's byte-wide configuration cycle at `41h`. Phoenix derives the
  128 MiB layout. The guest sees 112 MiB, reflecting the 16 MiB CMS
  reservation. This is a behavioral model of those probes.
* **RTC and EC.** The i386 RTC starts with captured configuration bytes
  `10..7f`. On this machine `37h` is independent of the PS/2 century alias
  at `32h`. Phoenix reads field `231h` using the descriptor at `f865f`.
  The default alias yielded POST mode 4 and skipped the boot table.
  Controller command `be 88` supplies an eight-byte blank version field.
  Commands `8c` and `8e` after the same prefix consume one byte. Other
  keyboard commands go to QEMU's i8042.
* **Power management.** M7101 at 00:11.0 exposes configuration status and
  enable pairs selected by the SMM table at `a5edc`. Port `b1` latches the
  command, sets status `43h` bit 6 and requests SMI. Phoenix reads and clears
  status in its own code. The model supplies a PM timer at `8008`, byte
  transactions at `8040..8047` and a volatile, initially erased device
  at SMBus address `57h`. The firmware itself initializes 16 bytes through
  `eb297` and `eb61a`. Those bytes are a test fixture. The processor's
  separate Microwire mode ROM remains uncaptured.
* **Storage.** QEMU's legacy PIIX IDE engine and IRQ14/15 back the M5229
  profile at 00:10.0. The model preserves the observed BAR4 assignment
  `1401h` when the BIOS allocator clears it. This leaves the resource
  warning unresolved. The ATA SMART autosave handler reads sector **count**
  for subcommand `d2h`. Phoenix writes `f1h` there while sector number
  is `ffh`. Checking sector number yielded ERR and no boot-sector read.
* **Limits.** The `10b9:1533` ISA profile on the legacy southbridge and
  standard VGA at slot 0c are sufficient for this disk test. Radeon M6,
  USB, CardBus, real EC firmware, power transitions, suspend, migration,
  hotplug and operating-system compatibility remain unverified. This
  experiment demonstrates one cold start per QEMU process.

For RISC-V work, compare the device-visible read order and data, CPU
exceptions and checkpoint state at the same firmware instruction. An
upstream x86 trace cannot validate native speculative rollback, private
register values, the code cache or the optimizer's choice of schedules.

## 10. Cold-reset OS boot and RISC-V frontend validation

Extending `vaio-c1msx` on `qemu-system-tm5` beyond the two-sector seeded test
required removing the remaining boot-time shortcuts (`cold-reset=on`,
`strict=off`, `trace=off`, `bundle-limit=0`) while leaving strict differential
mode (`compare.py`, `boot_sony.py`, `boot_tm5.py`) bit-identical by default
(`cold-reset=off`, `stock-flash-check=on`, `strict=on`, `trace=on`,
`daemon=off`).

### Key TM5800 CMS and platform additions (`strict=off` / `cold-reset=on`)

* **Cold power-on reset (`0x03FF0000`):** Runs the real 2 MiB combined flash
  from the TM5800 reset ROM through bank switching, SHA-1 envelope verification,
  gzip decompression into CMS RAM (`0x8e000`), and Phoenix POST into the boot
  device without seeding CMS state.
* **Protected mode, paging, and V86 mode:** Full 32-bit x86 page-table walker
  (4 KiB + 4 MiB PSE, `CR0.WP`, U/S checks, A/D bits, `#PF` with `CR2` and error
  code), LDT/GDT base selection (`op 0x500`), hardware descriptor privilege /
  type / present validation (`op 0x508/0x518/0x528/0x538` trapping via CMS
  vector 27 / 43 / 44), and `CSR[33]` V86 segmentation bit 1 (`CR0.PE &&
  !EFLAGS.VM`) with `CS.D`/`SS.B` preserved across V86→Ring-0 transitions.
* **TM5800 shadow rollback and `ext[59]` return link:** On trap rollback,
  `tm5_commit_snap` restores only the 32 shadowed registers (`r0..r31`) along
  with `CSR[33]` and segment descriptor state (`csr[16..29]`, `ext[16..21]`),
  preserving unshadowed scratch registers (`r32..r63`, notably `r40` read by
  trap entry `0x11a8bc` to form `#GP(selector & ~3)` error codes). Taken
  `from`-recording JIT branches populate `ext[59] = s->pc + len` so CMS fast
  helpers (`0x000a0820`, `0x000a0920`, `0x000b52b0`) return cleanly to the next
  JIT bundle.
* **x87 / MMX and PCI MMIO:** Added x87 `FXAM` (`op 0x3d8` → `fp_status`),
  2-byte aligned `fp_status`/`fp_control` stores (`op 0x0b4/0x0bc`), byte-accurate
  10-byte stride CMS staging loads/stores for `fnsave`/`frstor` (`0x001838b0`),
  and full 32-bit PCI MMIO (`0xc0000000..0xfff7ffff`) read/write routing for
  VBE linear framebuffers.
* **Board peripherals:** Full 8259A PIC + 8254 PIT + i8042 PS/2 + 16550A COM1 +
  ALi M5229 PCI IDE + ATAPI CD-ROM (with PCI BAR4 bus-master DMA and IRQ14/15)
  and SeaVGABIOS (`vgabios-stdvga.bin`).
* **Machine flags:** `cold-reset`, `stock-flash-check`, `daemon`, `ram-file`
  (plus `send-f1`, `strict`, `trace`, `bundle-limit`).

### Verified cold-reset milestones

| Milestone | Guest & configuration | Result (`qemu-system-tm5 --cold-reset`) |
|---|---|---|
| **M1 (Linux)** | Linux `6.12.20` (`i586`, `CONFIG_MCRUSOE=y`, tarball SHA-256 `230e89b07b0ab82e74f07ecc1bee3105dca81d0ef4a97f900929c407249b6ac7`) + BusyBox `1.37.0` `initramfs` (`boot_linux.py`) | **PASS** (110.30s cold reset to interactive `/bin/sh`) |
| **M2 (Dross `i586`)** | Dross `first-light.{kernel,bundle}` and `selftest.{kernel,bundle}` (`boot_dross.py`) | **PASS** (`first-light`: 69.29s; `selftest`: 301s, **129 passed, 0 failed**, `init: all checks passed`) |
| **M3 (Windows XP)** | Windows XP Professional SP1 (`XRMPFPP_EN`) installer ISO (`boot_winxp.py`) | Reached `"Welcome to Setup."` (289s), NTFS Quick format & HDD install in progress |
| **M4 (RV32 Dross)** | RV32GC + Sv32 CMS frontend (`rv32_cms.py`, `rv32_tm5.py`, `test_tm5_rv32.py`) booting Dross `rv32-check.{kernel,bundle}` | **PASS** (`init: all checks passed`; 93/93 Python tests pass) |

### Planned real-hardware path: hybrid x86 → RV32 CMS with flash-once chainloader

Bringing up the RV32 frontend on the physical VAIO PCG-C1MSX without
re-implementing Phoenix POST, PCI initialization, ACPI/SMM, or recovery
firmware splits naturally into two layers:

1. **Flash-once native TM5 chainloader:** A minimal patch to the stock CMS
   image flashed once to the laptop's ROM that preserves Phoenix POST and
   recovery boot, then loads an updated native TM5 CMS payload from disk,
   serial, or network into CMS RAM before handing off—avoiding repeated flash
   cycles during bring-up.
2. **Hybrid x86 → RV32 frontend:** Boot the machine through Phoenix BIOS in
   standard x86 mode (initializing DRAM, PCI, IDE, VGA, and peripherals), then
   execute a dedicated x86→RV32 transition instruction that hands control to
   the RV32GC + Sv32 translator, disables x86 interrupt/exception delivery,
   and enters the RV32 Dross kernel with the hardware already initialized.
