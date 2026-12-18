# `tools/p95_cc` — Transmeta Crusoe P95 (TM5800 VLIW) GCC 3.0.4 Backend & VLIW Bundler

Clean-room GNU GCC 3.0.4 cross-compiler backend (`p95-transmeta-elf`) paired with a standalone TM5800 VLIW list scheduler, bundler, lossless 249-mnemonic symbolic disassembler/encoder, and multi-TU Ship-of-Theseus linker, matching the compiler architecture fingerprinted from Sony VAIO CMS 4.3.0#7 and Boot ROM in [`docs/P95-GCC-FINGERPRINT.md`](../../docs/P95-GCC-FINGERPRINT.md).

## Components

- `gcc_p95/config/p95/{p95.h, p95-protos.h, p95.c, p95.md, xm-p95.h}` — Genuine GNU GCC 3.0.4 machine description targeting Transmeta Crusoe P95 (TM5800 VLIW):
  - Exact P95 C ABI: `r40..r45` integer args, `r40` return (`r40:r41` 64-bit), `r47` 16B-aligned SP, `r62=%sink`, `r63=%zero`, `s58=%link`, `-fomit-frame-pointer`.
  - Exact empirically recovered `REG_ALLOC_ORDER` supporting Partition 1 (full-reg + `CMIT` + `-mx86-flags`), Partition 2 (`-mpreserve-guest` / `-ffixed-r0..r24` + GCC global register variables `r0..r24`), and Boot ROM (`-mno-commit`).
  - Full RTL support for TM5800 idioms: register-indirect `[rY]` addressing, `ADDI rD, rX, symbol_ref`, `SH1ADD`/`SH2ADD`/`SH3ADD`, `ROL`/`ROR`, `ANDN`, `*andsi3_cc` & `*zero_extract_cc` (`AAND`/`AANDI`), variable shifts via `PVS` (`0x07B`), hardware `IMULS`/`IMULUS` via `[local5+0x8]`, `sibcall` tail calls, `ifcvt` `ASEL*`/`SEL*` + `RET_CC`, `tablejump` (`CASE_VALUES_THRESHOLD = 9`), and Haifa scheduling (`ALU -> LSU = 2`).
- `build_gcc_p95.sh` — Reproducibly downloads & patches GCC 3.0.4 into gitignored `build/gcc-p95/gcc/cc1` (zero proprietary or external tarballs committed to git).
- `p95_symbolic.py` — Lossless 249-mnemonic symbolic TM5800 VLIW disassembler & re-encoder reproducing 100.000000% exact SHA-256 across all 98,500 CMS bundles and 3,320 Boot ROM bundles.
- `p95_as.py` — Standalone P95 VLIW list scheduler with whole-function CFG backward dataflow liveness, sound copy/`r63`-zero propagation, bit-test `asele` folding, ALAP-balanced ALU→LSU release, constant-offset memory disambiguation, bottom-up local temp allocation, `func_mod16` alignment parity, commit-aware RAM LSU selectors, 64-bit/128-bit bundle packing, IRAM `%link` delay-slide relaxation, standalone `MTLR + 3 NOPs + FENCE`, `.p95o` relocatable object output, and `audit_p95_blob()` silicon verifier.
- `p95_ld.py` — Multi-TU linker supporting pinned exact-VA linking, sequential relocatable linking, and Ship-of-Theseus incremental C replacement (in-place with zero-cycle Form-3→Form-0 `alu1` expansion + overflow trampoline).
- `ship_of_theseus.py` — Generates the 17-subsystem symbolic VLIW baseline tree in gitignored `build/`, proves 100.000000% byte-for-byte SHA-256 rebuild (CMS `0.58s`, Boot ROM `0.02s`), and swaps in clean-room C overrides.
- `cms_c_reconstruct.py` — Automated clean-room P95-to-C straight-line symbolic lifter + standalone `Makefile` reconstructed-tree generator sweeping all 1,101 CMS + 40 Boot ROM functions and promoting every GCC 3.0.4-verified 100.0% byte-exact C function (`16` auto-lifted exact functions across `10` CMS subsystems + Boot ROM).
- `cms_c/` — 10 clean-room C modules (`libgcc_mem.c`, `libgcc_arith.c`, `sha1.c`, `bignum.c`, `hal_cpuid.c`, `cms_leaf_exact_p1.c`, `cms_leaf_exact_p2.c`, `tcache_helpers.c`, `cms_utils.c`, `boot_helpers.c`) covering **66 functions** across 10 CMS subsystems + Boot ROM — including **16 functions** (15 CMS + 1 Boot ROM) compiling to **100.000% byte-identical machine code** (0 bytes changed in full-image SHA-256).
- `p95_cc.py` — End-to-end driver (`C -> GCC 3.0.4 p95 cc1 -> p95_as.py -> TM5800 binary`).
- `experiments/byte_match.py` — Compiles 9 real CMS 4.3.0#7 & Boot ROM target functions from clean-room C, verifies bit-for-bit execution equivalence in `tm5/tm5.py`, runs `audit_p95_blob`, and measures exact byte/bundle/opcode match rates.

See [`docs/P95-GCC-FINGERPRINT.md`](../../docs/P95-GCC-FINGERPRINT.md) and [`docs/P95-SHIP-OF-THESEUS.md`](../../docs/P95-SHIP-OF-THESEUS.md).

## Quick Start

```bash
# 1. Build genuine GNU GCC 3.0.4 p95-transmeta-elf cc1 into gitignored build/
bash tools/p95_cc/build_gcc_p95.sh

# 2. Prove 100.000000% byte-for-byte symbolic CMS 4.3.0#7 + Boot ROM SHA-256 rebuild & audit 66 C overrides
python3 tools/p95_cc/ship_of_theseus.py --verify-baseline --verify-c-subsystems

# 3. Auto-reconstruct & make-verify standalone exact-SHA-256 C + symbolic VLIW tree in build/
python3 tools/p95_cc/cms_c_reconstruct.py --build-dir build/cms_reconstructed && make -C build/cms_reconstructed verify

# 4. Run the 9-target CMS/Boot ROM byte-match & tm5.py execution verification experiment
python3 tools/p95_cc/experiments/byte_match.py

# 5. Run full 20-test unit + exact-SHA-256 C-swap + 1024-bit DSA + 23-leaf CPUID + reconstructor tests
python3 -m pytest tools/p95_cc/test_p95_cc.py -v
```
