# `tools/p95_cc` — Transmeta Crusoe P95 (TM5800 VLIW) GCC 3.0.4 Backend & VLIW Bundler

Clean-room GNU GCC 3.0.4 cross-compiler backend (`p95-transmeta-elf`) paired with a standalone TM5800 VLIW list scheduler, bundler, and assembler (`p95_as.py`), matching the compiler architecture fingerprinted from Sony VAIO CMS 4.3.0#7 and Boot ROM in [`docs/P95-GCC-FINGERPRINT.md`](../../docs/P95-GCC-FINGERPRINT.md).

## Components

- `gcc_p95/config/p95/{p95.h, p95-protos.h, p95.c, p95.md, xm-p95.h}` — Genuine GNU GCC 3.0.4 machine description targeting Transmeta Crusoe P95 (TM5800 VLIW):
  - Exact P95 C ABI: `r40..r45` integer args, `r40` return (`r40:r41` 64-bit), `r47` 16B-aligned SP, `r62=%sink`, `r63=%zero`, `s58=%link`, `-fomit-frame-pointer`.
  - Exact empirically recovered `REG_ALLOC_ORDER` supporting both Partition 1 (full-reg + `CMIT` + `-mx86-flags`), Partition 2 (`-mpreserve-guest` / `-ffixed-r0..r24`), and Boot ROM (`-mno-commit`).
  - Full RTL support for TM5800 idioms: register-indirect `[rY]` addressing, `SH1ADD`/`SH2ADD`/`SH3ADD`, `ROL`/`ROR`, `ANDN`, variable shifts via `PVS` (`0x07B`), `IMULS` via `[local5+0x8]` (activating `expmed.c` magic division + `expand_mult_highpart_adjust` and `synth_mult`), `sibcall` tail calls, `ifcvt` `ASEL*`/`SEL*` + `RET_CC`, `tablejump` (`CASE_VALUES_THRESHOLD = 9`), and Haifa scheduling (`ALU -> LSU = 2`).
- `build_gcc_p95.sh` — Reproducibly downloads & patches GCC 3.0.4 into gitignored `build/gcc-p95/gcc/cc1` (zero proprietary or external tarballs committed to git).
- `p95_as.py` — Standalone P95 VLIW list scheduler, 64-bit/128-bit bundle packer, 16-byte zero-cycle alignment expander, IRAM `%link` delay-slide relaxer (`IRAM+0x410..0x430` / `0x3e0..0x400`), standalone `MTLR + 3 NOPs + FENCE` emitter, and `audit_p95_blob()` silicon verifier.
- `p95_cc.py` — End-to-end driver (`C -> GCC 3.0.4 p95 cc1 -> p95_as.py -> TM5800 binary`).
- `experiments/byte_match.py` — Compiles 9 real CMS 4.3.0#7 & Boot ROM target functions from clean-room C, verifies bit-for-bit execution equivalence in `tm5/tm5.py`, runs `audit_p95_blob`, and measures exact byte/bundle/opcode match rates.

## Quick Start

```bash
# 1. Build genuine GNU GCC 3.0.4 p95-transmeta-elf cc1 into gitignored build/
bash tools/p95_cc/build_gcc_p95.sh

# 2. Compile a C file to verified TM5800 VLIW machine code
python3 tools/p95_cc/p95_cc.py input.c -O2 --audit -o build/out.bin

# 3. Run the 9-target CMS/Boot ROM byte-match & tm5.py execution verification experiment
python3 tools/p95_cc/experiments/byte_match.py

# 4. Run unit & integration tests
python3 -m pytest tools/p95_cc/test_p95_cc.py
```
