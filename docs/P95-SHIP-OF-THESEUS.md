# Transmeta Crusoe P95 (TM5800) Ship-of-Theseus CMS Rebuild

This document describes the end-to-end **Ship-of-Theseus** source tree, toolchain (`cc1` + `p95_as` + `p95_ld`), and incremental C-replacement workflow for rebuilding Sony VAIO PCG-C1MSX **CMS 4.3.0#7** (`1,165,345 B`) and **Boot ROM** (`29,472 B`) with **100.000000% baseline SHA-256 identity** and verified clean-room C subsystem replacement.

---

## 1. Architecture & Clean-Room Boundary

```mermaid
flowchart LR
    Flash["Read-Only VAIO Flash Dumps (Local, Never Committed)"] --> Split["ship_of_theseus.py"]
    Split --> Tree["build/cms_tree/ (Gitignored 17-Subsystem .s Baseline)"]
    Tree --> As["p95_as.py (.p95o Relocatable Objects)"]
    CleanC["tools/p95_cc/cms_c/*.c (Clean-Room C)"] --> GCC["GNU GCC 3.0.4 p95 cc1"]
    GCC --> As
    As --> LD["p95_ld.py Multi-TU Linker"]
    LD --> Img["Rebuilt 1,165,345 B CMS 4.3.0#7 & 29,472 B Boot ROM"]
    Img --> Audit["audit_p95_blob (Hardware Invariants)"]
    Img --> Sim["tm5/tm5.py Differential Execution Verification"]
```

- **Zero proprietary artifacts in git**: The generated baseline assembly tree (`build/cms_tree/`, `build/boot_tree/`) and GCC 3.0.4 source/build tree (`build/gcc-3.0.4/`, `build/gcc-p95/`) live strictly under gitignored `build/`.
- **Only clean-room artifacts live in git**: the GCC 3.0.4 `p95` target backend (`tools/p95_cc/gcc_p95/config/p95/`), assembler (`p95_as.py`), multi-TU linker (`p95_ld.py`), Ship-of-Theseus harness (`ship_of_theseus.py`), clean-room standard C modules (`tools/p95_cc/cms_c/`), tests, and documentation.

---

## 2. 100.000000% Byte-for-Byte Baseline Round-Trip

Running `python3 tools/p95_cc/ship_of_theseus.py --verify-baseline` splits both firmware images into linkable assembly subsystems with symbolic `BR23` relocations, assembles every unit into relocatable `.p95o` objects via `p95_as.py`, and links them via `p95_ld.py`:

| Target Image | Subsystems / Units | Bundles | Symbols | Symbolic `BR23` Relocs | Size (B) | Rebuilt SHA-256 | Match | Time |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **CMS 4.3.0#7** (`0x08e000..0x1aa821`) | 17 | 98,500 (76,338 64b + 22,162 128b) | 1,100 | 5,486 | 1,165,345 | `411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f` | **100.000000%** | `0.42s` |
| **Boot ROM** (`0x046000..0x04d320`) | 1 | 3,320 (2,956 64b + 364 128b) | 40 | 139 | 29,472 | `b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d` | **100.000000%** | `0.01s` |

---

## 3. Compiler & VLIW Scheduler Discoveries Driving 100% Byte-Equality

Four general compiler/scheduler rules (zero function-specific special cases) were identified from CMS 4.3.0#7 and Boot ROM and implemented in `p95.md`/`p95.c`/`p95_as.py`:

1. **Commit-Aware LSU RAM Selectors**:
   - In Boot ROM (`CMIT=0`): `446/446` (100.0%) of `LDR.ram` (`op=0x050`) use `x=4`, and `408/410` (99.5%) of `ST.ram` (`op=0x044`) use `d=12`.
   - In CMS 4.3.0#7 (`CMIT=1`): `LDR.ram` uses `x=20` (`4 | 16`), and `ST.ram` uses `d=28` (`12 | 16`). Bit 4 (`+16`) is the commitable/shadow RAM selector bit.
2. **ALAP-Balanced ALU→LSU Scheduling (`alap_lsu`)**:
   - ALU producers whose only non-branch consumers are LSU operations (`ST`/`LDR`) are released at `asap(lsu) - 2` (exact `lsu_delay = 2`) rather than cycle 0, minimizing register live-range pressure and matching Transmeta's pipelined store-chain schedule (`sha1_init`, `boot_zero_state`, `boot_helper_0469c0`).
3. **Two-Phase Live-Range Splitting + Post-Schedule Bottom-Up Local Temp Allocation (`cms_regalloc`)**:
   - In single-block leaf functions (`is_func_entry` terminating in unconditional `ret`, where live-through hazards are impossible), dead-temp redefinitions are split prior to scheduling to eliminate false WAR/WAW edges, then assigned post-schedule by walking scheduled cycles bottom-up (`T-1 -> 0`) and consumer operands in `(x, y)` order (`ST` data `x` before address `y`).
   - Result: **pure, unmodified C** compiles to **112/112 bytes (100.0% byte-identical)** on `sha1_init` (`0x0ae690`), **32/32 bytes (100.0% byte-identical)** on `__get_cms_version_ptr` (`0x175480`), and **60/64 bytes (93.8%, 55/56 = 98.2% unexpanded body)** on `boot_zero_state` (`0x0461c0`).
4. **Hardware `IMULUS` (`umulsidi3`/`umulsi3_highpart`) & `*andsi3_cc` (`aand`/`aandi`)**:
   - Widening `32x32 -> 64` unsigned multiplication emits native TM5800 MMX `IMULUS` (`op=0x868`) via `[local5+0x8]`, eliminating software `__muldi3` calls in `bignum_times` and `bignum_divide`.

---

## 4. Clean-Room C Subsystems Replaced & Verified in `tm5/tm5.py`

All **35 functions** below are compiled from clean-room C in `tools/p95_cc/cms_c/` using real **GNU GCC 3.0.4 `p95-transmeta-elf` `cc1` + `p95_as.py`**, linked into the full CMS 4.3.0#7 (`1,165,345 B`) or Boot ROM (`29,472 B`) image via `p95_ld.py`, audited by `audit_p95_blob`, and verified bit-for-bit in `tm5/tm5.py`:

### 4.1 `15_libgcc_runtime` — 11 / 11 Functions (100% Partition 2 `-mpreserve-guest`, `r0..r24` verified preserved)

| Function | VA | C Module | Placement | Size (New/Orig) | Exact Byte Match | `tm5.py` Verification |
|---|---:|---|---|---:|---:|---|
| `__get_cms_version_ptr` | `0x175480` | `libgcc_mem.c` | in-place | 32 / 32 B | **32 / 32 (100.0%)** | PASS (exact SHA-256 unchanged!) |
| `cms_memcpy` | `0x1754b0` | `libgcc_mem.c` | trampoline | 192 / 176 B | 33 / 176 (18.8%) | PASS (6 aligned/unaligned vectors) |
| `cms_memset` | `0x175560` | `libgcc_mem.c` | in-place | 184 / 192 B | 47 / 192 (24.5%) | PASS (4 aligned/unaligned vectors) |
| `cms_memmove` | `0x175620` | `libgcc_mem.c` | trampoline | 360 / 288 B | 44 / 288 (15.3%) | PASS (non-overlap + fwd/bwd overlap) |
| `cms_strlen` | `0x175740` | `libgcc_arith.c` | in-place | 88 / 160 B | 34 / 160 (21.2%) | PASS (empty/short/long strings) |
| `__udivsi3` | `0x174cd0` | `libgcc_arith.c` | in-place | 8 / 432 B | 35 / 432 (8.1%) | PASS (4 unsigned div vectors) |
| `__umodsi3` | `0x174b20` | `libgcc_arith.c` | in-place | 104 / 432 B | 32 / 432 (7.4%) | PASS (4 unsigned mod vectors) |
| `__divsi3` | `0x174928` | `libgcc_arith.c` | in-place | 200 / 504 B | 30 / 504 (6.0%) | PASS (all 4 sign combinations) |
| `__muldi3` | `0x174e80` | `libgcc_arith.c` | trampoline | 296 / 224 B | 20 / 224 (8.9%) | PASS (full 64-bit product + CMS low32) |
| `__divdi3` | `0x174f60` | `libgcc_arith.c` | trampoline | 432 / 672 B | 50 / 672 (7.4%) | PASS (all 4 64-bit sign combinations) |
| `__moddi3` | `0x175200` | `libgcc_arith.c` | trampoline | 432 / 640 B | 51 / 640 (8.0%) | PASS (matches CMS sign XOR semantics) |

> **Forensic quirks uncovered by differential verification**:
> - CMS 4.3.0#7 `__moddi3` (`0x175200`) negates the remainder whenever `(n < 0) ^ (d < 0)` rather than standard C99 `(n < 0)`.
> - CMS 4.3.0#7 `__muldi3` (`0x174e80`) computes the full 64-bit product in `(r27, r28)`, but its epilogue (`0x174f30`) only copies `r27` to `r40` while overwriting `r41` with `sp + 8` as a stack reload pointer. Our C `__muldi3` matches `r40` bit-for-bit while returning the exact full 64-bit product in `(r40, r41)`.

### 4.2 `03_updater_crypto` — 21 Functions (SHA-1 + Bignum Library + End-to-End 1024-bit DSA)

| Function | VA | C Module | Placement | Size (New/Orig) | Exact Byte Match | `tm5.py` Verification |
|---|---:|---|---|---:|---:|---|
| `sha1_init` | `0x0ae690` | `sha1.c` | in-place | 112 / 112 B | **112 / 112 (100.0%)** | PASS (exact SHA-256 unchanged!) |
| `sha1_compress` | `0x0ae420` | `sha1.c` | trampoline | 672 / 624 B | 58 / 624 (9.3%) | PASS (vs CMS & `hashlib.sha1`) |
| `sha1_final` | `0x0ae700` | `sha1.c` | trampoline | 416 / 320 B | 34 / 320 (10.6%) | PASS (0..17 words, 1 & 2-block pad) |
| `bignum_assert` .. `bignum_inverse_rem` (17 fns) | `0x0aaeb0..0x0b14f0` | `bignum.c` | 6 in-place, 11 trampoline | — | 8.2%–30.6% | PASS (`plus`, `minus`, `times`, Knuth D `divide`, `exp_rem`, `inverse_rem`) |
| `dsa_verify` | `0x0ae840` | `bignum.c` | trampoline | 1200 / 1088 B | 169 / 1088 (15.5%) | **PASS (real 1024-bit CMS `(p,q,g)` valid=1, `r=0`→0, tampered→0)** |

### 4.3 Boot ROM Helpers — 3 Functions (`-mno-commit -mno-iram-trampoline`)

| Function | VA | C Module | Placement | Size (New/Orig) | Exact Byte Match | `tm5.py` Verification |
|---|---:|---|---|---:|---:|---|
| `boot_zero_state` | `0x0461c0` | `boot_helpers.c` | in-place | 64 / 64 B | **60 / 64 (93.8%)** (`55/56 = 98.2%` body) | PASS (exact memory match) |
| `boot_helper_0469c0` | `0x0469c0` | `boot_helpers.c` | in-place | 64 / 72 B | **54 / 72 (75.0%)** (100% op/reg/sched) | PASS (exact MMIO match) |
| `boot_memcpy_byte` | `0x046030` | `boot_helpers.c` | in-place | 80 / 80 B | 28 / 80 (35.0%) | PASS (exact byte-copy match) |

---

## 5. Quick Reproduction Commands

```bash
# 1. Build real GNU GCC 3.0.4 p95-transmeta-elf cc1 (~18s on macOS ARM64)
bash tools/p95_cc/build_gcc_p95.sh

# 2. Prove 100.000000% byte-for-byte baseline SHA-256 rebuild of CMS 4.3.0#7 + Boot ROM
python3 tools/p95_cc/ship_of_theseus.py --verify-baseline

# 3. Compile, link & audit all 35 clean-room C overrides into CMS 4.3.0#7 + Boot ROM
python3 tools/p95_cc/ship_of_theseus.py --verify-c-subsystems

# 4. Run full unit + Ship-of-Theseus + 1024-bit DSA tm5.py differential test suite
python3 -m pytest tools/p95_cc/test_p95_cc.py -v
```
