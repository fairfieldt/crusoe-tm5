# Transmeta Crusoe TM5800 CMS 4.3.0#7 — Subsystem, ABI & Symbol Map

Generated automatically by `tools/cms_lift` from verified local Sony VAIO PCG-C1MSX evidence (`20020207 23:55 official release 4.3.0#7`).
Contains strictly clean-room structural metadata, addresses, ABI measurements, and recovered symbols (zero proprietary binary bytes or decompiled source).

## 1. Binary Profile & Whole-Image Metrics

| Metric | Value |
|---|---|
| Normal / Recovery CMS payload | `0x08e000..0x1aa821` (1,165,345 bytes) |
| Payload SHA-256 | `411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f` |
| Text + IRAM Overlays | `0x08e000..0x179ab0` (98,500 VLIW bundles) |
| `.rodata` + `.data` | `0x179ab0..0x1aa821` (200,049 bytes) |
| `.bss` (runtime hidden RAM) | `0x1aa830..0x2dc6c0` (1,253,008 bytes, ~1.25 MiB) |
| Discovered functions | **2,033** (`1079` direct-call, `706` interpreter handlers, `182` pointer/callback, `66` prologue) |
| Resolved `switch` jump tables | **21** dispatch sites across `.rodata` |
| Recovered named symbols | **91** |
| Stack-frame 16-byte alignment | **495/495** (100.0%) |
| Boot ROM (`F 0x7916c+48`) | `0x046000..0x04d320` (29,472 B, 3,320 bundles, 62 functions, SHA-256 `b889d64d4e49d908…`) |

## 2. P95 C ABI & Three Compile-Time Partitions

CMS 4.3.0#7 is ~80% C (compiled with a late-1990s GCC 2.7–2.95 / EGCS P95 VLIW backend, `-fomit-frame-pointer`, zero C++) and ~20% hand-written P95 VLIW assembly:

- **Arguments**: `r40..r45` (up to 6 integer arguments); **Return value**: `r40`
- **Stack pointer**: `r47` (strictly 16-byte aligned across stack-frame functions)
- **Fixed architectural registers**: `r62 = %sink` (discard destination), `r63 = %zero`, CSR `(0x460, 58) = %link`, CSR `(0x460, 0) = x86 EFLAGS`
- **Shared 5-cycle `%link` delay trampolines** (IRAM overlay 0 at `0x1757e0`):
  - Non-committing slide: `IRAM+0x3e0..0x400` (`0x175bc0..0x175be0`) — 4..0 `NOP | NOP` bundles + `JMP %link`
  - Committing slide: `IRAM+0x410..0x430` (`0x175bf0..0x175c10`) — 4..0 `NOP | NOP | CMIT` bundles + `JMP %link | CMIT`

| ABI Partition | Functions | Register Convention | Primary Subsystems |
|---|---:|---|---|
| **1. Full-reg + `CMIT`** | 482 | Caller-saved `r0..r10, r34..r45`; callee-saved `r11..r33`; `CMIT` ~98–100% | Updater/SHA-1/DSA, x86 Frontend, IR Optimizer, VLIW Scheduler/RegAlloc |
| **2. Guest-preserving (`-ffixed-r0..r24`) + `CMIT`** | 425 | Preserves x86 guest state in `r0..r24`; callee-saved `r25..r33`; temps `r34..r45, r58..r60` | CMS Init, TCache/GC, Nucleus/LongRun, ICE/`dchan_*`, Mode Switch |
| **3. Guest-preserving no-`CMIT`** | 1126 | Hand-written / non-committing VLIW (`CMIT` < 25%); `EAX..EDI` live in `r0..r7` | x86 Runtime Helpers, HAL/CPUID/MSR, x86 Interpreter, x87/MMX, x87 Math, `libgcc`, IRAM Overlays |

## 3. All 17 Subsystems (`0x08e000..0x1aa821`)

| # | Range | Size | Subsystem | Functions | Bundles | Dominant ABI |
|---:|---|---:|---|---:|---:|---|
| 1 | `0x08e000..0x0a0000` | 72.0 KiB | **x86 System / Exception / IRET Runtime Helpers** (`01_x86_runtime`) | 177 | 7,025 | `guest-preserving-no-CMIT` |
| 2 | `0x0a0000..0x0aa000` | 40.0 KiB | **Northbridge PCI / CPUID / MSR / HAL** (`02_hal_cpuid_msr`) | 58 | 3,711 | `guest-preserving-no-CMIT` |
| 3 | `0x0aa000..0x0b2000` | 32.0 KiB | **Flash Updater + SHA-1 + DSA-1024 + Bignum** (`03_updater_crypto`) | 73 | 3,388 | `full-reg+CMIT` |
| 4 | `0x0b2000..0x0b8000` | 24.0 KiB | **CMS Init / x86simb_initialize / Assert / Tag Control** (`04_cms_init`) | 47 | 3,759 | `guest-preserving+CMIT` |
| 5 | `0x0b8000..0x0cc000` | 80.0 KiB | **x86 Translation Frontend / Descriptor Decoder** (`05_x86_frontend`) | 42 | 7,018 | `full-reg+CMIT` |
| 6 | `0x0cc000..0x0e8000` | 112.0 KiB | **IR Optimizer / Trace & Profiling** (`06_ir_optimizer`) | 226 | 9,995 | `full-reg+CMIT` |
| 7 | `0x0e8000..0x0f5000` | 52.0 KiB | **Translation Cache & Epoch GC / GC_VERIFY** (`07_tcache_gc`) | 100 | 5,081 | `guest-preserving+CMIT` |
| 8 | `0x0f5000..0x10c000` | 92.0 KiB | **x86 Interpreter (Hand-Tuned VLIW Assembly)** (`08_x86_interp`) | 801 | 20,737 | `guest-preserving-no-CMIT` |
| 9 | `0x10c000..0x116000` | 40.0 KiB | **x87 / MMX / Complex x86 Emulation Helpers** (`09_x87_mmx_emu`) | 25 | 904 | `guest-preserving-no-CMIT` |
| 10 | `0x116000..0x128000` | 72.0 KiB | **Nucleus / IRAM Loader / LongRun / DRAM / DI / APC** (`10_nucleus_longrun`) | 82 | 9,043 | `guest-preserving+CMIT` |
| 11 | `0x128000..0x14c000` | 144.0 KiB | **VLIW Instruction Scheduler & RegAlloc (sch_*, PDCM)** (`11_scheduler_regalloc`) | 210 | 15,291 | `full-reg+CMIT` |
| 12 | `0x14c000..0x155000` | 36.0 KiB | **IR Atom Emitters + ICE / Debug Channel (dchan_*)** (`12_ir_emit_ice`) | 74 | 3,857 | `guest-preserving+CMIT` |
| 13 | `0x155000..0x164000` | 60.0 KiB | **x86/System Mode Switch & Callback Dispatch** (`13_mode_switch`) | 55 | 5,442 | `guest-preserving+CMIT` |
| 14 | `0x164000..0x174000` | 64.0 KiB | **x87 Transcendental Math Library (FPU Assembly)** (`14_x87_math_lib`) | 21 | 7,461 | `guest-preserving-no-CMIT` |
| 15 | `0x174000..0x1757e0` | 6.0 KiB | **Compiler Runtime Support (libgcc div/mod/64-bit)** (`15_libgcc_runtime`) | 11 | 397 | `guest-preserving-no-CMIT` |
| 16 | `0x1757e0..0x179ab0` | 16.7 KiB | **5 IRAM Overlays + Exception/Dispatch Vectors** (`16_iram_overlays`) | 31 | 1,149 | `guest-preserving-no-CMIT` |
| 17 | `0x179ab0..0x1aa821` | 195.4 KiB | **.rodata + .data (Descriptors, ISA Tables, Jump Tables, Strings, DSA Key)** (`17_rodata_data`) | 0 | 0 | `data` |

## 4. IRAM Overlays (`0x1757e0..0x178850`)

| Overlay | Name | CMS VA Range | Size |
|---:|---|---|---:|
| 0 | `iram0_resident_vectors` | `0x1757e0..0x177730` | 8,016 B |
| 1 | `iram1_dram_copy_a` | `0x177730..0x177a10` | 736 B |
| 2 | `iram2_dram_copy_b` | `0x177a10..0x177d10` | 768 B |
| 3 | `iram3_overlay` | `0x177d10..0x178040` | 816 B |
| 4 | `iram4_longrun_power` | `0x178040..0x178850` | 2,064 B |

## 5. Resolved `switch` Jump Tables

| Table VA | Dispatch PC | Subsystem | Cases | Unique | Index Reg | Target Range |
|---|---|---|---:|---:|---|---|
| `0x17a310` | `0x0bcaf0` | `05_x86_frontend` | 9 | 9 | `r3` | `0x0bcb30..0x0bcda8` |
| `0x17a340` | `0x0bd080` | `05_x86_frontend` | 109 | 104 | `r2` | `0x0bd0c0..0x0c0680` |
| `0x17a500` | `0x0bd130` | `05_x86_frontend` | 19 | 19 | `r3` | `0x0be890..0x0c4390` |
| `0x17a5b0` | `0x0da4e0` | `06_ir_optimizer` | 107 | 21 | `r1` | `0x0da4f0..0x0dae78` |
| `0x17a760` | `0x0db400` | `06_ir_optimizer` | 82 | 17 | `r2` | `0x0db4f0..0x0df358` |
| `0x17a880` | `0x0df0d0` | `06_ir_optimizer` | 10 | 9 | — | `0x0df120..0x0df358` |
| `0x17a900` | `0x0e6880` | `06_ir_optimizer` | 11 | 11 | `r40` | `0x0e6890..0x0e6b90` |
| `0x17a930` | `0x0e6c80` | `06_ir_optimizer` | 11 | 11 | `r40` | `0x0e6cb8..0x0e6f28` |
| `0x17aed0` | `0x0eefa0` | `07_tcache_gc` | 11 | 7 | `r60` | `0x0ef070..0x0ef198` |
| `0x17f7a0` | `0x10bb20` | `08_x86_interp` | 10 | 9 | `r40` | `0x10bbc0..0x10be10` |
| `0x17fb90` | `0x1245e0` | `10_nucleus_longrun` | 31 | 14 | `r37` | `0x1245f0..0x124880` |
| `0x180fe0` | `0x143770` | `11_scheduler_regalloc` | 16 | 12 | — | `0x143b48..0x143ea8` |
| `0x1810f0` | `0x14c800` | `12_ir_emit_ice` | 14 | 9 | `r2` | `0x14c810..0x14c9d0` |
| `0x181130` | `0x14ce10` | `12_ir_emit_ice` | 15 | 13 | `r60` | `0x14cea0..0x14d2b8` |
| `0x1831e0` | `0x155cb0` | `13_mode_switch` | 56 | 24 | `r38` | `0x155df0..0x1569e8` |
| `0x1832c0` | `0x155dd0` | `13_mode_switch` | 55 | 23 | `r37` | `0x1562c0..0x156d20` |
| `0x1833a0` | `0x159670` | `13_mode_switch` | 45 | 31 | `r36` | `0x1596d0..0x15a338` |
| `0x183460` | `0x15b160` | `13_mode_switch` | 44 | 4 | `r35` | `0x15b0c8..0x15b260` |
| `0x183d5c` | `0x11a920` | `10_nucleus_longrun` | 256 | 33 | `r48` | `0x0ba840..0x0bc960` |
| `0x1a688c` | `0x163590` | `13_mode_switch` | 10 | 10 | — | `0x15f7e8..0x161338` |
| `0x1a6890` | `0x163460` | `13_mode_switch` | 9 | 9 | — | `0x15f7e8..0x161338` |

## 6. Key Recovered Data Structures

### `bignum_t` (16 bytes)
- Reference VAs: `0x179ed0`, `0x179ee0`, `0x179ef0`, `0x179f00`
- `+0x00`: `uint32_t capacity`
- `+0x04`: `uint32_t length`
- `+0x08`: `int32_t sign`
- `+0x0c`: `uint32_t * limbs`

### `sha1_ctx_t` (20 bytes)
- Reference VAs: `0x0ae690`
- `+0x00`: `uint32_t[5] h` — IV 0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0

### `x86_opcode_desc_t` (40 bytes)
- Reference VAs: `0x18415c`
- `+0x00`: `uint32_t kind` — 0=leaf/aux, 1=0F-escape, 2=0x67-addr, 3=ModRM-group, 5=0x66-opsize
- `+0x04`: `uint32_t target_or_subtable`
- `+0x08..0x27`: `uint32_t[8] decode_attrs`

### `updater_selector_state_t` (16 bytes)
- Reference VAs: `0x1bc924`, `0x1bc934`, `0x1bc944`, `0x1bc954`, `0x1bc964`
- `+0x00..0x0f`: `uint32_t[4] selector_words` — Normal, Recovery, OEM, Boot, Write-Cycle mailbox slots

### `gc_attack_block_t / gc_tblock_t / gc_tcache_t` (variable / inferred)
- Reference VAs: `0x0ec540`, `0x0f09c8`, `0x0f16a0`, `0x0f2e80`
- `+inferred`: `gc_common gc.common.tblock / phys_page_map[] / tcp[] / logue / num_active_bytes / num_free_bytes`

## 7. Recovered Named Symbols

| VA | Symbol | Subsystem | ABI Mode | Frame | Leaf | Callers | Provenance |
|---|---|---|---|---:|---|---:|---|
| `0x0a0f70` | `nb_pci_write` | `02_hal_cpuid_msr` | `guest-preserving-no-CMIT` | 16B | no | 12 | string: NB Write |
| `0x0a1450` | `nb_pci_read_port` | `02_hal_cpuid_msr` | `guest-preserving-no-CMIT` | 48B | no | 15 | string: NB Read port |
| `0x0a4558` | `nb_pci_read_cs_eip` | `02_hal_cpuid_msr` | `guest-preserving-no-CMIT` | 32B | no | 1 | string: NB Read cs:eip |
| `0x0a46c8` | `nb_pci_read_val` | `02_hal_cpuid_msr` | `guest-preserving-no-CMIT` | 32B | no | 1 | string: NB Read read val |
| `0x0a6820` | `cpuid_handler` | `02_hal_cpuid_msr` | `guest-preserving-no-CMIT` | 16B | no | 2 | x86 opcode 0F A2 shared target |
| `0x0a74e0` | `rdmsr_realtime_handler` | `02_hal_cpuid_msr` | `guest-preserving-no-CMIT` | 32B | no | 1 | string: RDMSR RealTime1..5 |
| `0x0aa6f8` | `flash_unprotect_clear_47c` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 1 | OEM+0x424 bit2 -> 0x47c clear 0x4000 |
| `0x0aa790` | `flash_unprotect_set_47c` | `03_updater_crypto` | `guest-preserving+CMIT` | 0B | yes | 2 | OEM+0x424 bit2 -> 0x47c set 0x4000 |
| `0x0aaeb0` | `bignum_assert` | `03_updater_crypto` | `guest-preserving+CMIT` | 0B | no | 35 | DSA/bignum assertion check (calls abort on 0) |
| `0x0aaed8` | `bignum_alloc` | `03_updater_crypto` | `full-reg+CMIT` | 16B | no | 18 | DSA/bignum bump-arena allocator (0x1bc978) |
| `0x0aaf80` | `bignum_free` | `03_updater_crypto` | `full-reg+CMIT` | 16B | no | 16 | DSA/bignum LIFO arena release (0x1bc978) |
| `0x0ab010` | `updater_hash_capsule` | `03_updater_crypto` | `full-reg+CMIT` | 0B | no | 1 | calls sha1_init/compress/final |
| `0x0ac860` | `updater_parse_capsule` | `03_updater_crypto` | `full-reg+CMIT` | 0B | no | 3 | capsule magic/header parser |
| `0x0ae420` | `sha1_compress` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 2 | SHA-1 80-round block compression |
| `0x0ae690` | `sha1_init` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 1 | SHA-1 IV initializer (0x67452301..) |
| `0x0ae700` | `sha1_final` | `03_updater_crypto` | `full-reg+CMIT` | 32B | no | 1 | SHA-1 padding & final compression |
| `0x0ae840` | `dsa_verify` | `03_updater_crypto` | `full-reg+CMIT` | 64B | no | 1 | DSA-1024 signature verifier |
| `0x0aec80` | `bignum_cmp_abs` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 4 | unsigned bignum magnitude compare |
| `0x0aed68` | `bignum_one` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 5 | initialize bignum to constant 1 |
| `0x0aedb0` | `bignum_copy` | `03_updater_crypto` | `full-reg+CMIT` | 16B | no | 9 | copy bignum dst <- src |
| `0x0aee90` | `bignum_trim` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 4 | strip leading zero limbs / normalize length |
| `0x0aef40` | `bignum_shift_left` | `03_updater_crypto` | `full-reg+CMIT` | 32B | no | 2 | in-place left shift bignum by k bits |
| `0x0af068` | `bignum_shift_right` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 1 | in-place right shift bignum by k bits |
| `0x0af160` | `bignum_times_step` | `03_updater_crypto` | `full-reg+CMIT` | 16B | no | 2 | limb multiply-accumulate step (MMX IMULUS) |
| `0x0af4e0` | `bignum_plus_absolute` | `03_updater_crypto` | `full-reg+CMIT` | 48B | no | 0 | unsigned bignum addition |
| `0x0af770` | `bignum_minus_absolute` | `03_updater_crypto` | `full-reg+CMIT` | 32B | no | 0 | unsigned bignum subtraction |
| `0x0af9b0` | `bignum_plus` | `03_updater_crypto` | `full-reg+CMIT` | 32B | no | 1 | signed bignum addition dst = a + b |
| `0x0afb90` | `bignum_minus` | `03_updater_crypto` | `full-reg+CMIT` | 32B | no | 2 | signed bignum subtraction dst = a - b |
| `0x0afd30` | `bignum_times` | `03_updater_crypto` | `full-reg+CMIT` | 48B | no | 9 | schoolbook bignum multiplication dst = a * b |
| `0x0afe90` | `bignum_less_shifted` | `03_updater_crypto` | `full-reg+CMIT` | 0B | yes | 2 | compare a < (b << shift_limbs) |
| `0x0aff60` | `bignum_minus_scaled` | `03_updater_crypto` | `full-reg+CMIT` | 32B | no | 2 | subtract shifted bignum in-place |
| `0x0b0140` | `bignum_divide` | `03_updater_crypto` | `full-reg+CMIT` | 96B | no | 11 | Knuth D-style bignum division (q, r) = divmod(a, b) |
| `0x0b0b30` | `bignum_exp_rem` | `03_updater_crypto` | `full-reg+CMIT` | 64B | no | 2 | modular exponentiation dst = base^exp mod m |
| `0x0b0f60` | `bignum_gcd` | `03_updater_crypto` | `full-reg+CMIT` | 128B | no | 1 | extended Euclidean bignum GCD |
| `0x0b1398` | `bignum_inverse_rem` | `03_updater_crypto` | `full-reg+CMIT` | 48B | no | 1 | modular multiplicative inverse dst = a^-1 mod m |
| `0x0b33e0` | `cms_assert_restart` | `04_cms_init` | `guest-preserving+CMIT` | 0B | yes | 1 | string: Assert fired ... restarting CMS |
| `0x0e4320` | `cms_trace_open` | `06_ir_optimizer` | `full-reg+CMIT` | 48B | no | 1 | string: /tmp/cms_trace |
| `0x0ec540` | `gc_verify_attack_block` | `07_tcache_gc` | `guest-preserving+CMIT` | 80B | no | 1 | string: GC_VERIFY ERROR: Attack block |
| `0x0ed728` | `gc_take_epoch` | `07_tcache_gc` | `guest-preserving+CMIT` | 64B | no | 1 | string: Took an epoch |
| `0x0eed80` | `gc_verify_unassigned_block` | `07_tcache_gc` | `guest-preserving+CMIT` | 32B | no | 1 | string: GC_VERIFY ERROR: Unassigned block |
| `0x0f09c8` | `gc_verify_logue_block` | `07_tcache_gc` | `guest-preserving+CMIT` | 80B | no | 1 | string: GC_VERIFY ERROR: Logue block |
| `0x0f16a0` | `gc_verify_tblock` | `07_tcache_gc` | `guest-preserving+CMIT` | 112B | no | 1 | string: GC_VERIFY ERROR: Tblock block |
| `0x0f2e80` | `gc_verify_tcache_block` | `07_tcache_gc` | `guest-preserving+CMIT` | 96B | no | 1 | string: GC_VERIFY ERROR: Tcache block |
| `0x116210` | `nuc_initialize` | `10_nucleus_longrun` | `full-reg+CMIT` | 0B | no | 0 | string: Test of demon_printf_0() in nuc_initialize |
| `0x11b700` | `iram_load_overlay` | `10_nucleus_longrun` | `guest-preserving+CMIT` | 0B | yes | 8 | loads 5 IRAM overlays via CSR 0x4e0:51 |
| `0x120640` | `di_configure_dram` | `10_nucleus_longrun` | `guest-preserving+CMIT` | 0B | no | 4 | string: DI warning: HOLD time / overclocking |
| `0x1236f0` | `apc_configure_longrun` | `10_nucleus_longrun` | `guest-preserving+CMIT` | 112B | no | 1 | string: APC warning: CD configuration |
| `0x1289b8` | `sch_new_label` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 3 | string: sch_new_label: WARNING |
| `0x128a10` | `sch_no_atoms` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 15 | string: sch_no_atoms: WARNING |
| `0x128ae0` | `sch_no_atoms_128ae0` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 10 | auto-string: '\nsch_no_atoms: WARNING: Out of atom space.' |
| `0x12a3e0` | `sch_vn_init` | `11_scheduler_regalloc` | `full-reg+CMIT` | 16B | no | 2 | string: sch_vn_init: WARNING |
| `0x12b938` | `sch_no_heap` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 1 | string: sch_no_heap: WARNING |
| `0x12d180` | `sch_no_heap_12d180` | `11_scheduler_regalloc` | `full-reg+CMIT` | 80B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x135400` | `sch_no_register` | `11_scheduler_regalloc` | `full-reg+CMIT` | 16B | no | 2 | string: sch_no_register: WARNING |
| `0x136da0` | `sch_no_heap_136da0` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 32 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x137490` | `sch_no_heap_137490` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 3 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x138160` | `sch_no_heap_138160` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 3 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x138a88` | `sch_no_heap_138a88` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x139b68` | `sch_reduce_height_init` | `11_scheduler_regalloc` | `full-reg+CMIT` | 16B | no | 1 | string: sch_reduce_height_init: WARNING |
| `0x13dee0` | `sch_pdcm_transform` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 1 | string: PDCM transform done |
| `0x13e760` | `sch_no_heap_13e760` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x13f4e0` | `sch_unaligned_fp_aliasing` | `11_scheduler_regalloc` | `full-reg+CMIT` | 32B | no | 1 | string: sch_unaligned_fp_aliasing: WARNING |
| `0x13f760` | `sch_no_heap_13f760` | `11_scheduler_regalloc` | `full-reg+CMIT` | 0B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x140530` | `sch_no_heap_140530` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x141f80` | `sch_out_of_protection_registers` | `11_scheduler_regalloc` | `full-reg+CMIT` | 80B | no | 1 | string: sch_out_of_protection_registers: WARNING |
| `0x1454b8` | `sch_no_heap_1454b8` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x146158` | `sch_no_aliases` | `11_scheduler_regalloc` | `full-reg+CMIT` | 48B | no | 1 | string: sch_no_aliases: WARNING |
| `0x147e40` | `sch_no_heap_147e40` | `11_scheduler_regalloc` | `full-reg+CMIT` | 64B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x1480c8` | `sch_no_heap_1480c8` | `11_scheduler_regalloc` | `full-reg+CMIT` | 16B | no | 1 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x1482a8` | `sch_no_heap_1482a8` | `11_scheduler_regalloc` | `full-reg+CMIT` | 128B | no | 7 | auto-string: '\nsch_no_heap: WARNING: Out of heap space.' |
| `0x14d870` | `ir_emit_atom_alt` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 0B | yes | 146 | IR atom emitter helper |
| `0x14d900` | `ir_emit_atom` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 0B | yes | 499 | Primary IR atom emitter |
| `0x1502d0` | `ice_initialize_nb` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 0B | no | 2 | string: ice_initialize_nb |
| `0x150e90` | `ice_entry_packetpoll_nb` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 16B | no | 2 | string: ice_entry_packetpoll_nb |
| `0x152d78` | `dchan_read` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 80B | no | 3 | string: dchan_read called |
| `0x153040` | `dchan_write` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 80B | no | 2 | string: dchan_write called |
| `0x153288` | `dchan_reset_connection` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 32B | no | 4 | string: dchan_reset_connection |
| `0x153438` | `dchan_read_packet` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 80B | no | 5 | string: read pkt size/data/cksm |
| `0x1539a0` | `dchan_write_packet` | `12_ir_emit_ice` | `guest-preserving+CMIT` | 0B | no | 7 | string: write reset / write timeout |
| `0x1738c0` | `__udivdi3` | `14_x87_math_lib` | `guest-preserving+CMIT` | 128B | no | 1 | 64-bit unsigned division (tail-calls __udivmoddi4 at 0x1738d0) |
| `0x174928` | `__divsi3` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 0B | yes | 46 | 32-bit signed division (fast 7-bit + SHLD|CATNE20 restoring) |
| `0x174b20` | `__umodsi3` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 0B | yes | 12 | 32-bit unsigned modulo (fast 7-bit + SHLD|CATNE20 restoring) |
| `0x174cd0` | `__udivsi3` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 0B | yes | 26 | 32-bit unsigned division (fast 7-bit + SHLD|CATNE20 restoring) |
| `0x174e80` | `__muldi3` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 16B | yes | 0 | 64-bit integer multiplication (shift-and-add loop) |
| `0x174f60` | `__divdi3` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 48B | yes | 1 | 64-bit signed division |
| `0x175200` | `__moddi3` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 48B | yes | 1 | 64-bit signed modulo |
| `0x175480` | `__get_cms_version_ptr` | `15_libgcc_runtime` | `guest-preserving+CMIT` | 0B | yes | 2 | returns pointer from global 0x1a89c8 |
| `0x1754b0` | `cms_memcpy` | `15_libgcc_runtime` | `guest-preserving+CMIT` | 0B | yes | 4 | 32-bit word-aligned fast memcpy with byte fallback |
| `0x175560` | `cms_memset` | `15_libgcc_runtime` | `guest-preserving+CMIT` | 0B | yes | 25 | 32-bit word-broadcast fast memset with byte fallback |
| `0x175620` | `cms_memmove` | `15_libgcc_runtime` | `guest-preserving+CMIT` | 0B | yes | 4 | overlap-safe memmove (backward copy when overlapping) |
| `0x175740` | `cms_strlen` | `15_libgcc_runtime` | `guest-preserving-no-CMIT` | 0B | yes | 1 | 2x-unrolled hand-tuned VLIW strlen |
