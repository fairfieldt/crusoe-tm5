# Transmeta Crusoe P95 (TM5800) GCC Compiler Fingerprinting

Forensic compiler identification of the toolchain that built Sony VAIO PCG-C1MSX **CMS 4.3.0#7** (`20020207 23:55 official release 4.3.0#7`, `0x08e000..0x1aa821`, SHA-256 `411dd08c3ffa08c20a871f460223112f94e4d0b65d3eace758ccc6741ce63d0f`) and its companion **Boot ROM** (`0x046000..0x04d320`, SHA-256 `b889d64d4e49d908cc7969c5db3f34c80891486fb9c00e303111b3a45821ee1d`).

All observations below were measured directly from verified read-only local flash captures via `tools/cms_lift/`. Only clean-room structural measurements, virtual addresses, histograms, and short illustrative instruction patterns are recorded here.

---

## 1. Executive Conclusion

CMS 4.3.0#7 and the TM5800 Boot ROM were compiled by a **Transmeta P95 fork of GNU GCC 3.0.x (or late-2000/2001 GCC 2.96/3.0 branch)** paired with a **custom Transmeta P95 VLIW backend, superblock scheduler, and bundler/assembler**:

- **Undeniably GNU GCC middle-end & runtime**:
  1. Verbatim 256-byte GNU `libgcc2.c` `__clz_tab` table at `0x1835a4`, referenced at exactly 3 sites inside `__udivmoddi4` (`0x1739e0`, `0x173be8`, `0x173e60`) via `longlong.h`'s fallback `count_leading_zeros` and `udiv_qrnnd`.
  2. Verbatim GNU `expmed.c` (`expand_divmod` / `choose_multiplier` / `expand_mult_highpart_adjust`) magic-constant division at 19 sites in CMS and 4 sites in Boot ROM (`0x51eb851f`, `0x66666667`, `0x55555556`, `0x10624dd3`), including the unmistakable GCC `expand_mult_highpart_adjust` idiom (`SAR 31; AND magic; IMULS; ADD hi`) that synthesizes unsigned `umulsi3_highpart` from TM5800's signed `IMULS`.
  3. GNU `stmt.c` switch jump-table emission (`21` tables, `CASE_VALUES_THRESHOLD = 9`, density down to `0.21`) and `combine.c` idiom recognition (`ROL`, `ANDN`, `SH1ADD`/`SH2ADD`/`SH3ADD`, `TRIADD1/2/4`).
- **GCC 2.7.2.3, GCC 2.8.1, EGCS 1.0/1.1.2, and stock GCC 2.95.x are ruled out as the sole unmodified base** by four independent post-1999 GCC 3.0 passes present throughout both CMS and Boot ROM:
  1. **Cross-function sibling / tail-call optimization (`sibcall.c`, landed March 2000)**: **238** cross-function tail calls in C subsystems, including GCC's own `libgcc2.c` `__udivdi3` (`0x1738c0: OR r44, r63, r63 | BR 0x1738d0 | CMIT` tail-calling `__udivmoddi4`), multi-register-restore epilogue tail calls (`sha1_final` `0x0ae830 -> sha1_compress`, `bignum_plus` `0x0afa58/0x0afac8/0x0afb28`), and Boot ROM (`0x046248 -> 0x046080`).
  2. **General RTL if-conversion (`ifcvt.c`, landed April 2000)**: ~**2,200** conditional selects (`SEL*`/`ASEL*`, including `ASELBE` inside `libgcc2.c`'s `__udivmoddi4`) and ~**460** conditional returns (`RET_CC` / `RET_X86_CC`).
  3. **Interblock speculative scheduling (`haifa-sched.c`, default in GCC 2.95+, extended in 3.0)**: **6,506** speculatively hoisted ALU definitions and **876** hoisted loads across `8,021` two-successor blocks, plus post-loop hoisting into loop bodies (`sha1_compress` `0x0ae448`/`0x0ae480`).
  4. **Anti-dependence-breaking register allocation / renaming (`regrename.c`, landed March 2000, + round-robin `local-alloc`)**: bottom-up non-reusing temporary numbering (`sha1_init`: `r8..r0`; Boot ROM `0x046660`: `r6..r0`, `0x0469c0`: `r3..r0`, `0x0461c0`: `r2..r0`; `0x0e97f0`: `r58, r44..r42, r39..r34`).
- **Timeline alignment**: GCC 3.0.0 shipped **June 18, 2001** (`sibcall.c`, `ifcvt.c`, `regrename.c` landed in GCC mainline March–April 2000), **8 months before** CMS 4.3.0#7's build timestamp (`2002-02-07 23:55`).
- **Custom Transmeta P95 backend & VLIW bundler layer** (present on top of GCC regardless of whether Transmeta tracked GCC 3.0 or backported `sibcall`/`ifcvt` onto an earlier EGCS/2.95 tree):
  1. Dual condition-code register allocation (`x86 EFLAGS` + `native flags`) in Partition 1 vs `native`-only (`-ffixed-eflags`) in Partition 2 & Boot ROM.
  2. Strict 16-byte alignment of 128-bit (`form=0`) molecules (`22,162 / 22,162 = 100.000%`), achieved with zero-cycle expansion of preceding 8-byte bundles (`2,271` alignment-expanded `form=0` bundles) and `14b00000 20000000` (`NOP | ILLEGAL`) inter-function padding.
  3. Shared IRAM `%link` delay-slide relaxation (`IRAM+0x3e0..0x400` no-CMIT, `IRAM+0x410..0x430` CMIT), enforcing exact 5-cycle `WRCSR %link -> RET` latency across `224 / 226` trampoline sites (`local_dist + iram_nops == 4`).
  4. Exact TM5800 exposed-latency scheduling: `ALU -> LSU = 2` cycles, `IMULS -> FIST = 5` cycles (`77/77 = 100%`), `WRCSR %link -> RET = 5` cycles, `CALL -> RDCSR %link >= 1` bundle, non-CMIT `ST -> RET >= 2` cycles.

---

## 2. Version Discrimination Matrix

| Forensic Marker | Observed in CMS 4.3.0#7 / Boot ROM | GCC 2.7.2.3 (1997) | EGCS 1.0 (1997) | EGCS 1.1.2 (1999) | GCC 2.95.x (1999) | GCC 3.0.x (2001) |
|---|---|---|---|---|---|---|
| `libgcc2.c` `__clz_tab` (`0x1835a4`) + `__udivmoddi4` (`0x1738d0`) | **Yes** (256B verbatim, 3 refs) | Yes | Yes | Yes | Yes | **Yes** |
| `expmed.c` `choose_multiplier` + `expand_mult_highpart_adjust` | **Yes** (19 CMS + 4 Boot sites) | Yes | Yes | Yes | Yes | **Yes** |
| `expmed.c` `synth_mult` + `combine.c` (`SHnADD`, `ROL`, `ANDN`) | **Yes** (173 chains, `ROL`, `ANDN`) | Yes | Yes | Yes | Yes | **Yes** |
| `stmt.c` jump tables (`CASE_VALUES_THRESHOLD = 9`, 21 tables) | **Yes** (range/count <= 5, min 9) | Yes | Yes | Yes | Yes | **Yes** |
| `gcse.c` (PRE / global CSE by Doug Evans) | **Yes** | No | No | Yes | Yes | **Yes** |
| Interblock speculative hoisting (`haifa-sched.c`) | **Yes** (6,506 ALU + 876 loads) | No (`sched.c` only) | Opt-in | Opt-in | Yes (default) | **Yes** |
| Cross-function sibling/tail calls (`sibcall.c`) | **Yes** (238 sites incl. `__udivdi3`) | No | No | No | No | **Yes** |
| General RTL if-conversion (`ifcvt.c`: `SEL*`/`ASEL*` + `RET_CC`) | **Yes** (~2,200 `SEL*`, ~460 `RET_CC`) | No | No | Partial | Partial | **Yes** |
| Post-reload anti-dependence reg renaming (`regrename.c`) | **Yes** (`r8..r0`, `r6..r0`, `r3..r0`) | No | No | No | No | **Yes** |
| Dual-CC flags, 16B `f0` expansion, IRAM `%link` slides | **Yes** | Custom P95 | Custom P95 | Custom P95 | Custom P95 | **Custom P95** |

---

## 3. `libgcc` Runtime & Boot ROM Forensics

### 3.1 `libgcc2.c` `__udivdi3` / `__udivmoddi4` (`0x1738c0..0x174928`) & `__clz_tab` (`0x1835a4`)

- **Verbatim `__clz_tab`** at `.rodata` VA `0x1835a4..0x1836a3` (256 bytes: `[0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, ...]`), matching GNU GCC `libgcc2.c`'s `const UQItype __clz_tab[]` byte-for-byte.
- **`__udivdi3` (`0x1738c0`)** is a single-bundle sibling call into `__udivmoddi4` (`0x1738d0`), setting 5th argument `rp = NULL` in `r44`:
  ```text
  [ 8B f3] 0x1738c0: OR r44, r63, r63 | BR 0x1738d0 | CMIT
  [ 8B f1] 0x1738c8: NOP | ILLEGAL.ram r0, [r0]             ; 14b00000 20000000 16B align pad
  [16B f0] 0x1738d0: NOP | ADD r39, r47, -40 | NOPM | CMIT  ; __udivmoddi4 (128B frame)
  ```
- **`__udivmoddi4` (`0x1738d0`, 401 bundles, 71 basic blocks, 128B frame, 100% `CMIT`, `-ffixed-r0..r24`)**:
  - Invokes `longlong.h`'s fallback `count_leading_zeros(count, x)` at `0x1739e0`, `0x173be8`, and `0x173e60`:
    ```text
    0x1739c0: ASUBI r62, r28, 0xff | CMIT
    0x1739c8: NOP | ASELBE r44, r63, 8 | CMIT              ; a = (x <= 0xff) ? 0 : 8
    0x1739d0: NOP | PVS r30, r44, 15 | CMIT                ; prepare variable SHR count
    0x1739d8: NOP | SHR r39, r45, r30 | CMIT               ; x >> a
    0x1739e0: ADDI r27, r39, 0x1835a4 | CMIT               ; &__clz_tab[x >> a]
    0x1739e8: NOP | OR r26, r63, r63 | CMIT                ; zero-init + fills lsu_delay=2
    0x1739f0: NOP | LDR.ram.8 r26, [r27] | CMIT            ; __clz_tab[x >> a]
    0x1739f8: OR r45, r63, 32 | ADD r44, r26, r44 | CMIT
    0x173a00: NOP | ASUB r33, r45, r44 | CMIT              ; 32 - (__clz_tab[x >> a] + a)
    ```
  - Calls `__udivsi3` (`0x174cd0`) **9 times**, `__umodsi3` (`0x174b20`) **8 times**, and uses `IMULS` **12 times** — the exact signature of `longlong.h`'s generic C `udiv_qrnnd` macro.

### 3.2 `15_libgcc_runtime` (`0x174928..0x1757e0`)

| VA | Symbol | Bundles | Frame | `CMIT` | Provenance |
|---|---|---:|---:|---:|---|
| `0x174928` | `__divsi3` | 60 | 0B | 0% | Hand-written P95 asm: fast 7-bit path + `SHLD \| CATNE20` restoring div, saves/restores EFLAGS (`RDCSR`/`WRCSR csr(0x460,0)`) |
| `0x174b20` | `__umodsi3` | 51 | 0B | 0% | Hand-written P95 asm (`SHLD \| CATNE20`) |
| `0x174cd0` | `__udivsi3` | 51 | 0B | 0% | Hand-written P95 asm (`SHLD \| CATNE20`) |
| `0x174e80` | `__muldi3` | 25 | 16B | 0% | C-compiled (`-mno-commit -ffixed-r0..r24`): 64-bit shift-and-add loop using `TRIADD1`/`ASELB` |
| `0x174f60` | `__divdi3` | 73 | 48B | 0% | C-compiled (`-mno-commit -ffixed-r0..r24`): 64-bit restoring signed division |
| `0x175200` | `__moddi3` | 67 | 48B | 0% | C-compiled (`-mno-commit -ffixed-r0..r24`): 64-bit restoring signed modulo |
| `0x175480` | `__get_cms_version_ptr` | 3 | 0B | 100% | C-compiled (`-mcommit -ffixed-r0..r24`): loads global `0x1a89c8` |
| `0x1754b0` | `cms_memcpy` | 16 | 0B | 100% | C-compiled (`-mcommit -ffixed-r0..r24`): 32-bit aligned fast loop + byte loop, `ASELL`/`ASELE` + `RET_GE`/`RET_E` |
| `0x175560` | `cms_memset` | 17 | 0B | 100% | C-compiled (`-mcommit -ffixed-r0..r24`): byte broadcast (`EXT8` + `SHL 8/16`) + `ASELL`/`ST`/`RET_GE` packed loop |
| `0x175620` | `cms_memmove` | 20 | 0B | 100% | C-compiled (`-mcommit -ffixed-r0..r24`): overlap check + forward/backward loops |
| `0x175740` | `cms_strlen` | 14 | 0B | 0% | Hand-tuned 2×-unrolled VLIW asm (`r35=s+2`, `r43=s+1`, software-pipelined `LD.ram.8`) |

### 3.3 Boot ROM (`0x046000..0x04d320`, 3,320 bundles, 62 functions)

Compiled with the **same P95 GCC toolchain**, using `-mno-commit` (`3,310/3,320` bundles non-committing), `-ffixed-eflags` (`268` native branches, `0` x86-flag branches; `51` `ASEL*`, `0` `SEL*`), caller-saved `r0..r10`, and callee-saved `r25..r33` (`r25` × 27 down to `r33` × 5). Exhibits identical compiler fingerprints:
- Sibling calls (`0x046248: NOP | BR 0x46080`)
- Conditional returns (`10` `RET_CC` sites, e.g. `0x046040: ADD r42, r42, -1 | RET_LE`)
- Bottom-up descending temp numbering (`0x0461c0`: `r2..r0`; `0x0469c0`: `r3..r0`; `0x046660`: `r6..r0`)
- Identical `expmed.c` magic constants (`0x48128`: `0x66666667`; `0x48258`: `0x55555556`; `0x48570`, `0x4c138`: `0x51eb851f`)
- Non-CMIT `ST.ram -> RET` exposed delay of `2` cycles (`13/13` sites insert `NOP | NOP` before `RET`, e.g. `0x0461e0..0x0461f0`, `0x0466a0..0x0466b0`, `0x0469f0..0x046a00`, whereas CMIT code packs `ST.ram | RET | CMIT` at distance `0` in `162` sites).

---

## 4. `expmed.c` Magic Division & `synth_mult` Fingerprints

### 4.1 `expand_divmod` + `expand_mult_highpart_adjust`

TM5800 provides 32×32→64 signed multiply (`IMULS`) only on the 64-bit wide register file (`w*`), requiring round-tripping through local scratchpad slot `[local5+0x8]` (`ST.local` → `FILD.local.64` → `IMULS` → 4 cycles → `FIST.local.64` → `LDR.local [local5+0x9]` for the high 32 bits).

Across C subsystems, `19` sites use Granlund–Montgomery magic constants (`0x51eb851f` × 11, `0x66666667` × 4, `0x55555556` × 3, `0x10624dd3` × 1). Two canonical disassemblies prove GCC `expmed.c` verbatim:

1. **Unsigned `/100` via `expand_mult_highpart_adjust` at `0x0e7bf0..0x0e7c78`** (synthesizing `umulsi3_highpart` from signed `IMULS` with positive magic `m = 0x51eb851f`):
   ```text
   0x0e7bf0: ORI r37, r63, 0x51eb851f | CMIT
   0x0e7bf8..0x0e7c10: ST.local/FILD.local.64 w20 <- r44, w18 <- r37
   0x0e7c10: SAR r36, r44, 31 | FILD.local.64 w18, [local5+0x8] | CMIT
   0x0e7c20: AND r35, r36, r37 | IMULS w19, w20, w18 | CMIT      ; (x >>s 31) & m
   0x0e7c48: NOP | FIST.local.64 [local5+0x8], w19 | CMIT        ; 5 cycles after IMULS
   0x0e7c50: NOP | LDR.local r41, [local5+0x9] | CMIT            ; smulhi(x, m)
   0x0e7c68: ADD r58, r41, r35 | ST.ram [r40], r63 | CMIT        ; umulhi = smulhi + ((x>>s31)&m)
   0x0e7c78: SHR r41, r58, 5 | ST.ram [r47], r25 | CMIT          ; quotient = umulhi >> 5
   ```
2. **Signed `/10` at `0x11d420..0x11d4c0`**:
   ```text
   0x11d420: ORI r34, r63, 0x66666667 | CMIT
   ...
   0x11d458: NOP | IMULS w22, w23, w24 | CMIT                    ; 4 NOP|NOP bundles follow
   0x11d480: NOP | FIST.local.64 [local5+0x8], w22 | CMIT
   0x11d488: NOP | LDR.local r32, [local5+0x9] | CMIT
   0x11d4b0: ADD r37, r47, 52 | SAR r30, r35, 31 | CMIT
   0x11d4b8: NOP | SAR r29, r32, 2 | CMIT
   0x11d4c0: SUB r35, r29, r30 | ST.ram [r37], r63 | CMIT        ; (smulhi >>s 2) - (x >>s 31)
   ```

### 4.2 `synth_mult` & `combine.c` Address/Multiply Idioms

Because `IMULS` costs ~10 cycles through `[local5+0x8]`, GCC's `synth_mult` + `combine.c` aggressively synthesizes constant multiplies with `SH1ADD` (`281`), `SH2ADD` (`607`), `SH3ADD` (`359`), and `SHL` (`173` multi-step chains):
- `x * 40 + base` (`sizeof(x86_opcode_desc_t) == 40`, at `0x0bcb18`): `SH2ADD r0, r1, r1` (`r1*5`) → `SH3ADD r11, r0, r40` (`r40 + r0*8`).
- `x * 10240` (`256 * 40`, at `0x0bca40`): `SH2ADD r4, r0, r0` (`*5`) → `SHL r60, r4, 11` (`*2048`).
- `x * 12 + base` (at `0x0ab708`): `SH1ADD r60, r1, r1` (`*3`) → `SH2ADD r38, r60, r38` (`+ *4`).
- `sha1_compress` (`0x0ae470`, `0x0ae4c0`, `0x0ae4d0`): `ROL r4, r5, 1`, `ROL r4, r39, 5` (`rotlsi3`), and `ANDN r7, r37, r36` (`(~b) & d`).

---

## 5. `stmt.c` Switch Jump-Table Thresholds & Dispatch Sequences

Across all **21 resolved switch jump tables** in `.rodata`:
- **Minimum table size**: **`9` cases** (`0x17a310` at `0x0bcaf0`, `0x1a6890` at `0x163460`), followed by `10`, `11`, `14`, `15`, `16`, `19`, `31`, `44`, `45`, `55`, `56`, `82`, `107`, `109`, `256`.
- **Density**: spans `0.21` (`0x17a760`: `82` slots, `17` non-default cases, ratio `4.82`) and `0.26` (`0x17a5b0`: `107` slots, `28` non-default, ratio `3.82`) up to `1.00`.
- **Threshold inference**: `CASE_VALUES_THRESHOLD = 9` (raised from GCC's default `4`/`5` because an indirect jump via `WRCSR %link` + `BR IRAM+0x410` incurs a 5-cycle exposed `%link` latency, making binary decision trees faster for `<= 8` cases).
- **Canonical switch dispatch** (e.g. `0x0e6840..0x0e6890`, `0x0eef70..0x0eefa0`):
  1. Bounds check (`ASUB r62, idx, max` → `ABRCC_A default_or_IRAM_ret`)
  2. Table address (`ADDI base, r63, table_va` → `SH2ADD ptr, idx, base` → `LDR.ram tgt, [ptr]`)
  3. `%link` save (if leaf/needed) → `WRCSR csr(0x460,58), tgt | BR_IRAM_LINK IRAM+0x410` (4 NOPs + `JMP %link | CMIT`), restoring `%link` at each case target (`0x0e6890`).
  4. Speculative trapping variant (`0x0bcaf0`): loads table entry before bounds check and pairs `CATB r31, r2, r3 | WRCSR %link, r0 | BR IRAM+0x410`.

---

## 6. ABI, `REG_ALLOC_ORDER`, Dual Flags & Prologue/Epilogue Structure

### 6.1 Architectural & ABI Register Map (Measured Across 845 C Functions + 62 Boot Functions)

| Register(s) | Partition 1 (`full-reg+CMIT`, 541 fns) | Partition 2 (`-ffixed-r0..r24`, 304 fns) | Boot ROM (`no-CMIT`, 62 fns) |
|---|---|---|---|
| `r0..r10` | Caller-saved temps (monotonic `r0:2830 .. r10:422`) | **Fixed** (guest x86 state) | Caller-saved temps (`r0:212 .. r10:21`) |
| `r11..r22` | Callee-saved (`r11:214 .. r22:13`, strictly ascending) | **Fixed** | **Fixed** (except rare `r14`) |
| `r23` | **Fixed** (`0` writes across 541 funcs) | **Fixed** | Reserved |
| `r24` | Caller-saved temp (`346` writes) | **Fixed** | Reserved |
| `r25..r33` | Callee-saved overflow (`r25:42 .. r33:4`) | Primary callee-saved (`r25:131 .. r33:23`) | Primary callee-saved (`r25:27 .. r33:5`) |
| `r34..r39` | Caller-saved temps (`r34:1074 .. r39:649`) | Primary caller-saved (`r34:1795 .. r39:863`) | Secondary temps |
| `r40..r45` | Integer arguments 0..5; `r40` = return value (`r40:r41` for 64-bit) | Same | Same |
| `r46` | Frame / temp scratch (`21` writes) | Scratch (`99` writes) | Scratch |
| `r47` | **Stack pointer** (`%sp`, 100% 16B-aligned across `495/495` stack frames) | Same | Same |
| `r48..r57` | Unused (`0` writes in Partition 1) | Overflow caller-saved (`r48:249 .. r57:94`) | Unused |
| `r58..r60` | High scratch temps (`r60:1676, r59:856, r58:637`) | High scratch temps (`r60:629, r59:547, r58:519`) | Scratch |
| `r62` / `r63` | `%sink` (discard) / `%zero` (hardwired 0) | Same | Same |
| `s58` (`0x460,58`) | `%link` (return address CSR) | Same | Same |
| `s0` (`0x460,0`) | Allocatable 2nd CC register (`x86` flags) | **Fixed** (guest x86 EFLAGS) | **Fixed** |

### 6.2 `REG_ALLOC_ORDER` & Bottom-Up Temp Numbering

- **Callee-saved order**: strictly ascending `r11..r22, r25..r33` (Partition 1) and `r25..r33` (Partition 2 / Boot ROM).
- **Caller-saved order**: `r0..r10, r24, r34..r39, r60, r59, r58, r40..r45, r48..r57`.
- **Anti-dependence-free bottom-up assignment**: in leaf straight-line blocks (`sha1_init` `0x0ae690`: `r8..r0`; `0x0aa6f8`: `r7..r0`; Boot ROM `0x046660`: `r6..r0`, `0x0469c0`: `r3..r0`, `0x0461c0`: `r2..r0`; `0x0e97f0`: `r58, r44..r42, r39..r34`), the last-born temporary receives `r0` (or `r34`), advancing upward without reusing dead temporaries so the VLIW scheduler can pipeline stores across `lsu_delay = 2`.

### 6.3 Dual Condition-Code Allocation

Partition 1 subsystems (`03_updater_crypto`, `05_x86_frontend`, `06_ir_optimizer`, `11_scheduler_regalloc`) use **both** `x86` flags (`SUB`/`AND` → `BRCC`/`SEL`/`RET_X86_*`, ~70% of compares) and `native` flags (`ASUB`/`AAND`/`AOR` → `ABRCC`/`ASEL`/`RET_*`, ~30%), overlapping two independent flag lifetimes in back-to-back cycles (e.g. `bignum_trim` `0x0aeec0..0x0aeed8`: `ASUB` → `SUB | ABRCC_E` → `BRCC_NE`). Partition 2 and Boot ROM emit virtually 100% `native` flags.

### 6.4 Prologue / Epilogue & `%link` Preservation Idiom

- Compiled with `-fomit-frame-pointer`; `HAVE_prologue` / `HAVE_epilogue` RTL patterns are scheduled by `sched2` interleaved with the function body (`260/402` C frames adjust `r47` in bundle 0, while `142/402` hoist body ops into bundle 0).
- **Register-homed `%link` idiom**: Rather than spilling `%link` directly to the stack, non-leaf prologues save the highest allocated callee-saved register `r_hi` (e.g. `r14` in `bignum_alloc` `0x0aaed8`, `r16` in `bignum_plus` `0x0af9b0`, `r26` in `dchan_reset_connection` `0x153288`) to the stack, then execute `RDCSR r_hi, csr(0x460,58)` (`>= 1` bundle after entry, `346/372` into `r11..r33`). The epilogue executes `WRCSR csr(0x460,58), r_hi` first, then reloads `r_hi` from the stack while waiting out the 5-cycle `%link` latency!

---

## 7. VLIW Bundler, Packing Rules, Latencies & Canonical Encodings

### 7.1 Bundle Form Distribution (`0x08e000..0x1757e0`, 96,727 bundles)

| Size | Form | Slots | `CMIT=0` | `CMIT=1` | Total |
|---:|---:|---|---:|---:|---:|
| 16B | `0` | `{lit32 or bru, alu0, alu1, lsu}` | 5,556 | 16,241 | 21,797 |
| 8B | `1` | `{alu1, lsu}` | 7,093 | 16,547 | 23,640 |
| 8B | `2` | `{alu1 or lit32, alu0}` | 15,685 | 20,223 | 35,908 |
| 8B | `3` | `{bru, alu0}` | 5,229 | 10,086 | 15,315 |
| 8B | `0` | zero/data pad | 67 | 0 | 67 |

### 7.2 16-Byte Alignment Invariant & Zero-Cycle Expansion

- **100.000% hardware invariant**: Across the entire CMS text, **`22,162 / 22,162`** 128-bit (`form=0`) molecules are 16-byte aligned (`(pc & 15) == 0`).
- **Zero-cycle alignment expansion**: Whenever a 128-bit bundle would fall on an `8 mod 16` address, the bundler expands the immediately preceding 8-byte bundle into a 16-byte `form=0` bundle (`2,271` alignment-expanded `form=0` bundles, e.g. `sha1_init` `0x0ae690` and `0x0ae6e0`) at **0 cycle cost** instead of inserting a `NOP | NOP`.
- **Function entry alignment**: Functions starting with a 16B bundle are 16B-aligned (`346/346`), padding any preceding odd 8-byte gap with `14b00000 20000000` (`NOP | ILLEGAL`, `28` sites); functions starting with an 8B bundle appear at both `0 mod 16` (`330`) and `8 mod 16` (`169`).

### 7.3 Exposed-Latency `NOP | NOP` & IRAM `%link` Slide Rules

Across `0x08e000..0x179ab0`, there are **`7,424`** canonical `NOP | NOP` (`14b00000 54b00000` / `14b00000 d4b00000`) bundles (`4,583` no-CMIT, `2,841` CMIT), plus `231` `0x14800003` NOP pairs. Empirical minimum hazard distances across all C subsystems:

| Hazard / Producer → Consumer | Observed Minimum | Bundler Enforcement |
|---|---|---|
| `ALU -> ALU` | `1` cycle | Standard 1-cycle bypass |
| `ALU -> LSU` (base address or store data) | **`2` cycles** (`lsu_delay = 2`) | Inserts `NOP \| NOP` (`746` after `ADD`, `314` after `ADDI`, `187` after `OR`, `84` after `ORI`) |
| `LDR -> use` | `1` cycle (interlocked; `2` preferred) | `7,216` at dist 1, `1,472` at dist 2 (hardware stalls on 1-cycle RAW; scheduler hides when work available) |
| `ST.ram -> RET` (`CMIT=1`) | `0` cycles (same bundle) | `162` sites pack `ST.ram \| RET \| CMIT` |
| `ST.ram -> RET` (`CMIT=0`, Boot ROM) | **`2` cycles** | `13/13` Boot ROM sites insert `NOP \| NOP` before `RET` |
| `CALL -> RDCSR %link` | **`>= 1` bundle** | Never bundle 0 of a call target |
| `WRCSR %link -> RET` (inline) | **`5` cycles** | `32` at dist 5, `37` at 6, `37` at 7 (`0` at 1..4) |
| `WRCSR %link -> IRAM slide` | **`local_dist + iram_nops = 4`** (`5` total) | `224/226` sites exact: dist `0→0x410` (`81`), `1→0x418` (`30`), `2→0x420` (`34`), `3→0x428` (`42`), `4→0x430` (`37`) |
| `IMULS -> FIST` | **`5` cycles** | `77/77` (`100%`) at exact distance 5 |

### 7.4 Canonical Instruction Idioms & Slot Preferences

- **Zero register**: `OR rD, r63, r63` (`2,863` vs `39` `OR rD, r63, 0`).
- **Register move**: `OR rD, rX, r63` (`6,172` vs `9` `ADD rD, rX, r63`).
- **Small signed 8-bit constant (`-128..127`)**: `OR rD, r63, imm8` (`4,820`; `EXT8 rD, r63, uimm8` `409`).
- **32-bit literal constant**: `ADDI rD, r63, lit32` (`3,139`, used for symbol/pointer addresses) and `ORI rD, r63, lit32` (`1,666`, used for integer bitmasks/constants like SHA-1 IVs `0x67452301..`).
- **Compare (`d = r62`)**: `ASUB`/`SUB` (`r62, rX, rY/imm8`) and `ASUBI`/`SUBI` (`32-bit`), `AAND`/`AND`/`AANDI`/`ANDI` for bit tests.
- **NOP encoding**: `0x14B00000` (`ALU0`: `18,685`, `ALU1`: `12,691`), `0x03B00600` (`NOPM` in `form=0`).
- **ALU1-only hardware constraint**: shifts (`SHL`, `SHR`, `SAR`, `ROL`, `ROR`, `PVS`), `SH1ADD`/`SH2ADD`/`SH3ADD`, conditional selects (`SEL*`/`ASEL*`), `SYS` (`RDCSR`/`WRCSR`), `FPU`, and `MMX` (`IMULS`) exist strictly in **ALU1**. Dual-slot ALU ops (`ADD`, `SUB`, `OR`, `AND`, `XOR`, `ASUB`) prefer ALU1 slightly when alone (`ADD`: `11,856` ALU1 vs `4,557` ALU0) because `form=1` pairs ALU1 with LSU and `form=2` pairs ALU1 with ALU0.

---

## 8. Experimental Validation: Real GCC 3.0.4 `p95` Backend & Byte-Match Results

To test the fingerprint conclusion directly, we implemented a clean-room GNU GCC 3.0.4 `p95-transmeta-elf` target (`tools/p95_cc/gcc_p95/config/p95/`) paired with a TM5800 VLIW scheduler/bundler/assembler (`tools/p95_cc/p95_as.py`) and compiled **9 clean-room C targets** matching real CMS 4.3.0#7 and Boot ROM functions (`tools/p95_cc/experiments/byte_match.py`).

### 8.1 Fingerprint Confirmations Observed Directly from Real GCC 3.0.4 Output

1. **Bottom-up descending temp numbering (`r8..r0`)**: Passing `-O2 -fschedule-insns -frename-registers` to GCC 3.0.4 `p95` on `sha1_init` spontaneously produced 9 non-reused temporaries (`r0..r8`) with `ORI r8, r63, 0x67452301` first — reproducing CMS 4.3.0#7's exact `regrename.c` + `haifa-sched.c` signature.
2. **Magic division + `expand_mult_highpart_adjust`**: Defining `smulsi3_highpart` (`IMULS` via `[local5+0x8]`/`[local5+0x9]`) caused GCC 3.0.4 `expmed.c` to emit `0x66666667` (`div10`, instruction-for-instruction identical to CMS `0x11d420`) and `0x51eb851f` + `SAR 31; ANDI 0x51eb851f; IMULS; ADD hi; SHR 5` (`div100`, identical to CMS `0x0e7bf0`).
3. **`synth_mult` + `combine.c`**: `x * 40 + b` compiled verbatim to `sh2add r0, r40, r40; sh3add r40, r0, r41; ret` (identical to CMS `0x0bcb18`), and `sha1_compress` emitted `rol` and `andn`.
4. **Bundler bit-exactness**: Feeding sequential `sha1_init` assembly into `p95_as.py` (`schedule_reorder=False`) reproduced CMS `0x0ae690..0x0ae700` **112 / 112 bytes (100.0%)** verbatim.

### 8.2 End-to-End C → GCC 3.0.4 `p95` → `p95_as.py` → `tm5.py` Verification Table

All 9 targets passed `audit_p95_blob` (0 errors) and executed bit-for-bit identically to the original CMS 4.3.0#7 / Boot ROM binaries inside `tm5/tm5.py` (`17/17` test vectors):

| Target | Original VA | ABI Mode | Size (Ours/Orig) | Bundles | Exact Bytes | Reg-Inv Bundles | Opcode Seq | `tm5.py` Exec (Ours/Orig cyc) | Primary Diff Source |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `__get_cms_version_ptr` | `0x175480` | Part. 2 (`-ffixed-r0..24`) | `32/32B` | `3/3` | **32/32 (100.0%)** | `3/3 (100.0%)` | `100.0%` | 2/2 PASS (`6/6`) | **None (100% byte-equal!)** |
| `sha1_init` | `0x0ae690` | Part. 1 (`full-reg+CMIT`) | `112/112B` | `7/7` | **85/112 (75.9%)** | `2/7 (28.6%)` | `93.3%` | 1/1 PASS (`7/7`) | Temp reg numbering + `add` 1-cycle earlier |
| `boot_zero_state` | `0x0461c0` | Boot ROM (`no-CMIT`) | `56/64B` | `7/7` | **40/64 (62.5%)** | `4/7 (57.1%)` | `100.0%` | 1/1 PASS (`7/7`) | Reg order (`r0..r2` vs `r2..r0`), 8B vs 16B tail `RET` pad |
| `boot_memcpy_byte` | `0x046030` | Boot ROM (`no-CMIT`) | `80/80B` | `8/9` | **32/80 (40.0%)** | `1/9 (11.1%)` | `53.8%` | 2/2 PASS (`51/62`) | Tighter loop packing (18% fewer cycles!) |
| `fn_0e97f0` | `0x0e97f0` | Part. 2 (`-ffixed-r0..24`) | `112/96B` | `8/9` | **23/112 (20.5%)** | `1/9 (11.1%)` | `87.5%` | 1/1 PASS (`8/9`) | `ADDI 0xfec` vs reused `r58` + 16B packing |
| `bignum_cmp` | `0x0aed68` | Part. 1 (`x86+sibcall`) | `72/72B` | `9/7` | **16/72 (22.2%)** | `1/9 (11.1%)` | `60.0%` | 2/2 PASS (`33/30`) | `BRCC_E` + `RET` vs Transmeta `SELE \| RET_X86_NE` |
| `cms_memset` | `0x175560` | Part. 2 (`-ffixed-r0..24`) | `168/184B` | `19/17` | **36/184 (19.6%)** | `1/19 (5.3%)` | `37.9%` | 3/3 PASS (`67/59`) | Branch loop vs Transmeta `ASELL \| ST \| RET_GE` |
| `bignum_cmp_abs` | `0x0aec80` | Part. 1 (`x86+CMIT`) | `232/232B` | `26/23` | **86/232 (37.1%)** | `2/26 (7.7%)` | `54.1%` | 3/3 PASS (`76/68`) | Loop exit if-conversion & reg numbering |
| `sha1_compress` | `0x0ae420` | Part. 1 (`x86+CMIT`) | `752/624B` | `75/61` | **63/752 (8.4%)** | `3/75 (4.0%)` | `62.2%` | 1/1 PASS (`1389/1173`) | Interblock post-loop hoisting & dual-CC overlap |

