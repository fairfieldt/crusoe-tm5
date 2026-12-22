# Sony VAIO PCG-C1MSX (TM5800 867 MHz) — 4-Way ISA Frontend Benchmark Report

**Date:** 2026-12-21  
**Hardware:** Sony VAIO PCG-C1MSX — Transmeta Crusoe TM5800 (860 MHz nominal, 512 KiB L2, stock CMS `4.3.0#7`)  
**Repository:** `crusoe-tm5`, branch `main` (`0d6a87d` + this report)

## 1. Branches Merged & Cross-Frontend Work

1. **Merged to `main` (`b75d57b`):**
   - `experiment/m68k-040` (`5da6c9e`) — complete Motorola 68040 / Quadra Stage-2 JIT + HW-TLB + FPSP/MMU runtime.
   - `experiment/fpga-rtl` (`6f8b83e`) — FPGA RTL synthesis/exploration branch.
2. **Shared TM5800 JIT Primitives (`2482fe7`):**
   - Created `tm5/tm5_jit_common.py` centralizing verified real-silicon TM5800 primitives across RV32, 68000, and 68040:
     - Verified HW-TLB constants (`PTE_RW=0x5F`, `PTE_RO=0x1D`, IRAM commit slots, stock CMS branch words).
     - Shared Rule-7 I-cache publication loop (`emit_rule7_publish_loop`).
     - Shared 4× interleaved zero-NOP `CMIT=0` stock `0x127d00..0x127dc8` HW-TLB flush (`emit_hwtlb_flush`).
     - Shared silicon-proven 64-bit Form 2 MMX 32×32→32 multiply (`emit_mmx_mul32`).
     - Shared cross-frontend static silicon auditor wrapper (`audit_stage2_blob`).
   - Moved `fld80_cms` / `fst80_cms` (`0x090`/`0x094`) into shared `TM5Asm` (`tm5/cms_mod_loader.py`) and Python reference simulator (`tm5/tm5.py`).
3. **RV32 ← 68040 (`ebb7995`):**
   - Added a mathematically proven leaf exact fast path to `jit_fp_fma_d` using shared `fst80_cms` (evaluates `p = RN_64(a'*b)` and `s = RN_64(p + c')` in `PC=3`; when `0x3C02 <= exp_s <= 0x43FE`, `exp_p <= exp_s + 1`, and `((s_lo + 2) & 0x3FF) > 4`, `RN_53(s)` is bit-identical to single-rounded IEEE-754 binary64 FMA with exact `{NX}` flag, skipping `w26..w29` flush/reload, FPSR save/restore, stack push/pop, and 25 Dekker ops; all edge cases fall through cleanly to `fpu_hw_exact_fma64`).
   - Doubled `JIT_FAULT_MAP_ENTRIES` `32768 -> 65536` (`0x00C80000..0x00CFFFFF`, matching 68040's 64K `HWT_MAP`).
   - Switched RV32 `hw_tlb_flush` to the shared 4× interleaved `emit_hwtlb_flush`.
4. **68040 ← RV32 (`bbc0fce`):**
   - Added transactional inline TM5800 hardware FPU to `tm5/m68k040_jit.py` + `TY_FPU` scheduler support in `tm5/m68k040_jit_opt.py` and static audit rules in `tm5/m68k040_jit_audit.py`.
   - Compiles reg-to-reg `F*`/`FS*`/`FD*` (`FMOVE`, `FADD`, `FSUB`, `FMUL`, `FDIV`, `FSQRT`, `FCMP.X`), `FCMP.D #imm64, FPn`, and `FBcc.W/L` with full self-looping; any `FPCR != 0`, `FP_PEND != 0`, Inf/NaN/denormal/unnormal, BSUN, or hardware `C2|IE|DE|ZE|OE|UE` exception side-exits cleanly to `FP_STUB` before modifying architectural state.
5. **68000 ← 68040 & RV32 (`ea28cfd`, `0d6a87d`):**
   - Replaced 16-iteration software multiply loop `do_mul16` with shared hardware TM5800 MMX `emit_mmx_mul32`.
   - Added direct cross-block branch chaining (`jit_chain_dispatch` + `jc_emit_chain_exit` on `BRA`/`Bcc`/`DBRA`/`BSR`/fallthrough, skipping `R_TICK`/`R_IRQ` guard in unlimited flat mode).
   - Added inline cached flat-RAM loads/stores (`ld*_phys` + `st*_guest` with inline `bswap16`/`bswap32`, quirk 2.1 masks, `lsu_delay=2`, `load_delay=2`, quirk 1.5 store-to-load gap).
   - Added inline constant 32-bit ALU1 shifts/rotates (`LSL.L`/`LSR.L`/`ROL.L`/`ROR.L #1..8`) and dead-NZVC lookahead elision (`jc_next_kills_nzvc`).

---

## 2. Full 4-Way Apples-to-Apples Results on Physical Sony VAIO PCG-C1MSX

All four ISAs execute the identical benchmark suite (`tools/vaio_bench.c` / `vaio_bench_m68k.c` / `vaio_bench_m68k040.c`) in STANDARD mode, verified against identical deterministic 32-bit checksums. All numbers below are peak of back-to-back idle physical-hardware runs on the same VAIO.

| Benchmark | Deterministic Checksum | Native x86 (CMS 4.3.0#7) | RV32 JIT + HW-TLB (`ea28cfd`) | 68040 JIT + HW-TLB (`ea28cfd`, MMU-off / Sys7-MMU) | 68000 JIT (`0d6a87d`) |
|---|---|---|---|---|---|
| **SHA-256 (int/rot)** | `0x2575e4cd` | **20.55 MiB/s** | 5.59 MiB/s (27.2%) | 5.00 / 4.99 MiB/s (24.3%) | 0.63 MiB/s (3.1%) |
| **Sieve (primes)** | `0x0000561c` | **192.33 runs/s** | 80.56 runs/s (41.9%) | 71.96 / 72.14 runs/s (37.5%) | 12.85 runs/s (6.7%) |
| **Dhrystone-class** | `0xd5aec27b` | **1544.14 DMIPS** | 273.63 DMIPS (17.7%) | **318.28 / 318.21 DMIPS** (20.6%) | 65.60 DMIPS (4.2%) |
| **CoreMark-mix (MUL)** | `0x0c7ce436` | **16319.09 iter/s** | 5197.04 iter/s (31.8%) | 3304.34 / 3306.53 iter/s (20.3%) | 348.28 iter/s (2.1%) |
| **Quicksort (u32)** | `0x7fb12dd5` | **3.36 Mkeys/s** | 1.53 Mkeys/s (45.5%) | 1.29 / 1.29 Mkeys/s (38.4%) | 0.25 Mkeys/s (7.4%) |
| **Mem XOR blit** | `0x43dd7e4d` | **296.52 MiB/s** | 189.12 MiB/s (63.8%) | 185.48 / 185.47 MiB/s (62.6%) | 48.61 MiB/s (16.4%) |
| **FP Mandelbrot (f64)** | `0xd6084e76` | **117.33 MFLOPS** | **28.11 MFLOPS** (24.0%) | **6.61 / 6.61 MFLOPS** (5.6%) | *N/A (no FPU)* |
| **Linux syscalls** | `0x00015fca` | **1260.00 kcalls/s** | **72.66 kcalls/s** (5.8%) | *N/A (bare metal)* | *N/A (bare metal)* |

*Percentages in parentheses are relative to native x86 running on Transmeta's stock commercial CMS `4.3.0#7`.*

---

## 3. Before vs After Cross-Pollination Gains (Physical VAIO)

### RV32 JIT + HW-TLB (`2a40b9c` → `ea28cfd`, Linux 6.12.20 idle)
| Metric | Before (`2a40b9c`) | After (`ea28cfd`) | Speedup |
|---|---:|---:|---:|
| **FP Mandelbrot (f64, exact IEEE-754 FMA)** | 11.33 MFLOPS | **28.11 MFLOPS** | **2.48×** |
| **Linux syscalls** (4× HW-TLB flush) | 52.47 kcalls/s | **72.66 kcalls/s** | **1.38×** |
| **Dhrystone-class** | 267.91 DMIPS | **273.63 DMIPS** | **1.02×** |
| `rv32-linux-stress --quick` (5/5 PASS total) | 2.643 s | **1.004 s** | **2.63×** |
| — `ieee754_matrix` (FMA/subnormals/NaN/RMs) | 0.746 s | **0.189 s** | **3.95×** |
| — `vm_cow_mprotect` (Sv32 COW + mprotect) | 0.296 s | **0.109 s** | **2.72×** |
| — `rv32m_smc_sig` (RV32M + fence.i + SIGILL) | 0.175 s | **0.020 s** | **8.75×** |
| — `fpu_preempt` (sstatus.FS + SIGALRM) | 0.601 s | **0.344 s** | **1.75×** |
| — `atomics_futex` (RV32A + futex) | 0.410 s | **0.241 s** | **1.70×** |

### 68040 JIT + HW-TLB + Inline HW FPU (`46b94ba` → `ea28cfd`, bare-metal Quadra bench)
| Metric | Before (`46b94ba`) | After (`ea28cfd`) | Speedup |
|---|---:|---:|---:|
| **FP Mandelbrot (f64)** (MMU-off / Sys7-MMU) | 0.96 / 0.96 MFLOPS | **6.61 / 6.61 MFLOPS** | **6.89×** |
| **FPU Conformance Suite** | 317 / 317 | **317 / 317** | Bit-exact |
| **Dhrystone-class** (MMU-off / Sys7-MMU) | 316.64 / 316.66 DMIPS | **318.28 / 318.21 DMIPS** | 1.01× |
| **Mem XOR blit** (MMU-off / Sys7-MMU) | 185.43 / 185.38 MiB/s | **185.48 / 185.47 MiB/s** | 1.00× |

*Note: 68040 Mandelbrot's remaining headroom toward RV32's `28.11 MFLOPS` is memory-operand FP instructions (`FMOVE.D (An), FPn` / `FADD.D (An), FPn`) and zero-value fast-path checks (`zx = 0.0` on iteration 0), which currently side-exit to `FP_STUB`.*

### 68000 JIT (`8204281` → `0d6a87d`, bare-metal flat RAM)
| Metric | Before (`8204281`) | After (`0d6a87d`) | Speedup |
|---|---:|---:|---:|
| **SHA-256 (int/rot)** | 0.40 MiB/s | **0.63 MiB/s** | **1.58×** |
| **Sieve (primes)** | 5.34 runs/s | **12.85 runs/s** | **2.41×** |
| **Dhrystone-class** | 30.99 DMIPS | **65.60 DMIPS** | **2.12×** |
| **CoreMark-mix (MUL)** | 218.62 iter/s | **348.28 iter/s** | **1.59×** |
| **Quicksort (u32)** | 0.14 Mkeys/s | **0.25 Mkeys/s** | **1.79×** |
| **Mem XOR blit** | 28.83 MiB/s | **48.61 MiB/s** | **1.69×** |

---

## 4. Raw Physical VAIO Run Logs

### 4.1 Native x86 — Stock Transmeta CMS `4.3.0#7` (Linux 6.12.20 i586, `build/vaio-bench-x86`, Clang 19.1.7 `-O2 -static`)

**Run 1** (Mac wall: `4.276s`, internal: `4.064s`):
```text
Benchmark            | Time (s) | Throughput/Score |   Checksum
---------------------+----------+------------------+-----------
SHA-256 (int/rot)    |    0.515 |     20.38 MiB/s  | 0x2575e4cd
Sieve (primes)       |    0.500 |    189.97 runs/s | 0x0000561c
Dhrystone-class      |    0.518 |   1538.36 DMIPS  | 0xd5aec27b
CoreMark-mix (MUL)   |    0.500 |  16239.38 iter/s | 0x0c7ce436
Quicksort (u32)      |    0.504 |      3.33 Mkeys/s | 0x7fb12dd5
Mem XOR blit         |    0.516 |    294.38 MiB/s  | 0x43dd7e4d
FP Mandelbrot (f64)  |    0.504 |    116.13 MFLOPS | 0xd6084e76
Linux syscalls       |    0.506 |   1255.87 kcalls/s | 0x00015fca
```

**Run 2** (Mac wall: `4.208s`, internal: `4.054s`):
```text
Benchmark            | Time (s) | Throughput/Score |   Checksum
---------------------+----------+------------------+-----------
SHA-256 (int/rot)    |    0.511 |     20.55 MiB/s  | 0x2575e4cd
Sieve (primes)       |    0.504 |    192.33 runs/s | 0x0000561c
Dhrystone-class      |    0.516 |   1544.14 DMIPS  | 0xd5aec27b
CoreMark-mix (MUL)   |    0.500 |  16319.09 iter/s | 0x0c7ce436
Quicksort (u32)      |    0.500 |      3.36 Mkeys/s | 0x7fb12dd5
Mem XOR blit         |    0.513 |    296.52 MiB/s  | 0x43dd7e4d
FP Mandelbrot (f64)  |    0.505 |    117.33 MFLOPS | 0xd6084e76
Linux syscalls       |    0.505 |   1260.00 kcalls/s | 0x00015fca
```

### 4.2 RV32 JIT + HW-TLB (`ea28cfd`, Linux 6.12.20 riscv32, `build/vaio-bench-rv32`, Clang 19.1.7 `-O2 -static`, X11 stopped / idle CPU)

**Run 1** (Mac wall: `5.008s`, internal: `4.270s`):
```text
Benchmark            | Time (s) | Throughput/Score |   Checksum
---------------------+----------+------------------+-----------
SHA-256 (int/rot)    |    0.556 |      5.40 MiB/s  | 0x2575e4cd
Sieve (primes)       |    0.501 |     79.78 runs/s | 0x0000561c
Dhrystone-class      |    0.520 |    273.63 DMIPS  | 0xd5aec27b
CoreMark-mix (MUL)   |    0.504 |   5155.74 iter/s | 0x0c7ce436
Quicksort (u32)      |    0.504 |      1.51 Mkeys/s | 0x7fb12dd5
Mem XOR blit         |    0.509 |    188.63 MiB/s  | 0x43dd7e4d
FP Mandelbrot (f64)  |    0.515 |     28.10 MFLOPS | 0xd6084e76
Linux syscalls       |    0.661 |     72.66 kcalls/s | 0x00015fca
```

**Run 2** (Mac wall: `4.935s`, internal: `4.145s`):
```text
Benchmark            | Time (s) | Throughput/Score |   Checksum
---------------------+----------+------------------+-----------
SHA-256 (int/rot)    |    0.537 |      5.59 MiB/s  | 0x2575e4cd
Sieve (primes)       |    0.509 |     80.56 runs/s | 0x0000561c
Dhrystone-class      |    0.522 |    272.34 DMIPS  | 0xd5aec27b
CoreMark-mix (MUL)   |    0.500 |   5197.04 iter/s | 0x0c7ce436
Quicksort (u32)      |    0.522 |      1.53 Mkeys/s | 0x7fb12dd5
Mem XOR blit         |    0.508 |    189.12 MiB/s  | 0x43dd7e4d
FP Mandelbrot (f64)  |    0.515 |     28.11 MFLOPS | 0xd6084e76
Linux syscalls       |    0.532 |     67.63 kcalls/s | 0x00015fca
```

**Correctness Gate (`rv32-linux-stress --quick`):**
```text
  [PASS] fpu_preempt         0.344s  chk=0xb88cf535  (FPU sstatus.FS preemption + SIGALRM torture)
  [PASS] ieee754_matrix      0.189s  chk=0xae912e80  (IEEE-754 rounding modes, subnormals, NaN/FMA)
  [PASS] vm_cow_mprotect     0.109s  chk=0x1b3d5981  (Sv32 fork() COW + mprotect/SIGSEGV recovery)
  [PASS] atomics_futex       0.241s  chk=0x9e681509  (RV32A AMO/LR-SC atomics + pthread_mutex futex)
  [PASS] rv32m_smc_sig       0.020s  chk=0xc0dd8308  (RV32M corners + jump-table + fence.i + SIGILL)
SUMMARY: 5/5 passed in 1.004s
```

### 4.3 68040 JIT + HW-TLB + Inline HW FPU (`ea28cfd`, `tm5/vaio_quadra_bench.py`, `wdt_regcc=0x7c`, `66,809` Stage-2 molecules)
```text
TEST        | MMU OFF       | SYS7 MMU      | UNIT   | CHECK
------------+---------------+---------------+--------+------
SHA-256     |   5.00 (5/500)|   4.99 (5/501)| MiB/s  | OK
SIEVE       |  71.96 (36/500)| 72.14 (37/513)| runs/s | OK
DHRYSTONE   | 318.28 (6/536)| 318.21 (6/537)| DMIPS  | OK
COREMARK    | 3304.34 (42/508)| 3306.53 (42/508)| iter/s | OK
QUICKSORT   |   1.29 (17/529)|  1.29 (17/528)| Mkey/s | OK
MEM XOR     | 185.48 (12/518)| 185.47 (12/518)| MiB/s  | OK
MANDELBROT  |   6.61 (5/521)|   6.61 (5/521)| MFLOPS | OK
MEASURED: 7.24 s   SINCE START: 12.96 s   FPU TEST: 317/317   DONE
```

### 4.4 68000 JIT (`0d6a87d`, `tm5/vaio_m68k_boot.py --target bench --jit`, `wdt_regcc=0x81`, `14,281` Stage-2 molecules, `JB=43`)
```text
Benchmark            | Time (s) | Throughput/Score |   Checksum
---------------------+----------+------------------+-----------
SHA-256 (int/rot)    |    0.794 |      0.63 MiB/s  | 0x2575e4cd
Sieve (primes)       |    0.545 |     12.85 runs/s | 0x0000561c
Dhrystone-class      |    0.868 |     65.60 DMIPS  | 0xd5aec27b
CoreMark-mix (MUL)   |    0.574 |    348.28 iter/s | 0x0c7ce436
Quicksort (u32)      |    0.644 |      0.25 Mkeys/s| 0x7fb12dd5
Mem XOR blit         |    0.658 |     48.61 MiB/s  | 0x43dd7e4d
```
