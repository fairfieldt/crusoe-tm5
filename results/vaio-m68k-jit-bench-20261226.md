# 68040 and 68000 JIT on the VAIO, 26 December 2026

Sony VAIO PCG-C1MSX (TM5800, 867 MHz), bare metal, the same benchmark programs as in `vaio-4way-bench-20261221.md`.
Every checksum was right in every run. Two runs of each build unless noted; the table has the first one, the second differs by
less than 0.5 %.

## 68040 (`vaio_quadra_bench.py`, MMU off / System 7 MMU)

| Test | before (`d6812258`) | RV32 lessons, first round (`6ebd153e`) | with the new optimiser | gain |
|---|---:|---:|---:|---:|
| SHA-256, MiB/s | 5.01 / 5.01 | 5.10 / 5.10 | 7.80 / 7.79 | 1.56x |
| Sieve, runs/s | 71.80 / 71.98 | 71.82 / 71.84 | 119.63 / 119.76 | 1.67x |
| Dhrystone, DMIPS | 318.16 / 318.00 | 332.04 / 332.05 | 371.27 / 371.52 | 1.17x |
| CoreMark, iterations/s | 3311.09 / 3317.04 | 3352.53 / 3355.02 | 3665.16 / 3668.39 | 1.11x |
| Quicksort, Mkeys/s | 1.28 / 1.29 | 1.30 / 1.31 | 1.44 / 1.45 | 1.13x |
| Memory XOR, MiB/s | 184.77 / 184.77 | 195.95 / 195.60 | 199.38 / 199.37 | 1.08x |
| Mandelbrot, MFLOPS | 6.55 / 6.55 | 6.71 / 6.71 | 6.62 / 6.62 | 1.01x |

FPU test 317/317 in all runs. Mandelbrot lost 1.3 % against the first round.

## 68000 (`vaio_m68k_boot.py --target bench --jit`)

| Test | before (`d6812258`) | with the new optimiser | gain |
|---|---:|---:|---:|
| SHA-256, MiB/s | 0.63 | 0.86 | 1.36x |
| Sieve, runs/s | 12.85 | 15.80 | 1.23x |
| Dhrystone, DMIPS | 65.72 | 85.81 | 1.31x |
| CoreMark, iterations/s | 362.50 | 451.80 | 1.25x |
| Quicksort, Mkeys/s | 0.25 | 0.33 | 1.32x |
| Memory XOR, MiB/s | 48.62 | 66.88 | 1.38x |
| Mandelbrot in software, MFLOPS | not finished after about 30 s | 0.08 (8.98 s) | more than 3x |

Both builds got the same S4 exit for this comparison (the old one had only the watchdog).

## End of the runs

The 68000 runs went back to netboot through the S4 cycle alone. The 68040 runs, old and new, wake into the BIOS stop
"0211: Keyboard error" and leave it when the 60 s watchdog fires 20 s after the S4 cycle has begun.
