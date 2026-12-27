# 68040 and 68000 JIT on the VAIO, 26 December 2026

Sony VAIO PCG-C1MSX (TM5800, 867 MHz), bare metal, the same benchmark programs as in `vaio-4way-bench-20261221.md`.
Every checksum was right in every run. Two runs of each build unless noted; the table has the first one, the second differs by
less than 1 %.

## 68040 (`vaio_quadra_bench.py`, MMU off / System 7 MMU)

| Test | before (`d6812258`) | RV32 lessons, first round (`6ebd153e`) | with the new optimiser | gain |
|---|---:|---:|---:|---:|
| SHA-256, MiB/s | 5.01 / 5.01 | 5.10 / 5.10 | 7.51 / 7.52 | 1.50x |
| Sieve, runs/s | 71.80 / 71.98 | 71.82 / 71.84 | 119.44 / 119.81 | 1.66x |
| Dhrystone, DMIPS | 318.16 / 318.00 | 332.04 / 332.05 | 363.29 / 366.08 | 1.14x |
| CoreMark, iterations/s | 3311.09 / 3317.04 | 3352.53 / 3355.02 | 3635.87 / 3634.62 | 1.10x |
| Quicksort, Mkeys/s | 1.28 / 1.29 | 1.30 / 1.31 | 1.39 / 1.39 | 1.09x |
| Memory XOR, MiB/s | 184.77 / 184.77 | 195.95 / 195.60 | 201.81 / 199.52 | 1.09x |
| Mandelbrot, MFLOPS | 6.55 / 6.55 | 6.71 / 6.71 | 6.62 / 6.62 | 1.01x |

FPU test 317/317 in all runs. Mandelbrot lost 1.3 % against the first round.

With traps, bit fields and faster device and disk access (same day, two runs): Mandelbrot 10.39 / 10.39 (1.57x), everything else within
1 % of the column "with the new optimiser".

## System 7.5.3 start (`vaio_quadra_boot.py`, filmed at 4 frames/s)

Seconds from the first Mac screen to the dialog "This computer may not have been shut down properly":

| Build | menu bar | dialog |
|---|---:|---:|
| before (`d6812258`) | 14.0 | 16.5 |
| new optimiser on every block (never delivered) | 19.5 | 24.0 |
| two stages (`0c080c54`) | 13.25 / 13.5 | 15.5 / 15.75 |
| traps, bit fields, device and disk access | 10.5 / 10.5 | 12.5 / 12.5 |

The last two rows are two runs each. With the JIT's timers built in, the first two took 17.0 and 24.75 s; the translator took
2.0 and 8.2 s of that.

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
