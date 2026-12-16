# Synthesizable Crusoe TM5 RTL & Verilator / AWS F2 / Kria KV260 Bring-up

This directory contains a synthesizable SystemVerilog implementation of the Transmeta Crusoe TM5 native VLIW processor and FPGA SoC wrapper, targeting AMD Kria KV260 (`XCK26`) and AWS EC2 `f2.6xlarge` (`VU47P`), verified cycle-accurately in Verilator against:
- All 41 `TM5T` differential tests vs `tm5/tm5.py`
- Dedicated Sony CMS CSR + scratchpad + translation-tag + 80-bit IEEE/x87 FPU suites
- The unmodified native TM5 Stage-2 RV32GC+Sv32+OpenSBI CMS (`tm5/rv32_stage2_cms.py`)
- A full **Linux 6.12.20 RV32GC + BusyBox** userspace boot (`=== RV32 LINUX BOOT PASSED ===`)

## Directory layout

### Core & SoC RTL (`src/`)
- `src/tm5_pkg.sv` — Shared ISA constants, stop codes, and NZCV flag helpers.
- `src/tm5_decode.sv` — Pure combinational 64-bit (`form 1..3`) and 128-bit (`form 0`) VLIW bundle decoder.
- `src/tm5_btb.sv` — 256-entry direct-mapped Branch Target Buffer + 2-bit saturating predictor + 64/128-bit bundle-length cache (1-cycle next-PC prediction).
- `src/tm5_regfile.sv` — 64×32 working register file (`r63=0`, `r62` discard sink) with a **1-cycle parallel shadow register file** (dirty-gated for dynamic power) for atomic commit/rollback and optional strict initialization tracking.
- `src/tm5_csr.sv` — Complete Sony CMS 4.3.0#7 CSR & scratchpad subsystem:
  - 4 × 64×32 CSR banks (`csr[0..63]` with `%pci_status` `sr8=0x400A`, `ext[0..63]` with `ext[49]=3` and live 64-bit cycle counter `ext[62..63]`, `spec[0..63]`, `extra[0..63]` with `extra[55]=0x1FFD`)
  - 1-cycle shadowed rollback of architectural x86 state (`csr[0]` EFLAGS, `csr[33]` mode bits, `csr[16..31]` segment selectors/limits, `ext[16..23]` segment attributes, `local[0x84..0x85]`)
  - Dynamic `csr[33]` x86 mode bits (`CR0.PE`, `CS.D`, `SS.B`), `SAHF` (`0x4af`), `csr[33]` bit-set/clr (`0x57b`), indirect dispatch target (`0x5f8` → BRU `0x0040_0000`), and from-branch `%from` (`csr[59]`)
  - 64-entry hardware translation-tag cache (`0x4b0` val+`%link` lookup, `0x4b8` write, `0x578` invalidate)
  - 256×32 `local`, `cfg`, and `scratch` scratchpad memories
- `src/tm5_fpu.sv` — Synthesizable multi-cycle **80-bit IEEE-754 / Intel x87 FPU** + 32×80-bit FP register file + 1-cycle parallel shadow FP bank + shadowed `fp_control` (`0x037F`) & `fp_status`:
  - Pure integer bit-vector RTL (no `real` types): `FADD`/`FSUB` (3-guard+sticky `{g,r,t,s}`), `FMUL` (4-cycle 32×32 DSP48E2), `FDIV` (66-cycle radix-2 restoring), `FSQRT` (66-cycle radix-2 digit-by-digit), `FCOPYSIGN`/`FNCOPYSIGN`, `FCOM`/`FUCOM`, `FXAM`, `FILD16/32/64`, `FIST16/32/64`, `FISTT16/32/64`, `FCVT_S`, `FCVT_D`, `FMOV`
  - All 4 IEEE rounding modes (`RNE`/`RD`/`RU`/`RTZ`) and all 3 x87 precision controls (`24b`/`53b`/`64b`)
- `src/tm5_alu.sv` — 32-bit integer ALU (`ALU0` and `ALU1`), link CSR `s58`, long-literal consumption, Sony CSR/tag/dispatch decode, x87 FPU routing, and Stage-2 ops (`sh1/2/3add`, `sll`, `srl`, `sra`, `srai`, `not`).
- `src/tm5_bru.sv` — Branch unit (`br`, `bl`, indirect link jump/call, indirect dispatch `0x0040_0000`, `%from` update, and all 14 conditional branches testing pre-bundle flags).
- `src/tm5_gsb.sv` — Non-blocking 3-pointer circular Gated Store Buffer (`DEPTH=64`, `drain_ptr` / `commit_ptr` / `tail_ptr`) with byte-lane write enables, oldest-to-newest per-byte store-to-load forwarding across both draining and speculative zones, speculative coalescing, zero-stall background commit drain, and 1-cycle rollback (`tail_ptr <= commit_ptr`).
- `src/tm5_lsu.sv` — Load/Store unit covering ROM (`1`/`17`), CMS RAM (`4`/`20`/`12`/`28`, `op=0x40 x=4`), Guest physical DRAM (`op=0x40 x=0`, `op=0x44 d=8/24`) with unaligned 1/2/4-byte accesses and straddling 2-word reads/writes, `local`/`cfg`/`scratch` scratchpad & GPR↔FP transfers, `FLD32`/`FLD64`/raw 16/32/64b FP loads & stores, `FLDCW`/`FSTCW`/`FSTSW`, `FLUSHC` (`0x024`), and ISA I/O `OUT8`/`OUT32`.
- `src/tm5_core.sv` — Pipelined overlapped `IF + EX` TM5 core with BTB, 1-entry skid buffer, 2-cycle load-bypass, multi-cycle FPU stall, non-blocking background GSB drain, and atomic pre-publish fault checking across all 4 slots.
- `src/tm5_icache.sv` — Banked Even/Odd 64-bit BRAM L1 instruction cache (default **64 KiB**, `4096 × 16B`, 16 BRAM36 tiles on UltraScale+; configurable down to 16 KiB) serving any 8-byte-aligned 64-bit or 128-bit bundle (including odd-offset 128-bit straddles) in 1 cycle, with 4-beat 32-bit AXI4 refill on miss.
- `src/tm5_dcache.sv` — 2-way set-associative **Write-Back, Write-Allocate** BRAM L1 data cache (default **64 KiB**, `1024 sets × 2 ways × 32B`, 16 BRAM36 tiles on UltraScale+; configurable down to 16 KiB) unifying CMS RAM, Guest DRAM, and ROM in one tag space, with 1-cycle read/write hits, 8-beat 32-bit AXI4 burst refills & evictions, and automatic dirty-line writeback sweep on halt.
- `src/tm5_axi_top.sv` — FPGA SoC top wrapper (`s_axil_*` 32-bit AXI4-Lite control/debug/UART slave + `m_axi_*` 32-bit AXI4 INCR burst master).
- `src/tm5_axi_w512.sv` — Parameterized 32-bit↔512-bit (AWS F2 `sh_ddr`) / 128-bit (Kria KV260 `S_AXI_HP0`) AXI4 width bridge.

### FPGA Deployment Packages (`aws_f2/`, `kv260/`)
- `aws_f2/design/cl_tm5_top.sv` — AWS EC2 F2 (`f2.6xlarge`, `VU47P`) Custom Logic wrapper wiring AppPF BAR0 OCL AXI4-Lite + 512-bit DDR4 AXI4 + 2-stage reset sync (`PCI IDs 0xF055_1D0F`).
- `aws_f2/build/constraints/cl_tm5_timing.xdc` — 200 MHz (`5.0 ns`) timing constraints for `clk_main_a0`.
- `aws_f2/build/scripts/synth_cl_tm5.tcl` — Vivado out-of-context synthesis, P&R, utilization, and timing report script for `xcvu47p-fsvh2892-2-e`.
- `aws_f2/software/tm5_f2_boot.c` — Linux host loader (`fpga_pci` OCL + XDMA DDR4 upload + live COM1 console + perf counters; supports `-DMOCK_AWS_FPGA` offline compile check).
- `aws_f2/README.md` — Step-by-step AWS F2 Vivado/AFI build & boot runbook.
- `kv260/synth_kv260.tcl` — Vivado synthesis & P&R script for AMD Kria KV260 (`xck26-sfvc784-2LV-c`).

### Simulators & Verification (`sim/`, scripts)
- `sim/tm5_sim.cpp` — Verilator harness for `tm5_core` (`TM5T` ABI, `--sony`, `--test-rollback` covering RF+GSB+CSR+x87 FP, `--stage2`, `--initrd`, `--fdt`, `--stop-marker`, `--echo-uart`, `--progress`, and `--vcd` with `TRACE=1`).
- `sim/tm5_axi_sim.cpp` — Verilator full-SoC harness for `tm5_axi_top` over AXI4-Lite + 128 MiB DDR4 model (default `--rd-lat 10`, `--wr-lat 4`).
- `build.sh` — Strict Verilator lint (`-Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT`) on `tm5_core`, `tm5_axi_top`, and `cl_tm5_top`, builds `tm5-rtl-sim` and `tm5-axi-sim` (`-O3`), and runs `--test-rollback`.
- `compare_rtl.py` — Differential test suite comparing RTL bit-for-bit against `tm5/tm5.py` across all 41 `TM5T` cases.
- `test_csr_fpu_rtl.py` — Verifies Sony CMS CSR banks, `local`/`cfg`/`scratch`, 64-entry translation-tag cache, indirect dispatch, and exact 80-bit IEEE/x87 FPU arithmetic/conversions/rounding/precision modes on both `tm5-rtl-sim` and `tm5-axi-sim`.
- `test_stage2_rtl.py` — Boots `rv32_stage2_cms.build_rv32_stage2()` (19,960 B, 2,495 native TM5 bundles) with an RV32GC+Sv32+OpenSBI guest exercising RV32I/C/M/A, Sv32 paging, 16550 UART → COM1 `0x3F8` + VGA `0xB8000`, and OpenSBI `SHUTDOWN`.
- `test_linux_rtl.py` — Boots a real **RV32GC Linux 6.12.20 kernel + BusyBox initramfs** via native TM5 Stage-2 CMS on `tm5-rtl-sim` or `tm5-axi-sim`.

## Build & verify

Requires `verilator` (tested with Verilator 5.054 on macOS arm64) and Python 3. Build artifacts live in `build/tm5-rtl/` (gitignored).

```sh
# 1. Strict lint (-Wall -Werror on tm5_core, tm5_axi_top, cl_tm5_top) + build + rollback self-test
./rtl/build.sh

# 2. All 41 TM5T differential tests on pipelined tm5_core (1-cycle BRAM)
python3 -B rtl/compare_rtl.py --evidence /path/to/vaio-cms-software-20261213

# 3. All 40 TM5T differential tests on full AXI4 SoC (64 KiB L1I + 64 KiB 2-way WB L1D + DDR4)
python3 -B rtl/compare_rtl.py build/tm5-rtl/tm5-axi-sim --skip-rollback --evidence /path/to/vaio-cms-software-20261213

# 4. Sony CMS CSR + scratchpad + tag cache + 80-bit x87 FPU suite (both core and AXI4 SoC)
python3 -B rtl/test_csr_fpu_rtl.py

# 5. Unmodified Stage-2 RV32GC+Sv32+OpenSBI CMS on both pipelined core and full AXI4 SoC
python3 -B rtl/test_stage2_rtl.py build/tm5-rtl/tm5-rtl-sim
python3 -B rtl/test_stage2_rtl.py build/tm5-rtl/tm5-axi-sim

# 6. Full Linux 6.12.20 RV32GC + BusyBox boot on Verilator RTL (~12 min at ~3.2 Mcyc/s)
python3 -B rtl/test_linux_rtl.py --progress 100000000

# 7. Fast Linux 6.12.20 early-boot DDR4 cache check on full AXI4 SoC (~16s)
python3 -B rtl/test_linux_rtl.py build/tm5-rtl/tm5-axi-sim --budget 50000000 --stop-marker "SBI DBCN extension detected"

# 8. Compile-check AWS F2 host loader offline
cc -O2 -Wall -Wextra -Werror -DMOCK_AWS_FPGA rtl/aws_f2/software/tm5_f2_boot.c -o /tmp/tm5_f2_boot_mock && rm -f /tmp/tm5_f2_boot_mock
```

## AXI4-Lite Register Map (`tm5_axi_top`)

| Offset | R/W | Name | Description |
|---|---|---|---|
| `0x000` | W | `CTRL` | `[0]` start pulse, `[1]` rollback pulse, `[2]` rollback_halt, `[3]` cfg_stage2_en, `[4]` cache_flush |
| `0x004` | R | `STATUS` | `[0]` halted (incl. WB flush), `[5:1]` stop_code, `[8]` io_exit_seen, `[15:9]` uart_count, `[23:16]` io_exit_code, `[24]` link_valid, `[31:27]` flags |
| `0x008`–`0x030` | W | Apertures | `ENTRY_PC`, `STOP_PC`, `BUDGET_LO/HI`, `CODE_START/END`, `ROM_BASE/LEN`, `RAM_BASE/LEN`, `GUEST_LEN` |
| `0x034`–`0x040` | W | AXI Bases | `AXI_CODE_BASE`, `AXI_ROM_BASE`, `AXI_RAM_BASE`, `AXI_GUEST_BASE` (DDR4 offsets) |
| `0x044`–`0x064` | R | Core State | `PC`, `LINK`, `PENDING`, `BUNDLES_LO/HI`, `COMMITS_LO/HI`, `CYCLES_LO/HI` |
| `0x068`–`0x074` | R | Cache Perf | `IC_HITS`, `IC_MISSES`, `DC_HITS`, `DC_MISSES` |
| `0x078` | R | `UART_POP` | `[31]` valid, `[7:0]` popped byte from 256-byte COM1 (`0x03F8`) TX FIFO |
| `0x080`–`0x084` | R | `INIT_MASK` | 64-bit register initialization bitmask (`r0..r61`) |
| `0x100`–`0x1F4` | R/W | `REG[0..61]` | Seed working+shadow register (write) or read live register value (read) |

## Measured Verilator Performance (Stages 1–4)

All measurements below are exact cycle-accurate counts from Verilator 5.054 on the verified workloads (cold-start caches on `tm5-axi-sim`):

| Workload | Bundles | Stage-1/2 FSM (1-cyc BRAM) | Pipelined Core (1-cyc BRAM) | AXI4 SoC (64 KiB TM5800 L1I + 2-way WB L1D, DDR4 10/4) |
|---|---:|---:|---:|---:|
| Rollback self-test (RF+GSB+CSR+FP) | 5 | 24 cyc | **10 cyc** (`2.40×`) | — |
| `sony-7429c` (ROM→RAM copy + sum) | 15,133 | 60,532 cyc (`4.00 cpb`) | **20,185 cyc (`1.33 cpb`, `0.750 BPC`)** | **46,141 cyc (`3.05 cpb`)** |
| `sony-sha1-55` (native SHA-1) | 1,174 | 4,732 cyc (`4.03 cpb`) | **1,625 cyc (`1.38 cpb`, `0.722 BPC`)** | **2,569 cyc (`2.19 cpb`)** |
| All 40/41 `TM5T` suite total | 36,994 | 148,077 cyc (`4.00 cpb`) | **49,601 cyc (`1.34 cpb`, `0.746 BPC`)** | **110,757 cyc (`2.99 cpb`)** |
| Stage-2 RV32GC+Sv32+OpenSBI | 58,058 | 178,089 cyc (`3.067 cpb`) | **61,861 cyc (`1.066 cpb`, `0.938 BPC`)** | **78,860 cyc (`1.358 cpb`, `0.736 BPC`, L1I `99.16%`, L1D `92.09%`)** |
| **Linux 6.12.20 RV32GC (early SBI)** | **26,750,230** | — | — | **31,951,022 cyc (`1.194 cpb`, `0.837 BPC`, L1I `99.997%`, L1D `99.49%`)** |
| **Linux 6.12.20 RV32GC + BusyBox (full boot)** | **1,929,056,497** | — | **2,307,936,491 cyc (`1.196 cpb`, `0.836 BPC`)** | *(projected ~2.35–2.6B cyc from `99.997%` L1I / `99.49%` L1D)* |

*Why 64 KiB 2-way Write-Back L1D scales to real Linux:* `rv32_stage2_cms.py` maintains a 24 KiB software TLB (`ITLB + DTLB_R + DTLB_W`) and hot RV32 architectural state in CMS RAM. Matching the real TM5800's **64 KiB L1I + 64 KiB 2-way Write-Back L1D** (32 BRAM36 tiles = 22% of Kria KV260's 144 BRAM36 and 1.6% of AWS F2 `VU47P`'s 2,016 BRAM36) achieves **`99.997%` L1I** and **`99.49%` L1D** hit rates on real Linux 6.12.20 kernel code over 10-cycle DDR4 latency, sustaining **`1.194 cpb` (`0.837 BPC`)** — within 0.2% of ideal 1-cycle BRAM!

## FPGA Synthesis Projections (Extrapolated, Pre-Vivado)

The numbers below combine our **measured** Verilator BPC (`0.836–0.938` BPC) with typical UltraScale+ $F_{\max}$ ranges (awaiting Vivado synthesis/P&R timing closure on KV260 `XCK26` / AWS F2 `VU47P`; see [`aws_f2/README.md`](aws_f2/README.md)):

| Metric | Kria KV260 (`XCK26`, target 150–200 MHz) | AWS `f2.6xlarge` (`VU47P`, target 200–250 MHz) | Real Sony VAIO TM5800 (Reference) |
|---|---:|---:|---:|
| Cache BRAM footprint (64 KiB L1I + 64 KiB L1D) | 32 / 144 BRAM36 (22%) | 32 / 2,016 BRAM36 (1.6%) | 64 KiB + 64 KiB on-die SRAM |
| Measured BPC (Linux 6.12.20 / Stage-2) | 0.836 (Linux) – 0.938 (warm) | 0.836 (Linux) – 0.938 (warm) | ~0.60–0.75 |
| Projected throughput (bundles/sec) | ~125–185M | ~167–230M | ~250–600M (367–867 MHz) |
| Projected Linux 6.12.20 + BusyBox boot time | ~12–16 s | **~9.5–13 s** | ~4–8 s |

## Roadmap

1. **Stage 1 (done):** Synthesizable integer VLIW core + 1-cycle shadow RF + GSB passing all 41 `TM5T` differential tests.
2. **Stage 2 (done):** Stage-2 RV32GC+Sv32+OpenSBI ISA extensions + byte-lane GSB + guest physical DRAM + ISA I/O running the unmodified 19,960 B native TM5 CMS on Verilator RTL.
3. **Stage 3 (done):** Overlapped `IF + EX` pipeline, 256-entry BTB, 2-cycle load bypass, non-blocking 3-pointer GSB drain, 64 KiB banked L1I + 64 KiB 2-way Write-Back L1D caches, and AXI4-Lite + AXI4 SoC wrapper (`tm5_axi_top`).
4. **Stage 4 (done):** Complete Sony CMS CSR banks + 256×32 scratchpads + 64-entry translation-tag cache (`tm5_csr.sv`), multi-cycle 80-bit IEEE/x87 FPU + 32×80-bit shadow FP bank (`tm5_fpu.sv`), full **Linux 6.12.20 RV32GC + BusyBox** boot verified in Verilator (`1.93B` bundles, `1.196 cpb`), and AWS F2 (`VU47P`) CL shell wrapper, 512-bit AXI4 width bridge, Vivado Tcl/XDC scripts, and `fpga_pci`/XDMA host loader.
5. **Stage 5 (next):** Run Vivado synthesis/P&R (`synth_cl_tm5.tcl` / `aws_build_dcp_from_cl.py`) on AWS F2 (`VU47P`) and Kria KV260 (`XCK26`) (splitting `EX` into `ID/RR` + `EX` if needed for 200+ MHz $F_{\max}$) and boot Linux 6.12.20 on real FPGA silicon.
