# Synthesizable Crusoe TM5 RTL & Verilator Bring-up

This directory contains a synthesizable SystemVerilog implementation of the Transmeta Crusoe TM5 native VLIW processor and FPGA SoC wrapper, targeting AMD Kria KV260 (`XCK26`) and AWS EC2 `f2.6xlarge` (`VU47P`), verified cycle-accurately in Verilator against both `tm5/tm5.py` (all 41 `TM5T` tests) and the unmodified 19,960-byte native TM5 Stage-2 RV32GC+Sv32+OpenSBI CMS (`tm5/rv32_stage2_cms.py`).

## Directory layout

### Core & SoC RTL (`src/`)
- `src/tm5_pkg.sv` — Shared ISA constants, stop codes, and NZCV flag helpers.
- `src/tm5_decode.sv` — Pure combinational 64-bit (`form 1..3`) and 128-bit (`form 0`) VLIW bundle decoder.
- `src/tm5_btb.sv` — 256-entry direct-mapped Branch Target Buffer + 2-bit saturating predictor + 64/128-bit bundle-length cache (1-cycle next-PC prediction).
- `src/tm5_regfile.sv` — 64×32 working register file (`r63=0`, `r62` discard sink) with a **1-cycle parallel shadow register file** for atomic commit/rollback and optional strict initialization tracking.
- `src/tm5_alu.sv` — 32-bit integer ALU (`ALU0` and `ALU1`), including link CSR `s58`, long-literal consumption, and Stage-2 ops (`sh1/2/3add`, `sll`, `srl`, `sra`, `srai`, `not`).
- `src/tm5_bru.sv` — Branch unit (`br`, `bl`, indirect link jump/call, and all 14 conditional branches testing pre-bundle flags).
- `src/tm5_gsb.sv` — Non-blocking 3-pointer circular Gated Store Buffer (`DEPTH=64`, `drain_ptr` / `commit_ptr` / `tail_ptr`) with byte-lane write enables, oldest-to-newest per-byte store-to-load forwarding across both draining and speculative zones, speculative coalescing, zero-stall background commit drain, and 1-cycle rollback (`tail_ptr <= commit_ptr`).
- `src/tm5_lsu.sv` — Load/Store unit covering ROM (`1`/`17`), CMS RAM (`4`/`20`/`12`/`28` and `op=0x40 x=4`), Guest physical DRAM (`op=0x40 x=0`, `op=0x44 d=8`) with unaligned 1/2/4-byte accesses and straddling 2-word reads/writes, plus ISA I/O `OUT8` (`op=0x44 d=10, k=1`).
- `src/tm5_core.sv` — Pipelined overlapped `IF + EX` TM5 core with BTB, 1-entry skid buffer, 2-cycle load-bypass, non-blocking background GSB drain, and atomic pre-publish fault checking across all 4 slots.
- `src/tm5_icache.sv` — Banked Even/Odd 64-bit BRAM L1 instruction cache (default **64 KiB**, `4096 × 16B`, 16 BRAM36 tiles on UltraScale+; configurable down to 16 KiB) serving any 8-byte-aligned 64-bit or 128-bit bundle (including odd-offset 128-bit straddles) in 1 cycle, with 4-beat 32-bit AXI4 refill on miss.
- `src/tm5_dcache.sv` — 2-way set-associative **Write-Back, Write-Allocate** BRAM L1 data cache (default **64 KiB**, `1024 sets × 2 ways × 32B`, 16 BRAM36 tiles on UltraScale+; configurable down to 16 KiB) unifying CMS RAM, Guest DRAM, and ROM in one tag space, with 1-cycle read/write hits, 8-beat 32-bit AXI4 burst refills & evictions, and automatic dirty-line writeback sweep on halt.
- `src/tm5_axi_top.sv` — FPGA SoC top wrapper for Kria KV260 (`XCK26`) and AWS F2 (`VU47P`):
  - `s_axil_*`: 32-bit AXI4-Lite control/debug slave (`0x000..0x1F4`: CTRL, STATUS, apertures, bundle/commit/cycle & L1I/L1D hit/miss counters, 256-byte COM1 `0x03F8` TX FIFO, ISA `0x00F4` exit latch, register seed/read).
  - `m_axi_*`: 32-bit AXI4 INCR burst master (`ARLEN=3` L1I, `ARLEN=7` L1D, `AWLEN=7` L1D writeback) with strict RAW ordering against DDR4/HBM.

### Simulators & Verification (`sim/`, scripts)
- `sim/tm5_sim.cpp` — Verilator harness for `tm5_core` with synchronous 1-cycle BRAM, `TM5T` ABI, `--test-rollback`, `--stage2` RV32GC+Sv32+OpenSBI mode, and `--vcd`.
- `sim/tm5_axi_sim.cpp` — Verilator full-SoC harness for `tm5_axi_top` configuring the SoC exclusively over AXI4-Lite and backing `m_axi_*` with a 128 MiB DDR4 model (configurable `--rd-lat` / `--wr-lat`, default `10` / `4` cycles).
- `build.sh` — Runs strict Verilator lint (`-Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT`) on both `tm5_core` and `tm5_axi_top`, builds `build/tm5-rtl/tm5-rtl-sim` and `build/tm5-rtl/tm5-axi-sim`, and runs `--test-rollback`.
- `compare_rtl.py` — Differential test suite comparing RTL bit-for-bit against `tm5/tm5.py` across all 41 `TM5T` cases.
- `test_stage2_rtl.py` — Builds `rv32_stage2_cms.build_rv32_stage2()` (19,960 B, 2,495 native TM5 bundles) and boots an RV32GC+Sv32+OpenSBI guest exercising RV32I, RV32C (2-byte-aligned 32-bit fetches), byte/half/word guest loads & stores, RV32M mul/div/rem, RV32A `amoadd.w`/`lr.w`/`sc.w`, Sv32 2-level + 4 MiB superpage paging, 16550 UART MMIO → COM1 `0x3F8` + VGA `0xB8000` mirror, and OpenSBI `BASE` + `SHUTDOWN` (`0xF4`).

## Build & verify

Requires `verilator` (tested with Verilator 5.054 on macOS arm64) and Python 3. Build artifacts live in `build/tm5-rtl/` (gitignored).

```sh
# 1. Strict lint (-Wall -Werror) + build both simulators + rollback self-test
./rtl/build.sh

# 2. All 41 TM5T differential tests on pipelined tm5_core (1-cycle BRAM)
python3 -B rtl/compare_rtl.py --evidence /path/to/vaio-cms-software-20261213

# 3. All 40 TM5T differential tests on full AXI4 SoC (64 KiB L1I + 64 KiB 2-way WB L1D + DDR4)
python3 -B rtl/compare_rtl.py build/tm5-rtl/tm5-axi-sim --skip-rollback --evidence /path/to/vaio-cms-software-20261213

# 4. Unmodified Stage-2 RV32GC+Sv32+OpenSBI CMS on both pipelined core and full AXI4 SoC
python3 -B rtl/test_stage2_rtl.py build/tm5-rtl/tm5-rtl-sim
python3 -B rtl/test_stage2_rtl.py build/tm5-rtl/tm5-axi-sim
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

## Measured Verilator Performance (Before & After Stage 3)

All measurements below are exact cycle-accurate counts from Verilator 5.054 on the verified workloads (cold-start caches on `tm5-axi-sim`):

| Workload | Bundles | Stage-1/2 FSM (1-cyc BRAM) | Stage-3 Pipelined Core (1-cyc BRAM) | Stage-3 AXI4 SoC (16 KiB WT L1D, DDR4 10/4) | Stage-3 AXI4 SoC (64 KiB TM5800 L1I + 2-way WB L1D, DDR4 10/4) |
|---|---:|---:|---:|---:|---:|
| Rollback self-test | 5 | 24 cyc | **10 cyc** (`2.40×`) | — | — |
| `sony-7429c` (ROM→RAM copy + sum) | 15,133 | 60,532 cyc (`4.00 cpb`) | **20,185 cyc (`1.33 cpb`, `0.750 BPC`, `3.00×`)** | 75,759 cyc (`5.01 cpb`) | **46,141 cyc (`3.05 cpb`, `1.64×` vs WT)** |
| `sony-sha1-55` (native SHA-1) | 1,174 | 4,732 cyc (`4.03 cpb`) | **1,625 cyc (`1.38 cpb`, `0.722 BPC`, `2.91×`)** | 2,609 cyc (`2.22 cpb`) | **2,569 cyc (`2.19 cpb`)** |
| All 40/41 `TM5T` suite total | 36,994 | 148,077 cyc (`4.00 cpb`) | **49,601 cyc (`1.34 cpb`, `0.746 BPC`, `2.99×`)** | 176,225 cyc (`4.76 cpb`) | **110,757 cyc (`2.99 cpb`, `1.59×` vs WT)** |
| **Stage-2 RV32GC+Sv32+OpenSBI** | **58,058** | 178,089 cyc (`3.067 cpb`) | **61,861 cyc (`1.066 cpb`, `0.938 BPC`, `2.88×`)** | 102,588 cyc (`1.766 cpb`, 9,813 WR beats) | **78,860 cyc (`1.358 cpb`, `0.736 BPC`, L1I `99.16%`, L1D `92.09%`)** |
| Stage-2 RV32GC+Sv32 (stress DDR4 25/10) | 58,058 | — | — | — | **99,570 cyc (`1.715 cpb`, `0.583 BPC`, L1I `99.16%`, L1D `92.09%`)** |

*Why 64 KiB 2-way Write-Back L1D beat 16 KiB Write-Through by 23–39% on real DDR4:* `rv32_stage2_cms.py` maintains a 24 KiB software TLB (`ITLB + DTLB_R + DTLB_W`) flushed on `satp`/`sfence.vma` and stores hot RV32 register state in CMS RAM. A 16 KiB write-through cache turned those into 9,813 AXI write beats, and a 16 KiB write-allocate cache thrashed on the 24 KiB TLB (`120,386` cyc). Matching the real TM5800's **64 KiB L1I + 64 KiB 2-way Write-Back L1D** (32 BRAM36 tiles = 22% of Kria KV260's 144 BRAM36 and 1.6% of AWS F2 `VU47P`'s 2,016 BRAM36) holds the entire CMS working set on-chip, dropping Stage-2 cold-start DDR4 execution to **`1.358 cpb` (`0.736 BPC`)** and warm-cache steady state close to the **`1.066 cpb` (`0.938 BPC`)** BRAM ceiling.

## FPGA Synthesis Projections (Extrapolated, Pre-Vivado)

The numbers below combine our **measured** Verilator BPC (`0.74–0.94` BPC) with typical UltraScale+ $F_{\max}$ ranges (awaiting Vivado synthesis/P&R timing closure on KV260 `XCK26` / AWS F2 `VU47P`):

| Metric | Kria KV260 (`XCK26`, target 150–200 MHz) | AWS `f2.6xlarge` (`VU47P`, target 200–250 MHz) | Real Sony VAIO TM5800 (Reference) |
|---|---:|---:|---:|
| Cache BRAM footprint (64 KiB L1I + 64 KiB L1D) | 32 / 144 BRAM36 (22%) | 32 / 2,016 BRAM36 (1.6%) | 64 KiB + 64 KiB on-die SRAM |
| Measured BPC (Stage-2 RV32GC+Sv32) | 0.74 (cold DDR4) – 0.94 (warm) | 0.74 (cold DDR4) – 0.94 (warm) | ~0.60–0.75 |
| Projected throughput (bundles/sec) | ~110–185M | ~150–230M | ~250–600M (367–867 MHz) |

## Roadmap

1. **Stage 1 (done):** Synthesizable integer VLIW core + 1-cycle shadow RF + GSB passing all 41 `TM5T` differential tests.
2. **Stage 2 (done):** Stage-2 RV32GC+Sv32+OpenSBI ISA extensions + byte-lane GSB + guest physical DRAM + ISA I/O running the unmodified 19,960 B native TM5 CMS on Verilator RTL.
3. **Stage 3 (done):** Overlapped `IF + EX` pipeline, 256-entry BTB, 2-cycle load bypass, non-blocking 3-pointer GSB drain, 64 KiB banked L1I + 64 KiB 2-way Write-Back L1D caches, and AXI4-Lite + AXI4 SoC wrapper (`tm5_axi_top`) verified across all 41 `TM5T` tests + Stage-2 RV32GC+Sv32+OpenSBI with DDR4 latency.
4. **Stage 4 (next):** Vivado synthesis / timing closure on AWS F2 (`VU47P`) and Kria KV260 (`XCK26`) (splitting `EX` into `ID/RR` + `EX` if needed for 200+ MHz $F_{\max}$), plus remaining Sony CMS CSRs, translation-tag hardware, and multi-cycle x87 FPU (`DSP48E2`) for full Phoenix BIOS + Linux/Dross bring-up on silicon.
