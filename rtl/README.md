# Synthesizable Crusoe TM5 RTL & Verilator Bring-up

This directory contains a synthesizable SystemVerilog implementation of the recovered Transmeta Crusoe TM5 native VLIW integer core, paired with a Verilator C++ testbench implementing the exact `TM5T` fixture ABI used by [runners/compare.py](../runners/compare.py).

## Directory layout

- `src/tm5_pkg.sv` — Shared ISA constants, stop codes, and NZCV flag helpers.
- `src/tm5_decode.sv` — Pure combinational 64-bit (`form 1..3`) and 128-bit (`form 0`) VLIW bundle decoder.
- `src/tm5_regfile.sv` — 64×32 working register file (`r63=0`, `r62` discard sink) with a **1-cycle parallel shadow register file** for hardware commit/rollback and optional strict initialization tracking.
- `src/tm5_alu.sv` — 32-bit integer ALU (instantiated twice: `SLOT1=0` for `ALU0`, `SLOT1=1` for `ALU1`), including link CSR `s58` ops and long-literal consumption.
- `src/tm5_bru.sv` — Branch unit (`br`, `bl`, indirect link jump/call, and all 14 conditional branches testing pre-bundle flags).
- `src/tm5_gsb.sv` — Parameterized Gated Store Buffer (`DEPTH=64`) with associative store-to-load forwarding, address coalescing, in-order commit drain, and 1-cycle rollback flush.
- `src/tm5_lsu.sv` — Load/Store unit (ROM space `1`/`17`, RAM space `4`/`20`/`12`/`28`, alignment & bounds checks, GSB forwarding).
- `src/tm5_core.sv` — Top-level core with atomic pre-publish fault checking across all 4 slots, 128-bit instruction fetch port, and clean ready/valid memory ports suited for UltraScale+ BRAM/URAM or AXI4 wrappers (AMD Kria KV260 `XCK26` / AWS EC2 `f2.6xlarge` `VU47P`).
- `sim/tm5_sim.cpp` — Verilator harness implementing the 296-byte `TM5T` fixture ABI, synchronous 1-cycle BRAM simulation, optional VCD waveform output (`--vcd`), and a dedicated 1-cycle hardware rollback self-test (`--test-rollback`).
- `build.sh` — Runs strict Verilator lint (`-Wall -Werror-LATCH -Werror-WIDTH -Werror-UNOPTFLAT`), compiles `build/tm5-rtl/tm5-rtl-sim`, and runs `--test-rollback`.
- `compare_rtl.py` — Differential suite verifying `tm5-rtl-sim` bit-for-bit against `tm5/tm5.py`.

## Build & verify

Requires `verilator` (tested with Verilator 5.054 on macOS arm64) and Python 3.

```sh
./rtl/build.sh
python3 -B rtl/compare_rtl.py
# With Sony VAIO flash evidence (adds ROM checksum loops, CMS entry, and SHA-1):
python3 -B rtl/compare_rtl.py --evidence /path/to/vaio-cms-software-20261213
```

### Current verification coverage (Stage 1)

All **41 differential tests** match `tm5/tm5.py` bit-for-bit (PC, all initialized registers, flags, link, bundle/commit/pending counts, RAM contents, and stop reason):

- **1 hardware rollback self-test:** speculative register clobbers + uncommitted GSB stores + GSB store-to-load forwarding + fault + **1-cycle shadow RF & GSB rollback**.
- **17 synthetic native cases** + **1 GSB coalescing/multi-store drain case**.
- **14 Gate-2 RV32I native microprograms** emitted by `tm5/rv32_tm5.py`.
- **4 captured Sony VAIO ROM copy/checksum loops** (`1,573` and `15,133` bundles each, valid + corrupted controls).
- **1 captured Sony CMS entry fault check** (`0x11ADD0`).
- **3 captured Sony CMS SHA-1 compression runs** (`1,174` bundles each, verified against `hashlib.sha1`).

Build artifacts live in `build/tm5-rtl/` (gitignored).

## Real-hardware FPGA performance expectations

The current Stage-1 core is a clean, unpipelined multi-cycle FSM (~4.0 cycles/bundle) focused on exact transactional semantics and differential verification. Below is what to expect once pipelined (5–6 stages, 128-bit I-cache, 64 KiB BRAM L1D, background GSB commit drain, and 1–2 MiB URAM L2) on AMD UltraScale+:

| Metric | Stage-1 FSM (current) | Optimized 5–6 Stage Pipeline (KV260 `XCK26`) | Optimized 5–6 Stage Pipeline (AWS `f2.6xlarge` `VU47P`) | Real Sony VAIO TM5800 (Reference) |
|---|---:|---:|---:|---:|
| Clock ($F_{\max}$) | ~150 MHz | **150–200 MHz** | **200–250 MHz** | 367–867 MHz (LongRun) |
| Sustained BPC | ~0.25 | **0.65–0.80** | **0.65–0.80** | ~0.60–0.75 |
| Throughput (bundles/sec) | ~37M | **~100–160M** | **~130–200M** | ~250–600M |
| Relative to 867 MHz VAIO | ~6–8% | **~20–30%** (~35–45% of 367 MHz mode) | **~25–35%** | 100% |
| Cold ROM + CMS inflate (`33.1M` bundles) | ~0.9 s | **~0.2–0.3 s** | **~0.17–0.25 s** | ~0.06–0.10 s |
| Full Phoenix BIOS POST (`~1.5B` bundles) | ~40 s | **~9–15 s** | **~7–11 s** | ~3–5 s |

Key microarchitectural steps to reach 150–200 MHz at ~0.7 BPC:

1. **5–6 stage in-order VLIW pipeline** (`IF` → `ID/RR` → `EX` → `MEM` → `WB`) with full `EX`/`MEM` bypass and a small 256-entry BTB.
2. **Distributed-RAM (LUTRAM) replicated RF read ports** + FF shadow bank (avoids 64:1 mux congestion on the critical path).
3. **Dual-bank / non-blocking GSB** so committed stores drain into L1D in the background without stalling subsequent speculative bundles, with CAM lookup pipelined alongside L1D tag compare.
4. **AXI-Lite control + AXI4 memory wrapper** so the exact same core drops into both AWS F2 (`VU47P` + x86 host) and Kria KV260 (`XCK26` + Quad ARM A53 PS).

## Roadmap

1. **Stage 1 (done):** Synthesizable integer VLIW core + shadow RF + GSB passing all 41 `TM5T` differential tests in Verilator.
2. **Stage 2:** Add Stage-2 RV32GC+Sv32 CMS opcodes (`sll`/`srl`/`sra`, `sh1/2/3add`, `mul`/`div` steps, byte/halfword LSU lanes, shadow-mask/trap CSRs) and run `tm5/rv32_stage2_cms.py` directly on Verilator.
3. **Stage 3:** Pipeline to 1 bundle/cycle peak (`IF/ID/EX/MEM/WB`), add BRAM L1I/L1D + URAM L2 + non-blocking GSB drain, and wrap in AXI-Lite/AXI4 for AWS F2 & Kria KV260 synthesis.
4. **Stage 4:** Add remaining Sony CMS CSRs, translation-tag hardware, and multi-cycle 80-bit x87 FPU (`DSP48E2`) to boot Phoenix + Linux/Dross on real FPGA silicon.
