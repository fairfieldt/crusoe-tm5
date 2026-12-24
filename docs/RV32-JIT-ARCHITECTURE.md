# RV32IMAFDC → TM5800 Native VLIW JIT Architecture

> Target hardware: **Transmeta Crusoe TM5800 (867 MHz)** inside the Sony VAIO PCG-C1MSX, booted via warm CMS takeover (`--mode rv32-wrmsr`) running Linux 6.12.20 (`riscv32` Sv32 + hard-float `IMAFDC`).
> Implementation: [tm5/rv32_jit_vliw.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/rv32_jit_vliw.py), [tm5/rv32_stage2_cms.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/rv32_stage2_cms.py), [tm5/tm5_jit_common.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/tm5_jit_common.py), [tm5/vaio_tm5800_hw_probe.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/vaio_tm5800_hw_probe.py).

---

## 1. System Overview & Execution Model

The RV32 frontend is a **self-hosted, 100% general-purpose native TM5800 VLIW dynamic binary translator** residing entirely inside Crusoe's hidden CMS DRAM window (`0x00400000..0x00FFFFFF`, invisible to the guest Linux kernel). There is no host OS beneath it — Stage-2 is bare-metal Crusoe firmware with **zero benchmark-specific or kernel-specific hash matchers**.

```mermaid
flowchart LR
    Guest["RV32IMAFDC Guest<br/>(Linux 6.12.20 Sv32)"] --> Dispatch["TB Dispatch<br/>32K-entry Direct-Mapped Table"]
    Dispatch -- Hit --> Cache["6.75 MiB VLIW Code Cache<br/>Direct-Chained Superblocks & Traces"]
    Dispatch -- Miss --> Tier1["Tier-1 Superblock Compiler<br/>112-insn, 1x Loop, Cross-Page JAL (4 hops)"]
    Tier1 --> Sched["128-Cycle 4-Wide VLIW Scheduler<br/>ALU0 | ALU1/FPU | LSU | BRU + CMIT=0/ROLLBK"]
    Sched --> Pub["Rule-7 Cache Publish<br/>FENCE + FLUSHC + INVAL"]
    Pub --> Cache
    Cache -- "2nd STUB_IRQ Hit (~8,192 insns)" --> Tier2["Tier-2 Hot-Block Optimizer<br/>232-insn, 8x/4x/2x Unroll, 12 Cross-Page Hops<br/>In-Place J_BLK_START Trampoline Patch"]
    Tier2 --> Pub
    Cache -- HW-TLB Miss / Fault --> IRAM["Patched IRAM Vectors<br/>(+0x010 / +0x080 / +0x090 / +0x0B8)"]
    IRAM -- RAM Sv32 Refill --> Cache
    IRAM -- MMIO / RO / Fault --> Stub["Cold Fault / STUB_ROLLBACK<br/>(64K Fault-PC Map + HW ROLLBK)"]
```

### CMS RAM Memory Map (1 MiB Stage-2 Budget)

| Address Range | Size | Purpose |
|---|---:|---|
| `0x00400000..0x004FFFFF` | **1 MiB** | Stage-2 interpreter, HW-TLB handler, Tier-1/Tier-2 VLIW JIT compiler (`~173 KiB` used, `~875 KiB` free) |
| `0x00500000..0x0050FFF0` | 64 KiB | Native CMS call stack (`r47`) |
| `0x00510000..0x0051FFFF` | 64 KiB | Guest architectural state (`x0..x31`, `f0..f31`, CSRs), JIT runtime state, 128-cycle VLIW scheduler window (`+0x2000`), code-page bitmap (`+0x4000`), Tier-1 seen bitmap (`+0x8000`), 256-entry PC map (`+0xA000`), 128-entry stub queue (`+0xB000`) |
| `0x00520000..0x00525FFF` | 24 KiB | Software ITLB / DTLB_R / DTLB_W fallback caches |
| `0x00540000..0x00BFFFFF` | **6.75 MiB** | Bump-allocated native TM5800 VLIW translation code cache (`64 KiB` watermark) |
| `0x00C00000..0x00C7FFFF` | **512 KiB** | Direct-mapped TB table (`32,768 × 16 B`: `tag_pc\|1`, `satp`, `native_pc`, `gen\|FS\|priv\|SUM\|MXR`) |
| `0x00C80000..0x00CFFFFF` | **512 KiB** | Open-addressed HW-TLB fault-PC → cold-stub map (`65,536 × 8 B`, 75% max load) |

---

## 2. Host Register Allocation & Hardware Shadowing

TM5800 provides 64 32-bit integer registers (`r0..r63`, `r63 == 0`) and 32 80-bit extended FP registers (`w0..w31`). Live physical Sony VAIO silicon probing (`T6`, [TM5800-REAL-SILICON-QUIRKS.md](file:///Users/fairfieldt/dev/crusoe-tm5/docs/TM5800-REAL-SILICON-QUIRKS.md)) proved that **`r0..r47` are hardware-shadowed by `CMIT=0`/`ROLLBK`**, while **`r48..r63` are unshadowed**:

| TM5800 Registers | Shadowed? | Role in JIT Mode |
|---|---|---|
| `r63` | — | RV32 `x0` (hardwired zero) |
| `r1..r15` | **Yes** | Pinned RV32 `x1..x15` (`ra`, `sp`, `gp`, `tp`, `t0..t2`, `s0..s1`, `a0..a5`) |
| `r16..r31` | **Yes** | Pinned VM state (`R_PC`, `R_PRIV`, `R_SATP`, `R_SSTATUS`, `R_TIME_LO/HI`, `R_IRQ_CNT`, etc.) |
| `r32..r37` | **Yes** | Pinned RV32 `x16..x21` (`a6..a7`, `s2..s5`) — spilled only across interpreter/compiler calls |
| `r38..r40` | **Yes** | `R_T0..R_T2` — rotating effective-address & runtime scratch (preserved across `vec1`) |
| `r41..r46` | **Yes** | Pinned RV32 `x22..x27` (`s6..s11`) |
| `r47` | **Yes** | Native CMS stack pointer (`R_SP`) |
| `r48..r51` | **No** | Pinned RV32 `x28..x31` (`t3..t6`) — scheduler commits in-place before writing `r48..r51` |
| `r52..r61` | **No** | `R_M0..R_M5`, `J_LR`, `R_TMP`, `R_TMP2`, `R_FP_DIRTY` — scratch / `vec1` temps |
| `w0..w24` | — | Hardware-pinned RV32 `f0..f24` (binary64 in `ext80` under `FPCR=PC=2`; `f25..f31` load on demand into `w25`) |

---

## 3. Two-Tier General-Purpose Optimizing Compiler

### Tier-1 (First Compile — Low Latency, Compact I-Cache)
- `112`-instruction superblock budget, `1×` loops (zero cold-loop unrolling), up to `4` cross-page `JAL`/`AUIPC+JALR` inline hops.
- Every block's `STUB_IRQ` encodes `R_PC | 1` (bit 0 = Tier-1 tag) and passes `J_BLK_START` in `R_T1`.

### Tier-2 (Zero-Overhead Hot-Block Optimizer)
- Reuses the existing `STUB_IRQ` poll (`JIT_IRQ_RELOAD = 4096` guest insns) with a 2 KiB 2-hit filter (`JIT_T1_SEEN_BITMAP`, promoting on the 2nd hit = `~8,192` guest instructions, `< 0.05 ms` on 867 MHz VAIO, zero hot-path cycles).
- **Device ports in the poll:** a busy guest reads the PCI IRQ port (`0xA0`) every 128 us and the i8042 (`0x64`) every 0.5 ms by TSC; each read costs about 2,000 cycles on the VAIO (QUIRKS 5.7). `wfi` sets `R_IRQ_CNT = JIT_IRQ_CNT_WFI`, which makes the next poll read the PCI IRQ port at once. The UART latches THR-empty only while its interrupt is enabled, so polled console output does not send every poll and `sret` through the slow path.
- Recompiles with **`232`-instruction budget**, up to **`12` cross-page `JAL` inline hops**, and aggressive unrolling (**`8×`** for `<=10`-insn loops, **`4×`** for `11..32`-insn loops, **`2×`** for `33..72`-insn loops, **`2×`** for `<=16`-insn FP loops).
- Installs the Tier-2 block into `JIT_TB_BASE` and **patches bundle 0 of the old Tier-1 `J_BLK_START` in-place to `br nat2`** (Rule-7 `FLUSHC + FENCE`), upgrading all existing chained callers and ICs with zero code-cache flush.

### General Codegen & Superblock Passes (Zero Benchmark Matchers)
- **Cross-Page `JAL`/`RET` Inlining + 4-Deep RA Stack (`JIT_RA_STACK_BASE`):** `jit_switch_page` switches `(J_PHYS_BASE, J_PAGE_END)` via ITLB/`sv32_walk` and marks every visited page in `JIT_CODE_PAGE_BITMAP` (preserving exact `sfence.vma va` invalidation). Nested calls push/pop return PCs for exact leaf (`OFF_JIT_KNOWN_RA`) or 2-bundle runtime-guarded (`OFF_JIT_SPEC_RA`) `RET` folding back across pages.
- **Stack-Slot Store-to-Load Forwarding (`JIT_SP_CACHE`):** 8-entry compile-time `(sp_delta + imm) → host_reg` cache tracking `addi sp, sp, simm` deltas and invalidating on register writes, merge labels, or non-`sp`/sub-word stores. Eliminates redundant prologue/epilogue `lw ra/s0..s11, off(sp)` loads (0 bundles when `dst == cached`, 1-cycle `mov` otherwise) while preserving exact `OFF_JIT_KNOWN_RA`.
- **Native TM5800 ISA Idioms:**
  - Single-cycle `EXT8` (`0x0C8` ALU0 `zext8`/`sext8`) and `SEXT` (`0x0C8` ALU1 `sext16`) for `LBU`/`LB`/`LH`.
  - Branchless `ASEL*` (`0x188..0x1F8`) for `SLT*` and 1-instruction short-diamond if-conversion.
  - `ROTR` (`0x0AB`), `ANDN` (`0x110`), `SHLADD` (`0x048/0x050/0x058`), `AUIPC+JALR/ADDI`, `LUI+ADDI`, `subi.c`/`andi.c` branch fusion, 2-way pipelined `IMULS`, inline `AMO`/`LR.W`/`SC.W`, and inline CSRs.

---

## 4. Unified 4-Wide VLIW Scheduler, `CMIT=0`/`ROLLBK`, and Hardware FPU

- **Unified Integer + FPU 128-Cycle Window (`JIT_SCHED_SLOTS`):** Packs `ALU0`, `ALU1`/FPU (`jit_sched_fpu`), `LSU`, and `BRU` into 64-bit (`Form-1/2/3`) and 16B-aligned 128-bit (`Form-0`) molecules with exact scoreboard enforcement (Rules 1–14, `lsu_delay=2`, `load_delay=2`, Rule 9 `st_cms_delay=2`, Rule 11 `FPU→FPU >= 4`, Rule 12 `FPU→FST >= 5`, alignment-pad scoreboard compensation).
- **Zero-Flush Multi-Subwindow `CMIT=0` Speculation + `ROLLBK`:**
  - Backed by live VAIO silicon probes (`T12a`–`T12e`): pure ALU ops and HW-TLB loads (`x=48`) execute under `CMIT=0` without raising `BARRIER`, co-bundling into compact 64-bit Form-1 `{ ALU1 | ld }`.
  - Branches, the 13th guest store of a window, guest loads into `r48..r51` (a load in flight at the commit survives a later `ROLLBK`, QUIRKS 5.6), and other unshadowed `r48..r51` writes commit the active sub-window in-place (`SLF_FORCE_CMIT1`, zero flush). Any faulting load/store/guard diverts to **`STUB_ROLLBACK`** executing real TM5800 `ROLLBK` (`0x44000000, 0x54800003`) to restore `r0..r47` atomically before re-entering the interpreter at `OFF_SH_SPEC_PC`.
  - **Adaptive non-speculative sites (as stock CMS retranslates faulting regions):** `jit_spec_rollback` interprets the window up to and including the faulting access, then counts that access in `JIT_NOSPEC_BASE` unless it ended in a guest trap. After 4 rollbacks (device or unaligned access) the block is retranslated in place with that access outside any `CMIT=0` window, so it uses the ordinary `STUB_LOAD`/`STUB_STORE` path.
  - **Address calcs cross guest stores (`OFF_SH_EA_BARRIER`):** `rs1 + imm` goes to a rotating scratch register (`r38..r40`) that is not guest state, and a trap in this mode always restarts at a guest PC, so the calc may move above earlier `d=56` stores (not above branches, return points or CMS stores). A run of `sw rs, imm(base)` issues one store per molecule instead of one per three.
  - **Gated stores (QUIRKS 5.5):** up to 12 guest stores per window (`JIT_SCHED_ST_MAX`) stay uncommitted as `STAM` with `CMIT=0`; the next one closes the window with `d=56`, `CMIT=1`. MULs and the merged 4-byte load/store/copy patterns stay inside the window too (`jcg_load_fused`, `jcg_store_fused`). A MUL takes 3 of the 31 store buffer entries, so the 7th one of a window (`JIT_SCHED_MUL_MAX`) starts a new one. The first version (7d7a83c) did not count them: X's pixel blending overflowed the buffer and froze the VAIO.
  - **Loads move above gated stores (QUIRKS 5.4):** a load into `x1..x27` may move up to the second molecule of its window, but not above a store with the same base register and overlapping offsets, or a guest `FENCE`. It then becomes `LDP slot` (6 slots), and the slot is added to the masks of the `STAM`s it passed. Traps with cause 1, 10 or 11 roll the window back. A trap nobody expects is shown on the panel and ends in an S4 power cycle (`rv32_stage2_trap.py`).
  - **Alias adaptation:** traps with cause 10 or 11 are counted per access in the same table under the key with bit 31 flipped. After 4, the access stays speculative, but starts a new window if slots are live, and no later load moves above it (`jcg_alias_preflight`, `jcg_alias_placed`). The molecule after the commit of a window with `LDP`s holds no guest access (`jit_sched_win_sync`, `jit_sched_reset`). Without either rule the VAIO rolled back on every pass of some loops: Dhrystone fell to 1.5 DMIPS in one of two runs.
  - **No alignment checks in the HW-TLB path:** real silicon does unaligned `x=48`/`d=56` accesses inside a page and traps with cause 2 before any effect when one crosses a page (QUIRKS 3.5). `mem_load`/`mem_store` complete misaligned accesses bytewise, so the interpreter, the stubs and the native path agree; only atomics raise misaligned exceptions.
  - **Gated stores and `LDP` on the VAIO (2026-12-23), six runs in three boots, vs. two runs of the version before them:** Dhrystone 732-796 vs. 680-728 DMIPS, CoreMark 9,656-11,222 (five of six above 10,860) vs. 10,206-10,751, Quicksort 2.34-2.38 vs. 2.34 Mkeys/s, SHA-256 16.6-16.8 vs. 16.8 MiB/s, Sieve 141-150 vs. 149, Mandelbrot 60.8-61.6 vs. 61.5 MFLOPS, XOR blit 245-251 vs. 256 MiB/s (slightly slower), syscalls 621-699 vs. 679-690 kcalls/s. Stress 5/5; all checksums match.
    With the multiplies counted (two runs): Dhrystone 803-807, CoreMark 10,507-10,929, Quicksort 2.36-2.39, SHA-256 16.6-16.7, Sieve 148, Mandelbrot 62.5-62.8, XOR blit 245-251, syscalls 696-720; stress 5/5; Fluxbox under load for 268 s until the planned power cycle.
  - **First speculation version vs. speculation off (VAIO, 2026-12-23):** boot to telnet 55.9 s vs. 59.8 s; stress 5/5; SHA-256 13.5 vs. 12.4 MiB/s, Sieve 139.7 vs. 136, Dhrystone 646 vs. 559 DMIPS, CoreMark 9,686 vs. 9,877, Quicksort 2.08 vs. 2.02 Mkeys/s, XOR blit 230 vs. 243 MiB/s, Mandelbrot 58.3 vs. 60.7 MFLOPS, syscalls 552 vs. 550 kcalls/s. All 8 checksums match.
- **Zero-`FLDCR` Hardware FPU & Compacted Dekker FMA:**
  - Keeps `FPCR = PC=2` (`0x027F`) constant (avoiding `FLDCR`'s empirically measured ~20–25 cycle silicon pipeline barrier).
  - All 4 RV32D FMA ops (`FMADD.D`/`FMSUB.D`/`FNMSUB.D`/`FNMADD.D`) use exact Dekker `TwoProduct` + Knuth `TwoSum` + Sterbenz (`exp_p <= exp_s + 50`) with setup dual-issued via `JIT_SCHED_SLOTS`, zero-`br done` fallthrough, and `STUB_FMA` cold edge-case fallback (100% IEEE-754 bit-exact, 0.0000% bailouts on Mandelbrot).
  - Unrolled FP loops use `STUB_FP_BR` on cold exits so hot fallthrough stays inside the VLIW window with zero `orl R_FP_DIRTY` and zero drain NOPs (cutting Mandelbrot to **74.33 cycles/iter** in strict-silicon simulation).

---

## 5. Verification Gate

Every commit passes before touching physical hardware:
- **Static real-silicon audit (`test_vaio_real_silicon_audit.py`):** 6/6 checks enforcing all proven TM5800 quirks ([TM5800-REAL-SILICON-QUIRKS.md](file:///Users/fairfieldt/dev/crusoe-tm5/docs/TM5800-REAL-SILICON-QUIRKS.md)).
- **Dynamic strict-silicon simulation (`Stage2TestCPU`, `enforce_silicon=True`):** Cycle-accurate rule enforcement + `r0..r47` shadow `ROLLBK` model + `interp == jit` bit-exactness (`test_11`, `test_15`, `test_21`, `test_23`, `test_24`, `test_25`, `test_rv32_jit_hw_fpu.py`, `test_09`).
- **Architectural acceptance (`test_rv32_acceptance.py`):** riscv-tests and the custom `sstatus.FS`, Sv32 and edge tests, interpreter and JIT. Run it for every JIT change: an FS fault (FP code running with the FPU off) sat on `main` from 2026-12-22 to 12-24 because it was left out.
- **Speculation fuzzer (`fuzz_rv32_jit_spec.py SEED0 SECONDS WORKERS`):** interpreter vs. JIT on random programs with device, unmapped and unaligned accesses, random TLB evictions, trashed handler registers and merged byte accesses, and hot loops of aliasing loads and stores that must stop rolling back. `test_25` runs its directed cases and three seeds that used to fail.
- **Physical Sony VAIO PCG-C1MSX gate:** `rv32-linux-stress --quick` (5/5), `/bin/vaio-bench-hf` (8/8 bit-exact), and `tools/vaio_desktop_check.py` with pictures: Fluxbox comes up and stays up while terminals scroll, open and close. The first two alone missed a freeze that only X triggered (cause 12, QUIRKS 5.5).
