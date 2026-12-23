# RV32IMAFDC → TM5800 Native VLIW JIT Architecture

> Target hardware: **Transmeta Crusoe TM5800 (867 MHz)** inside the Sony VAIO PCG-C1MSX, booted from cold/warm CMS takeover (`--mode rv32-wrmsr`) running Linux 6.12.20 (`riscv32` Sv32 + hard-float `IMAFDC`).
> Implementation: [tm5/rv32_jit_vliw.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/rv32_jit_vliw.py), [tm5/rv32_stage2_cms.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/rv32_stage2_cms.py), [tm5/tm5_jit_common.py](file:///Users/fairfieldt/dev/crusoe-tm5/tm5/tm5_jit_common.py).

---

## 1. System Overview & Execution Model

The RV32 frontend is a **self-hosted, 100% general-purpose native TM5800 VLIW dynamic binary translator** living entirely inside Crusoe's hidden CMS DRAM window (`0x00400000..0x00FFFFFF`, invisible to the guest Linux kernel). There is no host OS beneath it — the Stage-2 binary is bare-metal Crusoe firmware, with **zero benchmark-specific or kernel-specific hash matchers**.

```mermaid
flowchart LR
    Guest["RV32IMAFDC Guest<br/>(Linux 6.12.20 Sv32)"] --> Dispatch["TB Dispatch<br/>32K-entry Direct-Mapped Table"]
    Dispatch -- Hit --> Cache["6.75 MiB VLIW Code Cache<br/>Direct-Chained Superblocks & Traces"]
    Dispatch -- Miss --> Tier1["Tier-1 Superblock Compiler<br/>120-insn Decode + Fusion + Unroll"]
    Tier1 --> Sched["128-Cycle 4-Wide VLIW Scheduler<br/>ALU0 | ALU1 | LSU | FPU | BR"]
    Sched --> Pub["Rule-7 Cache Publish<br/>FENCE + FLUSHC + INVAL"]
    Pub --> Cache
    Cache -- "Hot Loop / Edge Profile (Stage 3)" --> Tier2["Tier-2 Hardware-Backed Optimizer<br/>SSA + LDP Alias Hoisting + CMIT/ROLLBACK"]
    Tier2 --> Pub
    Cache -- HW-TLB Miss / MMIO --> IRAM["Patched IRAM Vectors<br/>(+0x010 / +0x080 / +0x090 / +0x0B8)"]
    IRAM -- RAM Sv32 Refill --> Cache
    IRAM -- MMIO / Fault --> Stub["Cold Fault Stub / Rollback<br/>(64K Fault-PC Map)"]
```

### CMS RAM Memory Map (1 MiB Stage-2 Budget)

| Address Range | Size | Purpose |
|---|---:|---|
| `0x00400000..0x004FFFFF` | **1 MiB** | Stage-2 interpreter, HW-TLB handler, Tier-1/Tier-2 VLIW JIT compiler (~157 KiB used, ~890 KiB free) |
| `0x00500000..0x0050FFF0` | 64 KiB | Native CMS call stack (`r47`) |
| `0x00510000..0x0051FFFF` | 64 KiB | Guest architectural state (`x0..x31`, `f0..f31`, CSRs), JIT runtime state, 128-cycle VLIW scheduler window, stub queue, code-page bitmap |
| `0x00520000..0x00525FFF` | 24 KiB | Software ITLB / DTLB_R / DTLB_W fallback caches |
| `0x00540000..0x00BFFFFF` | **6.75 MiB** | Bump-allocated native TM5800 VLIW translation code cache (`64 KiB` watermark) |
| `0x00C00000..0x00C7FFFF` | **512 KiB** | Direct-mapped TB table (`32,768 × 16 B`: `tag_pc\|1`, `satp`, `native_pc`, `priv\|SUM\|MXR`) |
| `0x00C80000..0x00CFFFFF` | **512 KiB** | Open-addressed HW-TLB fault-PC → cold-stub map (`65,536 × 8 B`, 75% max load) |

---

## 2. Host Register Allocation (Zero-Spill Pinning)

TM5800 provides 64 32-bit integer registers (`r0..r63`, with `r63` hardwired to `0`) and 32 80-bit extended FP registers (`w0..w31`). The JIT pins **all 31 RV32 GPRs and guest FPRs in hardware simultaneously**:

| TM5800 Registers | Role in JIT Mode |
|---|---|
| `r63` | RV32 `x0` (hardwired zero) |
| `r1..r15` | Pinned RV32 `x1..x15` (`ra`, `sp`, `gp`, `tp`, `t0..t2`, `s0..s1`, `a0..a5`) |
| `r16..r31` | Pinned VM state (`R_PC`, `R_PRIV`, `R_SATP`, `R_SSTATUS`, `R_TIME_LO/HI`, `R_IRQ_CNT`, `R_FP_DIRTY`, etc.) |
| `r32..r37` | Pinned RV32 `x16..x21` (`a6..a7`, `s2..s5`) — spilled only across interpreter/compiler calls |
| `r38..r40` | `R_T0..R_T2` — rotating effective-address & runtime scratch (preserved across `vec1`!) |
| `r41..r46` | Pinned RV32 `x22..x27` (`s6..s11`) |
| `r47` | Native CMS stack pointer (`R_SP`) |
| `r48..r51` | Pinned RV32 `x28..x31` (`t3..t6`) |
| `r52..r60` | `R_M0..R_M5`, `J_LR`, `R_TMP`, `R_TMP2` — scratch / `vec1` handler temps |
| `w0..w24` | Hardware-pinned RV32 `f0..f24` (binary64 in pure `ext80` under `FPCR=PC=2`; `f25..f31` load on demand into `w25`) |

---

## 3. Superblock Compiler & 4-Wide VLIW Window Scheduler

- **Superblock Formation:** Compiles up to `120` mixed 16/32-bit RV32IMAFDC instructions per block with an intra-block PC map (`JIT_PC_MAP_BASE`) resolving short forward branches and tight backward self-loops directly inside the block.
- **General Idiom Fusion & Control Flow:**
  - `AUIPC + JALR/ADDI`, `LUI + ADDI`, `ROTR` (`0x0AB`), `ANDN`, `SHLADD` (`0x048/0x050/0x058`), 4B big-endian & word-copy fusion, MUL-hoist + 2-way `IMULS`, inline `AMO`/`LR.W`/`SC.W`/`FENCE`, and inline CSR ops.
  - **4-entry Polymorphic Inline Cache (PIC)** for `JALR`/`RET`, leaf `RET` folding (`OFF_JIT_KNOWN_RA`), and runtime-guarded speculative `RET` folding (`OFF_JIT_SPEC_RA`).
  - **Up to 8× self-loop unrolling** + compile-time 2B/4B alignment tracking (`OFF_JIT_ALIGN2/4`).
- **128-Cycle 4-Wide VLIW Window Scheduler (`JIT_SCHED_SLOTS`):** Packs independent `ALU0`/`ALU1`/`LSU`/`FPU`/`BR` atoms into 64-bit and 128-bit VLIW molecules using a packed 64-register scoreboard (`JIT_SCHED_SB`) while enforcing all TM5800 silicon latency rules.

---

## 4. TM5800 Hardware-TLB Sv32 & Hardware FPU

- **Zero-Flush Hardware-TLB:** Maps Sv32 `PTE.U` directly onto TM5800's `local6[0x02]` CPL bit (`CPL=0` S-mode, `CPL=3` U-mode) with selective 1-page `SUM` flushing and patched IRAM refill vectors (`+0x010`, `+0x080`, `+0x090`, `+0x0B8`). MMIO/faults divert cleanly via the 64K `JIT_FAULT_MAP` to `STUB_INTERP`.
- **Direct Hardware FPU (`FPCR = PC=2`, `0x027F`):** Binary64 ops run directly in TM5800's 80-bit `w` registers with lazy `R_FP_DIRTY` spill. Because empirical Sony VAIO measurements proved `FLDCR` (`0x0B8`) is a ~20–25 cycle serializing FPU pipeline barrier on real silicon, hot loops keep `FPCR = PC=2` constant and use zero-`FLDCR` Dekker `TwoProduct` exact FMA (`OFF_JIT_FMA_SPLIT`).

---

## 5. Hardware-First Roadmap (Leveraging Native TM5800 Silicon)

Now that Stage-2 has a full **1 MiB** budget (~890 KiB free) and zero benchmark matchers, optimization focuses exclusively on **general TM5800 hardware capabilities** verified against stock CMS 4.3.0#7:

1. **Native TM5800 Single-Cycle ALU & Unaligned Ops (Stage 1A):**
   - `SEXT` (`0x0C8`: 1-cycle `zext8`/`sext8`/`sext16` for `LBU`/`LB`/`LH`), `ASEL*` (`0x188..0x1FB`: 1-cycle branchless `CMOV` for `SLT*` and short diamond if-conversion), `TRIADD` (`0x008..0x018`: 3-input `x + y + disp`), and native `LDR`/`LDL` + `STR`/`STL` (`0x050/0x058`, `0x054/0x05C`) unaligned guest memory ops.
2. **Hardware Shadow Registers + `COMMIT`/`ROLLBACK` Speculative Superblocks (Stage 1B):**
   - Run compiled superblocks at `CMIT=0` with `COMMIT` (`CMIT=1`) at exits/back-edges and hardware `ROLLBACK` (`0x440`) on fault/trap — lifting per-load `Rule 14` scheduling barriers across arbitrary code and enabling single-atom `check.*`/`limit.*` (`0x020..0x070`) speculative guards.
3. **Physical Alias Hardware (`LDP` `0x100`, `FLDP` `0x180`, `STP`/`STAM` `0x104`/`0x144`) (Stage 2):**
   - Probe and wire TM5800's on-chip protection registers into the general VLIW scheduler so *any* loop automatically hoists loads above prior stores with zero software alias checks.
4. **Tier-2 Hot-Trace / Hot-Loop SSA & Modulo-Scheduled Optimizer (Stage 3):**
   - Lightweight Tier-1 back-edge profiling counters → Tier-2 IR pass with cross-branch/cross-call trace formation, SSA value numbering, store-to-load forwarding, 64-register renaming, tree-height reduction, and `LDP`-backed software pipelining.

---

## 6. Verification Gate

Every change is verified before touching physical hardware via:
- **Static silicon audit (`audit_tm5_blob`):** All empirically proven TM5800 quirks ([TM5800-REAL-SILICON-QUIRKS.md](file:///Users/fairfieldt/dev/crusoe-tm5/docs/TM5800-REAL-SILICON-QUIRKS.md)).
- **Dynamic strict-silicon simulation (`StrictSiliconMachine`):** Cycle-accurate rule enforcement + `interp == jit` bit-exactness across all 32 GPRs, 32 FPRs, CSRs, and RAM.
- **Physical Sony VAIO PCG-C1MSX gate:** `rv32-linux-stress --quick` (5/5) + `/bin/vaio-bench-hf` (8/8 bit-exact) + clean zero-0211 ACPI S4 return.
