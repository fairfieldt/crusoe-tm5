# Transmeta Crusoe TM5800 Real-Silicon Microarchitectural Quirks

Empirical catalog of real-silicon TM5800 (P95 VLIW) hardware constraints discovered while bringing up native VLIW runtimes (RV32GC+Sv32 Linux + JIT, Motorola 68000 Macintosh System 6 + JIT, and Stage-1/Stage-2 warm-boot loaders) on a physical **Sony VAIO PCG-C1MSX** (867 MHz TM5800, 128 MiB SDRAM / 16 MiB CMS RAM, ALi M7101/M1535D+, ATI Mobility Radeon M6, stock **CMS 4.3.0#7** `20020207 23:55`).

Every entry below was **forgiven by `qemu-system-tm5` and/or `tm5.py`** but caused hangs, silent data corruption, or broken hardware accesses on physical TM5800 silicon — and was subsequently verified against direct disassembly of stock Sony CMS 4.3.0#7.

---

## 1. Exposed Pipeline & Interlock Latencies

### 1.1 ALU / Load → Dependent LSU Delay (`lsu_delay = 2`)
- **Rule:** At least **2 intervening molecules** must separate any ALU or load write to register `rX` from an LSU atom using `rX` as base address (`y`) or store value (`x`).
- **Real-silicon failure:** Issuing an LSU atom at distance 1 or 2 consumes the stale pre-write value of `rX`, dereferencing garbage or storing stale data.
- **Stock CMS 4.3.0#7 evidence:** Universally observed across CMS; enforced statically by `TM5Asm(lsu_delay=2)` and dynamically by `StrictSiliconMachine`.
- **Cross-branch caveat:** Latencies cross unconditional/conditional branches, calls, and returns. Ensure `lsu_delay = 2` is drained before branching into a target whose entry bundle issues an LSU atom.

### 1.2 Load → Consumer Delay (`load_delay = 2`)
- **Rule:** At least **2 intervening molecules** must separate any memory / `local6` load (or `PROBE.guest.8` `op=0x008`) writing `rD` from any consumer of `rD` — **including across branches, calls, and returns**.
- **Real-silicon failure:** Reading `rD` too early reads the stale value; silent corruption or wild jump.
- **Note:** On-chip `LDR.local` (`op=0x053`, `local5[8..9]`) has 1-cycle latency, whereas RAM/MMIO/`local6` loads require 2 intervening molecules.

### 1.3 `CALL` → `MFLR` Dependency (`dist >= 1`)
- **Rule:** Never place `MFLR` (`RDCSR d, 460:58`) at molecule 0 of a direct `CALL` target. At least **1 intervening independent molecule** must execute before `MFLR`.
- **Real-silicon failure:** Immediate `MFLR` at molecule 0 intermittently captures the **stale** previous `%link` register (layout/cache-sensitive infinite loop or popping `0x00000000` on return).
- **Stock CMS 4.3.0#7 evidence:** Across **2,944** direct calls to **732** distinct in-image targets, **0** begin with `MFLR`; minimum observed distance is 1 bundle.
- **Fix:** `push_lr` emits `ADDI R_SP, R_SP, -4` as bundle 0, then `MFLR lr` as bundle 1 (size-neutral, hides the hazard).

### 1.4 `MTLR` → `RET` / `CALL_LINK` / `INVAL` Delay (`3 NOPs + FENCE`)
- **Rule:** Writing `%link` via `MTLR` (`WRCSR 460:58, y`) requires **3 intervening molecules + `FENCE`** before `RET` (`0x00000000`), `CALL_LINK`, or `INVAL` (matching Bank-0 Stage-4 `0x052658..0x052680`).
- **Stock CMS 4.3.0#7 evidence:** Stock CMS also relaxes short epilogues through shared IRAM `%link` delay slides (`IRAM+0x3e0..0x400` and `IRAM+0x410..0x430`, where `local_dist + iram_nops == 4` in `224/226` sites).

### 1.5 Native `#p95` CMS-RAM Store → Load Turnaround (`dist >= 3`)
- **Rule:** After a `#p95` CMS-RAM store (`st32_cms`, `FST`/`FIST`/`FSTSR` to CMS RAM), at least **2 intervening molecules** (`dist >= 3`, or a `FENCE`) must execute before any `#p95` CMS-RAM load (`ld32_cms`, `FLD`/`FILD`/`FLDSR`/`FLDCR`).
- **Real-silicon failure:** A load at distance 1 or 2 returns `0x00000000` or stale data (observed directly on VAIO silicon: TB registration `st32_cms` at N -> `mov` at N+1 -> stack `ld32_cms` at N+2 popped `0x00000000` even though `[0x0043ffec]` still held `0x00408368`).
- **Stock CMS 4.3.0#7 evidence:** Across **2,068** native `#p95` stores and **7,267** loads, **0** occur at distance 1 or 2; minimum observed distance is 3 molecules (17 examples, several without `FENCE`).

### 1.6 `IMULS` / `IMULUS` → `FIST.local.64` Latency (`dist >= 5`)
- **Rule:** At least **5 molecules** must separate an MMX `IMULS`/`IMULUS` write to `wD` (and FPU ALU1 / `FLD` writes) from `FIST.local.64` / `FST` / `FSTSR`.
- **Stock CMS 4.3.0#7 evidence:** `77/77` `IMULS -> FIST` pairs have distance `>= 5`.

### 1.7 `WRCSR 4e0:56` (EPC) → `RFE` & `WRCSR 460:1` (Flags) → `RFE`
- **Rule:** After writing `CSR 4e0:56` (`WRCSR1 4e0:56, y`), insert **3 intervening molecules** before `WRCSR 460:1` + `RFE` (5 cycles total, matching stock `0x11a858..0x11a880`). Stock `0x11aec0..0x11aed0` also places **1 NOP** between `WRCSR 460:1` and `RFE`.

---

## 2. Instruction Encoding, Partial Widths & Bundle Alignment

### 2.1 Sub-Word Loads (`ld8_phys`, `ld16_phys`) Do NOT Zero-Extend Upper Bits
- **Rule:** Real TM5800 `ld8` (`op=0x40, k=1`) and `ld16` (`op=0x40, k=2`) write only bits `[7:0]` or `[15:0]` of the destination register, leaving upper bits `[31:8]` / `[31:16]` **unchanged (dirty)**!
- **Real-silicon failure:** Discovered in both RV32 Stage-2 and `#2748`'s m68k Stage-2 (Mac Plus reset vector fetched `0x5F5F5D2A` instead of `0x0040002A` when upper bits were not masked). QEMU's `tm5` target zero-extends and hides this bug.
- **Fix:** Always emit explicit `andl dst, dst, 0xFF` / `0xFFFF` (or sign-extend via `shli 24; sari 24` / `shli 16; sari 16`) after every 8-bit or 16-bit load.

### 2.2 128-Bit `form=0` Bundles MUST Be 16-Byte Aligned
- **Rule:** Every 128-bit (`form=0`, bits `[30:29] == 00` in word 1) molecule must start at a **16-byte aligned** address (`addr & 15 == 0`).
- **Stock CMS 4.3.0#7 evidence:** `22,162 / 22,162` (`100.0%`) 128-bit `form=0` bundles are 16-byte aligned (padded with 64-bit NOP `14b00000 20000000` or zero-cycle expansions).

### 2.3 Speculative vs Non-Speculative LSU Selectors (`bit 4 = +16`) & `CMIT=1`
- **Rule:** Bit 4 (`+16`) of the LSU space selector selects **non-speculative / committed** vs **speculative** accesses across ALL three TM5800 address spaces:

| Address Space | Speculative (`CMIT=0` only!) | Non-Speculative (`CMIT=1` safe) |
|---|---|---|
| Guest Physical (`#x86` phys) | `x=0` / `d=8` | **`x=16` / `d=24`** |
| CMS RAM (`#p95`) | `x=4` / `d=12` | **`x=20` / `d=28`** (`op=0x50, x=20` for load) |
| Guest Virtual (HW-TLB VA) | `x=32` / `d=40` (**0/110** with `CMIT=1`!) | **`x=48` / `d=56`** (**134** with `CMIT=1`!) |

- **Real-silicon failure:**
  - `d=8` alias fails on real silicon.
  - Emitting `ld*_guest_va (x=32)` or `st*_guest_va (d=40)` inside `CMIT=1` bundles hung silently on the very first Sv32 memory access after Linux `relocate_enable_mmu`!
- **Stock CMS 4.3.0#7 evidence:** Across the entire 1.1 MiB CMS payload:
  - `LD_VA(x=32)`: `36` with `CMIT=0`, **`0` with `CMIT=1`**.
  - `LD_VA(x=48)`: `284` with `CMIT=0`, **`24` with `CMIT=1`**.
  - `ST_VA(d=40)`: `73` with `CMIT=0`, **`0` with `CMIT=1`**.
  - `ST_VA(d=56)`: `161` with `CMIT=0`, **`110` with `CMIT=1`**.

### 2.4 Instruction Cache Visibility (Self-Modifying / JIT Code Publication)
- **Rule:** Real TM5800 requires **both** 32-byte halves of every 64-byte line flushed via `FLUSHC` (`op=0x024, d=12, x=0, k=3`), followed by `MTLR` + `3 NOPs` + `FENCE` + `INVAL`, wrapped in outer `FENCE`s.
- **Real-silicon failure:** Flushing only offset `+0` of a 64-byte line leaves the second 32-byte half (`+32`) invisible to instruction fetch (the "P3 32-byte boundary paradox").

### 2.5 Uncached PCI / VGA / Legacy I/O Port Serialization
- **Rule:**
  - Uncached PCI/VGA MMIO loads use `#86a`: `FENCE; NOP; op=0x40 x=17 k={1,2,3}` (stock `0x000AAAB8`, `0x000AB478`).
  - Uncached PCI/VGA MMIO stores use `d=25` (`#86a`), gated by polling `sr8` (`RDCSR 460:8` bit 3) + `FLUSHB` (`0x72800003`) + `FENCE`.
  - 16-bit and 32-bit legacy I/O ports use paired `op=0x50/0x58` (`IN`, `x=18, d=r0`, `port` & `port+4`) and `op=0x54/0x5C` (`OUT`, `d=10, x=r0`, `port` & `port+4`) with `k=2` (16-bit) or `k=3` (32-bit), matching stock `0x097960/0x097ef0` and `0x0990c0/0x099540`.

---

## 3. Hardware TLB, Micro-TLB & IRAM Exception Handling

### 3.1 Four Separate IRAM MMU/TLB Vectors (`+0x080`, `+0x090`, `+0x0A0`, `+0x0B0`)
- **Rule:** TM5800 dispatches MMU/TLB traps to **four** IRAM vectors, not two (verified in stock CMS `0x175860..0x175898`, `0x11b010`, `0x11ae70`, `0x11c860`):
  - **`IRAM+0x080` (`0x11010..0x11011`)**: General/non-refill MMU/alignment/protection fault (`local6[0x22]`).
  - **`IRAM+0x090` (`0x11012..0x11013`)**: **Read** main-TLB miss (`local6[0x08]` = faulting VA; hardware latches VA + victim way).
  - **`IRAM+0x0A0` (`0x11014..0x11015`)**: **Write** main-TLB miss (`local6[0x22] != 4`) **AND** `W=0` / write-protection fault (`local6[0x22] == 4`, where hardware does NOT necessarily latch a victim way!).
  - **`IRAM+0x0B0` (`0x11016..0x11017`)**: **32-entry micro-TLB (SMC translation-protection cache) miss on guest stores**! After flushing the uTLB, the very first store hitting the main TLB traps here. Stock `0x11ae70..0x11aed0` translates VA→PA via `PROBE.guest.8` (`op=0x008, x=48, k=1`), writes `local6[0x48] = PA`, `local6[0x50] = watch_mask` (`0`), `local6[0x40] = 0`, restores `460:1`, `NOP`, `RFE`.
- **Real-silicon failure:** Leaving `+0x0A0` or `+0x0B0` unpatched jumps into stock CMS `0x11b010`/`0x11ae70`, clobbering `r48..r57` and hanging silently on the first guest store.

### 3.2 `CMIT=0` Mandatory Inside ALL IRAM Exception Handlers & TLB/IRAM Routines
- **Rule:** **100%** of bundles inside IRAM vectors (`+0x080..+0x0B8`), TLB/uTLB miss & divert handlers, IRAM patching, and TLB flush loops must have **`CMIT=0`**.
- **Real-silicon failure:** `CMIT=1` inside an active hardware exception handler commits the hardware shadow register file and drains gated stores, corrupting the trapped molecule's retry/rollback state before `RFE`.

### 3.3 `local6[0x02]` Controls Hardware `CPL` & `CR0.WP` (`W=0` Enforcement)
- **Rule:** Stock CMS `0x093b10` & `0x175960` show `local6[0x02]` bit layout:
  - Bit 3 (`0x08`): `CPL == 3` (User mode)
  - Bit 2 (`0x04`): `AC` (Alignment Check)
  - Bit 0 (`0x01`): `CR0.WP` (Supervisor Write-Protect)
- **Real-silicon failure:** Stage-1 takeover enters from 32-bit protected mode with `CPL=0, CR0.WP=0` (`local6[0x02] == 0x00`), causing TM5800 hardware to **silently ignore `W=0`** on read-only / CoW PTEs (`HW_TLB_PTE_RO = 0x1D`)!
- **Fix:** RMW `local6[0x02]` via `ori 0x09; andl 0xFFFFFFFB` (`CPL=3, WP=1, AC=0`, preserving upper bits).

### 3.4 Diverted Exception PC (`CSR 4e0:56`) Top Byte Must Be `0xFF`, Not Raw Trap Bits
- **Rule:** When diverting `CSR 4e0:56` to a new PC before `RFE`, always construct **`0xFF000000 | ((target_pc >> 3) & 0x7FFFFF)`** (stock `0x11a828`). Never preserve raw hardware trap-cause bits `[31:24]`.

### 3.5 Full Main TLB Flush Uses `local6[0x10]` Bit 0 = 1 & Stride `0x4000`
- **Rule:** Stock CMS full TLB flush (`0x127d00..0x127d50`) sets `local6[0x10]` starting at **`0x00000001` (bit 0 = 1)** and steps by **`0x4000`** for 32 writes (`0x00001..0x7C001`) across ways `3..0`, and writes `local6[0x50] = 0` before flushing the 32 micro-TLB entries (`local6[0x48/0x40]`).
- **IRAM write unlock (`local6[0x59]`):** Use 32-bit RMW (`andl 0xFFFFFFBF`, stock `0x11b788`) and keep the unlock → `WRCSR1 4e0:51` → relock sequence to 3 tight `CMIT=0` bundles. **Never** write `4e0:49` (`s49`) to `3` during Stage-2 takeover — keep `s49 = 0` so async x86 INTR/SMI traps stay masked.

### 3.6 `local6[0x18]` Hardware TLB PTE Attributes
- **Rule:** Verified against stock CMS `0x116e50..0x116eb0` & `0x177668`: x86 PTE bits are XORed with `0x38` (MTRR WB cacheability):
  - `HW_TLB_PTE_RW = 0x5F` (`0x67 ^ 0x38`: `P|W|U|A|D`, WB)
  - `HW_TLB_PTE_RO = 0x1D` (`0x25 ^ 0x38`: `P|U|A`, `W=0`, WB)

---

## 4. Platform / Northbridge / Chipset Quirks (Sony VAIO PCG-C1MSX)

### 4.1 Hardware PCI Config Space Uses `local6[0x0B/0x13/0x1B]`, NOT Raw `#io` `0xCF8`/`0xCFC`
- **Rule:** On TM5800 (integrated northbridge), raw `#io` `out32`/`in32` to ports `0xCF8`/`0xCFC` return `0xFFFFFFFF`! Stock CMS intercepts x86 `0xCF8`/`0xCFC` and drives the northbridge's `local6` PCI Type-0 config engine (verified at stock `0x0a48d0..0x0a48e8` and `0x0a4ac0..0x0a4ad0`):
  - `selector = (1 << idsel) | (cf8_addr & 0x7FC)` where `slot = (cf8_addr >> 11) & 31` and `idsel = 11 if slot == 21 else 11 + slot` (e.g. ALi M7101 `00:11.0` → `slot=17` → `idsel=28` → `0x10000000 | reg`).
  - **Read:** `local6[0x13] = 0xAF` (`0xA0 | byte_enables`), `local6[0x0B] = selector`, `val = local6[0x1B]`.
  - **Write:** `local6[0x13] = 0xBF` (`0xB0 | byte_enables`), `local6[0x0B] = selector`, `local6[0x1B] = val` (`CMIT=1`) + `FENCE`.

### 4.2 Sony VAIO FADT `PM1a_CNT` (`0x8086`) Is an SMM Trap; Real ALi M7101 `PM1_CNT` Is `0x8004`
- **Rule:** When running under Stage-2 takeover (`s49 = 0`, SMM disabled), Sony's FADT `PM1a_CNT` port `0x8086` (trapped via `00:11.0:0xA8=0x8085`) floats `0xFFFF`. The real hardware ALi M7101 `PM1_CNT` register is port **`0x8004`** (paired with `PM1_STS = 0x8000`, `PM1_EN = 0x8002`).

### 4.3 Sony VAIO S4 Wake `0211: Keyboard error` Requires Exact SMM `M0+0x20a6` Sequence
- **Rule:** Writing raw `0x8004` without Sony's PhoenixBIOS SMM `M0+0x20a6` prep leaves external USB1 (`00:14.0`) VBUS powered on through S4 (OHCI software `ClearPortPower` does NOT cut the MOSFET!) and leaves the Hitachi H8S/2149 EC unaware of S4, triggering BIOS POST `0211: Keyboard error` on wake.
- **Required sequence before writing `PM1_CNT (0x8004)`:**
  1. Via real hardware PCI config (`local6[0x0B/0x13/0x1B]` to `00:11.0` ALi M7101): `reg 0x8A (GP14) &= 0xFC` (physically cuts USB1 VBUS), `reg 0xBF |= 0x80`, `reg 0x83 |= 0x0B`.
  2. Via i8042 ports `0x64`/`0x60`: `0x64 <- 0xB1` (pause KBC), `0x64 <- 0xBE`, `0x60 <- 0x90`, `0x60 <- 0x04` (H8S EC S4 notify) + read ACK.

### 4.4 Hardware TSC (`CSR 4e0:62/63`) Runs at 860.05 MHz
- **Rule:** Stock CMS `0x0a5d08..0x0a5d20` reads `RDCSR1 4e0:63` (`hi_before`), `RDCSR1 4e0:62` (`lo`), `RDCSR1 4e0:63` (`hi_after`), selecting `hi_before` if `(int32_t)lo < 0` else `hi_after` for tear-free 64-bit wall-clock time.

### 4.5 Stage-1 / CMS Stack & Register Preservation
- **Rule:** Returning into stock CMS (e.g., Stage-1 install / `WRMSR` probes) requires preserving `r1..r15`. Under full Stage-2 `TAKEOVER` (`s49 = 0`, non-returning), all GPRs are available (RV32 pins `x1..x31` directly to TM5800 `r1..r31` / `r48..r51`).
- **Framebuffer shadow:** `vaio_warm_loader.c`'s `radeon_m6_set_1280x600_xrgb8888()` zeroes 3 MiB at `RV32_FB_SHADOW_BASE` when non-zero; pass `--no-fb-shadow` (`RV32_FB_SHADOW_BASE = 0`) for high-linked ELFs or `>106 MiB` guest RAM.
