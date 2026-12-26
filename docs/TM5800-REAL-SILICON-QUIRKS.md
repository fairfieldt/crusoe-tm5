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

### 1.4 `MTLR` → `RET` / `CALL_LINK` Delay (5 molecules), `MTLR` → `INVAL` (`3 NOPs + FENCE`)
- **Rule:** after `MTLR` (`WRCSR 460:58, y`), keep **5 molecules** before `RET` (`0x00000000`) or `CALL_LINK`. They may do other work.
- **VAIO probe (2026-12-23):** 8 jumps at all 8 positions in a 64-byte line, targets alternating every pass, 4,096 passes. With 5, 6, 7, 8, 9, 10 or 12 molecules in between every jump landed right, also with loads, stores or a DRAM miss right before or anywhere inside the gap. With 3 or 4, thousands went to an old target: `RET` reads `%link` early, and how early depends on its position in the line. A test with one alignment does not show it.
- **`FENCE` instead of the gap** (`3 NOPs + FENCE`, Bank-0 Stage-4 `0x052658..0x052680`, or `FENCE` alone) is also right, but costs 9 cycles more. Without it, `MTLR` + gap + `RET` costs exactly its molecules.
- **Stock CMS 4.3.0#7 evidence:** stock keeps a distance too instead of a `FENCE`: short epilogues go through shared IRAM `%link` delay slides (`IRAM+0x3e0..0x400` and `IRAM+0x410..0x430`), where `local_dist + iram_nops == 4` in `224/226` sites (plus the branch into the slide).
- **`INVAL`** keeps `3 NOPs + FENCE`; a shorter form was not tested.
- **Not tested:** a `CALL` within 5 molecules after `MTLR` (whose link write wins?). `mtlr_settle()` keeps them apart.

### 1.5 Store → Load Turnaround (`dist >= 3` after a `d=12` CMS-RAM store)
- **Rule:** after a `d=12` CMS-RAM store (`st32_cms`, and `FST`/`FIST`/`FSTSR` to CMS RAM), at least **2 intervening molecules** (`dist >= 3`) or a `FENCE` before any CMS-RAM load (`ld32_cms`, `FLD`/`FILD`/`FLDSR`/`FLDCR`).
- **Real-silicon failure (one, `d=12` store, `op=0x050` `x=20` load of a *different* address, distance 2):** TB registration `st32_cms` at N -> `mov` at N+1 -> stack `ld32_cms` at N+2 popped `0x00000000` even though `[0x0043ffec]` still held `0x00408368`.
- **Stock CMS 4.3.0#7 evidence (straight-line scan, next load after an `op=0x044` store, no `FENCE` between): the limit belongs to selector 12, not to stores in general.**

  | Store | Load | Distance 1 | 2 | 3 |
  |---|---|---|---|---|
  | `d=12` | `0x050` `x=4` / `x=20` | 0 | 0 | 357 |
  | `d=28` (12 with bit 4 set, 2.3) | `0x050` `x=20` | 1231 | 489 | 259 |
  | `d=56` | `0x040` `x=48` | 1 | 0 | 0 |

- **VAIO probe 4 (2026-12-20):** a `d=56` store followed by an `x=48` load of the same bytes at distance 1, 2 and 3 (both `CMIT=1`, both TLB hits; sizes 4-4, 1-4, 4-1 and 4-4 unaligned; 500 times each) never gave a wrong value.
- **Not covered by the probe:** a load of another address, 2-byte accesses, a load that misses the TLB just behind the store, `d=24` / `d=28` stores.
- **What the code does:** `TM5Asm` and the RV32 JIT keep `dist >= 3` after `d=12`, `16`, `24` and `28` stores. For the last two that is caution, not a known need. Neither the RV32 nor (since 2026-12-26) the 68040 JIT keeps a gap between `d=56` and `x=48`.

### 1.6 `IMULS` / `IMULUS` → `FIST.local.64` Latency (`dist >= 5`)
- **Rule:** At least **5 molecules** must separate an MMX `IMULS`/`IMULUS` write to `wD` (and FPU ALU1 / `FLD` writes) from `FIST.local.64` / `FST` / `FSTSR`.
- **Stock CMS 4.3.0#7 evidence:** `77/77` `IMULS -> FIST` pairs have distance `>= 5`.
- **VAIO, 2026-12-23:** distance 5 gave 4096/4096 right products, distance 4 gave 1/4096 and distance 3 gave 0/4096.
- **`IMULS` works in every molecule form.** Stock CMS only uses it in 64-bit form=2, but 4096/4096 products were right with it in form=1 next to an LSU atom, and in form=0 with ALU0 and LSU busy plus a literal, an untaken branch, a taken branch or a mispredicted branch. The RV32 JIT still keeps it in form=2: letting loads and stores join it saved 0.6 % of CoreMark's molecules, which is below the run-to-run noise, and letting the next multiply's own atoms join it made a MUL-only loop 4 % longer.
- **`FILD.local` `0x08A` loads 32 bits, into the upper half of `wD`; the lower half reads as 0.** `IMULS` with `k=3` multiplies the upper halves. It is not a 64-bit load of two neighbouring slots.
- **MMX `PUNPCKL`/`PUNPCKH` (`0x900`/`0x908`) take 4 molecules and have no interlock.** At distance 1 to 3 the consumer silently gets the **old** value of the register. A stall or a mispredicted branch adds cycles, so the same code then gets the new value. When testing a sequence, put a wrong value in the target register first: a leftover right value hid this in the first probe.
- **`FMOVF` (`0x350`) and `FCHS` (`0x360`) are copysign operations:** the magnitude comes from `x`, the sign (inverted for `FCHS`) from `y`. Always encode the source in both fields, as all 16 `FCHS` sites in stock CMS do. `x=0` gave a result with the magnitude of `w0`, so `FNMSUB.D`/`FNMADD.D` returned wrong values (mostly 0). libgcc converts doubles to 64-bit integers with `FNMSUB.D`; under Linux `sleep` returned at once. The Python simulator took the whole value from `y` and hid this until 2026-12-23.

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

### 2.5 Uncached PCI / VGA / Legacy I/O Port Serialization & MMIO FIFO Store-Buffer Coalescing
- **Rule:**
  - Uncached PCI/VGA MMIO loads use `#86a`: `FENCE; NOP; op=0x40 x=17 k={1,2,3}` (stock `0x000AAAB8`, `0x000AB478`).
  - Uncached PCI/VGA MMIO stores use `d=25` (`#86a`), gated by polling `sr8` (`RDCSR 460:8` bit 3) + `FLUSHB` (`0x72800003`) + `FENCE`.
  - **VGA text PCI posted-write FIFO (~11-write drop without `sr8`):** Blasting >11 unpaced `st16_vga` writes to `0x000B8000` (e.g. inside `CMIT=0` exception handlers where `sr8` cannot be polled) overflows the ATI Radeon M6 / PCI posted-write FIFO and silently drops subsequent characters. Keep `CMIT=0` diagnostic VGA writes to 1–2 chars, and do multi-character hex dumps only in `CMIT=1` code with `sr8` pacing.
  - **Same-address MMIO FIFO coalescing (discovered by `#2748` on ATI Mobility Radeon M6):** Streaming back-to-back uncached `st32_vga` (`vga_sel=25`) writes to the **exact same MMIO FIFO address** (e.g. Radeon M6 `HOST_DATA0 = 0x17C0`) without `FENCE` or address cycling can coalesce in TM5800's store buffer, dropping occasional dwords and causing 1-scanline phase-shift streaks in 1-bit monochrome `HOST_DATA` expansion. **Fix:** cycle across ATI R100's 8 alias registers `HOST_DATA0..HOST_DATA7` (`0x17C0..0x17DC`, final word → `HOST_DATA_LAST = 0x17E0`) with `FENCE` per 8-dword burst (and `FENCE` on 2D setup registers).
  - 16-bit and 32-bit legacy I/O ports use paired `op=0x50/0x58` (`IN`, `x=18, d=r0`, `port` & `port+4`) and `op=0x54/0x5C` (`OUT`, `d=10, x=r0`, `port` & `port+4`) with `k=2` (16-bit) or `k=3` (32-bit), matching stock `0x097960/0x097ef0` and `0x0990c0/0x099540`.
  - **IDE / ATA PIO serialization (discovered by `#2748` on Toshiba MK8026GAX):** `in8` (`op=0x40, x=18, k=1`) requires 2 committed NOPs (`load_delay=2`) before consuming the result register; ATA-6 requires a 400 ns settle (e.g. 4× alternate-status reads) before polling `BSY`/`DRQ`; and `out16` requires `sr8` pacing + 2 NOPs + `FLUSHB` + `FENCE`.

### 2.6 `FE2S` / `FE2D` Results Stay in Extended Form; Only `FST` (`0x084`) Packs Them
- **Rule:** Store an `FE2S` (`0x398`) / `FE2D` (`0x3B8`) result with `FST` (`op=0x084`, `d=12`/`28`, `k=2` single / `k=3` double). `FIST` (`0x08C`) and `FIST.local` (`0x08F`) store the raw 64-bit mantissa; they are for `FE2I/L/X`, `FTNC*`, `FILD` and MMX results. `FE2S`/`FE2D` only round: the register still holds an 80-bit extended value.
- **Real-silicon failure:** The 68040 core stored `FMOVE.S`/`FMOVE.D` results with `FIST`: 1.0 became `8000000000000000` (-0.0). Every benchmark rate read 0.00 and the Mandelbrot checksum was `D8E1E7C0` instead of `D6084E76`. With `FST`, all seven checksums are right on the VAIO (2026-12-20).
- **Emulators hid it:** `qemu-system-tm5` packed in `FE2S`/`FE2D` and stopped with `unknown-lsu` on `0x084 d=12`; `tm5.py` packed there too. `tm5.py` now keeps the extended value and packs in `FST`. A `qemu-system-tm5` without the same change stops on the first 68040 `FMOVE.S`/`.D` to memory.
- **Stock CMS 4.3.0#7 evidence:** `FE2S|4` at `0x110708` -> `0x084 k=2`; `FE2X` at `0x11ba70` and `FE2X|4` at `0x9a0b0` -> `0x08C k=3`. The RV32 runtime uses the same pairs.
- **Check:** `test_vaio_real_silicon_audit.FpFormatAudit` (part of `audit_tm5_blob`, so of every image build) follows the register formats along fall-through code.

### 2.7 FPU Behaviour Confirmed on the VAIO (317 of 317 Cases)
The FPU page of the 68040 benchmark (`tm5/vaio_fpu_cases.py`, commit `39f90f2`) ran on the VAIO on 2026-12-20. All 317 results equal expected values computed with exact rational arithmetic. Until then these points had emulator evidence only:
- **Denormal operands** in extended format go through the hardware operations correctly (from the vector-55 path of the 68040 core).
- **Infinities** as operands of hardware operations give the IEEE results.
- **`FSQRT` at distance 5** to its consumer is far enough.
- **24-bit precision** (`FSxxx`, `FSGLMUL`, `FSGLDIV`) rounds correctly.
- **`FMOVE.S` / `FMOVE.D` to memory** pack correctly with `FST` (see 2.6).
- **`FLD80`** (`x=4`) works with `CMIT=1`.

The page checks results, not exception flags of the host FPU or timing below the distances the core uses.

---

## 3. Hardware TLB, Micro-TLB & IRAM Exception Handling

### 3.1 Five IRAM MMU/TLB Vectors (`+0x010`, `+0x080`, `+0x090`, `+0x0A0`, `+0x0B0`) & `BRU_IND_00` vs `BRU_IND_04`
- **Rule:** TM5800 dispatches MMU/TLB traps to **five** IRAM vectors (verified in stock CMS `0x1757f0..0x175898`, `0x11b0a0..0x11b230`, `0x11b010`, `0x11ae70`, `0x11c860`, and proven live on VAIO silicon Probes #10–#11):
  - **`IRAM+0x010` (`0x11002..0x11003`, `vec1` — unified exception dispatcher):** Fires for non-speculative `CMIT=1` guest-VA accesses (`x=48`/`d=56`) and/or when `s49` (`CSR 4e0:49`) is `2` (`0x00280402`), setting `CSR 4e0:56 = 0x7Fxxxxxx` and `local6[0x22]` = cause (`3` = main-TLB miss, loads and stores alike on the VAIO; `5` = write main-TLB miss per stock; `6` = micro-TLB/SMC miss on store, never seen on the VAIO; `4` = `W=0` write-protection fault; `2` = page-crossing access, before translation — see 3.5). Stock CMS `0x11b0a0..0x11b230` sets `WRCSRI_1 4e0:49, 2` on entry, restores `WRCSRI_1 4e0:49, 0` on exit, and **returns via `BRU_IND_00` (`0x00800000`, 16B `form=0` bundle `00800000 94800003 14800003 03b00600` preceded by `BR -> next`)** — NOT `BRU_IND_04`!
  - **`IRAM+0x080` (`0x11010..0x11011`)**: General/non-refill MMU/alignment/protection fault (`local6[0x22]`). Returns via `BRU_IND_04` (`0x04800000`).
  - **`IRAM+0x090` (`0x11012..0x11013`)**: **Read** main-TLB miss (`local6[0x08]` = faulting VA; hardware latches VA + victim way). Returns via `BRU_IND_04`.
  - **`IRAM+0x0A0` (`0x11014..0x11015`)**: **Write** main-TLB miss (`local6[0x22] != 4`) **AND** `W=0` / write-protection fault (`local6[0x22] == 4`, where hardware does NOT necessarily latch a victim way!). Returns via `BRU_IND_04`.
  - **`IRAM+0x0B0` (`0x11016..0x11017`)**: **32-entry micro-TLB (SMC translation-protection cache) miss on guest stores**! After flushing the uTLB, the very first store hitting the main TLB traps here. Stock `0x11ae70..0x11aed0` translates VA→PA via `PROBE.guest.8` (`op=0x008, x=48, k=1`), writes `local6[0x48] = PA`, `local6[0x50] = watch_mask` (`0`), `local6[0x40] = 0`, restores `460:1`, `NOP`, `BRU_IND_04`.
- **Real-silicon failure:** Leaving `+0x010`, `+0x0A0`, or `+0x0B0` unpatched jumps into stock CMS `0x11b0a0`/`0x11b010`/`0x11ae70`, clobbering `r48..r57` and hanging silently. Leaving `s49 = 2` permanently or returning from `IRAM+0x010` via `BRU_IND_04` instead of `WRCSRI_1 4e0:49, 0` + `BRU_IND_00` breaks normal retry.

### 3.2 `CMIT=0` Inside Exception Handlers: Gated Store Buffer, `sr8` Hang & Physical `LDR`
- **Rule:** **100%** of bundles inside IRAM exception handlers (`+0x010`, `+0x080..+0x0B8`) and TLB flush loops must have **`CMIT=0`**.
- **Gated store buffer visibility & rollback (proven Probes #6–#11):** Any `CMIT=0` store (`st16_vga`, `st32_cms`, etc.) remains buffered in TM5800's gated store buffer until a **`CMIT=1` molecule completes without trapping**. A terminal spin loop inside a `CMIT=0` handler will NEVER drain diagnostic VGA stores unless preceded by `nop(commit=True); fence(commit=True)`; similarly, if `RFE` retries a `CMIT=1` load/store that immediately re-traps, TM5800 rolls back and discards all `CMIT=0` gated stores.
- **Polling `sr8` (`CSR 460:8` bit 3) inside `CMIT=0` hangs forever (proven Probe #1):** `sr8` bit 3 never asserts without `CMIT=1`. Never poll `sr8` in `CMIT=0` code.
- **Physical DRAM reads in `CMIT=0` page-table walks:** Stock CMS `0x117218` and `0x117598` use **`LDR` (`op=0x50, x=16, k=3`)** rather than `LD` (`op=0x40, x=16, k=3`).

### 3.3 IRAM Patching (`local6[0x59]`): one 64-byte `CMIT=1` line, already written back to DRAM
- **Rule:**
  - `local6[0x59]` enters Stage-2 as **`0x000000FC`**. **While bit 6 is clear (`0xBC`), instructions are fetched from DRAM, past the L2** (proven, VAIO probe 3, table below). Code that was only just copied can be new in the L2 and old in DRAM, and then the old bytes run.
  - **Before the first unlock of a boot, the patch line must have been written back from the L2 to DRAM**, after the last write to it. The write-back known to work on the hardware is to read 8 MiB of other RAM once (64-byte steps).
  - Everything executed with bit 6 clear must be in that written-back code. Keep it to one 64-byte line, with `CMIT=1`, in stock's order (`0x11b720..0x11b758`): `ST local6[0x59], 0xBC` → `WRCSR1 4e0:60` (`w0`) → `WRCSR1 4e0:61` (`w1`) → `NOP` → `WRCSR1 4e0:51` (`slot`) → `ST local6[0x59], 0xFC`. The line stays at an address mod 4 KiB away from the target slots (`0x000..0x0FF`). This form works (probe #5; probe 3 step 8: 0x1000 passes over all 14 slots); that each part of it is needed is not proven.
  - Targets: `0x11000..0x111FF` = bank 0, `0x19000..0x191FF` = bank 1.
- **Probe 3 (VAIO 2026-12-20, four boots, the same values each time: with the bit clear and the new copy only in the L2, 196 of 196 calls ran the stale copy; 4 of 4 first slot writes after the 8 MiB read completed).** Two versions of one line at one address: the old one (returns `70`) written back to DRAM, the new one (returns `07`) then stored over it.

  | Step | State of the new copy | Bit 6 | Result |
  |---|---|---|---|
  | 1 | none, old copy in DRAM | set | `70` |
  | 2 | none, old copy in DRAM; first clear of the boot | clear | `70` |
  | 3 | in the L2 only | set | `07`, right copy |
  | 4 | in the L2 only | clear | **`70`, the stale copy ran** |
  | 5 | after the 8 MiB read | clear | `07`, right copy |
  | 6 | step 4, 48 times | clear | `07`: 0, `70`: 48, mixed: 0 (each boot) |
  | 7 | first real slot write, after the 8 MiB read | clear | completed |
  | 8 | all 14 slot writes, 0x1000 passes | clear | completed |

- **What it explains (the mechanism is proven; that it caused these hangs is supported by the boot counts: 3 of 10 boots hung before the write-back was added, 0 of 16 with it, commit 9ff5b8a, 2026-12-20):** 68040 JIT boots hung at the first slot write in 3 of 10 boots (runs 49, 56, 59; the panel kept the loader's `0x0D1117` fill), and a probe repeating the 14 writes in 3 of 4; the fourth did about a million writes without a fault. Whether the line had left the L2 by then depended on the cache traffic after the copy; once it had, the boot was safe. The line being warm or cold in the I-cache, a `FENCE` before the unlock, and the position of the unlock in the line made no difference.
- **Fix in the 68040 JIT:** `hwt_init` (`tm5/m68k040_hwtlb.py`) reads 8 MiB of CMS RAM before the first patch. That is 64 new lines for every set of a 512 KiB 4-way L2: a line survives a random victim choice with probability (3/4)^64 = 1e-8, LRU or round robin not at all. `check_icache_off` rejects a build that clears bit 6 anywhere else or patches before the read.
- **Not proven:**
  - Bit 6 is an I-cache enable, and `CSR 4e0:51` a raw I-cache array port. Stock's delay loops (`0x0a1d88`, `0x0b3910`, `0x0b9170`) take 200 iterations with the bit set and 3 with it clear, which fits.
  - Stock's own L2 write-back is `0x128050` (twin `0x11b8c0`), called right after the L1 D flush `0x127f80` (twin `0x11b7f0`) on the `WBINVD` paths `0x08e838`, `0x0a3d00`, `0x115fb0`. It goes over 4 ways × 2048 lines × 64 bytes = 512 KiB with config registers `0x834` (index) and `0x894` (commands 33, 37, 32) if `0x814` bit 0 is set. Read from the code only; never run by us on the hardware.
- **Older failures:**
  - `ST local6[0x59], 0xBC` with `CMIT=0` does not commit the IRAM writes (probes #2–#3).
  - An unrolled patch loop that stayed at `0xBC` while crossing a 4 KiB boundary (`0x0041C000`) hung mid-patch (probe #4). This was put down to the slot write hitting the running I-cache line. Stale code from DRAM explains it as well and needs no such effect: the loop was many lines of freshly copied code, any of which could still be old in DRAM. Not tested separately, so the distance to the slots stays in the rule.
- **Normal `s49` (`CSR 4e0:49`) state:** Stage-2 takeover enters with `s49 = 0x00280400` (`s49 & 3 == 0`), matching stock boot `0x11ad50` (`WRCSRI_1 4e0:49, 0`). Keep `s49 = 0` during normal execution (async x86 INTR/SMI masked; `s49 = 2` is only used inside `vec1`, and `s49 = 3` is never used in Stage-2).

### 3.4 `local6[0x02]` Controls Hardware `CPL` & `CR0.WP` (`W=0` Enforcement)
- **Rule:** Stock CMS `0x093b10` & `0x175960` show `local6[0x02]` bit layout (and Stage-2 takeover enters with `local6[0x02] == 0x00000070`, bits 4–6 set — proven Probe #11!):
  - Bit 3 (`0x08`): `CPL == 3` (User mode)
  - Bit 2 (`0x04`): `AC` (Alignment Check)
  - Bit 0 (`0x01`): `CR0.WP` (Supervisor Write-Protect)
- **Real-silicon failure:** Stage-1 takeover enters with `CPL=0, CR0.WP=0` (`0x70`), causing TM5800 hardware to **silently ignore `W=0`** on read-only / CoW PTEs (`HW_TLB_PTE_RO = 0x1D`)!
- **Fix:** RMW `local6[0x02]` via `ori 0x09; andl 0xFFFFFFFB` (`0x79`: `CPL=3, WP=1, AC=0`, preserving bits 4–6) followed by **3 NOPs** (matching stock `0x093b40..0x093b58`).

### 3.5 Exception PC (`CSR 4e0:56`) Top Byte, Trap Causes, Crossing Accesses and TLB Replacement (VAIO 2026-12-20)
- **Earlier rule (wrong as stated):** "always divert with `0xFF000000 | ((target_pc >> 3) & 0x7FFFFF)` (stock `0x11a828`)". Stock `0x11a800..0x11a880` builds that value to return **into CMS IRAM code** (`IRAM+0x7C0`) with `BRU_IND_04`; it is not a rule for translated code. Stock's `vec1` exit (`0x11b1b0..0x11b1e8`) returns with the top byte `orig & current` and never sets bit 31; stock `0x11c2a0` tests bit 31 of the trapping PC.
- **Rule:** a divert keeps the top byte of the exception PC it was entered with (`0x7F` from `vec1`) and only replaces bits `[22:0]`. Never return with bit 31 set.
- **68040 JIT self-test, 3a-G (two runs of all 15 tests, x=48 loads / d=56 stores with `CMIT=1`, `vec1` + `wrs49(2)` / `wrs49(0)` + `BRU_IND_00`):**
  - every trap came through `vec1`, exception PC `0x7Fxxxxxx`;
  - a load miss **and a store miss** report `local6[0x22] = 3`; a store to a `W=0` page reports `4`; no micro-TLB trap (`6`) was ever seen, also not for the first store after a flush;
  - an access that crosses a 4 KiB page (load or store, both pages mapped or not) traps with `local6[0x22] = 2` **before any translation** (no miss), `local6[0x08]` = the access address; a divert handles it;
  - unaligned accesses inside a page work, also over 8-, 16-, 32-, 64-, 128- and 2048-byte boundaries;
  - TLB: 5 pages 4 KiB to 64 KiB apart never conflict; 5 pages 256 KiB apart (one set) miss 4 times on the second sweep; 128 KiB: 4 / 1; 512 KiB: 2 / 3 (two runs). The victim way is **not** the first free one: after a flush, a second sweep over 80 consecutive pages missed 12, 16 and 4 times (three runs); 16 flushed same-set pairs lost 3 and 6 of 32 entries. Consistent with 4 ways x 64 sets and a pseudo-random victim; not settled;
  - cost (TSC, including a 4-molecule loop): a refill through `vec1` about **250 cycles** a miss; a hit about 7 cycles a load (1836 / 256), a store about 8.5 (2181 / 256); a full flush about 1200 cycles.
- **Not settled:** on 3a-F, after test 4's divert with top byte `0xFF`, the self-test counted entries through the fast vectors (`IRAM+0x080..+0x0B0`) in tests 5-13. 3a-G tried to set `0xFF` again for a whole page and every trap still came through `vec1`; but its "mode set" words, which normal code read from CMS RAM two molecules after the divert, were `0` where the emulator has the exception PC, so the handler may not have seen the requested top byte either (see the next point). Whether bit 31 switches delivery is open; Stage-2 does not set it.
- **CMS RAM across a trap (3a-G, both pages):** the `CMIT=0` handler stores to CMS RAM (`ST.ram`: saved registers, counters, cause, VA, exception PC; 20-40 stores an entry) and the data are read back in two ways:
  - *read inside the same handler entry:* the saved registers, restored with `LDR.ram` at the end of the handler, were right on every entry (test 4 "NO ENTRY" checks ten registers across a divert; every other test relies on it);
  - *read by normal code 30+ molecules after the return:* right for every kind of entry: refill and retry (LOAD / STORE MISS, HIGH VAS, CAPACITY), divert to a stub (NO ENTRY: load without a soft-TLB entry, cause 3; WRITE PROT: second trap, cause 4; PAGE CROSS, cause 2), and the first of two entries in one test (WRITE PROT's FIRST PC / VA, written by the refill before the divert). So the `vec1` exit (`wrs49(0)` + `BRU_IND_00`) does not drop them, and a divert does not either;
  - *read by normal code 4 molecules after the return:* wrong. The "mode set" words (`LDR.ram` of the last exception PC at the 4th molecule after the stub's first molecule) were `0` on the native page and (as far as the blurred photo shows) the translated page. That trap took the same path as NO ENTRY (cause 3, no soft entry, divert); the only differences are the read distance and, on the native page, a requested top byte `0xFF`. The counters this entry incremented did not show up late either: the next snapshot (about 12 molecules after the return) already had them or never got them (INIT, LOAD HIT, STORE HIT rows: 0 entries).
  - **Not settled:** whether that entry's stores were late (visible after some drain time; consistent with 1.5) or discarded (3.2-style) cannot be told from 3a-G.
  - **Rule:** nothing on a fault path passes data from a handler to normal code through CMS RAM. A divert stub gets everything it needs in registers (the handler restores them from its save area inside the same entry) or from fixed per-site constants; the slow path recomputes the access from the guest state. Handler counters are diagnostics only and may be lost. In the other direction (normal code stores, a handler loads), keep `dist >= 3` before a possibly trapping access or `FENCE`.

- **VAIO probe 4 (one run, all 16 rows as expected; `x=48` / `d=56`, `CMIT=1`):**
  - unaligned stores inside a page write the right bytes: 4 bytes at every offset `0`-`0xFFC`, 2 bytes at `0`-`0xFFE`. The same for loads, and for 4-byte accesses by physical address (`x=16` / `d=24`);
  - a 4- or 2-byte store across a page end traps every time and writes nothing; a 4-byte load across it traps and leaves its register unchanged;
  - **a trapping molecule is all or nothing.** With {compare, ALU1 add, access} in one molecule: after a refill and retry the add and the compare had happened exactly once; after a divert neither had, and the load register and memory were unchanged (500 times each for a load and a store). Other operations may share a molecule with an access that can trap.

### 3.6 Full Main TLB Flush Uses `local6[0x10]` Bit 0 = 1 & Stride `0x4000`
- **Rule:** Stock CMS full TLB flush (`0x127d00..0x127d50`) sets `local6[0x10]` starting at **`0x00000001` (bit 0 = 1)** and steps by **`0x4000`** for 32 writes (`0x00001..0x7C001`) across ways `3..0`, and writes `local6[0x50] = 0` before flushing the 32 micro-TLB entries (`local6[0x48/0x40]`).

### 3.7 `local6[0x18]` Hardware TLB PTE Attributes
- **Rule:** Verified against stock CMS `0x116e50..0x116eb0`, `0x117428..0x117460`, and `sub_11cb50` (`0x11cb50`): x86 PTE bits are XORed with per-page attribute table `local5[95][pfn]` (`0x38` for normal WB RAM, `0x20` for uncached VGA/MMIO `0x80000..0xFFFFF`):
  - `HW_TLB_PTE_RW = 0x5F` (`0x67 ^ 0x38`: `P|W|U|A|D`, WB cacheable RAM, bit 5 SMC = 0)
  - `HW_TLB_PTE_RO = 0x1D` (`0x25 ^ 0x38`: `P|U|A`, `W=0`, WB cacheable RAM, bit 5 SMC = 0)
  - Uncached MMIO: `0x47` (`0x67 ^ 0x20`) / `0x05` (`0x25 ^ 0x20`)

### 3.8 Software-Assisted PCI Bus-Master DMA (`IRAM+0x0C0`/`+0x010`, `cause == 14`, `local6[0x49]`) & Atomic IRAM Patching
- **Hardware mechanism (proven live on VAIO silicon Probes #14–#20 when ATI Mobility Radeon M6 initializes its PCI GART command ring at `RADEON_CP_RB_WPTR = 0xE0110714`):**
  - Transmeta Crusoe TM5800 implements PCI Bus-Master DMA coherency **in CMS IRAM firmware**! When a PCI bus-master (such as ATI Radeon M6's CP ring fetch) issues a DMA read/write to SDRAM, TM5800 traps the CPU with **`local6[0x22] == 14` (`0x0E`)** and **`local6[0x49] & 0x00100000`** (bit 20 set, observed `0x041002F0`).
  - Stock Sony CMS 4.3.0#7 (`0x08E000..0x1AA821`) and resident `IRAM+0x1000..0x1FFF` remain intact in CMS RAM/IRAM during Stage-2 takeover:
    - `0x11acb0` dispatches `cause == 14` → **`IRAM+0x1C00`** (`0x1773e0`) → clears `local6[0x49] = 0` → calls **`IRAM+0x1B40`** (`0x177320`) → **`IRAM+0xEE0`** (`0x1766c0`) → **`IRAM+0x10A0`** (PCI DMA read: `LD.ram` → `WRCSR1 4e0:15`) / **`IRAM+0x11A8`** (PCI DMA write: `RDCSR1 4e0:13` → `STDMA.ram`).
    - Register footprint of `IRAM+0x1C00 -> IRAM+0x1B40 -> IRAM+0xEE0..0x1320`: strictly `r47` (saved/restored by `IRAM+0x1C00` to `local5[0xCE]`), `r48..r57`, and `r62` (never touches `r0..r46` or `r58..r61`).
- **Real-silicon failures:**
  1. Blocking `IRAM+0x0C0` or clearing `local6[0x49]` without running `IRAM+0x1B40`/`IRAM+0xEE0` leaves the PCI Bus-Master DMA unserved, causing `cause == 14` (`local6[0x49] == 0x041002F0`) to re-trap endlessly at `mmio_r_pci_direct` (`[drm] radeon: ring at 0x50001000`, Probes #14–#17).
  2. Leaving stock `IRAM+0x0C0 -> IRAM+0x0D0 -> 0x11acb0` unpatched skips `0x11b0a0`'s `r48..r57` save/restore (clobbering pinned `x28..x31` and Stage-2 scratch `r52..r57`), and entering `IRAM+0x1C00` with non-zero `CSR 460:59` triggers `IRAM+0x1D50: CATE r31, r63, 0`.
  3. After stock `0x11b0a0` returns via `0x11b210: WRCSR1 4e0:48, local5[0xA4]`, subsequent `cause == 14` traps on `CMIT=1` code route directly to **`IRAM+0x010` (`vec1`, `EPC = 0x7Fxxxxxx`)** rather than `IRAM+0x0C0` (Probe #18).
  4. Patching `IRAM+0x010` (`0x11002`) *before* `IRAM+0x018` (`0x11003`) leaves a non-atomic window where stock `0x11003` (`NOP | NOP`) falls through into `IRAM+0x020` (`BR IRAM+0xE50`), hanging mid-init (Probe #19).
- **Verified fix (Probe #20 — `[drm] ring test succeeded in 0 usecs`, full RV32 Linux + Radeon KMS + Fluxbox boot):**
  1. Zero `CSR 460:59` in `hw_tlb_init` (`WRCSR csr(0x460,59), r63`, exact stock `0x0b5b20`: `0x46803bff d4b00000`) so `IRAM+0x1B40`/`IRAM+0x1D20` always take the clean CMS-mode return path (`BRU_IND_04`).
  2. Patch `IRAM+0x0C0` (`0x11018`) and `IRAM+0x0D0` (`0x1101A`) with stock `BR 0x11b0a0` (`0x80023614 0x74800003`), which saves/restores all of `r48..r57` and CSRs in `local5[0xBD..0xCB]`, runs `0x11acb0 -> IRAM+0x1C00 -> IRAM+0x1B40 -> IRAM+0xEE0`, and resumes cleanly via `0x11b1a0..0x11b230` (`BRU_IND_00`).
  3. Keep our `vec1` entry flag in CMS RAM (`OFF_JIT_VEC1_FLAG`, NOT `local5[0xC0]`, which `0x11b0c0` uses for `r51`), and in `IRAM+0x010` (`hw_tlb_vec1_dispatch`) transparently forward all non-TLB causes (`local6[0x22] not in {3, 4, 5, 6}`) to stock `BR 0x11b0a0` with `r0..r61` and `CSR 460:1` 100% preserved.
  4. **Atomic IRAM patching order:** always patch `slot+1` (`BR`) *before* `slot+0` for every 2-bundle vector, patch `IRAM+0x010` (`0x11003` → `0x11002`) *last*, and never overwrite unused stock IRAM vectors (`0, 2..7, 14, 15`).
- **Stock's DMA handler halts the processor if an `LDP` slot is live.** `local6[0x8C]` is the bit mask of the live slots (slots 3 and 7: `0x88`). `IRAM+0x1B40` asserts that it is 0 (`CATNE r31`; read from the code, the halt itself was not provoked). The trap does arrive with a slot live: 40 of 40 trials with an uncached load in the window. `ROLLBK` clears it at once; after a `CMIT=1` molecule it still reads as set 2 molecules later, and as clear after 3. Gated stores do not show in it, and a `CMIT=0` `FLUSHB` does not clear it.
- **Cause 14 is raised by uncached loads only** (measured with an OHCI controller that writes and reads memory every 1 ms: about 3 traps per frame while polling a device register, none in 76 ms of NOPs, cached loads or L2 misses). With a write pending to a line the CPU has cached, the device then waits until the next uncached load. So no uncached load may run in a window with `LDP`s; the JIT rolls back before every device access.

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
- **Two implementations:** `tools/vaio_s4_reboot.c` (`/sbin/vaio-s4-reboot 8` inside the guest) and `tm5/rv32_stage2_s4.py` (Stage-2). The Stage-2 one also runs when the guest cannot: on SBI SRST (`reboot`), and 20 s before the watchdog of a run would fire, unless the guest has disarmed the watchdog. It depends on the emulated 8042 being polled, so a hang inside Stage-2 itself still ends in the watchdog reset, and after USB use that one usually stops at `0211`.

### 4.4 Hardware TSC (`CSR 4e0:62/63`) Runs at 860.05 MHz
- **Rule:** Stock CMS `0x0a5d08..0x0a5d20` reads `RDCSR1 4e0:63` (`hi_before`), `RDCSR1 4e0:62` (`lo`), `RDCSR1 4e0:63` (`hi_after`), selecting `hi_before` if `(int32_t)lo < 0` else `hi_after` for tear-free 64-bit wall-clock time.

### 4.5 Stage-1 / CMS Stack & Register Preservation
- **Rule:** Returning into stock CMS (e.g., Stage-1 install / `WRMSR` probes) requires preserving `r1..r15`. Under full Stage-2 `TAKEOVER` (`s49 = 0`, non-returning), all GPRs are available (RV32 pins `x1..x31` directly to TM5800 `r1..r31` / `r48..r51`).
- **Framebuffer shadow:** `vaio_warm_loader.c`'s `radeon_m6_set_1280x600_xrgb8888()` zeroes 3 MiB at `RV32_FB_SHADOW_BASE` when non-zero; pass `--no-fb-shadow` (`RV32_FB_SHADOW_BASE = 0`) for high-linked ELFs or `>106 MiB` guest RAM.

### 2.6 `FLDCR` (`0x0B8`) Is a ~20–25 Cycle Serializing FPU Pipeline Barrier on Real Silicon
- **Empirical measurement (Sony VAIO PCG-C1MSX, 2026-12-22):** Switching `FPCR` via `FLDCR [PC3]` / `FLDCR [PC2]` twice inside a 29-cycle Mandelbrot loop dropped physical VAIO throughput from `97.02 MFLOPS` (48-cycle zero-`FLDCR` Dekker loop) to `55.59 MFLOPS` (~82 effective cycles/iter despite zero CMS stores and zero store-to-load stalls), revealing that each `FLDCR` drains/serializes the TM5800 FPU pipeline for ~20–25 cycles on real silicon.
- **Implication:** Keep `FPCR` constant (`PC=2`, `0x027F`) inside hot binary64 loops rather than toggling `PC=2 ↔ PC=3` per iteration.

### 4.6 Stage-2 Package Placement; Blank Panel and Self-Reset After ~25 s = Stage-1 Refused the Descriptor
- **Rule:** `vaio_warm_loader.c` copies the Stage-2 descriptor + code to guest PA `STAGE2_PKG_GUEST_PA` and passes that address to Stage-1 in `EAX` (`WRMSR 0x8086C0DF`). The address used to be fixed at `0x00020000`; a package longer than `0x7FFC0` bytes then reached the legacy VGA window at `0xA0000`, its tail never reached RAM and Stage-1's checksum failed. Builders now keep `0x20000` whenever the package ends below `0xA0000` (so existing images load the same bytes) and otherwise pick a builder-specific place above 1 MiB (Quadra: `0x00E00000`, below guest RAM; Mac Plus: `0x01800000`; RV32 has none and refuses larger packages). `cms_mod_loader.check_stage2_pkg_placement` runs in every builder: the package must be where Stage-1 accepts it (`gpa < 0x06F00000`, `gpa + 0x40 + len <= 0x07000000`) and outside the hole, the loader's own low regions (`0x1F000..0x1FFFF`, PCI snapshot `0x40000..0x5FFFF`, audio ring `0x60000`), the payload slots and the loader's ELF (`.bss` included). The emulator harness uses the same placement.
- **Symptom when Stage-1 refuses a descriptor** (bad checksum, length, destination, ...): `WRMSR` returns with `EAX = 0xBAD0000x`, and the loader prints that on VGA text row 2 and arms the ALi watchdog for **25 s** (`regCC = 0x59`) before halting. In framebuffer mode the panel is already in 1280x600 graphics, so the message is invisible: the panel stays at its plain background, nothing from Stage-2 ever appears, and the machine resets **about 25 s after the loader**, well before a 60 s session watchdog. Seen on 3a (`a8240a3`, 524 KiB image) on 2026-12-20. A Stage-2 hang instead runs until the session watchdog.

---

## 5. Empirically Verified TM5800 ISA, Speculation, Rollback & Physical Alias Hardware (VAIO Probe, 2026-12-22)

Verified live on physical Sony VAIO PCG-C1MSX (`TM5800`, CMS `4.3.0#7`) via `tm5/vaio_tm5800_hw_probe.py` (`--hw-probe`, MMIO `0x10002100..0x1000217C`):

### 5.1 `EXT8` (ALU0 `0x0C8`) vs `SEXT` (ALU1 `0x0C8`) Split-Slot Rule
- **Rule:** Opcode `0x0C8` has **distinct hardware decoding in ALU0 vs ALU1** on physical TM5800 silicon (confirmed both by scanning all 96,727 bundles of stock Sony CMS 4.3.0#7 and live on VAIO):
  - **ALU0 (`EXT8`, 582 stock CMS sites):** supports **`zext8` (`x=63, y=src, k=3`: 413 sites)** and **`sext8` (`x=src, y=src, k=3`: 169 sites)**. Never emit `sext16` (`y=0`) in ALU0 (0 sites).
  - **ALU1 (`SEXT`, 130 stock CMS sites):** supports **`sext16` (`x=src, y=0, k=3`: 77 sites)** and **`sext8` (`x=src, y=0, k=2`: 46 sites)**. **NEVER emit `zext8` (`x=63`) in ALU1** (0/130 sites in stock CMS; returns `0` on real silicon and hangs RV32 Linux on its first `LBU`!).
- **Probe result (`T1`):** `res[1] = 0x00000007` (3/3 PASS with `zext8`/`sext8` in ALU0 and `sext16` in ALU1).

### 5.2 Branchless `ASEL*` (`0x198..0x1FB`, ALU1) & `TRIADD` (`0x009`/`0x00F`)
- **Probe result (`T2`):** `res[2] = 0x000003FF` — all 10/10 reg-reg and immediate `ASEL*` variants (`ASELE` `0x1A8/0x1AB`, `ASELB` `0x198/0x19B`, `ASELBE` `0x1B8/0x1BB`, `ASELL` `0x1E8/0x1EB`, `ASELLE` `0x1F8/0x1FB`) verified bit-exact in ALU1 on real silicon.
- **Probe result (`T3`):** `res[3] = 0x00000003` — `TRIADD` (`0x009` `x+y+4`, `0x00F` `x+y-4`) verified 2/2 on real silicon.

### 5.3 Speculative `CMIT=0`, `check.eq` / `limit.geu`, `ROLLBK` (`0x44000000`) & Stock `0x11a920` Exit
- **Probe results (`T4`, `T5a`, `T5b`, `T6`):**
  - `T4`: `CMIT=0` speculative register writes + gated CMS stores commit cleanly on `CMIT=1` (`r10=0x22222222`, `scratch=0xBBBBBBBB`, `vc=0`).
  - `T5a`: `check.eq` (`0x020, d=31`) PASS under `CMIT=0` executes without trapping (`res[7]=1`).
  - `T5b`: `check.eq` (`0x020, d=31`) FAIL under `CMIT=0` in native (`0x7F` EPC top-byte) mode traps to **`IRAM+0x010` (`vec1`) with `local6[0x22] = 7`** (`res[8]=0x00010007`).
  - `T6`: After diverting with `0xFF` EPC top byte ("translated/speculative mode"), `limit.geu` (`0x030, d=31`) FAIL under `CMIT=0` traps directly to **`IRAM+0x050` with `CSR 4e0:3 = 0x1D (29)`** (`res[11]=0x0005001D`, matching stock CMS `0x119e30: cmp r48, 0x1d`!).
  - **Empirically verified `ROLLBK` shadow register banks (`T6` post-`ROLLBK` readout on VAIO, 2026-12-22):** Pre-set `r10=0x11111111`, `r32=0x33333333`, `r48=0x55555555` (`CMIT=1`), overwrote all three under `CMIT=0` (`0xAAAA1010/3232/4848`), triggered `limit.geu` FAIL -> `IRAM+0x050` -> `ROLLBK`: observed **`r10=0x11111111` (RESTORED), `r32=0x33333333` (RESTORED!), `r48=0xAAAA4848` (UNSHADOWED)**. Real TM5800 silicon hardware-shadows **all 48 registers `r0..r47`** (not just `r0..r31` as QEMU modeled), while `r48..r63` are unshadowed scratch!
- **Rollback Vector Exit Rule (`IRAM+0x030/+0x040/+0x050`):** Unlike fast MMU vectors (`+0x080..+0x0B0`, which resume via `BRU_IND_04` `rfe()`), sync speculative rollback vectors (`+0x040/+0x050` -> stock `0x11a8a0`) execute **`ROLLBK` (`0x44000000`, `CMIT=0`)** and **exit directly via a 16B-aligned Form-0 `CMIT=1` bundle `{ RET (%link) | NOP | WRCSRI_1 4e0:49, 0 | CMIT=1 }`** (exact twin of stock CMS `0x11a920` / `0x11ab10`). Calling `BRU_IND_04` (`rfe()`) from `+0x040/+0x050` hangs on real silicon.

### 5.4 Physical Alias Hardware (`LDP` `0x100..0x138`, `STAM` `0x144`) Verified Live on Real Silicon
- **Probe results (`T7`, `T11a`, `T11b`):**
  - `T7` & `T11a` (Non-aliasing): `LDP` slots `0..3` (`op=0x100, 0x108, 0x110, 0x118`, `x=0`) at `VA_A+0..+12` followed by `STAM` (`op=0x144, d=0x0F`) at `VA_B` completes with **zero traps** (`vc=0`) and commits `[VA_B] = 0xBEEF1111`.
  - `T11b` (Aliasing): Identical 4-slot `LDP` sequence (`VA_A+0..+12`) followed by `STAM` (`op=0x144, d=0x0F`) at **`VA_A+12`** triggers a **real-silicon hardware alias conflict trap (`IRAM+0x010`, `local6[0x22] = 0x0B = 11`, matching stock CMS `0x11ace0: cmp cause, 0x0b`)** and **hardware discards the aliasing store (`[VA_A+12]` remains `0x00000000`, NOT `0xDEAD7777`)!**
  - Note: `op=0x147` (`op[1:0] != 0`) is NOT a valid `STAM` alias mask extension on real silicon (it hangs); keep `STAM` at `op=0x144` with `d` in `0..63`.

- **Full rules (16-64 trials per case, 2026-12-23):**
  - An `LDP` slot (8 of them) records the physical bytes loaded. A later store to any of them traps with cause 11 before it has an effect; `STAM` checks the slots in its mask `d` (bits 0-5 = slots 0-5), `d=56` checks all 8. Byte and half stores, unaligned accesses and a second VA of the page are caught; the next word or line is not. Re-using a slot replaces its entry.
  - **An ordinary `x=48` load of bytes held in a live slot traps with cause 10**, at the load. Another `LDP` of them does not. A handler that does not know cause 10 hangs Linux early in boot.
  - An `LDP` across a 32-byte line is not executed and traps with cause 1.
  - An `LDP` in the first molecule after a `CMIT=1` molecule is **not recorded** (no trap later); one `CMIT=0` molecule in between is enough.
  - Any commit empties the slots, **but one molecule late**: a store (16 of 16 trials) or an ordinary load (15 of 16) in the molecule right after the commit still traps on them, also after a taken branch. Keep guest accesses out of that molecule.
  - Slots survive TLB and micro-TLB refills and everything the handlers do under `CMIT=0` (CMS, `local5`, `local6` and physical accesses, CSR reads and writes, branches). The saved PC is exact for causes 1, 10 and 11. The `x` field of `LDP` is ignored, and load-use distance and byte merging equal those of `x=48`.

### 5.5 Normal-Code `ROLLBK` & `d=40` vs `d=56` Store-to-Load Visibility (`T12a`–`T12e`, 2026-12-22)
- **`ROLLBK` (`0x44000000, 0x54800003`, `CMIT=0`) in Normal Code (`T12b`, `T12e_rb1`):** Works cleanly in normal `s49=0` code with zero traps (`vc=0`) and restores shadowed `r0..r47` even when immediately followed by a `CMIT=1` bundle on cycle +1 (`res[21]=0x11111111`, `res[29]=0x11111111`, `res[30]=0`).
- **`d=40` (`0x044, d=40, CMIT=0`) vs `x=48` (`0x040, x=48`) Hazard (`T12a`, `T12b`):**
  - `T12a`: `st32_guest_va (d=40, CMIT=0)` writing `0x22222222` followed 1 cycle later by `ld32_guest_va (x=48, CMIT=0)` to the same VA returns the **stale pre-store value `0x11111111`** (`res[18]=0x11111111`), even though `CMIT=1` commits `0x22222222` to RAM (`res[19]=0x22222222`)! (`x=48` `#nm` bypasses the gated store buffer!)
  - `T12b`: In `0x7F` native mode, `st32_guest_va (d=40, CMIT=0)` followed by normal-code `ROLLBK` did **not** discard the guest RAM write (`res[22]=0xDEAD4444`).
  - These two results hold for `d=40` only (an earlier version of this section drew the rule "commit on every store" from them).
- **Gated guest stores: `STAM` or `d=56` with `CMIT=0` (16 trials per case, 2026-12-23):** `ROLLBK` undoes them completely. `x=48` and `LDP` loads see them from the next molecule on, including byte merging, overlapping stores (the last one wins), line-crossing stores and a second VA of the page. They survive TLB refills, and the next `CMIT=1` molecule of any kind commits them.
  - The buffer holds **31 entries**; the 32nd store under `CMIT=0` traps with cause 12, however few lines the stores touch. A guest store takes one entry, and so do **`ST.local` with `d=29` and `FIST.local.64`**: an MMX multiply sequence takes 3 (10 multiplies plus one store fit, 10 plus two trap). `ST.local` with `d=13`, CMS (`d=12`) and `local6` stores take none, and `d=12` stores are not undone by `ROLLBK`.
  - The multiplies are what froze Linux when X started (7d7a83c): a run of them without a branch filled the buffer, and cause 12 went to stock CMS's x86 rollback, which never comes back.
- **The multiply sequence works under `CMIT=0`:** `ST.local5` -> `FILD.local` -> `IMULS` -> `FIST.local` -> `LDR.local` gives the right product, also with a TLB refill in the middle, with two overlapped multiplies, and when redone after a `ROLLBK`.

### 5.6 Speculation Across TLB Traps on Real Silicon (`T13` probe + Linux A/B, VAIO, 2026-12-23)
- **What the hardware does correctly (all measured):** a load still in flight when its window commits survives a later `ROLLBK` (distances 0–4, warm and cold TLB, window closed by a NOP or a store); a TLB miss inside an open `CMIT=0` window refills and retries cleanly, and a `ROLLBK` after that restores `r0..r47`; an ALU op bundled with the faulting LSU op runs once; a divert with EPC top byte `0x7F` followed by `ROLLBK` restores the registers. Stores to `local5` and CMS RAM under `CMIT=0` are **not** undone by `ROLLBK`.
- **The first LSU op in a patched IRAM slot can be lost.** When a PCI bus-master DMA trap (cause 14) interrupts entry to `IRAM+0x010`, an `ST.local5 [0xC1], r52` placed in the slot itself did not take effect, and the handler later restored a stale `r52`. Under Linux this showed up as MMIO loads returning an old status (PLIC claim Oops) or `No working init found`. Stock CMS has a dummy `LD.local r62` there; do the same (`IRAM_DUMMY_W1`) and save registers in the handler body. The 68040 handlers did it wrong until 2026-12-26.
- **`r52..r60` do not survive a trapping access.** The TLB handlers use them, so translated code must not keep a value (such as an `0x07B` shift control in `r59`) in them across any load or store that can miss. The JIT scheduler enforces this (`OFF_SH_SCR_CYC`), and `fuzz_rv32_jit_spec.py` trashes them on every trap return.
- **Do not put an op of the new window into the bundle that commits the old one.** `ROLLBK` restarts at the new window's first instruction, so such an op runs twice.
- **After `ROLLBK`, replay the whole window up to the faulting access.** Going back to translated code after each interpreted instruction hits the same device access once per window instruction: 131 million diverts during Linux boot instead of 21 million, boot in 142 s instead of 60 s, and benchmarks 2–4 times slower while drivers were active.
- **EPC top byte:** a divert out of vec1 must use `0x7F`; with `0xFF`, the next `CMIT=0` trap goes to unpatched `IRAM+0x040/+0x050` and hangs.

### 5.7 Measured Costs, Warm Code (VAIO, TSC, 2026-12-23)
- **One molecule is one cycle.** 16-molecule bodies (4,096 passes) of NOPs, `{ALU1|ALU0}`, `{ALU1|LD}`, `x=48`/`x=16` loads, byte loads, `d=56` stores to one address or a run, store then load (same or different address), load then store, `CMIT=0` with a commit every 2 or 8 molecules, and untaken `br.cc` all took 20.06–20.11 cycles for 20 molecules. `d=56` stores and `x=48` loads therefore need no gap after each other; the turnaround in 1.5 is for `d=12` CMS stores.
- **An access that crosses an 8-byte boundary costs 8 more cycles** (load and store, also inside a 32-byte line). Unaligned accesses that stay inside 8 bytes cost nothing: `sw`/`lw` at offsets 1-4 and `sh` at 1-6 are free, `sw`/`lw` at 5-7 and `sh` at 7 are not. An earlier version of this note said 32 bytes.
- **`FENCE` costs 9-11 cycles** (4 molecules `FENCE` + 3 NOPs take 13 cycles; 15 when a store comes first).
- **Free (exactly their molecules):** `LDP`, `STAM`, a commit every other molecule, stores to 64 different lines, a store and a load 4 KiB apart, a word load over just-stored bytes and the reverse, the multiply sequence, 128-bit molecules, straight-line code from L1I.
- **Branches:** taken and untaken branches are free when 2-3 molecules lie between them; back-to-back ones cost up to 1 cycle each. A mispredicted `br.cc` costs about 4 cycles (random direction: 2.05 on average; one odd pass in 4, 8 or 16: 4 per odd pass; strict alternation is predicted). An indirect `RET` with two alternating targets is free.
- **Check of the simulator against the VAIO:** the Dhrystone translation taken out of the VAIO's code cache is 447 molecules per iteration in the simulator and took 579-590 cycles on the VAIO. 12 accesses across an 8-byte boundary (96 cycles) and about 6 mispredicted branches explain the difference. They come from the unaligned string copies of the guest. The CoreMark matrix kernel, which has none, took 73,200-74,400 cycles per iteration for 70,936 molecules.
- **Load latency by footprint** (64-byte stride, over the L1-hit time): L2 about 9 cycles, DRAM about 58.
- **The core clock is 1:1 with the TSC under Linux** (81,920 molecules in 82,067 cycles), so a kernel that runs slower than its molecule count is losing cycles to something else, not to LongRun.
- **An ISA port read (`IN AL, DX` from `0x64` or `0xA0`) costs about 2,000 cycles**, derived from the drop below. The simulator counts it as one. The IRQ poll read port `0xA0` every 4th time and `0x64` every 8th, one poll per 4,096 guest instructions, and that added about 0.2 cycles to every guest instruction (SHA-256: 13.4 → 16.7 MiB/s without it). Busy guests now poll by TSC (`PCI_POLL_CYCLES`, `PS2_POLL_CYCLES`).
