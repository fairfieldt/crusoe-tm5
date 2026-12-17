# Zero-Flash Native VLIW Entry on Sony VAIO PCG-C1MSX (CMS 4.3.0#7)

Using the northbridge reservation-shrink + warm-reset resume-descriptor technique first demonstrated on CMS 4.5.2 by [`xoreaxeaxeax/brainfuck-inside`](https://github.com/xoreaxeaxeax/brainfuck-inside), we verified that the exact same **zero-flash, RAM-only** native VLIW entry path exists on our Sony VAIO PCG-C1MSX (Crusoe TM5800, CMS 4.3.0#7).

Because no flash sectors are erased or programmed, a power cycle restores the stock VAIO completely—**zero brick risk**.

## Verified addresses in Sony VAIO PCG-C1MSX firmware

### 1. Northbridge PCI `00:00.0` offset `0x4c` (CMS DRAM reservation)

In decompressed normal CMS 4.3.0#7 (`base = 0x0008e000`):
- **`0x0a2cc0` (`NB Write`):** tests `pci_reg == 0x4c` (`ASUBI r62, r45, 0x4c`) and branches to `0x0a3270`.
- **`0x0a3270..0x0a3300`:** loads minimum reservation floor **`0x00800000` (8 MiB = `0x0080` in 64 KiB units)** at `0x0a3290`, clamps the guest-written value to `[8 MiB, top_of_dram]` aligned to 1 MiB, writes the new 16-bit value straight to northbridge offset `0x4c` (`0x0a3300`), and jumps to `0x0a5050` to update the top-of-memory fence.
- On a 256 MiB VAIO (stock `0x4c = 0x0100` = 16 MiB CMS reservation at `0x0f000000..0x10000000`), writing **`0x0080`** to PCI `00:00.0` offset `0x4c` moves the guest top-of-memory fence to `0x0f800000`, exposing the lower **8 MiB** of CMS private SDRAM (`CMS 0x000000..0x7fffff`) as ordinary guest physical memory at `0x0f000000..0x0f7fffff`.

### 2. Bank-0 Boot ROM resume descriptor check (`0x3ff1190..0x3ff1850`)

In Bank-0 top 64 KiB (`bank0[0x70000:0x80000]`, mapped at `0x03ff0000`):
- **`0x3ff1190..0x3ff1220`:** reads four 32-bit words from CMS `0x000400..0x00040c` and compares them against the fixed 128-bit magic:
  - `+0x00` (`CMS 0x000400`): `0xce4907ed`
  - `+0x04` (`CMS 0x000404`): `0x4f3eca44`
  - `+0x08` (`CMS 0x000408`): `0x6d446f31`
  - `+0x0c` (`CMS 0x00040c`): `0x12eb5b6d`
- **`0x3ff1570..0x3ff15f8`:** on magic match, reads:
  - `+0x10` (`CMS 0x000410`): `flags` (bit 0 = erase magic `0x400..0x40c` so the following reset is cold; CMS normally writes `7`)
  - `+0x14` (`CMS 0x000414`): `resume_addr` (loaded into `r52`, then moved into `r40` at `0x3ff1840`)
- **`0x3ff1630..0x3ff1658`:** copies Resume Trampoline B from ROM `0xffff1b64..0xffff1c04` to `0x050000`.

### 3. Unchecked branch in Resume Trampoline B (`0xffff1b64..0xffff1c04` → `0x050000`)

```asm
0x050018: ASUB   r62, r40, r63    ; test if resume_addr ([0x414]) == 0
0x050028: BR.EQ  0x050040         ; zero -> cold-boot ROM copy loop
0x050030: WRCSR  %link, r40       ; %link (s58) = guest-written resume_addr
0x050030: BR     0x057070         ; branch directly to guest-writable CMS RAM 0x057070!
```

Notice that **`0x057070`** (unlike `0x057270` on CMS 4.5.2) is the exact target on Sony VAIO CMS 4.3.0#7, and both `0x000400`, `0x057070`, and our Stage-2 RV32 CMS base `0x00400000` all lie comfortably inside the exposed lower 8 MiB window (`0x000000..0x7fffff`).

## Direct Stage-2 RV32 Takeover Flow (Zero Flash)

1. From ring-0 on the VAIO (e.g., Linux or DOS/Dross before warm reset), load the RV32 kernel, initrd/bundle, and FDT into low guest physical DRAM (`0x01000000..0x03000000`, matching `rv32_stage2_cms.py`'s `RV_RAM_OFF = 0x7F000000`), and write the 64-byte `"CMS2"` boot metadata / entry args.
2. Shrink PCI `00:00.0` offset `0x4c` from `0x0100` → `0x0080`.
3. Map physical `0x0f000000..0x0f7fffff` (the exposed lower 8 MiB of CMS SDRAM) and write:
   - **`0x0f400000`** (CMS `0x00400000`): Stage-2 Native TM5800 VLIW RV32GC + Sv32 CMS binary (`19,672` bytes from `tm5/rv32_stage2_cms.py`).
   - **`0x0f057070`** (CMS `0x057070`): a 2-bundle native TM5800 shim that initializes `r40..r44` (Stage-2 entry args) and executes `RET` (or direct `BR 0x00400000`), jumping straight into Stage-2.
   - **`0x0f000400`** (CMS `0x000400`): the 6-word resume descriptor (`ce4907ed`, `4f3eca44`, `6d446f31`, `12eb5b6d`, `flags = 7`, `resume_addr = 0x00400000`).
4. Flush caches and trigger a warm reset (e.g., `outb(0xfe, 0x64)`).
5. The Bank-0 boot ROM resets `0x4c` back to `0x0100`, verifies the magic at `0x400`, erases it (`flags & 1`), sets `%link = 0x00400000`, and branches to `0x057070` → Stage-2 RV32 CMS → boots RV32 Dross or RV32 Linux directly on VAIO COM1 (`0x3f8`).

## Empirically Verified Real-Silicon TM5800 Microarchitecture Rules

Bringing up zero-flash native TM5800 VLIW payloads—from the Stage-1 `RDMSR/WRMSR` hook through Stage-2 RV32GC+Sv32 booting both **RV32 Dross** and **RV32 Linux 6.12.20** live on the physical Sony VAIO PCG-C1MSX—exposed seven real-silicon microarchitecture rules that naive functional models (`tm5.py`, early `qemu-tm5`) did not initially enforce:

1. **Heterogeneous ALUs — barrel shifter & `shladd` exist strictly in ALU1 (`w0`), never ALU0 (`w1`):**
   - **ALU0 (`w1`)** executes basic integer/logic/compare operations and the 32-bit immediate literal pipe (`addl`, `andl`, `orl`, `testl`, `cmpl`), but has **no barrel shifter and no `shladd` hardware**.
   - **ALU1 (`w0`)** executes basic integer operations plus the **barrel shifter** (`shli 0x093`, `shri 0x09B`, `srai 0x08B`, `sll 0x090`, `srl 0x098`, `sra 0x088`), **`shladd`** (`0x048`, `0x050`, `0x058`), and special-register/CSR transfers.
   - Confirmed across all 1.1 MiB of stock Sony VAIO CMS 4.3.0#7: all nine shift/`shladd` opcodes occur **0 times in ALU0 (`w1`)** and **2,467 times in ALU1 (`w0`)**. Emitting any of those nine opcodes in `w1` silently produces wrong results / traps on real silicon even when software models accept them.

2. **Variable shifts require ALU1 `op=0x07B` pre-encoded shift control words:**
   - Variable shift opcodes (`sll 0x090`, `srl 0x098`, `sra 0x088`) do **not** take a raw integer shift count in `y`.
   - 100% of variable shifts in stock Sony CMS pre-encode the count with **ALU1 `op=0x07B`** (`imm=0x0B` for `sll`, `0x0F` for `srl`, `0x07` for `sra`, valid with 1-bundle spacing). Feeding a raw shift count directly into `0x090/0x098/0x088` evaluates as shift-by-0 on real silicon.

3. **Missing immediate producer→LSU forwarding (`lsu_delay = 2`):**
   - Producer ALU or load results are not forwarded immediately to a dependent LSU address, store-data, or `FLUSHC` operand in the next molecule; at least 2 bundles of separation are required (otherwise the LSU consumes the stale pre-update register value).

4. **Load→consumer latency (`load_delay = 2`) persists across branches and returns:**
   - Loads (`ld*`) require at least 2 bundles before a dependent ALU/compare/`MTLR` consumer—including across taken `br`, `br_cc`, `call`, and `ret` edges. Branch emission must drain pending load hazards (and record the branch's patch offset *after* inserting any delay NOPs).

5. **`MTLR` → `CALL_LINK` / `RET` pipeline synchronization:**
   - Writing `%link` (`MTLR`) before an indirect branch/return requires `3 NOPs + FENCE`, matching Bank-0 Stage-4 (`0x052658..0x052680`).

6. **Strict alignment on physical memory loads and `commit=True` stability:**
   - `ld32_phys` (`op=0x40, x=16, k=3`) strictly requires 4-byte alignment on real silicon; all 2-byte-aligned RV32C instruction fetches (`(PC & 2) != 0`) must route through naturally aligned `ld16_phys` straddle loads.
   - Setting `commit=True` on Stage-2 bundles avoids speculative store-buffer stalls and rollbacks.

7. **Off-core PCI / VGA / VRAM FIFO pacing (`sr8` poll) and `LOCAL+6:0x59 == 0xCC` cache-maintenance hazard:**
   - `FLUSHB`/`FENCE` drains the on-core store buffer, **not** the off-core PCI write FIFO. Unpaced `op=0x44, d=25` writes to VGA text memory (`0xB8000`) or ATI Mobility Radeon M6 VRAM (`0xF0000000`) overflow the FIFO and drop/corrupt cells (causing blinking text artifacts). Polling `RDCSR sr8 (0x46000803) → TESTI 8 → BR.E` before each off-core PCI store (exact Sony CMS `0x1162b8` pattern) eliminates all artifacts.
   - Native `#p95` RAM stores (`st32_cms_nm`) during Bank-0's `LOCAL+6:0x59 == 0xCC` cache-tag maintenance phase stall/deadlock; hook installation must occur under `0x8C` (Stage 1) or `0xEC` (Stage 4), never `0xCC`, and modified code lines must be published with `FLUSHC` + `INVAL` (not `FLUSHB` alone).

## Verified Zero-Flash Real-Hardware Milestones (Physical Sony VAIO PCG-C1MSX)

All runs below executed on the stock physical Sony VAIO PCG-C1MSX (`867 MHz TM5800`, `256 MiB RAM`, `ATI Mobility Radeon M6 1002:4c59`, `1280×600` LVDS panel) with **zero flash writes** (`flags = 1`, ALi M7101 safety watchdog auto-returning to netboot):

| Milestone | Payload | Observed Real-Hardware Result |
|---|---|---|
| **VLIW Hello + Live `fib(20)`** | `v25` Stage-1/4 hook | `CPUID = "20020207 23:55 ZERO-FLASH fib(20) = 6765!"` + emerald-green LCD |
| **Stage-1 Live MSR Hook** | `mode=stage1-install` | `RDMSR 0x8086C0DE = TM5M`, `WRMSR 0x8086C0DF` live handoff to Stage-2 at `CMS 0x00400000` |
| **RV32 Dross (CLI)** | `dross` + `selftest.bundle` | Full Sv32 MMU + userspace `init` + `memory-check exited with Ok(0)` + `init: all checks passed` |
| **RV32 Linux 6.12.20 (CLI)** | `vmlinux` + BusyBox `1.37.0` | Full boot to `/bin/sh` (`=== RV32 LINUX BOOT PASSED ===`) in **6 seconds** |
| **RV32 Linux 6.12.20 (GUI)** | `vmlinux-rv32-fb` + `rv32_desktop` | Full-bleed **1280×600×32 XRGB8888** Radeon M6 `simple-framebuffer` (`Tux` + 3-window desktop running `uname -a`, `/proc/cpuinfo`, `free -m`, `ps`, `dmesg`) |
| **RV32 Dross (GUI)** | `dross` (`simple-framebuffer`) + `oscar-session`/`oscar-windowd`/`oscar-uidemo` | Full-bleed **1280×600×32 XRGB8888** Dross desktop (`oscar-windowd` wallpaper, taskbar, cursor, `Oscar` + `Save File` windows with live TrueType rendering) |
