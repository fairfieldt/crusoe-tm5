# Motorola 68000 Frontend for Transmeta Crusoe (TM5800)

## 1. Provenance & Environment

- **Base branch / commit**: `main` at `ea486d7` (`rv32-jit: preserve JIT cache across ASID satp switches & data-page sfence.vma`), verified as the active `crusoe-tm5` tip used by `#2707` (whose working copy and uncommitted `qemu` submodule bump `cb9d586` were preserved undisturbed).
- **Isolated branch / worktree**: `experiment/m68k-frontend` in `/Users/fairfieldt/.local/state/crusoe-tm5/worktrees/m68k-frontend`.
- **Verified local tooling**:
  - Transmeta Crusoe TM5800 emulator: `qemu-system-tm5` (QEMU 11.1.0, `tm5-test` & `vaio-c1msx` machines) + Python `tm5.CPU` (`tm5/tm5.py`).
  - Independent third-party Motorola 68000 oracle: `/opt/homebrew/bin/qemu-system-m68k` (QEMU 11.1.0, `-M virt -cpu m68000`).
  - No `m68k-elf-gcc` or LLVM M68k backend is installed locally, so a self-contained two-pass Motorola 68000 assembler (`tm5/m68k_asm.py`) was implemented and every assembled workload is cross-checked bit-for-bit against `qemu-system-m68k -cpu m68000`.

---

## 2. Architectural Feasibility Assessment (Motorola 68000 vs RV32 on TM5800)

**Verdict: Highly feasible.** In several key dimensions—most notably register file fit and condition-code semantics—the original Motorola 68000 (Macintosh 128K/512K/Plus/SE CPU) maps onto the Transmeta Crusoe TM5800 VLIW engine *more* naturally than RV32GC.

| Dimension | RV32GC on TM5800 | Motorola 68000 on TM5800 | Impact / Notes |
|---|---|---|---|
| **Register File** | 31 integer + 32 FP regs (saturates TM5800's 62 GPRs; Stage-2 JIT spills/restores 16 GPRs on slow paths) | **16 GPRs (`D0..D7`, `A0..A7`) + `SR` + `ALT_SP`** (`r1..r18`), leaving **>36 native TM5 scratch regs** | Huge win: zero register pressure; EA, big-endian swap, and flag temps stay permanently resident in hardware regs |
| **Memory Endianness & Alignment** | Little-endian (native match); 1/2/4B aligned | **Big-endian**; `.W`/`.L` must be even-aligned (`addr & 1 == 0`, else Address Error); **2-byte-aligned `.L` (`addr & 3 == 2`) is legal** (16-bit data bus) | TM5800 lacks single-atom `BSWAP`, so `.W` needs 4 ALU atoms and `.L` needs 5 ALU atoms (using native `0x0A3` `roli 16`). `addr & 3 == 2` `.L` accesses split cleanly into two aligned 32-bit loads/stores |
| **Flags / Condition Codes** | None (compare-and-branch) | 5 CCR flags (`X, N, Z, V, C`), size-dependent (`.B`/`.W`/`.L`), `ADDX`/`SUBX`/`NEGX` sticky-`Z`, separate `X` vs `C`, all 14 conditional `Bcc`/`Scc`/`DBcc` predicates | Eagerly materializing canonical 16-bit `SR` in `r17` guarantees 100% exact semantics (including `MOVE from SR`, `RTR`/`RTE`, `ADDX`/`SUBX`, and `ROXL`/`ROXR` `cnt==0 -> C=X`); dead-flag elimination is a clean future JIT optimization |
| **Partial Register Writes** | Full 32-bit writes | `.B`/`.W` on `Dn` preserve upper 24/16 bits; `.W` on `An` sign-extends to 32 bits without touching CCR | Handled cleanly via `andil` + `or` (for `Dn`) and branchless 3-atom sign-extension (for `An`) |
| **Instruction Fetch & EA Modes** | Fixed 32-bit (or 16-bit RVC), 1 addressing mode | Variable-length 1–5 big-endian 16-bit words (2–10 bytes), 12 EA modes, `A7` byte `±2` stack rule, reversed `MOVEM -(An)` mask | Straightforward in basic-block decoder; EA side-effects lower directly into TM5 ALU bundles |
| **Speculative Execution & Exceptions** | Hardware `COMMIT`/`ROLLBK` rolls back traps/page faults | Hardware `COMMIT`/`ROLLBK` rolls back Address Error, Bus Error, Zero Divide, Privilege Violation, `CHK`, `TRAPV`, `ILLEGAL`, `Line-A` (`0xAxxx` Mac Toolbox traps) | Identical speculative basic-block + single-step replay pattern as `rv32_tm5.BlockTranslator` |
| **Stage-2 Native CMS & Real Silicon** | Proven on `vaio-c1msx` & Sony VAIO PCG-C1MSX (9 silicon rules) | **No silicon blockers.** All 9 VAIO TM5800 rules apply identically; Stage-2 native `ld8_phys`/`ld16_phys`/`st8_phys`/`st16_phys` even reduce byte/halfword RMW overhead | Ready for future Stage-2 native CMS + original Mac 128K/Plus peripheral (`VIA`/`SCC`/`IWM`/1-bit FB) bringup |

---

## 3. Implementation Overview

Analogous to `rv32_frontend.py` / `rv32_tm5.py` / `test_tm5_rv32.py`, four self-contained modules were added under `tm5/`:

1. **[`tm5/m68k_frontend.py`](../tm5/m68k_frontend.py)**: Architectural `State`, variable-length big-endian `decode()`, `Reference` interpreter, `step()`, and `run()`. Implements all 12 EA modes, big-endian memory with strict even-alignment Address Error checks, optional 24-bit original Macintosh address bus masking (`addr_mask=0x00FFFFFF`), User/Supervisor `USP`/`SSP` swap, 68000 exception vector dispatch (`Line-A`, `Line-F`, `TRAP #0..15`, `Zero Divide`, `Address Error`, `Privilege Violation`, `CHK`, `TRAPV`, `ILLEGAL`), and full CCR/SR flag rules.
2. **[`tm5/m68k_tm5.py`](../tm5/m68k_tm5.py)**: Native Motorola 68000 -> TM5800 VLIW translator:
   - Hardware register map: `r1..r8` = `D0..D7`, `r9..r16` = `A0..A7`, `r17` = `SR`, `r18` = `ALT_SP`, `r19` = `NEXT_PC`, `r20` = `RETIRED`, `r21..r24` = RAM window + address mask, `r25..r59` = disjoint scratch pools.
   - Uses exclusively real TM5800 `tm5-test` opcodes verified identically in `tm5.py`, `qemu-system-tm5`, and TM5800 hardware (`add`/`sub`/`and`/`andn`/`or`/`xor`/`sub.c`/`slli`/`srli`/`roli`/`addil`/`andil`/`oril`/`ld.ram`/`st.ram`/`br`/`br_cc`).
   - Lowers big-endian `.B`/`.W`/`.L` memory (including `addr & 3 == 2` `.L` accesses and even-alignment guards), all 12 EA modes, all arithmetic/logical/shift/rotate/bit ops, native 16×16 multiply (`MULU`/`MULS`) and 32÷16 restoring divide (`DIVU`/`DIVS`), `MOVEM`, `LINK`/`UNLK`, `PEA`, `LEA`, `BSR`/`JSR`/`RTS`/`RTR`/`RTE`, `BRA`/`Bcc`/`DBcc`/`Scc`, and `SR`/`CCR`/`USP` ops.
   - Provides `Native`, speculative `BlockTranslator` + `Tcache` with hardware rollback & precise single-step replay, `run_with_qemu_tm5()` (backed by `QemuTM5Daemon` on real `qemu-system-tm5 -M tm5-test,daemon=on`), and standalone `TM5T` fixture export.
3. **[`tm5/m68k_asm.py`](../tm5/m68k_asm.py)**: Two-pass Motorola 68000 assembler with label fixups and 5 real-world guest workloads.
4. **[`tm5/test_tm5_m68k.py`](../tm5/test_tm5_m68k.py)**: Exhaustive semantic + four-way differential test suite (`Reference` vs `tm5.py` vs `qemu-system-tm5` vs `qemu-system-m68k`).

---

## 4. What Actually Runs (4-Way Verified Results)

Every program below was assembled to raw big-endian Motorola 68000 machine code and verified **bit-for-bit identical** (`D0..D7`, `A0..A7`, `PC`, `SR`, and guest RAM) across all four engines: `m68k_frontend.Reference`, `m68k_tm5.BlockTranslator` (`tm5.py`), `m68k_tm5` on **`qemu-system-tm5 -M tm5-test,daemon=on`**, and **`qemu-system-m68k -M virt -cpu m68000`**:

| Guest Program | What It Exercises | Retired 68k Insns | TM5 Blocks (Hits / Misses) | Native TM5 Bundles (`tm5.py` == `qemu-system-tm5`) | Key Verified Output |
|---|---|---:|---:|---:|---|
| `recursive_fib(12)` | Deep recursion, `LINK`/`UNLK` stack frames, `MOVEM.L` callee-saves, `BSR`/`RTS` | 5,116 | 1,396 (1,389 / 7) | 156,529 | `D0 = 0x90` (144), `RAM[0x2000] = 00000090` |
| `insertion_sort` | Signed 16-bit sort, `(d8,An,Xn.W)`, `(d16,PC)`, `DBRA`, `SWAP`, `addr & 3 == 2` `.L` load/store | 218 | 75 (65 / 10) | 4,816 | Sorted big-endian array `[-32768,-7,-1,0,13,42,1024,32767]` + `D4=D5=0xFFFFFFF9` |
| `crc16_and_bits` | CRC-16/CCITT over `"Macintosh 128K on Crusoe TM5800!"`, `ASR`/`ROL`/`ROR.W`, `BTST`/`BSET`/`BCHG`/`BCLR`, `Scc` | 1,557 | 578 (571 / 7) | 29,641 | `D0 = 0xF01F`, `D3 = 0xF8000000`, `D4 = 0x34562781`, `D6 = 0x08` |
| `multiprec_muldiv` | 64-bit `ADD`/`ADDX` & `SUB`/`SUBX` sticky-`Z`, `MULU`, `MULS`, `DIVU`, `DIVS`, `A7` byte-stack `±2` step | 30 | 1 (0 / 1) | 1,436 | `D0=D1=4`, `D6=0xFF`, `MULU=0x2FFFD`, `MULS=-35`, `DIVU=0x0064014D`, `DIVS=0xFF9CFEB3`, `A0-A1=2` |
| `flag_shift_div_stress` | `DIVU`/`DIVS` overflow flags, `ROXL cnt=0` (`C=X`), `ASL.B` sticky-`V`, `ROXR.W`, `CMPM`, `EXG`, `EXT`, `PEA`+`RTR` | 34 | 2 (0 / 2) | 1,296 | All 7 captured `SR` snapshots + registers match `qemu-system-m68k` bit-for-bit |
| `mac_quickdraw_linea` | Supervisor -> User mode (`USP` swap), **Macintosh Line-A (`0xA924`) Toolbox trap** via vector 10, 1-bit big-endian framebuffer blit, `RTE`, `TRAP #0` | 29 | 3 (0 / 3) | 961 | `FB[0x3000..0x300F] = aa55aa55 55aa55aa aa55aa55 55aa55aa`, `D1 = 0xAA55AA55` |

In addition, standalone `TM5T` fixture export (`to_tm5t_fixture`) was verified directly via `qemu-system-tm5 -M tm5-test -kernel <fixture>`.

---

## 5. Stage-2 Native TM5800 CMS & Macintosh Plus System 6 (Milestones 1–5)

Building on the Tier-1 frontend above, a complete **Stage-2 native Transmeta Crusoe TM5800 VLIW binary** (`0x00400000` in CMS RAM via Stage-1 `WRMSR 0x8086C0DF`, `STAGE2_FLAG_TAKEOVER=2`) now boots the real **1986 Macintosh Plus 128 KiB ROM** (`vMac.ROM`, rev 3, checksum `0x4D1F8172`) and **Macintosh System 6** (`disk1.dsk`, 40 MiB HFS volume launching Lightspeed C) natively on `qemu-system-tm5 -M vaio-c1msx` — at both classic **`512×342`** and **native Sony VAIO PCG-C1MSX `1280×600`** widescreen resolution!

### Architecture & Added Modules

- **[`tm5/mac_plus.py`](../tm5/mac_plus.py)** *(Milestone 1 + 5B)*:
  - Python Macintosh Plus 24-bit bus (`MacPlusBus`, `MacPlusVIA` with 6522 timers, RTC/20-byte PRAM, keyboard shift register, 60 Hz VBL / 1 Hz RTC IRQs, `OVERLAY` toggle, SCC 8530, IWM, SCSI, and paravirt `.Sony` MMIO at `0xF40000`).
  - `patch_rom_sony_driver(rom)`: replaces the `.Sony` `DRVR` at `rom+0x17D30` with a ~150-byte 68000 driver (allocates 784B `SonyVars @ 0x0134`, calls `_InsTime` on `SonyVars+280` to initialize `TimeVars @ 0x0B30`, registers drive 1 / refNum `-5` via `_AddDrive`, and forwards `Open`/`Prime`/`Control`/`Status` to `0xF40000`) and recomputes the ROM checksum.
  - `patch_rom_screen_size(rom, width=1280, height=600)`: **32-site in-place** Mac Plus rev 3 ROM patch (zero external trampolines; preserves the `0x3FFC80..0x3FFCFF` ROM debugger save area and `0x3FFD00..0x3FFFFF` Sound Buffer by placing `ScrnBase` at `MemTop - 0x18000 = 0x3E8000`, fixes signed 16-bit `SUBA.W` and signed 8-bit `MOVEQ` cursor-stride traps in-place, updates QuickDraw `screenBits`/`ScreenRow`/`CrsrPin`/boot-icon centering/`_Launch` bounds, and recomputes the ROM checksum).
- **[`tm5/m68k_stage2_bus.py`](../tm5/m68k_stage2_bus.py)** *(Milestones 2–4)*:
  - `M68kStage2Asm(RV32Asm)` enforcing all **9 empirically verified Sony VAIO PCG-C1MSX TM5800 silicon rules** (`lsu_delay=2`, `load_delay=2`, `st_cms_delay=2`, 5 molecules between `mtlr` and `ret`, `push_lr`, ALU1-only shifters).
  - Native TM5800 COM1 logger, PIIX3 IDE PIO LBA28 sector read/write (`ide_rw_sector` + arbitrary byte-range RMW in `sony_ide_xfer`), full 6522 VIA + RTC/PRAM + SCC + IWM + SCSI + `.Sony` paravirt bus, `i8042` PS/2 keyboard bridge, and optimized banked Bochs VBE 32bpp framebuffer blitter (`0xA0000..0xAFFFF` with per-8-pixel bank hoisting).
- **[`tm5/m68k_stage2_cms.py`](../tm5/m68k_stage2_cms.py)** *(Milestones 2–4)*:
  - Complete Stage-2 native TM5800 Motorola 68000 interpreter (`60.6 KiB`, 512 symbols at `0x00400000`) with all 16 opcode groups (including `MOVEP`, `MOVEM`, `ABCD`/`SBCD`/`NBCD`, `MULU`/`MULS`, `DIVU`/`DIVS`, Line-A Toolbox traps, User/Supervisor `USP`/`SSP` swap, level-1 VIA autovector IRQs, and `STOP` wake-on-VBL).
- **[`tm5/m68k_jit_vliw.py`](../tm5/m68k_jit_vliw.py)** *(Milestone 5A)*:
  - Stage-2 native TM5800 VLIW Dynamic Binary Translator (`74.5 KiB` combined Stage-2 + JIT binary) running inside CMS RAM:
    - Hardware-pins all 16 68000 GPRs (`D0..D7` in `r1..r8`, `A0..A7` in `r9..r16`) across compiled blocks.
    - **32,768-slot × 8B direct-mapped TB table** (`0x00450000..0x0048FFFF`, zero ROM hash collisions) + **3.44 MiB VLIW code cache** (`0x00490000..0x007FFFFF`).
    - Real-silicon Rule-7 code publication (`FENCE -> FLUSHC(line) -> FLUSHC(line+32) -> FENCE -> MTLR(line) + 3 NOPs + FENCE -> INVAL -> FENCE`).
    - Tight self-looping compilation for hot `Bcc`/`DBRA` loops, inline 32-bit `flags_logic` & `SUBQ.L`, and SMC-safe RAM fallback so System 6 self-modifying patches & `_LoadSeg` execute with zero corruption.
- **[`tm5/test_m68k_stage2_cms.py`](../tm5/test_m68k_stage2_cms.py)**:
  - End-to-end `qemu-system-tm5 -M vaio-c1msx` harness with reusable `save-mbr`/`load-mbr` snapshot support, x86 32-bit PM MBR + Bochs VBE setup, IDE Primary Slave disk attachment, and QMP `screendump` PNG capture.

### Stage-2 Verified Results on `qemu-system-tm5 -M vaio-c1msx`

| Milestone | Workload on `qemu-system-tm5 -M vaio-c1msx` | Resolution | Wall Time (from MBR snap) | Key Verified Result |
|---|---|---|---:|---|
| **M2** | 6 verified real 68000 programs (`fib`, `sort`, `crc`, `muldiv`, `stress`, `mac-linea`) | Flat 68k | `1.70s` total (`0.12–0.18s` ea) | 6/6 bit-for-bit match vs `Reference` |
| **M3** | Unmodified 128 KiB `vMac.ROM` (no disk) | `512×342` | `32.50s` | Classic 50% gray desktop + arrow cursor + flashing `?` floppy icon |
| **M4** | `vMac.ROM` (`.Sony` patch) + 40 MiB `disk1.dsk` via native TM5800 IDE PIO | `512×342` | `47.95s` (interp) | 228 IDE `.Sony` ops (`401,408 B` read), 0 exceptions, launches System 6 + `LightspeedC` |
| **M5A** | Same System 6 IDE boot + 6 programs with **Stage-2 VLIW JIT** (`6,159` compiled ROM blocks) | `512×342` | **`38.91s`** (1.23× full boot) | 6/6 programs + pixel-identical System 6 + `LightspeedC` |
| **M5B** | `vMac.ROM` (`.Sony` + 32-site `1280×600` patch) + `disk1.dsk` IDE + VLIW JIT | **`1280×600`** | `50.62s` | Full widescreen Sony VAIO System 6 + `LightspeedC` (`ScrnBase=0x3E8000`, `rowBytes=160`) |

### Remaining Limitations

- **Emulator scope only**: Verified exclusively on `qemu-system-tm5` (`tm5-test` & `vaio-c1msx`), `tm5.py`, and `qemu-system-m68k`; no physical Sony VAIO device testing has been performed.
- **Audio & full interactive PS/2 mouse**: Startup chime timing executes accurately through the VIA VBL loop, but PCM audio is not wired to host sound hardware; `i8042` keyboard scaffolding is wired while full PS/2 AUX mouse quadrature -> VIA/SCC mouse-movement encoding is left for interactive hardware bringup.
- **JIT scope**: Currently compiles immutable Mac Plus ROM (`>= 0x400000`) and all flat-mode code while falling back cleanly to the Stage-2 interpreter for mutable System 6 RAM code (guaranteed SMC-safe for `_LoadSeg` and trap patches). Expanding JIT opcode coverage (`MOVE.W/B`, shifts, `(d16,An)`) and adding per-block RAM SMC invalidation can accelerate System 6 further.

---

## 6. Reproducible Commands

```bash
# 1. Run Tier-1 4-way differential test suite (Reference + tm5.py + qemu-system-tm5 + qemu-system-m68k)
PYTHONPATH=tm5 python3 -m unittest -v test_tm5_m68k

# 2. Run Tier-1 demo on qemu-system-tm5
PYTHONPATH=tm5 python3 tm5/m68k_tm5.py --demo mac-linea --qemu-tm5 /path/to/qemu-system-tm5

# 3. Assemble Stage-2 native TM5800 68000 / Mac Plus binary
PYTHONPATH=tm5 python3 tm5/m68k_stage2_cms.py

# 4. Run full Stage-2 vaio-c1msx suite (Milestones 2, 3, 4, 5A VLIW JIT, and 5B native VAIO 1280x600!)
#    (Caches a reusable VAIO MBR snapshot on first run; set M68K_SCREENSHOT_DIR to keep PNG captures.)
M68K_SCREENSHOT_DIR=/tmp/mac-vaio-shots PYTHONPATH=tm5 python3 -m unittest -v test_m68k_stage2_cms
```

## 7. Selectable 68040 CPU model (`cpu_model="68040"`)

`State(cpu_model="68040")` switches `step()/run()/take_exception()/deliver_irq()` to the
68040 core in `tm5/m68k_040.py` (integer unit, exceptions, MMU) and `tm5/m68k_fpu040.py`
(FPU). The 68000 path is unchanged. Reference: QEMU `target/m68k` (`-cpu m68040`, which boots
the Quadra 800 ROM); where real silicon and QEMU differ in ways a boot can observe we follow
QEMU, except that FPU instructions and data types the 68040 lacks trap to the guest FPSP like
real hardware.

**API.** New `State` fields: the control registers (`vbr sfc dfc cacr usp isp msp tc itt0/1
dtt0/1 mmusr urp srp`), `fp[8]` (80-bit extended as ints), `fpcr fpsr fpiar`, `pending_ipl`
(level-sensitive autovector input, polled before every instruction; level 7 is edge-triggered),
`decode_cache` and `on_cache_flush(scope, addr)` (called by CINV/CPUSH; scope is
`"line" | "page" | "all"`). `clone()` copies all of it. `m68k_040.run_for(st, n)` is the batch
entry point for machine loops; `m68k_040.reset(st)` loads ISP/PC from physical 0/4.
Bus contract: `read_u8/16/32(paddr, kind)` and `write_u8/16/32(paddr, value, kind)` with `kind`
in `"instruction" | "load" | "store"`; only physical, naturally aligned accesses reach the bus
(misaligned data is split). Raise `m68k_frontend.BusError(address, is_write, size)` for an
access error (vector 2, format $7, restartable). An optional `bus.cpu_reset_instruction()` is
called by RESET. Decoded instructions are cached per logical PC and kept coherent with CPU
writes; anything else that changes code (DMA, ROM overlay remaps) must call
`State.invalidate_code(paddr, length)` (or with no arguments to drop everything).

**Speed** (pure Python 3.14, Apple silicon, ALU/memory loop): ~430k insn/s with the MMU off,
~375k insn/s with the MMU on (68000 path: ~225k insn/s).

**Tests.** `PYTHONPATH=tm5 python3 -m unittest test_m68k_040` — differential against
`qemu-system-m68k -M virt -cpu m68040` (integer ALU/shifts/mul/div/bitfields/full-format EAs/
020+ ops, exception frames, MMU walks/TT/PTEST/access faults, ~5.5k FPU operation/rounding-mode/
conversion/predicate cases, two `m68k-elf-gcc -m68040 -O2` C workloads) plus model-only unit
tests. With `M68K_FPSP040_SRC` pointing at Linux's `arch/m68k/fpsp040`, the real Motorola FPSP
is built and run as the guest trap handler: transcendentals/FINT/FMOD/FREM/FSCALE/FGETEXP/
FMOVECR, denormal inputs and packed decimal all go through the trap frames and match QEMU's
native results bit-for-bit (FPSR status bits excepted where noted below).

**Known divergences from QEMU** (model = real 68040 unless stated):
- Integer: odd branch/jump/RTS targets raise address error (vector 3, format $2); QEMU does not
  check. Memory ASx/LSx are decoded from the opcode (QEMU picks arithmetic/logical from EA
  bit 3). PACK/UNPK are implemented (QEMU: address error). Invalid EA encodings raise illegal
  instruction (QEMU: address error). CHK2/CMP2 C flag is computed from the operands (QEMU's
  depends on stale lazy flags). DIVS.L 0x80000000/-1 sets V (QEMU: host-undefined). CHK, CHK2
  and divide-by-zero are post-instruction traps: (An)+/-(An) updates stand (QEMU rolls them back).
- Exceptions: an interrupt sets SR IPL to its level (QEMU ORs it in). RTE of an unknown frame
  format raises format error (vector 14). A vector containing 0 is not dispatched: the run
  returns an `Exit` (as in the 68000 model). Trace is T1 only (no T0 change-of-flow trace).
  Access errors use QEMU's restart model and format-$7 layout (WB3A = fault address, no
  write-back emulation), so earlier stores of a faulting MOVEM/FMOVEM/MOVE16 are redone.
- MMU: U/M bits are written to the page descriptor an indirect descriptor points at (QEMU
  writes the indirect pointer); M is set by the first write even after a read cached the page
  (QEMU's TLB can miss it). `addr_mask` is ignored (32-bit bus). Caches are not modeled.
- FPU traps: unimplemented instructions (FINT/FINTRZ, FMOD/FREM, FSCALE, FGETEXP/FGETMAN,
  transcendentals, FMOVECR, undefined opmodes $00-$3F) raise vector 11 **format $2**, PC = next
  instruction, address = EA, FPIAR = instruction, then FSAVE returns a $41/$30 UNIMP frame
  (CMDREG1B, STAG/DTAG, ETEMP, FPTEMP, U flag) — this matches what the FPSP expects (UNIMP_VEC
  $202C); QEMU executes these instructions natively. Extended denormal/unnormal and single/
  double denormal inputs, and packed decimal in/out, raise vector 55 (format $0, PC = next
  instruction; format $3 with the destination EA for FMOVE out) with a $41/$60 BUSY frame;
  FRESTORE of the frame the FPSP prepared completes the instruction. QEMU computes denormals
  natively, reads unnormals as if the integer bit were set, and raises vector 55 for packed
  without a usable frame.
- FSAVE writes IDLE ($41000000) unless an FP trap left an UNIMP/BUSY frame (QEMU: always IDLE);
  FRESTORE of a NULL frame resets the FPU, (An)+ advances by the frame size and a bad frame
  raises format error (QEMU reads and ignores 4 bytes).
- FPSR: the exception byte is maintained per instruction and the accrued byte follows the 68881
  rules (QEMU never sets bits 15-8). FCMP does not set IOP for quiet NaNs (QEMU uses a
  signalling compare). BSUN sets its status bits and, if enabled, raises vector 48 (format $0);
  other enabled arithmetic exceptions are not taken (status only, same as QEMU).
- FMOVE out leaves the condition codes alone (QEMU sets them like FTST); .B/.W to Dn write only
  the low byte/word and out-of-range/NaN/Inf integer results saturate with OPERR (QEMU truncates
  an int32 conversion and writes all of Dn). FMOVE `<ea>`,FPn rounds to the FPCR precision
  (QEMU copies unrounded). FMOVEM of several control registers uses the FPCR, FPSR, FPIAR memory
  order and single-register predecrement stores the named register (QEMU reverses the order and
  stores FPIAR). FPIAR holds the address of the last FP arithmetic/conditional instruction
  (QEMU: always 0). FDBcc is implemented (QEMU lacks it). Reserved FPCR/FPSR bits read as 0.
- Extended results in [2^-16383, 2^-16382) are exponent-0 normals without UNFL (QEMU flags
  UNFL); tiny results of FSxxx/FDxxx/FSGLMUL/FSGLDIV use 68881 denormal scaling (QEMU applies
  x87 scaling, off by a factor of two). As in QEMU, FSxxx/FDxxx keep the extended exponent
  range, default NaN is $7FFF_FFFFFFFF_FFFFFFFF, infinities have a zero integer bit and two-NaN
  propagation follows QEMU's rule.
- Not modeled: FP arithmetic exception delivery other than BSUN (and therefore the E3/exceptional
  operand paths of the BUSY frame), CACR cache behaviour, ATC size limits.

### What the 68k cores share with RV32, and what they do not

Taken over from the RV32 work on 2026-12-26 (the rules are in `TM5800-REAL-SILICON-QUIRKS.md`):

| Rule | 68040 | 68000 |
|---|---|---|
| no register save in an IRAM vector slot (5.6) | `m68k040_hwtlb.py` | has no TLB handlers |
| 5 molecules instead of a `FENCE` between `MTLR` and `RET` (1.4) | `PackAsm`, `jx_look` issues `MTLR` before its tag check | `jit_lookup` the same |
| no gap between a `d=56` store and an `x=48` load (1.5, 5.7) | scheduler, also over a loop's back edge | uses physical addresses, keeps 3 |
| `sext8` / `sext16` in one operation (5.1), `shladd` for scaled indexes | templates, optimiser, core | emitted code (no scaled indexes), core |
| device polls paced by the TSC (5.7) | already there | already there |

Encodings, constants and `audit_link_gap` (checks `MTLR` on every path of an image) are in `tm5_jit_common.py`; TSC reads and
port access come from `RV32Asm`.

Loads in front of stores work differently here. RV32 lets a load pass a store whose address it does not know, with gated
stores and `ROLLBK` behind it (947e02d7). `ROLLBK` restores `r0..r47` only, and the 68040 JIT keeps D6, D7 and A0-A7 in
`r48..r57`. The 68k optimisers therefore prove at translation time that the bytes differ, and need no rollback:

| | 68040 (`m68k040_jit_opt.py`) | 68000 (`m68k_jit_pack.py`, new) |
|---|---|---|
| copies, constants | yes | copies |
| load of what was just stored or loaded | yes, if base and displacement are the same | no |
| load in front of a store | same base and other bytes | no: accesses stay in order |
| results and flags nobody reads | dropped; the exits' stubs make what they need | scratch results dropped; flags by the translator, if the next instruction sets them all |
| scheduling | over the whole block, also past side exits | from branch to branch |
| loop unrolling | up to 8 copies, 48 instructions | no |
| following calls and jumps | yes, code of up to 3 other pages in a block | no |

Unrolling and following apply to the second stage of the 68040 translator only (see below).

**Blocks with code of other pages (68040).** Where a block enters another page, a guard compares the key of the current
mapping. After any change (PFLUSH, supervisor/user, a store into translated code) `jx_xpg` checks the pages once and renews the
guards, or drops the block. `test_random_code_page_changes` changes mappings and code under such blocks.

**Early events (68040).** A block runs only if the countdown to the next event covers all its instructions. Longer blocks left
more of the countdown to the interpreter, which cost more than they gained. If the platform keeps time by the TSC, the
event now comes early instead (`OFF4_EARLY`). With the deterministic clock nothing changed.

**Two stages (68040).** Translating costs about 10,000 cycles per 68k instruction on the VAIO. The long blocks alone raised every
benchmark but made System 7 start 45 % slower: it spent 8.2 s in the translator instead of 2.0 s, mostly on code that
runs a few times. So the first stage takes at most 48 instructions, straight on. An event that comes due at the head of such a
block is a sample of where the time goes (`J_HEAT`). After 32 samples the block is translated again with everything above, and the
old head jumps to the new block. Code is interpreted 32 times before the first stage. RV32 has two tiers for the same reason.

**A register that kept its value.** `movem.l ...,-(sp)`, a store, then `movem.l (sp)+,...` ends with A7 = the value it had. The
optimiser found that the copy to A7 changed nothing and dropped it, but A7 had been given another name for its value in between, and
later uses read that one. System 7 stopped with a bomb; no benchmark and no random program had shown it. `prog_extend`,
`prog_sched_faults` and the 68000's random programs now contain such frames.

**Where the time goes in a System 7 start.** Molecules in the emulator (no cache misses, no waits for devices), 142 M instructions:

| Part of the start | in translated code | the largest other parts |
|---|---:|---|
| first 40 M instructions | 13 % | memory helpers 27 % (the ROM's memory test), device accesses |
| next 50 M | 24 % | conversion of screen pixels |
| last 52 M, from disk | 6 % | the SCSI chip's model 15 %, byte by byte |

Three things came of this (68040, `vaio_quadra_boot.py`); the dialog came after 12.5 s instead of 15.5 to 15.75 s
(11.0 s with the three changes further down):

- *Fewer instructions for the interpreter.* A-line traps, `RTE` and bit fields (except `BFFFO`) are translated. An instruction
  that is not translated no longer keeps the interpreter running after it, which also made Mandelbrot 1.57 times as fast.
  The translation table has 4 ways, so that blocks do not evict each other before they are hot enough to be translated.
- *Device addresses in the soft TLB.* Entries for `$5xxxxxxx` have a bit in their tag that only the miss path looks at
  (`TLB_DEV_R`, `TLB_DEV_W`), so memory accesses cost nothing extra and a device access needs no table walk.
- *The disk.* `MOVE.L (An),(Am)+` and the reverse on the SCSI chip's pseudo-DMA port are copied as a run (`emit_jit_copy_run`),
  four bytes at a time (`_emit_pdma_fast`). A read command of the VAIO's disk takes about 0.2 ms however long it is, so up to 16 sectors
  are read at once (`ide_read_run`): 1958 commands up to the dialog instead of 7152. Reading ahead of what the Mac asked for
  did not clearly help and was left out.

A change of the palette now redraws only the pixels whose colour changed.

**Variables beside code.** Mac OS and its programs keep variables between their routines. A store within 128 bytes of translated
code used to drop all translations of the page, and after 32 times the page was interpreted until the code cache was emptied. In a
session of 7 steps (desktop, folders, SimpleText, typing), none of the logged stores had hit an instruction. A map now has one bit for each
translated halfword (`J_FINE`, 1024 pages); the 128-byte masks are the quick test before it. An instruction that stores do change
(System 7 patches the targets of `JMP`s) stays with the interpreter after the fourth time, the code around it does not. While typing,
0.4 M instructions are interpreted instead of 2.9 M.

**Emptying the code cache.** The part for side exits was full first. It has 1.4 MB more now (`J_COLD2`), and code is no longer thrown away
for the stores above: 1 flush in that session instead of 8. A flush also starts the page generations at 0 again. `jd_compile` had
kept the number from before `jit_compile`, which may flush: such a block was entered with the old number and became valid again
when its page got there, with code that might have changed since. `test_small_code_cache` has a cache that is emptied all the time.

**Read-modify-write.** `ADDQ #1,(A0)` and the like called three routines (find the page, load, store), 17 M times in a start of System 7. Now
load and store are inline through the hardware TLB like any other. The new value is computed on its own and stored before the flags
and address registers change, so a refused store leaves the instruction undone. If nobody reads the flags, the
optimiser drops the second computation.

**When the optimiser starts again.** If it runs out of scratch registers, it does the block once more and reuses values over shorter distances.
What it knows about a register carries a time stamp; the time must only go forward, or knowledge from an earlier block counts again.
A failure in the second pass saved the time from a register that is a buffer address by then. Before read-modify-write was inline this
hardly ever happened (0 of 24,500 blocks of a session). With it, D7 got an address instead of A6's value, the edges of windows had wrong pixels,
and System 7 froze at the first folder in five of six sessions on the VAIO. All tests and 600 seeds of a new fuzzer had passed: they never made
the optimiser start again. `test_read_modify_write` uses a dozen addresses and then all of them again; with the old mistake
34 of 60 seeds fail. `JOA` in the `M68K:JIT` line counts the restarts. What found the block: pictures of the same scripted session
from two builds, compared pixel by pixel.

**Where new code goes in the translator.** The translators of the line-E instructions fall through into each other. The one for bit fields first
stood in the middle of the register shifts; a shift by a `MOVEQ` count in D4 to D7 became a bit field (in D0 to D3 it was only slow). The
benchmark's checksums found it, the test of constant shifts did not, because it counted in D2 only. It now uses D2, D4 and D5.

Judge changes by software like this, not by the benchmarks alone. The seven kernels hardly show the cost of translating, of devices or
of the screen. In them, a 68k instruction costs 1.4 to 2.4 times what an RV32 instruction does (Sieve: 0.6 times), while the
number of instructions is about the same except in CoreMark (1.7 times as many) and Sieve (2.2 times).

Results on the VAIO: `results/vaio-m68k-jit-bench-20261226.md`.

### Programmer's switch, crash report, end of a run on the VAIO

| Keys | Effect |
|---|---|
| Ctrl+Alt+F11 | interrupt: one level 7 autovector, also with all interrupts masked or in STOP (MacsBug or the ROM's debugger) |
| Ctrl+Alt+F12 | the report below, then a power cycle back to the network loader |
| camera capture button, pressed and released | as Ctrl+Alt+F11 |
| camera capture button, held for 3 seconds | as Ctrl+Alt+F12 |

Both button actions were confirmed on the VAIO on 2026-12-24.
The keys also work on a USB keyboard. All of them need the core to poll (every 25000 instructions), so they do not work if the
native core itself hangs.

`tm5/quadra_stage2_crash.py` ends a run that cannot go on: a trap nobody owns, a 68040 double fault, a disk that has not
answered for 16 seconds (the IDE waits had no limit) or an unexpected
stop puts eight rows of registers on the panel for 40 seconds (its docstring has the layout), then the S4 power cycle of
`rv32_stage2_s4.py` returns to the loader without the BIOS's F1 prompt. Before, each of these was an endless loop behind
the last picture. Shut Down takes the same way out, 2.5 seconds later so that the disk can write its cache. Runs with a
watchdog end 20 seconds before it in the same way; `--no-wdt` runs have no such limit.

The 68000 images (`vaio_m68k_boot.py`) end in the same S4 cycle: 15 seconds after the program has stopped, or 20 seconds before
the watchdog. The deadline is polled when the program reads the timer and at each VBL, so a program that does neither is
still ended by the watchdog.

**Open: 0211 after 68040 runs.** Filmed on 2026-12-26: after a 68040 benchmark the S4 cycle works, but the BIOS then stops at
"0211: Keyboard error", with old and new builds. The watchdog, still running, restarts the machine 20 seconds after
the cycle began, and that start goes through. So do not build a 68040 image with `--no-wdt` for an unattended run. The 68000
images, whose loader starts no USB devices, do not stop there.

**Known crash of the Mac software, not of the core:** Shufflepuck Cafe with Apple Menu Options (the control panel of the
System 7.5.3 disk): start a match, press Esc, then press the mouse button on a menu title. The Mac jumps into the middle of
other code and ends in a double fault with A7 near 0 at interrupt level 2 (report kind 3). `qemu-system-m68k -M q800` does
the same with the same disk ("DOUBLE MMU FAULT", PC 25AF8; our core 25B08), and with Apple Menu Options moved out of the
Control Panels folder it does not. Compare with q800 first when a report shows kind 3.

### USB keyboards and mice on the VAIO

The Mac sees only the ADB keyboard and mouse. The x86 loader (`tm5/vaio_usb_hid.h`) starts both OHCI controllers, walks the
hubs, puts boot-protocol keyboards and mice (at most four) in boot mode and queues their interrupt transfers. The controllers
keep running under Stage-2, where `tm5/quadra_stage2_usb.py` turns finished reports into the bytes a PS/2 device would send.

- A device plugged in, or still booting, after the loader's scan is not seen until the next start.
- Each endpoint has frames of its own in the interrupt table. Chained in one list, the VAIO's M5237 polled only the first one.
- Linux gadgets end a full-size report with an empty packet. It has to be skipped: as a report it would release every key.
- The loader prints the number of keyboards and mice and the first failed USB requests on its blue screen, and starts a
  controller again (three times at most) if a device was there but did not answer.
- qemu-tm5 has no USB; `tm5/test_vaio_usb_hid.py` runs the loader's part in `qemu-system-i386`, and `TestQuadraStage2Usb`
  runs Stage-2's part on prepared memory.

A Raspberry Pi Zero 2 W on the VAIO's hub (`~/dev/pi-usb-wifi-bridge`) is such a keyboard and mouse next to
its network function, so that a test can be driven from the Mac: `vaio-input text:mac key:win+o` (win is Command),
`vaio-input move:20,0 click`, `vaio-input key:ctrl+alt+f12`. It is powered by the VAIO and restarts with each power cycle.


## 8. Public CPU test suites (SingleStepTests/m68000, Musashi)

Neither suite is vendored. Clone each into its own empty directory (shallow), point the
harness at it, and the harness skips cleanly when the variable is unset:

```bash
git clone --depth 1 https://github.com/SingleStepTests/m68000 /tmp/cpu-suites/singlesteptests
git clone --depth 1 https://github.com/kstenerud/Musashi /tmp/cpu-suites/musashi
export M68K_SST_DIR=/tmp/cpu-suites/singlesteptests M68K_MUSASHI_DIR=/tmp/cpu-suites/musashi
export PYTHONPATH=tm5 QEMU_TM5=/path/to/qemu-system-tm5   # native runs only
python3 tm5/m68k_singlestep.py --cpu 68000|68040 [-j 8] [--only ABCD,CHK] [-v]  # M68K_SST_STRICT=1: no categories
python3 tm5/m68k_singlestep_native.py --cpu 68000|68040 --per-file 60 --batch 900
# through the JIT (both native suites): M68K_JIT=1 for the 68000, M68K040_JIT_THRESH=1 for the 68040
python3 tm5/m68k_musashi.py --cpu 68000|68040 --mode python|batch|native
python3 -m unittest test_m68k_cpu_suites          # from tm5/; M68K_SST_LIMIT=0 runs all 2500/file
```

- `m68k_singlestep.py` runs all 317,500 MAME-generated cases through the Python reference.
  68000: every case matches except two categories: address-error cases where the stacked
  PC/IR and partial EA side effects are microcode timing (31,466), and DIVU/DIVS overflow N
  (silicon N=1; the reference keeps QEMU's N=0 for the four-way differential). 68040 runs
  clear the 68000-ignored index-word bits 10-8 and classify 68000-vs-68040 differences
  (misaligned access legal, format-word frames, MOVE from SR privileged, 020+ MOVEM -(An)/
  UNLK A7/Bcc.B $FF, T0/M bits, line-F, undefined CCR/BCD results); nothing is unclassified.
- `m68k_singlestep_native.py` batches cases (with a capture harness) into one flat-mode
  image per ~900 cases and diffs the native core's per-case records against the Python model
  running the same image. Cases the platform cannot host are skipped (RAM in the harness or
  outside platform RAM, STOP, 68000 address errors: the native 68000 build does not emulate
  them).
- `m68k_musashi.py` assembles Musashi's `test/mc68000` + `test/mc68040` programs and runs
  them individually (python) or batched behind a driver (batch = model, native = TM5800).

Known divergences found by the suites (left as is; truth unknown or undefined):
- BCD with non-BCD digits: the 68000 reference follows silicon; the 68040 model and both native
  cores do not (undefined per the PRM). Musashi's abcd/sbcd/nbcd tests encode Musashi's own
  non-BCD results, which disagree with MAME's data.
- Native 68000 build: CHK leaves Z/V/C unchanged (silicon: N iff Dn<0, Z iff Dn=0, V=C=0);
  no address-error emulation; accepts some invalid EA modes (e.g. `EORI.B #,An`, `CMPI #,(d16,PC)`).
- Native 68040 core vs model: odd change-of-flow targets complete the branch (push/pop/
  decrement, RTE restores SR) and stack the odd target as PC (MAME/Musashi style); the model
  rolls back and stacks the branch (QEMU style). UNLK A7 loads A7 (68000 style; model/QEMU:
  old A7 + 4). Reserved full-format index word I/IS=100 is memory-indirect natively (Musashi)
  and plain indexed in the model.
- Musashi tests not passed by the reference: `move` (uses 020+ `CMPI #,(d16,PC)` in 68000
  mode), `chk2`/`cmp2` (unsized operands assemble as .W; byte quirk the test author doubts),
  `interrupt` (throwaway frame: Musashi stacks the old SR, the model/QEMU the new SR).
