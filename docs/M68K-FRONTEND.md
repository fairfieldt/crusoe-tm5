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

## 5. Limitations & Future Work

- **Emulator scope only**: Currently implements the Tier-1 offline/daemon translator (`tm5.py` + `qemu-system-tm5 -M tm5-test`), analogous to `rv32_frontend.py` + `rv32_tm5.py`. No Stage-2 in-CMS (`vaio-c1msx`) native interpreter/JIT or physical VAIO hardware code is included yet.
- **Unmodeled 68000 instructions**: `MOVEP` (peripheral byte-striped move) is not implemented; `ABCD`/`SBCD` are implemented in `Reference` (falling back via single-step) and `NBCD` is omitted; hardware trace mode (`SR.T=1` single-step trap) and external asynchronous IRQ lines (IPL 1–7) are not modeled.
- **Native code density / optimization**: Current lowering emits 64-bit 1-ALU-per-bundle molecules with eager `SR` materialization (~22–31 native bundles per guest instruction on average loops). A Stage-2 VLIW JIT can cut this dramatically via 4-wide VLIW packing, dead-flag elimination, native `ld8_phys`/`ld16_phys` in Sony/VAIO mode, and direct block chaining.
- **Original Macintosh system peripherals**: Running an actual Macintosh 128K/512K/Plus ROM requires adding a `MacBus` peripheral layer (6522 VIA, 8530 SCC, IWM floppy, 512×342 1-bit framebuffer, ROM/RAM overlay toggle at reset) on top of this CPU frontend.

---

## 6. Reproducible Commands

```bash
# 1. Run full differential test suite (Reference + tm5.py + qemu-system-tm5 + qemu-system-m68k)
PYTHONPATH=tm5 python3 -m unittest -v test_tm5_m68k

# 2. Run any built-in Motorola 68000 guest program on Python tm5.CPU
PYTHONPATH=tm5 python3 tm5/m68k_tm5.py --demo fib
PYTHONPATH=tm5 python3 tm5/m68k_tm5.py --demo mac-linea

# 3. Run the same program natively on qemu-system-tm5 (Transmeta Crusoe emulator)
PYTHONPATH=tm5 python3 tm5/m68k_tm5.py --demo fib --qemu-tm5 /path/to/qemu-system-tm5
PYTHONPATH=tm5 python3 tm5/m68k_tm5.py --demo mac-linea --qemu-tm5 /path/to/qemu-system-tm5
```
