# crusoe-tm5

Reverse engineering, native QEMU system emulation, CMS modding, and a native **RISC-V (RV32GC + Sv32)** Code Morphing Software (CMS) frontend for the **Transmeta Crusoe TM5800** (targeted on a Sony VAIO PCG-C1MSX running CMS 4.3.0#7).

## What’s in this repo

- **`qemu/`** (submodule → [`fairfieldt/qemu-tm5`](https://github.com/fairfieldt/qemu-tm5), branch `tm5-11.1`): QEMU 11.1.0 fork adding the native `tm5-softmmu` target (`qemu-system-tm5`), the `vaio-c1msx` machine (TM5800 northbridge/SDRAM/flash banking, ALi M1533/M5229, EC, VGA, PS/2, COM1, RTC, full `VMState` migration snapshots), and the `tm5-test` unit-test board.
- **`tm5/`**: Native TM5800 VLIW Python ISA model, flash/capsule inspection tools, Stage-1 CMS Mod Loader, and Stage-2 native TM5800 VLIW RV32GC + Sv32 CMS:
  - `tm5.py`, `tm5_boot.py`, `tm5_sony.py` — native VLIW decoder, reference executor, and Sony flash boot probes.
  - `cms_extract_isa.py` — extracts Transmeta's embedded 249-opcode VLIW disassembler/encoder tables (`0x1819f4..0x182c00`) and special register/condition tables from CMS 4.3.0#7 into CSV (`docs/TM5-cms-embedded-isa.csv`), cross-referenced against `docs/TM5-opcodes.csv`.
  - `cms_flash_inspect.py`, `cms_flash_plan.py`, `cms_make_candidate.py`, `cru_inspect.py` — 2 MiB flash bank layout, recovery isolation, and `.cru` capsule inspection.
  - `cms_mod_loader.py` + `test_cms_mod_loader.py` — **Stage-1 CMS Mod Loader** (patches only 2 branches + 1,208 bytes in dead `GC_VERIFY` string space; adds `RDMSR 0x8086C0DE` / `WRMSR 0x8086C0DF` dynamic Stage-2 loader with `FLUSHC`).
  - `rv32_stage2_cms.py` + `test_rv32_stage2_cms.py` — **Stage-2 Native TM5800 VLIW RV32GC + Sv32 + OpenSBI v2.0 CMS** (`19,672` bytes / `2,459` bundles) that boots both **RV32 Dross** and **RV32 Linux 6.12.20 + BusyBox** 100% natively on `qemu-system-tm5` from cold reset (`0x03FF0000`) with zero host Python in the execution loop.
  - `rv32_cms.py`, `rv32_frontend.py`, `rv32_tm5.py` — reference + TM5-lowering RV32GC/Sv32 development harness.
- **`runners/`**: QEMU build script (`build-qemu.sh`), 31-case differential suite (`compare.py`), and cold-reset OS boot runners (`boot_tm5.py`, `boot_sony.py`, `boot_linux.py`, `boot_dross.py`, `boot_winxp.py`).
- **`docs/`**: TM5800 ISA reference (`TM5-instruction-set.pdf`, `TM5-opcodes.csv`, and CMS-extracted `TM5-cms-embedded-isa.csv`), detailed reverse-engineering notes (`CMS-FRONTEND.md`, `CMS-ARCHAEOLOGY.md`, `CMS.md`, `HARDWARE.md`, `capsule-auth.md`, `sony-recovery.md`, `software-avenues.md`, `upgrade-protocol.md`), and expected ROM SHA-256 manifest (`EVIDENCE-SHA256SUMS.txt`).
- **`results/`**: Verified boot logs and screenshots (no proprietary ROMs or OS media).

## Milestones verified from pure cold reset (`0x03FF0000`)

| Target | Mode | Result |
|---|---|---|
| Sony VAIO PhoenixBIOS POST | Stock CMS 4.3.0#7 on `qemu-system-tm5` | Bit-exact strict differential match against `qemu-system-i386` |
| **Linux 6.12.20 (`i586`) + BusyBox 1.37.0** | Stock CMS 4.3.0#7 (interpreter + JIT) | Cold reset → `/bin/sh` prompt in 110.3 s |
| **Dross (`i586`)** | Stock CMS 4.3.0#7 (interpreter + JIT) | Cold reset → `selftest` **129/129 passed, 0 failed** (`results/dross-i586-selftest-129-tm5.log`) |
| **Windows XP Pro SP1** | Stock CMS 4.3.0#7 (interpreter + JIT) | Text-mode Phase 1 complete; GUI-mode Phase 2 past `Preparing installation` into `Installing Windows` (in progress) |
| **RV32 Dross (`rv32-check`)** | Stage-1 Mod Loader → Stage-2 Native TM5 RV32 CMS | Cold reset → `init: all checks passed` in **13.87 s** after MBR (zero host Python) |
| **RV32 Linux 6.12.20 + BusyBox 1.37.0** | Stage-1 Mod Loader → Stage-2 Native TM5 RV32 CMS | Cold reset → `SBI v2.0`, `16550A ttyS0`, `sv32`, `busybox sh` in **45.7 s** after MBR (zero host Python) |

## Quick start

```sh
git clone --recurse-submodules https://github.com/fairfieldt/crusoe-tm5.git
cd crusoe-tm5

# 1. Build qemu-system-tm5 and qemu-system-i386 from the qemu/ submodule
./runners/build-qemu.sh

# 2. Run unit tests (tests that need ROM dumps auto-skip unless VAIO_CMS_EVIDENCE is set)
python3 -B -m unittest discover -s tm5 -p 'test_*.py'

# 3. Run the 31-case TM5 differential suite against qemu-system-tm5
python3 -B runners/compare.py qemu/build/qemu-system-tm5
```

### Proprietary firmware dumps (not included)

This repository contains **zero proprietary Sony/Phoenix/Transmeta ROM dumps or OS media**. To run cold-reset CMS boot tests, place your own captured Sony VAIO PCG-C1MSX flash bank dumps matching `docs/EVIDENCE-SHA256SUMS.txt` into `./evidence/` (or set `VAIO_CMS_EVIDENCE=/path/to/evidence`).
