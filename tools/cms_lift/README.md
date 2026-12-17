# `tools/cms_lift` — TM5800 (P95 VLIW) -> C Lifting & Source-Reconstruction Toolchain

Automated, verifiable clean-room lifter built on top of [`tm5/tm5.py`](../../tm5/tm5.py) and [`docs/TM5-cms-embedded-isa.csv`](../../docs/TM5-cms-embedded-isa.csv) (249 official Transmeta mnemonics) for Sony VAIO PCG-C1MSX Transmeta Crusoe TM5800 CMS 4.3.0#7 (`0x08e000..0x1aa821`) and Boot ROM (`0x046000..0x04d320`).

## Architecture

- [`loader.py`](loader.py): Read-only evidence loader (verifies CMS/Boot ROM SHA-256 via `tm5/cms_flash_inspect.py`) and 249-mnemonic ISA table loader.
- [`isa.py`](isa.py): Complete TM5800 P95 VLIW bundle & atom decoder (64/128-bit forms 0–3, CMIT, 32-bit literals, ALU0/ALU1/FPU/SYS/MMX/LSU/BRU, coupled `SHLD | CATNE20` divide-step pairs, and shared IRAM `%link` delay trampolines `IRAM+0x3e0..0x430`).
- [`cfg.py`](cfg.py): Whole-binary function discovery (direct calls, 2,048-entry interpreter dispatch table, function-pointer tables, prologues), automatic `switch` jump-table recovery (21 dispatch sites), CFG construction, and P95 ABI partition classification.
- [`flatten.py`](flatten.py): Parallel-read SSA hazard capture (snapshots RAW hazards & pre-bundle flags before parallel writes), exposed-latency `NOP | NOP` delay stripping, and dominator/natural-loop structured control-flow recovery (`if/else`, `do-while`, `switch/case`).
- [`codegen.py`](codegen.py) + [`runtime/tm5_runtime.h`](runtime/tm5_runtime.h): Readable, host-compilable C99 code generator.
- [`symbols.py`](symbols.py): 17-subsystem classifier, automated string/landmark symbol recovery, and generator for [`docs/CMS-430-MAP.md`](../../docs/CMS-430-MAP.md) and [`docs/cms-430-map.json`](../../docs/cms-430-map.json).
- [`verify.py`](verify.py): Differential verification harness compiling lifted C subsystems with `cc -O2` and checking outputs bit-for-bit against `tm5/tm5.py`.
- [`cli.py`](cli.py): Command-line entry point.

## Usage

```sh
# Regenerate clean-room subsystem & symbol maps
python3 -B -m tools.cms_lift.cli map

# Run differential verification across 4 reference subsystems vs tm5/tm5.py
python3 -B -m tools.cms_lift.cli verify

# Generate full navigable lifted C workspace under gitignored build/ and compile-check all 17 modules
python3 -B -m tools.cms_lift.cli workspace --out build/cms-430-lifted --compile-check

# Inspect lifted C for a single routine (e.g., sha1_init)
python3 -B -m tools.cms_lift.cli lift-func 0x0ae690

# Run unit + differential test suite
python3 -B -m unittest -v tools/cms_lift/test_cms_lift.py
```

## Clean-Room Policy

Proprietary ROM/CMS binaries and lifted CMS C source files are **never** committed to git (`build/` and `*.bin`/`*.rom` are gitignored). Only the clean-room lifter toolchain, runtime header, tests, and structural maps are committed.
