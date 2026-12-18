#!/usr/bin/env python3
"""RISC-V RV32GC+Sv32 Architectural Compliance & Stress Acceptance Gate for Crusoe TM5800.

Automated merge gate for Stage-2 RV32GC+Sv32 (`rv32_stage2_cms.py`, `rv32_fp_soft.py`,
`rv32_jit_vliw.py`) and all JIT optimization branches.

Modes:
  --fast   (~25-45s) PR / branch merge gate:
             * Static real-silicon TM5800 audit on STAGE2, STAGE2_JIT, STAGE2_JIT_PCI
             * ALL 88 official riscv-tests in bare S-mode (-p-):
                 rv32ui (43), rv32um (8), rv32ua (10), rv32uc (1),
                 rv32uf (11), rv32ud (10), rv32si (5)
             * 14 curated Sv32 2-level paged U-mode (-v-) official riscv-tests
               covering every extension (I/M/A/C/F/D + fence.i + lrsc + rvc)
             * 3 custom S-mode/Sv32/sstatus.FS/JIT-edge torture tests
             * Every test executed in BOTH interpreter (enable_jit=False) AND JIT
               (enable_jit=True) under Stage2TestCPU(enforce_silicon=True) enforcing
               ALL 9 real-silicon TM5800 rules + static audit of emitted JIT cache
               + bit-exact x0..x31 / f0..f31 / fcsr equivalence!
             * Cross-compile verification of tools/rv32_linux_stress.c (rv32gc + x86)

  --full   (~2-5 min) Pre-release / pre-silicon thorough gate:
             * Everything in --fast, PLUS:
             * ALL 83 Sv32 paged U-mode (-v-) official riscv-tests (174 total tests,
               348 Stage2TestCPU runs with Rules 1-9 enforced)
             * Existing deep unit/oracle suites:
                 test_vaio_real_silicon_audit.py
                 test_rv32_jit_vliw.py
                 test_rv32_fp_soft.py
             * Host execution check of tools/rv32_linux_stress.c (--quick)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import multiprocessing
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

TM5_DIR = Path(__file__).resolve().parent
REPO_ROOT = TM5_DIR.parent
sys.path.insert(0, str(TM5_DIR))

import rv32_jit_vliw as jit  # noqa: E402
import rv32_stage2_cms as s2  # noqa: E402
import test_rv32_jit_vliw as jt  # noqa: E402
import test_vaio_real_silicon_audit as audit  # noqa: E402
import tm5  # noqa: E402

# Pinned upstream riscv-software-src/riscv-tests revision (reproducible, never committed)
RISCV_TESTS_URL = "https://github.com/riscv-software-src/riscv-tests.git"
RISCV_TESTS_COMMIT = "61d7d4863db26c864aeeb84c8381b614b762085e"

ENV_DIR = TM5_DIR / "rv32_test_env"
CUSTOM_DIR = ENV_DIR / "custom"
DEFAULT_RISCV_TESTS_SRC = Path(
    os.environ.get("RISCV_TESTS_SRC", str(REPO_ROOT / "build" / "riscv-tests-src"))
)
DEFAULT_ELF_DIR = REPO_ROOT / "build" / "rv32-tests"
STRESS_SRC = REPO_ROOT / "tools" / "rv32_linux_stress.c"

# Official Makefrag test lists (100% of RV32GC + S-mode suites; rv32ud/move is
# omitted upstream in rv32ud/Makefrag because it uses RV64-only fmv.d.x/fmv.x.d;
# rv32si/dirty uses M-mode MPRV/mret and is replaced by custom-sv32_mmu).
OFFICIAL_SUITES: dict[str, list[str]] = {
    "rv32ui": [
        "simple",
        "add", "addi", "and", "andi", "auipc",
        "beq", "bge", "bgeu", "blt", "bltu", "bne",
        "fence", "fence_i",
        "jal", "jalr",
        "lb", "lbu", "lh", "lhu", "lw", "ld_st",
        "lui", "ma_data",
        "or", "ori",
        "sb", "sh", "sw", "st_ld",
        "sll", "slli", "slt", "slti", "sltiu", "sltu",
        "sra", "srai", "srl", "srli",
        "sub", "xor", "xori",
    ],
    "rv32um": [
        "mul", "mulh", "mulhsu", "mulhu",
        "div", "divu", "rem", "remu",
    ],
    "rv32ua": [
        "amoadd_w", "amoand_w", "amomax_w", "amomaxu_w",
        "amomin_w", "amominu_w", "amoor_w", "amoswap_w", "amoxor_w",
        "lrsc",
    ],
    "rv32uc": ["rvc"],
    "rv32uf": [
        "fadd", "fclass", "fcmp", "fcvt", "fcvt_w",
        "fdiv", "fmadd", "fmin", "ldst", "move", "recoding",
    ],
    "rv32ud": [
        "fadd", "fclass", "fcmp", "fcvt", "fcvt_w",
        "fdiv", "fmadd", "fmin", "ldst", "recoding",
    ],
    "rv32si": ["csr", "ma_fetch", "sbreak", "scall", "wfi"],
}

FAST_V_TESTS: list[tuple[str, str]] = [
    ("rv32ui", "add"),
    ("rv32ui", "fence_i"),
    ("rv32ui", "lw"),
    ("rv32ui", "sw"),
    ("rv32ui", "jalr"),
    ("rv32um", "mul"),
    ("rv32um", "div"),
    ("rv32ua", "lrsc"),
    ("rv32ua", "amoadd_w"),
    ("rv32uc", "rvc"),
    ("rv32uf", "fadd"),
    ("rv32uf", "ldst"),
    ("rv32ud", "fadd"),
    ("rv32ud", "fmadd"),
]

CUSTOM_TESTS: list[tuple[str, bool]] = [
    # (stem, enforce_bit_exact_final_xregs)
    ("sstatus_fs", True),
    ("sv32_mmu", True),
    # rv32gc_jit_edge spins until a timer IRQ fires (loop iteration count depends on
    # JIT block-boundary IRQ cadence), while validating every architectural invariant internally.
    ("rv32gc_jit_edge", False),
]


@dataclass
class TestSpec:
    test_id: str
    suite: str
    mode: str  # "p", "v", or "custom"
    src_path: Path
    elf_path: Path
    include_dir: Path
    ld_script: Path
    extra_defs: tuple[str, ...]
    exact_xregs: bool = True


@dataclass
class EngineResult:
    ok: bool
    detail: str
    bundles: int
    jit_blocks: int = 0
    jit_bundles: int = 0
    jit_code_bytes: int = 0


@dataclass
class TestResult:
    test_id: str
    suite: str
    mode: str
    passed: bool
    elapsed_sec: float
    interp: EngineResult | None
    jit: EngineResult | None
    equiv_err: str = ""


# =============================================================================
# 1. Upstream riscv-tests Fetching & On-Demand ELF Compilation
# =============================================================================

def ensure_riscv_tests(src_dir: Path) -> Path:
    """Ensure pinned upstream riscv-tests sources exist in `src_dir` (gitignored)."""
    sentinel = src_dir / "isa" / "rv32ui" / "add.S"
    macros = src_dir / "isa" / "macros" / "scalar" / "test_macros.h"
    if sentinel.exists() and macros.exists():
        return src_dir

    src_dir.parent.mkdir(parents=True, exist_ok=True)
    if src_dir.exists():
        shutil.rmtree(src_dir)

    print(f"[fetch] Fetching pinned riscv-tests ({RISCV_TESTS_COMMIT[:12]}) -> {src_dir} ...")
    subprocess.run(["git", "init", "-q", str(src_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(src_dir), "remote", "add", "origin", RISCV_TESTS_URL],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(src_dir), "fetch", "--depth", "1", "origin", RISCV_TESTS_COMMIT],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(src_dir), "checkout", "-q", "FETCH_HEAD"],
        check=True,
    )
    if not sentinel.exists():
        raise RuntimeError(f"riscv-tests fetch succeeded but {sentinel} is missing")
    return src_dir


def build_test_plan(
    *,
    full: bool,
    src_dir: Path,
    elf_dir: Path,
    suites_filter: set[str] | None = None,
    name_filter: str | None = None,
) -> list[TestSpec]:
    isa_dir = src_dir / "isa"
    specs: list[TestSpec] = []

    # 1. All official -p- (bare S-mode) tests
    for suite, names in OFFICIAL_SUITES.items():
        for name in names:
            tid = f"{suite}-p-{name}"
            extra = ("-DRVTEST_EMULATE_MISALIGNED",) if name == "ma_data" else ()
            specs.append(
                TestSpec(
                    test_id=tid,
                    suite=suite,
                    mode="p",
                    src_path=isa_dir / suite / f"{name}.S",
                    elf_path=elf_dir / f"{tid}.elf",
                    include_dir=isa_dir / suite,
                    ld_script=ENV_DIR / "link_p.ld",
                    extra_defs=extra,
                    exact_xregs=True,
                )
            )

    # 2. Official -v- (Sv32 2-level 4 KiB paged U-mode) tests
    if full:
        v_list = [
            (suite, name)
            for suite, names in OFFICIAL_SUITES.items()
            if suite != "rv32si"
            for name in names
        ]
    else:
        v_list = list(FAST_V_TESTS)

    for suite, name in v_list:
        tid = f"{suite}-v-{name}"
        extra = ["-DRVTEST_SV32_V"]
        if name == "ma_data":
            extra.append("-DRVTEST_EMULATE_MISALIGNED")
        specs.append(
            TestSpec(
                test_id=tid,
                suite=f"{suite}-v",
                mode="v",
                src_path=isa_dir / suite / f"{name}.S",
                elf_path=elf_dir / f"{tid}.elf",
                include_dir=isa_dir / suite,
                ld_script=ENV_DIR / "link_v.ld",
                extra_defs=tuple(extra),
                exact_xregs=True,
            )
        )

    # 3. Custom S-mode / Sv32 / sstatus.FS / JIT-edge torture tests
    for stem, exact_xregs in CUSTOM_TESTS:
        tid = f"custom-{stem}"
        specs.append(
            TestSpec(
                test_id=tid,
                suite="custom",
                mode="custom",
                src_path=CUSTOM_DIR / f"{stem}.S",
                elf_path=elf_dir / f"{tid}.elf",
                include_dir=CUSTOM_DIR,
                ld_script=ENV_DIR / "link_p.ld",
                extra_defs=(),
                exact_xregs=exact_xregs,
            )
        )

    if suites_filter:
        specs = [
            sp for sp in specs
            if sp.suite in suites_filter or sp.suite.removesuffix("-v") in suites_filter
        ]
    if name_filter:
        specs = [
            sp for sp in specs
            if fnmatch.fnmatch(sp.test_id, f"*{name_filter}*")
        ]
    return specs


def _env_max_mtime(src_dir: Path) -> float:
    deps = [
        ENV_DIR / "riscv_test.h",
        ENV_DIR / "encoding.h",
        ENV_DIR / "link_p.ld",
        ENV_DIR / "link_v.ld",
        src_dir / "isa" / "macros" / "scalar" / "test_macros.h",
    ]
    return max(p.stat().st_mtime for p in deps if p.exists())


def compile_tests(
    specs: list[TestSpec],
    *,
    src_dir: Path,
    rebuild: bool = False,
    jobs: int = 8,
) -> tuple[int, float]:
    """Compile all missing or stale test ELFs via `zig cc` in parallel."""
    zig = shutil.which("zig")
    if not zig:
        raise RuntimeError("`zig` compiler not found in PATH (required for RV32GC ELF assembly)")

    macros_dir = src_dir / "isa" / "macros" / "scalar"
    env_mtime = _env_max_mtime(src_dir)

    to_build: list[TestSpec] = []
    for sp in specs:
        sp.elf_path.parent.mkdir(parents=True, exist_ok=True)
        if not rebuild and sp.elf_path.exists():
            elf_mt = sp.elf_path.stat().st_mtime
            if elf_mt >= env_mtime and elf_mt >= sp.src_path.stat().st_mtime:
                continue
        to_build.append(sp)

    if not to_build:
        return 0, 0.0

    t0 = time.monotonic()

    def _compile_one(sp: TestSpec) -> tuple[str, int, str]:
        cmd = [
            zig, "cc",
            "-target", "riscv32-freestanding-none",
            "-mcpu=generic_rv32+m+a+f+d+c+zicsr+zifencei",
            "-mabi=ilp32d",
            "-nostdlib", "-static",
            "-fno-PIC", "-mno-relax",
            f"-I{ENV_DIR}",
            f"-I{macros_dir}",
            f"-I{sp.include_dir}",
            f"-T{sp.ld_script}",
            *sp.extra_defs,
            str(sp.src_path),
            "-o", str(sp.elf_path),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return sp.test_id, r.returncode, r.stderr

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        results = list(ex.map(_compile_one, to_build))

    fails = [(tid, err) for tid, rc, err in results if rc != 0]
    if fails:
        msg = "\n".join(f"  {tid}: {err[:400]}" for tid, err in fails[:10])
        raise RuntimeError(f"Failed to compile {len(fails)}/{len(to_build)} RV32 test ELFs:\n{msg}")

    return len(to_build), time.monotonic() - t0


# =============================================================================
# 2. Execution Engine (Interpreter + JIT under Stage2TestCPU Rules 1-9)
# =============================================================================

_WORKER_INTERP_BIN: bytes | None = None
_WORKER_JIT_BIN: bytes | None = None


def _load_elf32(elf_bytes: bytes) -> tuple[int, bytearray]:
    if len(elf_bytes) < 52 or elf_bytes[:6] != b"\x7fELF\x01\x01":
        raise ValueError("Expected little-endian ELF32")
    e_entry, e_phoff = struct.unpack_from("<II", elf_bytes, 24)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf_bytes, 42)
    ram = bytearray(0x05400000)
    for i in range(e_phnum):
        p_type, p_off, _p_va, p_pa, p_filesz, p_memsz, _p_flags, _p_align = struct.unpack_from(
            "<8I", elf_bytes, e_phoff + i * e_phentsize
        )
        if p_type == 1 and p_memsz > 0:
            goff = (p_pa - s2.RV_RAM_OFF) & 0xFFFFFFFF
            if p_filesz:
                ram[goff : goff + p_filesz] = elf_bytes[p_off : p_off + p_filesz]
    return e_entry, ram


def _read_fp_state(cpu: jt.Stage2TestCPU) -> tuple[tuple[int, ...], int]:
    raw_f = cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + s2.OFF_F_BASE, 256)
    fregs = struct.unpack("<32Q", raw_f)
    fcsr = struct.unpack("<I", cpu.mem.read(tm5.RAM, s2.STAGE2_STATE_BASE + s2.OFF_FCSR, 4))[0]
    return fregs, fcsr


def _run_one_engine(
    elf_bytes: bytes,
    stage2_bin: bytes,
    *,
    is_jit: bool,
    budget: int,
) -> tuple[EngineResult, list[int] | None, tuple[int, ...] | None, int | None, bytes, list]:
    entry, ram = _load_elf32(elf_bytes)
    cpu = jt.Stage2TestCPU(stage2_bin, ram, entry, enforce_silicon=True)
    try:
        steps = cpu.run_until_halt(budget=budget)
        rx = cpu.read_rv_xregs(is_jit=is_jit)
        fregs, fcsr = _read_fp_state(cpu)
        gp, a0, a1, a2 = rx[3], rx[10], rx[11], rx[12]
        ok = (gp == 1 and a0 == 0)

        jit_blocks = 0
        jit_bundles = 0
        jit_code_bytes = 0
        if is_jit:
            st = cpu.read_jit_stats()
            jit_blocks = st["blocks"]
            jit_bundles = st["jit_bundles"]
            jit_code_bytes = max(0, st["cursor"] - jit.JIT_CODE_BASE)
            if jit_code_bytes > 0:
                emitted = cpu.mem.read(tm5.RAM, jit.JIT_CODE_BASE, jit_code_bytes)
                audit.audit_tm5_blob("JIT_EMITTED_CACHE", emitted, allow_vga_sel=(25,))

        detail = (
            "PASS"
            if ok
            else f"FAIL(testnum={a0}, gp=0x{gp:x}, a1=0x{a1:x}, a2=0x{a2:x})"
        )
        return (
            EngineResult(
                ok=ok,
                detail=detail,
                bundles=steps,
                jit_blocks=jit_blocks,
                jit_bundles=jit_bundles,
                jit_code_bytes=jit_code_bytes,
            ),
            rx,
            fregs,
            fcsr,
            bytes(cpu.serial_out),
            list(cpu.vram_writes),
        )
    except Exception as exc:
        return (
            EngineResult(
                ok=False,
                detail=f"{type(exc).__name__}: {exc}",
                bundles=cpu.steps,
            ),
            None,
            None,
            None,
            b"",
            [],
        )


def _worker_run_test(args: tuple[TestSpec, bool, bool, int]) -> TestResult:
    sp, run_interp, run_jit, budget = args
    global _WORKER_INTERP_BIN, _WORKER_JIT_BIN
    if _WORKER_INTERP_BIN is None or _WORKER_JIT_BIN is None:
        _WORKER_INTERP_BIN, _WORKER_JIT_BIN = jt._get_stage2_binaries()

    t0 = time.monotonic()
    elf_bytes = sp.elf_path.read_bytes()

    i_res = i_rx = i_fr = i_fcsr = i_ser = i_vram = None
    j_res = j_rx = j_fr = j_fcsr = j_ser = j_vram = None

    if run_interp:
        i_res, i_rx, i_fr, i_fcsr, i_ser, i_vram = _run_one_engine(
            elf_bytes, _WORKER_INTERP_BIN, is_jit=False, budget=budget
        )
    if run_jit:
        j_res, j_rx, j_fr, j_fcsr, j_ser, j_vram = _run_one_engine(
            elf_bytes, _WORKER_JIT_BIN, is_jit=True, budget=budget
        )

    equiv_err = ""
    if run_interp and run_jit and i_res and j_res and i_res.ok and j_res.ok:
        if sp.exact_xregs and i_rx != j_rx:
            diffs = [
                f"x{k}:i=0x{i_rx[k]:08x},j=0x{j_rx[k]:08x}"
                for k in range(32)
                if i_rx[k] != j_rx[k]
            ]
            equiv_err = "xreg mismatch: " + ", ".join(diffs[:6])
        elif i_fr != j_fr:
            diffs = [
                f"f{k}:i=0x{i_fr[k]:016x},j=0x{j_fr[k]:016x}"
                for k in range(32)
                if i_fr[k] != j_fr[k]
            ]
            equiv_err = "freg mismatch: " + ", ".join(diffs[:6])
        elif i_fcsr != j_fcsr:
            equiv_err = f"fcsr mismatch: interp=0x{i_fcsr:x} jit=0x{j_fcsr:x}"
        elif i_ser != j_ser:
            equiv_err = f"serial mismatch: interp={i_ser!r} jit={j_ser!r}"
        elif i_vram != j_vram:
            equiv_err = "vram write stream mismatch"

    passed = (
        (i_res.ok if run_interp else True)
        and (j_res.ok if run_jit else True)
        and (equiv_err == "")
    )
    return TestResult(
        test_id=sp.test_id,
        suite=sp.suite,
        mode=sp.mode,
        passed=passed,
        elapsed_sec=time.monotonic() - t0,
        interp=i_res,
        jit=j_res,
        equiv_err=equiv_err,
    )


# =============================================================================
# 3. Static Audits, Stress Binary Verification & Companion Suites
# =============================================================================

def run_static_audits() -> tuple[bool, str]:
    """Static TM5800 real-silicon audit on STAGE2, STAGE2_JIT, and STAGE2_JIT_PCI."""
    t0 = time.monotonic()
    try:
        b_interp, _ = s2.build_rv32_stage2(s2.STAGE2_CODE_BASE, vga_text_mirror=False)
        audit.audit_tm5_blob("STAGE2", b_interp, allow_vga_sel=(25,), base=s2.STAGE2_CODE_BASE)

        b_jit, _ = s2.build_rv32_stage2(
            s2.STAGE2_CODE_BASE, i8042_fifo=True, hw_reboot=True, enable_jit=True
        )
        audit.audit_tm5_blob("STAGE2_JIT", b_jit, allow_vga_sel=(25,), base=s2.STAGE2_CODE_BASE)
        if len(b_jit) >= 0x00030000:
            raise AssertionError(f"STAGE2_JIT size {len(b_jit)} exceeds 0x30000 stack limit")

        b_pci, _ = s2.build_rv32_stage2(
            s2.STAGE2_CODE_BASE,
            i8042_fifo=True,
            hw_reboot=True,
            enable_jit=True,
            ram_guest_base=0x00100000,
            ram_size=106 << 20,
            fb_shadow=True,
            fb_shadow_base=0x06B00000,
            fb_shadow_size=0x00300000,
            pci_passthru=True,
        )
        audit.audit_tm5_blob("STAGE2_JIT_PCI", b_pci, allow_vga_sel=(25,), base=s2.STAGE2_CODE_BASE)
        dt = time.monotonic() - t0
        return True, (
            f"PASS ({dt:.2f}s) | STAGE2={len(b_interp)//1024}KiB "
            f"JIT={len(b_jit)//1024}KiB JIT+PCI={len(b_pci)//1024}KiB"
        )
    except Exception as exc:
        return False, f"FAIL: {exc}"


def verify_linux_stress_binary(*, run_host: bool = False) -> tuple[bool, str]:
    """Verify tools/rv32_linux_stress.c compiles cleanly for rv32gc + x86 (and runs on host if full)."""
    if not STRESS_SRC.exists():
        return False, f"FAIL: {STRESS_SRC} not found"
    zig = shutil.which("zig")
    if not zig:
        return False, "FAIL: zig not found"

    out_dir = REPO_ROOT / "build" / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    rv32_out = out_dir / "rv32-linux-stress-rv32"
    x86_out = out_dir / "rv32-linux-stress-x86"

    t0 = time.monotonic()
    cmds = [
        (
            "rv32",
            [
                zig, "cc", "-target", "riscv32-linux-musl",
                "-mcpu=generic_rv32+m+a+f+d+c", "-mabi=ilp32d",
                "-O2", "-Wall", "-Wextra", "-static",
                str(STRESS_SRC), "-o", str(rv32_out), "-lm", "-lpthread",
            ],
        ),
        (
            "x86",
            [
                zig, "cc", "-target", "x86-linux-musl", "-mcpu=i686",
                "-O2", "-Wall", "-Wextra", "-static",
                str(STRESS_SRC), "-o", str(x86_out), "-lm", "-lpthread",
            ],
        ),
    ]
    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return False, f"FAIL ({label} build): {r.stderr[:300]}"

    host_note = ""
    if run_host:
        cc = shutil.which("cc") or shutil.which("clang")
        if cc:
            host_out = out_dir / "rv32-linux-stress-host"
            r = subprocess.run(
                [cc, "-O2", "-Wall", "-Wextra", str(STRESS_SRC), "-o", str(host_out), "-lm", "-lpthread"],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                return False, f"FAIL (host build): {r.stderr[:300]}"
            r2 = subprocess.run([str(host_out), "--quick"], capture_output=True, text=True)
            if r2.returncode != 0:
                return False, f"FAIL (host --quick): {r2.stdout}\n{r2.stderr}"
            host_note = " + host --quick PASS"

    dt = time.monotonic() - t0
    return True, f"PASS ({dt:.2f}s) | rv32={rv32_out.stat().st_size//1024}KiB x86={x86_out.stat().st_size//1024}KiB{host_note}"


def run_companion_unittest(script_name: str) -> tuple[bool, str]:
    t0 = time.monotonic()
    r = subprocess.run(
        [sys.executable, str(TM5_DIR / script_name)],
        capture_output=True,
        text=True,
    )
    dt = time.monotonic() - t0
    if r.returncode == 0:
        # Extract "Ran N tests" line
        summary = next(
            (ln.strip() for ln in reversed(r.stderr.splitlines()) if ln.startswith("Ran ")),
            "OK",
        )
        return True, f"PASS ({dt:.1f}s) | {summary}"
    tail = "\n".join((r.stdout + "\n" + r.stderr).splitlines()[-20:])
    return False, f"FAIL ({dt:.1f}s):\n{tail}"


# =============================================================================
# 4. CLI Entrypoint & Summary Reporting
# =============================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Crusoe TM5800 RV32GC+Sv32 Architectural Compliance & Stress Acceptance Gate"
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--fast", action="store_true",
        help="Fast PR/merge gate (<= 45s): all 88 -p- + 14 -v- + 3 custom + static audit + stress build",
    )
    mode_grp.add_argument(
        "--full", action="store_true",
        help="Full pre-silicon gate (~2-5m): all 88 -p- + all 83 -v- + 3 custom + companion unit suites",
    )
    ap.add_argument("--suite", action="append", help="Restrict to suite(s): rv32ui, rv32um, rv32ua, rv32uc, rv32uf, rv32ud, rv32si, custom")
    ap.add_argument("--filter", help="Substring/glob filter on test_id (e.g. 'fadd', 'lrsc', '-v-')")
    ap.add_argument("--interp-only", action="store_true", help="Run interpreter only")
    ap.add_argument("--jit-only", action="store_true", help="Run JIT only")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4), help="Parallel worker processes")
    ap.add_argument("--budget", type=int, default=8_000_000, help="Per-test TM5 bundle budget")
    ap.add_argument("--rebuild", action="store_true", help="Force recompile all test ELFs")
    ap.add_argument("--skip-stress", action="store_true", help="Skip rv32_linux_stress.c compile check")
    ap.add_argument("--skip-companion", action="store_true", help="In --full mode, skip companion unittest files")
    ap.add_argument("--riscv-tests-src", type=Path, default=DEFAULT_RISCV_TESTS_SRC)
    ap.add_argument("--elf-dir", type=Path, default=DEFAULT_ELF_DIR)
    ap.add_argument("--json", type=Path, help="Write structured JSON report to path")
    args = ap.parse_args(argv)

    full = bool(args.full)
    run_interp = not args.jit_only
    run_jit = not args.interp_only
    if not run_interp and not run_jit:
        ap.error("Cannot set both --interp-only and --jit-only")

    t_start = time.monotonic()
    mode_label = "FULL" if full else "FAST"
    eng_label = "+".join([x for x, on in (("interp", run_interp), ("jit", run_jit)) if on])
    print(f"=== Crusoe TM5800 RV32GC+Sv32 Acceptance Gate [{mode_label} | {eng_label} | Rules 1-9 | jobs={args.jobs}] ===")

    # Step 1: Static real-silicon audits
    audit_ok, audit_msg = run_static_audits()
    print(f"[static-audit]   {audit_msg}")

    # Step 2: Ensure upstream riscv-tests & build plan
    src_dir = ensure_riscv_tests(args.riscv_tests_src)
    suites_filter = set(args.suite) if args.suite else None
    specs = build_test_plan(
        full=full,
        src_dir=src_dir,
        elf_dir=args.elf_dir,
        suites_filter=suites_filter,
        name_filter=args.filter,
    )
    if not specs:
        print("No tests matched the given filters.")
        return 2

    built_n, build_dt = compile_tests(specs, src_dir=src_dir, rebuild=args.rebuild, jobs=args.jobs)
    print(f"[compile]        {len(specs)} ELFs ready ({built_n} compiled in {build_dt:.2f}s)")

    # Pre-build Stage-2 binaries once before forking workers!
    global _WORKER_INTERP_BIN, _WORKER_JIT_BIN
    _WORKER_INTERP_BIN, _WORKER_JIT_BIN = jt._get_stage2_binaries()

    # Step 3: Run all architectural compliance & torture tests in parallel
    t_run = time.monotonic()
    work_items = [(sp, run_interp, run_jit, args.budget) for sp in specs]
    if args.jobs <= 1 or len(work_items) == 1:
        results = [_worker_run_test(w) for w in work_items]
    else:
        mp_ctx = multiprocessing.get_context("fork") if hasattr(os, "fork") else None
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.jobs, len(work_items)),
            mp_context=mp_ctx,
        ) as ex:
            results = list(ex.map(_worker_run_test, work_items))
    run_dt = time.monotonic() - t_run

    # Aggregate per-suite summary
    by_suite: dict[str, list[TestResult]] = {}
    for r in results:
        by_suite.setdefault(r.suite, []).append(r)

    print(f"\n--- Architectural Compliance Summary ({len(results)} tests in {run_dt:.2f}s) ---")
    for suite_name in sorted(by_suite.keys()):
        rs = by_suite[suite_name]
        n_pass = sum(1 for r in rs if r.passed)
        tag = "PASS" if n_pass == len(rs) else "FAIL"
        print(f"  [{tag}] {suite_name:10s}: {n_pass:2d}/{len(rs):2d}")

    failures = [r for r in results if not r.passed]
    if failures:
        print(f"\n--- Failures ({len(failures)}) ---")
        for r in failures:
            parts = []
            if r.interp is not None:
                parts.append(f"interp={r.interp.detail}[{r.interp.bundles}]")
            if r.jit is not None:
                parts.append(f"jit={r.jit.detail}[{r.jit.bundles}]")
            if r.equiv_err:
                parts.append(f"EQUIV={r.equiv_err}")
            print(f"  FAIL {r.test_id:24s}: " + " | ".join(parts))

    # Step 4: Linux stress binary check
    stress_ok = True
    if not args.skip_stress:
        stress_ok, stress_msg = verify_linux_stress_binary(run_host=full)
        print(f"\n[linux-stress]   {stress_msg}")

    # Step 5: Companion unit/oracle test suites (--full only)
    companion_ok = True
    companion_results: dict[str, tuple[bool, str]] = {}
    if full and not args.skip_companion and not args.suite and not args.filter:
        print("\n--- Companion Unit & Oracle Suites (--full) ---")
        for script in (
            "test_vaio_real_silicon_audit.py",
            "test_rv32_jit_vliw.py",
            "test_rv32_fp_soft.py",
        ):
            ok, msg = run_companion_unittest(script)
            companion_results[script] = (ok, msg)
            print(f"  [{script:32s}] {msg}")
            if not ok:
                companion_ok = False

    total_dt = time.monotonic() - t_start
    all_ok = audit_ok and (len(failures) == 0) and stress_ok and companion_ok
    passed_n = len(results) - len(failures)
    verdict = "PASS" if all_ok else "FAIL"
    print(
        f"\n=== ACCEPTANCE GATE {verdict}: {passed_n}/{len(results)} ISA/MMU/JIT tests passed "
        f"(total {total_dt:.2f}s) ==="
    )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": mode_label,
            "engines": eng_label,
            "passed": all_ok,
            "total_sec": round(total_dt, 3),
            "static_audit": {"ok": audit_ok, "detail": audit_msg},
            "linux_stress": {"ok": stress_ok},
            "companion": {k: {"ok": v[0], "detail": v[1]} for k, v in companion_results.items()},
            "tests_passed": passed_n,
            "tests_total": len(results),
            "results": [asdict(r) for r in results],
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
