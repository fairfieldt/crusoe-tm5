#!/usr/bin/env python3
"""End-to-end Transmeta P95 (TM5800) C compiler driver (`p95_cc`).

Pipeline:
  C source (.c)
    -> GNU GCC 3.0.4 p95-transmeta-elf `cc1` (in build/gcc-p95/gcc/cc1)
    -> P95 assembly (.s)
    -> `p95_as.py` (TM5800 VLIW list scheduler, bundler, 16B aligner & assembler)
    -> Raw TM5800 64-bit & 128-bit VLIW machine code + .rodata
    -> Optional `audit_tm5_blob` + `tm5.CPU` execution verification
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CC1 = REPO_ROOT / "build" / "gcc-p95" / "gcc" / "cc1"

from .p95_as import AssembleResult, assemble  # noqa: E402


@dataclass
class CompileResult:
    asm: str
    assembled: AssembleResult
    cc1_cmd: list[str]


def find_cc1(cc1_path: Path | None = None) -> Path:
    p = cc1_path or DEFAULT_CC1
    if not p.exists():
        raise FileNotFoundError(
            f"GCC 3.0.4 p95 cc1 not found at {p}. Build it with: bash tools/p95_cc/build_gcc_p95.sh"
        )
    return p


def compile_c_to_asm(
    c_source: str,
    *,
    opt_level: str = "-O2",
    commit: bool = True,
    preserve_guest: bool = False,
    x86_flags: bool = False,
    iram_trampoline: bool = True,
    include_dirs: list[Path] | None = None,
    extra_flags: list[str] | None = None,
    cc1_path: Path | None = None,
) -> tuple[str, list[str]]:
    """Compile C source string to P95 assembly text using real GCC 3.0.4 p95 cc1."""
    cc1 = find_cc1(cc1_path)
    cmd = [
        str(cc1),
        "-quiet",
        opt_level,
        "-fomit-frame-pointer",
        "-mcommit" if commit else "-mno-commit",
        "-mpreserve-guest" if preserve_guest else "-mno-preserve-guest",
        "-mx86-flags" if x86_flags else "-mno-x86-flags",
        "-miram-trampoline" if iram_trampoline else "-mno-iram-trampoline",
    ]
    for inc in include_dirs or []:
        cmd.extend(["-I", str(inc)])
    if extra_flags:
        cmd.extend(extra_flags)

    with tempfile.TemporaryDirectory(prefix="p95_cc_") as td:
        src_path = Path(td) / "input.c"
        asm_path = Path(td) / "output.s"
        src_path.write_text(c_source, encoding="utf-8")
        full_cmd = [*cmd, str(src_path), "-o", str(asm_path)]
        proc = subprocess.run(full_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"p95 cc1 failed (rc={proc.returncode}):\nCMD: {' '.join(full_cmd)}\n{proc.stderr}"
            )
        return asm_path.read_text(encoding="utf-8"), full_cmd


def compile_c(
    c_source: str,
    *,
    base: int = 0x08E000,
    opt_level: str = "-O2",
    commit: bool = True,
    preserve_guest: bool = False,
    x86_flags: bool = False,
    iram_trampoline: bool = True,
    load_delay: int = 1,
    st_cms_delay: int = 1,
    schedule_reorder: bool = True,
    alap_lsu: bool = True,
    cms_regalloc: bool = True,
    include_dirs: list[Path] | None = None,
    extra_flags: list[str] | None = None,
    external_symbols: dict[str, int] | None = None,
    cc1_path: Path | None = None,
) -> CompileResult:
    """Compile C source all the way to TM5800 VLIW machine code."""
    asm, cmd = compile_c_to_asm(
        c_source,
        opt_level=opt_level,
        commit=commit,
        preserve_guest=preserve_guest,
        x86_flags=x86_flags,
        iram_trampoline=iram_trampoline,
        include_dirs=include_dirs,
        extra_flags=extra_flags,
        cc1_path=cc1_path,
    )
    assembled = assemble(
        asm,
        base=base,
        commit=commit,
        load_delay=load_delay,
        st_cms_delay=st_cms_delay,
        use_iram_trampoline=iram_trampoline,
        schedule_reorder=schedule_reorder,
        alap_lsu=alap_lsu,
        cms_regalloc=cms_regalloc,
        external_symbols=external_symbols,
    )
    return CompileResult(asm=asm, assembled=assembled, cc1_cmd=cmd)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Transmeta Crusoe P95 (TM5800) C Compiler Driver")
    ap.add_argument("input", type=Path, help="Input C file")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output file (.s if -S, else raw TM5800 binary)")
    ap.add_argument("-S", action="store_true", help="Emit P95 assembly only")
    ap.add_argument("-O", dest="opt", default="2", help="Optimization level (0, 1, 2, 3, s)")
    ap.add_argument("--base", type=lambda s: int(s, 0), default=0x08E000, help="Load base VA")
    ap.add_argument("--no-commit", action="store_true", help="Disable CMIT bit")
    ap.add_argument("--preserve-guest", action="store_true", help="Partition 2: -ffixed-r0..r24")
    ap.add_argument("--x86-flags", action="store_true", help="Use x86 EFLAGS compare domain (Partition 1)")
    ap.add_argument("--no-iram", action="store_true", help="Disable IRAM %link delay slide")
    ap.add_argument("--audit", action="store_true", help="Run real-silicon audit_tm5_blob verification")
    args = ap.parse_args(argv)

    src = args.input.read_text(encoding="utf-8")
    if args.S:
        asm, _ = compile_c_to_asm(
            src,
            opt_level=f"-O{args.opt}",
            commit=not args.no_commit,
            preserve_guest=args.preserve_guest,
            x86_flags=args.x86_flags,
            iram_trampoline=not args.no_iram,
        )
        args.output.write_text(asm, encoding="utf-8")
        return 0

    res = compile_c(
        src,
        base=args.base,
        opt_level=f"-O{args.opt}",
        commit=not args.no_commit,
        preserve_guest=args.preserve_guest,
        x86_flags=args.x86_flags,
        iram_trampoline=not args.no_iram,
    )
    args.output.write_bytes(res.assembled.image)
    if args.audit:
        sys.path.insert(0, str(REPO_ROOT / "tm5"))
        import test_vaio_real_silicon_audit as audit

        st = audit.audit_tm5_blob(args.input.stem, res.assembled.code, base=args.base)
        print(f"audit_tm5_blob OK: {st}")
    print(
        f"Compiled {args.input.name} -> {args.output} "
        f"({len(res.assembled.bundles)} bundles, {len(res.assembled.code)} B code, {len(res.assembled.rodata)} B rodata)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
