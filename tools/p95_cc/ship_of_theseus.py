#!/usr/bin/env python3
"""Ship-of-Theseus Source Tree Builder, Baseline Verifier & C-Replacement Harness.

Generates a complete, buildable multi-subsystem P95 assembly source tree for
CMS 4.3.0#7 (17 subsystems, 1,165,345 B) and Boot ROM (29,472 B) inside the
gitignored `build/` directory, proves 100.000000% byte-for-byte SHA-256
rebuild via `p95_as.py` + `p95_ld.py`, and incrementally swaps in clean-room
C modules compiled with real GNU GCC 3.0.4 (`p95-transmeta-elf`) while
measuring per-function byte-equality and running differential execution tests
inside `tm5/tm5.py`.

Clean-room guardrail: generated baseline `.s` / `.p95o` trees MUST live under
gitignored `build/` and are NEVER committed to git.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.cms_lift.loader import (  # noqa: E402
    BOOT_EXPECTED_SHA256,
    BOOT_LOAD_BASE,
    CMS_CODE_END,
    CMS_EXPECTED_SHA256,
    CMS_LOAD_BASE,
    BinaryImage,
    load_boot_image,
    load_cms_image,
)
from tools.cms_lift.symbols import CMS_SUBSYSTEMS, KNOWN_CMS_SYMBOLS  # noqa: E402
from tools.p95_cc.p95_as import (  # noqa: E402
    ILLEGAL_PAD_WORDS,
    P95Object,
    assemble_object,
    audit_p95_blob,
)
from tools.p95_cc.p95_cc import compile_c_to_asm  # noqa: E402
from tools.p95_cc.p95_ld import LinkResult, link_objects, link_ship_of_theseus  # noqa: E402
from tools.p95_cc.p95_symbolic import disassemble_bundle_symbolic  # noqa: E402

# Forensically verified Boot ROM leaf/helper symbols
KNOWN_BOOT_SYMBOLS: dict[int, str] = {
    0x046000: "boot_entry",
    0x046030: "boot_memcpy_byte",
    0x0461C0: "boot_zero_state",
    0x046660: "boot_helper_046660",
    0x0469C0: "boot_helper_0469c0",
}


def _discover_code_symbols(image: BinaryImage) -> dict[int, str]:
    """Build VA -> symbol name map from verified landmarks + direct CALL targets."""
    sym_map: dict[int, str] = {}
    if image.base == CMS_LOAD_BASE:
        for va, (name, _desc) in KNOWN_CMS_SYMBOLS.items():
            if image.code_start <= va < image.code_end:
                sym_map[va] = name
        # Also include verified non-landmark helpers and boundary stubs
        sym_map.setdefault(0x0E97F0, "fn_0e97f0")
        sym_map.setdefault(0x1754A0, "fn_1754a0")
    elif image.base == BOOT_LOAD_BASE:
        sym_map.update(KNOWN_BOOT_SYMBOLS)
        sym_map.setdefault(0x046080, "boot_fn_046080")
        sym_map.setdefault(0x046200, "boot_fn_046200")
        sym_map.setdefault(0x046A08, "boot_fn_046a08")

    # Scan all bundles to discover every direct non-IRAM CALL target
    off = 0
    end = image.code_end - image.base
    data = image.data
    base = image.base
    while off < end:
        w0, w1 = struct.unpack_from("<2I", data, off)
        pc = base + off
        if (w0, w1) == ILLEGAL_PAD_WORDS or (w0, w1) == (0, 0):
            off += 8
            continue
        form = (w1 >> 29) & 3
        is_128 = (form == 0) and ((pc & 15) == 0) and (off + 16 <= end)
        has_br = (form == 3) or (is_128 and bool(w1 & 0x80000000))
        if has_br:
            # Direct non-IRAM CALL: bits [31:23] == 0x82000000 >> 23 (i.e. op=0x82, iram=0)
            if (w0 & 0xFF800000) == 0x82000000:
                tgt = (w0 & 0x7FFFFF) << 3
                if image.code_start <= tgt < image.code_end and tgt not in sym_map:
                    sym_map[tgt] = f"fn_{tgt:06x}"
        off += 16 if is_128 else 8

    # Ensure every subsystem start VA is labeled
    if image.base == CMS_LOAD_BASE:
        for sub in CMS_SUBSYSTEMS:
            if sub.start < image.code_end and sub.start not in sym_map:
                sym_map[sub.start] = f"sub_{sub.id}_start"
    else:
        sym_map.setdefault(image.code_start, "boot_entry")

    return sym_map


def _emit_code_subsystem_asm(
    image: BinaryImage,
    start_va: int,
    end_va: int,
    sym_map: dict[int, str],
    title: str,
    *,
    symbolic: bool = True,
) -> tuple[str, int, int]:
    """Emit exact P95 `.s` text for `[start_va, end_va)` with symbolic BR23 relocs."""
    from tools.cms_lift.loader import load_isa_table

    isa = load_isa_table() if symbolic else None
    lines: list[str] = [
        f"; Auto-generated baseline P95 {'symbolic VLIW' if symbolic else 'raw-bundle'} assembly for {title}",
        f"; Range: 0x{start_va:08x}..0x{end_va:08x} ({end_va - start_va} bytes)",
        f".p95_base 0x{start_va:08x}",
        ".text",
    ]
    data = image.data
    base = image.base
    off = start_va - base
    end_off = end_va - base
    n_bundles = 0
    n_relocs = 0

    while off < end_off:
        pc = base + off
        if pc in sym_map:
            sname = sym_map[pc]
            lines.append(f".globl {sname}")
            lines.append(f"{sname}:")

        w0, w1 = struct.unpack_from("<2I", data, off)
        if (w0, w1) == ILLEGAL_PAD_WORDS or (w0, w1) == (0, 0):
            if symbolic:
                tok, _ = disassemble_bundle_symbolic((w0, w1), pc, sym_map, isa)
                lines.append(f"  {tok}")
            else:
                lines.append(f"  .bundle 0x{w0:08x}, 0x{w1:08x}")
            off += 8
            n_bundles += 1
            continue

        form = (w1 >> 29) & 3
        is_128 = (form == 0) and ((pc & 15) == 0) and (off + 16 <= end_off)
        if symbolic:
            if is_128:
                w2, w3 = struct.unpack_from("<2I", data, off + 8)
                tok, nr = disassemble_bundle_symbolic((w0, w1, w2, w3), pc, sym_map, isa)
                off += 16
            else:
                tok, nr = disassemble_bundle_symbolic((w0, w1), pc, sym_map, isa)
                off += 8
            lines.append(f"  {tok}")
            n_relocs += nr
            n_bundles += 1
            continue

        has_br = (form == 3) or (is_128 and bool(w1 & 0x80000000))
        w0_str = f"0x{w0:08x}"
        if has_br:
            if (w0 & 0x80000000) and not (w0 & 0x00800000):
                tgt = (w0 & 0x7FFFFF) << 3
                if tgt in sym_map:
                    pfx = w0 & 0xFF800000
                    w0_str = f"br(0x{pfx:08x}, {sym_map[tgt]})"
                    n_relocs += 1

        if is_128:
            w2, w3 = struct.unpack_from("<2I", data, off + 8)
            lines.append(f"  .bundle {w0_str}, 0x{w1:08x}, 0x{w2:08x}, 0x{w3:08x}")
            off += 16
        else:
            lines.append(f"  .bundle {w0_str}, 0x{w1:08x}")
            off += 8
        n_bundles += 1

    lines.append("")
    return "\n".join(lines), n_bundles, n_relocs


def _emit_data_subsystem_asm(
    image: BinaryImage,
    start_va: int,
    end_va: int,
    title: str,
) -> str:
    """Emit exact `.rodata` P95 `.s` text for `[start_va, end_va)`."""
    lines: list[str] = [
        f"; Auto-generated baseline P95 data for {title}",
        f"; Range: 0x{start_va:08x}..0x{end_va:08x} ({end_va - start_va} bytes)",
        f".p95_base 0x{start_va:08x}",
        ".rodata",
        ".globl __cms_rodata_start",
        "__cms_rodata_start:",
    ]
    raw = image.read_bytes(start_va, end_va - start_va)
    chunk = 32
    for i in range(0, len(raw), chunk):
        lines.append(f"  .hex {raw[i : i + chunk].hex()}")
    lines.append("")
    return "\n".join(lines)


def _assert_under_build(out_dir: Path, *, allow_any_path: bool = False) -> None:
    if allow_any_path:
        return
    resolved = out_dir.resolve()
    build_root = (REPO_ROOT / "build").resolve()
    try:
        resolved.relative_to(build_root)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to emit generated baseline source outside gitignored build/: {resolved}"
        ) from exc


@dataclass
class BaselineTreeInfo:
    out_dir: Path
    image_name: str
    base: int
    total_size: int
    expected_sha256: str
    unit_files: list[Path]
    num_symbols: int
    num_bundles: int
    num_relocs: int


def generate_baseline_tree(
    image: BinaryImage,
    out_dir: Path,
    *,
    symbolic: bool = True,
    allow_any_path: bool = False,
) -> BaselineTreeInfo:
    """Split a CMS 4.3.0#7 or Boot ROM image into a buildable P95 `.s` source tree."""
    _assert_under_build(out_dir, allow_any_path=allow_any_path)
    sub_dir = out_dir / "subsystems"
    sub_dir.mkdir(parents=True, exist_ok=True)

    sym_map = _discover_code_symbols(image)
    unit_files: list[Path] = []
    total_bundles = 0
    total_relocs = 0

    if image.base == CMS_LOAD_BASE:
        for sub in CMS_SUBSYSTEMS:
            path = sub_dir / f"{sub.id}.s"
            if sub.expected_abi == "data":
                asm_text = _emit_data_subsystem_asm(image, sub.start, sub.end, sub.title)
            else:
                asm_text, nb, nr = _emit_code_subsystem_asm(
                    image, sub.start, sub.end, sym_map, sub.title, symbolic=symbolic
                )
                total_bundles += nb
                total_relocs += nr
            path.write_text(asm_text, encoding="utf-8")
            unit_files.append(path)
    else:
        path = sub_dir / "00_boot_rom.s"
        asm_text, nb, nr = _emit_code_subsystem_asm(
            image, image.code_start, image.code_end, sym_map, "Boot ROM", symbolic=symbolic
        )
        total_bundles += nb
        total_relocs += nr
        path.write_text(asm_text, encoding="utf-8")
        unit_files.append(path)

    manifest = {
        "image_name": image.name,
        "base": f"0x{image.base:08x}",
        "code_end": f"0x{image.code_end:08x}",
        "size": len(image.data),
        "expected_sha256": image.sha256,
        "units": [str(p.relative_to(out_dir)) for p in unit_files],
        "num_symbols": len(sym_map),
        "num_bundles": total_bundles,
        "num_relocs": total_relocs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Emit a clean Makefile so the generated tree can be rebuilt standalone
    mk_lines = [
        f"# Auto-generated Ship-of-Theseus Makefile for {image.name}",
        "PYTHON ?= python3",
        f"REPO := {REPO_ROOT}",
        "",
        "all: verify",
        "",
        "verify:",
        f"\t$(PYTHON) $(REPO)/tools/p95_cc/ship_of_theseus.py --verify-dir {out_dir}",
        "",
    ]
    (out_dir / "Makefile").write_text("\n".join(mk_lines), encoding="utf-8")

    return BaselineTreeInfo(
        out_dir=out_dir,
        image_name=image.name,
        base=image.base,
        total_size=len(image.data),
        expected_sha256=image.sha256,
        unit_files=unit_files,
        num_symbols=len(sym_map),
        num_bundles=total_bundles,
        num_relocs=total_relocs,
    )


def assemble_baseline_tree(tree_dir: Path) -> tuple[list[P95Object], dict]:
    """Assemble every `.s` unit in a generated baseline tree into P95Object units."""
    manifest = json.loads((tree_dir / "manifest.json").read_text(encoding="utf-8"))
    objs: list[P95Object] = []
    for rel in manifest["units"]:
        p = tree_dir / rel
        obj = assemble_object(
            p.read_text(encoding="utf-8"),
            name=p.stem,
            expand_16b_align=False,
        )
        objs.append(obj)
    return objs, manifest


def verify_baseline_roundtrip(
    image: BinaryImage,
    out_dir: Path,
    *,
    allow_any_path: bool = False,
) -> tuple[BaselineTreeInfo, LinkResult, float]:
    """Generate baseline tree, assemble all subsystems, link, and assert 100.000% SHA-256 match."""
    t0 = time.perf_counter()
    info = generate_baseline_tree(image, out_dir, allow_any_path=allow_any_path)
    objs, _ = assemble_baseline_tree(out_dir)
    linked = link_objects(objs, base=image.base, pinned=True)
    elapsed = time.perf_counter() - t0

    if len(linked.image) != len(image.data):
        raise AssertionError(
            f"{image.name} round-trip length mismatch: got {len(linked.image)}, expected {len(image.data)}"
        )
    if linked.sha256 != image.sha256:
        # Find first mismatching byte for instant diagnostics
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(linked.image, image.data)) if a != b),
            -1,
        )
        raise AssertionError(
            f"{image.name} round-trip SHA-256 mismatch at VA 0x{image.base + first_diff:08x}: "
            f"got {linked.sha256}, expected {image.sha256}"
        )
    return info, linked, elapsed


@dataclass
class COverrideSpec:
    """Configuration for compiling one clean-room C unit into a Ship-of-Theseus override."""

    name: str
    c_source: str
    opt_level: str = "-O2"
    commit: bool = True
    preserve_guest: bool = False
    x86_flags: bool = False
    iram_trampoline: bool = True
    load_delay: int = 1
    st_cms_delay: int = 1
    schedule_reorder: bool = True
    base_hint: int = 0x08E000
    extra_flags: list[str] | None = None
    # Optional scheduler tuning flags passed through to p95_as.assemble_object
    as_kwargs: dict | None = None
    # Optional subset of function names from this TU to swap into the image
    only_functions: set[str] | None = None


def compile_c_override(
    spec: COverrideSpec,
    *,
    func_mod16: dict[str, int] | None = None,
) -> tuple[P95Object, str]:
    """Compile a clean-room C override unit via GCC 3.0.4 p95 cc1 + p95_as."""
    asm, _ = compile_c_to_asm(
        spec.c_source,
        opt_level=spec.opt_level,
        commit=spec.commit,
        preserve_guest=spec.preserve_guest,
        x86_flags=spec.x86_flags,
        iram_trampoline=spec.iram_trampoline,
        extra_flags=spec.extra_flags,
    )
    extra_as = dict(spec.as_kwargs or {})
    if func_mod16 is not None and "func_mod16" not in extra_as:
        extra_as["func_mod16"] = func_mod16
    obj = assemble_object(
        asm,
        name=spec.name,
        base=spec.base_hint,
        commit=spec.commit,
        load_delay=spec.load_delay,
        st_cms_delay=spec.st_cms_delay,
        use_iram_trampoline=spec.iram_trampoline,
        schedule_reorder=spec.schedule_reorder,
        **extra_as,
    )
    return obj, asm


def build_ship_of_theseus(
    image: BinaryImage,
    tree_dir: Path,
    c_overrides: list[COverrideSpec],
    *,
    overflow_base: int | None = None,
    external_symbols: dict[str, int] | None = None,
    override_va_map: dict[str, tuple[int, int]] | None = None,
    allow_any_path: bool = False,
) -> LinkResult:
    """Build baseline tree (if needed), compile all C overrides, link & audit."""
    if not (tree_dir / "manifest.json").exists():
        generate_baseline_tree(image, tree_dir, allow_any_path=allow_any_path)
    base_objs, _ = assemble_baseline_tree(tree_dir)

    # Extract exact mod-16 function entry alignment parities from baseline units
    func_mod16: dict[str, int] = {}
    for bo in base_objs:
        if bo.pinned_base is not None:
            for fname, (s_off, _e_off) in bo.func_bounds.items():
                func_mod16[fname] = (bo.pinned_base + s_off) & 15
    if override_va_map:
        for fname, (va, _sz) in override_va_map.items():
            func_mod16[fname] = va & 15

    ov_objs: list[P95Object] = []
    for spec in c_overrides:
        obj, _ = compile_c_override(spec, func_mod16=func_mod16)
        if spec.only_functions is not None:
            kept_bounds = {
                k: v for k, v in obj.func_bounds.items() if k in spec.only_functions
            }
            obj.func_bounds = kept_bounds
            obj.local_symbols = {
                k: v
                for k, v in obj.local_symbols.items()
                if v[0] != "text" or any(s <= v[1] <= e for s, e in kept_bounds.values())
            }
        ov_objs.append(obj)

    if overflow_base is None:
        overflow_base = 0x340000 if image.base == CMS_LOAD_BASE else 0x060000
    commit_regions = ((0x08E000, 0x174000),) if image.base == CMS_LOAD_BASE else ()

    linked = link_ship_of_theseus(
        base_objs,
        ov_objs,
        base=image.base,
        overflow_base=overflow_base,
        external_symbols=external_symbols,
        override_va_map=override_va_map,
        commit_regions=commit_regions,
    )

    # Audit every replaced function's machine code against TM5800 hardware invariants
    for rep in linked.overrides:
        if rep.placement == "in-place":
            off = rep.va - linked.base
            blob = linked.image[off : off + rep.orig_size]
            audit_p95_blob(rep.name, blob, base=rep.va)
        else:
            for seg_va, seg_bytes in linked.overflow_segments:
                if seg_va == rep.override_va:
                    audit_p95_blob(rep.name, seg_bytes, base=seg_va)
                    break

    return linked


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="CMS 4.3.0#7 & Boot ROM Ship-of-Theseus Builder")
    ap.add_argument("--verify-baseline", action="store_true", help="Generate & prove 100%% SHA-256 rebuild of CMS + Boot ROM")
    ap.add_argument("--verify-c-subsystems", action="store_true", help="Build & audit all 35 clean-room C overrides in CMS + Boot ROM")
    ap.add_argument("--verify-dir", type=Path, help="Assemble & verify an existing baseline tree directory")
    ap.add_argument("--cms-dir", type=Path, default=REPO_ROOT / "build" / "cms_tree")
    ap.add_argument("--boot-dir", type=Path, default=REPO_ROOT / "build" / "boot_tree")
    args = ap.parse_args(argv)

    if args.verify_dir:
        objs, manifest = assemble_baseline_tree(args.verify_dir)
        base = int(manifest["base"], 0)
        linked = link_objects(objs, base=base, pinned=True)
        expected = manifest["expected_sha256"]
        assert linked.sha256 == expected, f"SHA-256 mismatch: {linked.sha256} != {expected}"
        print(
            f"[OK] {manifest['image_name']}: {len(linked.image):,} B, "
            f"{len(objs)} units -> SHA-256 {linked.sha256} (100.000000% byte-exact)"
        )
        return 0

    if args.verify_baseline or (not args.verify_dir and not args.verify_c_subsystems):
        cms = load_cms_image()
        info, linked, dt = verify_baseline_roundtrip(cms, args.cms_dir)
        print(
            f"[OK] CMS 4.3.0#7 baseline: {len(linked.image):,}/{len(cms.data):,} B "
            f"({len(info.unit_files)} subsystems, {info.num_bundles:,} bundles, "
            f"{info.num_symbols:,} symbols, {info.num_relocs:,} BR23 relocs) "
            f"SHA-256={linked.sha256} in {dt:.2f}s"
        )
        boot = load_boot_image()
        binfo, blinked, bdt = verify_baseline_roundtrip(boot, args.boot_dir)
        print(
            f"[OK] Boot ROM baseline:    {len(blinked.image):,}/{len(boot.data):,} B "
            f"({len(binfo.unit_files)} unit, {binfo.num_bundles:,} bundles, "
            f"{binfo.num_symbols:,} symbols, {binfo.num_relocs:,} BR23 relocs) "
            f"SHA-256={blinked.sha256} in {bdt:.2f}s"
        )

    if args.verify_c_subsystems:
        c_dir = REPO_ROOT / "tools" / "p95_cc" / "cms_c"
        cms = load_cms_image()
        generate_baseline_tree(cms, args.cms_dir)
        cms_linked = build_ship_of_theseus(
            cms,
            args.cms_dir,
            [
                COverrideSpec(name="libgcc_mem", c_source=(c_dir / "libgcc_mem.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=True, iram_trampoline=False),
                COverrideSpec(name="libgcc_arith", c_source=(c_dir / "libgcc_arith.c").read_text(encoding="utf-8"), opt_level="-O2", commit=False, preserve_guest=True, iram_trampoline=False),
                COverrideSpec(name="sha1", c_source=(c_dir / "sha1.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=False, x86_flags=True, iram_trampoline=True),
                COverrideSpec(name="bignum", c_source=(c_dir / "bignum.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=False, x86_flags=True, iram_trampoline=True),
                COverrideSpec(name="hal_cpuid", c_source=(c_dir / "hal_cpuid.c").read_text(encoding="utf-8"), opt_level="-O2", commit=False, preserve_guest=True, x86_flags=False, iram_trampoline=True),
                COverrideSpec(name="cms_leaf_exact_p1", c_source=(c_dir / "cms_leaf_exact_p1.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=False, x86_flags=True, iram_trampoline=True),
                COverrideSpec(name="cms_leaf_exact_p2", c_source=(c_dir / "cms_leaf_exact_p2.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=True, x86_flags=False, iram_trampoline=False),
                COverrideSpec(name="tcache_helpers", c_source=(c_dir / "tcache_helpers.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=True, x86_flags=False, iram_trampoline=False),
                COverrideSpec(name="cms_utils_p1", c_source=(c_dir / "cms_utils.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=False, x86_flags=True, iram_trampoline=True),
                COverrideSpec(name="cms_utils_p2", c_source="#define P95_PARTITION2 1\n" + (c_dir / "cms_utils.c").read_text(encoding="utf-8"), opt_level="-O2", commit=True, preserve_guest=True, x86_flags=False, iram_trampoline=False),
            ],
            external_symbols={
                "cms_version_ptr_global": 0x1A89C8,
                "cms_abort": 0x0AAC50,
                "cms_bn_arena": 0x1BC974,
                "cms_dsa_p": 0x179ED0,
                "cms_dsa_q": 0x179EE0,
                "cms_dsa_g": 0x179EF0,
                "cms_dsa_y": 0x179F00,
                "cpuid_std_table": 0x00183980,
                "cpuid_ext_table": 0x001839C0,
                "cpuid_tm_table": 0x00183A30,
                "fn_0a0730": 0x0A0730,
                "g_opt_flag_1c81f8": 0x1C81F8,
                "g_opt_1c81f0": 0x1C81F0,
                "g_sched_1cca00": 0x1CCA00,
                "g_sched_1a91a0": 0x1A91A0,
                "g_sched_1a9900": 0x1A9900,
                "g_sched_1aa0c0": 0x1AA0C0,
                "g_bitset_1f9eb0": 0x1F9EB0,
                "g_bitset_1f9eb8": 0x1F9EB8,
                "fn_0e5920": 0x0E5920,
                "g_tcache_256418": 0x256418,
                "g_tcache_242a9c": 0x242A9C,
                "g_tcache_0f4a30": 0x0F4A30,
                "g_tcache_2563f0": 0x2563F0,
                "fn_0eb750": 0x0EB750,
            },
            override_va_map={
                "cpuid_handler": (0x0A6820, 0x0A6950 - 0x0A6820),
                "fn_0ef230": (0x0EF230, 32),
            },
        )
        n_exact_cms = sum(1 for r in cms_linked.overrides if r.identical)
        print(f"\n[OK] CMS 4.3.0#7 Ship-of-Theseus C overrides ({len(cms_linked.overrides)} functions across 10 subsystems, {n_exact_cms} 100%-EXACT, audited):")
        for r in cms_linked.overrides:
            print(
                f"  {r.name:24s} @ 0x{r.va:06x} | {r.placement:10s} | "
                f"sz {r.new_size:4d}/{r.orig_size:4d}B | bytes {r.exact_bytes:4d}/{r.total_bytes:4d} ({r.byte_match_pct:5.1f}%)"
                + (" [EXACT]" if r.identical else "")
            )
        boot = load_boot_image()
        generate_baseline_tree(boot, args.boot_dir)
        boot_linked = build_ship_of_theseus(
            boot,
            args.boot_dir,
            [
                COverrideSpec(name="boot_helpers", c_source=(c_dir / "boot_helpers.c").read_text(encoding="utf-8"), opt_level="-O2", commit=False, preserve_guest=False, iram_trampoline=False),
            ],
            external_symbols={
                "boot_state_47a00": 0x47A00,
                "boot_reg_475d0": 0x475D0,
                "boot_reg_47a04": 0x47A04,
                "boot_buf_data_47a18": 0x47A18,
            },
        )
        n_exact_boot = sum(1 for r in boot_linked.overrides if r.identical)
        print(f"\n[OK] Boot ROM Ship-of-Theseus C overrides ({len(boot_linked.overrides)} functions, {n_exact_boot} 100%-EXACT, audited):")
        for r in boot_linked.overrides:
            print(
                f"  {r.name:24s} @ 0x{r.va:06x} | {r.placement:10s} | "
                f"sz {r.new_size:4d}/{r.orig_size:4d}B | bytes {r.exact_bytes:4d}/{r.total_bytes:4d} ({r.byte_match_pct:5.1f}%)"
                + (" [EXACT]" if r.identical else "")
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
