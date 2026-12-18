#!/usr/bin/env python3
"""Automated Clean-Room P95-to-C Reconstructor & Standalone Reconstructed Tree Builder.

Sweeps all 1,101 functions of CMS 4.3.0#7 and 40 functions of Boot ROM (from
local read-only flash dumps), lifts straight-line C functions to genuine zero-asm
ANSI C, compiles them through real GNU GCC 3.0.4 (`p95-transmeta-elf` `cc1`) +
`p95_as.py` + `p95_ld.py`, promotes every function verified 100.000% byte-for-byte
identical, and generates a standalone `Makefile`-buildable reconstructed source
tree inside gitignored `build/` that rebuilds the EXACT SHA-256 of both images.

Clean-room guardrail: generated `.c` / `.s` trees MUST live under gitignored
`build/` and are NEVER committed to git.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    CMS_EXPECTED_SHA256,
    BinaryImage,
    load_boot_image,
    load_cms_image,
)
from tools.cms_lift.symbols import CMS_SUBSYSTEMS  # noqa: E402
from tools.p95_cc.p95_as import ILLEGAL_PAD_WORDS  # noqa: E402
from tools.p95_cc.p95_cc import DEFAULT_CC1  # noqa: E402
from tools.p95_cc.ship_of_theseus import (  # noqa: E402
    COverrideSpec,
    _assert_under_build,
    _discover_code_symbols,
    build_ship_of_theseus,
    generate_baseline_tree,
)

# Register allocation sets for Partition 1 vs Partition 2 detection
_P1_SCRATCH = set(range(0, 11)) | {24}
_P2_SCRATCH = set(range(34, 40)) | {58, 59, 60}


@dataclass
class LiftedCFunction:
    name: str
    va: int
    size: int
    subsystem: str
    c_code: str
    commit: bool
    preserve_guest: bool
    x86_flags: bool
    iram_trampoline: bool
    extern_syms: dict[str, int] = field(default_factory=dict)


@dataclass
class _Expr:
    code: str
    is_ptr: bool = False
    base_sym: str | None = None
    offset: int = 0
    is_const: bool = False
    const_val: int = 0


def _decode_bundle_atoms(
    data: bytes, base: int, off: int, end_off: int
) -> tuple[int, bool, list[tuple[str, int, int | None]]]:
    """Decode one TM5800 bundle at `off` into (size_bytes, cmit, [(slot, word, lit)])."""
    pc = base + off
    w0, w1 = struct.unpack_from("<2I", data, off)
    if (w0, w1) == ILLEGAL_PAD_WORDS or (w0, w1) == (0, 0):
        return 8, False, [("pad", 0, None)]
    form = (w1 >> 29) & 3
    is_128 = (form == 0) and ((pc & 15) == 0) and (off + 16 <= end_off)
    if is_128:
        w2, w3 = struct.unpack_from("<2I", data, off + 8)
        cmit = bool(w3 & 0x80000000)
        has_br = bool(w1 & 0x80000000)
        atoms: list[tuple[str, int, int | None]] = []
        if has_br:
            atoms.append(("alu0", w1 & 0x1FFFFFFF, None))
            atoms.append(("alu1", w2 & 0x1FFFFFFF, None))
            atoms.append(("lsu", w3 & 0x1FFFFFFF, None))
            atoms.append(("bru", w0, None))
        else:
            atoms.append(("alu0", w1 & 0x1FFFFFFF, w0))
            atoms.append(("alu1", w2 & 0x1FFFFFFF, None))
            atoms.append(("lsu", w3 & 0x1FFFFFFF, None))
        return 16, cmit, atoms

    cmit = bool(w1 & 0x80000000)
    if form == 1:
        return 8, cmit, [("alu1", w0 & 0x1FFFFFFF, None), ("lsu", w1 & 0x1FFFFFFF, None)]
    if form == 2:
        has_lit = bool(w0 & 0x80000000) if False else ((w1 >> 20) & 0x1FF) in (0x183, 0x1BB, 0x1A3, 0x193, 0x1B3, 0x1E3, 0x1F3, 0x1D3, 0x1C3)
        if has_lit:
            return 8, cmit, [("alu0", w1 & 0x1FFFFFFF, w0)]
        return 8, cmit, [("alu1", w0 & 0x1FFFFFFF, None), ("alu0", w1 & 0x1FFFFFFF, None)]
    # form == 3: BRU in w0, ALU0 in w1
    return 8, cmit, [("alu0", w1 & 0x1FFFFFFF, None), ("bru", w0, None)]


def _sign8(v: int) -> int:
    v &= 0xFF
    return v - 256 if v >= 128 else v


def lift_straight_line_to_c(
    image: BinaryImage,
    va: int,
    size: int,
    name: str,
    subsystem: str,
    sym_map: dict[int, str],
) -> LiftedCFunction | None:
    """Attempt clean-room symbolic lifting of a straight-line leaf / tail-call P95 function to ANSI C."""
    if size < 8 or size > 256:
        return None
    off = va - image.base
    end_off = off + size
    bundles: list[tuple[int, bool, list[tuple[str, int, int | None]]]] = []
    cur = off
    while cur < end_off:
        bsz, cmit, atoms = _decode_bundle_atoms(image.data, image.base, cur, end_off)
        if atoms and atoms[0][0] == "pad":
            # Only allow trailing PAD_ILLEGAL at the very end of the function
            if cur + 8 < end_off:
                # Check if remaining bytes are all pad
                if any(
                    struct.unpack_from("<2I", image.data, p) not in (ILLEGAL_PAD_WORDS, (0, 0))
                    for p in range(cur, end_off, 8)
                ):
                    return None
            break
        bundles.append((image.base + cur, cmit, atoms))
        cur += bsz

    if not bundles:
        return None

    # Must terminate in a single unconditional RET or external BR tail call, with no interior branches/calls
    cmit_votes = [c for _, c, _ in bundles]
    commit = cmit_votes[-1]
    if any(c != commit for c in cmit_votes):
        return None

    # Symbolic state
    regs: dict[int, _Expr] = {i: _Expr(f"a{i - 40}") for i in range(40, 46)}
    regs[63] = _Expr("0u", is_const=True, const_val=0)
    used_args: set[int] = set()
    used_scratch: set[int] = set()
    extern_syms: dict[str, int] = {}
    extern_decls: dict[str, str] = {}
    stmts: list[str] = []
    tmp_id = 0
    term_kind: str | None = None
    tail_target_va: int | None = None
    tail_target_name: str | None = None
    written_regs: set[int] = set()
    ptr_args: dict[int, int] = {}  # arg index -> element width (1, 2, 4)

    def sym_name_for_addr(addr: int, width: int) -> str:
        s = f"g_{addr:06x}"
        extern_syms[s] = addr
        if width == 1:
            extern_decls[s] = f"extern volatile unsigned char {s}[];"
        elif width == 2:
            extern_decls[s] = f"extern volatile unsigned short {s}[];"
        else:
            extern_decls[s] = f"extern volatile unsigned int {s}[];"
        return s

    def read_reg(r: int) -> _Expr | None:
        if r == 63:
            return _Expr("0u", is_const=True, const_val=0)
        if 40 <= r <= 45 and r not in written_regs:
            used_args.add(r - 40)
        if r not in regs:
            return None
        return regs[r]

    def write_reg(r: int, e: _Expr) -> None:
        if r in (62, 63):
            return
        if r in _P1_SCRATCH or r in _P2_SCRATCH:
            used_scratch.add(r)
        regs[r] = e
        written_regs.add(r)

    for b_idx, (_pc, _cmit, atoms) in enumerate(bundles):
        is_last = b_idx == len(bundles) - 1
        # Snapshot reads before writes (TM5800 parallel VLIW cycle semantics!)
        pending_writes: list[tuple[int, _Expr]] = []
        for slot, w, lit in atoms:
            if slot == "bru":
                if not is_last:
                    return None
                # Unconditional RET: 0x00000000 (TM5800 RET)
                if w == 0x00000000:
                    term_kind = "ret"
                # Unconditional direct non-IRAM BR: 0x80000000 | (va >> 3)
                elif (w & 0xFF800000) == 0x80000000:
                    tgt = (w & 0x7FFFFF) << 3
                    if tgt == va or (va <= tgt < va + size):
                        return None
                    term_kind = "tailcall"
                    tail_target_va = tgt
                    tail_target_name = sym_map.get(tgt, f"fn_{tgt:06x}")
                    if tail_target_name not in sym_map.values():
                        extern_syms[tail_target_name] = tgt
                else:
                    return None
                continue

            if slot == "lsu":
                op = (w >> 20) & 0x1FF
                if op == 0x03B or w == 0x03B00600:  # NOPM
                    continue
                d = (w >> 14) & 63
                x = (w >> 8) & 63
                y = (w >> 2) & 63
                sz = w & 3
                if op == 0x050 and x in (4, 20) and sz in (1, 2, 3):
                    # RAM load: LDR rD, [rY]
                    if (commit and x != 20) or (not commit and x != 4):
                        return None
                    addr_e = read_reg(y)
                    if addr_e is None:
                        return None
                    width = 1 if sz == 1 else (2 if sz == 2 else 4)
                    ctype = "unsigned char" if width == 1 else ("unsigned short" if width == 2 else "unsigned int")
                    if addr_e.base_sym is not None and (addr_e.offset % width) == 0:
                        sn = sym_name_for_addr(extern_syms[addr_e.base_sym], width)
                        idx_i = addr_e.offset // width
                        load_expr = f"{sn}[{idx_i}]"
                    elif addr_e.code.startswith("a") and addr_e.code[1:].isdigit() and addr_e.offset == 0:
                        ai = int(addr_e.code[1:])
                        ptr_args.setdefault(ai, width)
                        load_expr = f"{addr_e.code}[0]"
                    elif addr_e.is_ptr and addr_e.base_sym is None and addr_e.code.startswith("((a") and (addr_e.offset % width) == 0:
                        load_expr = f"(*((const {ctype} *)({addr_e.code})))"
                    else:
                        load_expr = f"(*((const {ctype} *)({addr_e.code})))"
                    tmp_id += 1
                    tname = f"t{tmp_id}"
                    stmts.append(f"  unsigned int {tname} = (unsigned int) {load_expr};")
                    pending_writes.append((d, _Expr(tname)))
                elif op == 0x044 and d in (12, 28) and sz in (1, 2, 3):
                    # RAM store: ST [rY], rX
                    if (commit and d != 28) or (not commit and d != 12):
                        return None
                    val_e = read_reg(x)
                    addr_e = read_reg(y)
                    if val_e is None or addr_e is None:
                        return None
                    width = 1 if sz == 1 else (2 if sz == 2 else 4)
                    ctype = "unsigned char" if width == 1 else ("unsigned short" if width == 2 else "unsigned int")
                    if addr_e.base_sym is not None and (addr_e.offset % width) == 0:
                        sn = sym_name_for_addr(extern_syms[addr_e.base_sym], width)
                        idx_i = addr_e.offset // width
                        stmts.append(f"  {sn}[{idx_i}] = ({ctype})({val_e.code});")
                    else:
                        stmts.append(f"  *((volatile {ctype} *)({addr_e.code})) = ({ctype})({val_e.code});")
                else:
                    return None
                continue

            # ALU0 or ALU1
            op = (w >> 20) & 0x1FF
            if op == 0x14B or (w & 0x1FFFFFFF) == 0x14B00000:  # NOP
                continue
            d = (w >> 14) & 63
            x = (w >> 8) & 63
            y = (w >> 2) & 63
            sz = w & 3
            if d == 62 or d == 63:
                return None  # Flag-setting compare in straight-line block not lifted here

            if lit is not None and slot == "alu0":
                if op == 0x183:  # ADDI rD, rX, lit32
                    if x == 63:
                        # Symbol or constant address
                        if lit >= 0x040000 and lit < 0x400000:
                            sn = f"g_{lit:06x}"
                            extern_syms[sn] = lit
                            extern_decls.setdefault(sn, f"extern unsigned int {sn}[];")
                            pending_writes.append((d, _Expr(f"((unsigned int){sn})", is_ptr=True, base_sym=sn, offset=0)))
                        else:
                            pending_writes.append((d, _Expr(f"0x{lit:08x}u", is_const=True, const_val=lit)))
                    else:
                        xe = read_reg(x)
                        if xe is None:
                            return None
                        pending_writes.append((d, _Expr(f"(({xe.code}) + 0x{lit:08x}u)")))
                elif op == 0x1BB:  # ORI rD, rX, lit32
                    if x == 63:
                        pending_writes.append((d, _Expr(f"0x{lit:08x}u", is_const=True, const_val=lit)))
                    else:
                        xe = read_reg(x)
                        if xe is None:
                            return None
                        pending_writes.append((d, _Expr(f"(({xe.code}) | 0x{lit:08x}u)")))
                elif op == 0x1A3:  # ANDI rD, rX, lit32
                    xe = read_reg(x)
                    if xe is None:
                        return None
                    pending_writes.append((d, _Expr(f"(({xe.code}) & 0x{lit:08x}u)")))
                elif op == 0x1B3:  # XORI rD, rX, lit32
                    xe = read_reg(x)
                    if xe is None:
                        return None
                    pending_writes.append((d, _Expr(f"(({xe.code}) ^ 0x{lit:08x}u)")))
                else:
                    return None
                continue

            # Non-literal ALU ops
            if op == 0x138 and sz == 3:  # OR rD, rX, rY
                if y == 63:
                    xe = read_reg(x)
                    if xe is None:
                        return None
                    pending_writes.append((d, xe))
                elif x == 63:
                    ye = read_reg(y)
                    if ye is None:
                        return None
                    pending_writes.append((d, ye))
                else:
                    xe, ye = read_reg(x), read_reg(y)
                    if xe is None or ye is None:
                        return None
                    pending_writes.append((d, _Expr(f"(({xe.code}) | ({ye.code}))")))
            elif op == 0x13B:  # OR imm8: rD = rX | sign8(imm8)
                imm = _sign8(w & 0xFF)
                if x == 63:
                    val = imm & 0xFFFFFFFF
                    pending_writes.append((d, _Expr(f"{imm}" if -128 <= imm < 128 else f"0x{val:08x}u", is_const=True, const_val=val)))
                else:
                    xe = read_reg(x)
                    if xe is None:
                        return None
                    pending_writes.append((d, _Expr(f"(({xe.code}) | 0x{imm & 0xFFFFFFFF:x}u)")))
            elif op == 0x103:  # ADD imm8: rD = rX + sign8(imm8)
                imm = _sign8(w & 0xFF)
                xe = read_reg(x)
                if xe is None:
                    return None
                if xe.base_sym is not None:
                    pending_writes.append((d, _Expr(f"(({xe.code}) + ({imm}))", is_ptr=True, base_sym=xe.base_sym, offset=xe.offset + imm)))
                else:
                    pending_writes.append((d, _Expr(f"(({xe.code}) + ({imm}))", is_ptr=xe.is_ptr, offset=xe.offset + imm)))
            elif op == 0x100 and sz == 3:  # ADD rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) + ({ye.code}))")))
            elif op == 0x130 and sz == 3:  # SUB rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) - ({ye.code}))")))
            elif op == 0x120 and sz == 3:  # AND rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) & ({ye.code}))")))
            elif op == 0x123:  # AND imm8
                imm = _sign8(w & 0xFF) & 0xFFFFFFFF
                xe = read_reg(x)
                if xe is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) & 0x{imm:x}u)")))
            elif op == 0x110 and sz == 3:  # ANDN rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) & ~({ye.code}))")))
            elif op == 0x128 and sz == 3:  # XOR rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) ^ ({ye.code}))")))
            elif op == 0x093:  # SHL imm
                sh = w & 31
                xe = read_reg(x)
                if xe is None:
                    return None
                pending_writes.append((d, _Expr(f"(({xe.code}) << {sh})")))
            elif op == 0x09B:  # SHR imm
                sh = w & 31
                xe = read_reg(x)
                if xe is None:
                    return None
                pending_writes.append((d, _Expr(f"(((unsigned int)({xe.code})) >> {sh})")))
            elif op == 0x08B:  # SAR imm
                sh = w & 31
                xe = read_reg(x)
                if xe is None:
                    return None
                pending_writes.append((d, _Expr(f"((unsigned int)(((int)({xe.code})) >> {sh}))")))
            elif op == 0x050 and sz == 3:  # SH2ADD rD, rX, rY -> (rX << 2) + rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"((({xe.code}) << 2) + ({ye.code}))")))
            elif op == 0x048 and sz == 3:  # SH1ADD rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"((({xe.code}) << 1) + ({ye.code}))")))
            elif op == 0x058 and sz == 3:  # SH3ADD rD, rX, rY
                xe, ye = read_reg(x), read_reg(y)
                if xe is None or ye is None:
                    return None
                pending_writes.append((d, _Expr(f"((({xe.code}) << 3) + ({ye.code}))")))
            else:
                return None

        for r_dst, expr in pending_writes:
            write_reg(r_dst, expr)

    if term_kind is None:
        return None

    # Infer partition flags
    uses_p1 = bool(used_scratch & _P1_SCRATCH)
    uses_p2 = bool(used_scratch & _P2_SCRATCH)
    preserve_guest = uses_p2 and not uses_p1

    # Build C function signature & body
    max_arg = max(used_args) + 1 if used_args else 0
    if term_kind == "tailcall":
        # Check which arg regs r40..r45 were written for the tail call
        tail_written = [r - 40 for r in range(40, 46) if r in written_regs]
        n_tail_args = max(tail_written) + 1 if tail_written else 0
        # Also pass through any lower args up to max(n_tail_args, max_arg)
        n_params = max(max_arg, n_tail_args if any(i not in tail_written for i in range(n_tail_args)) else max_arg)
    else:
        n_params = max_arg

    params = []
    for i in range(n_params):
        if i in ptr_args:
            w = ptr_args[i]
            t = "const unsigned char *" if w == 1 else ("const unsigned short *" if w == 2 else "const unsigned int *")
            params.append(f"{t}a{i}")
        else:
            params.append(f"unsigned int a{i}")
    param_str = ", ".join(params) if params else "void"

    lines: list[str] = []
    for decl in sorted(extern_decls.values()):
        lines.append(decl)

    if term_kind == "ret":
        has_ret_val = 40 in written_regs
        ret_type = "unsigned int" if has_ret_val else "void"
        lines.append(f"{ret_type}")
        lines.append(f"{name} ({param_str})")
        lines.append("{")
        lines.extend(stmts)
        if has_ret_val:
            lines.append(f"  return (unsigned int)({regs[40].code});")
        lines.append("}")
    else:
        assert tail_target_name is not None
        tail_written = [r - 40 for r in range(40, 46) if r in written_regs]
        n_call_args = max(tail_written) + 1 if tail_written else 0
        call_arg_types = ", ".join(["unsigned int"] * n_call_args) if n_call_args else "void"
        lines.append(f"extern void {tail_target_name} ({call_arg_types});")
        lines.append("void")
        lines.append(f"{name} ({param_str})")
        lines.append("{")
        lines.extend(stmts)
        call_args = []
        for i in range(n_call_args):
            call_args.append(f"(unsigned int)({regs[40 + i].code})")
        lines.append(f"  {tail_target_name} ({', '.join(call_args)});")
        lines.append("}")

    return LiftedCFunction(
        name=name,
        va=va,
        size=size,
        subsystem=subsystem,
        c_code="\n".join(lines) + "\n",
        commit=commit,
        preserve_guest=preserve_guest,
        x86_flags=not preserve_guest,
        iram_trampoline=False,
        extern_syms=extern_syms,
    )


def sweep_exact_c_functions(
    image: BinaryImage,
    tree_dir: Path,
    *,
    allow_any_path: bool = False,
) -> tuple[list[LiftedCFunction], dict[str, int]]:
    """Sweep all functions in `image`, lift candidates to C, and verify 100.0% byte-equality via GCC 3.0.4."""
    if not DEFAULT_CC1.exists():
        raise FileNotFoundError(f"GCC 3.0.4 p95 cc1 not found at {DEFAULT_CC1}")
    generate_baseline_tree(image, tree_dir, allow_any_path=allow_any_path)
    sym_map = _discover_code_symbols(image)
    vas = sorted(sym_map.keys())

    candidates: list[LiftedCFunction] = []
    for i, va in enumerate(vas):
        nxt = vas[i + 1] if i + 1 < len(vas) else image.code_end
        sz = nxt - va
        name = sym_map[va]
        sub_id = (
            next((s.id for s in CMS_SUBSYSTEMS if s.start <= va < s.end), "cms")
            if image.base == 0x08E000
            else "00_boot_rom"
        )
        lifted = lift_straight_line_to_c(image, va, sz, name, sub_id, sym_map)
        if lifted is not None:
            candidates.append(lifted)

    verified: list[LiftedCFunction] = []
    stats = {"total_funcs": len(vas), "lifted_candidates": len(candidates), "exact_c_verified": 0, "exact_c_bytes": 0}

    for cand in candidates:
        try:
            linked = build_ship_of_theseus(
                image,
                tree_dir,
                [
                    COverrideSpec(
                        name=cand.name,
                        c_source=cand.c_code,
                        opt_level="-O2",
                        commit=cand.commit,
                        preserve_guest=cand.preserve_guest,
                        x86_flags=cand.x86_flags,
                        iram_trampoline=cand.iram_trampoline,
                    )
                ],
                external_symbols=cand.extern_syms,
                allow_any_path=allow_any_path,
            )
        except Exception:
            continue
        if len(linked.overrides) == 1 and linked.overrides[0].identical:
            verified.append(cand)
            stats["exact_c_verified"] += 1
            stats["exact_c_bytes"] += cand.size

    return verified, stats


def build_reconstructed_tree(
    cms: BinaryImage,
    boot: BinaryImage,
    out_dir: Path,
    *,
    allow_any_path: bool = False,
) -> dict:
    """Generate a standalone `Makefile`-buildable reconstructed C + symbolic VLIW source tree
    under gitignored `build/` that rebuilds 100.000000% exact SHA-256 CMS 4.3.0#7 and Boot ROM
    using real GNU GCC 3.0.4 (`p95-transmeta-elf` `cc1`).
    """
    _assert_under_build(out_dir, allow_any_path=allow_any_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    cms_asm_dir = out_dir / "cms_asm"
    boot_asm_dir = out_dir / "boot_asm"
    cms_src_dir = out_dir / "cms_src"
    boot_src_dir = out_dir / "boot_src"
    cms_src_dir.mkdir(parents=True, exist_ok=True)
    boot_src_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # 1. Sweep & verify auto-lifted 100%-exact C functions on both images
    auto_cms, cms_stats = sweep_exact_c_functions(cms, cms_asm_dir, allow_any_path=allow_any_path)
    auto_boot, boot_stats = sweep_exact_c_functions(boot, boot_asm_dir, allow_any_path=allow_any_path)

    # 2. Merge with our hand-authored clean-room 100%-exact C functions (deduplicated by VA)
    c_dir = REPO_ROOT / "tools" / "p95_cc" / "cms_c"
    cms_by_va: dict[int, dict] = {}
    for c in auto_cms:
        f_path = cms_src_dir / f"{c.subsystem}_{c.name}.c"
        f_path.write_text(f"/* Auto-reconstructed 100%-exact C for {c.subsystem}::{c.name} @ 0x{c.va:06x} ({c.size} B) */\n" + c.c_code, encoding="utf-8")
        cms_by_va[c.va] = {
            "name": c.name,
            "va": f"0x{c.va:06x}",
            "size": c.size,
            "subsystem": c.subsystem,
            "source_file": str(f_path.relative_to(out_dir)),
            "origin": "auto-lifted",
            "commit": c.commit,
            "preserve_guest": c.preserve_guest,
            "x86_flags": c.x86_flags,
            "iram_trampoline": c.iram_trampoline,
            "extern_syms": {k: f"0x{v:08x}" for k, v in c.extern_syms.items()},
        }

    # Include hand-authored 100%-exact C functions not already covered by straight-line auto-lifter
    hand_cms_units = [
        ("sha1_init", 0x0AE690, 112, "03_updater_crypto", "sha1.c", True, False, True, True, {}),
        ("__get_cms_version_ptr", 0x175480, 32, "15_libgcc_runtime", "libgcc_mem.c", True, True, False, False, {"cms_version_ptr_global": 0x1A89C8}),
        ("fn_0dedb0", 0x0DEDB0, 32, "06_ir_optimizer", "cms_leaf_exact_p1.c", True, False, True, True, {"g_opt_flag_1c81f8": 0x1C81F8}),
        ("fn_0e0350", 0x0E0350, 48, "06_ir_optimizer", "cms_leaf_exact_p1.c", True, False, True, True, {"g_opt_1c81f0": 0x1C81F0}),
        ("fn_129db0", 0x129DB0, 32, "11_scheduler_regalloc", "cms_leaf_exact_p1.c", True, False, True, True, {"g_sched_1a91a0": 0x1A91A0, "g_sched_1a9900": 0x1A9900, "g_sched_1aa0c0": 0x1AA0C0}),
        ("fn_0f5190", 0x0F5190, 48, "08_x86_interp", "cms_leaf_exact_p2.c", True, True, False, False, {}),
    ]
    for fn, va, sz, sub_id, src_name, cmit, pg, x86f, iram, exts in hand_cms_units:
        if va not in cms_by_va:
            dst = cms_src_dir / src_name
            if not dst.exists():
                dst.write_text((c_dir / src_name).read_text(encoding="utf-8"), encoding="utf-8")
            cms_by_va[va] = {
                "name": fn,
                "va": f"0x{va:06x}",
                "size": sz,
                "subsystem": sub_id,
                "source_file": str(dst.relative_to(out_dir)),
                "origin": "clean-room-hand",
                "only_function": fn,
                "commit": cmit,
                "preserve_guest": pg,
                "x86_flags": x86f,
                "iram_trampoline": iram,
                "extern_syms": {k: f"0x{v:08x}" for k, v in exts.items()},
            }

    boot_by_va: dict[int, dict] = {}
    for c in auto_boot:
        f_path = boot_src_dir / f"{c.name}.c"
        f_path.write_text(f"/* Auto-reconstructed 100%-exact C for Boot ROM::{c.name} @ 0x{c.va:06x} ({c.size} B) */\n" + c.c_code, encoding="utf-8")
        boot_by_va[c.va] = {
            "name": c.name,
            "va": f"0x{c.va:06x}",
            "size": c.size,
            "subsystem": "00_boot_rom",
            "source_file": str(f_path.relative_to(out_dir)),
            "origin": "auto-lifted",
            "commit": c.commit,
            "preserve_guest": c.preserve_guest,
            "x86_flags": c.x86_flags,
            "iram_trampoline": c.iram_trampoline,
            "extern_syms": {k: f"0x{v:08x}" for k, v in c.extern_syms.items()},
        }
    if 0x0461C0 not in boot_by_va:
        dst = boot_src_dir / "boot_helpers.c"
        dst.write_text((c_dir / "boot_helpers.c").read_text(encoding="utf-8"), encoding="utf-8")
        boot_by_va[0x0461C0] = {
            "name": "boot_zero_state",
            "va": "0x0461c0",
            "size": 64,
            "subsystem": "00_boot_rom",
            "source_file": str(dst.relative_to(out_dir)),
            "origin": "clean-room-hand",
            "only_function": "boot_zero_state",
            "commit": False,
            "preserve_guest": False,
            "x86_flags": False,
            "iram_trampoline": False,
            "extern_syms": {
                "boot_state_47a00": "0x00047a00",
                "boot_reg_475d0": "0x000475d0",
                "boot_reg_47a04": "0x00047a04",
                "boot_buf_data_47a18": "0x00047a18",
            },
        }

    # 3. Verify combined exact SHA-256 rebuild of BOTH full images with ALL exact C functions swapped in simultaneously!
    cms_specs = []
    cms_exts: dict[str, int] = {}
    for entry in cms_by_va.values():
        for k, v in entry["extern_syms"].items():
            cms_exts[k] = int(v, 0)
        cms_specs.append(
            COverrideSpec(
                name=entry["name"],
                c_source=(out_dir / entry["source_file"]).read_text(encoding="utf-8"),
                opt_level="-O2",
                commit=entry["commit"],
                preserve_guest=entry["preserve_guest"],
                x86_flags=entry["x86_flags"],
                iram_trampoline=entry["iram_trampoline"],
                only_functions={entry["only_function"]} if "only_function" in entry else None,
            )
        )
    cms_linked = build_ship_of_theseus(cms, cms_asm_dir, cms_specs, external_symbols=cms_exts, allow_any_path=allow_any_path)
    assert cms_linked.sha256 == CMS_EXPECTED_SHA256, f"CMS SHA-256 mismatch: {cms_linked.sha256}"

    boot_specs = []
    boot_exts: dict[str, int] = {}
    for entry in boot_by_va.values():
        for k, v in entry["extern_syms"].items():
            boot_exts[k] = int(v, 0)
        boot_specs.append(
            COverrideSpec(
                name=entry["name"],
                c_source=(out_dir / entry["source_file"]).read_text(encoding="utf-8"),
                opt_level="-O2",
                commit=entry["commit"],
                preserve_guest=entry["preserve_guest"],
                x86_flags=entry["x86_flags"],
                iram_trampoline=entry["iram_trampoline"],
                only_functions={entry["only_function"]} if "only_function" in entry else None,
            )
        )
    boot_linked = build_ship_of_theseus(boot, boot_asm_dir, boot_specs, external_symbols=boot_exts, allow_any_path=allow_any_path)
    assert boot_linked.sha256 == BOOT_EXPECTED_SHA256, f"Boot ROM SHA-256 mismatch: {boot_linked.sha256}"

    dt = time.perf_counter() - t0
    report = {
        "cms": {
            "size": len(cms_linked.image),
            "sha256": cms_linked.sha256,
            "expected_sha256": CMS_EXPECTED_SHA256,
            "exact_sha256_match": cms_linked.sha256 == CMS_EXPECTED_SHA256,
            "total_functions": cms_stats["total_funcs"],
            "exact_c_functions_count": len(cms_by_va),
            "exact_c_bytes": sum(e["size"] for e in cms_by_va.values()),
            "exact_c_subsystems": sorted({e["subsystem"] for e in cms_by_va.values()}),
            "exact_c_functions": [cms_by_va[k] for k in sorted(cms_by_va)],
        },
        "boot": {
            "size": len(boot_linked.image),
            "sha256": boot_linked.sha256,
            "expected_sha256": BOOT_EXPECTED_SHA256,
            "exact_sha256_match": boot_linked.sha256 == BOOT_EXPECTED_SHA256,
            "total_functions": boot_stats["total_funcs"],
            "exact_c_functions_count": len(boot_by_va),
            "exact_c_bytes": sum(e["size"] for e in boot_by_va.values()),
            "exact_c_functions": [boot_by_va[k] for k in sorted(boot_by_va)],
        },
        "elapsed_seconds": round(dt, 2),
    }
    (out_dir / "reconstruct_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 4. Write standalone Makefile for rebuilding & SHA-256 verifying from the generated tree
    makefile = f"""# Auto-generated Ship-of-Theseus Reconstructed CMS 4.3.0#7 & Boot ROM Makefile
# Compiles all verified 100%-exact C units with GNU GCC 3.0.4 p95 cc1 + p95_as,
# assembles the 17-subsystem symbolic VLIW tree, links with p95_ld, and verifies
# exact SHA-256 identity against CMS 4.3.0#7 & Boot ROM.

PYTHON ?= python3
REPO   := {REPO_ROOT}

.PHONY: all verify clean

all: verify

verify:
\t$(PYTHON) $(REPO)/tools/p95_cc/cms_c_reconstruct.py --verify-tree $(CURDIR)

clean:
\trm -f cms_430_7.bin boot_rom.bin
"""
    (out_dir / "Makefile").write_text(makefile, encoding="utf-8")
    return report


def verify_reconstructed_tree(tree_dir: Path) -> tuple[str, str]:
    """Rebuild CMS 4.3.0#7 + Boot ROM directly from a generated reconstructed tree and check SHA-256."""
    manifest = json.loads((tree_dir / "reconstruct_manifest.json").read_text(encoding="utf-8"))
    cms = load_cms_image()
    boot = load_boot_image()

    def _rebuild(img: BinaryImage, asm_dir: Path, entries: list[dict], expected_sha: str, out_bin: Path) -> str:
        specs = []
        exts: dict[str, int] = {}
        for e in entries:
            for k, v in e["extern_syms"].items():
                exts[k] = int(v, 0)
            specs.append(
                COverrideSpec(
                    name=e["name"],
                    c_source=(tree_dir / e["source_file"]).read_text(encoding="utf-8"),
                    opt_level="-O2",
                    commit=e["commit"],
                    preserve_guest=e["preserve_guest"],
                    x86_flags=e["x86_flags"],
                    iram_trampoline=e["iram_trampoline"],
                    only_functions={e["only_function"]} if "only_function" in e else None,
                )
            )
        linked = build_ship_of_theseus(img, asm_dir, specs, external_symbols=exts, allow_any_path=True)
        assert linked.sha256 == expected_sha, f"SHA-256 mismatch: {linked.sha256} != {expected_sha}"
        out_bin.write_bytes(linked.image)
        return linked.sha256

    cms_sha = _rebuild(cms, tree_dir / "cms_asm", manifest["cms"]["exact_c_functions"], CMS_EXPECTED_SHA256, tree_dir / "cms_430_7.bin")
    boot_sha = _rebuild(boot, tree_dir / "boot_asm", manifest["boot"]["exact_c_functions"], BOOT_EXPECTED_SHA256, tree_dir / "boot_rom.bin")
    return cms_sha, boot_sha


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Automated P95-to-C Reconstructor & Exact-SHA-256 Tree Builder")
    ap.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build" / "cms_reconstructed")
    ap.add_argument("--verify-tree", type=Path, help="Rebuild & verify an existing reconstructed tree directory")
    args = ap.parse_args(argv)

    if args.verify_tree:
        cms_sha, boot_sha = verify_reconstructed_tree(args.verify_tree)
        print(f"[OK] Reconstructed tree verified via GNU GCC 3.0.4 + p95_as + p95_ld:")
        print(f"  CMS 4.3.0#7 SHA-256 = {cms_sha} (100.000000% byte-exact)")
        print(f"  Boot ROM    SHA-256 = {boot_sha} (100.000000% byte-exact)")
        return 0

    cms = load_cms_image()
    boot = load_boot_image()
    rep = build_reconstructed_tree(cms, boot, args.build_dir)
    c_r = rep["cms"]
    b_r = rep["boot"]
    print(f"[OK] Reconstructed tree built in {args.build_dir} ({rep['elapsed_seconds']}s):")
    print(
        f"  CMS 4.3.0#7: {c_r['exact_c_functions_count']} verified 100%-exact C functions "
        f"({c_r['exact_c_bytes']} B across {len(c_r['exact_c_subsystems'])} subsystems: {', '.join(c_r['exact_c_subsystems'])})"
    )
    print(f"    Full image SHA-256 = {c_r['sha256']} (EXACT: {c_r['exact_sha256_match']})")
    for fn in c_r["exact_c_functions"]:
        print(f"      - [{fn['subsystem']:22s}] {fn['name']:24s} @ {fn['va']} ({fn['size']:3d} B, {fn['origin']})")
    print(
        f"  Boot ROM:    {b_r['exact_c_functions_count']} verified 100%-exact C functions ({b_r['exact_c_bytes']} B)"
    )
    print(f"    Full image SHA-256 = {b_r['sha256']} (EXACT: {b_r['exact_sha256_match']})")
    for fn in b_r["exact_c_functions"]:
        print(f"      - [{fn['subsystem']:22s}] {fn['name']:24s} @ {fn['va']} ({fn['size']:3d} B, {fn['origin']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
