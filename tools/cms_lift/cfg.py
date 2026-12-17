"""Function discovery, switch jump-table recovery, IRAM trampoline resolution, and CFG construction."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import struct

from .isa import (
    ARG_REGS,
    CSR_LINK,
    REG_SP,
    REG_ZERO,
    RET_REG,
    DecodedAtom,
    DecodedBundle,
    decode_stream,
)
from .loader import (
    CMS_CODE_END,
    CMS_INTERP_DISPATCH_COUNT,
    CMS_INTERP_DISPATCH_VA,
    CMS_LOAD_BASE,
    CMS_RODATA_START,
    IRAM_OVERLAYS,
    BinaryImage,
    IsaTable,
    load_isa_table,
)


# Guest-preserved register set in -ffixed-r0..r24 ABI mode
GUEST_FIXED_REGS = frozenset(range(0, 25))


@dataclass(frozen=True)
class SwitchInfo:
    """Recovered switch jump table bound to a specific dispatch bundle PC."""

    dispatch_pc: int
    table_va: int
    index_reg: int | None
    count: int
    targets: tuple[int, ...]  # case i -> target PC
    default_pc: int | None = None
    bounds_pc: int | None = None


@dataclass
class BasicBlock:
    """Single-entry basic block of TM5800 VLIW bundles."""

    start_pc: int
    end_pc: int  # exclusive
    bundles: list[DecodedBundle]
    succs: list[tuple[str, int | None]] = field(default_factory=list)
    # succ edge kinds: "fallthrough", "branch", "branch_cond", "switch:<case>",
    #                  "ret", "tail_call", "indirect_jmp", "iram_jump"
    preds: list[int] = field(default_factory=list)
    switch: SwitchInfo | None = None

    @property
    def last_bundle(self) -> DecodedBundle:
        return self.bundles[-1]


@dataclass
class FunctionCFG:
    """Recovered control-flow graph and ABI profile for one TM5800 function."""

    entry_pc: int
    end_pc: int
    source: str  # "direct_call", "interp_dispatch", "func_ptr", "prologue", "entry", "tail_call"
    blocks: dict[int, BasicBlock]
    block_order: list[int]
    switches: list[SwitchInfo] = field(default_factory=list)
    callees: set[int] = field(default_factory=set)
    tail_callees: set[int] = field(default_factory=set)
    iram_calls: set[int] = field(default_factory=set)
    rodata_refs: set[int] = field(default_factory=set)
    string_refs: list[tuple[int, str]] = field(default_factory=list)
    # ABI metrics
    abi_mode: str = "unknown"  # "full-reg+CMIT", "guest-preserving+CMIT", "guest-preserving-no-CMIT"
    cmit_ratio: float = 0.0
    frame_size: int = 0
    is_leaf: bool = True
    args_used: tuple[int, ...] = ()
    writes_ret: bool = False
    regs_written: frozenset[int] = frozenset()
    regs_read: frozenset[int] = frozenset()
    bundle_count: int = 0
    non_nop_bundles: int = 0


@dataclass
class ProgramCFG:
    """Whole-binary decoded bundle map, discovered functions, and switch tables."""

    image: BinaryImage
    bundles: list[DecodedBundle]
    by_pc: dict[int, DecodedBundle]
    index_by_pc: dict[int, int]
    switches_by_dispatch: dict[int, SwitchInfo]
    switches_by_table: dict[int, SwitchInfo]
    functions: dict[int, FunctionCFG]
    direct_call_counts: dict[int, int]
    interp_targets: set[int]


def _scan_rodata_code_tables(image: BinaryImage) -> dict[int, list[int]]:
    """Find contiguous u32 arrays of valid 8-byte-aligned code pointers in .rodata."""
    if image.code_end >= image.end:
        return {}
    tables: dict[int, list[int]] = {}
    va = image.code_end
    end = image.end
    while va + 16 <= end:
        # Skip the 8 KiB interpreter dispatch table (handled explicitly)
        if image.base == CMS_LOAD_BASE and CMS_INTERP_DISPATCH_VA <= va < CMS_INTERP_DISPATCH_VA + 0x2000:
            va = CMS_INTERP_DISPATCH_VA + 0x2000
            continue
        vals: list[int] = []
        cur = va
        while cur + 4 <= end:
            v = image.u32(cur)
            if image.contains_code(v):
                vals.append(v)
                cur += 4
            else:
                break
        if len(vals) >= 4:
            tables[va] = vals
            va = cur
        else:
            va += 4
    return tables


def _is_wrlink(atom: DecodedAtom) -> bool:
    return atom.unit == "SYS" and atom.csr_bank == CSR_LINK[0] and atom.csr_index == CSR_LINK[1] and atom.mnemonic.startswith("WRCSR")


def _is_rdlink(atom: DecodedAtom) -> bool:
    return atom.unit == "SYS" and atom.csr_bank == CSR_LINK[0] and atom.csr_index == CSR_LINK[1] and atom.mnemonic.startswith("RDCSR")


def _discover_switches(
    image: BinaryImage,
    bundles: list[DecodedBundle],
    ro_tables: dict[int, list[int]],
) -> tuple[dict[int, SwitchInfo], dict[int, SwitchInfo]]:
    """Resolve all switch jump tables by matching literal loads -> SH2ADD -> LD -> WRLINK -> BR_IRAM_LINK/RET."""
    switches_by_dispatch: dict[int, SwitchInfo] = {}
    switches_by_table: dict[int, SwitchInfo] = {}

    # Exclude known non-switch tables (IRAM overlay table 0x1836e0, FPU interp table 0x17f6c0, vector table 0x19fa14)
    # Note: 0x19fa14 IS a switch/dispatch table for string ops if referenced by WRLINK+BR, we let dataflow confirm!
    non_switch_tables = {0x1836E0, 0x179C84}

    # Helper to look up a contiguous code-pointer slice starting at an arbitrary va
    # (supports back-to-back switch tables like 0x1831e0 + 0x1832c0!)
    ro_spans = sorted((va, va + len(vals) * 4, vals) for va, vals in ro_tables.items())

    def lookup_ro_slice(va: int) -> list[int] | None:
        if va in non_switch_tables:
            return None
        if va in ro_tables:
            return ro_tables[va]
        for lo, hi, vals in ro_spans:
            if lo < va < hi and ((va - lo) & 3) == 0:
                sub = vals[(va - lo) // 4 :]
                if len(sub) >= 4:
                    return sub
        return None

    for i, bnd in enumerate(bundles):
        lit = bnd.literal
        if lit is None:
            continue
        vals = lookup_ro_slice(lit)
        if vals is None:
            continue
        # Must be a table with local-ish target spread (or known dispatch table)
        span = max(vals) - min(vals)
        if span > 0x10000:
            continue
        # Find which register received the table base literal
        base_reg: int | None = None
        for a in bnd.alu_atoms:
            if a.use_lit and a.d is not None:
                base_reg = a.d
                break
        if base_reg is None:
            continue

        # Scan forward up to 24 bundles for SH2ADD -> LD -> WRLINK -> IRAM_LINK/RET
        idx_reg: int | None = None
        addr_reg: int | None = base_reg
        loaded_reg: int | None = None
        wrlink_seen = False
        bounds_limit: int | None = None
        bounds_pc: int | None = None
        default_pc: int | None = None
        dispatch_pc: int | None = None

        # Also check 4 bundles backward for bounds check
        for j in range(max(0, i - 4), min(len(bundles), i + 24)):
            nb = bundles[j]
            for a in nb.alu_atoms:
                if a.mnemonic == "SH2ADD" and (a.y == addr_reg or a.x == addr_reg):
                    idx_reg = a.x if a.y == addr_reg else a.y
                    addr_reg = a.d
                elif a.mnemonic in ("ADD", "ADDI") and a.y == addr_reg and a.x is not None:
                    addr_reg = a.d
                elif a.mnemonic in ("ASUB", "ASUBI") and a.use_imm and a.imm is not None and a.imm > 0:
                    if idx_reg is None or a.x == idx_reg:
                        bounds_limit = a.imm + 1
                        bounds_pc = nb.pc
                elif a.mnemonic in ("CATB", "CATBE") and a.x is not None:
                    bounds_pc = nb.pc
                elif _is_wrlink(a) and (loaded_reg is None or a.y == loaded_reg):
                    wrlink_seen = True
            if nb.lsu is not None and not (nb.lsu.op & 4):
                if nb.lsu.y == addr_reg and nb.lsu.d is not None:
                    loaded_reg = nb.lsu.d
            if nb.branch is not None:
                br = nb.branch
                if br.branch_kind == "brcc" and bounds_pc is not None and not wrlink_seen:
                    if br.cc in (7, 3):  # A (above) or AE (above-equal) -> default case
                        default_pc = br.branch_target
                if wrlink_seen and br.branch_kind in ("iram_trampoline", "jmp_link"):
                    dispatch_pc = nb.pc
                    break

        if dispatch_pc is not None:
            # Cap table length if a verified bounds check is tighter (and plausible)
            count = len(vals)
            if bounds_limit is not None and 4 <= bounds_limit <= len(vals):
                count = bounds_limit
            targets = tuple(vals[:count])
            info = SwitchInfo(
                dispatch_pc=dispatch_pc,
                table_va=lit,
                index_reg=idx_reg,
                count=count,
                targets=targets,
                default_pc=default_pc,
                bounds_pc=bounds_pc,
            )
            switches_by_dispatch[dispatch_pc] = info
            switches_by_table[lit] = info

    # Fallback: for any remaining narrow-span .rodata switch table (e.g. loaded via non-standard pattern
    # such as 0x183d5c or shared dispatch like 0x17aed0), scan for references and match nearest WRLINK+BR
    for tbl_va, vals in ro_tables.items():
        if tbl_va in switches_by_table or tbl_va in non_switch_tables:
            continue
        span = max(vals) - min(vals)
        if span >= 0x8000:
            continue
        # Check if any bundle loads this literal
        for i, bnd in enumerate(bundles):
            if bnd.literal != tbl_va:
                continue
            for j in range(i, min(len(bundles), i + 28)):
                nb = bundles[j]
                if nb.branch is not None and nb.branch.branch_kind in ("iram_trampoline", "jmp_link"):
                    if nb.pc not in switches_by_dispatch:
                        info = SwitchInfo(
                            dispatch_pc=nb.pc,
                            table_va=tbl_va,
                            index_reg=None,
                            count=len(vals),
                            targets=tuple(vals),
                        )
                        switches_by_dispatch[nb.pc] = info
                        switches_by_table[tbl_va] = info
                    break

    return switches_by_dispatch, switches_by_table


def _discover_function_entries(
    image: BinaryImage,
    bundles: list[DecodedBundle],
    by_pc: dict[int, DecodedBundle],
    ro_tables: dict[int, list[int]],
    switches_by_table: dict[int, SwitchInfo],
) -> tuple[dict[int, str], dict[int, int], set[int]]:
    """Discover all function entry PCs across direct calls, dispatch tables, pointers, and prologues."""
    entries: dict[int, str] = {}
    direct_calls: dict[int, int] = defaultdict(int)
    interp_targets: set[int] = set()

    # Always mark start of image code if valid
    if image.code_start in by_pc:
        entries[image.code_start] = "entry"

    # 1. Direct CALL targets
    for bnd in bundles:
        br = bnd.branch
        if br is not None and br.branch_kind == "call" and not br.is_iram and br.branch_target is not None:
            tgt = br.branch_target
            direct_calls[tgt] += 1
            if tgt in by_pc:
                entries[tgt] = "direct_call"

    # 2. CMS 4.3.0#7 interpreter dispatch table (2048 entries at 0x17d6c4, tagged low 3 bits)
    if image.base == CMS_LOAD_BASE and image.contains(CMS_INTERP_DISPATCH_VA, CMS_INTERP_DISPATCH_COUNT * 4):
        for idx in range(CMS_INTERP_DISPATCH_COUNT):
            raw = image.u32(CMS_INTERP_DISPATCH_VA + idx * 4)
            tgt = raw & ~7
            if tgt in by_pc:
                interp_targets.add(tgt)
                entries.setdefault(tgt, "interp_dispatch")

    # 3. Function pointer tables in .rodata (exclude resolved switch jump tables)
    switch_case_targets: set[int] = set()
    for sw in switches_by_table.values():
        switch_case_targets.update(sw.targets)

    # Also exclude IRAM overlay table 0x1836e0 (start/end pairs)
    iram_overlay_starts = {lo for lo, _, _ in IRAM_OVERLAYS}
    for tbl_va, vals in ro_tables.items():
        if tbl_va in switches_by_table or tbl_va == 0x1836E0:
            continue
        for v in vals:
            if v in by_pc and v not in switch_case_targets:
                entries.setdefault(v, "func_ptr")

    # 4. Code literals referencing 16-byte aligned non-switch code addresses (callback / fn ptr loads)
    # Only promote if target is 16-byte aligned and not an internal switch target
    for bnd in bundles:
        lit = bnd.literal
        if lit is not None and (lit & 15) == 0 and lit in by_pc and lit not in switch_case_targets:
            # Skip IRAM overlay region end markers
            if image.base == CMS_LOAD_BASE and lit >= 0x1757E0 and lit not in iram_overlay_starts:
                continue
            entries.setdefault(lit, "func_ptr")

    # 5. Prologue / unclaimed leaf-entry scan (16-byte aligned stack-frame or RDCSR %link prologues)
    # Build set of all internal branch targets so we don't split inside a function
    branch_targets: set[int] = set()
    for bnd in bundles:
        br = bnd.branch
        if br is not None and br.branch_kind in ("br", "brcc") and not br.is_iram and br.branch_target is not None:
            branch_targets.add(br.branch_target)

    prev_terminated = True
    for bnd in bundles:
        if prev_terminated and (bnd.pc & 15) == 0 and not bnd.is_nop_only:
            if bnd.pc not in entries and bnd.pc not in switch_case_targets:
                # Check if this looks like a function prologue (SP adjust or RDCSR %link)
                has_prologue = False
                for a in bnd.alu_atoms:
                    if _is_rdlink(a):
                        has_prologue = True
                    if a.mnemonic in ("ADD", "ADDI") and a.d == REG_SP and a.x == REG_SP and a.use_imm and a.imm is not None and a.imm < 0:
                        has_prologue = True
                if has_prologue:
                    entries[bnd.pc] = "prologue"
        br = bnd.branch
        if br is not None and br.branch_kind in ("br", "jmp_link", "iram_trampoline", "jmp_disp"):
            prev_terminated = True
        elif not bnd.is_nop_only:
            prev_terminated = False

    return entries, dict(direct_calls), interp_targets


def _build_function_cfg(
    entry_pc: int,
    source: str,
    next_entry_pc: int,
    image: BinaryImage,
    bundles: list[DecodedBundle],
    by_pc: dict[int, DecodedBundle],
    index_by_pc: dict[int, int],
    all_entries: dict[int, str],
    switches_by_dispatch: dict[int, SwitchInfo],
) -> FunctionCFG:
    """Trace reachable basic blocks from entry_pc and recover CFG + ABI profile."""
    # Step 1: Discover all reachable bundle PCs and block leader PCs inside this function.
    # A branch to another known function entry (other than self) is treated as a tail call.
    leaders: set[int] = {entry_pc}
    visited_pcs: set[int] = set()
    work: deque[int] = deque([entry_pc])
    func_switches: list[SwitchInfo] = []
    seen_switch_pcs: set[int] = set()

    # Soft upper bound to prevent runaway tracing into unrelated regions when an entry has no RET
    # Allow jumping past next_entry_pc only for switch targets or explicit internal branches
    # that don't land on another entry.
    while work:
        pc = work.popleft()
        while pc in by_pc and pc not in visited_pcs:
            # Stop if we fell through into another known function entry (except our own entry)
            if pc != entry_pc and pc in all_entries:
                break
            bnd = by_pc[pc]
            visited_pcs.add(pc)
            next_pc = pc + bnd.size
            br = bnd.branch
            if br is None:
                pc = next_pc
                continue

            if br.branch_kind == "call":
                # Direct call returns to next_pc
                pc = next_pc
                continue
            if br.branch_kind == "call_link":
                pc = next_pc
                continue
            if br.branch_kind == "brcc":
                if not br.is_iram and br.branch_target is not None and br.branch_target in by_pc:
                    tgt = br.branch_target
                    if tgt == entry_pc or tgt not in all_entries:
                        leaders.add(tgt)
                        if tgt not in visited_pcs:
                            work.append(tgt)
                if next_pc in by_pc and (next_pc == entry_pc or next_pc not in all_entries):
                    leaders.add(next_pc)
                pc = next_pc
                continue
            if br.branch_kind == "retcc":
                # Conditional return: fallthrough continues
                if next_pc in by_pc and (next_pc == entry_pc or next_pc not in all_entries):
                    leaders.add(next_pc)
                pc = next_pc
                continue
            if br.branch_kind == "br":
                if not br.is_iram and br.branch_target is not None and br.branch_target in by_pc:
                    tgt = br.branch_target
                    # Internal branch vs tail call:
                    # If target is another function entry, it's a tail call!
                    # Also if target is far away (> 0x4000 bytes) and not a switch target, treat as tail jump.
                    if tgt != entry_pc and tgt in all_entries:
                        break
                    if abs(tgt - entry_pc) > 0x8000:
                        break
                    leaders.add(tgt)
                    if tgt not in visited_pcs:
                        work.append(tgt)
                break
            if br.branch_kind in ("iram_trampoline", "jmp_link"):
                if pc in switches_by_dispatch:
                    sw = switches_by_dispatch[pc]
                    if pc not in seen_switch_pcs:
                        seen_switch_pcs.add(pc)
                        func_switches.append(sw)
                    for tgt in sw.targets:
                        if tgt in by_pc:
                            leaders.add(tgt)
                            if tgt not in visited_pcs:
                                work.append(tgt)
                    if sw.default_pc is not None and sw.default_pc in by_pc:
                        leaders.add(sw.default_pc)
                        if sw.default_pc not in visited_pcs:
                            work.append(sw.default_pc)
                break
            # jmp_disp or unknown terminator
            break

    # Step 2: Partition visited_pcs into BasicBlocks starting at sorted leaders
    valid_leaders = sorted(p for p in leaders if p in visited_pcs)
    leader_set = set(valid_leaders)
    blocks: dict[int, BasicBlock] = {}

    for lpc in valid_leaders:
        bb_bundles: list[DecodedBundle] = []
        pc = lpc
        while pc in visited_pcs:
            if pc != lpc and pc in leader_set:
                break
            bnd = by_pc[pc]
            bb_bundles.append(bnd)
            pc_next = pc + bnd.size
            br = bnd.branch
            if br is not None and br.branch_kind not in ("call", "call_link"):
                break
            pc = pc_next
        if not bb_bundles:
            continue
        end_pc = bb_bundles[-1].pc + bb_bundles[-1].size
        blocks[lpc] = BasicBlock(start_pc=lpc, end_pc=end_pc, bundles=bb_bundles)

    # Step 3: Wire successor/predecessor edges and collect callees/refs/ABI stats
    callees: set[int] = set()
    tail_callees: set[int] = set()
    iram_calls: set[int] = set()
    rodata_refs: set[int] = set()
    string_refs_map: dict[int, str] = {}

    regs_written: set[int] = set()
    regs_read: set[int] = set()
    total_bundles = 0
    non_nop_bundles = 0
    cmit_bundles = 0
    frame_size = 0
    is_leaf = True

    for lpc in valid_leaders:
        bb = blocks[lpc]
        for bnd in bb.bundles:
            total_bundles += 1
            if not bnd.is_nop_only:
                non_nop_bundles += 1
            if bnd.commit:
                cmit_bundles += 1
            if bnd.literal is not None and image.code_end <= bnd.literal < image.end:
                rodata_refs.add(bnd.literal)
                s = image.read_cstr(bnd.literal)
                if s is not None and len(s) >= 4:
                    string_refs_map[bnd.literal] = s
            for a in bnd.atoms:
                for r in a.reads:
                    if r.startswith("r") and r[1:].isdigit():
                        regs_read.add(int(r[1:]))
                for w in a.writes:
                    if w.startswith("r") and w[1:].isdigit():
                        regs_written.add(int(w[1:]))
                if _is_rdlink(a):
                    is_leaf = False
                if a.slot in ("alu0", "alu1") and a.mnemonic in ("ADD", "ADDI"):
                    if a.d == REG_SP and a.x == REG_SP and a.use_imm and a.imm is not None and a.imm < 0:
                        if frame_size == 0:
                            frame_size = -a.imm
                if a.slot == "bru":
                    if a.branch_kind == "call":
                        is_leaf = False
                        if a.is_iram and a.branch_target is not None:
                            iram_calls.add(a.branch_target)
                        elif a.branch_target is not None:
                            callees.add(a.branch_target)
                    elif a.branch_kind == "call_link":
                        is_leaf = False

        last = bb.last_bundle
        fallthrough = last.pc + last.size
        br = last.branch
        if br is None or br.branch_kind in ("call", "call_link"):
            if fallthrough in blocks:
                bb.succs.append(("fallthrough", fallthrough))
            elif fallthrough in all_entries and fallthrough != entry_pc:
                bb.succs.append(("tail_call", fallthrough))
                tail_callees.add(fallthrough)
        elif br.branch_kind == "br":
            if br.is_iram and br.branch_target is not None:
                bb.succs.append(("iram_jump", br.branch_target))
                iram_calls.add(br.branch_target)
            elif br.branch_target in blocks:
                bb.succs.append(("branch", br.branch_target))
            elif br.branch_target is not None:
                bb.succs.append(("tail_call", br.branch_target))
                tail_callees.add(br.branch_target)
        elif br.branch_kind == "brcc":
            if br.is_iram and br.branch_target is not None:
                bb.succs.append(("iram_jump", br.branch_target))
                iram_calls.add(br.branch_target)
            elif br.branch_target in blocks:
                bb.succs.append(("branch_cond", br.branch_target))
            elif br.branch_target is not None:
                bb.succs.append(("tail_call", br.branch_target))
                tail_callees.add(br.branch_target)
            if fallthrough in blocks:
                bb.succs.append(("fallthrough", fallthrough))
            elif fallthrough in all_entries and fallthrough != entry_pc:
                bb.succs.append(("tail_call", fallthrough))
                tail_callees.add(fallthrough)
        elif br.branch_kind == "retcc":
            bb.succs.append(("ret", None))
            if fallthrough in blocks:
                bb.succs.append(("fallthrough", fallthrough))
        elif br.branch_kind in ("iram_trampoline", "jmp_link"):
            if last.pc in switches_by_dispatch:
                sw = switches_by_dispatch[last.pc]
                bb.switch = sw
                seen_tgts: set[int] = set()
                for ci, tgt in enumerate(sw.targets):
                    if tgt in blocks:
                        bb.succs.append((f"switch:{ci}", tgt))
                        seen_tgts.add(tgt)
            else:
                bb.succs.append(("ret", None))
        elif br.branch_kind == "jmp_disp":
            bb.succs.append(("indirect_jmp", None))

    # Populate preds
    for lpc, bb in blocks.items():
        for _, tgt in bb.succs:
            if tgt is not None and tgt in blocks:
                if lpc not in blocks[tgt].preds:
                    blocks[tgt].preds.append(lpc)

    # Determine ABI mode
    cmit_ratio = cmit_bundles / total_bundles if total_bundles else 0.0
    touches_guest = bool(regs_written & GUEST_FIXED_REGS)
    if cmit_ratio < 0.25:
        abi_mode = "guest-preserving-no-CMIT"
    elif touches_guest:
        abi_mode = "full-reg+CMIT"
    else:
        abi_mode = "guest-preserving+CMIT"

    # Estimate arguments read before written in entry block (or overall args_used)
    entry_written: set[int] = set()
    args_read_live: set[int] = set()
    for lpc in valid_leaders[:3]:
        for bnd in blocks[lpc].bundles:
            # Parallel read before write within bundle
            for a in bnd.atoms:
                for r in a.reads:
                    if r.startswith("r") and r[1:].isdigit():
                        rn = int(r[1:])
                        if rn in ARG_REGS and rn not in entry_written:
                            args_read_live.add(rn)
            for a in bnd.atoms:
                for w in a.writes:
                    if w.startswith("r") and w[1:].isdigit():
                        entry_written.add(int(w[1:]))
    # If r40..r4k is read, contiguous args up to max arg reg
    if args_read_live:
        max_arg = max(args_read_live)
        args_used = tuple(r for r in ARG_REGS if r <= max_arg)
    else:
        args_used = ()

    func_end = max((bb.end_pc for bb in blocks.values()), default=entry_pc)

    return FunctionCFG(
        entry_pc=entry_pc,
        end_pc=func_end,
        source=source,
        blocks=blocks,
        block_order=valid_leaders,
        switches=func_switches,
        callees=callees,
        tail_callees=tail_callees,
        iram_calls=iram_calls,
        rodata_refs=rodata_refs,
        string_refs=sorted(string_refs_map.items()),
        abi_mode=abi_mode,
        cmit_ratio=cmit_ratio,
        frame_size=frame_size,
        is_leaf=is_leaf,
        args_used=args_used,
        writes_ret=(RET_REG in regs_written),
        regs_written=frozenset(regs_written),
        regs_read=frozenset(regs_read),
        bundle_count=total_bundles,
        non_nop_bundles=non_nop_bundles,
    )


def analyze_program(
    image: BinaryImage,
    isa: IsaTable | None = None,
) -> ProgramCFG:
    """Decode an entire TM5800 image and recover all functions, switches, and CFGs."""
    table = isa or load_isa_table()
    bundles = decode_stream(image, image.code_start, image.code_end, isa=table)
    by_pc = {b.pc: b for b in bundles}
    index_by_pc = {b.pc: i for i, b in enumerate(bundles)}

    ro_tables = _scan_rodata_code_tables(image)
    switches_by_dispatch, switches_by_table = _discover_switches(image, bundles, ro_tables)
    entries, direct_calls, interp_targets = _discover_function_entries(
        image, bundles, by_pc, ro_tables, switches_by_table
    )

    sorted_entries = sorted(entries.keys())
    functions: dict[int, FunctionCFG] = {}
    for idx, epc in enumerate(sorted_entries):
        next_epc = sorted_entries[idx + 1] if idx + 1 < len(sorted_entries) else image.code_end
        functions[epc] = _build_function_cfg(
            epc,
            entries[epc],
            next_epc,
            image,
            bundles,
            by_pc,
            index_by_pc,
            entries,
            switches_by_dispatch,
        )

    return ProgramCFG(
        image=image,
        bundles=bundles,
        by_pc=by_pc,
        index_by_pc=index_by_pc,
        switches_by_dispatch=switches_by_dispatch,
        switches_by_table=switches_by_table,
        functions=functions,
        direct_call_counts=direct_calls,
        interp_targets=interp_targets,
    )
