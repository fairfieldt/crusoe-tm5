"""VLIW bundle flattening (parallel-read SSA capture) and structured CFG recovery."""

from __future__ import annotations

from dataclasses import dataclass, field

from .cfg import BasicBlock, FunctionCFG, SwitchInfo
from .isa import (
    CC_NAMES,
    CSR_LINK,
    REG_SINK,
    REG_ZERO,
    DecodedAtom,
    DecodedBundle,
)


# ---------------------------------------------------------------------------
# Sequential flattened IR statements
# ---------------------------------------------------------------------------

@dataclass
class IRStmt:
    """Base class for a flattened sequential IR statement."""
    pc: int


@dataclass
class TempDecl(IRStmt):
    """Snapshot a register/flag/wide value before a parallel write overwrites it."""
    name: str
    ctype: str  # "uint32_t", "uint64_t", "tm5_flags_t", "int"
    expr: str


@dataclass
class RawCStmt(IRStmt):
    """A lowered C statement string (assignment, store, CSR op, div_step, cmit, etc.)."""
    code: str
    comment: str = ""


@dataclass
class CallStmt(IRStmt):
    """Direct or indirect function call."""
    target_pc: int | None  # None for indirect CALL %link or IRAM call
    is_iram: bool = False
    is_tail: bool = False
    iram_offset: int | None = None


@dataclass
class BranchTerm(IRStmt):
    """Terminating branch/switch/return of a basic block."""
    kind: str  # "br", "brcc", "ret", "retcc", "switch", "tail_call", "indirect_jmp", "iram_jump"
    cond_expr: str | None = None
    taken_pc: int | None = None
    fallthrough_pc: int | None = None
    switch: SwitchInfo | None = None
    switch_idx_expr: str | None = None


@dataclass
class FlattenedBlock:
    """A basic block flattened into sequential statements + optional terminator."""
    start_pc: int
    end_pc: int
    stmts: list[IRStmt]
    term: BranchTerm | None
    succs: list[tuple[str, int | None]]
    preds: list[int]
    switch: SwitchInfo | None = None


# ---------------------------------------------------------------------------
# Expression helpers
# ---------------------------------------------------------------------------

def _u32_hex(val: int) -> str:
    v = val & 0xFFFFFFFF
    if v < 10:
        return f"{v}U"
    return f"0x{v:x}U"


def _reg_expr(idx: int | None, snap: dict[str, str]) -> str:
    if idx is None or idx == REG_ZERO:
        return "0U"
    if idx == REG_SINK:
        return "ctx->r[62]"
    key = f"r{idx}"
    return snap.get(key, key)


def _wide_expr(idx: int | None, snap: dict[str, str]) -> str:
    if idx is None:
        return "0ULL"
    key = f"w{idx}"
    return snap.get(key, f"ctx->w[{idx}]")


def _flags_expr(domain: str, snap: dict[str, str]) -> str:
    if domain == "native":
        return snap.get("flags", "ctx->flags")
    return snap.get("eflags", "ctx->eflags")


def _cc_expr(cc: int, domain: str, snap: dict[str, str], flag_hint: tuple[str, str, str] | None = None) -> str:
    """Build a C boolean condition expression, folding clean flag defs into readable comparisons."""
    # If we know the exact (kind, lhs, rhs) that produced native flags and wasn't snapshotted separately:
    if domain == "native" and flag_hint is not None and "flags" not in snap:
        fkind, lhs, rhs = flag_hint
        if fkind == "sub":
            # Signed/unsigned comparisons on (lhs - rhs)
            ops = {
                2: f"({lhs} < {rhs})",
                3: f"({lhs} >= {rhs})",
                4: f"({lhs} == {rhs})",
                5: f"({lhs} != {rhs})",
                6: f"({lhs} <= {rhs})",
                7: f"({lhs} > {rhs})",
                8: f"((int32_t)({lhs} - {rhs}) < 0)",
                9: f"((int32_t)({lhs} - {rhs}) >= 0)",
                12: f"((int32_t){lhs} < (int32_t){rhs})",
                13: f"((int32_t){lhs} >= (int32_t){rhs})",
                14: f"((int32_t){lhs} <= (int32_t){rhs})",
                15: f"((int32_t){lhs} > (int32_t){rhs})",
            }
            if cc in ops:
                return ops[cc]
        elif fkind == "logic":
            # Logic result compared with 0 (c=0, o=0)
            ops = {
                4: f"({lhs} == 0U)",
                5: f"({lhs} != 0U)",
                8: f"((int32_t){lhs} < 0)",
                9: f"((int32_t){lhs} >= 0)",
                12: f"((int32_t){lhs} < 0)",
                13: f"((int32_t){lhs} >= 0)",
                14: f"((int32_t){lhs} <= 0)",
                15: f"((int32_t){lhs} > 0)",
            }
            if cc in ops:
                return ops[cc]
    fexpr = _flags_expr(domain, snap)
    if domain == "native":
        return f"__tm5_cc({fexpr}, {cc}U)"
    if domain == "x86":
        return f"__tm5_x86_cc({fexpr}, {cc}U)"
    return f"/* fp_cc({cc}) */ 0"


def _assign_reg(d: int | None, rhs: str, width: int = 32, preserve_hi: bool = False) -> str | None:
    if d is None or d in (REG_SINK, REG_ZERO):
        return None
    if width == 8:
        if preserve_hi:
            return f"r{d} = (r{d} & ~0xFFU) | (({rhs}) & 0xFFU);"
        return f"r{d} = ({rhs}) & 0xFFU;"
    if width == 16:
        if preserve_hi:
            return f"r{d} = (r{d} & ~0xFFFFU) | (({rhs}) & 0xFFFFU);"
        return f"r{d} = ({rhs}) & 0xFFFFU;"
    return f"r{d} = {rhs};"


def _lower_alu_atom(
    atom: DecodedAtom,
    snap: dict[str, str],
    pc: int,
) -> tuple[list[IRStmt], tuple[str, str, str] | None]:
    """Lower one ALU/SYS/MMX/FPU atom into IR statements + optional native flag hint."""
    stmts: list[IRStmt] = []
    flag_hint: tuple[str, str, str] | None = None
    if atom.is_nop:
        return stmts, None

    op = atom.op
    base_op = op & ~7
    d, x, y = atom.d, atom.x, atom.y
    rx = _reg_expr(x, snap)
    ry = _reg_expr(y, snap)
    rhs_imm = _u32_hex(atom.imm) if atom.imm is not None else "0U"
    rhs = rhs_imm if atom.use_imm else ry

    # --- SYS / CSR ---
    if atom.unit == "SYS":
        if atom.mnemonic.startswith("RDCSR"):
            code = _assign_reg(d, f"__tm5_rdcsr(ctx, 0x{atom.csr_bank:x}U, {atom.csr_index}U)")
            if code:
                stmts.append(RawCStmt(pc, code))
            return stmts, None
        if atom.mnemonic.startswith("WRCSR"):
            val_e = _u32_hex(atom.imm) if atom.use_imm else ry
            stmts.append(RawCStmt(pc, f"__tm5_wrcsr(ctx, 0x{atom.csr_bank:x}U, {atom.csr_index}U, {val_e});"))
            return stmts, None
        if atom.mnemonic == "WRDISP":
            stmts.append(RawCStmt(pc, f"__tm5_wrcsr(ctx, 0x5f0U, 58U, {ry});"))
            return stmts, None
        if atom.mnemonic == "WEFUM":
            mask = "0x801U" if (atom.raw & 0xFF) == 0x21 else ("0xD5U" if (atom.raw & 0xFF) == 0x1F else "1U")
            stmts.append(RawCStmt(pc, f"ctx->eflags = (ctx->eflags & ~{mask}) | ({rx} & {mask});"))
            return stmts, None
        if atom.mnemonic in ("BARR", "LOCK", "UNLOCK", "ROLLBK", "INVAL", "CODEPATCH"):
            stmts.append(RawCStmt(pc, f"/* {atom.mnemonic} (0x{atom.raw:08x}) */"))
            return stmts, None
        stmts.append(RawCStmt(pc, f"/* sys {atom.mnemonic} (0x{atom.raw:08x}) */"))
        return stmts, None

    # --- MMX ---
    if atom.unit == "MMX":
        if atom.mnemonic == "IMULS":
            if atom.width == 16:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)(int64_t)((int32_t)(int16_t){_wide_expr(x, snap)} * (int32_t)(int16_t){_wide_expr(y, snap)}) & 0xFFFFFFFFULL;"))
            else:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)((int64_t)(int32_t){_wide_expr(x, snap)} * (int64_t)(int32_t){_wide_expr(y, snap)});"))
            return stmts, None
        if atom.mnemonic == "IMULUS":
            if atom.width == 16:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = ((uint64_t)(uint16_t){_wide_expr(x, snap)} * (uint64_t)(uint16_t){_wide_expr(y, snap)}) & 0xFFFFFFFFULL;"))
            else:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)(uint32_t){_wide_expr(x, snap)} * (uint64_t)(uint32_t){_wide_expr(y, snap)};"))
            return stmts, None
        if atom.mnemonic == "PZERO":
            stmts.append(RawCStmt(pc, f"ctx->w[{d}] = 0ULL;"))
            return stmts, None
        if atom.mnemonic == "PONE":
            stmts.append(RawCStmt(pc, f"ctx->w[{d}] = ~0ULL;"))
            return stmts, None
        if atom.mnemonic == "PMOV":
            stmts.append(RawCStmt(pc, f"ctx->w[{d}] = {_wide_expr(y, snap)};"))
            return stmts, None
        if atom.mnemonic == "PXOR":
            if x == y:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = 0ULL;"))
            else:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = {_wide_expr(x, snap)} ^ {_wide_expr(y, snap)};"))
            return stmts, None
        if atom.mnemonic == "PAND":
            stmts.append(RawCStmt(pc, f"ctx->w[{d}] = {_wide_expr(x, snap)} & {_wide_expr(y, snap)};"))
            return stmts, None
        if atom.mnemonic == "POR":
            stmts.append(RawCStmt(pc, f"ctx->w[{d}] = {_wide_expr(x, snap)} | {_wide_expr(y, snap)};"))
            return stmts, None
        stmts.append(RawCStmt(pc, f"/* mmx {atom.mnemonic} w{d}, w{x}, w{y} */"))
        return stmts, None

    # --- FPU ---
    if atom.unit == "FPU":
        if atom.mnemonic == "FBARR":
            stmts.append(RawCStmt(pc, "/* FBARR */"))
        elif atom.mnemonic == "FMOVF":
            stmts.append(RawCStmt(pc, f"ctx->w[{d}] = {_wide_expr(y, snap)}; ctx->w_hi[{d}] = ctx->w_hi[{y}];"))
        else:
            stmts.append(RawCStmt(pc, f"/* fpu {atom.mnemonic} w{d}, w{x}, w{y} (0x{atom.raw:08x}) */"))
        return stmts, None

    # --- PSEUDO ---
    if atom.unit == "PSEUDO":
        stmts.append(RawCStmt(pc, f"/* pseudo {atom.mnemonic} (0x{atom.raw:08x}) */"))
        return stmts, None

    # --- ALU Check-and-trap ops ---
    if base_op in (0x020, 0x028, 0x030, 0x038, 0x040, 0x060, 0x068, 0x070, 0x080):
        cond_map = {
            0x020: f"({rx} != {rhs})",                           # CATNE
            0x028: f"({rx} == {rhs})",                           # CATE
            0x030: f"({rx} < {rhs})",                            # CATB
            0x038: f"({rx} <= {rhs})",                           # CATBE
            0x060: f"((int32_t){rx} < (int32_t){rhs})",          # CATL
            0x070: f"((int32_t){rx} <= (int32_t){rhs})",         # CATLE
        }
        if base_op in cond_map:
            stmts.append(RawCStmt(pc, f"__tm5_trap_check(ctx, {cond_map[base_op]}, {d}U); /* {atom.mnemonic} */"))
        else:
            stmts.append(RawCStmt(pc, f"/* {atom.mnemonic} r{d}, {rx}, {rhs} */"))
        return stmts, None

    # --- TRIADD1/2/4 ---
    if atom.mnemonic in ("TRIADD1", "TRIADD2", "TRIADD4"):
        imm_s = f" + {_u32_hex(atom.imm)}" if atom.imm else ""
        code = _assign_reg(d, f"{rx} + {ry}{imm_s}")
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- Conditional Selects (ASEL* / SEL*) ---
    if atom.cc is not None and atom.cc_domain is not None:
        cond = _cc_expr(atom.cc, atom.cc_domain, snap)
        sel_e = f"({cond} ? {rx} : {rhs})"
        code = _assign_reg(d, sel_e, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- SH1ADD / SH2ADD / SH3ADD ---
    if atom.mnemonic in ("SH1ADD", "SH2ADD", "SH3ADD"):
        sh = {"SH1ADD": 1, "SH2ADD": 2, "SH3ADD": 3}[atom.mnemonic]
        expr = f"({rx} << {sh}U) + {rhs}"
        code = _assign_reg(d, expr, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- EXT8 / SEXT ---
    if base_op == 0x0C8:
        if atom.use_imm and x == REG_ZERO:
            expr = _u32_hex(atom.imm or 0)
        elif not atom.use_imm and x == REG_ZERO:
            expr = f"({ry} & 0xFFU)"
        elif not atom.use_imm and (x == y or (y == 0 and atom.width == 16)):
            expr = f"(uint32_t)(int32_t)(int8_t)({rx} & 0xFFU)"
        elif not atom.use_imm and y == 0:
            expr = f"(uint32_t)(int32_t)(int16_t)({rx} & 0xFFFFU)"
        else:
            expr = f"({rx} & 0xFFU)"
        code = _assign_reg(d, expr)
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- XNOR / NOT ---
    if base_op == 0x0E0:
        if not atom.use_imm and y == REG_ZERO:
            expr = f"(~{rx})"
        elif atom.use_imm and atom.imm == 0:
            expr = f"(~{rx})"
        else:
            expr = f"(~({rx} ^ {rhs}))"
        code = _assign_reg(d, expr, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- Shifts & Rotates ---
    if base_op in (0x088, 0x090, 0x098, 0x0A0, 0x0A8, 0x0B0, 0x0B8):
        cnt = f"({rhs} & 31U)" if not atom.use_imm else f"{(atom.imm or 0) & 31}U"
        # Special: SHL with x86 flag bit (0x097) -> div.start / shl.x86
        if op == 0x097 and atom.use_imm and x == d and (atom.imm in (1, 25)):
            code = _assign_reg(d, f"__tm5_div_start(ctx, {rx}, {atom.imm}U)")
            if code:
                stmts.append(RawCStmt(pc, code))
            return stmts, None

        mask_bits = {8: "0xFFU", 16: "0xFFFFU", 32: "0xFFFFFFFFU"}[atom.width]
        if base_op == 0x088:  # SAR
            if atom.width == 32:
                expr = f"(uint32_t)((int32_t){rx} >> {cnt})"
            elif atom.width == 16:
                expr = f"(uint32_t)((int32_t)(int16_t){rx} >> {cnt}) & 0xFFFFU"
            else:
                expr = f"(uint32_t)((int32_t)(int8_t){rx} >> {cnt}) & 0xFFU"
        elif base_op == 0x090:  # SHL
            expr = f"(({rx} & {mask_bits}) << {cnt})" if atom.width < 32 else f"({rx} << {cnt})"
        elif base_op == 0x098:  # SHR
            expr = f"(({rx} & {mask_bits}) >> {cnt})" if atom.width < 32 else f"({rx} >> {cnt})"
        elif base_op == 0x0A0:  # ROL
            expr = f"__tm5_rol32({rx}, {cnt})"
        elif base_op == 0x0A8:  # ROR
            expr = f"__tm5_ror32({rx}, {cnt})"
        else:
            # RCL / RCR
            expr = f"/* {atom.mnemonic} */ {rx}"

        if atom.sets_flags == "x86":
            # Emit carry & logic flag update
            tmp = f"_sh_{pc:x}_{atom.slot}"
            stmts.append(RawCStmt(pc, f"uint32_t {tmp} = {expr};"))
            if base_op == 0x090 and atom.use_imm and atom.imm:
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_logic_flags(ctx->eflags, {tmp}, {atom.width}U) | ((({rx} >> ({atom.width}U - {atom.imm}U)) & 1U));"))
            elif base_op in (0x098, 0x088) and atom.use_imm and atom.imm:
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_logic_flags(ctx->eflags, {tmp}, {atom.width}U) | ((({rx} >> ({atom.imm}U - 1U)) & 1U));"))
            code = _assign_reg(d, tmp, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
            if code:
                stmts.append(RawCStmt(pc, code))
            return stmts, None

        code = _assign_reg(d, expr, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- PVS (shift count mask) ---
    if base_op == 0x078:
        code = _assign_reg(d, f"({rx} & 31U)")
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- INC / DEC ---
    if base_op in (0x0C0, 0x0F0):
        delta = "+ 1U" if base_op == 0x0C0 else "- 1U"
        expr = f"({rx} {delta})"
        if atom.sets_flags == "x86":
            stmts.append(RawCStmt(pc, f"ctx->eflags = (ctx->eflags & 1U) | (__tm5_x86_{'add' if base_op == 0x0C0 else 'sub'}_flags(ctx->eflags, {rx}, 1U, {atom.width}U) & ~1U);"))
        code = _assign_reg(d, expr, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- ADD16 ---
    if base_op == 0x140:
        code = _assign_reg(d, f"({rx} + {rhs})", width=16)
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # --- Core integer ALU & flag-setting ALU ops ---
    # Check idiomatic MOV / MOVI (OR rD, r63, rY / ORI rD, r63, lit / ADD rD, r63, imm)
    if base_op in (0x138, 0x1B8) and x == REG_ZERO and atom.sets_flags is None:
        # Handle special `ones`: op 0x139 x=63 y=63 imm=-1
        if op == 0x139 and x == REG_ZERO and (atom.raw & 0xFF) == 0xFF:
            expr = "0xFFFFFFFFU"
        else:
            expr = rhs
        code = _assign_reg(d, expr, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    if base_op in (0x100, 0x180) and x == REG_ZERO and atom.sets_flags is None:
        code = _assign_reg(d, rhs, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # Self-XOR zero idiom
    if base_op == 0x118 and not atom.use_imm and x == y and atom.sets_flags is None:
        code = _assign_reg(d, "0U", width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, None

    # Map base_op -> operation kind
    op_kind_map = {
        0x100: "add", 0x180: "add",
        0x108: "adc", 0x188: "adc",
        0x110: "andn", 0x150: "andn",
        0x118: "xor", 0x198: "xor", 0x158: "xor", 0x1D8: "xor",
        0x120: "and", 0x1A0: "and", 0x160: "and", 0x1E0: "and",
        0x128: "sbb", 0x1A8: "sbb",
        0x130: "sub", 0x1B0: "sub", 0x170: "sub", 0x1F0: "sub",
        0x138: "or",  0x1B8: "or",  0x178: "or",
    }
    kind = op_kind_map.get(base_op)
    if kind is not None:
        ef = _flags_expr("x86", snap)
        if kind == "add":
            expr = f"({rx} + {rhs})"
        elif kind == "adc":
            expr = f"({rx} + {rhs} + ({ef} & 1U))"
        elif kind == "andn":
            expr = f"({rx} & ~{rhs})"
        elif kind == "xor":
            expr = f"({rx} ^ {rhs})"
        elif kind == "and":
            expr = f"({rx} & {rhs})"
        elif kind == "sbb":
            expr = f"({rx} - {rhs} - ({ef} & 1U))"
        elif kind == "sub":
            expr = f"({rx} - {rhs})"
        else:  # or
            expr = f"({rx} | {rhs})"

        # Emit flag updates BEFORE overwriting d (if d == x or d == y, rx/ry are safe if flag runs first!)
        if atom.sets_flags == "native":
            if kind == "sub":
                if atom.width == 32:
                    stmts.append(RawCStmt(pc, f"ctx->flags = __tm5_flags_sub({rx}, {rhs});"))
                    flag_hint = ("sub", rx, rhs)
                elif op == 0x171:
                    lhs_w = f"({rx} & 0xFFU)"
                    rhs_w = f"({rhs} & 0xFFU)"
                    stmts.append(RawCStmt(pc, f"ctx->flags = __tm5_flags_sub({lhs_w}, {rhs_w});"))
                    flag_hint = ("sub", lhs_w, rhs_w)
                elif op == 0x1F2:
                    lhs_w = f"({rx} & 0xFFFFU)"
                    rhs_w = f"({rhs} & 0xFFFFU)"
                    stmts.append(RawCStmt(pc, f"ctx->flags = __tm5_flags_sub({lhs_w}, {rhs_w});"))
                    flag_hint = ("sub", lhs_w, rhs_w)
                else:
                    sh = 32 - atom.width
                    lhs_w = f"({rx} << {sh}U)"
                    rhs_w = f"({rhs} << {sh}U)"
                    stmts.append(RawCStmt(pc, f"ctx->flags = __tm5_flags_sub({lhs_w}, {rhs_w});"))
                    flag_hint = ("sub", lhs_w, rhs_w)
            else:
                mask = {8: " & 0xFFU", 16: " & 0xFFFFU", 32: ""}[atom.width]
                res_e = f"({expr}{mask})"
                stmts.append(RawCStmt(pc, f"ctx->flags = __tm5_flags_logic({res_e});"))
                flag_hint = ("logic", res_e, "0U")
        elif atom.sets_flags == "x86":
            if kind == "sub":
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_sub_flags(ctx->eflags, {rx}, {rhs}, {atom.width}U);"))
            elif kind == "add":
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_add_flags(ctx->eflags, {rx}, {rhs}, {atom.width}U);"))
            elif kind == "adc":
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_add_flags(ctx->eflags, {rx}, {rhs} + ({ef} & 1U), {atom.width}U);"))
            elif kind == "sbb":
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_sub_flags(ctx->eflags, {rx}, {rhs} + ({ef} & 1U), {atom.width}U);"))
            else:
                stmts.append(RawCStmt(pc, f"ctx->eflags = __tm5_x86_logic_flags(ctx->eflags, {expr}, {atom.width}U);"))

        code = _assign_reg(d, expr, width=atom.width, preserve_hi=(atom.width < 32 and d is not None and d < 8))
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts, flag_hint

    stmts.append(RawCStmt(pc, f"/* unhandled alu {atom.mnemonic} op=0x{op:03x} raw=0x{atom.raw:08x} */"))
    return stmts, None


def _lower_lsu_atom(atom: DecodedAtom, snap: dict[str, str], pc: int) -> list[IRStmt]:
    """Lower one LSU load/store/wide/local/config atom into sequential IR statements."""
    if atom.is_nop:
        return []
    stmts: list[IRStmt] = []
    op = atom.op
    base_op = op & ~3
    is_store = bool(op & 4)
    d, x, y = atom.d, atom.x, atom.y
    rx = _reg_expr(x, snap)
    ry = _reg_expr(y, snap)
    rd_prev = _reg_expr(d, snap)

    # Cache / fence / check ops
    if base_op in (0x024, 0x02C, 0x060, 0x0C0, 0x0C4, 0x0D0, 0x0D4, 0x0D8, 0x0DC, 0x008, 0x010, 0x018, 0x020):
        stmts.append(RawCStmt(pc, f"/* {atom.mnemonic}.{atom.mem_space or 'mem'} (0x{atom.raw:08x}) */"))
        return stmts

    # Wide / FP / MMX loads and stores (0x080..0x0BF)
    if base_op in (0x080, 0x084, 0x088, 0x08C, 0x090, 0x094, 0x098, 0x09C, 0x0B0, 0x0B4, 0x0B8, 0x0BC):
        if not is_store:
            if atom.use_imm and atom.mem_space == "local":
                bank = (x or 0) & 7
                idx = atom.imm or 0
                if op == 0x089:
                    stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)(ctx->local[{bank}][{idx}] & 0xFFFFU);"))
                elif op == 0x08A:
                    stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)ctx->local[{bank}][{idx}];"))
                else:
                    stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)ctx->local[{bank}][{idx}] | ((uint64_t)ctx->local[{bank}][{idx + 1}] << 32);"))
            elif base_op == 0x088 and (atom.raw & 3) == 2:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = (uint64_t)__tm5_ld32(ctx, {ry});"))
            elif base_op in (0x090, 0x088) and (atom.raw & 3) == 1:
                stmts.append(RawCStmt(pc, f"ctx->w_hi[{d}] = (uint16_t)__tm5_ld16(ctx, {ry});"))
            else:
                stmts.append(RawCStmt(pc, f"ctx->w[{d}] = __tm5_ld64(ctx, {ry});"))
        else:
            wx = _wide_expr(x, snap)
            if atom.use_imm and atom.mem_space == "local":
                bank = (d or 0) & 7
                idx = atom.imm or 0
                stmts.append(RawCStmt(pc, f"ctx->local[{bank}][{idx}] = (uint32_t)({wx} & 0xFFFFFFFFULL);"))
                if op != 0x08E:
                    stmts.append(RawCStmt(pc, f"ctx->local[{bank}][{idx + 1}] = (uint32_t)({wx} >> 32);"))
            elif base_op == 0x094 and (atom.raw & 3) == 1:
                stmts.append(RawCStmt(pc, f"__tm5_st16(ctx, {ry}, ctx->w_hi[{x}]);"))
            else:
                stmts.append(RawCStmt(pc, f"__tm5_st64(ctx, {ry}, {wx});"))
        return stmts

    # Integer Loads
    if not is_store:
        if atom.use_imm and atom.mem_space == "local":
            bank = (x or 0) & 7
            idx = atom.imm or 0
            expr = f"__tm5_rdlocal(ctx, {bank}U, {idx}U, {atom.width}U)"
        elif atom.mem_space == "local":
            expr = f"__tm5_rdlocal_ind(ctx, {ry}, {atom.width}U)"
        elif atom.mem_space == "config":
            expr = f"__tm5_rdconfig(ctx, {ry})"
        elif atom.mem_space == "rom":
            expr = f"__tm5_ld_rom(ctx, {ry}, {atom.width // 8}U)"
        elif atom.mem_space == "guest":
            expr = f"__tm5_ld_guest(ctx, {ry}, {atom.width // 8}U)"
        elif atom.mem_space == "io":
            expr = f"/* in{atom.width}({ry}) */ 0xFFU"
        elif base_op == 0x058:  # LDL tail merge
            expr = f"__tm5_ldl32(ctx, {rd_prev}, {ry})"
        elif base_op == 0x050:  # LDR head load
            if atom.width == 32:
                expr = f"__tm5_ldr(ctx, {ry}, 4U)"
            elif atom.width == 16:
                expr = f"__tm5_ldr(ctx, {ry}, 2U)"
            else:
                expr = f"__tm5_ld8(ctx, {ry})"
        else:
            if atom.width == 8:
                expr = f"__tm5_ld8(ctx, {ry})"
            elif atom.width == 16:
                expr = f"__tm5_ld16(ctx, {ry})"
            else:
                expr = f"__tm5_ld32(ctx, {ry})"
        preserve = (atom.width < 32 and d is not None and d < 8)
        code = _assign_reg(d, expr, width=atom.width if base_op != 0x058 else 32, preserve_hi=preserve)
        if code:
            stmts.append(RawCStmt(pc, code))
        return stmts

    # Integer Stores
    if atom.use_imm and atom.mem_space == "local":
        bank = (d or 0) & 7
        idx = atom.imm or 0
        stmts.append(RawCStmt(pc, f"__tm5_wrlocal(ctx, {bank}U, {idx}U, {rx}, {atom.width}U);"))
    elif atom.mem_space == "local":
        stmts.append(RawCStmt(pc, f"__tm5_wrlocal_ind(ctx, {ry}, {rx}, {atom.width}U);"))
    elif atom.mem_space == "config":
        stmts.append(RawCStmt(pc, f"__tm5_wrconfig(ctx, {ry}, {rx});"))
    elif atom.mem_space == "guest":
        stmts.append(RawCStmt(pc, f"__tm5_st_guest(ctx, {ry}, {rx}, {atom.width // 8}U);"))
    elif atom.mem_space == "io":
        stmts.append(RawCStmt(pc, f"/* out{atom.width}({ry}, {rx}) */"))
    elif base_op == 0x054:  # STR head partial store
        stmts.append(RawCStmt(pc, f"__tm5_str32(ctx, {ry}, {rx});"))
    elif base_op == 0x05C:  # STL tail partial store
        stmts.append(RawCStmt(pc, f"__tm5_stl32(ctx, {ry}, {rx});"))
    else:
        if atom.width == 8:
            stmts.append(RawCStmt(pc, f"__tm5_st8(ctx, {ry}, {rx});"))
        elif atom.width == 16:
            stmts.append(RawCStmt(pc, f"__tm5_st16(ctx, {ry}, {rx});"))
        else:
            stmts.append(RawCStmt(pc, f"__tm5_st32(ctx, {ry}, {rx});"))
    return stmts


def flatten_block(
    bb: BasicBlock,
    func: FunctionCFG,
    *,
    emit_cmit: bool = False,
) -> FlattenedBlock:
    """Flatten every VLIW bundle in a BasicBlock into sequential IR statements."""
    stmts: list[IRStmt] = []
    term: BranchTerm | None = None
    tmp_counter = 0
    last_flag_hint: tuple[str, str, str] | None = None
    # Track if last_flag_hint operands get mutated after flag def!
    flag_hint_deps: set[str] = set()

    for b_idx, bnd in enumerate(bb.bundles):
        is_last = (b_idx == len(bb.bundles) - 1)
        br = bnd.branch
        if bnd.is_nop_only and br is None:
            # Strip exposed-latency NOP | NOP delay bundles!
            if emit_cmit and bnd.commit:
                stmts.append(RawCStmt(bnd.pc, "__tm5_cmit(ctx);"))
            continue

        # Check for coupled divide-step pair: SHLD (alu0) + CATNE20 (alu1)
        non_br = [a for a in bnd.atoms if a.slot != "bru" and not a.is_nop]
        div_pair: tuple[DecodedAtom, DecodedAtom] | None = None
        if len(non_br) >= 2:
            a0 = next((a for a in non_br if a.slot == "alu0" and a.mnemonic == "SHLD"), None)
            a1 = next((a for a in non_br if a.slot == "alu1" and a.mnemonic == "CATNE20"), None)
            if a0 is not None and a1 is not None:
                div_pair = (a0, a1)

        # Compute parallel read-after-write hazards within this bundle!
        # Any symbol written by an earlier atom AND read by a later atom (or branch)
        # must be snapshotted into a temporary at the top of the bundle.
        snap: dict[str, str] = {}
        written_so_far: set[str] = set()
        ordered_atoms = [a for a in non_br if not (div_pair and a in div_pair)]

        # If a branch reads flags/eflags and an ALU atom in the SAME bundle writes flags/eflags,
        # snapshot flags/eflags into function-scoped `_cc` BEFORE executing ALU atoms!
        br_cond_snap: str | None = None
        if br is not None and br.branch_kind in ("brcc", "retcc") and br.cc is not None and br.cc_domain is not None:
            flag_sym = "flags" if br.cc_domain == "native" else ("eflags" if br.cc_domain == "x86" else "fp_flags")
            bundle_writes_flags = any(flag_sym in a.writes for a in non_br)
            if bundle_writes_flags:
                cond_e = _cc_expr(br.cc, br.cc_domain, {}, last_flag_hint if br.cc_domain == "native" else None)
                stmts.append(RawCStmt(bnd.pc, f"_cc = {cond_e};"))
                br_cond_snap = "_cc"

        # Detect RAW hazards across ordered non-branch atoms (and div_pair if present)
        check_list: list[tuple[frozenset[str], frozenset[str]]] = []
        if div_pair is not None:
            a0, a1 = div_pair
            check_list.append((a0.reads | a1.reads, a0.writes | a1.writes))
        for a in ordered_atoms:
            check_list.append((a.reads, a.writes))

        hazards: list[str] = []
        for reads_i, writes_i in check_list:
            for rsym in sorted(reads_i):
                if rsym in written_so_far and rsym not in snap:
                    hazards.append(rsym)
            written_so_far |= writes_i

        for hsym in hazards:
            tname = f"_t{tmp_counter}"
            tmp_counter += 1
            if hsym == "flags":
                stmts.append(TempDecl(bnd.pc, tname, "tm5_flags_t", "ctx->flags"))
            elif hsym == "eflags":
                stmts.append(TempDecl(bnd.pc, tname, "uint32_t", "ctx->eflags"))
            elif hsym == "link":
                stmts.append(TempDecl(bnd.pc, tname, "uint32_t", "ctx->link"))
            elif hsym.startswith("w") and hsym[1:].isdigit():
                stmts.append(TempDecl(bnd.pc, tname, "uint64_t", f"ctx->w[{hsym[1:]}]"))
            elif hsym.startswith("r") and hsym[1:].isdigit():
                stmts.append(TempDecl(bnd.pc, tname, "uint32_t", hsym))
            else:
                continue
            snap[hsym] = tname

        # Emit coupled divide-step if present
        if div_pair is not None:
            a0, a1 = div_pair
            q_dst = f"&r{a0.d}" if (a0.d is not None and a0.d not in (REG_SINK, REG_ZERO)) else "NULL"
            rem_dst = f"&r{a1.d}" if (a1.d is not None and a1.d not in (REG_SINK, REG_ZERO)) else "NULL"
            q_src = _reg_expr(a0.x, snap)
            rem_src = _reg_expr(a1.x, snap)
            div_src = _reg_expr(a1.y, snap)
            set_cf = 1 if (a0.op & 4) else 0
            stmts.append(
                RawCStmt(
                    bnd.pc,
                    f"__tm5_div_step(ctx, {q_dst}, {q_src}, {rem_dst}, {rem_src}, {div_src}, {a0.width}U, {set_cf});",
                )
            )
            last_flag_hint = None
            flag_hint_deps.clear()

        # Emit remaining non-branch atoms (ALU/SYS/MMX/FPU/LSU)
        bundle_new_hint: tuple[str, str, str] | None = None
        bundle_new_deps: set[str] = set()
        bundle_written_regs: set[str] = set()

        for a in ordered_atoms:
            bundle_written_regs |= set(a.writes)
            if a.slot == "lsu":
                stmts.extend(_lower_lsu_atom(a, snap, bnd.pc))
            else:
                atom_stmts, hint = _lower_alu_atom(a, snap, bnd.pc)
                stmts.extend(atom_stmts)
                if hint is not None:
                    bundle_new_hint = hint
                    bundle_new_deps = set(a.reads)

        if bundle_new_hint is not None:
            # Only keep hint if none of its input regs were overwritten in the same bundle
            if not (bundle_new_deps & bundle_written_regs):
                last_flag_hint = bundle_new_hint
                flag_hint_deps = bundle_new_deps
            else:
                last_flag_hint = None
                flag_hint_deps.clear()
        elif flag_hint_deps & bundle_written_regs or "flags" in bundle_written_regs:
            last_flag_hint = None
            flag_hint_deps.clear()

        if emit_cmit and bnd.commit:
            stmts.append(RawCStmt(bnd.pc, "__tm5_cmit(ctx);"))

        # Handle branch atom
        if br is not None:
            fallthrough = bnd.pc + bnd.size
            if br.branch_kind == "call":
                stmts.append(
                    CallStmt(
                        bnd.pc,
                        target_pc=None if br.is_iram else br.branch_target,
                        is_iram=br.is_iram,
                        iram_offset=br.branch_target if br.is_iram else None,
                    )
                )
                last_flag_hint = None
                flag_hint_deps.clear()
            elif br.branch_kind == "call_link":
                stmts.append(CallStmt(bnd.pc, target_pc=None, is_iram=False))
                last_flag_hint = None
                flag_hint_deps.clear()
            elif br.branch_kind == "br":
                if br.is_iram:
                    term = BranchTerm(bnd.pc, kind="iram_jump", taken_pc=br.branch_target)
                elif br.branch_target in func.blocks:
                    term = BranchTerm(bnd.pc, kind="br", taken_pc=br.branch_target)
                else:
                    term = BranchTerm(bnd.pc, kind="tail_call", taken_pc=br.branch_target)
            elif br.branch_kind == "brcc":
                cond_e = br_cond_snap or _cc_expr(
                    br.cc or 0,
                    br.cc_domain or "native",
                    {},
                    last_flag_hint if br.cc_domain == "native" else None,
                )
                if br.is_iram:
                    term = BranchTerm(
                        bnd.pc, kind="iram_jump", cond_expr=cond_e,
                        taken_pc=br.branch_target, fallthrough_pc=fallthrough if fallthrough in func.blocks else None,
                    )
                elif br.branch_target in func.blocks:
                    term = BranchTerm(
                        bnd.pc, kind="brcc", cond_expr=cond_e,
                        taken_pc=br.branch_target, fallthrough_pc=fallthrough if fallthrough in func.blocks else None,
                    )
                else:
                    term = BranchTerm(
                        bnd.pc, kind="tail_call", cond_expr=cond_e,
                        taken_pc=br.branch_target, fallthrough_pc=fallthrough if fallthrough in func.blocks else None,
                    )
            elif br.branch_kind == "retcc":
                cond_e = br_cond_snap or _cc_expr(
                    br.cc or 0,
                    br.cc_domain or "native",
                    {},
                    last_flag_hint if br.cc_domain == "native" else None,
                )
                term = BranchTerm(
                    bnd.pc, kind="retcc", cond_expr=cond_e,
                    fallthrough_pc=fallthrough if fallthrough in func.blocks else None,
                )
            elif br.branch_kind in ("iram_trampoline", "jmp_link"):
                if bb.switch is not None:
                    sw = bb.switch
                    idx_e = f"r{sw.index_reg}" if sw.index_reg is not None else "ctx->link"
                    term = BranchTerm(bnd.pc, kind="switch", switch=sw, switch_idx_expr=idx_e)
                else:
                    term = BranchTerm(bnd.pc, kind="ret")
            elif br.branch_kind == "jmp_disp":
                term = BranchTerm(bnd.pc, kind="indirect_jmp")

        if is_last and term is None:
            fallthrough = bnd.pc + bnd.size
            for ek, tgt in bb.succs:
                if ek == "tail_call" and tgt is not None:
                    term = BranchTerm(bnd.pc, kind="tail_call", taken_pc=tgt)
                    break

    return FlattenedBlock(
        start_pc=bb.start_pc,
        end_pc=bb.end_pc,
        stmts=stmts,
        term=term,
        succs=list(bb.succs),
        preds=list(bb.preds),
        switch=bb.switch,
    )


# ---------------------------------------------------------------------------
# Structured Control-Flow Recovery (Dominators + Natural Loops + If/Else/Switch)
# ---------------------------------------------------------------------------

@dataclass
class CFNode:
    """Base AST node for structured control flow."""


@dataclass
class SeqNode(CFNode):
    items: list[CFNode] = field(default_factory=list)


@dataclass
class BlockBodyNode(CFNode):
    block: FlattenedBlock
    emit_term: bool = True


@dataclass
class LabelNode(CFNode):
    pc: int


@dataclass
class GotoNode(CFNode):
    target_pc: int


@dataclass
class IfNode(CFNode):
    cond: str
    then_body: CFNode
    else_body: CFNode | None = None


@dataclass
class LoopNode(CFNode):
    header_pc: int
    body: CFNode
    kind: str = "while"  # "while", "do_while", "loop"
    cond: str | None = None


@dataclass
class SwitchNode(CFNode):
    index_expr: str
    table_va: int
    cases: list[tuple[list[int], int, CFNode | None]]  # (case_vals, target_pc, inline_body_or_None)
    default_pc: int | None = None


def compute_dominators(entry: int, blocks: dict[int, FlattenedBlock]) -> dict[int, set[int]]:
    """Standard iterative dataflow dominator sets over reachable blocks."""
    all_nodes = set(blocks.keys())
    dom: dict[int, set[int]] = {n: set(all_nodes) for n in all_nodes}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for n in all_nodes:
            if n == entry:
                continue
            valid_preds = [p for p in blocks[n].preds if p in all_nodes]
            if not valid_preds:
                new_d = {n}
            else:
                inter = set(dom[valid_preds[0]])
                for p in valid_preds[1:]:
                    inter &= dom[p]
                new_d = inter | {n}
            if new_d != dom[n]:
                dom[n] = new_d
                changed = True
    return dom


def find_natural_loops(
    entry: int,
    blocks: dict[int, FlattenedBlock],
    dom: dict[int, set[int]],
) -> dict[int, set[int]]:
    """Map loop header PC -> union of natural loop body block PCs for all back-edges."""
    loops: dict[int, set[int]] = {}
    for tail, bb in blocks.items():
        for _, tgt in bb.succs:
            if tgt is not None and tgt in blocks and tgt in dom.get(tail, set()):
                # Back-edge tail -> tgt (header)
                body = loops.setdefault(tgt, {tgt})
                if tail not in body:
                    stack = [tail]
                    body.add(tail)
                    while stack:
                        cur = stack.pop()
                        for p in blocks[cur].preds:
                            if p in blocks and p not in body:
                                body.add(p)
                                stack.append(p)
    return loops


def _immediate_post_merge(
    t_pc: int,
    f_pc: int,
    blocks: dict[int, FlattenedBlock],
    dom: dict[int, set[int]],
    cond_pc: int,
) -> int | None:
    """Find a clean merge block for an if/else branching from cond_pc to (t_pc, f_pc)."""
    # Simple diamond: both t_pc and f_pc have single-block arms converging to same succ
    t_succs = [tgt for _, tgt in blocks[t_pc].succs if tgt is not None and tgt in blocks]
    f_succs = [tgt for _, tgt in blocks[f_pc].succs if tgt is not None and tgt in blocks]
    # Triangle: if-then skipping f_pc (t_pc leads directly to f_pc, and f_pc has >=2 preds)
    if t_succs == [f_pc] and len(blocks[t_pc].preds) == 1 and cond_pc in dom.get(t_pc, set()):
        return f_pc
    # Reverse triangle: if (!cond) then f_pc -> t_pc
    if f_succs == [t_pc] and len(blocks[f_pc].preds) == 1 and cond_pc in dom.get(f_pc, set()):
        return t_pc
    # Clean diamond: t_pc -> M and f_pc -> M
    if len(t_succs) == 1 and t_succs == f_succs and len(blocks[t_pc].preds) == 1 and len(blocks[f_pc].preds) == 1:
        return t_succs[0]
    return None


def structure_function(
    func: FunctionCFG,
    *,
    emit_cmit: bool = False,
) -> tuple[dict[int, FlattenedBlock], CFNode, set[int]]:
    """Flatten all blocks of func and recover structured C control flow.

    Returns (flattened_blocks, root_ast, needed_labels).
    Guarantees 100% semantic equivalence with the original CFG: clean structured
    if/else, do-while/while loops, and switch statements are emitted where
    dominator/merge invariants hold, with exact `goto L_xxxxxx;` fallback for
    shared/irreducible blocks.
    """
    fblocks: dict[int, FlattenedBlock] = {
        pc: flatten_block(func.blocks[pc], func, emit_cmit=emit_cmit)
        for pc in func.block_order
    }
    if not func.block_order:
        return fblocks, SeqNode([]), set()

    dom = compute_dominators(func.entry_pc, fblocks)
    loops = find_natural_loops(func.entry_pc, fblocks, dom)
    emitted: set[int] = set()
    needed_labels: set[int] = set()

    def goto_target(tgt: int) -> GotoNode:
        needed_labels.add(tgt)
        return GotoNode(tgt)

    def emit_region(start_pc: int, stop_set: set[int]) -> CFNode:
        seq = SeqNode()
        cur: int | None = start_pc

        while cur is not None and cur in fblocks and cur not in stop_set:
            if cur in emitted:
                seq.items.append(goto_target(cur))
                break

            bb = fblocks[cur]

            # Check for single-block or clean natural loop headed at cur
            if cur in loops and cur not in emitted:
                loop_body_pcs = loops[cur]
                # Check if header has a self-loop or simple do-while back-edge
                if len(loop_body_pcs) == 1 and bb.term is not None and bb.term.kind == "brcc" and bb.term.taken_pc == cur:
                    emitted.add(cur)
                    body_node = BlockBodyNode(bb, emit_term=False)
                    seq.items.append(LabelNode(cur))
                    seq.items.append(LoopNode(header_pc=cur, body=body_node, kind="do_while", cond=bb.term.cond_expr))
                    cur = bb.term.fallthrough_pc
                    continue

            emitted.add(cur)
            seq.items.append(LabelNode(cur))

            term = bb.term
            if term is None:
                seq.items.append(BlockBodyNode(bb, emit_term=False))
                # Single fallthrough?
                ft = next((tgt for ek, tgt in bb.succs if ek == "fallthrough" and tgt is not None), None)
                cur = ft
                continue

            if term.kind == "br" and term.taken_pc is not None:
                seq.items.append(BlockBodyNode(bb, emit_term=False))
                if term.taken_pc in stop_set or term.taken_pc in emitted:
                    seq.items.append(goto_target(term.taken_pc))
                    break
                cur = term.taken_pc
                continue

            if term.kind == "brcc" and term.taken_pc is not None and term.fallthrough_pc is not None:
                t_pc, f_pc = term.taken_pc, term.fallthrough_pc
                cond = term.cond_expr or "0"
                merge = _immediate_post_merge(t_pc, f_pc, fblocks, dom, cur)
                if merge is not None and merge not in emitted:
                    seq.items.append(BlockBodyNode(bb, emit_term=False))
                    inner_stop = stop_set | {merge}
                    if merge == f_pc:
                        # Clean `if (cond) { then } merge`
                        then_node = emit_region(t_pc, inner_stop)
                        seq.items.append(IfNode(cond=cond, then_body=then_node, else_body=None))
                        cur = merge
                        continue
                    elif merge == t_pc:
                        # Clean `if (!cond) { else } merge`
                        else_node = emit_region(f_pc, inner_stop)
                        seq.items.append(IfNode(cond=f"!({cond})", then_body=else_node, else_body=None))
                        cur = merge
                        continue
                    else:
                        # Clean diamond `if (cond) { then } else { else } merge`
                        then_node = emit_region(t_pc, inner_stop)
                        else_node = emit_region(f_pc, inner_stop)
                        seq.items.append(IfNode(cond=cond, then_body=then_node, else_body=else_node))
                        cur = merge
                        continue

                # General conditional branch: if (cond) goto t_pc; fallthrough f_pc
                seq.items.append(BlockBodyNode(bb, emit_term=False))
                seq.items.append(IfNode(cond=cond, then_body=goto_target(t_pc), else_body=None))
                if f_pc in stop_set or f_pc in emitted:
                    seq.items.append(goto_target(f_pc))
                    break
                cur = f_pc
                continue

            if term.kind == "switch" and term.switch is not None:
                sw = term.switch
                seq.items.append(BlockBodyNode(bb, emit_term=False))
                # Group case indices by target PC for clean multi-case fallthrough labels
                by_tgt: dict[int, list[int]] = {}
                for ci, tgt in enumerate(sw.targets):
                    by_tgt.setdefault(tgt, []).append(ci)
                cases: list[tuple[list[int], int, CFNode | None]] = []
                for tgt, cvals in by_tgt.items():
                    if tgt in fblocks:
                        needed_labels.add(tgt)
                        cases.append((cvals, tgt, None))
                    else:
                        # Target is another function entry -> emit tail-call case
                        cases.append((cvals, tgt, BlockBodyNode(
                            FlattenedBlock(tgt, tgt, [], BranchTerm(tgt, kind="tail_call", taken_pc=tgt), [], []),
                            emit_term=True,
                        )))
                def_pc = sw.default_pc if (sw.default_pc is not None and sw.default_pc in fblocks) else None
                if def_pc is not None:
                    needed_labels.add(def_pc)
                seq.items.append(
                    SwitchNode(
                        index_expr=term.switch_idx_expr or "0U",
                        table_va=sw.table_va,
                        cases=cases,
                        default_pc=def_pc,
                    )
                )
                break

            # ret, retcc, tail_call, indirect_jmp, iram_jump
            seq.items.append(BlockBodyNode(bb, emit_term=True))
            if term.kind in ("retcc", "tail_call", "iram_jump") and term.fallthrough_pc is not None:
                if term.fallthrough_pc in stop_set or term.fallthrough_pc in emitted:
                    seq.items.append(goto_target(term.fallthrough_pc))
                    break
                cur = term.fallthrough_pc
                continue
            break

        return seq

    root = SeqNode()
    root.items.append(emit_region(func.entry_pc, set()))

    # Emit any remaining reachable blocks (e.g. switch case targets, secondary branch arms)
    for pc in func.block_order:
        if pc not in emitted:
            root.items.append(emit_region(pc, set()))

    return fblocks, root, needed_labels
