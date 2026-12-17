"""Readable and host-compilable C99 code generator for flattened TM5800 functions."""

from __future__ import annotations

from dataclasses import dataclass

from .cfg import FunctionCFG, ProgramCFG
from .flatten import (
    BlockBodyNode,
    BranchTerm,
    CallStmt,
    CFNode,
    FlattenedBlock,
    GotoNode,
    IfNode,
    IRStmt,
    LabelNode,
    LoopNode,
    RawCStmt,
    SeqNode,
    SwitchNode,
    TempDecl,
    structure_function,
)
from .isa import REG_SINK, REG_ZERO


def default_func_name(pc: int, sym_names: dict[int, str] | None = None) -> str:
    if sym_names and pc in sym_names:
        return sym_names[pc]
    return f"sub_{pc:06x}"


def _format_sync_out(regs: list[int], indent: str) -> list[str]:
    if not regs:
        return []
    parts = [f"ctx->r[{r}] = r{r};" for r in regs]
    lines: list[str] = []
    for i in range(0, len(parts), 6):
        lines.append(indent + " ".join(parts[i : i + 6]))
    return lines


def _format_sync_in(regs: list[int], indent: str) -> list[str]:
    if not regs:
        return []
    parts = [f"r{r} = ctx->r[{r}];" for r in regs]
    lines: list[str] = []
    for i in range(0, len(parts), 6):
        lines.append(indent + " ".join(parts[i : i + 6]))
    return lines


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(s[:-1]):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    balanced = False
                    break
        if balanced:
            s = s[1:-1].strip()
        else:
            break
    return s


def emit_function_c(
    func: FunctionCFG,
    *,
    sym_names: dict[int, str] | None = None,
    known_funcs: set[int] | None = None,
    emit_cmit: bool = False,
    emit_pc_comments: bool = True,
) -> tuple[str, set[int]]:
    """Emit readable, compilable C99 code for one FunctionCFG.

    Returns (c_source, external_callees_referenced).
    """
    fname = default_func_name(func.entry_pc, sym_names)
    fblocks, root_ast, needed_labels = structure_function(func, emit_cmit=emit_cmit)

    # Determine active registers & written registers
    active_regs = sorted((func.regs_read | func.regs_written | set(func.args_used) | {40, 47}) - {REG_SINK, REG_ZERO})
    dirty_regs = sorted((func.regs_written | ({40, 47} if (func.callees or func.tail_callees) else set())) - {REG_SINK, REG_ZERO})
    # Ensure any reg referenced in sync_out is also declared in active_regs
    active_set = set(active_regs) | set(dirty_regs)
    active_regs = sorted(active_set)

    ext_callees: set[int] = set()
    lines: list[str] = []

    # Rich doc comment header
    args_sig = ", ".join(f"uint32_t r{r}" for r in func.args_used) if func.args_used else "void"
    ret_type = "uint32_t" if func.writes_ret else "void"
    lines.append("/*")
    lines.append(f" * Function: {fname} @ 0x{func.entry_pc:06x}..0x{func.end_pc:06x}")
    lines.append(f" * Recovered P95 prototype: {ret_type} {fname}({args_sig})")
    lines.append(
        f" * ABI: {func.abi_mode} (CMIT={func.cmit_ratio * 100:.0f}%) | "
        f"{'leaf' if func.is_leaf else 'non-leaf'} | frame={func.frame_size}B | "
        f"bundles={func.bundle_count} ({func.non_nop_bundles} active) | source={func.source}"
    )
    if func.switches:
        sw_desc = ", ".join(f"0x{s.table_va:x}({s.count} cases)" for s in func.switches)
        lines.append(f" * Switches: {sw_desc}")
    if func.string_refs:
        for sva, sval in func.string_refs[:8]:
            preview = sval.replace("\n", "\\n").replace("*/", "* /")
            if len(preview) > 72:
                preview = preview[:69] + "..."
            lines.append(f" * String 0x{sva:06x}: \"{preview}\"")
    lines.append(" */")
    lines.append(f"uint32_t {fname}(tm5_ctx_t *ctx) {{")

    # Declare and initialize active registers from ctx->r[]
    if active_regs:
        decls = [f"uint32_t r{r} = ctx->r[{r}];" for r in active_regs]
        for i in range(0, len(decls), 4):
            lines.append("    " + " ".join(decls[i : i + 4]))
    uses_cc = any(
        isinstance(s, RawCStmt) and s.code.startswith("_cc = ")
        for bb in fblocks.values()
        for s in bb.stmts
    )
    if uses_cc:
        lines.append("    int _cc = 0;")
    if active_regs or uses_cc:
        lines.append("")

    def emit_return(indent: str) -> None:
        lines.extend(_format_sync_out(dirty_regs, indent))
        lines.append(f"{indent}return r40;")

    def emit_call(target_pc: int | None, is_iram: bool, iram_offset: int | None, is_tail: bool, indent: str) -> None:
        lines.extend(_format_sync_out(dirty_regs, indent))
        if is_iram:
            lines.append(f"{indent}/* {'tail ' if is_tail else ''}call IRAM+0x{iram_offset or 0:x} */")
            if is_tail:
                lines.append(f"{indent}return ctx->r[40];")
            else:
                lines.extend(_format_sync_in(active_regs, indent))
            return
        if target_pc is None:
            lines.append(f"{indent}/* indirect {'tail ' if is_tail else ''}call via %link (ctx->link) */")
            if is_tail:
                lines.append(f"{indent}return ctx->r[40];")
            else:
                lines.extend(_format_sync_in(active_regs, indent))
            return
        cname = default_func_name(target_pc, sym_names)
        if known_funcs is not None and target_pc not in known_funcs:
            ext_callees.add(target_pc)
        if is_tail:
            lines.append(f"{indent}return {cname}(ctx);")
        else:
            lines.append(f"{indent}{cname}(ctx);")
            lines.extend(_format_sync_in(active_regs, indent))

    def emit_stmts(stmts: list[IRStmt], indent: str) -> None:
        # Group statements by bundle PC so any bundle containing TempDecls gets its own `{ ... }` block scope
        idx = 0
        while idx < len(stmts):
            pc = stmts[idx].pc
            end_i = idx + 1
            while end_i < len(stmts) and stmts[end_i].pc == pc:
                end_i += 1
            group = stmts[idx:end_i]
            has_temps = any(isinstance(s, TempDecl) for s in group)
            inner_indent = indent + "    " if has_temps else indent
            if has_temps:
                lines.append(f"{indent}{{ /* 0x{pc:06x} parallel bundle */")
            elif emit_pc_comments:
                # Only emit concise PC marker at start of group if helpful
                pass
            for s in group:
                if isinstance(s, TempDecl):
                    lines.append(f"{inner_indent}{s.ctype} {s.name} = {s.expr};")
                elif isinstance(s, RawCStmt):
                    cmt = f" /* {s.comment} */" if s.comment else ""
                    lines.append(f"{inner_indent}{s.code}{cmt}")
                elif isinstance(s, CallStmt):
                    emit_call(s.target_pc, s.is_iram, s.iram_offset, s.is_tail, inner_indent)
            if has_temps:
                lines.append(f"{indent}}}")
            idx = end_i

    def emit_term(term: BranchTerm, indent: str) -> None:
        if term.kind == "ret":
            emit_return(indent)
        elif term.kind == "retcc":
            lines.append(f"{indent}if ({_strip_outer_parens(term.cond_expr or '0')}) {{")
            emit_return(indent + "    ")
            lines.append(f"{indent}}}")
        elif term.kind == "tail_call":
            if term.cond_expr:
                lines.append(f"{indent}if ({_strip_outer_parens(term.cond_expr)}) {{")
                emit_call(term.taken_pc, False, None, True, indent + "    ")
                lines.append(f"{indent}}}")
            else:
                emit_call(term.taken_pc, False, None, True, indent)
        elif term.kind == "iram_jump":
            if term.cond_expr:
                lines.append(f"{indent}if ({_strip_outer_parens(term.cond_expr)}) {{")
                emit_call(None, True, term.taken_pc, True, indent + "    ")
                lines.append(f"{indent}}}")
            else:
                emit_call(None, True, term.taken_pc, True, indent)
        elif term.kind == "indirect_jmp":
            lines.append(f"{indent}/* indirect jump via dispatch register */")
            emit_return(indent)

    def emit_node(node: CFNode, indent: str) -> None:
        if isinstance(node, SeqNode):
            for item in node.items:
                emit_node(item, indent)
        elif isinstance(node, LabelNode):
            if node.pc in needed_labels:
                lines.append(f"L_{node.pc:06x}:;")
        elif isinstance(node, GotoNode):
            lines.append(f"{indent}goto L_{node.target_pc:06x};")
        elif isinstance(node, BlockBodyNode):
            if emit_pc_comments and node.block.stmts:
                lines.append(f"{indent}/* 0x{node.block.start_pc:06x}..0x{node.block.end_pc:06x} */")
            emit_stmts(node.block.stmts, indent)
            if node.emit_term and node.block.term is not None:
                emit_term(node.block.term, indent)
        elif isinstance(node, IfNode):
            cond_clean = _strip_outer_parens(node.cond)
            # Single-line goto formatting for compactness
            if node.else_body is None and isinstance(node.then_body, GotoNode):
                lines.append(f"{indent}if ({cond_clean}) goto L_{node.then_body.target_pc:06x};")
            else:
                lines.append(f"{indent}if ({cond_clean}) {{")
                emit_node(node.then_body, indent + "    ")
                if node.else_body is not None:
                    lines.append(f"{indent}}} else {{")
                    emit_node(node.else_body, indent + "    ")
                lines.append(f"{indent}}}")
        elif isinstance(node, LoopNode):
            cond_clean = _strip_outer_parens(node.cond or "1")
            if node.kind == "do_while":
                lines.append(f"{indent}do {{")
                emit_node(node.body, indent + "    ")
                lines.append(f"{indent}}} while ({cond_clean});")
            else:
                lines.append(f"{indent}while ({cond_clean}) {{")
                emit_node(node.body, indent + "    ")
                lines.append(f"{indent}}}")
        elif isinstance(node, SwitchNode):
            lines.append(f"{indent}switch ({node.index_expr}) {{ /* table 0x{node.table_va:06x} */")
            for cvals, tgt, inline_body in node.cases:
                for cv in cvals:
                    lines.append(f"{indent}    case {cv}U:")
                if inline_body is not None:
                    emit_node(inline_body, indent + "        ")
                else:
                    lines.append(f"{indent}        goto L_{tgt:06x};")
            if node.default_pc is not None:
                lines.append(f"{indent}    default:")
                lines.append(f"{indent}        goto L_{node.default_pc:06x};")
            else:
                lines.append(f"{indent}    default: break;")
            lines.append(f"{indent}}}")

    emit_node(root_ast, "    ")

    # Safety fallback return at end of function (prevents -Wreturn-type if control falls off)
    if not lines or not lines[-1].strip().startswith("return "):
        emit_return("    ")

    lines.append("}")
    return "\n".join(lines) + "\n", ext_callees


def emit_module_c(
    module_name: str,
    funcs: list[FunctionCFG],
    *,
    sym_names: dict[int, str] | None = None,
    runtime_header: str = "tm5_runtime.h",
    emit_cmit: bool = False,
    emit_external_stubs: bool = False,
) -> str:
    """Emit a complete compilable C99 translation unit for a list of FunctionCFGs."""
    known = {f.entry_pc for f in funcs}
    all_ext: set[int] = set()
    bodies: list[str] = []

    for f in funcs:
        body, exts = emit_function_c(
            f,
            sym_names=sym_names,
            known_funcs=known,
            emit_cmit=emit_cmit,
        )
        all_ext |= exts
        bodies.append(body)

    out: list[str] = [
        f"/* Auto-lifted TM5800 C module: {module_name} ({len(funcs)} functions) */",
        f'#include "{runtime_header}"',
        "",
    ]

    # Forward declarations for all functions in this module
    out.append("/* Forward declarations (internal) */")
    for f in funcs:
        out.append(f"uint32_t {default_func_name(f.entry_pc, sym_names)}(tm5_ctx_t *ctx);")
    out.append("")

    # External declarations or stubs
    if all_ext:
        out.append("/* External callees */")
        for epc in sorted(all_ext):
            cname = default_func_name(epc, sym_names)
            if emit_external_stubs:
                out.append(f"__attribute__((weak)) uint32_t {cname}(tm5_ctx_t *ctx) {{ return ctx->r[40]; }}")
            else:
                out.append(f"extern uint32_t {cname}(tm5_ctx_t *ctx);")
        out.append("")

    for body in bodies:
        out.append(body)

    return "\n".join(out)
