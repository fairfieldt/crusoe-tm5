#!/usr/bin/env python3
"""Multi-TU Linker (`p95_ld`) for Transmeta Crusoe P95 (TM5800) `.p95o` objects.

Supports two linking modes:
  1. Standard / pinned linking (`link_objects`): links multiple `.p95o` units
     (either pinned to exact subsystem VAs via `.p95_base` or laid out
     sequentially) and resolves all `BR23` and `ABS32` relocations.
  2. Ship-of-Theseus incremental replacement (`link_ship_of_theseus`): starts
     from a full baseline image linked from assembly `.p95o` subsystems and
     swaps in C-compiled `.p95o` functions one-by-one or subsystem-by-subsystem:
       - If the C-compiled function fits in the original function's slot
         (`new_size <= orig_size`), it is linked directly in-place at the exact
         original VA with zero drift to all other functions.
       - If the C-compiled function is byte-identical, the entire 1,165,345 B
         CMS 4.3.0#7 SHA-256 remains bit-for-bit unchanged!
       - If the C-compiled function exceeds the original slot size, its body
         is placed in an aligned overflow code arena and an 8-byte `BR target`
         thunk is written at the original entry VA so every caller (direct or
         indirect via function pointer) seamlessly invokes the C code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct

from .p95_as import ILLEGAL_PAD_WORDS, LSU_NOP_ATOM, NOP_ATOM, P95Object, P95Reloc


@dataclass
class OverrideReport:
    name: str
    va: int
    orig_size: int
    new_size: int
    placement: str  # "in-place" or "trampoline"
    override_va: int
    exact_bytes: int
    total_bytes: int
    identical: bool

    @property
    def byte_match_pct(self) -> float:
        return (100.0 * self.exact_bytes / self.total_bytes) if self.total_bytes else 100.0


@dataclass
class LinkResult:
    image: bytes
    base: int
    code_end: int
    symbols: dict[str, int]
    sha256: str
    func_bounds: dict[str, tuple[int, int]] = field(default_factory=dict)  # sym -> (va, size)
    overrides: list[OverrideReport] = field(default_factory=list)
    overflow_segments: list[tuple[int, bytes]] = field(default_factory=list)


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) & ~(align - 1)


def _apply_reloc(
    buf: bytearray,
    off: int,
    kind: str,
    target_va: int,
    addend: int,
    sym_name: str,
) -> None:
    val = (target_va + addend) & 0xFFFFFFFF
    if kind == "ABS32":
        struct.pack_into("<I", buf, off, val)
    elif kind == "BR23":
        if val & 7:
            raise ValueError(f"Unaligned BR23 target {sym_name}=0x{val:x} at off 0x{off:x}")
        cur = struct.unpack_from("<I", buf, off)[0]
        patched = (cur & 0xFF800000) | ((val >> 3) & 0x7FFFFF)
        struct.pack_into("<I", buf, off, patched)
    else:
        raise ValueError(f"Unsupported relocation kind {kind!r} for {sym_name}")


def _resolve_symbol(
    sym: str,
    obj: P95Object,
    obj_sec_bases: dict[str, int],
    global_syms: dict[str, int],
) -> int:
    if sym in obj.local_symbols:
        sec, off = obj.local_symbols[sym]
        return obj_sec_bases[sec] + off
    if sym in global_syms:
        return global_syms[sym]
    if sym in obj.symbols:
        sec, off = obj.symbols[sym]
        return obj_sec_bases[sec] + off
    raise ValueError(f"Unresolved symbol {sym!r} referenced from object {obj.name!r}")


def link_objects(
    objects: list[P95Object],
    *,
    base: int = 0x08E000,
    external_symbols: dict[str, int] | None = None,
    pinned: bool = True,
) -> LinkResult:
    """Link one or more P95Object units into a single flat TM5800 binary image."""
    sym_addrs: dict[str, int] = dict(external_symbols or {})
    func_bounds: dict[str, tuple[int, int]] = {}
    obj_bases: list[dict[str, int]] = []

    # Pass 1: assign section base VAs for every object
    cursor = base
    max_code_end = base
    max_image_end = base

    # Check if objects use pinned bases (Ship-of-Theseus baseline subsystems)
    if pinned and any(o.pinned_base is not None for o in objects):
        for o in objects:
            if o.pinned_base is None:
                raise ValueError(f"Mixed pinned and unpinned objects in pinned link: {o.name}")
            pb = o.pinned_base
            sec_b: dict[str, int] = {}
            cur = pb
            if o.code:
                sec_b["text"] = cur
                cur += len(o.code)
                max_code_end = max(max_code_end, cur)
            else:
                sec_b["text"] = cur
            if o.rodata:
                sec_b["rodata"] = cur
                cur += len(o.rodata)
            else:
                sec_b["rodata"] = cur
            if o.data:
                sec_b["data"] = cur
                cur += len(o.data)
            else:
                sec_b["data"] = cur
            sec_b["bss"] = _align_up(cur, 16)
            max_image_end = max(max_image_end, cur)
            obj_bases.append(sec_b)
    else:
        # Sequential layout: all .text, then all .rodata, then all .data, then all .bss
        for o in objects:
            obj_bases.append({})
        # .text
        for o, sb in zip(objects, obj_bases):
            cursor = _align_up(cursor, 16)
            sb["text"] = cursor
            cursor += len(o.code)
        max_code_end = cursor
        has_rodata_or_data = any(o.rodata or o.data for o in objects)
        # .rodata
        if has_rodata_or_data:
            cursor = _align_up(cursor, 16)
        for o, sb in zip(objects, obj_bases):
            sb["rodata"] = cursor
            cursor += len(o.rodata)
        # .data
        for o, sb in zip(objects, obj_bases):
            sb["data"] = cursor
            cursor += len(o.data)
        max_image_end = cursor
        # .bss
        cursor = _align_up(cursor, 16)
        for o, sb in zip(objects, obj_bases):
            sb["bss"] = cursor
            cursor += o.bss_size

    # Pass 2: build global symbol table & function bounds
    for o, sb in zip(objects, obj_bases):
        for name, (sec, off) in o.symbols.items():
            sym_addrs[name] = sb[sec] + off
        for fname, (s_off, e_off) in o.func_bounds.items():
            func_bounds[fname] = (sb["text"] + s_off, e_off - s_off)

    # Pass 3: copy sections into output buffer and apply all relocations
    image_size = max(0, max_image_end - base)
    buf = bytearray(image_size)
    # Pre-fill inter-object .text alignment gaps with ILLEGAL_PAD_WORDS in sequential mode
    if not (pinned and any(o.pinned_base is not None for o in objects)):
        text_len = max_code_end - base
        pad8 = struct.pack("<2I", *ILLEGAL_PAD_WORDS)
        for off in range(0, text_len, 8):
            if off + 8 <= len(buf):
                buf[off : off + 8] = pad8

    for o, sb in zip(objects, obj_bases):
        sec_data = {"text": o.code, "rodata": o.rodata, "data": o.data}
        sec_bufs: dict[str, bytearray] = {
            k: bytearray(v) for k, v in sec_data.items() if v
        }
        for r in o.relocs:
            if r.section not in sec_bufs:
                raise ValueError(f"Reloc in empty section {r.section} of {o.name}")
            tgt = _resolve_symbol(r.symbol, o, sb, sym_addrs)
            _apply_reloc(sec_bufs[r.section], r.offset, r.kind, tgt, r.addend, r.symbol)
        for sec_name, sbuf in sec_bufs.items():
            dst_off = sb[sec_name] - base
            if dst_off < 0 or dst_off + len(sbuf) > len(buf):
                raise ValueError(
                    f"Section {sec_name} of {o.name} at 0x{sb[sec_name]:x}+{len(sbuf)} "
                    f"out of image bounds [0x{base:x}, 0x{base + len(buf):x})"
                )
            buf[dst_off : dst_off + len(sbuf)] = sbuf

    img_bytes = bytes(buf)
    return LinkResult(
        image=img_bytes,
        base=base,
        code_end=max_code_end,
        symbols=sym_addrs,
        sha256=hashlib.sha256(img_bytes).hexdigest(),
        func_bounds=func_bounds,
    )


def _check_16b_alignment_ok(code: bytes, va: int) -> bool:
    """Verify every 128-bit form=0 bundle in `code` lands on a 16-byte aligned VA."""
    off = 0
    while off < len(code):
        w0, w1 = struct.unpack_from("<2I", code, off)
        if (w0, w1) == ILLEGAL_PAD_WORDS:
            off += 8
            continue
        form = (w1 >> 29) & 3
        if form == 0:
            if ((va + off) & 15) != 0:
                return False
            off += 16
        else:
            off += 8
    return True


def link_ship_of_theseus(
    baseline_objects: list[P95Object],
    override_objects: list[P95Object],
    *,
    base: int = 0x08E000,
    overflow_base: int = 0x340000,
    external_symbols: dict[str, int] | None = None,
    override_va_map: dict[str, tuple[int, int]] | None = None,
    commit_regions: tuple[tuple[int, int], ...] = ((0x08E000, 0x174000),),
) -> LinkResult:
    """Link full baseline CMS/Boot image and swap in C-compiled override objects.

    Each function in `override_objects` replaces the matching symbol in the
    baseline image:
      - In-place at its exact original VA if `new_size <= orig_size` and 16B aligned.
      - Via an 8-byte `BR override_va` thunk + overflow segment at `overflow_base`
        if larger than the original slot (or misaligned at the original slot).
    """
    linked = link_objects(baseline_objects, base=base, external_symbols=external_symbols, pinned=True)
    orig_img = linked.image
    buf = bytearray(orig_img)
    sym_addrs = dict(linked.symbols)
    func_bounds = dict(linked.func_bounds)
    if override_va_map:
        for k, (va, sz) in override_va_map.items():
            sym_addrs[k] = va
            func_bounds[k] = (va, sz)

    overflow_cursor = _align_up(overflow_base, 16)
    overflow_segments: list[tuple[int, bytes]] = []
    reports: list[OverrideReport] = []

    def is_cmit_va(va: int) -> bool:
        return any(lo <= va < hi for lo, hi in commit_regions)

    for ov in override_objects:
        # Place any override .rodata / .data / .bss in the overflow arena
        ov_sec_bases: dict[str, int] = {"text": 0}
        for sec_name, sec_bytes in (("rodata", ov.rodata), ("data", ov.data)):
            if sec_bytes:
                sec_va = _align_up(overflow_cursor, 16)
                ov_sec_bases[sec_name] = sec_va
                overflow_cursor = _align_up(sec_va + len(sec_bytes), 16)
            else:
                ov_sec_bases[sec_name] = overflow_cursor
        if ov.bss_size:
            bss_va = _align_up(overflow_cursor, 16)
            ov_sec_bases["bss"] = bss_va
            overflow_segments.append((bss_va, bytes(ov.bss_size)))
            overflow_cursor = _align_up(bss_va + ov.bss_size, 16)
        else:
            ov_sec_bases["bss"] = overflow_cursor

        # Register override non-text symbols (static globals / rodata labels)
        ov_local_syms: dict[str, int] = {}
        for sname, (sec, off) in ov.symbols.items():
            if sec != "text":
                ov_local_syms[sname] = ov_sec_bases[sec] + off
                sym_addrs[sname] = ov_sec_bases[sec] + off
        for sname, (sec, off) in ov.local_symbols.items():
            if sec != "text":
                ov_local_syms[sname] = ov_sec_bases[sec] + off

        # First decide placement VA for every function in `ov`
        fn_placement: dict[str, tuple[int, int, int, int, str]] = {}
        # fname -> (orig_va, orig_size, target_va, start_off, placement)
        for fname, (s_off, e_off) in ov.func_bounds.items():
            fn_len = e_off - s_off
            fn_slice = ov.code[s_off:e_off]
            if fname not in func_bounds:
                # Internal/static C helper not present in baseline: place in overflow arena
                ov_va = _align_up(overflow_cursor, 16)
                if not _check_16b_alignment_ok(fn_slice, ov_va):
                    ov_va += 8
                fn_placement[fname] = (0, 0, ov_va, s_off, "helper")
                ov_local_syms[fname] = ov_va
                if fname in ov.global_symbols:
                    sym_addrs[fname] = ov_va
                overflow_cursor = _align_up(ov_va + fn_len, 16)
                continue
            orig_va, orig_size = func_bounds[fname]
            if fn_len <= orig_size and _check_16b_alignment_ok(fn_slice, orig_va):
                fn_placement[fname] = (orig_va, orig_size, orig_va, s_off, "in-place")
            else:
                ov_va = _align_up(overflow_cursor, 16)
                if not _check_16b_alignment_ok(fn_slice, ov_va):
                    ov_va += 8
                fn_placement[fname] = (orig_va, orig_size, ov_va, s_off, "trampoline")
                overflow_cursor = _align_up(ov_va + fn_len, 16)

        # Build text-offset -> final-VA mapper for local labels inside `ov`
        def map_text_off_to_va(off: int) -> int:
            for fname, (s_off, e_off) in ov.func_bounds.items():
                if s_off <= off <= e_off:
                    _, _, tgt_va, fn_s, _ = fn_placement[fname]
                    return tgt_va + (off - fn_s)
            raise ValueError(f"Text offset 0x{off:x} outside any function in {ov.name}")

        for sname, (sec, off) in ov.local_symbols.items():
            if sec == "text":
                ov_local_syms[sname] = map_text_off_to_va(off)

        # Emit and relocate override .rodata and .data segments
        for sec_name, sec_bytes in (("rodata", ov.rodata), ("data", ov.data)):
            if not sec_bytes:
                continue
            sbuf = bytearray(sec_bytes)
            for r in ov.relocs:
                if r.section != sec_name:
                    continue
                if r.symbol in ov_local_syms:
                    tgt = ov_local_syms[r.symbol]
                elif r.symbol in sym_addrs:
                    tgt = sym_addrs[r.symbol]
                else:
                    raise ValueError(f"Unresolved symbol {r.symbol!r} in {ov.name}.{sec_name}")
                _apply_reloc(sbuf, r.offset, r.kind, tgt, r.addend, r.symbol)
            overflow_segments.append((ov_sec_bases[sec_name], bytes(sbuf)))

        # Relocate and patch each function into the image (or overflow + thunk)
        for fname, (s_off, e_off) in ov.func_bounds.items():
            orig_va, orig_size, tgt_va, _, placement = fn_placement[fname]
            fn_buf = bytearray(ov.code[s_off:e_off])
            for r in ov.relocs:
                if r.section != "text":
                    continue
                if not (s_off <= r.offset < e_off):
                    continue
                if r.symbol in ov_local_syms:
                    tgt = ov_local_syms[r.symbol]
                elif r.symbol in sym_addrs:
                    tgt = sym_addrs[r.symbol]
                else:
                    raise ValueError(f"Unresolved symbol {r.symbol!r} in {ov.name}:{fname}")
                _apply_reloc(fn_buf, r.offset - s_off, r.kind, tgt, r.addend, r.symbol)

            new_bytes = bytes(fn_buf)

            if placement == "helper":
                overflow_segments.append((tgt_va, new_bytes))
                continue

            orig_off = orig_va - base
            orig_slice = orig_img[orig_off : orig_off + orig_size]

            if placement == "in-place":
                # Zero-cycle 16B alignment expansion: if an in-place function is exactly 8B shorter
                # than its slot and ends on an 8B Form-3 bundle at a 16B-aligned VA, expand that
                # trailing Form-3 bundle to its equivalent 16B Form-0 encoding (exact Boot ROM / CMS rule).
                padded = bytearray(new_bytes)
                if orig_size - len(padded) == 8 and len(padded) >= 8 and ((orig_va + len(padded) - 8) & 15) == 0:
                    lw0, lw1 = struct.unpack_from("<2I", padded, len(padded) - 8)
                    if ((lw1 >> 29) & 3) == 3:
                        cbit = lw1 & 0x80000000
                        a0 = lw1 & 0x1FFFFFFF
                        del padded[-8:]
                        # TM5800 128-bit Form-0 with BRU + 1 non-literal ALU op places the ALU op in alu1
                        if a0 != NOP_ATOM:
                            padded.extend(struct.pack("<4I", lw0, 0x80000000 | NOP_ATOM, a0, cbit | LSU_NOP_ATOM))
                        else:
                            padded.extend(struct.pack("<4I", lw0, 0x80000000 | NOP_ATOM, NOP_ATOM, cbit | LSU_NOP_ATOM))
                while len(padded) < orig_size:
                    padded.extend(struct.pack("<2I", *ILLEGAL_PAD_WORDS))
                padded_bytes = bytes(padded[:orig_size])
                exact = sum(1 for a, b in zip(padded_bytes, orig_slice) if a == b)
                identical = padded_bytes == orig_slice
                buf[orig_off : orig_off + orig_size] = padded_bytes
            else:
                # Place relocated function in overflow segment and write 8B BR thunk at orig_va
                overflow_segments.append((tgt_va, new_bytes))
                cbit = 0x80000000 if is_cmit_va(orig_va) else 0
                w0 = 0x80000000 | ((tgt_va >> 3) & 0x7FFFFF)
                w1 = cbit | 0x60000000 | NOP_ATOM
                thunk = bytearray(struct.pack("<2I", w0, w1))
                while len(thunk) < orig_size:
                    thunk.extend(struct.pack("<2I", *ILLEGAL_PAD_WORDS))
                buf[orig_off : orig_off + orig_size] = bytes(thunk[:orig_size])
                cmp_len = min(len(new_bytes), orig_size)
                exact = sum(1 for a, b in zip(new_bytes[:cmp_len], orig_slice[:cmp_len]) if a == b)
                identical = False

            reports.append(
                OverrideReport(
                    name=fname,
                    va=orig_va,
                    orig_size=orig_size,
                    new_size=len(new_bytes),
                    placement=placement,
                    override_va=tgt_va,
                    exact_bytes=exact,
                    total_bytes=orig_size,
                    identical=identical,
                )
            )

    final_img = bytes(buf)
    return LinkResult(
        image=final_img,
        base=base,
        code_end=linked.code_end,
        symbols=sym_addrs,
        sha256=hashlib.sha256(final_img).hexdigest(),
        func_bounds=func_bounds,
        overrides=reports,
        overflow_segments=overflow_segments,
    )
