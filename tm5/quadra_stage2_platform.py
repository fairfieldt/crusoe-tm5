#!/usr/bin/env python3
"""Native Quadra 800 platform for the 68040 Stage-2 interpreter = SYS half + IO half.

`emit_quadra_platform(a)` emits `quadra_stage2_sys.emit_quadra_sys` and, when the IO module is
importable, `quadra_stage2_io.emit_quadra_io` plus the diagnostic HUD (`quadra_stage2_hud`).
Any IO-owned (or HUD) label that is still undefined afterwards gets a trivial stub (reads return 0, writes are ignored, `io_next_deadline` reports
"no deadline"), so the SYS half can be built and tested on its own.

`build_quadra_stage2_binary()` assembles core + platform at M040_CODE_BASE.
"""

from __future__ import annotations

import os

from m68k040_stage2 import build_m68k040_binary
from m68k_stage2_bus import R_V0, R_V1
from quadra_stage2_crash import emit_crash
from quadra_stage2_sys import HUD_LABELS, IO_LABELS, emit_quadra_sys


def _emit_io(a) -> bool:
    if os.environ.get("QUADRA_STAGE2_NO_IO"):
        return False
    try:
        from quadra_stage2_io import emit_quadra_io
    except ImportError:
        return False
    emit_quadra_io(a)
    from quadra_stage2_hud import emit_quadra_hud  # needs the IO framebuffer (fb_store, dafb_*)

    emit_quadra_hud(a)
    return True


def emit_io_stubs(a) -> list[str]:
    """Define every IO label that is still missing; return the stubbed names."""
    stubbed = []
    for name in IO_LABELS + HUD_LABELS:
        if name in a._labels:
            continue
        stubbed.append(name)
        a.label(name)
        if name == "io_next_deadline":
            a.movl(R_V0, 0xFFFFFFFF)
            a.movl(R_V1, 0xFFFFFFFF)
        elif name.endswith("_rd"):
            a.movl(R_V0, 0)
        a.ret()
    return stubbed


def emit_quadra_platform(a, *, with_io: bool = True, addr32: bool = False,
                         panel8: bool = False, s4_deadline_s: int = 0) -> list[str]:
    a.PANEL8 = panel8 and with_io
    a.S4_DEADLINE = s4_deadline_s
    emit_quadra_sys(a, addr32=addr32)
    if with_io:
        _emit_io(a)
    emit_crash(a, panel8="p8_to32" in a._labels)
    return emit_io_stubs(a)


def build_quadra_stage2_binary(*, with_io: bool = True, addr32: bool = False,
                               panel8: bool = False, s4_deadline_s: int = 0) -> tuple[bytes, dict[str, int]]:
    """`addr32`: boot with PRAM preset to 32-bit addressing (quadra_stage2_common.PRAM_ADDR32).
    `s4_deadline_s`: power-cycle the VAIO after this time (quadra_stage2_crash.py; 0 = never).
    `panel8`: 8 bpp host frame buffer while the Mac is at 8 bpp or below (quadra_stage2_panel8)."""
    info: dict[str, list[str]] = {}

    def plat(a) -> None:
        info["stubs"] = emit_quadra_platform(a, with_io=with_io, addr32=addr32, panel8=panel8,
                                             s4_deadline_s=s4_deadline_s)

    raw, syms = build_m68k040_binary(platform_emit=plat)
    syms["__io_stubs"] = len(info.get("stubs", ()))
    return raw, syms


if __name__ == "__main__":
    import sys

    from m68k040_jit import TEMPLATES
    from m68k040_stage2 import M040_CODE_BASE
    from test_vaio_real_silicon_audit import audit_tm5_blob
    from tm5_subword_audit import audit_code, audit_widths

    raw, syms = build_quadra_stage2_binary(with_io="--sys-only" not in sys.argv)
    if len(raw) & 7:
        raw += bytes(8 - (len(raw) & 7))
    stats = audit_tm5_blob("quadra-stage2", raw)
    stored = [(t.addr, t.addr + len(t.code)) for t in TEMPLATES.values()]
    stale = audit_code(raw, M040_CODE_BASE, skip=stored)[1]
    stale += audit_widths(raw, M040_CODE_BASE, data=stored)
    assert not stale, "\n".join(stale)
    print(
        f"quadra_stage2: {len(raw):,} bytes (core {syms['__core_bytes']:,}), "
        f"{len(syms)} symbols, {syms['__io_stubs']} IO stubs; audit {stats}"
    )
