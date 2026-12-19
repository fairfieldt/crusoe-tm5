"""68040 FPU (TM5800 80-bit hardware FPU) for the Stage-2 68040 core — placeholder."""

from __future__ import annotations


def emit_040_fpu(a) -> None:
    a.label("fpu_op")
    a.label("fpu_save_restore")
    a.br("linef_abort")
