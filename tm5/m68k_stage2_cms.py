#!/usr/bin/env python3
"""Stage-2 Native TM5800 Motorola 68000 Interpreter & Macintosh Plus Engine.

Builds a standalone native Transmeta Crusoe TM5800 VLIW Stage-2 binary loaded into
CMS RAM at `0x00400000` via Stage-1 `WRMSR 0x8086C0DF` (`STAGE2_FLAG_TAKEOVER=2`).

Supports:
  - Flat 68000 test mode (`mode=0`): runs verified guest binaries in 4 MiB RAM and
    reports architectural state (`PC, SR, D0..D3, A7, RET`) over COM1 on `STOP`.
  - Macintosh Plus mode (`mode=1`): boots real 128 KiB `vMac.ROM` + System 6 HFS disk
    (via DRAM or native TM5800 IDE PIO LBA28) with 6522 VIA, RTC/PRAM, SCC, IWM,
    SCSI, Replacement `.Sony` driver, i8042 keyboard, and VGA Mode 11h / VBE 32bpp
    framebuffer blitting (512x342 and native VAIO 1280x600!).
  - Optional Milestone 5 VLIW JIT hook (`emit_jit_fn`) inside CMS RAM `0x00480000..0x007FFFFF`.
"""

from __future__ import annotations

import struct
from typing import Callable

from cms_mod_loader import (
    CC_A,
    CC_AE,
    CC_B,
    CC_BE,
    CC_E,
    CC_NE,
    MASK32,
)
from m68k_stage2_bus import (
    CFG_FLAG_ENABLE_JIT,
    CFG_FLAG_HW_TSC,
    CFG_FLAG_NO_QEMU_EXIT,
    CFG_FLAG_QUIET_COM1,
    CFG_FLAG_REALTIME_VBL,
    CFG_FLAG_VGA_TEXT_LOG,
    CFG_FLAG_WARMSTART,
    FB_SHADOW_BASE,
    JIT_CODE_BASE,
    JIT_DIRTY_BITMAP,
    JIT_TB_BASE,
    MAC_CONFIG_GUEST_ADDR,
    MAC_CONFIG_MAGIC,
    MAC_GUEST_RAM_BASE,
    MAC_GUEST_ROM_BASE,
    OFF_A0,
    OFF_ALT_SP,
    OFF_CFG_FLAGS,
    OFF_D0,
    OFF_DISK_BASE,
    OFF_DISK_BLOCKS,
    OFF_DISK_MODE,
    OFF_EXC_COUNT,
    OFF_FAULT_PC,
    OFF_FB_HEIGHT,
    OFF_FB_MAC_ADDR,
    OFF_FB_PHYS,
    OFF_FB_ROWBYTES,
    OFF_FB_STRIDE,
    OFF_FB_WIDTH,
    OFF_HALTED,
    OFF_JIT_BLOCKS,
    OFF_JIT_CURSOR,
    OFF_JIT_FLUSHES,
    OFF_JIT_GEN,
    OFF_JIT_HITS,
    OFF_JIT_IN_SYNC,
    OFF_JIT_MISSES,
    OFF_KBD_CNT,
    OFF_KBD_MAP,
    OFF_KBD_Q_HEAD,
    OFF_KBD_Q_TAIL,
    OFF_KBD_REPLY,
    OFF_LOG_NEXT,
    OFF_MAX_INSNS,
    OFF_MOUSE_X,
    OFF_MOUSE_Y,
    OFF_PRAM,
    OFF_PV_DCE,
    OFF_PV_ERR,
    OFF_PV_PB,
    OFF_RET_HI,
    OFF_RTC_BIT,
    OFF_RTC_CMD,
    OFF_RTC_OUT,
    OFF_RTC_PCLK,
    OFF_RTC_SECS,
    OFF_RTC_VAL,
    OFF_RTC_WP,
    OFF_SCC_PTR_A,
    OFF_SCC_PTR_B,
    OFF_SONY_OPS,
    OFF_SONY_RD,
    OFF_SONY_WR,
    OFF_TSC_LAST,
    OFF_VBL_COUNT,
    OFF_VBL_EVERY,
    OFF_VBL_SUB,
    OFF_VGA_MODE,
    OFF_VIA_ACR,
    OFF_VIA_DDRA,
    OFF_VIA_DDRB,
    OFF_VIA_IER,
    OFF_VIA_IFR,
    OFF_VIA_IN_B,
    OFF_VIA_ORA,
    OFF_VIA_ORB,
    OFF_VIA_PCR,
    OFF_VIA_SR,
    OFF_VIA_T1_RUN,
    OFF_VIA_T1C,
    OFF_VIA_T1L,
    OFF_VIA_T2_RUN,
    OFF_VIA_T2C,
    OFF_VIA_T2L_LO,
    R_A0,
    R_A1,
    R_A2,
    R_EA_ADDR,
    R_EA_KIND,
    R_EA_VAL,
    R_F0,
    R_F1,
    R_F2,
    R_F3,
    R_INSN,
    R_IRQ,
    R_JIT_EN,
    R_LR,
    R_M0,
    R_M1,
    R_M2,
    R_M3,
    R_M4,
    R_M5,
    R_MODE,
    R_OP_SZ,
    R_OVL,
    R_PC,
    R_RAM,
    R_RET_LO,
    R_ROM,
    R_SP,
    R_SR,
    R_STATE,
    R_T0,
    R_T1,
    R_T2,
    R_T3,
    R_T4,
    R_T5,
    R_TICK,
    R_TMP,
    R_TMP2,
    R_V0,
    R_V1,
    R_V2,
    R_V3,
    R_V4,
    R_V5,
    STAGE2_CODE_BASE,
    STAGE2_STACK_TOP,
    STAGE2_STATE_BASE,
    M68kStage2Asm,
    build_ps2_kbd_map_words,
    emit_io_helpers,
    emit_mac_bus_and_via,
)
from rv32_stage2_cms import CC_G, CC_GE, CC_L, CC_LE, CC_NS, CC_S


def build_mac_config(
    *,
    mode: int = 0,
    flags: int = 0,
    max_insns: int = 0,
    vbl_every: int = 25_000,
    disk_mode: int = 0,
    disk_base: int = 0,
    disk_blocks: int = 0,
    fb_width: int = 512,
    fb_height: int = 342,
    fb_mac_addr: int = 0x3FA700,
    vga_mode: int = 0,
    fb_phys: int = 0xE0000000,
    fb_stride: int = 0,
    init_pc: int = 0,
    init_sp: int = 0,
) -> bytes:
    """Pack the 64-byte boot config struct placed at `MAC_CONFIG_GUEST_ADDR` (0x00030000)."""
    if fb_stride == 0:
        fb_stride = fb_width * 4
    return struct.pack(
        "<16I",
        MAC_CONFIG_MAGIC,
        mode & MASK32,
        flags & MASK32,
        max_insns & MASK32,
        vbl_every & MASK32,
        disk_mode & MASK32,
        disk_base & MASK32,
        disk_blocks & MASK32,
        fb_width & MASK32,
        fb_height & MASK32,
        fb_mac_addr & MASK32,
        vga_mode & MASK32,
        fb_phys & MASK32,
        fb_stride & MASK32,
        init_pc & MASK32,
        init_sp & MASK32,
    )


def _is040(a: M68kStage2Asm) -> bool:
    """True when emitting the `cpu040=True` build (68040 assembler subclass); emit-time gate only."""
    return bool(getattr(a, "CPU040", False))


def _ld_fault_pc(a: M68kStage2Asm, dst: int) -> None:
    """dst = address of the current instruction (68000: OFF_FAULT_PC; 68040: R4_IPC = r2)."""
    if _is040(a):
        a.mov(dst, 2)
    else:
        a.ld_st(dst, OFF_FAULT_PC)


def _emit_68000_stack_sr_exc(a: M68kStage2Asm) -> None:
    # --- push16(R_A0 = val) ---
    a.label("push16")
    a.push_lr(R_LR)
    a.ld_st(R_V1, OFF_A0 + 28)
    a.addi(R_V1, R_V1, -2)
    a.st_st(OFF_A0 + 28, R_V1)
    a.mov(R_A1, R_A0)
    a.mov(R_A0, R_V1)
    a.call("mem_w16")
    a.pop_lr_ret()

    # --- push32(R_A0 = val) ---
    a.label("push32")
    a.push_lr(R_LR)
    a.ld_st(R_V1, OFF_A0 + 28)
    a.addi(R_V1, R_V1, -4)
    a.st_st(OFF_A0 + 28, R_V1)
    a.mov(R_A1, R_A0)
    a.mov(R_A0, R_V1)
    a.call("mem_w32")
    a.pop_lr_ret()

    # --- pop16() -> R_V0 ---
    a.label("pop16")
    a.push_lr(R_LR)
    a.ld_st(R_A0, OFF_A0 + 28)
    a.addi(R_V1, R_A0, 2)
    a.st_st(OFF_A0 + 28, R_V1)
    a.call("mem_r16")
    a.pop_lr_ret()

    # --- pop32() -> R_V0 ---
    a.label("pop32")
    a.push_lr(R_LR)
    a.ld_st(R_A0, OFF_A0 + 28)
    a.addi(R_V1, R_A0, 4)
    a.st_st(OFF_A0 + 28, R_V1)
    a.call("mem_r32")
    a.pop_lr_ret()

    # --- set_sr(R_A0 = new_sr) — swaps A7 <-> OFF_ALT_SP if S bit (0x2000) changes ---
    a.label("set_sr")
    a.andl(R_V0, R_A0, 0xA71F)
    a.xor(R_V1, R_SR, R_V0)
    a.testl(R_V1, 0x2000)
    a.br_cc(CC_E, "ssr_noswap")
    a.ld_st(R_V2, OFF_A0 + 28)
    a.ld_st(R_V3, OFF_ALT_SP)
    a.st_st(OFF_A0 + 28, R_V3)
    a.st_st(OFF_ALT_SP, R_V2)
    a.label("ssr_noswap")
    a.mov(R_SR, R_V0)
    a.ret()

    # --- take_exception(R_A0 = vector, R_A1 = save_pc) ---
    a.label("take_exception")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.mov(R_M0, R_A0)                  # vector
    a.mov(R_M1, R_A1)                  # save_pc
    a.mov(R_V4, R_SR)                  # old_sr
    a.push(R_V4)
    # Enter supervisor mode (S=1, T=0)
    a.orl(R_A0, R_SR, 0x2000)
    a.andl(R_A0, R_A0, 0x7FFF)
    a.call("set_sr")
    a.mov(R_A0, R_M1)
    a.call("push32")
    a.pop(R_A0)                        # old_sr
    a.call("push16")
    a.shli(R_A0, R_M0, 2)
    a.call("mem_r32")
    a.mov(R_PC, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_HALTED, R_V0)
    a.ld_st(R_V0, OFF_EXC_COUNT)
    a.addi(R_V0, R_V0, 1)
    a.st_st(OFF_EXC_COUNT, R_V0)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- deliver_irq(R_A0 = ipl 1..7) ---
    a.label("deliver_irq")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.mov(R_M0, R_A0)                  # ipl
    a.mov(R_V4, R_SR)                  # old_sr
    a.push(R_V4)
    # Enter supervisor mode with new IPL, T=0
    a.andl(R_A0, R_SR, 0x78FF)
    a.shli(R_V0, R_M0, 8)
    a.or_(R_A0, R_A0, R_V0)
    a.orl(R_A0, R_A0, 0x2000)
    a.call("set_sr")
    a.mov(R_A0, R_PC)
    a.call("push32")
    a.pop(R_A0)                        # old_sr
    a.call("push16")
    a.addi(R_A0, R_M0, 24)
    a.shli(R_A0, R_A0, 2)
    a.call("mem_r32")
    a.mov(R_PC, R_V0)
    a.addi(R_V0, 63, 0)
    a.st_st(OFF_HALTED, R_V0)
    a.pop(R_M0)
    a.pop_lr_ret()


def _emit_68000_ea_decode(a: M68kStage2Asm) -> None:
    # --- ea_decode(R_A0 = mode 0..7, R_A1 = reg 0..7, R_A2 = size 1/2/4) ---
    # Sets R_EA_KIND (0=Dn, 1=An, 2=mem, 3=imm), R_EA_ADDR, R_EA_VAL.
    a.label("ea_decode")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.mov(R_M0, R_A0)                  # mode
    a.mov(R_M1, R_A1)                  # reg
    a.mov(R_M2, R_A2)                  # size

    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "ead_m1")
    a.addi(R_EA_KIND, 63, 0)
    a.mov(R_EA_ADDR, R_M1)
    a.br("ead_done")

    a.label("ead_m1")
    a.cmpi(R_M0, 1)
    a.br_cc(CC_NE, "ead_m2")
    a.addi(R_EA_KIND, 63, 1)
    a.mov(R_EA_ADDR, R_M1)
    a.br("ead_done")

    a.label("ead_m2")
    a.cmpi(R_M0, 2)
    a.br_cc(CC_NE, "ead_m3")
    a.addi(R_EA_KIND, 63, 2)
    a.read_a(R_EA_ADDR, R_M1)
    a.br("ead_done")

    a.label("ead_m3")
    a.cmpi(R_M0, 3)
    a.br_cc(CC_NE, "ead_m4")
    # (An)+ with A7 byte step = 2
    a.addi(R_EA_KIND, 63, 2)
    a.read_a(R_EA_ADDR, R_M1)
    a.mov(R_V0, R_M2)
    a.cmpi(R_M1, 7)
    a.br_cc(CC_NE, "ead_m3_add")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ead_m3_add")
    a.addi(R_V0, 63, 2)
    a.label("ead_m3_add")
    a.add(R_V1, R_EA_ADDR, R_V0)
    a.write_a(R_M1, R_V1)
    a.br("ead_done")

    a.label("ead_m4")
    a.cmpi(R_M0, 4)
    a.br_cc(CC_NE, "ead_m5")
    # -(An) with A7 byte step = 2
    a.addi(R_EA_KIND, 63, 2)
    a.read_a(R_V1, R_M1)
    a.mov(R_V0, R_M2)
    a.cmpi(R_M1, 7)
    a.br_cc(CC_NE, "ead_m4_sub")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_NE, "ead_m4_sub")
    a.addi(R_V0, 63, 2)
    a.label("ead_m4_sub")
    a.sub(R_EA_ADDR, R_V1, R_V0)
    a.write_a(R_M1, R_EA_ADDR)
    a.br("ead_done")

    a.label("ead_m5")
    a.cmpi(R_M0, 5)
    a.br_cc(CC_NE, "ead_m6")
    # (d16, An)
    a.addi(R_EA_KIND, 63, 2)
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.read_a(R_V1, R_M1)
    a.add(R_EA_ADDR, R_V1, R_V0)
    a.br("ead_done")

    a.label("ead_m6")
    a.cmpi(R_M0, 6)
    a.br_cc(CC_NE, "ead_m7")
    # (d8, An, Xn)
    a.addi(R_EA_KIND, 63, 2)
    a.call("fetch16")
    a.sext8(R_V1, R_V0)                # disp8
    a.shri(R_V2, R_V0, 12)             # Xn index 0..15 (0..7=Dn, 8..15=An)
    a.read_reg16(R_V3, R_V2)
    a.testl(R_V0, 0x0800)
    a.br_cc(CC_NE, "ead_m6_l")
    a.sext16(R_V3, R_V3)
    a.label("ead_m6_l")
    a.read_a(R_V4, R_M1)
    a.add(R_EA_ADDR, R_V4, R_V1)
    a.add(R_EA_ADDR, R_EA_ADDR, R_V3)
    a.br("ead_done")

    a.label("ead_m7")
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "ead_7_1")
    # (xxx).W
    a.addi(R_EA_KIND, 63, 2)
    a.call("fetch16")
    a.sext16(R_EA_ADDR, R_V0)
    a.br("ead_done")

    a.label("ead_7_1")
    a.cmpi(R_M1, 1)
    a.br_cc(CC_NE, "ead_7_2")
    # (xxx).L
    a.addi(R_EA_KIND, 63, 2)
    a.call("fetch16")
    a.shli(R_M0, R_V0, 16)
    a.call("fetch16")
    a.or_(R_EA_ADDR, R_M0, R_V0)
    a.br("ead_done")

    a.label("ead_7_2")
    a.cmpi(R_M1, 2)
    a.br_cc(CC_NE, "ead_7_3")
    # (d16, PC)
    a.addi(R_EA_KIND, 63, 2)
    a.mov(R_M0, R_PC)
    a.call("fetch16")
    a.sext16(R_V0, R_V0)
    a.add(R_EA_ADDR, R_M0, R_V0)
    a.br("ead_done")

    a.label("ead_7_3")
    a.cmpi(R_M1, 3)
    a.br_cc(CC_NE, "ead_7_4")
    # (d8, PC, Xn)
    a.addi(R_EA_KIND, 63, 2)
    a.mov(R_M0, R_PC)
    a.call("fetch16")
    a.sext8(R_V1, R_V0)
    a.shri(R_V2, R_V0, 12)
    a.read_reg16(R_V3, R_V2)
    a.testl(R_V0, 0x0800)
    a.br_cc(CC_NE, "ead_73_l")
    a.sext16(R_V3, R_V3)
    a.label("ead_73_l")
    a.add(R_EA_ADDR, R_M0, R_V1)
    a.add(R_EA_ADDR, R_EA_ADDR, R_V3)
    a.br("ead_done")

    a.label("ead_7_4")
    # #imm
    a.addi(R_EA_KIND, 63, 3)
    a.cmpi(R_M2, 4)
    a.br_cc(CC_E, "ead_imm32")
    a.call("fetch16")
    a.cmpi(R_M2, 1)
    a.br_cc(CC_NE, "ead_imm16")
    a.andl(R_EA_VAL, R_V0, 0xFF)
    a.br("ead_done")
    a.label("ead_imm16")
    a.mov(R_EA_VAL, R_V0)
    a.br("ead_done")
    a.label("ead_imm32")
    a.call("fetch16")
    a.shli(R_M0, R_V0, 16)
    a.call("fetch16")
    a.or_(R_EA_VAL, R_M0, R_V0)

    a.label("ead_done")
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()


def emit_m68k_core_helpers(a: M68kStage2Asm) -> None:
    """Emit core 68000 architectural helpers (regs, stack, SR, exceptions, flags, EA, ALU)."""
    cpu040 = _is040(a)

    # --- mask_sz(R_A0 = val, R_A1 = size 1/2/4) -> R_V0 ---
    a.label("mask_sz")
    a.cmpi(R_A1, 1)
    a.br_cc(CC_NE, "msz_2")
    a.andl(R_V0, R_A0, 0xFF)
    a.ret()
    a.label("msz_2")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_NE, "msz_4")
    a.andl(R_V0, R_A0, 0xFFFF)
    a.ret()
    a.label("msz_4")
    a.mov(R_V0, R_A0)
    a.ret()

    # --- sext_sz(R_A0 = val, R_A1 = size 1/2/4) -> R_V0 ---
    a.label("sext_sz")
    a.cmpi(R_A1, 1)
    a.br_cc(CC_NE, "ssz_2")
    a.sext8(R_V0, R_A0)
    a.ret()
    a.label("ssz_2")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_NE, "ssz_4")
    a.sext16(R_V0, R_A0)
    a.ret()
    a.label("ssz_4")
    a.mov(R_V0, R_A0)
    a.ret()

    # --- write_dn_sz(R_A0 = dn 0..7, R_A1 = val, R_A2 = size 1/2/4) ---
    a.label("write_dn_sz")
    a.cmpi(R_A2, 4)
    a.br_cc(CC_NE, "wdn_partial")
    a.write_d_full(R_A0, R_A1)
    a.ret()
    a.label("wdn_partial")
    a.read_d(R_V0, R_A0)
    a.cmpi(R_A2, 1)
    a.br_cc(CC_NE, "wdn_w")
    a.andl(R_V0, R_V0, 0xFFFFFF00)
    a.andl(R_V1, R_A1, 0xFF)
    a.or_(R_V0, R_V0, R_V1)
    a.write_d_full(R_A0, R_V0)
    a.ret()
    a.label("wdn_w")
    a.andl(R_V0, R_V0, 0xFFFF0000)
    a.andl(R_V1, R_A1, 0xFFFF)
    a.or_(R_V0, R_V0, R_V1)
    a.write_d_full(R_A0, R_V0)
    a.ret()

    if not cpu040:
        # 68040 build: push/pop/set_sr/take_exception/deliver_irq come from m68k040_stage2
        _emit_68000_stack_sr_exc(a)

    # --- eval_cc(R_A0 = cond 0..15) -> R_V0 (0 or 1) ---
    # 68000 CCR bits: C=1 (bit 0), V=2 (bit 1), Z=4 (bit 2), N=8 (bit 3)
    a.label("eval_cc")
    a.andl(R_V1, R_A0, 14)             # base pair (0,2,4,6,8,10,12,14)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_NE, "ecc_2")
    a.addi(R_V0, 63, 1)                # 0=T, 1=F
    a.br("ecc_inv")
    a.label("ecc_2")
    a.cmpi(R_V1, 2)
    a.br_cc(CC_NE, "ecc_4")
    # HI: ~C & ~Z  <=> (SR & 5) == 0
    a.andi(R_V2, R_SR, 5)
    a.addi(R_V0, 63, 0)
    a.cmpi(R_V2, 0)
    a.br_cc(CC_NE, "ecc_inv")
    a.addi(R_V0, 63, 1)
    a.br("ecc_inv")
    a.label("ecc_4")
    a.cmpi(R_V1, 4)
    a.br_cc(CC_NE, "ecc_6")
    # CC: ~C
    a.andi(R_V0, R_SR, 1)
    a.xori(R_V0, R_V0, 1)
    a.br("ecc_inv")
    a.label("ecc_6")
    a.cmpi(R_V1, 6)
    a.br_cc(CC_NE, "ecc_8")
    # NE: ~Z
    a.shri(R_V0, R_SR, 2)
    a.andi(R_V0, R_V0, 1)
    a.xori(R_V0, R_V0, 1)
    a.br("ecc_inv")
    a.label("ecc_8")
    a.cmpi(R_V1, 8)
    a.br_cc(CC_NE, "ecc_10")
    # VC: ~V
    a.shri(R_V0, R_SR, 1)
    a.andi(R_V0, R_V0, 1)
    a.xori(R_V0, R_V0, 1)
    a.br("ecc_inv")
    a.label("ecc_10")
    a.cmpi(R_V1, 10)
    a.br_cc(CC_NE, "ecc_12")
    # PL: ~N
    a.shri(R_V0, R_SR, 3)
    a.andi(R_V0, R_V0, 1)
    a.xori(R_V0, R_V0, 1)
    a.br("ecc_inv")
    a.label("ecc_12")
    a.cmpi(R_V1, 12)
    a.br_cc(CC_NE, "ecc_14")
    # GE: N == V
    a.shri(R_V2, R_SR, 3)
    a.shri(R_V3, R_SR, 1)
    a.xor(R_V0, R_V2, R_V3)
    a.andi(R_V0, R_V0, 1)
    a.xori(R_V0, R_V0, 1)
    a.br("ecc_inv")
    a.label("ecc_14")
    # GT: ~Z & (N == V)
    a.shri(R_V2, R_SR, 3)
    a.shri(R_V3, R_SR, 1)
    a.xor(R_V0, R_V2, R_V3)
    a.shri(R_V2, R_SR, 2)
    a.or_(R_V0, R_V0, R_V2)
    a.andi(R_V0, R_V0, 1)
    a.xori(R_V0, R_V0, 1)
    a.label("ecc_inv")
    a.testi(R_A0, 1)
    a.br_cc(CC_E, "ecc_done")
    a.xori(R_V0, R_V0, 1)
    a.label("ecc_done")
    a.ret()

    # --- flags_logic(R_A0 = res, R_A1 = size 1/2/4) — sets N/Z, clears V/C, preserves X ---
    a.label("flags_logic")
    a.andl(R_SR, R_SR, 0xFFF0)
    a.cmpi(R_A1, 1)
    a.br_cc(CC_NE, "fl_2")
    a.andl(R_V0, R_A0, 0xFF)
    a.testl(R_V0, 0x80)
    a.br("fl_chk")
    a.label("fl_2")
    a.cmpi(R_A1, 2)
    a.br_cc(CC_NE, "fl_4")
    a.andl(R_V0, R_A0, 0xFFFF)
    a.testl(R_V0, 0x8000)
    a.br("fl_chk")
    a.label("fl_4")
    a.mov(R_V0, R_A0)
    a.testl(R_V0, 0x80000000)
    a.label("fl_chk")
    a.br_cc(CC_E, "fl_z")
    a.ori(R_SR, R_SR, 8)               # N
    a.label("fl_z")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fl_done")
    a.ori(R_SR, R_SR, 4)               # Z
    a.label("fl_done")
    a.ret()

    # --- flags_add(R_A0 = dst, R_A1 = src, R_A2 = size) -> R_V0 = masked res; sets X,N,Z,V,C ---
    a.label("flags_add")
    a.andl(R_SR, R_SR, 0xFFE0)         # clear X,N,Z,V,C
    a.cmpi(R_A2, 1)
    a.br_cc(CC_NE, "fa_2")
    a.andl(R_V1, R_A0, 0xFF)
    a.andl(R_V2, R_A1, 0xFF)
    a.add(R_V3, R_V1, R_V2)
    a.andl(R_V0, R_V3, 0xFF)
    a.testl(R_V3, 0x100)
    a.br_cc(CC_E, "fa1_nv")
    a.ori(R_SR, R_SR, 0x11)            # X | C
    a.label("fa1_nv")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.andn(R_V4, R_V5, R_V4)
    a.testl(R_V4, 0x80)
    a.br_cc(CC_E, "fa1_nz")
    a.ori(R_SR, R_SR, 2)               # V
    a.label("fa1_nz")
    a.testl(R_V0, 0x80)
    a.br_cc(CC_E, "fa_z")
    a.ori(R_SR, R_SR, 8)               # N
    a.br("fa_z")

    a.label("fa_2")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_NE, "fa_4")
    a.andl(R_V1, R_A0, 0xFFFF)
    a.andl(R_V2, R_A1, 0xFFFF)
    a.add(R_V3, R_V1, R_V2)
    a.andl(R_V0, R_V3, 0xFFFF)
    a.testl(R_V3, 0x10000)
    a.br_cc(CC_E, "fa2_nv")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fa2_nv")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.andn(R_V4, R_V5, R_V4)
    a.testl(R_V4, 0x8000)
    a.br_cc(CC_E, "fa2_nz")
    a.ori(R_SR, R_SR, 2)
    a.label("fa2_nz")
    a.testl(R_V0, 0x8000)
    a.br_cc(CC_E, "fa_z")
    a.ori(R_SR, R_SR, 8)
    a.br("fa_z")

    a.label("fa_4")
    a.add(R_V0, R_A0, R_A1)
    # Unsigned carry: res < dst (unsigned)
    a.cmp(R_V0, R_A0)
    a.br_cc(CC_AE, "fa4_nv")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fa4_nv")
    a.xor(R_V4, R_A0, R_A1)
    a.xor(R_V5, R_A0, R_V0)
    a.andn(R_V4, R_V5, R_V4)
    a.testl(R_V4, 0x80000000)
    a.br_cc(CC_E, "fa4_nz")
    a.ori(R_SR, R_SR, 2)
    a.label("fa4_nz")
    a.testl(R_V0, 0x80000000)
    a.br_cc(CC_E, "fa_z")
    a.ori(R_SR, R_SR, 8)

    a.label("fa_z")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fa_done")
    a.ori(R_SR, R_SR, 4)
    a.label("fa_done")
    a.ret()

    # --- flags_sub_impl(R_A0 = dst, R_A1 = src, R_A2 = size, R_F3 = set_x) -> R_V0 = masked res ---
    a.label("flags_sub")
    a.addi(R_F3, 63, 1)
    a.br("flags_sub_common")
    a.label("flags_cmp")
    a.addi(R_F3, 63, 0)
    a.label("flags_sub_common")
    a.cmpi(R_F3, 0)
    a.br_cc(CC_E, "fs_keepx")
    a.andl(R_SR, R_SR, 0xFFE0)
    a.br("fs_go")
    a.label("fs_keepx")
    a.andl(R_SR, R_SR, 0xFFF0)
    a.label("fs_go")

    a.cmpi(R_A2, 1)
    a.br_cc(CC_NE, "fs_2")
    a.andl(R_V1, R_A0, 0xFF)
    a.andl(R_V2, R_A1, 0xFF)
    a.sub(R_V3, R_V1, R_V2)
    a.andl(R_V0, R_V3, 0xFF)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_AE, "fs1_nv")
    a.ori(R_SR, R_SR, 1)
    a.cmpi(R_F3, 0)
    a.br_cc(CC_E, "fs1_nv")
    a.ori(R_SR, R_SR, 0x10)
    a.label("fs1_nv")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.and_(R_V4, R_V4, R_V5)
    a.testl(R_V4, 0x80)
    a.br_cc(CC_E, "fs1_nz")
    a.ori(R_SR, R_SR, 2)
    a.label("fs1_nz")
    a.testl(R_V0, 0x80)
    a.br_cc(CC_E, "fs_z")
    a.ori(R_SR, R_SR, 8)
    a.br("fs_z")

    a.label("fs_2")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_NE, "fs_4")
    a.andl(R_V1, R_A0, 0xFFFF)
    a.andl(R_V2, R_A1, 0xFFFF)
    a.sub(R_V3, R_V1, R_V2)
    a.andl(R_V0, R_V3, 0xFFFF)
    a.cmp(R_V1, R_V2)
    a.br_cc(CC_AE, "fs2_nv")
    a.ori(R_SR, R_SR, 1)
    a.cmpi(R_F3, 0)
    a.br_cc(CC_E, "fs2_nv")
    a.ori(R_SR, R_SR, 0x10)
    a.label("fs2_nv")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.and_(R_V4, R_V4, R_V5)
    a.testl(R_V4, 0x8000)
    a.br_cc(CC_E, "fs2_nz")
    a.ori(R_SR, R_SR, 2)
    a.label("fs2_nz")
    a.testl(R_V0, 0x8000)
    a.br_cc(CC_E, "fs_z")
    a.ori(R_SR, R_SR, 8)
    a.br("fs_z")

    a.label("fs_4")
    a.sub(R_V0, R_A0, R_A1)
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_AE, "fs4_nv")
    a.ori(R_SR, R_SR, 1)
    a.cmpi(R_F3, 0)
    a.br_cc(CC_E, "fs4_nv")
    a.ori(R_SR, R_SR, 0x10)
    a.label("fs4_nv")
    a.xor(R_V4, R_A0, R_A1)
    a.xor(R_V5, R_A0, R_V0)
    a.and_(R_V4, R_V4, R_V5)
    a.testl(R_V4, 0x80000000)
    a.br_cc(CC_E, "fs4_nz")
    a.ori(R_SR, R_SR, 2)
    a.label("fs4_nz")
    a.testl(R_V0, 0x80000000)
    a.br_cc(CC_E, "fs_z")
    a.ori(R_SR, R_SR, 8)

    a.label("fs_z")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "fs_done")
    a.ori(R_SR, R_SR, 4)
    a.label("fs_done")
    a.ret()

    # --- flags_addx_subx(R_A0 = dst, R_A1 = src, R_A2 = size, R_F3 = is_sub) -> R_V0 ---
    # Sticky Z: Z cleared if res != 0, unchanged if res == 0!
    a.label("flags_addx_subx")
    a.shri(R_F0, R_SR, 4)
    a.andi(R_F0, R_F0, 1)              # R_F0 = old X (0 or 1)
    a.andl(R_SR, R_SR, 0xFFE4)         # preserve Z (bit 2), clear X/N/V/C
    a.cmpi(R_A2, 1)
    a.br_cc(CC_NE, "fx_2")
    a.andl(R_V1, R_A0, 0xFF)
    a.andl(R_V2, R_A1, 0xFF)
    a.cmpi(R_F3, 0)
    a.br_cc(CC_NE, "fx1_sub")
    a.add(R_V3, R_V1, R_V2)
    a.add(R_V3, R_V3, R_F0)
    a.andl(R_V0, R_V3, 0xFF)
    a.testl(R_V3, 0x100)
    a.br_cc(CC_E, "fx1_add_v")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fx1_add_v")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.andn(R_V4, R_V5, R_V4)
    a.br("fx1_nvz")
    a.label("fx1_sub")
    a.sub(R_V3, R_V1, R_V2)
    a.sub(R_V3, R_V3, R_F0)
    a.andl(R_V0, R_V3, 0xFF)
    a.testl(R_V3, 0x100)
    a.br_cc(CC_E, "fx1_sub_v")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fx1_sub_v")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.and_(R_V4, R_V4, R_V5)
    a.label("fx1_nvz")
    a.testl(R_V4, 0x80)
    a.br_cc(CC_E, "fx1_n")
    a.ori(R_SR, R_SR, 2)
    a.label("fx1_n")
    a.testl(R_V0, 0x80)
    a.br_cc(CC_E, "fx_sticky_z")
    a.ori(R_SR, R_SR, 8)
    a.br("fx_sticky_z")

    a.label("fx_2")
    a.cmpi(R_A2, 2)
    a.br_cc(CC_NE, "fx_4")
    a.andl(R_V1, R_A0, 0xFFFF)
    a.andl(R_V2, R_A1, 0xFFFF)
    a.cmpi(R_F3, 0)
    a.br_cc(CC_NE, "fx2_sub")
    a.add(R_V3, R_V1, R_V2)
    a.add(R_V3, R_V3, R_F0)
    a.andl(R_V0, R_V3, 0xFFFF)
    a.testl(R_V3, 0x10000)
    a.br_cc(CC_E, "fx2_add_v")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fx2_add_v")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.andn(R_V4, R_V5, R_V4)
    a.br("fx2_nvz")
    a.label("fx2_sub")
    a.sub(R_V3, R_V1, R_V2)
    a.sub(R_V3, R_V3, R_F0)
    a.andl(R_V0, R_V3, 0xFFFF)
    a.testl(R_V3, 0x10000)
    a.br_cc(CC_E, "fx2_sub_v")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fx2_sub_v")
    a.xor(R_V4, R_V1, R_V2)
    a.xor(R_V5, R_V1, R_V0)
    a.and_(R_V4, R_V4, R_V5)
    a.label("fx2_nvz")
    a.testl(R_V4, 0x8000)
    a.br_cc(CC_E, "fx2_n")
    a.ori(R_SR, R_SR, 2)
    a.label("fx2_n")
    a.testl(R_V0, 0x8000)
    a.br_cc(CC_E, "fx_sticky_z")
    a.ori(R_SR, R_SR, 8)
    a.br("fx_sticky_z")

    a.label("fx_4")
    a.cmpi(R_F3, 0)
    a.br_cc(CC_NE, "fx4_sub")
    a.add(R_V3, R_A0, R_A1)
    a.add(R_V0, R_V3, R_F0)
    # Carry if (V3 < A0) or (V0 < V3)
    a.cmp(R_V3, R_A0)
    a.br_cc(CC_B, "fx4_ac")
    a.cmp(R_V0, R_V3)
    a.br_cc(CC_AE, "fx4_av")
    a.label("fx4_ac")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fx4_av")
    a.xor(R_V4, R_A0, R_A1)
    a.xor(R_V5, R_A0, R_V0)
    a.andn(R_V4, R_V5, R_V4)
    a.br("fx4_nvz")
    a.label("fx4_sub")
    a.sub(R_V3, R_A0, R_A1)
    a.sub(R_V0, R_V3, R_F0)
    # Borrow if (A0 < A1) or (V3 < F0)
    a.cmp(R_A0, R_A1)
    a.br_cc(CC_B, "fx4_sc")
    a.cmp(R_V3, R_F0)
    a.br_cc(CC_AE, "fx4_sv")
    a.label("fx4_sc")
    a.ori(R_SR, R_SR, 0x11)
    a.label("fx4_sv")
    a.xor(R_V4, R_A0, R_A1)
    a.xor(R_V5, R_A0, R_V0)
    a.and_(R_V4, R_V4, R_V5)
    a.label("fx4_nvz")
    a.testl(R_V4, 0x80000000)
    a.br_cc(CC_E, "fx4_n")
    a.ori(R_SR, R_SR, 2)
    a.label("fx4_n")
    a.testl(R_V0, 0x80000000)
    a.br_cc(CC_E, "fx_sticky_z")
    a.ori(R_SR, R_SR, 8)

    a.label("fx_sticky_z")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "fx_done")
    a.andl(R_SR, R_SR, 0xFFFB)         # clear Z only if res != 0
    a.label("fx_done")
    a.ret()

    if not cpu040:
        # 68040 build: 020+ ea_decode (scaled index, full extension words) from m68k040_stage2
        _emit_68000_ea_decode(a)

    # --- ea_decode_low(R_A0 = size 1/2/4) — decodes EA from R_INSN[5:3] and R_INSN[2:0] ---
    a.label("ea_decode_low")
    a.mov(R_A2, R_A0)
    a.shri(R_A0, R_INSN, 3)
    a.andi(R_A0, R_A0, 7)
    a.andi(R_A1, R_INSN, 7)
    a.br("ea_decode")

    # --- ea_read(R_A0 = size 1/2/4) -> R_V0 ---
    a.label("ea_read")
    a.mov(R_A1, R_A0)                  # R_A1 = size
    a.cmpi(R_EA_KIND, 0)
    a.br_cc(CC_NE, "ear_k1")
    a.read_d(R_A0, R_EA_ADDR)
    a.br("mask_sz")
    a.label("ear_k1")
    a.cmpi(R_EA_KIND, 1)
    a.br_cc(CC_NE, "ear_k2")
    a.read_a(R_A0, R_EA_ADDR)
    a.br("mask_sz")
    a.label("ear_k2")
    a.cmpi(R_EA_KIND, 2)
    a.br_cc(CC_NE, "ear_k3")
    a.mov(R_A0, R_EA_ADDR)
    a.br("mem_read_sz")                # R_A0=addr, R_A1=size -> R_V0
    a.label("ear_k3")
    a.mov(R_V0, R_EA_VAL)
    a.ret()

    # --- ea_write(R_A0 = val, R_A1 = size 1/2/4) ---
    a.label("ea_write")
    a.cmpi(R_EA_KIND, 0)
    a.br_cc(CC_NE, "eaw_k1")
    a.mov(R_A2, R_A1)                  # size
    a.mov(R_A1, R_A0)                  # val
    a.mov(R_A0, R_EA_ADDR)             # dn
    a.br("write_dn_sz")
    a.label("eaw_k1")
    a.cmpi(R_EA_KIND, 1)
    a.br_cc(CC_NE, "eaw_k2")
    a.write_a(R_EA_ADDR, R_A0)
    a.ret()
    a.label("eaw_k2")
    a.cmpi(R_EA_KIND, 2)
    a.br_cc(CC_NE, "eaw_done")
    a.mov(R_A2, R_A1)                  # size
    a.mov(R_A1, R_A0)                  # val
    a.mov(R_A0, R_EA_ADDR)             # addr
    a.br("mem_write_sz")
    a.label("eaw_done")
    a.ret()

    # --- do_shift(R_A0 = val, R_A1 = count 0..63, R_A2 = (kind<<4)|(dir<<3)|size) -> R_V0 ---
    # kind: 0=AS, 1=LS, 2=ROX, 3=RO; dir: 0=right, 1=left; size: 1/2/4
    a.label("do_shift")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    a.andi(R_M3, R_A2, 7)              # size (1,2,4)
    a.shri(R_M4, R_A2, 3)
    a.andi(R_M4, R_M4, 1)              # dir (0=R, 1=L)
    a.shri(R_M5, R_A2, 4)
    a.andi(R_M5, R_M5, 3)              # kind (0=AS,1=LS,2=ROX,3=RO)
    a.mov(R_M1, R_A1)                  # count (0..63)
    # Mask val and compute mask (R_F0), msb_bit (R_F1), width_m1 (R_F2)
    a.cmpi(R_M3, 1)
    a.br_cc(CC_NE, "dsh_sz2")
    a.movl(R_F0, 0xFF)
    a.movl(R_F1, 0x80)
    a.addi(R_F2, 63, 7)
    a.br("dsh_szok")
    a.label("dsh_sz2")
    a.cmpi(R_M3, 2)
    a.br_cc(CC_NE, "dsh_sz4")
    a.movl(R_F0, 0xFFFF)
    a.movl(R_F1, 0x8000)
    a.addi(R_F2, 63, 15)
    a.br("dsh_szok")
    a.label("dsh_sz4")
    a.movl(R_F0, 0xFFFFFFFF)
    a.movl(R_F1, 0x80000000)
    a.addi(R_F2, 63, 31)
    a.label("dsh_szok")
    a.and_(R_M0, R_A0, R_F0)           # R_M0 = current masked value

    # Clear N, Z, V, C; preserve X
    a.andl(R_SR, R_SR, 0xFFF0)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "dsh_nonzero")
    # count == 0: for ROX, C = X; for others, C = 0; V = 0; X unchanged
    a.cmpi(R_M5, 2)
    a.br_cc(CC_NE, "dsh_set_nz")
    a.testi(R_SR, 0x10)
    a.br_cc(CC_E, "dsh_set_nz")
    a.ori(R_SR, R_SR, 1)
    a.br("dsh_set_nz")

    a.label("dsh_nonzero")
    # Track last_out in R_M2 (0/1), v_flag in R_F3 (0/1)
    a.addi(R_M2, 63, 0)
    a.addi(R_F3, 63, 0)

    a.label("dsh_loop")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_NE, "dsh_left")

    # --- Shift / Rotate RIGHT by 1 ---
    a.andi(R_M2, R_M0, 1)              # out_bit = bit 0
    a.and_(R_V0, R_M0, R_F1)           # old sign bit
    a.shri(R_M0, R_M0, 1)
    a.cmpi(R_M5, 0)                    # ASR: preserve sign
    a.br_cc(CC_NE, "dsh_r_k1")
    a.or_(R_M0, R_M0, R_V0)
    a.br("dsh_r_x")
    a.label("dsh_r_k1")
    a.cmpi(R_M5, 1)                    # LSR: 0 enters MSB
    a.br_cc(CC_E, "dsh_r_x")
    a.cmpi(R_M5, 2)                    # ROXR: old X enters MSB
    a.br_cc(CC_NE, "dsh_r_ro")
    a.testi(R_SR, 0x10)
    a.br_cc(CC_E, "dsh_r_x")
    a.or_(R_M0, R_M0, R_F1)
    a.br("dsh_r_x")
    a.label("dsh_r_ro")                # ROR: out_bit enters MSB (X unchanged!)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "dsh_step_next")
    a.or_(R_M0, R_M0, R_F1)
    a.br("dsh_step_next")
    a.label("dsh_r_x")
    # Update X = R_M2 (out_bit)
    a.andl(R_SR, R_SR, 0xFFEF)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "dsh_step_next")
    a.ori(R_SR, R_SR, 0x10)
    a.br("dsh_step_next")

    # --- Shift / Rotate LEFT by 1 ---
    a.label("dsh_left")
    a.srl(R_M2, R_M0, R_F2)
    a.andi(R_M2, R_M2, 1)              # out_bit = old MSB
    a.shli(R_M0, R_M0, 1)
    a.and_(R_M0, R_M0, R_F0)
    a.cmpi(R_M5, 0)                    # ASL: V set if new MSB != old MSB
    a.br_cc(CC_NE, "dsh_l_k1")
    a.srl(R_V0, R_M0, R_F2)
    a.andi(R_V0, R_V0, 1)
    a.cmp(R_V0, R_M2)
    a.br_cc(CC_E, "dsh_l_x")
    a.addi(R_F3, 63, 1)                # V = 1
    a.br("dsh_l_x")
    a.label("dsh_l_k1")
    a.cmpi(R_M5, 1)                    # LSL
    a.br_cc(CC_E, "dsh_l_x")
    a.cmpi(R_M5, 2)                    # ROXL: old X enters bit 0
    a.br_cc(CC_NE, "dsh_l_ro")
    a.testi(R_SR, 0x10)
    a.br_cc(CC_E, "dsh_l_x")
    a.ori(R_M0, R_M0, 1)
    a.br("dsh_l_x")
    a.label("dsh_l_ro")                # ROL: out_bit enters bit 0 (X unchanged!)
    a.or_(R_M0, R_M0, R_M2)
    a.br("dsh_step_next")
    a.label("dsh_l_x")
    a.andl(R_SR, R_SR, 0xFFEF)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "dsh_step_next")
    a.ori(R_SR, R_SR, 0x10)

    a.label("dsh_step_next")
    a.addi(R_M1, R_M1, -1)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "dsh_loop")

    # Set C = last_out (R_M2), V = R_F3
    a.cmpi(R_M2, 0)
    a.br_cc(CC_E, "dsh_v")
    a.ori(R_SR, R_SR, 1)
    a.label("dsh_v")
    a.cmpi(R_F3, 0)
    a.br_cc(CC_E, "dsh_set_nz")
    a.ori(R_SR, R_SR, 2)

    a.label("dsh_set_nz")
    a.and_(R_V1, R_M0, R_F1)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "dsh_z")
    a.ori(R_SR, R_SR, 8)
    a.label("dsh_z")
    a.cmpi(R_M0, 0)
    a.br_cc(CC_NE, "dsh_done")
    a.ori(R_SR, R_SR, 4)

    a.label("dsh_done")
    a.mov(R_V0, R_M0)
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- do_mul16(R_A0 = a16, R_A1 = b16, R_A2 = is_signed) -> R_V0 = u32 prod ---
    a.label("do_mul16")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.addi(R_M3, 63, 0)                # neg_sign = 0
    a.cmpi(R_A2, 0)
    a.br_cc(CC_NE, "dmul_s")
    a.andl(R_M0, R_A0, 0xFFFF)
    a.andl(R_M1, R_A1, 0xFFFF)
    a.br("dmul_go")
    a.label("dmul_s")
    a.sext16(R_M0, R_A0)
    a.sext16(R_M1, R_A1)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_GE, "dmul_s1")
    a.sub(R_M0, 63, R_M0)
    a.xori(R_M3, R_M3, 1)
    a.label("dmul_s1")
    a.cmpi(R_M1, 0)
    a.br_cc(CC_GE, "dmul_go")
    a.sub(R_M1, 63, R_M1)
    a.xori(R_M3, R_M3, 1)
    a.label("dmul_go")
    a.addi(R_V0, 63, 0)
    a.addi(R_M2, 63, 16)
    a.label("dmul_lp")
    a.testi(R_M1, 1)
    a.br_cc(CC_E, "dmul_sh")
    a.add(R_V0, R_V0, R_M0)
    a.label("dmul_sh")
    a.shli(R_M0, R_M0, 1)
    a.shri(R_M1, R_M1, 1)
    a.addi(R_M2, R_M2, -1)
    a.cmpi(R_M2, 0)
    a.br_cc(CC_NE, "dmul_lp")
    a.cmpi(R_M3, 0)
    a.br_cc(CC_E, "dmul_done")
    a.sub(R_V0, 63, R_V0)
    a.label("dmul_done")
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- do_div(R_A0 = num32, R_A1 = den16, R_A2 = is_signed) -> R_V0 = (rem<<16)|q, R_V1 = status(0=ok,1=ovf,2=div0) ---
    a.label("do_div")
    a.push_lr(R_LR)
    a.push(R_M0)
    a.push(R_M1)
    a.push(R_M2)
    a.push(R_M3)
    a.push(R_M4)
    a.push(R_M5)
    a.andl(R_M1, R_A1, 0xFFFF)
    a.cmpi(R_M1, 0)
    a.br_cc(CC_NE, "ddiv_nz")
    a.addi(R_V1, 63, 2)                # div0
    a.br("ddiv_exit")

    a.label("ddiv_nz")
    a.mov(R_M0, R_A0)                  # num
    a.addi(R_M4, 63, 0)                # num_neg
    a.addi(R_M5, 63, 0)                # q_neg
    a.cmpi(R_A2, 0)
    a.br_cc(CC_E, "ddiv_u")
    # Signed: take abs(num32), abs(sext16(den16))
    a.sext16(R_M1, R_M1)
    a.cmpi(R_M0, 0)
    a.br_cc(CC_GE, "ddiv_sd")
    a.sub(R_M0, 63, R_M0)
    a.addi(R_M4, 63, 1)
    a.xori(R_M5, R_M5, 1)
    a.label("ddiv_sd")
    a.cmpi(R_M1, 0)
    a.br_cc(CC_GE, "ddiv_u")
    a.sub(R_M1, 63, R_M1)
    a.xori(R_M5, R_M5, 1)

    a.label("ddiv_u")
    # Unsigned 32 / 16 restoring division: rem in R_M2, quot in R_M3
    a.addi(R_M2, 63, 0)
    a.addi(R_M3, 63, 0)
    a.addi(R_F0, 63, 32)
    a.label("ddiv_lp")
    a.shli(R_M2, R_M2, 1)
    a.shri(R_V0, R_M0, 31)
    a.or_(R_M2, R_M2, R_V0)
    a.shli(R_M0, R_M0, 1)
    a.shli(R_M3, R_M3, 1)
    a.cmp(R_M2, R_M1)
    a.br_cc(CC_B, "ddiv_next")
    a.sub(R_M2, R_M2, R_M1)
    a.ori(R_M3, R_M3, 1)
    a.label("ddiv_next")
    a.addi(R_F0, R_F0, -1)
    a.cmpi(R_F0, 0)
    a.br_cc(CC_NE, "ddiv_lp")

    # Overflow check
    a.cmpi(R_A2, 0)
    a.br_cc(CC_NE, "ddiv_ovf_s")
    a.cmpl(R_M3, 0x10000)
    a.br_cc(CC_B, "ddiv_pack")
    a.br("ddiv_ovf")

    a.label("ddiv_ovf_s")
    a.cmpi(R_M5, 0)
    a.br_cc(CC_NE, "ddiv_sneg")
    a.cmpl(R_M3, 0x8000)
    a.br_cc(CC_AE, "ddiv_ovf")
    a.br("ddiv_srem")
    a.label("ddiv_sneg")
    a.cmpl(R_M3, 0x8001)
    a.br_cc(CC_AE, "ddiv_ovf")
    a.sub(R_M3, 63, R_M3)
    a.label("ddiv_srem")
    a.cmpi(R_M4, 0)
    a.br_cc(CC_E, "ddiv_pack")
    a.sub(R_M2, 63, R_M2)

    a.label("ddiv_pack")
    a.shli(R_V0, R_M2, 16)
    a.andl(R_M3, R_M3, 0xFFFF)
    a.or_(R_V0, R_V0, R_M3)
    a.addi(R_V1, 63, 0)                # status = ok
    a.br("ddiv_exit")

    a.label("ddiv_ovf")
    a.addi(R_V1, 63, 1)                # status = overflow
    a.label("ddiv_exit")
    a.pop(R_M5)
    a.pop(R_M4)
    a.pop(R_M3)
    a.pop(R_M2)
    a.pop(R_M1)
    a.pop(R_M0)
    a.pop_lr_ret()

    # --- do_bcd(R_A0 = dst, R_A1 = src, R_A2 = is_sub) -> R_V0 (u8); updates X, C, sticky Z ---
    a.label("do_bcd")
    a.shri(R_V4, R_SR, 4)
    a.andi(R_V4, R_V4, 1)              # X
    a.andl(R_V1, R_A0, 0xFF)
    a.andl(R_V2, R_A1, 0xFF)
    a.andl(R_SR, R_SR, 0xFFE4)         # preserve Z, clear X,N,V,C
    a.cmpi(R_A2, 0)
    a.br_cc(CC_NE, "dbcd_sub")
    # ABCD: lo = (dst&0xF) + (src&0xF) + X; hi = (dst&0xF0) + (src&0xF0)
    a.andi(R_V3, R_V1, 0x0F)
    a.andi(R_V5, R_V2, 0x0F)
    a.add(R_V3, R_V3, R_V5)
    a.add(R_V3, R_V3, R_V4)
    a.andl(R_V1, R_V1, 0xF0)
    a.andl(R_V2, R_V2, 0xF0)
    a.add(R_V0, R_V1, R_V2)
    a.add(R_V0, R_V0, R_V3)
    a.cmpi(R_V3, 10)
    a.br_cc(CC_B, "dbcd_a_hi")
    a.addi(R_V0, R_V0, 6)
    a.label("dbcd_a_hi")
    a.cmpl(R_V0, 0xA0)
    a.br_cc(CC_B, "dbcd_fin")
    a.addi(R_V0, R_V0, 0x60)
    a.ori(R_SR, R_SR, 0x11)
    a.br("dbcd_fin")
    a.label("dbcd_sub")
    # SBCD / NBCD: dst - src - X
    a.andi(R_V3, R_V1, 0x0F)
    a.andi(R_V5, R_V2, 0x0F)
    a.sub(R_V3, R_V3, R_V5)
    a.sub(R_V3, R_V3, R_V4)            # lo (signed)
    a.sub(R_V0, R_V1, R_V2)
    a.sub(R_V0, R_V0, R_V4)
    a.cmpi(R_V3, 0)
    a.br_cc(CC_GE, "dbcd_s_hi")
    a.addi(R_V0, R_V0, -6)
    a.label("dbcd_s_hi")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_GE, "dbcd_fin")
    a.addi(R_V0, R_V0, -0x60)
    a.ori(R_SR, R_SR, 0x11)
    a.label("dbcd_fin")
    a.andl(R_V0, R_V0, 0xFF)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "dbcd_ret")
    a.andl(R_SR, R_SR, 0xFFFB)         # sticky Z: clear if nonzero
    a.label("dbcd_ret")
    a.ret()



def _emit_size_from_bits67(a: M68kStage2Asm, dst: int, prefix: str) -> None:
    """Decode size 1/2/4 from R_INSN[7:6] (0->1, 1->2, 2->4) into `dst`."""
    a.shri(dst, R_INSN, 6)
    a.andi(dst, dst, 3)
    a.addi(R_TMP, 63, 1)
    a.sll(dst, R_TMP, dst)             # 1<<0=1, 1<<1=2, 1<<2=4!


def emit_m68k_opcodes(a: M68kStage2Asm) -> None:
    """Emit all 16 top-nibble Motorola 68000 opcode handlers (`op_0` .. `op_F`).

    In the `cpu040=True` build (68040 assembler) a few 020+/040 encodings are diverted at
    emit time to handlers in `m68k040_stage2` (labels `op0_040`, `op4_040` via `op68_4`, ...);
    the 68000 build is unchanged."""
    cpu040 = _is040(a)

    # Helper: decode 2-bit size from R_INSN[7:6] into R_OP_SZ (1, 2, 4)
    # Using shift: 1 << ((R_INSN >> 6) & 3) -> 0:1, 1:2, 2:4 (leaf!)
    a.label("decode_sz67")
    a.shri(R_V0, R_INSN, 6)
    a.andi(R_V0, R_V0, 3)
    a.addi(R_OP_SZ, 63, 1)
    a.sll(R_OP_SZ, R_OP_SZ, R_V0)
    a.ret()

    # =========================================================================
    # OP 0: Immediate ALU (ORI/ANDI/SUBI/ADDI/EORI/CMPI), MOVEP, Bit ops
    # =========================================================================
    a.label("op_0")
    a.testl(R_INSN, 0x0100)
    a.br_cc(CC_NE, "op0_dyn_or_movep")
    a.shri(R_T0, R_INSN, 8)
    a.andi(R_T0, R_T0, 0x0F)
    a.cmpi(R_T0, 8)
    a.br_cc(CC_E, "op0_bit_static")
    if cpu040:
        # CMP2/CHK2/CAS/CAS2 (size field 11) and MOVES (0x0Exx)
        a.andl(R_T1, R_INSN, 0xC0)
        a.cmpl(R_T1, 0xC0)
        a.br_cc(CC_E, "op0_040")
        a.cmpi(R_T0, 14)
        a.br_cc(CC_E, "op0_040")

    # --- Immediate ALU: T0 in {0=ORI, 2=ANDI, 4=SUBI, 6=ADDI, 10=EORI, 12=CMPI} ---
    a.andl(R_T1, R_INSN, 0xFF)
    a.cmpi(R_T1, 0x3C)
    a.br_cc(CC_E, "op0_imm_ccr")
    a.cmpi(R_T1, 0x7C)
    a.br_cc(CC_E, "op0_imm_sr")

    a.call("decode_sz67")
    # Fetch immediate value into R_T1
    a.cmpi(R_OP_SZ, 4)
    a.br_cc(CC_E, "op0_imm32")
    a.call("fetch16")
    a.mov(R_T1, R_V0)
    a.cmpi(R_OP_SZ, 1)
    a.br_cc(CC_NE, "op0_ea")
    a.andl(R_T1, R_T1, 0xFF)
    a.br("op0_ea")
    a.label("op0_imm32")
    a.call("fetch16")
    a.shli(R_T1, R_V0, 16)
    a.call("fetch16")
    a.or_(R_T1, R_T1, R_V0)

    a.label("op0_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T2, R_V0)                  # dst

    a.cmpi(R_T0, 0)                    # ORI
    a.br_cc(CC_NE, "op0_chk2")
    a.or_(R_T3, R_T2, R_T1)
    a.br("op0_logic_wb")
    a.label("op0_chk2")
    a.cmpi(R_T0, 2)                    # ANDI
    a.br_cc(CC_NE, "op0_chk4")
    a.and_(R_T3, R_T2, R_T1)
    a.br("op0_logic_wb")
    a.label("op0_chk4")
    a.cmpi(R_T0, 4)                    # SUBI
    a.br_cc(CC_NE, "op0_chk6")
    a.mov(R_A0, R_T2)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_sub")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")
    a.label("op0_chk6")
    a.cmpi(R_T0, 6)                    # ADDI
    a.br_cc(CC_NE, "op0_chk10")
    a.mov(R_A0, R_T2)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_add")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")
    a.label("op0_chk10")
    a.cmpi(R_T0, 10)                   # EORI
    a.br_cc(CC_NE, "op0_chk12")
    a.xor(R_T3, R_T2, R_T1)
    a.label("op0_logic_wb")
    a.mov(R_A0, R_T3)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.mov(R_A0, R_T3)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")
    a.label("op0_chk12")               # CMPI
    a.mov(R_A0, R_T2)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_cmp")
    a.br("main_loop")

    # ORI/ANDI/EORI to CCR
    a.label("op0_imm_ccr")
    a.call("fetch16")
    a.andl(R_T1, R_V0, 0x1F)
    a.andl(R_T2, R_SR, 0x1F)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "op0_ccr_a")
    a.or_(R_T2, R_T2, R_T1)
    a.br("op0_ccr_st")
    a.label("op0_ccr_a")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "op0_ccr_e")
    a.and_(R_T2, R_T2, R_T1)
    a.br("op0_ccr_st")
    a.label("op0_ccr_e")
    a.xor(R_T2, R_T2, R_T1)
    a.label("op0_ccr_st")
    a.andl(R_SR, R_SR, 0xFFE0)
    a.or_(R_SR, R_SR, R_T2)
    a.br("main_loop")

    # ORI/ANDI/EORI to SR (privileged!)
    a.label("op0_imm_sr")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_NE, "op0_sr_ok")
    a.addi(R_A0, 63, 8)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op0_sr_ok")
    a.call("fetch16")
    a.mov(R_T1, R_V0)
    a.cmpi(R_T0, 0)
    a.br_cc(CC_NE, "op0_sr_a")
    a.or_(R_A0, R_SR, R_T1)
    a.br("op0_sr_st")
    a.label("op0_sr_a")
    a.cmpi(R_T0, 2)
    a.br_cc(CC_NE, "op0_sr_e")
    a.and_(R_A0, R_SR, R_T1)
    a.br("op0_sr_st")
    a.label("op0_sr_e")
    a.xor(R_A0, R_SR, R_T1)
    a.label("op0_sr_st")
    a.call("set_sr")
    a.br("main_loop")

    # Dynamic bit ops or MOVEP
    a.label("op0_dyn_or_movep")
    a.shri(R_T0, R_INSN, 3)
    a.andi(R_T0, R_T0, 7)
    a.cmpi(R_T0, 1)
    a.br_cc(CC_E, "op0_movep")
    # Dynamic bit op: bit = D[(R_INSN>>9)&7]
    a.shri(R_T0, R_INSN, 9)
    a.andi(R_T0, R_T0, 7)
    a.read_d(R_T1, R_T0)               # R_T1 = bit number
    a.br("op0_bit_common")

    a.label("op0_bit_static")
    a.call("fetch16")
    a.andl(R_T1, R_V0, 0xFF)           # R_T1 = static bit number

    a.label("op0_bit_common")
    # op = (R_INSN >> 6) & 3 (0=BTST, 1=BCHG, 2=BCLR, 3=BSET)
    a.shri(R_T2, R_INSN, 6)
    a.andi(R_T2, R_T2, 3)
    a.shri(R_T3, R_INSN, 3)
    a.andi(R_T3, R_T3, 7)              # EA mode
    a.addi(R_OP_SZ, 63, 1)
    a.addi(R_T4, 63, 7)                # mod mask = 7 for mem
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "op0_bit_ea")
    a.addi(R_OP_SZ, 63, 4)             # Dn -> 32-bit
    a.addi(R_T4, 63, 31)               # mod mask = 31
    a.label("op0_bit_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T5, R_V0)                  # val
    a.and_(R_T1, R_T1, R_T4)           # bit_idx
    a.addi(R_T4, 63, 1)
    a.sll(R_T4, R_T4, R_T1)            # bit mask
    # Z = 1 if (val & mask) == 0 else 0
    a.andl(R_SR, R_SR, 0xFFFB)
    a.and_(R_V0, R_T5, R_T4)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "op0_bit_mod")
    a.ori(R_SR, R_SR, 4)
    a.label("op0_bit_mod")
    a.cmpi(R_T2, 0)                    # BTST -> no writeback
    a.br_cc(CC_E, "main_loop")
    a.cmpi(R_T2, 1)                    # BCHG
    a.br_cc(CC_NE, "op0_bit_clr")
    a.xor(R_T5, R_T5, R_T4)
    a.br("op0_bit_wb")
    a.label("op0_bit_clr")
    a.cmpi(R_T2, 2)                    # BCLR
    a.br_cc(CC_NE, "op0_bit_set")
    a.andn(R_T5, R_T5, R_T4)
    a.br("op0_bit_wb")
    a.label("op0_bit_set")             # BSET
    a.or_(R_T5, R_T5, R_T4)
    a.label("op0_bit_wb")
    a.mov(R_A0, R_T5)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")

    # MOVEP: 0000 ddd 1ms 001 aaa + d16
    a.label("op0_movep")
    a.call("fetch16")
    a.sext16(R_T0, R_V0)
    a.andi(R_T1, R_INSN, 7)            # An
    a.read_a(R_T2, R_T1)
    a.add(R_T2, R_T2, R_T0)            # base addr
    a.shri(R_T3, R_INSN, 9)
    a.andi(R_T3, R_T3, 7)              # Dn
    a.shri(R_T4, R_INSN, 6)
    a.andi(R_T4, R_T4, 7)              # opmode: 4=m2r.w, 5=m2r.l, 6=r2m.w, 7=r2m.l
    a.cmpi(R_T4, 6)
    a.br_cc(CC_AE, "op0_mp_w")
    # Memory -> Register
    a.cmpi(R_T4, 4)
    a.br_cc(CC_NE, "op0_mp_rl")
    a.mov(R_A0, R_T2)
    a.call("mem_r8")
    a.shli(R_T5, R_V0, 8)
    a.addi(R_A0, R_T2, 2)
    a.call("mem_r8")
    a.or_(R_A1, R_T5, R_V0)
    a.mov(R_A0, R_T3)
    a.addi(R_A2, 63, 2)
    a.call("write_dn_sz")
    a.br("main_loop")
    a.label("op0_mp_rl")
    a.mov(R_A0, R_T2)
    a.call("mem_r8")
    a.shli(R_T5, R_V0, 24)
    a.addi(R_A0, R_T2, 2)
    a.call("mem_r8")
    a.shli(R_V0, R_V0, 16)
    a.or_(R_T5, R_T5, R_V0)
    a.addi(R_A0, R_T2, 4)
    a.call("mem_r8")
    a.shli(R_V0, R_V0, 8)
    a.or_(R_T5, R_T5, R_V0)
    a.addi(R_A0, R_T2, 6)
    a.call("mem_r8")
    a.or_(R_T5, R_T5, R_V0)
    a.write_d_full(R_T3, R_T5)
    a.br("main_loop")
    a.label("op0_mp_w")
    a.read_d(R_T5, R_T3)
    a.cmpi(R_T4, 6)
    a.br_cc(CC_NE, "op0_mp_wl")
    a.mov(R_A0, R_T2)
    a.shri(R_A1, R_T5, 8)
    a.call("mem_w8")
    a.addi(R_A0, R_T2, 2)
    a.mov(R_A1, R_T5)
    a.call("mem_w8")
    a.br("main_loop")
    a.label("op0_mp_wl")
    a.mov(R_A0, R_T2)
    a.shri(R_A1, R_T5, 24)
    a.call("mem_w8")
    a.addi(R_A0, R_T2, 2)
    a.shri(R_A1, R_T5, 16)
    a.call("mem_w8")
    a.addi(R_A0, R_T2, 4)
    a.shri(R_A1, R_T5, 8)
    a.call("mem_w8")
    a.addi(R_A0, R_T2, 6)
    a.mov(R_A1, R_T5)
    a.call("mem_w8")
    a.br("main_loop")

    # =========================================================================
    # OP 1, 2, 3: MOVE.B, MOVE.L, MOVE.W & MOVEA.L, MOVEA.W
    # =========================================================================
    a.label("op_1")
    a.addi(R_OP_SZ, 63, 1)
    a.br("op_move_common")
    a.label("op_2")
    a.addi(R_OP_SZ, 63, 4)
    a.br("op_move_common")
    a.label("op_3")
    a.addi(R_OP_SZ, 63, 2)
    a.label("op_move_common")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T0, R_V0)                  # src val
    a.shri(R_T1, R_INSN, 6)
    a.andi(R_T1, R_T1, 7)              # dst mode
    a.shri(R_T2, R_INSN, 9)
    a.andi(R_T2, R_T2, 7)              # dst reg
    a.cmpi(R_T1, 1)
    a.br_cc(CC_NE, "op_move_ea")
    # MOVEA: sign-extend word, write An, no flags!
    a.cmpi(R_OP_SZ, 2)
    a.br_cc(CC_NE, "op_movea_l")
    a.sext16(R_T0, R_T0)
    a.label("op_movea_l")
    a.write_a(R_T2, R_T0)
    a.br("main_loop")
    a.label("op_move_ea")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_T2)
    a.mov(R_A2, R_OP_SZ)
    a.call("ea_decode")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")

    # =========================================================================
    # OP 4: Miscellaneous (LEA, CHK, JMP, JSR, MOVEM, LINK, UNLK, TRAP, RTE, RTS, STOP, ...)
    # =========================================================================
    a.label("op68_4" if cpu040 else "op_4")
    # LEA: (insn & 0x01C0) == 0x01C0
    a.andl(R_T0, R_INSN, 0x01C0)
    a.cmpl(R_T0, 0x01C0)
    a.br_cc(CC_NE, "op4_chk")
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)
    a.write_a(R_T1, R_EA_ADDR)
    a.br("main_loop")

    # CHK: (insn & 0x01C0) == 0x0180
    a.label("op4_chk")
    a.cmpl(R_T0, 0x0180)
    a.br_cc(CC_NE, "op4_4e")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.sext16(R_T1, R_V0)               # upper bound
    a.shri(R_T2, R_INSN, 9)
    a.andi(R_T2, R_T2, 7)
    a.read_d(R_T3, R_T2)
    a.sext16(R_T3, R_T3)
    a.cmpi(R_T3, 0)
    a.br_cc(CC_GE, "op4_chk_hi")
    a.ori(R_SR, R_SR, 8)               # N = 1
    a.addi(R_A0, 63, 6)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op4_chk_hi")
    a.cmp(R_T3, R_T1)
    a.br_cc(CC_LE, "main_loop")
    a.andl(R_SR, R_SR, 0xFFF7)         # N = 0
    a.addi(R_A0, 63, 6)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")

    # Check 0x4E** group (TRAP, LINK, UNLK, MOVE USP, RESET, NOP, STOP, RTE, RTS, TRAPV, RTR, JSR, JMP)
    a.label("op4_4e")
    a.andl(R_T0, R_INSN, 0xFF00)
    a.cmpl(R_T0, 0x4E00)
    a.br_cc(CC_NE, "op4_4afc")

    # JSR (0x4E80..0x4EBF) and JMP (0x4EC0..0x4EFF)
    a.andl(R_T1, R_INSN, 0xFFC0)
    a.cmpl(R_T1, 0x4E80)
    a.br_cc(CC_NE, "op4_jmp")
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.mov(R_T2, R_EA_ADDR)
    a.mov(R_A0, R_PC)
    a.call("push32")
    a.mov(R_PC, R_T2)
    a.br("main_loop")
    a.label("op4_jmp")
    a.cmpl(R_T1, 0x4EC0)
    a.br_cc(CC_NE, "op4_4e_low")
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.mov(R_PC, R_EA_ADDR)
    a.br("main_loop")

    a.label("op4_4e_low")
    a.andl(R_T1, R_INSN, 0xFFF0)
    a.cmpl(R_T1, 0x4E40)               # TRAP #v
    a.br_cc(CC_NE, "op4_link")
    a.andi(R_A0, R_INSN, 15)
    a.addi(R_A0, R_A0, 32)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")

    a.label("op4_link")
    a.andl(R_T1, R_INSN, 0xFFF8)
    a.cmpl(R_T1, 0x4E50)               # LINK An, #d16
    a.br_cc(CC_NE, "op4_unlk")
    a.andi(R_T2, R_INSN, 7)
    a.call("fetch16")
    a.sext16(R_T3, R_V0)               # disp
    a.read_a(R_A0, R_T2)
    a.call("push32")
    a.ld_st(R_T4, OFF_A0 + 28)         # new A7
    a.write_a(R_T2, R_T4)
    a.add(R_T4, R_T4, R_T3)
    a.st_st(OFF_A0 + 28, R_T4)
    a.br("main_loop")

    a.label("op4_unlk")
    a.cmpl(R_T1, 0x4E58)               # UNLK An
    a.br_cc(CC_NE, "op4_usp")
    a.andi(R_T2, R_INSN, 7)
    a.read_a(R_T3, R_T2)
    if cpu040:
        # Read (An) before touching A7 so an access error on the load is restartable
        # (A7 is not yet An when the fault frame is pushed).  Same result as below.
        a.mov(R_A0, R_T3)
        a.call("mem_r32")
        a.addi(R_T3, R_T3, 4)
        a.st_st(OFF_A0 + 28, R_T3)
    else:
        a.st_st(OFF_A0 + 28, R_T3)
        a.call("pop32")
    a.write_a(R_T2, R_V0)
    a.br("main_loop")

    a.label("op4_usp")
    a.andl(R_T1, R_INSN, 0xFFF0)
    a.cmpl(R_T1, 0x4E60)               # MOVE USP
    a.br_cc(CC_NE, "op4_4e7x")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_NE, "op4_usp_ok")
    a.addi(R_A0, 63, 8)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op4_usp_ok")
    a.andi(R_T2, R_INSN, 7)
    a.testi(R_INSN, 8)
    a.br_cc(CC_NE, "op4_usp_to_an")
    a.read_a(R_V0, R_T2)
    a.st_st(OFF_ALT_SP, R_V0)
    a.br("main_loop")
    a.label("op4_usp_to_an")
    a.ld_st(R_V0, OFF_ALT_SP)
    a.write_a(R_T2, R_V0)
    a.br("main_loop")

    a.label("op4_4e7x")
    a.cmpl(R_INSN, 0x4E75)             # RTS (check hottest first!)
    a.br_cc(CC_NE, "op4_nop")
    a.call("pop32")
    a.mov(R_PC, R_V0)
    a.br("main_loop")
    a.label("op4_nop")
    a.cmpl(R_INSN, 0x4E71)             # NOP
    a.br_cc(CC_E, "main_loop")
    a.cmpl(R_INSN, 0x4E73)             # RTE
    a.br_cc(CC_NE, "op4_rtr")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_NE, "op4_rte_ok")
    a.addi(R_A0, 63, 8)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op4_rte_ok")
    a.call("pop16")
    a.mov(R_T2, R_V0)                  # new SR
    a.call("pop32")
    a.mov(R_PC, R_V0)
    a.mov(R_A0, R_T2)
    a.call("set_sr")
    a.br("main_loop")
    a.label("op4_rtr")
    a.cmpl(R_INSN, 0x4E77)             # RTR
    a.br_cc(CC_NE, "op4_stop")
    a.call("pop16")
    a.andl(R_V0, R_V0, 0x1F)
    a.andl(R_SR, R_SR, 0xFFE0)
    a.or_(R_SR, R_SR, R_V0)
    a.call("pop32")
    a.mov(R_PC, R_V0)
    a.br("main_loop")
    a.label("op4_stop")
    a.cmpl(R_INSN, 0x4E72)             # STOP #imm
    a.br_cc(CC_NE, "op4_trapv")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_NE, "op4_stop_ok")
    a.addi(R_A0, 63, 8)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op4_stop_ok")
    a.call("fetch16")
    a.mov(R_A0, R_V0)
    a.call("set_sr")
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_HALTED, R_V0)
    # In flat test mode (R_MODE == 0), STOP terminates cleanly and reports state!
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "flat_stop_report")
    a.br("main_loop")
    a.label("op4_trapv")
    a.cmpl(R_INSN, 0x4E76)             # TRAPV
    a.br_cc(CC_NE, "op4_reset")
    a.testi(R_SR, 2)
    a.br_cc(CC_E, "main_loop")
    a.addi(R_A0, 63, 7)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op4_reset")
    a.cmpl(R_INSN, 0x4E70)             # RESET (privileged no-op)
    a.br_cc(CC_NE, "op4_illegal")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_NE, "main_loop")
    a.addi(R_A0, 63, 8)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")

    # ILLEGAL (0x4AFC)
    a.label("op4_4afc")
    a.cmpl(R_INSN, 0x4AFC)
    a.br_cc(CC_NE, "op4_movem_chk")
    a.label("op4_illegal")
    a.addi(R_A0, 63, 4)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")

    # MOVEM: (insn & 0xFB80) == 0x4880 and mode != 0 (mode==0 is EXT!)
    a.label("op4_movem_chk")
    a.andl(R_T0, R_INSN, 0xFB80)
    a.cmpl(R_T0, 0x4880)
    a.br_cc(CC_NE, "op4_unary")
    a.shri(R_T1, R_INSN, 3)
    a.andi(R_T1, R_T1, 7)              # EA mode
    a.cmpi(R_T1, 0)
    a.br_cc(CC_E, "op4_ext")           # mode 0 -> EXT.W / EXT.L!
    # MOVEM execution: R_T0=mask, R_T1=mode, R_T2=reg, R_T3=dir(0=r2m,1=m2r), R_OP_SZ=2/4
    a.call("fetch16")
    a.mov(R_T0, R_V0)                  # register mask
    a.andi(R_T2, R_INSN, 7)            # EA reg
    a.shri(R_T3, R_INSN, 10)
    a.andi(R_T3, R_T3, 1)              # dir: 0=reg->mem, 1=mem->reg
    a.addi(R_OP_SZ, 63, 2)
    a.testi(R_INSN, 0x40)
    a.br_cc(CC_E, "op4_mm_szok")
    a.addi(R_OP_SZ, 63, 4)
    a.label("op4_mm_szok")

    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "op4_mm_m2r")

    # --- MOVEM Reg -> Mem ---
    a.cmpi(R_T1, 4)
    a.br_cc(CC_NE, "op4_mm_r2m_ea")
    # Pre-decrement -(An): reversed bit order (bit 0 = A7 .. bit 15 = D0)
    a.read_a(R_T4, R_T2)               # addr
    a.addi(R_T5, 63, 0)                # bit i = 0..15
    a.label("op4_mm_pre_lp")
    a.srl(R_V0, R_T0, R_T5)
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "op4_mm_pre_nx")
    a.sub(R_T4, R_T4, R_OP_SZ)
    a.addi(R_V1, 63, 15)
    a.sub(R_V1, R_V1, R_T5)            # reg16 = 15 - i
    a.read_reg16(R_A1, R_V1)
    if cpu040:
        # 68020+: a stored -(An) base register is its initial value minus the operand
        # size (68000/010 store the initial value).  An itself is written after the loop.
        a.addi(R_V2, R_T2, 8)
        a.cmp(R_V1, R_V2)
        a.br_cc(CC_NE, "op4_mm_pre_st")
        a.sub(R_A1, R_A1, R_OP_SZ)
        a.label("op4_mm_pre_st")
    a.mov(R_A0, R_T4)
    a.mov(R_A2, R_OP_SZ)
    a.call("mem_write_sz")
    a.label("op4_mm_pre_nx")
    a.addi(R_T5, R_T5, 1)
    a.cmpi(R_T5, 16)
    a.br_cc(CC_B, "op4_mm_pre_lp")
    a.write_a(R_T2, R_T4)
    a.br("main_loop")

    a.label("op4_mm_r2m_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_T4, R_EA_ADDR)
    a.addi(R_T5, 63, 0)
    a.label("op4_mm_r2m_lp")
    a.srl(R_V0, R_T0, R_T5)
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "op4_mm_r2m_nx")
    a.read_reg16(R_A1, R_T5)
    a.mov(R_A0, R_T4)
    a.mov(R_A2, R_OP_SZ)
    a.call("mem_write_sz")
    a.add(R_T4, R_T4, R_OP_SZ)
    a.label("op4_mm_r2m_nx")
    a.addi(R_T5, R_T5, 1)
    a.cmpi(R_T5, 16)
    a.br_cc(CC_B, "op4_mm_r2m_lp")
    a.br("main_loop")

    # --- MOVEM Mem -> Reg (sign-extends word loads to 32-bit for both Dn and An!) ---
    a.label("op4_mm_m2r")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "op4_mm_m2r_ea")
    a.read_a(R_T4, R_T2)               # post-inc (An)+ start addr
    a.br("op4_mm_m2r_go")
    a.label("op4_mm_m2r_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_T4, R_EA_ADDR)
    a.label("op4_mm_m2r_go")
    a.addi(R_T5, 63, 0)
    a.label("op4_mm_m2r_lp")
    a.srl(R_V0, R_T0, R_T5)
    a.testi(R_V0, 1)
    a.br_cc(CC_E, "op4_mm_m2r_nx")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("mem_read_sz")
    a.cmpi(R_OP_SZ, 2)
    a.br_cc(CC_NE, "op4_mm_m2r_st")
    a.sext16(R_V0, R_V0)
    a.label("op4_mm_m2r_st")
    a.write_reg16(R_T5, R_V0)
    a.add(R_T4, R_T4, R_OP_SZ)
    a.label("op4_mm_m2r_nx")
    a.addi(R_T5, R_T5, 1)
    a.cmpi(R_T5, 16)
    a.br_cc(CC_B, "op4_mm_m2r_lp")
    a.cmpi(R_T1, 3)
    a.br_cc(CC_NE, "main_loop")
    a.write_a(R_T2, R_T4)
    a.br("main_loop")

    # EXT.W (0x4880..0x4887) / EXT.L (0x48C0..0x48C7)
    a.label("op4_ext")
    a.andi(R_T0, R_INSN, 7)
    a.read_d(R_T1, R_T0)
    a.testi(R_INSN, 0x40)
    a.br_cc(CC_NE, "op4_ext_l")
    a.sext8(R_T1, R_T1)
    a.mov(R_A0, R_T0)
    a.mov(R_A1, R_T1)
    a.addi(R_A2, 63, 2)
    a.call("write_dn_sz")
    a.mov(R_A0, R_T1)
    a.addi(R_A1, 63, 2)
    a.call("flags_logic")
    a.br("main_loop")
    a.label("op4_ext_l")
    a.sext16(R_T1, R_T1)
    a.write_d_full(R_T0, R_T1)
    a.mov(R_A0, R_T1)
    a.addi(R_A1, 63, 4)
    a.call("flags_logic")
    a.br("main_loop")

    # Remaining 0x4*** unary / SR / SWAP / PEA / NBCD / TAS / TST
    a.label("op4_unary")
    a.andl(R_T0, R_INSN, 0xFFC0)
    # NBCD: 0x4800..0x483F
    a.cmpl(R_T0, 0x4800)
    a.br_cc(CC_NE, "op4_swap_pea")
    a.addi(R_A0, 63, 1)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 1)
    a.call("ea_read")
    a.addi(R_A0, 63, 0)
    a.mov(R_A1, R_V0)
    a.addi(R_A2, 63, 1)                # 0 - dst - X
    a.call("do_bcd")
    a.mov(R_A0, R_V0)
    a.addi(R_A1, 63, 1)
    a.call("ea_write")
    a.br("main_loop")

    a.label("op4_swap_pea")
    a.cmpl(R_T0, 0x4840)
    a.br_cc(CC_NE, "op4_tas")
    a.shri(R_T1, R_INSN, 3)
    a.andi(R_T1, R_T1, 7)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "op4_pea")
    # SWAP Dn
    a.andi(R_T2, R_INSN, 7)
    a.read_d(R_T3, R_T2)
    a.roli(R_T3, R_T3, 16)
    a.write_d_full(R_T2, R_T3)
    a.mov(R_A0, R_T3)
    a.addi(R_A1, 63, 4)
    a.call("flags_logic")
    a.br("main_loop")
    a.label("op4_pea")
    a.addi(R_A0, 63, 4)
    a.call("ea_decode_low")
    a.mov(R_A0, R_EA_ADDR)
    a.call("push32")
    a.br("main_loop")

    a.label("op4_tas")
    a.cmpl(R_T0, 0x4AC0)
    a.br_cc(CC_NE, "op4_sr_ops")
    a.addi(R_A0, 63, 1)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 1)
    a.call("ea_read")
    a.mov(R_T1, R_V0)
    a.mov(R_A0, R_T1)
    a.addi(R_A1, 63, 1)
    a.call("flags_logic")
    a.orl(R_A0, R_T1, 0x80)
    a.addi(R_A1, 63, 1)
    a.call("ea_write")
    a.br("main_loop")

    # MOVE from SR (40C0), MOVE to CCR (44C0), MOVE to SR (46C0)
    a.label("op4_sr_ops")
    a.cmpl(R_T0, 0x40C0)
    a.br_cc(CC_NE, "op4_to_ccr")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.mov(R_A0, R_SR)
    a.addi(R_A1, 63, 2)
    a.call("ea_write")
    a.br("main_loop")

    a.label("op4_to_ccr")
    a.cmpl(R_T0, 0x44C0)
    a.br_cc(CC_NE, "op4_to_sr")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.andl(R_V0, R_V0, 0x1F)
    a.andl(R_SR, R_SR, 0xFFE0)
    a.or_(R_SR, R_SR, R_V0)
    a.br("main_loop")

    a.label("op4_to_sr")
    a.cmpl(R_T0, 0x46C0)
    a.br_cc(CC_NE, "op4_sz_unary")
    a.testl(R_SR, 0x2000)
    a.br_cc(CC_NE, "op4_tosr_ok")
    a.addi(R_A0, 63, 8)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op4_tosr_ok")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.mov(R_A0, R_V0)
    a.call("set_sr")
    a.br("main_loop")

    # Sized unary: NEGX (40), CLR (42), NEG (44), NOT (46), TST (4A)
    a.label("op4_sz_unary")
    a.call("decode_sz67")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.andl(R_T0, R_INSN, 0xFF00)
    a.cmpl(R_T0, 0x4200)               # CLR
    a.br_cc(CC_NE, "op4_u_read")
    a.addi(R_A0, 63, 0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.andl(R_SR, R_SR, 0xFFF0)
    a.ori(R_SR, R_SR, 4)               # Z=1, N=V=C=0, X unchanged
    a.br("main_loop")

    a.label("op4_u_read")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T1, R_V0)
    a.cmpl(R_T0, 0x4A00)               # TST
    a.br_cc(CC_NE, "op4_not")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")
    a.label("op4_not")
    a.cmpl(R_T0, 0x4600)               # NOT
    a.br_cc(CC_NE, "op4_neg")
    a.movl(R_V0, 0xFFFFFFFF)
    a.xor(R_T1, R_T1, R_V0)
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")
    a.label("op4_neg")
    a.cmpl(R_T0, 0x4400)               # NEG
    a.br_cc(CC_NE, "op4_negx")
    a.addi(R_A0, 63, 0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_sub")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")
    a.label("op4_negx")                # NEGX (0x4000)
    a.addi(R_A0, 63, 0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.addi(R_F3, 63, 1)
    a.call("flags_addx_subx")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")

    # =========================================================================
    # OP 5: ADDQ, SUBQ, Scc, DBcc
    # =========================================================================
    a.label("op_5")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 3)
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "op5_scc_dbcc")

    # ADDQ / SUBQ
    a.call("decode_sz67")
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "op5_qok")
    a.addi(R_T1, 63, 8)
    a.label("op5_qok")
    a.shri(R_T2, R_INSN, 3)
    a.andi(R_T2, R_T2, 7)              # EA mode
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "op5_ea")
    # ADDQ/SUBQ to An: always full 32-bit, no flags!
    a.andi(R_T3, R_INSN, 7)
    a.read_a(R_T4, R_T3)
    a.testl(R_INSN, 0x0100)
    a.br_cc(CC_NE, "op5_an_sub")
    a.add(R_T4, R_T4, R_T1)
    a.write_a(R_T3, R_T4)
    a.br("main_loop")
    a.label("op5_an_sub")
    a.sub(R_T4, R_T4, R_T1)
    a.write_a(R_T3, R_T4)
    a.br("main_loop")

    a.label("op5_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.testl(R_INSN, 0x0100)
    a.br_cc(CC_NE, "op5_sub")
    a.call("flags_add")
    a.br("op5_wb")
    a.label("op5_sub")
    a.call("flags_sub")
    a.label("op5_wb")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")

    # Scc / DBcc
    a.label("op5_scc_dbcc")
    a.shri(R_T0, R_INSN, 8)
    a.andi(R_T0, R_T0, 15)             # cond
    a.shri(R_T1, R_INSN, 3)
    a.andi(R_T1, R_T1, 7)
    a.cmpi(R_T1, 1)
    a.br_cc(CC_E, "op5_dbcc")
    if cpu040:
        # TRAPcc: mode 7, reg 2 (.W), 3 (.L), 4 (no operand)
        a.cmpi(R_T1, 7)
        a.br_cc(CC_NE, "op5_scc_go")
        a.andi(R_T2, R_INSN, 7)
        a.cmpi(R_T2, 2)
        a.br_cc(CC_AE, "op5_trapcc")
        a.label("op5_scc_go")
    # Scc <ea>
    a.addi(R_A0, 63, 1)
    a.call("ea_decode_low")
    a.mov(R_A0, R_T0)
    a.call("eval_cc")
    a.addi(R_A0, 63, 0)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "op5_scc_w")
    a.movl(R_A0, 0xFF)
    a.label("op5_scc_w")
    a.addi(R_A1, 63, 1)
    a.call("ea_write")
    a.br("main_loop")

    # DBcc Dn, d16
    a.label("op5_dbcc")
    a.mov(R_T2, R_PC)                  # base_pc
    a.call("fetch16")
    a.sext16(R_T3, R_V0)               # disp16
    a.mov(R_A0, R_T0)
    a.call("eval_cc")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "main_loop")        # condition true -> terminate loop
    a.andi(R_T4, R_INSN, 7)
    a.read_d(R_T5, R_T4)
    a.addi(R_T5, R_T5, -1)
    a.andl(R_T5, R_T5, 0xFFFF)
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_T5)
    a.addi(R_A2, 63, 2)
    a.call("write_dn_sz")
    a.cmpl(R_T5, 0xFFFF)
    a.br_cc(CC_E, "main_loop")
    a.add(R_PC, R_T2, R_T3)
    a.br("main_loop")

    # =========================================================================
    # OP 6: BRA, BSR, Bcc
    # =========================================================================
    a.label("op_6")
    a.mov(R_T0, R_PC)                  # base_pc (right after opcode word!)
    a.sext8(R_T1, R_INSN)              # disp8
    if cpu040:
        a.cmpi(R_T1, -1)               # disp8 == 0xFF -> 32-bit displacement (020+)
        a.br_cc(CC_E, "op6_disp32")
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "op6_disp_ok")
    a.call("fetch16")
    a.sext16(R_T1, R_V0)
    if cpu040:
        a.br("op6_disp_ok")
        a.label("op6_disp32")
        a.call("fetch32")
        a.mov(R_T1, R_V0)
    a.label("op6_disp_ok")
    a.shri(R_T2, R_INSN, 8)
    a.andi(R_T2, R_T2, 15)             # cond
    a.cmpi(R_T2, 0)
    a.br_cc(CC_NE, "op6_bsr")
    a.add(R_PC, R_T0, R_T1)            # BRA
    a.br("main_loop")
    a.label("op6_bsr")
    a.cmpi(R_T2, 1)
    a.br_cc(CC_NE, "op6_bcc")
    a.mov(R_A0, R_PC)                  # BSR pushes PC AFTER optional disp16!
    a.call("push32")
    a.add(R_PC, R_T0, R_T1)
    a.br("main_loop")
    a.label("op6_bcc")
    a.mov(R_A0, R_T2)
    a.call("eval_cc")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "main_loop")
    a.add(R_PC, R_T0, R_T1)
    a.br("main_loop")

    # =========================================================================
    # OP 7: MOVEQ #imm8, Dn
    # =========================================================================
    a.label("op_7")
    a.sext8(R_T0, R_INSN)
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)
    a.write_d_full(R_T1, R_T0)
    a.mov(R_A0, R_T0)
    a.addi(R_A1, 63, 4)
    a.call("flags_logic")
    a.br("main_loop")

    # =========================================================================
    # OP 8: OR, DIVU, DIVS, SBCD
    # =========================================================================
    a.label("op_8")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 7)              # opmode
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)              # reg Dn
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "op8_div")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_E, "op8_div")
    # SBCD: opmode == 4 and (insn & 0x30) == 0
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "op8_or")
    a.testi(R_INSN, 0x30)
    a.br_cc(CC_NE, "op8_or")
    # SBCD (is_sub = 1)
    a.addi(R_T5, 63, 1)
    a.br("op_bcd_common")

    a.label("op8_div")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.mov(R_A1, R_V0)                  # den16
    a.read_d(R_A0, R_T1)               # num32
    a.addi(R_A2, 63, 0)
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "op8_div_go")
    a.addi(R_A2, 63, 1)
    a.label("op8_div_go")
    a.call("do_div")
    a.cmpi(R_V1, 2)
    a.br_cc(CC_NE, "op8_div_ovf")
    if cpu040:
        a.andl(R_SR, R_SR, 0xFFFE)     # 68040: C cleared on divide-by-zero
    a.addi(R_A0, 63, 5)                # Zero Divide trap (vector 5)
    a.mov(R_A1, R_PC)
    a.call("take_exception")
    a.br("main_loop")
    a.label("op8_div_ovf")
    a.cmpi(R_V1, 1)
    a.br_cc(CC_NE, "op8_div_ok")
    a.andl(R_SR, R_SR, 0xFFF8 if cpu040 else 0xFFF0)  # 68040 keeps N on overflow
    a.ori(R_SR, R_SR, 2)               # V=1, N=Z=C=0 (matches qemu-system-m68k!)
    a.br("main_loop")
    a.label("op8_div_ok")
    a.write_d_full(R_T1, R_V0)
    a.andl(R_A0, R_V0, 0xFFFF)
    a.addi(R_A1, 63, 2)
    a.call("flags_logic")
    a.br("main_loop")

    a.label("op8_or")
    if cpu040:
        # PACK (opmode 5) / UNPK (opmode 6) with (insn & 0x30) == 0
        a.cmpi(R_T0, 5)
        a.br_cc(CC_B, "op8_or_go")
        a.cmpi(R_T0, 6)
        a.br_cc(CC_A, "op8_or_go")
        a.testi(R_INSN, 0x30)
        a.br_cc(CC_E, "op8_packunpk")
        a.label("op8_or_go")
    a.call("decode_sz67")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T2, R_V0)
    a.read_d(R_T3, R_T1)
    a.or_(R_T4, R_T2, R_T3)
    a.cmpi(R_T0, 4)
    a.br_cc(CC_AE, "op8_or_ea")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_T4)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("op8_or_fl")
    a.label("op8_or_ea")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.label("op8_or_fl")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")

    # Shared ABCD (R_T5=0) / SBCD (R_T5=1)
    a.label("op_bcd_common")
    a.andi(R_T2, R_INSN, 7)            # src reg (Ry)
    a.testi(R_INSN, 8)
    a.br_cc(CC_NE, "op_bcd_mem")
    a.read_d(R_A1, R_T2)
    a.read_d(R_A0, R_T1)
    a.mov(R_A2, R_T5)
    a.call("do_bcd")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_V0)
    a.addi(R_A2, 63, 1)
    a.call("write_dn_sz")
    a.br("main_loop")
    a.label("op_bcd_mem")
    # -(Ay), -(Ax) with A7 ±2 rule
    a.addi(R_A0, 63, 4)
    a.mov(R_A1, R_T2)
    a.addi(R_A2, 63, 1)
    a.call("ea_decode")
    a.addi(R_A0, 63, 1)
    a.call("ea_read")
    a.mov(R_T3, R_V0)                  # src
    a.addi(R_A0, 63, 4)
    a.mov(R_A1, R_T1)
    a.addi(R_A2, 63, 1)
    a.call("ea_decode")
    a.addi(R_A0, 63, 1)
    a.call("ea_read")
    a.mov(R_A0, R_V0)                  # dst
    a.mov(R_A1, R_T3)                  # src
    a.mov(R_A2, R_T5)
    a.call("do_bcd")
    a.mov(R_A0, R_V0)
    a.addi(R_A1, 63, 1)
    a.call("ea_write")
    a.br("main_loop")

    # =========================================================================
    # OP 9 (SUB/SUBA/SUBX) and OP D (ADD/ADDA/ADDX) — shared core!
    # =========================================================================
    a.label("op_9")
    a.addi(R_T5, 63, 1)                # is_sub = 1
    a.br("op_addsub_common")
    a.label("op_D")
    a.addi(R_T5, 63, 0)                # is_sub = 0

    a.label("op_addsub_common")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 7)              # opmode
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)              # Rx
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "op_as_a")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_E, "op_as_a")

    # Check ADDX / SUBX: opmode >= 4 and (insn & 0x30) == 0
    a.cmpi(R_T0, 4)
    a.br_cc(CC_B, "op_as_norm")
    a.testi(R_INSN, 0x30)
    a.br_cc(CC_NE, "op_as_norm")

    # ADDX / SUBX
    a.call("decode_sz67")
    a.andi(R_T2, R_INSN, 7)            # Ry
    a.testi(R_INSN, 8)
    a.br_cc(CC_NE, "op_as_xmem")
    a.read_d(R_A0, R_T1)               # dst = Dx
    a.read_d(R_A1, R_T2)               # src = Dy
    a.mov(R_A2, R_OP_SZ)
    a.mov(R_F3, R_T5)
    a.call("flags_addx_subx")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_V0)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("main_loop")
    a.label("op_as_xmem")
    a.addi(R_A0, 63, 4)
    a.mov(R_A1, R_T2)
    a.mov(R_A2, R_OP_SZ)
    a.call("ea_decode")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T3, R_V0)                  # src
    a.addi(R_A0, 63, 4)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.call("ea_decode")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_A0, R_V0)                  # dst
    a.mov(R_A1, R_T3)                  # src
    a.mov(R_A2, R_OP_SZ)
    a.mov(R_F3, R_T5)
    a.call("flags_addx_subx")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")

    # ADDA / SUBA
    a.label("op_as_a")
    a.addi(R_OP_SZ, 63, 2)
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "op_asa_ea")
    a.addi(R_OP_SZ, 63, 4)
    a.label("op_asa_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.cmpi(R_OP_SZ, 2)
    a.br_cc(CC_NE, "op_asa_do")
    a.sext16(R_V0, R_V0)
    a.label("op_asa_do")
    a.read_a(R_T2, R_T1)
    a.cmpi(R_T5, 0)
    a.br_cc(CC_NE, "op_asa_sub")
    a.add(R_T2, R_T2, R_V0)
    a.write_a(R_T1, R_T2)
    a.br("main_loop")
    a.label("op_asa_sub")
    a.sub(R_T2, R_T2, R_V0)
    a.write_a(R_T1, R_T2)
    a.br("main_loop")

    # Normal ADD / SUB
    a.label("op_as_norm")
    a.call("decode_sz67")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T2, R_V0)                  # ea val
    a.read_d(R_T3, R_T1)               # Dn val
    a.cmpi(R_T0, 4)
    a.br_cc(CC_AE, "op_as_to_ea")
    # <ea> op Dn -> Dn
    a.mov(R_A0, R_T3)                  # dst = Dn
    a.mov(R_A1, R_T2)                  # src = ea
    a.mov(R_A2, R_OP_SZ)
    a.cmpi(R_T5, 0)
    a.br_cc(CC_NE, "op_as_sub_dn")
    a.call("flags_add")
    a.br("op_as_wb_dn")
    a.label("op_as_sub_dn")
    a.call("flags_sub")
    a.label("op_as_wb_dn")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_V0)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("main_loop")
    a.label("op_as_to_ea")
    # Dn op <ea> -> <ea>
    a.mov(R_A0, R_T2)                  # dst = ea
    a.mov(R_A1, R_T3)                  # src = Dn
    a.mov(R_A2, R_OP_SZ)
    a.cmpi(R_T5, 0)
    a.br_cc(CC_NE, "op_as_sub_ea")
    a.call("flags_add")
    a.br("op_as_wb_ea")
    a.label("op_as_sub_ea")
    a.call("flags_sub")
    a.label("op_as_wb_ea")
    a.mov(R_A0, R_V0)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.br("main_loop")

    # =========================================================================
    # OP A: Line-A Trap (Macintosh Toolbox!)
    # =========================================================================
    a.label("op_A")
    a.addi(R_A0, 63, 10)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")

    # =========================================================================
    # OP B: CMP, CMPA, CMPM, EOR
    # =========================================================================
    a.label("op_B")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 7)              # opmode
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)              # Rx
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "opB_cmpa")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_E, "opB_cmpa")
    a.cmpi(R_T0, 4)
    a.br_cc(CC_B, "opB_cmp")

    # opmode 4,5,6: CMPM if mode == 1 else EOR
    a.shri(R_T2, R_INSN, 3)
    a.andi(R_T2, R_T2, 7)
    a.cmpi(R_T2, 1)
    a.br_cc(CC_E, "opB_cmpm")
    # EOR Dn, <ea>
    a.call("decode_sz67")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.read_d(R_T3, R_T1)
    a.xor(R_T4, R_V0, R_T3)
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")

    # CMPM (Ay)+, (Ax)+
    a.label("opB_cmpm")
    a.call("decode_sz67")
    a.andi(R_T2, R_INSN, 7)            # Ay
    a.addi(R_A0, 63, 3)
    a.mov(R_A1, R_T2)
    a.mov(R_A2, R_OP_SZ)
    a.call("ea_decode")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T3, R_V0)                  # src
    a.addi(R_A0, 63, 3)
    a.mov(R_A1, R_T1)
    a.mov(R_A2, R_OP_SZ)
    a.call("ea_decode")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_A0, R_V0)                  # dst
    a.mov(R_A1, R_T3)                  # src
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_cmp")
    a.br("main_loop")

    # CMP <ea>, Dn
    a.label("opB_cmp")
    a.call("decode_sz67")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_A1, R_V0)                  # src
    a.read_d(R_A0, R_T1)               # dst = Dn
    a.mov(R_A2, R_OP_SZ)
    a.call("flags_cmp")
    a.br("main_loop")

    # CMPA <ea>, An
    a.label("opB_cmpa")
    a.addi(R_OP_SZ, 63, 2)
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "opB_cmpa_ea")
    a.addi(R_OP_SZ, 63, 4)
    a.label("opB_cmpa_ea")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.cmpi(R_OP_SZ, 2)
    a.br_cc(CC_NE, "opB_cmpa_go")
    a.sext16(R_V0, R_V0)
    a.label("opB_cmpa_go")
    a.mov(R_A1, R_V0)
    a.read_a(R_A0, R_T1)
    a.addi(R_A2, 63, 4)
    a.call("flags_cmp")
    a.br("main_loop")

    # =========================================================================
    # OP C: AND, MULU, MULS, ABCD, EXG
    # =========================================================================
    a.label("op_C")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 7)              # opmode
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)              # Rx
    a.cmpi(R_T0, 3)
    a.br_cc(CC_E, "opC_mul")
    a.cmpi(R_T0, 7)
    a.br_cc(CC_E, "opC_mul")
    # ABCD: opmode == 4 and (insn & 0x30) == 0
    a.cmpi(R_T0, 4)
    a.br_cc(CC_NE, "opC_exg_chk")
    a.testi(R_INSN, 0x30)
    a.br_cc(CC_NE, "opC_exg_chk")
    a.addi(R_T5, 63, 0)                # is_sub = 0 (ABCD)
    a.br("op_bcd_common")

    # EXG: op5 = (insn >> 3) & 0x1F in {0x08 (Dx<->Dy), 0x09 (Ax<->Ay), 0x11 (Dx<->Ay)} when bit 8 == 1
    a.label("opC_exg_chk")
    a.testl(R_INSN, 0x0100)
    a.br_cc(CC_E, "opC_and")
    a.shri(R_T2, R_INSN, 3)
    a.andi(R_T2, R_T2, 0x1F)
    a.andi(R_T3, R_INSN, 7)            # Ry
    a.cmpi(R_T2, 0x08)
    a.br_cc(CC_NE, "opC_exg_aa")
    a.read_d(R_T4, R_T1)
    a.read_d(R_T5, R_T3)
    a.write_d_full(R_T1, R_T5)
    a.write_d_full(R_T3, R_T4)
    a.br("main_loop")
    a.label("opC_exg_aa")
    a.cmpi(R_T2, 0x09)
    a.br_cc(CC_NE, "opC_exg_da")
    a.read_a(R_T4, R_T1)
    a.read_a(R_T5, R_T3)
    a.write_a(R_T1, R_T5)
    a.write_a(R_T3, R_T4)
    a.br("main_loop")
    a.label("opC_exg_da")
    a.cmpi(R_T2, 0x11)
    a.br_cc(CC_NE, "opC_and")
    a.read_d(R_T4, R_T1)
    a.read_a(R_T5, R_T3)
    a.write_d_full(R_T1, R_T5)
    a.write_a(R_T3, R_T4)
    a.br("main_loop")

    # MULU / MULS
    a.label("opC_mul")
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.mov(R_A1, R_V0)
    a.read_d(R_A0, R_T1)
    a.addi(R_A2, 63, 0)
    a.cmpi(R_T0, 7)
    a.br_cc(CC_NE, "opC_mul_go")
    a.addi(R_A2, 63, 1)
    a.label("opC_mul_go")
    a.call("do_mul16")
    a.write_d_full(R_T1, R_V0)
    a.mov(R_A0, R_V0)
    a.addi(R_A1, 63, 4)
    a.call("flags_logic")
    a.br("main_loop")

    # AND
    a.label("opC_and")
    a.call("decode_sz67")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_decode_low")
    a.mov(R_A0, R_OP_SZ)
    a.call("ea_read")
    a.mov(R_T2, R_V0)
    a.read_d(R_T3, R_T1)
    a.and_(R_T4, R_T2, R_T3)
    a.cmpi(R_T0, 4)
    a.br_cc(CC_AE, "opC_and_ea")
    a.mov(R_A0, R_T1)
    a.mov(R_A1, R_T4)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("opC_and_fl")
    a.label("opC_and_ea")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("ea_write")
    a.label("opC_and_fl")
    a.mov(R_A0, R_T4)
    a.mov(R_A1, R_OP_SZ)
    a.call("flags_logic")
    a.br("main_loop")

    # =========================================================================
    # OP E: Shifts & Rotates (memory 1-bit word and register imm/Dn)
    # =========================================================================
    a.label("op_E")
    a.shri(R_T0, R_INSN, 6)
    a.andi(R_T0, R_T0, 3)
    a.cmpi(R_T0, 3)
    a.br_cc(CC_NE, "opE_reg")
    if cpu040:
        a.testl(R_INSN, 0x0800)        # 1110 1ttt 11 <ea>: bitfield instructions
        a.br_cc(CC_NE, "opE_bitfield")
    # Memory shift/rotate by 1 (16-bit word)
    a.addi(R_A0, 63, 2)
    a.call("ea_decode_low")
    a.addi(R_A0, 63, 2)
    a.call("ea_read")
    a.mov(R_A0, R_V0)
    a.addi(R_A1, 63, 1)                # count = 1
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 3)              # kind
    a.shli(R_A2, R_T1, 4)
    a.shri(R_T2, R_INSN, 8)
    a.andi(R_T2, R_T2, 1)              # dir
    a.shli(R_T2, R_T2, 3)
    a.or_(R_A2, R_A2, R_T2)
    a.ori(R_A2, R_A2, 2)               # size = 2
    a.call("do_shift")
    a.mov(R_A0, R_V0)
    a.addi(R_A1, 63, 2)
    a.call("ea_write")
    a.br("main_loop")

    # Register shift/rotate
    a.label("opE_reg")
    a.call("decode_sz67")
    a.shri(R_T1, R_INSN, 9)
    a.andi(R_T1, R_T1, 7)              # count imm or reg Rx
    a.testi(R_INSN, 0x20)
    a.br_cc(CC_NE, "opE_cnt_reg")
    a.mov(R_A1, R_T1)
    a.cmpi(R_A1, 0)
    a.br_cc(CC_NE, "opE_cnt_ok")
    a.addi(R_A1, 63, 8)
    a.br("opE_cnt_ok")
    a.label("opE_cnt_reg")
    a.read_d(R_A1, R_T1)
    a.andi(R_A1, R_A1, 63)
    a.label("opE_cnt_ok")
    a.andi(R_T2, R_INSN, 7)            # dst Dn (Ry)
    a.read_d(R_A0, R_T2)
    a.shri(R_T3, R_INSN, 3)
    a.andi(R_T3, R_T3, 3)              # kind
    a.shli(R_A2, R_T3, 4)
    a.shri(R_T4, R_INSN, 8)
    a.andi(R_T4, R_T4, 1)              # dir
    a.shli(R_T4, R_T4, 3)
    a.or_(R_A2, R_A2, R_T4)
    a.or_(R_A2, R_A2, R_OP_SZ)
    a.call("do_shift")
    a.mov(R_A0, R_T2)
    a.mov(R_A1, R_V0)
    a.mov(R_A2, R_OP_SZ)
    a.call("write_dn_sz")
    a.br("main_loop")

    # =========================================================================
    # OP F: Line-F Trap (68040 build: FPU/MMU/cache/MOVE16 handlers in m68k040_stage2)
    # =========================================================================
    if cpu040:
        return
    a.label("op_F")
    a.emit_com1_lit_str("M68K:LF PC=")
    a.ld_st(R_A0, OFF_FAULT_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" OP=")
    a.mov(R_A0, R_INSN)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.addi(R_A0, 63, 11)
    _ld_fault_pc(a, R_A1)
    a.call("take_exception")
    a.br("main_loop")


def emit_stage2_entry_and_loop(
    a: M68kStage2Asm,
    *,
    has_jit: bool = False,
) -> None:
    """Emit Stage-2 entry (`0x00400000`), config loader, Mac/flat init, and main interpreter loop."""
    a.label("stage2_entry")
    # Initialize native TM5800 CMS stack & permanent base registers
    a.movl(R_SP, STAGE2_STACK_TOP)
    a.movl(R_STATE, STAGE2_STATE_BASE)
    a.movl(R_RAM, MAC_GUEST_RAM_BASE)
    a.movl(R_ROM, MAC_GUEST_ROM_BASE)
    a.addi(R_RET_LO, 63, 0)
    a.addi(R_IRQ, 63, 0)
    a.addi(R_JIT_EN, 63, 0)

    # Zero CMS state region (0x00440000..0x004404FF = 320 words)
    a.mov(R_T0, R_STATE)
    a.movl(R_T1, 320)
    a.addi(R_T2, 63, 0)
    a.label("init_zero_st")
    a.st32_cms(R_T0, R_T2)
    a.addi(R_T0, R_T0, 4)
    a.addi(R_T1, R_T1, -1)
    a.cmpi(R_T1, 0)
    a.br_cc(CC_NE, "init_zero_st")

    # Read 64-byte boot config struct from MAC_CONFIG_GUEST_ADDR BEFORE any COM1/VGA output!
    a.movl(R_T0, MAC_CONFIG_GUEST_ADDR)
    a.ld32_phys(R_T1, R_T0)            # +0x00 magic
    a.cmpl(R_T1, MAC_CONFIG_MAGIC)
    a.br_cc(CC_E, "cfg_ok")
    a.addi(R_V0, 63, CFG_FLAG_VGA_TEXT_LOG)
    a.st_st(OFF_CFG_FLAGS, R_V0)
    a.emit_com1_lit_str("M68K:BADCFG\r\n")
    a.addi(R_A0, 63, 2)
    a.call("qemu_exit")

    a.label("cfg_ok")
    a.addi(R_TMP, R_T0, 0x04)
    a.ld32_phys(R_MODE, R_TMP)         # mode (0=flat, 1=Mac Plus)
    a.addi(R_TMP, R_T0, 0x08)
    a.ld32_phys(R_T2, R_TMP)           # flags
    a.st_st(OFF_CFG_FLAGS, R_T2)
    a.emit_com1_lit_str("M68K:S2\r\n")
    a.addi(R_TMP, R_T0, 0x0C)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_MAX_INSNS, R_V0)
    a.addi(R_TMP, R_T0, 0x10)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_VBL_EVERY, R_V0)
    a.mov(R_TICK, R_V0)
    a.addi(R_TMP, R_T0, 0x14)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_DISK_MODE, R_V0)
    a.addi(R_TMP, R_T0, 0x18)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_DISK_BASE, R_V0)
    a.addi(R_TMP, R_T0, 0x1C)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_DISK_BLOCKS, R_V0)
    a.addi(R_TMP, R_T0, 0x20)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_FB_WIDTH, R_V0)
    a.shri(R_V1, R_V0, 3)
    a.st_st(OFF_FB_ROWBYTES, R_V1)
    a.addi(R_TMP, R_T0, 0x24)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_FB_HEIGHT, R_V0)
    a.addi(R_TMP, R_T0, 0x28)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_FB_MAC_ADDR, R_V0)
    a.addi(R_TMP, R_T0, 0x2C)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_VGA_MODE, R_V0)
    a.addi(R_TMP, R_T0, 0x30)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_FB_PHYS, R_V0)
    a.addi(R_TMP, R_T0, 0x34)
    a.ld32_phys(R_V0, R_TMP)
    a.st_st(OFF_FB_STRIDE, R_V0)
    a.addi(R_TMP, R_T0, 0x38)
    a.ld32_phys(R_T3, R_TMP)           # init_pc override
    a.addi(R_TMP, R_T0, 0x3C)
    a.ld32_phys(R_T4, R_TMP)           # init_sp override

    # Optional JIT init (Milestone 5)
    if has_jit:
        a.testi(R_T2, CFG_FLAG_ENABLE_JIT)
        a.br_cc(CC_E, "init_mode")
        a.addi(R_JIT_EN, 63, 1)
        a.call("jit_init")

    a.label("init_mode")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "init_flat")

    # --- Macintosh Plus Hardware Initialization ---
    a.addi(R_OVL, 63, 1)               # OVERLAY = 1 (ROM at 0x000000)
    # Disk mode 4 (D: drive extent-confined file): verify checksummed extent table @ 0x0001F000;
    # fall back cleanly to embedded in-DRAM disk (mode 1) if D: file wasn't found/validated!
    a.ld_st(R_V0, OFF_DISK_MODE)
    a.cmpi(R_V0, 4)
    a.br_cc(CC_NE, "init_mac_via")
    a.call("extent_verify_table")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "init_d_fallback")
    a.st_st(OFF_DISK_BLOCKS, R_V0)
    a.br("init_mac_via")
    a.label("init_d_fallback")
    a.ld_st(R_V1, OFF_DISK_BASE)
    a.addi(R_V0, 63, 0)
    a.cmpi(R_V1, 0)
    a.br_cc(CC_E, "init_d_fb_set")
    a.addi(R_V0, 63, 1)
    a.label("init_d_fb_set")
    a.st_st(OFF_DISK_MODE, R_V0)

    a.label("init_mac_via")
    a.addi(R_V0, 63, 0x10)
    a.st_st(OFF_VIA_ORA, R_V0)
    a.movl(R_V0, 0x80)                 # sound disabled at reset (VIA_ORB bit 7 = 1)
    a.st_st(OFF_VIA_ORB, R_V0)
    a.addi(R_V0, 63, 0x08)             # mouse button UP (bit 3 = 1)
    a.st_st(OFF_VIA_IN_B, R_V0)
    a.movl(R_V0, 0xA0000000)
    a.st_st(OFF_RTC_SECS, R_V0)
    a.addi(R_V0, 63, 1)
    a.st_st(OFF_LOG_NEXT, R_V0)

    # Default PRAM (matches MacPlusVIA in mac_plus.py)
    pram_defaults = (
        0xA8, 0x00, 0x00, 0x00, 0xCC, 0x0A, 0xCC, 0x0A,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x63, 0x00,
        0x03, 0x88, 0x00, 0x4C,
    )
    for idx, val in enumerate(pram_defaults):
        a.movl(R_V0, val)
        a.st_st(OFF_PRAM + idx * 4, R_V0)

    # Center initial PS/2 mouse cursor & populate 128-byte PS/2 Set-1 -> Mac Plus keycode table
    a.ld_st(R_V0, OFF_FB_WIDTH)
    a.shri(R_V0, R_V0, 1)
    a.st_st(OFF_MOUSE_X, R_V0)
    a.ld_st(R_V0, OFF_FB_HEIGHT)
    a.shri(R_V0, R_V0, 1)
    a.st_st(OFF_MOUSE_Y, R_V0)
    for idx, word in enumerate(build_ps2_kbd_map_words()):
        if word != 0:
            a.movl(R_V0, word)
            a.st_st(OFF_KBD_MAP + idx * 4, R_V0)

    # Initialize TM5800 HW TSC or 8254 PIT ch0 if real-time 60 Hz VBL pacing requested
    a.testi(R_T2, CFG_FLAG_HW_TSC)
    a.br_cc(CC_E, "init_pit_chk")
    a.emit_rd_hw_time(R_V0, R_V1, R_V2)
    a.st_st(OFF_TSC_LAST, R_V0)
    a.br("init_warm_chk")
    a.label("init_pit_chk")
    a.testi(R_T2, CFG_FLAG_REALTIME_VBL)
    a.br_cc(CC_E, "init_warm_chk")
    a.call("pit_init")

    a.label("init_warm_chk")
    # Optional WarmStart (RAM[0x02AE] = 0x00400000 big-endian) to skip 13M-insn mod-3 test
    a.testi(R_T2, CFG_FLAG_WARMSTART)
    a.br_cc(CC_E, "init_vectors")
    a.addl(R_TMP, R_RAM, 0x02AE)
    a.movl(R_V0, 0x00004000)           # 0x00400000 big-endian -> bytes 00 40 00 00 -> u16 0x4000, 0x0000
    a.movl(R_V1, 0x4000)
    a.st16_guest(R_TMP, R_V1)
    a.addi(R_TMP, R_TMP, 2)
    a.addi(R_V1, 63, 0)
    a.st16_guest(R_TMP, R_V1)
    a.br("init_vectors")

    a.label("init_flat")
    a.addi(R_OVL, 63, 0)
    a.testi(R_T2, CFG_FLAG_HW_TSC)
    a.br_cc(CC_NE, "init_vectors")
    a.testi(R_T2, CFG_FLAG_REALTIME_VBL)
    a.br_cc(CC_E, "init_vectors")
    a.call("pit_init")

    a.label("init_vectors")
    a.movl(R_SR, 0x2700)               # Supervisor mode, IPL = 7
    # Load initial SSP (override or mem_r32(0))
    a.cmpi(R_T4, 0)
    a.br_cc(CC_NE, "init_sp_set")
    a.addi(R_A0, 63, 0)
    a.call("mem_r32")
    a.mov(R_T4, R_V0)
    a.label("init_sp_set")
    a.st_st(OFF_A0 + 28, R_T4)
    # Load initial PC (override or mem_r32(4))
    a.cmpi(R_T3, 0)
    a.br_cc(CC_NE, "init_pc_set")
    a.addi(R_A0, 63, 4)
    a.call("mem_r32")
    a.mov(R_T3, R_V0)
    a.label("init_pc_set")
    a.mov(R_PC, R_T3)

    a.emit_com1_lit_str("M68K:GO PC=")
    a.mov(R_A0, R_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" SP=")
    a.ld_st(R_A0, OFF_A0 + 28)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")

    # =========================================================================
    # Main 68000 Execution Loop
    # =========================================================================
    a.label("main_loop")
    # Check max_insns limit (if non-zero)
    a.ld_st(R_V0, OFF_MAX_INSNS)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ml_irq_chk")
    a.cmp(R_RET_LO, R_V0)
    a.br_cc(CC_AE, "done_report")

    # Deliver pending VIA level-1 IRQ if IPL < 1
    a.label("ml_irq_chk")
    a.cmpi(R_IRQ, 0)
    a.br_cc(CC_E, "ml_halt_chk")
    a.shri(R_V0, R_SR, 8)
    a.andi(R_V0, R_V0, 7)
    a.cmpi(R_V0, 1)
    a.br_cc(CC_AE, "ml_halt_chk")
    a.addi(R_A0, 63, 1)
    a.call("deliver_irq")

    # If halted (STOP in Mac mode), jump straight to next VBL tick!
    a.label("ml_halt_chk")
    a.ld_st(R_V0, OFF_HALTED)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "ml_tick")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "flat_stop_report")
    a.call("vbl_tick")
    a.br("main_loop")

    # Periodic VBL tick in Mac Plus mode
    a.label("ml_tick")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "ml_step")
    a.addi(R_TICK, R_TICK, -1)
    a.cmpi(R_TICK, 0)
    a.br_cc(CC_G, "ml_step")
    a.call("vbl_tick")

    # Optional JIT dispatch hook (Milestone 5)
    a.label("ml_step")
    if has_jit:
        a.cmpi(R_JIT_EN, 0)
        a.br_cc(CC_E, "ml_interp_step")
        a.br("jit_dispatch")

    a.label("ml_interp_step")
    a.st_st(OFF_FAULT_PC, R_PC)
    a.addi(R_RET_LO, R_RET_LO, 1)
    a.call("fetch16")
    a.mov(R_INSN, R_V0)

    # 16-way nibble dispatch on (R_INSN >> 12)
    a.shri(R_V0, R_INSN, 12)
    a.cmpi(R_V0, 8)
    a.br_cc(CC_AE, "disp_hi")
    # 0..7
    a.cmpi(R_V0, 4)
    a.br_cc(CC_AE, "disp_47")
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "op_0")
    a.cmpi(R_V0, 1)
    a.br_cc(CC_E, "op_1")
    a.cmpi(R_V0, 2)
    a.br_cc(CC_E, "op_2")
    a.br("op_3")
    a.label("disp_47")
    a.cmpi(R_V0, 4)
    a.br_cc(CC_E, "op_4")
    a.cmpi(R_V0, 5)
    a.br_cc(CC_E, "op_5")
    a.cmpi(R_V0, 6)
    a.br_cc(CC_E, "op_6")
    a.br("op_7")

    a.label("disp_hi")
    # 8..F
    a.cmpi(R_V0, 12)
    a.br_cc(CC_AE, "disp_cf")
    a.cmpi(R_V0, 8)
    a.br_cc(CC_E, "op_8")
    a.cmpi(R_V0, 9)
    a.br_cc(CC_E, "op_9")
    a.cmpi(R_V0, 10)
    a.br_cc(CC_E, "op_A")
    a.br("op_B")
    a.label("disp_cf")
    a.cmpi(R_V0, 12)
    a.br_cc(CC_E, "op_C")
    a.cmpi(R_V0, 13)
    a.br_cc(CC_E, "op_D")
    a.cmpi(R_V0, 14)
    a.br_cc(CC_E, "op_E")
    a.br("op_F")

    # =========================================================================
    # Clean Termination / Reporting (Flat STOP & Max-Insns DONE)
    # =========================================================================
    a.label("flat_stop_report")
    a.emit_com1_lit_str("M68K:STOP PC=")
    a.br("report_common")

    a.label("done_report")
    a.cmpi(R_MODE, 0)
    a.br_cc(CC_E, "done_no_blit")
    a.call("mac_fb_blit")
    a.label("done_no_blit")
    a.emit_com1_lit_str("M68K:DONE PC=")

    a.label("report_common")
    a.mov(R_A0, R_PC)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" SR=")
    a.mov(R_A0, R_SR)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" D0=")
    a.ld_st(R_A0, OFF_D0)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" D1=")
    a.ld_st(R_A0, OFF_D0 + 4)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" D2=")
    a.ld_st(R_A0, OFF_D0 + 8)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" D3=")
    a.ld_st(R_A0, OFF_D0 + 12)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" A7=")
    a.ld_st(R_A0, OFF_A0 + 28)
    a.call("com1_hex32")
    a.emit_com1_lit_str(" RET=")
    a.mov(R_A0, R_RET_LO)
    a.call("com1_hex32")
    a.emit_com1_lit_str("\r\n")
    a.addi(R_A0, 63, 0)
    a.call("qemu_exit")


def build_m68k_stage2_binary(
    *,
    emit_jit_fn: Callable[[M68kStage2Asm], None] | None = None,
    cpu040: bool = False,
    platform_emit: Callable[[M68kStage2Asm], None] | None = None,
) -> tuple[bytes, dict[str, int]]:
    """Assemble the complete Stage-2 native TM5800 68000 / Mac Plus binary at `0x00400000`.

    `cpu040=True` builds the 68040 interpreter core instead (see `m68k040_stage2`): the
    platform (`platform_emit(a)`) supplies phys_r*/phys_w*/phys_map_page/platform_init/
    platform_poll; without it the flat-mode platform stubs are used. The 68000 build
    (cpu040=False) ignores `platform_emit` and is byte-identical to the pre-040 binary."""
    if cpu040:
        assert emit_jit_fn is None, "the 68040 core is interpreter-only"
        from m68k040_stage2 import build_m68k040_binary

        return build_m68k040_binary(platform_emit=platform_emit)
    a = M68kStage2Asm()
    emit_stage2_entry_and_loop(a, has_jit=emit_jit_fn is not None)
    emit_m68k_opcodes(a)
    emit_m68k_core_helpers(a)
    emit_io_helpers(a)
    emit_mac_bus_and_via(a)
    if emit_jit_fn is not None:
        emit_jit_fn(a)
    raw, syms = a.finalize(STAGE2_CODE_BASE)
    assert syms["stage2_entry"] == STAGE2_CODE_BASE
    assert STAGE2_CODE_BASE + len(raw) < STAGE2_STACK_TOP - 0x4000, (
        f"Stage-2 binary too large ({len(raw)} bytes) — collides with stack!"
    )
    return raw, syms


if __name__ == "__main__":
    raw, syms = build_m68k_stage2_binary()
    print(f"m68k_stage2_cms.py assembled: {len(raw):,} bytes ({len(syms)} symbols)")
    print(f"  stage2_entry = 0x{syms['stage2_entry']:08X}")
    print(f"  main_loop    = 0x{syms['main_loop']:08X}")
    print(f"  end          = 0x{STAGE2_CODE_BASE + len(raw):08X}")
