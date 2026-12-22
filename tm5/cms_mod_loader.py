#!/usr/bin/env python3
"""Build a Stage-1 Modded Sony VAIO PCG-C1MSX CMS ("CMS Mod Loader").

Hooks the stock Sony VAIO CMS 4.3.0#7 RDMSR (0xa74e0) and WRMSR (0xa6c20)
dispatchers with two single-word branch patches pointing into a Stage-1 native
TM5 VLIW loader placed inside the unused GC_VERIFY debug string region
(0x17af00..0x17b8c0), preserving the exact 1,165,345-byte decompressed payload
size and all cms_flash_plan.py sector-isolation invariants (only normal-CMS
sectors 0x0c..0x13 change; recovery, boot, OEM tables, and BIOS remain
byte-identical).

Stage-1 ABI (ring-0 x86 MSRs):
  RDMSR 0x8086C0DE -> EAX = 0x544D354D ("TM5M"), EDX = 0x00010000 (v1.0)
  WRMSR 0x8086C0DF (EAX = guest_phys_addr of 64-byte "CMS2" descriptor):
    +0x00: magic         = 0x32534D43 ("CMS2")
    +0x04: flags         = bit 0: call & return EAX:EDX; bit 1: takeover
    +0x08: dest_cms_addr = 32-byte aligned target in [0x00300000, 0x00EF0000)
    +0x0c: byte_len      = 8-byte aligned payload length in (0, 0x00100000]
    +0x10: entry_offset  = 8-byte aligned offset < byte_len
    +0x14: checksum      = 32-bit little-endian additive word sum of payload
    +0x18: arg0          = passed to Stage-2 in native r40
    +0x1c: arg1          = passed to Stage-2 in native r41
    +0x20..+0x3f: reserved (zero)
    +0x40..: Stage-2 native TM5 VLIW payload bytes
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

from cms_flash_inspect import (
    BANK_BYTES,
    MAGIC,
    NORMAL_START,
    decompress_envelope,
    sha256,
    u32,
)
from cms_flash_plan import (
    EXPECTED_BIOS_SHA256,
    EXPECTED_NORMAL_PAYLOAD_SHA256,
    EXPECTED_NORMAL_SHA256,
    FULL_FLASH_BYTES,
    NORMAL_SECTORS,
    NORMAL_SLOT_BYTES,
    NORMAL_SLOT_END,
    build_plan,
    candidate_slot,
    read_exact,
    sector_manifest,
    summarize_protected,
)

# Stock Sony VAIO PCG-C1MSX CMS 4.3.0#7 addresses
CMS_LOAD_BASE = 0x0008E000
CMS_PAYLOAD_BYTES = 0x0011C821  # 1,165,345 bytes

# Exact stock hook points in RDMSR (0xa74e0) and WRMSR (0xa6c20)
RDMSR_HOOK_PC = 0x000A7500      # br.ne 0xa7530 (raw: aa014ea6 74b00000)
RDMSR_STOCK_NEXT = 0x000A7530   # stock non-TSC RDMSR dispatch
RDMSR_STOCK_RET = 0x000A7510    # stock RDMSR return epilogue (restores link/r25/r47)
RDMSR_STOCK_WORDS = (0xAA014EA6, 0x74B00000)

WRMSR_HOOK_PC = 0x000A6C48      # br.ne 0xa6c98 (raw: aa014d93 74b00000)
WRMSR_STOCK_NEXT = 0x000A6C98   # stock non-TSC WRMSR dispatch
WRMSR_STOCK_RET = 0x000A6E08    # stock WRMSR return epilogue (restores link/r25/r47)
WRMSR_STOCK_WORDS = (0xAA014D93, 0x74B00000)

# Safe free code space inside decompressed CMS payload:
# 0x17aefc..0x17b8c4 holds contiguous "GC_VERIFY ERROR: ..." debug printf format
# strings referenced only by the dead GC_VERIFY checker (0xf0cc8..0xf3600).
STAGE1_CODE_BASE = 0x0017AF00
STAGE1_CODE_LIMIT = 0x0017B8C0  # 2,496 bytes (312 8-byte bundles)

# Stage-1 Mod Loader ABI constants
MSR_STAGE1_ID = 0x8086C0DE
STAGE1_MAGIC_EAX = 0x544D354D   # "TM5M"
STAGE1_VERSION_EDX = 0x00010000 # v1.0

MSR_STAGE1_LOAD = 0x8086C0DF
STAGE2_MAGIC = 0x32534D43       # "CMS2"
STAGE2_HEADER_BYTES = 0x40
STAGE2_FLAG_CALL = 0x00000001
STAGE2_FLAG_TAKEOVER = 0x00000002

# Validated CMS RAM destination window (inside CMS translation pool, below OEM at 0xeff000)
STAGE2_CMS_MIN = 0x00300000
STAGE2_CMS_MAX = 0x00EF0000
STAGE2_MAX_BYTES = 0x00100000   # 1 MiB max Stage-2 image
GUEST_PHYS_MAX = 0x07000000     # VAIO TOM = 112 MiB
GUEST_DESC_MAX = 0x06F00000

# Stage-1 WRMSR error return codes in EAX (with diagnostic detail in EDX)
ERR_BAD_GPA = 0xBAD00001
ERR_BAD_MAGIC = 0xBAD00002
ERR_BAD_DEST = 0xBAD00003
ERR_BAD_LEN = 0xBAD00004
ERR_BAD_ENTRY = 0xBAD00005
ERR_BAD_CHECKSUM = 0xBAD00006
ERR_BAD_FLAGS = 0xBAD00007

VERSION_OFFSET = 0x30
HEADER_BYTES = 0x70
DEFAULT_VERSION = "20020207 23:55 dross mod1 4.3.0#7"
DEFAULT_EVIDENCE_DIR = Path(
    os.environ.get("VAIO_CMS_EVIDENCE", str(Path(__file__).resolve().parents[1] / "evidence"))
)

# TM5 VLIW constants & condition codes
TM5_NOP = 0x14B00000
MASK32 = 0xFFFFFFFF

CC_B = 2    # unsigned <
CC_AE = 3   # unsigned >=
CC_E = 4    # ==
CC_NE = 5   # !=
CC_BE = 6   # unsigned <=
CC_A = 7    # unsigned >


class ModLoaderError(ValueError):
    pass


def _rr(op: int, d: int, x: int, y: int) -> int:
    return (op << 20) | ((d & 63) << 14) | ((x & 63) << 8) | ((y & 63) << 2) | 3


def _imm(op: int, d: int, x: int, n: int) -> int:
    return (op << 20) | ((d & 63) << 14) | ((x & 63) << 8) | (n & 0xFF)


class TM5Asm:
    """Minimal 8-byte bundle assembler for native TM5800 VLIW code."""

    def __init__(self, *, commit_default: bool = True, lsu_delay: int = 0, load_delay: int = 0, st_cms_delay: int = 0):
        self.code = bytearray()
        self.commit_default = commit_default
        self.lsu_delay = lsu_delay
        self.load_delay = load_delay
        self.st_cms_delay = st_cms_delay
        self._recent_writes: list[int | None] = []
        self._recent_loads: list[int | None] = []
        self._recent_cms_stores: list[bool] = []
        # Hardware FPU pipeline hazard state (CMS 4.3.0#7 empirical latencies)
        self._fp_cycle: int = 0
        self._w_fpu_ready: list[int] = [0] * 32
        self._w_fst_ready: list[int] = [0] * 32
        self._fpcr_ready: int = 0
        self._fcom_br_ready: int = 0
        self._fpsr_st_ready: int = 0
        self._labels: dict[str, int] = {}
        self._patches: list[tuple[int, int, str]] = []

    def _record_write(self, reg: int | None, *, is_load: bool = False, is_cms_store: bool = False) -> None:
        if reg in (62, 63):
            reg = None
        self._recent_writes.append(reg)
        self._recent_loads.append(reg if is_load else None)
        self._recent_cms_stores.append(is_cms_store)
        self._fp_cycle += 1
        if len(self._recent_writes) > 8:
            del self._recent_writes[:-8]
            del self._recent_loads[:-8]
            del self._recent_cms_stores[:-8]

    def _wait_fp_until(self, target_cyc: int, *, commit: bool | None = None) -> None:
        if self.load_delay <= 0:
            return
        while self._fp_cycle < target_cyc:
            self.nop(commit=commit)

    def _wait_loads(self, regs: list[int], *, commit: bool | None = None) -> None:
        if self.load_delay <= 0:
            return
        while any(r != 63 and r in self._recent_loads[-self.load_delay:] for r in regs):
            self.nop(commit=commit)

    def _cbit(self, commit: bool | None) -> int:
        c = self.commit_default if commit is None else commit
        return 0x80000000 if c else 0

    def here(self) -> int:
        return len(self.code)

    def label(self, name: str) -> None:
        if name in self._labels:
            raise ModLoaderError(f"duplicate label: {name}")
        self._labels[name] = len(self.code)

    # --- ALU0 (form=2) ---

    def alu0(self, atom: int, *, commit: bool | None = None) -> None:
        op = (atom >> 20) & 0x1FF
        if op != 0x14B and self.load_delay > 0:
            x = (atom >> 8) & 63
            used = [x]
            if (op & 3) == 0:  # register-register op (add, sub, xor, mov, and, or, cmp, sll, srl, ...)
                used.append((atom >> 2) & 63)
            self._wait_loads(used, commit=commit)
        self.code.extend(struct.pack("<II", TM5_NOP, self._cbit(commit) | 0x40000000 | atom))
        self._record_write(None if op == 0x14B else ((atom >> 14) & 63))

    def alu0_lit(self, atom: int, literal: int, *, commit: bool | None = None) -> None:
        op = (atom >> 20) & 0x1FF
        if op != 0x14B and self.load_delay > 0:
            self._wait_loads([(atom >> 8) & 63], commit=commit)
        self.code.extend(
            struct.pack("<II", literal & MASK32, self._cbit(commit) | 0x40000000 | atom)
        )
        self._record_write(None if op == 0x14B else ((atom >> 14) & 63))

    def alu1(self, slot1_word: int, *, commit: bool | None = None) -> None:
        w = slot1_word & MASK32
        top3 = (w >> 29) & 7
        op = (w >> 20) & 0x1FF
        if self.load_delay > 0:
            if (w & 0xFFFFFF03) == 0x46803A03:  # mtlr y
                self._wait_loads([(w >> 2) & 63], commit=commit)
            elif top3 == 0 and op != 0x14B:     # ALU1 integer / shift / shladd atom
                used = [(w >> 8) & 63]
                if (op & 3) == 0:
                    used.append((w >> 2) & 63)
                self._wait_loads(used, commit=commit)
        self.code.extend(
            struct.pack("<II", w, self._cbit(commit) | 0x40000000 | TM5_NOP)
        )
        if (w & 0xFFF00000) in (0x46000000, 0x4E000000):
            self._record_write((w >> 14) & 63)
        elif top3 == 0 and op != 0x14B:
            self._record_write((w >> 14) & 63)
        else:
            self._record_write(None)

    def addi(self, d: int, x: int, simm: int, *, commit: bool | None = None) -> None:
        if not -128 <= simm <= 127:
            raise ModLoaderError(f"addi immediate out of range: {simm}")
        self.alu0(_imm(0x103, d, x, simm), commit=commit)

    def add(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x100, d, x, y), commit=commit)

    def sub(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x130, d, x, y), commit=commit)

    def xor(self, d: int, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x118, d, x, y), commit=commit)

    def mov(self, d: int, x: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x138, d, x, 63), commit=commit)

    def andi(self, d: int, x: int, imm8: int, *, commit: bool | None = None) -> None:
        self.alu0(_imm(0x123, d, x, imm8), commit=commit)

    def shri(self, d: int, x: int, sh: int, *, commit: bool | None = None) -> None:
        # Real TM5800 barrel shifter lives in ALU1 (w0) only — 0 hits in ALU0 in Sony CMS!
        if not 0 <= sh <= 31:
            raise ModLoaderError(f"shift out of range: {sh}")
        self.alu1(_imm(0x09B, d, x, sh), commit=commit)

    def shli(self, d: int, x: int, sh: int, *, commit: bool | None = None) -> None:
        # Real TM5800 barrel shifter lives in ALU1 (w0) only — 0 hits in ALU0 in Sony CMS!
        if not 0 <= sh <= 31:
            raise ModLoaderError(f"shift out of range: {sh}")
        self.alu1(_imm(0x093, d, x, sh), commit=commit)

    def cmp(self, x: int, y: int, *, commit: bool | None = None) -> None:
        self.alu0(_rr(0x170, 62, x, y), commit=commit)

    def cmpi(self, x: int, simm: int, *, commit: bool | None = None) -> None:
        if not -128 <= simm <= 127:
            raise ModLoaderError(f"cmpi immediate out of range: {simm}")
        self.alu0(_imm(0x173, 62, x, simm), commit=commit)

    def testi(self, x: int, simm: int, *, commit: bool | None = None) -> None:
        if not -128 <= simm <= 127:
            raise ModLoaderError(f"testi immediate out of range: {simm}")
        self.alu0(_imm(0x163, 62, x, simm), commit=commit)

    def movl(self, d: int, literal: int, *, commit: bool | None = None) -> None:
        self.alu0_lit(_imm(0x183, d, 63, 0), literal, commit=commit)

    def addl(self, d: int, x: int, literal: int, *, commit: bool | None = None) -> None:
        self.alu0_lit(_imm(0x183, d, x, 0), literal, commit=commit)

    def cmpl(self, x: int, literal: int, *, commit: bool | None = None) -> None:
        self.alu0_lit(_imm(0x1F3, 62, x, 0), literal, commit=commit)

    def nop(self, *, commit: bool | None = None) -> None:
        self.alu1(TM5_NOP, commit=commit)

    # --- ALU1 special registers ---

    def mflr(self, d: int, *, commit: bool | None = None) -> None:
        self.alu1(0x46003A03 | ((d & 63) << 14), commit=commit)

    def mtlr(self, y: int, *, commit: bool | None = None) -> None:
        self.alu1(0x46803A03 | ((y & 63) << 2), commit=commit)

    def rds49(self, d: int, *, commit: bool | None = None) -> None:
        self.alu1(0x4E003103 | ((d & 63) << 14), commit=commit)

    def wrs49(self, val: int, *, commit: bool | None = None) -> None:
        if val not in (0, 2, 3):
            raise ModLoaderError(f"unsupported s49 value: {val}")
        self.alu1(0x4EB03100 | val, commit=commit)

    # --- LSU / Memory (form=1) ---

    def lsu(self, atom: int, *, commit: bool | None = None) -> None:
        op = (atom >> 20) & 0x1FF
        d = (atom >> 14) & 63
        x = (atom >> 8) & 63
        y = (atom >> 2) & 63
        is_fp_ld = op in (0x080, 0x088, 0x090, 0x0B0, 0x0B8)
        is_fp_st = op in (0x084, 0x08C, 0x094, 0x0B4, 0x0BC)
        # Rule 12: FPU ALU1 / FP load -> FST / FIST / FSTSR requires >= 5 cycles
        if is_fp_st and self.load_delay > 0:
            if op in (0x084, 0x08C, 0x094):
                self._wait_fp_until(self._w_fst_ready[x & 31], commit=commit)
            elif op == 0x0B4:
                self._wait_fp_until(self._fpsr_st_ready, commit=commit)
        if self.lsu_delay > 0:
            used: list[int] = []
            if op == 0x024:
                used = [y]
            elif op in (0x040, 0x050, 0x058) or is_fp_ld or is_fp_st:
                used = [y]
            elif op in (0x044, 0x054, 0x05C):
                used = [x, y]
            elif op == 0x047:
                used = [x]
            while any(r != 63 and r in self._recent_writes[-self.lsu_delay:] for r in used):
                self.nop(commit=commit)
        # Real-silicon Rule 9: store-to-load turnaround requires >=2 intervening molecules
        # between any RAM store (CMS d in {12, 28} or phys d in {16, 24}) and any RAM load.
        if self.st_cms_delay > 0 and (
            (op == 0x050 and x == 20)
            or (op == 0x040 and x in (16, 17, 18))
            or (is_fp_ld and x in (4, 20))
        ):
            while any(self._recent_cms_stores[-self.st_cms_delay:]):
                self.nop(commit=commit)
        cyc = self._fp_cycle
        self.code.extend(struct.pack("<II", TM5_NOP, self._cbit(commit) | 0x20000000 | atom))
        if atom == 0x02C00003:  # FENCE drains store buffer
            self._recent_cms_stores.clear()
        if op in (0x080, 0x088, 0x090):
            wd = d & 31
            self._w_fpu_ready[wd] = cyc + 2
            self._w_fst_ready[wd] = cyc + 5
        elif op == 0x0B8:
            self._fpcr_ready = cyc + 2
        elif op == 0x0B0:
            self._fpcr_ready = max(self._fpcr_ready, cyc + 2)
            self._fpsr_st_ready = max(self._fpsr_st_ready, cyc + 5)
        self._record_write(
            d if op in (0x040, 0x050, 0x053, 0x058) else None,
            is_load=(op in (0x040, 0x050, 0x058)),
            is_cms_store=((op == 0x044 and d in (12, 28, 16, 24)) or (is_fp_st and d in (12, 28))),
        )

    def ld32_cms(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Native CMS RAM 32-bit aligned load: exact CMS 4.3.0#7 / Bank-0 ROM encoding (op=0x50, sel=20)
        self.lsu((0x50 << 20) | ((d & 63) << 14) | (20 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def st32_cms(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Native CMS RAM 32-bit aligned store (space 12)
        self.lsu((0x44 << 20) | (12 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def st32_cms_nm(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Native CMS RAM 32-bit non-masked/non-speculative store (space 28: exact Bank-0 Trampoline B / Stage 3 / Stage 4 encoding)
        self.lsu((0x44 << 20) | (28 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def ld32_phys(self, d: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # Direct x86 physical DRAM 32-bit load: real CMS 4.3.0#7 encoding (op=0x40, x=16, k=3; e.g. 0x001768C0)
        self.lsu((0x40 << 20) | ((d & 63) << 14) | (16 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def st32_phys(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Direct x86 physical DRAM 32-bit store: real CMS 4.3.0#7 encoding (op=0x44, d=24, k=3; e.g. 0x001776E0)
        self.lsu((0x44 << 20) | (24 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def st16_vga(self, addr_reg: int, val_reg: int, *, vga_sel: int = 25, commit: bool | None = None) -> None:
        # Direct PCI/VGA MMIO 16-bit store (#86a): real CMS 4.3.0#7 encoding (op=0x44, d=25, k=2; e.g. 0x000AAB38)
        self.lsu((0x44 << 20) | ((vga_sel & 63) << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def st32_guest(self, addr_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # Guest linear 32-bit store (space 40, same store CMS uses for mailbox writes to x86 RAM)
        self.lsu((0x44 << 20) | (40 << 14) | ((val_reg & 63) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def flushc(self, addr_reg: int, *, commit: bool | None = None) -> None:
        # Real TM5800 32-byte D-cache writeback + I-cache line sync (0x024, d=12, x=0, k=3).
        # On qemu-system-tm5, publishes 32 bytes from s->data to v->code and marks v->published[].
        self.lsu((0x024 << 20) | (12 << 14) | (0 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def fence(self, *, commit: bool | None = None) -> None:
        # Real TM5800 FLUSHB / store-buffer fence (0x02C00003, used before FLUSHC in Bank-0 ROM & CMS 4.3.0#7).
        self.lsu(0x02C00003, commit=commit)

    def inval(self, *, commit: bool | None = None) -> None:
        # Real TM5800 INVAL (ALU1/SYS 0x44800000): invalidates the 64-byte L1 I-cache line at sr58 (%link).
        # Exact CMS 4.3.0#7 (0x08e2a8) & Bank-0 Stage-3/4 (0x052060, 0x055bd8) encoding: 44800000 d4b00000.
        self.alu1(0x44800000, commit=commit)

    def out8(self, port_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # ISA I/O port 8-bit write (space 10)
        self.lsu((0x44 << 20) | (10 << 14) | ((val_reg & 63) << 8) | ((port_reg & 63) << 2) | 1, commit=commit)

    def out32(self, port_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # PCI / ISA I/O port 32-bit write low/head atom (real CMS 4.3.0#7 encoding: op=0x054, d=10 (#io), k=3; e.g. 0x099540, 0x15da78).
        # MUST be followed by out32_hi(port+4, val) (op=0x05c, d=10, k=3) on real TM5800 silicon!
        self.lsu((0x54 << 20) | (10 << 14) | ((val_reg & 63) << 8) | ((port_reg & 63) << 2) | 3, commit=commit)

    def out32_hi(self, port4_reg: int, val_reg: int, *, commit: bool | None = None) -> None:
        # PCI / ISA I/O port 32-bit write high/tail atom (real CMS 4.3.0#7 encoding: op=0x05c, d=10 (#io), k=3; e.g. 0x099548, 0x15daa8).
        self.lsu((0x5C << 20) | (10 << 14) | ((val_reg & 63) << 8) | ((port4_reg & 63) << 2) | 3, commit=commit)

    def rdcsr_sr8(self, d: int, *, commit: bool | None = None) -> None:
        # Read %pci_status (sr8): exact Bank-0 Stage 1 (0x71d88: 460a4803) & CMS 4.3.0#7 encoding
        self.alu1(0x46000803 | ((d & 63) << 14), commit=commit)

    # --- Hardware IEEE-754 FPU (ALU1/FPU + LSU FP + FBRCC; verified in CMS 4.3.0#7) ---

    def _fpu_alu1(self, op: int, wd: int, wx: int, wy: int, *, reads_x: bool, reads_y: bool,
                  writes_d: bool = True, is_fcom: bool = False, update_sr: bool = False,
                  commit: bool | None = None) -> None:
        need = self._fpcr_ready
        if reads_x:
            need = max(need, self._w_fpu_ready[wx & 31])
        if reads_y:
            need = max(need, self._w_fpu_ready[wy & 31])
        self._wait_fp_until(need, commit=commit)
        cyc = self._fp_cycle
        enc_op = (op | 4) if update_sr else op
        atom = ((enc_op & 0x3FF) << 20) | ((wd & 31) << 14) | ((wx & 31) << 8) | ((wy & 31) << 2)
        self.alu1(atom, commit=commit)
        if writes_d:
            self._w_fpu_ready[wd & 31] = cyc + 4
            self._w_fst_ready[wd & 31] = cyc + 5
        if is_fcom:
            self._fcom_br_ready = cyc + 2
            self._fpsr_st_ready = cyc + 5
        elif update_sr:
            self._fpsr_st_ready = cyc + 5

    def fld32_cms(self, wd: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x11c360): FLD f32 -> ext80 (op=0x080, x=4, k=2)
        self.lsu((0x080 << 20) | ((wd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def fld64_cms(self, wd: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x1639d0): FLD f64 -> ext80 (op=0x080, x=4, k=3)
        self.lsu((0x080 << 20) | ((wd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def fst32_cms(self, addr_reg: int, wx: int, *, commit: bool | None = None) -> None:
        # FST f32 after FE2S (op=0x084, d=12, k=2)
        self.lsu((0x084 << 20) | (12 << 14) | ((wx & 31) << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def fst64_cms(self, addr_reg: int, wx: int, *, commit: bool | None = None) -> None:
        # FST f64 after FE2D (op=0x084, d=12, k=3)
        self.lsu((0x084 << 20) | (12 << 14) | ((wx & 31) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def fld80_cms(self, wd: int, lo_addr: int, hi_addr: int, *, commit: bool | None = None) -> None:
        """w[wd] = {u64 [lo_addr], u16 [hi_addr]} (raw 80-bit, stock CMS 4.3.0#7 0x99b08/0x99b58)."""
        assert 0 <= wd < 32
        self.lsu((0x090 << 20) | (wd << 14) | (4 << 8) | ((lo_addr & 63) << 2) | 3, commit=commit)
        self.lsu((0x090 << 20) | (wd << 14) | (4 << 8) | ((hi_addr & 63) << 2) | 1, commit=commit)

    def fst80_cms(self, lo_addr: int, hi_addr: int, wx: int, *, commit: bool | None = None) -> None:
        """{u64 [lo_addr], u16 [hi_addr]} = w[wx] (raw 80-bit, stock CMS 4.3.0#7 0x99ac8/0x99ad0)."""
        assert 0 <= wx < 32
        self.lsu((0x094 << 20) | (12 << 14) | (wx << 8) | ((lo_addr & 63) << 2) | 3, commit=commit)
        self.lsu((0x094 << 20) | (12 << 14) | (wx << 8) | ((hi_addr & 63) << 2) | 1, commit=commit)

    def fild32_cms(self, wd: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x122bc0): FILD raw int32 (op=0x088, x=4, k=2)
        self.lsu((0x088 << 20) | ((wd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def fild64_cms(self, wd: int, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x99eb0): FILD raw int64 (op=0x088, x=4, k=3)
        self.lsu((0x088 << 20) | ((wd & 31) << 14) | (4 << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def fist32_cms(self, addr_reg: int, wx: int, *, commit: bool | None = None) -> None:
        # FIST raw int32 (op=0x08C, d=12, k=2)
        self.lsu((0x08C << 20) | (12 << 14) | ((wx & 31) << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def fist64_cms(self, addr_reg: int, wx: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x9a0d8): FIST raw int64 (op=0x08C, d=12, k=3)
        self.lsu((0x08C << 20) | (12 << 14) | ((wx & 31) << 8) | ((addr_reg & 63) << 2) | 3, commit=commit)

    def fldcr_cms(self, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x11c358): FLDCR 16-bit FPCR (op=0x0B8, d=0, x=4, k=1)
        self.lsu((0x0B8 << 20) | (4 << 8) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def fstcr_cms(self, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x11c310): FSTCR 16-bit FPCR (op=0x0BC, d=12, x=0, k=1)
        self.lsu((0x0BC << 20) | (12 << 14) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def fldsr_cms(self, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x0a0998, 0x122cc8): FLDSR 32-bit FPSR (op=0x0B0, d=0, x=20, k=2)
        self.lsu((0x0B0 << 20) | (20 << 8) | ((addr_reg & 63) << 2) | 2, commit=commit)

    def fstsr16_cms(self, addr_reg: int, *, commit: bool | None = None) -> None:
        # CMS 4.3.0#7 (0x163cd8): FSTSR 16-bit FPSR (op=0x0B4, d=12, x=0, k=1)
        self.lsu((0x0B4 << 20) | (12 << 14) | ((addr_reg & 63) << 2) | 1, commit=commit)

    def fadd(self, wd: int, wx: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x340, wd, wx, wy, reads_x=True, reads_y=True, update_sr=update_sr, commit=commit)

    def fsub(self, wd: int, wx: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x348, wd, wx, wy, reads_x=True, reads_y=True, update_sr=update_sr, commit=commit)

    def fmul(self, wd: int, wx: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x320, wd, wx, wy, reads_x=True, reads_y=True, update_sr=update_sr, commit=commit)

    def fdiv(self, wd: int, wx: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x328, wd, wx, wy, reads_x=True, reads_y=True, update_sr=update_sr, commit=commit)

    def fsqrt(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x3E8, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def fchs(self, wd: int, wy: int, *, commit: bool | None = None) -> None:
        self._fpu_alu1(0x360, wd, wy, wy, reads_x=False, reads_y=True, commit=commit)

    def fmovf(self, wd: int, wy: int, *, commit: bool | None = None) -> None:
        self._fpu_alu1(0x350, wd, wy, wy, reads_x=False, reads_y=True, commit=commit)

    def fcom(self, wx: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x358, 0, wx, wy, reads_x=True, reads_y=True, writes_d=False, is_fcom=True, update_sr=update_sr, commit=commit)

    def fucom(self, wx: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x368, 0, wx, wy, reads_x=True, reads_y=True, writes_d=False, is_fcom=True, update_sr=update_sr, commit=commit)

    def fe2s(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x398, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def fe2d(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x3B8, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def fl2e(self, wd: int, wy: int, *, commit: bool | None = None) -> None:
        self._fpu_alu1(0x3A8, wd, 0, wy, reads_x=False, reads_y=True, commit=commit)

    def fx2e(self, wd: int, wy: int, *, commit: bool | None = None) -> None:
        self._fpu_alu1(0x3B0, wd, 0, wy, reads_x=False, reads_y=True, commit=commit)

    def fe2l(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x3C8, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def fe2x(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x3D0, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def ftnc32(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x388, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def ftnc64(self, wd: int, wy: int, *, update_sr: bool = False, commit: bool | None = None) -> None:
        self._fpu_alu1(0x390, wd, 0, wy, reads_x=False, reads_y=True, update_sr=update_sr, commit=commit)

    def fbr_cc(self, cc: int, label: str, *, commit: bool | None = None) -> None:
        self._wait_fp_until(self._fcom_br_ready, commit=commit)
        prefix = (6 << 29) | ((cc & 15) << 25)
        # Stock CMS 4.3.0#7 audit: 85/85 FBRCC are 64-bit form=3 with CMIT=0
        off = self._br_raw(prefix, commit=(False if commit is None else commit))
        self._patches.append((off, prefix, label))

    # --- BRU / Branch (form=3) ---

    def _br_raw(self, word: int, *, commit: bool | None = None) -> int:
        off = len(self.code)
        self.code.extend(struct.pack("<II", word & MASK32, self._cbit(commit) | 0x60000000 | TM5_NOP))
        self._record_write(None)
        return off

    def br_abs(self, target: int, *, commit: bool | None = None) -> None:
        if target & 7:
            raise ModLoaderError(f"unaligned branch target: {target:#x}")
        self._br_raw(0x80000000 | ((target >> 3) & 0x7FFFFF), commit=commit)

    def br_cc_abs(self, cc: int, target: int, *, commit: bool | None = None) -> None:
        if target & 7:
            raise ModLoaderError(f"unaligned branch target: {target:#x}")
        self._br_raw((5 << 29) | ((cc & 15) << 25) | ((target >> 3) & 0x7FFFFF), commit=commit)

    def br(self, label: str, *, commit: bool | None = None) -> None:
        off = self._br_raw(0x80000000, commit=commit)
        self._patches.append((off, 0x80000000, label))

    def br_cc(self, cc: int, label: str, *, commit: bool | None = None) -> None:
        prefix = (5 << 29) | ((cc & 15) << 25)
        off = self._br_raw(prefix, commit=commit)
        self._patches.append((off, prefix, label))

    def call_link(self, *, commit: bool | None = None) -> None:
        # Atomic jump to link register while writing next PC into link
        self._br_raw(0x02000000, commit=commit)

    def ret(self, *, commit: bool | None = None) -> None:
        # Branch to link register
        self._br_raw(0x00000000, commit=commit)

    def finalize(self, base: int) -> tuple[bytes, dict[str, int]]:
        if base & 7:
            raise ModLoaderError(f"unaligned code base: {base:#x}")
        buf = bytearray(self.code)
        resolved = {name: base + off for name, off in self._labels.items()}
        for off, prefix, name in self._patches:
            if name not in resolved:
                raise ModLoaderError(f"undefined label: {name}")
            target = resolved[name]
            if target & 7:
                raise ModLoaderError(f"unaligned label target {name}: {target:#x}")
            struct.pack_into("<I", buf, off, prefix | ((target >> 3) & 0x7FFFFF))
        return bytes(buf), resolved


def payload_checksum(payload: bytes) -> int:
    """32-bit little-endian additive word checksum over an 8-byte aligned payload."""
    if len(payload) == 0 or (len(payload) & 7) != 0:
        raise ModLoaderError("Stage-2 payload length must be non-zero and 8-byte aligned")
    total = 0
    for (word,) in struct.iter_unpack("<I", payload):
        total = (total + word) & MASK32
    return total


# --- Where the x86 loader (vaio_warm_loader.c) puts the Stage-2 package (descriptor + payload) ---
# The loader copies the package to guest PA STAGE2_PKG_GUEST_PA and passes that address to Stage-1 in EAX.
# Stage-1 checks the descriptor (gpa < GUEST_DESC_MAX, gpa + 0x40 + byte_len <= GUEST_PHYS_MAX, checksum)
# and returns from the WRMSR with an ERR_* code if anything is wrong; the loader then arms a 25 s watchdog
# and halts (on a panel in graphics mode its message is invisible: blank screen, reset after ~25 s).
STAGE2_PKG_LOW_PA = 0x00020000          # the long-standing place, kept whenever the package fits below the hole
LEGACY_HOLE = (0x000A0000, 0x00100000)  # VGA window + option ROMs + BIOS: not RAM
# what the loader itself writes in every mode (whether or not the builder uses it)
LOADER_LOW_REGIONS = {
    "real-mode IVT / BIOS data": (0x00000000, 0x00000500),
    "D: extent table + loader telemetry (0x1F000, 0x1FF00..)": (0x0001F000, 0x00020000),
}
LOADER_PCI_SNAPSHOT = (0x00040000, 0x00060000)   # RV32_PCI_PASSTHRU: PCI config snapshot + BAR masks
LOADER_AUDIO_RING = (0x00060000, 0x00061000)     # M68K_AUDIO_ENABLE: M5451 DMA ring


def stage2_pkg_guest_pa(pkg_len: int, high_pa: int | None) -> int:
    """STAGE2_PKG_LOW_PA if the package ends below the VGA hole, else the builder's `high_pa` (None: the
    builder has no other place, so a larger package is an error)."""
    if STAGE2_PKG_LOW_PA + pkg_len <= LEGACY_HOLE[0]:
        return STAGE2_PKG_LOW_PA
    if high_pa is None:
        raise ValueError(f"Stage-2 package of {pkg_len:,} bytes does not fit at 0x{STAGE2_PKG_LOW_PA:08X} below the "
                         f"VGA hole, and this builder has no other place for it")
    return high_pa


def check_stage2_pkg_placement(pa: int, pkg_len: int, regions: dict[str, tuple[int, int]]) -> None:
    """Raise ValueError unless the package [pa, pa + pkg_len) lies in RAM where Stage-1 accepts it and
    overlaps none of `regions` (name -> [start, end)), the loader's own low regions or the legacy hole."""
    end = pa + pkg_len
    if pa & 3 or pa >= GUEST_DESC_MAX or end > GUEST_PHYS_MAX:
        raise ValueError(f"Stage-2 package at 0x{pa:08X}..0x{end:08X} is outside what Stage-1 accepts")
    if pkg_len - STAGE2_HEADER_BYTES > STAGE2_MAX_BYTES:
        raise ValueError(f"Stage-2 image of {pkg_len - STAGE2_HEADER_BYTES:,} bytes exceeds {STAGE2_MAX_BYTES:,}")
    every = {"legacy VGA / BIOS hole": LEGACY_HOLE, **LOADER_LOW_REGIONS, **regions}
    for name, (lo, hi) in every.items():
        if pa < hi and lo < end:
            raise ValueError(f"Stage-2 package at 0x{pa:08X}..0x{end:08X} overlaps {name} 0x{lo:08X}..0x{hi:08X}")


def elf_load_extent(path) -> tuple[int, int]:
    """[lowest, highest) physical address of an ELF32's PT_LOAD segments, .bss included."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF" or data[4] != 1:
        raise ValueError(f"{path}: not an ELF32 file")
    phoff, = struct.unpack_from("<I", data, 0x1C)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x2A)
    lo, hi = 1 << 32, 0
    for i in range(phnum):
        p_type, _off, _va, p_pa, _filesz, p_memsz = struct.unpack_from("<6I", data, phoff + i * phentsize)
        if p_type == 1 and p_memsz:
            lo, hi = min(lo, p_pa), max(hi, p_pa + p_memsz)
    if hi == 0:
        raise ValueError(f"{path}: no PT_LOAD segments")
    return lo, hi


def build_stage2_descriptor(
    payload: bytes,
    *,
    dest_cms_addr: int,
    entry_offset: int = 0,
    flags: int = STAGE2_FLAG_CALL,
    arg0: int = 0,
    arg1: int = 0,
) -> bytes:
    """Pack a 64-byte CMS2 descriptor followed immediately by the Stage-2 payload."""
    if len(payload) == 0 or (len(payload) & 7) != 0:
        raise ModLoaderError("Stage-2 payload must be non-zero and 8-byte aligned")
    if len(payload) > STAGE2_MAX_BYTES:
        raise ModLoaderError(f"Stage-2 payload exceeds {STAGE2_MAX_BYTES:#x} bytes")
    if (dest_cms_addr & 31) != 0 or not (STAGE2_CMS_MIN <= dest_cms_addr < STAGE2_CMS_MAX):
        raise ModLoaderError(f"invalid dest_cms_addr: {dest_cms_addr:#x}")
    if dest_cms_addr + len(payload) > STAGE2_CMS_MAX:
        raise ModLoaderError("Stage-2 payload exceeds safe CMS RAM ceiling")
    if (entry_offset & 7) != 0 or entry_offset >= len(payload):
        raise ModLoaderError(f"invalid entry_offset: {entry_offset:#x}")
    if flags == 0 or (flags & ~(STAGE2_FLAG_CALL | STAGE2_FLAG_TAKEOVER)) != 0:
        raise ModLoaderError(f"invalid Stage-2 flags: {flags:#x}")
    cksum = payload_checksum(payload)
    header = struct.pack(
        "<8I32s",
        STAGE2_MAGIC,
        flags & MASK32,
        dest_cms_addr & MASK32,
        len(payload) & MASK32,
        entry_offset & MASK32,
        cksum,
        arg0 & MASK32,
        arg1 & MASK32,
        bytes(32),
    )
    assert len(header) == STAGE2_HEADER_BYTES
    return header + payload


def build_stage1_code(base: int = STAGE1_CODE_BASE) -> tuple[bytes, dict[str, int]]:
    """Assemble the Stage-1 Mod Loader native TM5 VLIW routines."""
    a = TM5Asm(commit_default=True, lsu_delay=2, load_delay=2)

    # =========================================================================
    # 1. RDMSR hook (entered from 0xa7500 when ECX != 0x10)
    #    Preserves r36 (0x18398c), r25 (saved link), r47 (SP) if not our MSR.
    # =========================================================================
    a.label("rdmsr_hook")
    a.cmpl(1, MSR_STAGE1_ID)
    a.br_cc_abs(CC_NE, RDMSR_STOCK_NEXT)
    a.movl(0, STAGE1_MAGIC_EAX)     # EAX = "TM5M"
    a.movl(2, STAGE1_VERSION_EDX)   # EDX = v1.0 (0x00010000)
    a.br_abs(RDMSR_STOCK_RET)

    # =========================================================================
    # 2. WRMSR hook (entered from 0xa6c48 when ECX != 0x10)
    #    r0 = EAX (guest_phys_addr), r1 = ECX, r2 = EDX
    #    r25 = saved link, r47 = native SP; r34..r45 are caller-saved scratch.
    # =========================================================================
    a.label("wrmsr_hook")
    a.cmpl(1, MSR_STAGE1_LOAD)
    a.br_cc_abs(CC_NE, WRMSR_STOCK_NEXT)

    # r34 = guest_phys_addr (must be 4-byte aligned and < GUEST_DESC_MAX)
    a.mov(34, 0)
    a.testi(34, 3)
    a.br_cc(CC_NE, "err_bad_gpa")
    a.cmpl(34, GUEST_DESC_MAX)
    a.br_cc(CC_AE, "err_bad_gpa")

    # +0x00: magic == "CMS2" (0x32534D43)
    a.ld32_phys(35, 34)
    a.cmpl(35, STAGE2_MAGIC)
    a.br_cc(CC_NE, "err_bad_magic")

    # +0x04: flags in {1, 2, 3}
    a.addi(44, 34, 4)
    a.ld32_phys(36, 44)
    a.cmpi(36, 0)
    a.br_cc(CC_E, "err_bad_flags")
    a.cmpl(36, 4)
    a.br_cc(CC_AE, "err_bad_flags")

    # +0x08: dest_cms_addr (32-byte aligned, in [STAGE2_CMS_MIN, STAGE2_CMS_MAX))
    a.addi(44, 34, 8)
    a.ld32_phys(37, 44)
    a.testi(37, 31)
    a.br_cc(CC_NE, "err_bad_dest")
    a.cmpl(37, STAGE2_CMS_MIN)
    a.br_cc(CC_B, "err_bad_dest")
    a.cmpl(37, STAGE2_CMS_MAX)
    a.br_cc(CC_AE, "err_bad_dest")

    # +0x0c: byte_len (non-zero, 8-byte aligned, <= STAGE2_MAX_BYTES,
    #        dest + byte_len <= STAGE2_CMS_MAX, gpa + 0x40 + byte_len <= GUEST_PHYS_MAX)
    a.addi(44, 34, 12)
    a.ld32_phys(38, 44)
    a.cmpi(38, 0)
    a.br_cc(CC_E, "err_bad_len")
    a.testi(38, 7)
    a.br_cc(CC_NE, "err_bad_len")
    a.cmpl(38, STAGE2_MAX_BYTES + 1)
    a.br_cc(CC_AE, "err_bad_len")
    a.add(43, 37, 38)               # r43 = dest_end = dest_cms_addr + byte_len
    a.cmpl(43, STAGE2_CMS_MAX + 1)
    a.br_cc(CC_AE, "err_bad_len")
    a.add(44, 34, 38)
    a.addi(44, 44, STAGE2_HEADER_BYTES)
    a.cmpl(44, GUEST_PHYS_MAX)
    a.br_cc(CC_A, "err_bad_len")

    # +0x10: entry_offset (8-byte aligned, < byte_len)
    a.addi(44, 34, 16)
    a.ld32_phys(39, 44)
    a.testi(39, 7)
    a.br_cc(CC_NE, "err_bad_entry")
    a.cmp(39, 38)
    a.br_cc(CC_AE, "err_bad_entry")

    # +0x14: expected_checksum -> r40
    a.addi(44, 34, 20)
    a.ld32_phys(40, 44)

    # Copy Stage-2 payload from guest physical RAM (gpa + 0x40) to dest_cms_addr,
    # accumulating the 32-bit little-endian additive word checksum in r41.
    a.addi(35, 34, STAGE2_HEADER_BYTES)  # r35 = src_ptr (guest phys)
    a.mov(42, 37)                        # r42 = dst_ptr (CMS RAM)
    a.mov(41, 63)                        # r41 = computed_checksum = 0

    a.label("copy_loop")
    a.ld32_phys(44, 35)
    a.st32_cms(42, 44)                   # committed every bundle -> s->pending == 0
    a.add(41, 41, 44)
    a.addi(35, 35, 4)
    a.addi(42, 42, 4)
    a.cmp(42, 43)
    a.br_cc(CC_B, "copy_loop")

    # Verify checksum before publishing/executing
    a.cmp(41, 40)
    a.br_cc(CC_NE, "err_bad_checksum")

    # Flush & invalidate every 64-byte cache line in [dest_cms_addr, dest_end).
    # Real TM5800 silicon requires draining BOTH FLUSHC lines with FENCE before INVAL,
    # plus Bank-0 Stage-4 3 NOPs + FENCE after MTLR before INVAL, and FENCE after INVAL!
    a.fence()
    a.mov(42, 37)
    a.label("flush_loop")
    a.flushc(42)
    a.addi(44, 42, 32)
    a.flushc(44)
    a.fence()
    a.mtlr(42)
    a.nop()
    a.nop()
    a.nop()
    a.fence()
    a.inval()
    a.fence()
    a.addi(42, 42, 64)
    a.cmp(42, 43)
    a.br_cc(CC_B, "flush_loop")
    a.fence()

    # Save callee-saved r24..r31 + current s49 event mask on the native CMS stack
    a.addi(47, 47, -48)
    for idx, reg in enumerate(range(24, 32)):
        a.addi(44, 47, idx * 4)
        a.st32_cms(44, reg)
    a.rds49(45)
    a.addi(44, 47, 32)
    a.st32_cms(44, 45)
    # Mask CMS events while Stage-2 executes so interrupts/QEMU pool IRQ hooks cannot preempt it
    a.wrs49(0)

    # Prepare Stage-2 entry address & calling convention:
    #   r40 = arg0, r41 = arg1, r42 = dest_cms_addr, r43 = guest_phys_addr, r44 = flags
    #   r47 = native SP, link = return address in Stage-1
    a.add(45, 37, 39)               # r45 = dest_cms_addr + entry_offset
    a.addi(44, 34, 24)
    a.ld32_phys(40, 44)             # r40 = arg0
    a.addi(44, 34, 28)
    a.ld32_phys(41, 44)             # r41 = arg1
    a.mov(42, 37)                   # r42 = dest_cms_addr
    a.mov(43, 34)                   # r43 = guest_phys_addr
    a.mov(44, 36)                   # r44 = flags

    a.mtlr(45)
    # Exact Bank-0 Stage-4 0x052658..0x052680 spacing: 3 NOPs + FENCE before CALL_LINK!
    a.nop()
    a.nop()
    a.nop()
    a.fence()
    a.call_link()

    # Stage-2 returned with results in r40 (-> EAX) and r41 (-> EDX).
    # Restore saved s49 event mask and r24..r31.
    a.addi(44, 47, 32)
    a.ld32_cms(34, 44)
    a.andi(34, 34, 3)
    a.cmpi(34, 3)
    a.br_cc(CC_NE, "check_s49_2")
    a.wrs49(3)
    a.br("done_s49")
    a.label("check_s49_2")
    a.cmpi(34, 2)
    a.br_cc(CC_NE, "done_s49")
    a.wrs49(2)
    a.label("done_s49")

    for idx, reg in enumerate(range(24, 32)):
        a.addi(44, 47, idx * 4)
        a.ld32_cms(reg, 44)
    a.addi(47, 47, 48)

    a.mov(0, 40)                    # EAX = Stage-2 result 0
    a.mov(2, 41)                    # EDX = Stage-2 result 1
    a.br_abs(WRMSR_STOCK_RET)

    # --- Structured error returns (EAX = 0xBAD0000x, EDX = diagnostic) ---
    a.label("err_bad_gpa")
    a.movl(0, ERR_BAD_GPA)
    a.mov(2, 34)
    a.br_abs(WRMSR_STOCK_RET)

    a.label("err_bad_magic")
    a.movl(0, ERR_BAD_MAGIC)
    a.mov(2, 35)
    a.br_abs(WRMSR_STOCK_RET)

    a.label("err_bad_flags")
    a.movl(0, ERR_BAD_FLAGS)
    a.mov(2, 36)
    a.br_abs(WRMSR_STOCK_RET)

    a.label("err_bad_dest")
    a.movl(0, ERR_BAD_DEST)
    a.mov(2, 37)
    a.br_abs(WRMSR_STOCK_RET)

    a.label("err_bad_len")
    a.movl(0, ERR_BAD_LEN)
    a.mov(2, 38)
    a.br_abs(WRMSR_STOCK_RET)

    a.label("err_bad_entry")
    a.movl(0, ERR_BAD_ENTRY)
    a.mov(2, 39)
    a.br_abs(WRMSR_STOCK_RET)

    a.label("err_bad_checksum")
    a.movl(0, ERR_BAD_CHECKSUM)
    a.mov(2, 41)                    # EDX = computed checksum
    a.br_abs(WRMSR_STOCK_RET)

    code, labels = a.finalize(base)
    max_space = STAGE1_CODE_LIMIT - STAGE1_CODE_BASE
    if len(code) > max_space:
        raise ModLoaderError(
            f"Stage-1 code ({len(code)} bytes) exceeds free region ({max_space} bytes)"
        )
    return code, labels


def patch_cms_payload(stock_payload: bytes) -> tuple[bytes, dict[str, Any]]:
    """Patch the decompressed Sony VAIO CMS 4.3.0#7 payload in-place (exact same size)."""
    if len(stock_payload) != CMS_PAYLOAD_BYTES:
        raise ModLoaderError(
            f"unexpected stock payload size: {len(stock_payload)} != {CMS_PAYLOAD_BYTES}"
        )
    if sha256(stock_payload) != EXPECTED_NORMAL_PAYLOAD_SHA256:
        raise ModLoaderError("stock payload SHA-256 mismatch")

    rdmsr_off = RDMSR_HOOK_PC - CMS_LOAD_BASE
    wrmsr_off = WRMSR_HOOK_PC - CMS_LOAD_BASE
    stage1_off = STAGE1_CODE_BASE - CMS_LOAD_BASE

    if struct.unpack_from("<II", stock_payload, rdmsr_off) != RDMSR_STOCK_WORDS:
        raise ModLoaderError(f"unexpected stock bundle at RDMSR hook {RDMSR_HOOK_PC:#x}")
    if struct.unpack_from("<II", stock_payload, wrmsr_off) != WRMSR_STOCK_WORDS:
        raise ModLoaderError(f"unexpected stock bundle at WRMSR hook {WRMSR_HOOK_PC:#x}")
    if not stock_payload[stage1_off : stage1_off + 12].startswith(b"ERIFY ERROR:"):
        raise ModLoaderError(f"unexpected bytes at Stage-1 code region {STAGE1_CODE_BASE:#x}")

    stage1_code, labels = build_stage1_code(STAGE1_CODE_BASE)
    rdmsr_target = labels["rdmsr_hook"]
    wrmsr_target = labels["wrmsr_hook"]

    patched = bytearray(stock_payload)
    # 1. Place Stage-1 native TM5 VLIW loader into 0x17af00..
    patched[stage1_off : stage1_off + len(stage1_code)] = stage1_code
    # 2. Patch RDMSR 0xa7500: br.ne 0xa7530 -> br.ne rdmsr_target
    rdmsr_br = (5 << 29) | (CC_NE << 25) | ((rdmsr_target >> 3) & 0x7FFFFF)
    struct.pack_into("<I", patched, rdmsr_off, rdmsr_br)
    # 3. Patch WRMSR 0xa6c48: br.ne 0xa6c98 -> br.ne wrmsr_target
    wrmsr_br = (5 << 29) | (CC_NE << 25) | ((wrmsr_target >> 3) & 0x7FFFFF)
    struct.pack_into("<I", patched, wrmsr_off, wrmsr_br)

    result = bytes(patched)
    assert len(result) == len(stock_payload)
    return result, {
        "payload_bytes": len(result),
        "payload_sha256": sha256(result),
        "stage1_base": f"0x{STAGE1_CODE_BASE:06x}",
        "stage1_bytes": len(stage1_code),
        "stage1_bundles": len(stage1_code) // 8,
        "stage1_capacity_bytes": STAGE1_CODE_LIMIT - STAGE1_CODE_BASE,
        "rdmsr_hook_pc": f"0x{RDMSR_HOOK_PC:06x}",
        "rdmsr_target_pc": f"0x{rdmsr_target:06x}",
        "wrmsr_hook_pc": f"0x{WRMSR_HOOK_PC:06x}",
        "wrmsr_target_pc": f"0x{wrmsr_target:06x}",
    }


def build_modded_container(
    stock_normal: bytes,
    *,
    version: str = DEFAULT_VERSION,
) -> tuple[bytes, dict[str, Any]]:
    """Decompress stock normal CMS, patch Stage-1 loader, re-gzip, and rebuild Sony 0x70 header."""
    if len(stock_normal) < HEADER_BYTES or u32(stock_normal, 0) != MAGIC:
        raise ModLoaderError("invalid stock normal CMS envelope")
    if sha256(stock_normal) != EXPECTED_NORMAL_SHA256:
        raise ModLoaderError("stock normal CMS container SHA-256 mismatch")
    if u32(stock_normal, 0x08) != HEADER_BYTES:
        raise ModLoaderError("stock normal CMS does not have the 0x70-byte Sony header")

    try:
        version_bytes = version.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ModLoaderError("version string must be ASCII") from exc
    field_bytes = HEADER_BYTES - VERSION_OFFSET
    if not version_bytes or b"\0" in version_bytes or len(version_bytes) >= field_bytes:
        raise ModLoaderError(f"version string must be non-empty ASCII < {field_bytes} bytes")

    stock_payload, _ = decompress_envelope(stock_normal, "stock normal CMS")
    patched_payload, patch_info = patch_cms_payload(stock_payload)

    compressed = gzip.compress(patched_payload, compresslevel=9, mtime=0)
    total_bytes = HEADER_BYTES + len(compressed)
    if total_bytes > NORMAL_SLOT_BYTES:
        raise ModLoaderError(
            f"repacked container ({total_bytes} bytes) exceeds 512 KiB normal-CMS slot ({NORMAL_SLOT_BYTES})"
        )

    header = bytearray(stock_normal[:HEADER_BYTES])
    struct.pack_into("<I", header, 0x0C, total_bytes)
    header[VERSION_OFFSET:HEADER_BYTES] = bytes(field_bytes)
    header[VERSION_OFFSET : VERSION_OFFSET + len(version_bytes)] = version_bytes
    container = bytes(header) + compressed

    # Round-trip verify with cms_flash_inspect.decompress_envelope
    verify_payload, env_details = decompress_envelope(container, "modded normal CMS")
    if verify_payload != patched_payload:
        raise ModLoaderError("round-trip gzip verification mismatch")
    if env_details["trailing_bytes"] != 0:
        raise ModLoaderError("unexpected trailing bytes after gzip member")

    return container, {
        **env_details,
        **patch_info,
        "container_bytes": len(container),
        "container_sha256": sha256(container),
        "slot_headroom_bytes": NORMAL_SLOT_BYTES - len(container),
    }


def evidence_paths(evidence_dir: Path) -> tuple[list[Path], list[Path], Path, Path]:
    banks = [evidence_dir / f"transmeta-flash-bank{i}-run1-20261213.bin" for i in range(3)]
    repeats = [evidence_dir / f"transmeta-flash-bank{i}-run2-20261213.bin" for i in range(3)]
    bios = evidence_dir / "transmeta-system-rom-20261213.bin"
    prot = evidence_dir / "protection-trial-20261214" / "transmeta-flash-protection-20261214.txt"
    return banks, repeats, bios, prot


def build_modded_flash(
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    *,
    version: str = DEFAULT_VERSION,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Build a full 2 MiB VAIO flash image + standalone container and validate with cms_flash_plan."""
    bank_paths, repeat_paths, bios_path, prot_path = evidence_paths(evidence_dir)
    lower = b"".join(read_exact(p, BANK_BYTES, f"bank {i}") for i, p in enumerate(bank_paths))
    bios = read_exact(bios_path, BANK_BYTES, "BIOS bank")
    if sha256(bios) != EXPECTED_BIOS_SHA256:
        raise ModLoaderError("BIOS bank SHA-256 mismatch")

    stock_flash = lower + bios
    assert len(stock_flash) == FULL_FLASH_BYTES

    stock_normal_len = u32(lower, NORMAL_START + 0x0C)
    stock_normal = lower[NORMAL_START : NORMAL_START + stock_normal_len]
    container, container_info = build_modded_container(stock_normal, version=version)

    # Build the 512 KiB normal slot using cms_flash_plan's exact alignment/0xff-fill rules
    slot, slot_info = candidate_slot(stock_normal, container)
    modded_flash = stock_flash[:NORMAL_START] + slot + stock_flash[NORMAL_SLOT_END:]
    assert len(modded_flash) == FULL_FLASH_BYTES

    # Verify sector isolation directly AND through cms_flash_plan.build_plan()
    manifest = sector_manifest(stock_flash, modded_flash)
    changed_sectors = [entry["sector"] for entry in manifest if entry["changed"]]
    if set(changed_sectors) - set(NORMAL_SECTORS):
        raise ModLoaderError(f"changes escaped normal-CMS sectors: {changed_sectors}")
    if (
        stock_flash[:NORMAL_START] != modded_flash[:NORMAL_START]
        or stock_flash[NORMAL_SLOT_END:] != modded_flash[NORMAL_SLOT_END:]
    ):
        raise ModLoaderError("bytes outside 0xc0000..0x140000 changed")

    boot_len = u32(lower, 0x7916C + 0x0C)
    protected = summarize_protected(stock_flash, modded_flash, stock_normal_len, boot_len)
    if not all(entry["equal"] for entry in protected.values()):
        raise ModLoaderError("a protected flash range changed")

    with tempfile.NamedTemporaryFile(suffix=".cru") as tmp:
        tmp.write(container)
        tmp.flush()
        plan = build_plan(bank_paths, repeat_paths, bios_path, Path(tmp.name), prot_path)

    report = {
        "container": container_info,
        "slot": slot_info,
        "flash_bytes": len(modded_flash),
        "flash_sha256": sha256(modded_flash),
        "stock_flash_sha256": sha256(stock_flash),
        "changed_sectors": [f"0x{s:02x}" for s in changed_sectors],
        "protected_all_exact": all(entry["equal"] for entry in protected.values()),
        "flash_plan_verified": True,
        "flash_plan_changed_sectors": [f"0x{s:02x}" for s in plan["changed_sectors"]],
    }
    return modded_flash, container, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--out-flash", type=Path, help="Write full 2 MiB modded flash image")
    parser.add_argument("--out-container", type=Path, help="Write standalone modded normal-CMS container")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        modded_flash, container, report = build_modded_flash(
            args.evidence_dir, version=args.version
        )
        if args.out_flash is not None:
            args.out_flash.parent.mkdir(parents=True, exist_ok=True)
            args.out_flash.write_bytes(modded_flash)
        if args.out_container is not None:
            args.out_container.parent.mkdir(parents=True, exist_ok=True)
            args.out_container.write_bytes(container)
    except (ModLoaderError, OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        c = report["container"]
        print(
            f"Stage-1 Modded CMS: container={c['container_bytes']} B "
            f"(headroom={c['slot_headroom_bytes']} B) "
            f"sha256={c['container_sha256']}"
        )
        print(
            f"  Stage-1 native code: {c['stage1_bytes']} B ({c['stage1_bundles']} bundles) "
            f"at {c['stage1_base']} (rdmsr={c['rdmsr_target_pc']}, wrmsr={c['wrmsr_target_pc']})"
        )
        print(
            f"  Full 2 MiB flash: sha256={report['flash_sha256']} "
            f"changed_sectors={','.join(report['changed_sectors'])} "
            f"protected_all_exact={report['protected_all_exact']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
