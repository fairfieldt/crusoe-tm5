"""Motorola 68000 (original Macintosh CPU) frontend contract & reference model.

Analogous to `rv32_frontend.py`, defines the architectural `State`, variable-length
big-endian instruction decoder (`decode`), `Reference` interpreter, `step`, and `run`.
Covers the real-world Motorola 68000 user & supervisor ISA:
- All 12 effective addressing modes (Dn, An, (An), (An)+, -(An), (d16,An),
  (d8,An,Xn.W/.L), (xxx).W, (xxx).L, (d16,PC), (d8,PC,Xn.W/.L), #imm), including
  the A7 byte-stack +-2 alignment rule.
- Data movement: MOVE/MOVEA/MOVEQ/LEA/PEA/EXG/SWAP/MOVEM/LINK/UNLK/SR/CCR/USP.
- Integer arithmetic: ADD/ADDA/ADDI/ADDQ/ADDX, SUB/SUBA/SUBI/SUBQ/SUBX,
  CMP/CMPA/CMPI/CMPM, NEG/NEGX, CLR, TST, EXT, MULU/MULS, DIVU/DIVS.
- Logical: AND/ANDI, OR/ORI, EOR/EORI, NOT, CCR/SR immediate ops.
- Shifts & rotates: ASL/ASR/LSL/LSR/ROL/ROR/ROXL/ROXR (reg, imm, and mem word).
- Bit manipulation: BTST/BCHG/BCLR/BSET (dynamic & static, Dn mod-32 & mem mod-8).
- Control & exceptions: BRA/BSR/Bcc, DBcc, Scc, JMP/JSR/RTS/RTR/RTE, NOP, STOP,
  TRAP #0..15, TRAPV, CHK, ILLEGAL, Line-A (0xAxxx Mac Toolbox traps), Line-F.
- Big-endian memory with strict 68000 even-alignment checking (Address Error on
  odd word/long/instruction access) and 24-bit or 32-bit address masking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

MASK32 = 0xFFFFFFFF
MASK16 = 0xFFFF
MASK8 = 0xFF
SR_MASK = 0xA71F

# Status Register (SR) bit masks
SR_C = 0x0001
SR_V = 0x0002
SR_Z = 0x0004
SR_N = 0x0008
SR_X = 0x0010
SR_CCR = 0x001F
SR_I_MASK = 0x0700
SR_S = 0x2000
SR_T = 0x8000

# Exception vectors (Motorola 68000 vector numbers)
VEC_BUS_ERROR = 2
VEC_ADDR_ERROR = 3
VEC_ILLEGAL = 4
VEC_ZERO_DIVIDE = 5
VEC_CHK = 6
VEC_TRAPV = 7
VEC_PRIVILEGE = 8
VEC_TRACE = 9
VEC_LINE_A = 10
VEC_LINE_F = 11
VEC_TRAP_BASE = 32  # TRAP #0..#15 -> vectors 32..47

CC_NAMES = (
    "t", "f", "hi", "ls", "cc", "cs", "ne", "eq",
    "vc", "vs", "pl", "mi", "ge", "lt", "gt", "le",
)


def sext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    mask = (1 << bits) - 1
    v = val & mask
    return v - (1 << bits) if (v & sign) else v


def size_mask(size: int) -> int:
    return (0, MASK8, MASK16, 0, MASK32)[size]


def size_sign(size: int) -> int:
    return (0, 0x80, 0x8000, 0, 0x80000000)[size]


def eval_cc(cc: int, sr: int) -> bool:
    c = bool(sr & SR_C)
    v = bool(sr & SR_V)
    z = bool(sr & SR_Z)
    n = bool(sr & SR_N)
    if cc == 0:
        return True
    if cc == 1:
        return False
    if cc == 2:
        return (not c) and (not z)
    if cc == 3:
        return c or z
    if cc == 4:
        return not c
    if cc == 5:
        return c
    if cc == 6:
        return not z
    if cc == 7:
        return z
    if cc == 8:
        return not v
    if cc == 9:
        return v
    if cc == 10:
        return not n
    if cc == 11:
        return n
    if cc == 12:
        return n == v
    if cc == 13:
        return n != v
    if cc == 14:
        return (not z) and (n == v)
    if cc == 15:
        return z or (n != v)
    raise ValueError(f"bad cc {cc}")


class BusError(Exception):
    """Raised by a physical bus for an unanswered/erroring access.

    In 68040 mode the CPU converts it into an access-error exception (vector 2,
    format $7); in 68000 mode it propagates unchanged (legacy behavior)."""

    def __init__(self, address: int, is_write: bool = False, size: int = 4):
        super().__init__(f"bus error at {address & MASK32:#010x} ({'write' if is_write else 'read'}, {size}B)")
        self.address = address & MASK32
        self.is_write = is_write
        self.size = size


# Default FP register contents after reset (QEMU: default NaN 7fff ffffffffffffffff)
FP_RESET_NAN = (0x7FFF << 64) | 0xFFFFFFFFFFFFFFFF


class Trap(Exception):
    def __init__(self, reason: str, detail: int = 0, vector: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail & MASK32
        self.vector = vector


@dataclass(frozen=True)
class EA:
    """Decoded Motorola 68000 Effective Address operand."""

    mode: int           # 0..7
    reg: int            # 0..7 (for mode 7: 0=abs.w, 1=abs.l, 2=d16(pc), 3=d8(pc,xn), 4=imm)
    disp: int = 0       # signed displacement or absolute address or immediate value
    idx_is_addr: bool = False
    idx_reg: int = 0
    idx_long: bool = False
    ext_pc: int = 0     # PC of the extension word (for PC-relative modes)

    def is_data_reg(self) -> bool:
        return self.mode == 0

    def is_addr_reg(self) -> bool:
        return self.mode == 1

    def is_reg(self) -> bool:
        return self.mode in (0, 1)

    def is_imm(self) -> bool:
        return self.mode == 7 and self.reg == 4

    def is_mem(self) -> bool:
        return not self.is_reg() and not self.is_imm()

    def is_data_alterable(self) -> bool:
        return self.mode in (0, 2, 3, 4, 5, 6) or (self.mode == 7 and self.reg in (0, 1))

    def is_alterable(self) -> bool:
        return self.mode in (0, 1, 2, 3, 4, 5, 6) or (self.mode == 7 and self.reg in (0, 1))

    def is_control(self) -> bool:
        return self.mode in (2, 5, 6) or (self.mode == 7 and self.reg in (0, 1, 2, 3))

    def is_control_alterable(self) -> bool:
        return self.mode in (2, 5, 6) or (self.mode == 7 and self.reg in (0, 1))


@dataclass(frozen=True)
class Op:
    """Decoded Motorola 68000 instruction."""

    name: str
    word: int                   # primary 16-bit opcode word
    size: int                   # total instruction length in bytes (2..10)
    op_size: int = 0            # operand size in bytes: 0, 1 (.B), 2 (.W), 4 (.L)
    src: EA | None = None
    dst: EA | None = None
    reg: int = 0                # Dn/An register index when fixed by opcode
    reg2: int = 0               # secondary register index (EXG, ADDX/SUBX, CMPM)
    imm: int = 0                # immediate, displacement, trap vector, reg mask, shift count
    cc: int = 0                 # condition code 0..15
    direction: int = 0          # instruction-specific direction bit (shift L/R, MOVEM dir, etc.)
    extra: int = 0              # auxiliary flag (e.g., reg vs imm shift, EXG mode)


@dataclass(frozen=True)
class Exit:
    pc: int
    next_pc: int
    op: str
    trap: tuple[str, int] | None = None


@dataclass
class State:
    """Architectural state of a Motorola 68000 CPU + flat big-endian RAM."""

    ram: bytearray
    pc: int = 0
    d: list[int] = field(default_factory=lambda: [0] * 8)
    a: list[int] = field(default_factory=lambda: [0] * 8)
    sr: int = 0x2700            # Supervisor mode, IPL=7, CCR=0 (matches 68000 reset)
    alt_sp: int = 0             # USP when S=1, SSP when S=0
    retired: int = 0
    halted: bool = False
    ram_base: int = 0
    addr_mask: int = MASK32     # Use 0x00FFFFFF for strict 24-bit original Mac 68000 bus
    dispatch_exceptions: bool = False  # If True & vector != 0, push 68000 frame and vector
    bus: object | None = None   # Optional MacPlusBus / MMIO bus overriding flat RAM
    # --- 68040 model (cpu_model="68040"; see m68k_040.py). Ignored in 68000 mode. ---
    cpu_model: str = "68000"    # "68000" (default, legacy) or "68040"
    pending_ipl: int = 0        # 040: level-sensitive autovectored IRQ input, polled every insn
    vbr: int = 0
    sfc: int = 0
    dfc: int = 0
    cacr: int = 0
    usp: int = 0                # 040: inactive stack pointers (active one lives in a[7])
    isp: int = 0
    msp: int = 0
    tc: int = 0
    itt0: int = 0
    itt1: int = 0
    dtt0: int = 0
    dtt1: int = 0
    mmusr: int = 0
    urp: int = 0
    srp: int = 0
    fp: list[int] = field(default_factory=lambda: [FP_RESET_NAN] * 8)  # 80-bit extended
    fpcr: int = 0
    fpsr: int = 0
    fpiar: int = 0
    decode_cache: bool = True   # 040: cache decoded instructions (coherent with CPU writes)
    on_cache_flush: Callable[[str, int], None] | None = None  # 040 CINV/CPUSH hook

    def clone(self) -> State:
        return State(
            ram=bytearray(self.ram),
            pc=self.pc,
            d=list(self.d),
            a=list(self.a),
            sr=self.sr,
            alt_sp=self.alt_sp,
            retired=self.retired,
            halted=self.halted,
            ram_base=self.ram_base,
            addr_mask=self.addr_mask,
            dispatch_exceptions=self.dispatch_exceptions,
            bus=self.bus,
            cpu_model=self.cpu_model,
            pending_ipl=self.pending_ipl,
            vbr=self.vbr,
            sfc=self.sfc,
            dfc=self.dfc,
            cacr=self.cacr,
            usp=self.usp,
            isp=self.isp,
            msp=self.msp,
            tc=self.tc,
            itt0=self.itt0,
            itt1=self.itt1,
            dtt0=self.dtt0,
            dtt1=self.dtt1,
            mmusr=self.mmusr,
            urp=self.urp,
            srp=self.srp,
            fp=list(self.fp),
            fpcr=self.fpcr,
            fpsr=self.fpsr,
            fpiar=self.fpiar,
            decode_cache=self.decode_cache,
            on_cache_flush=self.on_cache_flush,
        )

    def invalidate_code(self, paddr: int | None = None, length: int = 1) -> None:
        """040: drop cached decodes for physical [paddr, paddr+length) (all if None).

        Call after writes the CPU did not perform (DMA) or bus remaps (ROM overlay)."""
        eng = self.__dict__.get("_m040")
        if eng is not None:
            eng.invalidate_code(paddr, length)

    def supervisor(self) -> bool:
        return bool(self.sr & SR_S)

    def set_sr(self, value: int) -> None:
        new_sr = value & SR_MASK
        old_s = bool(self.sr & SR_S)
        new_s = bool(new_sr & SR_S)
        if old_s != new_s:
            self.a[7], self.alt_sp = self.alt_sp, self.a[7]
        self.sr = new_sr

    def set_ccr(self, value: int) -> None:
        self.sr = (self.sr & ~SR_CCR) | (value & SR_CCR)

    def _check_addr(self, addr: int, width: int, kind: str) -> int:
        masked = addr & self.addr_mask
        if width > 1 and (masked & 1):
            raise Trap(f"{kind}-address-error", addr, VEC_ADDR_ERROR)
        off = masked - self.ram_base
        if off < 0 or off + width > len(self.ram):
            raise Trap(f"{kind}-bus-error", addr, VEC_BUS_ERROR)
        return off

    def read_u8(self, addr: int, kind: str = "load") -> int:
        if self.bus is not None:
            return self.bus.read_u8(addr & self.addr_mask, kind)
        off = self._check_addr(addr, 1, kind)
        return self.ram[off]

    def read_u16(self, addr: int, kind: str = "load") -> int:
        if self.bus is not None:
            masked = addr & self.addr_mask
            if masked & 1:
                raise Trap(f"{kind}-address-error", addr, VEC_ADDR_ERROR)
            return self.bus.read_u16(masked, kind)
        off = self._check_addr(addr, 2, kind)
        return (self.ram[off] << 8) | self.ram[off + 1]

    def read_u32(self, addr: int, kind: str = "load") -> int:
        if self.bus is not None:
            masked = addr & self.addr_mask
            if masked & 1:
                raise Trap(f"{kind}-address-error", addr, VEC_ADDR_ERROR)
            return self.bus.read_u32(masked, kind)
        off = self._check_addr(addr, 4, kind)
        return (
            (self.ram[off] << 24)
            | (self.ram[off + 1] << 16)
            | (self.ram[off + 2] << 8)
            | self.ram[off + 3]
        )

    def read(self, addr: int, size: int, kind: str = "load") -> int:
        if size == 1:
            return self.read_u8(addr, kind)
        if size == 2:
            return self.read_u16(addr, kind)
        if size == 4:
            return self.read_u32(addr, kind)
        raise ValueError(f"bad read size {size}")

    def write_u8(self, addr: int, val: int, kind: str = "store") -> None:
        if self.bus is not None:
            self.bus.write_u8(addr & self.addr_mask, val & MASK8, kind)
            return
        off = self._check_addr(addr, 1, kind)
        self.ram[off] = val & MASK8

    def write_u16(self, addr: int, val: int, kind: str = "store") -> None:
        if self.bus is not None:
            masked = addr & self.addr_mask
            if masked & 1:
                raise Trap(f"{kind}-address-error", addr, VEC_ADDR_ERROR)
            self.bus.write_u16(masked, val & MASK16, kind)
            return
        off = self._check_addr(addr, 2, kind)
        v = val & MASK16
        self.ram[off] = (v >> 8) & MASK8
        self.ram[off + 1] = v & MASK8

    def write_u32(self, addr: int, val: int, kind: str = "store") -> None:
        if self.bus is not None:
            masked = addr & self.addr_mask
            if masked & 1:
                raise Trap(f"{kind}-address-error", addr, VEC_ADDR_ERROR)
            self.bus.write_u32(masked, val & MASK32, kind)
            return
        off = self._check_addr(addr, 4, kind)
        v = val & MASK32
        self.ram[off] = (v >> 24) & MASK8
        self.ram[off + 1] = (v >> 16) & MASK8
        self.ram[off + 2] = (v >> 8) & MASK8
        self.ram[off + 3] = v & MASK8

    def write(self, addr: int, size: int, val: int, kind: str = "store") -> None:
        if size == 1:
            self.write_u8(addr, val, kind)
        elif size == 2:
            self.write_u16(addr, val, kind)
        elif size == 4:
            self.write_u32(addr, val, kind)
        else:
            raise ValueError(f"bad write size {size}")

    def read_d(self, reg: int, size: int) -> int:
        return self.d[reg] & size_mask(size)

    def write_d(self, reg: int, size: int, val: int) -> None:
        m = size_mask(size)
        self.d[reg] = (self.d[reg] & ~m) | (val & m)

    def write_a(self, reg: int, size: int, val: int) -> None:
        if size == 2:
            self.a[reg] = sext(val, 16) & MASK32
        else:
            self.a[reg] = val & MASK32

    def push16(self, val: int) -> None:
        self.a[7] = (self.a[7] - 2) & MASK32
        self.write_u16(self.a[7], val)

    def push32(self, val: int) -> None:
        self.a[7] = (self.a[7] - 4) & MASK32
        self.write_u32(self.a[7], val)

    def pop16(self) -> int:
        v = self.read_u16(self.a[7])
        self.a[7] = (self.a[7] + 2) & MASK32
        return v

    def pop32(self) -> int:
        v = self.read_u32(self.a[7])
        self.a[7] = (self.a[7] + 4) & MASK32
        return v

    def take_exception(self, vector: int, saved_pc: int, *, new_ipl: int | None = None) -> bool:
        """Dispatch a 68000 exception through vector table if enabled and vector != 0."""
        if self.cpu_model != "68000":
            m040 = _m040()
            self.pc = saved_pc
            try:
                return m040.engine(self).exception(vector, 0, saved_pc, ipl=new_ipl)
            except m040.DoubleFault:
                return False
        if not self.dispatch_exceptions:
            return False
        vec_addr = vector * 4
        try:
            handler = self.read_u32(vec_addr, "exception-vector")
        except Trap:
            return False
        if handler == 0:
            return False
        old_sr = self.sr
        next_sr = (old_sr | SR_S) & ~SR_T
        if new_ipl is not None:
            next_sr = (next_sr & ~SR_I_MASK) | ((new_ipl & 7) << 8)
        self.set_sr(next_sr)
        try:
            self.push32(saved_pc)
            self.push16(old_sr)
        except Trap:
            # Odd/unmapped SSP while stacking: double fault, the 68000 halts.
            self.halted = True
            return False
        self.pc = handler
        self.halted = False
        return True

    def deliver_irq(self, ipl: int) -> bool:
        """Deliver an autovector external interrupt (level 1..7) if unmasked."""
        if ipl <= 0:
            return False
        if self.cpu_model != "68000":
            m040 = _m040()
            cur = (self.sr >> 8) & 7
            if ipl < 7 and ipl <= cur:
                return False
            return m040.engine(self).take_irq(ipl)
        cur_ipl = (self.sr >> 8) & 7
        if ipl < 7 and ipl <= cur_ipl:
            return False
        return self.take_exception(24 + ipl, self.pc, new_ipl=ipl)


def _decode_ea(
    fetch16: Callable[[int], int],
    cur_pc: int,
    mode: int,
    reg: int,
    op_size: int,
) -> tuple[EA, int]:
    """Decode one Motorola 68000 EA field, advancing cur_pc over any extension words."""
    if mode in (0, 1, 2, 3, 4):
        return EA(mode=mode, reg=reg), cur_pc
    if mode == 5:
        d16 = sext(fetch16(cur_pc), 16)
        return EA(mode=5, reg=reg, disp=d16), (cur_pc + 2) & MASK32
    if mode == 6:
        ext = fetch16(cur_pc)
        return EA(
            mode=6,
            reg=reg,
            disp=sext(ext & 0xFF, 8),
            idx_is_addr=bool(ext & 0x8000),
            idx_reg=(ext >> 12) & 7,
            idx_long=bool(ext & 0x0800),
            ext_pc=cur_pc,
        ), (cur_pc + 2) & MASK32
    if mode == 7:
        if reg == 0:  # (xxx).W sign-extended to 32 bits
            addr = sext(fetch16(cur_pc), 16) & MASK32
            return EA(mode=7, reg=0, disp=addr), (cur_pc + 2) & MASK32
        if reg == 1:  # (xxx).L
            hi = fetch16(cur_pc)
            lo = fetch16((cur_pc + 2) & MASK32)
            return EA(mode=7, reg=1, disp=(hi << 16) | lo), (cur_pc + 4) & MASK32
        if reg == 2:  # (d16,PC)
            d16 = sext(fetch16(cur_pc), 16)
            return EA(mode=7, reg=2, disp=d16, ext_pc=cur_pc), (cur_pc + 2) & MASK32
        if reg == 3:  # (d8,PC,Xn)
            ext = fetch16(cur_pc)
            return EA(
                mode=7,
                reg=3,
                disp=sext(ext & 0xFF, 8),
                idx_is_addr=bool(ext & 0x8000),
                idx_reg=(ext >> 12) & 7,
                idx_long=bool(ext & 0x0800),
                ext_pc=cur_pc,
            ), (cur_pc + 2) & MASK32
        if reg == 4:  # #<data>
            if op_size == 1:
                val = fetch16(cur_pc) & 0xFF
                return EA(mode=7, reg=4, disp=val), (cur_pc + 2) & MASK32
            if op_size == 2:
                val = fetch16(cur_pc)
                return EA(mode=7, reg=4, disp=val), (cur_pc + 2) & MASK32
            if op_size == 4:
                hi = fetch16(cur_pc)
                lo = fetch16((cur_pc + 2) & MASK32)
                return EA(mode=7, reg=4, disp=(hi << 16) | lo), (cur_pc + 4) & MASK32
    raise Trap("illegal-instruction", (mode << 3) | reg, VEC_ILLEGAL)


def _decode_imm(fetch16: Callable[[int], int], cur_pc: int, op_size: int) -> tuple[int, int]:
    if op_size == 1:
        return fetch16(cur_pc) & 0xFF, (cur_pc + 2) & MASK32
    if op_size == 2:
        return fetch16(cur_pc), (cur_pc + 2) & MASK32
    if op_size == 4:
        hi = fetch16(cur_pc)
        lo = fetch16((cur_pc + 2) & MASK32)
        return (hi << 16) | lo, (cur_pc + 4) & MASK32
    raise ValueError(f"bad imm size {op_size}")


def decode(fetch16: Callable[[int], int], pc: int) -> Op:
    """Decode one variable-length big-endian Motorola 68000 instruction starting at `pc`."""
    w = fetch16(pc)
    cur = (pc + 2) & MASK32
    hi4 = (w >> 12) & 0xF
    ea_mode = (w >> 3) & 7
    ea_reg = w & 7

    def done(name: str, end_pc: int, **kw) -> Op:
        return Op(name=name, word=w, size=(end_pc - pc) & MASK32, **kw)

    # --- Group 0x0: Immediate ALU, Bit Ops, MOVEP ---
    if hi4 == 0x0:
        # Dynamic bit ops or MOVEP: 0000 rrr 1 tt mmm rrr
        if (w & 0x0100) != 0:
            if ea_mode == 1:
                # MOVEP: 0000 ddd 1 m s 001 aaa + disp16
                disp16 = sext(fetch16(cur), 16)
                op_sz = 4 if (w & 0x0040) else 2
                to_mem = (w >> 7) & 1
                return done("movep", (cur + 2) & MASK32, op_size=op_sz, reg=(w >> 9) & 7, reg2=ea_reg, imm=disp16, direction=to_mem)
            bop = ("btst", "bchg", "bclr", "bset")[(w >> 6) & 3]
            src_reg = (w >> 9) & 7
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 1)
            if bop != "btst" and not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            if dst.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done(bop, cur, op_size=4 if dst.is_data_reg() else 1, dst=dst, reg=src_reg, extra=1)

        # Static bit ops: 0000 1000 tt mmm rrr + ext word bitnum
        if (w & 0x0F00) == 0x0800:
            bop = ("btst", "bchg", "bclr", "bset")[(w >> 6) & 3]
            bitnum = fetch16(cur) & 0xFF
            cur = (cur + 2) & MASK32
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 1)
            if bop != "btst" and not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            if dst.is_addr_reg() or dst.is_imm():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done(bop, cur, op_size=4 if dst.is_data_reg() else 1, dst=dst, imm=bitnum, extra=0)

        # Immediate ALU: ORI(0), ANDI(2), SUBI(4), ADDI(6), EORI(A), CMPI(C)
        sub = (w >> 8) & 0xF
        sz_code = (w >> 6) & 3
        if sub in (0x0, 0x2, 0xA) and ea_mode == 7 and ea_reg == 4:
            # ORI/ANDI/EORI to CCR (sz=0) or SR (sz=1)
            op_map = {0x0: "ori", 0x2: "andi", 0xA: "eori"}
            if sz_code == 0:
                val = fetch16(cur) & 0xFF
                return done(f"{op_map[sub]}_ccr", (cur + 2) & MASK32, op_size=1, imm=val)
            if sz_code == 1:
                val = fetch16(cur)
                return done(f"{op_map[sub]}_sr", (cur + 2) & MASK32, op_size=2, imm=val)
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)

        imm_ops = {0x0: "ori", 0x2: "andi", 0x4: "subi", 0x6: "addi", 0xA: "eori", 0xC: "cmpi"}
        if sub in imm_ops and sz_code in (0, 1, 2):
            op_sz = (1, 2, 4)[sz_code]
            val, cur = _decode_imm(fetch16, cur, op_sz)
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
            if not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done(imm_ops[sub], cur, op_size=op_sz, dst=dst, imm=val)

        raise Trap("illegal-instruction", w, VEC_ILLEGAL)

    # --- Groups 0x1, 0x2, 0x3: MOVE.B / MOVE.L / MOVE.W & MOVEA ---
    if hi4 in (0x1, 0x2, 0x3):
        op_sz = {0x1: 1, 0x3: 2, 0x2: 4}[hi4]
        dst_reg = (w >> 9) & 7
        dst_mode = (w >> 6) & 7
        src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
        if op_sz == 1 and src.is_addr_reg():
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        if dst_mode == 1:
            if op_sz == 1:
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("movea", cur, op_size=op_sz, src=src, reg=dst_reg)
        dst, cur = _decode_ea(fetch16, cur, dst_mode, dst_reg, op_sz)
        if not dst.is_data_alterable():
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done("move", cur, op_size=op_sz, src=src, dst=dst)

    # --- Group 0x4: Miscellaneous ---
    if hi4 == 0x4:
        if w == 0x4AFC:
            return done("illegal", cur)
        if w == 0x4E70:
            return done("reset", cur)
        if w == 0x4E71:
            return done("nop", cur)
        if w == 0x4E72:
            val = fetch16(cur)
            return done("stop", (cur + 2) & MASK32, op_size=2, imm=val)
        if w == 0x4E73:
            return done("rte", cur)
        if w == 0x4E75:
            return done("rts", cur)
        if w == 0x4E76:
            return done("trapv", cur)
        if w == 0x4E77:
            return done("rtr", cur)
        # TRAP #vector (0100 1110 0100 vvvv)
        if (w & 0xFFF0) == 0x4E40:
            return done("trap", cur, imm=w & 0xF)
        # LINK An, #d16 (0100 1110 0101 0rrr)
        if (w & 0xFFF8) == 0x4E50:
            disp = sext(fetch16(cur), 16)
            return done("link", (cur + 2) & MASK32, op_size=2, reg=w & 7, imm=disp)
        # UNLK An (0100 1110 0101 1rrr)
        if (w & 0xFFF8) == 0x4E58:
            return done("unlk", cur, reg=w & 7)
        # MOVE USP (0100 1110 0110 drrr)
        if (w & 0xFFF0) == 0x4E60:
            return done("move_usp", cur, op_size=4, reg=w & 7, direction=(w >> 3) & 1)
        # JSR / JMP (0100 1110 10 mmm rrr / 0100 1110 11 mmm rrr)
        if (w & 0xFF80) == 0x4E80:
            is_jmp = bool(w & 0x0040)
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 4)
            if not dst.is_control():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("jmp" if is_jmp else "jsr", cur, dst=dst)
        # LEA <ea>, An (0100 rrr 111 mmm rrr)
        if (w & 0x01C0) == 0x01C0:
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 4)
            if not src.is_control():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("lea", cur, op_size=4, src=src, reg=(w >> 9) & 7)
        # CHK.W <ea>, Dn (0100 rrr 110 mmm rrr)
        if (w & 0x01C0) == 0x0180:
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if src.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("chk", cur, op_size=2, src=src, reg=(w >> 9) & 7)
        # NBCD <ea> (0100 1000 00 mmm rrr)
        if (w & 0xFFC0) == 0x4800:
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 1)
            if not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("nbcd", cur, op_size=1, dst=dst)
        # SWAP Dn (0100 1000 0100 0rrr)
        if (w & 0xFFF8) == 0x4840:
            return done("swap", cur, op_size=4, reg=w & 7)
        # PEA <ea> (0100 1000 01 mmm rrr)
        if (w & 0xFFC0) == 0x4840:
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 4)
            if not src.is_control():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("pea", cur, op_size=4, src=src)
        # EXT.W Dn (0100 1000 1000 0rrr) / EXT.L Dn (0100 1000 1100 0rrr)
        if (w & 0xFFB8) == 0x4880:
            op_sz = 4 if (w & 0x0040) else 2
            return done("ext", cur, op_size=op_sz, reg=w & 7)
        # MOVEM (0100 1d00 1s mmm rrr + regmask word)
        if (w & 0xFB80) == 0x4880:
            dr = (w >> 10) & 1  # 0 = reg-to-mem, 1 = mem-to-reg
            op_sz = 4 if (w & 0x0040) else 2
            regmask = fetch16(cur)
            cur = (cur + 2) & MASK32
            ea, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
            if dr == 0:
                if not (ea.is_control_alterable() or ea.mode == 4):
                    raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            else:
                if not (ea.is_control() or ea.mode == 3):
                    raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("movem", cur, op_size=op_sz, dst=ea, imm=regmask, direction=dr)
        # MOVE from SR (0100 0000 11 mmm rrr)
        if (w & 0xFFC0) == 0x40C0:
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("move_from_sr", cur, op_size=2, dst=dst)
        # MOVE to CCR (0100 0100 11 mmm rrr)
        if (w & 0xFFC0) == 0x44C0:
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if src.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("move_to_ccr", cur, op_size=2, src=src)
        # MOVE to SR (0100 0110 11 mmm rrr)
        if (w & 0xFFC0) == 0x46C0:
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if src.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("move_to_sr", cur, op_size=2, src=src)
        # TAS (0100 1010 11 mmm rrr)
        if (w & 0xFFC0) == 0x4AC0:
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 1)
            if not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("tas", cur, op_size=1, dst=dst)
        # TST (0100 1010 ss mmm rrr)
        if (w & 0xFF00) == 0x4A00:
            sz_code = (w >> 6) & 3
            if sz_code in (0, 1, 2):
                op_sz = (1, 2, 4)[sz_code]
                dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
                if not dst.is_data_alterable():
                    raise Trap("illegal-instruction", w, VEC_ILLEGAL)
                return done("tst", cur, op_size=op_sz, dst=dst)
        # NEGX (40), CLR (42), NEG (44), NOT (46)
        sub = (w >> 8) & 0xF
        sz_code = (w >> 6) & 3
        unary = {0x0: "negx", 0x2: "clr", 0x4: "neg", 0x6: "not"}
        if sub in unary and sz_code in (0, 1, 2):
            op_sz = (1, 2, 4)[sz_code]
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
            if not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done(unary[sub], cur, op_size=op_sz, dst=dst)
        raise Trap("illegal-instruction", w, VEC_ILLEGAL)

    # --- Group 0x5: ADDQ / SUBQ / Scc / DBcc ---
    if hi4 == 0x5:
        sz_code = (w >> 6) & 3
        if sz_code == 3:
            cc = (w >> 8) & 0xF
            if ea_mode == 1:  # DBcc Dn, disp16
                disp = sext(fetch16(cur), 16)
                return done("dbcc", (cur + 2) & MASK32, op_size=2, reg=ea_reg, cc=cc, imm=disp, extra=cur)
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 1)
            if not dst.is_data_alterable():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("scc", cur, op_size=1, dst=dst, cc=cc)
        op_sz = (1, 2, 4)[sz_code]
        data = (w >> 9) & 7
        if data == 0:
            data = 8
        is_sub = bool(w & 0x0100)
        dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
        if not dst.is_alterable() or (op_sz == 1 and dst.is_addr_reg()):
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done("subq" if is_sub else "addq", cur, op_size=op_sz, dst=dst, imm=data)

    # --- Group 0x6: BRA / BSR / Bcc ---
    if hi4 == 0x6:
        cc = (w >> 8) & 0xF
        disp8 = w & 0xFF
        base_pc = cur  # PC + 2 (Motorola 68000 branch displacement base!)
        if disp8 == 0:
            disp = sext(fetch16(cur), 16)
            cur = (cur + 2) & MASK32
        else:
            disp = sext(disp8, 8)
        if cc == 0:
            return done("bra", cur, imm=disp, extra=base_pc)
        if cc == 1:
            return done("bsr", cur, imm=disp, extra=base_pc)
        return done("bcc", cur, cc=cc, imm=disp, extra=base_pc)

    # --- Group 0x7: MOVEQ ---
    if hi4 == 0x7:
        if (w & 0x0100) != 0:
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done("moveq", cur, op_size=4, reg=(w >> 9) & 7, imm=sext(w & 0xFF, 8) & MASK32)

    # --- Group 0x8: OR / DIVU / DIVS / SBCD ---
    if hi4 == 0x8:
        reg = (w >> 9) & 7
        opmode = (w >> 6) & 7
        if opmode in (3, 7):  # DIVU.W / DIVS.W
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if src.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("divs" if opmode == 7 else "divu", cur, op_size=2, src=src, reg=reg)
        if opmode == 4 and ea_mode in (0, 1):  # SBCD
            return done("sbcd", cur, op_size=1, reg=reg, reg2=ea_reg, extra=ea_mode)
        op_sz = (1, 2, 4)[opmode & 3]
        to_mem = opmode >= 4
        ea, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
        if to_mem:
            if not (ea.is_mem() and ea.is_data_alterable()):
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("or", cur, op_size=op_sz, dst=ea, reg=reg, direction=1)
        if ea.is_addr_reg():
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done("or", cur, op_size=op_sz, src=ea, reg=reg, direction=0)

    # --- Group 0x9 & 0xD: SUB / SUBA / SUBX and ADD / ADDA / ADDX ---
    if hi4 in (0x9, 0xD):
        base = "sub" if hi4 == 0x9 else "add"
        reg = (w >> 9) & 7
        opmode = (w >> 6) & 7
        if opmode in (3, 7):  # SUBA / ADDA
            op_sz = 4 if opmode == 7 else 2
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
            return done(f"{base}a", cur, op_size=op_sz, src=src, reg=reg)
        if opmode in (4, 5, 6) and ea_mode in (0, 1):  # SUBX / ADDX
            op_sz = (1, 2, 4)[opmode - 4]
            return done(f"{base}x", cur, op_size=op_sz, reg=reg, reg2=ea_reg, extra=ea_mode)
        op_sz = (1, 2, 4)[opmode & 3]
        to_mem = opmode >= 4
        ea, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
        if to_mem:
            if not (ea.is_mem() and ea.is_data_alterable()):
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done(base, cur, op_size=op_sz, dst=ea, reg=reg, direction=1)
        if op_sz == 1 and ea.is_addr_reg():
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done(base, cur, op_size=op_sz, src=ea, reg=reg, direction=0)

    # --- Group 0xA: Line-A Unimplemented (Original Macintosh Toolbox Trap!) ---
    if hi4 == 0xA:
        return done("line_a", cur, imm=w)

    # --- Group 0xB: CMP / CMPA / EOR / CMPM ---
    if hi4 == 0xB:
        reg = (w >> 9) & 7
        opmode = (w >> 6) & 7
        if opmode in (3, 7):  # CMPA
            op_sz = 4 if opmode == 7 else 2
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
            return done("cmpa", cur, op_size=op_sz, src=src, reg=reg)
        if opmode in (0, 1, 2):  # CMP <ea>, Dn
            op_sz = (1, 2, 4)[opmode]
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
            if op_sz == 1 and src.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("cmp", cur, op_size=op_sz, src=src, reg=reg)
        if ea_mode == 1:  # CMPM (Ay)+, (Ax)+
            op_sz = (1, 2, 4)[opmode - 4]
            return done("cmpm", cur, op_size=op_sz, reg=reg, reg2=ea_reg)
        # EOR Dn, <ea>
        op_sz = (1, 2, 4)[opmode - 4]
        dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
        if not dst.is_data_alterable():
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done("eor", cur, op_size=op_sz, dst=dst, reg=reg)

    # --- Group 0xC: AND / MULU / MULS / EXG / ABCD ---
    if hi4 == 0xC:
        reg = (w >> 9) & 7
        opmode = (w >> 6) & 7
        if opmode in (3, 7):  # MULU.W / MULS.W
            src, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if src.is_addr_reg():
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("muls" if opmode == 7 else "mulu", cur, op_size=2, src=src, reg=reg)
        if opmode == 4 and ea_mode in (0, 1):  # ABCD
            return done("abcd", cur, op_size=1, reg=reg, reg2=ea_reg, extra=ea_mode)
        if (w & 0x01F8) in (0x0140, 0x0148, 0x0188):  # EXG
            exg_mode = (w >> 3) & 0x1F  # 0x08=Dx/Dy, 0x09=Ax/Ay, 0x11=Dx/Ay
            return done("exg", cur, op_size=4, reg=reg, reg2=ea_reg, extra=exg_mode)
        op_sz = (1, 2, 4)[opmode & 3]
        to_mem = opmode >= 4
        ea, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, op_sz)
        if to_mem:
            if not (ea.is_mem() and ea.is_data_alterable()):
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done("and", cur, op_size=op_sz, dst=ea, reg=reg, direction=1)
        if ea.is_addr_reg():
            raise Trap("illegal-instruction", w, VEC_ILLEGAL)
        return done("and", cur, op_size=op_sz, src=ea, reg=reg, direction=0)

    # --- Group 0xE: Shifts & Rotates ---
    if hi4 == 0xE:
        sz_code = (w >> 6) & 3
        dr = (w >> 8) & 1  # 0 = right, 1 = left
        if sz_code == 3:
            # Memory 1-bit shift/rotate: 1110 0 tt d 11 mmm rrr
            if (w & 0x0800) != 0:
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            kind = (w >> 9) & 3
            name = (("asr", "asl"), ("lsr", "lsl"), ("roxr", "roxl"), ("ror", "rol"))[kind][dr]
            dst, cur = _decode_ea(fetch16, cur, ea_mode, ea_reg, 2)
            if not (dst.is_mem() and dst.is_data_alterable()):
                raise Trap("illegal-instruction", w, VEC_ILLEGAL)
            return done(name, cur, op_size=2, dst=dst, imm=1, direction=dr, extra=2)
        op_sz = (1, 2, 4)[sz_code]
        kind = (w >> 3) & 3
        name = (("asr", "asl"), ("lsr", "lsl"), ("roxr", "roxl"), ("ror", "rol"))[kind][dr]
        ir = (w >> 5) & 1  # 0 = imm count (1..8), 1 = register count Dn
        cnt_or_reg = (w >> 9) & 7
        if ir == 0:
            cnt = 8 if cnt_or_reg == 0 else cnt_or_reg
            return done(name, cur, op_size=op_sz, reg=ea_reg, imm=cnt, direction=dr, extra=0)
        return done(name, cur, op_size=op_sz, reg=ea_reg, reg2=cnt_or_reg, direction=dr, extra=1)

    # --- Group 0xF: Line-F Unimplemented ---
    if hi4 == 0xF:
        return done("line_f", cur, imm=w)

    raise Trap("illegal-instruction", w, VEC_ILLEGAL)


def _step_amount(reg: int, size: int) -> int:
    # A7 byte auto-inc/dec always steps by 2 to keep stack word-aligned!
    return 2 if (size == 1 and reg == 7) else size


def _compute_ea_addr(state: State, ea: EA, size: int) -> int:
    m, r = ea.mode, ea.reg
    if m == 2:
        return state.a[r]
    if m == 3:
        addr = state.a[r]
        state.a[r] = (addr + _step_amount(r, size)) & MASK32
        return addr
    if m == 4:
        addr = (state.a[r] - _step_amount(r, size)) & MASK32
        state.a[r] = addr
        return addr
    if m == 5:
        return (state.a[r] + ea.disp) & MASK32
    if m == 6:
        idx = state.a[ea.idx_reg] if ea.idx_is_addr else state.d[ea.idx_reg]
        if not ea.idx_long:
            idx = sext(idx, 16)
        return (state.a[r] + idx + ea.disp) & MASK32
    if m == 7:
        if r in (0, 1):
            return ea.disp & MASK32
        if r == 2:
            return (ea.ext_pc + ea.disp) & MASK32
        if r == 3:
            idx = state.a[ea.idx_reg] if ea.idx_is_addr else state.d[ea.idx_reg]
            if not ea.idx_long:
                idx = sext(idx, 16)
            return (ea.ext_pc + idx + ea.disp) & MASK32
    raise ValueError(f"cannot compute address for EA {ea}")


def _read_ea(state: State, ea: EA, size: int) -> tuple[int, int | None]:
    """Read operand from EA; returns (unsigned value masked to size, mem_addr or None)."""
    if ea.mode == 0:
        return state.read_d(ea.reg, size), None
    if ea.mode == 1:
        return state.a[ea.reg] & size_mask(size), None
    if ea.mode == 7 and ea.reg == 4:
        return ea.disp & size_mask(size), None
    addr = _compute_ea_addr(state, ea, size)
    return state.read(addr, size, "load"), addr


def _write_ea(state: State, ea: EA, size: int, val: int, *, addr: int | None = None) -> None:
    if ea.mode == 0:
        state.write_d(ea.reg, size, val)
        return
    if ea.mode == 1:
        state.write_a(ea.reg, size, val)
        return
    if addr is None:
        addr = _compute_ea_addr(state, ea, size)
    state.write(addr, size, val, "store")


def _flags_logic(state: State, res: int, size: int) -> None:
    m = size_mask(size)
    s = size_sign(size)
    v = res & m
    ccr = state.sr & SR_X
    if v & s:
        ccr |= SR_N
    if v == 0:
        ccr |= SR_Z
    state.set_ccr(ccr)


def _flags_add(state: State, d: int, s: int, res: int, size: int, *, x_in: int = 0, sticky_z: bool = False) -> None:
    m = size_mask(size)
    sign = size_sign(size)
    dm, sm, rm = d & m, s & m, res & m
    carry = (dm + sm + x_in) > m
    ovf = bool((~(dm ^ sm) & (dm ^ rm)) & sign)
    neg = bool(rm & sign)
    zero = (bool(state.sr & SR_Z) if sticky_z else True) if rm == 0 else False
    ccr = (SR_X | SR_C) if carry else 0
    if neg:
        ccr |= SR_N
    if zero:
        ccr |= SR_Z
    if ovf:
        ccr |= SR_V
    state.set_ccr(ccr)


def _flags_sub(
    state: State,
    d: int,
    s: int,
    res: int,
    size: int,
    *,
    x_in: int = 0,
    set_x: bool = True,
    sticky_z: bool = False,
) -> None:
    m = size_mask(size)
    sign = size_sign(size)
    dm, sm, rm = d & m, s & m, res & m
    borrow = dm < (sm + x_in)
    ovf = bool(((dm ^ sm) & (dm ^ rm)) & sign)
    neg = bool(rm & sign)
    zero = (bool(state.sr & SR_Z) if sticky_z else True) if rm == 0 else False
    ccr = (state.sr & SR_X) if not set_x else (SR_X if borrow else 0)
    if borrow:
        ccr |= SR_C
    if neg:
        ccr |= SR_N
    if zero:
        ccr |= SR_Z
    if ovf:
        ccr |= SR_V
    state.set_ccr(ccr)


def _eval_shift(name: str, val: int, cnt: int, size: int, sr: int) -> tuple[int, int]:
    """Compute exact Motorola 68000 shift/rotate (result, new_ccr)."""
    bits = size * 8
    m = size_mask(size)
    sign = size_sign(size)
    v = val & m
    x_in = 1 if (sr & SR_X) else 0

    if cnt == 0:
        ccr = sr & SR_X
        if v & sign:
            ccr |= SR_N
        if v == 0:
            ccr |= SR_Z
        if name in ("roxl", "roxr") and x_in:
            ccr |= SR_C
        return v, ccr

    c = 0
    x = x_in
    ovf = 0
    if name == "asl":
        for _ in range(cnt):
            old_sign = v & sign
            c = 1 if old_sign else 0
            x = c
            v = (v << 1) & m
            if (v & sign) != old_sign:
                ovf = 1
    elif name == "asr":
        sbit = v & sign
        for _ in range(cnt):
            c = v & 1
            x = c
            v = (v >> 1) | sbit
    elif name == "lsl":
        for _ in range(cnt):
            c = 1 if (v & sign) else 0
            x = c
            v = (v << 1) & m
    elif name == "lsr":
        for _ in range(cnt):
            c = v & 1
            x = c
            v >>= 1
    elif name == "rol":
        for _ in range(cnt):
            c = 1 if (v & sign) else 0
            v = ((v << 1) | c) & m
    elif name == "ror":
        for _ in range(cnt):
            c = v & 1
            v = (v >> 1) | (sign if c else 0)
    elif name == "roxl":
        for _ in range(cnt):
            new_c = 1 if (v & sign) else 0
            v = ((v << 1) | x) & m
            x = new_c
            c = new_c
    elif name == "roxr":
        for _ in range(cnt):
            new_c = v & 1
            v = (v >> 1) | (sign if x else 0)
            x = new_c
            c = new_c
    else:
        raise ValueError(f"unknown shift {name}")

    ccr = (SR_X if x else 0) | (SR_C if c else 0) | (SR_V if ovf else 0)
    if v & sign:
        ccr |= SR_N
    if v == 0:
        ccr |= SR_Z
    return v, ccr


def _bcd_add(a: int, b: int, x_in: int) -> tuple[int, int]:
    lo = (a & 0xF) + (b & 0xF) + x_in
    c_lo = 0
    if lo > 9:
        lo += 6
        c_lo = 1
    hi = (a >> 4) + (b >> 4) + c_lo
    carry = 0
    if hi > 9:
        hi += 6
        carry = 1
    res = ((hi & 0xF) << 4) | (lo & 0xF)
    return res, carry


def _bcd_sub(dst: int, src: int, x_in: int) -> tuple[int, int]:
    lo = (dst & 0xF) - (src & 0xF) - x_in
    b_lo = 0
    if lo < 0:
        lo += 10
        b_lo = 1
    hi = (dst >> 4) - (src >> 4) - b_lo
    borrow = 0
    if hi < 0:
        hi += 10
        borrow = 1
    res = ((hi & 0xF) << 4) | (lo & 0xF)
    return res, borrow


def _abcd_000(dst: int, src: int, x_in: int) -> tuple[int, int]:
    """68000 ABCD as the silicon computes it, including non-BCD digits and the
    "undefined" N/V flags (bit-exact against MAME's microcoded 68000 / SingleStepTests).

    Returns (result byte, CCR with X/N/V/C set; caller merges the sticky Z)."""
    unadj = dst + src + x_in
    res = (dst & 0xF) + (src & 0xF) + x_in
    res += (dst & 0xF0) + (src & 0xF0) + (0x06 if res > 0x09 else 0)
    res += 0x60 if res > 0x9F else 0
    ccr = (SR_X | SR_C) if res > 0xFF else 0
    if res & 0x80:
        ccr |= SR_N
    if ~unadj & res & 0x80:
        ccr |= SR_V
    return res & MASK8, ccr


def _sbcd_000(dst: int, src: int, x_in: int) -> tuple[int, int]:
    """68000 SBCD/NBCD (NBCD = SBCD with dst 0); see `_abcd_000`."""
    unadj = dst - src - x_in
    top = (dst & 0xF0) - (src & 0xF0) - (0x60 & (unadj >> 4))
    low = (dst & 0xF) - (src & 0xF) - x_in
    res = top + low - (0x06 if low < 0 else 0)
    ccr = (SR_X | SR_C) if (unadj & 0x100) or res < 0 else 0
    if res & 0x80:
        ccr |= SR_N
    if unadj & ~res & 0x80:
        ccr |= SR_V
    return res & MASK8, ccr


class Backend(Protocol):
    def evaluate(self, state: State, op: Op) -> Exit: ...


class Reference:
    """Direct Motorola 68000 architectural reference interpreter."""

    def evaluate(self, state: State, op: Op) -> Exit:
        pc = state.pc
        next_pc = (pc + op.size) & MASK32
        name = op.name
        sz = op.op_size

        if name == "nop":
            state.pc = next_pc
            state.retired += 1
            return Exit(pc, next_pc, name)

        if name == "illegal":
            raise Trap("illegal-instruction", op.word, VEC_ILLEGAL)

        if name == "line_a":
            raise Trap("line-a", op.imm, VEC_LINE_A)

        if name == "line_f":
            raise Trap("line-f", op.imm, VEC_LINE_F)

        if name == "stop":
            if not state.supervisor():
                raise Trap("privilege-violation", op.word, VEC_PRIVILEGE)
            state.set_sr(op.imm)
            state.pc = next_pc
            state.retired += 1
            state.halted = True
            return Exit(pc, next_pc, name, trap=("stop", op.imm))

        if name == "reset":
            if not state.supervisor():
                raise Trap("privilege-violation", op.word, VEC_PRIVILEGE)
            state.pc = next_pc
            state.retired += 1
            return Exit(pc, next_pc, name)

        if name == "trap":
            vec = VEC_TRAP_BASE + op.imm
            if state.take_exception(vec, next_pc):
                state.retired += 1
                return Exit(pc, state.pc, name)
            raise Trap(f"trap-{op.imm}", op.imm, vec)

        if name == "trapv":
            if state.sr & SR_V:
                if state.take_exception(VEC_TRAPV, next_pc):
                    state.retired += 1
                    return Exit(pc, state.pc, name)
                raise Trap("trapv", pc, VEC_TRAPV)
            state.pc = next_pc
            state.retired += 1
            return Exit(pc, next_pc, name)

        if name == "chk":
            assert op.src is not None
            bound, _ = _read_ea(state, op.src, 2)
            s_bound = sext(bound, 16)
            s_val = sext(state.d[op.reg], 16)
            # Z/V/C are "undefined": the 68000 clears V/C and sets Z from Dn.W; N=1 iff Dn<0.
            state.set_ccr((state.sr & SR_X) | (SR_N if s_val < 0 else 0) | (SR_Z if s_val == 0 else 0))
            if s_val < 0 or s_val > s_bound:
                if state.take_exception(VEC_CHK, next_pc):
                    state.retired += 1
                    return Exit(pc, state.pc, name)
                raise Trap("chk", s_val & MASK16, VEC_CHK)
            state.pc = next_pc
            state.retired += 1
            return Exit(pc, next_pc, name)

        if name == "moveq":
            state.d[op.reg] = op.imm & MASK32
            _flags_logic(state, op.imm, 4)

        elif name == "move":
            assert op.src is not None and op.dst is not None
            val, _ = _read_ea(state, op.src, sz)
            _write_ea(state, op.dst, sz, val)
            _flags_logic(state, val, sz)

        elif name == "movea":
            assert op.src is not None
            val, _ = _read_ea(state, op.src, sz)
            state.write_a(op.reg, sz, val)

        elif name == "lea":
            assert op.src is not None
            state.a[op.reg] = _compute_ea_addr(state, op.src, 4)

        elif name == "pea":
            assert op.src is not None
            addr = _compute_ea_addr(state, op.src, 4)
            state.push32(addr)

        elif name == "exg":
            if op.extra == 0x08:
                state.d[op.reg], state.d[op.reg2] = state.d[op.reg2], state.d[op.reg]
            elif op.extra == 0x09:
                state.a[op.reg], state.a[op.reg2] = state.a[op.reg2], state.a[op.reg]
            elif op.extra == 0x11:
                state.d[op.reg], state.a[op.reg2] = state.a[op.reg2], state.d[op.reg]
            else:
                raise Trap("illegal-instruction", op.word, VEC_ILLEGAL)

        elif name == "swap":
            v = state.d[op.reg]
            res = ((v & MASK16) << 16) | ((v >> 16) & MASK16)
            state.d[op.reg] = res
            _flags_logic(state, res, 4)

        elif name == "ext":
            if sz == 2:
                res = sext(state.d[op.reg] & MASK8, 8) & MASK16
                state.write_d(op.reg, 2, res)
                _flags_logic(state, res, 2)
            else:
                res = sext(state.d[op.reg] & MASK16, 16) & MASK32
                state.d[op.reg] = res
                _flags_logic(state, res, 4)

        elif name == "link":
            state.push32(state.a[op.reg])
            state.a[op.reg] = state.a[7]
            state.a[7] = (state.a[7] + op.imm) & MASK32

        elif name == "unlk":
            state.a[7] = state.a[op.reg]
            state.a[op.reg] = state.pop32()

        elif name == "movem":
            assert op.dst is not None
            ea = op.dst
            mask = op.imm
            if op.direction == 0:
                # Register to memory
                if ea.mode == 4:  # -(An): bit 0 = A7 .. bit 7 = A0, bit 8 = D7 .. bit 15 = D0
                    addr = state.a[ea.reg]
                    for bit in range(16):
                        if mask & (1 << bit):
                            idx = 15 - bit  # 15=A7..8=A0, 7=D7..0=D0
                            val = state.a[idx - 8] if idx >= 8 else state.d[idx]
                            addr = (addr - sz) & MASK32
                            state.write(addr, sz, val, "store")
                    state.a[ea.reg] = addr
                else:
                    addr = _compute_ea_addr(state, ea, sz)
                    for bit in range(16):
                        if mask & (1 << bit):
                            val = state.a[bit - 8] if bit >= 8 else state.d[bit]
                            state.write(addr, sz, val, "store")
                            addr = (addr + sz) & MASK32
            else:
                # Memory to register: bit 0 = D0 .. bit 7 = D7, bit 8 = A0 .. bit 15 = A7
                addr = state.a[ea.reg] if ea.mode == 3 else _compute_ea_addr(state, ea, sz)
                for bit in range(16):
                    if mask & (1 << bit):
                        val = state.read(addr, sz, "load")
                        if sz == 2:
                            val = sext(val, 16) & MASK32
                        if bit >= 8:
                            state.a[bit - 8] = val
                        else:
                            state.d[bit] = val
                        addr = (addr + sz) & MASK32
                if ea.mode == 3:
                    state.a[ea.reg] = addr

        elif name == "move_from_sr":
            assert op.dst is not None
            _write_ea(state, op.dst, 2, state.sr)

        elif name == "move_to_ccr":
            assert op.src is not None
            val, _ = _read_ea(state, op.src, 2)
            state.set_ccr(val)

        elif name == "move_to_sr":
            if not state.supervisor():
                raise Trap("privilege-violation", op.word, VEC_PRIVILEGE)
            assert op.src is not None
            val, _ = _read_ea(state, op.src, 2)
            state.set_sr(val)

        elif name == "move_usp":
            if not state.supervisor():
                raise Trap("privilege-violation", op.word, VEC_PRIVILEGE)
            if op.direction == 0:
                state.alt_sp = state.a[op.reg]
            else:
                state.a[op.reg] = state.alt_sp

        elif name in ("ori_ccr", "andi_ccr", "eori_ccr"):
            cur_ccr = state.sr & SR_CCR
            if name == "ori_ccr":
                state.set_ccr(cur_ccr | op.imm)
            elif name == "andi_ccr":
                state.set_ccr(cur_ccr & op.imm)
            else:
                state.set_ccr(cur_ccr ^ op.imm)

        elif name in ("ori_sr", "andi_sr", "eori_sr"):
            if not state.supervisor():
                raise Trap("privilege-violation", op.word, VEC_PRIVILEGE)
            if name == "ori_sr":
                state.set_sr(state.sr | op.imm)
            elif name == "andi_sr":
                state.set_sr(state.sr & op.imm)
            else:
                state.set_sr(state.sr ^ op.imm)

        elif name in ("add", "sub"):
            is_add = name == "add"
            if op.direction == 0:
                assert op.src is not None
                sval, _ = _read_ea(state, op.src, sz)
                dval = state.read_d(op.reg, sz)
                res = (dval + sval) if is_add else (dval - sval)
                state.write_d(op.reg, sz, res)
            else:
                assert op.dst is not None
                dval, addr = _read_ea(state, op.dst, sz)
                sval = state.read_d(op.reg, sz)
                res = (dval + sval) if is_add else (dval - sval)
                _write_ea(state, op.dst, sz, res, addr=addr)
            if is_add:
                _flags_add(state, dval, sval, res, sz)
            else:
                _flags_sub(state, dval, sval, res, sz)

        elif name in ("adda", "suba"):
            assert op.src is not None
            sval, _ = _read_ea(state, op.src, sz)
            if sz == 2:
                sval = sext(sval, 16)
            if name == "adda":
                state.a[op.reg] = (state.a[op.reg] + sval) & MASK32
            else:
                state.a[op.reg] = (state.a[op.reg] - sval) & MASK32

        elif name in ("addi", "subi", "addq", "subq"):
            assert op.dst is not None
            is_add = name in ("addi", "addq")
            if op.dst.is_addr_reg():
                # ADDQ/SUBQ to An: always 32-bit, no CCR flags!
                cur_a = state.a[op.dst.reg]
                state.a[op.dst.reg] = ((cur_a + op.imm) if is_add else (cur_a - op.imm)) & MASK32
            else:
                dval, addr = _read_ea(state, op.dst, sz)
                sval = op.imm & size_mask(sz)
                res = (dval + sval) if is_add else (dval - sval)
                _write_ea(state, op.dst, sz, res, addr=addr)
                if is_add:
                    _flags_add(state, dval, sval, res, sz)
                else:
                    _flags_sub(state, dval, sval, res, sz)

        elif name in ("addx", "subx"):
            x_in = 1 if (state.sr & SR_X) else 0
            if op.extra == 0:
                sval = state.read_d(op.reg2, sz)
                dval = state.read_d(op.reg, sz)
                res = (dval + sval + x_in) if name == "addx" else (dval - sval - x_in)
                state.write_d(op.reg, sz, res)
            else:
                src_ea = EA(mode=4, reg=op.reg2)
                dst_ea = EA(mode=4, reg=op.reg)
                sval, _ = _read_ea(state, src_ea, sz)
                dval, daddr = _read_ea(state, dst_ea, sz)
                res = (dval + sval + x_in) if name == "addx" else (dval - sval - x_in)
                _write_ea(state, dst_ea, sz, res, addr=daddr)
            if name == "addx":
                _flags_add(state, dval, sval, res, sz, x_in=x_in, sticky_z=True)
            else:
                _flags_sub(state, dval, sval, res, sz, x_in=x_in, sticky_z=True)

        elif name in ("cmp", "cmpi", "cmpa", "cmpm"):
            if name == "cmp":
                assert op.src is not None
                sval, _ = _read_ea(state, op.src, sz)
                dval = state.read_d(op.reg, sz)
                _flags_sub(state, dval, sval, dval - sval, sz, set_x=False)
            elif name == "cmpi":
                assert op.dst is not None
                dval, _ = _read_ea(state, op.dst, sz)
                sval = op.imm & size_mask(sz)
                _flags_sub(state, dval, sval, dval - sval, sz, set_x=False)
            elif name == "cmpa":
                assert op.src is not None
                sval, _ = _read_ea(state, op.src, sz)
                if sz == 2:
                    sval = sext(sval, 16) & MASK32
                dval = state.a[op.reg]
                _flags_sub(state, dval, sval, dval - sval, 4, set_x=False)
            else:  # cmpm (Ay)+, (Ax)+
                sval, _ = _read_ea(state, EA(mode=3, reg=op.reg2), sz)
                dval, _ = _read_ea(state, EA(mode=3, reg=op.reg), sz)
                _flags_sub(state, dval, sval, dval - sval, sz, set_x=False)

        elif name in ("neg", "negx"):
            assert op.dst is not None
            x_in = (1 if (state.sr & SR_X) else 0) if name == "negx" else 0
            dval, addr = _read_ea(state, op.dst, sz)
            res = 0 - dval - x_in
            _write_ea(state, op.dst, sz, res, addr=addr)
            _flags_sub(state, 0, dval, res, sz, x_in=x_in, sticky_z=(name == "negx"))

        elif name == "clr":
            assert op.dst is not None
            # On 68000, CLR reads the EA before writing 0 (so address errors still fire)
            _, addr = _read_ea(state, op.dst, sz)
            _write_ea(state, op.dst, sz, 0, addr=addr)
            state.set_ccr((state.sr & SR_X) | SR_Z)

        elif name == "tst":
            assert op.dst is not None
            val, _ = _read_ea(state, op.dst, sz)
            _flags_logic(state, val, sz)

        elif name == "tas":
            assert op.dst is not None
            val, addr = _read_ea(state, op.dst, 1)
            _flags_logic(state, val, 1)
            _write_ea(state, op.dst, 1, val | 0x80, addr=addr)

        elif name == "not":
            assert op.dst is not None
            val, addr = _read_ea(state, op.dst, sz)
            res = (~val) & size_mask(sz)
            _write_ea(state, op.dst, sz, res, addr=addr)
            _flags_logic(state, res, sz)

        elif name in ("and", "or"):
            if op.direction == 0:
                assert op.src is not None
                sval, _ = _read_ea(state, op.src, sz)
                dval = state.read_d(op.reg, sz)
                res = (dval & sval) if name == "and" else (dval | sval)
                state.write_d(op.reg, sz, res)
            else:
                assert op.dst is not None
                dval, addr = _read_ea(state, op.dst, sz)
                sval = state.read_d(op.reg, sz)
                res = (dval & sval) if name == "and" else (dval | sval)
                _write_ea(state, op.dst, sz, res, addr=addr)
            _flags_logic(state, res, sz)

        elif name == "eor":
            assert op.dst is not None
            dval, addr = _read_ea(state, op.dst, sz)
            sval = state.read_d(op.reg, sz)
            res = dval ^ sval
            _write_ea(state, op.dst, sz, res, addr=addr)
            _flags_logic(state, res, sz)

        elif name in ("andi", "ori", "eori"):
            assert op.dst is not None
            dval, addr = _read_ea(state, op.dst, sz)
            sval = op.imm & size_mask(sz)
            if name == "andi":
                res = dval & sval
            elif name == "ori":
                res = dval | sval
            else:
                res = dval ^ sval
            _write_ea(state, op.dst, sz, res, addr=addr)
            _flags_logic(state, res, sz)

        elif name in ("mulu", "muls"):
            assert op.src is not None
            sval, _ = _read_ea(state, op.src, 2)
            dval = state.d[op.reg] & MASK16
            if name == "muls":
                res = (sext(dval, 16) * sext(sval, 16)) & MASK32
            else:
                res = (dval * sval) & MASK32
            state.d[op.reg] = res
            _flags_logic(state, res, 4)

        elif name in ("divu", "divs"):
            assert op.src is not None
            sval, _ = _read_ea(state, op.src, 2)
            if sval == 0:
                if state.take_exception(VEC_ZERO_DIVIDE, next_pc):
                    state.retired += 1
                    return Exit(pc, state.pc, name)
                raise Trap("zero-divide", pc, VEC_ZERO_DIVIDE)
            if name == "divu":
                dividend = state.d[op.reg] & MASK32
                q, r = divmod(dividend, sval)
                if q > MASK16:
                    # Overflow: Dn unchanged, V=1, C=0, X unchanged (matches qemu-system-m68k).
                    # N/Z are "undefined": 68000 silicon (MAME microcode) leaves N=1 Z=0; we keep
                    # QEMU's N=0 so the four-way QEMU differential stays exact (docs §8).
                    state.set_ccr((state.sr & SR_X) | SR_V)
                else:
                    state.d[op.reg] = ((r & MASK16) << 16) | (q & MASK16)
                    _flags_logic(state, q, 2)
            else:
                dividend = sext(state.d[op.reg], 32)
                divisor = sext(sval, 16)
                # Truncate quotient toward zero; remainder has sign of dividend
                abs_q, abs_r = divmod(abs(dividend), abs(divisor))
                q = -abs_q if ((dividend < 0) != (divisor < 0)) else abs_q
                r = -abs_r if dividend < 0 else abs_r
                if q < -32768 or q > 32767:
                    state.set_ccr((state.sr & SR_X) | SR_V)    # see DIVU overflow note
                else:
                    state.d[op.reg] = ((r & MASK16) << 16) | (q & MASK16)
                    _flags_logic(state, q, 2)

        elif name in ("asl", "asr", "lsl", "lsr", "rol", "ror", "roxl", "roxr"):
            if op.extra == 2:
                assert op.dst is not None
                val, addr = _read_ea(state, op.dst, 2)
                res, ccr = _eval_shift(name, val, 1, 2, state.sr)
                _write_ea(state, op.dst, 2, res, addr=addr)
                state.set_ccr(ccr)
            else:
                cnt = (state.d[op.reg2] & 63) if op.extra == 1 else op.imm
                val = state.read_d(op.reg, sz)
                res, ccr = _eval_shift(name, val, cnt, sz, state.sr)
                state.write_d(op.reg, sz, res)
                state.set_ccr(ccr)

        elif name in ("btst", "bchg", "bclr", "bset"):
            assert op.dst is not None
            bit_raw = state.d[op.reg] if op.extra == 1 else op.imm
            if op.dst.is_data_reg():
                bit = bit_raw & 31
                val = state.d[op.dst.reg]
                was_set = bool(val & (1 << bit))
                if name == "bchg":
                    state.d[op.dst.reg] = val ^ (1 << bit)
                elif name == "bclr":
                    state.d[op.dst.reg] = val & ~(1 << bit)
                elif name == "bset":
                    state.d[op.dst.reg] = val | (1 << bit)
            else:
                bit = bit_raw & 7
                val, addr = _read_ea(state, op.dst, 1)
                was_set = bool(val & (1 << bit))
                if name == "bchg":
                    _write_ea(state, op.dst, 1, val ^ (1 << bit), addr=addr)
                elif name == "bclr":
                    _write_ea(state, op.dst, 1, val & ~(1 << bit), addr=addr)
                elif name == "bset":
                    _write_ea(state, op.dst, 1, val | (1 << bit), addr=addr)
            ccr = (state.sr & (SR_CCR & ~SR_Z)) | (0 if was_set else SR_Z)
            state.set_ccr(ccr)

        elif name == "movep":
            addr = (state.a[op.reg2] + op.imm) & MASK32
            if op.direction == 0:  # mem -> Dn
                if sz == 2:
                    v = (state.read_u8(addr) << 8) | state.read_u8((addr + 2) & MASK32)
                    state.write_d(op.reg, 2, v)
                else:
                    v = (
                        (state.read_u8(addr) << 24)
                        | (state.read_u8((addr + 2) & MASK32) << 16)
                        | (state.read_u8((addr + 4) & MASK32) << 8)
                        | state.read_u8((addr + 6) & MASK32)
                    )
                    state.d[op.reg] = v
            else:  # Dn -> mem
                v = state.d[op.reg]
                if sz == 2:
                    state.write_u8(addr, (v >> 8) & MASK8)
                    state.write_u8((addr + 2) & MASK32, v & MASK8)
                else:
                    state.write_u8(addr, (v >> 24) & MASK8)
                    state.write_u8((addr + 2) & MASK32, (v >> 16) & MASK8)
                    state.write_u8((addr + 4) & MASK32, (v >> 8) & MASK8)
                    state.write_u8((addr + 6) & MASK32, v & MASK8)

        elif name == "nbcd":
            assert op.dst is not None
            x_in = 1 if (state.sr & SR_X) else 0
            dval, addr = _read_ea(state, op.dst, 1)
            res, ccr = _sbcd_000(0, dval, x_in)
            _write_ea(state, op.dst, 1, res, addr=addr)
            if res == 0:
                ccr |= state.sr & SR_Z
            state.set_ccr(ccr)

        elif name in ("abcd", "sbcd"):
            x_in = 1 if (state.sr & SR_X) else 0
            if op.extra == 0:
                sval = state.read_d(op.reg2, 1)
                dval = state.read_d(op.reg, 1)
                res, ccr = _abcd_000(dval, sval, x_in) if name == "abcd" else _sbcd_000(dval, sval, x_in)
                state.write_d(op.reg, 1, res)
            else:
                src_ea = EA(mode=4, reg=op.reg2)
                dst_ea = EA(mode=4, reg=op.reg)
                sval, _ = _read_ea(state, src_ea, 1)
                dval, daddr = _read_ea(state, dst_ea, 1)
                res, ccr = _abcd_000(dval, sval, x_in) if name == "abcd" else _sbcd_000(dval, sval, x_in)
                _write_ea(state, dst_ea, 1, res, addr=daddr)
            if res == 0:
                ccr |= state.sr & SR_Z
            state.set_ccr(ccr)

        elif name == "scc":
            assert op.dst is not None
            val = 0xFF if eval_cc(op.cc, state.sr) else 0x00
            _write_ea(state, op.dst, 1, val)

        elif name == "bra":
            next_pc = (op.extra + op.imm) & MASK32

        elif name == "bsr":
            state.push32(next_pc)
            next_pc = (op.extra + op.imm) & MASK32

        elif name == "bcc":
            if eval_cc(op.cc, state.sr):
                next_pc = (op.extra + op.imm) & MASK32

        elif name == "dbcc":
            if not eval_cc(op.cc, state.sr):
                w = ((state.d[op.reg] & MASK16) - 1) & MASK16
                state.write_d(op.reg, 2, w)
                if w != MASK16:
                    next_pc = (op.extra + op.imm) & MASK32

        elif name == "jmp":
            assert op.dst is not None
            next_pc = _compute_ea_addr(state, op.dst, 4)

        elif name == "jsr":
            assert op.dst is not None
            target = _compute_ea_addr(state, op.dst, 4)
            state.push32(next_pc)
            next_pc = target

        elif name == "rts":
            next_pc = state.pop32()

        elif name == "rtr":
            ccr = state.pop16()
            next_pc = state.pop32()
            state.set_ccr(ccr)

        elif name == "rte":
            if not state.supervisor():
                raise Trap("privilege-violation", op.word, VEC_PRIVILEGE)
            new_sr = state.pop16()
            next_pc = state.pop32()
            state.set_sr(new_sr)

        else:
            raise Trap("illegal-instruction", op.word, VEC_ILLEGAL)

        state.pc = next_pc
        state.retired += 1
        return Exit(pc, next_pc, name)


_M040_MODULE = None


def _m040():
    """Lazily import the 68040 core (keeps the 68000 path free of it)."""
    global _M040_MODULE
    if _M040_MODULE is None:
        import m68k_040
        _M040_MODULE = m68k_040
    return _M040_MODULE


def _group0_exception(state: State, trap: Trap, pc: int) -> bool:
    """68000 bus/address error: 7-word group-0 frame (MC68000UM 6.3.9.1).

    SSP+0: status word = IR[15:5] | R/W(1=read)<<4 | I/N<<3 | FC; +2: access address;
    +6: IR; +8: SR; +10: PC.  The stacked PC of real silicon depends on how far the
    microcode had prefetched; this model stacks the instruction address + 2 (what the
    68000 stacks for faults on the first operand access of a one-word instruction).
    A fault while stacking the frame halts the CPU (double bus fault)."""
    try:
        handler = state.read_u32(trap.vector * 4, "exception-vector")
    except Trap:
        return False
    if handler == 0:
        return False
    try:
        ir = state.read_u16(pc, "instruction")
    except Trap:
        ir = 0
    kind = trap.reason.split("-", 1)[0]
    old_sr = state.sr
    fc = (4 if old_sr & SR_S else 0) | (2 if kind == "instruction" else 1)
    status = (ir & 0xFFE0) | (0 if kind == "store" else 0x10) | fc
    state.set_sr((old_sr | SR_S) & ~SR_T)
    try:
        state.push32((pc + 2) & MASK32)
        state.push16(old_sr)
        state.push16(ir)
        state.push32(trap.detail)
        state.push16(status)
    except Trap:
        state.halted = True
        return False
    state.pc = handler
    state.halted = False
    return True


def step(state: State, backend: Backend) -> Exit:
    """Execute one Motorola 68000 instruction with precise fault & exception semantics."""
    if state.cpu_model != "68000":
        return _m040().step(state)
    pc = state.pc
    snap_d = list(state.d)
    snap_a = list(state.a)
    snap_sr = state.sr
    snap_alt = state.alt_sp
    snap_pc = state.pc
    try:
        op = decode(lambda a: state.read_u16(a, "instruction"), pc)
        return backend.evaluate(state, op)
    except Trap as trap:
        # Restore architectural state on fault before optional 68000 exception dispatch
        state.d[:] = snap_d
        state.a[:] = snap_a
        state.sr = snap_sr
        state.alt_sp = snap_alt
        state.pc = snap_pc
        if trap.vector in (VEC_BUS_ERROR, VEC_ADDR_ERROR) and state.dispatch_exceptions:
            if _group0_exception(state, trap, pc):
                state.retired += 1
                return Exit(pc, state.pc, trap.reason)
            return Exit(pc, pc, "trap", trap=(trap.reason, trap.detail))
        if trap.vector is not None and state.take_exception(trap.vector, pc):
            state.retired += 1
            return Exit(pc, state.pc, trap.reason)
        return Exit(pc, pc, "trap", trap=(trap.reason, trap.detail))


def run(state: State, backend: Backend, *, budget: int) -> Exit:
    """Run Motorola 68000 instructions until a trap/STOP or `budget` instructions retire."""
    if state.cpu_model != "68000":
        return _m040().run(state, budget)
    for _ in range(budget):
        ex = step(state, backend)
        if ex.trap:
            return ex
    raise RuntimeError("guest instruction budget exhausted")
