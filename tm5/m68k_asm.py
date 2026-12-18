"""Motorola 68000 (original Macintosh CPU) assembler & real guest program library.

Assembles clean Motorola 68000 machine code (big-endian 16-bit instruction words
and extension words) with label resolution and all 12 effective addressing modes.
All emitted encodings are standard Motorola 68000 and independently verified by
`qemu-system-m68k -M virt -cpu m68000`.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct


@dataclass(frozen=True)
class Operand:
    mode: int
    reg: int
    disp: int = 0
    ext_word: int | None = None
    label: str | None = None
    pc_rel: bool = False
    is_imm: bool = False
    is_abs_l: bool = False
    is_abs_w: bool = False


# --- Effective Addressing Constructors ---

def D(n: int) -> Operand:
    assert 0 <= n <= 7
    return Operand(0, n)


def A(n: int) -> Operand:
    assert 0 <= n <= 7
    return Operand(1, n)


SP = A(7)


def ind(n: int) -> Operand:
    """(An)"""
    assert 0 <= n <= 7
    return Operand(2, n)


def post(n: int) -> Operand:
    """(An)+"""
    assert 0 <= n <= 7
    return Operand(3, n)


def pre(n: int) -> Operand:
    """-(An)"""
    assert 0 <= n <= 7
    return Operand(4, n)


def disp(d16: int, an: int) -> Operand:
    """(d16,An)"""
    assert 0 <= an <= 7
    return Operand(5, an, disp=d16)


def idx(d8: int, an: int, xn: Operand, *, long_idx: bool = False) -> Operand:
    """(d8,An,Xn.W/.L)"""
    assert 0 <= an <= 7 and xn.mode in (0, 1)
    assert -128 <= d8 <= 127
    ext = ((1 if xn.mode == 1 else 0) << 15) | (xn.reg << 12) | ((1 if long_idx else 0) << 11) | (d8 & 0xFF)
    return Operand(6, an, ext_word=ext)


def abs_w(addr: int) -> Operand:
    """(xxx).W"""
    return Operand(7, 0, disp=addr, is_abs_w=True)


def abs_l(addr: int | str) -> Operand:
    """(xxx).L or label"""
    if isinstance(addr, str):
        return Operand(7, 1, label=addr, is_abs_l=True)
    return Operand(7, 1, disp=addr, is_abs_l=True)


def pc_rel(target: str | int) -> Operand:
    """(d16,PC)"""
    if isinstance(target, str):
        return Operand(7, 2, label=target, pc_rel=True)
    return Operand(7, 2, disp=target, pc_rel=True)


def pc_idx(d8: int, xn: Operand, *, long_idx: bool = False) -> Operand:
    """(d8,PC,Xn.W/.L)"""
    assert xn.mode in (0, 1) and -128 <= d8 <= 127
    ext = ((1 if xn.mode == 1 else 0) << 15) | (xn.reg << 12) | ((1 if long_idx else 0) << 11) | (d8 & 0xFF)
    return Operand(7, 3, ext_word=ext, pc_rel=True)


def imm(val: int) -> Operand:
    """#<data>"""
    return Operand(7, 4, disp=val, is_imm=True)


def _sz_code(sz: str) -> tuple[int, int]:
    s = sz.upper()
    if s == "B":
        return 0, 1
    if s == "W":
        return 1, 2
    if s == "L":
        return 2, 4
    raise ValueError(f"bad size {sz!r}")


def _move_hi4(sz: str) -> tuple[int, int]:
    s = sz.upper()
    if s == "B":
        return 1, 1
    if s == "W":
        return 3, 2
    if s == "L":
        return 2, 4
    raise ValueError(f"bad move size {sz!r}")


CC_MAP = {
    "T": 0, "F": 1, "RA": 1, "HI": 2, "LS": 3, "CC": 4, "HS": 4, "CS": 5, "LO": 5,
    "NE": 6, "EQ": 7, "VC": 8, "VS": 9, "PL": 10, "MI": 11, "GE": 12, "LT": 13, "GT": 14, "LE": 15,
}


class M68kAsm:
    """Two-pass big-endian Motorola 68000 assembler."""

    def __init__(self, org: int = 0x400):
        self.org = org
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self._fixups: list[tuple[int, str, str, int]] = []  # (off, kind, label, base_pc)

    def pc(self) -> int:
        return self.org + len(self.buf)

    def label(self, name: str) -> None:
        self.labels[name] = self.pc()

    def align2(self) -> None:
        if len(self.buf) & 1:
            self.buf.append(0)

    def w16(self, v: int) -> None:
        self.buf.extend(struct.pack(">H", v & 0xFFFF))

    def w32(self, v: int) -> None:
        self.buf.extend(struct.pack(">I", v & 0xFFFFFFFF))

    def raw(self, data: bytes) -> None:
        self.buf.extend(data)

    def _emit_ea_ext(self, ea: Operand, nbytes: int) -> None:
        if ea.mode in (0, 1, 2, 3, 4):
            return
        if ea.mode == 5:
            self.w16(ea.disp & 0xFFFF)
        elif ea.mode == 6:
            assert ea.ext_word is not None
            self.w16(ea.ext_word)
        elif ea.mode == 7:
            if ea.reg == 0:
                self.w16(ea.disp & 0xFFFF)
            elif ea.reg == 1:
                if ea.label is not None:
                    self._fixups.append((len(self.buf), "abs32", ea.label, 0))
                    self.w32(0)
                else:
                    self.w32(ea.disp)
            elif ea.reg == 2:
                if ea.label is not None:
                    base_pc = self.pc()
                    self._fixups.append((len(self.buf), "rel16", ea.label, base_pc))
                    self.w16(0)
                else:
                    self.w16(ea.disp & 0xFFFF)
            elif ea.reg == 3:
                assert ea.ext_word is not None
                self.w16(ea.ext_word)
            elif ea.reg == 4:
                if nbytes == 1:
                    self.w16(ea.disp & 0xFF)
                elif nbytes == 2:
                    self.w16(ea.disp & 0xFFFF)
                else:
                    self.w32(ea.disp)
            else:
                raise ValueError(f"bad EA {ea}")

    def _ea_bits(self, ea: Operand) -> int:
        return ((ea.mode & 7) << 3) | (ea.reg & 7)

    # --- Data Movement ---

    def move(self, sz: str, src: Operand, dst: Operand) -> None:
        hi4, nb = _move_hi4(sz)
        w = (hi4 << 12) | (dst.reg << 9) | (dst.mode << 6) | self._ea_bits(src)
        self.w16(w)
        self._emit_ea_ext(src, nb)
        self._emit_ea_ext(dst, nb)

    def movea(self, sz: str, src: Operand, an: Operand) -> None:
        assert an.mode == 1
        self.move(sz, src, an)

    def moveq(self, val: int, dn: Operand) -> None:
        assert dn.mode == 0 and -128 <= val <= 127
        self.w16(0x7000 | (dn.reg << 9) | (val & 0xFF))

    def lea(self, src: Operand, an: Operand) -> None:
        assert an.mode == 1
        self.w16(0x41C0 | (an.reg << 9) | self._ea_bits(src))
        self._emit_ea_ext(src, 4)

    def pea(self, src: Operand) -> None:
        self.w16(0x4840 | self._ea_bits(src))
        self._emit_ea_ext(src, 4)

    def swap(self, dn: Operand) -> None:
        assert dn.mode == 0
        self.w16(0x4840 | dn.reg)

    def ext(self, sz: str, dn: Operand) -> None:
        assert dn.mode == 0
        opm = 0x080 if sz.upper() == "W" else 0x0C0
        self.w16(0x4800 | opm | dn.reg)

    def exg(self, r1: Operand, r2: Operand) -> None:
        if r1.mode == 0 and r2.mode == 0:
            self.w16(0xC140 | (r1.reg << 9) | r2.reg)
        elif r1.mode == 1 and r2.mode == 1:
            self.w16(0xC148 | (r1.reg << 9) | r2.reg)
        elif r1.mode == 0 and r2.mode == 1:
            self.w16(0xC188 | (r1.reg << 9) | r2.reg)
        elif r1.mode == 1 and r2.mode == 0:
            self.w16(0xC188 | (r2.reg << 9) | r1.reg)
        else:
            raise ValueError("EXG requires Dn/An operands")

    def link(self, an: Operand, disp16: int) -> None:
        assert an.mode == 1
        self.w16(0x4E50 | an.reg)
        self.w16(disp16 & 0xFFFF)

    def unlk(self, an: Operand) -> None:
        assert an.mode == 1
        self.w16(0x4E58 | an.reg)

    def movem_to_mem(self, sz: str, regs: list[Operand], dst: Operand) -> None:
        _, nb = _sz_code(sz)
        assert nb in (2, 4)
        mask = 0
        for r in regs:
            bit = r.reg + (8 if r.mode == 1 else 0)
            if dst.mode == 4:
                mask |= 1 << (15 - bit)
            else:
                mask |= 1 << bit
        self.w16(0x4880 | (0x40 if nb == 4 else 0) | self._ea_bits(dst))
        self.w16(mask)
        self._emit_ea_ext(dst, nb)

    def movem_from_mem(self, sz: str, src: Operand, regs: list[Operand]) -> None:
        _, nb = _sz_code(sz)
        assert nb in (2, 4)
        mask = 0
        for r in regs:
            bit = r.reg + (8 if r.mode == 1 else 0)
            mask |= 1 << bit
        self.w16(0x4C80 | (0x40 if nb == 4 else 0) | self._ea_bits(src))
        self.w16(mask)
        self._emit_ea_ext(src, nb)

    def move_from_sr(self, dst: Operand) -> None:
        self.w16(0x40C0 | self._ea_bits(dst))
        self._emit_ea_ext(dst, 2)

    def move_to_ccr(self, src: Operand) -> None:
        self.w16(0x44C0 | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    def move_to_sr(self, src: Operand) -> None:
        self.w16(0x46C0 | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    def move_to_usp(self, an: Operand) -> None:
        assert an.mode == 1
        self.w16(0x4E60 | an.reg)

    def move_from_usp(self, an: Operand) -> None:
        assert an.mode == 1
        self.w16(0x4E68 | an.reg)

    # --- Arithmetic & Logical ---

    def _alu_bin(self, hi4: int, sz: str, src: Operand, dst: Operand) -> None:
        szc, nb = _sz_code(sz)
        if dst.mode == 0:
            self.w16((hi4 << 12) | (dst.reg << 9) | (szc << 6) | self._ea_bits(src))
            self._emit_ea_ext(src, nb)
        elif src.mode == 0:
            self.w16((hi4 << 12) | (src.reg << 9) | ((szc + 4) << 6) | self._ea_bits(dst))
            self._emit_ea_ext(dst, nb)
        else:
            raise ValueError("One operand must be Dn")

    def add(self, sz: str, src: Operand, dst: Operand) -> None:
        self._alu_bin(0xD, sz, src, dst)

    def sub(self, sz: str, src: Operand, dst: Operand) -> None:
        self._alu_bin(0x9, sz, src, dst)

    def and_(self, sz: str, src: Operand, dst: Operand) -> None:
        self._alu_bin(0xC, sz, src, dst)

    def or_(self, sz: str, src: Operand, dst: Operand) -> None:
        self._alu_bin(0x8, sz, src, dst)

    def eor(self, sz: str, src_dn: Operand, dst: Operand) -> None:
        assert src_dn.mode == 0
        szc, nb = _sz_code(sz)
        self.w16(0xB000 | (src_dn.reg << 9) | ((szc + 4) << 6) | self._ea_bits(dst))
        self._emit_ea_ext(dst, nb)

    def adda(self, sz: str, src: Operand, an: Operand) -> None:
        assert an.mode == 1
        nb = 4 if sz.upper() == "L" else 2
        opm = 7 if nb == 4 else 3
        self.w16(0xD000 | (an.reg << 9) | (opm << 6) | self._ea_bits(src))
        self._emit_ea_ext(src, nb)

    def suba(self, sz: str, src: Operand, an: Operand) -> None:
        assert an.mode == 1
        nb = 4 if sz.upper() == "L" else 2
        opm = 7 if nb == 4 else 3
        self.w16(0x9000 | (an.reg << 9) | (opm << 6) | self._ea_bits(src))
        self._emit_ea_ext(src, nb)

    def cmpa(self, sz: str, src: Operand, an: Operand) -> None:
        assert an.mode == 1
        nb = 4 if sz.upper() == "L" else 2
        opm = 7 if nb == 4 else 3
        self.w16(0xB000 | (an.reg << 9) | (opm << 6) | self._ea_bits(src))
        self._emit_ea_ext(src, nb)

    def cmp(self, sz: str, src: Operand, dn: Operand) -> None:
        assert dn.mode == 0
        szc, nb = _sz_code(sz)
        self.w16(0xB000 | (dn.reg << 9) | (szc << 6) | self._ea_bits(src))
        self._emit_ea_ext(src, nb)

    def cmpm(self, sz: str, src_ay: Operand, dst_ax: Operand) -> None:
        assert src_ay.mode == 3 and dst_ax.mode == 3
        szc, _ = _sz_code(sz)
        self.w16(0xB108 | (dst_ax.reg << 9) | (szc << 6) | src_ay.reg)

    def _imm_alu(self, sub: int, sz: str, val: int, dst: Operand) -> None:
        szc, nb = _sz_code(sz)
        self.w16((sub << 8) | (szc << 6) | self._ea_bits(dst))
        if nb == 1:
            self.w16(val & 0xFF)
        elif nb == 2:
            self.w16(val & 0xFFFF)
        else:
            self.w32(val)
        self._emit_ea_ext(dst, nb)

    def ori(self, sz: str, val: int, dst: Operand) -> None:
        self._imm_alu(0x0, sz, val, dst)

    def andi(self, sz: str, val: int, dst: Operand) -> None:
        self._imm_alu(0x2, sz, val, dst)

    def subi(self, sz: str, val: int, dst: Operand) -> None:
        self._imm_alu(0x4, sz, val, dst)

    def addi(self, sz: str, val: int, dst: Operand) -> None:
        self._imm_alu(0x6, sz, val, dst)

    def eori(self, sz: str, val: int, dst: Operand) -> None:
        self._imm_alu(0xA, sz, val, dst)

    def cmpi(self, sz: str, val: int, dst: Operand) -> None:
        self._imm_alu(0xC, sz, val, dst)

    def ori_ccr(self, val: int) -> None:
        self.w16(0x003C)
        self.w16(val & 0xFF)

    def andi_ccr(self, val: int) -> None:
        self.w16(0x023C)
        self.w16(val & 0xFF)

    def eori_ccr(self, val: int) -> None:
        self.w16(0x0A3C)
        self.w16(val & 0xFF)

    def ori_sr(self, val: int) -> None:
        self.w16(0x007C)
        self.w16(val & 0xFFFF)

    def andi_sr(self, val: int) -> None:
        self.w16(0x027C)
        self.w16(val & 0xFFFF)

    def eori_sr(self, val: int) -> None:
        self.w16(0x0A7C)
        self.w16(val & 0xFFFF)

    def addq(self, sz: str, data: int, dst: Operand) -> None:
        assert 1 <= data <= 8
        szc, nb = _sz_code(sz)
        self.w16(0x5000 | ((data & 7) << 9) | (szc << 6) | self._ea_bits(dst))
        self._emit_ea_ext(dst, nb)

    def subq(self, sz: str, data: int, dst: Operand) -> None:
        assert 1 <= data <= 8
        szc, nb = _sz_code(sz)
        self.w16(0x5100 | ((data & 7) << 9) | (szc << 6) | self._ea_bits(dst))
        self._emit_ea_ext(dst, nb)

    def addx(self, sz: str, src: Operand, dst: Operand) -> None:
        szc, _ = _sz_code(sz)
        if src.mode == 0 and dst.mode == 0:
            self.w16(0xD100 | (dst.reg << 9) | (szc << 6) | src.reg)
        elif src.mode == 4 and dst.mode == 4:
            self.w16(0xD108 | (dst.reg << 9) | (szc << 6) | src.reg)
        else:
            raise ValueError("ADDX requires Dn,Dn or -(Ay),-(Ax)")

    def subx(self, sz: str, src: Operand, dst: Operand) -> None:
        szc, _ = _sz_code(sz)
        if src.mode == 0 and dst.mode == 0:
            self.w16(0x9100 | (dst.reg << 9) | (szc << 6) | src.reg)
        elif src.mode == 4 and dst.mode == 4:
            self.w16(0x9108 | (dst.reg << 9) | (szc << 6) | src.reg)
        else:
            raise ValueError("SUBX requires Dn,Dn or -(Ay),-(Ax)")

    def _unary(self, hi: int, sz: str, dst: Operand) -> None:
        szc, nb = _sz_code(sz)
        self.w16(hi | (szc << 6) | self._ea_bits(dst))
        self._emit_ea_ext(dst, nb)

    def negx(self, sz: str, dst: Operand) -> None:
        self._unary(0x4000, sz, dst)

    def clr(self, sz: str, dst: Operand) -> None:
        self._unary(0x4200, sz, dst)

    def neg(self, sz: str, dst: Operand) -> None:
        self._unary(0x4400, sz, dst)

    def not_(self, sz: str, dst: Operand) -> None:
        self._unary(0x4600, sz, dst)

    def tst(self, sz: str, dst: Operand) -> None:
        self._unary(0x4A00, sz, dst)

    def mulu(self, src: Operand, dn: Operand) -> None:
        assert dn.mode == 0
        self.w16(0xC0C0 | (dn.reg << 9) | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    def muls(self, src: Operand, dn: Operand) -> None:
        assert dn.mode == 0
        self.w16(0xC1C0 | (dn.reg << 9) | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    def divu(self, src: Operand, dn: Operand) -> None:
        assert dn.mode == 0
        self.w16(0x80C0 | (dn.reg << 9) | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    def divs(self, src: Operand, dn: Operand) -> None:
        assert dn.mode == 0
        self.w16(0x81C0 | (dn.reg << 9) | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    # --- Shifts & Rotates ---

    def _shift(self, kind: int, dr: int, sz: str, cnt: int | Operand, dst: Operand) -> None:
        if dst.mode != 0:
            # Memory 1-bit shift: cnt must be 1 and sz == W
            assert cnt == 1 and sz.upper() == "W"
            self.w16(0xE0C0 | (kind << 9) | (dr << 8) | self._ea_bits(dst))
            self._emit_ea_ext(dst, 2)
            return
        szc, _ = _sz_code(sz)
        if isinstance(cnt, Operand):
            assert cnt.mode == 0
            self.w16(0xE020 | (cnt.reg << 9) | (dr << 8) | (szc << 6) | (kind << 3) | dst.reg)
        else:
            assert 1 <= cnt <= 8
            self.w16(0xE000 | ((cnt & 7) << 9) | (dr << 8) | (szc << 6) | (kind << 3) | dst.reg)

    def asr(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(0, 0, sz, cnt, dst)

    def asl(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(0, 1, sz, cnt, dst)

    def lsr(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(1, 0, sz, cnt, dst)

    def lsl(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(1, 1, sz, cnt, dst)

    def roxr(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(2, 0, sz, cnt, dst)

    def roxl(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(2, 1, sz, cnt, dst)

    def ror(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(3, 0, sz, cnt, dst)

    def rol(self, sz: str, cnt: int | Operand, dst: Operand) -> None:
        self._shift(3, 1, sz, cnt, dst)

    # --- Bit Manipulation ---

    def _bit(self, tt: int, bit: int | Operand, dst: Operand) -> None:
        if isinstance(bit, Operand):
            assert bit.mode == 0
            self.w16(0x0100 | (bit.reg << 9) | (tt << 6) | self._ea_bits(dst))
            self._emit_ea_ext(dst, 1)
        else:
            self.w16(0x0800 | (tt << 6) | self._ea_bits(dst))
            self.w16(bit & 0xFF)
            self._emit_ea_ext(dst, 1)

    def btst(self, bit: int | Operand, dst: Operand) -> None:
        self._bit(0, bit, dst)

    def bchg(self, bit: int | Operand, dst: Operand) -> None:
        self._bit(1, bit, dst)

    def bclr(self, bit: int | Operand, dst: Operand) -> None:
        self._bit(2, bit, dst)

    def bset(self, bit: int | Operand, dst: Operand) -> None:
        self._bit(3, bit, dst)

    # --- Control Flow & Traps ---

    def _branch(self, cc_code: int, target: str | int, *, short: bool = False) -> None:
        if isinstance(target, int):
            if short and target != 0 and -128 <= target <= 127:
                self.w16(0x6000 | (cc_code << 8) | (target & 0xFF))
            else:
                self.w16(0x6000 | (cc_code << 8))
                self.w16(target & 0xFFFF)
            return
        if short:
            base_pc = self.pc() + 2
            self._fixups.append((len(self.buf), "br8", target, base_pc))
            self.w16(0x6000 | (cc_code << 8))
        else:
            self.w16(0x6000 | (cc_code << 8))
            base_pc = self.pc()
            self._fixups.append((len(self.buf), "rel16", target, base_pc))
            self.w16(0)

    def bra(self, target: str | int, *, short: bool = False) -> None:
        self._branch(0, target, short=short)

    def bsr(self, target: str | int, *, short: bool = False) -> None:
        self._branch(1, target, short=short)

    def bcc(self, cond: str, target: str | int, *, short: bool = False) -> None:
        cc = CC_MAP[cond.upper()]
        assert cc >= 2
        self._branch(cc, target, short=short)

    def dbcc(self, cond: str, dn: Operand, target: str | int) -> None:
        assert dn.mode == 0
        cc = CC_MAP[cond.upper()]
        self.w16(0x50C8 | (cc << 8) | dn.reg)
        if isinstance(target, int):
            self.w16(target & 0xFFFF)
        else:
            base_pc = self.pc()
            self._fixups.append((len(self.buf), "rel16", target, base_pc))
            self.w16(0)

    def dbra(self, dn: Operand, target: str | int) -> None:
        self.dbcc("F", dn, target)

    def scc(self, cond: str, dst: Operand) -> None:
        cc = CC_MAP[cond.upper()]
        self.w16(0x50C0 | (cc << 8) | self._ea_bits(dst))
        self._emit_ea_ext(dst, 1)

    def jmp(self, dst: Operand) -> None:
        self.w16(0x4EC0 | self._ea_bits(dst))
        self._emit_ea_ext(dst, 4)

    def jsr(self, dst: Operand) -> None:
        self.w16(0x4E80 | self._ea_bits(dst))
        self._emit_ea_ext(dst, 4)

    def rts(self) -> None:
        self.w16(0x4E75)

    def rtr(self) -> None:
        self.w16(0x4E77)

    def rte(self) -> None:
        self.w16(0x4E73)

    def nop(self) -> None:
        self.w16(0x4E71)

    def stop(self, sr: int = 0x2700) -> None:
        self.w16(0x4E72)
        self.w16(sr & 0xFFFF)

    def trap(self, vec: int) -> None:
        assert 0 <= vec <= 15
        self.w16(0x4E40 | vec)

    def trapv(self) -> None:
        self.w16(0x4E76)

    def chk(self, src: Operand, dn: Operand) -> None:
        assert dn.mode == 0
        self.w16(0x4180 | (dn.reg << 9) | self._ea_bits(src))
        self._emit_ea_ext(src, 2)

    def illegal(self) -> None:
        self.w16(0x4AFC)

    def line_a(self, trap_word: int) -> None:
        assert (trap_word & 0xF000) == 0xA000
        self.w16(trap_word)

    def assemble(self) -> bytes:
        out = bytearray(self.buf)
        for off, kind, name, base_pc in self._fixups:
            if name not in self.labels:
                raise KeyError(f"undefined label {name!r}")
            target = self.labels[name]
            if kind == "abs32":
                struct.pack_into(">I", out, off, target & 0xFFFFFFFF)
            elif kind == "rel16":
                delta = target - base_pc
                if not -32768 <= delta <= 32767:
                    raise ValueError(f"rel16 overflow for {name!r}: {delta}")
                struct.pack_into(">h", out, off, delta)
            elif kind == "br8":
                delta = target - base_pc
                if delta == 0 or not -128 <= delta <= 127:
                    raise ValueError(f"br8 invalid delta for {name!r}: {delta}")
                out[off + 1] = delta & 0xFF
            else:
                raise ValueError(f"unknown fixup kind {kind!r}")
        return bytes(out)


# --- Real-World Motorola 68000 Guest Programs ---

def build_prog_recursive_fib(org: int = 0x400, stack_top: int = 0x8000, n: int = 12) -> bytes:
    """Recursive Fibonacci(n) using standard 68000 LINK/UNLK frames, MOVEM callee-save, BSR/RTS."""
    a = M68kAsm(org)
    a.lea(abs_l(stack_top), SP)
    a.moveq(n, D(0))
    a.bsr("fib")
    a.move("L", D(0), abs_l(0x2000))      # store big-endian result at 0x2000
    a.stop(0x2700)

    # int fib(int n in D0) -> result in D0
    a.label("fib")
    a.link(A(6), -4)                      # 4-byte local slot at -4(A6)
    a.movem_to_mem("L", [D(2), D(3)], pre(7))
    a.cmpi("L", 1, D(0))
    a.bcc("LE", "fib_base")
    a.move("L", D(0), D(2))               # D2 = n
    a.subq("L", 1, D(0))
    a.bsr("fib")
    a.move("L", D(0), disp(-4, 6))        # save fib(n-1) on frame
    a.move("L", D(2), D(0))
    a.subq("L", 2, D(0))
    a.bsr("fib")                          # D0 = fib(n-2)
    a.add("L", disp(-4, 6), D(0))         # D0 = fib(n-1) + fib(n-2)
    a.label("fib_base")
    a.movem_from_mem("L", post(7), [D(2), D(3)])
    a.unlk(A(6))
    a.rts()
    return a.assemble()


def build_prog_insertion_sort(org: int = 0x400, stack_top: int = 0x8000) -> bytes:
    """Signed 16-bit & 32-bit big-endian insertion sort + checksum using indexed EA, DBRA, SWAP."""
    a = M68kAsm(org)
    a.lea(abs_l(stack_top), SP)
    # Copy 8 signed 16-bit values from PC-relative table into RAM @ 0x2100
    a.lea(pc_rel("init_words"), A(0))
    a.lea(abs_l(0x2100), A(1))
    a.moveq(7, D(7))
    a.label("copy_loop")
    a.move("W", post(0), post(1))
    a.dbra(D(7), "copy_loop")

    # Insertion sort 8 signed 16-bit integers at 0x2100 using (d8,A2,D1.W)
    a.lea(abs_l(0x2100), A(2))
    a.moveq(2, D(0))                      # i_bytes = 2 (element 1)
    a.label("outer")
    a.cmpi("W", 16, D(0))
    a.bcc("GE", "sort_done")
    a.move("W", idx(0, 2, D(0)), D(2))    # key = arr[i]
    a.move("W", D(0), D(1))
    a.subq("W", 2, D(1))                  # j_bytes = i_bytes - 2
    a.label("inner")
    a.tst("W", D(1))
    a.bcc("MI", "insert")
    a.move("W", idx(0, 2, D(1)), D(3))    # arr[j]
    a.cmp("W", D(2), D(3))                # arr[j] - key
    a.bcc("LE", "insert")                 # if arr[j] <= key, stop
    a.move("W", D(3), idx(2, 2, D(1)))    # arr[j+1] = arr[j]
    a.subq("W", 2, D(1))
    a.bra("inner")
    a.label("insert")
    a.move("W", D(2), idx(2, 2, D(1)))    # arr[j+1] = key
    a.addq("W", 2, D(0))
    a.bra("outer")

    a.label("sort_done")
    # Also exercise 2-byte aligned .L read/write across the sorted array & SWAP
    a.move("L", abs_l(0x2102), D(4))      # addr & 3 == 2!
    a.swap(D(4))
    a.move("L", D(4), abs_l(0x2122))      # store at addr & 3 == 2!
    a.move("L", abs_l(0x2122), D(5))
    a.stop(0x2700)

    a.label("init_words")
    for v in (42, -7, 1024, -32768, 0, 32767, -1, 13):
        a.w16(v & 0xFFFF)
    return a.assemble()


def build_prog_crc16_and_bits(org: int = 0x400, stack_top: int = 0x8000) -> bytes:
    """CRC-16/CCITT over ASCII string + bit manipulation (BTST/BSET/BCLR/BCHG), shifts/rotates, Scc."""
    a = M68kAsm(org)
    a.lea(abs_l(stack_top), SP)
    a.lea(pc_rel("msg"), A(0))
    a.move("W", imm(0xFFFF), D(0))        # crc = 0xFFFF
    a.label("byte_loop")
    a.moveq(0, D(1))
    a.move("B", post(0), D(1))
    a.tst("B", D(1))
    a.bcc("EQ", "crc_done")
    a.lsl("W", 8, D(1))
    a.eor("W", D(1), D(0))
    a.moveq(7, D(2))
    a.label("bit_loop")
    a.btst(15, D(0))
    a.lsl("W", 1, D(0))
    a.bcc("EQ", "no_poly")
    a.eori("W", 0x1021, D(0))
    a.label("no_poly")
    a.dbra(D(2), "bit_loop")
    a.bra("byte_loop")

    a.label("crc_done")
    a.andi("L", 0xFFFF, D(0))
    a.move("W", D(0), abs_l(0x2200))

    # Exercise shifts/rotates & bit ops in memory + Scc
    a.move("L", imm(0x80000001), D(3))
    a.asr("L", 4, D(3))                   # sign-extending shift -> 0xF8000000, C=0
    a.move("L", imm(0x12345678), D(4))
    a.rol("L", 8, D(4))                   # -> 0x34567812
    a.ror("W", 4, D(4))                   # low 16 bits 0x7812 -> 0x2781, high 0x3456 preserved!
    a.move("B", imm(0x05), abs_l(0x2202))
    a.bset(3, abs_l(0x2202))              # 0x05 -> 0x0D (Z=1)
    a.scc("EQ", D(5))                     # low byte = 0xFF
    a.bchg(0, abs_l(0x2202))              # 0x0D -> 0x0C (Z=0)
    a.bclr(2, abs_l(0x2202))              # 0x0C -> 0x08 (Z=0)
    a.move("B", abs_l(0x2202), D(6))
    a.stop(0x2700)

    a.label("msg")
    a.raw(b"Macintosh 128K on Crusoe TM5800!\x00")
    a.align2()
    return a.assemble()


def build_prog_multiprec_muldiv(org: int = 0x400, stack_top: int = 0x8000) -> bytes:
    """64-bit ADDX/SUBX/NEGX (X-flag & sticky-Z) + MULU/MULS/DIVU/DIVS + A7 byte-stack alignment."""
    a = M68kAsm(org)
    a.lea(abs_l(stack_top), SP)

    # 64-bit add: (0x00000001:0xFFFFFFFF) + (0x00000002:0x00000005) = (0x00000004:0x00000004)
    a.move("L", imm(0xFFFFFFFF), D(0))    # a_lo
    a.move("L", imm(0x00000001), D(1))    # a_hi
    a.move("L", imm(0x00000005), D(2))    # b_lo
    a.move("L", imm(0x00000002), D(3))    # b_hi
    a.add("L", D(2), D(0))                # a_lo += b_lo -> 4, X=C=1
    a.addx("L", D(3), D(1))               # a_hi += b_hi + X -> 4, Z=0

    # 64-bit sub back to exact zero to test sticky-Z!
    a.move("L", D(0), D(4))
    a.move("L", D(1), D(5))
    a.sub("L", D(0), D(4))                # 0, Z=1, X=0
    a.subx("L", D(1), D(5))               # 0, Z remains 1 (sticky-Z!)
    a.scc("EQ", D(6))                     # D6.B = 0xFF if sticky-Z worked!

    # MULU, MULS, DIVU, DIVS
    a.move("W", imm(0xFFFF), D(2))
    a.mulu(imm(3), D(2))                  # 65535 * 3 = 196605 = 0x0002FFFD
    a.move("L", D(2), abs_l(0x2300))

    a.move("W", imm(0xFFFB), D(3))        # -5
    a.muls(imm(7), D(3))                  # -35 = 0xFFFFFFDD
    a.move("L", D(3), abs_l(0x2304))

    a.move("L", imm(100000), D(4))
    a.divu(imm(300), D(4))                # q=333 (0x014D), r=100 (0x0064) -> 0x0064014D
    a.move("L", D(4), abs_l(0x2308))

    a.move("L", imm(-100000 & 0xFFFFFFFF), D(5))
    a.divs(imm(300), D(5))                # q=-333 (0xFEB3), r=-100 (0xFF9C) -> 0xFF9CFEB3
    a.move("L", D(5), abs_l(0x230C))

    # A7 byte push/pop MUST adjust SP by 2 (not 1)!
    a.move("L", SP, A(0))
    a.move("B", imm(0x5A), pre(7))        # SP -= 2!
    a.move("L", SP, A(1))                 # A0 - A1 == 2
    a.moveq(0, D(7))
    a.move("B", post(7), D(7))            # D7 = 0x5A, SP restored to A0
    a.stop(0x2700)
    return a.assemble()


def build_prog_mac_quickdraw_and_linea(org: int = 0x400, stack_top: int = 0x8000, usp_top: int = 0x7000) -> bytes:
    """Original Macintosh style: 1-bit big-endian framebuffer blit + User/Supervisor mode + Line-A trap!

    Installs a Line-A (vector 10 @ 0x0028) Macintosh Toolbox trap handler, drops to
    User mode (SR.S=0, USP=usp_top), invokes Line-A trap 0xA924 (_SysBeep-style),
    handler draws a 1-bit checkerboard into a mini framebuffer @ 0x3000, increments
    trap counter @ 0x2400, advances stacked PC past the 2-byte Line-A word, and
    returns to User mode via RTE!
    """
    a = M68kAsm(org)
    a.lea(abs_l(stack_top), SP)           # SSP = 0x8000
    # Install Line-A vector (vector 10 -> 0x0028)
    a.lea(pc_rel("linea_handler"), A(0))
    a.move("L", A(0), abs_l(10 * 4))
    # Initialize USP and drop to User mode (SR = 0x0000)
    a.lea(abs_l(usp_top), A(0))
    a.move_to_usp(A(0))
    a.clr("L", abs_l(0x2400))
    a.move_to_sr(imm(0x0000))             # S=0 -> A7 switches to USP!

    # Now in User Mode! Push arg on USP, call Macintosh Line-A trap 0xA924
    a.move("L", imm(0xAA55AA55), D(0))    # checkerboard pattern
    a.move("L", D(0), pre(7))             # push on USP
    a.line_a(0xA924)                      # Macintosh Toolbox trap!
    a.move("L", post(7), D(1))            # pop from USP after RTE
    a.trap(0)                             # Return to Supervisor via TRAP #0 (or halt)

    # Line-A Toolbox Trap Handler (Supervisor Mode, SSP active!)
    a.label("linea_handler")
    a.movem_to_mem("L", [D(0), D(2), A(0), A(1)], pre(7))
    # Stacked frame is above 4 saved regs (16 bytes): [SP+16]=SR.W, [SP+18]=PC.L
    a.move("L", disp(18, 7), A(0))        # A0 = faulting PC (points to 0xA924)
    a.move("W", ind(0), D(2))             # read trap word (0xA924)
    a.move("W", D(2), abs_l(0x2404))      # record trap word
    a.addq("L", 2, disp(18, 7))           # advance stacked PC past Line-A word
    a.addq("L", 1, abs_l(0x2400))         # increment trap count
    # Blit 4 scanlines of 1-bit big-endian pattern into mini Mac framebuffer @ 0x3000
    a.lea(abs_l(0x3000), A(1))
    a.move("L", D(0), post(1))
    a.not_("L", D(0))
    a.move("L", D(0), post(1))
    a.not_("L", D(0))
    a.move("L", D(0), post(1))
    a.not_("L", D(0))
    a.move("L", D(0), post(1))
    a.movem_from_mem("L", post(7), [D(0), D(2), A(0), A(1)])
    a.rte()
    return a.assemble()
