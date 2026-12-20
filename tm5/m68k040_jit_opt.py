"""Block optimiser of the 68040 JIT: drops dead flag computations and register copies.

`jit_compile` writes the hot part of a block to a buffer (J_IR), one operation per molecule.  `jo_run`
translates that to the final code:

  1. Forward: copies are propagated, and everything that is written to one of the LAZY registers (the operands of
     the lazy flags, X, the flag kind, the countdown) is held back for as long as its operands stay unchanged.
     What is overwritten before anything needs it disappears.  A branch out of the block does not need it in the
     hot code: it goes to a stub in the cold code that first performs what is being held back there, so that the
     interpreter, an exception, an interrupt or the next block finds the exact flags and countdown.
  2. Backward: operations whose result nobody reads are dropped.  Guest registers are live at every exit.
  3. Output, still in order and one operation per molecule; unconditional branches and calls take the
     operation before them along.

The buffer holds ALU operations, branches and calls only: memory accesses are calls of the routines of emit_jit_mem.

Records: one per operation (RECSZ bytes); J_ORD lists the records in program order, 0 = dropped."""

from __future__ import annotations

from cms_mod_loader import CC_A, CC_AE, CC_B, CC_BE, CC_E, CC_NE, TM5_NOP
from m68k_stage2_bus import R_A0, R_A1, R_A2, R_LR, R_TICK, R_TMP, R_TMP2, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5

J_IR = 0x00830000                       # the buffer: J_IR_LIMIT bytes + one more instruction
J_IR_LIMIT = 0x2000
J_REC = 0x00834000                      # records
J_REC_END = 0x0085C000
J_ORD = 0x0085C000                      # u32 record addresses
J_REGT = 0x0085F000                     # per register: copy source (-1: none), time of the copy, time of the last
                                        # write, number in LAZY (TEMP: scratch, lost in calls; PLAIN)
J_PREC = 0x0085F400                     # per LAZY register: record of the operation being held back
J_READS = 0x0085F440                    # per 32 bytes of the routines of emit_jit_mem: MR_*
J_OPT_END = 0x00860000
RECSZ = 64
# what a memory routine reads, and what it sets besides scratch registers (the others stay as they are)
MR_XA, MR_XB, MR_XV, MR_XI, MR_SET_XV, MR_SET_XI, MR_A7 = (1 << i for i in range(7))
R_ATOM, R_LIT, R_TYPE, R_IRA, R_PMASK, R_PREC, R_SNAP, R_X, R_Y, R_D = 0, 4, 8, 12, 16, 20, 48, 52, 56, 60
TY_ALU0, TY_ALU1, TY_LIT, TY_BCC, TY_JMP, TY_CALL, TY_BAR = range(7)   # (the ALU types come first)

# Branch targets with this address bit set are side exits: their stubs may be entered with operations held back,
# but do not contain a branch that jit_chain will patch.
SIDE_EXIT = 0x02000000

_ALU_NOP_MOL = 0xC0000000 | TM5_NOP


def emit_jit_opt(a, J) -> None:
    """`J`: the m68k040_jit module."""
    LAZY = (J.CCD, J.CCS, J.CCR, J.KIND, J.XFA, J.XFB, R_TICK)
    TICK = LAZY.index(R_TICK)
    GUEST = [J.gh(n) for n in range(16)]
    TEMPS = [J.XA, J.XB, J.XH, J.XI, J.XV, J.XW, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5, R_TMP, R_TMP2, R_LR]
    TEMP, PLAIN = 8, 9
    cls = [LAZY.index(r) if r in LAZY else TEMP if r in TEMPS else PLAIN for r in range(64)]
    assert not set(LAZY) & set(TEMPS) and not set(GUEST) & (set(TEMPS) | set(LAZY))

    def mask(regs) -> tuple[int, int]:
        m = sum(1 << r for r in set(regs))
        return m & 0xFFFFFFFF, m >> 32

    M_TEMP, M_GUEST, M_LAZY = mask(TEMPS), mask(GUEST), mask(LAZY)
    M_OTHER = mask(set(range(64)) - set(TEMPS) - set(GUEST) - set(LAZY))

    # --- registers (C_JH, C_JC, C_N and C_HOST stay) ---
    INP, REC, ORD, PM, SML, SMH = J.C_PC, J.C_NPC, J.C_KIND, J.C_TKD, J.C_KREG, J.C_STUB
    NOW, LASTCALL, WORD, START, SNAP, TGT = J.C_OP, J.C_X, J.C_Y, J.C_Z, J.R_EA_ADDR, J.R_EA_KIND
    LIT, TYPE, D, X, Y, OP = J.R_T0, J.R_T1, J.R_T2, J.R_T3, J.R_T4, J.R_T5

    def regt(dst: int, r: int) -> None:
        a.shli(dst, r, 4)
        a.addl(dst, dst, J_REGT)

    def ld(dst: int, base: int, off: int) -> None:
        if off:
            a.addi(R_TMP, base, off)
            a.ld32_cms(dst, R_TMP)
        else:
            a.ld32_cms(dst, base)

    def st(base: int, off: int, v: int) -> None:
        if off:
            a.addi(R_TMP, base, off)
            a.st32_cms(R_TMP, v)
        else:
            a.st32_cms(base, v)

    def bit_of(lo: int, hi: int, r: int, dst: int, sc: int) -> None:
        """dst = bit r of hi:lo"""
        u = a.uid("jo_b")
        a.mov(sc, lo)
        a.cmpi(r, 32)
        a.br_cc(CC_B, u)
        a.mov(sc, hi)
        a.label(u)
        a.andi(dst, r, 31)
        a.srl(dst, sc, dst)
        a.andi(dst, dst, 1)

    def set_bit(lo: int, hi: int, r: int, s0: int, s1: int, *, clear: bool = False) -> None:
        u, v = a.uid("jo_s"), a.uid("jo_s")
        a.addi(s0, 63, 1)
        a.andi(s1, r, 31)
        a.sll(s0, s0, s1)
        op = a.andn if clear else a.or_
        a.cmpi(r, 32)
        a.br_cc(CC_AE, u)
        op(lo, lo, s0)
        a.br(v)
        a.label(u)
        op(hi, hi, s0)
        a.label(v)

    # ------------------------------------------------------------------ tables (jit_init)
    lo, hi = a._labels["jm_mem_lo"], a._labels["jm_mem_hi"]
    n_rd = (hi - lo + 31) // 32
    assert J_READS + 4 * n_rd <= J_OPT_END
    a.label("jo_init")
    a.movl(R_V0, J_REGT)
    a.addi(R_V1, 63, -1)
    a.addi(R_V2, 63, 0)
    a.addi(R_V3, 63, PLAIN)
    a.addi(R_V4, 63, 64)
    a.label("joi_lp")
    for r in (R_V1, R_V2, R_V2, R_V3):
        a.st32_cms(R_V0, r)
        a.addi(R_V0, R_V0, 4)
    a.addi(R_V4, R_V4, -1)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "joi_lp")
    for r in (*LAZY, *TEMPS):
        a.movl(R_V0, J_REGT + 16 * r + 12)
        a.addi(R_V1, 63, cls[r])
        a.st32_cms(R_V0, R_V1)
    a.movl(R_V0, J_READS)
    a.addi(R_V1, 63, 15)
    a.movl(R_V4, n_rd)
    a.label("joi_lp2")
    a.st32_cms(R_V0, R_V1)
    a.addi(R_V0, R_V0, 4)
    a.addi(R_V4, R_V4, -1)
    a.cmpi(R_V4, 0)
    a.br_cc(CC_NE, "joi_lp2")
    RD, WR, PR = MR_XA | MR_SET_XV, MR_XA | MR_XV, MR_XA | MR_XB | MR_SET_XI
    for n, v in (*((f"rd{z}", RD) for z in (1, 2, 4)), *((f"wr{z}", WR) for z in (1, 2, 4)),
                 ("pop4", MR_SET_XV | MR_A7), ("push4", MR_XV | MR_A7), ("prn", PR), ("pwn", PR), ("pw1", PR),
                 *((f"lh{z}", MR_XI | MR_SET_XV) for z in ("1", "2", "4", "p2", "p4")),
                 *((f"shp{z}", MR_XI | MR_XV) for z in (1, 2, 4))):
        off = a._labels[f"jm_{n}"] - lo
        assert off % 32 == 0 and 0 <= off < hi - lo
        a.movl(R_V0, J_READS + off // 8)
        a.addi(R_V1, 63, v)
        a.st32_cms(R_V0, R_V1)
    a.addi(R_V1, 63, 0)
    J.cst(a, "JO_NOW", R_V1)
    a.ret()

    def abs_of(label: str) -> int:
        return J.M040_CODE_BASE + a._labels[label]

    # ------------------------------------------------------------------ helpers
    # jo_mat(A0 = number in LAZY): put the operation held back for it here.  Keeps all but V*
    a.label("jo_mat")
    a.addi(R_V0, 63, 1)
    a.sll(R_V0, R_V0, R_A0)
    a.andn(PM, PM, R_V0)
    a.addi(SNAP, SNAP, 1)
    a.shli(R_V0, R_A0, 2)
    a.addl(R_V0, R_V0, J_PREC)
    a.ld32_cms(R_V1, R_V0)                  # record
    a.st32_cms(ORD, R_V1)
    a.addi(ORD, ORD, 4)
    ld(R_V2, R_V1, R_D)
    ld(R_V4, R_V1, R_ATOM)
    ld(R_V5, R_V1, R_X)
    a.label("jo_wrote")                     # register V2 written by the operation V4 (X field V5)
    regt(R_V3, R_V2)
    a.addi(NOW, NOW, 1)
    st(R_V3, 8, NOW)
    st(R_V3, 4, NOW)
    a.addi(R_V2, 63, -1)
    a.andl(R_V4, R_V4, 0x1FF000FF)          # mov d,x ?
    a.cmpl(R_V4, 0x138000FF)
    a.br_cc(CC_NE, "jow_no")
    a.cmpi(R_V5, 63)
    a.br_cc(CC_E, "jow_no")
    regt(R_V4, R_V5)                        # (not of a LAZY register: its value may be replaced at any time)
    ld(R_V4, R_V4, 12)
    a.cmpi(R_V4, len(LAZY))
    a.br_cc(CC_B, "jow_no")
    a.mov(R_V2, R_V5)
    a.label("jow_no")
    a.st32_cms(R_V3, R_V2)
    a.ret()

    # jo_mat_all: nothing is held back any more.  jo_mat_src(A2): only what reads register A2;
    # jo_mat_tmp: only what reads a scratch register
    for nm in ("all", "src", "tmp"):
        a.label(f"jo_mat_{nm}")
        a.cmpi(PM, 0)
        a.br_cc(CC_E, f"jma_ret_{nm}")
        a.push_lr(R_LR)
        a.addi(R_A0, 63, 0)
        a.label(f"jma_lp_{nm}")
        a.srl(R_V0, PM, R_A0)
        a.testi(R_V0, 1)
        a.br_cc(CC_E, f"jma_nx_{nm}")
        if nm != "all":
            a.shli(R_V0, R_A0, 2)
            a.addl(R_V0, R_V0, J_PREC)
            a.ld32_cms(R_V1, R_V0)
            ld(R_V2, R_V1, R_X)
            ld(R_V3, R_V1, R_Y)
            for r in (R_V2, R_V3):
                if nm == "src":
                    a.cmp(r, R_A2)
                else:
                    regt(R_V0, r)
                    ld(R_V0, R_V0, 12)
                    a.cmpi(R_V0, TEMP)
                a.br_cc(CC_E, f"jma_do_{nm}")
            a.br(f"jma_nx_{nm}")
            a.label(f"jma_do_{nm}")
        a.call("jo_mat")
        a.label(f"jma_nx_{nm}")
        a.addi(R_A0, R_A0, 1)
        a.cmpi(R_A0, len(LAZY))
        a.br_cc(CC_B, f"jma_lp_{nm}")
        if nm == "all":
            a.addi(SML, 63, 0)
            a.addi(SMH, 63, 0)
        a.pop_lr_ret()
        a.label(f"jma_ret_{nm}")
        a.ret()

    # jo_res(A1 = register) -> A1 = where its value can be read now (a held-back operation may have to be
    # performed for that).  Clobbers V*, A0
    a.label("jo_res")
    a.cmpi(R_A1, 62)
    a.br_cc(CC_AE, "jor_ret")
    regt(R_V0, R_A1)
    ld(R_V1, R_V0, 12)                      # class
    a.cmpi(R_V1, len(LAZY))
    a.br_cc(CC_AE, "jor_copy")
    a.srl(R_V2, PM, R_V1)
    a.testi(R_V2, 1)
    a.br_cc(CC_E, "jor_copy")
    a.mov(R_A0, R_V1)
    a.shli(R_V2, R_V1, 2)
    a.addl(R_V2, R_V2, J_PREC)
    a.ld32_cms(R_V3, R_V2)
    ld(R_V4, R_V3, R_ATOM)
    ld(R_V5, R_V3, R_X)
    a.andl(R_V4, R_V4, 0x1FF000FF)
    a.cmpl(R_V4, 0x138000FF)
    a.br_cc(CC_NE, "jo_mat")                # (returns for us)
    a.mov(R_A1, R_V5)                       # a copy: its source has not changed, or it would not be held back
    a.ret()
    a.label("jor_copy")
    ld(R_V2, R_V0, 4)                       # time of the copy
    ld(R_V3, R_V0, 0)                       # source
    a.cmpi(R_V3, -1)
    a.br_cc(CC_E, "jor_ret")
    a.cmp(R_V2, START)
    a.br_cc(CC_B, "jor_ret")                # from another block
    regt(R_V4, R_V3)
    ld(R_V5, R_V4, 8)
    a.cmp(R_V5, R_V2)
    a.br_cc(CC_A, "jor_ret")                # the source was written since
    a.cmpi(R_V1, TEMP)
    a.br_cc(CC_E, "jor_tmp")
    ld(R_V1, R_V4, 12)
    a.cmpi(R_V1, TEMP)
    a.br_cc(CC_NE, "jor_ok")
    a.label("jor_tmp")
    a.cmp(R_V2, LASTCALL)
    a.br_cc(CC_BE, "jor_ret")
    a.label("jor_ok")
    a.mov(R_A1, R_V3)
    a.label("jor_ret")
    a.ret()

    # ------------------------------------------------------------------ jo_run
    a.label("jo_run")
    a.push_lr(R_LR)
    # (times run on from block to block, so that J_REGT need not be cleared)
    J.cld(a, NOW, "JO_NOW")
    a.addi(NOW, NOW, 1)
    a.mov(START, NOW)
    a.mov(LASTCALL, NOW)
    a.movl(INP, J_IR)
    a.movl(REC, J_REC)
    a.movl(ORD, J_ORD)
    a.addi(PM, 63, 0)
    a.addi(SML, 63, 0)
    a.addi(SMH, 63, 0)
    a.addi(SNAP, 63, 0)

    # ---- 1. forward
    a.label("jof_lp")
    a.cmp(INP, J.C_JH)
    a.br_cc(CC_AE, "job_start")
    a.addi(R_V0, INP, 4)
    a.ld32_cms(LIT, INP)
    a.ld32_cms(WORD, R_V0)
    a.shri(R_V0, WORD, 29)
    a.andi(R_V0, R_V0, 3)
    a.andl(WORD, WORD, 0x1FFFFFFF)
    a.cmpi(R_V0, 3)
    a.br_cc(CC_E, "jof_branch")
    a.addi(INP, INP, 8)
    a.cmpl(WORD, TM5_NOP)
    a.br_cc(CC_E, "jof_alu1")
    a.addi(TYPE, 63, TY_ALU0)
    a.cmpl(LIT, TM5_NOP)
    a.br_cc(CC_E, "jof_go")
    a.addi(TYPE, 63, TY_LIT)
    a.br("jof_go")
    a.label("jof_alu1")
    a.addi(TYPE, 63, TY_ALU1)
    a.mov(WORD, LIT)
    a.cmpl(WORD, TM5_NOP)
    a.br_cc(CC_E, "jof_lp")
    a.label("jof_go")
    a.call("jo_alu")
    a.br("jof_lp")

    # ---- an ALU operation: WORD, LIT, TYPE
    a.label("jo_alu")
    a.push_lr(R_LR)
    a.shri(OP, WORD, 20)
    a.shri(D, WORD, 14)
    a.andi(D, D, 63)
    a.shri(X, WORD, 8)
    a.andi(X, X, 63)
    a.addi(Y, 63, 63)
    # addi TICK,TICK,n: add up
    a.andl(R_V0, WORD, 0x1FFFFF00)
    a.cmpl(R_V0, 0x10300000 | R_TICK << 14 | R_TICK << 8)
    a.br_cc(CC_NE, "joa_res")
    a.testi(PM, 1 << TICK)
    a.br_cc(CC_E, "joa_hold")
    a.movl(R_V0, J_PREC + 4 * TICK)
    a.ld32_cms(R_V1, R_V0)
    ld(R_V2, R_V1, R_ATOM)
    for r in (R_V2, WORD):
        a.shli(r, r, 24)
        a.srai(r, r, 24)
    a.add(R_V2, R_V2, WORD)
    a.andl(R_V1, R_V2, 0xFF)
    a.orl(WORD, R_V1, 0x10300000 | R_TICK << 14 | R_TICK << 8)
    a.addl(R_V2, R_V2, 128)
    a.cmpl(R_V2, 256)
    a.br_cc(CC_B, "joa_hold")
    a.label("joa_tick_far")                 # (cannot happen: a block has at most JIT_MAX_INSNS instructions)
    a.br("jc_panic")

    a.label("joa_res")
    a.mov(R_A1, X)
    a.call("jo_res")
    a.mov(X, R_A1)
    a.testi(OP, 3)
    a.br_cc(CC_NE, "joa_imm")
    a.shri(R_A1, WORD, 2)
    a.andi(R_A1, R_A1, 63)
    a.call("jo_res")
    a.mov(Y, R_A1)
    # (an operation performed for Y writes a LAZY register, and X is one only if nothing is held back for it)
    a.andl(WORD, WORD, 0x1FFFC003)
    a.shli(R_V0, Y, 2)
    a.or_(WORD, WORD, R_V0)
    a.br("joa_x")
    a.label("joa_imm")
    a.andl(WORD, WORD, 0x1FFFC0FF)
    a.label("joa_x")
    a.shli(R_V0, X, 8)
    a.or_(WORD, WORD, R_V0)
    # addi d,x,0 is a copy
    a.andl(R_V0, WORD, 0x1FF000FF)
    a.cmpl(R_V0, 0x10300000)
    a.br_cc(CC_NE, "joa_nz")
    a.cmpi(X, 63)
    a.br_cc(CC_E, "joa_nz")
    a.andl(WORD, WORD, 0x000FFF00)
    a.orl(WORD, WORD, 0x138000FF)
    a.addi(Y, 63, 63)
    a.label("joa_nz")
    a.andl(R_V0, WORD, 0x1FF000FF)          # copy to itself?
    a.cmpl(R_V0, 0x138000FF)
    a.br_cc(CC_NE, "joa_dst")
    a.cmp(X, D)
    a.br_cc(CC_E, "joa_ret")
    a.label("joa_dst")
    a.cmpi(D, 62)
    a.br_cc(CC_AE, "joa_put")               # compare
    regt(R_V0, D)
    ld(R_V1, R_V0, 12)
    a.cmpi(R_V1, len(LAZY))
    a.br_cc(CC_AE, "joa_now")
    # a LAZY register: hold it back unless it is computed from another one
    for r in (X, Y):
        u = a.uid("joa_s")
        a.cmpi(r, 62)
        a.br_cc(CC_AE, u)
        regt(R_V0, r)
        ld(R_V2, R_V0, 12)
        a.cmpi(R_V2, len(LAZY))
        a.br_cc(CC_B, "joa_lazy_now")
        a.label(u)
    a.label("joa_hold")
    a.call("jo_new")
    regt(R_V0, D)
    ld(R_V1, R_V0, 12)
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V1)
    a.or_(PM, PM, R_V2)
    a.addi(SNAP, SNAP, 1)
    a.shli(R_V1, R_V1, 2)
    a.addl(R_V1, R_V1, J_PREC)
    a.st32_cms(R_V1, R_A2)
    for r in (X, Y):
        set_bit(SML, SMH, r, R_V0, R_V1)
    a.br("joa_ret")
    a.label("joa_lazy_now")                 # what was held back for it is dead
    a.addi(R_V2, 63, 1)
    a.sll(R_V2, R_V2, R_V1)
    a.andn(PM, PM, R_V2)
    a.addi(SNAP, SNAP, 1)
    a.label("joa_now")
    bit_of(SML, SMH, D, R_V0, R_V1)         # held-back operations that need the old value first
    a.cmpi(R_V0, 0)
    a.br_cc(CC_E, "joa_put")
    a.mov(R_A2, D)
    a.call("jo_mat_src")
    a.label("joa_put")
    a.call("jo_new")
    a.st32_cms(ORD, R_A2)
    a.addi(ORD, ORD, 4)
    a.cmpi(D, 62)
    a.br_cc(CC_AE, "joa_ret")
    a.mov(R_V2, D)
    a.mov(R_V4, WORD)
    a.mov(R_V5, X)
    a.call("jo_wrote")
    a.label("joa_ret")
    a.pop_lr_ret()

    # jo_new -> A2 = new record of WORD, LIT, TYPE, D, X, Y
    a.label("jo_new")
    a.mov(R_A2, REC)
    for off, r in ((R_ATOM, WORD), (R_LIT, LIT), (R_TYPE, TYPE), (R_X, X), (R_Y, Y), (R_D, D)):
        st(R_A2, off, r)
    a.addi(R_V0, 63, 0)
    st(R_A2, R_PMASK, R_V0)
    a.addi(REC, REC, RECSZ)
    a.movl(R_V0, J_REC_END)
    a.cmp(REC, R_V0)
    a.br_cc(CC_AE, "jc_panic")
    a.ret()

    # ---- a branch or call (LIT), with or without an ALU operation in the same molecule
    a.label("jof_branch")
    a.cmpl(WORD, TM5_NOP)
    a.br_cc(CC_E, "jof_br")
    a.push(LIT)
    a.movl(LIT, TM5_NOP)
    a.addi(TYPE, 63, TY_ALU0)
    a.call("jo_alu")
    a.pop(LIT)
    a.label("jof_br")
    a.mov(WORD, LIT)
    a.andl(TGT, WORD, 0x7FFFFF)
    a.shli(TGT, TGT, 3)
    a.addi(D, 63, 63)
    a.addi(X, 63, 63)
    a.addi(Y, 63, 63)
    a.shri(R_V0, WORD, 24)
    a.cmpl(R_V0, 0x82)
    a.br_cc(CC_E, "jof_call")
    a.addi(TYPE, 63, TY_BCC)
    a.cmpl(R_V0, 0x80)
    a.br_cc(CC_NE, "jof_exit")
    a.addi(TYPE, 63, TY_JMP)
    a.call("jo_mat_all")
    a.label("jof_exit")
    a.mov(LIT, TGT)
    a.call("jo_new")
    a.st32_cms(ORD, R_A2)
    a.addi(ORD, ORD, 4)
    st(R_A2, R_IRA, INP)
    st(R_A2, R_PMASK, PM)
    st(R_A2, R_SNAP, SNAP)
    a.addi(INP, INP, 8)
    a.cmpi(PM, 0)
    a.br_cc(CC_E, "jof_lp")
    a.movl(R_V0, J_PREC)
    a.addi(R_V1, R_A2, R_PREC)
    for i in range(len(LAZY)):
        a.ld32_cms(R_V2, R_V0)
        a.addi(R_V0, R_V0, 4)
        a.st32_cms(R_V1, R_V2)
        a.addi(R_V1, R_V1, 4)
    a.br("jof_lp")

    a.label("jof_call")
    a.addi(INP, INP, 8)
    a.movl(R_V0, abs_of("jm_mem_lo"))
    a.sub(R_V0, TGT, R_V0)
    a.cmpl(R_V0, hi - lo)
    a.br_cc(CC_AE, "jof_bar")
    a.shri(R_V0, R_V0, 5)
    a.shli(R_V0, R_V0, 2)
    a.addl(R_V0, R_V0, J_READS)
    a.ld32_cms(OP, R_V0)
    for i, m in enumerate(M_TEMP):
        a.andl(R_V0, (SML, SMH)[i], m)
        a.cmpi(R_V0, 0)
        a.br_cc(CC_NE, "jofc_tmp")
    a.br("jofc_ok")
    a.label("jofc_tmp")
    a.call("jo_mat_tmp")
    a.label("jofc_ok")
    a.testi(OP, MR_A7)
    a.br_cc(CC_E, "jofc_a7")
    a.addi(R_A2, 63, GUEST[15])
    a.call("jo_mat_src")
    a.movl(R_V0, J_REGT + 16 * GUEST[15] + 8)
    a.addi(NOW, NOW, 1)
    a.st32_cms(R_V0, NOW)
    a.movl(R_V0, J_REGT + 16 * GUEST[15])   # (A7 is no copy of anything, nor anything one of A7)
    a.addi(R_V1, 63, -1)
    a.st32_cms(R_V0, R_V1)
    a.label("jofc_a7")
    a.addi(TYPE, 63, TY_CALL)
    a.mov(LIT, TGT)
    a.mov(Y, OP)                            # what it reads
    a.call("jo_new")
    a.st32_cms(ORD, R_A2)
    a.addi(ORD, ORD, 4)
    a.addi(NOW, NOW, 1)
    a.mov(LASTCALL, NOW)
    a.br("jof_lp")

    a.label("jof_bar")                      # any other routine: may read and write all LAZY and scratch registers
    a.call("jo_mat_all")
    a.addi(TYPE, 63, TY_BAR)
    a.mov(LIT, TGT)
    a.call("jo_new")
    a.st32_cms(ORD, R_A2)
    a.addi(ORD, ORD, 4)
    a.addi(NOW, NOW, 1)
    a.mov(LASTCALL, NOW)
    a.addi(R_V1, 63, -1)
    for r in LAZY:                          # (what they were copies of is forgotten)
        a.movl(R_V0, J_REGT + 16 * r)
        a.st32_cms(R_V0, R_V1)
    a.br("jof_lp")

    # ---- 2. backward: SML, SMH = live registers
    a.label("job_start")
    J.cst(a, "JO_NOW", NOW)
    a.mov(INP, ORD)                         # end of the list
    a.movl(SML, M_LAZY[0] | M_GUEST[0])
    a.movl(SMH, M_LAZY[1] | M_GUEST[1])
    a.label("job_lp")
    a.movl(R_V0, J_ORD)
    a.cmp(ORD, R_V0)
    a.br_cc(CC_E, "joo_start")
    a.addi(ORD, ORD, -4)
    a.ld32_cms(REC, ORD)
    ld(TYPE, REC, R_TYPE)
    ld(D, REC, R_D)
    ld(X, REC, R_X)
    ld(Y, REC, R_Y)
    a.cmpi(TYPE, TY_BCC)
    a.br_cc(CC_AE, "job_branch")
    a.cmpi(D, 62)
    a.br_cc(CC_AE, "job_uses")
    a.orl(R_V2, SML, M_OTHER[0])
    a.orl(R_V3, SMH, M_OTHER[1])
    bit_of(R_V2, R_V3, D, R_V0, R_V1)
    a.cmpi(R_V0, 0)
    a.br_cc(CC_NE, "job_live")
    a.addi(R_V0, 63, 0)                     # dead
    a.st32_cms(ORD, R_V0)
    a.br("job_lp")
    a.label("job_live")
    set_bit(SML, SMH, D, R_V0, R_V1, clear=True)
    a.label("job_uses")
    for r in (X, Y):
        set_bit(SML, SMH, r, R_V0, R_V1)    # (62, 63: harmless)
    a.br("job_lp")

    a.label("job_branch")
    a.cmpi(TYPE, TY_CALL)
    a.br_cc(CC_E, "job_call")
    a.cmpi(TYPE, TY_BAR)
    a.br_cc(CC_E, "job_bar")
    a.orl(SML, SML, M_GUEST[0] | M_LAZY[0])
    a.orl(SMH, SMH, M_GUEST[1] | M_LAZY[1])
    ld(PM, REC, R_PMASK)
    a.cmpi(PM, 0)
    a.br_cc(CC_E, "job_lp")
    # what is held back at the exit is computed there: the old value is not needed, its operands are.  First
    # all registers, then all operands (the countdown is its own operand)
    for i, r in enumerate(LAZY):
        u = a.uid("job_h")
        a.testi(PM, 1 << i)
        a.br_cc(CC_E, u)
        lv, m = (SML, 1 << r) if r < 32 else (SMH, 1 << (r - 32))
        a.andl(lv, lv, ~m & 0xFFFFFFFF)
        a.label(u)
    for i, r in enumerate(LAZY):
        u = a.uid("job_h")
        a.testi(PM, 1 << i)
        a.br_cc(CC_E, u)
        ld(R_A0, REC, R_PREC + 4 * i)
        for off in (R_X, R_Y):
            ld(R_A1, R_A0, off)
            set_bit(SML, SMH, R_A1, R_V0, R_V1)
        a.label(u)
    a.br("job_lp")

    a.label("job_call")
    lost = mask([J.XH, R_V0, R_V1, R_V2, R_V3, R_V4, R_V5, R_TMP, R_TMP2, R_LR])
    a.andl(SML, SML, ~lost[0] & 0xFFFFFFFF)
    a.andl(SMH, SMH, ~lost[1] & 0xFFFFFFFF)
    for m, r in ((MR_SET_XV, J.XV), (MR_SET_XI, J.XI)):
        u = a.uid("job_c")
        a.testi(Y, m)
        a.br_cc(CC_E, u)
        a.andl(SML, SML, ~(1 << r) & 0xFFFFFFFF)
        a.label(u)
    for m, r in ((MR_XA, J.XA), (MR_XB, J.XB), (MR_XV, J.XV), (MR_XI, J.XI)):
        u = a.uid("job_c")
        a.testi(Y, m)
        a.br_cc(CC_E, u)
        assert r < 32
        a.orl(SML, SML, 1 << r)
        a.label(u)
    a.br("job_lp")
    a.label("job_bar")
    a.orl(SML, SML, M_TEMP[0] | M_LAZY[0])
    a.orl(SMH, SMH, M_TEMP[1] | M_LAZY[1])
    a.br("job_lp")

    # ---- 3. output: C_JH = cursor, D = the last molecule if it could take a branch along (else 0)
    a.label("joo_start")
    J.cld(a, J.C_JH, "BSTART")
    a.addi(D, 63, 0)
    a.addi(START, 63, -1)                   # SNAP, target and address of the last exit stub
    a.label("joo_lp")
    a.cmp(ORD, INP)
    a.br_cc(CC_AE, "joo_done")
    a.ld32_cms(REC, ORD)
    a.addi(ORD, ORD, 4)
    a.cmpi(REC, 0)
    a.br_cc(CC_E, "joo_lp")
    ld(WORD, REC, R_ATOM)
    ld(LIT, REC, R_LIT)
    ld(TYPE, REC, R_TYPE)
    a.cmpi(TYPE, TY_BCC)
    a.br_cc(CC_AE, "joo_branch")
    a.call("jo_put")
    a.br("joo_lp")

    # jo_put: the ALU operation WORD, LIT, TYPE at C_JH
    a.label("jo_put")
    a.addi(D, 63, 0)
    a.orl(R_V1, WORD, 0xC0000000)
    a.mov(R_V0, LIT)
    a.cmpi(TYPE, TY_LIT)
    a.br_cc(CC_E, "jop_w")
    a.movl(R_V0, TM5_NOP)
    a.cmpi(TYPE, TY_ALU1)
    a.br_cc(CC_NE, "jop_0")
    a.mov(R_V0, WORD)
    a.movl(R_V1, _ALU_NOP_MOL)
    a.br("jop_w")
    a.label("jop_0")
    a.mov(D, J.C_JH)
    a.label("jop_w")
    a.addi(R_V2, J.C_JH, 4)
    a.st32_cms(J.C_JH, R_V0)
    a.st32_cms(R_V2, R_V1)
    a.addi(J.C_JH, J.C_JH, 8)
    a.ret()

    # jo_jmp(V0 = branch word): with the operation before it if possible -> A1 = its address
    a.label("jo_jmp")
    a.cmpi(D, 0)
    a.br_cc(CC_E, "jo_br")
    a.addi(R_V2, D, 4)
    a.ld32_cms(R_V1, R_V2)
    a.mov(R_A1, D)
    a.andl(R_V1, R_V1, 0x1FFFFFFF)
    a.orl(R_V1, R_V1, 0xE0000000)
    a.st32_cms(D, R_V0)
    a.st32_cms(R_V2, R_V1)
    a.addi(D, 63, 0)
    a.ret()
    a.label("jo_br")                        # always a molecule of its own
    a.mov(R_A1, J.C_JH)
    a.movl(R_V1, 0xE0000000 | TM5_NOP)
    a.addi(R_V2, J.C_JH, 4)
    a.st32_cms(J.C_JH, R_V0)
    a.st32_cms(R_V2, R_V1)
    a.addi(J.C_JH, J.C_JH, 8)
    a.addi(D, 63, 0)
    a.ret()

    a.label("joo_branch")
    a.mov(R_V0, WORD)
    a.cmpi(TYPE, TY_CALL)
    a.br_cc(CC_E, "joo_jmp")
    a.cmpi(TYPE, TY_BAR)
    a.br_cc(CC_E, "joo_bar")
    a.andl(TGT, LIT, ~SIDE_EXIT & 0xFFFFFFFF)
    ld(PM, REC, R_PMASK)
    a.cmpi(PM, 0)
    a.br_cc(CC_NE, "joo_held")
    a.shri(R_V1, TGT, 3)
    a.andl(R_V0, WORD, 0xFF800000)
    a.or_(R_V0, R_V0, R_V1)
    a.cmpi(TYPE, TY_JMP)
    a.br_cc(CC_E, "joo_b1")
    a.call("jo_br")
    a.br("joo_b2")
    a.label("joo_b1")
    a.call("jo_jmp")
    a.label("joo_b2")
    a.call("jo_slot")
    a.br("joo_lp")
    a.label("joo_bar")                      # (these routines do not expect results or stores in flight)
    a.movl(R_V1, TM5_NOP)
    a.movl(R_V3, _ALU_NOP_MOL)
    for _ in range(2):
        a.addi(R_V2, J.C_JH, 4)
        a.st32_cms(J.C_JH, R_V1)
        a.st32_cms(R_V2, R_V3)
        a.addi(J.C_JH, J.C_JH, 8)
    a.call("jo_br")
    a.br("joo_lp")
    a.label("joo_jmp")
    a.call("jo_jmp")
    a.br("joo_lp")

    # jo_slot(A1 = address of a branch to TGT that was at R_IRA of REC): tell the `ch` stub there
    a.label("jo_slot")
    a.testl(LIT, SIDE_EXIT)
    a.br_cc(CC_NE, "jos_ret")
    J.cld(a, R_V0, "CSTART")
    a.cmp(TGT, R_V0)
    a.br_cc(CC_B, "jos_ret")                # (not a stub: the block's own start, a routine)
    a.addi(R_V1, TGT, 8 * J.CH_SLOT_MOL)
    a.addi(R_V2, R_V1, 4)
    a.ld32_cms(R_V3, R_V2)
    a.ld32_cms(R_V4, R_V1)
    ld(R_V5, REC, R_IRA)
    a.cmpl(R_V3, J.CH_SLOT_WORD)
    a.br_cc(CC_NE, "jos_ret")
    a.cmp(R_V4, R_V5)
    a.br_cc(CC_NE, "jos_ret")
    a.st32_cms(R_V1, R_A1)
    a.label("jos_ret")
    a.ret()

    # a conditional branch out with operations held back: through a stub in the cold code that performs them
    a.label("joo_held")
    ld(R_V0, REC, R_SNAP)
    a.cmp(R_V0, START)                      # the same as at the last exit?
    a.br_cc(CC_NE, "jox_new")
    a.cmp(LIT, LASTCALL)
    a.br_cc(CC_NE, "jox_new")
    a.testl(LIT, SIDE_EXIT)
    a.br_cc(CC_NE, "jox_have")
    a.label("jox_new")
    a.mov(START, R_V0)
    a.mov(LASTCALL, LIT)
    a.mov(SNAP, J.C_JC)
    a.push(LIT)
    a.push(WORD)
    a.push(J.C_JH)
    a.mov(J.C_JH, J.C_JC)
    a.addi(D, 63, 0)
    for i in range(len(LAZY)):
        u = a.uid("jox")
        a.testi(PM, 1 << i)
        a.br_cc(CC_E, u)
        ld(R_A0, REC, R_PREC + 4 * i)
        ld(WORD, R_A0, R_ATOM)
        ld(LIT, R_A0, R_LIT)
        ld(TYPE, R_A0, R_TYPE)
        a.call("jo_put")
        a.label(u)
    a.shri(R_V0, TGT, 3)
    a.orl(R_V0, R_V0, 0x80000000)
    a.call("jo_jmp")
    a.mov(J.C_JC, J.C_JH)
    a.pop(J.C_JH)
    a.pop(WORD)
    a.pop(LIT)
    a.call("jo_slot")
    a.label("jox_have")
    a.shri(R_V1, SNAP, 3)
    a.andl(R_V0, WORD, 0xFF800000)
    a.or_(R_V0, R_V0, R_V1)
    a.call("jo_br")
    a.br("joo_lp")

    a.label("joo_done")
    a.pop_lr_ret()


__all__ = ["emit_jit_opt", "J_IR", "J_IR_LIMIT", "SIDE_EXIT"]
