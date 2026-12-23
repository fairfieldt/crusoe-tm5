#!/usr/bin/env python3
"""Differential fuzzer for the CMIT=0/ROLLBK speculation of the RV32 HW-TLB JIT.

Runs the same guest program on the Stage-2 interpreter and on the JIT and compares x0..x31 and guest RAM. Programs mix
ALU ops, device, read-only, unmapped and unaligned accesses and branches. While translated code runs, the harness
evicts all TLB entries at random points and trashes r52..r60 whenever a TLB trap returns into it (the real handlers
use those registers, so translated code may not keep anything in them across a trapping access). Each seed also runs
a loop of aliasing loads and stores (gen_alias), which has to stop rolling back after a few passes.

  fuzz_rv32_jit_spec.py SEED0 SECONDS WORKERS     fuzz (about 16 s boot first)
  fuzz_rv32_jit_spec.py one SEED...               run and print single programs
"""
from __future__ import annotations

import os
import random
import struct
import sys
import time

import rv32_jit_vliw as jit
import rv32_stage2_cms as s2
from test_rv32_jit_vliw import *  # noqa: F403  (assembler, register names, Stage2TestCPU)

SP_ = 2
NDIRECTED = 6


def fused(p, r, G, dev):
    """One of the byte-wise word accesses that the JIT merges into a single LW/SW; sometimes across a page end."""
    t=[g for g in G if 16<=g<26]; b=r.choice(t)
    p.addi(b, S1 if dev else r.choice([S0,SP_]), r.choice([r.randrange(-64,64),r.randrange(2040,2048)]))
    k=r.randrange(3); q=r.sample([11,12,13,14,15],4)
    if k==0:                                                          # big-endian load
        o=r.randrange(0,16); a,c,d,e=q
        p.lbu(a,o,b); p.lbu(c,o+1,b); p.c_slli(a,24); p.lbu(d,o+2,b); p.lbu(e,o+3,b)
        p.c_slli(c,16); p.c_or(a,c); p.c_slli(d,8); p.c_or(d,e); p.c_or(a,d)
    elif k==1:                                                        # word store
        v,x=r.sample([g for g in G if g!=b],2)
        p.sb(v,0,b)
        for sh,o in ((24,3),(16,2),(8,1)): p.srli(x,v,sh); p.sb(x,o,b)
    else:                                                             # word copy
        w=r.choice([g for g in t if g!=b]); q=r.sample([g for g in G if g not in (b,w)],4)
        p.addi(w,r.choice([S0,SP_]),r.choice([r.randrange(-64,64),r.randrange(2040,2048)]))
        for i in (3,2,1,0): p.lbu(q[i],i,b)
        for i in (3,2,1,0): p.sb(q[i],i,w)
    return k,b,q


def gen(seed, N=None, merge=.08):
    """merge = chance of a merged byte access per op (0 keeps the programs of seeds older than that pattern)."""
    r=random.Random(seed); p=RV32Prog(); log=[]
    root=0x80030000; l1=bytearray(4096)
    for va in (0x80000000,0xF0000000):
        struct.pack_into("<I",l1,(va>>22)*4,((va>>12)<<10)|0xCF)
    l0pa=0x80031000; l0=bytearray(4096)
    struct.pack_into("<I",l1,(0x40000000>>22)*4,((l0pa>>12)<<10)|1)
    struct.pack_into("<I",l0,0,((0x80050000>>12)<<10)|0x43)          # RO page
    struct.pack_into("<I",l0,4,((0x80051000>>12)<<10)|0xC7)          # RW page
    p.la(T0,"trap_h"); p.csrrw(ZERO,0x105,T0); p.li(T0,0x80000000|(root>>12)); p.csrrw(ZERO,0x180,T0); p.sfence_vma()
    p.li(SP_,0x80060800); p.li(S0,0x80050400); p.li(S1,0xF0000400); p.li(A0,0x40000400); p.li(S11,0)
    G=[1,5,6,7]+list(range(11,27))+[28,31]                            # ra t0-2 a1..s10 t3 t6
    G=[g for g in G if g not in (26,)]
    for g in G: p.li(g,r.getrandbits(32) if r.random()<.7 else r.randrange(-8,64))
    p.li(26,r.choice([2,3]))                                       # s10 loop counter
    p.label("loop")
    n=N or r.choice([8,14,22]); lab=0; pend=[]
    fault=r.choice([.1,.25,.5])
    for i in range(n):
        for q in [q for q in pend if q[1]<=i]: p.label(q[0]); pend.remove(q)
        k=r.random(); d,x,y=(r.choice(G) for _ in range(3))
        if merge and r.random()<merge:
            pc=hex(p.pc()); log.append((pc,'fused',fused(p,r,G,r.random()<fault*.4))); continue
        if k<.40:
            f=r.choice(['add','sub','xor','or_','and_','sll','srl','sra','slt','sltu','addi','addi','addi','andi','ori','xori','slli','srli','srai','sltiu','lui','c_addi','c_mv','c_add','mul','mulhu','divu','c_li'])
            if f in('addi','andi','ori','xori','sltiu'): a=(d,r.choice([x,d]),r.randrange(-2048,2048))
            elif f in('slli','srli','srai'): a=(d,x,r.randrange(1,32))
            elif f=='lui': a=(d,r.getrandbits(20)<<12)
            elif f in('c_addi','c_li'): a=(d,r.choice([-4,-1,1,4,8,31]))
            elif f in('c_mv','c_add'): a=(d,x)
            else: a=(d,x,y)
        elif k<.68 :
            f=r.choice(['lw','lw','lw','lbu','lb','lhu','lh']); b=S1 if r.random()<fault else r.choice([S0,S0,SP_,SP_,A0])
            o=r.randrange(-16,16)*4
            if f[1]=='b' : o+=r.randrange(4)
            if f[1]=='h': o+=r.choice([0,2])
            if r.random()<fault*.15: o|=1
            a=(d,o,b)
        elif k<.90:
            f=r.choice(['sw','sw','sw','sb','sh']); b=S1 if r.random()<fault*.6 else r.choice([S0,S0,SP_,SP_])
            if r.random()<fault*.1: b=A0
            o=r.randrange(-16,16)*4
            if f=='sb': o+=r.randrange(4)
            if f=='sh': o+=r.choice([0,2])
            a=(x,o,b)
        elif k<.96:
            f=r.choice(['beq','bne','blt','bltu','bgeu']); lab+=1; a=(x,y,f"L{lab}"); pend.append((f"L{lab}",i+r.randrange(1,8)))
        elif k<.98:
            f='jal'; lab+=1; a=(ZERO,f"L{lab}"); pend.append((f"L{lab}",i+r.randrange(1,5)))
        else:
            f='amoadd_w'; a=(d,x,r.choice([S0,S0]))
        log.append((hex(p.pc()),f,a)); getattr(p,f)(*a)
    for q in pend: p.label(q[0])
    p.addi(26,26,-1); p.beq(26,ZERO,"done"); p.jal(ZERO,"loop"); p.label("done"); p.sbi_shutdown()
    if len(p.buf)&3: p.c_nop()
    p.label("trap_h"); p.csrrs(T4,0x142,ZERO); p.addi(S11,S11,1)
    p.csrrs(T5,0x141,ZERO); p.addi(T5,T5,4); p.csrrw(ZERO,0x141,T5); p.sret()
    ram=[(root,bytes(l1)),(l0pa,bytes(l0)),(0x80050000,random.Random(seed^1).randbytes(8192)),(0x80060000,random.Random(seed^2).randbytes(4096))]
    return p,ram,log

def gen_alias(seed, iters=70):
    """A hot loop of loads and stores that hit the same few words through different base registers."""
    r=random.Random(seed); p=RV32Prog(); _,ram,_=gen(1,N=1); log=[]
    p.li(T0,0x80000000|(0x80030000>>12)); p.csrrw(ZERO,0x180,T0); p.sfence_vma()
    for b in (S0,A0,SP_): p.li(b,0x80050400)
    p.li(S1,0x80050400+r.choice([0,8,-16]))
    G=[11,12,13,14,15,18,19,20,21,28]
    for g in G: p.li(g,r.getrandbits(32))
    p.li(26,iters); p.label("loop")
    for _ in range(r.choice([6,10,16,24])):
        k=r.random(); d,x,y=(r.choice(G) for _ in range(3)); b=r.choice([S0,S1,A0,SP_]); o=r.randrange(6)*4
        if k<.42: f=r.choice(['lw','lw','lw','lbu','lhu','lb']); a=(d,o,b)
        elif k<.8: f=r.choice(['sw','sw','sw','sb','sh']); a=(x,o,b)
        elif k<.9: f='addi'; a=(d,x,r.randrange(-99,99))
        else: f=r.choice(['mul','xor']); a=(d,x,y)
        log.append((hex(p.pc()),f,a)); getattr(p,f)(*a)
    p.addi(26,26,-1); p.bne(26,ZERO,"loop"); p.sbi_shutdown()
    return p,ram,log


def boot(binary,entry_lbl):
    c=Stage2TestCPU(binary,bytearray(0x05400000),0x80000000,enforce_silicon=True); n=0
    while c.pc!=entry_lbl:
        c.step(); n+=1
        assert n<3_000_000
    return c
def check(ci,cj):
    a,b=ci.read_rv_xregs(),cj.read_rv_xregs(is_jit=True)
    d=[f"x{k}:i={a[k]:08x},j={b[k]:08x}" for k in range(32) if a[k]!=b[k]]
    if d: return 'REG '+' '.join(d)
    if ci.guest_ram!=cj.guest_ram:
        o=[k for k in range(0x01000000,0x01100000) if ci.guest_ram[k]!=cj.guest_ram[k]][:6]; return 'RAM '+' '.join(map(hex,o))
def load(c,p,ram):
    g=c.guest_ram; b=p.finalize(); g[0x01000000:0x01000000+len(b)]=b
    for a,d in ram: o=(a-s2.RV_RAM_OFF)&0xFFFFFFFF; g[o:o+len(d)]=d
def stress(c,s):
    # random TLB/uTLB evictions + poison r52..r60 whenever a TLB trap returns into JIT code
    r=random.Random(s^77); nxt=r.randrange(5,60); n=0; jn=0; was=False
    while not c.halted:
        c.step(); n+=1; jn+=c.pc>=jit.JIT_CODE_BASE and c.pc<jit.JIT_CODE_END
        now=c._in_hw_tlb_trap or c._in_hw_tlb_vec1
        if was and not now and c.pc>=jit.JIT_CODE_BASE:
            for k in range(52,61): c.regs[k]=0xDEAD0000|r.getrandbits(16)
        was=now
        if jn>=nxt and not now and c.pc>=jit.JIT_CODE_BASE:
            for w in c.hw_tlb: w[:]=[None]*64
            c.hw_utlb.clear(); nxt=jn+r.randrange(4,40)
        if n>3_000_000: raise AssertionError(f'budget pc={c.pc:x} rv={c.regs.get(16):x}')
def one(ci,cj,s,gen=gen,**kw):
    p,ram,log=gen(s,**kw); load(ci,p,ram); load(cj,p,ram)
    try:
        ci.run_until_halt(budget=3_000_000); stress(cj,s); return check(ci,cj),cj,log
    except Exception as e: return f'{type(e).__name__} {str(e)[:300]}',cj,log


def one_alias(ci, cj, s) -> str:
    """gen_alias(s): same result as the interpreter, and no access keeps rolling back."""
    p,ram,_=gen_alias(s); load(ci,p,ram); load(cj,p,ram)
    try:
        ci.run_until_halt(budget=3_000_000); cj.run_until_halt(budget=3_000_000)
    except Exception as e: return f'{type(e).__name__} {str(e)[:300]}'
    return check(ci,cj) or (f'{cj.hw_rollbacks} rollbacks' if cj.hw_rollbacks>30 else '')


def directed(case, iters=60):
    p,ram,_=gen(1,N=1); p=RV32Prog(); root=0x80030000
    p.la(T0,"trap_h"); p.csrrw(ZERO,0x105,T0); p.li(T0,0x80000000|(root>>12)); p.csrrw(ZERO,0x180,T0); p.sfence_vma()
    p.li(2,0x80060800); p.li(S0,0x80050400); p.li(S1,0xF0000400); p.li(S11,0)
    for g in (12,13,14,15,18,19,20): p.li(g,g)
    p.li(26,iters); p.label("loop")
    B={0:lambda:(p.sw(12,0,S0),p.lw(13,0,S1),p.addi(14,14,1),p.addi(15,15,3)),
       1:lambda:(p.addi(18,18,1),p.sw(12,0,S0),p.lw(13,4,S1),p.addi(14,14,1)),
       2:lambda:(p.sw(12,0,S0),p.lw(13,-1,S1),p.addi(14,14,1),p.add(15,15,14)),
       3:lambda:(p.sw(12,0,S0),p.sw(13,0,S1),p.addi(14,14,1),p.addi(18,18,5)),
       4:lambda:(p.sw(12,4,2),p.lbu(13,3,S1),p.addi(2,2,-16),p.addi(2,2,16),p.addi(14,14,1)),
       5:lambda:(p.lw(19,0,S0),p.sw(12,0,S0),p.lw(20,8,S0),p.lw(13,0,S1),p.addi(14,14,1),p.addi(15,15,1))}
    B[case]()
    p.addi(26,26,-1); p.bne(26,ZERO,"loop"); p.sbi_shutdown()
    if len(p.buf)&3: p.c_nop()
    p.label("trap_h"); p.csrrs(T4,0x142,ZERO); p.addi(S11,S11,1); p.csrrs(T5,0x141,ZERO); p.addi(T5,T5,4); p.csrrw(ZERO,0x141,T5); p.sret()
    return p,ram,[]


def boot_pair():
    ib, ii = s2.build_rv32_stage2(vga_text_mirror=False)
    jb, ji = jit.build_rv32_stage2_with_jit(vga_text_mirror=False, enable_hw_tlb=True)
    return boot(ib, ii["main_loop"]), boot(jb, ji["main_loop"])


def in_children(fns) -> list[str]:
    """Run each fn() -> str in its own forked copy of the booted CPUs, all at once, and return the results."""
    kids = []
    for fn in fns:
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                msg = fn() or ""
            except BaseException as e:  # noqa: BLE001
                msg = f"{type(e).__name__} {e}"
            os.write(w, msg.encode()[:4000])
            os._exit(0)
        os.close(w)
        kids.append((pid, r))
    out = []
    for pid, r in kids:
        with os.fdopen(r, "rb") as f:
            msg = f.read().decode()
        status = os.waitpid(pid, 0)[1]
        out.append(msg or (f"child status {status}" if status else ""))
    return out


def in_child(fn) -> str:
    return in_children([fn])[0]


def run_directed(ci, cj, case: int, iters: int = 60) -> str:
    """One faulting access in a loop: same result as the interpreter, and it stops rolling back."""
    msg, c, _ = one(ci, cj, case, gen=lambda s: directed(s, iters))
    if msg:
        return msg
    n = int.from_bytes(c.mem.read("ram", s2.STAGE2_STATE_BASE + jit.OFF_JIT_RB_RETRANS, 4), "little")
    if c.hw_rollbacks != jit.JIT_NOSPEC_THRESH or n != 1:
        return f"{c.hw_rollbacks} rollbacks, {n} retranslations in {iters} iterations"
    return ""


def main() -> int:
    if sys.argv[1] == "one":
        ci, cj = boot_pair()
        for s in map(int, sys.argv[2:]):
            print("seed", s, in_child(lambda: one(ci, cj, s)[0]) or "OK", flush=True)
            for line in gen(s)[2]:
                print("  ", line)
        return 0
    s0, secs, nw = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    ci, cj = boot_pair()
    end = time.time() + secs
    pids = []
    for w in range(nw):
        pid = os.fork()
        if pid:
            pids.append(pid)
            continue
        n = bad = 0
        s = s0 + w
        while time.time() < end:
            msg = in_child(lambda: one(ci, cj, s)[0]) or in_child(lambda: one_alias(ci, cj, s))
            if msg:
                bad += 1
                print("BAD", s, msg.replace("\n", " ")[:330], flush=True)
            n += 1
            s += nw
        print(f"w{w} ran={n} bad={bad}", flush=True)
        os._exit(1 if bad else 0)
    return int(any([os.waitpid(q, 0)[1] for q in pids]))


if __name__ == "__main__":
    sys.exit(main())
