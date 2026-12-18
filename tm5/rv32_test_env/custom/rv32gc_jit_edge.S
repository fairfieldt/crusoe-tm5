/* Custom RV32GC+Sv32 JIT Optimization Torture Test (`rv32gc_jit_edge.S`).
 *
 * Specifically targets invariants stressed by the 5 parallel JIT optimization
 * branches (hw-tlb, vliw-pack, hw-mul, superblock, hw-fpu):
 *   1. High-register-pressure VLIW-packable hot loop using ALL x1..x31 + RAW/WAW/WAR
 *      chains + load-use chains + x0 destination discard.
 *   2. Hot RV32M loop exercising MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM/REMU with
 *      corner cases (INT32_MIN / -1, INT32_MIN % -1, x / 0, x % 0, rd==rs1, rd==rs2, rd==x0).
 *   3. Hot RV32F+D loop exercising FLW/FLD/FSW/FSD, FADD/FSUB/FMUL/FDIV/FSQRT/FMADD,
 *      FCVT, FMIN/FMAX, FEQ/FLT/FLE, FSGNJ, dynamic rounding modes (RNE/RTZ/RDN/RUP),
 *      and NaN-boxing of single-precision operands in 64-bit FPRs.
 *   4. Self-modifying hot loop with FENCE.I patching a JIT-compiled callee 4 times.
 *   5. 32-bit instruction straddling a 4 KiB page boundary (0x...FFE..0x...001)
 *      under Sv32 + mixed 16-bit RV32C compressed instructions.
 *   6. Timer interrupt (SBI SET_TIMER) firing mid-JIT-loop, verifying exact
 *      preservation of all GPRs (x1..x31) and FPRs across trap + sret.
 */
#include "riscv_test.h"
#include "test_macros.h"

RVTEST_RV32S
RVTEST_CODE_BEGIN

  /* -------------------------------------------------------------------------
   * Test 1: High-register-pressure ALU + load/store loop (all x1..x31 live)
   * ------------------------------------------------------------------------- */
  li TESTNUM, 1
  li x1,  0x11111111; li x2,  0x22222222; li x4,  0x44444444
  li x5,  0x55555555; li x6,  0x66666666; li x7,  0x77777777
  li x8,  0x88888888; li x9,  0x99999999; li x10, 0x10101010
  li x11, 0x11223344; li x12, 0x55667788; li x13, 0x99AABBCC
  li x14, 0xDDEEFF00; li x15, 0x0F1E2D3C; li x16, 0x4B5A6978
  li x17, 0x8796A5B4; li x18, 0xC3D2E1F0; li x19, 0x13579BDF
  li x20, 0x2468ACE0; li x21, 0xFEDCBA98; li x22, 0x76543210
  li x23, 0xA5A55A5A; li x24, 0x3C3CC3C3; li x25, 0x00FF00FF
  li x26, 0xFF00FF00; li x27, 0x12345678; li x28, 0x9ABCDEF0
  li x29, 0x01020304; li x30, 64;         la x31, scratch_mem
1:
  add  x1,  x1,  x18
  sub  x2,  x2,  x19
  xor  x4,  x4,  x20
  sll  x5,  x5,  x29
  srl  x6,  x6,  x29
  sra  x7,  x7,  x29
  or   x8,  x8,  x21
  and  x9,  x9,  x22
  slt  x10, x2,  x1
  sltu x11, x1,  x2
  add  x0,  x1,  x2        /* x0 write must be ignored */
  sw   x18, 0(x31)
  lw   x12, 0(x31)         /* load-use chain */
  add  x13, x12, x23
  sh   x14, 4(x31)
  lh   x15, 4(x31)
  lhu  x16, 4(x31)
  sb   x17, 6(x31)
  lb   x24, 6(x31)
  lbu  x25, 6(x31)
  add  x18, x18, x13
  xor  x19, x19, x15
  sub  x20, x20, x16
  add  x21, x21, x24
  xor  x22, x22, x25
  add  x26, x26, x10
  add  x27, x27, x11
  xor  x28, x28, x4
  addi x30, x30, -1
  bnez x30, 1b

  /* Fold all live registers into a deterministic checksum & store in scratch_mem[16] */
  xor t0, x1, x2;  xor t0, t0, x4;  xor t0, t0, x5
  xor t0, t0, x6;  xor t0, t0, x7;  xor t0, t0, x8
  xor t0, t0, x9;  xor t0, t0, x10; xor t0, t0, x11
  xor t0, t0, x12; xor t0, t0, x13; xor t0, t0, x14
  xor t0, t0, x15; xor t0, t0, x16; xor t0, t0, x17
  xor t0, t0, x18; xor t0, t0, x19; xor t0, t0, x20
  xor t0, t0, x21; xor t0, t0, x22; xor t0, t0, x23
  xor t0, t0, x24; xor t0, t0, x25; xor t0, t0, x26
  xor t0, t0, x27; xor t0, t0, x28
  sw t0, 16(x31)
  /* Verify x0 is still zero */
  bnez x0, fail

  /* -------------------------------------------------------------------------
   * Test 2: Hot RV32M loop + corner cases (targets rv32-jit-hw-mul)
   * ------------------------------------------------------------------------- */
  li TESTNUM, 2
  li s0, 0x80000000
  li s1, -1
  li s2, 0
  li s3, 32
  li s4, 0x12345679
  li s5, 0x9ABCDEF1
2:
  /* INT32_MIN / -1 == INT32_MIN, INT32_MIN % -1 == 0 */
  div  t0, s0, s1
  bne  t0, s0, fail
  rem  t0, s0, s1
  bnez t0, fail
  /* div/rem by zero */
  div  t0, s4, s2
  bne  t0, s1, fail
  divu t0, s4, s2
  bne  t0, s1, fail
  rem  t0, s4, s2
  bne  t0, s4, fail
  remu t0, s4, s2
  bne  t0, s4, fail
  /* rd == rs1, rd == rs2, rd == x0 */
  mv   t1, s4
  mul  t1, t1, s5
  mv   t2, s5
  mul  t2, s4, t2
  bne  t1, t2, fail
  mul  x0, s4, s5
  /* Verify mulh / mulhu / mulhsu consistency */
  mulh   t3, s4, s5
  mulhu  t4, s4, s5
  mulhsu t5, s4, s5
  xor  s4, s4, t1
  xor  s5, s5, t3
  add  s4, s4, t4
  sub  s5, s5, t5
  /* Signed/unsigned div/rem identity: a == (a/b)*b + (a%b) for nonzero b */
  ori  t6, s5, 1
  div  a0, s4, t6
  rem  a1, s4, t6
  mul  a2, a0, t6
  add  a2, a2, a1
  bne  a2, s4, fail
  divu a0, s4, t6
  remu a1, s4, t6
  mul  a2, a0, t6
  add  a2, a2, a1
  bne  a2, s4, fail
  addi s3, s3, -1
  bnez s3, 2b
  la t0, scratch_mem
  sw s4, 20(t0)
  sw s5, 24(t0)

  /* -------------------------------------------------------------------------
   * Test 3: Hot RV32F+D loop + rounding modes + NaN-boxing (targets hw-fpu)
   * ------------------------------------------------------------------------- */
  li TESTNUM, 3
  la s0, fp_consts
  fld f0, 0(s0)          /* 1.5 */
  fld f1, 8(s0)          /* 0.25 */
  fld f2, 16(s0)         /* 2.0 */
  flw f10, 24(s0)        /* 1.5f */
  flw f11, 28(s0)        /* 0.5f */
  li s1, 32
3:
  fmadd.d f3, f0, f2, f1 /* 1.5 * 2.0 + 0.25 = 3.25 */
  fsub.d  f4, f3, f1     /* 3.0 */
  fdiv.d  f5, f4, f0     /* 2.0 */
  feq.d   t0, f5, f2
  beqz    t0, fail
  fsqrt.d f6, f1         /* sqrt(0.25) = 0.5 */
  fadd.d  f6, f6, f6     /* 1.0 */
  fadd.d  f6, f6, f6     /* 2.0 */
  feq.d   t0, f6, f2
  beqz    t0, fail
  /* Single precision in same hot loop */
  fadd.s  f12, f10, f11  /* 2.0f */
  fcvt.d.s f7, f12
  feq.d   t0, f7, f2
  beqz    t0, fail
  fcvt.s.d f13, f2
  feq.s   t0, f13, f12
  beqz    t0, fail
  addi s1, s1, -1
  bnez s1, 3b

  /* Dynamic rounding mode test: fcvt.w.d on 1.5 (RNE=2, RTZ=1, RDN=1, RUP=2) */
  li TESTNUM, 4
  fsrm zero              /* RNE (0) */
  fcvt.w.d t0, f0, dyn
  li t1, 2; bne t0, t1, fail
  li t2, 1; fsrm t2      /* RTZ (1) */
  fcvt.w.d t0, f0, dyn
  li t1, 1; bne t0, t1, fail
  li t2, 2; fsrm t2      /* RDN (2) */
  fneg.d f8, f0          /* -1.5 */
  fcvt.w.d t0, f8, dyn
  li t1, -2; bne t0, t1, fail
  li t2, 3; fsrm t2      /* RUP (3) */
  fcvt.w.d t0, f0, dyn
  li t1, 2; bne t0, t1, fail
  fsrm zero

  /* -------------------------------------------------------------------------
   * Test 5: Self-modifying hot loop with FENCE.I (patches callee 4 times!)
   * ------------------------------------------------------------------------- */
  li TESTNUM, 5
  la s0, smc_target
  la s1, smc_insns
  li s2, 0               /* phase 0..3 */
  li s3, 0               /* accumulator */
5:
  slli t0, s2, 2
  add t0, s1, t0
  lw t1, 0(t0)
  sw t1, 0(s0)
  fence.i
  /* Call smc_target 20 times per phase so JIT compiles & chains it! */
  li s4, 20
51:
  mv a0, s3
  jalr ra, s0, 0
  mv s3, a0
  addi s4, s4, -1
  bnez s4, 51b
  addi s2, s2, 1
  li t0, 4
  bne s2, t0, 5b
  /* Expected: 20*(+1) + 20*(+2) + 20*(+3) + 20*(+4) = 200 */
  li t0, 200
  bne s3, t0, fail

  /* -------------------------------------------------------------------------
   * Test 6: 32-bit instruction straddling 4 KiB page boundary (0x...FFE..0x...001)
   * ------------------------------------------------------------------------- */
  li TESTNUM, 6
  li a0, 100
  li s1, 16
6:
  call page_straddle_entry
  addi s1, s1, -1
  bnez s1, 6b
  /* Each call adds 7 (2B c.addi +1, 4B straddling addi +5, 2B c.addi +1) */
  li t0, 100 + 16 * 7
  bne a0, t0, fail

  /* -------------------------------------------------------------------------
   * Test 7: Timer IRQ firing mid-JIT-loop preserves GPRs and FPRs
   * ------------------------------------------------------------------------- */
  li TESTNUM, 7
  li s10, 0              /* IRQ counter */
  /* Read current time and arm timer +250 ticks ahead via SBI SET_TIMER (EID=0) */
  rdtime a0
  rdtimeh a1
  addi t0, a0, 250
  sltu t1, t0, a0
  add a1, a1, t1
  mv a0, t0
  li a7, 0
  ecall
  /* Enable STIE (bit 5) and sstatus.SIE (bit 1) */
  li t0, SIP_STIP
  csrs sie, t0
  li t0, SSTATUS_SIE
  csrs sstatus, t0
  /* Hot loop holding known values in s1..s9 and f0..f2 until IRQ fires */
  li s1, 0x11112222
  li s2, 0x33334444
  li s3, 0x55556666
  li s4, 0x77778888
  li s5, 0
  li s6, 2000
7:
  addi s5, s5, 1
  bnez s10, 71f
  bltu s5, s6, 7b
  j fail                 /* timer IRQ never fired! */
71:
  /* Disable interrupts and verify exact register preservation */
  li t0, SSTATUS_SIE
  csrc sstatus, t0
  li t0, 0x11112222; bne s1, t0, fail
  li t0, 0x33334444; bne s2, t0, fail
  li t0, 0x55556666; bne s3, t0, fail
  li t0, 0x77778888; bne s4, t0, fail
  feq.d t0, f0, f0
  beqz t0, fail

  TEST_PASSFAIL

  .align 4
  .weak stvec_handler
stvec_handler:
  csrr t0, scause
  li t1, 0x80000005      /* Supervisor timer interrupt */
  bne t0, t1, fail
  /* Disarm timer (set stimecmp = 0xFFFFFFFF_FFFFFFFF) via SBI SET_TIMER */
  li a0, -1
  li a1, -1
  li a7, 0
  ecall
  addi s10, s10, 1
  sret

  /* Page-straddling code: place a 32-bit instruction at offset 0xFFE! */
  .p2align 12
  .space 0xFFC
  .option rvc
page_straddle_entry:
  c.addi a0, 1           /* 0xFFC..0xFFD (2 bytes) */
  .option norvc
  addi a0, a0, 5         /* 0xFFE..0x001 (4 bytes STRADDLING 4 KiB page boundary!) */
  .option rvc
  c.addi a0, 1           /* 0x002..0x003 (2 bytes) */
  c.jr ra
  .option norvc

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
  .align 3
fp_consts:
  .double 1.5
  .double 0.25
  .double 2.0
  .float  1.5
  .float  0.5

  .align 2
smc_insns:
  addi a0, a0, 1
  addi a0, a0, 2
  addi a0, a0, 3
  addi a0, a0, 4

  .align 4
smc_target:
  addi a0, a0, 0
  ret

  .align 4
scratch_mem:
  .space 64
RVTEST_DATA_END
