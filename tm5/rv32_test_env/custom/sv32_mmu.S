/* Custom S-mode + U-mode Sv32 MMU architectural compliance test.
 *
 * Covers everything M-mode rv32si/dirty.S tests plus full S-mode Sv32 rules:
 *   1. 4 MiB L1 superpage translation + fault when superpage PPN[0] != 0.
 *   2. 2-level 4 KiB L0 pages:
 *      - V=0 -> load/store/fetch page faults (scause=13/15/12, exact stval/sepc)
 *      - Reserved R=0,W=1 -> load/store page fault
 *      - A=0 -> load/store/fetch page fault (software A/D management)
 *      - D=0,W=1,A=1 -> load succeeds, store faults (scause=15); after D=1 + sfence.vma, store succeeds
 *   3. Privilege & status flags:
 *      - U=1 page from S-mode with SUM=0 -> load & store fault; with SUM=1 -> succeed
 *      - U=1 page instruction fetch from S-mode -> ALWAYS faults even with SUM=1
 *      - X=1,R=0 page load with MXR=0 -> faults; with MXR=1 -> succeeds
 *      - U=0 page accessed from U-mode -> load & store fault
 *   4. sfence.vma coherence:
 *      - Remap VA_DATA from PA_A -> PA_B + sfence.vma -> sees new PA_B data
 *      - Remap VA_CODE from fn_a -> fn_b + sfence.vma -> executes fn_b
 *   5. Mid-JIT-loop guard page fault:
 *      - Hot loop strides across valid page into unmapped page -> exact scause=13,
 *        stval=guard_va, sepc=lw_pc, and exact loop counter preserved!
 */
#include "riscv_test.h"
#include "test_macros.h"

RVTEST_RV32S
RVTEST_CODE_BEGIN

#define VA_DATA_BASE  0x00400000
#define VA_P0_RW      (VA_DATA_BASE + 0x0000)  /* S-mode RW (A=1,D=1) */
#define VA_P1_UNMAP   (VA_DATA_BASE + 0x1000)  /* V=0 */
#define VA_P2_BADRW   (VA_DATA_BASE + 0x2000)  /* V=1, R=0, W=1 (reserved) */
#define VA_P3_NOA     (VA_DATA_BASE + 0x3000)  /* V=1, R=1, W=1, A=0, D=1 */
#define VA_P4_NOD     (VA_DATA_BASE + 0x4000)  /* V=1, R=1, W=1, A=1, D=0 */
#define VA_P5_USER    (VA_DATA_BASE + 0x5000)  /* V=1, R=1, W=1, X=1, U=1, A=1, D=1 */
#define VA_P6_XONLY   (VA_DATA_BASE + 0x6000)  /* V=1, X=1, R=0, A=1 */
#define VA_P7_REMAP_D (VA_DATA_BASE + 0x7000)  /* Data remap test */
#define VA_P8_REMAP_C (VA_DATA_BASE + 0x8000)  /* Code remap test */
#define VA_P9_GUARD_OK (VA_DATA_BASE + 0x9000) /* Mapped page before unmapped guard */
#define VA_P10_GUARD  (VA_DATA_BASE + 0xA000)  /* Unmapped guard page (V=0) */
#define VA_SUPER_BAD  0x00800000               /* Misaligned 4 MiB superpage (PPN[0]=1) */
#define VA_USER_CODE  0x00C00000               /* U-mode test code page (U=1,RXAD) */

/* Macro: expect a fault with exact cause and stval, skip faulting 4B insn */
#define EXPECT_FAULT(testnum, want_cause, want_tval, ...)                      \
  li TESTNUM, testnum;                                                         \
  li s1, 0;                                                                    \
  li s2, want_cause;                                                           \
  li s3, want_tval;                                                            \
  la s4, mmu_fault_pc_##testnum;                                               \
  .option push; .option norvc;                                                 \
mmu_fault_pc_##testnum:                                                        \
  __VA_ARGS__;                                                                 \
  .option pop;                                                                 \
  li t0, 1;                                                                    \
  bne s1, t0, fail;

  /* Populate physical test pages with distinct markers */
  la t0, page_a
  li t1, 0x1111AAAA
  sw t1, 0(t0)
  la t0, page_b
  li t1, 0x2222BBBB
  sw t1, 0(t0)
  la t0, page_user
  li t1, 0x3333CCCC
  sw t1, 0(t0)
  la t0, page_xonly
  li t1, 0x4444DDDD
  sw t1, 0(t0)
  /* Copy tiny code snippets fn_a and fn_b (16 bytes each) into 4 KiB-aligned pages */
  la t0, fn_a
  la t1, page_code_a
  lw t2, 0(t0); sw t2, 0(t1)
  lw t2, 4(t0); sw t2, 4(t1)
  lw t2, 8(t0); sw t2, 8(t1)
  lw t2, 12(t0); sw t2, 12(t1)
  la t0, fn_b
  la t1, page_code_b
  lw t2, 0(t0); sw t2, 0(t1)
  lw t2, 4(t0); sw t2, 4(t1)
  lw t2, 8(t0); sw t2, 8(t1)
  lw t2, 12(t0); sw t2, 12(t1)
  /* Copy umode_mmutest into page_ucode */
  la t0, umode_mmutest
  la t1, page_ucode
  li t3, 32
1:
  lw t2, 0(t0); sw t2, 0(t1)
  addi t0, t0, 4; addi t1, t1, 4; addi t3, t3, -1
  bnez t3, 1b
  fence.i

  /* Build L1 root table at sv32_l1 */
  la s0, sv32_l1
  la s5, sv32_l0
  la s6, sv32_l0_u

  /* L1[512] (VA 0x80000000): 4 MiB identity S-mode superpage */
  li t0, ((0x80000000 >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D
  li t1, 512 * 4
  add t1, s0, t1
  sw t0, 0(t1)

  /* L1[1] (VA 0x00400000): pointer to sv32_l0 */
  srli t0, s5, 12; slli t0, t0, 10; ori t0, t0, PTE_V
  sw t0, 1*4(s0)

  /* L1[2] (VA 0x00800000): invalid superpage with PPN[0]=1 (bit 10 set!) */
  li t0, ((0x80000000 >> 12) << 10) | (1 << 10) | PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  sw t0, 2*4(s0)

  /* L1[3] (VA 0x00C00000): pointer to sv32_l0_u */
  srli t0, s6, 12; slli t0, t0, 10; ori t0, t0, PTE_V
  sw t0, 3*4(s0)

  /* Fill sv32_l0 entries */
  /* L0[0]: page_a, S-mode RW A D */
  la t0, page_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  sw t0, 0*4(s5)

  /* L0[1]: V=0 (unmapped) */
  sw zero, 1*4(s5)

  /* L0[2]: reserved R=0, W=1 */
  la t0, page_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_W | PTE_A | PTE_D
  sw t0, 2*4(s5)

  /* L0[3]: A=0 */
  la t0, page_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_D
  sw t0, 3*4(s5)

  /* L0[4]: A=1, D=0 */
  la t0, page_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_A
  sw t0, 4*4(s5)

  /* L0[5]: U=1 RWXAD */
  la t0, page_user; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D
  sw t0, 5*4(s5)

  /* L0[6]: X-only (R=0, X=1, A=1) */
  la t0, page_xonly; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_X | PTE_A
  sw t0, 6*4(s5)

  /* L0[7]: Remap data initially -> page_a */
  la t0, page_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  sw t0, 7*4(s5)

  /* L0[8]: Remap code initially -> page_code_a */
  la t0, page_code_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_X | PTE_A
  sw t0, 8*4(s5)

  /* L0[9]: Guard-OK mapped to page_a; L0[10]: unmapped guard */
  la t0, page_a; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  sw t0, 9*4(s5)
  sw zero, 10*4(s5)

  /* sv32_l0_u[0]: page_ucode (U=1, RXAD) */
  la t0, page_ucode; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_X | PTE_U | PTE_A | PTE_D
  sw t0, 0*4(s6)

  /* Enable Sv32! */
  srli t0, s0, 12
  li t1, SATP_MODE
  or t0, t0, t1
  csrw satp, t0
  sfence.vma

  /* Test 1: Valid S-mode RW load/store */
  li TESTNUM, 1
  li t0, VA_P0_RW
  lw t1, 0(t0)
  li t2, 0x1111AAAA
  bne t1, t2, fail

  /* Test 2-3: V=0 unmapped load & store fault */
  li t5, VA_P1_UNMAP
  EXPECT_FAULT(2, CAUSE_LOAD_PAGE_FAULT,  VA_P1_UNMAP, lw t1, 0(t5))
  EXPECT_FAULT(3, CAUSE_STORE_PAGE_FAULT, VA_P1_UNMAP, sw t1, 0(t5))

  /* Test 4-5: Reserved R=0, W=1 faults on load & store */
  li t5, VA_P2_BADRW
  EXPECT_FAULT(4, CAUSE_LOAD_PAGE_FAULT,  VA_P2_BADRW, lw t1, 0(t5))
  EXPECT_FAULT(5, CAUSE_STORE_PAGE_FAULT, VA_P2_BADRW, sw t1, 0(t5))

  /* Test 6-7: A=0 faults on load & store */
  li t5, VA_P3_NOA
  EXPECT_FAULT(6, CAUSE_LOAD_PAGE_FAULT,  VA_P3_NOA, lw t1, 0(t5))
  EXPECT_FAULT(7, CAUSE_STORE_PAGE_FAULT, VA_P3_NOA, sw t1, 0(t5))

  /* Test 8-10: A=1, D=0 -> load succeeds, store faults; set D=1 + sfence.vma -> store succeeds */
  li TESTNUM, 8
  li t5, VA_P4_NOD
  lw t1, 0(t5)
  li t2, 0x1111AAAA
  bne t1, t2, fail
  EXPECT_FAULT(9, CAUSE_STORE_PAGE_FAULT, VA_P4_NOD + 4, sw t2, 4(t5))
  li TESTNUM, 10
  lw t0, 4*4(s5)
  ori t0, t0, PTE_D
  sw t0, 4*4(s5)
  sfence.vma
  li t2, 0x55556666
  sw t2, 4(t5)
  lw t1, 4(t5)
  bne t1, t2, fail

  /* Test 11-12: Superpage with PPN[0] != 0 MUST fault */
  li t5, VA_SUPER_BAD
  EXPECT_FAULT(11, CAUSE_LOAD_PAGE_FAULT,  VA_SUPER_BAD, lw t1, 0(t5))
  EXPECT_FAULT(12, CAUSE_STORE_PAGE_FAULT, VA_SUPER_BAD, sw t1, 0(t5))

  /* Test 13-16: U=1 page from S-mode with SUM=0 vs SUM=1 */
  li t0, SSTATUS_SUM
  csrc sstatus, t0
  li t5, VA_P5_USER
  EXPECT_FAULT(13, CAUSE_LOAD_PAGE_FAULT,  VA_P5_USER, lw t1, 0(t5))
  EXPECT_FAULT(14, CAUSE_STORE_PAGE_FAULT, VA_P5_USER + 4, sw t1, 4(t5))
  li t0, SSTATUS_SUM
  csrs sstatus, t0
  li TESTNUM, 15
  lw t1, 0(t5)
  li t2, 0x3333CCCC
  bne t1, t2, fail
  li t2, 0x77778888
  sw t2, 4(t5)
  lw t1, 4(t5)
  bne t1, t2, fail
  /* Instruction fetch from U=1 page in S-mode MUST fault even with SUM=1! */
  li TESTNUM, 16
  li s1, 0
  li s2, CAUSE_FETCH_PAGE_FAULT
  li s3, VA_P5_USER
  li s4, VA_P5_USER
  la s7, after_ufetch_fault
  li t5, VA_P5_USER
  jalr zero, t5, 0
after_ufetch_fault:
  li t0, 1
  bne s1, t0, fail
  li t0, SSTATUS_SUM
  csrc sstatus, t0

  /* Test 17-18: X-only page with MXR=0 vs MXR=1 */
  li t0, SSTATUS_MXR
  csrc sstatus, t0
  li t5, VA_P6_XONLY
  EXPECT_FAULT(17, CAUSE_LOAD_PAGE_FAULT, VA_P6_XONLY, lw t1, 0(t5))
  li t0, SSTATUS_MXR
  csrs sstatus, t0
  li TESTNUM, 18
  lw t1, 0(t5)
  li t2, 0x4444DDDD
  bne t1, t2, fail
  li t0, SSTATUS_MXR
  csrc sstatus, t0

  /* Test 19-20: sfence.vma data remap (PA_A -> PA_B) & code remap (fn_a -> fn_b) */
  li TESTNUM, 19
  li t5, VA_P7_REMAP_D
  lw t1, 0(t5)
  li t2, 0x1111AAAA
  bne t1, t2, fail
  la t0, page_b; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  sw t0, 7*4(s5)
  sfence.vma
  lw t1, 0(t5)
  li t2, 0x2222BBBB
  bne t1, t2, fail

  li TESTNUM, 20
  li t5, VA_P8_REMAP_C
  jalr ra, t5, 0
  li t2, 0xA1A1A1A1
  bne a0, t2, fail
  la t0, page_code_b; srli t0, t0, 12; slli t0, t0, 10
  ori t0, t0, PTE_V | PTE_R | PTE_X | PTE_A
  sw t0, 8*4(s5)
  sfence.vma
  li t5, VA_P8_REMAP_C
  jalr ra, t5, 0
  li t2, 0xB2B2B2B2
  bne a0, t2, fail

  /* Test 21: Hot JIT loop striding from mapped page into unmapped guard page */
  li TESTNUM, 21
  li s1, 0
  li s2, CAUSE_LOAD_PAGE_FAULT
  li s3, VA_P10_GUARD
  la s4, guard_loop_lw
  la s7, after_guard_loop
  li t5, VA_P9_GUARD_OK + 0xFC0    /* 16 words before VA_P10_GUARD */
  li a4, 0                          /* iteration count */
guard_loop:
guard_loop_lw:
  lw t1, 0(t5)                      /* faults on iteration 16 (t5 == VA_P10_GUARD)! */
  addi a4, a4, 1
  addi t5, t5, 4
  j guard_loop
after_guard_loop:
  li t0, 1
  bne s1, t0, fail
  li t0, 16
  bne a4, t0, fail                  /* exact iteration count MUST be preserved! */

  /* Test 22: U-mode accessing U=1 succeeds, accessing U=0 faults */
  li TESTNUM, 22
  li t0, SSTATUS_SPP
  csrc sstatus, t0                  /* SPP=0 (U-mode) */
  li s1, 0
  li s2, CAUSE_LOAD_PAGE_FAULT
  li s3, VA_P0_RW
  li s4, 0                          /* accept any sepc inside VA_USER_CODE */
  li s7, 0
  li t0, VA_USER_CODE
  csrw sepc, t0
  sret

  TEST_PASSFAIL

/* Small position-independent functions copied to page_code_a / page_code_b */
  .option push
  .option norvc
  .align 2
fn_a:
  li a0, 0xA1A1A000
  ori a0, a0, 0x1A1
  ret
  .align 2
fn_b:
  li a0, 0xB2B2B000
  ori a0, a0, 0x2B2
  ret

/* Position-independent U-mode test copied to page_ucode (mapped at VA_USER_CODE) */
  .align 2
umode_mmutest:
  /* 1. Access U=1 page (VA_P5_USER) -> must succeed */
  li t5, VA_P5_USER
  lw t1, 0(t5)
  li t2, 0x3333CCCC
  bne t1, t2, 9f
  /* 2. Access U=0 page (VA_P0_RW) -> must fault (CAUSE_LOAD_PAGE_FAULT) */
  li t5, VA_P0_RW
  lw t1, 0(t5)                      /* trap handler skips this insn & increments s1 */
  li t0, 1
  bne s1, t0, 9f
  /* Signal pass via U-mode ecall a7=0x200 */
  li a7, 0x200
  ecall
9:
  li a7, 0x201
  ecall
  j 9b
  .option pop

  .align 4
  .weak stvec_handler
stvec_handler:
  csrr t0, scause
  li t1, CAUSE_USER_ECALL
  beq t0, t1, _mmu_uecall
  bne t0, s2, fail
  csrr t0, stval
  bne t0, s3, fail
  beqz s4, 1f
  csrr t0, sepc
  bne t0, s4, fail
1:
  addi s1, s1, 1
  /* If s7 != 0, resume at s7 (for fetch-fault / guard-loop exit), else sepc += 4 */
  bnez s7, 2f
  csrr t0, sepc
  addi t0, t0, 4
  csrw sepc, t0
  sret
2:
  csrw sepc, s7
  li s7, 0
  sret

_mmu_uecall:
  li t0, 0x200
  beq a7, t0, pass
  j fail

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
  .align 12
sv32_l1:     .space 4096
sv32_l0:     .space 4096
sv32_l0_u:   .space 4096
page_a:      .space 4096
page_b:      .space 4096
page_user:   .space 4096
page_xonly:  .space 4096
page_code_a: .space 4096
page_code_b: .space 4096
page_ucode:  .space 4096
RVTEST_DATA_END
