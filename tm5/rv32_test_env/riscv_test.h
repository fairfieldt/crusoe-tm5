/* S-mode + Sv32 test environment header for official riscv-tests running on
 * Crusoe TM5800 Stage-2 RV32GC+Sv32 OpenSBI CMS (`rv32_stage2_cms.py`).
 *
 * Supports two execution modes selected at compile time:
 *   - Default (-p-): Bare S-mode at 0x80000000 (satp = 0).
 *   - -DRVTEST_SV32_V (-v-): S-mode sets up a 2-level Sv32 page table mapping
 *       VA 0x80000000 -> PA 0x80000000 (4 MiB S-mode superpage, U=0)
 *       VA 0x00400000 -> PA 0x80010000 (64 x 4 KiB U-mode L0 pages, U=1)
 *     and drops into U-mode via sret to execute the unmodified test.
 *
 * Optional:
 *   - -DRVTEST_EMULATE_MISALIGNED: enables an S-mode misaligned load/store
 *     trap handler (verifying scause=4/6, stval, sepc) for rv32ui/ma_data.S.
 *
 * Exit convention (safe from BOTH U-mode and S-mode):
 *   PASS: gp = 1, a0 = 0, a7 = 8, ecall
 *   FAIL: gp = (TESTNUM << 1) | 1, a0 = TESTNUM, a7 = 8, ecall
 * In S-mode, ecall with a7=8 invokes Stage-2 SBI legacy SHUTDOWN cleanly
 * while preserving gp/a0 in the RV32 register file. In U-mode, ecall traps
 * to _smode_trap_vector (or the test's .weak stvec_handler), which records
 * tohost and invokes SBI SHUTDOWN.
 */
#ifndef _ENV_SMODE_RISCV_TEST_H
#define _ENV_SMODE_RISCV_TEST_H

#include "encoding.h"

#define TESTNUM gp

#define RVTEST_RV32U   _RVTEST_SMODE_INIT(0)
#define RVTEST_RV32UF  _RVTEST_SMODE_INIT(1)
#define RVTEST_RV32S   _RVTEST_SMODE_INIT(0)
#define RVTEST_RV32M   _RVTEST_SMODE_INIT(0)

#define RVTEST_RV64U   RVTEST_RV32U
#define RVTEST_RV64UF  RVTEST_RV32UF
#define RVTEST_RV64S   RVTEST_RV32S
#define RVTEST_RV64M   RVTEST_RV32M

#ifdef RVTEST_SV32_V

#define _RVTEST_SMODE_INIT(enable_fp)                                          \
  .section .text.init;                                                         \
  .align 6;                                                                    \
  .weak stvec_handler;                                                         \
  .globl _start;                                                               \
_start:                                                                        \
  /* Set S-mode trap vector (direct to .weak stvec_handler if defined) */       \
  lw t0, _stvec_handler_ptr;                                                   \
  bnez t0, 801f;                                                               \
  la t0, _smode_trap_vector;                                                   \
801:                                                                           \
  csrw stvec, t0;                                                              \
  csrw sscratch, zero;                                                         \
  csrw sie, zero;                                                              \
  csrw sip, zero;                                                              \
  /* Build 2-level Sv32 page tables:                                        */ \
  /*   L1[512] (VA 0x80000000): 4 MiB superpage -> PA 0x80000000 (S, RWXAD) */ \
  /*   L1[1]   (VA 0x00400000): pointer -> _sv32_l0                         */ \
  /*   L0[0..63]: 64 x 4 KiB pages VA 0x00400000 -> PA 0x80010000 (U,RWXAD) */ \
  la t0, _sv32_l1;                                                             \
  la t1, _sv32_l0;                                                             \
  /* L1[512] at t0 + 2048 */                                                   \
  li t2, ((0x80000000 >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D; \
  li t3, 2048;                                                                 \
  add t3, t0, t3;                                                              \
  sw t2, 0(t3);                                                                \
  /* L1[1] at t0 + 4 */                                                        \
  srli t2, t1, 12;                                                             \
  slli t2, t2, 10;                                                             \
  ori t2, t2, PTE_V;                                                           \
  sw t2, 4(t0);                                                                \
  /* Fill L0[0..63] mapping PA 0x80010000..0x8004FFFF */                       \
  li t2, ((0x80010000 >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D; \
  li t3, 64;                                                                   \
  mv t4, t1;                                                                   \
1:                                                                             \
  sw t2, 0(t4);                                                                \
  li t5, (1 << 10);                                                            \
  add t2, t2, t5;                                                              \
  addi t4, t4, 4;                                                              \
  addi t3, t3, -1;                                                             \
  bnez t3, 1b;                                                                 \
  /* Enable Sv32 paging */                                                     \
  srli t0, t0, 12;                                                             \
  li t1, SATP_MODE;                                                            \
  or t0, t0, t1;                                                               \
  csrw satp, t0;                                                               \
  sfence.vma;                                                                  \
  /* Initialize sstatus: FS=Initial (1<<13), SPP=0 (drop to U-mode) */         \
  li t0, (1 << 13);                                                            \
  csrw sstatus, t0;                                                            \
  csrw fcsr, zero;                                                             \
  /* Enter U-mode at _test_code_start (VA 0x00400000) */                       \
  la t0, _test_code_start;                                                     \
  csrw sepc, t0;                                                               \
  li gp, 0;                                                                    \
  sret;                                                                        \
  _RVTEST_TRAP_VECTOR;                                                         \
  _RVTEST_TOHOST_AND_PT

#else /* Bare S-mode (-p-) */

#define _RVTEST_SMODE_INIT(enable_fp)                                          \
  .section .text.init;                                                         \
  .align 6;                                                                    \
  .weak stvec_handler;                                                         \
  .globl _start;                                                               \
_start:                                                                        \
  lw t0, _stvec_handler_ptr;                                                   \
  bnez t0, 802f;                                                               \
  la t0, _smode_trap_vector;                                                   \
802:                                                                           \
  csrw stvec, t0;                                                              \
  csrw sscratch, zero;                                                         \
  csrw sie, zero;                                                              \
  csrw sip, zero;                                                              \
  csrw satp, zero;                                                             \
  /* Enable FS=Initial (1<<13) and clear fcsr */                               \
  li t0, (1 << 13);                                                            \
  csrw sstatus, t0;                                                            \
  csrw fcsr, zero;                                                             \
  li gp, 0;                                                                    \
  j _test_code_start;                                                          \
  _RVTEST_TRAP_VECTOR;                                                         \
  _RVTEST_TOHOST_ONLY

#endif /* RVTEST_SV32_V */

#ifdef RVTEST_EMULATE_MISALIGNED
#define _RVTEST_MISALIGNED_HOOK                                                \
  csrr t0, scause;                                                             \
  li t1, CAUSE_MISALIGNED_LOAD;                                                \
  beq t0, t1, _emul_misaligned;                                                \
  li t1, CAUSE_MISALIGNED_STORE;                                               \
  beq t0, t1, _emul_misaligned;
#define _RVTEST_MISALIGNED_IMPL _RVTEST_MISALIGNED_EMULATOR
#else
#define _RVTEST_MISALIGNED_HOOK
#define _RVTEST_MISALIGNED_IMPL
#endif

#define _RVTEST_TRAP_VECTOR                                                    \
  .align 2;                                                                    \
_stvec_handler_ptr:                                                            \
  .word stvec_handler;                                                         \
  .align 4;                                                                    \
_smode_trap_vector:                                                            \
  /* Save t0, t1 before inspecting scause */                                   \
  csrw sscratch, sp;                                                           \
  la sp, _trap_regs;                                                           \
  sw t0, 5*4(sp);                                                              \
  sw t1, 6*4(sp);                                                              \
  _RVTEST_MISALIGNED_HOOK                                                      \
  /* Check U-mode ECALL (RVTEST_PASS / RVTEST_FAIL from -v- mode) */           \
  csrr t0, scause;                                                             \
  li t1, CAUSE_USER_ECALL;                                                     \
  bne t0, t1, _smode_unexpected_trap;                                          \
  li t1, 8;                                                                    \
  bne a7, t1, _smode_unexpected_trap;                                          \
  la t0, tohost;                                                               \
  sw gp, 0(t0);                                                                \
  /* Invoke Stage-2 SBI legacy SHUTDOWN preserving gp and a0 */                \
  ecall;                                                                       \
1: j 1b;                                                                       \
_smode_unexpected_trap:                                                        \
  csrr a0, scause;                                                             \
  csrr a1, sepc;                                                               \
  csrr a2, stval;                                                              \
  li t1, 0x8000;                                                               \
  or gp, a0, t1;                                                               \
  slli gp, gp, 1;                                                              \
  ori gp, gp, 1;                                                               \
  la t0, tohost;                                                               \
  sw gp, 0(t0);                                                                \
  li a7, 8;                                                                    \
  ecall;                                                                       \
1: j 1b;                                                                       \
  _RVTEST_MISALIGNED_IMPL

/* Compact S-mode misaligned load/store emulator for rv32ui/ma_data.S.
 * On entry: sscratch holds original sp, sp = &_trap_regs, t0 & t1 already saved.
 */
#define _RVTEST_MISALIGNED_EMULATOR                                            \
_emul_misaligned:                                                              \
  sw x1,   1*4(sp); sw x3,   3*4(sp); sw x4,   4*4(sp);                        \
  sw x7,   7*4(sp); sw x8,   8*4(sp); sw x9,   9*4(sp);                        \
  sw x10, 10*4(sp); sw x11, 11*4(sp); sw x12, 12*4(sp);                        \
  sw x13, 13*4(sp); sw x14, 14*4(sp); sw x15, 15*4(sp);                        \
  sw x16, 16*4(sp); sw x17, 17*4(sp); sw x18, 18*4(sp);                        \
  sw x19, 19*4(sp); sw x20, 20*4(sp); sw x21, 21*4(sp);                        \
  sw x22, 22*4(sp); sw x23, 23*4(sp); sw x24, 24*4(sp);                        \
  sw x25, 25*4(sp); sw x26, 26*4(sp); sw x27, 27*4(sp);                        \
  sw x28, 28*4(sp); sw x29, 29*4(sp); sw x30, 30*4(sp);                        \
  sw x31, 31*4(sp);                                                            \
  csrr t0, sscratch;                                                           \
  sw t0, 2*4(sp);                                                              \
  sw zero, 0*4(sp);                                                            \
  /* Enable SUM=1 temporarily so S-mode can access U-mode pages in -v- mode */ \
  li t0, SSTATUS_SUM;                                                          \
  csrs sstatus, t0;                                                            \
  /* Fetch 32-bit instruction at sepc via byte loads */                        \
  csrr s0, sepc;                                                               \
  lbu s1, 0(s0);                                                               \
  lbu t1, 1(s0); slli t1, t1, 8;  or s1, s1, t1;                               \
  lbu t1, 2(s0); slli t1, t1, 16; or s1, s1, t1;                               \
  lbu t1, 3(s0); slli t1, t1, 24; or s1, s1, t1;                               \
  csrr s2, stval;               /* faulting address */                         \
  andi s3, s1, 0x7F;            /* opcode */                                   \
  srli s4, s1, 12; andi s4, s4, 7; /* funct3 */                                \
  li t0, 0x03;                                                                 \
  beq s3, t0, _emul_load;                                                      \
  li t0, 0x23;                                                                 \
  beq s3, t0, _emul_store;                                                     \
  j _smode_unexpected_trap;                                                    \
_emul_load:                                                                    \
  srli s5, s1, 7; andi s5, s5, 31; /* rd */                                    \
  li t0, 1; beq s4, t0, _emul_lh;                                              \
  li t0, 5; beq s4, t0, _emul_lhu;                                             \
  li t0, 2; beq s4, t0, _emul_lw;                                              \
  j _smode_unexpected_trap;                                                    \
_emul_lh:                                                                      \
  lbu t2, 0(s2); lb t3, 1(s2); slli t3, t3, 8; or t2, t2, t3;                  \
  j _emul_load_wb;                                                             \
_emul_lhu:                                                                     \
  lbu t2, 0(s2); lbu t3, 1(s2); slli t3, t3, 8; or t2, t2, t3;                 \
  j _emul_load_wb;                                                             \
_emul_lw:                                                                      \
  lbu t2, 0(s2);                                                               \
  lbu t3, 1(s2); slli t3, t3, 8;  or t2, t2, t3;                               \
  lbu t3, 2(s2); slli t3, t3, 16; or t2, t2, t3;                               \
  lbu t3, 3(s2); slli t3, t3, 24; or t2, t2, t3;                               \
_emul_load_wb:                                                                 \
  beqz s5, _emul_done;                                                         \
  slli s5, s5, 2;                                                              \
  add s5, sp, s5;                                                              \
  sw t2, 0(s5);                                                                \
  j _emul_done;                                                                \
_emul_store:                                                                   \
  srli s5, s1, 20; andi s5, s5, 31; /* rs2 */                                  \
  slli s5, s5, 2;                                                              \
  add s5, sp, s5;                                                              \
  lw t2, 0(s5);                                                                \
  li t0, 1; beq s4, t0, _emul_sh;                                              \
  li t0, 2; beq s4, t0, _emul_sw;                                              \
  j _smode_unexpected_trap;                                                    \
_emul_sh:                                                                      \
  sb t2, 0(s2); srli t2, t2, 8; sb t2, 1(s2);                                  \
  j _emul_done;                                                                \
_emul_sw:                                                                      \
  sb t2, 0(s2);                                                                \
  srli t2, t2, 8;  sb t2, 1(s2);                                               \
  srli t2, t2, 8;  sb t2, 2(s2);                                               \
  srli t2, t2, 8;  sb t2, 3(s2);                                               \
_emul_done:                                                                    \
  addi s0, s0, 4;                                                              \
  csrw sepc, s0;                                                               \
  li t0, SSTATUS_SUM;                                                          \
  csrc sstatus, t0;                                                            \
  lw x1,   1*4(sp); lw x3,   3*4(sp); lw x4,   4*4(sp);                        \
  lw x5,   5*4(sp); lw x6,   6*4(sp); lw x7,   7*4(sp);                        \
  lw x8,   8*4(sp); lw x9,   9*4(sp); lw x10, 10*4(sp);                        \
  lw x11, 11*4(sp); lw x12, 12*4(sp); lw x13, 13*4(sp);                        \
  lw x14, 14*4(sp); lw x15, 15*4(sp); lw x16, 16*4(sp);                        \
  lw x17, 17*4(sp); lw x18, 18*4(sp); lw x19, 19*4(sp);                        \
  lw x20, 20*4(sp); lw x21, 21*4(sp); lw x22, 22*4(sp);                        \
  lw x23, 23*4(sp); lw x24, 24*4(sp); lw x25, 25*4(sp);                        \
  lw x26, 26*4(sp); lw x27, 27*4(sp); lw x28, 28*4(sp);                        \
  lw x29, 29*4(sp); lw x30, 30*4(sp); lw x31, 31*4(sp);                        \
  lw sp,   2*4(sp);                                                            \
  sret;

#define _RVTEST_TOHOST_ONLY                                                    \
  .section .tohost, "aw", @progbits;                                           \
  .align 6; .globl tohost;   tohost:   .dword 0;                               \
  .align 6; .globl fromhost; fromhost: .dword 0;                               \
  .align 4; _trap_regs: .space 128;

#define _RVTEST_TOHOST_AND_PT                                                  \
  _RVTEST_TOHOST_ONLY                                                          \
  .section .sv32_pt, "aw", @nobits;                                            \
  .align 12; _sv32_l1: .space 4096;                                            \
  .align 12; _sv32_l0: .space 4096;

#define RVTEST_CODE_BEGIN                                                      \
  .section .text;                                                              \
  .align 2;                                                                    \
  .globl _test_code_start;                                                     \
_test_code_start:

#define RVTEST_CODE_END                                                        \
  unimp

#define RVTEST_PASS                                                            \
  fence;                                                                       \
  li TESTNUM, 1;                                                               \
  li a0, 0;                                                                    \
  li a7, 8;                                                                    \
  ecall;                                                                       \
999: j 999b;

#define RVTEST_FAIL                                                            \
  fence;                                                                       \
  beqz TESTNUM, 997f;                                                          \
  j 998f;                                                                      \
997:                                                                           \
  li TESTNUM, 1;                                                               \
998:                                                                           \
  mv a0, TESTNUM;                                                              \
  slli TESTNUM, TESTNUM, 1;                                                    \
  ori TESTNUM, TESTNUM, 1;                                                     \
  li a7, 8;                                                                    \
  ecall;                                                                       \
996: j 996b;

#define RVTEST_DATA_BEGIN                                                      \
  .align 4;                                                                    \
  .globl begin_signature; begin_signature:

#define RVTEST_DATA_END                                                        \
  .align 4;                                                                    \
  .globl end_signature; end_signature:

#endif /* _ENV_SMODE_RISCV_TEST_H */
