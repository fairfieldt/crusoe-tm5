/* Custom S-mode + U-mode architectural test: sstatus.FS state machine & SD bit.
 *
 * Verifies:
 *   1. FS=Off (0): FP loads, stores, compute, moves, comparisons, classifies,
 *      and FP CSR reads/writes (fcsr/frm/fflags) all trap with CAUSE_ILLEGAL_INSTRUCTION
 *      at exact sepc without modifying destination registers or memory.
 *   2. FS=Initial (1) & FS=Clean (2):
 *      - Pure FP reads (fsw, fsd, fmv.x.w, feq.d, fclass.d, frcsr, frrm, frflags)
 *        succeed and leave FS unchanged (SD == 0).
 *      - Any FPR write (flw, fld, fmv.w.x, fadd.s, fadd.d, fmadd.d, fcvt.d.w,
 *        fsgnj.d, fmin.d) or FP CSR write (fscsr, fsrm, fsflags) transitions
 *        FS -> Dirty (3) and sets sstatus.SD (bit 31) == 1.
 *   3. U-mode enforcement: FS=Off traps illegal insn in U-mode; FS=Clean -> Dirty
 *      on FPR write in U-mode.
 */
#include "riscv_test.h"
#include "test_macros.h"

RVTEST_RV32S
RVTEST_CODE_BEGIN

#define FS_OFF     (0 << 13)
#define FS_INITIAL (1 << 13)
#define FS_CLEAN   (2 << 13)
#define FS_DIRTY   (3 << 13)

/* Helper macro: run `...` with FS=Off, assert it traps illegal at exact PC */
#define EXPECT_FP_TRAP(testnum, ...)                                           \
  li TESTNUM, testnum;                                                         \
  li t0, SSTATUS_FS;                                                           \
  csrc sstatus, t0;                                                            \
  li s1, 0;                        /* trap flag */                             \
  la s2, fp_trap_pc_##testnum;     /* expected sepc */                         \
  .option push; .option norvc;                                                 \
fp_trap_pc_##testnum:                                                          \
  __VA_ARGS__;                                                                 \
  .option pop;                                                                 \
  /* Must have trapped and incremented s1 */                                   \
  li t0, 1;                                                                    \
  bne s1, t0, fail;

/* Helper macro: verify FS stays unchanged (expected_fs, SD=0) across read-only FP op */
#define EXPECT_FS_UNCHANGED(testnum, init_fs, ...)                             \
  li TESTNUM, testnum;                                                         \
  li t0, SSTATUS_FS;                                                           \
  csrc sstatus, t0;                                                            \
  li t0, init_fs;                                                              \
  csrs sstatus, t0;                                                            \
  __VA_ARGS__;                                                                 \
  csrr t1, sstatus;                                                            \
  li t2, SSTATUS_FS | SSTATUS_SD;                                              \
  and t1, t1, t2;                                                              \
  li t2, init_fs;                                                              \
  bne t1, t2, fail;

/* Helper macro: verify FP op transitions FS from init_fs -> Dirty (3) and SD=1 */
#define EXPECT_FS_DIRTY(testnum, init_fs, ...)                                 \
  li TESTNUM, testnum;                                                         \
  li t0, SSTATUS_FS;                                                           \
  csrc sstatus, t0;                                                            \
  li t0, init_fs;                                                              \
  csrs sstatus, t0;                                                            \
  __VA_ARGS__;                                                                 \
  csrr t1, sstatus;                                                            \
  li t2, SSTATUS_FS | SSTATUS_SD;                                              \
  and t1, t1, t2;                                                              \
  li t2, FS_DIRTY | SSTATUS_SD;                                                \
  bne t1, t2, fail;

  /* Prime f0, f1, f2 with known values while FS=Initial */
  li t0, SSTATUS_FS
  csrc sstatus, t0
  li t0, FS_INITIAL
  csrs sstatus, t0
  la s0, fp_buf
  fld f0, 0(s0)
  fld f1, 8(s0)
  flw f2, 16(s0)

  /* -----------------------------------------------------------------------
   * Part 1: FS = Off (0) MUST trap on every FP instruction & FP CSR access
   * ----------------------------------------------------------------------- */
  li s3, 0xCAFEBABE
  sw s3, 24(s0)
  mv a4, s3

  EXPECT_FP_TRAP(1,  flw f3, 16(s0))
  EXPECT_FP_TRAP(2,  fld f3, 0(s0))
  EXPECT_FP_TRAP(3,  fsw f2, 24(s0))
  EXPECT_FP_TRAP(4,  fsd f0, 24(s0))
  /* Verify failed fsw/fsd did NOT overwrite memory at 24(s0) */
  li TESTNUM, 5
  lw t0, 24(s0)
  bne t0, s3, fail

  EXPECT_FP_TRAP(6,  fmv.x.w a4, f2)
  /* Verify failed fmv.x.w did NOT clobber a4 */
  li TESTNUM, 7
  bne a4, s3, fail

  EXPECT_FP_TRAP(8,  fmv.w.x f3, a4)
  EXPECT_FP_TRAP(9,  fadd.s f3, f2, f2)
  EXPECT_FP_TRAP(10, fadd.d f3, f0, f1)
  EXPECT_FP_TRAP(11, fmadd.d f3, f0, f1, f0)
  EXPECT_FP_TRAP(12, fcvt.d.w f3, a4)
  EXPECT_FP_TRAP(13, feq.d a4, f0, f1)
  EXPECT_FP_TRAP(14, fclass.d a4, f0)
  EXPECT_FP_TRAP(15, csrr a4, fcsr)
  EXPECT_FP_TRAP(16, csrr a4, frm)
  EXPECT_FP_TRAP(17, csrr a4, fflags)
  EXPECT_FP_TRAP(18, csrw fcsr, zero)
  EXPECT_FP_TRAP(19, csrw frm, zero)
  EXPECT_FP_TRAP(20, csrw fflags, zero)

  /* -----------------------------------------------------------------------
   * Part 2: FS = Initial / Clean: read-only FP ops MUST NOT dirty FS
   * ----------------------------------------------------------------------- */
  EXPECT_FS_UNCHANGED(21, FS_INITIAL, fsw f2, 24(s0))
  EXPECT_FS_UNCHANGED(22, FS_CLEAN,   fsd f0, 24(s0))
  EXPECT_FS_UNCHANGED(23, FS_CLEAN,   fmv.x.w a4, f2)
  EXPECT_FS_UNCHANGED(24, FS_CLEAN,   feq.d a4, f0, f1)
  EXPECT_FS_UNCHANGED(25, FS_CLEAN,   fclass.d a4, f0)
  EXPECT_FS_UNCHANGED(26, FS_CLEAN,   csrr a4, fcsr)
  EXPECT_FS_UNCHANGED(27, FS_CLEAN,   csrr a4, frm)
  EXPECT_FS_UNCHANGED(28, FS_CLEAN,   csrr a4, fflags)
  /* csrrs rd, fcsr, x0 is a read-only CSR op and must NOT dirty FS */
  EXPECT_FS_UNCHANGED(29, FS_CLEAN,   csrrs a4, fcsr, x0)

  /* -----------------------------------------------------------------------
   * Part 3: FS = Initial / Clean -> Dirty (3) + SD=1 on any FPR/FCSR write
   * ----------------------------------------------------------------------- */
  EXPECT_FS_DIRTY(30, FS_INITIAL, flw f3, 16(s0))
  EXPECT_FS_DIRTY(31, FS_CLEAN,   fld f3, 0(s0))
  EXPECT_FS_DIRTY(32, FS_CLEAN,   fmv.w.x f3, s3)
  EXPECT_FS_DIRTY(33, FS_CLEAN,   fadd.s f3, f2, f2)
  EXPECT_FS_DIRTY(34, FS_CLEAN,   fadd.d f3, f0, f1)
  EXPECT_FS_DIRTY(35, FS_CLEAN,   fmadd.d f3, f0, f1, f0)
  EXPECT_FS_DIRTY(36, FS_CLEAN,   fcvt.d.w f3, s3)
  EXPECT_FS_DIRTY(37, FS_CLEAN,   fsgnj.d f3, f0, f1)
  EXPECT_FS_DIRTY(38, FS_CLEAN,   fmin.d f3, f0, f1)
  EXPECT_FS_DIRTY(39, FS_CLEAN,   csrw fcsr, zero)
  EXPECT_FS_DIRTY(40, FS_CLEAN,   csrw frm, zero)
  EXPECT_FS_DIRTY(41, FS_CLEAN,   csrw fflags, zero)

  /* -----------------------------------------------------------------------
   * Part 4: U-mode FS=Off trap + FS=Clean -> Dirty transition
   * ----------------------------------------------------------------------- */
  li TESTNUM, 42
  li t0, SSTATUS_FS | SSTATUS_SPP
  csrc sstatus, t0               /* FS=Off, SPP=0 (U-mode) */
  li s1, 0
  la s2, umode_fp_trap_pc
  la t0, umode_entry
  csrw sepc, t0
  sret

umode_entry:
umode_fp_trap_pc:
  fadd.d f3, f0, f1              /* MUST trap illegal insn from U-mode! */
  li t0, 1
  bne s1, t0, fail

  /* Now U-mode asks S-mode via ecall(a7=0x101) to set FS=Clean and return */
  li TESTNUM, 43
  li a7, 0x101
  ecall
  /* Execute FPR write in U-mode */
  fadd.d f3, f0, f1
  /* Ask S-mode via ecall(a7=0x102) to verify FS==Dirty && SD==1 and pass */
  li a7, 0x102
  ecall
  j fail

  TEST_PASSFAIL

  .align 4
  .weak stvec_handler
stvec_handler:
  csrr t0, scause
  li t1, CAUSE_ILLEGAL_INSTRUCTION
  beq t0, t1, handle_ill
  li t1, CAUSE_USER_ECALL
  beq t0, t1, handle_uecall
  j fail

handle_ill:
  csrr t0, sepc
  bne t0, s2, fail
  addi s1, s1, 1
  addi t0, t0, 4
  csrw sepc, t0
  sret

handle_uecall:
  li t0, 0x101
  beq a7, t0, uecall_set_clean
  li t0, 0x102
  beq a7, t0, uecall_check_dirty
  j fail

uecall_set_clean:
  li t0, SSTATUS_FS
  csrc sstatus, t0
  li t0, FS_CLEAN
  csrs sstatus, t0
  csrr t0, sepc
  addi t0, t0, 4
  csrw sepc, t0
  sret

uecall_check_dirty:
  csrr t0, sstatus
  li t1, SSTATUS_FS | SSTATUS_SD
  and t0, t0, t1
  li t1, FS_DIRTY | SSTATUS_SD
  bne t0, t1, fail
  j pass

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
  .align 3
fp_buf:
  .double 1.5
  .double 2.25
  .float  3.5
  .word   0
  .word   0
  .word   0
  .word   0
RVTEST_DATA_END
