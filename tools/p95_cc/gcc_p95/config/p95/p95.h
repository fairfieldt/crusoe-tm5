/* Target definitions for Transmeta Crusoe P95 (TM5800 VLIW) in GNU GCC 3.0.4.

   Clean-room implementation matching the empirically recovered P95 C ABI:
     - Arguments: r40..r45 (6 words); return value: r40 (r40:r41 for 64-bit)
     - Stack pointer: r47 (16-byte aligned, -fomit-frame-pointer)
     - Fixed architectural registers: r23 (reserved), r47 (sp), r62 (sink), r63 (zero)
     - Partition 1 (default): full-reg + CMIT + optional x86-flag compare domain
     - Partition 2 (-mpreserve-guest): fixes r0..r24 + x86 EFLAGS, uses r25..r33 callee-saved
     - Boot ROM / libgcc (-mno-commit): non-committing bundles, native flags only
*/

#ifndef GCC_P95_H
#define GCC_P95_H

#define TARGET_CPU_CPP_BUILTINS()
#define CPP_PREDEFINES "-D__p95__ -D__TM5800__ -D__TRANSMETA__"

extern int target_flags;

#define MASK_COMMIT          0x0001
#define MASK_PRESERVE_GUEST  0x0002
#define MASK_X86_FLAGS       0x0004
#define MASK_IRAM_TRAMPOLINE 0x0008

#define TARGET_COMMIT          ((target_flags & MASK_COMMIT) != 0)
#define TARGET_PRESERVE_GUEST  ((target_flags & MASK_PRESERVE_GUEST) != 0)
#define TARGET_X86_FLAGS       ((target_flags & MASK_X86_FLAGS) != 0 && !TARGET_PRESERVE_GUEST && TARGET_COMMIT)
#define TARGET_IRAM_TRAMPOLINE ((target_flags & MASK_IRAM_TRAMPOLINE) != 0)

#define TARGET_DEFAULT (MASK_COMMIT | MASK_IRAM_TRAMPOLINE)

#define TARGET_SWITCHES \
  { { "commit",           MASK_COMMIT,          "Emit CMIT bit on VLIW bundles" }, \
    { "no-commit",       -MASK_COMMIT,          "Disable CMIT bit on VLIW bundles" }, \
    { "preserve-guest",   MASK_PRESERVE_GUEST,  "Fix r0..r24 and x86 EFLAGS (CMS Partition 2)" }, \
    { "no-preserve-guest",-MASK_PRESERVE_GUEST, "Use full register file (CMS Partition 1)" }, \
    { "x86-flags",        MASK_X86_FLAGS,       "Use x86 EFLAGS domain for comparisons/branches" }, \
    { "no-x86-flags",    -MASK_X86_FLAGS,       "Use native flags domain only" }, \
    { "iram-trampoline",  MASK_IRAM_TRAMPOLINE, "Use IRAM %link delay slide trampolines" }, \
    { "no-iram-trampoline",-MASK_IRAM_TRAMPOLINE,"Use inline NOPs+FENCE instead of IRAM slide" }, \
    { "",                 TARGET_DEFAULT,       0 } }

#define TARGET_VERSION fprintf (stderr, " (Transmeta Crusoe P95 TM5800 VLIW)")

#define OVERRIDE_OPTIONS p95_override_options ()
#define CONDITIONAL_REGISTER_USAGE p95_conditional_register_usage ()
#define CAN_DEBUG_WITHOUT_FP 1

/* Storage Layout — 32-bit little-endian */
#define BITS_BIG_ENDIAN 0
#define BYTES_BIG_ENDIAN 0
#define WORDS_BIG_ENDIAN 0
#define BITS_PER_UNIT 8
#define BITS_PER_WORD 32
#define UNITS_PER_WORD 4
#define POINTER_SIZE 32
#define PARM_BOUNDARY 32
#define STACK_BOUNDARY 128
#define FUNCTION_BOUNDARY 64
#define BIGGEST_ALIGNMENT 64
#define EMPTY_FIELD_BOUNDARY 32
#define STRUCTURE_SIZE_BOUNDARY 8
#define STRICT_ALIGNMENT 1
#define MAX_FIXED_MODE_SIZE 64

/* Data type sizes */
#define INT_TYPE_SIZE 32
#define SHORT_TYPE_SIZE 16
#define LONG_TYPE_SIZE 32
#define LONG_LONG_TYPE_SIZE 64
#define FLOAT_TYPE_SIZE 32
#define DOUBLE_TYPE_SIZE 64
#define LONG_DOUBLE_TYPE_SIZE 64
#define DEFAULT_SIGNED_CHAR 1
#define WCHAR_TYPE "int"
#define WCHAR_TYPE_SIZE 32

#define TARGET_BELL    007
#define TARGET_BS      010
#define TARGET_TAB     011
#define TARGET_NEWLINE 012
#define TARGET_VT      013
#define TARGET_FF      014
#define TARGET_CR      015

/* Registers:
   0..61  : general purpose r0..r61
   62     : r62 (%sink, fixed)
   63     : r63 (%zero, fixed)
   64     : cc (condition code reg, fixed)
   65     : ap (soft arg pointer, eliminated to sp=r47, fixed)
*/
#define FIRST_PSEUDO_REGISTER 66

#define P95_SP_REGNUM   47
#define P95_FP_REGNUM   46
#define P95_SINK_REGNUM 62
#define P95_ZERO_REGNUM 63
#define P95_CC_REGNUM   64
#define P95_AP_REGNUM   65

#define P95_FIRST_ARG_REGNUM 40
#define P95_NUM_ARG_REGS     6

#define FIXED_REGISTERS \
{ /* r0..r7   */ 0, 0, 0, 0, 0, 0, 0, 0, \
  /* r8..r15  */ 0, 0, 0, 0, 0, 0, 0, 0, \
  /* r16..r23 */ 0, 0, 0, 0, 0, 0, 0, 1, \
  /* r24..r31 */ 0, 0, 0, 0, 0, 0, 0, 0, \
  /* r32..r39 */ 0, 0, 0, 0, 0, 0, 0, 0, \
  /* r40..r47 */ 0, 0, 0, 0, 0, 0, 1, 1, \
  /* r48..r55 */ 0, 0, 0, 0, 0, 0, 0, 0, \
  /* r56..r63 */ 0, 0, 0, 0, 0, 1, 1, 1, \
  /* cc, ap   */ 1, 1 }

/* Caller-saved = 1, Callee-saved = 0 (r11..r22, r25..r33) */
#define CALL_USED_REGISTERS \
{ /* r0..r7   */ 1, 1, 1, 1, 1, 1, 1, 1, \
  /* r8..r15  */ 1, 1, 1, 0, 0, 0, 0, 0, \
  /* r16..r23 */ 0, 0, 0, 0, 0, 0, 0, 1, \
  /* r24..r31 */ 1, 0, 0, 0, 0, 0, 0, 0, \
  /* r32..r39 */ 0, 0, 1, 1, 1, 1, 1, 1, \
  /* r40..r47 */ 1, 1, 1, 1, 1, 1, 1, 1, \
  /* r48..r55 */ 1, 1, 1, 1, 1, 1, 1, 1, \
  /* r56..r63 */ 1, 1, 1, 1, 1, 1, 1, 1, \
  /* cc, ap   */ 1, 1 }

/* Empirically recovered REG_ALLOC_ORDER from CMS 4.3.0#7 */
#define REG_ALLOC_ORDER \
{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 24, \
  34, 35, 36, 37, 38, 39, 60, 59, 58, \
  40, 41, 42, 43, 44, 45, \
  48, 49, 50, 51, 52, 53, 54, 55, 56, 57, \
  11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, \
  25, 26, 27, 28, 29, 30, 31, 32, 33, \
  23, 46, 47, 61, 62, 63, 64, 65 }

#define HARD_REGNO_NREGS(REGNO, MODE) \
  ((GET_MODE_SIZE (MODE) + UNITS_PER_WORD - 1) / UNITS_PER_WORD)

#define HARD_REGNO_MODE_OK(REGNO, MODE) \
  ((REGNO) == P95_CC_REGNUM ? (GET_MODE_CLASS (MODE) == MODE_CC) \
   : (GET_MODE_CLASS (MODE) != MODE_CC \
      && ((GET_MODE_SIZE (MODE) <= UNITS_PER_WORD) || (((REGNO) & 1) == 0))))

#define MODES_TIEABLE_P(MODE1, MODE2) \
  (GET_MODE_CLASS (MODE1) == GET_MODE_CLASS (MODE2))

/* Register classes */
enum reg_class
{
  NO_REGS,
  SIBCALL_REGS,
  GENERAL_REGS,
  ALL_REGS,
  LIM_REG_CLASSES
};

#define N_REG_CLASSES ((int) LIM_REG_CLASSES)
#define REG_CLASS_NAMES { "NO_REGS", "SIBCALL_REGS", "GENERAL_REGS", "ALL_REGS" }

/* 3 x 32-bit words covering 66 registers */
#define REG_CLASS_CONTENTS \
{ { 0x00000000, 0x00000000, 0x00000000 }, /* NO_REGS */ \
  { 0x010007FF, 0x1FFFFFFC, 0x00000000 }, /* SIBCALL_REGS (caller-saved GPRs) */ \
  { 0xFFFFFFFF, 0xFFFFFFFF, 0x00000002 }, /* GENERAL_REGS (r0..r63 + ap) */ \
  { 0xFFFFFFFF, 0xFFFFFFFF, 0x00000003 }  /* ALL_REGS */ \
}

#define REGNO_REG_CLASS(REGNO) \
  ((REGNO) == P95_CC_REGNUM ? ALL_REGS : GENERAL_REGS)

#define BASE_REG_CLASS GENERAL_REGS
#define INDEX_REG_CLASS NO_REGS

#define REG_CLASS_FROM_LETTER(C) \
  ((C) == 'c' ? SIBCALL_REGS : NO_REGS)

#define REGNO_OK_FOR_BASE_P(REGNO) \
  ((REGNO) < 64 || (REGNO) == P95_AP_REGNUM \
   || (reg_renumber && (unsigned) reg_renumber[REGNO] < 64))
#define REGNO_OK_FOR_INDEX_P(REGNO) 0

#define PREFERRED_RELOAD_CLASS(X, CLASS) (CLASS)
#define CLASS_MAX_NREGS(CLASS, MODE) HARD_REGNO_NREGS (0, MODE)

/* Constraint letters:
   I: signed 8-bit immediate (-128..127)
   J: zero (0)
   K: shift count (0..31)
   L: unsigned 8-bit immediate (0..255)
*/
#define CONST_OK_FOR_LETTER_P(VALUE, C) \
  ((C) == 'I' ? ((VALUE) >= -128 && (VALUE) <= 127) \
   : (C) == 'J' ? ((VALUE) == 0) \
   : (C) == 'K' ? ((VALUE) >= 0 && (VALUE) <= 31) \
   : (C) == 'L' ? ((VALUE) >= 0 && (VALUE) <= 255) \
   : 0)

#define CONST_DOUBLE_OK_FOR_LETTER_P(VALUE, C) 0
#define EXTRA_CONSTRAINT(OP, C) 0

/* Stack layout & frame elimination */
#define STACK_GROWS_DOWNWARD 1
#define STARTING_FRAME_OFFSET 0
#define FIRST_PARM_OFFSET(FUNDECL) 0

#define STACK_POINTER_REGNUM P95_SP_REGNUM
#define FRAME_POINTER_REGNUM P95_FP_REGNUM
#define ARG_POINTER_REGNUM   P95_AP_REGNUM
#define STATIC_CHAIN_REGNUM  39

#define FRAME_POINTER_REQUIRED 0
#define ELIMINABLE_REGS \
  { { ARG_POINTER_REGNUM, STACK_POINTER_REGNUM }, \
    { FRAME_POINTER_REGNUM, STACK_POINTER_REGNUM } }
#define CAN_ELIMINATE(FROM, TO) 1
#define INITIAL_ELIMINATION_OFFSET(FROM, TO, OFFSET) \
  ((OFFSET) = p95_initial_elimination_offset ((FROM), (TO)))

#define ACCUMULATE_OUTGOING_ARGS 1
#define OUTGOING_REG_PARM_STACK_SPACE 0
#define RETURN_POPS_ARGS(FUNDECL, FUNTYPE, SIZE) 0

/* Calling convention: r40..r45 args, r40 return */
#define FUNCTION_ARG_REGNO_P(N) \
  ((N) >= P95_FIRST_ARG_REGNUM && (N) < P95_FIRST_ARG_REGNUM + P95_NUM_ARG_REGS)

typedef int CUMULATIVE_ARGS;
#define INIT_CUMULATIVE_ARGS(CUM, FNTYPE, LIBNAME, INDIRECT) ((CUM) = 0)
#define FUNCTION_ARG_ADVANCE(CUM, MODE, TYPE, NAMED) \
  ((CUM) += ((MODE) != BLKmode \
             ? (GET_MODE_SIZE (MODE) + UNITS_PER_WORD - 1) / UNITS_PER_WORD \
             : (int_size_in_bytes (TYPE) + UNITS_PER_WORD - 1) / UNITS_PER_WORD))

#define FUNCTION_ARG(CUM, MODE, TYPE, NAMED) \
  ((CUM) < P95_NUM_ARG_REGS \
   ? gen_rtx_REG ((MODE), P95_FIRST_ARG_REGNUM + (CUM)) \
   : NULL_RTX)

#define FUNCTION_ARG_PARTIAL_NREGS(CUM, MODE, TYPE, NAMED) \
  (((CUM) < P95_NUM_ARG_REGS \
    && (CUM) + ((MODE) != BLKmode \
                ? (GET_MODE_SIZE (MODE) + UNITS_PER_WORD - 1) / UNITS_PER_WORD \
                : (int_size_in_bytes (TYPE) + UNITS_PER_WORD - 1) / UNITS_PER_WORD) \
       > P95_NUM_ARG_REGS) \
   ? P95_NUM_ARG_REGS - (CUM) : 0)

#define FUNCTION_VALUE(VALTYPE, FUNC) \
  gen_rtx_REG (TYPE_MODE (VALTYPE), P95_FIRST_ARG_REGNUM)
#define LIBCALL_VALUE(MODE) \
  gen_rtx_REG ((MODE), P95_FIRST_ARG_REGNUM)
#define FUNCTION_VALUE_REGNO_P(N) ((N) == P95_FIRST_ARG_REGNUM)

#define STRUCT_VALUE 0
#define DEFAULT_PCC_STRUCT_RETURN 0
#define FUNCTION_OK_FOR_SIBCALL(DECL) p95_function_ok_for_sibcall (DECL)

/* Trampolines (minimal stub) */
#define TRAMPOLINE_SIZE 32
#define INITIALIZE_TRAMPOLINE(TRAMP, FNADDR, CXT) abort ()

/* Addressing modes: TM5800 LSU strictly supports [rY] (register indirect only) */
#define MAX_REGS_PER_ADDRESS 1
#define HAVE_POST_INCREMENT 0
#define HAVE_PRE_DECREMENT 0

#ifdef REG_OK_STRICT
#define P95_STRICT_P 1
#define REG_OK_FOR_BASE_P(X) REGNO_OK_FOR_BASE_P (REGNO (X))
#else
#define P95_STRICT_P 0
#define REG_OK_FOR_BASE_P(X) (REGNO (X) < FIRST_PSEUDO_REGISTER || REGNO (X) >= FIRST_PSEUDO_REGISTER)
#endif
#define REG_OK_FOR_INDEX_P(X) 0

#define GO_IF_LEGITIMATE_ADDRESS(MODE, X, LABEL) \
  do { if (p95_legitimate_address_p ((MODE), (X), P95_STRICT_P)) goto LABEL; } while (0)

#define LEGITIMIZE_ADDRESS(X, OLDX, MODE, WIN) \
  do { \
    rtx new_x = p95_legitimize_address ((X), (OLDX), (MODE)); \
    if (new_x) { (X) = new_x; goto WIN; } \
  } while (0)

#define CONSTANT_ADDRESS_P(X) 0
#define LEGITIMATE_CONSTANT_P(X) 1
#define GO_IF_MODE_DEPENDENT_ADDRESS(ADDR, LABEL) do {} while (0)

/* Costs & misc parameters */
#define SLOW_BYTE_ACCESS 0
#define NO_FUNCTION_CSE 1
#define MOVE_MAX 4
#define TRULY_NOOP_TRUNCATION(OUTPREC, INPREC) 1
#define Pmode SImode
#define FUNCTION_MODE SImode
#define CASE_VECTOR_MODE SImode
#define CASE_VALUES_THRESHOLD 9
#define SHIFT_COUNT_TRUNCATED 1
#define WORD_REGISTER_OPERATIONS 1
#define LOAD_EXTEND_OP(MODE) ZERO_EXTEND
#define BRANCH_COST 2
#define REGISTER_MOVE_COST(MODE, CLASS1, CLASS2) 2
#define MEMORY_MOVE_COST(MODE, CLASS, IN) 4
#define RTX_COSTS(X, CODE, OUTER_CODE) \
  case PLUS: case MINUS: case MULT: case DIV: case UDIV: case MOD: case UMOD: \
  case ASHIFT: case LSHIFTRT: case ASHIFTRT: \
  case AND: case IOR: case XOR: case NOT: case NEG: \
    return p95_rtx_costs ((X), (CODE), (OUTER_CODE));

#define EPILOGUE_USES(REGNO) p95_epilogue_uses (REGNO)

#define ADJUST_COST(INSN, LINK, DEP, COST) \
  (COST) = p95_adjust_cost ((INSN), (LINK), (DEP), (COST))

/* Condition code mode */
#define SELECT_CC_MODE(OP, X, Y) CCmode
#define CANONICALIZE_COMPARISON(CODE, OP0, OP1) do {} while (0)

/* Assembly output */
#define ASM_COMMENT_START ";"
#define ASM_OPEN_PAREN "("
#define ASM_CLOSE_PAREN ")"
#define ASM_APP_ON ""
#define ASM_APP_OFF ""
#define TEXT_SECTION_ASM_OP "\t.text"
#define DATA_SECTION_ASM_OP "\t.data"
#define READONLY_DATA_SECTION_ASM_OP "\t.rodata"
#define EXTRA_SECTIONS in_rodata
#define EXTRA_SECTION_FUNCTIONS \
  void rodata_section PARAMS ((void)); \
  void rodata_section () { \
    if (in_section != in_rodata) { \
      fprintf (asm_out_file, "%s\n", READONLY_DATA_SECTION_ASM_OP); \
      in_section = in_rodata; \
    } \
  }
#define SELECT_RTX_SECTION(MODE, X) rodata_section ()
#define SELECT_SECTION(EXP, RELOC) \
  do { \
    if (TREE_CODE (EXP) == STRING_CST \
        || (TREE_CODE (EXP) == VAR_DECL && TREE_READONLY (EXP) && !TREE_SIDE_EFFECTS (EXP))) \
      rodata_section (); \
    else \
      data_section (); \
  } while (0)

#define ASM_FILE_START(FILE) p95_asm_file_start (FILE)
#define ASM_FILE_END(FILE) do {} while (0)

#define REGISTER_NAMES \
{ "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", \
  "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", \
  "r16", "r17", "r18", "r19", "r20", "r21", "r22", "r23", \
  "r24", "r25", "r26", "r27", "r28", "r29", "r30", "r31", \
  "r32", "r33", "r34", "r35", "r36", "r37", "r38", "r39", \
  "r40", "r41", "r42", "r43", "r44", "r45", "r46", "r47", \
  "r48", "r49", "r50", "r51", "r52", "r53", "r54", "r55", \
  "r56", "r57", "r58", "r59", "r60", "r61", "r62", "r63", \
  "cc", "ap" }

#define ASM_GLOBALIZE_LABEL(FILE, NAME) \
  do { fputs ("\t.globl ", FILE); assemble_name (FILE, NAME); fputc ('\n', FILE); } while (0)

#define ASM_OUTPUT_LABEL(FILE, NAME) \
  do { assemble_name (FILE, NAME); fputs (":\n", FILE); } while (0)

#define ASM_OUTPUT_INTERNAL_LABEL(FILE, PREFIX, NUM) \
  fprintf (FILE, ".%s%d:\n", PREFIX, NUM)

#define ASM_GENERATE_INTERNAL_LABEL(LABEL, PREFIX, NUM) \
  sprintf (LABEL, "*.%s%ld", PREFIX, (long)(NUM))

#define ASM_OUTPUT_LABELREF(FILE, NAME) \
  fprintf (FILE, "%s", NAME)

#define ASM_OUTPUT_ALIGN(FILE, LOG) \
  do { if ((LOG) != 0) fprintf (FILE, "\t.p2align %d\n", (LOG)); } while (0)

#define ASM_OUTPUT_SKIP(FILE, SIZE) \
  fprintf (FILE, "\t.zero %u\n", (unsigned)(SIZE))

#define ASM_OUTPUT_COMMON(FILE, NAME, SIZE, ROUNDED) \
  do { data_section (); ASM_GLOBALIZE_LABEL (FILE, NAME); \
       ASM_OUTPUT_ALIGN (FILE, 2); ASM_OUTPUT_LABEL (FILE, NAME); \
       ASM_OUTPUT_SKIP (FILE, ROUNDED); } while (0)

#define ASM_OUTPUT_LOCAL(FILE, NAME, SIZE, ROUNDED) \
  do { data_section (); ASM_OUTPUT_ALIGN (FILE, 2); \
       ASM_OUTPUT_LABEL (FILE, NAME); ASM_OUTPUT_SKIP (FILE, ROUNDED); } while (0)

#define ASM_OUTPUT_CHAR(FILE, VALUE) \
  do { fputs ("\t.byte ", FILE); output_addr_const (FILE, VALUE); fputc ('\n', FILE); } while (0)
#define ASM_OUTPUT_SHORT(FILE, VALUE) \
  do { fputs ("\t.short ", FILE); output_addr_const (FILE, VALUE); fputc ('\n', FILE); } while (0)
#define ASM_OUTPUT_INT(FILE, VALUE) \
  do { fputs ("\t.word ", FILE); output_addr_const (FILE, VALUE); fputc ('\n', FILE); } while (0)
#define ASM_OUTPUT_BYTE(FILE, VALUE) \
  fprintf (FILE, "\t.byte 0x%x\n", (int)(VALUE) & 0xff)

#define ASM_OUTPUT_ASCII(FILE, PTR, LEN) \
  do { \
    size_t _i; \
    for (_i = 0; _i < (size_t)(LEN); _i++) \
      fprintf (FILE, "\t.byte 0x%02x\n", (unsigned char)(PTR)[_i]); \
  } while (0)

#define ASM_OUTPUT_ADDR_VEC_ELT(FILE, VALUE) \
  fprintf (FILE, "\t.word .L%d\n", VALUE)

#define ASM_OUTPUT_ADDR_DIFF_ELT(FILE, BODY, VALUE, REL) \
  fprintf (FILE, "\t.word .L%d-.L%d\n", VALUE, REL)

#define PRINT_OPERAND(FILE, X, CODE) p95_print_operand (FILE, X, CODE)
#define PRINT_OPERAND_ADDRESS(FILE, ADDR) p95_print_operand_address (FILE, ADDR)

#define FUNCTION_PROLOGUE(FILE, SIZE) p95_output_function_prologue (FILE, SIZE)
#define FUNCTION_EPILOGUE(FILE, SIZE) p95_output_function_epilogue (FILE, SIZE)

#define FUNCTION_PROFILER(FILE, LABELNO) do {} while (0)

#define PREDICATE_CODES \
  { "p95_add_operand",         { REG, SUBREG, CONST_INT, SYMBOL_REF, LABEL_REF, CONST } }, \
  { "p95_arith_operand",       { REG, SUBREG, CONST_INT } }, \
  { "p95_simm8_operand",       { CONST_INT } }, \
  { "p95_reg_or_0_operand",    { REG, SUBREG, CONST_INT } }, \
  { "p95_shift_operand",       { REG, SUBREG, CONST_INT } }, \
  { "p95_uimm5_operand",       { CONST_INT } }, \
  { "p95_call_address_operand",{ SYMBOL_REF, REG } }, \
  { "p95_comparison_operator", { EQ, NE, LT, LE, GT, GE, LTU, LEU, GTU, GEU } },

#endif /* GCC_P95_H */
