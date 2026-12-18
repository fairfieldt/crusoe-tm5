/* Target implementation for Transmeta Crusoe P95 (TM5800 VLIW) in GNU GCC 3.0.4. */

#include "config.h"
#include "system.h"
#include "rtl.h"
#include "tree.h"
#include "tm_p.h"
#include "regs.h"
#include "hard-reg-set.h"
#include "real.h"
#include "insn-config.h"
#include "conditions.h"
#include "output.h"
#include "insn-attr.h"
#include "flags.h"
#include "recog.h"
#include "expr.h"
#include "function.h"
#include "toplev.h"
#include "ggc.h"

rtx p95_compare_op0 = NULL_RTX;
rtx p95_compare_op1 = NULL_RTX;

struct p95_frame_info
{
  int total_size;
  int vars_size;
  int outgoing_size;
  int saved_regs_size;
  int saved_regs_offset;
  int link_save_reg;
  int num_saved_regs;
  int saved_regs[32];
};

static struct p95_frame_info current_frame;

void
p95_override_options ()
{
  /* CMS 4.3.0#7 always compiles with -fomit-frame-pointer at -O1+. */
  if (optimize > 0)
    flag_omit_frame_pointer = 1;
}

void
p95_conditional_register_usage ()
{
  int r;
  if (TARGET_PRESERVE_GUEST)
    {
      /* Partition 2 (-ffixed-r0..r24): preserve x86 guest state in r0..r24. */
      for (r = 0; r <= 24; r++)
        {
          fixed_regs[r] = 1;
          call_used_regs[r] = 1;
        }
    }
}

void
p95_asm_file_start (file)
     FILE *file;
{
  fprintf (file, "\t; Transmeta Crusoe P95 (TM5800 VLIW) — GNU GCC 3.0.4\n");
  fprintf (file, "\t.p95_commit %s\n", TARGET_COMMIT ? "on" : "off");
  fprintf (file, "\t.p95_iram %s\n", TARGET_IRAM_TRAMPOLINE ? "on" : "off");
  fprintf (file, "\t.p95_preserve_guest %s\n", TARGET_PRESERVE_GUEST ? "on" : "off");
}

static int
p95_is_callee_saved (regno)
     int regno;
{
  return (!fixed_regs[regno] && !call_used_regs[regno] && regno < 62);
}

static void
p95_analyze_frame (vars_size)
     int vars_size;
{
  int r;
  int n_saved = 0;
  int need_link = !current_function_is_leaf;
  int link_reg = -1;
  int out_size = current_function_outgoing_args_size;
  int raw_size;

  memset (&current_frame, 0, sizeof (current_frame));
  current_frame.link_save_reg = -1;

  for (r = 0; r < 62; r++)
    {
      if (p95_is_callee_saved (r) && regs_ever_live[r])
        current_frame.saved_regs[n_saved++] = r;
    }

  /* Register-homed %link idiom (exact CMS 4.3.0#7 convention):
     allocate the next available callee-saved register (r11..r22, r25..r33)
     to hold %link across calls, saving that register on the stack. */
  if (need_link)
    {
      for (r = 11; r <= 33; r++)
        {
          if (p95_is_callee_saved (r) && !regs_ever_live[r])
            {
              link_reg = r;
              current_frame.saved_regs[n_saved++] = r;
              break;
            }
        }
      if (link_reg < 0)
        {
          /* Fallback: pick first callee-saved reg (rare: >21 live callee regs). */
          for (r = 11; r <= 33; r++)
            if (p95_is_callee_saved (r))
              {
                link_reg = r;
                break;
              }
        }
    }

  current_frame.link_save_reg = link_reg;
  current_frame.num_saved_regs = n_saved;
  current_frame.saved_regs_size = n_saved * 4;
  current_frame.outgoing_size = (out_size + 3) & ~3;
  current_frame.vars_size = (vars_size + 3) & ~3;
  current_frame.saved_regs_offset = current_frame.outgoing_size + current_frame.vars_size;

  raw_size = current_frame.saved_regs_offset + current_frame.saved_regs_size;
  /* Strict 16-byte stack frame alignment (495/495 in CMS 4.3.0#7). */
  current_frame.total_size = (raw_size + 15) & ~15;
}

int
p95_compute_frame_size (vars_size)
     int vars_size;
{
  p95_analyze_frame (vars_size);
  return current_frame.total_size;
}

int
p95_initial_elimination_offset (from, to)
     int from;
     int to;
{
  int total = p95_compute_frame_size (get_frame_size ());
  if (from == ARG_POINTER_REGNUM && to == STACK_POINTER_REGNUM)
    return total;
  if (from == FRAME_POINTER_REGNUM && to == STACK_POINTER_REGNUM)
    return current_frame.outgoing_size;
  abort ();
}

int
p95_can_use_return_insn ()
{
  if (!reload_completed)
    return 0;
  p95_analyze_frame (get_frame_size ());
  return current_frame.total_size == 0 && current_frame.link_save_reg < 0;
}

int
p95_direct_return ()
{
  return p95_can_use_return_insn ();
}

int
p95_epilogue_uses (regno)
     int regno;
{
  if (regno == P95_SP_REGNUM)
    return 1;
  if (reload_completed && current_frame.link_save_reg >= 0
      && regno == current_frame.link_save_reg)
    return 1;
  return 0;
}

int
p95_function_ok_for_sibcall (decl)
     tree decl;
{
  /* Allow direct cross-function sibling calls (matching CMS 4.3.0#7's 238 tail calls). */
  return decl != NULL_TREE && current_function_args_size == 0;
}

static rtx
p95_emit_sp_addr (scratch_regno, offset)
     int scratch_regno;
     int offset;
{
  rtx sp = gen_rtx_REG (SImode, P95_SP_REGNUM);
  if (offset == 0)
    return sp;
  {
    rtx tmp = gen_rtx_REG (SImode, scratch_regno);
    emit_insn (gen_addsi3 (tmp, sp, GEN_INT (offset)));
    return tmp;
  }
}

void
p95_expand_prologue ()
{
  int total = p95_compute_frame_size (get_frame_size ());
  rtx sp = gen_rtx_REG (SImode, P95_SP_REGNUM);
  int i;
  int scratch_pool[2] = { 39, 38 };

  if (total > 0)
    emit_insn (gen_addsi3 (sp, sp, GEN_INT (-total)));

  for (i = 0; i < current_frame.num_saved_regs; i++)
    {
      int regno = current_frame.saved_regs[i];
      int off = current_frame.saved_regs_offset + i * 4;
      rtx addr = p95_emit_sp_addr (scratch_pool[i & 1], off);
      rtx mem = gen_rtx_MEM (SImode, addr);
      RTX_UNCHANGING_P (mem) = 1;
      emit_move_insn (mem, gen_rtx_REG (SImode, regno));
    }

  if (current_frame.link_save_reg >= 0)
    emit_insn (gen_p95_mflr (gen_rtx_REG (SImode, current_frame.link_save_reg)));
}

void
p95_expand_epilogue (sibcall_p)
     int sibcall_p;
{
  int total = p95_compute_frame_size (get_frame_size ());
  rtx sp = gen_rtx_REG (SImode, P95_SP_REGNUM);
  int i;
  int scratch_pool[2] = { 39, 38 };

  /* Emit MTLR first so subsequent callee-saved reloads hide the 5-cycle %link latency! */
  if (current_frame.link_save_reg >= 0)
    emit_insn (gen_p95_mtlr (gen_rtx_REG (SImode, current_frame.link_save_reg)));

  for (i = 0; i < current_frame.num_saved_regs; i++)
    {
      int regno = current_frame.saved_regs[i];
      int off = current_frame.saved_regs_offset + i * 4;
      rtx addr = p95_emit_sp_addr (scratch_pool[i & 1], off);
      rtx mem = gen_rtx_MEM (SImode, addr);
      emit_move_insn (gen_rtx_REG (SImode, regno), mem);
    }

  if (total > 0)
    emit_insn (gen_addsi3 (sp, sp, GEN_INT (total)));

  if (!sibcall_p)
    emit_jump_insn (gen_p95_ret ());
}

void
p95_output_function_prologue (file, size)
     FILE *file ATTRIBUTE_UNUSED;
     int size ATTRIBUTE_UNUSED;
{
  /* Handled via RTL prologue expansion so haifa-sched schedules it with the body. */
}

void
p95_output_function_epilogue (file, size)
     FILE *file ATTRIBUTE_UNUSED;
     int size ATTRIBUTE_UNUSED;
{
  /* Handled via RTL epilogue expansion. */
}

/* Predicates */

int
p95_simm8_operand (op, mode)
     rtx op;
     enum machine_mode mode ATTRIBUTE_UNUSED;
{
  return GET_CODE (op) == CONST_INT && INTVAL (op) >= -128 && INTVAL (op) <= 127;
}

int
p95_add_operand (op, mode)
     rtx op;
     enum machine_mode mode;
{
  if (register_operand (op, mode))
    return 1;
  return immediate_operand (op, mode);
}

int
p95_arith_operand (op, mode)
     rtx op;
     enum machine_mode mode;
{
  if (register_operand (op, mode))
    return 1;
  if (GET_CODE (op) == CONST_INT)
    return 1;
  return 0;
}

int
p95_reg_or_0_operand (op, mode)
     rtx op;
     enum machine_mode mode;
{
  if (op == const0_rtx)
    return 1;
  return register_operand (op, mode);
}

int
p95_shift_operand (op, mode)
     rtx op;
     enum machine_mode mode;
{
  if (register_operand (op, mode))
    return 1;
  if (GET_CODE (op) == CONST_INT && INTVAL (op) >= 0 && INTVAL (op) <= 31)
    return 1;
  return 0;
}

int
p95_uimm5_operand (op, mode)
     rtx op;
     enum machine_mode mode ATTRIBUTE_UNUSED;
{
  return GET_CODE (op) == CONST_INT && INTVAL (op) >= 0 && INTVAL (op) <= 31;
}

int
p95_call_address_operand (op, mode)
     rtx op;
     enum machine_mode mode ATTRIBUTE_UNUSED;
{
  return GET_CODE (op) == SYMBOL_REF || GET_CODE (op) == REG;
}

int
p95_comparison_operator (op, mode)
     rtx op;
     enum machine_mode mode ATTRIBUTE_UNUSED;
{
  enum rtx_code code = GET_CODE (op);
  return (code == EQ || code == NE || code == LT || code == LE
          || code == GT || code == GE || code == LTU || code == LEU
          || code == GTU || code == GEU);
}

/* TM5800 LSU supports strictly [rY] register-indirect addressing. */
int
p95_legitimate_address_p (mode, x, strict)
     enum machine_mode mode ATTRIBUTE_UNUSED;
     rtx x;
     int strict;
{
  if (GET_CODE (x) == SUBREG)
    x = SUBREG_REG (x);
  if (GET_CODE (x) != REG)
    return 0;
  if (strict)
    return REGNO_OK_FOR_BASE_P (REGNO (x));
  return 1;
}

rtx
p95_legitimize_address (x, oldx, mode)
     rtx x;
     rtx oldx ATTRIBUTE_UNUSED;
     enum machine_mode mode ATTRIBUTE_UNUSED;
{
  if (GET_CODE (x) == PLUS
      && GET_CODE (XEXP (x, 0)) == REG
      && GET_CODE (XEXP (x, 1)) == CONST_INT)
    {
      rtx reg = gen_reg_rtx (Pmode);
      emit_insn (gen_addsi3 (reg, XEXP (x, 0), XEXP (x, 1)));
      return reg;
    }
  if (GET_CODE (x) == SYMBOL_REF || GET_CODE (x) == LABEL_REF || GET_CODE (x) == CONST)
    {
      return force_reg (Pmode, x);
    }
  return NULL_RTX;
}

/* Printing operands & condition-code helpers */

static const char *
p95_cc_suffix (code)
     enum rtx_code code;
{
  switch (code)
    {
    case EQ:  return "e";
    case NE:  return "ne";
    case LT:  return "l";
    case LE:  return "le";
    case GT:  return "g";
    case GE:  return "ge";
    case LTU: return "b";
    case LEU: return "be";
    case GTU: return "a";
    case GEU: return "ae";
    default:  abort ();
    }
}

const char *
p95_output_cmp (op0, op1)
     rtx op0 ATTRIBUTE_UNUSED;
     rtx op1;
{
  if (TARGET_X86_FLAGS)
    {
      if (op1 == const0_rtx)
        return "sub.g r62, %0, r63";
      return "sub.g r62, %0, %1";
    }
  if (op1 == const0_rtx)
    return "asub r62, %0, r63";
  return "asub r62, %0, %1";
}

const char *
p95_output_branch (code, label)
     enum rtx_code code;
     rtx label ATTRIBUTE_UNUSED;
{
  static char buf[64];
  const char *pfx = TARGET_X86_FLAGS ? "brcc" : "abrcc";
  sprintf (buf, "%s_%s %%l0", pfx, p95_cc_suffix (code));
  return buf;
}

const char *
p95_output_cond_return (code)
     enum rtx_code code;
{
  static char buf[64];
  const char *pfx = TARGET_X86_FLAGS ? "ret_x86" : "ret";
  sprintf (buf, "%s_%s", pfx, p95_cc_suffix (code));
  return buf;
}

int
p95_expand_movcc (operands)
     rtx *operands;
{
  enum rtx_code code = GET_CODE (operands[1]);
  rtx cmp0 = p95_compare_op0;
  rtx cmp1 = p95_compare_op1;
  rtx cc_reg = gen_rtx_REG (CCmode, P95_CC_REGNUM);
  rtx op2 = operands[2];
  rtx op3 = operands[3];
  int swapped = 0;

  if (!p95_comparison_operator (operands[1], VOIDmode))
    return 0;

  /* TM5800 ASEL/SEL supports positive codes (E, B, BE, L, LE);
     invert odd codes (NE, AE, A, GE, G) by swapping the true/false operands. */
  switch (code)
    {
    case NE:  code = EQ;  swapped = 1; break;
    case GEU: code = LTU; swapped = 1; break;
    case GTU: code = LEU; swapped = 1; break;
    case GE:  code = LT;  swapped = 1; break;
    case GT:  code = LE;  swapped = 1; break;
    default:  break;
    }

  if (swapped)
    {
      rtx tmp = op2;
      op2 = op3;
      op3 = tmp;
    }

  if (GET_CODE (op2) == CONST_INT && op2 != const0_rtx)
    op2 = force_reg (SImode, op2);
  if (GET_CODE (op3) == CONST_INT && !(INTVAL (op3) >= -128 && INTVAL (op3) <= 127))
    op3 = force_reg (SImode, op3);
  if (!register_operand (cmp0, SImode))
    cmp0 = force_reg (SImode, cmp0);

  emit_insn (gen_cmpsi_internal (cmp0, cmp1));
  emit_insn (gen_rtx_SET (VOIDmode, operands[0],
                          gen_rtx_IF_THEN_ELSE (SImode,
                                                gen_rtx_fmt_ee (code, VOIDmode, cc_reg, const0_rtx),
                                                op2, op3)));
  return 1;
}

const char *
p95_output_bit_test (op0, op1)
     rtx op0 ATTRIBUTE_UNUSED;
     rtx op1;
{
  if (GET_CODE (op1) == CONST_INT)
    {
      HOST_WIDE_INT v = INTVAL (op1);
      if (v >= -128 && v <= 127)
        return TARGET_X86_FLAGS ? "and.g r62, %0, %1" : "aand r62, %0, %1";
      return TARGET_X86_FLAGS ? "andi.g r62, %0, %1" : "aandi r62, %0, %1";
    }
  return TARGET_X86_FLAGS ? "and.g r62, %0, %1" : "aand r62, %0, %1";
}

const char *
p95_output_zero_extract_test (op0, width_rtx, pos_rtx)
     rtx op0 ATTRIBUTE_UNUSED;
     rtx width_rtx;
     rtx pos_rtx;
{
  static char buf[64];
  int width = INTVAL (width_rtx);
  int pos = INTVAL (pos_rtx);
  unsigned int mask = (width >= 32) ? 0xFFFFFFFFu : (((1u << width) - 1u) << pos);
  if (mask <= 127u)
    sprintf (buf, "%s r62, %%0, %u", TARGET_X86_FLAGS ? "and.g" : "aand", mask);
  else
    sprintf (buf, "%s r62, %%0, %u", TARGET_X86_FLAGS ? "andi.g" : "aandi", mask);
  return buf;
}

const char *
p95_output_movcc (code, operands)
     enum rtx_code code;
     rtx *operands;
{
  static char buf[64];
  const char *pfx = TARGET_X86_FLAGS ? "sel" : "asel";
  const char *suf;
  int swap = 0;

  switch (code)
    {
    case EQ:  suf = "e";  break;
    case NE:  suf = "e";  swap = 1; break;
    case LTU: suf = "b";  break;
    case GEU: suf = "b";  swap = 1; break;
    case LEU: suf = "be"; break;
    case GTU: suf = "be"; swap = 1; break;
    case LT:  suf = "l";  break;
    case GE:  suf = "l";  swap = 1; break;
    case LE:  suf = "le"; break;
    case GT:  suf = "le"; swap = 1; break;
    default:  abort ();
    }

  if (swap)
    {
      /* Only possible if operands[2] is reg/imm8 and operands[3] is reg/0 */
      sprintf (buf, "%s%s %%0, %%z3, %%z2", pfx, suf);
    }
  else
    {
      if (operands[3] == const0_rtx)
        sprintf (buf, "%s%s %%0, %%z2, r63", pfx, suf);
      else
        sprintf (buf, "%s%s %%0, %%z2, %%3", pfx, suf);
    }
  return buf;
}

int
p95_rtx_costs (x, code, outer_code)
     rtx x;
     enum rtx_code code;
     enum rtx_code outer_code ATTRIBUTE_UNUSED;
{
  switch (code)
    {
    case MULT:
      /* IMULS costs ~5 cycles: expensive enough that synth_mult emits
         SH1ADD/SH2ADD/SH3ADD chains, cheap enough that expmed.c emits
         Granlund-Montgomery magic-constant division + expand_mult_highpart_adjust. */
      return COSTS_N_INSNS (5);
    case DIV:
    case UDIV:
    case MOD:
    case UMOD:
      /* Software libgcc __divsi3/__udivsi3 costs ~30 cycles. */
      return COSTS_N_INSNS (30);
    case PLUS:
      if (GET_CODE (XEXP (x, 0)) == ASHIFT
          && GET_CODE (XEXP (XEXP (x, 0), 1)) == CONST_INT
          && INTVAL (XEXP (XEXP (x, 0), 1)) >= 1
          && INTVAL (XEXP (XEXP (x, 0), 1)) <= 3)
        return COSTS_N_INSNS (1); /* SH1ADD / SH2ADD / SH3ADD */
      return COSTS_N_INSNS (1);
    case MINUS:
    case AND:
    case IOR:
    case XOR:
    case NOT:
    case NEG:
    case ASHIFT:
    case LSHIFTRT:
    case ASHIFTRT:
      return COSTS_N_INSNS (1);
    default:
      return COSTS_N_INSNS (1);
    }
}

int
p95_adjust_cost (insn, link, dep_insn, cost)
     rtx insn;
     rtx link;
     rtx dep_insn;
     int cost;
{
  enum attr_type itype, dtype;
  if (REG_NOTE_KIND (link) != 0)
    return 0; /* anti / output dependence */
  if (recog_memoized (insn) < 0 || recog_memoized (dep_insn) < 0)
    return cost;
  itype = get_attr_type (insn);
  dtype = get_attr_type (dep_insn);
  /* TM5800 hardware lsu_delay = 2: ALU producer -> LSU load/store consumer */
  if ((itype == TYPE_LOAD || itype == TYPE_STORE)
      && (dtype == TYPE_ALU || dtype == TYPE_ALU_LIT || dtype == TYPE_ALU1))
    return 2;
  return cost;
}

void
p95_print_operand (file, x, code)
     FILE *file;
     rtx x;
     int code;
{
  if (code == 'z')
    {
      if (x == const0_rtx)
        {
          fputs ("r63", file);
          return;
        }
    }
  if (code == 'h')
    {
      /* High word of DImode register pair */
      if (GET_CODE (x) == REG)
        {
          fprintf (file, "%s", reg_names[REGNO (x) + 1]);
          return;
        }
    }
  switch (GET_CODE (x))
    {
    case REG:
      fprintf (file, "%s", reg_names[REGNO (x)]);
      break;
    case MEM:
      fputc ('[', file);
      p95_print_operand_address (file, XEXP (x, 0));
      fputc (']', file);
      break;
    case CONST_INT:
      fprintf (file, HOST_WIDE_INT_PRINT_DEC, INTVAL (x));
      break;
    default:
      output_addr_const (file, x);
      break;
    }
}

void
p95_print_operand_address (file, addr)
     FILE *file;
     rtx addr;
{
  if (GET_CODE (addr) == REG)
    fprintf (file, "%s", reg_names[REGNO (addr)]);
  else
    output_addr_const (file, addr);
}
