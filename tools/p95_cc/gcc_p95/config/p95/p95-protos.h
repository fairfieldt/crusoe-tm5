/* Prototypes for Transmeta Crusoe P95 (TM5800) GCC 3.0.4 backend. */

#ifndef GCC_P95_PROTOS_H
#define GCC_P95_PROTOS_H

extern void p95_override_options PARAMS ((void));
extern void p95_conditional_register_usage PARAMS ((void));
extern void p95_asm_file_start PARAMS ((FILE *));
extern int p95_initial_elimination_offset PARAMS ((int, int));
extern int p95_compute_frame_size PARAMS ((int));
extern void p95_expand_prologue PARAMS ((void));
extern void p95_expand_epilogue PARAMS ((int));
extern int p95_can_use_return_insn PARAMS ((void));
extern int p95_direct_return PARAMS ((void));
extern int p95_epilogue_uses PARAMS ((int));
#ifdef TREE_CODE
extern int p95_function_ok_for_sibcall PARAMS ((tree));
#endif
extern void p95_output_function_prologue PARAMS ((FILE *, int));
extern void p95_output_function_epilogue PARAMS ((FILE *, int));

#ifdef RTX_CODE
extern int p95_add_operand PARAMS ((rtx, enum machine_mode));
extern int p95_arith_operand PARAMS ((rtx, enum machine_mode));
extern int p95_simm8_operand PARAMS ((rtx, enum machine_mode));
extern int p95_reg_or_0_operand PARAMS ((rtx, enum machine_mode));
extern int p95_shift_operand PARAMS ((rtx, enum machine_mode));
extern int p95_uimm5_operand PARAMS ((rtx, enum machine_mode));
extern int p95_call_address_operand PARAMS ((rtx, enum machine_mode));
extern int p95_comparison_operator PARAMS ((rtx, enum machine_mode));
extern int p95_legitimate_address_p PARAMS ((enum machine_mode, rtx, int));
extern rtx p95_legitimize_address PARAMS ((rtx, rtx, enum machine_mode));
extern void p95_print_operand PARAMS ((FILE *, rtx, int));
extern void p95_print_operand_address PARAMS ((FILE *, rtx));
extern const char *p95_output_cmp PARAMS ((rtx, rtx));
extern const char *p95_output_bit_test PARAMS ((rtx, rtx));
extern const char *p95_output_zero_extract_test PARAMS ((rtx, rtx, rtx));
extern const char *p95_output_branch PARAMS ((enum rtx_code, rtx));
extern const char *p95_output_cond_return PARAMS ((enum rtx_code));
extern const char *p95_output_movcc PARAMS ((enum rtx_code, rtx *));
extern int p95_expand_movcc PARAMS ((rtx *));
extern int p95_rtx_costs PARAMS ((rtx, enum rtx_code, enum rtx_code));
extern int p95_adjust_cost PARAMS ((rtx, rtx, rtx, int));
extern rtx p95_compare_op0;
extern rtx p95_compare_op1;
#endif

#endif /* GCC_P95_PROTOS_H */
