/* Clean-room Partition 1 (-mcommit -mno-preserve-guest -mx86-flags) leaf C
 * functions across CMS 4.3.0#7 subsystems 05_x86_frontend, 06_ir_optimizer,
 * 11_scheduler_regalloc, and 12_ir_emit_ice.
 *
 * Every function in this translation unit compiles via GNU GCC 3.0.4 (p95)
 * + p95_as + p95_ld to 100.000% byte-for-byte identical TM5800 machine code
 * matching CMS 4.3.0#7 (preserving the exact 1,165,345 B image SHA-256).
 */

extern unsigned char g_opt_flag_1c81f8;
extern unsigned int g_opt_1c81f0[];
extern unsigned int g_sched_1cca00;
extern void fn_0b4840 (int code);
extern void fn_0e5920 (void);

/* 05_x86_frontend @ 0x0bca00 (16 B) */
void
fn_0bca00 (void)
{
}

/* 06_ir_optimizer @ 0x0d8d20 (16 B) */
void
fn_0d8d20 (void)
{
}

/* 06_ir_optimizer @ 0x0dedb0 (32 B) */
void
fn_0dedb0 (void)
{
  g_opt_flag_1c81f8 = 0u;
}

/* 06_ir_optimizer @ 0x0e0350 (48 B) */
void
fn_0e0350 (unsigned int x)
{
  g_opt_1c81f0[-6] = x;
  g_opt_1c81f0[0] = 0u;
  g_opt_1c81f0[1] = 0u;
}

/* 06_ir_optimizer @ 0x0e70d0 (16 B) */
void
fn_0e70d0 (void)
{
  fn_0b4840 (3);
}

/* 11_scheduler_regalloc @ 0x128988 (16 B) */
void *
fn_128988 (void)
{
  return &g_sched_1cca00;
}

/* 12_ir_emit_ice @ 0x154700 (16 B) */
void
fn_154700 (void)
{
  fn_0e5920 ();
}
