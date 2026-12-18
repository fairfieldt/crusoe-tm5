/* Clean-room C HAL CPUID & RDMSR dispatch routines for CMS 4.3.0#7
 * subsystem `02_hal_cpuid_msr` (-mno-commit -mpreserve-guest -mno-x86-flags).
 *
 * Uses GCC global register variables bound to the Crusoe x86 guest state
 * registers (r0=EAX, r1=ECX, r2=EDX, r3=EBX) with -ffixed-r0..r24, matching
 * Transmeta's Partition 2 C ABI.
 */

struct cpuid_leaf
{
  unsigned int eax;
  unsigned int ebx;
  unsigned int ecx;
  unsigned int edx;
};

extern struct cpuid_leaf cpuid_std_table[4];   /* 0x00183980 */
extern struct cpuid_leaf cpuid_ext_table[7];   /* 0x001839C0 */
extern struct cpuid_leaf cpuid_tm_table[8];    /* 0x00183A30 (leaf 7 @ 0x00183AA0) */
extern void fn_124380 (unsigned int *a, unsigned int *b, unsigned int *c, unsigned int *d);
extern void rdmsr_realtime_handler (void);

register unsigned int guest_eax __asm__ ("r0");
register unsigned int guest_ecx __asm__ ("r1");
register unsigned int guest_edx __asm__ ("r2");
register unsigned int guest_ebx __asm__ ("r3");

/* 02_hal_cpuid_msr @ 0x0a6820 (304 B) */
void
cpuid_handler (void)
{
  unsigned int leaf = guest_eax;
  const struct cpuid_leaf *entry;

  if (leaf <= 0x80000006u)
    {
      if (leaf >= 0x80000000u)
        entry = &cpuid_ext_table[leaf - 0x80000000u];
      else if (leaf <= 3u)
        entry = &cpuid_std_table[leaf];
      else
        goto zero_out;
    }
  else if (leaf >= 0x80860000u && leaf <= 0x80860007u)
    {
      fn_124380 (&cpuid_tm_table[7].eax, &cpuid_tm_table[7].ebx,
                 &cpuid_tm_table[7].ecx, &cpuid_tm_table[7].edx);
      entry = &cpuid_tm_table[leaf - 0x80860000u];
    }
  else
    {
    zero_out:
      guest_eax = 0u;
      guest_ecx = 0u;
      guest_edx = 0u;
      guest_ebx = 0u;
      return;
    }

  guest_eax = entry->eax;
  guest_ebx = entry->ebx;
  guest_ecx = entry->ecx;
  guest_edx = entry->edx;
}

/* 02_hal_cpuid_msr @ 0x0a7c10 (16 B, 100.0% byte-identical) */
void
fn_0a7c10 (void)
{
  rdmsr_realtime_handler ();
}
