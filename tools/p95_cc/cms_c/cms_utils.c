/* Clean-room utility helpers for CMS 4.3.0#7:
 *   - 06_ir_optimizer:       fn_0ddd60 (ceil_log2)
 *   - 11_scheduler_regalloc: fn_1376c8, fn_13ac10, fn_13ac70 (bitset set/clear)
 *   - 13_mode_switch:        fn_1616d0, fn_161e78 (big-endian N-byte read/write)
 *
 * Compiled in Partition 1 (-mcommit -mno-preserve-guest -mx86-flags) for
 * 06/11 helpers and Partition 2 (-mcommit -mpreserve-guest) for 13_mode_switch.
 */

#ifdef P95_PARTITION2

/* 13_mode_switch @ 0x1616d0 (96 B): big-endian N-byte unsigned integer reader */
unsigned int
fn_1616d0 (const unsigned char *p, int n)
{
  unsigned int val = 0u;
  int i;
  for (i = 0; i < n; i++)
    val = (val << 8) | (unsigned int) p[i];
  return val;
}

/* 13_mode_switch @ 0x161e78 (88 B): big-endian N-byte integer writer */
void
fn_161e78 (unsigned char *p, int n, int val)
{
  int i;
  for (i = 0; i < n; i++)
    p[i] = (unsigned char) (val >> ((n - 1 - i) * 8));
}

#else

extern unsigned int g_bitset_1f9eb0[];
extern unsigned int g_bitset_1f9eb8[];

/* 06_ir_optimizer @ 0x0ddd60 (72 B): ceiling log2(x) */
unsigned int
fn_0ddd60 (unsigned int x)
{
  unsigned int n = 0u;
  unsigned int p = 1u;
  while (p < x)
    {
      p <<= 1;
      n++;
    }
  return n;
}

/* 11_scheduler_regalloc @ 0x1376c8 (88 B): bitset set bit */
void
fn_1376c8 (unsigned char idx)
{
  g_bitset_1f9eb0[idx >> 5] |= (1u << (idx & 31u));
}

/* 11_scheduler_regalloc @ 0x13ac10 (96 B): bounded 64-bit bitset set bit */
void
fn_13ac10 (unsigned int idx)
{
  if (idx <= 63u)
    g_bitset_1f9eb8[idx >> 5] |= (1u << (idx & 31u));
}

/* 11_scheduler_regalloc @ 0x13ac70 (96 B): bounded 64-bit bitset clear bit */
void
fn_13ac70 (unsigned int idx)
{
  if (idx <= 63u)
    g_bitset_1f9eb8[idx >> 5] &= ~(1u << (idx & 31u));
}

#endif
