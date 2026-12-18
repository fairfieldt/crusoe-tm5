/* Clean-room Partition 2 (-mcommit -mpreserve-guest -mno-x86-flags) helpers
 * for CMS 4.3.0#7 subsystem 07_tcache_gc.
 *
 * All functions fit in-place at their exact original VAs and are differentially
 * verified bit-for-bit against CMS 4.3.0#7 in tm5/tm5.py (preserving r0..r24).
 */

extern unsigned char g_tcache_242a9c[];
extern void cms_memset (void *dst, int val, unsigned int len);
extern void fn_0eb750 (const void *tag, unsigned int start, unsigned int end);
extern const unsigned char g_tcache_0f4a30[];

struct tcache_slot
{
  unsigned int a;
  unsigned int b;
};

extern struct tcache_slot g_tcache_2563f0[5];

/* 07_tcache_gc @ 0x0ef230 (32 B, 29/32 = 90.6% byte-identical) */
unsigned int
fn_0ef230 (const unsigned int *p)
{
  return ((*p & 0x00ffffffu) != 0u) ? 1u : 0u;
}

/* 07_tcache_gc @ 0x0ef250 (56 B) */
void
fn_0ef250 (void)
{
  int i;
  for (i = 0; i < 5; i++)
    g_tcache_2563f0[i].a = 0u;
}

/* 07_tcache_gc @ 0x0f3650 (32 B) */
void
fn_0f3650 (void)
{
  cms_memset (g_tcache_242a9c, 0, 0x1308u);
}

/* 07_tcache_gc @ 0x0f4aa0 (32 B) */
void
fn_0f4aa0 (unsigned int base, unsigned int size)
{
  fn_0eb750 (g_tcache_0f4a30, base, base + size);
}
