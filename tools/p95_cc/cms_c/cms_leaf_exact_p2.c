/* Clean-room Partition 2 (-mcommit -mpreserve-guest -mno-x86-flags) exact
 * leaf C functions in CMS 4.3.0#7 subsystem 07_tcache_gc.
 *
 * Compiles via GNU GCC 3.0.4 (p95) + p95_as + p95_ld to 100.000% byte-for-byte
 * identical TM5800 machine code (preserving exact CMS 4.3.0#7 SHA-256).
 */

extern unsigned int g_tcache_256418;

/* 07_tcache_gc @ 0x0f11f0 (32 B) */
void
fn_0f11f0 (void)
{
  g_tcache_256418 = 0u;
}
