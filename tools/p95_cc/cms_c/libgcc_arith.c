/* Clean-room C implementations for CMS 4.3.0#7 `15_libgcc_runtime` integer
 * arithmetic and string runtime helpers
 * (Partition 2: -mpreserve-guest -mno-commit -mno-iram-trampoline).
 */

unsigned int
cms_strlen (const char *s)
{
  const char *p = s;
  while (*p != '\0')
    p++;
  return (unsigned int) (p - s);
}

static unsigned int
udivmod32 (unsigned int n, unsigned int d, unsigned int *rem_out)
{
  unsigned int q = 0;
  unsigned int r = 0;
  int i;

  if (d == 0)
    {
      if (rem_out)
        *rem_out = 0;
      return 0;
    }

  for (i = 31; i >= 0; i--)
    {
      r = (r << 1) | ((n >> i) & 1u);
      if (r >= d)
        {
          r -= d;
          q |= (1u << i);
        }
    }
  if (rem_out)
    *rem_out = r;
  return q;
}

unsigned int
__udivsi3 (unsigned int n, unsigned int d)
{
  return udivmod32 (n, d, (unsigned int *) 0);
}

unsigned int
__umodsi3 (unsigned int n, unsigned int d)
{
  unsigned int rem;
  udivmod32 (n, d, &rem);
  return rem;
}

int
__divsi3 (int n, int d)
{
  int neg = 0;
  unsigned int un, ud, q;

  if (n < 0)
    {
      neg = !neg;
      un = (unsigned int) (-n);
    }
  else
    un = (unsigned int) n;

  if (d < 0)
    {
      neg = !neg;
      ud = (unsigned int) (-d);
    }
  else
    ud = (unsigned int) d;

  q = udivmod32 (un, ud, (unsigned int *) 0);
  return neg ? -(int) q : (int) q;
}

unsigned long long
__muldi3 (unsigned long long a, unsigned long long b)
{
  unsigned int al = (unsigned int) a;
  unsigned int ah = (unsigned int) (a >> 32);
  unsigned int bl = (unsigned int) b;
  unsigned int bh = (unsigned int) (b >> 32);
  unsigned long long lo = (unsigned long long) al * (unsigned long long) bl;
  unsigned int cross = al * bh + ah * bl;
  return lo + ((unsigned long long) cross << 32);
}

static unsigned long long
udivmod64 (unsigned long long n, unsigned long long d, unsigned long long *rem_out)
{
  unsigned long long q = 0;
  unsigned long long r = 0;
  int i;

  if (d == 0)
    {
      if (rem_out)
        *rem_out = 0;
      return 0;
    }

  for (i = 0; i < 64; i++)
    {
      unsigned int top = (unsigned int) (n >> 63);
      n = n << 1;
      r = (r << 1) | top;
      q = q << 1;
      if (r >= d)
        {
          r -= d;
          q |= 1ULL;
        }
    }
  if (rem_out)
    *rem_out = r;
  return q;
}

long long
__negdi2 (long long x)
{
  return (long long) (~((unsigned long long) x) + 1ULL);
}

long long
__divdi3 (long long n, long long d)
{
  int neg = 0;
  unsigned long long un, ud, q;

  if (n < 0)
    {
      neg = !neg;
      un = (unsigned long long) (-n);
    }
  else
    un = (unsigned long long) n;

  if (d < 0)
    {
      neg = !neg;
      ud = (unsigned long long) (-d);
    }
  else
    ud = (unsigned long long) d;

  q = udivmod64 (un, ud, (unsigned long long *) 0);
  return neg ? -(long long) q : (long long) q;
}

long long
__moddi3 (long long n, long long d)
{
  int neg = 0;
  unsigned long long un, ud, rem;

  if (n < 0)
    {
      neg = 1;
      un = (unsigned long long) (-n);
    }
  else
    un = (unsigned long long) n;

  /* Note: CMS 4.3.0#7 __moddi3 (0x175200) negates the remainder whenever
     n and d have opposite signs (matching __divdi3's sign XOR). */
  if (d < 0)
    {
      neg = !neg;
      ud = (unsigned long long) (-d);
    }
  else
    ud = (unsigned long long) d;

  udivmod64 (un, ud, &rem);
  return neg ? -(long long) rem : (long long) rem;
}
