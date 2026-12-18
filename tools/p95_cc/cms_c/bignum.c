/* Clean-room C arbitrary-precision bignum library & FIPS 186-1 DSA-1024
 * signature verifier for CMS 4.3.0#7 `03_updater_crypto` (all 22 bignum + DSA
 * functions at 0x0aaeb0..0x0ab010 and 0x0ae840..0x0b14f0).
 *
 * Uses the exact CMS 4.3.0#7 bignum_t descriptor & LIFO arena ABI:
 *   struct bignum_t { uint32_t capacity, length; int32_t sign; uint32_t *limbs; }
 *   (little-endian base-2^32 limbs, sign in {+1, -1}, zero normalized to length=0, sign=+1).
 *   bignum_alloc(cap) allocates a 16-byte header + cap*4 bytes of limbs from cms_bn_arena.
 *   bignum_free(bn) pops bn from cms_bn_arena in strict LIFO order.
 */

typedef struct
{
  unsigned int capacity;
  unsigned int length;
  int sign;
  unsigned int *limbs;
} bignum_t;

typedef struct
{
  unsigned char *base;
  unsigned char *cur;
  unsigned char *end;
} bn_arena_t;

extern void cms_abort (int code);
extern bn_arena_t cms_bn_arena;
extern const bignum_t cms_dsa_p;
extern const bignum_t cms_dsa_q;
extern const bignum_t cms_dsa_g;
extern const bignum_t cms_dsa_y;

void
bignum_assert (int cond)
{
  if (!cond)
    cms_abort (1);
}

bignum_t *
bignum_alloc (unsigned int cap)
{
  unsigned char *p = cms_bn_arena.cur;
  unsigned char *next = p + 16u + (cap << 2);
  bignum_t *bn = (bignum_t *) p;
  bignum_assert (next <= cms_bn_arena.end);
  cms_bn_arena.cur = next;
  bn->capacity = cap;
  bn->length = 0u;
  bn->sign = 1;
  bn->limbs = (unsigned int *) (p + 16u);
  return bn;
}

void
bignum_free (bignum_t *bn)
{
  unsigned char *p = (unsigned char *) bn;
  unsigned char *expected_end = p + 16u + (bn->capacity << 2);
  bignum_assert (expected_end == cms_bn_arena.cur && p >= cms_bn_arena.base);
  cms_bn_arena.cur = p;
}

void
bignum_trim (bignum_t *x, unsigned int len)
{
  while (len > 0u && x->limbs[len - 1u] == 0u)
    len--;
  x->length = len;
  if (len == 0u)
    x->sign = 1;
}

void
bignum_copy (bignum_t *dst, const bignum_t *src)
{
  unsigned int i;
  unsigned int n = src->length;
  bignum_assert (n <= dst->capacity);
  dst->length = n;
  dst->sign = src->sign;
  for (i = 0u; i < n; i++)
    dst->limbs[i] = src->limbs[i];
}

int
bignum_cmp_abs (const bignum_t *a, const bignum_t *b, int scale)
{
  int i;
  if (a->length != b->length)
    return (a->length > b->length) ? scale : -scale;
  for (i = (int) a->length - 1; i >= 0; i--)
    {
      unsigned int la = a->limbs[i];
      unsigned int lb = b->limbs[i];
      if (la != lb)
        return (la > lb) ? scale : -scale;
    }
  return 0;
}

/* Note: landmark 0x0aed68 (historically named `bignum_one` in CMS symbol map)
 * is the signed bignum comparator: returns a->sign - b->sign when signs differ,
 * else calls bignum_cmp_abs(a, b, a->sign).
 */
int
bignum_one (const bignum_t *a, const bignum_t *b)
{
  int diff = a->sign - b->sign;
  if (diff != 0)
    return diff;
  return bignum_cmp_abs (a, b, a->sign);
}

void
bignum_shift_left (bignum_t *x, unsigned int bits)
{
  unsigned int word_shift = bits >> 5;
  unsigned int bit_shift = bits & 31u;
  unsigned int n = x->length;
  unsigned int new_len;
  int i;

  if (n == 0u || bits == 0u)
    return;

  new_len = n + word_shift + (bit_shift ? 1u : 0u);
  bignum_assert (new_len <= x->capacity);

  if (bit_shift == 0u)
    {
      for (i = (int) n - 1; i >= 0; i--)
        x->limbs[i + (int) word_shift] = x->limbs[i];
    }
  else
    {
      unsigned int rshift = 32u - bit_shift;
      x->limbs[n + word_shift] = x->limbs[n - 1u] >> rshift;
      for (i = (int) n - 1; i > 0; i--)
        x->limbs[i + (int) word_shift] = (x->limbs[i] << bit_shift) | (x->limbs[i - 1] >> rshift);
      x->limbs[word_shift] = x->limbs[0] << bit_shift;
    }
  for (i = 0; i < (int) word_shift; i++)
    x->limbs[i] = 0u;
  bignum_trim (x, new_len);
}

void
bignum_shift_right (bignum_t *x, unsigned int bits)
{
  unsigned int word_shift = bits >> 5;
  unsigned int bit_shift = bits & 31u;
  unsigned int n = x->length;
  unsigned int new_len, i;

  if (n == 0u || bits == 0u)
    return;
  if (word_shift >= n)
    {
      x->length = 0u;
      x->sign = 1;
      return;
    }

  new_len = n - word_shift;
  if (bit_shift == 0u)
    {
      for (i = 0u; i < new_len; i++)
        x->limbs[i] = x->limbs[i + word_shift];
    }
  else
    {
      unsigned int lshift = 32u - bit_shift;
      for (i = 0u; i + 1u < new_len; i++)
        x->limbs[i] = (x->limbs[i + word_shift] >> bit_shift)
                      | (x->limbs[i + word_shift + 1u] << lshift);
      x->limbs[new_len - 1u] = x->limbs[n - 1u] >> bit_shift;
    }
  bignum_trim (x, new_len);
}

/* Accumulate dst += (src * scalar) << (32 * shift_words).
 * Matches CMS 0x0af160 ABI: asserts shift_words + src->length < dst->length
 * and dst->limbs[shift_words + src->length] == 0, then writes the final carry.
 */
void
bignum_times_step (bignum_t *dst, unsigned int scalar, const bignum_t *src, unsigned int shift_words)
{
  unsigned int ls = src->length;
  unsigned int i;
  unsigned int carry = 0u;

  for (i = 0u; i < ls; i++)
    {
      unsigned long long prod = (unsigned long long) scalar * (unsigned long long) src->limbs[i];
      unsigned long long sum = prod + (unsigned long long) dst->limbs[shift_words + i]
                               + (unsigned long long) carry;
      dst->limbs[shift_words + i] = (unsigned int) sum;
      carry = (unsigned int) (sum >> 32);
    }

  bignum_assert (shift_words + ls < dst->length);
  bignum_assert (dst->limbs[shift_words + ls] == 0u);
  dst->limbs[shift_words + ls] = carry;
}

void
bignum_plus_absolute (bignum_t *dst, const bignum_t *a, const bignum_t *b)
{
  unsigned int la = a->length;
  unsigned int lb = b->length;
  unsigned int n = (la > lb) ? la : lb;
  unsigned int i;
  unsigned long long carry = 0ULL;

  for (i = 0u; i < n; i++)
    {
      unsigned long long va = (i < la) ? (unsigned long long) a->limbs[i] : 0ULL;
      unsigned long long vb = (i < lb) ? (unsigned long long) b->limbs[i] : 0ULL;
      unsigned long long sum = va + vb + carry;
      dst->limbs[i] = (unsigned int) sum;
      carry = sum >> 32;
    }
  if (carry)
    {
      bignum_assert (n + 1u <= dst->capacity);
      dst->limbs[n] = (unsigned int) carry;
      bignum_trim (dst, n + 1u);
    }
  else
    {
      bignum_trim (dst, n);
    }
}

void
bignum_minus_absolute (bignum_t *dst, const bignum_t *a, const bignum_t *b)
{
  /* Requires |a| >= |b| */
  unsigned int la = a->length;
  unsigned int lb = b->length;
  unsigned int i;
  unsigned int borrow = 0u;

  for (i = 0u; i < la; i++)
    {
      unsigned int va = a->limbs[i];
      unsigned int vb = (i < lb) ? b->limbs[i] : 0u;
      unsigned int sub1 = va - vb;
      unsigned int b1 = (va < vb) ? 1u : 0u;
      unsigned int sub2 = sub1 - borrow;
      unsigned int b2 = (sub1 < borrow) ? 1u : 0u;
      dst->limbs[i] = sub2;
      borrow = b1 | b2;
    }
  bignum_trim (dst, la);
}

void
bignum_plus (bignum_t *dst, const bignum_t *a, const bignum_t *b)
{
  if (a->sign == b->sign)
    {
      dst->sign = a->sign;
      bignum_plus_absolute (dst, a, b);
    }
  else
    {
      int c = bignum_cmp_abs (a, b, 1);
      if (c >= 0)
        {
          dst->sign = a->sign;
          bignum_minus_absolute (dst, a, b);
        }
      else
        {
          dst->sign = b->sign;
          bignum_minus_absolute (dst, b, a);
        }
    }
}

void
bignum_minus (bignum_t *dst, const bignum_t *a, const bignum_t *b)
{
  bignum_t neg_b;
  neg_b.capacity = b->capacity;
  neg_b.length = b->length;
  neg_b.sign = (b->length == 0u) ? 1 : -b->sign;
  neg_b.limbs = b->limbs;
  bignum_plus (dst, a, &neg_b);
}

void
bignum_times (bignum_t *dst, const bignum_t *a, const bignum_t *b)
{
  unsigned int la = a->length;
  unsigned int lb = b->length;
  unsigned int out_len = la + lb;
  unsigned int i;

  if (la == 0u || lb == 0u)
    {
      dst->length = 0u;
      dst->sign = 1;
      return;
    }

  bignum_assert (out_len <= dst->capacity);
  for (i = 0u; i < out_len; i++)
    dst->limbs[i] = 0u;
  dst->length = out_len;

  for (i = 0u; i < la; i++)
    bignum_times_step (dst, a->limbs[i], b, i);

  dst->sign = (a->sign == b->sign) ? 1 : -1;
  bignum_trim (dst, out_len);
}

/* Return 1 if |a| < |b| * 2^(32 * shift_words), else 0. (Matches CMS 0x0afe90.) */
int
bignum_less_shifted (const bignum_t *a, const bignum_t *b, unsigned int shift_words)
{
  unsigned int la = a->length;
  unsigned int shifted = b->length + shift_words;
  unsigned int i;

  if (la != shifted)
    return (la < shifted) ? 1 : 0;
  if (la == shift_words)
    return 0;

  i = la;
  while (i > shift_words)
    {
      unsigned int va, vb;
      i--;
      va = a->limbs[i];
      vb = b->limbs[i - shift_words];
      if (va != vb)
        return (va < vb) ? 1 : 0;
    }
  return 0;
}

/* In-place shifted subtraction: a -= |b| * 2^(32 * shift_words). (Matches CMS 0x0aff60.) */
void
bignum_minus_scaled (bignum_t *a, const bignum_t *b, unsigned int shift_words)
{
  unsigned int la = a->length;
  unsigned int end = b->length + shift_words;
  unsigned int i;
  unsigned int borrow = 0u;

  bignum_assert (end <= la);

  for (i = shift_words; i < end; i++)
    {
      unsigned int va = a->limbs[i];
      unsigned int vb = b->limbs[i - shift_words];
      unsigned int sub1 = va - vb;
      unsigned int b1 = (va < vb) ? 1u : 0u;
      unsigned int sub2 = sub1 - borrow;
      unsigned int b2 = (sub1 < borrow) ? 1u : 0u;
      a->limbs[i] = sub2;
      borrow = b1 | b2;
    }

  while (borrow && i < la)
    {
      unsigned int va = a->limbs[i];
      a->limbs[i] = va - 1u;
      borrow = (va == 0u) ? 1u : 0u;
      i++;
    }

  bignum_assert (borrow == 0u);
  bignum_trim (a, la);
}

/* 64-by-32 unsigned division returning floor(((hi << 32) | lo) / d) for hi < d. */
static unsigned int
udiv64_32 (unsigned int hi, unsigned int lo, unsigned int d)
{
  unsigned int q = 0u;
  unsigned int r = hi;
  int i;

  for (i = 31; i >= 0; i--)
    {
      unsigned int carry = r >> 31;
      r = (r << 1) | ((lo >> i) & 1u);
      q <<= 1;
      if (carry || r >= d)
        {
          r -= d;
          q |= 1u;
        }
    }
  return q;
}

static unsigned int
clz32 (unsigned int v)
{
  unsigned int n = 0u;
  if (v == 0u)
    return 32u;
  while ((v & 0x80000000u) == 0u)
    {
      v <<= 1;
      n++;
    }
  return n;
}

void
bignum_divide (bignum_t *q, bignum_t *r, const bignum_t *a, const bignum_t *b)
{
  unsigned int m, n, s, i;
  int j;
  bignum_t *u, *v;
  unsigned int q_sign = (a->sign == b->sign) ? 1u : 0u;

  bignum_assert (b->length > 0u);

  if (bignum_cmp_abs (a, b, 1) < 0)
    {
      if (q)
        {
          q->length = 0u;
          q->sign = 1;
        }
      if (r)
        bignum_copy (r, a);
      return;
    }

  n = b->length;
  if (n == 1u)
    {
      /* Fast single-limb division */
      unsigned int d = b->limbs[0];
      unsigned int rem = 0u;
      unsigned int la = a->length;
      if (q)
        bignum_assert (la <= q->capacity);
      for (j = (int) la - 1; j >= 0; j--)
        {
          unsigned int ai = a->limbs[j];
          unsigned int qi = udiv64_32 (rem, ai, d);
          unsigned long long prod = (unsigned long long) qi * (unsigned long long) d;
          rem = ai - (unsigned int) prod;
          if (q)
            q->limbs[j] = qi;
        }
      if (q)
        {
          q->sign = q_sign ? 1 : -1;
          bignum_trim (q, la);
        }
      if (r)
        {
          r->limbs[0] = rem;
          r->length = rem ? 1u : 0u;
          r->sign = rem ? a->sign : 1;
        }
      return;
    }

  /* Knuth Algorithm D (base 2^32) */
  m = a->length - n;
  s = clz32 (b->limbs[n - 1u]);

  u = bignum_alloc (a->length + 2u);
  v = bignum_alloc (n + 1u);

  bignum_copy (u, a);
  bignum_copy (v, b);
  u->sign = 1;
  v->sign = 1;
  if (s > 0u)
    {
      bignum_shift_left (u, s);
      bignum_shift_left (v, s);
    }
  while (u->length <= m + n)
    u->limbs[u->length++] = 0u;

  if (q)
    {
      bignum_assert (m + 1u <= q->capacity);
      q->length = m + 1u;
      q->sign = q_sign ? 1 : -1;
    }

  for (j = (int) m; j >= 0; j--)
    {
      unsigned int u_hi = u->limbs[j + (int) n];
      unsigned int u_lo = u->limbs[j + (int) n - 1];
      unsigned int u_lo2 = u->limbs[j + (int) n - 2];
      unsigned int v1 = v->limbs[n - 1u];
      unsigned int v2 = v->limbs[n - 2u];
      unsigned int qhat;
      unsigned long long rhat;

      if (u_hi >= v1)
        {
          qhat = 0xFFFFFFFFu;
          rhat = (unsigned long long) u_lo + (unsigned long long) v1;
        }
      else
        {
          unsigned long long p;
          qhat = udiv64_32 (u_hi, u_lo, v1);
          p = (unsigned long long) qhat * (unsigned long long) v1;
          rhat = (((unsigned long long) u_hi << 32) | (unsigned long long) u_lo) - p;
        }

      while (rhat < 0x100000000ULL)
        {
          unsigned long long lhs = (unsigned long long) qhat * (unsigned long long) v2;
          unsigned long long rhs = (rhat << 32) | (unsigned long long) u_lo2;
          if (lhs <= rhs)
            break;
          qhat--;
          rhat += (unsigned long long) v1;
        }

      /* Multiply and subtract: u[j..j+n] -= qhat * v[0..n-1] */
      {
        unsigned int k = 0u;
        unsigned int borrow = 0u;
        for (i = 0u; i < n; i++)
          {
            unsigned long long prod = (unsigned long long) qhat * (unsigned long long) v->limbs[i]
                                      + (unsigned long long) k;
            unsigned int p_lo = (unsigned int) prod;
            unsigned int ul = u->limbs[j + (int) i];
            unsigned int s1 = ul - p_lo;
            unsigned int b1 = (ul < p_lo) ? 1u : 0u;
            unsigned int s2 = s1 - borrow;
            unsigned int b2 = (s1 < borrow) ? 1u : 0u;
            u->limbs[j + (int) i] = s2;
            k = (unsigned int) (prod >> 32);
            borrow = b1 | b2;
          }
        {
          unsigned int ul = u->limbs[j + (int) n];
          unsigned int s1 = ul - k;
          unsigned int b1 = (ul < k) ? 1u : 0u;
          unsigned int s2 = s1 - borrow;
          unsigned int b2 = (s1 < borrow) ? 1u : 0u;
          u->limbs[j + (int) n] = s2;
          borrow = b1 | b2;
        }

        if (borrow)
          {
            /* Add back v once */
            unsigned long long c = 0ULL;
            qhat--;
            for (i = 0u; i < n; i++)
              {
                unsigned long long sum = (unsigned long long) u->limbs[j + (int) i]
                                         + (unsigned long long) v->limbs[i] + c;
                u->limbs[j + (int) i] = (unsigned int) sum;
                c = sum >> 32;
              }
            u->limbs[j + (int) n] += (unsigned int) c;
          }
      }

      if (q)
        q->limbs[j] = qhat;
    }

  if (q)
    bignum_trim (q, m + 1u);

  if (r)
    {
      bignum_trim (u, n);
      if (s > 0u)
        bignum_shift_right (u, s);
      bignum_copy (r, u);
      if (r->length > 0u)
        r->sign = a->sign;
    }

  bignum_free (v);
  bignum_free (u);
}

void
bignum_exp_rem (bignum_t *dst, const bignum_t *base, const bignum_t *exp, const bignum_t *mod)
{
  unsigned int cap = mod->length * 2u + 2u;
  bignum_t *res, *bcur, *prod;
  int i, bit;

  res = bignum_alloc (cap);
  bcur = bignum_alloc (cap);
  prod = bignum_alloc (cap);

  res->limbs[0] = 1u;
  res->length = 1u;
  res->sign = 1;

  bignum_divide ((bignum_t *) 0, bcur, base, mod);

  for (i = 0; i < (int) exp->length; i++)
    {
      unsigned int w = exp->limbs[i];
      int max_bit = (i == (int) exp->length - 1) ? (31 - (int) clz32 (w)) : 31;
      for (bit = 0; bit <= max_bit; bit++)
        {
          if ((w >> bit) & 1u)
            {
              bignum_times (prod, res, bcur);
              bignum_divide ((bignum_t *) 0, res, prod, mod);
            }
          if (i < (int) exp->length - 1 || bit < max_bit)
            {
              bignum_times (prod, bcur, bcur);
              bignum_divide ((bignum_t *) 0, bcur, prod, mod);
            }
        }
    }

  bignum_copy (dst, res);

  bignum_free (prod);
  bignum_free (bcur);
  bignum_free (res);
}

/* Extended Euclidean algorithm: asserts a >= b and computes g = gcd(a, b)
 * together with Bezout coefficients u, v satisfying u*a + v*b = g.
 * Matches CMS 0x0b0f60 ABI.
 */
void
bignum_gcd (bignum_t *g, bignum_t *u, bignum_t *v, const bignum_t *a, const bignum_t *b)
{
  unsigned int cap;
  bignum_t *r0, *r1, *r2, *u0, *u1, *u2, *v0, *v1, *v2, *q, *prod;

  bignum_assert (bignum_one (a, b) >= 0);

  cap = a->length + 3u;
  r0 = bignum_alloc (cap);
  r1 = bignum_alloc (cap);
  r2 = bignum_alloc (cap);
  u0 = bignum_alloc (cap);
  u1 = bignum_alloc (cap);
  u2 = bignum_alloc (cap);
  v0 = bignum_alloc (cap);
  v1 = bignum_alloc (cap);
  v2 = bignum_alloc (cap);
  q = bignum_alloc (cap);
  prod = bignum_alloc (cap * 2u);

  bignum_copy (r0, a);
  bignum_copy (r1, b);

  u0->limbs[0] = 1u;
  u0->length = 1u;
  u0->sign = 1;
  u1->length = 0u;
  u1->sign = 1;

  v0->length = 0u;
  v0->sign = 1;
  v1->limbs[0] = 1u;
  v1->length = 1u;
  v1->sign = 1;

  while (r1->length > 0u)
    {
      bignum_divide (q, r2, r0, r1);

      bignum_times (prod, q, u1);
      bignum_minus (u2, u0, prod);

      bignum_times (prod, q, v1);
      bignum_minus (v2, v0, prod);

      bignum_copy (r0, r1);
      bignum_copy (r1, r2);
      bignum_copy (u0, u1);
      bignum_copy (u1, u2);
      bignum_copy (v0, v1);
      bignum_copy (v1, v2);
    }

  bignum_copy (g, r0);
  bignum_copy (u, u0);
  bignum_copy (v, v0);

  bignum_free (prod);
  bignum_free (q);
  bignum_free (v2);
  bignum_free (v1);
  bignum_free (v0);
  bignum_free (u2);
  bignum_free (u1);
  bignum_free (u0);
  bignum_free (r2);
  bignum_free (r1);
  bignum_free (r0);
}

void
bignum_inverse_rem (bignum_t *dst, const bignum_t *a, const bignum_t *m)
{
  bignum_t *g, *u;

  g = bignum_alloc (m->length + 1u);
  u = bignum_alloc (m->length + 1u);
  bignum_assert (bignum_one (m, a) > 0);
  bignum_gcd (g, u, dst, m, a);
  if (dst->sign == -1)
    {
      bignum_plus (u, m, dst);
      bignum_copy (dst, u);
    }
  bignum_free (u);
  bignum_free (g);
}

int
dsa_verify (const bignum_t *hash, const bignum_t *r, const bignum_t *s)
{
  unsigned int p_cap = cms_dsa_p.length * 2u + 4u;
  unsigned int q_cap = cms_dsa_q.length * 2u + 4u;
  bignum_t *w, *u1, *u2, *t1, *t2, *prod, *v;
  int ok;

  /* Require 0 < r < q and 0 < s < q */
  if (r->length == 0u || r->sign < 0 || bignum_one (r, &cms_dsa_q) >= 0)
    return 0;
  if (s->length == 0u || s->sign < 0 || bignum_one (s, &cms_dsa_q) >= 0)
    return 0;

  w = bignum_alloc (q_cap);
  u1 = bignum_alloc (q_cap);
  u2 = bignum_alloc (q_cap);
  t1 = bignum_alloc (p_cap);
  t2 = bignum_alloc (p_cap);
  prod = bignum_alloc (p_cap);
  v = bignum_alloc (p_cap);

  bignum_inverse_rem (w, s, &cms_dsa_q);

  bignum_times (prod, hash, w);
  bignum_divide ((bignum_t *) 0, u1, prod, &cms_dsa_q);

  bignum_times (prod, r, w);
  bignum_divide ((bignum_t *) 0, u2, prod, &cms_dsa_q);

  bignum_exp_rem (t1, &cms_dsa_g, u1, &cms_dsa_p);
  bignum_exp_rem (t2, &cms_dsa_y, u2, &cms_dsa_p);

  bignum_times (prod, t1, t2);
  bignum_divide ((bignum_t *) 0, v, prod, &cms_dsa_p);
  bignum_divide ((bignum_t *) 0, u1, v, &cms_dsa_q);

  ok = (bignum_one (u1, r) == 0) ? 1 : 0;

  bignum_free (v);
  bignum_free (prod);
  bignum_free (t2);
  bignum_free (t1);
  bignum_free (u2);
  bignum_free (u1);
  bignum_free (w);

  return ok;
}
