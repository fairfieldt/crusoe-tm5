/* Clean-room C arbitrary-precision bignum library & FIPS 186-1 DSA-1024
 * signature verifier for CMS 4.3.0#7 `03_updater_crypto`.
 *
 * Uses the exact CMS bignum_t descriptor ABI:
 *   struct bignum_t { uint32_t capacity, length; int32_t sign; uint32_t *limbs; }
 *   (little-endian base-2^32 limbs, sign in {+1, -1}, zero normalized to length=0, sign=+1).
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
  unsigned int *base;
  unsigned int *cur;
  unsigned int *end;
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

void
bignum_alloc (bignum_t *bn, unsigned int cap)
{
  unsigned int *p = cms_bn_arena.cur;
  unsigned int *next = p + cap;
  bignum_assert (next <= cms_bn_arena.end);
  cms_bn_arena.cur = next;
  bn->capacity = cap;
  bn->length = 0;
  bn->sign = 1;
  bn->limbs = p;
}

void
bignum_free (bignum_t *bn)
{
  bignum_assert (bn->limbs >= cms_bn_arena.base && bn->limbs <= cms_bn_arena.cur);
  cms_bn_arena.cur = bn->limbs;
}

void
bignum_trim (bignum_t *x)
{
  unsigned int len = x->length;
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
      unsigned int carry = 0u;
      x->limbs[n + word_shift] = x->limbs[n - 1u] >> rshift;
      for (i = (int) n - 1; i > 0; i--)
        x->limbs[i + (int) word_shift] = (x->limbs[i] << bit_shift) | (x->limbs[i - 1] >> rshift);
      x->limbs[word_shift] = x->limbs[0] << bit_shift;
      (void) carry;
    }
  for (i = 0; i < (int) word_shift; i++)
    x->limbs[i] = 0u;
  x->length = new_len;
  bignum_trim (x);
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
  x->length = new_len;
  bignum_trim (x);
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
      dst->length = n + 1u;
    }
  else
    {
      dst->length = n;
    }
  bignum_trim (dst);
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
  dst->length = la;
  bignum_trim (dst);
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
  unsigned int i, j;

  if (la == 0u || lb == 0u)
    {
      dst->length = 0u;
      dst->sign = 1;
      return;
    }

  bignum_assert (out_len <= dst->capacity);
  for (i = 0u; i < out_len; i++)
    dst->limbs[i] = 0u;

  for (i = 0u; i < la; i++)
    {
      unsigned int ai = a->limbs[i];
      unsigned int carry = 0u;
      for (j = 0u; j < lb; j++)
        {
          unsigned long long prod = (unsigned long long) ai * (unsigned long long) b->limbs[j];
          unsigned long long sum = prod + (unsigned long long) dst->limbs[i + j] + (unsigned long long) carry;
          dst->limbs[i + j] = (unsigned int) sum;
          carry = (unsigned int) (sum >> 32);
        }
      dst->limbs[i + lb] = carry;
    }

  dst->length = out_len;
  dst->sign = (a->sign == b->sign) ? 1 : -1;
  bignum_trim (dst);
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
  bignum_t u, v;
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
        {
          bignum_copy (r, a);
        }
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
          q->length = la;
          q->sign = q_sign ? 1 : -1;
          bignum_trim (q);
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

  bignum_alloc (&u, a->length + 2u);
  bignum_alloc (&v, n + 1u);

  bignum_copy (&u, a);
  bignum_copy (&v, b);
  u.sign = 1;
  v.sign = 1;
  if (s > 0u)
    {
      bignum_shift_left (&u, s);
      bignum_shift_left (&v, s);
    }
  while (u.length <= m + n)
    u.limbs[u.length++] = 0u;

  if (q)
    {
      bignum_assert (m + 1u <= q->capacity);
      q->length = m + 1u;
      q->sign = q_sign ? 1 : -1;
    }

  for (j = (int) m; j >= 0; j--)
    {
      unsigned int u_hi = u.limbs[j + (int) n];
      unsigned int u_lo = u.limbs[j + (int) n - 1];
      unsigned int u_lo2 = u.limbs[j + (int) n - 2];
      unsigned int v1 = v.limbs[n - 1u];
      unsigned int v2 = v.limbs[n - 2u];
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
            unsigned long long prod = (unsigned long long) qhat * (unsigned long long) v.limbs[i]
                                      + (unsigned long long) k;
            unsigned int p_lo = (unsigned int) prod;
            unsigned int ul = u.limbs[j + (int) i];
            unsigned int s1 = ul - p_lo;
            unsigned int b1 = (ul < p_lo) ? 1u : 0u;
            unsigned int s2 = s1 - borrow;
            unsigned int b2 = (s1 < borrow) ? 1u : 0u;
            u.limbs[j + (int) i] = s2;
            k = (unsigned int) (prod >> 32);
            borrow = b1 | b2;
          }
        {
          unsigned int ul = u.limbs[j + (int) n];
          unsigned int s1 = ul - k;
          unsigned int b1 = (ul < k) ? 1u : 0u;
          unsigned int s2 = s1 - borrow;
          unsigned int b2 = (s1 < borrow) ? 1u : 0u;
          u.limbs[j + (int) n] = s2;
          borrow = b1 | b2;
        }

        if (borrow)
          {
            /* Add back v once */
            unsigned long long c = 0ULL;
            qhat--;
            for (i = 0u; i < n; i++)
              {
                unsigned long long sum = (unsigned long long) u.limbs[j + (int) i]
                                         + (unsigned long long) v.limbs[i] + c;
                u.limbs[j + (int) i] = (unsigned int) sum;
                c = sum >> 32;
              }
            u.limbs[j + (int) n] += (unsigned int) c;
          }
      }

      if (q)
        q->limbs[j] = qhat;
    }

  if (q)
    bignum_trim (q);

  if (r)
    {
      u.length = n;
      bignum_trim (&u);
      if (s > 0u)
        bignum_shift_right (&u, s);
      bignum_copy (r, &u);
      if (r->length > 0u)
        r->sign = a->sign;
    }

  bignum_free (&v);
  bignum_free (&u);
}

void
bignum_exp_rem (bignum_t *dst, const bignum_t *base, const bignum_t *exp, const bignum_t *mod)
{
  unsigned int cap = mod->length * 2u + 2u;
  bignum_t res, bcur, prod;
  int i, bit;

  bignum_alloc (&res, cap);
  bignum_alloc (&bcur, cap);
  bignum_alloc (&prod, cap);

  res.limbs[0] = 1u;
  res.length = 1u;
  res.sign = 1;

  bignum_divide ((bignum_t *) 0, &bcur, base, mod);

  for (i = 0; i < (int) exp->length; i++)
    {
      unsigned int w = exp->limbs[i];
      int max_bit = (i == (int) exp->length - 1) ? (31 - (int) clz32 (w)) : 31;
      for (bit = 0; bit <= max_bit; bit++)
        {
          if ((w >> bit) & 1u)
            {
              bignum_times (&prod, &res, &bcur);
              bignum_divide ((bignum_t *) 0, &res, &prod, mod);
            }
          if (i < (int) exp->length - 1 || bit < max_bit)
            {
              bignum_times (&prod, &bcur, &bcur);
              bignum_divide ((bignum_t *) 0, &bcur, &prod, mod);
            }
        }
    }

  bignum_copy (dst, &res);

  bignum_free (&prod);
  bignum_free (&bcur);
  bignum_free (&res);
}

void
bignum_inverse_rem (bignum_t *dst, const bignum_t *a, const bignum_t *m)
{
  /* Extended Euclidean algorithm: computes dst = a^-1 mod m (for gcd(a, m) == 1). */
  unsigned int cap = ((a->length > m->length) ? a->length : m->length) * 2u + 4u;
  bignum_t r0, r1, t0, t1, q, r2, qt, t2;

  bignum_alloc (&r0, cap);
  bignum_alloc (&r1, cap);
  bignum_alloc (&t0, cap);
  bignum_alloc (&t1, cap);
  bignum_alloc (&q, cap);
  bignum_alloc (&r2, cap);
  bignum_alloc (&qt, cap);
  bignum_alloc (&t2, cap);

  bignum_copy (&r0, m);
  bignum_divide ((bignum_t *) 0, &r1, a, m);
  t0.length = 0u;
  t0.sign = 1;
  t1.limbs[0] = 1u;
  t1.length = 1u;
  t1.sign = 1;

  while (r1.length > 0u)
    {
      bignum_divide (&q, &r2, &r0, &r1);
      bignum_times (&qt, &q, &t1);
      bignum_minus (&t2, &t0, &qt);

      bignum_copy (&r0, &r1);
      bignum_copy (&r1, &r2);
      bignum_copy (&t0, &t1);
      bignum_copy (&t1, &t2);
    }

  if (t0.sign < 0)
    bignum_plus (dst, &t0, m);
  else
    bignum_copy (dst, &t0);

  bignum_free (&t2);
  bignum_free (&qt);
  bignum_free (&r2);
  bignum_free (&q);
  bignum_free (&t1);
  bignum_free (&t0);
  bignum_free (&r1);
  bignum_free (&r0);
}

int
dsa_verify (const bignum_t *hash, const bignum_t *r, const bignum_t *s)
{
  unsigned int p_cap = cms_dsa_p.length * 2u + 4u;
  unsigned int q_cap = cms_dsa_q.length * 2u + 4u;
  bignum_t w, u1, u2, t1, t2, prod, v;
  int ok;

  /* Require 0 < r < q and 0 < s < q */
  if (r->length == 0u || r->sign < 0 || bignum_one (r, &cms_dsa_q) >= 0)
    return 0;
  if (s->length == 0u || s->sign < 0 || bignum_one (s, &cms_dsa_q) >= 0)
    return 0;

  bignum_alloc (&w, q_cap);
  bignum_alloc (&u1, q_cap);
  bignum_alloc (&u2, q_cap);
  bignum_alloc (&t1, p_cap);
  bignum_alloc (&t2, p_cap);
  bignum_alloc (&prod, p_cap);
  bignum_alloc (&v, p_cap);

  bignum_inverse_rem (&w, s, &cms_dsa_q);

  bignum_times (&prod, hash, &w);
  bignum_divide ((bignum_t *) 0, &u1, &prod, &cms_dsa_q);

  bignum_times (&prod, r, &w);
  bignum_divide ((bignum_t *) 0, &u2, &prod, &cms_dsa_q);

  bignum_exp_rem (&t1, &cms_dsa_g, &u1, &cms_dsa_p);
  bignum_exp_rem (&t2, &cms_dsa_y, &u2, &cms_dsa_p);

  bignum_times (&prod, &t1, &t2);
  bignum_divide ((bignum_t *) 0, &v, &prod, &cms_dsa_p);
  bignum_divide ((bignum_t *) 0, &u1, &v, &cms_dsa_q);

  ok = (bignum_one (&u1, r) == 0) ? 1 : 0;

  bignum_free (&v);
  bignum_free (&prod);
  bignum_free (&t2);
  bignum_free (&t1);
  bignum_free (&u2);
  bignum_free (&u1);
  bignum_free (&w);

  return ok;
}
