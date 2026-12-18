/* Clean-room C implementation of SHA-1 (FIPS 180-1) for CMS 4.3.0#7
 * `03_updater_crypto` (`sha1_init`, `sha1_compress`, `sha1_final`).
 *
 * Note on word ordering: CMS 4.3.0#7 stores 32-bit message words directly
 * as host uint32_t words (no per-word byte swap).
 */

static inline unsigned int
rol32 (unsigned int x, unsigned int n)
{
  return (x << n) | (x >> (32u - n));
}

void
sha1_init (unsigned int *h)
{
  h[0] = 0x67452301u;
  h[1] = 0xefcdab89u;
  h[2] = 0x98badcfeu;
  h[3] = 0x10325476u;
  h[4] = 0xc3d2e1f0u;
}

void
sha1_compress (unsigned int *h, const unsigned int *blk)
{
  unsigned int w[80];
  unsigned int a, b, c, d, e, f, k, tmp;
  int i;

  for (i = 0; i < 16; i++)
    w[i] = blk[i];
  for (i = 16; i < 80; i++)
    {
      unsigned int x = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
      w[i] = rol32 (x, 1u);
    }

  a = h[0];
  b = h[1];
  c = h[2];
  d = h[3];
  e = h[4];

  for (i = 0; i < 80; i++)
    {
      if (i < 20)
        {
          f = (b & c) | ((~b) & d);
          k = 0x5a827999u;
        }
      else if (i < 40)
        {
          f = b ^ c ^ d;
          k = 0x6ed9eba1u;
        }
      else if (i < 60)
        {
          f = (b & c) | (b & d) | (c & d);
          k = 0x8f1bbcdcu;
        }
      else
        {
          f = b ^ c ^ d;
          k = 0xca62c1d6u;
        }
      tmp = rol32 (a, 5u) + f + e + k + w[i];
      e = d;
      d = c;
      c = rol32 (b, 30u);
      b = a;
      a = tmp;
    }

  h[0] += a;
  h[1] += b;
  h[2] += c;
  h[3] += d;
  h[4] += e;
}

void
sha1_final (unsigned int *h, const unsigned int *tail, unsigned int total_words)
{
  unsigned int buf[16];
  unsigned int n = total_words & 15u;
  unsigned int i;

  for (i = 0; i < n; i++)
    buf[i] = tail[i];
  buf[n] = 0x80000000u;
  for (i = n + 1u; i < 16u; i++)
    buf[i] = 0u;

  if (n >= 14u)
    {
      sha1_compress (h, buf);
      for (i = 0; i < 14u; i++)
        buf[i] = 0u;
    }

  buf[14] = total_words >> 27;
  buf[15] = total_words << 5;
  sha1_compress (h, buf);
}
