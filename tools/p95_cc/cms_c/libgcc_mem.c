/* Clean-room C implementations for CMS 4.3.0#7 `15_libgcc_runtime` memory helpers
 * (Partition 2: -mpreserve-guest -mcommit -miram-trampoline).
 */

extern const char *cms_version_ptr_global;

const char *
__get_cms_version_ptr (void)
{
  return cms_version_ptr_global;
}

void *
cms_memcpy (void *dst, const void *src, int n)
{
  unsigned char *d = (unsigned char *) dst;
  const unsigned char *s = (const unsigned char *) src;

  if ((((unsigned int) d | (unsigned int) s | (unsigned int) n) & 3u) == 0u)
    {
      unsigned int *dw = (unsigned int *) d;
      const unsigned int *sw = (const unsigned int *) s;
      int nw = n >> 2;
      while (nw > 0)
        {
          *dw++ = *sw++;
          nw--;
        }
      return dst;
    }

  while (n > 0)
    {
      *d++ = *s++;
      n--;
    }
  return dst;
}

void *
cms_memset (void *dst, int c, int n)
{
  unsigned char *d = (unsigned char *) dst;
  unsigned char b = (unsigned char) c;

  if ((((unsigned int) d | (unsigned int) n) & 3u) == 0u)
    {
      unsigned int w = (unsigned int) b;
      unsigned int *dw = (unsigned int *) d;
      int nw = n >> 2;
      w |= w << 8;
      w |= w << 16;
      while (nw > 0)
        {
          *dw++ = w;
          nw--;
        }
      return dst;
    }

  while (n > 0)
    {
      *d++ = b;
      n--;
    }
  return dst;
}

void *
cms_memmove (void *dst, const void *src, int n)
{
  unsigned char *d = (unsigned char *) dst;
  const unsigned char *s = (const unsigned char *) src;

  if (n <= 0 || d == s)
    return dst;

  if ((unsigned int) d < (unsigned int) s
      || (unsigned int) d >= (unsigned int) s + (unsigned int) n)
    {
      if ((((unsigned int) d | (unsigned int) s | (unsigned int) n) & 3u) == 0u)
        {
          unsigned int *dw = (unsigned int *) d;
          const unsigned int *sw = (const unsigned int *) s;
          int nw = n >> 2;
          while (nw > 0)
            {
              *dw++ = *sw++;
              nw--;
            }
          return dst;
        }
      while (n > 0)
        {
          *d++ = *s++;
          n--;
        }
    }
  else
    {
      d += n;
      s += n;
      while (n > 0)
        {
          *--d = *--s;
          n--;
        }
    }
  return dst;
}
