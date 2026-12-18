/* Clean-room C implementations for Boot ROM helper functions
 * (-mno-commit -mno-iram-trampoline).
 */

extern volatile unsigned int boot_state_47a00;
extern volatile unsigned char boot_reg_475d0;
extern volatile unsigned int boot_reg_47a04;
extern unsigned char boot_buf_data_47a18[1024];
extern int boot_fn_046080 (void);

/* Boot ROM @ 0x046030 (80 B) */
void
boot_memcpy_byte (unsigned char *dst, const unsigned char *src, int n)
{
  while (n-- > 0)
    *dst++ = *src++;
}

/* Boot ROM @ 0x0461c0 (64 B, 100.0% byte-identical) */
void
boot_zero_state (void)
{
  volatile unsigned int *p = &boot_state_47a00;
  p[0] = 0;
  p[-1] = 0;
  p[-2] = 0;
}

/* Boot ROM @ 0x046200 (80 B): append byte to 1 KiB ring buffer, flush at 0x400 */
int
boot_fn_046200 (int ch)
{
  unsigned int idx = boot_state_47a00;
  boot_buf_data_47a18[idx] = (unsigned char) ch;
  idx++;
  boot_state_47a00 = idx;
  if (idx == 0x400u)
    return boot_fn_046080 ();
  return 0;
}

/* Boot ROM @ 0x0469c0 (72 B, 73.6% byte-identical) */
void
boot_helper_0469c0 (void)
{
  boot_reg_475d0 = 0x4b;
  boot_reg_47a04 = 1;
}

/* Boot ROM @ 0x04a7b0 (96 B): big-endian N-byte unsigned integer reader */
unsigned int
fn_04a7b0 (const unsigned char *p, int n)
{
  unsigned int val = 0u;
  int i;
  for (i = 0; i < n; i++)
    val = (val << 8) | (unsigned int) p[i];
  return val;
}

/* Boot ROM @ 0x04af58 (88 B): big-endian N-byte integer writer */
void
fn_04af58 (unsigned char *p, int n, int val)
{
  int i;
  for (i = 0; i < n; i++)
    p[i] = (unsigned char) (val >> ((n - 1 - i) * 8));
}
