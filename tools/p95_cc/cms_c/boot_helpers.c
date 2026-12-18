/* Clean-room C implementations for Boot ROM helper functions
 * (-mno-commit -mno-iram-trampoline).
 */

extern volatile unsigned int boot_state_47a00;
extern volatile unsigned char boot_reg_475d0;
extern volatile unsigned int boot_reg_47a04;

void
boot_memcpy_byte (unsigned char *dst, const unsigned char *src, int n)
{
  while (n-- > 0)
    *dst++ = *src++;
}

void
boot_zero_state (void)
{
  volatile unsigned int *p = &boot_state_47a00;
  p[0] = 0;
  p[-1] = 0;
  p[-2] = 0;
}

void
boot_helper_0469c0 (void)
{
  boot_reg_475d0 = 0x4b;
  boot_reg_47a04 = 1;
}
