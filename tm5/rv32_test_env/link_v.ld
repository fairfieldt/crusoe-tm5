/* Linker script for Sv32 virtual-memory U-mode (-v-) RV32 riscv-tests under Stage-2.
 *
 * Physical RAM starts at 0x80000000:
 *   0x80000000..0x8000FFFF  S-mode bootstrap, trap vector, tohost, Sv32 page tables (identity-mapped, U=0)
 *   0x80010000..0x8004FFFF  U-mode test code & data (LMA = 0x80010000, VMA = 0x00400000, 4 KiB L0 pages, U=1)
 */
OUTPUT_ARCH( "riscv" )
ENTRY( _start )

SECTIONS
{
  . = 0x80000000;
  .text.init : { *(.text.init) }
  . = ALIGN(0x1000);
  .tohost : { *(.tohost) }
  . = ALIGN(0x1000);
  .sv32_pt (NOLOAD) : {
    *(.sv32_pt)
  }

  . = 0x00400000;
  _user_vma_start = .;
  .text : AT(0x80010000) {
    *(.text .text.*)
  }
  . = ALIGN(0x1000);
  .rodata : AT(0x80010000 + (ADDR(.rodata) - _user_vma_start)) {
    *(.rodata .rodata.*)
  }
  . = ALIGN(0x1000);
  .data : AT(0x80010000 + (ADDR(.data) - _user_vma_start)) {
    *(.data .data.*)
  }
  . = ALIGN(0x1000);
  .bss : AT(0x80010000 + (ADDR(.bss) - _user_vma_start)) {
    *(.bss .bss.* COMMON)
  }
  _user_vma_end = .;
}
