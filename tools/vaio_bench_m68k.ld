ENTRY(_start)
MEMORY {
    RAM (rwx) : ORIGIN = 0x00000400, LENGTH = 0x0007FC00
}
SECTIONS {
    .text : {
        *(.text.entry)
        *(.text .text.*)
        *(.rodata .rodata.*)
    } > RAM
    . = ALIGN(4);
    .data : {
        *(.data .data.*)
    } > RAM
    . = ALIGN(4);
    __bss_start = .;
    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    } > RAM
    . = ALIGN(4);
    __bss_end = .;
}
