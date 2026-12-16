/*
 * Zero-flash native TM5800 VLIW / RV32 warm-reset loader for Sony VAIO PCG-C1MSX.
 *
 * Multiboot1 ELF32 (bootable by GRUB2 on real VAIO hardware or QEMU with zero
 * touches to Windows XP, partitions, or flash ROM).
 *
 * Modes (selected via DEFAULT_MODE or Multiboot cmdline "mode=probe|vliw-hello|rv32"):
 *   probe      - Read-only verification of PCI 00:00.0:0x4c shrink (0x0100 -> 0x0080),
 *                auto-detection of CMS_BASE (0x07000000 vs 0x07100000), and clean restore.
 *   vliw-hello - Plants a small native TM5800 VLIW payload at CMS 0x057070 that draws a
 *                banner directly to VGA 0xB8000 (sel=8) and COM1 0x3f8 (sel=10), plants
 *                a one-shot resume descriptor (flags=7) at CMS 0x000400, WBINVD, warm reset.
 *   rv32       - Loads RV32 kernel + initrd/bundle + FDT to low DRAM (0x01000000..),
 *                plants Stage-2 native TM5800 VLIW RV32GC+Sv32 CMS at CMS 0x00400000 and
 *                entry shim at CMS 0x057070, plants one-shot resume descriptor, WBINVD,
 *                and warm-resets straight into native RV32 Dross or RV32 Linux!
 */

#include <stdint.h>
#include <stddef.h>

#include "vaio_warm_payloads.h"

/* Multiboot1 header placed in .multiboot at start of image */
__attribute__((section(".multiboot"), aligned(4), used))
static const uint32_t mb_header[3] = {
    0x1BADB002U,
    0x00000003U,
    (uint32_t)(-(0x1BADB002U + 0x00000003U)),
};

typedef struct {
    uint32_t flags;
    uint32_t mem_lower;
    uint32_t mem_upper;
    uint32_t boot_device;
    uint32_t cmdline;
    uint32_t mods_count;
    uint32_t mods_addr;
} mb_info_t;

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile("outb %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint8_t inb(uint16_t port) {
    uint8_t val;
    __asm__ volatile("inb %1, %0" : "=a"(val) : "Nd"(port));
    return val;
}
static inline void outl(uint16_t port, uint32_t val) {
    __asm__ volatile("outl %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint32_t inl(uint16_t port) {
    uint32_t val;
    __asm__ volatile("inl %1, %0" : "=a"(val) : "Nd"(port));
    return val;
}
static inline void outw(uint16_t port, uint16_t val) {
    __asm__ volatile("outw %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint16_t inw(uint16_t port) {
    uint16_t val;
    __asm__ volatile("inw %1, %0" : "=a"(val) : "Nd"(port));
    return val;
}
static inline void wbinvd(void) {
    __asm__ volatile("wbinvd" ::: "memory");
}

static uint32_t pci_read32(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off) {
    uint32_t addr = 0x80000000U | ((uint32_t)bus << 16) | ((uint32_t)dev << 11)
                  | ((uint32_t)fn << 8) | (off & 0xFCU);
    outl(0xCF8, addr);
    return inl(0xCFC);
}

static uint16_t pci_read16(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off) {
    uint32_t v = pci_read32(bus, dev, fn, off);
    return (uint16_t)((v >> ((off & 2U) * 8U)) & 0xFFFFU);
}

static void pci_write16(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off, uint16_t val) {
    uint32_t addr = 0x80000000U | ((uint32_t)bus << 16) | ((uint32_t)dev << 11)
                  | ((uint32_t)fn << 8) | (off & 0xFCU);
    outl(0xCF8, addr);
    outw((uint16_t)(0xCFC + (off & 2U)), val);
}

/* Simple VGA 80x25 + COM1 0x3f8 console */
static volatile uint16_t *const VGA = (volatile uint16_t *)0x000B8000U;
static uint32_t vga_pos = 0;

static void console_init(void) {
    /* Initialize COM1 115200 8N1 (harmless if no physical RS-232) */
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x80);
    outb(0x3F8 + 0, 0x01);
    outb(0x3F8 + 1, 0x00);
    outb(0x3F8 + 3, 0x03);
    outb(0x3F8 + 2, 0xC7);
    outb(0x3F8 + 4, 0x03);
    for (uint32_t i = 0; i < 80 * 25; i++) {
        VGA[i] = 0x0720;
    }
    vga_pos = 0;
}

static void putc_both(char c) {
    outb(0x3F8, (uint8_t)c);
    if (c == '\r') return;
    if (c == '\n') {
        vga_pos = ((vga_pos / 80U) + 1U) * 80U;
        if (vga_pos >= 80U * 25U) {
            vga_pos = 0;
        }
        for (uint32_t i = 0; i < 80; i++) {
            VGA[vga_pos + i] = 0x0720;
        }
        return;
    }
    VGA[vga_pos] = (uint16_t)(0x0F00U | (uint8_t)c);
    vga_pos++;
    if (vga_pos >= 80U * 25U) {
        vga_pos = 0;
    }
}

static void puts_both(const char *s) {
    while (*s) putc_both(*s++);
}

static void put_hex32(uint32_t v) {
    static const char hex[] = "0123456789ABCDEF";
    puts_both("0x");
    for (int i = 28; i >= 0; i -= 4) {
        putc_both(hex[(v >> i) & 0xFU]);
    }
}

static void put_hex16(uint16_t v) {
    static const char hex[] = "0123456789ABCDEF";
    puts_both("0x");
    for (int i = 12; i >= 0; i -= 4) {
        putc_both(hex[(v >> i) & 0xFU]);
    }
}

static int str_contains(const char *hay, const char *needle) {
    if (!hay) return 0;
    for (; *hay; hay++) {
        const char *h = hay, *n = needle;
        while (*h && *n && *h == *n) { h++; n++; }
        if (!*n) return 1;
    }
    return 0;
}

static void memcpy_bytes(volatile uint8_t *dst, const uint8_t *src, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        dst[i] = src[i];
    }
}

static void memset_zero(volatile uint8_t *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        dst[i] = 0;
    }
}

/* Check whether candidate physical base holds decompressed Sony VAIO CMS 4.3.0#7:
 *   CMS + 0x08e000: 0x14b00000, 0x14b00000, 0x13b9bf0d, 0x83b00600
 *   CMS + 0x183b58: "TransmetaCPU" (0x6e617254, 0x74656d73)
 */
static int check_cms_base(uint32_t base) {
    volatile const uint32_t *hdr = (volatile const uint32_t *)(uintptr_t)(base + 0x0008E000U);
    volatile const uint32_t *id  = (volatile const uint32_t *)(uintptr_t)(base + 0x00183B58U);
    uint32_t h0 = hdr[0], h1 = hdr[1], h2 = hdr[2], h3 = hdr[3];
    uint32_t s0 = id[0],  s1 = id[1];
    puts_both("  check "); put_hex32(base);
    puts_both(" +8e000="); put_hex32(h0); putc_both(' '); put_hex32(h2);
    puts_both(" +183b58="); put_hex32(s0); putc_both(' '); put_hex32(s1);
    putc_both('\n');
    return (h0 == 0x14B00000U && h1 == 0x14B00000U &&
            h2 == 0x13B9BF0DU && h3 == 0x83B00600U &&
            s0 == 0x6E617254U && s1 == 0x74656D73U);
}

static void trigger_warm_reset(void) {
    __asm__ volatile("cli");
    wbinvd();
    /* Standard i8042 keyboard controller CPU reset pulse (0xFE to 0x64) */
    for (int i = 0; i < 100000; i++) {
        if (!(inb(0x64) & 0x02)) break;
    }
    outb(0x64, 0xFE);
    /* Fallback: Fast A20/Reset port 0x92 bit 0 */
    for (volatile int i = 0; i < 1000000; i++) {}
    outb(0x92, (uint8_t)(inb(0x92) | 0x01));
    /* Halt if reset didn't fire */
    for (;;) {
        __asm__ volatile("hlt");
    }
}

static void halt_spin(void) {
    for (;;) {
        __asm__ volatile("cli; hlt");
    }
}

void kmain(uint32_t magic, const mb_info_t *mbi) {
    console_init();
    puts_both("=== VAIO TM5800 ZERO-FLASH WARM-RESET LOADER ===\n");

    int mode = DEFAULT_MODE; /* 0=probe, 1=vliw-hello, 2=rv32 */
    if (magic == 0x2BADB002U && mbi && (mbi->flags & 4U) && mbi->cmdline) {
        const char *cmd = (const char *)(uintptr_t)mbi->cmdline;
        puts_both("cmdline: "); puts_both(cmd); putc_both('\n');
        if (str_contains(cmd, "mode=probe")) mode = 0;
        else if (str_contains(cmd, "mode=vliw-hello")) mode = 1;
        else if (str_contains(cmd, "mode=rv32")) mode = 2;
    }
    puts_both("mode: ");
    puts_both(mode == 0 ? "probe (read-only)\n" : mode == 1 ? "vliw-hello\n" : "rv32-boot\n");

    /* 1. Verify Transmeta Crusoe TM5800 northbridge (00:00.0 = 1279:0395) */
    uint32_t vid_did = pci_read32(0, 0, 0, 0x00);
    puts_both("PCI 00:00.0 VID:DID = "); put_hex32(vid_did); putc_both('\n');
    if ((vid_did & 0xFFFFU) != 0x1279U) {
        puts_both("ABORT: Not a Transmeta northbridge (expected vendor 0x1279)!\n");
        halt_spin();
    }

    uint16_t orig_4a = pci_read16(0, 0, 0, 0x4A);
    uint16_t orig_4c = pci_read16(0, 0, 0, 0x4C);
    uint32_t orig_tom = ((uint32_t)orig_4a) << 16;
    puts_both("Before shrink: 0x4A(TOM)="); put_hex16(orig_4a);
    puts_both(" ("); put_hex32(orig_tom);
    puts_both(")  0x4C(CMS_SZ)="); put_hex16(orig_4c); putc_both('\n');

    /* Sample pre-shrink read (expect 0xFFFFFFFF while hidden) */
    uint32_t pre0 = *(volatile const uint32_t *)(uintptr_t)(orig_tom + 0x000400U);
    uint32_t pre1 = *(volatile const uint32_t *)(uintptr_t)(orig_tom + 0x100400U);
    puts_both("Pre-shrink:  [TOM+0x400]="); put_hex32(pre0);
    puts_both("  [TOM+0x100400]="); put_hex32(pre1); putc_both('\n');

    /* 2. Shrink reservation 00:00.0:0x4c -> 0x0080 (8 MiB) */
    pci_write16(0, 0, 0, 0x4C, 0x0080);
    uint16_t new_4a = pci_read16(0, 0, 0, 0x4A);
    uint16_t new_4c = pci_read16(0, 0, 0, 0x4C);
    uint32_t new_tom = ((uint32_t)new_4a) << 16;
    puts_both("After shrink:  0x4A(TOM)="); put_hex16(new_4a);
    puts_both(" ("); put_hex32(new_tom);
    puts_both(")  0x4C(CMS_SZ)="); put_hex16(new_4c); putc_both('\n');

    if (new_tom <= orig_tom) {
        puts_both("ABORT: TOM did not expand after shrinking 0x4C! Restoring 0x4C.\n");
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        halt_spin();
    }

    /* 3. Auto-detect CMS_BASE (check orig_tom and orig_tom + 0x100000) */
    uint32_t cms_base = 0;
    if (check_cms_base(orig_tom)) {
        cms_base = orig_tom;
    } else if (orig_tom + 0x00200000U <= new_tom && check_cms_base(orig_tom + 0x00100000U)) {
        cms_base = orig_tom + 0x00100000U;
    } else {
        /* Scan every 64 KiB in exposed band for "TransmetaCPU" just in case */
        puts_both("CMS signature not at +0 or +1MiB; scanning band...\n");
        for (uint32_t cand = orig_tom; cand + 0x190000U <= new_tom; cand += 0x10000U) {
            volatile const uint32_t *id = (volatile const uint32_t *)(uintptr_t)(cand + 0x00183B58U);
            if (id[0] == 0x6E617254U && id[1] == 0x74656D73U) {
                cms_base = cand;
                break;
            }
        }
    }

    if (cms_base == 0) {
        puts_both("CMS_BASE NOT FOUND! Restoring 0x4C and halting safely.\n");
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        halt_spin();
    }

    puts_both("FOUND CMS_BASE = "); put_hex32(cms_base); putc_both('\n');
    volatile uint32_t *desc = (volatile uint32_t *)(uintptr_t)(cms_base + 0x00000400U);
    volatile uint32_t *pad  = (volatile uint32_t *)(uintptr_t)(cms_base + 0x00057070U);
    puts_both("CMS[0x000400]: ");
    for (int i = 0; i < 6; i++) { put_hex32(desc[i]); putc_both(' '); }
    putc_both('\n');
    puts_both("CMS[0x057070]: ");
    for (int i = 0; i < 4; i++) { put_hex32(pad[i]); putc_both(' '); }
    putc_both('\n');

    if (mode == 0) {
        /* Read-only probe: restore 0x4c and stop cleanly */
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        uint16_t rest_4a = pci_read16(0, 0, 0, 0x4A);
        uint16_t rest_4c = pci_read16(0, 0, 0, 0x4C);
        puts_both("Restored: 0x4A="); put_hex16(rest_4a);
        puts_both(" 0x4C="); put_hex16(rest_4c); putc_both('\n');
        puts_both("PROBE OK! Zero bytes written. Halting.\n");
        halt_spin();
    }

    if (mode == 1) {
        /* Plant native TM5800 VLIW hello at CMS 0x057070 + one-shot descriptor at 0x000400 */
        puts_both("Planting vliw-hello ("); put_hex32(VLIW_HELLO_LEN);
        puts_both(" bytes) at CMS 0x057070...\n");
        memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + 0x00057070U),
                     vliw_hello_bin, VLIW_HELLO_LEN);
        desc[0] = 0xCE4907EDU;
        desc[1] = 0x4F3ECA44U;
        desc[2] = 0x6D446F31U;
        desc[3] = 0x12EB5B6DU;
        desc[4] = 0x00000007U; /* bit 0 = erase magic on warm reset (one-shot!) */
        desc[5] = 0x00057070U;
        puts_both("Descriptor planted (flags=7 one-shot). Triggering warm reset!\n");
        trigger_warm_reset();
    }

    /* Mode 2: Full RV32 boot (Stage-2 Native TM5800 VLIW RV32GC+Sv32 CMS) */
    if (RV32_KERNEL_LEN == 0 || STAGE2_CMS_LEN == 0) {
        puts_both("ABORT: rv32 mode requested but no RV32 payload embedded!\n");
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        halt_spin();
    }

    /* Copy RV32 kernel + BSS + initrd/bundle + FDT into low DRAM (survives warm reset) */
    puts_both("Loading RV32 kernel -> "); put_hex32(RV32_KERNEL_GUEST_PA);
    puts_both(" ("); put_hex32(RV32_KERNEL_LEN); puts_both(" B)\n");
    memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_KERNEL_GUEST_PA,
                 rv32_kernel_bin, RV32_KERNEL_LEN);
    if (RV32_KERNEL_BSS_LEN) {
        memset_zero((volatile uint8_t *)(uintptr_t)(RV32_KERNEL_GUEST_PA + RV32_KERNEL_LEN),
                    RV32_KERNEL_BSS_LEN);
    }
    if (RV32_INITRD_LEN) {
        puts_both("Loading RV32 initrd -> "); put_hex32(RV32_INITRD_GUEST_PA);
        puts_both(" ("); put_hex32(RV32_INITRD_LEN); puts_both(" B)\n");
        memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_INITRD_GUEST_PA,
                     rv32_initrd_bin, RV32_INITRD_LEN);
    }
    puts_both("Loading RV32 FDT    -> "); put_hex32(RV32_FDT_GUEST_PA);
    puts_both(" ("); put_hex32(RV32_FDT_LEN); puts_both(" B)\n");
    memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_FDT_GUEST_PA,
                 rv32_fdt_bin, RV32_FDT_LEN);

    /* Ensure CMS_BASE + 0x00400000 + STAGE2_CMS_LEN fits inside exposed band */
    if (cms_base + 0x00400000U + STAGE2_CMS_LEN > new_tom) {
        puts_both("ABORT: Stage-2 CMS exceeds exposed band!\n");
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        halt_spin();
    }

    /* Plant Stage-2 RV32 CMS at CMS 0x00400000 and entry shim at CMS 0x057070 */
    puts_both("Planting Stage-2 RV32 CMS ("); put_hex32(STAGE2_CMS_LEN);
    puts_both(" B) at CMS 0x00400000...\n");
    memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + 0x00400000U),
                 stage2_cms_bin, STAGE2_CMS_LEN);
    memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + 0x00057070U),
                 rv32_entry_shim_bin, RV32_ENTRY_SHIM_LEN);

    /* One-shot resume descriptor at CMS 0x000400 -> trampoline jumps to 0x057070 -> 0x00400000 */
    desc[0] = 0xCE4907EDU;
    desc[1] = 0x4F3ECA44U;
    desc[2] = 0x6D446F31U;
    desc[3] = 0x12EB5B6DU;
    desc[4] = 0x00000007U;
    desc[5] = 0x00400000U;

    puts_both("Ready! Clearing screen and warm-resetting into native TM5800 RV32 CMS...\n");
    for (uint32_t i = 0; i < 80 * 25; i++) {
        VGA[i] = 0x0720;
    }
    trigger_warm_reset();
}

/* Minimal 32-bit Multiboot1 entry stub (_start) with 16 KiB stack */
__attribute__((aligned(16)))
static uint8_t boot_stack[16384];

__attribute__((naked, section(".text.entry")))
void _start(void) {
    __asm__ volatile(
        "cli\n"
        "movl %0, %%esp\n"
        "pushl %%ebx\n"
        "pushl %%eax\n"
        "call kmain\n"
        "1: hlt\n"
        "jmp 1b\n"
        :
        : "i"(boot_stack + sizeof(boot_stack))
    );
}
