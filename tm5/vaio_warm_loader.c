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
static inline void cpuid(uint32_t leaf, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    __asm__ volatile("cpuid" : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d) : "a"(leaf), "c"(0));
}
static inline void rdmsr(uint32_t msr, uint32_t *lo, uint32_t *hi) {
    __asm__ volatile("rdmsr" : "=a"(*lo), "=d"(*hi) : "c"(msr));
}
static inline void wrmsr(uint32_t msr, uint32_t lo, uint32_t hi) {
    __asm__ volatile("wrmsr" : : "c"(msr), "a"(lo), "d"(hi) : "memory");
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
        VGA[i] = 0x1720;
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
            VGA[vga_pos + i] = 0x1720;
        }
        return;
    }
    VGA[vga_pos] = (uint16_t)(0x1700U | (uint8_t)c);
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

static void arm_ali_m7101_watchdog(uint8_t val_low) {
    for (uint8_t dev = 0; dev < 32; dev++) {
        for (uint8_t fn = 0; fn < 8; fn++) {
            if (pci_read32(0, dev, fn, 0x00) == 0x710110B9U) {
                uint32_t cc = pci_read32(0, dev, fn, 0xCC);
                uint32_t nw = (cc & ~0x020000FFU) | 0x02000000U | (uint32_t)val_low;
                uint32_t addr = 0x80000000U | ((uint32_t)dev << 11) | ((uint32_t)fn << 8) | 0xCCU;
                puts_both("  Arming ALi M7101 watchdog dev="); put_hex16(dev);
                puts_both(" regCC="); put_hex32(nw); putc_both('\n');
                outl(0xCF8, addr);
                outl(0xCFC, nw);
                return;
            }
        }
    }
    puts_both("  WARNING: ALi M7101 (10b9:7101) not found on PCI bus 0!\n");
}

static void trigger_warm_reset(void) {
    __asm__ volatile("cli");
    wbinvd();
    /* Go straight to the proven ALi M7101 (10b9:7101) 2-second hardware CPURST# watchdog.
     * Do NOT touch 0x64 (hangs VAIO EC), 0x92 (INIT# bypasses Bank-0 ROM), or unproven 0xCF9. */
    arm_ali_m7101_watchdog(0x42U); /* 2-second hardware CPURST# */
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
        else if (str_contains(cmd, "mode=rv32-wrmsr")) mode = 6;
        else if (str_contains(cmd, "mode=rv32")) mode = 2;
        else if (str_contains(cmd, "mode=diag")) mode = 3;
        else if (str_contains(cmd, "mode=readback")) mode = 4;
        else if (str_contains(cmd, "mode=stage1-install")) mode = 5;
    }
    puts_both("mode: ");
    puts_both(mode == 0 ? "probe (read-only)\n"
            : mode == 1 ? "vliw-hello\n"
            : mode == 3 ? "diag\n"
            : mode == 4 ? "readback\n"
            : mode == 5 ? "stage1-install\n"
            : mode == 6 ? "rv32-wrmsr\n"
            : "rv32-boot\n");

    /* 1. Verify Transmeta Crusoe TM5800 northbridge (00:00.0 = 1279:0395) */
    uint32_t vid_did = pci_read32(0, 0, 0, 0x00);
    puts_both("PCI 00:00.0 VID:DID = "); put_hex32(vid_did); putc_both('\n');
    if ((vid_did & 0xFFFFU) != 0x1279U) {
        puts_both("ABORT: Not a Transmeta northbridge (expected vendor 0x1279)!\n");
        halt_spin();
    }

    /* Dedicated Pass 2 readback / Stage-1 WRMSR RV32 launch MUST run BEFORE any 0x4C resize! */
    if (mode == 4 || mode == 6) {
        static const char expected_info[64] = "20020207 23:55 ZERO-FLASH fib(20) = 6765!";
        static const char expected_s1[64]   = "20020207 23:55 ZERO-FLASH STAGE1 RV32!";
        uint32_t a, b, c, d;
        char tm_vendor[13];
        cpuid(0x80860000U, &a, &b, &c, &d);
        *(uint32_t *)(tm_vendor + 0) = b;
        *(uint32_t *)(tm_vendor + 4) = d;
        *(uint32_t *)(tm_vendor + 8) = c;
        tm_vendor[12] = '\0';

        char tm_raw[64];
        for (uint32_t i = 0; i < 4; i++) {
            cpuid(0x80860003U + i, &a, &b, &c, &d);
            *(uint32_t *)(tm_raw + i * 16 + 0) = a;
            *(uint32_t *)(tm_raw + i * 16 + 4) = b;
            *(uint32_t *)(tm_raw + i * 16 + 8) = c;
            *(uint32_t *)(tm_raw + i * 16 + 12) = d;
        }
        /* Strict full 64-byte match (including trailing zero-padding!) */
        int exact_match = 1;
        int exact_s1 = 1;
        for (int i = 0; i < 64; i++) {
            if (tm_raw[i] != expected_info[i]) exact_match = 0;
            if (tm_raw[i] != expected_s1[i]) exact_s1 = 0;
        }

        if (mode == 6 || (exact_s1 && RV32_KERNEL_LEN > 0 && STAGE2_PKG_LEN > 0)) {
            uint32_t s1_lo = 0, s1_hi = 0;
            rdmsr(0x8086C0DEU, &s1_lo, &s1_hi);
            puts_both("=== STAGE-1 ZERO-FLASH RV32 LAUNCHER (ZERO 0x4C TOUCH) ===\n");
            puts_both("  CPUID match Stage-1 : "); puts_both(exact_s1 ? "YES\n" : "NO\n");
            puts_both("  RDMSR 0x8086C0DE    : EAX="); put_hex32(s1_lo);
            puts_both(" EDX="); put_hex32(s1_hi); putc_both('\n');
            if (s1_lo != 0x31304D43U || s1_hi != 0x00010001U) {
                puts_both("  ABORT: Stage-1 RDMSR magic (CM01 / 0x00010001) not active!\n");
                puts_both("  Arming 25s watchdog -> clean reboot to Windows XP.\n");
                arm_ali_m7101_watchdog(0x59U);
                halt_spin();
            }
            if (RV32_KERNEL_LEN == 0 || STAGE2_PKG_LEN == 0) {
                puts_both("  Stage-1 LIVE (CM01)! No RV32 payload embedded; holding 25s -> XP.\n");
                arm_ali_m7101_watchdog(0x59U);
                halt_spin();
            }
            puts_both("  STAGE-1 CM01 LIVE! Loading RV32 kernel/initrd/FDT + Stage-2 pkg...\n");
            memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_KERNEL_GUEST_PA,
                         rv32_kernel_bin, RV32_KERNEL_LEN);
            if (RV32_KERNEL_BSS_LEN) {
                memset_zero((volatile uint8_t *)(uintptr_t)(RV32_KERNEL_GUEST_PA + RV32_KERNEL_LEN),
                            RV32_KERNEL_BSS_LEN);
            }
            if (RV32_INITRD_LEN) {
                memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_INITRD_GUEST_PA,
                             rv32_initrd_bin, RV32_INITRD_LEN);
            }
            memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_FDT_GUEST_PA,
                         rv32_fdt_bin, RV32_FDT_LEN);
            /* Copy checksummed Stage-2 descriptor + Stage-2 RV32 CMS to guest PA 0x00020000 */
            memcpy_bytes((volatile uint8_t *)(uintptr_t)0x00020000U,
                         stage2_pkg_bin, STAGE2_PKG_LEN);
            /* Arm 3-minute ALi M7101 safety watchdog (0x83 = 3 minutes) -> guaranteed return to XP! */
            arm_ali_m7101_watchdog(0x83U);
            /* Clear ATI 80x25 VGA text screen to crisp blue for Stage-2 RV32 output */
            for (uint32_t i = 0; i < 80 * 25; i++) VGA[i] = 0x1720;
            __asm__ volatile("cli");
            wbinvd();
            /* Fire WRMSR 0x8086C0DF (takeover into Stage-2 Native TM5800 RV32GC+Sv32 CMS!) */
            wrmsr(0x8086C0DFU, 0x00020000U, 0U);
            /* Should never return on takeover; if Stage-1 returned an error, show it cleanly */
            vga_pos = 0;
            puts_both("  WRMSR 0x8086C0DF returned unexpectedly! Waiting for watchdog -> XP.\n");
            halt_spin();
        }

        char tm_disp[65];
        for (int i = 0; i < 64; i++) {
            char ch = tm_raw[i];
            if (ch == '\0') {
                tm_disp[i] = '\0';
                break;
            }
            tm_disp[i] = (ch >= 0x20 && ch < 0x7F) ? ch : '.';
        }
        tm_disp[64] = '\0';

        if (exact_match) {
            outb(0x3C8, 1); outb(0x3C9, 0); outb(0x3C9, 44); outb(0x3C9, 8);   /* Emerald green bg */
            outb(0x3C8, 7); outb(0x3C9, 63); outb(0x3C9, 63); outb(0x3C9, 16); /* Bright yellow fg */
        }
        for (uint32_t i = 0; i < 80 * 25; i++) VGA[i] = 0x1720;
        vga_pos = 80 * 3;
        if (exact_match) {
            puts_both("========================================================================\n");
            puts_both("  *** NATIVE TM5800 VLIW PATCHED CMS 4.3.0#7 LIVE IN RAM ON VAIO!! ***\n");
            puts_both("  ***  ZERO FLASH WRITES - 64-BYTE EXACT CPUID + LIVE fib(20)=6765 ***\n");
            puts_both("========================================================================\n\n");
        } else {
            puts_both("=== PASS 2 CPUID READBACK (exact 64B match NOT seen) ===\n\n");
        }
        puts_both("  CPUID 0x80860000 (TM vendor) : "); puts_both(tm_vendor); putc_both('\n');
        puts_both("  CPUID 0x80860003..06 (64 B)  : "); puts_both(tm_disp); putc_both('\n');
        puts_both("  Exact 64-byte match          : "); puts_both(exact_match ? "YES\n" : "NO\n");
        /* Read ALi M7101 watchdog reg 0xCC BEFORE Pass 2 re-arms it (proves Bank-0 P1 WDT!). */
        uint32_t pre_wdt = pci_read32(0, 0x11, 0, 0xCC);
        puts_both("  Pre-WDT regCC (00:11.0:CC)   : "); put_hex32(pre_wdt); putc_both('\n');
        /* Temporarily shrink 0x4C (AFTER CPUID!) to read persistent RAM breadcrumbs @ PA 0x07100500. */
        uint16_t rb_4a = pci_read16(0, 0, 0, 0x4A);
        uint16_t rb_4c = pci_read16(0, 0, 0, 0x4C);
        uint32_t rb_base = (((uint32_t)rb_4a) << 16) + 0x00100000U;
        pci_write16(0, 0, 0, 0x4C, 0x0080);
        volatile const uint32_t *bread = (volatile const uint32_t *)(uintptr_t)(rb_base + 0x00000500U);
        uint32_t d0 = *(volatile const uint32_t *)(uintptr_t)(rb_base + 0x00000400U);
        uint32_t bv[6];
        for (int i = 0; i < 6; i++) bv[i] = bread[i];
        pci_write16(0, 0, 0, 0x4C, rb_4c);
        puts_both("  rb_base="); put_hex32(rb_base); puts_both(" desc[0]="); put_hex32(d0); putc_both('\n');
        puts_both("  BREAD[0..2] : ");
        put_hex32(bv[0]); putc_both(' '); put_hex32(bv[1]); putc_both(' '); put_hex32(bv[2]); putc_both('\n');
        puts_both("  BREAD[3..5] : ");
        put_hex32(bv[3]); putc_both(' '); put_hex32(bv[4]); putc_both(' '); put_hex32(bv[5]); putc_both('\n');
        puts_both("\n  Arming 30s ALi M7101 watchdog -> automatic reboot into Windows XP!\n");
        /* Explicitly arm 30-second hardware watchdog (0x5E = seconds mode, 30s) so Pass 2
         * ALWAYS reboots cleanly to XP even if booted standalone without GRUB's watchdog. */
        arm_ali_m7101_watchdog(0x5EU);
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
        /* Full 8 MiB band diagnostic: per-MiB non-zero stats + byte-exact scans */
        puts_both("CMS sig not at +0/+1MiB; full band scan (");
        put_hex32(orig_tom); puts_both(".."); put_hex32(new_tom); puts_both("):\n");
        for (uint32_t mb = orig_tom; mb < new_tom; mb += 0x00100000U) {
            volatile const uint32_t *p = (volatile const uint32_t *)(uintptr_t)mb;
            uint32_t nz = 0, ff = 0, first_off = 0xFFFFFFFFU, first_v = 0, second_v = 0;
            for (uint32_t i = 0; i < (0x00100000U / 4U); i++) {
                uint32_t v = p[i];
                if (v != 0U) {
                    if (v == 0xFFFFFFFFU) ff++;
                    if (nz == 0) {
                        first_off = i * 4U;
                        first_v = v;
                        second_v = (i + 1 < (0x00100000U / 4U)) ? p[i + 1] : 0;
                    }
                    nz++;
                }
            }
            puts_both("  "); put_hex32(mb);
            puts_both(" nz="); put_hex32(nz);
            puts_both(" ff="); put_hex32(ff);
            if (nz) {
                puts_both(" @+"); put_hex32(first_off);
                puts_both("="); put_hex32(first_v);
                putc_both(' '); put_hex32(second_v);
            }
            putc_both('\n');
        }
        /* Scan every 4 bytes for "TransmetaCPU", "4.3.0", or CMS 0x8e000 header */
        for (uint32_t a = orig_tom; a + 16U <= new_tom; a += 4U) {
            volatile const uint32_t *q = (volatile const uint32_t *)(uintptr_t)a;
            if (q[0] == 0x6E617254U && q[1] == 0x74656D73U) {
                puts_both("  HIT TransmetaCPU @ "); put_hex32(a); putc_both('\n');
                if (a >= orig_tom + 0x00183B58U) cms_base = a - 0x00183B58U;
                break;
            }
            if (q[0] == 0x14B00000U && q[1] == 0x14B00000U && q[2] == 0x13B9BF0DU) {
                puts_both("  HIT CMS_HDR @ "); put_hex32(a); putc_both('\n');
                if (a >= orig_tom + 0x0008E000U) cms_base = a - 0x0008E000U;
                break;
            }
        }
        /* Print key probe offsets and safe R/W echo test on +0x420 & +0x100420 */
        volatile uint32_t *p0 = (volatile uint32_t *)(uintptr_t)(orig_tom + 0x00050000U);
        volatile uint32_t *p1 = (volatile uint32_t *)(uintptr_t)(orig_tom + 0x00150000U);
        puts_both("  [+0x050000]="); put_hex32(p0[0]); putc_both(' '); put_hex32(p0[1]);
        puts_both("  [+0x150000]="); put_hex32(p1[0]); putc_both(' '); put_hex32(p1[1]);
        putc_both('\n');
        volatile uint32_t *t0 = (volatile uint32_t *)(uintptr_t)(orig_tom + 0x00000420U);
        volatile uint32_t *t1 = (volatile uint32_t *)(uintptr_t)(orig_tom + 0x00100420U);
        uint32_t s0 = *t0; *t0 = 0x5A3CC3A5U; wbinvd(); uint32_t r0 = *t0; *t0 = s0; wbinvd();
        uint32_t s1 = *t1; *t1 = 0xA5C33C5AU; wbinvd(); uint32_t r1 = *t1; *t1 = s1; wbinvd();
        puts_both("  RW test: [+0x420]="); put_hex32(r0);
        puts_both(" [+0x100420]="); put_hex32(r1); putc_both('\n');
    }

    if (cms_base == 0) {
        /* On real TM5800 hardware (HP t5710, SG210, Sony VAIO PCG-C1MSX):
         *   [orig_tom .. orig_tom+1MiB)  = orphaned 1 MiB SMRAM carve-out
         *   [orig_tom+1MiB .. new_tom)   = lower #p95 CMS RAM (0x000000..0x6FFFFF)
         * The active CMS code sits above new_tom while lower #p95 is zeroed, so
         * #p95 0x00000000 is at orig_tom + 0x00100000 (verified by R/W test). */
        if (orig_tom + 0x00200000U <= new_tom) {
            cms_base = orig_tom + 0x00100000U;
            puts_both("Using TM5800 #p95 base = orig_tom + 1 MiB = ");
            put_hex32(cms_base); putc_both('\n');
        } else {
            puts_both("CMS_BASE NOT FOUND! Restoring 0x4C and halting safely.\n");
            pci_write16(0, 0, 0, 0x4C, orig_4c);
            halt_spin();
        }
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

    if (mode == 3) {
        /* Self-contained diagnostic (ZERO descriptor planted):
         * 1) Does [0x07100400] survive 0x4C restore -> re-shrink?
         * 2) Does VGA DAC 0x3C8/0x3C9 flip the blue box green?
         * 3) Which reset method actually resets the VAIO (0x64, 0xCF9, or triple-fault)? */
        uint32_t old400 = desc[0];
        desc[0] = 0x5A3CC3A5U;
        wbinvd();
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        pci_write16(0, 0, 0, 0x4C, 0x0080);
        uint32_t after_restore = desc[0];
        desc[0] = old400;
        wbinvd();
        pci_write16(0, 0, 0, 0x4C, orig_4c);
        puts_both("DIAG 1) [0x07100400] after 0x4C restore+reshrink = ");
        put_hex32(after_restore); putc_both('\n');

        /* Test VGA DAC palette 1 -> emerald green */
        outb(0x3C8, 1); outb(0x3C9, 0); outb(0x3C9, 48); outb(0x3C9, 8);
        puts_both("DIAG 2) VGA DAC palette 1 set to green (0,48,8)!\n");

        /* Delay ~5s so C922 catches DIAG 1+2 before reset tests */
        puts_both("DIAG 3) Waiting ~5s then testing 0x64 -> 0xCF9 -> triple-fault...\n");
        for (volatile uint32_t i = 0; i < 120000000U; i++) {}

        puts_both("  Trying outb(0x64, 0xFE)...\n");
        __asm__ volatile("cli");
        for (int i = 0; i < 100000; i++) { if (!(inb(0x64) & 0x02)) break; }
        outb(0x64, 0xFE);
        for (volatile uint32_t i = 0; i < 60000000U; i++) {}

        puts_both("  0x64 did not reset! Trying outb(0xCF9, 0x02/0x06)...\n");
        outb(0xCF9, 0x02);
        outb(0xCF9, 0x06);
        for (volatile uint32_t i = 0; i < 60000000U; i++) {}

        puts_both("  0xCF9 did not reset! Trying triple-fault (lidt 0; int3)...\n");
        struct { uint16_t lim; uint32_t base; } __attribute__((packed)) zidt = {0, 0};
        __asm__ volatile("lidt %0; int3" : : "m"(zidt));
        puts_both("  ALL RESETS FAILED!\n");
        halt_spin();
    }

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

    if (mode == 1 || mode == 5) {
        int is_stage1 = (mode == 5);
        const uint8_t *p1_src = is_stage1 ? stage1_install_p1_bin : vliw_hello_p1_bin;
        uint32_t p1_len       = is_stage1 ? STAGE1_INSTALL_P1_LEN : VLIW_HELLO_P1_LEN;
        const uint8_t *hi_src = is_stage1 ? stage1_install_hi_bin : vliw_hello_hi_bin;
        uint32_t hi_len       = is_stage1 ? STAGE1_INSTALL_HI_LEN : VLIW_HELLO_HI_LEN;

        /* Clear rows 0..17 to clean blue */
        for (uint32_t i = 0; i < 80 * 18; i++) {
            VGA[i] = 0x1720;
        }
        vga_pos = 18 * 80;
        /* Plant Payload 1 at CMS 0x057070, Payloads 2..5 (+ Stage-1 if mode=5) at untouched high #p95 0x00500400,
         * and one-shot descriptor (flags=1) at CMS 0x000400 */
        puts_both(is_stage1 ? "PASS 1 (STAGE1-INSTALL): Planting P1 (" : "PASS 1: Planting P1 (");
        put_hex32(p1_len);
        puts_both(" B) @ PA "); put_hex32(cms_base + 0x00057070U);
        puts_both(" & HI ("); put_hex32(hi_len);
        puts_both(" B) @ PA "); put_hex32(cms_base + VLIW_HELLO_HI_VA); puts_both("...\n");
        memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + 0x00057070U), p1_src, p1_len);
        memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + VLIW_HELLO_HI_VA), hi_src, hi_len);
        volatile uint32_t *bread_init = (volatile uint32_t *)(uintptr_t)(cms_base + 0x00000500U);
        for (uint32_t i = 0; i < 8; i++) bread_init[i] = 0xA5A50000U + i;
        desc[0] = 0xCE4907EDU;
        desc[1] = 0x4F3ECA44U;
        desc[2] = 0x6D446F31U;
        desc[3] = 0x12EB5B6DU;
        desc[4] = 0x00000001U; /* bit 0 ONLY = erase magic on warm reset (one-shot); bits 1,2=0 so Bank-0 ROM skips #psr reloads! */
        desc[5] = 0x00057070U;
        wbinvd();
        puts_both("Readback desc[0,5]="); put_hex32(desc[0]); putc_both(' '); put_hex32(desc[5]); putc_both('\n');
        puts_both("Descriptor planted (flags=1, 0x4C held shrunk). Triggering CPURST#!\n");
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
    desc[4] = 0x00000001U; /* bit 0 ONLY = one-shot erase magic; bits 1,2=0 to skip #psr reloads! */
    desc[5] = 0x00400000U;
    wbinvd();
    /* DO NOT restore 0x4C! Restoring 0x4C scrubs [0x07100400] back to 0! */

    puts_both("Ready! Clearing screen and warm-resetting into native TM5800 RV32 CMS...\n");
    for (uint32_t i = 0; i < 80 * 25; i++) {
        VGA[i] = 0x1720;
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
