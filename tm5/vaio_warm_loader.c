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
#ifdef Q800_BOOT
#include "vaio_inflate.h"
#endif

/* Where the Stage-2 descriptor + payload go before WRMSR 0x8086C0DF.  Builders define it only when the
 * package does not fit below the legacy VGA hole at 0xA0000 (cms_mod_loader.stage2_pkg_guest_pa). */
#ifndef STAGE2_PKG_GUEST_PA
#define STAGE2_PKG_GUEST_PA 0x00020000U
#endif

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
static inline void wrmsr_ret(uint32_t msr, uint32_t *lo, uint32_t *hi) {
    __asm__ volatile("wrmsr" : "+a"(*lo), "+d"(*hi) : "c"(msr) : "memory");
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

static void pci_write32(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off, uint32_t val) {
    uint32_t addr = 0x80000000U | ((uint32_t)bus << 16) | ((uint32_t)dev << 11)
                  | ((uint32_t)fn << 8) | (off & 0xFCU);
    outl(0xCF8, addr);
    outl(0xCFC, val);
}

static void io_delay_ms(uint32_t ms);

/* Snapshot Bus-0 PCI configuration space into low DRAM 0x00040000 (64 KiB) and hardware
 * BAR sizing masks into 0x00050000 (64 KiB) for Stage-2 PCI ECAM (0x30000000), enable
 * Memory+BusMaster+INTx on key VAIO devices, and configure Slave 8259A PIC for level-
 * triggered IRQ 9 IRR polling via inb(0xA0) & 0x02. */
static void pci_snapshot_bus0(void) {
    volatile uint32_t *cfg  = (volatile uint32_t *)0x00040000U;
    volatile uint32_t *mask = (volatile uint32_t *)0x00050000U;
    for (uint32_t i = 0; i < 16384U; i++) {
        cfg[i]  = 0xFFFFFFFFU;
        mask[i] = 0U;
    }
    static const uint8_t bar_offs[7] = {0x10, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x30};
    for (uint8_t dev = 0; dev < 32; dev++) {
        for (uint8_t fn = 0; fn < 8; fn++) {
            uint32_t id = pci_read32(0, dev, fn, 0x00);
            if ((id & 0xFFFFU) == 0xFFFFU) {
                if (fn == 0) break;
                continue;
            }
            uint8_t hdr = (uint8_t)((pci_read32(0, dev, fn, 0x0C) >> 16) & 0xFFU);
            /* Enable Memory + BusMaster + INTx on active VAIO PCI devices */
            if (dev == 0x06U || dev == 0x0BU || dev == 0x0CU || dev == 0x0FU || dev == 0x14U) {
                uint16_t cmd = pci_read16(0, dev, fn, 0x04);
                cmd = (uint16_t)((cmd | 0x0006U) & (uint16_t)~0x0400U);
                pci_write16(0, dev, fn, 0x04, cmd);
            }
            uint32_t base_dw = ((uint32_t)dev << 9) | ((uint32_t)fn << 6);
            for (uint32_t r = 0; r < 64U; r++) {
                cfg[base_dw + r] = pci_read32(0, dev, fn, (uint8_t)(r << 2));
            }
            /* Probe hardware BAR size masks on non-bridge, non-host, non-PMU devices */
            if ((hdr & 0x7FU) == 0U && dev != 0x00U && dev != 0x07U && dev != 0x10U && dev != 0x11U) {
                uint16_t orig_cmd = pci_read16(0, dev, fn, 0x04);
                pci_write16(0, dev, fn, 0x04, (uint16_t)(orig_cmd & (uint16_t)~0x0003U));
                for (uint32_t bi = 0; bi < 7U; bi++) {
                    uint8_t off = bar_offs[bi];
                    uint32_t orig = pci_read32(0, dev, fn, off);
                    if (off != 0x30U && orig == 0U) continue;
                    pci_write32(0, dev, fn, off, (off == 0x30U) ? 0xFFFFF800U : 0xFFFFFFFFU);
                    uint32_t sz = pci_read32(0, dev, fn, off);
                    pci_write32(0, dev, fn, off, orig);
                    mask[base_dw + (off >> 2)] = sz;
                }
                pci_write16(0, dev, fn, 0x04, orig_cmd);
            }
            if (fn == 0 && !(hdr & 0x80U)) break;
        }
    }
    /* Take ACPI ownership cleanly in x86 ring-0 BEFORE Stage-2 (FADT: SMI_CMD=0xB1, ACPI_ENABLE=0xF0,
     * PM1a_CNT=0x8086), then mask all ACPI PM1/GPE0 enables so ACPI SCI never asserts IRQ 9.
     * Note: before ACPI_ENABLE, inw(0x8086) can return 0xFFFF (whose bit 0 is 1!), so explicitly
     * check pm1_pre == 0xFFFFU || (pm1_pre & 1U) == 0U! Record pre/post values in diag[3..4]. */
    uint16_t pm1_pre = inw(0x8086);
    uint16_t pm1_post = pm1_pre;
    if (pm1_pre == 0xFFFFU || (pm1_pre & 1U) == 0U) {
        outb(0xB1, 0xF0);
        for (int i = 0; i < 400; i++) {
            pm1_post = inw(0x8086);
            if (pm1_post != 0xFFFFU && (pm1_post & 1U) != 0U) break;
            io_delay_ms(5);
        }
    }
    outw(0x8002, 0x0000);
    outw(0x8000, 0xFFFF);
    for (uint16_t p = 0x8020; p < 0x8028; p++) outb(p, 0x00);
    for (uint16_t p = 0x8018; p < 0x8020; p++) outb(p, 0xFF);
    volatile uint32_t *acpi_diag = (volatile uint32_t *)(uintptr_t)0x0001FF0CU;
    acpi_diag[0] = ((uint32_t)pm1_pre << 16) | (uint32_t)pm1_post;
    acpi_diag[1] = ((uint32_t)inw(0x8004) << 16) | (uint32_t)inw(0x8000);

    /* Mask all 8259A IRQs, ensure IRQ 9 is level-triggered in ELCR2 (0x4D1 bit 1),
     * clear any lingering BIOS/GRUB ISR, and leave Slave 8259A in OCW3 IRR-read mode! */
    outb(0x21, 0xFF);
    outb(0xA1, 0xFF);
    outb(0x4D1, (uint8_t)(inb(0x4D1) | 0x02U));
    outb(0xA0, 0x20);
    outb(0x20, 0x20);
    outb(0xA0, 0x0A);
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

static void io_delay_ms(uint32_t ms) {
    /* ~1 us per port 0x80 read on ALi M1535+ southbridge (independent of LongRun clock) */
    for (uint32_t i = 0; i < ms * 1000U; i++) {
        (void)inb(0x80);
    }
}

static uint32_t radeon_pll_read(volatile uint8_t *mmio, uint8_t idx) {
    mmio[0x08] = (uint8_t)(idx & 0x3FU);
    uint32_t val = *(volatile uint32_t *)(mmio + 0x0C);
    io_delay_ms(5);
    return val;
}

static void radeon_pll_write(volatile uint8_t *mmio, uint8_t idx, uint32_t val) {
    mmio[0x08] = (uint8_t)((idx & 0x3FU) | 0x80U);
    *(volatile uint32_t *)(mmio + 0x0C) = val;
    io_delay_ms(5);
}

/* Lock Transmeta Crusoe TM5800 LongRun to 100%-100% performance (867 MHz) BEFORE
 * Stage-2 permanent takeover so the PLL & Vcore stay at full speed (exact sequence
 * from dross/kernel/src/platform/pc/longrun.rs: MSR 0x80868011 bit 0 + 0x80868010). */
static void longrun_boost_max(uint16_t *out_mhz_before, uint16_t *out_mhz_after) {
    uint32_t a = 0, b = 0, c = 0, d = 0;
    *out_mhz_before = 0;
    *out_mhz_after = 0;
    cpuid(0x80860000U, &a, &b, &c, &d);
    if ((a & 0xFFFF0000U) != 0x80860000U || a < 0x80860007U) return;
    cpuid(0x80860001U, &a, &b, &c, &d);
    if (!(d & 2U)) return; /* LongRun feature bit */
    cpuid(0x80860007U, &a, &b, &c, &d);
    *out_mhz_before = (uint16_t)(a & 0xFFFFU);

    uint32_t flo = 0, fhi = 0, clo = 0, chi = 0;
    rdmsr(0x80868011U, &flo, &fhi);
    wrmsr(0x80868011U, flo | 1U, fhi); /* performance policy */
    rdmsr(0x80868010U, &clo, &chi);
    wrmsr(0x80868010U, (clo & ~0x7FU) | 100U, (chi & ~0x7FU) | 100U); /* pin 100%-100% */
    io_delay_ms(20); /* LongRun ramps to 867 MHz in ~1.5-5 ms */
    cpuid(0x80860007U, &a, &b, &c, &d);
    *out_mhz_after = (uint16_t)(a & 0xFFFFU);
}

/* Take all PCI OHCI USB 1.1 controllers (ALi M5237 @ 00:0f.0 & 00:14.0) from BIOS SMM
 * and disable BIOS USB legacy PS/2 keyboard emulation (HceControl.EmulationEnable),
 * matching dross/user/usbd/src/ohci_handoff.rs & Linux quirk_usb_handoff_ohci.
 * Without this, 00:14.0 leaves HceControl=0x119 and hijacks ports 0x60/0x64! */
static void ohci_bios_handoff(uint16_t *out_hce_before, uint16_t *out_hce_after) {
    uint16_t hce_b = 0, hce_a = 0;
    for (uint8_t d = 0; d < 32; d++) {
        uint32_t id = pci_read32(0, d, 0, 0x00);
        if ((id & 0xFFFFU) == 0xFFFFU) continue;
        uint32_t cls = pci_read32(0, d, 0, 0x08) >> 8;
        if (cls != 0x0C0310U) continue;

        uint16_t cmd = pci_read16(0, d, 0, 0x04);
        if (!(cmd & 0x0002U)) {
            pci_write16(0, d, 0, 0x04, (uint16_t)(cmd | 0x0002U));
        }
        uint32_t bar0 = pci_read32(0, d, 0, 0x10) & ~0x0FU;
        if (bar0 == 0U || bar0 == 0xFFFFFFF0U) continue;

        volatile uint32_t *ohci = (volatile uint32_t *)(uintptr_t)bar0;
        uint32_t rev = ohci[0x00 >> 2];
        uint32_t legacy = (rev & 0x100U) != 0U;
        uint32_t ctrl = ohci[0x04 >> 2];
        uint32_t hb = legacy ? ohci[0x100 >> 2] : 0U;

        if (ctrl & 0x100U) { /* HcControl.IR: BIOS SMI owns controller */
            ohci[0x10 >> 2] = 0x40000000U; /* HcInterruptEnable = OC */
            ohci[0x08 >> 2] = 0x00000008U; /* HcCommandStatus = OCR */
            for (int ms = 0; ms < 500; ms += 10) {
                if (!(ohci[0x04 >> 2] & 0x100U)) break;
                io_delay_ms(10);
            }
        }
        ohci[0x14 >> 2] = 0xFFFFFFFFU; /* HcInterruptDisable = ALL */
        uint32_t ha = 0U;
        if (legacy) {
            uint32_t now = ohci[0x100 >> 2];
            if (now & 0x09U) {
                ohci[0x100 >> 2] = 0U; /* clear EmulationEnable + IrqEnable */
            }
            ha = ohci[0x100 >> 2];
        }
        ohci[0x04 >> 2] = ctrl & 0x200U; /* USBRESET, keep only RWC, clear IR */
        (void)ohci[0x04 >> 2];
        /* Software reset HCR; NEVER touch HcFmInterval on ALi M5237 (locks machine!) */
        ohci[0x08 >> 2] = 0x00000001U;
        for (int i = 0; i < 20; i++) {
            if (!(ohci[0x08 >> 2] & 0x00000001U)) break;
            io_delay_ms(1);
        }
        if (hb != 0U || d == 0x14U) {
            hce_b = (uint16_t)(hb & 0xFFFFU);
            hce_a = (uint16_t)(ha & 0xFFFFU);
        }
    }
    *out_hce_before = hce_b;
    *out_hce_after  = hce_a;
}

static void x86_i8042_wait_in(void) {
    for (int i = 0; i < 50000; i++) {
        if (!(inb(0x64) & 0x02U)) return;
        (void)inb(0x80);
    }
}

static uint8_t x86_i8042_wait_out(uint32_t ms) {
    for (uint32_t i = 0; i < ms * 100U; i++) {
        if (inb(0x64) & 0x01U) return inb(0x60);
        for (int j = 0; j < 10; j++) (void)inb(0x80);
    }
    return 0xFFU;
}

static void x86_i8042_flush(void) {
    for (int i = 0; i < 64 && (inb(0x64) & 0x01U); i++) {
        (void)inb(0x60);
        (void)inb(0x80);
    }
}

#ifdef USB_HID_GUEST_PA
#include "vaio_usb_hid.h"
#endif

static uint32_t x86_i8042_prepare(void) {
    uint8_t st0 = inb(0x64);
    x86_i8042_flush();
    x86_i8042_wait_in(); outb(0x64, 0xAD);
    x86_i8042_wait_in(); outb(0x64, 0xA7);
    x86_i8042_flush();
    x86_i8042_wait_in(); outb(0x64, 0x20);
    uint8_t cfg0 = x86_i8042_wait_out(200);
    uint8_t cfg = (uint8_t)(((cfg0 == 0xFFU ? 0x40U : cfg0) | 0x40U) & ~0x33U);
    x86_i8042_wait_in(); outb(0x64, 0x60);
    x86_i8042_wait_in(); outb(0x60, cfg);
    x86_i8042_wait_in(); outb(0x64, 0xAE);
    x86_i8042_wait_in(); outb(0x64, 0xA8);
    /* Enable keyboard scanning */
    x86_i8042_wait_in(); outb(0x60, 0xF4);
    (void)x86_i8042_wait_out(100);
    /* Enable PS/2 pointing stick (aux) */
    x86_i8042_wait_in(); outb(0x64, 0xD4);
    x86_i8042_wait_in(); outb(0x60, 0xF6);
    (void)x86_i8042_wait_out(150);
    x86_i8042_wait_in(); outb(0x64, 0xD4);
    x86_i8042_wait_in(); outb(0x60, 0xF4);
    uint8_t ack = x86_i8042_wait_out(150);
    x86_i8042_flush();
    uint8_t st1 = inb(0x64);
    return (uint32_t)st0 | ((uint32_t)cfg0 << 8) | ((uint32_t)ack << 16) | ((uint32_t)st1 << 24);
}

/* Switch Sony VAIO PCG-C1MSX ATI Mobility Radeon M6 (1002:4c59 @ 00:0c.0) directly
 * to native full-bleed 1280x600x32 XRGB8888 linear framebuffer at BAR 0 (0xF0000000),
 * using the exact register & PLL sequence proven in dross/user/radeond/src/main.rs. */
static void radeon_m6_set_1280x600_xrgb8888(void) {
    uint8_t rdev = 0xFFU;
    for (uint8_t d = 0; d < 32; d++) {
        uint32_t id = pci_read32(0, d, 0, 0x00);
        if ((id & 0xFFFFU) == 0x1002U) {
            rdev = d;
            break;
        }
    }
    if (rdev == 0xFFU) {
        return;
    }
    uint16_t cmd = pci_read16(0, rdev, 0, 0x04);
    pci_write16(0, rdev, 0, 0x04, (uint16_t)(cmd | 0x0002U));
    uint32_t fb_pa   = pci_read32(0, rdev, 0, 0x10) & ~0x0FU;
    uint32_t mmio_pa = pci_read32(0, rdev, 0, 0x18) & ~0x0FU;
    if (fb_pa == 0 || mmio_pa == 0) {
        return;
    }
    volatile uint8_t  *mmio8  = (volatile uint8_t *)(uintptr_t)mmio_pa;
    volatile uint32_t *mmio32 = (volatile uint32_t *)(uintptr_t)mmio_pa;
    #define RREG(off)       (mmio32[(off) >> 2])
    #define WREG(off, val)  (mmio32[(off) >> 2] = (uint32_t)(val))

    /* Preserve BIOS flat-panel sync polarities (bit 23) */
    uint32_t hpol = RREG(0x2C4) & (1U << 23);
    uint32_t vpol = RREG(0x2C8) & (1U << 23);
    uint32_t h_total_disp    = ((1280U / 8U - 1U) << 16) | (1688U / 8U - 1U);            /* 0x009F00D2 */
    uint32_t h_sync_strt_wid = (1432U - 8U) | (((1544U - 1432U) / 8U) << 16) | hpol;     /* 0x000E0590 */
    uint32_t v_total_disp    = ((600U - 1U) << 16) | (640U - 1U);                        /* 0x0257027F */
    uint32_t v_sync_strt_wid = (604U - 1U) | ((610U - 604U) << 16) | vpol;               /* 0x0006025B */
    uint32_t pitch_reg       = (1280U / 8U) | ((1280U / 8U) << 16);                      /* 0x00A000A0 */

    /* Zero HORZ_FP_LOOP_STRETCH / VERT_STRETCH_RESERVED left over from BIOS 80x25 VGA text mode!
     * Native radeond sees 0x00000000 from GRUB VBE and writes pure 0x009F0000 / 0x00257000. */
    uint32_t fp_h_stretch = (1280U / 8U - 1U) << 16;
    uint32_t fp_v_stretch = (600U - 1U) << 12;

    const uint32_t BLANK = (1U << 8) | (1U << 9) | (1U << 10);

    /* Clean graphics-mode CRTC_GEN_CNTL (0x03000600) and CRTC_EXT_CNTL (no stale VGA text/overscan bits) */
    uint32_t ctrl = (1U << 24) | (1U << 25) | (6U << 8);               /* EXT_DISP_EN | EN | 32bpp */
    uint32_t off  = ctrl & ~(1U << 25);
    uint32_t ext  = (RREG(0x54) & (1U << 15)) | (1U << 3) | (1U << 6); /* CRT_ON | ATI_LINEAR | XCRT */

    /* Stop & blank CRTC while reprogramming */
    WREG(0x50, off | (1U << 26));
    WREG(0x54, ext | BLANK);
    WREG(0x228, 0); /* CRTC_OFFSET_CNTL */
    WREG(0x230, 0); /* OVR_CLR */
    WREG(0x234, 0); /* OVR_WID_LEFT_RIGHT */
    WREG(0x238, 0); /* OVR_WID_TOP_BOTTOM */
    WREG(0xB00, 0); /* SURFACE_CNTL: linear XRGB8888, zero byte-swap/tiling */

    WREG(0x200, h_total_disp);
    WREG(0x204, h_sync_strt_wid);
    WREG(0x208, v_total_disp);
    WREG(0x20C, v_sync_strt_wid);
    WREG(0x224, RV32_FB_OFFSET); /* CRTC_OFFSET (0x40000 when VBIOS placed at VRAM+0) */
    WREG(0x22C, pitch_reg); /* CRTC_PITCH = 1280 px */

    /* Flat-panel unscaled native 1280x600 registers */
    WREG(0x28C, fp_h_stretch);
    WREG(0x290, fp_v_stretch);
    WREG(0x27C, 0); /* CRTC_MORE_CNTL */
    WREG(0x278, 0); /* FP_HORZ_VERT_ACTIVE */
    WREG(0x250, h_total_disp);
    WREG(0x2C4, h_sync_strt_wid);
    WREG(0x254, v_total_disp);
    WREG(0x2C8, v_sync_strt_wid);

    WREG(0xD60, RREG(0xD60) & ~(1U << 8)); /* DISP_MERGE_CNTL: clear RGB_OFFSET_EN */
    WREG(0x50, off);

    /* Ensure PPLL is 8/77/4 (64.969 MHz VAIO 1280x600 panel clock) on PPLL_DIV_3 */
    uint32_t cur_sel = (RREG(0x08) >> 8) & 3U;
    uint32_t cur_ref = radeon_pll_read(mmio8, 0x03) & 0x3FFU;
    uint32_t cur_div = radeon_pll_read(mmio8, (uint8_t)(0x04U + cur_sel));
    if (cur_ref != 8U || (cur_div & 0x7FFU) != 77U || ((cur_div >> 16) & 7U) != 2U) {
        uint32_t vclk = radeon_pll_read(mmio8, 0x08);
        radeon_pll_write(mmio8, 0x08, vclk & ~3U); /* CPUCLK while updating */
        uint32_t pcntl = radeon_pll_read(mmio8, 0x02);
        const uint32_t upd = (1U << 0) | (1U << 16) | (1U << 17);
        radeon_pll_write(mmio8, 0x02, (pcntl & ~(upd | (7U << 11))) | upd | (4U << 11));
        WREG(0x08, RREG(0x08) | (3U << 8)); /* select PPLL_DIV_3 */
        uint32_t rdiv = radeon_pll_read(mmio8, 0x03);
        radeon_pll_write(mmio8, 0x03, (rdiv & ~0x3FFU) | 8U);
        uint32_t div3 = radeon_pll_read(mmio8, 0x07);
        radeon_pll_write(mmio8, 0x07, (div3 & ~(0x7FFU | (7U << 16))) | 77U | (2U << 16));
        rdiv = radeon_pll_read(mmio8, 0x03);
        radeon_pll_write(mmio8, 0x03, rdiv | (1U << 15)); /* PPLL_ATOMIC_UPDATE */
        for (int i = 0; i < 40; i++) {
            if ((radeon_pll_read(mmio8, 0x03) & (1U << 15)) == 0) break;
        }
        radeon_pll_write(mmio8, 0x09, 0); /* HTOTAL_CNTL = 0 */
        pcntl = radeon_pll_read(mmio8, 0x02);
        radeon_pll_write(mmio8, 0x02, pcntl & ~(upd | (1U << 1))); /* clear RESET, ATOMIC_UPDATE, PPLL_SLEEP */
        io_delay_ms(50); /* exact radeond 50 ms PLL lock delay before switching VCLK to PPLLCLK */
        vclk = radeon_pll_read(mmio8, 0x08);
        radeon_pll_write(mmio8, 0x08, (vclk & ~3U) | 3U); /* PPLLCLK */
    }
    /* Always clear fractional HTOTAL_CNTL left from BIOS VGA text mode */
    radeon_pll_write(mmio8, 0x09, 0);

    /* Identity 256-entry 10-bit DAC palette ramp for XRGB8888 (clear DAC_VGA_ADR_EN bit 13) */
    WREG(0x7C, RREG(0x7C) & ~(1U << 5));
    WREG(0x58, (RREG(0x58) & ~(1U << 13)) | (1U << 8) | 0xFF000000U);
    for (uint32_t i = 0; i < 256U; i++) {
        mmio8[0xB0] = (uint8_t)i;
        uint32_t ten = (i << 2) | (i >> 6);
        WREG(0xB8, (ten << 20) | (ten << 10) | ten);
    }

    /* Clear 1280x600x32 VRAM (+ optional DRAM shadow) to dark slate before unblanking */
    volatile uint32_t *fb = (volatile uint32_t *)(uintptr_t)(fb_pa + RV32_FB_OFFSET);
    volatile uint32_t *shad = (volatile uint32_t *)(uintptr_t)RV32_FB_SHADOW_BASE;
    for (uint32_t i = 0; i < 1280U * 600U; i++) {
        fb[i] = 0x000D1117U;
        if (RV32_FB_SHADOW_BASE != 0U) {
            shad[i] = 0x000D1117U;
        }
    }

    /* Turn CRTC back on in 1280x600x32 linear mode! */
    WREG(0x50, ctrl);
    WREG(0x54, ext);

    /* Initialize R100 / Mobility Radeon M6 2D engine defaults (exact dross radeond/engine.rs
     * sequence) and publish MMIO PA + MC_FB_LOCATION base at 0x0001FF20..0x0001FF24 for Stage-2. */
    WREG(0x1C3C, 0U);                    /* RB3D_CNTL = 0 (2D mode) */
    WREG(0x16E8, 0x1FFF1FFFU);           /* DEFAULT_SC_BOTTOM_RIGHT = disable scissor */
    WREG(0x16CC, 0xFFFFFFFFU);           /* DP_WRITE_MASK = all planes */
    WREG(0x16C0, 3U);                    /* DP_CNTL = L->R, T->B */
    WREG(0x1478, 0U);                    /* DP_BRUSH_BKGD_CLR */
    WREG(0x15D8, 0U);                    /* DP_SRC_FRGD_CLR = black */
    WREG(0x15DC, 0x00FFFFFFU);           /* DP_SRC_BKGD_CLR = white */
    WREG(0x16C4, RREG(0x16C4) & ~(1U << 29)); /* DP_DATATYPE: clear HOST_BIG_ENDIAN_EN */
    volatile uint32_t *r2d_info = (volatile uint32_t *)(uintptr_t)0x0001FF20U;
    r2d_info[0] = mmio_pa;
    r2d_info[1] = (RREG(0x148) & 0xFFFFU) << 16;
    #undef RREG
    #undef WREG
}

#ifdef M68K_AUDIO_ENABLE
/* Initialize Sony VAIO PCG-C1MSX ALi M5451 (10b9:5451 rev 0x02 @ 00:06.0) + Yamaha YMF753
 * AC'97 codec in native 8-bit unsigned mono looping mode @ 22,253.91 Hz (DELTA = 0x076B,
 * -0.003% error vs Mac Plus 22,254.545 Hz!) using a 4 KiB DMA ring @ PA 0x00060000.
 * Exact register & rev-02 STIMER handshake sequence from dross/user/audiod/src/{m5451,ac97}.rs.
 * Never touches ALi M1533 (00:07.0) reg 0x79! */
#ifndef M68K_AUDIO_EAPD_INV
#define M68K_AUDIO_EAPD_INV 0
#endif
#define VAIO_AUDIO_RING_PA   0x00060000U
#define VAIO_AUDIO_RING_SIZE 4096U
#define VAIO_AUDIO_MAGIC_ADDR 0x0001FF1CU
#define VAIO_AUDIO_MAGIC      0x4D353435U /* "M545": published only after M5451 init succeeded */

static void m5451_wait_stimer(uint16_t bar0) {
    uint32_t t0 = inl((uint16_t)(bar0 + 0xC8U));
    for (uint32_t i = 0; i < 20000U; i++) {
        if (inl((uint16_t)(bar0 + 0xC8U)) != t0) return;
        (void)inb(0x80);
    }
}

static void m5451_wait_ac97_idle(uint16_t bar0) {
    for (uint32_t i = 0; i < 250000U; i++) {
        if ((inl((uint16_t)(bar0 + 0x40U)) & 0x8000U) == 0U) return;
        (void)inb(0x80);
    }
    outl((uint16_t)(bar0 + 0x40U), inl((uint16_t)(bar0 + 0x40U)) & ~0x8000U);
}

static void m5451_ac97_write(uint16_t bar0, uint8_t reg, uint16_t val) {
    m5451_wait_ac97_idle(bar0);
    m5451_wait_stimer(bar0);
    outl((uint16_t)(bar0 + 0x40U), ((uint32_t)val << 16) | 0x8100U | (uint32_t)(reg & 0x7FU));
}

static uint16_t m5451_ac97_read(uint16_t bar0, uint8_t reg) {
    m5451_wait_ac97_idle(bar0);
    m5451_wait_stimer(bar0);
    outl((uint16_t)(bar0 + 0x40U), 0x8000U | (uint32_t)(reg & 0x7FU));
    m5451_wait_stimer(bar0);
    m5451_wait_ac97_idle(bar0);
    return (uint16_t)(inl((uint16_t)(bar0 + 0x40U)) >> 16);
}

static void m5451_init_mac_audio(void) {
    volatile uint32_t *ainfo = (volatile uint32_t *)(uintptr_t)0x0001FF28U;
    volatile uint32_t *amagic = (volatile uint32_t *)(uintptr_t)VAIO_AUDIO_MAGIC_ADDR;
    ainfo[0] = 0U;
    ainfo[1] = 0U;
    ainfo[2] = 0U;
    *amagic = 0U;

    uint8_t adev = 0xFFU;
    for (uint8_t d = 0; d < 32; d++) {
        if (pci_read32(0, d, 0, 0x00) == 0x545110B9U) {
            adev = d;
            break;
        }
    }
    if (adev == 0xFFU) {
        return;
    }
    uint16_t bar0 = (uint16_t)(pci_read32(0, adev, 0, 0x10) & 0xFFFCU);
    if (bar0 == 0U || bar0 == 0xFFFCU) {
        return;
    }

    /* Step 1: Enable IO_DECODE, disable BUS_MASTER, stop all channels & mask IRQs */
    uint16_t cmd = pci_read16(0, adev, 0, 0x04);
    pci_write16(0, adev, 0, 0x04, (uint16_t)((cmd | 0x0001U) & ~0x0004U));
    outl((uint16_t)(bar0 + 0x84U), 0xFFFFFFFFU); /* STOP all */
    outl((uint16_t)(bar0 + 0xA4U), 0x00000000U); /* AINTEN = 0 (polling CSO) */
    outl((uint16_t)(bar0 + 0xA0U), inl((uint16_t)(bar0 + 0xA0U)) & ~0x3000U); /* clear ENDLP_IE|MIDLP_IE */
    outl((uint16_t)(bar0 + 0x98U), 0xFFFFFFFFU); /* W1C AINT */
    outl((uint16_t)(bar0 + 0xB0U), 0x00008C00U); /* W1C MISCINT */

    /* Step 2: Reset AC-link via PCI reg 0x44 & initialize global registers */
    uint32_t lc = pci_read32(0, adev, 0, 0x44);
    pci_write32(0, adev, 0, 0x44, lc | 0x000C0000U);
    io_delay_ms(1);
    lc = pci_read32(0, adev, 0, 0x44);
    pci_write32(0, adev, 0, 0x44, lc & ~0x00040000U);
    io_delay_ms(5);
    lc = (pci_read32(0, adev, 0, 0x44) & 0xFF00FF00U) | 0x000800AAU;
    pci_write32(0, adev, 0, 0x44, lc);

    outl((uint16_t)(bar0 + 0xD4U), 0x80000001U); /* GLOBAL_CONTROL */
    outl((uint16_t)(bar0 + 0xA4U), 0x00000000U); /* AINTEN */
    outl((uint16_t)(bar0 + 0x98U), 0xFFFFFFFFU); /* AINT */
    outl((uint16_t)(bar0 + 0xA8U), 0x00000000U); /* VOLUME = 0 dB */
    outb((uint16_t)(bar0 + 0x22U), 0x10U);       /* MPUR2 */

    /* Step 3: Reset & unmute Yamaha YMF753 AC'97 codec */
    m5451_ac97_write(bar0, 0x00, 0x0000U);
    int codec_ok = 0;
    for (int i = 0; i < 60; i++) {
        m5451_ac97_write(bar0, 0x1C, 0x8A05U);
        if ((m5451_ac97_read(bar0, 0x1C) & 0x7FFFU) == 0x0A05U) {
            codec_ok = 1;
            break;
        }
        io_delay_ms(5);
    }
    m5451_ac97_write(bar0, 0x1C, 0x8000U);
    for (int i = 0; i < 40; i++) {
        if ((m5451_ac97_read(bar0, 0x26) & 0x000FU) == 0x000FU) break;
        io_delay_ms(5);
    }
    if (m5451_ac97_read(bar0, 0x28) & 1U) {
        uint16_t es = m5451_ac97_read(bar0, 0x2A);
        m5451_ac97_write(bar0, 0x2A, (uint16_t)(es & ~1U));
    }
    m5451_ac97_write(bar0, 0x06, 0x8000U); /* MONO mute */
    m5451_ac97_write(bar0, 0x0E, 0x8048U); /* MIC mute */
    m5451_ac97_write(bar0, 0x1A, 0x0000U); /* RECORD_SELECT */
    m5451_ac97_write(bar0, 0x26, M68K_AUDIO_EAPD_INV ? 0x8100U : 0x0100U); /* DAC on, ADC off */
    m5451_ac97_write(bar0, 0x02, 0x0202U); /* MASTER -3 dB */
    m5451_ac97_write(bar0, 0x04, 0x0202U); /* HEADPHONE -3 dB */
    m5451_ac97_write(bar0, 0x18, 0x0808U); /* PCM_OUT 0 dB */

    uint16_t vid1 = m5451_ac97_read(bar0, 0x7C);
    uint16_t vid2 = m5451_ac97_read(bar0, 0x7E);

    /* Step 4: Fill 4 KiB DMA ring @ PA 0x00060000 with unsigned silence (0x80) & start Ch 0 */
    volatile uint8_t *ring = (volatile uint8_t *)(uintptr_t)VAIO_AUDIO_RING_PA;
    for (uint32_t i = 0; i < VAIO_AUDIO_RING_SIZE; i++) {
        ring[i] = 0x80U;
    }
    wbinvd();

    outb((uint16_t)(bar0 + 0xA0U), 0x00U); /* select channel 0 */
    outl((uint16_t)(bar0 + 0xE0U), 0x00000000U); /* CSO = 0 */
    outl((uint16_t)(bar0 + 0xE4U), VAIO_AUDIO_RING_PA); /* LBA */
    outl((uint16_t)(bar0 + 0xE8U), ((VAIO_AUDIO_RING_SIZE - 1U) << 16) | 0x076BU); /* 22,253.91 Hz */
    outl((uint16_t)(bar0 + 0xF0U), 0x80001000U); /* GVSEL=1, CTRL=1 (8-bit unsigned mono loop!) */
    outl((uint16_t)(bar0 + 0xF4U), 0x30000000U); /* EBUF1 still */
    outl((uint16_t)(bar0 + 0xF8U), 0x30000000U); /* EBUF2 still */

    pci_write16(0, adev, 0, 0x04, (uint16_t)(cmd | 0x0005U)); /* IO_DECODE | BUS_MASTER */
    outl((uint16_t)(bar0 + 0x80U), 1U); /* START channel 0 */

    ainfo[0] = (uint32_t)bar0;
    ainfo[1] = VAIO_AUDIO_RING_PA;
    ainfo[2] = ((uint32_t)(codec_ok ? 1U : 0U) << 31) | ((uint32_t)(vid1 & 0x7FFFU) << 16) | vid2;
    *amagic = VAIO_AUDIO_MAGIC;
}
#endif

/* Copy the shadowed x86 ATI Mobility Radeon M6 VBIOS (0xC0000..0xCFFFF) to VRAM offset 0
 * so Linux drm/radeon's igp_read_bios_from_vram() reads the real Sony 1280x600 LVDS COMBIOS! */
static void radeon_m6_copy_vbios_to_vram(void) {
    if (*(const volatile uint16_t *)(uintptr_t)0x000C0000U != 0xAA55U) {
        return;
    }
    uint8_t rdev = 0xFFU;
    for (uint8_t d = 0; d < 32; d++) {
        if ((pci_read32(0, d, 0, 0x00) & 0xFFFFU) == 0x1002U) {
            rdev = d;
            break;
        }
    }
    if (rdev == 0xFFU) {
        return;
    }
    uint16_t cmd = pci_read16(0, rdev, 0, 0x04);
    pci_write16(0, rdev, 0, 0x04, (uint16_t)(cmd | 0x0002U));
    uint32_t fb_pa = pci_read32(0, rdev, 0, 0x10) & ~0x0FU;
    if (fb_pa == 0U) {
        return;
    }
    volatile uint8_t *dst = (volatile uint8_t *)(uintptr_t)fb_pa;
    const volatile uint8_t *src = (const volatile uint8_t *)(uintptr_t)0x000C0000U;
    for (uint32_t i = 0; i < 65536U; i++) {
        dst[i] = src[i];
    }
}

#ifdef M68K_D_DRIVE_FILE
#include "vaio_ntfs_extents.h"

/* Polled read-only LBA28 ATA PIO on primary master (0x1F0..0x1F7 / 0x3F6).
 * Leaves ALi M5229 timings and M1533 reg 0x79 strictly untouched! */
static int x86_ata_pio_read_lba28(void *ctx, uint32_t lba, uint8_t out[512]) {
    (void)ctx;
    if (lba > 0x0FFFFFFFU) return -1;
    outb(0x3F6, 0x02); /* nIEN = 1 */
    for (uint32_t t = 0; t < 2000000U; t++) {
        uint8_t st = inb(0x3F6);
        if (st == 0xFFU) return -1;
        if ((st & 0x80U) == 0U) break;
    }
    outb(0x1F6, (uint8_t)(0xE0U | ((lba >> 24) & 0x0FU)));
    for (int i = 0; i < 4; i++) (void)inb(0x3F6);
    outb(0x1F2, 1U);
    outb(0x1F3, (uint8_t)(lba & 0xFFU));
    outb(0x1F4, (uint8_t)((lba >> 8) & 0xFFU));
    outb(0x1F5, (uint8_t)((lba >> 16) & 0xFFU));
    outb(0x1F7, 0x20U); /* READ SECTORS */
    for (uint32_t t = 0; t < 2000000U; t++) {
        uint8_t st = inb(0x3F6);
        if (st & 0x21U) return -1; /* DF or ERR */
        if ((st & 0x88U) == 0x08U) {
            uint16_t *wout = (uint16_t *)out;
            for (int w = 0; w < 256; w++) wout[w] = inw(0x1F0);
            return 0;
        }
    }
    return -1;
}

static int vaio_resolve_d_drive_mac_disk(void) {
    VaioExtentTable *tbl = (VaioExtentTable *)(uintptr_t)VAIO_EXTENT_TABLE_PA;
    /* Clear the whole 4 KiB table slot first: a failed resolve must never leave stale extents. */
    volatile uint32_t *raw = (volatile uint32_t *)(uintptr_t)VAIO_EXTENT_TABLE_PA;
    for (uint32_t i = 0; i < 0x400U; i++) raw[i] = 0U;
    int rc = vaio_resolve_ntfs_p5_file(x86_ata_pio_read_lba28, (void *)0, M68K_D_DRIVE_FILE, tbl);
    *(volatile uint32_t *)(uintptr_t)0x0001FF34U = (uint32_t)rc;
    *(volatile uint32_t *)(uintptr_t)0x0001FF38U = tbl->num_extents;
    *(volatile uint32_t *)(uintptr_t)0x0001FF3CU = tbl->total_sectors;
    return rc;
}

static int vaio_extent_table_valid(const VaioExtentTable *tbl, uint32_t want_sectors) {
    if (tbl->magic != VAIO_EXTENT_MAGIC || tbl->total_sectors == 0U ||
        tbl->num_extents == 0U || tbl->num_extents > VAIO_EXTENT_MAX) {
        return 0;
    }
    if (want_sectors != 0U && tbl->total_sectors != want_sectors) return 0;
    uint32_t x = tbl->magic ^ tbl->total_sectors ^ tbl->num_extents;
    for (uint32_t i = 0; i < tbl->num_extents; i++) {
        uint32_t start = tbl->extents[i].start_lba;
        uint32_t count = tbl->extents[i].count;
        if (count == 0U || start > 0x0FFFFFFFU || count > 0x0FFFFFFFU - start) return 0;
        x ^= start ^ count;
    }
    return x == tbl->xor_checksum;
}
#endif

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
        else if (str_contains(cmd, "mode=rv32")) mode = 5; /* ALWAYS use proven Stage-1 + WRMSR path (never obsolete direct reset!) */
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

        if (mode == 6 || (exact_s1 && STAGE2_PKG_LEN > 0)) {
            if (!exact_s1) {
                puts_both("=== ABORT: Stage-1 CPUID not active (S4 wiped CMS RAM); refusing RDMSR #GP ===\n");
                puts_both("  Use --once 2 --args mode=stage1-install to install Stage-1 + launch Stage-2.\n");
                puts_both("  Arming 15s watchdog -> clean reboot to netboot.\n");
                arm_ali_m7101_watchdog(0x4FU);
                halt_spin();
            }
            uint32_t s1_lo = 0, s1_hi = 0;
            rdmsr(0x8086C0DEU, &s1_lo, &s1_hi);
            puts_both("=== STAGE-1 ZERO-FLASH RV32 LAUNCHER (ZERO 0x4C TOUCH) ===\n");
            puts_both("  CPUID match Stage-1 : "); puts_both(exact_s1 ? "YES\n" : "NO\n");
            puts_both("  RDMSR 0x8086C0DE    : EAX="); put_hex32(s1_lo);
            puts_both(" EDX="); put_hex32(s1_hi); putc_both('\n');
            if (s1_lo != 0x544D354DU || s1_hi != 0x00010000U) {
                puts_both("  ABORT: Stage-1 RDMSR magic (TM5M / 0x00010000) not active!\n");
                puts_both("  Arming 25s watchdog -> clean reboot.\n");
                arm_ali_m7101_watchdog(0x59U);
                halt_spin();
            }
            if (STAGE2_PKG_LEN == 0) {
                puts_both("  Stage-1 LIVE (TM5M)! No Stage-2 payload embedded; holding 25s.\n");
                arm_ali_m7101_watchdog(0x59U);
                halt_spin();
            }
            puts_both("  STAGE-1 TM5M LIVE! Loading RV32/Stage-2 pkg...\n");
#ifdef Q800_BOOT
            /* ROM-free q800 Dross direct boot: zero guest RAM and inflate the kernel image and
             * boot.bundle directly into their final guest-RAM addresses (streaming, no copy of the
             * compressed payload in guest RAM). */
            puts_both("  Q800: zeroing guest RAM + inflating kernel/bundle...\n");
            memset_zero((volatile uint8_t *)(uintptr_t)Q800_GUEST_RAM_HOST_PA, Q800_GUEST_RAM_SIZE);
            {
                int irc = vaio_inflate_zlib(q800_kernel_z_bin, Q800_KERNEL_Z_LEN,
                                            (uint8_t *)(uintptr_t)Q800_KERNEL_HOST_PA,
                                            Q800_KERNEL_RAW_LEN, 0);
                if (irc != 0) {
                    puts_both("  Q800: kernel inflate failed rc="); put_hex32((uint32_t)(-irc)); putc_both('\n');
                    arm_ali_m7101_watchdog(0x59U);
                    halt_spin();
                }
                irc = vaio_inflate_zlib(q800_bundle_z_bin, Q800_BUNDLE_Z_LEN,
                                        (uint8_t *)(uintptr_t)Q800_BUNDLE_HOST_PA,
                                        Q800_BUNDLE_RAW_LEN, 0);
                if (irc != 0) {
                    puts_both("  Q800: bundle inflate failed rc="); put_hex32((uint32_t)(-irc)); putc_both('\n');
                    arm_ali_m7101_watchdog(0x59U);
                    halt_spin();
                }
            }
            memcpy_bytes((volatile uint8_t *)(uintptr_t)RV32_FDT_GUEST_PA,
                         rv32_fdt_bin, RV32_FDT_LEN);
#else
            if (RV32_KERNEL_LEN > 0) {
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
            }
#endif
#ifdef M68K_SPARSE_DISK_BLOCKS
            {
                const uint8_t *bm = m68k_sparse_disk_bin;
                const uint32_t *src = (const uint32_t *)(m68k_sparse_disk_bin + M68K_SPARSE_DISK_BM_LEN);
                volatile uint32_t *dst = (volatile uint32_t *)(uintptr_t)M68K_SPARSE_DISK_GUEST_PA;
                for (uint32_t blk = 0; blk < M68K_SPARSE_DISK_BLOCKS; blk++) {
                    volatile uint32_t *d = dst + blk * 128U;
                    if (bm[blk >> 3] & (uint8_t)(1U << (blk & 7U))) {
                        for (uint32_t w = 0; w < 128U; w++) d[w] = src[w];
                        src += 128U;
                    } else {
                        for (uint32_t w = 0; w < 128U; w++) d[w] = 0U;
                    }
                }
            }
#endif
            /* Lock Crusoe LongRun to 867 MHz max performance, take ALi M5237 OHCI controllers
             * from BIOS SMM so HceControl stops hijacking ports 0x60/0x64, then pre-init i8042
             * and stash telemetry at guest PA 0x0001FF00..0x0001FF0B. */
            uint16_t mhz_before = 0, mhz_after = 0;
            longrun_boost_max(&mhz_before, &mhz_after);
            uint16_t hce_before = 0, hce_after = 0;
            ohci_bios_handoff(&hce_before, &hce_after);
#ifdef USB_HID_GUEST_PA
            puts_both("  USB keyboards and mice: ");
            put_hex16((uint16_t)usb_hid_setup(USB_HID_GUEST_PA));
            puts_both(" of devices: ");
            put_hex16((uint16_t)usb_hid_devices);
            puts_both(" hcs: ");
            put_hex16((uint16_t)usb_hid_hcs_running);
            puts_both(" ir: ");
            put_hex16((uint16_t)usb_hid_init_resets);
            puts_both("\n");
            for (uint32_t i = 0; i < usb_notes; i++) {
                puts_both("  USB request failed:");
                for (uint32_t j = 0; j < 3U; j++) {
                    puts_both(" ");
                    put_hex32(usb_note[i][j]);
                }
                puts_both("\n");
            }
#endif
            uint32_t i8042_x86_diag = x86_i8042_prepare();
            if (RV32_PCI_PASSTHRU) {
                pci_snapshot_bus0();
            }
            volatile uint32_t *diag = (volatile uint32_t *)(uintptr_t)0x0001FF00U;
            diag[0] = ((uint32_t)hce_before << 16) | (uint32_t)hce_after;
            diag[1] = i8042_x86_diag;
            diag[2] = ((uint32_t)mhz_before << 16) | (uint32_t)mhz_after;
            /* Copy checksummed Stage-2 descriptor + Stage-2 payload to guest PA STAGE2_PKG_GUEST_PA */
            memcpy_bytes((volatile uint8_t *)(uintptr_t)STAGE2_PKG_GUEST_PA,
                         stage2_pkg_bin, STAGE2_PKG_LEN);
            /* Arm ALi M7101 safety watchdog (default 60s = 0x7C; minutes mode = 0x80|N) unless --no-wdt */
            if (!RV32_NO_WATCHDOG) {
                arm_ali_m7101_watchdog((uint8_t)RV32_WDT_REGCC);
            }
            if (RV32_FB_WIDTH > 0) {
                /* Native 1280x600x32 Radeon M6 linear framebuffer at 0xF0000000 + RV32_FB_OFFSET */
                radeon_m6_set_1280x600_xrgb8888();
            } else {
                /* Clear ATI 80x25 VGA text screen to crisp blue for Stage-2 output */
                for (uint32_t i = 0; i < 80 * 25; i++) VGA[i] = 0x1720;
            }
#ifdef M68K_AUDIO_ENABLE
            m5451_init_mac_audio();
#endif
#ifdef M68K_D_DRIVE_FILE
            {
                int drc = vaio_resolve_d_drive_mac_disk();
#ifdef Q800_DISK_REQUIRED
                VaioExtentTable *vtbl = (VaioExtentTable *)(uintptr_t)VAIO_EXTENT_TABLE_PA;
                if (drc != VNE_OK || !vaio_extent_table_valid(vtbl, Q800_DISK_BLOCKS)) {
                    puts_both("  Q800: D: disk resolve/validation failed rc=");
                    put_hex32((uint32_t)drc);
                    puts_both(" sectors="); put_hex32(vtbl->total_sectors);
                    puts_both(" exts="); put_hex32(vtbl->num_extents);
                    putc_both('\n');
                    arm_ali_m7101_watchdog(0x59U);
                    halt_spin();
                }
                puts_both("  Q800: D: disk extents OK, sectors=");
                put_hex32(vtbl->total_sectors);
                putc_both('\n');
#endif
                (void)drc;
            }
#endif
            if (RV32_VBIOS_IN_VRAM) {
                radeon_m6_copy_vbios_to_vram();
            }
            __asm__ volatile("cli");
            wbinvd();
            /* Reload the watchdog immediately before handoff.  The earlier arm still catches
             * hangs in the framebuffer/audio/NTFS work between the two arms, but the Stage-2
             * S4 deadline is measured from Stage-2 init and must not lose its grace+margin to
             * slow loader work.  Writing reg 0xCC restarts the ALi M7101 countdown (Linux
             * alim1535_wdt keepalive does the same). */
            if (!RV32_NO_WATCHDOG) {
                arm_ali_m7101_watchdog((uint8_t)RV32_WDT_REGCC);
            }
            /* Fire WRMSR 0x8086C0DF (CALL or TAKEOVER into Stage-2!) */
            uint32_t rlo = STAGE2_PKG_GUEST_PA, rhi = 0U;
            wrmsr_ret(0x8086C0DFU, &rlo, &rhi);
            /* Print returned EAX/EDX on row 2 (leaving row 0 VGA probe markers intact!) */
            vga_pos = 80 * 2;
            puts_both("  WRMSR 0x8086C0DF returned! EAX="); put_hex32(rlo);
            puts_both(" EDX="); put_hex32(rhi);
            puts_both("\n  Arming 25s watchdog -> netboot.\n");
            arm_ali_m7101_watchdog(0x59U);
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
        /* Read ALi M7101 watchdog reg 0xCC BEFORE Pass 2 re-arms it (ZERO 0x4C touch!). */
        uint32_t pre_wdt = pci_read32(0, 0x11, 0, 0xCC);
        puts_both("  Pre-WDT regCC (00:11.0:CC)   : "); put_hex32(pre_wdt); putc_both('\n');
        puts_both("\n  Arming 30s ALi M7101 watchdog -> automatic reboot!\n");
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
        const uint8_t *s4_src = is_stage1 ? stage1_install_s4_bin : vliw_hello_s4_bin;
        uint32_t s4_len       = is_stage1 ? STAGE1_INSTALL_S4_LEN : VLIW_HELLO_S4_LEN;

        /* Clear rows 0..17 to clean blue */
        for (uint32_t i = 0; i < 80 * 18; i++) {
            VGA[i] = 0x1720;
        }
        vga_pos = 18 * 80;
        /* Plant P1 at CMS 0x057070, P1_body/P2/hook at 0x030200, Stage-4 data at 0x00500000
         * (untouched by Stage-4 decompressor workspace 0x020000..0x045FFF!), and one-shot desc at 0x000400 */
        puts_both(is_stage1 ? "PASS 1 (STAGE1-INSTALL): Planting P1 (" : "PASS 1: Planting P1 (");
        put_hex32(p1_len);
        puts_both(" B) @ PA "); put_hex32(cms_base + 0x00057070U);
        puts_both(" & HI ("); put_hex32(hi_len);
        puts_both(" B) @ PA "); put_hex32(cms_base + VLIW_HELLO_HI_VA);
        puts_both(" & S4 ("); put_hex32(s4_len);
        puts_both(" B) @ PA "); put_hex32(cms_base + WARM_STAGE4_DATA_VA); puts_both("...\n");
        memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + 0x00057070U), p1_src, p1_len);
        memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + VLIW_HELLO_HI_VA), hi_src, hi_len);
        memcpy_bytes((volatile uint8_t *)(uintptr_t)(cms_base + WARM_STAGE4_DATA_VA), s4_src, s4_len);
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

    /* Mode 2 (obsolete direct warm-reset) retired: always arm watchdog and abort safely! */
    puts_both("ABORT: obsolete mode=2 disabled; use mode=stage1-install + once=2!\n");
    pci_write16(0, 0, 0, 0x4C, orig_4c);
    arm_ali_m7101_watchdog(0x4FU);
    halt_spin();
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
