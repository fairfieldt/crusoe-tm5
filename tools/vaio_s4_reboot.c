/*
 * vaio_s4_reboot.c -- Zero-0211 ACPI S4 + CMOS RTC Day-of-Month Alarm self-reboot
 *                     for native RV32 Linux on Sony VAIO PCG-C1MSX (TM5800 + ALi M7101).
 *
 * Uses Stage-2's ACPI/CMOS MMIO bridge at 0x10002000:
 *   +0x00: CMOS index (port 0x70, 8-bit)
 *   +0x04: CMOS data  (port 0x71, 8-bit)
 *   +0x08: ALi M7101 PM1_STS (port 0x8000, 16-bit)
 *   +0x10: ALi M7101 PM1_EN  (port 0x8002, 16-bit)
 *   +0x14: ALi M7101 PM1_CNT (port 0x8004, 16-bit; real hardware register!)
 *   +0x18: Sony FADT PM1a_CNT (port 0x8086, 16-bit; SMM trap via 00:11.0:0xA8=0x8085,
 *                              floats 0xFFFF when Stage-2 runs with s49=0)
 *   +0x1C: x86 acpi_diag[0] = (pm1_8086_pre << 16) | pm1_8086_post
 *   +0x20: x86 acpi_diag[1] = (pm1_8004_post << 16) | pm1_sts
 *
 * Also uses Stage-2's i8042 PS/2 MMIO bridge at 0x10001000 (+0=0x60, +4=0x64)
 * to quiet the pointing stick & keyboard before power-off.
 *
 * Usage:
 *   vaio-s4-reboot [--probe | --dry-run] [wake_seconds]
 */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define ACPI_MMIO_PA     0x10002000U
#define I8042_MMIO_PA    0x10001000U
#define ALI_PMU_ECAM_PA  0x30088000U /* Bus 0 Dev 0x11 Fn 0 (ALi M7101 10b9:7101) */

#define OFF_CMOS_IDX     0x00U
#define OFF_CMOS_DAT     0x04U
#define OFF_PM1_STS      0x08U
#define OFF_PM1_EN       0x10U
#define OFF_PM1_CNT_8004 0x14U
#define OFF_PM1_CNT_8086 0x18U
#define OFF_DIAG0        0x1CU
#define OFF_DIAG1        0x20U
#define OFF_PCI_ADDR     0x54U /* Real hardware PCI Type-1 CONFIG_ADDRESS (port 0xCF8, 32-bit) */
#define OFF_PCI_DATA     0x58U /* Real hardware PCI Type-1 CONFIG_DATA    (port 0xCFC, 32-bit) */
#define ALI_PMU_BDF      0x80008800U /* Bus 0 Dev 0x11 Fn 0 (ALi M7101 10b9:7101) */

#define RTC_EVENT        0x0400U
#define WAKE_STATUS      0x8000U
#define SLEEP_TYPE_SH    10U
#define SLEEP_TYPE_MASK  (7U << SLEEP_TYPE_SH)
#define SLEEP_ENABLE     (1U << 13)
#define S4_TYPE          4U
#define DAY_ALARM        0x0DU
#define DAY_ALARM_MASK   0x3FU

static volatile uint32_t *acpi;
static volatile uint32_t *kbc;

static inline uint32_t rd32(volatile uint32_t *base, uint32_t off) {
    return base[off >> 2];
}
static inline void wr32(volatile uint32_t *base, uint32_t off, uint32_t v) {
    base[off >> 2] = v;
}

static uint8_t cmos_read(uint8_t reg) {
    wr32(acpi, OFF_CMOS_IDX, reg & 0x7FU);
    return (uint8_t)(rd32(acpi, OFF_CMOS_DAT) & 0xFFU);
}
static void cmos_write(uint8_t reg, uint8_t val) {
    wr32(acpi, OFF_CMOS_IDX, reg & 0x7FU);
    wr32(acpi, OFF_CMOS_DAT, val);
}

static uint32_t rtc_dec(uint8_t v, int bin) {
    return bin ? v : ((uint32_t)(v >> 4) * 10U + (uint32_t)(v & 0x0FU));
}
static uint8_t rtc_enc(uint32_t v, int bin) {
    return bin ? (uint8_t)v : (uint8_t)(((v / 10U) << 4) | (v % 10U));
}

static int rtc_set_alarm(uint32_t secs) {
    for (int i = 0; i < 1000 && (cmos_read(0x0A) & 0x80U); i++) usleep(10);
    uint8_t fmt = cmos_read(0x0B);
    int bin = (fmt & 0x04U) != 0;
    uint32_t sec = rtc_dec(cmos_read(0x00), bin);
    uint32_t min = rtc_dec(cmos_read(0x02), bin);
    uint8_t hreg = cmos_read(0x04);
    uint8_t day = cmos_read(0x07);
    uint32_t hr;
    if (fmt & 0x02U) hr = rtc_dec(hreg, bin);
    else hr = (rtc_dec((uint8_t)(hreg & ~0x80U), bin) % 12U) + ((hreg & 0x80U) ? 12U : 0U);

    uint32_t now = hr * 3600U + min * 60U + sec;
    uint32_t at = (now + secs) % 86400U;
    uint32_t ahr = at / 3600U;
    uint8_t hout;
    if (fmt & 0x02U) hout = rtc_enc(ahr, bin);
    else hout = rtc_enc((ahr % 12U == 0U) ? 12U : (ahr % 12U), bin) | ((ahr >= 12U) ? 0x80U : 0U);

    uint8_t dout = (at < now) ? 0U : (uint8_t)(day & DAY_ALARM_MASK);
    uint8_t sout = rtc_enc(at % 60U, bin);
    uint8_t mout = rtc_enc((at / 60U) % 60U, bin);

    cmos_write(0x01, sout);
    cmos_write(0x03, mout);
    cmos_write(0x05, hout);
    cmos_write(DAY_ALARM, (uint8_t)((cmos_read(DAY_ALARM) & ~DAY_ALARM_MASK) | dout));
    (void)cmos_read(0x0C);
    cmos_write(0x0B, (uint8_t)(fmt | 0x20U));

    return (cmos_read(0x0B) & 0x20U)
        && ((cmos_read(DAY_ALARM) & DAY_ALARM_MASK) == dout)
        && (cmos_read(0x05) == hout)
        && (cmos_read(0x03) == mout)
        && (cmos_read(0x01) == sout);
}

static void unbind_pci_driver_all(const char *driver_dir) {
    DIR *d = opendir(driver_dir);
    if (!d) return;
    char unbind_path[256];
    snprintf(unbind_path, sizeof(unbind_path), "%s/unbind", driver_dir);
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "0000:", 5) != 0) continue;
        int fd = open(unbind_path, O_WRONLY);
        if (fd >= 0) {
            (void)write(fd, de->d_name, strlen(de->d_name));
            close(fd);
        }
    }
    closedir(d);
}

static void ohci_power_off_bar(int mem_fd, uint32_t bar0_pa) {
    void *m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, bar0_pa);
    if (m == MAP_FAILED) return;
    volatile uint32_t *ohci = (volatile uint32_t *)m;
    /* OHCI HcRhStatus (+0x50): bit 0 = ClearGlobalPower; HcRhPortStatus[0..2] (+0x54..0x5C): bit 9 = ClearPortPower */
    ohci[0x50 >> 2] = 0x00000001U;
    ohci[0x54 >> 2] = 0x00000200U;
    ohci[0x58 >> 2] = 0x00000200U;
    ohci[0x5C >> 2] = 0x00000200U;
    usleep(50000);
    /* OHCI HcControl (+0x04) = 0 (USBRESET), HcCommandStatus (+0x08) = 1 (HostControllerReset) */
    ohci[0x04 >> 2] = 0x00000000U;
    ohci[0x08 >> 2] = 0x00000001U;
    usleep(20000);
    munmap(m, 4096);
}

static uint32_t pci_hw_rd32(uint32_t bdf, uint8_t reg) {
    wr32(acpi, OFF_PCI_ADDR, bdf | (uint32_t)(reg & 0xFCU));
    return rd32(acpi, OFF_PCI_DATA);
}
static void pci_hw_wr32(uint32_t bdf, uint8_t reg, uint32_t val) {
    wr32(acpi, OFF_PCI_ADDR, bdf | (uint32_t)(reg & 0xFCU));
    wr32(acpi, OFF_PCI_DATA, val);
}

/* Exact Sony VAIO PCG-C1MSX SMM M0+0x20a6 ALi M7101 (00:11.0) S4 prep via REAL HW 0xCF8/0xCFC:
 *   - reg 0x8A (GP14) &= 0xFC: physically cuts external USB1 (00:14.0) VBUS power (DSDT USB1.PWRF)
 *   - reg 0xBF |= 0x80, reg 0x83 |= 0x0B: ALi M7101 S4 PMU control bits
 */
static int ali_pmu_s4_prep(void) {
    uint32_t id = pci_hw_rd32(ALI_PMU_BDF, 0x00U);
    if (id != 0x710110B9U) {
        fprintf(stderr, "vaio-s4: ERROR unexpected HW PMU PCI ID 0x%08x (expected 0x710110b9)\n", id);
        return 0;
    }
    uint32_t d88 = pci_hw_rd32(ALI_PMU_BDF, 0x88U);
    uint32_t dbc = pci_hw_rd32(ALI_PMU_BDF, 0xBCU);
    uint32_t d80 = pci_hw_rd32(ALI_PMU_BDF, 0x80U);
    /* reg 0x8A (byte 2 of dword 0x88): GP14 &= 0xFC (cut USB1 VBUS) */
    pci_hw_wr32(ALI_PMU_BDF, 0x88U, d88 & ~(0x03U << 16));
    /* reg 0xBF (byte 3 of dword 0xBC): |= 0x80 */
    pci_hw_wr32(ALI_PMU_BDF, 0xBCU, dbc | (0x80U << 24));
    /* reg 0x83 (byte 3 of dword 0x80): |= 0x0B */
    pci_hw_wr32(ALI_PMU_BDF, 0x80U, d80 | (0x0BU << 24));
    uint32_t post88 = pci_hw_rd32(ALI_PMU_BDF, 0x88U);
    uint32_t postbc = pci_hw_rd32(ALI_PMU_BDF, 0xBCU);
    uint32_t post80 = pci_hw_rd32(ALI_PMU_BDF, 0x80U);
    fprintf(stderr,
            "vaio-s4: HW PMU 00:11.0 id=0x%08x 88:0x%08x->0x%08x BC:0x%08x->0x%08x 80:0x%08x->0x%08x\n",
            id, d88, post88, dbc, postbc, d80, post80);
    fflush(stderr);
    return (post88 & (0x03U << 16)) == 0U;
}

static int kbc_read_ms(uint8_t *byte, uint32_t ms);
static void kbc_drain(void);
static int kbc_wait_ibf(void);

/* Exact Sony H8S/2149 EC/KBC S4 handshake (SMM M0+0x20dc -> M0:0x293c / F000:4640):
 *   1. Pause KBC scanning: outb(0x64, 0xB1), drain OBF
 *   2. Sony vendor EC S4 command: outb(0x64, 0xBE), outb(0x60, 0x90), outb(0x60, 0x04)
 *   3. Wait for H8S EC completion byte on 0x60 (do NOT resume KBC scanning afterwards)
 */
static void sony_h8s_ec_s4_notify(void) {
    uint8_t b = 0;
    kbc_drain();
    if (kbc_wait_ibf()) wr32(kbc, 4, 0xB1U);
    usleep(1000);
    (void)kbc_wait_ibf();
    if (rd32(kbc, 4) & 1U) (void)rd32(kbc, 0);
    usleep(1000);

    if (kbc_wait_ibf()) wr32(kbc, 4, 0xBEU);
    usleep(1000);
    if (kbc_wait_ibf()) wr32(kbc, 0, 0x90U);
    usleep(1000);
    if (kbc_wait_ibf()) wr32(kbc, 0, 0x04U);
    (void)kbc_read_ms(&b, 500U);
}

static void unbind_device(const char *unbind_path, const char *dev_name) {
    int fd = open(unbind_path, O_WRONLY);
    if (fd >= 0) {
        (void)write(fd, dev_name, strlen(dev_name));
        close(fd);
    }
}

static int kbc_read_ms(uint8_t *byte, uint32_t ms) {
    for (uint32_t i = 0; i < ms * 10U; i++) {
        if (rd32(kbc, 4) & 1U) {
            *byte = (uint8_t)(rd32(kbc, 0) & 0xFFU);
            return 1;
        }
        usleep(100);
    }
    return 0;
}

static void kbc_drain(void) {
    uint8_t b;
    for (int i = 0; i < 64 && kbc_read_ms(&b, 20U); i++) {
    }
}

static int kbc_wait_ibf(void) {
    for (int i = 0; i < 200; i++) {
        if ((rd32(kbc, 4) & 2U) == 0U) return 1;
        usleep(1000);
    }
    return 0;
}

static int kbc_send(int aux, uint8_t b) {
    if (aux) {
        if (!kbc_wait_ibf()) return 0;
        wr32(kbc, 4, 0xD4U);
    }
    if (!kbc_wait_ibf()) return 0;
    wr32(kbc, 0, b);
    uint8_t ans = 0;
    for (int i = 0; i < 16; i++) {
        if (!kbc_read_ms(&ans, 100U)) return 0;
        if (ans == 0xFAU) return 1;
        if (ans == 0xFEU || ans == 0xFCU) return 0;
    }
    return 0;
}

int main(int argc, char **argv) {
    int probe_only = 0;
    int disarm_wdt = 0;
    uint32_t wake_secs = 8U;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--probe") == 0 || strcmp(argv[i], "--dry-run") == 0) {
            probe_only = 1;
        } else if (strcmp(argv[i], "--disarm-wdt") == 0) {
            disarm_wdt = 1;
        } else {
            unsigned long v = strtoul(argv[i], NULL, 0);
            if (v >= 3U && v <= 120U) wake_secs = (uint32_t)v;
        }
    }

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("open /dev/mem");
        return 1;
    }
    void *m_acpi = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, ACPI_MMIO_PA);
    void *m_kbc  = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, I8042_MMIO_PA);
    if (m_acpi == MAP_FAILED || m_kbc == MAP_FAILED) {
        perror("mmap /dev/mem");
        return 1;
    }
    acpi = (volatile uint32_t *)m_acpi;
    kbc  = (volatile uint32_t *)m_kbc;

    uint32_t d0 = rd32(acpi, OFF_DIAG0);
    uint32_t d1 = rd32(acpi, OFF_DIAG1);
    uint16_t pm1_sts  = (uint16_t)(rd32(acpi, OFF_PM1_STS) & 0xFFFFU);
    uint16_t pm1_en   = (uint16_t)(rd32(acpi, OFF_PM1_EN)  & 0xFFFFU);
    uint16_t cnt_8004 = (uint16_t)(rd32(acpi, OFF_PM1_CNT_8004) & 0xFFFFU);
    uint16_t cnt_8086 = (uint16_t)(rd32(acpi, OFF_PM1_CNT_8086) & 0xFFFFU);

    uint32_t cnt_off = 0U;
    uint16_t cnt_val = 0xFFFFU;
    uint16_t cnt_port = 0U;
    if (cnt_8004 != 0xFFFFU && (cnt_8004 & 1U) != 0U) {
        cnt_off = OFF_PM1_CNT_8004;
        cnt_val = cnt_8004;
        cnt_port = 0x8004U;
    } else if (cnt_8086 != 0xFFFFU && (cnt_8086 & 1U) != 0U) {
        cnt_off = OFF_PM1_CNT_8086;
        cnt_val = cnt_8086;
        cnt_port = 0x8086U;
    }

    if (disarm_wdt) {
        uint32_t id = pci_hw_rd32(ALI_PMU_BDF, 0x00U);
        uint32_t pre = pci_hw_rd32(ALI_PMU_BDF, 0xCCU);
        if (id == 0x710110B9U) {
            pci_hw_wr32(ALI_PMU_BDF, 0xCCU, 0U);
        }
        uint32_t post = pci_hw_rd32(ALI_PMU_BDF, 0xCCU);
        fprintf(stderr, "vaio-s4: HW WDT 00:11.0 id=0x%08x regCC: 0x%08x -> 0x%08x\n", id, pre, post);
        return (id == 0x710110B9U && post == 0U) ? 0 : 1;
    }

    uint32_t pmu_id = pci_hw_rd32(ALI_PMU_BDF, 0x00U);
    uint32_t pmu_88 = (pmu_id == 0x710110B9U) ? pci_hw_rd32(ALI_PMU_BDF, 0x88U) : 0U;
    uint32_t pmu_cc = (pmu_id == 0x710110B9U) ? pci_hw_rd32(ALI_PMU_BDF, 0xCCU) : 0U;
    fprintf(stderr,
            "vaio-s4: diag0=0x%08x (8086 pre=0x%04x post=0x%04x) diag1=0x%08x (8004=0x%04x sts=0x%04x)\n"
            "vaio-s4: live STS=0x%04x EN=0x%04x CNT_8004=0x%04x CNT_8086=0x%04x -> selected=0x%04x (0x%04x)\n"
            "vaio-s4: CMOS RTC=%02x:%02x:%02x day=%02x regB=0x%02x day_alrm=0x%02x HW_PMU=0x%08x GP14=0x%08x WDT=0x%08x\n",
            d0, d0 >> 16, d0 & 0xFFFFU, d1, d1 >> 16, d1 & 0xFFFFU,
            pm1_sts, pm1_en, cnt_8004, cnt_8086, cnt_port, cnt_val,
            cmos_read(0x04), cmos_read(0x02), cmos_read(0x00),
            cmos_read(0x07), cmos_read(0x0B), cmos_read(DAY_ALARM),
            pmu_id, pmu_88, pmu_cc);

    if (probe_only) {
        return (cnt_off != 0U) ? 0 : 2;
    }

    if (cnt_off == 0U) {
        fprintf(stderr, "vaio-s4: ABORT — no valid PM1_CNT with SCI_EN=1 (8004=0x%04x 8086=0x%04x)!\n",
                cnt_8004, cnt_8086);
        return 2;
    }

    /* Quiesce storage, USB OHCI/EHCI, and native serio i8042 driver before S4 power-off */
    sync();
    unbind_device("/sys/bus/platform/drivers/dross-i8042-mmio/unbind", "10001000.i8042");
    unbind_pci_driver_all("/sys/bus/pci/drivers/ohci-pci");
    unbind_pci_driver_all("/sys/bus/pci/drivers/ehci-pci");
    sync();
    usleep(100000);
    /* Cut USB root-hub port power & reset both ALi M5237 OHCI controllers (00:0f.0 & 00:14.0)
     * so downstream USB hubs/devices lose VBUS state before S4 (avoids BIOS 0211!). */
    ohci_power_off_bar(fd, 0x000E0000U);
    ohci_power_off_bar(fd, 0x40103000U);
    usleep(200000);

    /* Quiet pointing stick (0xF5), then run exact Sony SMM M0+0x20a6 S4 prep:
     * cut USB1 VBUS (00:11.0:0x8A &= 0xFC), set ALi PMU S4 bits (0xBF/0x83),
     * and notify the Hitachi H8S/2149 EC/KBC (0xB1, then 0xBE 0x90 0x04 + ACK). */
    kbc_drain();
    (void)kbc_send(1, 0xF5U);
    kbc_drain();

    /* Program CMOS RTC alarm + day-of-month alarm and enable ALi PM1 RTC wake */
    int ok_alarm = rtc_set_alarm(wake_secs);
    wr32(acpi, OFF_PM1_STS, RTC_EVENT | WAKE_STATUS);
    wr32(acpi, OFF_PM1_EN, (uint32_t)((rd32(acpi, OFF_PM1_EN) & 0xFFFFU) | RTC_EVENT));
    int ok_wake = ((rd32(acpi, OFF_PM1_EN) & RTC_EVENT) != 0U);
    uint16_t cur_cnt = (uint16_t)(rd32(acpi, cnt_off) & 0xFFFFU);
    int ok_sci = (cur_cnt != 0xFFFFU && (cur_cnt & 1U) != 0U);

    fprintf(stderr, "vaio-s4: armed wake=%us alarm=%d wake_en=%d sci_en=%d port=0x%04x cnt=0x%04x\n",
            wake_secs, ok_alarm, ok_wake, ok_sci, cnt_port, cur_cnt);
    fflush(stderr);

    /* CRITICAL safety gate: NEVER power off unless ALL THREE verified! */
    if (!ok_alarm || !ok_wake || !ok_sci) {
        fprintf(stderr, "vaio-s4: ABORTING S4 power-off (alarm=%d wake_en=%d sci_en=%d)!\n",
                ok_alarm, ok_wake, ok_sci);
        return 3;
    }
    usleep(100000);

    /* Replicate Sony SMM M0+0x20a6 right before writing PM1_CNT (0x8004) */
    if (!ali_pmu_s4_prep()) {
        fprintf(stderr, "vaio-s4: ABORTING S4 — HW ALi PMU GP14 USB1 VBUS cut failed!\n");
        return 4;
    }
    usleep(50000);
    sony_h8s_ec_s4_notify();
    usleep(50000);

    uint16_t kept = (uint16_t)(cur_cnt & ~(SLEEP_TYPE_MASK | SLEEP_ENABLE));
    wr32(acpi, cnt_off, (uint32_t)(kept | (S4_TYPE << SLEEP_TYPE_SH)));
    wr32(acpi, cnt_off, (uint32_t)(kept | (S4_TYPE << SLEEP_TYPE_SH) | SLEEP_ENABLE));

    for (;;) sleep(1);
    return 0;
}
