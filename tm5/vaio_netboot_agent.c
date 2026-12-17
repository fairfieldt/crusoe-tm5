/*
 * Tiny static i586 netboot agent for Sony VAIO PCG-C1MSX (Transmeta Crusoe TM5800).
 *
 * Runs as PID > 1 from our 6-second Linux 6.12.20 initramfs (OHCI + AX88179 USB Ethernet,
 * static 192.168.77.2/24). Eliminates Windows XP from the VLIW / RV32 CMS iteration loop:
 *
 *   - Captures ALi M7101 00:11.0:CC (Pre-WDT regCC), disarms WDT, reads CPUID 0x80860000..06
 *     and RDMSR 0x8086C0DE (Stage-1 magic), and exposes them over HTTP GET /status.
 *   - POST /stage-cycle?once=2&next=netboot&args=mode=vliw-hello receives a Multiboot1 ELF,
 *     writes C:\dross\kit.kernel + C:\dross\grubenv on /dev/sda1 (ntfs3), unmounts cleanly,
 *     and executes the proven ACPI S4 + RTC alarm cold-start cycle (avoiding Phoenix BIOS
 *     0211 Keyboard Error after USB enumeration).
 *   - POST /boot-xp returns cleanly to Windows XP on demand.
 *   - POST /s4-cycle triggers an immediate ACPI S4 + RTC wake cold start.
 *
 * Build (on voyage):
 *   zig cc -target x86-linux-musl -mcpu=i586 -static -O2 -Wall -Wextra \
 *     -o vaio-agent vaio_netboot_agent.c
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/io.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

/* ALi M7101 PMU watchdog (PCI 10b9:7101 reg 0xCC) */
#define PMU_ID          0x710110B9U
#define WDT_REG         0xCCU
#define WDT_RESET_EN    (1U << 25)
#define WDT_SECONDS     (1U << 6)

/* VAIO PCG-C1MSX ACPI fixed registers (from FADT/DSDT, proven in drossrst.c) */
#define PM1_STATUS      0x8000
#define PM1_ENABLE      0x8002
#define PM1_CONTROL     0x8086
#define RTC_EVENT       (1U << 10)
#define WAKE_STATUS     (1U << 15)
#define SLEEP_TYPE_SH   10
#define SLEEP_TYPE_MASK (7U << SLEEP_TYPE_SH)
#define SLEEP_ENABLE    (1U << 13)
#define S4_TYPE         4

/* i8042 keyboard controller */
#define KBC_DATA        0x60
#define KBC_STATUS      0x64

/* CMOS RTC */
#define CMOS_INDEX      0x70
#define CMOS_DATA       0x71
#define DAY_ALARM       0x0D
#define DAY_ALARM_MASK  0x3F

static uint32_t pci_read32(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off) {
    uint32_t addr = 0x80000000U | ((uint32_t)bus << 16) | ((uint32_t)dev << 11)
                  | ((uint32_t)fn << 8) | (off & 0xFCU);
    outl(addr, 0xCF8);
    return inl(0xCFC);
}

static void pci_write32(uint8_t bus, uint8_t dev, uint8_t fn, uint8_t off, uint32_t val) {
    uint32_t addr = 0x80000000U | ((uint32_t)bus << 16) | ((uint32_t)dev << 11)
                  | ((uint32_t)fn << 8) | (off & 0xFCU);
    outl(addr, 0xCF8);
    outl(val, 0xCFC);
}

static int find_ali_pmu(uint8_t *out_dev, uint8_t *out_fn) {
    for (uint8_t dev = 0; dev < 32; dev++) {
        for (uint8_t fn = 0; fn < 8; fn++) {
            if (pci_read32(0, dev, fn, 0x00) == PMU_ID) {
                *out_dev = dev;
                *out_fn = fn;
                return 1;
            }
        }
    }
    return 0;
}

static void cpuid_leaf(uint32_t leaf, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    __asm__ volatile("cpuid"
                     : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
                     : "a"(leaf), "c"(0));
}

static int read_msr_safe(uint32_t msr, uint64_t *val) {
    int fd = open("/dev/cpu/0/msr", O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = pread(fd, val, sizeof(*val), (off_t)msr);
    close(fd);
    return (n == (ssize_t)sizeof(*val)) ? 0 : -1;
}

/* --- Proven ACPI S4 + RTC alarm cold-start cycle (exact drossrst.c logic) --- */

static int kbc_writable(void) {
    for (int i = 0; i < 2000; i++) {
        if (!(inb(KBC_STATUS) & 0x02)) return 1;
        usleep(100);
    }
    return 0;
}

static int kbc_read(uint8_t *b, int ms) {
    for (int i = 0; i < ms * 10; i++) {
        if (inb(KBC_STATUS) & 0x01) {
            *b = inb(KBC_DATA);
            return 1;
        }
        usleep(100);
    }
    return 0;
}

static void kbc_drain(void) {
    uint8_t b;
    for (int i = 0; i < 64 && kbc_read(&b, 20); i++) {}
}

static int kbc_send(int stick, uint8_t byte) {
    if (stick) {
        if (!kbc_writable()) return 0;
        outb(0xD4, KBC_STATUS);
    }
    if (!kbc_writable()) return 0;
    outb(byte, KBC_DATA);
    uint8_t ans;
    for (int i = 0; i < 16; i++) {
        if (!kbc_read(&ans, 100)) return 0;
        if (ans == 0xFA) return 1;
        if (ans == 0xFE || ans == 0xFC) return 0;
    }
    return 0;
}

static uint8_t cmos_read(uint8_t reg) {
    outb(reg, CMOS_INDEX);
    return inb(CMOS_DATA);
}

static void cmos_write(uint8_t reg, uint8_t val) {
    outb(reg, CMOS_INDEX);
    outb(val, CMOS_DATA);
}

static uint32_t rtc_dec(uint8_t v, int bin) {
    return bin ? v : (uint32_t)((v >> 4) * 10U + (v & 0x0FU));
}

static uint8_t rtc_enc(uint32_t v, int bin) {
    return (uint8_t)(bin ? v : (((v / 10U) << 4) | (v % 10U)));
}

static int rtc_set_alarm(uint32_t secs) {
    for (int i = 0; i < 1000 && (cmos_read(0x0A) & 0x80); i++) usleep(10);
    uint8_t fmt = cmos_read(0x0B);
    int bin = (fmt & 0x04) != 0;
    uint32_t sec = rtc_dec(cmos_read(0x00), bin);
    uint32_t min = rtc_dec(cmos_read(0x02), bin);
    uint8_t hreg = cmos_read(0x04);
    uint8_t day = cmos_read(0x07);
    uint32_t hr;
    if (fmt & 0x02) hr = rtc_dec(hreg, bin);
    else hr = (rtc_dec(hreg & ~0x80, bin) % 12U) + ((hreg & 0x80) ? 12U : 0U);

    uint32_t now = hr * 3600U + min * 60U + sec;
    uint32_t at = (now + secs) % 86400U;
    uint32_t ahr = at / 3600U;
    uint8_t hout;
    if (fmt & 0x02) hout = rtc_enc(ahr, bin);
    else hout = rtc_enc((ahr % 12U == 0) ? 12U : (ahr % 12U), bin) | ((ahr >= 12U) ? 0x80 : 0);

    uint8_t dout = (at < now) ? 0 : (uint8_t)(day & DAY_ALARM_MASK);
    cmos_write(0x01, rtc_enc(at % 60U, bin));
    cmos_write(0x03, rtc_enc((at / 60U) % 60U, bin));
    cmos_write(0x05, hout);
    cmos_write(DAY_ALARM, (uint8_t)((cmos_read(DAY_ALARM) & ~DAY_ALARM_MASK) | dout));
    (void)cmos_read(0x0C);
    cmos_write(0x0B, (uint8_t)(fmt | 0x20));
    return (cmos_read(0x0B) & 0x20) && ((cmos_read(DAY_ALARM) & DAY_ALARM_MASK) == dout)
        && (cmos_read(0x05) == hout);
}

static void do_s4_cycle(uint32_t wake_secs) {
    if (iopl(3) != 0) {
        perror("iopl(3)");
        return;
    }
    sync();
    /* Quiet stick & keyboard just like drossrst.c */
    kbc_drain();
    kbc_send(1, 0xF5);
    kbc_drain();
    uint8_t passed = 0;
    if (kbc_send(0, 0xFF)) kbc_read(&passed, 500);
    kbc_drain();

    int ok_alarm = rtc_set_alarm(wake_secs);
    outw(RTC_EVENT | WAKE_STATUS, PM1_STATUS);
    outw((uint16_t)(inw(PM1_ENABLE) | RTC_EVENT), PM1_ENABLE);
    int ok_wake = (inw(PM1_ENABLE) & RTC_EVENT) != 0;
    fprintf(stderr, "vaio-agent: S4 cycle (wake=%us alarm=%d wake_en=%d)\n",
            wake_secs, ok_alarm, ok_wake);
    fflush(stderr);
    usleep(200000);

    uint16_t kept = (uint16_t)(inw(PM1_CONTROL) & ~(SLEEP_TYPE_MASK | SLEEP_ENABLE));
    outw((uint16_t)(kept | (S4_TYPE << SLEEP_TYPE_SH)), PM1_CONTROL);
    outw((uint16_t)(kept | (S4_TYPE << SLEEP_TYPE_SH) | SLEEP_ENABLE), PM1_CONTROL);
    usleep(3000000);

    /* Fallback: 3-second ALi M7101 watchdog reset if S4 didn't power off */
    uint8_t dev, fn;
    if (find_ali_pmu(&dev, &fn)) {
        uint32_t cc = pci_read32(0, dev, fn, WDT_REG);
        uint32_t nw = (cc & ~(WDT_RESET_EN | 0xFFU)) | WDT_RESET_EN | WDT_SECONDS | 3U;
        pci_write32(0, dev, fn, WDT_REG, nw);
    }
    for (;;) sleep(1);
}

/* --- Boot status capture (CPUID + RDMSR + Pre-WDT regCC + WDT disarm) --- */

static char g_status[4096];

static void capture_boot_status(void) {
    uint32_t pre_wdt = 0xFFFFFFFFU;
    uint8_t pmu_dev = 0xFF, pmu_fn = 0xFF;
    if (iopl(3) == 0 && find_ali_pmu(&pmu_dev, &pmu_fn)) {
        pre_wdt = pci_read32(0, pmu_dev, pmu_fn, WDT_REG);
        /* Disarm ALi M7101 watchdog immediately so Linux stays up! */
        uint32_t disarmed = pre_wdt & ~(WDT_RESET_EN | 0xFFU);
        pci_write32(0, pmu_dev, pmu_fn, WDT_REG, disarmed);
    }

    uint32_t a, b, c, d;
    char vendor[13];
    cpuid_leaf(0x80860000U, &a, &b, &c, &d);
    memcpy(vendor + 0, &b, 4);
    memcpy(vendor + 4, &d, 4);
    memcpy(vendor + 8, &c, 4);
    vendor[12] = '\0';

    uint8_t raw[64];
    for (uint32_t i = 0; i < 4; i++) {
        cpuid_leaf(0x80860003U + i, &a, &b, &c, &d);
        memcpy(raw + i * 16 + 0, &a, 4);
        memcpy(raw + i * 16 + 4, &b, 4);
        memcpy(raw + i * 16 + 8, &c, 4);
        memcpy(raw + i * 16 + 12, &d, 4);
    }
    char disp[65];
    for (int i = 0; i < 64; i++) {
        if (raw[i] == 0) { disp[i] = '\0'; break; }
        disp[i] = (raw[i] >= 0x20 && raw[i] < 0x7F) ? (char)raw[i] : '.';
    }
    disp[64] = '\0';

    char hex[129];
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 64; i++) {
        hex[i * 2] = hx[raw[i] >> 4];
        hex[i * 2 + 1] = hx[raw[i] & 0xF];
    }
    hex[128] = '\0';

    uint64_t msr_c0de = 0;
    int msr_ok = (read_msr_safe(0x8086C0DEU, &msr_c0de) == 0);

    static const char exp_fib[64] = "20020207 23:55 ZERO-FLASH fib(20) = 6765!";
    static const char exp_s1[64]  = "20020207 23:55 ZERO-FLASH STAGE1 RV32!";
    int match_fib = (memcmp(raw, exp_fib, 64) == 0);
    int match_s1  = (memcmp(raw, exp_s1, 64) == 0);

    snprintf(g_status, sizeof(g_status),
             "cpuid_vendor=%s\n"
             "cpuid_info=%s\n"
             "cpuid_hex=%s\n"
             "match_fib=%d\n"
             "match_stage1=%d\n"
             "pre_wdt_regcc=0x%08X\n"
             "pmu_dev=0x%02X\n"
             "rdmsr_8086c0de_ok=%d\n"
             "rdmsr_8086c0de_eax=0x%08X\n"
             "rdmsr_8086c0de_edx=0x%08X\n",
             vendor, disp, hex, match_fib, match_s1,
             pre_wdt, pmu_dev, msr_ok,
             (uint32_t)(msr_c0de & 0xFFFFFFFFU),
             (uint32_t)(msr_c0de >> 32));

    FILE *fp = fopen("/tmp/boot_status.txt", "w");
    if (fp) { fputs(g_status, fp); fclose(fp); }
    fputs("=== VAIO NETBOOT STATUS ===\n", stdout);
    fputs(g_status, stdout);
    fflush(stdout);
}

/* --- GRUB2 1024-byte grubenv updater on /dev/sda1 (ntfs3) --- */

struct kv { char k[64]; char v[256]; };

static int update_grubenv_file(const char *path, const struct kv *updates, int nupd) {
    char buf[1025];
    struct kv items[64];
    int nitems = 0;

    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        ssize_t r = read(fd, buf, 1024);
        close(fd);
        if (r > 0) {
            buf[r] = '\0';
            char *p = buf;
            while (*p) {
                char *nl = strchr(p, '\n');
                if (nl) *nl = '\0';
                if (*p && *p != '#') {
                    char *eq = strchr(p, '=');
                    if (eq && nitems < 64) {
                        *eq = '\0';
                        snprintf(items[nitems].k, sizeof(items[nitems].k), "%s", p);
                        snprintf(items[nitems].v, sizeof(items[nitems].v), "%s", eq + 1);
                        nitems++;
                    }
                }
                if (!nl) break;
                p = nl + 1;
            }
        }
    }

    for (int u = 0; u < nupd; u++) {
        int found = 0;
        for (int i = 0; i < nitems; i++) {
            if (strcmp(items[i].k, updates[u].k) == 0) {
                snprintf(items[i].v, sizeof(items[i].v), "%s", updates[u].v);
                found = 1;
                break;
            }
        }
        if (!found && nitems < 64) {
            items[nitems++] = updates[u];
        }
    }

    char out[1024];
    int pos = snprintf(out, sizeof(out), "# GRUB Environment Block\n");
    for (int i = 0; i < nitems; i++) {
        pos += snprintf(out + pos, sizeof(out) - (size_t)pos, "%s=%s\n", items[i].k, items[i].v);
        if (pos >= 1024) return -1;
    }
    memset(out + pos, '#', (size_t)(1024 - pos));

    /* Write IN-PLACE (no rename/unlink) so NTFS clusters never move */
    fd = open(path, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) return -1;
    ssize_t w = write(fd, out, 1024);
    fsync(fd);
    close(fd);
    return (w == 1024) ? 0 : -1;
}

static int mount_c(void) {
    mkdir("/mnt", 0755);
    mkdir("/mnt/c", 0755);
    if (mount("/dev/sda1", "/mnt/c", "ntfs3", 0, "force") == 0) return 0;
    if (mount("/dev/sda1", "/mnt/c", "ntfs3", 0, "") == 0) return 0;
    return -1;
}

static void unmount_c(void) {
    sync();
    umount("/mnt/c");
    sync();
}

static void url_param(const char *query, const char *key, char *out, size_t outsz) {
    out[0] = '\0';
    if (!query) return;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') {
            p += klen + 1;
            size_t j = 0;
            while (*p && *p != '&' && j + 1 < outsz) {
                if (*p == '%' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2])) {
                    char h[3] = { p[1], p[2], 0 };
                    out[j++] = (char)strtol(h, NULL, 16);
                    p += 3;
                } else if (*p == '+') {
                    out[j++] = ' ';
                    p++;
                } else {
                    out[j++] = *p++;
                }
            }
            out[j] = '\0';
            return;
        }
        const char *amp = strchr(p, '&');
        if (!amp) break;
        p = amp + 1;
    }
}

static void send_resp(int fd, const char *code, const char *body) {
    char hdr[512];
    int blen = (int)strlen(body);
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %s\r\nContent-Type: text/plain\r\n"
                        "Content-Length: %d\r\nConnection: close\r\n\r\n",
                        code, blen);
    (void)write(fd, hdr, (size_t)hlen);
    (void)write(fd, body, (size_t)blen);
}

static int read_exact(int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, buf + got, len - got);
        if (n <= 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static void serve_http(int port) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = INADDR_ANY;
    if (bind(srv, (struct sockaddr *)&sa, sizeof(sa)) < 0) { perror("bind"); return; }
    if (listen(srv, 4) < 0) { perror("listen"); return; }
    fprintf(stderr, "vaio-agent: listening on 0.0.0.0:%d\n", port);

    for (;;) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) continue;

        char hdr[4096];
        size_t hgot = 0;
        char *hend = NULL;
        while (hgot + 1 < sizeof(hdr)) {
            ssize_t n = read(c, hdr + hgot, sizeof(hdr) - 1 - hgot);
            if (n <= 0) break;
            hgot += (size_t)n;
            hdr[hgot] = '\0';
            hend = strstr(hdr, "\r\n\r\n");
            if (hend) break;
        }
        if (!hend) { close(c); continue; }

        size_t hdr_len = (size_t)(hend + 4 - hdr);
        size_t body_in_hdr = hgot - hdr_len;

        char method[16] = {0}, target[512] = {0};
        sscanf(hdr, "%15s %511s", method, target);
        char *q = strchr(target, '?');
        if (q) *q++ = '\0';

        size_t clen = 0;
        for (char *p = hdr; p < hend; p++) {
            if (strncasecmp(p, "Content-Length:", 15) == 0) {
                clen = (size_t)strtoul(p + 15, NULL, 10);
                break;
            }
        }

        if (strcmp(method, "GET") == 0 && strcmp(target, "/status") == 0) {
            send_resp(c, "200 OK", g_status);
            close(c);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/stage-cycle") == 0) {
            if (clen == 0 || clen > 32U * 1024U * 1024U) {
                send_resp(c, "400 Bad Request", "invalid content-length\n");
                close(c);
                continue;
            }
            uint8_t *elf = malloc(clen);
            if (!elf) {
                send_resp(c, "500 Internal Server Error", "oom\n");
                close(c);
                continue;
            }
            size_t take = body_in_hdr < clen ? body_in_hdr : clen;
            if (take) memcpy(elf, hend + 4, take);
            if (take < clen && read_exact(c, elf + take, clen - take) != 0) {
                free(elf);
                send_resp(c, "400 Bad Request", "short body\n");
                close(c);
                continue;
            }

            char p_once[16], p_next[32], p_args[128], p_wdt[32], p_wake[16];
            url_param(q, "once", p_once, sizeof(p_once));
            url_param(q, "next", p_next, sizeof(p_next));
            url_param(q, "args", p_args, sizeof(p_args));
            url_param(q, "wdt",  p_wdt,  sizeof(p_wdt));
            url_param(q, "wake", p_wake, sizeof(p_wake));
            if (!p_once[0]) strcpy(p_once, "2");
            if (!p_next[0]) strcpy(p_next, "netboot");
            if (!p_args[0]) strcpy(p_args, "mode=vliw-hello");
            uint32_t wake_s = p_wake[0] ? (uint32_t)atoi(p_wake) : 8U;
            if (wake_s < 4U || wake_s > 60U) wake_s = 8U;

            if (mount_c() != 0) {
                char msg[128];
                snprintf(msg, sizeof(msg), "mount /dev/sda1 failed: %s\n", strerror(errno));
                free(elf);
                send_resp(c, "500 Internal Server Error", msg);
                close(c);
                continue;
            }

            int kfd = open("/mnt/c/dross/kit.kernel", O_WRONLY | O_CREAT | O_TRUNC, 0644);
            int werr = 0;
            if (kfd < 0) {
                werr = errno;
            } else {
                size_t off = 0;
                while (off < clen) {
                    ssize_t w = write(kfd, elf + off, clen - off);
                    if (w <= 0) { werr = errno; break; }
                    off += (size_t)w;
                }
                fsync(kfd);
                close(kfd);
            }
            free(elf);

            struct kv upd[5] = {
                { "dross_once", "" },
                { "dross_next", "" },
                { "dross_args", "" },
                { "dross_watchdog", "" },
                { "dross_kernel", "kit.kernel" },
            };
            snprintf(upd[0].v, sizeof(upd[0].v), "%s", p_once);
            snprintf(upd[1].v, sizeof(upd[1].v), "%s", p_next);
            snprintf(upd[2].v, sizeof(upd[2].v), "%s", p_args);
            snprintf(upd[3].v, sizeof(upd[3].v), "%s", p_wdt);

            int gerr = (werr == 0) ? update_grubenv_file("/mnt/c/dross/grubenv", upd, 5) : -1;
            unmount_c();

            if (werr != 0 || gerr != 0) {
                char msg[128];
                snprintf(msg, sizeof(msg), "write failed werr=%d gerr=%d\n", werr, gerr);
                send_resp(c, "500 Internal Server Error", msg);
                close(c);
                continue;
            }

            char ok[256];
            snprintf(ok, sizeof(ok),
                     "staged %zu bytes (once=%s next=%s args=%s wdt=%s); cycling S4 wake=%us\n",
                     clen, p_once, p_next, p_args, p_wdt, wake_s);
            send_resp(c, "200 OK", ok);
            close(c);
            do_s4_cycle(wake_s);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/boot-xp") == 0) {
            if (mount_c() != 0) {
                send_resp(c, "500 Internal Server Error", "mount /dev/sda1 failed\n");
                close(c);
                continue;
            }
            struct kv upd[2] = {
                { "dross_once", "0" },
                { "dross_next", "xp" },
            };
            int gerr = update_grubenv_file("/mnt/c/dross/grubenv", upd, 2);
            unmount_c();
            if (gerr != 0) {
                send_resp(c, "500 Internal Server Error", "grubenv update failed\n");
                close(c);
                continue;
            }
            send_resp(c, "200 OK", "dross_next=xp set; cycling S4 -> Windows XP\n");
            close(c);
            do_s4_cycle(8U);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/set-default") == 0) {
            char val[32];
            url_param(q, "val", val, sizeof(val));
            if (!val[0]) {
                send_resp(c, "400 Bad Request", "missing val=\n");
                close(c);
                continue;
            }
            if (mount_c() != 0) {
                send_resp(c, "500 Internal Server Error", "mount /dev/sda1 failed\n");
                close(c);
                continue;
            }
            struct kv upd[1] = { { "dross_default", "" } };
            snprintf(upd[0].v, sizeof(upd[0].v), "%s", val);
            int gerr = update_grubenv_file("/mnt/c/dross/grubenv", upd, 1);
            unmount_c();
            send_resp(c, gerr == 0 ? "200 OK" : "500 Internal Server Error",
                      gerr == 0 ? "updated dross_default\n" : "grubenv update failed\n");
            close(c);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/s4-cycle") == 0) {
            send_resp(c, "200 OK", "cycling S4 wake=8s\n");
            close(c);
            do_s4_cycle(8U);
            continue;
        }

        send_resp(c, "404 Not Found", "endpoints: GET /status, POST /stage-cycle, POST /boot-xp, POST /set-default, POST /s4-cycle\n");
        close(c);
    }
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "s4-cycle") == 0) {
        uint32_t s = (argc >= 3) ? (uint32_t)atoi(argv[2]) : 8U;
        do_s4_cycle(s);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "serve") == 0) {
        FILE *fp = fopen("/tmp/boot_status.txt", "r");
        if (fp) {
            size_t n = fread(g_status, 1, sizeof(g_status) - 1, fp);
            g_status[n] = '\0';
            fclose(fp);
        } else {
            capture_boot_status();
        }
        serve_http(8099);
        return 0;
    }
    capture_boot_status();
    if (argc >= 2 && strcmp(argv[1], "status") == 0) {
        return 0;
    }
    serve_http(8099);
    return 0;
}
