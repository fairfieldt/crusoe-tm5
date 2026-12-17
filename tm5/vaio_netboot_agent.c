/*
 * Hardened static i586 netboot agent for Sony VAIO PCG-C1MSX (Transmeta Crusoe TM5800).
 *
 * Runs from our 6-second Linux 6.12.20 initramfs (OHCI + AX88179 USB Ethernet,
 * point-to-point cable 192.168.77.2/24). Eliminates Windows XP from the VLIW / RV32
 * CMS iteration loop:
 *
 *   - Captures ALi M7101 00:11.0:CC (Pre-WDT regCC), disarms WDT with readback verify,
 *     reads CPUID 0x80860000..06 and RDMSR 0x8086C0DE (Stage-1 magic), and serves them
 *     at GET /status.
 *   - POST /stage-cycle?once=2&next=netboot&args=mode=vliw-hello validates the Multiboot1
 *     ELF32 payload and allowlisted GRUB parameters, mounts /dev/sda1 cleanly with ntfs3
 *     (never force-mounting a dirty volume), writes kit.kernel.new + fsync + atomic rename,
 *     updates existing 1024-byte grubenv in place (O_RDWR, never O_CREAT) + fsync, verifies
 *     umount succeeds before cycling, and executes an ACPI S4 + RTC alarm cold-start cycle
 *     (aborting cleanly instead of powering off if RTC/wake verification fails).
 *   - POST /boot-xp returns cleanly to Windows XP on demand.
 *   - Binds specifically to the direct-cable IP (192.168.77.2, or VAIO_BIND_IP), enforces
 *     socket timeouts, ignores SIGPIPE, and checks X-Vaio-Token when VAIO_AGENT_TOKEN is set.
 *
 * Build (on voyage):
 *   zig cc -target x86-linux-musl -mcpu=i586 -static -O2 -Wall -Wextra \
 *     -o vaio-agent vaio_netboot_agent.c
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/io.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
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

/* --- Proven ACPI S4 + RTC alarm cold-start cycle (hardened from drossrst.c) --- */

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
    uint8_t sout = rtc_enc(at % 60U, bin);
    uint8_t mout = rtc_enc((at / 60U) % 60U, bin);
    cmos_write(0x01, sout);
    cmos_write(0x03, mout);
    cmos_write(0x05, hout);
    cmos_write(DAY_ALARM, (uint8_t)((cmos_read(DAY_ALARM) & ~DAY_ALARM_MASK) | dout));
    (void)cmos_read(0x0C);
    cmos_write(0x0B, (uint8_t)(fmt | 0x20));
    return (cmos_read(0x0B) & 0x20)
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

static int do_s4_cycle(uint32_t wake_secs) {
    if (iopl(3) != 0) {
        perror("iopl(3)");
        return -1;
    }
    /* Verify ACPI mode (PM1a_CNT bit 0 = SCI_EN) is active before entering S4! */
    if ((inw(PM1_CONTROL) & 1U) == 0U) {
        fprintf(stderr, "vaio-agent: ABORTING S4 because SCI_EN=0 (PM1_CONTROL=0x%04x)!\n",
                inw(PM1_CONTROL));
        return -1;
    }
    /* Quiesce disks & USB OHCI/EHCI drivers before entering S4 */
    sync();
    unbind_pci_driver_all("/sys/bus/pci/drivers/ohci-pci");
    unbind_pci_driver_all("/sys/bus/pci/drivers/ehci-pci");
    sync();
    usleep(200000);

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

    /* CRITICAL safety gate: NEVER power off into S4 unless BOTH RTC alarm & wake_en verified! */
    if (!ok_alarm || !ok_wake) {
        fprintf(stderr, "vaio-agent: ABORTING S4 power-off because alarm=%d wake_en=%d!\n",
                ok_alarm, ok_wake);
        return -1;
    }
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

/* --- Boot status capture (CPUID + RDMSR + Pre-WDT regCC + verified WDT disarm) --- */

static char g_status[4096];

static void capture_boot_status(void) {
    uint32_t pre_wdt = 0xFFFFFFFFU;
    uint32_t post_wdt = 0xFFFFFFFFU;
    int wdt_disarm_ok = 0;
    uint8_t pmu_dev = 0xFF, pmu_fn = 0xFF;
    if (iopl(3) == 0 && find_ali_pmu(&pmu_dev, &pmu_fn)) {
        pre_wdt = pci_read32(0, pmu_dev, pmu_fn, WDT_REG);
        uint32_t disarmed = pre_wdt & ~(WDT_RESET_EN | 0xFFU);
        pci_write32(0, pmu_dev, pmu_fn, WDT_REG, disarmed);
        post_wdt = pci_read32(0, pmu_dev, pmu_fn, WDT_REG);
        wdt_disarm_ok = ((post_wdt & (WDT_RESET_EN | 0xFFU)) == 0U);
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
             "post_wdt_regcc=0x%08X\n"
             "wdt_disarm_ok=%d\n"
             "pmu_dev=0x%02X\n"
             "rdmsr_8086c0de_ok=%d\n"
             "rdmsr_8086c0de_eax=0x%08X\n"
             "rdmsr_8086c0de_edx=0x%08X\n",
             vendor, disp, hex, match_fib, match_s1,
             pre_wdt, post_wdt, wdt_disarm_ok, pmu_dev, msr_ok,
             (uint32_t)(msr_c0de & 0xFFFFFFFFU),
             (uint32_t)(msr_c0de >> 32));

    FILE *fp = fopen("/tmp/boot_status.txt", "w");
    if (fp) { fputs(g_status, fp); fclose(fp); }
    fputs("=== VAIO NETBOOT STATUS ===\n", stdout);
    fputs(g_status, stdout);
    fflush(stdout);
}

/* --- Strict in-place GRUB2 1024-byte grubenv updater on /dev/sda1 (clean ntfs3 only) --- */

struct kv { char k[64]; char v[256]; };

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static int valid_grub_val(const char *s, size_t maxlen, int allow_space) {
    size_t n = strlen(s);
    if (n > maxlen) return 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char ch = (unsigned char)s[i];
        if (isalnum(ch) || ch == '_' || ch == '-' || ch == '.' || ch == '=') continue;
        if (allow_space && ch == ' ') continue;
        return 0;
    }
    return 1;
}

static int valid_multiboot_elf32(const uint8_t *elf, size_t len) {
    if (len < 64 || elf[0] != 0x7F || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') {
        return 0;
    }
    if (elf[4] != 1 || elf[5] != 1) return 0; /* ELFCLASS32, ELFDATA2LSB */
    size_t lim = len < 8192 ? len : 8192;
    for (size_t off = 0; off + 12 <= lim; off += 4) {
        uint32_t m, f, chk;
        memcpy(&m, elf + off, 4);
        memcpy(&f, elf + off + 4, 4);
        memcpy(&chk, elf + off + 8, 4);
        if (m == 0x1BADB002U && (uint32_t)(m + f + chk) == 0U) return 1;
    }
    return 0;
}

static int update_grubenv_inplace(const char *path, const struct kv *updates, int nupd) {
    /* Require an existing, valid, exactly 1024-byte grubenv; NEVER O_CREAT! */
    int fd = open(path, O_RDWR);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size != 1024) {
        close(fd);
        return -1;
    }

    char buf[1025];
    size_t got = 0;
    while (got < 1024) {
        ssize_t r = read(fd, buf + got, 1024 - got);
        if (r <= 0) { close(fd); return -1; }
        got += (size_t)r;
    }
    buf[1024] = '\0';

    static const char magic[] = "# GRUB Environment Block\n";
    if (strncmp(buf, magic, sizeof(magic) - 1) != 0) {
        close(fd);
        return -1;
    }

    struct kv items[64];
    int nitems = 0;
    char *p = buf + (sizeof(magic) - 1);
    while (*p) {
        char *nl = strchr(p, '\n');
        if (nl) *nl = '\0';
        if (*p && *p != '#') {
            char *eq = strchr(p, '=');
            if (!eq || nitems >= 64) { close(fd); return -1; }
            *eq = '\0';
            if (strlen(p) >= sizeof(items[0].k) || strlen(eq + 1) >= sizeof(items[0].v)) {
                close(fd);
                return -1;
            }
            strcpy(items[nitems].k, p);
            strcpy(items[nitems].v, eq + 1);
            nitems++;
        }
        if (!nl) break;
        p = nl + 1;
    }

    for (int u = 0; u < nupd; u++) {
        int found = 0;
        for (int i = 0; i < nitems; i++) {
            if (strcmp(items[i].k, updates[u].k) == 0) {
                if (strlen(updates[u].v) >= sizeof(items[i].v)) { close(fd); return -1; }
                strcpy(items[i].v, updates[u].v);
                found = 1;
                break;
            }
        }
        if (!found) {
            if (nitems >= 64) { close(fd); return -1; }
            items[nitems++] = updates[u];
        }
    }

    char out[1024];
    int pos = snprintf(out, sizeof(out), "%s", magic);
    if (pos < 0 || pos >= 1024) { close(fd); return -1; }
    for (int i = 0; i < nitems; i++) {
        int n = snprintf(out + pos, sizeof(out) - (size_t)pos, "%s=%s\n", items[i].k, items[i].v);
        if (n < 0 || pos + n > 1024) { close(fd); return -1; }
        pos += n;
    }
    if (pos < 1024) memset(out + pos, '#', (size_t)(1024 - pos));

    if (lseek(fd, 0, SEEK_SET) != 0) { close(fd); return -1; }
    if (write_all(fd, out, 1024) != 0 || fsync(fd) != 0) { close(fd); return -1; }
    if (close(fd) != 0) return -1;
    return 0;
}

static int mount_c_clean(void) {
    mkdir("/mnt", 0755);
    mkdir("/mnt/c", 0755);
    /* NEVER pass "force" to ntfs3: refuse to mount a dirty NTFS volume! */
    return mount("/dev/sda1", "/mnt/c", "ntfs3", 0, "");
}

static int unmount_c_verified(void) {
    sync();
    for (int attempt = 0; attempt < 5; attempt++) {
        if (umount("/mnt/c") == 0) {
            sync();
            return 0;
        }
        usleep(100000);
    }
    return -1;
}

static int fsync_dir(const char *dir) {
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return -1;
    int r = fsync(dfd);
    close(dfd);
    return r;
}

static int url_param_strict(const char *query, const char *key, char *out, size_t outsz, int *present) {
    out[0] = '\0';
    *present = 0;
    if (!query) return 0;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') {
            *present = 1;
            p += klen + 1;
            size_t j = 0;
            while (*p && *p != '&') {
                char ch;
                if (*p == '%') {
                    if (!isxdigit((unsigned char)p[1]) || !isxdigit((unsigned char)p[2])) return -1;
                    char h[3] = { p[1], p[2], 0 };
                    ch = (char)strtol(h, NULL, 16);
                    p += 3;
                } else if (*p == '+') {
                    ch = ' ';
                    p++;
                } else {
                    ch = *p++;
                }
                if (ch == '\0' || ch == '\r' || ch == '\n') return -1;
                if (j + 1 >= outsz) return -1; /* reject truncation */
                out[j++] = ch;
            }
            out[j] = '\0';
            return 0;
        }
        const char *amp = strchr(p, '&');
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

static void send_resp(int fd, const char *code, const char *body) {
    char hdr[512];
    size_t blen = strlen(body);
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %s\r\nContent-Type: text/plain\r\n"
                        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                        code, blen);
    if (hlen > 0) (void)write_all(fd, hdr, (size_t)hlen);
    (void)write_all(fd, body, blen);
}

static int read_exact(int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, buf + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static int parse_headers(const char *hdr, const char *hend, size_t *out_clen,
                         const char *expected_tok, int *tok_ok) {
    *out_clen = 0;
    *tok_ok = (expected_tok == NULL || expected_tok[0] == '\0');
    int seen_clen = 0;

    /* Skip request line */
    const char *line = strstr(hdr, "\r\n");
    if (!line) return -1;
    line += 2;

    while (line < hend) {
        const char *eol = strstr(line, "\r\n");
        if (!eol || eol > hend) break;
        size_t llen = (size_t)(eol - line);
        if (llen == 0) break;

        if (llen >= 18 && strncasecmp(line, "Transfer-Encoding:", 18) == 0) {
            return -1; /* reject chunked / TE smuggling */
        }
        if (llen >= 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            if (seen_clen) return -1; /* reject duplicate Content-Length */
            const char *v = line + 15;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if (v == eol) return -1;
            size_t val = 0;
            while (v < eol && isdigit((unsigned char)*v)) {
                size_t d = (size_t)(*v - '0');
                if (val > (SIZE_MAX - d) / 10U) return -1;
                val = val * 10U + d;
                v++;
            }
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if (v != eol) return -1;
            *out_clen = val;
            seen_clen = 1;
        }
        if (expected_tok && expected_tok[0] && llen >= 13 &&
            strncasecmp(line, "X-Vaio-Token:", 13) == 0) {
            const char *v = line + 13;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            const char *ve = eol;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t tlen = strlen(expected_tok);
            if ((size_t)(ve - v) == tlen && memcmp(v, expected_tok, tlen) == 0) {
                *tok_ok = 1;
            }
        }
        line = eol + 2;
    }
    return 0;
}

static void serve_http(int port) {
    signal(SIGPIPE, SIG_IGN);

    const char *bind_ip = getenv("VAIO_BIND_IP");
    if (!bind_ip || !bind_ip[0]) bind_ip = "192.168.77.2";
    const char *token = getenv("VAIO_AGENT_TOKEN");

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); return; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_ip, &sa.sin_addr) != 1 ||
        bind(srv, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        /* Fallback to loopback only (never 0.0.0.0) if cable IP isn't assigned yet */
        fprintf(stderr, "vaio-agent: bind(%s:%d) failed (%s), falling back to 127.0.0.1\n",
                bind_ip, port, strerror(errno));
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(srv, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
            perror("bind fallback");
            close(srv);
            return;
        }
    }
    if (listen(srv, 4) < 0) { perror("listen"); close(srv); return; }
    fprintf(stderr, "vaio-agent: listening on %s:%d\n", bind_ip, port);

    for (;;) {
        int c = accept(srv, NULL, NULL);
        if (c < 0) continue;

        struct timeval tv = { .tv_sec = 15, .tv_usec = 0 };
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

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
        if (sscanf(hdr, "%15s %511s", method, target) != 2) {
            send_resp(c, "400 Bad Request", "bad request line\n");
            close(c);
            continue;
        }
        char *q = strchr(target, '?');
        if (q) *q++ = '\0';

        size_t clen = 0;
        int tok_ok = 0;
        if (parse_headers(hdr, hend, &clen, token, &tok_ok) != 0) {
            send_resp(c, "400 Bad Request", "invalid headers\n");
            close(c);
            continue;
        }

        if (strcmp(method, "GET") == 0 && strcmp(target, "/status") == 0) {
            send_resp(c, "200 OK", g_status);
            close(c);
            continue;
        }

        if (!tok_ok) {
            send_resp(c, "403 Forbidden", "missing or invalid X-Vaio-Token\n");
            close(c);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/stage-cycle") == 0) {
            if (clen < 64 || clen > 24U * 1024U * 1024U) {
                send_resp(c, "400 Bad Request", "invalid content-length\n");
                close(c);
                continue;
            }
            if (iopl(3) != 0) {
                send_resp(c, "500 Internal Server Error", "iopl(3) unavailable\n");
                close(c);
                continue;
            }

            char p_once[16], p_next[32], p_args[128], p_wdt[32], p_wake[16];
            int h_once, h_next, h_args, h_wdt, h_wake;
            if (url_param_strict(q, "once", p_once, sizeof(p_once), &h_once) != 0 ||
                url_param_strict(q, "next", p_next, sizeof(p_next), &h_next) != 0 ||
                url_param_strict(q, "args", p_args, sizeof(p_args), &h_args) != 0 ||
                url_param_strict(q, "wdt",  p_wdt,  sizeof(p_wdt),  &h_wdt)  != 0 ||
                url_param_strict(q, "wake", p_wake, sizeof(p_wake), &h_wake) != 0) {
                send_resp(c, "400 Bad Request", "invalid query encoding\n");
                close(c);
                continue;
            }
            if (!h_once) strcpy(p_once, "2");
            if (!h_next) strcpy(p_next, "netboot");
            if (!h_args) strcpy(p_args, "mode=vliw-hello");
            if (!h_wdt)  p_wdt[0] = '\0';

            /* Strict allowlists for every GRUB parameter */
            if (strcmp(p_once, "0") != 0 && strcmp(p_once, "1") != 0 && strcmp(p_once, "2") != 0) {
                send_resp(c, "400 Bad Request", "once must be 0, 1, or 2\n");
                close(c);
                continue;
            }
            if (strcmp(p_next, "") != 0 && strcmp(p_next, "xp") != 0 && strcmp(p_next, "netboot") != 0) {
                send_resp(c, "400 Bad Request", "next must be '', xp, or netboot\n");
                close(c);
                continue;
            }
            if (!valid_grub_val(p_args, 96, 1) || !valid_grub_val(p_wdt, 16, 0)) {
                send_resp(c, "400 Bad Request", "args/wdt failed allowlist\n");
                close(c);
                continue;
            }
            uint32_t wake_s = h_wake ? (uint32_t)atoi(p_wake) : 8U;
            if (wake_s < 4U || wake_s > 60U) wake_s = 8U;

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
            if (!valid_multiboot_elf32(elf, clen)) {
                free(elf);
                send_resp(c, "400 Bad Request", "payload is not a valid Multiboot1 ELF32\n");
                close(c);
                continue;
            }

            if (mount_c_clean() != 0) {
                char msg[160];
                snprintf(msg, sizeof(msg), "clean ntfs3 mount /dev/sda1 failed: %s\n", strerror(errno));
                free(elf);
                send_resp(c, "500 Internal Server Error", msg);
                close(c);
                continue;
            }

            /* Stage kernel atomically via kit.kernel.new -> fsync -> rename -> fsync dir */
            int werr = 0;
            int kfd = open("/mnt/c/dross/kit.kernel.new", O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (kfd < 0) {
                werr = errno;
            } else {
                if (write_all(kfd, elf, clen) != 0 || fsync(kfd) != 0) werr = errno;
                if (close(kfd) != 0 && werr == 0) werr = errno;
                if (werr == 0 && rename("/mnt/c/dross/kit.kernel.new", "/mnt/c/dross/kit.kernel") != 0) {
                    werr = errno;
                }
                if (werr == 0) (void)fsync_dir("/mnt/c/dross");
                if (werr != 0) (void)unlink("/mnt/c/dross/kit.kernel.new");
            }
            free(elf);

            struct kv upd[5] = {
                { "dross_once", "" },
                { "dross_next", "" },
                { "dross_args", "" },
                { "dross_watchdog", "" },
                { "dross_kernel", "kit.kernel" },
            };
            strcpy(upd[0].v, p_once);
            strcpy(upd[1].v, p_next);
            strcpy(upd[2].v, p_args);
            strcpy(upd[3].v, p_wdt);

            int gerr = (werr == 0) ? update_grubenv_inplace("/mnt/c/dross/grubenv", upd, 5) : -1;
            int uerr = unmount_c_verified();

            if (werr != 0 || gerr != 0 || uerr != 0) {
                char msg[160];
                snprintf(msg, sizeof(msg),
                         "stage failed (werr=%d gerr=%d uerr=%d); NOT cycling\n",
                         werr, gerr, uerr);
                send_resp(c, "500 Internal Server Error", msg);
                close(c);
                continue;
            }

            char ok[256];
            snprintf(ok, sizeof(ok),
                     "staged %zu bytes atomically (once=%s next=%s args=%s wdt=%s); cycling S4 wake=%us\n",
                     clen, p_once, p_next, p_args, p_wdt, wake_s);
            send_resp(c, "200 OK", ok);
            close(c);
            if (do_s4_cycle(wake_s) != 0) {
                fprintf(stderr, "vaio-agent: S4 cycle aborted; remaining online for recovery\n");
            }
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/boot-xp") == 0) {
            if (iopl(3) != 0 || mount_c_clean() != 0) {
                send_resp(c, "500 Internal Server Error", "iopl or clean mount /dev/sda1 failed\n");
                close(c);
                continue;
            }
            struct kv upd[2] = {
                { "dross_once", "0" },
                { "dross_next", "xp" },
            };
            int gerr = update_grubenv_inplace("/mnt/c/dross/grubenv", upd, 2);
            int uerr = unmount_c_verified();
            if (gerr != 0 || uerr != 0) {
                send_resp(c, "500 Internal Server Error", "grubenv update or umount failed\n");
                close(c);
                continue;
            }
            send_resp(c, "200 OK", "dross_next=xp set; cycling S4 -> Windows XP\n");
            close(c);
            (void)do_s4_cycle(8U);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/set-default") == 0) {
            char val[32];
            int has_val = 0;
            if (url_param_strict(q, "val", val, sizeof(val), &has_val) != 0 ||
                !has_val || (strcmp(val, "xp") != 0 && strcmp(val, "netboot") != 0)) {
                send_resp(c, "400 Bad Request", "val must be xp or netboot\n");
                close(c);
                continue;
            }
            if (mount_c_clean() != 0) {
                send_resp(c, "500 Internal Server Error", "clean mount /dev/sda1 failed\n");
                close(c);
                continue;
            }
            struct kv upd[1] = { { "dross_default", "" } };
            strcpy(upd[0].v, val);
            int gerr = update_grubenv_inplace("/mnt/c/dross/grubenv", upd, 1);
            int uerr = unmount_c_verified();
            send_resp(c, (gerr == 0 && uerr == 0) ? "200 OK" : "500 Internal Server Error",
                      (gerr == 0 && uerr == 0) ? "updated dross_default\n" : "update or umount failed\n");
            close(c);
            continue;
        }

        if (strcmp(method, "POST") == 0 && strcmp(target, "/s4-cycle") == 0) {
            if (iopl(3) != 0) {
                send_resp(c, "500 Internal Server Error", "iopl(3) unavailable\n");
                close(c);
                continue;
            }
            send_resp(c, "200 OK", "cycling S4 wake=8s\n");
            close(c);
            (void)do_s4_cycle(8U);
            continue;
        }

        send_resp(c, "404 Not Found", "endpoints: GET /status, POST /stage-cycle, POST /boot-xp, POST /set-default, POST /s4-cycle\n");
        close(c);
    }
}

static int cmd_wait_net(int max_secs) {
    struct timeval tv;
    for (int s = 0; s < max_secs * 2; s++) {
        DIR *d = opendir("/sys/class/net");
        if (d) {
            struct dirent *de;
            char best[64] = {0};
            while ((de = readdir(d)) != NULL) {
                if (de->d_name[0] == '.') continue;
                char p[256], buf[64];
                snprintf(p, sizeof(p), "/sys/class/net/%s/type", de->d_name);
                FILE *f = fopen(p, "r");
                if (!f) continue;
                int t = 0;
                if (fscanf(f, "%d", &t) != 1 || t != 1) { fclose(f); continue; }
                fclose(f);
                /* Prefer the direct-cable AX88179/CDC-NCM NIC (f8:e4:3b:ea:49:bb or eth0) */
                snprintf(p, sizeof(p), "/sys/class/net/%s/address", de->d_name);
                f = fopen(p, "r");
                buf[0] = '\0';
                if (f) {
                    if (fgets(buf, sizeof(buf), f)) {}
                    fclose(f);
                }
                if (strncasecmp(buf, "f8:e4:3b:ea:49:bb", 17) == 0) {
                    char matched[64];
                    snprintf(matched, sizeof(matched), "%s", de->d_name);
                    closedir(d);
                    printf("%s\n", matched);
                    return 0;
                }
                if (!best[0]) snprintf(best, sizeof(best), "%s", de->d_name);
            }
            closedir(d);
            /* If we found a non-matching Ethernet iface and waited >= 6s, return it */
            if (best[0] && s >= 12) {
                printf("%s\n", best);
                return 0;
            }
        }
        tv.tv_sec = 0;
        tv.tv_usec = 500000;
        (void)select(0, NULL, NULL, NULL, &tv);
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "wait-net") == 0) {
        int s = (argc >= 3) ? atoi(argv[2]) : 25;
        return cmd_wait_net(s);
    }
    if (argc >= 2 && strcmp(argv[1], "s4-cycle") == 0) {
        uint32_t s = (argc >= 3) ? (uint32_t)atoi(argv[2]) : 8U;
        return (do_s4_cycle(s) == 0) ? 0 : 1;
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
