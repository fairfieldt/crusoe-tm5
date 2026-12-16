/* SPDX-License-Identifier: GPL-3.0-or-later */
/* AWS EC2 F2 (`f2.6xlarge` VU47P) Linux Host Loader & Live COM1 Console for Crusoe TM5.
 *
 * Loads Stage-2 native TM5 VLIW CMS + RV32GC Linux kernel + initrd + FDT into AWS F2 DDR4
 * via XDMA (`/dev/xdma0_h2c_0`), configures `tm5_axi_top` over AppPF OCL BAR0 (`fpga_pci`),
 * starts TM5 execution, streams the hardware 256-byte COM1 (`0x03F8`) TX FIFO live to stdout,
 * and reports final hardware performance counters (bundles, commits, cycles, MHz, L1I/L1D).
 *
 * Build on AWS EC2 F2 instance:
 *   gcc -O2 -Wall -Wextra tm5_f2_boot.c -lfpga_mgmt -o tm5_f2_boot
 *
 * Offline syntax/compile check on macOS/Linux without AWS SDK:
 *   cc -O2 -Wall -Wextra -DMOCK_AWS_FPGA tm5_f2_boot.c -o /tmp/tm5_f2_boot_mock
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef MOCK_AWS_FPGA
typedef int pci_bar_handle_t;
#define FPGA_APP_PF 0
#define APP_PF_BAR0 0
static int fpga_pci_init(void) { return 0; }
static int fpga_pci_attach(int slot, int pf, int bar, uint32_t flags, pci_bar_handle_t *h) {
    (void)slot; (void)pf; (void)bar; (void)flags; *h = 1; return 0;
}
static int fpga_pci_detach(pci_bar_handle_t h) { (void)h; return 0; }
static int fpga_pci_poke(pci_bar_handle_t h, uint64_t off, uint32_t v) {
    (void)h; (void)off; (void)v; return 0;
}
static int fpga_pci_peek(pci_bar_handle_t h, uint64_t off, uint32_t *v) {
    (void)h;
    *v = (off == 0x004) ? 0x00000101U : 0U; /* halted + io_exit_seen */
    return 0;
}
#else
#include <fpga_mgmt.h>
#include <fpga_pci.h>
#endif

/* DDR4 layout matching tm5_axi_sim.cpp and Stage-2 RV32 CMS */
#define STAGE2_CODE_BASE 0x00400000U
#define CMS_RAM_SIZE     0x00600000U
#define GUEST_RAM_SIZE   0x04000000U
#define RV_RAM_OFF       0x7F000000U

#define AXI_CODE_BASE    0x00000000U
#define AXI_ROM_BASE     0x00400000U
#define AXI_RAM_BASE     0x00800000U
#define AXI_GUEST_BASE   0x01000000U

/* tm5_axi_top OCL AXI4-Lite Register Offsets */
#define REG_CTRL           0x000
#define REG_STATUS         0x004
#define REG_ENTRY_PC       0x008
#define REG_STOP_PC        0x00C
#define REG_BUDGET_LO      0x010
#define REG_BUDGET_HI      0x014
#define REG_CODE_START     0x018
#define REG_CODE_END       0x01C
#define REG_ROM_BASE       0x020
#define REG_ROM_LEN        0x024
#define REG_RAM_BASE       0x028
#define REG_RAM_LEN        0x02C
#define REG_GUEST_LEN      0x030
#define REG_AXI_CODE_BASE  0x034
#define REG_AXI_ROM_BASE   0x038
#define REG_AXI_RAM_BASE   0x03C
#define REG_AXI_GUEST_BASE 0x040
#define REG_PC             0x044
#define REG_BUNDLES_LO     0x050
#define REG_BUNDLES_HI     0x054
#define REG_COMMITS_LO     0x058
#define REG_COMMITS_HI     0x05C
#define REG_CYCLES_LO      0x060
#define REG_CYCLES_HI      0x064
#define REG_IC_HITS        0x068
#define REG_IC_MISSES      0x06C
#define REG_DC_HITS        0x070
#define REG_DC_MISSES      0x074
#define REG_UART_POP       0x078
#define REG_GPR_BASE       0x100

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static int dma_write_ddr(const char *xdma_dev, uint64_t ddr_off, const uint8_t *data, size_t len) {
#ifdef MOCK_AWS_FPGA
    (void)xdma_dev; (void)ddr_off; (void)data; (void)len;
    return 0;
#else
    int fd = open(xdma_dev, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "error: open(%s) failed: %s\n", xdma_dev, strerror(errno));
        return -1;
    }
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, data + done, len - done, (off_t)(ddr_off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "error: pwrite(%s, 0x%" PRIx64 ") failed: %s\n",
                    xdma_dev, ddr_off + done, strerror(errno));
            close(fd);
            return -1;
        }
        done += (size_t)n;
    }
    close(fd);
    return 0;
#endif
}

static int dma_zero_ddr(const char *xdma_dev, uint64_t ddr_off, size_t len) {
    static const uint8_t zeros[65536] = {0};
    size_t off = 0;
    while (off < len) {
        size_t chunk = (len - off > sizeof(zeros)) ? sizeof(zeros) : (len - off);
        if (dma_write_ddr(xdma_dev, ddr_off + off, zeros, chunk) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int ocl_wr(pci_bar_handle_t h, uint64_t off, uint32_t v) {
    int rc = fpga_pci_poke(h, off, v);
    if (rc != 0) {
        fprintf(stderr, "error: fpga_pci_poke(0x%" PRIx64 ") rc=%d\n", off, rc);
    }
    return rc;
}

static uint32_t ocl_rd(pci_bar_handle_t h, uint64_t off) {
    uint32_t v = 0;
    if (fpga_pci_peek(h, off, &v) != 0) {
        fprintf(stderr, "error: fpga_pci_peek(0x%" PRIx64 ") failed\n", off);
    }
    return v;
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --cms <stage2.bin> --kernel <kernel.bin> [options]\n"
            "  --slot <N>             AWS FPGA slot index (default: 0)\n"
            "  --xdma <dev>           XDMA H2C device (default: /dev/xdma0_h2c_0)\n"
            "  --initrd <initrd.bin>  Optional initramfs cpio blob\n"
            "  --fdt <fdt.bin>        Optional flattened device tree blob\n"
            "  --kernel-pa <hex>      RV32 kernel load/entry PA (default: 0x80400000)\n"
            "  --initrd-pa <hex>      RV32 initrd PA (default: 0x806a3000)\n"
            "  --fdt-pa <hex>         RV32 FDT PA (default: 0x806ef000)\n"
            "  --budget <N>           TM5 bundle budget (default: 10000000000)\n"
            "  --stop-marker <str>    Stop streaming when marker appears on COM1\n",
            argv0);
}

int main(int argc, char **argv) {
    int         slot        = 0;
    const char *xdma_dev    = "/dev/xdma0_h2c_0";
    const char *cms_path    = NULL;
    const char *kernel_path = NULL;
    const char *initrd_path = NULL;
    const char *fdt_path    = NULL;
    const char *stop_marker = NULL;
    uint32_t    kernel_pa   = 0x80400000U;
    uint32_t    initrd_pa   = 0x806A3000U;
    uint32_t    fdt_pa      = 0x806EF000U;
    uint64_t    budget      = 10000000000ULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--slot") && i + 1 < argc)        slot = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--xdma") && i + 1 < argc)   xdma_dev = argv[++i];
        else if (!strcmp(argv[i], "--cms") && i + 1 < argc)    cms_path = argv[++i];
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc) kernel_path = argv[++i];
        else if (!strcmp(argv[i], "--initrd") && i + 1 < argc) initrd_path = argv[++i];
        else if (!strcmp(argv[i], "--fdt") && i + 1 < argc)    fdt_path = argv[++i];
        else if (!strcmp(argv[i], "--kernel-pa") && i + 1 < argc) kernel_pa = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--initrd-pa") && i + 1 < argc) initrd_pa = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--fdt-pa") && i + 1 < argc)    fdt_pa = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--budget") && i + 1 < argc)    budget = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--stop-marker") && i + 1 < argc) stop_marker = argv[++i];
        else { usage(argv[0]); return 1; }
    }

    if (!cms_path || !kernel_path) {
        usage(argv[0]);
        return 1;
    }

    size_t cms_len = 0, k_len = 0, rd_len = 0, fdt_len = 0;
    uint8_t *cms_buf = load_file(cms_path, &cms_len);
    uint8_t *k_buf   = load_file(kernel_path, &k_len);
    uint8_t *rd_buf  = initrd_path ? load_file(initrd_path, &rd_len) : NULL;
    uint8_t *fdt_buf = fdt_path ? load_file(fdt_path, &fdt_len) : NULL;
    if (!cms_buf || !k_buf || (initrd_path && !rd_buf) || (fdt_path && !fdt_buf)) {
        return 1;
    }

    if (fpga_pci_init() != 0) {
        fprintf(stderr, "error: fpga_pci_init failed\n");
        return 1;
    }
    pci_bar_handle_t ocl = -1;
    if (fpga_pci_attach(slot, FPGA_APP_PF, APP_PF_BAR0, 0, &ocl) != 0) {
        fprintf(stderr, "error: fpga_pci_attach(slot=%d, AppPF BAR0) failed\n", slot);
        return 1;
    }

    fprintf(stderr, "[tm5_f2] Zeroing CMS RAM (%u MiB) and uploading images to F2 DDR4...\n",
            CMS_RAM_SIZE >> 20);
    if (dma_zero_ddr(xdma_dev, AXI_RAM_BASE, CMS_RAM_SIZE) != 0 ||
        dma_write_ddr(xdma_dev, AXI_CODE_BASE, cms_buf, cms_len) != 0 ||
        dma_write_ddr(xdma_dev, AXI_GUEST_BASE + (kernel_pa - RV_RAM_OFF), k_buf, k_len) != 0 ||
        (rd_buf  && dma_write_ddr(xdma_dev, AXI_GUEST_BASE + (initrd_pa - RV_RAM_OFF), rd_buf, rd_len) != 0) ||
        (fdt_buf && dma_write_ddr(xdma_dev, AXI_GUEST_BASE + (fdt_pa - RV_RAM_OFF), fdt_buf, fdt_len) != 0)) {
        fpga_pci_detach(ocl);
        return 1;
    }

    /* Configure apertures & seed r40/r41 over OCL AXI4-Lite */
    ocl_wr(ocl, REG_ENTRY_PC,       STAGE2_CODE_BASE);
    ocl_wr(ocl, REG_STOP_PC,        0xFFFFF000U);
    ocl_wr(ocl, REG_BUDGET_LO,      (uint32_t)(budget & 0xFFFFFFFFU));
    ocl_wr(ocl, REG_BUDGET_HI,      (uint32_t)(budget >> 32));
    ocl_wr(ocl, REG_CODE_START,     STAGE2_CODE_BASE);
    ocl_wr(ocl, REG_CODE_END,       STAGE2_CODE_BASE + (uint32_t)cms_len);
    ocl_wr(ocl, REG_ROM_BASE,       0);
    ocl_wr(ocl, REG_ROM_LEN,        0);
    ocl_wr(ocl, REG_RAM_BASE,       0);
    ocl_wr(ocl, REG_RAM_LEN,        CMS_RAM_SIZE);
    ocl_wr(ocl, REG_GUEST_LEN,      GUEST_RAM_SIZE);
    ocl_wr(ocl, REG_AXI_CODE_BASE,  AXI_CODE_BASE);
    ocl_wr(ocl, REG_AXI_ROM_BASE,   AXI_ROM_BASE);
    ocl_wr(ocl, REG_AXI_RAM_BASE,   AXI_RAM_BASE);
    ocl_wr(ocl, REG_AXI_GUEST_BASE, AXI_GUEST_BASE);
    ocl_wr(ocl, REG_GPR_BASE + 40 * 4, kernel_pa);
    ocl_wr(ocl, REG_GPR_BASE + 41 * 4, fdt_pa);

    fprintf(stderr, "[tm5_f2] Starting Crusoe TM5 on VU47P (cms=%zuB kernel=%zuB@0x%08x)...\n",
            cms_len, k_len, kernel_pa);
    double t0 = now_sec();
    /* CTRL: start=1 (bit 0) | cfg_stage2_en=1 (bit 3) | cache_flush=1 (bit 4) */
    ocl_wr(ocl, REG_CTRL, 0x19U);

    char   tail[512] = {0};
    size_t tail_len  = 0;
    size_t marker_len = stop_marker ? strlen(stop_marker) : 0;
    bool   marker_hit = false;

    while (!marker_hit) {
        bool got_any = false;
        while (true) {
            uint32_t u = ocl_rd(ocl, REG_UART_POP);
            if (!(u & 0x80000000U)) break;
            char ch = (char)(u & 0xFFU);
            fputc(ch, stdout);
            got_any = true;
            if (stop_marker && marker_len < sizeof(tail) - 1) {
                if (tail_len == sizeof(tail) - 1) {
                    memmove(tail, tail + 1, sizeof(tail) - 2);
                    tail_len--;
                }
                tail[tail_len++] = ch;
                tail[tail_len]   = '\0';
                if (strstr(tail, stop_marker) != NULL) {
                    marker_hit = true;
                    break;
                }
            }
        }
        if (got_any) fflush(stdout);

        uint32_t st = ocl_rd(ocl, REG_STATUS);
        if ((st & 1U) || (st & 0x100U)) {
            /* Final drain of UART FIFO */
            while (true) {
                uint32_t u = ocl_rd(ocl, REG_UART_POP);
                if (!(u & 0x80000000U)) break;
                fputc((char)(u & 0xFFU), stdout);
            }
            fflush(stdout);
            break;
        }
        if (!got_any) {
            struct timespec nap = {0, 100000}; /* 100 us */
            nanosleep(&nap, NULL);
        }
    }

    double secs = now_sec() - t0;
    uint32_t st      = ocl_rd(ocl, REG_STATUS);
    uint64_t bundles = (uint64_t)ocl_rd(ocl, REG_BUNDLES_LO) | ((uint64_t)ocl_rd(ocl, REG_BUNDLES_HI) << 32);
    uint64_t commits = (uint64_t)ocl_rd(ocl, REG_COMMITS_LO) | ((uint64_t)ocl_rd(ocl, REG_COMMITS_HI) << 32);
    uint64_t cycles  = (uint64_t)ocl_rd(ocl, REG_CYCLES_LO)  | ((uint64_t)ocl_rd(ocl, REG_CYCLES_HI) << 32);
    uint32_t ic_h    = ocl_rd(ocl, REG_IC_HITS), ic_m = ocl_rd(ocl, REG_IC_MISSES);
    uint32_t dc_h    = ocl_rd(ocl, REG_DC_HITS), dc_m = ocl_rd(ocl, REG_DC_MISSES);

    double cpb = bundles ? (double)cycles / (double)bundles : 0.0;
    double mhz = secs > 0.0 ? ((double)cycles / 1e6) / secs : 0.0;
    double icr = (ic_h + ic_m) ? (100.0 * ic_h) / (ic_h + ic_m) : 0.0;
    double dcr = (dc_h + dc_m) ? (100.0 * dc_h) / (dc_h + dc_m) : 0.0;

    fprintf(stderr,
            "\n[tm5_f2] done: status=0x%08x pc=0x%08x bundles=%" PRIu64 " commits=%" PRIu64
            " cycles=%" PRIu64 " cpb=%.3f (%.3f BPC) wall=%.3fs (eff %.1f MHz) "
            "| L1I=%.2f%% (%u/%u) L1D=%.2f%% (%u/%u)\n",
            st, ocl_rd(ocl, REG_PC), bundles, commits, cycles, cpb,
            cpb > 0.0 ? 1.0 / cpb : 0.0, secs, mhz, icr, ic_h, ic_m, dcr, dc_h, dc_m);

    fpga_pci_detach(ocl);
    free(cms_buf);
    free(k_buf);
    free(rd_buf);
    free(fdt_buf);
    return (marker_hit || (st & 0x100U)) ? 0 : 2;
}
