#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/fb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

/* Real Linux 8x16 VGA console font (extracted from linux-6.12.20/lib/fonts/font_8x16.c) */
#include "font8x16_data.h"

static uint32_t *backbuf;
static int fb_w = 1280, fb_h = 600, fb_stride_px = 1280;

static inline uint32_t rgb(int r, int g, int b) {
    return ((uint32_t)(r & 0xFF) << 16) | ((uint32_t)(g & 0xFF) << 8) | (uint32_t)(b & 0xFF);
}

static inline uint32_t blend(uint32_t dst, uint32_t src, int alpha) {
    int inv = 255 - alpha;
    int r = ((((src >> 16) & 255) * alpha) + (((dst >> 16) & 255) * inv)) >> 8;
    int g = ((((src >> 8) & 255) * alpha) + (((dst >> 8) & 255) * inv)) >> 8;
    int b = (((src & 255) * alpha) + ((dst & 255) * inv)) >> 8;
    return rgb(r, g, b);
}

static void put_px(int x, int y, uint32_t c) {
    if ((unsigned)x < (unsigned)fb_w && (unsigned)y < (unsigned)fb_h)
        backbuf[y * fb_w + x] = c;
}

static void fill_rect(int x, int y, int w, int h, uint32_t c) {
    int x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int x1 = x + w > fb_w ? fb_w : x + w;
    int y1 = y + h > fb_h ? fb_h : y + h;
    for (int yy = y0; yy < y1; yy++) {
        uint32_t *row = backbuf + yy * fb_w;
        for (int xx = x0; xx < x1; xx++) row[xx] = c;
    }
}

static void fill_rect_a(int x, int y, int w, int h, uint32_t c, int alpha) {
    int x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int x1 = x + w > fb_w ? fb_w : x + w;
    int y1 = y + h > fb_h ? fb_h : y + h;
    for (int yy = y0; yy < y1; yy++) {
        uint32_t *row = backbuf + yy * fb_w;
        for (int xx = x0; xx < x1; xx++) row[xx] = blend(row[xx], c, alpha);
    }
}

static void draw_rect_outline(int x, int y, int w, int h, uint32_t c) {
    fill_rect(x, y, w, 1, c);
    fill_rect(x, y + h - 1, w, 1, c);
    fill_rect(x, y, 1, h, c);
    fill_rect(x + w - 1, y, 1, h, c);
}

static void fill_circle(int cx, int cy, int r, uint32_t c) {
    for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++)
            if (dx * dx + dy * dy <= r * r)
                put_px(cx + dx, cy + dy, c);
}

static void draw_char(int x, int y, unsigned char ch, uint32_t fg, int sx, int sy, int bold) {
    (void)bold; /* keep 1px strokes razor-sharp on the 8.9" 1280x600 LVDS panel */
    const unsigned char *glyph = fontdata_8x16 + (int)ch * 16;
    for (int row = 0; row < 16; row++) {
        unsigned char bits = glyph[row];
        for (int col = 0; col < 8; col++) {
            if (bits & (0x80 >> col)) {
                for (int dy = 0; dy < sy; dy++)
                    for (int dx = 0; dx < sx; dx++)
                        put_px(x + col * sx + dx, y + row * sy + dy, fg);
            }
        }
    }
}

static void draw_str(int x, int y, const char *s, uint32_t fg, int sx, int sy, int bold, int max_x) {
    int cx = x;
    int adv = 8 * sx;
    for (; *s; s++) {
        if (*s == '\t') {
            cx += adv * 2;
            continue;
        }
        if (*s < 0x20 || *s >= 0x7F) continue;
        if (max_x > 0 && cx + adv > max_x) break;
        draw_char(cx, y, (unsigned char)*s, fg, sx, sy, bold);
        cx += adv;
    }
}

static void draw_window(int x, int y, int w, int h, const char *title, uint32_t accent, int active) {
    fill_rect_a(x + 6, y + 6, w, h, rgb(0, 0, 0), 110);
    fill_rect_a(x + 3, y + 3, w, h, rgb(0, 0, 0), 90);
    fill_rect(x, y, w, h, rgb(18, 23, 33));
    int tbh = 30;
    uint32_t tb0 = active ? rgb(32, 42, 60) : rgb(26, 32, 44);
    uint32_t tb1 = active ? rgb(24, 31, 46) : rgb(21, 26, 36);
    for (int r = 0; r < tbh; r++) {
        int a = (r * 255) / tbh;
        fill_rect(x, y + r, w, 1, blend(tb0, tb1, a));
    }
    fill_rect(x, y, w, 3, accent);
    draw_rect_outline(x, y, w, h, active ? rgb(72, 98, 138) : rgb(48, 58, 76));
    fill_rect(x + 1, y + tbh, w - 2, 1, rgb(45, 58, 78));
    fill_circle(x + w - 16, y + 16, 6, rgb(235, 87, 87));
    fill_circle(x + w - 34, y + 16, 6, rgb(242, 201, 76));
    fill_circle(x + w - 52, y + 16, 6, rgb(39, 174, 96));
    draw_str(x + 12, y + 8, title, rgb(235, 242, 255), 1, 1, 1, x + w - 68);
}

static int run_cmd(const char *cmd, char *buf, size_t cap) {
    buf[0] = '\0';
    FILE *fp = popen(cmd, "r");
    if (!fp) return -1;
    size_t n = 0;
    while (n + 1 < cap) {
        size_t r = fread(buf + n, 1, cap - 1 - n, fp);
        if (r == 0) break;
        n += r;
    }
    buf[n] = '\0';
    pclose(fp);
    return (int)n;
}

static void draw_wallpaper(void) {
    for (int y = 0; y < fb_h; y++) {
        uint32_t *row = backbuf + y * fb_w;
        int r0 = 10 + (y * 16) / fb_h;
        int g0 = 20 + (y * 28) / fb_h;
        int b0 = 38 + (y * 42) / fb_h;
        for (int x = 0; x < fb_w; x++) {
            int r = r0 + (x * 14) / fb_w;
            int g = g0 + (x * 30) / fb_w;
            int b = b0 + (x * 24) / fb_w;
            if ((x % 32 == 0) && (y % 32 == 0)) {
                r += 24; g += 32; b += 38;
            }
            row[x] = rgb(r, g, b);
        }
    }
}

static void draw_riscv_emblem(int x, int y) {
    fill_rect(x, y, 88, 88, rgb(20, 44, 92));
    draw_rect_outline(x, y, 88, 88, rgb(245, 178, 27));
    draw_rect_outline(x + 1, y + 1, 86, 86, rgb(245, 178, 27));
    for (int i = 0; i < 44; i++) {
        fill_rect(x + 44 + i, y + 2, 1, 44 - i, rgb(245, 178, 27));
    }
    draw_str(x + 10, y + 20, "RISC", rgb(255, 255, 255), 2, 2, 1, 0);
    draw_str(x + 12, y + 58, "RV32", rgb(245, 198, 60), 2, 1, 1, 0);
}

static void draw_cursor(int x, int y) {
    static const char *art[14] = {
        "X             ",
        "XX            ",
        "X.X           ",
        "X..X          ",
        "X...X         ",
        "X....X        ",
        "X.....X       ",
        "X......X      ",
        "X.......X     ",
        "X....XXXX     ",
        "X..X..X       ",
        "X.X X..X      ",
        "XX   X..X     ",
        "      XX      ",
    };
    for (int r = 0; r < 14; r++) {
        for (int c = 0; art[r][c]; c++) {
            if (art[r][c] == 'X') put_px(x + c, y + r, rgb(0, 0, 0));
            else if (art[r][c] == '.') put_px(x + c, y + r, rgb(255, 255, 255));
        }
    }
}

static void parse_meminfo(int *tot_mb, int *free_mb, int *avail_mb) {
    *tot_mb = 64; *free_mb = 48; *avail_mb = 50;
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return;
    char line[128];
    while (fgets(line, sizeof(line), f)) {
        long kb = 0;
        if (sscanf(line, "MemTotal: %ld kB", &kb) == 1) *tot_mb = (int)(kb / 1024);
        else if (sscanf(line, "MemFree: %ld kB", &kb) == 1) *free_mb = (int)(kb / 1024);
        else if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) *avail_mb = (int)(kb / 1024);
    }
    fclose(f);
}

static void render_desktop(void) {
    char uname_out[256], cpuinfo_out[1024], ps_out[2048], dmesg_out[4096], free_out[512];
    run_cmd("uname -a", uname_out, sizeof(uname_out));
    run_cmd("cat /proc/cpuinfo", cpuinfo_out, sizeof(cpuinfo_out));
    run_cmd("ps", ps_out, sizeof(ps_out));
    run_cmd("dmesg | grep -E \"Linux version|Machine model|riscv:|simple-framebuffer|Memory:|Run /init\" | head -n 9", dmesg_out, sizeof(dmesg_out));
    run_cmd("free -m", free_out, sizeof(free_out));

    char *nl = strchr(uname_out, '\n');
    if (nl) *nl = '\0';

    int mem_tot = 0, mem_free = 0, mem_avail = 0;
    parse_meminfo(&mem_tot, &mem_free, &mem_avail);
    int mem_used = mem_tot - mem_avail;
    if (mem_used < 1) mem_used = 1;

    draw_wallpaper();

    /* === Top XFCE-style Panel (32px tall) === */
    fill_rect(0, 0, fb_w, 32, rgb(14, 18, 26));
    fill_rect(0, 31, fb_w, 1, rgb(56, 78, 112));
    fill_rect(6, 4, 134, 24, rgb(28, 72, 130));
    draw_rect_outline(6, 4, 134, 24, rgb(86, 156, 214));
    draw_str(16, 8, "RV32 Linux", rgb(255, 255, 255), 1, 1, 1, 138);
    fill_rect(148, 4, 210, 24, rgb(32, 42, 60));
    fill_rect(148, 26, 210, 2, rgb(46, 204, 113));
    draw_str(158, 8, "Terminal (ash)", rgb(230, 245, 255), 1, 1, 0, 354);
    fill_rect(364, 4, 175, 24, rgb(24, 30, 42));
    draw_str(374, 8, "System Monitor", rgb(180, 196, 218), 1, 1, 0, 535);
    fill_rect(545, 4, 145, 24, rgb(24, 30, 42));
    draw_str(555, 8, "Kernel Log", rgb(180, 196, 218), 1, 1, 0, 686);
    char status[128];
    snprintf(status, sizeof(status), "TM5800 867MHz | %d/%d MiB | 1280x600 | ZERO FLASH", mem_used, mem_tot);
    draw_str(fb_w - (int)strlen(status) * 8 - 14, 8, status, rgb(155, 232, 190), 1, 1, 1, fb_w - 6);

    /* === Main Left Window: Terminal (x=18, y=46, w=746, h=538) === */
    int tx = 18, ty = 46, tw = 746, th = 538;
    draw_window(tx, ty, tw, th, "Terminal  -  root@vaio-rv32: ~  (BusyBox v1.37.0 ash)", rgb(46, 204, 113), 1);

    /* Neofetch-style hardware showcase card */
    draw_riscv_emblem(tx + 16, ty + 44);
    int ix = tx + 118, iy = ty + 42;
    draw_str(ix, iy,      "root@vaio-rv32  (ZERO-FLASH NATIVE TM5800 VLIW CMS)", rgb(86, 224, 160), 1, 1, 1, tx + tw - 12);
    draw_str(ix, iy + 18, "------------------------------------------------------------------", rgb(64, 84, 110), 1, 1, 0, tx + tw - 12);
    draw_str(ix, iy + 34, "Host    : Sony VAIO PCG-C1MSX PictureBook (2002)", rgb(235, 242, 255), 1, 1, 1, tx + tw - 12);
    draw_str(ix, iy + 52, "CPU     : Transmeta Crusoe TM5800 867MHz -> RV32GC+Sv32", rgb(255, 214, 102), 1, 1, 1, tx + tw - 12);
    draw_str(ix, iy + 70, "Display : ATI Mobility Radeon M6 (1280x600x32 simplefb)", rgb(130, 205, 255), 1, 1, 1, tx + tw - 12);
    char memline[96];
    snprintf(memline, sizeof(memline), "Memory  : %d MiB used / %d MiB RV32 RAM (0 flash writes)", mem_used, mem_tot);
    draw_str(ix, iy + 88, memline, rgb(210, 224, 240), 1, 1, 0, tx + tw - 12);

    /* Live shell commands output */
    int cy = ty + 158;
    int lx = tx + 16;
    int rmax = tx + tw - 14;

    draw_str(lx, cy, "root@vaio-rv32:~# ", rgb(86, 224, 160), 1, 1, 1, rmax);
    draw_str(lx + 18 * 8, cy, "uname -a", rgb(255, 255, 255), 1, 1, 1, rmax);
    cy += 20;
    draw_str(lx, cy, uname_out, rgb(120, 230, 255), 1, 1, 1, rmax);
    cy += 26;

    draw_str(lx, cy, "root@vaio-rv32:~# ", rgb(86, 224, 160), 1, 1, 1, rmax);
    draw_str(lx + 18 * 8, cy, "cat /proc/cpuinfo", rgb(255, 255, 255), 1, 1, 1, rmax);
    cy += 20;
    {
        char *p = cpuinfo_out;
        int lines = 0;
        while (*p && lines < 9 && cy < ty + th - 110) {
            char *e = strchr(p, '\n');
            if (e) *e = '\0';
            if (*p) {
                int hi = (strstr(p, "isa") || strstr(p, "mmu")) ? 1 : 0;
                uint32_t col = hi ? rgb(255, 222, 115) : rgb(215, 225, 238);
                draw_str(lx, cy, p, col, 1, 1, hi, rmax);
                cy += 18;
                lines++;
            }
            if (!e) break;
            p = e + 1;
        }
    }
    cy += 8;
    draw_str(lx, cy, "root@vaio-rv32:~# ", rgb(86, 224, 160), 1, 1, 1, rmax);
    draw_str(lx + 18 * 8, cy, "free -m", rgb(255, 255, 255), 1, 1, 1, rmax);
    cy += 20;
    {
        char *p = free_out;
        int lines = 0;
        while (*p && lines < 3 && cy < ty + th - 40) {
            char *e = strchr(p, '\n');
            if (e) *e = '\0';
            if (*p) {
                draw_str(lx, cy, p, lines == 0 ? rgb(150, 175, 205) : rgb(225, 235, 248), 1, 1, 0, rmax);
                cy += 18;
                lines++;
            }
            if (!e) break;
            p = e + 1;
        }
    }
    cy += 8;
    draw_str(lx, cy, "root@vaio-rv32:~# ", rgb(86, 224, 160), 1, 1, 1, rmax);
    fill_rect(lx + 18 * 8, cy, 9, 16, rgb(86, 224, 160));

    /* === Right Top Window: System Monitor (x=782, y=46, w=480, h=278) === */
    int mx = 782, my = 46, mw = 480, mh = 278;
    draw_window(mx, my, mw, mh, "System Monitor  -  RV32GC / Sv32", rgb(86, 156, 214), 0);

    draw_str(mx + 14, my + 42, "RV32 Physical RAM (64 MiB Sv32)", rgb(210, 225, 245), 1, 1, 1, mx + mw - 12);
    fill_rect(mx + 14, my + 62, mw - 28, 16, rgb(32, 42, 58));
    int bar_w = ((mw - 32) * mem_used) / (mem_tot > 0 ? mem_tot : 64);
    if (bar_w < 12) bar_w = 12;
    if (bar_w > mw - 32) bar_w = mw - 32;
    fill_rect(mx + 16, my + 64, bar_w, 12, rgb(46, 204, 113));
    char mbuf[64];
    snprintf(mbuf, sizeof(mbuf), "%d MiB used / %d MiB total (%d MiB free)", mem_used, mem_tot, mem_free);
    draw_str(mx + 14, my + 84, mbuf, rgb(160, 210, 245), 1, 1, 0, mx + mw - 12);

    draw_str(mx + 14, my + 110, "Running Processes (ps):", rgb(255, 214, 102), 1, 1, 1, mx + mw - 12);
    {
        int py = my + 130;
        char *p = ps_out;
        int lines = 0;
        while (*p && lines < 8 && py < my + mh - 14) {
            char *e = strchr(p, '\n');
            if (e) *e = '\0';
            if (*p) {
                draw_str(mx + 14, py, p, lines == 0 ? rgb(135, 160, 195) : rgb(220, 232, 245), 1, 1, 0, mx + mw - 12);
                py += 17;
                lines++;
            }
            if (!e) break;
            p = e + 1;
        }
    }

    /* === Right Bottom Window: Kernel Boot Log (x=782, y=340, w=480, h=244) === */
    int dx = 782, dy = 340, dw = 480, dh = 244;
    draw_window(dx, dy, dw, dh, "Kernel Log  -  dmesg", rgb(245, 178, 27), 0);
    {
        int ky = dy + 40;
        char *p = dmesg_out;
        int lines = 0;
        while (*p && lines < 11 && ky < dy + dh - 14) {
            char *e = strchr(p, '\n');
            if (e) *e = '\0';
            if (*p) {
                const char *show = p;
                if (show[0] == '<') {
                    const char *gt = strchr(show, '>');
                    if (gt) show = gt + 1;
                }
                const char *rb = strchr(show, ']');
                if (rb && rb[1] == ' ') show = rb + 2;
                draw_str(dx + 12, ky, show, rgb(205, 224, 240), 1, 1, 0, dx + dw - 10);
                ky += 18;
                lines++;
            }
            if (!e) break;
            p = e + 1;
        }
    }

    draw_cursor(680, 480);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--ppm") == 0) {
        backbuf = calloc((size_t)fb_w * (size_t)fb_h, 4);
        render_desktop();
        FILE *f = fopen(argv[2], "wb");
        fprintf(f, "P6\n%d %d\n255\n", fb_w, fb_h);
        for (int i = 0; i < fb_w * fb_h; i++) {
            uint32_t p = backbuf[i];
            unsigned char rgb3[3] = { (p >> 16) & 255, (p >> 8) & 255, p & 255 };
            fwrite(rgb3, 1, 3, f);
        }
        fclose(f);
        return 0;
    }

    int fd = open("/dev/fb0", O_RDWR);
    if (fd < 0) {
        perror("open /dev/fb0");
        return 1;
    }
    struct fb_var_screeninfo vinfo;
    struct fb_fix_screeninfo finfo;
    if (ioctl(fd, FBIOGET_VSCREENINFO, &vinfo) < 0 || ioctl(fd, FBIOGET_FSCREENINFO, &finfo) < 0) {
        perror("fb ioctl");
        return 1;
    }
    fb_w = (int)vinfo.xres;
    fb_h = (int)vinfo.yres;
    fb_stride_px = (int)(finfo.line_length / 4);
    size_t map_len = (size_t)finfo.line_length * (size_t)vinfo.yres;
    uint32_t *fb = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (fb == MAP_FAILED) {
        perror("mmap /dev/fb0");
        return 1;
    }
    backbuf = calloc((size_t)fb_w * (size_t)fb_h, 4);
    if (!backbuf) return 1;

    render_desktop();

    /* Single clean sequential 32-bit blit to Radeon M6 VRAM (/dev/fb0) */
    for (int y = 0; y < fb_h; y++) {
        volatile uint32_t *dst = fb + (size_t)y * (size_t)fb_stride_px;
        const uint32_t *src = backbuf + (size_t)y * (size_t)fb_w;
        for (int x = 0; x < fb_w; x++) {
            dst[x] = src[x];
        }
    }
    for (;;) sleep(60);
    return 0;
}
