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
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

/* Real Linux 8x16 VGA console font (extracted from linux-6.12.20/lib/fonts/font_8x16.c) */
#include "font8x16_data.h"

#define I8042_PHYS_BASE 0x10001000UL

static uint32_t *backbuf;
static volatile uint32_t *fb_vram;
static int fb_w = 1280, fb_h = 600, fb_stride_px = 1280;

/* Cursor state */
static int cur_x = 640, cur_y = 300;
static int prev_cur_x = -1, prev_cur_y = -1;

/* Terminal history ring */
#define TERM_MAX_LINES 18
#define TERM_LINE_LEN  92
static char term_lines[TERM_MAX_LINES][TERM_LINE_LEN];
static uint32_t term_cols[TERM_MAX_LINES];
static int term_count = 0;
static char cmd_buf[80];
static int cmd_len = 0;

/* Terminal geometry */
static const int TX = 18, TY = 46, TW = 746, TH = 538;
static const int TERM_TOP_Y = 46 + 154;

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

static void draw_char(int x, int y, unsigned char ch, uint32_t fg, int sx, int sy) {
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

static void draw_str(int x, int y, const char *s, uint32_t fg, int sx, int sy, int max_x) {
    int cx = x;
    int adv = 8 * sx;
    for (; *s; s++) {
        if (*s == '\t') { cx += adv * 2; continue; }
        if ((unsigned char)*s < 0x20 || (unsigned char)*s >= 0x7F) continue;
        if (max_x > 0 && cx + adv > max_x) break;
        draw_char(cx, y, (unsigned char)*s, fg, sx, sy);
        cx += adv;
    }
}

static void blit_rect(int x, int y, int w, int h) {
    if (!fb_vram) return;
    int x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int x1 = x + w > fb_w ? fb_w : x + w;
    int y1 = y + h > fb_h ? fb_h : y + h;
    for (int yy = y0; yy < y1; yy++) {
        volatile uint32_t *dst = fb_vram + (size_t)yy * (size_t)fb_stride_px;
        const uint32_t *src = backbuf + (size_t)yy * (size_t)fb_w;
        for (int xx = x0; xx < x1; xx++) dst[xx] = src[xx];
    }
}

static const char *cursor_art[14] = {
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

static void draw_cursor_overlay(int x, int y) {
    if (!fb_vram) return;
    for (int r = 0; r < 14; r++) {
        int yy = y + r;
        if ((unsigned)yy >= (unsigned)fb_h) continue;
        volatile uint32_t *dst = fb_vram + (size_t)yy * (size_t)fb_stride_px;
        for (int c = 0; c < 14; c++) {
            int xx = x + c;
            if ((unsigned)xx >= (unsigned)fb_w) continue;
            if (cursor_art[r][c] == 'X') dst[xx] = rgb(0, 0, 0);
            else if (cursor_art[r][c] == '.') dst[xx] = rgb(255, 255, 255);
        }
    }
}

static void update_cursor_vram(int nx, int ny) {
    if (nx < 0) nx = 0;
    if (ny < 0) ny = 0;
    if (nx > fb_w - 2) nx = fb_w - 2;
    if (ny > fb_h - 2) ny = fb_h - 2;
    if (prev_cur_x >= 0) blit_rect(prev_cur_x, prev_cur_y, 14, 14);
    cur_x = nx;
    cur_y = ny;
    draw_cursor_overlay(cur_x, cur_y);
    prev_cur_x = cur_x;
    prev_cur_y = cur_y;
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
    draw_str(x + 12, y + 8, title, rgb(235, 242, 255), 1, 1, x + w - 68);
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

static void term_push(const char *line, uint32_t col) {
    if (term_count >= TERM_MAX_LINES) {
        memmove(term_lines[0], term_lines[1], (TERM_MAX_LINES - 1) * TERM_LINE_LEN);
        memmove(&term_cols[0], &term_cols[1], (TERM_MAX_LINES - 1) * sizeof(uint32_t));
        term_count = TERM_MAX_LINES - 1;
    }
    snprintf(term_lines[term_count], TERM_LINE_LEN, "%s", line);
    term_cols[term_count] = col;
    term_count++;
}

static void redraw_terminal_body(void);

static void term_exec(const char *cmd) {
    char prompt_line[TERM_LINE_LEN];
    snprintf(prompt_line, sizeof(prompt_line), "root@vaio-rv32:~# %s", cmd);
    term_push(prompt_line, rgb(86, 224, 160));
    if (strcmp(cmd, "clear") == 0) {
        term_count = 0;
        return;
    }
    if (strcmp(cmd, "reboot") == 0) {
        term_push("Rebooting Sony VAIO via SBI SRST (0x64 <- 0xFE)...", rgb(255, 214, 102));
        redraw_terminal_body();
        sync();
        reboot(RB_AUTOBOOT);
        return;
    }
    char sh_cmd[256];
    snprintf(sh_cmd, sizeof(sh_cmd), "%s 2>&1", cmd);
    char out[4096];
    run_cmd(sh_cmd, out, sizeof(out));
    char *p = out;
    int emitted = 0;
    while (*p && emitted < 14) {
        char *e = strchr(p, '\n');
        if (e) *e = '\0';
        if (*p) {
            uint32_t col = rgb(215, 228, 244);
            if (strstr(p, "riscv32") || strstr(p, "Linux vaio-rv32")) col = rgb(120, 230, 255);
            else if (strstr(p, "isa") || strstr(p, "mmu")) col = rgb(255, 222, 115);
            term_push(p, col);
            emitted++;
        }
        if (!e) break;
        p = e + 1;
    }
}

static int term_prompt_y = 0;

static void redraw_terminal_body(void) {
    int bx = TX + 8, by = TERM_TOP_Y, bw = TW - 16, bh = TY + TH - TERM_TOP_Y - 8;
    fill_rect(bx, by, bw, bh, rgb(18, 23, 33));
    int lx = TX + 16;
    int rmax = TX + TW - 14;
    int cy = by + 4;
    for (int i = 0; i < term_count && cy + 18 < by + bh - 22; i++) {
        draw_str(lx, cy, term_lines[i], term_cols[i], 1, 1, rmax);
        cy += 18;
    }
    term_prompt_y = cy + 2;
    draw_str(lx, term_prompt_y, "root@vaio-rv32:~# ", rgb(86, 224, 160), 1, 1, rmax);
    int cx = lx + 18 * 8;
    draw_str(cx, term_prompt_y, cmd_buf, rgb(255, 255, 255), 1, 1, rmax - 12);
    int curx = cx + cmd_len * 8;
    if (curx < rmax - 10) fill_rect(curx, term_prompt_y, 8, 16, rgb(86, 224, 160));
    blit_rect(bx, by, bw, bh);
    if (prev_cur_x >= 0) draw_cursor_overlay(cur_x, cur_y);
}

/* Fast dirty-rect redraw of ONLY the changed character cell + cursor (~256 px vs 274k px!) */
static void redraw_cmd_from(int col) {
    if (term_prompt_y <= 0) { redraw_terminal_body(); return; }
    int lx = TX + 16;
    int cx = lx + 18 * 8;
    int rmax = TX + TW - 14;
    int x0 = cx + col * 8;
    int w = 24; /* covers changed char + cursor + trailing erased cell on backspace */
    if (x0 >= rmax - 4) return;
    if (x0 + w > rmax - 4) w = rmax - 4 - x0;
    fill_rect(x0, term_prompt_y, w, 16, rgb(18, 23, 33));
    for (int i = col; i < cmd_len && cx + (i + 1) * 8 <= rmax - 12; i++) {
        draw_char(cx + i * 8, term_prompt_y, (unsigned char)cmd_buf[i], rgb(255, 255, 255), 1, 1);
    }
    int curx = cx + cmd_len * 8;
    if (curx < rmax - 10) fill_rect(curx, term_prompt_y, 8, 16, rgb(86, 224, 160));
    blit_rect(x0, term_prompt_y, w, 16);
    if (prev_cur_x >= 0) draw_cursor_overlay(cur_x, cur_y);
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
            if ((x % 32 == 0) && (y % 32 == 0)) { r += 24; g += 32; b += 38; }
            row[x] = rgb(r, g, b);
        }
    }
}

static void draw_riscv_emblem(int x, int y) {
    fill_rect(x, y, 88, 88, rgb(20, 44, 92));
    draw_rect_outline(x, y, 88, 88, rgb(245, 178, 27));
    draw_rect_outline(x + 1, y + 1, 86, 86, rgb(245, 178, 27));
    for (int i = 0; i < 44; i++) fill_rect(x + 44 + i, y + 2, 1, 44 - i, rgb(245, 178, 27));
    draw_str(x + 10, y + 20, "RISC", rgb(255, 255, 255), 2, 2, 0);
    draw_str(x + 12, y + 58, "RV32", rgb(245, 198, 60), 2, 1, 0);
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

/* Top bar clickable buttons */
typedef struct { int x, w; const char *label; const char *cmd; } TopBtn;
static const TopBtn top_btns[] = {
    { 148,  84, "uname -a",  "uname -a" },
    { 238,  76, "cpuinfo",   "cat /proc/cpuinfo" },
    { 320,  76, "free -m",   "free -m" },
    { 402,  54, "ls /",      "ls -la /" },
    { 462,  68, "uptime",    "uptime" },
    { 536,  60, "clear",     "clear" },
    { 602,  68, "reboot",    "reboot" },
};
#define NUM_TOP_BTNS ((int)(sizeof(top_btns) / sizeof(top_btns[0])))

static void draw_right_panels(int mem_used, int mem_tot, int mem_free) {
    char ps_out[2048], dmesg_out[4096];
    run_cmd("ps", ps_out, sizeof(ps_out));
    run_cmd("dmesg | grep -E \"Linux version|Machine model|riscv:|simple-framebuffer|Memory:|Run /init\" | head -n 9", dmesg_out, sizeof(dmesg_out));

    int mx = 782, my = 46, mw = 480, mh = 278;
    draw_window(mx, my, mw, mh, "System Monitor  -  RV32GC / Sv32", rgb(86, 156, 214), 0);
    draw_str(mx + 14, my + 42, "RV32 Physical RAM (64 MiB Sv32)", rgb(210, 225, 245), 1, 1, mx + mw - 12);
    fill_rect(mx + 14, my + 62, mw - 28, 16, rgb(32, 42, 58));
    int bar_w = ((mw - 32) * mem_used) / (mem_tot > 0 ? mem_tot : 64);
    if (bar_w < 12) bar_w = 12;
    if (bar_w > mw - 32) bar_w = mw - 32;
    fill_rect(mx + 16, my + 64, bar_w, 12, rgb(46, 204, 113));
    char mbuf[64];
    snprintf(mbuf, sizeof(mbuf), "%d MiB used / %d MiB total (%d MiB free)", mem_used, mem_tot, mem_free);
    draw_str(mx + 14, my + 84, mbuf, rgb(160, 210, 245), 1, 1, mx + mw - 12);

    draw_str(mx + 14, my + 110, "Running Processes (ps):", rgb(255, 214, 102), 1, 1, mx + mw - 12);
    int py = my + 130;
    char *p = ps_out;
    int lines = 0;
    while (*p && lines < 8 && py < my + mh - 14) {
        char *e = strchr(p, '\n');
        if (e) *e = '\0';
        if (*p) {
            draw_str(mx + 14, py, p, lines == 0 ? rgb(135, 160, 195) : rgb(220, 232, 245), 1, 1, mx + mw - 12);
            py += 17;
            lines++;
        }
        if (!e) break;
        p = e + 1;
    }

    int dx = 782, dy = 340, dw = 480, dh = 244;
    draw_window(dx, dy, dw, dh, "Kernel Log  -  dmesg", rgb(245, 178, 27), 0);
    int ky = dy + 40;
    p = dmesg_out;
    lines = 0;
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
            draw_str(dx + 12, ky, show, rgb(205, 224, 240), 1, 1, dx + dw - 10);
            ky += 18;
            lines++;
        }
        if (!e) break;
        p = e + 1;
    }
}

static void render_desktop_initial(void) {
    int mem_tot = 0, mem_free = 0, mem_avail = 0;
    parse_meminfo(&mem_tot, &mem_free, &mem_avail);
    int mem_used = mem_tot - mem_avail;
    if (mem_used < 1) mem_used = 1;

    draw_wallpaper();

    /* Top Panel with clickable command buttons */
    fill_rect(0, 0, fb_w, 32, rgb(14, 18, 26));
    fill_rect(0, 31, fb_w, 1, rgb(56, 78, 112));
    fill_rect(6, 4, 134, 24, rgb(28, 72, 130));
    draw_rect_outline(6, 4, 134, 24, rgb(86, 156, 214));
    draw_str(16, 8, "RV32 Linux", rgb(255, 255, 255), 1, 1, 138);
    for (int i = 0; i < NUM_TOP_BTNS; i++) {
        fill_rect(top_btns[i].x, 4, top_btns[i].w, 24, rgb(28, 36, 52));
        draw_rect_outline(top_btns[i].x, 4, top_btns[i].w, 24, rgb(56, 78, 112));
        draw_str(top_btns[i].x + 10, 8, top_btns[i].label, rgb(215, 232, 252), 1, 1, top_btns[i].x + top_btns[i].w - 4);
    }
    char status[128];
    snprintf(status, sizeof(status), "TM5800 867MHz | %d/%d MiB | 1280x600 | PS/2 LIVE", mem_used, mem_tot);
    draw_str(fb_w - (int)strlen(status) * 8 - 14, 8, status, rgb(155, 232, 190), 1, 1, fb_w - 6);

    /* Main Left Window: Interactive Terminal */
    draw_window(TX, TY, TW, TH, "Terminal  -  root@vaio-rv32: ~  (Type commands or click toolbar)", rgb(46, 204, 113), 1);
    draw_riscv_emblem(TX + 16, TY + 44);
    int ix = TX + 118, iy = TY + 42;
    draw_str(ix, iy,      "root@vaio-rv32  (ZERO-FLASH NATIVE TM5800 VLIW CMS)", rgb(86, 224, 160), 1, 1, TX + TW - 12);
    draw_str(ix, iy + 18, "------------------------------------------------------------------", rgb(64, 84, 110), 1, 1, TX + TW - 12);
    draw_str(ix, iy + 34, "Host    : Sony VAIO PCG-C1MSX PictureBook (2002)", rgb(235, 242, 255), 1, 1, TX + TW - 12);
    draw_str(ix, iy + 52, "CPU     : Transmeta Crusoe TM5800 867MHz -> RV32GC+Sv32", rgb(255, 214, 102), 1, 1, TX + TW - 12);
    draw_str(ix, iy + 70, "Display : ATI Mobility Radeon M6 (1280x600x32 simplefb)", rgb(130, 205, 255), 1, 1, TX + TW - 12);
    char memline[96];
    snprintf(memline, sizeof(memline), "Memory  : %d MiB used / %d MiB RV32 RAM (0 flash writes)", mem_used, mem_tot);
    draw_str(ix, iy + 88, memline, rgb(210, 224, 240), 1, 1, TX + TW - 12);

    term_exec("uname -a");
    term_exec("cat /proc/cpuinfo");
    term_exec("free -m");

    draw_right_panels(mem_used, mem_tot, mem_free);
    blit_rect(0, 0, fb_w, fb_h);
    redraw_terminal_body();
    update_cursor_vram(680, 480);
}

/* === i8042 PS/2 Keyboard + Trackpoint (MMIO @ 0x10001000 via /dev/mem) === */
static volatile uint8_t *i8042_mmio = NULL;
static int i8042_init_rc = -99;
static uint32_t i8042_diag0 = 0, i8042_diag1 = 0, i8042_diag2 = 0;
static uint8_t i8042_st0 = 0, i8042_cfg0 = 0xFF, i8042_ack = 0xFF, i8042_last_st = 0, i8042_last_b = 0;
static uint32_t i8042_rx_cnt = 0;

static inline uint8_t i8042_status(void) { return i8042_mmio[4]; }
static inline uint8_t i8042_read(void)   { return i8042_mmio[0]; }
static inline void i8042_wait_in(void) {
    for (int i = 0; i < 4000; i++) if (!(i8042_status() & 2)) return;
}
static inline void i8042_cmd(uint8_t c)  { i8042_wait_in(); i8042_mmio[4] = c; }
static inline void i8042_data(uint8_t b) { i8042_wait_in(); i8042_mmio[0] = b; }

static void i8042_flush(void) {
    for (int i = 0; i < 64 && (i8042_status() & 1); i++) (void)i8042_read();
}

static uint8_t i8042_aux_send(uint8_t b) {
    i8042_cmd(0xD4);
    i8042_data(b);
    for (int i = 0; i < 40000; i++) {
        if (i8042_status() & 1) return i8042_read();
    }
    return 0xFF;
}

static int i8042_init(void) {
    mknod("/dev/mem", S_IFCHR | 0600, makedev(1, 1));
    int mfd = open("/dev/mem", O_RDWR | O_SYNC);
    if (mfd < 0) return -1;
    void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, I8042_PHYS_BASE);
    close(mfd);
    if (p == MAP_FAILED) return -1;
    i8042_mmio = (volatile uint8_t *)p;

    /* Read x86 OHCI handoff + i8042 pre-init + LongRun MHz telemetry written by vaio_warm_loader */
    i8042_diag0 = *(volatile uint32_t *)(i8042_mmio + 0x10);
    i8042_diag1 = *(volatile uint32_t *)(i8042_mmio + 0x14);
    i8042_diag2 = *(volatile uint32_t *)(i8042_mmio + 0x18);
    i8042_st0 = i8042_status();
    i8042_flush();
    /* Test Stage-2 OUT8(0x64, 0x20) without disabling kbd/aux (preserves x86 pre-init!) */
    i8042_cmd(0x20);
    uint8_t cfg = 0xFF;
    for (int i = 0; i < 40000; i++) {
        if (i8042_status() & 1) { cfg = i8042_read(); break; }
    }
    i8042_cfg0 = cfg;
    uint8_t x86_ack = (uint8_t)((i8042_diag1 >> 16) & 0xFFU);
    if (cfg != 0xFF) {
        /* Stage-2 OUT8 works! Ensure polling + Set 1 + aux reporting active */
        cfg |= 0x40;
        cfg &= ~(0x33);
        i8042_cmd(0x60);
        i8042_data(cfg);
        i8042_cmd(0xAE);
        i8042_cmd(0xA8);
        i8042_ack = i8042_aux_send(0xF4);
        i8042_flush();
    } else {
        i8042_ack = x86_ack;
    }
    return 0;
}

static const char sc_norm[128] = {
    0, 27,'1','2','3','4','5','6','7','8','9','0','-','=','\b','\t',
    'q','w','e','r','t','y','u','i','o','p','[',']','\n', 0,'a','s',
    'd','f','g','h','j','k','l',';','\'','`', 0,'\\','z','x','c','v',
    'b','n','m',',','.','/', 0,'*', 0,' ', 0,
};
static const char sc_shift[128] = {
    0, 27,'!','@','#','$','%','^','&','*','(',')','_','+','\b','\t',
    'Q','W','E','R','T','Y','U','I','O','P','{','}','\n', 0,'A','S',
    'D','F','G','H','J','K','L',':','"','~', 0,'|','Z','X','C','V',
    'B','N','M','<','>','?', 0,'*', 0,' ', 0,
};

static void handle_click(int x, int y) {
    if (y >= 4 && y <= 28) {
        for (int i = 0; i < NUM_TOP_BTNS; i++) {
            if (x >= top_btns[i].x && x <= top_btns[i].x + top_btns[i].w) {
                term_exec(top_btns[i].cmd);
                redraw_terminal_body();
                return;
            }
        }
    }
}

static void draw_ps2_status(void) {
    char s[96];
    uint16_t hb = (uint16_t)(i8042_diag0 >> 16);
    uint16_t ha = (uint16_t)(i8042_diag0 & 0xFFFFU);
    uint16_t mb = (uint16_t)(i8042_diag2 >> 16);
    uint16_t ma = (uint16_t)(i8042_diag2 & 0xFFFFU);
    snprintf(s, sizeof(s), "CPU %u>%uMHz | HCE %x>%x | rv=%02x/%02x | rx=%u",
             mb, ma, hb, ha, i8042_cfg0, i8042_ack, i8042_rx_cnt);
    fill_rect(680, 4, fb_w - 686, 24, rgb(14, 18, 26));
    draw_str(686, 8, s, rgb(155, 232, 190), 1, 1, fb_w - 6);
    blit_rect(680, 4, fb_w - 686, 24);
    if (prev_cur_x >= 0) draw_cursor_overlay(cur_x, cur_y);
}

static void run_interactive_loop(void) {
    i8042_init_rc = i8042_init();
    i8042_last_st = i8042_mmio ? i8042_status() : 0xEE;
    draw_ps2_status();
    if (i8042_init_rc != 0) {
        for (;;) sleep(60);
    }
    int shift = 0, ctrl = 0, e0 = 0;
    uint8_t mpkt[3];
    int mcnt = 0;
    int prev_btn = 0;
    uint32_t ticks = 0;

    for (;;) {
        int moved = 0;
        int dx_acc = 0, dy_acc = 0;
        int clicked = 0;
        int got_any = 0;
        int budget = 64;
        while (budget-- > 0) {
            uint8_t st = i8042_status();
            i8042_last_st = st;
            if (!(st & 1)) break;
            uint8_t b = i8042_read();
            i8042_last_b = b;
            i8042_rx_cnt++;
            got_any = 1;
            if (st & 0x20) {
                /* PS/2 Aux (VAIO pointing stick) 3-byte packet */
                if (mcnt == 0 && !(b & 0x08)) continue; /* resync */
                mpkt[mcnt++] = b;
                if (mcnt == 3) {
                    mcnt = 0;
                    int dx = (int)(int8_t)mpkt[1];
                    int dy = (int)(int8_t)mpkt[2];
                    dx_acc += dx;
                    dy_acc -= dy;
                    moved = 1;
                    int btn = mpkt[0] & 1;
                    if (btn && !prev_btn) clicked = 1;
                    prev_btn = btn;
                }
            } else {
                /* PS/2 Keyboard Set-1 scancode */
                if (b == 0xE0) { e0 = 1; continue; }
                int rel = (b & 0x80) != 0;
                uint8_t code = b & 0x7F;
                if (e0) { e0 = 0; continue; }
                if (code == 0x2A || code == 0x36) { shift = !rel; continue; }
                if (code == 0x1D) { ctrl = !rel; continue; }
                if (rel) continue;
                char ch = shift ? sc_shift[code] : sc_norm[code];
                if (!ch) continue;
                if (ctrl && (ch == 'l' || ch == 'L')) {
                    term_count = 0;
                    redraw_terminal_body();
                } else if (ctrl && (ch == 'c' || ch == 'C')) {
                    cmd_len = 0; cmd_buf[0] = '\0';
                    redraw_terminal_body();
                } else if (ch == '\b') {
                    if (cmd_len > 0) {
                        cmd_buf[--cmd_len] = '\0';
                        redraw_cmd_from(cmd_len);
                    }
                } else if (ch == '\n') {
                    char run[80];
                    memcpy(run, cmd_buf, sizeof(run));
                    cmd_len = 0; cmd_buf[0] = '\0';
                    if (run[0]) term_exec(run);
                    redraw_terminal_body();
                } else if (ch >= 0x20 && ch < 0x7F && cmd_len < (int)sizeof(cmd_buf) - 1) {
                    int pos = cmd_len;
                    cmd_buf[cmd_len++] = ch;
                    cmd_buf[cmd_len] = '\0';
                    redraw_cmd_from(pos);
                }
            }
        }
        if (moved) update_cursor_vram(cur_x + dx_acc, cur_y + dy_acc);
        if (clicked) handle_click(cur_x, cur_y);
        if ((++ticks % 120) == 0) draw_ps2_status();
        if (!got_any) usleep(3000);
    }
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--ppm") == 0) {
        backbuf = calloc((size_t)fb_w * (size_t)fb_h, 4);
        fb_vram = NULL;
        render_desktop_initial();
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
    if (fd < 0) { perror("open /dev/fb0"); return 1; }
    struct fb_var_screeninfo vinfo;
    struct fb_fix_screeninfo finfo;
    if (ioctl(fd, FBIOGET_VSCREENINFO, &vinfo) < 0 || ioctl(fd, FBIOGET_FSCREENINFO, &finfo) < 0) {
        perror("fb ioctl"); return 1;
    }
    fb_w = (int)vinfo.xres;
    fb_h = (int)vinfo.yres;
    fb_stride_px = (int)(finfo.line_length / 4);
    size_t map_len = (size_t)finfo.line_length * (size_t)vinfo.yres;
    void *fb = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (fb == MAP_FAILED) { perror("mmap /dev/fb0"); return 1; }
    fb_vram = (volatile uint32_t *)fb;
    backbuf = calloc((size_t)fb_w * (size_t)fb_h, 4);
    if (!backbuf) return 1;

    render_desktop_initial();
    run_interactive_loop();
    return 0;
}
