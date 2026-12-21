/*
 * vaio_bench_m68k040.c - the kernels of vaio_bench_m68k.c, bare metal on the native Stage-2 Quadra 800
 * platform (68040 JIT).  Built and packed by tm5/vaio_quadra_bench.py.
 *
 * Every kernel runs twice:
 *   MMU OFF   TC = 0, no transparent translation
 *   SYS7 MMU  the translation System 7.5.3 sets up with 32-bit addressing (read from a booted system):
 *             TC = $C000 (8 KiB pages); RAM, ROM and the $50F00000 I/O mapped 1:1, RAM and ROM
 *             copyback; ITT0/DTT0 = $F900C060 (video), ITT1/DTT1 = $807FC040; CACR = $80008000;
 *             supervisor mode.  The tables lie at the top of RAM.
 *
 * Timer: VIA1 timer 2, a 16-bit counter running at 783,360 Hz, which the platform derives from the TSC.  An
 * interrupt of timer 1 every 42 ms reads it, so that no wrap (84 ms) is missed.
 *
 * Screen: the DAFB's power-on mode, 640x480x8, 12x16 pixel characters.  Under each rate: repetitions / ms.
 * Before the benchmark, the FPU page: operations the core gives the TM5800 FPU that neither stock CMS nor the RV32
 * JIT has shown to work on the hardware (tm5/vaio_fpu_cases.py), expected and actual result of each mismatch.
 * Times and rates are computed with integers only: an FPU fault can spoil the Mandelbrot checksum, but not
 * the timings.
 */

#define BENCH_KERNELS_ONLY
#include "vaio_bench_m68k.c"
#include "bench_font.h"                 /* generated: FONT_FIRST, FONT_LAST, font5x7[][7] */
#include "bench_fpu_cases.h"            /* generated: FPU_GROUPS, FPU_CASES */

#ifndef BENCH_POWEROFF
#define BENCH_POWEROFF 0                /* emulator: switch the Mac off when done (ends the run) */
#endif

#define VIA1(n)  (*(volatile uint8_t *)(0x50F00000UL + ((n) << 9)))
#define VIA2(n)  (*(volatile uint8_t *)(0x50F02000UL + ((n) << 9)))
#define DAFB(o)  (*(volatile uint32_t *)(0xF9800000UL + (o)))
#define SCREEN   ((volatile uint32_t *)0xF9001000UL)
#define PITCH    0x400
#define COLS     53

#define VIA_HZ   783360u

static uint64_t now_ticks(void);

typedef struct {                        /* results for the emulator test (memory dump) */
    uint32_t magic, done, pages, secs_ms;
    struct { uint32_t rate100, ms, chk, reps; } r[2][7];
    uint32_t fpu_ok, fpu_cases, fpu_traps;
} BenchLog;
#define LOG ((volatile BenchLog *)0x00000800UL)

extern uint8_t __bss_start[], __bss_end[];
int bench_main(void);
void t1_irq(void);
void t1_tick(void);

__asm__(
    ".section .text.entry, \"ax\"\n"
    ".globl _start\n"
    "_start:\n"
    "  move.w  #0x2700, %sr\n"
    "  lea     0x00080000, %sp\n"
    "  lea     __bss_start, %a0\n"
    "  lea     __bss_end, %a1\n"
    "1:\n"
    "  cmpa.l  %a1, %a0\n"
    "  bcc.s   2f\n"
    "  clr.b   (%a0)+\n"
    "  bra.s   1b\n"
    "2:\n"
    "  jsr     bench_main\n"
    "3:\n"
    "  bra.s   3b\n"
    ".globl t1_irq\n"
    "t1_irq:\n"
    "  movem.l %d0-%d1/%a0-%a1, -(%sp)\n"
    "  jsr     t1_tick\n"
    "  movem.l (%sp)+, %d0-%d1/%a0-%a1\n"
    "  rte\n"
);

/* --- Timer --- */

static uint64_t g_ticks;
static uint16_t g_last;

static void timer_read(void) {          /* (interrupts off) */
    uint8_t h, l;
    do {
        h = VIA1(9);
        l = VIA1(8);
    } while (h != VIA1(9));
    uint16_t now = (uint16_t)(h << 8 | l);
    g_ticks += (uint16_t)(g_last - now);
    g_last = now;
}

void t1_tick(void) {
    VIA1(13) = 0x40;
    timer_read();
}

static void timer_start(void) {
    volatile uint32_t *vec = (volatile uint32_t *)0;
    __asm__ volatile("move.w #0x2700, %%sr" : : : "memory");
    for (int i = 25; i <= 30; i++) vec[i] = (uint32_t)t1_irq;   /* autovectors 1-6 */
    VIA1(11) = 0x40;                    /* ACR: T1 free-running, T2 counts the clock */
    VIA1(14) = 0x7F;
    VIA1(13) = 0x7F;
    VIA1(14) = 0xC0;                    /* IER: T1 only */
    VIA1(8) = 0xFF;
    VIA1(9) = 0xFF;
    g_last = 0xFFFF;
    VIA1(4) = 0xFF;
    VIA1(5) = 0x7F;
    __asm__ volatile("move.w #0x2000, %%sr" : : : "memory");
}

static uint64_t now_ticks(void) {
    uint64_t t;
    __asm__ volatile("move.w #0x2700, %%sr" : : : "memory");
    timer_read();
    t = g_ticks;
    __asm__ volatile("move.w #0x2000, %%sr" : : : "memory");
    return t;
}

static uint32_t g_reps;                 /* of the last run_timed */

static uint32_t run_timed(uint32_t min_ms, uint32_t work_num, uint32_t work_den, uint32_t (*rep_fn)(void *ctx),
                          void *ctx, uint32_t *out_ms, uint32_t *out_rate100) {
    uint32_t reps = 0, first_chk = 0, min_ticks = min_ms * (VIA_HZ / 1000), dt;
    uint64_t t0 = now_ticks();
    do {
        uint32_t c = rep_fn(ctx);
        if (reps == 0) first_chk = c;
        g_sink ^= c;
        reps++;
        dt = (uint32_t)(now_ticks() - t0);
    } while (dt < min_ticks);
    g_reps = reps;
    *out_ms = (uint32_t)(((uint64_t)dt * 1000 + VIA_HZ / 2) / VIA_HZ);
    uint64_t den = (uint64_t)dt * work_den;
    *out_rate100 = (uint32_t)(((uint64_t)reps * work_num * (100ull * VIA_HZ) + den / 2) / den);
    return first_chk;
}

/* --- Screen --- */

static const uint8_t COLORS[4][3] = {{0, 0, 0}, {255, 255, 255}, {255, 220, 80}, {255, 90, 90}};

static void screen_init(void) {
    DAFB(0x200) = 0;
    for (int i = 0; i < 256; i++)
        for (int c = 0; c < 3; c++) DAFB(0x210) = COLORS[i & 3][c];
    for (int y = 0; y < 480; y++)
        for (int x = 0; x < 160; x++) SCREEN[y * (PITCH / 4) + x] = 0;
}

static void put_at(int line, int col, const char *s, int color) {
    for (; *s && col < COLS; s++, col++) {
        int c = *s;
        if (c >= 'a' && c <= 'z') c -= 32;
        if (c < FONT_FIRST || c > FONT_LAST) c = ' ';
        for (int y = 0; y < 14; y++) {
            uint8_t bits = font5x7[c - FONT_FIRST][y >> 1];
            volatile uint8_t *p = (volatile uint8_t *)SCREEN + (line + y) * PITCH + col * 12 + 2;
            for (int x = 0; x < 10; x++) p[x] = (bits >> (4 - (x >> 1))) & 1 ? (uint8_t)color : 0;
        }
    }
}

static void put_right(int line, int end, const char *s, int color) {
    int n = 0;
    while (s[n]) n++;
    put_at(line, end - n, s, color);
}

static void hex8(char *out, uint32_t v) {
    for (int i = 0; i < 8; i++) out[i] = "0123456789ABCDEF"[(v >> (28 - 4 * i)) & 15];
    out[8] = 0;
}

static char *put_dec(char *out, uint32_t v, int min_digits) {
    char tmp[10];
    int n = 0;
    while (v || n < min_digits) { tmp[n++] = (char)('0' + v % 10); v /= 10; }
    while (n) *out++ = tmp[--n];
    *out = 0;
    return out;
}

static void fmt100(char *out, uint32_t v) {     /* v / 100 with two decimals */
    out = put_dec(out, v / 100, 1);
    *out++ = '.';
    put_dec(out, v % 100, 2);
}

/* --- MMU --- */

#define TABLES   0x01FC0000UL           /* root table, then pointer tables, then page tables */
#define CM_COPYBACK 0x20
#define CM_SERIAL   0x40
#define CM_NOCACHE  0x60

static uint32_t g_next_table, g_pages;

static uint32_t new_table(uint32_t size) {
    uint32_t t = g_next_table;
    g_next_table += size;
    for (uint32_t i = 0; i < size; i += 4) *(volatile uint32_t *)(t + i) = 0;
    return t;
}

static void map(uint32_t from, uint32_t len, uint32_t mode) {
    volatile uint32_t *root = (volatile uint32_t *)TABLES;
    for (uint32_t a = from; a < from + len; a += 0x2000) {
        volatile uint32_t *r = root + (a >> 25);
        if (!(*r & 2)) *r = new_table(512) | 0x2;
        volatile uint32_t *p = (volatile uint32_t *)(*r & ~511u) + ((a >> 18) & 127);
        if (!(*p & 2)) *p = new_table(128) | 0x2;
        volatile uint32_t *e = (volatile uint32_t *)(*p & ~127u) + ((a >> 13) & 31);
        *e = a | mode | 0x1;
        g_pages++;
    }
}

static void mmu_on(void) {
    g_next_table = TABLES;
    new_table(512);
    map(0x00000000, 0x02000000, CM_COPYBACK);
    map(0x40800000, 0x00100000, CM_COPYBACK);
    map(0x50F00000, 0x00040000, CM_SERIAL);
    map(0x50F40000, 0x00040000, CM_NOCACHE);
    __asm__ volatile(
        "cpusha  %%bc\n"
        "movec   %0, %%srp\n"
        "movec   %0, %%urp\n"
        "movec   %1, %%itt0\n"
        "movec   %1, %%dtt0\n"
        "movec   %2, %%itt1\n"
        "movec   %2, %%dtt1\n"
        "pflusha\n"
        "movec   %3, %%tc\n"
        "pflusha\n"
        : : "d"(TABLES), "d"(0xF900C060UL), "d"(0x807FC040UL), "d"(0xC000UL) : "memory");
}

/* --- FPU page --- */

/* Extended denormals raise "unsupported data type" (vector 55) like on a 68040.  Restoring the frame with the
 * exception marked as handled makes the core finish the operation with them, on the TM5800 FPU. */
void fpu_unsupp(void);
static volatile uint32_t g_fpu_traps;
__asm__(
    ".globl fpu_unsupp\n"
    "fpu_unsupp:\n"
    "  fsave   -(%sp)\n"
    "  addq.l  #1, g_fpu_traps\n"
    "  clr.b   72(%sp)\n"                /* E1, E3: exception handled */
    "  frestore (%sp)+\n"
    "  rte\n"
);

static void fpu_case(int op, uint32_t fpcr, const uint32_t *a, const uint32_t *b, uint32_t *r) {
#define OP(n, insn)                                                                                      \
    case n:                                                                                              \
        __asm__ volatile("fmovem.x (%0), %%fp0\n fmovem.x (%1), %%fp1\n fmove.l %3, %%fpcr\n " insn        \
                         "\n fmove.l #0, %%fpcr\n"                                                       \
                         : : "a"(a), "a"(b), "a"(r), "d"(fpcr) : "fp0", "fp1", "memory");                \
        break
#define X " %%fp1, %%fp0\n fmovem.x %%fp0, (%2)"
    r[0] = r[1] = r[2] = 0;
    switch (op) {
    OP(0, "fadd.x" X);
    OP(1, "fsub.x" X);
    OP(2, "fmul.x" X);
    OP(3, "fdiv.x" X);
    OP(4, "fsqrt.x %%fp0\n fmovem.x %%fp0, (%2)");
    OP(5, "fsadd.x" X);
    OP(6, "fssub.x" X);
    OP(7, "fsmul.x" X);
    OP(8, "fsdiv.x" X);
    OP(9, "fssqrt.x %%fp0\n fmovem.x %%fp0, (%2)");
    OP(10, "fsglmul.x" X);
    OP(11, "fsgldiv.x" X);
    OP(12, "fmove.s %%fp0, (%2)");
    OP(13, "fmove.d %%fp0, (%2)");
    }
#undef X
#undef OP
}

#define FPU_N       (sizeof FPU_CASES / sizeof FPU_CASES[0])
#define FPU_SHOWN   9                   /* mismatches on the screen */

static void fpu_page(void) {
    char buf[20];
    uint32_t r[3], n = 0, ok = 0, shown = 0;
    ((volatile uint32_t *)0)[55] = (uint32_t)fpu_unsupp;
    put_at(17, 1, "FPU TEST", 2);
    put_at(17, 12, BENCH_QUICK ? "QUICK" : BENCH_TAG, 2);
    for (uint32_t g = 0; g < sizeof FPU_GROUPS / sizeof FPU_GROUPS[0]; g++) {
        uint32_t gn = 0, gok = 0, line = 45 + 20 * g;
        put_at(line, 1, FPU_GROUPS[g], 1);
        for (uint32_t i = 0; i < FPU_N; i++) {
            if (FPU_CASES[i].group != g) continue;
            const uint32_t *e = FPU_CASES[i].e;
            fpu_case(FPU_CASES[i].op, FPU_CASES[i].fpcr, FPU_CASES[i].a, FPU_CASES[i].b, r);
            gn++;
            if (r[0] == e[0] && r[1] == e[1] && r[2] == e[2]) {
                gok++;
            } else if (shown < FPU_SHOWN) {     /* number of the case, expected, below it actual */
                uint32_t y = 190 + 30 * shown++;
                put_dec(buf, i, 3);
                put_at(y, 1, buf, 3);
                for (int w = 0; w < 3; w++) {
                    hex8(buf, e[w]);
                    put_at(y, 9 + 9 * w, buf, 1);
                    hex8(buf, r[w]);
                    put_at(y + 14, 9 + 9 * w, buf, 3);
                }
                put_at(y, 5, "EXP", 1);
                put_at(y + 14, 5, "GOT", 3);
            }
        }
        char *p = put_dec(buf, gok, 1);
        *p++ = '/';
        put_dec(p, gn, 1);
        put_right(line, 28, buf, gok == gn ? 1 : 3);
        put_at(line, 30, gok == gn ? "OK" : "BAD", gok == gn ? 1 : 3);
        n += gn;
        ok += gok;
    }
    LOG->fpu_ok = ok;
    LOG->fpu_cases = n;
    LOG->fpu_traps = g_fpu_traps;
    if (!BENCH_POWEROFF) {              /* time to read it: 5 s, 15 s if there is something to read */
        uint64_t t = now_ticks() + (ok == n ? 5 : 15) * VIA_HZ;
        while (now_ticks() < t) { }
    }
    for (uint32_t y = 0; y < 480; y++)
        for (int x = 0; x < 160; x++) SCREEN[y * (PITCH / 4) + x] = 0;
}

/* --- Main --- */

/* pixel lines; a character is 14 high */
#define Y_TITLE     17
#define Y_HEAD      57
#define Y_TEST(i)   (85 + 50 * (i))
#define Y_REPS      20                  /* below the rate */
#define Y_TOTAL     437
#define Y_DONE      461

static const struct {
    const char *name, *unit;
    uint32_t (*fn)(int, uint32_t *, uint32_t *);
    uint32_t chk;
} TESTS[7] = {
    {"SHA-256",    "MIB/S",  bench_sha256,    0x2575e4cd},
    {"SIEVE",      "RUNS/S", bench_sieve,     0x0000561c},
    {"DHRYSTONE",  "DMIPS",  bench_dhry,      0xd5aec27b},
    {"COREMARK",   "ITER/S", bench_coremark,  0x0c7ce436},
    {"QUICKSORT",  "MKEY/S", bench_qsort,     0x7fb12dd5},
    {"MEM XOR",    "MIB/S",  bench_mem_bw,    0x43dd7e4d},
    {"MANDELBROT", "MFLOPS", bench_fp_mandel, 0xd6084e76},
};

int bench_main(void) {
    char buf[20];
    uint32_t total = 0;

    __asm__ volatile("movec %0, %%cacr" : : "d"(0x80008000UL));
    LOG->magic = 0x42454E43;
    LOG->done = 0;
    timer_start();
    screen_init();
    fpu_page();
    put_at(Y_TITLE, 1, "TM5800 68040 JIT BENCHMARK", 2);
    put_at(Y_TITLE, 29, BENCH_QUICK ? "QUICK" : BENCH_TAG, 2);
    put_at(Y_HEAD, 1, "TEST", 2);
    put_right(Y_HEAD, 23, "MMU OFF", 2);
    put_right(Y_HEAD, 35, "SYS7 MMU", 2);
    put_at(Y_HEAD, 37, "UNIT", 2);
    put_at(Y_HEAD, 45, "CHECK", 2);
    for (int i = 0; i < 7; i++) {
        put_at(Y_TEST(i), 1, TESTS[i].name, 1);
        put_at(Y_TEST(i), 37, TESTS[i].unit, 1);
        put_at(Y_TEST(i) + Y_REPS, 37, "REPS/MS", 1);
    }
    for (int pass = 0; pass < 2; pass++) {
        if (pass) mmu_on();
        for (int i = 0; i < 7; i++) {
            uint32_t ms = 0, rate100 = 0;
            int line = Y_TEST(i), ok;
            put_right(line, pass ? 35 : 23, "RUN", 2);
            uint32_t chk = TESTS[i].fn(BENCH_QUICK, &ms, &rate100);
            ok = chk == TESTS[i].chk;
            put_right(line, pass ? 35 : 23, "   ", 0);
            fmt100(buf, rate100);
            put_right(line, pass ? 35 : 23, buf, ok ? 1 : 3);
            char *p = put_dec(buf, g_reps, 1);
            *p++ = '/';
            put_dec(p, ms, 1);
            put_right(line + Y_REPS, pass ? 35 : 23, buf, 1);
            if (!ok) hex8(buf, chk);    /* (the quick sizes have other checksums) */
            put_at(line + (ok ? 0 : pass * Y_REPS), 45, ok ? "OK" : buf, ok ? 1 : 3);
            LOG->r[pass][i].rate100 = rate100;
            LOG->r[pass][i].ms = ms;
            LOG->r[pass][i].chk = chk;
            LOG->r[pass][i].reps = g_reps;
            total += ms;
        }
    }
    LOG->pages = g_pages;
    LOG->secs_ms = (uint32_t)(now_ticks() * 1000 / VIA_HZ);
    put_at(Y_TOTAL, 1, "MEASURED", 1);
    fmt100(buf, (total + 5) / 10);
    put_right(Y_TOTAL, 23, buf, 1);
    put_at(Y_TOTAL, 24, "S  SINCE START", 1);
    fmt100(buf, (LOG->secs_ms + 5) / 10);
    put_right(Y_TOTAL, 46, buf, 1);
    put_at(Y_TOTAL, 47, "S", 1);
    put_at(Y_DONE, 1, "DONE", 2);
    put_at(Y_DONE, 24, "FPU TEST", 1);
    char *p = put_dec(buf, LOG->fpu_ok, 1);
    *p++ = '/';
    put_dec(p, LOG->fpu_cases, 1);
    put_right(Y_DONE, 46, buf, LOG->fpu_ok == LOG->fpu_cases ? 1 : 3);
    LOG->done = 1;
    if (BENCH_POWEROFF) {               /* VIA2 port B bit 2 = 0 */
        VIA2(2) = 0x04;
        VIA2(0) = 0x00;
    }
    return 0;
}
