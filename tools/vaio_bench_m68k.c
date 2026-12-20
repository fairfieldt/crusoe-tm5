/*
 * vaio_bench_m68k.c — Bare-metal Motorola 68000 port of tools/vaio_bench.c
 * for apples-to-apples x86 (Crusoe CMS 4.3.0#7) vs RV32 (TM5800 VLIW JIT)
 * vs Motorola 68000 (TM5800 Stage-2 VLIW JIT / Interpreter) benchmarking
 * on the Sony VAIO PCG-C1MSX (867 MHz Transmeta TM5800).
 *
 * Build:
 *   m68k-elf-gcc -m68000 -O2 -ffreestanding -nostdlib -T vaio_bench_m68k.ld \
 *       vaio_bench_m68k.c -lgcc -o vaio_bench_m68k.elf
 *
 * Runs the exact 7 portable compute/memory kernels from tools/vaio_bench.c
 * with identical working sets and identical deterministic 32-bit checksums:
 *   1. SHA-256 (int/rot):   0x2575e4cd
 *   2. Sieve (primes):      0x0000561c
 *   3. Dhrystone-class:     0xd5aec27b
 *   4. CoreMark-mix (MUL):  0x0c7ce436
 *   5. Quicksort (u32):     0x7fb12dd5
 *   6. Mem XOR blit:        0x43dd7e4d
 *   7. FP Mandelbrot (f64): 0xd6084e76
 *
 * Timing uses Stage-2 MMIO @ 0x00F80000..0x00F80014:
 *   0x00F80000 (W32/W8): console putc (COM1 + 80x25 VGA text @ 0xB8000)
 *   0x00F8000C (R32):    monotonic timer ticks (TM5800 HW TSC >> 6 @ 13,438,281 Hz,
 *                        or 8254 PIT @ 1,193,182 Hz when HW TSC flag is off)
 *   0x00F80010 (R32):    timer frequency in Hz
 *   0x00F80014 (R32):    Stage-2 JIT compiled block count (0 = interpreter)
 *
 * tools/vaio_bench_m68k040.c (Quadra 800 platform) includes this file with BENCH_KERNELS_ONLY for the
 * kernels; it has its own entry code, timer, screen output and an integer run_timed (there the FPU is
 * under test too, and must not be able to spoil the times).
 */

#include <stddef.h>
#include <stdint.h>

#ifndef BENCH_KERNELS_ONLY
#define MMIO_PUTC       (*(volatile uint8_t  *)0x00F80000UL)
#define MMIO_TIMER_TICK (*(volatile uint32_t *)0x00F8000CUL)
#define MMIO_TIMER_HZ   (*(volatile uint32_t *)0x00F80010UL)
#define MMIO_JIT_BLOCKS (*(volatile uint32_t *)0x00F80014UL)
#endif

#ifndef BENCH_QUICK
#define BENCH_QUICK 0
#endif

#ifndef BENCH_KERNELS_ONLY
extern uint8_t __bss_start[], __bss_end[];

int bench_main(void);

__asm__(
    ".section .text.entry, \"ax\"\n"
    ".globl _start\n"
    "_start:\n"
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
    "  stop    #0x2700\n"
    "3:\n"
    "  bra.s   3b\n"
);
#endif

/* --- Minimal freestanding libc + arena allocator (3 MiB @ 0x00100000..0x003FFFFF) --- */

void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    while (n--) *p++ = v;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}

static char *my_strcpy(char *dst, const char *src) {
    char *r = dst;
    while ((*dst++ = *src++) != 0) {}
    return r;
}

static int my_strcmp(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return (int)(uint8_t)*a - (int)(uint8_t)*b;
}

#define ARENA_BASE 0x00100000UL
static uintptr_t g_arena = ARENA_BASE;

static void arena_reset(void) { g_arena = ARENA_BASE; }

static void *arena_alloc(size_t sz) {
    g_arena = (g_arena + 15UL) & ~15UL;
    void *p = (void *)g_arena;
    g_arena += sz;
    return p;
}

static inline void clobber_mem(void *p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

#ifndef BENCH_KERNELS_ONLY
/* --- Console output helpers (COM1 + 80x25 VGA text) --- */

static void putc_out(char c) {
    if (c == '\n') MMIO_PUTC = '\r';
    MMIO_PUTC = (uint8_t)c;
}

static void puts_out(const char *s) {
    while (*s) putc_out(*s++);
}

static void put_pad(const char *s, int width, int left) {
    int len = 0;
    while (s[len]) len++;
    if (left) {
        puts_out(s);
        for (int i = len; i < width; i++) putc_out(' ');
    } else {
        for (int i = len; i < width; i++) putc_out(' ');
        puts_out(s);
    }
}

static void put_hex32(uint32_t v) {
    static const char hex[] = "0123456789abcdef";
    puts_out("0x");
    for (int i = 28; i >= 0; i -= 4) putc_out(hex[(v >> i) & 0xF]);
}

static void put_u32(uint32_t v) {
    char buf[12];
    int n = 0;
    if (v == 0) { putc_out('0'); return; }
    while (v) { buf[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n--) putc_out(buf[n]);
}

#endif

#ifndef BENCH_KERNELS_ONLY
static void fmt_fixed(char *out, double val, int dec) {
    if (val < 0.0) val = 0.0;
    uint32_t scale = (dec == 3) ? 1000u : 100u;
    uint32_t scaled = (uint32_t)(val * (double)scale + 0.5);
    uint32_t ip = scaled / scale;
    uint32_t fp = scaled % scale;
    char tmp[16];
    int n = 0;
    if (ip == 0) {
        tmp[n++] = '0';
    } else {
        while (ip) { tmp[n++] = (char)('0' + (ip % 10)); ip /= 10; }
    }
    int pos = 0;
    while (n--) out[pos++] = tmp[n];
    out[pos++] = '.';
    if (dec == 3) {
        out[pos++] = (char)('0' + (fp / 100) % 10);
        out[pos++] = (char)('0' + (fp / 10) % 10);
        out[pos++] = (char)('0' + fp % 10);
    } else {
        out[pos++] = (char)('0' + (fp / 10) % 10);
        out[pos++] = (char)('0' + fp % 10);
    }
    out[pos] = 0;
}

#endif

/* --- Monotonic 64-bit extended timer over 32-bit MMIO_TIMER_TICK --- */

#ifndef BENCH_KERNELS_ONLY
static uint32_t g_last_tick = 0;
static uint64_t g_total_ticks = 0;
#endif
static uint32_t g_timer_hz = 13438281u;

#ifndef BENCH_KERNELS_ONLY
static void timer_init(void) {
    g_timer_hz = MMIO_TIMER_HZ;
    if (g_timer_hz == 0) g_timer_hz = 13438281u;
    g_last_tick = MMIO_TIMER_TICK;
    g_total_ticks = 0;
}

static uint64_t now_ticks(void) {
    uint32_t cur = MMIO_TIMER_TICK;
    uint32_t delta = cur - g_last_tick;
    g_last_tick = cur;
    g_total_ticks += (uint64_t)delta;
    return g_total_ticks;
}

static double now_sec(void) {
    return (double)now_ticks() / (double)g_timer_hz;
}

#endif

static volatile uint32_t g_sink = 0;

#ifndef BENCH_KERNELS_ONLY
typedef double bench_num;
#define WORK(f64, num, den) (f64)
#define MIN_TIME(quick)     ((quick) ? 0.05 : 0.50)

static uint32_t run_timed(
    double min_sec,
    double work_per_rep,
    uint32_t (*rep_fn)(void *ctx),
    void *ctx,
    double *out_sec,
    double *out_rate
) {
    uint32_t reps = 0;
    uint32_t first_chk = 0;
    double t0 = now_sec(), dt = 0.0;
    do {
        uint32_t c = rep_fn(ctx);
        if (reps == 0) first_chk = c;
        g_sink ^= c;
        reps++;
        dt = now_sec() - t0;
    } while (dt < min_sec);
    if (dt < 1e-6) dt = 1e-6;
    *out_sec = dt;
    *out_rate = ((double)reps * work_per_rep) / dt;
    return first_chk;
}
#else
typedef uint32_t bench_num;             /* *out_sec in ms, *out_rate in 1/100 */
#define WORK(f64, num, den) (num), (den)
#define MIN_TIME(quick)     ((quick) ? 50 : 500)
static uint32_t run_timed(uint32_t min_ms, uint32_t work_num, uint32_t work_den, uint32_t (*rep_fn)(void *ctx),
                          void *ctx, uint32_t *out_ms, uint32_t *out_rate100);
#endif

/* =========================================================================
 * 1. Integer ALU / Bitwise / High-Register Pressure: SHA-256 (FIPS 180-4)
 * ========================================================================= */
static const uint32_t SHA_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i*4] << 24) | ((uint32_t)blk[i*4+1] << 16) |
               ((uint32_t)blk[i*4+2] << 8) | (uint32_t)blk[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

typedef struct { uint8_t *buf; size_t sz; } ShaCtx;
static uint32_t sha_rep(void *v) {
    ShaCtx *c = (ShaCtx *)v;
    uint32_t st[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    for (size_t off = 0; off < c->sz; off += 64) sha256_block(st, c->buf + off);
    return st[0] ^ st[3] ^ st[7];
}

static uint32_t bench_sha256(int quick, bench_num *out_sec, bench_num *out_rate) {
    arena_reset();
    size_t sz = quick ? (128 * 1024) : (512 * 1024);
    uint8_t *buf = (uint8_t *)arena_alloc(sz);
    for (size_t i = 0; i < sz; i++) buf[i] = (uint8_t)((i * 131 + 17) ^ (i >> 7));
    ShaCtx ctx = { buf, sz };
    g_sink ^= sha_rep(&ctx);
    return run_timed(MIN_TIME(quick), WORK((double)sz / (1024.0 * 1024.0), sz, 1048576u), sha_rep, &ctx, out_sec, out_rate);
}

/* =========================================================================
 * 2. Sieve of Eratosthenes (Integer Loops + Byte Array Stride Writes)
 * ========================================================================= */
static uint32_t sieve_once(uint8_t *flags, uint32_t limit) {
    memset(flags, 1, limit);
    flags[0] = flags[1] = 0;
    for (uint32_t p = 2; p * p < limit; p++) {
        if (flags[p]) {
            for (uint32_t m = p * p; m < limit; m += p) flags[m] = 0;
        }
    }
    uint32_t cnt = 0;
    for (uint32_t i = 2; i < limit; i++) cnt += flags[i];
    return cnt;
}

typedef struct { uint8_t *flags; uint32_t limit; } SieveCtx;
static uint32_t sieve_rep(void *v) {
    SieveCtx *c = (SieveCtx *)v;
    return sieve_once(c->flags, c->limit);
}

static uint32_t bench_sieve(int quick, bench_num *out_sec, bench_num *out_rate) {
    arena_reset();
    uint32_t limit = quick ? 100000u : 250000u;
    uint8_t *flags = (uint8_t *)arena_alloc(limit);
    SieveCtx ctx = { flags, limit };
    g_sink ^= sieve_rep(&ctx);
    return run_timed(MIN_TIME(quick), WORK(1.0, 1, 1), sieve_rep, &ctx, out_sec, out_rate);
}

/* =========================================================================
 * 3. Dhrystone-class Integer / Struct / Switch / String / Call-Ret Workload
 * ========================================================================= */
typedef struct DhryRec {
    struct DhryRec *next;
    int discr;
    int enum_comp;
    int int_comp;
    char str_comp[32];
} DhryRec;

static int __attribute__((noinline)) dhry_func2(const char *s1, const char *s2) {
    int i = 2;
    while (i <= 2 && s1[i] == s2[i]) i++;
    return my_strcmp(s1, s2) == 0 ? 1 : 0;
}

static void __attribute__((noinline)) dhry_proc6(int in_val, int *out_val) {
    switch (in_val) {
        case 0: *out_val = 0; break;
        case 1: *out_val = 2; break;
        case 2: *out_val = 3; break;
        case 3: *out_val = 1; break;
        default: *out_val = 0; break;
    }
}

static void __attribute__((noinline)) dhry_proc7(int a, int b, int *out) {
    int loc = a + 2;
    *out = b + loc;
}

static uint32_t __attribute__((noinline)) dhry_run(int loops) {
    DhryRec r1, r2;
    r1.next = &r2; r1.discr = 0; r1.enum_comp = 2; r1.int_comp = 40;
    my_strcpy(r1.str_comp, "DHRYSTONE PROGRAM, SOME STRING");
    r2 = r1; r2.next = NULL;
    int arr1[50];
    for (int i = 0; i < 50; i++) arr1[i] = i;
    char s1[32], s2[32];
    uint32_t acc = 0;
    for (int iter = 0; iter < loops; iter++) {
        my_strcpy(s1, "DHRYSTONE PROGRAM, 1'ST STRING");
        my_strcpy(s2, "DHRYSTONE PROGRAM, 2'ND STRING");
        s1[20] = (char)('0' + (iter & 7));
        clobber_mem(s1);
        clobber_mem(s2);
        int i1 = 2, i2 = 3, i3 = 0;
        int e1 = iter & 3;
        int eq = dhry_func2(s1, s2);
        while (i1 < i2) {
            i3 = 5 * i1 - i2;
            dhry_proc7(i1, i2, &i3);
            i1++;
        }
        dhry_proc6(e1, &r1.enum_comp);
        r2.int_comp = r1.int_comp + i3 + eq;
        int idx = (iter + i3) & 31;
        arr1[idx] = arr1[idx + 1] + r2.int_comp;
        r1.next->int_comp = arr1[idx];
        acc = (acc * 33u) ^ (uint32_t)(r1.next->int_comp + r1.enum_comp + s1[idx & 15]);
    }
    return acc;
}

static uint32_t dhry_rep(void *v) { return dhry_run(*(int *)v); }

static uint32_t bench_dhry(int quick, bench_num *out_sec, bench_num *out_rate) {
    int loops = quick ? 10000 : 50000;
    g_sink ^= dhry_run(1000);
    return run_timed(MIN_TIME(quick), WORK((double)loops / 1757.0, (uint32_t)loops, 1757), dhry_rep, &loops, out_sec, out_rate);
}

/* =========================================================================
 * 4. CoreMark-style Mixed Kernel (List + 16x16 Int Matrix + State + CRC16)
 * ========================================================================= */
static uint16_t crc16_step(uint16_t data, uint16_t crc) {
    for (int i = 0; i < 16; i++) {
        uint16_t x = (data ^ crc) & 1;
        crc >>= 1;
        if (x) crc ^= 0xA001;
        data >>= 1;
    }
    return crc;
}

static uint32_t __attribute__((noinline)) coremark_iter(int16_t *A, int16_t *B, int32_t *C, uint32_t seed) {
    A[seed & 255] = (int16_t)((A[seed & 255] + 1) & 0x7F);
    clobber_mem(A);
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            int32_t sum = 0;
            for (int k = 0; k < 16; k++) sum += (int32_t)A[i*16 + k] * (int32_t)B[k*16 + j];
            C[i*16 + j] = sum;
        }
    }
    uint16_t crc = (uint16_t)seed;
    int state = 0;
    for (int i = 0; i < 256; i++) {
        uint32_t v = (uint32_t)C[i];
        switch (state) {
            case 0: state = (v & 1) ? 1 : 2; break;
            case 1: state = (v & 2) ? 3 : 0; break;
            case 2: state = (v & 4) ? 0 : 3; break;
            default: state = (v & 8) ? 2 : 1; break;
        }
        crc = crc16_step((uint16_t)(v ^ (uint32_t)state), crc);
    }
    return crc;
}

typedef struct { int16_t A[256], B[256]; int32_t C[256]; int iters; } CmCtx;
static uint32_t cm_rep(void *v) {
    CmCtx *c = (CmCtx *)v;
    for (int i = 0; i < 256; i++) {
        c->A[i] = (int16_t)((i * 7 + 3) & 0xFF) - 128;
        c->B[i] = (int16_t)((i * 13 + 5) & 0xFF) - 128;
    }
    uint32_t chk = 0;
    for (int i = 0; i < c->iters; i++) chk = (chk << 5) ^ chk ^ coremark_iter(c->A, c->B, c->C, (uint32_t)i);
    return chk;
}

static uint32_t bench_coremark(int quick, bench_num *out_sec, bench_num *out_rate) {
    CmCtx ctx;
    ctx.iters = quick ? 10 : 40;
    g_sink ^= cm_rep(&ctx);
    return run_timed(MIN_TIME(quick), WORK((double)ctx.iters, (uint32_t)ctx.iters, 1), cm_rep, &ctx, out_sec, out_rate);
}

/* =========================================================================
 * 5. Quicksort (Branch-Heavy Recursive Divide & Conquer)
 * ========================================================================= */
static void qsort_u32(uint32_t *a, int lo, int hi) {
    while (lo < hi) {
        uint32_t pivot = a[(lo + hi) >> 1];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                uint32_t t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (j - lo < hi - i) {
            if (lo < j) qsort_u32(a, lo, j);
            lo = i;
        } else {
            if (i < hi) qsort_u32(a, i, hi);
            hi = j;
        }
    }
}

typedef struct { uint32_t *arr; int n; } QsCtx;
static uint32_t qs_rep(void *v) {
    QsCtx *c = (QsCtx *)v;
    uint32_t x = 0xCAFEBABE;
    for (int i = 0; i < c->n; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; c->arr[i] = x; }
    qsort_u32(c->arr, 0, c->n - 1);
    uint32_t chk = c->arr[0] ^ c->arr[c->n/2] ^ c->arr[c->n-1];
    for (int i = 1; i < c->n; i++) if (c->arr[i] < c->arr[i-1]) chk = 0xBAD00000;
    return chk;
}

static uint32_t bench_qsort(int quick, bench_num *out_sec, bench_num *out_rate) {
    arena_reset();
    int n = quick ? 10000 : 40000;
    uint32_t *arr = (uint32_t *)arena_alloc((size_t)n * sizeof(uint32_t));
    QsCtx ctx = { arr, n };
    g_sink ^= qs_rep(&ctx);
    return run_timed(MIN_TIME(quick), WORK((double)n / 1e6, (uint32_t)n, 1000000u), qs_rep, &ctx, out_sec, out_rate);
}

/* =========================================================================
 * 6. Memory Bandwidth: 32-bit word copy/XOR blit (1 MiB src + 1 MiB dst)
 * ========================================================================= */
typedef struct { uint32_t *src, *dst; size_t words; } MemCtx;
static uint32_t mem_rep(void *v) {
    MemCtx *c = (MemCtx *)v;
    uint32_t chk = 0;
    for (int r = 0; r < 4; r++) {
        uint32_t mask = (uint32_t)r;
        for (size_t i = 0; i < c->words; i++) c->dst[i] = c->src[i] ^ mask;
        clobber_mem(c->dst);
        chk ^= c->dst[(size_t)r * 997 % c->words];
        uint32_t *t = c->src; c->src = c->dst; c->dst = t;
    }
    return chk ^ c->src[0] ^ c->src[c->words/2] ^ c->src[c->words-1];
}

static uint32_t bench_mem_bw(int quick, bench_num *out_sec, bench_num *out_rate) {
    arena_reset();
    size_t sz = 1024 * 1024;
    uint32_t *src = (uint32_t *)arena_alloc(sz);
    uint32_t *dst = (uint32_t *)arena_alloc(sz);
    size_t words = sz / 4;
    for (size_t i = 0; i < words; i++) src[i] = (uint32_t)(i * 0x9e3779b1u);
    MemCtx ctx = { src, dst, words };
    g_sink ^= mem_rep(&ctx);
    for (size_t i = 0; i < words; i++) ctx.src[i] = (uint32_t)(i * 0x9e3779b1u);
    return run_timed(MIN_TIME(quick), WORK(8.0 * (double)sz / (1024.0 * 1024.0), 8 * sz, 1048576u), mem_rep, &ctx, out_sec, out_rate);
}

/* =========================================================================
 * 7. Double-Precision Floating Point (Mandelbrot 80x60, max 64 iters)
 *    68000 software IEEE-754 f64 (libgcc) vs RV32 HW-FPU / x86 x87.
 * ========================================================================= */
typedef struct { int W, H; uint64_t flops; } FpCtx;
static uint32_t fp_rep(void *v) {
    FpCtx *c = (FpCtx *)v;
    int max_it = 64;
    uint64_t total_it = 0;
    uint32_t chk = 0;
    for (int y = 0; y < c->H; y++) {
        double ci = -1.2 + 2.4 * (double)y / (double)c->H;
        for (int x = 0; x < c->W; x++) {
            double cr = -2.0 + 2.6 * (double)x / (double)c->W;
            double zr = 0.0, zi = 0.0;
            int it = 0;
            while (it < max_it) {
                double zr2 = zr * zr;
                double zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it++;
            }
            total_it += (uint64_t)it;
            chk = (chk * 131u) ^ (uint32_t)it;
        }
    }
    c->flops = total_it * 7;
    return chk;
}

static uint32_t bench_fp_mandel(int quick, bench_num *out_sec, bench_num *out_rate) {
    FpCtx ctx = { quick ? 48 : 80, quick ? 36 : 60, 0 };
    g_sink ^= fp_rep(&ctx);
    return run_timed(MIN_TIME(quick), WORK((double)ctx.flops / 1e6, (uint32_t)ctx.flops, 1000000u), fp_rep, &ctx, out_sec, out_rate);
}

#ifndef BENCH_KERNELS_ONLY
int bench_main(void) {
    int quick = BENCH_QUICK;
    timer_init();

    puts_out("\n=== VAIO PCG-C1MSX Motorola 68000 Benchmark (");
    puts_out(quick ? "QUICK" : "STANDARD");
    puts_out(") ===\n");
    puts_out("CPU: MC68000 on TM5800 | GCC 16.2 -m68000 -O2 | Hz=");
    put_u32(g_timer_hz);
    puts_out(" | JB=");
    put_u32(MMIO_JIT_BLOCKS);
    puts_out("\n\n");
    puts_out("Benchmark            | Time (s) | Throughput/Score |   Checksum\n");
    puts_out("---------------------+----------+------------------+-----------\n");

    struct {
        const char *name;
        const char *unit;
        uint32_t (*fn)(int, double *, double *);
    } tests[] = {
        {"SHA-256 (int/rot)",  "MiB/s",   bench_sha256},
        {"Sieve (primes)",     "runs/s",  bench_sieve},
        {"Dhrystone-class",    "DMIPS",   bench_dhry},
        {"CoreMark-mix (MUL)", "iter/s",  bench_coremark},
        {"Quicksort (u32)",    "Mkeys/s", bench_qsort},
        {"Mem XOR blit",       "MiB/s",   bench_mem_bw},
        {"FP Mandelbrot (f64)","MFLOPS",  bench_fp_mandel},
    };

    double total_t = 0.0;
    for (size_t i = 0; i < sizeof(tests)/sizeof(tests[0]); i++) {
        double dt = 0.0, rate = 0.0;
        uint32_t chk = tests[i].fn(quick, &dt, &rate);
        total_t += dt;
        char tbuf[20], rbuf[20];
        fmt_fixed(tbuf, dt, 3);
        fmt_fixed(rbuf, rate, 2);
        put_pad(tests[i].name, 20, 1);
        puts_out(" | ");
        put_pad(tbuf, 8, 0);
        puts_out(" | ");
        put_pad(rbuf, 9, 0);
        putc_out(' ');
        put_pad(tests[i].unit, 6, 1);
        puts_out(" | ");
        put_hex32(chk);
        putc_out('\n');
    }
    puts_out("---------------------+----------+------------------+-----------\n");
    char totbuf[20];
    fmt_fixed(totbuf, total_t, 3);
    puts_out("Total wall time: ");
    puts_out(totbuf);
    puts_out(" s | JB_end=");
    put_u32(MMIO_JIT_BLOCKS);
    puts_out("\nDONE\n");
    return 0;
}
#endif
