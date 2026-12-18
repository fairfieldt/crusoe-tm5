/*
 * rv32_linux_stress.c — Dependency-free Linux userspace OS stress & acceptance suite
 * for Crusoe TM5800 Stage-2 RV32GC+Sv32 (and x86-linux-musl apples-to-apples check).
 *
 * Build:
 *   zig cc -target riscv32-linux-musl -mcpu=generic_rv32+m+a+f+d+c -mabi=ilp32d \
 *       -O2 -static tools/rv32_linux_stress.c -o build/rv32-linux-stress-rv32 -lm -lpthread
 *   zig cc -target x86-linux-musl -mcpu=i686 \
 *       -O2 -static tools/rv32_linux_stress.c -o build/rv32-linux-stress-x86 -lm -lpthread
 *
 * Usage:
 *   rv32-linux-stress [--quick | --full] [--suite NAME] [--list]
 *     --quick : ~2-3 seconds on VAIO (default)
 *     --full  : ~20-30 seconds on VAIO
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#pragma STDC FENV_ACCESS ON

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t f64_to_u64(double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static inline double u64_to_f64(uint64_t u) {
    double d;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t hash_mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

/* =========================================================================
 * Suite 1: FPU sstatus.FS Preemption & SIGALRM Signal-Frame Torture
 * ========================================================================= */

static volatile sig_atomic_t g_fpu_alarms = 0;
static volatile double g_sig_fp_sink = 0.0;

static void fpu_sigalrm_handler(int sig) {
    (void)sig;
    g_fpu_alarms++;
    /* Deliberately touch FP registers inside the signal handler to stress
     * kernel signal-frame FPU save/restore and sstatus.FS transitions! */
    volatile double a = 3.14159265358979323846;
    volatile double b = 2.71828182845904523536;
    volatile double c = fma(a, b, (double)g_fpu_alarms * 0.125);
    g_sig_fp_sink = sqrt(c);
}

typedef struct {
    int tid;
    int iters;
    int errors;
    uint32_t checksum;
} FpuWorkerArgs;

static void *fpu_preempt_worker(void *arg) {
    FpuWorkerArgs *w = (FpuWorkerArgs *)arg;
    const uint64_t base_tag = ((uint64_t)(w->tid + 1) << 40) | 0x3ff0000000000000ULL;
    /* 12 distinct bit-exact normal IEEE-754 double patterns per thread */
    uint64_t exp_bits[12];
    double vals[12];
    for (int i = 0; i < 12; i++) {
        exp_bits[i] = base_tag | ((uint64_t)(i + 1) << 28) | (uint64_t)(0x12345u * (uint32_t)(w->tid * 13 + i + 1));
        vals[i] = u64_to_f64(exp_bits[i]);
    }
    uint32_t exp_f32_bits = 0x3f800000u | ((uint32_t)(w->tid + 1) << 18) | (uint32_t)(0x5a5u + w->tid * 17);
    float exp_f32 = u32_to_f32(exp_f32_bits);

    uint32_t chk = 0x13579bdfu ^ (uint32_t)w->tid;

#if defined(__riscv) && defined(__riscv_flen) && (__riscv_flen >= 64)
    /* Pin ALL 12 callee-saved FP registers (fs0..fs11) across sched_yield(),
     * SIGALRM signals, and FMADD.D / FSQRT.D / FDIV.D / FCVT operations! */
    register double r0  __asm__("fs0")  = vals[0];
    register double r1  __asm__("fs1")  = vals[1];
    register double r2  __asm__("fs2")  = vals[2];
    register double r3  __asm__("fs3")  = vals[3];
    register double r4  __asm__("fs4")  = vals[4];
    register double r5  __asm__("fs5")  = vals[5];
    register double r6  __asm__("fs6")  = vals[6];
    register double r7  __asm__("fs7")  = vals[7];
    register double r8  __asm__("fs8")  = vals[8];
    register double r9  __asm__("fs9")  = vals[9];
    register double r10 __asm__("fs10") = vals[10];
    register double r11 __asm__("fs11") = vals[11];

    for (int iter = 0; iter < w->iters; iter++) {
        /* Force scheduler context switch while fs0..fs11 are live & dirty */
        sched_yield();

        /* Perform FMADD.D, FSQRT.D, FDIV.D, FCVT.S.D/FCVT.D.S on temporary regs */
        double tmp_a = r0;
        double tmp_b = r1;
        double tmp_c = r2;
        double acc;
        __asm__ volatile(
            "fmadd.d %0, %1, %2, %3\n"
            "fsqrt.d %0, %0\n"
            "fdiv.d  %0, %0, %1\n"
            : "=&f"(acc)
            : "f"(tmp_a), "f"(tmp_b), "f"(tmp_c)
        );
        float fconv = (float)acc;
        double dback = (double)fconv;
        int32_t iconv = (int32_t)(dback * 1024.0);
        chk = hash_mix(chk, (uint32_t)iconv ^ f32_to_u32(exp_f32));

        /* Check ZERO bit-flips across ALL 12 callee-saved FP registers */
        double cur[12] = { r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11 };
        for (int i = 0; i < 12; i++) {
            if (f64_to_u64(cur[i]) != exp_bits[i]) {
                if (w->errors < 4) {
                    fprintf(stderr,
                        "  [fpu_preempt] tid=%d iter=%d fs%d CORRUPT: got=0x%016llx exp=0x%016llx\n",
                        w->tid, iter, i,
                        (unsigned long long)f64_to_u64(cur[i]),
                        (unsigned long long)exp_bits[i]);
                }
                w->errors++;
            }
        }
        if (f32_to_u32(exp_f32) != exp_f32_bits) {
            w->errors++;
        }
        /* Keep pinned regs live across the loop */
        __asm__ volatile(""
            : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3), "+f"(r4), "+f"(r5),
              "+f"(r6), "+f"(r7), "+f"(r8), "+f"(r9), "+f"(r10), "+f"(r11));
    }
#else
    double live[12];
    memcpy(live, vals, sizeof(live));
    for (int iter = 0; iter < w->iters; iter++) {
        sched_yield();
        double acc = fma(live[0], live[1], live[2]);
        acc = sqrt(acc) / live[0];
        float fconv = (float)acc;
        double dback = (double)fconv;
        int32_t iconv = (int32_t)(dback * 1024.0);
        chk = hash_mix(chk, (uint32_t)iconv ^ f32_to_u32(exp_f32));
        for (int i = 0; i < 12; i++) {
            if (f64_to_u64(live[i]) != exp_bits[i]) {
                w->errors++;
            }
        }
    }
#endif

    w->checksum = chk;
    return NULL;
}

static int suite_fpu_preempt(int full, uint32_t *out_chk) {
    const int nthreads = 4;
    const int iters = full ? 4000 : 600;
    g_fpu_alarms = 0;

    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = fpu_sigalrm_handler;
    sa.sa_flags = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGALRM, &sa, &old_sa) != 0) {
        perror("sigaction(SIGALRM)");
        return 1;
    }

    struct itimerval it, old_it;
    memset(&it, 0, sizeof(it));
    it.it_interval.tv_usec = 5000; /* 5 ms periodic preemption */
    it.it_value.tv_usec = 5000;
    setitimer(ITIMER_REAL, &it, &old_it);

    pthread_t th[4];
    FpuWorkerArgs args[4];
    for (int i = 0; i < nthreads; i++) {
        args[i].tid = i;
        args[i].iters = iters;
        args[i].errors = 0;
        args[i].checksum = 0;
        if (pthread_create(&th[i], NULL, fpu_preempt_worker, &args[i]) != 0) {
            perror("pthread_create");
            setitimer(ITIMER_REAL, &old_it, NULL);
            sigaction(SIGALRM, &old_sa, NULL);
            return 1;
        }
    }

    int total_errors = 0;
    uint32_t chk = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total_errors += args[i].errors;
        chk ^= args[i].checksum;
    }

    memset(&it, 0, sizeof(it));
    setitimer(ITIMER_REAL, &it, NULL);
    sigaction(SIGALRM, &old_sa, NULL);

    *out_chk = chk;
    if (total_errors != 0) {
        fprintf(stderr, "  [fpu_preempt] FAILED with %d bit-flip errors (alarms=%d)\n",
                total_errors, (int)g_fpu_alarms);
        return 1;
    }
    return 0;
}

/* =========================================================================
 * Suite 2: IEEE-754 Corner-Case Matrix (All Rounding Modes, Subnormals, NaNs)
 * ========================================================================= */

static int check_u64(const char *label, uint64_t got, uint64_t exp) {
    if (got != exp) {
        fprintf(stderr, "  [ieee754] FAIL %s: got=0x%016llx exp=0x%016llx\n",
                label, (unsigned long long)got, (unsigned long long)exp);
        return 1;
    }
    return 0;
}

static int check_u32(const char *label, uint32_t got, uint32_t exp) {
    if (got != exp) {
        fprintf(stderr, "  [ieee754] FAIL %s: got=0x%08x exp=0x%08x\n", label, got, exp);
        return 1;
    }
    return 0;
}

static int suite_ieee754_matrix(int full, uint32_t *out_chk) {
    int errs = 0;
    uint32_t chk = 0x2468ace0u;
    int saved_rm = fegetround();

    /* 1. All 4 standard C99 rounding modes on exact 1/3 and -1/3 (double & float) */
    const int rms[4] = { FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD };
    const uint64_t exp_div_pos[4] = {
        0x3fd5555555555555ULL, /* RNE */
        0x3fd5555555555555ULL, /* RTZ */
        0x3fd5555555555555ULL, /* RDN */
        0x3fd5555555555556ULL, /* RUP */
    };
    const uint64_t exp_div_neg[4] = {
        0xbfd5555555555555ULL, /* RNE */
        0xbfd5555555555555ULL, /* RTZ */
        0xbfd5555555555556ULL, /* RDN */
        0xbfd5555555555555ULL, /* RUP */
    };
    const uint32_t exp_fdiv_pos[4] = {
        0x3eaaaaabU, /* RNE */
        0x3eaaaaaaU, /* RTZ */
        0x3eaaaaaaU, /* RDN */
        0x3eaaaaabU, /* RUP */
    };
    const uint64_t exp_zsum[4] = {
        0x0000000000000000ULL, /* (+0.0)+(-0.0) = +0.0 */
        0x0000000000000000ULL,
        0x8000000000000000ULL, /* FE_DOWNWARD: (+0.0)+(-0.0) = -0.0! */
        0x0000000000000000ULL,
    };

    const int reps = full ? 200 : 10;
    for (int r = 0; r < reps; r++) {
        for (int m = 0; m < 4; m++) {
            if (fesetround(rms[m]) != 0) {
                fprintf(stderr, "  [ieee754] fesetround(%d) failed\n", rms[m]);
                errs++;
                continue;
            }
            volatile double one = 1.0, three = 3.0, mone = -1.0;
            volatile double dp = one / three;
            volatile double dn = mone / three;
            errs += check_u64("1.0/3.0", f64_to_u64(dp), exp_div_pos[m]);
            errs += check_u64("-1.0/3.0", f64_to_u64(dn), exp_div_neg[m]);

            volatile float fone = 1.0f, fthree = 3.0f;
            volatile float fp = fone / fthree;
            errs += check_u32("1.0f/3.0f", f32_to_u32(fp), exp_fdiv_pos[m]);

            /* Signed zeros */
            volatile double pz = u64_to_f64(0x0000000000000000ULL);
            volatile double nz = u64_to_f64(0x8000000000000000ULL);
            volatile double zs = pz + nz;
            errs += check_u64("(+0)+(-0)", f64_to_u64(zs), exp_zsum[m]);

            /* Overflow rounding: DBL_MAX + DBL_MAX -> +Inf (RNE/RUP) or DBL_MAX (RTZ/RDN) */
            volatile double dmax = u64_to_f64(0x7fefffffffffffffULL);
            volatile double ovf = dmax + dmax;
            uint64_t exp_ovf = (m == 0 || m == 3) ? 0x7ff0000000000000ULL : 0x7fefffffffffffffULL;
            errs += check_u64("DBL_MAX+DBL_MAX", f64_to_u64(ovf), exp_ovf);

            /* Underflow to subnormal & min_subnormal / 2 */
            volatile double min_sub = u64_to_f64(0x0000000000000001ULL);
            volatile double half_sub = min_sub * 0.5;
            uint64_t exp_uf = (m == 3) ? 0x0000000000000001ULL : 0x0000000000000000ULL;
            errs += check_u64("min_sub*0.5", f64_to_u64(half_sub), exp_uf);

            chk = hash_mix(chk, (uint32_t)(f64_to_u64(dp) ^ f64_to_u64(ovf) ^ f32_to_u32(fp)));
        }
    }

    fesetround(FE_TONEAREST);

#if defined(__riscv) && defined(__riscv_flen) && (__riscv_flen >= 64)
    /* Also test RISC-V 5th rounding mode: RMM (frm = 4, round to nearest, ties to max mag) */
    {
        volatile double half = 0.5, neg_half = -0.5, two_half = 2.5;
        int32_t r_pos = 0, r_neg = 0, r_two = 0;
        __asm__ volatile(
            "fcvt.w.d %0, %3, rmm\n"
            "fcvt.w.d %1, %4, rmm\n"
            "fcvt.w.d %2, %5, rmm\n"
            : "=r"(r_pos), "=r"(r_neg), "=r"(r_two)
            : "f"(half), "f"(neg_half), "f"(two_half)
        );
        errs += check_u32("fcvt.w.d(0.5, rmm)", (uint32_t)r_pos, 1u);
        errs += check_u32("fcvt.w.d(-0.5, rmm)", (uint32_t)r_neg, (uint32_t)-1);
        errs += check_u32("fcvt.w.d(2.5, rmm)", (uint32_t)r_two, 3u);
    }
#endif

    /* 2. Subnormals, infinities, NaN propagation, FMA exact cancellation, SQRT */
    {
        volatile double pz = u64_to_f64(0x0000000000000000ULL);
        volatile double nz = u64_to_f64(0x8000000000000000ULL);
        volatile double pinf = 1.0 / pz;
        volatile double ninf = 1.0 / nz;
        errs += check_u64("1/+0", f64_to_u64(pinf), 0x7ff0000000000000ULL);
        errs += check_u64("1/-0", f64_to_u64(ninf), 0xfff0000000000000ULL);
        errs += check_u64("(-0)+(-0)", f64_to_u64(nz + nz), 0x8000000000000000ULL);
        errs += check_u64("sqrt(-0)", f64_to_u64(sqrt(nz)), 0x8000000000000000ULL);

        volatile double nan1 = pinf - pinf;
        volatile double nan2 = pz * pinf;
        volatile double nan3 = sqrt(-1.0);
        if (!isnan(nan1) || !isnan(nan2) || !isnan(nan3)) {
            fprintf(stderr, "  [ieee754] FAIL NaN check\n");
            errs++;
        }

        /* FMA precision test: (1 + 2^-27)^2 - (1 + 2^-26) = 2^-54 (only exact with fused FMA!) */
        volatile double a = 1.0 + ldexp(1.0, -27);
        volatile double b = -(1.0 + ldexp(1.0, -26));
        volatile double exact_fma = fma(a, a, b);
        errs += check_u64("fma_cancel", f64_to_u64(exact_fma), f64_to_u64(ldexp(1.0, -54)));

        /* Subnormal arithmetic */
        volatile double sub1 = u64_to_f64(0x0008000000000000ULL); /* 2^-1023 */
        volatile double sub2 = u64_to_f64(0x0008000000000000ULL);
        errs += check_u64("sub+sub->norm", f64_to_u64(sub1 + sub2), 0x0010000000000000ULL);
        errs += check_u64("sqrt(2^-1074)", f64_to_u64(sqrt(u64_to_f64(1ULL))), f64_to_u64(ldexp(1.0, -537)));

        /* Float <-> Double conversion & float subnormal */
        volatile double d_fsub = ldexp(1.0, -149);
        volatile float f_fsub = (float)d_fsub;
        errs += check_u32("fcvt.s.d(2^-149)", f32_to_u32(f_fsub), 0x00000001u);
        errs += check_u64("fcvt.d.s(min_fsub)", f64_to_u64((double)f_fsub), f64_to_u64(d_fsub));

        chk = hash_mix(chk, (uint32_t)(f64_to_u64(exact_fma) >> 32));
    }

    fesetround(saved_rm);
    *out_chk = chk;
    return errs ? 1 : 0;
}

/* =========================================================================
 * Suite 3: Sv32 VM / fork() COW / mprotect / SIGSEGV Recovery Torture
 * ========================================================================= */

static volatile uintptr_t g_segv_expect_page = 0;
static volatile uintptr_t g_segv_got_addr = 0;
static volatile sig_atomic_t g_segv_count = 0;
static volatile sig_atomic_t g_segv_bad = 0;
static size_t g_pagesize = 4096;

static void vm_sigsegv_handler(int sig, siginfo_t *info, void *uctx) {
    (void)sig;
    (void)uctx;
    uintptr_t addr = (uintptr_t)info->si_addr;
    uintptr_t page = addr & ~(g_pagesize - 1);
    g_segv_got_addr = addr;
    if (page == g_segv_expect_page && page != 0) {
        if (mprotect((void *)page, g_pagesize, PROT_READ | PROT_WRITE) == 0) {
            g_segv_count++;
            return;
        }
    }
    g_segv_bad = 1;
    _exit(99);
}

static int suite_vm_cow_mprotect(int full, uint32_t *out_chk) {
    g_pagesize = (size_t)sysconf(_SC_PAGESIZE);
    const size_t npages = full ? 256 : 64;
    const size_t total_bytes = npages * g_pagesize;
    uint32_t chk = 0x55aa33ccu;

    /* Part A: fork() Copy-On-Write across 64..256 pages */
    uint32_t *buf = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) {
        perror("mmap COW");
        return 1;
    }
    const size_t words_per_page = g_pagesize / sizeof(uint32_t);
    for (size_t p = 0; p < npages; p++) {
        uint32_t pat = 0xA5000000u | (uint32_t)(p * 0x101u + 7u);
        buf[p * words_per_page] = pat;
        buf[p * words_per_page + words_per_page - 1] = ~pat;
    }

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        munmap(buf, total_bytes);
        return 1;
    }
    if (pid == 0) {
        /* Child: verify parent pattern, then dirty EVERY page to force COW */
        for (size_t p = 0; p < npages; p++) {
            uint32_t pat = 0xA5000000u | (uint32_t)(p * 0x101u + 7u);
            if (buf[p * words_per_page] != pat ||
                buf[p * words_per_page + words_per_page - 1] != ~pat) {
                _exit(11);
            }
            uint32_t cpat = 0x5A000000u | (uint32_t)(p * 0x313u + 19u);
            buf[p * words_per_page] = cpat;
            buf[p * words_per_page + words_per_page - 1] = ~cpat;
        }
        /* Re-verify child's COW pages */
        for (size_t p = 0; p < npages; p++) {
            uint32_t cpat = 0x5A000000u | (uint32_t)(p * 0x313u + 19u);
            if (buf[p * words_per_page] != cpat ||
                buf[p * words_per_page + words_per_page - 1] != ~cpat) {
                _exit(12);
            }
        }
        _exit(0);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "  [vm_cow] child failed (status=0x%x)\n", status);
        munmap(buf, total_bytes);
        return 1;
    }

    /* Parent: verify ALL pages remained completely untouched by child's COW writes! */
    for (size_t p = 0; p < npages; p++) {
        uint32_t pat = 0xA5000000u | (uint32_t)(p * 0x101u + 7u);
        if (buf[p * words_per_page] != pat ||
            buf[p * words_per_page + words_per_page - 1] != ~pat) {
            fprintf(stderr, "  [vm_cow] parent page %zu corrupted after child COW!\n", p);
            munmap(buf, total_bytes);
            return 1;
        }
        chk = hash_mix(chk, buf[p * words_per_page]);
    }
    munmap(buf, total_bytes);

    /* Part B: mprotect(PROT_READ -> PROT_WRITE) + SIGSEGV fault address & reg preservation */
    const size_t segv_pages = full ? 64 : 16;
    const size_t segv_bytes = segv_pages * g_pagesize;
    uint32_t *ro = mmap(NULL, segv_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ro == MAP_FAILED) {
        perror("mmap mprotect");
        return 1;
    }
    for (size_t p = 0; p < segv_pages; p++) {
        ro[p * words_per_page] = 0xC0010000u + (uint32_t)p;
    }
    if (mprotect(ro, segv_bytes, PROT_READ) != 0) {
        perror("mprotect PROT_READ");
        munmap(ro, segv_bytes);
        return 1;
    }

    struct sigaction sa, old_sa, old_bus;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = vm_sigsegv_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &old_sa) != 0) {
        perror("sigaction(SIGSEGV)");
        munmap(ro, segv_bytes);
        return 1;
    }
    sigaction(SIGBUS, &sa, &old_bus); /* macOS delivers SIGBUS for PROT_READ write */

    g_segv_count = 0;
    g_segv_bad = 0;
    for (size_t p = 0; p < segv_pages; p++) {
        /* Hold distinct values in local regs across the SIGSEGV + mprotect recovery */
        volatile uint32_t k1 = 0x11112222u ^ (uint32_t)p;
        volatile uint32_t k2 = 0x33334444u + (uint32_t)(p * 17u);
        uint32_t *target = &ro[p * words_per_page + (p & 31)];
        g_segv_expect_page = ((uintptr_t)target) & ~(g_pagesize - 1);
        g_segv_got_addr = 0;

        /* Deliberate write to PROT_READ page -> SIGSEGV -> handler unlocks -> re-executes! */
        *(volatile uint32_t *)target = 0xD00D0000u | (uint32_t)p;

        if (g_segv_got_addr != (uintptr_t)target) {
            fprintf(stderr, "  [vm_mprotect] page %zu si_addr mismatch: got=%p exp=%p\n",
                    p, (void *)g_segv_got_addr, (void *)target);
            sigaction(SIGSEGV, &old_sa, NULL);
            munmap(ro, segv_bytes);
            return 1;
        }
        if (*target != (0xD00D0000u | (uint32_t)p) ||
            k1 != (0x11112222u ^ (uint32_t)p) ||
            k2 != (0x33334444u + (uint32_t)(p * 17u))) {
            fprintf(stderr, "  [vm_mprotect] page %zu value/reg corrupted after SIGSEGV recovery!\n", p);
            sigaction(SIGSEGV, &old_sa, NULL);
            munmap(ro, segv_bytes);
            return 1;
        }
        chk = hash_mix(chk, *target);
    }

    sigaction(SIGSEGV, &old_sa, NULL);
    sigaction(SIGBUS, &old_bus, NULL);
    munmap(ro, segv_bytes);

    if (g_segv_count != (sig_atomic_t)segv_pages || g_segv_bad) {
        fprintf(stderr, "  [vm_mprotect] expected %zu SIGSEGVs, got %d\n",
                segv_pages, (int)g_segv_count);
        return 1;
    }
    *out_chk = chk;
    return 0;
}

/* =========================================================================
 * Suite 4: RV32A Atomics (AMO + LR/SC CAS) & Futex/Mutex Torture
 * ========================================================================= */

typedef struct {
    int tid;
    int iters;
    uint32_t *atomic_add;
    uint32_t *atomic_cas;
    uint32_t *atomic_xor;
    uint32_t *mutex_cnt;
    pthread_mutex_t *mtx;
} AtomicWorkerArgs;

static void *atomic_worker(void *arg) {
    AtomicWorkerArgs *w = (AtomicWorkerArgs *)arg;
    const uint32_t xor_mask = (w->tid & 1) ? 0x00ff00ffu : 0xff00ff00u;
    for (int i = 0; i < w->iters; i++) {
        /* 1. AMO fetch_add (amoadd.w) */
        __atomic_fetch_add(w->atomic_add, 1u, __ATOMIC_SEQ_CST);

        /* 2. CAS loop (lr.w / sc.w on RV32A!) */
        uint32_t cur = __atomic_load_n(w->atomic_cas, __ATOMIC_RELAXED);
        while (!__atomic_compare_exchange_n(w->atomic_cas, &cur, cur + 3u,
                                            1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            /* retry on sc.w contention */
        }

        /* 3. AMO fetch_xor (amoxor.w) */
        __atomic_fetch_xor(w->atomic_xor, xor_mask, __ATOMIC_RELAXED);

        /* 4. pthread_mutex (Linux futex contention) every 8 iters */
        if ((i & 7) == 0) {
            pthread_mutex_lock(w->mtx);
            (*w->mutex_cnt)++;
            pthread_mutex_unlock(w->mtx);
        }
    }
    return NULL;
}

static int suite_atomics_futex(int full, uint32_t *out_chk) {
    const int nthreads = 4;
    const int iters = full ? 100000 : 12000;
    uint32_t atomic_add = 0;
    uint32_t atomic_cas = 0;
    uint32_t atomic_xor = 0x12345678u;
    uint32_t mutex_cnt = 0;
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;

    pthread_t th[4];
    AtomicWorkerArgs args[4];
    for (int i = 0; i < nthreads; i++) {
        args[i].tid = i;
        args[i].iters = iters;
        args[i].atomic_add = &atomic_add;
        args[i].atomic_cas = &atomic_cas;
        args[i].atomic_xor = &atomic_xor;
        args[i].mutex_cnt = &mutex_cnt;
        args[i].mtx = &mtx;
        if (pthread_create(&th[i], NULL, atomic_worker, &args[i]) != 0) {
            perror("pthread_create atomic");
            return 1;
        }
    }
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
    }
    pthread_mutex_destroy(&mtx);

    const uint32_t exp_add = (uint32_t)(nthreads * iters);
    const uint32_t exp_cas = (uint32_t)(nthreads * iters * 3u);
    const uint32_t exp_mtx = (uint32_t)(nthreads * ((iters + 7) / 8));
    /* Even number of threads with each mask -> XOR cancels back to initial value! */
    const uint32_t exp_xor = 0x12345678u;

    if (atomic_add != exp_add || atomic_cas != exp_cas ||
        atomic_xor != exp_xor || mutex_cnt != exp_mtx) {
        fprintf(stderr,
            "  [atomics] FAIL add=%u(exp %u) cas=%u(exp %u) xor=0x%08x(exp 0x%08x) mtx=%u(exp %u)\n",
            atomic_add, exp_add, atomic_cas, exp_cas, atomic_xor, exp_xor, mutex_cnt, exp_mtx);
        return 1;
    }
    *out_chk = hash_mix(atomic_add, atomic_cas ^ mutex_cnt);
    return 0;
}

/* =========================================================================
 * Suite 5: RV32M Corner Cases, Jump-Table Stress, Self-Modifying fence.i & SIGILL
 * ========================================================================= */

static sigjmp_buf g_sigill_jmp;
static volatile sig_atomic_t g_sigill_caught = 0;

static void sigill_handler(int sig) {
    (void)sig;
    g_sigill_caught = 1;
    siglongjmp(g_sigill_jmp, 1);
}

/* Software 32x32->64 unsigned multiply oracle (no 64-bit mul helper dependency) */
static uint64_t soft_mulu64(uint32_t a, uint32_t b) {
    uint64_t res = 0, aa = a;
    for (int i = 0; i < 32; i++) {
        if ((b >> i) & 1u) res += (aa << i);
    }
    return res;
}

__attribute__((noinline))
static uint32_t jumptable_step(uint32_t state, uint32_t op) {
    switch (op & 15u) {
        case 0:  return state + 0x9e3779b9u;
        case 1:  return (state << 5) | (state >> 27);
        case 2:  return state ^ 0xa5a55a5au;
        case 3:  return state * 0x01000193u;
        case 4:  return ~state + 17u;
        case 5:  return (state >> 3) ^ (state << 11);
        case 6:  return state - 0x7f4a7c15u;
        case 7:  return (state & 0x00ff00ffu) | ((state << 8) & 0xff00ff00u);
        case 8:  return state + (state >> 7);
        case 9:  return state ^ (state << 13);
        case 10: return (state >> 16) | (state << 16);
        case 11: return state * 33u + 7u;
        case 12: return (state ^ 0xdeadbeefu) >> 1;
        case 13: return state + 0x12345678u;
        case 14: return (state << 1) ^ 0x04c11db7u;
        default: return state ^ (state >> 9);
    }
}

static int suite_rv32m_smc_signals(int full, uint32_t *out_chk) {
    int errs = 0;
    uint32_t chk = 0x77771111u;

    /* 1. RV32M corner cases: MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM/REMU */
    const uint32_t vals[] = {
        0u, 1u, 2u, 3u, 7u, 0x7fffffffu, 0x80000000u, 0xffffffffu,
        0x80000001u, 0x12345678u, 0x9abcdef0u, 0xffff0001u
    };
    const size_t nv = sizeof(vals) / sizeof(vals[0]);
    for (size_t i = 0; i < nv; i++) {
        for (size_t j = 0; j < nv; j++) {
            uint32_t ua = vals[i], ub = vals[j];
            int32_t sa = (int32_t)ua, sb = (int32_t)ub;

            uint64_t up = (uint64_t)ua * (uint64_t)ub;
            uint64_t up_ref = soft_mulu64(ua, ub);
            if (up != up_ref) {
                fprintf(stderr, "  [rv32m] mulu64 mismatch: %08x*%08x\n", ua, ub);
                errs++;
            }
            int64_t sp = (int64_t)sa * (int64_t)sb;
            uint64_t sp_ref = up_ref
                - ((sa < 0) ? ((uint64_t)ub << 32) : 0ULL)
                - ((sb < 0) ? ((uint64_t)ua << 32) : 0ULL);
            if ((uint64_t)sp != sp_ref) {
                fprintf(stderr, "  [rv32m] muls64 mismatch: %08x*%08x\n", ua, ub);
                errs++;
            }
            if (ub != 0u) {
                uint32_t uq = ua / ub, ur = ua % ub;
                if (uq * ub + ur != ua || ur >= ub) errs++;
                if (!(sa == INT32_MIN && sb == -1)) {
                    int32_t sq = sa / sb, sr = sa % sb;
                    if ((int32_t)((uint32_t)sq * (uint32_t)sb + (uint32_t)sr) != sa) errs++;
                }
            }
            chk = hash_mix(chk, (uint32_t)(up ^ (up >> 32) ^ (uint64_t)sp));
        }
    }

#if defined(__riscv)
    /* Explicit RISC-V ISA corner cases: INT32_MIN / -1, x / 0, x % 0 */
    {
        uint32_t q = 0, r = 0, uq = 0, ur = 0;
        uint32_t min_i = 0x80000000u, neg1 = 0xffffffffu, z = 0u, x = 0x12345678u;
        __asm__ volatile("div  %0, %1, %2" : "=r"(q)  : "r"(min_i), "r"(neg1));
        __asm__ volatile("rem  %0, %1, %2" : "=r"(r)  : "r"(min_i), "r"(neg1));
        errs += check_u32("div(INT_MIN,-1)", q, 0x80000000u);
        errs += check_u32("rem(INT_MIN,-1)", r, 0u);
        __asm__ volatile("div  %0, %1, %2" : "=r"(q)  : "r"(x), "r"(z));
        __asm__ volatile("rem  %0, %1, %2" : "=r"(r)  : "r"(x), "r"(z));
        __asm__ volatile("divu %0, %1, %2" : "=r"(uq) : "r"(x), "r"(z));
        __asm__ volatile("remu %0, %1, %2" : "=r"(ur) : "r"(x), "r"(z));
        errs += check_u32("div(x,0)",  q,  0xffffffffu);
        errs += check_u32("rem(x,0)",  r,  x);
        errs += check_u32("divu(x,0)", uq, 0xffffffffu);
        errs += check_u32("remu(x,0)", ur, x);
    }
#endif

    /* 2. Dense jump-table dispatch stress (indirect branches + RV32C) */
    const int jt_iters = full ? 500000 : 50000;
    uint32_t st = 0x12345678u;
    for (int i = 0; i < jt_iters; i++) {
        st = jumptable_step(st, (uint32_t)i ^ (st >> 4));
    }
    chk = hash_mix(chk, st);

#if defined(__riscv)
    /* 3. Real self-modifying code with fence.i on an RWX mmap page */
    {
        size_t pgsz = (size_t)sysconf(_SC_PAGESIZE);
        uint32_t *code = mmap(NULL, pgsz, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code == MAP_FAILED) {
            perror("mmap RWX smc");
            errs++;
        } else {
            typedef uint32_t (*smc_fn_t)(uint32_t);
            smc_fn_t fn = (smc_fn_t)(void *)code;
            uint32_t acc = 0;
            const int phases = full ? 16 : 6;
            for (int ph = 1; ph <= phases; ph++) {
                /* addi a0, a0, ph  -> (ph << 20) | (10 << 15) | (0 << 12) | (10 << 7) | 0x13 */
                code[0] = (((uint32_t)ph & 0xfffu) << 20) | (10u << 15) | (10u << 7) | 0x13u;
                /* jalr x0, ra, 0   -> (1 << 15) | 0x67 */
                code[1] = (1u << 15) | 0x67u;
                __asm__ volatile("fence.i" ::: "memory");
                for (int k = 0; k < 32; k++) {
                    acc = fn(acc);
                }
            }
            uint32_t exp_acc = (uint32_t)(32 * phases * (phases + 1) / 2);
            errs += check_u32("smc_fence_i", acc, exp_acc);
            munmap(code, pgsz);
            chk = hash_mix(chk, acc);
        }
    }
#endif

    /* 4. SIGILL exception delivery & siglongjmp recovery */
    {
        struct sigaction sa, old_sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = sigill_handler;
        sigemptyset(&sa.sa_mask);
        if (sigaction(SIGILL, &sa, &old_sa) != 0) {
            perror("sigaction(SIGILL)");
            errs++;
        } else {
            g_sigill_caught = 0;
            if (sigsetjmp(g_sigill_jmp, 1) == 0) {
#if defined(__riscv)
                __asm__ volatile(".word 0x00000000" ::: "memory");
#elif defined(__i386__) || defined(__x86_64__)
                __asm__ volatile("ud2" ::: "memory");
#elif defined(__aarch64__)
                __asm__ volatile(".word 0x00000000" ::: "memory");
#else
                raise(SIGILL);
#endif
                /* Must never fall through! */
                fprintf(stderr, "  [sigill] illegal instruction did NOT trap!\n");
                errs++;
            }
            sigaction(SIGILL, &old_sa, NULL);
            if (!g_sigill_caught) {
                fprintf(stderr, "  [sigill] SIGILL handler was not invoked!\n");
                errs++;
            }
        }
    }

    *out_chk = chk;
    return errs ? 1 : 0;
}

/* =========================================================================
 * Main Harness
 * ========================================================================= */

typedef struct {
    const char *name;
    const char *desc;
    int (*fn)(int full, uint32_t *out_chk);
} Suite;

static const Suite SUITES[] = {
    { "fpu_preempt",     "FPU sstatus.FS preemption + SIGALRM torture",   suite_fpu_preempt },
    { "ieee754_matrix",  "IEEE-754 rounding modes, subnormals, NaN/FMA",  suite_ieee754_matrix },
    { "vm_cow_mprotect", "Sv32 fork() COW + mprotect/SIGSEGV recovery",   suite_vm_cow_mprotect },
    { "atomics_futex",   "RV32A AMO/LR-SC atomics + pthread_mutex futex", suite_atomics_futex },
    { "rv32m_smc_sig",   "RV32M corners + jump-table + fence.i + SIGILL", suite_rv32m_smc_signals },
};

int main(int argc, char **argv) {
    int full = 0;
    const char *only = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--full") == 0) {
            full = 1;
        } else if (strcmp(argv[i], "--quick") == 0) {
            full = 0;
        } else if (strcmp(argv[i], "--list") == 0) {
            for (size_t s = 0; s < sizeof(SUITES) / sizeof(SUITES[0]); s++) {
                printf("%-18s %s\n", SUITES[s].name, SUITES[s].desc);
            }
            return 0;
        } else if (strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
            only = argv[++i];
        } else {
            fprintf(stderr, "Usage: %s [--quick|--full] [--suite NAME] [--list]\n", argv[0]);
            return 2;
        }
    }

    struct utsname u;
    memset(&u, 0, sizeof(u));
    uname(&u);
    printf("rv32_linux_stress (%s mode) on %s %s (%s)\n",
           full ? "full" : "quick", u.sysname, u.release, u.machine);

    double t_all = now_sec();
    int failed = 0, ran = 0;
    for (size_t s = 0; s < sizeof(SUITES) / sizeof(SUITES[0]); s++) {
        if (only && strcmp(only, SUITES[s].name) != 0) continue;
        ran++;
        uint32_t chk = 0;
        double t0 = now_sec();
        int rc = SUITES[s].fn(full, &chk);
        double dt = now_sec() - t0;
        printf("  [%-4s] %-18s %6.3fs  chk=0x%08x  (%s)\n",
               rc == 0 ? "PASS" : "FAIL", SUITES[s].name, dt, chk, SUITES[s].desc);
        fflush(stdout);
        if (rc != 0) failed++;
    }

    if (ran == 0) {
        fprintf(stderr, "No suite matched '%s'\n", only ? only : "");
        return 2;
    }

    printf("SUMMARY: %d/%d passed in %.3fs\n", ran - failed, ran, now_sec() - t_all);
    return failed ? 1 : 0;
}
