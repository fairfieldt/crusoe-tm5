/*
 * Clean-room TM5800 (P95 VLIW) C lifting runtime header.
 *
 * Provides exact architectural primitives for lifted TM5800 C code so lifted
 * routines are both human-readable and host-compilable for differential
 * verification against tm5/tm5.py.
 */

#ifndef TM5_RUNTIME_H
#define TM5_RUNTIME_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct tm5_flags {
    uint8_t z;
    uint8_t s;
    uint8_t c;
    uint8_t o;
} tm5_flags_t;

typedef struct tm5_ctx {
    uint32_t r[64];            /* P95 integer register file; r[63] is always 0 */
    uint64_t w[32];            /* 64-bit wide/MMX/FPU significand register file */
    uint16_t w_hi[32];         /* upper 16 bits for 80-bit extended FP */
    uint32_t link;             /* CSR (0x460, 58) %link */
    uint32_t eflags;           /* CSR (0x460, 0) x86 EFLAGS */
    tm5_flags_t flags;         /* native TM5800 condition flags */
    uint32_t local[8][256];    /* LOCAL+0 .. LOCAL+7 indexed scratchpad words */
    uint32_t csr[4][64];       /* CSR banks: 0=0x460, 1=0x4e0, 2=0x560, 3=0x5e0 */
    uint32_t config[1024];     /* native config space (0x000..0xffc, word-indexed) */
    uint32_t fp_ctrl[4];       /* FP control/status regs */

    uint8_t *ram;              /* flat native RAM image (covers CMS + stack + BSS) */
    uint32_t ram_base;
    uint32_t ram_size;

    const uint8_t *rom;        /* optional ROM space */
    uint32_t rom_base;
    uint32_t rom_size;

    uint8_t *guest;            /* optional x86 guest memory space */
    uint32_t guest_base;
    uint32_t guest_size;

    uint64_t commits;          /* count of CMIT bundles executed */
    uint32_t trap_code;        /* nonzero if a CAT* hardware check trapped */
    uint32_t pci_data;         /* optional mock PCI data for HAL tests */
} tm5_ctx_t;

static inline void tm5_ctx_init(tm5_ctx_t *ctx, uint8_t *ram, uint32_t ram_base, uint32_t ram_size) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->ram = ram;
    ctx->ram_base = ram_base;
    ctx->ram_size = ram_size;
}

static inline void __tm5_cmit(tm5_ctx_t *ctx) {
    ctx->commits++;
}

static inline tm5_flags_t __tm5_flags_sub(uint32_t a, uint32_t b) {
    uint32_t diff = a - b;
    tm5_flags_t f;
    f.z = (diff == 0U);
    f.s = (uint8_t)(diff >> 31);
    f.c = (a < b);
    f.o = (uint8_t)(((a ^ b) & (a ^ diff)) >> 31);
    return f;
}

static inline tm5_flags_t __tm5_flags_logic(uint32_t res) {
    tm5_flags_t f;
    f.z = (res == 0U);
    f.s = (uint8_t)(res >> 31);
    f.c = 0U;
    f.o = 0U;
    return f;
}

static inline int __tm5_cc(tm5_flags_t f, unsigned cc) {
    int base = 0;
    switch (cc & ~1U) {
        case 0:  base = f.o; break;
        case 2:  base = f.c; break;
        case 4:  base = f.z; break;
        case 6:  base = (f.c || f.z); break;
        case 8:  base = f.s; break;
        case 12: base = (f.s != f.o); break;
        case 14: base = (f.z || (f.s != f.o)); break;
        default: base = 0; break;
    }
    return (cc & 1U) ? !base : base;
}

static inline int __tm5_x86_cc(uint32_t eflags, unsigned cc) {
    int cf = (eflags & 1U) != 0;
    int pf = (eflags & 4U) != 0;
    int zf = (eflags & 64U) != 0;
    int sf = (eflags & 128U) != 0;
    int of = (eflags & 2048U) != 0;
    int base = 0;
    switch (cc & ~1U) {
        case 0:  base = of; break;
        case 2:  base = cf; break;
        case 4:  base = zf; break;
        case 6:  base = (cf || zf); break;
        case 8:  base = sf; break;
        case 10: base = pf; break;
        case 12: base = (sf != of); break;
        case 14: base = (zf || (sf != of)); break;
        default: base = 0; break;
    }
    return (cc & 1U) ? !base : base;
}

static inline uint32_t __tm5_parity8(uint32_t v) {
    v &= 0xFFU;
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    return (~v) & 1U;
}

static inline uint32_t __tm5_x86_sub_flags(uint32_t old_ef, uint32_t a, uint32_t b, unsigned bits) {
    uint32_t mask = (bits == 32U) ? 0xFFFFFFFFU : ((1U << bits) - 1U);
    uint32_t sign = 1U << (bits - 1U);
    uint32_t aa = a & mask;
    uint32_t bb = b & mask;
    uint32_t res = (aa - bb) & mask;
    uint32_t cf = (aa < bb) ? 1U : 0U;
    uint32_t pf = __tm5_parity8(res) << 2;
    uint32_t af = (aa ^ bb ^ res) & 16U;
    uint32_t zf = (res == 0U) ? 64U : 0U;
    uint32_t sf = (res & sign) ? 128U : 0U;
    uint32_t of = (((aa ^ bb) & (aa ^ res)) & sign) ? 2048U : 0U;
    return (old_ef & ~0x8D5U) | cf | pf | af | zf | sf | of;
}

static inline uint32_t __tm5_x86_add_flags(uint32_t old_ef, uint32_t a, uint32_t b, unsigned bits) {
    uint32_t mask = (bits == 32U) ? 0xFFFFFFFFU : ((1U << bits) - 1U);
    uint32_t sign = 1U << (bits - 1U);
    uint64_t aa = a & mask;
    uint64_t bb = b & mask;
    uint64_t sum = aa + bb;
    uint32_t res = (uint32_t)(sum & mask);
    uint32_t cf = (sum > mask) ? 1U : 0U;
    uint32_t pf = __tm5_parity8(res) << 2;
    uint32_t af = ((uint32_t)(aa ^ bb ^ res)) & 16U;
    uint32_t zf = (res == 0U) ? 64U : 0U;
    uint32_t sf = (res & sign) ? 128U : 0U;
    uint32_t of = ((~(uint32_t)(aa ^ bb) & ((uint32_t)aa ^ res)) & sign) ? 2048U : 0U;
    return (old_ef & ~0x8D5U) | cf | pf | af | zf | sf | of;
}

static inline uint32_t __tm5_x86_logic_flags(uint32_t old_ef, uint32_t res, unsigned bits) {
    uint32_t mask = (bits == 32U) ? 0xFFFFFFFFU : ((1U << bits) - 1U);
    uint32_t sign = 1U << (bits - 1U);
    res &= mask;
    uint32_t pf = __tm5_parity8(res) << 2;
    uint32_t zf = (res == 0U) ? 64U : 0U;
    uint32_t sf = (res & sign) ? 128U : 0U;
    return (old_ef & ~0x8D5U) | pf | zf | sf;
}

static inline uint32_t __tm5_rol32(uint32_t v, uint32_t n) {
    n &= 31U;
    return n ? ((v << n) | (v >> (32U - n))) : v;
}

static inline uint32_t __tm5_ror32(uint32_t v, uint32_t n) {
    n &= 31U;
    return n ? ((v >> n) | (v << (32U - n))) : v;
}

static inline uint32_t __tm5_div_start(tm5_ctx_t *ctx, uint32_t val, unsigned shift) {
    uint32_t carry = (shift > 0U && shift <= 32U) ? ((val >> (32U - shift)) & 1U) : 0U;
    ctx->eflags = (ctx->eflags & ~1U) | carry;
    return (shift >= 32U) ? 0U : (val << shift);
}

/* Coupled TM5800 restoring divide-step pair: SHLD (alu0) | CATNE20 (alu1) */
static inline void __tm5_div_step(
    tm5_ctx_t *ctx,
    uint32_t *q_dst,
    uint32_t q_src,
    uint32_t *rem_dst,
    uint32_t rem_src,
    uint32_t divisor,
    unsigned width,
    int set_cf
) {
    uint64_t mask = (width == 32U) ? 0xFFFFFFFFULL : ((1ULL << width) - 1ULL);
    uint64_t d = (uint64_t)divisor & mask;
    uint64_t rem = (((uint64_t)rem_src & mask) << 1) | (uint64_t)(ctx->eflags & 1U);
    uint64_t bit = (rem >= d) ? 1ULL : 0ULL;
    uint64_t new_rem = bit ? (rem - d) : rem;
    uint64_t a = (uint64_t)q_src & mask;
    if (set_cf) {
        ctx->eflags = (ctx->eflags & ~1U) | (uint32_t)((a >> (width - 1U)) & 1ULL);
    }
    if (rem_dst) {
        *rem_dst = (uint32_t)(new_rem & mask);
    }
    if (q_dst) {
        *q_dst = (uint32_t)(((a << 1) & mask) | bit);
    }
}

/* Native RAM load/store helpers (little-endian, unaligned-safe for LDR/LDL/STR/STL) */
static inline uint8_t *__tm5_ram_ptr(tm5_ctx_t *ctx, uint32_t addr, uint32_t len) {
    if (ctx->ram && addr >= ctx->ram_base && (uint64_t)(addr - ctx->ram_base) + len <= ctx->ram_size) {
        return ctx->ram + (addr - ctx->ram_base);
    }
    return NULL;
}

static inline uint32_t __tm5_ld8(tm5_ctx_t *ctx, uint32_t addr) {
    uint8_t *p = __tm5_ram_ptr(ctx, addr, 1U);
    return p ? (uint32_t)p[0] : 0U;
}

static inline uint32_t __tm5_ld16(tm5_ctx_t *ctx, uint32_t addr) {
    uint8_t *p = __tm5_ram_ptr(ctx, addr, 2U);
    if (!p) return 0U;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static inline uint32_t __tm5_ld32(tm5_ctx_t *ctx, uint32_t addr) {
    uint8_t *p = __tm5_ram_ptr(ctx, addr, 4U);
    if (!p) return 0U;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* LDR head load (tm5.py 0x50): loads min(width, 4 - (addr & 3)) bytes */
static inline uint32_t __tm5_ldr(tm5_ctx_t *ctx, uint32_t addr, unsigned width) {
    unsigned n = 4U - (addr & 3U);
    if (width < n) n = width;
    uint32_t v = 0U;
    for (unsigned i = 0; i < n; i++) {
        v |= __tm5_ld8(ctx, addr + i) << (i * 8U);
    }
    return v;
}

/* LDL tail merge (tm5.py 0x58): merges low (addr & 3) bytes at (addr & ~3) into high lanes of prev */
static inline uint32_t __tm5_ldl32(tm5_ctx_t *ctx, uint32_t prev, uint32_t addr) {
    unsigned len = addr & 3U;
    if (len == 0U) return prev;
    uint32_t base = addr & ~3U;
    uint32_t tail = __tm5_ld32(ctx, base) & ((1U << (len * 8U)) - 1U);
    uint32_t keep_mask = 0xFFFFFFFFU >> (len * 8U);
    return (prev & keep_mask) | (tail << (32U - len * 8U));
}

static inline void __tm5_st8(tm5_ctx_t *ctx, uint32_t addr, uint32_t val) {
    uint8_t *p = __tm5_ram_ptr(ctx, addr, 1U);
    if (p) p[0] = (uint8_t)(val & 0xFFU);
}

static inline void __tm5_st16(tm5_ctx_t *ctx, uint32_t addr, uint32_t val) {
    uint8_t *p = __tm5_ram_ptr(ctx, addr, 2U);
    if (p) {
        p[0] = (uint8_t)(val & 0xFFU);
        p[1] = (uint8_t)((val >> 8) & 0xFFU);
    }
}

static inline void __tm5_st32(tm5_ctx_t *ctx, uint32_t addr, uint32_t val) {
    uint8_t *p = __tm5_ram_ptr(ctx, addr, 4U);
    if (p) {
        p[0] = (uint8_t)(val & 0xFFU);
        p[1] = (uint8_t)((val >> 8) & 0xFFU);
        p[2] = (uint8_t)((val >> 16) & 0xFFU);
        p[3] = (uint8_t)((val >> 24) & 0xFFU);
    }
}

/* STR head partial store (tm5.py 0x54) */
static inline void __tm5_str32(tm5_ctx_t *ctx, uint32_t addr, uint32_t val) {
    uint32_t base = addr & ~3U;
    unsigned shift = (addr & 3U) * 8U;
    uint32_t old = __tm5_ld32(ctx, base);
    uint32_t keep = shift ? ((1U << shift) - 1U) : 0U;
    __tm5_st32(ctx, base, (old & keep) | (val << shift));
}

/* STL tail partial store (tm5.py 0x5c) */
static inline void __tm5_stl32(tm5_ctx_t *ctx, uint32_t addr, uint32_t val) {
    uint32_t base = addr & ~3U;
    unsigned shift = (addr & 3U) * 8U;
    if (shift == 0U) return;
    uint32_t old = __tm5_ld32(ctx, base);
    __tm5_st32(ctx, base, (old & (0xFFFFFFFFU << shift)) | (val >> (32U - shift)));
}

static inline uint64_t __tm5_ld64(tm5_ctx_t *ctx, uint32_t addr) {
    return (uint64_t)__tm5_ld32(ctx, addr) | ((uint64_t)__tm5_ld32(ctx, addr + 4U) << 32);
}

static inline void __tm5_st64(tm5_ctx_t *ctx, uint32_t addr, uint64_t val) {
    __tm5_st32(ctx, addr, (uint32_t)(val & 0xFFFFFFFFU));
    __tm5_st32(ctx, addr + 4U, (uint32_t)(val >> 32));
}

/* ROM / Guest / Local / Config / CSR intrinsics */
static inline uint32_t __tm5_ld_rom(tm5_ctx_t *ctx, uint32_t addr, unsigned width) {
    if (!ctx->rom || addr < ctx->rom_base || (uint64_t)(addr - ctx->rom_base) + width > ctx->rom_size) {
        return 0U;
    }
    const uint8_t *p = ctx->rom + (addr - ctx->rom_base);
    uint32_t v = 0U;
    for (unsigned i = 0; i < width; i++) v |= (uint32_t)p[i] << (i * 8U);
    return v;
}

static inline uint32_t __tm5_ld_guest(tm5_ctx_t *ctx, uint32_t addr, unsigned width) {
    if (!ctx->guest || addr < ctx->guest_base || (uint64_t)(addr - ctx->guest_base) + width > ctx->guest_size) {
        return 0U;
    }
    const uint8_t *p = ctx->guest + (addr - ctx->guest_base);
    uint32_t v = 0U;
    for (unsigned i = 0; i < width; i++) v |= (uint32_t)p[i] << (i * 8U);
    return v;
}

static inline void __tm5_st_guest(tm5_ctx_t *ctx, uint32_t addr, uint32_t val, unsigned width) {
    if (!ctx->guest || addr < ctx->guest_base || (uint64_t)(addr - ctx->guest_base) + width > ctx->guest_size) {
        return;
    }
    uint8_t *p = ctx->guest + (addr - ctx->guest_base);
    for (unsigned i = 0; i < width; i++) p[i] = (uint8_t)((val >> (i * 8U)) & 0xFFU);
}

static inline uint32_t __tm5_rdlocal(tm5_ctx_t *ctx, unsigned bank, unsigned idx, unsigned width) {
    uint32_t v = ctx->local[bank & 7U][idx & 255U];
    if (width == 8U) return v & 0xFFU;
    if (width == 16U) return v & 0xFFFFU;
    return v;
}

static inline void __tm5_wrlocal(tm5_ctx_t *ctx, unsigned bank, unsigned idx, uint32_t val, unsigned width) {
    uint32_t *slot = &ctx->local[bank & 7U][idx & 255U];
    if (width == 8U) *slot = (*slot & ~0xFFU) | (val & 0xFFU);
    else if (width == 16U) *slot = (*slot & ~0xFFFFU) | (val & 0xFFFFU);
    else *slot = val;
}

static inline uint32_t __tm5_rdlocal_ind(tm5_ctx_t *ctx, uint32_t addr, unsigned width) {
    uint32_t idx = (addr >> 2) & 255U;
    unsigned shift = (addr & 3U) * 8U;
    uint32_t mask = (width == 32U) ? 0xFFFFFFFFU : ((1U << width) - 1U);
    return (ctx->local[5][idx] >> shift) & mask;
}

static inline void __tm5_wrlocal_ind(tm5_ctx_t *ctx, uint32_t addr, uint32_t val, unsigned width) {
    uint32_t idx = (addr >> 2) & 255U;
    unsigned shift = (addr & 3U) * 8U;
    uint32_t mask = (width == 32U) ? 0xFFFFFFFFU : ((1U << width) - 1U);
    ctx->local[5][idx] = (ctx->local[5][idx] & ~(mask << shift)) | ((val & mask) << shift);
}

static inline uint32_t __tm5_rdconfig(tm5_ctx_t *ctx, uint32_t addr) {
    return ctx->config[(addr >> 2) & 1023U];
}

static inline void __tm5_wrconfig(tm5_ctx_t *ctx, uint32_t addr, uint32_t val) {
    ctx->config[(addr >> 2) & 1023U] = val;
}

static inline uint32_t __tm5_rdcsr(tm5_ctx_t *ctx, unsigned bank_op, unsigned idx) {
    if (bank_op == 0x460U && idx == 0U) return ctx->eflags;
    if (bank_op == 0x460U && idx == 58U) return ctx->link;
    unsigned b = ((bank_op - 0x460U) >> 7) & 3U;
    return ctx->csr[b][idx & 63U];
}

static inline void __tm5_wrcsr(tm5_ctx_t *ctx, unsigned bank_op, unsigned idx, uint32_t val) {
    if (bank_op == 0x460U && idx == 0U) { ctx->eflags = val; return; }
    if (bank_op == 0x460U && idx == 58U) { ctx->link = val; return; }
    unsigned b = ((bank_op - 0x460U) >> 7) & 3U;
    ctx->csr[b][idx & 63U] = val;
}

static inline void __tm5_trap_check(tm5_ctx_t *ctx, int cond, uint32_t code) {
    if (cond && ctx->trap_code == 0U) {
        ctx->trap_code = code;
    }
}

#endif /* TM5_RUNTIME_H */
