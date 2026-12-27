#ifndef VAIO_INFLATE_H
#define VAIO_INFLATE_H
/* Minimal freestanding zlib/RFC1950 inflate (raw DEFLATE RFC1951 + Adler-32) for the VAIO
 * loader's streaming payload decompression.  The output is written directly to the caller's
 * destination buffer (the final guest-RAM address); no scratch allocation is used beyond a few
 * KiB of stack/static Huffman tables.  Only stored/fixed/dynamic blocks, no preset dictionary.
 *
 * Return codes: 0 ok, -1 bad arguments/header, -2 bad block type, -3 bad Huffman data,
 * -4 output overrun/short, -5 truncated input, -6 Adler-32 mismatch, -7 trailing input.
 */
#include <stdint.h>

#define VI_MAXBITS 15
typedef struct {
    int16_t count[VI_MAXBITS + 1];
    uint16_t symbol[288];
    uint16_t fast[512];
} vi_huff_t;

typedef struct {
    const uint8_t *src;
    const uint8_t *end;
    uint64_t bitbuf;
    uint32_t bitcnt;
    uint8_t *dst;
    uint32_t pos;
    uint32_t cap;
} vi_state_t;

static int vi_bits(vi_state_t *s, int n, uint32_t *out) {
    if (n == 0) { *out = 0; return 0; }
    while (s->bitcnt < (uint32_t)n) {
        if (s->src >= s->end) return -5;
        s->bitbuf |= (uint64_t)(*s->src++) << s->bitcnt;
        s->bitcnt += 8;
    }
    *out = (uint32_t)(s->bitbuf & (((uint64_t)1 << n) - 1));
    s->bitbuf >>= n;
    s->bitcnt -= (uint32_t)n;
    return 0;
}

static void vi_peek(vi_state_t *s) {
    while (s->bitcnt < 9 && s->src < s->end) {
        s->bitbuf |= (uint64_t)(*s->src++) << s->bitcnt;
        s->bitcnt += 8;
    }
}

static uint32_t vi_rev(uint32_t code, int len) {
    uint32_t r = 0;
    while (len-- > 0) { r = (r << 1) | (code & 1); code >>= 1; }
    return r;
}

static int vi_huff_build(vi_huff_t *h, const uint8_t *lengths, int n) {
    for (int i = 0; i <= VI_MAXBITS; i++) h->count[i] = 0;
    for (int i = 0; i < 512; i++) h->fast[i] = 0;
    int nonzero = 0;
    for (int i = 0; i < n; i++) {
        if (lengths[i] > VI_MAXBITS) return -3;
        if (lengths[i]) { h->count[lengths[i]]++; nonzero++; }
    }
    if (nonzero == 0) return 0;                 /* empty tree (e.g. unused distance codes) */
    int left = 1;
    for (int len = 1; len <= VI_MAXBITS; len++) {
        left <<= 1;
        left -= h->count[len];
        if (left < 0) return -3;                /* over-subscribed */
    }
    uint16_t offs[VI_MAXBITS + 1];
    offs[1] = 0;
    for (int len = 1; len < VI_MAXBITS; len++) offs[len + 1] = (uint16_t)(offs[len] + h->count[len]);
    for (int i = 0; i < n; i++) if (lengths[i]) h->symbol[offs[lengths[i]]++] = (uint16_t)i;
    uint32_t next[VI_MAXBITS + 1];
    uint32_t code = 0;
    next[0] = 0;
    for (int len = 1; len <= VI_MAXBITS; len++) {
        code = (code + (uint32_t)h->count[len - 1]) << 1;
        next[len] = code;
    }
    for (int i = 0; i < n; i++) {
        int len = lengths[i];
        if (!len) continue;
        uint32_t c = next[len]++;
        if (len > 15 || c >= (1u << len)) return -3;
        if (len <= 9) {
            uint32_t rev = vi_rev(c, len);
            uint16_t ent = (uint16_t)((len << 12) | i);
            for (uint32_t k = rev; k < 512; k += (1u << len)) h->fast[k] = ent;
        }
    }
    return 0;
}

static int vi_decode(vi_state_t *s, const vi_huff_t *h, int *sym) {
    vi_peek(s);
    uint16_t ent = h->fast[s->bitbuf & 511];
    if (ent) {
        int len = ent >> 12;
        if ((uint32_t)len > s->bitcnt) return -5;
        *sym = ent & 0xFFF;
        s->bitbuf >>= len;
        s->bitcnt -= (uint32_t)len;
        return 0;
    }
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= VI_MAXBITS; len++) {
        if (s->bitcnt == 0) {
            if (s->src >= s->end) return -5;
            s->bitbuf |= (uint64_t)(*s->src++) << s->bitcnt;
            s->bitcnt += 8;
        }
        code |= (int)(s->bitbuf & 1);
        s->bitbuf >>= 1;
        s->bitcnt--;
        int count = h->count[len];
        if (code - count < first) {
            *sym = h->symbol[index + (code - first)];
            return 0;
        }
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -3;
}

static void vi_align(vi_state_t *s) {
    uint32_t skip = s->bitcnt & 7u;
    s->bitbuf >>= skip;
    s->bitcnt -= skip;
    uint32_t back = s->bitcnt >> 3;
    s->src -= back;
    s->bitbuf = 0;
    s->bitcnt = 0;
}

static uint32_t vi_adler32(const uint8_t *p, uint32_t n) {
    uint32_t a = 1, b = 0;
    while (n) {
        uint32_t chunk = n > 5552u ? 5552u : n;
        n -= chunk;
        while (chunk--) { a += *p++; b += a; }
        a %= 65521u;
        b %= 65521u;
    }
    return (b << 16) | a;
}

static int vaio_inflate_zlib(const uint8_t *src, uint32_t src_len,
                             uint8_t *dst, uint32_t dst_len, uint32_t *out_len) {
    if (!src || !dst || src_len < 6) return -1;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0F) != 8 || (cmf >> 4) > 7 || ((uint32_t)cmf * 256u + flg) % 31u != 0 || (flg & 0x20)) return -1;
    vi_state_t s;
    s.src = src + 2;
    s.end = src + src_len;
    s.bitbuf = 0;
    s.bitcnt = 0;
    s.dst = dst;
    s.pos = 0;
    s.cap = dst_len;
    vi_huff_t lh, dh, clh;
    static const uint16_t l_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t l_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t d_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const uint8_t d_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static const uint8_t cl_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };
    int rc;
    uint32_t bfinal = 0;
    do {
        uint32_t hdr;
        rc = vi_bits(&s, 3, &hdr);
        if (rc) return rc;
        bfinal = hdr & 1u;
        uint32_t type = (hdr >> 1) & 3u;
        if (type == 0) {
            vi_align(&s);
            if (s.src + 4 > s.end) return -5;
            uint32_t len = (uint32_t)s.src[0] | ((uint32_t)s.src[1] << 8);
            uint32_t nlen = (uint32_t)s.src[2] | ((uint32_t)s.src[3] << 8);
            s.src += 4;
            if ((len ^ 0xFFFFu) != nlen) return -3;
            if ((uint32_t)(s.end - s.src) < len) return -5;
            if (s.pos + len > s.cap) return -4;
            for (uint32_t i = 0; i < len; i++) s.dst[s.pos + i] = s.src[i];
            s.pos += len;
            s.src += len;
        } else if (type == 1 || type == 2) {
            if (type == 1) {
                uint8_t llens[288], dlens[32];
                for (int i = 0; i < 144; i++) llens[i] = 8;
                for (int i = 144; i < 256; i++) llens[i] = 9;
                for (int i = 256; i < 280; i++) llens[i] = 7;
                for (int i = 280; i < 288; i++) llens[i] = 8;
                for (int i = 0; i < 32; i++) dlens[i] = 5;
                if ((rc = vi_huff_build(&lh, llens, 288)) != 0) return rc;
                if ((rc = vi_huff_build(&dh, dlens, 32)) != 0) return rc;
            } else {
                uint32_t hlit, hdist, hclen;
                if ((rc = vi_bits(&s, 5, &hlit)) != 0) return rc;
                if ((rc = vi_bits(&s, 5, &hdist)) != 0) return rc;
                if ((rc = vi_bits(&s, 4, &hclen)) != 0) return rc;
                hlit += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 32u) return -3;
                uint8_t clens[19];
                for (int i = 0; i < 19; i++) clens[i] = 0;
                for (uint32_t i = 0; i < hclen; i++) {
                    uint32_t v;
                    if ((rc = vi_bits(&s, 3, &v)) != 0) return rc;
                    clens[cl_order[i]] = (uint8_t)v;
                }
                if ((rc = vi_huff_build(&clh, clens, 19)) != 0) return rc;
                uint8_t lens[286 + 32];
                int total = (int)(hlit + hdist);
                int i = 0;
                while (i < total) {
                    int sym;
                    if ((rc = vi_decode(&s, &clh, &sym)) != 0) return rc;
                    if (sym < 16) {
                        lens[i++] = (uint8_t)sym;
                    } else {
                        uint32_t rep, extra;
                        int val = 0;
                        if (sym == 16) {
                            if (i == 0) return -3;
                            if ((rc = vi_bits(&s, 2, &extra)) != 0) return rc;
                            rep = extra + 3u;
                            val = lens[i - 1];
                        } else if (sym == 17) {
                            if ((rc = vi_bits(&s, 3, &extra)) != 0) return rc;
                            rep = extra + 3u;
                        } else if (sym == 18) {
                            if ((rc = vi_bits(&s, 7, &extra)) != 0) return rc;
                            rep = extra + 11u;
                        } else {
                            return -3;
                        }
                        if (i + (int)rep > total) return -3;
                        while (rep--) lens[i++] = (uint8_t)val;
                    }
                }
                if (lens[256] == 0) return -3;
                if ((rc = vi_huff_build(&lh, lens, (int)hlit)) != 0) return rc;
                if ((rc = vi_huff_build(&dh, lens + hlit, (int)hdist)) != 0) return rc;
            }
            for (;;) {
                int sym;
                if ((rc = vi_decode(&s, &lh, &sym)) != 0) return rc;
                if (sym < 256) {
                    if (s.pos >= s.cap) return -4;
                    s.dst[s.pos++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    sym -= 257;
                    if (sym >= 29) return -3;
                    uint32_t extra;
                    if (l_extra[sym] && (rc = vi_bits(&s, l_extra[sym], &extra)) != 0) return rc;
                    if (!l_extra[sym]) extra = 0;
                    uint32_t len = (uint32_t)l_base[sym] + extra;
                    int dsym;
                    if ((rc = vi_decode(&s, &dh, &dsym)) != 0) return rc;
                    if (dsym >= 30) return -3;
                    if (d_extra[dsym] && (rc = vi_bits(&s, d_extra[dsym], &extra)) != 0) return rc;
                    if (!d_extra[dsym]) extra = 0;
                    uint32_t dist = (uint32_t)d_base[dsym] + extra;
                    if (dist == 0 || dist > s.pos) return -3;
                    if (s.pos + len > s.cap) return -4;
                    for (uint32_t k = 0; k < len; k++) {
                        s.dst[s.pos] = s.dst[s.pos - dist];
                        s.pos++;
                    }
                }
            }
        } else {
            return -2;
        }
    } while (!bfinal);
    vi_align(&s);
    if (s.src + 4 != s.end) return -7;
    uint32_t want = ((uint32_t)s.src[0] << 24) | ((uint32_t)s.src[1] << 16) |
                    ((uint32_t)s.src[2] << 8) | (uint32_t)s.src[3];
    if (s.pos != s.cap) return -4;
    if (vi_adler32(dst, s.cap) != want) return -6;
    if (out_len) *out_len = s.pos;
    return 0;
}

#endif
