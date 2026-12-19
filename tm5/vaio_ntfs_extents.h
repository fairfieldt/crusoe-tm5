/*
 * vaio_ntfs_extents.h — Zero-write, read-only MBR + Extended Partition 5 (D:) + NTFS 3.1
 * extent resolver for Sony VAIO PCG-C1MSX persistent Mac Plus disk backing (`D:\dross\mac.dsk`).
 *
 * Mirrors the exact safety invariants of `dross/user/filedisk/src/{mbr,ntfs}.rs`:
 *   1. Strictly selects Partition 5 (first logical partition in MBR extended EBR chain, type 0x07).
 *      NEVER touches Partition 1 (C:), MBR, EBR, or any NTFS metadata.
 *   2. Verifies NTFS 3.1 `$Boot`, `$MFT` vs `$MFTMirr` (records 0..3), `$Volume` clean flags
 *      (VOLUME_IS_DIRTY 0x0001 & VOLUME_CHKDSK_UNDERWAY 0x4000 clear), and rejects active
 *      `hiberfil.sys` (`hibr`/`HIBR`).
 *   3. Walks `$I30` directories (both `$INDEX_ROOT` and `$INDEX_ALLOCATION` with USA fixup)
 *      to locate the target file (e.g. `dross/mac.dsk`), verifies non-resident unnamed `$DATA`,
 *      not compressed/encrypted/sparse, size multiple of 4 KiB, `ValidDataLength == DataSize`.
 *   4. Decodes mapping pairs (runlist) into LBA28 `(start_lba, sector_count)` extents, verifying
 *      no holes, all clusters inside Partition 5, all clusters marked allocated in `$Bitmap`,
 *      and zero overlap with system metadata (`$Boot`, `$MFT`, `$MFTMirr`, `$LogFile`, `$Bitmap`).
 *   5. Writes a checksummed `VaioExtentTable` to `out_table` (PA 0x0001F000 on VAIO).
 */

#ifndef VAIO_NTFS_EXTENTS_H
#define VAIO_NTFS_EXTENTS_H

#include <stdint.h>

#define VAIO_EXTENT_MAGIC     0x4D414345U /* "MACE" */
#define VAIO_EXTENT_MAX       256U
#define VAIO_EXTENT_TABLE_PA  0x0001F000U

typedef struct {
    uint32_t start_lba;
    uint32_t count;
} VaioExtent;

typedef struct {
    uint32_t magic;
    uint32_t total_sectors;
    uint32_t num_extents;
    uint32_t xor_checksum;
    VaioExtent extents[VAIO_EXTENT_MAX];
} VaioExtentTable;

/* Diagnostic return codes (0 = OK) */
enum {
    VNE_OK               = 0,
    VNE_ERR_IO           = 1,
    VNE_ERR_MBR          = 2,
    VNE_ERR_NO_P5        = 3,
    VNE_ERR_NTFS_BOOT    = 4,
    VNE_ERR_MFT_MIRR     = 5,
    VNE_ERR_VOL_DIRTY    = 6,
    VNE_ERR_HIBERFIL     = 7,
    VNE_ERR_NOT_FOUND    = 8,
    VNE_ERR_FILE_UNSAFE  = 9,
    VNE_ERR_RUNLIST      = 10,
    VNE_ERR_BITMAP       = 11,
    VNE_ERR_OVERLAP      = 12,
};

typedef int (*vne_read_sector_fn)(void *ctx, uint32_t lba, uint8_t out[512]);

static inline uint16_t vne_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t vne_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t vne_le64(const uint8_t *p) {
    return (uint64_t)vne_le32(p) | ((uint64_t)vne_le32(p + 4) << 32);
}

static inline uint8_t vne_ascii_upper(uint8_t c) {
    return (c >= 'a' && c <= 'z') ? (uint8_t)(c - 32U) : c;
}

/* Verify and apply NTFS Update Sequence Array (USA) fixup on a record of `rec_bytes` (multiple of 512). */
static int vne_apply_usa(uint8_t *buf, uint32_t rec_bytes, uint32_t magic4) {
    if (vne_le32(buf) != magic4) return 0;
    uint16_t usa_off = vne_le16(buf + 4);
    uint16_t usa_cnt = vne_le16(buf + 6);
    uint32_t nsec = rec_bytes / 512U;
    if (usa_cnt < (uint16_t)(nsec + 1U)) return 0;
    if ((uint32_t)usa_off + (uint32_t)usa_cnt * 2U > rec_bytes) return 0;
    uint16_t usn = vne_le16(buf + usa_off);
    for (uint32_t s = 0; s < nsec; s++) {
        uint8_t *tail = buf + s * 512U + 510U;
        if (vne_le16(tail) != usn) return 0;
        uint16_t orig = vne_le16(buf + usa_off + 2U * (s + 1U));
        tail[0] = (uint8_t)(orig & 0xFFU);
        tail[1] = (uint8_t)(orig >> 8);
    }
    return 1;
}

typedef struct {
    uint64_t lcn;
    uint64_t clusters;
} VneRun;

/* Decode NTFS mapping pairs (runlist) into `runs[0..max_runs-1]`. Rejects sparse holes! */
static int vne_decode_runs(
    const uint8_t *p, uint32_t max_len,
    VneRun *runs, uint32_t max_runs, uint32_t *out_count,
    uint64_t vol_clusters
) {
    uint32_t pos = 0, n = 0;
    int64_t cur_lcn = 0;
    while (pos < max_len) {
        uint8_t hdr = p[pos++];
        if (hdr == 0U) break;
        uint8_t len_sz = hdr & 0x0FU;
        uint8_t off_sz = (hdr >> 4) & 0x0FU;
        if (len_sz == 0U || len_sz > 8U || off_sz == 0U || off_sz > 8U) {
            return 0; /* sparse hole (off_sz==0) or invalid */
        }
        if (pos + len_sz + off_sz > max_len) return 0;
        uint64_t clen = 0;
        for (uint8_t i = 0; i < len_sz; i++) {
            clen |= ((uint64_t)p[pos++]) << (i * 8U);
        }
        int64_t coff = 0;
        for (uint8_t i = 0; i < off_sz; i++) {
            coff |= ((int64_t)(uint64_t)p[pos++]) << (i * 8U);
        }
        if (off_sz < 8U && (p[pos - 1U] & 0x80U)) {
            coff |= ~(((int64_t)1 << (off_sz * 8U)) - 1);
        }
        cur_lcn += coff;
        if (clen == 0U || cur_lcn <= 0 || (uint64_t)cur_lcn + clen > vol_clusters) {
            return 0;
        }
        if (n >= max_runs) return 0;
        runs[n].lcn = (uint64_t)cur_lcn;
        runs[n].clusters = clen;
        n++;
    }
    if (n == 0U) return 0;
    *out_count = n;
    return 1;
}

/* Locate attribute of `attr_type` (and optional unnamed check) inside a fixed-up MFT record. */
static const uint8_t *vne_find_attr(const uint8_t *rec, uint32_t rec_sz, uint32_t attr_type, int unnamed_only) {
    uint16_t off = vne_le16(rec + 20);
    while ((uint32_t)off + 16U <= rec_sz) {
        uint32_t ty = vne_le32(rec + off);
        if (ty == 0xFFFFFFFFU) break;
        uint32_t alen = vne_le32(rec + off + 4);
        if (alen < 16U || (uint32_t)off + alen > rec_sz) break;
        if (ty == attr_type) {
            uint8_t nlen = rec[off + 9];
            if (!unnamed_only || nlen == 0U) {
                return rec + off;
            }
        }
        off = (uint16_t)(off + alen);
    }
    return (const uint8_t *)0;
}

typedef struct {
    vne_read_sector_fn read_sec;
    void *ctx;
    uint32_t p5_start;
    uint32_t p5_sectors;
    uint32_t spc;
    uint64_t vol_clusters;
    uint32_t mft_rec_sz;
    VneRun mft_runs[32];
    uint32_t mft_nruns;
} VneVol;

/* Read arbitrary byte-aligned run chunk (multiple of 512 bytes) from a runlist. */
static int vne_read_from_runs(
    const VneVol *v, const VneRun *runs, uint32_t nruns,
    uint64_t byte_off, uint8_t *out, uint32_t len
) {
    uint64_t sec_idx = byte_off / 512U;
    uint32_t nsec = len / 512U;
    for (uint32_t s = 0; s < nsec; s++) {
        uint64_t rem = sec_idx + s;
        uint32_t lba = 0U;
        int found = 0;
        for (uint32_t r = 0; r < nruns; r++) {
            uint64_t rsec = runs[r].clusters * (uint64_t)v->spc;
            if (rem < rsec) {
                uint64_t phys = (uint64_t)v->p5_start + runs[r].lcn * (uint64_t)v->spc + rem;
                if (phys > 0x0FFFFFFFULL) return 0;
                lba = (uint32_t)phys;
                found = 1;
                break;
            }
            rem -= rsec;
        }
        if (!found) return 0;
        if (v->read_sec(v->ctx, lba, out + s * 512U) != 0) return 0;
    }
    return 1;
}

static int vne_read_mft_rec(const VneVol *v, uint64_t rec_idx, uint8_t out[1024]) {
    if (!vne_read_from_runs(v, v->mft_runs, v->mft_nruns, rec_idx * (uint64_t)v->mft_rec_sz, out, v->mft_rec_sz)) {
        return 0;
    }
    return vne_apply_usa(out, v->mft_rec_sz, 0x454C4946U /* "FILE" */);
}

/* Case-insensitive ASCII match against NTFS UTF-16LE filename in $FILE_NAME attribute. */
static int vne_match_utf16(const uint8_t *utf16, uint8_t ulen, const char *name, uint32_t nlen) {
    if ((uint32_t)ulen != nlen) return 0;
    for (uint32_t i = 0; i < nlen; i++) {
        uint16_t ch = vne_le16(utf16 + i * 2U);
        if (ch > 0x7FU) return 0;
        if (vne_ascii_upper((uint8_t)ch) != vne_ascii_upper((uint8_t)name[i])) return 0;
    }
    return 1;
}

/* Scan an NTFS index entry list starting at `entries` (of length `elist_len`) for `name[0..nlen-1]`. */
static int vne_scan_index_entries(
    const uint8_t *entries, uint32_t elist_len,
    const char *name, uint32_t nlen, uint64_t *out_mft_ref
) {
    uint32_t off = 0;
    while (off + 16U <= elist_len) {
        uint64_t fref = vne_le64(entries + off) & 0x0000FFFFFFFFFFFFULL;
        uint16_t elen = vne_le16(entries + off + 8);
        uint16_t klen = vne_le16(entries + off + 10);
        uint32_t eflags = vne_le32(entries + off + 12);
        if (elen < 16U || off + elen > elist_len) break;
        if (eflags & 2U) break; /* INDEX_ENTRY_END */
        if (klen >= 66U && (uint32_t)16U + klen <= elen) {
            const uint8_t *fn = entries + off + 16U;
            uint8_t fn_len = fn[64];
            if (66U + (uint32_t)fn_len * 2U <= klen) {
                if (vne_match_utf16(fn + 66U, fn_len, name, nlen)) {
                    *out_mft_ref = fref;
                    return 1;
                }
            }
        }
        off += elen;
    }
    return 0;
}

/* Lookup a single path component inside directory MFT record `dir_rec` ($INDEX_ROOT + $INDEX_ALLOCATION). */
static int vne_dir_lookup(
    const VneVol *v, uint64_t dir_rec_idx,
    const char *name, uint32_t nlen, uint64_t *out_mft_ref
) {
    uint8_t rec[1024];
    if (!vne_read_mft_rec(v, dir_rec_idx, rec)) return 0;
    /* 1. Check $INDEX_ROOT (0x90) */
    const uint8_t *ir = vne_find_attr(rec, v->mft_rec_sz, 0x90U, 0);
    if (!ir || ir[8] != 0U) return 0; /* $INDEX_ROOT is always resident */
    uint32_t vlen = vne_le32(ir + 16);
    uint16_t voff = vne_le16(ir + 20);
    if (vlen < 32U || (uint32_t)voff + vlen > vne_le32(ir + 4)) return 0;
    const uint8_t *ir_body = ir + voff;
    uint32_t idx_blk_sz = vne_le32(ir_body + 8);
    if (idx_blk_sz < 512U || idx_blk_sz > 4096U || (idx_blk_sz & 511U)) idx_blk_sz = 4096U;
    uint32_t node_off = vne_le32(ir_body + 16);
    uint32_t node_tot = vne_le32(ir_body + 20);
    if (16U + node_off <= vlen && 16U + node_tot <= vlen && node_tot >= node_off) {
        if (vne_scan_index_entries(ir_body + 16U + node_off, node_tot - node_off, name, nlen, out_mft_ref)) {
            return 1;
        }
    }
    /* 2. Check $INDEX_ALLOCATION (0xA0) if present (non-resident INDX blocks) */
    const uint8_t *ia = vne_find_attr(rec, v->mft_rec_sz, 0xA0U, 0);
    if (!ia || ia[8] != 1U) return 0;
    uint16_t roff = vne_le16(ia + 32);
    uint32_t alen = vne_le32(ia + 4);
    uint64_t ia_size = vne_le64(ia + 48);
    VneRun ia_runs[32];
    uint32_t ia_nruns = 0;
    if (roff >= alen || !vne_decode_runs(ia + roff, alen - roff, ia_runs, 32U, &ia_nruns, v->vol_clusters)) {
        return 0;
    }
    uint8_t blk[4096];
    uint32_t nblks = (uint32_t)(ia_size / (uint64_t)idx_blk_sz);
    if (nblks > 256U) nblks = 256U;
    for (uint32_t b = 0; b < nblks; b++) {
        if (!vne_read_from_runs(v, ia_runs, ia_nruns, (uint64_t)b * idx_blk_sz, blk, idx_blk_sz)) continue;
        if (!vne_apply_usa(blk, idx_blk_sz, 0x58444E49U /* "INDX" */)) continue;
        uint32_t eo = vne_le32(blk + 24);
        uint32_t et = vne_le32(blk + 28);
        if (24U + eo <= idx_blk_sz && 24U + et <= idx_blk_sz && et >= eo) {
            if (vne_scan_index_entries(blk + 24U + eo, et - eo, name, nlen, out_mft_ref)) {
                return 1;
            }
        }
    }
    return 0;
}

static int vne_runs_overlap(const VneRun *a, uint32_t na, const VneRun *b, uint32_t nb) {
    for (uint32_t i = 0; i < na; i++) {
        uint64_t a0 = a[i].lcn, a1 = a[i].lcn + a[i].clusters;
        for (uint32_t j = 0; j < nb; j++) {
            uint64_t b0 = b[j].lcn, b1 = b[j].lcn + b[j].clusters;
            if (a0 < b1 && b0 < a1) return 1;
        }
    }
    return 0;
}

static int vne_extract_sys_runs(const VneVol *v, uint64_t rec_idx, VneRun *runs, uint32_t max_runs, uint32_t *out_n) {
    uint8_t rec[1024];
    *out_n = 0;
    if (!vne_read_mft_rec(v, rec_idx, rec)) return 0;
    const uint8_t *da = vne_find_attr(rec, v->mft_rec_sz, 0x80U, 1);
    if (!da || da[8] != 1U) return 0;
    uint16_t roff = vne_le16(da + 32);
    uint32_t alen = vne_le32(da + 4);
    if (roff >= alen) return 0;
    return vne_decode_runs(da + roff, alen - roff, runs, max_runs, out_n, v->vol_clusters);
}

/* Main entry point: locate & safety-verify `path` (e.g. "dross/mac.dsk") on Partition 5 (D:). */
static int vaio_resolve_ntfs_p5_file(
    vne_read_sector_fn read_sec, void *ctx,
    const char *rel_path,
    VaioExtentTable *out_table
) {
    out_table->magic = 0U;
    out_table->total_sectors = 0U;
    out_table->num_extents = 0U;
    out_table->xor_checksum = 0U;

    uint8_t sec[512];
    /* 1. Parse MBR (LBA 0) -> Extended Partition -> Logical Partition 5 (D:, type 0x07) */
    if (read_sec(ctx, 0U, sec) != 0) return VNE_ERR_IO;
    if (sec[510] != 0x55U || sec[511] != 0xAAU) return VNE_ERR_MBR;
    uint32_t ext_lba = 0U;
    for (uint32_t i = 0; i < 4U; i++) {
        const uint8_t *pe = sec + 446U + i * 16U;
        uint8_t ptype = pe[4];
        if (ptype == 0x05U || ptype == 0x0FU) {
            ext_lba = vne_le32(pe + 8);
            break;
        }
    }
    if (ext_lba == 0U) return VNE_ERR_NO_P5;
    if (read_sec(ctx, ext_lba, sec) != 0) return VNE_ERR_IO;
    if (sec[510] != 0x55U || sec[511] != 0xAAU) return VNE_ERR_NO_P5;
    const uint8_t *e0 = sec + 446U;
    if (e0[4] != 0x07U) return VNE_ERR_NO_P5; /* Partition 5 MUST be NTFS (0x07) */
    uint32_t p5_start = ext_lba + vne_le32(e0 + 8);
    uint32_t p5_sectors = vne_le32(e0 + 12);
    if (p5_start <= ext_lba || p5_sectors < 4096U || (uint64_t)p5_start + p5_sectors > 0x0FFFFFFFULL) {
        return VNE_ERR_NO_P5;
    }

    /* 2. Parse NTFS Boot Sector of Partition 5 */
    if (read_sec(ctx, p5_start, sec) != 0) return VNE_ERR_IO;
    if (vne_le32(sec + 3) != 0x5346544EU || vne_le32(sec + 7) != 0x20202020U) {
        return VNE_ERR_NTFS_BOOT; /* "NTFS    " */
    }
    uint16_t bps = vne_le16(sec + 11);
    uint8_t spc = sec[13];
    if (bps != 512U || spc == 0U || (spc & (spc - 1U)) != 0U || spc > 128U) {
        return VNE_ERR_NTFS_BOOT;
    }
    uint64_t total_sec = vne_le64(sec + 40);
    uint64_t mft_lcn = vne_le64(sec + 48);
    uint64_t mftmirr_lcn = vne_le64(sec + 56);
    int8_t cpr = (int8_t)sec[64];
    uint32_t mft_rec_sz = (cpr < 0) ? (1U << (uint32_t)(-cpr)) : ((uint32_t)(uint8_t)cpr * spc * 512U);
    if (mft_rec_sz != 1024U) return VNE_ERR_NTFS_BOOT;
    if (total_sec == 0U || total_sec > (uint64_t)p5_sectors) total_sec = (uint64_t)p5_sectors;
    uint64_t vol_clusters = total_sec / (uint64_t)spc;
    if (mft_lcn == 0U || mft_lcn >= vol_clusters || mftmirr_lcn == 0U || mftmirr_lcn >= vol_clusters) {
        return VNE_ERR_NTFS_BOOT;
    }

    VneVol vol;
    vol.read_sec = read_sec;
    vol.ctx = ctx;
    vol.p5_start = p5_start;
    vol.p5_sectors = p5_sectors;
    vol.spc = spc;
    vol.vol_clusters = vol_clusters;
    vol.mft_rec_sz = mft_rec_sz;
    vol.mft_runs[0].lcn = mft_lcn;
    vol.mft_runs[0].clusters = vol_clusters - mft_lcn;
    vol.mft_nruns = 1U;

    /* 3. Read MFT Record 0 ($MFT), decode true $MFT runlist, and compare records 0..3 against $MFTMirr! */
    uint8_t rec0[1024], mirr[1024];
    if (!vne_read_mft_rec(&vol, 0ULL, rec0)) return VNE_ERR_MFT_MIRR;
    const uint8_t *mft_data = vne_find_attr(rec0, 1024U, 0x80U, 1);
    if (!mft_data || mft_data[8] != 1U) return VNE_ERR_MFT_MIRR;
    uint16_t mft_roff = vne_le16(mft_data + 32);
    uint32_t mft_alen = vne_le32(mft_data + 4);
    if (mft_roff >= mft_alen ||
        !vne_decode_runs(mft_data + mft_roff, mft_alen - mft_roff, vol.mft_runs, 32U, &vol.mft_nruns, vol_clusters)) {
        return VNE_ERR_MFT_MIRR;
    }
    VneRun mirr_run = { mftmirr_lcn, 4U };
    for (uint32_t r = 0; r < 4U; r++) {
        uint8_t r_mft[1024];
        if (!vne_read_mft_rec(&vol, r, r_mft)) return VNE_ERR_MFT_MIRR;
        if (!vne_read_from_runs(&vol, &mirr_run, 1U, (uint64_t)r * 1024ULL, mirr, 1024U)) return VNE_ERR_MFT_MIRR;
        if (!vne_apply_usa(mirr, 1024U, 0x454C4946U)) return VNE_ERR_MFT_MIRR;
        for (uint32_t b = 0; b < 1024U; b++) {
            if (r_mft[b] != mirr[b]) return VNE_ERR_MFT_MIRR;
        }
    }

    /* 4. Check $Volume (rec 3): NTFS 3.1 & VOLUME_IS_DIRTY / CHKDSK clear */
    uint8_t vol_rec[1024];
    if (!vne_read_mft_rec(&vol, 3ULL, vol_rec)) return VNE_ERR_VOL_DIRTY;
    const uint8_t *vinfo = vne_find_attr(vol_rec, 1024U, 0x70U, 0);
    if (!vinfo || vinfo[8] != 0U) return VNE_ERR_VOL_DIRTY;
    uint32_t vilen = vne_le32(vinfo + 16);
    uint16_t vioff = vne_le16(vinfo + 20);
    if (vilen < 12U || (uint32_t)vioff + vilen > vne_le32(vinfo + 4)) return VNE_ERR_VOL_DIRTY;
    const uint8_t *vib = vinfo + vioff;
    if (vib[8] != 3U || vib[9] != 1U) return VNE_ERR_VOL_DIRTY; /* require NTFS 3.1 */
    uint16_t vflags = vne_le16(vib + 10);
    if ((vflags & 0x4001U) != 0U) return VNE_ERR_VOL_DIRTY;

    /* 5. Reject active hiberfil.sys in root directory (rec 5) */
    uint64_t hiber_ref = 0;
    if (vne_dir_lookup(&vol, 5ULL, "hiberfil.sys", 12U, &hiber_ref)) {
        VneRun hruns[8];
        uint32_t hn = 0;
        if (vne_extract_sys_runs(&vol, hiber_ref, hruns, 8U, &hn) && hn > 0U) {
            if (vne_read_from_runs(&vol, hruns, hn, 0ULL, sec, 512U)) {
                uint32_t sig = vne_le32(sec);
                if (sig == 0x72626968U /* "hibr" */ || sig == 0x52424948U /* "HIBR" */) {
                    return VNE_ERR_HIBERFIL;
                }
            }
        }
    }

    /* 6. Walk relative path (e.g. "dross/mac.dsk") from root dir (rec 5) */
    uint64_t cur_ref = 5ULL;
    const char *p = rel_path;
    while (*p == '/' || *p == '\\') p++;
    if (*p == '\0') return VNE_ERR_NOT_FOUND;
    while (*p != '\0') {
        const char *seg = p;
        while (*p != '\0' && *p != '/' && *p != '\\') p++;
        uint32_t slen = (uint32_t)(p - seg);
        if (slen == 0U) break;
        uint64_t next_ref = 0;
        if (!vne_dir_lookup(&vol, cur_ref, seg, slen, &next_ref)) {
            return VNE_ERR_NOT_FOUND;
        }
        cur_ref = next_ref;
        while (*p == '/' || *p == '\\') p++;
    }

    /* 7. Validate target file's unnamed $DATA attribute */
    uint8_t frec[1024];
    if (!vne_read_mft_rec(&vol, cur_ref, frec)) return VNE_ERR_FILE_UNSAFE;
    uint16_t rec_flags = vne_le16(frec + 22);
    if ((rec_flags & 0x0001U) == 0U || (rec_flags & 0x0002U) != 0U) {
        return VNE_ERR_FILE_UNSAFE; /* must be in-use regular file, not directory */
    }
    const uint8_t *da = vne_find_attr(frec, 1024U, 0x80U, 1);
    if (!da || da[8] != 1U) return VNE_ERR_FILE_UNSAFE; /* must be non-resident */
    uint16_t attr_flags = vne_le16(da + 12);
    if ((attr_flags & 0xC001U) != 0U) return VNE_ERR_FILE_UNSAFE; /* no compressed/encrypted/sparse */
    uint64_t alloc_sz = vne_le64(da + 40);
    uint64_t data_sz = vne_le64(da + 48);
    uint64_t init_sz = vne_le64(da + 56);
    if (data_sz < 4096ULL || (data_sz & 4095ULL) != 0ULL) return VNE_ERR_FILE_UNSAFE;
    if (init_sz != data_sz || alloc_sz < data_sz) return VNE_ERR_FILE_UNSAFE;
    if (data_sz > 0x40000000ULL) return VNE_ERR_FILE_UNSAFE; /* cap at 1 GiB */

    uint16_t roff = vne_le16(da + 32);
    uint32_t alen = vne_le32(da + 4);
    VneRun fruns[VAIO_EXTENT_MAX];
    uint32_t fnruns = 0;
    if (roff >= alen ||
        !vne_decode_runs(da + roff, alen - roff, fruns, VAIO_EXTENT_MAX, &fnruns, vol_clusters)) {
        return VNE_ERR_RUNLIST;
    }

    /* 8. Verify zero overlap with system metadata ($MFT, $MFTMirr, $LogFile, $Bitmap, boot cluster 0) */
    VneRun boot_run = { 0ULL, 1ULL };
    if (vne_runs_overlap(fruns, fnruns, &boot_run, 1U)) return VNE_ERR_OVERLAP;
    if (vne_runs_overlap(fruns, fnruns, vol.mft_runs, vol.mft_nruns)) return VNE_ERR_OVERLAP;
    VneRun sys_runs[32];
    uint32_t sys_n = 0;
    const uint64_t sys_recs[3] = { 1ULL /* $MFTMirr */, 2ULL /* $LogFile */, 6ULL /* $Bitmap */ };
    VneRun bm_runs[32];
    uint32_t bm_n = 0;
    for (uint32_t s = 0; s < 3U; s++) {
        if (!vne_extract_sys_runs(&vol, sys_recs[s], sys_runs, 32U, &sys_n)) return VNE_ERR_BITMAP;
        if (vne_runs_overlap(fruns, fnruns, sys_runs, sys_n)) return VNE_ERR_OVERLAP;
        if (sys_recs[s] == 6ULL) {
            bm_n = sys_n;
            for (uint32_t k = 0; k < bm_n; k++) bm_runs[k] = sys_runs[k];
        }
    }

    /* 9. Verify EVERY cluster of target file is marked allocated (bit=1) in $Bitmap! */
    uint64_t cached_bm_sec = 0xFFFFFFFFFFFFFFFFULL;
    uint8_t bm_sec[512];
    for (uint32_t r = 0; r < fnruns; r++) {
        for (uint64_t c = 0; c < fruns[r].clusters; c++) {
            uint64_t lcn = fruns[r].lcn + c;
            uint64_t bm_byte = lcn >> 3;
            uint64_t bm_s = bm_byte / 512U;
            if (bm_s != cached_bm_sec) {
                if (!vne_read_from_runs(&vol, bm_runs, bm_n, bm_s * 512ULL, bm_sec, 512U)) {
                    return VNE_ERR_BITMAP;
                }
                cached_bm_sec = bm_s;
            }
            if ((bm_sec[bm_byte & 511U] & (uint8_t)(1U << (lcn & 7U))) == 0U) {
                return VNE_ERR_BITMAP;
            }
        }
    }

    /* 10. Emit clamped LBA28 extent table (never exposes cluster slack past data_sz!) */
    uint32_t want_sectors = (uint32_t)(data_sz / 512ULL);
    uint32_t rem_sectors = want_sectors;
    uint32_t out_n = 0;
    for (uint32_t r = 0; r < fnruns && rem_sectors > 0U; r++) {
        uint64_t phys64 = (uint64_t)p5_start + fruns[r].lcn * (uint64_t)spc;
        uint64_t cnt64 = fruns[r].clusters * (uint64_t)spc;
        if (cnt64 > (uint64_t)rem_sectors) cnt64 = (uint64_t)rem_sectors;
        if (phys64 < (uint64_t)p5_start || phys64 + cnt64 > (uint64_t)p5_start + p5_sectors ||
            phys64 + cnt64 > 0x0FFFFFFFULL) {
            return VNE_ERR_RUNLIST;
        }
        out_table->extents[out_n].start_lba = (uint32_t)phys64;
        out_table->extents[out_n].count = (uint32_t)cnt64;
        out_n++;
        rem_sectors -= (uint32_t)cnt64;
    }
    if (rem_sectors != 0U || out_n == 0U) return VNE_ERR_RUNLIST;

    uint32_t xchk = VAIO_EXTENT_MAGIC ^ want_sectors ^ out_n;
    for (uint32_t i = 0; i < out_n; i++) {
        xchk ^= out_table->extents[i].start_lba ^ out_table->extents[i].count;
    }
    out_table->total_sectors = want_sectors;
    out_table->num_extents = out_n;
    out_table->xor_checksum = xchk;
    out_table->magic = VAIO_EXTENT_MAGIC;
    return VNE_OK;
}

#endif /* VAIO_NTFS_EXTENTS_H */
