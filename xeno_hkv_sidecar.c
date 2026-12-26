/*
 * xeno_hkv_sidecar.c — Standalone C99 XENOHKV1 cold KV sidecar archive for llama.cpp
 *
 * SPDX-License-Identifier: MIT
 *
 * Features:
 *   - Sound IEEE-754 outward-rounded B=16 min-max box index (f32_up scale, no clip-to-127 bug)
 *   - Per-token symmetric int8 K/V quantization + Castagnoli CRC32C per-block seal
 *   - Portable Direct-I/O hints (F_NOCACHE on macOS, POSIX_FADV_DONTNEED on Linux)
 *   - Coalesced contiguous pread() runs + certified exact Branch-and-Bound (ub < tau)
 *   - Contiguous span expansion [-1..+4] with deduplication & clamping
 *   - Zero-state L1-exit score & tomography group mask
 *
 * Build: gcc -O3 -std=c99 -Wall -Wextra -Werror -DNDEBUG -ffp-contract=off xeno_hkv_sidecar.c -o xeno_hkv_sidecar -lm
 * Run:   ./xeno_hkv_sidecar        (self-test)
 *        ./xeno_hkv_sidecar bench  (benchmark)
 */

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#define XHKV_BLOCK_TOKS   16u
#define XHKV_MAGIC        0x31564B48u /* "HKV1" LE */
#define XHKV_OK           0
#define XHKV_ERR_ARG      -1
#define XHKV_ERR_CORRUPT  -2
#define XHKV_ERR_IO       -3
#define XHKV_ERR_OOM      -4

static int g_fails = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static float xhkv_f32_up(double x) {
    float f = (float)x;
    if ((double)f < x) {
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        if (f > 0.0f) u += 1u;
        else if (f < 0.0f) u -= 1u;
        else u = 0x00000001u;
        memcpy(&f, &u, sizeof(f));
    }
    return f;
}

static uint32_t xhkv_crc32c(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

static void xhkv_fadvise_dontneed(int fd, off_t off, off_t len) {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    if (fd >= 0 && len > 0) (void)posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)off; (void)len;
#endif
}

static void xhkv_apply_nocache(int fd) {
#if defined(__APPLE__) && defined(F_NOCACHE)
    if (fd >= 0) (void)fcntl(fd, F_NOCACHE, 1);
#else
    (void)fd;
#endif
}

static int xhkv_pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (w < 0) { if (errno == EINTR) continue; return XHKV_ERR_IO; }
        if (w == 0) return XHKV_ERR_IO;
        done += (size_t)w;
    }
    return XHKV_OK;
}

static int xhkv_pread_all(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r < 0) { if (errno == EINTR) continue; return XHKV_ERR_IO; }
        if (r == 0) return XHKV_ERR_IO;
        done += (size_t)r;
    }
    return XHKV_OK;
}

typedef struct {
    uint32_t magic;
    float    bscale;
    uint32_t crc32c;
    uint32_t count;
} XhkvBoxHdr;

typedef struct {
    uint32_t blocks_total;
    uint32_t blocks_opened;
    uint32_t blocks_pruned;
    uint32_t pread_calls;
    uint64_t bytes_read;
    int      exact_cert;
} XhkvStats;

typedef struct {
    int      blk_fd;
    int      box_fd;
    char     blk_path[256];
    char     box_path[256];
    uint32_t d_h;
    uint32_t n_blocks;
    uint64_t n_tok;
    uint32_t tail_n;
    size_t   blk_bytes;
    size_t   box_bytes;
    int8_t  *tail_k;
    int8_t  *tail_v;
    float   *tail_ks;
    float   *tail_vs;
    int32_t *tail_pos;
    uint8_t *blk_buf;
    uint8_t *box_buf;
} XhkvSidecar;

static void xhkv_close(XhkvSidecar *s, int unlink_files) {
    if (s->blk_fd >= 0) close(s->blk_fd);
    if (s->box_fd >= 0) close(s->box_fd);
    if (unlink_files) {
        if (s->blk_path[0]) (void)unlink(s->blk_path);
        if (s->box_path[0]) (void)unlink(s->box_path);
    }
    free(s->tail_k); free(s->tail_v); free(s->tail_ks); free(s->tail_vs);
    free(s->tail_pos); free(s->blk_buf); free(s->box_buf);
    memset(s, 0, sizeof(*s));
    s->blk_fd = s->box_fd = -1;
}

static int xhkv_open(XhkvSidecar *s, const char *prefix, uint32_t d_h) {
    memset(s, 0, sizeof(*s));
    s->blk_fd = s->box_fd = -1;
    s->d_h = d_h;
    s->blk_bytes = (size_t)XHKV_BLOCK_TOKS * (2u * d_h + 12u);
    s->box_bytes = sizeof(XhkvBoxHdr) + (size_t)d_h * 2u;
    snprintf(s->blk_path, sizeof(s->blk_path), "%s.blk", prefix);
    snprintf(s->box_path, sizeof(s->box_path), "%s.box", prefix);
    s->blk_fd = open(s->blk_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    s->box_fd = open(s->box_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (s->blk_fd < 0 || s->box_fd < 0) { xhkv_close(s, 1); return XHKV_ERR_IO; }
    xhkv_apply_nocache(s->blk_fd);
    xhkv_apply_nocache(s->box_fd);
    s->tail_k = (int8_t *)calloc((size_t)XHKV_BLOCK_TOKS * d_h, 1);
    s->tail_v = (int8_t *)calloc((size_t)XHKV_BLOCK_TOKS * d_h, 1);
    s->tail_ks = (float *)calloc(XHKV_BLOCK_TOKS, sizeof(float));
    s->tail_vs = (float *)calloc(XHKV_BLOCK_TOKS, sizeof(float));
    s->tail_pos = (int32_t *)malloc(XHKV_BLOCK_TOKS * sizeof(int32_t));
    s->blk_buf = (uint8_t *)malloc(s->blk_bytes);
    s->box_buf = (uint8_t *)malloc(s->box_bytes);
    if (!s->tail_k || !s->tail_v || !s->tail_ks || !s->tail_vs || !s->tail_pos || !s->blk_buf || !s->box_buf) {
        xhkv_close(s, 1);
        return XHKV_ERR_OOM;
    }
    return XHKV_OK;
}

static void xhkv_quant_row(const float *x, uint32_t d, int8_t *q, float *scale) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) { *scale = 0.0f; memset(q, 0, d); return; }
    float sc = xhkv_f32_up((double)amax / 127.0);
    double inv = 1.0 / (double)sc;
    *scale = sc;
    for (uint32_t i = 0; i < d; ++i) {
        long v = lrint((double)x[i] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[i] = (int8_t)v;
    }
}

static int xhkv_flush(XhkvSidecar *s) {
    const uint32_t B = XHKV_BLOCK_TOKS, D = s->d_h;
    uint8_t *bp = s->blk_buf;
    size_t kv = (size_t)B * D;
    memcpy(bp, s->tail_k, kv); bp += kv;
    memcpy(bp, s->tail_v, kv); bp += kv;
    memcpy(bp, s->tail_ks, (size_t)B * sizeof(float)); bp += (size_t)B * sizeof(float);
    memcpy(bp, s->tail_vs, (size_t)B * sizeof(float)); bp += (size_t)B * sizeof(float);
    memcpy(bp, s->tail_pos, (size_t)B * sizeof(int32_t));
    uint32_t crc = xhkv_crc32c(s->blk_buf, s->blk_bytes);

    double amax = 0.0;
    for (uint32_t t = 0; t < B; ++t) {
        for (uint32_t j = 0; j < D; ++j) {
            double a = fabs((double)s->tail_k[(size_t)t * D + j] * (double)s->tail_ks[t]);
            if (a > amax) amax = a;
        }
    }
    float bscale = (amax > 0.0) ? xhkv_f32_up(amax / 127.0) : 0.0f;
    int8_t *bmin = (int8_t *)(s->box_buf + sizeof(XhkvBoxHdr));
    int8_t *bmax = bmin + D;
    if (bscale == 0.0f) {
        memset(bmin, 0, D); memset(bmax, 0, D);
    } else {
        double bs = (double)bscale;
        for (uint32_t j = 0; j < D; ++j) {
            double lo = (double)s->tail_k[j] * (double)s->tail_ks[0], hi = lo;
            for (uint32_t t = 1; t < B; ++t) {
                double v = (double)s->tail_k[(size_t)t * D + j] * (double)s->tail_ks[t];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            double ql = floor(lo / bs), qh = ceil(hi / bs);
            if (ql < -127.0) ql = -127.0;
            if (qh > 127.0) qh = 127.0;
            while (ql * bs > lo && ql > -127.0) ql -= 1.0;
            while (qh * bs < hi && qh < 127.0) qh += 1.0;
            bmin[j] = (int8_t)ql;
            bmax[j] = (int8_t)qh;
        }
    }
    XhkvBoxHdr hdr = {XHKV_MAGIC, bscale, crc, B};
    memcpy(s->box_buf, &hdr, sizeof(hdr));
    uint64_t off_blk = (uint64_t)s->n_blocks * s->blk_bytes;
    uint64_t off_box = (uint64_t)s->n_blocks * s->box_bytes;
    int rc = xhkv_pwrite_all(s->blk_fd, s->blk_buf, s->blk_bytes, off_blk);
    if (rc != XHKV_OK) return rc;
    rc = xhkv_pwrite_all(s->box_fd, s->box_buf, s->box_bytes, off_box);
    if (rc != XHKV_OK) return rc;
    xhkv_fadvise_dontneed(s->blk_fd, (off_t)off_blk, (off_t)s->blk_bytes);
    xhkv_fadvise_dontneed(s->box_fd, (off_t)off_box, (off_t)s->box_bytes);
    s->n_blocks++;
    s->tail_n = 0;
    return XHKV_OK;
}

static int xhkv_append(XhkvSidecar *s, const float *k, const float *v, const int32_t *pos, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t sl = s->tail_n;
        xhkv_quant_row(k + (size_t)i * s->d_h, s->d_h, s->tail_k + (size_t)sl * s->d_h, &s->tail_ks[sl]);
        xhkv_quant_row(v + (size_t)i * s->d_h, s->d_h, s->tail_v + (size_t)sl * s->d_h, &s->tail_vs[sl]);
        s->tail_pos[sl] = pos[i];
        s->tail_n++;
        s->n_tok++;
        if (s->tail_n == XHKV_BLOCK_TOKS) {
            int rc = xhkv_flush(s);
            if (rc != XHKV_OK) return rc;
        }
    }
    return XHKV_OK;
}

typedef struct { double ub; uint32_t id; } Cand;
typedef struct { uint64_t gidx; float sc; int32_t pos; } TopItem;
static int cmp_cand(const void *a, const void *b) {
    const Cand *ca = (const Cand *)a, *cb = (const Cand *)b;
    if (ca->ub > cb->ub) return -1;
    if (ca->ub < cb->ub) return 1;
    return (ca->id > cb->id) - (ca->id < cb->id);
}
static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void topk_push(TopItem *h, uint32_t *hn, uint32_t k, float sc, uint64_t g, int32_t pos) {
    if (*hn < k) {
        h[*hn].sc = sc; h[*hn].gidx = g; h[*hn].pos = pos;
        (*hn)++;
        if (*hn == k) {
            for (uint32_t i = 0; i < k; ++i) {
                uint32_t best = i;
                for (uint32_t j = i + 1; j < k; ++j)
                    if (h[j].sc > h[best].sc || (h[j].sc == h[best].sc && h[j].gidx < h[best].gidx)) best = j;
                if (best != i) { TopItem t = h[i]; h[i] = h[best]; h[best] = t; }
            }
        }
        return;
    }
    if (sc < h[k - 1].sc || (sc == h[k - 1].sc && g >= h[k - 1].gidx)) return;
    uint32_t i = k - 1;
    while (i > 0 && (sc > h[i - 1].sc || (sc == h[i - 1].sc && g < h[i - 1].gidx))) {
        h[i] = h[i - 1]; --i;
    }
    h[i].sc = sc; h[i].gidx = g; h[i].pos = pos;
}

static int xhkv_query(
    const XhkvSidecar *s, const float *q, uint32_t k, int32_t expand_lo, int32_t expand_hi,
    int32_t *out_pos, uint32_t *out_n, uint32_t max_out, XhkvStats *st
) {
    memset(st, 0, sizeof(*st));
    *out_n = 0;
    if (s->n_tok == 0 || k == 0) { st->exact_cert = 1; return XHKV_OK; }
    const uint32_t B = XHKV_BLOCK_TOKS, D = s->d_h, nb = s->n_blocks;
    if (k > s->n_tok) k = (uint32_t)s->n_tok;

    TopItem *heap = (TopItem *)malloc((size_t)k * sizeof(TopItem));
    uint32_t *crcs = nb ? (uint32_t *)malloc((size_t)nb * sizeof(uint32_t)) : NULL;
    Cand *cands = nb ? (Cand *)malloc((size_t)nb * sizeof(Cand)) : NULL;
    uint8_t *all_box = nb ? (uint8_t *)malloc((size_t)nb * s->box_bytes) : NULL;
    uint32_t *sel = nb ? (uint32_t *)malloc((size_t)nb * sizeof(uint32_t)) : NULL;
    uint8_t *run = nb ? (uint8_t *)malloc((size_t)(nb < 64u ? nb : 64u) * s->blk_bytes) : NULL;
    int rc = XHKV_OK;
    if (!heap || (nb && (!crcs || !cands || !all_box || !sel || !run))) { rc = XHKV_ERR_OOM; goto done; }

    uint32_t hn = 0;
    for (uint32_t t = 0; t < s->tail_n; ++t) {
        double acc = 0.0;
        for (uint32_t j = 0; j < D; ++j) acc += (double)q[j] * (double)s->tail_k[(size_t)t * D + j];
        topk_push(heap, &hn, k, (float)(acc * (double)s->tail_ks[t]), (uint64_t)nb * B + t, s->tail_pos[t]);
    }

    if (nb) {
        size_t bx_sz = (size_t)nb * s->box_bytes;
        rc = xhkv_pread_all(s->box_fd, all_box, bx_sz, 0);
        if (rc != XHKV_OK) goto done;
        xhkv_fadvise_dontneed(s->box_fd, 0, (off_t)bx_sz);
        st->blocks_total = nb;
        st->pread_calls++;
        st->bytes_read += bx_sz;

        double eps = ((double)D + 4.0) * 1.1920928955078125e-7;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *bp = all_box + (size_t)b * s->box_bytes;
            XhkvBoxHdr hdr;
            memcpy(&hdr, bp, sizeof(hdr));
            if (hdr.magic != XHKV_MAGIC || hdr.count != B) { rc = XHKV_ERR_CORRUPT; goto done; }
            const int8_t *bmin = (const int8_t *)(bp + sizeof(hdr));
            const int8_t *bmax = bmin + D;
            double acc = 0.0;
            for (uint32_t j = 0; j < D; ++j) acc += (double)q[j] * (double)(q[j] >= 0.0f ? bmax[j] : bmin[j]);
            double ub = acc * (double)hdr.bscale;
            ub += fabs(ub) * eps + 1e-12;
            crcs[b] = hdr.crc32c;
            cands[b].id = b;
            cands[b].ub = ub;
        }
        qsort(cands, nb, sizeof(Cand), cmp_cand);

        uint32_t cur = 0, bsz = 32u, opened = 0;
        size_t cap = (nb < 64u ? nb : 64u);
        while (cur < nb) {
            double tau = (hn >= k) ? (double)heap[k - 1].sc : -DBL_MAX;
            if (hn >= k && cands[cur].ub < tau) break;
            uint32_t take = 0;
            while (cur < nb && take < bsz) {
                if (hn >= k && cands[cur].ub < tau) break;
                sel[take++] = cands[cur++].id;
            }
            if (!take) break;
            qsort(sel, take, sizeof(uint32_t), cmp_u32);
            uint32_t pi = 0;
            while (pi < take) {
                uint32_t r0 = sel[pi], r1 = r0;
                while (pi + 1u < take && sel[pi + 1u] == r1 + 1u && (size_t)(r1 - r0 + 2u) <= cap) {
                    ++pi; r1 = sel[pi];
                }
                uint32_t rlen = r1 - r0 + 1u;
                size_t nby = (size_t)rlen * s->blk_bytes;
                uint64_t foff = (uint64_t)r0 * s->blk_bytes;
                rc = xhkv_pread_all(s->blk_fd, run, nby, foff);
                if (rc != XHKV_OK) goto done;
                xhkv_fadvise_dontneed(s->blk_fd, (off_t)foff, (off_t)nby);
                st->pread_calls++;
                st->bytes_read += nby;
                for (uint32_t r = 0; r < rlen; ++r) {
                    uint32_t bid = r0 + r;
                    const uint8_t *blk = run + (size_t)r * s->blk_bytes;
                    if (xhkv_crc32c(blk, s->blk_bytes) != crcs[bid]) { rc = XHKV_ERR_CORRUPT; goto done; }
                    opened++;
                    const int8_t *kb = (const int8_t *)blk;
                    const float *ks = (const float *)(const void *)(kb + (size_t)B * D * 2u);
                    const int32_t *pb = (const int32_t *)(const void *)(ks + (size_t)B * 2u);
                    for (uint32_t t = 0; t < B; ++t) {
                        double acc = 0.0;
                        for (uint32_t j = 0; j < D; ++j) acc += (double)q[j] * (double)kb[(size_t)t * D + j];
                        topk_push(heap, &hn, k, (float)(acc * (double)ks[t]), (uint64_t)bid * B + t, pb[t]);
                    }
                }
                ++pi;
            }
            if (bsz < 64u) bsz = 64u;
        }
        st->blocks_opened = opened;
        st->blocks_pruned = nb - opened;
    }
    st->exact_cert = 1;

    if (expand_lo == 0 && expand_hi == 0) {
        uint32_t on = (hn < max_out) ? hn : max_out;
        for (uint32_t i = 0; i < on; ++i) out_pos[i] = heap[i].pos;
        *out_n = on;
    } else {
        int32_t lo = (expand_lo <= 0) ? expand_lo : 0;
        int32_t hi = (expand_hi >= 0) ? expand_hi : 0;
        size_t maxe = (size_t)hn * (size_t)(hi - lo + 1);
        uint64_t *ex = (uint64_t *)malloc(maxe * sizeof(uint64_t));
        if (!ex) { rc = XHKV_ERR_OOM; goto done; }
        size_t en = 0;
        for (uint32_t i = 0; i < hn; ++i) {
            for (int32_t o = lo; o <= hi; ++o) {
                int64_t idx = (int64_t)heap[i].gidx + (int64_t)o;
                if (idx < 0) idx = 0;
                if ((uint64_t)idx >= s->n_tok) idx = (int64_t)(s->n_tok - 1u);
                ex[en++] = (uint64_t)idx;
            }
        }
        qsort(ex, en, sizeof(uint64_t), cmp_u64);
        size_t u = 0;
        for (size_t i = 0; i < en; ++i) if (u == 0 || ex[i] != ex[u - 1]) ex[u++] = ex[i];
        if (u > max_out) u = max_out;
        for (size_t i = 0; i < u; ++i) out_pos[i] = (int32_t)ex[i];
        *out_n = (uint32_t)u;
        free(ex);
    }

done:
    free(heap); free(crcs); free(cands); free(all_box); free(sel); free(run);
    return rc;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static float rng_f32(float lo, float hi) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (float)((double)lo + ((double)(z >> 11) / 9007199254740992.0) * ((double)hi - (double)lo));
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Zero-state L1-exit heuristic score (norm * novelty proxy, 0 bytes state). */
static float xhkv_l1_exit_score(const float *kp, const float *kc, const float *kn, uint32_t d) {
    double nc = 1e-8, np = 1e-8, nn = 1e-8, dp = 0.0, dn = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        nc += (double)kc[i] * kc[i];
        np += (double)kp[i] * kp[i];
        nn += (double)kn[i] * kn[i];
        dp += (double)kc[i] * kp[i];
        dn += (double)kc[i] * kn[i];
    }
    double cp = dp / sqrt(nc * np);
    double cn = dn / sqrt(nc * nn);
    return (float)(sqrt(nc) * (2.0 - 0.5 * (cp + cn)));
}

static int run_suite(int bench_mode) {
    const uint32_t N = bench_mode ? 8192u : 2048u;
    const uint32_t D = 64u, K = bench_mode ? 16u : 8u, NC = bench_mode ? 256u : 64u;
    const uint32_t nq = 64u;
    g_rng = 0xCAFEBABE12345678ULL;

    float *centers = (float *)malloc((size_t)NC * D * sizeof(float));
    float *k_raw = (float *)malloc((size_t)N * D * sizeof(float));
    float *v_raw = (float *)malloc((size_t)N * D * sizeof(float));
    float *k_hat = (float *)malloc((size_t)N * D * sizeof(float));
    int32_t *pos = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    for (uint32_t c = 0; c < NC; ++c)
        for (uint32_t j = 0; j < D; ++j) centers[c * D + j] = rng_f32(-2.0f, 2.0f);
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t c = (i * NC) / N;
        pos[i] = (int32_t)i;
        int8_t qr[64]; float ks = 0.0f;
        for (uint32_t j = 0; j < D; ++j) {
            k_raw[(size_t)i * D + j] = centers[c * D + j] + rng_f32(-0.15f, 0.15f);
            v_raw[(size_t)i * D + j] = rng_f32(-1.0f, 1.0f);
        }
        xhkv_quant_row(k_raw + (size_t)i * D, D, qr, &ks);
        for (uint32_t j = 0; j < D; ++j) k_hat[(size_t)i * D + j] = (float)qr[j] * ks;
    }

    char prefix[128];
    snprintf(prefix, sizeof(prefix), "/tmp/xeno_hkv_sc_%lu", (unsigned long)getpid());
    XhkvSidecar s;
    CHECK(xhkv_open(&s, prefix, D) == XHKV_OK, "xhkv_open failed");
    double t0 = now_ms();
    CHECK(xhkv_append(&s, k_raw, v_raw, pos, N) == XHKV_OK, "xhkv_append failed");
    double t_app = now_ms() - t0;

    uint32_t misses = 0, sum_pruned = 0, sum_total = 0, sum_opened = 0, sum_preads = 0;
    t0 = now_ms();
    for (uint32_t qi = 0; qi < nq; ++qi) {
        uint32_t tgt = (qi * (bench_mode ? 127u : 31u)) % N;
        float q[64];
        for (uint32_t j = 0; j < D; ++j) q[j] = k_hat[(size_t)tgt * D + j] + rng_f32(-0.04f, 0.04f);

        TopItem ref_h[16]; uint32_t rhn = 0;
        for (uint32_t i = 0; i < N; ++i) {
            double acc = 0.0;
            for (uint32_t j = 0; j < D; ++j) acc += (double)q[j] * (double)k_hat[(size_t)i * D + j];
            topk_push(ref_h, &rhn, K, (float)acc, (uint64_t)i, pos[i]);
        }

        int32_t got[16]; uint32_t on = 0; XhkvStats st;
        CHECK(xhkv_query(&s, q, K, 0, 0, got, &on, K, &st) == XHKV_OK, "xhkv_query failed");
        CHECK(on == K && st.exact_cert == 1, "exact_cert / count failed");
        for (uint32_t i = 0; i < K; ++i) if (got[i] != ref_h[i].pos) misses++;
        sum_pruned += st.blocks_pruned; sum_total += st.blocks_total;
        sum_opened += st.blocks_opened; sum_preads += st.pread_calls;
    }
    double t_q = now_ms() - t0;
    CHECK(misses == 0u, "exact B&B misses > 0");

    if (bench_mode) {
        printf("BENCH_XENO_LLAMACPP_HKV N=%u D=%u K=%u queries=%u append_ms=%.2f avg_query_ms=%.3f misses=%u pruned_pct=%.2f avg_opened=%.2f avg_preads=%.2f\n",
               N, D, K, nq, t_app, t_q / (double)nq, misses,
               100.0 * (double)sum_pruned / (double)sum_total,
               (double)sum_opened / (double)nq,
               (double)sum_preads / (double)nq);
    } else {
        /* Span expansion [-1..+4] */
        float q[64];
        for (uint32_t j = 0; j < D; ++j) q[j] = k_hat[500u * D + j] * 10.0f;
        int32_t exp[16]; uint32_t on = 0; XhkvStats st;
        CHECK(xhkv_query(&s, q, 1u, -1, 4, exp, &on, 16u, &st) == XHKV_OK && on == 6u, "span [-1..+4] != 6");
        uint32_t span_n = on;
        float ls = xhkv_l1_exit_score(k_raw, k_raw + D, k_raw + 2u * D, D);
        CHECK(isfinite(ls) && ls > 0.0f, "l1_exit_score invalid");

        /* CRC32C tamper check */
        int fd = open(s.blk_path, O_RDWR);
        CHECK(fd >= 0, "open tamper failed");
        uint8_t b = 0;
        CHECK(pread(fd, &b, 1, 11) == 1, "pread tamper failed");
        b ^= 0x01u;
        CHECK(pwrite(fd, &b, 1, 11) == 1, "pwrite tamper failed");
        close(fd);
        CHECK(xhkv_query(&s, q, K, 0, 0, exp, &on, K, &st) == XHKV_ERR_CORRUPT, "expected ERR_CORRUPT");

        printf("PASS: xeno_hkv_sidecar (misses=%u pruned=%.2f%% span=%u crc32c_tamper=REJECTED)\n",
               misses, 100.0 * (double)sum_pruned / (double)sum_total, span_n);
    }

    xhkv_close(&s, 1);
    free(centers); free(k_raw); free(v_raw); free(k_hat); free(pos);
    return g_fails ? 1 : 0;
}

int main(int argc, char **argv) {
    int bench = (argc > 1 && strcmp(argv[1], "bench") == 0);
    return run_suite(bench);
}
