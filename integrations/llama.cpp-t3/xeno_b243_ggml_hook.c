/* XENO-B243 hook for llama.cpp (ggml-cpu): TQ1_0 weights served from a B243 stream.
 *
 * Activated with XENO_B243=1. On the first mul_mat of a GGML_TYPE_TQ1_0 tensor:
 *   1. each 256-weight sub-block is dequantised with its scale forced to 1
 *      (llama.cpp's own dequantize_row_tq1_0), giving the trits 0..2,
 *   2. the trits are B243-packed row by row (5 trits/byte, digit n-major,
 *      rows padded to a 160 multiple; the byte is the 8-bit rescaled base-3
 *      encoding of xeno_b243.c, whose all-8-bit SIMD extraction is exact),
 *   3. the real per-256 scales are kept raw (f32 here).
 * mul_mat then quantises the activation to int8 per 256-block and accumulates
 * exact integer products per 32-wide digit plane; a plane never straddles a
 * 256 scale block (8 planes = 256 weights), so each block's scale is applied
 * exactly once - this is how the 160/256 misalignment is resolved.
 *
 * The dot order differs from the stock kernel: logits agree up to float order.
 */
#include "ggml-cpu-impl.h"
#include "ggml-quants.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XENO_B243_NO_MAIN
#include "xeno_b243.c"

int xeno_b243_mul_mat(const struct ggml_compute_params *params, struct ggml_tensor *dst);

#define XENO_B243_MAX_TENSORS 1024

typedef struct {
    const void *key;
    size_t      rows, cols;
    uint8_t    *stream;   /* rows x ceil(cols/160)*32 bytes */
    size_t      row_bytes;
    float      *scales;   /* rows x cols/256 */
} xeno_b243_entry_t;

static xeno_b243_entry_t g_entries[XENO_B243_MAX_TENSORS];
static _Atomic size_t   g_n_entries = 0;
static _Atomic uint64_t g_calls = 0;
static pthread_mutex_t  g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t   g_init_once = PTHREAD_ONCE_INIT;
static int              g_enabled = 0;

static void xeno_b243_report(void) {
    size_t n = atomic_load(&g_n_entries);
    if (!g_enabled || n == 0) return;
    size_t raw_tot = 0, cmp_tot = 0;
    for (size_t i = 0; i < n; i++) {
        raw_tot += g_entries[i].rows * (g_entries[i].cols / 256u) * 54u; /* block_tq1_0 */
        cmp_tot += g_entries[i].rows * g_entries[i].row_bytes + g_entries[i].rows * (g_entries[i].cols / 256u) * sizeof(float);
    }
    fprintf(stderr,
            "[XENO-B243] Packed %zu TQ1_0 tensors: %.2f MiB -> %.2f MiB (%.2f%%) | mul_mat_calls=%llu\n",
            n, (double)raw_tot / 1048576.0, (double)cmp_tot / 1048576.0,
            raw_tot ? 100.0 * (double)cmp_tot / (double)raw_tot : 0.0,
            (unsigned long long)atomic_load(&g_calls));
}

static void xeno_b243_init(void) {
    const char *e = getenv("XENO_B243");
    g_enabled = (e && e[0] == '1') ? 1 : 0;
    if (g_enabled) atexit(xeno_b243_report);
}

static const xeno_b243_entry_t *xeno_b243_get_or_pack(const void *data, size_t rows, size_t cols,
                                                      size_t row_stride) {
    size_t n = atomic_load_explicit(&g_n_entries, memory_order_acquire);
    for (size_t i = 0; i < n; i++)
        if (g_entries[i].key == data && g_entries[i].rows == rows && g_entries[i].cols == cols)
            return &g_entries[i];

    pthread_mutex_lock(&g_mu);
    n = atomic_load_explicit(&g_n_entries, memory_order_relaxed);
    for (size_t i = 0; i < n; i++) {
        if (g_entries[i].key == data && g_entries[i].rows == rows && g_entries[i].cols == cols) {
            pthread_mutex_unlock(&g_mu);
            return &g_entries[i];
        }
    }
    if (n >= XENO_B243_MAX_TENSORS) { pthread_mutex_unlock(&g_mu); return NULL; }

    const size_t nblk = cols / 256u, ngrp = (cols + B243_GROUP - 1) / B243_GROUP;
    const size_t row_pad = ngrp * B243_GROUP;
    uint8_t *trits = (uint8_t *)malloc(row_pad);
    float *scales = (float *)malloc(rows * nblk * sizeof(float));
    uint8_t *stream = (uint8_t *)malloc(rows * ngrp * 32);
    if (!trits || !scales || !stream) {
        free(trits); free(scales); free(stream);
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *row = (const uint8_t *)data + r * row_stride;
        memset(trits, 0, row_pad);
        for (size_t b = 0; b < nblk; b++) {
            block_tq1_0 blk;
            memcpy(&blk, row + b * sizeof(block_tq1_0), sizeof blk);
            scales[r * nblk + b] = GGML_FP16_TO_FP32(blk.d);
            blk.d = (ggml_half)0x3C00; /* 1.0 */
            float tmp[256];
            dequantize_row_tq1_0(&blk, tmp, 256);
            for (int i = 0; i < 256; i++) {
                int c = (int)(tmp[i] + 1.5f); /* {-1,0,1} -> {0,1,2} */
                trits[b * 256 + i] = (uint8_t)(c < 0 ? 0 : c > 2 ? 2 : c);
            }
        }
        xeno_b243_pack(trits, row_pad, stream + r * ngrp * 32);
    }
    free(trits);

    g_entries[n].key = data;
    g_entries[n].rows = rows;
    g_entries[n].cols = cols;
    g_entries[n].stream = stream;
    g_entries[n].row_bytes = ngrp * 32;
    g_entries[n].scales = scales;
    atomic_store_explicit(&g_n_entries, n + 1u, memory_order_release);
    pthread_mutex_unlock(&g_mu);
    return &g_entries[n];
}

/* tail (fewer than 4 rows left): exact scalar dot, weight and act scale per block */
static float xeno_b243_row_dot_tail(const xeno_b243_entry_t *e, size_t r,
                                    const int8_t *q8, const float *d8) {
    const uint8_t *pk = e->stream + r * e->row_bytes;
    const float *sc = e->scales + r * (e->cols / 256u);
    uint8_t trits[B243_GROUP];
    float acc = 0;
    int64_t run = 0;
    const uint32_t nplanes = (uint32_t)e->cols / 32u;
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p && p % 8u == 0) {
            acc += (float)run * d8[p / 8u - 1u] * sc[p / 8u - 1u];
            run = 0;
        }
        if (p % 5u == 0) xeno_b243_unpack(pk + (p / 5u) * 32u, B243_GROUP, trits);
        const uint8_t *tp = trits + (p % 5u) * 32u;
        for (uint32_t i = 0; i < 32; i++) run += ((int)tp[i] - 1) * (int)q8[p * 32u + i];
    }
    acc += (float)run * d8[nplanes / 8u - 1u] * sc[nplanes / 8u - 1u];
    return acc;
}

/* four rows at once: the activation q8 vectors are loaded once for all four */
static void xeno_b243_row_dot4(const xeno_b243_entry_t *e, size_t r,
                               const int8_t *q8, const float *d8, const int32_t *bs,
                               float out[4]) {
    const __m256i one16 = _mm256_set1_epi16(1);
    const uint8_t *pk = e->stream + r * e->row_bytes;
    const uint32_t nplanes = (uint32_t)e->cols / 32u;
    const float *sc = e->scales + r * (e->cols / 256u);
    __m256i acc[4];
    float f[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; i++) acc[i] = _mm256_setzero_si256();
    __m256i x[4];
    for (int i = 0; i < 4; i++) x[i] = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0)
            for (int i = 0; i < 4; i++)
                x[i] = _mm256_loadu_si256((const __m256i *)(pk + (size_t)i * e->row_bytes + (p / 5u) * 32u));
        if (p && p % 8u == 0) {
            const uint32_t blk = p / 8u - 1u;
            for (int i = 0; i < 4; i++) {
                f[i] += (float)(b243_hsum_i32(_mm256_madd_epi16(acc[i], one16)) - bs[blk]) *
                        d8[blk] * sc[(size_t)i * (e->cols / 256u) + blk];
                acc[i] = _mm256_setzero_si256();
            }
        }
        const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + p * 32u));
        for (int i = 0; i < 4; i++) {
            acc[i] = _mm256_add_epi16(acc[i], _mm256_maddubs_epi16(b243_field(x[i]), qy));
            if (p % 5u != 4u) x[i] = b243_mul3(x[i]);
        }
    }
    {
        const uint32_t blk = (nplanes - 1u) / 8u;
        for (int i = 0; i < 4; i++)
            f[i] += (float)(b243_hsum_i32(_mm256_madd_epi16(acc[i], one16)) - bs[blk]) *
                    d8[blk] * sc[(size_t)i * (e->cols / 256u) + blk];
    }
    for (int i = 0; i < 4; i++) out[i] = f[i];
}

int xeno_b243_mul_mat(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    pthread_once(&g_init_once, xeno_b243_init);
    if (!g_enabled || params->use_ref) return 0;

    const struct ggml_tensor *src0 = dst->src[0];
    const struct ggml_tensor *src1 = dst->src[1];
    if (src0->type != GGML_TYPE_TQ1_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return 0;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return 0;
    const size_t cols = (size_t)src0->ne[0], rows = (size_t)src0->ne[1], batch = (size_t)src1->ne[1];
    if (cols % 256u || src1->ne[0] != (int64_t)cols) return 0;
    if (src0->nb[0] != sizeof(block_tq1_0) || src0->nb[1] != cols / 256u * sizeof(block_tq1_0)) return 0;
    if (src1->nb[0] != 4u || dst->nb[0] != 4u) return 0;

    const xeno_b243_entry_t *e = xeno_b243_get_or_pack(src0->data, rows, cols, src0->nb[1]);
    if (!e) return 0;
    if (params->ith == 0) atomic_fetch_add_explicit(&g_calls, 1u, memory_order_relaxed);

    const size_t ith = (size_t)params->ith, nth = (size_t)params->nth;
    const size_t dr = (rows + nth - 1) / nth;
    const size_t r0 = dr * ith, r1 = r0 + dr < rows ? r0 + dr : rows;
    if (r0 >= r1) return 1;

    int8_t *q8 = (int8_t *)malloc(cols);
    float *d8 = (float *)malloc((cols / 256u) * sizeof(float));
    int32_t *bs = (int32_t *)malloc((cols / 256u) * sizeof(int32_t));
    if (!q8 || !d8 || !bs) { free(q8); free(d8); free(bs); return 0; }
    static int debug = -1;
    if (debug < 0) { const char *ev = getenv("XENO_B243_DEBUG"); debug = (ev && ev[0] == '1'); }
    if (debug) fprintf(stderr, "[B243-DEBUG] mul_mat rows=%zu cols=%zu batch=%zu ith=%zu/%zu\n",
                       rows, cols, batch, ith, nth);
    for (size_t it = 0; it < batch; it++) {
        const float *act = (const float *)((const char *)src1->data + it * src1->nb[1]);
        float *out = (float *)((char *)dst->data + it * dst->nb[1]);
        xeno_b243_quant_act(act, cols, q8, d8);
        xeno_b243_block_sums(q8, cols, bs);
        size_t r = r0;
        for (; r + 3 < r1; r += 4) {
            float o4[4];
            xeno_b243_row_dot4(e, r, q8, d8, bs, o4);
            for (int i = 0; i < 4; i++) out[r + i] = o4[i];
        }
        for (; r < r1; r++) out[r] = xeno_b243_row_dot_tail(e, r, q8, d8);
        if (debug && it == 0 && r0 < r1) { /* naive: full decode + scaled dense dot */
            uint8_t *trits = (uint8_t *)malloc((e->row_bytes / 32) * B243_GROUP);
            float naive = 0;
            xeno_b243_unpack(e->stream + r0 * e->row_bytes, (e->row_bytes / 32) * B243_GROUP, trits);
            for (size_t i = 0; i < cols; i++)
                naive += ((float)trits[i] - 1.0f) * e->scales[r0 * (cols / 256) + i / 256] * act[i];
            fprintf(stderr, "[B243-DEBUG] row %zu fast %.6f naive %.6f\n", r0, out[r0], naive);
            free(trits);
        }
    }
    free(q8);
    free(d8);
    free(bs);
    return 1;
}
