/* XENO-B243/B2 hook for llama.cpp (ggml-cpu): TQ1_0 weights served from a packed stream.
 *
 * Activated with XENO_B243=1 (B243 layout) or XENO_B2=1 (B2 layout, wins if both).
 * On the first mul_mat of a GGML_TYPE_TQ1_0 tensor:
 *   1. each 256-weight sub-block is dequantised with its scale forced to 1
 *      (llama.cpp's own dequantize_row_tq1_0), giving the trits 0..2,
 *   2. the trits are packed row by row - B243: 5 trits/byte, digit n-major,
 *      rows padded to a 160 multiple; B2: 2 bits/trit, 4 planes per 32-byte
 *      chunk, no padding (xeno_b2_pack of xeno_b243.c, shift-and-mask digits),
 *   3. the real per-256 scales are kept raw (f32 here).
 * mul_mat then quantises the activation to int8 per 256-block and accumulates
 * exact integer products per 32-wide digit plane; a plane never straddles a
 * 256 scale block (8 planes = 256 weights), so each block's scale is applied
 * exactly once. XENO_B2=1 also reuses each weight chunk across 2 tokens
 * (xeno_b2_gemv4q8_b2) so the weight stream is not re-read per token in prefill.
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
    uint8_t    *stream;   /* rows x ceil(cols/160)*32 bytes (B243 layout) */
    size_t      row_bytes;
    uint8_t    *stream_b2; /* rows x cols/4 bytes (B2 layout, XENO_B2=1) */
    size_t      row_bytes_b2;
    float      *scales;   /* rows x cols/256 */
} xeno_b243_entry_t;

static xeno_b243_entry_t g_entries[XENO_B243_MAX_TENSORS];
static _Atomic size_t   g_n_entries = 0;
static _Atomic uint64_t g_calls = 0;
static pthread_mutex_t  g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t   g_init_once = PTHREAD_ONCE_INIT;
static int              g_enabled = 0;
static int              g_b2 = 0; /* XENO_B2=1: serve from the B2 layout */

static void xeno_b243_report(void) {
    size_t n = atomic_load(&g_n_entries);
    if (!g_enabled || n == 0) return;
    size_t raw_tot = 0, cmp_tot = 0;
    for (size_t i = 0; i < n; i++) {
        raw_tot += g_entries[i].rows * (g_entries[i].cols / 256u) * 54u; /* block_tq1_0 */
        const size_t rb = g_b2 ? g_entries[i].row_bytes_b2 : g_entries[i].row_bytes;
        cmp_tot += g_entries[i].rows * rb + g_entries[i].rows * (g_entries[i].cols / 256u) * sizeof(float);
    }
    fprintf(stderr,
            "[XENO-%s] Packed %zu TQ1_0 tensors: %.2f MiB -> %.2f MiB (%.2f%%) | mul_mat_calls=%llu\n",
            g_b2 ? "B2" : "B243",
            n, (double)raw_tot / 1048576.0, (double)cmp_tot / 1048576.0,
            raw_tot ? 100.0 * (double)cmp_tot / (double)raw_tot : 0.0,
            (unsigned long long)atomic_load(&g_calls));
}

static void xeno_b243_init(void) {
    const char *e = getenv("XENO_B243");
    const char *b = getenv("XENO_B2");
    g_enabled = ((e && e[0] == '1') || (b && b[0] == '1')) ? 1 : 0;
    g_b2 = (b && b[0] == '1') ? 1 : 0;
    fprintf(stderr, "[XENO-B243-INIT] enabled=%d b2=%d b243=%s b2=%s\n",
            g_enabled, g_b2, e ? e : "(unset)", b ? b : "(unset)");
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
    uint8_t *stream_b2 = g_b2 ? (uint8_t *)malloc(rows * (cols / 4u)) : NULL;
    if (!trits || !scales || !stream || (g_b2 && !stream_b2)) {
        free(trits); free(scales); free(stream); free(stream_b2);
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
        if (g_b2) xeno_b2_pack(trits, cols, stream_b2 + r * (cols / 4u));
    }
    free(trits);

    g_entries[n].key = data;
    g_entries[n].rows = rows;
    g_entries[n].cols = cols;
    g_entries[n].stream = stream;
    g_entries[n].row_bytes = ngrp * 32;
    g_entries[n].stream_b2 = stream_b2;
    g_entries[n].row_bytes_b2 = g_b2 ? (cols / 4u) : 0;
    g_entries[n].scales = scales;
    atomic_store_explicit(&g_n_entries, n + 1u, memory_order_release);
    pthread_mutex_unlock(&g_mu);
    return &g_entries[n];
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
    if (g_b2) {
        const size_t nblk = cols / 256u;
        int8_t *q8a = (int8_t *)malloc((size_t)batch * cols);
        float *d8a = (float *)malloc((size_t)batch * nblk * sizeof(float));
        int32_t *bsa = (int32_t *)malloc((size_t)batch * nblk * sizeof(int32_t));
        if (!q8a || !d8a || !bsa) { free(q8a); free(d8a); free(bsa); free(q8); free(d8); free(bs); return 0; }
        for (size_t it = 0; it < batch; it++) {
            const float *act = (const float *)((const char *)src1->data + it * src1->nb[1]);
            xeno_b243_quant_act(act, cols, q8a + it * cols, d8a + it * nblk);
            xeno_b243_block_sums(q8a + it * cols, cols, bsa + it * nblk);
        }
        const size_t out_rows = dst->nb[1] / 4u; /* floats per token column of dst */
        size_t it = 0;
        while (it < batch) {
            float *out = (float *)((char *)dst->data + it * dst->nb[1]);
            size_t r = r0;
            size_t nt = batch - it; if (nt > 2) nt = 2;
            for (; r + 3 < r1; r += 4) {
                float *otok = (float *)((char *)dst->data + it * dst->nb[1]) + r;
                xeno_b2_gemv4q8_b2(e->stream_b2 + r * e->row_bytes_b2, e->row_bytes_b2,
                                    q8a + it * cols, cols,
                                    d8a + it * nblk, bsa + it * nblk, nblk,
                                    e->scales + r * (e->cols / 256u), cols,
                                    nt, otok, out_rows);
            }
            for (; r < r1; r++)
                for (size_t tt = 0; tt < nt; tt++) {
                    float *outt = (float *)((char *)dst->data + (it + tt) * dst->nb[1]);
                    outt[r] = xeno_b2_dotq8_avx2(e->stream_b2 + r * e->row_bytes_b2,
                                                  q8a + (it + tt) * cols,
                                                  d8a + (it + tt) * nblk, bsa + (it + tt) * nblk,
                                                  e->scales + r * (e->cols / 256u), cols);
                }
            if (debug && it == 0 && r0 < r1) { /* naive: full decode + scaled dense dot */
                uint8_t *trits = (uint8_t *)malloc(cols);
                float naive = 0;
                xeno_b2_unpack(e->stream_b2 + r0 * e->row_bytes_b2, cols, trits);
                const float *act0 = (const float *)((const char *)src1->data);
                for (size_t i = 0; i < cols; i++)
                    naive += ((float)trits[i] - 1.0f) * e->scales[r0 * (cols / 256) + i / 256] * act0[i];
                fprintf(stderr, "[B243-DEBUG] row %zu fast %.6f naive %.6f\n", r0, out[r0], naive);
                free(trits);
            }
            it += nt;
        }
        free(q8a); free(d8a); free(bsa);
        free(q8); free(d8); free(bs);
        return 1;
    }
    for (size_t it = 0; it < batch; it++) {
        const float *act = (const float *)((const char *)src1->data + it * src1->nb[1]);
        float *out = (float *)((char *)dst->data + it * dst->nb[1]);
        xeno_b243_quant_act(act, cols, q8, d8);
        xeno_b243_block_sums(q8, cols, bs);
        size_t r = r0;
        for (; r + 3 < r1; r += 4) {
            float o4[4];
            xeno_b243_gemv4q8(e->stream + r * e->row_bytes, e->row_bytes, q8, d8, bs,
                              e->scales + r * (e->cols / 256u), e->cols, o4);
            for (int i = 0; i < 4; i++) out[r + i] = o4[i];
        }
        for (; r < r1; r++)
            out[r] = xeno_b243_dotq8_avx2(e->stream + r * e->row_bytes, q8, d8, bs,
                                         e->scales + r * (e->cols / 256u), e->cols);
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
