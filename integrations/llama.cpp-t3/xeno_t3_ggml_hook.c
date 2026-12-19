/* XENO-T3 hook for llama.cpp (ggml-cpu): TQ1_0 weights served from a T3 stream.
 *
 * Activated with XENO_T3=1. On the first mul_mat of a GGML_TYPE_TQ1_0 tensor:
 *   1. every 256-weight sub-block is dequantised with its scale forced to 1,
 *      giving the pure trits {-1, 0, +1} (code = trit + 1, the exact reference
 *      unpack of llama.cpp itself - no re-derived bit layout),
 *   2. the real per-256 scales are kept raw (2 bytes each, as TQ1_0 stores them),
 *   3. the whole code stream is XENO-T3 packed (interleaved rANS, ~1.56 b/w).
 * Then mul_mat decodes one 64 Ki block at a time and accumulates
 * scale * dot(codes, act) - the weights are never materialised.
 *
 * The dot order differs from the stock AVX2 kernel, so logits are equal up to
 * float summation order, not bit-exact: verify with perplexity / greedy output.
 *
 * RAM: T3 stream + raw scales vs the TQ1_0 tensor: measured, printed at exit.
 */
#include "ggml-cpu-impl.h"
#include "ggml-quants.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the codec is compiled into this TU (no separate CMake source, no its main) */
#define XENO_T3_NO_MAIN
#include "xeno_t3.c"

int xeno_t3_mul_mat(const struct ggml_compute_params *params, struct ggml_tensor *dst);

#define XENO_T3_MAX_TENSORS 1024

typedef struct {
    const void *key;
    size_t      rows, cols;
    uint8_t    *stream;
    size_t      stream_len;
    t3_index    idx;
    float      *scales; /* one per 256 weights, row-major */
} xeno_t3_entry_t;

static xeno_t3_entry_t  g_entries[XENO_T3_MAX_TENSORS];
static _Atomic size_t   g_n_entries = 0;
static _Atomic uint64_t g_calls = 0;
static pthread_mutex_t  g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t   g_init_once = PTHREAD_ONCE_INIT;
static int              g_enabled = 0;

static void xeno_t3_report(void) {
    size_t n = atomic_load(&g_n_entries);
    if (!g_enabled || n == 0) return;
    size_t raw_tot = 0, cmp_tot = 0;
    for (size_t i = 0; i < n; i++) {
        raw_tot += g_entries[i].rows * (g_entries[i].cols / 256u) * 54u; /* block_tq1_0 */
        cmp_tot += g_entries[i].stream_len + g_entries[i].rows * (g_entries[i].cols / 256u) * sizeof(float);
    }
    fprintf(stderr,
            "[XENO-T3] Packed %zu TQ1_0 tensors: %.2f MiB -> %.2f MiB (%.2f%%) | mul_mat_calls=%llu\n",
            n, (double)raw_tot / 1048576.0, (double)cmp_tot / 1048576.0,
            raw_tot ? 100.0 * (double)cmp_tot / (double)raw_tot : 0.0,
            (unsigned long long)atomic_load(&g_calls));
}

static void xeno_t3_init(void) {
    const char *e = getenv("XENO_T3");
    g_enabled = (e && e[0] == '1') ? 1 : 0;
    if (g_enabled) atexit(xeno_t3_report);
}

static const xeno_t3_entry_t *xeno_t3_get_or_pack(const void *data, size_t rows, size_t cols,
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
    if (n >= XENO_T3_MAX_TENSORS) { pthread_mutex_unlock(&g_mu); return NULL; }

    const size_t nblk = cols / 256u;
    uint8_t *codes  = (uint8_t *)malloc(rows * cols);
    float   *scales = (float *)malloc(rows * nblk * sizeof(float));
    uint8_t *stream = NULL;
    t3_index idx = {NULL, 0, 0};
    if (!codes || !scales) goto fail;

    /* exact reference unpack, one 256-weight block at a time, scale forced to 1 */
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *row = (const uint8_t *)data + r * row_stride;
        for (size_t b = 0; b < nblk; b++) {
            block_tq1_0 blk;
            memcpy(&blk, row + b * sizeof(block_tq1_0), sizeof blk);
            scales[r * nblk + b] = GGML_FP16_TO_FP32(blk.d);
            blk.d = (ggml_half)0x3C00; /* 1.0 */
            float tmp[256];
            dequantize_row_tq1_0(&blk, tmp, 256);
            for (int i = 0; i < 256; i++) {
                int c = (int)(tmp[i] + 1.5f); /* {-1,0,1} -> {0,1,2}, RNE-safe */
                codes[r * cols + b * 256 + i] = (uint8_t)(c < 0 ? 0 : c > 3 ? 3 : c);
            }
        }
    }
    stream = (uint8_t *)malloc(xeno_t3_bound(rows * cols));
    if (!stream) goto fail;
    size_t len = xeno_t3_pack(codes, rows * cols, stream);
    if (len == 0 || xeno_t3_index(stream, len, &idx) != 0) goto fail;
    free(codes);
    codes = NULL;

    g_entries[n].key = data;
    g_entries[n].rows = rows;
    g_entries[n].cols = cols;
    g_entries[n].stream = stream;
    g_entries[n].stream_len = len;
    g_entries[n].idx = idx;
    g_entries[n].scales = scales;
    atomic_store_explicit(&g_n_entries, n + 1u, memory_order_release);
    pthread_mutex_unlock(&g_mu);
    return &g_entries[n];

fail:
    free(codes); free(scales); free(stream); xeno_t3_index_free(&idx);
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

int xeno_t3_mul_mat(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    pthread_once(&g_init_once, xeno_t3_init);
    if (!g_enabled || params->use_ref) return 0;

    const struct ggml_tensor *src0 = dst->src[0];
    const struct ggml_tensor *src1 = dst->src[1];
    if (src0->type != GGML_TYPE_TQ1_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return 0;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return 0;
    const size_t cols = (size_t)src0->ne[0], rows = (size_t)src0->ne[1], batch = (size_t)src1->ne[1];
    if (cols % 256u || src1->ne[0] != (int64_t)cols) return 0;
    if (src0->nb[0] != sizeof(block_tq1_0) || src0->nb[1] != cols / 256u * sizeof(block_tq1_0)) return 0;
    if (src1->nb[0] != 4u || dst->nb[0] != 4u) return 0;

    const xeno_t3_entry_t *e = xeno_t3_get_or_pack(src0->data, rows, cols, src0->nb[1]);
    if (!e) return 0;
    if (params->ith == 0) atomic_fetch_add_explicit(&g_calls, 1u, memory_order_relaxed);

    /* this hook owns the whole row split (ggml's chunking is bypassed) */
    const size_t ith = (size_t)params->ith, nth = (size_t)params->nth;
    const size_t dr = (rows + nth - 1) / nth;
    const size_t r0 = dr * ith, r1 = r0 + dr < rows ? r0 + dr : rows;
    if (r0 >= r1) return 1;
    const size_t nblk = cols / 256u;

    uint8_t *blk = (uint8_t *)malloc(1u << 16);
    if (!blk) return 0;
    const size_t b_first = (r0 * cols) / (1u << 16), b_last = (r1 * cols - 1) / (1u << 16);
    float *tmp = (float *)calloc(r1 - r0, sizeof(float));
    if (!tmp) { free(blk); return 0; }
    for (size_t it = 0; it < batch; it++) {
        const float *act = (const float *)((const char *)src1->data + it * src1->nb[1]);
        float *out = (float *)((char *)dst->data + it * dst->nb[1]);
        memset(tmp, 0, (r1 - r0) * sizeof(float));
        for (size_t b = b_first; b <= b_last; b++) {
            if (xeno_t3_decode_block(e->stream, e->stream_len, &e->idx, b, blk) != 0) {
                free(blk); free(tmp);
                return 0;
            }
            const size_t b0 = b << 16;
            const size_t g0 = r0 * cols > b0 ? r0 * cols : b0;
            const size_t g1 = r1 * cols < b0 + (1u << 16) ? r1 * cols : b0 + (1u << 16);
            for (size_t g = g0; g < g1; g += 256) {
                const size_t r = g / cols, w = g % cols;
                const float s = e->scales[r * nblk + w / 256u];
                const uint8_t *c = blk + (g - b0);
                const float *a = act + w;
                float acc = 0;
                for (int i = 0; i < 256; i++) acc += ((float)c[i] - 1.0f) * a[i];
                tmp[r - r0] += s * acc;
            }
        }
        for (size_t r = r0; r < r1; r++) out[r] = tmp[r - r0];
    }
    free(blk);
    free(tmp);
    return 1;
}
