#define _POSIX_C_SOURCE 200809L
#include "ggml-cpu-impl.h"
#include "xeno_bf16_v3.h"

int xeno_ggml_try_mul_mat(const struct ggml_compute_params *params, struct ggml_tensor *dst);

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * XENO-BF16 v4 (Mode 0x06 + SubBlk64) Hook for llama.cpp (ggml-cpu)
 *
 * Activated at runtime via XENO_GGML_BF16=1 (and optional XENO_GGML_VERIFY=1).
 * Packs every 2D GGML_TYPE_BF16 weight tensor ONCE into XENO-BF16 v4 lossless
 * format (~75.6-76.0% RAM, memcmp == 0) and executes ggml_compute_forward_mul_mat
 * directly from compressed rows across llama.cpp's native worker threads.
 * ========================================================================= */

#define XENO_GGML_MAX_TENSORS 1024

typedef struct {
    const void *key;
    size_t      rows;
    size_t      cols;
    size_t      raw_bytes;
    size_t      cmp_bytes;
    uint8_t    *cmp;
    size_t     *off;
} xeno_ggml_entry_t;

static xeno_ggml_entry_t g_entries[XENO_GGML_MAX_TENSORS];
static _Atomic size_t    g_n_entries   = 0;
static _Atomic size_t    g_verify_fail = 0;
static _Atomic uint64_t  g_calls       = 0;
static pthread_mutex_t   g_mu          = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t    g_init_once   = PTHREAD_ONCE_INIT;
static int               g_enabled     = 0;
static int               g_verify      = 0;

static void xeno_ggml_report(void) {
    size_t n = atomic_load(&g_n_entries);
    if (!g_enabled || n == 0) return;
    size_t raw_tot = 0, cmp_tot = 0;
    for (size_t i = 0; i < n; i++) {
        raw_tot += g_entries[i].raw_bytes;
        cmp_tot += g_entries[i].cmp_bytes;
    }
    fprintf(stderr,
            "[XENO-GGML] Packed %zu BF16 tensors: %.2f MiB -> %.2f MiB (%.2f%%, saved %.2f MiB) | "
            "verify=%s (fails=%zu) | mul_mat_calls=%llu\n",
            n,
            (double)raw_tot / (1024.0 * 1024.0),
            (double)cmp_tot / (1024.0 * 1024.0),
            raw_tot ? 100.0 * (double)cmp_tot / (double)raw_tot : 0.0,
            (double)(raw_tot - cmp_tot) / (1024.0 * 1024.0),
            g_verify ? "ON" : "off",
            atomic_load(&g_verify_fail),
            (unsigned long long)atomic_load(&g_calls));
}

static void xeno_ggml_init(void) {
    const char *e = getenv("XENO_GGML_BF16");
    g_enabled = (e && e[0] == '1') ? 1 : 0;
    const char *v = getenv("XENO_GGML_VERIFY");
    g_verify = (v && v[0] == '1') ? 1 : 0;
    if (g_enabled) atexit(xeno_ggml_report);
}

static const xeno_ggml_entry_t *xeno_ggml_get_or_pack(const void *data, size_t rows, size_t cols) {
    size_t n = atomic_load_explicit(&g_n_entries, memory_order_acquire);
    for (size_t i = 0; i < n; i++) {
        if (g_entries[i].key == data && g_entries[i].rows == rows && g_entries[i].cols == cols) {
            return &g_entries[i];
        }
    }

    pthread_mutex_lock(&g_mu);
    n = atomic_load_explicit(&g_n_entries, memory_order_relaxed);
    for (size_t i = 0; i < n; i++) {
        if (g_entries[i].key == data && g_entries[i].rows == rows && g_entries[i].cols == cols) {
            pthread_mutex_unlock(&g_mu);
            return &g_entries[i];
        }
    }
    if (n >= XENO_GGML_MAX_TENSORS) {
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }

    size_t max_row = (cols / 256u) * 513u + (cols % 256u) * 2u + 64u;
    uint8_t *cmp   = (uint8_t *)malloc(rows * max_row);
    size_t  *off   = (size_t *)malloc((rows + 1u) * sizeof(size_t));
    size_t  *rsz   = (size_t *)malloc(rows * sizeof(size_t));
    if (!cmp || !off || !rsz) {
        free(cmp); free(off); free(rsz);
        pthread_mutex_unlock(&g_mu);
        return NULL;
    }

    size_t cmp_bytes = xeno_v3_pack_bf16((const uint16_t *)data, rows, cols, cmp, off, rsz);
    free(rsz);
    uint8_t *shrunk = (uint8_t *)realloc(cmp, cmp_bytes > 0 ? cmp_bytes : 1u);
    if (shrunk) cmp = shrunk;

    if (g_verify) {
        uint16_t *check = (uint16_t *)malloc(rows * cols * sizeof(uint16_t));
        if (check) {
            xeno_v3_unpack_bf16(cmp, off, rows, cols, check);
            if (memcmp(check, data, rows * cols * sizeof(uint16_t)) != 0) {
                atomic_fetch_add(&g_verify_fail, 1u);
            }
            free(check);
        }
    }

    g_entries[n].key       = data;
    g_entries[n].rows      = rows;
    g_entries[n].cols      = cols;
    g_entries[n].raw_bytes = rows * cols * sizeof(uint16_t);
    g_entries[n].cmp_bytes = cmp_bytes;
    g_entries[n].cmp       = cmp;
    g_entries[n].off       = off;
    atomic_store_explicit(&g_n_entries, n + 1u, memory_order_release);
    pthread_mutex_unlock(&g_mu);
    return &g_entries[n];
}

int xeno_ggml_try_mul_mat(
    const struct ggml_compute_params *params,
    struct ggml_tensor *dst
) {
    pthread_once(&g_init_once, xeno_ggml_init);
    if (!g_enabled || params->use_ref) return 0;

    const struct ggml_tensor *src0 = dst->src[0];
    const struct ggml_tensor *src1 = dst->src[1];

    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return 0;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return 0;

    const size_t cols  = (size_t)src0->ne[0];
    const size_t rows  = (size_t)src0->ne[1];
    const size_t batch = (size_t)src1->ne[1];
    if (cols < 256u || rows < 64u || (size_t)src1->ne[0] != cols) return 0;
    if (src0->nb[0] != 2u || src0->nb[1] != cols * 2u) return 0;
    if (src1->nb[0] != 4u || src1->nb[1] != cols * 4u) return 0;
    if (dst->nb[0] != 4u || dst->nb[1] != rows * 4u) return 0;

    const xeno_ggml_entry_t *e = xeno_ggml_get_or_pack(src0->data, rows, cols);
    if (!e) return 0;

    const size_t ith = (size_t)params->ith;
    const size_t nth = (size_t)params->nth;
    if (ith == 0) atomic_fetch_add_explicit(&g_calls, 1u, memory_order_relaxed);

    size_t chunk = ((rows + nth - 1u) / nth);
    chunk = ((chunk + 5u) / 6u) * 6u; /* Align row stripes to 6x16 micro-kernel */
    size_t r0 = ith * chunk;
    size_t r1 = r0 + chunk;
    if (r0 >= rows) return 1;
    if (r1 > rows) r1 = rows;

    xeno_v3_linear_fwd_rows(
        e->cmp, e->off,
        (const float *)src1->data, (float *)dst->data,
        batch, rows, cols, r0, r1
    );
    return 1;
}
