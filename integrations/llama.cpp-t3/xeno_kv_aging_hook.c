/* XENO-KV aging score hook: per-cell attention-mass accumulation for the aging
 * KV eviction policy (XENO_KV_EVICT=1, default off).
 *
 * score = 4.5*S_sink + A_dec raw (no tail term, no recency R, no normalization),
 * evict lowest score, ties -> oldest position; sink positions <2 get the 4.5
 * bonus, last 2 resident positions are pinned. Aging: A_dec[c] *= gamma for all
 * cells, then A_dec[c] += sum_h softmax column mass (gamma env
 * XENO_KV_DECAY_GAMMA, default 0.85).
 *
 * Accumulation reads the softmax OUTPUT after the stock ggml softmax has run,
 * so the numerics are bit-identical to stock: this hook only observes. It runs
 * on the GGML_OP_SOFT_MAX dispatch, i.e. with -fa off: with Flash Attention on
 * CPU the attention softmax lives inside FLASH_ATTN_EXT and GGML_OP_SOFT_MAX is
 * never dispatched for attention (docs/VERIFIED.md line 152). The eviction
 * branch refuses to engage unless accumulation has engaged at least once
 * (xeno_kv_aging_engaged), so FA-on runs keep the default K-shift fallback.
 *
 * Single-stream models only: mask column c == cell index c in v_cells[0]
 * (rows == NULL in the mask builder, docs/KV_EVICT_HOOK_DESIGN.md). Columns
 * beyond the used cells are masked to -inf -> softmax 0, so they add nothing.
 */
#include "ggml-cpu-impl.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* published for the llama.cpp eviction patch (extern "C" there) */
int xeno_kv_n_cells = 0;

static float * g_a = NULL;   /* A_dec[c] */
static float * g_w = NULL;   /* pending column mass since the last commit */
static int     g_n = 0;
static int     g_engaged = 0;
static int     g_on = -1;
static int     g_lock = 0;
static double  g_gamma = 0.85;

static int kv_on(void) {
    if (g_on < 0) {
        g_on = getenv("XENO_KV_EVICT") ? 1 : 0;
        const char * e = getenv("XENO_KV_DECAY_GAMMA");
        if (e && e[0]) g_gamma = atof(e);
        if (g_gamma <= 0.0) g_gamma = 0.85;
    }
    return g_on;
}

static void ensure(int n) {
    if (n <= g_n) return;
    int m = g_n ? g_n : 64;
    while (m < n) m *= 2;
    float * a = (float *) malloc((size_t) m * sizeof(float));
    float * w = (float *) malloc((size_t) m * sizeof(float));
    if (!a || !w) { free(a); free(w); return; } /* OOM: keep the old tables */
    if (g_a) memcpy(a, g_a, (size_t) g_n * sizeof(float));
    if (g_w) memcpy(w, g_w, (size_t) g_n * sizeof(float));
    for (int i = g_n; i < m; i++) { a[i] = 0.0f; w[i] = 0.0f; }
    free(g_a); free(g_w);
    g_a = a; g_w = w;
    g_n = m;
}

int xeno_kv_aging_engaged(void) { return g_engaged; }
void xeno_kv_aging_lock(int l) { g_lock = l ? 1 : 0; }
void xeno_kv_aging_ensure(int n) { ensure(n); }

/* decay + commit: A_dec *= gamma^n for all cells, then A_dec += pending w */
void xeno_kv_aging_step(int n_tokens) {
    if (!kv_on() || g_lock || !g_a) return;
    double gp = 1.0;
    for (int i = 0; i < n_tokens; i++) gp *= g_gamma;
    for (int i = 0; i < g_n; i++) {
        g_a[i] = (float) ((double) g_a[i] * gp) + g_w[i];
        g_w[i] = 0.0f;
    }
}

void xeno_kv_aging_reset_cells(const uint32_t * idxs, uint32_t n) {
    if (!kv_on() || !g_a) return;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t c = idxs[i];
        if (c < (uint32_t) g_n) { g_a[c] = 0.0f; g_w[c] = 0.0f; }
    }
}

void xeno_kv_aging_clear(void) {
    if (!kv_on() || !g_a) return;
    for (int i = 0; i < g_n; i++) { g_a[i] = 0.0f; g_w[i] = 0.0f; }
    g_engaged = 0;
}

float xeno_kv_aging_get(int cell) {
    if (!g_a || cell < 0 || cell >= g_n) return 0.0f;
    return g_a[cell];
}

/* accumulate sum_h softmax column mass of dst into w[]. thread ith==0 only,
 * after a threadpool barrier so every row of dst is final. */
void xeno_kv_aging_accum(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (!kv_on()) return;
    if (dst->type != GGML_TYPE_F32) return;
    if (dst->nb[0] != 4) return;
    if (xeno_kv_n_cells > 0 && dst->ne[0] > xeno_kv_n_cells) return; /* not attention */
    ggml_barrier(params->threadpool);
    if (params->ith != 0) return;

    const int64_t ne00 = dst->ne[0];
    if (ne00 <= 0) return;
    ensure((int) ne00);
    g_engaged = 1;
    { static int dbg5 = -1; if (dbg5 < 0) { const char *ev = getenv("XENO_KV_EVICT_DEBUG"); dbg5 = (ev && ev[0] == 49); } if (dbg5) fprintf(stderr, "[XENO-KV] accum engaged ne00=%lld n_cells=%d src2=%p\n", (long long)ne00, xeno_kv_n_cells, (void*)dst->src[2]); }

    const int64_t ne01 = dst->ne[1], ne02 = dst->ne[2], ne03 = dst->ne[3];
    const size_t nb1 = (size_t) dst->nb[1], nb2 = (size_t) dst->nb[2], nb3 = (size_t) dst->nb[3];
    const char * base = (const char *) dst->data;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                const float * dp = (const float *) (base + i01 * nb1 + i02 * nb2 + i03 * nb3);
                for (int64_t c = 0; c < ne00; c++) {
                    if (dp[c] != 0.0f) g_w[c] += dp[c];
                }
            }
        }
    }
}
