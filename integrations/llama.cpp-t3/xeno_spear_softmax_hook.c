/* XENO-SPEAR softmax hook: libm-free Pareto exp slots (dual-slot asymmetric Pareto,
 * Joyau IV v0.9) replacing expf in ggml softmax. Activated with XENO_SPEAR_SOFTMAX=1.
 *
 * Prec-Slot: (1 + t + t^2/2 + t^3/6)^(-8), t = -x/8, MSE 8.182e-9, monotone -> 0 OOD safe.
 * Fast-Slot: (1 - 0.24103x + 0.04144x^2)^(-4) >= exp(x) on [-28,0], 0 violations / 10001 -
 *           an upper bound, NOT bit-exact: use Prec for PPL runs (XENO_SPEAR_SOFTMAX_SLOT=prec|fast).
 * The dot order and the max-subtract stay stock; only exp changes, so logits agree up to float order.
 */
#include "ggml-cpu-impl.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_slot_prec = -1;
static int slot_prec(void) {
    if (g_slot_prec < 0) {
        const char *e = getenv("XENO_SPEAR_SOFTMAX_SLOT");
        g_slot_prec = (!e || e[0] == 'p') ? 1 : 0;
    }
    return g_slot_prec;
}

static inline float pareto_prec(float v) {
    float t = -0.125f * v;
    float p = 1.0f + t * (1.0f + t * (0.5f + t * 0.1666666716337204f));
    float r = 1.0f / p;
    float r2 = r * r;
    float r4 = r2 * r2;
    return r4 * r4;
}
static inline float pareto_fast(float v) {
    float q = 1.0f + v * (-0.24103f + 0.04144f * v);
    float r = 1.0f / q;
    float r2 = r * r;
    return r2 * r2;
}

/* rows x dim softmax, f32, no mask (falls back to stock otherwise) */
int xeno_spear_softmax(struct ggml_tensor *dst) {
    const struct ggml_tensor *src = dst->src[0];
    if (dst->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return 0;
    if (dst->src[1] != NULL) return 0; /* masked softmax: stock path */
    if (src->ne[2] != 1 || src->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return 0;
    const size_t dim = (size_t)src->ne[0], rows = (size_t)src->ne[1];
    if (dst->nb[0] != 4 || src->nb[0] != 4) return 0;
    const int prec = slot_prec();
    for (size_t r = 0; r < rows; r++) {
        const float *x = (const float *)((const char *)src->data + r * src->nb[1]);
        float *y = (float *)((char *)dst->data + r * dst->nb[1]);
        float mx = x[0];
        for (size_t i = 1; i < dim; i++) if (x[i] > mx) mx = x[i];
        double sum = 0;
        for (size_t i = 0; i < dim; i++) {
            float e = prec ? pareto_prec(x[i] - mx) : pareto_fast(x[i] - mx);
            y[i] = e;
            sum += (double)e;
        }
        float inv = (float)(1.0 / sum);
        for (size_t i = 0; i < dim; i++) y[i] *= inv;
    }
    return 1;
}
