/* XENO-SPEAR softmax hook: libm-free Pareto exp slots (dual-slot asymmetric Pareto,
 * Joyau IV v0.9) replacing expf in ggml softmax. Activated with XENO_SPEAR_SOFTMAX=1.
 *
 * Prec-Slot: (1 + t + t^2/2 + t^3/6)^(-8), t = -x/8, MSE 8.182e-9, monotone -> 0 OOD safe.
 * Fast-Slot: (1 - 0.24103x + 0.04144x^2)^(-4) >= exp(x) on [-28,0], 0 violations / 10001 -
 *           an upper bound, NOT bit-exact: use Prec for PPL runs (XENO_SPEAR_SOFTMAX_SLOT=prec|fast).
 * Mirrors the stock ggml_compute_forward_soft_max_f32 indexing (mask broadcast, scale,
 * per-thread row striding); bails out (returns 0) on alibi (max_bias>0), sinks, or a
 * non-contiguous first dim, so the stock path handles those.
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

/* rows x dim softmax, f32, mask src1 (F32/F16) broadcast like the stock path */
int xeno_spear_softmax(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * src2 = dst->src[2];
    if (dst->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32) return 0;
    if (src2 != NULL) return 0;                      /* attention sinks: stock path */
    if (dst->nb[0] != 4 || src0->nb[0] != 4) return 0;
    if (src1 && src1->nb[0] != (src1->type == GGML_TYPE_F16 ? 2 : 4)) return 0;
    if (src1 && (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16)) return 0;

    float scale = 1.0f, max_bias = 0.0f;
    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));
    if (max_bias > 0.0f) return 0;                   /* alibi: stock path */

    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int64_t nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];
    const int64_t nb11 = src1 ? src1->nb[1] : 1, nb12 = src1 ? src1->nb[2] : 1, nb13 = src1 ? src1->nb[3] : 1;
    const int64_t ne12 = src1 ? src1->ne[2] : 1, ne13 = src1 ? src1->ne[3] : 1;
    if (src1 && (src1->ne[0] != ne00 || src1->ne[1] != ne01)) return 0;

    const int ith = params->ith, nth = params->nth;
    const int prec = slot_prec();
    const int use_f16 = src1 && src1->type == GGML_TYPE_F16;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            const int64_t i12 = i02 % ne12, i13 = i03 % ne13;
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const float * sp = (const float *)((const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);
                const char * mp = src1 ? (const char *) src1->data + i01*nb11 + i12*nb12 + i13*nb13 : NULL;

                if (use_f16) {
                    const ggml_fp16_t * m16 = (const ggml_fp16_t *) mp;
                    for (int64_t i = 0; i < ne00; i++) dp[i] = scale * sp[i] + GGML_FP16_TO_FP32(m16[i]);
                } else if (mp) {
                    const float * m32 = (const float *) mp;
                    for (int64_t i = 0; i < ne00; i++) dp[i] = scale * sp[i] + m32[i];
                } else {
                    for (int64_t i = 0; i < ne00; i++) dp[i] = scale * sp[i];
                }

                float mx = -INFINITY;
                for (int64_t i = 0; i < ne00; i++) if (dp[i] > mx) mx = dp[i];
                double sum = 0;
                for (int64_t i = 0; i < ne00; i++) {
                    float e = prec ? pareto_prec(dp[i] - mx) : pareto_fast(dp[i] - mx);
                    dp[i] = e;
                    sum += (double) e;
                }
                float inv = (float)(1.0 / sum);
                for (int64_t i = 0; i < ne00; i++) dp[i] *= inv;
            }
        }
    }
    return 1;
}
