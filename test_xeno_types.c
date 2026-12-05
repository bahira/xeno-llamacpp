// test_xeno_types.c - verifies the CPU XENO Q6/Q8 ggml-style types.
//   * block sizes match the bit rates,
//   * quantize -> dequantize fidelity (cosine, max error),
//   * packing is deterministic,
//   * scalar dot == dot over dequantized weights,
//   * AVX2 Q8 dot == scalar Q8 dot.
#include "xeno_ggml_types.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xs(void) { uint64_t x = rs; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return rs = x; }
static inline double uni(void) { return (xs() >> 11) * (1.0 / 9007199254740992.0); }
static inline double gauss(void) {
    double u1 = uni() + 1e-12, u2 = uni();
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

int main(void) {
    enum { N = 1 << 16 };
    static float w[N], act[N], deq6[N], deq8[N];
    static block_xeno_q6 q6[N / QK_XENO], q6b[N / QK_XENO];
    static block_xeno_q8 q8[N / QK_XENO];
    static uint16_t bf[N];

    if (sizeof(block_xeno_q6) != 24 || sizeof(block_xeno_q8) != 32) {
        printf("FAIL block size: q6=%zu q8=%zu\n", sizeof(block_xeno_q6), sizeof(block_xeno_q8));
        return 1;
    }
    // realistic exponent spread around 127
    for (int i = 0; i < N; i++) {
        int e = 127 + (int)lround(gauss() * 2.0);
        if (e < 120) e = 120;
        if (e > 134) e = 134;
        w[i] = ldexpf(1.0f + 0.5f * (float)uni(), e - 127) * ((xs() & 1) ? -1.0f : 1.0f);
        act[i] = (float)gauss();
    }
    for (int i = 0; i < N; i++) bf[i] = xeno_f32_bf16(w[i]);

    xq_lut L;
    xq_build_lut(&L, bf, N);

    xeno_quantize_row_q6(w, q6, N, &L);
    xeno_quantize_row_q6(w, q6b, N, &L);
    int det = memcmp(q6, q6b, sizeof(q6)) == 0;
    xeno_quantize_row_q8(w, q8, N, &L);
    xeno_dequantize_row_q6(q6, deq6, N, &L);
    xeno_dequantize_row_q8(q8, deq8, N, &L);

    double d6 = 0, n6 = 0, r6 = 0, m6 = 0, d8 = 0, n8 = 0, r8 = 0, m8 = 0;
    for (int i = 0; i < N; i++) {
        double o = w[i], a = deq6[i], b = deq8[i];
        d6 += a * o; n6 += a * a; r6 += o * o; if (fabs(a - o) > m6) m6 = fabs(a - o);
        d8 += b * o; n8 += b * b; r8 += o * o; if (fabs(b - o) > m8) m8 = fabs(b - o);
    }
    printf("Q6 cos=%.6f max|err|=%.4e  (%zu B/block, %.1f b/w)  deterministic=%s\n",
           d6 / sqrt(n6 * r6), m6, sizeof(block_xeno_q6), 8.0 * sizeof(block_xeno_q6) / QK_XENO, det ? "yes" : "NO");
    printf("Q8 cos=%.6f max|err|=%.4e  (%zu B/block, %.1f b/w)\n",
           d8 / sqrt(n8 * r8), m8, sizeof(block_xeno_q8), 8.0 * sizeof(block_xeno_q8) / QK_XENO);

    float s6 = xeno_vec_dot_q6_f32(N, q6, act, &L);
    float s8 = xeno_vec_dot_q8_f32(N, q8, act, &L);
    float a8 = xeno_vec_dot_q8_f32_avx2(N, q8, act, &L);
    double ref6 = 0, ref8 = 0;
    for (int i = 0; i < N; i++) { ref6 += (double)deq6[i] * act[i]; ref8 += (double)deq8[i] * act[i]; }

    double e6 = fabs(s6 - ref6) / (fabs(ref6) + 1e-30);
    double e8 = fabs(s8 - ref8) / (fabs(ref8) + 1e-30);
    double ea = fabs(a8 - s8) / (fabs(s8) + 1e-30);
    printf("dot q6  scalar=%.6f ref=%.6f rel=%.2e\n", s6, ref6, e6);
    printf("dot q8  scalar=%.6f ref=%.6f rel=%.2e\n", s8, ref8, e8);
    printf("dot q8  avx2  =%.6f vs scalar rel=%.2e\n", a8, ea);

    int ok = det && e6 < 1e-5 && e8 < 1e-5 && ea < 1e-5;
    printf("%s\n", ok ? "ALL CHECKS PASS" : "CHECKS FAILED");
    return ok ? 0 : 1;
}
