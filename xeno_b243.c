/*
 * xeno_b243.c - XENO-B243: fixed-rate ternary format (5 trits/byte, 1.6 b/w)
 * with a SIMD-friendly layout and an AVX2 dot product.
 *
 * Why fixed-rate: the entropy codec (xeno_t3.c) is smaller but sequential; a
 * fixed-rate format decodes with pure SIMD. The existing FOULEK-243 packs 5
 * consecutive weights per byte, which interleaves the activation indices and
 * blocks vectorisation. Here a group is 32 bytes x 5 digits = 160 weights with
 * digit n covering weights [n*32, (n+1)*32) of the group - the TQ1_0 ordering -
 * so each digit plane multiplies a contiguous 32-float slice of the activation.
 *
 * Byte j of a group holds digit n of weight n*32 + j:  b = sum_n d_n * 3^n,
 * d_n in {0,1,2} = the ternary value + 1.
 *
 * Build: gcc -O3 -mavx2 -mfma -Wall -Wextra -Werror -std=c99 xeno_b243.c -o xeno_b243 -lm
 *   ./xeno_b243            self-test
 *   ./xeno_b243 bench      dot throughput
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define B243_GROUP 160u /* weights per 32-byte group */

size_t xeno_b243_pack(const uint8_t *trits, size_t n, uint8_t *out) {
    size_t o = 0;
    for (size_t g = 0; g < n; g += B243_GROUP) {
        uint8_t bytes[32] = {0};
        for (uint32_t n_digit = 0; n_digit < 5; n_digit++) {
            uint32_t p3 = 1;
            for (uint32_t k = 0; k < n_digit; k++) p3 *= 3;
            for (uint32_t j = 0; j < 32; j++)
                bytes[j] = (uint8_t)(bytes[j] + trits[g + n_digit * 32 + j] * p3);
        }
        memcpy(out + o, bytes, 32);
        o += 32;
    }
    return o;
}

void xeno_b243_unpack(const uint8_t *in, size_t n, uint8_t *trits) {
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const uint8_t *bytes = in + (g / B243_GROUP) * 32;
        for (uint32_t j = 0; j < 32; j++) {
            uint32_t b = bytes[j];
            for (uint32_t n_digit = 0; n_digit < 5; n_digit++) {
                trits[g + n_digit * 32 + j] = (uint8_t)(b % 3);
                b /= 3;
            }
        }
    }
}

/* scalar reference dot: val = trit - 1 */
float xeno_b243_dot(const uint8_t *in, const float *act, size_t n) {
    uint8_t trits[B243_GROUP];
    float acc = 0;
    for (size_t g = 0; g < n; g += B243_GROUP) {
        xeno_b243_unpack(in + (g / B243_GROUP) * 32, B243_GROUP, trits);
        for (uint32_t i = 0; i < B243_GROUP; i++) acc += ((float)trits[i] - 1.0f) * act[g + i];
    }
    return acc;
}

/* exact base-3 digit extraction in 16-bit lanes: val = (b / 3^n) % 3 - 1.
 * The division magics are exhaustive over b < 243 (verified in the self-test). */
static inline __m256i b243_val(__m256i b, uint32_t n) {
    static const uint16_t mul[5] = {1, 171, 57, 19, 203};
    static const uint16_t sh[5] = {0, 9, 9, 9, 14};
    const __m256i three = _mm256_set1_epi16(3);
    __m256i t = _mm256_mullo_epi16(b, _mm256_set1_epi16((short)mul[n]));
    t = _mm256_srli_epi16(t, sh[n]);
    __m256i q = _mm256_srli_epi16(_mm256_mullo_epi16(t, _mm256_set1_epi16(171)), 9); /* t/3 */
    return _mm256_sub_epi16(_mm256_sub_epi16(t, _mm256_mullo_epi16(q, three)),
                           _mm256_set1_epi16(1));
}

/* AVX2 dot: per group, 5 digit planes, each a contiguous 32-float act slice */
float xeno_b243_dot_avx2(const uint8_t *in, const float *act, size_t n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const __m256i b = _mm256_loadu_si256((const __m256i *)(in + (g / B243_GROUP) * 32));
        const __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b));
        const __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b, 1));
        for (uint32_t nd = 0; nd < 5; nd++) {
            const float *a = act + g + nd * 32;
            const __m256i vl = b243_val(lo, nd), vh = b243_val(hi, nd);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vl))), _mm256_loadu_ps(a + 0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(vl, 1))), _mm256_loadu_ps(a + 8), acc1);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vh))), _mm256_loadu_ps(a + 16), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(vh, 1))), _mm256_loadu_ps(a + 24), acc1);
        }
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
#else
    return xeno_b243_dot(in, act, n);
#endif
}

/* ------------------------------- self-test ------------------------------- */

static uint32_t rng = 12345u;
static uint32_t next_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

static int selftest(void) {
    const size_t n = B243_GROUP * 4096; /* 655,360 weights */
    uint8_t *t = malloc(n), *rt = malloc(n);
    uint8_t *pk = malloc(n / 5 + 32);
    float *act = malloc(n * sizeof(float));
    int fails = 0;
    /* exhaustive: the division magics are exact for every packed byte */
    {
        static const uint16_t mul[5] = {1, 171, 57, 19, 203};
        static const uint16_t sh[5] = {0, 9, 9, 9, 14};
        int bad = 0;
        for (uint32_t b = 0; b < 243; b++) {
            uint32_t p3 = 1;
            for (uint32_t nd = 0; nd < 5; nd++) {
                uint32_t t = ((uint32_t)(b * mul[nd])) >> sh[nd];
                uint32_t q = (t * 171) >> 9;
                if ((int)(t - q * 3) != (int)((b / p3) % 3)) bad++;
                p3 *= 3;
            }
        }
        printf("magics exhaustive over 243 bytes x 5 digits: %s\n", bad ? "FAIL" : "exact");
        if (bad) fails++;
    }
    for (size_t i = 0; i < n; i++) {
        t[i] = (uint8_t)(next_u32() % 3);
        act[i] = (float)((int)(next_u32() % 2001) - 1000) / 1000.0f;
    }
    size_t len = xeno_b243_pack(t, n, pk);
    if (len != n / 5) { printf("FAIL size %zu != %zu\n", len, n / 5); fails++; }
    xeno_b243_unpack(pk, n, rt);
    if (memcmp(t, rt, n) != 0) { printf("FAIL roundtrip\n"); fails++; }
    float ref = xeno_b243_dot(pk, act, n);
    float avx = xeno_b243_dot_avx2(pk, act, n);
    double rel = fabs((double)avx - ref) / (fabs(ref) + 1e-30);
    printf("dot scalar %.6f | avx2 %.6f | rel %.3e %s\n", ref, avx, rel, rel < 1e-5 ? "OK" : "FAIL");
    if (!(rel < 1e-5)) fails++;
    /* dense reference from the raw trits, to prove the dot is the real product */
    double dense = 0;
    for (size_t i = 0; i < n; i++) dense += ((double)t[i] - 1.0) * act[i];
    printf("dense %.6f | b243 %.6f | rel %.3e\n", dense, avx, fabs(dense - avx) / fabs(dense));
    printf(fails ? "SELF-TEST FAILED (%d)\n" : "SELF-TEST PASS\n", fails);
    free(t); free(rt); free(pk); free(act);
    return fails ? 1 : 0;
}

/* --------------------------------- bench --------------------------------- */

static double now_cpu(void) { return (double)clock() / CLOCKS_PER_SEC; }

static int bench(void) {
    const size_t n = 256u << 20; /* 256M weights */
    uint8_t *t = malloc(n), *pk = malloc(n / 5 + 32);
    float *act = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        uint32_t u = next_u32() % 1000;
        t[i] = (uint8_t)(u < 289 ? 0 : u < 711 ? 1 : 2);
        act[i] = (float)((int)(next_u32() % 2001) - 1000) / 1000.0f;
    }
    size_t len = xeno_b243_pack(t, n, pk);
    double best_s = 1e9, best_a = 1e9;
    float rs = 0, ra = 0;
    for (int r = 0; r < 3; r++) {
        double t0 = now_cpu();
        rs = xeno_b243_dot(pk, act, n);
        double ts = now_cpu() - t0;
        if (ts < best_s) best_s = ts;
        t0 = now_cpu();
        ra = xeno_b243_dot_avx2(pk, act, n);
        double ta = now_cpu() - t0;
        if (ta < best_a) best_a = ta;
    }
    printf("bench n=%zuM weights, B243 %.4f b/w (%zu B), min of 3:\n", n >> 20, (double)len * 8 / (double)n, len);
    printf("  dot scalar  %6.3f s  %7.1f Mw/s\n", best_s, n / best_s / 1e6);
    printf("  dot avx2    %6.3f s  %7.1f Mw/s  (%.2fx scalar)  results %.4f / %.4f\n",
           best_a, n / best_a / 1e6, best_s / best_a, rs, ra);
    free(t); free(pk); free(act);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 1) return selftest();
    if (argc == 2 && strcmp(argv[1], "bench") == 0) return bench();
    fprintf(stderr, "usage: %s [bench]\n", argv[0]);
    return 2;
}
