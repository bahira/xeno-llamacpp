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

/* AVX2 dot of 2 rows against the same activation: the 160-float act slice is
 * loaded once for both rows instead of twice - the act traffic is what a
 * single-row dot pays most. Exactness: each row's result equals its own dot
 * up to FMA summation order (asserted against the scalar reference). */
void xeno_b243_gemv2(const uint8_t *in, const float *act, size_t n, float out[2]) {
#if defined(__AVX2__)
    const size_t stride = n / 5; /* one packed row */
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const size_t go = (g / B243_GROUP) * 32;
        const __m256i ra = _mm256_loadu_si256((const __m256i *)(in + go));
        const __m256i rb = _mm256_loadu_si256((const __m256i *)(in + stride + go));
        const __m256i alo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ra));
        const __m256i ahi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(ra, 1));
        const __m256i blo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rb));
        const __m256i bhi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rb, 1));
        for (uint32_t nd = 0; nd < 5; nd++) {
            const float *a = act + g + nd * 32;
            const __m256 v0 = _mm256_loadu_ps(a + 0), v1 = _mm256_loadu_ps(a + 8);
            const __m256 v2 = _mm256_loadu_ps(a + 16), v3 = _mm256_loadu_ps(a + 24);
            __m256i d;
#define B243_FMA2(acc0, acc1, dv) do { \
            d = (dv); \
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d))), v0, acc0); \
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d, 1))), v1, acc1); \
        } while (0)
#define B243_FMA2H(acc0, acc1, dv) do { \
            d = (dv); \
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d))), v2, acc0); \
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d, 1))), v3, acc1); \
        } while (0)
            B243_FMA2(a0, a1, b243_val(alo, nd));
            B243_FMA2H(a0, a1, b243_val(ahi, nd));
            B243_FMA2(b0, b1, b243_val(blo, nd));
            B243_FMA2H(b0, b1, b243_val(bhi, nd));
#undef B243_FMA2
#undef B243_FMA2H
        }
    }
    a0 = _mm256_add_ps(a0, a1);
    b0 = _mm256_add_ps(b0, b1);
    __m128 sa = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    sa = _mm_add_ps(sa, _mm_movehl_ps(sa, sa));
    sa = _mm_add_ss(sa, _mm_shuffle_ps(sa, sa, 1));
    __m128 sb = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
    sb = _mm_add_ps(sb, _mm_movehl_ps(sb, sb));
    sb = _mm_add_ss(sb, _mm_shuffle_ps(sb, sb, 1));
    out[0] = _mm_cvtss_f32(sa);
    out[1] = _mm_cvtss_f32(sb);
#else
    out[0] = xeno_b243_dot(in, act, n);
    out[1] = xeno_b243_dot(in + n / 5, act, n);
#endif
}

/* AVX2 dot of 4 rows against the same activation (the real GEMV shape). */
void xeno_b243_gemv4(const uint8_t *in, const float *act, size_t n, float out[4]) {
#if defined(__AVX2__)
    const size_t stride = n / 5;
    __m256 acc[8];
    for (int r = 0; r < 8; r++) acc[r] = _mm256_setzero_ps();
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const size_t go = (g / B243_GROUP) * 32;
        __m256i b16[8]; /* row r: bytes [0..15] and [16..31], widened to 16-bit */
        for (int r = 0; r < 4; r++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + go));
            b16[2 * r] = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v));
            b16[2 * r + 1] = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1));
        }
        for (uint32_t nd = 0; nd < 5; nd++) {
            const float *a = act + g + nd * 32;
            const __m256 v0 = _mm256_loadu_ps(a + 0), v1 = _mm256_loadu_ps(a + 8);
            const __m256 v2 = _mm256_loadu_ps(a + 16), v3 = _mm256_loadu_ps(a + 24);
            for (int r = 0; r < 4; r++) {
                __m256i d = b243_val(b16[2 * r], nd);
                acc[2 * r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d))), v0, acc[2 * r]);
                acc[2 * r + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d, 1))), v1, acc[2 * r + 1]);
                d = b243_val(b16[2 * r + 1], nd);
                acc[2 * r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d))), v2, acc[2 * r]);
                acc[2 * r + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d, 1))), v3, acc[2 * r + 1]);
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        __m256 s = _mm256_add_ps(acc[2 * r], acc[2 * r + 1]);
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        out[r] = _mm_cvtss_f32(h);
    }
#else
    for (int r = 0; r < 4; r++) out[r] = xeno_b243_dot(in + (size_t)r * (n / 5), act, n);
#endif
}

/* --- int8 activation path: q8 per 32-plane, exact integer products --- */

/* Quantize an activation to int8 per 256-block (the q8_K convention):
 * q = round(x / d), d = max|x|/127. Requires n % 256 == 0. */
void xeno_b243_quant_act(const float *act, size_t n, int8_t *q8, float *d8) {
    for (size_t g = 0; g < n; g += 256) {
        float mx = 0;
        for (size_t i = 0; i < 256; i++) { float a = fabsf(act[g + i]); if (a > mx) mx = a; }
        float d = mx / 127.0f;
        d8[g / 256] = d;
        for (size_t i = 0; i < 256; i++)
            q8[g + i] = (int8_t)(d > 0 ? lrintf(act[g + i] / d) : 0);
    }
}

/* Reference: per plane, d8[plane] * sum(val_i * q_i), val = digit - 1, in int64. */
float xeno_b243_dotq8(const uint8_t *in, const int8_t *q8, const float *d8, size_t n) {
    uint8_t trits[B243_GROUP];
    float acc = 0;
    for (size_t g = 0; g < n; g += B243_GROUP) {
        xeno_b243_unpack(in + (g / B243_GROUP) * 32, B243_GROUP, trits);
        for (uint32_t p = 0; p < 5; p++) {
            int64_t s = 0;
            for (uint32_t i = 0; i < 32; i++) s += ((int)trits[p * 32 + i] - 1) * (int)q8[g + p * 32 + i];
            acc += (float)s * d8[(g / 32 + p) / 8];
        }
    }
    return acc;
}

/* AVX2: digits in 16-bit lanes x q8 widened to 16-bit, madd to int32; one
 * horizontal reduction per 256-weight scale block (8 planes never straddle). */
float xeno_b243_dotq8_avx2(const uint8_t *in, const int8_t *q8, const float *d8, size_t n) {
#if defined(__AVX2__)
    __m256i acci = _mm256_setzero_si256();
    float accf = 0.0f;
    uint32_t plane = 0;
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const __m256i b = _mm256_loadu_si256((const __m256i *)(in + (g / B243_GROUP) * 32));
        const __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b));
        const __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(b, 1));
        for (uint32_t nd = 0; nd < 5; nd++, plane++) {
            if (plane % 8 == 0) { /* flush the finished scale block */
                __m128i h = _mm_add_epi32(_mm256_castsi256_si128(acci), _mm256_extracti128_si256(acci, 1));
                h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(1, 0, 3, 2)));
                h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(2, 3, 0, 1)));
                if (plane) accf += (float)_mm_cvtsi128_si32(h) * d8[plane / 8 - 1];
                acci = _mm256_setzero_si256();
            }
            const __m256i qv = _mm256_loadu_si256((const __m256i *)(q8 + g + nd * 32));
            const __m256i ql = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv));
            const __m256i qh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 1));
            acci = _mm256_add_epi32(acci, _mm256_madd_epi16(b243_val(lo, nd), ql));
            acci = _mm256_add_epi32(acci, _mm256_madd_epi16(b243_val(hi, nd), qh));
        }
    }
    { /* final partial block */
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(acci), _mm256_extracti128_si256(acci, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(1, 0, 3, 2)));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(2, 3, 0, 1)));
        if (plane) accf += (float)_mm_cvtsi128_si32(h) * d8[(plane - 1) / 8]; /* the never-flushed tail */
    }
    return accf;
#else
    return xeno_b243_dotq8(in, q8, d8, n);
#endif
}

static inline int32_t b243_hsum_i32(__m256i v) {
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(1, 0, 3, 2)));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(h);
}

/* int8 activation path, 2 rows sharing the act q8 loads - the best of both. */
void xeno_b243_gemv2q8(const uint8_t *in, const int8_t *q8, const float *d8, size_t n, float out[2]) {
#if defined(__AVX2__)
    const size_t stride = n / 5;
    __m256i acca = _mm256_setzero_si256(), accb = _mm256_setzero_si256();
    float fa = 0, fb = 0;
    uint32_t plane = 0;
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const size_t go = (g / B243_GROUP) * 32;
        const __m256i ra = _mm256_loadu_si256((const __m256i *)(in + go));
        const __m256i rb = _mm256_loadu_si256((const __m256i *)(in + stride + go));
        const __m256i alo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ra));
        const __m256i ahi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(ra, 1));
        const __m256i blo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rb));
        const __m256i bhi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rb, 1));
        for (uint32_t nd = 0; nd < 5; nd++, plane++) {
            if (plane % 8 == 0) { /* flush the finished 256-weight scale block */
                if (plane) {
                    fa += (float)b243_hsum_i32(acca) * d8[plane / 8 - 1];
                    fb += (float)b243_hsum_i32(accb) * d8[plane / 8 - 1];
                }
                acca = _mm256_setzero_si256();
                accb = _mm256_setzero_si256();
            }
            const __m256i qv = _mm256_loadu_si256((const __m256i *)(q8 + g + nd * 32));
            const __m256i ql = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv));
            const __m256i qh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 1));
            acca = _mm256_add_epi32(acca, _mm256_madd_epi16(b243_val(alo, nd), ql));
            acca = _mm256_add_epi32(acca, _mm256_madd_epi16(b243_val(ahi, nd), qh));
            accb = _mm256_add_epi32(accb, _mm256_madd_epi16(b243_val(blo, nd), ql));
            accb = _mm256_add_epi32(accb, _mm256_madd_epi16(b243_val(bhi, nd), qh));
        }
    }
    if (plane) { /* the never-flushed tail */
        fa += (float)b243_hsum_i32(acca) * d8[(plane - 1) / 8];
        fb += (float)b243_hsum_i32(accb) * d8[(plane - 1) / 8];
    }
    out[0] = fa;
    out[1] = fb;
#else
    out[0] = xeno_b243_dotq8(in, q8, d8, n);
    out[1] = xeno_b243_dotq8(in + n / 5, q8, d8, n);
#endif
}

/* ------------------------------- self-test ------------------------------- */

#ifndef XENO_B243_NO_MAIN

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
    /* int8 activation path: quantize once, both paths must agree */
    {
        int8_t *q8 = malloc(n);
        float *d8 = malloc((n / 32) * sizeof(float));
        xeno_b243_quant_act(act, n, q8, d8);
        float rq = xeno_b243_dotq8(pk, q8, d8, n);
        float aq = xeno_b243_dotq8_avx2(pk, q8, d8, n);
        double relq = fabs((double)aq - rq) / (fabs(rq) + 1e-30);
        printf("dotq8 ref %.6f | avx2 %.6f | rel %.3e %s\n", rq, aq, relq, relq < 1e-5 ? "OK" : "FAIL");
        if (!(relq < 1e-5)) fails++;
        uint8_t *pk2r = malloc(2 * n / 5 + 64);
        memcpy(pk2r, pk, n / 5);
        memcpy(pk2r + n / 5, pk, n / 5);
        float g2[2];
        xeno_b243_gemv2q8(pk2r, q8, d8, n, g2);
        double g0 = fabs((double)g2[0] - rq) / (fabs(rq) + 1e-30);
        double g1 = fabs((double)g2[1] - rq) / (fabs(rq) + 1e-30);
        printf("gemv2q8 %.6f / %.6f | rel %.3e / %.3e %s\n", g2[0], g2[1], g0, g1,
               (g0 < 1e-5 && g1 < 1e-5) ? "OK" : "FAIL");
        if (!(g0 < 1e-5 && g1 < 1e-5)) fails++;
        free(pk2r);
        free(q8); free(d8);
    }
    {
        uint8_t *pkm = malloc(4 * n / 5 + 64);
        for (int r = 0; r < 4; r++) memcpy(pkm + (size_t)r * n / 5, pk, n / 5); /* the same row 4x */
        float o2[2], o4[4];
        xeno_b243_gemv2(pkm, act, n, o2);
        xeno_b243_gemv4(pkm, act, n, o4);
        double worst = 0;
        for (int r = 0; r < 2; r++) {
            double q = fabs((double)o2[r] - ref) / (fabs(ref) + 1e-30);
            if (q > worst) worst = q;
        }
        for (int r = 0; r < 4; r++) {
            double q = fabs((double)o4[r] - ref) / (fabs(ref) + 1e-30);
            if (q > worst) worst = q;
        }
        printf("gemv2/gemv4 worst rel %.3e %s\n", worst, worst < 1e-5 ? "OK" : "FAIL");
        if (!(worst < 1e-5)) fails++;
        free(pkm);
    }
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
    uint8_t *pk2 = malloc(4 * n / 5 + 64);
    for (int r = 0; r < 4; r++) memcpy(pk2 + (size_t)r * n / 5, pk, n / 5);
    double best_s = 1e9, best_a = 1e9, best_g = 1e9, best_g4 = 1e9, best_q = 1e9, best_q2 = 1e9;
    float rs = 0, ra = 0, ro[2] = {0, 0}, ro4[4] = {0, 0, 0, 0}, rq = 0, rq2[2] = {0, 0};
    int8_t *q8 = malloc(n);
    float *d8 = malloc((n / 256) * sizeof(float));
    xeno_b243_quant_act(act, n, q8, d8);
    for (int r = 0; r < 3; r++) {
        double t0 = now_cpu();
        rs = xeno_b243_dot(pk, act, n);
        double ts = now_cpu() - t0;
        if (ts < best_s) best_s = ts;
        t0 = now_cpu();
        ra = xeno_b243_dot_avx2(pk, act, n);
        double ta = now_cpu() - t0;
        if (ta < best_a) best_a = ta;
        t0 = now_cpu();
        xeno_b243_gemv2(pk2, act, n, ro);
        double tg = now_cpu() - t0;
        if (tg < best_g) best_g = tg;
        t0 = now_cpu();
        xeno_b243_gemv4(pk2, act, n, ro4);
        double tg4 = now_cpu() - t0;
        if (tg4 < best_g4) best_g4 = tg4;
        t0 = now_cpu();
        rq = xeno_b243_dotq8_avx2(pk, q8, d8, n);
        double tq = now_cpu() - t0;
        if (tq < best_q) best_q = tq;
        t0 = now_cpu();
        xeno_b243_gemv2q8(pk2, q8, d8, n, rq2);
        double tq2 = now_cpu() - t0;
        if (tq2 < best_q2) best_q2 = tq2;
    }
    printf("bench n=%zuM weights, B243 %.4f b/w (%zu B), min of 3:\n", n >> 20, (double)len * 8 / (double)n, len);
    printf("  dot scalar  %6.3f s  %7.1f Mw/s\n", best_s, n / best_s / 1e6);
    printf("  dot avx2    %6.3f s  %7.1f Mw/s  (%.2fx scalar)  results %.4f / %.4f\n",
           best_a, n / best_a / 1e6, best_s / best_a, rs, ra);
    printf("  gemv2 avx2  %6.3f s  %7.1f Mw/s  (%.2fx the 1-row dot, 2 rows share the act loads)  results %.4f / %.4f\n",
           best_g, 2.0 * n / best_g / 1e6, best_a / (best_g / 2), ro[0], ro[1]);
    printf("  gemv4 avx2  %6.3f s  %7.1f Mw/s  (%.2fx the 1-row dot, 4 rows share the act loads)  results %.4f / %.4f\n",
           best_g4, 4.0 * n / best_g4 / 1e6, best_a / (best_g4 / 4), ro4[0], ro4[3]);
    printf("  dotq8 avx2  %6.3f s  %7.1f Mw/s  (%.2fx the f32 dot)  result %.4f\n",
           best_q, n / best_q / 1e6, best_a / best_q, rq);
    printf("  gemv2q8     %6.3f s  %7.1f Mw/s  (%.2fx the f32 dot, int8 + 2 rows)  results %.4f / %.4f\n",
           best_q2, 2.0 * n / best_q2 / 1e6, best_a / (best_q2 / 2), rq2[0], rq2[1]);
    free(q8); free(d8);
    free(pk2);
    free(t); free(pk); free(act);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 1) return selftest();
    if (argc == 2 && strcmp(argv[1], "bench") == 0) return bench();
    fprintf(stderr, "usage: %s [bench]\n", argv[0]);
    return 2;
}
#endif /* XENO_B243_NO_MAIN */
