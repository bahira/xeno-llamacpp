/*
 * xeno_b243.c - XENO-B243: fixed-rate ternary format (5 trits/byte, 1.6 b/w)
 * with a SIMD-friendly layout and AVX2 dot products.
 *
 * Why fixed-rate: the entropy codec (xeno_t3.c) is smaller but sequential; a
 * fixed-rate format decodes with pure SIMD. A group is 32 bytes x 5 digits =
 * 160 weights, digit n covering weights [n*32, (n+1)*32) of the group (the
 * TQ1_0 ordering), so each digit plane multiplies a contiguous 32-wide slice
 * of the activation.
 *
 * Byte encoding (v2): the byte is the base-3 value t = sum_n d_n * 3^(4-n)
 * (d_n in {0,1,2} = ternary value + 1, d_0 most significant) rescaled to 8 bits:
 *
 *     b = ceil(256 * t / 243)
 *
 * and the digits come back by repeated multiply-by-3 in 8-bit lanes:
 *
 *     q_0 = b,   q_{n+1} = 3*q_n mod 256,   d_n = (3*q_n) >> 8.
 *
 * Why this encoding: the rescaled byte is what makes the all-8-bit SIMD
 * extraction exact (mask/shift/avg, no 16-bit widening) - the same invariant
 * the native TQ1_0 AVX2 kernel relies on. The v1 encoding (b = sum d_n 3^n,
 * exact base-3) needed 16-bit lanes and division magics: exact too, but ~1.7x
 * the ops per weight. The encoder's ceiling division is what makes the decode
 * exact for every canonical byte; the self-test checks all 243 values.
 *
 * Build: gcc -O3 -mavx2 -mfma -Wall -Wextra -Werror -std=c99 xeno_b243.c -o xeno_b243 -lm
 *   ./xeno_b243            self-test
 *   ./xeno_b243 bench      dot throughput
 *
 * B2 (added for M2 of GOAL 2026-12-20): the same trits, 2 bits each, 4 per byte,
 * 4 planes per 32-byte chunk, no padding. Bigger than B243 (2.0 vs 1.6 b/w) but
 * the digit extraction is one shift plus a mask instead of a mul3 chain. Layout
 * and kernels below the AVX-512 block; B243 is untouched.
 */
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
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
        for (uint32_t j = 0; j < 32; j++) {
            uint32_t t = 0;
            for (uint32_t nd = 0; nd < 5; nd++) t = t * 3u + trits[g + nd * 32 + j];
            out[o + j] = (uint8_t)((t * 256u + 242u) / 243u); /* ceiling division */
        }
        o += 32;
    }
    return o;
}

void xeno_b243_unpack(const uint8_t *in, size_t n, uint8_t *trits) {
    for (size_t g = 0; g < n; g += B243_GROUP) {
        const uint8_t *bytes = in + (g / B243_GROUP) * 32;
        for (uint32_t j = 0; j < 32; j++) {
            uint32_t q = bytes[j];
            for (uint32_t nd = 0; nd < 5; nd++) {
                trits[g + nd * 32 + j] = (uint8_t)((q * 3u) >> 8);
                q = (q * 3u) & 255u;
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

/* --- 8-bit digit extraction (the TQ1_0 invariant) --- */

#if defined(__AVX2__)
static inline __m256i b243_mul3(__m256i x) {
    return _mm256_add_epi8(x, _mm256_add_epi8(x, x));
}
/* digit n of every packed byte as a 0..2 field: field = (3*q) >> 8 */
static inline __m256i b243_field(__m256i qx) {
    qx = _mm256_subs_epu8(qx, _mm256_set1_epi8(1));
    qx = _mm256_avg_epu8(qx, _mm256_avg_epu8(qx, _mm256_setzero_si256()));
    return _mm256_and_si256(_mm256_srli_epi16(qx, 6), _mm256_set1_epi8(3));
}
static inline __m256i b243_val16(__m256i qx) { /* field -> i16 in {-1,0,1} */
    return _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(b243_field(qx))),
                           _mm256_set1_epi16(1));
}
static inline __m256i b243_val16h(__m256i qx) {
    return _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(b243_field(qx), 1)),
                           _mm256_set1_epi16(1));
}
static inline int32_t b243_hsum_i32(__m256i v) {
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(1, 0, 3, 2)));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(h);
}
#endif

/* AVX2 dot: per plane, 32-wide act slice, digits from 8-bit lanes */
float xeno_b243_dot_avx2(const uint8_t *in, const float *act, size_t n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i x = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0) x = _mm256_loadu_si256((const __m256i *)(in + (p / 5u) * 32u));
        const float *a = act + p * 32u;
        const __m256i vl = b243_val16(x), vh = b243_val16h(x);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vl))), _mm256_loadu_ps(a + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(vl, 1))), _mm256_loadu_ps(a + 8), acc1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vh))), _mm256_loadu_ps(a + 16), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(vh, 1))), _mm256_loadu_ps(a + 24), acc1);
        if (p % 5u != 4u) x = b243_mul3(x);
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

/* AVX2 dot of 2 rows against the same activation: the act slices are loaded
 * once for both rows. Exactness: each row equals its own dot up to FMA order. */
void xeno_b243_gemv2(const uint8_t *in, const float *act, size_t n, float out[2]) {
#if defined(__AVX2__)
    const size_t stride = n / 5; /* one packed row */
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i xa = _mm256_setzero_si256(), xb = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0) {
            xa = _mm256_loadu_si256((const __m256i *)(in + (p / 5u) * 32u));
            xb = _mm256_loadu_si256((const __m256i *)(in + stride + (p / 5u) * 32u));
        }
        const float *a = act + p * 32u;
        const __m256 v0 = _mm256_loadu_ps(a + 0), v1 = _mm256_loadu_ps(a + 8);
        const __m256 v2 = _mm256_loadu_ps(a + 16), v3 = _mm256_loadu_ps(a + 24);
#define B243_FMA2(acc0, acc1, dv) do { \
            const __m256i d_ = (dv); \
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d_))), v0, acc0); \
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d_, 1))), v1, acc1); \
        } while (0)
#define B243_FMA2H(acc0, acc1, dv) do { \
            const __m256i d_ = (dv); \
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(d_))), v2, acc0); \
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(d_, 1))), v3, acc1); \
        } while (0)
        B243_FMA2(a0, a1, b243_val16(xa));
        B243_FMA2H(a0, a1, b243_val16h(xa));
        B243_FMA2(b0, b1, b243_val16(xb));
        B243_FMA2H(b0, b1, b243_val16h(xb));
#undef B243_FMA2
#undef B243_FMA2H
        if (p % 5u != 4u) { xa = b243_mul3(xa); xb = b243_mul3(xb); }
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
    __m256 acc0[4], acc1[4];
    for (int r = 0; r < 4; r++) { acc0[r] = _mm256_setzero_ps(); acc1[r] = _mm256_setzero_ps(); }
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i x[4];
    for (int r = 0; r < 4; r++) x[r] = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0)
            for (int r = 0; r < 4; r++)
                x[r] = _mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + (p / 5u) * 32u));
        const float *a = act + p * 32u;
        const __m256 v0 = _mm256_loadu_ps(a + 0), v1 = _mm256_loadu_ps(a + 8);
        const __m256 v2 = _mm256_loadu_ps(a + 16), v3 = _mm256_loadu_ps(a + 24);
        for (int r = 0; r < 4; r++) {
            const __m256i vl = b243_val16(x[r]), vh = b243_val16h(x[r]);
            acc0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vl))), v0, acc0[r]);
            acc1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(vl, 1))), v1, acc1[r]);
            acc0[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vh))), v2, acc0[r]);
            acc1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(vh, 1))), v3, acc1[r]);
            if (p % 5u != 4u) x[r] = b243_mul3(x[r]);
        }
    }
    for (int r = 0; r < 4; r++) {
        __m256 s = _mm256_add_ps(acc0[r], acc1[r]);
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

/* Per-256-block sums of q8: the correction that removes the field's +1 offset. */
void xeno_b243_block_sums(const int8_t *q8, size_t n, int32_t *bs) {
    for (size_t g = 0; g < n; g += 256) {
        int32_t s = 0;
        for (size_t i = 0; i < 256; i++) s += q8[g + i];
        bs[g / 256] = s;
    }
}

/* Reference: per plane, d8[plane] * sum(val_i * q_i), val = digit - 1, in int64. */
float xeno_b243_dotq8(const uint8_t *in, const int8_t *q8, const float *d8, size_t n) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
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

/* AVX-VNNI (vpdpbusd) accumulates u8*s8 exactly into int32 - no int16 saturation
 * and no madd widening. The block-sum correction is unchanged; the AVX2 path is
 * bit-identical by the 7/8-bit invariant the self-test checks. */
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define B243_ACC_ADD(acc, xf, qy) _mm256_dpbusd_epi32((acc), (xf), (qy))
#define B243_ACC_HSUM(acc)       b243_hsum_i32(acc)
#define B243_ONE16_DECL()        /* none needed */
#else
#define B243_ACC_ADD(acc, xf, qy) _mm256_add_epi16((acc), _mm256_maddubs_epi16((xf), (qy)))
#define B243_ACC_HSUM(acc)       b243_hsum_i32(_mm256_madd_epi16((acc), one16))
#define B243_ONE16_DECL()        const __m256i one16 = _mm256_set1_epi16(1)
#endif

/* Scalar wsc-aware reference for non-AVX2 targets: matches the AVX2 path's
 * per-256-element block weight scale multiplication (wsc[blk]). */
#if !defined(__AVX2__)
static float xeno_b243_dotq8_wsc_scalar(const uint8_t *in, const int8_t *q8,
                                        const float *d8, const float *wsc, size_t n) {
    uint8_t trits[B243_GROUP];
    float acc = 0.0f;
    for (size_t g = 0; g < n; g += B243_GROUP) {
        xeno_b243_unpack(in + (g / B243_GROUP) * 32, B243_GROUP, trits);
        for (uint32_t p = 0; p < 5; p++) {
            const size_t blk = (g / 32u + p) / 8u;
            int64_t s = 0;
            for (uint32_t i = 0; i < 32; i++)
                s += ((int)trits[p * 32 + i] - 1) * (int)q8[g + p * 32 + i];
            acc += (float)s * d8[blk] * (wsc ? wsc[blk] : 1.0f);
        }
    }
    return acc;
}
#endif

/* AVX2 int8 dot, one row: maddubs on the 8-bit digit fields; the field's +1
 * offset is removed per 256-block with the block sums of q8 (bs). */
float xeno_b243_dotq8_avx2(const uint8_t *in, const int8_t *q8, const float *d8,
                          const int32_t *bs, const float *wsc, size_t n) {
#if defined(__AVX2__)
    B243_ONE16_DECL();
    __m256i acc = _mm256_setzero_si256();
    float accf = 0;
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i x = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0) x = _mm256_loadu_si256((const __m256i *)(in + (p / 5u) * 32u));
        if (p && p % 8u == 0) { /* flush the finished scale block */
            const uint32_t blk = p / 8u - 1u;
            accf += (float)(B243_ACC_HSUM(acc) - bs[blk]) * d8[blk] *
                    (wsc ? wsc[blk] : 1.0f);
            acc = _mm256_setzero_si256();
        }
        const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + p * 32u));
        acc = B243_ACC_ADD(acc, b243_field(x), qy);
        if (p % 5u != 4u) x = b243_mul3(x);
    }
    { /* the never-flushed tail */
        const uint32_t blk = (nplanes - 1u) / 8u;
        accf += (float)(B243_ACC_HSUM(acc) - bs[blk]) * d8[blk] *
                (wsc ? wsc[blk] : 1.0f);
    }
    return accf;
#else
    (void)bs;
    return xeno_b243_dotq8_wsc_scalar(in, q8, d8, wsc, n);
#endif
}

/* int8 activation path, 2 rows sharing the act q8 loads. */
void xeno_b243_gemv2q8(const uint8_t *in, size_t stride, const int8_t *q8, const float *d8,
                      const int32_t *bs, const float *wsc, size_t n, float out[2]) {
#if defined(__AVX2__)
    B243_ONE16_DECL();
    const size_t nblk = n / 256u;
    __m256i acca = _mm256_setzero_si256(), accb = _mm256_setzero_si256();
    float fa = 0, fb = 0;
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i xa = _mm256_setzero_si256(), xb = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0) {
            xa = _mm256_loadu_si256((const __m256i *)(in + (p / 5u) * 32u));
            xb = _mm256_loadu_si256((const __m256i *)(in + stride + (p / 5u) * 32u));
        }
        if (p && p % 8u == 0) { /* flush the finished 256-weight scale block */
            const uint32_t blk = p / 8u - 1u;
            fa += (float)(B243_ACC_HSUM(acca) - bs[blk]) * d8[blk] *
                  (wsc ? wsc[blk] : 1.0f);
            fb += (float)(B243_ACC_HSUM(accb) - bs[blk]) * d8[blk] *
                  (wsc ? wsc[nblk + blk] : 1.0f);
            acca = _mm256_setzero_si256();
            accb = _mm256_setzero_si256();
        }
        const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + p * 32u));
        acca = B243_ACC_ADD(acca, b243_field(xa), qy);
        accb = B243_ACC_ADD(accb, b243_field(xb), qy);
        if (p % 5u != 4u) { xa = b243_mul3(xa); xb = b243_mul3(xb); }
    }
    { /* the never-flushed tail */
        const uint32_t blk = (nplanes - 1u) / 8u;
        fa += (float)(B243_ACC_HSUM(acca) - bs[blk]) * d8[blk] *
              (wsc ? wsc[blk] : 1.0f);
        fb += (float)(B243_ACC_HSUM(accb) - bs[blk]) * d8[blk] *
              (wsc ? wsc[nblk + blk] : 1.0f);
    }
    out[0] = fa;
    out[1] = fb;
#else
    (void)bs;
    const size_t nblk = n / 256u;
    out[0] = xeno_b243_dotq8_wsc_scalar(in, q8, d8, wsc, n);
    out[1] = xeno_b243_dotq8_wsc_scalar(in + stride, q8, d8, wsc ? wsc + nblk : NULL, n);
#endif
}

/* int8 activation path, 4 rows sharing the act q8 loads - the hook's kernel. */
void xeno_b243_gemv4q8(const uint8_t *in, size_t stride, const int8_t *q8, const float *d8,
                      const int32_t *bs, const float *wsc, size_t n, float out[4]) {
#if defined(__AVX2__)
    B243_ONE16_DECL();
    const size_t nblk = n / 256u;
    __m256i acc[4];
    float f[4] = {0, 0, 0, 0};
    for (int r = 0; r < 4; r++) acc[r] = _mm256_setzero_si256();
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i x[4];
    for (int r = 0; r < 4; r++) x[r] = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0)
            for (int r = 0; r < 4; r++)
                x[r] = _mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + (p / 5u) * 32u));
        if (p && p % 8u == 0) {
            const uint32_t blk = p / 8u - 1u;
            for (int r = 0; r < 4; r++) {
                f[r] += (float)(B243_ACC_HSUM(acc[r]) - bs[blk]) * d8[blk] *
                        (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
                acc[r] = _mm256_setzero_si256();
            }
        }
        const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + p * 32u));
        for (int r = 0; r < 4; r++) {
            acc[r] = B243_ACC_ADD(acc[r], b243_field(x[r]), qy);
            if (p % 5u != 4u) x[r] = b243_mul3(x[r]);
        }
    }
    {
        const uint32_t blk = (nplanes - 1u) / 8u;
        for (int r = 0; r < 4; r++)
            f[r] += (float)(B243_ACC_HSUM(acc[r]) - bs[blk]) * d8[blk] *
                    (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
    }
    for (int r = 0; r < 4; r++) out[r] = f[r];
#else
    (void)bs;
    const size_t nblk = n / 256u;
    for (int r = 0; r < 4; r++)
        out[r] = xeno_b243_dotq8_wsc_scalar(in + (size_t)r * stride, q8, d8,
                                            wsc ? wsc + (size_t)r * nblk : NULL, n);
#endif
}

/* int8 activation path, 8 rows sharing the act q8 loads - the next doubling. */
void xeno_b243_gemv8q8(const uint8_t *in, size_t stride, const int8_t *q8, const float *d8,
                      const int32_t *bs, const float *wsc, size_t n, float out[8]) {
#if defined(__AVX2__)
    B243_ONE16_DECL();
    const size_t nblk = n / 256u;
    __m256i acc[8];
    float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < 8; r++) acc[r] = _mm256_setzero_si256();
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m256i x[8];
    for (int r = 0; r < 8; r++) x[r] = _mm256_setzero_si256();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0)
            for (int r = 0; r < 8; r++)
                x[r] = _mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + (p / 5u) * 32u));
        if (p && p % 8u == 0) {
            const uint32_t blk = p / 8u - 1u;
            for (int r = 0; r < 8; r++) {
                f[r] += (float)(B243_ACC_HSUM(acc[r]) - bs[blk]) * d8[blk] *
                        (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
                acc[r] = _mm256_setzero_si256();
            }
        }
        const __m256i qy = _mm256_loadu_si256((const __m256i *)(q8 + p * 32u));
        for (int r = 0; r < 8; r++) {
            acc[r] = B243_ACC_ADD(acc[r], b243_field(x[r]), qy);
            if (p % 5u != 4u) x[r] = b243_mul3(x[r]);
        }
    }
    {
        const uint32_t blk = (nplanes - 1u) / 8u;
        for (int r = 0; r < 8; r++)
            f[r] += (float)(B243_ACC_HSUM(acc[r]) - bs[blk]) * d8[blk] *
                    (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
    }
    for (int r = 0; r < 8; r++) out[r] = f[r];
#else
    (void)bs;
    const size_t nblk = n / 256u;
    for (int r = 0; r < 8; r++)
        out[r] = xeno_b243_dotq8_wsc_scalar(in + (size_t)r * stride, q8, d8,
                                            wsc ? wsc + (size_t)r * nblk : NULL, n);
#endif
}

/* --- AVX-512 path (Ice Lake VNNI): 64 lanes per maddubs, dpwssd accumulate --- */
#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline __m512i b243_field512(__m512i qx) {
    qx = _mm512_subs_epu8(qx, _mm512_set1_epi8(1));
    qx = _mm512_avg_epu8(qx, _mm512_avg_epu8(qx, _mm512_setzero_si512()));
    return _mm512_and_si512(_mm512_srli_epi16(qx, 6), _mm512_set1_epi8(3));
}
static inline __m512i b243_mul3_512(__m512i x) {
    return _mm512_add_epi8(x, _mm512_add_epi8(x, x));
}
static inline int32_t b243_hsum512i16(__m512i acc16) { /* 32 i16 -> one i32 sum */
    __m512i s32 = _mm512_madd_epi16(acc16, _mm512_set1_epi16(1));
    __m256i lo = _mm512_castsi512_si256(s32), hi = _mm512_extracti64x4_epi64(s32, 1);
    __m256i s = _mm256_add_epi32(lo, hi);
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(1, 0, 3, 2)));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(t);
}
void xeno_b243_gemv8q8_avx512(const uint8_t *in, size_t stride, const int8_t *q8, const float *d8,
                             const int32_t *bs, const float *wsc, size_t n, float out[8]) {
    const size_t nblk = n / 256u;
    const __m512i one16 = _mm512_set1_epi16(1);
    __m512i acc[8];
    float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < 8; r++) acc[r] = _mm512_setzero_si512();
    const uint32_t nplanes = (uint32_t)(n / 32u);
    __m512i x[8];
    for (int r = 0; r < 8; r++) x[r] = _mm512_setzero_si512();
    for (uint32_t p = 0; p < nplanes; p++) {
        if (p % 5u == 0)
            for (int r = 0; r < 8; r++)
                x[r] = _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + (p / 5u) * 32u)));
        if (p && p % 8u == 0) {
            const uint32_t blk = p / 8u - 1u;
            for (int r = 0; r < 8; r++) {
                f[r] += (float)(b243_hsum512i16(acc[r]) - bs[blk]) * d8[blk] *
                        (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
                acc[r] = _mm512_setzero_si512();
            }
        }
        const __m512i qy = _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i *)(q8 + p * 32u)));
        for (int r = 0; r < 8; r++) {
            acc[r] = _mm512_add_epi16(acc[r], _mm512_maddubs_epi16(b243_field512(x[r]), qy));
            if (p % 5u != 4u) x[r] = b243_mul3_512(x[r]);
        }
    }
    {
        const uint32_t blk = (nplanes - 1u) / 8u;
        for (int r = 0; r < 8; r++)
            f[r] += (float)(b243_hsum512i16(acc[r]) - bs[blk]) * d8[blk] *
                    (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
    }
    (void)one16;
    for (int r = 0; r < 8; r++) out[r] = f[r];
}
#endif
/* --- B2: 2 bits per trit, 4 trits per byte, no padding (0.25 B/w) ---------
 *
 * B243 reaches its digits through a 5-deep mul3 chain. B2 pays 25% more bytes
 * (2.0 b/w vs 1.6) for a shift-and-mask extraction: one 32-byte chunk holds 4
 * planes of 32 weights, plane j in bits 2j..2j+1 of every byte, byte i of the
 * chunk covering weight 128*c + 32*j + i. A 256-weight scale block is exactly
 * 2 chunks, so the flush structure and the block-sum correction are B243's.
 * A chunk has no padding: a row is exactly n/4 bytes (n % 128 == 0).
 * The kernels additionally require n % 256 == 0 (a whole number of blocks).
 */

size_t xeno_b2_pack(const uint8_t *trits, size_t n, uint8_t *out) {
    for (size_t c = 0; c < n; c += 128) {
        for (uint32_t i = 0; i < 32; i++) {
            uint8_t b = 0;
            for (uint32_t j = 0; j < 4; j++)
                b |= (uint8_t)((trits[c + j * 32 + i] & 3u) << (2 * j));
            out[c / 4 + i] = b;
        }
    }
    return n / 4;
}

void xeno_b2_unpack(const uint8_t *in, size_t n, uint8_t *trits) {
    for (size_t c = 0; c < n; c += 128)
        for (uint32_t i = 0; i < 32; i++) {
            const uint8_t b = in[c / 4 + i];
            for (uint32_t j = 0; j < 4; j++) trits[c + j * 32 + i] = (uint8_t)((b >> (2 * j)) & 3u);
        }
}

/* Scalar reference with xeno_b243_dotq8's summation order: per 32-wide plane,
 * the exact integer sum times that plane's block scale. It removes the field's
 * +1 offset per weight instead of via bs, so a wrong bs makes it disagree with
 * the kernels - that is the check, not a bug. */
float xeno_b2_dotq8_ref(const uint8_t *in, const int8_t *q8, const float *d8,
                        const int32_t *bs, const float *wsc, size_t n) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    uint8_t trits[128];
    float acc = 0;
    for (size_t c = 0; c < n; c += 128) {
        xeno_b2_unpack(in + c / 4, 128, trits);
        for (uint32_t j = 0; j < 4; j++) {
            int64_t s = 0;
            for (uint32_t i = 0; i < 32; i++)
                s += ((int)trits[j * 32 + i] - 1) * (int)q8[c + j * 32 + i];
            const size_t blk = (c + j * 32u) / 256u;
            float term = (float)s * d8[blk];
            if (wsc) term *= wsc[blk];
            acc += term;
        }
    }
    (void)bs;
    return acc;
}

#if defined(__AVX2__)
/* plane j of a chunk. The 16-bit shift leaks the neighbouring byte's low bits
 * into bits 8.. of the other byte; masking each byte with 3 drops them, so the
 * field is exact for every input byte (the self-test checks all 256 values). */
#define XENO_B2_PLANE(acc, x, qy, j) do { \
        const __m256i f_ = _mm256_and_si256(_mm256_srli_epi16((x), 2 * (j)), m3); \
        (acc) = B243_ACC_ADD((acc), f_, (qy)); \
    } while (0)
#endif

/* int8 dot, one row, B2 layout. Same result as xeno_b243_dotq8 on B243. */
float xeno_b2_dotq8_avx2(const uint8_t *in, const int8_t *q8, const float *d8,
                         const int32_t *bs, const float *wsc, size_t n) {
#if defined(__AVX2__)
    B243_ONE16_DECL();
    const __m256i m3 = _mm256_set1_epi8(3);
    const uint32_t nchunk = (uint32_t)(n / 128u);
    __m256i acc = _mm256_setzero_si256();
    float accf = 0;
    for (uint32_t c = 0; c < nchunk; c++) {
        if (c && c % 2u == 0) { /* flush the finished 2-chunk scale block */
            const uint32_t blk = c / 2u - 1u;
            accf += (float)(B243_ACC_HSUM(acc) - bs[blk]) * d8[blk] * (wsc ? wsc[blk] : 1.0f);
            acc = _mm256_setzero_si256();
        }
        const __m256i x = _mm256_loadu_si256((const __m256i *)(in + (size_t)c * 32u));
        const int8_t *q = q8 + (size_t)c * 128u;
        XENO_B2_PLANE(acc, x, _mm256_loadu_si256((const __m256i *)(q + 0)), 0);
        XENO_B2_PLANE(acc, x, _mm256_loadu_si256((const __m256i *)(q + 32)), 1);
        XENO_B2_PLANE(acc, x, _mm256_loadu_si256((const __m256i *)(q + 64)), 2);
        XENO_B2_PLANE(acc, x, _mm256_loadu_si256((const __m256i *)(q + 96)), 3);
    }
    { /* the never-flushed tail */
        const uint32_t blk = nchunk / 2u - 1u;
        accf += (float)(B243_ACC_HSUM(acc) - bs[blk]) * d8[blk] * (wsc ? wsc[blk] : 1.0f);
    }
    return accf;
#else
    return xeno_b2_dotq8_ref(in, q8, d8, bs, wsc, n);
#endif
}

/* 4 rows, one token: the q8 loads are shared, the chunk loads are per row. */
void xeno_b2_gemv4q8(const uint8_t *in, size_t stride, const int8_t *q8, const float *d8,
                     const int32_t *bs, const float *wsc, size_t n, float out[4]) {
#if defined(__AVX2__)
    B243_ONE16_DECL();
    const __m256i m3 = _mm256_set1_epi8(3);
    const size_t nblk = n / 256u;
    const uint32_t nchunk = (uint32_t)(n / 128u);
    __m256i acc[4];
    float f[4] = {0, 0, 0, 0};
    for (int r = 0; r < 4; r++) acc[r] = _mm256_setzero_si256();
    for (uint32_t c = 0; c < nchunk; c++) {
        if (c && c % 2u == 0) {
            const uint32_t blk = c / 2u - 1u;
            for (int r = 0; r < 4; r++) {
                f[r] += (float)(B243_ACC_HSUM(acc[r]) - bs[blk]) * d8[blk] *
                        (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
                acc[r] = _mm256_setzero_si256();
            }
        }
        __m256i x[4];
        for (int r = 0; r < 4; r++)
            x[r] = _mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + (size_t)c * 32u));
        const int8_t *q = q8 + (size_t)c * 128u;
#define XENO_B2_G4(j) do { \
            const __m256i qy_ = _mm256_loadu_si256((const __m256i *)(q + 32 * (j))); \
            for (int r_ = 0; r_ < 4; r_++) { \
                const __m256i f_ = _mm256_and_si256(_mm256_srli_epi16(x[r_], 2 * (j)), m3); \
                acc[r_] = B243_ACC_ADD(acc[r_], f_, qy_); \
            } \
        } while (0)
        XENO_B2_G4(0); XENO_B2_G4(1); XENO_B2_G4(2); XENO_B2_G4(3);
#undef XENO_B2_G4
    }
    {
        const uint32_t blk = nchunk / 2u - 1u;
        for (int r = 0; r < 4; r++)
            f[r] += (float)(B243_ACC_HSUM(acc[r]) - bs[blk]) * d8[blk] *
                    (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
    }
    for (int r = 0; r < 4; r++) out[r] = f[r];
#else
    for (int r = 0; r < 4; r++)
        out[r] = xeno_b2_dotq8_ref(in + (size_t)r * stride, q8, d8, bs,
                                   wsc ? wsc + (size_t)r * (n / 256u) : NULL, n);
#endif
}

/* 4 rows x up to 2 tokens: each chunk is loaded once and feeds both tokens, so
 * the weights are read once per token pair. Out is token-major:
 * out[t*out_tok + r]. ntokens == 1 does the single-token work. */
void xeno_b2_gemv4q8_b2(const uint8_t *in, size_t stride, const int8_t *q8, size_t q8_tok,
                        const float *d8, const int32_t *bs, size_t blk_tok, const float *wsc,
                        size_t n, size_t ntokens, float *out, size_t out_tok) {
    if (ntokens == 1) {
        float o4[4];
        xeno_b2_gemv4q8(in, stride, q8, d8, bs, wsc, n, o4);
        for (int r = 0; r < 4; r++) out[r] = o4[r];
        return;
    }
    if (ntokens > 2) ntokens = 2; /* the caller tiles longer batches */
#if defined(__AVX2__)
    B243_ONE16_DECL();
    const __m256i m3 = _mm256_set1_epi8(3);
    const size_t nblk = n / 256u;
    const uint32_t nchunk = (uint32_t)(n / 128u);
    __m256i acc[4][2];
    float f[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    for (int r = 0; r < 4; r++)
        for (int t = 0; t < 2; t++) acc[r][t] = _mm256_setzero_si256();
    for (uint32_t c = 0; c < nchunk; c++) {
        if (c && c % 2u == 0) {
            const uint32_t blk = c / 2u - 1u;
            for (int r = 0; r < 4; r++)
                for (int t = 0; t < 2; t++) {
                    f[r][t] += (float)(B243_ACC_HSUM(acc[r][t]) - bs[(size_t)t * blk_tok + blk]) *
                               d8[(size_t)t * blk_tok + blk] *
                               (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
                    acc[r][t] = _mm256_setzero_si256();
                }
        }
        __m256i x[4];
        for (int r = 0; r < 4; r++)
            x[r] = _mm256_loadu_si256((const __m256i *)(in + (size_t)r * stride + (size_t)c * 32u));
        const int8_t *q0 = q8 + (size_t)c * 128u, *q1 = q0 + q8_tok;
#define XENO_B2_G42(j) do { \
            const __m256i qy0_ = _mm256_loadu_si256((const __m256i *)(q0 + 32 * (j))); \
            const __m256i qy1_ = _mm256_loadu_si256((const __m256i *)(q1 + 32 * (j))); \
            for (int r_ = 0; r_ < 4; r_++) { \
                const __m256i f_ = _mm256_and_si256(_mm256_srli_epi16(x[r_], 2 * (j)), m3); \
                acc[r_][0] = B243_ACC_ADD(acc[r_][0], f_, qy0_); \
                acc[r_][1] = B243_ACC_ADD(acc[r_][1], f_, qy1_); \
            } \
        } while (0)
        XENO_B2_G42(0); XENO_B2_G42(1); XENO_B2_G42(2); XENO_B2_G42(3);
#undef XENO_B2_G42
    }
    {
        const uint32_t blk = nchunk / 2u - 1u;
        for (int r = 0; r < 4; r++)
            for (int t = 0; t < 2; t++)
                f[r][t] += (float)(B243_ACC_HSUM(acc[r][t]) - bs[(size_t)t * blk_tok + blk]) *
                           d8[(size_t)t * blk_tok + blk] *
                           (wsc ? wsc[(size_t)r * nblk + blk] : 1.0f);
    }
    for (int t = 0; t < 2; t++)
        for (int r = 0; r < 4; r++) out[(size_t)t * out_tok + r] = f[r][t];
#else
    for (size_t t = 0; t < ntokens; t++)
        for (int r = 0; r < 4; r++)
            out[t * out_tok + r] = xeno_b2_dotq8_ref(in + (size_t)r * stride,
                                                     q8 + t * q8_tok, d8 + t * blk_tok,
                                                     bs + t * blk_tok,
                                                     wsc ? wsc + (size_t)r * (n / 256u) : NULL, n);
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
    /* exhaustive: every canonical byte decodes back to its 5 digits */
    {
        int bad = 0;
        for (uint32_t tv = 0; tv < 243; tv++) {
            uint8_t tr[B243_GROUP], pk1[32], r1[B243_GROUP];
            for (uint32_t j = 0; j < 32; j++) {
                uint32_t v = tv;
                for (int nd = 4; nd >= 0; nd--) { tr[nd * 32 + j] = (uint8_t)(v % 3); v /= 3; }
            }
            xeno_b243_pack(tr, B243_GROUP, pk1);
            xeno_b243_unpack(pk1, B243_GROUP, r1);
            if (memcmp(tr, r1, B243_GROUP) != 0) bad++;
#if defined(__AVX2__)
            { /* the 8-bit SIMD extraction against the exact digits */
                const __m256i b = _mm256_set1_epi8((char)pk1[0]);
                __m256i x = b;
                for (uint32_t nd = 0; nd < 5; nd++) {
                    uint8_t got[32];
                    _mm256_storeu_si256((__m256i *)got, b243_field(x));
                    for (uint32_t j = 0; j < 32; j++) if (got[j] != tr[nd * 32 + j]) bad++;
                    if (nd < 4) x = b243_mul3(x);
                }
            }
#endif
        }
        printf("rescaled base-3 encoding exhaustive over 243 values x 5 digits: %s\n", bad ? "FAIL" : "exact");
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
    /* int8 activation path: quantize once, every path must agree with the reference */
    {
        int8_t *q8 = malloc(n);
        float *d8 = malloc((n / 256) * sizeof(float));
        int32_t *bs = malloc((n / 256) * sizeof(int32_t));
        xeno_b243_quant_act(act, n, q8, d8);
        xeno_b243_block_sums(q8, n, bs);
        float rq = xeno_b243_dotq8(pk, q8, d8, n);
        float aq = xeno_b243_dotq8_avx2(pk, q8, d8, bs, NULL, n);
        double relq = fabs((double)aq - rq) / (fabs(rq) + 1e-30);
        printf("dotq8 ref %.6f | avx2 %.6f | rel %.3e %s\n", rq, aq, relq, relq < 1e-5 ? "OK" : "FAIL");
        if (!(relq < 1e-5)) fails++;
        uint8_t *pk4r = malloc(8 * n / 5 + 64);
        for (int r = 0; r < 8; r++) memcpy(pk4r + (size_t)r * n / 5, pk, n / 5);
        float g2[2], g4[4], g8[8];
        xeno_b243_gemv2q8(pk4r, n / 5, q8, d8, bs, NULL, n, g2);
        xeno_b243_gemv4q8(pk4r, n / 5, q8, d8, bs, NULL, n, g4);
        xeno_b243_gemv8q8(pk4r, n / 5, q8, d8, bs, NULL, n, g8);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        {
            float g8z[8];
            xeno_b243_gemv8q8_avx512(pk4r, n / 5, q8, d8, bs, NULL, n, g8z);
            double worstz = 0;
            for (int r = 0; r < 8; r++) {
                double q = fabs((double)g8z[r] - rq) / (fabs(rq) + 1e-30);
                if (q > worstz) worstz = q;
            }
            printf("gemv8q8 avx512 worst rel %.3e %s\n", worstz, worstz < 1e-5 ? "OK" : "FAIL");
            if (!(worstz < 1e-5)) fails++;
        }
#endif
        double worst = 0;
        for (int r = 0; r < 2; r++) {
            double q = fabs((double)g2[r] - rq) / (fabs(rq) + 1e-30);
            if (q > worst) worst = q;
        }
        for (int r = 0; r < 4; r++) {
            double q = fabs((double)g4[r] - rq) / (fabs(rq) + 1e-30);
            if (q > worst) worst = q;
        }
        for (int r = 0; r < 8; r++) {
            double q = fabs((double)g8[r] - rq) / (fabs(rq) + 1e-30);
            if (q > worst) worst = q;
        }
        printf("gemv2q8/gemv4q8/gemv8q8 worst rel %.3e %s\n", worst, worst < 1e-5 ? "OK" : "FAIL");
        if (!(worst < 1e-5)) fails++;
        { /* wsc is per row and per block: doubling one block of row 1 doubles its contribution */
            const size_t nblk = n / 256, k0 = nblk / 3;
            int8_t *q8z = calloc(n, 1);
            int32_t *bsz = calloc(nblk, sizeof(int32_t));
            float *w1 = malloc(2 * nblk * sizeof(float)), *w2 = malloc(2 * nblk * sizeof(float));
            float r1[2], r2[2];
            memcpy(q8z + k0 * 256, q8 + k0 * 256, 256);
            xeno_b243_block_sums(q8z, n, bsz);
            for (size_t k = 0; k < 2 * nblk; k++) w1[k] = w2[k] = 1.0f;
            w2[nblk + k0] = 2.0f;
            xeno_b243_gemv2q8(pk4r, n / 5, q8z, d8, bsz, w1, n, r1);
            xeno_b243_gemv2q8(pk4r, n / 5, q8z, d8, bsz, w2, n, r2);
            const int okw = fabsf(r2[0] - r1[0]) < 1e-5f * (fabsf(r1[0]) + 1e-30f) &&
                            fabsf(r2[1] - 2.0f * r1[1]) < 1e-5f * (fabsf(r1[1]) + 1e-30f) &&
                            fabsf(r1[0] - r1[1]) < 1e-5f * (fabsf(r1[0]) + 1e-30f);
            printf("wsc per row x block: %s\n", okw ? "OK" : "FAIL");
            if (!okw) fails++;
            free(q8z); free(bsz); free(w1); free(w2);
        }
        free(pk4r);
        free(q8); free(d8); free(bs);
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
    /* ---- B2 (2 bits/trit): layout, extraction, kernels ---- */
    {
        const size_t nblk = n / 256;
        uint8_t *b2 = malloc(n / 4 + 64), *b2r = malloc(n + 64), *pk243 = malloc(n / 5 + 64);
        int8_t *q8 = malloc(n);
        float *d8 = malloc(nblk * sizeof(float));
        int32_t *bs = malloc(nblk * sizeof(int32_t));
        float *wsc = malloc(4 * nblk * sizeof(float));
        uint8_t tr[128], pk1[32], r1[128];
        int bad = 0;
        /* every 4-trit combination at every byte position, deterministic elsewhere */
        for (uint32_t i = 0; i < 32; i++)
            for (uint32_t combo = 0; combo < 81; combo++) {
                uint32_t v = combo;
                for (uint32_t j = 0; j < 4; j++) { tr[j * 32 + i] = (uint8_t)(v % 3u); v /= 3u; }
                for (uint32_t j = 0; j < 4; j++)
                    for (uint32_t k = 0; k < 32; k++)
                        if (k != i) tr[j * 32 + k] = (uint8_t)((j + k) % 3u);
                xeno_b2_pack(tr, 128, pk1);
                xeno_b2_unpack(pk1, 128, r1);
                if (memcmp(tr, r1, 128) != 0) bad++;
                for (uint32_t j = 0; j < 4; j++)
                    if (((pk1[i] >> (2 * j)) & 3u) != tr[j * 32 + i]) bad++;
            }
        { /* random trits, n = 65536 */
            const size_t nn = 65536;
            uint8_t *tt = malloc(nn), *rr = malloc(nn);
            for (size_t i = 0; i < nn; i++) tt[i] = (uint8_t)(next_u32() % 3u);
            size_t got = xeno_b2_pack(tt, nn, b2);
            xeno_b2_unpack(b2, nn, rr);
            if (got != nn / 4 || memcmp(tt, rr, nn) != 0) bad++;
            free(tt); free(rr);
        }
        printf("b2 pack/unpack 81 x 32 positions + random 65536: %s\n", bad ? "FAIL" : "exact");
        if (bad) fails++;
#if defined(__AVX2__)
        { /* plane j of a chunk is bits 2j..2j+1 of every byte; all 256 byte values */
            int xbad = 0;
            const __m256i m3 = _mm256_set1_epi8(3);
            for (uint32_t v = 0; v < 256; v++) {
                const __m256i x = _mm256_set1_epi8((char)v);
                uint8_t got[4][32];
                _mm256_storeu_si256((__m256i *)got[0], _mm256_and_si256(x, m3));
                _mm256_storeu_si256((__m256i *)got[1], _mm256_and_si256(_mm256_srli_epi16(x, 2), m3));
                _mm256_storeu_si256((__m256i *)got[2], _mm256_and_si256(_mm256_srli_epi16(x, 4), m3));
                _mm256_storeu_si256((__m256i *)got[3], _mm256_and_si256(_mm256_srli_epi16(x, 6), m3));
                for (uint32_t j = 0; j < 4; j++)
                    for (uint32_t i = 0; i < 32; i++)
                        if (got[j][i] != ((v >> (2 * j)) & 3u)) xbad++;
            }
            for (uint32_t c = 0; c < 512; c++) { /* and on random chunks vs the scalar unpack */
                for (uint32_t i = 0; i < 32; i++) pk1[i] = (uint8_t)next_u32();
                const __m256i x = _mm256_loadu_si256((const __m256i *)pk1);
                uint8_t got[4][32];
                _mm256_storeu_si256((__m256i *)got[0], _mm256_and_si256(x, m3));
                _mm256_storeu_si256((__m256i *)got[1], _mm256_and_si256(_mm256_srli_epi16(x, 2), m3));
                _mm256_storeu_si256((__m256i *)got[2], _mm256_and_si256(_mm256_srli_epi16(x, 4), m3));
                _mm256_storeu_si256((__m256i *)got[3], _mm256_and_si256(_mm256_srli_epi16(x, 6), m3));
                xeno_b2_unpack(pk1, 128, tr);
                for (uint32_t j = 0; j < 4; j++)
                    for (uint32_t i = 0; i < 32; i++)
                        if (got[j][i] != tr[j * 32 + i]) xbad++;
            }
            printf("b2 digit extraction avx2 vs scalar: %s\n", xbad ? "FAIL" : "exact");
            if (xbad) fails++;
        }
#endif
        for (size_t k = 0; k < 4 * nblk; k++) wsc[k] = 0.5f + (float)(next_u32() % 1001u) / 1000.0f;
        xeno_b243_quant_act(act, n, q8, d8);
        xeno_b243_block_sums(q8, n, bs);
        xeno_b2_pack(t, n, b2);
        for (int r = 0; r < 4; r++) xeno_b2_pack(t, n, b2r + (size_t)r * (n / 4)); /* the same row 4x */
        {
            float rref = xeno_b2_dotq8_ref(b2, q8, d8, bs, NULL, n);
            float ravx = xeno_b2_dotq8_avx2(b2, q8, d8, bs, NULL, n);
            double rel = fabs((double)ravx - rref) / (fabs(rref) + 1e-30);
            printf("b2 dotq8 avx2 %.6f | ref %.6f | rel %.3e %s\n",
                   ravx, rref, rel, rel < 1e-5 ? "OK" : "FAIL");
            if (!(rel < 1e-5)) fails++;
            /* the ref keeps xeno_b243_dotq8's summation order: same trits in B243 agree */
            xeno_b243_pack(t, n, pk243);
            float r243 = xeno_b243_dotq8(pk243, q8, d8, n);
            double relx = fabs((double)rref - r243) / (fabs(r243) + 1e-30);
            printf("b2 ref vs b243 dotq8 (same trits) rel %.3e %s\n", relx, relx < 1e-7 ? "OK" : "FAIL");
            if (!(relx < 1e-7)) fails++;
        }
        {
            float g4[4], gr[4];
            xeno_b2_gemv4q8(b2r, n / 4, q8, d8, bs, wsc, n, g4);
            double worst = 0;
            for (int r = 0; r < 4; r++) {
                gr[r] = xeno_b2_dotq8_ref(b2r + (size_t)r * (n / 4), q8, d8, bs,
                                          wsc + (size_t)r * nblk, n);
                double q = fabs((double)g4[r] - gr[r]) / (fabs(gr[r]) + 1e-30);
                if (q > worst) worst = q;
            }
            printf("b2 gemv4q8 (wsc) worst rel %.3e %s\n", worst, worst < 1e-4 ? "OK" : "FAIL");
            if (!(worst < 1e-4)) fails++;
            { /* 4 rows x 2 tokens; out stride 6 leaves slots 4,5 as a guard band */
                const size_t ot = 6;
                int8_t *q8b = malloc(2 * n);
                float *d8b = malloc(2 * nblk * sizeof(float));
                int32_t *bsb = malloc(2 * nblk * sizeof(int32_t));
                float ob[12], o1[4];
                memcpy(q8b, q8, n);
                memcpy(d8b, d8, nblk * sizeof(float));
                memcpy(bsb, bs, nblk * sizeof(int32_t));
                for (size_t i = 0; i < n; i++) q8b[n + i] = (int8_t)((int)(next_u32() % 255u) - 127);
                for (size_t k = 0; k < nblk; k++)
                    d8b[nblk + k] = 0.5f + (float)(next_u32() % 1000u) / 1000.0f;
                xeno_b243_block_sums(q8b + n, n, bsb + nblk);
                for (int i = 0; i < 12; i++) ob[i] = -12345.0f;
                xeno_b2_gemv4q8_b2(b2r, n / 4, q8b, n, d8b, bsb, nblk, wsc, n, 2, ob, ot);
                double bw = 0;
                for (int t = 0; t < 2; t++)
                    for (int r = 0; r < 4; r++) {
                        float e = xeno_b2_dotq8_ref(b2r + (size_t)r * (n / 4), q8b + (size_t)t * n,
                                                    d8b + (size_t)t * nblk, bsb + (size_t)t * nblk,
                                                    wsc + (size_t)r * nblk, n);
                        double q = fabs((double)ob[t * ot + r] - e) / (fabs(e) + 1e-30);
                        if (q > bw) bw = q;
                    }
                const int guard = ob[4] != -12345.0f || ob[5] != -12345.0f;
                printf("b2 gemv4x2q8 (wsc, 2 tokens) worst rel %.3e %s | out stride untouched: %s\n",
                       bw, bw < 1e-4 ? "OK" : "FAIL", guard ? "FAIL" : "OK");
                if (!(bw < 1e-4) || guard) fails++;
                xeno_b2_gemv4q8_b2(b2r, n / 4, q8, n, d8, bs, nblk, wsc, n, 1, o1, ot);
                int ok1 = 1;
                for (int r = 0; r < 4; r++) if (o1[r] != g4[r]) ok1 = 0;
                printf("b2 gemv4x1q8 == gemv4q8: %s\n", ok1 ? "OK" : "FAIL");
                if (!ok1) fails++;
                free(q8b); free(d8b); free(bsb);
            }
        }
        free(b2); free(b2r); free(pk243); free(q8); free(d8); free(bs); free(wsc);
    }
    printf(fails ? "SELF-TEST FAILED (%d)\n" : "SELF-TEST PASS\n", fails);
    free(t); free(rt); free(pk); free(act);
    return fails ? 1 : 0;
}

/* --------------------------------- bench --------------------------------- */

static double now_cpu(void) { return (double)clock() / CLOCKS_PER_SEC; }

static int bench(void) {
    const size_t n = 160u << 20; /* 160M weights (a multiple of 160 and 256) */
    uint8_t *t = malloc(n), *pk = malloc(n / 5 + 32);
    float *act = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        uint32_t u = next_u32() % 1000;
        t[i] = (uint8_t)(u < 289 ? 0 : u < 711 ? 1 : 2);
        act[i] = (float)((int)(next_u32() % 2001) - 1000) / 1000.0f;
    }
    size_t len = xeno_b243_pack(t, n, pk);
    uint8_t *pk4 = malloc(8 * n / 5 + 64);
    for (int r = 0; r < 8; r++) memcpy(pk4 + (size_t)r * n / 5, pk, n / 5);
    double best_s = 1e9, best_a = 1e9, best_g = 1e9, best_g4 = 1e9, best_q = 1e9, best_q2 = 1e9, best_q4 = 1e9, best_q8 = 1e9;
    float rs = 0, ra = 0, ro[2] = {0, 0}, ro4[4] = {0, 0, 0, 0}, rq = 0, rq2[2] = {0, 0}, rq4[4] = {0, 0, 0, 0}, rq8[8] = {0};
    int8_t *q8 = malloc(n);
    float *d8 = malloc((n / 256) * sizeof(float));
    int32_t *bs = malloc((n / 256) * sizeof(int32_t));
    xeno_b243_quant_act(act, n, q8, d8);
    xeno_b243_block_sums(q8, n, bs);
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
        xeno_b243_gemv2(pk4, act, n, ro);
        double tg = now_cpu() - t0;
        if (tg < best_g) best_g = tg;
        t0 = now_cpu();
        xeno_b243_gemv4(pk4, act, n, ro4);
        double tg4 = now_cpu() - t0;
        if (tg4 < best_g4) best_g4 = tg4;
        t0 = now_cpu();
        rq = xeno_b243_dotq8_avx2(pk, q8, d8, bs, NULL, n);
        double tq = now_cpu() - t0;
        if (tq < best_q) best_q = tq;
        t0 = now_cpu();
        xeno_b243_gemv2q8(pk4, n / 5, q8, d8, bs, NULL, n, rq2);
        double tq2 = now_cpu() - t0;
        if (tq2 < best_q2) best_q2 = tq2;
        t0 = now_cpu();
        xeno_b243_gemv4q8(pk4, n / 5, q8, d8, bs, NULL, n, rq4);
        double tq4 = now_cpu() - t0;
        if (tq4 < best_q4) best_q4 = tq4;
        t0 = now_cpu();
        xeno_b243_gemv8q8(pk4, n / 5, q8, d8, bs, NULL, n, rq8);
        double tq8 = now_cpu() - t0;
        if (tq8 < best_q8) best_q8 = tq8;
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
    printf("  gemv4q8     %6.3f s  %7.1f Mw/s  (%.2fx the f32 dot, int8 + 4 rows)  results %.4f / %.4f\n",
           best_q4, 4.0 * n / best_q4 / 1e6, best_a / (best_q4 / 4), rq4[0], rq4[3]);
    printf("  gemv8q8     %6.3f s  %7.1f Mw/s  (%.2fx the f32 dot, int8 + 8 rows)  results %.4f / %.4f\n",
           best_q8, 8.0 * n / best_q8 / 1e6, best_a / (best_q8 / 8), rq8[0], rq8[7]);
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        double best_q512 = 1e9;
        float ro512[8] = {0};
        uint8_t *pk8 = malloc(8 * n / 5 + 64);
        for (int r = 0; r < 8; r++) memcpy(pk8 + (size_t)r * n / 5, pk, n / 5);
        for (int r = 0; r < 3; r++) {
            double t0 = now_cpu();
            xeno_b243_gemv8q8_avx512(pk8, n / 5, q8, d8, bs, NULL, n, ro512);
            double tq = now_cpu() - t0;
            if (tq < best_q512) best_q512 = tq;
        }
        printf("  gemv8q8avx512 %6.3f s  %7.1f Mw/s  (%.2fx the AVX2 gemv8q8)  results %.4f / %.4f\n",
               best_q512, 8.0 * n / best_q512 / 1e6, best_q8 / best_q512, ro512[0], ro512[7]);
        free(pk8);
    }
#endif
    /* ---- B2 (2 bits/trit): 4 rows, and 4 rows x 2 tokens ---- */
    {
        const size_t nblk = n / 256;
        uint8_t *b2r = malloc(4 * (n / 4) + 64);
        int8_t *q8b = malloc(2 * n);
        float *d8b = malloc(2 * nblk * sizeof(float));
        int32_t *bsb = malloc(2 * nblk * sizeof(int32_t));
        if (b2r && q8b && d8b && bsb) {
            for (int r = 0; r < 4; r++) xeno_b2_pack(t, n, b2r + (size_t)r * (n / 4));
            memcpy(q8b, q8, n);
            for (size_t i = 0; i < n; i++) q8b[n + i] = (int8_t)-q8[i]; /* token 1 = -token 0 */
            memcpy(d8b, d8, nblk * sizeof(float));
            memcpy(d8b + nblk, d8, nblk * sizeof(float));
            memcpy(bsb, bs, nblk * sizeof(int32_t));
            for (size_t k = 0; k < nblk; k++) bsb[nblk + k] = -bs[k];
            double bb2q = 1e9, bb2g4 = 1e9, bb2b = 1e9;
            float rb2 = 0, rb2g4[4] = {0, 0, 0, 0}, ob[8] = {0};
            for (int rep = 0; rep < 3; rep++) {
                double t0 = now_cpu();
                rb2 = xeno_b2_dotq8_avx2(b2r, q8, d8, bs, NULL, n);
                double tb = now_cpu() - t0;
                if (tb < bb2q) bb2q = tb;
                t0 = now_cpu();
                xeno_b2_gemv4q8(b2r, n / 4, q8, d8, bs, NULL, n, rb2g4);
                tb = now_cpu() - t0;
                if (tb < bb2g4) bb2g4 = tb;
                t0 = now_cpu();
                xeno_b2_gemv4q8_b2(b2r, n / 4, q8b, n, d8b, bsb, nblk, NULL, n, 2, ob, 4);
                tb = now_cpu() - t0;
                if (tb < bb2b) bb2b = tb;
            }
            printf("bench B2 n=%zuM weights, 2 bits/trit (%.4f B/w), min of 3:\n",
                   n >> 20, (double)(n / 4) * 8.0 / (double)n);
            printf("  b2 dotq8 avx2  %6.3f s  %7.1f Mw/s  (%.2fx the B243 dotq8)  result %.4f\n",
                   bb2q, n / bb2q / 1e6, best_q / bb2q, rb2);
            printf("  b2 gemv4q8     %6.3f s  %7.1f Mw/s  (%.2fx the B243 gemv4q8)  results %.4f / %.4f\n",
                   bb2g4, 4.0 * n / bb2g4 / 1e6, best_q4 / bb2g4, rb2g4[0], rb2g4[3]);
            printf("  b2 gemv4x2q8   %6.3f s  %7.1f Mw/s  (%.2fx the B243 gemv4q8 per weight-token,"
                   " 8*n products)  results %.4f / %.4f (tok1 = -tok0)\n",
                   bb2b, 8.0 * n / bb2b / 1e6, 2.0 * best_q4 / bb2b, ob[0], ob[4]);
        } else {
            printf("bench B2 skipped (allocation failed)\n");
        }
        free(b2r); free(q8b); free(d8b); free(bsb);
    }
    free(q8); free(d8); free(bs);
    free(pk4);
    free(t); free(pk); free(act);
    return 0;
}

int main(int argc, char **argv) {
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    /* the VNNI path uses vpdpbusd: skip cleanly on a CPU without AVX-VNNI */
    if (!__builtin_cpu_supports("avxvnni") && !__builtin_cpu_supports("avx512vnni")) {
        printf("AVX-VNNI not supported by this CPU - VNNI kernels skipped (AVX2 binary covers the fallback)\n");
        return 0;
    }
    printf("AVX-VNNI kernels active (vpdpbusd)\n");
#endif
    if (argc == 1) return selftest();
    if (argc == 2 && strcmp(argv[1], "bench") == 0) return bench();
    fprintf(stderr, "usage: %s [bench]\n", argv[0]);
    return 2;
}
#endif /* XENO_B243_NO_MAIN */
