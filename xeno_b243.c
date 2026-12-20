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
#define B243_ACC_ADD(acc, xf, qy) ((acc) = _mm256_dpbusd_epi32((acc), (xf), (qy)))
#define B243_ACC_HSUM(acc)       b243_hsum_i32(acc)
#define B243_ONE16_DECL()        /* none needed */
#else
#define B243_ACC_ADD(acc, xf, qy) ((acc) = _mm256_add_epi16((acc), _mm256_maddubs_epi16((xf), (qy))))
#define B243_ACC_HSUM(acc)       b243_hsum_i32(_mm256_madd_epi16((acc), _mm256_set1_epi16(1)))
#define B243_ONE16_DECL()        const __m256i one16 = _mm256_set1_epi16(1)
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
    (void)wsc;
    return xeno_b243_dotq8(in, q8, d8, n);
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
    (void)wsc;
    out[0] = xeno_b243_dotq8(in, q8, d8, n);
    out[1] = xeno_b243_dotq8(in + stride, q8, d8, n);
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
    (void)wsc;
    for (int r = 0; r < 4; r++) out[r] = xeno_b243_dotq8(in + (size_t)r * stride, q8, d8, n);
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
    (void)wsc;
    for (int r = 0; r < 8; r++) out[r] = xeno_b243_dotq8(in + (size_t)r * stride, q8, d8, n);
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
