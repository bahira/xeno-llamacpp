// xeno_ggml_types.h - XENO Q6/Q8 as ggml-style block types (CPU reference).
//
// Self-contained: it needs no ggml headers. It mirrors the ggml contract
// (fixed-size blocks, type size per block, dequantize_row, vec_dot) so the same
// code can be dropped into a ggml type table, but the actual llama.cpp patch is
// not applied here (llama.cpp is not vendored in this repo).
//
// Layout, 32 weights per block:
//   XENO_Q6: uint8 sm2[8] + uint16 exp[8]              = 24 bytes = 6.0 b/w
//   XENO_Q8: uint8 qs[32]                              = 32 bytes = 8.0 b/w
// The 16-byte exponent LUT is per tensor, not per block, and is passed to every
// function (the format's exp_lut field).
//
// The format itself is lossy; decode is exact and deterministic.

#ifndef XENO_GGML_TYPES_H
#define XENO_GGML_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "xeno_q6q8.h"

#define QK_XENO 32

typedef struct { uint8_t sm2[QK_XENO / 4]; uint16_t exp[QK_XENO / 4]; } block_xeno_q6;
typedef struct { uint8_t qs[QK_XENO]; } block_xeno_q8;

// type traits, as ggml stores them
typedef struct {
    const char *name;
    int64_t blck_size;
    size_t type_size;
} xeno_type_traits;

static const xeno_type_traits xeno_q6_traits = { "xeno_q6", QK_XENO, sizeof(block_xeno_q6) };
static const xeno_type_traits xeno_q8_traits = { "xeno_q8", QK_XENO, sizeof(block_xeno_q8) };

static inline uint16_t xeno_f32_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

static inline void xeno_quantize_row_q6(const float *x, block_xeno_q6 *y, int64_t k, const xq_lut *L) {
    for (int64_t b = 0; b < k / QK_XENO; b++) {
        uint16_t bf[QK_XENO];
        for (int i = 0; i < QK_XENO; i++) bf[i] = xeno_f32_bf16(x[b * QK_XENO + i]);
        uint8_t sm2[8] = {0}; uint16_t eb[8] = {0};
        xq6_pack(bf, QK_XENO, L, sm2, eb);
        memcpy(y[b].sm2, sm2, 8);
        memcpy(y[b].exp, eb, 16);
    }
}

static inline void xeno_quantize_row_q8(const float *x, block_xeno_q8 *y, int64_t k, const xq_lut *L) {
    for (int64_t b = 0; b < k / QK_XENO; b++) {
        uint16_t bf[QK_XENO];
        for (int i = 0; i < QK_XENO; i++) bf[i] = xeno_f32_bf16(x[b * QK_XENO + i]);
        xq8_pack(bf, QK_XENO, L, y[b].qs);
    }
}

static inline void xeno_dequantize_row_q6(const block_xeno_q6 *x, float *y, int64_t k, const xq_lut *L) {
    for (int64_t b = 0; b < k / QK_XENO; b++)
        for (int g = 0; g < 8; g++)
            for (int j = 0; j < 4; j++)
                y[b * QK_XENO + g * 4 + j] = xq6_decode(x[b].sm2[g], x[b].exp[g], j, L);
}

static inline void xeno_dequantize_row_q8(const block_xeno_q8 *x, float *y, int64_t k, const xq_lut *L) {
    for (int64_t b = 0; b < k / QK_XENO; b++)
        for (int i = 0; i < QK_XENO; i++) y[b * QK_XENO + i] = xq8_decode(x[b].qs[i], L);
}

// --- dot products with F32 activations (reference, scalar) -----------------

static inline float xeno_vec_dot_q6_f32(int n, const block_xeno_q6 *vx, const float *y, const xq_lut *L) {
    float s = 0.0f;
    for (int b = 0; b < n / QK_XENO; b++)
        for (int g = 0; g < 8; g++) {
            const float *yy = y + b * QK_XENO + g * 4;
            for (int j = 0; j < 4; j++) s += xq6_decode(vx[b].sm2[g], vx[b].exp[g], j, L) * yy[j];
        }
    return s;
}

static inline float xeno_vec_dot_q8_f32(int n, const block_xeno_q8 *vx, const float *y, const xq_lut *L) {
    float s = 0.0f;
    for (int b = 0; b < n / QK_XENO; b++)
        for (int i = 0; i < QK_XENO; i++) s += xq8_decode(vx[b].qs[i], L) * y[b * QK_XENO + i];
    return s;
}

#if defined(__AVX2__)
static inline float xeno_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo), sums = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, sh));
}
#endif

// AVX2 Q8 dot: decode 8 weights to float lanes, mask zero codes, FMA.
// Falls back to the scalar reference on non-AVX2 targets.
static inline float xeno_vec_dot_q8_f32_avx2(int n, const block_xeno_q8 *vx, const float *y, const xq_lut *L) {
#if defined(__AVX2__)
    int lut32[16];
    for (int i = 0; i < 16; i++) lut32[i] = L->exp_lut[i];
    const __m256i vc = _mm256_set1_epi32(15), v7 = _mm256_set1_epi32(7), v8 = _mm256_set1_epi32(8);
    const __m256i v0 = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_XENO; b++) {
        const uint8_t *q = vx[b].qs;
        const float *yy = y + b * QK_XENO;
        for (int h = 0; h < 4; h++) {
            __m128i bytes = _mm_loadl_epi64((const __m128i *)(q + h * 8));
            __m256i bv = _mm256_cvtepu8_epi32(bytes);
            __m256i code = _mm256_and_si256(_mm256_srli_epi32(bv, 4), vc);
            __m256i e = _mm256_i32gather_epi32(lut32, code, 4);
            __m256i sg = _mm256_and_si256(_mm256_srli_epi32(bv, 3), _mm256_set1_epi32(1));
            __m256i m = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(bv, v7), 4), v8);
            __m256i u = _mm256_or_si256(_mm256_slli_epi32(sg, 31),
                        _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
            __m256 w = _mm256_castsi256_ps(u);
            __m256 keep = _mm256_castsi256_ps(_mm256_cmpgt_epi32(e, v0)); // e==0 covers code 15
            w = _mm256_and_ps(w, keep);
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(yy + h * 8), acc);
        }
    }
    return xeno_hsum256(acc);
#else
    return xeno_vec_dot_q8_f32(n, vx, y, L);
#endif
}

#endif
