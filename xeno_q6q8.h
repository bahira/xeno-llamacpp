// xeno_q6q8.h - XENO-Q6 / XENO-Q8 weight packing and decoding.
//
// Format (from the XENOGPU notebook):
//   Q6: 6 bits/weight = [code:4 top-15 exponent | sign:1 | mant1:1], 4 weights
//       per group: 1 byte of sm2 (2 bits each) + 1 uint16 of exponent codes.
//   Q8: 8 bits/weight = [code:4 | sign:1 | mant3:3], 1 byte per weight.
//   decode reconstructs a float with the exact exponent and a midpoint mantissa.
//   code == 15 or exponent == 0 -> 0.0f (escape).
//
// The exponent LUT is the 15 most frequent exponents of one tensor.
// This is a lossy weight format; the decode is exact and deterministic.
#ifndef XENO_Q6Q8_H
#define XENO_Q6Q8_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    uint8_t exp_lut[16];   // code -> exponent value (exp_lut[15] = 0 = escape)
    uint8_t lmap[256];     // exponent value -> code (15 = escape)
} xq_lut;

// Build the Top-15 exponent LUT from BF16 bit patterns. Ties: lowest exponent wins.
static inline void xq_build_lut(xq_lut *L, const uint16_t *bf, size_t n) {
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[(bf[i] >> 7) & 0xFF]++;
    memset(L->lmap, 15, sizeof(L->lmap));
    memset(L->exp_lut, 0, sizeof(L->exp_lut));
    for (int c = 0; c < 15; c++) {
        int best = -1; uint32_t bc = 0;
        for (int e = 0; e < 256; e++)
            if (L->lmap[e] == 15 && (best < 0 || cnt[e] > bc)) { best = e; bc = cnt[e]; }
        L->lmap[best] = (uint8_t)c;
        L->exp_lut[c] = (uint8_t)best;
    }
}

static inline float xq_make_float(uint32_t s, uint32_t e, uint32_t m_rec, uint8_t code) {
    uint32_t u32 = (s << 31) | (e << 23) | (m_rec << 16);
    float f;
    memcpy(&f, &u32, 4);
    return (code < 15 && e > 0) ? f : 0.0f;
}

// --- Q6 -------------------------------------------------------------------
// Requires n % 4 == 0. sm2_out: n/4 bytes, exp_out: n/4 uint16.
static inline void xq6_pack(const uint16_t *bf, size_t n, const xq_lut *L,
                            uint8_t *sm2_out, uint16_t *exp_out) {
    for (size_t g = 0; g < n / 4; g++) {
        uint8_t sb = 0; uint16_t eb = 0;
        for (int j = 0; j < 4; j++) {
            uint16_t u = bf[g * 4 + j];
            uint8_t e = (u >> 7) & 0xFF, s = (u >> 15) & 1, m = (u >> 6) & 1;
            uint8_t code = L->lmap[e];
            sb |= (uint8_t)(((s << 1) | m) << (j * 2));
            eb |= (uint16_t)(code << (j * 4));
        }
        sm2_out[g] = sb; exp_out[g] = eb;
    }
}

static inline float xq6_decode(uint8_t sm2b, uint16_t expb, int j, const xq_lut *L) {
    uint8_t code = (expb >> (j * 4)) & 0xF;
    uint8_t sm2 = (sm2b >> (j * 2)) & 3;
    uint8_t e = L->exp_lut[code];
    uint32_t s = (sm2 >> 1) & 1;
    uint32_t m_rec = ((sm2 & 1u) << 6) | 32u;
    return xq_make_float(s, e, m_rec, code);
}

// --- Q8 -------------------------------------------------------------------
static inline void xq8_pack(const uint16_t *bf, size_t n, const xq_lut *L, uint8_t *out) {
    for (size_t i = 0; i < n; i++) {
        uint16_t u = bf[i];
        uint8_t e = (u >> 7) & 0xFF, s = (u >> 15) & 1, m = (u >> 4) & 7;
        out[i] = (uint8_t)((L->lmap[e] << 4) | (s << 3) | m);
    }
}

static inline float xq8_decode(uint8_t b, const xq_lut *L) {
    uint8_t code = b >> 4;
    uint8_t e = L->exp_lut[code];
    uint32_t s = (b >> 3) & 1;
    uint32_t m_rec = ((b & 7u) << 4) | 8u;
    return xq_make_float(s, e, m_rec, code);
}

static inline float xq_bf16_to_f32(uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float f; memcpy(&f, &w, 4); return f;
}

#endif
