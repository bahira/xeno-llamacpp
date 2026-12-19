# XENO Q6 AVX2 Pack (`xeno-llamacpp`)

> **Status: proposal, not code.** The Q6 AVX2 kernel below is not in
> `xeno_ggml_types.h` yet (only the Q8 AVX2 dot exists; see the README's honest
> limits and `docs/VERIFIED.md`). This document is the design to implement.

## 1. Kernel AVX2 Q6 (`xeno_ggml_types.h`)
```c
// AVX2 Q6 dot — production.
// 8 poids / itération, branchless, zero-materialization.
static inline float xeno_vec_dot_q6_f32_avx2(int n, const block_xeno_q6 *vx,
                                             const float *y, const xq_lut *L) {
    int lut32[16];
    for (int i = 0; i < 16; i++) lut32[i] = (int)L->exp_lut[i];

    const __m256i v15 = _mm256_set1_epi32(15);
    const __m256i v1  = _mm256_set1_epi32(1);
    const __m256i v32 = _mm256_set1_epi32(32);
    const __m256i v0  = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < n / QK_XENO; ++b) {
        const uint8_t  *sm2 = vx[b].sm2;
        const uint16_t *ex  = vx[b].exp;
        const float    *yy  = y + b * QK_XENO;

        for (int h = 0; h < 4; ++h) {
            const int g = h * 2;
            uint32_t sm2_pack = (uint32_t)sm2[g] | ((uint32_t)sm2[g + 1] << 8);
            uint32_t exp_pack = (uint32_t)ex[g]  | ((uint32_t)ex[g + 1]  << 16);

            __m256i codes = _mm256_setr_epi32(
                (exp_pack >>  0) & 15, (exp_pack >>  4) & 15,
                (exp_pack >>  8) & 15, (exp_pack >> 12) & 15,
                (exp_pack >> 16) & 15, (exp_pack >> 20) & 15,
                (exp_pack >> 24) & 15, (exp_pack >> 28) & 15);
            __m256i sm2s = _mm256_setr_epi32(
                (sm2_pack >>  0) & 3, (sm2_pack >>  2) & 3,
                (sm2_pack >>  4) & 3, (sm2_pack >>  6) & 3,
                (sm2_pack >>  8) & 3, (sm2_pack >> 10) & 3,
                (sm2_pack >> 12) & 3, (sm2_pack >> 14) & 3);

            __m256i e   = _mm256_i32gather_epi32(lut32, codes, 4);
            __m256i sgn = _mm256_and_si256(_mm256_srli_epi32(sm2s, 1), v1);
            __m256i m   = _mm256_or_si256(
                _mm256_slli_epi32(_mm256_and_si256(sm2s, v1), 6), v32);

            __m256i bits = _mm256_or_si256(
                _mm256_slli_epi32(sgn, 31),
                _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));

            __m256 w = _mm256_castsi256_ps(bits);
            __m256 keep = _mm256_castsi256_ps(_mm256_cmpgt_epi32(e, v0));
            w = _mm256_and_ps(w, keep);

            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(yy + h * 8), acc);
        }
    }
    return xeno_hsum256(acc);
}
```

## 2. Test unitaire (`test_xeno_types.c`)
```c
float s6 = xeno_vec_dot_q6_f32(N, q6, act, &L);
float a6 = xeno_vec_dot_q6_f32_avx2(N, q6, act, &L);
float ea6 = fabsf(a6 - s6) / (fabsf(s6) + 1e-30f);
printf("Q6 AVX2 vs scalar: relerr=%.3e %s\n", ea6, ea6 < 1e-5f ? "OK" : "FAIL");
```

## 3. Enregistrement GGML (`ggml.h` / `ggml.c`)
- `GGML_TYPE_XENO_Q6` (24 bytes / 32 weights, block size 32)
- LUT 16 bytes stockée per-tensor (sidecar ou header étendu)

## 4. Chargement Sidecar + mmap (`xeno_sidecar.c`)
```c
struct xeno_sidecar_header {
    uint32_t magic;
    uint32_t version;
    uint64_t payload_size;
    uint8_t  sha256[32];
    uint8_t  exp_lut[16];
};
void *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
posix_madvise(map, size, POSIX_MADV_WILLNEED | POSIX_MADV_SEQUENTIAL);
```

## 5. Hybrid recommandé & Compilation
- Attention (Q,K,V,O): Q8_K / BF16 | MLP down/up: XENO_Q6 | Embeddings / norm: BF16
- `gcc -O3 -mavx2 -mfma -std=c11 test_xeno_types.c -o test_xeno && ./test_xeno`