/*
 * xeno_t3.c - XENO-T3: ternary entropy codec (interleaved rANS, 4-symbol tables).
 *
 * Ternary weights {-1, 0, +1} are near-iid: H0 = 1.5553-1.5801 b/w measured on
 * BitNet-style GGUFs, and an order-1 context gains only 0.004-0.007 b/w
 * (docs/TERNARY_ENTROPY_CODEC.md). So the codec is a static rANS with a
 * 4-symbol table (L = 2048) per 64 Ki block: it reaches H0 to within the block
 * header, and no context model is needed.
 *
 * Speed: T3_LANES = 4 independent rANS states, each with its own byte stream,
 * so the decoder runs 4 dependency chains at once (ILP) instead of one; a
 * 2048-entry slot->symbol LUT per block replaces the search over the symbol
 * ranges. The table math is unchanged, so the ratio is the same as 1 lane.
 *
 * Symbols are bytes 0..3 (one code per byte). Layout (v2):
 *   "XT3\2" | u32 total_n | blocks
 * block: u32 n | u16 freq[4] (sum 2048) | u32 state[4] | u32 len[4] | payloads
 * Symbol i belongs to lane i % 4. Each lane's final state is re-checked
 * (x == L again) and its payload fully consumed, so corruption is rejected
 * instead of silently decoded.
 *
 * Build: gcc -O3 -march=native -Wall -Wextra -Werror -std=c99 xeno_t3.c -o xeno_t3 -lm
 *   ./xeno_t3                       self-test
 *   ./xeno_t3 bench                 throughput
 *   ./xeno_t3 pack in.trits out.t3
 *   ./xeno_t3 unpack in.t3 out.trits
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define T3_K 11u
#define T3_L (1u << T3_K)
#define T3_MASK (T3_L - 1u)
#define T3_RB 8u
#define T3_BL (T3_L << T3_RB)
#define T3_BLOCK (1u << 16)
#define T3_NS 4u
#define T3_LANES 4u
#define T3_HDR (4u + T3_NS * 2u + 8u * T3_LANES) /* u32 n + NS*u16 freq + LANES*(state+len) */

typedef struct {
    size_t hdr_off; /* from the stream start */
    uint32_t n;
} t3_block_ref;

typedef struct {
    t3_block_ref *blocks;
    size_t n_blocks;
    uint32_t total_n;
} t3_index;

int xeno_t3_index(const uint8_t *in, size_t in_len, t3_index *idx);
void xeno_t3_index_free(t3_index *idx);
int xeno_t3_decode_block(const uint8_t *in, size_t in_len, const t3_index *idx,
                         size_t block, uint8_t *out);
int xeno_t3_gemv(const uint8_t *in, size_t in_len, const t3_index *idx, size_t block,
                 const float val[T3_NS], const float *act, float *acc);

static void t3_put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static uint32_t t3_get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void t3_norm(const uint32_t cnt[T3_NS], uint32_t n, uint16_t freq[T3_NS]) {
    uint32_t sum = 0;
    int big = 0;
    for (uint32_t s = 0; s < T3_NS; s++) {
        uint32_t f = (uint32_t)(((uint64_t)cnt[s] * T3_L + n / 2) / n);
        if (f == 0) f = 1;
        freq[s] = (uint16_t)f;
        sum += f;
        if (freq[s] > freq[big]) big = (int)s;
    }
    freq[big] = (uint16_t)((int32_t)freq[big] + ((int32_t)T3_L - (int32_t)sum));
}

static void t3_cum(const uint16_t freq[T3_NS], uint32_t cum[T3_NS]) {
    cum[0] = 0;
    for (uint32_t s = 1; s < T3_NS; s++) cum[s] = cum[s - 1] + freq[s - 1];
}

static void t3_lut(const uint16_t freq[T3_NS], const uint32_t cum[T3_NS], uint32_t lut[T3_L]) {
    for (uint32_t s = 0; s < T3_NS; s++)
        for (uint32_t i = 0; i < freq[s]; i++)
            lut[cum[s] + i] = s | ((uint32_t)freq[s] << 2) | (cum[s] << 14);
}

/* one symbol of lane l: state update + branchless byte refill. The LUT entry
 * holds sym | freq << 2 | cum << 14, so no second dependent load is needed.
 * The refill is speculative: the next byte is always loaded (clamped to the
 * last valid one) and only kept when the state needs it - no mispredictions. */
#define T3_DEC(l, at) do { \
    uint32_t slot = x[l] & T3_MASK; \
    uint32_t e = lut[slot]; \
    out[(at)] = (uint8_t)(e & 3u); \
    x[l] = ((e >> 2) & 0xFFFu) * (x[l] >> T3_K) + slot - (e >> 14); \
    uint32_t need = x[l] < T3_L; \
    const uint8_t *q = p[l] < end[l] ? p[l] : end[l] - 1; \
    uint32_t byte = *q; \
    x[l] = need ? ((x[l] << 8) | byte) : x[l]; \
    p[l] += need; \
} while (0)

/* Decode the block whose header starts at `o`. Returns 0 and the next offset,
 * or a negative error. `out` must hold T3_BLOCK symbols. */
static int t3_decode_at(const uint8_t *in, size_t in_len, size_t o, uint8_t *out,
                        uint32_t *bn_out, size_t *next_o) {
    if (in_len - o < T3_HDR) return -3;
    uint32_t bn = t3_get_u32(in + o);
    if (bn == 0 || bn > T3_BLOCK) return -4;
    o += 4;
    uint16_t freq[T3_NS];
    uint32_t cum[T3_NS], sum = 0;
    for (uint32_t s = 0; s < T3_NS; s++) {
        freq[s] = (uint16_t)((uint32_t)in[o] | ((uint32_t)in[o + 1] << 8));
        o += 2;
        if (freq[s] == 0) return -4;
        cum[s] = sum;
        sum += freq[s];
    }
    if (sum != T3_L) return -4;
    uint32_t x[T3_LANES], plen[T3_LANES];
    for (uint32_t l = 0; l < T3_LANES; l++) { x[l] = t3_get_u32(in + o); o += 4; }
    for (uint32_t l = 0; l < T3_LANES; l++) { plen[l] = t3_get_u32(in + o); o += 4; }
    const uint8_t *p[T3_LANES], *end[T3_LANES];
    uint32_t lut[T3_L];
    t3_lut(freq, cum, lut);
    for (uint32_t l = 0; l < T3_LANES; l++) {
        if (x[l] < T3_L || x[l] >= T3_BL || plen[l] > in_len - o) return -5;
        p[l] = in + o;
        end[l] = p[l] + plen[l];
        o += plen[l];
    }
    size_t i = 0;
    for (; i + T3_LANES <= bn; i += T3_LANES) {
        T3_DEC(0, i + 0); T3_DEC(1, i + 1); T3_DEC(2, i + 2); T3_DEC(3, i + 3);
    }
    for (; i < bn; i++) {
        size_t l = i & (T3_LANES - 1);
        uint32_t slot = x[l] & T3_MASK;
        uint32_t e = lut[slot];
        out[i] = (uint8_t)(e & 3u);
        x[l] = ((e >> 2) & 0xFFFu) * (x[l] >> T3_K) + slot - (e >> 14);
        uint32_t need = x[l] < T3_L;
        const uint8_t *q = p[l] < end[l] ? p[l] : end[l] - 1;
        uint32_t byte = *q;
        x[l] = need ? ((x[l] << 8) | byte) : x[l];
        p[l] += need;
    }
    for (uint32_t l = 0; l < T3_LANES; l++) {
        if (x[l] != T3_L) return -7; /* integrity: every lane starts at L */
        if (p[l] != end[l]) return -8; /* trailing payload bytes */
    }
    *bn_out = bn;
    *next_o = o;
    return 0;
}

size_t xeno_t3_bound(size_t n) {
    return 8 + n + ((n + T3_BLOCK - 1) / T3_BLOCK + 1) * (T3_HDR + 32);
}

size_t xeno_t3_pack(const uint8_t *trits, size_t n, uint8_t *out) {
    size_t o = 4;
    memcpy(out, "XT3\2", 4);
    t3_put_u32(out + o, (uint32_t)n);
    o += 4;
    for (size_t b0 = 0; b0 < n; b0 += T3_BLOCK) {
        size_t bn = n - b0 < T3_BLOCK ? n - b0 : T3_BLOCK;
        uint32_t cnt[T3_NS] = {0};
        for (size_t i = 0; i < bn; i++) cnt[trits[b0 + i]]++;
        uint16_t freq[T3_NS];
        uint32_t cum[T3_NS];
        t3_norm(cnt, (uint32_t)bn, freq);
        t3_cum(freq, cum);
        size_t lane_cap = bn / T3_LANES + 8; /* at most one renorm byte per symbol */
        uint8_t *sc = malloc(lane_cap * T3_LANES);
        size_t lane_off[T3_LANES];
        uint32_t x[T3_LANES];
        if (!sc) return 0;
        for (size_t l = 0; l < T3_LANES; l++) {
            lane_off[l] = (l + 1) * lane_cap; /* each lane writes backwards in its region */
            x[l] = T3_L;
        }
        for (size_t i = bn; i-- > 0;) {
            size_t l = i & (T3_LANES - 1);
            uint32_t s = trits[b0 + i], f = freq[s], c = cum[s];
            while (x[l] >= (f << T3_RB)) { sc[--lane_off[l]] = (uint8_t)(x[l] & 0xFF); x[l] >>= 8; }
            x[l] = (x[l] / f) * T3_L + (x[l] % f) + c;
        }
        t3_put_u32(out + o, (uint32_t)bn); o += 4;
        for (uint32_t s = 0; s < T3_NS; s++) { out[o++] = (uint8_t)freq[s]; out[o++] = (uint8_t)(freq[s] >> 8); }
        for (size_t l = 0; l < T3_LANES; l++) { t3_put_u32(out + o, x[l]); o += 4; }
        for (size_t l = 0; l < T3_LANES; l++) { t3_put_u32(out + o, (uint32_t)((l + 1) * lane_cap - lane_off[l])); o += 4; }
        for (size_t l = 0; l < T3_LANES; l++) {
            size_t plen = (l + 1) * lane_cap - lane_off[l];
            memcpy(out + o, sc + lane_off[l], plen);
            o += plen;
        }
        free(sc);
    }
    return o;
}

int xeno_t3_unpack(const uint8_t *in, size_t in_len, uint8_t *trits, size_t n) {
    if (in_len < 8 || memcmp(in, "XT3\2", 4) != 0) return -1;
    if (t3_get_u32(in + 4) != n) return -2;
    size_t o = 8;
    for (size_t b0 = 0; b0 < n;) {
        uint32_t bn;
        size_t next;
        int rc = t3_decode_at(in, in_len, o, trits + b0, &bn, &next);
        if (rc != 0) return rc;
        if (bn > n - b0) return -4;
        b0 += bn;
        o = next;
    }
    return (int)o - (int)in_len; /* 0 means the whole input was consumed */
}

/* --------------------- random access: decode one block -------------------- */

int xeno_t3_index(const uint8_t *in, size_t in_len, t3_index *idx) {
    idx->blocks = NULL;
    idx->n_blocks = 0;
    idx->total_n = 0;
    if (in_len < 8 || memcmp(in, "XT3\2", 4) != 0) return -1;
    uint32_t total = t3_get_u32(in + 4);
    size_t o = 8, cap = 0, seen = 0;
    while (o < in_len) {
        if (in_len - o < T3_HDR) { xeno_t3_index_free(idx); return -3; }
        uint32_t bn = t3_get_u32(in + o);
        uint32_t sum = 0;
        for (uint32_t s = 0; s < T3_NS; s++) {
            uint32_t f = (uint32_t)in[o + 4 + 2 * s] | ((uint32_t)in[o + 5 + 2 * s] << 8);
            if (f == 0) { xeno_t3_index_free(idx); return -4; }
            sum += f;
        }
        if (sum != T3_L || bn == 0 || bn > total - seen || bn > T3_BLOCK) { xeno_t3_index_free(idx); return -4; }
        uint32_t x0 = t3_get_u32(in + o + 4 + T3_NS * 2);
        if (x0 < T3_L || x0 >= T3_BL) { xeno_t3_index_free(idx); return -5; }
        uint32_t pay = 0;
        for (uint32_t l = 0; l < T3_LANES; l++) {
            uint32_t pl = t3_get_u32(in + o + 4 + T3_NS * 2 + 4 * T3_LANES + 4 * l);
            if (pl > in_len - o) { xeno_t3_index_free(idx); return -3; }
            pay += pl;
        }
        if (pay > in_len - o - T3_HDR) { xeno_t3_index_free(idx); return -3; }
        if (idx->n_blocks == cap) {
            cap = cap ? cap * 2 : 64;
            t3_block_ref *nb = realloc(idx->blocks, cap * sizeof *nb);
            if (!nb) { xeno_t3_index_free(idx); return -9; }
            idx->blocks = nb;
        }
        idx->blocks[idx->n_blocks].hdr_off = o;
        idx->blocks[idx->n_blocks].n = bn;
        idx->n_blocks++;
        seen += bn;
        o += T3_HDR + pay;
    }
    if (o != in_len || seen != total) { xeno_t3_index_free(idx); return -2; }
    idx->total_n = total;
    return 0;
}

void xeno_t3_index_free(t3_index *idx) {
    free(idx->blocks);
    idx->blocks = NULL;
    idx->n_blocks = 0;
}

int xeno_t3_decode_block(const uint8_t *in, size_t in_len, const t3_index *idx,
                         size_t block, uint8_t *out) {
    if (block >= idx->n_blocks) return -10;
    uint32_t bn;
    size_t next;
    return t3_decode_at(in, in_len, idx->blocks[block].hdr_off, out, &bn, &next);
}

/* Fused decode + dot: every symbol is decoded straight into a register and
 * multiplied by the activation at the same index - the weights are never
 * materialised in memory. `acc` is added to. Four per-lane partial sums are
 * combined in lane order (the same order a two-step decode-then-dot uses), so
 * the result is bit-identical to the reference. */
int xeno_t3_gemv(const uint8_t *in, size_t in_len, const t3_index *idx, size_t block,
                 const float val[T3_NS], const float *act, float *acc) {
    if (block >= idx->n_blocks) return -10;
    size_t o = idx->blocks[block].hdr_off;
    uint32_t bn = idx->blocks[block].n;
    if (in_len - o < T3_HDR) return -3;
    o += 4;
    uint16_t freq[T3_NS];
    uint32_t cum[T3_NS], sum = 0;
    for (uint32_t s = 0; s < T3_NS; s++) {
        freq[s] = (uint16_t)((uint32_t)in[o] | ((uint32_t)in[o + 1] << 8));
        o += 2;
        if (freq[s] == 0) return -4;
        cum[s] = sum;
        sum += freq[s];
    }
    if (sum != T3_L) return -4;
    uint32_t x[T3_LANES], plen[T3_LANES];
    for (uint32_t l = 0; l < T3_LANES; l++) { x[l] = t3_get_u32(in + o); o += 4; }
    for (uint32_t l = 0; l < T3_LANES; l++) { plen[l] = t3_get_u32(in + o); o += 4; }
    const uint8_t *p[T3_LANES], *end[T3_LANES];
    uint32_t lut[T3_L];
    t3_lut(freq, cum, lut);
    for (uint32_t l = 0; l < T3_LANES; l++) {
        if (x[l] < T3_L || x[l] >= T3_BL || plen[l] > in_len - o) return -5;
        p[l] = in + o;
        end[l] = p[l] + plen[l];
        o += plen[l];
    }
    float part[T3_LANES] = {0, 0, 0, 0};
    size_t i = 0;
#define T3_DEC_DOT(l, at) do { \
    uint32_t slot = x[l] & T3_MASK; \
    uint32_t e = lut[slot]; \
    part[l] += val[e & 3u] * act[(at)]; \
    x[l] = ((e >> 2) & 0xFFFu) * (x[l] >> T3_K) + slot - (e >> 14); \
    uint32_t need = x[l] < T3_L; \
    const uint8_t *q = p[l] < end[l] ? p[l] : end[l] - 1; \
    uint32_t byte = *q; \
    x[l] = need ? ((x[l] << 8) | byte) : x[l]; \
    p[l] += need; \
} while (0)
    for (; i + T3_LANES <= bn; i += T3_LANES) {
        T3_DEC_DOT(0, i + 0); T3_DEC_DOT(1, i + 1); T3_DEC_DOT(2, i + 2); T3_DEC_DOT(3, i + 3);
    }
    for (; i < bn; i++) {
        size_t l = i & (T3_LANES - 1);
        uint32_t slot = x[l] & T3_MASK;
        uint32_t e = lut[slot];
        part[l] += val[e & 3u] * act[i];
        x[l] = ((e >> 2) & 0xFFFu) * (x[l] >> T3_K) + slot - (e >> 14);
        if (x[l] < T3_L) x[l] = (x[l] << 8) | *p[l]++;
    }
#undef T3_DEC_DOT
    for (uint32_t l = 0; l < T3_LANES; l++) {
        if (x[l] != T3_L) return -7;
        if (p[l] != end[l]) return -8;
        *acc += part[l]; /* lane order: the reference combines the same way */
    }
    return 0;
}

/* ------------------------------- self-test ------------------------------- */

#ifndef XENO_T3_NO_MAIN

static uint32_t rng = 12345u;
static uint32_t next_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

static int selftest(void) {
    static const double dists[][4] = {{1 / 3.0, 1 / 3.0, 1 / 3.0, 0.0},
                                      {0.289, 0.422, 0.289, 0.0},  /* measured BitNet mix */
                                      {0.98, 0.01, 0.01, 0.0},     /* near-constant */
                                      {0.0, 1.0, 0.0, 0.0},        /* one symbol only */
                                      {0.289, 0.422, 0.289, 1e-5}}; /* 4th code, i2_s quirk */
    static const size_t sizes[] = {0, 1, 2, 3, 5, 100, T3_BLOCK - 1, T3_BLOCK, T3_BLOCK + 3, 200000};
    int fails = 0;
    for (size_t di = 0; di < sizeof dists / sizeof dists[0]; di++) {
        for (size_t zi = 0; zi < sizeof sizes / sizeof sizes[0]; zi++) {
            size_t n = sizes[zi];
            uint8_t *t = malloc(n ? n : 1), *rt = malloc(n ? n : 1);
            uint8_t *pk = malloc(xeno_t3_bound(n));
            for (size_t i = 0; i < n; i++) {
                double u = (double)next_u32() / 4294967296.0, a = dists[di][0], b = a + dists[di][1];
                double c = b + dists[di][2];
                t[i] = (uint8_t)(u < a ? 0 : u < b ? 1 : u < c ? 2 : 3);
            }
            size_t len = xeno_t3_pack(t, n, pk);
            int rc = xeno_t3_unpack(pk, len, rt, n);
            int bad = rc != 0 || memcmp(t, rt, n) != 0;
            if (!bad && n > T3_BLOCK) { /* random access: every block alone == the full decode */
                t3_index idx;
                if (xeno_t3_index(pk, len, &idx) != 0 || idx.total_n != n
                    || idx.n_blocks != (n + T3_BLOCK - 1) / T3_BLOCK) {
                    bad = 1;
                } else {
                    uint8_t *buf = malloc(T3_BLOCK);
                    /* walk the blocks in a scrambled order to prove true random access */
                    for (size_t k = 0; k < idx.n_blocks && !bad; k++) {
                        size_t blk = (k * 7 + 3) % idx.n_blocks;
                        size_t off = 0;
                        for (size_t j = 0; j < blk; j++) off += idx.blocks[j].n;
                        bad = xeno_t3_decode_block(pk, len, &idx, blk, buf) != 0
                              || memcmp(buf, t + off, idx.blocks[blk].n) != 0;
                    }
                    free(buf);
                }
                xeno_t3_index_free(&idx);
                if (bad) printf("FAIL block-access dist=%zu n=%zu\n", di, n);
            }
            if (!bad && n >= T3_BLOCK) { /* a flipped byte must be rejected or change the output
                                          (the stream has no checksum: the sidecar's sha256 is the guarantee) */
                pk[len / 2] ^= 0x40;
                int rc2 = xeno_t3_unpack(pk, len, rt, n);
                bad = rc2 == 0 && memcmp(t, rt, n) == 0;
                pk[len / 2] ^= 0x40;
            }
            if (bad) {
                printf("FAIL dist=%zu n=%zu rc=%d\n", di, n, rc);
                fails++;
            } else if (n) {
                printf("ok  dist=%zu n=%7zu  %6zu B  %6.4f b/w\n", di, n, len, (double)len * 8 / (double)n);
            }
            free(t); free(rt); free(pk);
        }
    }
    printf(fails ? "SELF-TEST FAILED (%d)\n" : "SELF-TEST PASS\n", fails);
    return fails ? 1 : 0;
}

/* --------------------------------- bench --------------------------------- */

static double now_cpu(void) { return (double)clock() / CLOCKS_PER_SEC; }

static int bench(void) {
    const size_t n = 256u << 20; /* 256M symbols = 64 MiB of i2_s bytes */
    uint8_t *t = malloc(n), *rt = malloc(n), *blk = malloc(T3_BLOCK);
    uint8_t *pk = malloc(xeno_t3_bound(n));
    for (size_t i = 0; i < n; i++) { /* the measured BitNet mix */
        double u = (double)next_u32() / 4294967296.0;
        t[i] = (uint8_t)(u < 0.289 ? 0 : u < 0.711 ? 1 : 2);
    }
    double best_p = 1e9, best_u = 1e9, best_b = 1e9, best_c = 1e9, best_g = 1e9, best_r = 1e9;
    size_t len = 0;
    uint32_t sink = 0;
    uint8_t *dst = malloc(n / 4);
    float *act = malloc(T3_BLOCK * sizeof(float));
    static const float val[T3_NS] = {0.0f, 1.0f, -1.0f, 0.0f};
    for (size_t i = 0; i < T3_BLOCK; i++) act[i] = (float)((int)(next_u32() % 2001) - 1000) / 1000.0f;
    for (int r = 0; r < 3; r++) {
        double t0 = now_cpu();
        for (int k = 0; k < 64; k++) {
            memcpy(dst, t, n / 4); /* the "without codec" baseline */
            sink += dst[(size_t)k * 65536]; /* keeps the copy alive */
        }
        double tc = (now_cpu() - t0) / 64;
        if (tc < best_c) best_c = tc;
        t0 = now_cpu();
        len = xeno_t3_pack(t, n, pk);
        double tp = now_cpu() - t0;
        if (tp < best_p) best_p = tp;
        t0 = now_cpu();
        if (xeno_t3_unpack(pk, len, rt, n) != 0) return 1;
        double tu = now_cpu() - t0;
        if (tu < best_u) best_u = tu;
        t3_index idx;
        if (xeno_t3_index(pk, len, &idx) != 0) return 1;
        t0 = now_cpu();
        for (size_t b = 0; b < idx.n_blocks; b++)
            if (xeno_t3_decode_block(pk, len, &idx, b, blk) != 0) return 1;
        double tb = now_cpu() - t0;
        if (tb < best_b) best_b = tb;
        /* fused decode+dot vs decode-to-buffer then dot, bit-exact */
        t0 = now_cpu();
        float acc_f = 0;
        for (size_t b = 0; b < idx.n_blocks; b++)
            if (xeno_t3_gemv(pk, len, &idx, b, val, act, &acc_f) != 0) return 1;
        double tg = now_cpu() - t0;
        if (tg < best_g) best_g = tg;
        t0 = now_cpu();
        float acc_r = 0;
        for (size_t b = 0; b < idx.n_blocks; b++) {
            if (xeno_t3_decode_block(pk, len, &idx, b, blk) != 0) return 1;
            float part[T3_LANES] = {0, 0, 0, 0};
            for (uint32_t i = 0; i < idx.blocks[b].n; i++) part[i & (T3_LANES - 1)] += val[blk[i]] * act[i];
            for (uint32_t l = 0; l < T3_LANES; l++) acc_r += part[l];
        }
        double tr = now_cpu() - t0;
        if (tr < best_r) best_r = tr;
        if (acc_f != acc_r) { printf("bench: fused GEMV MISMATCH %a %a\n", (double)acc_f, (double)acc_r); return 1; }
        xeno_t3_index_free(&idx);
    }
    if (memcmp(t, rt, n) != 0) { printf("bench: roundtrip MISMATCH\n"); return 1; }
    /* the logical stream is the original i2_s bytes: 4 symbols per byte */
    printf("bench n=%zuM symbols (%.0f MB of i2_s), T3 %.4f b/w, %u lanes, min of 3:\n",
           n >> 20, (double)n / 4 / 1e6, (double)len * 8 / (double)n, T3_LANES);
    printf("  pack        %6.3f s  %7.1f Msym/s  %6.1f MB/s i2_s\n", best_p, n / best_p / 1e6, n / 4 / best_p / 1e6);
    printf("  unpack      %6.3f s  %7.1f Msym/s  %6.1f MB/s i2_s\n", best_u, n / best_u / 1e6, n / 4 / best_u / 1e6);
    printf("  decode/blk  %6.3f s  %7.1f Msym/s  %6.1f MB/s i2_s  (random access, one 64Ki block at a time)\n",
           best_b, n / best_b / 1e6, n / 4 / best_b / 1e6);
    printf("  T3 stream read at decode: %.1f MB/s\n", (double)len / best_b / 1e6);
    printf("  gemv fused  %6.3f s  %7.1f Msym/s  vs two-step %6.3f s  (%.2fx)  bit-exact\n",
           best_g, n / best_g / 1e6, best_r, best_r / best_g);
    printf("  raw read    %6.3f s  %7.1f MB/s i2_s  (baseline, no decode): T3 decode costs %.1fx a raw read\n",
           best_c, (double)n / 4 / best_c / 1e6, best_b / best_c);
    printf("  (checksum %u - the baseline copy is not optimised away)\n", sink);
    free(t); free(rt); free(blk); free(pk); free(dst);
    return 0;
}

/* --------------------------------- CLI ---------------------------------- */

static uint8_t *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = n >= 0 ? malloc(n ? (size_t)n : 1) : NULL;
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); buf = NULL; }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc == 1) return selftest();
    if (argc == 2 && strcmp(argv[1], "bench") == 0) return bench();
    if (argc == 4 && strcmp(argv[1], "pack") == 0) {
        size_t n, len;
        uint8_t *t = read_file(argv[2], &n);
        if (!t) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
        for (size_t i = 0; i < n; i++) if (t[i] > 3) { fprintf(stderr, "not a code at %zu\n", i); return 1; }
        uint8_t *pk = malloc(xeno_t3_bound(n));
        len = xeno_t3_pack(t, n, pk);
        FILE *f = fopen(argv[3], "wb");
        if (!f || fwrite(pk, 1, len, f) != len) { fprintf(stderr, "write failed\n"); return 1; }
        fclose(f);
        printf("n=%zu packed=%zu (%.4f b/w) -> %s\n", n, len, n ? (double)len * 8 / (double)n : 0.0, argv[3]);
        return 0;
    }
    if (argc == 4 && strcmp(argv[1], "unpack") == 0) {
        size_t len;
        uint8_t *in = read_file(argv[2], &len);
        if (!in || len < 8) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
        size_t n = t3_get_u32(in + 4);
        uint8_t *t = malloc(n ? n : 1);
        int rc = xeno_t3_unpack(in, len, t, n);
        if (rc != 0) { fprintf(stderr, "unpack failed (%d)\n", rc); return 1; }
        FILE *f = fopen(argv[3], "wb");
        if (!f || fwrite(t, 1, n, f) != n) { fprintf(stderr, "write failed\n"); return 1; }
        fclose(f);
        printf("n=%zu -> %s\n", n, argv[3]);
        return 0;
    }
    fprintf(stderr, "usage: %s [pack|unpack in out | bench]\n", argv[0]);
    return 2;
}

#endif /* XENO_T3_NO_MAIN */
