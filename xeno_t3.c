/*
 * xeno_t3.c - XENO-T3: ternary entropy codec (static rANS, 3-symbol tables).
 *
 * Ternary weights {-1, 0, +1} are near-iid: H0 = 1.5553-1.5801 b/w measured on
 * BitNet-style GGUFs, and an order-1 context gains only 0.004-0.007 b/w
 * (docs/goal/ternary-entropy-codec.md). So the codec is a static rANS with a
 * 3-symbol table (L = 2048) per 64 Ki block: it reaches H0 to within the block
 * header, and no context model is needed.
 *
 * Symbols are bytes 0..2 (one trit per byte). Layout:
 *   "XT3\1" | u32 total_n | blocks
 * block: u32 n | u16 freq[3] (sum 2048) | u32 final_state | u32 len | payload
 * The decoder re-checks the final state (x == L again) and the payload length,
 * so corruption is rejected instead of silently decoded.
 *
 * Build: gcc -O3 -Wall -Wextra -Werror -std=c99 xeno_t3.c -o xeno_t3
 *   ./xeno_t3                       self-test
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
#define T3_HDR (4u + T3_NS * 2u + 8u) /* u32 n + NS*u16 freq + u32 state + u32 len */

typedef struct {
    size_t hdr_off; /* from the stream start */
    size_t pay_off;
    uint32_t pay_len;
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
        if (freq[s] > freq[big]) big = s;
    }
    /* pin the sum to exactly T3_L on the largest symbol: with 3 symbols and a
     * minimum of 1, the largest is at least T3_L - 2 after the shift */
    freq[big] = (uint16_t)((int32_t)freq[big] + ((int32_t)T3_L - (int32_t)sum));
}

size_t xeno_t3_bound(size_t n) {
    return 8 + n * 2 + ((n + T3_BLOCK - 1) / T3_BLOCK + 1) * (T3_HDR + 8);
}

size_t xeno_t3_pack(const uint8_t *trits, size_t n, uint8_t *out) {
    size_t o = 4;
    memcpy(out, "XT3\1", 4);
    t3_put_u32(out + o, (uint32_t)n);
    o += 4;
    for (size_t b0 = 0; b0 < n; b0 += T3_BLOCK) {
        size_t bn = n - b0 < T3_BLOCK ? n - b0 : T3_BLOCK;
        uint32_t cnt[T3_NS] = {0};
        for (size_t i = 0; i < bn; i++) cnt[trits[b0 + i]]++;
        uint16_t freq[T3_NS];
        t3_norm(cnt, (uint32_t)bn, freq);
        uint32_t cum[T3_NS];
        cum[0] = 0;
        for (uint32_t s = 1; s < T3_NS; s++) cum[s] = cum[s - 1] + freq[s - 1];
        uint8_t *sc = malloc(bn * 2 + 8);
        if (!sc) return 0;
        size_t sp = bn * 2 + 8; /* bytes are written backwards, then copied forward */
        uint32_t x = T3_L;
        for (size_t i = bn; i-- > 0;) {
            uint32_t s = trits[b0 + i], f = freq[s], c = cum[s];
            while (x >= (f << T3_RB)) { sc[--sp] = (uint8_t)(x & 0xFF); x >>= 8; }
            x = (x / f) * T3_L + (x % f) + c;
        }
        size_t plen = (bn * 2 + 8) - sp;
        t3_put_u32(out + o, (uint32_t)bn); o += 4;
        for (uint32_t s = 0; s < T3_NS; s++) { out[o++] = (uint8_t)freq[s]; out[o++] = (uint8_t)(freq[s] >> 8); }
        t3_put_u32(out + o, x); o += 4;
        t3_put_u32(out + o, (uint32_t)plen); o += 4;
        memcpy(out + o, sc + sp, plen);
        o += plen;
        free(sc);
    }
    return o;
}

int xeno_t3_unpack(const uint8_t *in, size_t in_len, uint8_t *trits, size_t n) {
    if (in_len < 8 || memcmp(in, "XT3\1", 4) != 0) return -1;
    size_t o = 4;
    if (t3_get_u32(in + o) != n) return -2;
    o += 4;
    for (size_t b0 = 0; b0 < n;) {
        if (in_len - o < T3_HDR) return -3;
        uint32_t bn = t3_get_u32(in + o); o += 4;
        uint32_t freq[T3_NS], cum[T3_NS], sum = 0;
        for (uint32_t s = 0; s < T3_NS; s++) {
            freq[s] = (uint32_t)in[o] | ((uint32_t)in[o + 1] << 8);
            o += 2;
            if (freq[s] == 0) return -4;
            cum[s] = sum;
            sum += freq[s];
        }
        if (sum != T3_L || bn == 0 || bn > n - b0 || bn > T3_BLOCK) return -4;
        uint32_t x = t3_get_u32(in + o); o += 4;
        uint32_t plen = t3_get_u32(in + o); o += 4;
        if (x < T3_L || x >= T3_BL || plen > in_len - o) return -5;
        const uint8_t *p = in + o, *end = p + plen;
        for (uint32_t i = 0; i < bn; i++) {
            uint32_t slot = x & T3_MASK, s = 0;
            while (slot >= cum[s] + freq[s]) s++;
            x = freq[s] * (x >> T3_K) + slot - cum[s];
            while (x < T3_L) {
                if (p >= end) return -6;
                x = (x << 8) | *p++;
            }
            trits[b0 + i] = (uint8_t)s;
        }
        if (x != T3_L) return -7; /* integrity: the encoder starts at L */
        if (p != end) return -8;  /* trailing payload bytes */
        o += plen;
        b0 += bn;
    }
    return (int)o - (int)in_len; /* 0 means the whole input was consumed */
}

/* --------------------- random access: decode one block -------------------- */

int xeno_t3_index(const uint8_t *in, size_t in_len, t3_index *idx) {
    idx->blocks = NULL;
    idx->n_blocks = 0;
    idx->total_n = 0;
    if (in_len < 8 || memcmp(in, "XT3\1", 4) != 0) return -1;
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
        uint32_t x = t3_get_u32(in + o + 4 + T3_NS * 2);
        uint32_t plen = t3_get_u32(in + o + 8 + T3_NS * 2);
        if (sum != T3_L || bn == 0 || bn > total - seen || plen > in_len - o - T3_HDR) {
            xeno_t3_index_free(idx);
            return -4;
        }
        if (x < T3_L || x >= T3_BL) { xeno_t3_index_free(idx); return -5; }
        if (idx->n_blocks == cap) {
            cap = cap ? cap * 2 : 64;
            t3_block_ref *nb = realloc(idx->blocks, cap * sizeof *nb);
            if (!nb) { xeno_t3_index_free(idx); return -9; }
            idx->blocks = nb;
        }
        idx->blocks[idx->n_blocks].hdr_off = o;
        idx->blocks[idx->n_blocks].pay_off = o + T3_HDR;
        idx->blocks[idx->n_blocks].pay_len = plen;
        idx->blocks[idx->n_blocks].n = bn;
        idx->n_blocks++;
        seen += bn;
        o += T3_HDR + plen;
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
    const t3_block_ref *r = &idx->blocks[block];
    if (r->pay_off + r->pay_len > in_len) return -3;
    const uint8_t *h = in + r->hdr_off;
    uint32_t freq[T3_NS], cum[T3_NS], sum = 0;
    for (uint32_t s = 0; s < T3_NS; s++) {
        freq[s] = (uint32_t)h[4 + 2 * s] | ((uint32_t)h[5 + 2 * s] << 8);
        cum[s] = sum;
        sum += freq[s];
    }
    uint32_t x = t3_get_u32(h + 4 + T3_NS * 2);
    if (sum != T3_L || x < T3_L || x >= T3_BL) return -4;
    const uint8_t *p = in + r->pay_off, *end = p + r->pay_len;
    for (uint32_t i = 0; i < r->n; i++) {
        uint32_t slot = x & T3_MASK, s = 0;
        while (slot >= cum[s] + freq[s]) s++;
        x = freq[s] * (x >> T3_K) + slot - cum[s];
        while (x < T3_L) {
            if (p >= end) return -6;
            x = (x << 8) | *p++;
        }
        out[i] = (uint8_t)s;
    }
    if (x != T3_L) return -7;
    if (p != end) return -8;
    return 0;
}

/* ------------------------------- self-test ------------------------------- */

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
    static const size_t sizes[] = {0, 1, 2, 100, T3_BLOCK - 1, T3_BLOCK, T3_BLOCK + 1, 200000};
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
            if (!bad && n >= T3_BLOCK) { /* corruption must be rejected */
                pk[T3_HDR + 8 + 4 + 1] ^= 0x40;
                bad = xeno_t3_unpack(pk, len, rt, n) == 0;
                pk[T3_HDR + 8 + 4 + 1] ^= 0x40;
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
    double best_p = 1e9, best_u = 1e9, best_b = 1e9, best_c = 1e9;
    size_t len = 0;
    uint32_t sink = 0;
    uint8_t *dst = malloc(n / 4);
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
        xeno_t3_index_free(&idx);
    }
    if (memcmp(t, rt, n) != 0) { printf("bench: roundtrip MISMATCH\n"); return 1; }
    /* the logical stream is the original i2_s bytes: 4 symbols per byte */
    printf("bench n=%zuM symbols (%.0f MB of i2_s), T3 %.4f b/w, min of 3:\n",
           n >> 20, (double)n / 4 / 1e6, (double)len * 8 / (double)n);
    printf("  pack        %6.3f s  %7.1f Msym/s  %6.1f MB/s i2_s\n", best_p, n / best_p / 1e6, n / 4 / best_p / 1e6);
    printf("  unpack      %6.3f s  %7.1f Msym/s  %6.1f MB/s i2_s\n", best_u, n / best_u / 1e6, n / 4 / best_u / 1e6);
    printf("  decode/blk  %6.3f s  %7.1f Msym/s  %6.1f MB/s i2_s  (random access, one 64Ki block at a time)\n",
           best_b, n / best_b / 1e6, n / 4 / best_b / 1e6);
    printf("  T3 stream read at decode: %.1f MB/s\n", (double)len / best_b / 1e6);
    printf("  raw read    %6.3f s  %7.1f MB/s i2_s  (baseline, no decode): T3 decode costs %.1fx a raw read\n",
           best_c, (double)n / 4 / best_c / 1e6, best_b / best_c);
    printf("  (checksum %u - the baseline copy is not optimised away)\n", sink);
    free(t); free(rt); free(blk); free(pk); free(dst);
    return 0;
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
    fprintf(stderr, "usage: %s [pack|unpack in out]\n", argv[0]);
    return 2;
}
