// ppl_xeno_q6q8.c - quantize -> dequantize a float32 tensor with the XENO Q6/Q8
// ggml-style types, so the Python side can swap the result into a real model and
// measure perplexity. Not a benchmark of speed: this is the quality path.
//
// Usage: ./ppl_xeno_q6q8 q6|q8 in.f32 out.f32
//   in/out are raw little-endian float32; the count is inferred from the file.
#include "xeno_ggml_types.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s q6|q8 in.f32 out.f32\n", argv[0]); return 2; }
    int use_q6 = argv[1][1] == '6';
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) { perror("in"); return 1; }
    fseek(fi, 0, SEEK_END); long bytes = ftell(fi); fseek(fi, 0, SEEK_SET);
    if (bytes <= 0 || bytes % (long)sizeof(float) || (bytes / sizeof(float)) % QK_XENO) {
        fprintf(stderr, "size %ld is not a multiple of %d floats\n", bytes, QK_XENO);
        return 1;
    }
    long n = bytes / sizeof(float);
    float *w = malloc(bytes), *dq = malloc(bytes);
    uint16_t *bf = malloc((size_t)n * sizeof(uint16_t));
    if (!w || !dq || !bf || fread(w, 4, (size_t)n, fi) != (size_t)n) { fprintf(stderr, "read\n"); return 1; }
    fclose(fi);

    for (long i = 0; i < n; i++) bf[i] = xeno_f32_bf16(w[i]);
    xq_lut L;
    xq_build_lut(&L, bf, (size_t)n);
    fprintf(stderr, "lut:");
    for (int i = 0; i < 16; i++) fprintf(stderr, " %d", L.exp_lut[i]);
    fprintf(stderr, "\n");

    if (use_q6) {
        block_xeno_q6 *q = malloc((size_t)n / QK_XENO * sizeof *q);
        xeno_quantize_row_q6(w, q, n, &L);
        xeno_dequantize_row_q6(q, dq, n, &L);
        free(q);
    } else {
        block_xeno_q8 *q = malloc((size_t)n / QK_XENO * sizeof *q);
        xeno_quantize_row_q8(w, q, n, &L);
        xeno_dequantize_row_q8(q, dq, n, &L);
        free(q);
    }

    double dot = 0, nn = 0, oo = 0, mx = 0;
    for (long i = 0; i < n; i++) {
        double a = dq[i], o = w[i];
        dot += a * o; nn += a * a; oo += o * o;
        if (fabs(a - o) > mx) mx = fabs(a - o);
    }
    fprintf(stderr, "cos=%.6f max|err|=%.4e n=%ld\n", dot / sqrt(nn * oo), mx, n);

    FILE *fo = fopen(argv[3], "wb");
    if (!fo || fwrite(dq, 4, (size_t)n, fo) != (size_t)n) { fprintf(stderr, "write\n"); return 1; }
    fclose(fo);
    free(w); free(dq); free(bf);
    return 0;
}
