# XENO hooks in llama.cpp (`ggml-cpu`)

Two hooks serve `TQ1_0` weights from a XENO stream inside
`ggml_compute_forward_mul_mat`, on the model of the BF16 hook in
[`../llama.cpp-bf16/`](../llama.cpp-bf16/README.md):

| hook | env | format | measured (CI) |
|---|---|---|---|
| `xeno_t3_ggml_hook.c` | `XENO_T3=1` | entropy stream (1.56 b/w) | pp16 0.036x, tg8 0.153x of stock, 49.1 % RAM |
| `xeno_b243_ggml_hook.c` | `XENO_B243=1` | fixed-rate SIMD stream (1.6 b/w) | PPL parity, pp16 0.95x, tg8 1.14x of stock (run 50566293203); see docs/VERIFIED.md |

Both repack a `GGML_TYPE_TQ1_0` tensor once (llama.cpp's own
`dequantize_row_tq1_0` with the scale forced to 1 gives the trits; the real
scales stay raw) and decode straight into the dot.

## The B243 scale alignment

A B243 group is 160 weights, a TQ1_0 scale covers 256. The hook accumulates
exact integer products **per 32-wide digit plane** and applies a scale block's
scale once per 8 planes (8 x 32 = 256), so every scale is applied exactly once
without realigning the stream. The activation is quantised to int8 per
256-block (the `q8_K` convention).

## Honest expectations

- The dot order differs from the stock AVX2 `vec_dot_tq1_0_q8_K` kernel, so
  logits agree only up to float summation order: verify with perplexity and
  greedy output, not bit-exactness.
- The T3 decoder is ~150x slower than a raw weight read on the runner; B243's
  4-row int8 kernel measured 1.03x (pp16) and 1.50x (tg8) of llama.cpp's stock
  `vec_dot_tq1_0_q8_K` kernel in the same run (50562706046), at 104 % of its
  RAM - a speed win, not a size one.

## Apply

Against llama.cpp `1579b02` (the revision this was developed on):

```sh
cp xeno_t3.c xeno_b243.c xeno_t3_ggml_hook.c xeno_b243_ggml_hook.c <llama.cpp>/ggml/src/ggml-cpu/
git -C <llama.cpp> apply xeno_t3_ggml.patch
cmake --build build -j --target llama-cli llama-perplexity llama-bench
XENO_B243=1 ./build/bin/llama-bench -m model-tq1_0.gguf -p 16 -n 8
```

`xeno_t3.c` / `xeno_b243.c` here are the canonical codecs of this repo (compiled
with `-DXENO_T3_NO_MAIN` / `-DXENO_B243_NO_MAIN` by their hooks).

## Files

| File | Purpose |
|---|---|
| `xeno_t3_ggml_hook.c` | T3 hook: per-tensor stream cache (pthread-mutex guarded), row split across threads, fused block decode + scaled dot. |
| `xeno_b243_ggml_hook.c` | B243 hook: per-tensor stream + raw scales, int8 activation, per-plane partial sums. |
| `xeno_t3_ggml.patch` | ggml-cpu dispatch (both hooks) + CMake sources. |
