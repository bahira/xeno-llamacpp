# XENO-T3 in llama.cpp (`ggml-cpu`)

Serves `TQ1_0` weights from a XENO-T3 ternary entropy stream inside
`ggml_compute_forward_mul_mat`, on the model of the BF16 hook in
[`../llama.cpp-bf16/`](../llama.cpp-bf16/README.md).

## What it does

With `XENO_T3=1`, the first `mul_mat` of a `GGML_TYPE_TQ1_0` weight tensor:

1. dequantises every 256-weight sub-block with its scale forced to 1, using
   llama.cpp's own `dequantize_row_tq1_0` (no re-derived bit layout), giving the
   pure trits `{-1, 0, +1}` as codes `0..2`;
2. keeps the real per-256 scales raw (2 bytes each, exactly what `TQ1_0`
   already stores);
3. packs the whole code stream with XENO-T3 (interleaved rANS, ~1.56 b/w) and
   indexes it.

Then each `mul_mat` decodes one 64 KiB block at a time and accumulates
`scale * dot(codes, act)` - the weights are never materialised. Rows are split
across llama.cpp's worker threads (`params->ith/nth`); the hook owns the split.

## Honest expectations

- The dot order differs from the stock AVX2 `vec_dot_tq1_0_q8_K` kernel, so
  logits agree only up to float summation order: verify with perplexity and
  greedy output, not bit-exactness.
- The T3 decoder is ~150x slower than a raw weight read on the runner
  (`docs/TERNARY_ENTROPY_CODEC.md` in this repo), while the stock TQ1_0 kernel
  is memory-bound. Expect a large slowdown; the win is RAM, and even that is
  small: T3 at 1.5627 b/w + raw scales 0.0625 b/w = 1.6252 vs TQ1_0's 1.6875
  (a 3.7 % saving).
- Measured on this machine (see the repo's `docs/VERIFIED.md` when the run is
  recorded): the hook engages, perplexity matches within float noise, tokens/s
  drops.

## Apply

Against llama.cpp `1579b02` (the revision this was developed on):

```sh
cp xeno_t3.c xeno_t3_ggml_hook.c <llama.cpp>/ggml/src/ggml-cpu/
git -C <llama.cpp> apply xeno_t3_ggml.patch
cmake --build build -j --target llama-cli llama-perplexity
XENO_T3=1 ./build/bin/llama-perplexity -m model-tq1_0.gguf -f text.txt
```

`xeno_t3.c` here is the canonical codec of this repo (compiled with
`-DXENO_T3_NO_MAIN` by the patch).

## Files

| File | Purpose |
|---|---|
| `xeno_t3_ggml_hook.c` | The hook: per-tensor T3 stream cache (pthread-mutex guarded), row split across threads, fused block decode + scaled dot. |
| `xeno_t3_ggml.patch` | ggml-cpu dispatch (3 lines in `ggml-cpu.c`) + CMake sources. |
