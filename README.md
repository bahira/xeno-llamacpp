# XENO for llama.cpp

`GGML_TYPE_XENO_Q6` and `GGML_TYPE_XENO_Q8`: 6- and 8-bit XENO weight formats for
llama.cpp / ggml.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Status: not implemented

Nothing is built here yet. This repository is the home for the integration when
it lands. What exists today:

- The **format library** (header-only C) is [xeno-q6q8](https://github.com/bahira/xeno-q6q8):
  Q6 packs four weights into one `sm2` byte plus a `uint16` exponent code; Q8 is
  `[code:4 | sign:1 | mant3:3]` per weight. Decode is exact and deterministic;
  the format itself is lossy.
- The **CUDA GEMV** for Q6/Q8 was prototyped in the Codex v3.0 notebook and is
  not extracted yet (see [xeno-gpu](https://github.com/bahira/xeno-gpu)).
- Real-model JSON: Q6 `cos=0.990750`, Q8 `cos=0.995779` on Qwen2.5-0.5B `down_proj`.

## Plan

1. Add `GGML_TYPE_XENO_Q6/Q8` to `ggml` (type traits, size, dequantize).
2. Reference CPU dot product, then the AVX2 kernel.
3. CUDA `dequantize_mul_mat_vec`.
4. Compare perplexity and VRAM against `Q6_K` / `Q8_0`.

## Honest limits

- The format is **lossy**: it approximates weights, it is not a lossless codec.
- No llama.cpp patch exists yet; this README is the only content.

## License

MIT.
