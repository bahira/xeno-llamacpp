# XENO for llama.cpp

`GGML_TYPE_XENO_Q6` and `GGML_TYPE_XENO_Q8`: 6- and 8-bit XENO weight formats for
llama.cpp / ggml.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Status

- **CPU reference types: implemented and verified** in
  [`xeno_ggml_types.h`](xeno_ggml_types.h): ggml-style fixed blocks
  (32 weights), type traits, `quantize_row` / `dequantize_row`, and scalar dot
  products, plus an AVX2 Q8 dot. Tested by [`test_xeno_types.c`](test_xeno_types.c).
- **llama.cpp patch: not applied.** llama.cpp is not vendored here, so the type
  is not registered in `ggml`; the header mirrors the ggml contract (block size,
  type size, dequantize, vec_dot) so it can be dropped into a type table.
- **CUDA GEMV: not here** (see [xeno-gpu](https://github.com/bahira/xeno-gpu)).
- The format library is vendored unchanged as
  [`xeno_q6q8.h`](xeno_q6q8.h) (from XENO-2765 `usecases/xeno_q6q8`, SHA-256
  `79E3A492...1E3F6`).
- **Sidecar container prototype**: [`xeno_sidecar.c`](xeno_sidecar.c) packs
  payloads with 4 KiB alignment and per-entry sha256, re-verifying on read
  (roundtrip bit-exact, corruption rejected). It also reads a real GGUF tensor
  table without llama.cpp and roundtrips the first tensor sha256-verified (a
  144.6 MB Q4_K_M `output.weight` measured). Rationale and what was borrowed
  from PHOTON Rebuilt: [`docs/PHOTON-REBUILT-NOTES.md`](docs/PHOTON-REBUILT-NOTES.md).

## Layout

32 weights per block:

| type | block | bytes | bits/weight |
|---|---|---:|---:|
| `xeno_q6` | `uint8 sm2[8] + uint16 exp[8]` | 24 | 6.0 |
| `xeno_q8` | `uint8 qs[32]` | 32 | 8.0 |

The 16-byte exponent LUT is per tensor and is passed to every function.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

64 Ki synthetic weights with a realistic exponent spread:

| check | result |
|---|---|
| Q6 cosine / max abs error | 0.993487 / 3.12e+01 |
| Q8 cosine / max abs error | 0.999590 / 8.11e+00 |
| Q6 packing deterministic | yes |
| Q6 dot vs dequantized reference | rel. 9.2e-07 |
| Q8 dot vs dequantized reference | rel. 3.6e-08 |
| Q8 AVX2 dot vs scalar | rel. 9.0e-07 |

Clean under ASan + UBSan. The large absolute errors are on the biggest
exponents: Q6 keeps one mantissa bit, so a value near 128 can be off by ~25%.
That is the format's lossiness, not a decode bug (decode is exact and
deterministic).

## Honest limits

- The format is **lossy**: it approximates weights, it is not a lossless codec.
- No llama.cpp patch exists: nothing here changes a real model or measures
  perplexity/VRAM against `Q6_K` / `Q8_0`.
- The dot products take F32 activations. Quantizing activations to XENO Q8 would
  need the LUT to cover the activation exponents, which is a design question the
  reference does not settle.
- The Q6 dot has no AVX2 kernel yet.

## Build and run

Linux or WSL (POSIX, AVX2 + BMI2):

```bash
gcc -O3 -march=native -mbmi2 test_xeno_types.c -o test_xeno_types -lm
./test_xeno_types
```

Exits 0 when every check passes.

## License

MIT.
