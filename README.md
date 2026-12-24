# XENO for llama.cpp

`GGML_TYPE_XENO_Q6` and `GGML_TYPE_XENO_Q8`: 6- and 8-bit XENO weight formats for
llama.cpp / ggml.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Status

- **CPU reference types: implemented and verified** in
  [`xeno_ggml_types.h`](xeno_ggml_types.h): ggml-style fixed blocks
  (32 weights), type traits, `quantize_row` / `dequantize_row`, and scalar dot
  products, plus an AVX2 Q8 dot. Tested by [`test_xeno_types.c`](test_xeno_types.c).
- **Lossless GGUF sidecar: implemented and verified** in
  [`xeno_gguf.py`](xeno_gguf.py): every `BF16` tensor of a GGUF is packed with
  `xenocodec` (XNS1 tANS-11, bit-exact) and every other tensor is kept raw,
  together with the GGUF prefix (metadata + tensor table) verbatim. Unpacking
  rebuilds the **exact** original GGUF byte for byte and checks the whole-file
  `sha256`. Measured on the Qwen2.5-0.5B-Instruct BF16 GGUF (994,156,608 B):
  sidecar **662,913,024 B (66.68%)**, rebuilt file sha256-identical
  (`fde39737...`) - so llama.cpp's output and perplexity cannot change.
- **Ternary entropy codec: implemented and measured** in [`xeno_t3.c`](xeno_t3.c):
  interleaved rANS (4 lanes) with a packed 4-symbol LUT per 64 Ki block for
  ternary `{-1,0,+1}` payloads (the `TQ1_0` / `i2_s` weight streams). On whole
  BitNet-style GGUFs: **1.5627-1.5874 b/w**, 1.063-1.080x smaller than `TQ1_0`
  (1.6875 b/w) and 1.26-1.28x than the native 2-bit storage, roundtrip
  bit-exact. A fused decode+dot GEMV (`xeno_t3_gemv`) multiplies straight from
  the compressed stream without materialising the weights: bit-exact against
  decode-then-dot, 1.53x faster on the runner. The speed counterpart for
  inference is [`xeno_b243.c`](xeno_b243.c): fixed-rate 5 trits/byte (1.6 b/w)
  with an exact AVX2 dot - 22.8-31.5k Mw/s (4-row) and 43.3-60.4k Mw/s
  (8-row) across runner instances, 5.5-18.5x the f32 dot, for 4 % more bytes
  than TQ1_0. The B2 kernels (2 bits/trit, shift-and-mask digits, 4 rows x 2
  tokens sharing weight loads) are in the same file: bench run `50662735205`
  dotq8 `1.41x`, gemv4q8 `1.62x`, gemv4x2q8 `2.44x` per weight-token vs B243,
  selftest PASS on the runner. Design, entropy measurements and limits:
  [`docs/TERNARY_ENTROPY_CODEC.md`](docs/TERNARY_ENTROPY_CODEC.md).
- **llama.cpp integration: applied and measured in CI.** The patch
  [`integrations/llama.cpp-t3/xeno_t3_ggml.patch`](integrations/llama.cpp-t3/xeno_t3_ggml.patch)
  registers the TQ1_0 dispatch hooks; `t3-llamacpp.yml` clones llama.cpp at the
  pinned revision, applies it, and measures perplexity plus tokens/s with
  `XENO_T3=1`, `XENO_B243=1`, `XENO_B2=1` and the softmax variants on real runs.
  Latest paired numbers are in [`docs/VERIFIED.md`](docs/VERIFIED.md) §8 - B243
  keeps PPL parity (mean ~+0.2 % across runs) with pp16 0.95x and tg8 1.14x
  (run 50566293203). **B2 (2 bits/trit, `XENO_B2=1`) is the speed counterpart**:
  rerun `50665358257` paired same runner pp16 `336.58 ± 4.02` = **1.284x stock**
  (`262.08 ± 15.43`) and tg8 `92.38 ± 1.69` = **1.522x stock** (`60.71 ± 2.67`),
  beating same-run B243 at both; PPL `5335.9548` bit-identical to B243; RAM
  `125.93%` of TQ1_0; batch kernel reuses each weight chunk across 2 tokens
  (prefill) and digits are shift-and-mask instead of the mul3 chain. First run
  `50662734908` was invalid (dispatch gate `XENO_B243` only) - fixed in
  `d36965d`, corrected on [#89](https://github.com/bahira/xeno/issues/89).
  Known negatives: AVX-512 zext 0.44x, the 8-row kernel loses in the hook, and
  the SPEAR softmax hook is closed (-2.9 % PPL with `-fa off`, inert under Flash
  Attention).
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

## End-to-end perplexity (measured)

Qwen2.5-0.5B-Instruct, 512 tokens of real English prose, every `Linear` weight
quantized with this repo's codec then dequantized back (`ppl_xeno_q6q8.c` +
`ppl_xeno_q6q8.py`, WSL + Windows Python):

| type | PPL fp32 | PPL quantized | ratio | weight cos |
|---|---:|---:|---:|---:|
| xeno_q8 | 31.387 | 466.387 | **14.86x** | 0.9997 |
| xeno_q6 | 31.387 | 706.148 | **22.50x** | 0.9945 |

High weight cosine is misleading: the per-weight **relative** error is ~2-3%
(Q8) and ~8-11% (Q6), spread uniformly across magnitudes, and it compounds over
24 layers into a 15-22x perplexity blow-up. The LUT also covers only exponents
112-126 on a real tensor, so weights outside that range are coded to zero. These
formats, as designed, are not usable for inference - a quality result that only
the end-to-end test could show.

## Lossless GGUF sidecar

`xeno_gguf.py` is the integration that works today: ggml types need a fixed
`type_size` per block while XENO is a variable-rate codec, so instead of a new
runtime type the GGUF's tensor data is XENO-packed and restored exactly on load.

```bash
python xeno_gguf.py pack   model.gguf model.xenosidecar
python xeno_gguf.py unpack model.xenosidecar rebuilt.gguf   # sha256-verified
```

Measured (Qwen2.5-0.5B-Instruct BF16 GGUF): 994,156,608 B -> 662,913,024 B
sidecar (66.68%; BF16 payload 66.40%), rebuilt GGUF bit-identical.

## Honest limits

- The **Q6/Q8 formats** are lossy: they approximate weights, they are not a
  lossless codec. The **sidecar is lossless** (bit-exact rebuild verified).
- No llama.cpp patch ships in a llama.cpp release: the integration lives as the
  patch in `integrations/llama.cpp-t3/` and is only exercised by this repo's CI
  against the pinned revision. The Q6/Q8 perplexity above is measured by
  swapping dequantized weights in PyTorch, not by running llama.cpp, and there
  is no VRAM comparison against `Q6_K` / `Q8_0`.
- The measured perplexity (15-22x) says these Q6/Q8 designs are not yet usable
  for inference; the lossiness needs to drop before any integration.
- The sidecar decompresses on load: it saves disk/transfer bytes, it does not
  compute in the compressed domain, and its ratio is measured on one model only.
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

## DGX Spark CUDA (`XENO-B243` on `GB10 sm_121`)

Zero-dependency CUDA C++17 base-243 ternary GEMV kernel (`cuda/xeno_b243_cuda.cu`, `1.60 bpp`, `B243_GROUP=160`) with `d_lut243[256][5]` in `__constant__` + `__shared__`, 243/243 host decode self-test, and benchmark shapes `4096×4160`, `8192×8160`, `16384×8160`:

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

## License

MIT.
