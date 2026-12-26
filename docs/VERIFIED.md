# Verified evidence (registry)

This file records what was **actually run** on the dev machine, with the exact
outputs, and what was not. Any claim missing from this registry must be
considered unverified.

## Environment

- Intel i7-7660U (2 cores / 4 threads), Windows, MinGW-w64 GCC 15.2.0, Python 3.10.4 (+ PyYAML 6.0.3).
- No `make`, no clang, MSVC, cmake, nasm, CUDA, GPUs, nor libasan/libubsan on this machine.
- The Makefile is not usable here (no `make`), so the same flags were passed to `gcc` directly.
- Throughputs (GB/s, tok/s) vary with machine load; ratios, errors and parities are deterministic.

## Reproduction commands

```
gcc -O3 -march=native -mbmi2 -Wall -Wextra test_xeno_types.c -o test_xeno_types.exe -lm && ./test_xeno_types.exe
gcc -O3 -march=native -mbmi2 -Wall -Wextra xeno_sidecar.c  -o xeno_sidecar.exe  -lm && ./xeno_sidecar.exe
```

Equivalent to `make test_xeno_types && ./test_xeno_types` and `make xeno_sidecar` on a machine with `make`.

## 1. `test_xeno_types.c` - Q6/Q8 block types, quantize/dequantize, scalar and AVX2 dots

Build with the Makefile flags (`-O3 -march=native -mbmi2 -Wall -Wextra`), exit code 0:

```
Q6 cos=0.993487 max|err|=3.1244e+01  (24 B/block, 6.0 b/w)  deterministic=yes
Q8 cos=0.999590 max|err|=8.1089e+00  (32 B/block, 8.0 b/w)
dot q6  scalar=4674.948730 ref=4674.953040 rel=9.22e-07
dot q8  scalar=4340.026367 ref=4340.026213 rel=3.55e-08
dot q8  avx2  =4340.022461 vs scalar rel=9.00e-07
ALL CHECKS PASS
```

- Same values as the README table (measured on WSL gcc 13.3): the test is deterministic.
- `max|err|` is large on the biggest exponents by design: Q6 keeps one mantissa bit, so a value near 128 can be off by ~25 %. That is the format's lossiness, not a decode bug.
- Limit: the AVX2 path exists for Q8 only; the Q6 dot is scalar.

### 1b. Strict CI flags (`-O2 -march=native -mbmi2 -Wall -Wextra -Werror`)

Build exit 0 (no warning), run exit 0, last line:

```
ALL CHECKS PASS
```

- Only the last line was captured for this build; the full numeric output above is from the `-O3` build.

## 2. `xeno_sidecar.c` - XENOSC1 container self-test

Build with the Makefile flags, run exit 0:

```
PASS: roundtrip bit-exact (2 entries, 100 + 5000 bytes)
PASS: corrupted payload rejected
```

- The first line proves pack/unpack is bit-exact and the sha256 re-check passes on read; the second proves a single flipped payload byte is rejected.

### 2b. Strict CI flags (`-O2 -march=native -mbmi2 -Wall -Wextra -Werror`)

Build exit 0 (no warning), run exit 0, last line:

```
PASS: corrupted payload rejected
```

## 3. Python tooling (help path only)

`python xeno_gguf.py` with no argument prints its usage/help on stderr and exits non-zero. This is the only Python path exercised here: there is no GGUF model on this machine, so `pack` / `unpack` were not run.

## 4. PPL reproduction (2026-12-19, same machine, MinGW GCC 15.2.0)

`ppl_xeno_q6q8.exe` (mingw build of `ppl_xeno_q6q8.c`, `-O3 -mavx2 -mfma -mbmi2 -Wall -Wextra -Werror`) driven by a local adaptation of `ppl_xeno_q6q8.py` (direct exe, no WSL; the HF cache of Qwen2.5-0.5B-Instruct was repaired by a download). 512 tokens of real paper prose, every `nn.Linear` weight quantized then dequantized back:

```
last tensor: lut: 120 121 119 118 117 122 116 115 114 113 112 111 123 110 109 0
cos=0.994534 max|err|=2.0117e-01 n=136134656
q6: PPL 31.387 -> 706.148  ratio 22.4984x  (169 Linears)
cos=0.999583 max|err|=2.0117e-01 n=136134656
q8: PPL 31.387 -> 466.387  ratio 14.8595x  (169 Linears)
```

- Identical to the README table (31.387 / 706.148 / 466.387): the perplexity blow-up is reproduced exactly, so the README's "not usable for inference" verdict stands.
- The tensor count differs from the README's description only in wording: 169 `nn.Linear` modules are quantized.

## 5. XENO-T3 in the GGUF sidecar (2026-12-19, MinGW GCC 15.2.0)

`xeno_gguf.py pack` / `unpack` on BitNet-b1.58-2B-4T (`I2_S` tensors through the T3 CLI, `xeno_t3.exe` built from `xeno_t3.c`):

```
packed ...ggml-model-i2_s.gguf: 1,187,801,280 B -> sidecar 1,074,601,984 B (90.47%); BF16 payload 0 -> 0 (nan%)
  ternary T3: 210 tensor(s), 521,017,920 B -> 407,088,224 B (78.13%, 1.5627 b/w)
  source sha256 4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162
unpacked ...bitnet.xenosidecar -> ...bitnet.rebuilt.gguf: 1,187,801,280 B, sha256 verified (4221b252fdd5fd25...)
```

- Re-run after the v2 codec (4 interleaved lanes); the v1 run gave 1,073,909,760 B / 77.99 % / 1.5599 b/w.
- The rebuilt GGUF is sha256-identical to the source (`4221B252...C2162`), so this is lossless end to end.
- 1.5627 b/w matches the whole-model measurement (`docs/TERNARY_ENTROPY_CODEC.md`).
- The 90.47 % total is limited by the non-ternary tensors (F32 norms/scales and embeddings stay raw); the ternary payload itself is 78.13 %.

## 6. In-place block decode + streaming sidecar unpack (2026-12-19)

- `xeno_t3_index` / `xeno_t3_decode_block` (in `xeno_t3.c`) give random access to any 64 Ki-symbol block without materialising the stream. The self-test (`./xeno_t3`) decodes every block in scrambled order and compares each with the full decode - `SELF-TEST PASS` with MinGW GCC 15.2.0.
- `xeno_gguf.py unpack` is now streaming: the sidecar is read entry by entry and the GGUF written at each entry's offset, then hashed in 16 MiB chunks. Same BitNet-2B roundtrip as section 5 (v2 codec), sha256 identical (`4221B252...C2162`) with `tracemalloc peak: 665.4 MB (sidecar 1074.6 MB)` - the peak is one tensor plus codec temporaries, not the file size.

## 7. XENO-T3 hooked into llama.cpp (CI run 50542006290, runner)

`t3-llamacpp.yml`: upstream llama.cpp at `1579b02` + `xeno_t3_ggml.patch`, Qwen2.5-0.5B-Instruct fp16 quantized to TQ1_0, 4 threads:

| | stock | XENO_T3=1 |
|---|---:|---:|
| PPL (same 128-token context) | 6833.2130 ± 902.57 | 6920.8721 ± 912.70 |
| pp16 (t/s) | 316.63 ± 0.00 | 11.43 ± 0.00 |
| tg8 (t/s) | 63.22 ± 0.00 | 9.65 ± 0.00 |

- The hook engaged (142-264 `mul_mat` calls through T3) and the RAM report was `[XENO-T3] Packed 24 TQ1_0 tensors: 21.04 MiB -> 10.33 MiB (49.10%)` - better than the 1.5627 b/w average because this small quantized model's ternary distribution is very skewed (many zero weights); the hook stores the scales as f32 (fp16 would save more).
- PPL differs by 1.3 %: the hook sums the dot in a different order than the stock AVX2 kernel - same model, different float rounding, not bit-exact.
- Speed verdict: T3 in llama.cpp is 0.036x (pp16) / 0.153x (tg8) of stock - T3 is a storage/transfer format, not an inference one, until the decoder is vectorised.

## 8. XENO-B243 hooked into llama.cpp (runner)

`t3-llamacpp.yml` with `XENO_B243=1`: the v2 byte encoding (8-bit rescaled base-3, the TQ1_0 invariant), int8 activation per 256-block with its block sums, per-plane partial sums (8 planes per 256 scale block), 4 rows per kernel call.

Headline (run 50566293203, llama-bench `-r 3`, avg ± std):

| | stock | XENO-T3 | XENO-B243 |
|---|---:|---:|---:|
| PPL | 5605.6 | 5821.5 | **5732.0** |
| pp16 (t/s) | 414.51 ± 2.10 | 15.39 ± 0.01 | **395.06 ± 3.40 (0.95x)** |
| tg8 (t/s) | 81.54 ± 24.89 | 13.28 ± 0.03 | **93.00 ± 5.80 (1.14x)** |

Run history - every run with PPL parity; the runner instance changes the absolutes, quote within-run ratios:

| run | hook | pp16 | tg8 |
|---|---|---:|---:|
| 50556152993 | 2 rows, 16-bit digits | - | 0.73x |
| 50557109306 | 2 rows, 16-bit digits | 0.48x | 1.04x |
| 50562706046 | 4 rows, maddubs (`-r 1`) | 1.03x | 1.50x |
| 50564876920 | 8 rows, maddubs (`-r 1`) | 0.94x | 0.85x |
| 50566293203 | 4 rows, maddubs (`-r 3`) | **0.95x** | **1.14x** |

- PPL: B243 differs from stock by -3.0 % to +2.3 % across runs (T3: 0 % to +4.4 %) - float summation order and q8 rounding, no systematic bias (mean ~+0.2 %). Stock PPL itself moves 5605-7067 between runner CPUs.
- pp16 is at parity (0.94-1.03x): prefill is weight-bandwidth-bound and B243 reads the same bytes as TQ1_0 (0.2156 vs 0.211 B/w).
- tg8 is 0.85-1.50x (mean ~1.1x): the kernel wins in isolation but the end-to-end gain is diluted by attention and the non-TQ1_0 tensors.
- 8 rows win the micro-bench (1.92x the 4-row kernel) yet lose in the hook (0.85x) - the hook is the authority, not the micro-bench.
- Kernel side (`bench.yml`): 4-row int8 22802.9-31484.3 Mw/s, 8-row 43314.2-60406.7 Mw/s across runner instances - every row doubling ~1.9x, 5.5-18.5x the f32 1-row dot. The B243 self-test (exhaustive over 243 byte values x 5 digits, plus the per-row weights-scale check) passes in CI.
- AVX-512 negative (run 50570853616, job avx512, Ice Lake runner): the zext 64-lane `gemv8q8_avx512` measured **19211.8 Mw/s = 0.44x the AVX2 gemv8q8** of the same run (43887.8 Mw/s), results bit-identical (selftest cross-check OK) - the zero-extended half wastes lanes and the 512 reduce costs more than doubling buys. Reverted from the hook; the guarded kernel stays in the bench as a measured negative.
- RAM is **104.09 %** of TQ1_0: f32 scales (0.125 b/w) plus padding to 160-weight groups. TQ1_0 is already near-optimal at fixed rate - B243's case is speed, and its measured end-to-end speed is parity, not a win.
- SPEAR softmax hook: PPL with `XENO_SPEAR_SOFTMAX=1` is **identical to stock** (5273.5090 in run 50572937927; 5162.3180 again in run 50575127257 after the hook was rewritten to mirror the stock masked indexing). Root cause: on attention the op is `ggml_soft_max_ext` with a mask and, with Flash Attention on (the AUTO default, and CPU supports FA), the softmax lives inside `FLASH_ATTN_EXT` - `GGML_OP_SOFT_MAX` is never dispatched for attention (only for MoE routing, absent from qwen2.5). The hook cannot engage by construction; the bench deltas (pp16 196.20 vs 169.89) are runner noise (stock std ±38.98).
- SPEAR softmax with `-fa off` (run 50576180841, the only path where the hook engages): stock PPL 5363.5716 vs spear 5516.7163, i.e. **-2.9 % quality for no measured speed gain** - the Pareto exp (MSE 8.182e-9 per element) compounds over 24 layers and loses to ggml's own fast exp. Line closed as a measured negative; the hook stays env-gated in the tree as the experiment record.

## Not verified here

- **ASAN/UBSAN in local**: impossible with MinGW - `gcc -fsanitize=address,undefined` fails at link with `cannot find -lasan` and `cannot find -lubsan`. Wired in CI (`.github/workflows/ci.yml`).
- **CI itself**: not run on GitHub in this milestone (nothing was pushed); only locally validated that the strict build and the test run, and that the YAML parses.
- **Perplexity of the Q6/Q8 formats**: re-measured in section 4 (identical to the README).
- **Lossless GGUF sidecar end-to-end** (README: 994,156,608 B -> 662,913,024 B, 66.68 %, sha256-identical rebuild): not re-run - no GGUF model here.
- **`xeno_sidecar` real-GGUF mode** (`./xeno_sidecar model.gguf`): not run - no GGUF file here.
- **Q6 AVX2 dot kernel**: does not exist in the source.
- **CUDA GEMV**: not in this repository (see xeno-gpu).
- **`CITATION.cff` schema validation**: `cffconvert` is not installed; the file was only parsed as YAML.

## Verdicts

| Item | Verdict |
|---|---|
| Q6/Q8 block sizes and bit rates (24 B / 32 B, 6.0 / 8.0 b/w) | TRUE (measured) |
| Q6 packing deterministic | TRUE (measured) |
| Scalar dot == dot over dequantized weights (Q6/Q8) | TRUE (rel <= 9.3e-07) |
| AVX2 Q8 dot == scalar Q8 dot | TRUE (rel 9.0e-07) |
| Sidecar roundtrip bit-exact + corruption rejected | TRUE (measured) |
| Strict `-Werror` build of both binaries | TRUE (measured locally, GCC 15.2.0) |
| ASAN/UBSAN clean | UNVERIFIABLE locally (CI) |
| Q6/Q8 usable for inference (PPL) | NO: re-measured 22.4984x (Q6) / 14.8595x (Q8) - section 4 |
| Lossless GGUF sidecar ratio 66.68 % | UNVERIFIABLE here (no GGUF model) |

## 9. Qwen3.5-0.8B CPU Pareto & KV-cache quantization (`llama.cpp b13721`, 2026-12-26)

Measured sequentially on 4 vCPU Intel Xeon @ 2.30 GHz (AVX2/FMA/BMI2, `libggml-cpu-haswell.so`, `-t 4 -fa 1 -p 128 -n 64 -r 3`), perplexity on a 2.8 KB technical prose file (`-c 256 --chunks 2`):

| GGUF | Size | `pp128` (t/s) | `tg64` (t/s) | PPL (`eval.txt`) | Coherence (`-no-cnv`) |
|---|---:|---:|---:|---:|---|
| `BF16` | 1.44 GiB | 95.37 ± 2.33 | 15.89 ± 0.36 | 82.5970 ± 17.60 | sharp |
| `Q8_0` | 784.52 MiB | 128.43 ± 5.92 | **29.24 ± 0.25** | **82.8282 ± 17.65 (+0.28 %)** | sharp |
| `Q4_0` | 526.50 MiB | 148.11 ± 0.75 | **33.81 ± 1.15** *(solo: 37.19 ± 0.37)* | 94.2854 ± 20.15 | sharp |
| `Q3_K_S` | 409.88 MiB | 167.76 ± 2.67 | 31.74 ± 1.34 | 112.3620 ± 24.18 | — |
| `UD-Q2_K_XL` | 387.91 MiB | 162.39 ± 1.09 | 28.29 ± 0.28 | 110.2710 ± 23.13 | fluent, imprecise |
| `UD-IQ2_XXS` | 312.10 MiB | **171.26 ± 5.15** | 26.06 ± 0.31 | 321.9372 ± 72.38 | degenerate loop |

Long-context KV-cache quantization (`Q4_0`, `-t 4 -fa 1 -d 4096 -p 128 -n 32 -r 3`):

| KV types (`-ctk` / `-ctv`) | `pp128 @ d4096` (t/s) | `tg32 @ d4096` (t/s) | vs `f16` |
|---|---:|---:|---:|
| `f16` / `f16` | 117.38 ± 4.21 | 24.60 ± 0.37 | 1.00x |
| **`q8_0` / `q8_0`** | 116.30 ± 6.37 | **28.02 ± 0.60** | **+13.9 %** |
| `q4_0` / `q4_0` | 115.48 ± 4.98 | 20.64 ± 0.35 | -16.1 % |

Recommended CPU preset: `Q4_0 -fa 1 -ctk q8_0 -ctv q8_0` for max decode speed, or `Q8_0 -fa 1` for near-lossless perplexity (+0.28 % vs BF16, 1.84x faster decode).

