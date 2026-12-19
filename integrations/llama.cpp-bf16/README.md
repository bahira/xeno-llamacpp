> Migrated from `bahira/xeno` `integrations/llama.cpp/` (2026-12-19): xeno-llamacpp is the llama.cpp integration home.
> The hook compiles against the xeno core (`xeno_v3_linear_fwd_rows`), not against this repo - it is kept here as the documented integration pattern. The CUDA files stayed with the GPU work.

<div align="center">

# XENO-BF16 v4 × `llama.cpp` (`ggml-cpu`)

**Bit-Exact Runtime Weight Packing (`75.75%` RAM, `memcmp == 0`) Inside `ggml_compute_forward_mul_mat`**

[![Issue #25](https://img.shields.io/badge/Issue-%2325-blue)](https://github.com/bahira/xeno/issues/25)
[![Audit](https://img.shields.io/badge/Weight%20Audit-169%2F169%20memcmp%20%3D%3D%200-3fb950)](#measured-results)
[![Prefill](https://img.shields.io/badge/pp512%20Parity-96.9%25%20(0.97%C3%97)-58a6ff)](#measured-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

**[XENO Root](../../README.md)** · **[PPL vs GGUF Benchmarks](../../benchmarks/RESULTS_LLAMACPP_VS_XENO.md)** · **[Interactive Hub](https://bahira.github.io/xeno/)**

</div>

Reproducible patch wiring **XENO-BF16 v4** (Mode `0x06` NF12-AVX2 + 64-element compressed sub-block tails + `xeno_v3_linear_fwd_rows` L1-tiled `6×16` AVX2 GEMM) directly into `llama.cpp`'s `ggml_compute_forward_mul_mat` path.

---

## Files

| Artifact | Purpose |
| :--- | :--- |
| [`xeno_ggml_hook.c`](xeno_ggml_hook.c) | Thread-safe runtime hook (`XENO_GGML_BF16=1`, optional `XENO_GGML_VERIFY=1`). Packs every 2D `GGML_TYPE_BF16` weight matrix once (`memcmp == 0`), partitions output rows across `llama.cpp`'s native worker threads (zero OpenMP nesting), and runs `xeno_v3_linear_fwd_rows()` directly from compressed memory. |
| [`xeno_bf16_ggml.patch`](xeno_bf16_ggml.patch) | Minimal 10-line patch against `llama.cpp` commit `756aea7` (`ggml/src/ggml-cpu/ggml-cpu.c` + `CMakeLists.txt`). |

---

## Reproduce

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama-cpp-xeno
cp integrations/llama.cpp/xeno_ggml_hook.c /tmp/llama-cpp-xeno/ggml/src/ggml-cpu/
cp core/bf16/xeno_bf16_v3.{c,h} core/bf16/xeno_container.h core/bf16/xeno_platform.h /tmp/llama-cpp-xeno/ggml/src/ggml-cpu/
git -C /tmp/llama-cpp-xeno apply "$(pwd)/integrations/llama.cpp/xeno_bf16_ggml.patch"

cmake -S /tmp/llama-cpp-xeno -B /tmp/llama-cpp-xeno/build -G Ninja \
  -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /tmp/llama-cpp-xeno/build --parallel --target llama-bench llama-quantize

# Baseline stock BF16
XENO_GGML_BF16=0 /tmp/llama-cpp-xeno/build/bin/llama-bench -m qwen2.5-0.5b-instruct-bf16.gguf -p 512 -n 128 -t 2 -r 3

# Wired XENO-BF16 v4 (with bit-exact memcmp==0 audit on every weight tensor)
XENO_GGML_BF16=1 XENO_GGML_VERIFY=1 /tmp/llama-cpp-xeno/build/bin/llama-bench -m qwen2.5-0.5b-instruct-bf16.gguf -p 512 -n 128 -t 2 -r 3
```

---

## Measured Results

Measured on `llama.cpp` commit `756aea7` (Ubuntu 24.04 `x86_64` `AVX2+FMA`, 2 CPU threads) using `Qwen2.5-0.5B-Instruct` converted to `BF16` GGUF (`1.17 GiB`, `630.17M` params; `169` 2D BF16 weight matrices = `942.16 MiB` raw):

| Path | Compressed Weight RAM | `memcmp == 0` Audit | `pp512` (tok/s) | `tg128` (tok/s) |
| :--- | :--- | :--- | ---: | ---: |
| Stock `llama.cpp` BF16 (`llamafile_sgemm`) | `942.16 MiB` (`100.00%`) | baseline | **`99.97 ± 3.02`** | **`12.86 ± 0.37`** |
| **Wired `llama.cpp` + XENO-BF16 v4** | **`713.66 MiB` (`75.75%`, `-228.50 MiB`)** | **`169/169 PASS` (`0` fails, `65,741` calls)** | **`96.86 ± 6.65` (`0.97×`)** | `5.27 ± 0.59` (`0.41×`) |

### Honest Analysis
- **Weight compression (`-24.25%` lossless):** With the 64-element sub-block tail codec in `xeno_bf16_v3.c`, all 169 real BF16 weight matrices (including `cols = 896` layers) compress row-aligned to **`75.75%`** (`713.66 MiB` vs `942.16 MiB`, `memcmp == 0`).
- **Prefill (`pp512`):** **`96.86 tok/s`** matches stock hand-tuned `llamafile_sgemm` (`99.97 tok/s`, **`96.9%` parity**, within `±1σ`) because the L1-tiled `6×16` AVX2 GEMM amortizes each row decode across 512 tokens.
- **Single-token decode (`tg128`, `batch = 1`, 2 CPU cores):** `5.27 tok/s` vs `12.86 tok/s` (`0.41×`). At `batch = 1` on 2 cores, decoding each compressed row into an L1 FP32 buffer before the FMA dot product is compute-bound (not memory-bandwidth-bound); fused in-register decode-to-FMA and batched speculative verification are needed to surpass raw BF16 on `tg128`.
