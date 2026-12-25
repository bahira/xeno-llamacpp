<div align="center">

# `xeno-llamacpp`

**Lossless `GGUF` Sidecar Compression, `TQ1_0` Ternary `B2`/`B243` Dispatch Hooks & `XENO` Weight Formats for `llama.cpp` / `ggml`**

[![CI](https://github.com/bahira/xeno-llamacpp/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-llamacpp/actions/workflows/ci.yml)
[![t3-llamacpp](https://github.com/bahira/xeno-llamacpp/actions/workflows/t3-llamacpp.yml/badge.svg)](https://github.com/bahira/xeno-llamacpp/actions/workflows/t3-llamacpp.yml)
[![bench](https://github.com/bahira/xeno-llamacpp/actions/workflows/bench.yml/badge.svg)](https://github.com/bahira/xeno-llamacpp/actions/workflows/bench.yml)
[![CUDA Compile](https://github.com/bahira/xeno-llamacpp/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/xeno-llamacpp/actions/workflows/cuda-compile.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Architecture](#architecture)** · **[Status & Measured Results](#status--measured-results)** · **[Lossless GGUF Sidecar](#lossless-gguf-sidecar)** · **[Q6/Q8 Negatives](#end-to-end-perplexity-negative-result-kept)** · **[Build & Run](#build-and-run)** · **[Honest Limits](#honest-limits)**

</div>

---

Lossless `GGUF` sidecar compression (`SHA-256` verified), ternary entropy & speed codecs (`xeno_t3`, `xeno_b243`, `B2`) hooked into `llama.cpp` `TQ1_0`, and reference `GGML_TYPE_XENO_Q6` / `GGML_TYPE_XENO_Q8` block formats (including honest negative perplexity results).

## Architecture

```mermaid
flowchart LR
    GGUF["model.gguf<br/>(BF16 / TQ1_0)"] --> SC["xeno_gguf.py<br/>XNS1 tANS-11 Sidecar<br/>66.68% · SHA-256 identical"]
    GGUF --> PATCH["xeno_t3_ggml.patch<br/>TQ1_0 dispatch hook"]
    PATCH --> T3["XENO_T3=1<br/>1.5627–1.5874 b/w (rANS)"]
    PATCH --> B243["XENO_B243=1<br/>5 trits/byte (1.6 b/w)"]
    PATCH --> B2["XENO_B2=1<br/>2 bits/trit · 1.284× pp16 · 1.522× tg8"]
```

## Status & Measured Results

| Component | Key File(s) | Measured Result | Verification |
| :--- | :--- | :--- | :--- |
| **Lossless `GGUF` sidecar** | [`xeno_gguf.py`](xeno_gguf.py) | `Qwen2.5-0.5B-Instruct` `BF16` (`994,156,608 B`) → **`662,913,024 B` (`66.68%`; `BF16` payload `66.40%`)** | Byte-exact rebuild, `sha256` `fde39737...` identical |
| **Ternary entropy (`xeno_t3`)** | [`xeno_t3.c`](xeno_t3.c) | **`1.5627–1.5874 b/w`** (`1.063–1.080×` smaller than `TQ1_0` `1.6875 b/w`, `1.26–1.28×` vs 2-bit), fused GEMV `1.53×` faster | 4-lane rANS, bit-exact roundtrip |
| **`B243` ternary dot (`XENO_B243=1`)** | [`xeno_b243.c`](xeno_b243.c) | Fixed `5` trits/byte (`1.6 b/w`), `22.8–31.5k Mw/s` (4-row), `43.3–60.4k Mw/s` (8-row), `5.5–18.5×` f32 dot; `llama.cpp` `pp16` `0.95×`, `tg8` `1.14×` | Run `50566293203`, PPL parity (`~+0.2%`) |
| **`B2` fast hook (`XENO_B2=1`)** | [`xeno_b243.c`](xeno_b243.c), [`xeno_t3_ggml.patch`](integrations/llama.cpp-t3/xeno_t3_ggml.patch) | Paired same runner: **`pp16` `336.58 ± 4.02` (`1.284×` stock `262.08 ± 15.43`)**, **`tg8` `92.38 ± 1.69` (`1.522×` stock `60.71 ± 2.67`)**, PPL `5335.9548` bit-identical to `B243`, RAM `125.93%` of `TQ1_0`; kernels `dotq8` `1.41×`, `gemv4q8` `1.62×`, `gemv4x2q8` `2.44×` vs `B243` | Rerun [`50665358257`](https://github.com/bahira/xeno-llamacpp/actions/runs/50665358257) + bench `50662735205` (invalid first run `50662734908` fixed in `d36965d`, [#89](https://github.com/bahira/xeno/issues/89)) |
| **Sidecar container prototype** | [`xeno_sidecar.c`](xeno_sidecar.c) | 4 KiB-aligned per-entry `sha256` (`144.6 MB` `Q4_K_M` `output.weight` roundtrip) | Corruption rejected; design notes in [`docs/PHOTON-REBUILT-NOTES.md`](docs/PHOTON-REBUILT-NOTES.md) |
| **CPU `Q6`/`Q8` reference types** | [`xeno_ggml_types.h`](xeno_ggml_types.h), [`xeno_q6q8.h`](xeno_q6q8.h) | Vendored unchanged (SHA-256 `79E3A492...1E3F6`); tested by [`test_xeno_types.c`](test_xeno_types.c) | ASan + UBSan clean |

Known negatives in the `llama.cpp` hook: `AVX-512 zext` `0.44×`, 8-row kernel loses in the hook, and the `SPEAR` softmax hook is closed (`-2.9%` PPL with `-fa off`, inert under Flash Attention). Design details: [`docs/TERNARY_ENTROPY_CODEC.md`](docs/TERNARY_ENTROPY_CODEC.md) and [`docs/VERIFIED.md`](docs/VERIFIED.md) §8.

## Layout (`xeno_q6` / `xeno_q8`)

32 weights per block (16-byte exponent LUT per tensor):

| Type | Block | Bytes | Bits/weight |
| :--- | :--- | ---: | ---: |
| `xeno_q6` | `uint8 sm2[8] + uint16 exp[8]` | `24` | `6.0` |
| `xeno_q8` | `uint8 qs[32]` | `32` | `8.0` |

Synthetic check (`64 Ki` weights, i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3): `Q6` cosine `0.993487` / max abs err `3.12e+01` / dot rel `9.2e-07`; `Q8` cosine `0.999590` / max abs err `8.11e+00` / dot rel `3.6e-08` (`AVX2` vs scalar rel `9.0e-07`); `Q6` packing deterministic.

### End-to-End Perplexity (Negative Result Kept)

`Qwen2.5-0.5B-Instruct`, 512 tokens of English prose, every `Linear` weight quantized and dequantized (`ppl_xeno_q6q8.c` + `ppl_xeno_q6q8.py`):

| Type | PPL `fp32` | PPL quantized | Ratio | Weight cos |
| :--- | ---: | ---: | ---: | ---: |
| `xeno_q8` | `31.387` | `466.387` | **`14.86×`** | `0.9997` |
| `xeno_q6` | `31.387` | `706.148` | **`22.50×`** | `0.9945` |

High weight cosine is misleading: per-weight relative error (~2–3% `Q8`, ~8–11% `Q6`) compounds over 24 layers into a `15–22×` perplexity blow-up, and the LUT only covers exponents `112–126`. These `Q6`/`Q8` formats are **not usable for inference as designed**.

## Lossless GGUF Sidecar

```bash
python xeno_gguf.py pack   model.gguf model.xenosidecar
python xeno_gguf.py unpack model.xenosidecar rebuilt.gguf   # sha256-verified
```

## Build and Run

```bash
# Linux / WSL (POSIX, AVX2 + BMI2)
gcc -O3 -march=native -mbmi2 test_xeno_types.c -o test_xeno_types -lm
./test_xeno_types
```

### DGX Spark CUDA (`XENO-B243` on `GB10 sm_121`)

Zero-dependency CUDA C++17 base-243 ternary GEMV (`cuda/xeno_b243_cuda.cu`, `1.60 bpp`, `B243_GROUP=160`, `243/243` host decode self-test, shapes `4096×4160`, `8192×8160`, `16384×8160`). CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

## Honest Limits

- The **`Q6`/`Q8` formats** are lossy and produce `15–22×` worse perplexity — not usable for inference as designed. The **sidecar is lossless** (`sha256` bit-exact rebuild).
- No `llama.cpp` patch ships in an upstream `llama.cpp` release; integration lives as a patch exercised by CI against a pinned revision.
- `Q6`/`Q8` perplexity was measured via PyTorch weight swap, not inside `llama.cpp`, with no VRAM comparison against `Q6_K`/`Q8_0`.
- The sidecar decompresses on load (saves disk/transfer bytes, does not compute compressed-domain), measured on one model only.
- Dot products take `F32` activations; `Q6` dot has no `AVX2` kernel yet.
- CUDA GEMV is not here (see `xeno-gpu` / `bahira/xeno` `core/cuda/`).

## XENO 20-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v1.6.0` (`@packed`, `@warp_reduce`, `@kulisch`, `--cuda-graph`, `wasm32`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`AGPL-3.0-only`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`AGPL-3.0-only`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`AGPL-3.0-only`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
