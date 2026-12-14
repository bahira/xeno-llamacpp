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

## Not verified here

- **ASAN/UBSAN in local**: impossible with MinGW - `gcc -fsanitize=address,undefined` fails at link with `cannot find -lasan` and `cannot find -lubsan`. Wired in CI (`.github/workflows/ci.yml`).
- **CI itself**: not run on GitHub in this milestone (nothing was pushed); only locally validated that the strict build and the test run, and that the YAML parses.
- **Perplexity of the Q6/Q8 formats** (README: 14.86x / 22.50x vs fp32): not re-measured - no model or tokenizer here.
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
| Q6/Q8 usable for inference (PPL) | NO per README (15-22x blow-up); not re-measured here |
| Lossless GGUF sidecar ratio 66.68 % | UNVERIFIABLE here (no GGUF model) |
