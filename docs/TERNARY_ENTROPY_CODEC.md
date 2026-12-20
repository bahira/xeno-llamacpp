# XENO-T3: ternary entropy codec

A lossless entropy codec for ternary weights `{-1, 0, +1}` (BitNet-style models,
GGUF `TQ1_0`/`i2_s` payloads). It is the first XENO ternary codec that beats
`TQ1_0`, because it is the first one that codes at the measured entropy instead
of a fixed radix.

Implementation: [`xeno_t3.c`](../xeno_t3.c) (`./xeno_t3` runs the self-test).

## Why entropy, not base-243

Fixed-radix packings are blind to the weight distribution:

| packing | bits/weight |
|---|---:|
| native GGUF 2-bit (`i2_s`) | 2.0 |
| GGUF `TQ1_0` (52 B payload + 2 B scale per 256) | 1.6875 (payload 1.625) |
| FOULEK-243 (5 trits/byte) | 1.6 |
| iid entropy of the models below | 1.55-1.58 |

The ternary stream is near-iid, and its entropy is below every fixed packing.
Measured on the packed U8 tensors of the three local BitNet-style GGUFs
(`gguf-py`, `ternary_entropy_probe.py`):

| model | H0 | H1 (prev symbol) | H0 per row |
|---|---:|---:|---:|
| BitNet-b1.58-2B-4T | 1.5553 | 1.5483 | 1.5388 |
| Falcon3-1B-Instruct-1.58bit | 1.5801 | 1.5798 | - |
| Falcon-E-1B-Instruct (i2_s) | 1.5645 | 1.5641 | - |

An order-1 context buys 0.004-0.007 b/w and per-row tables buy 0.0165 b/w -
both smaller than their own table overhead. What does pay is adapting the
table per block: the per-64Ki-block entropy is 1.5506 on BitNet-2B (vs 1.5553
global), because rows with different zero fractions are coded separately.

## Design

Static rANS, one 4-symbol table per 64 Ki-symbol block:

- `L = 2048` (11-bit), byte renormalisation, state `x` in `[L, 256*L)`.
- Alphabet of 4 codes: true ternary uses 3; the 4th code exists at ~3e-6
  frequency in real `i2_s` GGUFs (5 occurrences in a 1.6M-symbol tensor) and is
  kept so any packed stream round-trips.
- No context model (measured: it does not pay).
- **4 interleaved lanes**: symbol `i` is coded in lane `i % 4`, each lane with
  its own rANS state and byte stream, so the decoder runs 4 dependency chains
  in parallel. 8 lanes measured no faster (the chain is no longer the limit).
- **Packed slot LUT** (2048 u32 per block): each entry holds
  `sym | freq << 2 | cum << 14`, so one load gives the whole state update -
  no second dependent lookup of `freq`/`cum`.
- Symbols come from the caller as bytes `0..3`, one code per byte.
- **Fused decode+dot** (`xeno_t3_gemv`): the symbol goes from the LUT straight
  into a multiply-accumulate with the activation - the weights are never
  materialised in memory. Bit-exact against decode-then-dot (same per-lane
  accumulation order), 1.53x faster on the runner (run 50537931173).

## Format

```text
"XT3\2" | u32 total_n | blocks
block:  u32 n | u16 freq[4] (sum 2048) | u32 state[4] | u32 len[4] | payloads
```

The decoder re-checks `sum(freq) == 2048`, the state range, `x == L` after the
last symbol of every lane (the encoder starts at `L`) and that each payload is
fully consumed. There is no embedded checksum by design: a flipped payload byte
is rejected by these checks in the common case, and otherwise changes the
output - the sidecar's per-entry sha256 is the guarantee (the self-test asserts
a flip is never silently identical, measured: rejected on the exact test
vectors for all but one distribution, where the output differs).

Random access: `xeno_t3_index` parses the block table once (24 B per 64 Ki-symbol
block) and `xeno_t3_decode_block` decodes any single block on demand into a
caller buffer - no full-stream materialisation. The self-test proves it by
decoding every block of every multi-block vector in a scrambled order and
comparing each with the full decode. The GGUF sidecar's unpack uses the same
principle at the file level: it reads the sidecar entry by entry and hashes in
chunks, so its peak is one tensor, not the whole file (measured on BitNet-2B:
665.4 MB peak for a 1073.9 MB sidecar).

## Results

Whole-model measurement over every packed ternary tensor of the local GGUFs
(`t3_whole.py`):

| model | symbols | H0/block | XENO-T3 | vs TQ1_0 | vs i2_s 2-bit | vs FOULEK-243 |
|---|---:|---:|---:|---:|---:|---:|
| BitNet-2B | 2084.1M | 1.5506 | **1.5627** | 1.080x | 1.280x | 1.024x |
| Falcon3-1B | 1132.5M | 1.5762 | **1.5874** | 1.063x | 1.260x | 1.008x |
| Falcon-E-1B | 1585.5M | 1.5608 | **1.5728** | 1.073x | 1.272x | 1.017x |

The codec sits ~0.011-0.012 b/w above the per-block empirical entropy: block
header (44 B for 4 lanes), 4 lane states and byte rounding. On an exact
synthetic distribution with `H = 1.5` bits exactly (`p = .25/.5/.25`),
65 536 symbols pack to 12 345 B against an ideal 12 312 B (H + header).

Compared with `TQ1_0` the gain is 6.3-8.0 % on the ternary payload alone.
`TQ1_0` also stores a 2-byte scale per 256 weights (0.0625 b/w) which XENO-T3
does not replace - a full integration would keep the scales raw or code them
separately.

## Speed

`./xeno_t3 bench` (256M symbols of the measured BitNet mix, min of 3). Runner
numbers from `bench.yml` run **50537931173** (xeno-llamacpp; the runner is a
shared VM, so ranges and within-run ratios are what to quote):

| | v1 | v2 (4 lanes + packed LUT) |
|---|---:|---:|
| unpack | 165.2 Msym/s | **~700 Msym/s** |
| decode one block at a time | 172.7 Msym/s | **~696 Msym/s** |
| raw read baseline | 17.8 GB/s | ~26 GB/s |
| decode cost vs raw read | 412.7x | **~149x** |

Fused decode+dot (`xeno_t3_gemv`, weights never materialised, bit-exact against
the two-step reference asserted in the bench): **723.6 Msym/s vs 565 Msym/s
two-step, 1.53x** (same run, 3 repeats: 1.53x / 1.53x / 1.53x).

The honest verdict: the decoder is ~4x faster than v1 but still ~2 orders of
magnitude slower than a plain read of the same weights. An in-place decoder is
a **memory and disk** win (0.78x bytes, bounded peak), not a speed win - fused
decode+dot is 1.23-1.53x better than decode-then-dot, but stays decode-bound.
Two hypotheses were tested with a paired A/B (both variants in the same runner
job, `bench.yml`, 3 repeats each): branchless renormalisation is **neutral**
(483-485 Msym/s either way) and 8 lanes is **worse** (348.0 vs 525.9 Msym/s,
-34 %). The scalar 4-lane decoder is at its practical limit; the remaining gap
needs a different format (fixed-rate, SIMD-friendly), not more tuning.

## Fixed-rate alternative: XENO-B243

T3 wins on bytes but is sequential. [`xeno_b243.c`](../xeno_b243.c) is the
speed counterpart: 5 trits per byte (exactly 1.6000 b/w), digits laid out
`n`-major (32 bytes x 5 digit planes = 160 weights, digit plane `n` multiplying a
contiguous 32-wide activation slice - the TQ1_0 ordering).

The byte encoding is the TQ1_0 invariant: the byte is the base-3 value `t` of
the five digits (`d_0` most significant) rescaled to 8 bits,
`b = ceil(256 t / 243)`, and the digits come back by repeated multiply-by-3 in
8-bit lanes (`q_{n+1} = 3 q_n mod 256`, `d_n = (3 q_n) >> 8`). Why: the rescaled
byte is what makes the all-8-bit SIMD extraction exact (mask/shift/avg), the
same trick the native TQ1_0 AVX2 kernel uses; the earlier exact-base-3 encoding
(`b = sum d_n 3^n`) needed 16-bit lanes and division magics - exact too, but
~1.7x the ops per weight. The self-test checks all 243 values x 5 digits
exhaustively (pack -> unpack -> SIMD field), not just the two endpoints.

### Measured kernels (bench.yml runs 50561500235 / 50561819830, runner)

| kernel | run 50561500235 | run 50561819830 |
|---|---:|---:|
| dot AVX2 (f32 act) | 4433.0 | 8791.7 Mw/s |
| gemv2 (f32 act) | 7626.5 | 12164.0 Mw/s |
| gemv4 (f32 act) | 15391.9 | 23972.6 Mw/s |
| dot int8 | 9280.5 | 24350.1 Mw/s |
| gemv2 int8 | 12755.4 | 35624.2 Mw/s |
| gemv4 int8 | **24835.8** | **64255.9 Mw/s** |

The two runs are different runner instances (the whole table moves ~2.6x), so
only within-run ratios are citable: the 4-row int8 kernel is 1.80-1.95x the
2-row one and 5.6-7.3x the f32 1-row dot. Against T3's fused GEMV (~723 Msym/s,
run 50537931173) that is tens of times faster for 2.5 % more bytes (1.6 vs
1.5627 b/w on BitNet-2B). For tokens/s, B243 is the format; T3 stays the
storage one. The 4-row f32 kernel is also 1.57-1.97x the 1-row f32 dot but the
int8 path is what the hook uses.

### int8 activation path

`xeno_b243_quant_act` quantizes the activation to int8 per 256-block (the q8_K
convention) and `xeno_b243_block_sums` gives the per-block sums (`bs`). The
kernel multiplies the digit fields (0..2) by q8 with `maddubs_epi16` and removes
the field's +1 offset per block with `bs`, so the integer sums are exactly the
stock kernel's for the same q8 and block scale; four rows share the q8 loads.
The int64 reference is checked in the self-test (rel 7e-06).

### The B243 hook in llama.cpp

A B243 group is 160 weights but a TQ1_0 scale covers 256 (LCM 1280), so the
hook accumulates per-plane partial sums and applies each 256-block scale
exactly once per 8 planes - plane boundaries are always inside one block since
both are 32-aligned. The hook repacks the TQ1_0 tensors at first use (104.09 %
of the original RAM: f32 scales plus padding to 160-weight groups; TQ1_0 is
already near-optimal at fixed rate, so B243's case is speed, not size).
Measured with `XENO_B243=1` (t3-llamacpp.yml run 50566293203, llama-bench -r 3): PPL 5732.0
vs 5605.6 stock (parity, float summation order), pp16 395.06 vs 414.51 t/s (0.95x),
tg8 93.00 vs 81.54 t/s (1.14x) - parity with the native kernel, not a decisive win;
across five runs tg8 ranges 0.85-1.50x and pp16 0.94-1.03x. See docs/VERIFIED.md
section 8 for the run history.

## Honest limits

- No speed claim: the implementation is scalar and single-threaded, and this
  machine is a 2-core laptop - throughput must be measured on CI, not here.
- Three models, all BitNet-style; no other ternary family was measured.
- The entropy upper bound is order-0 with block adaptation; no context model
  was implemented because the measured gain (<= 0.0165) is below its overhead.
- Not yet integrated into a GGUF container for `TQ1_0`: the GGUF sidecar
  (`xeno_gguf.py`, mode `t3`) handles `I2_S` tensors (BitNet.cpp's 2-bit packed
  format); `TQ1_0`'s 5-trit groups would need their own extraction. End-to-end
  proof on BitNet-b1.58-2B-4T: 1,187,801,280 B GGUF -> 1,074,601,984 B sidecar
  (90.47 %), ternary part 521,017,920 -> 407,088,224 B (78.13 %, 1.5627 b/w),
  rebuilt file sha256-identical (`4221b252...`). The overall 90.47 % is limited
  by the model's non-ternary tensors (F32 norms/scales and embeddings stay raw).
- The 4-symbol alphabet and the 4-lane block header cost ~0.011-0.012 b/w
  above the per-block empirical entropy (measured on the three models above).

## Reproduce

```bash
gcc -O3 -march=native -Wall -Wextra -Werror -std=c99 xeno_t3.c -o xeno_t3
./xeno_t3                     # self-test: roundtrip + corruption rejection
./xeno_t3 pack in.trits out.t3 # in.trits: one code 0..3 per byte
./xeno_t3 unpack in.t3 out.trits
```
