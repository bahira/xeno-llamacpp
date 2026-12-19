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

`./xeno_t3 bench` (256M symbols of the measured BitNet mix, min of 3) on the
2-core dev laptop - **not citable**: the CI job `ci.yml` runs the same bench on
the runner for authoritative numbers. v2 (4 lanes + packed LUT) vs v1 (1 lane,
search loop), same machine:

```
v2: unpack 234.2 Msym/s | decode/blk 257.6 Msym/s | raw read 6763.7 MB/s -> 105.0x
v1: unpack  73.3 Msym/s | decode/blk  57.2 Msym/s | raw read 5658.7 MB/s -> 395.6x
```

The honest verdict: the decoder is now ~3.5-4.5x faster, but still ~2 orders of
magnitude slower than a plain read of the same weights. An in-place decoder is
a **memory and disk** win (0.78x bytes, bounded peak), not a speed win - fused
decode+dot stays decode-bound. 8 lanes and a vectorised state update were
measured/tried: no gain, because renormalisation stays scalar per lane.

## Honest limits

- No speed claim: the implementation is scalar and single-threaded, and this
  machine is a 2-core laptop - throughput must be measured on CI, not here.
- Three models, all BitNet-style; no other ternary family was measured.
- The entropy upper bound is order-0 with block adaptation; no context model
  was implemented because the measured gain (<= 0.0165) is below its overhead.
- Not yet integrated into a GGUF container for `TQ1_0`: the GGUF sidecar
  (`xeno_gguf.py`, mode `t3`) handles `I2_S` tensors (BitNet.cpp's 2-bit packed
  format); `TQ1_0`'s 5-trit groups would need their own extraction. End-to-end
  proof on BitNet-b1.58-2B-4T: 1,187,801,280 B GGUF -> 1,073,909,760 B sidecar
  (90.41 %), ternary part 521,017,920 -> 406,367,857 B (77.99 %, 1.5599 b/w),
  rebuilt file sha256-identical (`4221b252...`). The overall 90.41 % is limited
  by the model's non-ternary tensors (F32 norms/scales and embeddings stay raw).
- The 4-symbol table costs ~0.0003 b/w on pure ternary vs a 3-symbol one
  (measured in the self-test: 1.5703 with the old 3-symbol table at the same
  distribution).

## Reproduce

```bash
gcc -O3 -march=native -Wall -Wextra -Werror -std=c99 xeno_t3.c -o xeno_t3
./xeno_t3                     # self-test: roundtrip + corruption rejection
./xeno_t3 pack in.trits out.t3 # in.trits: one code 0..3 per byte
./xeno_t3 unpack in.t3 out.trits
```
