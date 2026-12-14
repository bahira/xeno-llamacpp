# Security policy

## Supported versions

Only the latest commit on `main` receives fixes.

| Version | Supported |
|---|---|
| `main` (unreleased, pre-0.1) | yes |

## Reporting a vulnerability

Use GitHub's private reporting: https://github.com/bahira/xeno-llamacpp/security/advisories/new
(or open an issue at https://github.com/bahira/xeno-llamacpp/issues if private reporting is unavailable).
Please do not publish a working exploit before a fix is released.

## Scope

The real attack surface is the C parsing and decoding of untrusted GGUF and
XNS1/sidecar files - not the model quality:

- `xeno_sidecar.c`: the `XENOSC1` container reader (JSON header length, entry
  names, offsets and sizes, per-entry sha256 check) and the GGUF reader
  (metadata string lengths, array counts and element type, tensor count,
  dimensions, offsets, alignment, derived tensor span).
- `xeno_gguf.py`: the Python GGUF parser and the sidecar pack/unpack path.
- `xeno_q6q8.h` / `xeno_ggml_types.h`: the block decoders (exponent-LUT index,
  block counts, `k / QK_XENO` arithmetic).

In scope: memory-safety bugs in these decoders and readers (out-of-bounds read
or write, integer overflow in length/offset/block-count arithmetic, unbounded
allocation, use-after-free), crashes or hangs on malformed GGUF/XNS1 input, and
a malformed file that makes unpack accept corrupted data.

Out of scope: numerical quality - the Q6/Q8 formats are lossy by design and the
perplexity blow-up is documented in the README, not a vulnerability - plus
dot-product accuracy and performance numbers.
