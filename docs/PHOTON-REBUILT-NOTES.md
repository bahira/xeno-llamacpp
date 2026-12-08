# Notes: what PHOTON Rebuilt teaches xeno-llamacpp

Source: [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)
- an independent reconstruction of Fujitsu's PHOTON hierarchical inference
  architecture ([ACL 2026 paper](https://aclanthology.org/2026.acl-long.1778/),
  Yuma Ichikawa / Fujitsu AI Research Institute), published with permission.
- **License: noncommercial, no-fee.** Ideas only - do not copy their code into
  this MIT repo.
- Read: `PHOTON-FORMAT.md`, `runtime/README.md`, `README.md`. Not cloned or
  built (Windows path length, CUDA/ARM64).

## What they do

`shino-engine` converts a GGUF into a `.photon` bundle (the original GGUF
byte-for-byte + a "hierarchy" weight GGUF + runtime config), then a native
worker built against a **pinned llama.cpp revision** runs it. The hierarchy
algorithm itself is not documented in the format; it lives in their calibrated
weights.

## Reusable ideas, in order of value

1. **Sidecar instead of custom GGML types.** They keep the base GGUF untouched
   and put extra planes in a second GGUF inside one container. xeno-llamacpp
   currently registers custom GGML types, which means patching ggml's type
   table and surviving every llama.cpp bump. A sidecar plane + a small load
   patch is less intrusive and easier to keep in sync with upstream.
2. **Container layout** (nearly identical to our `.xnt`): magic, `uint64`
   JSON-header length, UTF-8 JSON metadata, 4 KiB-aligned data region, per-entry
   `offset` (relative to the region) / `size` / `sha256`, and **sha256
   re-verified on cache reuse**, not only on write. Prototyped here in
   `xeno_sidecar.c`.
3. **Worker protocol**: the CLI resolves config, extracts to a cache, passes the
   config on stdin, and the native worker speaks **JSON Lines** (a readiness
   line, one JSON object per request, replies with text + timings). A clean,
   language-agnostic way to drive llama.cpp from a host process.
4. **Pinned llama.cpp revision** + building the worker against matching shared
   libraries (`build.py --llama-source/--llama-lib`) - the workflow to keep our
   worker and custom libs ABI-compatible.
5. **MTP hook**: their hierarchy GGUF may carry low-rank speculative-decoding
   tensors (`photon.mtp_down/up`). That is exactly the kind of "extra plane"
   where a compressed XENO plane could plug in without touching base weights.

## What is not there

No pruning, no bounds, no exact search - nothing for XPv4. Their format is a
container and their engine is a llama.cpp wrapper.

## Prototype in this repo

`xeno_sidecar.c` - pack/unpack with 4 KiB alignment and per-entry sha256, plus a
self-test: roundtrip bit-exact (2 entries) and a corrupted payload is rejected.
It also reads a real GGUF tensor table (no llama.cpp): `./xeno_sidecar model.gguf`
packs the first tensor and reads it back sha256-verified (measured: a 144.6 MB
Q4_K_M `output.weight` roundtrips). Build: `make xeno_sidecar && ./xeno_sidecar`.
