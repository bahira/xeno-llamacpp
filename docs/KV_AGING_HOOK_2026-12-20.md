# XENO-KV aging eviction hook (2026-12-20) - status PENDING CI

Item 20 of `docs/SPEED_BREAKTHROUGH_PLAN_2026-12-20.md`: wire the validated aging
KV policy (C cache `xeno_kvcache DECAY=5`, commit ca8bf7f on bahira/xeno, run
50670274451) into the llama.cpp KV eviction hook and measure tg8/pp16 vs stock on
the same runner.

## Policy (validated online, NOT redesigned here)

- Aging score table per cell: `A_dec[c]`, updated per generated token:
  `A_dec[c] *= gamma` for all cells, then `A_dec[c] += sum_h softmax column mass`
  for the cells attended by the new token's queries (accumulated by the softmax
  observation hook). `gamma` = env `XENO_KV_DECAY_GAMMA`, default 0.85.
- score = `4.5*S_sink + A_dec` raw. NO tail term, NO hard recency R term, NO
  normalization (critical difference from the rejected d85+tail cell, run
  50657105574).
- sink cells: positions < 2 get the 4.5 bonus (`KV_SINK=2`). last 2 resident
  positions are pinned, never evicted.
- evict the lowest-scored cells; ties -> oldest position first. Eviction removes
  cells by position via `seq_rm(-1, p, p+1)` per evicted position; surviving
  positions are untouched; the K-shift graph is skipped entirely when the hook
  evicted cells.
- validated online: decay85 beats spear +0.0094 (keep=128) / +0.0164 (keep=256)
  MEAN cos real v.

## Files

- `integrations/llama.cpp-t3/xeno_kv_aging_hook.c` (new sibling of
  `xeno_spear_softmax_hook.c`): the per-cell mass accumulator + score table
  (`A_dec`), env-gated `XENO_KV_EVICT=1`, default off. Compiled with the
  ggml-cpu flags as C (`gcc -std=c11 -Wall` clean, `-Wextra` clean).
- `integrations/llama.cpp-t3/xeno_t3_ggml.patch`: adds
  - `ggml/src/ggml-cpu/CMakeLists.txt`: compile the new hook.
  - `ggml/src/ggml-cpu/ggml-cpu.c` `GGML_OP_SOFT_MAX` case: observe the softmax
    output AFTER the stock softmax (numerics bit-identical to stock; the hook
    only reads). Existing spear block unchanged; when XENO_SPEAR_SOFTMAX engages
    it returns before the observer, so spear+evict together degrades safely to
    the default shift fallback (`xeno_kv_aging_engaged()==0`).
  - `src/llama-kv-cache.cpp`: the eviction branch (below).
- `.github/workflows/t3-llamacpp.yml`: cp of the hook, paired steps
  (`-fa off` stock baseline already there; new `XENO_KV_EVICT=1` perplexity +
  llama-bench steps, stock `-fa off` bench baseline, grep/cat list additions).

## Insertion points (llama.cpp 1579b02545274244eb159d204218d8dfab37baf0)

- `llama_kv_cache::init_batch` (`src/llama-kv-cache.cpp:777`): when
  `prepare(ubatches)` returns empty and `XENO_KV_EVICT=1` and the observer has
  engaged and `n_stream == 1`: aging step (decay + commit pending mass), then
  evict lowest-scored cells one at a time, retrying `prepare` until it succeeds
  or no evictable cell remains (cap 65536). Marks `g_xeno_evict_pending`.
- `llama_kv_cache::update` `if (do_shift)` branch (`src/llama-kv-cache.cpp:891`):
  when the hook evicted cells this decode, return without the K-shift graph work
  ("skip the shift graph entirely"); positions untouched.
- `llama_kv_cache::prepare`: publishes `xeno_kv_n_cells` (weak-global handshake
  with the hook), decays/commits the aging step on success, resets `A_dec` for
  the cells reused by the ubatch (`sinfo.idxs`).
- `llama_kv_cache::clear`: resets the whole score table.
- eviction scoring lives in `init_batch`'s helper lambda: score
  `4.5*(pos<2) + A_dec[cell]`, pin `pos >= pmax-1` (last 2 resident positions),
  tie -> smallest pos first, remove via `seq_rm(-1, p, p+1)`.

## Flash Attention caveat (which path was instrumented, and why)

With Flash Attention on CPU (the AUTO default) the attention softmax lives inside
`FLASH_ATTN_EXT` and `GGML_OP_SOFT_MAX` is never dispatched for attention
(docs/VERIFIED.md line 152, verified fact) - the observer cannot engage, so
`xeno_kv_aging_engaged()` stays 0 and the eviction branch refuses to run: FA-on
runs keep the default K-shift fallback (safe degraded, no silent policy).

The instrumented path is therefore **`-fa off`** (the `GGML_OP_SOFT_MAX`
dispatch), exactly like the spear cell: attention softmax rows are observed
after the stock kernel wrote them. Accumulation guards: F32, contiguous first
dim, no src2 (sinks-correction ops skipped), `ne[0] <= xeno_kv_n_cells` (filters
vocab/MoE softmaxes; MoE models would mis-map columns - not wired, CI model
Qwen2.5-0.5B-Instruct is dense single-stream). Single-stream models only:
mask column c == cell index c in `v_cells[0]` (rows == NULL mask builder,
docs/KV_EVICT_HOOK_DESIGN.md); `n_stream != 1` disables the eviction branch.

Threading: every thread reaches the observer through the node barrier
(`ggml_barrier(params->threadpool)`) before thread 0 does the read-only column
sum, so no row of the softmax output is read before its writer finished.

## Measure (CI, paired same runner)

- perplexity: stock `-fa off` line (`ppl-faoff.log`, `[stock -fa off]`) vs
  `XENO_KV_EVICT=1 -fa off` (`ppl-kv-faoff.log`, `[kv -fa off]`), same ctx 128,
  same model/quant, same runner. Falsified if eval/perplexity is worse than the
  default shift at equal ctx.
- speed: llama-bench pp16/tg8 `-r 3`, stock `-fa off` (`bench-stock-faoff.log`)
  vs `XENO_KV_EVICT=1 -fa off` (`bench-kv-faoff.log`), same runner.

## Local verification done here (compile-level only, no inference runs)

- patch applies clean on pristine 1579b02 (`git apply --check`, fresh shallow
  clone in /tmp, patch dos2unix'ed): rc 0.
- `gcc -std=c11 -Wall -Wextra -fsyntax-only xeno_kv_aging_hook.c` with the
  ggml include paths: zero errors, zero warnings.
- `g++ -std=c++17 -fsyntax-only src/llama-kv-cache.cpp` (patched): zero errors.
- `gcc -std=c11 -Wall -Wextra -fsyntax-only ggml-cpu.c` (patched): zero errors.
- existing hooks untouched: spear/b243/t3 dispatch hunks intact in the patch.

## Status

BLOCKED - ENGAGEMENT UNPROVEN (7 CI runs 50673944535..50690295783, all success,
zero [XENO-KV] evict/shift prints, PPL bit-identical stock in every paired step).
Diagnosis chain: (1) init_batch retry never sees prepare() empty (zero
prepare-empty prints even -p4096 overflow); (2) update() do_shift never true
(zero shift-entry prints even long decode -c128 -n300); (3) accumulator DOES
dispatch and engaged=1 (1520 accum engaged lines, attention ne00=256=n_cells
src2=nil in run 50690295783) - so the softmax observer side works; the overflow
path in llama.cpp 1579b02 for these workloads evicts silently elsewhere (no
ERROR/failed lines even at -c128 -n300, grep -i). Hook code wired per
docs/KV_EVICT_HOOK_DESIGN.md insertion points as verified, but the full-cache
trigger point was not found in 7 runs; parked until a cache-full workload with a
visible fallback (K-shift graph or find_slot ERROR) is identified. Residual
risks from review stand (lumped decay per ubatch, w unaged intra-batch,
one-cell retry O(cells), MoE/multi-stream disabled). Eviction count found by retry loop (one cell at a
time); spear+evict combo falls back to default shift.
