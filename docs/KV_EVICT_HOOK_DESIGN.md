# KV eviction hook - design, insertion points verified on the pinned revision

Target: llama.cpp `1579b02545274244eb159d204218d8dfab37baf0` (`LLAMACPP_REV`
in `.github/workflows/t3-llamacpp.yml`). Status: **criterion failed - NOT WIRED**.
The combined cell `d85+tail` was measured in run 50657105574: 0.8468 / 0.9231
at 8x / 4x cosine vs tail 0.8487 / 0.9261 (-0.0019 / -0.0030). It does not
beat tail alone, so no hook is written for it. Design kept for a future
policy that is validated online first.

## What the hook would replace

When the KV cache is full and a new token needs a slot, `llama_kv_cache::prepare`
fails (`find_slot` empty, `src/llama-kv-cache.cpp:803`), and the context falls
back to a K-shift (`llama_kv_cache::update`, `src/llama-kv-cache.cpp:851`,
`if (do_shift)` at :891): it drops the oldest cells and renumbers positions with
a rope shift. The hook would replace that fallback with the measured policy:
remove the lowest-scored cells by position (`seq_rm` per position, :437), keep
positions untouched, skip the shift graph entirely.

## Facts verified in the pinned source (no local build)

- Single-stream models (Qwen2.5-0.5B) use `rows == NULL` in the mask builder:
  **mask column c = cell index c** in `v_cells[0]`
  (`j = rows ? rows[c] : (int32_t) c`, :1820). The KQ columns align with the
  mask columns, so the softmax hook can accumulate per-cell mass by column.
- `n_kv` is padded to a multiple of 256 (`get_n_kv`, :1316) - columns beyond the
  used cells are masked, exp(-inf) = 0.
- `do_shift` only reached when `get_can_shift()` (:892) - RoPE models only.
- `seq_rm(seq_id, p0, p1)` removes a contiguous position range (:437); scoring
  arbitrary cells calls it once per evicted position.

## Online scores (match of the offline harness)

- aging: `A[c] *= gamma` each generated token, then `A[c] += sum_h att[h, c]`
  from the new token's softmax rows (decay 0.85).
- tail: accumulate `A_tail[c]` from the last 64 query rows of the prefill
  ubatch (the offline `att[:, half-64:, :]`).
- pins: sink cells (first 2 positions) and last 2 positions are never evicted
  (offline `4.5*Sbin + R` protection).
- score = `4.5*Sbin + A_tail + A_dec[0.85] + R` - the offline policy, once
  measured.

## Work items (only if the cell is validated)

1. Patch `src/llama-kv-cache.cpp`: env-gated `XENO_KV_EVICT` branch in `update`
   when `do_shift`; publish cell positions via weak globals for the hook.
2. Extend `xeno_spear_softmax_hook.c` (or a sibling) to accumulate the score
   table on the XENO_KV_EVICT env; reset entries on cell reuse (sinfo.idxs).
3. CI: one job in `t3-llamacpp.yml` running llama-cli/perplexity with a
   context that fills the cache, paired stock vs hook on the same runner.
   Falsified if eval/perplexity is worse than the default shift at equal ctx.
