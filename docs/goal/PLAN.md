# GOAL: B243 hook in llama.cpp, measured in CI

Objective: serve `TQ1_0` weights from a XENO-B243 stream inside
`ggml_compute_forward_mul_mat`, resolving the 160-weight group / 256-weight
scale misalignment with per-digit-plane partial sums, then measure tokens/s and
perplexity with and without the hook on GitHub CI (the dev laptop is not
citable), document every number with its run, commit and push.

## Milestones

| # | milestone | done when |
|---|---|---|
| M1 | `xeno_b243.c` builds without its CLI (`XENO_B243_NO_MAIN`) | `gcc -DXENO_B243_NO_MAIN -c` clean, the normal build still passes its self-test |
| M2 | `xeno_b243_ggml_hook.c`: TQ1_0 tensor -> B243 rows + raw scales; mul_mat with per-plane sums | compiles into the vendored llama.cpp and `llama-perplexity` runs with `XENO_B243=1` |
| M3 | patch extended (hook source + dispatch), applies clean on pristine `1579b02` files | `git apply --check` passes |
| M4 | CI workflow runs perplexity + llama-bench with and without `XENO_B243=1` | a green run with the logs; numbers recorded in docs/VERIFIED.md |
| M5 | parity note: PPL close, tokens/s honest | PPL difference explained; speed verdict written |

Quick win first: M1 (small, unblocks M2).

## Ledger

- M1 done (2026-12-20): `XENO_B243_NO_MAIN` guard; `gcc -mavx2 -mfma -DXENO_B243_NO_MAIN -c` clean, the normal build still passes its self-test.
- M2 first run (a11f880, CI 50552986248): the hook engaged but PPL exploded (23M) - a real bug: the int dot works on the q8 activation (`act/d8`), and the scale of the activation was not re-applied. Fixed in d1206cd (weight AND act scale per 256-block).
- M2 done (run 50557109306): hook engaged, PPL parity (6853 vs stock 7067), tg8 1.04x stock after pairing rows, pp16 0.48x.
- M3 done: patch regenerated, `git apply --check` clean on pristine 1579b02 files (both hooks).
- M4 done: the t3-llamacpp workflow runs perplexity and llama-bench for stock / T3 / B243; logs in the run artifacts.
- M5 done: documented in docs/VERIFIED.md section 8 - parity explained (float order), speed verdict honest (marginal 1.04x lead, instance-dependent), RAM 104.09 % recorded as not a win.

## Final verdict

XENO-B243 v2 in llama.cpp is **at parity with the stock TQ1_0 kernel** at 1.6 b/w: pp16 0.95x, tg8 1.14x (run 50566293203, `-r 3`), PPL within the stock's float noise (+2.3 %, T3 +3.9 %). It is not a decisive end-to-end win and it saves no RAM (104.09 %). The kernel itself is 5.5-18.5x our own f32 dot path (bench runs) - the stock kernel is simply already excellent, and prefill is bandwidth-bound at the same bytes. The 8-row kernel wins the micro-bench but loses in the hook: measured is measured.

- Issues: bahira/xeno-llamacpp#1 (hook), #2 (CI numbers), #3 (docs).
