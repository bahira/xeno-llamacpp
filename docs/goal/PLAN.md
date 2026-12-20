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
- M2 second run: pending in CI after d1206cd.
- Issues: bahira/xeno-llamacpp#1 (hook), #2 (CI numbers), #3 (docs).
