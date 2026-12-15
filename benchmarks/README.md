# Benchmark Artifacts & Statistical Methodology

This directory stores the verified JSON outputs from real upstream `llama.cpp` (`llama-quantize` + `llama-perplexity --kl-divergence`, `32 chunks × 512 tokens = 16,384 tokens`) iso-byte runs:

| File | Model | Scope | Repro Script |
| :--- | :--- | :--- | :--- |
| [`qwen35_9b_strict_ood.json`](qwen35_9b_strict_ood.json) | `Qwen3.5-9B` (Dense Hybrid SSM) | Strict OOD `WikiText-2 test` (0% Wikipedia in calib) | [`scripts/run_cloud_9b_gate.py`](../scripts/run_cloud_9b_gate.py) |
| [`qwen35_9b_fineweb_heldout.json`](qwen35_9b_fineweb_heldout.json) | `Qwen3.5-9B` (Dense Hybrid SSM) | Disjoint held-out `FineWeb-Edu` (`docs #400+`) | [`scripts/run_cloud_9b_gate.py`](../scripts/run_cloud_9b_gate.py) |
| [`qwen3_30b_moe_isobyte.json`](qwen3_30b_moe_isobyte.json) | `Qwen3-30B-A3B` (128-Expert MoE) | `WikiText-2 test` + Disjoint `FineWeb-Edu` (`docs #400+`) | [`scripts/run_cloud_moe_gate.py`](../scripts/run_cloud_moe_gate.py) |
| [`gemma4_26b_ne0_alignment.json`](gemma4_26b_ne0_alignment.json) | `Gemma-4-26B-A4B` (128-Expert MoE) | `ne0 % 256` block-alignment fallback size accounting | — |

## Statistical Caveat (Aggregated vs. Per-Chunk KLD)

- Each committed JSON records the **32-chunk aggregated** `mean_kld` and `se_kld` parsed directly from `llama-perplexity --kl-divergence` stdout — **not** the raw per-chunk KLD arrays.
- Because per-chunk vectors are not stored in these JSONs, significance comparisons between variants use a conservative **unpaired Wald z-test**: `z = (mean_variant - mean_base) / sqrt(se_variant² + se_base²)`:
  - `Qwen3.5-9B` `KQuant-Refine (0B)` vs Baseline: `z = -2.17` (WikiText-2, `-6.64%`), `z = -2.73` (FineWeb-Edu, `-9.65%`) — **significant**.
  - `Qwen3.5-9B` `AutoKL-DP (Prior-Only)` vs Baseline: `z = -0.19` (FineWeb-Edu, `-0.69%`, `-0.001782 ± 0.009398`) and `z = +1.04` (WikiText-2, `+3.16%`, `+0.006325 ± 0.006110`) — **`INCONCLUSIVE`** (95% CI crosses 0 on both).
  - `Qwen3-30B-A3B` `AutoKL-DP (MoE)` vs Baseline: `z = -8.93` (WikiText-2, `-30.42%`), `z = -5.58` (FineWeb-Edu, `-24.82%`) — **significant**.
- Computing a **paired per-chunk bootstrap** requires re-running the evaluation harness with per-chunk KLD output enabled (e.g., adding a `--dump-per-chunk` flag to the eval harness to persist per-chunk arrays before aggregation).
