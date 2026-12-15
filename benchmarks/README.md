# Benchmark Artifacts & Statistical Methodology

This directory stores the verified JSON outputs from real upstream `llama.cpp` (`llama-quantize` + `llama-perplexity --kl-divergence`, `32 chunks × 512 tokens = 16,384 tokens`) iso-byte runs:

| File | Model | Scope | Repro Script |
| :--- | :--- | :--- | :--- |
| [`qwen35_9b_strict_ood.json`](qwen35_9b_strict_ood.json) | `Qwen3.5-9B` (Dense Hybrid SSM) | Strict OOD `WikiText-2 test` (0% Wikipedia in calib) | [`scripts/run_cloud_9b_gate.py`](../scripts/run_cloud_9b_gate.py) |
| [`qwen35_9b_fineweb_heldout.json`](qwen35_9b_fineweb_heldout.json) | `Qwen3.5-9B` (Dense Hybrid SSM) | Disjoint held-out `FineWeb-Edu` (`docs #400+`) | [`scripts/run_cloud_9b_gate.py`](../scripts/run_cloud_9b_gate.py) |
| [`qwen3_30b_moe_isobyte.json`](qwen3_30b_moe_isobyte.json) | `Qwen3-30B-A3B` (128-Expert MoE) | Live GPU `WikiText-2 test` + Disjoint `FineWeb-Edu` (`docs #400+`) | [`scripts/run_cloud_moe_gate.py`](../scripts/run_cloud_moe_gate.py) |
| [`autokl_minimax_dp_surrogate_audit.json`](autokl_minimax_dp_surrogate_audit.json) | `Qwen3-30B-A3B` (338 quantizable tensors) | `local_comparison` / `surrogate_replay` (NOT live GPU logits): `Uniform Q2_K` vs `AutoKL-DP` vs `AutoKL-Minimax-DP` | [`scripts/run_minimax_surrogate_audit.py`](../scripts/run_minimax_surrogate_audit.py) |
| [`gemma4_26b_ne0_alignment.json`](gemma4_26b_ne0_alignment.json) | `Gemma-4-26B-A4B` (128-Expert MoE) | `ne0 % 256` block-alignment fallback size accounting | — |

## Statistical Caveat (Aggregated vs. Per-Chunk KLD)

- Each committed JSON records the **32-chunk aggregated** `mean_kld` and `se_kld` parsed directly from `llama-perplexity --kl-divergence` stdout — **not** the raw per-chunk KLD arrays.
- Because per-chunk vectors are not stored in these JSONs, significance comparisons between variants use a conservative **unpaired Wald z-test**: `z = (mean_variant - mean_base) / sqrt(se_variant² + se_base²)`:
  - `Qwen3.5-9B` `KQuant-Refine (0B)` vs Baseline: `z = -2.17` (WikiText-2, `-6.64%`), `z = -2.73` (FineWeb-Edu, `-9.65%`) — **significant**.
  - `Qwen3.5-9B` `AutoKL-DP (Prior-Only)` vs Baseline: `z = -0.19` (FineWeb-Edu, `-0.69%`, `-0.001782 ± 0.009398`) and `z = +1.04` (WikiText-2, `+3.16%`, `+0.006325 ± 0.006110`) — **`INCONCLUSIVE`** (95% CI crosses 0 on both).
  - `Qwen3-30B-A3B` `AutoKL-DP (MoE)` vs Baseline: `z = -8.93` (WikiText-2, `-30.42%` `mean_kld`), `z = -5.58` (FineWeb-Edu, `-24.82%` `mean_kld`) — **significant on `mean_kld`**, **BUT regresses `max_kld` on BOTH corpora** (`7.587289 → 9.283408`, `+22.35%` on WikiText-2; `10.395739 → 12.992485`, `+24.98%` on FineWeb-Edu). Running `research-harness claim-check --input benchmarks/qwen3_30b_moe_isobyte.json --study quant --candidate 'Jumping-Forge AutoKL-DP (MoE)' --claim no-regression --json` returns **`exit=2`** (`supported_in_input=false`).
- Computing a **paired per-chunk bootstrap** requires re-running the evaluation harness with per-chunk KLD output enabled (e.g., adding a `--dump-per-chunk` flag to the eval harness to persist per-chunk arrays before aggregation).

## Tail-KL Regression Diagnosis & `AutoKL-Minimax-DP` Surrogate Audit

1. **Root Cause (579-Tensor Diff of Archived `llama-quantize` Logs)**:
   - Diffing `cloud_artifacts/gate4_qwen3_moe/quant_base_q2k.log` against `quant_autokl_dp.log` shows that **only one tensor class** was downgraded by `AutoKL-DP` relative to `Baseline Uniform Q2_K`: all 38 middle-layer SwiGLU expert down-projections (`blk.{5..42}.ffn_down_exps.weight`, 7.65B params) dropped from `Q3_K` (`3.4375 bpw`, 82.50 MiB each) to `Q2_K` (`2.625 bpw`, 63.00 MiB each), raising their per-tensor surrogate distortion by `+91.11%` to fund dense attention and embedding upgrades.
2. **`AutoKL-Minimax-DP` Mitigation (`src/jumping_forge/autokl_dp.py`)**:
   - Opt-in `split_ffn_down=True`, per-group/role `min_bits_floor`, hard `max_tensor_kl_cap`, and exact lexicographic Minimax-then-Additive DP (`auto_minimax=True` / `solve_minimax_mckp_dp`).
3. **Surrogate Replay Results (`benchmarks/autokl_minimax_dp_surrogate_audit.json`, `verification_scope = "local_comparison"`, `source_type = "surrogate_replay"`, `live_gpu_verified = false`)**:
   - Under both `qwen3_30b_default_prior_1x` and `qwen3_30b_swiglu_down_2x`, `AutoKL-DP (Mean-Only)` fails `research-harness claim-check --claim no-regression` (`exit=2`, regressing `ffn_down_max_kl` in both cases and `p95_kl`/`p99_kl` in `swiglu_down_2x`), whereas `AutoKL-Minimax-DP (Tail-Guarded)` passes `claim-check --claim no-regression` (`exit=0`) at `-0.016%` to `-0.194%` smaller GGUF byte count.
   - **Verification boundary (unverified on live GPU)**: Surrogate replay proves solver-level tail ceilings on the 338 quantizable tensor curves, **not** live 30B token-level `max_kld`. Confirming whether real token-level `max_kld` and worst-document KLD stop regressing requires a separate Colab/A100 `llama-quantize` + `llama-perplexity --kl-divergence` run on fresh unseen documents (commands recorded in `gpu_verification_protocol` inside `benchmarks/autokl_minimax_dp_surrogate_audit.json`).
