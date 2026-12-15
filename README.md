<div align="center">

# Jumping-Forge

**Open-Source Post-Trained LLM → Low-VRAM GGUF Compiler & Iso-Byte Verifier**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/h1neolzr7f/jumping-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/h1neolzr7f/jumping-forge/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25171690.svg)](https://doi.org/10.5281/zenodo.25171690)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-master--is--six-FFD21E.svg)](https://huggingface.co/master-is-six)

**English** · [简体中文](README.zh-CN.md) · [Technical Preprint (PDF)](paper/main.pdf) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25171690)

</div>

---

**Jumping-Forge** is a clean-room, Apache-2.0 toolkit that compiles any post-trained BF16 LLM (Dense, MoE, Hybrid SSM / Gated DeltaNet + Attention, PLE, NextN / MTP) into a **verified, low-VRAM `llama.cpp` GGUF deployment package** — without opaque proprietary quantization tables, hidden file-size bloat, or silent backbone corruption.

It unifies four independently testable engines under one CLI (`jumping-forge`):

```mermaid
flowchart LR
    BF16["BF16 Checkpoint\n(GGUF / HF)"] --> E1["Engine 1: AutoKL-DP\nTopology + Pareto MCKP DP\nConflict-Free Regex Emitter"]
    E1 --> LQ["Upstream llama.cpp\nllama-quantize --imatrix"]
    LQ --> E2["Engine 2: KQuant-Refine\nBit-Exact Q2_K / Q3_K Codec\nLedoit-Wolf + AdaRound ±1"]
    BF16 -.-> E3["Engine 3: VSD-MTP\nSHA-256 Frozen Backbone\nVSD-EM + 2-Draft LP Audit"]
    E2 --> E4["Engine 4: IsoByte-Arena\nStrict <= +0.5% Size Gate\nKLD / Top-1 / SVG Cards"]
    E3 -.-> E4
```

---

## Real-GPU `llama.cpp` Iso-Byte Benchmarks (`Qwen3.5-9B`)

All numbers below were measured end-to-end on real upstream `llama.cpp` (`llama-quantize` + `llama-perplexity --kl-divergence`, `32 chunks × 512 tokens = 16,384 tokens`) against `Q8_0` reference logits on [`master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored).

- **Calibration set (100% Zero-Wikipedia)**: 128 streamed non-Wikipedia `HuggingFaceFW/fineweb-edu` (`sample-10BT`) documents + 8 multi-domain seeds (`136` docs total; every document containing `"wikipedia"` explicitly excluded).
- **Strong baseline**: `llama-quantize --imatrix` `Q2_K` preset (`4.01 GB`, which uses a 24-chunk `imatrix` and preserves `Q6_K` output head, `Q4_K` `attn_v`/`attn_qkv_gate`, and `Q3_K` `ffn_down`/`attn_output`).
- **In-place refinement scope**: `KQuant-Refine` patched **120 / 176** `Q2_K` (`80/134`) + `Q3_K` (`40/42`) tensors that passed strict element-wise BF16 parity against HF Linear weights (`0 bytes` file-size delta; 32 sampled untouched tensors `blake2b`-verified; 48 GGUF-permuted `ssm_out`/`ssm_beta_alpha` + 8 unmapped tensors safely untouched).

### 1. Strict Out-of-Domain Benchmark: `WikiText-2 test` (0% Wikipedia in Calibration)

![Qwen3.5-9B Strict OOD WikiText-2 Iso-Byte Arena](assets/qwen35_9b_ood_isobyte_arena.svg)

| Variant | Size (GB) | Δ Size | Iso-Byte (`<= +0.5%`) | Mean KLD ± SE ↓ | Δ KLD | P99 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Uniform `Q2_K` (`imatrix`) | 4.01 | +0.00% | ✅ PASS | `0.2002 ± 0.0043` | +0.00% | 1.8285 | 14.410 | 80.85% | 8.313 |
| **Jumping-Forge `KQuant-Refine` (0B)** | **4.01** | **+0.00%** | ✅ PASS | **`0.1869 ± 0.0044`** | **`-6.64%`** | **1.6785** (`-8.21%`) | 13.951 | **81.39%** (`+0.54pp`) | **8.204** |
| Jumping-Forge `AutoKL-DP` (Prior-Only) | 4.00 | -0.23% | ✅ PASS | `0.2065 ± 0.0044` | `+3.16%` (`z=+1.04`, n.s.) | 1.7010 (`-6.97%`) | **12.420** | 80.71% | 8.236 |

*Reference `Q8_0` PPL: `7.180 ± 0.208`. Conservative unpaired z-score for `KQuant-Refine` vs Baseline on strict OOD WikiText-2: `z = 2.17σ` (`p < 0.03`). Full verified JSON: [benchmarks/qwen35_9b_strict_ood.json](benchmarks/qwen35_9b_strict_ood.json).*

### 2. Disjoint Held-Out Benchmark: `FineWeb-Edu` (`docs #400+`, Zero Overlap)

Evaluated on the **exact same GGUF checkpoints** above on 60 disjoint non-Wikipedia `FineWeb-Edu` documents starting at index `#400`:

![Qwen3.5-9B Disjoint FineWeb-Edu Iso-Byte Arena](assets/qwen35_9b_fineweb_isobyte_arena.svg)

| Variant | Size (GB) | Δ Size | Iso-Byte (`<= +0.5%`) | Mean KLD ± SE ↓ | Δ KLD | P99 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Uniform `Q2_K` (`imatrix`) | 4.01 | +0.00% | ✅ PASS | `0.2570 ± 0.0067` | +0.00% | 3.2760 | **9.089** | 78.74% | 10.666 |
| **Jumping-Forge `KQuant-Refine` (0B)** | **4.01** | **+0.00%** | ✅ PASS | **`0.2322 ± 0.0062`** | **`-9.65%`** | **3.0424** (`-7.13%`) | 9.852 | **79.78%** (`+1.04pp`) | **10.293** |
| Jumping-Forge `AutoKL-DP` (Prior-Only) | 4.00 | -0.23% | ✅ PASS | `0.2552 ± 0.0066` | `-0.69%` (`z=-0.19`, n.s.) | 3.1099 (`-5.07%`) | 10.303 | **79.35%** (`+0.61pp`) | 10.625 |

*Reference `Q8_0` PPL: `8.171 ± 0.225`. Conservative unpaired z-score for `KQuant-Refine` vs Baseline on disjoint FineWeb-Edu: `z = 2.73σ` (`p < 0.007`). Full verified JSON: [benchmarks/qwen35_9b_fineweb_heldout.json](benchmarks/qwen35_9b_fineweb_heldout.json).*

---

## Real-GPU Sparse MoE Iso-Byte Benchmarks (`Qwen3-30B-A3B`, 128 Experts)

On sparse Mixture-of-Experts architectures where 128 routed experts dominate file size while attention, embeddings, and boundary layers dominate mean KL sensitivity, **`AutoKL-DP` (prior-only, mean-KL objective)** lowers `Mean KLD`, `P99 KLD`, `P99.9 KLD`, `PPL`, and raises `Same Top-1` on real upstream `llama.cpp` (`unsloth/Qwen3-30B-A3B-GGUF` `Q8_0` source + `imatrix_unsloth.dat`, `--allow-requantize`, `32 chunks × 512 tokens`, reference `Q8_0` PPL `7.664` on WikiText-2 and `8.026` on disjoint FineWeb-Edu `#400+`), **at the cost of an explicit `Max KLD` tail regression on both corpora** (`+22.35%` on WikiText-2, `+24.98%` on FineWeb-Edu; `research-harness claim-check --claim no-regression` returns `exit=2`):

- **Bit-exact 3D MoE codec verified**: `pack(unpack(raw)) == raw` passed on **24 sampled** 3D MoE tensors (`12 Q2_K + 12 Q3_K` out of `144` total: `96 Q2_K + 48 Q3_K`).
- **AutoKL-DP plan** (`11.25 GB`, **`-0.04%` smaller** than Uniform `Q2_K`): `output_head=Q6_K`, `token_embd=Q6_K`, `attn_out=Q5_K`, `attn_qkv=Q4_K`, `moe_routed_boundary=IQ3_S`, `moe_routed_middle=Q2_K` (zero regex conflicts). *Note: all Qwen3-30B-A3B variants share the public third-party `imatrix_unsloth.dat` (disjointness vs WikiText-2 cannot be certified for third-party imatrix; FineWeb-Edu `#400+` provides an identical held-out evaluation).*

![Qwen3-30B-A3B MoE WikiText-2 Iso-Byte Arena](assets/qwen3_30b_moe_wt2_arena.svg)

![Qwen3-30B-A3B MoE FineWeb-Edu Iso-Byte Arena](assets/qwen3_30b_moe_fineweb_arena.svg)

| Benchmark | Variant | Size (GB) | Δ Size | Mean KLD ± SE ↓ | Δ KLD | P99 KLD ↓ | P99.9 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | PPL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 test** | Baseline Uniform `Q2_K` (`imatrix`) | 11.26 | +0.00% | `0.1959 ± 0.0052` | +0.00% | 2.2190 | 5.7608 | **7.5873** | 83.09% | 8.574 |
| (`Q8_0` PPL `7.664`) | Baseline Uniform `IQ2_M` (`imatrix`) | 10.17 | -9.67% | `0.2235 ± 0.0057` | +14.09% | 2.3055 | 5.9006 | 8.6729 (`+14.31%`) | 81.64% | 8.605 |
| | Jumping-Forge `AutoKL-DP` (MoE, mean-only) | **11.25** | **-0.04%** | **`0.1363 ± 0.0042`** | **`-30.42%`** (`z=8.93σ`) | **1.5148** (`-31.74%`) | **5.2175** | 9.2834 (**`+22.35%` regression**) | **86.41%** (`+3.32pp`) | **8.152** |
| **FineWeb-Edu `#400+`** | Baseline Uniform `Q2_K` (`imatrix`) | 11.26 | +0.00% | `0.2374 ± 0.0080` | +0.00% | 3.9453 | 8.4829 | 10.3957 | 82.89% | 10.075 |
| (`Q8_0` PPL `8.026`) | Baseline Uniform `IQ2_M` (`imatrix`) | 10.17 | -9.67% | `0.2642 ± 0.0082` | +11.28% | 4.3150 | **6.9512** | **10.3808** (`-0.14%`) | 81.65% | 10.106 |
| | Jumping-Forge `AutoKL-DP` (MoE, mean-only) | **11.25** | **-0.04%** | **`0.1785 ± 0.0069`** | **`-24.82%`** (`z=5.58σ`) | **3.0904** (`-21.67%`) | 7.8688 | 12.9925 (**`+24.98%` regression**) | **85.31%** (`+2.41pp`) | **9.257** |

*Full verified JSON: [benchmarks/qwen3_30b_moe_isobyte.json](benchmarks/qwen3_30b_moe_isobyte.json). Reproducible via [`scripts/run_cloud_moe_gate.py`](scripts/run_cloud_moe_gate.py). **Explicit tail caveat & mitigation**: pure additive `AutoKL-DP` downgraded all 38 middle-layer `ffn_down_exps.weight` tensors (`blk.{5..42}`) from `Q3_K` (`3.4375 bpw`) to `Q2_K` (`2.625 bpw`), causing `Max KLD` to regress on both corpora (`7.5873 → 9.2834`, `+22.35%` on WikiText-2; `10.3957 → 12.9925`, `+24.98%` on FineWeb-Edu; `research-harness claim-check --claim no-regression` exits `2`). `AutoKL-Minimax-DP` (`--split-ffn-down --auto-minimax` / `solve_minimax_mckp_dp`) eliminates this per-tensor tail blowup in local surrogate replay ([benchmarks/autokl_minimax_dp_surrogate_audit.json](benchmarks/autokl_minimax_dp_surrogate_audit.json), `verification_scope = "local_comparison"`, `source_type = "surrogate_replay"`, `claim-check` exits `0`); live 30B GPU token-level `Max KLD` re-evaluation on fresh unseen documents remains pending on Colab/A100.*

### Cross-Architecture Systems Case Study: `ne0 % 256` Block-Alignment Modeling (`Gemma-4-26B-A4B`)

On `master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF` (128-expert MoE with `ffn_down_exps.weight` having `ne0 = 704`, which is divisible by `32` but not `QK_K = 256`), upstream `llama-quantize` silently promotes K-Quant/IQ requests on `ffn_down_exps` to `IQ4_NL` (`4.50 bpw`). An alignment-unaware DP planner overshot the `10.58 GB` budget by **`+12.28%`** (`11.88 GB`, automatically flagged `BLOAT` by `IsoByte-Arena`). Adding per-tensor `ne0 % 256` fallback accounting in `AutoKL-DP` reduced actual `llama-quantize` file-size error to **`-0.009%`** (`10.5818 GB` vs `10.5827 GB` baseline; full case study in [benchmarks/gemma4_26b_ne0_alignment.json](benchmarks/gemma4_26b_ne0_alignment.json)).

---

## Key Engineering Finding: Why Naive Hessian Refinement Fails Out-of-Domain

During development, we ran an explicit strict-OOD ablation that exposed a subtle failure mode in standard GPTQ-style additive ridge damping (`H + 0.05 · mean(diag(H)) · I`) on SwiGLU / Gated DeltaNet models (`Qwen3.5-9B`):

| `KQuant-Refine` Solver Configuration | Calib → Eval | `Q3_K ffn_down` L2 Ratio | Strict OOD WikiText-2 Δ KLD | Same Top-1 Δ |
| :--- | :---: | :---: | :---: | :---: |
| Naive additive damping (`0.05`) + unanchored scale polish | FineWeb → WikiText-2 | `2.11×` (blowup) | `+4.09%` (regression) | `-0.77pp` |
| Naive additive damping (`0.05`), scales anchored | FineWeb → WikiText-2 | `2.20×` (blowup) | `+2.30%` (regression) | `-0.91pp` |
| **Ledoit-Wolf Shrinkage (`0.25`) + AdaRound `±1` Trust-Region** | **FineWeb → WikiText-2** | **Bounded (`\|Δq\| <= 1`)** | **`-6.64%` (win)** | **`+0.54pp`** |

*Development ablation runs reproducible via `scripts/run_cloud_9b_gate.py` with `JF_DIAG_SHRINK=0 JF_MAX_Q_STEP=-1 JF_POLISH_SCALES={0,1}` vs default `JF_DIAG_SHRINK=0.25 JF_MAX_Q_STEP=1 JF_POLISH_SCALES=0`.*

**Why it happens:** SwiGLU `ffn_down` activations span `10,000×` variance across channels. Scalar additive damping (`0.05 · mean(diag(H)) · I`) leaves large outlier off-diagonals ~99.995% unregularized, allowing unconstrained coordinate descent to jump `±2..±3` quantization bins to memorize calibration-domain correlations (looking great in-domain at `-14.98%` on WikiText-2 train → test, while **regressing `+2.30%` strictly out-of-domain**).

Replacing additive damping with **scale-invariant Ledoit-Wolf diagonal shrinkage** (`H_reg = (1 - s) H + s diag(H) + λ I`, default `s = 0.25`) and an **AdaRound / BRECQ trust-region bound** (`|q - q_init| <= 1`, keeping `llama-quantize --imatrix` scales anchored by default) eliminated the nullspace blowup and flipped strict-OOD WikiText-2 from `+2.30%` regression to **`-6.64%` KLD / `-8.21%` P99 / `+0.54pp` Top-1** — while delivering **`-9.65%` KLD / `+1.04pp` Top-1** on disjoint FineWeb-Edu.

> [!NOTE]
> **Honest Scope & Caveats (Read Before Deploying)**
> 1. **Extreme isolated tail tokens**: While Mean KLD, P99 KLD, Same-Top-1, and PPL all improved consistently across both benchmarks at `0 bytes` delta, isolated extreme quantiles ticked up slightly (`WikiText-2 99.9% KLD: 3.67 → 4.86`; `FineWeb-Edu Max KLD: 9.09 → 9.85`).
> 2. **Scalar K-Quants only (not vector IQ codebooks)**: `KQuant-Refine` natively targets bit-exact `block_q2_K` (`84B/256w`) and `block_q3_K` (`110B/256w`) layouts in `llama.cpp`. Vector-codebook `IQ1_*` / `IQ2_*` / `IQ3_*` grids (E8 lattice / codebook indices) are intentionally outside `KQuant-Refine` scope and are instead scheduled cleanly by `AutoKL-DP` via upstream `llama-quantize --imatrix`.
> 3. **`AutoKL-DP` Dense vs Sparse MoE (Statistical Significance)**: In prior-only mode on Dense `Qwen3.5-9B`, `AutoKL-DP` is **`INCONCLUSIVE`** on FineWeb-Edu Mean KLD (`-0.69%`, `-0.001782 ± 0.009398`, `z = -0.19`, 95% CI crosses 0; while nudging P99 `-5.07%`, Top-1 `+0.61pp`, and size `-0.23%`) and shows an inconclusive `+3.16%` Mean KLD regression on WikiText-2 (`+0.006325 ± 0.006110`, `z = +1.04`, 95% CI crosses 0, trading Mean KLD for lower PPL `8.236` vs `8.313` and lower P99/Max KLD while protecting the 248K `token_embd` `+227 MiB` and native `blk.32` MTP head `+16 MiB`). By contrast, genuine statistically significant KLD reductions come from **`KQuant-Refine` on Dense 9B** (`-6.64%`, `z = -2.17` on WikiText-2; `-9.65%`, `z = -2.73` on FineWeb-Edu at `0B` delta) and **`AutoKL-DP` on Sparse MoE `Qwen3-30B-A3B`** (`-30.42%`, `z = -8.93` on WikiText-2; `-24.82%`, `z = -5.58` on FineWeb-Edu at `-0.04%` smaller size).
> 4. **Zero-rotation iron rule**: Never apply global Hadamard / online rotations before `llama-quantize --imatrix` — standard `llama.cpp` K-Quants assume axis-aligned imatrix statistics.

---

## Four Integrated Engines

| Engine | Module | What It Does |
| :--- | :--- | :--- |
| **1. `AutoKL-DP`** | [`autokl_dp.py`](src/jumping_forge/autokl_dp.py) | Parses any GGUF v2/v3 topology (Dense, MoE, Qwen3.5 Hybrid SSM/DeltaNet, Gemma-4 PLE, NextN/MTP with false-positive metadata guard); builds deduplicated multi-domain calibration corpora; solves exact unbucketed Pareto MCKP DP under a byte budget; emits **first-match verified** anchored `llama-quantize --tensor-type` regex flags. |
| **2. `KQuant-Refine`** | [`kquant_refine.py`](src/jumping_forge/kquant_refine.py) | Bit-exact `block_q2_K` & `block_q3_K` codecs verified against upstream `llama.cpp` C reference vectors; supports 2D Dense & 3D MoE tensors; GPU/CPU blocked Hessian coordinate refinement with Ledoit-Wolf shrinkage + AdaRound `±1` trust-region, plus optional row-chunked PyTorch Gumbel-Softmax + FP16-STE refinement; safe `mmap`-bounded in-place GGUF patching with `blake2b` untouched-tensor auditing. |
| **3. `VSD-MTP`** | [`vsd_mtp.py`](src/jumping_forge/vsd_mtp.py) | Lossless frozen-backbone speculative MTP head alignment (`arXiv:2602.05774` normalized Top-K VSD-EM + KL anchor) protected by a full SHA-256 backbone tamper guard (including `torch.bfloat16` raw byte hashing), plus a repaired sorting-free 2-draft Truncated-LP acceptance verifier (`arXiv:2410.18234v2` Eq. 60). |
| **4. `IsoByte-Arena`** | [`isobyte_arena.py`](src/jumping_forge/isobyte_arena.py) | Enforces an upper-bounded `<= +0.50%` file-size fairness gate against the baseline (`strict=True` raises `IsoByteViolationError` on hidden bloat); computes exact float64 KLD / P99 / Max / Same-Top-1; renders zero-dependency dark-mode SVG charts & GitHub-ready Model Card tables. |

---

## Installation

```bash
git clone https://github.com/h1neolzr7f/jumping-forge.git
cd jumping-forge

# Core pure-NumPy CLI (AutoKL-DP, GGUF I/O, Q2_K/Q3_K NumPy refiner, VSD-MTP audit, IsoByte-Arena):
pip install -e .

# With PyTorch GPU/CPU accelerated Hessian refinement, Gumbel-STE & BF16 MTP alignment:
pip install -e ".[torch]"
```

---

## CLI Quickstart

```bash
# 1. Check local Python, PyTorch/CUDA, and upstream llama.cpp binaries
jumping-forge doctor

# 2. Inspect any GGUF architecture (Dense, MoE, Hybrid SSM, PLE, NextN/MTP)
jumping-forge inspect model-bf16.gguf

# 3. Solve exact Pareto MCKP DP mixed-precision plan & emit verified llama-quantize script
jumping-forge compile model-bf16.gguf --vram-gib 16.0 --out-dir ./build_plan

# 4. Build a disjoint, deduplicated multi-domain calibration corpus (no silent repetition!)
jumping-forge calib --input my_corpus.jsonl --output calib.txt

# 5. In-place 0-byte Q2_K / Q3_K refinement (weight-space or Hessian-coupled)
jumping-forge refine baseline-q2_k.gguf --ref-gguf model-bf16.gguf --output refined-q2_k.gguf --format q2_k

# 6. Audit speculative MTP draft acceptance & 2-draft Truncated-LP bound
jumping-forge audit-mtp --logits-npz mtp_probe.npz

# 7. Enforce strict <= +0.5% iso-byte fairness gate and render SVG + Model Card table
jumping-forge arena metrics.json --strict --out-svg arena.svg --out-md arena.md
```

### Python API Example (`KQuant-Refine` with Custom Hessian)

```python
import numpy as np
from jumping_forge import refine_q2_k_tensor, refine_q3_k_tensor

# w_bf16: (out_dim, in_dim) float32; h_mat: (in_dim, in_dim) empirical X^T X / N
res = refine_q2_k_tensor(
    w_bf16,
    hessian=h_mat,
    init_bytes=baseline_q2k_raw_bytes,
    n_sweeps=3,
    use_torch_hessian=True,   # runs on CUDA when available
    diag_shrink=0.25,         # scale-invariant Ledoit-Wolf shrinkage
    max_q_step=1,             # AdaRound/BRECQ +-1 trust-region bound
    polish_scales=False,      # keep llama-quantize --imatrix scales anchored
)
print(f"H-MSE drop: {res.mse_reduction_pct:.2f}% | bytes: {len(res.packed_bytes)}")
```

### Reproducing the Cloud Benchmarks & Statistical Methodology

The exact end-to-end scripts that produced the `Qwen3.5-9B` (`WikiText-2 Strict OOD` + `FineWeb-Edu Disjoint Held-Out`) and `Qwen3-30B-A3B` MoE tables are included at [`scripts/run_cloud_9b_gate.py`](scripts/run_cloud_9b_gate.py) and [`scripts/run_cloud_moe_gate.py`](scripts/run_cloud_moe_gate.py).

- **Aggregated vs. Per-Chunk Statistics**: The committed benchmark JSONs in [`benchmarks/`](benchmarks/README.md) store 32-chunk aggregated `mean_kld` and `se_kld` parsed from upstream `llama-perplexity --kl-divergence` (not raw per-chunk KLD arrays). Accordingly, the z-scores reported in this README are conservative **unpaired** Wald tests (`z = (μ_variant - μ_base) / sqrt(SE_variant² + SE_base²)`). Performing a paired per-chunk bootstrap requires re-running the evaluation harness with per-chunk KLD logging enabled (e.g., adding a `--dump-per-chunk` output mode to the eval harness).

---

## Reference Checkpoints by JumpingLabs (`master-is-six`)

Jumping-Forge is developed and used in production for the open-weight **Jumping** post-trained model family on Hugging Face ([`huggingface.co/master-is-six`](https://huggingface.co/master-is-six)):

| Model Repository | Architecture | Focus / Highlights |
| :--- | :--- | :--- |
| [`master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF) | 35B-A3B MoE | Flagship uncensored roleplay & creative writing GGUF suite |
| [`master-is-six/Qwen4-35B-A3B-RP-Uncensored-Orca-RCO-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-Orca-RCO-GGUF) | 35B-A3B MoE | Ultra-low-VRAM dynamic-precision GGUF build |
| [`master-is-six/Jumping-Omni-Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen4-35B-A3B-Uncensored-GGUF) | 35B-A3B MoE | Generalist Omni post-trained flagship |
| [`master-is-six/Qwen4-35B-A3B-Coder-Uncensored-Abliterated-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-Coder-Uncensored-Abliterated-GGUF) | 35B-A3B MoE | Coding & agentic tool-use specialist |
| [`master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF) | 9B Hybrid SSM | Reference checkpoint benchmarked in this repository |

---

## Citation & License

If you use Jumping-Forge or its empirical quantization findings, please cite the Zenodo technical preprint ([`10.5281/zenodo.25171690`](https://doi.org/10.5281/zenodo.25171690)):

```bibtex
@misc{litangking2026jumpingforge,
  title   = {Jumping-Forge: Scale-Invariant Trust-Region K-Quant Refinement and Iso-Byte Pareto Compilation for Post-Trained Dense and MoE LLMs},
  author  = {litangking},
  year    = {2026},
  month   = dec,
  version = {1.1.0},
  doi     = {10.5281/zenodo.25171690},
  url     = {https://doi.org/10.5281/zenodo.25171690}
}
```

- Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Clean-room implementation with zero code copied from unlicensed third-party quantization repositories. `block_q2_K` / `block_q3_K` binary struct layouts and scalar reference test vectors conform to the public MIT-licensed upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) specification (attributed in [NOTICE](NOTICE)).
