# Jumping-Forge v1.1.0 Launch Drafts (For Review Before Posting)

> Ready for posting after GitHub `v1.1.0` CI & Zenodo DOI go live. Every metric matches `benchmarks/qwen35_9b_strict_ood.json`, `benchmarks/qwen35_9b_fineweb_heldout.json`, `benchmarks/qwen3_30b_moe_isobyte.json`, and `benchmarks/gemma4_26b_ne0_alignment.json` verbatim.

---

## Draft 1: `r/LocalLLaMA` (English)

**Suggested Title:**
`[Release] Jumping-Forge v1.1.0 (Apache-2.0 + Technical Preprint): Open-source GGUF compiler — -30.42% KLD on 128-expert Qwen3-30B-A3B MoE at -0.04% smaller size, 0-byte Q2_K/Q3_K OOD refinement (-6.64%/-9.65%), & Gemma-4 ne0=704 bloat fix`

**Body:**

Hey r/LocalLLaMA,

We just released **Jumping-Forge v1.1.0** (Apache-2.0) alongside our open-science technical preprint on Zenodo:
- **GitHub (Apache-2.0)**: https://github.com/h1neolzr7f/jumping-forge
- **Zenodo Technical Preprint (DOI)**: https://doi.org/10.5281/zenodo.25171690
- **Our open-weight `Jumping` post-trained models**: https://huggingface.co/master-is-six

A lot of low-bit GGUF discussion revolves around opaque quantization recipes or "magic" quants that quietly add +5–15% file size over baseline while claiming lower KLD. We built a clean-room, Apache-2.0 compiler + strict iso-byte verifier so anyone can compile and benchmark post-trained Dense & MoE LLMs on upstream `llama.cpp` on a level playing field.

### What's inside one CLI (`jumping-forge`)
1. **`AutoKL-DP`**: Architecture-agnostic GGUF v2/v3 topology inspector (Dense, MoE, Qwen3.5 Hybrid SSM/DeltaNet, Gemma-4 PLE, NextN/MTP), per-tensor `ne0 % 256` fallback modeling, exact unbucketed Pareto MCKP DP planner, and **first-match verified** anchored `llama-quantize --tensor-type` regex emitter.
2. **`KQuant-Refine`**: Bit-exact `llama.cpp` `block_q2_K` (84B/256w) & `block_q3_K` (110B/256w) binary codecs (2D Dense & 3D MoE) + GPU/CPU blocked Hessian coordinate refinement with Ledoit-Wolf shrinkage (`s=0.25`) + AdaRound `±1` trust-region (`0 bytes` size delta, `blake2b`-audited untouched tensors). Scoped to scalar K-Quants (vector IQ codebooks are scheduled by `AutoKL-DP` via `llama-quantize`).
3. **`IsoByte-Arena`**: Enforces a hard `<= +0.50%` upper-bounded size fairness gate vs baseline and renders dark-mode SVG charts + Model Card tables.
4. **`VSD-MTP`** *(auxiliary unit-verified safety module)*: Full SHA-256 frozen-backbone tamper guard (including BF16) + normalized Top-K VSD-EM + repaired sorting-free 2-draft Truncated-LP verifier (end-to-end speculative throughput benchmarking is left to future work).

### Highlight 1: Sparse 128-Expert MoE (`Qwen3-30B-A3B`) — `-30.42%` WT2 / `-24.82%` FineWeb KLD at `-0.04%` Smaller Size
On `unsloth/Qwen3-30B-A3B-GGUF` (`Q8_0` source + `imatrix_unsloth.dat`, `--allow-requantize` for all variants, `32 chunks × 512 tokens`, healthy `Q8_0` PPL `7.664` WT2 / `8.026` FW), zero-shot prior-only **`AutoKL-DP`** compiles `output_head=Q6_K, token_embd=Q6_K, attn_out=Q5_K, attn_qkv=Q4_K, moe_routed_boundary=IQ3_S, moe_routed_middle=Q2_K` (**`11.25 GB`, `-0.04%` smaller** than uniform `Q2_K`):
- **WikiText-2 test**: Mean KLD `0.1959 → 0.1363` (**`-30.42%`, `z=8.93σ`**) | P99 `2.2190 → 1.5148` (`-31.74%`) | Top-1 `83.09% → 86.41%` (**`+3.32pp`**) | PPL `8.574 → 8.152` (46.4% of `Q2_K → Q8_0` gap closed; also beats `IQ2_M` `0.2235`)
- **FineWeb-Edu `#400+`**: Mean KLD `0.2374 → 0.1785` (**`-24.82%`, `z=5.58σ`**) | P99 `3.9453 → 3.0904` (`-21.67%`) | Top-1 `82.89% → 85.31%` (**`+2.41pp`**) | PPL `10.075 → 9.257` (beats `IQ2_M` `0.2642`)

*(Note: All Qwen3-30B-A3B variants share the public third-party `imatrix_unsloth.dat`, so disjointness vs WikiText-2 cannot be certified independently; FineWeb-Edu `#400+` provides an identical held-out evaluation. 24 sampled out of 144 3D MoE tensors passed bit-exact codec round-trip verification.)*

### Highlight 2: Strict-OOD SwiGLU Failure Mode & 0-Byte Fix (`Qwen3.5-9B`)
On `master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored` with **100% zero-Wikipedia calibration** (`128` non-Wiki FineWeb-Edu docs + `8` multi-domain seeds = `136` docs, refining `120 / 176` parity-verified `Q2_K+Q3_K` tensors):
- Standard GPTQ scalar additive damping (`H + 0.05·mean(diag(H))·I`) looks great in-domain (`-14.98%` WT2 train → test) **but REGRESSES `+2.30%` strictly out-of-domain** (`2.20×` `Q3_K ffn_down` L2 blowup) because SwiGLU channels span `10,000×` variance, leaving outlier off-diagonals ~99.995% unregularized!
- Switching to **scale-invariant Ledoit-Wolf shrinkage (`s=0.25`) + AdaRound `±1` trust-region** (keeping `imatrix` scales anchored) flips strict OOD to a win on **both** benchmarks at **exact 0-byte size delta**:
  - **Strict OOD `WikiText-2 test`**: Mean KLD `0.2002 → 0.1869` (**`-6.64%`, `z=2.17σ`**) | P99 `1.8285 → 1.6785` (`-8.21%`) | Top-1 `80.85% → 81.39%` (`+0.54pp`) | PPL `8.313 → 8.204`
  - **Disjoint `FineWeb-Edu #400+`**: Mean KLD `0.2570 → 0.2322` (**`-9.65%`, `z=2.73σ`**) | P99 `3.2760 → 3.0424` (`-7.13%`) | Top-1 `78.74% → 79.78%` (`+1.04pp`) | PPL `10.666 → 10.293`

### Highlight 3: `Gemma-4-26B-A4B` `ne0 = 704` Block-Alignment Bloat Fix
`Gemma-4-26B-A4B` `ffn_down_exps` has `ne0 = 704` (not divisible by `QK_K = 256`), so `llama-quantize` silently promotes K-Quant/IQ requests to `IQ4_NL` (`4.50 bpw`). An alignment-unaware planner bloated output by **`+12.28%`** (`11.88 GB` vs `10.58 GB`); modeling `ne0 % 256` fallback in `AutoKL-DP` cut real size error to **`-0.009%`** (`10.5818 GB` vs `10.5827 GB`).

**Honest caveats**: Isolated extreme tail quantiles ticked up slightly (`Max KLD` / `P99.9`) while Mean/P99/Top-1/PPL all improved; downstream task evals (MMLU/GSM8K/IFEval), `tok/s` latency benchmarks, and direct iso-byte comparisons vs heuristic MoE presets are future work.

Full reproducible scripts, JSON logs, and Apache-2.0 source: https://github.com/h1neolzr7f/jumping-forge

---

## Draft 2: B站专栏 / 知乎技术长文（简体中文）

**推荐标题：**
`把低比特 GGUF 量化黑盒掀了！开源 Jumping-Forge v1.1.0 + 技术论文：128 专家 30B MoE 体积还小 0.04% 狂降 30.4% KLD，0 字节把 Q2_K 严格跨域再压 9.6%`

**正文：**

最近本地大模型圈子里，各种“秘制量化表”“魔改 GGUF”越来越卷，但不少低比特版本要么不开源配方，要么暗中比基线涨了 5%~15% 体积再晒 KLD，后训练作者和普通玩家很难在同一条起跑线上公平对比。

今天我们正式发布 **Jumping-Forge v1.1.0（Apache-2.0 全量洁净室开源）** 与配套 **Zenodo 开放科学预印本论文**：
- **GitHub 开源代码**：https://github.com/h1neolzr7f/jumping-forge
- **Zenodo 技术预印本（永久 DOI）**：https://doi.org/10.5281/zenodo.25171690
- **配套开源后训练模型矩阵（Jumping 家族）**：https://huggingface.co/master-is-six

### 一、128 专家稀疏 MoE（`Qwen3-30B-A3B`）：零调参、体积还小 0.04%，KLD 暴降 30.42%！

在 `unsloth/Qwen3-30B-A3B-GGUF`（`Q8_0` 源 + `imatrix_unsloth.dat`，全变体统一 `--allow-requantize`，上游 `llama-perplexity --kl-divergence` 32 chunks 真卡实测，健康参考 PPL `7.664` / `8.026`）上，纯先验 **`AutoKL-DP`** 精确 Pareto MCKP 动态规划编译出 `11.25 GB`（比基线 Uniform `Q2_K` **还小 `-0.04%`**）的混合精度方案：
- **WikiText-2 test**：Mean KLD `0.1959 → 0.1363`（**`-30.42%`, `z=8.93σ`**）、P99 `-31.74%`、Top-1 `83.09% → 86.41%`（**`+3.32pp`**）、PPL `8.574 → 8.152`（直接抹平 46.4% 的 `Q2_K → Q8_0` 落差，同时大幅领先 `IQ2_M` `0.2235`）
- **FineWeb-Edu `#400+`**：Mean KLD `0.2374 → 0.1785`（**`-24.82%`, `z=5.58σ`**）、P99 `-21.67%`、Top-1 `82.89% → 85.31%`（**`+2.41pp`**）、PPL `10.075 → 9.257`（大幅领先 `IQ2_M` `0.2642`）

### 二、Dense 混合架构（`Qwen3.5-9B`）：踩出 SwiGLU 跨域反噬大坑，0 字节增量反杀 `-6.64% / -9.65%`

在 `Jumping-Omni-Qwen3.5-9B-Uncensored` 上做 **100% 零 Wikipedia 严格跨域实测**（128 篇非 Wiki `FineWeb-Edu` + 8 条多域种子，仅原地替换 `120/176` 个通过严格 BF16 parity 校验的 `Q2_K+Q3_K` 张量）：
- **大坑揭秘**：传统 GPTQ 标量加性岭阻尼（`H + 0.05·mean(diag(H))·I`）同域测试看似 `-14.98%`，一到严格跨域却反退 **`+2.30%`**（`Q3_K ffn_down` L2 误差炸到 `2.20×`），因为 SwiGLU 通道方差跨越 10,000 倍，离群通道的非对角耦合几乎 `99.995%` 未收缩！
- **解法**：换上 **尺度不变 Ledoit-Wolf 对角收缩（`s=0.25`）+ AdaRound `±1` 信赖域**（锚定 `imatrix` scale），在 **0 字节增量** 下双榜反杀：
  - **严格跨域 `WikiText-2 test`**：Mean KLD **`-6.64%`**（`z=2.17σ`）、P99 **`-8.21%`**、Top-1 **`+0.54pp`**、PPL `8.313 → 8.204`
  - **独立留出 `FineWeb-Edu #400+`**：Mean KLD **`-9.65%`**（`z=2.73σ`）、P99 **`-7.13%`**、Top-1 **`+1.04pp`**、PPL `10.666 → 10.293`

### 三、`Gemma-4-26B-A4B` 系统案例：`ne0 = 704` 块对齐静默涨体积修复

`Gemma-4-26B-A4B` 的 `ffn_down_exps` 内维 `ne0 = 704` 无法被 `QK_K = 256` 整除，上游 `llama-quantize` 会静默升档回退到 `IQ4_NL`（`4.50 bpw`），导致普通规划器静默涨体积 **`+12.28%`**（`11.88 GB` vs `10.58 GB`）；加入逐张量 `ne0 % 256` 回退建模后，实际体积误差直接压到 **`-0.009%`**（`10.5818 GB` vs `10.5827 GB`）。

我们也诚实披露边界：极端孤立点（Max KLD / 99.9%）仍有微升；`VSD-MTP` 目前作为单测验证的冻结主干安全模块附带提供（端到端投机吞吐留作后续工作）；下游任务（MMLU/GSM8K/IFEval）与 `tok/s` 推理延迟将在下一阶段补齐。

工具层我们全部 Apache-2.0 开源给大家，把注意力真正还给**后训练数据与模型能力本身**！欢迎 Star、读论文、来试我们的开源模型（[master-is-six on Hugging Face](https://huggingface.co/master-is-six)）！
