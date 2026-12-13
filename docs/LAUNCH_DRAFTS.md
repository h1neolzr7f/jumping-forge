# Jumping-Forge Launch Drafts (For Review Before Posting)

> These drafts are prepared for manual review and posting after public GitHub CI passes. Every metric matches `benchmarks/qwen35_9b_strict_ood.json` and `benchmarks/qwen35_9b_fineweb_heldout.json` verbatim.

---

## Draft 1: `r/LocalLLaMA` (English)

**Suggested Title:**
`[Release] Jumping-Forge (Apache-2.0): Open-source GGUF compiler — 0-byte Q2_K/Q3_K Hessian refinement (-6.64% strict-OOD WikiText-2 KLD, -9.65% disjoint FineWeb-Edu KLD), Pareto MCKP DP planner, VSD-MTP audit & strict iso-byte Arena`

**Body:**

Hey r/LocalLLaMA,

We built and open-sourced **Jumping-Forge** (Apache-2.0): https://github.com/h1neolzr7f/jumping-forge

A lot of low-bit GGUF discussion right now revolves around closed/opaque quantization recipes or "magic" quants that quietly add +5–15% file size over baseline while claiming lower KLD. We wanted a clean-room, Apache-2.0, reproducible compiler + strict iso-byte verifier so anyone can deploy post-trained models to low-VRAM `llama.cpp` on a level playing field.

### What's inside one CLI (`jumping-forge`)
1. **`AutoKL-DP`**: Architecture-agnostic GGUF v2/v3 topology inspector (Dense, MoE, Qwen3.5 Hybrid SSM/DeltaNet, Gemma-4 PLE, NextN/MTP), deduplicated multi-domain calibration builder, exact unbucketed Pareto MCKP DP planner, and **first-match verified** anchored `llama-quantize --tensor-type` regex emitter.
2. **`KQuant-Refine`**: Bit-exact `llama.cpp` `block_q2_K` (84B/256w) & `block_q3_K` (110B/256w) binary codecs (2D Dense & 3D MoE) + blocked Hessian coordinate refinement + safe in-place GGUF patching (`0 bytes` size delta, `blake2b`-audited untouched tensors). Explicitly scoped to scalar K-Quants (not vector IQ codebooks).
3. **`VSD-MTP`**: Lossless frozen-backbone speculative MTP head alignment (`arXiv:2602.05774` normalized Top-K VSD-EM + KL anchor) with a full SHA-256 backbone tamper guard (including BF16) + repaired sorting-free 2-draft Truncated-LP verifier (`arXiv:2410.18234v2` Eq. 60).
4. **`IsoByte-Arena`**: Enforces a hard `<= +0.50%` upper-bounded size fairness gate vs baseline and renders dark-mode SVG charts + GitHub Model Card tables.

### The most interesting finding from our strict-OOD real-GPU test (`Qwen3.5-9B`)

We tested end-to-end on real upstream `llama.cpp` (`llama-quantize --imatrix Q2_K` baseline, `4.01 GB`, `32 chunks × 512 tokens` vs `Q8_0` logits) using **100% zero-Wikipedia calibration** (128 streamed non-Wiki `FineWeb-Edu` docs + 8 multi-domain seeds = 136 docs), refining the `120 / 176` `Q2_K+Q3_K` tensors that passed strict element-wise BF16 parity (skipping 48 GGUF-permuted `ssm_out`/`ssm_beta_alpha` + 8 unmapped tensors):

- **First attempt (standard GPTQ additive ridge damping `H + 0.05·mean(diag(H))·I`)**: Looked great in-domain (`-14.98%` WikiText-2 train → test), **but REGRESSED `+2.30%` strictly out-of-domain** (`FineWeb-Edu → WikiText-2 test`), with `Q3_K ffn_down` weight L2 error blowing up `2.20×`! Why? Because Qwen3.5 SwiGLU activations have `10,000×` channel variance, so scalar additive damping leaves outlier off-diagonals ~99.97% unregularized.
- **Fix (scale-invariant Ledoit-Wolf diagonal shrinkage `s=0.25` + AdaRound/BRECQ `±1` trust-region `|q - q_init| <= 1`, keeping imatrix scales anchored)**: Immediately flipped strict OOD from `+2.30%` regression to a clean win on **both** benchmarks at **0 bytes** size delta:

**1. Strict OOD `WikiText-2 test` (0% Wikipedia in calibration):**
- Baseline Uniform `Q2_K` (`imatrix`, 4.01 GB): Mean KLD `0.2002 ± 0.0043` | P99 `1.8285` | Top-1 `80.85%` | PPL `8.313`
- **`KQuant-Refine` (0B delta, 4.01 GB)**: Mean KLD **`0.1869 ± 0.0044` (`-6.64%`, unpaired `z=2.17σ`)** | P99 **`1.6785` (`-8.21%`)** | Top-1 **`81.39%` (`+0.54pp`)** | PPL **`8.204`**
- `AutoKL-DP` (Prior-Only, 4.00 GB, `-0.23%`): Mean KLD `0.2065` (`+3.16%`) | P99 `1.7010` (`-6.97%`) | Max `12.420` | PPL `8.236`

**2. Disjoint Held-Out `FineWeb-Edu` (`docs #400+`, exact same checkpoints):**
- Baseline Uniform `Q2_K` (`imatrix`, 4.01 GB): Mean KLD `0.2570 ± 0.0067` | P99 `3.2760` | Top-1 `78.74%` | PPL `10.666`
- **`KQuant-Refine` (0B delta, 4.01 GB)**: Mean KLD **`0.2322 ± 0.0062` (`-9.65%`, unpaired `z=2.73σ`)** | P99 **`3.0424` (`-7.13%`)** | Top-1 **`79.78%` (`+1.04pp`)** | PPL **`10.293`**
- `AutoKL-DP` (Prior-Only, 4.00 GB, `-0.23%`): Mean KLD **`0.2552` (`-0.69%`)** | P99 **`3.1099` (`-5.07%`)** | Top-1 **`79.35%` (`+0.61pp`)** | PPL **`10.625`**

**Honest caveats:**
- Extreme isolated tail quantiles ticked up slightly (`WikiText-2 99.9% KLD 3.67 → 4.86`, `FineWeb-Edu Max KLD 9.09 → 9.85`) even while Mean/P99/Top-1/PPL all improved.
- `KQuant-Refine` is scalar `Q2_K`/`Q3_K` only (vector IQ codebooks are handled by `AutoKL-DP` via `llama-quantize`).
- 35B MoE real-GPU benchmarks are next on our roadmap.

Full reproducible script (`scripts/run_cloud_9b_gate.py`), raw JSONs, and Apache-2.0 source:
- GitHub: https://github.com/h1neolzr7f/jumping-forge
- Our open-weight `Jumping` post-trained models (Qwen4-35B-A3B & Qwen3.5-9B): https://huggingface.co/master-is-six

Happy to answer questions or take PRs for additional architectures and per-layer empirical sensitivity profiles!

---

## Draft 2: B站专栏 / 知乎技术长文（简体中文）

**推荐标题：**
`把低比特 GGUF 量化“黑盒”掀了！开源 Jumping-Forge（Apache-2.0）：0 字节增量把 Q2_K 严格跨域 KLD 再压 6.6%~9.6%，顺便揭秘一个 SwiGLU 量化反噬大坑`

**正文：**

最近本地大模型圈子里，各种“秘制量化表”“魔改 GGUF”越来越卷，但很多所谓“更强低比特”要么不开源配方，要么暗中比基线涨了 5%~15% 体积再拿 KLD 对比，普通开发者和后训练作者很难在同一起跑线上公平验收。

今天我们直接把 **Jumping-Forge** 以 **Apache-2.0** 协议完整开源（洁净室自研，零无证代码搬运）：
- GitHub 仓库：https://github.com/h1neolzr7f/jumping-forge
- 配套开源后训练模型矩阵（Jumping 家族）：https://huggingface.co/master-is-six

### 一个 CLI 打包四大硬核引擎

1. **`AutoKL-DP`**：架构无关 GGUF 拓扑解析（覆盖 Dense、MoE、Qwen3.5 混合 SSM/DeltaNet、Gemma-4 PLE、NextN/MTP）+ 去重多域校准语料构建 + 精确 Pareto MCKP 动态规划 + 内置首匹配冲突校验的 `llama-quantize --tensor-type` 正则发射器。
2. **`KQuant-Refine`**：与上游 `llama.cpp` 逐比特对齐的 `Q2_K`（84B/256w）与 `Q3_K`（110B/256w）编解码器（支持 2D Dense 与 3D MoE）+ GPU/CPU 分块 Hessian 坐标精修 + 原地 0 字节替换与 `blake2b` 未动张量防篡改审计。
3. **`VSD-MTP`**：带全量主干 SHA-256 防篡改守卫（支持 BF16）的无损冻结主干投机解码 MTP 头对齐，以及修复排序偏差的双草稿 Truncated-LP 接受率审计器。
4. **`IsoByte-Arena`**：死卡 `<= +0.50%` 体积红线的公平评测器，一键渲染零依赖深色 SVG 对比图和 Model Card 战报表。

### 研发路上踩出的一个“值回票价”的 SwiGLU 跨域大坑

我们在真实上游 `llama.cpp` + `Jumping-Omni-Qwen3.5-9B-Uncensored` 上做严格真卡评测（**100% 零 Wikipedia 校准**：128 篇非 Wiki `FineWeb-Edu` + 8 条多域种子，对比带 `imatrix` 的强基线 `Q2_K` `4.01 GB`，仅原地精修通过严格 BF16 parity 校验的 `120/176` 个 `Q2_K+Q3_K` 张量）：

- **第一版（传统 GPTQ 加性岭阻尼 `H + 0.05·mean(diag(H))·I`）**：同域（WikiText-2 train → test）看着猛降 `-14.98%`，**但一测严格跨域（FineWeb-Edu → WikiText-2 test）直接反退 `+2.30%`**，排查发现 `Q3_K ffn_down` 的权重 L2 误差炸到了 **`2.20×`**！
- **根因**：Qwen3.5 SwiGLU `ffn_down` 通道方差跨越 10,000 倍，标量加性阻尼对大离群通道的非对角耦合几乎 0 正则，坐标下降狂跳 `±2..±3` 档位死记校准集局部相关性。
- **解法**：换上 **尺度不变 Ledoit-Wolf 对角收缩**（`s=0.25`，每个通道 100% 保留精确对角方差、非对角均匀收缩）+ **AdaRound / BRECQ `±1` 信赖域约束**（`|q - q_init| <= 1`，锚定 `imatrix` scale）。

### 严格双榜真卡实测（同一份 0 字节增量权重）

1. **严格跨域 `WikiText-2 test`（校准集 0% Wikipedia）**：
   - 基线 Uniform `Q2_K`（`imatrix`, 4.01 GB）：Mean KLD `0.2002 ± 0.0043` | P99 `1.8285` | Top-1 `80.85%` | PPL `8.313`
   - **`KQuant-Refine`（0 字节增量, 4.01 GB）**：Mean KLD **`0.1869 ± 0.0044`（-6.64%，非配对 `z=2.17σ`）** | P99 **`1.6785`（-8.21%）** | Top-1 **`81.39%`（+0.54pp）** | PPL **`8.204`**
   - `AutoKL-DP`（纯先验, 4.00 GB, `-0.23%`）：Mean KLD `0.2065`（`+3.16%`）| P99 `1.7010`（`-6.97%`）| Max `12.420` | PPL `8.236`（保护了 248K `token_embd` 与 `blk.32` MTP 头）
2. **独立留出 `FineWeb-Edu`（`#400+` 无重叠文档）**：
   - 基线 Uniform `Q2_K`（`imatrix`, 4.01 GB）：Mean KLD `0.2570 ± 0.0067` | P99 `3.2760` | Top-1 `78.74%` | PPL `10.666`
   - **`KQuant-Refine`（0 字节增量, 4.01 GB）**：Mean KLD **`0.2322 ± 0.0062`（-9.65%，非配对 `z=2.73σ`）** | P99 **`3.0424`（-7.13%）** | Top-1 **`79.78%`（+1.04pp）** | PPL **`10.293`**
   - **`AutoKL-DP`（纯先验, 4.00 GB, 体积还小 -0.23%）**：Mean KLD **`0.2552`（-0.69%）** | P99 **`3.1099`（-5.07%）** | Top-1 **`79.35%`（+0.61pp）** | PPL **`10.625`**

我们也把边界说清楚：极端孤立点（如 `WikiText-2 99.9% KLD` 与 `FineWeb Max KLD`）仍有轻微上浮；`KQuant-Refine` 专注标量 `Q2_K/Q3_K`（矢量 IQ 码本由 `AutoKL-DP` 调度上游 `llama-quantize`）；35B MoE 真卡全榜实测将在下个里程碑补齐。

工具层我们全部开源给大家用，把注意力真正还给**后训练数据与模型能力本身**。欢迎 Star、提 Issue、来用我们的开源模型（[master-is-six on Hugging Face](https://huggingface.co/master-is-six)）！
