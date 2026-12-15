<div align="center">

# Jumping-Forge

**开源后训练大模型 → 低显存 GGUF 编译器与等字节评测套件**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/h1neolzr7f/jumping-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/h1neolzr7f/jumping-forge/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25171690.svg)](https://doi.org/10.5281/zenodo.25171690)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-master--is--six-FFD21E.svg)](https://huggingface.co/master-is-six)

[English](README.md) · **简体中文** · [技术预印本 (PDF)](paper/main.pdf) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25171690)

</div>

---

**Jumping-Forge** 是一套完全洁净室实现、采用 Apache-2.0 协议开源的端到端低比特部署编译器，可将任意后训练/微调 BF16 大模型（Dense、MoE、Hybrid SSM / Gated DeltaNet + Attention、PLE、NextN / MTP）一键编译为**经过严格等字节校验的低显存 `llama.cpp` GGUF 部署包**——拒绝黑盒私藏量化表、拒绝暗中涨体积“刷榜”、拒绝静默污染主干权重。

一个统一 CLI（`jumping-forge`）集成四大独立可验引擎：

```mermaid
flowchart LR
    BF16["BF16 权重\n(GGUF / HF)"] --> E1["引擎 1: AutoKL-DP\n拓扑解析 + Pareto MCKP DP\n无冲突正则发射器"]
    E1 --> LQ["上游 llama.cpp\nllama-quantize --imatrix"]
    LQ --> E2["引擎 2: KQuant-Refine\n位精确 Q2_K / Q3_K 编解码\nLedoit-Wolf + AdaRound ±1"]
    BF16 -.-> E3["引擎 3: VSD-MTP\nSHA-256 冻结主干守卫\nVSD-EM + 双草稿 LP 审计"]
    E2 --> E4["引擎 4: IsoByte-Arena\n严格 <= +0.5% 体积门槛\nKLD / Top-1 / SVG 战报"]
    E3 -.-> E4
```

---

## 真卡 `llama.cpp` 等字节实测战报（`Qwen3.5-9B`）

以下全部数据均在真实上游 `llama.cpp`（`llama-quantize` + `llama-perplexity --kl-divergence`，`32 chunks × 512 tokens = 16,384 tokens`）上以 `Q8_0` 为参考 logits 端到端实测，基准模型为 [`master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored)。

- **校准语料（100% 零 Wikipedia）**：流式采集 128 篇不含 `"wikipedia"` 字样的 `HuggingFaceFW/fineweb-edu`（`sample-10BT`）网页文档 + 8 条多领域种子（合计 `136` 篇）。
- **强基线**：上游 `llama-quantize --imatrix` `Q2_K` 预设（`4.01 GB`，使用 24-chunk `imatrix`，并已自动保留 `Q6_K` output、`Q4_K` `attn_v`/`attn_qkv_gate` 及 `Q3_K` `ffn_down`/`attn_output`）。
- **原地精修范围**：`KQuant-Refine` 仅原地替换了通过严格逐元素 BF16 parity 校验的 **120 / 176** 个 `Q2_K`（`80/134`）+ `Q3_K`（`40/42`）张量（**0 字节体积增量**；32 个抽样未动张量 `blake2b` 哈希全验通过；48 个 GGUF 排列不同的 `ssm_out`/`ssm_beta_alpha` 与 8 个未映射张量安全跳过）。

### 1. 严格跨域基准（Strict OOD）：`WikiText-2 test`（校准集 0% Wikipedia）

![Qwen3.5-9B Strict OOD WikiText-2 Iso-Byte Arena](assets/qwen35_9b_ood_isobyte_arena.svg)

| 方案 | 体积 (GB) | 体积差 | 等字节门槛 (`<= +0.5%`) | Mean KLD ± SE ↓ | Δ KLD | P99 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 基线 Uniform `Q2_K` (`imatrix`) | 4.01 | +0.00% | ✅ PASS | `0.2002 ± 0.0043` | +0.00% | 1.8285 | 14.410 | 80.85% | 8.313 |
| **Jumping-Forge `KQuant-Refine` (0B)** | **4.01** | **+0.00%** | ✅ PASS | **`0.1869 ± 0.0044`** | **`-6.64%`** | **1.6785** (`-8.21%`) | 13.951 | **81.39%** (`+0.54pp`) | **8.204** |
| Jumping-Forge `AutoKL-DP`（纯先验） | 4.00 | -0.23% | ✅ PASS | `0.2065 ± 0.0044` | `+3.16%` (`z=+1.04`, n.s.) | 1.7010 (`-6.97%`) | **12.420** | 80.71% | 8.236 |

*参考 `Q8_0` PPL：`7.180 ± 0.208`。`KQuant-Refine` 相对基线的保守非配对 z 检验：`z = 2.17σ`（`p < 0.03`）。原始审计 JSON：[benchmarks/qwen35_9b_strict_ood.json](benchmarks/qwen35_9b_strict_ood.json)。*

### 2. 独立留出基准（Disjoint Held-Out）：`FineWeb-Edu`（`#400+` 无重叠文档）

使用**完全相同的 GGUF 权重文件**在起始下标 `#400+` 的 60 篇独立非 Wikipedia `FineWeb-Edu` 文档上交叉评测：

![Qwen3.5-9B Disjoint FineWeb-Edu Iso-Byte Arena](assets/qwen35_9b_fineweb_isobyte_arena.svg)

| 方案 | 体积 (GB) | 体积差 | 等字节门槛 (`<= +0.5%`) | Mean KLD ± SE ↓ | Δ KLD | P99 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 基线 Uniform `Q2_K` (`imatrix`) | 4.01 | +0.00% | ✅ PASS | `0.2570 ± 0.0067` | +0.00% | 3.2760 | **9.089** | 78.74% | 10.666 |
| **Jumping-Forge `KQuant-Refine` (0B)** | **4.01** | **+0.00%** | ✅ PASS | **`0.2322 ± 0.0062`** | **`-9.65%`** | **3.0424** (`-7.13%`) | 9.852 | **79.78%** (`+1.04pp`) | **10.293** |
| Jumping-Forge `AutoKL-DP`（纯先验） | 4.00 | -0.23% | ✅ PASS | `0.2552 ± 0.0066` | `-0.69%` (`z=-0.19`, n.s.) | 3.1099 (`-5.07%`) | 10.303 | **79.35%** (`+0.61pp`) | 10.625 |

*参考 `Q8_0` PPL：`8.171 ± 0.225`。`KQuant-Refine` 相对基线的保守非配对 z 检验：`z = 2.73σ`（`p < 0.007`）。原始审计 JSON：[benchmarks/qwen35_9b_fineweb_heldout.json](benchmarks/qwen35_9b_fineweb_heldout.json)。*

---

## 真卡稀疏 MoE 等字节实测战报（`Qwen3-30B-A3B`, 128 专家）

在 128 专家稀疏 MoE 架构上（稀疏专家占去绝大部分字节、而注意力/词表/边界层主导平均 KL 敏感度），**零样本纯先验 `AutoKL-DP`（仅优化加性平均 KL）**在真实上游 `llama.cpp` 上显著降低了 `Mean KLD`、`P99 KLD`、`P99.9 KLD` 与 `PPL` 并提升了 `Same Top-1`（`unsloth/Qwen3-30B-A3B-GGUF` `Q8_0` 源 + `imatrix_unsloth.dat`，`--allow-requantize`，`32 chunks × 512 tokens`，参考 `Q8_0` PPL：WikiText-2 `7.664`、独立 FineWeb-Edu `#400+` `8.026`），**但同时在两套语料上均引发了显著的 `Max KLD` 尾部退步**（WikiText-2 `+22.35%`、FineWeb-Edu `+24.98%`，`research-harness claim-check --claim no-regression` 返回 `exit=2`）：

- **3D MoE 位精确编解码验证**：抽样验证 **24** 个 3D MoE 张量（`12 Q2_K + 12 Q3_K`，全模型共 `144` 个：`96 Q2_K + 48 Q3_K`）均通过 `pack(unpack(raw)) == raw` 逐比特无损校验。
- **`AutoKL-DP` 规划配方**（`11.25 GB`，比 Uniform `Q2_K` **还小 `-0.04%`**）：`output_head=Q6_K`, `token_embd=Q6_K`, `attn_out=Q5_K`, `attn_qkv=Q4_K`, `moe_routed_boundary=IQ3_S`, `moe_routed_middle=Q2_K`（0 正则冲突）。*注：Qwen3-30B-A3B 各变体共用公开第三方 `imatrix_unsloth.dat`（无法独立证明其与 WikiText-2 零重叠，FineWeb-Edu `#400+` 提供统一留出对比）。*

![Qwen3-30B-A3B MoE WikiText-2 Iso-Byte Arena](assets/qwen3_30b_moe_wt2_arena.svg)

![Qwen3-30B-A3B MoE FineWeb-Edu Iso-Byte Arena](assets/qwen3_30b_moe_fineweb_arena.svg)

| 评测基准 | 方案 | 体积 (GB) | 体积差 | Mean KLD ± SE ↓ | Δ KLD | P99 KLD ↓ | P99.9 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | PPL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 test** | 基线 Uniform `Q2_K` (`imatrix`) | 11.26 | +0.00% | `0.1959 ± 0.0052` | +0.00% | 2.2190 | 5.7608 | **7.5873** | 83.09% | 8.574 |
| (`Q8_0` PPL `7.664`) | 基线 Uniform `IQ2_M` (`imatrix`) | 10.17 | -9.67% | `0.2235 ± 0.0057` | +14.09% | 2.3055 | 5.9006 | 8.6729 (`+14.31%`) | 81.64% | 8.605 |
| | Jumping-Forge `AutoKL-DP` (MoE, 仅均值) | **11.25** | **-0.04%** | **`0.1363 ± 0.0042`** | **`-30.42%`** (`z=8.93σ`) | **1.5148** (`-31.74%`) | **5.2175** | 9.2834 (**`+22.35%` 退步**) | **86.41%** (`+3.32pp`) | **8.152** |
| **FineWeb-Edu `#400+`** | 基线 Uniform `Q2_K` (`imatrix`) | 11.26 | +0.00% | `0.2374 ± 0.0080` | +0.00% | 3.9453 | 8.4829 | 10.3957 | 82.89% | 10.075 |
| (`Q8_0` PPL `8.026`) | 基线 Uniform `IQ2_M` (`imatrix`) | 10.17 | -9.67% | `0.2642 ± 0.0082` | +11.28% | 4.3150 | **6.9512** | **10.3808** (`-0.14%`) | 81.65% | 10.106 |
| | Jumping-Forge `AutoKL-DP` (MoE, 仅均值) | **11.25** | **-0.04%** | **`0.1785 ± 0.0069`** | **`-24.82%`** (`z=5.58σ`) | **3.0904** (`-21.67%`) | 7.8688 | 12.9925 (**`+24.98%` 退步**) | **85.31%** (`+2.41pp`) | **9.257** |

*原始审计 JSON：[benchmarks/qwen3_30b_moe_isobyte.json](benchmarks/qwen3_30b_moe_isobyte.json)，复现脚本：[`scripts/run_cloud_moe_gate.py`](scripts/run_cloud_moe_gate.py)。**尾部退步说明与缓解方案**：仅优化加性均值 KL 的 `AutoKL-DP` 将全部 38 个中间层 `ffn_down_exps.weight`（`blk.{5..42}`）从基线 `Q3_K`（`3.4375 bpw`）降档为 `Q2_K`（`2.625 bpw`），导致两套语料的 `Max KLD` 均上升（WikiText-2 `7.5873 → 9.2834`、`+22.35%`；FineWeb-Edu `10.3957 → 12.9925`、`+24.98%`；`research-harness claim-check --claim no-regression` 返回 `exit=2`）。新增的 `AutoKL-Minimax-DP`（`--split-ffn-down --auto-minimax` / `solve_minimax_mckp_dp`）已在本地代理回放中消除该逐张量尾部放大（[benchmarks/autokl_minimax_dp_surrogate_audit.json](benchmarks/autokl_minimax_dp_surrogate_audit.json)，`verification_scope = "local_comparison"`、`source_type = "surrogate_replay"`，`claim-check` 返回 `exit=0`）；真实 30B GPU 逐 token `Max KLD` 与新文档长尾复验仍待在 Colab/A100 上独立执行。*

### 跨架构系统案例：`ne0 % 256` 块对齐回退建模（`Gemma-4-26B-A4B`）

在 `master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF`（128 专家 MoE，`ffn_down_exps.weight` 的 `ne0 = 704` 可被 32 整除但不可被 `QK_K = 256` 整除）上，上游 `llama-quantize` 会将 K-Quant/IQ 静默升档回退为 `IQ4_NL`（`4.50 bpw`）。未建模块对齐的 DP 规划器会多撑出 **`+12.28%`**（`11.88 GB`，被 `IsoByte-Arena` 自动拦截为 `BLOAT`）；加入逐张量 `ne0 % 256` 回退建模后，实际体积误差降至 **`-0.009%`**（`10.5818 GB` vs 基线 `10.5827 GB`，详见 [benchmarks/gemma4_26b_ne0_alignment.json](benchmarks/gemma4_26b_ne0_alignment.json)）。

---

## 核心工程发现：为什么朴素 Hessian 精修会在严格跨域下反噬？

研发过程中我们执行了严格的跨域消融实验，暴露出传统 GPTQ 式标量加性岭阻尼（`H + 0.05 · mean(diag(H)) · I`）在 SwiGLU / Gated DeltaNet 架构（`Qwen3.5-9B`）上的隐蔽失效模式：

| `KQuant-Refine` 求解器配置 | 校准 → 评测 | `Q3_K ffn_down` L2 误差比 | 严格 OOD WikiText-2 Δ KLD | Same Top-1 Δ |
| :--- | :---: | :---: | :---: | :---: |
| 朴素加性阻尼（`0.05`）+ 无锚定 scale 精修 | FineWeb → WikiText-2 | `2.11×`（权重漂移） | `+4.09%`（退化） | `-0.77pp` |
| 朴素加性阻尼（`0.05`），锚定 scale | FineWeb → WikiText-2 | `2.20×`（权重漂移） | `+2.30%`（退化） | `-0.91pp` |
| **Ledoit-Wolf 收缩（`0.25`）+ AdaRound `±1` 信赖域** | **FineWeb → WikiText-2** | **严格受界（`\|Δq\| <= 1`）** | **`-6.64%`（胜出）** | **`+0.54pp`** |

*上述开发期消融可通过 `scripts/run_cloud_9b_gate.py` 配合 `JF_DIAG_SHRINK=0 JF_MAX_Q_STEP=-1 JF_POLISH_SCALES={0,1}` 与默认参数（`JF_DIAG_SHRINK=0.25 JF_MAX_Q_STEP=1 JF_POLISH_SCALES=0`）直接复现。*

**根因解析**：SwiGLU `ffn_down` 输入激活的跨通道方差跨越 `10,000×`。标量加性阻尼对离群通道几乎 0 正则（`99.995%` 未收缩），导致无约束坐标下降狂跳 `±2..±3` 量化档位死记校准域局部相关性——同域测试（WikiText-2 train → test）看似 `-14.98%`，一到严格跨域却反退 `+2.30%`。

改为**尺度不变 Ledoit-Wolf 对角收缩**（`H_reg = (1 - s) H + s diag(H) + λ I`，默认 `s = 0.25`）并叠加 **AdaRound / BRECQ `±1` 信赖域约束**（`|q - q_init| <= 1`，默认锚定 `llama-quantize --imatrix` 缩放因子）后，彻底消灭了零空间过拟合，使严格 OOD WikiText-2 从 `+2.30%` 退化一举反转为 **`-6.64%` KLD / `-8.21%` P99 / `+0.54pp` Top-1**，同时在独立留出 FineWeb-Edu 上拿下 **`-9.65%` KLD / `+1.04pp` Top-1**。

> [!NOTE]
> **诚实边界与使用须知**
> 1. **极端孤立尾部分位**：Mean KLD、P99 KLD、Same-Top-1 与 PPL 在两套基准上均以 0 字节增量一致改善，但极端孤立点略有微升（WikiText-2 `99.9% KLD` `3.67 → 4.86`；FineWeb-Edu `Max KLD` `9.09 → 9.85`）。
> 2. **专注标量 K-Quant（不含矢量 IQ 码本）**：`KQuant-Refine` 原生面向 `llama.cpp` 位精确标量 `block_q2_K`（`84B/256w`）与 `block_q3_K`（`110B/256w`）；矢量码本 `IQ1_*` / `IQ2_*` / `IQ3_*` 不在 `KQuant-Refine` 范围内，而由 `AutoKL-DP` 调度上游 `llama-quantize --imatrix` 生成。
> 3. **`AutoKL-DP` Dense vs 稀疏 MoE（统计显著性边界）**：在 Dense `Qwen3.5-9B` 纯先验模式下，`AutoKL-DP` 在 FineWeb-Edu 上的 Mean KLD 变化（`-0.69%`，`-0.001782 ± 0.009398`）属于 **`INCONCLUSIVE`（`z = -0.19`，95% CI 跨越 0）**，而在 WikiText-2 上为 `+3.16%` 退化（`+0.006325 ± 0.006110`，`z = +1.04`，95% CI 跨越 0；因保护 248K `token_embd` `+227 MiB` 与 `blk.32` MTP `+16 MiB` 换取了更低 PPL/P99/Max KLD）。与之形成鲜明对比的是真正具备统计显著性的两类胜出：**Dense 9B 上的 `KQuant-Refine`**（WikiText-2 `z = -2.17` / FineWeb-Edu `z = -2.73`，`0B` 增量）以及 **稀疏 MoE `Qwen3-30B-A3B` 上的 `AutoKL-DP`**（WikiText-2 `-30.42%`, `z = -8.93` / FineWeb-Edu `-24.82%`, `z = -5.58`，体积还小 `-0.04%`）。
> 4. **零旋转铁律**：严禁在 `llama-quantize --imatrix` 前施加全局 Hadamard 旋转——标准 `llama.cpp` K-Quant 依赖轴对齐的 `imatrix` 统计特性。

---

## 快速安装与上手

```bash
git clone https://github.com/h1neolzr7f/jumping-forge.git
cd jumping-forge

# 纯 NumPy 轻量核心（AutoKL-DP、GGUF I/O、Q2_K/Q3_K NumPy 精修、VSD-MTP 审计、IsoByte-Arena）：
pip install -e .

# 启用 PyTorch GPU/CPU 加速 Hessian 精修、Gumbel-STE 与 BF16 MTP 对齐：
pip install -e ".[torch]"
```

```bash
jumping-forge doctor
jumping-forge inspect model-bf16.gguf
jumping-forge compile model-bf16.gguf --vram-gib 16.0 --out-dir ./build_plan
jumping-forge calib --input my_corpus.jsonl --output calib.txt
jumping-forge refine baseline-q2_k.gguf --ref-gguf model-bf16.gguf --output refined-q2_k.gguf --format q2_k
jumping-forge audit-mtp --logits-npz mtp_probe.npz
jumping-forge arena metrics.json --strict --out-svg arena.svg --out-md arena.md
```

完整复现脚本见 [`scripts/run_cloud_9b_gate.py`](scripts/run_cloud_9b_gate.py) 与 [`scripts/run_cloud_moe_gate.py`](scripts/run_cloud_moe_gate.py)。

**可复现性与统计方法说明**：[`benchmarks/`](benchmarks/README.md) 中提交的 JSON 仅保存 `llama-perplexity --kl-divergence` 输出的 32-chunk 聚合 `mean_kld` / `se_kld`（不含逐 chunk 原始数组），因此文中 z 检验均为保守的非配对 Wald 检验；若需运行配对逐 chunk bootstrap，需在评测脚本中开启逐 chunk 落盘（如扩展 `--dump-per-chunk` 参数）后重跑评测。

---

## JumpingLabs（`master-is-six`）开源参考模型矩阵

Jumping-Forge 诞生并持续服务于我们在 Hugging Face 开源的 **Jumping** 后训练模型家族（[`huggingface.co/master-is-six`](https://huggingface.co/master-is-six)）：

| 模型仓库 | 架构 | 定位与特点 |
| :--- | :--- | :--- |
| [`master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF) | 35B-A3B MoE | 旗舰去审查角色扮演与长文创作 GGUF 全家桶 |
| [`master-is-six/Qwen4-35B-A3B-RP-Uncensored-Orca-RCO-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-Orca-RCO-GGUF) | 35B-A3B MoE | 超低显存动态混合精度 GGUF 专项版 |
| [`master-is-six/Jumping-Omni-Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen4-35B-A3B-Uncensored-GGUF) | 35B-A3B MoE | 通用全能后训练旗舰 |
| [`master-is-six/Qwen4-35B-A3B-Coder-Uncensored-Abliterated-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-Coder-Uncensored-Abliterated-GGUF) | 35B-A3B MoE | 代码与智能体工具调用专项版 |
| [`master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF) | 9B Hybrid SSM | 本仓库严格 OOD 双榜实测参考模型 |

---

## 引用与开源协议

如果您在研究或工程中使用了 Jumping-Forge 或其跨域量化发现，欢迎引用我们的 Zenodo 技术预印本（[`10.5281/zenodo.25171690`](https://doi.org/10.5281/zenodo.25171690)）：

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

- 采用 **Apache-2.0** 协议开源，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
- 全量洁净室自研，未复制任何无开源许可证第三方量化工具代码；`block_q2_K` / `block_q3_K` 二进制布局与标量参考测试向量严格对齐上游 MIT 协议的 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 公开规范（已在 [NOTICE](NOTICE) 注明）。
