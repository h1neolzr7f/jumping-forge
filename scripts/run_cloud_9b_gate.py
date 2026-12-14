#!/usr/bin/env python3
"""End-to-End Real-GPU 9B Strict Out-of-Domain Iso-Byte Benchmark Script.

Tests on real `master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored` + real upstream `llama.cpp`:
  1. Bit-exactness of `KQuant-Refine` Q2_K pack/unpack against real `llama-quantize` output.
  2. Engine 2 (`KQuant-Refine`) GPU Hessian-coupled refinement on ALL Q2_K tensors (0.00% size delta),
     evaluated via real `llama-perplexity --kl-divergence` against `Q8_0` on WikiText-2.
     Hard stop-loss gate: checks whether real KLD reduction >= 15.0% at 0 extra bytes!
  3. Engine 1 (`AutoKL-DP`) architecture-agnostic planner executed directly on real `llama-quantize`
     under strict <= +0.5% iso-byte budget vs uniform Q2_K, evaluated in `IsoByte-Arena`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from jumping_forge.autokl_dp import plan_gguf_quantization
from jumping_forge.gguf_io import GGMLType, GGUFModelReader, replace_gguf_tensors_inplace
from jumping_forge.isobyte_arena import (
    ModelEvalMetrics,
    compare_isobyte_candidates,
    render_arena_markdown,
    render_arena_svg,
)
from jumping_forge.kquant_refine import (
    pack_q2_k_components,
    pack_q3_k_components,
    refine_q2_k_tensor,
    refine_q3_k_tensor,
    unpack_q2_k_components,
    unpack_q3_k_components,
)

# Disjoint multi-domain calibration texts (strictly NO WikiText-2 overlap!)
CALIB_SEEDS = [
    "In numerical linear algebra, the condition number kappa(A) = ||A|| ||A^-1|| bounds relative perturbation sensitivity when solving A x = b via preconditioned conjugate gradient or Cholesky factorization.",
    "def dijkstra(graph: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:\n    import heapq\n    dist = {src: 0.0}\n    pq = [(0.0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 1e18): continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, 1e18):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist",
    "SELECT service, percentile_cont(0.99) WITHIN GROUP (ORDER BY duration_ms) AS p99_ms, COUNT(*) AS reqs FROM http_spans WHERE ts >= NOW() - INTERVAL '1 hour' GROUP BY service HAVING COUNT(*) > 100 ORDER BY p99_ms DESC;",
    "在分布式KV缓存调度与低比特量化系统中，离线校准激活的协方差矩阵 H = X^T X 包含了通道间的二阶相关性；相比仅保留对角线方差的 imatrix，显式利用非对角项进行块坐标下降能够显著降低极端 2-bit 格点的输出重构误差。",
    "Rain drummed steadily against the conservatory glass while the archivist catalogued nineteenth-century maritime charts, cross-referencing tidal tables against faded pencil annotations in the margins.",
    "static uint64_t splitmix64(uint64_t *state) { uint64_t z = (*state += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }",
    '{"tool_call": {"name": "search_inventory", "arguments": {"warehouse": "eu-central-2", "sku_prefix": "NV-", "in_stock_only": true, "limit": 25}}}',
    "For a strongly convex L-smooth objective f(x), Nesterov accelerated gradient descent achieves O(1/k^2) convergence in function value and linear convergence with rate 1 - sqrt(mu/L) under momentum parameter beta = (sqrt(L)-sqrt(mu))/(sqrt(L)+sqrt(mu)).",
]


def _run(cmd: list[str], log_path: Path | None = None, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if log_path is not None:
        log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        print(proc.stdout[-3000:], flush=True)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def _parse_kld_output(txt: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m_mean = re.search(r"Mean\s+KLD:\s*([0-9.eE+-]+)\s*(?:\+/-|±)\s*([0-9.eE+-]+)", txt)
    if m_mean:
        out["mean_kld"] = float(m_mean.group(1))
        out["se_kld"] = float(m_mean.group(2))
    m_max = re.search(r"Maximum\s+KLD:\s*([0-9.eE+-]+)", txt)
    if m_max:
        out["max_kld"] = float(m_max.group(1))
    m_p99 = re.search(r"99\.0%\s+KLD:\s*([0-9.eE+-]+)", txt)
    if m_p99:
        out["p99_kld"] = float(m_p99.group(1))
    m_top1 = re.search(r"Same top p:\s*([0-9.eE+-]+)\s*(?:%|(?:\+/-|±)\s*[0-9.eE+-]+\s*%)", txt)
    if m_top1:
        out["same_top1_pct"] = float(m_top1.group(1))
    m_ppl = re.search(r"(?:Mean PPL\(Q\)\s*:|Final estimate:\s*PPL\s*=)\s*([0-9.eE+-]+)", txt)
    if m_ppl:
        out["ppl"] = float(m_ppl.group(1))
    if "mean_kld" not in out:
        raise RuntimeError(f"Could not parse KLD from llama-perplexity output:\n{txt[-2000:]}")
    out.setdefault("p99_kld", out["mean_kld"])
    out.setdefault("max_kld", out["p99_kld"])
    out.setdefault("same_top1_pct", 0.0)
    return out


def _gguf_to_hf_linear_name(gguf_name: str) -> str | None:
    """Map standard Qwen3.5/Llama GGUF linear weight names to HF PyTorch module names."""
    m = re.match(r"^blk\.(\d+)\.(.+)\.weight$", gguf_name)
    if not m:
        return None
    idx, suf = m.group(1), m.group(2)
    mapping = {
        "attn_q": f"model.layers.{idx}.self_attn.q_proj",
        "attn_k": f"model.layers.{idx}.self_attn.k_proj",
        "attn_v": f"model.layers.{idx}.self_attn.v_proj",
        "attn_output": f"model.layers.{idx}.self_attn.o_proj",
        "attn_gate": f"model.layers.{idx}.self_attn.g_proj",
        "ffn_gate": f"model.layers.{idx}.mlp.gate_proj",
        "ffn_up": f"model.layers.{idx}.mlp.up_proj",
        "ffn_down": f"model.layers.{idx}.mlp.down_proj",
        "ssm_out": f"model.layers.{idx}.linear_attn.out_proj",
        "ssm_in": f"model.layers.{idx}.linear_attn.in_proj_qkv",
        "ssm_beta_alpha": f"model.layers.{idx}.linear_attn.in_proj_a",
    }
    return mapping.get(suf)


def _prepare_wikitext2_and_strict_ood_calib(work: Path) -> tuple[Path, list[str], str]:
    """Load WikiText-2 test split strictly for eval, and 100% NON-Wikipedia OOD text for calibration."""
    from datasets import load_dataset

    wt_path = work / "wikitext2_test.txt"
    if not wt_path.exists():
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_path.write_text("\n".join(ds["text"]), encoding="utf-8")

    # Start with our 8 curated non-Wiki multi-domain seeds FIRST (never truncated!)
    calib_texts: list[str] = list(CALIB_SEEDS)
    calib_source = "curated_seeds_only"

    # Stream strictly non-Wikipedia OOD web/educational text (FineWeb-Edu -> C4 fallback)
    for ds_name, ds_cfg, split_name, field in [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ("allenai/c4", "en", "train", "text"),
    ]:
        try:
            stream = load_dataset(ds_name, ds_cfg, split=split_name, streaming=True)
            added = 0
            for row in stream:
                txt = str(row.get(field, "")).strip()
                # Explicitly exclude any Wikipedia-derived text to guarantee strict OOD vs WikiText-2
                if len(txt) < 1200 or "wikipedia" in txt.lower():
                    continue
                calib_texts.append(txt[:4000])
                added += 1
                if added >= 128:
                    break
            if added >= 64:
                calib_source = f"strict_ood:{ds_name}/{ds_cfg} ({added} non-wiki web) + {len(CALIB_SEEDS)} multi-domain seeds"
                break
        except Exception as exc:
            print(f"  [WARN] OOD stream {ds_name} unavailable ({exc}); trying fallback...", flush=True)

    return wt_path, calib_texts, calib_source


def main() -> int:
    t0 = time.time()
    work = Path("/content/jf_gate2_9b")
    work.mkdir(parents=True, exist_ok=True)
    llama_bin = Path(os.environ.get("JF_LLAMA_BIN", "/content/bin/sm80/bin"))
    if not (llama_bin / "llama-quantize").exists():
        llama_bin = Path("/content/llama.cpp/build/bin")
    llama_q = str(llama_bin / "llama-quantize")
    llama_ppl = str(llama_bin / "llama-perplexity")
    run_env = os.environ.copy()
    run_env["LD_LIBRARY_PATH"] = f"{llama_bin}:{run_env.get('LD_LIBRARY_PATH', '')}"

    convert_py = Path(os.environ.get("JF_CONVERT_PY", "/content/llama.cpp/convert_hf_to_gguf.py"))
    if not convert_py.exists():
        cached_conv = work / "llama_src" / "convert_hf_to_gguf.py"
        if not cached_conv.exists():
            _run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(work / "llama_src")])
        convert_py = cached_conv

    bf16_repo = os.environ.get("JF_BF16_REPO", "master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored")
    gguf_repo = os.environ.get("JF_GGUF_REPO", "master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF")

    from huggingface_hub import hf_hub_download, snapshot_download

    print("[1/6] Downloading Q8_0 reference, imatrix, and BF16 HF checkpoint via native HF Hub...", flush=True)
    q8_path = Path(
        hf_hub_download(
            repo_id=gguf_repo,
            filename="Jumping-Omni-Qwen3.5-9B-Uncensored-Q8_0.gguf",
            local_dir=str(work / "hf_gguf"),
        )
    )
    imatrix_path = Path(
        hf_hub_download(
            repo_id=gguf_repo,
            filename="Jumping-Omni-Qwen3.5-9B-Uncensored.imatrix",
            local_dir=str(work / "hf_gguf"),
        )
    )
    bf16_dir = Path(
        snapshot_download(
            repo_id=bf16_repo,
            local_dir=str(work / "hf_bf16"),
            ignore_patterns=["*.md", "*.svg", "*.jpg", "*.png"],
        )
    )

    print("[2/6] Converting BF16 HF checkpoint to GGUF and building Uniform Q2_K baseline...", flush=True)
    bf16_gguf = work / "model-bf16.gguf"
    if not bf16_gguf.exists():
        _run(
            [
                sys.executable,
                str(convert_py),
                str(bf16_dir),
                "--outfile",
                str(bf16_gguf),
                "--outtype",
                "bf16",
            ],
            log_path=work / "convert_bf16.log",
            env=run_env,
        )

    base_q2_gguf = work / "baseline-q2_k.gguf"
    if not base_q2_gguf.exists():
        _run(
            [llama_q, "--imatrix", str(imatrix_path), str(bf16_gguf), str(base_q2_gguf), "Q2_K"],
            log_path=work / "quant_base_q2k.log",
            env=run_env,
        )

    # Bit-exactness audit on real llama-quantize Q2_K and Q3_K outputs
    q2_reader = GGUFModelReader(base_q2_gguf)
    q2_tensors = [n for n, t in q2_reader.tensors.items() if t.ggml_type == GGMLType.Q2_K]
    q3_tensors = [n for n, t in q2_reader.tensors.items() if t.ggml_type == GGMLType.Q3_K]
    print(f"  Discovered {len(q2_tensors)} Q2_K + {len(q3_tensors)} Q3_K tensors in {base_q2_gguf.name}", flush=True)
    q2_checked = q2_tensors[:10]
    q3_checked = q3_tensors[:10]
    for tname in q2_checked:
        raw = q2_reader.read_tensor_bytes(tname)
        assert pack_q2_k_components(*unpack_q2_k_components(raw)) == raw
    for tname in q3_checked:
        raw = q2_reader.read_tensor_bytes(tname)
        assert pack_q3_k_components(*unpack_q3_k_components(raw)) == raw
    print(
        f"  [PASS] Bit-exact Q2_K & Q3_K pack(unpack(raw)) == raw verified on "
        f"{len(q2_checked)}/{len(q2_tensors)} Q2_K + {len(q3_checked)}/{len(q3_tensors)} Q3_K sampled tensors!",
        flush=True,
    )

    print("[3/6] Computing Q8_0 WikiText-2 reference logits & Baseline Q2_K KLD...", flush=True)
    wt_path, calib_texts, calib_source = _prepare_wikitext2_and_strict_ood_calib(work)
    print(f"  Calibration source (strict OOD): {calib_source} (total={len(calib_texts)} docs)", flush=True)
    kld_base_file = work / "q8_wt2_32.kld"
    chunks = 32
    if not kld_base_file.exists():
        _run(
            [
                llama_ppl,
                "-m",
                str(q8_path),
                "-f",
                str(wt_path),
                "--chunks",
                str(chunks),
                "-ngl",
                "99",
                "--kl-divergence-base",
                str(kld_base_file),
            ],
            log_path=work / "ppl_q8_base.log",
            env=run_env,
        )

    base_kld_log = work / "kld_base_q2k.log"
    if base_kld_log.exists() and "Mean    KLD:" in base_kld_log.read_text(encoding="utf-8", errors="replace"):
        base_kld_out = base_kld_log.read_text(encoding="utf-8")
    else:
        base_kld_out = _run(
            [
                llama_ppl,
                "-m",
                str(base_q2_gguf),
                "-f",
                str(wt_path),
                "--chunks",
                str(chunks),
                "-ngl",
                "99",
                "--kl-divergence",
                "--kl-divergence-base",
                str(kld_base_file),
            ],
            log_path=base_kld_log,
            env=run_env,
        )
    base_metrics_raw = _parse_kld_output(base_kld_out)
    print(f"  Baseline Q2_K: {base_metrics_raw}", flush=True)

    print("[4/6] Engine 2 (KQuant-Refine): Collecting real layer Hessians & refining Q2_K tensors on GPU...", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(bf16_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(bf16_dir),
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            str(bf16_dir),
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        )
    model.eval()

    # Map BOTH Q2_K and Q3_K tensors inside baseline-q2_k.gguf to live HF Linear modules!
    kquant_tensors = q2_tensors + q3_tensors
    module_map = dict(model.named_modules())
    target_hf_names: dict[str, str] = {}
    for gname in kquant_tensors:
        hf_name = _gguf_to_hf_linear_name(gname)
        if hf_name and hf_name in module_map:
            target_hf_names[gname] = hf_name
        elif hf_name and f"language_model.{hf_name}" in module_map:
            target_hf_names[gname] = f"language_model.{hf_name}"

    print(f"  Mapped {len(target_hf_names)} / {len(kquant_tensors)} Q2_K+Q3_K tensors to live HF Linear modules.", flush=True)

    hessians: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    active_mask: list[torch.Tensor | None] = [None]
    hooks = []

    def _make_hook(mname: str):
        def _hook(_mod, inp, _out):
            t = inp[0].detach()
            m = active_mask[0]
            if m is not None and t.ndim == 3 and m.shape[:2] == t.shape[:2]:
                x = t[m.bool()].float()
            else:
                x = t.reshape(-1, t.shape[-1]).float()
            if x.shape[0] == 0:
                return
            h_inc = x.T @ x
            if mname not in hessians:
                hessians[mname] = h_inc.cpu()
                counts[mname] = int(x.shape[0])
            else:
                hessians[mname] += h_inc.cpu()
                counts[mname] += int(x.shape[0])
        return _hook

    for mname in sorted(set(target_hf_names.values())):
        hooks.append(module_map[mname].register_forward_hook(_make_hook(mname)))

    t_h = time.time()
    batch_size = 4
    docs_used = [t for t in calib_texts[:136] if len(t) >= 32]
    with torch.no_grad():
        for i in range(0, len(docs_used), batch_size):
            batch = docs_used[i : i + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to("cuda")
            active_mask[0] = enc.get("attention_mask")
            model(**enc, use_cache=False)
    active_mask[0] = None

    for hk in hooks:
        hk.remove()
    print(f"  Collected strict-OOD Hessians over {len(docs_used)} docs in {time.time() - t_h:.1f}s.", flush=True)

    hf_weights_meta = {
        mname: module_map[mname].weight.detach().to(torch.float16).cpu()
        for mname in set(target_hf_names.values())
    }
    del model
    torch.cuda.empty_cache()

    damp_ratio = float(os.environ.get("JF_DAMP_RATIO", "0.05"))
    diag_shrink = float(os.environ.get("JF_DIAG_SHRINK", "0.25"))
    max_q_step = int(os.environ.get("JF_MAX_Q_STEP", "1"))
    n_sweeps = int(os.environ.get("JF_N_SWEEPS", "3"))
    polish_scales = os.environ.get("JF_POLISH_SCALES", "0") == "1"
    print(
        f"  Refining with damp_ratio={damp_ratio}, diag_shrink={diag_shrink}, "
        f"max_q_step={max_q_step}, n_sweeps={n_sweeps}, polish_scales={polish_scales}",
        flush=True,
    )

    # ALWAYS read reference weights from model-bf16.gguf AND verify exact parity with HF weight
    # before attaching HF input Hessians (auto-skips permuted weights like Qwen3.5 ssm_out!)
    bf16_reader = GGUFModelReader(bf16_gguf)
    replacements: dict[str, bytes] = {}
    layer_stats: list[dict[str, Any]] = []
    skipped_permuted: list[str] = []
    t_ref = time.time()
    for idx_t, (gname, mname) in enumerate(target_hf_names.items(), 1):
        if mname not in hessians or counts.get(mname, 0) == 0:
            continue
        w_gguf = bf16_reader.read_tensor_dequantized(gname)
        w_hf = hf_weights_meta[mname].float().numpy()
        # ssm_beta_alpha stacks (in_proj_b, in_proj_a) along output rows; verify input dim & sub-block parity!
        is_stacked_ba = gname.endswith("ssm_beta_alpha.weight")
        if is_stacked_ba:
            if w_gguf.shape[1] != w_hf.shape[1] or w_gguf.shape[0] != 2 * w_hf.shape[0]:
                skipped_permuted.append(gname)
                continue
            half_a = w_gguf[: w_hf.shape[0]]
            half_b = w_gguf[w_hf.shape[0] :]
            if min(float(np.max(np.abs(half_a - w_hf))), float(np.max(np.abs(half_b - w_hf)))) > 1e-2:
                skipped_permuted.append(gname)
                continue
        elif w_gguf.shape != w_hf.shape or float(np.max(np.abs(w_gguf - w_hf))) > 1e-2:
            skipped_permuted.append(gname)
            continue
        h_np = (hessians[mname] / float(counts[mname])).numpy().astype(np.float32)
        init_b = q2_reader.read_tensor_bytes(gname)
        gtype = q2_reader.tensors[gname].ggml_type
        if gtype == GGMLType.Q2_K:
            res = refine_q2_k_tensor(
                w_gguf,
                hessian=h_np,
                init_bytes=init_b,
                n_sweeps=n_sweeps,
                use_torch_hessian=True,
                damp_ratio=damp_ratio,
                polish_scales=polish_scales,
                diag_shrink=diag_shrink,
                max_q_step=max_q_step,
            )
        else:
            res = refine_q3_k_tensor(
                w_gguf,
                hessian=h_np,
                init_bytes=init_b,
                n_sweeps=n_sweeps,
                use_torch_hessian=True,
                damp_ratio=damp_ratio,
                polish_scales=polish_scales,
                diag_shrink=diag_shrink,
                max_q_step=max_q_step,
            )
        replacements[gname] = res.packed_bytes
        layer_stats.append(
            {
                "tensor": gname,
                "init_mse": res.init_mse,
                "refined_mse": res.refined_mse,
                "mse_reduction_pct": res.mse_reduction_pct,
            }
        )
        if idx_t % 25 == 0 or idx_t == len(target_hf_names):
            mean_red = float(np.mean([s["mse_reduction_pct"] for s in layer_stats])) if layer_stats else 0.0
            print(
                f"  Processed {idx_t}/{len(target_hf_names)} (refined={len(replacements)}, "
                f"skipped_permuted={len(skipped_permuted)}) in {time.time()-t_ref:.1f}s "
                f"(mean H-MSE drop: {mean_red:.2f}%)",
                flush=True,
            )

    del hessians, hf_weights_meta
    torch.cuda.empty_cache()

    refined_q2_gguf = work / "refined-q2_k.gguf"
    patch_rep = replace_gguf_tensors_inplace(
        base_q2_gguf, refined_q2_gguf, replacements=replacements, verify_untouched=True
    )
    assert patch_rep["size_delta_bytes"] == 0, "Expected 0-byte size delta for in-place Q2_K refinement!"

    ref_kld_out = _run(
        [
            llama_ppl,
            "-m",
            str(refined_q2_gguf),
            "-f",
            str(wt_path),
            "--chunks",
            str(chunks),
            "-ngl",
            "99",
            "--kl-divergence",
            "--kl-divergence-base",
            str(kld_base_file),
        ],
        log_path=work / "kld_refined_q2k.log",
        env=run_env,
    )
    ref_metrics_raw = _parse_kld_output(ref_kld_out)
    kld_drop_pct = (
        (base_metrics_raw["mean_kld"] - ref_metrics_raw["mean_kld"]) / base_metrics_raw["mean_kld"]
    ) * 100.0
    print(f"  Refined Q2_K (0B delta): {ref_metrics_raw} | KLD drop: {kld_drop_pct:+.2f}%", flush=True)

    print("[5/6] Engine 1 (AutoKL-DP): Real llama-quantize iso-byte build & KLD check...", flush=True)
    target_gib = base_q2_gguf.stat().st_size / (1024**3)
    plan = plan_gguf_quantization(bf16_gguf, target_vram_gib=target_gib, token_embd_on_gpu=True)
    autokl_gguf = work / "autokl-dp-isobyte.gguf"
    flags = plan.llama_quantize_args[:-1]
    default_tier = plan.llama_quantize_args[-1]
    if autokl_gguf.exists() and (work / "kld_autokl_dp.log").exists():
        autokl_kld_out = (work / "kld_autokl_dp.log").read_text(encoding="utf-8", errors="ignore")
    else:
        _run(
            [llama_q, "--imatrix", str(imatrix_path), *flags, str(bf16_gguf), str(autokl_gguf), default_tier],
            log_path=work / "quant_autokl_dp.log",
            env=run_env,
        )
        autokl_kld_out = _run(
            [
                llama_ppl,
                "-m",
                str(autokl_gguf),
                "-f",
                str(wt_path),
                "--chunks",
                str(chunks),
                "-ngl",
                "99",
                "--kl-divergence",
                "--kl-divergence-base",
                str(kld_base_file),
            ],
            log_path=work / "kld_autokl_dp.log",
            env=run_env,
        )
    autokl_metrics_raw = _parse_kld_output(autokl_kld_out)
    print(f"  AutoKL-DP: {autokl_metrics_raw} | size={autokl_gguf.stat().st_size}", flush=True)

    print("[6/6] Engine 4 (IsoByte-Arena): Generating verified report, SVG, and SHA-256 manifest...", flush=True)
    m_base = ModelEvalMetrics(
        name="Baseline Uniform Q2_K (imatrix)",
        size_bytes=base_q2_gguf.stat().st_size,
        **base_metrics_raw,
    )
    m_ref = ModelEvalMetrics(
        name="Jumping-Forge KQuant-Refine (0B)",
        size_bytes=refined_q2_gguf.stat().st_size,
        **ref_metrics_raw,
    )
    m_auto = ModelEvalMetrics(
        name="Jumping-Forge AutoKL-DP (Prior)",
        size_bytes=autokl_gguf.stat().st_size,
        **autokl_metrics_raw,
    )
    arena = compare_isobyte_candidates(
        baseline=m_base,
        candidates=[m_ref, m_auto],
        title="Jumping-Forge · Qwen3.5-9B Strict OOD Iso-Byte Arena (llama.cpp)",
        max_size_delta_pct=0.5,
        strict=False,
    )

    md = render_arena_markdown(arena)
    svg = render_arena_svg(arena)
    (work / "gate2_9b_arena.md").write_text(md, encoding="utf-8")
    (work / "gate2_9b_arena.svg").write_text(svg, encoding="utf-8")

    q2k_refined_cnt = sum(1 for n in replacements if q2_reader.tensors[n].ggml_type == GGMLType.Q2_K)
    q3k_refined_cnt = sum(1 for n in replacements if q2_reader.tensors[n].ggml_type == GGMLType.Q3_K)
    summary = {
        "model": bf16_repo,
        "calibration_source": calib_source,
        "calibration_docs": len(calib_texts),
        "damp_ratio": damp_ratio,
        "diag_shrink": diag_shrink,
        "max_q_step": max_q_step,
        "n_sweeps": n_sweeps,
        "polish_scales": polish_scales,
        "elapsed_sec": round(time.time() - t0, 1),
        "kquant_tensors_total": len(q2_tensors) + len(q3_tensors),
        "q2k_tensors_total": len(q2_tensors),
        "q3k_tensors_total": len(q3_tensors),
        "kquant_tensors_refined": len(replacements),
        "q2k_tensors_refined": q2k_refined_cnt,
        "q3k_tensors_refined": q3k_refined_cnt,
        "mean_layer_mse_reduction_pct": round(
            float(np.mean([s["mse_reduction_pct"] for s in layer_stats])) if layer_stats else 0.0, 3
        ),
        "kquant_kld_reduction_pct": round(kld_drop_pct, 3),
        "stop_loss_gate_15pct_pass": bool(kld_drop_pct >= 15.0),
        "patch_report": patch_rep,
        "autokl_plan": plan.to_dict(),
        "arena": arena.to_dict(),
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (work / "gate2_9b_arena.md", work / "gate2_9b_arena.svg")
        },
    }
    (work / "gate2_9b_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Secondary disjoint held-out FineWeb-Edu evaluation (docs #400+, 100% disjoint from calibration)
    from datasets import load_dataset

    fw_eval = work / "fineweb_heldout.txt"
    if not fw_eval.exists():
        stream = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        fw_docs = []
        for idx_fw, row in enumerate(stream):
            if idx_fw < 400:
                continue
            txt = str(row.get("text", "")).strip()
            if len(txt) < 1200 or "wikipedia" in txt.lower():
                continue
            fw_docs.append(txt)
            if len(fw_docs) >= 60:
                break
        fw_eval.write_text("\n\n".join(fw_docs), encoding="utf-8")

    kld_fw_base = work / "q8_fw_32.kld"
    if not kld_fw_base.exists():
        _run(
            [llama_ppl, "-m", str(q8_path), "-f", str(fw_eval), "--chunks", str(chunks), "-ngl", "99", "--kl-divergence-base", str(kld_fw_base)],
            log_path=work / "ppl_q8_fw_base.log",
            env=run_env,
        )
    fw_summary: dict[str, Any] = {}
    for key, mpath in [("baseline_q2_k", base_q2_gguf), ("kquant_refine_0b", refined_q2_gguf), ("autokl_dp_prior", autokl_gguf)]:
        out_fw = _run(
            [llama_ppl, "-m", str(mpath), "-f", str(fw_eval), "--chunks", str(chunks), "-ngl", "99", "--kl-divergence", "--kl-divergence-base", str(kld_fw_base)],
            log_path=work / f"kld_fw_{key}.log",
            env=run_env,
        )
        fw_summary[key] = _parse_kld_output(out_fw)
    (work / "gate2_9b_fineweb_heldout.json").write_text(
        json.dumps(fw_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + md, flush=True)
    print(json.dumps({"calibration_source": calib_source, "stop_loss_gate_15pct_pass": summary["stop_loss_gate_15pct_pass"], "kquant_kld_reduction_pct": summary["kquant_kld_reduction_pct"], "elapsed_sec": summary["elapsed_sec"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
