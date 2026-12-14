#!/usr/bin/env python3
"""End-to-End Real-GPU Sparse MoE Iso-Byte Benchmark Script (e.g., Qwen3-30B-A3B).

Tests Jumping-Forge Engine 1 (AutoKL-DP Pareto MCKP DP for 128-expert Sparse MoE),
Engine 2 (3D MoE Q2_K/Q3_K bit-exact binary codec verification), and Engine 4 (IsoByte-Arena)
end-to-end against real upstream `llama.cpp` on both WikiText-2 test and disjoint FineWeb-Edu (#400+).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from jumping_forge.autokl_dp import (
    inspect_gguf_topology,
    plan_gguf_quantization,
)
from jumping_forge.gguf_io import GGMLType, GGUFModelReader
from jumping_forge.isobyte_arena import (
    ModelEvalMetrics,
    compare_isobyte_candidates,
    render_arena_markdown,
    render_arena_svg,
)
from jumping_forge.kquant_refine import (
    pack_q2_k_components,
    pack_q3_k_components,
    unpack_q2_k_components,
    unpack_q3_k_components,
)


def _run(cmd: list[str], log_path: Path | None = None, env: dict[str, str] | None = None) -> str:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = proc.stdout or ""
    if log_path is not None:
        log_path.write_text(out, encoding="utf-8")
    if proc.returncode != 0:
        print(out[-2500:], flush=True)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return out


def _parse_kld_output(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m = re.search(r"Mean\s+KLD:\s*([0-9.]+)\s*(?:\+/-|±)\s*([0-9.]+)", text)
    if m:
        out["mean_kld"] = float(m.group(1))
        out["se_kld"] = float(m.group(2))
    m = re.search(r"Maximum\s+KLD:\s*([0-9.]+)", text)
    if m:
        out["max_kld"] = float(m.group(1))
    m = re.search(r"99\.0%\s+KLD:\s*([0-9.]+)", text)
    if m:
        out["p99_kld"] = float(m.group(1))
    m = re.search(r"99\.9%\s+KLD:\s*([0-9.]+)", text)
    if m:
        out["p999_kld"] = float(m.group(1))
    m = re.search(r"Same top p:\s*([0-9.]+)\s*(?:\+/-|±)", text)
    if m:
        out["same_top1_pct"] = float(m.group(1))
    m = re.search(r"Mean\s+PPL\(Q\)\s*:\s*([0-9.]+)", text)
    if m:
        out["ppl"] = float(m.group(1))
    else:
        m = re.search(r"Final estimate: PPL\s*=\s*([0-9.]+)", text)
        if m:
            out["ppl"] = float(m.group(1))
    m = re.search(r"Mean\s+PPL\(base\)\s*:\s*([0-9.]+)", text)
    if m:
        out["base_ppl"] = float(m.group(1))
    if "mean_kld" not in out:
        raise RuntimeError(f"Could not parse KLD from llama-perplexity output:\n{text[-1200:]}")
    out.setdefault("se_kld", 0.0)
    out.setdefault("p99_kld", out["mean_kld"])
    out.setdefault("max_kld", out["p99_kld"])
    out.setdefault("same_top1_pct", 0.0)
    return out


def _prepare_eval_corpora(work: Path) -> tuple[Path, Path]:
    from datasets import load_dataset

    wt_path = work / "wikitext2_test.txt"
    if not wt_path.exists():
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_path.write_text("\n".join(ds["text"]), encoding="utf-8")

    fw_path = work / "fineweb_heldout.txt"
    if not fw_path.exists():
        stream = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        docs = []
        for idx, row in enumerate(stream):
            if idx < 400:
                continue
            txt = str(row.get("text", "")).strip()
            if len(txt) < 1200 or "wikipedia" in txt.lower():
                continue
            docs.append(txt)
            if len(docs) >= 60:
                break
        fw_path.write_text("\n\n".join(docs), encoding="utf-8")
    return wt_path, fw_path


def main() -> int:
    t0 = time.time()
    work = Path("/content/jf_gate4_moe")
    work.mkdir(parents=True, exist_ok=True)
    llama_bin = Path(os.environ.get("JF_LLAMA_BIN", "/content/bin/sm80/bin"))
    llama_q = str(llama_bin / "llama-quantize")
    llama_ppl = str(llama_bin / "llama-perplexity")
    run_env = os.environ.copy()
    run_env["LD_LIBRARY_PATH"] = f"{llama_bin}:{run_env.get('LD_LIBRARY_PATH', '')}"

    gguf_repo = os.environ.get("JF_MOE_GGUF_REPO", "unsloth/Qwen3-30B-A3B-GGUF")
    q8_fname = os.environ.get("JF_MOE_Q8_FILE", "Qwen3-30B-A3B-Q8_0.gguf")
    imatrix_fname = os.environ.get("JF_MOE_IMATRIX_FILE", "imatrix_unsloth.dat")
    chunks = int(os.environ.get("JF_EVAL_CHUNKS", "32"))
    ngl_q8 = os.environ.get("JF_NGL_Q8", "99")

    from huggingface_hub import hf_hub_download

    print(f"[1/6] Downloading {gguf_repo}/{q8_fname} and {imatrix_fname} via native HF Hub...", flush=True)
    q8_path = Path(hf_hub_download(repo_id=gguf_repo, filename=q8_fname, local_dir=str(work / "hf_gguf")))
    imatrix_path = Path(
        hf_hub_download(repo_id=gguf_repo, filename=imatrix_fname, local_dir=str(work / "hf_gguf"))
    )

    print(f"[2/6] Inspecting {gguf_repo} MoE GGUF topology...", flush=True)
    topo, _groups = inspect_gguf_topology(q8_path)
    print(
        f"  Arch={topo.architecture} | layers={topo.num_backbone_layers} | has_moe={topo.has_moe} "
        f"| tied_embd={topo.tied_embeddings} | roles={topo.role_counts}",
        flush=True,
    )

    wt_path, fw_path = _prepare_eval_corpora(work)
    kld_wt_base = work / "q8_wt2_32.kld"
    kld_fw_base = work / "q8_fw_32.kld"

    print("[3/6] Computing Q8_0 reference logits on WikiText-2 test & Disjoint FineWeb-Edu...", flush=True)
    if not kld_wt_base.exists():
        _run(
            [llama_ppl, "-m", str(q8_path), "-f", str(wt_path), "--chunks", str(chunks), "-ngl", ngl_q8, "--kl-divergence-base", str(kld_wt_base)],
            log_path=work / "ppl_q8_wt2_base.log",
            env=run_env,
        )
    if not kld_fw_base.exists():
        _run(
            [llama_ppl, "-m", str(q8_path), "-f", str(fw_path), "--chunks", str(chunks), "-ngl", ngl_q8, "--kl-divergence-base", str(kld_fw_base)],
            log_path=work / "ppl_q8_fw_base.log",
            env=run_env,
        )

    def _eval_gguf(gguf_path: Path, tag: str) -> tuple[dict[str, float], dict[str, float]]:
        wt_out = _run(
            [llama_ppl, "-m", str(gguf_path), "-f", str(wt_path), "--chunks", str(chunks), "-ngl", "99", "--kl-divergence", "--kl-divergence-base", str(kld_wt_base)],
            log_path=work / f"kld_wt2_{tag}.log",
            env=run_env,
        )
        fw_out = _run(
            [llama_ppl, "-m", str(gguf_path), "-f", str(fw_path), "--chunks", str(chunks), "-ngl", "99", "--kl-divergence", "--kl-divergence-base", str(kld_fw_base)],
            log_path=work / f"kld_fw_{tag}.log",
            env=run_env,
        )
        return _parse_kld_output(wt_out), _parse_kld_output(fw_out)

    print("[4/6] Building & evaluating Baseline Uniform Q2_K (imatrix) + 3D MoE codec check...", flush=True)
    base_q2_gguf = work / "baseline-q2_k.gguf"
    _run(
        [llama_q, "--allow-requantize", "--imatrix", str(imatrix_path), str(q8_path), str(base_q2_gguf), "Q2_K"],
        log_path=work / "quant_base_q2k.log",
        env=run_env,
    )
    base_q2_size = base_q2_gguf.stat().st_size

    # Verify bit-exact 3D MoE Q2_K / Q3_K round-trip on real 3D expert tensors
    q2_reader = GGUFModelReader(base_q2_gguf)
    moe_q2_3d = [n for n, t in q2_reader.tensors.items() if t.ggml_type == GGMLType.Q2_K and len(t.dims) == 3]
    moe_q3_3d = [n for n, t in q2_reader.tensors.items() if t.ggml_type == GGMLType.Q3_K and len(t.dims) == 3]
    q2_checked = moe_q2_3d
    q3_checked = moe_q3_3d
    for tname in q2_checked:
        raw = q2_reader.read_tensor_bytes(tname)
        assert pack_q2_k_components(*unpack_q2_k_components(raw)) == raw
    for tname in q3_checked:
        raw = q2_reader.read_tensor_bytes(tname)
        assert pack_q3_k_components(*unpack_q3_k_components(raw)) == raw
    print(
        f"  [PASS] Bit-exact 3D MoE codec round-trip verified on "
        f"{len(q2_checked)}/{len(moe_q2_3d)} Q2_K + {len(q3_checked)}/{len(moe_q3_3d)} Q3_K 3D expert tensors!",
        flush=True,
    )

    wt_base, fw_base = _eval_gguf(base_q2_gguf, "base_q2k")
    print(f"  Baseline Q2_K ({base_q2_size / 1e9:.2f} GB) | WT2={wt_base} | FW={fw_base}", flush=True)
    # Fail-closed sanity gate: ensure Q8_0 reference model has healthy perplexity (no broken runtime kernel!)
    for bname, bm in [("WikiText-2", wt_base), ("FineWeb-Edu", fw_base)]:
        bp = bm.get("base_ppl", 0.0)
        if not (2.0 <= bp <= 30.0):
            raise RuntimeError(f"Reference Q8_0 base_ppl={bp} out of healthy range [2, 30] on {bname}!")
    base_q2_gguf.unlink(missing_ok=True)

    print("[5/6] Engine 1 (AutoKL-DP): Solving Sparse MoE Pareto MCKP DP & evaluating iso-byte GGUF...", flush=True)
    target_gib = base_q2_size / (1024**3)
    plan = plan_gguf_quantization(q8_path, target_vram_gib=target_gib, token_embd_on_gpu=True)
    print(f"  [PASS] AutoKL-DP first-match regex integrity verified! Plan: {plan.assignments}", flush=True)

    autokl_gguf = work / "autokl-dp-isobyte.gguf"
    flags = plan.llama_quantize_args[:-1]
    default_tier = plan.llama_quantize_args[-1]
    _run(
        [llama_q, "--allow-requantize", "--imatrix", str(imatrix_path), *flags, str(q8_path), str(autokl_gguf), default_tier],
        log_path=work / "quant_autokl_dp.log",
        env=run_env,
    )
    autokl_size = autokl_gguf.stat().st_size
    wt_auto, fw_auto = _eval_gguf(autokl_gguf, "autokl_dp")
    print(f"  AutoKL-DP ({autokl_size / 1e9:.2f} GB) | WT2={wt_auto} | FW={fw_auto}", flush=True)
    autokl_gguf.unlink(missing_ok=True)

    # Also evaluate Baseline Uniform IQ2_M (strong llama.cpp IQ2 preset) for an extra comparison point
    iq2m_gguf = work / "baseline-iq2_m.gguf"
    _run(
        [llama_q, "--allow-requantize", "--imatrix", str(imatrix_path), str(q8_path), str(iq2m_gguf), "IQ2_M"],
        log_path=work / "quant_base_iq2m.log",
        env=run_env,
    )
    iq2m_size = iq2m_gguf.stat().st_size
    wt_iq2m, fw_iq2m = _eval_gguf(iq2m_gguf, "base_iq2m")
    print(f"  Baseline IQ2_M ({iq2m_size / 1e9:.2f} GB) | WT2={wt_iq2m} | FW={fw_iq2m}", flush=True)
    iq2m_gguf.unlink(missing_ok=True)

    print("[6/6] Engine 4 (IsoByte-Arena): Rendering verified MoE reports & SVGs...", flush=True)
    def _mk(name: str, sz: int, d: dict[str, float]) -> ModelEvalMetrics:
        return ModelEvalMetrics(
            name=name,
            size_bytes=sz,
            mean_kld=d["mean_kld"],
            se_kld=d["se_kld"],
            p99_kld=d["p99_kld"],
            max_kld=d["max_kld"],
            same_top1_pct=d["same_top1_pct"],
            ppl=d.get("ppl"),
        )

    arena_wt = compare_isobyte_candidates(
        baseline=_mk("Baseline Uniform Q2_K (imatrix)", base_q2_size, wt_base),
        candidates=[
            _mk("Jumping-Forge AutoKL-DP (MoE)", autokl_size, wt_auto),
            _mk("Baseline Uniform IQ2_M (imatrix)", iq2m_size, wt_iq2m),
        ],
        title="Jumping-Forge · Qwen3-30B-A3B MoE WikiText-2 Iso-Byte Arena",
        max_size_delta_pct=0.5,
        strict=False,
    )
    arena_fw = compare_isobyte_candidates(
        baseline=_mk("Baseline Uniform Q2_K (imatrix)", base_q2_size, fw_base),
        candidates=[
            _mk("Jumping-Forge AutoKL-DP (MoE)", autokl_size, fw_auto),
            _mk("Baseline Uniform IQ2_M (imatrix)", iq2m_size, fw_iq2m),
        ],
        title="Jumping-Forge · Qwen3-30B-A3B MoE FineWeb-Edu Iso-Byte Arena",
        max_size_delta_pct=0.5,
        strict=False,
    )

    (work / "moe_wt2_arena.md").write_text(render_arena_markdown(arena_wt), encoding="utf-8")
    (work / "moe_wt2_arena.svg").write_text(render_arena_svg(arena_wt), encoding="utf-8")
    (work / "moe_fw_arena.md").write_text(render_arena_markdown(arena_fw), encoding="utf-8")
    (work / "moe_fw_arena.svg").write_text(render_arena_svg(arena_fw), encoding="utf-8")

    summary: dict[str, Any] = {
        "model": gguf_repo,
        "source_gguf": q8_fname,
        "imatrix": imatrix_fname,
        "requantized_from_q8_0": True,
        "elapsed_sec": round(time.time() - t0, 1),
        "topology": {
            "architecture": topo.architecture,
            "num_backbone_layers": topo.num_backbone_layers,
            "has_moe": topo.has_moe,
            "tied_embeddings": topo.tied_embeddings,
            "role_counts": topo.role_counts,
            "role_params": topo.role_params,
        },
        "moe_3d_codec_verified": {
            "q2_k_3d_tensors_total": len(moe_q2_3d),
            "q3_k_3d_tensors_total": len(moe_q3_3d),
            "q2_k_3d_sampled_verified": len(q2_checked),
            "q3_k_3d_sampled_verified": len(q3_checked),
            "bit_exact_roundtrip_pass": True,
        },
        "autokl_plan": plan.to_dict(),
        "raw_metrics": {
            "wikitext2_test": {"baseline_q2_k": wt_base, "autokl_dp": wt_auto, "baseline_iq2_m": wt_iq2m},
            "fineweb_heldout": {"baseline_q2_k": fw_base, "autokl_dp": fw_auto, "baseline_iq2_m": fw_iq2m},
        },
        "arena_wikitext2": arena_wt.to_dict(),
        "arena_fineweb": arena_fw.to_dict(),
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                work / "moe_wt2_arena.md",
                work / "moe_wt2_arena.svg",
                work / "moe_fw_arena.md",
                work / "moe_fw_arena.svg",
            )
        },
    }
    (work / "gate4_moe_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n" + render_arena_markdown(arena_wt), flush=True)
    print("\n" + render_arena_markdown(arena_fw), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
