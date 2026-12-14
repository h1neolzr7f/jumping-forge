from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest

from jumping_forge.autokl_dp import (
    TensorGroupSpec,
    build_disjoint_calibration_corpus,
    build_groups_from_topology,
    inspect_gguf_topology,
    plan_gguf_quantization,
    solve_pareto_mckp_dp,
)
from jumping_forge.gguf_io import GGMLType, write_minimal_gguf


def _build_synthetic_hybrid_moe_gguf(path: Path, n_layers: int = 12) -> Path:
    """Create a GGUF combining Qwen3.5/Qwen4/Gemma-4 edge tensors + trailing MTP block."""
    tensors: dict[str, tuple[tuple[int, ...], int, bytes]] = {}
    bf16_256x16 = np.zeros((256, 16), dtype="<u2").tobytes()
    bf16_256x64 = np.zeros((256, 64), dtype="<u2").tobytes()
    f32_16 = np.ones(16, dtype="<f4").tobytes()

    tensors["token_embd.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors["per_layer_token_embd.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors["per_layer_model_proj.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors["output.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)

    for i in range(n_layers):
        tensors[f"blk.{i}.attn_norm.weight"] = ((16,), GGMLType.F32, f32_16)
        if i % 4 != 3:
            tensors[f"blk.{i}.ssm_out.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
            tensors[f"blk.{i}.ssm_ba.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
            tensors[f"blk.{i}.ssm_alpha.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
        else:
            tensors[f"blk.{i}.attn_q.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
            tensors[f"blk.{i}.attn_gate.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
            tensors[f"blk.{i}.attn_output.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
        tensors[f"blk.{i}.inp_gate.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
        tensors[f"blk.{i}.ffn_gate_inp.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
        tensors[f"blk.{i}.ffn_down_exps.weight"] = ((256, 64), GGMLType.BF16, bf16_256x64)
        tensors[f"blk.{i}.ffn_down_shexp.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)

    # Trailing MTP draft block with overlapping suffix names (attn_q / attn_output / ffn_down_shexp)
    tensors[f"blk.{n_layers}.attn_q.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors[f"blk.{n_layers}.attn_output.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors[f"blk.{n_layers}.ffn_down_shexp.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors[f"blk.{n_layers}.eh_proj.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)
    tensors["nextn.shared_head.weight"] = ((256, 16), GGMLType.BF16, bf16_256x16)

    return write_minimal_gguf(
        path,
        metadata={
            "general.architecture": "synthetic_hybrid_moe",
            "synthetic_hybrid_moe.block_count": n_layers,
        },
        tensors=tensors,
    )


def test_topology_and_first_match_regex_integrity_on_tricky_models(tmp_path: Path) -> None:
    gguf_path = _build_synthetic_hybrid_moe_gguf(tmp_path / "hybrid12.gguf", n_layers=12)
    summary, classified = inspect_gguf_topology(gguf_path)

    assert summary.num_backbone_layers == 12
    assert summary.mtp_block_indices == (12,)
    assert summary.tied_embeddings is False
    by_name = {c.name: c for c in classified}
    # 2D ssm_alpha must NOT be misclassified as norm_or_bias
    assert by_name["blk.0.ssm_alpha.weight"].role == "ssm_proj"
    # Gemma-4 inp_gate must NOT be misclassified as moe_router
    assert by_name["blk.0.inp_gate.weight"].role == "aux_proj"
    assert by_name["blk.0.ffn_gate_inp.weight"].role == "moe_router"
    # Qwen3.5 attn_gate and ssm_ba properly captured
    assert by_name["blk.3.attn_gate.weight"].role == "attn_qkv"
    assert by_name["blk.0.ssm_ba.weight"].role == "ssm_proj"

    # plan_gguf_quantization internally runs First-Match collision & 100%-coverage verification!
    plan = plan_gguf_quantization(gguf_path, target_vram_gib=0.002)
    joined = " ".join(plan.llama_quantize_args)
    assert "^mtp\\." not in joined
    assert r"(?:^|\.)nextn\..*" in joined
    assert "--output-tensor-type" in plan.llama_quantize_args
    assert "--token-embedding-type" in plan.llama_quantize_args

    # Confirm MTP block tensors hit mtp_draft FIRST (never hijacked by attn_qkv or moe_shared_ffn)
    tt_rules = [
        plan.llama_quantize_args[i + 1].split("=")[0]
        for i in range(len(plan.llama_quantize_args))
        if plan.llama_quantize_args[i] == "--tensor-type"
    ]
    assert re.search(tt_rules[0], "blk.12.attn_q.weight")
    assert re.search(tt_rules[0], "nextn.shared_head.weight")


def test_tied_embeddings_detection_and_linear_per_layer_invariance(tmp_path: Path) -> None:
    bf16 = np.zeros((256, 16), dtype="<u2").tobytes()
    p = write_minimal_gguf(
        tmp_path / "tied.gguf",
        metadata={"general.architecture": "gemma", "gemma.block_count": 8},
        tensors={
            "token_embd.weight": ((256, 16), GGMLType.BF16, bf16),
            **{f"blk.{i}.ffn_down.weight": ((256, 16), GGMLType.BF16, bf16) for i in range(8)},
        },
    )
    summary, _ = inspect_gguf_topology(p, token_embd_on_gpu=False)
    assert summary.tied_embeddings is True

    # Even when token_embd_on_gpu=False, tied embeddings MUST stay VRAM-resident
    plan_grouped = plan_gguf_quantization(p, target_vram_gib=1.0, token_embd_on_gpu=False)
    assert "token_embd" in plan_grouped.assignments

    # Linear numel scaling guarantees total KL invariance when splitting into --per-layer
    plan_per_layer = plan_gguf_quantization(
        p, target_vram_gib=1.0, token_embd_on_gpu=False, per_layer_ffn_granularity=True
    )
    assert plan_per_layer.total_expected_kl == pytest.approx(plan_grouped.total_expected_kl, rel=1e-9)


def test_nextn_predict_layers_metadata_with_and_without_mtp_weights(tmp_path: Path) -> None:
    bf16 = np.zeros((256, 16), dtype="<u2").tobytes()
    # Case 1: block_count=5 includes 1 real MTP layer at blk.4 (with nextn marker)
    with_mtp = write_minimal_gguf(
        tmp_path / "with_mtp.gguf",
        metadata={
            "general.architecture": "qwen35",
            "qwen35.block_count": 5,
            "qwen35.nextn_predict_layers": 1,
        },
        tensors={
            **{f"blk.{i}.ffn_down.weight": ((256, 16), GGMLType.BF16, bf16) for i in range(5)},
            "blk.4.nextn.eh_proj.weight": ((256, 16), GGMLType.BF16, bf16),
        },
    )
    s1, _ = inspect_gguf_topology(with_mtp)
    assert s1.num_backbone_layers == 4
    assert s1.mtp_block_indices == (4,)

    # Case 2: block_count=4 with stale nextn_predict_layers=1 metadata, NO MTP weights in file
    # MUST NOT misclassify real backbone blk.3 as MTP!
    without_mtp = write_minimal_gguf(
        tmp_path / "without_mtp.gguf",
        metadata={
            "general.architecture": "qwen35",
            "qwen35.block_count": 4,
            "qwen35.nextn_predict_layers": 1,
        },
        tensors={f"blk.{i}.ffn_down.weight": ((256, 16), GGMLType.BF16, bf16) for i in range(4)},
    )
    s2, c2 = inspect_gguf_topology(without_mtp)
    assert s2.num_backbone_layers == 4
    assert s2.mtp_block_indices == ()
    assert all(t.role != "mtp_draft" for t in c2)


def test_pareto_mckp_dp_matches_bruteforce_exact_optimum() -> None:
    groups = [
        TensorGroupSpec(
            group_id=f"g{i}",
            role="dense_ffn_middle",
            regex_pattern=f"g{i}",
            tensor_names=(f"g{i}",),
            numel=1024,
            vram_resident=True,
            candidate_tiers=("IQ2_S", "Q3_K", "Q4_K", "Q6_K"),
            kl_by_tier={
                "IQ2_S": 0.40 * (i + 1),
                "Q3_K": 0.22 * (i + 1),
                "Q4_K": 0.11 * (i + 1),
                "Q6_K": 0.03 * (i + 1),
            },
            bytes_by_tier={"IQ2_S": 300, "Q3_K": 410, "Q4_K": 550, "Q6_K": 820},
        )
        for i in range(4)
    ]

    for budget in (1500, 1900, 2300, 2800):
        _choices, dp_bytes, dp_kl = solve_pareto_mckp_dp(groups, target_vram_bytes=budget)
        assert dp_bytes <= budget
        best_bf_kl = min(
            sum(groups[i].kl_by_tier[c[i]] for i in range(4))
            for c in itertools.product(("IQ2_S", "Q3_K", "Q4_K", "Q6_K"), repeat=4)
            if sum(groups[i].bytes_by_tier[c[i]] for i in range(4)) <= budget
        )
        assert dp_kl == pytest.approx(best_bf_kl, abs=1e-12)


def test_disjoint_calibration_hygiene_and_external_jsonl(tmp_path: Path) -> None:
    ext = tmp_path / "extra.jsonl"
    ext.write_text(
        "\n".join(
            json.dumps({"domain": "code", "text": f"Unique calibration sample #{i} for expert routing."})
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    corpus, report = build_disjoint_calibration_corpus(input_files=[ext], min_estimated_tokens=500)
    assert report["unique_passages"] == 18
    assert report["duplicates_rejected"] == 0
    assert "Unique calibration sample #9" in corpus

    with pytest.raises(ValueError, match="too small"):
        build_disjoint_calibration_corpus(min_estimated_tokens=999999)

    repeated = [("spam", "Repeated calibration snippet.")] * 5
    with pytest.raises(ValueError, match="duplicate ratio"):
        build_disjoint_calibration_corpus(extra_passages=repeated)

    leaked = "Exact holdout benchmark sentence."
    with pytest.raises(ValueError, match="leaked from eval set"):
        build_disjoint_calibration_corpus(extra_passages=[("stem", leaked)], eval_passages=[leaked])


def test_ne0_non_256_alignment_fallback_budgeting(tmp_path: Path) -> None:
    """Tensors with ne0=704 (like Gemma-4-26B-A4B ffn_down_exps) fall back to IQ4_NL in llama.cpp."""
    gguf_path = tmp_path / "gemma4_ne0_704.gguf"
    meta = {"general.architecture": "gemma4", "gemma4.block_count": 4}
    # GGUF dims are (ne0, ne1, ...); ne0=704 is divisible by 32 but NOT by 256 -> IQ4_NL (18B / 32w)
    tensors = {
        "token_embd.weight": ((256, 256), GGMLType.F16, b"\x00" * (256 * 256 * 2)),
        "blk.0.ffn_down_exps.weight": ((704, 256, 4), GGMLType.F16, b"\x00" * (704 * 256 * 4 * 2)),
        "blk.0.ffn_gate_up_exps.weight": ((256, 512, 4), GGMLType.F16, b"\x00" * (256 * 512 * 4 * 2)),
    }
    write_minimal_gguf(gguf_path, metadata=meta, tensors=tensors)
    summary, classified = inspect_gguf_topology(gguf_path)
    groups = build_groups_from_topology(summary, classified)
    moe_g = next(g for g in groups if g.role == "moe_routed_boundary")
    expected_down_iq4nl = (4 * 256 * 704 // 32) * 18
    expected_gu_iq3xxs = (4 * 512 * 256 // 256) * 98
    assert moe_g.bytes_by_tier["IQ3_XXS"] == expected_down_iq4nl + expected_gu_iq3xxs
