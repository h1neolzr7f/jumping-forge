from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest

from jumping_forge.autokl_dp import (
    MinimaxDPResult,
    TensorGroupSpec,
    build_disjoint_calibration_corpus,
    build_groups_from_topology,
    inspect_gguf_topology,
    plan_gguf_quantization,
    solve_minimax_mckp_dp,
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


def _make_tail_starvation_groups() -> list[TensorGroupSpec]:
    """Synthetic MoE-like workload where pure additive DP starves a large outlier group.

    Baseline uniform tier `Q3_K` uses `4 * 100 + 800 = 1200` bytes with `max_tensor_kl = 0.20`.
    Pure additive DP downgrades `moe_down` (`Q3_K -> Q2_K`, saving 250B, spiking KL `0.20 -> 0.55`)
    to upgrade small dense groups (`Q3_K -> Q6_K`, saving more sum-KL per byte), inflating max KL
    by +175%! `AutoKL-Minimax-DP` must strictly prevent this worst-case blowup at <= 1200 bytes.
    """
    tiers = ("Q2_K", "Q3_K", "Q4_K", "Q6_K")
    dense_groups = [
        TensorGroupSpec(
            group_id=f"dense_{i}",
            role="attn_qkv",
            regex_pattern=f"dense_{i}",
            tensor_names=(f"dense_{i}",),
            numel=256,
            vram_resident=True,
            candidate_tiers=tiers,
            kl_by_tier={"Q2_K": 0.35, "Q3_K": 0.20, "Q4_K": 0.08, "Q6_K": 0.01},
            bytes_by_tier={"Q2_K": 70, "Q3_K": 100, "Q4_K": 140, "Q6_K": 200},
        )
        for i in range(4)
    ]
    heavy_down = TensorGroupSpec(
        group_id="moe_down",
        role="moe_routed_middle",
        regex_pattern="moe_down",
        tensor_names=("moe_down",),
        numel=2048,
        vram_resident=True,
        candidate_tiers=tiers,
        kl_by_tier={"Q2_K": 0.55, "Q3_K": 0.20, "Q4_K": 0.14, "Q6_K": 0.09},
        bytes_by_tier={"Q2_K": 550, "Q3_K": 800, "Q4_K": 1050, "Q6_K": 1500},
    )
    return [*dense_groups, heavy_down]


def test_minimax_dp_eliminates_tail_blowup_and_matches_constrained_bruteforce() -> None:
    groups = _make_tail_starvation_groups()
    tiers = ("Q2_K", "Q3_K", "Q4_K", "Q6_K")
    # Uniform Q3_K baseline: bytes = 4*100 + 800 = 1200, max_tensor_kl = 0.20, sum_kl = 1.00
    budget = 1200
    baseline_max_kl = 0.20

    # 1. Confirm pure additive AutoKL-DP reproduces the tail blowup (downgrading moe_down to Q2_K)
    add_choices, add_bytes, _add_kl = solve_pareto_mckp_dp(groups, target_vram_bytes=budget)
    assert add_bytes <= budget
    add_max_kl = max(g.kl_by_tier[add_choices[g.group_id]] for g in groups)
    assert add_choices["moe_down"] == "Q2_K"
    assert add_max_kl == pytest.approx(0.55)
    assert add_max_kl > baseline_max_kl

    # 2. Explicit max_tensor_kl_cap=baseline_max_kl prevents worst-case blowup AND matches exact brute-force
    cap_choices, cap_bytes, cap_kl = solve_pareto_mckp_dp(
        groups, target_vram_bytes=budget, max_tensor_kl_cap=baseline_max_kl
    )
    assert cap_bytes <= budget
    cap_max_kl = max(g.kl_by_tier[cap_choices[g.group_id]] for g in groups)
    assert cap_max_kl <= baseline_max_kl + 1e-12
    assert cap_choices["moe_down"] == "Q3_K"

    # Brute-force check over all feasible constrained assignments
    bf_feasible = [
        (
            sum(groups[i].kl_by_tier[c[i]] for i in range(len(groups))),
            sum(groups[i].bytes_by_tier[c[i]] for i in range(len(groups))),
        )
        for c in itertools.product(tiers, repeat=len(groups))
        if sum(groups[i].bytes_by_tier[c[i]] for i in range(len(groups))) <= budget
        and max(groups[i].kl_by_tier[c[i]] for i in range(len(groups))) <= baseline_max_kl + 1e-15
    ]
    assert cap_kl == pytest.approx(min(x[0] for x in bf_feasible), abs=1e-12)

    # 3. Parameter-free auto_minimax achieves exact global minimax optimum C* <= baseline_max_kl
    mm_res = solve_minimax_mckp_dp(groups, target_vram_bytes=budget, auto_minimax=True)
    assert isinstance(mm_res, MinimaxDPResult)
    assert mm_res.used_bytes <= budget
    assert mm_res.max_tensor_kl <= baseline_max_kl + 1e-12
    bf_minimax_c = min(
        max(groups[i].kl_by_tier[c[i]] for i in range(len(groups)))
        for c in itertools.product(tiers, repeat=len(groups))
        if sum(groups[i].bytes_by_tier[c[i]] for i in range(len(groups))) <= budget
    )
    assert mm_res.max_tensor_kl == pytest.approx(bf_minimax_c, abs=1e-12)
    assert mm_res.max_tensor_kl >= mm_res.p99_tensor_kl >= mm_res.p95_tensor_kl


def test_minimax_dp_exact_reduction_when_cap_is_none() -> None:
    groups = _make_tail_starvation_groups()
    for budget in (950, 1200, 1500, 2000):
        base_out = solve_pareto_mckp_dp(groups, target_vram_bytes=budget)
        explicit_none = solve_pareto_mckp_dp(
            groups,
            target_vram_bytes=budget,
            max_tensor_kl_cap=None,
            min_bits_floor=None,
            auto_minimax=False,
        )
        assert explicit_none == base_out


def test_minimax_dp_min_bits_floor_and_split_ffn_down_end_to_end(tmp_path: Path) -> None:
    gguf_path = _build_synthetic_hybrid_moe_gguf(tmp_path / "moe_minimax.gguf", n_layers=12)
    # Default plan (split_ffn_down=False) matches legacy grouping
    plan_default = plan_gguf_quantization(gguf_path, target_vram_gib=0.002)
    assert "moe_routed_middle" in plan_default.assignments
    assert "moe_routed_middle_down" not in plan_default.assignments

    # Tail-guarded plan with split_ffn_down + per-group min_bits_floor + auto_minimax
    plan_guarded = plan_gguf_quantization(
        gguf_path,
        target_vram_gib=0.002,
        split_ffn_down=True,
        min_bits_floor={"moe_routed_middle_down": 3.4375},
        auto_minimax=True,
    )
    assert plan_guarded.planned_vram_bytes <= plan_guarded.target_vram_bytes
    assert "moe_routed_middle_down" in plan_guarded.assignments
    assert plan_guarded.assignments["moe_routed_middle_down"] in ("IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
    assert plan_guarded.max_tensor_kl is not None
    assert plan_guarded.tail_guard_config is not None
    assert plan_guarded.tail_guard_config["auto_minimax"] is True


def test_minimax_dp_strict_rejection_of_nan_inf_bool_and_infeasible_budgets() -> None:
    groups = _make_tail_starvation_groups()

    # Reject bools for integer/float arguments
    with pytest.raises((TypeError, ValueError), match="target_vram_bytes"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=True)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError), match="fixed_overhead_bytes"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=1200, fixed_overhead_bytes=False)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError), match="max_tensor_kl_cap"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=1200, max_tensor_kl_cap=True)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError), match="min_bits_floor"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=1200, min_bits_floor=True)  # type: ignore[arg-type]

    # Reject NaN / Inf / negative caps and floors
    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.1):
        with pytest.raises(ValueError):
            solve_pareto_mckp_dp(groups, target_vram_bytes=1200, max_tensor_kl_cap=bad_val)
        with pytest.raises(ValueError):
            solve_pareto_mckp_dp(groups, target_vram_bytes=1200, min_bits_floor=bad_val)
        with pytest.raises(ValueError):
            solve_pareto_mckp_dp(groups, target_vram_bytes=1200, auto_minimax=True, minimax_slack=bad_val)

    # Reject NaN / Inf / bool inside TensorGroupSpec kl_by_tier / bytes_by_tier
    bad_kl_group = TensorGroupSpec(
        group_id="bad_kl",
        role="attn_qkv",
        regex_pattern="bad_kl",
        tensor_names=("bad_kl",),
        numel=256,
        vram_resident=True,
        candidate_tiers=("Q2_K",),
        kl_by_tier={"Q2_K": float("nan")},
        bytes_by_tier={"Q2_K": 100},
    )
    with pytest.raises(ValueError, match="finite"):
        solve_pareto_mckp_dp([bad_kl_group], target_vram_bytes=1000)

    bad_bool_bytes = TensorGroupSpec(
        group_id="bad_bytes",
        role="attn_qkv",
        regex_pattern="bad_bytes",
        tensor_names=("bad_bytes",),
        numel=256,
        vram_resident=True,
        candidate_tiers=("Q2_K",),
        kl_by_tier={"Q2_K": 0.1},
        bytes_by_tier={"Q2_K": True},  # type: ignore[dict-item]
    )
    with pytest.raises((TypeError, ValueError), match="non-negative integer"):
        solve_pareto_mckp_dp([bad_bool_bytes], target_vram_bytes=1000)

    # Reject infeasible budgets (raw budget too small, or tail cap pushes min bytes above budget)
    with pytest.raises(ValueError, match="Infeasible VRAM budget"):
        solve_minimax_mckp_dp(groups, target_vram_bytes=500)
    with pytest.raises(ValueError, match="Infeasible VRAM budget"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=1000, max_tensor_kl_cap=0.14)
    with pytest.raises(ValueError, match="Infeasible tail/bitwidth constraint"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=5000, max_tensor_kl_cap=0.001)
    with pytest.raises(ValueError, match="Infeasible VRAM budget"):
        solve_pareto_mckp_dp(groups, target_vram_bytes=500, strict_budget=True)


def test_minimax_dp_randomized_property_iso_byte_and_tail_guarantee() -> None:
    """Property test over 40 random multi-group instances: budget + hard minimax ceiling ALWAYS hold."""
    rng = np.random.default_rng(2026)
    tiers = ("IQ2_S", "Q2_K", "Q3_K", "Q4_K", "Q6_K")
    for trial in range(40):
        n_groups = int(rng.integers(3, 8))
        groups: list[TensorGroupSpec] = []
        base_bytes = 0
        base_max_kl = 0.0
        for g_idx in range(n_groups):
            numel = int(rng.integers(1, 12)) * 256
            sens = float(rng.uniform(0.5, 10.0))
            b_map = {t: int(numel * (i + 2) // 4) for i, t in enumerate(tiers)}
            k_map = {t: float(sens * (0.55 ** i)) for i, t in enumerate(tiers)}
            base_bytes += b_map["Q3_K"]
            base_max_kl = max(base_max_kl, k_map["Q3_K"])
            groups.append(
                TensorGroupSpec(
                    group_id=f"g{trial}_{g_idx}",
                    role="moe_routed_middle",
                    regex_pattern=f"g{trial}_{g_idx}",
                    tensor_names=(f"g{trial}_{g_idx}",),
                    numel=numel,
                    vram_resident=True,
                    candidate_tiers=tiers,
                    kl_by_tier=k_map,
                    bytes_by_tier=b_map,
                )
            )
        # Budget equal to uniform Q3_K baseline -> baseline is guaranteed feasible
        res = solve_minimax_mckp_dp(groups, target_vram_bytes=base_bytes, auto_minimax=True)
        assert res.used_bytes <= base_bytes
        assert res.max_tensor_kl <= base_max_kl + 1e-12
        # Capped additive DP with cap=baseline_max_kl also never exceeds baseline max OR baseline sum KL
        c_ch, c_bytes, c_kl = solve_pareto_mckp_dp(
            groups, target_vram_bytes=base_bytes, max_tensor_kl_cap=base_max_kl
        )
        base_sum_kl = sum(g.kl_by_tier["Q3_K"] for g in groups)
        assert c_bytes <= base_bytes
        assert max(g.kl_by_tier[c_ch[g.group_id]] for g in groups) <= base_max_kl + 1e-12
        assert c_kl <= base_sum_kl + 1e-12
