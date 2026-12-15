#!/usr/bin/env python3
"""Reproducible Surrogate Replay Audit: Uniform Q2_K vs AutoKL-DP vs AutoKL-Minimax-DP.

Parses the frozen 579-tensor catalog of Qwen3-30B-A3B directly from the archived
`llama-quantize` logs (`cloud_artifacts/gate4_qwen3_moe/quant_base_q2k.log` and
`quant_autokl_dp.log`) — zero model loading, safe on 7.6 GiB mini-hosts.

IMPORTANT SCOPE BOUNDARY (per AGENTS.md / EVIDENCE.md):
- `verification_scope = "local_comparison"`, `source_type = "surrogate_replay"`.
- Measures per-tensor rate-distortion surrogate KL quantiles (`mean_kl`, `p95_kl`,
  `p99_kl`, `max_kl`, `ffn_down_max_kl`) and exact GGUF byte counts across all 338
  quantizable tensors of Qwen3-30B-A3B.
- Does NOT fabricate live 30B GPU logit KLD or perplexity measurements; live GPU
  verification steps on Colab/A100 are explicitly documented in the output JSON.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from jumping_forge.autokl_dp import (
    ROLE_SENSITIVITY_PRIOR,
    TIER_EFFECTIVE_BPW,
    TensorGroupSpec,
    _role_allowed_tiers,
    _tier_bytes_for_numel,
    classify_gguf_tensor,
    solve_minimax_mckp_dp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "cloud_artifacts" / "gate4_qwen3_moe"
ORIG_BENCH_PATH = REPO_ROOT / "benchmarks" / "qwen3_30b_moe_isobyte.json"
OUT_PATH = REPO_ROOT / "benchmarks" / "autokl_minimax_dp_surrogate_audit.json"

_TENSOR_LINE_RE = re.compile(
    r"\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*type\s*=\s*(\S+),\s*(.*)"
)
_CONVERT_RE = re.compile(r"converting to\s+(\S+)")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_quant_log(path: Path) -> list[tuple[str, tuple[int, ...], str, str]]:
    """Extract (tensor_name, dims, src_type, dst_type) for every tensor in a llama-quantize log."""
    tensors: list[tuple[str, tuple[int, ...], str, str]] = []
    pending: tuple[str, tuple[int, ...], str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _TENSOR_LINE_RE.match(line)
        if m:
            name = m.group(1)
            dims = [int(m.group(i)) for i in range(2, 6)]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            src = m.group(6)
            rest = m.group(7)
            mc = _CONVERT_RE.search(rest)
            if mc:
                tensors.append((name, tuple(dims), src, mc.group(1).upper()))
            elif "size =" in rest:
                tensors.append((name, tuple(dims), src, src.upper()))
            else:
                pending = (name, tuple(dims), src)
        elif pending is not None:
            mc = _CONVERT_RE.search(line)
            if mc:
                tensors.append((pending[0], pending[1], pending[2], mc.group(1).upper()))
                pending = None
    return tensors


def run_audit() -> dict[str, Any]:
    base_log = ARTIFACTS_DIR / "quant_base_q2k.log"
    auto_log = ARTIFACTS_DIR / "quant_autokl_dp.log"
    orig_bench = json.loads(ORIG_BENCH_PATH.read_text(encoding="utf-8"))

    t_base = parse_quant_log(base_log)
    t_auto = parse_quant_log(auto_log)
    if len(t_base) != 579 or len(t_auto) != 579:
        raise RuntimeError(f"Expected 579 tensors in Qwen3-30B-A3B logs, got {len(t_base)}/{len(t_auto)}")

    auto_map = {name: dst for name, _, _, dst in t_auto}

    base_total_bytes = int(orig_bench["arena_wikitext2"]["baseline"]["size_bytes"])
    auto_total_bytes = int(
        next(
            r["size_bytes"]
            for r in orig_bench["arena_wikitext2"]["results"]
            if r["name"] == "Jumping-Forge AutoKL-DP (MoE)"
        )
    )

    quant_tensors: list[tuple[str, tuple[int, ...], int, str, int | None, str, str]] = []
    base_quant_bytes = 0
    auto_quant_bytes = 0
    for name, dims, _src, bq in t_base:
        role, layer_idx, vram, quant = classify_gguf_tensor(name, dims, num_backbone_layers=48)
        numel = 1
        for d in dims:
            numel *= d
        if quant and vram:
            base_quant_bytes += _tier_bytes_for_numel(numel, bq, ne0=dims[0])
            auto_quant_bytes += _tier_bytes_for_numel(numel, auto_map[name], ne0=dims[0])
            quant_tensors.append((name, dims, numel, role, layer_idx, bq, auto_map[name]))

    # Exact byte parity check against archived GGUF sizes
    if (auto_quant_bytes - base_quant_bytes) != (auto_total_bytes - base_total_bytes):
        raise RuntimeError("Byte delta parity mismatch between quant logs and archived GGUF sizes")

    fixed_plus_header_bytes = base_total_bytes - base_quant_bytes
    ffn_down_floor = {
        "moe_routed_boundary_down": TIER_EFFECTIVE_BPW["Q3_K"],
        "moe_routed_middle_down": TIER_EFFECTIVE_BPW["Q3_K"],
    }

    profile_configs = [
        (
            "qwen3_30b_default_prior_1x",
            1.0,
            "Unmodified Jumping-Forge ROLE_SENSITIVITY_PRIOR (ffn_down multiplier = 1.0x)",
        ),
        (
            "qwen3_30b_swiglu_down_2x",
            2.0,
            "SwiGLU outlier-aware surrogate (ffn_down_exps sensitivity = 2.0x vs gate/up, reflecting upstream llama.cpp Q3_K protection and 9B Hessian findings)",
        ),
    ]

    cases: dict[str, dict[str, dict[str, float]]] = {}
    plans_detail: dict[str, Any] = {}

    for case_id, down_mult, desc in profile_configs:
        def tensor_surrogate_kl(
            role: str, name: str, numel: int, tier: str, mult: float = down_mult
        ) -> float:
            prior = ROLE_SENSITIVITY_PRIOR.get(role, 1.0)
            if "ffn_down_exps" in name:
                prior = prior * mult
            return float(prior * (numel / 1e9) * (2.0 ** (-1.15 * TIER_EFFECTIVE_BPW[tier])))

        buckets: dict[str, list[tuple[str, tuple[int, ...], int, str, int | None, str, str]]] = {}
        for item in quant_tensors:
            name, _dims, _numel, role, _lidx, _bq, _aq = item
            gid = f"{role}_down" if (role.startswith("moe_routed") and "ffn_down_exps" in name) else role
            buckets.setdefault(gid, []).append(item)

        groups: list[TensorGroupSpec] = []
        for gid in sorted(buckets.keys()):
            items = buckets[gid]
            role = items[0][3]
            tiers = _role_allowed_tiers(role, protect_boundaries=True)
            bytes_map = {
                t: sum(_tier_bytes_for_numel(it[2], t, ne0=it[1][0]) for it in items) for t in tiers
            }
            kl_map = {
                t: sum(tensor_surrogate_kl(it[3], it[0], it[2], t) for it in items) for t in tiers
            }
            groups.append(
                TensorGroupSpec(
                    group_id=gid,
                    role=role,
                    regex_pattern=gid,
                    tensor_names=tuple(it[0] for it in items),
                    numel=sum(it[2] for it in items),
                    vram_resident=True,
                    candidate_tiers=tiers,
                    kl_by_tier=kl_map,
                    bytes_by_tier=bytes_map,
                )
            )

        mm_res = solve_minimax_mckp_dp(
            groups,
            target_vram_bytes=base_total_bytes,
            fixed_overhead_bytes=fixed_plus_header_bytes,
            min_bits_floor=ffn_down_floor,
            auto_minimax=True,
        )

        def eval_policy(tier_for_item: Any) -> dict[str, float]:
            all_kls = np.array(
                [tensor_surrogate_kl(r, n, nu, tier_for_item(n, r, bq, aq)) for n, _, nu, r, _, bq, aq in quant_tensors],
                dtype=np.float64,
            )
            down_kls = np.array(
                [
                    tensor_surrogate_kl(r, n, nu, tier_for_item(n, r, bq, aq))
                    for n, _, nu, r, _, bq, aq in quant_tensors
                    if "ffn_down_exps" in n
                ],
                dtype=np.float64,
            )
            total_b = fixed_plus_header_bytes + sum(
                _tier_bytes_for_numel(nu, tier_for_item(n, r, bq, aq), ne0=dims[0])
                for n, dims, nu, r, _, bq, aq in quant_tensors
            )
            return {
                "mean_kl": round(float(all_kls.mean()), 6),
                "p95_kl": round(float(np.percentile(all_kls, 95)), 6),
                "p99_kl": round(float(np.percentile(all_kls, 99)), 6),
                "max_kl": round(float(all_kls.max()), 6),
                "ffn_down_max_kl": round(float(down_kls.max()), 6),
                "size_delta_pct": round((total_b - base_total_bytes) * 100.0 / base_total_bytes, 6),
            }

        m_base = eval_policy(lambda n, r, bq, aq: bq)
        m_auto = eval_policy(lambda n, r, bq, aq: aq)
        mm_assign = mm_res.assignments
        m_minimax = eval_policy(
            lambda n, r, bq, aq, assign=mm_assign: assign[
                f"{r}_down" if (r.startswith("moe_routed") and "ffn_down_exps" in n) else r
            ]
        )

        cases[case_id] = {
            "Baseline Uniform Q2_K (imatrix)": m_base,
            "AutoKL-DP (Mean-Only)": m_auto,
            "AutoKL-Minimax-DP (Tail-Guarded)": m_minimax,
        }
        plans_detail[case_id] = {
            "description": desc,
            "down_sensitivity_multiplier": down_mult,
            "minimax_assignments": mm_res.assignments,
            "minimax_used_bytes": mm_res.used_bytes,
            "baseline_bytes": base_total_bytes,
            "autokl_dp_bytes": auto_total_bytes,
            "minimax_cap_used": round(mm_res.minimax_cap_used or 0.0, 6),
        }

    return {
        "schema": "project/v1",
        "title": "Jumping-Forge AutoKL-Minimax-DP Surrogate Replay Audit (Qwen3-30B-A3B)",
        "verification_scope": "local_comparison",
        "source_type": "surrogate_replay",
        "live_gpu_verified": False,
        "source_artifacts": {
            "qwen3_30b_moe_isobyte_json": str(ORIG_BENCH_PATH.relative_to(REPO_ROOT)),
            "qwen3_30b_moe_isobyte_sha256": _sha256_file(ORIG_BENCH_PATH),
            "quant_base_q2k_log": str(base_log.relative_to(REPO_ROOT)),
            "quant_base_q2k_log_sha256": _sha256_file(base_log),
            "quant_autokl_dp_log": str(auto_log.relative_to(REPO_ROOT)),
            "quant_autokl_dp_log_sha256": _sha256_file(auto_log),
            "total_tensors_parsed": 579,
            "quantizable_vram_tensors": len(quant_tensors),
        },
        "root_cause_diagnosis": {
            "observed_live_gpu_regression_in_qwen3_30b_moe_isobyte": {
                "wikitext2_max_kld": {"baseline_q2_k": 7.587289, "autokl_dp": 9.283408, "delta_pct": 22.3547},
                "fineweb_max_kld": {"baseline_q2_k": 10.395739, "autokl_dp": 12.992485, "delta_pct": 24.979},
            },
            "structural_mechanism": (
                "Parsed 579-tensor diff between quant_base_q2k.log and quant_autokl_dp.log shows "
                "ONLY ONE tensor class was downgraded by AutoKL-DP relative to Baseline Uniform Q2_K: "
                "all 38 middle-layer SwiGLU expert down-projections (blk.{5..42}.ffn_down_exps.weight, "
                "7.65B params) were dropped from Q3_K (3.4375 bpw, 82.50 MiB each) to Q2_K (2.625 bpw, "
                "63.00 MiB each), inflating their per-tensor surrogate KL by +91.11% to fund dense attention/embedding upgrades."
            ),
            "mitigation_implemented": (
                "AutoKL-Minimax-DP adds opt-in SwiGLU ffn_down group splitting (`split_ffn_down=True`), "
                "per-role/group bitwidth floors (`min_bits_floor`), hard per-tensor KL ceilings (`max_tensor_kl_cap`), "
                "and exact lexicographic Minimax-then-Additive DP (`auto_minimax=True`)."
            ),
        },
        "plans": plans_detail,
        "gpu_verification_protocol": {
            "status": "NOT_YET_RUN_ON_LIVE_30B_GPU",
            "hardware_required": "Colab A100 40GB/80GB (or equivalent GPU capable of Qwen3-30B-A3B Q8_0 inference + llama-quantize)",
            "commands": [
                "jumping-forge plan Qwen3-30B-A3B-Q8_0.gguf --vram-gib 10.485 --split-ffn-down --auto-minimax --out-json minimax_plan.json",
                "llama-quantize --allow-requantize --imatrix imatrix_unsloth.dat <minimax_plan_flags> Qwen3-30B-A3B-Q8_0.gguf autokl-minimax-dp.gguf Q4_K_M",
                "llama-perplexity -m autokl-minimax-dp.gguf -f <eval_corpus.txt> --chunks 32 -ngl 99 --kl-divergence --kl-divergence-base <q8_base.kld>",
            ],
            "falsification_criteria": (
                "On fresh unseen documents (matched token count, disjoint from imatrix calibration), "
                "verify whether AutoKL-Minimax-DP keeps file size <= +0.5% AND reduces mean_kld/p99_kld "
                "WITHOUT regressing token-level max_kld or worst-document KLD relative to Baseline Uniform Q2_K."
            ),
        },
        "studies": [
            {
                "id": "quant_surrogate",
                "baseline": "Baseline Uniform Q2_K (imatrix)",
                "primary": "mean_kl",
                "unit": "338 quantizable tensors of Qwen3-30B-A3B (surrogate replay, NOT live 30B GPU tokens)",
                "metrics": {
                    "mean_kl": {"field": "信息论(代理)", "unit": "surrogate_KL", "goal": "min"},
                    "p95_kl": {"field": "统计(代理)", "unit": "surrogate_KL", "goal": "min"},
                    "p99_kl": {"field": "统计(代理)", "unit": "surrogate_KL", "goal": "min"},
                    "max_kl": {"field": "尾部风险(代理)", "unit": "surrogate_KL", "goal": "min"},
                    "ffn_down_max_kl": {"field": "SwiGLU下投影尾部(代理)", "unit": "surrogate_KL", "goal": "min"},
                    "size_delta_pct": {"field": "存储预算", "unit": "%", "goal": "min", "max": 0.5},
                },
                "factors": [
                    {
                        "field": "信息论",
                        "change": "Exact lexicographic minimax ceiling C* over per-tensor KL (`auto_minimax=True`)",
                        "prediction": "Eliminates worst-case per-tensor distortion blowup at equal or smaller total byte count",
                    },
                    {
                        "field": "运筹学",
                        "change": "Separate SwiGLU `ffn_down_exps` (`split_ffn_down=True`) with `min_bits_floor >= 3.4375` (`Q3_K`/`IQ3_S`)",
                        "prediction": "Prevents middle-layer `ffn_down_exps` bit-starvation (`Q3_K -> Q2_K`) while retaining net mean-KL reduction",
                    },
                ],
                "control": (
                    "Exact 579-tensor Qwen3-30B-A3B topology parsed from archived llama-quantize logs; "
                    "identical total byte budget ceiling (11,258,610,208 B, <= +0.5% iso-byte gate). "
                    "Surrogate replay ONLY (verification_scope=local_comparison, source_type=surrogate_replay); "
                    "live 30B GPU token-level max_kld remains unverified until Colab/A100 rerun."
                ),
                "checks": ["live_30b_gpu_kld_rerun", "unseen_document_tail_quantiles", "task_accuracy"],
                "cases": cases,
            }
        ],
    }


def main() -> int:
    payload = run_audit()
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
