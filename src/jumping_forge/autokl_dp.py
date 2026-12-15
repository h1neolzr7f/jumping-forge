r"""Engine 1 — AutoKL-DP: Architecture-Agnostic Mixed-Precision GGUF Planner.

Replaces hardcoded static tensor tables with an automatic topology-aware pipeline:
  1. Parses arbitrary GGUF v2/v3 tensor catalogs (Dense, MoE, Hybrid SSM/DeltaNet + Attention,
     PLE/n-gram embeddings, tied embeddings, NextN/MTP draft heads) with zero hardcoded layer counts.
  2. Estimates or ingests per-group empirical Logit-KL distortion curves (linear in parameter count
     for strict aggregation invariance across per-layer vs grouped modes).
  3. Solves the exact unbucketed Pareto-frontier Multiple-Choice Knapsack Problem (MCKP DP) under
     any target VRAM budget (e.g. 8 / 12 / 16 / 24 GB).
  4. Emits priority-ordered, conflict-free `llama-quantize --tensor-type` flags verified by a
     built-in First-Match `regex_search` simulator (100% hit rate, 0 hijacking collisions).
  5. Builds strictly deduplicated, eval-disjoint multi-domain calibration corpora from external
     `.txt`/`.jsonl` files or built-in seed passages (zero repetition padding).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .gguf_io import GGML_TYPE_TRAITS, GGMLType, GGUFModelReader, GGUFTensorInfo

DEFAULT_CANDIDATE_TIERS: tuple[str, ...] = (
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "Q2_K",
    "IQ3_XXS",
    "IQ3_S",
    "Q3_K",
    "IQ4_XS",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
)

TIER_TO_GGML_TYPE: dict[str, GGMLType] = {
    "IQ1_S": GGMLType.IQ1_S,
    "IQ1_M": GGMLType.IQ1_M,
    "IQ2_XXS": GGMLType.IQ2_XXS,
    "IQ2_XS": GGMLType.IQ2_XS,
    "IQ2_S": GGMLType.IQ2_S,
    "Q2_K": GGMLType.Q2_K,
    "IQ3_XXS": GGMLType.IQ3_XXS,
    "IQ3_S": GGMLType.IQ3_S,
    "Q3_K": GGMLType.Q3_K,
    "IQ4_XS": GGMLType.IQ4_XS,
    "IQ4_NL": GGMLType.IQ4_NL,
    "Q4_K": GGMLType.Q4_K,
    "Q5_K": GGMLType.Q5_K,
    "Q6_K": GGMLType.Q6_K,
    "Q8_0": GGMLType.Q8_0,
    "BF16": GGMLType.BF16,
    "F16": GGMLType.F16,
}

TIER_EFFECTIVE_BPW: dict[str, float] = {
    name: (GGML_TYPE_TRAITS[gtype][1] * 8.0) / GGML_TYPE_TRAITS[gtype][0]
    for name, gtype in TIER_TO_GGML_TYPE.items()
}

# Structural role sensitivity priors (used ONLY when empirical KL overrides are not provided).
ROLE_SENSITIVITY_PRIOR: dict[str, float] = {
    "output_head": 18.0,
    "token_embd": 8.0,
    "ssm_out": 12.75,
    "ssm_proj": 6.5,
    "attn_out": 4.2,
    "attn_qkv": 3.5,
    "mtp_draft": 5.0,
    "moe_router": 14.0,
    "moe_shared_ffn": 3.2,
    "dense_ffn_boundary": 2.4,
    "dense_ffn_middle": 1.3,
    "moe_routed_boundary": 1.8,
    "moe_routed_middle": 1.0,
    "aux_proj": 3.0,
    "vision_tower": 3.0,
    "ple_ngram": 0.0,
    "norm_or_bias": 0.0,
}

# Explicit First-Match priority order (lower number = emitted earlier in llama-quantize CLI)
ROLE_PRIORITY: dict[str, int] = {
    "mtp_draft": 0,
    "output_head": 1,
    "token_embd": 2,
    "ssm_out": 3,
    "ssm_proj": 4,
    "attn_out": 5,
    "attn_qkv": 6,
    "moe_shared_ffn": 7,
    "moe_routed_boundary": 8,
    "moe_routed_middle": 9,
    "dense_ffn_boundary": 10,
    "dense_ffn_middle": 11,
    "aux_proj": 12,
}

_BLK_RE = re.compile(r"(?:^|\.)blk\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class ClassifiedTensor:
    name: str
    role: str
    layer_idx: int | None
    numel: int
    current_nbytes: int
    current_type: str
    vram_resident: bool
    quantizable: bool
    ne0: int = 0


@dataclass(frozen=True)
class TensorGroupSpec:
    """A structural group of tensors sharing a quantization assignment in MCKP DP."""

    group_id: str
    role: str
    regex_pattern: str
    tensor_names: tuple[str, ...]
    numel: int
    vram_resident: bool
    candidate_tiers: tuple[str, ...]
    kl_by_tier: Mapping[str, float]
    bytes_by_tier: Mapping[str, int]
    layer_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class TopologySummary:
    architecture: str
    total_tensors: int
    total_params: int
    num_backbone_layers: int
    mtp_block_indices: tuple[int, ...]
    has_nextn_prefix: bool
    tied_embeddings: bool
    has_ssm: bool
    has_moe: bool
    has_ple_ngram: bool
    has_vision: bool
    role_counts: dict[str, int]
    role_params: dict[str, int]


@dataclass(frozen=True)
class MinimaxDPResult:
    """Result of tail-guarded / minimax Pareto MCKP DP (`AutoKL-Minimax-DP`)."""

    assignments: dict[str, str]
    used_bytes: int
    total_kl: float
    max_tensor_kl: float
    p95_tensor_kl: float
    p99_tensor_kl: float
    minimax_cap_used: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignments": dict(self.assignments),
            "used_bytes": self.used_bytes,
            "total_kl": round(self.total_kl, 6),
            "max_tensor_kl": round(self.max_tensor_kl, 6),
            "p95_tensor_kl": round(self.p95_tensor_kl, 6),
            "p99_tensor_kl": round(self.p99_tensor_kl, 6),
            "minimax_cap_used": (
                None if self.minimax_cap_used is None else round(self.minimax_cap_used, 6)
            ),
        }


@dataclass(frozen=True)
class AutoKLPlan:
    architecture: str
    target_vram_bytes: int
    planned_vram_bytes: int
    total_quantizable_params: int
    effective_bpw: float
    total_expected_kl: float
    assignments: dict[str, str]
    group_bytes: dict[str, int]
    group_kl: dict[str, float]
    llama_quantize_args: list[str]
    warnings: list[str] = field(default_factory=list)
    max_tensor_kl: float | None = None
    tail_guard_config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "architecture": self.architecture,
            "target_vram_gib": round(self.target_vram_bytes / (1024**3), 3),
            "planned_vram_gib": round(self.planned_vram_bytes / (1024**3), 3),
            "total_quantizable_params": self.total_quantizable_params,
            "effective_bpw": round(self.effective_bpw, 4),
            "total_expected_kl": round(self.total_expected_kl, 6),
            "assignments": dict(self.assignments),
            "group_bytes": dict(self.group_bytes),
            "group_kl": {k: round(v, 6) for k, v in self.group_kl.items()},
            "llama_quantize_args": list(self.llama_quantize_args),
            "warnings": list(self.warnings),
        }
        if self.max_tensor_kl is not None:
            out["max_tensor_kl"] = round(self.max_tensor_kl, 6)
        if self.tail_guard_config is not None:
            out["tail_guard_config"] = dict(self.tail_guard_config)
        return out


def classify_gguf_tensor(
    name: str,
    dims: Sequence[int],
    num_backbone_layers: int,
    mtp_block_indices: Sequence[int] = (),
    tied_embeddings: bool = False,
    token_embd_on_gpu: bool = True,
) -> tuple[str, int | None, bool, bool]:
    """Classify any GGUF tensor into (role, layer_idx, vram_resident, quantizable)."""
    lname = name.lower()
    is_1d = len(dims) <= 1 or min(dims) == 1
    m = _BLK_RE.search(name)
    blk_idx = int(m.group(1)) if m else None

    # 1D tensors, norms, biases, conv1d kernels, and scalar SSM log-decay params are kept unquantized
    if (
        is_1d
        or lname.endswith(".bias")
        or "_norm" in lname
        or ".norm" in lname
        or "norm.weight" in lname
        or "rope_freqs" in lname
        or "conv1d" in lname
        or "a_log" in lname
        or "dt_bias" in lname
    ):
        return ("norm_or_bias", blk_idx, True, False)

    if "per_layer_token_embd" in lname or "ngram" in lname or "ple_" in lname:
        return ("ple_ngram", None, False, False)

    if lname in ("token_embd.weight", "embed_tokens.weight"):
        # Tied embeddings double as lm_head and must be VRAM-resident & protected
        vram = bool(tied_embeddings or token_embd_on_gpu)
        return ("token_embd", None, vram, True)

    if lname in ("output.weight", "lm_head.weight"):
        return ("output_head", None, True, True)

    if lname.startswith(("v.", "mm.", "vision.", "visual.")):
        return ("vision_tower", None, False, True)

    if "nextn." in lname or lname.startswith("mtp."):
        return ("mtp_draft", blk_idx, True, True)

    if m is not None:
        layer_idx = int(m.group(1))
        suffix = m.group(2).lower()
        if layer_idx in mtp_block_indices:
            return ("mtp_draft", layer_idx, True, True)

        b_span = max(1, round(num_backbone_layers * 0.10)) if num_backbone_layers >= 8 else 1
        is_boundary = (layer_idx < b_span) or (layer_idx >= num_backbone_layers - b_span)

        if "ssm_out" in suffix:
            return ("ssm_out", layer_idx, True, True)
        if "ssm_" in suffix or "gdn_" in suffix or "mamba_" in suffix:
            return ("ssm_proj", layer_idx, True, True)
        if "attn_output" in suffix or "attn_o." in suffix:
            return ("attn_out", layer_idx, True, True)
        if "attn_" in suffix or suffix.startswith(("wq.", "wk.", "wv.", "wo.")):
            return ("attn_qkv", layer_idx, True, True)
        if "ffn_gate_inp" in suffix or "router" in suffix or suffix == "gate.weight":
            return ("moe_router", layer_idx, True, False)
        if "shexp" in suffix or "shared" in suffix:
            return ("moe_shared_ffn", layer_idx, True, True)
        if "_exps" in suffix or "experts" in suffix:
            role = "moe_routed_boundary" if is_boundary else "moe_routed_middle"
            return (role, layer_idx, True, True)
        if "ffn_" in suffix or "mlp" in suffix:
            role = "dense_ffn_boundary" if is_boundary else "dense_ffn_middle"
            return (role, layer_idx, True, True)
        return ("aux_proj", layer_idx, True, True)

    # Non-block 2D auxiliary projections (e.g. Gemma-4 per_layer_model_proj.weight)
    return ("aux_proj", None, True, True)


def _detect_backbone_and_mtp_layers(
    tensors: Mapping[str, GGUFTensorInfo],
    metadata: Mapping[str, Any],
) -> tuple[int, tuple[int, ...], bool]:
    """Infer backbone layer count and MTP block indices directly from GGUF metadata + names."""
    arch = str(metadata.get("general.architecture", ""))
    meta_blocks = metadata.get(f"{arch}.block_count")
    nextn_layers = int(metadata.get(f"{arch}.nextn_predict_layers", 0) or 0)
    has_nextn_prefix = any("nextn." in name.lower() for name in tensors)

    blk_indices: set[int] = set()
    nextn_blk_indices: set[int] = set()
    for name in tensors:
        m = _BLK_RE.search(name)
        if m:
            idx = int(m.group(1))
            blk_indices.add(idx)
            if "nextn." in name.lower() or any(k in name.lower() for k in ("eh_proj", "enorm", "hnorm")):
                nextn_blk_indices.add(idx)

    if not blk_indices:
        return (int(meta_blocks or 0), (), has_nextn_prefix)

    max_blk = max(blk_indices)
    if meta_blocks is not None and int(meta_blocks) > 0:
        mb = int(meta_blocks)
        if (
            nextn_layers > 0
            and mb > nextn_layers
            and max_blk < mb
            and nextn_blk_indices
            and any(i >= mb - nextn_layers for i in nextn_blk_indices)
        ):
            # llama.cpp stores block_count INCLUSIVE of nextn_predict_layers ONLY when MTP weights exist
            n_backbone = mb - nextn_layers
            mtp_blocks = tuple(sorted(i for i in blk_indices if i >= n_backbone))
        else:
            n_backbone = mb
            mtp_blocks = tuple(sorted(i for i in blk_indices if i >= n_backbone))
            if not mtp_blocks and nextn_blk_indices:
                min_nextn = min(nextn_blk_indices)
                if min_nextn > 0:
                    n_backbone = min_nextn
                    mtp_blocks = tuple(sorted(i for i in blk_indices if i >= n_backbone))
    else:
        if nextn_blk_indices:
            n_backbone = min(nextn_blk_indices)
            mtp_blocks = tuple(sorted(i for i in blk_indices if i >= n_backbone))
        else:
            n_backbone = max_blk + 1
            mtp_blocks = ()

    return (n_backbone, mtp_blocks, has_nextn_prefix)


def inspect_gguf_topology(
    reader_or_path: GGUFModelReader | str | Path,
    token_embd_on_gpu: bool = True,
) -> tuple[TopologySummary, list[ClassifiedTensor]]:
    """Inspect any GGUF model and return its full structural summary and classified tensor list."""
    reader = (
        reader_or_path
        if isinstance(reader_or_path, GGUFModelReader)
        else GGUFModelReader(reader_or_path)
    )
    n_backbone, mtp_blocks, has_nextn = _detect_backbone_and_mtp_layers(
        reader.tensors, reader.metadata
    )
    lower_names = {n.lower() for n in reader.tensors}
    tied_embeddings = (
        ("token_embd.weight" in lower_names or "embed_tokens.weight" in lower_names)
        and ("output.weight" not in lower_names and "lm_head.weight" not in lower_names)
    )

    classified: list[ClassifiedTensor] = []
    role_counts: dict[str, int] = {}
    role_params: dict[str, int] = {}

    for info in reader.tensors.values():
        role, layer_idx, vram_res, quantizable = classify_gguf_tensor(
            info.name,
            info.dims,
            n_backbone,
            mtp_blocks,
            tied_embeddings=tied_embeddings,
            token_embd_on_gpu=token_embd_on_gpu,
        )
        ct = ClassifiedTensor(
            name=info.name,
            role=role,
            layer_idx=layer_idx,
            numel=info.numel,
            current_nbytes=info.nbytes,
            current_type=info.type_name,
            vram_resident=vram_res,
            quantizable=quantizable,
            ne0=int(info.dims[0]) if info.dims else 0,
        )
        classified.append(ct)
        role_counts[role] = role_counts.get(role, 0) + 1
        role_params[role] = role_params.get(role, 0) + info.numel

    summary = TopologySummary(
        architecture=reader.architecture,
        total_tensors=len(classified),
        total_params=sum(c.numel for c in classified),
        num_backbone_layers=n_backbone,
        mtp_block_indices=mtp_blocks,
        has_nextn_prefix=has_nextn,
        tied_embeddings=tied_embeddings,
        has_ssm=("ssm_out" in role_counts or "ssm_proj" in role_counts),
        has_moe=("moe_routed_middle" in role_counts or "moe_routed_boundary" in role_counts),
        has_ple_ngram=("ple_ngram" in role_counts),
        has_vision=("vision_tower" in role_counts),
        role_counts=role_counts,
        role_params=role_params,
    )
    return summary, classified


def _effective_ggml_type_for_ne0(ne0: int, tier: str) -> tuple[GGMLType, float]:
    """Model upstream llama.cpp block-alignment fallback when `ne0` is not divisible by `QK_K=256`.

    For example, Gemma-4-26B-A4B `ffn_down_exps.weight` has `ne0=704` (`704 % 256 != 0`), so
    `llama-quantize` promotes K-Quant/IQ requests to 32-element block types (`IQ4_NL` / `Q5_0` / `Q8_0`).
    """
    gtype = TIER_TO_GGML_TYPE[tier]
    blk_elems, _ = GGML_TYPE_TRAITS[gtype]
    if ne0 > 0 and ne0 % blk_elems != 0:
        if ne0 % 32 == 0:
            if tier == "Q6_K":
                return GGMLType.Q8_0, 8.50
            if tier == "Q5_K":
                return GGMLType.Q5_0, 5.50
            return GGMLType.IQ4_NL, 4.50
        return GGMLType.F16, 16.0
    return gtype, TIER_EFFECTIVE_BPW[tier]


def _tier_bytes_for_numel(numel: int, tier: str, ne0: int = 0) -> int:
    gtype, _ = _effective_ggml_type_for_ne0(ne0, tier)
    blk_elems, blk_bytes = GGML_TYPE_TRAITS[gtype]
    blocks = (numel + blk_elems - 1) // blk_elems
    return blocks * blk_bytes


def _default_kl_curve_items(
    role: str,
    items: Sequence[ClassifiedTensor],
    candidate_tiers: Sequence[str],
    decay_alpha: float = 1.15,
) -> dict[str, float]:
    """Additive rate-distortion prior accounting for per-tensor `ne0` block-alignment fallbacks."""
    prior = ROLE_SENSITIVITY_PRIOR.get(role, 1.0)
    out: dict[str, float] = {}
    for tier in candidate_tiers:
        total_kl = 0.0
        for c in items:
            _, eff_bpw = _effective_ggml_type_for_ne0(c.ne0, tier)
            scale = prior * (max(c.numel, 1) / 1e9)
            total_kl += float(scale * (2.0 ** (-decay_alpha * eff_bpw)))
        out[tier] = total_kl
    return out


def _default_kl_curve(
    role: str,
    numel: int,
    candidate_tiers: Sequence[str],
    decay_alpha: float = 1.15,
) -> dict[str, float]:
    """Additive rate-distortion prior D(q) = prior * (numel/1e9) * 2^(-alpha * bpw).

    Scales linearly with `numel` so splitting a group into per-layer groups preserves total
    distortion invariance (sum_l D_l == D_total).
    """
    prior = ROLE_SENSITIVITY_PRIOR.get(role, 1.0)
    scale = prior * (max(numel, 1) / 1e9)
    return {
        tier: float(scale * (2.0 ** (-decay_alpha * TIER_EFFECTIVE_BPW[tier])))
        for tier in candidate_tiers
    }


def _role_allowed_tiers(role: str, protect_boundaries: bool = True) -> tuple[str, ...]:
    if role == "output_head":
        return ("Q5_K", "Q6_K", "Q8_0")
    if role == "token_embd":
        # Allow Q2_K..Q8_0 so embeddings never starve transformer layers under tight VRAM budgets
        return ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
    if role == "ssm_out":
        return ("Q4_K", "Q5_K", "Q6_K", "Q8_0")
    if role in ("ssm_proj", "attn_out", "attn_qkv", "aux_proj"):
        return ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
    if role == "mtp_draft":
        return ("Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
    if role == "moe_shared_ffn":
        return ("IQ4_XS", "Q4_K", "Q5_K", "Q6_K")
    if role == "dense_ffn_boundary":
        return ("IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K")
    if role == "dense_ffn_middle":
        # Dense FFNs collapse under IQ1_*; restrict IQ1_S/IQ1_M strictly to sparse MoE routed experts
        return ("IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K")
    if role == "moe_routed_boundary":
        return (
            ("IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K", "IQ3_XXS", "IQ3_S", "Q3_K", "IQ4_XS", "Q4_K", "Q5_K")
            if protect_boundaries
            else DEFAULT_CANDIDATE_TIERS
        )
    if role == "moe_routed_middle":
        return DEFAULT_CANDIDATE_TIERS
    return ("Q4_K", "Q6_K", "Q8_0")


def _build_exact_group_regex(
    role: str,
    tensor_names: Sequence[str],
    layer_indices: Sequence[int],
    has_nextn_prefix: bool,
    mtp_block_indices: Sequence[int] = (),
) -> str:
    """Construct a compact, anchored, collision-free ECMAScript regex from actual group tensors."""
    if role == "mtp_draft":
        parts = []
        if has_nextn_prefix or any("nextn." in n.lower() for n in tensor_names):
            parts.append(r"(?:^|\.)nextn\..*")
        mtp_set = set(mtp_block_indices)
        pure_mtp_blks = sorted(i for i in set(layer_indices) if i in mtp_set)
        if pure_mtp_blks:
            idx_pat = "|".join(str(i) for i in pure_mtp_blks)
            parts.append(rf"^blk\.(?:{idx_pat})\..*")
        other = [
            re.escape(n)
            for n in tensor_names
            if "nextn." not in n.lower()
            and not (_BLK_RE.search(n) and int(_BLK_RE.search(n).group(1)) in mtp_set)
        ]
        if other:
            parts.append(rf"^(?:{'|'.join(sorted(set(other)))})$")
        return "|".join(parts) if parts else r"(?:^|\.)nextn\..*"

    blk_suffixes: dict[str, set[int]] = {}
    non_blk: list[str] = []
    for name in tensor_names:
        m = _BLK_RE.search(name)
        if m:
            blk_suffixes.setdefault(m.group(2), set()).add(int(m.group(1)))
        else:
            non_blk.append(re.escape(name))

    # Group suffixes that share the exact same set of layer indices for compact CLI flags
    layer_set_to_suffixes: dict[tuple[int, ...], list[str]] = {}
    for suf, idxs in blk_suffixes.items():
        key = tuple(sorted(idxs))
        layer_set_to_suffixes.setdefault(key, []).append(re.escape(suf))

    parts = []
    for idx_tuple, sufs in sorted(layer_set_to_suffixes.items()):
        idx_pat = "|".join(str(i) for i in idx_tuple)
        suf_pat = "|".join(sorted(set(sufs)))
        parts.append(rf"^blk\.(?:{idx_pat})\.(?:{suf_pat})$")
    if non_blk:
        parts.append(rf"^(?:{'|'.join(sorted(set(non_blk)))})$")
    return "|".join(parts)


def build_groups_from_topology(
    summary: TopologySummary,
    classified: Sequence[ClassifiedTensor],
    empirical_kl_overrides: Mapping[str, Mapping[str, float]] | None = None,
    protect_boundaries: bool = True,
    per_layer_ffn_granularity: bool = False,
    split_ffn_down: bool = False,
) -> list[TensorGroupSpec]:
    """Build priority-ordered MCKP DP tensor groups from any inspected GGUF topology."""
    buckets: dict[str, list[ClassifiedTensor]] = {}
    for ct in classified:
        if not ct.vram_resident or not ct.quantizable:
            continue
        is_ffn_down = (
            split_ffn_down
            and ct.role.startswith(("moe_routed", "dense_ffn"))
            and "ffn_down" in ct.name.lower()
        )
        base_gid = f"{ct.role}_down" if is_ffn_down else ct.role
        if (
            per_layer_ffn_granularity
            and ct.layer_idx is not None
            and ct.role.startswith(("moe_routed", "dense_ffn"))
        ):
            gid = f"{base_gid}_L{ct.layer_idx}"
        else:
            gid = base_gid
        buckets.setdefault(gid, []).append(ct)

    # Sort strictly by First-Match priority (mtp_draft & output_head FIRST, never alphabetical!)
    ordered_gids = sorted(
        buckets.keys(),
        key=lambda g: (
            ROLE_PRIORITY.get(buckets[g][0].role, 99),
            min((c.layer_idx for c in buckets[g] if c.layer_idx is not None), default=-1),
            g,
        ),
    )

    groups: list[TensorGroupSpec] = []
    for gid in ordered_gids:
        items = buckets[gid]
        role = items[0].role
        numel = sum(c.numel for c in items)
        layers = tuple(sorted({c.layer_idx for c in items if c.layer_idx is not None}))
        names = tuple(c.name for c in items)
        tiers = _role_allowed_tiers(role, protect_boundaries=protect_boundaries)
        bytes_map = {
            t: sum(_tier_bytes_for_numel(c.numel, t, ne0=c.ne0) for c in items)
            for t in tiers
        }

        if empirical_kl_overrides and gid in empirical_kl_overrides:
            kl_map = {
                t: float(empirical_kl_overrides[gid][t])
                for t in tiers
                if t in empirical_kl_overrides[gid]
            }
            if len(kl_map) != len(tiers):
                fallback = _default_kl_curve_items(role, items, tiers)
                fallback.update(kl_map)
                kl_map = fallback
        else:
            kl_map = _default_kl_curve_items(role, items, tiers)

        groups.append(
            TensorGroupSpec(
                group_id=gid,
                role=role,
                regex_pattern=_build_exact_group_regex(
                    role, names, layers, summary.has_nextn_prefix, summary.mtp_block_indices
                ),
                tensor_names=names,
                numel=numel,
                vram_resident=True,
                candidate_tiers=tiers,
                kl_by_tier=kl_map,
                bytes_by_tier=bytes_map,
                layer_indices=layers,
            )
        )
    return groups


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-negative integer, got {value!r} ({type(value).__name__})")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _validate_pos_int(value: Any, name: str) -> int:
    iv = _validate_nonneg_int(value, name)
    if iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _validate_finite_float(value: Any, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite number, got {value!r} ({type(value).__name__})")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if fv < 0.0:
            raise ValueError(f"{name} must be >= 0, got {fv}")
    else:
        if fv <= 0.0:
            raise ValueError(f"{name} must be > 0, got {fv}")
    return fv


def _validate_group_specs(groups: Sequence[TensorGroupSpec]) -> None:
    for g in groups:
        if not g.candidate_tiers:
            raise ValueError(f"Group {g.group_id!r} has no candidate_tiers")
        for t in g.candidate_tiers:
            if t not in g.bytes_by_tier:
                raise ValueError(f"Group {g.group_id!r} missing bytes_by_tier entry for tier {t!r}")
            if t not in g.kl_by_tier:
                raise ValueError(f"Group {g.group_id!r} missing kl_by_tier entry for tier {t!r}")
            _validate_pos_int(g.bytes_by_tier[t], f"{g.group_id}.bytes_by_tier[{t!r}]")
            _validate_finite_float(g.kl_by_tier[t], f"{g.group_id}.kl_by_tier[{t!r}]", allow_zero=True)


def _group_per_tensor_kl(group: TensorGroupSpec, tier: str) -> float:
    n_tensors = max(1, len(group.tensor_names))
    return float(group.kl_by_tier[tier]) / float(n_tensors)


def _tier_effective_bpw_for_group(group: TensorGroupSpec, tier: str) -> float:
    if tier in TIER_EFFECTIVE_BPW:
        return TIER_EFFECTIVE_BPW[tier]
    if group.numel > 0:
        return (int(group.bytes_by_tier[tier]) * 8.0) / float(group.numel)
    raise ValueError(f"Cannot determine effective bitwidth for custom tier {tier!r} in group {group.group_id!r}")


def _resolve_group_float_bound(
    bound: float | Mapping[str, float] | None,
    group: TensorGroupSpec,
    name: str,
) -> float | None:
    if bound is None:
        return None
    if isinstance(bound, Mapping):
        raw: Any = None
        if group.group_id in bound:
            raw = bound[group.group_id]
        elif group.role in bound:
            raw = bound[group.role]
        elif "*" in bound:
            raw = bound["*"]
        else:
            return None
        return _validate_finite_float(raw, f"{name}[{group.group_id!r}]", allow_zero=True)
    return _validate_finite_float(bound, name, allow_zero=True)


def _solve_unconstrained_pareto_mckp_dp(
    groups: Sequence[TensorGroupSpec],
    valid_tiers_by_group: Sequence[tuple[str, ...]],
    budget: int,
    fixed_overhead_bytes: int,
    max_frontier_states: int,
) -> tuple[dict[str, str], int, float]:
    """Core exact unbucketed Pareto-frontier MCKP DP over pre-filtered feasible tiers."""
    suffix_min = [0] * (len(groups) + 1)
    for i in range(len(groups) - 1, -1, -1):
        suffix_min[i] = suffix_min[i + 1] + min(
            int(groups[i].bytes_by_tier[t]) for t in valid_tiers_by_group[i]
        )

    frontier: list[tuple[int, float, tuple[str, ...]]] = [(0, 0.0, ())]

    for idx, (g, valid_tiers) in enumerate(zip(groups, valid_tiers_by_group)):
        rem_min = suffix_min[idx + 1]
        opts = sorted(
            ((int(g.bytes_by_tier[t]), float(g.kl_by_tier[t]), t) for t in valid_tiers),
            key=lambda x: (x[0], x[1]),
        )
        pareto_opts: list[tuple[int, float, str]] = []
        best_kl = float("inf")
        for b, k, t in opts:
            if k < best_kl - 1e-15:
                pareto_opts.append((b, k, t))
                best_kl = k

        candidates: list[tuple[int, float, tuple[str, ...]]] = []
        for fb, fkl, fch in frontier:
            for ob, okl, ot in pareto_opts:
                nb = fb + ob
                if nb + rem_min <= budget:
                    candidates.append((nb, fkl + okl, fch + (ot,)))

        if not candidates:
            raise ValueError(
                f"Infeasible VRAM budget during DP transition at group {g.group_id!r}: "
                f"available={budget} bytes."
            )

        candidates.sort(key=lambda x: (x[0], x[1]))
        pruned: list[tuple[int, float, tuple[str, ...]]] = []
        best_so_far = float("inf")
        for nb, nkl, nch in candidates:
            if nkl < best_so_far - 1e-15:
                pruned.append((nb, nkl, nch))
                best_so_far = nkl

        if len(pruned) > max_frontier_states:
            indices = np.linspace(0, len(pruned) - 1, max_frontier_states, dtype=int)
            pruned = [pruned[int(i)] for i in sorted(set(indices.tolist()))]

        frontier = pruned

    best_bytes, best_kl, best_tuple = frontier[-1]
    choices = {g.group_id: tier for g, tier in zip(groups, best_tuple)}
    return (choices, fixed_overhead_bytes + best_bytes, float(best_kl))


def solve_pareto_mckp_dp(
    groups: Sequence[TensorGroupSpec],
    target_vram_bytes: int,
    fixed_overhead_bytes: int = 0,
    max_frontier_states: int = 4096,
    *,
    max_tensor_kl_cap: float | Mapping[str, float] | None = None,
    min_bits_floor: float | Mapping[str, float] | None = None,
    auto_minimax: bool = False,
    minimax_slack: float = 0.0,
    strict_budget: bool = False,
) -> tuple[dict[str, str], int, float]:
    """Exact unbucketed Pareto-frontier Multiple-Choice Knapsack DP solver.

    Supports opt-in tail-bounded / minimax constraints (`AutoKL-Minimax-DP`):
      - `max_tensor_kl_cap`: hard per-tensor KL ceiling (scalar or per-group/role mapping).
      - `min_bits_floor`: hard minimum effective bitwidth floor (scalar or per-group/role mapping).
      - `auto_minimax`: lexicographic Minimax-then-Additive DP that first minimizes the exact
        worst-case per-tensor KL feasible within budget (`C*`), then minimizes additive total KL
        subject to `max_tensor_kl <= C* * (1 + minimax_slack)`.
      - `strict_budget`: fail closed with `ValueError` when the byte budget is infeasible
        (automatically enforced whenever any tail constraint is active).

    When `max_tensor_kl_cap is None`, `min_bits_floor is None`, `auto_minimax=False`, and
    `strict_budget=False`, reduces bit-for-bit identically to original additive `AutoKL-DP`.
    """
    target_bytes = _validate_nonneg_int(target_vram_bytes, "target_vram_bytes")
    fixed_bytes = _validate_nonneg_int(fixed_overhead_bytes, "fixed_overhead_bytes")
    max_states = _validate_pos_int(max_frontier_states, "max_frontier_states")
    slack = _validate_finite_float(minimax_slack, "minimax_slack", allow_zero=True)
    if not isinstance(auto_minimax, bool):
        raise TypeError(f"auto_minimax must be a bool, got {auto_minimax!r}")
    if not isinstance(strict_budget, bool):
        raise TypeError(f"strict_budget must be a bool, got {strict_budget!r}")
    if max_tensor_kl_cap is not None and not isinstance(max_tensor_kl_cap, Mapping):
        _validate_finite_float(max_tensor_kl_cap, "max_tensor_kl_cap", allow_zero=True)
    if min_bits_floor is not None and not isinstance(min_bits_floor, Mapping):
        _validate_finite_float(min_bits_floor, "min_bits_floor", allow_zero=True)

    _validate_group_specs(groups)

    budget = target_bytes - fixed_bytes
    tail_constrained = (
        max_tensor_kl_cap is not None or min_bits_floor is not None or auto_minimax
    )
    enforce_strict = strict_budget or tail_constrained

    if not groups:
        if enforce_strict and budget < 0:
            raise ValueError(
                f"Infeasible VRAM budget: target_vram_bytes={target_bytes} < "
                f"fixed_overhead_bytes={fixed_bytes}."
            )
        return ({}, fixed_bytes, 0.0)

    valid_tiers_by_group: list[tuple[str, ...]] = []
    for g in groups:
        cap_g = _resolve_group_float_bound(max_tensor_kl_cap, g, "max_tensor_kl_cap")
        floor_g = _resolve_group_float_bound(min_bits_floor, g, "min_bits_floor")
        vt: list[str] = []
        for t in g.candidate_tiers:
            if cap_g is not None and _group_per_tensor_kl(g, t) > cap_g + 1e-15:
                continue
            if floor_g is not None and _tier_effective_bpw_for_group(g, t) < floor_g - 1e-12:
                continue
            vt.append(t)
        if not vt:
            raise ValueError(
                f"Infeasible tail/bitwidth constraint for group {g.group_id!r}: "
                f"no candidate tier satisfies max_tensor_kl_cap={cap_g} and min_bits_floor={floor_g}."
            )
        valid_tiers_by_group.append(tuple(vt))

    min_possible = sum(
        min(int(g.bytes_by_tier[t]) for t in vt) for g, vt in zip(groups, valid_tiers_by_group)
    )
    if budget < min_possible:
        if enforce_strict:
            raise ValueError(
                f"Infeasible VRAM budget: available={budget} bytes < "
                f"minimum_required={min_possible} bytes "
                f"(target={target_bytes}, fixed_overhead={fixed_bytes})."
            )
        choices = {
            g.group_id: min(
                vt, key=lambda t: (int(g.bytes_by_tier[t]), float(g.kl_by_tier[t]))
            )
            for g, vt in zip(groups, valid_tiers_by_group)
        }
        used = fixed_bytes + sum(int(g.bytes_by_tier[choices[g.group_id]]) for g in groups)
        kl = sum(float(g.kl_by_tier[choices[g.group_id]]) for g in groups)
        return (choices, used, kl)

    if auto_minimax:
        # Exact binary search over all distinct per-tensor KL values for minimum feasible ceiling C*
        all_caps = sorted(
            {
                _group_per_tensor_kl(g, t)
                for g, vt in zip(groups, valid_tiers_by_group)
                for t in vt
            }
        )
        lo, hi = 0, len(all_caps) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            cand_cap = all_caps[mid]
            min_bytes = 0
            feasible = True
            for g, vt in zip(groups, valid_tiers_by_group):
                tier_bytes = [
                    int(g.bytes_by_tier[t])
                    for t in vt
                    if _group_per_tensor_kl(g, t) <= cand_cap + 1e-15
                ]
                if not tier_bytes:
                    feasible = False
                    break
                min_bytes += min(tier_bytes)
                if min_bytes > budget:
                    feasible = False
                    break
            if feasible:
                hi = mid
            else:
                lo = mid + 1
        c_star = all_caps[lo]
        eff_cap = c_star * (1.0 + slack)
        valid_tiers_by_group = [
            tuple(t for t in vt if _group_per_tensor_kl(g, t) <= eff_cap + 1e-15)
            for g, vt in zip(groups, valid_tiers_by_group)
        ]

    return _solve_unconstrained_pareto_mckp_dp(
        groups, valid_tiers_by_group, budget, fixed_bytes, max_states
    )


def solve_minimax_mckp_dp(
    groups: Sequence[TensorGroupSpec],
    target_vram_bytes: int,
    fixed_overhead_bytes: int = 0,
    max_frontier_states: int = 4096,
    *,
    max_tensor_kl_cap: float | Mapping[str, float] | None = None,
    min_bits_floor: float | Mapping[str, float] | None = None,
    auto_minimax: bool = True,
    minimax_slack: float = 0.0,
) -> MinimaxDPResult:
    """Solve `AutoKL-Minimax-DP` and return full per-tensor tail KL quantile diagnostics.

    Always enforces strict budget feasibility (`strict_budget=True`) and rejects `NaN`/`Inf`/`bool`.
    When `max_tensor_kl_cap` is provided without `auto_minimax`, enforces the hard ceiling
    `max_tensor_kl <= max_tensor_kl_cap` while minimizing total additive KL; when
    `auto_minimax=True`, computes the exact globally optimal minimax ceiling `C*` feasible under
    the byte budget (and optional cap/floor) before solving exact additive Pareto MCKP DP.
    """
    choices, used_bytes, total_kl = solve_pareto_mckp_dp(
        groups,
        target_vram_bytes=target_vram_bytes,
        fixed_overhead_bytes=fixed_overhead_bytes,
        max_frontier_states=max_frontier_states,
        max_tensor_kl_cap=max_tensor_kl_cap,
        min_bits_floor=min_bits_floor,
        auto_minimax=auto_minimax,
        minimax_slack=minimax_slack,
        strict_budget=True,
    )
    if not groups:
        return MinimaxDPResult(
            assignments={},
            used_bytes=used_bytes,
            total_kl=0.0,
            max_tensor_kl=0.0,
            p95_tensor_kl=0.0,
            p99_tensor_kl=0.0,
            minimax_cap_used=0.0 if auto_minimax else None,
        )

    per_tensor_kls: list[float] = []
    for g in groups:
        tkl = _group_per_tensor_kl(g, choices[g.group_id])
        n_tensors = max(1, len(g.tensor_names))
        per_tensor_kls.extend([tkl] * n_tensors)

    arr = np.asarray(per_tensor_kls, dtype=np.float64)
    max_tkl = float(np.max(arr))
    p95_tkl = float(np.percentile(arr, 95))
    p99_tkl = float(np.percentile(arr, 99))
    cap_used: float | None = max_tkl if auto_minimax else (
        float(max_tensor_kl_cap)
        if (max_tensor_kl_cap is not None and not isinstance(max_tensor_kl_cap, Mapping))
        else None
    )
    return MinimaxDPResult(
        assignments=choices,
        used_bytes=used_bytes,
        total_kl=total_kl,
        max_tensor_kl=max_tkl,
        p95_tensor_kl=p95_tkl,
        p99_tensor_kl=p99_tkl,
        minimax_cap_used=cap_used,
    )


def verify_first_match_regex_integrity(
    groups: Sequence[TensorGroupSpec],
    regex_rules: Sequence[tuple[str, str]],
) -> None:
    """Simulate llama-quantize First-Match `std::regex_search` and fail closed on any collision/miss."""
    compiled = [(re.compile(pat), gid) for pat, gid in regex_rules]
    for g in groups:
        for name in g.tensor_names:
            matched_gid: str | None = None
            for cre, gid in compiled:
                if cre.search(name):
                    matched_gid = gid
                    break
            if matched_gid is None:
                raise RuntimeError(
                    f"llama-quantize regex audit failed: tensor {name!r} (group {g.group_id}) "
                    "matched ZERO --tensor-type rules."
                )
            if matched_gid != g.group_id:
                raise RuntimeError(
                    f"llama-quantize First-Match collision: tensor {name!r} (group {g.group_id}) "
                    f"was hijacked by earlier group {matched_gid!r}."
                )


def emit_llama_quantize_args(
    groups: Sequence[TensorGroupSpec],
    assignments: Mapping[str, str],
    default_tier: str = "Q4_K_M",
    verify_first_match: bool = True,
) -> list[str]:
    """Emit verified, collision-free `llama-quantize` flags (including token/output helpers)."""
    args: list[str] = []
    rules_for_audit: list[tuple[str, str]] = []

    for g in groups:
        tier = assignments[g.group_id]
        if g.regex_pattern.startswith("^mtp\\."):
            raise ValueError(
                f"Unsafe MTP regex {g.regex_pattern!r}: GGUF stores MTP weights under nextn.* or blk.<N>.*"
            )
        if g.role == "token_embd":
            args.extend(["--token-embedding-type", tier.lower()])
        elif g.role == "output_head":
            args.extend(["--output-tensor-type", tier.lower()])
        args.extend(["--tensor-type", f"{g.regex_pattern}={tier.lower()}"])
        rules_for_audit.append((g.regex_pattern, g.group_id))

    if verify_first_match:
        verify_first_match_regex_integrity(groups, rules_for_audit)

    args.append(default_tier)
    return args


def plan_gguf_quantization(
    reader_or_path: GGUFModelReader | str | Path,
    target_vram_gib: float,
    empirical_kl_overrides: Mapping[str, Mapping[str, float]] | None = None,
    protect_boundaries: bool = True,
    per_layer_ffn_granularity: bool = False,
    token_embd_on_gpu: bool = True,
    *,
    max_tensor_kl_cap: float | Mapping[str, float] | None = None,
    min_bits_floor: float | Mapping[str, float] | None = None,
    auto_minimax: bool = False,
    minimax_slack: float = 0.0,
    split_ffn_down: bool = False,
    strict_budget: bool = False,
) -> AutoKLPlan:
    """High-level entry point: inspect GGUF -> build groups -> solve Pareto MCKP DP -> emit CLI args."""
    vram_gib = _validate_finite_float(target_vram_gib, "target_vram_gib", allow_zero=False)
    reader = (
        reader_or_path
        if isinstance(reader_or_path, GGUFModelReader)
        else GGUFModelReader(reader_or_path)
    )
    summary, classified = inspect_gguf_topology(
        reader, token_embd_on_gpu=token_embd_on_gpu
    )
    # Include exact GGUF header/metadata overhead + unquantizable VRAM-resident tensors (F32 norms/routers)
    fixed_bytes = reader.data_offset + sum(
        c.current_nbytes for c in classified if c.vram_resident and not c.quantizable
    )
    groups = build_groups_from_topology(
        summary,
        classified,
        empirical_kl_overrides=empirical_kl_overrides,
        protect_boundaries=protect_boundaries,
        per_layer_ffn_granularity=per_layer_ffn_granularity,
        split_ffn_down=split_ffn_down,
    )
    target_bytes = round(vram_gib * (1024**3))
    assignments, used_bytes, total_kl = solve_pareto_mckp_dp(
        groups,
        target_bytes,
        fixed_overhead_bytes=fixed_bytes,
        max_tensor_kl_cap=max_tensor_kl_cap,
        min_bits_floor=min_bits_floor,
        auto_minimax=auto_minimax,
        minimax_slack=minimax_slack,
        strict_budget=strict_budget,
    )

    quant_params = sum(g.numel for g in groups)
    eff_bpw = (used_bytes * 8.0 / quant_params) if quant_params > 0 else 0.0
    max_tkl = (
        max(_group_per_tensor_kl(g, assignments[g.group_id]) for g in groups)
        if groups
        else 0.0
    )
    tail_guard_cfg: dict[str, Any] | None = None
    if (
        max_tensor_kl_cap is not None
        or min_bits_floor is not None
        or auto_minimax
        or split_ffn_down
    ):
        tail_guard_cfg = {
            "max_tensor_kl_cap": (
                dict(max_tensor_kl_cap)
                if isinstance(max_tensor_kl_cap, Mapping)
                else max_tensor_kl_cap
            ),
            "min_bits_floor": (
                dict(min_bits_floor)
                if isinstance(min_bits_floor, Mapping)
                else min_bits_floor
            ),
            "auto_minimax": auto_minimax,
            "minimax_slack": minimax_slack,
            "split_ffn_down": split_ffn_down,
        }

    warnings: list[str] = []
    if used_bytes > target_bytes:
        warnings.append(
            f"Minimum safe VRAM ({used_bytes / 1024**3:.2f} GiB) exceeds target "
            f"{vram_gib:.2f} GiB; emitted lowest-byte feasible plan."
        )
    if summary.tied_embeddings:
        warnings.append(
            "Detected tied embeddings (no standalone output.weight): token_embd.weight kept VRAM-resident and protected."
        )
    if summary.has_ple_ngram:
        warnings.append(
            "Detected PLE/n-gram embedding table: keep external (--ple) on SSD for 0 VRAM usage."
        )
    if summary.has_nextn_prefix or summary.mtp_block_indices:
        warnings.append(
            "Detected native MTP/NextN draft head: run `llama-imatrix --nextn` when building imatrix."
        )

    return AutoKLPlan(
        architecture=summary.architecture,
        target_vram_bytes=target_bytes,
        planned_vram_bytes=used_bytes,
        total_quantizable_params=quant_params,
        effective_bpw=eff_bpw,
        total_expected_kl=total_kl,
        assignments=assignments,
        group_bytes={g.group_id: g.bytes_by_tier[assignments[g.group_id]] for g in groups},
        group_kl={g.group_id: g.kl_by_tier[assignments[g.group_id]] for g in groups},
        llama_quantize_args=emit_llama_quantize_args(groups, assignments),
        warnings=warnings,
        max_tensor_kl=max_tkl,
        tail_guard_config=tail_guard_cfg,
    )


# ---------------------------------------------------------------------------
# Disjoint Multi-Domain Calibration Corpus Builder (Zero Repetition Padding!)
# ---------------------------------------------------------------------------

_BASE_CALIBRATION_PASSAGES: tuple[tuple[str, str], ...] = (
    (
        "stem_math",
        (
            "Let A be a real symmetric n x n matrix with eigenvalues lambda_1 >= ... >= lambda_n. "
            "By the Courant-Fischer min-max theorem, lambda_k equals the maximum over k-dimensional "
            "subspaces U of the minimum Rayleigh quotient x^T A x / (x^T x) for nonzero x in U. "
            "When solving a regularized linear system (A + mu I) x = b via preconditioned conjugate "
            "gradient, the convergence rate depends on the square root of the condition number kappa."
        ),
    ),
    (
        "stem_physics",
        (
            "In a one-dimensional quantum spin-1 chain with AKLT Hamiltonian H = sum_i (S_i . S_{i+1} "
            "+ 1/3 (S_i . S_{i+1})^2 + 2/3), each local interaction projects onto the spin-2 subspace "
            "of neighboring sites. The valence-bond solid ground state has zero energy, a uniform "
            "spectral gap bounded away from zero, and exponentially decaying correlation functions."
        ),
    ),
    (
        "code_python",
        (
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_s, prev_e = merged[-1]\n"
            "        if start <= prev_e:\n"
            "            merged[-1] = (prev_s, max(prev_e, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged"
        ),
    ),
    (
        "code_systems",
        (
            "static inline uint32_t rotl32(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }\n"
            "/* Lock-free ring buffer single-producer write using acquire-release memory ordering. */\n"
            "bool ring_push(ring_t *q, uint64_t val) {\n"
            "    size_t head = atomic_load_explicit(&q->head, memory_order_relaxed);\n"
            "    size_t tail = atomic_load_explicit(&q->tail, memory_order_acquire);\n"
            "    if (head - tail >= q->capacity) return false;\n"
            "    q->buf[head & (q->capacity - 1)] = val;\n"
            "    atomic_store_explicit(&q->head, head + 1, memory_order_release);\n"
            "    return true;\n"
            "}"
        ),
    ),
    (
        "agent_json",
        (
            '{"tool_call": {"id": "call_9f2a", "name": "sql_query", "arguments": {"database": '
            '"telemetry_prod", "sql": "SELECT region, percentile_cont(0.99) WITHIN GROUP (ORDER BY '
            'latency_ms) AS p99_ms FROM rpc_logs WHERE ts >= NOW() - INTERVAL \'15 minutes\' GROUP BY '
            'region ORDER BY p99_ms DESC LIMIT 10;", "read_only": true}}}'
        ),
    ),
    (
        "zh_technical",
        (
            "在混合专家（MoE）与线性注意力（Gated DeltaNet）结合的长上下文架构中，状态更新矩阵的量化误差会"
            "沿时间步递归累积，因此 ssm_out 投影层的 KL 散度敏感度显著高于常规全注意力层。通过基于实测二阶"
            "敏感度的多重选择背包动态规划（MCKP DP），可以在相同显存预算下优先保护敏感通道，避免低比特退化。"
        ),
    ),
    (
        "zh_literary",
        (
            "梅雨季的站台飘着潮湿的煤烟味，远处的信号灯在雾气里晕成一团淡绿。列车进站前，广播里夹杂着电流"
            "杂音报出下一站的名字。她把折叠好的地图塞进风衣口袋，听着铁轨由远及近的低频震动，决定不再等那"
            "班注定晚点的特快。"
        ),
    ),
    (
        "en_prose",
        (
            "By late October the harbor fog lingered until noon, muffling the clang of buoys beyond "
            "the breakwater. In the chart room upstairs, the harbor master logged tidal drift against "
            "barometric pressure in neat graphite columns, noting that the southern channel had silted "
            "two feet shallower since the autumn gale."
        ),
    ),
)


def load_passages_from_file(path: str | Path, default_domain: str = "external") -> list[tuple[str, str]]:
    """Load passages from a `.jsonl` (keys: text/content/prompt) or `.txt` (blank-line split) file."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        out: list[tuple[str, str]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj.get("text") or obj.get("content") or obj.get("prompt") or "").strip()
            domain = str(obj.get("domain") or default_domain)
            if text:
                out.append((domain, text))
        return out
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    return [(default_domain, b) for b in blocks]


def build_disjoint_calibration_corpus(
    extra_passages: Sequence[tuple[str, str]] = (),
    input_files: Sequence[str | Path] = (),
    eval_passages: Sequence[str] = (),
    max_duplicate_ratio: float = 0.01,
    min_estimated_tokens: int = 0,
) -> tuple[str, dict[str, Any]]:
    """Build a strictly deduplicated, eval-disjoint multi-domain calibration corpus.

    Supports loading real external `.txt`/`.jsonl` corpora for production `llama-imatrix`
    (recommended >= 32,768 tokens for MoE expert coverage). Fails closed on repetition padding
    or eval leakage.
    """
    all_items: list[tuple[str, str]] = list(_BASE_CALIBRATION_PASSAGES) + list(extra_passages)
    for fpath in input_files:
        all_items.extend(load_passages_from_file(fpath, default_domain=Path(fpath).stem))

    eval_hashes = {
        hashlib.sha256(p.strip().encode("utf-8")).hexdigest() for p in eval_passages if p.strip()
    }

    seen_hashes: set[str] = set()
    kept_texts: list[str] = []
    domain_counts: dict[str, int] = {}
    dup_count = 0
    eval_leak_count = 0

    for domain, text in all_items:
        clean = text.strip()
        if not clean:
            continue
        h = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        if h in eval_hashes:
            eval_leak_count += 1
            continue
        if h in seen_hashes:
            dup_count += 1
            continue
        seen_hashes.add(h)
        kept_texts.append(clean)
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

    total_seen = len(kept_texts) + dup_count
    dup_ratio = (dup_count / total_seen) if total_seen > 0 else 0.0
    if dup_ratio > max_duplicate_ratio:
        raise ValueError(
            f"Calibration hygiene failed: duplicate ratio {dup_ratio:.2%} exceeds "
            f"allowed ceiling {max_duplicate_ratio:.2%}. Do not pad imatrix with repeated text."
        )
    if eval_leak_count > 0:
        raise ValueError(
            f"Calibration hygiene failed: {eval_leak_count} passage(s) leaked from eval set."
        )

    corpus = "\n\n".join(kept_texts) + "\n"
    est_tokens = max(1, int(len(corpus) / 3.5))
    if min_estimated_tokens > 0 and est_tokens < min_estimated_tokens:
        raise ValueError(
            f"Calibration corpus too small (~{est_tokens} est. tokens < required {min_estimated_tokens}). "
            "Supply real deduplicated external `.txt`/`.jsonl` passages via --input."
        )

    warnings: list[str] = []
    if est_tokens < 32768:
        warnings.append(
            f"Estimated corpus size (~{est_tokens} tokens) is below recommended 32,768 tokens for "
            "production MoE llama-imatrix calibration; pass external corpora via --input."
        )

    report = {
        "unique_passages": len(kept_texts),
        "duplicates_rejected": dup_count,
        "duplicate_ratio": dup_ratio,
        "eval_leaks_blocked": eval_leak_count,
        "domains": domain_counts,
        "total_chars": len(corpus),
        "estimated_tokens": est_tokens,
        "warnings": warnings,
    }
    return corpus, report
