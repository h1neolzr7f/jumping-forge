"""Jumping-Forge: End-to-End Post-Trained LLM to Low-VRAM GGUF Compiler.

Four integrated engines in one Apache-2.0 toolkit:
  1. AutoKL-DP      — Architecture-agnostic mixed-precision GGUF planner (Pareto MCKP DP).
  2. KQuant-Refine  — Bit-exact llama.cpp Q2_K / Q3_K scalar grid & scale refiner.
  3. VSD-MTP        — Lossless frozen-backbone speculative MTP head alignment & auditing.
  4. IsoByte-Arena  — Upper-bounded <= +0.5% iso-byte KLD, Same-Top-1, MTP & behavioral verifier.
"""

from __future__ import annotations

__version__ = "1.1.0"

from .autokl_dp import (
    AutoKLPlan,
    MinimaxDPResult,
    TensorGroupSpec,
    build_disjoint_calibration_corpus,
    classify_gguf_tensor,
    emit_llama_quantize_args,
    inspect_gguf_topology,
    solve_minimax_mckp_dp,
    solve_pareto_mckp_dp,
)
from .gguf_io import GGMLType, GGUFModelReader, GGUFTensorInfo, replace_gguf_tensors_inplace
from .isobyte_arena import (
    ArenaComparisonReport,
    IsoByteViolationError,
    ModelEvalMetrics,
    compare_isobyte_candidates,
    compute_logit_kl_and_top1,
    render_arena_markdown,
    render_arena_svg,
)
from .kquant_refine import (
    Q2KRefinementResult,
    Q3KRefinementResult,
    dequantize_q2_k,
    dequantize_q3_k,
    quantize_q2_k,
    quantize_q3_k,
    refine_q2_k_tensor,
    refine_q3_k_tensor,
)
from .vsd_mtp import (
    MTPDriftAudit,
    audit_mtp_draft_drift,
    expected_tokens_per_step,
    fingerprint_frozen_backbone,
    is_mtp_param_name,
    truncated_lp_two_draft_marginal,
    vsd_em_loss_numpy,
)

__all__ = [
    "ArenaComparisonReport",
    "AutoKLPlan",
    "GGMLType",
    "GGUFModelReader",
    "GGUFTensorInfo",
    "IsoByteViolationError",
    "MTPDriftAudit",
    "MinimaxDPResult",
    "ModelEvalMetrics",
    "Q2KRefinementResult",
    "Q3KRefinementResult",
    "TensorGroupSpec",
    "__version__",
    "audit_mtp_draft_drift",
    "build_disjoint_calibration_corpus",
    "classify_gguf_tensor",
    "compare_isobyte_candidates",
    "compute_logit_kl_and_top1",
    "dequantize_q2_k",
    "dequantize_q3_k",
    "emit_llama_quantize_args",
    "expected_tokens_per_step",
    "fingerprint_frozen_backbone",
    "inspect_gguf_topology",
    "is_mtp_param_name",
    "quantize_q2_k",
    "quantize_q3_k",
    "refine_q2_k_tensor",
    "refine_q3_k_tensor",
    "render_arena_markdown",
    "render_arena_svg",
    "replace_gguf_tensors_inplace",
    "solve_minimax_mckp_dp",
    "solve_pareto_mckp_dp",
    "truncated_lp_two_draft_marginal",
    "vsd_em_loss_numpy",
]
