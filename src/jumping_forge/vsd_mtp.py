"""Engine 3 — VSD-MTP: Lossless Post-Training Speculative MTP Head Alignment & Auditing.

Post-training (SFT, preference optimization, abliteration) shifts the target backbone's
distribution while leaving the frozen Multi-Token Prediction (MTP / NextN) draft head stuck
on the upstream distribution — often costing 15–40% (or even 100%) of speculative decoding
speedup.

Core guarantees:
  1. 100% Frozen Backbone Guard: Full SHA-256 pre/post fingerprinting (handles BF16/FP16/FP32
     via uint8 byte views) aborts saving if even a single bit of any non-MTP parameter drifts.
  2. Normalized Memory-Safe Top-K VSD-EM Objective (`arXiv:2602.05774`) + KL Anchor:
     Computes the normalized E-step acceptance posterior `p_post(x) = min(p_x, q_x) / Z_t`
     (falling back to `p` when `Z_t <= eps`) plus `kl_anchor_weight * KL(p || q)` to prevent
     single-token mode collapse on stationary points of pure EM.
  3. Repaired Sorting-Free 2-Draft Truncated-LP Verifier (`arXiv:2410.18234v2` Eq. 60):
     Exact O(V) marginalization over draft proposals `q_I` verified against target `p`,
     provably guaranteeing `alpha_2 >= alpha_1` on every valid `(target_probs, draft_probs)`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def is_mtp_param_name(name: str, mtp_block_indices: Sequence[int] = ()) -> bool:
    """Return True iff parameter name belongs to a speculative MTP / NextN draft module."""
    lname = name.lower()
    if (
        lname.startswith(("mtp.", "model.mtp.", "nextn.", "model.nextn."))
        or ".mtp." in lname
        or ".nextn." in lname
    ):
        return True
    for idx in mtp_block_indices:
        if f"blk.{idx}." in lname or f"layers.{idx}." in lname:
            return True
    return False


def _tensor_raw_bytes(val: Any) -> bytes:
    """Extract raw contiguous bytes from NumPy arrays or PyTorch tensors (including bfloat16)."""
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val).view(np.uint8).tobytes()
    # PyTorch tensor path (handles torch.bfloat16 cleanly without `.numpy()` TypeError)
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        import torch

        t = val.detach().cpu().contiguous()
        return t.view(torch.uint8).numpy().tobytes()
    return np.ascontiguousarray(val).view(np.uint8).tobytes()


def fingerprint_frozen_backbone(
    named_arrays: Mapping[str, Any],
    mtp_block_indices: Sequence[int] = (),
    max_tensors: int | None = None,
) -> dict[str, str]:
    """Compute SHA-256 digests over all frozen non-MTP backbone tensors (full audit by default).

    Pass `max_tensors=N` only when an explicit strided sample is desired for huge checkpoints.
    """
    non_mtp = sorted(k for k in named_arrays if not is_mtp_param_name(k, mtp_block_indices))
    if not non_mtp:
        return {}
    if max_tensors is not None and max_tensors > 0 and len(non_mtp) > max_tensors:
        step = max(1, len(non_mtp) // max_tensors)
        selected = non_mtp[::step][:max_tensors]
    else:
        selected = non_mtp
    return {key: hashlib.sha256(_tensor_raw_bytes(named_arrays[key])).hexdigest() for key in selected}


def verify_backbone_unchanged(
    pre_fingerprints: Mapping[str, str],
    post_fingerprints: Mapping[str, str],
) -> None:
    """Fail-closed tamper check ensuring 0.000% drift across all audited frozen backbone tensors."""
    if set(pre_fingerprints.keys()) != set(post_fingerprints.keys()):
        raise RuntimeError(
            "Backbone fingerprint key mismatch: frozen tensor set changed during MTP alignment."
        )
    for k, expected in pre_fingerprints.items():
        actual = post_fingerprints[k]
        if actual != expected:
            raise RuntimeError(
                f"Frozen backbone parameter {k!r} drifted during MTP alignment "
                f"({expected[:12]} != {actual[:12]}). Aborting save to protect lossless guarantee."
            )


def expected_tokens_per_step(mean_accept: float, draft_len: int = 4) -> float:
    """Expected accepted tokens per target forward pass: E[T] = (1 - a^(k+1)) / (1 - a)."""
    a = float(np.clip(mean_accept, 0.0, 1.0))
    if draft_len <= 0:
        return 1.0
    if a >= 1.0 - 1e-9:
        return float(draft_len + 1)
    return float((1.0 - (a ** (draft_len + 1))) / (1.0 - a))


def _stable_log_softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    return x - np.log(np.sum(np.exp(x), axis=axis, keepdims=True))


def _topk_renorm_logprobs(
    target_logits: np.ndarray,
    draft_logits: np.ndarray,
    top_k: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Renormalize target and draft log-probs onto target top-k support (memory-safe)."""
    t = np.asarray(target_logits, dtype=np.float64)
    d = np.asarray(draft_logits, dtype=np.float64)
    if t.shape != d.shape:
        raise ValueError(f"Logit shape mismatch: target {t.shape} vs draft {d.shape}")
    v = t.shape[-1]
    t2 = t.reshape(-1, v)
    d2 = d.reshape(-1, v)
    if 0 < top_k < v:
        idx = np.argpartition(t2, -top_k, axis=-1)[:, -top_k:]
        t2 = np.take_along_axis(t2, idx, axis=-1)
        d2 = np.take_along_axis(d2, idx, axis=-1)

    log_p = _stable_log_softmax_np(t2, axis=-1)
    log_q = _stable_log_softmax_np(d2, axis=-1)
    return np.exp(log_p), log_p, np.exp(log_q), log_q


def vsd_em_loss_numpy(
    target_logits: np.ndarray,
    draft_logits: np.ndarray,
    top_k: int = 128,
    kl_anchor_weight: float = 0.15,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Compute normalized Top-K VSD-EM objective (`arXiv:2602.05774`) + KL anchor and alpha_1.

    E-step computes the normalized accepted-token posterior:
        Z_t = sum_i min(p_i, q_i),   p_post(i) = min(p_i, q_i) / Z_t  (fallback p when Z_t <= eps)
    M-step minimizes `-sum_i p_post(i) log q_i + kl_anchor_weight * KL(p || q)`.
    The KL anchor prevents single-token collapse on trivial EM stationary points `q = delta_{x*}`.

    Returns:
        (total_loss, mean_acceptance_alpha1)
    """
    p, log_p, q, log_q = _topk_renorm_logprobs(target_logits, draft_logits, top_k=top_k)
    w = np.minimum(p, q)
    z = np.sum(w, axis=-1, keepdims=True)  # acceptance rate alpha_1 per position
    valid = z > eps
    p_post = np.where(valid, w / np.where(valid, z, 1.0), p)

    em_ce = -np.sum(np.where(p_post > 0.0, p_post * log_q, 0.0), axis=-1)
    fwd_kl = np.maximum(np.sum(np.where(p > 0.0, p * (log_p - log_q), 0.0), axis=-1), 0.0)
    total = em_ce + kl_anchor_weight * fwd_kl
    return float(np.mean(total)), float(np.mean(z))


def truncated_lp_two_draft_marginal(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    thresholds: Sequence[float] = (1.0, 1.15, 1.35, 1.6, 2.0, 3.0, 5.0, float("inf")),
) -> tuple[np.ndarray, float, float]:
    """Repaired sorting-free O(V) 2-draft Truncated-LP marginal (`arXiv:2410.18234v2` Eq. 60).

    Two independent draft tokens are drawn from `draft_probs` (q) and verified against
    `target_probs` (p). On the accepted-priority set `Omega_1 = {k : p_k >= tau * q_k}` and its
    complement `Omega_2` with `S_2 = sum_{i in Omega_2} q_i`:
      - k in Omega_1: q_I(k) = q_k * (1 + S_2)
      - k in Omega_2: q_I(k) = q_k * S_2
    Notice exact probability conservation: `(1 - S_2)(1 + S_2) + S_2^2 = 1`.
    The 2-draft acceptance rate verified by target `p` is `alpha_2 = sum_k min(p_k, q_I(k))`.
    Sweeping `tau` including `+inf` (`Omega_1 = empty => q_I = q`) provably guarantees
    `alpha_2 >= alpha_1` on every valid `(target_probs, draft_probs)`.

    Returns:
        (best_q_I, alpha_2, best_tau)
    """
    p = np.asarray(target_probs, dtype=np.float64)
    q = np.asarray(draft_probs, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"Shape mismatch: target {p.shape} vs draft {q.shape}")
    p = p / np.sum(p)
    q = q / np.sum(q)

    alpha1 = float(np.sum(np.minimum(p, q)))
    best_q_i = q.copy()
    best_alpha2 = alpha1
    best_tau = float("inf")

    ratio = np.divide(p, np.maximum(q, 1e-15))
    for tau in thresholds:
        if math.isinf(tau):
            q_i = q
            a2 = alpha1
        else:
            omega1 = ratio >= tau
            if not np.any(omega1) or np.all(omega1):
                continue
            s2 = float(np.sum(q[~omega1]))
            q_i = np.where(omega1, q * (1.0 + s2), q * s2)
            q_i_sum = float(np.sum(q_i))
            if not (abs(q_i_sum - 1.0) < 1e-6 and q_i_sum > 0.0):
                q_i = q_i / q_i_sum
            a2 = float(np.sum(np.minimum(p, q_i)))
        if a2 > best_alpha2 + 1e-12:
            best_alpha2 = a2
            best_q_i = q_i
            best_tau = float(tau)

    return best_q_i, best_alpha2, best_tau


@dataclass(frozen=True)
class MTPDriftAudit:
    num_positions: int
    alpha_1: float
    alpha_2: float
    forward_kl: float
    expected_tokens_k4: float
    expected_speedup_k4: float
    vsd_em_loss: float
    needs_alignment: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_positions": self.num_positions,
            "alpha_1": round(self.alpha_1, 5),
            "alpha_2": round(self.alpha_2, 5),
            "forward_kl": round(self.forward_kl, 5),
            "expected_tokens_k4": round(self.expected_tokens_k4, 4),
            "expected_speedup_k4": round(self.expected_speedup_k4, 4),
            "vsd_em_loss": round(self.vsd_em_loss, 5),
            "needs_alignment": self.needs_alignment,
        }


def audit_mtp_draft_drift(
    target_logits: np.ndarray,
    draft_logits: np.ndarray,
    draft_len: int = 4,
    top_k: int = 128,
    drift_threshold_alpha: float = 0.55,
) -> MTPDriftAudit:
    """Audit post-training speculative draft drift between target backbone and MTP head."""
    p, log_p, q, log_q = _topk_renorm_logprobs(target_logits, draft_logits, top_k=top_k)

    alpha1_vec = np.sum(np.minimum(p, q), axis=-1)
    kl_vec = np.maximum(np.sum(np.where(p > 0.0, p * (log_p - log_q), 0.0), axis=-1), 0.0)
    vsd_loss, mean_a1 = vsd_em_loss_numpy(target_logits, draft_logits, top_k=top_k)

    a2_list = [truncated_lp_two_draft_marginal(p[i], q[i])[1] for i in range(p.shape[0])]
    mean_a2 = float(np.mean(a2_list))
    exp_toks = expected_tokens_per_step(mean_a1, draft_len=draft_len)

    return MTPDriftAudit(
        num_positions=int(p.shape[0]),
        alpha_1=float(np.mean(alpha1_vec)),
        alpha_2=mean_a2,
        forward_kl=float(np.mean(kl_vec)),
        expected_tokens_k4=exp_toks,
        expected_speedup_k4=exp_toks,
        vsd_em_loss=vsd_loss,
        needs_alignment=(mean_a1 < drift_threshold_alpha),
    )


def run_vsd_em_step_torch(
    target_logits: Any,
    draft_logits: Any,
    top_k: int = 128,
    kl_anchor_weight: float = 0.15,
    eps: float = 1e-12,
) -> tuple[Any, float]:
    """PyTorch differentiable normalized Top-K VSD-EM + KL anchor step for frozen-backbone MTP."""
    import torch
    import torch.nn.functional as F

    v = target_logits.shape[-1]
    t = target_logits.detach().reshape(-1, v).float()
    d = draft_logits.reshape(-1, v).float()

    if 0 < top_k < v:
        _, idx = torch.topk(t, k=top_k, dim=-1)
        t = torch.gather(t, dim=-1, index=idx)
        d = torch.gather(d, dim=-1, index=idx)

    log_p = F.log_softmax(t, dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(d, dim=-1)
    q = log_q.exp()

    with torch.no_grad():
        w = torch.minimum(p, q)
        z = w.sum(dim=-1, keepdim=True)
        valid = z > eps
        p_post = torch.where(valid, w / z.clamp(min=eps), p)
        alpha1 = z.mean().item()

    # NaN-safe cross-entropy and forward KL (guards against 0 * -inf)
    em_terms = torch.where(p_post > 0.0, -p_post * log_q, torch.zeros_like(log_q))
    kl_terms = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(log_q))
    vsd_loss = em_terms.sum(dim=-1).mean()
    fwd_kl = kl_terms.sum(dim=-1).clamp(min=0.0).mean()
    total_loss = vsd_loss + kl_anchor_weight * fwd_kl
    return total_loss, float(alpha1)
