"""Engine 2 — KQuant-Refine: Bit-Exact llama.cpp Q2_K & Q3_K Scalar Grid Refiner.

Implements 100% bit-exact binary pack/dequant codecs matching upstream `llama.cpp`
(`ggml-common.h` / `ggml-quants.c`) for:
  - `block_q2_K` (84 bytes / 256 weights: 16x4-bit scales/mins + 64B 2-bit quants + fp16 d, dmin)
  - `block_q3_K` (110 bytes / 256 weights: 32B hmask + 64B low-2-bit quants + 12B 6-bit scales + fp16 d)

Provides two monotonic, strictly format-preserving refinement engines supporting BOTH
2D Dense `(out_dim, in_dim)` and 3D MoE `(n_experts, out_dim, in_dim)` tensors:
  1. Pure-NumPy blocked Hessian-aware alternating coordinate & scale refiner (exploits full
     calibration Hessian H = X^T X off-diagonals using BLAS block updates + scale polish).
  2. Optional PyTorch GPU/CPU row-chunked Gumbel-Softmax + FP16-STE refiner with multiplicative
     log-scale `d` parameterization, second-half hard STE, and best-hard packed checkpointing.

Explicit Scope Boundary:
  Targets scalar K-Quants (`Q2_K`, `Q3_K`) only. Non-uniform vector codebooks (`IQ2_S`, `IQ3_XXS`)
  are intentionally NOT subjected to scalar grid relaxation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

QK_K = 256
Q2_K_BLOCK_BYTES = 84
Q3_K_BLOCK_BYTES = 110
FP16_MAX_SAFE = 65504.0


@dataclass(frozen=True)
class Q2KRefinementResult:
    packed_bytes: bytes
    shape: tuple[int, ...]
    init_mse: float
    refined_mse: float
    mse_reduction_pct: float
    method: str


@dataclass(frozen=True)
class Q3KRefinementResult:
    packed_bytes: bytes
    shape: tuple[int, ...]
    init_mse: float
    refined_mse: float
    mse_reduction_pct: float
    method: str


def _validate_finite_weights(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float32)
    if not np.all(np.isfinite(w)):
        raise ValueError("Input weights contain NaN or Inf values.")
    return w


def _safe_fp16_scale(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, FP16_MAX_SAFE).astype("<f2")


# ===========================================================================
# Bit-Exact Q2_K Codec (84 bytes per 256 weights)
# ===========================================================================

def pack_q2_k_components(
    q: np.ndarray,
    ls: np.ndarray,
    lm: np.ndarray,
    d: np.ndarray,
    dmin: np.ndarray,
) -> bytes:
    """Pack Q2_K components into bit-exact llama.cpp `block_q2_K` bytes."""
    nb = q.shape[0]
    assert q.shape == (nb, 16, 16), f"Expected (nb, 16, 16), got {q.shape}"
    assert ls.shape == (nb, 16) and lm.shape == (nb, 16)

    q_u8 = np.clip(q, 0, 3).astype(np.uint8)
    ls_u8 = np.clip(ls, 0, 15).astype(np.uint8)
    lm_u8 = np.clip(lm, 0, 15).astype(np.uint8)
    scales = (ls_u8 | (lm_u8 << 4)).astype(np.uint8)

    qs = np.zeros((nb, 64), dtype=np.uint8)
    for h in range(2):
        base_sb = 8 * h
        base_q = 32 * h
        for j in range(4):
            shift = 2 * j
            qs[:, base_q : base_q + 16] |= q_u8[:, base_sb + 2 * j, :] << shift
            qs[:, base_q + 16 : base_q + 32] |= q_u8[:, base_sb + 2 * j + 1, :] << shift

    d_bytes = np.ascontiguousarray(_safe_fp16_scale(d)).view(np.uint8).reshape(nb, 2)
    dmin_bytes = np.ascontiguousarray(_safe_fp16_scale(dmin)).view(np.uint8).reshape(nb, 2)

    out = np.concatenate([scales, qs, d_bytes, dmin_bytes], axis=1)
    assert out.shape == (nb, Q2_K_BLOCK_BYTES)
    return out.tobytes()


def unpack_q2_k_components(
    raw: bytes | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack bit-exact `block_q2_K` bytes into (q, ls, lm, d, dmin)."""
    arr = (
        np.frombuffer(raw, dtype=np.uint8)
        if isinstance(raw, (bytes, bytearray, memoryview))
        else np.asarray(raw, dtype=np.uint8)
    )
    if arr.size % Q2_K_BLOCK_BYTES != 0:
        raise ValueError(f"Q2_K buffer length {arr.size} not divisible by {Q2_K_BLOCK_BYTES}")
    nb = arr.size // Q2_K_BLOCK_BYTES
    blocks = arr.reshape(nb, Q2_K_BLOCK_BYTES)

    scales = blocks[:, :16]
    qs = blocks[:, 16:80]
    d = np.ascontiguousarray(blocks[:, 80:82]).view("<f2").reshape(nb)
    dmin = np.ascontiguousarray(blocks[:, 82:84]).view("<f2").reshape(nb)

    ls = (scales & 0x0F).astype(np.uint8)
    lm = (scales >> 4).astype(np.uint8)

    q = np.empty((nb, 16, 16), dtype=np.uint8)
    for h in range(2):
        base_sb = 8 * h
        base_q = 32 * h
        for j in range(4):
            shift = 2 * j
            q[:, base_sb + 2 * j, :] = (qs[:, base_q : base_q + 16] >> shift) & 3
            q[:, base_sb + 2 * j + 1, :] = (qs[:, base_q + 16 : base_q + 32] >> shift) & 3

    return q, ls, lm, d, dmin


def dequantize_q2_k(raw: bytes | np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Bit-exact float32 dequantization of llama.cpp `block_q2_K`."""
    q, ls, lm, d, dmin = unpack_q2_k_components(raw)
    dl = d.astype(np.float32)[:, None, None] * ls.astype(np.float32)[:, :, None]
    ml = dmin.astype(np.float32)[:, None, None] * lm.astype(np.float32)[:, :, None]
    y = (dl * q.astype(np.float32) - ml).reshape(-1)
    return y.reshape(shape) if shape is not None else y


def quantize_q2_k(
    weights: np.ndarray,
    importance: np.ndarray | None = None,
) -> bytes:
    """Importance-weighted Q2_K quantization matching `block_q2_K` format (FP16-overflow safe)."""
    w = _validate_finite_weights(weights)
    if w.ndim == 0 or w.size % QK_K != 0 or w.shape[-1] % QK_K != 0:
        raise ValueError(f"Weight innermost dim must be divisible by {QK_K}, got shape {w.shape}")
    nb = w.size // QK_K
    wb = w.reshape(nb, 16, 16)

    if importance is not None:
        imp = _validate_finite_weights(importance)
        if imp.ndim == 1 and imp.shape[0] == w.shape[-1]:
            imp_full = np.broadcast_to(imp, w.shape).reshape(nb, 16, 16)
        else:
            imp_full = np.broadcast_to(imp, w.shape).reshape(nb, 16, 16)
        imp_full = np.maximum(imp_full, 1e-8)
    else:
        imp_full = np.ones_like(wb)

    w_min = wb.min(axis=2)
    w_max = wb.max(axis=2)
    mins = np.maximum(-w_min, 0.0)
    scales_f = np.maximum((w_max + mins) / 3.0, 0.0)

    max_sc = scales_f.max(axis=1)
    max_mn = mins.max(axis=1)

    d = _safe_fp16_scale(np.where(max_sc > 0.0, max_sc / 15.0, 0.0))
    dmin = _safe_fp16_scale(np.where(max_mn > 0.0, max_mn / 15.0, 0.0))
    d32 = d.astype(np.float32)[:, None]
    dmin32 = dmin.astype(np.float32)[:, None]

    ls_u8 = np.clip(
        np.where(d32 > 0.0, np.rint(scales_f / np.where(d32 > 0.0, d32, 1.0)), 0.0), 0, 15
    ).astype(np.uint8)
    lm_u8 = np.clip(
        np.where(dmin32 > 0.0, np.rint(mins / np.where(dmin32 > 0.0, dmin32, 1.0)), 0.0), 0, 15
    ).astype(np.uint8)

    dl = (d32 * ls_u8.astype(np.float32))[:, :, None]
    ml = (dmin32 * lm_u8.astype(np.float32))[:, :, None]
    q_u8 = np.clip(
        np.where(dl > 0.0, np.rint((wb + ml) / np.where(dl > 0.0, dl, 1.0)), 0.0), 0, 3
    ).astype(np.uint8)

    q_u8, ls_u8, lm_u8, d, dmin = _coordinate_refine_q2_k_arrays(
        wb, imp_full, q_u8, ls_u8, lm_u8, d, dmin, n_iters=1
    )
    return pack_q2_k_components(q_u8, ls_u8, lm_u8, d, dmin)


def _coordinate_refine_q2_k_arrays(
    wb: np.ndarray,
    imp: np.ndarray,
    q: np.ndarray,
    ls: np.ndarray,
    lm: np.ndarray,
    d: np.ndarray,
    dmin: np.ndarray,
    n_iters: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = q.copy()
    ls = ls.copy()
    lm = lm.copy()
    d = _safe_fp16_scale(d.astype(np.float32))
    dmin = _safe_fp16_scale(dmin.astype(np.float32))

    sum_imp = imp.sum(axis=2)
    sum_imp_w = (imp * wb).sum(axis=2)

    for _ in range(n_iters):
        d32 = d.astype(np.float32)
        dmin32 = dmin.astype(np.float32)
        dl = (d32[:, None] * ls.astype(np.float32))[:, :, None]
        ml = (dmin32[:, None] * lm.astype(np.float32))[:, :, None]

        q = np.clip(
            np.where(dl > 1e-12, np.rint((wb + ml) / np.where(dl > 1e-12, dl, 1.0)), 0.0), 0, 3
        ).astype(np.uint8)

        qf = q.astype(np.float32)
        sum_q = (imp * qf).sum(axis=2)
        sum_q2 = (imp * qf * qf).sum(axis=2)
        sum_qw = (imp * qf * wb).sum(axis=2)

        det = sum_q2 * sum_imp - sum_q * sum_q
        valid = det > 1e-10
        safe_det = np.where(valid, det, 1.0)
        dl_star = np.maximum(
            np.where(valid, (sum_imp * sum_qw - sum_q * sum_imp_w) / safe_det, dl[:, :, 0]), 0.0
        )
        ml_star = np.maximum(
            np.where(valid, (sum_q * sum_qw - sum_q2 * sum_imp_w) / safe_det, ml[:, :, 0]), 0.0
        )

        cand_d = _safe_fp16_scale(np.where(dl_star.max(axis=1) > 0.0, dl_star.max(axis=1) / 15.0, 0.0))
        cand_dmin = _safe_fp16_scale(np.where(ml_star.max(axis=1) > 0.0, ml_star.max(axis=1) / 15.0, 0.0))

        cd32 = cand_d.astype(np.float32)[:, None]
        cdm32 = cand_dmin.astype(np.float32)[:, None]
        cand_ls = np.clip(
            np.where(cd32 > 1e-12, np.rint(dl_star / np.where(cd32 > 1e-12, cd32, 1.0)), 0.0), 0, 15
        ).astype(np.uint8)
        cand_lm = np.clip(
            np.where(cdm32 > 1e-12, np.rint(ml_star / np.where(cdm32 > 1e-12, cdm32, 1.0)), 0.0),
            0,
            15,
        ).astype(np.uint8)

        old_y = dl * qf - ml
        new_dl = (cd32 * cand_ls.astype(np.float32))[:, :, None]
        new_ml = (cdm32 * cand_lm.astype(np.float32))[:, :, None]
        cand_q = np.clip(
            np.where(new_dl > 1e-12, np.rint((wb + new_ml) / np.where(new_dl > 1e-12, new_dl, 1.0)), 0.0),
            0,
            3,
        ).astype(np.uint8)
        new_y = new_dl * cand_q.astype(np.float32) - new_ml

        old_err = (imp * (wb - old_y) ** 2).sum(axis=(1, 2))
        new_err = (imp * (wb - new_y) ** 2).sum(axis=(1, 2))
        better = new_err < old_err
        d = np.where(better, cand_d, d)
        dmin = np.where(better, cand_dmin, dmin)
        ls = np.where(better[:, None], cand_ls, ls)
        lm = np.where(better[:, None], cand_lm, lm)
        q = np.where(better[:, None, None], cand_q, q)

    return q, ls, lm, d, dmin


# ===========================================================================
# Bit-Exact Q3_K Codec (110 bytes per 256 weights)
# ===========================================================================

def _pack_q3_k_scales(scales_6bit: np.ndarray) -> np.ndarray:
    s = np.clip(scales_6bit, 0, 63).astype(np.uint8)
    nb = s.shape[0]
    out = np.zeros((nb, 12), dtype=np.uint8)
    out[:, 0:4] = (s[:, 0:4] & 0x0F) | ((s[:, 8:12] & 0x0F) << 4)
    out[:, 4:8] = (s[:, 4:8] & 0x0F) | ((s[:, 12:16] & 0x0F) << 4)
    out[:, 8:12] = (
        ((s[:, 0:4] >> 4) & 0x03)
        | (((s[:, 4:8] >> 4) & 0x03) << 2)
        | (((s[:, 8:12] >> 4) & 0x03) << 4)
        | (((s[:, 12:16] >> 4) & 0x03) << 6)
    )
    return out


def _unpack_q3_k_scales(scale_bytes: np.ndarray) -> np.ndarray:
    b0 = scale_bytes[:, 0:4]
    b1 = scale_bytes[:, 4:8]
    b2 = scale_bytes[:, 8:12]
    s = np.empty((scale_bytes.shape[0], 16), dtype=np.uint8)
    s[:, 0:4] = (b0 & 0x0F) | (((b2 >> 0) & 0x03) << 4)
    s[:, 4:8] = (b1 & 0x0F) | (((b2 >> 2) & 0x03) << 4)
    s[:, 8:12] = ((b0 >> 4) & 0x0F) | (((b2 >> 4) & 0x03) << 4)
    s[:, 12:16] = ((b1 >> 4) & 0x0F) | (((b2 >> 6) & 0x03) << 4)
    return s


def pack_q3_k_components(
    q_signed: np.ndarray,
    scales_6bit: np.ndarray,
    d: np.ndarray,
) -> bytes:
    """Pack Q3_K components into bit-exact llama.cpp `block_q3_K` bytes (110 B/block)."""
    nb = q_signed.shape[0]
    assert q_signed.shape == (nb, 16, 16)
    assert scales_6bit.shape == (nb, 16)

    q_u = (np.clip(q_signed, -4, 3).astype(np.int16) + 4).astype(np.uint8)
    low2 = q_u & 3
    high1 = (q_u >> 2) & 1

    hmask = np.zeros((nb, 32), dtype=np.uint8)
    qs = np.zeros((nb, 64), dtype=np.uint8)
    for h in range(2):
        base_sb = 8 * h
        base_q = 32 * h
        for j in range(4):
            shift = 2 * j
            bit = 4 * h + j
            qs[:, base_q : base_q + 16] |= low2[:, base_sb + 2 * j, :] << shift
            qs[:, base_q + 16 : base_q + 32] |= low2[:, base_sb + 2 * j + 1, :] << shift
            hmask[:, 0:16] |= high1[:, base_sb + 2 * j, :] << bit
            hmask[:, 16:32] |= high1[:, base_sb + 2 * j + 1, :] << bit

    sc_bytes = _pack_q3_k_scales(scales_6bit)
    d_bytes = np.ascontiguousarray(np.clip(d, -FP16_MAX_SAFE, FP16_MAX_SAFE).astype("<f2")).view(
        np.uint8
    ).reshape(nb, 2)

    out = np.concatenate([hmask, qs, sc_bytes, d_bytes], axis=1)
    assert out.shape == (nb, Q3_K_BLOCK_BYTES)
    return out.tobytes()


def unpack_q3_k_components(
    raw: bytes | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = (
        np.frombuffer(raw, dtype=np.uint8)
        if isinstance(raw, (bytes, bytearray, memoryview))
        else np.asarray(raw, dtype=np.uint8)
    )
    if arr.size % Q3_K_BLOCK_BYTES != 0:
        raise ValueError(f"Q3_K buffer length {arr.size} not divisible by {Q3_K_BLOCK_BYTES}")
    nb = arr.size // Q3_K_BLOCK_BYTES
    blocks = arr.reshape(nb, Q3_K_BLOCK_BYTES)

    hmask = blocks[:, 0:32]
    qs = blocks[:, 32:96]
    sc_bytes = blocks[:, 96:108]
    d = np.ascontiguousarray(blocks[:, 108:110]).view("<f2").reshape(nb)

    scales_6bit = _unpack_q3_k_scales(sc_bytes)
    q_signed = np.empty((nb, 16, 16), dtype=np.int8)
    for h in range(2):
        base_sb = 8 * h
        base_q = 32 * h
        for j in range(4):
            shift = 2 * j
            bit = 4 * h + j
            low_a = ((qs[:, base_q : base_q + 16] >> shift) & 3).astype(np.int8)
            low_b = ((qs[:, base_q + 16 : base_q + 32] >> shift) & 3).astype(np.int8)
            hi_a = ((hmask[:, 0:16] >> bit) & 1).astype(np.int8)
            hi_b = ((hmask[:, 16:32] >> bit) & 1).astype(np.int8)
            q_signed[:, base_sb + 2 * j, :] = low_a - np.where(hi_a != 0, 0, 4).astype(np.int8)
            q_signed[:, base_sb + 2 * j + 1, :] = low_b - np.where(hi_b != 0, 0, 4).astype(np.int8)

    return q_signed, scales_6bit, d


def dequantize_q3_k(raw: bytes | np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    q_signed, scales_6bit, d = unpack_q3_k_components(raw)
    dl = (
        d.astype(np.float32)[:, None, None]
        * (scales_6bit.astype(np.int16) - 32).astype(np.float32)[:, :, None]
    )
    y = (dl * q_signed.astype(np.float32)).reshape(-1)
    return y.reshape(shape) if shape is not None else y


def quantize_q3_k(
    weights: np.ndarray,
    importance: np.ndarray | None = None,
) -> bytes:
    """Importance-weighted Q3_K quantization matching `block_q3_K` format (FP16-overflow safe)."""
    w = _validate_finite_weights(weights)
    if w.ndim == 0 or w.size % QK_K != 0 or w.shape[-1] % QK_K != 0:
        raise ValueError(f"Weight innermost dim must be divisible by {QK_K}, got shape {w.shape}")
    nb = w.size // QK_K
    wb = w.reshape(nb, 16, 16)

    if importance is not None:
        imp = _validate_finite_weights(importance)
        if imp.ndim == 1 and imp.shape[0] == w.shape[-1]:
            imp_full = np.broadcast_to(imp, w.shape).reshape(nb, 16, 16)
        else:
            imp_full = np.broadcast_to(imp, w.shape).reshape(nb, 16, 16)
        imp_full = np.maximum(imp_full, 1e-8)
    else:
        imp_full = np.ones_like(wb)

    sb_max = np.abs(wb).max(axis=2)
    scales_f = sb_max / 3.5
    max_s = scales_f.max(axis=1)
    d = _safe_fp16_scale(np.where(max_s > 0.0, max_s / 31.0, 0.0))
    d32 = d.astype(np.float32)[:, None]

    sc_signed = np.clip(
        np.where(d32 > 1e-12, np.rint(scales_f / np.where(d32 > 1e-12, d32, 1.0)), 0.0),
        -32,
        31,
    ).astype(np.int16)
    scales_6bit = (sc_signed + 32).astype(np.uint8)

    dl = (d32 * sc_signed.astype(np.float32))[:, :, None]
    q_signed = np.clip(
        np.where(np.abs(dl) > 1e-12, np.rint(wb / np.where(np.abs(dl) > 1e-12, dl, 1.0)), 0.0),
        -4,
        3,
    ).astype(np.int8)

    q_signed, scales_6bit, d = _coordinate_refine_q3_k_arrays(
        wb, imp_full, q_signed, scales_6bit, d, n_iters=1
    )
    return pack_q3_k_components(q_signed, scales_6bit, d)


def _coordinate_refine_q3_k_arrays(
    wb: np.ndarray,
    imp: np.ndarray,
    q_signed: np.ndarray,
    scales_6bit: np.ndarray,
    d: np.ndarray,
    n_iters: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_signed = q_signed.copy()
    scales_6bit = scales_6bit.copy()
    d = _safe_fp16_scale(np.abs(d.astype(np.float32)))

    for _ in range(n_iters):
        d32 = d.astype(np.float32)
        sc_signed = (scales_6bit.astype(np.int16) - 32).astype(np.float32)
        dl = (d32[:, None] * sc_signed)[:, :, None]

        q_signed = np.clip(
            np.where(np.abs(dl) > 1e-12, np.rint(wb / np.where(np.abs(dl) > 1e-12, dl, 1.0)), 0.0),
            -4,
            3,
        ).astype(np.int8)

        qf = q_signed.astype(np.float32)
        num = (imp * qf * wb).sum(axis=2)
        den = (imp * qf * qf).sum(axis=2)
        dl_star = np.where(den > 1e-10, num / np.where(den > 1e-10, den, 1.0), dl[:, :, 0])

        max_abs_dl = np.abs(dl_star).max(axis=1)
        cand_d = _safe_fp16_scale(np.where(max_abs_dl > 0.0, max_abs_dl / 31.0, 0.0))
        cd32 = cand_d.astype(np.float32)[:, None]
        cand_sc_signed = np.clip(
            np.where(cd32 > 1e-12, np.rint(dl_star / np.where(cd32 > 1e-12, cd32, 1.0)), 0.0),
            -32,
            31,
        ).astype(np.int16)
        cand_scales = (cand_sc_signed + 32).astype(np.uint8)

        new_dl = (cd32 * cand_sc_signed.astype(np.float32))[:, :, None]
        cand_q = np.clip(
            np.where(np.abs(new_dl) > 1e-12, np.rint(wb / np.where(np.abs(new_dl) > 1e-12, new_dl, 1.0)), 0.0),
            -4,
            3,
        ).astype(np.int8)

        old_err = (imp * (wb - dl * qf) ** 2).sum(axis=(1, 2))
        new_err = (imp * (wb - new_dl * cand_q.astype(np.float32)) ** 2).sum(axis=(1, 2))
        better = new_err < old_err
        d = np.where(better, cand_d, d)
        scales_6bit = np.where(better[:, None], cand_scales, scales_6bit)
        q_signed = np.where(better[:, None, None], cand_q, q_signed)

    return q_signed, scales_6bit, d


# ===========================================================================
# Blocked Hessian-Coupled Output Reconstruction Refinement (O(1) Loss via tr(E H E^T))
# ===========================================================================

def _trace_ehe(err: np.ndarray, h_mat: np.ndarray) -> float:
    """Compute exact output MSE = (1 / out_dim) * tr(E H E^T) without re-multiplying X."""
    eh = err @ h_mat
    return float(np.sum(eh * err) / max(err.shape[0], 1))


def _hessian_coordinate_refine_q2_k(
    w_orig: np.ndarray,
    init_bytes: bytes,
    h_mat: np.ndarray,
    n_sweeps: int = 3,
    damp_ratio: float = 0.05,
    polish_scales: bool = False,
    diag_shrink: float = 0.25,
    max_q_step: int | None = 1,
) -> bytes:
    """Blocked Hessian-coupled coordinate & scale refinement inside exact `block_q2_K`.

    Applies scale-invariant Ledoit-Wolf diagonal shrinkage (`(1 - s) H + s diag(H)`) plus
    Tikhonov ridge damping and an optional AdaRound/BRECQ trust-region bound (`|q - q_init| <= max_q_step`)
    so outlier channels generalize cleanly out-of-domain without L2 weight blowup.
    """
    w = np.asarray(w_orig, dtype=np.float32)
    out_dim, in_dim = w.shape
    h_raw_diag = np.diag(h_mat).astype(np.float32, copy=True)
    h_reg = np.asarray(h_mat, dtype=np.float32).copy()
    if diag_shrink > 0.0:
        s = float(np.clip(diag_shrink, 0.0, 1.0))
        h_reg *= 1.0 - s
        h_reg[np.diag_indices(in_dim)] = h_raw_diag
    damp = max(1e-6, float(np.mean(h_raw_diag)) * float(damp_ratio))
    h_mat = h_reg + np.eye(in_dim, dtype=np.float32) * damp
    h_diag = np.maximum(np.diag(h_mat), 1e-8)

    q, ls, lm, d, dmin = unpack_q2_k_components(init_bytes)
    blocks_per_row = in_dim // QK_K
    q = q.reshape(out_dim, blocks_per_row, 16, 16).copy()
    q_init = q.copy()
    ls = ls.reshape(out_dim, blocks_per_row, 16).copy()
    lm = lm.reshape(out_dim, blocks_per_row, 16).copy()
    d = d.reshape(out_dim, blocks_per_row).copy()
    dmin = dmin.reshape(out_dim, blocks_per_row).copy()
    if max_q_step is not None and max_q_step >= 0:
        q_lo = np.maximum(0, q_init.astype(np.int16) - int(max_q_step)).astype(np.uint8)
        q_hi = np.minimum(3, q_init.astype(np.int16) + int(max_q_step)).astype(np.uint8)
    else:
        q_lo = None
        q_hi = None

    w_q = dequantize_q2_k(init_bytes, w.shape)
    eh = (w_q - w) @ h_mat

    for _ in range(n_sweeps):
        # Blocked 16-column sub-block updates: inner 16x16 coupling + BLAS gemm flush per sub-block
        for b in range(blocks_per_row):
            dl_b = d[:, b].astype(np.float32)[:, None] * ls[:, b, :].astype(np.float32)
            ml_b = dmin[:, b].astype(np.float32)[:, None] * lm[:, b, :].astype(np.float32)
            for sb in range(16):
                dl_sb = dl_b[:, sb]
                ml_sb = ml_b[:, sb]
                active = dl_sb > 1e-12
                if not np.any(active):
                    continue
                j0 = b * QK_K + sb * 16
                j1 = j0 + 16
                h_sub = h_mat[j0:j1, j0:j1]
                eh_sub = eh[:, j0:j1].copy()
                delta_sb = np.zeros((out_dim, 16), dtype=np.float32)

                for l in range(16):
                    j = j0 + l
                    w_target = w_q[:, j] - eh_sub[:, l] / h_diag[j]
                    new_q = np.clip(
                        np.where(active, np.rint((w_target + ml_sb) / np.where(active, dl_sb, 1.0)), q[:, b, sb, l]),
                        0,
                        3,
                    ).astype(np.uint8)
                    if q_lo is not None and q_hi is not None:
                        new_q = np.clip(new_q, q_lo[:, b, sb, l], q_hi[:, b, sb, l])
                    changed = new_q != q[:, b, sb, l]
                    if np.any(changed):
                        new_val = dl_sb * new_q.astype(np.float32) - ml_sb
                        delta = np.where(changed, new_val - w_q[:, j], 0.0)
                        q[:, b, sb, l] = np.where(changed, new_q, q[:, b, sb, l])
                        w_q[:, j] += delta
                        delta_sb[:, l] = delta
                        eh_sub += np.outer(delta, h_sub[l])

                if np.any(delta_sb != 0.0):
                    # Single BLAS gemm flush for the 16-column sub-block
                    eh += delta_sb @ h_mat[j0:j1, :]

        if polish_scales:
            # Anchored scale/super-scale polish against true BF16 weights w (never unanchored w_eff),
            # accepted iff BOTH exact tr(E H E^T) improves and L2 weight error stays bounded.
            imp_row = np.broadcast_to(h_diag[None, :], (out_dim, in_dim)).reshape(-1, 16, 16)
            q_f, ls_f, lm_f, d_f, dm_f = _coordinate_refine_q2_k_arrays(
                w.reshape(-1, 16, 16),
                imp_row,
                q.reshape(-1, 16, 16),
                ls.reshape(-1, 16),
                lm.reshape(-1, 16),
                d.reshape(-1),
                dmin.reshape(-1),
                n_iters=1,
            )
            cand_bytes = pack_q2_k_components(q_f, ls_f, lm_f, d_f, dm_f)
            cand_wq = dequantize_q2_k(cand_bytes, w.shape)
            old_l2 = float(np.mean((w_q - w) ** 2))
            new_l2 = float(np.mean((cand_wq - w) ** 2))
            if _trace_ehe(cand_wq - w, h_mat) < _trace_ehe(w_q - w, h_mat) and new_l2 <= old_l2 * 1.02:
                q = q_f.reshape(out_dim, blocks_per_row, 16, 16)
                ls = ls_f.reshape(out_dim, blocks_per_row, 16)
                lm = lm_f.reshape(out_dim, blocks_per_row, 16)
                d = d_f.reshape(out_dim, blocks_per_row)
                dmin = dm_f.reshape(out_dim, blocks_per_row)
                w_q = cand_wq
                eh = (w_q - w) @ h_mat

    return pack_q2_k_components(
        q.reshape(-1, 16, 16),
        ls.reshape(-1, 16),
        lm.reshape(-1, 16),
        d.reshape(-1),
        dmin.reshape(-1),
    )


def _hessian_coordinate_refine_q3_k(
    w_orig: np.ndarray,
    init_bytes: bytes,
    h_mat: np.ndarray,
    n_sweeps: int = 3,
    damp_ratio: float = 0.05,
    polish_scales: bool = False,
    diag_shrink: float = 0.25,
    max_q_step: int | None = 1,
) -> bytes:
    """Blocked Hessian-coupled coordinate & scale refinement inside exact `block_q3_K`."""
    w = np.asarray(w_orig, dtype=np.float32)
    out_dim, in_dim = w.shape
    h_raw_diag = np.diag(h_mat).astype(np.float32, copy=True)
    h_reg = np.asarray(h_mat, dtype=np.float32).copy()
    if diag_shrink > 0.0:
        s = float(np.clip(diag_shrink, 0.0, 1.0))
        h_reg *= 1.0 - s
        h_reg[np.diag_indices(in_dim)] = h_raw_diag
    damp = max(1e-6, float(np.mean(h_raw_diag)) * float(damp_ratio))
    h_mat = h_reg + np.eye(in_dim, dtype=np.float32) * damp
    h_diag = np.maximum(np.diag(h_mat), 1e-8)

    q, sc6, d = unpack_q3_k_components(init_bytes)
    blocks_per_row = in_dim // QK_K
    q = q.reshape(out_dim, blocks_per_row, 16, 16).copy()
    q_init = q.copy()
    sc6 = sc6.reshape(out_dim, blocks_per_row, 16).copy()
    d = d.reshape(out_dim, blocks_per_row).copy()
    if max_q_step is not None and max_q_step >= 0:
        q_lo = np.maximum(-4, q_init.astype(np.int16) - int(max_q_step)).astype(np.int8)
        q_hi = np.minimum(3, q_init.astype(np.int16) + int(max_q_step)).astype(np.int8)
    else:
        q_lo = None
        q_hi = None

    w_q = dequantize_q3_k(init_bytes, w.shape)
    eh = (w_q - w) @ h_mat

    for _ in range(n_sweeps):
        for b in range(blocks_per_row):
            dl_b = d[:, b].astype(np.float32)[:, None] * (sc6[:, b, :].astype(np.int16) - 32).astype(
                np.float32
            )
            for sb in range(16):
                dl_sb = dl_b[:, sb]
                active = np.abs(dl_sb) > 1e-12
                if not np.any(active):
                    continue
                j0 = b * QK_K + sb * 16
                j1 = j0 + 16
                h_sub = h_mat[j0:j1, j0:j1]
                eh_sub = eh[:, j0:j1].copy()
                delta_sb = np.zeros((out_dim, 16), dtype=np.float32)

                for l in range(16):
                    j = j0 + l
                    w_target = w_q[:, j] - eh_sub[:, l] / h_diag[j]
                    new_q = np.clip(
                        np.where(active, np.rint(w_target / np.where(active, dl_sb, 1.0)), q[:, b, sb, l]),
                        -4,
                        3,
                    ).astype(np.int8)
                    if q_lo is not None and q_hi is not None:
                        new_q = np.clip(new_q, q_lo[:, b, sb, l], q_hi[:, b, sb, l])
                    changed = new_q != q[:, b, sb, l]
                    if np.any(changed):
                        new_val = dl_sb * new_q.astype(np.float32)
                        delta = np.where(changed, new_val - w_q[:, j], 0.0)
                        q[:, b, sb, l] = np.where(changed, new_q, q[:, b, sb, l])
                        w_q[:, j] += delta
                        delta_sb[:, l] = delta
                        eh_sub += np.outer(delta, h_sub[l])

                if np.any(delta_sb != 0.0):
                    eh += delta_sb @ h_mat[j0:j1, :]

        if polish_scales:
            # Anchored scale & super-scale polish against true BF16 weights w
            imp_row = np.broadcast_to(h_diag[None, :], (out_dim, in_dim)).reshape(-1, 16, 16)
            q_f, sc_f, d_f = _coordinate_refine_q3_k_arrays(
                w.reshape(-1, 16, 16),
                imp_row,
                q.reshape(-1, 16, 16),
                sc6.reshape(-1, 16),
                d.reshape(-1),
                n_iters=1,
            )
            cand_bytes = pack_q3_k_components(q_f, sc_f, d_f)
            cand_wq = dequantize_q3_k(cand_bytes, w.shape)
            old_l2 = float(np.mean((w_q - w) ** 2))
            new_l2 = float(np.mean((cand_wq - w) ** 2))
            if _trace_ehe(cand_wq - w, h_mat) < _trace_ehe(w_q - w, h_mat) and new_l2 <= old_l2 * 1.02:
                q = q_f.reshape(out_dim, blocks_per_row, 16, 16)
                sc6 = sc_f.reshape(out_dim, blocks_per_row, 16)
                d = d_f.reshape(out_dim, blocks_per_row)
                w_q = cand_wq
                eh = (w_q - w) @ h_mat

    return pack_q3_k_components(q.reshape(-1, 16, 16), sc6.reshape(-1, 16), d.reshape(-1))


def refine_q2_k_tensor(
    weights: np.ndarray,
    activations: np.ndarray | None = None,
    init_bytes: bytes | None = None,
    n_sweeps: int = 3,
    use_torch_gumbel: bool = False,
    use_torch_hessian: bool = False,
    gumbel_steps: int = 120,
    lr: float = 5e-2,
    row_chunk: int = 512,
    hessian: np.ndarray | None = None,
    damp_ratio: float = 0.05,
    polish_scales: bool = False,
    diag_shrink: float = 0.25,
    max_q_step: int | None = 1,
) -> Q2KRefinementResult:
    """Refine a 2D Dense `(out, in)` or 3D MoE `(experts, out, in)` tensor into bit-exact `block_q2_K`."""
    w = _validate_finite_weights(weights)
    if w.ndim not in (2, 3) or w.shape[-1] % QK_K != 0:
        raise ValueError(f"Expected 2D or 3D weight with in_dim % {QK_K} == 0, got shape {w.shape}")

    orig_shape = tuple(w.shape)
    w2d = w.reshape(-1, w.shape[-1])
    in_dim = w2d.shape[1]

    if hessian is not None:
        h_mat = _validate_finite_weights(hessian)
        if h_mat.shape != (in_dim, in_dim):
            raise ValueError(f"Expected Hessian ({in_dim}, {in_dim}), got {h_mat.shape}")
        x = None
        imp = np.maximum(np.diag(h_mat), 1e-8)
    elif activations is not None:
        x = _validate_finite_weights(activations)
        if x.ndim != 2 or x.shape[1] != in_dim:
            raise ValueError(f"Expected 2D activations (N, {in_dim}), got {x.shape}")
        h_mat = (x.T @ x) / float(max(x.shape[0], 1))
        imp = np.maximum(np.diag(h_mat), 1e-8)
    else:
        x = None
        h_mat = None
        imp = None

    base_bytes = init_bytes if init_bytes is not None else quantize_q2_k(w2d, importance=imp)
    base_wq = dequantize_q2_k(base_bytes, w2d.shape)

    def _eval_mse(wq: np.ndarray) -> float:
        if h_mat is not None:
            return _trace_ehe(wq - w2d, h_mat)
        return float(np.mean((w2d - wq) ** 2))

    init_mse = _eval_mse(base_wq)

    if use_torch_gumbel and x is not None:
        cand_bytes = _refine_q2_k_gumbel_torch(
            w2d, base_bytes, x, steps=gumbel_steps, lr=lr, row_chunk=row_chunk
        )
        method = "gumbel_softmax_ste_q2_k"
    elif use_torch_hessian and h_mat is not None:
        cand_bytes = _hessian_coordinate_refine_q2_k_torch(
            w2d,
            base_bytes,
            h_mat,
            n_sweeps=n_sweeps,
            damp_ratio=damp_ratio,
            polish_scales=polish_scales,
            diag_shrink=diag_shrink,
            max_q_step=max_q_step,
        )
        method = "torch_hessian_coord_q2_k"
    elif h_mat is not None:
        cand_bytes = _hessian_coordinate_refine_q2_k(
            w2d,
            base_bytes,
            h_mat,
            n_sweeps=n_sweeps,
            damp_ratio=damp_ratio,
            polish_scales=polish_scales,
            diag_shrink=diag_shrink,
            max_q_step=max_q_step,
        )
        method = "hessian_coord_q2_k"
    else:
        q, ls, lm, d, dmin = unpack_q2_k_components(base_bytes)
        q, ls, lm, d, dmin = _coordinate_refine_q2_k_arrays(
            w2d.reshape(-1, 16, 16),
            np.ones((w2d.size // QK_K, 16, 16), dtype=np.float32),
            q,
            ls,
            lm,
            d,
            dmin,
            n_iters=max(n_sweeps, 2),
        )
        cand_bytes = pack_q2_k_components(q, ls, lm, d, dmin)
        method = "weight_coord_q2_k"

    cand_wq = dequantize_q2_k(cand_bytes, w2d.shape)
    cand_mse = _eval_mse(cand_wq)

    if cand_mse > init_mse:
        cand_bytes = base_bytes
        cand_mse = init_mse

    red_pct = ((init_mse - cand_mse) / init_mse * 100.0) if init_mse > 1e-18 else 0.0
    return Q2KRefinementResult(
        packed_bytes=cand_bytes,
        shape=orig_shape,
        init_mse=init_mse,
        refined_mse=cand_mse,
        mse_reduction_pct=red_pct,
        method=method,
    )


def refine_q3_k_tensor(
    weights: np.ndarray,
    activations: np.ndarray | None = None,
    init_bytes: bytes | None = None,
    n_sweeps: int = 3,
    use_torch_gumbel: bool = False,
    use_torch_hessian: bool = False,
    gumbel_steps: int = 120,
    lr: float = 5e-2,
    row_chunk: int = 512,
    hessian: np.ndarray | None = None,
    damp_ratio: float = 0.05,
    polish_scales: bool = False,
    diag_shrink: float = 0.25,
    max_q_step: int | None = 1,
) -> Q3KRefinementResult:
    """Refine a 2D Dense `(out, in)` or 3D MoE `(experts, out, in)` tensor into bit-exact `block_q3_K`."""
    w = _validate_finite_weights(weights)
    if w.ndim not in (2, 3) or w.shape[-1] % QK_K != 0:
        raise ValueError(f"Expected 2D or 3D weight with in_dim % {QK_K} == 0, got shape {w.shape}")

    orig_shape = tuple(w.shape)
    w2d = w.reshape(-1, w.shape[-1])
    in_dim = w2d.shape[1]

    if hessian is not None:
        h_mat = _validate_finite_weights(hessian)
        if h_mat.shape != (in_dim, in_dim):
            raise ValueError(f"Expected Hessian ({in_dim}, {in_dim}), got {h_mat.shape}")
        x = None
        imp = np.maximum(np.diag(h_mat), 1e-8)
    elif activations is not None:
        x = _validate_finite_weights(activations)
        if x.ndim != 2 or x.shape[1] != in_dim:
            raise ValueError(f"Expected 2D activations (N, {in_dim}), got {x.shape}")
        h_mat = (x.T @ x) / float(max(x.shape[0], 1))
        imp = np.maximum(np.diag(h_mat), 1e-8)
    else:
        x = None
        h_mat = None
        imp = None

    base_bytes = init_bytes if init_bytes is not None else quantize_q3_k(w2d, importance=imp)
    base_wq = dequantize_q3_k(base_bytes, w2d.shape)

    def _eval_mse(wq: np.ndarray) -> float:
        if h_mat is not None:
            return _trace_ehe(wq - w2d, h_mat)
        return float(np.mean((w2d - wq) ** 2))

    init_mse = _eval_mse(base_wq)

    if use_torch_gumbel and x is not None:
        cand_bytes = _refine_q3_k_gumbel_torch(
            w2d, base_bytes, x, steps=gumbel_steps, lr=lr, row_chunk=row_chunk
        )
        method = "gumbel_softmax_ste_q3_k"
    elif use_torch_hessian and h_mat is not None:
        cand_bytes = _hessian_coordinate_refine_q3_k_torch(
            w2d,
            base_bytes,
            h_mat,
            n_sweeps=n_sweeps,
            damp_ratio=damp_ratio,
            polish_scales=polish_scales,
            diag_shrink=diag_shrink,
            max_q_step=max_q_step,
        )
        method = "torch_hessian_coord_q3_k"
    elif h_mat is not None:
        cand_bytes = _hessian_coordinate_refine_q3_k(
            w2d,
            base_bytes,
            h_mat,
            n_sweeps=n_sweeps,
            damp_ratio=damp_ratio,
            polish_scales=polish_scales,
            diag_shrink=diag_shrink,
            max_q_step=max_q_step,
        )
        method = "hessian_coord_q3_k"
    else:
        q, sc6, d = unpack_q3_k_components(base_bytes)
        q, sc6, d = _coordinate_refine_q3_k_arrays(
            w2d.reshape(-1, 16, 16),
            np.ones((w2d.size // QK_K, 16, 16), dtype=np.float32),
            q,
            sc6,
            d,
            n_iters=max(n_sweeps, 2),
        )
        cand_bytes = pack_q3_k_components(q, sc6, d)
        method = "weight_coord_q3_k"

    cand_wq = dequantize_q3_k(cand_bytes, w2d.shape)
    cand_mse = _eval_mse(cand_wq)

    if cand_mse > init_mse:
        cand_bytes = base_bytes
        cand_mse = init_mse

    red_pct = ((init_mse - cand_mse) / init_mse * 100.0) if init_mse > 1e-18 else 0.0
    return Q3KRefinementResult(
        packed_bytes=cand_bytes,
        shape=orig_shape,
        init_mse=init_mse,
        refined_mse=cand_mse,
        mse_reduction_pct=red_pct,
        method=method,
    )


# ===========================================================================
# Row-Chunked PyTorch Gumbel-Softmax + FP16-STE + Best-Hard Checkpointing
# ===========================================================================

def _refine_q2_k_gumbel_torch(
    w_orig: np.ndarray,
    init_bytes: bytes,
    activations: np.ndarray,
    steps: int = 120,
    lr: float = 5e-2,
    row_chunk: int = 512,
) -> bytes:
    """Row-chunked PyTorch Gumbel-Softmax + FP16-STE refiner (bounded VRAM, multiplicative log-scale)."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dim, in_dim = w_orig.shape
    blocks_per_row = in_dim // QK_K
    row_bytes = blocks_per_row * Q2_K_BLOCK_BYTES

    x_t = torch.from_numpy(activations).to(device=device, dtype=torch.float32)
    grid = torch.tensor([0.0, 1.0, 2.0, 3.0], device=device, dtype=torch.float32)

    def _ste_round(t: Any, lo: float, hi: float) -> Any:
        c = t.clamp(lo, hi)
        return c + (c.round() - c).detach()

    def _ste_fp16(t: Any) -> Any:
        c = t.clamp(0.0, FP16_MAX_SAFE)
        return c + (c.half().float() - c).detach()

    out_chunks: list[bytes] = []
    for r0 in range(0, out_dim, max(row_chunk, 1)):
        r1 = min(out_dim, r0 + max(row_chunk, 1))
        chunk_w = w_orig[r0:r1]
        chunk_init = init_bytes[r0 * row_bytes : r1 * row_bytes]
        q_i, ls_i, lm_i, d_i, dm_i = unpack_q2_k_components(chunk_init)
        nb = q_i.shape[0]

        w_t = torch.from_numpy(chunk_w).to(device=device, dtype=torch.float32)
        y_ref = x_t @ w_t.T

        logits = torch.full((nb, 16, 16, 4), -2.5, device=device, dtype=torch.float32)
        logits.scatter_(-1, torch.from_numpy(q_i.astype(np.int64)).to(device).unsqueeze(-1), 2.5)
        logits.requires_grad_(True)

        ls_p = torch.from_numpy(ls_i.astype(np.float32)).to(device).requires_grad_(True)
        lm_p = torch.from_numpy(lm_i.astype(np.float32)).to(device).requires_grad_(True)
        # Multiplicative log-scale prevents dead zero-clamped gradients on small fp16 d ~ 1e-4
        d_base = torch.from_numpy(np.maximum(d_i.astype(np.float32), 0.0)).to(device)
        dm_base = torch.from_numpy(np.maximum(dm_i.astype(np.float32), 0.0)).to(device)
        log_d = torch.zeros_like(d_base, requires_grad=True)
        log_dm = torch.zeros_like(dm_base, requires_grad=True)

        opt = torch.optim.Adam(
            [
                {"params": [logits], "lr": lr},
                {"params": [ls_p, lm_p], "lr": lr * 0.5},
                {"params": [log_d, log_dm], "lr": min(lr * 0.05, 2e-3)},
            ]
        )

        best_bytes = chunk_init
        with torch.no_grad():
            best_loss = float(F.mse_loss(x_t @ torch.from_numpy(dequantize_q2_k(chunk_init, chunk_w.shape)).to(device).T, y_ref).item())

        eval_every = max(1, steps // 6)
        for step in range(max(steps, 1)):
            opt.zero_grad()
            frac = step / max(steps - 1, 1)
            tau = max(0.05, 1.0 * (0.05 ** frac))
            use_hard = frac >= 0.5
            probs = F.gumbel_softmax(logits, tau=tau, hard=use_hard, dim=-1)
            q_val = (probs * grid).sum(dim=-1)

            ls_q = _ste_round(ls_p, 0.0, 15.0)
            lm_q = _ste_round(lm_p, 0.0, 15.0)
            d_q = _ste_fp16(d_base * torch.exp(log_d.clamp(-2.0, 2.0)))
            dm_q = _ste_fp16(dm_base * torch.exp(log_dm.clamp(-2.0, 2.0)))

            w_q = ((d_q[:, None] * ls_q)[:, :, None] * q_val - (dm_q[:, None] * lm_q)[:, :, None]).reshape(r1 - r0, in_dim)
            loss = F.mse_loss(x_t @ w_q.T, y_ref)
            loss.backward()
            opt.step()

            if (step + 1) % eval_every == 0 or step == steps - 1:
                with torch.no_grad():
                    qf = logits.argmax(dim=-1).cpu().numpy().astype(np.uint8)
                    lsf = ls_p.clamp(0.0, 15.0).round().cpu().numpy().astype(np.uint8)
                    lmf = lm_p.clamp(0.0, 15.0).round().cpu().numpy().astype(np.uint8)
                    df = (d_base * torch.exp(log_d.clamp(-2.0, 2.0))).clamp(0.0, FP16_MAX_SAFE).cpu().numpy().astype("<f2")
                    dmf = (dm_base * torch.exp(log_dm.clamp(-2.0, 2.0))).clamp(0.0, FP16_MAX_SAFE).cpu().numpy().astype("<f2")
                    packed = pack_q2_k_components(qf, lsf, lmf, df, dmf)
                    hard_wq = torch.from_numpy(dequantize_q2_k(packed, chunk_w.shape)).to(device)
                    h_loss = float(F.mse_loss(x_t @ hard_wq.T, y_ref).item())
                    if h_loss < best_loss:
                        best_loss = h_loss
                        best_bytes = packed

        out_chunks.append(best_bytes)

    return b"".join(out_chunks)


def _refine_q3_k_gumbel_torch(
    w_orig: np.ndarray,
    init_bytes: bytes,
    activations: np.ndarray,
    steps: int = 120,
    lr: float = 5e-2,
    row_chunk: int = 512,
) -> bytes:
    """Row-chunked PyTorch Gumbel-Softmax + FP16-STE refiner for exact `block_q3_K`."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dim, in_dim = w_orig.shape
    blocks_per_row = in_dim // QK_K
    row_bytes = blocks_per_row * Q3_K_BLOCK_BYTES

    x_t = torch.from_numpy(activations).to(device=device, dtype=torch.float32)
    grid = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], device=device, dtype=torch.float32)

    def _ste_round(t: Any, lo: float, hi: float) -> Any:
        c = t.clamp(lo, hi)
        return c + (c.round() - c).detach()

    def _ste_fp16(t: Any) -> Any:
        c = t.clamp(-FP16_MAX_SAFE, FP16_MAX_SAFE)
        return c + (c.half().float() - c).detach()

    out_chunks: list[bytes] = []
    for r0 in range(0, out_dim, max(row_chunk, 1)):
        r1 = min(out_dim, r0 + max(row_chunk, 1))
        chunk_w = w_orig[r0:r1]
        chunk_init = init_bytes[r0 * row_bytes : r1 * row_bytes]
        q_i, sc_i, d_i = unpack_q3_k_components(chunk_init)
        nb = q_i.shape[0]

        w_t = torch.from_numpy(chunk_w).to(device=device, dtype=torch.float32)
        y_ref = x_t @ w_t.T

        logits = torch.full((nb, 16, 16, 8), -2.5, device=device, dtype=torch.float32)
        logits.scatter_(-1, torch.from_numpy(q_i.astype(np.int64) + 4).to(device).unsqueeze(-1), 2.5)
        logits.requires_grad_(True)

        sc_p = torch.from_numpy(sc_i.astype(np.float32) - 32.0).to(device).requires_grad_(True)
        d_base = torch.from_numpy(d_i.astype(np.float32)).to(device)
        log_d = torch.zeros_like(d_base, requires_grad=True)

        opt = torch.optim.Adam(
            [
                {"params": [logits], "lr": lr},
                {"params": [sc_p], "lr": lr * 0.5},
                {"params": [log_d], "lr": min(lr * 0.05, 2e-3)},
            ]
        )

        best_bytes = chunk_init
        with torch.no_grad():
            best_loss = float(F.mse_loss(x_t @ torch.from_numpy(dequantize_q3_k(chunk_init, chunk_w.shape)).to(device).T, y_ref).item())

        eval_every = max(1, steps // 6)
        for step in range(max(steps, 1)):
            opt.zero_grad()
            frac = step / max(steps - 1, 1)
            tau = max(0.05, 1.0 * (0.05 ** frac))
            use_hard = frac >= 0.5
            probs = F.gumbel_softmax(logits, tau=tau, hard=use_hard, dim=-1)
            q_val = (probs * grid).sum(dim=-1)

            sc_q = _ste_round(sc_p, -32.0, 31.0)
            d_q = _ste_fp16(d_base * torch.exp(log_d.clamp(-2.0, 2.0)))

            w_q = ((d_q[:, None] * sc_q)[:, :, None] * q_val).reshape(r1 - r0, in_dim)
            loss = F.mse_loss(x_t @ w_q.T, y_ref)
            loss.backward()
            opt.step()

            if (step + 1) % eval_every == 0 or step == steps - 1:
                with torch.no_grad():
                    qf = (logits.argmax(dim=-1) - 4).cpu().numpy().astype(np.int8)
                    scf = (sc_p.clamp(-32.0, 31.0).round() + 32.0).cpu().numpy().astype(np.uint8)
                    df = (d_base * torch.exp(log_d.clamp(-2.0, 2.0))).clamp(-FP16_MAX_SAFE, FP16_MAX_SAFE).cpu().numpy().astype("<f2")
                    packed = pack_q3_k_components(qf, scf, df)
                    hard_wq = torch.from_numpy(dequantize_q3_k(packed, chunk_w.shape)).to(device)
                    h_loss = float(F.mse_loss(x_t @ hard_wq.T, y_ref).item())
                    if h_loss < best_loss:
                        best_loss = h_loss
                        best_bytes = packed

        out_chunks.append(best_bytes)

    return b"".join(out_chunks)


def _hessian_coordinate_refine_q2_k_torch(
    w_orig: np.ndarray,
    init_bytes: bytes,
    h_mat: np.ndarray,
    n_sweeps: int = 4,
    damp_ratio: float = 0.05,
    polish_scales: bool = False,
    diag_shrink: float = 0.25,
    max_q_step: int | None = 1,
) -> bytes:
    """GPU-accelerated blocked Hessian-coupled coordinate & scale refinement for exact `block_q2_K`.

    Uses scale-invariant Ledoit-Wolf diagonal shrinkage (`(1 - s) H + s diag(H)`) + Tikhonov ridge
    damping + optional AdaRound/BRECQ trust-region bound (`|q - q_init| <= max_q_step`) so outlier
    channels generalize cleanly out-of-domain without L2 weight blowup.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dim, in_dim = w_orig.shape
    blocks_per_row = in_dim // QK_K

    w_t = torch.from_numpy(w_orig.astype(np.float32)).to(device)
    h_t = torch.from_numpy(h_mat.astype(np.float32)).to(device)
    diag_raw = torch.diagonal(h_t).clone()
    if diag_shrink > 0.0:
        s = float(np.clip(diag_shrink, 0.0, 1.0))
        h_t = h_t * (1.0 - s)
        h_t.diagonal().copy_(diag_raw)
    damp = max(1e-6, float(diag_raw.mean().item()) * float(damp_ratio))
    h_t = h_t + torch.eye(in_dim, device=device, dtype=torch.float32) * damp
    h_diag = torch.diagonal(h_t).clamp(min=1e-8)

    q_np, ls_np, lm_np, d_np, dm_np = unpack_q2_k_components(init_bytes)
    q_t = torch.from_numpy(q_np.reshape(out_dim, blocks_per_row, 16, 16).astype(np.int16)).to(device)
    if max_q_step is not None and max_q_step >= 0:
        q_lo = (q_t - int(max_q_step)).clamp(0, 3)
        q_hi = (q_t + int(max_q_step)).clamp(0, 3)
    else:
        q_lo = None
        q_hi = None
    ls_t = torch.from_numpy(ls_np.reshape(out_dim, blocks_per_row, 16).astype(np.float32)).to(device)
    lm_t = torch.from_numpy(lm_np.reshape(out_dim, blocks_per_row, 16).astype(np.float32)).to(device)
    d_t = torch.from_numpy(d_np.reshape(out_dim, blocks_per_row).astype(np.float32)).to(device)
    dm_t = torch.from_numpy(dm_np.reshape(out_dim, blocks_per_row).astype(np.float32)).to(device)

    def _mat(qt: Any, lst: Any, lmt: Any, dt: Any, dmt: Any) -> Any:
        dl = (dt.unsqueeze(-1) * lst).unsqueeze(-1)
        ml = (dmt.unsqueeze(-1) * lmt).unsqueeze(-1)
        return (dl * qt.float() - ml).reshape(out_dim, in_dim)

    def _loss(wq: Any) -> float:
        e = wq - w_t
        return float(((e @ h_t) * e).sum().item() / max(out_dim, 1))

    with torch.no_grad():
        w_q = _mat(q_t, ls_t, lm_t, d_t, dm_t)
        eh = (w_q - w_t) @ h_t

        for _ in range(max(n_sweeps, 1)):
            # 1) Blocked 16-col Hessian coordinate sweep over discrete q in {0, 1, 2, 3}
            for b in range(blocks_per_row):
                dl_b = d_t[:, b : b + 1] * ls_t[:, b, :]  # (out, 16)
                ml_b = dm_t[:, b : b + 1] * lm_t[:, b, :]
                for sb in range(16):
                    dl_sb = dl_b[:, sb]
                    ml_sb = ml_b[:, sb]
                    active = dl_sb > 1e-12
                    if not bool(active.any()):
                        continue
                    safe_dl = torch.where(active, dl_sb, torch.ones_like(dl_sb))
                    j0 = b * QK_K + sb * 16
                    j1 = j0 + 16
                    h_sub = h_t[j0:j1, j0:j1]
                    eh_sub = eh[:, j0:j1].clone()
                    delta_sb = torch.zeros((out_dim, 16), device=device, dtype=torch.float32)

                    for l in range(16):
                        j = j0 + l
                        w_target = w_q[:, j] - eh_sub[:, l] / h_diag[j]
                        new_q = torch.where(
                            active,
                            torch.round((w_target + ml_sb) / safe_dl).clamp(0.0, 3.0).to(torch.int16),
                            q_t[:, b, sb, l],
                        )
                        if q_lo is not None and q_hi is not None:
                            new_q = torch.clamp(new_q, min=q_lo[:, b, sb, l], max=q_hi[:, b, sb, l])
                        changed = new_q != q_t[:, b, sb, l]
                        if bool(changed.any()):
                            new_val = dl_sb * new_q.float() - ml_sb
                            delta = torch.where(changed, new_val - w_q[:, j], torch.zeros_like(dl_sb))
                            q_t[:, b, sb, l] = new_q
                            w_q[:, j] = w_q[:, j] + delta
                            delta_sb[:, l] = delta
                            eh_sub = eh_sub + torch.outer(delta, h_sub[l])

                    if bool((delta_sb != 0.0).any()):
                        eh = eh + delta_sb @ h_t[j0:j1, :]

            if polish_scales:
                # 2) Anchored GPU scale & super-scale polish against true BF16 weights w_t
                # (NEVER against unanchored Jacobi w_eff, which overfits small OOD Hessians!).
                w_blk = w_t.reshape(out_dim, blocks_per_row, 16, 16)
                imp = h_diag.reshape(1, blocks_per_row, 16, 16).expand(out_dim, -1, -1, -1)
                qf = q_t.float()
                sum_imp = imp.sum(dim=-1)
                sum_imp_w = (imp * w_blk).sum(dim=-1)
                sum_q = (imp * qf).sum(dim=-1)
                sum_q2 = (imp * qf * qf).sum(dim=-1)
                sum_qw = (imp * qf * w_blk).sum(dim=-1)

                det = sum_q2 * sum_imp - sum_q * sum_q
                valid = det > 1e-10
                safe_det = torch.where(valid, det, torch.ones_like(det))
                cur_dl = d_t.unsqueeze(-1) * ls_t
                cur_ml = dm_t.unsqueeze(-1) * lm_t
                dl_star = torch.where(valid, (sum_imp * sum_qw - sum_q * sum_imp_w) / safe_det, cur_dl).clamp(min=0.0)
                ml_star = torch.where(valid, (sum_q * sum_qw - sum_q2 * sum_imp_w) / safe_det, cur_ml).clamp(min=0.0)

                cand_d = (dl_star.amax(dim=-1) / 15.0).clamp(0.0, FP16_MAX_SAFE).half().float()
                cand_dm = (ml_star.amax(dim=-1) / 15.0).clamp(0.0, FP16_MAX_SAFE).half().float()
                cd_safe = torch.where(cand_d > 1e-12, cand_d, torch.ones_like(cand_d)).unsqueeze(-1)
                cdm_safe = torch.where(cand_dm > 1e-12, cand_dm, torch.ones_like(cand_dm)).unsqueeze(-1)
                cand_ls = torch.where(cand_d.unsqueeze(-1) > 1e-12, torch.round(dl_star / cd_safe), torch.zeros_like(dl_star)).clamp(0.0, 15.0)
                cand_lm = torch.where(cand_dm.unsqueeze(-1) > 1e-12, torch.round(ml_star / cdm_safe), torch.zeros_like(ml_star)).clamp(0.0, 15.0)

                # Per-row monotonic accept on BOTH exact (e_r @ H) . e_r AND bounded L2 error
                cand_wq = _mat(q_t, cand_ls, cand_lm, cand_d, cand_dm)
                e_old = w_q - w_t
                e_new = cand_wq - w_t
                old_row_loss = ((e_old @ h_t) * e_old).sum(dim=-1)
                new_row_loss = ((e_new @ h_t) * e_new).sum(dim=-1)
                old_row_l2 = (e_old * e_old).sum(dim=-1)
                new_row_l2 = (e_new * e_new).sum(dim=-1)
                better = (new_row_loss < old_row_loss) & (new_row_l2 <= old_row_l2 * 1.02)
                if bool(better.any()):
                    b1 = better.unsqueeze(-1)
                    b2 = b1.unsqueeze(-1)
                    d_t = torch.where(b1, cand_d, d_t)
                    dm_t = torch.where(b1, cand_dm, dm_t)
                    ls_t = torch.where(b2, cand_ls, ls_t)
                    lm_t = torch.where(b2, cand_lm, lm_t)
                    w_q = torch.where(b1, cand_wq, w_q)
                    eh = (w_q - w_t) @ h_t

    return pack_q2_k_components(
        q_t.reshape(-1, 16, 16).cpu().numpy().astype(np.uint8),
        ls_t.reshape(-1, 16).cpu().numpy().astype(np.uint8),
        lm_t.reshape(-1, 16).cpu().numpy().astype(np.uint8),
        d_t.reshape(-1).cpu().numpy().astype("<f2"),
        dm_t.reshape(-1).cpu().numpy().astype("<f2"),
    )


def _hessian_coordinate_refine_q3_k_torch(
    w_orig: np.ndarray,
    init_bytes: bytes,
    h_mat: np.ndarray,
    n_sweeps: int = 3,
    damp_ratio: float = 0.05,
    polish_scales: bool = False,
    diag_shrink: float = 0.25,
    max_q_step: int | None = 1,
) -> bytes:
    """GPU-accelerated blocked Hessian-coupled coordinate & scale refinement for exact `block_q3_K`."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dim, in_dim = w_orig.shape
    blocks_per_row = in_dim // QK_K

    w_t = torch.from_numpy(w_orig.astype(np.float32)).to(device)
    h_t = torch.from_numpy(h_mat.astype(np.float32)).to(device)
    diag_raw = torch.diagonal(h_t).clone()
    if diag_shrink > 0.0:
        s = float(np.clip(diag_shrink, 0.0, 1.0))
        h_t = h_t * (1.0 - s)
        h_t.diagonal().copy_(diag_raw)
    damp = max(1e-6, float(diag_raw.mean().item()) * float(damp_ratio))
    h_t = h_t + torch.eye(in_dim, device=device, dtype=torch.float32) * damp
    h_diag = torch.diagonal(h_t).clamp(min=1e-8)

    q_np, sc_np, d_np = unpack_q3_k_components(init_bytes)
    q_t = torch.from_numpy(q_np.reshape(out_dim, blocks_per_row, 16, 16).astype(np.int16)).to(device)
    if max_q_step is not None and max_q_step >= 0:
        q_lo = (q_t - int(max_q_step)).clamp(-4, 3)
        q_hi = (q_t + int(max_q_step)).clamp(-4, 3)
    else:
        q_lo = None
        q_hi = None
    sc_t = torch.from_numpy((sc_np.reshape(out_dim, blocks_per_row, 16).astype(np.int16) - 32).astype(np.float32)).to(device)
    d_t = torch.from_numpy(d_np.reshape(out_dim, blocks_per_row).astype(np.float32)).to(device)

    def _mat(qt: Any, sct: Any, dt: Any) -> Any:
        return ((dt.unsqueeze(-1) * sct).unsqueeze(-1) * qt.float()).reshape(out_dim, in_dim)

    def _loss(wq: Any) -> float:
        e = wq - w_t
        return float(((e @ h_t) * e).sum().item() / max(out_dim, 1))

    with torch.no_grad():
        w_q = _mat(q_t, sc_t, d_t)
        eh = (w_q - w_t) @ h_t

        for _ in range(max(n_sweeps, 1)):
            for b in range(blocks_per_row):
                dl_b = d_t[:, b : b + 1] * sc_t[:, b, :]
                for sb in range(16):
                    dl_sb = dl_b[:, sb]
                    active = dl_sb.abs() > 1e-12
                    if not bool(active.any()):
                        continue
                    safe_dl = torch.where(active, dl_sb, torch.ones_like(dl_sb))
                    j0 = b * QK_K + sb * 16
                    j1 = j0 + 16
                    h_sub = h_t[j0:j1, j0:j1]
                    eh_sub = eh[:, j0:j1].clone()
                    delta_sb = torch.zeros((out_dim, 16), device=device, dtype=torch.float32)

                    for l in range(16):
                        j = j0 + l
                        w_target = w_q[:, j] - eh_sub[:, l] / h_diag[j]
                        new_q = torch.where(
                            active,
                            torch.round(w_target / safe_dl).clamp(-4.0, 3.0).to(torch.int16),
                            q_t[:, b, sb, l],
                        )
                        if q_lo is not None and q_hi is not None:
                            new_q = torch.clamp(new_q, min=q_lo[:, b, sb, l], max=q_hi[:, b, sb, l])
                        changed = new_q != q_t[:, b, sb, l]
                        if bool(changed.any()):
                            new_val = dl_sb * new_q.float()
                            delta = torch.where(changed, new_val - w_q[:, j], torch.zeros_like(dl_sb))
                            q_t[:, b, sb, l] = new_q
                            w_q[:, j] = w_q[:, j] + delta
                            delta_sb[:, l] = delta
                            eh_sub = eh_sub + torch.outer(delta, h_sub[l])

                    if bool((delta_sb != 0.0).any()):
                        eh = eh + delta_sb @ h_t[j0:j1, :]

            if polish_scales:
                # Anchored GPU scale & super-scale polish against true BF16 weights w_t
                w_blk = w_t.reshape(out_dim, blocks_per_row, 16, 16)
                imp = h_diag.reshape(1, blocks_per_row, 16, 16).expand(out_dim, -1, -1, -1)
                qf = q_t.float()
                num = (imp * qf * w_blk).sum(dim=-1)
                den = (imp * qf * qf).sum(dim=-1)
                cur_dl = d_t.unsqueeze(-1) * sc_t
                dl_star = torch.where(den > 1e-10, num / den.clamp(min=1e-10), cur_dl)

                cand_d = (dl_star.abs().amax(dim=-1) / 31.0).clamp(0.0, FP16_MAX_SAFE).half().float()
                cd_safe = torch.where(cand_d > 1e-12, cand_d, torch.ones_like(cand_d)).unsqueeze(-1)
                cand_sc = torch.where(cand_d.unsqueeze(-1) > 1e-12, torch.round(dl_star / cd_safe), torch.zeros_like(dl_star)).clamp(-32.0, 31.0)

                cand_wq = _mat(q_t, cand_sc, cand_d)
                e_old = w_q - w_t
                e_new = cand_wq - w_t
                old_row_loss = ((e_old @ h_t) * e_old).sum(dim=-1)
                new_row_loss = ((e_new @ h_t) * e_new).sum(dim=-1)
                old_row_l2 = (e_old * e_old).sum(dim=-1)
                new_row_l2 = (e_new * e_new).sum(dim=-1)
                better = (new_row_loss < old_row_loss) & (new_row_l2 <= old_row_l2 * 1.02)
                if bool(better.any()):
                    b1 = better.unsqueeze(-1)
                    b2 = b1.unsqueeze(-1)
                    d_t = torch.where(b1, cand_d, d_t)
                    sc_t = torch.where(b2, cand_sc, sc_t)
                    w_q = torch.where(b1, cand_wq, w_q)
                    eh = (w_q - w_t) @ h_t

    return pack_q3_k_components(
        q_t.reshape(-1, 16, 16).cpu().numpy().astype(np.int8),
        (sc_t.reshape(-1, 16).cpu().numpy().astype(np.int16) + 32).astype(np.uint8),
        d_t.reshape(-1).cpu().numpy().astype("<f2"),
    )
