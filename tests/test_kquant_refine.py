from __future__ import annotations

import struct

import numpy as np
import pytest

from jumping_forge.kquant_refine import (
    Q2_K_BLOCK_BYTES,
    Q3_K_BLOCK_BYTES,
    dequantize_q2_k,
    dequantize_q3_k,
    pack_q2_k_components,
    pack_q3_k_components,
    quantize_q2_k,
    quantize_q3_k,
    refine_q2_k_tensor,
    refine_q3_k_tensor,
    unpack_q2_k_components,
    unpack_q3_k_components,
)


def _reference_c_dequantize_q2_k(raw: bytes) -> np.ndarray:
    """Scalar reference matching upstream llama.cpp `dequantize_row_q2_K` (MIT, see NOTICE)."""
    assert len(raw) % Q2_K_BLOCK_BYTES == 0
    nb = len(raw) // Q2_K_BLOCK_BYTES
    out = np.empty(nb * 256, dtype=np.float32)
    yi = 0
    for i in range(nb):
        blk = raw[i * 84 : (i + 1) * 84]
        scales = blk[0:16]
        qs = blk[16:80]
        d = float(np.frombuffer(blk[80:82], dtype="<f2")[0])
        dmin = float(np.frombuffer(blk[82:84], dtype="<f2")[0])

        is_idx = 0
        q_off = 0
        for _n in range(0, 256, 128):
            shift = 0
            for _j in range(4):
                sc = scales[is_idx]
                is_idx += 1
                dl = d * (sc & 0xF)
                ml = dmin * (sc >> 4)
                for l in range(16):
                    out[yi] = np.float32(dl * ((qs[q_off + l] >> shift) & 3) - ml)
                    yi += 1

                sc = scales[is_idx]
                is_idx += 1
                dl = d * (sc & 0xF)
                ml = dmin * (sc >> 4)
                for l in range(16):
                    out[yi] = np.float32(dl * ((qs[q_off + l + 16] >> shift) & 3) - ml)
                    yi += 1
                shift += 2
            q_off += 32
    return out


def _reference_c_dequantize_q3_k(raw: bytes) -> np.ndarray:
    """Scalar reference matching upstream llama.cpp `dequantize_row_q3_K` (MIT, see NOTICE)."""
    assert len(raw) % Q3_K_BLOCK_BYTES == 0
    nb = len(raw) // Q3_K_BLOCK_BYTES
    out = np.empty(nb * 256, dtype=np.float32)
    kmask1 = 0x03030303
    kmask2 = 0x0F0F0F0F
    yi = 0

    for i in range(nb):
        blk = raw[i * 110 : (i + 1) * 110]
        hm = blk[0:32]
        qs = blk[32:96]
        sc_raw = blk[96:108]
        d_all = float(np.frombuffer(blk[108:110], dtype="<f2")[0])

        aux0, aux1, aux2 = struct.unpack("<III", sc_raw)
        tmp = aux2
        a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
        a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
        a0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
        a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
        scales_bytes = struct.pack("<IIII", a0, a1, a2, a3)
        scales = [struct.unpack("<b", bytes([b]))[0] for b in scales_bytes]

        is_idx = 0
        q_off = 0
        m = 1
        for _n in range(0, 256, 128):
            shift = 0
            for _j in range(4):
                dl = d_all * (scales[is_idx] - 32)
                is_idx += 1
                for l in range(16):
                    qv = ((qs[q_off + l] >> shift) & 3) - (0 if (hm[l] & m) else 4)
                    out[yi] = np.float32(dl * qv)
                    yi += 1

                dl = d_all * (scales[is_idx] - 32)
                is_idx += 1
                for l in range(16):
                    qv = ((qs[q_off + l + 16] >> shift) & 3) - (0 if (hm[l + 16] & m) else 4)
                    out[yi] = np.float32(dl * qv)
                    yi += 1

                shift += 2
                m <<= 1
            q_off += 32
    return out


def test_q2_k_bit_exact_against_llama_cpp_c_reference() -> None:
    rng = np.random.default_rng(1234)
    nb = 5
    q = rng.integers(0, 4, size=(nb, 16, 16), dtype=np.uint8)
    ls = rng.integers(0, 16, size=(nb, 16), dtype=np.uint8)
    lm = rng.integers(0, 16, size=(nb, 16), dtype=np.uint8)
    d = rng.uniform(0.01, 0.25, size=(nb,)).astype("<f2")
    dmin = rng.uniform(0.01, 0.25, size=(nb,)).astype("<f2")

    raw = pack_q2_k_components(q, ls, lm, d, dmin)
    assert len(raw) == nb * Q2_K_BLOCK_BYTES

    q2, ls2, lm2, d2, dm2 = unpack_q2_k_components(raw)
    assert np.array_equal(q, q2)
    assert np.array_equal(ls, ls2)
    assert np.array_equal(lm, lm2)
    assert np.array_equal(d, d2)
    assert np.array_equal(dmin, dm2)

    assert np.allclose(dequantize_q2_k(raw), _reference_c_dequantize_q2_k(raw), atol=1e-6, rtol=0.0)


def test_q3_k_bit_exact_against_llama_cpp_c_reference() -> None:
    rng = np.random.default_rng(5678)
    nb = 5
    q_signed = rng.integers(-4, 4, size=(nb, 16, 16), dtype=np.int8)
    scales_6bit = rng.integers(0, 64, size=(nb, 16), dtype=np.uint8)
    d = rng.uniform(0.01, 0.25, size=(nb,)).astype("<f2")

    raw = pack_q3_k_components(q_signed, scales_6bit, d)
    assert len(raw) == nb * Q3_K_BLOCK_BYTES

    q2, sc2, d2 = unpack_q3_k_components(raw)
    assert np.array_equal(q_signed, q2)
    assert np.array_equal(scales_6bit, sc2)
    assert np.array_equal(d, d2)

    assert np.allclose(dequantize_q3_k(raw), _reference_c_dequantize_q3_k(raw), atol=1e-6, rtol=0.0)


def test_hessian_refinement_2d_dense_and_3d_moe() -> None:
    rng = np.random.default_rng(2026)
    out_dim, in_dim = 32, 256
    w = rng.normal(0.0, 0.15, size=(out_dim, in_dim)).astype(np.float32)

    latent = rng.normal(0.0, 1.0, size=(256, 32)).astype(np.float32)
    basis = rng.normal(0.0, 0.5, size=(32, in_dim)).astype(np.float32)
    x = latent @ basis + rng.normal(0.0, 0.15, size=(256, in_dim)).astype(np.float32)
    x[:, :8] *= 4.0

    res_q2 = refine_q2_k_tensor(w, activations=x, n_sweeps=3)
    assert len(res_q2.packed_bytes) == out_dim * Q2_K_BLOCK_BYTES
    assert res_q2.mse_reduction_pct >= 15.0

    res_q3 = refine_q3_k_tensor(w, activations=x, n_sweeps=3)
    assert len(res_q3.packed_bytes) == out_dim * Q3_K_BLOCK_BYTES
    assert res_q3.mse_reduction_pct >= 10.0

    # Verify 3D MoE tensor support: (n_experts=4, out_dim=8, in_dim=256)
    w_moe = rng.normal(0.0, 0.15, size=(4, 8, 256)).astype(np.float32)
    res_moe = refine_q2_k_tensor(w_moe, activations=x, n_sweeps=2)
    assert res_moe.shape == (4, 8, 256)
    assert len(res_moe.packed_bytes) == 4 * 8 * Q2_K_BLOCK_BYTES
    assert res_moe.refined_mse <= res_moe.init_mse


def test_fp16_overflow_zero_and_nan_safety() -> None:
    w_zero = np.zeros((4, 256), dtype=np.float32)
    assert np.all(dequantize_q2_k(quantize_q2_k(w_zero), (4, 256)) == 0.0)
    assert np.all(dequantize_q3_k(quantize_q3_k(w_zero), (4, 256)) == 0.0)

    # Extreme magnitude (5e6) must NOT overflow fp16 d into Inf/NaN
    w_huge = np.full((2, 256), 5e6, dtype=np.float32)
    w_huge[:, :128] = -5e6
    assert np.all(np.isfinite(dequantize_q2_k(quantize_q2_k(w_huge), (2, 256))))
    assert np.all(np.isfinite(dequantize_q3_k(quantize_q3_k(w_huge), (2, 256))))

    w_nan = np.zeros((2, 256), dtype=np.float32)
    w_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        quantize_q2_k(w_nan)


def test_torch_gumbel_ste_row_chunked_refinement() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.12, size=(16, 256)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(128, 256)).astype(np.float32)

    r2 = refine_q2_k_tensor(w, activations=x, use_torch_gumbel=True, gumbel_steps=20, row_chunk=8)
    assert r2.method == "gumbel_softmax_ste_q2_k"
    assert r2.refined_mse <= r2.init_mse
    assert np.all(np.isfinite(dequantize_q2_k(r2.packed_bytes, w.shape)))

    r3 = refine_q3_k_tensor(w, activations=x, use_torch_gumbel=True, gumbel_steps=20, row_chunk=8)
    assert r3.method == "gumbel_softmax_ste_q3_k"
    assert r3.refined_mse <= r3.init_mse
    assert np.all(np.isfinite(dequantize_q3_k(r3.packed_bytes, w.shape)))

    # Also test GPU/CPU Torch blocked Hessian paths with Ledoit-Wolf shrinkage + AdaRound trust-region
    h = (x.T @ x) / float(x.shape[0])
    init2 = quantize_q2_k(w)
    q2_init = unpack_q2_k_components(init2)[0].astype(np.int16)
    rh2 = refine_q2_k_tensor(
        w, hessian=h, init_bytes=init2, use_torch_hessian=True, n_sweeps=2, diag_shrink=0.25, max_q_step=1
    )
    assert rh2.method == "torch_hessian_coord_q2_k"
    assert rh2.refined_mse < rh2.init_mse
    q2_after = unpack_q2_k_components(rh2.packed_bytes)[0].astype(np.int16)
    assert int(np.max(np.abs(q2_after - q2_init))) <= 1

    init3 = quantize_q3_k(w)
    q3_init = unpack_q3_k_components(init3)[0].astype(np.int16)
    rh3 = refine_q3_k_tensor(
        w, hessian=h, init_bytes=init3, use_torch_hessian=True, n_sweeps=2, diag_shrink=0.25, max_q_step=1
    )
    assert rh3.method == "torch_hessian_coord_q3_k"
    assert rh3.refined_mse < rh3.init_mse
    q3_after = unpack_q3_k_components(rh3.packed_bytes)[0].astype(np.int16)
    assert int(np.max(np.abs(q3_after - q3_init))) <= 1
