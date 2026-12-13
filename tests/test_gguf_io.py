from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from jumping_forge.gguf_io import (
    GGMLType,
    GGUFModelReader,
    GGUFValueType,
    ggml_tensor_nbytes,
    replace_gguf_tensors_inplace,
    write_minimal_gguf,
)
from jumping_forge.kquant_refine import Q2_K_BLOCK_BYTES, dequantize_q2_k, quantize_q2_k


def test_gguf_roundtrip_row_major_and_inplace_surgical_replace(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    w0 = rng.normal(0, 0.2, size=(16, 256)).astype(np.float32)
    w1 = rng.normal(0, 0.2, size=(16, 256)).astype(np.float32)
    q0 = quantize_q2_k(w0)
    q1 = quantize_q2_k(w1)
    assert len(q0) == 16 * Q2_K_BLOCK_BYTES

    src = tmp_path / "model.gguf"
    write_minimal_gguf(
        src,
        metadata={
            "general.architecture": "llama",
            "llama.block_count": 2,
        },
        tensors={
            # GGML column-major dims = (ne0=256, ne1=16) => row_major_shape = (16, 256)
            "blk.0.attn_q.weight": ((256, 16), GGMLType.Q2_K, q0),
            "blk.1.attn_q.weight": ((256, 16), GGMLType.Q2_K, q1),
            "output_norm.weight": ((16,), GGMLType.F32, np.ones(16, dtype="<f4").tobytes()),
        },
    )

    # Verify raw binary encodes general.alignment as UINT32 (llama.cpp strict requirement)
    raw_bytes = src.read_bytes()
    key_bytes = b"general.alignment"
    pos = raw_bytes.index(key_bytes) + len(key_bytes)
    (vtype_val,) = struct.unpack("<I", raw_bytes[pos : pos + 4])
    assert vtype_val == int(GGUFValueType.UINT32)

    reader = GGUFModelReader(src)
    assert reader.version == 3
    assert reader.architecture == "llama"
    assert reader.tensors["blk.0.attn_q.weight"].dims == (256, 16)
    assert reader.tensors["blk.0.attn_q.weight"].row_major_shape == (16, 256)

    # Safe dequantized read returns exact row-major shape (16, 256)
    deq0 = reader.read_tensor_dequantized("blk.0.attn_q.weight")
    assert deq0.shape == (16, 256)
    assert np.array_equal(deq0, dequantize_q2_k(q0, shape=(16, 256)))

    h_untouched_before = reader.tensor_blake2b("blk.1.attn_q.weight")

    w0_new = rng.normal(0, 0.3, size=(16, 256)).astype(np.float32)
    q0_new = quantize_q2_k(w0_new)
    dst = tmp_path / "model_refined.gguf"
    report = replace_gguf_tensors_inplace(
        src,
        dst,
        replacements={"blk.0.attn_q.weight": q0_new},
        verify_untouched=True,
    )
    assert report["size_delta_bytes"] == 0
    assert report["replaced_count"] == 1

    post = GGUFModelReader(dst)
    assert post.read_tensor_bytes("blk.0.attn_q.weight") == q0_new
    assert post.tensor_blake2b("blk.1.attn_q.weight") == h_untouched_before


def test_gguf_ne0_block_alignment_and_new_ggml_types(tmp_path: Path) -> None:
    assert ggml_tensor_nbytes((256, 4), GGMLType.Q2_K) == 4 * 84
    assert ggml_tensor_nbytes((256, 4), GGMLType.Q3_K) == 4 * 110
    assert ggml_tensor_nbytes((64, 4), GGMLType.NVFP4) == 4 * 36
    assert ggml_tensor_nbytes((128, 2), GGMLType.Q1_0) == 2 * 18
    assert ggml_tensor_nbytes((64, 2), GGMLType.Q2_0) == 2 * 18
    assert ggml_tensor_nbytes((16, 16), GGMLType.F8_E4M3) == 256

    # Innermost dim ne0=128 is NOT divisible by 256 even though numel=256 is! Must reject.
    with pytest.raises(ValueError, match="Innermost contiguous GGML dimension"):
        ggml_tensor_nbytes((128, 2), GGMLType.Q2_K)

    src = tmp_path / "tiny.gguf"
    write_minimal_gguf(
        src,
        metadata={"general.architecture": "llama"},
        tensors={"w": ((16,), GGMLType.F32, np.zeros(16, dtype="<f4").tobytes())},
    )
    with pytest.raises(ValueError, match="exact size"):
        replace_gguf_tensors_inplace(src, tmp_path / "out.gguf", {"w": b"short"})
