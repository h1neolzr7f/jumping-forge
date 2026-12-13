"""Clean-room Apache-2.0 GGUF v2/v3 header reader, writer, and surgical in-place tensor patcher.

Designed for zero-dependency inspection of arbitrary GGUF topologies (Dense, MoE, Hybrid SSM+Attn,
PLE, NextN/MTP) and bit-exact replacement of refined Q2_K/Q3_K tensors without re-encoding untouched
weights. Strictly conforms to upstream llama.cpp metadata typing (e.g. UINT32 `general.alignment`)
and explicit GGML column-major `(ne0, ne1, ...)` <-> NumPy/PyTorch row-major `(..., ne1, ne0)`
dimension conversion.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import shutil
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43


# (block_elements, block_bytes) for standard GGML tensor types (upstream ggml.h)
GGML_TYPE_TRAITS: dict[int, tuple[int, int]] = {
    GGMLType.F32: (1, 4),
    GGMLType.F16: (1, 2),
    GGMLType.BF16: (1, 2),
    GGMLType.Q4_0: (32, 18),
    GGMLType.Q4_1: (32, 20),
    GGMLType.Q5_0: (32, 22),
    GGMLType.Q5_1: (32, 24),
    GGMLType.Q8_0: (32, 34),
    GGMLType.Q8_1: (32, 36),
    GGMLType.Q2_K: (256, 84),
    GGMLType.Q3_K: (256, 110),
    GGMLType.Q4_K: (256, 144),
    GGMLType.Q5_K: (256, 176),
    GGMLType.Q6_K: (256, 210),
    GGMLType.Q8_K: (256, 292),
    GGMLType.IQ2_XXS: (256, 66),
    GGMLType.IQ2_XS: (256, 74),
    GGMLType.IQ2_S: (256, 82),
    GGMLType.IQ3_XXS: (256, 98),
    GGMLType.IQ3_S: (256, 110),
    GGMLType.IQ1_S: (256, 50),
    GGMLType.IQ1_M: (256, 56),
    GGMLType.IQ4_NL: (32, 18),
    GGMLType.IQ4_XS: (256, 136),
    GGMLType.I8: (1, 1),
    GGMLType.I16: (1, 2),
    GGMLType.I32: (1, 4),
    GGMLType.I64: (1, 8),
    GGMLType.F64: (1, 8),
    GGMLType.TQ1_0: (256, 54),
    GGMLType.TQ2_0: (256, 66),
    GGMLType.MXFP4: (32, 17),
    GGMLType.NVFP4: (64, 36),
    GGMLType.Q1_0: (128, 18),
    GGMLType.Q2_0: (64, 18),
    GGMLType.F8_E4M3: (1, 1),
}

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUFValueType.UINT8: ("<B", 1),
    GGUFValueType.INT8: ("<b", 1),
    GGUFValueType.UINT16: ("<H", 2),
    GGUFValueType.INT16: ("<h", 2),
    GGUFValueType.UINT32: ("<I", 4),
    GGUFValueType.INT32: ("<i", 4),
    GGUFValueType.FLOAT32: ("<f", 4),
    GGUFValueType.BOOL: ("<?", 1),
    GGUFValueType.UINT64: ("<Q", 8),
    GGUFValueType.INT64: ("<q", 8),
    GGUFValueType.FLOAT64: ("<d", 8),
}


def ggml_tensor_nbytes(ggml_dims: tuple[int, ...], ggml_type: int) -> int:
    """Compute exact byte size of a GGML tensor from GGML column-major `dims=(ne0, ne1, ...)`."""
    if ggml_type not in GGML_TYPE_TRAITS:
        raise ValueError(f"Unsupported GGML type id: {ggml_type}")
    if not ggml_dims or any(int(d) <= 0 for d in ggml_dims):
        raise ValueError(f"Invalid GGML tensor dims: {ggml_dims}")
    block_elems, block_bytes = GGML_TYPE_TRAITS[ggml_type]
    ne0 = int(ggml_dims[0])
    if block_elems > 1 and (ne0 % block_elems != 0):
        raise ValueError(
            f"Innermost contiguous GGML dimension ne0={ne0} (dims={ggml_dims}) "
            f"must be divisible by block size {block_elems} for type {ggml_type}"
        )
    ne = 1
    for dim in ggml_dims:
        ne *= int(dim)
    return (ne // block_elems) * block_bytes


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]  # GGML column-major (ne0=in_dim, ne1=out_dim, [ne2=n_experts])
    ggml_type: int
    offset: int  # relative to data_offset
    nbytes: int

    @property
    def row_major_shape(self) -> tuple[int, ...]:
        """Explicit NumPy/PyTorch row-major shape `(..., ne1, ne0)` matching flat GGML byte order."""
        return tuple(reversed(self.dims))

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        try:
            return GGMLType(self.ggml_type).name
        except ValueError:
            return f"TYPE_{self.ggml_type}"


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_or_read_value(f: BinaryIO, vtype: int, max_array_elems: int = 1024) -> Any:
    if vtype in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == GGUFValueType.STRING:
        return _read_string(f)
    if vtype == GGUFValueType.ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > max_array_elems:
            if elem_type in _SCALAR_STRUCTS:
                _, size = _SCALAR_STRUCTS[elem_type]
                f.seek(count * size, os.SEEK_CUR)
            elif elem_type == GGUFValueType.STRING:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, os.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_or_read_value(f, elem_type, max_array_elems=0)
            return f"<skipped array[{count}] of type {elem_type}>"
        return [
            _skip_or_read_value(f, elem_type, max_array_elems=max_array_elems)
            for _ in range(count)
        ]
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


class GGUFModelReader:
    """Memory-safe GGUF v2/v3 reader exposing metadata, tensor catalog, and zero-copy slice reads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.version: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self._parse_header()

    def _parse_header(self) -> None:
        file_size = self.path.stat().st_size
        with self.path.open("rb") as f:
            magic = _read_exact(f, 4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF file (magic={magic!r}): {self.path}")
            self.version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
            if self.version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {self.version} in {self.path}")
            for _ in range(n_kv):
                key = _read_string(f)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))
                self.metadata[key] = _skip_or_read_value(f, vtype)
            raw_align = int(self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
            if raw_align <= 0 or (raw_align & (raw_align - 1)) != 0:
                raise ValueError(f"Invalid general.alignment={raw_align} (must be positive power of 2)")
            self.alignment = raw_align

            for _ in range(n_tensors):
                name = _read_string(f)
                (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
                dims = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
                ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
                nbytes = ggml_tensor_nbytes(dims, ggml_type)
                self.tensors[name] = GGUFTensorInfo(
                    name=name,
                    dims=tuple(int(d) for d in dims),
                    ggml_type=int(ggml_type),
                    offset=int(offset),
                    nbytes=nbytes,
                )
            pos = f.tell()
            rem = pos % self.alignment
            self.data_offset = pos if rem == 0 else pos + (self.alignment - rem)

        # Validate every tensor slice lies inside the physical file
        for info in self.tensors.values():
            end = self.data_offset + info.offset + info.nbytes
            if end > file_size:
                raise ValueError(
                    f"Truncated GGUF: tensor {info.name!r} ends at {end} > file_size {file_size}"
                )

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "unknown"))

    def read_tensor_bytes(self, name: str) -> bytes:
        info = self.tensors[name]
        with self.path.open("rb") as f:
            f.seek(self.data_offset + info.offset)
            return _read_exact(f, info.nbytes)

    def read_tensor_dequantized(self, name: str) -> Any:
        """Read and dequantize Q2_K/Q3_K/F32/F16/BF16 tensor into exact row-major float32 ndarray."""
        import numpy as np

        from .kquant_refine import dequantize_q2_k, dequantize_q3_k

        info = self.tensors[name]
        raw = self.read_tensor_bytes(name)
        shape = info.row_major_shape
        if info.ggml_type == GGMLType.Q2_K:
            return dequantize_q2_k(raw, shape=shape)
        if info.ggml_type == GGMLType.Q3_K:
            return dequantize_q3_k(raw, shape=shape)
        if info.ggml_type == GGMLType.F32:
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if info.ggml_type == GGMLType.F16:
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if info.ggml_type == GGMLType.BF16:
            u32 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u32.view(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dequantization for type {info.type_name} on tensor {name!r}")

    def tensor_blake2b(self, name: str) -> str:
        return hashlib.blake2b(self.read_tensor_bytes(name), digest_size=16).hexdigest()

    def total_tensor_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())


def write_minimal_gguf(
    path: str | Path,
    metadata: Mapping[str, Any],
    tensors: Mapping[str, tuple[tuple[int, ...], int, bytes]],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write a llama.cpp-compliant GGUF v3 file.

    Non-negative integers < 2^32 (including `general.alignment` and `*.block_count`) are encoded as
    `GGUFValueType.UINT32` to satisfy strict upstream `gguf.cpp` / `llama-model-loader.cpp` typing.
    Explicit `(GGUFValueType, value)` tuples are also supported for custom metadata types.
    """
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of 2, got {alignment}")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv(k: str, v: Any) -> bytes:
        buf = _pack_str(k)
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], GGUFValueType):
            vtype, raw_v = v
            if vtype == GGUFValueType.STRING:
                return buf + struct.pack("<I", vtype) + _pack_str(str(raw_v))
            fmt, _ = _SCALAR_STRUCTS[vtype]
            return buf + struct.pack("<I", vtype) + struct.pack(fmt, raw_v)
        if isinstance(v, bool):
            return buf + struct.pack("<I?", GGUFValueType.BOOL, v)
        if isinstance(v, int):
            if 0 <= v < (1 << 32):
                return buf + struct.pack("<II", GGUFValueType.UINT32, v)
            if v >= 0:
                return buf + struct.pack("<IQ", GGUFValueType.UINT64, v)
            return buf + struct.pack("<Iq", GGUFValueType.INT64, v)
        if isinstance(v, float):
            return buf + struct.pack("<If", GGUFValueType.FLOAT32, v)
        if isinstance(v, str):
            return buf + struct.pack("<I", GGUFValueType.STRING) + _pack_str(v)
        raise TypeError(f"Unsupported metadata type for key {k!r}: {type(v)}")

    meta_items = dict(metadata)
    meta_items["general.alignment"] = (GGUFValueType.UINT32, int(alignment))

    tensor_entries: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    cur_offset = 0
    for name, (dims, ggml_type, payload) in tensors.items():
        expected = ggml_tensor_nbytes(dims, ggml_type)
        if len(payload) != expected:
            raise ValueError(
                f"Payload size mismatch for {name}: got {len(payload)}, expected {expected}"
            )
        rem = cur_offset % alignment
        if rem != 0:
            cur_offset += alignment - rem
        tensor_entries.append((name, dims, int(ggml_type), cur_offset, payload))
        cur_offset += expected

    with out.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(tensor_entries), len(meta_items)))
        for k, v in meta_items.items():
            f.write(_pack_kv(k, v))
        for name, dims, ggml_type, offset, _ in tensor_entries:
            f.write(_pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", ggml_type, offset))
        pos = f.tell()
        rem = pos % alignment
        if rem != 0:
            f.write(b"\x00" * (alignment - rem))
        data_start = f.tell()
        for _, _, _, offset, payload in tensor_entries:
            pad = (data_start + offset) - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(payload)
    return out


def replace_gguf_tensors_inplace(
    src_path: str | Path,
    dst_path: str | Path,
    replacements: Mapping[str, bytes],
    verify_untouched: bool = True,
) -> dict[str, Any]:
    """Surgically replace same-size tensors in a GGUF file while keeping all other bytes identical.

    Guarantees 0-byte size drift, validates mmap byte boundaries, and verifies blake2b integrity
    on untouched tensors when enabled.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    reader = GGUFModelReader(src)

    for name, payload in replacements.items():
        if name not in reader.tensors:
            raise KeyError(f"Tensor {name!r} not found in {src}")
        expected = reader.tensors[name].nbytes
        if len(payload) != expected:
            raise ValueError(
                f"In-place replacement for {name!r} requires exact size {expected} bytes, "
                f"got {len(payload)}"
            )

    untouched_hashes: dict[str, str] = {}
    if verify_untouched:
        untouched_names = [n for n in reader.tensors if n not in replacements]
        step = max(1, len(untouched_names) // 32)
        for name in untouched_names[::step][:32]:
            untouched_hashes[name] = reader.tensor_blake2b(name)

    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    with dst.open("r+b") as f, mmap.mmap(f.fileno(), 0) as mm:
        mm_size = mm.size()
        for name, payload in replacements.items():
            info = reader.tensors[name]
            start = reader.data_offset + info.offset
            end = start + info.nbytes
            if end > mm_size:
                raise ValueError(f"Tensor {name!r} slice [{start}:{end}] exceeds file {mm_size}")
            mm[start:end] = payload
        mm.flush()

    if verify_untouched:
        post_reader = GGUFModelReader(dst)
        for name, expected_hash in untouched_hashes.items():
            actual_hash = post_reader.tensor_blake2b(name)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"Integrity audit failed: untouched tensor {name!r} drifted "
                    f"({expected_hash} != {actual_hash})"
                )

    return {
        "src": str(src),
        "dst": str(dst),
        "replaced_count": len(replacements),
        "total_tensors": len(reader.tensors),
        "untouched_audited": len(untouched_hashes),
        "size_delta_bytes": dst.stat().st_size - src.stat().st_size,
    }
