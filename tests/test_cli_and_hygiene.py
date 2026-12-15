from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from jumping_forge.cli import main
from jumping_forge.gguf_io import GGMLType, write_minimal_gguf
from jumping_forge.kquant_refine import quantize_q2_k

REPO_ROOT = Path(__file__).resolve().parents[1]

# Generic hygiene patterns ONLY (never embed real PII or private identifiers in public tests!)
_GENERIC_SECRET_PATTERNS = (
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"/Users/[a-zA-Z0-9._-]+/"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b1[3-9]\d{9}\b"),
)


def test_generic_secret_and_path_hygiene_across_repo() -> None:
    for folder in ("src", "tests"):
        for py_file in (REPO_ROOT / folder).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for pat in _GENERIC_SECRET_PATTERNS:
                match = pat.search(content)
                assert match is None, f"Hygiene pattern {pat.pattern!r} matched in {py_file}: {match.group(0)!r}"


def test_cli_all_subcommands_end_to_end(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(123)
    w_fp32 = rng.normal(0.0, 0.15, size=(16, 256)).astype(np.float32)
    q2_bytes = quantize_q2_k(w_fp32)

    ref_gguf = tmp_path / "ref.gguf"
    write_minimal_gguf(
        ref_gguf,
        metadata={"general.architecture": "qwen3", "qwen3.block_count": 4},
        tensors={
            "token_embd.weight": ((256, 16), GGMLType.F32, w_fp32.tobytes()),
            "output.weight": ((256, 16), GGMLType.F32, w_fp32.tobytes()),
            "blk.0.attn_q.weight": ((256, 16), GGMLType.F32, w_fp32.tobytes()),
            "blk.0.ffn_down.weight": ((256, 16), GGMLType.F32, w_fp32.tobytes()),
            "blk.3.ffn_down.weight": ((256, 16), GGMLType.F32, w_fp32.tobytes()),
        },
    )

    q2_gguf = tmp_path / "model_q2k.gguf"
    write_minimal_gguf(
        q2_gguf,
        metadata={"general.architecture": "qwen3", "qwen3.block_count": 4},
        tensors={
            "blk.0.ffn_down.weight": ((256, 16), GGMLType.Q2_K, q2_bytes),
            "blk.3.ffn_down.weight": ((256, 16), GGMLType.Q2_K, q2_bytes),
        },
    )

    # 1. inspect
    assert main(["inspect", str(ref_gguf)]) == 0
    assert json.loads(capsys.readouterr().out)["num_backbone_layers"] == 4

    # 2. plan (default AutoKL-DP + tail-guarded AutoKL-Minimax-DP)
    plan_json = tmp_path / "plan.json"
    assert main(["plan", str(ref_gguf), "--vram-gib", "0.01", "--out-json", str(plan_json)]) == 0
    capsys.readouterr()
    assert plan_json.exists()

    minimax_json = tmp_path / "plan_minimax.json"
    assert (
        main(
            [
                "plan",
                str(ref_gguf),
                "--vram-gib",
                "0.01",
                "--split-ffn-down",
                "--auto-minimax",
                "--out-json",
                str(minimax_json),
            ]
        )
        == 0
    )
    mm_payload = json.loads(capsys.readouterr().out)
    assert minimax_json.exists()
    assert mm_payload["tail_guard_config"]["auto_minimax"] is True
    assert mm_payload["tail_guard_config"]["split_ffn_down"] is True

    # 3. calib
    calib_txt = tmp_path / "calib.txt"
    assert main(["calib", "--output", str(calib_txt)]) == 0
    capsys.readouterr()
    assert calib_txt.exists()

    # 4. refine (Engine 2 end-to-end GGUF surgical refine)
    acts_npz = tmp_path / "acts.npz"
    x = rng.normal(0.0, 1.0, size=(64, 256)).astype(np.float32)
    np.savez(acts_npz, **{"blk.0.ffn_down.weight": x})
    refined_gguf = tmp_path / "model_q2k_refined.gguf"
    assert (
        main(
            [
                "refine",
                str(q2_gguf),
                "--ref-gguf",
                str(ref_gguf),
                "--output",
                str(refined_gguf),
                "--format",
                "q2_k",
                "--activations-npz",
                str(acts_npz),
                "--tensor-regex",
                r"blk\.0\.",
            ]
        )
        == 0
    )
    ref_out = json.loads(capsys.readouterr().out)
    assert ref_out["refined_tensors"] == 1
    assert ref_out["patch"]["size_delta_bytes"] == 0

    # 5. audit-mtp (Engine 3 end-to-end)
    mtp_npz = tmp_path / "mtp.npz"
    t_log = rng.normal(0.0, 2.0, size=(16, 64))
    d_log = t_log + rng.normal(0.0, 0.2, size=(16, 64))
    np.savez(mtp_npz, target_logits=t_log, draft_logits=d_log)
    assert main(["audit-mtp", "--logits-npz", str(mtp_npz)]) == 0
    mtp_out = json.loads(capsys.readouterr().out)
    assert mtp_out["alpha_2"] >= mtp_out["alpha_1"] - 1e-6

    # 6. compile (end-to-end bundle generator)
    comp_dir = tmp_path / "compile_out"
    assert main(["compile", str(ref_gguf), "--vram-gib", "0.01", "--out-dir", str(comp_dir)]) == 0
    capsys.readouterr()
    assert (comp_dir / "autokl_plan.json").exists()
    script_txt = (comp_dir / "run_compile.sh").read_text(encoding="utf-8")
    assert script_txt.strip().endswith("Q4_K_M")
    assert script_txt.index("model-autokl.gguf") < script_txt.index("Q4_K_M")

    # 7. arena (Engine 4)
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "title": "CLI Test Arena",
                "baseline": {
                    "name": "Uniform Q2_K",
                    "size_bytes": 1000,
                    "mean_kld": 0.25,
                    "p99_kld": 1.2,
                    "max_kld": 4.0,
                    "same_top1_pct": 80.0,
                },
                "candidates": [
                    {
                        "name": "Jumping-Forge Q2_K Refined",
                        "size_bytes": 1000,
                        "mean_kld": 0.16,
                        "p99_kld": 0.8,
                        "max_kld": 2.9,
                        "same_top1_pct": 86.5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    svg_out = tmp_path / "arena.svg"
    assert main(["arena", str(metrics_path), "--strict", "--out-svg", str(svg_out)]) == 0
    capsys.readouterr()
    assert svg_out.exists()

    # 8. doctor
    from jumping_forge import __version__

    assert main(["doctor"]) == 0
    assert json.loads(capsys.readouterr().out)["jumping_forge_version"] == __version__
