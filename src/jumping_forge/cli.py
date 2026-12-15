"""Unified CLI for Jumping-Forge: End-to-End Post-Trained LLM to Low-VRAM GGUF Compiler."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import __version__
from .autokl_dp import (
    build_disjoint_calibration_corpus,
    inspect_gguf_topology,
    load_passages_from_file,
    plan_gguf_quantization,
)
from .gguf_io import GGMLType, GGUFModelReader, replace_gguf_tensors_inplace
from .isobyte_arena import (
    ModelEvalMetrics,
    compare_isobyte_candidates,
    render_arena_markdown,
    render_arena_svg,
)
from .kquant_refine import refine_q2_k_tensor, refine_q3_k_tensor
from .vsd_mtp import audit_mtp_draft_drift


def _cmd_inspect(args: argparse.Namespace) -> int:
    summary, _ = inspect_gguf_topology(args.gguf, token_embd_on_gpu=not args.token_embd_cpu)
    payload = {
        "architecture": summary.architecture,
        "total_tensors": summary.total_tensors,
        "total_params": summary.total_params,
        "num_backbone_layers": summary.num_backbone_layers,
        "mtp_block_indices": list(summary.mtp_block_indices),
        "has_nextn_prefix": summary.has_nextn_prefix,
        "tied_embeddings": summary.tied_embeddings,
        "has_ssm": summary.has_ssm,
        "has_moe": summary.has_moe,
        "has_ple_ngram": summary.has_ple_ngram,
        "has_vision": summary.has_vision,
        "role_counts": summary.role_counts,
        "role_params": summary.role_params,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    kl_overrides = None
    if args.kl_profile_json:
        kl_overrides = json.loads(Path(args.kl_profile_json).read_text(encoding="utf-8"))
    plan = plan_gguf_quantization(
        args.gguf,
        target_vram_gib=args.vram_gib,
        empirical_kl_overrides=kl_overrides,
        protect_boundaries=not args.no_boundary_guard,
        per_layer_ffn_granularity=args.per_layer,
        token_embd_on_gpu=not args.token_embd_cpu,
        max_tensor_kl_cap=args.max_tensor_kl_cap,
        min_bits_floor=args.min_bits_floor,
        auto_minimax=args.auto_minimax,
        minimax_slack=args.minimax_slack,
        split_ffn_down=args.split_ffn_down,
    )
    out = plan.to_dict()
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _cmd_calib(args: argparse.Namespace) -> int:
    eval_texts: list[str] = []
    if args.eval_set:
        eval_texts = [t for _, t in load_passages_from_file(args.eval_set)]
    corpus, report = build_disjoint_calibration_corpus(
        input_files=args.input or (),
        eval_passages=eval_texts,
        min_estimated_tokens=args.min_tokens,
    )
    if args.output:
        Path(args.output).write_text(corpus, encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_refine(args: argparse.Namespace) -> int:
    """Surgical in-place Q2_K / Q3_K refinement on a GGUF file (using FP reference GGUF + optional activations)."""
    q_reader = GGUFModelReader(args.input_gguf)
    ref_reader = GGUFModelReader(args.ref_gguf) if args.ref_gguf else q_reader
    act_npz = np.load(args.activations_npz) if args.activations_npz else None

    target_type = GGMLType.Q2_K if args.format == "q2_k" else GGMLType.Q3_K
    pat = re.compile(args.tensor_regex) if args.tensor_regex else None

    replacements: dict[str, bytes] = {}
    stats: list[dict[str, object]] = []

    for name, info in q_reader.tensors.items():
        if info.ggml_type != target_type:
            continue
        if pat is not None and not pat.search(name):
            continue
        if name not in ref_reader.tensors:
            continue
        w_ref = ref_reader.read_tensor_dequantized(name)
        init_bytes = q_reader.read_tensor_bytes(name)
        acts = act_npz[name] if (act_npz is not None and name in act_npz) else None

        if target_type == GGMLType.Q2_K:
            res = refine_q2_k_tensor(
                w_ref,
                activations=acts,
                init_bytes=init_bytes,
                n_sweeps=args.sweeps,
                use_torch_gumbel=args.gumbel_torch,
                gumbel_steps=args.gumbel_steps,
                row_chunk=args.row_chunk,
            )
        else:
            res = refine_q3_k_tensor(
                w_ref,
                activations=acts,
                init_bytes=init_bytes,
                n_sweeps=args.sweeps,
                use_torch_gumbel=args.gumbel_torch,
                gumbel_steps=args.gumbel_steps,
                row_chunk=args.row_chunk,
            )

        replacements[name] = res.packed_bytes
        stats.append(
            {
                "tensor": name,
                "shape": list(res.shape),
                "init_mse": round(res.init_mse, 8),
                "refined_mse": round(res.refined_mse, 8),
                "mse_reduction_pct": round(res.mse_reduction_pct, 3),
                "method": res.method,
            }
        )

    if not replacements:
        print(json.dumps({"refined_tensors": 0, "warning": f"No {args.format.upper()} tensors matched."}, indent=2))
        return 0

    patch_report = replace_gguf_tensors_inplace(
        args.input_gguf,
        args.output,
        replacements=replacements,
        verify_untouched=True,
    )
    summary = {
        "patch": patch_report,
        "refined_tensors": len(stats),
        "mean_mse_reduction_pct": round(float(np.mean([float(s["mse_reduction_pct"]) for s in stats])), 3),
        "details": stats,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_audit_mtp(args: argparse.Namespace) -> int:
    data = np.load(args.logits_npz)
    if "target_logits" not in data or "draft_logits" not in data:
        raise KeyError("Input .npz must contain 'target_logits' and 'draft_logits' arrays.")
    audit = audit_mtp_draft_drift(
        data["target_logits"],
        data["draft_logits"],
        draft_len=args.draft_len,
        top_k=args.top_k,
        drift_threshold_alpha=args.threshold_alpha,
    )
    print(json.dumps(audit.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    """End-to-end compilation manifest generator: AutoKL-DP plan + calibration check + shell pipeline."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kl_overrides = (
        json.loads(Path(args.kl_profile_json).read_text(encoding="utf-8"))
        if args.kl_profile_json
        else None
    )
    plan = plan_gguf_quantization(
        args.gguf,
        target_vram_gib=args.vram_gib,
        empirical_kl_overrides=kl_overrides,
        protect_boundaries=not args.no_boundary_guard,
        per_layer_ffn_granularity=args.per_layer,
        token_embd_on_gpu=not args.token_embd_cpu,
        max_tensor_kl_cap=args.max_tensor_kl_cap,
        min_bits_floor=args.min_bits_floor,
        auto_minimax=args.auto_minimax,
        minimax_slack=args.minimax_slack,
        split_ffn_down=args.split_ffn_down,
    )
    plan_path = out_dir / "autokl_plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    calib_txt, calib_report = build_disjoint_calibration_corpus(input_files=args.calib_input or ())
    calib_path = out_dir / "calibration_corpus.txt"
    calib_path.write_text(calib_txt, encoding="utf-8")

    # Emit reproducible shell script wrapping llama-imatrix + llama-quantize
    flags = plan.llama_quantize_args[:-1]
    default_tier = plan.llama_quantize_args[-1]
    q_flags = " ".join(shlex.quote(a) for a in flags)
    nextn_flag = " --nextn" if any("--nextn" in w for w in plan.warnings) else ""
    src_q = shlex.quote(str(args.gguf))
    dst_q = shlex.quote(str(out_dir / "model-autokl.gguf"))
    imat_q = shlex.quote(str(out_dir / "model.imatrix"))
    cal_q = shlex.quote(str(calib_path))

    script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "# Auto-generated by Jumping-Forge compile",
            f"llama-imatrix -m {src_q} -f {cal_q} -o {imat_q} -ngl 99 --chunks 128{nextn_flag}",
            f"llama-quantize --imatrix {imat_q} {q_flags} {src_q} {dst_q} {shlex.quote(default_tier)}",
            "",
        ]
    )
    script_path = out_dir / "run_compile.sh"
    script_path.write_text(script, encoding="utf-8")

    manifest = {
        "plan_json": str(plan_path),
        "calibration_txt": str(calib_path),
        "calibration_report": calib_report,
        "compile_script": str(script_path),
        "planned_vram_gib": round(plan.planned_vram_bytes / (1024**3), 3),
        "effective_bpw": round(plan.effective_bpw, 4),
        "warnings": plan.warnings,
    }
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _cmd_arena(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    baseline = ModelEvalMetrics(**data["baseline"])
    candidates = [ModelEvalMetrics(**c) for c in data["candidates"]]
    report = compare_isobyte_candidates(
        baseline=baseline,
        candidates=candidates,
        title=data.get("title", "Jumping-Forge Iso-Byte KLD Arena"),
        max_size_delta_pct=args.max_size_delta_pct,
        strict=args.strict,
    )
    md = render_arena_markdown(report)
    print(md)
    if args.out_svg:
        Path(args.out_svg).write_text(render_arena_svg(report), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    torch_info = "not installed (pure-NumPy mode active)"
    cuda_info = "unavailable"
    try:
        import torch  # type: ignore

        torch_info = torch.__version__
        cuda_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-only"
    except ImportError:
        torch_info = "not installed (pure-NumPy mode active)"
    except (RuntimeError, OSError) as exc:
        cuda_info = f"probe error ({exc.__class__.__name__})"

    report = {
        "jumping_forge_version": __version__,
        "python": sys.version.split()[0],
        "torch": torch_info,
        "cuda": cuda_info,
        "llama_quantize": shutil.which("llama-quantize"),
        "llama_imatrix": shutil.which("llama-imatrix"),
        "llama_perplexity": shutil.which("llama-perplexity"),
        "llama_server": shutil.which("llama-server"),
        "guardrails": [
            "NextN/MTP Regex Guard: First-Match collision simulator active (never emits '^mtp\\..*')",
            "Anisotropy Preservation: no global residual rotation before llama-quantize --imatrix",
            "Iso-Byte Fairness Gate: default upper bound <= +0.50% vs baseline",
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jumping-forge",
        description="Jumping-Forge: End-to-End Post-Trained LLM to Low-VRAM GGUF Compiler.",
    )
    parser.add_argument("--version", action="version", version=f"jumping-forge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect arbitrary GGUF topology (Dense/MoE/SSM/PLE/MTP)")
    p_ins.add_argument("gguf", help="Path to input .gguf file")
    p_ins.add_argument("--token-embd-cpu", action="store_true", help="Assume token_embd stays in CPU RAM")
    p_ins.set_defaults(func=_cmd_inspect)

    p_plan = sub.add_parser("plan", help="Run AutoKL-DP Pareto MCKP planner for target VRAM budget")
    p_plan.add_argument("gguf", help="Path to input BF16/F16/Q8_0 .gguf file")
    p_plan.add_argument("--vram-gib", type=float, required=True, help="Target GPU VRAM budget in GiB")
    p_plan.add_argument("--kl-profile-json", help="Optional JSON of empirically measured per-group KL curves")
    p_plan.add_argument("--per-layer", action="store_true", help="Solve per-layer FFN granularity")
    p_plan.add_argument("--no-boundary-guard", action="store_true", help="Disable early/late floor guard")
    p_plan.add_argument("--token-embd-cpu", action="store_true", help="Assume token_embd stays in CPU RAM")
    p_plan.add_argument("--max-tensor-kl-cap", type=float, default=None, help="Hard per-tensor tail KL ceiling (AutoKL-Minimax-DP)")
    p_plan.add_argument("--min-bits-floor", type=float, default=None, help="Hard minimum effective bitwidth floor")
    p_plan.add_argument("--auto-minimax", action="store_true", help="Solve exact lexicographic Minimax-then-Additive DP")
    p_plan.add_argument("--minimax-slack", type=float, default=0.0, help="Optional relative slack above optimal minimax cap C*")
    p_plan.add_argument("--split-ffn-down", action="store_true", help="Separate SwiGLU ffn_down(_exps) into dedicated DP groups")
    p_plan.add_argument("--out-json", help="Optional output path for JSON plan")
    p_plan.set_defaults(func=_cmd_plan)

    p_cal = sub.add_parser("calib", help="Build strictly deduplicated multi-domain calibration corpus")
    p_cal.add_argument("--input", action="append", help="External .txt or .jsonl file(s) to ingest")
    p_cal.add_argument("--eval-set", help="Optional eval .txt/.jsonl file to enforce zero leakage")
    p_cal.add_argument("--min-tokens", type=int, default=0, help="Fail closed if corpus < min tokens")
    p_cal.add_argument("--output", help="Optional path to write calibration text file")
    p_cal.set_defaults(func=_cmd_calib)

    p_ref = sub.add_parser("refine", help="Surgically refine Q2_K / Q3_K tensors in-place inside a GGUF")
    p_ref.add_argument("input_gguf", help="Path to quantized input .gguf file")
    p_ref.add_argument("--output", required=True, help="Path to output refined .gguf file")
    p_ref.add_argument("--ref-gguf", help="Optional high-precision (BF16/F16/F32) reference .gguf")
    p_ref.add_argument("--format", choices=["q2_k", "q3_k"], default="q2_k")
    p_ref.add_argument("--activations-npz", help="Optional .npz mapping tensor_name -> activations (N, in_dim)")
    p_ref.add_argument("--tensor-regex", help="Optional regex restricting which tensors to refine")
    p_ref.add_argument("--sweeps", type=int, default=3)
    p_ref.add_argument("--gumbel-torch", action="store_true", help="Use PyTorch Gumbel-Softmax + FP16-STE")
    p_ref.add_argument("--gumbel-steps", type=int, default=120)
    p_ref.add_argument("--row-chunk", type=int, default=512)
    p_ref.set_defaults(func=_cmd_refine)

    p_mtp = sub.add_parser("audit-mtp", help="Audit post-training speculative MTP draft drift from .npz logits")
    p_mtp.add_argument("--logits-npz", required=True, help="Path to .npz with target_logits and draft_logits")
    p_mtp.add_argument("--draft-len", type=int, default=4)
    p_mtp.add_argument("--top-k", type=int, default=128)
    p_mtp.add_argument("--threshold-alpha", type=float, default=0.55)
    p_mtp.set_defaults(func=_cmd_audit_mtp)

    p_cmp = sub.add_parser("compile", help="Generate complete AutoKL-DP + calibration + llama.cpp build bundle")
    p_cmp.add_argument("gguf", help="Path to input BF16/F16 .gguf file")
    p_cmp.add_argument("--vram-gib", type=float, required=True)
    p_cmp.add_argument("--out-dir", required=True, help="Directory for plan, calib corpus, and run_compile.sh")
    p_cmp.add_argument("--kl-profile-json", help="Optional empirical KL profile JSON")
    p_cmp.add_argument("--calib-input", action="append", help="External calibration .txt/.jsonl files")
    p_cmp.add_argument("--per-layer", action="store_true")
    p_cmp.add_argument("--no-boundary-guard", action="store_true")
    p_cmp.add_argument("--token-embd-cpu", action="store_true")
    p_cmp.add_argument("--max-tensor-kl-cap", type=float, default=None)
    p_cmp.add_argument("--min-bits-floor", type=float, default=None)
    p_cmp.add_argument("--auto-minimax", action="store_true")
    p_cmp.add_argument("--minimax-slack", type=float, default=0.0)
    p_cmp.add_argument("--split-ffn-down", action="store_true")
    p_cmp.set_defaults(func=_cmd_compile)

    p_ar = sub.add_parser("arena", help="Run upper-bounded Iso-Byte Arena comparison & chart render")
    p_ar.add_argument("metrics_json", help="Path to arena input JSON")
    p_ar.add_argument("--max-size-delta-pct", type=float, default=0.5)
    p_ar.add_argument("--strict", action="store_true", help="Fail with error on iso-byte bloat")
    p_ar.add_argument("--out-svg", help="Optional path to write SVG comparison chart")
    p_ar.add_argument("--out-md", help="Optional path to write Markdown comparison table")
    p_ar.set_defaults(func=_cmd_arena)

    p_doc = sub.add_parser("doctor", help="Verify local toolchain, CUDA, llama.cpp & guardrails")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
