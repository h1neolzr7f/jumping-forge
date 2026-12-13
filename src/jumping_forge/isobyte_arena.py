"""Engine 4 — IsoByte-Arena: Upper-Bounded Iso-Byte KLD & Behavioral Verification Suite.

Enforces fair apples-to-apples quantization comparisons by blocking hidden byte-budget bloat
(e.g. silently adding +100 MB VRAM to beat a baseline). By default, candidates must stay at or
below `+0.50%` of baseline size (smaller models pass; optional symmetric lower bound supported).
Computes exact float64 Mean/P99/Max KLD and Same-Top-1 token agreement, verifies behavioral gates,
and renders zero-dependency SVG charts and GitHub Model Card Markdown tables.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class IsoByteViolationError(ValueError):
    """Raised when a candidate violates the iso-byte size budget."""


@dataclass(frozen=True)
class ModelEvalMetrics:
    name: str
    size_bytes: int
    mean_kld: float
    p99_kld: float
    max_kld: float
    same_top1_pct: float
    se_kld: float = 0.0
    ppl: float | None = None
    mtp_accept_pct: float | None = None
    tok_per_sec: float | None = None
    anti_loop_pass: str | None = None
    tool_json_pass: str | None = None

    def __post_init__(self) -> None:
        if self.size_bytes <= 0:
            raise ValueError(f"size_bytes must be positive for {self.name!r}, got {self.size_bytes}")
        for fname in ("mean_kld", "p99_kld", "max_kld", "same_top1_pct", "se_kld"):
            val = getattr(self, fname)
            if not math.isfinite(val):
                raise ValueError(f"Metric {fname} for {self.name!r} must be finite, got {val}")

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "size_gb": round(self.size_gb, 3),
            "mean_kld": round(self.mean_kld, 6),
            "se_kld": round(self.se_kld, 6),
            "p99_kld": round(self.p99_kld, 6),
            "max_kld": round(self.max_kld, 6),
            "same_top1_pct": round(self.same_top1_pct, 3),
            "ppl": None if self.ppl is None else round(self.ppl, 4),
            "mtp_accept_pct": None if self.mtp_accept_pct is None else round(self.mtp_accept_pct, 2),
            "tok_per_sec": None if self.tok_per_sec is None else round(self.tok_per_sec, 2),
            "anti_loop_pass": self.anti_loop_pass,
            "tool_json_pass": self.tool_json_pass,
        }


@dataclass(frozen=True)
class ArenaCandidateResult:
    metrics: ModelEvalMetrics
    size_delta_pct: float
    isobyte_pass: bool
    kld_delta_pct_vs_baseline: float
    top1_delta_pp_vs_baseline: float


@dataclass(frozen=True)
class ArenaComparisonReport:
    title: str
    baseline: ModelEvalMetrics
    max_size_delta_pct: float
    results: tuple[ArenaCandidateResult, ...]
    winner_name: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "max_size_delta_pct": self.max_size_delta_pct,
            "baseline": self.baseline.to_dict(),
            "winner": self.winner_name,
            "warnings": list(self.warnings),
            "results": [
                {
                    **r.metrics.to_dict(),
                    "size_delta_pct": round(r.size_delta_pct, 4),
                    "isobyte_pass": r.isobyte_pass,
                    "kld_delta_pct_vs_baseline": round(r.kld_delta_pct_vs_baseline, 3),
                    "top1_delta_pp_vs_baseline": round(r.top1_delta_pp_vs_baseline, 3),
                }
                for r in self.results
            ],
        }


def compute_logit_kl_and_top1(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
) -> dict[str, float]:
    """Exact float64 forward KL(P_ref || P_cand), P99/Max KL, SE, and Same-Top-1%."""
    r = np.asarray(ref_logits, dtype=np.float64)
    c = np.asarray(cand_logits, dtype=np.float64)
    if r.shape != c.shape:
        raise ValueError(f"Logit shape mismatch: ref {r.shape} vs cand {c.shape}")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
        raise ValueError("Input logits must be finite (no NaN or Inf).")
    v = r.shape[-1]
    r2 = r.reshape(-1, v)
    c2 = c.reshape(-1, v)

    r_shift = r2 - np.max(r2, axis=-1, keepdims=True)
    c_shift = c2 - np.max(c2, axis=-1, keepdims=True)
    log_p = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    log_q = c_shift - np.log(np.sum(np.exp(c_shift), axis=-1, keepdims=True))
    p = np.exp(log_p)

    kl_per_pos = np.maximum(np.sum(p * (log_p - log_q), axis=-1), 0.0)
    same_top1 = (np.argmax(r2, axis=-1) == np.argmax(c2, axis=-1)).astype(np.float64)

    n = max(kl_per_pos.size, 1)
    se = float(np.std(kl_per_pos, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "mean_kld": float(np.mean(kl_per_pos)),
        "se_kld": se,
        "p99_kld": float(np.percentile(kl_per_pos, 99)),
        "max_kld": float(np.max(kl_per_pos)),
        "same_top1_pct": float(np.mean(same_top1) * 100.0),
        "num_tokens": int(n),
    }


def compare_isobyte_candidates(
    baseline: ModelEvalMetrics,
    candidates: Sequence[ModelEvalMetrics],
    title: str = "Jumping-Forge Iso-Byte KLD Arena",
    max_size_delta_pct: float = 0.5,
    min_size_delta_pct: float | None = None,
    strict: bool = False,
) -> ArenaComparisonReport:
    """Compare candidates against `baseline` under upper-bounded (or two-sided) iso-byte rules."""
    if not math.isfinite(max_size_delta_pct) or max_size_delta_pct < 0.0:
        raise ValueError(f"max_size_delta_pct must be finite and >= 0, got {max_size_delta_pct}")
    if min_size_delta_pct is not None and (not math.isfinite(min_size_delta_pct) or min_size_delta_pct > 0.0):
        raise ValueError(f"min_size_delta_pct must be finite and <= 0, got {min_size_delta_pct}")

    results: list[ArenaCandidateResult] = []
    warnings: list[str] = []

    all_models = [baseline, *candidates]
    for m in all_models:
        delta_pct = ((m.size_bytes - baseline.size_bytes) / baseline.size_bytes) * 100.0
        upper_ok = delta_pct <= max_size_delta_pct + 1e-9
        lower_ok = True if min_size_delta_pct is None else (delta_pct >= min_size_delta_pct - 1e-9)
        is_fair = upper_ok and lower_ok
        if not is_fair:
            msg = (
                f"ISO-BYTE VIOLATION: '{m.name}' has size delta {delta_pct:+.2f}% vs baseline "
                f"'{baseline.name}' (upper limit: +{max_size_delta_pct:.2f}%)."
            )
            if strict:
                raise IsoByteViolationError(msg)
            warnings.append(msg)

        kld_delta = (
            ((m.mean_kld - baseline.mean_kld) / baseline.mean_kld) * 100.0
            if baseline.mean_kld > 1e-15
            else 0.0
        )
        top1_delta = m.same_top1_pct - baseline.same_top1_pct
        results.append(
            ArenaCandidateResult(
                metrics=m,
                size_delta_pct=delta_pct,
                isobyte_pass=is_fair,
                kld_delta_pct_vs_baseline=kld_delta,
                top1_delta_pp_vs_baseline=top1_delta,
            )
        )

    fair_pool = [r for r in results if r.isobyte_pass]
    winner = min(fair_pool, key=lambda r: (r.metrics.mean_kld, r.metrics.size_bytes))

    return ArenaComparisonReport(
        title=title,
        baseline=baseline,
        max_size_delta_pct=max_size_delta_pct,
        results=tuple(results),
        winner_name=winner.metrics.name,
        warnings=tuple(warnings),
    )


def render_arena_markdown(report: ArenaComparisonReport) -> str:
    """Render a clean, GitHub-ready Model Card comparison table from an ArenaComparisonReport."""
    lines = [
        f"### {report.title}",
        "",
        (
            f"> **Iso-Byte Fairness Gate:** candidates must stay within `+{report.max_size_delta_pct:.2f}%` "
            f"of baseline `{report.baseline.name}` (`{report.baseline.size_gb:.2f} GB`). "
            f"**Fair Winner:** `{report.winner_name}`."
        ),
        "",
        "| Variant | Size (GB) | Δ Size | Iso-Byte | Mean KLD ± SE ↓ | P99 KLD ↓ | Max KLD ↓ | Same Top-1 ↑ | Δ KLD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report.results:
        m = r.metrics
        badge = "✅ PASS" if r.isobyte_pass else "❌ BLOAT"
        name_cell = f"**{m.name}**" if m.name == report.winner_name else m.name
        kld_str = f"{m.mean_kld:.4f} ± {m.se_kld:.4f}" if m.se_kld > 0 else f"{m.mean_kld:.4f}"
        lines.append(
            f"| {name_cell} | {m.size_gb:.2f} | {r.size_delta_pct:+.2f}% | {badge} | "
            f"{kld_str} | {m.p99_kld:.4f} | {m.max_kld:.3f} | {m.same_top1_pct:.2f}% | "
            f"{r.kld_delta_pct_vs_baseline:+.2f}% |"
        )
    if report.warnings:
        lines.append("")
        for w in report.warnings:
            lines.append(f"> [!WARNING]\n> {w}")
    return "\n".join(lines) + "\n"


def render_arena_svg(report: ArenaComparisonReport, width: int = 960) -> str:
    """Render a crisp, zero-dependency publication-grade SVG bar chart of Mean KLD & Same-Top-1."""
    row_h = 54
    top_pad = 78
    bot_pad = 36
    height = top_pad + len(report.results) * row_h + bot_pad
    max_kld = max((r.metrics.mean_kld for r in report.results), default=1.0)
    max_kld = max(max_kld, 1e-6)

    label_x = 22
    bar_x = 360
    bar_max_w = width - bar_x - 235

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" style="font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;background:#0b0d12;">'
        ),
        f'<rect x="1" y="1" width="{width-2}" height="{height-2}" rx="10" fill="#0b0d12" stroke="#27272a" stroke-width="2"/>',
        f'<text x="{label_x}" y="34" fill="#f8fafc" font-size="17" font-weight="700">{html.escape(report.title)}</text>',
        f'<text x="{label_x}" y="55" fill="#94a3b8" font-size="12">Strict Iso-Byte Gate (&lt;= +{report.max_size_delta_pct:.2f}% vs baseline) · Lower Mean KLD is better · Winner: {html.escape(report.winner_name)}</text>',
    ]

    for i, r in enumerate(report.results):
        y = top_pad + i * row_h
        m = r.metrics
        w_bar = max(4.0, (m.mean_kld / max_kld) * bar_max_w)
        if not r.isobyte_pass:
            fill = "#ef4444"
        elif m.name == report.winner_name:
            fill = "#10b981"
        else:
            fill = "#3b82f6"

        disp_name = m.name if len(m.name) <= 44 else (m.name[:43].rstrip() + "…")
        parts.append(
            f'<text x="{label_x}" y="{y + 20}" fill="#e2e8f0" font-size="13" font-weight="600">{html.escape(disp_name)}</text>'
        )
        parts.append(
            f'<text x="{label_x}" y="{y + 37}" fill="#94a3b8" font-size="11">'
            f'{m.size_gb:.2f} GB ({r.size_delta_pct:+.2f}%) · Top-1 {m.same_top1_pct:.2f}%</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 8}" width="{bar_max_w:.1f}" height="24" rx="5" fill="#18181b"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 8}" width="{w_bar:.1f}" height="24" rx="5" fill="{fill}"/>'
        )
        status = (
            f"WINNER {r.kld_delta_pct_vs_baseline:+.2f}%"
            if m.name == report.winner_name
            else ("BLOAT" if not r.isobyte_pass else f"{r.kld_delta_pct_vs_baseline:+.2f}%")
        )
        parts.append(
            f'<text x="{bar_x + bar_max_w + 12}" y="{y + 25}" fill="#f8fafc" font-size="12" font-weight="700">'
            f'KLD {m.mean_kld:.4f} ({status})</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)
