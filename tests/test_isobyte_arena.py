from __future__ import annotations

import numpy as np
import pytest

from jumping_forge.isobyte_arena import (
    IsoByteViolationError,
    ModelEvalMetrics,
    compare_isobyte_candidates,
    compute_logit_kl_and_top1,
    render_arena_markdown,
    render_arena_svg,
)


def test_logit_kl_and_top1_math() -> None:
    rng = np.random.default_rng(11)
    ref = rng.normal(0.0, 2.0, size=(64, 128))
    exact = compute_logit_kl_and_top1(ref, ref)
    assert exact["mean_kld"] == pytest.approx(0.0, abs=1e-12)
    assert exact["same_top1_pct"] == pytest.approx(100.0)

    noisy = ref + rng.normal(0.0, 0.35, size=(64, 128))
    m = compute_logit_kl_and_top1(ref, noisy)
    assert m["max_kld"] >= m["p99_kld"] >= m["mean_kld"] > 0.0

    bad = ref.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_logit_kl_and_top1(ref, bad)


def test_isobyte_gate_and_edge_validations() -> None:
    baseline = ModelEvalMetrics(
        name="Uniform IQ3_XXS",
        size_bytes=15_540_000_000,
        mean_kld=0.2279,
        se_kld=0.0046,
        p99_kld=1.42,
        max_kld=6.59,
        same_top1_pct=80.96,
    )
    fair_cand = ModelEvalMetrics(
        name="Jumping-Forge AutoKL-DP (Iso-Byte)",
        size_bytes=15_580_000_000,
        mean_kld=0.1080,
        se_kld=0.0027,
        p99_kld=0.71,
        max_kld=5.82,
        same_top1_pct=87.30,
    )
    bloated_cand = ModelEvalMetrics(
        name="Bloated Variant",
        size_bytes=15_880_000_000,
        mean_kld=0.0900,
        se_kld=0.0025,
        p99_kld=0.65,
        max_kld=5.10,
        same_top1_pct=88.10,
    )

    report = compare_isobyte_candidates(baseline, [fair_cand, bloated_cand], max_size_delta_pct=0.5)
    assert report.winner_name == fair_cand.name
    assert len(report.warnings) == 1

    md = render_arena_markdown(report)
    assert "❌ BLOAT" in md and "✅ PASS" in md
    svg = render_arena_svg(report)
    assert svg.startswith("<svg") and "WINNER" in svg and "BLOAT" in svg

    with pytest.raises(IsoByteViolationError):
        compare_isobyte_candidates(baseline, [bloated_cand], max_size_delta_pct=0.5, strict=True)

    with pytest.raises(ValueError, match="max_size_delta_pct"):
        compare_isobyte_candidates(baseline, [fair_cand], max_size_delta_pct=-1.0)

    with pytest.raises(ValueError, match="finite"):
        ModelEvalMetrics(
            name="NaN",
            size_bytes=1000,
            mean_kld=float("nan"),
            p99_kld=1.0,
            max_kld=2.0,
            same_top1_pct=50.0,
        )
