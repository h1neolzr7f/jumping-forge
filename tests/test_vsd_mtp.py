from __future__ import annotations

import numpy as np
import pytest

from jumping_forge.vsd_mtp import (
    audit_mtp_draft_drift,
    expected_tokens_per_step,
    fingerprint_frozen_backbone,
    is_mtp_param_name,
    run_vsd_em_step_torch,
    truncated_lp_two_draft_marginal,
    verify_backbone_unchanged,
    vsd_em_loss_numpy,
)


def test_frozen_backbone_full_sha256_tamper_guard() -> None:
    tensors = {
        f"model.layers.{i}.self_attn.q_proj.weight": np.full((4, 4), float(i), dtype=np.float32)
        for i in range(40)
    }
    tensors["mtp.layers.0.eh_proj.weight"] = np.zeros((4, 4), dtype=np.float32)
    tensors["nextn.shared_head.weight"] = np.zeros((4, 4), dtype=np.float32)

    assert is_mtp_param_name("mtp.layers.0.eh_proj.weight")
    assert is_mtp_param_name("nextn.shared_head.weight")
    assert is_mtp_param_name("blk.40.eh_proj.weight", mtp_block_indices=(40,))

    # Full audit by default covers ALL 40 non-MTP layers (no silent 32-tensor truncation)
    pre = fingerprint_frozen_backbone(tensors)
    assert len(pre) == 40

    tensors["mtp.layers.0.eh_proj.weight"] += 1.0
    verify_backbone_unchanged(pre, fingerprint_frozen_backbone(tensors))

    # Flip literally 1 IEEE-754 ULP bit in layer 39 -> MUST fail closed!
    arr39 = tensors["model.layers.39.self_attn.q_proj.weight"]
    arr39[0, 0] = np.nextafter(arr39[0, 0], np.float32(np.inf))
    with pytest.raises(RuntimeError, match="drifted during MTP alignment"):
        verify_backbone_unchanged(pre, fingerprint_frozen_backbone(tensors))


def test_truncated_lp_exact_asymmetric_target_vs_draft() -> None:
    """Analytical regression catching target/draft argument swaps.

    p_target = [0.85, 0.10, 0.04, 0.01]
    q_draft  = [0.10, 0.80, 0.05, 0.05]
    Draft draws 2 tokens from q_draft; target verifies against p_target:
      - Omega_1 = {0} (p/q = 8.5 >= tau), S_2 = q_1 + q_2 + q_3 = 0.90
      - q_I = [0.10*(1+0.90), 0.80*0.90, 0.05*0.90, 0.05*0.90] = [0.19, 0.72, 0.045, 0.045]
      - alpha_2 = min(0.85,0.19) + min(0.10,0.72) + min(0.04,0.045) + min(0.01,0.045) = 0.3400
    (Swapping target & draft erroneously yields 0.3535.)
    """
    p_target = np.array([0.85, 0.10, 0.04, 0.01], dtype=np.float64)
    q_draft = np.array([0.10, 0.80, 0.05, 0.05], dtype=np.float64)

    q_i, alpha2, _tau = truncated_lp_two_draft_marginal(p_target, q_draft)
    assert np.isclose(np.sum(q_i), 1.0, atol=1e-12)
    assert alpha2 == pytest.approx(0.3400, abs=1e-9)

    rng = np.random.default_rng(77)
    for _ in range(50):
        lp = rng.normal(0.0, 2.5, size=128)
        lq = lp + rng.normal(0.0, 0.4, size=128)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        q = np.exp(lq - lq.max())
        q /= q.sum()
        a1 = float(np.sum(np.minimum(p, q)))
        qi, a2, _ = truncated_lp_two_draft_marginal(p, q)
        assert np.isclose(np.sum(qi), 1.0, atol=1e-9)
        assert a2 >= a1 - 1e-12


def test_normalized_vsd_em_loss_monotonic_on_drift() -> None:
    # Strongly drifted draft MUST have strictly higher loss than aligned draft!
    target = np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    aligned = np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    drifted = np.array([[0.0, 10.0, 0.0, 0.0]], dtype=np.float64)

    loss_aligned, a_aligned = vsd_em_loss_numpy(target, aligned, top_k=4)
    loss_drifted, a_drifted = vsd_em_loss_numpy(target, drifted, top_k=4)
    assert a_aligned > 0.999 and a_drifted < 0.01
    assert loss_drifted > loss_aligned * 10.0

    audit_bad = audit_mtp_draft_drift(target, drifted, draft_len=4, top_k=4)
    audit_good = audit_mtp_draft_drift(target, aligned, draft_len=4, top_k=4)
    assert audit_bad.needs_alignment is True
    assert audit_good.needs_alignment is False
    assert expected_tokens_per_step(0.5, draft_len=4) == pytest.approx(1.9375)


def test_torch_bf16_fingerprint_and_vsd_step() -> None:
    torch = pytest.importorskip("torch")
    bf16_t = torch.randn((8, 8), dtype=torch.bfloat16)
    fp1 = fingerprint_frozen_backbone({"model.layers.0.weight": bf16_t})
    bf16_t[0, 0] = bf16_t[0, 0] + torch.tensor(1.0, dtype=torch.bfloat16)
    fp2 = fingerprint_frozen_backbone({"model.layers.0.weight": bf16_t})
    with pytest.raises(RuntimeError, match="drifted"):
        verify_backbone_unchanged(fp1, fp2)

    target_logits = torch.randn((4, 64))
    draft_logits = (target_logits + 0.8 * torch.randn((4, 64))).detach().requires_grad_(True)
    loss, alpha1 = run_vsd_em_step_torch(target_logits, draft_logits, top_k=32)
    assert torch.isfinite(loss)
    assert 0.0 <= alpha1 <= 1.0
    loss.backward()
    assert draft_logits.grad is not None and torch.all(torch.isfinite(draft_logits.grad))
