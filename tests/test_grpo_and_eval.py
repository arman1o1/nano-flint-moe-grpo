"""Tests for GRPO loss math, advantage normalization, and two-turn eval summaries."""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nano_flint_moe_grpo.eval import build_head_to_head_comparison, summarize_eval_records
from nano_flint_moe_grpo.grpo import (
    _build_completion_mask,
    compute_completion_logprobs_fused,
    compute_group_advantages,
    compute_grpo_token_loss,
    corrupt_reference_code,
)


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.head(self.embed(input_ids)))


def test_compute_completion_logprobs_fused_matches_explicit_log_softmax() -> None:
    torch.manual_seed(0)
    model = _TinyLM(vocab_size=24, hidden_size=8)
    ids = torch.randint(0, 24, (2, 7))
    prompt_len = 3

    fused = compute_completion_logprobs_fused(model, ids, prompt_len=prompt_len)
    logits = model(ids).logits[:, :-1, :].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    expected = torch.gather(log_probs, dim=-1, index=ids[:, 1:].unsqueeze(-1)).squeeze(-1)[
        :, prompt_len - 1 :
    ]

    assert fused.shape == (2, 4)
    assert torch.allclose(fused, expected, atol=1e-5)


def test_compute_group_advantages_nan_safe_for_single_and_constant_groups() -> None:
    """Regression test: G=1 and constant rewards must return finite zero advantages."""
    adv_single, mean_s, std_s = compute_group_advantages([1.5])
    assert torch.all(torch.isfinite(adv_single))
    assert adv_single.tolist() == [0.0]
    assert mean_s == pytest.approx(1.5)
    assert std_s == 0.0

    adv_const, _, _ = compute_group_advantages([2.0, 2.0, 2.0])
    assert adv_const.tolist() == [0.0, 0.0, 0.0]

    adv_norm, mean_n, std_n = compute_group_advantages([0.0, 1.0, 2.0])
    assert mean_n == pytest.approx(1.0)
    assert std_n > 0.0
    assert adv_norm[0] < 0 < adv_norm[2]

    adv_nan, mean_nan, std_nan = compute_group_advantages([1.0, float("nan"), 2.0])
    assert torch.all(torch.isfinite(adv_nan))
    assert adv_nan.tolist() == [0.0, 0.0, 0.0]
    assert mean_nan == 0.0 and std_nan == 0.0

    adv_inf, mean_inf, std_inf = compute_group_advantages([1.0, float("inf")])
    assert adv_inf.tolist() == [0.0, 0.0]
    assert mean_inf == 0.0 and std_inf == 0.0


def test_compute_grpo_token_loss_zero_kl_when_policy_equals_ref() -> None:
    lp = torch.tensor([[-1.0, -0.5, -0.2], [-0.8, -0.4, -0.1]], requires_grad=True)
    ref_lp = lp.detach().clone()
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    seq_loss, kl_sum = compute_grpo_token_loss(lp, ref_lp, advantages, mask, kl_beta=0.04)
    assert kl_sum.item() == pytest.approx(0.0, abs=1e-6)
    assert seq_loss.item() == pytest.approx(0.0, abs=1e-6)
    seq_loss.backward()
    assert lp.grad is not None
    assert lp.grad[0, 2].item() == pytest.approx(0.0, abs=1e-6)


def test_compute_grpo_token_loss_extreme_negative_log_ratio_is_finite() -> None:
    """Regression test: clamped KL avoids exp(+100) * 0.0 -> NaN on masked padding tokens."""
    lp = torch.tensor([[-100.0, -0.5]], requires_grad=True)
    ref_lp = torch.tensor([[0.0, -0.5]])
    advantages = torch.tensor([1.0])
    mask = torch.tensor([[0.0, 1.0]])

    seq_loss, kl_sum = compute_grpo_token_loss(lp, ref_lp, advantages, mask, kl_beta=0.04)
    assert torch.isfinite(seq_loss)
    assert torch.isfinite(kl_sum)
    seq_loss.backward()
    assert lp.grad is not None
    assert torch.all(torch.isfinite(lp.grad))
    assert lp.grad[0, 0].item() == 0.0


def test_build_completion_mask_handles_none_and_eos_padding() -> None:
    comp_ids = torch.tensor([[5, 6, 2, 2, 2]])
    assert _build_completion_mask(comp_ids, pad_token_id=None, eos_token_id=2).tolist() == [
        [1.0, 1.0, 1.0, 1.0, 1.0]
    ]
    assert _build_completion_mask(comp_ids, pad_token_id=2, eos_token_id=2).tolist() == [
        [1.0, 1.0, 1.0, 0.0, 0.0]
    ]
    assert _build_completion_mask(comp_ids, pad_token_id=9, eos_token_id=2).tolist() == [
        [1.0, 1.0, 1.0, 1.0, 1.0]
    ]


def test_corrupt_reference_code() -> None:
    code = "def f(x):\n    y = x + 1\n    return y"
    corrupted = corrupt_reference_code(code)
    ast.parse(corrupted)
    assert "return None" in corrupted
    assert "return None" in corrupt_reference_code("def f(x): return x")


def test_summarize_eval_records_and_head_to_head() -> None:
    base_records = [
        {
            "turn1_pass": 1.0,
            "t2_attempted": False,
            "turn2_repaired": 0.0,
            "final_pass": 1.0,
            "final_pass_rate": 1.0,
            "final_syntax": 1.0,
        },
        {
            "turn1_pass": 0.0,
            "t2_attempted": True,
            "turn2_repaired": 0.0,
            "final_pass": 0.0,
            "final_pass_rate": 0.5,
            "final_syntax": 1.0,
        },
    ]
    flint_records = [
        {
            "turn1_pass": 1.0,
            "t2_attempted": False,
            "turn2_repaired": 0.0,
            "final_pass": 1.0,
            "final_pass_rate": 1.0,
            "final_syntax": 1.0,
        },
        {
            "turn1_pass": 0.0,
            "t2_attempted": True,
            "turn2_repaired": 1.0,
            "final_pass": 1.0,
            "final_pass_rate": 1.0,
            "final_syntax": 1.0,
        },
    ]
    base_summary = summarize_eval_records(base_records, elapsed_sec=10.0)
    flint_summary = summarize_eval_records(flint_records, elapsed_sec=8.0)
    h2h = build_head_to_head_comparison(base_summary, flint_summary)

    assert base_summary["overall_pass_at_2"] == 50.0
    assert flint_summary["overall_pass_at_2"] == 100.0
    assert h2h["net_improvements"]["overall_pass_delta"] == 50.0
    assert h2h["net_improvements"]["repair_rate_delta"] == 100.0
