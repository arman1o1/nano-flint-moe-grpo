"""Tests for sparse MoE upcycling, load-balancing router, and telemetry collectors."""

from __future__ import annotations

import torch
import torch.nn as nn

from nano_flint_moe_grpo.config import NanoFlintConfig, seed_everything
from nano_flint_moe_grpo.moe import (
    FlintSparseMoEMLP,
    LowRankExpertAdapter,
    accumulate_router_telemetry,
    collect_moe_aux_metrics,
    collect_router_telemetry,
    count_parameters,
    extract_moe_state_dict,
    upcycle_model,
)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.mlp: nn.Module = _TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _TinyBackbone(nn.Module):
    def __init__(self, num_layers: int, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_TinyLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )


class _TinyCausalModel(nn.Module):
    def __init__(
        self, num_layers: int = 4, hidden_size: int = 16, intermediate_size: int = 32
    ) -> None:
        super().__init__()
        self.model = _TinyBackbone(num_layers, hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_low_rank_expert_zero_init_is_identity_residual() -> None:
    adapter = LowRankExpertAdapter(hidden_size=16, rank=4, scale=0.5)
    x = torch.randn(2, 5, 16)
    out = adapter(x)
    assert out.shape == x.shape
    assert torch.allclose(out, torch.zeros_like(x))


def test_sparse_upcycle_handles_small_intermediate_size_without_shape_error() -> None:
    """Regression test: modular strided slicing works even when intermediate_size < rank."""
    seed_everything(0)
    base_mlp = _TinySwiGLUMLP(hidden_size=16, intermediate_size=6)
    cfg = NanoFlintConfig(
        num_dense_layers=1,
        num_routed_experts=4,
        top_k=2,
        expert_rank_bottleneck=8,
    )
    moe = FlintSparseMoEMLP(base_mlp, cfg, layer_idx=1)
    x = torch.randn(2, 4, 16)
    out = moe(x)
    assert out.shape == x.shape
    assert torch.allclose(out, base_mlp(x), atol=1e-6)


def test_eval_mode_updates_expert_counts_without_mutating_bias() -> None:
    """Regression test: eval forward passes record router counts while keeping biases frozen."""
    seed_everything(1)
    base_mlp = _TinySwiGLUMLP(hidden_size=16, intermediate_size=32)
    cfg = NanoFlintConfig(
        num_dense_layers=0,
        num_routed_experts=4,
        top_k=2,
        expert_rank_bottleneck=8,
        bias_update_rate=0.05,
    )
    moe = FlintSparseMoEMLP(base_mlp, cfg, layer_idx=0)
    x = torch.randn(2, 6, 16)

    moe.eval()
    bias_before = moe.expert_bias.clone()
    _ = moe(x)
    assert torch.allclose(moe.expert_bias, bias_before)
    assert int(moe.last_expert_counts.sum().item()) == 2 * 6 * cfg.top_k

    moe.train()
    _ = moe(x)
    assert not torch.allclose(moe.expert_bias, bias_before)


def test_upcycle_model_freezing_metrics_and_telemetry() -> None:
    seed_everything(7)
    model = _TinyCausalModel(num_layers=4, hidden_size=16, intermediate_size=32)
    cfg = NanoFlintConfig(
        num_dense_layers=2,
        num_routed_experts=4,
        top_k=2,
        expert_rank_bottleneck=8,
    )
    upcycle_model(model, cfg, device=torch.device("cpu"))

    assert isinstance(model.model.layers[0].mlp, _TinySwiGLUMLP)
    assert isinstance(model.model.layers[1].mlp, _TinySwiGLUMLP)
    assert isinstance(model.model.layers[2].mlp, FlintSparseMoEMLP)
    assert isinstance(model.model.layers[3].mlp, FlintSparseMoEMLP)

    total, trainable = count_parameters(model)
    assert 0 < trainable < total

    x = torch.randn(2, 5, 16)
    out = model(x)
    assert out.shape == x.shape

    z_loss, mean_entropy, mean_imbalance = collect_moe_aux_metrics(model, num_dense_layers=2)
    assert z_loss.item() >= 0.0
    assert mean_entropy > 0.0
    assert mean_imbalance >= 1.0

    telemetry = collect_router_telemetry(model, num_dense_layers=2)
    assert set(telemetry.keys()) == {"layer_2", "layer_3"}
    assert sum(telemetry["layer_2"]["expert_counts"]) == 2 * 5 * cfg.top_k

    state = extract_moe_state_dict(model)
    assert len(state) > 0
    assert all("routed_experts" in k or "router" in k or "expert_bias" in k for k in state)


def test_accumulate_router_telemetry_aggregates_decode_steps_and_handles_empty_batch() -> None:
    """Regression test: eval telemetry accumulates across 1-token decode steps instead of overwriting."""
    seed_everything(3)
    model = _TinyCausalModel(num_layers=3, hidden_size=16, intermediate_size=32)
    cfg = NanoFlintConfig(
        num_dense_layers=1, num_routed_experts=4, top_k=2, expert_rank_bottleneck=8
    )
    upcycle_model(model, cfg, device=torch.device("cpu"))
    model.eval()

    with accumulate_router_telemetry(model, num_dense_layers=1):
        _ = model(torch.randn(1, 3, 16))
        _ = model(torch.randn(1, 1, 16))
        _ = model(torch.randn(1, 1, 16))
        _ = model(torch.randn(0, 2, 16))

    telemetry = collect_router_telemetry(model, num_dense_layers=1)
    assert sum(telemetry["layer_1"]["expert_counts"]) == 5 * cfg.top_k
    assert sum(telemetry["layer_2"]["expert_counts"]) == 5 * cfg.top_k

    # Outside context manager, eval passes overwrite again cleanly.
    _ = model(torch.randn(1, 2, 16))
    after = collect_router_telemetry(model, num_dense_layers=1)
    assert sum(after["layer_1"]["expert_counts"]) == 2 * cfg.top_k
