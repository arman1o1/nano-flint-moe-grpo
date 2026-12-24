"""Tests for configuration dataclasses and hardware/seeding helpers."""

from __future__ import annotations

import pytest
import torch

from nano_flint_moe_grpo.config import (
    EvalConfig,
    GRPOConfig,
    NanoFlintConfig,
    WarmupConfig,
    resolve_device,
    resolve_torch_dtype,
    seed_everything,
)


def test_nano_flint_config_defaults_and_legacy_alias() -> None:
    cfg = NanoFlintConfig()
    assert cfg.expert_rank_bottleneck == 128
    assert cfg.expert_Rank_bottleneck == 128
    assert cfg.num_routed_experts == 8
    assert cfg.top_k == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_dense_layers": -1},
        {"num_routed_experts": 0},
        {"num_routed_experts": 4, "top_k": 5},
        {"expert_rank_bottleneck": 0},
        {"upcycle_noise_std": -0.1},
        {"bias_update_rate": -0.1},
        {"router_z_loss_coef": -1.0},
    ],
)
def test_nano_flint_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        NanoFlintConfig(**kwargs)  # type: ignore[arg-type]


def test_subconfigs_validate_bounds() -> None:
    with pytest.raises(ValueError):
        WarmupConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        WarmupConfig(log_every=0)
    with pytest.raises(ValueError):
        WarmupConfig(learning_rate=float("nan"))
    with pytest.raises(ValueError):
        GRPOConfig(group_size=0)
    with pytest.raises(ValueError):
        GRPOConfig(clip_low=1.2, clip_high=0.8)
    with pytest.raises(ValueError):
        GRPOConfig(timeout_sec=0.0)
    with pytest.raises(ValueError):
        GRPOConfig(log_every=0)
    with pytest.raises(ValueError):
        GRPOConfig(kl_beta=float("inf"))
    with pytest.raises(ValueError):
        EvalConfig(max_samples=0)
    with pytest.raises(ValueError):
        EvalConfig(log_every=0)


def test_resolve_device_and_dtype_on_cpu() -> None:
    cpu = resolve_device("cpu")
    assert cpu == torch.device("cpu")
    assert resolve_torch_dtype("auto", device=cpu) == torch.float32
    assert resolve_torch_dtype("bf16", device=cpu) == torch.bfloat16
    assert resolve_torch_dtype("fp16", device=cpu) == torch.float16
    assert resolve_torch_dtype("fp32", device=cpu) == torch.float32
    with pytest.raises(ValueError):
        resolve_torch_dtype("int4", device=cpu)


def test_seed_everything_is_deterministic() -> None:
    seed_everything(123)
    a = torch.randn(4)
    seed_everything(123)
    b = torch.randn(4)
    assert torch.allclose(a, b)
