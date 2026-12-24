"""Configuration dataclasses and hardware/seeding helpers for Nano-Flint MoE."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


@dataclass
class NanoFlintConfig:
    """Architecture hyperparameters for sparse MoE upcycling."""

    base_model_id: str = BASE_MODEL_ID
    num_dense_layers: int = 2
    num_routed_experts: int = 8
    top_k: int = 2
    expert_rank_bottleneck: int = 128
    adapter_scale: float = 0.5
    upcycle_noise_std: float = 0.005
    bias_update_rate: float = 0.001
    router_z_loss_coef: float = 1e-3

    def __post_init__(self) -> None:
        if self.num_dense_layers < 0:
            raise ValueError("num_dense_layers must be >= 0")
        if self.num_routed_experts < 1:
            raise ValueError("num_routed_experts must be >= 1")
        if not (1 <= self.top_k <= self.num_routed_experts):
            raise ValueError("top_k must be between 1 and num_routed_experts")
        if self.expert_rank_bottleneck < 1:
            raise ValueError("expert_rank_bottleneck must be >= 1")
        if self.upcycle_noise_std < 0.0:
            raise ValueError("upcycle_noise_std must be >= 0.0")
        if self.bias_update_rate < 0.0:
            raise ValueError("bias_update_rate must be >= 0.0")
        if self.router_z_loss_coef < 0.0:
            raise ValueError("router_z_loss_coef must be >= 0.0")

    @property
    def expert_Rank_bottleneck(self) -> int:
        """Backward-compatible alias for ``expert_rank_bottleneck``."""
        return self.expert_rank_bottleneck


@dataclass
class WarmupConfig:
    """Hyperparameters for Stage 1 router & format warm-up."""

    steps: int = 50
    learning_rate: float = 8e-5
    weight_decay: float = 0.01
    max_length: int = 768
    grad_clip_norm: float = 1.0
    log_every: int = 20

    def __post_init__(self) -> None:
        if self.steps < 0:
            raise ValueError("steps must be >= 0")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be a finite number > 0")
        if self.max_length < 16:
            raise ValueError("max_length must be >= 16")
        if self.log_every < 1:
            raise ValueError("log_every must be >= 1")


@dataclass
class GRPOConfig:
    """Hyperparameters for Stage 2 Reflexion-CoT GRPO training."""

    steps: int = 45
    group_size: int = 6
    micro_batch_size: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    kl_beta: float = 0.04
    clip_low: float = 0.8
    clip_high: float = 1.2
    temperature: float = 0.85
    top_p: float = 0.95
    turn1_max_new_tokens: int = 256
    turn2_max_new_tokens: int = 384
    probe_max_new_tokens: int = 220
    repair_start_step: int = 4
    grad_clip_norm: float = 1.0
    timeout_sec: float = 2.0
    log_every: int = 10

    def __post_init__(self) -> None:
        if self.steps < 0:
            raise ValueError("steps must be >= 0")
        if self.group_size < 1:
            raise ValueError("group_size must be >= 1")
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be a finite number > 0")
        if not math.isfinite(self.kl_beta) or self.kl_beta < 0.0:
            raise ValueError("kl_beta must be a finite number >= 0.0")
        if not (0.0 < self.clip_low <= 1.0 <= self.clip_high):
            raise ValueError("Expected 0 < clip_low <= 1.0 <= clip_high")
        if not math.isfinite(self.timeout_sec) or self.timeout_sec <= 0.0:
            raise ValueError("timeout_sec must be a finite number > 0")
        if self.log_every < 1:
            raise ValueError("log_every must be >= 1")


@dataclass
class EvalConfig:
    """Hyperparameters for two-turn Reflexion evaluation."""

    max_samples: int = 150
    turn1_max_new_tokens: int = 256
    turn2_max_new_tokens: int = 384
    timeout_sec: float = 2.0
    log_every: int = 10

    def __post_init__(self) -> None:
        if self.max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        if not math.isfinite(self.timeout_sec) or self.timeout_sec <= 0.0:
            raise ValueError("timeout_sec must be a finite number > 0")
        if self.log_every < 1:
            raise ValueError("log_every must be >= 1")


@dataclass
class PipelineConfig:
    """End-to-end training and evaluation pipeline configuration."""

    seed: int = 42
    output_dir: Path = field(default_factory=lambda: Path("outputs/nano_flint_release"))
    device: str = "auto"
    dtype: str = "auto"
    dataset_name: str = "google-research-datasets/mbpp"
    dataset_config: str = "sanitized"
    moe: NanoFlintConfig = field(default_factory=NanoFlintConfig)
    warmup: WarmupConfig = field(default_factory=WarmupConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve target torch device from 'auto' or an explicit device string."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_torch_dtype(dtype: str = "auto", device: torch.device | None = None) -> torch.dtype:
    """Resolve a hardware-safe torch dtype ('auto', 'bf16', 'fp16', or 'fp32')."""
    normalized = dtype.lower().strip()
    explicit: dict[str, torch.dtype] = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized in explicit:
        return explicit[normalized]
    if normalized != "auto":
        raise ValueError(f"Unsupported dtype: {dtype!r}. Expected auto, bf16, fp16, or fp32.")

    target_device = device or resolve_device("auto")
    if target_device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32
