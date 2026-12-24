"""Sparse MoE upcycling modules, load-balancing router, and telemetry collectors."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_flint_moe_grpo.config import NanoFlintConfig


class LowRankExpertAdapter(nn.Module):
    """FP32 rank-r bottleneck adapter with zero-initialized up-projection."""

    def __init__(self, hidden_size: int, rank: int, scale: float = 0.125) -> None:
        super().__init__()
        self.scale = scale
        self.down_a = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        self.act = nn.SiLU()
        self.up_b = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.down_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.up_b(self.act(self.down_a(x.float()))) * self.scale
        return out.to(x.dtype)


class FlintSparseMoEMLP(nn.Module):
    """1 Frozen Shared SwiGLU Expert + N Routed Low-Rank Experts with aux-loss-free balancing."""

    expert_bias: torch.Tensor
    last_expert_counts: torch.Tensor
    last_z_loss: torch.Tensor

    def __init__(self, base_mlp: nn.Module, cfg: NanoFlintConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.shared_expert = base_mlp
        for param in self.shared_expert.parameters():
            param.requires_grad = False

        gate_proj = getattr(base_mlp, "gate_proj", None)
        if not isinstance(gate_proj, nn.Linear):
            raise TypeError(
                f"Expected base_mlp.gate_proj to be nn.Linear, got {type(gate_proj).__name__}"
            )
        hidden_size = gate_proj.in_features
        w_gate = gate_proj.weight.detach().float()

        self.router = nn.Linear(
            hidden_size, cfg.num_routed_experts, bias=False, dtype=torch.float32
        )
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        self.register_buffer(
            "expert_bias", torch.zeros(cfg.num_routed_experts, dtype=torch.float32)
        )
        self.register_buffer(
            "last_expert_counts", torch.zeros(cfg.num_routed_experts, dtype=torch.float32)
        )

        self.routed_experts = nn.ModuleList(
            [
                LowRankExpertAdapter(
                    hidden_size,
                    cfg.expert_rank_bottleneck,
                    scale=cfg.adapter_scale,
                )
                for _ in range(cfg.num_routed_experts)
            ]
        )
        self._sparse_upcycle_init(w_gate, cfg.upcycle_noise_std)
        self.last_z_loss = torch.tensor(0.0, device=w_gate.device, dtype=torch.float32)
        self.last_entropy: float = 0.0
        self._accumulate_counts: bool = False
        self._entropy_sum: float = 0.0
        self._entropy_steps: int = 0

    @torch.no_grad()
    def _sparse_upcycle_init(self, w_gate: torch.Tensor, noise_std: float) -> None:
        """Initialize each routed expert's down-projection from strided slices of ``gate_proj``."""
        rank = self.cfg.expert_rank_bottleneck
        num_rows = w_gate.size(0)
        step = max(1, num_rows // rank)
        base_offsets = torch.arange(rank, device=w_gate.device) * step

        for idx, expert in enumerate(self.routed_experts):
            assert isinstance(expert, LowRankExpertAdapter)
            indices = (idx + base_offsets) % num_rows
            slice_gate = w_gate[indices, :].clone()
            noise_a = torch.randn_like(slice_gate) * (slice_gate.std(unbiased=False) * noise_std)
            expert.down_a.weight.copy_(slice_gate + noise_a)
            nn.init.zeros_(expert.up_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_out: torch.Tensor = self.shared_expert(x)
        orig_shape = x.shape
        flat_x = x.reshape(-1, orig_shape[-1])
        if flat_x.size(0) == 0:
            return shared_out

        router_logits = self.router(flat_x.float())
        logsumexp = torch.logsumexp(router_logits, dim=-1)
        z_loss = torch.mean(logsumexp**2)
        self.last_z_loss = z_loss if self.training else z_loss.detach()

        probs = F.softmax(router_logits, dim=-1)
        with torch.no_grad():
            avg_probs = probs.mean(dim=0).clamp_min(1e-8)
            step_entropy = float(-torch.sum(avg_probs * torch.log(avg_probs)).item())
            if self._accumulate_counts:
                self._entropy_sum += step_entropy
                self._entropy_steps += 1
                self.last_entropy = self._entropy_sum / self._entropy_steps
            else:
                self.last_entropy = step_entropy

        biased_scores = probs + self.expert_bias.unsqueeze(0)
        _, topk_indices = torch.topk(biased_scores, k=self.cfg.top_k, dim=-1)
        topk_weights = torch.gather(probs, dim=-1, index=topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)
        topk_weights = topk_weights.to(flat_x.dtype)

        with torch.no_grad():
            one_hot = F.one_hot(topk_indices, num_classes=self.cfg.num_routed_experts).float()
            expert_load = one_hot.sum(dim=(0, 1))
            if self._accumulate_counts:
                self.last_expert_counts.add_(expert_load)
            else:
                self.last_expert_counts.copy_(expert_load)
            if self.training:
                target_load = flat_x.size(0) * (self.cfg.top_k / self.cfg.num_routed_experts)
                load_violation = target_load - expert_load
                self.expert_bias.add_(self.cfg.bias_update_rate * torch.sign(load_violation))

        routed_out = torch.zeros_like(flat_x)
        for e_idx, expert in enumerate(self.routed_experts):
            token_mask, k_pos = torch.where(topk_indices == e_idx)
            if token_mask.numel() > 0:
                selected_x = flat_x[token_mask]
                expert_y: torch.Tensor = expert(selected_x)
                weights = topk_weights[token_mask, k_pos].unsqueeze(-1)
                routed_out.index_add_(0, token_mask, expert_y * weights)

        return shared_out + routed_out.reshape(orig_shape)


def _get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve ``model.model.layers`` (Qwen2/Llama style) or ``model.layers``."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise AttributeError(
            "Model does not expose a ModuleList at model.layers or model.model.layers"
        )
    return layers


def upcycle_model(
    model: nn.Module,
    cfg: NanoFlintConfig,
    device: torch.device | None = None,
) -> nn.Module:
    """Freeze a dense causal LM and replace layers ``[num_dense_layers:]`` with :class:`FlintSparseMoEMLP`."""
    for param in model.parameters():
        param.requires_grad = False

    layers = _get_transformer_layers(model)
    if cfg.num_dense_layers >= len(layers):
        raise ValueError(
            f"num_dense_layers ({cfg.num_dense_layers}) must be < total layers ({len(layers)})"
        )

    for layer_idx in range(cfg.num_dense_layers, len(layers)):
        layer = layers[layer_idx]
        base_mlp = layer.mlp
        if not isinstance(base_mlp, nn.Module):
            raise TypeError(f"Expected layer {layer_idx} mlp to be nn.Module")
        moe = FlintSparseMoEMLP(base_mlp, cfg, layer_idx)
        if device is not None:
            moe.to(device)
        layer.mlp = moe

    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def collect_moe_aux_metrics(
    model: nn.Module,
    num_dense_layers: int = 2,
) -> tuple[torch.Tensor, float, float]:
    """Aggregate mean Z-loss, mean router entropy, and mean load imbalance across MoE layers."""
    layers = _get_transformer_layers(model)
    z_losses: list[torch.Tensor] = []
    entropies: list[float] = []
    imbalances: list[float] = []

    for layer in layers[num_dense_layers:]:
        moe = layer.mlp
        if not isinstance(moe, FlintSparseMoEMLP):
            continue
        z_losses.append(moe.last_z_loss)
        entropies.append(moe.last_entropy)
        counts = moe.last_expert_counts
        if counts.sum() > 0:
            imbalance = float((counts.max() / (counts.mean() + 1e-6)).item())
            imbalances.append(imbalance)

    if not z_losses:
        raise ValueError("No FlintSparseMoEMLP layers found in model")

    total_z_loss = torch.stack(z_losses).mean()
    mean_entropy = sum(entropies) / len(entropies)
    mean_imbalance = sum(imbalances) / len(imbalances) if imbalances else 1.0
    return total_z_loss, mean_entropy, mean_imbalance


@contextmanager
def accumulate_router_telemetry(model: nn.Module, num_dense_layers: int = 2) -> Iterator[None]:
    """Accumulate routed token counts and mean entropy across multi-step eval/generation passes."""
    layers = _get_transformer_layers(model)
    moe_layers: list[FlintSparseMoEMLP] = [
        layer.mlp for layer in layers[num_dense_layers:] if isinstance(layer.mlp, FlintSparseMoEMLP)
    ]
    for moe in moe_layers:
        moe.last_expert_counts.zero_()
        moe._entropy_sum = 0.0
        moe._entropy_steps = 0
        moe._accumulate_counts = True
    try:
        yield
    finally:
        for moe in moe_layers:
            moe._accumulate_counts = False


def collect_router_telemetry(
    model: nn.Module,
    num_dense_layers: int = 2,
) -> dict[str, dict[str, Any]]:
    """Collect per-layer router entropy, dynamic biases, and routed token counts."""
    layers = _get_transformer_layers(model)
    telemetry: dict[str, dict[str, Any]] = {}
    for idx in range(num_dense_layers, len(layers)):
        moe = layers[idx].mlp
        if not isinstance(moe, FlintSparseMoEMLP):
            continue
        telemetry[f"layer_{idx}"] = {
            "entropy": round(moe.last_entropy, 3),
            "expert_bias": [round(float(b), 4) for b in moe.expert_bias.detach().cpu().tolist()],
            "expert_counts": [int(c) for c in moe.last_expert_counts.detach().cpu().tolist()],
        }
    return telemetry


def extract_moe_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable MoE adapter and router tensors on CPU for lightweight checkpoints."""
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if "routed_experts" in key or "router" in key or "expert_bias" in key
    }
