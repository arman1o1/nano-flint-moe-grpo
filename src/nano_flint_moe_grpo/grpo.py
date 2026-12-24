"""Fused log-probability computation, GRPO objective, and two-stage training loops."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nano_flint_moe_grpo.config import GRPOConfig, NanoFlintConfig, WarmupConfig
from nano_flint_moe_grpo.moe import collect_moe_aux_metrics
from nano_flint_moe_grpo.prompts import (
    build_warmup_example,
    extract_python_code,
    format_mbpp_turn1_prompt,
    format_mbpp_turn2_reflexion_prompt,
)
from nano_flint_moe_grpo.rollout_scoring import verify_batch_rollouts_parallel, verify_code_rollout


def compute_completion_logprobs_fused(
    model: nn.Module,
    ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token completion log-probabilities using fused cross-entropy."""
    if prompt_len < 1 or prompt_len >= ids.size(1):
        raise ValueError(
            f"prompt_len ({prompt_len}) must be in [1, seq_len - 1] (seq_len={ids.size(1)})"
        )
    logits: torch.Tensor = model(input_ids=ids).logits[:, :-1, :]
    targets = ids[:, 1:]
    log_probs = -F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape(ids.size(0), -1)
    return log_probs[:, prompt_len - 1 :]


def compute_group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    *,
    device: torch.device | None = None,
    std_floor: float = 1e-4,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, float, float]:
    """Compute NaN-safe group-normalized advantages for GRPO."""
    reward_tensor = (
        rewards.to(dtype=torch.float32, device=device)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(list(rewards), dtype=torch.float32, device=device)
    )
    if reward_tensor.numel() == 0:
        raise ValueError("rewards must be non-empty")

    if not torch.all(torch.isfinite(reward_tensor)):
        return torch.zeros_like(reward_tensor), 0.0, 0.0

    r_mean = float(reward_tensor.mean().item())
    if reward_tensor.numel() <= 1:
        return torch.zeros_like(reward_tensor), r_mean, 0.0

    r_std = float(reward_tensor.std(unbiased=False).item())
    if r_std < std_floor:
        return torch.zeros_like(reward_tensor), r_mean, r_std
    advantages = (reward_tensor - r_mean) / (r_std + eps)
    return advantages, r_mean, r_std


def compute_grpo_token_loss(
    policy_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    kl_beta: float = 0.04,
    clip_low: float = 0.8,
    clip_high: float = 1.2,
    log_ratio_clamp: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sequence-averaged clipped GRPO policy loss + Schulman KL penalty.

    Returns ``(seq_loss_sum, masked_kl_sum)`` where ``seq_loss_sum`` is summed over the
    micro-batch dimension and ready to be divided by ``group_size``.
    """
    log_ratio = policy_logprobs - ref_logprobs
    clamped_log_ratio = torch.clamp(log_ratio, -log_ratio_clamp, log_ratio_clamp)
    ratio = torch.exp(clamped_log_ratio)
    kl = (torch.exp(-clamped_log_ratio) - 1.0) + clamped_log_ratio

    adv_expanded = advantages.unsqueeze(-1) if advantages.ndim == 1 else advantages
    pg_loss_unclipped = -adv_expanded * ratio
    pg_loss_clipped = -adv_expanded * torch.clamp(ratio, clip_low, clip_high)
    pg_loss = torch.max(pg_loss_unclipped, pg_loss_clipped)

    token_loss = (pg_loss + kl_beta * kl) * mask
    seq_loss = (token_loss.sum(dim=-1) / (mask.sum(dim=-1) + 1e-6)).sum()
    masked_kl_sum = (kl * mask).sum()
    return seq_loss, masked_kl_sum


def corrupt_reference_code(reference_code: str) -> str:
    """Synthesize a syntactically valid failing candidate when the probe rollout already passed."""
    code_lines = reference_code.strip().splitlines()
    if len(code_lines) > 2:
        last_line = code_lines[-1]
        if "return " in last_line:
            indent = last_line[: len(last_line) - len(last_line.lstrip())]
            code_lines[-1] = f"{indent}return None"
        else:
            code_lines.append("    return None")
        return "\n".join(code_lines)
    return "def solution(*args):\n    return None"


def _build_completion_mask(
    comp_ids: torch.Tensor,
    pad_token_id: int | None,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Build a float mask excluding padding while preserving the first EOS token when pad==eos."""
    if pad_token_id is None:
        return torch.ones_like(comp_ids, dtype=torch.float32)
    if eos_token_id is not None and pad_token_id == eos_token_id:
        is_eos = (comp_ids == eos_token_id).long()
        return ((is_eos.cumsum(dim=-1) - is_eos) == 0).float()
    return (comp_ids != pad_token_id).float()


def run_warmup_stage(
    model: nn.Module,
    tokenizer: Any,
    train_data: Sequence[Mapping[str, Any]],
    moe_cfg: NanoFlintConfig,
    warmup_cfg: WarmupConfig,
    device: torch.device,
) -> list[dict[str, float]]:
    """Run Stage 1 alternating Turn 1 / Turn 2 MoE router & format warm-up."""
    if not train_data or warmup_cfg.steps == 0:
        return []

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=warmup_cfg.learning_rate,
        weight_decay=warmup_cfg.weight_decay,
    )
    model.train()
    history: list[dict[str, float]] = []
    eos_token = str(getattr(tokenizer, "eos_token", "") or "")

    for step in range(1, warmup_cfg.steps + 1):
        item = train_data[(step - 1) % len(train_data)]
        prompt_str, target_str = build_warmup_example(
            tokenizer,
            item,
            is_repair=(step % 2 == 0),
            eos_token=eos_token,
        )
        full_ids = tokenizer(
            prompt_str + target_str,
            return_tensors="pt",
            truncation=True,
            max_length=warmup_cfg.max_length,
        ).input_ids.to(device)
        prompt_len = int(tokenizer(prompt_str, return_tensors="pt").input_ids.size(1))

        if prompt_len >= full_ids.size(1):
            continue

        labels = full_ids.clone()
        labels[:, :prompt_len] = -100

        outputs = model(input_ids=full_ids, labels=labels)
        z_loss, mean_entropy, load_imbalance = collect_moe_aux_metrics(
            model, num_dense_layers=moe_cfg.num_dense_layers
        )
        loss = outputs.loss + moe_cfg.router_z_loss_coef * z_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), warmup_cfg.grad_clip_norm)
        optimizer.step()

        entry = {
            "step": float(step),
            "ce_loss": float(outputs.loss.item()),
            "z_loss": float(z_loss.item()),
            "entropy": float(mean_entropy),
            "load_imbalance": float(load_imbalance),
        }
        history.append(entry)

        if step % warmup_cfg.log_every == 0 or step == warmup_cfg.steps:
            print(
                f"[Warm-Up {step:02d}/{warmup_cfg.steps}] CE Loss: {entry['ce_loss']:.4f} | "
                f"Z-Loss: {entry['z_loss']:.4f} | Router Entropy: {entry['entropy']:.2f} | "
                f"Load Skew: {entry['load_imbalance']:.2f}x"
            )

    return history


def run_grpo_stage(
    model: Any,
    tokenizer: Any,
    train_data: Sequence[Mapping[str, Any]],
    moe_cfg: NanoFlintConfig,
    grpo_cfg: GRPOConfig,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run Stage 2 dynamic multi-turn Reflexion-CoT GRPO optimization."""
    if not train_data or grpo_cfg.steps == 0:
        return []

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=grpo_cfg.learning_rate,
        weight_decay=grpo_cfg.weight_decay,
    )
    grpo_history: list[dict[str, Any]] = []
    num_micro_batches = (
        grpo_cfg.group_size + grpo_cfg.micro_batch_size - 1
    ) // grpo_cfg.micro_batch_size

    for step in range(1, grpo_cfg.steps + 1):
        t0_step = time.perf_counter()
        item = train_data[(step - 1) % len(train_data)]
        is_repair_step = (step % 2 == 0) and (step > grpo_cfg.repair_start_step)
        baseline_pr = 0.0

        if not is_repair_step:
            prompt_str = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
        else:
            model.eval()
            p_probe = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
            probe_inputs = tokenizer(p_probe, return_tensors="pt").to(device)
            with torch.no_grad():
                probe_out = model.generate(
                    **probe_inputs,
                    max_new_tokens=grpo_cfg.probe_max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            probe_comp = tokenizer.decode(
                probe_out[0, probe_inputs.input_ids.size(1) :],
                skip_special_tokens=True,
            )
            probe_res = verify_code_rollout(
                probe_comp,
                item["test_list"],
                timeout_sec=grpo_cfg.timeout_sec,
                is_repair=False,
            )

            sample_assert = item["test_list"][0] if item["test_list"] else "unit test"
            if probe_res["passed_all"] == 0.0:
                failing_code = (
                    extract_python_code(probe_comp) or "def solution(*args):\n    return None"
                )
                err_msg = probe_res["error_trace"] or f"{sample_assert} failed with AssertionError"
                baseline_pr = probe_res["pass_rate"]
            else:
                failing_code = corrupt_reference_code(str(item["code"]))
                err_msg = (
                    f"{sample_assert} failed with AssertionError: expected different return value"
                )
                baseline_pr = 0.0

            prompt_str = format_mbpp_turn2_reflexion_prompt(
                tokenizer,
                item["prompt"],
                item["test_list"],
                failing_code,
                err_msg,
            )

        prompt_inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
        prompt_len = int(prompt_inputs.input_ids.size(1))

        model.eval()
        with torch.no_grad():
            gen_max_tokens = (
                grpo_cfg.turn2_max_new_tokens if is_repair_step else grpo_cfg.turn1_max_new_tokens
            )
            gen_ids = model.generate(
                input_ids=prompt_inputs.input_ids.repeat(grpo_cfg.group_size, 1),
                attention_mask=prompt_inputs.attention_mask.repeat(grpo_cfg.group_size, 1),
                max_new_tokens=gen_max_tokens,
                do_sample=True,
                temperature=grpo_cfg.temperature,
                top_p=grpo_cfg.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            ref_lp_chunks = []
            for c_start in range(0, grpo_cfg.group_size, grpo_cfg.micro_batch_size):
                c_ids = gen_ids[c_start : c_start + grpo_cfg.micro_batch_size]
                ref_lp_chunks.append(
                    compute_completion_logprobs_fused(model, c_ids, prompt_len).detach()
                )
            ref_logprobs = torch.cat(ref_lp_chunks, dim=0)

        comp_texts = [
            tokenizer.decode(gen_ids[g, prompt_len:], skip_special_tokens=True)
            for g in range(grpo_cfg.group_size)
        ]
        metrics_list = verify_batch_rollouts_parallel(
            comp_texts,
            item["test_list"],
            timeout_sec=grpo_cfg.timeout_sec,
            is_repair=is_repair_step,
            baseline_pass_rate=baseline_pr,
        )
        rewards = [m["reward"] for m in metrics_list]
        group_pass = [m["passed_all"] for m in metrics_list]
        pass_rates = [m["pass_rate"] for m in metrics_list]

        advantages, r_mean, _ = compute_group_advantages(rewards, device=device)

        model.train()
        optimizer.zero_grad()

        accum_policy_loss = 0.0
        accum_z_loss = 0.0
        accum_kl = 0.0
        total_valid_tokens = 0.0
        last_entropy = 0.0
        last_imbalance = 1.0

        for c_start in range(0, grpo_cfg.group_size, grpo_cfg.micro_batch_size):
            c_slice = slice(c_start, c_start + grpo_cfg.micro_batch_size)
            c_ids = gen_ids[c_slice]
            c_ref_lp = ref_logprobs[c_slice]
            c_adv = advantages[c_slice]

            c_pol_lp = compute_completion_logprobs_fused(model, c_ids, prompt_len)
            c_comp_ids = c_ids[:, prompt_len:]
            c_mask = _build_completion_mask(
                c_comp_ids,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            c_seq_loss, c_masked_kl = compute_grpo_token_loss(
                c_pol_lp,
                c_ref_lp,
                c_adv,
                c_mask,
                kl_beta=grpo_cfg.kl_beta,
                clip_low=grpo_cfg.clip_low,
                clip_high=grpo_cfg.clip_high,
            )
            c_z_loss, c_ent, c_imb = collect_moe_aux_metrics(
                model, num_dense_layers=moe_cfg.num_dense_layers
            )

            micro_loss = (c_seq_loss / grpo_cfg.group_size) + (
                moe_cfg.router_z_loss_coef * c_z_loss / num_micro_batches
            )
            micro_loss.backward()

            accum_policy_loss += float((c_seq_loss / grpo_cfg.group_size).item())
            accum_z_loss += float(c_z_loss.item()) / num_micro_batches
            accum_kl += float(c_masked_kl.item())
            total_valid_tokens += float(c_mask.sum().item())
            last_entropy = c_ent
            last_imbalance = c_imb

        torch.nn.utils.clip_grad_norm_(model.parameters(), grpo_cfg.grad_clip_norm)
        optimizer.step()

        step_elapsed = time.perf_counter() - t0_step
        mean_kl = accum_kl / max(1.0, total_valid_tokens)

        grpo_history.append(
            {
                "step": step,
                "is_repair": is_repair_step,
                "mean_reward": r_mean,
                "group_pass": max(group_pass),
                "mean_pass_rate": sum(pass_rates) / len(pass_rates),
                "kl": mean_kl,
                "policy_loss": accum_policy_loss,
                "z_loss": accum_z_loss,
                "entropy": last_entropy,
                "load_imbalance": last_imbalance,
                "step_time_sec": step_elapsed,
            }
        )

        if step % grpo_cfg.log_every == 0 or step == grpo_cfg.steps:
            recent = grpo_history[-grpo_cfg.log_every :]
            avg_r = sum(h["mean_reward"] for h in recent) / len(recent)
            avg_p = 100.0 * sum(h["group_pass"] for h in recent) / len(recent)
            avg_pr = 100.0 * sum(h["mean_pass_rate"] for h in recent) / len(recent)
            print(
                f"[GRPO {step:02d}/{grpo_cfg.steps}] Mean Reward: {avg_r:.3f} | "
                f"Group Pass@{grpo_cfg.group_size}: {avg_p:.1f}% | "
                f"Assertion Pass: {avg_pr:.1f}% | KL: {mean_kl:.4f} | "
                f"Router Entropy: {last_entropy:.2f}"
            )

    return grpo_history
