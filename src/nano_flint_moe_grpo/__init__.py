"""Nano-Flint 7B MoE: Sparse Upcycling & Bounded-Horizon Reflexion-CoT GRPO."""

from nano_flint_moe_grpo.config import (
    BASE_MODEL_ID,
    EvalConfig,
    GRPOConfig,
    NanoFlintConfig,
    PipelineConfig,
    WarmupConfig,
    resolve_device,
    resolve_torch_dtype,
    seed_everything,
)
from nano_flint_moe_grpo.grpo import (
    compute_completion_logprobs_fused,
    compute_group_advantages,
    compute_grpo_token_loss,
)
from nano_flint_moe_grpo.moe import (
    FlintSparseMoEMLP,
    LowRankExpertAdapter,
    collect_moe_aux_metrics,
    collect_router_telemetry,
    count_parameters,
    extract_moe_state_dict,
    upcycle_model,
)
from nano_flint_moe_grpo.prompts import (
    SYSTEM_PROMPT,
    extract_fn_name,
    extract_python_code,
    format_mbpp_turn1_prompt,
    format_mbpp_turn2_reflexion_prompt,
)
from nano_flint_moe_grpo.rollout_scoring import (
    VerificationResult,
    verify_batch_rollouts_parallel,
    verify_code_rollout,
)

__version__ = "0.2.0"

__all__ = [
    "BASE_MODEL_ID",
    "EvalConfig",
    "FlintSparseMoEMLP",
    "GRPOConfig",
    "LowRankExpertAdapter",
    "NanoFlintConfig",
    "PipelineConfig",
    "SYSTEM_PROMPT",
    "VerificationResult",
    "WarmupConfig",
    "__version__",
    "collect_moe_aux_metrics",
    "collect_router_telemetry",
    "compute_completion_logprobs_fused",
    "compute_group_advantages",
    "compute_grpo_token_loss",
    "count_parameters",
    "extract_fn_name",
    "extract_moe_state_dict",
    "extract_python_code",
    "format_mbpp_turn1_prompt",
    "format_mbpp_turn2_reflexion_prompt",
    "resolve_device",
    "resolve_torch_dtype",
    "seed_everything",
    "upcycle_model",
    "verify_batch_rollouts_parallel",
    "verify_code_rollout",
]
