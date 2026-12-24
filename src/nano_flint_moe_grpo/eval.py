"""Two-turn Reflexion evaluation, head-to-head comparison, and full training pipeline."""

from __future__ import annotations

import inspect
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from nano_flint_moe_grpo.charts import generate_telemetry_charts
from nano_flint_moe_grpo.config import (
    EvalConfig,
    PipelineConfig,
    resolve_device,
    resolve_torch_dtype,
    seed_everything,
)
from nano_flint_moe_grpo.grpo import run_grpo_stage, run_warmup_stage
from nano_flint_moe_grpo.moe import (
    accumulate_router_telemetry,
    collect_router_telemetry,
    count_parameters,
    extract_moe_state_dict,
    upcycle_model,
)
from nano_flint_moe_grpo.prompts import (
    extract_python_code,
    format_mbpp_turn1_prompt,
    format_mbpp_turn2_reflexion_prompt,
)
from nano_flint_moe_grpo.rollout_scoring import verify_code_rollout


def summarize_eval_records(
    records: Sequence[Mapping[str, Any]], elapsed_sec: float
) -> dict[str, Any]:
    """Aggregate per-task Turn 1 / Turn 2 records into summary benchmark metrics."""
    n = len(records)
    if n == 0:
        raise ValueError("records must be non-empty")

    t1_passed = sum(float(r["turn1_pass"]) for r in records)
    final_passed = sum(float(r["final_pass"]) for r in records)
    t2_needed = sum(1 for r in records if r["t2_attempted"])
    t2_repaired = sum(float(r["turn2_repaired"]) for r in records)
    repair_rate = 100.0 * t2_repaired / max(1, t2_needed)

    return {
        "turn1_pass_at_1": round(100.0 * t1_passed / n, 2),
        "turn2_repair_rate": round(repair_rate, 2),
        "overall_pass_at_2": round(100.0 * final_passed / n, 2),
        "mean_final_assertion_rate": round(
            100.0 * sum(float(r["final_pass_rate"]) for r in records) / n, 2
        ),
        "syntax_valid_pct": round(100.0 * sum(float(r["final_syntax"]) for r in records) / n, 2),
        "samples_evaluated": n,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def build_head_to_head_comparison(
    base_summary: Mapping[str, Any],
    flint_summary: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Build a structured head-to-head comparison dict from base and trained summaries."""
    metric_keys = (
        "turn1_pass_at_1",
        "turn2_repair_rate",
        "overall_pass_at_2",
        "mean_final_assertion_rate",
        "syntax_valid_pct",
    )
    return {
        "base_model": {k: float(base_summary[k]) for k in metric_keys},
        "nano_flint_moe": {k: float(flint_summary[k]) for k in metric_keys},
        "net_improvements": {
            "turn1_delta": round(
                float(flint_summary["turn1_pass_at_1"]) - float(base_summary["turn1_pass_at_1"]), 2
            ),
            "repair_rate_delta": round(
                float(flint_summary["turn2_repair_rate"])
                - float(base_summary["turn2_repair_rate"]),
                2,
            ),
            "overall_pass_delta": round(
                float(flint_summary["overall_pass_at_2"])
                - float(base_summary["overall_pass_at_2"]),
                2,
            ),
            "assertion_rate_delta": round(
                float(flint_summary["mean_final_assertion_rate"])
                - float(base_summary["mean_final_assertion_rate"]),
                2,
            ),
            "syntax_valid_delta": round(
                float(flint_summary["syntax_valid_pct"]) - float(base_summary["syntax_valid_pct"]),
                2,
            ),
        },
    }


@torch.no_grad()
def run_evaluation_with_reflexion(
    model: Any,
    tokenizer: Any,
    eval_items: Sequence[Mapping[str, Any]],
    device: torch.device,
    eval_cfg: EvalConfig | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a causal LM on MBPP tasks with greedy Turn 1 + Turn 2 Reflexion repair."""
    cfg = eval_cfg or EvalConfig()
    model.eval()
    t_start = time.perf_counter()
    subset = eval_items[: cfg.max_samples]
    if not subset:
        raise ValueError("eval_items must be non-empty")
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(subset):
        p_t1 = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
        inputs_t1 = tokenizer(p_t1, return_tensors="pt").to(device)
        p_len_t1 = int(inputs_t1.input_ids.size(1))

        out_t1 = model.generate(
            **inputs_t1,
            max_new_tokens=cfg.turn1_max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        comp_t1 = tokenizer.decode(out_t1[0, p_len_t1:], skip_special_tokens=True)
        res_t1 = verify_code_rollout(
            comp_t1, item["test_list"], timeout_sec=cfg.timeout_sec, is_repair=False
        )

        t2_attempted = False
        repaired = 0.0

        if res_t1["passed_all"] == 1.0:
            final_pass = 1.0
            final_pass_rate = 1.0
            final_syntax = res_t1["syntax_ok"]
        else:
            t2_attempted = True
            failing_code = extract_python_code(comp_t1) or "def solution(*args):\n    pass"
            err_msg = res_t1["error_trace"] or "AssertionError: unit tests failed"
            p_t2 = format_mbpp_turn2_reflexion_prompt(
                tokenizer, item["prompt"], item["test_list"], failing_code, err_msg
            )
            inputs_t2 = tokenizer(p_t2, return_tensors="pt").to(device)
            p_len_t2 = int(inputs_t2.input_ids.size(1))

            out_t2 = model.generate(
                **inputs_t2,
                max_new_tokens=cfg.turn2_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            comp_t2 = tokenizer.decode(out_t2[0, p_len_t2:], skip_special_tokens=True)
            res_t2 = verify_code_rollout(
                comp_t2,
                item["test_list"],
                timeout_sec=cfg.timeout_sec,
                is_repair=True,
                baseline_pass_rate=res_t1["pass_rate"],
            )

            if res_t2["passed_all"] == 1.0:
                repaired = 1.0
                final_pass = 1.0
                final_pass_rate = 1.0
                final_syntax = res_t2["syntax_ok"]
            else:
                final_pass = 0.0
                final_pass_rate = max(res_t1["pass_rate"], res_t2["pass_rate"])
                final_syntax = max(res_t1["syntax_ok"], res_t2["syntax_ok"])

        records.append(
            {
                "task_idx": idx,
                "task_id": item.get("task_id", idx),
                "turn1_pass": res_t1["passed_all"],
                "turn1_pass_rate": res_t1["pass_rate"],
                "turn1_syntax": res_t1["syntax_ok"],
                "t2_attempted": t2_attempted,
                "turn2_repaired": repaired,
                "final_pass": final_pass,
                "final_pass_rate": final_pass_rate,
                "final_syntax": final_syntax,
            }
        )
        if (idx + 1) % cfg.log_every == 0 or idx == len(subset) - 1:
            t1_p = int(sum(r["turn1_pass"] for r in records))
            print(
                f"Evaluated {idx + 1}/{len(subset)} held-out tasks... "
                f"(Turn 1 Pass: {t1_p}/{len(records)})",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start
    return summarize_eval_records(records, elapsed), records


def _load_causal_lm(model_id: str, torch_dtype: torch.dtype, device: torch.device) -> Any:
    """Load an AutoModelForCausalLM compatible with Transformers v4 and v5 dtype kwargs."""
    from transformers import AutoModelForCausalLM

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    dtype_kwarg = "dtype" if "dtype" in sig.parameters else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        **{dtype_kwarg: torch_dtype},
        device_map={"": device},
    )


def run_full_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Execute the full baseline eval, MoE upcycling, Warm-Up, GRPO, and post-train eval pipeline."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    seed_everything(config.seed)

    device = resolve_device(config.device)
    torch_dtype = resolve_torch_dtype(config.dtype, device=device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(
            f"[Hardware] GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | "
            f"Dtype: {torch_dtype}"
        )
    else:
        print(f"[Hardware] Device: {device} | Dtype: {torch_dtype}")

    from datasets import load_dataset
    from transformers import AutoTokenizer

    print(f"Loading tokenizer {config.moe.base_model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(config.moe.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading dataset {config.dataset_name} ({config.dataset_config})...")
    mbpp_ds = load_dataset(config.dataset_name, config.dataset_config)
    train_data = list(mbpp_ds["train"]) + list(mbpp_ds["validation"])
    test_data = list(mbpp_ds["test"])
    print(f"Loaded {len(train_data)} train items and {len(test_data)} test items.")

    print(
        f"\nRunning audited stock base model benchmark on "
        f"{min(config.evaluation.max_samples, len(test_data))} held-out tasks..."
    )
    base_model = _load_causal_lm(config.moe.base_model_id, torch_dtype, device).eval()
    base_summary, base_eval_history = run_evaluation_with_reflexion(
        base_model, tokenizer, test_data, device, eval_cfg=config.evaluation
    )
    print("\nStock Base Model Benchmark Results:")
    print(json.dumps(base_summary, indent=2))
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"\nUpcycling {config.moe.base_model_id} into Nano-Flint MoE "
        f"(Rank {config.moe.expert_rank_bottleneck}, {config.moe.num_routed_experts} Experts)..."
    )
    policy_model = _load_causal_lm(config.moe.base_model_id, torch_dtype, device)
    upcycle_model(policy_model, config.moe, device=device)
    total_params, trainable_params = count_parameters(policy_model)
    print(
        f"Upcycled Nano-Flint MoE: {total_params / 1e6:.2f}M total, "
        f"{trainable_params / 1e6:.2f}M trainable ({100.0 * trainable_params / total_params:.1f}%)"
    )

    print(f"\nStarting Stage 1: MoE Router Warm-Up ({config.warmup.steps} steps)...")
    run_warmup_stage(policy_model, tokenizer, train_data, config.moe, config.warmup, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"\nStarting Stage 2: Dynamic Reflexion-CoT GRPO "
        f"({config.grpo.steps} steps, G={config.grpo.group_size})..."
    )
    grpo_history = run_grpo_stage(
        policy_model, tokenizer, train_data, config.moe, config.grpo, device
    )

    print(
        f"\nRunning audited Nano-Flint MoE benchmark on "
        f"{min(config.evaluation.max_samples, len(test_data))} held-out tasks..."
    )
    with accumulate_router_telemetry(policy_model, num_dense_layers=config.moe.num_dense_layers):
        flint_summary, flint_eval_history = run_evaluation_with_reflexion(
            policy_model, tokenizer, test_data, device, eval_cfg=config.evaluation
        )
    print("\nNano-Flint MoE Benchmark Results:")
    print(json.dumps(flint_summary, indent=2, allow_nan=False))

    head_to_head = build_head_to_head_comparison(base_summary, flint_summary)
    router_telemetry = collect_router_telemetry(
        policy_model, num_dense_layers=config.moe.num_dense_layers
    )

    (out_dir / "head_to_head_results.json").write_text(
        json.dumps(head_to_head, indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "base_eval_history.json").write_text(
        json.dumps(base_eval_history, indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "flint_eval_history.json").write_text(
        json.dumps(flint_eval_history, indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "router_telemetry.json").write_text(
        json.dumps(router_telemetry, indent=2, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "training_history.json").write_text(
        json.dumps(grpo_history, indent=2, allow_nan=False), encoding="utf-8"
    )
    torch.save(extract_moe_state_dict(policy_model), out_dir / "nano_flint_moe_experts.pt")

    chart_path = out_dir / "eval_runtime_charts_7b.png"
    generate_telemetry_charts(
        results_dir=out_dir,
        output_paths=[chart_path],
        base_elapsed_sec=base_summary.get("elapsed_sec"),
        flint_elapsed_sec=flint_summary.get("elapsed_sec"),
    )
    print(f"\nAll artifacts saved to {out_dir}")
    return head_to_head
