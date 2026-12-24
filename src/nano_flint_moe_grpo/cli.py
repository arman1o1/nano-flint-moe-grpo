"""Command-line interface for Nano-Flint MoE training, auditing, verification, and plotting."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from nano_flint_moe_grpo import __version__
from nano_flint_moe_grpo.charts import (
    compute_router_load_stats,
    generate_architecture_diagram,
    generate_telemetry_charts,
)
from nano_flint_moe_grpo.config import (
    BASE_MODEL_ID,
    EvalConfig,
    GRPOConfig,
    NanoFlintConfig,
    PipelineConfig,
    WarmupConfig,
)
from nano_flint_moe_grpo.eval import run_full_pipeline
from nano_flint_moe_grpo.rollout_scoring import verify_code_rollout


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nano-flint",
        description="Nano-Flint 7B MoE sparse upcycling, Reflexion-CoT GRPO, and audit CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # audit-summary
    p_audit = sub.add_parser(
        "audit-summary",
        help="Summarize audited head-to-head JSON logs and router load telemetry.",
    )
    p_audit.add_argument(
        "--results-dir",
        type=Path,
        default=Path("colab_out_7b"),
        help="Directory containing audited JSON artifacts (default: colab_out_7b).",
    )

    # charts
    p_charts = sub.add_parser(
        "charts",
        help="Regenerate the 4-panel diagnostic telemetry figure from audited JSON logs.",
    )
    p_charts.add_argument(
        "--results-dir",
        type=Path,
        default=Path("colab_out_7b"),
        help="Directory containing audited JSON artifacts (default: colab_out_7b).",
    )
    p_charts.add_argument(
        "--output",
        type=Path,
        default=Path("eval_runtime_charts_7b.png"),
        help="Output PNG path (default: eval_runtime_charts_7b.png).",
    )
    p_charts.add_argument("--dpi", type=int, default=200, help="Output image DPI (default: 200).")

    # diagram
    p_diag = sub.add_parser(
        "diagram",
        help="Regenerate the Nano-Flint 7B Sparse MoE architecture diagram PNG.",
    )
    p_diag.add_argument(
        "--output",
        type=Path,
        default=Path("architecture_diagram.png"),
        help="Output PNG path (default: architecture_diagram.png).",
    )
    p_diag.add_argument("--dpi", type=int, default=220, help="Output image DPI (default: 220).")

    # verify-demo
    p_verify = sub.add_parser(
        "verify-demo",
        help="Run a timeout-bounded isolated-mode (-I) subprocess check on a sample completion.",
    )
    p_verify.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="Per-rollout execution timeout in seconds (default: 2.0).",
    )

    # train
    p_train = sub.add_parser(
        "train",
        help="Run the full baseline eval, MoE upcycling, Warm-Up, GRPO, and post-train eval pipeline.",
    )
    p_train.add_argument("--model-id", type=str, default=BASE_MODEL_ID)
    p_train.add_argument("--output-dir", type=Path, default=Path("outputs/nano_flint_release"))
    p_train.add_argument("--device", type=str, default="auto")
    p_train.add_argument("--dtype", type=str, default="auto")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--num-dense-layers", type=int, default=2)
    p_train.add_argument("--num-experts", type=int, default=8)
    p_train.add_argument("--top-k", type=int, default=2)
    p_train.add_argument("--rank", type=int, default=128)
    p_train.add_argument("--warmup-steps", type=int, default=50)
    p_train.add_argument("--grpo-steps", type=int, default=45)
    p_train.add_argument("--group-size", type=int, default=6)
    p_train.add_argument("--max-eval-samples", type=int, default=150)

    return parser


def _cmd_audit_summary(results_dir: Path) -> int:
    h2h = json.loads((results_dir / "head_to_head_results.json").read_text(encoding="utf-8"))
    base_eval = json.loads((results_dir / "base_eval_history.json").read_text(encoding="utf-8"))
    flint_eval = json.loads((results_dir / "flint_eval_history.json").read_text(encoding="utf-8"))
    if len(base_eval) != len(flint_eval):
        raise ValueError(
            f"Eval history length mismatch: base={len(base_eval)}, nano_flint={len(flint_eval)}"
        )
    router_telemetry = json.loads(
        (results_dir / "router_telemetry.json").read_text(encoding="utf-8")
    )
    router_stats = compute_router_load_stats(router_telemetry)

    summary = {
        "samples_evaluated": len(base_eval),
        "turn1_solved": {
            "base": int(sum(r["turn1_pass"] for r in base_eval)),
            "nano_flint": int(sum(r["turn1_pass"] for r in flint_eval)),
        },
        "final_solved": {
            "base": int(sum(r["final_pass"] for r in base_eval)),
            "nano_flint": int(sum(r["final_pass"] for r in flint_eval)),
        },
        "head_to_head": h2h,
        "router_telemetry_summary": router_stats,
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


def _cmd_verify_demo(timeout_sec: float) -> int:
    sample_completion = (
        "<think>\n"
        "We compute the greatest common divisor using Python's built-in math.gcd "
        "to handle zero and negative integer inputs cleanly.\n"
        "</think>\n"
        "```python\n"
        "import math\n\n"
        "def compute_gcd(a, b):\n"
        "    return math.gcd(a, b)\n"
        "```"
    )
    assertions = [
        "assert compute_gcd(12, 18) == 6",
        "assert compute_gcd(7, 13) == 1",
        "assert compute_gcd(0, 5) == 5",
    ]
    result = verify_code_rollout(sample_completion, assertions, timeout_sec=timeout_sec)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed_all"] == 1.0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``nano-flint`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit-summary":
        return _cmd_audit_summary(args.results_dir)

    if args.command == "charts":
        if args.dpi < 1:
            parser.error("--dpi must be >= 1")
        saved = generate_telemetry_charts(
            results_dir=args.results_dir,
            output_paths=[args.output],
            dpi=args.dpi,
        )
        print(f"Saved telemetry chart to {saved[0]}")
        return 0

    if args.command == "diagram":
        if args.dpi < 1:
            parser.error("--dpi must be >= 1")
        saved_path = generate_architecture_diagram(output_path=args.output, dpi=args.dpi)
        print(f"Saved architecture diagram to {saved_path}")
        return 0

    if args.command == "verify-demo":
        return _cmd_verify_demo(args.timeout)

    if args.command == "train":
        config = PipelineConfig(
            seed=args.seed,
            output_dir=args.output_dir,
            device=args.device,
            dtype=args.dtype,
            moe=NanoFlintConfig(
                base_model_id=args.model_id,
                num_dense_layers=args.num_dense_layers,
                num_routed_experts=args.num_experts,
                top_k=args.top_k,
                expert_rank_bottleneck=args.rank,
            ),
            warmup=WarmupConfig(steps=args.warmup_steps),
            grpo=GRPOConfig(steps=args.grpo_steps, group_size=args.group_size),
            evaluation=EvalConfig(max_samples=args.max_eval_samples),
        )
        run_full_pipeline(config)
        return 0

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
