"""Diagnostic telemetry chart and architecture diagram generators."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def moving_average(values: Sequence[float], window: int) -> np.ndarray:
    """Compute a simple moving average over ``values`` with guardrails for short inputs."""
    if not values or window < 1:
        return np.array([], dtype=np.float64)
    effective_window = min(window, len(values))
    arr = np.asarray(values, dtype=np.float64)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    return (cumsum[effective_window:] - cumsum[:-effective_window]) / float(effective_window)


def compute_router_load_stats(router_telemetry: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate routed token shares, mean entropy, max deviation, and dead expert count."""
    if not router_telemetry:
        raise ValueError("router_telemetry must be non-empty")

    first_layer = next(iter(router_telemetry.values()))
    num_experts = len(first_layer["expert_counts"])
    if num_experts == 0:
        raise ValueError("expert_counts must be non-empty")
    expert_totals = np.zeros(num_experts, dtype=np.float64)
    entropies: list[float] = []

    for data in router_telemetry.values():
        expert_totals += np.asarray(data["expert_counts"], dtype=np.float64)
        entropies.append(float(data["entropy"]))

    total_routed = float(np.sum(expert_totals))
    expert_pcts = (
        (expert_totals / total_routed) * 100.0
        if total_routed > 0
        else np.zeros(num_experts, dtype=np.float64)
    )
    target_pct = 100.0 / num_experts
    max_dev_pct = float(np.max(np.abs(expert_pcts - target_pct))) if total_routed > 0 else 0.0
    dead_experts = int(np.sum(expert_totals == 0))
    mean_entropy = float(np.mean(entropies)) if entropies else 0.0

    return {
        "num_layers": len(router_telemetry),
        "num_experts": num_experts,
        "total_routed_tokens": int(total_routed),
        "expert_pcts": [round(float(p), 2) for p in expert_pcts],
        "target_pct": round(target_pct, 2),
        "min_share_pct": round(float(np.min(expert_pcts)), 2),
        "max_share_pct": round(float(np.max(expert_pcts)), 2),
        "max_deviation_pct": round(max_dev_pct, 2),
        "mean_entropy": round(mean_entropy, 3),
        "max_entropy": round(math.log(num_experts), 3) if num_experts > 1 else 0.0,
        "dead_experts": dead_experts,
    }


def generate_telemetry_charts(
    results_dir: Path | str = Path("colab_out_7b"),
    output_paths: Sequence[Path | str] = (Path("eval_runtime_charts_7b.png"),),
    *,
    dpi: int = 200,
    base_elapsed_sec: float | None = None,
    flint_elapsed_sec: float | None = None,
) -> list[Path]:
    """Render the 4-panel Nano-Flint benchmark & router load telemetry figure from JSON logs."""
    base_dir = Path(results_dir)
    h2h = json.loads((base_dir / "head_to_head_results.json").read_text(encoding="utf-8"))
    base_eval = json.loads((base_dir / "base_eval_history.json").read_text(encoding="utf-8"))
    flint_eval = json.loads((base_dir / "flint_eval_history.json").read_text(encoding="utf-8"))
    grpo_history = json.loads((base_dir / "training_history.json").read_text(encoding="utf-8"))
    router_telemetry = json.loads((base_dir / "router_telemetry.json").read_text(encoding="utf-8"))
    if not base_eval or not flint_eval:
        raise ValueError("base_eval_history and flint_eval_history must be non-empty")
    if len(base_eval) != len(flint_eval):
        raise ValueError(
            f"Eval history length mismatch: base={len(base_eval)}, nano_flint={len(flint_eval)}"
        )

    style = (
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )
    plt.style.use(style)
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), dpi=dpi)

    base_color, base_edge = "#94a3b8", "#475569"
    flint_color, flint_edge = "#2563eb", "#1d4ed8"

    # Panel 1: Head-to-head clustered bar chart
    ax1 = axes[0, 0]
    n_samples = len(base_eval)
    categories = [
        "Turn 1 Pass@1\n(First-Shot)",
        "Overall Pass@2\n(After Reflexion)",
        "Mean Assertion\nPass Rate",
        "Python Syntax\nValidity",
    ]
    base_vals = [
        h2h["base_model"]["turn1_pass_at_1"],
        h2h["base_model"]["overall_pass_at_2"],
        h2h["base_model"]["mean_final_assertion_rate"],
        h2h["base_model"]["syntax_valid_pct"],
    ]
    flint_vals = [
        h2h["nano_flint_moe"]["turn1_pass_at_1"],
        h2h["nano_flint_moe"]["overall_pass_at_2"],
        h2h["nano_flint_moe"]["mean_final_assertion_rate"],
        h2h["nano_flint_moe"]["syntax_valid_pct"],
    ]

    x = np.arange(len(categories))
    width = 0.34
    b1 = ax1.bar(
        x - width / 2,
        base_vals,
        width,
        label="Stock Base (Qwen2.5-Coder-7B-Instruct)",
        color=base_color,
        edgecolor=base_edge,
        alpha=0.9,
        zorder=3,
    )
    b2 = ax1.bar(
        x + width / 2,
        flint_vals,
        width,
        label="Nano-Flint 7B MoE (Trained)",
        color=flint_color,
        edgecolor=flint_edge,
        alpha=0.95,
        zorder=3,
    )

    ax1.set_ylabel("Score / Success Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"Audited Head-to-Head Comparison ({n_samples} Held-Out MBPP Tasks)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 128)
    ax1.legend(loc="upper left", frameon=True, fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6, zorder=0)

    for bar in b1:
        y = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y + 1.2,
            f"{y:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#334155",
        )

    deltas = [
        h2h["net_improvements"]["turn1_delta"],
        h2h["net_improvements"]["overall_pass_delta"],
        h2h["net_improvements"]["assertion_rate_delta"],
        round(h2h["nano_flint_moe"]["syntax_valid_pct"] - h2h["base_model"]["syntax_valid_pct"], 1),
    ]
    for idx, bar in enumerate(b2):
        y = bar.get_height()
        d = deltas[idx]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y + 1.2,
            f"{y:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
        )
        badge_color = "#15803d" if d >= 0 else "#b91c1c"
        badge_bg = "#dcfce7" if d >= 0 else "#fee2e2"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y + 6.8,
            f"+{d:.1f}%" if d >= 0 else f"{d:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=badge_color,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": badge_bg,
                "edgecolor": badge_color,
                "alpha": 0.85,
                "linewidth": 0.8,
            },
        )

    base_t1_solved = int(sum(r["turn1_pass"] for r in base_eval))
    flint_t1_solved = int(sum(r["turn1_pass"] for r in flint_eval))
    base_final_solved = int(sum(r["final_pass"] for r in base_eval))
    flint_final_solved = int(sum(r["final_pass"] for r in flint_eval))
    summary_lines = [
        f"First-Shot Pass: {flint_t1_solved} vs {base_t1_solved} ({flint_t1_solved - base_t1_solved:+d} tasks)",
        f"Overall Solved: {flint_final_solved} vs {base_final_solved} ({flint_final_solved - base_final_solved:+d} tasks)",
    ]
    if base_elapsed_sec and flint_elapsed_sec and base_elapsed_sec > 0:
        pct_change = 100.0 * (flint_elapsed_sec - base_elapsed_sec) / base_elapsed_sec
        summary_lines.append(
            f"Eval Latency: {flint_elapsed_sec / 60:.1f}m vs {base_elapsed_sec / 60:.1f}m ({pct_change:+.1f}%)"
        )
    ax1.text(
        0.98,
        0.94,
        "\n".join(summary_lines),
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        fontfamily="monospace",
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
    )

    # Panel 2: GRPO dynamics
    ax2 = axes[0, 1]
    if grpo_history:
        steps = [int(h["step"]) for h in grpo_history]
        rewards = [float(h["mean_reward"]) for h in grpo_history]
        pass_rates = [100.0 * float(h["group_pass"]) for h in grpo_history]
        window = min(8, len(steps))
        ma_steps = steps[window - 1 :]
        ma_rewards = moving_average(rewards, window)
        ma_pass = moving_average(pass_rates, window)

        color_r = "#2563eb"
        ax2.plot(steps, rewards, alpha=0.22, color=color_r, label="Mean Reward (Raw)")
        ax2.plot(
            ma_steps,
            ma_rewards,
            color=color_r,
            linewidth=2.5,
            label=f"Mean Reward ({window}-step MA)",
        )
        ax2.set_xlabel("GRPO Optimization Step", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Mean Reward (max 3.10)", color=color_r, fontsize=11, fontweight="bold")
        ax2.tick_params(axis="y", labelcolor=color_r)
        ax2.set_ylim(0, 3.4)

        ax2_twin = ax2.twinx()
        color_p = "#16a34a"
        ax2_twin.plot(
            steps, pass_rates, alpha=0.22, color=color_p, linestyle="--", label="Group Pass (Raw)"
        )
        ax2_twin.plot(
            ma_steps,
            ma_pass,
            color=color_p,
            linewidth=2.5,
            label=f"Group Pass ({window}-step MA)",
        )
        ax2_twin.set_ylabel("Group Pass Rate (%)", color=color_p, fontsize=11, fontweight="bold")
        ax2_twin.tick_params(axis="y", labelcolor=color_p)
        ax2_twin.set_ylim(-5, 110)

        l1, lbl1 = ax2.get_legend_handles_labels()
        l2, lbl2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(l1 + l2, lbl1 + lbl2, loc="upper left", frameon=True, fontsize=9.5)
    ax2.set_title("Multi-Turn Reflexion-CoT GRPO Dynamics", fontsize=13, fontweight="bold", pad=12)
    ax2.grid(True, linestyle="--", alpha=0.6)

    # Panel 3: Cumulative trajectory
    ax3 = axes[1, 0]
    samples_idx = np.arange(1, n_samples + 1)
    base_t1_cum = np.cumsum([s["turn1_pass"] for s in base_eval]) / samples_idx * 100.0
    flint_t1_cum = np.cumsum([s["turn1_pass"] for s in flint_eval]) / samples_idx * 100.0
    base_final_cum = np.cumsum([s["final_pass"] for s in base_eval]) / samples_idx * 100.0
    flint_final_cum = np.cumsum([s["final_pass"] for s in flint_eval]) / samples_idx * 100.0

    ax3.plot(
        samples_idx,
        flint_t1_cum,
        color="#2563eb",
        linewidth=2.8,
        label=f"Nano-Flint Turn 1 Pass@1: {flint_t1_cum[-1]:.1f}%",
    )
    ax3.plot(
        samples_idx,
        base_t1_cum,
        color="#94a3b8",
        linewidth=2.0,
        linestyle="--",
        label=f"Base Turn 1 Pass@1: {base_t1_cum[-1]:.1f}%",
    )
    ax3.plot(
        samples_idx,
        flint_final_cum,
        color="#1e3a8a",
        linewidth=2.0,
        linestyle=":",
        label=f"Nano-Flint Pass@2 (Final): {flint_final_cum[-1]:.1f}%",
    )
    ax3.plot(
        samples_idx,
        base_final_cum,
        color="#64748b",
        linewidth=1.8,
        linestyle="-.",
        label=f"Base Pass@2 (Final): {base_final_cum[-1]:.1f}%",
    )
    ax3.fill_between(
        samples_idx,
        base_t1_cum,
        flint_t1_cum,
        color="#3b82f6",
        alpha=0.18,
        label=f"First-Shot Advantage ({flint_t1_cum[-1] - base_t1_cum[-1]:+.1f}%)",
    )
    ax3.set_xlabel(f"Held-Out MBPP Test Samples (N={n_samples})", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Cumulative Pass Rate (%)", fontsize=11, fontweight="bold")
    ax3.set_title(
        "Cumulative Trajectory: Turn 1 Pass@1 vs Overall Pass@2",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax3.set_ylim(0, 105)
    ax3.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax3.grid(True, linestyle="--", alpha=0.6)

    # Panel 4: MoE expert load distribution
    ax4 = axes[1, 1]
    router_stats = compute_router_load_stats(router_telemetry)
    num_experts = router_stats["num_experts"]
    expert_pcts = router_stats["expert_pcts"]
    target_pct = router_stats["target_pct"]

    bars4 = ax4.bar(
        [f"Expert {e}" for e in range(num_experts)],
        expert_pcts,
        color="#3b82f6",
        edgecolor="#1d4ed8",
        alpha=0.88,
        zorder=3,
    )
    ax4.axhline(
        y=target_pct,
        color="#ef4444",
        linestyle="--",
        linewidth=2,
        label=f"Ideal Uniform Load ({target_pct:.1f}%)",
        zorder=4,
    )
    ax4.set_xlabel(
        f"Routed Expert ID ({router_stats['num_layers']} MoE Layers, Top-2 Gating)",
        fontsize=11,
        fontweight="bold",
    )
    ax4.set_ylabel("Routing Token Share (%)", fontsize=11, fontweight="bold")
    ax4.set_title(
        f"Expert Load Distribution Across {router_stats['num_layers']} MoE Layers (N={n_samples})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax4.set_ylim(0, max(22.0, max(expert_pcts) * 1.4 if expert_pcts else 22.0))
    ax4.grid(True, linestyle="--", alpha=0.6, zorder=0)

    for bar in bars4:
        y = bar.get_height()
        ax4.text(
            bar.get_x() + bar.get_width() / 2.0,
            y + 0.35,
            f"{y:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
        )

    entropy_text = (
        f"Mean Router Entropy: H = {router_stats['mean_entropy']:.2f} "
        f"(max ln {num_experts} = {router_stats['max_entropy']:.2f})\n"
        f"Max Deviation from Uniform: {router_stats['max_deviation_pct']:.1f}%\n"
        f"Dead / Collapsed Experts: {router_stats['dead_experts']}"
    )
    ax4.text(
        0.98,
        0.76,
        entropy_text,
        transform=ax4.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        fontfamily="monospace",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
    )
    ax4.legend(loc="upper right", frameon=True, fontsize=9.5)

    plt.tight_layout()
    saved: list[Path] = []
    for raw_path in output_paths:
        dst = Path(raw_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=dpi, bbox_inches="tight")
        saved.append(dst)
    plt.close(fig)
    return saved


def generate_architecture_diagram(
    output_path: Path | str = Path("architecture_diagram.png"),
    *,
    dpi: int = 220,
) -> Path:
    """Render the Nano-Flint 7B Sparse MoE architecture diagram to ``output_path``."""
    fig, ax = plt.subplots(figsize=(14, 9), dpi=dpi)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.5)
    ax.axis("off")
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    ax.text(
        7.0,
        9.05,
        "Nano-Flint 7B Sparse MoE Architecture (Layers 2–27)",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
    )
    ax.text(
        7.0,
        8.62,
        "Qwen2.5-Coder-7B-Instruct Backbone  •  1 Frozen Shared SwiGLU Expert + 8 Routed Low-Rank (r=128) Experts",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#94a3b8",
    )

    container = FancyBboxPatch(
        (0.6, 0.5),
        12.8,
        7.8,
        boxstyle="round,pad=0.15,rounding_size=0.25",
        facecolor="#1e293b",
        edgecolor="#334155",
        linewidth=1.8,
        zorder=1,
    )
    ax.add_patch(container)

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        bg: str = "#1e3a8a",
        border: str = "#3b82f6",
        title_color: str = "#ffffff",
        sub_color: str = "#cbd5e1",
        title_size: float = 10.5,
        sub_size: float = 8.8,
    ) -> None:
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.6,
            zorder=3,
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x,
                y + h * 0.16,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )
            ax.text(
                x,
                y - h * 0.20,
                subtitle,
                ha="center",
                va="center",
                fontsize=sub_size,
                color=sub_color,
                zorder=4,
            )
        else:
            ax.text(
                x,
                y,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )

    def draw_arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#64748b",
        lw: float = 1.8,
        rad: float = 0.0,
    ) -> None:
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            zorder=2,
        )
        ax.add_patch(arrow)

    draw_box(
        7.0,
        7.65,
        4.4,
        0.72,
        "Hidden State Input  X",
        "Shape: [Batch, Seq, 3584]  (BF16)",
        bg="#0f172a",
        border="#475569",
    )
    draw_box(
        7.0,
        6.55,
        4.8,
        0.72,
        "Grouped-Query Self-Attention + RoPE",
        "28 Q Heads / 4 KV Heads  (Frozen Base)",
        bg="#1e293b",
        border="#64748b",
    )
    draw_box(
        7.0,
        5.45,
        4.4,
        0.72,
        "Post-Attention RMSNorm",
        "Normalized Hidden Representation",
        bg="#0f172a",
        border="#475569",
    )

    draw_arrow(7.0, 7.29, 7.0, 6.91, color="#94a3b8")
    draw_arrow(7.0, 6.19, 7.0, 5.81, color="#94a3b8")

    draw_box(
        2.7,
        3.35,
        3.4,
        1.35,
        "Shared Base Expert",
        "Frozen SwiGLU MLP\n3584 → 18944 → 3584 (BF16)",
        bg="#0f172a",
        border="#64748b",
        title_color="#e2e8f0",
        sub_color="#94a3b8",
    )
    draw_box(
        9.2,
        4.35,
        5.0,
        0.74,
        "MoE Linear Router  +  Z-Loss",
        "Linear(3584 → 8, FP32)  |  λ_z = 1e-3",
        bg="#172554",
        border="#3b82f6",
        title_color="#93c5fd",
        sub_color="#bfdbfe",
    )
    draw_box(
        9.2,
        3.35,
        5.0,
        0.74,
        "Softmax  +  Auxiliary-Loss-Free Bias",
        "Top-2 Active Selection  |  Δb = η · sign(target - load)",
        bg="#172554",
        border="#3b82f6",
        title_color="#93c5fd",
        sub_color="#bfdbfe",
    )

    draw_arrow(5.8, 5.09, 2.7, 4.03, color="#94a3b8", rad=0.12)
    draw_arrow(8.2, 5.09, 9.2, 4.72, color="#60a5fa", rad=-0.08)
    draw_arrow(9.2, 3.98, 9.2, 3.72, color="#60a5fa")

    expert_x = [6.0, 9.2, 12.1]
    expert_titles = [
        ("Routed Expert 1", "Down(3584→128) → SiLU\nUp(128→3584) × 0.5"),
        ("Routed Expert 2", "Down(3584→128) → SiLU\nUp(128→3584) × 0.5"),
        ("Routed Experts 3..8", "6 Additional Rank-128\nLow-Rank Adapters (FP32)"),
    ]
    for idx, (ex, (etitle, esub)) in enumerate(zip(expert_x, expert_titles, strict=True)):
        bg_col = "#1e3a8a" if idx < 2 else "#1e293b"
        bd_col = "#3b82f6" if idx < 2 else "#475569"
        draw_box(
            ex,
            2.10,
            2.75,
            0.96,
            etitle,
            esub,
            bg=bg_col,
            border=bd_col,
            title_size=9.8,
            sub_size=8.2,
        )
        draw_arrow(9.2, 2.98, ex, 2.58, color="#3b82f6" if idx < 2 else "#64748b")

    draw_box(
        7.0,
        0.95,
        6.6,
        0.76,
        "Weighted Sum  +  Residual Connection",
        "Y = X + Shared_MLP(X) + Σ w_k · Expert_k(X)   →   Next Layer",
        bg="#064e3b",
        border="#10b981",
        title_color="#a7f3d0",
        sub_color="#d1fae5",
    )
    draw_arrow(2.7, 2.67, 5.2, 1.33, color="#94a3b8", rad=0.12)
    draw_arrow(6.0, 1.62, 6.4, 1.33, color="#3b82f6")
    draw_arrow(9.2, 1.62, 7.6, 1.33, color="#3b82f6")
    draw_arrow(12.1, 1.62, 8.6, 1.33, color="#64748b", rad=-0.10)

    plt.tight_layout()
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return dst
