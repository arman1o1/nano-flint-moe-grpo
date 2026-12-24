"""Tests for telemetry chart generation, architecture diagram, and nano-flint CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nano_flint_moe_grpo.charts import (
    compute_router_load_stats,
    generate_architecture_diagram,
    generate_telemetry_charts,
    moving_average,
)
from nano_flint_moe_grpo.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = REPO_ROOT / "colab_out_7b"


def test_moving_average_handles_empty_and_short_inputs() -> None:
    assert moving_average([], 8).size == 0
    assert moving_average([1.0, 2.0, 3.0], 8).tolist() == [2.0]
    assert moving_average([1.0, 2.0, 3.0, 4.0], 2).tolist() == [1.5, 2.5, 3.5]


def test_compute_router_load_stats_on_audited_artifact() -> None:
    telemetry = json.loads((AUDIT_DIR / "router_telemetry.json").read_text(encoding="utf-8"))
    stats = compute_router_load_stats(telemetry)
    assert stats["num_layers"] == 26
    assert stats["num_experts"] == 8
    assert stats["dead_experts"] == 0
    assert 10.0 <= stats["min_share_pct"] <= stats["max_share_pct"] <= 15.0


def test_generate_telemetry_charts_and_diagram(tmp_path: Path) -> None:
    chart_out = tmp_path / "charts.png"
    saved = generate_telemetry_charts(
        results_dir=AUDIT_DIR,
        output_paths=[chart_out],
        dpi=100,
    )
    assert saved == [chart_out]
    assert chart_out.exists() and chart_out.stat().st_size > 10_000

    diag_out = tmp_path / "arch.png"
    diag_saved = generate_architecture_diagram(output_path=diag_out, dpi=100)
    assert diag_saved == diag_out
    assert diag_out.exists() and diag_out.stat().st_size > 10_000


def test_compute_router_load_stats_rejects_empty_counts() -> None:
    with pytest.raises(ValueError, match="expert_counts must be non-empty"):
        compute_router_load_stats({"layer_0": {"entropy": 0.0, "expert_counts": []}})


def test_cli_audit_summary_charts_diagram_and_verify_demo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["audit-summary", "--results-dir", str(AUDIT_DIR)]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["samples_evaluated"] == 150
    assert payload["turn1_solved"]["nano_flint"] == 118
    assert payload["turn1_solved"]["base"] == 48

    assert main(["verify-demo"]) == 0
    chart_file = tmp_path / "cli_chart.png"
    assert (
        main(
            ["charts", "--results-dir", str(AUDIT_DIR), "--output", str(chart_file), "--dpi", "80"]
        )
        == 0
    )
    assert chart_file.exists()

    diag_file = tmp_path / "cli_diag.png"
    assert main(["diagram", "--output", str(diag_file), "--dpi", "80"]) == 0
    assert diag_file.exists()
