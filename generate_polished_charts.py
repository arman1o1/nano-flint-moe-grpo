"""Backward-compatible wrapper for regenerating the 4-panel telemetry figure.

Prefer the installed ``nano-flint charts`` CLI entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nano_flint_moe_grpo.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["charts", *sys.argv[1:]]))
