"""Backward-compatible wrapper for regenerating the Nano-Flint MoE architecture diagram.

Prefer the installed ``nano-flint diagram`` CLI entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from nano_flint_moe_grpo.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["diagram", *sys.argv[1:]]))
