"""Reward calculation, syntax validation, and pluggable test verification for GRPO rollouts."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from typing import TypedDict

from nano_flint_moe_grpo.prompts import extract_python_code

_REPAIR_DIAGNOSIS_KEYWORDS = ("root cause", "cause", "trace", "patch", "fix", "bug")

CodeRunner = Callable[[str, Sequence[str], float], tuple[int, int, str]]


class RolloutTimeoutError(TimeoutError):
    """Raised when unit-test verification exceeds the configured timeout."""


class VerificationResult(TypedDict):
    """Structured outcome returned by :func:`verify_code_rollout`."""

    reward: float
    syntax_ok: float
    pass_rate: float
    passed_all: float
    reasoning_ok: float
    passed_tests: int
    total_tests: int
    error_trace: str


_SUBPROCESS_DRIVER = (
    "import collections, functools, heapq, io, itertools, json, math, re, string, sys\n"
    "payload = json.loads(sys.stdin.read())\n"
    "sys.stdin = io.StringIO('')\n"
    "ns = {}\n"
    "exec(compile(payload['code'], '<rollout>', 'exec'), ns)\n"
    "passed = 0\n"
    "tests = payload['tests']\n"
    "error_trace = ''\n"
    "for assertion in tests:\n"
    "    try:\n"
    "        exec(compile(assertion, '<assertion>', 'exec'), ns)\n"
    "        passed += 1\n"
    "    except Exception as exc:\n"
    "        if not error_trace:\n"
    "            error_trace = f'{assertion!r} failed with {type(exc).__name__}: {exc}'\n"
    "print('__NANO_FLINT_RESULT__:' + json.dumps({'passed': passed, 'total': len(tests), 'error_trace': error_trace}))\n"
)


def score_think_block(completion: str, *, is_repair: bool) -> tuple[float, float]:
    """Score bounded-horizon ``<think>...</think>`` formatting and repair keywords."""
    start = completion.find("<think>")
    end = completion.find("</think>")
    if start == -1 or end == -1 or end <= start:
        return 0.0, 0.0
    think_content = completion[start + len("<think>") : end].strip()
    word_count = len(think_content.split())
    max_words = 110 if is_repair else 75
    if not (8 <= word_count <= max_words):
        return 0.0, 0.0

    reward = 0.25
    if is_repair and any(k in think_content.lower() for k in _REPAIR_DIAGNOSIS_KEYWORDS):
        reward += 0.15
    return reward, 1.0


def compute_rollout_reward(
    *,
    base_reward: float,
    passed: int,
    total: int,
    elapsed_sec: float,
    is_repair: bool = False,
    baseline_pass_rate: float = 0.0,
) -> tuple[float, float, float]:
    """Compute ``(reward, pass_rate, passed_all)`` from verification counts and latency."""
    pass_rate = passed / total if total > 0 else 0.0
    passed_all = 1.0 if (total > 0 and passed == total) else 0.0
    reward = base_reward

    if not is_repair:
        reward += 2.00 * pass_rate
        if passed_all == 1.0:
            reward += 0.50
            if elapsed_sec < 0.10:
                reward += 0.10
        elif passed == 0:
            reward -= 0.15
    else:
        if passed_all == 1.0:
            reward += 2.00
            if elapsed_sec < 0.10:
                reward += 0.10
        elif pass_rate > baseline_pass_rate:
            reward += 1.00 * (pass_rate - baseline_pass_rate)
        elif passed == 0 or pass_rate <= baseline_pass_rate:
            reward -= 0.35

    return reward, pass_rate, passed_all


def run_tests_in_subprocess(
    code: str,
    test_list: Sequence[str],
    timeout_sec: float,
) -> tuple[int, int, str]:
    """Execute candidate code and unit assertions in Python isolated mode (``-I``) with a timeout.

    Note: ``-I`` isolates the Python interpreter environment (``sys.path``, env vars, user site)
    but is not an OS-level security sandbox. Run untrusted model outputs in a container or VM.
    """
    payload = json.dumps({"code": code, "tests": list(test_list)}, allow_nan=False)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SUBPROCESS_DRIVER],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise RolloutTimeoutError(f"TimeoutExpired: execution exceeded {timeout_sec:.1f}s") from exc

    marker = "__NANO_FLINT_RESULT__:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            data = json.loads(line[len(marker) :])
            return int(data["passed"]), int(data["total"]), str(data["error_trace"])

    err_lines = [line for line in proc.stderr.splitlines() if line.strip()]
    error_trace = err_lines[-1] if err_lines else f"Subprocess exited with code {proc.returncode}"
    return 0, len(test_list), error_trace


def verify_code_rollout(
    completion: str,
    test_list: Sequence[str],
    timeout_sec: float = 2.0,
    is_repair: bool = False,
    baseline_pass_rate: float = 0.0,
    runner: CodeRunner | None = None,
) -> VerificationResult:
    """Verify a model completion against ``test_list`` and compute its GRPO reward."""
    if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise ValueError("timeout_sec must be a finite number > 0")

    reward, reasoning_ok = score_think_block(completion, is_repair=is_repair)
    total_tests = len(test_list)

    code = extract_python_code(completion)
    if not code:
        penalty = -0.40 if is_repair else 0.0
        return VerificationResult(
            reward=reward + penalty,
            syntax_ok=0.0,
            pass_rate=0.0,
            passed_all=0.0,
            reasoning_ok=reasoning_ok,
            passed_tests=0,
            total_tests=total_tests,
            error_trace="SyntaxError: No python code block found",
        )

    try:
        ast.parse(code)
        reward += 0.25
        syntax_ok = 1.0
    except SyntaxError as exc:
        penalty = -0.40 if is_repair else 0.0
        return VerificationResult(
            reward=reward + penalty,
            syntax_ok=0.0,
            pass_rate=0.0,
            passed_all=0.0,
            reasoning_ok=reasoning_ok,
            passed_tests=0,
            total_tests=total_tests,
            error_trace=f"SyntaxError: {exc}",
        )

    if total_tests == 0:
        return VerificationResult(
            reward=reward,
            syntax_ok=syntax_ok,
            pass_rate=0.0,
            passed_all=0.0,
            reasoning_ok=reasoning_ok,
            passed_tests=0,
            total_tests=0,
            error_trace="ValueError: No unit tests provided",
        )

    active_runner = runner or run_tests_in_subprocess
    t0 = time.perf_counter()
    try:
        passed, total, error_trace = active_runner(code, test_list, timeout_sec)
        elapsed = time.perf_counter() - t0
    except RolloutTimeoutError as exc:
        penalty = -0.50 if is_repair else -0.25
        return VerificationResult(
            reward=reward + penalty,
            syntax_ok=syntax_ok,
            pass_rate=0.0,
            passed_all=0.0,
            reasoning_ok=reasoning_ok,
            passed_tests=0,
            total_tests=total_tests,
            error_trace=str(exc),
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        passed, total, error_trace = 0, total_tests, f"{type(exc).__name__}: {exc}"

    final_reward, pass_rate, passed_all = compute_rollout_reward(
        base_reward=reward,
        passed=passed,
        total=total,
        elapsed_sec=elapsed,
        is_repair=is_repair,
        baseline_pass_rate=baseline_pass_rate,
    )

    return VerificationResult(
        reward=final_reward,
        syntax_ok=syntax_ok,
        pass_rate=pass_rate,
        passed_all=passed_all,
        reasoning_ok=reasoning_ok,
        passed_tests=passed,
        total_tests=total,
        error_trace=error_trace,
    )


def verify_batch_rollouts_parallel(
    completions: Sequence[str],
    test_list: Sequence[str],
    *,
    timeout_sec: float = 2.0,
    is_repair: bool = False,
    baseline_pass_rate: float = 0.0,
    max_workers: int | None = None,
    runner: CodeRunner | None = None,
) -> list[VerificationResult]:
    """Verify a batch of rollouts in parallel, returning an empty list for empty inputs."""
    if not completions:
        return []
    workers = max_workers if max_workers is not None else min(len(completions), 8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(
            pool.map(
                lambda comp: verify_code_rollout(
                    comp,
                    test_list,
                    timeout_sec=timeout_sec,
                    is_repair=is_repair,
                    baseline_pass_rate=baseline_pass_rate,
                    runner=runner,
                ),
                completions,
            )
        )
