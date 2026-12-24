"""Tests for MBPP prompt formatting, code extraction, and GRPO rollout scoring."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from nano_flint_moe_grpo.prompts import (
    build_warmup_example,
    extract_fn_name,
    extract_python_code,
    format_mbpp_turn1_prompt,
    format_mbpp_turn2_reflexion_prompt,
)
from nano_flint_moe_grpo.rollout_scoring import (
    RolloutTimeoutError,
    score_think_block,
    verify_batch_rollouts_parallel,
    verify_code_rollout,
)


class _DummyTokenizer:
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize, add_generation_prompt
        return "\n".join(f"[{m['role']}] {m['content']}" for m in conversation)


def test_extract_fn_name_and_code() -> None:
    assert extract_fn_name("assert (my_func(1, 2) == 3)") == "my_func"
    assert extract_fn_name("assert add_nums(2, 3) == 5") == "add_nums"
    assert extract_fn_name("no assertion here") == "solution"

    comp = "<think>Plan step by step to compute sum cleanly.</think>\n```python\ndef add(a, b):\n    return a + b\n```"
    assert extract_python_code(comp) == "def add(a, b):\n    return a + b"
    assert extract_python_code("no fenced block") is None


def test_turn1_turn2_and_warmup_prompts() -> None:
    tok = _DummyTokenizer()
    t1 = format_mbpp_turn1_prompt(tok, "Add two integers.", ["assert add(1, 2) == 3"])
    assert "Write a Python function 'add'" in t1
    assert "<think></think>" in t1

    t2 = format_mbpp_turn2_reflexion_prompt(
        tok,
        "Add two integers.",
        ["assert add(1, 2) == 3"],
        "def add(a, b):\n    return a - b",
        "AssertionError",
    )
    assert "1. Root Cause:" in t2
    assert "2. Value Trace:" in t2
    assert "3. Minimal Patch:" in t2

    item = {
        "prompt": "Add two integers.",
        "test_list": ["assert add(1, 2) == 3"],
        "code": "def add(a, b):\n    return a + b",
    }
    p1, tgt1 = build_warmup_example(tok, item, is_repair=False, eos_token="<eos>")
    p2, tgt2 = build_warmup_example(tok, item, is_repair=True, eos_token="<eos>")
    assert "add" in p1 and tgt1.endswith("<eos>")
    assert "Root Cause" in tgt2 and "Minimal Patch" in tgt2


def test_verify_code_rollout_empty_tests_never_marks_passed_all() -> None:
    """Regression test: empty test_list must not return passed_all=1.0."""
    comp = (
        "<think>We define a concise helper function to return the sum of two inputs.</think>\n"
        "```python\ndef add(a, b):\n    return a + b\n```"
    )
    res = verify_code_rollout(comp, [])
    assert res["syntax_ok"] == 1.0
    assert res["passed_all"] == 0.0
    assert res["total_tests"] == 0


def test_verify_code_rollout_syntax_error_and_missing_block() -> None:
    res_missing = verify_code_rollout("no code here", ["assert f(1) == 1"], is_repair=True)
    assert res_missing["syntax_ok"] == 0.0
    assert res_missing["reward"] == pytest.approx(-0.40)

    res_syntax = verify_code_rollout(
        "```python\ndef broken(:\n    pass\n```",
        ["assert broken() == 1"],
    )
    assert res_syntax["syntax_ok"] == 0.0
    assert "SyntaxError" in res_syntax["error_trace"]


def test_verify_code_rollout_with_custom_runner_pass_partial_and_timeout() -> None:
    comp = (
        "<think>Root cause was subtracting instead of adding; minimal patch returns a + b.</think>\n"
        "```python\ndef add(a, b):\n    return a + b\n```"
    )
    tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]

    def _pass_runner(code: str, test_list: Sequence[str], timeout: float) -> tuple[int, int, str]:
        del code, timeout
        return len(test_list), len(test_list), ""

    res_pass = verify_code_rollout(comp, tests, is_repair=True, runner=_pass_runner)
    assert res_pass["passed_all"] == 1.0
    assert res_pass["reasoning_ok"] == 1.0
    # 0.25 (think) + 0.15 (repair keyword) + 0.25 (syntax) + 2.00 (pass all) + 0.10 (fast)
    assert res_pass["reward"] >= 2.65

    def _partial_runner(
        code: str, test_list: Sequence[str], timeout: float
    ) -> tuple[int, int, str]:
        del code, timeout
        return 1, len(test_list), "second assertion failed"

    res_partial = verify_code_rollout(
        comp, tests, is_repair=True, baseline_pass_rate=0.0, runner=_partial_runner
    )
    assert res_partial["pass_rate"] == pytest.approx(0.5)
    assert res_partial["passed_all"] == 0.0

    def _timeout_runner(
        code: str, test_list: Sequence[str], timeout: float
    ) -> tuple[int, int, str]:
        del code, test_list, timeout
        raise RolloutTimeoutError("TimeoutExpired: exceeded 0.5s")

    res_timeout = verify_code_rollout(comp, tests, timeout_sec=0.5, runner=_timeout_runner)
    assert "TimeoutExpired" in res_timeout["error_trace"]
    assert res_timeout["passed_all"] == 0.0


def test_verify_batch_rollouts_parallel_handles_empty_input() -> None:
    """Regression test: empty completions list returns [] instead of ValueError."""
    assert verify_batch_rollouts_parallel([], ["assert f(1) == 1"]) == []


def test_default_subprocess_runner_executes_assertions_and_rejects_bad_logic() -> None:
    """Regression test: default verify_code_rollout executes unit tests instead of AST matching."""
    tests = ["assert add(1, 2) == 3", "assert add(-1, 5) == 4"]

    good = (
        "<think>Return the sum of both integer parameters to satisfy the assertions.</think>\n"
        "```python\ndef add(a, b):\n    return a + b\n```"
    )
    res_good = verify_code_rollout(good, tests, timeout_sec=5.0)
    assert res_good["passed_all"] == 1.0
    assert res_good["passed_tests"] == 2

    wrong = "```python\ndef add(a, b):\n    return a - b\n```"
    res_wrong = verify_code_rollout(wrong, tests, timeout_sec=5.0)
    assert res_wrong["passed_all"] == 0.0
    assert res_wrong["passed_tests"] == 0
    assert "AssertionError" in res_wrong["error_trace"]

    stub = "```python\ndef add(*args):\n    pass\n```"
    res_stub = verify_code_rollout(stub, tests, timeout_sec=5.0)
    assert res_stub["passed_all"] == 0.0

    loop = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    res_loop = verify_code_rollout(loop, tests, timeout_sec=0.5)
    assert res_loop["passed_all"] == 0.0
    assert "TimeoutExpired" in res_loop["error_trace"]


def test_score_think_block_rejects_reversed_tags_and_bad_timeout() -> None:
    assert score_think_block(
        "</think> plenty of words here inside reversed tags <think>", is_repair=False
    ) == (0.0, 0.0)
    with pytest.raises(ValueError, match="timeout_sec"):
        verify_code_rollout("```python\nx = 1\n```", ["assert x == 1"], timeout_sec=float("nan"))
    with pytest.raises(ValueError, match="timeout_sec"):
        verify_code_rollout("```python\nx = 1\n```", ["assert x == 1"], timeout_sec=float("inf"))
