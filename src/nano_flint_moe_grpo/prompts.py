"""Prompt formatting and code extraction helpers for MBPP Reflexion-CoT tasks."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

SYSTEM_PROMPT = (
    "You are Nano-Flint, an elite coding agent. First reason carefully step-by-step "
    "inside <think>...</think> tags, then output the final Python implementation inside "
    "a ```python ... ``` code block."
)

_FN_NAME_RE = re.compile(r"assert\s+(?:\(?\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
_CODE_BLOCK_RE = re.compile(r"```python\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


class ChatTokenizer(Protocol):
    """Minimal tokenizer protocol required for formatting chat prompts."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> Any: ...


def extract_fn_name(assert_stmt: str) -> str:
    """Extract the target function name from an MBPP assertion statement."""
    match = _FN_NAME_RE.search(assert_stmt)
    if match:
        return match.group(1)
    return "solution"


def extract_python_code(completion: str) -> str | None:
    """Extract the first fenced ``python`` code block from a model completion."""
    match = _CODE_BLOCK_RE.search(completion)
    if not match:
        return None
    code = match.group(1).strip()
    return code if code else None


def format_mbpp_turn1_prompt(
    tokenizer: ChatTokenizer,
    task_text: str,
    test_list: Sequence[str],
) -> str:
    """Format a Turn 1 synthesis prompt for an MBPP task."""
    sample_assert = test_list[0] if test_list else ""
    fn_name = extract_fn_name(sample_assert) if sample_assert else "solution"
    user_msg = (
        f"Task: {task_text}\n"
        f"Write a Python function '{fn_name}' that satisfies assertions like:\n`{sample_assert}`\n"
        "Provide your reasoning in <think></think> followed by the ```python``` code block."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def format_mbpp_turn2_reflexion_prompt(
    tokenizer: ChatTokenizer,
    task_text: str,
    test_list: Sequence[str],
    failing_code: str,
    error_trace: str,
) -> str:
    """Format a Turn 2 structured Reflexion self-repair prompt."""
    sample_assert = test_list[0] if test_list else ""
    fn_name = extract_fn_name(sample_assert) if sample_assert else "solution"
    user_initial = (
        f"Task: {task_text}\n"
        f"Write a Python function '{fn_name}' that satisfies assertions like:\n`{sample_assert}`\n"
        "Provide your reasoning in <think></think> followed by the ```python``` code block."
    )
    assistant_initial = f"```python\n{failing_code.strip()}\n```"
    user_repair = (
        f"Your implementation of '{fn_name}' failed unit test execution with this error:\n"
        f"```\n{error_trace}\n```\n\n"
        "Perform systematic error diagnosis in your <think> tags:\n"
        "1. Root Cause: Identify the exact line, off-by-one, type error, or missing branch.\n"
        "2. Value Trace: Trace what the test passed in vs what was returned.\n"
        "3. Minimal Patch: State the precise fix required.\n"
        f"Then output the complete corrected implementation of '{fn_name}' in a ```python``` code block."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_initial},
        {"role": "assistant", "content": assistant_initial},
        {"role": "user", "content": user_repair},
    ]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def build_warmup_example(
    tokenizer: ChatTokenizer,
    item: Mapping[str, Any],
    *,
    is_repair: bool,
    eos_token: str = "",
) -> tuple[str, str]:
    """Build a (prompt, target) pair for Stage 1 router & format warm-up."""
    test_list: Sequence[str] = item.get("test_list", ())
    sample_assert = test_list[0] if test_list else ""
    fn_name = extract_fn_name(sample_assert) if sample_assert else "solution"
    code = str(item["code"]).strip()

    if not is_repair:
        prompt_str = format_mbpp_turn1_prompt(tokenizer, str(item["prompt"]), test_list)
        target_str = (
            f"<think>\nWe implement `{fn_name}` to satisfy `{sample_assert}` "
            f"while handling standard boundary conditions.\n</think>\n"
            f"```python\n{code}\n```{eos_token}"
        )
        return prompt_str, target_str

    failing_stub = f"def {fn_name}(*args):\n    return None"
    err_stub = f"{sample_assert} failed with AssertionError"
    prompt_str = format_mbpp_turn2_reflexion_prompt(
        tokenizer,
        str(item["prompt"]),
        test_list,
        failing_stub,
        err_stub,
    )
    target_str = (
        f"<think>\n1. Root Cause: `{fn_name}` returned None instead of computing the result.\n"
        f"2. Value Trace: Assertion `{sample_assert}` failed on None.\n"
        f"3. Minimal Patch: Implement full logic for `{fn_name}`.\n</think>\n"
        f"```python\n{code}\n```{eos_token}"
    )
    return prompt_str, target_str
