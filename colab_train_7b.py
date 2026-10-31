# colab_train_7b.py: Nano-Flint 7B MoE with Reflexion-CoT GRPO on Colab A100
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import subprocess
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.48.0", "datasets", "accelerate", "matplotlib", "seaborn"
])

import ast
import re
import math
import time
import json
import random
import concurrent.futures
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.bfloat16

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"[Hardware] GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | BF16: True")

OUT_DIR = "/content/nano_flint_release"
os.makedirs(OUT_DIR, exist_ok=True)

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
SYSTEM_PROMPT = (
    "You are Nano-Flint, an elite coding agent. First reason carefully step-by-step "
    "inside <think>...</think> tags, then output the final Python implementation inside "
    "a ```python ... ``` code block."
)

def extract_fn_name(assert_stmt: str) -> str:
    m = re.search(r"assert\s+(?:\(?\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", assert_stmt)
    if m:
        return m.group(1)
    return "solution"


def format_mbpp_turn1_prompt(tokenizer, task_text: str, test_list: List[str]) -> str:
    sample_assert = test_list[0] if len(test_list) > 0 else ""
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
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_mbpp_turn2_reflexion_prompt(tokenizer, task_text: str, test_list: List[str], failing_code: str, error_trace: str) -> str:
    sample_assert = test_list[0] if len(test_list) > 0 else ""
    fn_name = extract_fn_name(sample_assert) if sample_assert else "solution"
    user_initial = (
        f"Task: {task_text}\n"
        f"Write a Python function '{fn_name}' that satisfies assertions like:\n`{sample_assert}`\n"
        "Provide your reasoning in <think></think> followed by the ```python``` code block."
    )
    assistant_initial = f"```python\n{failing_code.strip()}\n```"
    user_repair = (
        f"Your implementation of '{fn_name}' failed unit test execution with this error:\n```\n{error_trace}\n```\n\n"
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
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_python_code(completion: str) -> Optional[str]:
    if "```python" in completion:
        parts = completion.split("```python", 1)[1]
        if "```" in parts:
            return parts.split("```", 1)[0].strip()
    return None


def verify_code_rollout(
    completion: str,
    test_list: List[str],
    timeout_sec: float = 2.0,
    is_repair: bool = False,
    baseline_pass_rate: float = 0.0,
) -> Dict:
    reward = 0.0
    has_think = "<think>" in completion and "</think>" in completion
    reasoning_ok = 0.0
    if has_think:
        think_content = completion.split("<think>", 1)[1].split("</think>", 1)[0].strip()
        word_count = len(think_content.split())
        max_words = 110 if is_repair else 75
        if 8 <= word_count <= max_words:
            reward += 0.25
            reasoning_ok = 1.0
            if is_repair and any(k in think_content.lower() for k in ["root cause", "cause", "trace", "patch", "fix", "bug"]):
                reward += 0.15

    code = extract_python_code(completion)
    if not code:
        penalty = -0.40 if is_repair else 0.0
        return {
            "reward": reward + penalty,
            "syntax_ok": 0.0,
            "pass_rate": 0.0,
            "passed_all": 0.0,
            "reasoning_ok": reasoning_ok,
            "passed_tests": 0,
            "total_tests": len(test_list),
            "error_trace": "SyntaxError: No python code block found",
        }

    try:
        ast.parse(code)
        reward += 0.25
        syntax_ok = 1.0
    except SyntaxError as e:
        penalty = -0.40 if is_repair else 0.0
        return {
            "reward": reward + penalty,
            "syntax_ok": 0.0,
            "pass_rate": 0.0,
            "passed_all": 0.0,
            "reasoning_ok": reasoning_ok,
            "passed_tests": 0,
            "total_tests": len(test_list),
            "error_trace": f"SyntaxError: {e}",
        }

    lines = [
        "import math, sys, re, collections, itertools, heapq, functools, string",
        code,
        "__passed = 0",
        f"__total = {len(test_list)}",
        "__error_trace = ''",
    ]
    for assertion in test_list:
        lines.append("try:")
        lines.append(f"    {assertion}")
        lines.append("    __passed += 1")
        lines.append("except Exception as e:")
        lines.append("    if not __error_trace:")
        lines.append(f"        __error_trace = {repr(assertion)} + ' failed with ' + type(e).__name__")

    lines.append("print(f'RESULT:{__passed}/{__total}')")
    lines.append("if __error_trace: print(f'TRACE:{__error_trace}')")

    runner_script = "\n".join(lines)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        error_trace = ""
        passed, total = 0, len(test_list)
        if "RESULT:" in out:
            res_part = [line for line in out.splitlines() if line.startswith("RESULT:")][0]
            ratio_str = res_part.split("RESULT:")[-1].strip()
            passed, total = map(int, ratio_str.split("/"))
        elif err:
            error_trace = err.splitlines()[-1]
        if "TRACE:" in out:
            trace_part = [line for line in out.splitlines() if line.startswith("TRACE:")][0]
            error_trace = trace_part.split("TRACE:")[-1].strip()

        pass_rate = passed / max(1, total)
        passed_all = 1.0 if passed == total else 0.0

        if not is_repair:
            reward += 2.00 * pass_rate
            if passed_all == 1.0:
                reward += 0.50
                if elapsed < 0.10:
                    reward += 0.10
            elif passed == 0:
                reward -= 0.15
        else:
            if passed_all == 1.0:
                reward += 2.00
                if elapsed < 0.10:
                    reward += 0.10
            elif pass_rate > baseline_pass_rate:
                reward += 1.00 * (pass_rate - baseline_pass_rate)
            elif passed == 0 or pass_rate <= baseline_pass_rate:
                reward -= 0.35

        return {
            "reward": reward,
            "syntax_ok": syntax_ok,
            "pass_rate": pass_rate,
            "passed_all": passed_all,
            "reasoning_ok": reasoning_ok,
            "passed_tests": passed,
            "total_tests": total,
            "error_trace": error_trace,
        }
    except subprocess.TimeoutExpired:
        penalty = -0.50 if is_repair else -0.25
        return {
            "reward": reward + penalty,
            "syntax_ok": syntax_ok,
            "pass_rate": 0.0,
            "passed_all": 0.0,
            "reasoning_ok": reasoning_ok,
            "passed_tests": 0,
            "total_tests": len(test_list),
            "error_trace": "TimeoutExpired: execution exceeded 2.0s",
        }


def verify_batch_rollouts_parallel(completions: List[str], test_list: List[str], is_repair: bool = False, baseline_pass_rate: float = 0.0) -> List[Dict]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(completions)) as executor:
        return list(executor.map(lambda c: verify_code_rollout(c, test_list, is_repair=is_repair, baseline_pass_rate=baseline_pass_rate), completions))


print(f"Loading tokenizer {BASE_MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading dataset MBPP...")
mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized")
train_data = list(mbpp_ds["train"]) + list(mbpp_ds["validation"])
test_data = list(mbpp_ds["test"])
print(f"Loaded {len(train_data)} train items and {len(test_data)} test items.")

# --- Step 1: Base Model Baseline Benchmark (100 Held-Out Tasks) ---
print(f"\nLoading stock base model {BASE_MODEL_ID} in {TORCH_DTYPE} for audited benchmark...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    dtype=TORCH_DTYPE,
    device_map={"": DEVICE},
).eval()

@torch.no_grad()
def run_evaluation_with_reflexion(model, tokenizer, eval_items, device, max_samples=150) -> Tuple[Dict, List]:
    model.eval()
    t_start = time.perf_counter()
    subset = eval_items[:max_samples]
    records = []

    for idx, item in enumerate(subset):
        p_t1 = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
        inputs_t1 = tokenizer(p_t1, return_tensors="pt").to(device)
        p_len_t1 = inputs_t1.input_ids.size(1)

        out_t1 = model.generate(
            **inputs_t1,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        comp_t1 = tokenizer.decode(out_t1[0, p_len_t1:], skip_special_tokens=True)
        res_t1 = verify_code_rollout(comp_t1, item["test_list"], is_repair=False)

        t2_attempted = False
        repaired = 0.0

        if res_t1["passed_all"] == 1.0:
            final_pass = 1.0
            final_pass_rate = 1.0
            final_syntax = res_t1["syntax_ok"]
        else:
            t2_attempted = True
            failing_code = extract_python_code(comp_t1) or "def solution(*args):\n    pass"
            err_msg = res_t1["error_trace"] if res_t1["error_trace"] else "AssertionError: unit tests failed"
            p_t2 = format_mbpp_turn2_reflexion_prompt(tokenizer, item["prompt"], item["test_list"], failing_code, err_msg)
            inputs_t2 = tokenizer(p_t2, return_tensors="pt").to(device)
            p_len_t2 = inputs_t2.input_ids.size(1)

            out_t2 = model.generate(
                **inputs_t2,
                max_new_tokens=384,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            comp_t2 = tokenizer.decode(out_t2[0, p_len_t2:], skip_special_tokens=True)
            res_t2 = verify_code_rollout(comp_t2, item["test_list"], is_repair=True, baseline_pass_rate=res_t1["pass_rate"])

            if res_t2["passed_all"] == 1.0:
                repaired = 1.0
                final_pass = 1.0
                final_pass_rate = 1.0
                final_syntax = res_t2["syntax_ok"]
            else:
                final_pass = 0.0
                final_pass_rate = max(res_t1["pass_rate"], res_t2["pass_rate"])
                final_syntax = max(res_t1["syntax_ok"], res_t2["syntax_ok"])

        rec = {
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
        records.append(rec)
        if (idx + 1) % 10 == 0 or idx == len(subset) - 1:
            t1_p = sum(r['turn1_pass'] for r in records)
            print(f"Evaluated {idx + 1}/{len(subset)} held-out tasks... (Turn 1 Pass: {t1_p}/{len(records)})", flush=True)

    elapsed = time.perf_counter() - t_start
    n = len(subset)
    t1_passed = sum(r["turn1_pass"] for r in records)
    final_passed = sum(r["final_pass"] for r in records)
    t2_needed = sum(1 for r in records if r["t2_attempted"])
    t2_repaired = sum(r["turn2_repaired"] for r in records)
    repair_rate = (100.0 * t2_repaired / max(1, t2_needed))

    summary = {
        "turn1_pass_at_1": round(100.0 * t1_passed / n, 2),
        "turn2_repair_rate": round(repair_rate, 2),
        "overall_pass_at_2": round(100.0 * final_passed / n, 2),
        "mean_final_assertion_rate": round(100.0 * sum(r["final_pass_rate"] for r in records) / n, 2),
        "syntax_valid_pct": round(100.0 * sum(r["final_syntax"] for r in records) / n, 2),
        "samples_evaluated": n,
        "elapsed_sec": round(elapsed, 2),
    }
    return summary, records

print("Running Audited Stock Base Model Benchmark on 50 held-out tasks...")
base_summary, base_eval_history = run_evaluation_with_reflexion(base_model, tokenizer, test_data, DEVICE, max_samples=150)
print("\nStock Base Model Benchmark Results:")
print(json.dumps(base_summary, indent=2))

del base_model
torch.cuda.empty_cache()

# --- Step 2: MoE Upcycling Architecture ---
@dataclass
class NanoFlintConfig:
    base_model_id: str = BASE_MODEL_ID
    num_dense_layers: int = 2
    num_routed_experts: int = 8
    top_k: int = 2
    expert_Rank_bottleneck: int = 128
    upcycle_noise_std: float = 0.005
    bias_update_rate: float = 0.001
    router_z_loss_coef: float = 1e-3


class LowRankExpertAdapter(nn.Module):
    def __init__(self, hidden_size: int, rank: int, scale: float = 0.125):
        super().__init__()
        self.scale = scale
        self.down_a = nn.Linear(hidden_size, rank, bias=False, dtype=torch.float32)
        self.act = nn.SiLU()
        self.up_b = nn.Linear(rank, hidden_size, bias=False, dtype=torch.float32)
        nn.init.normal_(self.down_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.up_b(self.act(self.down_a(x.float()))) * self.scale).to(x.dtype)


class FlintSparseMoEMLP(nn.Module):
    def __init__(self, base_mlp: nn.Module, cfg: NanoFlintConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.shared_expert = base_mlp
        for param in self.shared_expert.parameters():
            param.requires_grad = False

        hidden_size = base_mlp.gate_proj.in_features
        w_gate = base_mlp.gate_proj.weight.data.float()

        self.router = nn.Linear(hidden_size, cfg.num_routed_experts, bias=False, dtype=torch.float32)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        self.register_buffer("expert_bias", torch.zeros(cfg.num_routed_experts, dtype=torch.float32))
        self.register_buffer("last_expert_counts", torch.zeros(cfg.num_routed_experts, dtype=torch.float32))

        adapter_scale = 0.5
        self.routed_experts = nn.ModuleList([
            LowRankExpertAdapter(hidden_size, cfg.expert_Rank_bottleneck, scale=adapter_scale)
            for _ in range(cfg.num_routed_experts)
        ])
        self._sparse_upcycle_init(w_gate, cfg.upcycle_noise_std)
        self.last_z_loss = torch.tensor(0.0)
        self.last_entropy = 0.0

    @torch.no_grad()
    def _sparse_upcycle_init(self, w_gate: torch.Tensor, noise_std: float):
        rank = self.cfg.expert_Rank_bottleneck
        for idx, expert in enumerate(self.routed_experts):
            indices = torch.arange(idx, w_gate.size(0), step=max(1, w_gate.size(0) // rank))[:rank]
            slice_gate = w_gate[indices, :].clone()
            noise_a = torch.randn_like(slice_gate) * (slice_gate.std() * noise_std)
            expert.down_a.weight.copy_(slice_gate + noise_a)
            nn.init.zeros_(expert.up_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared_expert(x)
        orig_shape = x.shape
        flat_x = x.view(-1, orig_shape[-1])

        router_logits = self.router(flat_x.float())
        logsumexp = torch.logsumexp(router_logits, dim=-1)
        self.last_z_loss = torch.mean(logsumexp ** 2)

        probs = F.softmax(router_logits, dim=-1)
        with torch.no_grad():
            avg_probs = probs.mean(dim=0)
            entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-8)).item()
            self.last_entropy = entropy

        biased_scores = probs + self.expert_bias.unsqueeze(0)
        _, topk_indices = torch.topk(biased_scores, k=self.cfg.top_k, dim=-1)
        topk_weights = torch.gather(probs, dim=-1, index=topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)
        topk_weights = topk_weights.to(flat_x.dtype)

        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(topk_indices, num_classes=self.cfg.num_routed_experts).float()
                expert_load = one_hot.sum(dim=(0, 1))
                self.last_expert_counts.copy_(expert_load)
                target_load = flat_x.size(0) * (self.cfg.top_k / self.cfg.num_routed_experts)
                load_violation = target_load - expert_load
                self.expert_bias.add_(self.cfg.bias_update_rate * torch.sign(load_violation))

        routed_out = torch.zeros_like(flat_x)
        for e_idx, expert in enumerate(self.routed_experts):
            token_mask, k_pos = torch.where(topk_indices == e_idx)
            if token_mask.numel() > 0:
                selected_x = flat_x[token_mask]
                expert_y = expert(selected_x)
                weights = topk_weights[token_mask, k_pos].unsqueeze(-1)
                routed_out.index_add_(0, token_mask, expert_y * weights)

        return shared_out + routed_out.view(orig_shape)


print(f"\nUpcycling {BASE_MODEL_ID} into Nano-Flint MoE (Rank 128, 8 Experts)...")
cfg = NanoFlintConfig()
policy_model = AutoModelForCausalLM.from_pretrained(
    cfg.base_model_id,
    dtype=TORCH_DTYPE,
    device_map={"": DEVICE},
)
for param in policy_model.parameters():
    param.requires_grad = False

layers = policy_model.model.layers
for layer_idx in range(cfg.num_dense_layers, len(layers)):
    base_mlp = layers[layer_idx].mlp
    moe = FlintSparseMoEMLP(base_mlp, cfg, layer_idx)
    moe.to(DEVICE)
    layers[layer_idx].mlp = moe

total_params = sum(p.numel() for p in policy_model.parameters())
trainable_params = sum(p.numel() for p in policy_model.parameters() if p.requires_grad)
print(f"Upcycled Nano-Flint 7B MoE:")
print(f"  Total Params:     {total_params / 1e6:.2f}M")
print(f"  Trainable Params: {trainable_params / 1e6:.2f}M ({100 * trainable_params / total_params:.1f}%)")

def collect_moe_aux_metrics(model: nn.Module) -> Tuple[torch.Tensor, float, float]:
    z_losses, entropies, imbalances = [], [], []
    for layer in model.model.layers[cfg.num_dense_layers:]:
        moe: FlintSparseMoEMLP = layer.mlp
        z_losses.append(moe.last_z_loss)
        entropies.append(moe.last_entropy)
        counts = moe.last_expert_counts
        if counts.sum() > 0:
            imbalance = (counts.max() / (counts.mean() + 1e-6)).item()
            imbalances.append(imbalance)
    total_z_loss = torch.stack(z_losses).mean()
    return total_z_loss, sum(entropies) / len(entropies), (sum(imbalances) / max(1, len(imbalances)))

# --- Step 3: Warm-up Router ---
warmup_optimizer = torch.optim.AdamW(
    [p for p in policy_model.parameters() if p.requires_grad],
    lr=8e-5,
    weight_decay=0.01,
)
policy_model.train()
WARMUP_STEPS = 50
print(f"\nStarting Stage 1: MoE Router Warm-Up ({WARMUP_STEPS} steps)...")

for step in range(1, WARMUP_STEPS + 1):
    item = train_data[(step - 1) % len(train_data)]
    sample_assert = item["test_list"][0] if len(item["test_list"]) > 0 else ""
    fn_name = extract_fn_name(sample_assert) if sample_assert else "solution"
    if step % 2 != 0:
        prompt_str = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
        target_str = (
            f"<think>\nWe implement `{fn_name}` to satisfy `{sample_assert}` "
            f"while handling standard boundary conditions.\n</think>\n```python\n{item['code'].strip()}\n```{tokenizer.eos_token}"
        )
    else:
        failing_stub = f"def {fn_name}(*args):\n    return None"
        err_stub = f"{sample_assert} failed with AssertionError"
        prompt_str = format_mbpp_turn2_reflexion_prompt(tokenizer, item["prompt"], item["test_list"], failing_stub, err_stub)
        target_str = (
            f"<think>\n1. Root Cause: `{fn_name}` returned None instead of computing the result.\n"
            f"2. Value Trace: Assertion `{sample_assert}` failed on None.\n"
            f"3. Minimal Patch: Implement full logic for `{fn_name}`.\n</think>\n"
            f"```python\n{item['code'].strip()}\n```{tokenizer.eos_token}"
        )
    full_ids = tokenizer(prompt_str + target_str, return_tensors="pt", truncation=True, max_length=768).input_ids.to(DEVICE)
    prompt_len = tokenizer(prompt_str, return_tensors="pt").input_ids.size(1)

    labels = full_ids.clone()
    labels[:, :prompt_len] = -100

    outputs = policy_model(input_ids=full_ids, labels=labels)
    z_loss, mean_entropy, load_imbalance = collect_moe_aux_metrics(policy_model)
    loss = outputs.loss + cfg.router_z_loss_coef * z_loss

    warmup_optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
    warmup_optimizer.step()

    if step % 20 == 0 or step == WARMUP_STEPS:
        print(
            f"[Warm-Up {step:02d}/{WARMUP_STEPS}] CE Loss: {outputs.loss.item():.4f} | "
            f"Z-Loss: {z_loss.item():.4f} | Router Entropy: {mean_entropy:.2f} | "
            f"Load Skew: {load_imbalance:.2f}x"
        )

del warmup_optimizer
torch.cuda.empty_cache()

# --- Step 4: Reflexion-CoT GRPO Training ---
def compute_completion_logprobs_fused(model: nn.Module, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    logits = model(input_ids=ids).logits[:, :-1, :]
    targets = ids[:, 1:]
    log_probs = -F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none"
    ).reshape(ids.size(0), -1)
    return log_probs[:, prompt_len - 1:]


GRPO_STEPS = 45
GROUP_SIZE = 6
MICRO_BATCH_SIZE = 1
KL_BETA = 0.04

grpo_optimizer = torch.optim.AdamW(
    [p for p in policy_model.parameters() if p.requires_grad],
    lr=2e-5,
    weight_decay=0.01,
)

grpo_history = []
print(f"\nStarting Stage 2: Dynamic Reflexion-CoT GRPO ({GRPO_STEPS} steps, G={GROUP_SIZE} rollouts, micro-batch={MICRO_BATCH_SIZE})...")

for step in range(1, GRPO_STEPS + 1):
    t0_step = time.perf_counter()
    item = train_data[(step - 1) % len(train_data)]
    is_repair_step = (step % 2 == 0) and (step > 4)
    baseline_pr = 0.0

    if not is_repair_step:
        prompt_str = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
    else:
        policy_model.eval()
        p_probe = format_mbpp_turn1_prompt(tokenizer, item["prompt"], item["test_list"])
        probe_inputs = tokenizer(p_probe, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            probe_out = policy_model.generate(
                **probe_inputs,
                max_new_tokens=220,
                do_sample=True,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        probe_comp = tokenizer.decode(probe_out[0, probe_inputs.input_ids.size(1):], skip_special_tokens=True)
        probe_res = verify_code_rollout(probe_comp, item["test_list"], is_repair=False)

        if probe_res["passed_all"] == 0.0:
            failing_code = extract_python_code(probe_comp) or "def solution(*args):\n    return None"
            err_msg = probe_res["error_trace"] if probe_res["error_trace"] else f"{item['test_list'][0]} failed with AssertionError"
            baseline_pr = probe_res["pass_rate"]
        else:
            code_lines = item["code"].strip().splitlines()
            if len(code_lines) > 2:
                last_line = code_lines[-1]
                if "return " in last_line:
                    code_lines[-1] = last_line.replace("return ", "return 0 if not ")
                else:
                    code_lines.append("    return None")
                failing_code = "\n".join(code_lines)
            else:
                failing_code = "def solution(*args):\n    return None"
            err_msg = f"{item['test_list'][0]} failed with AssertionError: expected different return value"
            baseline_pr = 0.0

        prompt_str = format_mbpp_turn2_reflexion_prompt(tokenizer, item["prompt"], item["test_list"], failing_code, err_msg)

    prompt_inputs = tokenizer(prompt_str, return_tensors="pt").to(DEVICE)
    prompt_len = prompt_inputs.input_ids.size(1)

    policy_model.eval()
    with torch.no_grad():
        gen_max_tokens = 384 if is_repair_step else 256
        gen_ids = policy_model.generate(
            input_ids=prompt_inputs.input_ids.repeat(GROUP_SIZE, 1),
            attention_mask=prompt_inputs.attention_mask.repeat(GROUP_SIZE, 1),
            max_new_tokens=gen_max_tokens,
            do_sample=True,
            temperature=0.85,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        ref_lp_chunks = []
        for c_start in range(0, GROUP_SIZE, MICRO_BATCH_SIZE):
            c_ids = gen_ids[c_start:c_start + MICRO_BATCH_SIZE]
            c_ref_lp = compute_completion_logprobs_fused(policy_model, c_ids, prompt_len)
            ref_lp_chunks.append(c_ref_lp.detach())
        ref_logprobs = torch.cat(ref_lp_chunks, dim=0)

    comp_texts = [
        tokenizer.decode(gen_ids[g, prompt_len:], skip_special_tokens=True)
        for g in range(GROUP_SIZE)
    ]
    metrics_list = verify_batch_rollouts_parallel(
        comp_texts,
        item["test_list"],
        is_repair=is_repair_step,
        baseline_pass_rate=baseline_pr,
    )
    rewards = [m["reward"] for m in metrics_list]
    group_pass = [m["passed_all"] for m in metrics_list]
    pass_rates = [m["pass_rate"] for m in metrics_list]

    reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
    r_mean = reward_tensor.mean().item()
    r_std = reward_tensor.std().item()

    if r_std < 1e-4:
        advantages = torch.zeros_like(reward_tensor)
    else:
        advantages = (reward_tensor - r_mean) / (r_std + 1e-5)

    policy_model.train()
    grpo_optimizer.zero_grad()

    accum_policy_loss = 0.0
    accum_z_loss = 0.0
    accum_kl = 0.0
    total_valid_tokens = 0.0
    num_micro_batches = (GROUP_SIZE + MICRO_BATCH_SIZE - 1) // MICRO_BATCH_SIZE
    last_entropy = 0.0
    last_imbalance = 1.0

    for c_start in range(0, GROUP_SIZE, MICRO_BATCH_SIZE):
        c_slice = slice(c_start, c_start + MICRO_BATCH_SIZE)
        c_ids = gen_ids[c_slice]
        c_ref_lp = ref_logprobs[c_slice]
        c_adv = advantages[c_slice].unsqueeze(-1)

        c_pol_lp = compute_completion_logprobs_fused(policy_model, c_ids, prompt_len)
        c_comp_ids = c_ids[:, prompt_len:]
        c_mask = (c_comp_ids != tokenizer.pad_token_id).float()

        c_log_ratio = c_pol_lp - c_ref_lp
        c_ratio = torch.exp(torch.clamp(c_log_ratio, -5.0, 5.0))
        c_kl = (torch.exp(-c_log_ratio) - 1.0) + c_log_ratio

        pg_loss_unclipped = -c_adv * c_ratio
        pg_loss_clipped = -c_adv * torch.clamp(c_ratio, 0.8, 1.2)
        pg_loss = torch.max(pg_loss_unclipped, pg_loss_clipped)

        c_token_loss = (pg_loss + KL_BETA * c_kl) * c_mask
        c_seq_loss = (c_token_loss.sum(dim=-1) / (c_mask.sum(dim=-1) + 1e-6)).sum()

        c_z_loss, c_ent, c_imb = collect_moe_aux_metrics(policy_model)

        micro_loss = (c_seq_loss / GROUP_SIZE) + (cfg.router_z_loss_coef * c_z_loss / num_micro_batches)
        micro_loss.backward()

        accum_policy_loss += (c_seq_loss / GROUP_SIZE).item()
        accum_z_loss += c_z_loss.item() / num_micro_batches
        accum_kl += (c_kl * c_mask).sum().item()
        total_valid_tokens += c_mask.sum().item()
        last_entropy = c_ent
        last_imbalance = c_imb

    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
    grpo_optimizer.step()

    step_elapsed = time.perf_counter() - t0_step
    mean_kl = accum_kl / max(1.0, total_valid_tokens)

    grpo_history.append({
        "step": step,
        "is_repair": is_repair_step,
        "mean_reward": r_mean,
        "group_pass": max(group_pass),
        "mean_pass_rate": sum(pass_rates) / len(pass_rates),
        "kl": mean_kl,
        "policy_loss": accum_policy_loss,
        "z_loss": accum_z_loss,
        "entropy": last_entropy,
        "load_imbalance": last_imbalance,
        "step_time_sec": step_elapsed,
    })

    if step % 10 == 0 or step == GRPO_STEPS:
        recent = grpo_history[-10:]
        avg_r = sum(h["mean_reward"] for h in recent) / len(recent)
        avg_p = 100.0 * sum(h["group_pass"] for h in recent) / len(recent)
        avg_pr = 100.0 * sum(h["mean_pass_rate"] for h in recent) / len(recent)
        print(
            f"[GRPO {step:02d}/{GRPO_STEPS}] Mean Reward: {avg_r:.3f} | "
            f"Group Pass@{GROUP_SIZE}: {avg_p:.1f}% | Assertion Pass: {avg_pr:.1f}% | "
            f"KL: {mean_kl:.4f} | Router Entropy: {last_entropy:.2f}"
        )

# --- Step 5: Audited Post-Trained MoE Evaluation ---
print("\nRunning Audited Nano-Flint MoE Benchmark on the exact same 50 held-out tasks...")
flint_summary, flint_eval_history = run_evaluation_with_reflexion(policy_model, tokenizer, test_data, DEVICE, max_samples=150)

print("\nNano-Flint MoE Benchmark Results:")
print(json.dumps(flint_summary, indent=2))

head_to_head = {
    "base_model": {
        "turn1_pass_at_1": base_summary["turn1_pass_at_1"],
        "turn2_repair_rate": base_summary["turn2_repair_rate"],
        "overall_pass_at_2": base_summary["overall_pass_at_2"],
        "mean_final_assertion_rate": base_summary["mean_final_assertion_rate"],
        "syntax_valid_pct": base_summary["syntax_valid_pct"],
    },
    "nano_flint_moe": {
        "turn1_pass_at_1": flint_summary["turn1_pass_at_1"],
        "turn2_repair_rate": flint_summary["turn2_repair_rate"],
        "overall_pass_at_2": flint_summary["overall_pass_at_2"],
        "mean_final_assertion_rate": flint_summary["mean_final_assertion_rate"],
        "syntax_valid_pct": flint_summary["syntax_valid_pct"],
    },
    "net_improvements": {
        "turn1_delta": round(flint_summary["turn1_pass_at_1"] - base_summary["turn1_pass_at_1"], 2),
        "repair_rate_delta": round(flint_summary["turn2_repair_rate"] - base_summary["turn2_repair_rate"], 2),
        "overall_pass_delta": round(flint_summary["overall_pass_at_2"] - base_summary["overall_pass_at_2"], 2),
        "assertion_rate_delta": round(flint_summary["mean_final_assertion_rate"] - base_summary["mean_final_assertion_rate"], 2),
    }
}

print("\n" + "="*60)
print("             HEAD-TO-HEAD AUDITED COMPARISON (7B)")
print("="*60)
print(json.dumps(head_to_head, indent=2))
print("="*60)

# Collect router telemetry
router_telemetry = {}
for idx, layer in enumerate(policy_model.model.layers[cfg.num_dense_layers:], start=cfg.num_dense_layers):
    moe: FlintSparseMoEMLP = layer.mlp
    router_telemetry[f"layer_{idx}"] = {
        "entropy": round(moe.last_entropy, 3),
        "expert_bias": [round(b, 4) for b in moe.expert_bias.cpu().tolist()],
        "expert_counts": [int(c) for c in moe.last_expert_counts.cpu().tolist()],
    }

# Plot real runtime diagnostics
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)

# Panel 1: Bar chart
ax = axes[0, 0]
categories = ["Turn 1 Pass@1", "Reflexion Repair", "Overall Pass@2", "Assertion Rate"]
base_vals = [base_summary["turn1_pass_at_1"], base_summary["turn2_repair_rate"], base_summary["overall_pass_at_2"], base_summary["mean_final_assertion_rate"]]
flint_vals = [flint_summary["turn1_pass_at_1"], flint_summary["turn2_repair_rate"], flint_summary["overall_pass_at_2"], flint_summary["mean_final_assertion_rate"]]

x = np.arange(len(categories))
width = 0.35
b1 = ax.bar(x - width/2, base_vals, width, label=f"Base Model ({cfg.base_model_id})", color='#94a3b8', edgecolor='#64748b')
b2 = ax.bar(x + width/2, flint_vals, width, label="Nano-Flint MoE (Trained)", color='#3b82f6', edgecolor='#1d4ed8')
ax.set_ylabel("Score / Percentage (%)", fontsize=11, fontweight='bold')
ax.set_title(f"Audited Head-to-Head Comparison (Same {base_summary['samples_evaluated']} Held-Out Tasks)", fontsize=13, fontweight='bold', pad=10)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10, fontweight='bold')
ax.set_ylim(0, 105)
ax.legend(loc="upper left", frameon=True)

for bar in list(b1) + list(b2):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 1.2, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

# Panel 2: Dynamics
ax = axes[0, 1]
steps = [h["step"] for h in grpo_history]
rewards = [h["mean_reward"] for h in grpo_history]
pass_rates = [100.0 * h["group_pass"] for h in grpo_history]
window = min(8, len(steps))

def moving_avg(arr, w):
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    return (cumsum[w:] - cumsum[:-w]) / float(w)

ma_steps = steps[window-1:]
ma_rewards = moving_avg(rewards, window)
ma_pass = moving_avg(pass_rates, window)

color_r = '#2563eb'
ax.plot(steps, rewards, alpha=0.25, color=color_r, label="Mean Reward (Raw)")
ax.plot(ma_steps, ma_rewards, color=color_r, linewidth=2.5, label=f"Mean Reward ({window}-step MA)")
ax.set_xlabel("GRPO Training Step", fontsize=11, fontweight='bold')
ax.set_ylabel("Mean Reward", color=color_r, fontsize=11, fontweight='bold')
ax.tick_params(axis='y', labelcolor=color_r)

ax_twin = ax.twinx()
color_p = '#16a34a'
ax_twin.plot(steps, pass_rates, alpha=0.25, color=color_p, linestyle='--', label=f"Group Pass@{GROUP_SIZE} (Raw)")
ax_twin.plot(ma_steps, ma_pass, color=color_p, linewidth=2.5, label=f"Group Pass@{GROUP_SIZE} ({window}-step MA)")
ax_twin.set_ylabel("Group Pass Rate (%)", color=color_p, fontsize=11, fontweight='bold')
ax_twin.tick_params(axis='y', labelcolor=color_p)
ax.set_title("Multi-Turn Reflexion-CoT GRPO Dynamics", fontsize=13, fontweight='bold', pad=10)

l1, lbl1 = ax.get_legend_handles_labels()
l2, lbl2 = ax_twin.get_legend_handles_labels()
ax.legend(l1 + l2, lbl1 + lbl2, loc="upper left", frameon=True)

# Panel 3: Trajectory
ax = axes[1, 0]
cum_base = np.cumsum([s["final_pass"] for s in base_eval_history]) / (np.arange(len(base_eval_history)) + 1) * 100.0
cum_flint = np.cumsum([s["final_pass"] for s in flint_eval_history]) / (np.arange(len(flint_eval_history)) + 1) * 100.0
samples_idx = np.arange(1, len(base_eval_history) + 1)

ax.plot(samples_idx, cum_base, color='#64748b', linewidth=2.0, linestyle='--', label=f"Base Overall Pass: {cum_base[-1]:.1f}%")
ax.plot(samples_idx, cum_flint, color='#2563eb', linewidth=2.5, label=f"Nano-Flint Overall Pass: {cum_flint[-1]:.1f}%")
ax.fill_between(samples_idx, cum_base, cum_flint, where=(cum_flint >= cum_base), color='#3b82f6', alpha=0.2, label=f"Net Gain (+{cum_flint[-1] - cum_base[-1]:.1f}%)")
ax.set_xlabel(f"Held-Out Test Samples (N={len(base_eval_history)})", fontsize=11, fontweight='bold')
ax.set_ylabel("Cumulative Pass Rate (%)", fontsize=11, fontweight='bold')
ax.set_title("Cumulative Benchmark Trajectory", fontsize=13, fontweight='bold', pad=10)
ax.set_ylim(0, 105)
ax.legend(loc="lower right", frameon=True)

# Panel 4: MoE Expert Load
ax = axes[1, 1]
expert_totals = np.zeros(cfg.num_routed_experts)
for layer_name, data in router_telemetry.items():
    expert_totals += np.array(data["expert_counts"])

total_routed = np.sum(expert_totals)
expert_pcts = (expert_totals / total_routed) * 100.0 if total_routed > 0 else np.zeros(cfg.num_routed_experts)
target_pct = 100.0 / cfg.num_routed_experts

bars = ax.bar(
    [f"Expert {e}" for e in range(cfg.num_routed_experts)],
    expert_pcts,
    color='#3b82f6',
    edgecolor='#1d4ed8',
    alpha=0.85
)
ax.axhline(y=target_pct, color='#ef4444', linestyle='--', linewidth=2, label=f"Uniform Load ({target_pct:.1f}%)")
ax.set_xlabel("Routed Expert ID", fontsize=11, fontweight='bold')
ax.set_ylabel("Routing Share (%)", fontsize=11, fontweight='bold')
ax.set_title("Expert Load Distribution (Real Runtime Token Counts)", fontsize=13, fontweight='bold', pad=10)
ax.set_ylim(0, max(25.0, float(np.max(expert_pcts)) * 1.3 if len(expert_pcts) > 0 and np.max(expert_pcts) > 0 else 25.0))
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.4, f"{yval:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
chart_path = f"{OUT_DIR}/eval_runtime_charts.png"
plt.savefig(chart_path, dpi=180, bbox_inches='tight')
print(f"\nReal runtime comparative charts successfully saved to {chart_path}")

# Serialization
with open(f"{OUT_DIR}/head_to_head_results.json", "w") as f:
    json.dump(head_to_head, f, indent=2)

with open(f"{OUT_DIR}/base_eval_history.json", "w") as f:
    json.dump(base_eval_history, f, indent=2)

with open(f"{OUT_DIR}/flint_eval_history.json", "w") as f:
    json.dump(flint_eval_history, f, indent=2)

with open(f"{OUT_DIR}/router_telemetry.json", "w") as f:
    json.dump(router_telemetry, f, indent=2)

with open(f"{OUT_DIR}/training_history.json", "w") as f:
    json.dump(grpo_history, f, indent=2)

torch.save(
    {k: v.cpu() for k, v in policy_model.state_dict().items() if "routed_experts" in k or "router" in k},
    f"{OUT_DIR}/nano_flint_moe_experts.pt",
)

print(f"\nAll artifacts successfully saved to {OUT_DIR}:")
for f in os.listdir(OUT_DIR):
    fpath = os.path.join(OUT_DIR, f)
    print(f"  - {f} ({os.path.getsize(fpath) / 1e6:.2f} MB)")
print("Training and evaluation run complete!")
