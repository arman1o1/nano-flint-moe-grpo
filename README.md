# Nano-Flint 7B MoE: Sparse Upcycling & Bounded-Horizon Reflexion-CoT GRPO

[![CI](https://github.com/arman1o1/nano-flint-moe-grpo/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/nano-flint-moe-grpo/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![Backbone: Qwen2.5-Coder-7B](https://img.shields.io/badge/Backbone-Qwen2.5--Coder--7B--Instruct-6366f1.svg)](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)

**Nano-Flint 7B MoE** sparse-upcycles a dense `Qwen/Qwen2.5-Coder-7B-Instruct` backbone into a **1 Shared + 8 Routed Low-Rank Mixture-of-Experts (MoE)** architecture (Rank-128 bottleneck adapters across layers 2–27, Top-2 gating with auxiliary-loss-free load balancing) and trains it with **Multi-Turn Reflexion-CoT Group Relative Policy Optimization (GRPO)** verified against Python unit tests.

## Key Highlights (150 Held-Out MBPP Tasks on NVIDIA A100)

When reasoning step-by-step inside `<think>...</think>` tags under a **256-token real-time inference budget**, stock instruction-tuned code models over-allocate tokens to verbose natural-language monologue and truncate their code blocks. Nano-Flint 7B MoE learns to emit dense, high-signal algorithmic specifications inside `<think>` before immediately generating executable Python code:

- **+46.67% First-Shot Pass@1**: **78.67% (118 / 150)** vs **32.00% (48 / 150)** on Stock `Qwen2.5-Coder-7B-Instruct` (**2.46x** first-shot improvement).
- **+3.34% Overall Solved Rate (Pass@2)**: **82.67% (124 / 150)** vs **79.33% (119 / 150)** after Turn 2 Reflexion self-repair.
- **+5.11% Assertion Coverage**: **86.44%** vs **81.33%** mean unit-test assertion pass rate.
- **+7.33% Python Syntax Validity**: **99.33%** vs **92.00%** syntax validity.
- **24.6% Faster Evaluation Runtime**: **1,712.8s (~28.5 min)** vs **2,272.2s (~37.9 min)** across 150 tasks.
- **Zero Expert Collapse**: Routed token share remains balanced between **11.8% and 13.4%** across all 8 experts (ideal uniform: `12.5%`, mean per-layer eval entropy $H = 1.76$ vs theoretical maximum $\ln 8 \approx 2.08$; final GRPO training-step entropy $H = 2.02$).

![Nano-Flint 7B MoE Diagnostic Telemetry](./eval_runtime_charts_7b.png)

## Audited Head-to-Head Benchmark (N = 150)

Evaluated sequentially on the exact same **150 held-out MBPP Sanitized test tasks** (`Turn 1: max_new_tokens=256`, `Turn 2 Reflexion Repair: max_new_tokens=384`):

| Metric | Stock `Qwen2.5-Coder-7B-Instruct` | Nano-Flint 7B MoE (Trained) | Net Improvement |
| :--- | :---: | :---: | :---: |
| **Turn 1 Pass@1 (First-Shot)** | 32.00% (48 / 150) | **78.67% (118 / 150)** | **+46.67% (2.46x)** |
| **Overall Solved Rate (Pass@2)** | 79.33% (119 / 150) | **82.67% (124 / 150)** | **+3.34% (+5 tasks)** |
| **Mean Final Assertion Rate** | 81.33% | **86.44%** | **+5.11%** |
| **Python Syntax Validity** | 92.00% | **99.33%** | **+7.33%** |
| **150-Task Eval Wall-Clock Time** | 2,272.16s (~37.9 min) | **1,712.81s (~28.5 min)** | **-559.35s (24.6% faster)** |
| **MoE Expert Load Share** | – | **11.8% – 13.4%** (Target: 12.5%) | Zero collapse (eval mean $H = 1.76$) |

### Failure Pool & Reflexion Differential Analysis

| Task Breakdown | Stock `Qwen2.5-Coder-7B` | Nano-Flint 7B MoE | Insight |
| :--- | :---: | :---: | :--- |
| **Solved on Turn 1 (256 tokens)** | 48 | **118** | Nano-Flint solves **+70 more tasks** on the first shot without needing retries. |
| **Turn 1 Failures (Repair Pool)** | 102 (mostly easy cutoffs) | **32 (hardest edge cases)** | Stock Base failed 3.2x more tasks on Turn 1 due to verbose `<think>` truncation. |
| **Solved on Turn 2 Repair (384 tokens)** | 71 / 102 | 6 / 32 | Relaxing Turn 2 to 384 tokens lets Base recover easy tasks; Flint faces only the hardest residual tasks. |
| **Final Solved Total (Pass@2)** | 119 / 150 | **124 / 150** | Nano-Flint solves **17 unique tasks** that Base failed across both turns. |

## Architecture & Training Pipeline

![Nano-Flint 7B Sparse MoE Architecture](./architecture_diagram.png)

### 1. Sparse MoE Upcycling (`FlintSparseMoEMLP`)
- **Frozen Shared Expert**: Preserves the pre-trained SwiGLU MLP weights in hardware-aware precision (`bfloat16` on A100/H100, `float16` on older CUDA, `float32` on CPU).
- **8 Routed Low-Rank Experts (`Rank = 128`)**: Initialized via modular strided gate projection slicing with controlled Gaussian perturbation ($\sigma = 0.005$) on down-projections (`3584 -> 128`) and zero-initialized up-projections (`128 -> 3584`) scaled by $\alpha = 0.5$.
- **Auxiliary-Loss-Free Load Balancing + Router Z-Loss**: Combines a dynamic per-expert bias buffer ($\Delta b_i = \eta \cdot \text{sign}(\bar{c} - c_i)$) updated only during training with router logit Z-loss ($\lambda_z = 10^{-3}$) to prevent routing collapse without distorting policy gradients.
- **Parameter Efficiency**: Adds **191.59M trainable FP32 parameters** (2.5% of the 7.81B total model parameters).

### 2. Two-Stage Training Protocol
1. **Stage 1 – Router & Format Warm-Up (50 steps, `lr=8e-5`)**: Alternates 50/50 between Turn 1 concise `<think>` synthesis and Turn 2 structured 3-step error diagnosis (`Root Cause`, `Value Trace`, `Minimal Patch`) so experts specialize early without exceeding the token horizon.
2. **Stage 2 – Dynamic Multi-Turn Reflexion-CoT GRPO (45 steps, $G=6$ rollouts, `lr=2e-5`, $\beta_{\text{KL}}=0.04$)**: Samples groups of 6 completions per task, scores syntax validity, bounded `<think>` conciseness, and unit-test pass rates (using Python `-I` isolated-mode subprocess execution by default or a pluggable `CodeRunner`), and applies clipped GRPO + Schulman KL updates.

## Repository Structure

```text
├── pyproject.toml                           # Hatchling package metadata, nano-flint CLI, ruff/mypy/pytest config
├── .github/workflows/ci.yml                 # CPU CI matrix (Python 3.10–3.12): ruff, mypy, pytest, CLI smoke checks
├── src/nano_flint_moe_grpo/
│   ├── config.py                            # Typed configs & hardware-aware device/dtype/seeding helpers
│   ├── moe.py                               # LowRankExpertAdapter, FlintSparseMoEMLP, upcycle_model & telemetry
│   ├── prompts.py                           # Turn 1 synthesis & Turn 2 Reflexion prompt builders
│   ├── rollout_scoring.py                   # AST validation, GRPO reward shaping & pluggable CodeRunner protocol
│   ├── grpo.py                              # Fused log-probs, NaN-safe group advantages, Warm-Up & GRPO loops
│   ├── eval.py                              # Two-turn Reflexion evaluation & end-to-end training pipeline
│   ├── charts.py                            # Dynamic JSON-grounded telemetry plots & architecture diagram generator
│   └── cli.py                               # Unified `nano-flint` CLI
├── tests/                                   # Fast CPU-runnable pytest suite
├── colab_train_7b.py                        # Backward-compatible wrapper -> `nano-flint train`
├── generate_polished_charts.py              # Backward-compatible wrapper -> `nano-flint charts`
├── generate_arch_diagram.py                 # Backward-compatible wrapper -> `nano-flint diagram`
├── architecture_diagram.png                 # Nano-Flint 7B Sparse MoE architecture diagram
├── eval_runtime_charts_7b.png               # 4-panel runtime benchmark & router load visualization
├── nano_flint_moe_grpo_blueprint.md         # Architectural design document & mathematical formulation
└── colab_out_7b/                            # Audited 150-task benchmark artifacts (JSON + report)
```

## Quickstart

### 1. Install (Core + Dev Tools)
```bash
pip install -e ".[dev]"
```

For full 7B training on GPU (includes `transformers`, `datasets`, `accelerate`, `seaborn`):
```bash
pip install -e ".[train]"
```

### 2. Inspect Audited Results & Regenerate Figures (CPU)
```bash
# Print verified head-to-head and router telemetry summary from colab_out_7b/
nano-flint audit-summary --results-dir colab_out_7b

# Run rollout verification & reward scoring demo (Python -I subprocess)
nano-flint verify-demo

# Regenerate the 4-panel telemetry chart or architecture diagram
nano-flint charts --results-dir colab_out_7b --output eval_runtime_charts_7b.png
nano-flint diagram --output architecture_diagram.png
```

### 3. Run Full Training & 150-Task Audited Evaluation (NVIDIA A100 40GB)
```bash
nano-flint train --output-dir outputs/nano_flint_release
# Or via the legacy wrapper:
python colab_train_7b.py --output-dir outputs/nano_flint_release
```

### 4. Run Lint, Type Checks & Tests
```bash
ruff check src tests colab_train_7b.py generate_polished_charts.py generate_arch_diagram.py
ruff format --check src tests colab_train_7b.py generate_polished_charts.py generate_arch_diagram.py
mypy src/nano_flint_moe_grpo
pytest -v
```

## License

Released under the [MIT License](LICENSE).
