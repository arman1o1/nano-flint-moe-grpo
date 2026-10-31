# Audited Head-to-Head Report: Nano-Flint 7B MoE (150-Task Benchmark)

Audited empirical benchmark comparing stock **`Qwen/Qwen2.5-Coder-7B-Instruct`** against the upcycled **`Nano-Flint 7B Sparse MoE`** (Rank-128 adapters, 8 routed + 1 shared expert, Top-2 routing, Residual Scaling $\alpha = 0.5$) trained via Group Relative Policy Optimization (GRPO) on **Google Colab** with an **NVIDIA A100-SXM4-40GB GPU**.

---

## 1. Executive Summary

- **Foundation Backbone**: `Qwen/Qwen2.5-Coder-7B-Instruct` (7.61B parameters in `torch.bfloat16`).
- **MoE Upcycling Architecture**: 26 MLP blocks (layers 2–27) converted to Sparse MoE MLP blocks with 1 shared base expert + 8 routed low-rank experts (Rank-128 bottleneck adapters with residual scaling factor $0.5$), adding **191.59M trainable parameters** (2.5% parameter budget).
- **Benchmark Scale & Horizon**: Evaluated sequentially on **150 held-out MBPP test tasks** with real Python execution assertions in isolated subprocess sandboxes under a Bounded-Horizon Multi-Turn Reflexion-CoT protocol:
  - **Turn 1 (First-Shot)**: Strict budget of `max_new_tokens=256` (`<think>...</think>` reasoning + ````python```` implementation).
  - **Turn 2 (Reflexion Repair)**: Expanded budget of `max_new_tokens=384` (error trace diagnosis + full patched implementation).
- **Core Results**:
  1. **Turn 1 First-Shot Pass@1**: **78.67% (118 / 150)** for Nano-Flint 7B MoE vs **32.00% (48 / 150)** for Stock Base (**+46.67% net gain**, **2.46x improvement**).
  2. **Overall Solved Rate (Pass@2)**: **82.67% (124 / 150)** for Nano-Flint 7B MoE vs **79.33% (119 / 150)** for Stock Base (**+3.34% net gain**, **+5 more tasks solved**).
  3. **Mean Final Assertion Rate**: **86.44%** for Nano-Flint 7B MoE vs **81.33%** for Stock Base (**+5.11% net gain**).
  4. **Python Syntax Validity**: **99.33%** for Nano-Flint 7B MoE vs **92.00%** for Stock Base (**+7.33% net gain**).
  5. **Inference Latency (150 Tasks)**: **1712.81s (~28.5 min)** for Nano-Flint 7B MoE vs **2272.16s (~37.9 min)** for Stock Base (**559.35s faster, 24.6% latency reduction**).
  6. **Expert Load Balance**: Stable token distribution across all 8 experts (**11.8% to 13.4%** vs 12.5% uniform target, router entropy $H = 2.02$).

---

## 2. Audited Head-to-Head Benchmark Results

All metrics evaluated sequentially across the exact same **150 held-out MBPP test tasks** with real Python execution assertions in isolated subprocess sandboxes:

| Metric | Stock `Qwen2.5-Coder-7B-Instruct` | Nano-Flint 7B MoE (GRPO Trained) | Net Delta |
| :--- | :---: | :---: | :---: |
| **Syntax Validity (%)** | 92.00% | **99.33%** | **+7.33%** |
| **Turn 1 Pass@1 (%)** | 32.00% (48 / 150) | **78.67% (118 / 150)** | **+46.67% (2.46x)** |
| **Overall Solved Pass@2 (%)** | 79.33% (119 / 150) | **82.67% (124 / 150)** | **+3.34% (+5 tasks)** |
| **Mean Final Assertion Rate (%)** | 81.33% | **86.44%** | **+5.11%** |
| **Turn 2 Repairs (Count)** | 71 repaired (out of 102 failed) | 6 repaired (out of 32 failed) | — |
| **Turn 2 Repair Rate (%)** | 69.61% | 18.75% | -50.86% *(Ceiling Effect)* |
| **150-Task Eval Wall-Clock Time** | 2272.16s (~37.9 min) | **1712.81s (~28.5 min)** | **-559.35s (-24.6%)** |

---

## 3. Detailed Failure & Repair Differential Analysis

Evaluating repair rate in isolation creates an apparent paradox due to conditioning on unequal pools:

| Dimension | Stock `Qwen2.5-Coder-7B-Instruct` | Nano-Flint 7B MoE | Analysis |
| :--- | :---: | :---: | :---: |
| **Turn 1 Failures (Repair Candidates)** | **102 tasks** | **32 tasks** | Base failed 3.2x more tasks on Turn 1 due to verbose `<think>` rambling. |
| **Pool Difficulty** | Mostly easy & medium tasks | Hardest residual edge cases | Nano-Flint already cleared 118 tasks upfront. |
| **Turn 2 Repairs** | 71 / 102 (69.61%) | 6 / 32 (18.75%) | Repairing easy tasks with 384 tokens is easier than fixing hard algorithmic logic. |
| **Final Solved Total** | 119 / 150 | **124 / 150** | **Nano-Flint solved 5 more total tasks than Base.** |
| **Unique Tasks Solved** | 12 tasks unique to Base | **17 tasks unique to Nano-Flint** | Nano-Flint solved +5 net unique problems. |
| **Commonly Solved Tasks** | 107 tasks | 107 tasks | Both models solved these tasks. |
| **Unsolved by Either Model** | 14 tasks | 14 tasks | Genuinely difficult algorithmic challenges. |

---

## 4. Real Runtime Telemetry Charts

![Nano-Flint 7B MoE Diagnostic Telemetry](file:///C:/Users/admin/.gemini/antigravity/brain/78fc7608-23c6-40fc-bb9f-310af978714b/eval_runtime_charts_7b.png)

### Telemetry Breakdown
1. **Panel 1 (Top Left) — Audited Head-to-Head Comparison (N=150)**: 
   - Nano-Flint MoE leads on **Turn 1 Pass@1 (78.7% vs 32.0%)**, **Overall Pass@2 (82.7% vs 79.3%)**, and **Assertion Pass Rate (86.4% vs 81.3%)**.
2. **Panel 2 (Top Right) — Multi-Turn Reflexion-CoT GRPO Dynamics**:
   - 45 GRPO optimization steps with $G=6$ rollouts per task.
   - Mean reward steadily tracks between **+1.85 and +2.55**, with 8-step moving-average Group Pass@6 maintaining between **75% and 90%**.
3. **Panel 3 (Bottom Left) — Cumulative Benchmark Trajectory (N=150)**:
   - Step-by-step cumulative solve rate across all 150 held-out tasks. Nano-Flint MoE maintains a sustained lead across the entire test set (blue shaded area, **+3.34% net gain**).
4. **Panel 4 (Bottom Right) — Expert Load Distribution**:
   - Target uniform load: **12.5%** per expert.
   - Measured runtime routing shares across all 26 MoE layers:
     - Expert 0: **12.2%** | Expert 1: **13.4%** | Expert 2: **13.1%** | Expert 3: **12.1%**
     - Expert 4: **12.6%** | Expert 5: **12.4%** | Expert 6: **11.8%** | Expert 7: **12.5%**
   - Maximum deviation from equilibrium is just **0.9%**, with router entropy holding solid at $H = 2.02$ ($\approx \ln 8 = 2.079$).

---

## 5. Hardware & Upcycling Architecture

```mermaid
graph TD
    subgraph Transformer Layer [Transformer Layers 2..27]
        Input["Hidden State X: 3584-dim"] --> Attn["Self-Attention / RoPE"]
        Attn --> LayerNorm["Post-Attention LayerNorm"]
        LayerNorm --> SharedExp["Shared Expert: Frozen Base SwiGLU MLP"]
        LayerNorm --> Router["MoE Router: Linear 3584 -> 8"]
        Router --> Softmax["Softmax + Expert Bias"]
        Softmax --> TopK["Top-2 Gating Selection"]
        TopK --> E1["Expert 1: SiLU Rank-128 * 0.5"]
        TopK --> E2["Expert 2: SiLU Rank-128 * 0.5"]
        TopK --> En["Expert 8: SiLU Rank-128 * 0.5"]
        SharedExp --> Sum["Accumulate Output"]
        E1 --> Sum
        E2 --> Sum
        En --> Sum
        Sum --> Out["Residual Add + Next Layer"]
    end
```

| Parameter Category | Specification |
| :--- | :--- |
| **Base Model Backbone** | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| **Layer Count Upcycled** | 26 of 28 MLP blocks (Layers 2 to 27) |
| **Expert Topology** | 1 Shared Base Expert + 8 Routed Experts (Top-2 Active) |
| **Adapter Architecture** | Down-projection ($3584 \to 128$) $\to$ SiLU $\to$ Up-projection ($128 \to 3584$) $\times 0.5$ |
| **Total Model Parameters** | 7,807.20M |
| **Trainable MoE Parameters** | 191.59M (2.5% of backbone) |
| **Precision** | `torch.bfloat16` with FP32 routing logits and adapters |

---

## 6. Artifact & Deliverable Inventory

All release artifacts are archived locally in `./colab_out_7b/`:

- [head_to_head_results.json](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_out_7b/head_to_head_results.json): Audited comparative metrics.
- [base_eval_history.json](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_out_7b/base_eval_history.json) & [flint_eval_history.json](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_out_7b/flint_eval_history.json): Per-task records for all 150 held-out MBPP tasks.
- [training_history.json](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_out_7b/training_history.json) & [router_telemetry.json](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_out_7b/router_telemetry.json): GRPO step metrics and token routing counts.
- [eval_runtime_charts_7b.png](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_out_7b/eval_runtime_charts_7b.png): 4-panel 2400x1800 high-resolution runtime diagnostics.
- [colab_train_7b.py](file:///c:/Users/admin/Downloads/karggle-projects/Nano%20Flint%20Moe%20Grpo/colab_train_7b.py): Complete, runnable 150-task benchmark pipeline.
