import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(14, 9), dpi=220)
ax.set_xlim(0, 14)
ax.set_ylim(0, 9.5)
ax.axis("off")
fig.patch.set_facecolor("#0f172a")
ax.set_facecolor("#0f172a")

# Title & Subtitle
ax.text(
    7.0, 9.05,
    "Nano-Flint 7B Sparse MoE Architecture (Layers 2–27)",
    ha="center", va="center", fontsize=16, fontweight="bold", color="#f8fafc"
)
ax.text(
    7.0, 8.62,
    "Qwen2.5-Coder-7B-Instruct Backbone  •  1 Frozen Shared SwiGLU Expert + 8 Routed Low-Rank (r=128) Experts",
    ha="center", va="center", fontsize=10.5, color="#94a3b8"
)

# Outer container box for Transformer Layer
container = FancyBboxPatch(
    (0.6, 0.5), 12.8, 7.8,
    boxstyle="round,pad=0.15,rounding_size=0.25",
    facecolor="#1e293b", edgecolor="#334155", linewidth=1.8, zorder=1
)
ax.add_patch(container)

def draw_box(x, y, w, h, title, subtitle="", bg="#1e3a8a", border="#3b82f6", title_color="#ffffff", sub_color="#cbd5e1", title_size=10.5, sub_size=8.8):
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.15",
        facecolor=bg, edgecolor=border, linewidth=1.6, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x, y + h*0.16, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x, y - h*0.20, subtitle, ha="center", va="center", fontsize=sub_size, color=sub_color, zorder=4)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=4)

def draw_arrow(x1, y1, x2, y2, color="#64748b", lw=1.8, rad=0.0):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=2
    )
    ax.add_patch(arrow)

# Top Stack: Input -> Self-Attention -> Post-Attention RMSNorm
draw_box(7.0, 7.65, 4.4, 0.72, "Hidden State Input  X", "Shape: [Batch, Seq, 3584]  (BF16)", bg="#0f172a", border="#475569")
draw_box(7.0, 6.55, 4.8, 0.72, "Grouped-Query Self-Attention + RoPE", "28 Q Heads / 4 KV Heads  (Frozen Base)", bg="#1e293b", border="#64748b")
draw_box(7.0, 5.45, 4.4, 0.72, "Post-Attention RMSNorm", "Normalized Hidden Representation", bg="#0f172a", border="#475569")

draw_arrow(7.0, 7.29, 7.0, 6.91, color="#94a3b8")
draw_arrow(7.0, 6.19, 7.0, 5.81, color="#94a3b8")

# Left Branch: Shared Expert
draw_box(
    2.7, 3.35, 3.4, 1.35,
    "Shared Base Expert",
    "Frozen SwiGLU MLP\n3584 → 18944 → 3584 (BF16)",
    bg="#0f172a", border="#64748b", title_color="#e2e8f0", sub_color="#94a3b8"
)

# Right Branch: Router + Softmax + Top-2 Gating
draw_box(
    9.2, 4.35, 5.0, 0.74,
    "MoE Linear Router  +  Z-Loss",
    "Linear(3584 → 8, FP32)  |  λ_z = 1e-3",
    bg="#172554", border="#3b82f6", title_color="#93c5fd", sub_color="#bfdbfe"
)
draw_box(
    9.2, 3.35, 5.0, 0.74,
    "Softmax  +  Auxiliary-Loss-Free Bias",
    "Top-2 Active Selection  |  Δb = η · sign(target - load)",
    bg="#172554", border="#3b82f6", title_color="#93c5fd", sub_color="#bfdbfe"
)

# Split arrows from Post-Attention RMSNorm
draw_arrow(5.8, 5.09, 2.7, 4.03, color="#94a3b8", rad=0.12)
draw_arrow(8.2, 5.09, 9.2, 4.72, color="#60a5fa", rad=-0.08)
draw_arrow(9.2, 3.98, 9.2, 3.72, color="#60a5fa")

# Routed Experts Row
expert_x = [6.0, 9.2, 12.1]
expert_titles = [
    ("Routed Expert 1", "Down(3584→128) → SiLU\nUp(128→3584) × 0.5"),
    ("Routed Expert 2", "Down(3584→128) → SiLU\nUp(128→3584) × 0.5"),
    ("Routed Experts 3..8", "6 Additional Rank-128\nLow-Rank Adapters (FP32)")
]

for idx, (ex, (etitle, esub)) in enumerate(zip(expert_x, expert_titles)):
    bg_col = "#1e3a8a" if idx < 2 else "#1e293b"
    bd_col = "#3b82f6" if idx < 2 else "#475569"
    draw_box(ex, 2.10, 2.75, 0.96, etitle, esub, bg=bg_col, border=bd_col, title_size=9.8, sub_size=8.2)
    draw_arrow(9.2, 2.98, ex, 2.58, color="#3b82f6" if idx < 2 else "#64748b")

# Bottom Accumulation & Residual Output
draw_box(
    7.0, 0.95, 6.6, 0.76,
    "Weighted Sum  +  Residual Connection",
    "Y = X + Shared_MLP(X) + Σ w_k · Expert_k(X)   →   Next Layer",
    bg="#064e3b", border="#10b981", title_color="#a7f3d0", sub_color="#d1fae5"
)

# Arrows into Accumulation
draw_arrow(2.7, 2.67, 5.2, 1.33, color="#94a3b8", rad=0.12)
draw_arrow(6.0, 1.62, 6.4, 1.33, color="#3b82f6")
draw_arrow(9.2, 1.62, 7.6, 1.33, color="#3b82f6")
draw_arrow(12.1, 1.62, 8.6, 1.33, color="#64748b", rad=-0.10)

plt.tight_layout()
out_paths = [
    "architecture_diagram.png",
    "colab_out_7b/architecture_diagram.png",
    r"C:\Users\admin\.gemini\antigravity\brain\78fc7608-23c6-40fc-bb9f-310af978714b\architecture_diagram.png"
]
for p in out_paths:
    parent = os.path.dirname(p)
    if parent:
        os.makedirs(parent, exist_ok=True)
    plt.savefig(p, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())

print("Saved high-resolution architecture_diagram.png!")
