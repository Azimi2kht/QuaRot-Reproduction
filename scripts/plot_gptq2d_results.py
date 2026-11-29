"""Generate publication-quality figures for the Selectable Part (QuaRot + GPTQ-2D on SmolLM2-1.7B)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_gptq2d"
FIG_DIR = RES_DIR / "figures"


def plot_scaling() -> None:
    p = RES_DIR / "scaling_and_exactness.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    recs = data["scaling_benchmark"]["records"]
    slopes = data["scaling_benchmark"]["empirical_log_log_slopes"]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    series = [
        ("direct_2d_s", f"Algorithm 2 Direct O(n^4) [slope={slopes.get('direct_2d_ge256', 0):.2f}]", "#dc2626", "o--"),
        ("gptq_2d_torch_s", f"GPTQ-2D PyTorch O(n^3) [slope={slopes.get('gptq_2d_torch_ge512', 0):.2f}]", "#ea580c", "s-. "),
        ("gptq_2d_triton_s", f"GPTQ-2D Blocked Triton [slope={slopes.get('gptq_2d_triton_ge1024', 0):.2f}]", "#2563eb", "^-"),
        ("gptq_2d_cudagraph_s", f"GPTQ-2D Triton + CUDA Graph [slope={slopes.get('gptq_2d_cudagraph_ge1024', 0):.2f}]", "#16a34a", "D-"),
    ]
    for key, label, color, fmt in series:
        ns = [r["n"] for r in recs if r[key] is not None]
        ts = [r[key] * 1000.0 for r in recs if r[key] is not None]
        if ns:
            ax.loglog(ns, ts, fmt.strip(), label=label, color=color, linewidth=2, markersize=6)

    ax.set_xlabel("Matrix Dimension n (n x n)")
    ax.set_ylabel("Sweep Time (ms, log scale)")
    ax.set_title(f"GPTQ-2D Asymptotic Scaling on {data['scaling_benchmark'].get('gpu', 'GH200')}")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gptq2d_scaling_cubic_vs_quartic.png", dpi=300)
    plt.close(fig)


def plot_layerwise_loss() -> None:
    # Compare per-layer two-sided objective ratios (1D GPTQ vs GPTQ-2D relative to RTN)
    candidates = [
        ("quarot_gptq2d_kfac_w4a16", "W4A16 (K-FAC)"),
        ("quarot_gptq2d_kfac_w3a16", "W3A16 (K-FAC)"),
        ("quarot_gptq2d_sketchb_w4a16", "W4A16 (Sketch B)"),
    ]
    available = [(cid, lbl) for cid, lbl in candidates if (RES_DIR / cid / "layer_objectives.json").exists()]
    if not available:
        return

    fig, axes = plt.subplots(len(available), 1, figsize=(12, 4.2 * len(available)), squeeze=False)
    for idx, (cid, lbl) in enumerate(available):
        ax = axes[idx, 0]
        recs = json.loads((RES_DIR / cid / "layer_objectives.json").read_text(encoding="utf-8"))
        # Group by projection type across the 24 layers
        proj_types = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"]
        means_1d = []
        means_2d = []
        for pt in proj_types:
            sub = [r for r in recs if r["layer"].endswith(pt)]
            means_1d.append(np.mean([r["ratio_1d_over_rtn"] for r in sub]))
            means_2d.append(np.mean([r["ratio_2d_over_rtn"] for r in sub]))
        x = np.arange(len(proj_types))
        w = 0.35
        ax.bar(x - w / 2, means_1d, w, label="1D GPTQ / RTN", color="#ea580c")
        ax.bar(x + w / 2, means_2d, w, label="GPTQ-2D / RTN", color="#2563eb")
        for b, v in zip(ax.patches[: len(proj_types)], means_1d):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        for b, v in zip(ax.patches[len(proj_types) :], means_2d):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(proj_types)
        ax.set_ylabel("Two-Sided Loss / RTN")
        ax.set_title(f"Mean Two-Sided Objective ||A(Z-X)B||_F^2 Relative to RTN Across 24 Blocks — {lbl}")
        ax.set_ylim(0, max(1.15, max(means_1d) * 1.18))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "gptq2d_layerwise_two_sided_loss.png", dpi=300)
    plt.close(fig)


def plot_ppl_and_kl() -> None:
    # Panel (a) & (b): Focused view of adaptive rounding methods (linear scale so subtle gaps are crisp)
    order_focus = [
        ("baseline", "FP16\nBase"),
        ("quarot_gptq_w4a16", "QuaRot+GPTQ\nW4A16"),
        ("quarot_gptq2d_kfac_w4a16", "QuaRot+2D(KFAC)\nW4A16"),
        ("quarot_gptq2d_sketchb_w4a16", "QuaRot+2D(SkB)\nW4A16"),
        ("quarot_gptq_w3a16", "QuaRot+GPTQ\nW3A16"),
        ("quarot_gptq2d_kfac_w3a16", "QuaRot+2D(KFAC)\nW3A16"),
        ("quarot_gptq2d_sketchb_w3a16", "QuaRot+2D(SkB)\nW3A16"),
        ("quarot_gptq_w4a4kv4", "QuaRot+GPTQ\nW4A4KV4"),
        ("quarot_gptq2d_kfac_w4a4kv4", "QuaRot+2D(KFAC)\nW4A4KV4"),
        ("quarot_gptq2d_sketchb_w4a4kv4", "QuaRot+2D(SkB)\nW4A4KV4"),
    ]
    order_all = order_focus + [
        ("quarot_rtn_w4a16", "QuaRot+RTN\nW4A16"),
        ("quarot_rtn_w3a16", "QuaRot+RTN\nW3A16"),
        ("unrot_gptq_w4a16", "Unrot+GPTQ\nW4A16"),
        ("unrot_gptq2d_kfac_w4a16", "Unrot+2D(KFAC)\nW4A16"),
    ]

    def load_items(seq):
        out = []
        for key, lbl in seq:
            p = RES_DIR / key / "metrics.json"
            if p.exists():
                m = json.loads(p.read_text(encoding="utf-8"))
                out.append((key, lbl, m["wikitext2_ppl"], m["wikitext2_kl_32seq"]))
        return out

    items = load_items(order_focus)
    all_items = load_items(order_all)
    if not items:
        return

    def get_colors(seq):
        cols = []
        for k, _, _, _ in seq:
            if "gptq2d" in k:
                cols.append("#2563eb" if "kfac" in k else "#0d9488")
            elif "gptq" in k:
                cols.append("#ea580c")
            elif "rtn" in k:
                cols.append("#9ca3af")
            else:
                cols.append("#111827")
        return cols

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12.5))
    x = np.arange(len(items))
    colors = get_colors(items)
    ppls = [it[2] for it in items]
    kls = [it[3] for it in items]

    b1 = ax1.bar(x, ppls, color=colors)
    for b, v in zip(b1, ppls):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylim(7.5, max(ppls) * 1.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[1] for it in items], fontsize=8)
    ax1.set_ylabel("WikiText-2 PPL (lower is better)")
    ax1.set_title("(a) WikiText-2 Perplexity — Rotated Adaptive Rounding Comparison (SmolLM2-1.7B)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    b2 = ax2.bar(x, kls, color=colors)
    for b, v in zip(b2, kls):
        if not math.isnan(v):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_ylim(0, max(kls) * 1.18)
    ax2.set_xticks(x)
    ax2.set_xticklabels([it[1] for it in items], fontsize=8)
    ax2.set_ylabel("Next-Token KL vs FP16")
    ax2.set_title("(b) Exact Next-Token KL Divergence D_KL(p_FP16 || p_quant) Across 32 Eval Sequences")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (c): Full ablation including RTN & unrotated collapse (log scale PPL)
    xa = np.arange(len(all_items))
    ca = get_colors(all_items)
    pa = [it[2] for it in all_items]
    b3 = ax3.bar(xa, pa, color=ca)
    for b, v in zip(b3, pa):
        lbl_txt = f"{v:.1f}" if v < 100 else f"{v:.0f}"
        ax3.text(b.get_x() + b.get_width() / 2, v * 1.18, lbl_txt, ha="center", va="bottom", fontsize=7)
    ax3.set_yscale("log")
    ax3.set_ylim(6, max(pa) * 3.5)
    ax3.set_xticks(xa)
    ax3.set_xticklabels([it[1] for it in all_items], fontsize=7.5, rotation=20, ha="right")
    ax3.set_ylabel("WikiText-2 PPL (log scale)")
    ax3.set_title("(c) Full Ablation Scope Including RTN & Unrotated Collapse (Log Scale)")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "gptq2d_ppl_kl_comparison.png", dpi=300)
    plt.close(fig)


def plot_zero_shot() -> None:
    configs = [
        ("baseline", "FP16 Baseline", "#111827"),
        ("quarot_gptq_w3a16", "QuaRot+GPTQ (W3A16)", "#f97316"),
        ("quarot_gptq2d_kfac_w3a16", "QuaRot+GPTQ-2D K-FAC (W3A16)", "#2563eb"),
        ("quarot_gptq2d_sketchb_w3a16", "QuaRot+GPTQ-2D SketchB (W3A16)", "#0d9488"),
        ("quarot_gptq_w4a4kv4", "QuaRot+GPTQ (W4A4KV4)", "#dc2626"),
        ("quarot_gptq2d_kfac_w4a4kv4", "QuaRot+GPTQ-2D K-FAC (W4A4KV4)", "#7c3aed"),
        ("quarot_gptq2d_sketchb_w4a4kv4", "QuaRot+GPTQ-2D SketchB (W4A4KV4)", "#16a34a"),
    ]
    loaded = []
    for k, lbl, col in configs:
        p = RES_DIR / k / "zero_shot_summary.json"
        if p.exists():
            loaded.append((k, lbl, col, json.loads(p.read_text(encoding="utf-8"))))
    if not loaded:
        return

    task_list = ["piqa", "winogrande", "hellaswag", "arc_easy", "arc_challenge", "lambada_openai"]
    labels = task_list + ["MEAN"]
    x = np.arange(len(labels))
    w = 0.8 / len(loaded)

    fig, ax = plt.subplots(figsize=(15, 6))
    for i, (_, lbl, col, zs) in enumerate(loaded):
        vals = [zs["tasks"][t]["acc_percent"] for t in task_list] + [zs["mean_accuracy_percent"]]
        ax.bar(x + (i - (len(loaded) - 1) / 2) * w, vals, w, label=lbl, color=col)

    ax.set_ylabel("Zero-Shot Accuracy (%)")
    ax.set_title("SmolLM2-1.7B Six-Task Zero-Shot Evaluation: 1D GPTQ vs. Two-Sided GPTQ-2D")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(20, 88)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gptq2d_zero_shot_comparison.png", dpi=300)
    plt.close(fig)


def plot_quarot_vs_gptq2d_direct() -> None:
    """Head-to-head comparison of QuaRot (1D GPTQ) vs. QuaRot + GPTQ-2D (K-FAC) across 6 tasks."""
    needed = [
        "baseline",
        "quarot_gptq_w4a4kv4",
        "quarot_gptq2d_kfac_w4a4kv4",
        "quarot_gptq_w3a16",
        "quarot_gptq2d_kfac_w3a16",
    ]
    zs_map = {}
    m_map = {}
    for cfg in needed:
        zs_p = RES_DIR / cfg / "zero_shot_summary.json"
        m_p = RES_DIR / cfg / "metrics.json"
        if not zs_p.exists() or not m_p.exists():
            return
        zs_map[cfg] = json.loads(zs_p.read_text(encoding="utf-8"))
        m_map[cfg] = json.loads(m_p.read_text(encoding="utf-8"))

    task_keys = ["piqa", "winogrande", "hellaswag", "arc_easy", "arc_challenge", "lambada_openai"]
    task_labels = ["PIQA", "WinoGrande", "HellaSwag", "ARC-Easy", "ARC-Chall.", "LAMBADA", "6-Task Mean"]

    def get_vals(cfg: str) -> list[float]:
        d = zs_map[cfg]
        return [d["tasks"][k]["acc_percent"] for k in task_keys] + [d["mean_accuracy_percent"]]

    fp16_v = get_vals("baseline")
    q4_v = get_vals("quarot_gptq_w4a4kv4")
    g4_v = get_vals("quarot_gptq2d_kfac_w4a4kv4")
    q3_v = get_vals("quarot_gptq_w3a16")
    g3_v = get_vals("quarot_gptq2d_kfac_w3a16")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Panel (a): Grouped bar chart for W4A4KV4 (FP16 vs QuaRot 1D GPTQ vs QuaRot + GPTQ-2D K-FAC)
    x = np.arange(len(task_labels))
    w = 0.26
    b0 = ax1.bar(x - w, fp16_v, w, label="FP16 Baseline", color="#1e293b")
    b1 = ax1.bar(x, q4_v, w, label="QuaRot 1D GPTQ (W4A4KV4)", color="#ea580c")
    b2 = ax1.bar(x + w, g4_v, w, label="QuaRot + GPTQ-2D K-FAC (W4A4KV4)", color="#2563eb")
    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(task_labels, fontsize=8.5)
    ax1.set_ylim(25, 86)
    ax1.set_ylabel("Zero-Shot Accuracy (%, acc)")
    ax1.set_title("(a) Full 4-Bit (W4A4KV4): QuaRot vs. QuaRot + GPTQ-2D")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.2, loc="upper right")

    # Panel (b): Diverging delta chart (GPTQ-2D K-FAC minus 1D GPTQ in percentage points)
    y = np.arange(len(task_labels))[::-1]
    d4 = [b - a for a, b in zip(q4_v, g4_v)]
    d3 = [b - a for a, b in zip(q3_v, g3_v)]
    h_bar = 0.34
    bars4 = ax2.barh(y + h_bar / 2, d4, h_bar, label="W4A4KV4 (2D - 1D)", color="#2563eb")
    bars3 = ax2.barh(y - h_bar / 2, d3, h_bar, label="W3A16 (2D - 1D)", color="#0d9488")
    ax2.axvline(0.0, color="#111827", linewidth=1.0)
    for bars in (bars4, bars3):
        for bar in bars:
            val = bar.get_width()
            offset = 0.08 if val >= 0 else -0.08
            ha = "left" if val >= 0 else "right"
            ax2.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}",
                va="center",
                ha=ha,
                fontsize=7.3,
            )
    ax2.set_yticks(y)
    ax2.set_yticklabels(task_labels, fontsize=8.5)
    ax2.set_xlim(-3.2, 3.8)
    ax2.set_xlabel("Accuracy Change: GPTQ-2D K-FAC minus 1D GPTQ (pp)")
    ax2.set_title("(b) Accuracy Delta (pp)\nW4A4 PPL: 11.2556 vs 11.2695 | KL: 0.3207 vs 0.3244", fontsize=10.0)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "quarot_vs_gptq2d_direct_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_scaling()
    plot_layerwise_loss()
    plot_ppl_and_kl()
    plot_zero_shot()
    plot_quarot_vs_gptq2d_direct()
    print("Generated GPTQ-2D figures in", FIG_DIR)


if __name__ == "__main__":
    main()
