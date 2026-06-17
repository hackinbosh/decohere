"""
Per-layer rank-biserial effect size for H1 and Purity.
Produces a two-panel line chart (one row per model) showing
rb(ontological, gauge) and rb(ontological, noise) across layers.
Saves: per_layer_analysis.png  and per_layer_analysis.json
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import wilcoxon


# ── helpers ─────────────────────────────────────────────────────────────────

def rank_biserial(a, b):
    """Matched rank-biserial correlation (Wilcoxon signed-rank rb)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = a - b
    diffs = diffs[diffs != 0]
    if len(diffs) == 0:
        return 0.0, 1.0
    try:
        stat, p = wilcoxon(diffs)
        n = len(diffs)
        rb = 1 - (4 * stat) / (n * (n + 1))
        return float(rb), float(p)
    except Exception:
        return 0.0, 1.0


def cohens_d(a, b):
    """Paired Cohen's d (mean difference / std of differences)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = a - b
    if len(diffs) < 2:
        return 0.0
    return float(diffs.mean() / (diffs.std(ddof=1) + 1e-9))


def layer_rb_series(results, contrast_a, contrast_b, metric="h1_per_layer"):
    """
    For each layer index, collect paired (a_val, b_val) across pairs and
    compute rank-biserial.  Returns (rb_array, p_array).
    """
    n_layers = len(results[0]["distances"][contrast_a][metric])
    rbs, ps = [], []
    for li in range(n_layers):
        a_vals = [r["distances"][contrast_a][metric][li] for r in results]
        b_vals = [r["distances"][contrast_b][metric][li] for r in results]
        rb, p = rank_biserial(a_vals, b_vals)
        rbs.append(rb)
        ps.append(p)
    return np.array(rbs), np.array(ps)


def layer_cohens_d_series(results, contrast_a, contrast_b, metric="h1_per_layer"):
    """
    For each layer index, collect paired (a_val, b_val) across pairs and
    compute Cohen's d. Returns d_array.
    """
    n_layers = len(results[0]["distances"][contrast_a][metric])
    ds = []
    for li in range(n_layers):
        a_vals = [r["distances"][contrast_a][metric][li] for r in results]
        b_vals = [r["distances"][contrast_b][metric][li] for r in results]
        ds.append(cohens_d(a_vals, b_vals))
    return np.array(ds)


# ── model configs ────────────────────────────────────────────────────────────

MODELS = [
    {
        "label":   "Qwen-2.5-0.5B-Instruct  (24 layers, 14 heads)",
        "json":    "topo_sweep_results/qwen25_0_5b/topo_v4_results.json",
        "n_layers": 24,
        "color_onto_gauge":   "#d62728",
        "color_onto_noise":   "#ff7f0e",
        "color_gauge_noise":  "#1f77b4",
    },
    {
        "label":   "Qwen-2.5-1.5B-Instruct  (28 layers, 12 heads)",
        "json":    "topo_sweep_results/qwen25_1_5b/topo_v4_results.json",
        "n_layers": 28,
        "color_onto_gauge":   "#d62728",
        "color_onto_noise":   "#ff7f0e",
        "color_gauge_noise":  "#1f77b4",
    },
    {
        "label":   "Qwen-2.5-3B-Instruct  (36 layers, 16 heads)",
        "json":    "topo_sweep_results/qwen25_3b/topo_v4_results.json",
        "n_layers": 36,
        "color_onto_gauge":   "#d62728",
        "color_onto_noise":   "#ff7f0e",
        "color_gauge_noise":  "#1f77b4",
    },
    {
        "label":   "Gemma-2-2B-it  (26 layers, 8 heads)",
        "json":    "topo_sweep_results/gemma_2b/topo_v4_results..json",
        "n_layers": 26,
        "color_onto_gauge":   "#9467bd",
        "color_onto_noise":   "#8c564b",
        "color_gauge_noise":  "#2ca02c",
    },
]

CONTRASTS_OF_INTEREST = [
    ("ontological",   "gauge",          "onto vs gauge"),
    ("ontological",   "noise_baseline", "onto vs noise"),
    ("gauge",         "noise_baseline", "gauge vs noise"),
]

# ── main ─────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(
    len(MODELS), 3,
    figsize=(18, 3.2 * len(MODELS)),
    sharex=False,
)
fig.suptitle("Per-Layer Effect Sizes (dots: p < 0.05, paired Wilcoxon)\n"
             "Positive rb/d = predicted ontological/gauge ordering",
             fontsize=12)

out_data = {}

for row_idx, cfg in enumerate(MODELS):
    data = json.load(open(cfg["json"]))
    results = data["results"]

    model_out = {}
    colors_cycle = [cfg["color_onto_gauge"], cfg["color_onto_noise"], cfg["color_gauge_noise"]]

    for metric, ax_col, metric_label, use_d in [
        ("h1_per_layer",      0, "H1 (Rank-Biserial)", False),
        ("h1_per_layer",      1, "H1 (Cohen's d)",     True),
        ("purity_per_layer",  2, "Purity diff (rb)",   False),
    ]:
        ax = axes[row_idx][ax_col]
        layers = np.arange(cfg["n_layers"])

        for (ca, cb, label), col in zip(CONTRASTS_OF_INTEREST, colors_cycle):
            if use_d:
                ds = layer_cohens_d_series(results, ca, cb, metric=metric)
                ax.plot(layers, ds, color=col, linewidth=1.5, label=label, alpha=0.85)
                # We don't have p-values for d directly here, but we can reuse significance from rb
                _, ps = layer_rb_series(results, ca, cb, metric=metric)
                sig_mask = ps < 0.05
                ax.scatter(layers[sig_mask], ds[sig_mask], color=col, s=22, zorder=5)
                model_out.setdefault(metric, {})[label + "_d"] = ds.tolist()
            else:
                rbs, ps = layer_rb_series(results, ca, cb, metric=metric)
                sig_mask = ps < 0.05
                ax.plot(layers, rbs, color=col, linewidth=1.5, label=label, alpha=0.85)
                ax.scatter(layers[sig_mask], rbs[sig_mask], color=col, s=22, zorder=5)
                model_out.setdefault(metric, {})[label] = {
                    "rb": rbs.tolist(), "p": ps.tolist()
                }

        ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
        ax.set_xlim(-0.5, cfg["n_layers"] - 0.5)
        if not use_d:
            ax.set_ylim(-1.1, 1.1)
            ax.set_ylabel("Rank-biserial rb")
        else:
            ax.set_ylabel("Cohen's d")
        ax.set_xlabel("Layer index")
        ax.set_title(f"{cfg['label']}\n{metric_label}")
        if row_idx == 0 and ax_col == 0:
            ax.legend(fontsize=9, loc="lower right")

    out_data[cfg["label"]] = model_out

plt.tight_layout()
out_png = Path("per_layer_analysis.png")
plt.savefig(out_png, dpi=150)
print("Saved", out_png)

with open("per_layer_analysis.json", "w") as f:
    json.dump(out_data, f, indent=2)
print("Saved per_layer_analysis.json")

# ── print peak-signal layers ─────────────────────────────────────────────────
print()
for cfg in MODELS:
    print(f"\n=== {cfg['label']} ===")
    data = json.load(open(cfg["json"]))
    results = data["results"]
    for ca, cb, label in CONTRASTS_OF_INTEREST:
        rbs, ps = layer_rb_series(results, ca, cb, "h1_per_layer")
        ds = layer_cohens_d_series(results, ca, cb, "h1_per_layer")
        best_rb = int(np.argmax(rbs))
        best_d = int(np.argmax(ds))
        print(f"  {label:20s}  peak rb={rbs[best_rb]:.3f} (L{best_rb})  "
              f"peak d={ds[best_d]:.3f} (L{best_d})  "
              f"n_sig={int((ps<0.05).sum())}/{len(rbs)}")
