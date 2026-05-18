"""Additional dissertation figures: model-architecture diagram, all-models AUROC
bar comparison, and MIMIC-vs-eICU side-by-side performance.
"""
from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
})

COLOURS = {
    "cox_static": "#888888",
    "cox_meds": "#1f77b4",
    "gru": "#2ca02c",
    "hawkes": "#d62728",
}


# -----------------------------------------------------------------------------
# 9. Transformer Hawkes architecture diagram
# -----------------------------------------------------------------------------

def figure_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def box(x, y, w, h, label, color="#e8e8e8", edge="#444"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                               linewidth=1.0, edgecolor=edge, facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=9.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                       arrowstyle="-|>", mutation_scale=10,
                                       linewidth=0.8, color="#666"))

    # Sequence path (left column)
    box(0.2, 7.8, 4.2, 0.9, "Per-event input: (time_hours, drug_class)\n"
                              "padded to 1024 events, mask vector",
        color="#fff7e6")
    box(0.2, 6.5, 1.9, 0.9, "Time embedding\n(sinusoidal\nover log(1+h))",
        color="#cce5ff")
    box(2.5, 6.5, 1.9, 0.9, "Mark embedding\n(21 classes\n+ pad index 0)",
        color="#cce5ff")
    box(0.2, 5.2, 4.2, 0.9, "Sum: per-event token of dimension 64",
        color="#cce5ff")
    box(0.2, 3.9, 4.2, 0.9, "Prepend [CLS] token (learnable)",
        color="#cce5ff")
    box(0.2, 2.6, 4.2, 0.9, "Transformer encoder x 2\n(4 heads, FFN 128, GELU, dropout 0.3)",
        color="#cce5ff")
    box(0.2, 1.3, 4.2, 0.9, "Take encoded [CLS] hidden state\n(dimension 64)",
        color="#cce5ff")

    # Static path (right column)
    box(6.5, 7.8, 5.0, 0.9, "Static covariates (40 features after pooling)\n"
                              "demographics, comorbidity, severity, vasopressor",
        color="#fff7e6")
    box(6.5, 6.5, 5.0, 0.9, "Static MLP (Linear -> ReLU -> Dropout -> Linear -> ReLU)",
        color="#e6ffe6")
    box(6.5, 5.2, 5.0, 0.9, "Static feature vector (dimension 64)",
        color="#e6ffe6")

    # Concat + head
    box(2.5, 0.0, 6.5, 0.9, "Concatenate sequence and static representations (dim 128)\n"
                              "Head MLP -> 20 discrete-time hazard logits",
        color="#ffd6d6")

    # Arrows: sequence column down
    arrow(2.3, 7.78, 2.3, 7.42)  # input -> embeddings
    arrow(1.15, 6.48, 1.15, 6.12)
    arrow(3.45, 6.48, 3.45, 6.12)
    arrow(2.3, 5.18, 2.3, 4.82)
    arrow(2.3, 3.88, 2.3, 3.52)
    arrow(2.3, 2.58, 2.3, 2.22)
    arrow(2.3, 1.28, 4.2, 0.93)

    # Arrows: static column down
    arrow(9.0, 7.78, 9.0, 7.42)
    arrow(9.0, 6.48, 9.0, 6.12)
    arrow(9.0, 5.18, 7.5, 0.93)

    fig.suptitle("Transformer Hawkes-style architecture for cancer ICU mortality",
                  fontsize=11.5, y=0.99)
    fig.savefig(config.FIGURES_DIR / "09_architecture_diagram.png")
    plt.close(fig)
    log.info("wrote 09_architecture_diagram.png")


# -----------------------------------------------------------------------------
# 10. All-models AUROC bar comparison
# -----------------------------------------------------------------------------

def figure_all_models_bar() -> None:
    table = pd.read_csv(config.RESULTS_DIR / "all_models_comparison.csv")
    table = table[table["cohort"] == "emar"]
    keep = ["Cox PH (eMAR)", "Cox PH + meds (eMAR)", "GRU + static",
            "Transformer Hawkes"]
    table = table[table["model"].isin(keep)].copy()
    order = {k: i for i, k in enumerate(keep)}
    table["k"] = table["model"].map(order)
    table = table.sort_values("k")

    horizons = [30, 90, 365]
    cols = [f"auroc_{h}d" for h in horizons]
    x = np.arange(len(horizons))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    palette = ["#888888", "#1f77b4", "#2ca02c", "#d62728"]
    for i, (_, row) in enumerate(table.iterrows()):
        ax.bar(x + (i - 1.5) * width, [row[c] for c in cols], width=width,
                color=palette[i], label=row["model"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}-day" for h in horizons])
    ax.set_ylabel("AUROC on eMAR test set (n = 351)")
    ax.set_ylim(0.65, 0.95)
    ax.axhline(0.5, color="#cccccc", linestyle="--", linewidth=1)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("All-models AUROC comparison on the eMAR-eligible test set")
    fig.savefig(config.FIGURES_DIR / "10_all_models_auroc.png")
    plt.close(fig)
    log.info("wrote 10_all_models_auroc.png")


# -----------------------------------------------------------------------------
# 11. MIMIC vs eICU side-by-side comparison
# -----------------------------------------------------------------------------

def figure_mimic_vs_eicu() -> None:
    eicu = json.loads((config.RESULTS_DIR / "eicu_metrics.json").read_text())
    mimic_meds = json.loads(
        (config.RESULTS_DIR / "medication_baseline_metrics.json").read_text()
    )
    mimic_hawkes = json.loads(
        (config.RESULTS_DIR / "hawkes_metrics.json").read_text()
    )

    # Headline AUROC at 30 d for each cohort
    mimic_static = mimic_meds["cox_static"]["horizon_auroc"]["30"][0]
    mimic_meds_v = mimic_meds["cox_meds"]["horizon_auroc"]["30"][0]
    mimic_hawkes_v = mimic_hawkes["horizon_auroc"]["30"][0]
    eicu_static_v = eicu["logistic_static_auroc"]
    eicu_meds_v = eicu["logistic_meds_auroc"]
    eicu_hawkes_v = eicu["hawkes_auroc"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    cohorts = [
        ("MIMIC-IV (eMAR; in-hosp 30 d)", [mimic_static, mimic_meds_v, mimic_hawkes_v], axes[0]),
        ("eICU-CRD (in-hosp at discharge)", [eicu_static_v, eicu_meds_v, eicu_hawkes_v], axes[1]),
    ]
    labels = ["Cox / Logistic\nstatic", "+ medication\nsummary", "Transformer\nHawkes"]
    palette = ["#888888", "#1f77b4", "#d62728"]
    for title, vals, ax in cohorts:
        bars = ax.bar(labels, vals, color=palette, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0.65, 0.95)
        ax.axhline(0.5, color="#cccccc", linestyle="--", linewidth=1)
        ax.set_title(title)
    axes[0].set_ylabel("AUROC")
    fig.suptitle("Headline AUROC on the development cohort and external cohort",
                  y=1.01)
    fig.savefig(config.FIGURES_DIR / "11_mimic_vs_eicu.png")
    plt.close(fig)
    log.info("wrote 11_mimic_vs_eicu.png")


# -----------------------------------------------------------------------------
# 12. Multi-seed Hawkes variance
# -----------------------------------------------------------------------------

def figure_multiseed() -> None:
    df = pd.read_csv(config.RESULTS_DIR / "hawkes_multiseed.csv")
    metrics = ["antolini_c", "auroc_30d", "auroc_90d", "auroc_365d"]
    titles = ["Antolini C", "AUROC at 30 d", "AUROC at 90 d", "AUROC at 365 d"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, m, t in zip(axes, metrics, titles):
        vals = df[m].to_numpy()
        ax.errorbar([0], [vals.mean()], yerr=[[vals.mean() - vals.min()],
                                                [vals.max() - vals.mean()]],
                    fmt="o", color="#d62728", capsize=6, markersize=8,
                    label="seed mean (whisker = min/max)")
        for v in vals:
            ax.scatter([0], [v], color="#444444", s=28, alpha=0.6)
        ax.set_xlim(-1, 1)
        ax.set_xticks([])
        ax.set_title(f"{t}\nmean {vals.mean():.3f}, sd {vals.std(ddof=1):.3f}")
    fig.suptitle("Transformer Hawkes 5-seed variance (eMAR test set, n = 351)",
                  y=1.04)
    fig.savefig(config.FIGURES_DIR / "12_multiseed_variance.png")
    plt.close(fig)
    log.info("wrote 12_multiseed_variance.png")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )
    figure_architecture()
    figure_all_models_bar()
    figure_mimic_vs_eicu()
    figure_multiseed()


if __name__ == "__main__":
    main()
