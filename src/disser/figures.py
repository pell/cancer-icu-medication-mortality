"""Generate dissertation figures from frozen results files.

Produced figures (saved to figures/):
    01_consort_flow.png         CONSORT-style cohort flow diagram
    02_km_overall.png           KM curves overall and by cancer stratum
    03_event_timing.png         Distribution of medication-event timing across stays
    04_roc_test_set.png         ROC curves: all models on eMAR test set at 365 d
    05_calibration.png          Calibration plots for each model at 30/90/365 d
    06_subgroup_forest.png      Subgroup AUROC forest plot at 365 d
    07_saliency_cases.png       Saliency timelines for the four case studies
    08_cox_top_features.png     Cox+meds top-20 features (z-score / hazard ratio)

All figures use matplotlib only (no seaborn-only features) so they reproduce
deterministically on the local CPU after numbers are frozen.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.metrics import roc_curve

from disser import config
from disser.features import assemble

log = logging.getLogger(__name__)


# Tasteful, print-ready defaults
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
# 1. CONSORT
# -----------------------------------------------------------------------------

def figure_consort() -> None:
    flow = json.loads((config.RESULTS_DIR / "cohort_flow.json").read_text())
    rows = [(e["step"], e["n_subjects"]) for e in flow]

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.axis("off")
    n_rows = len(rows)
    box_height = 0.9 / n_rows

    for i, (step, n) in enumerate(rows):
        y = 1.0 - (i + 1) * box_height
        rect = plt.Rectangle((0.05, y + 0.02), 0.9, box_height - 0.04,
                              linewidth=1.2, edgecolor="#444444",
                              facecolor="#f5f5f5")
        ax.add_patch(rect)
        ax.text(0.07, y + box_height / 2,
                f"{step}", va="center", fontsize=9.5, weight="bold")
        ax.text(0.93, y + box_height / 2,
                f"n = {n:,}", va="center", ha="right", fontsize=10)
        if i < n_rows - 1:
            ax.annotate("", xy=(0.5, y - 0.005),
                        xytext=(0.5, y + 0.022),
                        arrowprops=dict(arrowstyle="->", color="#666666"))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.suptitle("CONSORT-style cohort construction flow", fontsize=12, y=0.99)
    fig.savefig(config.FIGURES_DIR / "01_consort_flow.png")
    plt.close(fig)
    log.info("wrote 01_consort_flow.png")


# -----------------------------------------------------------------------------
# 2. KM curves
# -----------------------------------------------------------------------------

def figure_km() -> None:
    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    durations = cohort["time_to_event_days"].clip(0, 730)
    events = cohort["event_indicator"].astype(int)

    kmf = KaplanMeierFitter()
    kmf.fit(durations, events, label="Whole cohort")
    kmf.plot_survival_function(ax=axes[0], ci_show=True, color="#444444")
    axes[0].set_xlabel("Days from ICU admission")
    axes[0].set_ylabel("Survival probability")
    axes[0].set_title(f"Overall (n = {len(cohort):,})")
    axes[0].set_xlim(0, 730)
    axes[0].set_ylim(0, 1)
    axes[0].axvline(365, color="#cccccc", linestyle="--", linewidth=1)

    palette = {
        "malignant_solid": "#1f77b4",
        "malignant_haematological": "#d62728",
        "in_situ": "#9467bd",
        "benign": "#2ca02c",
        "uncertain_behaviour": "#ff7f0e",
        "unspecified": "#7f7f7f",
    }
    strata = (
        cohort.groupby("cancer_stratum", observed=True)["stay_id"]
              .count().sort_values(ascending=False).index.tolist()
    )
    for s in strata:
        sub = cohort[cohort["cancer_stratum"] == s]
        if len(sub) < 30:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(
            sub["time_to_event_days"].clip(0, 730),
            sub["event_indicator"].astype(int),
            label=f"{s} (n={len(sub):,})",
        )
        kmf.plot_survival_function(ax=axes[1], ci_show=False,
                                    color=palette.get(s, "#888888"))
    axes[1].set_xlabel("Days from ICU admission")
    axes[1].set_ylabel("Survival probability")
    axes[1].set_title("By cancer stratum")
    axes[1].set_xlim(0, 730)
    axes[1].set_ylim(0, 1)
    axes[1].axvline(365, color="#cccccc", linestyle="--", linewidth=1)
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Kaplan-Meier survival from ICU admission", y=1.0)
    fig.savefig(config.FIGURES_DIR / "02_km_overall.png")
    plt.close(fig)
    log.info("wrote 02_km_overall.png")


# -----------------------------------------------------------------------------
# 3. Medication event timing distribution
# -----------------------------------------------------------------------------

def figure_event_timing() -> None:
    seq = pd.read_parquet(config.DATA_PROCESSED / "med_event_sequence.parquet")
    seq = seq[seq["hours_from_intime"].between(0, 336)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Left: events per hour (histogram)
    axes[0].hist(seq["hours_from_intime"], bins=range(0, 337, 6),
                  color="#1f77b4", alpha=0.85)
    axes[0].set_xlabel("Hours since ICU admission")
    axes[0].set_ylabel("Number of medication events (across cohort)")
    axes[0].set_title("Medication event timing distribution")
    axes[0].set_xlim(0, 336)

    # Right: events per stay (CDF)
    n_per_stay = seq.groupby("stay_id").size().to_numpy()
    sorted_n = np.sort(n_per_stay)
    cdf = np.arange(1, len(sorted_n) + 1) / len(sorted_n)
    axes[1].plot(sorted_n, cdf, color="#1f77b4")
    axes[1].set_xlabel("Number of medication events per stay (first 14 d)")
    axes[1].set_ylabel("Cumulative fraction of stays")
    axes[1].set_title("Per-stay event count")
    axes[1].set_xscale("log")
    axes[1].grid(alpha=0.3)

    fig.savefig(config.FIGURES_DIR / "03_event_timing.png")
    plt.close(fig)
    log.info("wrote 03_event_timing.png")


# -----------------------------------------------------------------------------
# 4. ROC curves at 365 d on eMAR test set
# -----------------------------------------------------------------------------

def figure_roc() -> None:
    """Re-load the saved models' predictions to draw ROC. We re-import the
    model machinery here, fit Cox on the eMAR train, and predict on the test
    set. Hawkes predictions come from re-loading the saved checkpoint.
    """
    import torch
    from disser.models_baseline import _fit_cox, _cox_survival_at
    from disser.models_deep import survival_at_horizon
    from disser.models_hawkes import (
        MAX_EVENTS, TransformerSurv, assemble_event_sequences,
        predict_survival as predict_hawkes_survival,
    )
    from disser.drug_class import class_names as _class_names

    fm_static = assemble(cohort_mode="emar", medication_features=False)
    fm_meds = assemble(cohort_mode="emar", medication_features=True)
    cph_static, _ = _fit_cox(fm_static)
    cph_meds, _ = _fit_cox(fm_meds)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(config.MODELS_DIR / "hawkes_emar.pt", map_location=device,
                        weights_only=False)
    n_static = fm_static.X_train.shape[1]
    n_classes = len(_class_names())
    n_bins = saved["state_dict"]["head.4.weight"].shape[0]
    model_h = TransformerSurv(n_classes=n_classes, n_static_features=n_static,
                               n_bins=n_bins).to(device)
    model_h.load_state_dict(saved["state_dict"])
    model_h.eval()
    splits, _ = assemble_event_sequences(fm_static, max_events=MAX_EVENTS)
    static_test = fm_static.X_test.to_numpy().astype(np.float32)
    surv_h = predict_hawkes_survival(
        model_h, splits["test"]["times"], splits["test"]["marks"],
        splits["test"]["attn"], static_test, device,
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, h in zip(axes, [30, 90, 365]):
        target = f"mortality_{h}d"
        y = pd.to_numeric(fm_static.y_test[target], errors="coerce").to_numpy().astype(float)
        valid = ~np.isnan(y)
        y_v = y[valid].astype(int)

        cox_static_p = (1.0 - _cox_survival_at(cph_static, fm_static.X_test, h))[valid]
        cox_meds_p = (1.0 - _cox_survival_at(cph_meds, fm_meds.X_test, h))[valid]
        hawkes_p = (1.0 - survival_at_horizon(surv_h, saved["cuts"], h))[valid]

        for name, prob, colour in [
            ("Cox (static)", cox_static_p, COLOURS["cox_static"]),
            ("Cox + meds", cox_meds_p, COLOURS["cox_meds"]),
            ("Transformer Hawkes", hawkes_p, COLOURS["hawkes"]),
        ]:
            fpr, tpr, _ = roc_curve(y_v, prob)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y_v, prob)
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=colour, linewidth=1.6)
        ax.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("False positive rate")
        if h == 30:
            ax.set_ylabel("True positive rate")
        ax.set_title(f"{h}-day mortality")
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("ROC on the eMAR-eligible test set (n = 351)", y=1.02)
    fig.savefig(config.FIGURES_DIR / "04_roc_test_set.png")
    plt.close(fig)
    log.info("wrote 04_roc_test_set.png")


# -----------------------------------------------------------------------------
# 5. Calibration plots
# -----------------------------------------------------------------------------

def figure_calibration() -> None:
    cal = pd.read_csv(config.RESULTS_DIR / "calibration_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, h in zip(axes, [30, 90, 365]):
        for model, colour in [
            ("cox_static", COLOURS["cox_static"]),
            ("cox_meds", COLOURS["cox_meds"]),
            ("hawkes", COLOURS["hawkes"]),
        ]:
            sub = cal[(cal["model"] == model) & (cal["horizon_d"] == h)]
            if sub.empty:
                continue
            ax.plot(sub["predicted"], sub["observed"], "o-",
                    color=colour, label=model, markersize=5)
        ax.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability")
        if h == 30:
            ax.set_ylabel("Observed event rate")
        ax.set_title(f"{h}-day mortality")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Calibration (decile bins)", y=1.02)
    fig.savefig(config.FIGURES_DIR / "05_calibration.png")
    plt.close(fig)
    log.info("wrote 05_calibration.png")


# -----------------------------------------------------------------------------
# 6. Subgroup forest plot
# -----------------------------------------------------------------------------

def figure_subgroup_forest() -> None:
    sg = pd.read_csv(config.RESULTS_DIR / "subgroup_auroc.csv")
    sg = sg[sg["horizon_d"] == 365].copy()

    # Order subgroups for the forest
    order = (
        sg.assign(key=sg["subgroup"] + "|" + sg["level"])
        [["subgroup", "level", "key"]]
        .drop_duplicates()
        .sort_values(["subgroup", "level"])
    )
    fig, ax = plt.subplots(figsize=(9.5, max(5, 0.32 * len(order))))
    yticks = []
    yticklabels = []
    y = 0
    for _, row in order.iterrows():
        sgname, lvl, key = row["subgroup"], row["level"], row["key"]
        rows = sg[(sg["subgroup"] == sgname) & (sg["level"] == lvl)]
        if rows.empty:
            continue
        n = int(rows["n"].iloc[0])
        yticks.append(y)
        yticklabels.append(f"{sgname} = {lvl} (n = {n})")
        for offset, model, colour in [
            (-0.25, "cox_static", COLOURS["cox_static"]),
            (0, "cox_meds", COLOURS["cox_meds"]),
            (0.25, "hawkes", COLOURS["hawkes"]),
        ]:
            r = rows[rows["model"] == model]
            if r.empty:
                continue
            xb = r["auroc"].iloc[0]
            lo = r["auroc_lo95"].iloc[0]
            hi = r["auroc_hi95"].iloc[0]
            ax.errorbar(xb, y + offset, xerr=[[xb - lo], [hi - xb]],
                         fmt="o", color=colour, capsize=2, markersize=4,
                         label=model if y == 0 else None)
        y += 1
    ax.axvline(0.5, color="#cccccc", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUROC at 365 d (95% bootstrap CI)")
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9)
    ax.invert_yaxis()
    ax.legend(loc="upper left", fontsize=9)
    fig.suptitle("Subgroup discrimination at 365 d (eMAR test set)", y=1.0)
    fig.savefig(config.FIGURES_DIR / "06_subgroup_forest.png")
    plt.close(fig)
    log.info("wrote 06_subgroup_forest.png")


# -----------------------------------------------------------------------------
# 7. Saliency case studies
# -----------------------------------------------------------------------------

def figure_saliency_cases() -> None:
    cs = pd.read_csv(config.RESULTS_DIR / "saliency_case_studies.csv")
    if cs.empty:
        log.warning("saliency CSV empty; skipping case-study figure")
        return
    cases = list(cs["case"].unique())
    n_cases = len(cases)
    fig, axes = plt.subplots(n_cases, 1, figsize=(11, 2.4 * n_cases), sharex=True)
    if n_cases == 1:
        axes = [axes]
    classes = sorted(cs["drug_class"].unique())
    palette = plt.cm.tab20(np.linspace(0, 1, len(classes)))
    cls_to_color = dict(zip(classes, palette))
    for ax, case in zip(axes, cases):
        sub = cs[cs["case"] == case].copy()
        # Normalise saliency for vertical scale per case so each case is readable.
        max_s = sub["saliency"].max()
        if max_s == 0:
            sub["sal_norm"] = 0
        else:
            sub["sal_norm"] = sub["saliency"] / max_s
        for cls, group in sub.groupby("drug_class", observed=True):
            ax.scatter(group["hours_from_intime"], group["sal_norm"],
                       label=cls, color=cls_to_color[cls], s=30, alpha=0.8)
        ax.set_ylabel("Saliency (normalised)")
        ax.set_title(f"{case}  (stay {int(sub['stay_id'].iloc[0])}, "
                     f"observed {int(sub['event'].iloc[0])}, "
                     f"duration {sub['duration_d'].iloc[0]:.0f} d)")
        ax.set_ylim(-0.05, 1.05)
    axes[-1].set_xlabel("Hours since ICU admission")
    fig.legend(loc="lower center", ncol=min(7, len(classes)),
                bbox_to_anchor=(0.5, -0.03), fontsize=8.5)
    fig.suptitle("Per-event saliency in four case studies (Transformer Hawkes)",
                  y=1.0)
    fig.savefig(config.FIGURES_DIR / "07_saliency_cases.png")
    plt.close(fig)
    log.info("wrote 07_saliency_cases.png")


# -----------------------------------------------------------------------------
# 8. Cox+meds top features
# -----------------------------------------------------------------------------

def figure_cox_features() -> None:
    fi = pd.read_csv(config.RESULTS_DIR / "cox_meds_feature_importance.csv")
    top = fi.head(20).iloc[::-1]  # smallest |z| at bottom; visually best at top
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    colours = ["#1f77b4" if c < 0 else "#d62728" for c in top["coef"]]
    ax.barh(np.arange(len(top)), top["coef"], color=colours, alpha=0.85)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Cox PH coefficient (log hazard ratio)")
    ax.set_title("Cox + medication-summary baseline: top 20 features by |z|")
    fig.savefig(config.FIGURES_DIR / "08_cox_top_features.png")
    plt.close(fig)
    log.info("wrote 08_cox_top_features.png")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "figures.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    figure_consort()
    figure_km()
    figure_event_timing()
    figure_roc()
    figure_calibration()
    figure_subgroup_forest()
    figure_saliency_cases()
    figure_cox_features()
    log.info("all figures written to %s", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
