"""Subgroup performance, calibration curves, SHAP, and attention case studies.

Inputs:
  - Saved models (models/hawkes_emar.pt and a re-fit Cox PH from features)
  - features.assemble(cohort_mode='emar', medication_features=True)

Outputs:
  - results/subgroup_auroc.csv
  - results/calibration_curves.csv
  - results/shap_cox_meds.csv (top features by mean |SHAP|)
  - results/attention_case_studies.csv
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pycox.evaluation import EvalSurv

from disser import config, evaluation
from disser.features import assemble
from disser.models_baseline import HORIZONS, _fit_cox, _cox_survival_at
from disser.models_deep import survival_at_horizon, survival_curves_from_logits
from disser.models_hawkes import (
    MAX_EVENTS, TransformerSurv, assemble_event_sequences,
    predict_survival as predict_hawkes_survival,
)
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)


def _bootstrap_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 500,
                    seed: int = config.SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = evaluation.binary_auroc(y, p)
    n = len(y)
    if n < 10:
        return point, np.nan, np.nan
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = evaluation.binary_auroc(y[idx], p[idx])
    boots = boots[np.isfinite(boots)]
    if len(boots) == 0:
        return point, np.nan, np.nan
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return float(point), lo, hi


# -----------------------------------------------------------------------------
# Subgroup analysis
# -----------------------------------------------------------------------------

def subgroup_auroc(
    fm, cohort: pd.DataFrame, predictions: dict[str, dict[int, np.ndarray]],
) -> pd.DataFrame:
    """For each (model, subgroup, horizon), compute AUROC with bootstrap CI."""
    test_meta = cohort.set_index("stay_id").loc[fm.y_test["stay_id"].astype("int64").to_numpy()].reset_index()
    age_bin = pd.cut(
        test_meta["age_at_intime"],
        bins=[0, 50, 65, 75, 200],
        labels=["<=50", "51-65", "66-75", ">=76"],
    )
    test_meta["age_bin"] = age_bin

    # Race - collapse small categories
    race_pooled = test_meta["race"].astype(str).copy()
    race_counts = race_pooled.value_counts()
    big_races = race_counts[race_counts >= 30].index
    race_pooled = race_pooled.where(race_pooled.isin(big_races), "OTHER/UNKNOWN")
    test_meta["race_pooled"] = race_pooled

    test_meta["metastatic_str"] = np.where(test_meta["metastatic"].fillna(False).astype(bool),
                                             "metastatic", "non-metastatic")

    rows: list[dict] = []
    for subgroup_col in ["cancer_stratum", "metastatic_str", "age_bin", "race_pooled"]:
        levels = test_meta[subgroup_col].astype(str).unique()
        for level in sorted(levels):
            sub_mask = (test_meta[subgroup_col].astype(str) == level).to_numpy()
            n_sub = int(sub_mask.sum())
            if n_sub < 20:
                continue
            for model_name, probs in predictions.items():
                for h in HORIZONS:
                    target = f"mortality_{int(h)}d"
                    y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
                    p = probs[int(h)]
                    y_sub = y_t[sub_mask]
                    p_sub = p[sub_mask]
                    valid = ~np.isnan(y_sub)
                    if valid.sum() < 10 or len(np.unique(y_sub[valid])) < 2:
                        continue
                    point, lo, hi = _bootstrap_ci(y_sub[valid], p_sub[valid])
                    rows.append({
                        "model": model_name,
                        "subgroup": subgroup_col,
                        "level": level,
                        "horizon_d": int(h),
                        "n": n_sub,
                        "n_events": int(np.nansum(y_sub)),
                        "auroc": point, "auroc_lo95": lo, "auroc_hi95": hi,
                    })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Calibration curves
# -----------------------------------------------------------------------------

def calibration_decile_table(
    fm, predictions: dict[str, dict[int, np.ndarray]],
) -> pd.DataFrame:
    rows = []
    for model_name, probs in predictions.items():
        for h in HORIZONS:
            target = f"mortality_{int(h)}d"
            y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
            p = probs[int(h)]
            valid = ~np.isnan(y_t)
            cal = evaluation.calibration_deciles(y_t[valid], p[valid])
            cal["model"] = model_name
            cal["horizon_d"] = int(h)
            rows.append(cal)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# -----------------------------------------------------------------------------
# SHAP-style coefficient importance for the linear Cox+meds model
# -----------------------------------------------------------------------------

def cox_feature_importance(fm_meds) -> pd.DataFrame:
    cph, _ = _fit_cox(fm_meds)
    summary = cph.summary.reset_index()
    # First column will be the original index name (covariate / index / feature)
    first_col = summary.columns[0]
    if first_col != "feature":
        summary = summary.rename(columns={first_col: "feature"})
    summary["abs_z"] = summary["z"].abs()
    summary = summary.sort_values("abs_z", ascending=False)
    keep = [c for c in ["feature", "coef", "exp(coef)", "se(coef)", "z", "p", "abs_z"]
             if c in summary.columns]
    return summary[keep]


# -----------------------------------------------------------------------------
# Attention case studies
# -----------------------------------------------------------------------------

def saliency_for_patients(model: TransformerSurv, splits: dict, fm,
                            device: torch.device, n_examples: int = 4
                            ) -> pd.DataFrame:
    """Compute per-event saliency for a few representative test patients.

    Saliency = magnitude of the gradient of the 30-day mortality probability
    with respect to the (mark + time) input embedding for each event. Larger
    magnitude implies the model's prediction is more sensitive to that event's
    encoding, which is a defensible "this event drove the prediction" signal
    for the dissertation case studies.

    Compared to attention weights, saliency:
      (a) is robust to PyTorch fast-path optimisations that bypass the
          MultiheadAttention forward method,
      (b) reflects the entire stack (embeddings, attention, FFNs, head) not
          just the last attention layer,
      (c) maps cleanly onto an "if you remove this event, how much would the
          prediction change?" interpretation.
    """
    model.eval()
    test = splits["test"]
    static_test = fm.X_test.to_numpy().astype(np.float32)

    with torch.no_grad():
        surv = predict_hawkes_survival(
            model, test["times"], test["marks"], test["attn"], static_test, device,
        )
    risk_30d = 1.0 - surv[:, min(2, surv.shape[1] - 1)]
    durations = test["duration"].astype(float)
    events = test["event"].astype(int)
    died_30d = (durations <= 30.0) & (events == 1)
    survived = ~((durations <= 30.0) & (events == 1))

    pick_indices: list[tuple[str, int]] = []
    if died_30d.any():
        i = int(np.argmax(np.where(died_30d, risk_30d, -np.inf)))
        pick_indices.append(("highest_risk_died_30d", i))
        i_low = int(np.argmin(np.where(died_30d, risk_30d, np.inf)))
        pick_indices.append(("lowest_risk_died_30d", i_low))
    if survived.any():
        i = int(np.argmax(np.where(survived, risk_30d, -np.inf)))
        pick_indices.append(("highest_risk_survived", i))
        i_low = int(np.argmin(np.where(survived, risk_30d, np.inf)))
        pick_indices.append(("typical_survivor", i_low))

    classes = ["padding"] + _class_names()
    rows: list[dict] = []
    for label, idx in pick_indices[:n_examples]:
        tm = torch.from_numpy(test["times"][idx:idx + 1]).float().to(device)
        mk = torch.from_numpy(test["marks"][idx:idx + 1]).long().to(device)
        at = torch.from_numpy(test["attn"][idx:idx + 1]).long().to(device)
        sx = torch.from_numpy(static_test[idx:idx + 1]).float().to(device)

        # Manual forward to expose the per-event embedding for gradients.
        mark_emb = model.mark_emb(mk)               # (1, T, d)
        time_emb = model.time_emb(tm)               # (1, T, d)
        ev = (mark_emb + time_emb)                  # (1, T, d)
        ev = ev.detach().requires_grad_(True)

        cls = model.cls_token.expand(1, 1, -1)
        seq = torch.cat([cls, ev], dim=1)
        cls_mask = torch.ones((1, 1), dtype=at.dtype, device=at.device)
        attn_full = torch.cat([cls_mask, at], dim=1)
        key_pad = (attn_full == 0)
        out = model.encoder(seq, src_key_padding_mask=key_pad)
        h = out[:, 0]
        s = model.static_mlp(sx)
        combined = torch.cat([h, s], dim=-1)
        logits = model.head(combined)

        # Probability at 30 d (or the bin closest to 30 d).
        n_bins = logits.shape[1]
        bin_30 = min(2, n_bins - 1)
        # 30-d probability of event = 1 - S(t_2). Use cumulative product of
        # (1 - sigmoid) up to bin_30.
        h_haz = torch.sigmoid(logits[:, :bin_30 + 1])
        surv_30 = torch.prod(1.0 - h_haz, dim=-1)
        prob_30 = 1.0 - surv_30
        prob_30.sum().backward()

        grads = ev.grad[0]                         # (T, d)
        per_event_saliency = grads.abs().sum(dim=-1).cpu().numpy()  # (T,)

        n_real = int(test["attn"][idx].sum())
        for j in range(n_real):
            rows.append({
                "case": label,
                "test_index": idx,
                "stay_id": int(test["stay_id"][idx]),
                "event_idx": j,
                "hours_from_intime": float(test["times"][idx, j]),
                "drug_class": classes[int(test["marks"][idx, j])],
                "saliency": float(per_event_saliency[j]),
                "risk_30d": float(risk_30d[idx]),
                "duration_d": float(durations[idx]),
                "event": int(events[idx]),
            })
        model.zero_grad()
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "interpretability.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")

    # Cox+meds predictions on the eMAR test set
    fm_meds = assemble(cohort_mode="emar", medication_features=True)
    fm_static = assemble(cohort_mode="emar", medication_features=False)
    cph_meds, _ = _fit_cox(fm_meds)
    cph_static, _ = _fit_cox(fm_static)

    cox_meds_probs: dict[int, np.ndarray] = {}
    cox_static_probs: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        cox_meds_probs[int(h)] = 1.0 - _cox_survival_at(cph_meds, fm_meds.X_test, h)
        cox_static_probs[int(h)] = 1.0 - _cox_survival_at(cph_static, fm_static.X_test, h)

    # Re-load the Hawkes model and predict
    saved = torch.load(config.MODELS_DIR / "hawkes_emar.pt", map_location=device,
                        weights_only=False)
    n_classes = len(_class_names())
    n_static = fm_static.X_train.shape[1]
    n_bins = saved["state_dict"]["head.4.weight"].shape[0]
    model_h = TransformerSurv(
        n_classes=n_classes, n_static_features=n_static, n_bins=n_bins,
    ).to(device)
    model_h.load_state_dict(saved["state_dict"])
    model_h.eval()

    splits, _trunc = assemble_event_sequences(fm_static, max_events=MAX_EVENTS)
    static_test = fm_static.X_test.to_numpy().astype(np.float32)
    surv_h = predict_hawkes_survival(
        model_h, splits["test"]["times"], splits["test"]["marks"],
        splits["test"]["attn"], static_test, device,
    )
    cuts = saved["cuts"]
    hawkes_probs: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        s = survival_at_horizon(surv_h, cuts, h)
        hawkes_probs[int(h)] = 1.0 - s

    predictions = {
        "cox_static": cox_static_probs,
        "cox_meds": cox_meds_probs,
        "hawkes": hawkes_probs,
    }

    # 1. Subgroup AUROC
    sg = subgroup_auroc(fm_static, cohort, predictions)
    sg_path = config.RESULTS_DIR / "subgroup_auroc.csv"
    sg.to_csv(sg_path, index=False)
    log.info("wrote %s (%d rows)", sg_path, len(sg))
    # Print the cancer-stratum and 365d slice
    sub = sg[(sg["subgroup"] == "cancer_stratum") & (sg["horizon_d"] == 365)]
    log.info("subgroup AUROC at 365 d by cancer_stratum:\n%s",
             sub[["model", "level", "n", "n_events", "auroc", "auroc_lo95", "auroc_hi95"]]
             .round(3).to_string(index=False))

    # 2. Calibration deciles
    cal = calibration_decile_table(fm_static, predictions)
    cal_path = config.RESULTS_DIR / "calibration_curves.csv"
    cal.to_csv(cal_path, index=False)
    log.info("wrote %s (%d rows)", cal_path, len(cal))

    # 3. Cox+meds feature importance (linear coefficients with z-scores)
    fi = cox_feature_importance(fm_meds)
    fi_path = config.RESULTS_DIR / "cox_meds_feature_importance.csv"
    fi.to_csv(fi_path, index=False)
    log.info("wrote %s (top 10 features):\n%s",
             fi_path,
             fi.head(10)[["feature", "coef", "exp(coef)", "z", "p"]].round(3).to_string(index=False))

    # 4. Saliency case studies
    cs = saliency_for_patients(model_h, splits, fm_static, device)
    cs_path = config.RESULTS_DIR / "saliency_case_studies.csv"
    cs.to_csv(cs_path, index=False)
    log.info("wrote %s (%d events across cases)", cs_path, len(cs))
    if not cs.empty:
        top_per_case = (
            cs.sort_values(["case", "saliency"], ascending=[True, False])
              .groupby("case", observed=True)
              .head(8)
              .round(3)
        )
        log.info("top-saliency events per case study:\n%s",
                 top_per_case[["case", "drug_class", "hours_from_intime", "saliency"]]
                 .to_string(index=False))


if __name__ == "__main__":
    main()
