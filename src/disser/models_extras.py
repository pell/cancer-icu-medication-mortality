"""Calibration metrics, DeLong's tests, and decision-curve analysis across models.

Replaces the percentile-bootstrap p-values for AUROC differences (which are not
strictly valid hypothesis tests) with DeLong's paired test, and adds the
calibration slope/intercept, ECE, and decision-curve net benefit at each
horizon for each model.

Inputs:
    Saved Cox PH (re-fit), GRU and Hawkes models, plus the train/test feature
    matrices for the eMAR-eligible subset.

Outputs:
    results/calibration_metrics.csv
    results/decision_curve.csv
    results/delong_pairs.csv
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch

from disser import config, evaluation
from disser.features import assemble
from disser.models_baseline import HORIZONS, _fit_cox, _cox_survival_at
from disser.models_deep import survival_at_horizon
from disser.models_hawkes import (
    MAX_EVENTS, TransformerSurv, assemble_event_sequences,
    predict_survival as predict_hawkes_survival,
)
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)


def _holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni stepdown adjustment for a list of raw p-values."""
    K = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(K, dtype=float)
    cum = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(cum, (K - rank) * pvalues[idx]))
        adjusted[idx] = adj
        cum = adj
    return adjusted.tolist()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "models_extras.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fm_static = assemble(cohort_mode="emar", medication_features=False)
    fm_meds = assemble(cohort_mode="emar", medication_features=True)
    cph_static, _ = _fit_cox(fm_static)
    cph_meds, _ = _fit_cox(fm_meds)

    saved = torch.load(config.MODELS_DIR / "hawkes_emar.pt",
                        map_location=device, weights_only=False)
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

    predictions: dict[str, dict[int, np.ndarray]] = {
        "cox_static": {}, "cox_meds": {}, "hawkes": {},
    }
    for h in HORIZONS:
        predictions["cox_static"][int(h)] = 1.0 - _cox_survival_at(cph_static, fm_static.X_test, h)
        predictions["cox_meds"][int(h)] = 1.0 - _cox_survival_at(cph_meds, fm_meds.X_test, h)
        predictions["hawkes"][int(h)] = 1.0 - survival_at_horizon(surv_h, saved["cuts"], h)

    # ------------------------------------------------------------------
    # 1. Calibration metrics (slope/intercept, ECE) per model per horizon
    # ------------------------------------------------------------------
    cal_rows = []
    for model_name, probs in predictions.items():
        for h in HORIZONS:
            target = f"mortality_{int(h)}d"
            y_t = pd.to_numeric(fm_static.y_test[target], errors="coerce") \
                    .to_numpy().astype(float)
            slope, intercept = evaluation.calibration_slope_intercept(y_t, probs[int(h)])
            ece = evaluation.expected_calibration_error(y_t, probs[int(h)])
            brier = evaluation.binary_brier(y_t, probs[int(h)])
            cal_rows.append({
                "model": model_name, "horizon_d": int(h),
                "calibration_slope": slope,
                "calibration_intercept": intercept,
                "ece": ece, "brier": brier,
            })
    cal_df = pd.DataFrame(cal_rows)
    cal_path = config.RESULTS_DIR / "calibration_metrics.csv"
    cal_df.to_csv(cal_path, index=False)
    log.info("wrote %s\n%s", cal_path, cal_df.round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 2. DeLong's test for all pairwise model AUROC differences per horizon
    # ------------------------------------------------------------------
    pair_rows = []
    raw_p_for_holm: list[float] = []
    pair_keys: list[tuple] = []
    pairs = [
        ("cox_meds", "cox_static"),
        ("hawkes", "cox_static"),
        ("hawkes", "cox_meds"),
    ]
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm_static.y_test[target], errors="coerce") \
                .to_numpy().astype(float)
        for a, b in pairs:
            res = evaluation.delong_test(y_t, predictions[a][int(h)],
                                          predictions[b][int(h)])
            pair_rows.append({
                "horizon_d": int(h),
                "model_a": a, "model_b": b,
                "auc_a": res["auc_a"], "auc_b": res["auc_b"],
                "diff": res["diff"], "se_diff": res["se_diff"],
                "z": res["z"], "p_two_sided": res["p_two_sided"],
            })
            raw_p_for_holm.append(float(res["p_two_sided"]))
            pair_keys.append((int(h), a, b))
    holm = _holm_adjust(raw_p_for_holm)
    for row, p_adj in zip(pair_rows, holm):
        row["p_holm"] = p_adj
    pair_df = pd.DataFrame(pair_rows).round(4)
    pair_path = config.RESULTS_DIR / "delong_pairs.csv"
    pair_df.to_csv(pair_path, index=False)
    log.info("wrote %s\n%s", pair_path, pair_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Decision-curve analysis per model per horizon
    # ------------------------------------------------------------------
    dca_rows = []
    for model_name, probs in predictions.items():
        for h in HORIZONS:
            target = f"mortality_{int(h)}d"
            y_t = pd.to_numeric(fm_static.y_test[target], errors="coerce") \
                    .to_numpy().astype(float)
            dca = evaluation.decision_curve_net_benefit(y_t, probs[int(h)])
            dca["model"] = model_name
            dca["horizon_d"] = int(h)
            dca_rows.append(dca)
    dca_df = pd.concat(dca_rows, ignore_index=True)
    dca_path = config.RESULTS_DIR / "decision_curve.csv"
    dca_df.to_csv(dca_path, index=False)
    log.info("wrote %s (%d rows)", dca_path, len(dca_df))

    # Quick summary: net-benefit difference at the prevalence threshold
    prev_30 = pd.to_numeric(fm_static.y_test["mortality_30d"], errors="coerce").mean()
    prev_90 = pd.to_numeric(fm_static.y_test["mortality_90d"], errors="coerce").mean()
    prev_365 = pd.to_numeric(fm_static.y_test["mortality_365d"], errors="coerce").mean()
    log.info("prevalences (eMAR test): 30d=%.3f, 90d=%.3f, 365d=%.3f",
             prev_30, prev_90, prev_365)


if __name__ == "__main__":
    main()
