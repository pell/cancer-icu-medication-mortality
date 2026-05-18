"""Medication-enhanced baselines and paired comparison vs static-only baselines.

Trains four models on the eMAR-eligible subset (n_train approx 1,634):
  1. Cox PH static (severity + comorbidity + demographics, no medications)
  2. Cox PH static + medication summaries (counts, on_<class> flags, polypharmacy)
  3. Logistic (per binary horizon) static
  4. Logistic (per binary horizon) static + medications

Reports:
  - Each model's AUROC and C-index with bootstrap CIs.
  - Paired bootstrap difference in AUROC at the primary horizons, with 95% CI.
  - Paired bootstrap difference in 1-year Harrell C between static and
    medication-enhanced Cox.

Run:
    python -m disser.models_medication

Output:
    results/medication_baseline_metrics.csv
    results/medication_baseline_metrics.json
    results/medication_paired_diffs.csv
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from disser import config, evaluation
from disser.features import assemble, FeatureMatrix
from disser.models_baseline import (
    HORIZONS, UNO_TAU_DAYS,
    _fit_cox, _cox_risk, _cox_survival_at,
    _fit_logistic, _logistic_predict,
    _drop_collinear,
)

log = logging.getLogger(__name__)


def _eval_cox(
    name: str, fm: FeatureMatrix, n_boot: int = 1000,
) -> tuple[dict, np.ndarray, dict[int, np.ndarray]]:
    """Fit a Cox PH model and return metrics + raw test-set predictions.

    Returns:
        metrics: dict with harrell, td_auc, horizon_auroc, horizon_brier
        risk_test: linear predictor on the test set (for paired bootstrap)
        prob_at_h: dict h -> 1 - S(h | x_test) for each horizon (for paired AUROC)
    """
    cph, _ = _fit_cox(fm)
    risk_test = _cox_risk(cph, fm.X_test)
    t_test_cap = fm.y_test["time_to_event_days_1y"].to_numpy()
    e_test_cap = fm.y_test["event_indicator_1y"].astype(int).to_numpy()
    t_train_full = fm.y_train["time_to_event_days"].to_numpy()
    e_train_full = fm.y_train["event_indicator"].astype(int).to_numpy()
    t_test_full = fm.y_test["time_to_event_days"].to_numpy()
    e_test_full = fm.y_test["event_indicator"].astype(int).to_numpy()

    harrell = evaluation.bootstrap_metric(
        evaluation.harrell_c, t_test_cap, e_test_cap, risk_test, n_boot=n_boot,
    )
    td_auc = evaluation.time_dependent_auc(
        t_train_full, e_train_full, t_test_full, e_test_full, risk_test, list(HORIZONS),
    )
    horizon_auroc: dict[int, tuple[float, float, float]] = {}
    horizon_brier: dict[int, tuple[float, float, float]] = {}
    horizon_n: dict[int, dict[str, int]] = {}
    prob_at_h: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        s_at = _cox_survival_at(cph, fm.X_test, h)
        p = 1.0 - s_at
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        n_eligible = int(np.sum(~np.isnan(y_t)))
        n_events = int(np.nansum(y_t))
        horizon_n[int(h)] = {"n_eligible": n_eligible, "n_events": n_events}
        horizon_auroc[int(h)] = evaluation.bootstrap_metric(
            evaluation.binary_auroc, y_t, p, n_boot=n_boot,
        )
        horizon_brier[int(h)] = evaluation.bootstrap_metric(
            evaluation.binary_brier, y_t, p, n_boot=n_boot,
        )
        prob_at_h[int(h)] = p

    log.info("%s: Harrell C=%.3f [%.3f, %.3f]; AUROC365=%.3f [%.3f, %.3f]",
             name, harrell[0], harrell[1], harrell[2],
             horizon_auroc[365][0], horizon_auroc[365][1], horizon_auroc[365][2])

    metrics = {
        "name": name,
        "n_features": len(fm.feature_names),
        "harrell_c": harrell,
        "td_auc": {int(k): float(v) for k, v in td_auc.items()},
        "horizon_auroc": horizon_auroc,
        "horizon_brier": horizon_brier,
        "horizon_n": horizon_n,
    }
    return metrics, risk_test, prob_at_h


def _paired_bootstrap_auroc_diff(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
    n_boot: int = 1000, seed: int = config.SEED,
) -> dict:
    """Paired bootstrap of AUROC_a - AUROC_b with 95% percentile CI."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point_a = evaluation.binary_auroc(y_true, prob_a)
    point_b = evaluation.binary_auroc(y_true, prob_b)
    point_diff = point_a - point_b
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = (
            evaluation.binary_auroc(y_true[idx], prob_a[idx])
            - evaluation.binary_auroc(y_true[idx], prob_b[idx])
        )
    boots = boots[np.isfinite(boots)]
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    p_two_sided = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return {
        "auroc_a": float(point_a),
        "auroc_b": float(point_b),
        "diff": float(point_diff),
        "diff_lo95": lo,
        "diff_hi95": hi,
        "p_two_sided": p_two_sided,
        "n_boot": n_boot,
    }


def _paired_bootstrap_c_diff(
    t_test: np.ndarray, e_test: np.ndarray,
    risk_a: np.ndarray, risk_b: np.ndarray,
    n_boot: int = 1000, seed: int = config.SEED,
) -> dict:
    """Paired bootstrap of Harrell C_a - C_b with 95% percentile CI."""
    rng = np.random.default_rng(seed)
    n = len(t_test)
    point_a = evaluation.harrell_c(t_test, e_test, risk_a)
    point_b = evaluation.harrell_c(t_test, e_test, risk_b)
    point_diff = point_a - point_b
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = (
            evaluation.harrell_c(t_test[idx], e_test[idx], risk_a[idx])
            - evaluation.harrell_c(t_test[idx], e_test[idx], risk_b[idx])
        )
    boots = boots[np.isfinite(boots)]
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    p_two_sided = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return {
        "c_a": float(point_a),
        "c_b": float(point_b),
        "diff": float(point_diff),
        "diff_lo95": lo,
        "diff_hi95": hi,
        "p_two_sided": p_two_sided,
        "n_boot": n_boot,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "models_medication.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)

    log.info("=== eMAR-eligible subset ===")
    fm_static = assemble(cohort_mode="emar", medication_features=False)
    fm_meds = assemble(cohort_mode="emar", medication_features=True)
    log.info("static: train=%s test=%s, %d features",
             fm_static.X_train.shape, fm_static.X_test.shape, len(fm_static.feature_names))
    log.info("meds  : train=%s test=%s, %d features",
             fm_meds.X_train.shape, fm_meds.X_test.shape, len(fm_meds.feature_names))

    # Fit and evaluate Cox PH (static) and Cox PH (static + meds)
    cox_static_m, risk_a, prob_a = _eval_cox("cox_static_emar", fm_static)
    cox_meds_m, risk_b, prob_b = _eval_cox("cox_meds_emar", fm_meds)

    # Paired AUROC differences
    paired_auroc: dict[int, dict] = {}
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm_static.y_test[target], errors="coerce").to_numpy().astype(float)
        # Both models share the same y_test (assemble is deterministic on the
        # split); confirm:
        y_b = pd.to_numeric(fm_meds.y_test[target], errors="coerce").to_numpy().astype(float)
        assert np.array_equal(np.nan_to_num(y_t, nan=-1), np.nan_to_num(y_b, nan=-1))
        diff = _paired_bootstrap_auroc_diff(y_t, prob_b[int(h)], prob_a[int(h)])
        paired_auroc[int(h)] = diff
        log.info("AUROC@%dd diff (meds - static) = %+.4f [%+.4f, %+.4f]; p=%.3f",
                 int(h), diff["diff"], diff["diff_lo95"], diff["diff_hi95"], diff["p_two_sided"])

    # Paired Harrell C difference
    t_test_cap = fm_static.y_test["time_to_event_days_1y"].to_numpy()
    e_test_cap = fm_static.y_test["event_indicator_1y"].astype(int).to_numpy()
    paired_c = _paired_bootstrap_c_diff(t_test_cap, e_test_cap, risk_b, risk_a)
    log.info("Harrell C diff (meds - static) = %+.4f [%+.4f, %+.4f]; p=%.3f",
             paired_c["diff"], paired_c["diff_lo95"], paired_c["diff_hi95"], paired_c["p_two_sided"])

    # Logistic comparisons per horizon
    logistic_static = {}
    logistic_meds = {}
    paired_logistic = {}
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        clf_a, sc_a, feat_a = _fit_logistic(fm_static, target)
        p_a = _logistic_predict(clf_a, sc_a, fm_static.X_test, feat_a)
        clf_b, sc_b, feat_b = _fit_logistic(fm_meds, target)
        p_b = _logistic_predict(clf_b, sc_b, fm_meds.X_test, feat_b)
        y_t = pd.to_numeric(fm_static.y_test[target], errors="coerce").to_numpy().astype(float)
        a_roc = evaluation.bootstrap_metric(evaluation.binary_auroc, y_t, p_a)
        b_roc = evaluation.bootstrap_metric(evaluation.binary_auroc, y_t, p_b)
        diff = _paired_bootstrap_auroc_diff(y_t, p_b, p_a)
        logistic_static[int(h)] = {"auroc": a_roc}
        logistic_meds[int(h)] = {"auroc": b_roc}
        paired_logistic[int(h)] = diff
        log.info("Logistic %dd: static=%.3f, meds=%.3f, diff=%+.4f [%+.4f, %+.4f]",
                 int(h), a_roc[0], b_roc[0],
                 diff["diff"], diff["diff_lo95"], diff["diff_hi95"])

    summary = {
        "cohort_mode": "emar",
        "n_train": len(fm_static.X_train),
        "n_test": len(fm_static.X_test),
        "cox_static": cox_static_m,
        "cox_meds": cox_meds_m,
        "logistic_static": logistic_static,
        "logistic_meds": logistic_meds,
        "paired_auroc_cox_meds_minus_static": paired_auroc,
        "paired_c_cox_meds_minus_static": paired_c,
        "paired_auroc_logistic_meds_minus_static": paired_logistic,
    }
    out_json = config.RESULTS_DIR / "medication_baseline_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out_json)

    # Tabular summary
    rows = []
    for h in HORIZONS:
        h_int = int(h)
        rows.append({
            "horizon_d": h_int,
            "cox_static_auroc": cox_static_m["horizon_auroc"][h_int][0],
            "cox_meds_auroc": cox_meds_m["horizon_auroc"][h_int][0],
            "cox_diff": paired_auroc[h_int]["diff"],
            "cox_diff_lo95": paired_auroc[h_int]["diff_lo95"],
            "cox_diff_hi95": paired_auroc[h_int]["diff_hi95"],
            "cox_diff_p": paired_auroc[h_int]["p_two_sided"],
            "logistic_static_auroc": logistic_static[h_int]["auroc"][0],
            "logistic_meds_auroc": logistic_meds[h_int]["auroc"][0],
            "logistic_diff": paired_logistic[h_int]["diff"],
            "logistic_diff_p": paired_logistic[h_int]["p_two_sided"],
        })
    table = pd.DataFrame(rows)
    table_path = config.RESULTS_DIR / "medication_baseline_metrics.csv"
    table.to_csv(table_path, index=False)
    log.info("wrote %s\n%s", table_path, table.round(4).to_string(index=False))

    paired_path = config.RESULTS_DIR / "medication_paired_diffs.csv"
    pd.DataFrame([
        {"comparison": "Cox 1y Harrell C", **paired_c},
    ] + [
        {"comparison": f"Cox AUROC@{h}d", **v}
        for h, v in paired_auroc.items()
    ] + [
        {"comparison": f"Logistic AUROC@{h}d", **v}
        for h, v in paired_logistic.items()
    ]).to_csv(paired_path, index=False)
    log.info("wrote %s", paired_path)


if __name__ == "__main__":
    main()
