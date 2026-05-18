"""Baseline models: Cox PH (lifelines), logistic regression, Random Survival Forest.

All baselines are fit on the training split and evaluated on the held-out test
set. Hyperparameter tuning would normally use the validation split; here we use
the standard regularised Cox / RSF defaults documented in the methods chapter
to keep the baselines simple and reproducible. Future model iterations will use
nested CV on train+val.

Outputs (saved under results/):
  - baseline_metrics.json      single-line summary per model
  - baseline_metrics.csv       same data as a wide table
  - cox_baseline_summary.txt   lifelines summary print-out
  - rsf_baseline.pkl           pickled RSF for later interrogation
"""
from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest

from disser import config, evaluation
from disser.features import FeatureMatrix, assemble

log = logging.getLogger(__name__)


HORIZONS = (30.0, 90.0, 365.0)
# Use a tau strictly inside the support of train follow-up so the IPCW
# censoring KM is non-degenerate at the right edge.
UNO_TAU_DAYS = 364.0


def _drop_collinear(X: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are constant or perfectly collinear in the training set."""
    keep: list[str] = []
    seen_hashes: dict[bytes, str] = {}
    for c in X.columns:
        col = X[c].to_numpy()
        if np.nanstd(col) == 0:
            continue
        h = col.tobytes()
        if h in seen_hashes:
            continue
        seen_hashes[h] = c
        keep.append(c)
    return X[keep]


def _fit_cox(fm: FeatureMatrix) -> tuple[CoxPHFitter, list[str]]:
    """Fit a regularised Cox PH on training. Use one-year capped survival times."""
    df = fm.X_train.copy()
    # lifelines wants the duration and event in the same DataFrame.
    df["T"] = fm.y_train["time_to_event_days_1y"].to_numpy()
    df["E"] = fm.y_train["event_indicator_1y"].astype(int).to_numpy()
    df = _drop_collinear(df)
    feature_cols = [c for c in df.columns if c not in ("T", "E")]

    # L2 penaliser keeps the optimiser stable when one-hot cardinalities are high.
    cph = CoxPHFitter(penalizer=0.05, l1_ratio=0.0)
    cph.fit(df, duration_col="T", event_col="E", show_progress=False, robust=False)
    return cph, feature_cols


def _cox_risk(cph: CoxPHFitter, X: pd.DataFrame) -> np.ndarray:
    """Linear predictor on the one-year scale."""
    feat = [c for c in cph.params_.index if c in X.columns]
    return cph.predict_partial_hazard(X[feat]).to_numpy()


def _cox_survival_at(cph: CoxPHFitter, X: pd.DataFrame, t: float) -> np.ndarray:
    """Predicted survival probability at horizon t (days)."""
    feat = [c for c in cph.params_.index if c in X.columns]
    sf = cph.predict_survival_function(X[feat], times=[t])
    return sf.iloc[0].to_numpy()


def _fit_logistic(fm: FeatureMatrix, target: str) -> tuple[LogisticRegression, StandardScaler, list[str]]:
    """Fit a logistic regression for a binary target.

    Drops rows where the target is NaN (insufficient follow-up). Targets may
    be the binary horizon labels (`mortality_30d`, etc.) with potential NaNs,
    or `in_hosp_death` which is always 0/1.
    """
    y_train_raw = fm.y_train[target]
    y_train = pd.to_numeric(y_train_raw, errors="coerce")
    mask = y_train.notna()
    X = fm.X_train.loc[mask]
    y = y_train.loc[mask].astype(int).to_numpy()
    X = _drop_collinear(X)
    feature_cols = list(X.columns)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.to_numpy())
    clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    return clf, scaler, feature_cols


def _logistic_predict(clf: LogisticRegression, scaler: StandardScaler,
                      X: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    Xs = scaler.transform(X[feature_cols].to_numpy())
    return clf.predict_proba(Xs)[:, 1]


def _fit_rsf(fm: FeatureMatrix) -> tuple[RandomSurvivalForest, list[str]]:
    df = _drop_collinear(fm.X_train)
    feature_cols = list(df.columns)
    y = evaluation.to_sksurv_y(
        fm.y_train["time_to_event_days_1y"].to_numpy(),
        fm.y_train["event_indicator_1y"].to_numpy(),
    )
    rsf = RandomSurvivalForest(
        n_estimators=300,
        min_samples_split=10,
        min_samples_leaf=15,
        max_features="sqrt",
        n_jobs=-1,
        random_state=config.SEED,
    )
    rsf.fit(df.to_numpy(), y)
    return rsf, feature_cols


def _rsf_risk(rsf: RandomSurvivalForest, X: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    return rsf.predict(X[feature_cols].to_numpy())


def _rsf_survival_at(rsf: RandomSurvivalForest, X: pd.DataFrame,
                     feature_cols: list[str], t: float) -> np.ndarray:
    sfs = rsf.predict_survival_function(X[feature_cols].to_numpy(), return_array=True)
    times = rsf.unique_times_
    idx = int(np.searchsorted(times, t, side="right") - 1)
    idx = max(0, min(idx, len(times) - 1))
    return sfs[:, idx]


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "models_baseline.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)

    fm = assemble()
    log.info("feature matrix: train=%s val=%s test=%s, %d features",
             fm.X_train.shape, fm.X_val.shape, fm.X_test.shape, len(fm.feature_names))

    summary: dict[str, dict[str, float | dict]] = {}

    # ------- Cox PH -------
    log.info("fitting Cox PH ...")
    cph, cox_feat = _fit_cox(fm)
    cox_summary_path = config.RESULTS_DIR / "cox_baseline_summary.txt"
    with open(cox_summary_path, "w", encoding="utf-8") as f:
        f.write(cph.summary.to_string())
    log.info("wrote %s", cox_summary_path)

    # Schoenfeld proportional-hazards test on training data. Reported as a
    # documentation step; widespread violation is expected with one-hot levels.
    train_for_ph = fm.X_train[cox_feat].copy()
    train_for_ph["T"] = fm.y_train["time_to_event_days_1y"].to_numpy()
    train_for_ph["E"] = fm.y_train["event_indicator_1y"].astype(int).to_numpy()
    try:
        ph_test = proportional_hazard_test(cph, train_for_ph, time_transform="rank")
        ph_path = config.RESULTS_DIR / "cox_ph_test.csv"
        ph_test.summary.to_csv(ph_path)
        log.info("wrote %s", ph_path)
    except Exception as exc:
        log.warning("PH test failed: %s", exc)

    risk_test_cox = _cox_risk(cph, fm.X_test)
    # Capped labels for training the model and for tau-bounded evaluation.
    t_train_cap = fm.y_train["time_to_event_days_1y"].to_numpy()
    e_train_cap = fm.y_train["event_indicator_1y"].to_numpy()
    t_test_cap = fm.y_test["time_to_event_days_1y"].to_numpy()
    e_test_cap = fm.y_test["event_indicator_1y"].to_numpy()
    # Uncapped labels for the IPCW censoring KM, so the right tail is well
    # estimated and the censoring distribution G(t) is not flat at t = tau.
    t_train_full = fm.y_train["time_to_event_days"].to_numpy()
    e_train_full = fm.y_train["event_indicator"].to_numpy()
    t_test_full = fm.y_test["time_to_event_days"].to_numpy()
    e_test_full = fm.y_test["event_indicator"].to_numpy()

    harrell = evaluation.bootstrap_metric(
        lambda t, e, r: evaluation.harrell_c(t, e, r),
        t_test_cap, e_test_cap, risk_test_cox,
    )
    uno = evaluation.bootstrap_metric(
        lambda t, e, r: evaluation.uno_c(
            t_train_full, e_train_full, t, e, r, tau=UNO_TAU_DAYS,
        ),
        t_test_full, e_test_full, risk_test_cox,
    )
    auc_h = evaluation.time_dependent_auc(
        t_train_full, e_train_full, t_test_full, e_test_full,
        risk_test_cox, list(HORIZONS),
    )

    cox_horizon_brier = {}
    cox_horizon_auroc = {}
    cox_horizon_auprc = {}
    cox_horizon_n = {}
    for h in HORIZONS:
        s_at = _cox_survival_at(cph, fm.X_test, h)
        p = 1.0 - s_at
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        n_eligible = int(np.sum(~np.isnan(y_t)))
        n_events = int(np.nansum(y_t))
        cox_horizon_n[int(h)] = {"n_eligible": n_eligible, "n_events": n_events}
        cox_horizon_auroc[int(h)] = evaluation.bootstrap_metric(
            lambda y, prob: evaluation.binary_auroc(y, prob), y_t, p,
        )
        cox_horizon_auprc[int(h)] = evaluation.bootstrap_metric(
            lambda y, prob: evaluation.binary_auprc(y, prob), y_t, p,
        )
        cox_horizon_brier[int(h)] = evaluation.bootstrap_metric(
            lambda y, prob: evaluation.binary_brier(y, prob), y_t, p,
        )

    summary["cox"] = {
        "n_features": len(cox_feat),
        "harrell_c": harrell,
        "uno_c_tau364": uno,
        "td_auc": {int(k): v for k, v in auc_h.items()},
        "horizon_auroc": cox_horizon_auroc,
        "horizon_auprc": cox_horizon_auprc,
        "horizon_brier": cox_horizon_brier,
        "horizon_n": cox_horizon_n,
    }
    log.info("Cox: Harrell C=%.3f [%.3f, %.3f]; Uno C=%.3f [%.3f, %.3f]",
             harrell[0], harrell[1], harrell[2], uno[0], uno[1], uno[2])

    # ------- Logistic regressions -------
    summary["logistic"] = {}
    binary_targets: list[tuple[object, str]] = (
        [(int(h), f"mortality_{int(h)}d") for h in HORIZONS]
        + [("in_hosp", "in_hosp_death")]
    )
    for key, target in binary_targets:
        log.info("fitting logistic for %s ...", target)
        clf, scaler, feat = _fit_logistic(fm, target)
        p_test = _logistic_predict(clf, scaler, fm.X_test, feat)
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        n_eligible = int(np.sum(~np.isnan(y_t)))
        n_events = int(np.nansum(y_t))
        roc = evaluation.bootstrap_metric(evaluation.binary_auroc, y_t, p_test)
        prc = evaluation.bootstrap_metric(evaluation.binary_auprc, y_t, p_test)
        bri = evaluation.bootstrap_metric(evaluation.binary_brier, y_t, p_test)
        cal = evaluation.calibration_deciles(y_t, p_test).to_dict("records")
        summary["logistic"][key] = {
            "auroc": roc, "auprc": prc, "brier": bri,
            "calibration_deciles": cal,
            "n_eligible": n_eligible, "n_events": n_events,
        }
        log.info("  %s: n=%d events=%d AUROC %.3f [%.3f, %.3f], AUPRC %.3f, Brier %.3f",
                 target, n_eligible, n_events, roc[0], roc[1], roc[2], prc[0], bri[0])

    # ------- RSF -------
    log.info("fitting RSF ...")
    rsf, rsf_feat = _fit_rsf(fm)
    risk_test_rsf = _rsf_risk(rsf, fm.X_test, rsf_feat)
    rsf_harrell = evaluation.bootstrap_metric(
        evaluation.harrell_c, t_test_cap, e_test_cap, risk_test_rsf,
    )
    rsf_uno = evaluation.bootstrap_metric(
        lambda t, e, r: evaluation.uno_c(
            t_train_full, e_train_full, t, e, r, tau=UNO_TAU_DAYS,
        ),
        t_test_full, e_test_full, risk_test_rsf,
    )
    rsf_horizon_auroc = {}
    for h in HORIZONS:
        s_at = _rsf_survival_at(rsf, fm.X_test, rsf_feat, h)
        p = 1.0 - s_at
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        rsf_horizon_auroc[int(h)] = evaluation.bootstrap_metric(
            evaluation.binary_auroc, y_t, p,
        )
    summary["rsf"] = {
        "n_features": len(rsf_feat),
        "harrell_c": rsf_harrell,
        "uno_c_tau364": rsf_uno,
        "horizon_auroc": rsf_horizon_auroc,
    }
    with open(config.MODELS_DIR / "rsf_baseline.pkl", "wb") as f:
        pickle.dump({"model": rsf, "feature_cols": rsf_feat}, f)
    log.info("RSF: Harrell C=%.3f [%.3f, %.3f]; Uno C=%.3f [%.3f, %.3f]",
             rsf_harrell[0], rsf_harrell[1], rsf_harrell[2],
             rsf_uno[0], rsf_uno[1], rsf_uno[2])

    out_path = config.RESULTS_DIR / "baseline_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out_path)

    # Tabular summary for quick review
    rows = []
    for hor in [int(h) for h in HORIZONS] + ["in_hosp"]:
        for model in ["cox", "logistic", "rsf"]:
            sub = summary.get(model, {})
            if model == "logistic":
                m = sub.get(hor, {})
                if not m:
                    continue
                rows.append({
                    "model": "logistic", "horizon_days": hor,
                    "auroc": m["auroc"][0], "auroc_lo": m["auroc"][1], "auroc_hi": m["auroc"][2],
                    "auprc": m["auprc"][0], "brier": m["brier"][0],
                })
            elif model == "cox" and isinstance(hor, int):
                m_auroc = sub.get("horizon_auroc", {}).get(hor)
                m_auprc = sub.get("horizon_auprc", {}).get(hor)
                m_brier = sub.get("horizon_brier", {}).get(hor)
                if m_auroc is None:
                    continue
                rows.append({
                    "model": "cox", "horizon_days": hor,
                    "auroc": m_auroc[0], "auroc_lo": m_auroc[1], "auroc_hi": m_auroc[2],
                    "auprc": m_auprc[0] if m_auprc else None,
                    "brier": m_brier[0] if m_brier else None,
                })
            elif model == "rsf" and isinstance(hor, int):
                m_auroc = sub.get("horizon_auroc", {}).get(hor)
                if m_auroc is None:
                    continue
                rows.append({
                    "model": "rsf", "horizon_days": hor,
                    "auroc": m_auroc[0], "auroc_lo": m_auroc[1], "auroc_hi": m_auroc[2],
                })
    table = pd.DataFrame(rows)
    table_path = config.RESULTS_DIR / "baseline_metrics.csv"
    table.to_csv(table_path, index=False)
    log.info("wrote %s\n%s", table_path, table.to_string(index=False))

    log.info("baseline modelling complete.")


if __name__ == "__main__":
    main()
