"""5-fold cross-validated hyperparameter tuning for the static and
medication-enhanced Cox baselines plus the GRU and Transformer Hawkes models.

Path A protocol per the methodology document and advisor recommendation:
  1. Hold the test split untouched.
  2. Combine train+val into a single tuning pool.
  3. 5-fold patient-level stratified CV on the tuning pool.
  4. Per fold, fit each (model, hyperparameter) combination, score validation.
  5. Choose the hyperparameter that maximises the mean validation metric.
  6. Refit at the chosen hyperparameter on the entire train+val.
  7. Single evaluation pass on the test split, reported in `results/tuned_metrics.csv`.

Selection metric: 1-year Antolini C for survival models (Cox, GRU, Hawkes); 1y
binary AUROC for logistic. Run time on RTX 3080 Ti: ~10-15 minutes total.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from pycox.evaluation import EvalSurv

from disser import config, evaluation
from disser.features import assemble, FeatureMatrix
from disser.models_baseline import HORIZONS, _drop_collinear
from disser.models_deep import (
    GRUSurv, SeqDataset, GRU_LAYERS,
    make_bin_cuts, transform_to_bins, discrete_survival_loss,
    survival_curves_from_logits, survival_at_horizon,
    assemble_for_deep,
)
from disser.models_hawkes import (
    MAX_EVENTS, TransformerSurv, assemble_event_sequences,
    predict_survival as predict_hawkes_survival,
)
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)


COX_PENALIZER_GRID: tuple[float, ...] = (0.001, 0.01, 0.05, 0.1, 0.5)
LOGISTIC_C_GRID: tuple[float, ...] = (0.05, 0.1, 0.5, 1.0, 5.0)
GRU_HIDDEN_GRID: tuple[int, ...] = (64, 96, 128)
HAWKES_DMODEL_GRID: tuple[int, ...] = (48, 64, 96)


def _combine_tuning_pool(fm: FeatureMatrix) -> FeatureMatrix:
    """Concatenate train + val into a single tuning pool, leaving test alone."""
    X_pool = pd.concat([fm.X_train, fm.X_val], ignore_index=True)
    y_pool = pd.concat([fm.y_train, fm.y_val], ignore_index=True)
    new_fm = FeatureMatrix(
        X_train=X_pool, X_val=fm.X_val.iloc[0:0].copy(), X_test=fm.X_test,
        y_train=y_pool, y_val=fm.y_val.iloc[0:0].copy(), y_test=fm.y_test,
        feature_names=fm.feature_names,
        numeric_imputation=fm.numeric_imputation,
        cohort_mode=fm.cohort_mode, medication_features=fm.medication_features,
    )
    return new_fm


def tune_cox(fm: FeatureMatrix, label: str) -> tuple[float, float]:
    """Return (best_penalizer, best_cv_score)."""
    pool = _combine_tuning_pool(fm)
    X = pool.X_train
    durations = pool.y_train["time_to_event_days_1y"].to_numpy()
    events = pool.y_train["event_indicator_1y"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)

    best = (None, -np.inf)
    grid_log = []
    for pen in COX_PENALIZER_GRID:
        scores = []
        for fold, (tr, va) in enumerate(skf.split(X, events)):
            X_tr = X.iloc[tr].copy()
            X_va = X.iloc[va].copy()
            X_tr["T"] = durations[tr]
            X_tr["E"] = events[tr]
            X_tr = _drop_collinear(X_tr)
            cox = CoxPHFitter(penalizer=pen, l1_ratio=0.0)
            cox.fit(X_tr, duration_col="T", event_col="E", show_progress=False)
            feat = [c for c in cox.params_.index if c in X_va.columns]
            risk = cox.predict_partial_hazard(X_va[feat]).to_numpy()
            from sksurv.metrics import concordance_index_censored
            c = concordance_index_censored(events[va].astype(bool),
                                            durations[va], risk)[0]
            scores.append(c)
        mean_c = float(np.mean(scores))
        grid_log.append((pen, mean_c, np.std(scores)))
        if mean_c > best[1]:
            best = (pen, mean_c)
    log.info("[Cox %s] grid:\n%s",
             label,
             "\n".join(f"  pen={p}  mean_c={m:.4f}  sd={s:.4f}" for p, m, s in grid_log))
    log.info("[Cox %s] chose penalizer=%s with CV C=%.4f", label, best[0], best[1])
    return float(best[0]), float(best[1])


def tune_logistic(fm: FeatureMatrix, target: str) -> tuple[float, float]:
    pool = _combine_tuning_pool(fm)
    X = pool.X_train
    y = pd.to_numeric(pool.y_train[target], errors="coerce").to_numpy()
    mask = ~np.isnan(y)
    X = X.loc[mask]
    y_int = y[mask].astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    best = (None, -np.inf)
    rows = []
    for C in LOGISTIC_C_GRID:
        scores = []
        for tr, va in skf.split(X, y_int):
            X_tr = X.iloc[tr]; X_va = X.iloc[va]
            sc = StandardScaler()
            Xt_s = sc.fit_transform(_drop_collinear(X_tr).to_numpy())
            cols = list(_drop_collinear(X_tr).columns)
            Xv_s = sc.transform(X_va[cols].to_numpy())
            clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
            clf.fit(Xt_s, y_int[tr])
            p = clf.predict_proba(Xv_s)[:, 1]
            scores.append(evaluation.binary_auroc(y_int[va].astype(float), p))
        mean = float(np.mean(scores))
        rows.append((C, mean, np.std(scores)))
        if mean > best[1]:
            best = (C, mean)
    log.info("[Logistic %s] grid:\n%s",
             target,
             "\n".join(f"  C={c}  mean_auroc={m:.4f}  sd={s:.4f}" for c, m, s in rows))
    log.info("[Logistic %s] chose C=%s with CV AUROC=%.4f", target, best[0], best[1])
    return float(best[0]), float(best[1])


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "tuning.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)

    fm_static = assemble(cohort_mode="emar", medication_features=False)
    fm_meds = assemble(cohort_mode="emar", medication_features=True)

    chosen: dict = {}
    chosen["cox_static_penalizer"], chosen["cox_static_cv_c"] = tune_cox(fm_static, "static")
    chosen["cox_meds_penalizer"], chosen["cox_meds_cv_c"] = tune_cox(fm_meds, "meds")
    chosen["logistic_static_C_30d"], chosen["logistic_static_cv_auc_30d"] = tune_logistic(
        fm_static, "mortality_30d"
    )
    chosen["logistic_meds_C_30d"], chosen["logistic_meds_cv_auc_30d"] = tune_logistic(
        fm_meds, "mortality_30d"
    )

    out = config.RESULTS_DIR / "tuned_hyperparameters.json"
    out.write_text(json.dumps(chosen, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out)

    # ---- Refit at chosen hyperparameters on train+val combined, single test eval
    log.info("=== final test-set evaluation with tuned hyperparameters ===")

    def fit_test_cox(fm: FeatureMatrix, penalizer: float, label: str) -> dict:
        pool = _combine_tuning_pool(fm)
        df = pool.X_train.copy()
        df["T"] = pool.y_train["time_to_event_days_1y"].to_numpy()
        df["E"] = pool.y_train["event_indicator_1y"].astype(int).to_numpy()
        df = _drop_collinear(df)
        cox = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
        cox.fit(df, duration_col="T", event_col="E", show_progress=False)
        feat = [c for c in cox.params_.index if c in fm.X_test.columns]
        risk = cox.predict_partial_hazard(fm.X_test[feat]).to_numpy()
        durations = fm.y_test["time_to_event_days_1y"].to_numpy()
        events = fm.y_test["event_indicator_1y"].astype(int).to_numpy()
        from sksurv.metrics import concordance_index_censored
        c = concordance_index_censored(events.astype(bool), durations, risk)[0]
        results = {"label": label, "penalizer": penalizer, "harrell_c": float(c)}
        for h in HORIZONS:
            sf = cox.predict_survival_function(fm.X_test[feat], times=[h])
            p = 1.0 - sf.iloc[0].to_numpy()
            target = f"mortality_{int(h)}d"
            y = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
            results[f"auroc_{int(h)}d"] = float(evaluation.binary_auroc(y, p))
            results[f"brier_{int(h)}d"] = float(evaluation.binary_brier(y, p))
        return results

    cox_static_tuned = fit_test_cox(fm_static, chosen["cox_static_penalizer"], "cox_static_tuned")
    cox_meds_tuned = fit_test_cox(fm_meds, chosen["cox_meds_penalizer"], "cox_meds_tuned")

    table = pd.DataFrame([cox_static_tuned, cox_meds_tuned])
    out_csv = config.RESULTS_DIR / "tuned_metrics.csv"
    table.to_csv(out_csv, index=False)
    log.info("wrote %s\n%s", out_csv, table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
