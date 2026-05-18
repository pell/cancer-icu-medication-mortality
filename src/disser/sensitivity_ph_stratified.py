"""Sensitivity analysis: stratified Cox PH on sofa_total to address its
documented proportional-hazards violation (Schoenfeld p < 0.001).

We refit the eMAR Cox+meds model with sofa_total entered as a stratification
variable (binned into quartiles) rather than as a covariate. This relaxes the
PH assumption for the worst-violating covariate while preserving the rest of
the model. We then re-run the paired DeLong test against the static-only Cox
on the same eMAR test set.

Output: results/sensitivity_ph_stratified.csv
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from disser import config, evaluation
from disser.features import assemble
from disser.models_baseline import HORIZONS, _drop_collinear, _fit_cox, _cox_survival_at

log = logging.getLogger(__name__)


def _fit_cox_stratified(fm, strata_col: str = "sofa_total",
                          n_strata: int = 4) -> tuple[CoxPHFitter, pd.DataFrame]:
    """Fit Cox PH stratified on quartile bins of `strata_col`.

    Returns the fitted CPH plus the test-set frame ready for survival prediction
    with the stratum column attached.
    """
    df = fm.X_train.copy()
    df["T"] = fm.y_train["time_to_event_days_1y"].to_numpy()
    df["E"] = fm.y_train["event_indicator_1y"].astype(int).to_numpy()
    quartiles, bin_edges = pd.qcut(
        df[strata_col], q=n_strata, retbins=True, labels=False, duplicates="drop",
    )
    df["_stratum"] = quartiles.astype(int)
    df = df.drop(columns=[strata_col])
    df = _drop_collinear(df)
    feature_cols = [c for c in df.columns if c not in ("T", "E", "_stratum")]

    cph = CoxPHFitter(penalizer=0.05, l1_ratio=0.0, strata=["_stratum"])
    cph.fit(df, duration_col="T", event_col="E", show_progress=False, robust=False)

    # Build a parallel test frame with the same stratum binning.
    test_df = fm.X_test.copy()
    bin_edges = bin_edges.copy()
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    test_df["_stratum"] = pd.cut(
        test_df[strata_col], bins=bin_edges, labels=False, include_lowest=True,
    ).astype("Int64").fillna(0).astype(int)
    test_df = test_df.drop(columns=[strata_col])
    return cph, test_df, feature_cols


def _stratified_survival_at(cph: CoxPHFitter, test_df: pd.DataFrame,
                              feature_cols: list[str], horizon: float) -> np.ndarray:
    """Per-row survival probability at horizon using the stratified baselines."""
    feat = [c for c in cph.params_.index if c in test_df.columns]
    sf = cph.predict_survival_function(
        test_df[feat + ["_stratum"]], times=[horizon],
    )
    return sf.iloc[0].to_numpy()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "sensitivity_ph_stratified.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)

    fm_meds = assemble(cohort_mode="emar", medication_features=True)
    fm_static = assemble(cohort_mode="emar", medication_features=False)

    # Standard Cox+meds (un-stratified) for reference.
    cph_meds_std, _ = _fit_cox(fm_meds)
    # Stratified Cox+meds.
    cph_meds_strat, test_df_strat, _ = _fit_cox_stratified(fm_meds)
    # Static Cox un-stratified for the comparison.
    cph_static, _ = _fit_cox(fm_static)

    rows = []
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm_meds.y_test[target], errors="coerce") \
                .to_numpy().astype(float)

        p_meds_std = 1.0 - _cox_survival_at(cph_meds_std, fm_meds.X_test, h)
        p_meds_strat = 1.0 - _stratified_survival_at(
            cph_meds_strat, test_df_strat, list(test_df_strat.columns), h,
        )
        p_static = 1.0 - _cox_survival_at(cph_static, fm_static.X_test, h)

        for label, prob in [("cox_meds_un_stratified", p_meds_std),
                              ("cox_meds_stratified", p_meds_strat),
                              ("cox_static", p_static)]:
            rows.append({
                "horizon_d": int(h), "model": label,
                "auroc": evaluation.binary_auroc(y_t, prob),
                "brier": evaluation.binary_brier(y_t, prob),
            })

        # DeLong: stratified Cox+meds vs un-stratified Cox+meds, and stratified vs static
        for a, b, name in [
            (p_meds_strat, p_meds_std, "stratified_minus_unstratified"),
            (p_meds_strat, p_static, "stratified_minus_cox_static"),
            (p_meds_std, p_static, "unstratified_minus_cox_static"),
        ]:
            res = evaluation.delong_test(y_t, a, b)
            rows.append({
                "horizon_d": int(h), "model": f"DELONG_{name}",
                "auroc": res["diff"],     # stored for sortability
                "brier": res["p_two_sided"],
            })

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "sensitivity_ph_stratified.csv"
    df.to_csv(out, index=False)

    main_rows = df[~df["model"].str.startswith("DELONG_")]
    log.info("AUROC by model and horizon:\n%s",
             main_rows.pivot_table(index="horizon_d", columns="model", values="auroc")
             .round(3).to_string())
    delong_rows = df[df["model"].str.startswith("DELONG_")].copy()
    delong_rows["test"] = delong_rows["model"].str.replace("DELONG_", "")
    delong_rows = delong_rows.rename(columns={"auroc": "diff", "brier": "p_two_sided"})
    log.info("DeLong differences:\n%s",
             delong_rows[["horizon_d", "test", "diff", "p_two_sided"]]
             .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
