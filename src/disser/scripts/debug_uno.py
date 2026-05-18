"""Diagnose whether Uno's C-index differs from Harrell's in this cohort.

If they coincide because the IPCW correction is small, that's not a bug —
it just means the censoring distribution does not vary materially with risk.
If they coincide because of a degenerate censoring KM at tau, that IS a bug.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw

from disser import config
from disser.features import assemble
from disser.evaluation import to_sksurv_y
from disser.models_baseline import _fit_cox, _cox_risk


def main() -> None:
    fm = assemble()
    cph, _ = _fit_cox(fm)
    risk_test = _cox_risk(cph, fm.X_test)

    t_train_full = fm.y_train["time_to_event_days"].to_numpy()
    e_train_full = fm.y_train["event_indicator"].to_numpy()
    t_test_full = fm.y_test["time_to_event_days"].to_numpy()
    e_test_full = fm.y_test["event_indicator"].to_numpy()

    t_train_cap = fm.y_train["time_to_event_days_1y"].to_numpy()
    e_train_cap = fm.y_train["event_indicator_1y"].to_numpy()
    t_test_cap = fm.y_test["time_to_event_days_1y"].to_numpy()
    e_test_cap = fm.y_test["event_indicator_1y"].to_numpy()

    print("=== train follow-up ===")
    print("uncapped: min={:.2f}  median={:.1f}  max={:.1f}".format(
        t_train_full.min(), np.median(t_train_full), t_train_full.max()))
    print("event rate (uncapped):", e_train_full.mean())
    print("censored events at time<365:", int(((e_train_full == 0) & (t_train_full < 365)).sum()))
    print("censored events at time>=365:", int(((e_train_full == 0) & (t_train_full >= 365)).sum()))
    print()
    print("=== test follow-up ===")
    print("test uncapped: min={:.2f} median={:.1f} max={:.1f}".format(
        t_test_full.min(), np.median(t_test_full), t_test_full.max()))
    print()

    harrell = concordance_index_censored(
        e_test_cap.astype(bool), t_test_cap, risk_test,
    )[0]

    for tau in [180.0, 270.0, 365.0, 364.0, 730.0]:
        try:
            y_train = to_sksurv_y(t_train_full, e_train_full)
            y_test = to_sksurv_y(t_test_full, e_test_full)
            uno = concordance_index_ipcw(y_train, y_test, risk_test, tau=tau)[0]
            print(f"  tau={tau:6.1f}  Uno IPCW C = {uno:.10f}   diff vs Harrell = {uno - harrell:+.6f}")
        except Exception as exc:
            print(f"  tau={tau:6.1f}  failed: {exc}")

    print()
    print(f"Harrell C (capped labels) = {harrell:.10f}")
    print()

    # Uno also differs from Harrell when the censoring distribution depends on
    # risk. Check a covariate-stratified censoring pattern.
    early_censored_train = (e_train_full == 0) & (t_train_full < 200)
    print("censoring distribution check on train: mean(early censored | top quartile risk):")
    risk_train = _cox_risk(cph, fm.X_train)
    quartiles = pd.qcut(risk_train, q=4, labels=False)
    for q in range(4):
        m = quartiles == q
        print(f"  risk Q{q+1}: P(censored before day 200) = {early_censored_train[m].mean():.3f}; "
              f"mean follow-up = {t_train_full[m].mean():.0f} days")


if __name__ == "__main__":
    main()
