"""Inspect saved eICU metrics."""
from __future__ import annotations

import json

from disser import config


def main() -> None:
    d = json.loads((config.RESULTS_DIR / "eicu_metrics.json").read_text())
    print("eICU metrics summary")
    print("--------------------")
    print(f"n_train={d['n_train']}  n_val={d['n_val']}  n_test={d['n_test']}  "
          f"event_rate={d['event_rate_test']:.3f}")
    print()
    for k in ["logistic_static_auroc", "logistic_meds_auroc", "hawkes_auroc"]:
        print(f"{k}: {d[k]:.4f}")
    print()
    print("DeLong tests:")
    for k in ["delong_meds_minus_static", "delong_hawkes_minus_static",
              "delong_hawkes_minus_meds"]:
        v = d[k]
        print(f"  {k}: diff={v['diff']:+.4f}  z={v['z']:.3f}  p={v['p_two_sided']:.4f}")
    print()
    print("Brier:")
    for k in ["logistic_static_brier", "logistic_meds_brier", "hawkes_brier"]:
        print(f"  {k}: {d[k]:.4f}")
    print()
    print("Calibration (slope, intercept):")
    for k in ["logistic_static_calibration", "logistic_meds_calibration", "hawkes_calibration"]:
        print(f"  {k}: {d[k]}")


if __name__ == "__main__":
    main()
