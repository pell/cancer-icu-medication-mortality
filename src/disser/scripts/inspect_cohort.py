"""Quick inspection of the saved cohort and CONSORT flow."""
from __future__ import annotations

import json

import pandas as pd

from disser import config


def main() -> None:
    df = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    print("shape:", df.shape)
    print()
    print("=== anchor_year_group breakdown ===")
    print(df["anchor_year_group"].value_counts(dropna=False))
    print()
    print("=== gender / metastatic / in_hosp_death ===")
    print("gender:", df["gender"].value_counts().to_dict())
    print("metastatic n=", int(df["metastatic"].sum()), "/", len(df))
    print("ever_in_hosp_death n=", int(df["ever_in_hosp_death"].sum()))
    print("in_hosp_death (index admission only):", int(df["in_hosp_death"].sum()))
    print()
    print("=== age summary ===")
    print(df[["age_at_intime", "age_at_intime_frac"]].describe())
    print()
    print("=== censor and survival columns ===")
    surv_cols = [
        "time_to_event_days", "event_indicator",
        "time_to_event_days_1y", "event_indicator_1y",
        "censor_days", "days_to_death",
    ]
    print(df[surv_cols].describe())
    print()
    print("=== orthogonal stratum flags ===")
    has_cols = [c for c in df.columns if c.startswith("has_")]
    print(df[has_cols].sum().to_string())
    print()
    print("=== CONSORT flow ===")
    flow = json.loads((config.RESULTS_DIR / "cohort_flow.json").read_text(encoding="utf-8"))
    for e in flow:
        print(
            f"  {e['step']:60s} "
            f"subjects={e['n_subjects']:>7d}  "
            f"adm={e['n_admissions']}  "
            f"icu={e['n_icu_stays']}  "
            f"{e.get('note', '')}"
        )


if __name__ == "__main__":
    main()
