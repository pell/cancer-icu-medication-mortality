"""Inspect data-quality anomalies flagged by the cohort builder.

Specifically: negative days_to_death, dod beyond censor_days, and
hospital_expire_flag / deathtime disagreements.
"""
from __future__ import annotations

import pandas as pd

from disser import config


def main() -> None:
    df = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    print(f"cohort size: {len(df)}")
    print()

    # 1. Negative days_to_death
    neg = df[df["days_to_death"] < 0]
    print(f"=== days_to_death < 0: n={len(neg)} ===")
    if len(neg):
        cols = [
            "subject_id", "stay_id", "intime", "deathtime", "dod",
            "days_to_death", "in_hosp_death", "hospital_expire_flag",
            "anchor_year_group",
        ]
        print(neg[cols].to_string(index=False))
        print()
        # Compute time gap in hours
        neg2 = neg.copy()
        neg2["dod_minus_intime_hours"] = (
            (neg2["dod"] - neg2["intime"]).dt.total_seconds() / 3600.0
        )
        print("dod - intime (hours):")
        print(neg2["dod_minus_intime_hours"].describe())
    print()

    # 2. dod after censor
    after = df[(df["days_to_death"].notna()) & (df["days_to_death"] > df["censor_days"])]
    print(f"=== dod > censor_days: n={len(after)} ===")
    if len(after):
        cols = [
            "subject_id", "intime", "dod", "last_dischtime",
            "censor_days", "days_to_death", "ever_in_hosp_death",
            "hospital_expire_flag",
        ]
        print(after[cols].head(20).to_string(index=False))
    print()

    # 3. hospital_expire_flag = 1 with no deathtime (index admission)
    e1d0 = df[(df["hospital_expire_flag"] == 1) & df["deathtime"].isna()]
    print(f"=== hospital_expire_flag=1 with deathtime null: n={len(e1d0)} ===")
    if len(e1d0):
        cols = ["subject_id", "intime", "outtime", "dod", "hospital_expire_flag", "deathtime"]
        print(e1d0[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
