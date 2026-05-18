"""Inspect SOFA and APACHE II distributions and their relationship to outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.max_rows", 60)
    pd.set_option("display.width", 220)

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    sofa = pd.read_parquet(config.DATA_PROCESSED / "sofa_first24h.parquet")
    apache = pd.read_parquet(config.DATA_PROCESSED / "apache_ii_first24h.parquet")
    nee = pd.read_parquet(config.DATA_PROCESSED / "firstday_nee_wide.parquet")

    df = cohort.merge(sofa, on="stay_id", how="left").merge(
        apache, on="stay_id", how="left"
    ).merge(nee, on="stay_id", how="left")

    print(f"=== overall ===  n={len(df)}")
    print(df[["sofa_total", "apache_aps", "apache_ii", "nee_max", "vasopressor_minutes"]].describe().round(2))
    print()

    print("=== SOFA total by cancer stratum ===")
    print(df.groupby("cancer_stratum", observed=True)["sofa_total"]
          .agg(["count", "median", "mean", "std", "max"]).round(2))
    print()

    print("=== APACHE II by cancer stratum ===")
    print(df.groupby("cancer_stratum", observed=True)["apache_ii"]
          .agg(["count", "median", "mean", "std", "max"]).round(2))
    print()

    print("=== SOFA decile vs in-hospital mortality and 1y event rate ===")
    df = df.copy()
    df["sofa_decile"] = pd.qcut(df["sofa_total"].astype("float"),
                                 q=10, duplicates="drop", labels=False)
    by_dec = df.groupby("sofa_decile", observed=True).agg(
        n=("subject_id", "size"),
        sofa_min=("sofa_total", lambda s: int(s.min())),
        sofa_max=("sofa_total", lambda s: int(s.max())),
        in_hosp=("in_hosp_death", "mean"),
        mort_30d=("mortality_30d", lambda s: float(s.astype("Float32").mean())),
        mort_1y=("event_indicator_1y", "mean"),
    ).round(3)
    print(by_dec)
    print()

    print("=== APACHE II decile vs mortality ===")
    df["apache_decile"] = pd.qcut(df["apache_ii"].astype("float"),
                                   q=10, duplicates="drop", labels=False)
    by_dec = df.groupby("apache_decile", observed=True).agg(
        n=("subject_id", "size"),
        apache_min=("apache_ii", lambda s: int(s.min())),
        apache_max=("apache_ii", lambda s: int(s.max())),
        in_hosp=("in_hosp_death", "mean"),
        mort_30d=("mortality_30d", lambda s: float(s.astype("Float32").mean())),
        mort_1y=("event_indicator_1y", "mean"),
    ).round(3)
    print(by_dec)
    print()

    # Vasopressor exposure rates
    on_vaso = (df["nee_max"].fillna(0) > 0).mean()
    print(f"=== vasopressor exposure first 24h: {100*on_vaso:.1f}% of cohort ===")
    for drug in ["norepinephrine", "epinephrine", "dopamine",
                 "phenylephrine", "vasopressin"]:
        col = f"on_{drug}"
        if col in df.columns:
            print(f"  {drug:18s}: {100 * df[col].fillna(False).mean():5.1f}%")


if __name__ == "__main__":
    main()
