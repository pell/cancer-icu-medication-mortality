"""Diagnose why some stays have zero eMAR events in first 24h.

Hypothesis: pre-eMAR (anchor years before ~2016) admissions did not generate
eMAR rows, so they look empty even though they had medications. We cross-tab
zero-event share with anchor_year_group and ICU LOS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.width", 220)

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    data = np.load(config.DATA_PROCESSED / "med_hourly.npz", allow_pickle=True)
    mask = data["mask"]
    stay_ids = data["stay_ids"]

    df = pd.DataFrame({
        "stay_id": stay_ids.astype("int64"),
        "events_24h": mask[:, :24].sum(axis=1),
        "events_total": mask.sum(axis=1),
    })
    df = df.merge(cohort[["stay_id", "anchor_year_group", "los", "in_hosp_death"]],
                  on="stay_id", how="left")

    print("=== Zero-event share by anchor_year_group ===")
    out = df.groupby("anchor_year_group", observed=True).agg(
        n=("stay_id", "size"),
        zero_in_24h=("events_24h", lambda s: float((s == 0).mean())),
        zero_in_stay=("events_total", lambda s: float((s == 0).mean())),
        median_events_24h=("events_24h", "median"),
        median_events_total=("events_total", "median"),
    ).round(3)
    print(out)
    print()

    print("=== Zero-event-in-24h: LOS distribution ===")
    z = df[df["events_24h"] == 0]
    print(z[["los", "events_total"]].describe().round(2))
    print()
    nz = df[df["events_24h"] > 0]
    print("=== Non-zero-event-in-24h: LOS distribution ===")
    print(nz[["los", "events_total"]].describe().round(2))
    print()

    print("=== Zero-events-entire-stay vs anchor_year_group ===")
    zall = df[df["events_total"] == 0]
    print(f"  total stays with zero events any hour in 14 days: {len(zall)}")
    print(zall.groupby("anchor_year_group", observed=True).size().to_string())


if __name__ == "__main__":
    main()
