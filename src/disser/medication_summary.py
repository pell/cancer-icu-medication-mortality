"""First-24h medication summary features per stay.

Aggregates `medication_events_classified.parquet` to one row per stay with:
  - n_distinct_drugs_24h
  - n_total_events_24h
  - n_distinct_drugs_72h
  - n_total_events_72h
  - on_<class>_24h binary flags (any administration of class in first 24 h)
  - count_<class>_24h totals
  - polypharmacy_24h flag (>=5 distinct drugs in first 24 h)

These are the static-summary features used by the medication-enhanced Cox /
logistic baselines. Time-dependent and deep-learning models use the full
hourly tensor in `med_hourly.npz`.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from disser import config
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)


SUMMARY_HOURS: tuple[int, ...] = (24, 72)
POLYPHARMACY_THRESHOLD = 5


def compute_summary(events: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Return one row per stay_id with the summary features."""
    classes = _class_names()
    out = pd.DataFrame({"stay_id": cohort["stay_id"].astype("int64").to_numpy()})
    out = out.set_index("stay_id")

    for window_h in SUMMARY_HOURS:
        sub = events[events["hours_from_intime"].between(0, window_h, inclusive="left")]
        if sub.empty:
            continue
        n_distinct = (
            sub.groupby("stay_id")["medication_norm"].nunique()
            .rename(f"n_distinct_drugs_{window_h}h")
        )
        n_total = (
            sub.groupby("stay_id").size().rename(f"n_total_events_{window_h}h")
        )
        out = out.join([n_distinct, n_total], how="left")

        # Per-class binary on flags and counts
        cls_counts = (
            sub.groupby(["stay_id", "drug_class"], observed=True)
            .size().unstack(fill_value=0)
            .reindex(columns=classes, fill_value=0)
        )
        cls_counts.columns = [f"count_{c}_{window_h}h" for c in cls_counts.columns]
        out = out.join(cls_counts, how="left")

        on_flags = (
            sub.groupby(["stay_id", "drug_class"], observed=True)
            .size().unstack(fill_value=0)
            .reindex(columns=classes, fill_value=0) > 0
        )
        on_flags.columns = [f"on_{c}_{window_h}h" for c in on_flags.columns]
        out = out.join(on_flags.astype("int8"), how="left")

    # Fill NaN counts/flags with zero (these stays simply had no events).
    out = out.fillna(0)
    for c in out.columns:
        if c.startswith("on_"):
            out[c] = out[c].astype("int8")

    # Polypharmacy flag at 24 h
    poly_col = "polypharmacy_24h"
    out[poly_col] = (out["n_distinct_drugs_24h"] >= POLYPHARMACY_THRESHOLD).astype("int8")

    return out.reset_index()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "medication_summary.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    events = pd.read_parquet(config.DATA_PROCESSED / "medication_events_classified.parquet")
    log.info("inputs: cohort=%d, events=%d", len(cohort), len(events))

    out = compute_summary(events, cohort)
    path = config.DATA_PROCESSED / "medication_summary.parquet"
    out.to_parquet(path, index=False)
    log.info("wrote %s (%d rows, %d cols)", path, len(out), out.shape[1])

    # Quick sanity: distribution of distinct drugs at 24h, by anchor band.
    summary = cohort[["stay_id", "anchor_year_group"]].merge(
        out[["stay_id", "n_distinct_drugs_24h", "polypharmacy_24h"]],
        on="stay_id", how="left",
    )
    by_band = summary.groupby("anchor_year_group", observed=True).agg(
        n=("stay_id", "size"),
        median_distinct=("n_distinct_drugs_24h", "median"),
        mean_distinct=("n_distinct_drugs_24h", "mean"),
        polypharmacy_rate=("polypharmacy_24h", "mean"),
    ).round(3)
    log.info("first-24h drug distinct count by anchor band:\n%s", by_band)


if __name__ == "__main__":
    main()
