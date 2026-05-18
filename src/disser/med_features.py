"""Hourly medication feature aggregation per stay.

Inputs:
    data/processed/medication_events_classified.parquet
    data/processed/cohort.parquet
    data/processed/firstday_nee_wide.parquet (optional NEE column for h0-23)

For each stay we produce a (T, F) tensor where T is hour (0..MAX_HOURS-1) since
intime and F is a feature vector with:
    - n_active_drugs (distinct drugs administered in this hour)
    - n_new_drugs (distinct drugs not seen earlier in the stay)
    - n_total_events (count of administration rows in this hour)
    - <class>_count for each drug class
    - on_<class> binary flag (any class event in this hour or in the past 6 hours)
    - hours_since_last_event
    - hours_since_last_new_class

Plus a dense missingness mask `M` of shape (T, F) where M[t, f] = 1 if the
feature was observed (i.e. any event in the hour for the relevant column).

Outputs:
    data/processed/med_hourly.parquet  (long format: stay_id x hour x feature)
    data/processed/med_hourly.npz      (3D arrays for fast PyTorch loading)
    data/processed/med_event_sequence.parquet  (per-stay marked event list for Hawkes)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from disser import config
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)


# Sequence length cap. The 168-hour primary length lives in config.GRUD_MAX_HOURS;
# we extract up to 336 here so the longer-sequence sensitivity model can use the
# same parquet without a re-extraction.
MAX_HOURS = 336

# Look-back for "exposed in the past N hours" flags
LOOKBACK_HOURS = 6


def _compute_per_hour_per_stay(
    events: pd.DataFrame, stay_ids: np.ndarray, max_hours: int = MAX_HOURS,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (X, mask, feature_names).

    X has shape (n_stays, max_hours, n_features). All features are float32.
    mask is an int8 array of the same shape with 1 where the hour had any event.
    """
    classes = _class_names()
    n_stays = len(stay_ids)
    n_features = 3 + len(classes) + len(classes) + 2
    # Layout:
    #   0 n_active_drugs
    #   1 n_new_drugs
    #   2 n_total_events
    #   3..3+C  count per class
    #   3+C..3+2C  on_<class> binary flag (looking back LOOKBACK_HOURS)
    #   3+2C  hours_since_last_event
    #   3+2C+1 hours_since_last_new_class

    feature_names: list[str] = (
        ["n_active_drugs", "n_new_drugs", "n_total_events"]
        + [f"count_{c}" for c in classes]
        + [f"on_{c}" for c in classes]
        + ["hours_since_last_event", "hours_since_last_new_class"]
    )

    X = np.zeros((n_stays, max_hours, n_features), dtype=np.float32)
    mask = np.zeros((n_stays, max_hours), dtype=np.int8)
    stay_idx = {int(s): i for i, s in enumerate(stay_ids)}

    # Pre-bucket events by stay and hour. For each stay, walk through events in
    # time order and fill the per-hour arrays.
    e = events.copy()
    e["hour"] = np.floor(e["hours_from_intime"]).astype(np.int32)
    e = e[(e["hour"] >= 0) & (e["hour"] < max_hours)]
    e = e.sort_values(["stay_id", "hour"], kind="stable")

    cls_to_col = {c: 3 + j for j, c in enumerate(classes)}
    on_cls_to_col = {c: 3 + len(classes) + j for j, c in enumerate(classes)}
    hsl_event_col = 3 + 2 * len(classes)
    hsl_new_class_col = hsl_event_col + 1

    # Group iteration uses dict-of-lists for speed
    for stay, sub in e.groupby("stay_id", sort=False):
        i = stay_idx.get(int(stay))
        if i is None:
            continue
        seen_drugs: set[str] = set()
        seen_classes: set[str] = set()
        last_event_hour: int = -10**6
        last_new_class_hour: int = -10**6

        # Hour-aggregated buckets for this stay
        hours = sub["hour"].to_numpy()
        drugs = sub["medication_norm"].astype(str).to_numpy()
        cls = sub["drug_class"].astype(str).to_numpy()

        for h in range(int(hours.min()), int(hours.max()) + 1):
            mask_h = hours == h
            if not np.any(mask_h):
                continue
            row_drugs = drugs[mask_h]
            row_cls = cls[mask_h]

            unique_in_h = set(row_drugs)
            new_in_h = unique_in_h - seen_drugs
            X[i, h, 0] = len(unique_in_h)
            X[i, h, 1] = len(new_in_h)
            X[i, h, 2] = len(row_drugs)
            seen_drugs.update(unique_in_h)

            for c in row_cls:
                X[i, h, cls_to_col[c]] += 1.0

            # New-class detection: classes seen this hour minus any seen earlier
            new_classes_h = set(row_cls) - seen_classes
            if new_classes_h:
                last_new_class_hour = h
                seen_classes.update(new_classes_h)
            last_event_hour = h
            mask[i, h] = 1

        # Pass 2: fill in look-back on_<class> flags and time-since features.
        for c in classes:
            counts = X[i, :, cls_to_col[c]]
            cs = np.cumsum(counts)
            # Number of events in hours (h - LOOKBACK_HOURS, h]
            past = np.empty_like(cs)
            past[:LOOKBACK_HOURS] = cs[:LOOKBACK_HOURS]
            past[LOOKBACK_HOURS:] = cs[LOOKBACK_HOURS:] - cs[:-LOOKBACK_HOURS]
            X[i, :, on_cls_to_col[c]] = (past > 0).astype(np.float32)

        # Time since last event / new class. We carry forward the latest seen.
        last_seen_event = -1
        last_seen_new_class = -1
        for h in range(max_hours):
            if mask[i, h] == 1:
                last_seen_event = h
            X[i, h, hsl_event_col] = float("inf") if last_seen_event < 0 else h - last_seen_event
        # New-class time-since uses pass 1's last_new_class_hour rolled forward.
        last_seen_new_class = -1
        new_class_count = X[i, :, 1] > 0
        for h in range(max_hours):
            if new_class_count[h]:
                last_seen_new_class = h
            X[i, h, hsl_new_class_col] = (
                float("inf") if last_seen_new_class < 0 else h - last_seen_new_class
            )

    # Replace inf with a sentinel large value so torch float can round-trip.
    X = np.where(np.isinf(X), float(max_hours), X).astype(np.float32)
    return X, mask, feature_names


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "med_features.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    events = pd.read_parquet(config.DATA_PROCESSED / "medication_events_classified.parquet")
    stay_ids = cohort["stay_id"].astype("int64").to_numpy()
    log.info("inputs: cohort=%d, events=%d", len(cohort), len(events))

    X, mask, feature_names = _compute_per_hour_per_stay(events, stay_ids)
    log.info("X shape %s, mask shape %s, %d features",
             X.shape, mask.shape, len(feature_names))

    out_npz = config.DATA_PROCESSED / "med_hourly.npz"
    np.savez_compressed(out_npz, X=X, mask=mask, stay_ids=stay_ids,
                        feature_names=np.array(feature_names))
    log.info("wrote %s (%.1f MB)", out_npz, out_npz.stat().st_size / 1e6)

    # Marked event sequence for Hawkes process: keep only positive-administration
    # events (drop "Stopped" entries, which are end-markers, not events to model).
    seq = events.copy()
    positive = seq["event_txt"].astype(str).str.contains(
        "Administered|Started|Restarted|Applied", regex=True
    )
    seq = seq[positive][["subject_id", "stay_id", "hours_from_intime",
                          "medication_norm", "drug_class"]]
    seq = seq.sort_values(["stay_id", "hours_from_intime"]).reset_index(drop=True)
    seq_path = config.DATA_PROCESSED / "med_event_sequence.parquet"
    seq.to_parquet(seq_path, index=False)
    log.info("wrote %s (%d rows)", seq_path, len(seq))

    # Sanity checks
    log.info("stay-level event count: median=%.0f, p95=%.0f, max=%d",
             float(np.median(mask.sum(axis=1))),
             float(np.percentile(mask.sum(axis=1), 95)),
             int(mask.sum(axis=1).max()))


if __name__ == "__main__":
    main()
