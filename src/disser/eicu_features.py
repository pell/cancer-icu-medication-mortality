"""Build first-day features and the marked medication-event sequence for the
eICU cancer ICU cohort, in the same format as the MIMIC pipeline.

Outputs:
    data/processed/eicu_static.parquet         per-stay static features
    data/processed/eicu_medication_events.parquet  long medication-event table
    data/processed/eicu_med_sequence.parquet   per-stay marked event sequences
    data/processed/eicu_medication_summary.parquet  first-24h summary features
"""
from __future__ import annotations

import logging
import time
from typing import Iterable

import numpy as np
import pandas as pd

from disser import config
from disser.drug_class import DrugClassifier, class_names

log = logging.getLogger(__name__)


WINDOW_MIN = 1440  # first 24 h in minutes
MAX_HOURS = 336    # cap event window at 14 d for the marked sequence


def load_cohort() -> pd.DataFrame:
    return pd.read_parquet(config.DATA_PROCESSED / "eicu_cohort.parquet")


# -----------------------------------------------------------------------------
# Static features (APACHE IV from apachePatientResult, plus demographics)
# -----------------------------------------------------------------------------

def build_static(cohort: pd.DataFrame) -> pd.DataFrame:
    apa = pd.read_csv(
        config.eicu_path("apachePatientResult"), compression="gzip",
        usecols=["patientunitstayid", "apachescore", "acutephysiologyscore",
                  "apacheversion"],
    )
    # Prefer APACHE IVa scores (the more recent standard), else IV
    apa["pref"] = apa["apacheversion"].map({"IVa": 0, "IV": 1}).fillna(2)
    apa = apa.sort_values(["patientunitstayid", "pref"]).drop_duplicates("patientunitstayid")
    apa = apa[["patientunitstayid", "apachescore", "acutephysiologyscore"]]

    static = cohort[[
        "patientunitstayid", "uniquepid", "patienthealthsystemstayid",
        "gender", "age_yrs", "ethnicity", "unittype", "admissionweight",
        "cancer_stratum", "metastatic",
        "in_hosp_death", "icu_death",
        "icu_los_days", "hospital_los_days",
    ]].copy()
    static = static.merge(apa, on="patientunitstayid", how="left")

    out_path = config.DATA_PROCESSED / "eicu_static.parquet"
    static.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d cols)", out_path, len(static), static.shape[1])
    return static


# -----------------------------------------------------------------------------
# Medication events filtered to cohort + first-24h window for summary,
# extended window for the marked event sequence.
# -----------------------------------------------------------------------------

MED_USECOLS = [
    "patientunitstayid", "drugorderoffset", "drugstartoffset",
    "drugname", "routeadmin", "frequency", "drugstopoffset",
    "drugordercancelled", "drugivadmixture",
]


def stream_medications(stays: set[int]) -> pd.DataFrame:
    log.info("filtering medication.csv for %d cohort stays", len(stays))
    keep_chunks: list[pd.DataFrame] = []
    n_read = 0
    n_kept = 0
    t0 = time.perf_counter()
    reader = pd.read_csv(
        config.eicu_path("medication"), compression="gzip",
        usecols=MED_USECOLS, chunksize=1_000_000,
    )
    for i, chunk in enumerate(reader):
        n_read += len(chunk)
        chunk = chunk[chunk["patientunitstayid"].isin(stays)]
        if chunk.empty:
            continue
        # drop cancelled orders
        chunk = chunk[chunk["drugordercancelled"].astype("string").fillna("No") == "No"]
        if chunk.empty:
            continue
        keep_chunks.append(chunk)
        n_kept += len(chunk)
        if (i + 1) % 5 == 0:
            log.info("  chunk %d: read=%d kept=%d (%.1f s)", i + 1, n_read, n_kept,
                     time.perf_counter() - t0)
    out = pd.concat(keep_chunks, ignore_index=True) if keep_chunks else pd.DataFrame()
    log.info("medication filter done: read %d, kept %d (%.1f s)",
             n_read, n_kept, time.perf_counter() - t0)
    return out


def classify_and_save(events: pd.DataFrame) -> pd.DataFrame:
    classifier = DrugClassifier.build()
    events = events.copy()
    events["medication_norm"] = (
        events["drugname"].astype("string").str.lower().str.strip()
    )
    events["drug_class"] = classifier.classify(events["medication_norm"])
    # Use drugstartoffset as the event timestamp; fall back to drugorderoffset
    offset = events["drugstartoffset"].fillna(events["drugorderoffset"])
    events["minutes_from_intime"] = offset.astype("float32")
    events["hours_from_intime"] = (offset / 60.0).astype("float32")
    out_path = config.DATA_PROCESSED / "eicu_medication_events.parquet"
    events.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows; %d 'other' class, %.1f%% of events)",
             out_path, len(events),
             int((events["drug_class"] == "other").sum()),
             100 * float((events["drug_class"] == "other").mean()))
    return events


def build_summary(events: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """First-24h medication summary features mirroring MIMIC's medication_summary."""
    classes = class_names()
    in_24h = events[events["minutes_from_intime"].between(0, WINDOW_MIN, inclusive="left")]
    in_72h = events[events["minutes_from_intime"].between(0, 3 * WINDOW_MIN, inclusive="left")]

    out = pd.DataFrame({"patientunitstayid": cohort["patientunitstayid"].to_numpy()})
    out = out.set_index("patientunitstayid")

    for window_label, sub in [("24h", in_24h), ("72h", in_72h)]:
        n_distinct = (
            sub.groupby("patientunitstayid")["medication_norm"].nunique()
            .rename(f"n_distinct_drugs_{window_label}")
        )
        n_total = (
            sub.groupby("patientunitstayid").size().rename(f"n_total_events_{window_label}")
        )
        out = out.join([n_distinct, n_total], how="left")

        cls_counts = (
            sub.groupby(["patientunitstayid", "drug_class"], observed=True)
            .size().unstack(fill_value=0)
            .reindex(columns=classes, fill_value=0)
        )
        cls_counts.columns = [f"count_{c}_{window_label}" for c in cls_counts.columns]
        out = out.join(cls_counts, how="left")

        on_flags = (
            sub.groupby(["patientunitstayid", "drug_class"], observed=True)
            .size().unstack(fill_value=0)
            .reindex(columns=classes, fill_value=0) > 0
        )
        on_flags.columns = [f"on_{c}_{window_label}" for c in on_flags.columns]
        out = out.join(on_flags.astype("int8"), how="left")

    out = out.fillna(0)
    out["polypharmacy_24h"] = (out["n_distinct_drugs_24h"] >= 5).astype("int8")
    out = out.reset_index()
    out_path = config.DATA_PROCESSED / "eicu_medication_summary.parquet"
    out.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d cols)", out_path, len(out), out.shape[1])
    return out


def build_marked_sequence(events: pd.DataFrame) -> pd.DataFrame:
    seq = events[events["minutes_from_intime"].between(0, MAX_HOURS * 60.0,
                                                         inclusive="left")].copy()
    seq = seq.rename(columns={"patientunitstayid": "stay_id"})
    seq = seq[["stay_id", "hours_from_intime", "medication_norm", "drug_class"]]
    seq = seq.sort_values(["stay_id", "hours_from_intime"]).reset_index(drop=True)
    out_path = config.DATA_PROCESSED / "eicu_med_sequence.parquet"
    seq.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows)", out_path, len(seq))
    return seq


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "eicu_features.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    cohort = load_cohort()
    log.info("loaded cohort: %d patients", len(cohort))

    static = build_static(cohort)

    stays = set(cohort["patientunitstayid"].astype("int64").to_numpy())
    events = stream_medications(stays)
    if events.empty:
        log.warning("no medication events found; aborting")
        return
    events = classify_and_save(events)
    summary = build_summary(events, cohort)
    seq = build_marked_sequence(events)


if __name__ == "__main__":
    main()
