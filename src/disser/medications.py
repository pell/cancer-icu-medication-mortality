"""Stream-filter eMAR (and pair with inputevents-derived continuous infusions)
to produce a long medication-administration table for the cohort.

Output:
    data/processed/medication_events.parquet

Columns:
    subject_id, hadm_id, stay_id, charttime, intime,
    hours_from_intime, medication_raw, medication_norm, event_txt, route,
    drug_class (assigned later by drug_class.py), source ('emar' or 'inputevents')

The extractor keeps administrations within `MAX_HOURS_FROM_INTIME` after intime
so the resulting parquet is small enough to hold in memory for the rest of the
medication pipeline.
"""
from __future__ import annotations

import logging
import time
from typing import Iterable

import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# We keep events within this many hours after ICU intime. The deep models cap
# sequences at 168 (7 d) or 336 (14 d) hours; we extract the longer window so
# both can be derived from the same source.
MAX_HOURS_FROM_INTIME: int = 336

# eMAR event_txt values that represent an actual administration of a drug.
# "Started" / "Restarted" mark the beginning of a continuous infusion;
# "Stopped"-style entries are kept so we can mark infusion end if needed.
POSITIVE_EVENT_TXT: frozenset[str] = frozenset({
    "Administered",
    "Administered Bolus from IV Drip",
    "Administered in Other Location",
    "Applied",
    "Applied in Other Location",
    "Delayed Administered",
    "Delayed Started",
    "Restarted",
    "Restarted in Other Location",
    "Started",
    "Started in Other Location",
    "Removed Existing / Applied New",
})
NEGATIVE_BUT_INFORMATIVE: frozenset[str] = frozenset({
    "Stopped",
    "Stopped As Directed",
    "Stopped in Other Location",
    "Stopped - Unscheduled",
})


EMAR_USECOLS = [
    "subject_id", "hadm_id", "emar_id", "emar_seq",
    "charttime", "medication", "event_txt", "scheduletime",
]
EMAR_DTYPES = {
    "subject_id": "int64",
    "hadm_id": "Int64",
    "emar_id": "string",
    "emar_seq": "Int64",
    "medication": "string",
    "event_txt": "string",
}


def _filter_emar(window: pd.DataFrame, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Stream emar.csv.gz, keep cohort × first-MAX_HOURS_FROM_INTIME positive events."""
    hadms = set(window["hadm_id"].astype("Int64").dropna().astype("int64"))
    keep_event_txt = POSITIVE_EVENT_TXT | NEGATIVE_BUT_INFORMATIVE
    win = window.set_index("hadm_id")[["intime", "intime_plus_window"]]
    log.info("filtering emar: %d cohort admissions, max hours from intime=%d",
             len(hadms), MAX_HOURS_FROM_INTIME)
    keep_chunks: list[pd.DataFrame] = []
    n_read = 0
    n_kept = 0
    t0 = time.perf_counter()
    reader = pd.read_csv(
        config.hosp_path("emar"),
        compression="gzip",
        usecols=EMAR_USECOLS,
        dtype=EMAR_DTYPES,
        parse_dates=["charttime", "scheduletime"],
        chunksize=chunksize,
    )
    for i, chunk in enumerate(reader):
        n_read += len(chunk)
        # Hadm filter shrinks first; cheap.
        chunk = chunk[chunk["hadm_id"].isin(hadms)]
        if chunk.empty:
            continue
        # Event-txt filter to administrations.
        chunk = chunk[chunk["event_txt"].isin(keep_event_txt)]
        if chunk.empty:
            continue
        # Window filter.
        chunk = chunk.merge(win, on="hadm_id", how="left", validate="many_to_one")
        in_window = (chunk["charttime"] >= chunk["intime"]) & (
            chunk["charttime"] < chunk["intime_plus_window"]
        )
        chunk = chunk[in_window]
        if chunk.empty:
            continue
        keep_chunks.append(chunk)
        n_kept += len(chunk)
        if (i + 1) % 5 == 0:
            log.info("  chunk %d: read=%d kept=%d (%.1f s)", i + 1, n_read, n_kept,
                     time.perf_counter() - t0)
    out = pd.concat(keep_chunks, ignore_index=True) if keep_chunks else pd.DataFrame()
    log.info("emar filter done: read %d rows, kept %d (%.1f s)",
             n_read, n_kept, time.perf_counter() - t0)
    return out


def _attach_stay(emar: pd.DataFrame, window: pd.DataFrame) -> pd.DataFrame:
    """Map hadm_id -> stay_id (one ICU stay per hadm_id in our cohort)."""
    h2s = window.dropna(subset=["hadm_id"]).set_index("hadm_id")["stay_id"]
    out = emar.copy()
    out["stay_id"] = out["hadm_id"].map(h2s).astype("Int64")
    return out


def _hours_offset(emar: pd.DataFrame, window: pd.DataFrame) -> pd.Series:
    intime = window.set_index("hadm_id")["intime"]
    intime_per_row = emar["hadm_id"].map(intime)
    return ((emar["charttime"] - intime_per_row).dt.total_seconds() / 3600.0).astype("float32")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "medications.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    window = cohort[["subject_id", "hadm_id", "stay_id", "intime"]].copy()
    window["intime_plus_window"] = window["intime"] + pd.Timedelta(hours=MAX_HOURS_FROM_INTIME)
    window["hadm_id"] = window["hadm_id"].astype("Int64")
    window["stay_id"] = window["stay_id"].astype("int64")
    log.info("cohort: %d stays; window=%d h from intime", len(window), MAX_HOURS_FROM_INTIME)

    emar = _filter_emar(window)
    if not emar.empty:
        emar = _attach_stay(emar, window)
        emar["hours_from_intime"] = _hours_offset(emar, window)
        emar["medication_norm"] = (
            emar["medication"].astype("string").str.strip().str.lower()
        )
        emar["source"] = "emar"
        # Compact dtypes
        emar["event_txt"] = emar["event_txt"].astype("category")
        emar["medication_norm"] = emar["medication_norm"].astype("category")

    out_path = config.DATA_PROCESSED / "medication_events.parquet"
    keep_cols = [
        "subject_id", "hadm_id", "stay_id", "charttime", "hours_from_intime",
        "medication", "medication_norm", "event_txt", "source",
        "emar_id",
    ]
    emar_out = emar[keep_cols] if not emar.empty else pd.DataFrame(columns=keep_cols)
    emar_out.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d unique drugs in this window)",
             out_path, len(emar_out),
             emar_out["medication_norm"].nunique() if not emar_out.empty else 0)


if __name__ == "__main__":
    main()
