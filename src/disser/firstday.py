"""Extract first-24h vitals and labs for the cancer ICU cohort.

Pipeline:
    1. Build a per-stay window table: (stay_id, hadm_id, intime, intime_plus_24h).
    2. Stream chartevents and labevents in chunks, filtering inline to the cohort
       stays and the 24-hour window, keeping only the itemids needed for SOFA
       and APACHE II.
    3. Save compact long-form parquet tables: one for chartevents-derived vitals,
       one for labevents-derived labs.
    4. Aggregate to per-stay min, max, mean, count for downstream score code.

Run:
    python -m disser.firstday

Outputs:
    data/processed/firstday_vitals_long.parquet
    data/processed/firstday_labs_long.parquet
    data/processed/firstday_vitals_wide.parquet
    data/processed/firstday_labs_wide.parquet
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Itemid catalogues. Names are the short forms used in the wide tables.
# Itemids drawn from d_items / d_labitems and the MIMIC-Code SOFA reference SQL.
# -----------------------------------------------------------------------------

CHART_ITEMS: dict[int, str] = {
    # Vitals
    220045: "heart_rate",
    220210: "resp_rate",            # Respiratory rate
    224690: "resp_rate",            # Respiratory rate (total)
    220277: "spo2",
    223761: "temp_f",
    223762: "temp_c",
    # Blood pressure (mean)
    220052: "map",                  # Arterial BP mean
    220181: "map",                  # Non-invasive BP mean
    225312: "map",                  # ART BP mean
    # Blood pressure (systolic) - useful for fallback if MAP missing
    220050: "sbp",                  # Arterial BP systolic
    220179: "sbp",                  # Non-invasive BP systolic
    # FiO2 and ventilator settings
    223835: "fio2",
    223849: "vent_mode",            # Ventilator Mode (text)
    229314: "vent_mode",            # Ventilator Mode (Hamilton)
    # GCS components (numeric values; text labels are decoded by valuenum
    # holding the GCS sub-score per MIMIC-Code convention)
    220739: "gcs_eye",
    223900: "gcs_verbal",
    223901: "gcs_motor",
    # Urine output is in outputevents, not chartevents; we omit for SOFA renal
    # and rely on creatinine, which is the standard fallback.
}

LAB_ITEMS: dict[int, str] = {
    50912: "creatinine",
    50885: "bilirubin_total",
    51265: "platelets",
    51301: "wbc",
    51300: "wbc",                   # alternative WBC item
    50821: "pao2",                  # PO2 (arterial blood gas)
    50820: "ph",
    50882: "bicarbonate",
    51221: "hematocrit",
    51222: "hemoglobin",
    50824: "sodium",                # Whole blood sodium
    50983: "sodium",                # Chemistry sodium
    50822: "potassium",             # Whole blood potassium
    50971: "potassium",             # Chemistry potassium
    50931: "glucose",               # Serum glucose
    50809: "glucose",               # Whole blood glucose
}

CHART_ITEMIDS = sorted(CHART_ITEMS.keys())
LAB_ITEMIDS = sorted(LAB_ITEMS.keys())

CHART_DTYPES: dict[str, str] = {
    "subject_id": "int64",
    "hadm_id": "Int64",
    "stay_id": "Int64",
    "itemid": "int64",
    "value": "object",
    "valuenum": "float64",
    "valueuom": "object",
}
LAB_DTYPES: dict[str, str] = {
    "subject_id": "int64",
    "hadm_id": "Int64",
    "itemid": "int64",
    "value": "object",
    "valuenum": "float64",
    "valueuom": "object",
}


# -----------------------------------------------------------------------------
# Chunked streaming filter
# -----------------------------------------------------------------------------

def _filter_chartevents(window: pd.DataFrame, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Stream chartevents.csv.gz, keep rows in cohort first 24 h with needed items."""
    stays = set(window["stay_id"].astype("int64"))
    items = set(CHART_ITEMIDS)
    intime_lookup = window.set_index("stay_id")[["intime", "intime_plus_24h"]]
    log.info("filtering chartevents: %d cohort stays, %d itemids of interest", len(stays), len(items))
    keep_chunks: list[pd.DataFrame] = []
    t0 = time.perf_counter()
    n_read = 0
    n_kept = 0
    reader = pd.read_csv(
        config.icu_path("chartevents"),
        compression="gzip",
        usecols=list(CHART_DTYPES.keys()) + ["charttime"],
        dtype=CHART_DTYPES,
        parse_dates=["charttime"],
        chunksize=chunksize,
    )
    for i, chunk in enumerate(reader):
        n_read += len(chunk)
        # Item filter first; cheap and shrinks ~99% of rows.
        chunk = chunk[chunk["itemid"].isin(items)]
        if chunk.empty:
            continue
        # Stay filter; reduces further to the cohort.
        chunk = chunk[chunk["stay_id"].isin(stays)]
        if chunk.empty:
            continue
        # Time-window filter via merge with the per-stay window.
        chunk = chunk.merge(intime_lookup, on="stay_id", how="left", validate="many_to_one")
        in_window = (chunk["charttime"] >= chunk["intime"]) & (chunk["charttime"] < chunk["intime_plus_24h"])
        chunk = chunk[in_window]
        if chunk.empty:
            continue
        chunk = chunk.drop(columns=["intime", "intime_plus_24h"])
        keep_chunks.append(chunk)
        n_kept += len(chunk)
        if (i + 1) % 5 == 0:
            log.info("  chunk %d: read=%d kept=%d (%.1f s)", i + 1, n_read, n_kept,
                     time.perf_counter() - t0)
    out = pd.concat(keep_chunks, ignore_index=True) if keep_chunks else pd.DataFrame()
    log.info("chartevents filter done: read %d rows, kept %d (%.1f s)",
             n_read, n_kept, time.perf_counter() - t0)
    return out


def _filter_labevents(window: pd.DataFrame, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Stream labevents.csv.gz, keep rows in cohort first 24 h with needed items.

    Note: labevents has hadm_id but not stay_id; we use the first-24h window
    derived from icustays (intime, intime + 24h) and the cohort hadm_id set.
    """
    hadms = set(window["hadm_id"].astype("Int64").dropna().astype("int64"))
    items = set(LAB_ITEMIDS)
    hadm_lookup = window.set_index("hadm_id")[["intime", "intime_plus_24h"]]
    log.info("filtering labevents: %d cohort admissions, %d itemids of interest", len(hadms), len(items))
    keep_chunks: list[pd.DataFrame] = []
    t0 = time.perf_counter()
    n_read = 0
    n_kept = 0
    reader = pd.read_csv(
        config.hosp_path("labevents"),
        compression="gzip",
        usecols=list(LAB_DTYPES.keys()) + ["charttime"],
        dtype=LAB_DTYPES,
        parse_dates=["charttime"],
        chunksize=chunksize,
    )
    for i, chunk in enumerate(reader):
        n_read += len(chunk)
        chunk = chunk[chunk["itemid"].isin(items)]
        if chunk.empty:
            continue
        chunk = chunk[chunk["hadm_id"].isin(hadms)]
        if chunk.empty:
            continue
        chunk = chunk.merge(hadm_lookup, on="hadm_id", how="left", validate="many_to_one")
        in_window = (chunk["charttime"] >= chunk["intime"]) & (chunk["charttime"] < chunk["intime_plus_24h"])
        chunk = chunk[in_window]
        if chunk.empty:
            continue
        chunk = chunk.drop(columns=["intime", "intime_plus_24h"])
        keep_chunks.append(chunk)
        n_kept += len(chunk)
        if (i + 1) % 5 == 0:
            log.info("  chunk %d: read=%d kept=%d (%.1f s)", i + 1, n_read, n_kept,
                     time.perf_counter() - t0)
    out = pd.concat(keep_chunks, ignore_index=True) if keep_chunks else pd.DataFrame()
    log.info("labevents filter done: read %d rows, kept %d (%.1f s)",
             n_read, n_kept, time.perf_counter() - t0)
    return out


# -----------------------------------------------------------------------------
# Aggregation to wide per-stay
# -----------------------------------------------------------------------------

def _temp_celsius(df: pd.DataFrame) -> pd.DataFrame:
    """Combine temp_f and temp_c into a single temp_c (Celsius) column.

    Some patients have temperature recorded in Fahrenheit, others in Celsius.
    We convert F to C and merge into a single 'temp_c' variable.
    """
    df = df.copy()
    is_f = df["variable"] == "temp_f"
    df.loc[is_f, "valuenum"] = (df.loc[is_f, "valuenum"] - 32.0) * 5.0 / 9.0
    df.loc[is_f, "variable"] = "temp_c"
    return df


def aggregate_chart_wide(chart: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the long chartevents extract to one row per stay_id.

    Computes worst (most abnormal) and standard summary stats per variable.
    For SOFA/APACHE II we usually want the worst value; the worst direction
    differs per variable, which is encoded explicitly here.
    """
    if chart.empty:
        return pd.DataFrame()

    chart = chart.copy()
    chart["variable"] = chart["itemid"].map(CHART_ITEMS)
    chart = chart.dropna(subset=["variable"])
    chart = _temp_celsius(chart)

    # GCS: collapse the three components into a numeric total when all three
    # are present at the same time. For now we compute the worst (lowest) total.
    gcs_pivot = (
        chart[chart["variable"].isin(["gcs_eye", "gcs_verbal", "gcs_motor"])]
        .pivot_table(
            index=["stay_id", "charttime"],
            columns="variable",
            values="valuenum",
            aggfunc="last",
        )
        .reset_index()
    )
    if not gcs_pivot.empty and {"gcs_eye", "gcs_verbal", "gcs_motor"}.issubset(gcs_pivot.columns):
        gcs_pivot["gcs"] = gcs_pivot[["gcs_eye", "gcs_verbal", "gcs_motor"]].sum(axis=1, skipna=False)
        gcs_summary = (
            gcs_pivot.dropna(subset=["gcs"])
            .groupby("stay_id")["gcs"]
            .agg(["min", "max", "mean", "count"])
            .rename(columns=lambda c: f"gcs_{c}")
        )
    else:
        gcs_summary = pd.DataFrame()

    # Numeric variables (everything except text-only vent_mode and the GCS subs).
    numeric_vars = {
        "heart_rate": True, "resp_rate": True, "spo2": True, "temp_c": True,
        "map": True, "sbp": True, "fio2": True,
    }
    numeric_long = chart[chart["variable"].isin(numeric_vars)]
    # Some FiO2 entries are recorded as percentages (40, 60, 100), others as
    # fractions (0.4, 0.6, 1.0). Normalise to fractions.
    is_fio2 = numeric_long["variable"] == "fio2"
    fio2_vals = numeric_long.loc[is_fio2, "valuenum"]
    numeric_long = numeric_long.copy()
    numeric_long.loc[is_fio2, "valuenum"] = np.where(
        fio2_vals > 1.0, fio2_vals / 100.0, fio2_vals
    )
    # Drop physically impossible values per variable to limit outlier influence.
    bounds = {
        "heart_rate": (20, 250),
        "resp_rate": (0, 80),
        "spo2": (40, 100),
        "temp_c": (25, 45),
        "map": (10, 250),
        "sbp": (30, 300),
        "fio2": (0.21, 1.0),
    }
    parts: list[pd.DataFrame] = []
    for var, (lo, hi) in bounds.items():
        sub = numeric_long[numeric_long["variable"] == var]
        sub = sub[sub["valuenum"].between(lo, hi)]
        if sub.empty:
            continue
        agg = (
            sub.groupby("stay_id")["valuenum"]
            .agg(["min", "max", "mean", "count"])
            .rename(columns={c: f"{var}_{c}" for c in ["min", "max", "mean", "count"]})
        )
        parts.append(agg)
    summary = pd.concat([*parts, gcs_summary], axis=1) if parts or not gcs_summary.empty else pd.DataFrame()

    # On-ventilator flag: any FiO2 > 0.21 OR any explicit ventilator-mode entry.
    has_fio2 = numeric_long.loc[
        (numeric_long["variable"] == "fio2") & (numeric_long["valuenum"] > 0.21), "stay_id"
    ].unique()
    has_vent_mode = chart.loc[chart["variable"] == "vent_mode", "stay_id"].unique()
    on_vent = pd.Series(
        False, index=summary.index if not summary.empty else pd.Index([], name="stay_id"),
        name="on_vent",
    )
    on_vent.loc[on_vent.index.isin(has_fio2) | on_vent.index.isin(has_vent_mode)] = True
    summary["on_vent"] = on_vent

    return summary.reset_index()


def aggregate_labs_wide(labs: pd.DataFrame, window: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the long labevents extract to one row per stay_id.

    Labs are recorded against hadm_id; we map back to stay_id via the cohort
    window (one stay per hadm_id in the cohort, since we kept the index ICU
    stay only).
    """
    if labs.empty:
        return pd.DataFrame()

    labs = labs.copy()
    labs["variable"] = labs["itemid"].map(LAB_ITEMS)
    labs = labs.dropna(subset=["variable"])

    # hadm_id -> stay_id mapping for cohort
    hadm_to_stay = window.dropna(subset=["hadm_id"]).set_index("hadm_id")["stay_id"]
    labs["stay_id"] = labs["hadm_id"].map(hadm_to_stay)
    labs = labs.dropna(subset=["stay_id"])
    labs["stay_id"] = labs["stay_id"].astype("int64")

    # Outlier bounds per lab to limit data-entry noise.
    bounds = {
        "creatinine": (0.1, 30),
        "bilirubin_total": (0.05, 80),
        "platelets": (1, 2000),
        "wbc": (0.01, 500),
        "pao2": (10, 700),
        "ph": (6.5, 8.0),
        "bicarbonate": (1, 60),
        "hematocrit": (5, 70),
        "hemoglobin": (1, 25),
        "sodium": (90, 200),
        "potassium": (1, 12),
        "glucose": (10, 2000),
    }
    parts: list[pd.DataFrame] = []
    for var, (lo, hi) in bounds.items():
        sub = labs[labs["variable"] == var]
        sub = sub[sub["valuenum"].between(lo, hi)]
        if sub.empty:
            continue
        agg = (
            sub.groupby("stay_id")["valuenum"]
            .agg(["min", "max", "mean", "count"])
            .rename(columns={c: f"{var}_{c}" for c in ["min", "max", "mean", "count"]})
        )
        parts.append(agg)
    summary = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    return summary.reset_index() if not summary.empty else summary


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "firstday.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    window = cohort[["subject_id", "hadm_id", "stay_id", "intime"]].copy()
    window["intime_plus_24h"] = window["intime"] + pd.Timedelta(hours=24)
    window["hadm_id"] = window["hadm_id"].astype("Int64")
    window["stay_id"] = window["stay_id"].astype("int64")
    log.info("cohort: %d stays, time-window 24 h after intime", len(window))

    chart_long_path = config.DATA_PROCESSED / "firstday_vitals_long.parquet"
    chart_wide_path = config.DATA_PROCESSED / "firstday_vitals_wide.parquet"
    labs_long_path = config.DATA_PROCESSED / "firstday_labs_long.parquet"
    labs_wide_path = config.DATA_PROCESSED / "firstday_labs_wide.parquet"

    if not chart_long_path.exists():
        chart = _filter_chartevents(window)
        chart.to_parquet(chart_long_path, index=False)
        log.info("wrote %s (%d rows)", chart_long_path, len(chart))
    else:
        chart = pd.read_parquet(chart_long_path)
        log.info("loaded cached %s (%d rows)", chart_long_path, len(chart))

    chart_wide = aggregate_chart_wide(chart)
    chart_wide.to_parquet(chart_wide_path, index=False)
    log.info("wrote %s (%d stays, %d cols)", chart_wide_path, len(chart_wide), chart_wide.shape[1])

    if not labs_long_path.exists():
        labs = _filter_labevents(window)
        labs.to_parquet(labs_long_path, index=False)
        log.info("wrote %s (%d rows)", labs_long_path, len(labs))
    else:
        labs = pd.read_parquet(labs_long_path)
        log.info("loaded cached %s (%d rows)", labs_long_path, len(labs))

    labs_wide = aggregate_labs_wide(labs, window)
    labs_wide.to_parquet(labs_wide_path, index=False)
    log.info("wrote %s (%d stays, %d cols)", labs_wide_path, len(labs_wide), labs_wide.shape[1])

    log.info("first-day extraction complete")


if __name__ == "__main__":
    main()
