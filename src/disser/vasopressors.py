"""Vasopressor exposure and norepinephrine-equivalent dose for the cohort.

Sources:
  - inputevents.csv.gz (icu module). Each row is an infusion bag with start
    and end times, rate, units, and patient weight at the time of charting.
  - The MIMIC-Code project's `vasoactive_agent` and `norepinephrine_equivalent_dose`
    concepts (`external/mimic-code/mimic-iv/concepts_postgres/medication/`) are
    the reference; this module is the Python port focused on cohort first-24h
    aggregates needed for SOFA cardiovascular and downstream medication features.

Conversion (Goradia et al. 2021, all to µg/kg/min):
    norepinephrine        × 1
    epinephrine           × 1
    dopamine              ÷ 100
    phenylephrine         ÷ 10
    vasopressin (U/min)   × 2.5  (assumes 80 kg reference; documented limitation)
    angiotensin_ii ng/kg/min ÷ 10

Outputs:
    data/processed/vasopressor_events.parquet  one row per infusion bag
    data/processed/firstday_nee_wide.parquet   per stay_id: nee_max, nee_avg,
                                                vasopressor_minutes, on_<drug>
"""
from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# Vasopressor itemids in MIMIC-IV `inputevents`. Source: d_items.
VASOPRESSOR_ITEMS: dict[int, str] = {
    221906: "norepinephrine",
    221289: "epinephrine",
    221662: "dopamine",
    221749: "phenylephrine",
    222315: "vasopressin",
    229617: "angiotensin_ii",  # in MIMIC-IV; sparse use
}


# Conversion to NEE in µg/kg/min. The function signature is
#   dose_nee_per_min = convert(drug, rate, rate_uom, weight_kg)
def _to_nee_ug_per_kg_min(drug: str, rate: float, rate_uom: str, weight: float) -> float:
    """Return NEE-equivalent in µg/kg/min for the given infusion rate, or NaN.

    Handles the common units used in MIMIC-IV inputevents:
        - mcg/kg/min: native for catecholamines
        - mcg/min: divide by weight to get µg/kg/min
        - units/hour and units/min: vasopressin
        - ng/kg/min: angiotensin II
    """
    if not np.isfinite(rate) or rate <= 0 or not isinstance(rate_uom, str):
        return float("nan")
    uom = rate_uom.lower().strip()
    w = weight if (np.isfinite(weight) and weight > 0) else 80.0  # reference weight if missing

    # Normalise to µg/kg/min for catecholamines.
    def cat(rate_kgmin: float) -> float:
        return rate_kgmin

    if drug in ("norepinephrine", "epinephrine"):
        if uom in ("mcg/kg/min", "mcg/kg/min."):
            return cat(rate)
        if uom in ("mcg/min",):
            return cat(rate / w)
        return float("nan")

    if drug == "dopamine":
        if uom in ("mcg/kg/min", "mcg/kg/min."):
            return rate / 100.0
        if uom in ("mcg/min",):
            return (rate / w) / 100.0
        return float("nan")

    if drug == "phenylephrine":
        if uom in ("mcg/kg/min", "mcg/kg/min."):
            return rate / 10.0
        if uom in ("mcg/min",):
            return (rate / w) / 10.0
        return float("nan")

    if drug == "vasopressin":
        # Native unit: U/hour (most common in MIMIC) or U/min.
        if uom in ("units/hour", "u/hour", "units/hr", "u/hr"):
            u_per_min = rate / 60.0
        elif uom in ("units/min", "u/min"):
            u_per_min = rate
        else:
            return float("nan")
        # Goradia: 1 U/min ≈ 2.5 µg/kg/min NE (80 kg reference baked in).
        return u_per_min * 2.5

    if drug == "angiotensin_ii":
        if uom in ("ng/kg/min",):
            return rate / 10.0 / 1000.0  # ng to µg, divided by Goradia factor
        if uom in ("ng/min",):
            return (rate / w) / 10.0 / 1000.0
        return float("nan")

    return float("nan")


# -----------------------------------------------------------------------------
# Loader
# -----------------------------------------------------------------------------

INPUTEVENTS_USECOLS = [
    "subject_id", "hadm_id", "stay_id",
    "starttime", "endtime", "itemid",
    "amount", "amountuom", "rate", "rateuom",
    "patientweight", "ordercategoryname",
    "statusdescription",
]


def load_vasopressor_events(window: pd.DataFrame) -> pd.DataFrame:
    """Stream inputevents.csv.gz, keep cohort × first-24h × vasopressors."""
    stays = set(window["stay_id"].astype("int64"))
    items = set(VASOPRESSOR_ITEMS.keys())
    win = window.set_index("stay_id")[["intime", "intime_plus_24h"]]

    log.info("filtering inputevents for vasopressors: %d stays, %d itemids",
             len(stays), len(items))
    keep_chunks: list[pd.DataFrame] = []
    n_read = 0
    n_kept = 0
    reader = pd.read_csv(
        config.icu_path("inputevents"),
        compression="gzip",
        usecols=INPUTEVENTS_USECOLS,
        parse_dates=["starttime", "endtime"],
        chunksize=2_000_000,
    )
    for chunk in reader:
        n_read += len(chunk)
        chunk = chunk[chunk["itemid"].isin(items)]
        if chunk.empty:
            continue
        chunk = chunk[chunk["stay_id"].isin(stays)]
        if chunk.empty:
            continue
        chunk = chunk.merge(win, on="stay_id", how="left", validate="many_to_one")
        # Keep any infusion that overlaps the first 24-h window.
        overlap = (chunk["starttime"] < chunk["intime_plus_24h"]) & (chunk["endtime"] > chunk["intime"])
        chunk = chunk[overlap]
        if chunk.empty:
            continue
        # Trim any infusion to the window for accurate minute-counting.
        chunk["window_start"] = np.maximum(chunk["starttime"], chunk["intime"])
        chunk["window_end"] = np.minimum(chunk["endtime"], chunk["intime_plus_24h"])
        chunk = chunk.drop(columns=["intime", "intime_plus_24h"])
        chunk["drug"] = chunk["itemid"].map(VASOPRESSOR_ITEMS)
        keep_chunks.append(chunk)
        n_kept += len(chunk)
    out = pd.concat(keep_chunks, ignore_index=True) if keep_chunks else pd.DataFrame()
    log.info("inputevents filter done: read %d rows, kept %d", n_read, n_kept)
    return out


# -----------------------------------------------------------------------------
# NEE computation per row + per-stay aggregation
# -----------------------------------------------------------------------------

def annotate_nee(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(nee=pd.Series(dtype="float64"),
                             minutes=pd.Series(dtype="float64"))
    events = events.copy()
    nee_vals = [
        _to_nee_ug_per_kg_min(d, r, u, w)
        for d, r, u, w in zip(events["drug"], events["rate"],
                              events["rateuom"], events["patientweight"])
    ]
    events["nee"] = nee_vals
    events["minutes"] = (
        (events["window_end"] - events["window_start"]).dt.total_seconds() / 60.0
    ).clip(lower=0.0)
    return events


def aggregate_nee_per_stay(
    events: pd.DataFrame, window: pd.DataFrame, nee_cap: float = 2.0,
) -> pd.DataFrame:
    """Return one row per stay with NEE max, time-weighted avg, and per-drug exposure.

    Args:
        events: per-infusion-bag rows produced by `annotate_nee`, with `nee` in
            µg/kg/min and `minutes` of overlap with the first 24 h.
        window: per-stay window table.
        nee_cap: clinical ceiling for NEE in µg/kg/min applied to per-event NEE
            before aggregation. The default (2 µg/kg/min) reflects the published
            sustained-shock-dose maximum (Goradia 2021, Khanna et al. 2019);
            values above this in MIMIC-IV inputevents are almost always a
            misclassified bolus push (very short duration, high rate). Capping
            stops one outlier from dominating downstream regressions while
            keeping these patients flagged as on-vasopressor and at SOFA cardio
            grade 4 (NEE > 0.15 threshold is unchanged).
    """
    idx = window.set_index("stay_id").index
    if events.empty:
        out = pd.DataFrame({"nee_max": np.nan, "nee_time_weighted_avg": np.nan,
                            "vasopressor_minutes": 0.0}, index=idx)
        for d in VASOPRESSOR_ITEMS.values():
            out[f"on_{d}"] = False
        return out.reset_index()

    capped = events.copy()
    capped["nee_capped"] = capped["nee"].clip(upper=nee_cap)
    nee_max = capped.groupby("stay_id")["nee_capped"].max().rename("nee_max")
    weighted = (capped["nee_capped"] * capped["minutes"]).groupby(capped["stay_id"]).sum()
    minutes = capped.groupby("stay_id")["minutes"].sum().rename("vasopressor_minutes")
    avg = (weighted / minutes.replace(0, np.nan)).rename("nee_time_weighted_avg")

    out = pd.concat([nee_max, avg, minutes], axis=1).reindex(idx)
    out["vasopressor_minutes"] = out["vasopressor_minutes"].fillna(0.0)

    for drug_name in VASOPRESSOR_ITEMS.values():
        flag = events[events["drug"] == drug_name].groupby("stay_id").size() > 0
        out[f"on_{drug_name}"] = out.index.isin(flag[flag].index)

    return out.reset_index()


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "vasopressors.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    window = cohort[["subject_id", "hadm_id", "stay_id", "intime"]].copy()
    window["intime_plus_24h"] = window["intime"] + pd.Timedelta(hours=24)
    window["stay_id"] = window["stay_id"].astype("int64")

    events = load_vasopressor_events(window)
    events = annotate_nee(events)

    events_path = config.DATA_PROCESSED / "vasopressor_events.parquet"
    events.to_parquet(events_path, index=False)
    log.info("wrote %s (%d rows)", events_path, len(events))

    summary = aggregate_nee_per_stay(events, window)
    summary_path = config.DATA_PROCESSED / "firstday_nee_wide.parquet"
    summary.to_parquet(summary_path, index=False)
    log.info("wrote %s (%d rows)", summary_path, len(summary))

    on_any = summary[[c for c in summary.columns if c.startswith("on_")]].any(axis=1).mean()
    nee_describe = summary["nee_max"].describe()
    log.info("vasopressor exposure: on any vasopressor in first 24h = %.1f%%; "
             "NEE max distribution: mean=%.3f median=%.3f max=%.3f µg/kg/min",
             100 * on_any, nee_describe["mean"], nee_describe["50%"], nee_describe["max"])


if __name__ == "__main__":
    main()
