"""Loaders for the baseline-covariate DataFrame used across all downstream models.

`load_baseline()` joins `cohort.parquet` with `charlson.parquet` and returns one
row per patient with all static covariates the models rely on:

  - Demographics: age (int and fractional), gender, race, language, marital_status,
    insurance, anchor_year_group.
  - Admission: admission_type, admission_location, discharge_location.
  - ICU: first_careunit, last_careunit, los.
  - Cancer: cancer_stratum, metastatic, has_* orthogonal flags.
  - Comorbidity: Charlson per-condition flags and score variants.
  - Outcomes: time_to_event_days(_1y), event_indicator(_1y), mortality_30/90/365d,
    in_hosp_death.

Severity scores (SOFA, APACHE II) live in a separate parquet built later because
they require ICU vital and lab streams.
"""
from __future__ import annotations

import pandas as pd

from disser import config


def load_cohort() -> pd.DataFrame:
    return pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")


def load_charlson() -> pd.DataFrame:
    return pd.read_parquet(config.DATA_PROCESSED / "charlson.parquet")


def load_baseline() -> pd.DataFrame:
    """Return the joined baseline DataFrame, one row per cohort patient."""
    cohort = load_cohort()
    charlson = load_charlson()
    merged = cohort.merge(charlson, on="subject_id", how="left", validate="one_to_one")
    n_no_charlson = int(merged["charlson_score"].isna().sum())
    if n_no_charlson:
        # Should be zero in practice because Charlson is computed for every
        # cohort subject; if it isn't, the model code expects deterministic data.
        raise RuntimeError(
            f"{n_no_charlson} cohort patients have no Charlson row; "
            "rebuild charlson.parquet."
        )
    return merged
