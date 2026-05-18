"""Feature assembly for baseline and medication-enhanced models.

Produces a single per-patient table joining cohort, charlson, SOFA, APACHE II,
first-day NEE, and (optionally) medication summary features, plus the
train/val/test split. Categorical encodings and numeric imputation are fit on
the training split only to avoid leakage. The output is a (X_dataframe,
metadata) pair so downstream model code can feed sklearn pipelines, lifelines
DataFrames, or sksurv structured arrays.

Two cohort modes are supported:
    "full": all 5,676 cancer ICU patients (used for static baselines).
    "emar": eMAR-eligible subset (anchor years 2017+, n = 2,317), used for any
        medication-aware model. Static baselines re-run on this subset for a
        fair comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from disser import config


# Numeric features used by every baseline model. Listed explicitly so the
# methods chapter can reproduce the exact specification. `apache_aps` is a
# component of `apache_ii` (APS + age + chronic health), so we keep only the
# total to avoid multicollinearity.
NUMERIC_FEATURES: tuple[str, ...] = (
    "age_at_intime_frac",
    "charlson_score_no_cancer",
    "sofa_total",
    "apache_ii",
    "nee_max",
    "vasopressor_minutes",
)

# Minimum count in the training split for a categorical level to keep its own
# one-hot column. Levels below this are pooled into "other".
CATEGORICAL_MIN_COUNT: int = 50

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "cancer_stratum",
    "anchor_year_group",
    "admission_type",
    "race",
    "insurance",
)

BOOL_FEATURES: tuple[str, ...] = (
    "metastatic",
    "has_malignant_solid",
    "has_malignant_haematological",
    "has_in_situ",
    "has_benign",
    "has_uncertain_behaviour",
    "has_unspecified",
    "on_norepinephrine",
    "on_epinephrine",
    "on_dopamine",
    "on_phenylephrine",
    "on_vasopressin",
    "on_vent",
)


EMAR_ELIGIBLE_GROUPS: tuple[str, ...] = ("2017 - 2019", "2020 - 2022")


@dataclass
class FeatureMatrix:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.DataFrame
    y_val: pd.DataFrame
    y_test: pd.DataFrame
    feature_names: list[str]
    numeric_imputation: dict[str, float] = field(default_factory=dict)
    cohort_mode: str = "full"
    medication_features: bool = False


def _load_full_table(include_meds: bool = False) -> pd.DataFrame:
    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    charlson = pd.read_parquet(config.DATA_PROCESSED / "charlson.parquet")
    sofa = pd.read_parquet(config.DATA_PROCESSED / "sofa_first24h.parquet")
    apache = pd.read_parquet(config.DATA_PROCESSED / "apache_ii_first24h.parquet")
    nee = pd.read_parquet(config.DATA_PROCESSED / "firstday_nee_wide.parquet")
    vitals = pd.read_parquet(config.DATA_PROCESSED / "firstday_vitals_wide.parquet")
    split = pd.read_parquet(config.DATA_PROCESSED / "split.parquet")

    vitals_slim = vitals[["stay_id", "on_vent"]] if "on_vent" in vitals.columns \
        else pd.DataFrame({"stay_id": vitals["stay_id"], "on_vent": False})

    df = (cohort
          .merge(charlson, on="subject_id", how="left", validate="one_to_one")
          .merge(sofa, on="stay_id", how="left", validate="one_to_one")
          .merge(apache, on="stay_id", how="left", validate="one_to_one")
          .merge(nee, on="stay_id", how="left", validate="one_to_one")
          .merge(vitals_slim, on="stay_id", how="left", validate="one_to_one")
          .merge(split, on="subject_id", how="left", validate="one_to_one"))

    if include_meds:
        med = pd.read_parquet(config.DATA_PROCESSED / "medication_summary.parquet")
        df = df.merge(med, on="stay_id", how="left", validate="one_to_one")
    return df


def medication_summary_columns() -> list[str]:
    """Return the column names produced by `medication_summary.compute_summary`."""
    med = pd.read_parquet(config.DATA_PROCESSED / "medication_summary.parquet")
    return [c for c in med.columns if c != "stay_id"]


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "on_vent" not in df.columns:
        df["on_vent"] = False
    for col in (("on_vent",) + BOOL_FEATURES):
        if col not in df.columns:
            df[col] = False
        # Avoid pandas 2.2 FutureWarning on object-dtype fillna by going
        # through an explicit numpy array.
        s = df[col]
        arr = s.to_numpy(copy=True)
        if arr.dtype == object:
            mask = pd.isna(arr)
        else:
            try:
                mask = np.isnan(arr.astype(float, copy=False))
            except (TypeError, ValueError):
                mask = pd.isna(arr)
        if mask.any():
            arr[mask] = False
        df[col] = arr.astype(bool)
    return df


def assemble(
    primary_horizon: int = config.PRIMARY_HORIZON_DAYS,
    cohort_mode: str = "full",
    medication_features: bool = False,
) -> FeatureMatrix:
    """Build train/val/test feature matrices and label tables.

    Args:
        primary_horizon: kept for API compatibility; outcome columns at all
            pre-registered horizons are returned in the y tables.
        cohort_mode: "full" (default, n=5,676) or "emar" (anchor groups
            2017-2019 and 2020-2022, n=2,317; required for medication-aware
            models because eMAR rows are sparse before that period).
        medication_features: if True, the first-24h medication summary
            (`medication_summary.parquet`) is appended as numeric covariates.

    Categorical encoding is fit on training rows only and applied to val/test.
    Numeric imputation: median on training.
    """
    df = _load_full_table(include_meds=medication_features)
    df = _ensure_columns(df)
    if cohort_mode == "emar":
        df = df[df["anchor_year_group"].astype(str).isin(EMAR_ELIGIBLE_GROUPS)].reset_index(drop=True)
    elif cohort_mode != "full":
        raise ValueError(f"unknown cohort_mode: {cohort_mode!r}")

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    test_mask = df["split"] == "test"

    # Numeric imputation values from train only.
    num_impute = {}
    numeric_cols = list(NUMERIC_FEATURES)
    if medication_features:
        med_cols = medication_summary_columns()
        # Treat all medication summary columns as numeric (counts and 0/1 flags).
        numeric_cols = numeric_cols + med_cols
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0.0
        m = float(df.loc[train_mask, col].median(skipna=True))
        num_impute[col] = m if np.isfinite(m) else 0.0
        df[col] = df[col].astype("float64").fillna(num_impute[col])

    # One-hot encoding fit on training categories with reference coding
    # (drop one level per categorical) and rare-category pooling (training
    # counts below CATEGORICAL_MIN_COUNT collapse into "other"). Unseen test
    # categories also map to "other" so they cluster as the reference instead
    # of producing a silent zero indicator.
    cat_dummies = []
    pooled_categories: dict[str, list[str]] = {}
    for col in CATEGORICAL_FEATURES:
        train_cats = df.loc[train_mask, col].astype("string").fillna("missing")
        counts = train_cats.value_counts()
        kept = sorted(counts[counts >= CATEGORICAL_MIN_COUNT].index.tolist())
        train_cats_pooled = train_cats.where(train_cats.isin(kept), "other")
        all_levels = sorted(set(kept) | {"other"})
        # Reference coding: drop the first level alphabetically.
        ref_level = all_levels[0]
        encoded_levels = [c for c in all_levels if c != ref_level]
        pooled_categories[col] = all_levels
        s = df[col].astype("string").fillna("missing")
        s_pooled = s.where(s.isin(kept), "other")
        for cat in encoded_levels:
            cat_dummies.append((f"{col}__{cat}", (s_pooled == cat).astype("int8")))

    feature_cols: list[str] = []
    parts = []

    # Numeric (severity + comorbidity, plus medication summaries when enabled)
    parts.append(df[numeric_cols].astype("float32"))
    feature_cols.extend(numeric_cols)

    # Booleans
    bool_block = df[list(BOOL_FEATURES)].astype("int8")
    bool_block.columns = list(BOOL_FEATURES)
    parts.append(bool_block)
    feature_cols.extend(BOOL_FEATURES)

    # Categorical one-hot
    for name, series in cat_dummies:
        series.name = name
        parts.append(series.to_frame())
        feature_cols.append(name)

    X = pd.concat(parts, axis=1)
    X.index = df.index

    # Outcome / survival labels
    label_cols = [
        "subject_id", "stay_id",
        "time_to_event_days", "event_indicator",
        "time_to_event_days_1y", "event_indicator_1y",
        "in_hosp_death",
    ] + [f"mortality_{h}d" for h in config.OUTCOME_HORIZONS_DAYS]
    y = df[label_cols].copy()

    return FeatureMatrix(
        X_train=X[train_mask].reset_index(drop=True),
        X_val=X[val_mask].reset_index(drop=True),
        X_test=X[test_mask].reset_index(drop=True),
        y_train=y[train_mask].reset_index(drop=True),
        y_val=y[val_mask].reset_index(drop=True),
        y_test=y[test_mask].reset_index(drop=True),
        feature_names=feature_cols,
        numeric_imputation=num_impute,
        cohort_mode=cohort_mode,
        medication_features=medication_features,
    )
