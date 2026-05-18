"""Build the cancer ICU cohort from MIMIC-IV v3.1.

Pipeline (all counts are written to the CONSORT flow JSON):

    1. Load patients, admissions, diagnoses_icd, icustays.
    2. Identify cancer ICD codes (any admission) and assign each subject a primary
       cancer stratum plus a metastatic overlay flag, using only diagnoses from
       admissions up to and including the patient's index admission.
    3. Take each patient's first hospital admission as the index admission.
    4. Take the first ICU stay within that index admission.
    5. Apply filters: subject in cancer cohort, age >= 18 at intime, ICU LOS >= 24 h.
    6. Compute outcome times and event indicators using the per-patient censoring
       formula: C = +inf if in-hospital death anywhere, else last_discharge + 365 d.
    7. Save cohort.parquet and cohort_flow.json.

Run:  python -m disser.cohort
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------

PATIENTS_USECOLS = ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"]
ADMISSIONS_USECOLS = [
    "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
    "admission_type", "admission_location", "discharge_location",
    "insurance", "language", "marital_status", "race", "hospital_expire_flag",
]
DIAGNOSES_USECOLS = ["subject_id", "hadm_id", "icd_code", "icd_version"]
ICUSTAYS_USECOLS = [
    "subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit",
    "intime", "outtime", "los",
]


def _read_csv_gz(path: Path, usecols: list[str], parse_dates: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, compression="gzip", usecols=usecols, parse_dates=parse_dates or [])
    return df


def load_tables() -> dict[str, pd.DataFrame]:
    """Load all cohort-defining tables. Dates parsed as datetime64."""
    config.assert_files_present([
        config.hosp_path("patients"),
        config.hosp_path("admissions"),
        config.hosp_path("diagnoses_icd"),
        config.icu_path("icustays"),
    ])
    log.info("loading patients")
    patients = _read_csv_gz(config.hosp_path("patients"), PATIENTS_USECOLS, parse_dates=["dod"])
    log.info("loading admissions")
    admissions = _read_csv_gz(
        config.hosp_path("admissions"),
        ADMISSIONS_USECOLS,
        parse_dates=["admittime", "dischtime", "deathtime"],
    )
    log.info("loading diagnoses_icd")
    diagnoses = _read_csv_gz(config.hosp_path("diagnoses_icd"), DIAGNOSES_USECOLS)
    diagnoses["icd_code"] = diagnoses["icd_code"].astype(str).str.strip()
    diagnoses["icd_version"] = pd.to_numeric(diagnoses["icd_version"], errors="raise").astype(np.int8)
    log.info("loading icustays")
    icustays = _read_csv_gz(
        config.icu_path("icustays"),
        ICUSTAYS_USECOLS,
        parse_dates=["intime", "outtime"],
    )
    log.info(
        "loaded: %d patients, %d admissions, %d diagnoses rows, %d icustays",
        len(patients), len(admissions), len(diagnoses), len(icustays),
    )
    return {
        "patients": patients,
        "admissions": admissions,
        "diagnoses": diagnoses,
        "icustays": icustays,
    }


# -----------------------------------------------------------------------------
# Cancer code classification
# -----------------------------------------------------------------------------

def _build_prefix_lookup() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return (icd9_prefix -> list of stratum names, icd10_prefix -> ...).

    A code can match multiple strata in principle, though our prefix sets are
    disjoint by construction.
    """
    icd9: dict[str, list[str]] = {}
    icd10: dict[str, list[str]] = {}
    for stratum in config.CANCER_STRATA:
        for p in stratum.icd9_prefixes:
            icd9.setdefault(p, []).append(stratum.name)
        for p in stratum.icd10_prefixes:
            icd10.setdefault(p, []).append(stratum.name)
    return icd9, icd10


def classify_codes(diagnoses: pd.DataFrame) -> pd.DataFrame:
    """Tag each diagnosis row with cancer-stratum membership and metastatic flag.

    The classification is by code prefix; multiple strata cannot match because the
    prefix sets are disjoint, so we take the first match.
    """
    icd9, icd10 = _build_prefix_lookup()
    code = diagnoses["icd_code"].values
    version = diagnoses["icd_version"].values

    stratum = np.full(len(diagnoses), "", dtype=object)
    metastatic = np.zeros(len(diagnoses), dtype=bool)

    # Pre-build prefix length groupings so we can do a single startswith pass per length.
    icd9_by_len: dict[int, dict[str, str]] = {}
    for p, names in icd9.items():
        icd9_by_len.setdefault(len(p), {})[p] = names[0]
    icd10_by_len: dict[int, dict[str, str]] = {}
    for p, names in icd10.items():
        icd10_by_len.setdefault(len(p), {})[p] = names[0]

    is_v9 = version == 9
    is_v10 = version == 10

    # Substring slicing for speed on numpy/python objects.
    code_str = pd.Series(code).astype(str)

    # ICD-9 stratum match
    for plen, mp in icd9_by_len.items():
        keys = code_str.str.slice(0, plen)
        mask = is_v9 & keys.isin(mp).to_numpy()
        if mask.any():
            mapped = keys[mask].map(mp).to_numpy()
            stratum[mask] = np.where(stratum[mask] == "", mapped, stratum[mask])

    # ICD-10 stratum match
    for plen, mp in icd10_by_len.items():
        keys = code_str.str.slice(0, plen)
        mask = is_v10 & keys.isin(mp).to_numpy()
        if mask.any():
            mapped = keys[mask].map(mp).to_numpy()
            stratum[mask] = np.where(stratum[mask] == "", mapped, stratum[mask])

    # Metastatic overlay
    for prefixes, mask_v in (
        (config.METASTATIC_ICD9_PREFIXES, is_v9),
        (config.METASTATIC_ICD10_PREFIXES, is_v10),
    ):
        for p in prefixes:
            metastatic |= mask_v & code_str.str.startswith(p).to_numpy()

    out = diagnoses[["subject_id", "hadm_id"]].copy()
    out["stratum"] = stratum
    out["metastatic"] = metastatic
    out["icd_code"] = diagnoses["icd_code"].values
    out["icd_version"] = diagnoses["icd_version"].values
    return out


def assign_primary_stratum(per_patient_strata: pd.Series) -> str:
    """From a Series of stratum names a patient has, pick the highest-priority one."""
    seen = set(per_patient_strata) - {""}
    if not seen:
        return ""
    for name in config.STRATUM_PRIORITY:
        if name in seen:
            return name
    return next(iter(seen))


# -----------------------------------------------------------------------------
# Cohort assembly
# -----------------------------------------------------------------------------

@dataclass
class FlowEntry:
    step: str
    n_subjects: int
    n_admissions: int | None = None
    n_icu_stays: int | None = None
    note: str = ""


class FlowTracker:
    def __init__(self) -> None:
        self.entries: list[FlowEntry] = []

    def add(self, step: str, *, subjects: pd.Series | int,
            admissions: pd.Series | int | None = None,
            icustays: pd.Series | int | None = None,
            note: str = "") -> None:
        n_s = subjects if isinstance(subjects, int) else int(subjects.nunique())
        n_a = None
        if admissions is not None:
            n_a = admissions if isinstance(admissions, int) else int(admissions.nunique())
        n_i = None
        if icustays is not None:
            n_i = icustays if isinstance(icustays, int) else int(icustays.nunique())
        self.entries.append(FlowEntry(step, n_s, n_a, n_i, note))
        log.info("flow: %-60s subjects=%d admissions=%s icustays=%s %s",
                 step, n_s, n_a, n_i, note)

    def to_json(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.entries]


def build_cohort() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """End-to-end cohort builder. Returns (cohort_df, flow_entries)."""
    flow = FlowTracker()
    tables = load_tables()
    patients = tables["patients"]
    admissions = tables["admissions"]
    diagnoses = tables["diagnoses"]
    icustays = tables["icustays"]

    flow.add("0. all MIMIC-IV v3.1 patients",
             subjects=patients["subject_id"],
             admissions=admissions["hadm_id"],
             icustays=icustays["stay_id"])

    # ----- (1) Classify diagnoses -----
    coded = classify_codes(diagnoses)
    cancer_diags = coded[coded["stratum"] != ""]
    flow.add("1a. patients with any cancer ICD code (any admission)",
             subjects=cancer_diags["subject_id"],
             admissions=cancer_diags["hadm_id"])

    # ----- (2) Patients with at least one ICU stay -----
    icu_subjects = icustays["subject_id"].unique()
    cancer_icu = cancer_diags[cancer_diags["subject_id"].isin(icu_subjects)]
    flow.add("1b. cancer patients with at least one ICU stay",
             subjects=cancer_icu["subject_id"])

    # ----- (3) Index hospital admission per patient -----
    # First admission by admittime per subject_id.
    adm_sorted = admissions.sort_values(["subject_id", "admittime"]).copy()
    index_adm = adm_sorted.drop_duplicates("subject_id", keep="first").copy()
    index_adm = index_adm.rename(columns={"admittime": "index_admittime",
                                          "dischtime": "index_dischtime",
                                          "hadm_id": "index_hadm_id"})
    flow.add("2. one index admission per patient (first by admittime)",
             subjects=index_adm["subject_id"],
             admissions=index_adm["index_hadm_id"])

    # ----- (4) First ICU stay within the index admission -----
    icu_sorted = icustays.sort_values(["subject_id", "hadm_id", "intime"]).copy()
    icu_first_per_adm = icu_sorted.drop_duplicates(["subject_id", "hadm_id"], keep="first").copy()

    # Inner-join on (subject_id, index_hadm_id) so we only keep ICU stays that
    # belong to the index admission.
    icu_index = icu_first_per_adm.merge(
        index_adm[[
            "subject_id", "index_hadm_id", "index_admittime", "index_dischtime",
            "hospital_expire_flag", "deathtime",
            "admission_type", "admission_location", "discharge_location",
            "insurance", "language", "marital_status", "race",
        ]],
        left_on=["subject_id", "hadm_id"],
        right_on=["subject_id", "index_hadm_id"],
        how="inner",
    )
    flow.add("3. patients whose index admission contains an ICU stay",
             subjects=icu_index["subject_id"],
             admissions=icu_index["hadm_id"],
             icustays=icu_index["stay_id"])

    # ----- (5) Restrict to cancer cohort, with stratum assignment -----
    # Stratum assignment uses diagnoses from admissions up to and including the
    # index admission, to prevent leakage from future admissions.
    coded_for_index = coded.merge(
        admissions[["hadm_id", "subject_id", "admittime"]],
        on=["hadm_id", "subject_id"],
        how="left",
    )
    coded_for_index = coded_for_index.merge(
        index_adm[["subject_id", "index_admittime"]],
        on="subject_id",
        how="left",
    )
    eligible = coded_for_index["admittime"] <= coded_for_index["index_admittime"]
    eligible_diags = coded_for_index[eligible & (coded_for_index["stratum"] != "")].copy()

    # Aggregate per subject: pick highest-priority stratum, OR all metastatic flags.
    primary = (
        eligible_diags.groupby("subject_id")["stratum"]
        .agg(assign_primary_stratum)
        .rename("cancer_stratum")
        .reset_index()
    )
    metastatic = (
        eligible_diags.groupby("subject_id")["metastatic"]
        .any()
        .rename("metastatic")
        .reset_index()
    )
    cancer_class = primary.merge(metastatic, on="subject_id", how="left")
    cancer_class = cancer_class[cancer_class["cancer_stratum"] != ""]

    # Orthogonal has_<stratum> flags so sensitivity analyses can ask, e.g.,
    # "does the malignant_solid signal change when we drop patients who also
    # have a haematological code?". A patient may carry multiple flags.
    has_flags = (
        eligible_diags.assign(value=True)
        .pivot_table(
            index="subject_id", columns="stratum", values="value",
            aggfunc="any", fill_value=False,
        )
        .rename(columns={s.name: f"has_{s.name}" for s in config.CANCER_STRATA})
    )
    has_flags = has_flags.reset_index()
    cancer_class = cancer_class.merge(has_flags, on="subject_id", how="left")
    for s in config.CANCER_STRATA:
        col = f"has_{s.name}"
        if col not in cancer_class.columns:
            cancer_class[col] = False
        cancer_class[col] = cancer_class[col].fillna(False).astype(bool)

    cohort = icu_index.merge(cancer_class, on="subject_id", how="inner")
    flow.add("4. cancer ICU patients (any neoplasm, prior or index admission)",
             subjects=cohort["subject_id"],
             admissions=cohort["hadm_id"],
             icustays=cohort["stay_id"])

    # ----- (6) Merge patient demographics and compute age at intime -----
    cohort = cohort.merge(patients, on="subject_id", how="left")

    # Age = anchor_age + (year(intime) - anchor_year). Internally consistent per
    # patient even though the calendar year is fictitious. We compute both an
    # integer-year age (for inclusion filtering and stratification) and a
    # fractional age (a more accurate covariate for downstream regressions).
    # Note: MIMIC-IV applies HIPAA top-coding, so any patient older than 89
    # has anchor_age = 91; this is a measurement-error limitation we document.
    cohort["age_at_intime"] = (
        cohort["anchor_age"] + (cohort["intime"].dt.year - cohort["anchor_year"])
    )
    anchor_year_start = pd.to_datetime(cohort["anchor_year"].astype(int).astype(str) + "-01-01")
    cohort["age_at_intime_frac"] = (
        cohort["anchor_age"]
        + (cohort["intime"] - anchor_year_start).dt.total_seconds() / (365.25 * 86400.0)
    )

    cohort_adult = cohort[cohort["age_at_intime"] >= config.MIN_AGE_YEARS].copy()
    flow.add(f"5. age >= {config.MIN_AGE_YEARS} at ICU admission",
             subjects=cohort_adult["subject_id"],
             icustays=cohort_adult["stay_id"])

    # ----- (7) ICU LOS >= 24 hours -----
    cohort_los = cohort_adult[cohort_adult["los"] >= (config.MIN_ICU_HOURS / 24.0)].copy()
    flow.add(f"6. ICU LOS >= {config.MIN_ICU_HOURS} hours",
             subjects=cohort_los["subject_id"],
             icustays=cohort_los["stay_id"])

    # ----- (8) Outcomes and censoring -----
    last_dc = (
        admissions.groupby("subject_id")["dischtime"]
        .max()
        .rename("last_dischtime")
        .reset_index()
    )
    in_hosp_death = (
        admissions.groupby("subject_id")["hospital_expire_flag"]
        .max()
        .astype(bool)
        .rename("ever_in_hosp_death")
        .reset_index()
    )
    cohort_los = cohort_los.merge(last_dc, on="subject_id", how="left")
    cohort_los = cohort_los.merge(in_hosp_death, on="subject_id", how="left")
    cohort_los["ever_in_hosp_death"] = cohort_los["ever_in_hosp_death"].fillna(False).astype(bool)

    # Days from intime to death. We prefer deathtime (timestamp precision) when
    # the index admission ended in death; fall back to dod (date precision only,
    # so floored to midnight). Clamp at 0 because a date-precision dod can fall
    # a few hours before a same-day intime simply due to the missing time-of-day.
    deathtime_days = (
        (cohort_los["deathtime"] - cohort_los["intime"]).dt.total_seconds() / 86400.0
    )
    dod_days = (cohort_los["dod"] - cohort_los["intime"]).dt.total_seconds() / 86400.0
    # When deathtime is available it is the more accurate signal.
    days_to_death_raw = deathtime_days.where(deathtime_days.notna(), dod_days)
    # If neither was available, days_to_death_raw is NaN; that is the censored case.
    days_to_death = days_to_death_raw.clip(lower=0.0)

    days_to_last_dc = (
        (cohort_los["last_dischtime"] - cohort_los["intime"]).dt.total_seconds() / 86400.0
    )

    # Censoring time = administrative window we could have observed if no death
    # were recorded. For in-hospital deaths the event is always observed, so we
    # set censor_days to +inf; for the rest, censor_days = last_dc + 365 d - intime.
    censor_days = np.where(
        cohort_los["ever_in_hosp_death"].to_numpy(),
        np.inf,
        days_to_last_dc.to_numpy() + config.DOD_CENSORING_DAYS,
    )
    cohort_los["censor_days"] = censor_days
    cohort_los["days_to_death"] = days_to_death

    # Survival representation. We store two views:
    #   1. `time_to_event_days` / `event_indicator`: uncapped, the model sees the
    #      full follow-up horizon for each patient. Use this for Antolini's C-index
    #      and any model that benefits from longer follow-up.
    #   2. `time_to_event_days_1y` / `event_indicator_1y`: administratively
    #      censored at 365 days. Use this for the pre-registered one-year endpoint
    #      and for any analysis whose horizon is bounded by the primary endpoint.
    # For binary horizons we re-derive per-horizon labels with the NaN-when-undefined
    # convention.
    horizons = list(config.OUTCOME_HORIZONS_DAYS)
    primary_h = float(config.PRIMARY_HORIZON_DAYS)

    death_obs = days_to_death.notna()
    t_event = days_to_death.to_numpy()  # NaN where unobserved; max(0, ...) already applied

    # Uncapped survival representation. If a death was observed at time t,
    # the patient's record is (t, 1) regardless of censor_days, because we
    # actually observed the event. If no death was observed, the record is
    # (censor_days, 0).
    t_obs_full = np.where(death_obs.to_numpy(), t_event, censor_days)
    delta_full = death_obs.to_numpy().astype(bool)
    cohort_los["time_to_event_days"] = t_obs_full.astype(np.float64)
    cohort_los["event_indicator"] = delta_full.astype(np.int8)

    # One-year capped survival representation, used for the pre-registered
    # primary endpoint and for any analysis bounded at 365 days. A death
    # observed beyond the horizon is administratively censored at the horizon.
    # `t_obs_full` is finite-or-inf for every patient (death time if observed,
    # censor_days otherwise), so capping it gives the correct one-year time
    # without needing to evaluate t_event where it is NaN.
    t_obs_1y = np.minimum(t_obs_full, primary_h)
    delta_1y = delta_full & (t_obs_full <= primary_h)
    cohort_los["time_to_event_days_1y"] = t_obs_1y.astype(np.float64)
    cohort_los["event_indicator_1y"] = delta_1y.astype(np.int8)

    # ----- (8a) Sanity logs that should appear before any modelling work -----
    n_negative = int((cohort_los["censor_days"] < 0).sum())
    n_clamped_neg_death = int((days_to_death_raw < 0).sum())
    n_dod_after_censor = int(
        (death_obs.to_numpy() & (t_event > censor_days)).sum()
    )
    n_inhosp_no_deathtime = int(
        ((cohort_los["hospital_expire_flag"] == 1) & cohort_los["deathtime"].isna()).sum()
    )
    n_deathtime_no_inhosp = int(
        ((cohort_los["hospital_expire_flag"] == 0) & cohort_los["deathtime"].notna()).sum()
    )
    log.info(
        "data-quality checks: negative censor_days=%d, raw days-to-death<0 (clamped)=%d, "
        "observed dod>censor (kept as observed)=%d, "
        "expire_flag=1 with deathtime null=%d, expire_flag=0 with deathtime non-null=%d",
        n_negative, n_clamped_neg_death, n_dod_after_censor,
        n_inhosp_no_deathtime, n_deathtime_no_inhosp,
    )

    # Binary mortality flags per horizon. A patient is:
    #   - positive at horizon h if a death is observed at time t <= h;
    #   - negative if either no death is observed and censor_days >= h, or a
    #     death is observed at t > h (we know they survived past h);
    #   - undefined (NaN) if no death is observed and censor_days < h.
    for h in horizons:
        positive = (death_obs.to_numpy() & (t_event <= h))
        survived_past_h = (death_obs.to_numpy() & (t_event > h)) | (
            (~death_obs.to_numpy()) & (censor_days >= h)
        )
        binary = np.full(len(cohort_los), np.nan)
        binary[positive] = 1.0
        binary[survived_past_h & ~positive] = 0.0
        cohort_los[f"mortality_{h}d"] = binary

    cohort_los["in_hosp_death"] = (
        (cohort_los["hospital_expire_flag"] == 1)
        | (cohort_los["deathtime"].notna()
           & (cohort_los["deathtime"] >= cohort_los["index_admittime"])
           & (cohort_los["deathtime"] <= cohort_los["index_dischtime"]))
    ).astype(np.int8)

    # ----- (9) Final tidy and save -----
    has_cols = [f"has_{s.name}" for s in config.CANCER_STRATA]
    keep_cols = [
        "subject_id", "hadm_id", "stay_id",
        "gender", "anchor_age", "anchor_year", "anchor_year_group",
        "age_at_intime", "age_at_intime_frac",
        "cancer_stratum", "metastatic", *has_cols,
        "first_careunit", "last_careunit", "intime", "outtime", "los",
        "index_admittime", "index_dischtime",
        "admission_type", "admission_location", "discharge_location",
        "insurance", "language", "marital_status", "race",
        "hospital_expire_flag", "deathtime", "in_hosp_death",
        "dod", "last_dischtime", "ever_in_hosp_death",
        "censor_days", "days_to_death",
        "time_to_event_days", "event_indicator",
        "time_to_event_days_1y", "event_indicator_1y",
    ] + [f"mortality_{h}d" for h in horizons]

    cohort_final = cohort_los[keep_cols].copy()

    # Cast low-cardinality string columns to categorical to keep parquet small
    # and dtypes stable. Done after column selection so it does not cost
    # compute on filtered-out rows.
    for col in [
        "gender", "anchor_year_group", "cancer_stratum",
        "first_careunit", "last_careunit",
        "admission_type", "admission_location", "discharge_location",
        "insurance", "language", "marital_status", "race",
    ]:
        if col in cohort_final.columns:
            cohort_final[col] = cohort_final[col].astype("category")
    # Nullable Int8 for binary horizon labels with NaN-undefined cells.
    for h in horizons:
        col = f"mortality_{h}d"
        cohort_final[col] = cohort_final[col].astype("Int8")

    flow.add("7. final cancer ICU cohort",
             subjects=cohort_final["subject_id"],
             icustays=cohort_final["stay_id"],
             note=(
                 f"in_hosp={float(cohort_final['in_hosp_death'].mean()):.3f}, "
                 f"30d={float(cohort_final['mortality_30d'].astype('Float32').mean()):.3f}, "
                 f"90d={float(cohort_final['mortality_90d'].astype('Float32').mean()):.3f}, "
                 f"1y_event_rate={float(cohort_final['event_indicator_1y'].mean()):.3f}"
             ))

    return cohort_final, flow.to_json()


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------

def stratum_counts(cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in [str(s.name) for s in config.CANCER_STRATA]:
        sub = cohort[cohort["cancer_stratum"] == s]
        if sub.empty:
            rows.append({"stratum": s, "n": 0,
                         "n_metastatic": 0,
                         "mortality_in_hosp": np.nan,
                         "mortality_30d": np.nan,
                         "mortality_90d": np.nan,
                         "mortality_1y_event_rate": np.nan,
                         "n_undef_30d": 0,
                         "n_undef_90d": 0})
            continue
        rows.append({
            "stratum": s,
            "n": int(len(sub)),
            "n_metastatic": int(sub["metastatic"].sum()),
            "mortality_in_hosp": float(sub["in_hosp_death"].mean()),
            "mortality_30d": float(sub["mortality_30d"].astype("Float32").mean()),
            "mortality_90d": float(sub["mortality_90d"].astype("Float32").mean()),
            "mortality_1y_event_rate": float(sub["event_indicator_1y"].mean()),
            "n_undef_30d": int(sub["mortality_30d"].isna().sum()),
            "n_undef_90d": int(sub["mortality_90d"].isna().sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "build_cohort.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    cohort, flow = build_cohort()

    out_parquet = config.DATA_PROCESSED / "cohort.parquet"
    cohort.to_parquet(out_parquet, index=False)
    log.info("wrote %s (%d rows, %d cols)", out_parquet, len(cohort), cohort.shape[1])

    flow_path = config.RESULTS_DIR / "cohort_flow.json"
    flow_path.write_text(json.dumps(flow, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", flow_path)

    counts = stratum_counts(cohort)
    counts_path = config.RESULTS_DIR / "cohort_strata.csv"
    counts.to_csv(counts_path, index=False)
    log.info("wrote %s", counts_path)
    log.info("\n%s", counts.to_string(index=False))


if __name__ == "__main__":
    main()
