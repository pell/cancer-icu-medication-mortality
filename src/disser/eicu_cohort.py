"""Build the cancer ICU cohort from eICU-CRD 2.0 for external validation.

Pipeline mirrors the MIMIC-IV cohort builder where the schemas allow:

    1. Load patient, diagnosis, apachePatientResult.
    2. Identify cancer ICD codes (ICD-9 prefix 140-208, ICD-10 prefix C00-C96)
       within the same diagnosisstring rows; eICU stores both versions in
       `icd9code` separated by comma.
    3. Take each patient's first ICU stay (`unitvisitnumber == 1`).
    4. Apply filters: age >= 18, ICU LOS >= 24 hours.
    5. Compute outcomes: in-hospital mortality, ICU mortality.
       (eICU does not record post-discharge death, so only in-hospital
       horizons are available for external validation.)
    6. Save to data/processed/eicu_cohort.parquet.

Note on time encoding: all offsets in eICU are in MINUTES from `unitadmit`
(unit/ICU admission). 24 hours = 1440 minutes. Negative offsets (events
before ICU admission) are common.
"""
from __future__ import annotations

import json
import logging
from typing import Iterable

import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# Cancer code prefixes follow Soares / Taccone literature: malignant only.
# Format-aware: eICU strips no dots, so "C50.9" stays as written; we strip
# dots before prefix matching.
MALIGNANT_SOLID_ICD9 = tuple(f"{i:03d}" for i in range(140, 200)) + ("209",)
MALIGNANT_HAEM_ICD9 = tuple(f"{i:03d}" for i in range(200, 209))
MALIGNANT_SOLID_ICD10 = (tuple(f"C{i:02d}" for i in range(0, 76)) + ("C7A", "C7B")
                          + tuple(f"C{i:02d}" for i in range(76, 81)))
MALIGNANT_HAEM_ICD10 = tuple(f"C{i:02d}" for i in range(81, 97))
METASTATIC_ICD9 = ("196", "197", "198", "199")
METASTATIC_ICD10 = ("C77", "C78", "C79", "C80")

ALL_MALIGNANT_PREFIXES = (
    set(MALIGNANT_SOLID_ICD9) | set(MALIGNANT_HAEM_ICD9)
    | set(MALIGNANT_SOLID_ICD10) | set(MALIGNANT_HAEM_ICD10)
)


def _parse_icd_codes(s: object) -> tuple[str, ...]:
    """Split eICU's `icd9code` string into individual codes with no dots.

    eICU stores comma-separated ICD-9 / ICD-10 in one string (e.g. "414.00, I25.10").
    """
    if not isinstance(s, str):
        return tuple()
    out: list[str] = []
    for piece in s.split(","):
        c = piece.strip().replace(".", "")
        if c:
            out.append(c)
    return tuple(out)


def _classify_codes(codes: pd.Series) -> pd.DataFrame:
    """Tag each diagnosis row with a cancer stratum and metastatic flag.

    Returns a DataFrame with columns subject_id, hadm_id (unused for eICU,
    set to NaN), stratum, metastatic.
    """
    n = len(codes)
    stratum = np.full(n, "", dtype=object)
    metastatic = np.zeros(n, dtype=bool)
    code_arr = codes.to_numpy()

    # Build prefix sets keyed by length for fast lookup.
    prefix_to_class = {}
    for p in MALIGNANT_HAEM_ICD9:
        prefix_to_class[("9", p)] = "malignant_haematological"
    for p in MALIGNANT_SOLID_ICD9:
        prefix_to_class[("9", p)] = prefix_to_class.get(("9", p), "malignant_solid")
    for p in MALIGNANT_HAEM_ICD10:
        prefix_to_class[("10", p)] = "malignant_haematological"
    for p in MALIGNANT_SOLID_ICD10:
        prefix_to_class[("10", p)] = prefix_to_class.get(("10", p), "malignant_solid")

    meta_set = set(METASTATIC_ICD9) | set(METASTATIC_ICD10)

    for i, raw in enumerate(code_arr):
        if not isinstance(raw, tuple):
            continue
        for code in raw:
            # Try ICD-9 (numeric prefix) and ICD-10 (alpha prefix) prefixes
            # at lengths 3 and 4.
            best = ""
            for plen in (3, 4):
                pfx = code[:plen].upper()
                # Heuristic: ICD-9 starts with digit, ICD-10 with letter.
                ver = "9" if pfx[:1].isdigit() else "10"
                cls = prefix_to_class.get((ver, pfx))
                if cls is not None and best == "":
                    best = cls
                if pfx in meta_set:
                    metastatic[i] = True
            if best and not stratum[i]:
                stratum[i] = best
    out = pd.DataFrame({"stratum": stratum, "metastatic": metastatic})
    return out


def _coerce_age(age_raw: pd.Series) -> pd.Series:
    """eICU encodes ages as strings; '> 89' is HIPAA top-coding for 90+.
    We coerce to integer years, mapping '> 89' -> 90.
    """
    s = age_raw.astype("string").str.strip()
    s = s.where(~s.eq("> 89"), "90")
    return pd.to_numeric(s, errors="coerce")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "eicu_cohort.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    log.info("loading patient table")
    patient = pd.read_csv(
        config.eicu_path("patient"), compression="gzip",
        usecols=[
            "patientunitstayid", "patienthealthsystemstayid",
            "uniquepid", "gender", "age", "ethnicity",
            "hospitalid", "unittype", "unitvisitnumber",
            "unitdischargeoffset", "unitdischargestatus",
            "hospitaldischargestatus", "hospitaldischargeoffset",
            "admissionweight",
        ],
    )
    log.info("patient: %d rows; unique stays %d, unique patients %d",
             len(patient), patient["patientunitstayid"].nunique(),
             patient["uniquepid"].nunique())

    log.info("loading diagnosis table")
    diag = pd.read_csv(
        config.eicu_path("diagnosis"), compression="gzip",
        usecols=["patientunitstayid", "diagnosisoffset",
                  "diagnosisstring", "icd9code", "diagnosispriority"],
    )
    diag["codes"] = diag["icd9code"].apply(_parse_icd_codes)
    log.info("diagnosis: %d rows", len(diag))

    coded = _classify_codes(diag["codes"])
    coded["patientunitstayid"] = diag["patientunitstayid"].to_numpy()
    coded["diagnosisoffset"] = diag["diagnosisoffset"].to_numpy()

    cancer_diags = coded[coded["stratum"] != ""]
    log.info("diagnosis rows with malignant cancer code: %d (across %d stays)",
             len(cancer_diags),
             cancer_diags["patientunitstayid"].nunique())

    # Per-stay cancer stratum: priority haem > solid; metastatic any
    by_stay = cancer_diags.groupby("patientunitstayid").agg(
        cancer_stratum=("stratum", lambda s: "malignant_haematological"
                                              if "malignant_haematological" in set(s)
                                              else "malignant_solid"),
        metastatic=("metastatic", "any"),
    ).reset_index()

    # Apply filters
    flow = []
    flow.append(("0. all eICU ICU stays", len(patient)))
    cohort = patient.copy()
    cohort["age_yrs"] = _coerce_age(cohort["age"])

    cohort = cohort[cohort["unitvisitnumber"] == 1]
    flow.append(("1. first ICU stay (unitvisitnumber == 1)", len(cohort)))

    cohort = cohort[cohort["age_yrs"] >= 18]
    flow.append(("2. age >= 18", len(cohort)))

    # 24-hour LOS = 1440 minutes
    cohort = cohort[cohort["unitdischargeoffset"] >= 1440]
    flow.append(("3. ICU LOS >= 24 h", len(cohort)))

    cohort = cohort.merge(by_stay, on="patientunitstayid", how="inner")
    flow.append(("4. malignant cancer code present", len(cohort)))

    # Outcomes (treat unknown discharge status as alive; flag separately)
    cohort["in_hosp_death"] = (cohort["hospitaldischargestatus"]
                                  .astype("string").fillna("Alive")
                                  .eq("Expired").astype("int8"))
    cohort["icu_death"] = (cohort["unitdischargestatus"]
                              .astype("string").fillna("Alive")
                              .eq("Expired").astype("int8"))

    # Hospital LOS in days (for cox-style time-to-event)
    cohort["hospital_los_days"] = cohort["hospitaldischargeoffset"] / 1440.0
    cohort["icu_los_days"] = cohort["unitdischargeoffset"] / 1440.0

    log.info("CONSORT flow:")
    for step, n in flow:
        log.info("  %s: n = %d", step, n)

    out_path = config.DATA_PROCESSED / "eicu_cohort.parquet"
    cohort.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d cols)", out_path, len(cohort), cohort.shape[1])

    # Stratum split
    log.info("eICU stratum split:\n%s",
             cohort.groupby("cancer_stratum")
                   .agg(n=("patientunitstayid", "size"),
                         in_hosp=("in_hosp_death", "mean"),
                         icu_mort=("icu_death", "mean"),
                         metastatic=("metastatic", "mean"))
                   .round(3).to_string())

    flow_path = config.RESULTS_DIR / "eicu_cohort_flow.json"
    flow_path.write_text(json.dumps(
        [{"step": s, "n": n} for s, n in flow], indent=2), encoding="utf-8")
    log.info("wrote %s", flow_path)


if __name__ == "__main__":
    main()
