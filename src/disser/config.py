"""Project configuration: paths, seeds, model defaults.

All other modules import paths and constants from here so the analysis is
reproducible and dependency-injected.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw MIMIC-IV data, already on disk
MIMIC_ROOT = PROJECT_ROOT / "physionet.org" / "files"
MIMIC_HOSP = MIMIC_ROOT / "mimiciv" / "3.1" / "hosp"
MIMIC_ICU = MIMIC_ROOT / "mimiciv" / "3.1" / "icu"
MIMIC_NOTE = MIMIC_ROOT / "mimic-iv-note" / "2.2" / "note"

# Intermediate and final outputs
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"

# Reference repos
MIMIC_CODE_DIR = PROJECT_ROOT / "external" / "mimic-code"

# eICU-CRD 2.0 (external validation cohort)
EICU_ROOT = PROJECT_ROOT / "eicu" / "physionet.org" / "files" / "eicu-crd" / "2.0"


def eicu_path(name: str) -> Path:
    """Path to an eICU-CRD 2.0 csv.gz file."""
    return EICU_ROOT / f"{name}.csv.gz"

for _d in [DATA_INTERIM, DATA_PROCESSED, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------

SEED = 20260506  # fixed once; do not change without re-running the pipeline


def set_seeds(seed: int = SEED) -> None:
    """Set seeds across libraries and configure deterministic CUDA where possible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


# -----------------------------------------------------------------------------
# Cohort definition
# -----------------------------------------------------------------------------

# Anchor-year groups retained. The eMAR system was rolled out progressively at
# BIDMC with full coverage by 2016; we retain all bands and run an eMAR-period
# sensitivity analysis on the last two bands only.
ANCHOR_YEAR_GROUPS_ALL: tuple[str, ...] = (
    "2008 - 2010",
    "2011 - 2013",
    "2014 - 2016",
    "2017 - 2019",
    "2020 - 2022",
)
ANCHOR_YEAR_GROUPS_EMAR_FULL: tuple[str, ...] = ("2017 - 2019", "2020 - 2022")

MIN_AGE_YEARS = 18
MIN_ICU_HOURS = 24


# Cancer-cohort ICD code prefixes. Each entry is a tuple of (icd9_prefixes, icd10_prefixes)
# expressed as the leading characters of the icd_code string in the hosp.diagnoses_icd
# table. We compare with `str.startswith(...)` for stability against trailing decimals.
@dataclass(frozen=True)
class CancerStratum:
    name: str
    icd9_prefixes: tuple[str, ...] = field(default_factory=tuple)
    icd10_prefixes: tuple[str, ...] = field(default_factory=tuple)


# Note: ICD-9 codes in MIMIC are stored without dots (e.g. "1410", not "141.0").
# Prefix matching on the leading digits is the standard approach for chapter-style
# code groupings. ICD-10 codes are stored as alphanumeric without dots ("C509").

CANCER_STRATA: tuple[CancerStratum, ...] = (
    CancerStratum(
        name="malignant_solid",
        icd9_prefixes=tuple(f"{i:03d}" for i in range(140, 200))
            + tuple(f"{i:03d}" for i in range(209, 210)),  # 209.x carcinoid / NET
        icd10_prefixes=tuple(f"C{i:02d}" for i in range(0, 76))
            + ("C7A", "C7B")
            + tuple(f"C{i:02d}" for i in range(76, 81)),  # solid plus secondary/metastatic codes
    ),
    CancerStratum(
        name="malignant_haematological",
        icd9_prefixes=tuple(f"{i:03d}" for i in range(200, 209)),
        icd10_prefixes=tuple(f"C{i:02d}" for i in range(81, 97)),
    ),
    CancerStratum(
        name="in_situ",
        icd9_prefixes=tuple(f"{i:03d}" for i in range(230, 235)),
        icd10_prefixes=tuple(f"D{i:02d}" for i in range(0, 10)),
    ),
    CancerStratum(
        name="benign",
        icd9_prefixes=tuple(f"{i:03d}" for i in range(210, 230)),
        icd10_prefixes=tuple(f"D{i:02d}" for i in range(10, 37)),
    ),
    CancerStratum(
        name="uncertain_behaviour",
        icd9_prefixes=tuple(f"{i:03d}" for i in range(235, 239)),
        icd10_prefixes=tuple(f"D{i:02d}" for i in range(37, 49)),
    ),
    CancerStratum(
        name="unspecified",
        icd9_prefixes=("239",),
        icd10_prefixes=("D49",),
    ),
)

# Metastatic disease overlay flag: any patient with a code from this list (on the
# index admission or any prior admission) gets metastatic = 1. This is independent
# of the primary cancer category. Matches the convention in methodology_decisions.md
# (ICD-9 196-199 secondary/disseminated; ICD-10 C77-C80 secondary/unspecified primary).
METASTATIC_ICD9_PREFIXES: tuple[str, ...] = ("196", "197", "198", "199")
METASTATIC_ICD10_PREFIXES: tuple[str, ...] = ("C77", "C78", "C79", "C80")

# Stratum priority: when a patient has codes in multiple categories, we assign the
# highest-priority category as their primary cancer category. Lower index = higher priority.
STRATUM_PRIORITY: tuple[str, ...] = (
    "malignant_haematological",
    "malignant_solid",
    "in_situ",
    "uncertain_behaviour",
    "unspecified",
    "benign",
)


# -----------------------------------------------------------------------------
# Outcome and survival
# -----------------------------------------------------------------------------

# Censoring horizon for null-dod patients: dod is censored at last hospital
# discharge plus this many days (MIMIC-IV de-identification convention).
DOD_CENSORING_DAYS = 365

# Outcome horizons for binary classification, in days from ICU intime.
OUTCOME_HORIZONS_DAYS: tuple[int, ...] = (30, 90, 365)

# Primary endpoint, pre-registered.
PRIMARY_HORIZON_DAYS = 365
PRIMARY_METRIC = "antolini_c_index"


# -----------------------------------------------------------------------------
# Modelling
# -----------------------------------------------------------------------------

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9

# Sequence-model defaults
GRUD_MAX_HOURS = 168  # 7 days primary; 336 (14 d) as sensitivity
HAWKES_MAX_EVENTS = 1024
PREDICTION_OFFSET_HOURS = 24  # features used: [intime, intime + 24 h]; predict from then


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def hosp_path(name: str) -> Path:
    """Return the path to a hosp module CSV.GZ."""
    return MIMIC_HOSP / f"{name}.csv.gz"


def icu_path(name: str) -> Path:
    """Return the path to an icu module CSV.GZ."""
    return MIMIC_ICU / f"{name}.csv.gz"


def assert_files_present(paths: Iterable[Path]) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "MIMIC files missing:\n" + "\n".join(str(p) for p in missing)
        )


def validate_cancer_strata() -> None:
    """Sanity-check that no ICD prefix appears in more than one cancer stratum.

    Catches refactor mistakes early; raises ValueError on collision.
    """
    seen_v9: dict[str, str] = {}
    seen_v10: dict[str, str] = {}
    for stratum in CANCER_STRATA:
        for p in stratum.icd9_prefixes:
            if p in seen_v9 and seen_v9[p] != stratum.name:
                raise ValueError(
                    f"ICD-9 prefix {p!r} appears in both '{seen_v9[p]}' and '{stratum.name}'"
                )
            seen_v9[p] = stratum.name
        for p in stratum.icd10_prefixes:
            if p in seen_v10 and seen_v10[p] != stratum.name:
                raise ValueError(
                    f"ICD-10 prefix {p!r} appears in both '{seen_v10[p]}' and '{stratum.name}'"
                )
            seen_v10[p] = stratum.name


validate_cancer_strata()
