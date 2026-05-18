"""Charlson Comorbidity Index computation, ported from the MIMIC-Code SQL.

Reference: Quan H, Sundararajan V, Halfon P, et al. (2005) Coding algorithms for
defining comorbidities in ICD-9-CM and ICD-10 administrative data. Med Care
43(11): 1130-9. The conditions and ICD prefix lists are taken verbatim from
`external/mimic-code/mimic-iv/concepts_postgres/comorbidity/charlson.sql`.

Weights are from Charlson 1987, with the standard MAX-style tie-breaks in the
final formula (mild vs severe liver, diabetes with vs without complications,
any malignancy vs metastatic solid tumour). The age component is the 1994
Charlson update, computed separately so it can be excluded if the analysis
already adjusts for age.

For this dissertation's cancer cohort, every patient by construction has at
least one cancer code, so the malignant_cancer / metastatic_solid_tumor terms
add a constant baseline. We therefore additionally produce a `_no_cancer`
score that drops those two terms and only counts the other 15 comorbidities.
"""
from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Condition definitions (Quan 2005 ICD prefix lists)
# Each entry is a list of (prefix_length, code_set) tuples; a code matches the
# condition iff `code[:prefix_length] in code_set` for any tuple.
# -----------------------------------------------------------------------------

ICD9 = "9"
ICD10 = "10"

CONDITIONS: dict[str, dict[str, list[tuple[int, frozenset[str]]]]] = {
    # Myocardial infarction
    "myocardial_infarct": {
        ICD9: [(3, frozenset({"410", "412"}))],
        ICD10: [(3, frozenset({"I21", "I22"})), (4, frozenset({"I252"}))],
    },
    # Congestive heart failure
    "congestive_heart_failure": {
        ICD9: [
            (3, frozenset({"428"})),
            (5, frozenset({"39891", "40201", "40211", "40291",
                           "40401", "40403", "40411", "40413", "40491", "40493"})),
            # 4254-4259
            (4, frozenset({f"425{i}" for i in range(4, 10)})),
        ],
        ICD10: [
            (3, frozenset({"I43", "I50"})),
            (4, frozenset({"I099", "I110", "I130", "I132", "I255",
                           "I420", "I425", "I426", "I427", "I428", "I429", "P290"})),
        ],
    },
    # Peripheral vascular disease
    "peripheral_vascular_disease": {
        ICD9: [
            (3, frozenset({"440", "441"})),
            (4, frozenset({"0930", "4373", "4471", "5571", "5579", "V434"})),
            # 4431-4439
            (4, frozenset({f"443{i}" for i in range(1, 10)})),
        ],
        ICD10: [
            (3, frozenset({"I70", "I71"})),
            (4, frozenset({"I731", "I738", "I739", "I771", "I790", "I792",
                           "K551", "K558", "K559", "Z958", "Z959"})),
        ],
    },
    # Cerebrovascular disease
    "cerebrovascular_disease": {
        ICD9: [
            # 430-438
            (3, frozenset({str(i) for i in range(430, 439)})),
            (5, frozenset({"36234"})),
        ],
        ICD10: [
            (3, frozenset({"G45", "G46"})),
            # I60-I69
            (3, frozenset({f"I{i:02d}" for i in range(60, 70)})),
            (4, frozenset({"H340"})),
        ],
    },
    # Dementia
    "dementia": {
        ICD9: [
            (3, frozenset({"290"})),
            (4, frozenset({"2941", "3312"})),
        ],
        ICD10: [
            (3, frozenset({"F00", "F01", "F02", "F03", "G30"})),
            (4, frozenset({"F051", "G311"})),
        ],
    },
    # Chronic pulmonary disease
    "chronic_pulmonary_disease": {
        ICD9: [
            # 490-505
            (3, frozenset({str(i) for i in range(490, 506)})),
            (4, frozenset({"4168", "4169", "5064", "5081", "5088"})),
        ],
        ICD10: [
            # J40-J47
            (3, frozenset({f"J{i:02d}" for i in range(40, 48)})),
            # J60-J67
            (3, frozenset({f"J{i:02d}" for i in range(60, 68)})),
            (4, frozenset({"I278", "I279", "J684", "J701", "J703"})),
        ],
    },
    # Rheumatic disease
    "rheumatic_disease": {
        ICD9: [
            (3, frozenset({"725"})),
            (4, frozenset({"4465",
                           "7100", "7101", "7102", "7103", "7104",
                           "7140", "7141", "7142", "7148"})),
        ],
        ICD10: [
            (3, frozenset({"M05", "M06", "M32", "M33", "M34"})),
            (4, frozenset({"M315", "M351", "M353", "M360"})),
        ],
    },
    # Peptic ulcer disease
    "peptic_ulcer_disease": {
        ICD9: [(3, frozenset({"531", "532", "533", "534"}))],
        ICD10: [(3, frozenset({"K25", "K26", "K27", "K28"}))],
    },
    # Mild liver disease
    "mild_liver_disease": {
        ICD9: [
            (3, frozenset({"570", "571"})),
            (4, frozenset({"0706", "0709", "5733", "5734", "5738", "5739", "V427"})),
            (5, frozenset({"07022", "07023", "07032", "07033", "07044", "07054"})),
        ],
        ICD10: [
            (3, frozenset({"B18", "K73", "K74"})),
            (4, frozenset({"K700", "K701", "K702", "K703", "K709",
                           "K713", "K714", "K715", "K717",
                           "K760", "K762", "K763", "K764", "K768", "K769", "Z944"})),
        ],
    },
    # Diabetes without chronic complication
    "diabetes_without_cc": {
        ICD9: [(4, frozenset({"2500", "2501", "2502", "2503", "2508", "2509"}))],
        ICD10: [(4, frozenset({
            "E100", "E101", "E106", "E108", "E109",
            "E110", "E111", "E116", "E118", "E119",
            "E120", "E121", "E126", "E128", "E129",
            "E130", "E131", "E136", "E138", "E139",
            "E140", "E141", "E146", "E148", "E149",
        }))],
    },
    # Diabetes with chronic complication
    "diabetes_with_cc": {
        ICD9: [(4, frozenset({"2504", "2505", "2506", "2507"}))],
        ICD10: [(4, frozenset({
            "E102", "E103", "E104", "E105", "E107",
            "E112", "E113", "E114", "E115", "E117",
            "E122", "E123", "E124", "E125", "E127",
            "E132", "E133", "E134", "E135", "E137",
            "E142", "E143", "E144", "E145", "E147",
        }))],
    },
    # Hemiplegia or paraplegia
    "paraplegia": {
        ICD9: [
            (3, frozenset({"342", "343"})),
            (4, frozenset({"3341",
                           "3440", "3441", "3442", "3443", "3444", "3445", "3446", "3449"})),
        ],
        ICD10: [
            (3, frozenset({"G81", "G82"})),
            (4, frozenset({"G041", "G114",
                           "G801", "G802",
                           "G830", "G831", "G832", "G833", "G834", "G839"})),
        ],
    },
    # Renal disease
    "renal_disease": {
        ICD9: [
            (3, frozenset({"582", "585", "586", "V56"})),
            (4, frozenset({"5880", "V420", "V451"})),
            # 5830-5837
            (4, frozenset({f"583{i}" for i in range(0, 8)})),
            (5, frozenset({"40301", "40311", "40391",
                           "40402", "40403", "40412", "40413", "40492", "40493"})),
        ],
        ICD10: [
            (3, frozenset({"N18", "N19"})),
            (4, frozenset({"I120", "I131",
                           "N032", "N033", "N034", "N035", "N036", "N037",
                           "N052", "N053", "N054", "N055", "N056", "N057",
                           "N250", "Z490", "Z491", "Z492", "Z940", "Z992"})),
        ],
    },
    # Any malignancy (except non-melanoma skin)
    "malignant_cancer": {
        ICD9: [
            # 140-172
            (3, frozenset({str(i) for i in range(140, 173)})),
            # 1740-1958
            (4, frozenset({f"{p}{s}" for p in range(174, 196) for s in range(0, 10)}
                          | {f"195{s}" for s in range(0, 9)})),
            # 200-208
            (3, frozenset({str(i) for i in range(200, 209)})),
            (4, frozenset({"2386"})),
        ],
        ICD10: [
            (3, frozenset({"C43", "C88"})),
            # C00-C26
            (3, frozenset({f"C{i:02d}" for i in range(0, 27)})),
            # C30-C34
            (3, frozenset({f"C{i:02d}" for i in range(30, 35)})),
            # C37-C41
            (3, frozenset({f"C{i:02d}" for i in range(37, 42)})),
            # C45-C58
            (3, frozenset({f"C{i:02d}" for i in range(45, 59)})),
            # C60-C76
            (3, frozenset({f"C{i:02d}" for i in range(60, 77)})),
            # C81-C85
            (3, frozenset({f"C{i:02d}" for i in range(81, 86)})),
            # C90-C97
            (3, frozenset({f"C{i:02d}" for i in range(90, 98)})),
        ],
    },
    # Moderate or severe liver disease
    "severe_liver_disease": {
        ICD9: [
            (4, frozenset({"4560", "4561", "4562"})),
            # 5722-5728
            (4, frozenset({f"572{i}" for i in range(2, 9)})),
        ],
        ICD10: [(4, frozenset({"I850", "I859", "I864", "I982",
                               "K704", "K711", "K721", "K729",
                               "K765", "K766", "K767"}))],
    },
    # Metastatic solid tumour
    "metastatic_solid_tumor": {
        ICD9: [(3, frozenset({"196", "197", "198", "199"}))],
        ICD10: [(3, frozenset({"C77", "C78", "C79", "C80"}))],
    },
    # AIDS/HIV
    "aids": {
        ICD9: [(3, frozenset({"042", "043", "044"}))],
        ICD10: [(3, frozenset({"B20", "B21", "B22", "B24"}))],
    },
}


# All Charlson condition flags, in the order used by the score computation.
CONDITION_NAMES: tuple[str, ...] = tuple(CONDITIONS.keys())


# -----------------------------------------------------------------------------
# Per-row classification
# -----------------------------------------------------------------------------

def _flags_for_codes(codes: pd.Series, version: pd.Series) -> pd.DataFrame:
    """Return a DataFrame of bool flags, one column per Charlson condition."""
    is_v9 = (version == 9).to_numpy()
    is_v10 = (version == 10).to_numpy()
    flags = {name: np.zeros(len(codes), dtype=bool) for name in CONDITION_NAMES}

    # Pre-compute slice lookups by length to avoid recomputing for each condition.
    # We build a dict slice_cache[length] -> array of code[:length].
    code_arr = codes.astype(str).to_numpy()
    needed_lengths: set[int] = set()
    for cond in CONDITIONS.values():
        for v in cond.values():
            for plen, _ in v:
                needed_lengths.add(plen)
    slice_cache: dict[int, np.ndarray] = {}
    for plen in needed_lengths:
        # numpy str_ slicing on object arrays is not vectorised; pandas string ops are faster.
        slice_cache[plen] = pd.Series(code_arr).str.slice(0, plen).to_numpy()

    for name, by_version in CONDITIONS.items():
        out = flags[name]
        for ver_str, rules in by_version.items():
            ver_mask = is_v9 if ver_str == ICD9 else is_v10
            for plen, code_set in rules:
                sliced = slice_cache[plen]
                out |= ver_mask & np.isin(sliced, np.fromiter(code_set, dtype="U" + str(plen)))
        flags[name] = out
    return pd.DataFrame(flags)


# -----------------------------------------------------------------------------
# Aggregate to subject and compute score
# -----------------------------------------------------------------------------

def compute_charlson(
    diagnoses: pd.DataFrame,
    admissions: pd.DataFrame,
    eligible_subjects: pd.DataFrame,
    age_series: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute Charlson per subject_id, using diagnoses from admissions whose
    `admittime <= index_admittime`. The eligibility window prevents leakage
    from admissions that happen after the index ICU admission.

    Args:
        diagnoses: hosp/diagnoses_icd, with at least subject_id, hadm_id,
            icd_code, icd_version columns.
        admissions: hosp/admissions, with at least subject_id, hadm_id,
            admittime columns.
        eligible_subjects: DataFrame with at least subject_id and
            index_admittime columns. Subjects not in this DataFrame are dropped.
        age_series: optional Series indexed by subject_id giving the patient's
            age at the index ICU admission. Used to compute the age component
            of the Charlson score (1994 update). If omitted, age_score is set
            to 0 and only the comorbidity component is reported.

    Returns:
        DataFrame indexed by subject_id with one column per Charlson condition
        flag (Int8 0/1) plus the score components.
    """
    log.info("computing Charlson flags for %d diagnosis rows", len(diagnoses))
    flags = _flags_for_codes(diagnoses["icd_code"], diagnoses["icd_version"])

    flags = flags.assign(
        subject_id=diagnoses["subject_id"].to_numpy(),
        hadm_id=diagnoses["hadm_id"].to_numpy(),
    )

    flags = flags.merge(
        admissions[["hadm_id", "admittime"]],
        on="hadm_id",
        how="left",
    )
    flags = flags.merge(
        eligible_subjects[["subject_id", "index_admittime"]],
        on="subject_id",
        how="inner",
    )
    eligible_mask = flags["admittime"] <= flags["index_admittime"]
    eligible = flags[eligible_mask]
    log.info(
        "%d eligible diagnosis rows across %d eligible subjects",
        len(eligible), eligible["subject_id"].nunique(),
    )

    per_subject = (
        eligible.groupby("subject_id")[list(CONDITION_NAMES)]
        .max()
        .astype(np.int8)
    )

    score = pd.DataFrame(index=per_subject.index)

    # Score components, following Charlson 1987 with the standard SQL-style
    # MAX tie-breaks: take whichever liver / diabetes / cancer term is larger.
    score["charlson_mi"] = per_subject["myocardial_infarct"]
    score["charlson_chf"] = per_subject["congestive_heart_failure"]
    score["charlson_pvd"] = per_subject["peripheral_vascular_disease"]
    score["charlson_cerebrovascular"] = per_subject["cerebrovascular_disease"]
    score["charlson_dementia"] = per_subject["dementia"]
    score["charlson_pulm"] = per_subject["chronic_pulmonary_disease"]
    score["charlson_rheum"] = per_subject["rheumatic_disease"]
    score["charlson_pud"] = per_subject["peptic_ulcer_disease"]
    score["charlson_liver"] = np.maximum(per_subject["mild_liver_disease"],
                                          3 * per_subject["severe_liver_disease"]).astype(np.int8)
    score["charlson_diabetes"] = np.maximum(per_subject["diabetes_without_cc"],
                                             2 * per_subject["diabetes_with_cc"]).astype(np.int8)
    score["charlson_paraplegia"] = (2 * per_subject["paraplegia"]).astype(np.int8)
    score["charlson_renal"] = (2 * per_subject["renal_disease"]).astype(np.int8)
    score["charlson_cancer"] = np.maximum(2 * per_subject["malignant_cancer"],
                                           6 * per_subject["metastatic_solid_tumor"]).astype(np.int8)
    score["charlson_aids"] = (6 * per_subject["aids"]).astype(np.int8)

    # Age component (Charlson 1994). 1 point per decade above 40, capped at +4.
    if age_series is not None:
        ages = age_series.reindex(per_subject.index)
        age_score = np.select(
            [ages <= 50, ages <= 60, ages <= 70, ages <= 80],
            [0, 1, 2, 3],
            default=4,
        ).astype(np.int8)
        score["charlson_age_score"] = pd.Series(age_score, index=per_subject.index)
    else:
        score["charlson_age_score"] = np.int8(0)

    comorbidity_cols = [c for c in score.columns
                        if c not in ("charlson_age_score", "charlson_cancer")]
    score["charlson_score_no_cancer"] = score[comorbidity_cols].sum(axis=1).astype(np.int16)
    score["charlson_score"] = (score["charlson_score_no_cancer"]
                                + score["charlson_cancer"]).astype(np.int16)
    score["charlson_score_with_age"] = (score["charlson_score"]
                                         + score["charlson_age_score"]).astype(np.int16)

    out = pd.concat([per_subject, score], axis=1).reset_index()
    return out


def main() -> None:
    """CLI: compute Charlson for the cohort and save to data/processed."""
    import logging
    from disser import config
    from disser.cohort import load_tables

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "comorbidity.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    log.info("loaded cohort: %d patients", len(cohort))

    tables = load_tables()
    age_series = pd.Series(
        cohort["age_at_intime_frac"].to_numpy(),
        index=cohort["subject_id"].to_numpy(),
    )

    eligible = cohort[["subject_id", "index_admittime"]].copy()
    charlson = compute_charlson(
        diagnoses=tables["diagnoses"],
        admissions=tables["admissions"],
        eligible_subjects=eligible,
        age_series=age_series,
    )

    out_path = config.DATA_PROCESSED / "charlson.parquet"
    charlson.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d cols)", out_path, len(charlson), charlson.shape[1])
    log.info(
        "score summary: median=%.1f IQR=[%.0f, %.0f] max=%d, "
        "no-cancer median=%.1f, with-age median=%.1f",
        charlson["charlson_score"].median(),
        charlson["charlson_score"].quantile(0.25),
        charlson["charlson_score"].quantile(0.75),
        int(charlson["charlson_score"].max()),
        charlson["charlson_score_no_cancer"].median(),
        charlson["charlson_score_with_age"].median(),
    )

    # Per-condition prevalence
    prev = pd.DataFrame({
        "condition": list(CONDITION_NAMES),
        "n": [int(charlson[c].sum()) for c in CONDITION_NAMES],
        "pct": [float(charlson[c].mean()) for c in CONDITION_NAMES],
    }).sort_values("n", ascending=False)
    prev_path = config.RESULTS_DIR / "charlson_prevalence.csv"
    prev.to_csv(prev_path, index=False)
    log.info("wrote %s\n%s", prev_path, prev.to_string(index=False))


if __name__ == "__main__":
    main()
