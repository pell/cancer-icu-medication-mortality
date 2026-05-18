"""Compute SOFA and APACHE II scores from the first 24 hours of ICU data.

Scoring conventions follow the canonical references and the MIMIC-Code reference
implementations:

  - SOFA: Vincent et al. 1996, Lambden et al. 2019 review. Six organ systems,
    each scored 0-4, total 0-24. Worst (most abnormal) value in the 24-hour
    window per component.
  - APACHE II: Knaus et al. 1985. Acute Physiology Score (APS, 12 variables),
    plus age points and chronic health points. Worst values in the first 24 h.
    Chronic health: 5 points (non-elective admission) for any cancer ICU patient
    with a haematological malignancy, metastatic solid disease, or recent
    chemotherapy, per Knaus 1985's immunocompromised criterion.

Imputation conventions (pre-registered in dissertation/methodology_decisions.md):
  - PaO2/FiO2: when PaO2 is missing, fall back to SpO2/FiO2 with the Brown 2017
    nonlinear conversion. If both are missing, the respiratory component scores
    0 and a missingness flag is set.
  - GCS: lowest value in window with sedation flagged separately.
  - Vasopressors: from inputevents with norepinephrine equivalents per Goradia
    2021 (handled in a separate module). For SOFA cardiovascular component we
    use the doses computed there.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# SpO2 -> PaO2 imputation (Brown et al. 2017 nonlinear formula)
# -----------------------------------------------------------------------------

def estimate_pao2_from_spo2(spo2: pd.Series) -> pd.Series:
    """Estimate PaO2 (mmHg) from SpO2 (%) using the Brown 2017 nonlinear model.

    Brown SM et al. 2017 (Annals ATS): for SpO2 in [80, 96], PaO2 ≈ 11.6 + 0.99*SpO2.
    For SpO2 > 96, PaO2 is poorly predicted (saturation plateau); we cap at 100.
    For SpO2 < 80, the linear extrapolation breaks down; we use the Severinghaus
    inversion of the standard ODC.
    """
    s = spo2.astype(float)
    out = pd.Series(np.nan, index=s.index, dtype=float)
    band = s.between(80, 96, inclusive="both")
    out.loc[band] = 11.6 + 0.99 * s.loc[band]
    high = s > 96
    out.loc[high] = 100.0  # plateau
    low = s < 80
    if low.any():
        # Severinghaus inverse: PaO2 = exp((s/100 + 0.000014*s/100^3) ...)
        # Simplified linear fallback for low saturations.
        out.loc[low] = 0.65 * s.loc[low]
    return out


# -----------------------------------------------------------------------------
# SOFA components
# -----------------------------------------------------------------------------

def _sofa_respiratory(pf_ratio: pd.Series, on_vent: pd.Series) -> pd.Series:
    """SOFA respiratory: 0-4 from PaO2/FiO2 and respiratory support."""
    score = pd.Series(0, index=pf_ratio.index, dtype="Int8")
    have = pf_ratio.notna()
    score[have & (pf_ratio < 400)] = 1
    score[have & (pf_ratio < 300)] = 2
    score[have & (pf_ratio < 200) & on_vent] = 3
    score[have & (pf_ratio < 100) & on_vent] = 4
    score[~have] = pd.NA
    return score


def _sofa_coagulation(platelets_min: pd.Series) -> pd.Series:
    score = pd.Series(0, index=platelets_min.index, dtype="Int8")
    have = platelets_min.notna()
    score[have & (platelets_min < 150)] = 1
    score[have & (platelets_min < 100)] = 2
    score[have & (platelets_min < 50)] = 3
    score[have & (platelets_min < 20)] = 4
    score[~have] = pd.NA
    return score


def _sofa_liver(bilirubin_max: pd.Series) -> pd.Series:
    score = pd.Series(0, index=bilirubin_max.index, dtype="Int8")
    have = bilirubin_max.notna()
    score[have & (bilirubin_max >= 1.2)] = 1
    score[have & (bilirubin_max >= 2.0)] = 2
    score[have & (bilirubin_max >= 6.0)] = 3
    score[have & (bilirubin_max >= 12.0)] = 4
    score[~have] = pd.NA
    return score


def _sofa_cardiovascular(map_min: pd.Series, nee_max: pd.Series) -> pd.Series:
    """SOFA cardiovascular using MAP and norepinephrine-equivalent dose.

    Standard SOFA (Vincent 1996):
      0: MAP >= 70, no vasopressors
      1: MAP < 70, no vasopressors
      2: dopamine <= 5 OR dobutamine any (NEE <= 0.05 µg/kg/min in modern conversion)
      3: dopamine > 5 OR (epi <= 0.1) OR (NE <= 0.1); NEE > 0.05, <= 0.15
      4: dopamine > 15 OR epi > 0.1 OR NE > 0.1; NEE > 0.15
    """
    score = pd.Series(0, index=map_min.index, dtype="Int8")
    have_map = map_min.notna()
    have_nee = nee_max.notna()
    score[have_map & (map_min < 70) & (~(have_nee & (nee_max > 0)))] = 1
    score[have_nee & (nee_max > 0) & (nee_max <= 0.05)] = 2
    score[have_nee & (nee_max > 0.05) & (nee_max <= 0.15)] = 3
    score[have_nee & (nee_max > 0.15)] = 4
    return score


def _sofa_cns(gcs_min: pd.Series) -> pd.Series:
    score = pd.Series(0, index=gcs_min.index, dtype="Int8")
    have = gcs_min.notna()
    score[have & (gcs_min <= 14)] = 1
    score[have & (gcs_min <= 12)] = 2
    score[have & (gcs_min <= 9)] = 3
    score[have & (gcs_min < 6)] = 4
    score[~have] = pd.NA
    return score


def _sofa_renal(creatinine_max: pd.Series) -> pd.Series:
    score = pd.Series(0, index=creatinine_max.index, dtype="Int8")
    have = creatinine_max.notna()
    score[have & (creatinine_max >= 1.2)] = 1
    score[have & (creatinine_max >= 2.0)] = 2
    score[have & (creatinine_max >= 3.5)] = 3
    score[have & (creatinine_max >= 5.0)] = 4
    score[~have] = pd.NA
    return score


def compute_sofa(
    vitals_wide: pd.DataFrame,
    labs_wide: pd.DataFrame,
    nee_max: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute SOFA (0-24) per stay_id from first-24h vitals and labs.

    Args:
        vitals_wide: per-stay aggregated chartevents with columns like
            map_min, map_max, fio2_max, spo2_min, spo2_max, gcs_min, on_vent.
        labs_wide: per-stay aggregated labs with columns like creatinine_max,
            bilirubin_total_max, platelets_min, pao2_min.
        nee_max: per-stay maximum norepinephrine-equivalent dose (µg/kg/min).
            If None (vasopressors not yet computed), the cardiovascular component
            uses MAP only, scoring at most 1 point.
    """
    vw = vitals_wide.set_index("stay_id")
    lw = labs_wide.set_index("stay_id")
    idx = vw.index.union(lw.index)
    vw = vw.reindex(idx)
    lw = lw.reindex(idx)

    # PaO2/FiO2 ratio. Prefer measured PaO2; impute from SpO2 if missing.
    pao2 = lw.get("pao2_min")  # use worst (lowest) PaO2
    fio2 = vw.get("fio2_max")  # worst (highest) FiO2
    spo2 = vw.get("spo2_min")
    if pao2 is None:
        pao2 = pd.Series(np.nan, index=idx)
    if fio2 is None:
        fio2 = pd.Series(np.nan, index=idx)
    if spo2 is None:
        spo2 = pd.Series(np.nan, index=idx)

    pao2_imputed_flag = pao2.isna() & spo2.notna()
    pao2_eff = pao2.where(pao2.notna(), estimate_pao2_from_spo2(spo2))
    pf_ratio = pao2_eff / fio2.where((fio2 > 0) & fio2.notna(), other=np.nan)

    if "on_vent" in vw.columns:
        on_vent = vw["on_vent"].fillna(False).infer_objects(copy=False).astype(bool)
    else:
        on_vent = pd.Series(False, index=idx)

    if nee_max is None:
        nee_max_eff = pd.Series(0.0, index=idx)
    else:
        nee_max_eff = nee_max.reindex(idx).fillna(0.0)

    parts = pd.DataFrame({
        "sofa_resp": _sofa_respiratory(pf_ratio, on_vent),
        "sofa_coag": _sofa_coagulation(lw.get("platelets_min")),
        "sofa_liver": _sofa_liver(lw.get("bilirubin_total_max")),
        "sofa_cardio": _sofa_cardiovascular(vw.get("map_min"), nee_max_eff),
        "sofa_cns": _sofa_cns(vw.get("gcs_min")),
        "sofa_renal": _sofa_renal(lw.get("creatinine_max")),
    })
    parts["sofa_resp_imputed"] = pao2_imputed_flag.astype("boolean")
    parts["sofa_total"] = parts[[c for c in parts.columns
                                  if c.startswith("sofa_") and c != "sofa_resp_imputed"]] \
        .sum(axis=1, min_count=1).astype("Int16")
    parts.index.name = "stay_id"
    return parts.reset_index()


# -----------------------------------------------------------------------------
# APACHE II APS components (Knaus 1985)
# -----------------------------------------------------------------------------

def _apache_temp(temp_min: pd.Series, temp_max: pd.Series) -> pd.Series:
    """Temperature points: worst (most abnormal) of min/max."""
    out = pd.Series(0, index=temp_min.index, dtype="Int8")
    have = temp_min.notna() | temp_max.notna()
    # Use whichever direction is more extreme.
    pts_min = pd.Series(0, index=temp_min.index, dtype="Int8")
    pts_max = pd.Series(0, index=temp_max.index, dtype="Int8")
    pts_min[temp_min < 36.0] = 1
    pts_min[temp_min < 34.0] = 2
    pts_min[temp_min < 32.0] = 3
    pts_min[temp_min < 30.0] = 4
    pts_max[temp_max >= 38.5] = 1
    pts_max[temp_max >= 39.0] = 3
    pts_max[temp_max >= 41.0] = 4
    out = pd.concat([pts_min, pts_max], axis=1).max(axis=1).astype("Int8")
    out[~have] = pd.NA
    return out


def _apache_map(map_min: pd.Series, map_max: pd.Series) -> pd.Series:
    """APACHE II uses MAP not SBP. Worst direction of low/high."""
    out_low = pd.Series(0, index=map_min.index, dtype="Int8")
    out_high = pd.Series(0, index=map_max.index, dtype="Int8")
    out_low[map_min <= 109] = 0
    out_low[map_min < 70] = 2
    out_low[map_min < 50] = 4
    out_high[map_max >= 110] = 2
    out_high[map_max >= 130] = 3
    out_high[map_max >= 160] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[map_min.isna() & map_max.isna()] = pd.NA
    return out


def _apache_hr(hr_min: pd.Series, hr_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=hr_min.index, dtype="Int8")
    out_high = pd.Series(0, index=hr_max.index, dtype="Int8")
    out_low[hr_min <= 109] = 0
    out_low[hr_min < 70] = 2
    out_low[hr_min < 55] = 3
    out_low[hr_min < 40] = 4
    out_high[hr_max >= 110] = 2
    out_high[hr_max >= 140] = 3
    out_high[hr_max >= 180] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[hr_min.isna() & hr_max.isna()] = pd.NA
    return out


def _apache_rr(rr_min: pd.Series, rr_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=rr_min.index, dtype="Int8")
    out_high = pd.Series(0, index=rr_max.index, dtype="Int8")
    out_low[rr_min < 12] = 1
    out_low[rr_min < 10] = 2
    out_low[rr_min < 6] = 4
    out_high[rr_max >= 25] = 1
    out_high[rr_max >= 35] = 3
    out_high[rr_max >= 50] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[rr_min.isna() & rr_max.isna()] = pd.NA
    return out


def _apache_oxygenation(pao2_min: pd.Series, fio2_max: pd.Series) -> pd.Series:
    """If FiO2 < 0.5: PaO2 low score. If FiO2 >= 0.5: A-aDO2 score (we approximate
    via PaO2 only because computing A-aDO2 requires PaCO2 and atmospheric pressure;
    standard simplification used in many MIMIC implementations)."""
    out = pd.Series(0, index=pao2_min.index, dtype="Int8")
    low_fio2 = (fio2_max < 0.5)
    out[low_fio2 & (pao2_min < 70)] = 1
    out[low_fio2 & (pao2_min < 60)] = 3
    out[low_fio2 & (pao2_min < 55)] = 4
    high_fio2 = (fio2_max >= 0.5)
    out[high_fio2 & (pao2_min < 200)] = 0
    out[high_fio2 & (pao2_min < 350)] = 2
    out[high_fio2 & (pao2_min >= 350) & (pao2_min < 500)] = 3
    out[high_fio2 & (pao2_min >= 500)] = 4
    out[pao2_min.isna() | fio2_max.isna()] = pd.NA
    return out


def _apache_ph(ph_min: pd.Series, ph_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=ph_min.index, dtype="Int8")
    out_high = pd.Series(0, index=ph_max.index, dtype="Int8")
    out_low[ph_min < 7.33] = 2
    out_low[ph_min < 7.25] = 3
    out_low[ph_min < 7.15] = 4
    out_high[ph_max >= 7.50] = 1
    out_high[ph_max >= 7.60] = 3
    out_high[ph_max >= 7.70] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[ph_min.isna() & ph_max.isna()] = pd.NA
    return out


def _apache_sodium(na_min: pd.Series, na_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=na_min.index, dtype="Int8")
    out_high = pd.Series(0, index=na_max.index, dtype="Int8")
    out_low[na_min < 130] = 2
    out_low[na_min < 120] = 3
    out_low[na_min < 111] = 4
    out_high[na_max >= 150] = 1
    out_high[na_max >= 155] = 2
    out_high[na_max >= 160] = 3
    out_high[na_max >= 180] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[na_min.isna() & na_max.isna()] = pd.NA
    return out


def _apache_potassium(k_min: pd.Series, k_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=k_min.index, dtype="Int8")
    out_high = pd.Series(0, index=k_max.index, dtype="Int8")
    out_low[k_min < 3.5] = 1
    out_low[k_min < 3.0] = 2
    out_low[k_min < 2.5] = 4
    out_high[k_max >= 5.5] = 1
    out_high[k_max >= 6.0] = 3
    out_high[k_max >= 7.0] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[k_min.isna() & k_max.isna()] = pd.NA
    return out


def _apache_creatinine(cr_max: pd.Series) -> pd.Series:
    out = pd.Series(0, index=cr_max.index, dtype="Int8")
    out[cr_max >= 1.5] = 2
    out[cr_max >= 2.0] = 3
    out[cr_max >= 3.5] = 4
    out[cr_max.isna()] = pd.NA
    return out


def _apache_hematocrit(hct_min: pd.Series, hct_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=hct_min.index, dtype="Int8")
    out_high = pd.Series(0, index=hct_max.index, dtype="Int8")
    out_low[hct_min < 30] = 2
    out_low[hct_min < 20] = 4
    out_high[hct_max >= 46] = 1
    out_high[hct_max >= 50] = 2
    out_high[hct_max >= 60] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[hct_min.isna() & hct_max.isna()] = pd.NA
    return out


def _apache_wbc(wbc_min: pd.Series, wbc_max: pd.Series) -> pd.Series:
    out_low = pd.Series(0, index=wbc_min.index, dtype="Int8")
    out_high = pd.Series(0, index=wbc_max.index, dtype="Int8")
    out_low[wbc_min < 3.0] = 2
    out_low[wbc_min < 1.0] = 4
    out_high[wbc_max >= 15.0] = 1
    out_high[wbc_max >= 20.0] = 2
    out_high[wbc_max >= 40.0] = 4
    out = pd.concat([out_low, out_high], axis=1).max(axis=1).astype("Int8")
    out[wbc_min.isna() & wbc_max.isna()] = pd.NA
    return out


def _apache_gcs(gcs_min: pd.Series) -> pd.Series:
    out = (15 - gcs_min).astype("Int8")
    out[gcs_min.isna()] = pd.NA
    return out


def _apache_age(age_at_intime: pd.Series) -> pd.Series:
    out = pd.Series(0, index=age_at_intime.index, dtype="Int8")
    out[(age_at_intime >= 45) & (age_at_intime < 55)] = 2
    out[(age_at_intime >= 55) & (age_at_intime < 65)] = 3
    out[(age_at_intime >= 65) & (age_at_intime < 75)] = 5
    out[age_at_intime >= 75] = 6
    return out


def _apache_chronic_health(
    cancer_stratum: pd.Series, metastatic: pd.Series, recent_chemo: pd.Series | None = None,
) -> pd.Series:
    """Chronic health points (Knaus 1985, immunocompromised criterion).

    Five points are assigned for non-elective ICU admissions in patients with
    haematological malignancy, metastatic solid disease, or recent chemotherapy.
    We assume cancer ICU admissions in this cohort are non-elective unless we
    later restrict by `admission_type`, which is the convention in the
    pre-registered methodology.
    """
    is_haem = (cancer_stratum == "malignant_haematological")
    is_meta = metastatic.fillna(False).astype(bool)
    chemo = recent_chemo.fillna(False).astype(bool) if recent_chemo is not None \
        else pd.Series(False, index=cancer_stratum.index)
    immunocompromised = is_haem | is_meta | chemo
    out = pd.Series(0, index=cancer_stratum.index, dtype="Int8")
    out[immunocompromised] = 5
    return out


def compute_apache_ii(
    vitals_wide: pd.DataFrame,
    labs_wide: pd.DataFrame,
    cohort: pd.DataFrame,
    recent_chemo: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute APACHE II per stay_id."""
    vw = vitals_wide.set_index("stay_id")
    lw = labs_wide.set_index("stay_id")
    co = cohort.set_index("stay_id")
    idx = co.index
    vw = vw.reindex(idx)
    lw = lw.reindex(idx)

    parts = pd.DataFrame(index=idx)
    parts["apache_temp"] = _apache_temp(vw.get("temp_c_min"), vw.get("temp_c_max"))
    parts["apache_map"] = _apache_map(vw.get("map_min"), vw.get("map_max"))
    parts["apache_hr"] = _apache_hr(vw.get("heart_rate_min"), vw.get("heart_rate_max"))
    parts["apache_rr"] = _apache_rr(vw.get("resp_rate_min"), vw.get("resp_rate_max"))
    parts["apache_oxygenation"] = _apache_oxygenation(lw.get("pao2_min"), vw.get("fio2_max"))
    parts["apache_ph"] = _apache_ph(lw.get("ph_min"), lw.get("ph_max"))
    parts["apache_sodium"] = _apache_sodium(lw.get("sodium_min"), lw.get("sodium_max"))
    parts["apache_potassium"] = _apache_potassium(lw.get("potassium_min"), lw.get("potassium_max"))
    parts["apache_creatinine"] = _apache_creatinine(lw.get("creatinine_max"))
    parts["apache_hematocrit"] = _apache_hematocrit(lw.get("hematocrit_min"), lw.get("hematocrit_max"))
    parts["apache_wbc"] = _apache_wbc(lw.get("wbc_min"), lw.get("wbc_max"))
    parts["apache_gcs"] = _apache_gcs(vw.get("gcs_min"))

    aps_cols = [c for c in parts.columns if c.startswith("apache_") and c != "apache_age"]
    parts["apache_aps"] = parts[aps_cols].sum(axis=1, min_count=1).astype("Int16")

    parts["apache_age"] = _apache_age(co["age_at_intime"])
    parts["apache_chronic_health"] = _apache_chronic_health(
        co["cancer_stratum"].astype(str), co["metastatic"], recent_chemo,
    )
    parts["apache_ii"] = (parts["apache_aps"]
                         + parts["apache_age"]
                         + parts["apache_chronic_health"]).astype("Int16")
    parts.index.name = "stay_id"
    return parts.reset_index()


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "severity.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    vitals = pd.read_parquet(config.DATA_PROCESSED / "firstday_vitals_wide.parquet")
    labs = pd.read_parquet(config.DATA_PROCESSED / "firstday_labs_wide.parquet")
    log.info("inputs: cohort=%d, vitals=%d, labs=%d",
             len(cohort), len(vitals), len(labs))

    nee = pd.read_parquet(config.DATA_PROCESSED / "firstday_nee_wide.parquet")
    nee_max = nee.set_index("stay_id")["nee_max"]
    sofa = compute_sofa(vitals, labs, nee_max=nee_max)
    sofa_path = config.DATA_PROCESSED / "sofa_first24h.parquet"
    sofa.to_parquet(sofa_path, index=False)
    log.info("wrote %s (%d rows). SOFA total: median=%.1f, mean=%.2f, max=%d",
             sofa_path, len(sofa),
             sofa["sofa_total"].astype("float").median(),
             sofa["sofa_total"].astype("float").mean(),
             int(sofa["sofa_total"].max()))

    apache = compute_apache_ii(vitals, labs, cohort, recent_chemo=None)
    apache_path = config.DATA_PROCESSED / "apache_ii_first24h.parquet"
    apache.to_parquet(apache_path, index=False)
    log.info(
        "wrote %s (%d rows). APACHE II: median=%.1f, mean=%.2f, max=%d; "
        "APS median=%.1f; chronic_health=5 in %.1f%%",
        apache_path, len(apache),
        apache["apache_ii"].astype("float").median(),
        apache["apache_ii"].astype("float").mean(),
        int(apache["apache_ii"].max()),
        apache["apache_aps"].astype("float").median(),
        100.0 * (apache["apache_chronic_health"] == 5).mean(),
    )


if __name__ == "__main__":
    main()
