"""Sensitivity analysis: restrict to malignant cancer cohort (solid + haematological)
and re-run the static-vs-medication-summary Cox comparison plus the Hawkes
evaluation on the eMAR-eligible subset.

This addresses the methodology deviation from the comparator literature
(Soares 2010, Taccone 2009, Puxty 2014), which restricts to malignant codes
only. The user's original choice was to include all neoplasm codes; this
sensitivity table is reported alongside the headline numbers.

Output: results/sensitivity_malignant_cohort.csv
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch

from disser import config, evaluation
from disser.features import assemble
from disser.models_baseline import HORIZONS, _fit_cox, _cox_survival_at
from disser.models_deep import survival_at_horizon
from disser.models_hawkes import (
    MAX_EVENTS, TransformerSurv, assemble_event_sequences,
    predict_survival as predict_hawkes_survival,
)
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)

MALIGNANT_STRATA: tuple[str, ...] = ("malignant_solid", "malignant_haematological")


def _filter_test_to_malignant(fm) -> np.ndarray:
    cohort = pd.read_parquet(config.DATA_PROCESSED / "cohort.parquet")
    test_meta = (
        cohort.set_index("stay_id")
              .loc[fm.y_test["stay_id"].astype("int64").to_numpy()]
              .reset_index()
    )
    return (test_meta["cancer_stratum"].astype(str).isin(MALIGNANT_STRATA)).to_numpy()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "sensitivity_malignant.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use the existing trained models; subset the test predictions only.
    fm_static = assemble(cohort_mode="emar", medication_features=False)
    fm_meds = assemble(cohort_mode="emar", medication_features=True)
    cph_static, _ = _fit_cox(fm_static)
    cph_meds, _ = _fit_cox(fm_meds)

    saved = torch.load(config.MODELS_DIR / "hawkes_emar.pt",
                        map_location=device, weights_only=False)
    n_static = fm_static.X_train.shape[1]
    n_classes = len(_class_names())
    n_bins = saved["state_dict"]["head.4.weight"].shape[0]
    model_h = TransformerSurv(n_classes=n_classes, n_static_features=n_static,
                               n_bins=n_bins).to(device)
    model_h.load_state_dict(saved["state_dict"])
    model_h.eval()
    splits, _ = assemble_event_sequences(fm_static, max_events=MAX_EVENTS)
    static_test_arr = fm_static.X_test.to_numpy().astype(np.float32)
    surv_h = predict_hawkes_survival(
        model_h, splits["test"]["times"], splits["test"]["marks"],
        splits["test"]["attn"], static_test_arr, device,
    )

    mal_mask = _filter_test_to_malignant(fm_static)
    n_total = int(len(mal_mask))
    n_malignant = int(mal_mask.sum())
    log.info("eMAR test: %d patients; malignant subset: %d", n_total, n_malignant)

    rows: list[dict] = []
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm_static.y_test[target], errors="coerce") \
                .to_numpy().astype(float)
        cox_static_p = 1.0 - _cox_survival_at(cph_static, fm_static.X_test, h)
        cox_meds_p = 1.0 - _cox_survival_at(cph_meds, fm_meds.X_test, h)
        hawkes_p = 1.0 - survival_at_horizon(surv_h, saved["cuts"], h)

        for cohort_label, mask in [("full_emar", np.ones_like(mal_mask, dtype=bool)),
                                     ("malignant_only", mal_mask)]:
            y_sub = y_t[mask]
            valid = ~np.isnan(y_sub)
            n_eligible = int(valid.sum())
            n_events = int(np.nansum(y_sub))
            for model_name, prob in [("cox_static", cox_static_p),
                                       ("cox_meds", cox_meds_p),
                                       ("hawkes", hawkes_p)]:
                p_sub = prob[mask]
                auroc = evaluation.binary_auroc(y_sub, p_sub)
                rows.append({
                    "cohort": cohort_label,
                    "horizon_d": int(h),
                    "model": model_name,
                    "n": int(mask.sum()),
                    "n_eligible": n_eligible,
                    "n_events": n_events,
                    "auroc": auroc,
                    "brier": evaluation.binary_brier(y_sub, p_sub),
                })
            # DeLong tests for the three pairs on this subset
            for a, b in [("cox_meds", "cox_static"),
                          ("hawkes", "cox_static"),
                          ("hawkes", "cox_meds")]:
                pa = (cox_meds_p if a == "cox_meds"
                       else hawkes_p if a == "hawkes" else cox_static_p)
                pb = (cox_meds_p if b == "cox_meds"
                       else hawkes_p if b == "hawkes" else cox_static_p)
                res = evaluation.delong_test(y_sub, pa[mask], pb[mask])
                rows.append({
                    "cohort": cohort_label,
                    "horizon_d": int(h),
                    "model": f"DELONG_{a}_minus_{b}",
                    "n": int(mask.sum()),
                    "n_eligible": n_eligible, "n_events": n_events,
                    "auroc": res["diff"],     # store delta for sortability
                    "brier": res["p_two_sided"],  # repurpose column for p
                })

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "sensitivity_malignant_cohort.csv"
    df.to_csv(out, index=False)
    log.info("wrote %s", out)

    # Summary table for log
    main_rows = df[~df["model"].str.startswith("DELONG_")]
    log.info("AUROC table:\n%s",
             main_rows.pivot_table(
                 index=["cohort", "horizon_d"], columns="model", values="auroc"
             ).round(3).to_string())

    delong_rows = df[df["model"].str.startswith("DELONG_")].copy()
    delong_rows["test"] = delong_rows["model"].str.replace("DELONG_", "")
    delong_rows = delong_rows.rename(columns={"auroc": "diff", "brier": "p_two_sided"})
    log.info("DeLong differences (malignant-only vs full eMAR):\n%s",
             delong_rows[["cohort", "horizon_d", "test", "diff", "p_two_sided"]]
             .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
