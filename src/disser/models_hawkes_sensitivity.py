"""Sensitivity analysis: re-train the Transformer Hawkes at max_events in
{256, 512, 1024} and report Antolini C plus 1-year AUROC for each.

The dissertation's primary Hawkes result uses max_events = 256 (median 138,
p95 256, 22% of training patients truncated). The advisor recommended a
sensitivity at 512 and 1024 to confirm the lift over Cox-static is not an
artefact of truncation choice.

Output: results/hawkes_sensitivity_truncation.csv
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch
from pycox.evaluation import EvalSurv

from disser import config, evaluation
from disser.features import assemble
from disser.models_baseline import HORIZONS
from disser.models_deep import (
    survival_at_horizon, survival_curves_from_logits,
)
from disser.models_hawkes import (
    SENSITIVITY_MAX_EVENTS,
    assemble_event_sequences, fit_hawkes,
    predict_survival,
)

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "hawkes_sensitivity.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fm = assemble(cohort_mode="emar", medication_features=False)
    static_test = fm.X_test.to_numpy().astype(np.float32)

    rows = []
    for max_ev in SENSITIVITY_MAX_EVENTS:
        log.info("=== max_events=%d ===", max_ev)
        config.set_seeds(config.SEED)  # reset for fair comparison
        splits, trunc = assemble_event_sequences(fm, max_events=max_ev)
        model, cuts = fit_hawkes(splits, fm, device)

        surv = predict_survival(
            model, splits["test"]["times"], splits["test"]["marks"],
            splits["test"]["attn"], static_test, device,
        )
        bin_centers = 0.5 * (cuts[:-1] + cuts[1:])
        surv_df = pd.DataFrame(surv.T, index=bin_centers)
        ev = EvalSurv(surv_df, splits["test"]["duration"].astype(float),
                       splits["test"]["event"].astype(int), censor_surv="km")
        antolini = float(ev.concordance_td("antolini"))
        row = {
            "max_events": max_ev,
            "trunc_train": trunc["train"],
            "trunc_val": trunc["val"],
            "trunc_test": trunc["test"],
            "antolini_c": antolini,
        }
        for h in HORIZONS:
            s_h = survival_at_horizon(surv, cuts, h)
            p_h = 1.0 - s_h
            target = f"mortality_{int(h)}d"
            y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
            row[f"auroc_{int(h)}d"] = evaluation.binary_auroc(y_t, p_h)
            row[f"brier_{int(h)}d"] = evaluation.binary_brier(y_t, p_h)
        rows.append(row)
        log.info("max_events=%d -> Antolini=%.4f, AUROC365=%.4f, trunc_train=%d",
                 max_ev, antolini, row["auroc_365d"], trunc["train"])

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "hawkes_sensitivity_truncation.csv"
    df.to_csv(out, index=False)
    log.info("wrote %s\n%s", out, df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
