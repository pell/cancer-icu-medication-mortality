"""Multi-seed training of the Transformer Hawkes model on the MIMIC eMAR
cohort to characterise initialisation variance.

Trains the same architecture as `models_hawkes.py` across N seeds, evaluates
each on the held-out test set, and reports the mean and 95% interval of
Antolini's C-index and per-horizon AUROC.

Output: results/hawkes_multiseed.csv, results/hawkes_multiseed_summary.json
"""
from __future__ import annotations

import json
import logging
import random

import numpy as np
import pandas as pd
import torch

from pycox.evaluation import EvalSurv

from disser import config, evaluation
from disser.features import assemble
from disser.models_baseline import HORIZONS
from disser.models_deep import survival_at_horizon
from disser.models_hawkes import (
    MAX_EVENTS, assemble_event_sequences, fit_hawkes,
    predict_survival as predict_hawkes_survival,
)

log = logging.getLogger(__name__)


SEEDS: tuple[int, ...] = (20260506, 20260507, 1, 7, 42)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "hawkes_multiseed.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm = assemble(cohort_mode="emar", medication_features=False)
    splits, _ = assemble_event_sequences(fm, max_events=MAX_EVENTS)

    rows = []
    for seed in SEEDS:
        log.info("=== seed %d ===", seed)
        _seed_all(seed)
        model, cuts = fit_hawkes(splits, fm, device)

        static_test = fm.X_test.to_numpy().astype(np.float32)
        surv = predict_hawkes_survival(
            model, splits["test"]["times"], splits["test"]["marks"],
            splits["test"]["attn"], static_test, device,
        )
        bin_centers = 0.5 * (cuts[:-1] + cuts[1:])
        surv_df = pd.DataFrame(surv.T, index=bin_centers)
        ev = EvalSurv(surv_df, splits["test"]["duration"].astype(float),
                       splits["test"]["event"].astype(int), censor_surv="km")
        antolini = float(ev.concordance_td("antolini"))

        row = {"seed": int(seed), "antolini_c": antolini}
        for h in HORIZONS:
            target = f"mortality_{int(h)}d"
            y = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
            p = 1.0 - survival_at_horizon(surv, cuts, h)
            row[f"auroc_{int(h)}d"] = float(evaluation.binary_auroc(y, p))
            row[f"brier_{int(h)}d"] = float(evaluation.binary_brier(y, p))
        rows.append(row)
        log.info("seed %d  Antolini C %.4f  AUROC30 %.4f  AUROC365 %.4f",
                 seed, antolini, row["auroc_30d"], row["auroc_365d"])

    df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "hawkes_multiseed.csv"
    df.to_csv(out_csv, index=False)

    summary: dict = {}
    for col in df.columns:
        if col == "seed":
            continue
        vals = df[col].to_numpy()
        summary[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "p2.5": float(np.percentile(vals, 2.5)),
            "p97.5": float(np.percentile(vals, 97.5)),
        }
    out_json = config.RESULTS_DIR / "hawkes_multiseed_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("multi-seed summary:\n%s",
             pd.DataFrame(summary).T.round(4).to_string())


if __name__ == "__main__":
    main()
