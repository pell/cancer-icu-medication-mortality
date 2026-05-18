"""Ablations for the marked-event Transformer model that isolate where the
discrimination lift comes from.

Runs three ablations on the eMAR-eligible subcohort:
  (A) "mark_shuffled": marks are randomly permuted across events within each
      patient sequence, breaking the per-mark association while preserving the
      number, timing, and burstiness of events. Tests whether the lift comes
      from the mark vocabulary or the rate / temporal pattern.
  (B) "marks_zero": all event marks set to padding-index 0, leaving only the
      time embedding. Equivalent to a model that knows when events occur but
      not what they are.
  (C) "static_only": no event sequence input at all; static-feature MLP plus
      a 20-bin discrete-time hazard head. This isolates the contribution of
      the discrete-time hazard formulation itself, separately from any access
      to the medication event stream.

All ablations use the same training protocol as the main Transformer model
(d_model=64, 4 heads, 2 layers, AdamW, batch 64, early stopping). The
single-run results are reported; multi-seed variance for the main model is
already covered.

Output: results/hawkes_ablations.csv
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycox.evaluation import EvalSurv
from torch.utils.data import DataLoader, Dataset

from disser import config, evaluation
from disser.drug_class import class_names as _class_names
from disser.features import assemble
from disser.models_baseline import HORIZONS
from disser.models_deep import (
    N_BINS, make_bin_cuts, transform_to_bins, discrete_survival_loss,
    survival_curves_from_logits, survival_at_horizon,
)
from disser.models_hawkes import (
    MAX_EVENTS, TransformerSurv, assemble_event_sequences,
    predict_survival as predict_hawkes_survival,
    fit_hawkes,
)

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Ablation A: shuffle marks within each sequence
# -----------------------------------------------------------------------------

def shuffle_marks_within_patient(splits: dict, seed: int = 20260507) -> dict:
    """Return a copy of `splits` with `marks` randomly permuted within each
    patient's real-event window (preserving the number and timing of events
    and the padding mask)."""
    rng = np.random.default_rng(seed)
    out = {}
    for split_name, sub in splits.items():
        s = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sub.items()}
        for i in range(s["marks"].shape[0]):
            n_real = int(s["attn"][i].sum())
            if n_real <= 1:
                continue
            real_marks = s["marks"][i, :n_real].copy()
            rng.shuffle(real_marks)
            s["marks"][i, :n_real] = real_marks
        out[split_name] = s
    return out


def zero_marks(splits: dict) -> dict:
    out = {}
    for split_name, sub in splits.items():
        s = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sub.items()}
        s["marks"] = np.zeros_like(s["marks"])
        out[split_name] = s
    return out


# -----------------------------------------------------------------------------
# Ablation C: static-only discrete-time hazard model
# -----------------------------------------------------------------------------

class StaticOnlyHazard(nn.Module):
    """No sequence input. Static-feature MLP -> head -> per-bin hazard logits."""

    def __init__(self, n_static_features: int, n_bins: int = N_BINS,
                  hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_bins),
        )

    def forward(self, static):
        h = self.static_mlp(static)
        return self.head(h)


class StaticOnlyDS(Dataset):
    def __init__(self, static, bin_idx, bin_event):
        self.static = torch.from_numpy(static).float()
        self.bin_idx = torch.from_numpy(bin_idx).long()
        self.bin_event = torch.from_numpy(bin_event).long()

    def __len__(self) -> int:
        return len(self.bin_idx)

    def __getitem__(self, i: int):
        return self.static[i], self.bin_idx[i], self.bin_event[i]


def fit_static_only(fm, device: torch.device,
                     max_epochs: int = 80, patience: int = 12,
                     batch_size: int = 64) -> tuple[StaticOnlyHazard, np.ndarray]:
    durations_train = fm.y_train["time_to_event_days_1y"].to_numpy()
    events_train = fm.y_train["event_indicator_1y"].astype(int).to_numpy()
    durations_val = fm.y_val["time_to_event_days_1y"].to_numpy()
    events_val = fm.y_val["event_indicator_1y"].astype(int).to_numpy()

    cuts = make_bin_cuts(durations_train, events_train)
    n_bins = len(cuts) - 1
    bi_tr, be_tr = transform_to_bins(durations_train, events_train, cuts)
    bi_va, be_va = transform_to_bins(durations_val, events_val, cuts)

    X_train = fm.X_train.to_numpy().astype(np.float32)
    X_val = fm.X_val.to_numpy().astype(np.float32)

    train_ds = StaticOnlyDS(X_train, bi_tr, be_tr)
    val_ds = StaticOnlyDS(X_val, bi_va, be_va)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = StaticOnlyHazard(X_train.shape[-1], n_bins=n_bins).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    best_val = float("inf")
    best_state = None
    no_imp = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0; n = 0
        for sx, bi, be in train_dl:
            sx, bi, be = sx.to(device), bi.to(device), be.to(device)
            opt.zero_grad()
            logits = model(sx)
            loss = discrete_survival_loss(logits, bi, be)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            train_loss += loss.item() * len(bi); n += len(bi)
        train_loss /= n

        model.eval()
        val_loss = 0.0; nv = 0
        with torch.no_grad():
            for sx, bi, be in val_dl:
                sx, bi, be = sx.to(device), bi.to(device), be.to(device)
                logits = model(sx)
                val_loss += discrete_survival_loss(logits, bi, be).item() * len(bi); nv += len(bi)
        val_loss /= max(1, nv)
        sched.step(val_loss)
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info("static-only early stopping at epoch %d (best %.4f)", epoch, best_val)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, cuts


@torch.no_grad()
def predict_static_only(model: StaticOnlyHazard, static: np.ndarray,
                          device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(static)
    out = []
    for i in range(0, n, batch_size):
        sx = torch.from_numpy(static[i:i + batch_size]).float().to(device)
        logits = model(sx)
        s = survival_curves_from_logits(logits).cpu().numpy()
        out.append(s)
    return np.concatenate(out, axis=0)


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def evaluate_hawkes(model, splits, fm, cuts, device) -> dict:
    static_test = fm.X_test.to_numpy().astype(np.float32)
    surv = predict_hawkes_survival(
        model, splits["test"]["times"], splits["test"]["marks"],
        splits["test"]["attn"], static_test, device,
    )
    bin_centers = 0.5 * (cuts[:-1] + cuts[1:])
    surv_df = pd.DataFrame(surv.T, index=bin_centers)
    ev = EvalSurv(surv_df, splits["test"]["duration"].astype(float),
                   splits["test"]["event"].astype(int), censor_surv="km")
    out = {"antolini_c": float(ev.concordance_td("antolini"))}
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        s_h = survival_at_horizon(surv, cuts, h)
        p = 1.0 - s_h
        out[f"auroc_{int(h)}d"] = float(evaluation.binary_auroc(y, p))
        out[f"brier_{int(h)}d"] = float(evaluation.binary_brier(y, p))
    return out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "hawkes_ablations.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm = assemble(cohort_mode="emar", medication_features=False)
    splits, _ = assemble_event_sequences(fm, max_events=MAX_EVENTS)

    rows = []

    # Baseline (full marks): for reference; from the saved hawkes_metrics.json
    saved = json.loads((config.RESULTS_DIR / "hawkes_metrics.json").read_text())
    rows.append({
        "ablation": "full_marks (reference; saved single-seed)",
        "antolini_c": saved["antolini_c"],
        "auroc_30d": saved["horizon_auroc"]["30"][0],
        "auroc_90d": saved["horizon_auroc"]["90"][0],
        "auroc_365d": saved["horizon_auroc"]["365"][0],
        "brier_30d": saved["horizon_brier"]["30"][0],
        "brier_90d": saved["horizon_brier"]["90"][0],
        "brier_365d": saved["horizon_brier"]["365"][0],
    })

    # Ablation A: mark-shuffled (marks permuted within each sequence)
    log.info("=== Ablation A: marks shuffled within patient ===")
    splits_shuf = shuffle_marks_within_patient(splits)
    config.set_seeds(config.SEED)
    model_shuf, cuts_shuf = fit_hawkes(splits_shuf, fm, device)
    metrics_shuf = evaluate_hawkes(model_shuf, splits_shuf, fm, cuts_shuf, device)
    metrics_shuf["ablation"] = "mark_shuffled"
    rows.append(metrics_shuf)
    log.info("mark_shuffled: Antolini=%.4f AUROC30=%.4f AUROC365=%.4f",
             metrics_shuf["antolini_c"], metrics_shuf["auroc_30d"], metrics_shuf["auroc_365d"])

    # Ablation B: marks all zero (only timing remains)
    log.info("=== Ablation B: marks zero (only timing) ===")
    splits_zero = zero_marks(splits)
    config.set_seeds(config.SEED)
    model_zero, cuts_zero = fit_hawkes(splits_zero, fm, device)
    metrics_zero = evaluate_hawkes(model_zero, splits_zero, fm, cuts_zero, device)
    metrics_zero["ablation"] = "marks_zero"
    rows.append(metrics_zero)
    log.info("marks_zero: Antolini=%.4f AUROC30=%.4f AUROC365=%.4f",
             metrics_zero["antolini_c"], metrics_zero["auroc_30d"], metrics_zero["auroc_365d"])

    # Ablation C: static-only discrete-time hazard
    log.info("=== Ablation C: static-only discrete-time hazard ===")
    config.set_seeds(config.SEED)
    model_static, cuts_static = fit_static_only(fm, device)
    static_test = fm.X_test.to_numpy().astype(np.float32)
    surv = predict_static_only(model_static, static_test, device)
    bin_centers = 0.5 * (cuts_static[:-1] + cuts_static[1:])
    surv_df = pd.DataFrame(surv.T, index=bin_centers)
    durations = fm.y_test["time_to_event_days_1y"].to_numpy().astype(float)
    events = fm.y_test["event_indicator_1y"].astype(int).to_numpy()
    ev = EvalSurv(surv_df, durations, events, censor_surv="km")
    metrics_static = {"ablation": "static_only", "antolini_c": float(ev.concordance_td("antolini"))}
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        s_h = survival_at_horizon(surv, cuts_static, h)
        p = 1.0 - s_h
        metrics_static[f"auroc_{int(h)}d"] = float(evaluation.binary_auroc(y, p))
        metrics_static[f"brier_{int(h)}d"] = float(evaluation.binary_brier(y, p))
    rows.append(metrics_static)
    log.info("static_only: Antolini=%.4f AUROC30=%.4f AUROC365=%.4f",
             metrics_static["antolini_c"], metrics_static["auroc_30d"], metrics_static["auroc_365d"])

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "hawkes_ablations.csv"
    cols = ["ablation", "antolini_c", "auroc_30d", "auroc_90d", "auroc_365d",
             "brier_30d", "brier_90d", "brier_365d"]
    df = df[cols]
    df.to_csv(out, index=False)
    log.info("\n%s", df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
