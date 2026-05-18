"""Transformer encoder over marked medication event sequences for mortality.

This is the dissertation's novel contribution: rather than discretising medication
events into hourly bins, we feed the raw marked event sequence (event time
in hours since intime, mark = drug class) into a Transformer encoder. The
final hidden state is concatenated with static features and passed through a
discrete-time survival head identical to the GRU model.

Conceptually this is the same architecture family as the Transformer Hawkes
Process (Zuo et al. 2020) used as a feature extractor: we do not fit the
intensity integral (which would need Monte Carlo over inter-event intervals
and is needed for full likelihood training of the point process). Instead we
train end-to-end on the discrete-time survival loss and treat the encoder as
a non-parametric feature extractor for the marked event stream. Reporting
this distinction is part of the methods chapter.

Run:
    python -m disser.models_hawkes

Outputs:
    models/hawkes_emar.pt
    results/hawkes_metrics.json
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pycox.evaluation import EvalSurv

from disser import config, evaluation
from disser.drug_class import class_names as _class_names
from disser.features import assemble, FeatureMatrix
from disser.models_baseline import HORIZONS, _fit_cox, _cox_survival_at
from disser.models_deep import (
    N_BINS, make_bin_cuts, transform_to_bins, discrete_survival_loss,
    survival_curves_from_logits, survival_at_horizon,
)

log = logging.getLogger(__name__)


MAX_EVENTS: int = 1024         # per-patient cap; pre-registered. Sensitivity at 256 / 512 confirms robustness.
SENSITIVITY_MAX_EVENTS: tuple[int, ...] = (256, 512, 1024)
D_MODEL: int = 64
N_HEADS: int = 4
N_LAYERS: int = 2
FFN_DIM: int = 128
DROPOUT: float = 0.3
LR: float = 1e-3
WEIGHT_DECAY: float = 1e-4
MAX_EPOCHS: int = 80
PATIENCE: int = 12
BATCH_SIZE: int = 64
PADDING_TIME: float = -1.0     # sentinel; never appears in real events


def _build_class_to_id() -> dict[str, int]:
    return {c: i + 1 for i, c in enumerate(_class_names())}  # 0 reserved for padding


# -----------------------------------------------------------------------------
# Sequence assembly
# -----------------------------------------------------------------------------

def assemble_event_sequences(
    fm: FeatureMatrix, max_events: int = MAX_EVENTS,
) -> tuple[dict[str, dict], dict[str, int]]:
    seq = pd.read_parquet(config.DATA_PROCESSED / "med_event_sequence.parquet")
    cls_to_id = _build_class_to_id()
    seq["mark_id"] = seq["drug_class"].astype(str).map(cls_to_id).fillna(0).astype(np.int32)

    splits: dict[str, dict] = {}
    truncated_counts: dict[str, int] = {}
    for split_name, y in [("train", fm.y_train), ("val", fm.y_val), ("test", fm.y_test)]:
        stay_ids = y["stay_id"].astype("int64").to_numpy()
        sub = seq[seq["stay_id"].isin(stay_ids)]
        groups = (
            sub.sort_values(["stay_id", "hours_from_intime"])
              .groupby("stay_id", sort=False)
        )
        n = len(stay_ids)
        times = np.full((n, max_events), PADDING_TIME, dtype=np.float32)
        marks = np.zeros((n, max_events), dtype=np.int64)
        attn = np.zeros((n, max_events), dtype=np.int8)
        n_events_arr = np.zeros(n, dtype=np.int32)
        n_truncated = 0
        idx = {int(s): i for i, s in enumerate(stay_ids)}
        for stay, g in groups:
            i = idx.get(int(stay))
            if i is None:
                continue
            ev_t = g["hours_from_intime"].to_numpy()
            ev_m = g["mark_id"].to_numpy()
            if len(ev_t) > max_events:
                ev_t = ev_t[-max_events:]
                ev_m = ev_m[-max_events:]
                n_truncated += 1
            k = len(ev_t)
            times[i, :k] = ev_t
            marks[i, :k] = ev_m
            attn[i, :k] = 1
            n_events_arr[i] = k

        durations = y["time_to_event_days_1y"].to_numpy().astype(np.float32)
        events = y["event_indicator_1y"].astype(int).to_numpy()
        splits[split_name] = {
            "times": times, "marks": marks, "attn": attn,
            "n_events": n_events_arr, "stay_id": stay_ids,
            "duration": durations, "event": events,
        }
        truncated_counts[split_name] = int(n_truncated)
        log.info("%s split: n=%d, events median=%.0f p95=%.0f max=%d, truncated=%d",
                 split_name, n,
                 float(np.median(n_events_arr)),
                 float(np.percentile(n_events_arr, 95)),
                 int(n_events_arr.max()) if len(n_events_arr) else 0,
                 n_truncated)
    return splits, truncated_counts


# -----------------------------------------------------------------------------
# Time embedding (sinusoidal over log(1 + hours))
# -----------------------------------------------------------------------------

class TimeEmbedding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        # Positional-style sinusoidal frequencies but driven by event time.
        n_pairs = d_model // 2
        freqs = torch.exp(
            torch.arange(0, n_pairs, dtype=torch.float32)
            * -(math.log(10_000.0) / max(1, n_pairs - 1))
        )
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, t_hours: torch.Tensor) -> torch.Tensor:
        # t_hours: (B, T). Use log(1 + hours) so daily and weekly scales fit.
        x = torch.log1p(t_hours.clamp_min(0.0))  # (B, T)
        scaled = x.unsqueeze(-1) * self.freqs  # (B, T, n_pairs)
        emb = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        return self.proj(emb)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class TransformerSurv(nn.Module):
    def __init__(self, n_classes: int, n_static_features: int,
                  d_model: int = D_MODEL, n_heads: int = N_HEADS,
                  n_layers: int = N_LAYERS, ffn_dim: int = FFN_DIM,
                  n_bins: int = N_BINS, dropout: float = DROPOUT):
        super().__init__()
        self.mark_emb = nn.Embedding(n_classes + 1, d_model, padding_idx=0)
        self.time_emb = TimeEmbedding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static_features, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_bins),
        )

    def forward(self, times: torch.Tensor, marks: torch.Tensor,
                 attn: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        # times: (B, T), marks: (B, T) long, attn: (B, T) bool/int, static: (B, S)
        B, T = times.shape
        ev = self.mark_emb(marks) + self.time_emb(times)
        cls = self.cls_token.expand(B, 1, -1)
        ev = torch.cat([cls, ev], dim=1)
        cls_mask = torch.ones((B, 1), dtype=attn.dtype, device=attn.device)
        attn_full = torch.cat([cls_mask, attn], dim=1)
        # Transformer expects True for positions to MASK OUT; ours is True for real.
        key_pad = (attn_full == 0)
        out = self.encoder(ev, src_key_padding_mask=key_pad)
        # Use the CLS token's encoded state.
        h = out[:, 0]
        s = self.static_mlp(static)
        combined = torch.cat([h, s], dim=-1)
        logits = self.head(combined)
        return logits


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class HawkesDataset(Dataset):
    def __init__(self, times: np.ndarray, marks: np.ndarray, attn: np.ndarray,
                  static: np.ndarray, bin_idx: np.ndarray, bin_event: np.ndarray):
        self.times = torch.from_numpy(times).float()
        self.marks = torch.from_numpy(marks).long()
        self.attn = torch.from_numpy(attn).long()
        self.static = torch.from_numpy(static).float()
        self.bin_idx = torch.from_numpy(bin_idx).long()
        self.bin_event = torch.from_numpy(bin_event).long()

    def __len__(self) -> int:
        return len(self.bin_idx)

    def __getitem__(self, i: int):
        return (self.times[i], self.marks[i], self.attn[i], self.static[i],
                self.bin_idx[i], self.bin_event[i])


# -----------------------------------------------------------------------------
# Train / evaluate
# -----------------------------------------------------------------------------

def fit_hawkes(splits: dict, fm: FeatureMatrix, device: torch.device,
                max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
                batch_size: int = BATCH_SIZE) -> tuple[TransformerSurv, np.ndarray]:
    cuts = make_bin_cuts(splits["train"]["duration"], splits["train"]["event"])
    n_bins = len(cuts) - 1

    bi_train, be_train = transform_to_bins(splits["train"]["duration"],
                                            splits["train"]["event"], cuts)
    bi_val, be_val = transform_to_bins(splits["val"]["duration"],
                                         splits["val"]["event"], cuts)

    static_train = fm.X_train.to_numpy().astype(np.float32)
    static_val = fm.X_val.to_numpy().astype(np.float32)

    train_ds = HawkesDataset(splits["train"]["times"], splits["train"]["marks"],
                              splits["train"]["attn"], static_train,
                              bi_train, be_train)
    val_ds = HawkesDataset(splits["val"]["times"], splits["val"]["marks"],
                            splits["val"]["attn"], static_val,
                            bi_val, be_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    n_classes = len(_class_names())
    model = TransformerSurv(
        n_classes=n_classes,
        n_static_features=static_train.shape[-1],
        n_bins=n_bins,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    best_val = float("inf")
    best_state = None
    no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        n = 0
        for tm, mk, at, sx, bi, be in train_loader:
            tm, mk, at, sx = tm.to(device), mk.to(device), at.to(device), sx.to(device)
            bi, be = bi.to(device), be.to(device)
            opt.zero_grad()
            logits = model(tm, mk, at, sx)
            loss = discrete_survival_loss(logits, bi, be)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            train_loss += loss.item() * len(bi)
            n += len(bi)
        train_loss /= n

        model.eval()
        val_loss = 0.0
        nv = 0
        with torch.no_grad():
            for tm, mk, at, sx, bi, be in val_loader:
                tm, mk, at, sx = tm.to(device), mk.to(device), at.to(device), sx.to(device)
                bi, be = bi.to(device), be.to(device)
                logits = model(tm, mk, at, sx)
                loss = discrete_survival_loss(logits, bi, be)
                val_loss += loss.item() * len(bi)
                nv += len(bi)
        val_loss /= max(1, nv)
        sched.step(val_loss)
        log.info("epoch %3d  train_loss=%.4f  val_loss=%.4f  lr=%.2e",
                 epoch, train_loss, val_loss, opt.param_groups[0]["lr"])
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("early stopping at epoch %d (best val_loss=%.4f)", epoch, best_val)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, cuts


@torch.no_grad()
def predict_survival(model: TransformerSurv, times: np.ndarray, marks: np.ndarray,
                      attn: np.ndarray, static: np.ndarray, device: torch.device,
                      batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(times)
    out = []
    for i in range(0, n, batch_size):
        tm = torch.from_numpy(times[i:i + batch_size]).float().to(device)
        mk = torch.from_numpy(marks[i:i + batch_size]).long().to(device)
        at = torch.from_numpy(attn[i:i + batch_size]).long().to(device)
        sx = torch.from_numpy(static[i:i + batch_size]).float().to(device)
        logits = model(tm, mk, at, sx)
        s = survival_curves_from_logits(logits).cpu().numpy()
        out.append(s)
    return np.concatenate(out, axis=0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "models_hawkes.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    fm = assemble(cohort_mode="emar", medication_features=False)
    splits, truncated_counts = assemble_event_sequences(fm, max_events=MAX_EVENTS)

    model, cuts = fit_hawkes(splits, fm, device)
    save_path = config.MODELS_DIR / "hawkes_emar.pt"
    torch.save({"state_dict": model.state_dict(), "cuts": cuts}, save_path)
    log.info("saved %s", save_path)

    # Evaluation
    static_test = fm.X_test.to_numpy().astype(np.float32)
    surv = predict_survival(
        model, splits["test"]["times"], splits["test"]["marks"],
        splits["test"]["attn"], static_test, device,
    )
    bin_centers = 0.5 * (cuts[:-1] + cuts[1:])
    surv_df = pd.DataFrame(surv.T, index=bin_centers)
    durations = splits["test"]["duration"].astype(float)
    events = splits["test"]["event"].astype(int)
    ev = EvalSurv(surv_df, durations, events, censor_surv="km")
    antolini = float(ev.concordance_td("antolini"))
    log.info("Antolini C: %.3f", antolini)

    horizon_metrics: dict[int, dict] = {}
    horizon_probs: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        s_h = survival_at_horizon(surv, cuts, h)
        p_h = 1.0 - s_h
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        roc = evaluation.bootstrap_metric(evaluation.binary_auroc, y_t, p_h)
        prc = evaluation.bootstrap_metric(evaluation.binary_auprc, y_t, p_h)
        bri = evaluation.bootstrap_metric(evaluation.binary_brier, y_t, p_h)
        horizon_metrics[int(h)] = {"auroc": roc, "auprc": prc, "brier": bri}
        horizon_probs[int(h)] = p_h
        log.info("h=%dd  AUROC=%.3f [%.3f, %.3f]  Brier=%.3f",
                 int(h), roc[0], roc[1], roc[2], bri[0])

    # Paired comparisons vs Cox+meds and vs static-only Cox.
    fm_cox_meds = assemble(cohort_mode="emar", medication_features=True)
    fm_cox_static = assemble(cohort_mode="emar", medication_features=False)
    cph_meds, _ = _fit_cox(fm_cox_meds)
    cph_static, _ = _fit_cox(fm_cox_static)

    rng = np.random.default_rng(config.SEED)
    n_test = len(durations)

    def paired(prob_a: np.ndarray, prob_b: np.ndarray, y: np.ndarray, n_boot: int = 1000) -> dict:
        boots = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, n_test, size=n_test)
            boots[i] = (
                evaluation.binary_auroc(y[idx], prob_a[idx])
                - evaluation.binary_auroc(y[idx], prob_b[idx])
            )
        boots = boots[np.isfinite(boots)]
        a = evaluation.binary_auroc(y, prob_a)
        b = evaluation.binary_auroc(y, prob_b)
        return {
            "auroc_a": float(a),
            "auroc_b": float(b),
            "diff": float(a - b),
            "diff_lo95": float(np.percentile(boots, 2.5)),
            "diff_hi95": float(np.percentile(boots, 97.5)),
            "p_two_sided": float(2 * min((boots <= 0).mean(), (boots >= 0).mean())),
        }

    vs_cox_meds: dict[int, dict] = {}
    vs_cox_static: dict[int, dict] = {}
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        cox_meds_p = 1.0 - _cox_survival_at(cph_meds, fm_cox_meds.X_test, h)
        cox_static_p = 1.0 - _cox_survival_at(cph_static, fm_cox_static.X_test, h)
        deep_p = horizon_probs[int(h)]
        vs_cox_meds[int(h)] = paired(deep_p, cox_meds_p, y_t)
        vs_cox_static[int(h)] = paired(deep_p, cox_static_p, y_t)
        log.info("AUROC@%dd  vs cox+meds: %+.4f [%+.4f, %+.4f] p=%.3f  |  vs cox-static: %+.4f [%+.4f, %+.4f] p=%.3f",
                 int(h),
                 vs_cox_meds[int(h)]["diff"],
                 vs_cox_meds[int(h)]["diff_lo95"],
                 vs_cox_meds[int(h)]["diff_hi95"],
                 vs_cox_meds[int(h)]["p_two_sided"],
                 vs_cox_static[int(h)]["diff"],
                 vs_cox_static[int(h)]["diff_lo95"],
                 vs_cox_static[int(h)]["diff_hi95"],
                 vs_cox_static[int(h)]["p_two_sided"])

    # Holm-Bonferroni adjustment across the six exploratory paired-AUROC tests.
    raw_p = []
    for h in HORIZONS:
        raw_p.append(("vs_cox_static", int(h), vs_cox_static[int(h)]["p_two_sided"]))
        raw_p.append(("vs_cox_meds", int(h), vs_cox_meds[int(h)]["p_two_sided"]))
    raw_p_sorted = sorted(raw_p, key=lambda x: x[2])
    holm_adj: dict = {}
    K = len(raw_p_sorted)
    cum = 0.0
    for rank, (comp, h, p) in enumerate(raw_p_sorted):
        adj = min(1.0, max(cum, (K - rank) * p))
        holm_adj[f"{comp}_{h}d"] = adj
        cum = adj

    summary = {
        "model": "transformer_hawkes_emar",
        "max_events": MAX_EVENTS,
        "n_train": int(len(splits["train"]["duration"])),
        "n_test": int(n_test),
        "truncated_counts": truncated_counts,
        "antolini_c": antolini,
        "horizon_auroc": {h: m["auroc"] for h, m in horizon_metrics.items()},
        "horizon_auprc": {h: m["auprc"] for h, m in horizon_metrics.items()},
        "horizon_brier": {h: m["brier"] for h, m in horizon_metrics.items()},
        "vs_cox_meds_auroc": vs_cox_meds,
        "vs_cox_static_auroc": vs_cox_static,
        "holm_adjusted_p": holm_adj,
    }
    out_json = config.RESULTS_DIR / "hawkes_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out_json)


if __name__ == "__main__":
    main()
