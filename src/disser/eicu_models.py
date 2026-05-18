"""External-validation models on the eICU cancer ICU cohort.

Outcome: in-hospital mortality (the only one eICU records reliably). We use
binary classification because eICU's hospital LOS is patient-level discharge,
not a continuous follow-up clock; survival modelling adds little here.

Models:
  - Logistic regression (static features only)
  - Logistic regression + medication summary features
  - Transformer Hawkes (marked event sequence + static features) -- same
    architecture as the MIMIC version, retrained from scratch on eICU.

Outputs:
  - results/eicu_metrics.json
  - results/eicu_paired_diffs.csv
  - models/eicu_hawkes.pt
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from disser import config, evaluation
from disser.drug_class import class_names as _class_names

log = logging.getLogger(__name__)


SEED = config.SEED
N_BINS = 20
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
FFN_DIM = 128
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 80
PATIENCE = 12
BATCH_SIZE = 64
MAX_EVENTS = 1024


# -----------------------------------------------------------------------------
# Data assembly
# -----------------------------------------------------------------------------

def build_split(static: pd.DataFrame) -> dict[str, np.ndarray]:
    """Patient-level (uniquepid) train / val / test split."""
    pat = static[["uniquepid", "patientunitstayid", "in_hosp_death"]].copy()
    # Take the first ICU stay only per patient (already filtered; defensive).
    pat = pat.drop_duplicates("uniquepid", keep="first")
    rng = np.random.default_rng(SEED)
    pat = pat.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(pat)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_pid = set(pat["uniquepid"].iloc[:n_train])
    val_pid = set(pat["uniquepid"].iloc[n_train:n_train + n_val])
    test_pid = set(pat["uniquepid"].iloc[n_train + n_val:])
    splits = {
        "train": static[static["uniquepid"].isin(train_pid)]["patientunitstayid"].to_numpy(),
        "val": static[static["uniquepid"].isin(val_pid)]["patientunitstayid"].to_numpy(),
        "test": static[static["uniquepid"].isin(test_pid)]["patientunitstayid"].to_numpy(),
    }
    return splits


# Static feature set on eICU. APACHE IVa / IV pre-computed in apachePatientResult;
# the rest mirror the MIMIC static features as closely as possible.
NUMERIC_STATIC = ("age_yrs", "apachescore", "acutephysiologyscore", "admissionweight")
CATEGORICAL_STATIC = ("gender", "ethnicity", "unittype", "cancer_stratum")
BOOL_STATIC = ("metastatic",)


def assemble_features(stay_ids: np.ndarray, static: pd.DataFrame,
                       summary: pd.DataFrame | None,
                       train_stats: dict | None = None
                       ) -> tuple[np.ndarray, list[str], dict]:
    df = static[static["patientunitstayid"].isin(stay_ids)].copy()
    if summary is not None:
        df = df.merge(summary, on="patientunitstayid", how="left")

    # Order rows to match input stay_ids
    df = df.set_index("patientunitstayid").reindex(stay_ids).reset_index()

    # Replace eICU sentinel -1 / NaN values in APACHE-derived fields with NaN
    for col in NUMERIC_STATIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(-1, np.nan)

    # Build numeric features with training-set median imputation
    num_block = df[list(NUMERIC_STATIC)].astype("float64").copy()
    if train_stats is None:
        medians = num_block.median(skipna=True)
        means = num_block.mean(skipna=True)
        stds = num_block.std(skipna=True).replace(0, 1.0)
        train_stats = {"medians": medians.to_dict(),
                        "means": means.to_dict(),
                        "stds": stds.to_dict()}
    num_block = num_block.fillna(pd.Series(train_stats["medians"]))

    # Categorical reference-coded one-hot
    cat_blocks = []
    cat_cols: list[str] = []
    for col in CATEGORICAL_STATIC:
        if col not in df.columns:
            continue
        s = df[col].astype("string").fillna("missing")
        if "categorical_levels" not in train_stats:
            train_stats.setdefault("categorical_levels", {})
        levels = train_stats["categorical_levels"].get(col)
        if levels is None:
            counts = s.value_counts()
            kept = sorted(counts[counts >= 30].index.tolist()) or sorted(counts.index.tolist())
            levels = kept
            train_stats["categorical_levels"][col] = levels
        s_pooled = s.where(s.isin(levels), "other")
        all_levels = sorted(set(levels) | {"other"})
        ref = all_levels[0]
        for cat in [c for c in all_levels if c != ref]:
            cat_cols.append(f"{col}__{cat}")
            cat_blocks.append(((s_pooled == cat).astype("int8")).to_numpy())

    bool_block = []
    for col in BOOL_STATIC:
        if col in df.columns:
            bool_block.append(df[col].astype("Int8").fillna(0).astype(np.int8).to_numpy())

    # Medication summary features (any column starting with n_, count_, on_, polypharmacy_)
    med_cols = [c for c in df.columns
                if c.startswith(("n_distinct_", "n_total_", "count_", "on_", "polypharmacy_"))]
    med_block = df[med_cols].astype("float32").fillna(0.0).to_numpy()

    static_arr = num_block.to_numpy().astype(np.float32)
    if cat_blocks:
        cat_arr = np.stack(cat_blocks, axis=1).astype(np.float32)
    else:
        cat_arr = np.zeros((len(df), 0), dtype=np.float32)
    if bool_block:
        bool_arr = np.stack(bool_block, axis=1).astype(np.float32)
    else:
        bool_arr = np.zeros((len(df), 0), dtype=np.float32)

    feature_names = (list(NUMERIC_STATIC) + cat_cols
                     + [f"bool__{c}" for c in BOOL_STATIC if c in df.columns]
                     + med_cols)
    X = np.concatenate([static_arr, cat_arr, bool_arr, med_block], axis=1)
    return X, feature_names, train_stats


# -----------------------------------------------------------------------------
# Hawkes binary classifier (Transformer encoder + binary cross-entropy head)
# -----------------------------------------------------------------------------

from disser.models_hawkes import TimeEmbedding


class TransformerBinary(nn.Module):
    """Transformer encoder over marked events + static MLP, binary output."""

    def __init__(self, n_classes: int, n_static_features: int,
                  d_model: int = D_MODEL, n_heads: int = N_HEADS,
                  n_layers: int = N_LAYERS, ffn_dim: int = FFN_DIM,
                  dropout: float = DROPOUT):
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
            nn.Linear(d_model, 1),
        )

    def forward(self, times, marks, attn, static):
        B, T = times.shape
        ev = self.mark_emb(marks) + self.time_emb(times)
        cls = self.cls_token.expand(B, 1, -1)
        ev = torch.cat([cls, ev], dim=1)
        cls_mask = torch.ones((B, 1), dtype=attn.dtype, device=attn.device)
        attn_full = torch.cat([cls_mask, attn], dim=1)
        key_pad = (attn_full == 0)
        out = self.encoder(ev, src_key_padding_mask=key_pad)
        h = out[:, 0]
        s = self.static_mlp(static)
        combined = torch.cat([h, s], dim=-1)
        return self.head(combined).squeeze(-1)


# Keep the survival-style import for backward compatibility
from disser.models_hawkes import TransformerSurv


def _build_class_to_id() -> dict[str, int]:
    return {c: i + 1 for i, c in enumerate(_class_names())}


def assemble_event_arrays(stay_ids: np.ndarray, sequence: pd.DataFrame,
                            max_events: int = MAX_EVENTS) -> dict:
    cls_to_id = _build_class_to_id()
    n = len(stay_ids)
    times = np.full((n, max_events), -1.0, dtype=np.float32)
    marks = np.zeros((n, max_events), dtype=np.int64)
    attn = np.zeros((n, max_events), dtype=np.int8)
    idx = {int(s): i for i, s in enumerate(stay_ids)}
    seq = sequence[sequence["stay_id"].isin(stay_ids)]
    for stay, g in seq.groupby("stay_id", sort=False):
        i = idx.get(int(stay))
        if i is None:
            continue
        ev_t = g["hours_from_intime"].to_numpy()
        ev_m = g["drug_class"].astype(str).map(cls_to_id).fillna(0).astype(np.int64).to_numpy()
        if len(ev_t) > max_events:
            ev_t = ev_t[-max_events:]; ev_m = ev_m[-max_events:]
        k = len(ev_t)
        times[i, :k] = ev_t
        marks[i, :k] = ev_m
        attn[i, :k] = 1
    return {"times": times, "marks": marks, "attn": attn}


# Discrete-time hazard loss (Gensheimer & Narasimhan 2019), same as MIMIC.
def discrete_loss(logits: torch.Tensor, bin_idx: torch.Tensor,
                   bin_event: torch.Tensor) -> torch.Tensor:
    B, K = logits.shape
    arange = torch.arange(K, device=logits.device).unsqueeze(0)
    di = bin_idx.unsqueeze(1)
    targets = ((arange == di) & bin_event.unsqueeze(1).bool()).float()
    mask = (arange <= di).float()
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def survival_curves(logits: torch.Tensor) -> torch.Tensor:
    h = torch.sigmoid(logits)
    return torch.cumprod(1.0 - h, dim=-1)


class HawkesDS(Dataset):
    def __init__(self, times, marks, attn, static, bin_idx, bin_event):
        self.times = torch.from_numpy(times).float()
        self.marks = torch.from_numpy(marks).long()
        self.attn = torch.from_numpy(attn).long()
        self.static = torch.from_numpy(static).float()
        self.bin_idx = torch.from_numpy(bin_idx).long()
        self.bin_event = torch.from_numpy(bin_event).long()

    def __len__(self):
        return len(self.bin_idx)

    def __getitem__(self, i):
        return (self.times[i], self.marks[i], self.attn[i], self.static[i],
                self.bin_idx[i], self.bin_event[i])


class BinaryDS(Dataset):
    def __init__(self, times, marks, attn, static, y):
        self.times = torch.from_numpy(times).float()
        self.marks = torch.from_numpy(marks).long()
        self.attn = torch.from_numpy(attn).long()
        self.static = torch.from_numpy(static).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.times[i], self.marks[i], self.attn[i],
                self.static[i], self.y[i])


def fit_hawkes_binary(splits_features: dict, splits_events: dict,
                       y_train: np.ndarray, y_val: np.ndarray,
                       device: torch.device) -> TransformerBinary:
    n_classes = len(_class_names())
    n_static = splits_features["train"].shape[1]

    train_ds = BinaryDS(
        splits_events["train"]["times"], splits_events["train"]["marks"],
        splits_events["train"]["attn"], splits_features["train"],
        y_train.astype(np.float32),
    )
    val_ds = BinaryDS(
        splits_events["val"]["times"], splits_events["val"]["marks"],
        splits_events["val"]["attn"], splits_features["val"],
        y_val.astype(np.float32),
    )
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # class weighting for the imbalanced positive class
    pos_weight = torch.tensor(
        max(1.0, float((1 - y_train).sum() / max(1, y_train.sum()))),
        device=device,
    )
    log.info("Hawkes binary: pos_weight = %.2f", pos_weight.item())

    model = TransformerBinary(
        n_classes=n_classes, n_static_features=n_static,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val = float("inf")
    best_state = None
    no_imp = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0; n = 0
        for tm, mk, at, sx, y in train_dl:
            tm = tm.to(device); mk = mk.to(device); at = at.to(device)
            sx = sx.to(device); y = y.to(device)
            opt.zero_grad()
            logits = model(tm, mk, at, sx)
            loss = bce(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            train_loss += loss.item() * len(y); n += len(y)
        train_loss /= n

        model.eval()
        val_loss = 0.0; nv = 0
        with torch.no_grad():
            for tm, mk, at, sx, y in val_dl:
                tm = tm.to(device); mk = mk.to(device); at = at.to(device)
                sx = sx.to(device); y = y.to(device)
                logits = model(tm, mk, at, sx)
                val_loss += bce(logits, y).item() * len(y); nv += len(y)
        val_loss /= max(1, nv)
        sched.step(val_loss)
        log.info("epoch %3d  train=%.4f  val=%.4f", epoch, train_loss, val_loss)
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                log.info("early stopping at epoch %d (best %.4f)", epoch, best_val)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_hawkes_prob(model: TransformerBinary, events: dict, static: np.ndarray,
                          device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(static)
    out = []
    for i in range(0, n, batch_size):
        tm = torch.from_numpy(events["times"][i:i + batch_size]).float().to(device)
        mk = torch.from_numpy(events["marks"][i:i + batch_size]).long().to(device)
        at = torch.from_numpy(events["attn"][i:i + batch_size]).long().to(device)
        sx = torch.from_numpy(static[i:i + batch_size]).float().to(device)
        logits = model(tm, mk, at, sx)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "eicu_models.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    static = pd.read_parquet(config.DATA_PROCESSED / "eicu_static.parquet")
    summary = pd.read_parquet(config.DATA_PROCESSED / "eicu_medication_summary.parquet")
    sequence = pd.read_parquet(config.DATA_PROCESSED / "eicu_med_sequence.parquet")
    log.info("static: %d, summary: %d, sequence rows: %d", len(static), len(summary), len(sequence))

    splits_idx = build_split(static)
    log.info("split sizes train/val/test = %d / %d / %d",
             len(splits_idx["train"]), len(splits_idx["val"]), len(splits_idx["test"]))

    # Static-only features (medication summary genuinely omitted, not zero'd)
    X_train_static, feat_static, stats_static = assemble_features(
        splits_idx["train"], static, summary=None
    )
    X_val_static, _, _ = assemble_features(
        splits_idx["val"], static, summary=None, train_stats=stats_static
    )
    X_test_static, _, _ = assemble_features(
        splits_idx["test"], static, summary=None, train_stats=stats_static
    )

    X_train_meds, feat_meds, stats_meds = assemble_features(
        splits_idx["train"], static, summary
    )
    X_val_meds, _, _ = assemble_features(
        splits_idx["val"], static, summary, train_stats=stats_meds
    )
    X_test_meds, _, _ = assemble_features(
        splits_idx["test"], static, summary, train_stats=stats_meds
    )
    log.info("feature dims: static=%d, +meds=%d",
             X_train_static.shape[1], X_train_meds.shape[1])

    # Outcomes per split: in-hospital mortality (binary)
    y_by_stay = static.set_index("patientunitstayid")["in_hosp_death"].astype(int)
    los_by_stay = static.set_index("patientunitstayid")["icu_los_days"].astype(float)

    def y_for(stay_ids):
        return y_by_stay.reindex(stay_ids).to_numpy()

    def los_for(stay_ids):
        return los_by_stay.reindex(stay_ids).to_numpy()

    y_train = y_for(splits_idx["train"])
    y_val = y_for(splits_idx["val"])
    y_test = y_for(splits_idx["test"])
    log.info("event rate train/val/test = %.3f / %.3f / %.3f",
             y_train.mean(), y_val.mean(), y_test.mean())

    # ------- Logistic baselines -------
    def fit_logreg(Xtr, ytr, Xte):
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)
        clf = LogisticRegression(C=0.1, max_iter=3000, solver="lbfgs")
        clf.fit(Xtr_s, ytr)
        return clf.predict_proba(Xte_s)[:, 1]

    p_static = fit_logreg(X_train_static, y_train, X_test_static)
    p_meds = fit_logreg(X_train_meds, y_train, X_test_meds)
    auroc_static = evaluation.binary_auroc(y_test.astype(float), p_static)
    auroc_meds = evaluation.binary_auroc(y_test.astype(float), p_meds)
    log.info("Logistic static: AUROC %.3f", auroc_static)
    log.info("Logistic + meds: AUROC %.3f", auroc_meds)

    # ------- Hawkes (binary classifier) -------
    splits_features = {"train": X_train_static, "val": X_val_static, "test": X_test_static}
    splits_events = {
        k: assemble_event_arrays(splits_idx[k], sequence) for k in ["train", "val", "test"]
    }
    model_h = fit_hawkes_binary(splits_features, splits_events, y_train, y_val, device)

    save_path = config.MODELS_DIR / "eicu_hawkes.pt"
    torch.save({"state_dict": model_h.state_dict()}, save_path)
    log.info("saved %s", save_path)

    p_hawkes = predict_hawkes_prob(model_h, splits_events["test"],
                                     X_test_static, device)
    auroc_hawkes = evaluation.binary_auroc(y_test.astype(float), p_hawkes)
    log.info("Hawkes: AUROC %.3f", auroc_hawkes)

    # DeLong tests
    delong_meds_vs_static = evaluation.delong_test(y_test.astype(float), p_meds, p_static)
    delong_hawkes_vs_static = evaluation.delong_test(y_test.astype(float), p_hawkes, p_static)
    delong_hawkes_vs_meds = evaluation.delong_test(y_test.astype(float), p_hawkes, p_meds)

    summary_out = {
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "event_rate_test": float(y_test.mean()),
        "logistic_static_auroc": float(auroc_static),
        "logistic_meds_auroc": float(auroc_meds),
        "hawkes_auroc": float(auroc_hawkes),
        "delong_meds_minus_static": delong_meds_vs_static,
        "delong_hawkes_minus_static": delong_hawkes_vs_static,
        "delong_hawkes_minus_meds": delong_hawkes_vs_meds,
        "logistic_static_brier": float(evaluation.binary_brier(y_test.astype(float), p_static)),
        "logistic_meds_brier": float(evaluation.binary_brier(y_test.astype(float), p_meds)),
        "hawkes_brier": float(evaluation.binary_brier(y_test.astype(float), p_hawkes)),
        "logistic_static_calibration": evaluation.calibration_slope_intercept(y_test.astype(float), p_static),
        "logistic_meds_calibration": evaluation.calibration_slope_intercept(y_test.astype(float), p_meds),
        "hawkes_calibration": evaluation.calibration_slope_intercept(y_test.astype(float), p_hawkes),
    }

    out_json = config.RESULTS_DIR / "eicu_metrics.json"
    out_json.write_text(json.dumps(summary_out, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out_json)

    # Tabular paired diffs
    rows = []
    for label, d in [
        ("meds_minus_static", delong_meds_vs_static),
        ("hawkes_minus_static", delong_hawkes_vs_static),
        ("hawkes_minus_meds", delong_hawkes_vs_meds),
    ]:
        rows.append({
            "comparison": label,
            "auc_a": d["auc_a"], "auc_b": d["auc_b"],
            "diff": d["diff"], "se_diff": d["se_diff"],
            "z": d["z"], "p_two_sided": d["p_two_sided"],
        })
    pd.DataFrame(rows).to_csv(
        config.RESULTS_DIR / "eicu_paired_diffs.csv", index=False
    )
    log.info("eICU external validation complete.")


if __name__ == "__main__":
    main()
