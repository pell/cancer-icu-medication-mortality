"""GRU-based sequence model on the hourly medication tensor with a discrete-time
survival head.

This is the deep workhorse. The architecture follows the GRU-D family
(Che et al. 2018) at a high level (input + mask + GRU recurrence) but uses
the simpler concatenated mask channel rather than learnt decay weights,
because our hourly aggregation already encodes time-since-last-event as a
covariate.

Architecture:
  - Input projection: Linear(F + 1) -> H, where the +1 is the per-hour mask.
  - GRU(H -> H), 1 layer, batch_first.
  - Static MLP: Linear(S) -> H -> H with ReLU + dropout.
  - Combiner: concat(GRU final hidden, static MLP) -> head MLP -> K bin logits.
  - Loss: per-bin binary cross-entropy following Gensheimer & Narasimhan 2019.

Evaluation: Antolini's C-index via `pycox.evaluation.EvalSurv` plus per-horizon
AUROC and Brier score, with patient-level bootstrap CIs.

Run:
    python -m disser.models_deep

Outputs:
    models/grud_emar.pt
    results/deep_metrics.json
    results/deep_paired_diffs.csv (vs medication-summary Cox)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pycox.evaluation import EvalSurv

from disser import config, evaluation
from disser.features import assemble, FeatureMatrix
from disser.models_baseline import HORIZONS, _fit_cox, _cox_risk

log = logging.getLogger(__name__)


# Sequence-model knobs
SEQ_LEN: int = config.GRUD_MAX_HOURS  # 168 hours by default
N_BINS: int = 20
HIDDEN_DIM: int = 96
GRU_LAYERS: int = 2
DROPOUT: float = 0.4
LR: float = 1e-3
MAX_EPOCHS: int = 80
PATIENCE: int = 12
BATCH_SIZE: int = 64
WEIGHT_DECAY: float = 1e-4


# -----------------------------------------------------------------------------
# Discrete-time bin transformer (pycox-style)
# -----------------------------------------------------------------------------

def make_bin_cuts(train_durations: np.ndarray, train_events: np.ndarray,
                   n_bins: int = N_BINS, primary_h: float = float(config.PRIMARY_HORIZON_DAYS)
                   ) -> np.ndarray:
    """Bin cuts in days, derived from the training event times.

    pycox's `LogisticHazard.label_transform` uses the empirical quantiles of
    event times (0.0..1.0) to define bin edges. We replicate that here: cuts
    of length n_bins+1 from 0 to primary_h that have approximately equal
    event mass in each bin.
    """
    obs = train_durations[train_events.astype(bool)]
    obs = obs[obs <= primary_h]
    if len(obs) < n_bins:
        return np.linspace(0.0, primary_h, n_bins + 1)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    cuts = np.quantile(obs, quantiles)
    cuts[0] = 0.0
    cuts[-1] = primary_h
    # ensure monotonic; collapse duplicate edges by tiny offsets
    for i in range(1, len(cuts)):
        if cuts[i] <= cuts[i - 1]:
            cuts[i] = cuts[i - 1] + 1e-3
    return cuts


def transform_to_bins(durations: np.ndarray, events: np.ndarray,
                       cuts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert (duration, event) into (bin_idx, bin_event).

    bin_idx: index of bin containing the duration (capped at last bin).
    bin_event: 1 if event observed in that bin, else 0.
    """
    n_bins = len(cuts) - 1
    primary_h = float(cuts[-1])
    cap = np.minimum(durations, primary_h - 1e-6)
    idx = np.searchsorted(cuts[1:-1], cap, side="right")
    idx = np.clip(idx, 0, n_bins - 1)
    # Event flag preserves the original (delta_1y) indicator: an event with
    # duration > primary_h was administratively censored upstream so it would
    # already have event=0.
    bin_event = (events.astype(bool) & (durations <= primary_h)).astype(np.int8)
    return idx.astype(np.int64), bin_event


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class SeqDataset(Dataset):
    def __init__(self, X_seq: np.ndarray, mask: np.ndarray, static: np.ndarray,
                  bin_idx: np.ndarray, bin_event: np.ndarray):
        # X_seq: (N, T, F), mask: (N, T), static: (N, S)
        self.X = torch.from_numpy(X_seq).float()
        self.mask = torch.from_numpy(mask).float()
        self.static = torch.from_numpy(static).float()
        self.bin_idx = torch.from_numpy(bin_idx).long()
        self.bin_event = torch.from_numpy(bin_event).long()

    def __len__(self) -> int:
        return len(self.bin_idx)

    def __getitem__(self, i: int):
        return (self.X[i], self.mask[i], self.static[i],
                self.bin_idx[i], self.bin_event[i])


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class GRUSurv(nn.Module):
    def __init__(self, n_seq_features: int, n_static_features: int,
                  hidden_dim: int = HIDDEN_DIM, n_bins: int = N_BINS,
                  dropout: float = DROPOUT, n_layers: int = GRU_LAYERS):
        super().__init__()
        self.input_proj = nn.Linear(n_seq_features + 1, hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim, hidden_size=hidden_dim,
            num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_bins),
        )

    def forward(self, x_seq: torch.Tensor, mask: torch.Tensor,
                 static: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, F), mask: (B, T), static: (B, S)
        z = torch.cat([x_seq, mask.unsqueeze(-1)], dim=-1)
        z = self.input_proj(z)
        z = torch.tanh(z)
        _, h_last = self.gru(z)
        # Use the last layer's final hidden state.
        h = h_last[-1]
        s = self.static_mlp(static)
        combined = torch.cat([h, s], dim=-1)
        logits = self.head(combined)
        return logits


# -----------------------------------------------------------------------------
# Discrete-time survival loss (Gensheimer & Narasimhan 2019, eq. 4)
# -----------------------------------------------------------------------------

def discrete_survival_loss(logits: torch.Tensor, bin_idx: torch.Tensor,
                            bin_event: torch.Tensor) -> torch.Tensor:
    """Per-bin BCE masked at observation horizon for each patient."""
    B, K = logits.shape
    device = logits.device
    arange = torch.arange(K, device=device).unsqueeze(0)  # (1, K)
    di = bin_idx.unsqueeze(1)
    # Targets: 1 in the bin where the event occurred (if any), else 0.
    targets = ((arange == di) & bin_event.unsqueeze(1).bool()).float()
    # Mask: include bins 0..bin_idx (inclusive).
    mask = (arange <= di).float()
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss


def survival_curves_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute S(t_k | x) = prod_{j<=k}(1 - h_j) from per-bin hazard logits."""
    h = torch.sigmoid(logits)  # (B, K)
    surv = torch.cumprod(1.0 - h, dim=-1)
    return surv


# -----------------------------------------------------------------------------
# Data assembly: pull medication tensor + static features for the eMAR subset
# -----------------------------------------------------------------------------

def _load_medication_tensor() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    data = np.load(config.DATA_PROCESSED / "med_hourly.npz", allow_pickle=True)
    X = data["X"]                 # (N_all, T_all, F)
    mask = data["mask"]           # (N_all, T_all)
    stay_ids = data["stay_ids"]   # (N_all,) int64
    feat_names = data["feature_names"].tolist()
    return X, mask, stay_ids, feat_names


def _select_seq(X: np.ndarray, mask: np.ndarray, stay_ids: np.ndarray,
                 stay_id_subset: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    pos = {int(s): i for i, s in enumerate(stay_ids)}
    idx = np.array([pos[int(s)] for s in stay_id_subset], dtype=np.int64)
    Xs = X[idx, :seq_len, :]
    Ms = mask[idx, :seq_len]
    return Xs, Ms


def assemble_for_deep(seq_len: int = SEQ_LEN
                       ) -> tuple[FeatureMatrix, dict[str, dict]]:
    """Assemble feature matrices and the medication sequence tensors.

    Returns:
        fm: static-feature FeatureMatrix on the eMAR subset (the tabular static
            features used by the static MLP branch and by the Cox comparator).
        seq: dict with keys "train", "val", "test" each holding
            {"X_seq", "mask", "stay_id", "duration", "event"} arrays.
    """
    fm = assemble(cohort_mode="emar", medication_features=False)
    X_all, mask_all, stay_ids_all, feat_names = _load_medication_tensor()

    # Standardise sequence features using training-set mean/std (per-feature).
    # Pull the training stay_ids from y_train.
    train_stays = fm.y_train["stay_id"].astype("int64").to_numpy()
    val_stays = fm.y_val["stay_id"].astype("int64").to_numpy()
    test_stays = fm.y_test["stay_id"].astype("int64").to_numpy()

    X_train, mask_train = _select_seq(X_all, mask_all, stay_ids_all, train_stays, seq_len)
    X_val, mask_val = _select_seq(X_all, mask_all, stay_ids_all, val_stays, seq_len)
    X_test, mask_test = _select_seq(X_all, mask_all, stay_ids_all, test_stays, seq_len)

    # Standardise: compute per-feature mean and std on observed positions in train
    weights = mask_train[..., None]  # (N, T, 1)
    mu = (X_train * weights).sum(axis=(0, 1)) / weights.sum().clip(1)
    centered = (X_train - mu) * weights
    var = (centered ** 2).sum(axis=(0, 1)) / weights.sum().clip(1)
    sigma = np.sqrt(var + 1e-6)
    sigma[sigma < 1e-3] = 1.0  # avoid divide-by-zero on near-constant cols

    def standardise(x: np.ndarray) -> np.ndarray:
        return ((x - mu) / sigma).astype(np.float32)

    X_train_s = standardise(X_train)
    X_val_s = standardise(X_val)
    X_test_s = standardise(X_test)

    return fm, {
        "train": {"X_seq": X_train_s, "mask": mask_train.astype(np.float32),
                   "stay_id": train_stays,
                   "duration": fm.y_train["time_to_event_days_1y"].to_numpy().astype(np.float32),
                   "event": fm.y_train["event_indicator_1y"].astype(int).to_numpy()},
        "val":   {"X_seq": X_val_s, "mask": mask_val.astype(np.float32),
                   "stay_id": val_stays,
                   "duration": fm.y_val["time_to_event_days_1y"].to_numpy().astype(np.float32),
                   "event": fm.y_val["event_indicator_1y"].astype(int).to_numpy()},
        "test":  {"X_seq": X_test_s, "mask": mask_test.astype(np.float32),
                   "stay_id": test_stays,
                   "duration": fm.y_test["time_to_event_days_1y"].to_numpy().astype(np.float32),
                   "event": fm.y_test["event_indicator_1y"].astype(int).to_numpy()},
        "feature_names": feat_names,
        "mu": mu, "sigma": sigma,
    }


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def fit_grud(seq: dict, fm: FeatureMatrix, device: torch.device,
              max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
              hidden_dim: int = HIDDEN_DIM, batch_size: int = BATCH_SIZE,
              lr: float = LR, dropout: float = DROPOUT) -> tuple[GRUSurv, np.ndarray]:
    """Train and return the model plus the bin cuts used."""
    X_train_static = fm.X_train.to_numpy().astype(np.float32)
    X_val_static = fm.X_val.to_numpy().astype(np.float32)

    cuts = make_bin_cuts(seq["train"]["duration"], seq["train"]["event"])
    n_bins = len(cuts) - 1
    log.info("bin cuts (days): %s", np.round(cuts, 1).tolist())

    bin_idx_train, bin_evt_train = transform_to_bins(
        seq["train"]["duration"], seq["train"]["event"], cuts)
    bin_idx_val, bin_evt_val = transform_to_bins(
        seq["val"]["duration"], seq["val"]["event"], cuts)

    train_ds = SeqDataset(seq["train"]["X_seq"], seq["train"]["mask"],
                           X_train_static, bin_idx_train, bin_evt_train)
    val_ds = SeqDataset(seq["val"]["X_seq"], seq["val"]["mask"],
                         X_val_static, bin_idx_val, bin_evt_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = GRUSurv(
        n_seq_features=seq["train"]["X_seq"].shape[-1],
        n_static_features=X_train_static.shape[-1],
        hidden_dim=hidden_dim, n_bins=n_bins, dropout=dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                         patience=4)

    best_val = float("inf")
    best_state = None
    no_improve = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        n = 0
        for x_seq, m, sx, bi, be in train_loader:
            x_seq, m, sx = x_seq.to(device), m.to(device), sx.to(device)
            bi, be = bi.to(device), be.to(device)
            opt.zero_grad()
            logits = model(x_seq, m, sx)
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
            for x_seq, m, sx, bi, be in val_loader:
                x_seq, m, sx = x_seq.to(device), m.to(device), sx.to(device)
                bi, be = bi.to(device), be.to(device)
                logits = model(x_seq, m, sx)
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


# -----------------------------------------------------------------------------
# Prediction and evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def predict_survival(model: GRUSurv, x_seq: np.ndarray, mask: np.ndarray,
                      static: np.ndarray, device: torch.device, batch_size: int = 256
                      ) -> np.ndarray:
    """Return a (B, K) array of survival probabilities S(t_k | x)."""
    model.eval()
    n = len(x_seq)
    out = []
    for i in range(0, n, batch_size):
        xs = torch.from_numpy(x_seq[i:i + batch_size]).float().to(device)
        ms = torch.from_numpy(mask[i:i + batch_size]).float().to(device)
        sx = torch.from_numpy(static[i:i + batch_size]).float().to(device)
        logits = model(xs, ms, sx)
        s = survival_curves_from_logits(logits).cpu().numpy()
        out.append(s)
    return np.concatenate(out, axis=0)


def survival_at_horizon(surv: np.ndarray, cuts: np.ndarray, horizon: float) -> np.ndarray:
    """Linear interpolation of S(t) at horizon (days). Returns (B,)."""
    n_bins = len(cuts) - 1
    bin_centers = 0.5 * (cuts[:-1] + cuts[1:])
    if horizon <= bin_centers[0]:
        return surv[:, 0]
    if horizon >= bin_centers[-1]:
        return surv[:, -1]
    j = int(np.searchsorted(bin_centers, horizon))
    t0, t1 = bin_centers[j - 1], bin_centers[j]
    s0, s1 = surv[:, j - 1], surv[:, j]
    w = (horizon - t0) / (t1 - t0)
    return (1 - w) * s0 + w * s1


def evaluate(model: GRUSurv, seq: dict, fm: FeatureMatrix, cuts: np.ndarray,
              device: torch.device, n_boot: int = 1000) -> dict:
    test = seq["test"]
    static_test = fm.X_test.to_numpy().astype(np.float32)
    surv = predict_survival(model, test["X_seq"], test["mask"], static_test, device)

    # pycox EvalSurv for Antolini's C
    bin_centers = 0.5 * (cuts[:-1] + cuts[1:])
    surv_df = pd.DataFrame(surv.T, index=bin_centers)  # (K, N_test)
    durations = test["duration"].astype(float)
    events = test["event"].astype(int)
    ev = EvalSurv(surv_df, durations, events, censor_surv="km")
    antolini = float(ev.concordance_td("antolini"))

    # Per-horizon AUROC and Brier with bootstrap CIs.
    horizon_metrics: dict[int, dict] = {}
    horizon_probs: dict[int, np.ndarray] = {}
    for h in HORIZONS:
        s_h = survival_at_horizon(surv, cuts, h)
        p_h = 1.0 - s_h
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        n_eligible = int(np.sum(~np.isnan(y_t)))
        n_events = int(np.nansum(y_t))
        roc = evaluation.bootstrap_metric(evaluation.binary_auroc, y_t, p_h, n_boot=n_boot)
        bri = evaluation.bootstrap_metric(evaluation.binary_brier, y_t, p_h, n_boot=n_boot)
        prc = evaluation.bootstrap_metric(evaluation.binary_auprc, y_t, p_h, n_boot=n_boot)
        horizon_metrics[int(h)] = {
            "auroc": roc, "auprc": prc, "brier": bri,
            "n_eligible": n_eligible, "n_events": n_events,
        }
        horizon_probs[int(h)] = p_h

    return {
        "antolini_c": antolini,
        "horizon_auroc": {k: v["auroc"] for k, v in horizon_metrics.items()},
        "horizon_auprc": {k: v["auprc"] for k, v in horizon_metrics.items()},
        "horizon_brier": {k: v["brier"] for k, v in horizon_metrics.items()},
        "horizon_n": {k: {"n_eligible": v["n_eligible"], "n_events": v["n_events"]}
                       for k, v in horizon_metrics.items()},
        "_horizon_probs": horizon_probs,  # internal use for paired bootstrap
        "_surv_test": surv, "_cuts": cuts,
    }


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "models_deep.log",
                                  mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)
    if device.type == "cuda":
        log.info("device name: %s", torch.cuda.get_device_name(0))

    fm, seq = assemble_for_deep()
    log.info("data shapes - train X_seq: %s, static: %s",
             seq["train"]["X_seq"].shape, fm.X_train.shape)

    model, cuts = fit_grud(seq, fm, device)

    save_path = config.MODELS_DIR / "grud_emar.pt"
    torch.save({"state_dict": model.state_dict(), "cuts": cuts,
                 "feature_names": seq["feature_names"]}, save_path)
    log.info("saved %s", save_path)

    # Evaluate
    metrics = evaluate(model, seq, fm, cuts, device)
    horizon_probs = metrics.pop("_horizon_probs")
    surv_test = metrics.pop("_surv_test")
    cuts_used = metrics.pop("_cuts")

    log.info("Antolini C: %.3f", metrics["antolini_c"])
    for h in HORIZONS:
        h_int = int(h)
        a = metrics["horizon_auroc"][h_int]
        b = metrics["horizon_brier"][h_int]
        log.info("h=%dd  AUROC=%.3f [%.3f, %.3f]  Brier=%.3f",
                 h_int, a[0], a[1], a[2], b[0])

    # Paired bootstrap vs medication-summary Cox baseline.
    fm_cox = assemble(cohort_mode="emar", medication_features=True)
    cph, _ = _fit_cox(fm_cox)
    # We need the same probability metric: 1 - S(h | x) from Cox at each horizon.
    from disser.models_baseline import _cox_survival_at as cox_surv_at

    paired = {}
    for h in HORIZONS:
        target = f"mortality_{int(h)}d"
        y_t = pd.to_numeric(fm.y_test[target], errors="coerce").to_numpy().astype(float)
        cox_p = 1.0 - cox_surv_at(cph, fm_cox.X_test, h)
        deep_p = horizon_probs[int(h)]
        diff = _paired_diff(y_t, deep_p, cox_p)
        paired[int(h)] = diff
        log.info("AUROC@%dd diff (deep - cox_meds) = %+.4f [%+.4f, %+.4f]; p=%.3f",
                 int(h), diff["diff"], diff["diff_lo95"], diff["diff_hi95"], diff["p_two_sided"])

    out_json = config.RESULTS_DIR / "deep_metrics.json"
    out_json.write_text(json.dumps({
        "model": "grud_emar",
        "n_train": int(len(seq["train"]["X_seq"])),
        "n_test": int(len(seq["test"]["X_seq"])),
        "antolini_c": metrics["antolini_c"],
        "horizon_auroc": metrics["horizon_auroc"],
        "horizon_auprc": metrics["horizon_auprc"],
        "horizon_brier": metrics["horizon_brier"],
        "horizon_n": metrics["horizon_n"],
        "paired_auroc_deep_minus_cox_meds": paired,
    }, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s", out_json)


def _paired_diff(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
                  n_boot: int = 1000, seed: int = config.SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point_a = evaluation.binary_auroc(y_true, prob_a)
    point_b = evaluation.binary_auroc(y_true, prob_b)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = (
            evaluation.binary_auroc(y_true[idx], prob_a[idx])
            - evaluation.binary_auroc(y_true[idx], prob_b[idx])
        )
    boots = boots[np.isfinite(boots)]
    return {
        "auroc_deep": float(point_a),
        "auroc_cox_meds": float(point_b),
        "diff": float(point_a - point_b),
        "diff_lo95": float(np.percentile(boots, 2.5)),
        "diff_hi95": float(np.percentile(boots, 97.5)),
        "p_two_sided": float(2 * min((boots <= 0).mean(), (boots >= 0).mean())),
        "n_boot": n_boot,
    }


if __name__ == "__main__":
    main()
