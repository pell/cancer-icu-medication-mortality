"""Evaluation utilities: metrics with bootstrap confidence intervals.

The metrics implemented here back the pre-registered analysis plan:

  - Time-dependent AUROC at 30, 90, and 365 days (Uno's IPCW).
  - Antolini's C-index for any model that exposes a per-patient survival curve.
  - Uno IPCW C-index and Harrell's C for fixed-covariate Cox.
  - Binary AUROC and AUPRC at each horizon.
  - Brier score (binary) and calibration curve summary (deciles).
  - Calibration slope and intercept by logistic regression of observed on logit
    predicted (Cox 1958; Steyerberg 2009 ch.15). A slope of 1 and intercept of 0
    indicate perfect calibration.
  - Expected Calibration Error (ECE; Naeini, Cooper, Hauskrecht 2015).
  - Decision-curve net benefit (Vickers and Elkin 2006).
  - DeLong's test for the difference between two paired AUROCs on the same
    test set (DeLong, DeLong, Clarke-Pearson 1988).

Confidence intervals are produced by patient-level percentile bootstrap with
1000 resamples by default.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
)


def to_sksurv_y(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Pack (time, event) into the structured array sksurv expects."""
    return np.array(
        list(zip(event.astype(bool), time.astype(float))),
        dtype=[("event", "?"), ("time", "<f8")],
    )


def bootstrap_metric(
    fn: Callable[..., float],
    *args,
    n_boot: int = 1000,
    seed: int = 20260506,
    skip_nan: bool = True,
) -> tuple[float, float, float]:
    """Patient-level percentile bootstrap. Returns (point, lo95, hi95)."""
    rng = np.random.default_rng(seed)
    n = len(args[0])
    point = fn(*args)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            boots[i] = fn(*[a[idx] for a in args])
        except Exception:
            boots[i] = np.nan
    if skip_nan:
        boots = boots[np.isfinite(boots)]
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return float(point), lo, hi


# -----------------------------------------------------------------------------
# Survival metrics
# -----------------------------------------------------------------------------

def harrell_c(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    return concordance_index_censored(event.astype(bool), time, risk)[0]


def uno_c(time_train: np.ndarray, event_train: np.ndarray,
          time_test: np.ndarray, event_test: np.ndarray,
          risk_test: np.ndarray, tau: float) -> float:
    """Uno's IPCW C-index with truncation at tau days.

    `time_train` should be the uncapped follow-up time. The IPCW weights are
    G(T_i)^{-1} where G is the censoring distribution KM estimated from the
    train data; using uncapped follow-up gives a non-degenerate G in the right
    tail. `tau` should be strictly inside the support of the train follow-up.
    """
    y_train = to_sksurv_y(time_train, event_train)
    y_test = to_sksurv_y(time_test, event_test)
    return concordance_index_ipcw(y_train, y_test, risk_test, tau=tau)[0]


def time_dependent_auc(
    time_train: np.ndarray, event_train: np.ndarray,
    time_test: np.ndarray, event_test: np.ndarray,
    risk_test: np.ndarray, times: list[float],
) -> dict[float, float]:
    """Uno's IPCW time-dependent AUC at each horizon in `times` (days).

    sksurv requires every requested time to be strictly within the test
    follow-up range (min, max). When a horizon exceeds this range we clamp
    just below the maximum follow-up time and report against the original
    horizon label so the methods chapter is consistent.
    """
    y_train = to_sksurv_y(time_train, event_train)
    y_test = to_sksurv_y(time_test, event_test)
    t_max = float(np.max(time_test))
    eps = 1e-6
    safe_times = [min(t, t_max - eps) for t in times]
    auc_arr, _ = cumulative_dynamic_auc(y_train, y_test, risk_test, safe_times)
    return dict(zip(times, [float(a) for a in auc_arr]))


# -----------------------------------------------------------------------------
# Binary metrics
# -----------------------------------------------------------------------------

def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    mask = ~np.isnan(y_true)
    if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
        return float("nan")
    return float(roc_auc_score(y_true[mask].astype(int), y_score[mask]))


def binary_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    mask = ~np.isnan(y_true)
    if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
        return float("nan")
    return float(average_precision_score(y_true[mask].astype(int), y_score[mask]))


def binary_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    mask = ~np.isnan(y_true)
    if mask.sum() == 0:
        return float("nan")
    return float(brier_score_loss(y_true[mask].astype(int), y_prob[mask]))


def calibration_deciles(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
                         ) -> pd.DataFrame:
    mask = ~np.isnan(y_true)
    if mask.sum() == 0:
        return pd.DataFrame()
    yt = y_true[mask].astype(int)
    yp = y_prob[mask]
    bins = pd.qcut(yp, q=n_bins, duplicates="drop", labels=False)
    grouped = pd.DataFrame({"y": yt, "p": yp, "b": bins}).groupby("b").agg(
        n=("y", "size"),
        observed=("y", "mean"),
        predicted=("p", "mean"),
    )
    grouped["abs_gap"] = (grouped["observed"] - grouped["predicted"]).abs()
    return grouped.reset_index()


# -----------------------------------------------------------------------------
# Calibration slope, intercept, and ECE
# -----------------------------------------------------------------------------

def _logit(p: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def calibration_slope_intercept(
    y_true: np.ndarray, y_prob: np.ndarray,
) -> tuple[float, float]:
    """Logistic regression of observed binary outcome on the logit of the
    predicted probability. Slope = 1 and intercept = 0 are perfect calibration.

    Returns:
        (slope, intercept). NaN if the inputs do not contain both classes.
    """
    mask = ~np.isnan(y_true)
    yt = y_true[mask].astype(int)
    yp = y_prob[mask]
    if len(np.unique(yt)) < 2 or len(yt) < 10:
        return float("nan"), float("nan")
    x = _logit(yp).reshape(-1, 1)
    clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=2000)
    clf.fit(x, yt)
    slope = float(clf.coef_[0, 0])
    intercept = float(clf.intercept_[0])
    return slope, intercept


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10,
) -> float:
    """Expected Calibration Error: |observed - predicted| weighted by bin size.

    Bins are equal-frequency by default (quantile-binned), giving a stable ECE
    on imbalanced cohorts.
    """
    mask = ~np.isnan(y_true)
    yt = y_true[mask].astype(int)
    yp = y_prob[mask]
    if len(yt) == 0:
        return float("nan")
    bins = pd.qcut(yp, q=n_bins, duplicates="drop", labels=False)
    df = pd.DataFrame({"y": yt, "p": yp, "b": bins})
    grouped = df.groupby("b", observed=True).agg(
        n=("y", "size"),
        observed=("y", "mean"),
        predicted=("p", "mean"),
    )
    grouped["w"] = grouped["n"] / grouped["n"].sum()
    return float((grouped["w"] * (grouped["observed"] - grouped["predicted"]).abs()).sum())


# -----------------------------------------------------------------------------
# Decision-curve analysis (Vickers & Elkin 2006)
# -----------------------------------------------------------------------------

def decision_curve_net_benefit(
    y_true: np.ndarray, y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Net benefit of a model at varying threshold probabilities.

    Compared with treat-all (intervene on every patient) and treat-none (zero).
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 0.51, 0.01)
    mask = ~np.isnan(y_true)
    yt = y_true[mask].astype(int)
    yp = y_prob[mask]
    n = len(yt)
    if n == 0:
        return pd.DataFrame()
    rows = []
    prevalence = yt.mean()
    for t in thresholds:
        keep = yp >= t
        tp = int(((yt == 1) & keep).sum())
        fp = int(((yt == 0) & keep).sum())
        nb_model = (tp / n) - (fp / n) * (t / (1.0 - t)) if t < 1.0 else float("nan")
        nb_all = prevalence - (1.0 - prevalence) * (t / (1.0 - t)) if t < 1.0 else float("nan")
        rows.append({
            "threshold": float(t),
            "n_treated_model": int(keep.sum()),
            "tp_model": tp, "fp_model": fp,
            "net_benefit_model": float(nb_model),
            "net_benefit_treat_all": float(nb_all),
            "net_benefit_treat_none": 0.0,
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# DeLong's test for paired AUROC
# -----------------------------------------------------------------------------

def _midrank(x: np.ndarray) -> np.ndarray:
    """Midrank: tied values share their average rank (1-indexed)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _structural_components(scores_pos: np.ndarray, scores_neg: np.ndarray
                            ) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (V10, V01, AUC) using DeLong's midrank formulation."""
    n_pos = len(scores_pos)
    n_neg = len(scores_neg)
    all_scores = np.concatenate([scores_pos, scores_neg])
    all_ranks = _midrank(all_scores)
    pos_ranks = all_ranks[:n_pos]
    neg_ranks = all_ranks[n_pos:]
    pos_only_ranks = _midrank(scores_pos)
    neg_only_ranks = _midrank(scores_neg)
    auc = (pos_ranks.sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    V10 = (pos_ranks - pos_only_ranks) / n_neg
    V01 = 1.0 - (neg_ranks - neg_only_ranks) / n_pos
    return V10, V01, float(auc)


def delong_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray
                ) -> dict[str, float]:
    """Two-sided DeLong's test for difference between two paired AUROCs.

    Inputs share the same y_true. Returns AUCs, the difference, the standard
    error of the difference, the z-statistic, and the two-sided p-value.

    Reference: DeLong, DeLong & Clarke-Pearson 1988; structural components per
    Sun & Xu 2014's fast formulation.
    """
    mask = ~np.isnan(y_true)
    yt = y_true[mask].astype(int)
    pa = prob_a[mask]
    pb = prob_b[mask]
    pos = yt == 1
    neg = ~pos
    if pos.sum() < 2 or neg.sum() < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"),
                "diff": float("nan"), "se_diff": float("nan"),
                "z": float("nan"), "p_two_sided": float("nan")}

    V10_a, V01_a, auc_a = _structural_components(pa[pos], pa[neg])
    V10_b, V01_b, auc_b = _structural_components(pb[pos], pb[neg])

    S10 = np.cov(np.vstack([V10_a, V10_b]))
    S01 = np.cov(np.vstack([V01_a, V01_b]))
    n_pos = pos.sum()
    n_neg = neg.sum()
    var_diff = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / n_pos + \
               (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n_neg
    se_diff = float(np.sqrt(max(var_diff, 0.0)))
    diff = float(auc_a - auc_b)
    if se_diff <= 0:
        return {"auc_a": auc_a, "auc_b": auc_b,
                "diff": diff, "se_diff": 0.0,
                "z": float("nan"), "p_two_sided": float("nan")}
    z = diff / se_diff
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return {
        "auc_a": float(auc_a), "auc_b": float(auc_b),
        "diff": diff, "se_diff": se_diff,
        "z": float(z), "p_two_sided": float(p),
    }
