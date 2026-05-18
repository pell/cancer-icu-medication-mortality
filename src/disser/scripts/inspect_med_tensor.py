"""Inspect the hourly medication tensor for structure and sanity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.width", 220)
    data = np.load(config.DATA_PROCESSED / "med_hourly.npz", allow_pickle=True)
    X = data["X"]
    mask = data["mask"]
    stay_ids = data["stay_ids"]
    feat_names = data["feature_names"].tolist()

    print(f"X shape: {X.shape}, mask shape: {mask.shape}, n_features: {len(feat_names)}")
    print()
    print("First 24h coverage per stay:")
    cov_24h = mask[:, :24].sum(axis=1)
    print(f"  median hours with events in 24h: {np.median(cov_24h):.1f}")
    print(f"  mean: {cov_24h.mean():.2f}, max: {int(cov_24h.max())}")
    print(f"  stays with zero events in first 24h: {int((cov_24h == 0).sum())}")
    print()
    print(f"Hours-of-stay distribution (any event up to hour h):")
    cov_total = mask.sum(axis=1)
    for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]:
        print(f"  q{int(q*100)}: {int(np.quantile(cov_total, q))}")
    print()
    print("Feature names:")
    for j, n in enumerate(feat_names):
        print(f"  [{j:2d}] {n}")
    print()
    # First 24-h aggregates
    df = pd.DataFrame({"stay_id": stay_ids})
    n_active_idx = feat_names.index("n_active_drugs")
    n_total_idx = feat_names.index("n_total_events")
    df["distinct_drugs_24h"] = X[:, :24, n_active_idx].sum(axis=1)
    df["total_events_24h"] = X[:, :24, n_total_idx].sum(axis=1)
    print("First-24h aggregates (per stay):")
    print(df[["distinct_drugs_24h", "total_events_24h"]].describe().round(2))
    print()
    # Top class exposure in first 24h
    print("Per-class first-24h exposure (any administration, % of stays):")
    classes = [n for n in feat_names if n.startswith("on_")]
    for cls in classes:
        idx = feat_names.index(cls)
        exposed = (X[:, :24, idx].max(axis=1) > 0).mean()
        print(f"  {cls:30s} {100 * exposed:5.1f}%")


if __name__ == "__main__":
    main()
