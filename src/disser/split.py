"""Patient-level train / val / test split, stratified by outcome and cancer category.

The cohort uses one row per patient (the index ICU stay), so a patient-level
split here is equivalent to a row-level split. The stratification is on the
composite (one-year mortality x cancer stratum), which keeps haematological
patients balanced across folds in addition to the mortality balance.

Run:
    python -m disser.split

Output:
    data/processed/split.parquet       subject_id -> {train,val,test}
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from disser import config
from disser.baseline import load_baseline

log = logging.getLogger(__name__)


def assign_split(seed: int = config.SEED) -> pd.DataFrame:
    """Return DataFrame with columns subject_id, split, with values train/val/test."""
    df = load_baseline()
    n = len(df)

    # Composite stratum: outcome at the primary horizon x cancer stratum.
    df = df.copy()
    df["_stratum"] = (
        df["event_indicator_1y"].astype("Int8").astype(str)
        + "|"
        + df["cancer_stratum"].astype(str)
    )

    counts = df["_stratum"].value_counts()
    log.info("composite stratum counts (top 12):\n%s",
             counts.head(12).to_string())

    # Some strata may have just 1-2 patients (e.g. in_situ x event), which
    # breaks stratified splitting. Collapse strata with < 4 members into a
    # single "rare" bucket. They will be assigned at random within that bucket.
    rare = counts[counts < 4].index
    df["_stratum"] = df["_stratum"].where(~df["_stratum"].isin(rare), other="rare")

    # First split: training (70%) vs holdout (30%).
    train_df, holdout_df = train_test_split(
        df,
        train_size=config.TRAIN_FRAC,
        random_state=seed,
        stratify=df["_stratum"],
    )
    # Second split: validation (50% of holdout = 15% of total) vs test.
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=config.TEST_FRAC / (config.VAL_FRAC + config.TEST_FRAC),
        random_state=seed,
        stratify=holdout_df["_stratum"],
    )

    out = pd.DataFrame({
        "subject_id": np.concatenate([
            train_df["subject_id"].to_numpy(),
            val_df["subject_id"].to_numpy(),
            test_df["subject_id"].to_numpy(),
        ]),
        "split": (
            ["train"] * len(train_df) + ["val"] * len(val_df) + ["test"] * len(test_df)
        ),
    })
    assert out["subject_id"].is_unique
    assert len(out) == n

    log.info(
        "split sizes: train=%d (%.1f%%), val=%d (%.1f%%), test=%d (%.1f%%)",
        len(train_df), 100 * len(train_df) / n,
        len(val_df), 100 * len(val_df) / n,
        len(test_df), 100 * len(test_df) / n,
    )

    # Per-split outcome and stratum balance
    rep = out.merge(df[["subject_id", "event_indicator_1y", "cancer_stratum"]],
                    on="subject_id", how="left")
    log.info("event_rate(1y) by split: %s",
             rep.groupby("split")["event_indicator_1y"].mean().round(3).to_dict())
    log.info("cancer_stratum count by split:\n%s",
             rep.groupby(["split", "cancer_stratum"], observed=True)
                .size().unstack(fill_value=0).to_string())

    return out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "split.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    config.set_seeds(config.SEED)
    out = assign_split()
    path = config.DATA_PROCESSED / "split.parquet"
    out.to_parquet(path, index=False)
    log.info("wrote %s (%d rows)", path, len(out))


if __name__ == "__main__":
    main()
