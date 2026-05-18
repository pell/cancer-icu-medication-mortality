"""Inspect Schoenfeld proportional-hazards test results."""
from __future__ import annotations

import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.width", 220)
    df = pd.read_csv(config.RESULTS_DIR / "cox_ph_test.csv", index_col=0)
    df["abs_z"] = df["test_statistic"].abs()
    print("PH test summary, top 12 by |z|:")
    print(df.sort_values("abs_z", ascending=False)[["test_statistic", "p", "abs_z"]]
          .head(12).to_string())
    pass_rate = float((df["p"] > 0.05).mean())
    print()
    print(f"covariates with PH respected (p > 0.05): {pass_rate:.2f}")
    print(f"violators (p < 0.05): n = {int((df['p'] < 0.05).sum())} of {len(df)}")
    print(f"strong violators (p < 0.01): n = {int((df['p'] < 0.01).sum())}")


if __name__ == "__main__":
    main()
