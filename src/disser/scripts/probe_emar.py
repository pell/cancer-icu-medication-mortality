"""Probe eMAR structure and event_txt categories before designing the extraction."""
from __future__ import annotations

import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.max_rows", 80)
    pd.set_option("display.width", 220)

    print("=== emar header (5 rows) ===")
    head = pd.read_csv(config.hosp_path("emar"), compression="gzip", nrows=5)
    print("columns:", list(head.columns))
    print(head.to_string(index=False))
    print()

    print("=== emar_detail header (5 rows) ===")
    head_d = pd.read_csv(config.hosp_path("emar_detail"), compression="gzip", nrows=5)
    print("columns:", list(head_d.columns))
    print(head_d.head(5).to_string(index=False))
    print()

    print("=== sampling 500k emar rows for event_txt distribution ===")
    sample = pd.read_csv(config.hosp_path("emar"), compression="gzip",
                         nrows=500_000, usecols=["event_txt"])
    print(sample["event_txt"].value_counts().head(30).to_string())
    print()
    print(f"unique event_txt in 500k sample: {sample['event_txt'].nunique()}")


if __name__ == "__main__":
    main()
