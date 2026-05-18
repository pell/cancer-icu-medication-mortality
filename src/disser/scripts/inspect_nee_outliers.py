"""Diagnose extreme NEE values that look clinically implausible (>2 µg/kg/min)."""
from __future__ import annotations

import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.max_rows", 30)
    pd.set_option("display.width", 220)
    events = pd.read_parquet(config.DATA_PROCESSED / "vasopressor_events.parquet")
    print("rows:", len(events), "cols:", list(events.columns))
    print()
    extreme = events[events["nee"] > 2.0].sort_values("nee", ascending=False)
    print(f"events with NEE > 2.0 µg/kg/min: {len(extreme)}")
    cols = ["stay_id", "drug", "rate", "rateuom", "patientweight",
            "amount", "amountuom", "ordercategoryname", "nee", "minutes"]
    print(extreme[cols].head(20).to_string(index=False))
    print()
    print("=== rateuom by drug, top counts ===")
    for d in ["norepinephrine", "epinephrine", "dopamine", "phenylephrine",
              "vasopressin", "angiotensin_ii"]:
        sub = events[events["drug"] == d]
        print(f"\n{d}: {len(sub)} rows")
        print(sub.groupby("rateuom").size().sort_values(ascending=False).head(5))


if __name__ == "__main__":
    main()
