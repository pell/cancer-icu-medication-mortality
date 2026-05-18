"""Probe eICU-CRD 2.0 schema for the tables we need."""
from __future__ import annotations

import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)

    tables = [
        "patient", "diagnosis", "medication", "infusionDrug",
        "apachePatientResult", "apacheApsVar",
    ]
    for t in tables:
        path = config.eicu_path(t)
        print(f"=== {t} ({path.stat().st_size / 1e6:.1f} MB compressed) ===")
        head = pd.read_csv(path, compression="gzip", nrows=4)
        print("columns:", list(head.columns))
        print(head.to_string(index=False))
        print()


if __name__ == "__main__":
    main()
