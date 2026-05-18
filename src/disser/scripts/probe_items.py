"""Probe d_items and d_labitems for the itemids we need for SOFA/APACHE II."""
from __future__ import annotations

import pandas as pd

from disser import config


WANTED_VITAL_LABELS = [
    "heart rate",
    "respiratory rate",
    "temperature",
    "non invasive blood pressure",
    "arterial blood pressure",
    "o2 saturation",
    "fio2",
    "fraction inspired",
    "gcs",
    "glasgow coma",
    "urine",
    "ventilator mode",
    "ventilator setting",
]

WANTED_LAB_LABELS = [
    "creatinine",
    "bilirubin",
    "platelet",
    "white blood",
    "hemoglobin",
    "hematocrit",
    "sodium",
    "potassium",
    "glucose",
    "po2",
    "pao2",
    "pco2",
    "ph",
    "bicarbonate",
    "hco3",
]


def main() -> None:
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 220)

    print("=== d_items ===")
    items = pd.read_csv(config.icu_path("d_items"), compression="gzip")
    print("columns:", list(items.columns))
    print("shape:", items.shape)
    pat = "|".join(WANTED_VITAL_LABELS)
    matches = items[items["label"].str.lower().str.contains(pat, na=False)]
    print(f"matched {len(matches)} items for vitals/GCS/ventilator/urine\n")
    print(matches[["itemid", "label", "category", "param_type", "linksto"]]
          .sort_values(["category", "label"]).to_string(index=False))

    print()
    print("=== d_labitems ===")
    labs = pd.read_csv(config.hosp_path("d_labitems"), compression="gzip")
    print("columns:", list(labs.columns))
    print("shape:", labs.shape)
    pat = "|".join(WANTED_LAB_LABELS)
    matches = labs[labs["label"].str.lower().str.contains(pat, na=False)]
    print(f"matched {len(matches)} lab items\n")
    print(matches[["itemid", "label", "fluid", "category"]]
          .sort_values(["category", "fluid", "label"]).to_string(index=False))


if __name__ == "__main__":
    main()
