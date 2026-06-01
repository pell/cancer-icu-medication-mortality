"""File-based what-if predictor for the Transformer Hawkes ICU mortality model.

Reads a JSON describing one patient (static features + medication-event
timeline) and prints per-horizon mortality probabilities and a survival curve.
Cross-platform; intended for `python -m disser.scripts.whatif_from_json
--input examples/<file>.json` from the project root.

Required artefacts (both produced by training and shipped alongside the script):
    models/hawkes_emar.pt        - model checkpoint
    models/hawkes_emar.meta.json - feature column order and training medians

JSON schema (see examples/ for filled-in instances):

    {
      "name": "free-text label printed at the top",
      "static": {
        "age": <number, years>,
        "gender": "M" | "F",
        "cancer_stratum": "malignant_solid" | "malignant_haematological"
                        | "in_situ" | "benign" | "uncertain_behaviour"
                        | "unspecified",
        "metastatic": true | false,
        "charlson": <int, Charlson score excluding cancer>,
        "sofa": <int, 0-24>,
        "apache_ii": <int, 0-71>,
        "nee_max": <float, mcg/kg/min>,
        "vasopressor_minutes": <int>,
        "on_vent": true | false,
        "vasopressors": ["norepinephrine", "epinephrine",
                         "dopamine", "phenylephrine", "vasopressin"]
      },
      "events": [
        {"hours": <float, hours since ICU admission>,
         "drug_class": <one of disser.drug_class.class_names()>},
        ...
      ]
    }
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from disser import config
from disser.drug_class import class_names as _class_names

# Torch is imported lazily inside run_prediction() so the script can do its
# JSON validation work even when torch is not installed.

MAX_EVENTS: int = 1024
META_PATH = config.MODELS_DIR / "hawkes_emar.meta.json"
MODEL_PATH = config.MODELS_DIR / "hawkes_emar.pt"

COHORT_BASELINE_30D = 0.184
COHORT_BASELINE_90D = 0.262
COHORT_BASELINE_365D = 0.381

CANCER_STRATA = ("malignant_solid", "malignant_haematological", "in_situ",
                  "benign", "uncertain_behaviour", "unspecified")
VASOPRESSOR_NAMES = ("norepinephrine", "epinephrine", "dopamine",
                      "phenylephrine", "vasopressin")


def _require(d: dict, key: str, where: str):
    if key not in d:
        raise SystemExit(f"{where}: missing required key '{key}'")
    return d[key]


def parse_patient(payload: dict) -> tuple[str, dict, list[tuple[float, str]]]:
    name = str(payload.get("name", "unnamed patient"))
    static_in = _require(payload, "static", "patient")
    events_in = payload.get("events", [])

    valid_classes = set(_class_names())

    s: dict[str, Any] = {}
    s["age"] = float(_require(static_in, "age", "static"))
    s["gender"] = str(_require(static_in, "gender", "static"))
    if s["gender"] not in ("M", "F"):
        raise SystemExit("static.gender must be 'M' or 'F'")
    s["cancer_stratum"] = str(_require(static_in, "cancer_stratum", "static"))
    if s["cancer_stratum"] not in CANCER_STRATA:
        raise SystemExit(
            f"static.cancer_stratum must be one of: {', '.join(CANCER_STRATA)}")
    s["metastatic"] = bool(static_in.get("metastatic", False))
    s["charlson"] = int(_require(static_in, "charlson", "static"))
    s["sofa"] = int(_require(static_in, "sofa", "static"))
    s["apache_ii"] = int(_require(static_in, "apache_ii", "static"))
    s["nee_max"] = float(static_in.get("nee_max", 0.0))
    s["vasopressor_minutes"] = int(static_in.get("vasopressor_minutes", 0))
    s["on_vent"] = bool(static_in.get("on_vent", False))

    chosen = set(static_in.get("vasopressors", []) or [])
    bad = chosen - set(VASOPRESSOR_NAMES)
    if bad:
        raise SystemExit(
            f"unknown vasopressor(s) {sorted(bad)}; "
            f"valid: {', '.join(VASOPRESSOR_NAMES)}")
    for v in VASOPRESSOR_NAMES:
        s[f"on_{v}"] = v in chosen

    events: list[tuple[float, str]] = []
    for i, ev in enumerate(events_in):
        if not isinstance(ev, dict):
            raise SystemExit(f"events[{i}]: must be an object")
        hours = float(_require(ev, "hours", f"events[{i}]"))
        cls = str(_require(ev, "drug_class", f"events[{i}]")).lower()
        if cls not in valid_classes:
            raise SystemExit(
                f"events[{i}].drug_class '{cls}' not recognised; "
                f"see disser.drug_class.class_names()")
        events.append((hours, cls))

    return name, s, events


def build_static_row(s: dict, feature_names: list[str],
                      imputation: dict[str, float]) -> np.ndarray:
    row = np.zeros(len(feature_names), dtype=np.float32)
    for i, c in enumerate(feature_names):
        row[i] = float(imputation.get(c, 0.0))

    numeric = {
        "age_at_intime_frac": s["age"],
        "charlson_score_no_cancer": s["charlson"],
        "sofa_total": s["sofa"],
        "apache_ii": s["apache_ii"],
        "nee_max": s["nee_max"],
        "vasopressor_minutes": s["vasopressor_minutes"],
    }
    booleans = {
        "metastatic": s["metastatic"],
        "on_vent": s["on_vent"],
        **{f"on_{v}": s[f"on_{v}"] for v in VASOPRESSOR_NAMES},
        "has_malignant_solid": s["cancer_stratum"] == "malignant_solid",
        "has_malignant_haematological": s["cancer_stratum"] == "malignant_haematological",
        "has_in_situ": s["cancer_stratum"] == "in_situ",
        "has_benign": s["cancer_stratum"] == "benign",
        "has_uncertain_behaviour": s["cancer_stratum"] == "uncertain_behaviour",
        "has_unspecified": s["cancer_stratum"] == "unspecified",
    }
    one_hots = {
        "gender": s["gender"],
        "cancer_stratum": s["cancer_stratum"],
        "anchor_year_group": "2017 - 2019",
        "admission_type": "EW EMER.",
        "race": "WHITE",
        "insurance": "Medicare",
    }

    for i, c in enumerate(feature_names):
        if c in numeric:
            row[i] = float(numeric[c])
        elif c in booleans:
            row[i] = 1.0 if booleans[c] else 0.0
        elif "__" in c:
            prefix, level = c.split("__", 1)
            row[i] = 1.0 if one_hots.get(prefix) == level else 0.0
    return row


def build_event_arrays(events: list[tuple[float, str]],
                        cls_to_id: dict[str, int]):
    times = np.full((1, MAX_EVENTS), -1.0, dtype=np.float32)
    marks = np.zeros((1, MAX_EVENTS), dtype=np.int64)
    attn = np.zeros((1, MAX_EVENTS), dtype=np.int8)
    for i, (t, c) in enumerate(sorted(events)[:MAX_EVENTS]):
        times[0, i] = float(t)
        marks[0, i] = int(cls_to_id.get(c, 0))
        attn[0, i] = 1
    return times, marks, attn


def print_patient_summary(name: str, s: dict, events: list[tuple[float, str]]):
    print("=" * 72)
    print(f"PATIENT: {name}")
    print("=" * 72)
    print(f"  Age: {s['age']:.0f}    Gender: {s['gender']}    "
          f"Cancer: {s['cancer_stratum']}    Metastatic: {s['metastatic']}")
    print(f"  Charlson: {s['charlson']}    SOFA: {s['sofa']}    "
          f"APACHE II: {s['apache_ii']}")
    print(f"  NEE max: {s['nee_max']:.2f} mcg/kg/min    "
          f"Vasopressor minutes: {s['vasopressor_minutes']}    "
          f"On vent: {s['on_vent']}")
    active_vp = [v for v in VASOPRESSOR_NAMES if s[f"on_{v}"]]
    if active_vp:
        print(f"  Vasopressors: {', '.join(active_vp)}")
    print(f"  Medication events: {len(events)}")
    if events:
        first_few = ", ".join(f"{t:.1f}h:{c}" for t, c in sorted(events)[:5])
        print(f"    first events: {first_few}{' ...' if len(events) > 5 else ''}")


def run_prediction(name: str, s: dict, events: list[tuple[float, str]]) -> None:
    print_patient_summary(name, s, events)

    if not META_PATH.exists():
        raise SystemExit(f"missing schema file: {META_PATH}")
    if not MODEL_PATH.exists():
        raise SystemExit(f"missing model checkpoint: {MODEL_PATH}")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    feature_names = list(meta["feature_names"])
    imputation = {k: float(v) for k, v in meta["numeric_imputation"].items()}
    static_row = build_static_row(s, feature_names, imputation)[None, :]

    import torch
    from disser.models_deep import (
        survival_at_horizon, survival_curves_from_logits,
    )
    from disser.models_hawkes import TransformerSurv, _build_class_to_id

    times, marks, attn = build_event_arrays(events, _build_class_to_id())
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    cuts = np.asarray(ckpt["cuts"], dtype=np.float64)
    n_bins = len(cuts) - 1
    model = TransformerSurv(
        n_classes=len(_class_names()),
        n_static_features=static_row.shape[1],
        n_bins=n_bins,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(
            torch.from_numpy(times),
            torch.from_numpy(marks),
            torch.from_numpy(attn).long(),
            torch.from_numpy(static_row),
        )
        surv = survival_curves_from_logits(logits).numpy()

    mort = {h: float(1.0 - survival_at_horizon(surv, cuts, h)[0])
            for h in (30, 90, 365)}

    print()
    print("PREDICTION")
    print("-" * 72)
    print(f"  Mortality at  30 days:   {mort[30] * 100:5.1f}%   "
          f"(cohort baseline {COHORT_BASELINE_30D * 100:.1f}%)")
    print(f"  Mortality at  90 days:   {mort[90] * 100:5.1f}%   "
          f"(cohort baseline {COHORT_BASELINE_90D * 100:.1f}%)")
    print(f"  Mortality at 365 days:   {mort[365] * 100:5.1f}%   "
          f"(cohort baseline {COHORT_BASELINE_365D * 100:.1f}%)")

    print()
    print("Survival curve  (bin centre, day  |  P(alive))")
    centres = 0.5 * (cuts[:-1] + cuts[1:])
    for c, p in zip(centres, surv[0]):
        bar = "#" * int(round(40 * float(p)))
        print(f"  {c:6.0f}d   {float(p) * 100:5.1f}%  |{bar:<40}|")

    print()
    print("INTERPRETATION")
    print("-" * 72)
    ratio = mort[30] / COHORT_BASELINE_30D
    if ratio > 1.5:
        flag = "above-average 30-day risk"
    elif ratio < 0.5:
        flag = "below-average 30-day risk"
    else:
        flag = "typical 30-day risk"
    print(f"This patient: {flag} "
          f"({mort[30] * 100:.1f}% vs {COHORT_BASELINE_30D * 100:.1f}% cohort mean).")
    print(f"The model saw {len(events)} medication event(s) plus the static snapshot,")
    print("and converted them to a discrete-time hazard curve via a 2-layer Transformer")
    print("encoder over marked events combined with an MLP over static features.")
    if len(events) < 30:
        print()
        print("CAVEAT: training-set patients have a median ~150 medication events over")
        print("their ICU stay. A short synthetic event list is out of distribution and")
        print("the point estimate can swing widely; treat the curve as illustrative.")
    print()
    print("Held-out test-set performance for context: AUROC 0.88 / 0.84 / 0.82 at")
    print("30/90/365 days; Brier 0.080 / 0.124 / 0.165. Multi-seed 30d AUROC is")
    print("0.876 +/- 0.011, so treat the point estimate as +/-5 percentage points.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="What-if ICU mortality prediction from a patient JSON file.")
    parser.add_argument(
        "--input", "-i", type=Path, required=True,
        help="Path to a patient JSON file (see examples/).")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    name, static, events = parse_patient(payload)
    run_prediction(name, static, events)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
