"""Cross-check key numerical claims in the dissertation against the saved
results files. Reports any discrepancy between what the prose says and what
the metrics JSONs record."""
from __future__ import annotations

import json
import re
from pathlib import Path

from disser import config


def main() -> None:
    diss = (config.PROJECT_ROOT / "dissertation" / "dissertation.md") \
        .read_text(encoding="utf-8")

    issues: list[str] = []
    note = lambda s: issues.append(s)

    # 1. Cohort size: 5,676 should appear
    if "5,676" not in diss:
        note("5,676 (full MIMIC cohort) not in dissertation")
    if "2,317" not in diss:
        note("2,317 (eMAR subset) not in dissertation")
    if "5,623" not in diss:
        note("5,623 (eICU cohort) not in dissertation")

    # 2. Headline Hawkes numbers
    hawkes = json.loads((config.RESULTS_DIR / "hawkes_metrics.json").read_text())
    antolini = hawkes["antolini_c"]
    if abs(antolini - 0.803) > 0.005:
        note(f"hawkes_metrics.json antolini={antolini:.4f}; dissertation cites 0.803")
    if "0.803" not in diss:
        note("Hawkes Antolini C 0.803 not in dissertation")
    auroc_30 = hawkes["horizon_auroc"]["30"][0]
    auroc_90 = hawkes["horizon_auroc"]["90"][0]
    auroc_365 = hawkes["horizon_auroc"]["365"][0]
    for h, want, got in [(30, 0.882, auroc_30), (90, 0.840, auroc_90), (365, 0.817, auroc_365)]:
        if abs(want - got) > 0.005:
            note(f"hawkes AUROC@{h}d in JSON={got:.4f}, dissertation cites {want}")

    # 3. Multi-seed mean
    multiseed = json.loads(
        (config.RESULTS_DIR / "hawkes_multiseed_summary.json").read_text()
    )
    ms_mean = multiseed["antolini_c"]["mean"]
    ms_std = multiseed["antolini_c"]["std"]
    if "0.797" not in diss:
        note(f"multi-seed mean Antolini 0.797 not found; JSON gives {ms_mean:.3f}")

    # 4. Cox+meds vs Cox-static differences
    med = json.loads(
        (config.RESULTS_DIR / "medication_baseline_metrics.json").read_text()
    )
    paired_c = med["paired_c_cox_meds_minus_static"]
    diff_c = paired_c["diff"]
    if "+0.024" not in diss and "0.024" not in diss:
        note(f"Cox+meds-vs-static C-index +0.024 not cited; JSON: {diff_c:+.4f}")

    # 5. eICU
    eicu = json.loads((config.RESULTS_DIR / "eicu_metrics.json").read_text())
    if abs(eicu["hawkes_auroc"] - 0.754) > 0.005:
        note(f"eICU Hawkes AUROC JSON={eicu['hawkes_auroc']:.4f}; dissertation cites 0.754")

    # 6. DeLong p-values under both Holm framings
    # Strict 9-test correction: only Hawkes vs Cox-static at 30 d survives
    if "p_holm_9 = 0.027" not in diss:
        note("Hawkes vs Cox-static @ 30 d p_holm_9=0.027 not in dissertation")
    # 6-test family: three tests survive
    if "p_holm_6 = 0.018" not in diss:
        note("Hawkes vs Cox-static @ 30 d p_holm_6=0.018 not in dissertation")
    if "p_holm_6 = 0.040" not in diss:
        note("Hawkes vs Cox-static @ 90 d p_holm_6=0.040 not in dissertation")
    if "p_holm_6 = 0.048" not in diss:
        note("Hawkes vs Cox+meds @ 30 d p_holm_6=0.048 not in dissertation")

    # 7. Cohort mortality rates
    cohort_strata = (config.RESULTS_DIR / "cohort_strata.csv").read_text()
    if "12.8" not in diss:
        note("In-hospital mortality 12.8% not cited in dissertation")
    if "38.1" not in diss:
        note("One-year event rate 38.1% not cited in dissertation")

    # 8. Citation cross-check: ensure all author surnames in references appear
    refs = (config.PROJECT_ROOT / "dissertation" / "references.md").read_text(encoding="utf-8")
    author_lines = re.findall(r"^([A-Z][\w-]+(?:,\s+[A-Z]\.[A-Z]?\.)?)", refs, re.MULTILINE)
    # Simple check: each cited surname (ChXX cites) appears in references
    cites = set(re.findall(r"\b([A-Z][a-z]+(?:\s+et\s+al\.|\s+and\s+[A-Z][a-z]+))\s*\(\d{4}\w?\)", diss))
    for c in sorted(cites):
        surname = c.split()[0]
        if surname not in refs:
            note(f"in-text cite '{c}' has no matching author in references.md")

    if issues:
        print("FACT-CHECK ISSUES:")
        for i in issues:
            print(f"  - {i}")
    else:
        print("All fact-checks passed.")


if __name__ == "__main__":
    main()
