"""Compile a single dissertation-ready results table across all models.

Pulls from:
  - results/baseline_metrics.json (full-cohort baselines)
  - results/medication_baseline_metrics.json (eMAR Cox-static and Cox+meds)
  - results/deep_metrics.json (eMAR GRU)
  - results/hawkes_metrics.json (eMAR Transformer Hawkes)
  - results/hawkes_sensitivity_truncation.csv (Hawkes truncation sensitivity)

Outputs:
  - results/all_models_comparison.csv
  - results/all_models_comparison.md (markdown table for the dissertation)
"""
from __future__ import annotations

import json

import pandas as pd

from disser import config


def main() -> None:
    pd.set_option("display.width", 220)
    rows: list[dict] = []

    base = json.loads((config.RESULTS_DIR / "baseline_metrics.json").read_text())
    rows.append({
        "cohort": "full", "model": "Cox PH", "features": "static",
        "1y_C": base["cox"]["harrell_c"][0],
        "1y_C_ci": f"[{base['cox']['harrell_c'][1]:.3f}, {base['cox']['harrell_c'][2]:.3f}]",
        "auroc_30d": base["cox"]["horizon_auroc"]["30"][0],
        "auroc_90d": base["cox"]["horizon_auroc"]["90"][0],
        "auroc_365d": base["cox"]["horizon_auroc"]["365"][0],
        "brier_365d": base["cox"]["horizon_brier"]["365"][0],
    })
    rows.append({
        "cohort": "full", "model": "Logistic", "features": "static",
        "1y_C": None, "1y_C_ci": None,
        "auroc_30d": base["logistic"]["30"]["auroc"][0],
        "auroc_90d": base["logistic"]["90"]["auroc"][0],
        "auroc_365d": base["logistic"]["365"]["auroc"][0],
        "brier_365d": base["logistic"]["365"]["brier"][0],
    })
    rows.append({
        "cohort": "full", "model": "RSF", "features": "static",
        "1y_C": base["rsf"]["harrell_c"][0],
        "1y_C_ci": f"[{base['rsf']['harrell_c'][1]:.3f}, {base['rsf']['harrell_c'][2]:.3f}]",
        "auroc_30d": base["rsf"]["horizon_auroc"]["30"][0],
        "auroc_90d": base["rsf"]["horizon_auroc"]["90"][0],
        "auroc_365d": base["rsf"]["horizon_auroc"]["365"][0],
        "brier_365d": None,
    })

    med = json.loads((config.RESULTS_DIR / "medication_baseline_metrics.json").read_text())
    cs = med["cox_static"]
    cm = med["cox_meds"]
    for label, sub in [("Cox PH (eMAR)", cs), ("Cox PH + meds (eMAR)", cm)]:
        rows.append({
            "cohort": "emar",
            "model": label,
            "features": "static" if "+ meds" not in label else "static + 24/72h med summary",
            "1y_C": sub["harrell_c"][0],
            "1y_C_ci": f"[{sub['harrell_c'][1]:.3f}, {sub['harrell_c'][2]:.3f}]",
            "auroc_30d": sub["horizon_auroc"]["30"][0],
            "auroc_90d": sub["horizon_auroc"]["90"][0],
            "auroc_365d": sub["horizon_auroc"]["365"][0],
            "brier_365d": sub["horizon_brier"]["365"][0],
        })

    deep = json.loads((config.RESULTS_DIR / "deep_metrics.json").read_text())
    rows.append({
        "cohort": "emar", "model": "GRU + static", "features": "hourly tensor (168h)",
        "1y_C": deep["antolini_c"], "1y_C_ci": "Antolini",
        "auroc_30d": deep["horizon_auroc"]["30"][0],
        "auroc_90d": deep["horizon_auroc"]["90"][0],
        "auroc_365d": deep["horizon_auroc"]["365"][0],
        "brier_365d": deep["horizon_brier"]["365"][0],
    })

    hawkes = json.loads((config.RESULTS_DIR / "hawkes_metrics.json").read_text())
    rows.append({
        "cohort": "emar", "model": "Transformer Hawkes",
        "features": f"marked events ({hawkes['max_events']} max)",
        "1y_C": hawkes["antolini_c"], "1y_C_ci": "Antolini",
        "auroc_30d": hawkes["horizon_auroc"]["30"][0],
        "auroc_90d": hawkes["horizon_auroc"]["90"][0],
        "auroc_365d": hawkes["horizon_auroc"]["365"][0],
        "brier_365d": hawkes["horizon_brier"]["365"][0],
    })

    df = pd.DataFrame(rows)
    csv_path = config.RESULTS_DIR / "all_models_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(df.round(3).to_string(index=False))
    print()
    print(f"wrote {csv_path}")

    # Markdown for the dissertation
    md_lines = [
        "| Cohort | Model | Features | 1y C-index | 30d AUROC | 90d AUROC | 365d AUROC | 365d Brier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        c = "{:.3f}".format(r["1y_C"]) if pd.notna(r["1y_C"]) else "—"
        b = "{:.3f}".format(r["brier_365d"]) if pd.notna(r["brier_365d"]) else "—"
        md_lines.append(
            f"| {r['cohort']} | {r['model']} | {r['features']} | {c} | "
            f"{r['auroc_30d']:.3f} | {r['auroc_90d']:.3f} | {r['auroc_365d']:.3f} | {b} |"
        )
    md_path = config.RESULTS_DIR / "all_models_comparison.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"wrote {md_path}")
    print()
    # Highlight: paired-bootstrap differences for the Hawkes model
    print("Hawkes vs Cox-static (Holm-adjusted):")
    for h in (30, 90, 365):
        v = hawkes["vs_cox_static_auroc"][str(h)]
        ph = hawkes["holm_adjusted_p"][f"vs_cox_static_{h}d"]
        flag = "**" if ph < 0.05 else "  "
        print(f"  {flag} h={h:3d}d  diff={v['diff']:+.3f} [{v['diff_lo95']:+.3f}, {v['diff_hi95']:+.3f}]  p_holm={ph:.3f}")
    print()
    print("Hawkes vs Cox+meds (Holm-adjusted):")
    for h in (30, 90, 365):
        v = hawkes["vs_cox_meds_auroc"][str(h)]
        ph = hawkes["holm_adjusted_p"][f"vs_cox_meds_{h}d"]
        flag = "**" if ph < 0.05 else "  "
        print(f"  {flag} h={h:3d}d  diff={v['diff']:+.3f} [{v['diff_lo95']:+.3f}, {v['diff_hi95']:+.3f}]  p_holm={ph:.3f}")


if __name__ == "__main__":
    main()
