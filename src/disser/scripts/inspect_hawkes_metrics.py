"""Inspect the saved Hawkes metrics JSON."""
from __future__ import annotations

import json

from disser import config


def main() -> None:
    d = json.loads((config.RESULTS_DIR / "hawkes_metrics.json").read_text())
    print("max_events:", d.get("max_events"))
    print("antolini_c:", d.get("antolini_c"))
    print("truncated_counts:", d.get("truncated_counts"))
    print()
    print("Holm-adjusted p-values across 6 paired tests:")
    for k, v in sorted(d.get("holm_adjusted_p", {}).items()):
        flag = "**" if v < 0.05 else "  "
        print(f"  {flag} {k:25s}  p_holm={v:.4f}")
    print()
    print("vs cox-static:")
    for h, v in d.get("vs_cox_static_auroc", {}).items():
        print(
            f"  h={h}d  diff={v['diff']:+.4f} "
            f"[{v['diff_lo95']:+.4f}, {v['diff_hi95']:+.4f}] "
            f"raw_p={v['p_two_sided']:.4f}"
        )
    print()
    print("vs cox+meds:")
    for h, v in d.get("vs_cox_meds_auroc", {}).items():
        print(
            f"  h={h}d  diff={v['diff']:+.4f} "
            f"[{v['diff_lo95']:+.4f}, {v['diff_hi95']:+.4f}] "
            f"raw_p={v['p_two_sided']:.4f}"
        )


if __name__ == "__main__":
    main()
