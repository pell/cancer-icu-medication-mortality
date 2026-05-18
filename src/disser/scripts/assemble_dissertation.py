"""Concatenate the dissertation parts into a single dissertation.md and
report the running word count, broken down by chapter."""
from __future__ import annotations

import re
from pathlib import Path

PARTS = [
    ("abstract.md", "Abstract", False),  # not counted toward word target
    ("chapter_1_introduction.md", "Chapter 1", True),
    ("chapter_2_literature_review.md", "Chapter 2", True),
    ("chapter_3_methodology.md", "Chapter 3", True),
    ("chapter_4_results.md", "Chapter 4", True),
    ("chapter_5_discussion.md", "Chapter 5", True),
    ("chapter_6_conclusions.md", "Chapter 6", True),
    ("references.md", "References", False),  # not counted
    ("appendix_a_tripod_ai.md", "Appendix A", False),  # not counted
    ("appendix_b_probast.md", "Appendix B", False),  # not counted
    ("appendix_c_code_listings.md", "Appendix C", False),  # not counted
]


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def main() -> None:
    root = Path(__file__).resolve().parents[3] / "dissertation"
    out_path = root / "dissertation.md"
    parts: list[str] = []
    grand_total = 0
    counted_total = 0
    for fname, label, counted in PARTS:
        p = root / fname
        if not p.exists():
            print(f"MISSING: {fname}")
            continue
        text = p.read_text(encoding="utf-8")
        wc = word_count(text)
        grand_total += wc
        if counted:
            counted_total += wc
        flag = "(counted)" if counted else "(excluded from word count)"
        print(f"{label}: {wc} words {flag}")
        parts.append(text)
    out_path.write_text("\n\n\\newpage\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"\nCounted-target total: {counted_total} words (target 13,000)")
    print(f"Grand total including abstract and references: {grand_total} words")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
