"""Check the dissertation chapters for banned phrases, em dashes, and the
'not X but Y' construction. Report any hits."""
from __future__ import annotations

import re
from pathlib import Path


BANNED_PHRASES = [
    "notably", "importantly", "furthermore", "moreover", "comprehensive",
    "robust", "paradigm", "leverage", "taken together", "a growing body of evidence",
    "it is essential", "non-trivial", "substantive", "whilst", "thereby",
    "necessitate", "meaningfully",
]

EM_DASHES = ["—"]  # U+2014 only; en dash and hyphen are allowed

# 'not X, but Y' patterns. We look for "not " followed within ~30 chars by ", but"
NOT_X_BUT_Y = re.compile(
    r"\bnot\s+\w+(?:\s+\w+){0,5}\s*,\s*but\b", flags=re.IGNORECASE,
)


def main() -> None:
    root = Path(__file__).resolve().parents[3] / "dissertation"
    files = [
        root / "abstract.md",
        root / "chapter_1_introduction.md",
        root / "chapter_2_literature_review.md",
        root / "chapter_3_methodology.md",
        root / "chapter_4_results.md",
        root / "chapter_5_discussion.md",
        root / "chapter_6_conclusions.md",
    ]
    issues_total = 0
    for fpath in files:
        if not fpath.exists():
            print(f"MISSING: {fpath.name}")
            continue
        text = fpath.read_text(encoding="utf-8")
        issues = []
        # Banned phrases (whole-word match)
        for phrase in BANNED_PHRASES:
            pattern = re.compile(rf"\b{re.escape(phrase)}\b", flags=re.IGNORECASE)
            matches = list(pattern.finditer(text))
            if matches:
                issues.append((phrase, len(matches), [m.start() for m in matches[:3]]))
        # Em dashes
        for ch in EM_DASHES:
            count = text.count(ch)
            if count:
                issues.append((f"em-dash {repr(ch)}", count, []))
        # not X, but Y
        nxby = list(NOT_X_BUT_Y.finditer(text))
        if nxby:
            issues.append((
                "'not X, but Y'", len(nxby),
                [text[m.start():m.end()] for m in nxby[:3]],
            ))
        if issues:
            print(f"\n--- {fpath.name} ---")
            for phrase, n, sample in issues:
                print(f"  {phrase}: {n} hit(s)  sample={sample}")
                issues_total += n
        else:
            print(f"OK: {fpath.name}")
    print(f"\nTOTAL issues across all chapters: {issues_total}")


if __name__ == "__main__":
    main()
