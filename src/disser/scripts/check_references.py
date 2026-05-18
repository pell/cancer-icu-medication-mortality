"""Verify references.md is alphabetically ordered and matches Harvard style.

Harvard format expected per entry:
    Author, A.B., Author, C.D. and Author, E.F. (Year) 'Title with sentence
    case', *Journal/Conference italicised*, vol(issue), pp. xx-xx.

We check alphabetical order on the surname of the first author, and that
each entry contains a year-in-parens, a quoted title, and a journal in italics.
"""
from __future__ import annotations

import re
from pathlib import Path


def main() -> None:
    p = Path(__file__).resolve().parents[3] / "dissertation" / "references.md"
    text = p.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.startswith("#")]

    issues = []
    keys = []
    for i, ln in enumerate(lines):
        # Expect 'Surname, Initials.' pattern at start
        m = re.match(r"^([A-ZÄÖÜ][A-Za-zÀ-ž\-']+(?:[,]\s+[A-Z]\.[A-Z]?\.)*)", ln)
        if not m:
            issues.append((i, "no surname/initial pattern at start", ln[:80]))
            keys.append("")
            continue
        # Surname is the part before the first comma
        surname = ln.split(",")[0].strip()
        keys.append(surname.lower())

        # Year in parens after authors
        if not re.search(r"\(\d{4}[a-z]?\)", ln):
            issues.append((i, "no (year) found", ln[:80]))
        # Quoted title
        if "'" not in ln and "‘" not in ln:
            issues.append((i, "no quoted title", ln[:80]))
        # Italicised journal/venue
        if "*" not in ln:
            issues.append((i, "no italicised journal", ln[:80]))

    # Alphabetical order check
    sorted_keys = sorted(keys)
    for i, (a, b) in enumerate(zip(keys, sorted_keys)):
        if a != b:
            issues.append((i, f"out of order; expected '{b}', got '{a}'", lines[i][:80]))
            break  # show only first ordering issue

    print(f"references.md: {len(lines)} entries")
    if issues:
        print(f"ISSUES ({len(issues)}):")
        for i, msg, sample in issues:
            print(f"  line {i}: {msg}  | sample: {sample}")
    else:
        print("All references in Harvard format and alphabetical order.")


if __name__ == "__main__":
    main()
