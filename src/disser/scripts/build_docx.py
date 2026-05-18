"""Build dissertation.docx from markdown chapters with Arial 12pt and embedded figures."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement


REPO_ROOT = Path(__file__).resolve().parents[3]
DISS_DIR = REPO_ROOT / "dissertation"
FIG_DIR = REPO_ROOT / "figures"
OUT_PATH = DISS_DIR / "dissertation.docx"

ORDER = [
    "abstract.md",
    "chapter_1_introduction.md",
    "chapter_2_literature_review.md",
    "chapter_3_methodology.md",
    "chapter_4_results.md",
    "chapter_5_discussion.md",
    "chapter_6_conclusions.md",
    "references.md",
    "appendix_a_tripod_ai.md",
    "appendix_b_probast.md",
    "appendix_c_code_listings.md",
]


INLINE_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)"
)
IMG_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
BULLET_RE = re.compile(r"^[-*]\s+(.*)$")
NUMBERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
TABLE_ROW_RE = re.compile(r"^\|(.+)\|\s*$")
TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|\s*$")


def set_default_font(doc: Document, name: str = "Arial", size_pt: int = 12) -> None:
    style = doc.styles["Normal"]
    style.font.name = name
    style.font.size = Pt(size_pt)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)
    for level in range(1, 7):
        try:
            hstyle = doc.styles[f"Heading {level}"]
        except KeyError:
            continue
        hstyle.font.name = name
        hrpr = hstyle.element.get_or_add_rPr()
        hrfonts = hrpr.find(qn("w:rFonts"))
        if hrfonts is None:
            hrfonts = OxmlElement("w:rFonts")
            hrpr.append(hrfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            hrfonts.set(qn(attr), name)
        hstyle.font.color.rgb = RGBColor(0, 0, 0)


def set_page_margins(doc: Document, cm: float = 2.5) -> None:
    for section in doc.sections:
        section.left_margin = Cm(cm)
        section.right_margin = Cm(cm)
        section.top_margin = Cm(cm)
        section.bottom_margin = Cm(cm)


def add_runs_inline(paragraph, text: str) -> None:
    pieces = INLINE_RE.split(text)
    for piece in pieces:
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            run = paragraph.add_run(piece[2:-2])
            run.bold = True
        elif piece.startswith("*") and piece.endswith("*"):
            run = paragraph.add_run(piece[1:-1])
            run.italic = True
        elif piece.startswith("`") and piece.endswith("`"):
            run = paragraph.add_run(piece[1:-1])
            run.font.name = "Consolas"
            r_fonts = run._element.get_or_add_rPr().find(qn("w:rFonts"))
            if r_fonts is None:
                r_fonts = OxmlElement("w:rFonts")
                run._element.get_or_add_rPr().append(r_fonts)
            for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                r_fonts.set(qn(attr), "Consolas")
        else:
            paragraph.add_run(piece)


def resolve_image(rel_path: str) -> Path | None:
    candidate = (DISS_DIR / rel_path).resolve()
    if candidate.exists():
        return candidate
    flat = FIG_DIR / Path(rel_path).name
    if flat.exists():
        return flat
    return None


def add_image_block(doc: Document, alt: str, rel_path: str) -> None:
    img = resolve_image(rel_path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if img is not None:
        run = p.add_run()
        run.add_picture(str(img), width=Cm(14))
    else:
        run = p.add_run(f"[missing figure: {rel_path}]")
        run.italic = True


def add_table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    if not header:
        return
    n_cols = len(header)
    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(header):
        cell = hdr_cells[i]
        cell.text = ""
        para = cell.paragraphs[0]
        run = para.add_run(h.strip())
        run.bold = True
    for r_idx, row in enumerate(rows, start=1):
        cells = table.rows[r_idx].cells
        for c_idx in range(n_cols):
            cells[c_idx].text = ""
            value = row[c_idx].strip() if c_idx < len(row) else ""
            add_runs_inline(cells[c_idx].paragraphs[0], value)


def split_table_row(line: str) -> list[str]:
    inner = line.strip().strip("|")
    return [c.strip() for c in inner.split("|")]


def add_paragraph_block(doc: Document, text: str) -> None:
    text = text.strip()
    if not text:
        return
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    add_runs_inline(p, text)


def add_code_block(doc: Document, lines: list[str]) -> None:
    for raw in lines:
        line = raw.rstrip("\n").rstrip("\r")
        if line == "":
            line = " "
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(line)
        run.font.name = "Consolas"
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rfonts.set(qn(attr), "Consolas")
        run.font.size = Pt(9)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "F4F4F4")
        rpr.append(shd)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def render_lines(doc: Document, lines: list[str]) -> None:
    i = 0
    n = len(lines)
    paragraph_buf: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buf
        if paragraph_buf:
            add_paragraph_block(doc, " ".join(paragraph_buf))
            paragraph_buf = []

    while i < n:
        raw = lines[i]
        stripped = raw.rstrip("\n")
        s = stripped.strip()
        if s.startswith("```"):
            flush_paragraph()
            j = i + 1
            code_lines: list[str] = []
            while j < n and not lines[j].strip().startswith("```"):
                code_lines.append(lines[j].rstrip("\n"))
                j += 1
            add_code_block(doc, code_lines)
            i = j + 1
            continue
        if not s:
            flush_paragraph()
            i += 1
            continue
        m_img = IMG_RE.match(s)
        if m_img:
            flush_paragraph()
            add_image_block(doc, m_img.group(1), m_img.group(2))
            i += 1
            continue
        m_h = HEADING_RE.match(s)
        if m_h:
            flush_paragraph()
            level = min(len(m_h.group(1)), 4)
            heading = doc.add_heading(level=level)
            add_runs_inline(heading, m_h.group(2).strip())
            i += 1
            continue
        m_b = BULLET_RE.match(s)
        if m_b:
            flush_paragraph()
            p = doc.add_paragraph(style="List Bullet")
            add_runs_inline(p, m_b.group(1))
            i += 1
            continue
        m_n = NUMBERED_RE.match(s)
        if m_n:
            flush_paragraph()
            p = doc.add_paragraph(style="List Number")
            add_runs_inline(p, m_n.group(2))
            i += 1
            continue
        if TABLE_ROW_RE.match(s):
            flush_paragraph()
            header_line = s
            j = i + 1
            if j < n and TABLE_SEP_RE.match(lines[j].strip()):
                rows: list[list[str]] = []
                k = j + 1
                while k < n and TABLE_ROW_RE.match(lines[k].strip()):
                    rows.append(split_table_row(lines[k].strip()))
                    k += 1
                add_table(doc, split_table_row(header_line), rows)
                i = k
                continue
        paragraph_buf.append(s)
        i += 1
    flush_paragraph()


def main() -> None:
    doc = Document()
    set_default_font(doc, "Arial", 12)
    set_page_margins(doc)

    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_para.add_run("Temporal Medication Patterns for Mortality Prediction\nin Cancer ICU Patients")
    run.bold = True
    run.font.size = Pt(18)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s_run = subtitle.add_run("MSc Dissertation\nMIMIC-IV v3.1 with eICU-CRD external validation")
    s_run.italic = True
    s_run.font.size = Pt(13)

    doc.add_page_break()

    for fname in ORDER:
        path = DISS_DIR / fname
        if not path.exists():
            print(f"Missing: {path}")
            continue
        text = path.read_text(encoding="utf-8-sig")
        lines = text.splitlines()
        render_lines(doc, lines)
        doc.add_page_break()

    doc.save(OUT_PATH)
    size = OUT_PATH.stat().st_size / 1024
    print(f"Wrote {OUT_PATH} ({size:.1f} KB)")


if __name__ == "__main__":
    main()
