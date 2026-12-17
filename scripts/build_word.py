"""Build the Word files from the Markdown sources.

    uv run --no-project --with pypandoc_binary --with python-docx python scripts/build_word.py
"""

import re
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

PAPER = Path(__file__).resolve().parents[1] / "paper"
OUT = PAPER / "word"
PAGE_BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'


def polish(path):
    """Plain 10-point Times, black headings, ruled tables and page numbers."""
    doc = Document(path)
    doc.core_properties.author = ""
    for style in doc.styles:
        if style.type in (1, 2) and style.font is not None:
            style.font.name = "Times New Roman"
            fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
            for name in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                fonts.attrib.pop(qn(f"w:{name}"), None)
            if style.name.startswith(("Heading", "Title")):
                style.font.color.rgb = RGBColor(0, 0, 0)
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Bibliography", "Image Caption"):
        if name in [s.name for s in doc.styles]:
            doc.styles[name].font.size = Pt(10)
    for table in doc.tables:
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            line = OxmlElement(f"w:{side}")
            for key, value in (("val", "single"), ("sz", "4"), ("color", "999999")):
                line.set(qn(f"w:{key}"), value)
            borders.append(line)
        table._tbl.tblPr.append(borders)
        for cell in (c for row in table.rows for c in row.cells):
            for run in (r for p in cell.paragraphs for r in p.runs):
                run.font.size = Pt(8)
    for section in doc.sections:
        paragraph = section.footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        paragraph._p.append(field)
    doc.save(path)


def convert(sources, name, cite=True):
    parts = [(PAPER / s).read_text(encoding="utf-8") for s in sources]
    if len(parts) > 1:  # The title page already carries the title.
        parts = [re.sub(r'^title: .*\n', "", p, flags=re.M) for p in parts]
        parts = [p if p.startswith("#") else PAGE_BREAK + re.sub(r"\A---\n.*?---\n", "", p, flags=re.S) for p in parts]
    text = "\n\n".join(parts)
    extra = [f"--resource-path={PAPER}", "--dpi=600"]
    if cite:
        extra += ["--citeproc", f"--bibliography={PAPER / 'references.bib'}", f"--csl={PAPER / 'jiim.csl'}"]
    pypandoc.convert_text(text, "docx", format="markdown-implicit_figures+implicit_figures", outputfile=str(OUT / name),
                          extra_args=extra)
    polish(OUT / name)
    print(name)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    convert(["manuscript.md"], "jiim_blinded_manuscript.docx")
    convert(["title_page.md"], "jiim_title_page.docx", cite=False)
    convert(["title_page.md", "manuscript.md"], "manuscript.docx")
    convert(["dentist_review.md"], "dentist_review.docx", cite=False)
