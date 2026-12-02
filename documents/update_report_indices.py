from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "documents/abhi-Lit-Survey-Report-Phase2.docx"
OUTPUT = ROOT / "documents/abhi-Lit-Survey-Report-Phase2_Indices.docx"
FONT = "Times New Roman"


TOC_ENTRIES = [
    ("LIST OF TABLES", 6, 0),
    ("LIST OF FIGURES", 7, 0),
    ("ABSTRACT", 8, 0),
    ("SCOPE OF THE PROJECT", 9, 0),
    ("1. Introduction", 11, 0),
    ("2. Detailed Review of Assistive Scene Understanding Technologies", 12, 0),
    ("3. System Architecture of the Depth-Aware Wearable Assistant", 16, 0),
    ("4. Results", 21, 0),
    ("5. Implementation and Results", 27, 0),
    ("5.1 Implemented system and data flow", 27, 1),
    ("5.2 Egocentric detector fine-tuning and evaluation", 28, 1),
    ("5.3 Module metrics and evaluation coverage", 30, 1),
    ("5.4 End-to-end application output", 31, 1),
    ("5.5 Results summary", 32, 1),
    ("5.6 Architecture and component boundaries", 33, 1),
    ("5.7 Frame ingestion, freshness, and shared state", 35, 1),
    ("5.8 Egocentric fine-tuning data and reproducibility record", 36, 1),
    ("5.9 Point-of-interest construction and ranking", 37, 1),
    ("5.10 Question answering, verification, and user response", 38, 1),
    ("5.11 Evaluation protocol, latency, and result interpretation", 39, 1),
    ("REFERENCES", 40, 0),
]

TABLES = [
    ("Pipeline latency by processing stage", 21),
    ("Response reliability and verification rates", 22),
    ("Detections and points of interest per query", 22),
    ("Baseline and depth-infused metrics", 22),
    ("Model tasks, default weights, and sources", 23),
    ("Egocentric datasets and annotation coverage", 25),
    ("Published model metrics before and after adaptation", 26),
    ("Implementation stages, data flow, and evidence", 27),
    ("Paired YOLOv8n evaluation results", 28),
    ("Metric coverage across system modules", 30),
    ("Component responsibilities and evidence paths", 34),
    ("Shared runtime state and consumers", 35),
    ("Training settings and checkpoint record", 36),
    ("Point-of-interest fields and interpretation", 37),
    ("Query controls and recovery behavior", 38),
    ("Evidence sources and supported conclusions", 39),
]

FIGURES = [
    ("High-level system architecture", 19),
    ("Wearable system component architecture", 20),
    ("YOLOv8n egocentric fine-tuning curves", 29),
    ("YOLOv8n validation example", 30),
    ("Recorded browser query and answer", 31),
    ("Implemented system architecture diagram", 33),
]


def set_run_font(run, size=12, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), FONT)
    sz = rpr.find(qn("w:sz"))
    if sz is None:
        sz = OxmlElement("w:sz")
        rpr.append(sz)
    sz.set(qn("w:val"), str(int(size * 2)))


def set_family_and_size(run, size):
    run.font.name = FONT
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), FONT)


def apply_section5_font_standard(doc):
    inside = False
    for block in doc._element.body.iterchildren():
        if block.tag == qn("w:p"):
            p = Paragraph(block, doc)
            text = p.text.strip()
            if text.startswith("5. Implementation and Results"):
                inside = True
            elif text == "REFERENCES":
                inside = False
            if not inside:
                continue
            is_caption = text.startswith("Figure 5.")
            if p.style.name.startswith("Heading"):
                for run in p.runs:
                    if run.text:
                        set_family_and_size(run, p.style.font.size.pt if p.style.font.size else 12)
            else:
                for run in p.runs:
                    if run.text:
                        set_family_and_size(run, 10 if is_caption else 12)
        elif block.tag == qn("w:tbl") and inside:
            from docx.table import Table
            table = Table(block, doc)
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for run in p.runs:
                            if run.text:
                                set_family_and_size(run, 10)


def update_review_label(doc):
    replacements = 0
    for p in doc.paragraphs:
        for run in p.runs:
            if "Review 1" in run.text:
                replacements += run.text.count("Review 1")
                run.text = run.text.replace("Review 1", "Review 2")
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        if "Review 1" in run.text:
                            replacements += run.text.count("Review 1")
                            run.text = run.text.replace("Review 1", "Review 2")
    for section in doc.sections:
        for area in (section.header, section.footer):
            for p in area.paragraphs:
                for run in p.runs:
                    if "Review 1" in run.text:
                        replacements += run.text.count("Review 1")
                        run.text = run.text.replace("Review 1", "Review 2")
    return replacements


def add_result_run(parent, text=None, tab=False, br=False, bold=False, before=None):
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{attr}"), FONT)
    rpr.append(fonts)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "24")
    rpr.append(size)
    if bold:
        rpr.append(OxmlElement("w:b"))
    run.append(rpr)
    if text is not None:
        node = OxmlElement("w:t")
        if text[:1].isspace() or text[-1:].isspace():
            node.set(qn("xml:space"), "preserve")
        node.text = text
        run.append(node)
    if tab:
        run.append(OxmlElement("w:tab"))
    if br:
        run.append(OxmlElement("w:br"))
    if before is None:
        parent.append(run)
    else:
        parent.insert(parent.index(before), run)


def refresh_cached_toc(paragraph):
    p = paragraph._p
    fld_chars = p.findall(".//" + qn("w:fldChar"))
    separate = next(x for x in fld_chars if x.get(qn("w:fldCharType")) == "separate")
    end = next(x for x in fld_chars if x.get(qn("w:fldCharType")) == "end")

    # Preserve the field instructions, discard cached content from previous
    # generators, then place one replacement cache before the field end.
    end_run = end.getparent()
    field_runs = {node.getparent() for node in fld_chars}
    field_runs.update(node.getparent() for node in p.iter(qn("w:instrText")))
    for child in list(p):
        if child.tag == qn("w:r") and child not in field_runs:
            p.remove(child)

    ppr = p.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p.insert(0, ppr)
    tabs = ppr.find(qn("w:tabs"))
    if tabs is not None:
        ppr.remove(tabs)
    tabs = OxmlElement("w:tabs")
    for pos in (360, 720):
        stop = OxmlElement("w:tab")
        stop.set(qn("w:val"), "left")
        stop.set(qn("w:pos"), str(pos))
        tabs.append(stop)
    stop = OxmlElement("w:tab")
    stop.set(qn("w:val"), "right")
    stop.set(qn("w:leader"), "dot")
    stop.set(qn("w:pos"), "8856")
    tabs.append(stop)
    ppr.append(tabs)

    for i, (label, page, level) in enumerate(TOC_ENTRIES):
        for _ in range(level):
            add_result_run(p, tab=True, before=end_run)
        add_result_run(p, text=label, bold=(level == 0), before=end_run)
        add_result_run(p, tab=True, before=end_run)
        add_result_run(p, text=str(page), before=end_run)
        if i < len(TOC_ENTRIES) - 1:
            add_result_run(p, br=True, before=end_run)


def set_heading_format(p, text, page_break=True):
    p.style = "Title"
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run(text)
    set_run_font(run, size=16, bold=True)
    return p


def add_index_rows(doc, anchor, rows):
    for label, page in rows:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.left_indent = Inches(0)
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_together = True
        p.paragraph_format.tab_stops.add_tab_stop(
            Inches(6.15), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        set_run_font(p.add_run(label), size=12)
        set_run_font(p.add_run("\t"), size=12)
        set_run_font(p.add_run(str(page)), size=12)
        anchor.addnext(p._p)
        anchor = p._p
    return anchor


def main():
    doc = Document(SOURCE)

    toc = next(
        p
        for p in doc.paragraphs
        if "TOC" in p._p.xml and "ABSTRACT" in p.text and "SCOPE OF THE PROJECT" in p.text
    )
    section5 = next(
        p for p in doc.paragraphs
        if p.text.startswith("5. Phase 2 Review:") or p.text.startswith("5. Implementation and Results")
    )
    if section5.text.startswith("5. Phase 2 Review:"):
        section5.runs[0].text = "5. Implementation and Results"
        for run in section5.runs[1:]:
            run.text = ""

    print("review_label_replacements", update_review_label(doc))

    refresh_cached_toc(toc)

    has_indices = any(p.text.strip() == "LIST OF TABLES" for p in doc.paragraphs) and any(
        p.text.strip() == "LIST OF FIGURES" for p in doc.paragraphs
    )
    if not has_indices:
        anchor = toc._p
        heading = doc.add_paragraph()
        set_heading_format(heading, "LIST OF TABLES")
        anchor.addnext(heading._p)
        anchor = add_index_rows(doc, heading._p, TABLES)

        heading = doc.add_paragraph()
        set_heading_format(heading, "LIST OF FIGURES")
        anchor.addnext(heading._p)
        add_index_rows(doc, heading._p, FIGURES)

    apply_section5_font_standard(doc)

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
