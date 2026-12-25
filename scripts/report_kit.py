"""Word formatting helpers for generate_report.py.

Times New Roman 12 pt, 1.5 line spacing, 1-inch margins, page number bottom centre,
figure captions below images, table titles above tables.
"""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)
doc = Document()


# =================================================================== styles
def set_font(style_or_run_font, size=None, bold=None, italic=None):
    f = style_or_run_font
    f.name = FONT
    f.color.rgb = BLACK
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    rpr = f.element.get_or_add_rPr() if hasattr(f, "element") else None
    if rpr is not None:
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), FONT)


def style_fonts(style, size, bold=False, italic=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = BLACK
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


normal = doc.styles["Normal"]
style_fonts(normal, 12)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.space_before = Pt(0)

for lvl, size in ((1, 16), (2, 14), (3, 12)):
    h = doc.styles[f"Heading {lvl}"]
    style_fonts(h, size, bold=True)
    h.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
    h.paragraph_format.space_after = Pt(12 if lvl == 1 else 6)
    h.paragraph_format.line_spacing = 1.5
    h.paragraph_format.keep_with_next = True
doc.styles["Heading 1"].paragraph_format.page_break_before = True
doc.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

cap = doc.styles["Caption"]
style_fonts(cap, 12, bold=False)
cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap.paragraph_format.space_before = Pt(4)
cap.paragraph_format.space_after = Pt(12)
cap.paragraph_format.line_spacing = 1.15

front = doc.styles.add_style("Front Heading", 1)
front.base_style = normal
style_fonts(front, 16, bold=True)
front.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
front.paragraph_format.page_break_before = True
front.paragraph_format.space_after = Pt(18)
front.paragraph_format.keep_with_next = True

for s in ("List Bullet", "List Number"):
    style_fonts(doc.styles[s], 12)
    doc.styles[s].paragraph_format.line_spacing = 1.5
    doc.styles[s].paragraph_format.space_after = Pt(3)

# TOC entry styles: Times New Roman too
for i in (1, 2):
    try:
        st = doc.styles[f"TOC {i}"]
    except KeyError:
        st = doc.styles.add_style(f"TOC {i}", 1)
        st.base_style = normal
    style_fonts(st, 12, bold=(i == 1))
    st.paragraph_format.line_spacing = 1.15
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.left_indent = Inches(0 if i == 1 else 0.3)
try:
    tof = doc.styles["Table of Figures"]
except KeyError:
    tof = doc.styles.add_style("Table of Figures", 1)
    tof.base_style = normal
style_fonts(tof, 12)
tof.paragraph_format.line_spacing = 1.15
tof.paragraph_format.space_after = Pt(0)

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
for s in doc.sections:
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)


# =================================================================== helpers
def add_field(paragraph, instr, placeholder=" "):
    """Insert a Word field (PAGE, SEQ, TOC ...). Word fills it in on update."""
    def fc(t):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), t)
        if t == "begin":
            e.set(qn("w:dirty"), "true")
        r = OxmlElement("w:r")
        r.append(e)
        return r
    paragraph._p.append(fc("begin"))
    r = OxmlElement("w:r")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r.append(it)
    paragraph._p.append(r)
    paragraph._p.append(fc("separate"))
    run = paragraph.add_run(placeholder)
    set_font(run.font)
    paragraph._p.append(fc("end"))


def page_numbers(section, fmt=None, start=None):
    sp = section._sectPr
    pg = sp.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sp.append(pg)
    if fmt:
        pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))
    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", "1")


def para(text="", bold=False, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         space_after=None, spacing=None):
    p = doc.add_paragraph()
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
    p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if spacing is not None:
        p.paragraph_format.line_spacing = spacing
    return p


def rich(parts, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    """parts: list of (text, bold) tuples or plain strings."""
    p = doc.add_paragraph()
    p.alignment = align
    for part in parts:
        t, b = (part, False) if isinstance(part, str) else part
        p.add_run(t).bold = b
    return p


def bullets(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def equation(text):
    p = para(text, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    return p


def h1(text, new_page=True):
    h = doc.add_heading(text, 1)
    h.paragraph_format.page_break_before = new_page
    return h


def h2(text):
    return doc.add_heading(text, 2)


def h3(text):
    return doc.add_heading(text, 3)


counts = {"Figure": 0, "Table": 0}


def caption(kind, text):
    counts[kind] += 1
    p = doc.add_paragraph(style="Caption")
    r = p.add_run(f"{kind} ")
    r.bold = True
    # SEQ field so Word can build the List of Figures / Tables
    def fc(t):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), t)
        rr = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        rpr.append(OxmlElement("w:b"))
        rr.append(rpr)
        rr.append(e)
        return rr
    p._p.append(fc("begin"))
    rr = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rpr.append(OxmlElement("w:b"))
    rr.append(rpr)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" SEQ {kind} \\* ARABIC "
    rr.append(it)
    p._p.append(rr)
    p._p.append(fc("separate"))
    num = p.add_run(str(counts[kind]))
    num.bold = True
    p._p.append(fc("end"))
    r2 = p.add_run(f": {text}")
    return p


def image(path, cap_text, width=6.0):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    doc.add_picture(path, width=Inches(width))
    p = doc.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    caption("Figure", cap_text)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def table(title, header, rows, widths=None, size=11):
    c = caption("Table", title)
    c.paragraph_format.keep_with_next = True
    c.paragraph_format.space_before = Pt(10)
    c.paragraph_format.space_after = Pt(4)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER

    def fill(cell, text, bold=False):
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        r = p.add_run(str(text))
        r.bold = bold
        r.font.size = Pt(size)

    for i, h in enumerate(header):
        fill(t.rows[0].cells[i], h, True)
        shade(t.rows[0].cells[i], "D9E2F3")
    # repeat header row on page breaks
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            fill(cells[i], v)
    for row in t.rows[:-1]:                 # keep each table on one page
        for c_ in row.cells:
            c_.paragraphs[0].paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0
    return t


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def observation(text):
    rich([("Observation: ", True), text])


