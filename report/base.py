"""
Вспомогательные функции оформления отчёта по «Правилам оформления и требованиям к содержанию
КП(Р) и ВКР» СМК ДГТУ: шрифт, заголовки, рисунки, таблицы, формулы, листинги.
"""
import ast
import os
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


# ---------------------------------------------------------------- форматирование чисел
def num(x, d=2):
    """Число для основного текста: десятичная запятая, «минус» вместо знака."""
    s = f"{abs(x):.{d}f}".replace(".", ",")
    return ("минус " + s) if x < 0 and float(s.replace(",", ".")) != 0 else s


def tn(x, d=3):
    """Число для таблиц: десятичная запятая, знак «−»."""
    if x is None:
        return "–"
    s = f"{x:.{d}f}".replace(".", ",").replace("-", "−")
    return "0," + "0" * d if s == "−0," + "0" * d else s


def big(x, d=1):
    """Число с разделением разрядов пробелом: 31 617 049,2."""
    s = f"{abs(x):,.{d}f}" if abs(x) >= 10000 else f"{abs(x):.{d}f}"
    s = s.replace(",", " ").replace(".", ",")
    return ("−" if x < 0 else "") + s


def bign(x, d=1):
    """То же для основного текста (минус словом)."""
    s = big(abs(x), d)
    return ("минус " + s) if x < 0 else s


# ---------------------------------------------------------------- документ и стили
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin, sec.right_margin = Cm(3.0), Cm(1.5)
sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
sec.different_first_page_header_footer = True


def set_rfonts(el, name):
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]


normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Times New Roman", Pt(14)
set_rfonts(normal.element, "Times New Roman")
normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.space_before = Pt(0)

for lvl in (1, 2):
    st = doc.styles[f"Heading {lvl}"]
    st.font.name, st.font.size, st.font.bold = "Times New Roman", Pt(14), True
    st.font.italic = False
    st.font.color.rgb = None
    set_rfonts(st.element, "Times New Roman")
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before, pf.space_after = Pt(0), Pt(21)
    pf.keep_with_next = True
    pf.first_line_indent = Cm(1.25)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rpr = st.element.get_or_add_rPr()
    for c in rpr.findall(qn("w:color")):
        rpr.remove(c)

CNT = {"fig": 0, "tab": 0, "eq": 0}


def _runs(p, text, size=None, bold=False):
    """*курсив*, _{нижний индекс}, ^{верхний индекс}."""
    text = re.sub(r"(\d) (%)", "\\1\u00a0\\2", text)
    text = re.sub(r"([=≈<>≤≥]\s*)минус\s+", r"\1−", text)
    for part in re.split(r"(\*.+?\*|_\{.+?\}|\^\{.+?\})", text):
        if not part:
            continue
        kind = part[0] if part[0] in "*_^" and len(part) > 2 else ""
        txt = part[1:-1] if kind == "*" else part[2:-1] if kind else part
        r = p.add_run(txt)
        r.italic = kind == "*"
        r.font.subscript = kind == "_"
        r.font.superscript = kind == "^"
        r.bold = bold
        if size:
            r.font.size = Pt(size)
    return p


def para(text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, bold=False, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.keep_with_next = keep
    return _runs(p, text, size, bold)


def bullets(items):
    for it in items:
        para("– " + it)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def h1(text, structural=False):
    page_break()
    p = doc.add_paragraph(style="Heading 1")
    if structural:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        text = text.upper()
    p.add_run(text)
    return p


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(21)
    p.add_run(text)
    return p


def next_fig():
    CNT["fig"] += 1
    return CNT["fig"]


def figure(path, caption, width=16.0):
    """Рисунок по центру, подпись «Рисунок N — …» 12 pt под ним."""
    n = CNT["fig"]
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(21)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.add_run().add_picture(path, width=Cm(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(21)
    r = c.add_run(f"Рисунок {n} — {caption}")
    r.font.size = Pt(12)


def fig_ref(text_before, path, caption, width=16.0):
    """Абзац со ссылкой на следующий рисунок и сам рисунок. {n} в тексте — номер рисунка."""
    n = next_fig()
    para(text_before.format(n=n), keep=True)
    figure(path, caption, width)
    return n


def next_tab():
    CNT["tab"] += 1
    return CNT["tab"]


def _cell_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)


def table(caption, header, rows, widths=None, size=12):
    """Таблица: «Таблица N — …» над таблицей слева без отступа."""
    n = CNT["tab"]
    c = doc.add_paragraph()
    c.paragraph_format.space_before = Pt(10)
    c.paragraph_format.keep_with_next = True
    c.add_run(f"Таблица {n} — {caption}")
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _cell_borders(t)
    for i, row in enumerate([header] + rows):
        tr = t.rows[i]
        trPr = tr._tr.get_or_add_trPr()
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        for j, val in enumerate(row):
            cell = tr.cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            # головка таблицы не отрывается от первой строки, короткие таблицы — целиком
            p.paragraph_format.keep_with_next = i == 0 or (i < len(rows) and len(rows) <= 14)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (i == 0 or j > 0) else WD_ALIGN_PARAGRAPH.LEFT
            _runs(p, str(val), size=size, bold=(i == 0))
            if widths:
                cell.width = Cm(widths[j])
    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    return t


def formula(text):
    """Формула по центру, номер в круглых скобках у правого края."""
    CNT["eq"] += 1
    doc.paragraphs[-1].paragraph_format.keep_with_next = True  # вводная фраза не отрывается
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(14)
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Cm(8.25), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Cm(16.5), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    _runs(p, text)
    p.add_run(f"\t({CNT['eq']})")
    return CNT["eq"]


def where(lines):
    """«где» без отступа и без двоеточия, далее расшифровка с отступом."""
    for i, ln in enumerate(lines):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if i > 0:
            p.paragraph_format.first_line_indent = Cm(1.25)
        _runs(p, ("где " if i == 0 else "") + ln)


def add_field(paragraph, instr):
    r = paragraph.add_run()
    for tag, txt in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            r._r.append(el)
        elif txt == instr:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = instr
            r._r.append(el)
        else:
            el = OxmlElement("w:t")
            el.text = txt
            r._r.append(el)


fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
add_field(fp, "PAGE")


def tline(text, size=12, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, single=True):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    if single:
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    r = p.add_run(text)
    r.font.size, r.bold = Pt(size), bold
    return p


def title_page(lab_no, topic_lines, who, group, variant, checker):
    tline("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ", 14)
    tline("ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ", 14, True, before=6)
    tline("ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ", 14, True)
    tline("«ДОНСКОЙ ГОСУДАРСТВЕННЫЙ ТЕХНИЧЕСКИЙ УНИВЕРСИТЕТ»", 14, True)
    tline("(ДГТУ)", 14, True)
    tline("Кафедра «ИПМ Ростсельмаш»", 12, before=30)
    tline("ОТЧЁТ", 14, True, before=60)
    tline(f"по лабораторной работе № {lab_no}", 12, before=6)
    tline("по дисциплине «Машинное обучение»", 12)
    tline("на тему:", 12, before=12)
    for ln in topic_lines:
        tline(ln, 14)
    tline("Направление подготовки 09.03.02 Информационные системы и технологии", 12, before=18)
    for txt, gap in [("Выполнил:", 50), (f"студент {who}", 0), (f"Группа {group}", 0),
                     (f"Вариант {variant}", 0), ("Проверил:", 24), (checker, 0)]:
        p = tline(txt, 12, align=WD_ALIGN_PARAGRAPH.LEFT, before=gap, single=False)
        p.paragraph_format.left_indent = Cm(9.5)
    tline("Ростов-на-Дону", 12, before=60)
    tline("2026", 12)


def toc():
    page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(21)
    r = p.add_run("СОДЕРЖАНИЕ")
    r.bold = True
    add_field(doc.add_paragraph(), r'TOC \o "1-2" \h \z \u')


def appendix(letter, title):
    page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(0)
    p.add_run(f"ПРИЛОЖЕНИЕ {letter}")
    t = para(title, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True)
    t.paragraph_format.space_after = Pt(21)


def source_of(base, path, names=None):
    code = open(os.path.join(base, path), encoding="utf-8").read()
    if not names:
        return code.strip()
    tree = ast.parse(code)
    parts = [ast.get_source_segment(code, n) for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign)) and
             (getattr(n, "name", None) in names or
              (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in names))]
    return "\n\n\n".join(parts)


def listing(label, title, code):
    c = doc.add_paragraph()
    c.paragraph_format.space_before = Pt(12)
    c.paragraph_format.keep_with_next = True
    c.add_run(f"Листинг {label} – {title}")
    for line in code.splitlines():
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        r = p.add_run(line if line else " ")
        r.font.name, r.font.size = "Courier New", Pt(12)
        set_rfonts(r._r, "Courier New")
