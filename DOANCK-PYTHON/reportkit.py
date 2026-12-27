"""Bộ công cụ dựng tài liệu Word dùng chung cho mọi báo cáo (tránh lặp mã)."""
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from ml.exceptions import OutputWriteError

FONT = "Times New Roman"
MAX_FIG_WIDTH = 10.0   # cm: biểu đồ thường; sơ đồ (diagram_*) được phép rộng hơn


class DocKit:
    """Bộ công cụ dựng tài liệu Word: đoạn văn, tiêu đề, bảng, hình có chú thích đánh số."""

    def __init__(self):
        self.doc = Document()
        s = self.doc.sections[0]
        s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(3), Cm(2), Cm(2), Cm(2)
        self._style("Normal", 13); self.doc.styles["Normal"].paragraph_format.line_spacing = 1.15
        self.doc.styles["Normal"].paragraph_format.space_after = Pt(4)
        for n, sz in (("Heading 1", 15), ("Heading 2", 13.5), ("Heading 3", 13)):
            self._style(n, sz, bold=True)
        self._style("List Bullet", 13)
        self.counter = {"Bảng": 0, "Hình": 0}

    def _style(self, name, size, bold=None):
        st = self.doc.styles[name]
        st.font.name, st.font.size = FONT, Pt(size)
        if bold is not None: st.font.bold = bold
        st.font.color.rgb = None
        rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]

    def heading(self, text, level): self.doc.add_heading(text, level)

    def para(self, text, bold=False, italic=False, center=False, indent=True, size=None, highlight=False, align=None):
        p = self.doc.add_paragraph(); r = p.add_run(text); r.bold, r.italic = bold, italic
        if size: r.font.size = Pt(size)
        if highlight: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        center = center or align == "center"
        p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT if align == "left" else WD_ALIGN_PARAGRAPH.JUSTIFY)
        if indent and not center and align is None: p.paragraph_format.first_line_indent = Cm(1)
        return p

    def placeholder(self, text):
        """Đoạn người viết phải điền/chèn thêm: tô vàng."""
        return self.para(text, italic=True, center=True, highlight=True)

    def bullets(self, items):
        for t in items:
            p = self.doc.add_paragraph(style="List Bullet"); p.add_run(t); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def caption(self, kind, text):
        self.counter[kind] += 1
        p = self.para(f"{kind} {self.counter[kind]}. {text}", italic=True, center=True)
        p.paragraph_format.keep_with_next = (kind == "Bảng")

    def table(self, df, title, size=10, widths=None, left=(), numbered=True):
        if numbered: self.caption("Bảng", title)
        t = self.doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, c in enumerate(df.columns):
            cell = t.rows[0].cells[i]; cell.text = ""
            run = cell.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(size)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "D9E2F3")
            cell._tc.get_or_add_tcPr().append(shd)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                txt = f"{v:g}" if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)
                cells[i].paragraphs[0].add_run(txt).font.size = Pt(size)
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if df.columns[i] in left else WD_ALIGN_PARAGRAPH.CENTER
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs: p.paragraph_format.space_after, p.paragraph_format.line_spacing = Pt(0), 1.0
        widths = widths or [16 / len(df.columns)] * len(df.columns)
        t.autofit = False
        for i, w in enumerate(widths): t.columns[i].width = Cm(w)
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Cm(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def figure(self, path, title, width=14, max_width=MAX_FIG_WIDTH):
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(min(width, max_width)))
        self.caption("Hình", title)

    def figure_grid(self, items, cols=2, width=7.7):
        """Xếp nhiều biểu đồ thành lưới; mỗi ô gồm hình, chú thích đánh số và nhận xét."""
        import math
        rows = math.ceil(len(items) / cols)
        t = self.doc.add_table(rows=rows, cols=cols); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for k, it in enumerate(items):
            cell = t.cell(k // cols, k % cols); cell.width = Cm(16 / cols)
            p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(it["path"]), width=Cm(width))
            self.counter["Hình"] += 1
            cap = cell.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run(f"Hình {self.counter['Hình']}. {it['title']}"); r.italic = True; r.font.size = Pt(10)
            com = cell.add_paragraph(); com.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = com.add_run("Nhận xét: " + it["comment"]); r.font.size = Pt(10)
            for q in (cap, com): q.paragraph_format.space_after, q.paragraph_format.line_spacing = Pt(2), 1.0
        for row in t.rows:
            for c in row.cells: c.width = Cm(16 / cols)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def code(self, text, size=9):
        for line in text.strip("\n").split("\n"):
            p = self.doc.add_paragraph(); r = p.add_run(line if line else " ")
            r.font.name = "Consolas"; r.font.size = Pt(size); r._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Consolas")
            pf = p.paragraph_format
            pf.space_after, pf.space_before, pf.line_spacing, pf.left_indent = Pt(0), Pt(0), 1.0, Cm(0.5)
            shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F2F2")
            p._p.get_or_add_pPr().append(shd)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    @staticmethod
    def field(par, instr, placeholder=""):
        def run(el):
            r = par.add_run(); r._r.append(el)
        b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); run(b)
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; run(it)
        s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); run(s)
        par.add_run(placeholder)
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); run(e)

    def toc(self):
        self.field(self.doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "(Nhấp chuột phải vào đây, chọn Update Field → Update entire table để cập nhật mục lục)")
        uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true"); self.doc.settings.element.append(uf)

    def page_numbers(self, skip_first=True):
        sec = self.doc.sections[0]; sec.different_first_page_header_footer = skip_first
        fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.field(fp, "PAGE", "1")

    def pagebreak(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path):
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.doc.save(path)
        except OSError as exc:
            raise OutputWriteError(f"Không lưu được báo cáo {path}: {exc}") from exc


